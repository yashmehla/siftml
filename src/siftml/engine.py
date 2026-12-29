"""Core benchmarking, failure analysis, and report/artifact export engine."""

from __future__ import annotations

import base64
import csv
import importlib.util
import io
import json
import pickle
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from siftml.metrics import (
    compute_classification_metrics,
    compute_regression_metrics,
    measure_latency_ms,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

TABULAR_CLF_BUILDERS: dict[str, Any] = {
    "logreg": lambda seed: LogisticRegression(max_iter=1000, random_state=seed),
    "random_forest": lambda seed: RandomForestClassifier(n_estimators=100, random_state=seed),
    "extra_trees": lambda seed: ExtraTreesClassifier(n_estimators=100, random_state=seed),
    "hist_gb": lambda seed: HistGradientBoostingClassifier(random_state=seed),
    "mlp": lambda seed: MLPClassifier(
        hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True, random_state=seed
    ),
}

TABULAR_REG_BUILDERS: dict[str, Any] = {
    "ridge": lambda seed: Ridge(random_state=seed),
    "random_forest": lambda seed: RandomForestRegressor(n_estimators=100, random_state=seed),
    "extra_trees": lambda seed: ExtraTreesRegressor(n_estimators=100, random_state=seed),
    "hist_gb": lambda seed: HistGradientBoostingRegressor(random_state=seed),
    "mlp": lambda seed: MLPRegressor(
        hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True, random_state=seed
    ),
}


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run."""

    source: str
    target: str | None = None
    modality: str = "auto"  # auto | tabular | image
    task: str = "auto"  # auto | classification | regression
    models: list[str] = field(default_factory=list)
    test_size: float = 0.25
    seed: int = 42
    output_dir: str = ".siftml"
    max_failures: int = 60
    epochs: int = 5
    demo_mode: str | None = None  # None | tabular | vision


@dataclass
class BenchmarkResult:
    """Structured output returned by run_benchmark."""

    run_id: str
    modality: str
    task: str
    primary_metric: str
    class_names: list[str]
    feature_names: list[str]
    n_train: int
    n_val: int
    winner: str
    leaderboard: list[dict[str, Any]]
    failures: list[dict[str, Any]]
    disagreements: list[dict[str, Any]]
    feature_importances: list[dict[str, Any]]
    output_dir: str
    report_path: str
    results_path: str
    best_model_path: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark result to JSON-safe dict."""
        return asdict(self)


def _has_vision_stack() -> bool:
    return all(
        importlib.util.find_spec(pkg) is not None for pkg in ("torch", "torchvision", "timm")
    )


def _encode_pil_base64(img: Image.Image, size: tuple[int, int] = (128, 128)) -> str:
    thumb = img.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    thumb.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_image_features(img: Image.Image, grid: int = 4, size: int = 64) -> np.ndarray:
    """Extract fast spatial color + edge gradient descriptors for baseline vision mode."""
    rgb = (
        np.asarray(
            img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32
        )
        / 255.0
    )
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = np.sqrt(gx**2 + gy**2)

    cell = size // grid
    feats: list[float] = []
    for r in range(grid):
        for c in range(grid):
            patch_rgb = rgb[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            patch_g = grad[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            feats.extend(patch_rgb.mean(axis=(0, 1)).tolist())
            feats.extend(patch_rgb.std(axis=(0, 1)).tolist())
            feats.append(float(patch_g.mean()))
            feats.append(float(patch_g.std()))
    # Global color histogram (8 bins per channel)
    for ch in range(3):
        hist, _ = np.histogram(rgb[..., ch], bins=8, range=(0.0, 1.0), density=True)
        feats.extend(hist.tolist())
    return np.asarray(feats, dtype=np.float32)


def _compute_occlusion_saliency_b64(
    img: Image.Image,
    predict_proba_single: Any,
    target_class_idx: int,
    grid: int = 8,
) -> str:
    """Compute a model-agnostic occlusion saliency heatmap overlay as base64 PNG."""
    base_img = img.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    base_arr = np.asarray(base_img, dtype=np.float32)
    base_prob = float(predict_proba_single(base_img)[target_class_idx])

    heat = np.zeros((grid, grid), dtype=np.float32)
    step = 128 // grid
    mean_color = base_arr.mean(axis=(0, 1), keepdims=True)

    for r in range(grid):
        for c in range(grid):
            occ = base_arr.copy()
            occ[r * step : (r + 1) * step, c * step : (c + 1) * step] = mean_color
            occ_img = Image.fromarray(occ.astype(np.uint8))
            occ_prob = float(predict_proba_single(occ_img)[target_class_idx])
            heat[r, c] = max(0.0, base_prob - occ_prob)

    if heat.max() > 1e-8:
        heat = heat / heat.max()
    heat_img = Image.fromarray((heat * 255).astype(np.uint8)).resize(
        (128, 128), Image.Resampling.BILINEAR
    )
    heat_norm = np.asarray(heat_img, dtype=np.float32) / 255.0

    # Jet-like tint overlay (red hotspots on top of grayscale-tinted image)
    overlay = base_arr * 0.55
    overlay[..., 0] += heat_norm * 200.0
    overlay[..., 1] += (1.0 - np.abs(heat_norm - 0.5) * 2.0).clip(0.0, 1.0) * 90.0
    overlay[..., 2] += (1.0 - heat_norm) * 40.0
    overlay_img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    return _encode_pil_base64(overlay_img, size=(128, 128))


def _generate_synthetic_vision_dataset(root: Path, seed: int = 42) -> Path:
    """Create a realistic 3-class synthetic lesion/pattern image folder for zero-setup demos."""
    rng = np.random.default_rng(seed)
    classes = ["ring", "cross", "cluster"]
    root.mkdir(parents=True, exist_ok=True)

    for cls in classes:
        cls_dir = root / cls
        cls_dir.mkdir(exist_ok=True)
        for idx in range(28):
            bg = rng.integers(16, 44, size=(64, 64, 3), dtype=np.uint8)
            noise = rng.normal(0, 14, size=(64, 64, 3))
            arr = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
            draw = ImageDraw.Draw(img)
            cx = int(rng.integers(20, 44))
            cy = int(rng.integers(20, 44))
            r = int(rng.integers(9, 16))
            # Shared scan palette so models must use structure, plus realistic ambiguous cases
            base_tone = int(rng.integers(175, 235))
            tint = (base_tone, max(120, base_tone - 25), max(120, base_tone - 15))
            hard = idx % 6 == 0
            shape_to_draw = cls
            if hard:
                shape_to_draw = classes[(classes.index(cls) + 1) % len(classes)]
                r = max(6, r - 3)
            if shape_to_draw == "ring":
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=tint, width=3)
            elif shape_to_draw == "cross":
                draw.line((cx - r, cy, cx + r, cy), fill=tint, width=3)
                draw.line((cx, cy - r, cx, cy + r), fill=tint, width=3)
            else:
                for _ in range(5):
                    dx, dy = int(rng.integers(-r, r + 1)), int(rng.integers(-r, r + 1))
                    draw.ellipse((cx + dx - 3, cy + dy - 3, cx + dx + 3, cy + dy + 3), fill=tint)
            img.save(cls_dir / f"{cls}_{idx:03d}.png")
    return root


def _load_csv_dataset(
    csv_path: Path, target_col: str | None
) -> tuple[list[dict[str, Any]], np.ndarray, list[str], list[str], str]:
    """Load CSV data into feature records and target array."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV file {csv_path} has no header row.")
        rows = list(reader)

    if not rows:
        raise ValueError(f"CSV file {csv_path} contains no data rows.")

    col = target_col or reader.fieldnames[-1]
    if col not in reader.fieldnames:
        raise ValueError(f"Target column '{col}' not found in {reader.fieldnames}.")

    feature_cols = [c for c in reader.fieldnames if c != col]
    raw_targets = [row[col] for row in rows]

    # Detect classification vs regression
    numeric_vals: list[float] = []
    all_numeric = True
    for val in raw_targets:
        try:
            numeric_vals.append(float(val))
        except (TypeError, ValueError):
            all_numeric = False
            break

    if all_numeric and len(set(raw_targets)) > max(15, int(0.15 * len(rows))):
        task = "regression"
        y = np.asarray(numeric_vals, dtype=np.float64)
        class_names: list[str] = []
    else:
        task = "classification"
        unique_labels = sorted(set(raw_targets), key=str)
        label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        y = np.asarray([label_to_idx[val] for val in raw_targets], dtype=np.int64)
        class_names = [str(lbl) for lbl in unique_labels]

    return rows, y, feature_cols, class_names, task


def _build_tabular_matrix(
    rows: list[dict[str, Any]], feature_cols: list[str]
) -> tuple[np.ndarray, list[int], list[int]]:
    """Parse rows into a mixed object/numeric array and identify numeric vs categorical columns."""
    n_rows = len(rows)
    n_cols = len(feature_cols)
    numeric_cols: list[int] = []
    cat_cols: list[int] = []
    parsed: list[list[Any]] = [[None] * n_cols for _ in range(n_rows)]

    for c_idx, col_name in enumerate(feature_cols):
        col_vals = [r.get(col_name, "") for r in rows]
        non_empty = [v for v in col_vals if v not in ("", None, "NA", "null", "NaN")]
        is_num = True
        for v in non_empty:
            try:
                float(v)
            except (TypeError, ValueError):
                is_num = False
                break
        if is_num and non_empty:
            numeric_cols.append(c_idx)
            for r_idx, v in enumerate(col_vals):
                if v in ("", None, "NA", "null", "NaN"):
                    parsed[r_idx][c_idx] = np.nan
                else:
                    parsed[r_idx][c_idx] = float(v)
        else:
            cat_cols.append(c_idx)
            for r_idx, v in enumerate(col_vals):
                parsed[r_idx][c_idx] = "" if v is None else str(v)

    return np.asarray(parsed, dtype=object), numeric_cols, cat_cols


def _make_preprocessor(numeric_cols: list[int], cat_cols: list[int]) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[int]]] = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                numeric_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _estimate_model_size_kb(obj: Any) -> float:
    buf = io.BytesIO()
    pickle.dump(obj, buf)
    return round(len(buf.getvalue()) / 1024.0, 2)


def _run_tabular_benchmark(config: BenchmarkConfig, run_dir: Path) -> BenchmarkResult:
    if config.demo_mode == "tabular":
        X_raw, y_raw = make_classification(
            n_samples=600,
            n_features=12,
            n_informative=7,
            n_redundant=3,
            n_classes=3,
            class_sep=0.85,
            flip_y=0.06,
            random_state=config.seed,
        )
        feature_cols = [f"feature_{i}" for i in range(X_raw.shape[1])]
        rows = [
            {feature_cols[j]: float(X_raw[i, j]) for j in range(len(feature_cols))}
            for i in range(X_raw.shape[0])
        ]
        y = y_raw.astype(np.int64)
        class_names = ["class_0", "class_1", "class_2"]
        task = "classification"
    else:
        rows, y, feature_cols, class_names, task = _load_csv_dataset(
            Path(config.source), config.target
        )
        if config.task in ("classification", "regression"):
            task = config.task

    X_obj, numeric_cols, cat_cols = _build_tabular_matrix(rows, feature_cols)
    indices = np.arange(len(rows))
    stratify = y if task == "classification" and np.min(np.bincount(y)) >= 2 else None
    idx_train, idx_val = train_test_split(
        indices, test_size=config.test_size, random_state=config.seed, stratify=stratify
    )
    X_train, X_val = X_obj[idx_train], X_obj[idx_val]
    y_train, y_val = y[idx_train], y[idx_val]

    builders = TABULAR_CLF_BUILDERS if task == "classification" else TABULAR_REG_BUILDERS
    selected = config.models or list(builders.keys())
    unknown = [m for m in selected if m not in builders]
    if unknown:
        raise ValueError(f"Unknown tabular model(s): {unknown}. Available: {list(builders.keys())}")

    leaderboard: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}
    val_preds: dict[str, np.ndarray] = {}
    val_probs: dict[str, np.ndarray | None] = {}

    for name in selected:
        t0 = time.perf_counter()
        pipe = Pipeline(
            [
                ("prep", _make_preprocessor(numeric_cols, cat_cols)),
                ("model", builders[name](config.seed)),
            ]
        )
        pipe.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 3)

        preds = pipe.predict(X_val)
        probs = (
            pipe.predict_proba(X_val)
            if task == "classification" and hasattr(pipe, "predict_proba")
            else None
        )
        latency = measure_latency_ms(pipe.predict, X_val, len(X_val))

        if task == "classification":
            metrics = compute_classification_metrics(y_val, preds, probs, len(class_names))
        else:
            metrics = compute_regression_metrics(y_val, preds)

        entry = {
            "model": name,
            "train_seconds": train_sec,
            "size_kb": _estimate_model_size_kb(pipe),
            **latency,
            **metrics,
        }
        leaderboard.append(entry)
        trained_pipelines[name] = pipe
        val_preds[name] = np.asarray(preds)
        val_probs[name] = probs

    primary_metric = "f1_macro" if task == "classification" else "r2"
    leaderboard.sort(key=lambda r: r[primary_metric], reverse=True)
    winner = leaderboard[0]["model"]
    best_pipe = trained_pipelines[winner]

    best_model_path = run_dir / "best_model.pkl"
    with best_model_path.open("wb") as f:
        pickle.dump(best_pipe, f)

    # Permutation importance on validation set for the winning model
    perm = permutation_importance(best_pipe, X_val, y_val, n_repeats=5, random_state=config.seed)
    feature_importances = sorted(
        [
            {
                "feature": feature_cols[i],
                "importance_mean": round(float(perm.importances_mean[i]), 5),
                "importance_std": round(float(perm.importances_std[i]), 5),
            }
            for i in range(len(feature_cols))
        ],
        key=lambda x: x["importance_mean"],
        reverse=True,
    )

    failures: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    best_preds = val_preds[winner]
    best_probs = val_probs[winner]

    for local_i, orig_idx in enumerate(idx_val):
        row_preview = {k: rows[orig_idx][k] for k in feature_cols[:6]}
        model_votes = {}
        for m in selected:
            if task == "classification":
                model_votes[m] = class_names[int(val_preds[m][local_i])]
            else:
                model_votes[m] = round(float(val_preds[m][local_i]), 4)

        if task == "classification":
            actual = class_names[int(y_val[local_i])]
            predicted = class_names[int(best_preds[local_i])]
            is_error = int(best_preds[local_i]) != int(y_val[local_i])
            conf = float(np.max(best_probs[local_i])) if best_probs is not None else None
            err_score = (conf or 0.5) if is_error else 0.0
        else:
            actual = round(float(y_val[local_i]), 4)
            predicted = round(float(best_preds[local_i]), 4)
            err_score = abs(float(y_val[local_i]) - float(best_preds[local_i]))
            is_error = err_score > 0
            conf = None

        if is_error:
            failures.append(
                {
                    "sample_id": int(orig_idx),
                    "actual": actual,
                    "predicted": predicted,
                    "confidence": round(conf, 4) if conf is not None else None,
                    "error_score": round(err_score, 4),
                    "model_votes": model_votes,
                    "features": row_preview,
                }
            )
        if task == "classification" and len(set(model_votes.values())) > 1:
            disagreements.append(
                {
                    "sample_id": int(orig_idx),
                    "actual": actual,
                    "model_votes": model_votes,
                    "features": row_preview,
                }
            )

    failures.sort(key=lambda x: x["error_score"], reverse=True)
    failures = failures[: config.max_failures]
    disagreements = disagreements[: config.max_failures]

    return _finalize_outputs(
        config=config,
        run_dir=run_dir,
        modality="tabular",
        task=task,
        primary_metric=primary_metric,
        class_names=class_names,
        feature_names=feature_cols,
        n_train=len(idx_train),
        n_val=len(idx_val),
        winner=winner,
        leaderboard=leaderboard,
        failures=failures,
        disagreements=disagreements,
        feature_importances=feature_importances,
        best_model_path=best_model_path,
    )


def _load_image_folder(folder: Path) -> tuple[list[Path], np.ndarray, list[str]]:
    class_dirs = sorted([p for p in folder.iterdir() if p.is_dir()])
    if len(class_dirs) < 2:
        raise ValueError(f"Image folder '{folder}' must contain at least 2 class subdirectories.")
    class_names = [d.name for d in class_dirs]
    paths: list[Path] = []
    labels: list[int] = []
    for cls_idx, cls_dir in enumerate(class_dirs):
        files = sorted(
            [p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        )
        for fp in files:
            paths.append(fp)
            labels.append(cls_idx)
    if len(paths) < 6:
        raise ValueError(f"Found only {len(paths)} images in '{folder}'; need at least 6.")
    return paths, np.asarray(labels, dtype=np.int64), class_names


def _run_vision_benchmark(config: BenchmarkConfig, run_dir: Path) -> BenchmarkResult:
    if config.demo_mode == "vision":
        src_dir = _generate_synthetic_vision_dataset(run_dir / "demo_vision_data", seed=config.seed)
    else:
        src_dir = Path(config.source)

    paths, y, class_names = _load_image_folder(src_dir)
    indices = np.arange(len(paths))
    stratify = y if np.min(np.bincount(y)) >= 2 else None
    idx_train, idx_val = train_test_split(
        indices, test_size=config.test_size, random_state=config.seed, stratify=stratify
    )

    vision_models = {
        "fast_logreg": lambda seed: Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        ),
        "vision_rf": lambda seed: RandomForestClassifier(n_estimators=120, random_state=seed),
        "vision_extra_trees": lambda seed: ExtraTreesClassifier(
            n_estimators=120, random_state=seed
        ),
        "vision_mlp": lambda seed: Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(96, 48),
                        max_iter=500,
                        early_stopping=True,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }

    selected = config.models or list(vision_models.keys())
    # If user requested timm backbones when torch isn't installed, map cleanly or error clearly
    timm_requested = [m for m in selected if m not in vision_models]
    if timm_requested and not _has_vision_stack():
        raise ValueError(
            f"Models {timm_requested} require PyTorch/timm (`pip install 'siftml[vision]'`). "
            "Built-in zero-GPU vision baselines available without torch: "
            f"{list(vision_models.keys())}"
        )

    # Extract spatial + gradient features for built-in baselines
    X_all = np.stack([_extract_image_features(Image.open(p)) for p in paths], axis=0)
    X_train, X_val = X_all[idx_train], X_all[idx_val]
    y_train, y_val = y[idx_train], y[idx_val]

    leaderboard: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}
    val_preds: dict[str, np.ndarray] = {}
    val_probs: dict[str, np.ndarray] = {}

    for name in selected:
        if name not in vision_models:
            continue
        t0 = time.perf_counter()
        clf = vision_models[name](config.seed)
        clf.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 3)

        preds = clf.predict(X_val)
        probs = clf.predict_proba(X_val)
        latency = measure_latency_ms(clf.predict, X_val, len(X_val))
        metrics = compute_classification_metrics(y_val, preds, probs, len(class_names))

        leaderboard.append(
            {
                "model": name,
                "train_seconds": train_sec,
                "size_kb": _estimate_model_size_kb(clf),
                **latency,
                **metrics,
            }
        )
        trained_models[name] = clf
        val_preds[name] = np.asarray(preds)
        val_probs[name] = np.asarray(probs)

    primary_metric = "f1_macro"
    leaderboard.sort(key=lambda r: r[primary_metric], reverse=True)
    winner = leaderboard[0]["model"]
    best_model = trained_models[winner]

    best_model_path = run_dir / "best_model.pkl"
    with best_model_path.open("wb") as f:
        pickle.dump(best_model, f)

    def predict_single_pil(img: Image.Image) -> np.ndarray:
        feat = _extract_image_features(img).reshape(1, -1)
        return best_model.predict_proba(feat)[0]

    failures: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    best_preds = val_preds[winner]
    best_probs = val_probs[winner]

    for local_i, orig_idx in enumerate(idx_val):
        img_path = paths[orig_idx]
        model_votes = {m: class_names[int(val_preds[m][local_i])] for m in trained_models}
        actual = class_names[int(y_val[local_i])]
        predicted_idx = int(best_preds[local_i])
        predicted = class_names[predicted_idx]
        conf = float(np.max(best_probs[local_i]))

        if predicted_idx != int(y_val[local_i]):
            pil_img = Image.open(img_path)
            failures.append(
                {
                    "sample_id": int(orig_idx),
                    "file": img_path.name,
                    "actual": actual,
                    "predicted": predicted,
                    "confidence": round(conf, 4),
                    "error_score": round(conf, 4),
                    "model_votes": model_votes,
                    "image_b64": _encode_pil_base64(pil_img),
                    "saliency_b64": _compute_occlusion_saliency_b64(
                        pil_img, predict_single_pil, predicted_idx
                    ),
                }
            )
        if len(set(model_votes.values())) > 1:
            disagreements.append(
                {
                    "sample_id": int(orig_idx),
                    "file": img_path.name,
                    "actual": actual,
                    "model_votes": model_votes,
                }
            )

    failures.sort(key=lambda x: x["error_score"], reverse=True)
    failures = failures[: config.max_failures]
    disagreements = disagreements[: config.max_failures]

    return _finalize_outputs(
        config=config,
        run_dir=run_dir,
        modality="image",
        task="classification",
        primary_metric=primary_metric,
        class_names=class_names,
        feature_names=[],
        n_train=len(idx_train),
        n_val=len(idx_val),
        winner=winner,
        leaderboard=leaderboard,
        failures=failures,
        disagreements=disagreements,
        feature_importances=[],
        best_model_path=best_model_path,
    )


def _finalize_outputs(
    *,
    config: BenchmarkConfig,
    run_dir: Path,
    modality: str,
    task: str,
    primary_metric: str,
    class_names: list[str],
    feature_names: list[str],
    n_train: int,
    n_val: int,
    winner: str,
    leaderboard: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    disagreements: list[dict[str, Any]],
    feature_importances: list[dict[str, Any]],
    best_model_path: Path,
) -> BenchmarkResult:
    results_path = run_dir / "results.json"
    report_path = run_dir / "report.md"

    result = BenchmarkResult(
        run_id=run_dir.name,
        modality=modality,
        task=task,
        primary_metric=primary_metric,
        class_names=class_names,
        feature_names=feature_names,
        n_train=n_train,
        n_val=n_val,
        winner=winner,
        leaderboard=leaderboard,
        failures=failures,
        disagreements=disagreements,
        feature_importances=feature_importances,
        output_dir=str(run_dir),
        report_path=str(report_path),
        results_path=str(results_path),
        best_model_path=str(best_model_path),
    )

    results_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    lines = [
        f"# siftml Benchmark Report ({result.run_id})",
        "",
        f"- **Modality:** `{modality}` | **Task:** `{task}`",
        f"- **Split:** {n_train} train / {n_val} validation",
        f"- **Winner:** `{winner}` (ranked by `{primary_metric}`)",
        "",
        "## Leaderboard",
        "",
    ]
    if task == "classification":
        lines.append("| Model | F1 Macro | Accuracy | ROC-AUC | ECE | p50 (ms) | Size (KB) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in leaderboard:
            auc = f"{r['roc_auc']:.4f}" if r.get("roc_auc") is not None else "n/a"
            ece = f"{r['ece']:.4f}" if r.get("ece") is not None else "n/a"
            lines.append(
                f"| `{r['model']}` | {r['f1_macro']:.4f} | {r['accuracy']:.4f} | "
                f"{auc} | {ece} | {r['p50_ms']:.3f} | {r['size_kb']:.1f} |"
            )
    else:
        lines.append("| Model | R2 | RMSE | MAE | p50 (ms) | Size (KB) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for r in leaderboard:
            lines.append(
                f"| `{r['model']}` | {r['r2']:.4f} | {r['rmse']:.4f} | {r['mae']:.4f} | "
                f"{r['p50_ms']:.3f} | {r['size_kb']:.1f} |"
            )

    lines.extend(
        [
            "",
            "## Failure & Disagreement Summary",
            (
                f"- Flagged **{len(failures)}** validation failures and "
                f"**{len(disagreements)}** model-disagreement cases."
            ),
            "",
            "## Next Step: Compress & Deploy the Winner",
            "```bash",
            f"uvx crushml {best_model_path}",
            "```",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return result


def run_benchmark(config: BenchmarkConfig) -> BenchmarkResult:
    """Execute a benchmark run for tabular CSV, image folder, or built-in demos."""
    run_id = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(config.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    modality = config.modality
    if config.demo_mode == "vision":
        modality = "image"
    elif config.demo_mode == "tabular":
        modality = "tabular"
    elif modality == "auto":
        src = Path(config.source)
        if src.is_dir():
            modality = "image"
        elif src.is_file() and src.suffix.lower() == ".csv":
            modality = "tabular"
        else:
            raise ValueError(
                f"Cannot infer modality from '{config.source}'. "
                "Pass a .csv file, an image folder, or --demo."
            )

    if modality == "image":
        return _run_vision_benchmark(config, run_dir)
    if modality == "tabular":
        return _run_tabular_benchmark(config, run_dir)
    raise ValueError(f"Unsupported modality: {modality}")
