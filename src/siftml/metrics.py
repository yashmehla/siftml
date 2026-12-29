"""Evaluation metrics, calibration, and inference latency utilities."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def expected_calibration_error(
    y_true_idx: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) for multiclass probabilities."""
    if probs.size == 0:
        return 0.0
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true_idx).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_idx)
    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return round(float(ece), 5)


def compute_classification_metrics(
    y_true_idx: np.ndarray,
    y_pred_idx: np.ndarray,
    probs: np.ndarray | None,
    n_classes: int,
) -> dict[str, Any]:
    """Compute classification metrics and confusion matrix."""
    acc = float(accuracy_score(y_true_idx, y_pred_idx))
    f1_macro = float(f1_score(y_true_idx, y_pred_idx, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true_idx, y_pred_idx, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true_idx, y_pred_idx, labels=list(range(n_classes))).tolist()

    roc_auc: float | None = None
    ece: float | None = None
    if probs is not None and probs.shape[0] == len(y_true_idx):
        ece = expected_calibration_error(y_true_idx, probs)
        try:
            if n_classes == 2 and probs.shape[1] >= 2:
                roc_auc = round(float(roc_auc_score(y_true_idx, probs[:, 1])), 5)
            elif n_classes > 2 and len(np.unique(y_true_idx)) == n_classes:
                roc_auc = round(
                    float(roc_auc_score(y_true_idx, probs, multi_class="ovr", average="macro")),
                    5,
                )
        except ValueError:
            roc_auc = None

    return {
        "accuracy": round(acc, 5),
        "f1_macro": round(f1_macro, 5),
        "f1_weighted": round(f1_weighted, 5),
        "roc_auc": roc_auc,
        "ece": ece,
        "confusion_matrix": cm,
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute regression metrics (RMSE, MAE, R2)."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "r2": round(r2, 5),
    }


def measure_latency_ms(
    predict_fn: Callable[[Any], Any],
    sample_batch: Any,
    n_samples: int,
    runs: int = 12,
) -> dict[str, float]:
    """Measure p50 and p95 per-sample inference latency in milliseconds."""
    # Warm up once
    predict_fn(sample_batch)
    latencies: list[float] = []
    denom = max(n_samples, 1)
    for _ in range(max(runs, 3)):
        t0 = time.perf_counter()
        predict_fn(sample_batch)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms / denom)
    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }
