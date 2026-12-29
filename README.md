<div align="center">

# siftml

**One-command ML model arena & failure explorer.**  
Compare candidate models, measure calibration & latency, inspect misclassifications with saliency overlays, and export the winner.

[![CI](https://github.com/yashmehla/siftml/actions/workflows/ci.yml/badge.svg)](https://github.com/yashmehla/siftml/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/siftml.svg)](https://pypi.org/project/siftml/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Good First Issues](https://img.shields.io/github/issues/yashmehla/siftml/good%20first%20issue?label=good%20first%20issues&color=7057ff)](https://github.com/yashmehla/siftml/labels/good%20first%20issue)
[![Help Wanted](https://img.shields.io/github/issues/yashmehla/siftml/help%20wanted?label=help%20wanted&color=008672)](https://github.com/yashmehla/siftml/labels/help%20wanted)

</div>

<p align="center">
  <img src="https://raw.githubusercontent.com/yashmehla/siftml/main/docs/dashboard.png" alt="siftml Model Arena & Error Diagnostics Dashboard" width="100%" />
</p>

---

## Why `siftml`?

Training models is easy. Knowing **which model is actually better** (accuracy, F1, ROC-AUC, calibration error, latency, model size) and **why it still gets specific examples wrong** usually takes hundreds of lines of boilerplate notebooks.

`siftml` collapses that entire workflow into **one command**:

```bash
# Try it immediately with zero setup (tabular or vision):
uvx siftml run --demo --ui
uvx siftml run --demo-vision --ui
```

---

## Features

- **Zero-config Tabular Arena (`CSV`):** Automatically detects classification vs. regression, handles numeric & categorical preprocessing, and benchmarks `LogisticRegression` / `Ridge`, `RandomForest`, `ExtraTrees`, `HistGradientBoosting`, and `MLP`.
- **Vision Arena (`image folder`):** Evaluates image classification datasets out of the box with zero GPU required, and generates **occlusion saliency heatmaps** on every misclassified image (or Grad-CAM when installed with `[vision]`).
- **Calibration & Latency:** Reports Expected Calibration Error (`ECE`), `p50`/`p95` per-sample inference latency, and serialized model size alongside accuracy/F1/ROC-AUC.
- **Failure & Disagreement Explorer (Local Web UI):** Inspect overconfident mistakes, feature importances, confusion matrices, and exact samples where candidate models disagreed.
- **Seamless `crushml` Handoff:** Exports `best_model.pkl` + `report.md` + `results.json`, ready to compress for CPU or browser deployment with [`crushml`](https://github.com/yashmehla/crushml).

---

## Installation

```bash
# Run without installing globally (recommended)
uvx siftml run --demo --ui

# Or install with pip / pipx
pip install siftml

# Optional PyTorch + timm + Grad-CAM support for deep CNN backbones
pip install "siftml[vision]"
```

---

## Usage

### Tabular CSV (Classification or Regression)

```bash
siftml run dataset.csv --target label --ui
```

Select specific models:

```bash
siftml run dataset.csv --target price --models ridge,random_forest,hist_gb
```

### Image Folder (`class_a/`, `class_b/`, ...)

```bash
siftml run ./mri_dataset --modality image --ui
```

### Re-open a Saved Benchmark Dashboard

```bash
siftml ui .siftml/20261229-224500/results.json
```

---

## Architecture

```mermaid
flowchart LR
    A[CSV / Image Folder] --> B[Unified Split & Preprocessing]
    B --> C[Multi-Model Arena]
    C --> D[Metrics: F1, AUC, ECE, p50/p95 ms, Size]
    C --> E[Failure & Disagreement Extraction]
    E --> F[Saliency Heatmaps / Permutation Importance]
    D & F --> G[report.md + results.json + best_model.pkl]
    G --> H[Local Web UI]
    G -.-> I[uvx crushml best_model.pkl]
```

---

## Development

```bash
git clone https://github.com/yashmehla/siftml.git
cd siftml
pip install -e ".[dev]"
pytest
ruff check src tests
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on submitting issues and pull requests.

## Contributing & Roadmap (`v0.2.0`)

Pull requests are very welcome! Check out our open contributor-friendly issues:

- [`good first issue`](https://github.com/yashmehla/siftml/labels/good%20first%20issue) — newcomer-friendly tasks (e.g., `PR-AUC` metric, dashboard preference persistence)
- [`help wanted`](https://github.com/yashmehla/siftml/labels/help%20wanted) — `v0.2.0` features (`--cv` cross-validation, `XGBoost`/`LightGBM` support, real PyTorch/`timm` + Grad-CAM backend)
- [GitHub Discussions](https://github.com/yashmehla/siftml/discussions) — ideas, feedback, and Q&A

---

## License

MIT © [Yash Mehla](https://github.com/yashmehla)
