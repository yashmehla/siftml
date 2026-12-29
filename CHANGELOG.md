# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-12-29

### Added
- Multi-model tabular benchmarking (classification & regression) with automatic preprocessing.
- Built-in zero-GPU image classification arena with occlusion saliency heatmaps on misclassified inputs.
- Calibration (`ECE`), `ROC-AUC`, `p50`/`p95` latency, permutation importance, and model-disagreement extraction.
- FastAPI + interactive dark-mode local web dashboard (`--ui` and `siftml ui`).
- Markdown report, JSON artifact, and `best_model.pkl` export with `crushml` handoff.
