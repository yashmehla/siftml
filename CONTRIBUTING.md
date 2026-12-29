# Contributing to siftml

Thank you for considering contributing to **siftml**!

## Local Setup

```bash
git clone https://github.com/yashmehla/siftml.git
cd siftml
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -e ".[dev]"
```

## Running Checks Locally

Before opening a pull request, run the exact same checks executed in CI:

```bash
ruff format --check src tests
ruff check src tests
pytest -v
siftml run --demo --output /tmp/siftml-smoke
```

To auto-format code before committing:

```bash
ruff format src tests
```

## CI & Workflow Checks

Every push to `main` and every pull request runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml) across **Python 3.10, 3.11, and 3.12**:

1. **Formatting (`ruff format --check src tests`)** — verifies consistent code style.
2. **Linting (`ruff check src tests`)** — checks imports, bugs (`B`), pyupgrade (`UP`), and line length.
3. **Unit & API Tests (`pytest -v`)** — validates tabular/regression/vision benchmarks, CLI commands, and FastAPI endpoints.
4. **CLI Smoke Test (`siftml run --demo`)** — confirms end-to-end execution works after installing the package.

Tag pushes (`v*`) run [`.github/workflows/release.yml`](.github/workflows/release.yml) to build wheels/tarballs and publish a GitHub Release.

## Pull Request Template & Process

When opening a pull request, GitHub will pre-populate the [Pull Request Template](.github/PULL_REQUEST_TEMPLATE.md):

1. Fill out **Summary**, **Type of Change**, **Related Issue**, and **How It Was Tested**.
2. Confirm all items under **Workflow & Quality Checklist** pass locally.
3. Keep PRs focused, include tests in `tests/` for new behavior, and update `README.md` if CLI flags or outputs change.
