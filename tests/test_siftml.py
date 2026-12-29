"""Tests for siftml benchmarking engine, CLI, and FastAPI UI."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path

import httpx
from typer.testing import CliRunner

from siftml.cli import app
from siftml.engine import BenchmarkConfig, run_benchmark
from siftml.server import create_app


def test_tabular_demo_run(tmp_path: Path) -> None:
    cfg = BenchmarkConfig(source="", demo_mode="tabular", output_dir=str(tmp_path))
    res = run_benchmark(cfg)

    assert res.modality == "tabular"
    assert res.task == "classification"
    assert len(res.leaderboard) == 5
    assert Path(res.results_path).exists()
    assert Path(res.report_path).exists()
    assert Path(res.best_model_path).exists()
    assert len(res.feature_importances) == 12


def test_csv_regression_run(tmp_path: Path) -> None:
    csv_file = tmp_path / "housing.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["area", "rooms", "neighborhood", "price"])
        for i in range(60):
            area = 600 + i * 25
            rooms = 1 + (i % 5)
            nb = ["north", "south", "west"][i % 3]
            price = area * 120 + rooms * 15000 + (10000 if nb == "north" else 0)
            writer.writerow([area, rooms, nb, price])

    cfg = BenchmarkConfig(
        source=str(csv_file),
        target="price",
        models=["ridge", "random_forest"],
        output_dir=str(tmp_path / "out"),
    )
    res = run_benchmark(cfg)
    assert res.task == "regression"
    assert res.primary_metric == "r2"
    assert len(res.leaderboard) == 2


def test_vision_demo_run(tmp_path: Path) -> None:
    cfg = BenchmarkConfig(
        source="",
        demo_mode="vision",
        models=["fast_logreg", "vision_rf"],
        output_dir=str(tmp_path),
    )
    res = run_benchmark(cfg)
    assert res.modality == "image"
    assert res.class_names == ["cluster", "cross", "ring"]
    assert len(res.leaderboard) == 2
    for fail in res.failures:
        assert fail["image_b64"].startswith("data:image/png;base64,")
        assert fail["saliency_b64"].startswith("data:image/png;base64,")


def test_cli_demo_and_dashboard_api(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["run", "--demo", "--output", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "siftml Summary" in result.output

    results_files = list(tmp_path.glob("*/results.json"))
    assert len(results_files) == 1

    fastapi_app = create_app(results_files[0])

    async def check_endpoints() -> None:
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp_html = await client.get("/")
            assert resp_html.status_code == 200
            assert "siftml" in resp_html.text

            resp_api = await client.get("/api/results")
            assert resp_api.status_code == 200
            payload = json.loads(resp_api.text)
            assert payload["winner"] in {"logreg", "random_forest", "extra_trees", "hist_gb", "mlp"}

    asyncio.run(check_endpoints())
