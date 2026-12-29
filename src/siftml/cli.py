"""Command-line interface for siftml."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from siftml import __version__
from siftml.engine import BenchmarkConfig, run_benchmark
from siftml.server import serve_dashboard

app = typer.Typer(
    name="siftml",
    help="One-command ML model arena & failure explorer.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _print_leaderboard(result_dict: dict) -> None:
    task = result_dict["task"]
    table = Table(title=f"siftml Arena — {result_dict['modality']} ({task})")
    table.add_column("Model", style="bold cyan")
    if task == "classification":
        table.add_column("F1 Macro", justify="right")
        table.add_column("Accuracy", justify="right")
        table.add_column("ROC-AUC", justify="right")
        table.add_column("ECE", justify="right")
    else:
        table.add_column("R2", justify="right")
        table.add_column("RMSE", justify="right")
        table.add_column("MAE", justify="right")
    table.add_column("p50 (ms)", justify="right")
    table.add_column("Size (KB)", justify="right")

    for idx, row in enumerate(result_dict["leaderboard"]):
        label = f"{row['model']} ★" if idx == 0 else row["model"]
        if task == "classification":
            auc = f"{row['roc_auc']:.4f}" if row.get("roc_auc") is not None else "n/a"
            ece = f"{row['ece']:.4f}" if row.get("ece") is not None else "n/a"
            table.add_row(
                label,
                f"{row['f1_macro']:.4f}",
                f"{row['accuracy']:.4f}",
                auc,
                ece,
                f"{row['p50_ms']:.3f}",
                f"{row['size_kb']:.1f}",
            )
        else:
            table.add_row(
                label,
                f"{row['r2']:.4f}",
                f"{row['rmse']:.4f}",
                f"{row['mae']:.4f}",
                f"{row['p50_ms']:.3f}",
                f"{row['size_kb']:.1f}",
            )
    console.print(table)


@app.command()
def run(
    source: str = typer.Argument(
        "", help="Path to CSV file or image class folder (omit with --demo)."
    ),
    target: str | None = typer.Option(
        None, "--target", "-t", help="Target column name for CSV datasets."
    ),
    modality: str = typer.Option("auto", "--modality", "-m", help="auto | tabular | image"),
    task: str = typer.Option("auto", "--task", help="auto | classification | regression"),
    models: str | None = typer.Option(
        None, "--models", help="Comma-separated model names to compare."
    ),
    test_size: float = typer.Option(0.25, "--test-size", help="Validation split fraction."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
    output_dir: str = typer.Option(
        ".siftml", "--output", "-o", help="Directory for reports & artifacts."
    ),
    demo: bool = typer.Option(False, "--demo", help="Run a built-in tabular demo benchmark."),
    demo_vision: bool = typer.Option(
        False, "--demo-vision", help="Run a built-in synthetic vision demo."
    ),
    ui: bool = typer.Option(
        False, "--ui", help="Open interactive local web dashboard after benchmarking."
    ),
    port: int = typer.Option(8484, "--port", help="Port for --ui dashboard."),
) -> None:
    """Benchmark candidate models, analyze failures, and export the winner."""
    demo_mode = "vision" if demo_vision else ("tabular" if demo else None)
    if not demo_mode and not source:
        console.print("[red]Error:[/red] Provide a CSV/folder path or pass --demo / --demo-vision.")
        raise typer.Exit(code=2)

    model_list = [m.strip() for m in models.split(",") if m.strip()] if models else []
    config = BenchmarkConfig(
        source=source,
        target=target,
        modality=modality,
        task=task,
        models=model_list,
        test_size=test_size,
        seed=seed,
        output_dir=output_dir,
        demo_mode=demo_mode,
    )

    with console.status("[bold cyan]Running siftml benchmark arena...[/bold cyan]"):
        result = run_benchmark(config)

    _print_leaderboard(result.to_dict())
    console.print(
        Panel.fit(
            f"[bold green]Winner:[/bold green] {result.winner}\n"
            f"[bold]Failures flagged:[/bold] {len(result.failures)} | "
            f"[bold]Model disagreements:[/bold] {len(result.disagreements)}\n"
            f"[bold]Report:[/bold] {result.report_path}\n"
            f"[bold]Model:[/bold] {result.best_model_path}\n\n"
            f"[dim]Next step — compress for edge/browser:[/dim]\n"
            f"[cyan]uvx crushml {result.best_model_path}[/cyan]",
            title="siftml Summary",
        )
    )

    if ui:
        console.print(
            f"[bold cyan]Dashboard running at http://127.0.0.1:{port} (Ctrl+C to stop)[/bold cyan]"
        )
        serve_dashboard(Path(result.results_path), port=port, open_browser=True)


@app.command()
def ui(
    results_file: Path = typer.Argument(..., help="Path to an existing results.json file."),
    port: int = typer.Option(8484, "--port", help="Port for local dashboard."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not auto-open browser."),
) -> None:
    """Launch the interactive web UI for a saved results.json."""
    if not results_file.exists():
        console.print(f"[red]File not found:[/red] {results_file}")
        raise typer.Exit(code=1)
    console.print(f"[bold cyan]Serving {results_file} at http://127.0.0.1:{port}[/bold cyan]")
    serve_dashboard(results_file, port=port, open_browser=not no_browser)


@app.command()
def version() -> None:
    """Print the siftml version."""
    console.print(f"siftml {__version__}")


if __name__ == "__main__":
    app()
