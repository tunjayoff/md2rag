"""Embedding command."""

from pathlib import Path
from typing import Optional
import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn
import time

from ..services.embedding_service import EmbeddingService
from ..utils import load_json_data, save_json_data

console = Console()


def embed_cmd(
    input_path: Path,
    output_path: Optional[Path] = None,
    model: str = 'Qwen/Qwen3-Embedding-8B',
    api_key: Optional[str] = None,
    batch_size: int = 100,
    output_format: Optional[str] = None,
    keep_original: bool = False
) -> None:
    """Add embeddings to JSON/JSONL data."""
    try:
        from openai import OpenAI
    except ImportError:
        console.print("[red]✗ openai package required. Install: pip install openai[/]")
        return

    if not api_key:
        console.print("[red]✗ API key required. Set DEEPINFRA_API_KEY environment variable or use --api-key[/]")
        return

    input_format = 'jsonl' if input_path.suffix == '.jsonl' else 'json'
    output_format = output_format if output_format else input_format

    if not output_path:
        output_path = Path("output/embeddings") / f"{input_path.stem}_embeddings.{output_format}"
    else:
        output_path = Path(output_path)

    console.print(Panel.fit(
        f"[bold cyan]Embedding Generation[/]\n"
        f"[dim]Input:[/] {input_path.name}\n"
        f"[dim]Model:[/] {model}\n"
        f"[dim]Batch:[/] {batch_size}\n"
        f"[dim]Format:[/] {input_format} → {output_format}\n"
        f"[dim]Keep Original:[/] {'Yes' if keep_original else 'No'}",
        border_style="cyan"
    ))

    # Load data
    data = load_json_data(input_path)

    # Initialize service
    service = EmbeddingService(api_key=api_key, model=model)

    # Add embeddings
    with Progress(
        SpinnerColumn(),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        refresh_per_second=10  # Daha sık güncelleme
    ) as progress:
        task = progress.add_task(f"[cyan]Generating embeddings...", total=len(data))

        def progress_callback(completed: int):
            progress.update(task, completed=completed)
            time.sleep(0.1)  # Küçük delay

        result_data = service.add_embeddings_to_data(
            data=data,
            batch_size=batch_size,
            keep_original=keep_original,
            progress_callback=progress_callback
        )

    # Save result
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_json_data(result_data, output_path)

    embedding_size = len(result_data[0]['embedding']) if result_data and result_data[0]['embedding'] else 0

    console.print(Panel.fit(
        f"[bold green]✓ Embedding Complete[/]\n"
        f"[dim]Records:[/] {len(result_data)}\n"
        f"[dim]Vector Size:[/] {embedding_size}\n"
        f"[dim]Format:[/] {output_format}\n"
        f"[dim]Output:[/] [cyan]{output_path.absolute()}[/]",
        border_style="green"
    ))