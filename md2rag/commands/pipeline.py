"""Pipeline command for full processing."""

from pathlib import Path
from typing import Optional
import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from ..core.markdown_processor import MarkdownProcessor
from ..core.text_processor import TextProcessor
from ..services.embedding_service import EmbeddingService
from ..utils import save_json_data

console = Console()


def pipeline_cmd(
    input_path: Path,
    depth: int = 6,
    normalize: bool = True,
    output_format: str = 'jsonl',
    book_title: str = 'Unknown',
    rename_headers: bool = False
) -> Path:
    """Run full pipeline: split → normalize."""
    # Extract book title from filename if not provided
    if book_title == 'Unknown':
        stem = input_path.stem
        parts = stem.split('_')
        if len(parts) > 1:
            # Join parts and format "CiltX" to "Cilt X"
            book_title = ' '.join(parts).replace('Cilt', 'Cilt ')
        else:
            book_title = stem
    console.print(Panel.fit(
        f"[bold cyan]Pipeline Processing[/]\n"
        f"[dim]File:[/] {input_path.name}\n"
        f"[dim]Depth:[/] {depth} | [dim]Format:[/] {output_format} | [dim]Normalize:[/] {'✓' if normalize else '✗'}\n"
        f"[dim]Headers:[/] {'renamed' if rename_headers else 'original'}",
        border_style="cyan"
    ))

    temp_dir = Path("temp_pipeline")
    temp_dir.mkdir(exist_ok=True)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:

        # Step 1: Split
        task1 = progress.add_task("[cyan]Step 1/2: Splitting markdown...", total=None)
        split_output = temp_dir / "split.json"

        records = MarkdownProcessor.process_markdown_file(
            input_path=input_path,
            depth=depth,
            book_title=book_title,
            rename_headers=rename_headers,
            filter_empty=True
        )

        save_json_data(records, split_output)
        progress.update(task1, completed=True)
        console.print(f"  [green]✓[/] {len(records)} sections created")

        # Step 2: Normalize
        task2 = progress.add_task("[cyan]Step 2/2: Normalizing text...", total=None)

        # Generate output filename
        filename_parts = [input_path.stem, f"depth{depth}"]
        if normalize:
            filename_parts.append("normalized")
        else:
            filename_parts.append("raw")
        if rename_headers:
            filename_parts.append("renamed")
        else:
            filename_parts.append("original")

        final_filename = "_".join(filename_parts) + f".{output_format}"
        final_output = Path("output/split") / final_filename
        final_output.parent.mkdir(parents=True, exist_ok=True)

        if normalize:
            for entry in records:
                if 'text' in entry:
                    entry['text'] = TextProcessor.normalize_text(entry['text'])

            save_json_data(records, final_output)
            progress.update(task2, completed=True)
            console.print(f"  [green]✓[/] {len(records)} entries normalized")
        else:
            save_json_data(records, final_output)
            progress.update(task2, completed=True)
            console.print(f"  [yellow]⊘[/] Normalization skipped")

    console.print(Panel.fit(
        f"[bold green]✓ Pipeline Complete[/]\n"
        f"[dim]Total:[/] {len(records)} entries\n"
        f"[dim]Output:[/] [cyan]{final_output.absolute()}[/]",
        border_style="green"
    ))

    # Cleanup
    import shutil
    shutil.rmtree(temp_dir)

    return final_output