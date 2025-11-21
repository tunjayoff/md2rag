"""Split markdown command."""

from pathlib import Path
from typing import Optional
import click
from rich.console import Console
from rich.panel import Panel

from ..core.markdown_processor import MarkdownProcessor
from ..utils import save_json_data

console = Console()


def split_cmd(
    input_path: Path,
    depth: int = 6,
    output_path: Optional[Path] = None,
    output_format: str = 'jsonl',
    book_title: str = 'Unknown',
    rename_headers: bool = False,
    filter_empty: bool = True
) -> None:
    """Split markdown file into sections."""
    if not output_path:
        output_path = Path("output/split") / f"{input_path.stem}_depth{depth}_raw{'_renamed' if rename_headers else ''}.{output_format}"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    text = input_path.read_text(encoding='utf-8')
    lines = text.splitlines()

    headings = MarkdownProcessor.find_headings(lines)
    if not headings:
        console.print("[red]❌ No headings found[/]")
        return

    console.print(f"📄 File: {input_path}")
    console.print(f"🔍 Depth: {depth}")
    console.print(f"📊 Headings: {len([h for h in headings if h['level'] <= depth])}")

    records = MarkdownProcessor.process_markdown_file(
        input_path=input_path,
        depth=depth,
        book_title=book_title,
        rename_headers=rename_headers,
        filter_empty=filter_empty
    )

    save_json_data(records, output_path)

    console.print(Panel.fit(
        f"[bold green]✓ Split Complete[/]\n"
        f"[dim]Sections:[/] {len(records)}\n"
        f"[dim]Depth:[/] {depth}\n"
        f"[dim]Headers:[/] {'renamed' if rename_headers else 'original'}\n"
        f"[dim]Output:[/] [cyan]{output_path.absolute()}[/]",
        border_style="green"
    ))