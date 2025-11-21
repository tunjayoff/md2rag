"""CLI commands for md2rag."""

from pathlib import Path
from typing import Optional
import click
from rich.console import Console
from rich.panel import Panel

from ..config import config_manager
from ..core.markdown_processor import MarkdownProcessor
from ..core.text_processor import TextProcessor
from ..services.embedding_service import EmbeddingService
from ..services.qdrant_service import QdrantService
from ..utils import load_json_data, save_json_data, merge_embeddings

console = Console()


@click.group()
@click.version_option(version='1.0.0', prog_name='md2rag')
@click.option('--config', type=click.Path(exists=True), help='Custom config file path')
@click.pass_context
def cli(ctx, config):
    """md2rag - Markdown to RAG-ready JSON/JSONL converter"""
    ctx.ensure_object(dict)
    config_path = Path(config) if config else None
    ctx.obj['config'] = config_manager.load_config(config_path)


@cli.command('normalize')
@click.argument('input', type=click.Path(exists=True))
@click.option('-o', '--output', type=click.Path(), help='Output file')
@click.option('--format', type=click.Choice(['json', 'jsonl']), help='Output format')
@click.pass_context
def normalize_cmd(ctx, input, output, format):
    """Normalize text in JSON/JSONL file"""
    input_path = Path(input)

    # Determine formats
    input_format = 'jsonl' if input_path.suffix == '.jsonl' else 'json'
    output_format = format if format else input_format

    # Set output path
    if not output:
        output_path = input_path.with_stem(f"{input_path.stem}_normalized")
        output_path = output_path.with_suffix(f'.{output_format}')
    else:
        output_path = Path(output)

    console.print(f"📖 Loading: {input_path}")

    # Load data
    data = load_json_data(input_path)

    console.print(f"🔄 Normalizing {len(data)} entries...")

    # Normalize texts
    for entry in data:
        if 'text' in entry:
            entry['text'] = TextProcessor.normalize_text(entry['text'])

    console.print(f"💾 Saving: {output_path}")

    # Save data
    save_json_data(data, output_path)

    console.print(Panel.fit(
        f"[bold green]✓ Normalization Complete[/]\n"
        f"[dim]Processed:[/] {len(data)} entries\n"
        f"[dim]Format:[/] {input_format} → {output_format}\n"
        f"[dim]Output:[/] [cyan]{output_path.absolute()}[/]",
        border_style="green"
    ))