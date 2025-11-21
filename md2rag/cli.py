#!/usr/bin/env python3
"""md2rag - Refactored CLI entry point."""

import click
from pathlib import Path
from rich.console import Console

from .config import config_manager
from .commands.normalize import normalize_cmd
from .commands.split import split_cmd
from .commands.pipeline import pipeline_cmd
from .commands.embed import embed_cmd
from .commands.qdrant_upload import qdrant_upload
from .commands.update_pages import update_pages_cmd
from .commands.interactive import interactive
from .commands.audit_pages import audit_pages

console = Console()

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed, continue without it


@click.group()
@click.version_option(version='1.0.0', prog_name='md2rag')
@click.option('--config', type=click.Path(exists=True), help='Custom config file path')
@click.pass_context
def cli(ctx, config):
    """md2rag - Markdown to RAG-ready JSON/JSONL converter (Refactored)"""
    ctx.ensure_object(dict)
    config_path = Path(config) if config else None
    ctx.obj['config'] = config_manager.load_config(config_path)


@cli.command('normalize')
@click.argument('input', type=click.Path(exists=True))
@click.option('-o', '--output', type=click.Path(), help='Output file')
@click.option('--format', type=click.Choice(['json', 'jsonl']), help='Output format')
@click.pass_context
def normalize(ctx, input, output, format):
    """Normalize text in JSON/JSONL file"""
    normalize_cmd.callback(
        input=Path(input),
        output=Path(output) if output else None,
        format=format
    )


@cli.command('split')
@click.argument('input', type=click.Path(exists=True))
@click.option('-d', '--depth', type=int, default=6, help='Section depth (1-6)')
@click.option('-o', '--output', type=click.Path(), help='Output file')
@click.option('--format', type=click.Choice(['json', 'jsonl']), default='jsonl', help='Output format')
@click.option('--book-title', default='Unknown', help='Book title')
@click.option('--rename-headers', is_flag=True, help='Rename h1,h2,h3... to chapter,section,etc.')
@click.option('--filter-empty/--no-filter-empty', default=True, help='Filter empty sections')
@click.pass_context
def split(ctx, input, depth, output, format, book_title, rename_headers, filter_empty):
    """Split markdown file into sections"""
    split_cmd(
        input_path=Path(input),
        depth=depth,
        output_path=Path(output) if output else None,
        output_format=format,
        book_title=book_title,
        rename_headers=rename_headers,
        filter_empty=filter_empty
    )


@cli.command('pipeline')
@click.argument('input', type=click.Path(exists=True))
@click.option('-d', '--depth', type=int, default=6, help='Section depth')
@click.option('--normalize/--no-normalize', default=True, help='Apply normalization')
@click.option('--format', type=click.Choice(['json', 'jsonl']), default='jsonl')
@click.option('--book-title', default='Unknown')
@click.option('--rename-headers', is_flag=True, help='Rename headers')
@click.pass_context
def pipeline(ctx, input, depth, normalize, format, book_title, rename_headers):
    """Full pipeline: split → normalize"""
    pipeline_cmd(
        input_path=Path(input),
        depth=depth,
        normalize=normalize,
        output_format=format,
        book_title=book_title,
        rename_headers=rename_headers
    )


@cli.command('embed')
@click.argument('input', type=click.Path(exists=True))
@click.option('-o', '--output', type=click.Path(), help='Output file')
@click.option('--model', default='Qwen/Qwen3-Embedding-8B', help='Embedding model')
@click.option('--api-key', envvar='DEEPINFRA_API_KEY', help='DeepInfra API key')
@click.option('--batch-size', default=100, help='Batch size')
@click.option('--format', type=click.Choice(['json', 'jsonl']), help='Output format')
@click.option('--keep-original/--no-keep-original', default=False, help='Keep original text')
@click.pass_context
def embed(ctx, input, output, model, api_key, batch_size, format, keep_original):
    """Add embeddings to JSON/JSONL data"""
    embed_cmd(
        input_path=Path(input),
        output_path=Path(output) if output else None,
        model=model,
        api_key=api_key,
        batch_size=batch_size,
        output_format=format,
        keep_original=keep_original
    )


@cli.command('qdrant-upload')
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--collection', required=True, help='Qdrant collection name')
@click.option('--url', envvar='QDRANT_URL', help='Qdrant server URL')
@click.option('--api-key', envvar='QDRANT_API_KEY', help='Qdrant API key')
@click.option('--batch-size', default=100, type=int, help='Upload batch size')
@click.option('--distance', default='Cosine', type=click.Choice(['Cosine', 'Dot', 'Euclid', 'Manhattan']), help='Distance metric')
@click.option('--create/--no-create', default=True, help='Create collection if it doesn\'t exist')
@click.option('--use-original', is_flag=True, help='Use original_text field instead of text for payload')
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
def qdrant_upload_cmd(input_file, collection, url, api_key, batch_size, distance, create, use_original, verbose):
    """Upload embedding data to Qdrant vector database"""
    qdrant_upload.callback(
        input_file=input_file,
        collection=collection,
        url=url,
        api_key=api_key,
        batch_size=batch_size,
        distance=distance,
        create=create,
        use_original=use_original,
        verbose=verbose
    )


@cli.command('update-pages')
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--toc', type=click.Path(exists=True), help='TOC JSON file path (auto-detected if not provided)')
@click.option('-o', '--output', type=click.Path(), help='Output file path')
@click.option('--format', type=click.Choice(['json', 'jsonl']), help='Output format')
@click.option('--book-title', help='Book title filter (auto-detected from TOC filename)')
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
def update_pages(input_file, toc, output, format, book_title, verbose):
    """Update page numbers in JSON data using TOC information"""
    update_pages_cmd.callback(
        input_file=input_file,
        toc=toc,
        output=output,
        format=format,
        book_title=book_title,
        verbose=verbose
    )


@cli.command('audit-pages')
@click.argument('input_path', type=click.Path(exists=True), required=False)
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
def audit_pages_cmd(input_path, verbose):
    """Audit JSON files for page numbering anomalies"""
    audit_pages.callback(
        input_path=input_path,
        verbose=verbose
    )


@cli.command('interactive')
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
def interactive_cmd(verbose):
    """Interactive mode for md2rag operations"""
    interactive.callback(verbose=verbose)


if __name__ == '__main__':
    cli()