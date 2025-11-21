"""Qdrant upload command implementation."""

import json
import logging
from pathlib import Path
from typing import Optional, Dict, Any

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from md2rag.services.qdrant_service import QdrantService
from md2rag.utils import load_json_data, setup_logging

console = Console()
logger = logging.getLogger(__name__)


@click.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.option(
    "--collection",
    required=True,
    help="Qdrant collection name"
)
@click.option(
    "--url",
    envvar="QDRANT_URL",
    help="Qdrant server URL"
)
@click.option(
    "--api-key",
    envvar="QDRANT_API_KEY",
    help="Qdrant API key"
)
@click.option(
    "--batch-size",
    default=100,
    type=int,
    help="Upload batch size"
)
@click.option(
    "--distance",
    default="Cosine",
    type=click.Choice(["Cosine", "Dot", "Euclid", "Manhattan"]),
    help="Distance metric"
)
@click.option(
    "--create/--no-create",
    default=True,
    help="Create collection if it doesn't exist"
)
@click.option(
    "--use-original",
    is_flag=True,
    help="Use original_text field instead of text for payload"
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Enable verbose logging"
)
def qdrant_upload(
    input_file: str,
    collection: str,
    url: Optional[str],
    api_key: Optional[str],
    batch_size: int,
    distance: str,
    create: bool,
    use_original: bool,
    hnsw_config: Optional[Dict[str, Any]] = None,
    verbose: bool = False
) -> None:
    """Upload embedding data to Qdrant vector database."""
    setup_logging(level=logging.DEBUG if verbose else logging.INFO)

    try:
        # Initialize Qdrant service
        qdrant_service = QdrantService(
            url=url,
            api_key=api_key,
            collection=collection
        )

        # Load data
        console.print(f"📂 Loading data from {input_file}...")
        data = load_json_data(Path(input_file))

        if not data:
            console.print("❌ No data found in file", style="red")
            return

        # Check if data has embeddings
        if not any("embedding" in item for item in data):
            console.print("❌ No embeddings found in data", style="red")
            return

        # Create collection if requested
        if create:
            if not qdrant_service.collection_exists():
                console.print(f"🏗️ Creating collection '{collection}'...")
                qdrant_service.create_collection(
                vector_size=len(data[0]["embedding"]),
                distance=distance,
                hnsw_config=hnsw_config
            )
            else:
                console.print(f"📁 Collection '{collection}' already exists, skipping creation...")

        # Upload data
        console.print(f"⬆️ Uploading {len(data)} points to collection '{collection}'...")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Uploading...", total=len(data))

            uploaded_count = qdrant_service.upload_points(
                data=data,
                batch_size=batch_size,
                use_original=use_original,
                progress_callback=lambda count: progress.update(task, completed=count)
            )

        console.print(f"✅ Successfully uploaded {uploaded_count} points", style="green")

    except Exception as e:
        logger.error(f"Upload failed: {e}")
        console.print(f"❌ Upload failed: {e}", style="red")
        raise click.Abort()