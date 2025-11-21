"""Utility functions for md2rag."""

import json
from pathlib import Path
from typing import List, Dict, Any, Union
import logging

logger = logging.getLogger(__name__)


def load_json_data(file_path: Path) -> List[Dict[str, Any]]:
    """Load data from JSON or JSONL file."""
    if file_path.suffix.lower() == '.jsonl':
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    else:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # Ensure it's a list
            if not isinstance(data, list):
                data = [data]
    return data


def save_json_data(data: List[Dict[str, Any]], file_path: Union[str, Path], format: str = None, indent: int = 4) -> None:
    """Save data to JSON or JSONL file."""
    file_path = Path(file_path)
    
    # If format not specified, infer from file extension
    if format is None:
        format = 'jsonl' if file_path.suffix.lower() == '.jsonl' else 'json'
    
    if format.lower() == 'jsonl':
        with open(file_path, 'w', encoding='utf-8') as f:
            for entry in data:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    else:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)


def merge_embeddings(source_data: List[Dict[str, Any]], embedding_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge source data with embeddings."""
    if len(source_data) != len(embedding_data):
        logger.warning(f"Data length mismatch: {len(source_data)} vs {len(embedding_data)}")
        min_len = min(len(source_data), len(embedding_data))
        source_data = source_data[:min_len]
        embedding_data = embedding_data[:min_len]

    merged_data = []
    for source_item, embedding_item in zip(source_data, embedding_data):
        merged = {
            'text': source_item['text'],
            'metadata': source_item['metadata'],
            'embedding': embedding_item.get('embedding', [])
        }
        merged_data.append(merged)

    return merged_data


def setup_logging(level: Union[str, int] = 'INFO') -> None:
    """Setup logging configuration."""
    if isinstance(level, str):
        level = getattr(logging, level.upper())
    # If level is already an int (like logging.DEBUG), use it directly

    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler()
        ]
    )


def validate_data_structure(data: List[Dict[str, Any]]) -> bool:
    """Validate that data has required structure."""
    if not isinstance(data, list):
        return False

    required_keys = {'text', 'metadata'}
    for item in data:
        if not isinstance(item, dict):
            return False
        if not required_keys.issubset(item.keys()):
            return False
        if not isinstance(item['metadata'], dict):
            return False

    return True