"""Core text processing functionality."""

import re
import unicodedata
from typing import List, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)


class TextProcessor:
    """Handles text normalization and cleaning operations."""

    TURKISH_MAP = {
        'ı': 'i', 'İ': 'i', 'i': 'i', 'I': 'ı',
    }

    @staticmethod
    def basic_clean(text: str) -> str:
        """
        Performs basic cleaning (Markdown removal) but PRESERVES prefixes.
        Used for precision matching in TOC.
        Example: "**b) Fıkıh**" -> "b) Fıkıh"
        """
        if not text:
            return ""
        
        # Remove markdown bold/italics
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        text = re.sub(r'\*([^*]+)\*', r'\1', text)
        text = re.sub(r'_([^_]+)_', r'\1', text)
        
        # Clean hashes
        text = text.replace('#', '').strip()
        
        # Clean basic whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text

    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalize text for consistent processing."""
        if not text:
            return text

        # Remove markdown headers from content lines
        lines = text.split('\n')
        cleaned_lines = [line for line in lines if not line.strip().startswith('#')]
        text = '\n'.join(cleaned_lines)

        # Remove markdown formatting
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        text = re.sub(r'\*([^*]+)\*', r'\1', text)
        text = re.sub(r'_([^_]+)_', r'\1', text)
        text = text.replace('\\-', '-').replace('\\', '')

        # Convert to lowercase with simple mapping
        text = text.lower()

        # Fix Turkish characters with accents
        text = text.replace('â', 'a').replace('ô', 'o').replace('û', 'u')
        text = text.replace('î', 'i').replace('Î', 'i')

        # Remove roman numerals at start
        text = re.sub(r'^[ivx]+\.?\s*', '', text)
        # Remove numbers at start
        text = re.sub(r'^\d+\.?\s*', '', text)
        # Remove letter+parenthesis format
        text = re.sub(r'^[a-zA-Z]+\)\s*', '', text)

        # Clean whitespace
        text = re.sub(r' +', ' ', text)
        text = re.sub(r'\n\n\n+', '\n\n', text)
        text = re.sub(r'\n ', '\n', text)
        text = re.sub(r' \n', '\n', text)

        return text.strip()

    @staticmethod
    def normalize_heading(heading: str) -> str:
        """Normalize heading for comparison purposes with advanced prefix handling."""
        if not heading:
            return ""

        # 1. Basic Cleanup: Markdown and whitespace
        heading = re.sub(r'\*\*([^*]+)\*\*', r'\1', heading)
        heading = re.sub(r'\*([^*]+)\*', r'\1', heading)
        heading = heading.replace('#', '').strip()
        heading = heading.replace('\\-', '-').replace('\\', '')
        
        # Smart quotes
        heading = heading.replace('\u2018', "'").replace('\u2019', "'")
        heading = heading.replace('\u201c', '"').replace('\u201d', '"')

        # 2. Turkish specific casing BEFORE standard lower()
        # This ensures I -> ı and İ -> i
        heading = heading.replace('İ', 'i').replace('I', 'ı')
        heading = heading.lower()

        # 3. Remove Common TOC Prefixes (Hierarchy Indicators)
        
        # Roman Numerals (I., II., XIV., etc.) - anchored to start
        heading = re.sub(r'^m{0,4}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})\.\s+', '', heading)
        
        # Alphanumeric lists: "A)", "a)", "aa)", "1."
        # Handles: "A) ", "a) ", "aa) ", "1. "
        heading = re.sub(r'^([a-z]{1,2}|\d+)(\)|\.)\s+', '', heading)

        # 4. Unicode normalization (accents)
        heading = unicodedata.normalize('NFD', heading)
        heading = re.sub(r'[\u0300-\u036f]', '', heading)

        # 5. Final clean
        heading = re.sub(r'\s+', ' ', heading).strip()
        heading = heading.rstrip('.,;:!?')

        return heading