"""Markdown processing functionality."""

import re
from typing import List, Dict, Any, Tuple
from pathlib import Path
import json
import logging

from ..core.text_processor import TextProcessor

logger = logging.getLogger(__name__)

HEADING_RE = re.compile(r'^(?P<hashes>#{1,6})\s*(?P<title>.*)$')


class MarkdownProcessor:
    """Handles markdown parsing and section extraction."""

    @staticmethod
    def find_headings(lines: List[str]) -> List[Dict[str, Any]]:
        """Find all headings in markdown content."""
        headings = []
        for i, line in enumerate(lines):
            match = HEADING_RE.match(line)
            if match:
                headings.append({
                    "line_index": i,
                    "level": len(match.group('hashes')),
                    "title": match.group('title').strip(),
                    "hashes": match.group('hashes')
                })
        return headings

    @staticmethod
    def _find_parents(headings: List[Dict[str, Any]], current_index: int) -> Dict[str, Any]:
        """Helper to find parent headings for a given heading index."""
        parents = {}
        current_heading = headings[current_index]
        for level in range(1, current_heading['level']):
            parent_title = None
            for h in reversed(headings[:current_index]):
                if h['level'] == level:
                    parent_title = h['title']
                    break
            if parent_title:
                parents[f'h{level}'] = parent_title
        return parents

    @staticmethod
    def extract_sections(lines: List[str], depth: int, include_preamble: bool = False) -> List[Dict[str, Any]]:
        """Extract sections from markdown content at specified depth."""
        headings = MarkdownProcessor.find_headings(lines)
        sections = []

        # Preamble - Text before the first heading
        if include_preamble and headings and headings[0]['line_index'] > 0:
            preamble_text = '\n'.join(lines[:headings[0]['line_index']]).strip()
            if preamble_text:
                sections.append({
                    "level": 0,
                    "start_line": 1,
                    "text": preamble_text,
                    "metadata": {}
                })

        # If no headings, treat the whole file as a single section
        if not headings:
            if include_preamble:
                full_text = '\n'.join(lines).strip()
                if full_text:
                    sections.append({
                        "level": 0,
                        "start_line": 1,
                        "text": full_text,
                        "metadata": {}
                    })
            return sections

        current_section = None

        for i, h in enumerate(headings):
            current_level = h['level']
            start_line_index = h['line_index']
            
            # Determine the end of the content for the current heading
            end_line_index = headings[i+1]['line_index'] if i < len(headings) - 1 else len(lines)
            
            # Extract the text content for the current heading
            content_lines = lines[start_line_index+1:end_line_index]
            text_content = '\n'.join(content_lines).strip()
            
            # If the heading level is less than or equal to the target depth, it starts a new section.
            if current_level <= depth:
                # If there was a previously active section, save it.
                if current_section:
                    sections.append(current_section)
                
                # Find hierarchical parents for metadata
                parents = MarkdownProcessor._find_parents(headings, i)
                
                # Start a new section
                current_section = {
                    "level": current_level,
                    "start_line": start_line_index + 1,
                    "text": f"{h['title']}\n\n{text_content}", # Include the heading title in the text
                    "metadata": parents
                }
                current_section['metadata'][f'h{current_level}'] = h['title']
                
            # If the heading level is greater than the target depth, append it to the current section.
            else:
                if current_section:
                    # Append the sub-heading and its content to the active section's text
                    current_section['text'] += f"\n\n{h['hashes']} {h['title']}\n{text_content}"
        
        # Add the last processed section
        if current_section:
            sections.append(current_section)

        return sections

    @staticmethod
    def process_markdown_file(
        input_path: Path,
        depth: int,
        book_title: str = "Unknown",
        rename_headers: bool = False,
        filter_empty: bool = True
    ) -> List[Dict[str, Any]]:
        """Process a markdown file and return structured data."""
        text = input_path.read_text(encoding='utf-8')
        lines = text.splitlines()

        sections = MarkdownProcessor.extract_sections(lines, depth, include_preamble=True)
        records = []

        # Header renaming map
        header_map = {
            'h1': 'chapter',
            'h2': 'section',
            'h3': 'subsection',
            'h4': 'topic',
            'h5': 'subtopic',
            'h6': 'item'
        }

        for section in sections:
            txt = section['text']
            rec = {"text": txt, "metadata": section['metadata'].copy()}

            # Rename headers if requested
            if rename_headers:
                renamed_metadata = {}
                for key, value in rec['metadata'].items():
                    if key.startswith('h') and key[1:].isdigit():
                        new_key = header_map.get(key, key)
                        renamed_metadata[new_key] = value
                    else:
                        renamed_metadata[key] = value
                rec['metadata'] = renamed_metadata

            rec['metadata']['book_title'] = book_title
            rec['metadata']['page_number'] = ""

            if filter_empty:
                if not txt.strip():
                    continue

            records.append(rec)

        return records

    @staticmethod
    def convert_format(
        input_path: Path,
        output_path: Path,
        depth: int = None,
        config: Dict[str, Any] = None,
        output_format: str = None
    ) -> int:
        """Convert between different depth formats."""
        if config is None:
            from ..config import config_manager
            config = config_manager.config

        # Detect input format
        input_format = 'jsonl' if input_path.suffix == '.jsonl' else 'json'

        # Load input data
        if input_format == 'jsonl':
            data = []
            with open(input_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
        else:
            with open(input_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

        metadata_config = config.get('metadata', {})
        field_config = metadata_config.get('fields', {})

        # Custom template if present
        if 'custom_template' in config:
            field_config = config['custom_template'].get('fields', field_config)

        converted_data = []
        for entry in data:
            old_metadata = entry.get('metadata', {})
            new_metadata = {}

            # Apply config field mappings
            for field_name, field_config_item in field_config.items():
                source = field_config_item.get('source')
                strip_markdown = field_config_item.get('strip_markdown', False)
                default_value = field_config_item.get('default', '')

                if source == 'auto':
                    if field_name == 'Question':
                        if depth:
                            value = old_metadata.get(f'h{depth}', '')
                        else:
                            # Find deepest heading
                            value = ''
                            for lvl in range(6, 0, -1):
                                if old_metadata.get(f'h{lvl}'):
                                    value = old_metadata.get(f'h{lvl}', '')
                                    break
                    else:
                        value = default_value
                else:
                    value = old_metadata.get(source, default_value)

                if strip_markdown and isinstance(value, str):
                    value = value.replace('**', '').replace('*', '').strip()

                new_metadata[field_name] = value

            converted_entry = {"text": entry.get('text', ''), "metadata": new_metadata}
            converted_data.append(converted_entry)

        # Determine output format
        if output_format is None:
            output_format = 'jsonl' if output_path.suffix == '.jsonl' else 'json'

        # Write output
        if output_format == 'jsonl':
            with open(output_path, 'w', encoding='utf-8') as f:
                for entry in converted_data:
                    f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        else:
            indent = config.get('output', {}).get('indent', 4)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(converted_data, f, ensure_ascii=False, indent=indent)

        return len(converted_data)