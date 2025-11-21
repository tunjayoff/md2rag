"""Update pages command implementation."""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from md2rag.core.text_processor import TextProcessor
from md2rag.utils import load_json_data, save_json_data, setup_logging

console = Console()
logger = logging.getLogger(__name__)


def load_toc_data(toc_file: str) -> List[Tuple[str, int]]:
    """
    Load TOC data from JSON file.
    Uses object_pairs_hook=list to preserve duplicate keys.
    """
    try:
        with open(toc_file, 'r', encoding='utf-8') as f:
            return json.load(f, object_pairs_hook=list)
    except Exception as e:
        raise ValueError(f"Failed to load TOC file: {e}")


def build_search_indices(toc_items: List[Tuple[str, int]]) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[int]]]:
    """
    Builds fuzzy and precision indices.
    IMPORTANT: Precision index now stores a LIST of pages for duplicates.
    """
    fuzzy_index = {}
    precision_index = {}

    for full_key, page in toc_items:
        # 1. Fuzzy Index
        normalized = TextProcessor.normalize_heading(full_key)
        if normalized not in fuzzy_index:
            fuzzy_index[normalized] = []
        
        exists = any(x['page'] == page for x in fuzzy_index[normalized])
        if not exists:
            fuzzy_index[normalized].append({
                "full_key": full_key,
                "page": page
            })
            
        # 2. Precision Index (Now supports duplicates)
        clean_key = TextProcessor.basic_clean(full_key)
        if clean_key:
            if clean_key not in precision_index:
                precision_index[clean_key] = []
            if page not in precision_index[clean_key]:
                precision_index[clean_key].append(page)
            
            # Lowercase version
            lower_key = clean_key.lower()
            if lower_key not in precision_index:
                precision_index[lower_key] = []
            if page not in precision_index[lower_key]:
                precision_index[lower_key].append(page)

    # Sort entries by page number
    for key in fuzzy_index:
        fuzzy_index[key].sort(key=lambda x: x['page'])
    for key in precision_index:
        precision_index[key].sort()
        
    return fuzzy_index, precision_index


def extract_chapters_ordered(data: List[Dict[str, Any]]) -> List[str]:
    """Extract unique chapters in document order."""
    chapters = []
    seen = set()
    for entry in data:
        chapter = entry.get('metadata', {}).get('chapter')
        if chapter and chapter not in seen:
            chapters.append(chapter)
            seen.add(chapter)
    return chapters


def infer_chapter_ranges(
    data: List[Dict[str, Any]],
    search_index: Dict[str, List[Dict[str, Any]]]
) -> Dict[str, Tuple[int, int]]:
    """
    Infer the start AND end page (range) for each chapter.
    Range is [start, next_chapter_start).
    """
    chapter_starts = {}
    current_min_page = 0
    
    chapter_sections = {}
    for entry in data:
        meta = entry.get('metadata', {})
        chap = meta.get('chapter')
        if not chap: continue
        if chap not in chapter_sections:
            chapter_sections[chap] = []
        for key in ['section', 'subsection', 'topic', 'subtopic', 'h2', 'h3']:
            val = meta.get(key)
            if val and val not in chapter_sections[chap]:
                chapter_sections[chap].append(val)

    ordered_chapters = extract_chapters_ordered(data)
    
    console.print("[dim]Bölüm aralıkları hesaplanıyor...[/]")
    
    for chapter in ordered_chapters:
        # Try Chapter Title Match
        norm_chapter = TextProcessor.normalize_heading(chapter)
        candidates = []
        
        if norm_chapter in search_index:
            candidates = [m['page'] for m in search_index[norm_chapter]]
        
        # Try fuzzy match
        if not candidates:
             for key, matches in search_index.items():
                if len(key) > 4 and (key in norm_chapter or norm_chapter in key):
                    candidates.extend([m['page'] for m in matches])

        valid_candidates = [p for p in candidates if p >= current_min_page]
        
        if valid_candidates:
            chapter_start = min(valid_candidates)
            chapter_starts[chapter] = chapter_start
            current_min_page = chapter_start
            continue
            
        # Sequential Section Scanning
        best_chapter_start = None
        local_min = current_min_page
        sections = chapter_sections.get(chapter, [])
        
        for sec in sections:
            norm_sec = TextProcessor.normalize_heading(sec)
            if norm_sec in search_index:
                matches = search_index[norm_sec]
                valid_pages = [m['page'] for m in matches if m['page'] >= local_min]
                
                if valid_pages:
                    found_page = min(valid_pages)
                    if best_chapter_start is None:
                        best_chapter_start = found_page
                    local_min = found_page
        
        if best_chapter_start is not None:
             chapter_starts[chapter] = best_chapter_start
             current_min_page = best_chapter_start
        else:
             chapter_starts[chapter] = current_min_page

    chapter_ranges = {}
    for i, chap in enumerate(ordered_chapters):
        start = chapter_starts[chap]
        end = 999999
        for j in range(i + 1, len(ordered_chapters)):
            next_chap = ordered_chapters[j]
            next_start = chapter_starts.get(next_chap, 0)
            if next_start > start:
                end = next_start
                break
        chapter_ranges[chap] = (start, end)

    return chapter_ranges


def find_cascading_page_match(
    headings_in_entry: List[Tuple[str, str]],
    fuzzy_index: Dict[str, List[Dict[str, Any]]],
    precision_index: Dict[str, List[int]],
    min_page: int,
    max_page: int
) -> Optional[Dict[str, Any]]:
    """
    Finds the best page using Cascading Anchors + Nearest Neighbor logic.
    Prioritizes matches closest to 'min_page' to avoid jumping to later duplicate sections.
    """
    
    level_map = {
        'chapter': 0, 'h1': 0,
        'section': 1, 'h2': 1,
        'subsection': 2, 'h3': 2,
        'topic': 3, 'h4': 3,
        'subtopic': 4, 'h5': 4,
        'item': 5, 'h6': 5
    }
    
    sorted_headings = sorted(headings_in_entry, key=lambda x: level_map.get(x[0], 10))

    current_floor = min_page
    best_match = None

    for key, heading in sorted_headings:
        candidates = []
        
        # 1. Precision Match Candidates
        clean_heading = TextProcessor.basic_clean(heading)
        if clean_heading in precision_index:
            for p in precision_index[clean_heading]:
                candidates.append({'original': clean_heading, 'page': p})
        
        elif clean_heading.lower() in precision_index:
            for p in precision_index[clean_heading.lower()]:
                candidates.append({'original': clean_heading, 'page': p})
        
        # 2. Fuzzy Match Candidates
        if not candidates:
            norm_heading = TextProcessor.normalize_heading(heading)
            matches = fuzzy_index.get(norm_heading)
            if matches:
                for m in matches:
                    candidates.append({'original': m['full_key'], 'page': m['page']})
        
        # Filter and Find Nearest Neighbor
        valid_candidates = [c for c in candidates if current_floor <= c['page'] < max_page]
        
        if valid_candidates:
            # Sort by distance to current_floor. 
            # This ensures if we are at p.21, we prefer p.21 over p.25.
            valid_candidates.sort(key=lambda x: abs(x['page'] - current_floor))
            
            winner = valid_candidates[0]
            
            # Update floor for the next level in hierarchy
            current_floor = winner['page']
            best_match = winner
            
    return best_match


def update_page_numbers(
    data: List[Dict[str, Any]],
    fuzzy_index: Dict[str, List[Dict[str, Any]]],
    precision_index: Dict[str, List[int]],
    chapter_ranges: Dict[str, Tuple[int, int]]
) -> Tuple[int, int]:
    """Update page numbers using cascading logic."""
    updated_count = 0
    matched_count = 0
    total_count = len(data)
    
    global_last_page = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        console=console
    ) as progress:
        task = progress.add_task(f"[cyan]Sayfa numaraları güncelleniyor...", total=total_count)

        for entry in data:
            metadata = entry.get('metadata', {})
            chapter = metadata.get('chapter')
            
            start_bound, end_bound = chapter_ranges.get(chapter, (0, 999999))
            
            # Effective Floor: max(Chapter Start, Global Last Page)
            search_floor = max(start_bound, global_last_page)
            if search_floor >= end_bound:
                 search_floor = start_bound

            headings_in_entry = []
            for key in ['chapter', 'section', 'subsection', 'topic', 'subtopic', 'item',
                       'h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                if key in metadata and metadata[key]:
                    headings_in_entry.append((key, metadata[key]))

            best_match = find_cascading_page_match(headings_in_entry, fuzzy_index, precision_index, search_floor, end_bound)

            if best_match:
                new_page = best_match['page']
            else:
                new_page = search_floor if search_floor > 0 else metadata.get('page_number')

            if new_page:
                old_page = metadata.get('page_number', 'N/A')
                metadata['page_number'] = new_page
                entry['metadata'] = metadata
                
                if isinstance(new_page, int):
                    if new_page >= global_last_page:
                        global_last_page = new_page
                    if chapter_ranges.get(chapter, (0,0))[0] > global_last_page:
                         global_last_page = new_page

                if old_page != new_page:
                    updated_count += 1
                matched_count += 1

            progress.update(task, advance=1)

    return updated_count, matched_count


def update_pages_cmd(
    input_file: str,
    toc: Optional[str],
    output: Optional[str],
    format: Optional[str],
    book_title: Optional[str],
    verbose: bool
) -> None:
    """Update page numbers command helper."""
    update_pages.callback(
        input_file=input_file,
        toc=toc,
        output=output,
        format=format,
        book_title=book_title,
        verbose=verbose
    )


@click.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.option(
    "--toc",
    type=click.Path(exists=True),
    help="TOC JSON file path (auto-detected if not provided)"
)
@click.option(
    "--output",
    "-o",
    help="Output file path (default: auto-generated)"
)
@click.option(
    "--format",
    type=click.Choice(['json', 'jsonl']),
    help="Output format"
)
@click.option(
    "--book-title",
    help="Book title filter (auto-detected from TOC filename)"
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Enable verbose logging"
)
def update_pages(
    input_file: str,
    toc: Optional[str],
    output: Optional[str],
    format: Optional[str],
    book_title: Optional[str],
    verbose: bool
) -> None:
    """Update page numbers in JSON data using TOC information."""
    setup_logging(level=logging.DEBUG if verbose else logging.INFO)

    input_path = Path(input_file)

    if toc:
        toc_path = Path(toc)
    else:
        import re
        match = re.match(r'^(DİB_[^_]+)', input_path.stem)
        book_name = match.group(1) if match else input_path.stem.split('_')[0]
        
        possible_dirs = ['cilt1', 'cilt2', 'fetvalar', '.']
        toc_path = None
        
        for dir_name in possible_dirs:
            candidate = Path(dir_name) / f"{book_name}_TOC.json"
            if candidate.exists():
                toc_path = candidate
                break
        
        if not toc_path:
            toc_path = input_path.parent / (input_path.stem.split('_')[0] + "_TOC.json")
            if not toc_path.exists():
                toc_path = input_path.parent / (input_path.stem + "_TOC.json")

    if not toc_path.exists():
        console.print(f"❌ TOC dosyası bulunamadı: {toc_path}", style="red")
        raise click.Abort()

    input_format = 'jsonl' if input_path.suffix == '.jsonl' else 'json'
    output_format = format if format else input_format

    if not output:
        if 'embeddings' in input_path.stem.lower():
            output = str(Path("output/updated") / f"{input_path.stem}_with_pages.{output_format}")
        else:
            output = str(Path("output/updated") / f"{input_path.stem}_updated_pages.{output_format}")
    else:
        output = str(Path(output))

    if not book_title:
        book_title = toc_path.stem.replace('_TOC', '').replace('_', ' ')

    console.print(Panel.fit(
        f"[bold cyan]Sayfa Numarası Güncelleme[/]\n"
        f"[dim]Giriş:[/] {input_path.name}\n"
        f"[dim]TOC:[/] {toc_path.name}\n"
        f"[dim]Kitap:[/] {book_title}\n"
        f"[dim]Çıktı:[/] {Path(output).name}",
        border_style="cyan"
    ))

    try:
        console.print(f"📖 TOC yükleniyor: {toc_path.name}...")
        toc_items = load_toc_data(str(toc_path))

        console.print("🏗️ Arama indeksi oluşturuluyor...")
        fuzzy_index, precision_index = build_search_indices(toc_items)

        console.print(f"📂 Veri yükleniyor: {input_path.name}...")
        data = load_json_data(input_path)

        console.print("🧠 Bölüm aralıkları analiz ediliyor...")
        chapter_ranges = infer_chapter_ranges(data, fuzzy_index)

        console.print("🔄 Sayfa numaraları güncelleniyor (Kademeli Çapa + En Yakın Komşu)...")
        updated_count, matched_count = update_page_numbers(data, fuzzy_index, precision_index, chapter_ranges)

        def safe_int(value):
            try:
                return int(value) if value else 999999
            except (ValueError, TypeError):
                return 999999
        
        data.sort(key=lambda x: safe_int(x['metadata'].get('page_number', 0)))

        console.print(f"💾 Çıktı kaydediliyor: {Path(output).name}...")
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_json_data(data, output, format=output_format)

        total_count = len(data)
        console.print(Panel.fit(
            f"[bold green]✓ Sayfa Güncelleme Tamamlandı[/]\n"
            f"[dim]Toplam kayıt:[/] {total_count}\n"
            f"[dim]TOC ile eşleşen:[/] {matched_count} ({matched_count*100//total_count if total_count else 0}%)\n"
            f"[dim]Güncellenen:[/] {updated_count}\n"
            f"[dim]Çıktı:[/] [cyan]{Path(output).absolute()}[/]",
            border_style="green"
        ))

    except Exception as e:
        logger.error(f"Update failed: {e}")
        console.print(f"❌ Güncelleme başarısız: {e}", style="red")
        raise click.Abort()