"""Audit pages command implementation."""

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Any, Optional

import click
from rich.console import Console
from rich.panel import Panel

from md2rag.utils import setup_logging

console = Console()
logger = logging.getLogger(__name__)

def normalize(text: str) -> str:
    """Simple normalization for comparison."""
    if not text: return ""
    return re.sub(r'\s+', ' ', text.lower().strip())

def audit_file_logic(file_path: Path):
    """Core logic to audit a single file."""
    console.print(f"\n[cyan]🔍 Denetleniyor: {file_path.name}[/]")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        console.print(f"[red]❌ Dosya okunamadı: {e}[/]")
        return

    issues = []
    prev_page = -1
    prev_chapter = None
    header_history = defaultdict(list)
    
    # Repetition tracking vars
    current_page_streak = 0
    streak_page_num = -1
    streak_start_index = 0

    for i, entry in enumerate(data):
        meta = entry.get('metadata', {})
        curr_page = meta.get('page_number')
        curr_chapter = meta.get('chapter', "Unknown")
        curr_heading = meta.get('section') or meta.get('topic') or meta.get('h2') or "Unknown Heading"
        
        # 1. Missing Page Handling
        if curr_page is None:
            issues.append(f"[red][EKSİK][/] Kayıt #{i}: Sayfa numarası yok.")
            # Reset streak on missing page
            if current_page_streak > 3:
                issues.append(f"[magenta][AŞIRI TEKRAR][/] Sayfa {streak_page_num} arka arkaya {current_page_streak} kez tekrarlandı (Kayıtlar #{streak_start_index}-{i-1}).")
            current_page_streak = 0
            streak_page_num = -1
            continue
            
        # 2. Regression
        if prev_page != -1 and isinstance(curr_page, int) and curr_page < prev_page:
            issues.append(f"[red][GERİYE GİDİŞ][/] Kayıt #{i} (s.{curr_page}) önceki sayfadan (s.{prev_page}) küçük.\n    Bağlam: {curr_chapter} > {curr_heading}")

        # 3. Chapter Stall
        if prev_chapter and curr_chapter != prev_chapter:
            if curr_page == prev_page:
                 issues.append(f"[yellow][BÖLÜM DURAKLAMASI][/] Yeni Bölüm '{curr_chapter}' önceki bölümle aynı sayfada ({curr_page}) başlıyor.")
        
        # 4. Ghost Duplicates (Bad Merge)
        norm_heading = normalize(curr_heading)
        if norm_heading in header_history:
            for past in header_history[norm_heading]:
                if past['chapter'] != curr_chapter and past['page'] == curr_page:
                    issues.append(
                        f"[red][HATALI EŞLEŞME][/] '{curr_heading}' başlığı farklı bağlamlarda aynı sayfada (s.{curr_page}).\n"
                        f"    1. '{past['chapter']}' (Kayıt #{past['index']})\n"
                        f"    2. '{curr_chapter}' (Kayıt #{i})"
                    )
        
        # 5. Excessive Repetition Check (Report Exact Count)
        if curr_page == streak_page_num:
            current_page_streak += 1
        else:
            # Streak ended, check if it was significant
            if current_page_streak > 3:
                 issues.append(f"[magenta][AŞIRI TEKRAR][/] Sayfa {streak_page_num} arka arkaya {current_page_streak} kez tekrarlandı (Kayıtlar #{streak_start_index}-{i-1}).")
            
            # Reset for new page
            streak_page_num = curr_page
            current_page_streak = 1
            streak_start_index = i
        
        header_history[norm_heading].append({
            'index': i,
            'page': curr_page,
            'chapter': curr_chapter
        })
        
        prev_page = curr_page if isinstance(curr_page, int) else prev_page
        prev_chapter = curr_chapter

    # Final Check (for the last streak at the end of file)
    if current_page_streak > 3:
        issues.append(f"[magenta][AŞIRI TEKRAR][/] Sayfa {streak_page_num} arka arkaya {current_page_streak} kez tekrarlandı (Kayıtlar #{streak_start_index}-{len(data)-1}).")

    if not issues:
        console.print(f"[green]✅ Mantıksal anomali bulunamadı.[/]")
    else:
        console.print(f"[yellow]⚠ {len(issues)} anomali bulundu:[/]")
        for issue in issues:
            console.print(issue)

@click.command()
@click.argument("input_path", type=click.Path(exists=True), required=False)
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
def audit_pages(input_path: Optional[str], verbose: bool) -> None:
    """Audit JSON files for page numbering anomalies."""
    setup_logging(level=logging.DEBUG if verbose else logging.INFO)

    if input_path:
        path_obj = Path(input_path)
        files = [path_obj] if path_obj.is_file() else sorted(path_obj.glob('*.json'))
    else:
        # Default to output/updated or output
        base_dir = Path('output/updated')
        if not base_dir.exists():
            base_dir = Path('output')
        
        if not base_dir.exists():
            console.print("[red]❌ 'output' klasörü bulunamadı.[/]")
            return

        files = list(base_dir.glob('*.json')) + list(base_dir.glob('*.jsonl'))

    if not files:
        console.print("[red]❌ Denetlenecek JSON dosyası bulunamadı.[/]")
        return

    console.print(Panel.fit(
        f"[bold cyan]🔍 Sayfa Anomali Denetimi[/]\n"
        f"[dim]Hedef:[/] {input_path or str(base_dir)}\n"
        f"[dim]Dosya Sayısı:[/] {len(files)}",
        border_style="cyan"
    ))

    for f in sorted(files):
        audit_file_logic(f)