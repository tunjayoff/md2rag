"""Interactive command implementation."""

import os
import json
import logging
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn
from rich import box
import questionary

from md2rag.utils import setup_logging
from md2rag.core.markdown_processor import MarkdownProcessor

# Load environment variables at module level
from dotenv import load_dotenv
load_dotenv(dotenv_path=Path.cwd() / '.env')

console = Console()
logger = logging.getLogger(__name__)


@click.command()
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Enable verbose logging"
)
def interactive(verbose: bool) -> None:
    """Interactive mode for md2rag operations."""
    setup_logging(level=logging.DEBUG if verbose else logging.INFO)

    ws_root = Path.cwd()

    while True:
        console.clear()
        console.print(Panel.fit(
            "[bold cyan]md2rag[/] - Ana Menü\n"
            "[dim]Ok tuşları ile hareket edin, Enter ile seçin[/]",
            border_style="cyan"
        ))

        action = questionary.select(
            "Hangi işlemi yapmak istersiniz?",
            choices=[
                "📄 Markdown → JSON Dönüştürme",
                "🧠 Embedding Oluşturma",
                "📄 Sayfa Numarası Güncelle",
                "🔍 Sayfa Denetimi (Audit)",
                "🗄️ Qdrant'a Yükleme",
                "🚀 Tam RAG Pipeline (MD → Embed → Qdrant)",
                "❌ Çıkış"
            ],
            style=questionary.Style([
                ('question', 'fg:cyan bold'),
                ('pointer', 'fg:yellow bold'),
                ('highlighted', 'fg:cyan'),
            ])
        ).ask()

        if not action or action == "❌ Çıkış":
            console.print("[yellow]👋 Görüşmek üzere![/]")
            break

        if action == "📄 Markdown → JSON Dönüştürme":
            _menu_markdown_to_json(ws_root)
        elif action == "🧠 Embedding Oluşturma":
            _menu_embedding(ws_root)
        elif action == "📄 Sayfa Numarası Güncelle":
            _menu_update_pages(ws_root)
        elif action == "🔍 Sayfa Denetimi (Audit)":
            _menu_audit_pages(ws_root)
        elif action == "🗄️ Qdrant'a Yükleme":
            _menu_qdrant_upload(ws_root)
        elif action == "🚀 Tam RAG Pipeline (MD → Embed → Qdrant)":
            _menu_full_pipeline(ws_root)

        # Alt menüden dönünce devam et
        if action != "❌ Çıkış":
            questionary.press_any_key_to_continue("Ana menüye dönmek için bir tuşa basın...").ask()


def _menu_markdown_to_json(ws_root):
    """Markdown → JSON alt menü"""
    md_files = sorted([p for p in ws_root.rglob('*.md')
                      if not any(x in p.parts for x in ['.git', '.venv', 'node_modules', '.vscode'])])
    json_files = sorted([p for p in ws_root.rglob('*.json')
                        if not any(x in p.parts for x in ['.git', '.venv', 'node_modules', '.vscode', 'temp_pipeline', '__pycache__'])])
    jsonl_files = sorted([p for p in ws_root.rglob('*.jsonl')
                         if not any(x in p.parts for x in ['.git', '.venv', 'node_modules', '.vscode', 'temp_pipeline', '__pycache__'])])
    all_json_files = sorted(json_files + jsonl_files)

    console.clear()
    console.print(Panel.fit(
        "[bold green]📄 Markdown → JSON Dönüştürme[/]",
        border_style="green"
    ))

    sub_action = questionary.select(
        "İşlem seçin:",
        choices=[
            " Tam Pipeline (MD → JSON)",
            "✂️ Sadece Markdown Bölme",
            "🔄 Sadece Normalize",
            "⬅️ Ana Menü"
        ]
    ).ask()

    if not sub_action or sub_action == "⬅️ Ana Menü":
        return

    if sub_action == " Tam Pipeline (MD → JSON)":
        if not md_files:
            console.print("[red]✗ Markdown dosyası bulunamadı[/]")
            return

        table = Table(title="Markdown Dosyaları", box=box.ROUNDED)
        table.add_column("#", style="cyan")
        table.add_column("Dosya", style="green")
        for i, p in enumerate(md_files, 1):
            table.add_row(str(i), str(p.relative_to(ws_root)))
        console.print(table)

        file_choice = questionary.select(
            "Dosya seçin:",
            choices=[f"{i}. {p.relative_to(ws_root)}" for i, p in enumerate(md_files, 1)]
        ).ask()

        if not file_choice:
            return

        idx = int(file_choice.split('.')[0]) - 1
        selected_file = md_files[idx]

        # Dosyayı analiz et
        text = selected_file.read_text(encoding='utf-8')
        lines = text.splitlines()
        headings = MarkdownProcessor.find_headings(lines)

        level_counts = {}
        for h in headings:
            level_counts[h['level']] = level_counts.get(h['level'], 0) + 1

        stats_table = Table(title="Başlık İstatistikleri", box=box.SIMPLE)
        stats_table.add_column("Seviye", style="cyan", justify="center")
        stats_table.add_column("Adet", style="yellow", justify="right")
        stats_table.add_column("Örnek", style="dim")

        for lvl in sorted(level_counts.keys()):
            sample = next((h['title'][:50] + '...' if len(h['title']) > 50 else h['title']
                          for h in headings if h['level'] == lvl), '')
            stats_table.add_row(f"H{lvl}", str(level_counts[lvl]), sample)

        console.print(stats_table)

        depth_choice = questionary.select(
            "Hangi seviyede bölmek istersiniz?",
            choices=["Otomatik (en derin seviye)"] + [f"{i} (H{i})" for i in sorted(level_counts.keys())]
        ).ask()

        depth = max(level_counts.keys()) if depth_choice.startswith("Otomatik") else int(depth_choice.split()[0])

        rename_headers = questionary.confirm(
            "Başlıkları anlamlı isimlere çevir? (h1→chapter, h2→section)",
            default=True
        ).ask()

        normalize = questionary.confirm(
            "Text normalizasyonu uygula? (küçük harf, aksan temizleme)",
            default=True
        ).ask()

        format_choice = questionary.select(
            "Çıktı formatı?",
            choices=["json", "jsonl"]
        ).ask() or "json"

        # Extract default book title from filename
        stem = selected_file.stem
        parts = stem.split('_')
        default_book_title = "DİB İlmihal Cilt 1"  # fallback
        if len(parts) > 1:
            default_book_title = ' '.join(parts).replace('Cilt', 'Cilt ')

        book_title = questionary.text(
            "Kitap başlığı?",
            default=default_book_title
        ).ask()

        # Import and call pipeline command
        from md2rag.commands.pipeline import pipeline_cmd
        pipeline_cmd(
            input_path=selected_file,
            depth=depth,
            normalize=normalize,
            output_format=format_choice,
            book_title=book_title,
            rename_headers=rename_headers
        )

    elif sub_action == "✂️ Sadece Markdown Bölme":
        if not md_files:
            console.print("[red]✗ Markdown dosyası bulunamadı[/]")
            return
        
        table = Table(title="Markdown Dosyaları", box=box.ROUNDED)
        table.add_column("#", style="cyan")
        table.add_column("Dosya", style="green")
        for i, p in enumerate(md_files, 1):
            table.add_row(str(i), str(p.relative_to(ws_root)))
        console.print(table)
        
        file_choice = questionary.select(
            "Dosya seçin:",
            choices=[f"{i}. {p.relative_to(ws_root)}" for i, p in enumerate(md_files, 1)]
        ).ask()
        
        if not file_choice:
            return
        
        idx = int(file_choice.split('.')[0]) - 1
        selected_file = md_files[idx]
        
        # Dosyayı analiz et
        text = selected_file.read_text(encoding='utf-8')
        lines = text.splitlines()
        headings = MarkdownProcessor.find_headings(lines)
        
        level_counts = {}
        for h in headings:
            level_counts[h['level']] = level_counts.get(h['level'], 0) + 1
        
        stats_table = Table(title="Başlık İstatistikleri", box=box.SIMPLE)
        stats_table.add_column("Seviye", style="cyan", justify="center")
        stats_table.add_column("Adet", style="yellow", justify="right")
        stats_table.add_column("Örnek", style="dim")
        
        for lvl in sorted(level_counts.keys()):
            sample = next((h['title'][:50] + '...' if len(h['title']) > 50 else h['title'] 
                          for h in headings if h['level'] == lvl), '')
            stats_table.add_row(f"H{lvl}", str(level_counts[lvl]), sample)
        
        console.print(stats_table)
        
        depth_choice = questionary.select(
            "Hangi seviyede bölmek istersiniz?",
            choices=["Otomatik (en derin seviye)"] + [f"{i} (H{i})" for i in sorted(level_counts.keys())]
        ).ask()
        
        depth = max(level_counts.keys()) if depth_choice.startswith("Otomatik") else int(depth_choice.split()[0])
        
        rename_headers = questionary.confirm(
            "Başlıkları anlamlı isimlere çevir? (h1→chapter, h2→section)",
            default=True
        ).ask()
        
        format_choice = questionary.select(
            "Çıktı formatı?",
            choices=["json", "jsonl"]
        ).ask() or "json"
        
        # Extract default book title from filename
        stem = selected_file.stem
        parts = stem.split('_')
        default_book_title = "DİB İlmihal Cilt 1"  # fallback
        if len(parts) > 1:
            default_book_title = ' '.join(parts).replace('Cilt', 'Cilt ')
        
        book_title = questionary.text(
            "Kitap başlığı?",
            default=default_book_title
        ).ask()
        
        # Import and call split command
        from md2rag.commands.split import split_cmd
        split_cmd(
            input_path=selected_file,
            depth=depth,
            output_path=None,
            output_format=format_choice,
            book_title=book_title,
            rename_headers=rename_headers,
            filter_empty=True
        )
        if not all_json_files:
            console.print("[red]✗ JSON/JSONL dosyası bulunamadı[/]")
            return

        table = Table(title="JSON/JSONL Dosyaları", box=box.ROUNDED)
        table.add_column("#", style="cyan")
        table.add_column("Dosya", style="green")
        for i, p in enumerate(all_json_files, 1):
            table.add_row(str(i), str(p.relative_to(ws_root)))
        console.print(table)

        file_choice = questionary.select(
            "Dosya seçin:",
            choices=[f"{i}. {p.relative_to(ws_root)}" for i, p in enumerate(all_json_files, 1)]
        ).ask()

        if not file_choice:
            return

        idx = int(file_choice.split('.')[0]) - 1
        selected_file = all_json_files[idx]

        # Import and call normalize command
        from md2rag.commands.normalize import normalize_cmd
        # Import and call normalize command
        from md2rag.commands.normalize import normalize_cmd
        normalize_cmd(
            input_path=selected_file,
            output_path=None,
            output_format=None
        )


def _menu_embedding(ws_root):
    """Embedding oluşturma alt menü"""
    import os
    from pathlib import Path

    # JSON ve JSONL dosyalarını bul
    json_files = sorted([p for p in ws_root.rglob('*.json')
                        if not any(x in p.parts for x in ['.git', 'node_modules', '.vscode', '.venv', 'temp_pipeline', '__pycache__'])])
    jsonl_files = sorted([p for p in ws_root.rglob('*.jsonl')
                         if not any(x in p.parts for x in ['.git', 'node_modules', '.vscode', '.venv', 'temp_pipeline', '__pycache__'])])
    all_files = sorted(json_files + jsonl_files)

    console.clear()
    console.print(Panel.fit(
        "[bold yellow]🧠 Embedding Oluşturma[/]",
        border_style="yellow"
    ))

    if not all_files:
        console.print("[red]✗ JSON/JSONL dosyası bulunamadı[/]")
        return

    # API key kontrolü
    api_key = os.getenv('DEEPINFRA_API_KEY')
    if not api_key:
        console.print("[yellow]⚠ DEEPINFRA_API_KEY bulunamadı[/]")
        api_key = questionary.text(
            "DeepInfra API Key girin:",
            default=""
        ).ask()
        if not api_key:
            console.print("[red]✗ API key gerekli[/]")
            return

    table = Table(title="JSON/JSONL Dosyaları", box=box.ROUNDED)
    table.add_column("#", style="cyan")
    table.add_column("Dosya", style="green")
    for i, p in enumerate(all_files, 1):
        table.add_row(str(i), str(p.relative_to(ws_root)))
    console.print(table)

    file_choice = questionary.select(
        "Dosya seçin:",
        choices=[f"{i}. {p.relative_to(ws_root)}" for i, p in enumerate(all_files, 1)]
    ).ask()

    if not file_choice:
        return

    idx = int(file_choice.split('.')[0]) - 1
    selected_file = all_files[idx]

    model = os.getenv('EMBEDDING_MODEL', 'Qwen/Qwen3-Embedding-8B')
    batch_size = int(os.getenv('EMBEDDING_BATCH_SIZE', '100'))

    console.print(f"[dim]Model: {model}[/]")
    console.print(f"[dim]Batch Size: {batch_size}[/]")

    keep_original = questionary.confirm(
        "Orijinal text'i sakla? (Embedding için normalize edilmiş kullanılır)",
        default=False
    ).ask()

    if questionary.confirm("Devam edilsin mi?", default=True).ask():
        # Import and call embed command
        from md2rag.commands.embed import embed_cmd
        embed_cmd(
            input_path=selected_file,
            output_path=None,
            model=model,
            api_key=api_key,
            batch_size=batch_size,
            output_format=None,
            keep_original=keep_original
        )


def _menu_update_pages(ws_root):
    """Sayfa numarası güncelleme alt menü"""
    import os
    from pathlib import Path

    # JSON/JSONL dosyalarını bul (TOC dosyalarını hariç tut)
    json_files = sorted([p for p in ws_root.rglob('*.json')
                        if not any(x in p.parts for x in ['.git', 'node_modules', '.vscode', 'temp_pipeline', '__pycache__'])
                        and '_TOC' not in p.stem])  # TOC dosyalarını hariç tut
    jsonl_files = sorted([p for p in ws_root.rglob('*.jsonl')
                         if not any(x in p.parts for x in ['.git', 'node_modules', '.vscode', 'temp_pipeline', '__pycache__'])])
    all_json_files = sorted(json_files + jsonl_files)

    # TOC dosyalarını bul
    toc_files = sorted([p for p in ws_root.rglob('*TOC*.json')
                       if not any(x in p.parts for x in ['.git', 'node_modules', '.vscode', '__pycache__'])])

    console.clear()
    console.print(Panel.fit(
        "[bold cyan]📄 Sayfa Numarası Güncelle[/]",
        border_style="cyan"
    ))

    if not all_json_files:
        console.print("[red]❌ Güncellenecek JSON/JSONL dosyası bulunamadı[/]")
        return

    if not toc_files:
        console.print("[red]❌ TOC dosyası bulunamadı (örn: *TOC*.json)[/]")
        return

    # Kitap bazlı gruplama yap
    import re
    book_groups = {}
    
    # JSON dosyalarını kitap adına göre grupla
    for file_path in all_json_files:
        # Dosya isminden kitap adını çıkar (örn: DİB_İlmihal_Cilt1_depth4_raw_renamed.json → DİB İlmihal Cilt1)
        stem = file_path.stem
        # depth ve diğer suffix'leri kaldır
        book_name = re.sub(r'_depth\d+', '', stem)
        book_name = re.sub(r'_raw_renamed.*', '', book_name)
        book_name = re.sub(r'_embeddings.*', '', book_name)
        book_name = re.sub(r'_updated_pages.*', '', book_name)
        book_name = re.sub(r'_normalized.*', '', book_name)
        # Alt çizgileri boşluğa çevir
        book_name = book_name.replace('_', ' ')
        
        if book_name not in book_groups:
            book_groups[book_name] = {'files': [], 'toc': None}
        book_groups[book_name]['files'].append(file_path)
    
    # TOC dosyalarını kitaplarla eşleştir
    for book_name in book_groups:
        # En iyi eşleşmeyi bul
        best_match = None
        best_score = 0
        
        for toc_path in toc_files:
            toc_stem = toc_path.stem
            # TOC suffix'ini kaldır
            toc_book_name = toc_stem.replace('_TOC', '').replace('_', ' ')
            
            # Basit benzerlik skoru (ortak kelime sayısı)
            toc_words = set(toc_book_name.lower().split())
            book_words = set(book_name.lower().split())
            score = len(toc_words.intersection(book_words))
            
            if score > best_score:
                best_score = score
                best_match = toc_path
        
        if best_match:
            book_groups[book_name]['toc'] = best_match

    # Geçerli kitapları filtrele (hem dosya hem TOC olanlar)
    valid_books = {name: data for name, data in book_groups.items() 
                  if data['files'] and data['toc']}

    if not valid_books:
        console.print("[red]❌ Hiçbir kitap için hem JSON dosyası hem TOC bulunamadı[/]")
        console.print("[dim]İpucu: Dosya isimleri ve TOC isimleri eşleşmelidir (örn: DİB_İlmihal_Cilt1.json + DİB_İlmihal_Cilt1_TOC.json)[/]")
        return

    # Kitap seçimi
    book_options = []
    for book_name, data in valid_books.items():
        file_count = len(data['files'])
        total_entries = 0
        for file_path in data['files']:
            try:
                if file_path.suffix == '.jsonl':
                    with open(file_path, 'r', encoding='utf-8') as f:
                        total_entries += sum(1 for line in f if line.strip())
                else:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        file_data = json.load(f)
                        total_entries += len(file_data) if isinstance(file_data, list) else 1
            except Exception:
                pass
        
        toc_name = data['toc'].name if data['toc'] else 'N/A'
        book_options.append(f"{book_name}: {file_count} dosya ({total_entries} kayıt) → {toc_name}")

    book_choice = questionary.select(
        "Hangi kitabın sayfa numaralarını güncellemek istersiniz?",
        choices=book_options
    ).ask()

    if not book_choice:
        return

    # Seçilen kitabı parse et
    selected_book = book_choice.split(':')[0]
    book_data = valid_books[selected_book]

    # Bu kitabın dosyalarını göster
    console.print(f"\n[bold]📖 {selected_book} için dosyalar:[/]")
    file_table = Table(title=f"{selected_book} Dosyaları", box=box.ROUNDED)
    file_table.add_column("#", style="cyan")
    file_table.add_column("Dosya", style="green")
    file_table.add_column("Kayıt", style="yellow")
    file_table.add_column("Durum", style="magenta")
    
    for i, file_path in enumerate(book_data['files'], 1):
        # Entry sayısını hesapla
        try:
            if file_path.suffix == '.jsonl':
                with open(file_path, 'r', encoding='utf-8') as f:
                    entry_count = sum(1 for line in f if line.strip())
            else:
                with open(file_path, 'r', encoding='utf-8') as f:
                    file_data = json.load(f)
                    entry_count = len(file_data) if isinstance(file_data, list) else 1
        except Exception:
            entry_count = "?"
        
        # Durum belirle
        status = "✅ Hazır"
        if 'embeddings' in file_path.stem:
            status = "🧠 Embedding var"
        elif 'updated_pages' in file_path.stem:
            status = "📄 Sayfa güncellendi"
        
        file_table.add_row(str(i), str(file_path.relative_to(ws_root)), str(entry_count), status)
    
    console.print(file_table)

    file_choice = questionary.select(
        "Hangi dosyayı güncellemek istersiniz?",
        choices=[f"{i}. {p.relative_to(ws_root)}" for i, p in enumerate(book_data['files'], 1)]
    ).ask()

    if not file_choice:
        return

    idx = int(file_choice.split('.')[0]) - 1
    selected_file = book_data['files'][idx]
    selected_toc = book_data['toc']

    # Onay ve çalıştırma
    console.print(f"\n[bold cyan]📋 İşlem Özeti:[/]")
    console.print(f"[dim]Kitap:[/] {selected_book}")
    console.print(f"[dim]Dosya:[/] {selected_file.relative_to(ws_root)}")
    console.print(f"[dim]TOC:[/] {selected_toc.relative_to(ws_root)}")
    
    if questionary.confirm("Sayfa numaraları güncellensin mi?", default=True).ask():
        # Import and call update-pages command
        from md2rag.commands.update_pages import update_pages_cmd
        update_pages_cmd(
            input_file=str(selected_file),
            toc=str(selected_toc),
            output=None,
            format=None,
            book_title=selected_book,
            verbose=False
        )

def _menu_audit_pages(ws_root):
    """Audit/Denetim alt menü"""
    import os
    from pathlib import Path

    # Find relevant files
    json_files = sorted([p for p in ws_root.rglob('*.json')
                        if not any(x in p.parts for x in ['.git', 'node_modules', '.venv', 'temp_pipeline'])
                        and '_TOC' not in p.stem]) # Exclude TOCs
    
    console.clear()
    console.print(Panel.fit(
        "[bold cyan]🔍 Sayfa Denetimi (Audit)[/]",
        border_style="cyan"
    ))

    if not json_files:
        console.print("[red]❌ Denetlenecek dosya bulunamadı[/]")
        return

    # Option to audit all or specific
    choice = questionary.select(
        "Nasıl denetlemek istersiniz?",
        choices=[
            "📂 Tüm 'output/updated' klasörünü denetle",
            "📄 Tek bir dosya seç",
            "⬅️ Geri Dön"
        ]
    ).ask()

    if not choice or choice == "⬅️ Geri Dön":
        return

    target_path = None

    if choice == "📄 Tek bir dosya seç":
        file_choice = questionary.select(
            "Dosya seçin:",
            choices=[f"{i}. {p.relative_to(ws_root)}" for i, p in enumerate(json_files, 1)]
        ).ask()
        
        if not file_choice:
            return
            
        idx = int(file_choice.split('.')[0]) - 1
        target_path = str(json_files[idx])
    
    else:
        # Audit default folder
        target_path = None # Will default to output/updated inside the command

    # Import and run
    from md2rag.commands.audit_pages import audit_pages
    audit_pages.callback(
        input_path=target_path,
        verbose=False
    )

def _menu_qdrant_upload(ws_root):
    """Qdrant upload alt menü"""
    import os
    from pathlib import Path

    # Embedding içeren JSON/JSONL dosyalarını bul
    json_files = sorted([p for p in ws_root.rglob('*.json')
                        if 'embedding' in p.stem and not any(x in p.parts for x in ['.git', 'node_modules', '.vscode', 'temp_pipeline', '__pycache__'])])
    jsonl_files = sorted([p for p in ws_root.rglob('*.jsonl')
                         if 'embedding' in p.stem and not any(x in p.parts for x in ['.git', 'node_modules', '.vscode', 'temp_pipeline', '__pycache__'])])
    all_files = sorted(json_files + jsonl_files)

    console.clear()
    console.print(Panel.fit(
        "[bold magenta]🗄️ Qdrant'a Yükleme[/]",
        border_style="magenta"
    ))

    if not all_files:
        console.print("[red]✗ Embedding içeren JSON/JSONL dosyası bulunamadı[/]")
        console.print("[dim]İpucu: Önce '🧠 Embedding Oluşturma' menüsünden embedding oluşturun[/]")
        return

    # Qdrant config kontrolü
    url = os.getenv('QDRANT_URL')
    api_key = os.getenv('QDRANT_API_KEY')

    if not url:
        console.print("[yellow]⚠ QDRANT_URL bulunamadı[/]")
        url = questionary.text(
            "Qdrant URL girin:",
            default="https://your-cluster.qdrant.io"
        ).ask()
        if not url:
            console.print("[red]✗ URL gerekli[/]")
            return

    if not api_key:
        console.print("[yellow]⚠ QDRANT_API_KEY bulunamadı[/]")
        api_key = questionary.text(
            "Qdrant API Key girin:",
            default=""
        ).ask()
        if not api_key:
            console.print("[red]✗ API key gerekli[/]")
            return

    table = Table(title="Embedding Dosyaları", box=box.ROUNDED)
    table.add_column("#", style="cyan")
    table.add_column("Dosya", style="green")
    for i, p in enumerate(all_files, 1):
        table.add_row(str(i), str(p.relative_to(ws_root)))
    console.print(table)

    file_choice = questionary.select(
        "Dosya seçin:",
        choices=[f"{i}. {p.relative_to(ws_root)}" for i, p in enumerate(all_files, 1)]
    ).ask()

    if not file_choice:
        return

    idx = int(file_choice.split('.')[0]) - 1
    selected_file = all_files[idx]

    collection = questionary.text(
        "Collection adı:",
        default="my_collection"
    ).ask()

    distance = questionary.select(
        "Mesafe metriği:",
        choices=["Cosine", "Dot", "Euclid", "Manhattan"]
    ).ask() or "Cosine"

    batch_size = int(os.getenv('QDRANT_BATCH_SIZE', '100'))

    console.print(f"[dim]Batch Size: {batch_size}[/]")

    use_original = questionary.confirm(
        "Payload'da original_text kullan? (Varsa orijinal text, yoksa normalize edilmiş)",
        default=False
    ).ask()

    if questionary.confirm("Qdrant'a yükleme başlasın mı?", default=True).ask():
        # HNSW parametrelerini config.yaml'dan veya default olarak al
        import yaml
        config_path = Path.cwd() / 'qdrant_config.yaml'
        hnsw_m = 32
        hnsw_ef_construct = 400
        hnsw_full_scan = 20000
        if config_path.exists():
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    config = yaml.safe_load(f) or {}
                hnsw_config = config.get('qdrant', {}).get('hnsw_config', {})
                hnsw_m = hnsw_config.get('m', hnsw_m)
                hnsw_ef_construct = hnsw_config.get('ef_construct', hnsw_ef_construct)
                hnsw_full_scan = hnsw_config.get('full_scan_threshold', hnsw_full_scan)
            except Exception:
                pass

        # Import and call qdrant-upload command
        from md2rag.commands.qdrant_upload import qdrant_upload
        qdrant_upload.callback(
            input_file=str(selected_file),
            collection=collection,
            url=url,
            api_key=api_key,
            batch_size=batch_size,
            distance=distance,
            create=True,
            use_original=use_original,
            hnsw_config=hnsw_config,
            verbose=False
        )


def _menu_full_pipeline(ws_root):
    """Tam RAG pipeline: MD → JSON → Embed → Qdrant"""
    import os
    from pathlib import Path

    md_files = sorted([p for p in ws_root.rglob('*.md')
                      if not any(x in p.parts for x in ['.git', 'node_modules', '.venv', 'sections', 'output', '__pycache__'])])

    console.clear()
    console.print(Panel.fit(
        "[bold cyan]🚀 Tam RAG Pipeline[/]\n"
        "[dim]Markdown → JSON → Embedding → Qdrant[/]",
        border_style="cyan"
    ))

    if not md_files:
        console.print("[red]✗ Markdown dosyası bulunamadı[/]")
        return

    # Environment kontrolü
    deepinfra_key = os.getenv('DEEPINFRA_API_KEY')
    qdrant_url = os.getenv('QDRANT_URL')
    qdrant_key = os.getenv('QDRANT_API_KEY')

    missing = []
    if not deepinfra_key: missing.append("DEEPINFRA_API_KEY")
    if not qdrant_url: missing.append("QDRANT_URL")
    if not qdrant_key: missing.append("QDRANT_API_KEY")

    if missing:
        console.print(f"[yellow]⚠ Eksik environment değişkenleri: {', '.join(missing)}[/]")
        console.print("[dim]İpucu: .env dosyası oluşturun veya değişkenleri ayarlayın[/]")

        if not questionary.confirm("Yine de devam edilsin mi? (Manuel girilecek)", default=False).ask():
            return

    # Dosya seçimi
    table = Table(title="Markdown Dosyaları", box=box.ROUNDED)
    table.add_column("#", style="cyan")
    table.add_column("Dosya", style="green")
    for i, p in enumerate(md_files, 1):
        table.add_row(str(i), str(p.relative_to(ws_root)))
    console.print(table)

    file_choice = questionary.select(
        "Dosya seçin:",
        choices=[f"{i}. {p.relative_to(ws_root)}" for i, p in enumerate(md_files, 1)]
    ).ask()

    if not file_choice:
        return

    idx = int(file_choice.split('.')[0]) - 1
    selected_file = md_files[idx]

    # Pipeline parametreleri
    console.print("\n[bold]Pipeline Ayarları:[/]")

    depth = int(questionary.text(
        "Markdown bölme derinliği:",
        default="4"
    ).ask())

    collection = questionary.text(
        "Qdrant collection adı:",
        default=selected_file.stem
    ).ask()

    console.print("\n[bold cyan]Pipeline başlıyor...[/]\n")

    # Adım 1: MD → JSON
    console.print("[cyan]📄 Adım 1/3: Markdown → JSON[/]")
    temp_json = ws_root / f"temp_{selected_file.stem}_pipeline.json"

    from md2rag.commands.pipeline import pipeline_cmd
    pipeline_cmd(
        input_path=selected_file,
        depth=depth,
        normalize=True,
        output_format='json',
        book_title=selected_file.stem,
        rename_headers=True
    )

    # Split'ten çıkan dosyayı bul
    split_output = ws_root / f"{selected_file.stem}_depth{depth}_normalized_renamed.json"

    if not split_output.exists():
        console.print(f"[red]✗ Pipeline JSON bulunamadı: {split_output}[/]")
        return

    # Adım 2: Embedding
    console.print("\n[cyan]🧠 Adım 2/3: Embedding oluşturuluyor[/]")

    if not deepinfra_key:
        deepinfra_key = questionary.text("DeepInfra API Key:").ask()

    model = os.getenv('EMBEDDING_MODEL', 'Qwen/Qwen3-Embedding-8B')
    batch_size = int(os.getenv('EMBEDDING_BATCH_SIZE', '100'))

    from md2rag.commands.embed import embed_cmd
    embed_cmd(
        input_path=split_output,
        output_path=None,
        model=model,
        api_key=deepinfra_key,
        batch_size=batch_size,
        output_format=None,
        keep_original=False
    )

    embedded_file = split_output.parent / f"{split_output.stem}_embeddings.json"

    if not embedded_file.exists():
        console.print(f"[red]✗ Embedding dosyası bulunamadı: {embedded_file}[/]")
        return

    # Adım 3: Qdrant Upload
    console.print("\n[cyan]🗄️ Adım 3/3: Qdrant'a yükleniyor[/]")

    if not qdrant_url:
        qdrant_url = questionary.text("Qdrant URL:").ask()
    if not qdrant_key:
        qdrant_key = questionary.text("Qdrant API Key:").ask()

    from md2rag.commands.qdrant_upload import qdrant_upload
    qdrant_upload.callback(
        input_file=str(embedded_file),
        collection=collection,
        url=qdrant_url,
        api_key=qdrant_key,
        batch_size=int(os.getenv('QDRANT_BATCH_SIZE', '100')),
        distance=os.getenv('QDRANT_DISTANCE', 'Cosine'),
        create=True,
        use_original=False,
        verbose=False
    )

    console.print(Panel.fit(
        f"[bold green]✅ Tam Pipeline Tamamlandı![/]\n\n"
        f"[dim]JSON:[/] {split_output.name}\n"
        f"[dim]Embedding:[/] {embedded_file.name}\n"
        f"[dim]Collection:[/] {collection}",
        border_style="green"
    ))