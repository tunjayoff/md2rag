# md2rag

Rust library and CLI for turning Markdown documents into structured, embedding-ready RAG chunks, generating embeddings against any OpenAI-compatible endpoint, and loading vectors into Qdrant or SQLite.

The earlier Python implementation is archived under the `v1-python` git tag.

## Why

Naive fixed-window text splitters break Markdown mid-code-block, lose section hierarchy, leak reference link definitions and HTML chrome into vectors, and re-embed unchanged documents on every run.

`md2rag` parses CommonMark and GFM with `pulldown-cmark`, splits along the heading tree with optional token or character bounds, lets you control how code blocks, tables, links, images, and raw HTML are handled, assigns deterministic UUIDv5 chunk IDs and BLAKE3 content hashes, and writes clean JSONL/JSON to stdout or loads directly into a vector store.

## Install

Requires Rust 1.80+.

```bash
git clone https://github.com/tunjayoff/md2rag.git
cd md2rag
cargo install --path .
```

Or build without installing:

```bash
cargo build --release
# ./target/release/md2rag
```

## Quick start

Inspect a directory before chunking:

```bash
md2rag inspect docs/ --depth 4 --max-size 512 --overlap 64
```

Split Markdown into token-bounded JSONL chunks:

```bash
md2rag chunk docs/ \
  --depth 4 \
  --max-size 512 \
  --overlap 64 \
  --links flatten \
  --images strip \
  --html flatten \
  -o chunks.jsonl
```

Every stage accepts files, directories, globs, or `-` for stdin and writes machine output to stdout (summaries and errors go to stderr), so stages compose over Unix pipes:

```bash
cat book.md \
  | md2rag chunk - --depth 4 --max-size 512 --overlap 64 --rename-headers \
  | md2rag pages update - --toc book_toc.json --locale tr \
  | md2rag embed - --base-url http://localhost:11434/v1 --model nomic-embed-text \
  | md2rag upload - --to sqlite --sqlite-path rag.db
```

Or run the entire pipeline in one command driven by `md2rag.toml`:

```bash
md2rag init
md2rag run docs/ --to sqlite --sqlite-path rag.db --cache embedded.jsonl -o embedded.jsonl
```

Or launch the embedded local web workbench to tune chunking, policies, TOC alignment, and sinks interactively:

```bash
md2rag serve --open
```

## Web workbench

`md2rag serve` starts a local HTTP server with the frontend embedded directly in the binary (no Node.js build step). It loads your `./md2rag.toml` if present and lets you inspect chunk boundaries, heading level distributions, token histograms, element policies, TOC page alignment/audits, live `md2rag.toml` export, and optional embedding/sink runs in real time.

```bash
md2rag serve --host 127.0.0.1 --port 3737 --open
```

![md2rag workbench chunk inspector](docs/images/workbench-chunks.png)

*Live chunk preview, heading level readout (`H1`–`H6`), element policies, and clickable token distribution bars.*

![md2rag workbench TOC alignment and page audit](docs/images/workbench-pages.png)

*External TOC JSON alignment (`--locale tr`) and live page-numbering anomaly audit.*

![md2rag workbench live md2rag.toml export](docs/images/workbench-toml.png)

*Live `md2rag.toml` generation synced to every parameter in the left rail.*

## Commands

| Command | Purpose |
| --- | --- |
| `md2rag init` | Write a commented starter `md2rag.toml` |
| `md2rag inspect <inputs...>` | Print heading, chunk, and token counts (human table or `--json`) |
| `md2rag chunk <inputs...>` | Parse, transform, and split Markdown into JSONL or JSON |
| `md2rag pages update <input> --toc <toc.json>` | Align chunk `page_number` fields against an external TOC |
| `md2rag pages audit <input>` | Check for missing pages, regressions, chapter stalls, ghost duplicates, and long runs (`--strict` exits non-zero on issues) |
| `md2rag embed <input>` | Generate embeddings via any OpenAI-compatible `/embeddings` endpoint with `--cache` reuse |
| `md2rag upload <input> --to <qdrant\|sqlite>` | Upsert embedded chunks idempotently into Qdrant or SQLite |
| `md2rag run <inputs...>` | Run `chunk -> embed -> upload` from `md2rag.toml` and CLI overrides |
| `md2rag serve` | Launch the embedded local web workbench (`--host`, `--port`, `--open`) |

## Chunk schema

Each record produced by `md2rag chunk` has this shape:

```json
{
  "id": "840a617a-fea2-5628-8425-a7372a52d896",
  "text": "Chapter 1 > Overview\n\n...",
  "original_text": "## Overview\n\n...",
  "content_hash": "44504e48fbaa6119b423d9c1bd75438e1926426a479786197b530ae7be0bad59",
  "token_count": 142,
  "char_count": 612,
  "metadata": {
    "source": "docs/guide.md",
    "title": "Guide",
    "headings": {
      "chapter": "Chapter 1",
      "section": "Overview"
    },
    "heading_path": ["Chapter 1", "Overview"],
    "page_number": 12,
    "chunk_index": 0,
    "chunk_count": 1,
    "frontmatter": {
      "author": "Mert Kaya"
    }
  }
}
```

- `id` is a deterministic UUIDv5 derived from `(source, heading_path, occurrence, chunk_index)`. Re-running the same document produces the same IDs so vector store upserts overwrite in place instead of duplicating.
- `content_hash` is the BLAKE3 hex digest of `text`. `md2rag embed --cache <prev.jsonl>` reuses vectors whose `(id, content_hash, model)` match and only calls the API for new or edited chunks.
- `original_text` holds the unmodified Markdown slice (disable with `--no-keep-original`). Pass `--use-original` on `upload`/`run` to store raw Markdown in the sink payload while indexing embeddings computed from `text`.

## Controlling chunk style and cleaning

- **Heading hierarchy & bounds:** `--depth 1..6`, `--max-size N`, `--overlap N`, `--size-unit tokens|chars`, `--tokenizer cl100k_base|o200k_base`. Splits prefer paragraph, line, sentence, word, and UTF-8 scalar boundaries and keep fenced code blocks intact whenever they fit. Headings inside code blocks, blockquotes, or list items are ignored as section boundaries.
- **Element policies (`keep`, `flatten`, `strip`):**
  - `--code-blocks` (default `keep`)
  - `--tables` (default `keep`)
  - `--links` (default `flatten` — resolves cross-section reference links and drops `[ref]: url` definitions when not `keep`)
  - `--images` (default `strip`)
  - `--html` (default `keep` — `flatten` drops `<script>`, `<style>`, and `<noscript>` bodies, strips tags/comments, and decodes entities)
- **Context templates:** `--context-template "{title} > {heading_path}\n\n{text}"` supports `{title}`, `{heading_path}`, `{source}`, `{page}`, and `{text}` in a single pass.
- **Normalization (opt-in):** `--normalize` with `--locale default|tr` (handles Turkish `İ -> i` / `I -> ı` casing and `--strip-accents` circumflex folding while preserving `çğışöü`).
- **Frontmatter and page markers:** Parses YAML frontmatter closed by `---` or `...` (fails closed on malformed YAML). Propagates inline `<!-- page: N -->` comments across sections and sub-chunks.

## Configuration

Precedence is strictly: **CLI flags > `MD2RAG_*` environment variables > `md2rag.toml` (or `--config <path>`) > defaults**.

Run `md2rag init` to generate a full template. Unknown fields, invalid bounds (`overlap >= max_size`, `depth` outside `1..=6`), malformed YAML, and API/vector dimension mismatches fail closed with non-zero exit codes.

API keys are never stored in `md2rag.toml`; config references environment variable names (`api_key_env = "OPENAI_API_KEY"`, `"QDRANT_API_KEY"`), and a local `.env` file is loaded if present. Local OpenAI-compatible servers such as Ollama or vLLM work without an API key.

## Embeddings and vector sinks

- **Embeddings (`embed`):** Any OpenAI-compatible `/embeddings` API (OpenAI, DeepInfra, OpenRouter, Ollama, vLLM). Retries transient `429`/`5xx` and transport errors with exponential backoff; fails immediately on `400`/`401`/`403` and rejects missing, empty, mismatched-dimension, or non-finite vectors.
- **Qdrant (`--to qdrant`):** REST API client with automatic collection creation, configurable distance metric (`cosine`, `dot`, `euclid`, `manhattan`), and HNSW tuning (`m`, `ef_construct`, `full_scan_threshold`, `max_indexing_threads`, `on_disk`).
- **SQLite (`--to sqlite`):** Zero-server local database (WAL mode, indexed `chunks` table, single-transaction `INSERT OR REPLACE`, little-endian IEEE 754 `f32` embedding blobs).
- Additional targets can implement the `md2rag::VectorSink` trait.

## Using as a Rust library

```rust
use md2rag::{chunk_markdown, Config};

fn main() -> md2rag::Result<()> {
    let mut config = Config::default();
    config.chunk.depth = 3;
    config.chunk.max_size = Some(512);
    config.chunk.overlap = 64;

    let chunks = chunk_markdown("# Intro\n\nHello world.\n", "intro.md", &config)?;
    println!("produced {} chunk(s)", chunks.len());
    Ok(())
}
```

## Development

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

## License

MIT
