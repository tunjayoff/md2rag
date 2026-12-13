# md2rag

General-purpose Markdown to embedding-ready RAG chunker — written in Rust as a reusable library and fast CLI tool.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> The legacy Python v1 codebase is archived under the `v1-python` git tag.

---

## Features (v2 Core)

- **Accurate CommonMark + GFM Parsing (`pulldown-cmark`):** Never mistakes `#` comments inside fenced or indented code blocks for headings.
- **Strict Heading Stack Hierarchy:** Properly resets deeper heading levels when a higher-level heading appears; supports configurable `--depth 1..6` and custom header key mapping (`--rename-headers` or `[metadata.header_map]`).
- **YAML Frontmatter & Inline Page Markers:** Extracts YAML frontmatter into chunk metadata and propagates `<!-- page: N -->` markers across sections and sub-chunks.
- **Token- and Character-Bounded Sub-Chunking:** Accurate BPE token counting via `tiktoken-rs` (`cl100k_base` / `o200k_base`) or Unicode scalar counting, with overlap and logical boundary splitting (paragraphs -> lines -> sentences -> words -> UTF-8 char boundaries) while keeping fenced code blocks intact when possible.
- **Configurable Element Policies:** Independently `keep`, `flatten`, or `strip` code blocks, tables, links, and images.
- **Optional Locale-Aware Normalization & Context Templates:** Preserves clean original casing by default; supports opt-in normalization (including Turkish locale rules `İ/I -> i/ı` and accent folding) and `{title}` / `{heading_path}` / `{source}` / `{page}` / `{text}` templates.
- **Deterministic IDs & Change Hashes:** Stable UUIDv5 chunk IDs derived from `(source, heading_path, chunk_index)` plus BLAKE3 `content_hash` for idempotent vector DB upserts and incremental re-embedding.
- **Unix-Friendly CLI:** Supports single files, recursive directories, glob patterns, and `stdin`/`stdout` pipes (`-`), outputting clean JSONL or JSON to `stdout` and diagnostics to `stderr`.

---

## Installation

Requires Rust 1.80+.

```bash
cargo build --release
# Binary is at ./target/release/md2rag
```

---

## Quick Start

### 1. Initialize Configuration

```bash
md2rag init
```

Generates a commented `md2rag.toml` in the current directory. Configuration precedence is:
**CLI flags > `MD2RAG_*` environment variables > `md2rag.toml` (or `--config <PATH>`) > defaults**.

### 2. Inspect Markdown Inputs

```bash
md2rag inspect docs/
md2rag inspect book.md --depth 3 --max-size 512 --overlap 50 --json
```

### 3. Chunk Markdown to JSONL or JSON

```bash
# Single file to stdout (JSONL)
md2rag chunk document.md

# Directory to pretty JSON file with token limit & overlap
md2rag chunk docs/ \
  --depth 4 \
  --max-size 512 \
  --overlap 64 \
  --size-unit tokens \
  --rename-headers \
  --format json \
  --pretty \
  -o chunks.json

# Pipe from stdin to stdout
cat notes.md | md2rag chunk - --links flatten --images strip
```

---

## Roadmap

- **Phase 1 (Implemented):** Core library, `md2rag.toml` config, `init`, `inspect`, `chunk`, JSON/JSONL file & stdio sinks.
- **Phase 2 (Planned):** `pages` module for TOC matching and page-number anomaly auditing.
- **Phase 3 (Planned):** OpenAI-compatible `embed` client and vector sinks (Qdrant, SQLite, pgvector).
- **Phase 4 (Planned):** Optional lightweight web inspection UI.

---

## Development

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

## License

MIT
