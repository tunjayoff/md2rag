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
- **Configurable Element Policies:** Independently `keep`, `flatten`, or `strip` code blocks, tables, links, images, and raw HTML (`--html`).
- **Optional Locale-Aware Normalization & Context Templates:** Preserves clean original casing by default; supports opt-in normalization (including Turkish locale rules `İ/I -> i/ı` and accent folding) and `{title}` / `{heading_path}` / `{source}` / `{page}` / `{text}` templates.
- **Deterministic IDs & Change Hashes:** Stable UUIDv5 chunk IDs derived from `(source, heading_path, chunk_index)` plus BLAKE3 `content_hash` for idempotent vector DB upserts and incremental re-embedding.
- **Optional Page Matching & Auditing (`pages`):** Enrich chunks with real book page numbers from external TOC JSON files (preserving duplicate keys) and audit for missing pages, regressions, chapter stalls, ghost duplicates, and excessive repetition.
- **OpenAI-Compatible Async Embeddings:** Batched embedding client supporting OpenAI and local servers (Ollama, vLLM) with optional API keys, transient retry/backoff, fail-closed vector validation, and incremental `content_hash` caching.
- **Built-in Vector Sinks (Qdrant & SQLite):** Pluggable `VectorSink` trait with production REST upserts to Qdrant (collection creation + HNSW tuning) and zero-server local storage in SQLite (WAL mode + IEEE 754 `f32` blobs).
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
cat notes.md | md2rag chunk - --links flatten --images strip --html flatten
```

### 4. Optional: Enrich & Audit Page Numbers (`pages`)

```bash
# Match chunk headings against a TOC JSON file
md2rag pages update chunks.jsonl --toc book_toc.json --locale tr -o chunks_with_pages.jsonl

# Audit page numbering anomalies (use --strict for non-zero exit on issues)
md2rag pages audit chunks_with_pages.jsonl --strict
```

### 5. Embed Chunks (OpenAI-Compatible + Incremental Cache)

```bash
# Embed chunks using OPENAI_API_KEY (or pass --base-url for Ollama/vLLM without a key)
md2rag embed chunks.jsonl -o embedded.jsonl

# Incremental re-embedding: reuses unchanged vectors by (id, content_hash, model)
md2rag embed chunks.jsonl --cache embedded.jsonl -o embedded.jsonl
```

### 6. Upload Embedded Chunks to Qdrant or SQLite

```bash
# Upsert to Qdrant (auto-creates collection with HNSW config when missing)
md2rag upload embedded.jsonl --to qdrant --url http://localhost:6333 --collection docs

# Upsert to a local zero-server SQLite database
md2rag upload embedded.jsonl --to sqlite --sqlite-path rag.db
```

### 7. End-to-End Pipeline (`run`)

```bash
# Markdown -> chunk -> embed (with cache) -> SQLite + JSONL snapshot
md2rag run docs/ \
  --to sqlite \
  --sqlite-path rag.db \
  --cache embedded.jsonl \
  -o embedded.jsonl
```

### Configuration Sections (`[embed]` & `[sink]`)

`md2rag init` generates commented `[embed]`, `[sink]`, `[sink.qdrant]`, `[sink.qdrant.hnsw]`, and `[sink.sqlite]` sections. API keys are referenced strictly by environment variable name (`api_key_env = "OPENAI_API_KEY"` / `"QDRANT_API_KEY"`) — never stored as raw secrets in `md2rag.toml`. A local `.env` file is loaded automatically when present.

---

## Roadmap

- **Phase 1 (Implemented):** Core library, `md2rag.toml` config, `init`, `inspect`, `chunk`, JSON/JSONL file & stdio sinks.
- **Phase 2 (Implemented):** `pages` module for TOC matching (`pages update`) and page-number anomaly auditing (`pages audit`).
- **Phase 3 (Implemented):** OpenAI-compatible `embed` client with incremental caching, `QdrantSink`, `SqliteSink`, and `embed` / `upload` / `run` CLI pipeline.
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
