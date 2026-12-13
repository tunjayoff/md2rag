# AGENTS.md — md2rag v2 Engineering Guide

This repository contains **md2rag v2**, a general-purpose Rust library and CLI tool that converts Markdown documents into customizable, embedding-ready RAG chunks.

## Architecture & Module Boundaries

`md2rag` is structured as a library crate (`src/lib.rs`) with a thin CLI adapter (`src/cli/`, `src/main.rs`). All domain logic, data models, configuration loading/validation, parsing, transformations, chunking, input discovery, and sinks live in the library crate so future modules and integrations plug in cleanly without duplicating logic.

```text
src/
├── lib.rs          # Public library API surface and re-exports
├── main.rs         # Binary entrypoint (delegates directly to cli::run)
├── error.rs        # Typed Md2RagError and Result<T>
├── model.rs        # Single source of truth: Chunk, ChunkMetadata, InspectReport
├── config.rs       # Config schema, md2rag.toml loading, precedence, validation
├── parser.rs       # YAML frontmatter & pulldown-cmark structural/marker parser
├── transform.rs    # Element policies (keep/flatten/strip), normalization, templates
├── tokenizer.rs    # Cached tiktoken-rs token counting & size measurement helpers
├── chunker.rs      # Heading-stack sectioning, page propagation, bounded sub-chunking
├── input.rs        # Deterministic input discovery (files, directories, globs, stdin)
├── sink/           # Output & input serialization adapters
│   ├── mod.rs
│   └── file.rs     # JSON / JSONL file and stdio read/write
└── cli/            # Thin clap CLI adapter over the library API
    └── mod.rs
```

### Planned Future Extensions (Keep Boundaries Clean)
- `src/pages/` — TOC matching & page-number anomaly auditing (Phase 2)
- `src/embed/` — OpenAI-compatible embedding client with incremental change detection via `content_hash` (Phase 3)
- `src/sink/{qdrant,sqlite,pgvector}.rs` — Vector database sinks consuming `Chunk` / `id` / `content_hash` (Phase 3)
- `src/web/` — Optional lightweight web inspection UI consuming the library crate (Phase 4)

## Binding Clean Code Rules

1. **Minimal, clear, high-efficiency code:** No speculative abstractions, no unused fields or options, no duplicated logic.
2. **No hardcodes or workarounds:** Zero domain-specific strings or document assumptions. Every default comes from an explicit constant or the `Config` schema.
3. **Clear module boundaries & single source of truth:** Core logic stays in library modules; `src/cli/` only parses arguments, resolves config overrides, invokes library functions, and formats stdout/stderr output. Keep `stdout` strictly clean for machine-readable output; write diagnostics and errors to `stderr`.
4. **Leave it spotless:** Zero compiler warnings, zero clippy warnings (`cargo clippy --all-targets -- -D warnings`), zero `#[allow(...)]` lint suppressions unless strictly unavoidable and documented, zero dead code, zero debug prints.
5. **Measure and verify:** Write thorough unit and CLI integration tests alongside every module; verify edge cases (UTF-8, code fences, heading isolation, overlap bounds, config precedence) with real inputs.
6. **Fail-closed on ambiguity/invalid input:** Never silently ignore invalid config values, malformed YAML frontmatter, invalid UTF-8, missing files, or invalid `overlap >= max_size`. Always return explicit typed `Md2RagError` variants.

## Required Verification Checks

Run all checks before committing (always under `timeout` in automated environments):

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```
