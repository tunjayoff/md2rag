//! `md2rag` v2 — general-purpose Markdown to embedding-ready RAG chunker library and CLI.

pub mod chunker;
pub mod cli;
pub mod config;
pub mod error;
pub mod input;
pub mod model;
pub mod pages;
pub mod parser;
pub mod sink;
pub mod tokenizer;
pub mod transform;

pub use chunker::{chunk_inputs, chunk_markdown, inspect_inputs};
pub use config::{
    ChunkConfig, Config, ConfigOverrides, ElementPolicy, Locale, MetadataConfig, NormalizeConfig,
    OutputConfig, OutputFormat, SizeUnit, TokenizerKind, TransformConfig,
};
pub use error::{Md2RagError, Result};
pub use input::{discover_inputs, read_input, InputSource};
pub use model::{
    content_hash, deterministic_chunk_id, Chunk, ChunkMetadata, FileInspectSummary, InspectReport,
    CHUNK_ID_NAMESPACE, STDIN_SOURCE,
};
pub use pages::{
    audit_chunk_pages, load_toc, parse_toc_str, update_chunk_pages, PageAuditOptions,
    PageAuditReport, PageIssue, PageIssueKind, PageUpdateOptions, PageUpdateReport, TocEntry,
};
pub use parser::{parse_document, PageMarker, ParsedDocument, ParsedHeading};
pub use sink::{read_chunks, write_chunks};
pub use tokenizer::{count_tokens, measure_size};
pub use transform::{normalize_text, render_context_template, transform_markdown, TemplateContext};
