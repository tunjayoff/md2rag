//! `md2rag` v2 — general-purpose Markdown to embedding-ready RAG chunker library and CLI.

pub mod chunker;
pub mod cli;
pub mod config;
pub mod embed;
pub mod error;
pub mod input;
pub mod model;
pub mod pages;
pub mod parser;
pub mod sink;
pub mod tokenizer;
pub mod transform;
pub mod web;

pub use chunker::{chunk_inputs, chunk_markdown, inspect_inputs};
pub use config::{
    resolve_env_secret, ChunkConfig, Config, ConfigOverrides, DistanceMetric, ElementPolicy,
    EmbedConfig, HnswConfig, Locale, MetadataConfig, NormalizeConfig, OutputConfig, OutputFormat,
    QdrantConfig, SinkConfig, SinkTarget, SizeUnit, SqliteConfig, TokenizerKind, TransformConfig,
};
pub use embed::EmbeddingClient;
pub use error::{Md2RagError, Result};
pub use input::{discover_inputs, read_input, InputSource};
pub use model::{
    content_hash, deterministic_chunk_id, deterministic_chunk_id_with_occurrence, Chunk,
    ChunkMetadata, EmbedReport, EmbeddedChunk, FileInspectSummary, InspectReport, UploadReport,
    CHUNK_ID_NAMESPACE, STDIN_SOURCE,
};
pub use pages::{
    audit_chunk_pages, load_toc, parse_toc_str, update_chunk_pages, PageAuditOptions,
    PageAuditReport, PageIssue, PageIssueKind, PageUpdateOptions, PageUpdateReport, TocEntry,
};
pub use parser::{parse_document, PageMarker, ParsedDocument, ParsedHeading};
pub use sink::{
    decode_embedding_f32, encode_embedding_f32, format_chunks, payload_text, read_chunks,
    read_embedded_chunks, validate_embedded_records, write_chunks, write_embedded_chunks,
    QdrantSink, SqliteSink, VectorSink,
};
pub use tokenizer::{count_tokens, measure_size};
pub use transform::{normalize_text, render_context_template, transform_markdown, TemplateContext};
pub use web::{build_router, serve};
