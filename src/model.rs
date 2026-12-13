use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Fixed UUIDv5 namespace for deterministic `md2rag` chunk IDs.
///
/// Generated once for `md2rag` v2 so identical `(source, heading_path, chunk_index)`
/// tuples produce identical UUIDs across runs for idempotent vector database upserts.
pub const CHUNK_ID_NAMESPACE: Uuid = Uuid::from_bytes([
    0x6d, 0x64, 0x32, 0x72, 0x61, 0x67, 0x56, 0x32, 0x9c, 0x4b, 0x7e, 0x21, 0xa8, 0x5f, 0x30, 0x19,
]);

/// Canonical `source` label used when reading Markdown from standard input.
pub const STDIN_SOURCE: &str = "<stdin>";

/// A single embedding-ready chunk produced from a Markdown document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    /// Deterministic UUIDv5 derived from `(source, heading_path, chunk_index)`.
    pub id: String,
    /// Final embedding-ready text after element policies, normalization, and template rendering.
    pub text: String,
    /// Original raw Markdown slice preserved when `transform.keep_original` is enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_text: Option<String>,
    /// BLAKE3 hex digest of `text` for incremental re-embedding change detection.
    pub content_hash: String,
    /// Token count of `text` using the configured tokenizer.
    pub token_count: usize,
    /// Unicode scalar (`chars().count()`) count of `text`.
    pub char_count: usize,
    /// Structural and source metadata attached to the chunk.
    pub metadata: ChunkMetadata,
}

/// Metadata describing where a [`Chunk`] originated in its source document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkMetadata {
    /// Relative/display file path or `"<stdin>"`.
    pub source: String,
    /// Document title (explicit config/CLI > frontmatter `title` > first H1 > filename stem).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Active heading hierarchy keyed by `h1..h6` or configured mapped names.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headings: BTreeMap<String, String>,
    /// Ordered list of active heading titles from root to current section.
    #[serde(default)]
    pub heading_path: Vec<String>,
    /// Active page number populated from `<!-- page: N -->` markers (or TOC alignment).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_number: Option<u32>,
    /// 0-based index of this chunk within its section.
    pub chunk_index: usize,
    /// Total number of chunks produced for this section.
    pub chunk_count: usize,
    /// Parsed YAML frontmatter fields when `metadata.include_frontmatter` is enabled.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub frontmatter: BTreeMap<String, serde_json::Value>,
}

/// Per-file summary produced by `md2rag inspect`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileInspectSummary {
    /// Display source path or `"<stdin>"`.
    pub source: String,
    /// Resolved document title, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Whether YAML frontmatter was detected.
    pub has_frontmatter: bool,
    /// Heading count per level (`h1`..`h6`).
    pub heading_counts: BTreeMap<String, usize>,
    /// Total number of Markdown headings detected outside code blocks.
    pub total_headings: usize,
    /// Number of inline `<!-- page: N -->` markers detected.
    pub page_markers: usize,
    /// Number of chunks produced under the active configuration.
    pub estimated_chunks: usize,
    /// Sum of `token_count` across all chunks in this file.
    pub total_tokens: usize,
    /// Sum of `char_count` across all chunks in this file.
    pub total_chars: usize,
    /// Minimum chunk token count (0 if no chunks).
    pub min_chunk_tokens: usize,
    /// Maximum chunk token count (0 if no chunks).
    pub max_chunk_tokens: usize,
    /// Mean chunk token count (0.0 if no chunks).
    pub avg_chunk_tokens: f64,
}

/// Aggregated inspection report across one or more inputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectReport {
    /// Per-file summaries in deterministic input order.
    pub files: Vec<FileInspectSummary>,
    /// Total number of inspected inputs.
    pub total_files: usize,
    /// Total estimated chunks across all files.
    pub total_chunks: usize,
    /// Total tokens across all chunks.
    pub total_tokens: usize,
    /// Total Unicode characters across all chunks.
    pub total_chars: usize,
    /// Minimum chunk token count across all chunks (0 if empty).
    pub min_chunk_tokens: usize,
    /// Maximum chunk token count across all chunks (0 if empty).
    pub max_chunk_tokens: usize,
    /// Mean chunk token count across all chunks (0.0 if empty).
    pub avg_chunk_tokens: f64,
    /// Tokenizer used for token counts.
    pub tokenizer: String,
    /// Active heading split depth.
    pub depth: u8,
    /// Active maximum chunk size limit, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_size: Option<usize>,
    /// Active overlap size.
    pub overlap: usize,
}

/// A [`Chunk`] paired with its dense embedding vector and model metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddedChunk {
    /// Underlying chunk content and metadata, flattened in serialized JSON/JSONL.
    #[serde(flatten)]
    pub chunk: Chunk,
    /// Dense floating-point embedding vector.
    pub embedding: Vec<f32>,
    /// Embedding model identifier used to produce `embedding`.
    pub embedding_model: String,
    /// Dimensionality of `embedding`.
    pub embedding_dim: usize,
}

/// Summary report produced after embedding a batch of chunks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbedReport {
    /// Total number of input chunks processed.
    pub total_chunks: usize,
    /// Number of chunks newly embedded via the embedding provider.
    pub embedded_chunks: usize,
    /// Number of chunks reused from the incremental cache.
    pub cached_chunks: usize,
    /// Dimensionality of the produced embeddings (0 when `total_chunks == 0`).
    pub embedding_dim: usize,
    /// Embedding model identifier used.
    pub model: String,
}

/// Summary report produced after upserting embedded chunks into a vector sink.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UploadReport {
    /// Logical sink target name (e.g. `"qdrant"` or `"sqlite"`).
    pub target: String,
    /// Destination identifier (e.g. Qdrant collection URL or SQLite database path).
    pub destination: String,
    /// Total number of embedded chunks upserted.
    pub uploaded_chunks: usize,
    /// Whether the destination collection/table was newly created during this upload.
    pub collection_created: bool,
}

/// Computes a deterministic UUIDv5 for a chunk slot `(source, heading_path, chunk_index)`.
///
/// Length-prefixed encoding prevents ambiguity between path segments containing delimiters.
/// Equivalent to [`deterministic_chunk_id_with_occurrence`] with `occurrence == 0`.
pub fn deterministic_chunk_id(source: &str, heading_path: &[String], chunk_index: usize) -> String {
    deterministic_chunk_id_with_occurrence(source, heading_path, 0, chunk_index)
}

/// Computes a deterministic UUIDv5 for a chunk slot `(source, heading_path, occurrence, chunk_index)`.
///
/// When `occurrence == 0`, the encoded payload is byte-for-byte identical to
/// [`deterministic_chunk_id`]. When `occurrence > 0` (for duplicate sibling headings in the
/// same document), a distinct trailing tag and length-disambiguated `occurrence` value are
/// appended after `chunk_index`, making collisions with `occurrence == 0` or any other
/// `occurrence` impossible.
pub fn deterministic_chunk_id_with_occurrence(
    source: &str,
    heading_path: &[String],
    occurrence: usize,
    chunk_index: usize,
) -> String {
    let mut payload = Vec::with_capacity(source.len() + 48);
    payload.extend_from_slice(&(source.len() as u64).to_be_bytes());
    payload.extend_from_slice(source.as_bytes());
    payload.extend_from_slice(&(heading_path.len() as u64).to_be_bytes());
    for segment in heading_path {
        payload.extend_from_slice(&(segment.len() as u64).to_be_bytes());
        payload.extend_from_slice(segment.as_bytes());
    }
    payload.extend_from_slice(&(chunk_index as u64).to_be_bytes());
    if occurrence > 0 {
        payload.extend_from_slice(b"\x01occ");
        payload.extend_from_slice(&(occurrence as u64).to_be_bytes());
    }

    Uuid::new_v5(&CHUNK_ID_NAMESPACE, &payload).to_string()
}

/// Computes the BLAKE3 lowercase hex digest of `text`.
pub fn content_hash(text: &str) -> String {
    blake3::hash(text.as_bytes()).to_hex().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_id_is_deterministic_and_collision_free() {
        let path_a = vec!["Chapter 1".to_string(), "Section A".to_string()];
        let path_b = vec!["Chapter 1/Section A".to_string()];

        let id1 = deterministic_chunk_id("doc.md", &path_a, 0);
        let id2 = deterministic_chunk_id("doc.md", &path_a, 0);
        let id3 = deterministic_chunk_id("doc.md", &path_b, 0);
        let id4 = deterministic_chunk_id("doc.md", &path_a, 1);

        assert_eq!(id1, id2);
        assert_ne!(id1, id3);
        assert_ne!(id1, id4);

        // Occurrence 0 must match deterministic_chunk_id byte-for-byte; higher occurrences stay distinct.
        let occ0 = deterministic_chunk_id_with_occurrence("doc.md", &path_a, 0, 0);
        let occ1 = deterministic_chunk_id_with_occurrence("doc.md", &path_a, 1, 0);
        let occ2 = deterministic_chunk_id_with_occurrence("doc.md", &path_a, 2, 0);
        assert_eq!(occ0, id1);
        assert_ne!(occ0, occ1);
        assert_ne!(occ1, occ2);
        assert_ne!(occ0, occ2);
    }

    #[test]
    fn content_hash_changes_when_text_changes() {
        let h1 = content_hash("hello world");
        let h2 = content_hash("hello world");
        let h3 = content_hash("hello world!");

        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
        assert_eq!(h1.len(), 64);
    }
}
