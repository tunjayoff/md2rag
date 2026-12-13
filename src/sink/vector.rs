use async_trait::async_trait;

use crate::error::{Md2RagError, Result};
use crate::model::{EmbeddedChunk, UploadReport};

/// Pluggable destination for upserting [`EmbeddedChunk`] records.
#[async_trait]
pub trait VectorSink: Send + Sync {
    /// Short identifier for this sink target (e.g. `"qdrant"` or `"sqlite"`).
    fn target_name(&self) -> &'static str;

    /// Upserts `records` idempotently into the target vector store.
    async fn upsert(&self, records: &[EmbeddedChunk]) -> Result<UploadReport>;
}

/// Validates embedded records fail-closed and returns their shared vector dimensionality.
///
/// Returns `Ok(0)` when `records` is empty. Rejects blank chunk IDs, empty vectors,
/// non-finite floats (`NaN`/`Infinity`), mismatched `embedding_dim`, or inconsistent
/// vector dimensions across records.
pub fn validate_embedded_records(records: &[EmbeddedChunk]) -> Result<usize> {
    if records.is_empty() {
        return Ok(0);
    }

    let mut expected_dim: Option<usize> = None;

    for (idx, record) in records.iter().enumerate() {
        if record.chunk.id.trim().is_empty() {
            return Err(Md2RagError::Sink(format!(
                "record at index {idx} has an empty chunk id"
            )));
        }

        let len = record.embedding.len();
        if len == 0 {
            return Err(Md2RagError::Sink(format!(
                "record '{}' at index {idx} has an empty embedding vector",
                record.chunk.id
            )));
        }

        if record.embedding_dim != len {
            return Err(Md2RagError::Sink(format!(
                "record '{}' has embedding_dim={} but vector length is {len}",
                record.chunk.id, record.embedding_dim
            )));
        }

        if let Some((pos, val)) = record
            .embedding
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_finite())
        {
            return Err(Md2RagError::Sink(format!(
                "record '{}' contains non-finite float ({val}) at vector index {pos}",
                record.chunk.id
            )));
        }

        match expected_dim {
            Some(exp) if exp != len => {
                return Err(Md2RagError::Sink(format!(
                    "inconsistent embedding dimension for record '{}': expected {exp}, got {len}",
                    record.chunk.id
                )));
            }
            None => expected_dim = Some(len),
            _ => {}
        }
    }

    Ok(expected_dim.unwrap_or(0))
}

/// Selects the payload text stored in a vector sink for `record`.
///
/// When `use_original` is `true`, prefers `original_text` if present, falling back to `text`.
pub fn payload_text(record: &EmbeddedChunk, use_original: bool) -> &str {
    if use_original {
        record
            .chunk
            .original_text
            .as_deref()
            .unwrap_or(record.chunk.text.as_str())
    } else {
        record.chunk.text.as_str()
    }
}
