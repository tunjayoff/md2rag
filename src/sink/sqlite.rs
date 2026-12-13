use std::fs;
use std::path::Path;

use async_trait::async_trait;
use rusqlite::{params, Connection};

use crate::config::SqliteConfig;
use crate::error::{Md2RagError, Result};
use crate::model::{EmbeddedChunk, UploadReport};
use crate::sink::vector::{payload_text, validate_embedded_records, VectorSink};

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    title TEXT,
    text TEXT NOT NULL,
    original_text TEXT,
    content_hash TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    char_count INTEGER NOT NULL,
    page_number INTEGER,
    metadata_json TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);
CREATE INDEX IF NOT EXISTS idx_chunks_content_hash ON chunks(content_hash);
"#;

const UPSERT_SQL: &str = r#"
INSERT OR REPLACE INTO chunks (
    id,
    source,
    title,
    text,
    original_text,
    content_hash,
    token_count,
    char_count,
    page_number,
    metadata_json,
    embedding_model,
    embedding_dim,
    embedding
) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
"#;

/// Local zero-server SQLite vector sink storing chunks and little-endian IEEE 754 f32 embeddings.
#[derive(Debug, Clone)]
pub struct SqliteSink {
    config: SqliteConfig,
    use_original_text: bool,
}

impl SqliteSink {
    /// Creates a new [`SqliteSink`] targeting `config.path`.
    pub fn new(config: SqliteConfig, use_original_text: bool) -> Result<Self> {
        if config.path.trim().is_empty() {
            return Err(Md2RagError::Validation(
                "sink.sqlite.path must not be empty".to_string(),
            ));
        }

        Ok(Self {
            config,
            use_original_text,
        })
    }

    /// Returns the configured SQLite file path.
    pub fn path(&self) -> &str {
        &self.config.path
    }
}

/// Encodes a slice of `f32` embedding values as little-endian IEEE 754 bytes.
pub fn encode_embedding_f32(embedding: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(embedding));
    for value in embedding {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Decodes little-endian IEEE 754 bytes back into a `Vec<f32>`, failing closed on invalid length.
pub fn decode_embedding_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        return Err(Md2RagError::Sink(format!(
            "invalid SQLite embedding blob length {} (must be a multiple of 4 bytes)",
            bytes.len()
        )));
    }
    let mut values = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        let arr: [u8; 4] = [chunk[0], chunk[1], chunk[2], chunk[3]];
        values.push(f32::from_le_bytes(arr));
    }
    Ok(values)
}

#[async_trait]
impl VectorSink for SqliteSink {
    fn target_name(&self) -> &'static str {
        "sqlite"
    }

    async fn upsert(&self, records: &[EmbeddedChunk]) -> Result<UploadReport> {
        validate_embedded_records(records)?;

        let path = self.config.path.clone();
        let use_original = self.use_original_text;
        let owned_records = records.to_vec();
        let target_name = self.target_name().to_string();

        tokio::task::spawn_blocking(move || {
            upsert_sqlite_sync(&path, &owned_records, use_original, &target_name)
        })
        .await
        .map_err(|err| Md2RagError::Sink(format!("SQLite worker task failed: {err}")))?
    }
}

fn upsert_sqlite_sync(
    db_path: &str,
    records: &[EmbeddedChunk],
    use_original_text: bool,
    target_name: &str,
) -> Result<UploadReport> {
    if db_path != ":memory:" {
        if let Some(parent) = Path::new(db_path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|err| {
                    Md2RagError::io(
                        format!("creating parent directories for SQLite DB '{db_path}'"),
                        err,
                    )
                })?;
            }
        }
    }

    let mut conn = Connection::open(db_path).map_err(|err| {
        Md2RagError::Sink(format!("failed to open SQLite database '{db_path}': {err}"))
    })?;

    conn.execute_batch("PRAGMA journal_mode = WAL;")
        .map_err(|err| {
            Md2RagError::Sink(format!(
                "failed to enable WAL mode on SQLite database '{db_path}': {err}"
            ))
        })?;

    let existed: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chunks')",
            [],
            |row| row.get::<_, i64>(0),
        )
        .map(|flag| flag != 0)
        .map_err(|err| {
            Md2RagError::Sink(format!(
                "failed to inspect schema of SQLite database '{db_path}': {err}"
            ))
        })?;

    conn.execute_batch(SCHEMA_SQL).map_err(|err| {
        Md2RagError::Sink(format!(
            "failed to initialize SQLite schema in '{db_path}': {err}"
        ))
    })?;

    let tx = conn.transaction().map_err(|err| {
        Md2RagError::Sink(format!(
            "failed to begin SQLite transaction in '{db_path}': {err}"
        ))
    })?;

    {
        let mut stmt = tx.prepare(UPSERT_SQL).map_err(|err| {
            Md2RagError::Sink(format!(
                "failed to prepare SQLite upsert statement in '{db_path}': {err}"
            ))
        })?;

        for record in records {
            let text = payload_text(record, use_original_text);
            let metadata_json = serde_json::to_string(&record.chunk.metadata).map_err(|err| {
                Md2RagError::Serialization(format!(
                    "failed to serialize metadata for chunk '{}': {err}",
                    record.chunk.id
                ))
            })?;
            let token_count = i64::try_from(record.chunk.token_count).map_err(|_| {
                Md2RagError::Sink(format!(
                    "token_count overflow for chunk '{}'",
                    record.chunk.id
                ))
            })?;
            let char_count = i64::try_from(record.chunk.char_count).map_err(|_| {
                Md2RagError::Sink(format!(
                    "char_count overflow for chunk '{}'",
                    record.chunk.id
                ))
            })?;
            let embedding_dim = i64::try_from(record.embedding_dim).map_err(|_| {
                Md2RagError::Sink(format!(
                    "embedding_dim overflow for chunk '{}'",
                    record.chunk.id
                ))
            })?;
            let page_number = record.chunk.metadata.page_number.map(i64::from);
            let embedding_blob = encode_embedding_f32(&record.embedding);

            stmt.execute(params![
                record.chunk.id,
                record.chunk.metadata.source,
                record.chunk.metadata.title,
                text,
                record.chunk.original_text,
                record.chunk.content_hash,
                token_count,
                char_count,
                page_number,
                metadata_json,
                record.embedding_model,
                embedding_dim,
                embedding_blob,
            ])
            .map_err(|err| {
                Md2RagError::Sink(format!(
                    "failed to upsert chunk '{}' into SQLite '{db_path}': {err}",
                    record.chunk.id
                ))
            })?;
        }
    }

    tx.commit().map_err(|err| {
        Md2RagError::Sink(format!(
            "failed to commit SQLite transaction in '{db_path}': {err}"
        ))
    })?;

    Ok(UploadReport {
        target: target_name.to_string(),
        destination: db_path.to_string(),
        uploaded_chunks: records.len(),
        collection_created: !existed,
    })
}
