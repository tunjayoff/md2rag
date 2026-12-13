use std::time::Duration;

use async_trait::async_trait;
use reqwest::{RequestBuilder, StatusCode};
use serde::Serialize;

use crate::config::QdrantConfig;
use crate::error::{Md2RagError, Result};
use crate::model::{ChunkMetadata, EmbeddedChunk, UploadReport};
use crate::sink::vector::{payload_text, validate_embedded_records, VectorSink};

const MAX_ERROR_BODY_CHARS: usize = 512;

/// Vector sink that upserts [`EmbeddedChunk`] records into Qdrant over its REST API.
#[derive(Debug, Clone)]
pub struct QdrantSink {
    http: reqwest::Client,
    config: QdrantConfig,
    base_url: String,
    api_key: Option<String>,
    use_original_text: bool,
}

#[derive(Debug, Serialize)]
struct CreateCollectionRequest<'a> {
    vectors: VectorParams<'a>,
    hnsw_config: HnswPayload,
}

#[derive(Debug, Serialize)]
struct VectorParams<'a> {
    size: usize,
    distance: &'a str,
}

#[derive(Debug, Serialize)]
struct HnswPayload {
    m: usize,
    ef_construct: usize,
    full_scan_threshold: usize,
    max_indexing_threads: usize,
    on_disk: bool,
}

#[derive(Debug, Serialize)]
struct UpsertPointsRequest<'a> {
    points: Vec<QdrantPoint<'a>>,
}

#[derive(Debug, Serialize)]
struct QdrantPoint<'a> {
    id: &'a str,
    vector: &'a [f32],
    payload: QdrantPayload<'a>,
}

#[derive(Debug, Serialize)]
struct QdrantPayload<'a> {
    text: &'a str,
    content_hash: &'a str,
    token_count: usize,
    char_count: usize,
    embedding_model: &'a str,
    metadata: &'a ChunkMetadata,
}

impl QdrantSink {
    /// Creates a new [`QdrantSink`] from validated [`QdrantConfig`].
    pub fn new(
        config: QdrantConfig,
        api_key: Option<String>,
        use_original_text: bool,
    ) -> Result<Self> {
        validate_qdrant_config(&config)?;

        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(config.timeout_secs))
            .build()
            .map_err(|err| {
                Md2RagError::Sink(format!("failed to initialize Qdrant HTTP client: {err}"))
            })?;

        let base_url = config.url.trim().trim_end_matches('/').to_string();
        let normalized_key = api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());

        Ok(Self {
            http,
            config,
            base_url,
            api_key: normalized_key,
            use_original_text,
        })
    }

    fn with_auth(&self, builder: RequestBuilder) -> RequestBuilder {
        match &self.api_key {
            Some(key) => builder.header("api-key", key),
            None => builder,
        }
    }

    async fn ensure_collection(&self, vector_dim: usize) -> Result<bool> {
        let collection_url = format!(
            "{}/collections/{}",
            self.base_url,
            self.config.collection.trim()
        );

        let check_resp = self
            .with_auth(self.http.get(&collection_url))
            .send()
            .await
            .map_err(|err| {
                Md2RagError::Sink(format!(
                    "failed to check Qdrant collection at '{collection_url}': {err}"
                ))
            })?;

        match check_resp.status() {
            status if status.is_success() => Ok(false),
            StatusCode::NOT_FOUND => {
                let create_url = format!("{collection_url}?timeout={}", self.config.timeout_secs);
                let body = CreateCollectionRequest {
                    vectors: VectorParams {
                        size: vector_dim,
                        distance: self.config.distance.qdrant_name(),
                    },
                    hnsw_config: HnswPayload {
                        m: self.config.hnsw.m,
                        ef_construct: self.config.hnsw.ef_construct,
                        full_scan_threshold: self.config.hnsw.full_scan_threshold,
                        max_indexing_threads: self.config.hnsw.max_indexing_threads,
                        on_disk: self.config.hnsw.on_disk,
                    },
                };

                let create_resp = self
                    .with_auth(self.http.put(&create_url).json(&body))
                    .send()
                    .await
                    .map_err(|err| {
                        Md2RagError::Sink(format!(
                            "failed to create Qdrant collection at '{create_url}': {err}"
                        ))
                    })?;

                let status = create_resp.status();
                if !status.is_success() {
                    let text = read_error_snippet(create_resp).await;
                    return Err(Md2RagError::Sink(format!(
                        "Qdrant collection creation '{create_url}' returned HTTP {}: {text}",
                        status.as_u16()
                    )));
                }

                Ok(true)
            }
            status => {
                let text = read_error_snippet(check_resp).await;
                Err(Md2RagError::Sink(format!(
                    "Qdrant collection lookup '{collection_url}' returned HTTP {}: {text}",
                    status.as_u16()
                )))
            }
        }
    }
}

#[async_trait]
impl VectorSink for QdrantSink {
    fn target_name(&self) -> &'static str {
        "qdrant"
    }

    async fn upsert(&self, records: &[EmbeddedChunk]) -> Result<UploadReport> {
        let dim = validate_embedded_records(records)?;
        let destination = format!(
            "{}/collections/{}",
            self.base_url,
            self.config.collection.trim()
        );

        if records.is_empty() {
            return Ok(UploadReport {
                target: self.target_name().to_string(),
                destination,
                uploaded_chunks: 0,
                collection_created: false,
            });
        }

        let collection_created = if self.config.create_collection {
            self.ensure_collection(dim).await?
        } else {
            false
        };

        let points_url = format!("{destination}/points?wait=true");

        for batch in records.chunks(self.config.batch_size) {
            let points = batch
                .iter()
                .map(|record| QdrantPoint {
                    id: record.chunk.id.as_str(),
                    vector: record.embedding.as_slice(),
                    payload: QdrantPayload {
                        text: payload_text(record, self.use_original_text),
                        content_hash: record.chunk.content_hash.as_str(),
                        token_count: record.chunk.token_count,
                        char_count: record.chunk.char_count,
                        embedding_model: record.embedding_model.as_str(),
                        metadata: &record.chunk.metadata,
                    },
                })
                .collect();

            let req_body = UpsertPointsRequest { points };

            let resp = self
                .with_auth(self.http.put(&points_url).json(&req_body))
                .send()
                .await
                .map_err(|err| {
                    Md2RagError::Sink(format!(
                        "failed to upsert batch to Qdrant '{points_url}': {err}"
                    ))
                })?;

            let status = resp.status();
            if !status.is_success() {
                let text = read_error_snippet(resp).await;
                return Err(Md2RagError::Sink(format!(
                    "Qdrant points upsert '{points_url}' returned HTTP {}: {text}",
                    status.as_u16()
                )));
            }
        }

        Ok(UploadReport {
            target: self.target_name().to_string(),
            destination,
            uploaded_chunks: records.len(),
            collection_created,
        })
    }
}

fn validate_qdrant_config(config: &QdrantConfig) -> Result<()> {
    if config.url.trim().is_empty() {
        return Err(Md2RagError::Validation(
            "sink.qdrant.url must not be empty".to_string(),
        ));
    }
    if config.collection.trim().is_empty() {
        return Err(Md2RagError::Validation(
            "sink.qdrant.collection must not be empty".to_string(),
        ));
    }
    if config.batch_size == 0 {
        return Err(Md2RagError::Validation(
            "sink.qdrant.batch_size must be at least 1".to_string(),
        ));
    }
    if config.timeout_secs == 0 {
        return Err(Md2RagError::Validation(
            "sink.qdrant.timeout_secs must be at least 1".to_string(),
        ));
    }
    if config.hnsw.m == 0 {
        return Err(Md2RagError::Validation(
            "sink.qdrant.hnsw.m must be at least 1".to_string(),
        ));
    }
    if config.hnsw.ef_construct == 0 {
        return Err(Md2RagError::Validation(
            "sink.qdrant.hnsw.ef_construct must be at least 1".to_string(),
        ));
    }
    Ok(())
}

async fn read_error_snippet(resp: reqwest::Response) -> String {
    let raw = resp
        .text()
        .await
        .unwrap_or_else(|_| "<unreadable response body>".to_string());
    let trimmed = raw.trim();
    let mut chars = trimmed.chars();
    let prefix: String = chars.by_ref().take(MAX_ERROR_BODY_CHARS).collect();
    if chars.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}
