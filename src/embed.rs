use std::collections::HashMap;
use std::time::Duration;

use reqwest::StatusCode;
use serde::{Deserialize, Serialize};

use crate::config::EmbedConfig;
use crate::error::{Md2RagError, Result};
use crate::model::{Chunk, EmbedReport, EmbeddedChunk};

const DEFAULT_RETRY_BASE_DELAY: Duration = Duration::from_millis(500);
const MAX_RETRY_DELAY: Duration = Duration::from_secs(30);
const MAX_ERROR_BODY_CHARS: usize = 512;

/// Async OpenAI-compatible embeddings client with retry/backoff and incremental caching.
#[derive(Debug, Clone)]
pub struct EmbeddingClient {
    http: reqwest::Client,
    config: EmbedConfig,
    endpoint: String,
    api_key: Option<String>,
    retry_base_delay: Duration,
}

#[derive(Debug, Serialize)]
struct EmbeddingsRequest<'a> {
    model: &'a str,
    input: &'a [&'a str],
    encoding_format: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct EmbeddingsResponse {
    data: Vec<EmbeddingItem>,
}

#[derive(Debug, Deserialize)]
struct EmbeddingItem {
    index: usize,
    embedding: Vec<f32>,
}

impl EmbeddingClient {
    /// Creates a new [`EmbeddingClient`] from validated [`EmbedConfig`] and an optional API key.
    ///
    /// Local OpenAI-compatible servers (e.g. Ollama, vLLM) do not require an API key; when
    /// `api_key` is `None` or blank, the `Authorization` header is omitted.
    pub fn new(config: EmbedConfig, api_key: Option<String>) -> Result<Self> {
        validate_embed_config(&config)?;

        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(config.timeout_secs))
            .build()
            .map_err(|err| {
                Md2RagError::Embedding(format!("failed to initialize HTTP client: {err}"))
            })?;

        let trimmed_base = config.base_url.trim().trim_end_matches('/');
        let endpoint = format!("{trimmed_base}/embeddings");

        let normalized_key = api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());

        Ok(Self {
            http,
            config,
            endpoint,
            api_key: normalized_key,
            retry_base_delay: DEFAULT_RETRY_BASE_DELAY,
        })
    }

    /// Overrides the base exponential backoff delay used between retry attempts.
    pub fn with_retry_base_delay(mut self, delay: Duration) -> Self {
        self.retry_base_delay = delay;
        self
    }

    /// Returns the active [`EmbedConfig`].
    pub fn config(&self) -> &EmbedConfig {
        &self.config
    }

    /// Embeds `chunks` in configured batches, reusing matching entries from `cache` when valid.
    ///
    /// Cache entries are matched by `(chunk.id, chunk.content_hash, config.model)`.
    /// Output order strictly matches the input `chunks` order.
    pub async fn embed_chunks(
        &self,
        chunks: &[Chunk],
        cache: &[EmbeddedChunk],
    ) -> Result<(Vec<EmbeddedChunk>, EmbedReport)> {
        if chunks.is_empty() {
            return Ok((
                Vec::new(),
                EmbedReport {
                    total_chunks: 0,
                    embedded_chunks: 0,
                    cached_chunks: 0,
                    embedding_dim: 0,
                    model: self.config.model.clone(),
                },
            ));
        }

        let cache_index = build_cache_index(cache, &self.config.model, self.config.dimensions);

        let mut slots: Vec<Option<EmbeddedChunk>> = vec![None; chunks.len()];
        let mut pending: Vec<(usize, &Chunk)> = Vec::new();
        let mut cached_count: usize = 0;
        let mut expected_dim: Option<usize> = self.config.dimensions;

        for (idx, chunk) in chunks.iter().enumerate() {
            let key = (chunk.id.as_str(), chunk.content_hash.as_str());
            if let Some(cached) = cache_index.get(&key) {
                let dim = cached.embedding.len();
                match expected_dim {
                    Some(exp) if exp != dim => {
                        return Err(Md2RagError::Embedding(format!(
                            "inconsistent cached embedding dimension for chunk '{}': expected {exp}, got {dim}",
                            chunk.id
                        )));
                    }
                    None => expected_dim = Some(dim),
                    _ => {}
                }

                slots[idx] = Some(EmbeddedChunk {
                    chunk: chunk.clone(),
                    embedding: cached.embedding.clone(),
                    embedding_model: self.config.model.clone(),
                    embedding_dim: dim,
                });
                cached_count += 1;
            } else {
                pending.push((idx, chunk));
            }
        }

        let mut newly_embedded: usize = 0;
        for batch in pending.chunks(self.config.batch_size) {
            let inputs: Vec<&str> = batch.iter().map(|(_, c)| c.text.as_str()).collect();
            let vectors = self.embed_batch(&inputs, expected_dim).await?;

            for ((orig_idx, chunk), vector) in batch.iter().zip(vectors.into_iter()) {
                let dim = vector.len();
                if let Some(exp) = expected_dim {
                    if exp != dim {
                        return Err(Md2RagError::Embedding(format!(
                            "inconsistent embedding dimension for chunk '{}': expected {exp}, got {dim}",
                            chunk.id
                        )));
                    }
                } else {
                    expected_dim = Some(dim);
                }

                slots[*orig_idx] = Some(EmbeddedChunk {
                    chunk: (*chunk).clone(),
                    embedding: vector,
                    embedding_model: self.config.model.clone(),
                    embedding_dim: dim,
                });
                newly_embedded += 1;
            }
        }

        let mut results = Vec::with_capacity(chunks.len());
        for (idx, slot) in slots.into_iter().enumerate() {
            let record = slot.ok_or_else(|| {
                Md2RagError::Embedding(format!("missing embedded chunk at index {idx}"))
            })?;
            results.push(record);
        }

        let report = EmbedReport {
            total_chunks: chunks.len(),
            embedded_chunks: newly_embedded,
            cached_chunks: cached_count,
            embedding_dim: expected_dim.unwrap_or(0),
            model: self.config.model.clone(),
        };

        Ok((results, report))
    }

    async fn embed_batch(
        &self,
        inputs: &[&str],
        expected_dim: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        let payload = EmbeddingsRequest {
            model: &self.config.model,
            input: inputs,
            encoding_format: "float",
            dimensions: self.config.dimensions,
        };

        let max_attempts = self.config.max_retries.saturating_add(1);
        let mut last_error: Option<Md2RagError> = None;

        for attempt in 0..max_attempts {
            let mut req = self.http.post(&self.endpoint).json(&payload);
            if let Some(ref key) = self.api_key {
                req = req.bearer_auth(key);
            }

            let response = match req.send().await {
                Ok(resp) => resp,
                Err(err) => {
                    last_error = Some(Md2RagError::Embedding(format!(
                        "embedding request to '{}' failed: {err}",
                        self.endpoint
                    )));
                    if attempt + 1 < max_attempts {
                        tokio::time::sleep(backoff_delay(self.retry_base_delay, attempt)).await;
                        continue;
                    }
                    break;
                }
            };

            let status = response.status();
            if status.is_success() {
                let parsed: EmbeddingsResponse = response.json().await.map_err(|err| {
                    Md2RagError::Embedding(format!(
                        "failed to parse embedding response JSON from '{}': {err}",
                        self.endpoint
                    ))
                })?;
                return validate_and_order_embeddings(parsed.data, inputs.len(), expected_dim);
            }

            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "<unreadable response body>".to_string());
            let snippet = truncate_str(&body, MAX_ERROR_BODY_CHARS);
            let err = Md2RagError::Embedding(format!(
                "embedding API '{}' returned HTTP {}: {}",
                self.endpoint,
                status.as_u16(),
                snippet
            ));

            if is_retryable_status(status) && attempt + 1 < max_attempts {
                last_error = Some(err);
                tokio::time::sleep(backoff_delay(self.retry_base_delay, attempt)).await;
                continue;
            }

            return Err(err);
        }

        Err(last_error.unwrap_or_else(|| {
            Md2RagError::Embedding(format!("embedding request to '{}' failed", self.endpoint))
        }))
    }
}

fn validate_embed_config(config: &EmbedConfig) -> Result<()> {
    if config.base_url.trim().is_empty() {
        return Err(Md2RagError::Validation(
            "embed.base_url must not be empty".to_string(),
        ));
    }
    if config.model.trim().is_empty() {
        return Err(Md2RagError::Validation(
            "embed.model must not be empty".to_string(),
        ));
    }
    if config.batch_size == 0 {
        return Err(Md2RagError::Validation(
            "embed.batch_size must be at least 1".to_string(),
        ));
    }
    if config.timeout_secs == 0 {
        return Err(Md2RagError::Validation(
            "embed.timeout_secs must be at least 1".to_string(),
        ));
    }
    if config.dimensions == Some(0) {
        return Err(Md2RagError::Validation(
            "embed.dimensions must be at least 1 when set".to_string(),
        ));
    }
    Ok(())
}

fn build_cache_index<'a>(
    cache: &'a [EmbeddedChunk],
    target_model: &str,
    target_dim: Option<usize>,
) -> HashMap<(&'a str, &'a str), &'a EmbeddedChunk> {
    let mut index = HashMap::new();
    for entry in cache {
        if entry.embedding_model != target_model {
            continue;
        }
        if entry.embedding.is_empty() || entry.embedding.len() != entry.embedding_dim {
            continue;
        }
        if let Some(dim) = target_dim {
            if entry.embedding.len() != dim {
                continue;
            }
        }
        if !entry.embedding.iter().all(|v| v.is_finite()) {
            continue;
        }
        index.insert(
            (entry.chunk.id.as_str(), entry.chunk.content_hash.as_str()),
            entry,
        );
    }
    index
}

fn validate_and_order_embeddings(
    mut items: Vec<EmbeddingItem>,
    expected_count: usize,
    expected_dim: Option<usize>,
) -> Result<Vec<Vec<f32>>> {
    if items.len() != expected_count {
        return Err(Md2RagError::Embedding(format!(
            "embedding count mismatch: sent {expected_count} input(s), received {}",
            items.len()
        )));
    }

    items.sort_by_key(|item| item.index);

    let mut batch_dim = expected_dim;
    let mut vectors = Vec::with_capacity(expected_count);

    for (expected_idx, item) in items.into_iter().enumerate() {
        if item.index != expected_idx {
            return Err(Md2RagError::Embedding(format!(
                "invalid embedding item index: expected {expected_idx}, got {}",
                item.index
            )));
        }

        if item.embedding.is_empty() {
            return Err(Md2RagError::Embedding(format!(
                "received empty embedding vector at batch index {expected_idx}"
            )));
        }

        if let Some((pos, val)) = item
            .embedding
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_finite())
        {
            return Err(Md2RagError::Embedding(format!(
                "non-finite float ({val}) at vector index {pos} of batch item {expected_idx}"
            )));
        }

        let dim = item.embedding.len();
        match batch_dim {
            Some(exp) if exp != dim => {
                return Err(Md2RagError::Embedding(format!(
                    "embedding dimension mismatch at batch item {expected_idx}: expected {exp}, got {dim}"
                )));
            }
            None => batch_dim = Some(dim),
            _ => {}
        }

        vectors.push(item.embedding);
    }

    Ok(vectors)
}

fn is_retryable_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::TOO_MANY_REQUESTS
            | StatusCode::INTERNAL_SERVER_ERROR
            | StatusCode::BAD_GATEWAY
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::GATEWAY_TIMEOUT
    )
}

fn backoff_delay(base: Duration, attempt: usize) -> Duration {
    let shift = u32::try_from(attempt).unwrap_or(u32::MAX).min(10);
    let factor = 1u32 << shift;
    base.saturating_mul(factor).min(MAX_RETRY_DELAY)
}

fn truncate_str(input: &str, max_chars: usize) -> String {
    let trimmed = input.trim();
    let mut chars = trimmed.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}
