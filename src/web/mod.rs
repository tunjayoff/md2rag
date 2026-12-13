pub mod assets;

use std::collections::BTreeMap;
use std::process::Command as ProcessCommand;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;

use crate::chunker::chunk_markdown;
use crate::config::{
    resolve_env_secret, Config, EmbedConfig, Locale, OutputFormat, SinkConfig, SinkTarget,
    VALID_HEADING_KEYS,
};
use crate::embed::EmbeddingClient;
use crate::error::{Md2RagError, Result};
use crate::model::{Chunk, EmbedReport, UploadReport};
use crate::pages::audit::DEFAULT_MAX_CONSECUTIVE;
use crate::pages::{
    audit_chunk_pages, parse_toc_str, update_chunk_pages, PageAuditOptions, PageAuditReport,
    PageUpdateOptions, PageUpdateReport,
};
use crate::parser::{parse_document, ParsedHeading};
use crate::sink::{format_chunks, QdrantSink, SqliteSink, VectorSink};
use assets::{builtin_samples, SampleDoc, APP_JS, INDEX_HTML, STYLES_CSS};

/// Default bind address for `md2rag serve`.
pub const DEFAULT_HOST: &str = "127.0.0.1";

/// Default TCP port for `md2rag serve`.
pub const DEFAULT_PORT: u16 = 3737;

/// Maximum accepted HTTP request body size (10 MiB).
pub const MAX_BODY_BYTES: usize = 10 * 1024 * 1024;

#[derive(Clone)]
struct AppState {
    base_config: Arc<Config>,
}

/// Response returned by `GET /api/defaults`.
#[derive(Debug, Clone, Serialize)]
pub struct DefaultsResponse {
    pub version: &'static str,
    pub config: Config,
    pub toml: String,
    pub samples: Vec<SampleDoc>,
}

/// Request payload accepted by `POST /api/chunk`.
#[derive(Debug, Clone, Deserialize)]
pub struct ChunkPreviewRequest {
    pub markdown: String,
    #[serde(default = "default_source_name")]
    pub source: String,
    #[serde(default)]
    pub config: Config,
    #[serde(default)]
    pub toc_json: Option<String>,
    #[serde(default)]
    pub toc_locale: Locale,
    #[serde(default)]
    pub toc_overwrite: bool,
    #[serde(default)]
    pub toc_fallback_to_floor: bool,
    #[serde(default)]
    pub toc_sort_by_page: bool,
    #[serde(default)]
    pub audit_max_consecutive: Option<usize>,
}

/// Summary statistics for a chunk preview run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkStats {
    pub chunk_count: usize,
    pub total_tokens: usize,
    pub total_chars: usize,
    pub min_tokens: usize,
    pub max_tokens: usize,
    pub avg_tokens: f64,
    #[serde(default)]
    pub heading_counts: BTreeMap<String, usize>,
    #[serde(default)]
    pub max_heading_level: u8,
}

/// Response payload returned by `POST /api/chunk`.
#[derive(Debug, Clone, Serialize)]
pub struct ChunkPreviewResponse {
    pub chunks: Vec<Chunk>,
    pub stats: ChunkStats,
    pub page_update_report: Option<PageUpdateReport>,
    pub page_audit_report: Option<PageAuditReport>,
    pub toml_config: String,
    pub duration_ms: f64,
}

/// Request payload accepted by `POST /api/export`.
#[derive(Debug, Clone, Deserialize)]
pub struct ExportRequest {
    pub chunks: Vec<Chunk>,
    #[serde(default)]
    pub format: OutputFormat,
    #[serde(default)]
    pub pretty: bool,
}

/// Request payload accepted by `POST /api/pipeline/run`.
#[derive(Debug, Clone, Deserialize)]
pub struct PipelineRunRequest {
    pub chunks: Vec<Chunk>,
    pub embed: EmbedConfig,
    #[serde(default)]
    pub embed_api_key: Option<String>,
    #[serde(default)]
    pub sink: Option<SinkConfig>,
    #[serde(default)]
    pub qdrant_api_key: Option<String>,
}

/// Response payload returned by `POST /api/pipeline/run`.
#[derive(Debug, Clone, Serialize)]
pub struct PipelineRunResponse {
    pub embed_report: EmbedReport,
    pub upload_report: Option<UploadReport>,
    pub embedded_count: usize,
}

#[derive(Debug, Serialize)]
struct ErrorResponse {
    error: String,
}

struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn from_md2rag(err: Md2RagError) -> Self {
        let status = match &err {
            Md2RagError::Validation(_)
            | Md2RagError::Config(_)
            | Md2RagError::Parse(_)
            | Md2RagError::InputNotFound(_) => StatusCode::BAD_REQUEST,
            Md2RagError::Embedding(_) | Md2RagError::Sink(_) => StatusCode::BAD_GATEWAY,
            Md2RagError::Serialization(_) | Md2RagError::Io { .. } => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
        };
        Self {
            status,
            message: err.to_string(),
        }
    }

    fn from_json_rejection(rejection: JsonRejection) -> Self {
        Self {
            status: rejection.status(),
            message: rejection.body_text(),
        }
    }
}

impl From<Md2RagError> for ApiError {
    fn from(err: Md2RagError) -> Self {
        Self::from_md2rag(err)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(ErrorResponse {
                error: self.message,
            }),
        )
            .into_response()
    }
}

fn default_source_name() -> String {
    "document.md".to_string()
}

/// Constructs the Axum router serving the embedded web workbench and JSON API.
pub fn build_router(base_config: Config) -> Router {
    let state = AppState {
        base_config: Arc::new(base_config),
    };

    Router::new()
        .route("/", get(serve_index))
        .route("/styles.css", get(serve_styles))
        .route("/app.js", get(serve_app_js))
        .route("/api/defaults", get(handle_defaults))
        .route("/api/chunk", post(handle_chunk))
        .route("/api/export", post(handle_export))
        .route("/api/pipeline/run", post(handle_pipeline_run))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(state)
}

/// Starts the local web workbench HTTP server with graceful Ctrl+C shutdown.
pub async fn serve(host: &str, port: u16, base_config: Config, open_browser: bool) -> Result<()> {
    let listener = TcpListener::bind((host, port)).await.map_err(|err| {
        Md2RagError::io(format!("binding workbench server on {host}:{port}"), err)
    })?;

    let local_addr = listener
        .local_addr()
        .map_err(|err| Md2RagError::io("reading bound workbench address", err))?;
    let url = format!("http://{local_addr}");
    eprintln!("md2rag workbench listening on {url}");

    if open_browser {
        try_open_browser(&url);
    }

    let router = build_router(base_config);
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|err| Md2RagError::io("running workbench HTTP server", err))
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

fn try_open_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let launch = ProcessCommand::new("open").arg(url).spawn();

    #[cfg(target_os = "windows")]
    let launch = ProcessCommand::new("cmd")
        .args(["/C", "start", "", url])
        .spawn();

    #[cfg(all(unix, not(target_os = "macos")))]
    let launch = ProcessCommand::new("xdg-open").arg(url).spawn();

    if let Err(err) = launch {
        eprintln!("warning: could not launch browser for {url}: {err}");
    }
}

async fn serve_index() -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/html; charset=utf-8"),
        )],
        INDEX_HTML,
    )
}

async fn serve_styles() -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/css; charset=utf-8"),
        )],
        STYLES_CSS,
    )
}

async fn serve_app_js() -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/javascript; charset=utf-8"),
        )],
        APP_JS,
    )
}

async fn handle_defaults(
    State(state): State<AppState>,
) -> std::result::Result<Json<DefaultsResponse>, ApiError> {
    let config = (*state.base_config).clone();
    let toml = serialize_config_toml(&config)?;
    Ok(Json(DefaultsResponse {
        version: env!("CARGO_PKG_VERSION"),
        config,
        toml,
        samples: builtin_samples(),
    }))
}

async fn handle_chunk(
    payload: std::result::Result<Json<ChunkPreviewRequest>, JsonRejection>,
) -> std::result::Result<Json<ChunkPreviewResponse>, ApiError> {
    let Json(req) = payload.map_err(ApiError::from_json_rejection)?;
    req.config.validate()?;

    let source = if req.source.trim().is_empty() {
        default_source_name()
    } else {
        req.source
    };

    let started = Instant::now();
    let parsed = parse_document(&req.markdown)?;
    let (heading_counts, max_heading_level) = compute_heading_stats(&parsed.headings);
    let mut chunks = chunk_markdown(&req.markdown, &source, &req.config)?;

    let page_update_report =
        if let Some(raw_toc) = req.toc_json.as_deref().filter(|raw| !raw.trim().is_empty()) {
            let toc = parse_toc_str(raw_toc)?;
            let update_opts = PageUpdateOptions {
                locale: req.toc_locale,
                overwrite_existing: req.toc_overwrite,
                fallback_to_floor: req.toc_fallback_to_floor,
                sort_by_page: req.toc_sort_by_page,
            };
            Some(update_chunk_pages(&mut chunks, &toc, &update_opts))
        } else {
            None
        };

    let should_audit =
        page_update_report.is_some() || chunks.iter().any(|c| c.metadata.page_number.is_some());

    let page_audit_report = if should_audit {
        let audit_opts = PageAuditOptions {
            max_consecutive: req.audit_max_consecutive.unwrap_or(DEFAULT_MAX_CONSECUTIVE),
            locale: req.toc_locale,
        };
        Some(audit_chunk_pages(&chunks, &audit_opts)?)
    } else {
        None
    };

    let stats = compute_chunk_stats(&chunks, heading_counts, max_heading_level);
    let toml_config = serialize_config_toml(&req.config)?;
    let duration_ms = (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    Ok(Json(ChunkPreviewResponse {
        chunks,
        stats,
        page_update_report,
        page_audit_report,
        toml_config,
        duration_ms,
    }))
}

async fn handle_export(
    payload: std::result::Result<Json<ExportRequest>, JsonRejection>,
) -> std::result::Result<Response, ApiError> {
    let Json(req) = payload.map_err(ApiError::from_json_rejection)?;
    let body = format_chunks(&req.chunks, req.format, req.pretty)?;

    let (content_type, disposition) = match req.format {
        OutputFormat::Jsonl => (
            HeaderValue::from_static("application/x-ndjson; charset=utf-8"),
            HeaderValue::from_static("attachment; filename=\"chunks.jsonl\""),
        ),
        OutputFormat::Json => (
            HeaderValue::from_static("application/json; charset=utf-8"),
            HeaderValue::from_static("attachment; filename=\"chunks.json\""),
        ),
    };

    Ok((
        [
            (header::CONTENT_TYPE, content_type),
            (header::CONTENT_DISPOSITION, disposition),
        ],
        body,
    )
        .into_response())
}

async fn handle_pipeline_run(
    payload: std::result::Result<Json<PipelineRunRequest>, JsonRejection>,
) -> std::result::Result<Json<PipelineRunResponse>, ApiError> {
    let Json(req) = payload.map_err(ApiError::from_json_rejection)?;

    if req.chunks.is_empty() {
        return Err(Md2RagError::Validation(
            "chunks must not be empty for pipeline execution".to_string(),
        )
        .into());
    }

    // API keys exist strictly in memory for this single request and are never logged or persisted.
    let embed_key = resolve_env_secret(req.embed_api_key.as_deref(), &req.embed.api_key_env);
    let client = EmbeddingClient::new(req.embed, embed_key)?;
    let (embedded, embed_report) = client.embed_chunks(&req.chunks, &[]).await?;

    let upload_report = if let Some(sink_cfg) = req.sink {
        match sink_cfg.target {
            Some(SinkTarget::Qdrant) => {
                let qdrant_key =
                    resolve_env_secret(req.qdrant_api_key.as_deref(), &sink_cfg.qdrant.api_key_env);
                let sink =
                    QdrantSink::new(sink_cfg.qdrant, qdrant_key, sink_cfg.use_original_text)?;
                Some(sink.upsert(&embedded).await?)
            }
            Some(SinkTarget::Sqlite) => {
                let sink = SqliteSink::new(sink_cfg.sqlite, sink_cfg.use_original_text)?;
                Some(sink.upsert(&embedded).await?)
            }
            None => None,
        }
    } else {
        None
    };

    Ok(Json(PipelineRunResponse {
        embed_report,
        upload_report,
        embedded_count: embedded.len(),
    }))
}

fn serialize_config_toml(config: &Config) -> Result<String> {
    toml::to_string_pretty(config).map_err(|err| {
        Md2RagError::Serialization(format!("failed to serialize TOML config: {err}"))
    })
}

fn compute_heading_stats(headings: &[ParsedHeading]) -> (BTreeMap<String, usize>, u8) {
    let mut heading_counts = BTreeMap::new();
    let mut max_heading_level = 0u8;

    for heading in headings {
        let level = heading.level.clamp(1, 6);
        let key = VALID_HEADING_KEYS[usize::from(level - 1)].to_string();
        *heading_counts.entry(key).or_insert(0) += 1;
        max_heading_level = max_heading_level.max(level);
    }

    (heading_counts, max_heading_level)
}

fn compute_chunk_stats(
    chunks: &[Chunk],
    heading_counts: BTreeMap<String, usize>,
    max_heading_level: u8,
) -> ChunkStats {
    if chunks.is_empty() {
        return ChunkStats {
            chunk_count: 0,
            total_tokens: 0,
            total_chars: 0,
            min_tokens: 0,
            max_tokens: 0,
            avg_tokens: 0.0,
            heading_counts,
            max_heading_level,
        };
    }

    let mut total_tokens = 0usize;
    let mut total_chars = 0usize;
    let mut min_tokens = usize::MAX;
    let mut max_tokens = 0usize;

    for chunk in chunks {
        total_tokens += chunk.token_count;
        total_chars += chunk.char_count;
        min_tokens = min_tokens.min(chunk.token_count);
        max_tokens = max_tokens.max(chunk.token_count);
    }

    let avg_tokens = ((total_tokens as f64 / chunks.len() as f64) * 10.0).round() / 10.0;

    ChunkStats {
        chunk_count: chunks.len(),
        total_tokens,
        total_chars,
        min_tokens,
        max_tokens,
        avg_tokens,
        heading_counts,
        max_heading_level,
    }
}
