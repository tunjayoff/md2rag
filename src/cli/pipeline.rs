use std::io::{self, Write};
use std::path::{Path, PathBuf};

use clap::Args;

use crate::chunker::chunk_inputs;
use crate::config::{
    resolve_env_secret, Config, ConfigOverrides, DistanceMetric, ElementPolicy, Locale,
    OutputFormat, SinkTarget, SizeUnit, TokenizerKind,
};
use crate::embed::EmbeddingClient;
use crate::error::{Md2RagError, Result};
use crate::model::{EmbedReport, EmbeddedChunk, UploadReport};
use crate::sink::{
    read_chunks, read_embedded_chunks, write_chunks, write_embedded_chunks, QdrantSink, SqliteSink,
    VectorSink,
};

#[derive(Debug, Args)]
pub struct EmbedArgs {
    /// Input JSON/JSONL chunks file path, or '-' to read from stdin.
    #[arg(value_name = "INPUT")]
    pub input: PathBuf,

    /// Output file path (omit or pass '-' to write to stdout).
    #[arg(short, long, value_name = "PATH")]
    pub output: Option<PathBuf>,

    /// OpenAI-compatible API base URL.
    #[arg(long, value_name = "URL")]
    pub base_url: Option<String>,

    /// Embedding model identifier.
    #[arg(long, value_name = "MODEL")]
    pub model: Option<String>,

    /// Explicit API key (overrides the environment variable named by embed.api_key_env).
    #[arg(long, value_name = "KEY")]
    pub api_key: Option<String>,

    /// Maximum number of chunks sent per embedding request.
    #[arg(long, value_name = "N")]
    pub batch_size: Option<usize>,

    /// Optional target embedding vector dimensionality.
    #[arg(long, value_name = "N")]
    pub dimensions: Option<usize>,

    /// Maximum retry attempts on transient API failures.
    #[arg(long, value_name = "N")]
    pub max_retries: Option<usize>,

    /// HTTP request timeout in seconds.
    #[arg(long, value_name = "N")]
    pub timeout_secs: Option<u64>,

    /// Optional previously embedded JSON/JSONL file used as an incremental cache.
    #[arg(long, value_name = "PATH")]
    pub cache: Option<PathBuf>,

    /// Output serialization format.
    #[arg(long, value_enum)]
    pub format: Option<OutputFormat>,

    /// Pretty-print JSON output (applies to --format json).
    #[arg(long)]
    pub pretty: bool,
}

#[derive(Debug, Args)]
pub struct UploadArgs {
    /// Input JSON/JSONL embedded chunks file path, or '-' to read from stdin.
    #[arg(value_name = "INPUT")]
    pub input: PathBuf,

    /// Vector database sink target (overrides [sink].target in md2rag.toml).
    #[arg(long, value_enum)]
    pub to: Option<SinkTarget>,

    /// Qdrant HTTP endpoint URL.
    #[arg(long, value_name = "URL")]
    pub url: Option<String>,

    /// Explicit Qdrant API key (overrides the env var named by sink.qdrant.api_key_env).
    #[arg(long, value_name = "KEY")]
    pub api_key: Option<String>,

    /// Target Qdrant collection name.
    #[arg(long, value_name = "NAME")]
    pub collection: Option<String>,

    /// Similarity distance metric when creating a Qdrant collection.
    #[arg(long, value_enum)]
    pub distance: Option<DistanceMetric>,

    /// Maximum number of points per Qdrant upsert batch.
    #[arg(long, value_name = "N")]
    pub batch_size: Option<usize>,

    /// HTTP request timeout in seconds for Qdrant requests.
    #[arg(long, value_name = "N")]
    pub timeout_secs: Option<u64>,

    /// Disable automatic Qdrant collection creation when missing.
    #[arg(long)]
    pub no_create: bool,

    /// Store `original_text` (when present) instead of transformed `text` in sink payload.
    #[arg(long)]
    pub use_original: bool,

    /// Path to the SQLite database file (for `--to sqlite`).
    #[arg(long, value_name = "PATH")]
    pub sqlite_path: Option<String>,

    /// Emit machine-readable UploadReport JSON to stdout.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct RunArgs {
    /// Input Markdown files, directories, glob patterns, or '-' for stdin.
    #[arg(required = true, num_args = 1..)]
    pub inputs: Vec<String>,

    /// Output file path (omit or pass '-' to write to stdout when no sink is active).
    #[arg(short, long, value_name = "PATH")]
    pub output: Option<PathBuf>,

    /// Output serialization format.
    #[arg(long, value_enum)]
    pub format: Option<OutputFormat>,

    /// Pretty-print JSON output (applies to --format json).
    #[arg(long)]
    pub pretty: bool,

    /// Maximum heading level (1..=6) that starts a new section.
    #[arg(long)]
    pub depth: Option<u8>,

    /// Optional maximum chunk size in the configured size unit.
    #[arg(long)]
    pub max_size: Option<usize>,

    /// Overlap carried between consecutive sub-chunks.
    #[arg(long)]
    pub overlap: Option<usize>,

    /// Unit for --max-size and --overlap.
    #[arg(long, value_enum)]
    pub size_unit: Option<SizeUnit>,

    /// Tokenizer encoding for token counts and token-bounded splitting.
    #[arg(long, value_enum)]
    pub tokenizer: Option<TokenizerKind>,

    /// Explicit document title override.
    #[arg(long)]
    pub title: Option<String>,

    /// Map h1..h6 keys to chapter, section, subsection, topic, subtopic, item.
    #[arg(long)]
    pub rename_headers: bool,

    /// Include content appearing before the first heading as a preamble chunk.
    #[arg(long)]
    pub include_preamble: bool,

    /// Keep chunks even if their transformed text is empty.
    #[arg(long)]
    pub no_filter_empty: bool,

    /// Omit raw Markdown `original_text` from output chunks.
    #[arg(long)]
    pub no_keep_original: bool,

    /// Policy for fenced and indented code blocks.
    #[arg(long, value_enum)]
    pub code_blocks: Option<ElementPolicy>,

    /// Policy for Markdown tables.
    #[arg(long, value_enum)]
    pub tables: Option<ElementPolicy>,

    /// Policy for Markdown links.
    #[arg(long, value_enum)]
    pub links: Option<ElementPolicy>,

    /// Policy for Markdown images.
    #[arg(long, value_enum)]
    pub images: Option<ElementPolicy>,

    /// Policy for raw HTML blocks and inline HTML tags.
    #[arg(long, value_enum)]
    pub html: Option<ElementPolicy>,

    /// Context template wrapping chunk text (must contain '{text}').
    #[arg(long)]
    pub context_template: Option<String>,

    /// Separator used when joining heading_path in context templates.
    #[arg(long)]
    pub heading_separator: Option<String>,

    /// Enable optional text normalization pipeline.
    #[arg(long)]
    pub normalize: bool,

    /// Locale rules used when normalization is enabled.
    #[arg(long, value_enum)]
    pub locale: Option<Locale>,

    /// Strip accents/diacritics when normalization is enabled.
    #[arg(long)]
    pub strip_accents: bool,

    /// Run embedding stage even when no vector sink target is configured.
    #[arg(long)]
    pub embed: bool,

    /// OpenAI-compatible API base URL.
    #[arg(long, value_name = "URL")]
    pub base_url: Option<String>,

    /// Embedding model identifier.
    #[arg(long, value_name = "MODEL")]
    pub model: Option<String>,

    /// Explicit embedding API key (overrides embed.api_key_env).
    #[arg(long, visible_alias = "api-key", value_name = "KEY")]
    pub embed_api_key: Option<String>,

    /// Maximum number of chunks sent per embedding request.
    #[arg(long, value_name = "N")]
    pub embed_batch_size: Option<usize>,

    /// Optional target embedding vector dimensionality.
    #[arg(long, value_name = "N")]
    pub dimensions: Option<usize>,

    /// Maximum retry attempts on transient embedding API failures.
    #[arg(long, value_name = "N")]
    pub max_retries: Option<usize>,

    /// HTTP request timeout in seconds for embedding and Qdrant requests.
    #[arg(long, value_name = "N")]
    pub timeout_secs: Option<u64>,

    /// Optional previously embedded JSON/JSONL file used as an incremental cache.
    #[arg(long, value_name = "PATH")]
    pub cache: Option<PathBuf>,

    /// Vector sink target for uploading embedded chunks.
    #[arg(long, value_enum)]
    pub to: Option<SinkTarget>,

    /// Qdrant HTTP endpoint URL.
    #[arg(long, visible_alias = "url", value_name = "URL")]
    pub qdrant_url: Option<String>,

    /// Explicit Qdrant API key (overrides sink.qdrant.api_key_env).
    #[arg(long, value_name = "KEY")]
    pub qdrant_api_key: Option<String>,

    /// Target Qdrant collection name.
    #[arg(long, value_name = "NAME")]
    pub collection: Option<String>,

    /// Similarity distance metric when creating a Qdrant collection.
    #[arg(long, value_enum)]
    pub distance: Option<DistanceMetric>,

    /// Maximum number of points per Qdrant upsert batch.
    #[arg(long, value_name = "N")]
    pub upload_batch_size: Option<usize>,

    /// Disable automatic Qdrant collection creation when missing.
    #[arg(long)]
    pub no_create: bool,

    /// Store `original_text` (when present) instead of transformed `text` in sink payload.
    #[arg(long)]
    pub use_original: bool,

    /// Path to the SQLite database file (for `--to sqlite`).
    #[arg(long, value_name = "PATH")]
    pub sqlite_path: Option<String>,
}

/// Executes `md2rag embed`.
pub fn run_embed(config_path: Option<&Path>, args: EmbedArgs) -> Result<()> {
    let overrides = ConfigOverrides {
        format: args.format,
        pretty: args.pretty.then_some(true),
        embed_base_url: args.base_url,
        embed_model: args.model,
        embed_batch_size: args.batch_size,
        embed_max_retries: args.max_retries,
        embed_timeout_secs: args.timeout_secs,
        embed_dimensions: args.dimensions,
        ..ConfigOverrides::default()
    };

    let config = Config::load(config_path, &overrides)?;
    let chunks = read_chunks(Some(&args.input))?;
    let cache = load_optional_cache(args.cache.as_deref())?;
    let api_key = resolve_env_secret(args.api_key.as_deref(), &config.embed.api_key_env);
    let client = EmbeddingClient::new(config.embed.clone(), api_key)?;

    let runtime = build_runtime()?;
    let (embedded, report) = runtime.block_on(client.embed_chunks(&chunks, &cache))?;

    write_embedded_chunks(
        &embedded,
        args.output.as_deref(),
        config.output.format,
        config.output.pretty,
    )?;

    print_embed_summary(&report);
    Ok(())
}

/// Executes `md2rag upload`.
pub fn run_upload(config_path: Option<&Path>, args: UploadArgs) -> Result<()> {
    let overrides = ConfigOverrides {
        sink_target: args.to,
        sink_use_original_text: args.use_original.then_some(true),
        qdrant_url: args.url,
        qdrant_collection: args.collection,
        qdrant_distance: args.distance,
        qdrant_create_collection: args.no_create.then_some(false),
        qdrant_batch_size: args.batch_size,
        qdrant_timeout_secs: args.timeout_secs,
        sqlite_path: args.sqlite_path,
        ..ConfigOverrides::default()
    };

    let config = Config::load(config_path, &overrides)?;
    let target = config.sink.target.ok_or_else(|| {
        Md2RagError::Config(
            "no vector sink target specified (pass --to <qdrant|sqlite> or set [sink].target)"
                .to_string(),
        )
    })?;

    let records = read_embedded_chunks(Some(&args.input))?;
    let sink = build_vector_sink(target, &config, args.api_key.as_deref())?;

    let runtime = build_runtime()?;
    let report = runtime.block_on(sink.upsert(&records))?;

    if args.json {
        let stdout = io::stdout();
        let mut handle = stdout.lock();
        serde_json::to_writer_pretty(&mut handle, &report).map_err(|err| {
            Md2RagError::Serialization(format!("failed to serialize upload report: {err}"))
        })?;
        writeln!(handle).map_err(|err| Md2RagError::io("writing upload report JSON", err))?;
    } else {
        print_upload_summary(&report);
    }

    Ok(())
}

/// Executes `md2rag run` end-to-end pipeline.
pub fn run_pipeline(config_path: Option<&Path>, args: RunArgs) -> Result<()> {
    let overrides = ConfigOverrides {
        depth: args.depth,
        max_size: args.max_size,
        overlap: args.overlap,
        size_unit: args.size_unit,
        tokenizer: args.tokenizer,
        title: args.title,
        rename_headers: args.rename_headers.then_some(true),
        include_preamble: args.include_preamble.then_some(true),
        filter_empty: args.no_filter_empty.then_some(false),
        keep_original: args.no_keep_original.then_some(false),
        code_blocks: args.code_blocks,
        tables: args.tables,
        links: args.links,
        images: args.images,
        html: args.html,
        context_template: args.context_template,
        heading_separator: args.heading_separator,
        normalize: args.normalize.then_some(true),
        locale: args.locale,
        strip_accents: args.strip_accents.then_some(true),
        format: args.format,
        pretty: args.pretty.then_some(true),
        embed_base_url: args.base_url,
        embed_model: args.model,
        embed_batch_size: args.embed_batch_size,
        embed_max_retries: args.max_retries,
        embed_timeout_secs: args.timeout_secs,
        embed_dimensions: args.dimensions,
        sink_target: args.to,
        sink_use_original_text: args.use_original.then_some(true),
        qdrant_url: args.qdrant_url,
        qdrant_collection: args.collection,
        qdrant_distance: args.distance,
        qdrant_create_collection: args.no_create.then_some(false),
        qdrant_batch_size: args.upload_batch_size,
        qdrant_timeout_secs: args.timeout_secs,
        sqlite_path: args.sqlite_path,
        ..ConfigOverrides::default()
    };

    let config = Config::load(config_path, &overrides)?;
    let chunks = chunk_inputs(&args.inputs, &config)?;

    let target = config.sink.target;
    let should_embed = args.embed || target.is_some();

    if !should_embed {
        return write_chunks(
            &chunks,
            args.output.as_deref(),
            config.output.format,
            config.output.pretty,
        );
    }

    let cache = load_optional_cache(args.cache.as_deref())?;
    let embed_key = resolve_env_secret(args.embed_api_key.as_deref(), &config.embed.api_key_env);
    let client = EmbeddingClient::new(config.embed.clone(), embed_key)?;

    let runtime = build_runtime()?;
    let (embedded, embed_report) = runtime.block_on(client.embed_chunks(&chunks, &cache))?;
    print_embed_summary(&embed_report);

    if let Some(sink_target) = target {
        let sink = build_vector_sink(sink_target, &config, args.qdrant_api_key.as_deref())?;
        let upload_report = runtime.block_on(sink.upsert(&embedded))?;
        print_upload_summary(&upload_report);
    }

    if args.output.is_some() || target.is_none() {
        write_embedded_chunks(
            &embedded,
            args.output.as_deref(),
            config.output.format,
            config.output.pretty,
        )?;
    }

    Ok(())
}

fn build_vector_sink(
    target: SinkTarget,
    config: &Config,
    qdrant_api_key_override: Option<&str>,
) -> Result<Box<dyn VectorSink>> {
    match target {
        SinkTarget::Qdrant => {
            let api_key =
                resolve_env_secret(qdrant_api_key_override, &config.sink.qdrant.api_key_env);
            let sink = QdrantSink::new(
                config.sink.qdrant.clone(),
                api_key,
                config.sink.use_original_text,
            )?;
            Ok(Box::new(sink))
        }
        SinkTarget::Sqlite => {
            let sink = SqliteSink::new(config.sink.sqlite.clone(), config.sink.use_original_text)?;
            Ok(Box::new(sink))
        }
    }
}

fn load_optional_cache(cache_path: Option<&Path>) -> Result<Vec<EmbeddedChunk>> {
    match cache_path {
        Some(path) if path.exists() => read_embedded_chunks(Some(path)),
        _ => Ok(Vec::new()),
    }
}

fn build_runtime() -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| Md2RagError::io("initializing async runtime", err))
}

fn print_embed_summary(report: &EmbedReport) {
    eprintln!(
        "Embedded {} chunk(s) ({} new, {} cached, dim={}, model={})",
        report.total_chunks,
        report.embedded_chunks,
        report.cached_chunks,
        report.embedding_dim,
        report.model
    );
}

fn print_upload_summary(report: &UploadReport) {
    let created_suffix = if report.collection_created {
        ", created"
    } else {
        ""
    };
    eprintln!(
        "Uploaded {} chunk(s) to {} ({}{})",
        report.uploaded_chunks, report.target, report.destination, created_suffix
    );
}
