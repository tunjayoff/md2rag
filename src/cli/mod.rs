mod pages;

use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

use crate::chunker::{chunk_inputs, inspect_inputs};
use crate::config::{
    Config, ConfigOverrides, ElementPolicy, Locale, OutputFormat, SizeUnit, TokenizerKind,
    DEFAULT_CONFIG_FILE,
};
use crate::error::{Md2RagError, Result};
use crate::model::InspectReport;
use crate::sink::write_chunks;

pub mod pipeline;

use pipeline::{EmbedArgs, RunArgs, UploadArgs};

/// General-purpose Markdown to embedding-ready RAG chunker.
#[derive(Debug, Parser)]
#[command(name = "md2rag", version, about, propagate_version = true)]
pub struct Cli {
    /// Path to a TOML configuration file (defaults to ./md2rag.toml if present).
    #[arg(long, global = true, env = "MD2RAG_CONFIG", value_name = "PATH")]
    pub config: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Generate a commented starter md2rag.toml configuration file.
    Init(InitArgs),
    /// Inspect Markdown inputs and preview chunk & token statistics.
    Inspect(InspectArgs),
    /// Convert Markdown inputs into embedding-ready RAG chunks.
    Chunk(ChunkArgs),
    /// Enrich and audit chunk page numbers.
    Pages(pages::PagesArgs),
    /// Embed serialized chunks via an OpenAI-compatible embeddings API.
    Embed(EmbedArgs),
    /// Upload embedded chunks into a vector database sink (Qdrant or SQLite).
    Upload(UploadArgs),
    /// Run the end-to-end Markdown -> chunk -> embed -> sink pipeline.
    Run(Box<RunArgs>),
    /// Launch the local interactive web workbench.
    Serve(ServeArgs),
}

#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Host address to bind the workbench HTTP server to.
    #[arg(long, default_value = crate::web::DEFAULT_HOST, env = "MD2RAG_HOST")]
    pub host: String,

    /// TCP port for the workbench HTTP server.
    #[arg(long, default_value_t = crate::web::DEFAULT_PORT, env = "MD2RAG_PORT")]
    pub port: u16,

    /// Attempt to open the workbench URL in the default browser on startup.
    #[arg(long)]
    pub open: bool,
}

#[derive(Debug, Args)]
pub struct InitArgs {
    /// Target path for the generated configuration file.
    #[arg(short, long, default_value = DEFAULT_CONFIG_FILE, value_name = "PATH")]
    pub output: PathBuf,

    /// Overwrite the target file if it already exists.
    #[arg(long)]
    pub force: bool,
}

#[derive(Debug, Args)]
pub struct InspectArgs {
    /// Input files, directories, glob patterns, or '-' for stdin.
    #[arg(required = true, num_args = 1..)]
    pub inputs: Vec<String>,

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

    /// Tokenizer encoding for token counts.
    #[arg(long, value_enum)]
    pub tokenizer: Option<TokenizerKind>,

    /// Emit machine-readable JSON output to stdout.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct ChunkArgs {
    /// Input files, directories, glob patterns, or '-' for stdin.
    #[arg(required = true, num_args = 1..)]
    pub inputs: Vec<String>,

    /// Output file path (omit or pass '-' to write to stdout).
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
}

/// Parses CLI arguments and executes the selected subcommand.
pub fn run() -> Result<()> {
    let cli = Cli::parse();
    execute(cli)
}

/// Executes an already-parsed [`Cli`] invocation.
pub fn execute(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Init(args) => run_init(args),
        Command::Inspect(args) => run_inspect(cli.config.as_deref(), args),
        Command::Chunk(args) => run_chunk(cli.config.as_deref(), args),
        Command::Pages(args) => pages::run_pages(args),
        Command::Embed(args) => pipeline::run_embed(cli.config.as_deref(), args),
        Command::Upload(args) => pipeline::run_upload(cli.config.as_deref(), args),
        Command::Run(args) => pipeline::run_pipeline(cli.config.as_deref(), *args),
        Command::Serve(args) => run_serve(cli.config.as_deref(), args),
    }
}

fn run_serve(config_path: Option<&std::path::Path>, args: ServeArgs) -> Result<()> {
    let config = Config::load(config_path, &ConfigOverrides::default())?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| Md2RagError::io("initializing async runtime", err))?;
    runtime.block_on(crate::web::serve(&args.host, args.port, config, args.open))
}

fn run_init(args: InitArgs) -> Result<()> {
    if args.output.exists() && !args.force {
        return Err(Md2RagError::Config(format!(
            "config file '{}' already exists (pass --force to overwrite)",
            args.output.display()
        )));
    }

    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|err| {
                Md2RagError::io(format!("creating directory '{}'", parent.display()), err)
            })?;
        }
    }

    fs::write(&args.output, Config::example_toml()).map_err(|err| {
        Md2RagError::io(format!("writing config '{}'", args.output.display()), err)
    })?;

    eprintln!("Initialized configuration at {}", args.output.display());
    Ok(())
}

fn run_inspect(config_path: Option<&std::path::Path>, args: InspectArgs) -> Result<()> {
    let overrides = ConfigOverrides {
        depth: args.depth,
        max_size: args.max_size,
        overlap: args.overlap,
        size_unit: args.size_unit,
        tokenizer: args.tokenizer,
        ..ConfigOverrides::default()
    };

    let config = Config::load(config_path, &overrides)?;
    let report = inspect_inputs(&args.inputs, &config)?;

    let stdout = io::stdout();
    let mut handle = stdout.lock();

    if args.json {
        serde_json::to_writer_pretty(&mut handle, &report).map_err(|err| {
            Md2RagError::Serialization(format!("failed to serialize inspect report: {err}"))
        })?;
        writeln!(handle).map_err(|err| Md2RagError::io("writing inspect JSON", err))?;
    } else {
        write_inspect_table(&mut handle, &report)
            .map_err(|err| Md2RagError::io("writing inspect table", err))?;
    }

    Ok(())
}

fn run_chunk(config_path: Option<&std::path::Path>, args: ChunkArgs) -> Result<()> {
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
        ..ConfigOverrides::default()
    };

    let config = Config::load(config_path, &overrides)?;
    let chunks = chunk_inputs(&args.inputs, &config)?;
    write_chunks(
        &chunks,
        args.output.as_deref(),
        config.output.format,
        config.output.pretty,
    )
}

fn write_inspect_table<W: Write>(writer: &mut W, report: &InspectReport) -> io::Result<()> {
    let source_width = report
        .files
        .iter()
        .map(|f| f.source.chars().count())
        .max()
        .unwrap_or(6)
        .max(6);

    writeln!(
        writer,
        "{:<width$}  {:>8}  {:>5}  {:>6}  {:>8}  {:>16}",
        "SOURCE",
        "HEADINGS",
        "PAGES",
        "CHUNKS",
        "TOKENS",
        "MIN / AVG / MAX",
        width = source_width
    )?;
    writeln!(writer, "{}", "-".repeat(source_width + 53))?;

    for file in &report.files {
        let stats = format!(
            "{} / {:.1} / {}",
            file.min_chunk_tokens, file.avg_chunk_tokens, file.max_chunk_tokens
        );
        writeln!(
            writer,
            "{:<width$}  {:>8}  {:>5}  {:>6}  {:>8}  {:>16}",
            file.source,
            file.total_headings,
            file.page_markers,
            file.estimated_chunks,
            file.total_tokens,
            stats,
            width = source_width
        )?;
    }

    writeln!(writer, "{}", "-".repeat(source_width + 53))?;
    let max_size_str = report
        .max_size
        .map(|v| v.to_string())
        .unwrap_or_else(|| "none".to_string());
    writeln!(
        writer,
        "Total: {} file(s), {} chunk(s), {} token(s) (min {} / avg {:.1} / max {})",
        report.total_files,
        report.total_chunks,
        report.total_tokens,
        report.min_chunk_tokens,
        report.avg_chunk_tokens,
        report.max_chunk_tokens
    )?;
    writeln!(
        writer,
        "Settings: depth={}, max_size={}, overlap={}, tokenizer={}",
        report.depth, max_size_str, report.overlap, report.tokenizer
    )
}
