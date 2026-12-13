use std::io::{self, Write};
use std::path::PathBuf;

use clap::{Args, Subcommand};

use crate::config::{Locale, OutputFormat};
use crate::error::{Md2RagError, Result};
use crate::pages::{
    audit_chunk_pages, load_toc, update_chunk_pages, PageAuditOptions, PageAuditReport,
    PageUpdateOptions, DEFAULT_MAX_CONSECUTIVE,
};
use crate::sink::{read_chunks, write_chunks};

/// Arguments for the `md2rag pages` subcommand group.
#[derive(Debug, Args)]
pub struct PagesArgs {
    #[command(subcommand)]
    pub command: PagesCommand,
}

#[derive(Debug, Subcommand)]
pub enum PagesCommand {
    /// Enrich chunk page numbers by matching heading paths against a TOC JSON file.
    Update(PagesUpdateArgs),
    /// Audit chunk page numbers for missing pages, regressions, stalls, and duplicates.
    Audit(PagesAuditArgs),
}

#[derive(Debug, Args)]
pub struct PagesUpdateArgs {
    /// Input JSON/JSONL chunks file, or '-' for stdin.
    #[arg(value_name = "INPUT")]
    pub input: PathBuf,

    /// Path to the Table of Contents JSON file.
    #[arg(long, value_name = "TOC_JSON")]
    pub toc: PathBuf,

    /// Output file path (omit or pass '-' to write to stdout).
    #[arg(short, long, value_name = "OUTPUT")]
    pub output: Option<PathBuf>,

    /// Output serialization format.
    #[arg(long, value_enum, default_value_t = OutputFormat::Jsonl)]
    pub format: OutputFormat,

    /// Pretty-print JSON output (applies to --format json).
    #[arg(long)]
    pub pretty: bool,

    /// Locale rules used for heading normalization and matching.
    #[arg(long, value_enum, default_value_t = Locale::Default)]
    pub locale: Locale,

    /// Overwrite existing non-empty page_number values on chunks.
    #[arg(long)]
    pub overwrite: bool,

    /// Fall back to the current search floor page when no TOC heading matches.
    #[arg(long)]
    pub fallback_to_floor: bool,

    /// Stably sort chunks per document by page_number (missing pages last).
    #[arg(long)]
    pub sort_by_page: bool,
}

#[derive(Debug, Args)]
pub struct PagesAuditArgs {
    /// Input JSON/JSONL chunks file, or '-' for stdin.
    #[arg(value_name = "INPUT")]
    pub input: PathBuf,

    /// Maximum allowed consecutive chunks sharing the same page number.
    #[arg(long, default_value_t = DEFAULT_MAX_CONSECUTIVE)]
    pub max_consecutive: usize,

    /// Locale rules used for heading normalization during auditing.
    #[arg(long, value_enum, default_value_t = Locale::Default)]
    pub locale: Locale,

    /// Emit machine-readable JSON audit report to stdout.
    #[arg(long)]
    pub json: bool,

    /// Exit with a non-zero status if any page anomaly is found.
    #[arg(long)]
    pub strict: bool,
}

/// Executes `md2rag pages <update|audit>`.
pub fn run_pages(args: PagesArgs) -> Result<()> {
    match args.command {
        PagesCommand::Update(update_args) => run_pages_update(update_args),
        PagesCommand::Audit(audit_args) => run_pages_audit(audit_args),
    }
}

fn run_pages_update(args: PagesUpdateArgs) -> Result<()> {
    let toc = load_toc(&args.toc)?;
    let mut chunks = read_chunks(Some(args.input.as_path()))?;

    let options = PageUpdateOptions {
        locale: args.locale,
        overwrite_existing: args.overwrite,
        fallback_to_floor: args.fallback_to_floor,
        sort_by_page: args.sort_by_page,
    };

    let report = update_chunk_pages(&mut chunks, &toc, &options);

    write_chunks(&chunks, args.output.as_deref(), args.format, args.pretty)?;

    eprintln!(
        "pages update: {} chunk(s) across {} source(s) — matched: {}, preserved: {}, fallback: {}, unmatched: {}",
        report.total_chunks,
        report.sources_processed,
        report.matched_chunks,
        report.preserved_chunks,
        report.fallback_chunks,
        report.unmatched_chunks
    );

    Ok(())
}

fn run_pages_audit(args: PagesAuditArgs) -> Result<()> {
    let chunks = read_chunks(Some(args.input.as_path()))?;
    let options = PageAuditOptions {
        max_consecutive: args.max_consecutive,
        locale: args.locale,
    };
    let report = audit_chunk_pages(&chunks, &options)?;

    let stdout = io::stdout();
    let mut handle = stdout.lock();

    if args.json {
        serde_json::to_writer_pretty(&mut handle, &report).map_err(|err| {
            Md2RagError::Serialization(format!("failed to serialize page audit report: {err}"))
        })?;
        writeln!(handle).map_err(|err| Md2RagError::io("writing page audit JSON", err))?;
    } else {
        write_audit_report(&mut handle, &report)
            .map_err(|err| Md2RagError::io("writing page audit report", err))?;
    }

    handle
        .flush()
        .map_err(|err| Md2RagError::io("flushing page audit stdout", err))?;

    if args.strict && !report.issues.is_empty() {
        return Err(Md2RagError::Validation(format!(
            "page audit failed with {} issue(s)",
            report.issue_count
        )));
    }

    Ok(())
}

fn write_audit_report<W: Write>(writer: &mut W, report: &PageAuditReport) -> io::Result<()> {
    writeln!(
        writer,
        "Page Audit: {} chunk(s), {} source(s), {} issue(s)",
        report.total_chunks, report.sources_audited, report.issue_count
    )?;

    if report.issues.is_empty() {
        writeln!(writer, "No page numbering anomalies detected.")?;
        return Ok(());
    }

    for issue in &report.issues {
        let page_display = issue
            .page_number
            .map(|p| p.to_string())
            .unwrap_or_else(|| "none".to_string());
        let heading_display = if issue.heading_path.is_empty() {
            "<preamble>".to_string()
        } else {
            issue.heading_path.join(" > ")
        };
        writeln!(
            writer,
            "- [{}] {}#{} (page={}, heading='{}'): {}",
            issue.kind,
            issue.source,
            issue.chunk_index,
            page_display,
            heading_display,
            issue.message
        )?;
    }

    Ok(())
}
