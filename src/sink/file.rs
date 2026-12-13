use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::config::OutputFormat;
use crate::error::{Md2RagError, Result};
use crate::model::Chunk;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Serializes `chunks` to stdout (when `output` is `None` or `"-"`) or atomically to a file.
pub fn write_chunks(
    chunks: &[Chunk],
    output: Option<&Path>,
    format: OutputFormat,
    pretty: bool,
) -> Result<()> {
    match output {
        None => write_chunks_to_stdout(chunks, format, pretty),
        Some(path) if path == Path::new("-") => write_chunks_to_stdout(chunks, format, pretty),
        Some(path) => write_chunks_to_file(chunks, path, format, pretty),
    }
}

/// Reads previously serialized [`Chunk`] records from stdin (when `input` is `None` or `"-"`)
/// or from a file, auto-detecting JSON array vs JSONL format.
pub fn read_chunks(input: Option<&Path>) -> Result<Vec<Chunk>> {
    let (raw, is_jsonl_ext, label) = match input {
        None => (read_stdin_utf8()?, false, "<stdin>".to_string()),
        Some(path) if path == Path::new("-") => (read_stdin_utf8()?, false, "<stdin>".to_string()),
        Some(path) => {
            if !path.exists() {
                return Err(Md2RagError::InputNotFound(format!(
                    "chunks file does not exist: '{}'",
                    path.display()
                )));
            }
            let bytes = fs::read(path).map_err(|err| {
                Md2RagError::io(format!("reading chunks file '{}'", path.display()), err)
            })?;
            let text = String::from_utf8(bytes).map_err(|err| {
                Md2RagError::Parse(format!(
                    "chunks file '{}' contains invalid UTF-8: {err}",
                    path.display()
                ))
            })?;
            let is_jsonl = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("jsonl") || ext.eq_ignore_ascii_case("ndjson")
                });
            (text, is_jsonl, path.display().to_string())
        }
    };

    parse_chunks_str(&raw, is_jsonl_ext, &label)
}

fn write_chunks_to_stdout(chunks: &[Chunk], format: OutputFormat, pretty: bool) -> Result<()> {
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    write_chunks_to_writer(chunks, &mut writer, format, pretty, "stdout")?;
    writer
        .flush()
        .map_err(|err| Md2RagError::io("flushing stdout", err))
}

fn write_chunks_to_file(
    chunks: &[Chunk],
    path: &Path,
    format: OutputFormat,
    pretty: bool,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|err| {
                Md2RagError::io(
                    format!("creating parent directories for '{}'", path.display()),
                    err,
                )
            })?;
        }
    }

    let temp_path = sibling_temp_path(path);
    let write_res = (|| -> Result<()> {
        let file = File::create(&temp_path).map_err(|err| {
            Md2RagError::io(format!("creating temp file '{}'", temp_path.display()), err)
        })?;
        let mut writer = BufWriter::new(file);
        write_chunks_to_writer(
            chunks,
            &mut writer,
            format,
            pretty,
            &path.display().to_string(),
        )?;
        writer.flush().map_err(|err| {
            Md2RagError::io(format!("flushing temp file '{}'", temp_path.display()), err)
        })?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&temp_path);
        return Err(err);
    }

    fs::rename(&temp_path, path).map_err(|err| {
        let _ = fs::remove_file(&temp_path);
        Md2RagError::io(
            format!("moving '{}' to '{}'", temp_path.display(), path.display()),
            err,
        )
    })
}

fn sibling_temp_path(target: &Path) -> std::path::PathBuf {
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("md2rag_out");
    let temp_name = format!(".{file_name}.{pid}.{seq}.tmp");
    match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(temp_name),
        _ => std::path::PathBuf::from(temp_name),
    }
}

fn write_chunks_to_writer<W: Write>(
    chunks: &[Chunk],
    writer: &mut W,
    format: OutputFormat,
    pretty: bool,
    target_label: &str,
) -> Result<()> {
    match format {
        OutputFormat::Jsonl => {
            for chunk in chunks {
                serde_json::to_writer(&mut *writer, chunk).map_err(|err| {
                    Md2RagError::Serialization(format!(
                        "failed to serialize chunk '{}' to JSONL: {err}",
                        chunk.id
                    ))
                })?;
                writer
                    .write_all(b"\n")
                    .map_err(|err| Md2RagError::io(format!("writing to {target_label}"), err))?;
            }
        }
        OutputFormat::Json => {
            let res = if pretty {
                serde_json::to_writer_pretty(&mut *writer, chunks)
            } else {
                serde_json::to_writer(&mut *writer, chunks)
            };
            res.map_err(|err| {
                Md2RagError::Serialization(format!("failed to serialize chunks to JSON: {err}"))
            })?;
            writer
                .write_all(b"\n")
                .map_err(|err| Md2RagError::io(format!("writing to {target_label}"), err))?;
        }
    }

    Ok(())
}

fn read_stdin_utf8() -> Result<String> {
    let mut bytes = Vec::new();
    io::stdin()
        .read_to_end(&mut bytes)
        .map_err(|err| Md2RagError::io("reading chunks from stdin", err))?;
    String::from_utf8(bytes)
        .map_err(|err| Md2RagError::Parse(format!("stdin contains invalid UTF-8: {err}")))
}

fn parse_chunks_str(raw: &str, prefer_jsonl: bool, label: &str) -> Result<Vec<Chunk>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    if trimmed.starts_with('[') && !prefer_jsonl {
        return serde_json::from_str::<Vec<Chunk>>(trimmed).map_err(|err| {
            Md2RagError::Serialization(format!("failed to parse JSON array from '{label}': {err}"))
        });
    }

    let mut chunks = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let line_trimmed = line.trim();
        if line_trimmed.is_empty() {
            continue;
        }
        let chunk: Chunk = serde_json::from_str(line_trimmed).map_err(|err| {
            Md2RagError::Serialization(format!(
                "failed to parse JSONL record at line {} of '{label}': {err}",
                idx + 1
            ))
        })?;
        chunks.push(chunk);
    }

    Ok(chunks)
}
