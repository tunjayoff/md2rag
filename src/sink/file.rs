use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::config::OutputFormat;
use crate::error::{Md2RagError, Result};
use crate::model::{Chunk, EmbeddedChunk};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Serializes `chunks` into an in-memory JSON or JSONL string.
pub fn format_chunks(chunks: &[Chunk], format: OutputFormat, pretty: bool) -> Result<String> {
    let mut buf = Vec::new();
    write_records_to_writer(chunks, &mut buf, format, pretty, "memory", "chunks")?;
    String::from_utf8(buf).map_err(|err| {
        Md2RagError::Serialization(format!("serialized chunks contained invalid UTF-8: {err}"))
    })
}

/// Serializes `chunks` to stdout (when `output` is `None` or `"-"`) or atomically to a file.
pub fn write_chunks(
    chunks: &[Chunk],
    output: Option<&Path>,
    format: OutputFormat,
    pretty: bool,
) -> Result<()> {
    write_records(chunks, output, format, pretty, "chunks")
}

/// Reads previously serialized [`Chunk`] records from stdin (when `input` is `None` or `"-"`)
/// or from a file, auto-detecting JSON array vs JSONL format.
pub fn read_chunks(input: Option<&Path>) -> Result<Vec<Chunk>> {
    read_records(input, "chunks")
}

/// Serializes `records` to stdout (when `output` is `None` or `"-"`) or atomically to a file.
pub fn write_embedded_chunks(
    records: &[EmbeddedChunk],
    output: Option<&Path>,
    format: OutputFormat,
    pretty: bool,
) -> Result<()> {
    write_records(records, output, format, pretty, "embedded chunks")
}

/// Reads previously serialized [`EmbeddedChunk`] records from stdin (when `input` is `None` or `"-"`)
/// or from a file, auto-detecting JSON array vs JSONL format.
pub fn read_embedded_chunks(input: Option<&Path>) -> Result<Vec<EmbeddedChunk>> {
    read_records(input, "embedded chunks")
}

fn write_records<T: Serialize>(
    records: &[T],
    output: Option<&Path>,
    format: OutputFormat,
    pretty: bool,
    kind_label: &str,
) -> Result<()> {
    match output {
        None => write_records_to_stdout(records, format, pretty, kind_label),
        Some(path) if path == Path::new("-") => {
            write_records_to_stdout(records, format, pretty, kind_label)
        }
        Some(path) => write_records_to_file(records, path, format, pretty, kind_label),
    }
}

fn read_records<T: DeserializeOwned>(input: Option<&Path>, kind_label: &str) -> Result<Vec<T>> {
    let (raw, is_jsonl_ext, label) = match input {
        None => (read_stdin_utf8(kind_label)?, false, "<stdin>".to_string()),
        Some(path) if path == Path::new("-") => {
            (read_stdin_utf8(kind_label)?, false, "<stdin>".to_string())
        }
        Some(path) => {
            if !path.exists() {
                return Err(Md2RagError::InputNotFound(format!(
                    "{kind_label} file does not exist: '{}'",
                    path.display()
                )));
            }
            let bytes = fs::read(path).map_err(|err| {
                Md2RagError::io(
                    format!("reading {kind_label} file '{}'", path.display()),
                    err,
                )
            })?;
            let text = String::from_utf8(bytes).map_err(|err| {
                Md2RagError::Parse(format!(
                    "{kind_label} file '{}' contains invalid UTF-8: {err}",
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

    parse_records_str(&raw, is_jsonl_ext, &label)
}

fn write_records_to_stdout<T: Serialize>(
    records: &[T],
    format: OutputFormat,
    pretty: bool,
    kind_label: &str,
) -> Result<()> {
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    write_records_to_writer(records, &mut writer, format, pretty, "stdout", kind_label)?;
    writer
        .flush()
        .map_err(|err| Md2RagError::io("flushing stdout", err))
}

fn write_records_to_file<T: Serialize>(
    records: &[T],
    path: &Path,
    format: OutputFormat,
    pretty: bool,
    kind_label: &str,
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
        write_records_to_writer(
            records,
            &mut writer,
            format,
            pretty,
            &path.display().to_string(),
            kind_label,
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

fn write_records_to_writer<T: Serialize, W: Write>(
    records: &[T],
    writer: &mut W,
    format: OutputFormat,
    pretty: bool,
    target_label: &str,
    kind_label: &str,
) -> Result<()> {
    match format {
        OutputFormat::Jsonl => {
            for (idx, record) in records.iter().enumerate() {
                serde_json::to_writer(&mut *writer, record).map_err(|err| {
                    Md2RagError::Serialization(format!(
                        "failed to serialize {kind_label} record {} to JSONL: {err}",
                        idx + 1
                    ))
                })?;
                writer
                    .write_all(b"\n")
                    .map_err(|err| Md2RagError::io(format!("writing to {target_label}"), err))?;
            }
        }
        OutputFormat::Json => {
            let res = if pretty {
                serde_json::to_writer_pretty(&mut *writer, records)
            } else {
                serde_json::to_writer(&mut *writer, records)
            };
            res.map_err(|err| {
                Md2RagError::Serialization(format!(
                    "failed to serialize {kind_label} to JSON: {err}"
                ))
            })?;
            writer
                .write_all(b"\n")
                .map_err(|err| Md2RagError::io(format!("writing to {target_label}"), err))?;
        }
    }

    Ok(())
}

fn read_stdin_utf8(kind_label: &str) -> Result<String> {
    let mut bytes = Vec::new();
    io::stdin()
        .read_to_end(&mut bytes)
        .map_err(|err| Md2RagError::io(format!("reading {kind_label} from stdin"), err))?;
    String::from_utf8(bytes)
        .map_err(|err| Md2RagError::Parse(format!("stdin contains invalid UTF-8: {err}")))
}

fn parse_records_str<T: DeserializeOwned>(
    raw: &str,
    prefer_jsonl: bool,
    label: &str,
) -> Result<Vec<T>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    if trimmed.starts_with('[') && !prefer_jsonl {
        return serde_json::from_str::<Vec<T>>(trimmed).map_err(|err| {
            Md2RagError::Serialization(format!("failed to parse JSON array from '{label}': {err}"))
        });
    }

    let mut records = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let line_trimmed = line.trim();
        if line_trimmed.is_empty() {
            continue;
        }
        let record: T = serde_json::from_str(line_trimmed).map_err(|err| {
            Md2RagError::Serialization(format!(
                "failed to parse JSONL record at line {} of '{label}': {err}",
                idx + 1
            ))
        })?;
        records.push(record);
    }

    Ok(records)
}
