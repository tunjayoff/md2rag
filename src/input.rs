use std::collections::BTreeSet;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use globset::Glob;
use walkdir::{DirEntry, WalkDir};

use crate::error::{Md2RagError, Result};
use crate::model::STDIN_SOURCE;

const SKIPPED_DIRS: [&str; 3] = [".git", "target", "node_modules"];

/// A resolved Markdown input source ready for reading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputSource {
    /// Standard input (`"-"`).
    Stdin,
    /// A filesystem Markdown file with its display path.
    File { path: PathBuf, display: String },
}

impl InputSource {
    /// Returns the display source identifier recorded in `ChunkMetadata.source`.
    pub fn display_source(&self) -> &str {
        match self {
            Self::Stdin => STDIN_SOURCE,
            Self::File { display, .. } => display,
        }
    }

    /// Returns the filename stem when the input is a file, or `None` for stdin.
    pub fn file_stem(&self) -> Option<String> {
        match self {
            Self::Stdin => None,
            Self::File { path, .. } => path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned),
        }
    }
}

/// Resolves files, directories (recursive `.md`/`.markdown`), glob patterns, and `"-"` (stdin)
/// into a deterministic list of [`InputSource`] items.
///
/// Fails closed if any explicit path does not exist, a directory contains no Markdown files,
/// or a glob pattern matches nothing.
pub fn discover_inputs(specs: &[String]) -> Result<Vec<InputSource>> {
    if specs.is_empty() {
        return Err(Md2RagError::Validation(
            "at least one input file, directory, glob, or '-' for stdin is required".to_string(),
        ));
    }

    let mut include_stdin = false;
    let mut discovered_files: Vec<PathBuf> = Vec::new();

    for spec in specs {
        if spec == "-" {
            include_stdin = true;
            continue;
        }

        if has_glob_meta(spec) {
            let matched = expand_glob(spec)?;
            if matched.is_empty() {
                return Err(Md2RagError::InputNotFound(format!(
                    "glob pattern matched no files: '{spec}'"
                )));
            }
            discovered_files.extend(matched);
            continue;
        }

        let path = Path::new(spec);
        if !path.exists() {
            return Err(Md2RagError::InputNotFound(format!(
                "input path does not exist: '{spec}'"
            )));
        }

        if path.is_file() {
            discovered_files.push(path.to_path_buf());
        } else if path.is_dir() {
            let dir_files = scan_markdown_dir(path)?;
            if dir_files.is_empty() {
                return Err(Md2RagError::InputNotFound(format!(
                    "no Markdown files (.md/.markdown) found in directory: '{spec}'"
                )));
            }
            discovered_files.extend(dir_files);
        } else {
            return Err(Md2RagError::InputNotFound(format!(
                "input path is neither a regular file nor a directory: '{spec}'"
            )));
        }
    }

    // Deduplicate and deterministically sort discovered file paths.
    let mut unique: BTreeSet<PathBuf> = BTreeSet::new();
    for path in discovered_files {
        unique.insert(normalize_display_path(&path));
    }

    let mut sources = Vec::with_capacity(unique.len() + usize::from(include_stdin));
    if include_stdin {
        sources.push(InputSource::Stdin);
    }
    for path in unique {
        let display = path_to_display(&path);
        sources.push(InputSource::File { path, display });
    }

    Ok(sources)
}

/// Reads an [`InputSource`] as strict UTF-8, failing closed with [`Md2RagError::Parse`] on invalid UTF-8.
pub fn read_input(source: &InputSource) -> Result<String> {
    match source {
        InputSource::Stdin => {
            let mut bytes = Vec::new();
            std::io::stdin()
                .read_to_end(&mut bytes)
                .map_err(|err| Md2RagError::io("reading stdin", err))?;
            String::from_utf8(bytes)
                .map_err(|err| Md2RagError::Parse(format!("stdin contains invalid UTF-8: {err}")))
        }
        InputSource::File { path, display } => {
            let bytes = fs::read(path)
                .map_err(|err| Md2RagError::io(format!("reading file '{display}'"), err))?;
            String::from_utf8(bytes).map_err(|err| {
                Md2RagError::Parse(format!("file '{display}' contains invalid UTF-8: {err}"))
            })
        }
    }
}

fn has_glob_meta(spec: &str) -> bool {
    spec.contains('*') || spec.contains('?') || spec.contains('[') || spec.contains('{')
}

fn is_skipped_dir(entry: &DirEntry) -> bool {
    entry.file_type().is_dir()
        && entry
            .file_name()
            .to_str()
            .is_some_and(|name| SKIPPED_DIRS.contains(&name))
}

fn is_markdown_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("markdown"))
}

fn scan_markdown_dir(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let walker = WalkDir::new(dir)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| entry.depth() == 0 || !is_skipped_dir(entry));

    for entry in walker {
        let entry = entry.map_err(|err| {
            Md2RagError::io(
                format!("walking directory '{}'", dir.display()),
                err.into_io_error()
                    .unwrap_or_else(|| std::io::Error::other("walkdir error")),
            )
        })?;
        if entry.file_type().is_file() && is_markdown_file(entry.path()) {
            files.push(entry.into_path());
        }
    }

    files.sort();
    Ok(files)
}

fn expand_glob(pattern: &str) -> Result<Vec<PathBuf>> {
    let matcher = Glob::new(pattern)
        .map_err(|err| Md2RagError::Validation(format!("invalid glob pattern '{pattern}': {err}")))?
        .compile_matcher();

    let base_dir = glob_base_dir(pattern);
    if !base_dir.exists() {
        return Err(Md2RagError::InputNotFound(format!(
            "base directory '{}' does not exist for glob '{pattern}'",
            base_dir.display()
        )));
    }

    let mut matched = Vec::new();
    let walker = WalkDir::new(&base_dir)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| entry.depth() == 0 || !is_skipped_dir(entry));

    for entry in walker {
        let entry = entry.map_err(|err| {
            Md2RagError::io(
                format!("expanding glob '{pattern}'"),
                err.into_io_error()
                    .unwrap_or_else(|| std::io::Error::other("walkdir error")),
            )
        })?;
        if !entry.file_type().is_file() {
            continue;
        }
        let candidate = normalize_display_path(entry.path());
        if matcher.is_match(&candidate) || matcher.is_match(entry.path()) {
            matched.push(candidate);
        }
    }

    matched.sort();
    Ok(matched)
}

fn glob_base_dir(pattern: &str) -> PathBuf {
    let mut base = PathBuf::new();
    for component in Path::new(pattern).components() {
        let text = component.as_os_str().to_string_lossy();
        if has_glob_meta(&text) {
            break;
        }
        base.push(component);
    }
    if base.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        base
    }
}

fn normalize_display_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        if component == Component::CurDir && out.as_os_str().is_empty() {
            continue;
        }
        out.push(component);
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

fn path_to_display(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}
