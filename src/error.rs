use thiserror::Error;

/// Unified error type for all `md2rag` library and CLI operations.
#[derive(Debug, Error)]
pub enum Md2RagError {
    /// Filesystem or stdio I/O failure.
    #[error("I/O error ({context}): {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },

    /// Configuration file or environment parsing failure.
    #[error("configuration error: {0}")]
    Config(String),

    /// Semantic validation failure (e.g. invalid depth or overlap >= max_size).
    #[error("validation error: {0}")]
    Validation(String),

    /// Document parsing failure (e.g. malformed YAML frontmatter or invalid UTF-8).
    #[error("parse error: {0}")]
    Parse(String),

    /// JSON/JSONL/TOML serialization or deserialization failure.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// Explicitly requested input file, directory, or glob matched nothing.
    #[error("input not found: {0}")]
    InputNotFound(String),

    /// Embedding provider request, response, or validation failure.
    #[error("embedding error: {0}")]
    Embedding(String),

    /// Vector sink storage or remote upsert failure.
    #[error("sink error: {0}")]
    Sink(String),
}

impl Md2RagError {
    /// Constructs a contextual [`Md2RagError::Io`] variant.
    pub fn io(context: impl Into<String>, source: std::io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }
}

/// Crate-wide result alias.
pub type Result<T> = std::result::Result<T, Md2RagError>;
