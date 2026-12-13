use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;
use std::str::FromStr;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::error::{Md2RagError, Result};

/// Default configuration filename auto-discovered in the current working directory.
pub const DEFAULT_CONFIG_FILE: &str = "md2rag.toml";

/// Default maximum heading depth included in section splitting.
pub const DEFAULT_DEPTH: u8 = 6;

/// Default heading path separator for template expansion.
pub const DEFAULT_HEADING_SEPARATOR: &str = " > ";

/// Valid heading level keys accepted by `metadata.header_map`.
pub const VALID_HEADING_KEYS: [&str; 6] = ["h1", "h2", "h3", "h4", "h5", "h6"];

/// Semantic heading names used when `metadata.rename_headers` is enabled.
pub const RENAMED_HEADING_KEYS: [&str; 6] = [
    "chapter",
    "section",
    "subsection",
    "topic",
    "subtopic",
    "item",
];

/// Unit used when enforcing `chunk.max_size` and `chunk.overlap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum SizeUnit {
    #[default]
    Tokens,
    Chars,
}

impl fmt::Display for SizeUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tokens => f.write_str("tokens"),
            Self::Chars => f.write_str("chars"),
        }
    }
}

impl FromStr for SizeUnit {
    type Err = Md2RagError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tokens" => Ok(Self::Tokens),
            "chars" => Ok(Self::Chars),
            other => Err(Md2RagError::Config(format!(
                "invalid size_unit '{other}' (expected 'tokens' or 'chars')"
            ))),
        }
    }
}

/// Supported tiktoken BPE encodings for token counting and token-bounded splitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerKind {
    #[default]
    #[value(name = "cl100k_base")]
    Cl100kBase,
    #[value(name = "o200k_base")]
    O200kBase,
}

impl fmt::Display for TokenizerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cl100kBase => f.write_str("cl100k_base"),
            Self::O200kBase => f.write_str("o200k_base"),
        }
    }
}

impl FromStr for TokenizerKind {
    type Err = Md2RagError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cl100k_base" => Ok(Self::Cl100kBase),
            "o200k_base" => Ok(Self::O200kBase),
            other => Err(Md2RagError::Config(format!(
                "invalid tokenizer '{other}' (expected 'cl100k_base' or 'o200k_base')"
            ))),
        }
    }
}

/// Policy controlling how specific Markdown elements are transformed into chunk text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum ElementPolicy {
    /// Preserve the original Markdown representation.
    Keep,
    /// Extract clean readable inner text without Markdown syntax noise.
    Flatten,
    /// Remove the element completely.
    Strip,
}

impl fmt::Display for ElementPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Keep => f.write_str("keep"),
            Self::Flatten => f.write_str("flatten"),
            Self::Strip => f.write_str("strip"),
        }
    }
}

impl FromStr for ElementPolicy {
    type Err = Md2RagError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "keep" => Ok(Self::Keep),
            "flatten" => Ok(Self::Flatten),
            "strip" => Ok(Self::Strip),
            other => Err(Md2RagError::Config(format!(
                "invalid element policy '{other}' (expected 'keep', 'flatten', or 'strip')"
            ))),
        }
    }
}

/// Locale rules for optional text normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Locale {
    #[default]
    Default,
    Tr,
}

impl fmt::Display for Locale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Default => f.write_str("default"),
            Self::Tr => f.write_str("tr"),
        }
    }
}

impl FromStr for Locale {
    type Err = Md2RagError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" => Ok(Self::Default),
            "tr" => Ok(Self::Tr),
            other => Err(Md2RagError::Config(format!(
                "invalid locale '{other}' (expected 'default' or 'tr')"
            ))),
        }
    }
}

/// Output serialization format for chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    #[default]
    Jsonl,
    Json,
}

impl fmt::Display for OutputFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Jsonl => f.write_str("jsonl"),
            Self::Json => f.write_str("json"),
        }
    }
}

impl FromStr for OutputFormat {
    type Err = Md2RagError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "jsonl" => Ok(Self::Jsonl),
            "json" => Ok(Self::Json),
            other => Err(Md2RagError::Config(format!(
                "invalid output format '{other}' (expected 'jsonl' or 'json')"
            ))),
        }
    }
}

/// Root configuration for `md2rag`, backed by `md2rag.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub chunk: ChunkConfig,
    pub metadata: MetadataConfig,
    pub transform: TransformConfig,
    pub output: OutputConfig,
}

/// Heading hierarchy and size-bounded chunking settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChunkConfig {
    /// Maximum heading level (1..=6) that starts a new section.
    pub depth: u8,
    /// Size measurement unit for `max_size` and `overlap`.
    pub size_unit: SizeUnit,
    /// Optional upper bound per chunk; `None` splits strictly by heading hierarchy.
    pub max_size: Option<usize>,
    /// Overlap carried between consecutive sub-chunks of the same section.
    pub overlap: usize,
    /// Tokenizer used for token counting and token-based splitting.
    pub tokenizer: TokenizerKind,
    /// Whether content appearing before the first heading is emitted as a chunk.
    pub include_preamble: bool,
    /// Whether chunks with empty/whitespace-only final text are dropped.
    pub filter_empty: bool,
    /// Whether a section's heading line is included in the chunk text.
    pub include_heading_in_text: bool,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            depth: DEFAULT_DEPTH,
            size_unit: SizeUnit::Tokens,
            max_size: None,
            overlap: 0,
            tokenizer: TokenizerKind::Cl100kBase,
            include_preamble: false,
            filter_empty: true,
            include_heading_in_text: true,
        }
    }
}

/// Document title, heading naming, and frontmatter metadata settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MetadataConfig {
    /// Explicit document title override (highest precedence).
    pub title: Option<String>,
    /// Map `h1..h6` to `chapter, section, subsection, topic, subtopic, item`.
    pub rename_headers: bool,
    /// Custom per-level key overrides (e.g. `h1 = "part"`); overrides `rename_headers`.
    pub header_map: BTreeMap<String, String>,
    /// Include parsed YAML frontmatter fields in `ChunkMetadata.frontmatter`.
    pub include_frontmatter: bool,
}

impl Default for MetadataConfig {
    fn default() -> Self {
        Self {
            title: None,
            rename_headers: false,
            header_map: BTreeMap::new(),
            include_frontmatter: true,
        }
    }
}

impl MetadataConfig {
    /// Resolves the metadata map key for a 1-based Markdown heading level (`1..=6`).
    pub fn heading_key(&self, level: u8) -> String {
        let index = usize::from(level.saturating_sub(1)).min(5);
        let raw_key = VALID_HEADING_KEYS[index];
        if let Some(mapped) = self.header_map.get(raw_key) {
            return mapped.clone();
        }
        if self.rename_headers {
            return RENAMED_HEADING_KEYS[index].to_string();
        }
        raw_key.to_string()
    }
}

/// Markdown element handling, templating, and optional normalization settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TransformConfig {
    /// Preserve raw Markdown in `Chunk.original_text`.
    pub keep_original: bool,
    /// Policy for fenced and indented code blocks.
    pub code_blocks: ElementPolicy,
    /// Policy for Markdown tables.
    pub tables: ElementPolicy,
    /// Policy for Markdown links.
    pub links: ElementPolicy,
    /// Policy for Markdown images.
    pub images: ElementPolicy,
    /// Optional template wrapping chunk text (`{title}`, `{heading_path}`, `{source}`, `{page}`, `{text}`).
    pub context_template: Option<String>,
    /// Separator used when joining `heading_path` in templates.
    pub heading_separator: String,
    /// Optional text normalization pipeline.
    pub normalize: NormalizeConfig,
}

impl Default for TransformConfig {
    fn default() -> Self {
        Self {
            keep_original: true,
            code_blocks: ElementPolicy::Keep,
            tables: ElementPolicy::Keep,
            links: ElementPolicy::Flatten,
            images: ElementPolicy::Strip,
            context_template: None,
            heading_separator: DEFAULT_HEADING_SEPARATOR.to_string(),
            normalize: NormalizeConfig::default(),
        }
    }
}

/// Optional text normalization rules applied only when `enabled == true`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NormalizeConfig {
    /// Opt-in gate; clean original casing is preserved when `false`.
    pub enabled: bool,
    /// Convert text to lowercase (respecting `locale`).
    pub lowercase: bool,
    /// Locale rules for case folding and accent stripping.
    pub locale: Locale,
    /// Strip diacritics/accents according to `locale`.
    pub strip_accents: bool,
    /// Strip inline Markdown syntax markers while preserving text.
    pub strip_markdown: bool,
    /// Strip leading bullet/ordered list prefixes per line.
    pub strip_list_prefixes: bool,
    /// Collapse redundant horizontal whitespace and excessive blank lines.
    pub clean_whitespace: bool,
}

impl Default for NormalizeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            lowercase: true,
            locale: Locale::Default,
            strip_accents: false,
            strip_markdown: true,
            strip_list_prefixes: false,
            clean_whitespace: true,
        }
    }
}

/// Output formatting configuration.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OutputConfig {
    pub format: OutputFormat,
    pub pretty: bool,
}

/// Sparse overrides typically supplied by CLI flags.
#[derive(Debug, Clone, Default)]
pub struct ConfigOverrides {
    pub depth: Option<u8>,
    pub size_unit: Option<SizeUnit>,
    pub max_size: Option<usize>,
    pub overlap: Option<usize>,
    pub tokenizer: Option<TokenizerKind>,
    pub include_preamble: Option<bool>,
    pub filter_empty: Option<bool>,
    pub include_heading_in_text: Option<bool>,
    pub title: Option<String>,
    pub rename_headers: Option<bool>,
    pub include_frontmatter: Option<bool>,
    pub keep_original: Option<bool>,
    pub code_blocks: Option<ElementPolicy>,
    pub tables: Option<ElementPolicy>,
    pub links: Option<ElementPolicy>,
    pub images: Option<ElementPolicy>,
    pub context_template: Option<String>,
    pub heading_separator: Option<String>,
    pub normalize: Option<bool>,
    pub lowercase: Option<bool>,
    pub locale: Option<Locale>,
    pub strip_accents: Option<bool>,
    pub strip_markdown: Option<bool>,
    pub strip_list_prefixes: Option<bool>,
    pub clean_whitespace: Option<bool>,
    pub format: Option<OutputFormat>,
    pub pretty: Option<bool>,
}

impl Config {
    /// Parses a [`Config`] from a TOML string and validates it.
    pub fn from_toml_str(content: &str) -> Result<Self> {
        let cfg: Self = toml::from_str(content)
            .map_err(|err| Md2RagError::Config(format!("failed to parse TOML config: {err}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Loads a [`Config`] from a specific TOML file path (fail-closed if missing or invalid).
    pub fn from_file(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Err(Md2RagError::Config(format!(
                "config file does not exist: {}",
                path.display()
            )));
        }
        let raw = fs::read_to_string(path)
            .map_err(|err| Md2RagError::io(format!("reading config '{}'", path.display()), err))?;
        toml::from_str(&raw).map_err(|err| {
            Md2RagError::Config(format!(
                "failed to parse config '{}': {err}",
                path.display()
            ))
        })
    }

    /// Resolves configuration with strict precedence:
    /// `CLI overrides > MD2RAG_* env vars > config file (explicit or ./md2rag.toml) > Default`.
    pub fn load(explicit_path: Option<&Path>, overrides: &ConfigOverrides) -> Result<Self> {
        Self::load_with_env(
            explicit_path,
            Path::new(DEFAULT_CONFIG_FILE),
            |key| std::env::var(key).ok(),
            overrides,
        )
    }

    /// Testable variant of [`Config::load`] accepting a default config path and env lookup closure.
    pub fn load_with_env<F>(
        explicit_path: Option<&Path>,
        default_path: &Path,
        env_lookup: F,
        overrides: &ConfigOverrides,
    ) -> Result<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        let mut config = match explicit_path {
            Some(path) => Self::from_file(path)?,
            None if default_path.exists() => Self::from_file(default_path)?,
            None => Self::default(),
        };

        config.apply_env(env_lookup)?;
        config.apply_overrides(overrides);
        config.validate()?;
        Ok(config)
    }

    /// Applies `MD2RAG_*` environment variables, failing closed on invalid values.
    pub fn apply_env<F>(&mut self, env_lookup: F) -> Result<()>
    where
        F: Fn(&str) -> Option<String>,
    {
        if let Some(v) = env_lookup("MD2RAG_DEPTH") {
            self.chunk.depth = parse_env_u8("MD2RAG_DEPTH", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_SIZE_UNIT") {
            self.chunk.size_unit = v.parse()?;
        }
        if let Some(v) = env_lookup("MD2RAG_MAX_SIZE") {
            self.chunk.max_size = if v.trim().eq_ignore_ascii_case("none") || v.trim().is_empty() {
                None
            } else {
                Some(parse_env_usize("MD2RAG_MAX_SIZE", &v)?)
            };
        }
        if let Some(v) = env_lookup("MD2RAG_OVERLAP") {
            self.chunk.overlap = parse_env_usize("MD2RAG_OVERLAP", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_TOKENIZER") {
            self.chunk.tokenizer = v.parse()?;
        }
        if let Some(v) = env_lookup("MD2RAG_INCLUDE_PREAMBLE") {
            self.chunk.include_preamble = parse_env_bool("MD2RAG_INCLUDE_PREAMBLE", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_FILTER_EMPTY") {
            self.chunk.filter_empty = parse_env_bool("MD2RAG_FILTER_EMPTY", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_INCLUDE_HEADING_IN_TEXT") {
            self.chunk.include_heading_in_text =
                parse_env_bool("MD2RAG_INCLUDE_HEADING_IN_TEXT", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_TITLE") {
            self.metadata.title = if v.is_empty() { None } else { Some(v) };
        }
        if let Some(v) = env_lookup("MD2RAG_RENAME_HEADERS") {
            self.metadata.rename_headers = parse_env_bool("MD2RAG_RENAME_HEADERS", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_INCLUDE_FRONTMATTER") {
            self.metadata.include_frontmatter = parse_env_bool("MD2RAG_INCLUDE_FRONTMATTER", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_KEEP_ORIGINAL") {
            self.transform.keep_original = parse_env_bool("MD2RAG_KEEP_ORIGINAL", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_CODE_BLOCKS") {
            self.transform.code_blocks = v.parse()?;
        }
        if let Some(v) = env_lookup("MD2RAG_TABLES") {
            self.transform.tables = v.parse()?;
        }
        if let Some(v) = env_lookup("MD2RAG_LINKS") {
            self.transform.links = v.parse()?;
        }
        if let Some(v) = env_lookup("MD2RAG_IMAGES") {
            self.transform.images = v.parse()?;
        }
        if let Some(v) = env_lookup("MD2RAG_CONTEXT_TEMPLATE") {
            self.transform.context_template = if v.is_empty() { None } else { Some(v) };
        }
        if let Some(v) = env_lookup("MD2RAG_HEADING_SEPARATOR") {
            self.transform.heading_separator = v;
        }
        if let Some(v) = env_lookup("MD2RAG_NORMALIZE") {
            self.transform.normalize.enabled = parse_env_bool("MD2RAG_NORMALIZE", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_LOWERCASE") {
            self.transform.normalize.lowercase = parse_env_bool("MD2RAG_LOWERCASE", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_LOCALE") {
            self.transform.normalize.locale = v.parse()?;
        }
        if let Some(v) = env_lookup("MD2RAG_STRIP_ACCENTS") {
            self.transform.normalize.strip_accents = parse_env_bool("MD2RAG_STRIP_ACCENTS", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_STRIP_MARKDOWN") {
            self.transform.normalize.strip_markdown = parse_env_bool("MD2RAG_STRIP_MARKDOWN", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_STRIP_LIST_PREFIXES") {
            self.transform.normalize.strip_list_prefixes =
                parse_env_bool("MD2RAG_STRIP_LIST_PREFIXES", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_CLEAN_WHITESPACE") {
            self.transform.normalize.clean_whitespace =
                parse_env_bool("MD2RAG_CLEAN_WHITESPACE", &v)?;
        }
        if let Some(v) = env_lookup("MD2RAG_FORMAT") {
            self.output.format = v.parse()?;
        }
        if let Some(v) = env_lookup("MD2RAG_PRETTY") {
            self.output.pretty = parse_env_bool("MD2RAG_PRETTY", &v)?;
        }
        Ok(())
    }

    /// Applies sparse CLI overrides on top of the current configuration.
    pub fn apply_overrides(&mut self, overrides: &ConfigOverrides) {
        if let Some(v) = overrides.depth {
            self.chunk.depth = v;
        }
        if let Some(v) = overrides.size_unit {
            self.chunk.size_unit = v;
        }
        if let Some(v) = overrides.max_size {
            self.chunk.max_size = Some(v);
        }
        if let Some(v) = overrides.overlap {
            self.chunk.overlap = v;
        }
        if let Some(v) = overrides.tokenizer {
            self.chunk.tokenizer = v;
        }
        if let Some(v) = overrides.include_preamble {
            self.chunk.include_preamble = v;
        }
        if let Some(v) = overrides.filter_empty {
            self.chunk.filter_empty = v;
        }
        if let Some(v) = overrides.include_heading_in_text {
            self.chunk.include_heading_in_text = v;
        }
        if let Some(ref v) = overrides.title {
            self.metadata.title = Some(v.clone());
        }
        if let Some(v) = overrides.rename_headers {
            self.metadata.rename_headers = v;
        }
        if let Some(v) = overrides.include_frontmatter {
            self.metadata.include_frontmatter = v;
        }
        if let Some(v) = overrides.keep_original {
            self.transform.keep_original = v;
        }
        if let Some(v) = overrides.code_blocks {
            self.transform.code_blocks = v;
        }
        if let Some(v) = overrides.tables {
            self.transform.tables = v;
        }
        if let Some(v) = overrides.links {
            self.transform.links = v;
        }
        if let Some(v) = overrides.images {
            self.transform.images = v;
        }
        if let Some(ref v) = overrides.context_template {
            self.transform.context_template = Some(v.clone());
        }
        if let Some(ref v) = overrides.heading_separator {
            self.transform.heading_separator = v.clone();
        }
        if let Some(v) = overrides.normalize {
            self.transform.normalize.enabled = v;
        }
        if let Some(v) = overrides.lowercase {
            self.transform.normalize.lowercase = v;
        }
        if let Some(v) = overrides.locale {
            self.transform.normalize.locale = v;
        }
        if let Some(v) = overrides.strip_accents {
            self.transform.normalize.strip_accents = v;
        }
        if let Some(v) = overrides.strip_markdown {
            self.transform.normalize.strip_markdown = v;
        }
        if let Some(v) = overrides.strip_list_prefixes {
            self.transform.normalize.strip_list_prefixes = v;
        }
        if let Some(v) = overrides.clean_whitespace {
            self.transform.normalize.clean_whitespace = v;
        }
        if let Some(v) = overrides.format {
            self.output.format = v;
        }
        if let Some(v) = overrides.pretty {
            self.output.pretty = v;
        }
    }

    /// Validates all configuration invariants fail-closed.
    pub fn validate(&self) -> Result<()> {
        if !(1..=6).contains(&self.chunk.depth) {
            return Err(Md2RagError::Validation(format!(
                "chunk.depth must be between 1 and 6, got {}",
                self.chunk.depth
            )));
        }

        match self.chunk.max_size {
            Some(0) => {
                return Err(Md2RagError::Validation(
                    "chunk.max_size must be greater than 0".to_string(),
                ));
            }
            Some(max_size) if self.chunk.overlap >= max_size => {
                return Err(Md2RagError::Validation(format!(
                    "chunk.overlap ({}) must be strictly less than chunk.max_size ({max_size})",
                    self.chunk.overlap
                )));
            }
            None if self.chunk.overlap > 0 => {
                return Err(Md2RagError::Validation(format!(
                    "chunk.overlap ({}) requires chunk.max_size to be set",
                    self.chunk.overlap
                )));
            }
            _ => {}
        }

        for (key, value) in &self.metadata.header_map {
            if !VALID_HEADING_KEYS.contains(&key.as_str()) {
                return Err(Md2RagError::Validation(format!(
                    "invalid metadata.header_map key '{key}' (allowed: h1..h6)"
                )));
            }
            if value.trim().is_empty() {
                return Err(Md2RagError::Validation(format!(
                    "metadata.header_map value for '{key}' must not be empty"
                )));
            }
        }

        if let Some(template) = &self.transform.context_template {
            if template.trim().is_empty() {
                return Err(Md2RagError::Validation(
                    "transform.context_template must not be empty".to_string(),
                ));
            }
            if !template.contains("{text}") {
                return Err(Md2RagError::Validation(
                    "transform.context_template must contain the '{text}' placeholder".to_string(),
                ));
            }
        }

        Ok(())
    }

    /// Returns a clean, commented starter `md2rag.toml` generated by `md2rag init`.
    pub fn example_toml() -> String {
        r#"# md2rag v2 configuration file
# Precedence: CLI flags > MD2RAG_* environment variables > md2rag.toml > defaults

[chunk]
# Maximum heading level (1..=6) that starts a new section.
depth = 6
# Size unit for max_size and overlap: "tokens" | "chars"
size_unit = "tokens"
# Optional upper bound per chunk (omit or comment out to split strictly by headings).
# max_size = 512
# Overlap carried between consecutive sub-chunks (must be < max_size when max_size is set).
overlap = 0
# Tokenizer encoding: "cl100k_base" | "o200k_base"
tokenizer = "cl100k_base"
# Emit content appearing before the first heading as a preamble chunk.
include_preamble = false
# Drop chunks whose transformed text is empty or whitespace-only.
filter_empty = true
# Include the section heading line in the chunk text.
include_heading_in_text = true

[metadata]
# Optional explicit title override (precedence: config/CLI > frontmatter title > first H1 > filename stem).
# title = "My Document"
# Map h1..h6 keys to chapter, section, subsection, topic, subtopic, item.
rename_headers = false
# Include parsed YAML frontmatter fields in chunk metadata.
include_frontmatter = true

# Optional custom heading key overrides (takes precedence over rename_headers):
# [metadata.header_map]
# h1 = "part"
# h2 = "chapter"

[transform]
# Preserve exact raw Markdown in `original_text`.
keep_original = true
# Element policies: "keep" | "flatten" | "strip"
code_blocks = "keep"
tables = "keep"
links = "flatten"
images = "strip"
# Optional context template wrapping each chunk. Supported placeholders:
# {title}, {heading_path}, {source}, {page}, {text} (must contain {text}).
# context_template = "{title} | {heading_path}\n\n{text}"
heading_separator = " > "

[transform.normalize]
# Text normalization is opt-in so clean original casing is preserved by default.
enabled = false
lowercase = true
# Locale: "default" | "tr"
locale = "default"
strip_accents = false
strip_markdown = true
strip_list_prefixes = false
clean_whitespace = true

[output]
# Output format: "jsonl" | "json"
format = "jsonl"
pretty = false
"#
        .to_string()
    }
}

fn parse_env_u8(name: &str, value: &str) -> Result<u8> {
    value.trim().parse::<u8>().map_err(|_| {
        Md2RagError::Config(format!(
            "invalid integer for {name}: '{value}' (expected u8)"
        ))
    })
}

fn parse_env_usize(name: &str, value: &str) -> Result<usize> {
    value.trim().parse::<usize>().map_err(|_| {
        Md2RagError::Config(format!(
            "invalid integer for {name}: '{value}' (expected non-negative integer)"
        ))
    })
}

fn parse_env_bool(name: &str, value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(Md2RagError::Config(format!(
            "invalid boolean for {name}: '{value}' (expected true/false or 1/0)"
        ))),
    }
}
