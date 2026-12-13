use std::sync::OnceLock;

use tiktoken_rs::CoreBPE;

use crate::config::{SizeUnit, TokenizerKind};
use crate::error::{Md2RagError, Result};

static CL100K_BPE: OnceLock<std::result::Result<CoreBPE, String>> = OnceLock::new();
static O200K_BPE: OnceLock<std::result::Result<CoreBPE, String>> = OnceLock::new();

fn get_bpe(kind: TokenizerKind) -> Result<&'static CoreBPE> {
    let cell = match kind {
        TokenizerKind::Cl100kBase => {
            CL100K_BPE.get_or_init(|| tiktoken_rs::cl100k_base().map_err(|e| e.to_string()))
        }
        TokenizerKind::O200kBase => {
            O200K_BPE.get_or_init(|| tiktoken_rs::o200k_base().map_err(|e| e.to_string()))
        }
    };

    cell.as_ref().map_err(|err| {
        Md2RagError::Config(format!("failed to initialize tokenizer '{kind}': {err}"))
    })
}

/// Counts tokens in `text` using the cached tiktoken BPE encoding.
///
/// Uses `encode_ordinary` so literal special-token-like strings in Markdown are counted
/// safely as ordinary text.
pub fn count_tokens(text: &str, tokenizer: TokenizerKind) -> Result<usize> {
    if text.is_empty() {
        return Ok(0);
    }
    let bpe = get_bpe(tokenizer)?;
    Ok(bpe.encode_ordinary(text).len())
}

/// Measures `text` length according to the configured [`SizeUnit`].
pub fn measure_size(text: &str, unit: SizeUnit, tokenizer: TokenizerKind) -> Result<usize> {
    match unit {
        SizeUnit::Chars => Ok(text.chars().count()),
        SizeUnit::Tokens => count_tokens(text, tokenizer),
    }
}
