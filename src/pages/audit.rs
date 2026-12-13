use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::config::Locale;
use crate::error::{Md2RagError, Result};
use crate::model::Chunk;
use crate::pages::toc::{fuzzy_key, precision_key};

/// Default threshold for [`PageAuditOptions::max_consecutive`].
pub const DEFAULT_MAX_CONSECUTIVE: usize = 3;

/// Categories of page-numbering anomalies detected by [`audit_chunk_pages`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PageIssueKind {
    /// Chunk has `page_number == None` or `page_number == Some(0)`.
    MissingPage,
    /// Chunk's page number decreased relative to the preceding valid page in the same source.
    PageRegression,
    /// Top-level heading changed within the same source without the page number advancing.
    ChapterStall,
    /// Same normalized sub-heading appeared under a different top-level heading on the exact same
    /// page within the same source.
    GhostDuplicate,
    /// Same page number repeated consecutively strictly more than `max_consecutive` times.
    ExcessiveRepetition,
}

impl fmt::Display for PageIssueKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingPage => f.write_str("missing_page"),
            Self::PageRegression => f.write_str("page_regression"),
            Self::ChapterStall => f.write_str("chapter_stall"),
            Self::GhostDuplicate => f.write_str("ghost_duplicate"),
            Self::ExcessiveRepetition => f.write_str("excessive_repetition"),
        }
    }
}

/// A single anomaly reported by [`audit_chunk_pages`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageIssue {
    /// Anomaly classification.
    pub kind: PageIssueKind,
    /// Document source (`chunk.metadata.source`) where the anomaly occurred.
    pub source: String,
    /// 0-based index of the offending chunk in the audited slice.
    pub chunk_index: usize,
    /// Deterministic chunk UUID (`chunk.id`).
    pub chunk_id: String,
    /// Page number recorded on the offending chunk, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_number: Option<u32>,
    /// Previous page number for comparison anomalies (`PageRegression`, `ChapterStall`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_page: Option<u32>,
    /// Active heading path on the offending chunk.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heading_path: Vec<String>,
    /// Human-readable description of the anomaly.
    pub message: String,
}

/// Configuration for [`audit_chunk_pages`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageAuditOptions {
    /// Maximum allowed consecutive chunks on the same page before flagging `ExcessiveRepetition`.
    /// Must be `>= 1`.
    pub max_consecutive: usize,
    /// Locale rules for case folding and diacritic normalization during heading comparisons.
    pub locale: Locale,
}

impl Default for PageAuditOptions {
    fn default() -> Self {
        Self {
            max_consecutive: DEFAULT_MAX_CONSECUTIVE,
            locale: Locale::Default,
        }
    }
}

/// Structured report returned by [`audit_chunk_pages`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageAuditReport {
    /// Total number of chunks inspected.
    pub total_chunks: usize,
    /// Number of distinct `metadata.source` documents audited.
    pub sources_audited: usize,
    /// Total number of anomalies detected (`issues.len()`).
    pub issue_count: usize,
    /// Ordered list of detected anomalies.
    pub issues: Vec<PageIssue>,
}

#[derive(Default)]
struct SourceAuditState {
    prev_page: Option<u32>,
    prev_top_norm: Option<String>,
    prev_top_raw: Option<String>,
    streak_page: Option<u32>,
    streak_count: usize,
    streak_last_index: usize,
    streak_last_id: String,
    streak_last_heading_path: Vec<String>,
    /// Maps `(page, normalized_subheading)` -> `(normalized_top_heading, raw_top_heading)`.
    seen_subheadings_by_page: HashMap<(u32, String), (String, String)>,
}

/// Audits `chunks` for page-numbering anomalies, tracking state independently per
/// `chunk.metadata.source`.
///
/// Fails closed with [`Md2RagError::Validation`] if `options.max_consecutive == 0`.
pub fn audit_chunk_pages(chunks: &[Chunk], options: &PageAuditOptions) -> Result<PageAuditReport> {
    if options.max_consecutive == 0 {
        return Err(Md2RagError::Validation(
            "max_consecutive must be at least 1".to_string(),
        ));
    }

    let mut source_order: Vec<String> = Vec::new();
    let mut states: HashMap<String, SourceAuditState> = HashMap::new();
    let mut issues: Vec<PageIssue> = Vec::new();

    for (idx, chunk) in chunks.iter().enumerate() {
        let source = &chunk.metadata.source;
        let state = states.entry(source.clone()).or_insert_with(|| {
            source_order.push(source.clone());
            SourceAuditState::default()
        });

        let Some(curr_page) = chunk.metadata.page_number.filter(|&p| p > 0) else {
            flush_repetition_streak(source, state, options.max_consecutive, &mut issues);
            let detail = match chunk.metadata.page_number {
                Some(0) => "chunk has invalid page number 0".to_string(),
                _ => "chunk is missing a page number".to_string(),
            };
            issues.push(PageIssue {
                kind: PageIssueKind::MissingPage,
                source: source.clone(),
                chunk_index: idx,
                chunk_id: chunk.id.clone(),
                page_number: chunk.metadata.page_number,
                previous_page: state.prev_page,
                heading_path: chunk.metadata.heading_path.clone(),
                message: detail,
            });
            continue;
        };

        // 1. Page regression check
        if let Some(prev_page) = state.prev_page {
            if curr_page < prev_page {
                issues.push(PageIssue {
                    kind: PageIssueKind::PageRegression,
                    source: source.clone(),
                    chunk_index: idx,
                    chunk_id: chunk.id.clone(),
                    page_number: Some(curr_page),
                    previous_page: Some(prev_page),
                    heading_path: chunk.metadata.heading_path.clone(),
                    message: format!("page regressed from {prev_page} to {curr_page}"),
                });
            }
        }

        // 2. Chapter stall check
        let curr_top_raw = chunk
            .metadata
            .heading_path
            .first()
            .map(|h| h.trim())
            .filter(|h| !h.is_empty());
        let curr_top_norm = curr_top_raw.map(|h| normalize_audit_heading(h, options.locale));

        if let (Some(prev_page), Some(prev_top_norm), Some(curr_top_norm_val)) = (
            state.prev_page,
            state.prev_top_norm.as_deref(),
            curr_top_norm.as_deref(),
        ) {
            if curr_page == prev_page && curr_top_norm_val != prev_top_norm {
                let prev_label = state.prev_top_raw.as_deref().unwrap_or(prev_top_norm);
                let curr_label = curr_top_raw.unwrap_or(curr_top_norm_val);
                issues.push(PageIssue {
                    kind: PageIssueKind::ChapterStall,
                    source: source.clone(),
                    chunk_index: idx,
                    chunk_id: chunk.id.clone(),
                    page_number: Some(curr_page),
                    previous_page: Some(prev_page),
                    heading_path: chunk.metadata.heading_path.clone(),
                    message: format!(
                        "top-level heading changed from '{prev_label}' to '{curr_label}' while staying on page {curr_page}"
                    ),
                });
            }
        }

        // 3. Ghost duplicate check (same normalized sub-heading under different top-level heading on same page)
        if let (Some(curr_top_norm_val), Some(curr_top_raw_val)) =
            (curr_top_norm.as_deref(), curr_top_raw)
        {
            if chunk.metadata.heading_path.len() >= 2 {
                let mut ghost_reported = false;
                for sub_heading in chunk.metadata.heading_path.iter().skip(1).rev() {
                    let norm_sub = normalize_audit_heading(sub_heading, options.locale);
                    if norm_sub.is_empty() {
                        continue;
                    }
                    let key = (curr_page, norm_sub);
                    if let Some((first_top_norm, first_top_raw)) =
                        state.seen_subheadings_by_page.get(&key)
                    {
                        if first_top_norm != curr_top_norm_val && !ghost_reported {
                            issues.push(PageIssue {
                                kind: PageIssueKind::GhostDuplicate,
                                source: source.clone(),
                                chunk_index: idx,
                                chunk_id: chunk.id.clone(),
                                page_number: Some(curr_page),
                                previous_page: None,
                                heading_path: chunk.metadata.heading_path.clone(),
                                message: format!(
                                    "sub-heading '{}' appears on page {} under '{}' after already appearing under '{}'",
                                    sub_heading.trim(),
                                    curr_page,
                                    curr_top_raw_val,
                                    first_top_raw
                                ),
                            });
                            ghost_reported = true;
                        }
                    } else {
                        state.seen_subheadings_by_page.insert(
                            key,
                            (curr_top_norm_val.to_string(), curr_top_raw_val.to_string()),
                        );
                    }
                }
            }
        }

        // 4. Excessive consecutive page repetition tracking
        if state.streak_page == Some(curr_page) {
            state.streak_count += 1;
            state.streak_last_index = idx;
            state.streak_last_id.clone_from(&chunk.id);
            state
                .streak_last_heading_path
                .clone_from(&chunk.metadata.heading_path);
        } else {
            flush_repetition_streak(source, state, options.max_consecutive, &mut issues);
            state.streak_page = Some(curr_page);
            state.streak_count = 1;
            state.streak_last_index = idx;
            state.streak_last_id.clone_from(&chunk.id);
            state
                .streak_last_heading_path
                .clone_from(&chunk.metadata.heading_path);
        }

        state.prev_page = Some(curr_page);
        if let (Some(norm), Some(raw)) = (curr_top_norm, curr_top_raw) {
            state.prev_top_norm = Some(norm);
            state.prev_top_raw = Some(raw.to_string());
        }
    }

    // Flush any active streaks at EOF in deterministic source order.
    for source in &source_order {
        if let Some(state) = states.get_mut(source) {
            flush_repetition_streak(source, state, options.max_consecutive, &mut issues);
        }
    }

    Ok(PageAuditReport {
        total_chunks: chunks.len(),
        sources_audited: source_order.len(),
        issue_count: issues.len(),
        issues,
    })
}

fn flush_repetition_streak(
    source: &str,
    state: &mut SourceAuditState,
    max_consecutive: usize,
    issues: &mut Vec<PageIssue>,
) {
    if let Some(page) = state.streak_page {
        if state.streak_count > max_consecutive {
            issues.push(PageIssue {
                kind: PageIssueKind::ExcessiveRepetition,
                source: source.to_string(),
                chunk_index: state.streak_last_index,
                chunk_id: state.streak_last_id.clone(),
                page_number: Some(page),
                previous_page: Some(page),
                heading_path: state.streak_last_heading_path.clone(),
                message: format!(
                    "page {page} repeated {} consecutive times (max allowed: {max_consecutive})",
                    state.streak_count
                ),
            });
        }
    }
    state.streak_page = None;
    state.streak_count = 0;
}

fn normalize_audit_heading(heading: &str, locale: Locale) -> String {
    let f = fuzzy_key(heading, locale);
    if !f.is_empty() {
        f
    } else {
        precision_key(heading).to_lowercase()
    }
}
