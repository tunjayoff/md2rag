use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::Path;

use serde::de::{Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::config::{Locale, NormalizeConfig};
use crate::error::{Md2RagError, Result};
use crate::model::Chunk;
use crate::transform::normalize_text;

/// A single Table of Contents entry mapping a heading title to its 1-based page number.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TocEntry {
    pub title: String,
    pub page: u32,
}

/// Options controlling TOC-based page matching in [`update_chunk_pages`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PageUpdateOptions {
    /// Locale rules for case folding and diacritic normalization.
    pub locale: Locale,
    /// When `true`, existing `page_number` values are recalculated from the TOC.
    pub overwrite_existing: bool,
    /// When `true` and no TOC heading matches, assign the current search floor page (if `> 0`).
    pub fallback_to_floor: bool,
    /// When `true`, stably sort chunks per document by `page_number` (`None` last).
    pub sort_by_page: bool,
}

/// Summary statistics returned by [`update_chunk_pages`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageUpdateReport {
    /// Total number of chunks inspected.
    pub total_chunks: usize,
    /// Distinct `metadata.source` documents processed.
    pub sources_processed: usize,
    /// Chunks assigned a page number via direct or fuzzy TOC match.
    pub matched_chunks: usize,
    /// Chunks whose pre-existing `page_number` was kept intact.
    pub preserved_chunks: usize,
    /// Chunks assigned the search floor page via `fallback_to_floor`.
    pub fallback_chunks: usize,
    /// Chunks left with `page_number: None`.
    pub unmatched_chunks: usize,
}

/// Loads and validates a Table of Contents JSON file from disk.
///
/// Supports both JSON object maps (preserving duplicate keys in document order) and JSON arrays
/// of `{"title": "...", "page": N}` objects.
pub fn load_toc(path: &Path) -> Result<Vec<TocEntry>> {
    if !path.exists() {
        return Err(Md2RagError::InputNotFound(format!(
            "TOC file does not exist: '{}'",
            path.display()
        )));
    }

    let bytes = fs::read(path)
        .map_err(|err| Md2RagError::io(format!("reading TOC file '{}'", path.display()), err))?;
    let raw = String::from_utf8(bytes).map_err(|err| {
        Md2RagError::Parse(format!(
            "TOC file '{}' contains invalid UTF-8: {err}",
            path.display()
        ))
    })?;

    parse_toc_str(&raw)
}

/// Parses and validates a Table of Contents JSON string.
///
/// Supported formats:
/// 1. JSON object: `{"Heading": 12, "Heading": 48}` (duplicate keys preserved in order).
/// 2. JSON array: `[{"title": "Heading", "page": 12}, ...]`.
///
/// Fails closed on malformed JSON, empty TOCs, empty/whitespace-only titles, or non-positive /
/// non-integer page values.
pub fn parse_toc_str(raw: &str) -> Result<Vec<TocEntry>> {
    if raw.trim().is_empty() {
        return Err(Md2RagError::Validation(
            "TOC input must not be empty".to_string(),
        ));
    }

    let parsed: RawTocEntries = serde_json::from_str(raw)
        .map_err(|err| Md2RagError::Parse(format!("failed to parse TOC JSON: {err}")))?;

    if parsed.0.is_empty() {
        return Err(Md2RagError::Validation(
            "TOC must contain at least one entry".to_string(),
        ));
    }

    let mut entries = Vec::with_capacity(parsed.0.len());
    for (idx, raw_entry) in parsed.0.into_iter().enumerate() {
        let trimmed_title = raw_entry.title.trim();
        if trimmed_title.is_empty() {
            return Err(Md2RagError::Validation(format!(
                "TOC entry #{} has an empty or whitespace-only title",
                idx + 1
            )));
        }

        let page = validate_toc_page(&raw_entry.page, idx + 1, trimmed_title)?;
        entries.push(TocEntry {
            title: raw_entry.title,
            page,
        });
    }

    Ok(entries)
}

struct RawTocEntry {
    title: String,
    page: serde_json::Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTocArrayItem {
    title: String,
    page: serde_json::Value,
}

struct RawTocEntries(Vec<RawTocEntry>);

impl<'de> Deserialize<'de> for RawTocEntries {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct TocVisitor;

        impl<'de> Visitor<'de> for TocVisitor {
            type Value = RawTocEntries;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(
                    "a JSON object mapping titles to page numbers or a JSON array of {title, page} objects",
                )
            }

            fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut entries = Vec::with_capacity(map.size_hint().unwrap_or(0));
                while let Some((title, page)) = map.next_entry::<String, serde_json::Value>()? {
                    entries.push(RawTocEntry { title, page });
                }
                Ok(RawTocEntries(entries))
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut entries = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element::<RawTocArrayItem>()? {
                    entries.push(RawTocEntry {
                        title: item.title,
                        page: item.page,
                    });
                }
                Ok(RawTocEntries(entries))
            }
        }

        deserializer.deserialize_any(TocVisitor)
    }
}

fn validate_toc_page(value: &serde_json::Value, position: usize, title: &str) -> Result<u32> {
    let serde_json::Value::Number(num) = value else {
        return Err(Md2RagError::Parse(format!(
            "TOC entry #{position} ('{title}') has non-numeric page value: {value}"
        )));
    };

    if let Some(u) = num.as_u64() {
        if u == 0 {
            return Err(Md2RagError::Validation(format!(
                "TOC entry #{position} ('{title}') has invalid page 0 (must be >= 1)"
            )));
        }
        return u32::try_from(u).map_err(|_| {
            Md2RagError::Validation(format!(
                "TOC entry #{position} ('{title}') page number {u} exceeds u32::MAX"
            ))
        });
    }

    if let Some(i) = num.as_i64() {
        return Err(Md2RagError::Validation(format!(
            "TOC entry #{position} ('{title}') has negative page number {i} (must be >= 1)"
        )));
    }

    Err(Md2RagError::Validation(format!(
        "TOC entry #{position} ('{title}') has non-integer page number {num}"
    )))
}

/// Produces the precision lookup key for a heading: strips Markdown bold/italic/heading markers
/// (`**`, `*`, `_`, `#`) and collapses whitespace while preserving prefixes such as `"a) "` and
/// `"1. "`.
pub(crate) fn precision_key(input: &str) -> String {
    let cleaned: String = input
        .chars()
        .filter(|ch| !matches!(ch, '*' | '_' | '#'))
        .collect();
    collapse_whitespace(&cleaned)
}

/// Produces the fuzzy lookup key for a heading: strips Markdown markers, leading Roman numerals,
/// and leading alphanumeric list prefixes; normalizes smart quotes; applies locale-aware case
/// folding and diacritic folding; trims trailing punctuation; and collapses whitespace.
pub(crate) fn fuzzy_key(input: &str, locale: Locale) -> String {
    let cleaned = precision_key(input);
    let quotes_normalized = normalize_smart_quotes(&cleaned);
    let without_prefixes = strip_leading_heading_prefixes(&quotes_normalized);
    let folded = fold_locale_case_and_accents(without_prefixes, locale);
    let trimmed = folded
        .trim()
        .trim_end_matches(['.', ',', ';', ':', '!', '?'])
        .trim();
    collapse_whitespace(trimmed)
}

fn collapse_whitespace(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn lowercase_with_locale(input: &str, locale: Locale) -> String {
    let cfg = NormalizeConfig {
        enabled: true,
        lowercase: true,
        locale,
        strip_accents: false,
        strip_markdown: false,
        strip_list_prefixes: false,
        clean_whitespace: false,
    };
    normalize_text(input, &cfg)
}

fn fold_locale_case_and_accents(input: &str, locale: Locale) -> String {
    let cfg = NormalizeConfig {
        enabled: true,
        lowercase: true,
        locale,
        strip_accents: true,
        strip_markdown: false,
        strip_list_prefixes: false,
        clean_whitespace: false,
    };
    normalize_text(input, &cfg)
}

fn normalize_smart_quotes(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        let mapped = match ch {
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' | '\u{00B4}' | '`' => '\'',
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' | '\u{00AB}' | '\u{00BB}' => '"',
            other => other,
        };
        out.push(mapped);
    }
    out
}

/// Repeatedly strips leading Roman numeral markers (`I.`, `II.`, `XIV.`) and alphanumeric list
/// prefixes (`a)`, `aa)`, `1.`, `1)`) as long as non-empty heading text remains.
fn strip_leading_heading_prefixes(input: &str) -> &str {
    let mut rest = input.trim();
    loop {
        let Some(next) = strip_one_heading_prefix(rest) else {
            return rest;
        };
        let trimmed_next = next.trim();
        if trimmed_next.is_empty() || trimmed_next.len() == rest.len() {
            return rest;
        }
        rest = trimmed_next;
    }
}

fn strip_one_heading_prefix(input: &str) -> Option<&str> {
    let delim_idx = input.find(['.', ')'])?;
    let token = &input[..delim_idx];
    let delim = input.as_bytes()[delim_idx] as char;
    let after = &input[delim_idx + 1..];

    if token.is_empty() || token.chars().any(char::is_whitespace) {
        return None;
    }

    let has_following_space = after.starts_with(char::is_whitespace);
    let is_digits = token.bytes().all(|b| b.is_ascii_digit());
    let is_roman = is_valid_roman_numeral(token);
    let char_count = token.chars().count();
    let is_short_alpha = (1..=2).contains(&char_count) && token.chars().all(char::is_alphabetic);

    match delim {
        '.' if has_following_space && (is_digits || is_roman) => Some(after),
        ')' if is_digits || is_roman || is_short_alpha => Some(after),
        _ => None,
    }
}

/// Validates standard Roman numerals (1..=3999) case-insensitively.
fn is_valid_roman_numeral(token: &str) -> bool {
    if token.is_empty() || !token.is_ascii() {
        return false;
    }

    let upper = token.to_ascii_uppercase();
    let mut rest = upper.as_str();

    for group in [
        &["MMM", "MM", "M"][..],
        &["CM", "DCCC", "DCC", "DC", "D", "CD", "CCC", "CC", "C"][..],
        &["XC", "LXXX", "LXX", "LX", "L", "XL", "XXX", "XX", "X"][..],
        &["IX", "VIII", "VII", "VI", "V", "IV", "III", "II", "I"][..],
    ] {
        for &pat in group {
            if let Some(after) = rest.strip_prefix(pat) {
                rest = after;
                break;
            }
        }
    }

    rest.is_empty()
}

struct TocIndex {
    precision: HashMap<String, Vec<u32>>,
    fuzzy: HashMap<String, Vec<u32>>,
    max_page: u32,
}

impl TocIndex {
    fn build(toc: &[TocEntry], locale: Locale) -> Self {
        let mut precision: HashMap<String, Vec<u32>> = HashMap::new();
        let mut fuzzy: HashMap<String, Vec<u32>> = HashMap::new();
        let mut max_page: u32 = 0;

        for entry in toc {
            max_page = max_page.max(entry.page);
            let pk = precision_key(&entry.title);
            if !pk.is_empty() {
                precision.entry(pk.clone()).or_default().push(entry.page);
                let pk_lower = lowercase_with_locale(&pk, locale);
                if pk_lower != pk && !pk_lower.is_empty() {
                    precision.entry(pk_lower).or_default().push(entry.page);
                }
            }

            let fk = fuzzy_key(&entry.title, locale);
            if !fk.is_empty() {
                fuzzy.entry(fk).or_default().push(entry.page);
            }
        }

        for pages in precision.values_mut() {
            pages.sort_unstable();
            pages.dedup();
        }
        for pages in fuzzy.values_mut() {
            pages.sort_unstable();
            pages.dedup();
        }

        Self {
            precision,
            fuzzy,
            max_page,
        }
    }

    /// Finds the nearest candidate page in `[floor, upper_bound)` for `heading`, checking
    /// exact-case precision, lowercase precision, and fuzzy keys in priority order.
    fn find_nearest(
        &self,
        heading: &str,
        floor: u32,
        upper_bound: u32,
        locale: Locale,
    ) -> Option<u32> {
        let pk = precision_key(heading);
        if !pk.is_empty() {
            if let Some(page) = self
                .precision
                .get(&pk)
                .and_then(|c| nearest_in_range(c, floor, upper_bound))
            {
                return Some(page);
            }

            let pk_lower = lowercase_with_locale(&pk, locale);
            if pk_lower != pk {
                if let Some(page) = self
                    .precision
                    .get(&pk_lower)
                    .and_then(|c| nearest_in_range(c, floor, upper_bound))
                {
                    return Some(page);
                }
            }
        }

        let fk = fuzzy_key(heading, locale);
        if !fk.is_empty() {
            if let Some(page) = self
                .fuzzy
                .get(&fk)
                .and_then(|c| nearest_in_range(c, floor, upper_bound))
            {
                return Some(page);
            }
        }

        None
    }
}

fn nearest_in_range(sorted_candidates: &[u32], floor: u32, upper_bound: u32) -> Option<u32> {
    if floor >= upper_bound {
        return None;
    }
    let idx = sorted_candidates.partition_point(|&page| page < floor);
    let &candidate = sorted_candidates.get(idx)?;
    (candidate < upper_bound).then_some(candidate)
}

struct ChapterRun {
    heading: Option<String>,
    chunk_indices: Vec<usize>,
}

/// Enriches `chunks` in-place with page numbers matched against `toc`.
///
/// Chunks are grouped and tracked independently per `chunk.metadata.source` so multi-document
/// streams never leak page boundaries across files.
pub fn update_chunk_pages(
    chunks: &mut [Chunk],
    toc: &[TocEntry],
    options: &PageUpdateOptions,
) -> PageUpdateReport {
    let index = TocIndex::build(toc, options.locale);

    // Group chunk indices by source in deterministic first-seen order.
    let mut source_order: Vec<String> = Vec::new();
    let mut source_groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, chunk) in chunks.iter().enumerate() {
        let entry = source_groups
            .entry(chunk.metadata.source.clone())
            .or_insert_with(|| {
                source_order.push(chunk.metadata.source.clone());
                Vec::new()
            });
        entry.push(idx);
    }

    let mut report = PageUpdateReport {
        total_chunks: chunks.len(),
        sources_processed: source_order.len(),
        matched_chunks: 0,
        preserved_chunks: 0,
        fallback_chunks: 0,
        unmatched_chunks: 0,
    };

    for source in &source_order {
        let doc_indices = &source_groups[source];
        process_document(chunks, doc_indices, &index, options, &mut report);
        if options.sort_by_page && doc_indices.len() > 1 {
            sort_document_chunks_by_page(chunks, doc_indices);
        }
    }

    report
}

fn process_document(
    chunks: &mut [Chunk],
    doc_indices: &[usize],
    index: &TocIndex,
    options: &PageUpdateOptions,
    report: &mut PageUpdateReport,
) {
    let runs = extract_chapter_runs(chunks, doc_indices);
    let chapter_ranges = infer_chapter_ranges(chunks, &runs, index, options.locale);

    let mut global_last_page: u32 = 0;

    for (run, &(chapter_start, chapter_end)) in runs.iter().zip(&chapter_ranges) {
        for &chunk_idx in &run.chunk_indices {
            let chunk = &mut chunks[chunk_idx];

            if let Some(existing_page) = chunk.metadata.page_number {
                if !options.overwrite_existing {
                    if existing_page >= global_last_page {
                        global_last_page = existing_page;
                    }
                    report.preserved_chunks += 1;
                    continue;
                }
            }

            let mut search_floor = chapter_start.max(global_last_page);
            if search_floor >= chapter_end {
                search_floor = chapter_start;
            }

            let matched_page = match_cascading_anchors(
                &chunk.metadata.heading_path,
                search_floor,
                chapter_end,
                index,
                options.locale,
            );

            if let Some(page) = matched_page {
                chunk.metadata.page_number = Some(page);
                if page >= global_last_page {
                    global_last_page = page;
                }
                report.matched_chunks += 1;
            } else if options.fallback_to_floor && search_floor > 0 {
                chunk.metadata.page_number = Some(search_floor);
                if search_floor >= global_last_page {
                    global_last_page = search_floor;
                }
                report.fallback_chunks += 1;
            } else {
                chunk.metadata.page_number = None;
                report.unmatched_chunks += 1;
            }
        }
    }
}

fn extract_chapter_runs(chunks: &[Chunk], doc_indices: &[usize]) -> Vec<ChapterRun> {
    let mut runs: Vec<ChapterRun> = Vec::new();

    for &chunk_idx in doc_indices {
        let top_heading = chunks[chunk_idx].metadata.heading_path.first().cloned();
        let same_as_prev = runs.last().is_some_and(|last| last.heading == top_heading);

        if same_as_prev {
            if let Some(last) = runs.last_mut() {
                last.chunk_indices.push(chunk_idx);
            }
        } else {
            runs.push(ChapterRun {
                heading: top_heading,
                chunk_indices: vec![chunk_idx],
            });
        }
    }

    runs
}

/// Infers `[chapter_start, chapter_end)` bounds for each chapter run in monotonic order using
/// direct/fuzzy top-level heading matching with sequential child-heading fallback.
fn infer_chapter_ranges(
    chunks: &[Chunk],
    runs: &[ChapterRun],
    index: &TocIndex,
    locale: Locale,
) -> Vec<(u32, u32)> {
    let mut starts: Vec<Option<u32>> = Vec::with_capacity(runs.len());
    let mut min_chapter_page: u32 = 1;
    let mut has_prev_start = false;

    for run in runs {
        let strict_floor = if has_prev_start {
            min_chapter_page.saturating_add(1)
        } else {
            min_chapter_page
        };

        let find_chapter_page = |heading: &str| {
            index
                .find_nearest(heading, strict_floor, u32::MAX, locale)
                .or_else(|| {
                    has_prev_start
                        .then(|| index.find_nearest(heading, min_chapter_page, u32::MAX, locale))
                        .flatten()
                })
        };

        let mut matched_start = run.heading.as_deref().and_then(find_chapter_page);

        // Sequential child-heading fallback when top-level heading is absent from the TOC.
        if matched_start.is_none() {
            'child_search: for &chunk_idx in &run.chunk_indices {
                for child_heading in chunks[chunk_idx].metadata.heading_path.iter().skip(1) {
                    if let Some(page) = find_chapter_page(child_heading) {
                        matched_start = Some(page);
                        break 'child_search;
                    }
                }
            }
        }

        if let Some(start_page) = matched_start {
            min_chapter_page = start_page;
            has_prev_start = true;
        }
        starts.push(matched_start);
    }

    let last_chapter_end = index.max_page.saturating_add(1);
    let mut ranges = Vec::with_capacity(runs.len());
    for i in 0..runs.len() {
        let start = starts[i].unwrap_or(0);
        let next_start = starts[i + 1..].iter().flatten().copied().next();
        let end = match next_start {
            Some(next) if next > start => next,
            Some(_) => start.saturating_add(1),
            None => last_chapter_end.max(start.saturating_add(1)),
        };
        ranges.push((start, end));
    }

    ranges
}

fn match_cascading_anchors(
    heading_path: &[String],
    search_floor: u32,
    chapter_end: u32,
    index: &TocIndex,
    locale: Locale,
) -> Option<u32> {
    let mut current_floor = search_floor;
    let mut matched_page: Option<u32> = None;

    for heading in heading_path {
        if let Some(page) = index.find_nearest(heading, current_floor, chapter_end, locale) {
            matched_page = Some(page);
            current_floor = page;
        }
    }

    matched_page
}

fn sort_document_chunks_by_page(chunks: &mut [Chunk], doc_indices: &[usize]) {
    let first = doc_indices[0];
    let is_contiguous = doc_indices
        .iter()
        .enumerate()
        .all(|(offset, &idx)| idx == first + offset);

    if is_contiguous {
        chunks[first..first + doc_indices.len()].sort_by_key(|chunk| {
            (
                chunk.metadata.page_number.is_none(),
                chunk.metadata.page_number.unwrap_or(0),
            )
        });
    } else {
        let mut doc_chunks: Vec<Chunk> = doc_indices.iter().map(|&i| chunks[i].clone()).collect();
        doc_chunks.sort_by_key(|chunk| {
            (
                chunk.metadata.page_number.is_none(),
                chunk.metadata.page_number.unwrap_or(0),
            )
        });
        for (&slot, sorted_chunk) in doc_indices.iter().zip(doc_chunks) {
            chunks[slot] = sorted_chunk;
        }
    }
}
