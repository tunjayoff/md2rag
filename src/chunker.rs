use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::config::{Config, SizeUnit, TokenizerKind, VALID_HEADING_KEYS};
use crate::error::{Md2RagError, Result};
use crate::input::{discover_inputs, read_input, InputSource};
use crate::model::{
    content_hash, deterministic_chunk_id_with_occurrence, Chunk, ChunkMetadata, FileInspectSummary,
    InspectReport, STDIN_SOURCE,
};
use crate::parser::{parse_document, PageMarker, ParsedDocument};
use crate::tokenizer::{count_tokens, measure_size};
use crate::transform::{
    plan_element_policies, render_context_template, transform_slice_with_plan, PolicyPlan,
    TemplateContext,
};

/// Chunks a single Markdown document string into embedding-ready [`Chunk`] records.
pub fn chunk_markdown(raw: &str, source: &str, config: &Config) -> Result<Vec<Chunk>> {
    config.validate()?;
    let parsed = parse_document(raw)?;
    let fallback_stem = if source == STDIN_SOURCE {
        None
    } else {
        Path::new(source)
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    };
    chunk_parsed_document(&parsed, source, fallback_stem.as_deref(), config)
}

/// Discovers, reads, and chunks one or more Markdown inputs (files, directories, globs, or `"-"`).
pub fn chunk_inputs(specs: &[String], config: &Config) -> Result<Vec<Chunk>> {
    config.validate()?;
    let sources = discover_inputs(specs)?;
    let mut all_chunks = Vec::new();

    for source in &sources {
        let raw = read_input(source)?;
        let parsed = parse_document(&raw)
            .map_err(|err| attach_parse_source(err, source.display_source()))?;
        let chunks = chunk_parsed_document(
            &parsed,
            source.display_source(),
            source.file_stem().as_deref(),
            config,
        )?;
        all_chunks.extend(chunks);
    }

    Ok(all_chunks)
}

/// Inspects one or more Markdown inputs and returns per-file and aggregated chunk/token statistics.
pub fn inspect_inputs(specs: &[String], config: &Config) -> Result<InspectReport> {
    config.validate()?;
    let sources = discover_inputs(specs)?;
    let mut summaries = Vec::with_capacity(sources.len());

    let mut total_chunks = 0usize;
    let mut total_tokens = 0usize;
    let mut total_chars = 0usize;
    let mut global_min: Option<usize> = None;
    let mut global_max = 0usize;

    for source in &sources {
        let raw = read_input(source)?;
        let summary = inspect_markdown_source(&raw, source, config)?;

        total_chunks += summary.estimated_chunks;
        total_tokens += summary.total_tokens;
        total_chars += summary.total_chars;
        if summary.estimated_chunks > 0 {
            global_min = Some(match global_min {
                Some(prev) => prev.min(summary.min_chunk_tokens),
                None => summary.min_chunk_tokens,
            });
            global_max = global_max.max(summary.max_chunk_tokens);
        }
        summaries.push(summary);
    }

    let avg_chunk_tokens = if total_chunks == 0 {
        0.0
    } else {
        total_tokens as f64 / total_chunks as f64
    };

    Ok(InspectReport {
        total_files: summaries.len(),
        files: summaries,
        total_chunks,
        total_tokens,
        total_chars,
        min_chunk_tokens: global_min.unwrap_or(0),
        max_chunk_tokens: global_max,
        avg_chunk_tokens,
        tokenizer: config.chunk.tokenizer.to_string(),
        depth: config.chunk.depth,
        max_size: config.chunk.max_size,
        overlap: config.chunk.overlap,
    })
}

fn inspect_markdown_source(
    raw: &str,
    source: &InputSource,
    config: &Config,
) -> Result<FileInspectSummary> {
    let parsed =
        parse_document(raw).map_err(|err| attach_parse_source(err, source.display_source()))?;
    let title = resolve_title(&parsed, source.file_stem().as_deref(), config);
    let chunks = chunk_parsed_document(
        &parsed,
        source.display_source(),
        source.file_stem().as_deref(),
        config,
    )?;

    let mut heading_counts: BTreeMap<String, usize> = BTreeMap::new();
    for h in &parsed.headings {
        let key = VALID_HEADING_KEYS[usize::from(h.level.saturating_sub(1)).min(5)].to_string();
        *heading_counts.entry(key).or_insert(0) += 1;
    }

    let estimated_chunks = chunks.len();
    let total_tokens: usize = chunks.iter().map(|c| c.token_count).sum();
    let total_chars: usize = chunks.iter().map(|c| c.char_count).sum();
    let min_chunk_tokens = chunks.iter().map(|c| c.token_count).min().unwrap_or(0);
    let max_chunk_tokens = chunks.iter().map(|c| c.token_count).max().unwrap_or(0);
    let avg_chunk_tokens = if estimated_chunks == 0 {
        0.0
    } else {
        total_tokens as f64 / estimated_chunks as f64
    };

    Ok(FileInspectSummary {
        source: source.display_source().to_string(),
        title,
        has_frontmatter: parsed.has_frontmatter,
        heading_counts,
        total_headings: parsed.headings.len(),
        page_markers: parsed.page_markers.len(),
        estimated_chunks,
        total_tokens,
        total_chars,
        min_chunk_tokens,
        max_chunk_tokens,
        avg_chunk_tokens,
    })
}

fn attach_parse_source(err: Md2RagError, source: &str) -> Md2RagError {
    match err {
        Md2RagError::Parse(msg) => Md2RagError::Parse(format!("in '{source}': {msg}")),
        other => other,
    }
}

#[derive(Debug)]
struct Section {
    raw_start: usize,
    raw_end: usize,
    /// Absolute byte offset in `parsed.body` where the section's opening heading ends
    /// (set only when the section starts with a heading and `include_heading_in_text` is true).
    heading_end: Option<usize>,
    headings: BTreeMap<String, String>,
    heading_path: Vec<String>,
    initial_page: Option<u32>,
}

fn chunk_parsed_document(
    parsed: &ParsedDocument<'_>,
    source: &str,
    fallback_stem: Option<&str>,
    config: &Config,
) -> Result<Vec<Chunk>> {
    let title = resolve_title(parsed, fallback_stem, config);
    let frontmatter = if config.metadata.include_frontmatter {
        parsed.frontmatter.clone()
    } else {
        BTreeMap::new()
    };

    let policy_plan = plan_element_policies(parsed.body, &config.transform);
    let sections = build_sections(parsed, config);
    let mut chunks = Vec::new();
    let mut heading_occurrences: HashMap<Vec<String>, usize> = HashMap::new();

    for section in sections {
        // When filter_empty is active, skip heading-only stub sections that have no body content
        // after their opening heading (their titles are already preserved in child heading_path).
        if config.chunk.filter_empty {
            if let Some(heading_end) = section.heading_end {
                let body_after_heading = transform_slice_with_plan(
                    parsed.body,
                    heading_end..section.raw_end,
                    &policy_plan,
                    &config.transform,
                );
                if body_after_heading.trim().is_empty() {
                    continue;
                }
            }
        }

        let raw_slice = &parsed.body[section.raw_start..section.raw_end];
        let internal_markers: Vec<PageMarker> = parsed
            .page_markers
            .iter()
            .copied()
            .filter(|m| m.span_start >= section.raw_start && m.span_end <= section.raw_end)
            .collect();

        let (transformed_body, page_transitions) = transform_section_with_pages(
            parsed.body,
            section.raw_start,
            section.raw_end,
            &internal_markers,
            &policy_plan,
            config,
        );

        if config.chunk.filter_empty && transformed_body.trim().is_empty() {
            continue;
        }

        let sub_slices = match config.chunk.max_size {
            Some(max_size) => split_text_bounded(
                &transformed_body,
                max_size,
                config.chunk.overlap,
                config.chunk.size_unit,
                config.chunk.tokenizer,
            )?,
            None => vec![SubSlice {
                text: transformed_body.clone(),
                primary_start: 0,
            }],
        };

        let non_empty_slices: Vec<SubSlice> = if config.chunk.filter_empty {
            sub_slices
                .into_iter()
                .filter(|s| !s.text.trim().is_empty())
                .collect()
        } else {
            sub_slices
        };

        let chunk_count = non_empty_slices.len();
        if chunk_count == 0 {
            continue;
        }

        let occurrence = {
            let entry = heading_occurrences
                .entry(section.heading_path.clone())
                .or_insert(0);
            let current = *entry;
            *entry += 1;
            current
        };

        let raw_trimmed = raw_slice.trim();

        for (chunk_index, sub) in non_empty_slices.into_iter().enumerate() {
            let page_number = resolve_slice_page(
                section.initial_page,
                &page_transitions,
                sub.primary_start,
                chunk_index == 0,
            );

            let tpl_ctx = TemplateContext {
                title: title.as_deref(),
                heading_path: &section.heading_path,
                source,
                page: page_number,
            };
            let final_text = render_context_template(&sub.text, &tpl_ctx, &config.transform);

            if config.chunk.filter_empty && final_text.trim().is_empty() {
                continue;
            }

            let original_text = if config.transform.keep_original {
                if chunk_count == 1 {
                    Some(raw_trimmed.to_string())
                } else {
                    Some(sub.text)
                }
            } else {
                None
            };

            let id = deterministic_chunk_id_with_occurrence(
                source,
                &section.heading_path,
                occurrence,
                chunk_index,
            );
            let hash = content_hash(&final_text);
            let token_count = count_tokens(&final_text, config.chunk.tokenizer)?;
            let char_count = final_text.chars().count();

            chunks.push(Chunk {
                id,
                text: final_text,
                original_text,
                content_hash: hash,
                token_count,
                char_count,
                metadata: ChunkMetadata {
                    source: source.to_string(),
                    title: title.clone(),
                    headings: section.headings.clone(),
                    heading_path: section.heading_path.clone(),
                    page_number,
                    chunk_index,
                    chunk_count,
                    frontmatter: frontmatter.clone(),
                },
            });
        }
    }

    Ok(chunks)
}

fn resolve_title(
    parsed: &ParsedDocument<'_>,
    fallback_stem: Option<&str>,
    config: &Config,
) -> Option<String> {
    if let Some(explicit) = config
        .metadata
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(explicit.to_string());
    }

    if let Some(fm_title) = parsed
        .frontmatter
        .get("title")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(fm_title.to_string());
    }

    if let Some(first_h1) = parsed
        .headings
        .iter()
        .find(|h| h.level == 1 && !h.title.is_empty())
    {
        return Some(first_h1.title.clone());
    }

    fallback_stem.map(ToOwned::to_owned)
}

fn build_sections(parsed: &ParsedDocument<'_>, config: &Config) -> Vec<Section> {
    let split_headings: Vec<_> = parsed
        .headings
        .iter()
        .filter(|h| h.level <= config.chunk.depth)
        .collect();

    if split_headings.is_empty() {
        return vec![Section {
            raw_start: 0,
            raw_end: parsed.body.len(),
            heading_end: None,
            headings: BTreeMap::new(),
            heading_path: Vec::new(),
            initial_page: active_page_at(&parsed.page_markers, 0),
        }];
    }

    let mut sections = Vec::with_capacity(split_headings.len() + 1);

    let first_heading_start = split_headings[0].span.start;
    if config.chunk.include_preamble && first_heading_start > 0 {
        sections.push(Section {
            raw_start: 0,
            raw_end: first_heading_start,
            heading_end: None,
            headings: BTreeMap::new(),
            heading_path: Vec::new(),
            initial_page: active_page_at(&parsed.page_markers, 0),
        });
    }

    let mut stack: [Option<String>; 6] = Default::default();

    for (idx, heading) in split_headings.iter().enumerate() {
        let level_idx = usize::from(heading.level.saturating_sub(1)).min(5);
        stack[level_idx] = Some(heading.title.clone());
        for slot in &mut stack[level_idx + 1..] {
            *slot = None;
        }

        let mut headings_map = BTreeMap::new();
        let mut heading_path = Vec::new();
        for (slot_idx, slot_val) in stack.iter().enumerate() {
            if let Some(title) = slot_val {
                let key = config.metadata.heading_key((slot_idx + 1) as u8);
                headings_map.insert(key, title.clone());
                heading_path.push(title.clone());
            }
        }

        let (raw_start, heading_end) = if config.chunk.include_heading_in_text {
            (heading.span.start, Some(heading.span.end))
        } else {
            (heading.span.end, None)
        };
        let raw_end = split_headings
            .get(idx + 1)
            .map_or(parsed.body.len(), |next| next.span.start);

        let initial_page = active_page_at(&parsed.page_markers, heading.span.start);

        sections.push(Section {
            raw_start,
            raw_end,
            heading_end,
            headings: headings_map,
            heading_path,
            initial_page,
        });
    }

    sections
}

fn active_page_at(markers: &[PageMarker], byte_offset: usize) -> Option<u32> {
    let mut active = None;
    for marker in markers {
        if marker.span_start <= byte_offset {
            active = Some(marker.page);
        } else {
            break;
        }
    }
    active
}

/// Transforms a raw section using the document-wide [`PolicyPlan`] while preserving exact byte
/// offsets in the transformed output where internal `<!-- page: N -->` markers transition the
/// active page number.
fn transform_section_with_pages(
    full_body: &str,
    raw_start: usize,
    raw_end: usize,
    internal_markers: &[PageMarker],
    policy_plan: &PolicyPlan,
    config: &Config,
) -> (String, Vec<(usize, u32)>) {
    if internal_markers.is_empty() {
        return (
            transform_slice_with_plan(
                full_body,
                raw_start..raw_end,
                policy_plan,
                &config.transform,
            ),
            Vec::new(),
        );
    }

    // Split on internal page markers when they occur between blocks, transforming each
    // segment against the document-wide policy plan so we track exact page transition offsets
    // while still resolving cross-section reference links.
    let mut joined = String::new();
    let mut transitions: Vec<(usize, u32)> = Vec::new();
    let mut cursor = raw_start;

    for marker in internal_markers {
        if marker.span_start < cursor || marker.span_end > raw_end {
            continue;
        }

        let segment_transformed = transform_slice_with_plan(
            full_body,
            cursor..marker.span_start,
            policy_plan,
            &config.transform,
        );
        if !segment_transformed.is_empty() {
            if !joined.is_empty() {
                joined.push_str("\n\n");
            }
            joined.push_str(&segment_transformed);
        }

        let transition_offset = if joined.is_empty() {
            0
        } else {
            joined.len() + 2
        };
        transitions.push((transition_offset, marker.page));
        cursor = marker.span_end;
    }

    if cursor < raw_end {
        let tail_transformed =
            transform_slice_with_plan(full_body, cursor..raw_end, policy_plan, &config.transform);
        if !tail_transformed.is_empty() {
            if !joined.is_empty() {
                joined.push_str("\n\n");
            }
            joined.push_str(&tail_transformed);
        }
    }

    (joined, transitions)
}

fn resolve_slice_page(
    initial_page: Option<u32>,
    transitions: &[(usize, u32)],
    primary_start: usize,
    is_first_chunk: bool,
) -> Option<u32> {
    let mut page = initial_page;
    for &(offset, marker_page) in transitions {
        if offset <= primary_start {
            page = Some(marker_page);
        } else {
            break;
        }
    }
    // If no page was active before the section started, and the first chunk immediately
    // introduces a page marker (e.g., `# Heading\n<!-- page: 1 -->\nBody`), use that marker.
    if page.is_none() && is_first_chunk {
        if let Some(&(_, first_page)) = transitions.first() {
            page = Some(first_page);
        }
    }
    page
}

#[derive(Debug, Clone)]
struct SubSlice {
    text: String,
    primary_start: usize,
}

#[derive(Debug, Clone)]
struct Piece<'a> {
    text: &'a str,
    start_offset: usize,
    separator_before: &'static str,
}

#[derive(Debug, Clone, Copy)]
struct SplitParams {
    max_size: usize,
    overlap: usize,
    unit: SizeUnit,
    tokenizer: TokenizerKind,
}

/// Splits `text` into size-bounded sub-chunks with optional overlap, preserving fenced code
/// blocks when possible and guaranteeing strictly forward progress without UTF-8 panics.
fn split_text_bounded(
    text: &str,
    max_size: usize,
    overlap: usize,
    unit: SizeUnit,
    tokenizer: TokenizerKind,
) -> Result<Vec<SubSlice>> {
    let params = SplitParams {
        max_size,
        overlap,
        unit,
        tokenizer,
    };

    if text.is_empty() || measure_size(text, params.unit, params.tokenizer)? <= params.max_size {
        return Ok(vec![SubSlice {
            text: text.to_string(),
            primary_start: 0,
        }]);
    }

    let blocks = split_blocks_respecting_fences(text);
    let mut pieces: Vec<Piece<'_>> = Vec::new();

    for (block_idx, (block_start, block_str)) in blocks.into_iter().enumerate() {
        let sep = if block_idx == 0 { "" } else { "\n\n" };
        if measure_size(block_str, params.unit, params.tokenizer)? <= params.max_size {
            pieces.push(Piece {
                text: block_str,
                start_offset: block_start,
                separator_before: sep,
            });
        } else {
            break_oversized_block(block_str, block_start, sep, params, &mut pieces)?;
        }
    }

    pack_pieces_with_overlap(&pieces, params)
}

/// Splits `text` on blank lines (`\n\n`) while keeping fenced code blocks (` ``` ` / `~~~`)
/// together as atomic blocks.
fn split_blocks_respecting_fences(text: &str) -> Vec<(usize, &str)> {
    let mut blocks: Vec<(usize, &str)> = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    let mut current_start: Option<usize> = None;
    let mut current_end: usize = 0;

    let mut offset = 0usize;
    for line_with_nl in text.split_inclusive('\n') {
        let line = line_with_nl.trim_end_matches('\n').trim_end_matches('\r');
        let trimmed = line.trim_start();

        if let Some((fence_char, fence_len)) = fence {
            current_end = offset + line_with_nl.len();
            if is_closing_fence(trimmed, fence_char, fence_len) {
                fence = None;
            }
        } else if let Some((fc, fl)) = detect_opening_fence(trimmed) {
            if current_start.is_none() {
                current_start = Some(offset);
            }
            current_end = offset + line_with_nl.len();
            fence = Some((fc, fl));
        } else if trimmed.is_empty() {
            if let Some(start) = current_start.take() {
                let slice = text[start..current_end].trim_end_matches(['\n', '\r']);
                if !slice.is_empty() {
                    blocks.push((start, slice));
                }
            }
        } else {
            if current_start.is_none() {
                current_start = Some(offset);
            }
            current_end = offset + line_with_nl.len();
        }

        offset += line_with_nl.len();
    }

    if let Some(start) = current_start {
        let slice = text[start..current_end].trim_end_matches(['\n', '\r']);
        if !slice.is_empty() {
            blocks.push((start, slice));
        }
    }

    blocks
}

fn detect_opening_fence(trimmed: &str) -> Option<(char, usize)> {
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|&c| c == first).count();
    (count >= 3).then_some((first, count))
}

fn is_closing_fence(trimmed: &str, fence_char: char, min_len: usize) -> bool {
    let count = trimmed.chars().take_while(|&c| c == fence_char).count();
    count >= min_len && trimmed[count..].trim().is_empty()
}

/// Breaks an oversized block using hierarchical boundaries:
/// lines (`\n`) -> sentences (`. ` / `! ` / `? `) -> words (whitespace) -> UTF-8 char boundaries.
fn break_oversized_block<'a>(
    block: &'a str,
    base_offset: usize,
    first_sep: &'static str,
    params: SplitParams,
    out: &mut Vec<Piece<'a>>,
) -> Result<()> {
    let lines = split_lines_with_offsets(block, base_offset);
    if lines.len() > 1 {
        for (idx, (line_offset, line)) in lines.into_iter().enumerate() {
            let sep = if idx == 0 { first_sep } else { "\n" };
            if measure_size(line, params.unit, params.tokenizer)? <= params.max_size {
                out.push(Piece {
                    text: line,
                    start_offset: line_offset,
                    separator_before: sep,
                });
            } else {
                break_oversized_line(line, line_offset, sep, params, out)?;
            }
        }
        return Ok(());
    }

    break_oversized_line(block, base_offset, first_sep, params, out)
}

fn break_oversized_line<'a>(
    line: &'a str,
    base_offset: usize,
    first_sep: &'static str,
    params: SplitParams,
    out: &mut Vec<Piece<'a>>,
) -> Result<()> {
    let sentences = split_sentences_with_offsets(line, base_offset);
    if sentences.len() > 1 {
        for (idx, (sent_offset, sent)) in sentences.into_iter().enumerate() {
            let sep = if idx == 0 { first_sep } else { " " };
            if measure_size(sent, params.unit, params.tokenizer)? <= params.max_size {
                out.push(Piece {
                    text: sent,
                    start_offset: sent_offset,
                    separator_before: sep,
                });
            } else {
                break_oversized_words(sent, sent_offset, sep, params, out)?;
            }
        }
        return Ok(());
    }

    break_oversized_words(line, base_offset, first_sep, params, out)
}

fn break_oversized_words<'a>(
    segment: &'a str,
    base_offset: usize,
    first_sep: &'static str,
    params: SplitParams,
    out: &mut Vec<Piece<'a>>,
) -> Result<()> {
    let words = split_words_with_offsets(segment, base_offset);
    if words.len() > 1 {
        for (idx, (word_offset, word)) in words.into_iter().enumerate() {
            let sep = if idx == 0 { first_sep } else { " " };
            if measure_size(word, params.unit, params.tokenizer)? <= params.max_size {
                out.push(Piece {
                    text: word,
                    start_offset: word_offset,
                    separator_before: sep,
                });
            } else {
                break_by_char_boundary(word, word_offset, sep, params, out)?;
            }
        }
        return Ok(());
    }

    break_by_char_boundary(segment, base_offset, first_sep, params, out)
}

fn break_by_char_boundary<'a>(
    token: &'a str,
    base_offset: usize,
    first_sep: &'static str,
    params: SplitParams,
    out: &mut Vec<Piece<'a>>,
) -> Result<()> {
    let target = if params.overlap > 0 {
        params.max_size.saturating_sub(params.overlap).max(1)
    } else {
        params.max_size
    };

    let char_bounds: Vec<usize> = token
        .char_indices()
        .map(|(idx, _)| idx)
        .chain(std::iter::once(token.len()))
        .collect();

    let mut pos_idx = 0usize;
    let mut is_first = true;

    while pos_idx + 1 < char_bounds.len() {
        let start_byte = char_bounds[pos_idx];
        let mut lo = pos_idx + 1;
        let mut hi = char_bounds.len() - 1;
        let mut best = pos_idx + 1; // Always consume at least 1 full UTF-8 scalar.

        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let candidate = &token[start_byte..char_bounds[mid]];
            if measure_size(candidate, params.unit, params.tokenizer)? <= target {
                best = mid;
                lo = mid + 1;
            } else if mid == pos_idx + 1 {
                break;
            } else {
                hi = mid - 1;
            }
        }

        let end_byte = char_bounds[best];
        out.push(Piece {
            text: &token[start_byte..end_byte],
            start_offset: base_offset + start_byte,
            separator_before: if is_first { first_sep } else { "" },
        });
        is_first = false;
        pos_idx = best;
    }

    Ok(())
}

fn pack_pieces_with_overlap(pieces: &[Piece<'_>], params: SplitParams) -> Result<Vec<SubSlice>> {
    let mut result = Vec::new();
    let mut idx = 0usize;
    let mut carry_overlap = String::new();

    while idx < pieces.len() {
        let primary_start = pieces[idx].start_offset;
        let mut buf = String::new();

        // Prepend carried overlap only if it leaves room for at least the next piece.
        if params.overlap > 0 && !carry_overlap.is_empty() {
            let join_sep = pieces[idx].separator_before;
            let fitted = fit_overlap_prefix(&carry_overlap, join_sep, pieces[idx].text, params)?;
            if !fitted.is_empty() {
                buf.push_str(fitted);
                buf.push_str(join_sep);
            }
        }

        // Always include pieces[idx] to guarantee strictly forward progress.
        buf.push_str(pieces[idx].text);
        let mut next_idx = idx + 1;

        while next_idx < pieces.len() {
            let sep = pieces[next_idx].separator_before;
            let mut candidate =
                String::with_capacity(buf.len() + sep.len() + pieces[next_idx].text.len());
            candidate.push_str(&buf);
            candidate.push_str(sep);
            candidate.push_str(pieces[next_idx].text);

            if measure_size(&candidate, params.unit, params.tokenizer)? <= params.max_size {
                buf = candidate;
                next_idx += 1;
            } else {
                break;
            }
        }

        if params.overlap > 0 && next_idx < pieces.len() {
            carry_overlap = take_overlap_suffix(&buf, params)?.to_string();
        } else {
            carry_overlap.clear();
        }

        result.push(SubSlice {
            text: buf,
            primary_start,
        });
        idx = next_idx;
    }

    Ok(result)
}

fn fit_overlap_prefix<'a>(
    overlap_text: &'a str,
    sep: &str,
    first_piece: &str,
    params: SplitParams,
) -> Result<&'a str> {
    let mut candidate = String::with_capacity(overlap_text.len() + sep.len() + first_piece.len());
    candidate.push_str(overlap_text);
    candidate.push_str(sep);
    candidate.push_str(first_piece);

    if measure_size(&candidate, params.unit, params.tokenizer)? <= params.max_size {
        return Ok(overlap_text);
    }

    // Binary search for the longest trailing suffix of `overlap_text` that fits with `first_piece`.
    let starts: Vec<usize> = overlap_text.char_indices().map(|(i, _)| i).collect();
    if starts.is_empty() {
        return Ok("");
    }

    let mut lo = 0usize;
    let mut hi = starts.len();
    let mut best: Option<usize> = None;

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let suffix = &overlap_text[starts[mid]..];
        let trimmed = suffix.trim_start();
        let mut test = String::with_capacity(trimmed.len() + sep.len() + first_piece.len());
        test.push_str(trimmed);
        test.push_str(sep);
        test.push_str(first_piece);

        if measure_size(&test, params.unit, params.tokenizer)? <= params.max_size {
            best = Some(starts[mid]);
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }

    Ok(best
        .map(|pos| overlap_text[pos..].trim_start())
        .unwrap_or(""))
}

/// Extracts the longest trailing suffix of `text` whose size is `<= params.overlap`,
/// preferring a clean whitespace/word boundary when one exists.
fn take_overlap_suffix(text: &str, params: SplitParams) -> Result<&str> {
    if text.is_empty() || params.overlap == 0 {
        return Ok("");
    }
    if measure_size(text, params.unit, params.tokenizer)? <= params.overlap {
        return Ok(text);
    }

    // First try clean word boundaries (positions immediately after whitespace).
    let mut word_starts: Vec<usize> = Vec::new();
    let mut prev_ws = true;
    for (idx, ch) in text.char_indices() {
        if ch.is_whitespace() {
            prev_ws = true;
        } else {
            if prev_ws {
                word_starts.push(idx);
            }
            prev_ws = false;
        }
    }

    if !word_starts.is_empty() {
        let mut lo = 0usize;
        let mut hi = word_starts.len();
        let mut best: Option<usize> = None;

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let suffix = &text[word_starts[mid]..];
            if measure_size(suffix, params.unit, params.tokenizer)? <= params.overlap {
                best = Some(word_starts[mid]);
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }

        if let Some(pos) = best {
            return Ok(&text[pos..]);
        }
    }

    // Fallback to exact UTF-8 char boundary (e.g., for an unspaced long string).
    let char_starts: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    let mut lo = 0usize;
    let mut hi = char_starts.len();
    let mut best: Option<usize> = None;

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let suffix = &text[char_starts[mid]..];
        if measure_size(suffix, params.unit, params.tokenizer)? <= params.overlap {
            best = Some(char_starts[mid]);
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }

    Ok(best.map(|pos| &text[pos..]).unwrap_or(""))
}

fn split_lines_with_offsets(block: &str, base_offset: usize) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    for line_with_nl in block.split_inclusive('\n') {
        let line = line_with_nl.trim_end_matches('\n').trim_end_matches('\r');
        if !line.is_empty() {
            out.push((base_offset + offset, line));
        }
        offset += line_with_nl.len();
    }
    out
}

fn split_sentences_with_offsets(line: &str, base_offset: usize) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut chars = line.char_indices().peekable();

    while let Some((idx, ch)) = chars.next() {
        if matches!(ch, '.' | '!' | '?') {
            if let Some(&(next_idx, next_ch)) = chars.peek() {
                if next_ch.is_whitespace() {
                    let end = next_idx;
                    let slice = line[start..end].trim();
                    if !slice.is_empty() {
                        let lead = line[start..end].len() - line[start..end].trim_start().len();
                        out.push((base_offset + start + lead, slice));
                    }
                    // Skip whitespace between sentences.
                    while let Some(&(_, ws)) = chars.peek() {
                        if ws.is_whitespace() {
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    start = chars.peek().map_or(line.len(), |&(i, _)| i);
                    let _ = idx;
                }
            }
        }
    }

    if start < line.len() {
        let slice = line[start..].trim();
        if !slice.is_empty() {
            let lead = line[start..].len() - line[start..].trim_start().len();
            out.push((base_offset + start + lead, slice));
        }
    }

    out
}

fn split_words_with_offsets(segment: &str, base_offset: usize) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut word_start: Option<usize> = None;

    for (idx, ch) in segment.char_indices() {
        if ch.is_whitespace() {
            if let Some(start) = word_start.take() {
                out.push((base_offset + start, &segment[start..idx]));
            }
        } else if word_start.is_none() {
            word_start = Some(idx);
        }
    }

    if let Some(start) = word_start {
        out.push((base_offset + start, &segment[start..]));
    }

    out
}
