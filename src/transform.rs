use std::ops::Range;

use pulldown_cmark::{Event, Parser, Tag, TagEnd};
use unicode_normalization::UnicodeNormalization;

use crate::config::{ElementPolicy, Locale, NormalizeConfig, TransformConfig};
use crate::parser::{extract_page_markers_from_html, markdown_options};

/// Context values available for [`TransformConfig::context_template`] rendering.
#[derive(Debug, Clone, Copy)]
pub struct TemplateContext<'a> {
    pub title: Option<&'a str>,
    pub heading_path: &'a [String],
    pub source: &'a str,
    pub page: Option<u32>,
}

/// Transforms a raw Markdown slice into clean embedding-ready text according to `config`.
///
/// Applies element policies (`code_blocks`, `tables`, `links`, `images`, `html`), strips inline
/// `<!-- page: N -->` directives and (when `links != Keep`) link reference definitions, and runs
/// optional normalization when `config.normalize.enabled` is true. Context template wrapping is
/// applied separately via [`render_context_template`] after sub-chunking so each sub-chunk gets
/// its own contextual header.
pub fn transform_markdown(raw_md: &str, config: &TransformConfig) -> String {
    let plan = plan_element_policies(raw_md, config);
    transform_slice_with_plan(raw_md, 0..raw_md.len(), &plan, config)
}

/// Precomputed document-wide policy replacements for single-pass, cross-section Markdown transforms.
#[derive(Debug, Default)]
pub(crate) struct PolicyPlan {
    replacements: Vec<SpanReplacement>,
}

/// Transforms a byte sub-slice of `full_body` using a precomputed document-wide [`PolicyPlan`].
pub(crate) fn transform_slice_with_plan(
    full_body: &str,
    slice_range: Range<usize>,
    plan: &PolicyPlan,
    config: &TransformConfig,
) -> String {
    let after_policies = apply_plan_to_slice(full_body, slice_range, &plan.replacements);

    if config.normalize.enabled {
        normalize_text(&after_policies, &config.normalize)
    } else {
        tidy_unnormalized(&after_policies)
    }
}

/// Renders `TransformConfig::context_template` (if configured) around `text`.
///
/// Performs single-pass placeholder substitution so literal braces inside `text` or metadata
/// values are never re-expanded.
pub fn render_context_template(
    text: &str,
    ctx: &TemplateContext<'_>,
    config: &TransformConfig,
) -> String {
    let Some(template) = &config.context_template else {
        return text.to_string();
    };

    let heading_joined = ctx.heading_path.join(&config.heading_separator);
    let page_str = ctx.page.map(|p| p.to_string()).unwrap_or_default();
    let title_str = ctx.title.unwrap_or("");

    let mut out = String::with_capacity(template.len() + text.len());
    let mut cursor = 0usize;

    while cursor < template.len() {
        let rest = &template[cursor..];
        if let Some(after) = rest.strip_prefix("{text}") {
            out.push_str(text);
            cursor = template.len() - after.len();
        } else if let Some(after) = rest.strip_prefix("{title}") {
            out.push_str(title_str);
            cursor = template.len() - after.len();
        } else if let Some(after) = rest.strip_prefix("{heading_path}") {
            out.push_str(&heading_joined);
            cursor = template.len() - after.len();
        } else if let Some(after) = rest.strip_prefix("{source}") {
            out.push_str(ctx.source);
            cursor = template.len() - after.len();
        } else if let Some(after) = rest.strip_prefix("{page}") {
            out.push_str(&page_str);
            cursor = template.len() - after.len();
        } else if let Some(ch) = rest.chars().next() {
            out.push(ch);
            cursor += ch.len_utf8();
        } else {
            break;
        }
    }

    out
}

#[derive(Debug, Clone)]
struct SpanReplacement {
    span: Range<usize>,
    replacement: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ElementKind {
    CodeBlock,
    Table,
    Link,
    Image,
}

#[derive(Debug)]
enum CaptureMode {
    Strip {
        kind: ElementKind,
        start: usize,
        depth: usize,
    },
    FlattenCode {
        start: usize,
        buf: String,
    },
    FlattenTable {
        start: usize,
        rows: Vec<Vec<String>>,
        current_row: Vec<String>,
        current_cell: String,
        in_cell: bool,
        nested_skip_depth: usize,
    },
    FlattenInline {
        kind: ElementKind,
        start: usize,
        buf: String,
        nested_skip_depth: usize,
    },
}

impl CaptureMode {
    fn kind(&self) -> ElementKind {
        match self {
            Self::Strip { kind, .. } | Self::FlattenInline { kind, .. } => *kind,
            Self::FlattenCode { .. } => ElementKind::CodeBlock,
            Self::FlattenTable { .. } => ElementKind::Table,
        }
    }
}

/// Computes all policy span replacements (`code_blocks`, `tables`, `links`, `images`, `html`,
/// link reference definitions, and `<!-- page: N -->` markers) once over a full document body.
///
/// Running `pulldown-cmark` over the full body ensures cross-section reference-style links
/// resolve accurately and link reference definitions outside code blocks are cleanly stripped
/// whenever `config.links != ElementPolicy::Keep`.
pub(crate) fn plan_element_policies(raw_md: &str, config: &TransformConfig) -> PolicyPlan {
    let mut replacements: Vec<SpanReplacement> = Vec::new();
    let mut active: Option<CaptureMode> = None;
    let mut code_block_ranges: Vec<Range<usize>> = Vec::new();
    let mut active_code_block_start: Option<usize> = None;
    let mut in_html_block = false;
    let mut active_html_ranges: Vec<Range<usize>> = Vec::new();
    let mut suppressed_inline_html: Option<(&'static str, usize)> = None;

    let parser = Parser::new_ext(raw_md, markdown_options());
    let refdef_spans: Vec<Range<usize>> = if config.links != ElementPolicy::Keep {
        parser
            .reference_definitions()
            .iter()
            .map(|(_, def)| def.span.clone())
            .collect()
    } else {
        Vec::new()
    };

    for (event, range) in parser.into_offset_iter() {
        // Track all code block spans regardless of code_blocks policy so reference-definition
        // stripping can never touch content inside fenced or indented code blocks.
        match &event {
            Event::Start(Tag::CodeBlock(_)) => {
                active_code_block_start = Some(range.start);
            }
            Event::End(TagEnd::CodeBlock) => {
                if let Some(cb_start) = active_code_block_start.take() {
                    code_block_ranges.push(cb_start..range.end);
                }
            }
            _ => {}
        }

        if let Some((hidden_tag, hidden_start)) = suppressed_inline_html {
            match &event {
                Event::InlineHtml(html) | Event::Html(html)
                    if is_closing_hidden_html_tag(html, hidden_tag) =>
                {
                    replacements.push(SpanReplacement {
                        span: hidden_start..range.end,
                        replacement: String::new(),
                    });
                    suppressed_inline_html = None;
                }
                Event::End(
                    TagEnd::Paragraph
                    | TagEnd::Heading(_)
                    | TagEnd::TableCell
                    | TagEnd::Item
                    | TagEnd::BlockQuote(_),
                ) => {
                    replacements.push(SpanReplacement {
                        span: hidden_start..range.end,
                        replacement: String::new(),
                    });
                    suppressed_inline_html = None;
                }
                _ => {}
            }
            continue;
        }

        if let Some(ref mut mode) = active {
            match mode {
                CaptureMode::Strip { kind, start, depth } => {
                    if is_matching_start(&event, *kind) {
                        *depth += 1;
                    } else if is_matching_end(&event, *kind) {
                        if *depth > 0 {
                            *depth -= 1;
                        } else {
                            replacements.push(SpanReplacement {
                                span: *start..range.end,
                                replacement: String::new(),
                            });
                            active = None;
                        }
                    }
                }
                CaptureMode::FlattenCode { start, buf } => match event {
                    Event::Text(text) => buf.push_str(&text),
                    Event::End(TagEnd::CodeBlock) => {
                        let text = buf.trim_end_matches('\n').to_string();
                        replacements.push(SpanReplacement {
                            span: *start..range.end,
                            replacement: text,
                        });
                        active = None;
                    }
                    _ => {}
                },
                CaptureMode::FlattenTable {
                    start,
                    rows,
                    current_row,
                    current_cell,
                    in_cell,
                    nested_skip_depth,
                } => match event {
                    Event::Start(Tag::TableHead) | Event::Start(Tag::TableRow) => {
                        current_row.clear();
                    }
                    Event::End(TagEnd::TableHead) | Event::End(TagEnd::TableRow) => {
                        if !current_row.is_empty() {
                            rows.push(std::mem::take(current_row));
                        }
                    }
                    Event::Start(Tag::TableCell) => {
                        current_cell.clear();
                        *in_cell = true;
                    }
                    Event::End(TagEnd::TableCell) => {
                        *in_cell = false;
                        let cell = current_cell
                            .split_whitespace()
                            .collect::<Vec<_>>()
                            .join(" ");
                        if !cell.is_empty() {
                            current_row.push(cell);
                        }
                    }
                    Event::Start(Tag::Link { .. }) if *in_cell => {
                        if *nested_skip_depth > 0 || config.links == ElementPolicy::Strip {
                            *nested_skip_depth += 1;
                        }
                    }
                    Event::End(TagEnd::Link) if *in_cell => {
                        if *nested_skip_depth > 0 {
                            *nested_skip_depth -= 1;
                        }
                    }
                    Event::Start(Tag::Image { .. }) if *in_cell => {
                        if *nested_skip_depth > 0 || config.images == ElementPolicy::Strip {
                            *nested_skip_depth += 1;
                        }
                    }
                    Event::End(TagEnd::Image) if *in_cell => {
                        if *nested_skip_depth > 0 {
                            *nested_skip_depth -= 1;
                        }
                    }
                    Event::Text(text) | Event::Code(text)
                        if *in_cell && *nested_skip_depth == 0 =>
                    {
                        if config.html == ElementPolicy::Flatten {
                            current_cell.push_str(&text.replace('\u{00a0}', " "));
                        } else {
                            current_cell.push_str(&text);
                        }
                    }
                    Event::InlineHtml(html) if *in_cell && *nested_skip_depth == 0 => {
                        if config.html == ElementPolicy::Flatten {
                            let flattened = flatten_html(&html);
                            current_cell.push_str(&flattened);
                        }
                    }
                    Event::SoftBreak | Event::HardBreak if *in_cell && *nested_skip_depth == 0 => {
                        current_cell.push(' ');
                    }
                    Event::End(TagEnd::Table) => {
                        let flattened = rows
                            .iter()
                            .map(|row| row.join(" "))
                            .filter(|line| !line.is_empty())
                            .collect::<Vec<_>>()
                            .join("\n");
                        replacements.push(SpanReplacement {
                            span: *start..range.end,
                            replacement: flattened,
                        });
                        active = None;
                    }
                    _ => {}
                },
                CaptureMode::FlattenInline {
                    kind,
                    start,
                    buf,
                    nested_skip_depth,
                } => {
                    if is_matching_end(&event, *kind) && *nested_skip_depth == 0 {
                        let text = std::mem::take(buf);
                        replacements.push(SpanReplacement {
                            span: *start..range.end,
                            replacement: text,
                        });
                        active = None;
                    } else {
                        match event {
                            Event::Start(Tag::Image { .. }) => {
                                if *nested_skip_depth > 0 || config.images == ElementPolicy::Strip {
                                    *nested_skip_depth += 1;
                                }
                            }
                            Event::End(TagEnd::Image) => {
                                if *nested_skip_depth > 0 {
                                    *nested_skip_depth -= 1;
                                }
                            }
                            Event::Start(Tag::Link { .. }) => {
                                if *nested_skip_depth > 0 || config.links == ElementPolicy::Strip {
                                    *nested_skip_depth += 1;
                                }
                            }
                            Event::End(TagEnd::Link) => {
                                if *nested_skip_depth > 0 {
                                    *nested_skip_depth -= 1;
                                }
                            }
                            Event::Text(text) | Event::Code(text) if *nested_skip_depth == 0 => {
                                if config.html == ElementPolicy::Flatten {
                                    buf.push_str(&text.replace('\u{00a0}', " "));
                                } else {
                                    buf.push_str(&text);
                                }
                            }
                            Event::InlineHtml(html) if *nested_skip_depth == 0 => {
                                if config.html == ElementPolicy::Flatten {
                                    let flattened = flatten_html(&html);
                                    buf.push_str(&flattened);
                                }
                            }
                            Event::SoftBreak | Event::HardBreak if *nested_skip_depth == 0 => {
                                buf.push(' ');
                            }
                            _ => {}
                        }
                    }
                }
            }
            continue;
        }

        match event {
            Event::Start(Tag::CodeBlock(_)) => match config.code_blocks {
                ElementPolicy::Keep => {}
                ElementPolicy::Strip => {
                    active = Some(CaptureMode::Strip {
                        kind: ElementKind::CodeBlock,
                        start: range.start,
                        depth: 0,
                    });
                }
                ElementPolicy::Flatten => {
                    active = Some(CaptureMode::FlattenCode {
                        start: range.start,
                        buf: String::new(),
                    });
                }
            },
            Event::Start(Tag::Table(_)) => match config.tables {
                ElementPolicy::Keep => {}
                ElementPolicy::Strip => {
                    active = Some(CaptureMode::Strip {
                        kind: ElementKind::Table,
                        start: range.start,
                        depth: 0,
                    });
                }
                ElementPolicy::Flatten => {
                    active = Some(CaptureMode::FlattenTable {
                        start: range.start,
                        rows: Vec::new(),
                        current_row: Vec::new(),
                        current_cell: String::new(),
                        in_cell: false,
                        nested_skip_depth: 0,
                    });
                }
            },
            Event::Start(Tag::Link { .. }) => match config.links {
                ElementPolicy::Keep => {}
                ElementPolicy::Strip => {
                    active = Some(CaptureMode::Strip {
                        kind: ElementKind::Link,
                        start: range.start,
                        depth: 0,
                    });
                }
                ElementPolicy::Flatten => {
                    active = Some(CaptureMode::FlattenInline {
                        kind: ElementKind::Link,
                        start: range.start,
                        buf: String::new(),
                        nested_skip_depth: 0,
                    });
                }
            },
            Event::Start(Tag::Image { .. }) => match config.images {
                ElementPolicy::Keep => {}
                ElementPolicy::Strip => {
                    active = Some(CaptureMode::Strip {
                        kind: ElementKind::Image,
                        start: range.start,
                        depth: 0,
                    });
                }
                ElementPolicy::Flatten => {
                    active = Some(CaptureMode::FlattenInline {
                        kind: ElementKind::Image,
                        start: range.start,
                        buf: String::new(),
                        nested_skip_depth: 0,
                    });
                }
            },
            Event::Start(Tag::HtmlBlock) => {
                in_html_block = true;
                active_html_ranges.clear();
            }
            Event::End(TagEnd::HtmlBlock) => {
                for html_range in active_html_ranges.drain(..) {
                    push_html_replacements(raw_md, html_range, config.html, &mut replacements);
                }
                in_html_block = false;
            }
            Event::Html(_) => {
                if in_html_block {
                    if let Some(last) = active_html_ranges.last_mut() {
                        if last.end == range.start {
                            last.end = range.end;
                        } else {
                            active_html_ranges.push(range);
                        }
                    } else {
                        active_html_ranges.push(range);
                    }
                } else {
                    push_html_replacements(raw_md, range, config.html, &mut replacements);
                }
            }
            Event::InlineHtml(html) => {
                if config.html == ElementPolicy::Flatten {
                    if let Some(hidden_tag) = raw_hidden_html_tag(&html) {
                        suppressed_inline_html = Some((hidden_tag, range.start));
                        continue;
                    }
                }
                push_html_replacements(raw_md, range, config.html, &mut replacements);
            }
            Event::Text(_) if config.html == ElementPolicy::Flatten => {
                if let Some(raw_slice) = raw_md.get(range.clone()) {
                    if raw_slice.starts_with('&')
                        && raw_slice.ends_with(';')
                        && raw_slice.len() >= 3
                    {
                        let decoded = decode_html_entities(raw_slice);
                        if decoded != raw_slice {
                            replacements.push(SpanReplacement {
                                span: range,
                                replacement: decoded,
                            });
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Flush any unclosed inline hidden HTML element (e.g. unclosed inline <script>/<noscript>).
    if let Some((_, hidden_start)) = suppressed_inline_html {
        replacements.push(SpanReplacement {
            span: hidden_start..raw_md.len(),
            replacement: String::new(),
        });
    }

    // Flush any unclosed HTML block ranges defensively.
    for html_range in active_html_ranges.drain(..) {
        push_html_replacements(raw_md, html_range, config.html, &mut replacements);
    }

    // Defensive close if input ended abruptly without a closing event.
    if let Some(mode) = active {
        let _ = mode.kind();
    }

    // Strip CommonMark link reference definitions outside code blocks when links != Keep.
    for ref_span in refdef_spans {
        let overlaps_code = code_block_ranges
            .iter()
            .any(|cb| ref_span.start < cb.end && cb.start < ref_span.end);
        if !overlaps_code {
            let expanded = expand_refdef_span(raw_md, ref_span);
            replacements.push(SpanReplacement {
                span: expanded,
                replacement: String::new(),
            });
        }
    }

    replacements.sort_by_key(|r| (r.span.start, r.span.end));
    PolicyPlan { replacements }
}

fn is_matching_start(event: &Event<'_>, kind: ElementKind) -> bool {
    matches!(
        (event, kind),
        (Event::Start(Tag::CodeBlock(_)), ElementKind::CodeBlock)
            | (Event::Start(Tag::Table(_)), ElementKind::Table)
            | (Event::Start(Tag::Link { .. }), ElementKind::Link)
            | (Event::Start(Tag::Image { .. }), ElementKind::Image)
    )
}

fn is_matching_end(event: &Event<'_>, kind: ElementKind) -> bool {
    matches!(
        (event, kind),
        (Event::End(TagEnd::CodeBlock), ElementKind::CodeBlock)
            | (Event::End(TagEnd::Table), ElementKind::Table)
            | (Event::End(TagEnd::Link), ElementKind::Link)
            | (Event::End(TagEnd::Image), ElementKind::Image)
    )
}

/// Expands a link reference definition span to consume its full line(s) when the definition
/// occupies whole lines (with optional leading/trailing spaces or tabs and a single line ending).
fn expand_refdef_span(source: &str, span: Range<usize>) -> Range<usize> {
    let bytes = source.as_bytes();
    let line_start = source[..span.start].rfind('\n').map_or(0, |idx| idx + 1);
    let leading_only_ws = bytes[line_start..span.start]
        .iter()
        .all(|&b| b == b' ' || b == b'\t');

    let mut end = span.end;
    while end < bytes.len() && (bytes[end] == b' ' || bytes[end] == b'\t') {
        end += 1;
    }

    let trailing_at_eol = end == bytes.len()
        || bytes[end] == b'\n'
        || (bytes[end] == b'\r' && bytes.get(end + 1) == Some(&b'\n'));

    if leading_only_ws && trailing_at_eol {
        if end < bytes.len() {
            if bytes[end] == b'\r' && bytes.get(end + 1) == Some(&b'\n') {
                end += 2;
            } else if bytes[end] == b'\n' {
                end += 1;
            }
        }
        line_start..end
    } else {
        span
    }
}

/// Emits policy replacements for an HTML block or inline HTML span while splitting around any
/// `<!-- page: N -->` markers so page markers are always stripped cleanly and never crossed by
/// a larger HTML replacement span.
fn push_html_replacements(
    raw_md: &str,
    html_range: Range<usize>,
    policy: ElementPolicy,
    replacements: &mut Vec<SpanReplacement>,
) {
    let Some(slice) = raw_md.get(html_range.clone()) else {
        return;
    };

    let mut markers = Vec::new();
    extract_page_markers_from_html(slice, html_range.start, &mut markers);

    if markers.is_empty() {
        push_plain_html_segment(raw_md, html_range, policy, replacements);
        return;
    }

    let mut cursor = html_range.start;
    for marker in markers {
        if marker.span_start > cursor {
            push_plain_html_segment(raw_md, cursor..marker.span_start, policy, replacements);
        }
        replacements.push(SpanReplacement {
            span: marker.span_start..marker.span_end,
            replacement: String::new(),
        });
        cursor = marker.span_end;
    }

    if cursor < html_range.end {
        push_plain_html_segment(raw_md, cursor..html_range.end, policy, replacements);
    }
}

fn push_plain_html_segment(
    raw_md: &str,
    span: Range<usize>,
    policy: ElementPolicy,
    replacements: &mut Vec<SpanReplacement>,
) {
    match policy {
        ElementPolicy::Keep => {}
        ElementPolicy::Strip => {
            replacements.push(SpanReplacement {
                span,
                replacement: String::new(),
            });
        }
        ElementPolicy::Flatten => {
            if let Some(slice) = raw_md.get(span.clone()) {
                replacements.push(SpanReplacement {
                    span,
                    replacement: flatten_html(slice),
                });
            }
        }
    }
}

/// Strips HTML comments and tags, replaces block/break tags with newline or space separation,
/// and decodes common named and numeric HTML entities.
fn flatten_html(raw_html: &str) -> String {
    let bytes = raw_html.as_bytes();
    let mut out = String::with_capacity(raw_html.len());
    let mut cursor = 0usize;
    let mut text_start = 0usize;
    let mut skip_leading_hspace = false;

    while cursor < bytes.len() {
        if bytes[cursor] == b'<' {
            // HTML comment: <!-- ... -->
            if raw_html[cursor..].starts_with("<!--") {
                flush_html_text(
                    &raw_html[text_start..cursor],
                    &mut out,
                    &mut skip_leading_hspace,
                );
                if let Some(rel_end) = raw_html[cursor + 4..].find("-->") {
                    cursor = cursor + 4 + rel_end + 3;
                } else {
                    cursor = bytes.len();
                }
                text_start = cursor;
                continue;
            }

            // HTML tag: <tag ...> or </tag> or <!DOCTYPE ...> or <?...?>
            if let Some(tag_end) = find_html_tag_end(raw_html, cursor) {
                flush_html_text(
                    &raw_html[text_start..cursor],
                    &mut out,
                    &mut skip_leading_hspace,
                );
                let tag_slice = &raw_html[cursor..tag_end];
                if let Some(hidden_tag) = raw_hidden_html_tag(tag_slice) {
                    cursor = find_closing_html_tag_end(raw_html, tag_end, hidden_tag)
                        .unwrap_or(bytes.len());
                    text_start = cursor;
                    continue;
                }
                match classify_html_tag(tag_slice) {
                    HtmlTagSep::BlockBreak => {
                        push_block_break(&mut out);
                        skip_leading_hspace = true;
                    }
                    HtmlTagSep::InlineSpace => {
                        if !out.is_empty() && !out.ends_with([' ', '\t', '\n']) {
                            out.push(' ');
                        }
                    }
                    HtmlTagSep::None => {}
                }
                cursor = tag_end;
                text_start = cursor;
                continue;
            }
        }
        cursor += 1;
    }

    if text_start < bytes.len() {
        flush_html_text(&raw_html[text_start..], &mut out, &mut skip_leading_hspace);
    }

    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HtmlTagSep {
    BlockBreak,
    InlineSpace,
    None,
}

fn find_html_tag_end(input: &str, start: usize) -> Option<usize> {
    let bytes = input.as_bytes();
    let next = *bytes.get(start + 1)?;
    if !(next.is_ascii_alphabetic() || next == b'/' || next == b'!' || next == b'?') {
        return None;
    }

    let mut i = start + 2;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'>' {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

/// Returns the canonical lowercase tag name if `tag` is an opening (non-self-closing) `<script>`,
/// `<style>`, or `<noscript>` tag whose inner content must be stripped under HTML flattening.
fn raw_hidden_html_tag(tag: &str) -> Option<&'static str> {
    let inner = tag.trim().strip_prefix('<')?.strip_suffix('>')?.trim();
    if inner.starts_with('/') || inner.ends_with('/') {
        return None;
    }
    let name_len = inner
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric())
        .count();
    let name = &inner[..name_len];
    let boundary_ok = inner.len() == name_len || inner.as_bytes()[name_len].is_ascii_whitespace();
    if !boundary_ok {
        return None;
    }
    if name.eq_ignore_ascii_case("script") {
        Some("script")
    } else if name.eq_ignore_ascii_case("style") {
        Some("style")
    } else if name.eq_ignore_ascii_case("noscript") {
        Some("noscript")
    } else {
        None
    }
}

/// Returns `true` if `tag` is a closing `</expected>` tag (case-insensitive, allowing trailing space).
fn is_closing_hidden_html_tag(tag: &str, expected: &str) -> bool {
    let Some(inner) = tag
        .trim()
        .strip_prefix("</")
        .and_then(|s| s.strip_suffix('>'))
    else {
        return false;
    };
    inner.trim_end().eq_ignore_ascii_case(expected)
}

/// Finds the byte offset immediately after the matching closing `</tag_name>` tag starting from `from`.
fn find_closing_html_tag_end(input: &str, from: usize, tag_name: &str) -> Option<usize> {
    let bytes = input.as_bytes();
    let target = tag_name.as_bytes();
    let name_len = target.len();
    let mut i = from;

    while i + 2 + name_len < bytes.len() {
        if bytes[i] == b'<'
            && bytes[i + 1] == b'/'
            && bytes[i + 2..i + 2 + name_len].eq_ignore_ascii_case(target)
        {
            let mut j = i + 2 + name_len;
            if j < bytes.len() && (bytes[j] == b'>' || bytes[j].is_ascii_whitespace()) {
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'>' {
                    return Some(j + 1);
                }
            }
        }
        i += 1;
    }
    None
}

fn classify_html_tag(tag: &str) -> HtmlTagSep {
    let inner = tag
        .strip_prefix('<')
        .unwrap_or(tag)
        .strip_suffix('>')
        .unwrap_or(tag)
        .trim_start();
    let name_src = inner.strip_prefix('/').unwrap_or(inner);
    let name_len = name_src
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric())
        .count();
    let name = &name_src[..name_len];

    if name.eq_ignore_ascii_case("br")
        || name.eq_ignore_ascii_case("p")
        || name.eq_ignore_ascii_case("div")
        || name.eq_ignore_ascii_case("h1")
        || name.eq_ignore_ascii_case("h2")
        || name.eq_ignore_ascii_case("h3")
        || name.eq_ignore_ascii_case("h4")
        || name.eq_ignore_ascii_case("h5")
        || name.eq_ignore_ascii_case("h6")
        || name.eq_ignore_ascii_case("li")
        || name.eq_ignore_ascii_case("tr")
        || name.eq_ignore_ascii_case("hr")
        || name.eq_ignore_ascii_case("blockquote")
        || name.eq_ignore_ascii_case("pre")
        || name.eq_ignore_ascii_case("section")
        || name.eq_ignore_ascii_case("article")
        || name.eq_ignore_ascii_case("header")
        || name.eq_ignore_ascii_case("footer")
        || name.eq_ignore_ascii_case("nav")
        || name.eq_ignore_ascii_case("aside")
        || name.eq_ignore_ascii_case("main")
        || name.eq_ignore_ascii_case("ul")
        || name.eq_ignore_ascii_case("ol")
        || name.eq_ignore_ascii_case("table")
        || name.eq_ignore_ascii_case("thead")
        || name.eq_ignore_ascii_case("tbody")
        || name.eq_ignore_ascii_case("tfoot")
        || name.eq_ignore_ascii_case("dt")
        || name.eq_ignore_ascii_case("dd")
    {
        HtmlTagSep::BlockBreak
    } else if name.eq_ignore_ascii_case("td") || name.eq_ignore_ascii_case("th") {
        HtmlTagSep::InlineSpace
    } else {
        HtmlTagSep::None
    }
}

fn push_block_break(out: &mut String) {
    while out.ends_with([' ', '\t']) {
        out.pop();
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
}

fn flush_html_text(raw_chunk: &str, out: &mut String, skip_leading_hspace: &mut bool) {
    if raw_chunk.is_empty() {
        return;
    }

    let decoded = decode_html_entities(raw_chunk);
    for ch in decoded.chars() {
        if ch == '\r' {
            continue;
        }
        if *skip_leading_hspace {
            if ch == ' ' || ch == '\t' {
                continue;
            }
            if ch == '\n' && out.ends_with('\n') {
                continue;
            }
            *skip_leading_hspace = false;
        }
        out.push(ch);
    }
}

/// Decodes common named HTML entities (`&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`, `&nbsp;`,
/// typographic punctuation) plus decimal (`&#NNN;`) and hexadecimal (`&#xHHH;`) numeric entities.
fn decode_html_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }

    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;

    while let Some(rel_amp) = input[cursor..].find('&') {
        let amp_idx = cursor + rel_amp;
        out.push_str(&input[cursor..amp_idx]);

        let rest = &input[amp_idx + 1..];
        if let Some(semi_rel) = rest.find(';') {
            if semi_rel > 0 && semi_rel <= 12 {
                let entity = &rest[..semi_rel];
                if let Some(decoded) = decode_single_entity(entity) {
                    out.push(decoded);
                    cursor = amp_idx + 1 + semi_rel + 1;
                    continue;
                }
            }
        }

        out.push('&');
        cursor = amp_idx + 1;
    }

    out.push_str(&input[cursor..]);
    out
}

fn decode_single_entity(entity: &str) -> Option<char> {
    if let Some(num) = entity.strip_prefix('#') {
        let code = if let Some(hex) = num.strip_prefix('x').or_else(|| num.strip_prefix('X')) {
            if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return None;
            }
            u32::from_str_radix(hex, 16).ok()?
        } else {
            if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            num.parse::<u32>().ok()?
        };
        if code == 0 {
            return None;
        }
        let ch = char::from_u32(code)?;
        return Some(if ch == '\u{00a0}' { ' ' } else { ch });
    }

    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some(' '),
        "mdash" => Some('—'),
        "ndash" => Some('–'),
        "hellip" => Some('…'),
        "copy" => Some('©'),
        "reg" => Some('®'),
        "trade" => Some('™'),
        "lsquo" => Some('‘'),
        "rsquo" => Some('’'),
        "ldquo" => Some('“'),
        "rdquo" => Some('”'),
        "laquo" => Some('«'),
        "raquo" => Some('»'),
        _ => None,
    }
}

fn apply_plan_to_slice(
    full_body: &str,
    slice_range: Range<usize>,
    replacements: &[SpanReplacement],
) -> String {
    if slice_range.start >= slice_range.end || slice_range.end > full_body.len() {
        return String::new();
    }
    if replacements.is_empty() {
        return full_body[slice_range].to_string();
    }

    let start_idx = replacements.partition_point(|r| r.span.end <= slice_range.start);
    let mut out = String::with_capacity(slice_range.end - slice_range.start);
    let mut cursor = slice_range.start;

    for rep in &replacements[start_idx..] {
        if rep.span.start >= slice_range.end {
            break;
        }
        if rep.span.start < cursor
            || rep.span.end > slice_range.end
            || rep.span.start > rep.span.end
        {
            continue;
        }
        out.push_str(&full_body[cursor..rep.span.start]);
        out.push_str(&rep.replacement);
        cursor = rep.span.end;
    }

    out.push_str(&full_body[cursor..slice_range.end]);
    out
}

fn apply_span_replacements(source: &str, mut replacements: Vec<SpanReplacement>) -> String {
    if replacements.is_empty() {
        return source.to_string();
    }
    replacements.sort_by_key(|r| (r.span.start, r.span.end));
    apply_plan_to_slice(source, 0..source.len(), &replacements)
}

/// Applies the opt-in [`NormalizeConfig`] pipeline.
pub fn normalize_text(input: &str, cfg: &NormalizeConfig) -> String {
    let mut text = if cfg.strip_markdown {
        strip_markdown_syntax(input)
    } else {
        input.to_string()
    };

    if cfg.strip_list_prefixes {
        text = strip_list_prefixes(&text);
    }

    if cfg.lowercase {
        text = lowercase_with_locale(&text, cfg.locale);
    }

    if cfg.strip_accents {
        text = strip_accents_with_locale(&text, cfg.locale);
    }

    if cfg.clean_whitespace {
        text = clean_whitespace(&text);
    } else {
        text = text.trim().to_string();
    }

    text
}

/// Strips heading `#`, emphasis/strong/strikethrough, inline code backticks, and blockquote `>`
/// syntax while leaving list prefixes intact for `strip_list_prefixes`.
fn strip_markdown_syntax(input: &str) -> String {
    let mut replacements: Vec<SpanReplacement> = Vec::new();
    let mut active_inline: Option<(TagKind, usize, String)> = None;
    let mut active_heading: Option<(usize, String)> = None;

    for (event, range) in Parser::new_ext(input, markdown_options()).into_offset_iter() {
        if let Some((start, ref mut buf)) = active_heading {
            match event {
                Event::Text(t) | Event::Code(t) => buf.push_str(&t),
                Event::SoftBreak | Event::HardBreak => buf.push(' '),
                Event::End(TagEnd::Heading(_)) => {
                    let clean = buf.trim().to_string();
                    let trailing_newline = input[start..range.end].ends_with('\n');
                    let mut rep = clean;
                    if trailing_newline {
                        rep.push('\n');
                    }
                    replacements.push(SpanReplacement {
                        span: start..range.end,
                        replacement: rep,
                    });
                    active_heading = None;
                }
                _ => {}
            }
            continue;
        }

        if let Some((kind, start, ref mut buf)) = active_inline {
            match event {
                Event::Text(t) | Event::Code(t) => buf.push_str(&t),
                Event::SoftBreak | Event::HardBreak => buf.push(' '),
                Event::End(end_tag) if matches_inline_tag(&end_tag, kind) => {
                    let rep = std::mem::take(buf);
                    replacements.push(SpanReplacement {
                        span: start..range.end,
                        replacement: rep,
                    });
                    active_inline = None;
                }
                _ => {}
            }
            continue;
        }

        match event {
            Event::Start(Tag::Heading { .. }) => {
                active_heading = Some((range.start, String::new()));
            }
            Event::Start(Tag::Strong) => {
                active_inline = Some((TagKind::Strong, range.start, String::new()));
            }
            Event::Start(Tag::Emphasis) => {
                active_inline = Some((TagKind::Emphasis, range.start, String::new()));
            }
            Event::Start(Tag::Strikethrough) => {
                active_inline = Some((TagKind::Strikethrough, range.start, String::new()));
            }
            Event::Code(code) => {
                replacements.push(SpanReplacement {
                    span: range,
                    replacement: code.into_string(),
                });
            }
            _ => {}
        }
    }

    let stripped_inline = apply_span_replacements(input, replacements);

    // Strip leading blockquote `>` prefixes line by line while preserving list prefixes.
    stripped_inline
        .lines()
        .map(strip_blockquote_prefix)
        .collect::<Vec<_>>()
        .join("\n")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TagKind {
    Strong,
    Emphasis,
    Strikethrough,
}

fn matches_inline_tag(end: &TagEnd, kind: TagKind) -> bool {
    matches!(
        (end, kind),
        (TagEnd::Strong, TagKind::Strong)
            | (TagEnd::Emphasis, TagKind::Emphasis)
            | (TagEnd::Strikethrough, TagKind::Strikethrough)
    )
}

fn strip_blockquote_prefix(line: &str) -> &str {
    let mut rest = line;
    loop {
        let trimmed = rest.trim_start_matches([' ', '\t']);
        if let Some(after_gt) = trimmed.strip_prefix('>') {
            rest = after_gt.strip_prefix(' ').unwrap_or(after_gt);
        } else {
            return rest;
        }
    }
}

/// Strips leading bullet, task-list, numeric, alphabetic, or Roman-numeral list markers per line.
fn strip_list_prefixes(input: &str) -> String {
    input
        .lines()
        .map(strip_single_line_list_prefix)
        .collect::<Vec<_>>()
        .join("\n")
}

fn strip_single_line_list_prefix(line: &str) -> &str {
    let trimmed = line.trim_start_matches([' ', '\t']);

    // Unordered bullet (-, *, +), optionally followed by GFM task checkbox ([ ], [x], [X]).
    for bullet in ["- ", "* ", "+ "] {
        if let Some(after_bullet) = trimmed.strip_prefix(bullet) {
            let after_task = after_bullet
                .strip_prefix("[ ] ")
                .or_else(|| after_bullet.strip_prefix("[x] "))
                .or_else(|| after_bullet.strip_prefix("[X] "))
                .unwrap_or(after_bullet);
            return after_task;
        }
    }

    // Ordered prefixes: `1. `, `12) `, `a) `, `b. `, `IV. `, `ii) `.
    if let Some(delim_idx) = trimmed.find(['.', ')']) {
        let token = &trimmed[..delim_idx];
        let rest = &trimmed[delim_idx + 1..];
        if let Some(after_space) = rest.strip_prefix(' ').or_else(|| rest.strip_prefix('\t')) {
            let is_numeric = !token.is_empty() && token.bytes().all(|b| b.is_ascii_digit());
            let is_single_alpha =
                token.len() == 1 && token.bytes().all(|b| b.is_ascii_alphabetic());
            let is_roman = !token.is_empty()
                && token.len() <= 7
                && token.bytes().all(|b| {
                    matches!(
                        b,
                        b'I' | b'V'
                            | b'X'
                            | b'L'
                            | b'C'
                            | b'D'
                            | b'M'
                            | b'i'
                            | b'v'
                            | b'x'
                            | b'l'
                            | b'c'
                            | b'd'
                            | b'm'
                    )
                });

            if is_numeric || is_single_alpha || is_roman {
                return after_space.trim_start_matches([' ', '\t']);
            }
        }
    }

    line
}

fn lowercase_with_locale(input: &str, locale: Locale) -> String {
    match locale {
        Locale::Default => input.to_lowercase(),
        Locale::Tr => {
            // Recompose NFC first so decomposed `I\u{0307}` becomes `'İ'` before Turkish mapping.
            let mut out = String::with_capacity(input.len());
            for ch in input.nfc() {
                match ch {
                    'İ' => out.push('i'),
                    'I' => out.push('ı'),
                    '\u{0307}' => {}
                    other => {
                        for lc in other.to_lowercase() {
                            if lc != '\u{0307}' {
                                out.push(lc);
                            }
                        }
                    }
                }
            }
            out
        }
    }
}

fn strip_accents_with_locale(input: &str, locale: Locale) -> String {
    match locale {
        Locale::Default => input
            .nfd()
            .filter(|ch| !('\u{0300}'..='\u{036f}').contains(ch))
            .collect(),
        Locale::Tr => {
            // Fold circumflex and foreign Latin accents while preserving Turkish letters
            // (ç, ğ, ı, ö, ş, ü and their uppercase counterparts).
            let mut out = String::with_capacity(input.len());
            for ch in input.nfc() {
                let mapped = match ch {
                    'â' | 'à' | 'á' | 'ã' | 'ä' | 'å' => 'a',
                    'Â' | 'À' | 'Á' | 'Ã' | 'Ä' | 'Å' => 'A',
                    'ê' | 'è' | 'é' | 'ë' => 'e',
                    'Ê' | 'È' | 'É' | 'Ë' => 'E',
                    'î' | 'ì' | 'í' | 'ï' => 'i',
                    'Î' | 'Ì' | 'Í' | 'Ï' => 'I',
                    'ô' | 'ò' | 'ó' | 'õ' => 'o',
                    'Ô' | 'Ò' | 'Ó' | 'Õ' => 'O',
                    'û' | 'ù' | 'ú' => 'u',
                    'Û' | 'Ù' | 'Ú' => 'U',
                    other => other,
                };
                out.push(mapped);
            }
            out
        }
    }
}

/// Collapses horizontal spaces/tabs per line, trims line ends, and limits blank lines to 1 (`\n\n`).
fn clean_whitespace(input: &str) -> String {
    let normalized_newlines = input.replace("\r\n", "\n");
    let mut lines: Vec<String> = Vec::new();
    let mut empty_run = 0usize;

    for line in normalized_newlines.lines() {
        let collapsed = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            empty_run += 1;
            if empty_run <= 1 && !lines.is_empty() {
                lines.push(String::new());
            }
        } else {
            empty_run = 0;
            lines.push(collapsed);
        }
    }

    while lines.last().is_some_and(|line| line.is_empty()) {
        lines.pop();
    }

    lines.join("\n")
}

/// Minimal cleanup used when normalization is disabled: normalizes CRLF, collapses >2 consecutive
/// newlines left behind by stripped elements/page markers, and trims outer blank lines without
/// altering internal indentation or casing.
fn tidy_unnormalized(input: &str) -> String {
    let normalized = input.replace("\r\n", "\n");
    let mut out = String::with_capacity(normalized.len());
    let mut newline_run = 0usize;

    for ch in normalized.chars() {
        if ch == '\n' {
            newline_run += 1;
            if newline_run <= 2 {
                out.push('\n');
            }
        } else {
            newline_run = 0;
            out.push(ch);
        }
    }

    out.trim().to_string()
}
