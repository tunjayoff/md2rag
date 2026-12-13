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
/// Applies element policies (`code_blocks`, `tables`, `links`, `images`), strips inline
/// `<!-- page: N -->` directives, and runs optional normalization when `config.normalize.enabled`
/// is true. Context template wrapping is applied separately via [`render_context_template`] after
/// sub-chunking so each sub-chunk gets its own contextual header.
pub fn transform_markdown(raw_md: &str, config: &TransformConfig) -> String {
    let after_policies = apply_element_policies(raw_md, config);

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

/// Rewrites `code_blocks`, `tables`, `links`, `images`, and `<!-- page: N -->` markers
/// using `pulldown-cmark` byte offsets.
fn apply_element_policies(raw_md: &str, config: &TransformConfig) -> String {
    let mut replacements: Vec<SpanReplacement> = Vec::new();
    let mut active: Option<CaptureMode> = None;

    for (event, range) in Parser::new_ext(raw_md, markdown_options()).into_offset_iter() {
        if let Some(ref mut mode) = active {
            match mode {
                CaptureMode::Strip { kind, start } => {
                    if is_matching_end(&event, *kind) {
                        replacements.push(SpanReplacement {
                            span: *start..range.end,
                            replacement: String::new(),
                        });
                        active = None;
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
                        current_cell.push_str(&text);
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
                                buf.push_str(&text);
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
            Event::Html(html) | Event::InlineHtml(html) => {
                let mut markers = Vec::new();
                extract_page_markers_from_html(&html, range.start, &mut markers);
                for marker in markers {
                    replacements.push(SpanReplacement {
                        span: marker.span_start..marker.span_end,
                        replacement: String::new(),
                    });
                }
            }
            _ => {}
        }
    }

    // Defensive close if input ended abruptly without a closing event.
    if let Some(mode) = active {
        let _ = mode.kind();
    }

    apply_span_replacements(raw_md, replacements)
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

fn apply_span_replacements(source: &str, mut replacements: Vec<SpanReplacement>) -> String {
    if replacements.is_empty() {
        return source.to_string();
    }
    replacements.sort_by_key(|r| (r.span.start, r.span.end));

    let mut out = String::with_capacity(source.len());
    let mut cursor = 0usize;

    for rep in replacements {
        if rep.span.start < cursor || rep.span.end > source.len() || rep.span.start > rep.span.end {
            continue;
        }
        out.push_str(&source[cursor..rep.span.start]);
        out.push_str(&rep.replacement);
        cursor = rep.span.end;
    }

    out.push_str(&source[cursor..]);
    out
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
