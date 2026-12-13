use std::collections::BTreeMap;
use std::ops::Range;

use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag, TagEnd};

use crate::error::{Md2RagError, Result};

/// A Markdown heading detected outside code blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHeading {
    /// Heading depth from 1 (`#`) to 6 (`######`).
    pub level: u8,
    /// Plain-text heading title with inline Markdown syntax removed.
    pub title: String,
    /// Byte span of the heading block inside [`ParsedDocument::body`].
    pub span: Range<usize>,
}

/// An inline `<!-- page: N -->` marker detected outside code blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageMarker {
    /// Positive page number `N`.
    pub page: u32,
    /// Byte span of the HTML comment inside [`ParsedDocument::body`].
    pub span_start: usize,
    pub span_end: usize,
}

/// Structural parse result for a single Markdown document.
#[derive(Debug, Clone)]
pub struct ParsedDocument<'a> {
    /// Parsed YAML frontmatter mapping (empty if absent).
    pub frontmatter: BTreeMap<String, serde_json::Value>,
    /// Whether a YAML frontmatter block was present at the top of the document.
    pub has_frontmatter: bool,
    /// Document body slice after any stripped frontmatter block.
    pub body: &'a str,
    /// All Markdown headings detected in document order.
    pub headings: Vec<ParsedHeading>,
    /// All inline `<!-- page: N -->` markers detected in document order.
    pub page_markers: Vec<PageMarker>,
}

/// Returns the shared `pulldown-cmark` parser options used across parsing and transformation.
pub(crate) fn markdown_options() -> Options {
    Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS
}

/// Parses YAML frontmatter (if present) and Markdown structural elements (headings & page markers).
pub fn parse_document(raw: &str) -> Result<ParsedDocument<'_>> {
    let input = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let (frontmatter, has_frontmatter, body) = extract_frontmatter(input)?;
    let (headings, page_markers) = scan_body(body);

    Ok(ParsedDocument {
        frontmatter,
        has_frontmatter,
        body,
        headings,
        page_markers,
    })
}

/// Extracts optional YAML frontmatter delimited by a leading `---` line and a closing `---`
/// or `...` (YAML 1.2 / Pandoc document-end) line.
///
/// Fails closed with [`Md2RagError::Parse`] if the YAML is malformed or does not evaluate
/// to a key-value mapping.
fn extract_frontmatter(input: &str) -> Result<(BTreeMap<String, serde_json::Value>, bool, &str)> {
    let after_open = if let Some(rest) = input.strip_prefix("---\n") {
        rest
    } else if let Some(rest) = input.strip_prefix("---\r\n") {
        rest
    } else {
        return Ok((BTreeMap::new(), false, input));
    };

    let mut offset = 0usize;
    let mut closing: Option<(usize, usize)> = None;

    for segment in after_open.split_inclusive('\n') {
        let line = segment.trim_end_matches('\n').trim_end_matches('\r');
        if line == "---" || line == "..." {
            closing = Some((offset, offset + segment.len()));
            break;
        }
        offset += segment.len();
    }

    let Some((yaml_end, body_start)) = closing else {
        // No closing delimiter: treat leading `---` as a normal Markdown thematic break.
        return Ok((BTreeMap::new(), false, input));
    };

    let yaml_slice = &after_open[..yaml_end];
    let body = &after_open[body_start..];

    if yaml_slice.trim().is_empty() {
        return Ok((BTreeMap::new(), true, body));
    }

    let parsed: serde_json::Value = serde_yaml_ng::from_str(yaml_slice)
        .map_err(|err| Md2RagError::Parse(format!("malformed YAML frontmatter: {err}")))?;

    match parsed {
        serde_json::Value::Object(map) => {
            let ordered = map.into_iter().collect::<BTreeMap<_, _>>();
            Ok((ordered, true, body))
        }
        _ => Err(Md2RagError::Parse(
            "YAML frontmatter must be a key-value mapping".to_string(),
        )),
    }
}

fn scan_body(body: &str) -> (Vec<ParsedHeading>, Vec<PageMarker>) {
    let mut headings = Vec::new();
    let mut page_markers = Vec::new();

    let mut container_depth: usize = 0;
    let mut active_heading: Option<(u8, usize, String)> = None;

    for (event, range) in Parser::new_ext(body, markdown_options()).into_offset_iter() {
        match event {
            Event::Start(Tag::BlockQuote(_)) | Event::Start(Tag::Item) => {
                container_depth += 1;
            }
            Event::End(TagEnd::BlockQuote(_)) | Event::End(TagEnd::Item) => {
                container_depth = container_depth.saturating_sub(1);
            }
            Event::Start(Tag::Heading { level, .. }) if container_depth == 0 => {
                active_heading = Some((heading_level_to_u8(level), range.start, String::new()));
            }
            Event::End(TagEnd::Heading(_)) if container_depth == 0 => {
                if let Some((level, start, title)) = active_heading.take() {
                    headings.push(ParsedHeading {
                        level,
                        title: collapse_heading_title(&title),
                        span: start..range.end,
                    });
                }
            }
            Event::Text(text) | Event::Code(text) => {
                if let Some((_, _, ref mut buf)) = active_heading {
                    buf.push_str(&text);
                }
            }
            Event::SoftBreak | Event::HardBreak => {
                if let Some((_, _, ref mut buf)) = active_heading {
                    buf.push(' ');
                }
            }
            Event::Html(html) | Event::InlineHtml(html) => {
                extract_page_markers_from_html(&html, range.start, &mut page_markers);
            }
            _ => {}
        }
    }

    (headings, page_markers)
}

fn heading_level_to_u8(level: HeadingLevel) -> u8 {
    match level {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}

fn collapse_heading_title(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Scans an HTML event slice for all `<!-- page: N -->` comments and records their byte spans.
pub(crate) fn extract_page_markers_from_html(
    html: &str,
    base_offset: usize,
    out: &mut Vec<PageMarker>,
) {
    let mut cursor = 0usize;
    while let Some(rel_start) = html[cursor..].find("<!--") {
        let start = cursor + rel_start;
        let after_open = start + 4;
        let Some(rel_end) = html[after_open..].find("-->") else {
            break;
        };
        let inner = &html[after_open..after_open + rel_end];
        let end = after_open + rel_end + 3;
        if let Some(page) = parse_page_comment(inner) {
            out.push(PageMarker {
                page,
                span_start: base_offset + start,
                span_end: base_offset + end,
            });
        }
        cursor = end;
    }
}

/// Parses the interior of an HTML comment (`page: N`, case-insensitive, positive integer `N`).
pub(crate) fn parse_page_comment(inner: &str) -> Option<u32> {
    let trimmed = inner.trim();
    if trimmed.len() < 5 {
        return None;
    }
    let prefix = trimmed.get(..4)?;
    if !prefix.eq_ignore_ascii_case("page") {
        return None;
    }
    let rest = trimmed[4..].trim_start();
    let after_colon = rest.strip_prefix(':')?.trim();
    if after_colon.is_empty() || !after_colon.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let page = after_colon.parse::<u32>().ok()?;
    (page > 0).then_some(page)
}
