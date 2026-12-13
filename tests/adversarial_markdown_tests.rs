use std::fs;

use md2rag::{
    chunk_inputs, chunk_markdown, discover_inputs, measure_size, parse_document, read_chunks,
    read_embedded_chunks, transform_markdown, Config, ElementPolicy, Md2RagError, SizeUnit,
    TokenizerKind, TransformConfig,
};
use tempfile::TempDir;

// ============================================================================
// Fix 1 (Red -> Green): Headings nested inside blockquotes & list items
// ============================================================================

#[test]
fn fix1_blockquote_and_list_nested_headings_do_not_split_sections() {
    let md = "\
# Real H1

Normal para.

> ## Quoted Heading
> Quoted body line.
>
> > ### Deeply Quoted Heading
> > Deep body.

- ## Unordered List Heading
  List body line.
  - ### Nested List Heading
    Nested item text.

1. #### Ordered List Heading
   Ordered body.
   > ##### Quote Inside List Heading
   > Quoted inside list.

After quote.
";

    let parsed = parse_document(md).expect("parse should succeed");
    assert_eq!(
        parsed.headings.len(),
        1,
        "only top-level headings should be recorded, got: {:?}",
        parsed.headings
    );
    assert_eq!(parsed.headings[0].title, "Real H1");

    let chunks = chunk_markdown(md, "quoted.md", &Config::default()).expect("chunk should succeed");
    assert_eq!(chunks.len(), 1, "nested headings must not split sections");
    assert_eq!(chunks[0].metadata.heading_path, vec!["Real H1"]);
    assert!(chunks[0].text.contains("> ## Quoted Heading"));
    assert!(chunks[0].text.contains("> Quoted body line."));
    assert!(chunks[0].text.contains("> > ### Deeply Quoted Heading"));
    assert!(chunks[0].text.contains("- ## Unordered List Heading"));
    assert!(chunks[0].text.contains("1. #### Ordered List Heading"));
    assert!(chunks[0].text.contains("After quote."));
    // Ensure no dangling `>` fragment was left at the end of an erroneously split chunk.
    assert!(!chunks[0].text.trim_end().ends_with('>'));
}

#[test]
fn fix1_top_level_heading_after_blockquote_and_list_still_splits_normally() {
    let md = "\
# Section One

> ## Quoted Subheading
> Still inside Section One.

- ## List Subheading
  Still inside Section One.

## Real Section Two

Body of Section Two.
";

    let chunks = chunk_markdown(md, "mix.md", &Config::default()).unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].metadata.heading_path, vec!["Section One"]);
    assert!(chunks[0].text.contains("> ## Quoted Subheading"));
    assert!(chunks[0].text.contains("- ## List Subheading"));
    assert_eq!(
        chunks[1].metadata.heading_path,
        vec!["Section One", "Real Section Two"]
    );
    assert!(chunks[1].text.contains("Body of Section Two."));
}

// ============================================================================
// Fix 2 (Red -> Green): <script>, <style>, <noscript> under --html flatten
// ============================================================================

#[test]
fn fix2_html_flatten_strips_script_style_and_noscript_bodies() {
    let md = "\
# Page

<style>body { color: red; }</style>
<script>alert('xss');</script>
<noscript>Enable JavaScript</noscript>
<STYLE type=\"text/css\">
.hidden {
    display: none;
}

/* blank line inside style block */
.other { color: blue; }
</STYLE>
<SCRIPT src=\"evil.js\" async>
console.log('multiline');
if (a < b && c > d) { alert(1); }
</SCRIPT>
<NOSCRIPT class=\"warn\">
Fallback notice
</NOSCRIPT>
<div><style>.inline-div { opacity: 0; }</style><p>Visible <b>text</b> &amp; &nbsp; &#x1F600; &mdash; end.</p></div>
";

    let mut cfg = Config::default();
    cfg.transform.html = ElementPolicy::Flatten;

    let chunks = chunk_markdown(md, "page.md", &cfg).expect("chunk should succeed");
    assert_eq!(chunks.len(), 1);
    let text = &chunks[0].text;

    for forbidden in [
        "color: red",
        "alert(",
        "Enable JavaScript",
        "display: none",
        "color: blue",
        "multiline",
        "Fallback notice",
        "opacity: 0",
    ] {
        assert!(
            !text.contains(forbidden),
            "forbidden hidden HTML body {forbidden:?} leaked into: {text:?}"
        );
    }

    assert!(
        text.contains("Visible text &"),
        "visible HTML text &amp; missing: {text:?}"
    );
    assert!(
        text.contains("😀 — end."),
        "decoded entities &#x1F600; &mdash; missing: {text:?}"
    );
    assert!(
        !text.contains('\u{00a0}'),
        "&nbsp; should decode to ASCII space: {text:?}"
    );
}

#[test]
fn fix2_html_flatten_handles_inline_self_closing_and_unclosed_hidden_tags_gracefully() {
    let cfg = TransformConfig {
        html: ElementPolicy::Flatten,
        ..TransformConfig::default()
    };

    // Inline <script> and <noscript> inside a paragraph.
    let inline = "Before <script>evil()</script> middle <noscript>hidden</noscript> after.";
    let out_inline = transform_markdown(inline, &cfg);
    assert!(!out_inline.contains("evil"));
    assert!(!out_inline.contains("hidden"));
    assert!(out_inline.contains("Before"));
    assert!(out_inline.contains("middle"));
    assert!(out_inline.contains("after."));

    // Self-closing <script src="a.js" /> must NOT swallow subsequent visible HTML text.
    let self_closing = "<div><script src=\"a.js\" /><p>Still visible</p></div>";
    let out_self = transform_markdown(self_closing, &cfg);
    assert!(
        out_self.contains("Still visible"),
        "self-closing script swallowed following text: {out_self:?}"
    );

    // Unclosed <script> / <style> / <noscript> (with multibyte UTF-8 inside!) must never panic.
    let unclosed_block = "<script>const emoji = '😀🔥'; alert('unclosed');";
    let out_unclosed = transform_markdown(unclosed_block, &cfg);
    assert!(!out_unclosed.contains("alert"));
    assert!(!out_unclosed.contains("emoji"));

    let unclosed_inline = "Keep this <noscript>drop this 😀\n\nNext paragraph survives.";
    let out_unclosed_inline = transform_markdown(unclosed_inline, &cfg);
    assert!(out_unclosed_inline.contains("Keep this"));
    assert!(!out_unclosed_inline.contains("drop this"));
    assert!(out_unclosed_inline.contains("Next paragraph survives."));
}

// ============================================================================
// Setext Headings
// ============================================================================

#[test]
fn setext_headings_include_heading_toggle_and_empty_container_skipping() {
    let md = "\
Top Title
=========

Sub Section
-----------

Actual paragraph content under Sub Section.
";

    // include_heading_in_text = true, filter_empty = true:
    // Empty Setext H1 container is skipped, child H2 retains full heading_path.
    let mut cfg = Config::default();
    cfg.chunk.include_heading_in_text = true;
    cfg.chunk.filter_empty = true;

    let chunks_with_heading = chunk_markdown(md, "setext.md", &cfg).unwrap();
    assert_eq!(chunks_with_heading.len(), 1);
    assert_eq!(
        chunks_with_heading[0].metadata.heading_path,
        vec!["Top Title", "Sub Section"]
    );
    assert!(chunks_with_heading[0].text.contains("Sub Section"));
    assert!(chunks_with_heading[0]
        .text
        .contains("Actual paragraph content"));

    // include_heading_in_text = false, filter_empty = true:
    cfg.chunk.include_heading_in_text = false;
    let chunks_without_heading = chunk_markdown(md, "setext.md", &cfg).unwrap();
    assert_eq!(chunks_without_heading.len(), 1);
    assert_eq!(
        chunks_without_heading[0].metadata.heading_path,
        vec!["Top Title", "Sub Section"]
    );
    assert_eq!(
        chunks_without_heading[0].text,
        "Actual paragraph content under Sub Section."
    );
}

// ============================================================================
// All 9 Policy Combinations: (links x images) on nested badges & GFM tables
// ============================================================================

#[test]
fn all_nine_link_and_image_policy_combinations_on_nested_badges_and_tables() {
    let policies = [
        ElementPolicy::Keep,
        ElementPolicy::Flatten,
        ElementPolicy::Strip,
    ];
    let badge_md = "Status: [![Build Passing](https://img/b.svg)](https://ci.example) ok.";
    let table_md = "\
| Col | Badge |
| --- | --- |
| Row1 | [![Build Passing](https://img/b.svg)](https://ci.example) |
";

    for &links in &policies {
        for &images in &policies {
            let mut cfg = TransformConfig {
                links,
                images,
                tables: ElementPolicy::Keep,
                ..TransformConfig::default()
            };

            let out = transform_markdown(badge_md, &cfg);
            match (links, images) {
                (ElementPolicy::Keep, ElementPolicy::Keep) => {
                    assert!(out.contains("![Build Passing](https://img/b.svg)"));
                    assert!(out.contains("https://ci.example"));
                }
                (ElementPolicy::Keep, ElementPolicy::Flatten) => {
                    assert!(out.contains("[Build Passing](https://ci.example)"));
                    assert!(!out.contains("img/b.svg"));
                }
                (ElementPolicy::Keep, ElementPolicy::Strip) => {
                    assert!(out.contains("[](https://ci.example)"));
                    assert!(!out.contains("Build Passing"));
                    assert!(!out.contains("img/b.svg"));
                }
                (ElementPolicy::Flatten, ElementPolicy::Keep) => {
                    assert!(out.contains("Build Passing"));
                    assert!(!out.contains("ci.example"));
                }
                (ElementPolicy::Flatten, ElementPolicy::Flatten) => {
                    assert_eq!(out, "Status: Build Passing ok.");
                }
                (ElementPolicy::Flatten, ElementPolicy::Strip) => {
                    assert!(!out.contains("Build Passing"));
                    assert!(!out.contains("ci.example"));
                    assert!(!out.contains("img/b.svg"));
                    assert!(out.contains("Status:"));
                    assert!(out.contains("ok."));
                }
                (ElementPolicy::Strip, _) => {
                    assert!(!out.contains("Build Passing"));
                    assert!(!out.contains("ci.example"));
                    assert!(!out.contains("img/b.svg"));
                    assert!(out.contains("Status:"));
                    assert!(out.contains("ok."));
                }
            }

            // Now verify inside GFM table cells under BOTH tables=Keep and tables=Flatten.
            let table_keep = transform_markdown(table_md, &cfg);
            assert!(table_keep.contains("Row1"));

            cfg.tables = ElementPolicy::Flatten;
            let table_flat = transform_markdown(table_md, &cfg);
            assert!(table_flat.contains("Col Badge"));
            assert!(table_flat.contains("Row1"));
            assert!(!table_flat.contains("ci.example"));
            assert!(!table_flat.contains("img/b.svg"));
            if links == ElementPolicy::Strip || images == ElementPolicy::Strip {
                assert!(
                    !table_flat.contains("Build Passing"),
                    "links={links}, images={images} should strip badge alt in flattened table: {table_flat:?}"
                );
            } else {
                assert!(
                    table_flat.contains("Build Passing"),
                    "links={links}, images={images} should keep badge alt in flattened table: {table_flat:?}"
                );
            }
        }
    }
}

// ============================================================================
// HTML Entity & Comment Edge Cases
// ============================================================================

#[test]
fn html_entity_and_comment_edge_cases() {
    let cfg = TransformConfig {
        html: ElementPolicy::Flatten,
        ..TransformConfig::default()
    };

    let raw = "\
<div>
<!-- comment with -- double dash inside -->
Invalid: &notanentity; &#0; &#xD800; &#x; &#99999999; lone &amp and &.
Valid: &#65; &#x42; &#X43; &#x1F600; &copy; &reg; &trade; &hellip; &laquo;Hi&raquo; &lsquo;a&rsquo; &ldquo;b&rdquo;.
</div>
";
    let out = transform_markdown(raw, &cfg);
    assert!(!out.contains("double dash"));
    assert!(out.contains("&notanentity;"));
    assert!(out.contains("&#0;"));
    assert!(out.contains("&#xD800;"));
    assert!(out.contains("&#x;"));
    assert!(out.contains("&#99999999;"));
    assert!(out.contains("lone &amp and &."));
    assert!(out.contains("Valid: A B C 😀 © ® ™ … «Hi» ‘a’ “b”."));
}

// ============================================================================
// Frontmatter Torture
// ============================================================================

#[test]
fn frontmatter_torture_delimiters_empty_crlf_bom_and_fail_closed() {
    // 1. `---` and `...` inside YAML quoted values must NOT prematurely close frontmatter.
    let quoted_delims = "\
---
title: \"Intro --- Part ... One\"
note: 'line with --- inside'
---
# Heading

Body text.
";
    let parsed = parse_document(quoted_delims).unwrap();
    assert!(parsed.has_frontmatter);
    assert_eq!(
        parsed.frontmatter.get("title").and_then(|v| v.as_str()),
        Some("Intro --- Part ... One")
    );
    assert_eq!(parsed.headings.len(), 1);

    // 2. Empty frontmatter closed by `---` and by `...`.
    let empty_dash = "---\n---\n# H1\n\nBody.\n";
    let p_dash = parse_document(empty_dash).unwrap();
    assert!(p_dash.has_frontmatter);
    assert!(p_dash.frontmatter.is_empty());
    assert_eq!(p_dash.headings[0].title, "H1");

    let empty_dots = "---\n...\n# H1\n\nBody.\n";
    let p_dots = parse_document(empty_dots).unwrap();
    assert!(p_dots.has_frontmatter);
    assert!(p_dots.frontmatter.is_empty());
    assert_eq!(p_dots.headings[0].title, "H1");

    // 3. CRLF frontmatter + UTF-8 BOM before frontmatter.
    let bom_crlf =
        "\u{feff}---\r\ntitle: BOM CRLF\r\nauthor: Ada\r\n---\r\n# Start\r\n\r\nHello.\r\n";
    let p_bom = parse_document(bom_crlf).unwrap();
    assert!(p_bom.has_frontmatter);
    assert_eq!(
        p_bom.frontmatter.get("title").and_then(|v| v.as_str()),
        Some("BOM CRLF")
    );
    assert_eq!(p_bom.headings[0].title, "Start");

    // 4. Leading `---` without closing delimiter treated as normal Markdown thematic break.
    let unclosed = "---\n\n# After Thematic Break\n\nContent here.\n";
    let p_unclosed = parse_document(unclosed).unwrap();
    assert!(!p_unclosed.has_frontmatter);
    assert_eq!(p_unclosed.headings.len(), 1);
    assert_eq!(p_unclosed.headings[0].title, "After Thematic Break");

    // 5. Non-mapping roots fail closed with Md2RagError::Parse.
    for bad in [
        "---\n- item1\n- item2\n---\n# H1\n",
        "---\n\"just a scalar string\"\n---\n# H1\n",
        "---\n42\n---\n# H1\n",
    ] {
        let err = parse_document(bad).unwrap_err();
        assert!(
            matches!(err, Md2RagError::Parse(_)),
            "expected Parse error for non-mapping frontmatter {bad:?}, got: {err:?}"
        );
    }
}

// ============================================================================
// Page Marker Edge Cases
// ============================================================================

#[test]
fn page_marker_edge_cases_invalid_case_insensitive_multi_transition_and_code_blocks() {
    let md = "\
<!-- page: 0 -->
<!-- page: -5 -->
<!-- page: 99999999999999999 -->
<!-- PAGE : 42 -->
# Long Chapter

First paragraph on page forty two with enough words to fill an entire bounded chunk cleanly.

~~~markdown
<!-- page: 99 -->
~~~

    <!-- page: 100 -->

<!-- page: 43 -->
Second paragraph on page forty three with enough words to land in a subsequent bounded chunk.

<!-- page: 44 -->
Third paragraph on page forty four with enough words to land in the final bounded chunk.
";

    let parsed = parse_document(md).unwrap();
    let pages: Vec<u32> = parsed.page_markers.iter().map(|m| m.page).collect();
    assert_eq!(
        pages,
        vec![42, 43, 44],
        "invalid markers and code-block markers must be ignored"
    );

    let mut cfg = Config::default();
    cfg.chunk.size_unit = SizeUnit::Chars;
    cfg.chunk.max_size = Some(120);
    cfg.chunk.overlap = 0;

    let chunks = chunk_markdown(md, "pages.md", &cfg).unwrap();
    assert!(
        chunks.len() >= 3,
        "expected >= 3 sub-chunks, got {}",
        chunks.len()
    );
    let chunk_pages: Vec<Option<u32>> = chunks.iter().map(|c| c.metadata.page_number).collect();
    assert_eq!(chunk_pages.first().copied(), Some(Some(42)));
    assert!(chunk_pages.contains(&Some(43)));
    assert_eq!(chunk_pages.last().copied(), Some(Some(44)));
    assert!(!chunk_pages.contains(&Some(99)));
    assert!(!chunk_pages.contains(&Some(100)));
}

// ============================================================================
// Reference Link Edge Cases
// ============================================================================

#[test]
fn reference_link_case_insensitive_unused_multiline_and_toml_code_block() {
    let md = "\
# Docs

Visit [My Site][SITE] for details.

```toml
[dependencies]
serde = \"1.0\"
```

[site]: https://example.com
    \"Multi-line Title\"
[unused]: https://unused.example
";

    // links = Flatten: resolves case-insensitively, strips used & unused refdefs, preserves [dependencies] in toml fence.
    let cfg_flat = TransformConfig {
        links: ElementPolicy::Flatten,
        ..TransformConfig::default()
    };
    let out_flat = transform_markdown(md, &cfg_flat);
    assert!(out_flat.contains("Visit My Site for details."));
    assert!(out_flat.contains("[dependencies]"));
    assert!(!out_flat.contains("https://example.com"));
    assert!(!out_flat.contains("https://unused.example"));
    assert!(!out_flat.contains("Multi-line Title"));

    // links = Keep: preserves both used & unused reference definitions.
    let cfg_keep = TransformConfig {
        links: ElementPolicy::Keep,
        ..TransformConfig::default()
    };
    let out_keep = transform_markdown(md, &cfg_keep);
    assert!(out_keep.contains("[site]: https://example.com"));
    assert!(out_keep.contains("[unused]: https://unused.example"));
    assert!(out_keep.contains("[dependencies]"));
}

// ============================================================================
// Oversized Code Blocks
// ============================================================================

#[test]
fn oversized_code_blocks_split_cleanly_within_max_size() {
    let mut code = String::from("# Code Section\n\n```rust\n");
    for i in 0..40 {
        code.push_str(&format!(
            "let variable_{i:02} = compute_deterministic_value({i}, \"payload_segment_{i:02}\");\n"
        ));
    }
    code.push_str("```\n");

    for &(unit, max_size, overlap) in &[
        (SizeUnit::Tokens, 32usize, 6usize),
        (SizeUnit::Chars, 120usize, 20usize),
    ] {
        let mut cfg = Config::default();
        cfg.chunk.size_unit = unit;
        cfg.chunk.max_size = Some(max_size);
        cfg.chunk.overlap = overlap;
        cfg.chunk.tokenizer = TokenizerKind::Cl100kBase;

        let chunks = chunk_markdown(&code, "big_code.md", &cfg).unwrap();
        assert!(
            chunks.len() > 5,
            "oversized code block should split into multiple chunks"
        );
        for chunk in &chunks {
            let size = measure_size(&chunk.text, unit, cfg.chunk.tokenizer).unwrap();
            assert!(
                size <= max_size,
                "code sub-chunk exceeded max_size={max_size} ({unit}): got {size}"
            );
        }
    }
}

// ============================================================================
// Filesystem & Serialization Edge Cases
// ============================================================================

#[test]
fn filesystem_invalid_utf8_empty_files_turkish_paths_and_corrupt_jsonl() {
    let dir = TempDir::new().unwrap();

    // 1. Invalid UTF-8 binary .md file fails closed naming the file.
    let bad_utf8_path = dir.path().join("corrupt_binary.md");
    fs::write(&bad_utf8_path, [0xff, 0xfe, 0xfd, b'#', b' ', 0x80]).unwrap();
    let err = chunk_inputs(
        &[bad_utf8_path.to_string_lossy().into_owned()],
        &Config::default(),
    )
    .unwrap_err();
    assert!(matches!(err, Md2RagError::Parse(_)));
    assert!(
        err.to_string().contains("corrupt_binary.md"),
        "error should name failing file: {err}"
    );

    // 2. 0-byte and whitespace-only .md files produce 0 chunks cleanly.
    let empty_path = dir.path().join("empty.md");
    let ws_path = dir.path().join("whitespace.md");
    fs::write(&empty_path, "").unwrap();
    fs::write(&ws_path, "   \n\t\r\n  \n").unwrap();
    let empty_chunks = chunk_inputs(
        &[
            empty_path.to_string_lossy().into_owned(),
            ws_path.to_string_lossy().into_owned(),
        ],
        &Config::default(),
    )
    .unwrap();
    assert!(empty_chunks.is_empty());

    // 3. Filenames with spaces and Turkish characters discovered and processed cleanly.
    let tr_dir = dir.path().join("kitaplar").join("1. Bölüm");
    fs::create_dir_all(&tr_dir).unwrap();
    let tr_file = tr_dir.join("örnek dosya.md");
    fs::write(&tr_file, "# Giriş\n\nTürkçe dosya yolu testi.\n").unwrap();

    let discovered =
        discover_inputs(&[dir.path().join("kitaplar").to_string_lossy().into_owned()]).unwrap();
    assert_eq!(discovered.len(), 1);
    assert!(discovered[0].display_source().contains("örnek dosya.md"));

    let tr_chunks = chunk_inputs(
        &[dir.path().join("kitaplar").to_string_lossy().into_owned()],
        &Config::default(),
    )
    .unwrap();
    assert_eq!(tr_chunks.len(), 1);
    assert_eq!(tr_chunks[0].metadata.heading_path, vec!["Giriş"]);

    // 4. Corrupt / truncated JSONL in read_chunks and read_embedded_chunks reports exact line number.
    let valid_chunk_json = serde_json::to_string(&tr_chunks[0]).unwrap();
    let bad_jsonl_path = dir.path().join("broken.jsonl");
    fs::write(
        &bad_jsonl_path,
        format!("{valid_chunk_json}\n{valid_chunk_json}\n{{\"id\": \"truncated"),
    )
    .unwrap();

    let chunk_err = read_chunks(Some(&bad_jsonl_path)).unwrap_err();
    assert!(matches!(chunk_err, Md2RagError::Serialization(_)));
    assert!(
        chunk_err.to_string().contains("line 3"),
        "expected exact line number 'line 3' in read_chunks error: {chunk_err}"
    );

    let embedded_err = read_embedded_chunks(Some(&bad_jsonl_path)).unwrap_err();
    assert!(matches!(embedded_err, Md2RagError::Serialization(_)));
    assert!(
        embedded_err.to_string().contains("line 1"),
        "expected exact line number 'line 1' in read_embedded_chunks error: {embedded_err}"
    );
}
