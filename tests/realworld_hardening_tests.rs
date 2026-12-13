use std::collections::HashSet;

use assert_cmd::Command;
use md2rag::{
    chunk_inputs, chunk_markdown, deterministic_chunk_id, deterministic_chunk_id_with_occurrence,
    inspect_inputs, parse_document, transform_markdown, Chunk, Config, ConfigOverrides,
    ElementPolicy, Md2RagError, TransformConfig,
};
use tempfile::TempDir;

fn md2rag_cmd() -> Command {
    Command::cargo_bin("md2rag").expect("binary md2rag should build")
}

// ---------------------------------------------------------------------------
// Finding 1: Pandoc / YAML 1.2 `...` frontmatter + filename in parse errors
// ---------------------------------------------------------------------------

#[test]
fn finding1_pandoc_dot_closed_yaml_frontmatter_parses_cleanly() {
    let md = "\
---
title: CommonMark Spec
author: John MacFarlane
version: '0.31.2'
date: '2024-01-28'
license: '[CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)'
...

# Introduction

Some introductory prose.

---

## Horizontal Rule Later

Body after thematic break.
";
    let doc = parse_document(md).expect("YAML 1.2 `...` frontmatter must parse cleanly");
    assert!(doc.has_frontmatter);
    assert_eq!(
        doc.frontmatter["title"],
        serde_json::json!("CommonMark Spec")
    );
    assert_eq!(
        doc.frontmatter["author"],
        serde_json::json!("John MacFarlane")
    );
    assert_eq!(doc.frontmatter["version"], serde_json::json!("0.31.2"));
    assert_eq!(doc.headings.len(), 2);
    assert_eq!(doc.headings[0].title, "Introduction");
    assert_eq!(doc.headings[1].title, "Horizontal Rule Later");

    // Also test CRLF variant with `...`
    let crlf_md = "---\r\ntitle: CRLF Spec\r\n...\r\n# Heading\r\nBody.\r\n";
    let crlf_doc = parse_document(crlf_md).expect("CRLF `...` frontmatter must parse cleanly");
    assert!(crlf_doc.has_frontmatter);
    assert_eq!(
        crlf_doc.frontmatter["title"],
        serde_json::json!("CRLF Spec")
    );
}

#[test]
fn finding1_multi_file_parse_errors_include_failing_source_path() {
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join("good.md"), "# Good\nAll fine.\n").unwrap();
    std::fs::write(
        dir.path().join("broken_spec.md"),
        "---\ntitle: [unclosed\n---\n# Broken\nBody.\n",
    )
    .unwrap();

    let spec = vec![dir.path().to_string_lossy().to_string()];
    let cfg = Config::default();

    let chunk_err = chunk_inputs(&spec, &cfg).expect_err("malformed file must fail chunk_inputs");
    match chunk_err {
        Md2RagError::Parse(msg) => {
            assert!(
                msg.contains("broken_spec.md"),
                "chunk_inputs parse error must include failing filename, got: {msg}"
            );
        }
        other => panic!("expected Md2RagError::Parse, got: {other:?}"),
    }

    let inspect_err =
        inspect_inputs(&spec, &cfg).expect_err("malformed file must fail inspect_inputs");
    match inspect_err {
        Md2RagError::Parse(msg) => {
            assert!(
                msg.contains("broken_spec.md"),
                "inspect_inputs parse error must include failing filename, got: {msg}"
            );
        }
        other => panic!("expected Md2RagError::Parse, got: {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Finding 2: Duplicate sibling headings produce distinct deterministic IDs
// ---------------------------------------------------------------------------

#[test]
fn finding2_duplicate_sibling_headings_produce_distinct_deterministic_ids() {
    let md = "\
# Ch 1

## Note

First note body.

## Note

Second note body.

## Note

Third note body.
";
    let cfg = Config::default();
    let chunks_run1 = chunk_markdown(md, "book.md", &cfg).expect("chunk run 1");
    let chunks_run2 = chunk_markdown(md, "book.md", &cfg).expect("chunk run 2");

    let note_chunks: Vec<&Chunk> = chunks_run1
        .iter()
        .filter(|c| c.metadata.heading_path == vec!["Ch 1", "Note"])
        .collect();
    assert_eq!(note_chunks.len(), 3, "expected 3 Note chunks");

    // All IDs must be unique (no collisions on Qdrant/SQLite PRIMARY KEY).
    let unique_ids: HashSet<&str> = note_chunks.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(
        unique_ids.len(),
        3,
        "duplicate sibling headings collided on chunk.id: {:?}",
        note_chunks.iter().map(|c| &c.id).collect::<Vec<_>>()
    );

    // First occurrence must remain byte-for-byte identical to deterministic_chunk_id.
    let expected_first =
        deterministic_chunk_id("book.md", &["Ch 1".to_string(), "Note".to_string()], 0);
    assert_eq!(note_chunks[0].id, expected_first);

    // Deterministic across runs.
    let ids_run1: Vec<&str> = chunks_run1.iter().map(|c| c.id.as_str()).collect();
    let ids_run2: Vec<&str> = chunks_run2.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids_run1, ids_run2);
}

// ---------------------------------------------------------------------------
// Finding 3: Cross-section reference-style links & link definition stripping
// ---------------------------------------------------------------------------

#[test]
fn finding3_cross_section_reference_links_and_definition_stripping() {
    let md = "\
# Tokio

[![Crates.io][crates-badge]][crates-url]

A runtime for writing reliable async apps.

## Example

See the [docs][feature-flag-docs] and [Tokio][tokio-home] or [shortcut-ref] for details.

```toml
[dependencies]
tokio = { version = \"1\", features = [\"full\"] }
```

```markdown
[code-ref]: https://must-not-be-stripped.example
```

## Getting Help

Join our [Discord][discord-url] community!

[crates-badge]: https://img.shields.io/crates/v/tokio.svg
[crates-url]: https://crates.io/crates/tokio
[feature-flag-docs]: https://docs.rs/tokio/#feature-flags
[tokio-home]:
  https://tokio.rs
  \"Tokio Website\"
[shortcut-ref]: https://example.com/shortcut
[discord-url]: https://discord.gg/tokio
";

    // Default policies: links = Flatten, images = Strip
    let cfg = Config::default();
    let chunks = chunk_markdown(md, "README.md", &cfg).expect("chunk README");

    let example = chunks
        .iter()
        .find(|c| c.metadata.heading_path == vec!["Tokio", "Example"])
        .expect("Example section");
    assert!(
        example
            .text
            .contains("See the docs and Tokio or shortcut-ref for details."),
        "cross-section reference links must flatten cleanly, got:\n{}",
        example.text
    );
    assert!(
        !example.text.contains("[feature-flag-docs]"),
        "unresolved reference label leaked: {}",
        example.text
    );
    assert!(
        example.text.contains("[dependencies]"),
        "TOML table header inside fenced code block must never be stripped: {}",
        example.text
    );
    assert!(
        example
            .text
            .contains("[code-ref]: https://must-not-be-stripped.example"),
        "link def inside fenced code block must never be stripped: {}",
        example.text
    );

    let help = chunks
        .iter()
        .find(|c| c.metadata.heading_path == vec!["Tokio", "Getting Help"])
        .expect("Getting Help section");
    assert!(
        help.text.contains("Join our Discord community!"),
        "reference link in same section must flatten cleanly: {}",
        help.text
    );

    // No link reference definitions should leak into ANY chunk when links != Keep.
    for chunk in &chunks {
        assert!(
            !chunk.text.contains("[crates-badge]:"),
            "link def leaked into chunk {:?}:\n{}",
            chunk.metadata.heading_path,
            chunk.text
        );
        assert!(
            !chunk.text.contains("[feature-flag-docs]:"),
            "link def leaked into chunk {:?}:\n{}",
            chunk.metadata.heading_path,
            chunk.text
        );
        assert!(
            !chunk.text.contains("https://tokio.rs"),
            "multiline link def leaked into chunk {:?}:\n{}",
            chunk.metadata.heading_path,
            chunk.text
        );
        assert!(
            !chunk.text.contains("Tokio Website"),
            "multiline link def title leaked into chunk {:?}:\n{}",
            chunk.metadata.heading_path,
            chunk.text
        );
    }

    // When links == Keep, link reference definitions MUST be preserved.
    let mut keep_cfg = Config::default();
    keep_cfg.transform.links = ElementPolicy::Keep;
    keep_cfg.transform.images = ElementPolicy::Keep;
    let kept_chunks = chunk_markdown(md, "README.md", &keep_cfg).expect("chunk keep");
    let kept_help = kept_chunks
        .iter()
        .find(|c| c.metadata.heading_path == vec!["Tokio", "Getting Help"])
        .expect("Getting Help section (keep)");
    assert!(
        kept_help
            .text
            .contains("[feature-flag-docs]: https://docs.rs/tokio/#feature-flags"),
        "link definitions must be preserved when links == Keep, got:\n{}",
        kept_help.text
    );
}

// ---------------------------------------------------------------------------
// Finding 4: Raw HTML policy (keep / flatten / strip) + page markers preserved
// ---------------------------------------------------------------------------

#[test]
fn finding4_html_policies_config_env_cli_and_page_markers() {
    let md = "\
<!-- page: 3 -->
# Awesome List

<div align=\"center\">
  <img src=\"logo.svg\" alt=\"Logo\" width=\"120\">
  <h2>Curated &amp; Verified</h2>
  <p>Hello <b>world</b><br>Tom &amp; Jerry&#39;s &#x41;lpha&nbsp;list</p>
  <!-- hidden html comment -->
</div>

Inline <span>alpha</span><br/>beta &amp; gamma &#66;<!-- inline comment -->.
";

    // 1. TOML config & env support for [transform].html / MD2RAG_HTML
    let cfg_keep = Config::from_toml_str("[transform]\nhtml = \"keep\"\n")
        .expect("TOML [transform].html = keep must parse");
    let cfg_flatten = Config::from_toml_str("[transform]\nhtml = \"flatten\"\n")
        .expect("TOML [transform].html = flatten must parse");
    let cfg_strip = Config::from_toml_str("[transform]\nhtml = \"strip\"\n")
        .expect("TOML [transform].html = strip must parse");

    let env_cfg = Config::load_with_env(
        None,
        std::path::Path::new("nonexistent.toml"),
        |k| (k == "MD2RAG_HTML").then(|| "flatten".to_string()),
        &ConfigOverrides::default(),
    )
    .expect("MD2RAG_HTML env var must parse");
    assert_eq!(env_cfg, cfg_flatten);

    // 2. Keep policy preserves raw HTML (except <!-- page: 3 -->)
    let kept = chunk_markdown(md, "awesome.md", &cfg_keep).expect("keep html");
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].metadata.page_number, Some(3));
    assert!(!kept[0].text.contains("<!-- page: 3 -->"));
    assert!(kept[0].text.contains("<div align=\"center\">"));
    assert!(kept[0].text.contains("<img src=\"logo.svg\""));

    // 3. Flatten policy strips tags/comments, separates block/break tags, decodes entities, keeps page marker
    let flat = chunk_markdown(md, "awesome.md", &cfg_flatten).expect("flatten html");
    assert_eq!(flat.len(), 1);
    assert_eq!(flat[0].metadata.page_number, Some(3));
    let flat_text = &flat[0].text;
    assert!(!flat_text.contains("<div"), "div tag leaked: {flat_text}");
    assert!(!flat_text.contains("<img"), "img tag leaked: {flat_text}");
    assert!(!flat_text.contains("<br"), "br tag leaked: {flat_text}");
    assert!(!flat_text.contains("<b>"), "b tag leaked: {flat_text}");
    assert!(
        !flat_text.contains("<span>"),
        "span tag leaked: {flat_text}"
    );
    assert!(
        !flat_text.contains("hidden html comment"),
        "html comment leaked: {flat_text}"
    );
    assert!(
        !flat_text.contains("inline comment"),
        "inline html comment leaked: {flat_text}"
    );
    assert!(
        flat_text.contains("Curated & Verified"),
        "entity &amp; must decode: {flat_text}"
    );
    assert!(
        flat_text.contains("Hello world"),
        "inline bold text must remain: {flat_text}"
    );
    assert!(
        flat_text.contains("Tom & Jerry's Alpha list"),
        "entities &amp;, &#39;, &#x41;, &nbsp; must decode cleanly: {flat_text}"
    );
    assert!(
        !flat_text.contains("worldTom"),
        "<br> must separate adjacent words: {flat_text}"
    );
    assert!(
        flat_text.contains("Inline alpha") && flat_text.contains("beta & gamma B."),
        "inline HTML + entities must flatten without gluing: {flat_text}"
    );
    assert!(
        !flat_text.contains("alphabeta"),
        "<br/> must separate alpha and beta: {flat_text}"
    );

    // 4. Strip policy removes HTML blocks and inline HTML tags, keeps page marker & Markdown text
    let stripped = chunk_markdown(md, "awesome.md", &cfg_strip).expect("strip html");
    assert_eq!(stripped.len(), 1);
    assert_eq!(stripped[0].metadata.page_number, Some(3));
    let strip_text = &stripped[0].text;
    assert!(
        !strip_text.contains("<div"),
        "div block leaked: {strip_text}"
    );
    assert!(
        !strip_text.contains("Curated"),
        "HTML block contents must be stripped under html=strip: {strip_text}"
    );
    assert!(
        !strip_text.contains("<span>") && !strip_text.contains("<br/>"),
        "inline HTML tags must be stripped: {strip_text}"
    );
    assert!(
        strip_text.contains("Inline alpha"),
        "Markdown text outside HTML blocks must remain: {strip_text}"
    );

    // 5. CLI `--html flatten` flag works end-to-end
    let dir = TempDir::new().unwrap();
    let doc_path = dir.path().join("readme.md");
    std::fs::write(&doc_path, md).unwrap();
    let out = md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "chunk",
            "readme.md",
            "--html",
            "flatten",
            "--format",
            "json",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let cli_chunks: Vec<Chunk> = serde_json::from_slice(&out).unwrap();
    assert_eq!(cli_chunks.len(), 1);
    assert_eq!(cli_chunks[0].metadata.page_number, Some(3));
    assert!(cli_chunks[0].text.contains("Curated & Verified"));
    assert!(!cli_chunks[0].text.contains("<div"));
}

// ---------------------------------------------------------------------------
// Finding 5: Empty container headings skipped when filter_empty = true
// ---------------------------------------------------------------------------

#[test]
fn finding5_empty_container_headings_skipped_when_filter_empty_enabled() {
    let md = "\
# Ch 1

## Note

First note body.
";

    // Default: filter_empty = true, include_heading_in_text = true
    let cfg = Config::default();
    let chunks = chunk_markdown(md, "book.md", &cfg).expect("chunk");
    assert_eq!(
        chunks.len(),
        1,
        "empty container heading '# Ch 1' must be skipped when filter_empty = true, got: {:?}",
        chunks.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
    assert_eq!(chunks[0].metadata.heading_path, vec!["Ch 1", "Note"]);
    assert_eq!(
        chunks[0].metadata.headings.get("h1").map(String::as_str),
        Some("Ch 1")
    );
    assert_eq!(
        chunks[0].metadata.headings.get("h2").map(String::as_str),
        Some("Note")
    );
    assert_eq!(chunks[0].metadata.title.as_deref(), Some("Ch 1"));

    // With filter_empty = false (--no-filter-empty): keep heading-only stub chunk
    let mut keep_empty = Config::default();
    keep_empty.chunk.filter_empty = false;
    let all_chunks = chunk_markdown(md, "book.md", &keep_empty).expect("chunk no_filter_empty");
    assert_eq!(all_chunks.len(), 2);
    assert_eq!(all_chunks[0].metadata.heading_path, vec!["Ch 1"]);
    assert_eq!(all_chunks[0].text, "# Ch 1");
    assert_eq!(all_chunks[1].metadata.heading_path, vec!["Ch 1", "Note"]);

    // Container heading whose only body is a stripped image and a page marker:
    // stub must be skipped, AND child must still inherit the page number!
    let md_marker = "\
# Part One

![banner](banner.png)
<!-- page: 7 -->

## Section A

Real content on page seven.
";
    let marker_chunks = chunk_markdown(md_marker, "book.md", &cfg).expect("chunk marker");
    assert_eq!(marker_chunks.len(), 1);
    assert_eq!(
        marker_chunks[0].metadata.heading_path,
        vec!["Part One", "Section A"]
    );
    assert_eq!(marker_chunks[0].metadata.page_number, Some(7));
}

#[test]
fn hardening_extra_edge_cases_multiline_html_occurrence_api_and_run_flag() {
    // 1. Direct deterministic_chunk_id_with_occurrence guarantees
    let path = vec!["Ch 1".to_string(), "Note".to_string()];
    assert_eq!(
        deterministic_chunk_id("doc.md", &path, 0),
        deterministic_chunk_id_with_occurrence("doc.md", &path, 0, 0)
    );
    assert_ne!(
        deterministic_chunk_id_with_occurrence("doc.md", &path, 0, 0),
        deterministic_chunk_id_with_occurrence("doc.md", &path, 1, 0)
    );

    // 2. Multi-line HTML tags, multi-line comments, HTML tables, inline code entity immunity,
    //    and embedded <!-- page: N --> inside an HTML block.
    let html_md = "\
# HTML Edge Cases

<div align=\"center\">
  <img
    src=\"https://example.com/banner.png\"
    alt=\"Banner\"
    width=\"300\"
  />
  <!--
    multi-line comment
    must not leak
  -->
  <!-- page: 9 -->
  <table>
    <tr><td>Alpha</td><td>Beta</td></tr>
    <tr><td>One</td><td>Two</td></tr>
  </table>
</div>

Keep inline code `&amp;` literal while decoding &lt;plain&gt; &quot;text&quot; &apos;here&apos;.
";

    let mut cfg = Config::default();
    cfg.transform.html = ElementPolicy::Flatten;
    let chunks = chunk_markdown(html_md, "html.md", &cfg).expect("chunk html edges");
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].metadata.page_number, Some(9));
    let txt = &chunks[0].text;
    assert!(
        !txt.contains("multi-line comment"),
        "multiline comment leaked: {txt}"
    );
    assert!(
        !txt.contains("banner.png"),
        "multiline img tag leaked: {txt}"
    );
    assert!(
        txt.contains("Alpha Beta"),
        "table cells must separate: {txt}"
    );
    assert!(txt.contains("One Two"), "table rows must separate: {txt}");
    assert!(
        txt.contains("`&amp;`"),
        "inline code entity must stay literal: {txt}"
    );
    assert!(
        txt.contains("<plain> \"text\" 'here'."),
        "HTML entities in text must decode: {txt}"
    );

    // 3. Standalone transform_markdown matches TransformConfig::html directly
    let flat_direct = transform_markdown(
        "<p>First</p><p>Second &amp; Third</p>",
        &TransformConfig {
            html: ElementPolicy::Flatten,
            ..TransformConfig::default()
        },
    );
    assert_eq!(flat_direct, "First\nSecond & Third");

    // 4. `md2rag run --html flatten` CLI flag works cleanly (chunk-only mode without sink/embed)
    let dir = TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("page.md"),
        "# Page\n<div>Hello<br>World &amp; Friends</div>\n",
    )
    .unwrap();
    let run_out = md2rag_cmd()
        .current_dir(dir.path())
        .args(["run", "page.md", "--html", "flatten", "--format", "json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let run_chunks: Vec<Chunk> = serde_json::from_slice(&run_out).unwrap();
    assert_eq!(run_chunks.len(), 1);
    assert!(run_chunks[0].text.contains("Hello\nWorld & Friends"));
    assert!(!run_chunks[0].text.contains("<div>"));
}
