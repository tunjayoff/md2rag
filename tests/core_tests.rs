use std::collections::BTreeMap;
use std::path::Path;

use md2rag::{
    chunk_markdown, count_tokens, discover_inputs, normalize_text, parse_document, read_chunks,
    render_context_template, transform_markdown, write_chunks, Config, ConfigOverrides,
    ElementPolicy, Locale, Md2RagError, NormalizeConfig, OutputFormat, SizeUnit, TemplateContext,
    TokenizerKind, TransformConfig, STDIN_SOURCE,
};
use tempfile::TempDir;

// ---------------------------------------------------------------------------
// 1. Frontmatter parsing
// ---------------------------------------------------------------------------

#[test]
fn frontmatter_valid_yaml_and_crlf() {
    let md = "---\r\ntitle: Guide to Rust\r\nauthor: Ada\r\ntags:\r\n  - rust\r\n  - rag\r\n---\r\n# Intro\r\nHello world.\r\n";
    let doc = parse_document(md).expect("valid frontmatter should parse");

    assert!(doc.has_frontmatter);
    assert_eq!(doc.frontmatter["title"], serde_json::json!("Guide to Rust"));
    assert_eq!(doc.frontmatter["author"], serde_json::json!("Ada"));
    assert_eq!(doc.frontmatter["tags"], serde_json::json!(["rust", "rag"]));
    assert_eq!(doc.headings.len(), 1);
    assert_eq!(doc.headings[0].title, "Intro");
}

#[test]
fn frontmatter_missing_and_leading_thematic_break() {
    let md_plain = "# Heading\nBody text.\n";
    let doc = parse_document(md_plain).expect("plain markdown should parse");
    assert!(!doc.has_frontmatter);
    assert!(doc.frontmatter.is_empty());

    let md_hr = "---\n\n# Heading After Rule\nBody.\n";
    let doc_hr =
        parse_document(md_hr).expect("leading thematic break without closing should parse");
    assert!(!doc_hr.has_frontmatter);
    assert_eq!(doc_hr.headings.len(), 1);
    assert_eq!(doc_hr.headings[0].title, "Heading After Rule");
}

#[test]
fn frontmatter_malformed_yaml_fails_closed() {
    let md = "---\ntitle: [unclosed\n---\n# Heading\n";
    let err = parse_document(md).expect_err("malformed YAML must fail");
    assert!(matches!(err, Md2RagError::Parse(_)), "got {err:?}");
}

#[test]
fn frontmatter_non_mapping_fails_closed() {
    let md_list = "---\n- one\n- two\n---\n# Heading\n";
    let err_list = parse_document(md_list).expect_err("list frontmatter must fail");
    assert!(
        matches!(err_list, Md2RagError::Parse(_)),
        "got {err_list:?}"
    );

    let md_scalar = "---\njust a scalar string\n---\n# Heading\n";
    let err_scalar = parse_document(md_scalar).expect_err("scalar frontmatter must fail");
    assert!(
        matches!(err_scalar, Md2RagError::Parse(_)),
        "got {err_scalar:?}"
    );
}

// ---------------------------------------------------------------------------
// 2. Code block heading & marker immunity
// ---------------------------------------------------------------------------

#[test]
fn headings_and_page_markers_inside_code_blocks_are_ignored() {
    let md = "\
# Real Heading

```python
# Not a heading inside backticks
<!-- page: 99 -->
def foo():
    pass
```

~~~bash
## Also not a heading inside tildes
~~~

    # Indented code block heading

## Second Real Heading
Body here.
";
    let doc = parse_document(md).expect("parse should succeed");
    let titles: Vec<&str> = doc.headings.iter().map(|h| h.title.as_str()).collect();
    assert_eq!(titles, vec!["Real Heading", "Second Real Heading"]);
    assert!(doc.page_markers.is_empty());
}

// ---------------------------------------------------------------------------
// 3. Heading stack isolation & header mapping
// ---------------------------------------------------------------------------

#[test]
fn heading_stack_does_not_leak_siblings_across_chapters() {
    let md = "\
# Chapter 1
Intro 1.

## Section 1.1
Details 1.1.

# Chapter 2
Intro 2.

### Deep Note
Note directly under Chapter 2 without an H2.
";
    let cfg = Config::default();
    let chunks = chunk_markdown(md, "book.md", &cfg).expect("chunking should succeed");
    assert_eq!(chunks.len(), 4);

    let deep = &chunks[3];
    assert_eq!(deep.metadata.heading_path, vec!["Chapter 2", "Deep Note"]);
    assert_eq!(
        deep.metadata.headings.get("h1").map(String::as_str),
        Some("Chapter 2")
    );
    assert_eq!(
        deep.metadata.headings.get("h2"),
        None,
        "H2 from Chapter 1 must NOT leak"
    );
    assert_eq!(
        deep.metadata.headings.get("h3").map(String::as_str),
        Some("Deep Note")
    );
}

#[test]
fn rename_headers_and_custom_header_map_precedence() {
    let md = "# Part One\nBody 1\n## Sub A\nBody 2\n### SubSub B\nBody 3\n";
    let mut cfg = Config::default();
    cfg.metadata.rename_headers = true;
    cfg.metadata
        .header_map
        .insert("h1".to_string(), "volume".to_string());

    let chunks = chunk_markdown(md, "doc.md", &cfg).expect("chunking should succeed");
    let third = &chunks[2];
    assert_eq!(
        third.metadata.headings.get("volume").map(String::as_str),
        Some("Part One")
    );
    assert_eq!(
        third.metadata.headings.get("section").map(String::as_str),
        Some("Sub A")
    );
    assert_eq!(
        third
            .metadata
            .headings
            .get("subsection")
            .map(String::as_str),
        Some("SubSub B")
    );
}

// ---------------------------------------------------------------------------
// 4. Depth splitting, preamble, heading-in-text, and title precedence
// ---------------------------------------------------------------------------

#[test]
fn depth_splitting_preserves_deeper_headings_inside_section_text() {
    let md = "\
# Chapter 1
Chapter intro.

## Section 1.1
Section body.

### Subsection 1.1.1
Deep details.

## Section 1.2
Second section body.
";
    let mut cfg = Config::default();
    cfg.chunk.depth = 2;

    let chunks = chunk_markdown(md, "doc.md", &cfg).expect("chunking should succeed");
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].metadata.heading_path, vec!["Chapter 1"]);
    assert_eq!(
        chunks[1].metadata.heading_path,
        vec!["Chapter 1", "Section 1.1"]
    );
    assert!(
        chunks[1].text.contains("### Subsection 1.1.1") && chunks[1].text.contains("Deep details."),
        "deeper heading must remain inside parent section text: {}",
        chunks[1].text
    );
    assert_eq!(
        chunks[2].metadata.heading_path,
        vec!["Chapter 1", "Section 1.2"]
    );
}

#[test]
fn preamble_and_title_precedence() {
    let md = "---\ntitle: Frontmatter Title\n---\nPreamble content.\n\n# First H1\nMain body.\n";

    // Default: preamble excluded, frontmatter title wins over H1 and filename stem.
    let cfg = Config::default();
    let chunks = chunk_markdown(md, "dir/file_stem.md", &cfg).expect("chunk");
    assert_eq!(chunks.len(), 1);
    assert_eq!(
        chunks[0].metadata.title.as_deref(),
        Some("Frontmatter Title")
    );

    // With include_preamble = true and explicit config title override.
    let mut cfg2 = Config::default();
    cfg2.chunk.include_preamble = true;
    cfg2.metadata.title = Some("Explicit Title".to_string());
    let chunks2 = chunk_markdown(md, "dir/file_stem.md", &cfg2).expect("chunk");
    assert_eq!(chunks2.len(), 2);
    assert!(chunks2[0].metadata.heading_path.is_empty());
    assert_eq!(chunks2[0].text, "Preamble content.");
    assert_eq!(chunks2[0].metadata.title.as_deref(), Some("Explicit Title"));

    // Fallback to H1 when no config title and no frontmatter title.
    let md_h1 = "# Heading Title\nContent.\n";
    let chunks_h1 = chunk_markdown(md_h1, "fallback.md", &cfg).expect("chunk");
    assert_eq!(
        chunks_h1[0].metadata.title.as_deref(),
        Some("Heading Title")
    );

    // Fallback to filename stem when no H1 exists; None for stdin.
    let md_h2 = "## Only H2\nContent.\n";
    let chunks_file = chunk_markdown(md_h2, "docs/my_article.md", &cfg).expect("chunk");
    assert_eq!(chunks_file[0].metadata.title.as_deref(), Some("my_article"));
    let chunks_stdin = chunk_markdown(md_h2, STDIN_SOURCE, &cfg).expect("chunk");
    assert_eq!(chunks_stdin[0].metadata.title, None);
}

// ---------------------------------------------------------------------------
// 5. Inline page marker propagation across sections and sub-chunks
// ---------------------------------------------------------------------------

#[test]
fn page_markers_propagate_across_sections_and_sub_chunks() {
    let md = "\
<!-- page: 1 -->
# Chapter 1

First paragraph on page one with enough characters to fill the first chunk.

<!-- Page : 2 -->

Second paragraph on page two with enough characters to land in the next chunk.

# Chapter 2

Chapter two inherits page two automatically.

<!--PAGE:5-->

# Chapter 3

Chapter three starts on page five.
";
    let mut cfg = Config::default();
    cfg.chunk.size_unit = SizeUnit::Chars;
    cfg.chunk.max_size = Some(95);
    cfg.chunk.overlap = 10;

    let chunks = chunk_markdown(md, "book.md", &cfg).expect("chunk");
    let ch1_chunks: Vec<_> = chunks
        .iter()
        .filter(|c| c.metadata.heading_path == vec!["Chapter 1"])
        .collect();
    assert!(
        ch1_chunks.len() >= 2,
        "Chapter 1 should split into >= 2 chunks"
    );
    assert_eq!(ch1_chunks[0].metadata.page_number, Some(1));
    assert_eq!(ch1_chunks.last().unwrap().metadata.page_number, Some(2));
    assert!(!ch1_chunks[0].text.contains("<!-- page"));

    let ch2 = chunks
        .iter()
        .find(|c| c.metadata.heading_path == vec!["Chapter 2"])
        .expect("Chapter 2 chunk");
    assert_eq!(ch2.metadata.page_number, Some(2));

    let ch3 = chunks
        .iter()
        .find(|c| c.metadata.heading_path == vec!["Chapter 3"])
        .expect("Chapter 3 chunk");
    assert_eq!(ch3.metadata.page_number, Some(5));
}

// ---------------------------------------------------------------------------
// 6. Sub-chunking (chars & tokens, overlap, Turkish UTF-8, oversized words, fences)
// ---------------------------------------------------------------------------

#[test]
fn sub_chunking_chars_with_overlap_and_turkish_utf8() {
    let md = "# Başlık\n\nİstanbul Boğazı çok güzel bir manzaraya sahiptir. Güneş batarken sular parıldar. Çocuklar sahilde oynarlar ve kuşlar uçar.\n";
    let mut cfg = Config::default();
    cfg.chunk.size_unit = SizeUnit::Chars;
    cfg.chunk.max_size = Some(45);
    cfg.chunk.overlap = 12;

    let chunks = chunk_markdown(md, "tr.md", &cfg).expect("chunk");
    assert!(
        chunks.len() >= 3,
        "expected >= 3 chunks, got {}",
        chunks.len()
    );

    for (idx, chunk) in chunks.iter().enumerate() {
        assert_eq!(chunk.metadata.chunk_index, idx);
        assert_eq!(chunk.metadata.chunk_count, chunks.len());
        assert!(
            chunk.char_count <= 45,
            "chunk {idx} exceeded max_size 45 chars: {} ({:?})",
            chunk.char_count,
            chunk.text
        );
    }

    // Verify consecutive chunks share overlapping trailing words.
    let last_word_0 = chunks[0].text.split_whitespace().last().unwrap();
    assert!(
        chunks[1].text.contains(last_word_0),
        "expected overlap word '{}' in chunk 1: {:?}",
        last_word_0,
        chunks[1].text
    );
}

#[test]
fn sub_chunking_tokens_cl100k_and_o200k_with_overlap() {
    let body = (0..40)
        .map(|i| format!("Sentence number {i} explains how retrieval augmented generation works."))
        .collect::<Vec<_>>()
        .join(" ");
    let md = format!("# RAG Guide\n\n{body}\n");

    for tokenizer in [TokenizerKind::Cl100kBase, TokenizerKind::O200kBase] {
        let mut cfg = Config::default();
        cfg.chunk.size_unit = SizeUnit::Tokens;
        cfg.chunk.max_size = Some(40);
        cfg.chunk.overlap = 8;
        cfg.chunk.tokenizer = tokenizer;

        let chunks = chunk_markdown(&md, "rag.md", &cfg).expect("token chunking");
        assert!(chunks.len() >= 5, "expected multiple token chunks");
        for chunk in &chunks {
            assert_eq!(
                chunk.token_count,
                count_tokens(&chunk.text, tokenizer).unwrap()
            );
            assert!(
                chunk.token_count <= 40,
                "token_count {} exceeded 40 for {tokenizer}",
                chunk.token_count
            );
        }
    }
}

#[test]
fn sub_chunking_handles_oversized_single_multibyte_word_without_panic_or_loop() {
    let giant_turkish_word = "ğüşöçıİĞÜŞÖÇ".repeat(12); // 144 multi-byte chars, no spaces
    let md = format!("# Test\n\n{giant_turkish_word}\n");

    let mut cfg = Config::default();
    cfg.chunk.size_unit = SizeUnit::Chars;
    cfg.chunk.max_size = Some(20);
    cfg.chunk.overlap = 5;

    let chunks = chunk_markdown(&md, "giant.md", &cfg).expect("giant word chars");
    assert!(chunks.len() >= 8);
    for c in &chunks {
        assert!(c.char_count <= 20, "char_count {} > 20", c.char_count);
    }

    // Also test with token unit and very small max_size.
    cfg.chunk.size_unit = SizeUnit::Tokens;
    cfg.chunk.max_size = Some(10);
    cfg.chunk.overlap = 2;
    let token_chunks = chunk_markdown(&md, "giant.md", &cfg).expect("giant word tokens");
    assert!(token_chunks.len() >= 5);
}

#[test]
fn sub_chunking_keeps_fenced_code_block_intact_when_within_max_size() {
    let md = "\
# Example

Intro paragraph explaining the snippet below.

```rust
fn add(a: i32, b: i32) -> i32 {

    a + b
}
```

Closing remarks after the code block.
";
    let mut cfg = Config::default();
    cfg.chunk.size_unit = SizeUnit::Chars;
    cfg.chunk.max_size = Some(80);
    cfg.chunk.overlap = 0;

    let chunks = chunk_markdown(md, "code.md", &cfg).expect("chunk");
    let code_chunk = chunks
        .iter()
        .find(|c| c.text.contains("```rust"))
        .expect("should contain fenced code block");
    assert!(
        code_chunk.text.contains("a + b") && code_chunk.text.ends_with("```"),
        "fenced code block should remain intact despite internal blank line: {:?}",
        code_chunk.text
    );
}

// ---------------------------------------------------------------------------
// 7. Element policies (code_blocks, tables, links, images)
// ---------------------------------------------------------------------------

#[test]
fn element_policies_all_three_modes() {
    let md = "\
Intro with [Rust Lang](https://www.rust-lang.org) and ![Ferris](ferris.png).

```rust
let x = 42;
```

| Key | Value |
| --- | ----- |
| one | 1     |
| two | 2     |
";

    // Keep all
    let keep_cfg = TransformConfig {
        code_blocks: ElementPolicy::Keep,
        tables: ElementPolicy::Keep,
        links: ElementPolicy::Keep,
        images: ElementPolicy::Keep,
        ..TransformConfig::default()
    };
    let kept = transform_markdown(md, &keep_cfg);
    assert!(kept.contains("[Rust Lang](https://www.rust-lang.org)"));
    assert!(kept.contains("![Ferris](ferris.png)"));
    assert!(kept.contains("```rust"));
    assert!(kept.contains("| Key | Value |"));

    // Flatten all
    let flatten_cfg = TransformConfig {
        code_blocks: ElementPolicy::Flatten,
        tables: ElementPolicy::Flatten,
        links: ElementPolicy::Flatten,
        images: ElementPolicy::Flatten,
        ..TransformConfig::default()
    };
    let flat = transform_markdown(md, &flatten_cfg);
    assert!(flat.contains("Rust Lang"));
    assert!(!flat.contains("https://www.rust-lang.org"));
    assert!(flat.contains("Ferris"));
    assert!(!flat.contains("ferris.png"));
    assert!(flat.contains("let x = 42;"));
    assert!(!flat.contains("```"));
    assert!(flat.contains("Key Value"));
    assert!(flat.contains("one 1"));
    assert!(!flat.contains("| --- |"));

    // Strip all
    let strip_cfg = TransformConfig {
        code_blocks: ElementPolicy::Strip,
        tables: ElementPolicy::Strip,
        links: ElementPolicy::Strip,
        images: ElementPolicy::Strip,
        ..TransformConfig::default()
    };
    let stripped = transform_markdown(md, &strip_cfg);
    assert!(stripped.contains("Intro with"));
    assert!(!stripped.contains("Rust Lang"));
    assert!(!stripped.contains("Ferris"));
    assert!(!stripped.contains("let x = 42"));
    assert!(!stripped.contains("Key"));
    assert!(!stripped.contains("one"));
}

#[test]
fn keep_original_toggle_controls_json_field() {
    let md = "# Title\nCheck [docs](https://example.com)!\n";

    let cfg_keep = Config::default();
    let c1 = chunk_markdown(md, "a.md", &cfg_keep).unwrap();
    assert!(c1[0]
        .original_text
        .as_deref()
        .unwrap()
        .contains("[docs](https://example.com)"));
    assert!(!c1[0].text.contains("https://example.com"));

    let mut cfg_drop = Config::default();
    cfg_drop.transform.keep_original = false;
    let c2 = chunk_markdown(md, "a.md", &cfg_drop).unwrap();
    assert!(c2[0].original_text.is_none());
    let serialized = serde_json::to_string(&c2[0]).unwrap();
    assert!(!serialized.contains("original_text"));
}

// ---------------------------------------------------------------------------
// 8. Turkish & default locale normalization
// ---------------------------------------------------------------------------

#[test]
fn turkish_locale_normalization_and_accent_folding() {
    let cfg = NormalizeConfig {
        enabled: true,
        lowercase: true,
        locale: Locale::Tr,
        strip_accents: true,
        strip_markdown: true,
        strip_list_prefixes: true,
        clean_whitespace: true,
    };

    assert_eq!(normalize_text("İSTANBUL IĞDIR", &cfg), "istanbul ığdır");
    assert_eq!(normalize_text("I\u{0307}STANBUL", &cfg), "istanbul");
    assert_eq!(
        normalize_text("Âlem, Îman, Hükûmet — çğışöü ÇĞIŞÖÜ", &cfg),
        "alem, iman, hükumet — çğışöü çğışöü"
    );

    let list_md = "## **Başlık**\n1. İlk `öğe`\na) İkinci _madde_\nI. Üçüncü madde\n- [x] Dördüncü\n* Beşinci\n";
    let normalized = normalize_text(list_md, &cfg);
    assert_eq!(
        normalized,
        "başlık\nilk öğe\nikinci madde\nüçüncü madde\ndördüncü\nbeşinci"
    );
}

#[test]
fn default_locale_normalization_strips_diacritics() {
    let cfg = NormalizeConfig {
        enabled: true,
        lowercase: true,
        locale: Locale::Default,
        strip_accents: true,
        strip_markdown: true,
        strip_list_prefixes: false,
        clean_whitespace: true,
    };

    assert_eq!(
        normalize_text("Café Résumé Naïve", &cfg),
        "cafe resume naive"
    );
}

// ---------------------------------------------------------------------------
// 9. Context template rendering
// ---------------------------------------------------------------------------

#[test]
fn context_template_rendering_and_no_recursive_expansion() {
    let cfg = TransformConfig {
        context_template: Some(
            "[{title}] ({source} p.{page}) {heading_path}\n\n{text}".to_string(),
        ),
        heading_separator: " / ".to_string(),
        ..TransformConfig::default()
    };

    let heading_path = vec!["Part 1".to_string(), "Topic A".to_string()];
    let ctx = TemplateContext {
        title: Some("Handbook"),
        heading_path: &heading_path,
        source: "handbook.md",
        page: Some(14),
    };

    // Literal `{title}` inside text must remain untouched (single-pass expansion).
    let rendered = render_context_template("Use literal {title} placeholder.", &ctx, &cfg);
    assert_eq!(
        rendered,
        "[Handbook] (handbook.md p.14) Part 1 / Topic A\n\nUse literal {title} placeholder."
    );
}

// ---------------------------------------------------------------------------
// 10. Config precedence & fail-closed validation
// ---------------------------------------------------------------------------

#[test]
fn config_precedence_cli_over_env_over_toml_over_default() {
    let dir = TempDir::new().unwrap();
    let toml_path = dir.path().join("md2rag.toml");
    std::fs::write(
        &toml_path,
        r#"
[chunk]
depth = 3
max_size = 300
overlap = 30

[metadata]
rename_headers = true
"#,
    )
    .unwrap();

    let mut env_vars = BTreeMap::new();
    env_vars.insert("MD2RAG_DEPTH", "2");
    env_vars.insert("MD2RAG_MAX_SIZE", "200");

    let overrides = ConfigOverrides {
        depth: Some(4), // CLI overrides env (2) and toml (3)
        ..ConfigOverrides::default()
    };

    let cfg = Config::load_with_env(
        None,
        &toml_path,
        |k| env_vars.get(k).map(|v| (*v).to_string()),
        &overrides,
    )
    .expect("precedence load");

    assert_eq!(cfg.chunk.depth, 4); // from CLI
    assert_eq!(cfg.chunk.max_size, Some(200)); // from env (overrode toml 300)
    assert_eq!(cfg.chunk.overlap, 30); // from toml
    assert!(cfg.metadata.rename_headers); // from toml
    assert_eq!(cfg.chunk.size_unit, SizeUnit::Tokens); // from default
}

#[test]
fn config_validation_fails_closed_on_invalid_values() {
    // Starter example_toml must always be valid.
    Config::from_toml_str(&Config::example_toml()).expect("example_toml must validate");

    // depth = 0 and depth = 7
    assert!(Config::from_toml_str("[chunk]\ndepth = 0\n").is_err());
    assert!(Config::from_toml_str("[chunk]\ndepth = 7\n").is_err());

    // max_size = 0
    assert!(Config::from_toml_str("[chunk]\nmax_size = 0\n").is_err());

    // overlap >= max_size
    assert!(Config::from_toml_str("[chunk]\nmax_size = 100\noverlap = 100\n").is_err());
    assert!(Config::from_toml_str("[chunk]\nmax_size = 100\noverlap = 120\n").is_err());

    // overlap > 0 without max_size
    assert!(Config::from_toml_str("[chunk]\noverlap = 10\n").is_err());

    // Invalid header_map key or empty value
    assert!(Config::from_toml_str("[metadata.header_map]\nh7 = \"bad\"\n").is_err());
    assert!(Config::from_toml_str("[metadata.header_map]\nh1 = \"  \"\n").is_err());

    // context_template missing {text}
    assert!(Config::from_toml_str("[transform]\ncontext_template = \"{title}\"\n").is_err());

    // Unknown field or malformed TOML
    assert!(Config::from_toml_str("[chunk]\nnonexistent_option = 123\n").is_err());
    assert!(Config::from_toml_str("[chunk\ndepth = 2\n").is_err());

    // Missing explicit config path
    let missing = Path::new("/nonexistent/path/md2rag.toml");
    assert!(Config::load(Some(missing), &ConfigOverrides::default()).is_err());

    // Invalid MD2RAG_* environment variables fail closed
    let mut cfg = Config::default();
    assert!(cfg
        .apply_env(|k| (k == "MD2RAG_DEPTH").then(|| "not_a_number".to_string()))
        .is_err());
    assert!(cfg
        .apply_env(|k| (k == "MD2RAG_SIZE_UNIT").then(|| "bytes".to_string()))
        .is_err());
    assert!(cfg
        .apply_env(|k| (k == "MD2RAG_NORMALIZE").then(|| "maybe".to_string()))
        .is_err());
}

#[test]
fn include_heading_in_text_false_and_filter_empty_behavior() {
    let md = "# Empty Section\n\n# Populated\nBody text only.\n";

    let mut cfg = Config::default();
    cfg.chunk.include_heading_in_text = false;
    cfg.chunk.filter_empty = true;
    let chunks = chunk_markdown(md, "doc.md", &cfg).unwrap();
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].metadata.heading_path, vec!["Populated"]);
    assert_eq!(chunks[0].text, "Body text only.");

    cfg.chunk.filter_empty = false;
    let chunks_all = chunk_markdown(md, "doc.md", &cfg).unwrap();
    assert_eq!(chunks_all.len(), 2);
    assert_eq!(chunks_all[0].metadata.heading_path, vec!["Empty Section"]);
    assert_eq!(chunks_all[0].text, "");
}

// ---------------------------------------------------------------------------
// 11. Deterministic ID & content_hash
// ---------------------------------------------------------------------------

#[test]
fn deterministic_id_persists_while_content_hash_tracks_edits() {
    let md_v1 = "# Intro\nOriginal paragraph text.\n";
    let md_v2 = "# Intro\nUpdated paragraph text.\n";
    let cfg = Config::default();

    let run1 = chunk_markdown(md_v1, "docs/intro.md", &cfg).unwrap();
    let run2 = chunk_markdown(md_v1, "docs/intro.md", &cfg).unwrap();
    let edited = chunk_markdown(md_v2, "docs/intro.md", &cfg).unwrap();

    assert_eq!(run1[0].id, run2[0].id);
    assert_eq!(run1[0].content_hash, run2[0].content_hash);

    // Same section slot -> same deterministic ID, different content_hash!
    assert_eq!(run1[0].id, edited[0].id);
    assert_ne!(run1[0].content_hash, edited[0].content_hash);
}

// ---------------------------------------------------------------------------
// 12. File sink round-trip & input discovery
// ---------------------------------------------------------------------------

#[test]
fn sink_round_trip_jsonl_and_json() {
    let dir = TempDir::new().unwrap();
    let md = "# Alpha\nText A.\n# Beta\nText B.\n";
    let chunks = chunk_markdown(md, "sample.md", &Config::default()).unwrap();

    let jsonl_path = dir.path().join("nested/out.jsonl");
    write_chunks(&chunks, Some(&jsonl_path), OutputFormat::Jsonl, false).unwrap();
    let loaded_jsonl = read_chunks(Some(&jsonl_path)).unwrap();
    assert_eq!(loaded_jsonl, chunks);

    let json_path = dir.path().join("nested/out.json");
    write_chunks(&chunks, Some(&json_path), OutputFormat::Json, true).unwrap();
    let loaded_json = read_chunks(Some(&json_path)).unwrap();
    assert_eq!(loaded_json, chunks);
}

#[test]
fn input_discovery_skips_ignored_dirs_and_sorts_deterministically() {
    let dir = TempDir::new().unwrap();
    std::fs::create_dir_all(dir.path().join(".git")).unwrap();
    std::fs::create_dir_all(dir.path().join("target")).unwrap();
    std::fs::create_dir_all(dir.path().join("node_modules")).unwrap();
    std::fs::create_dir_all(dir.path().join("sub")).unwrap();

    std::fs::write(dir.path().join(".git/ignored.md"), "# Ignored").unwrap();
    std::fs::write(dir.path().join("target/ignored.md"), "# Ignored").unwrap();
    std::fs::write(dir.path().join("node_modules/ignored.md"), "# Ignored").unwrap();
    std::fs::write(dir.path().join("b.md"), "# B").unwrap();
    std::fs::write(dir.path().join("a.markdown"), "# A").unwrap();
    std::fs::write(dir.path().join("sub/c.md"), "# C").unwrap();
    std::fs::write(dir.path().join("notes.txt"), "not markdown").unwrap();

    let discovered = discover_inputs(&[dir.path().to_string_lossy().to_string()]).unwrap();
    let names: Vec<String> = discovered
        .iter()
        .map(|s| {
            Path::new(s.display_source())
                .strip_prefix(dir.path())
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect();
    assert_eq!(names, vec!["a.markdown", "b.md", "sub/c.md"]);
}
