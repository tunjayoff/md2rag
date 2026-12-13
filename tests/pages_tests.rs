use std::collections::BTreeMap;

use assert_cmd::Command;
use md2rag::{
    audit_chunk_pages, chunk_markdown, content_hash, deterministic_chunk_id, load_toc,
    parse_toc_str, update_chunk_pages, Chunk, ChunkMetadata, Config, Locale, Md2RagError,
    PageAuditOptions, PageAuditReport, PageIssueKind, PageUpdateOptions, TocEntry,
};
use predicates::prelude::*;
use tempfile::TempDir;

fn md2rag_cmd() -> Command {
    Command::cargo_bin("md2rag").expect("binary md2rag should build")
}

fn make_chunk(source: &str, heading_path: &[&str], page_number: Option<u32>, text: &str) -> Chunk {
    let path: Vec<String> = heading_path.iter().map(|s| (*s).to_string()).collect();
    let mut headings = BTreeMap::new();
    for (idx, h) in path.iter().enumerate() {
        headings.insert(format!("h{}", idx + 1), h.clone());
    }
    Chunk {
        id: deterministic_chunk_id(source, &path, 0),
        text: text.to_string(),
        original_text: None,
        content_hash: content_hash(text),
        token_count: text.split_whitespace().count(),
        char_count: text.chars().count(),
        metadata: ChunkMetadata {
            source: source.to_string(),
            title: None,
            headings,
            heading_path: path,
            page_number,
            chunk_index: 0,
            chunk_count: 1,
            frontmatter: BTreeMap::new(),
        },
    }
}

// ============================================================================
// 1. TOC Parsing Tests
// ============================================================================

#[test]
fn parse_toc_object_preserves_duplicate_keys_in_document_order() {
    let raw = r#"{
        "Chapter 1": 1,
        "Introduction": 5,
        "Exercises": 18,
        "Chapter 2": 20,
        "Introduction": 42,
        "Exercises": 60
    }"#;

    let entries = parse_toc_str(raw).expect("duplicate-key JSON object should parse");
    assert_eq!(
        entries,
        vec![
            TocEntry {
                title: "Chapter 1".to_string(),
                page: 1,
            },
            TocEntry {
                title: "Introduction".to_string(),
                page: 5,
            },
            TocEntry {
                title: "Exercises".to_string(),
                page: 18,
            },
            TocEntry {
                title: "Chapter 2".to_string(),
                page: 20,
            },
            TocEntry {
                title: "Introduction".to_string(),
                page: 42,
            },
            TocEntry {
                title: "Exercises".to_string(),
                page: 60,
            },
        ]
    );
}

#[test]
fn parse_toc_array_format_succeeds() {
    let raw = r#"[
        {"title": "Intro", "page": 5},
        {"title": "Intro", "page": 42},
        {"title": "Appendix", "page": 100}
    ]"#;

    let entries = parse_toc_str(raw).expect("array TOC format should parse");
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0].title, "Intro");
    assert_eq!(entries[0].page, 5);
    assert_eq!(entries[1].title, "Intro");
    assert_eq!(entries[1].page, 42);
    assert_eq!(entries[2].page, 100);
}

#[test]
fn parse_toc_fails_closed_on_invalid_inputs() {
    // Page 0
    let err = parse_toc_str(r#"{"Intro": 0}"#).unwrap_err();
    assert!(matches!(err, Md2RagError::Validation(_)));

    // Negative page
    let err = parse_toc_str(r#"{"Intro": -3}"#).unwrap_err();
    assert!(matches!(err, Md2RagError::Validation(_)));

    // Non-integer float page
    let err = parse_toc_str(r#"{"Intro": 3.5}"#).unwrap_err();
    assert!(matches!(err, Md2RagError::Validation(_)));

    let err = parse_toc_str(r#"[{"title": "Intro", "page": 1.0}]"#).unwrap_err();
    assert!(matches!(err, Md2RagError::Validation(_)));

    // Non-numeric page
    let err = parse_toc_str(r#"{"Intro": "5"}"#).unwrap_err();
    assert!(matches!(err, Md2RagError::Parse(_)));

    // Empty / whitespace-only title
    let err = parse_toc_str(r#"{"": 5}"#).unwrap_err();
    assert!(matches!(err, Md2RagError::Validation(_)));

    let err = parse_toc_str(r#"[{"title": "   ", "page": 5}]"#).unwrap_err();
    assert!(matches!(err, Md2RagError::Validation(_)));

    // Empty TOC object / array / string
    assert!(matches!(
        parse_toc_str("{}").unwrap_err(),
        Md2RagError::Validation(_)
    ));
    assert!(matches!(
        parse_toc_str("[]").unwrap_err(),
        Md2RagError::Validation(_)
    ));
    assert!(matches!(
        parse_toc_str("   ").unwrap_err(),
        Md2RagError::Validation(_)
    ));

    // Malformed JSON and wrong root type
    assert!(matches!(
        parse_toc_str("{bad json").unwrap_err(),
        Md2RagError::Parse(_)
    ));
    assert!(matches!(
        parse_toc_str("42").unwrap_err(),
        Md2RagError::Parse(_)
    ));

    // Duplicate key where second occurrence is invalid still fails closed
    assert!(matches!(
        parse_toc_str(r#"{"Intro": 5, "Intro": 0}"#).unwrap_err(),
        Md2RagError::Validation(_)
    ));

    // Missing file and invalid UTF-8 via load_toc
    let dir = TempDir::new().unwrap();
    assert!(matches!(
        load_toc(&dir.path().join("missing.json")).unwrap_err(),
        Md2RagError::InputNotFound(_)
    ));
    let bad_utf8 = dir.path().join("bad.json");
    std::fs::write(&bad_utf8, [0xff, 0xfe]).unwrap();
    assert!(matches!(
        load_toc(&bad_utf8).unwrap_err(),
        Md2RagError::Parse(_)
    ));
}

// ============================================================================
// 2. TOC Matching (update_chunk_pages) Tests
// ============================================================================

#[test]
fn update_resolves_duplicate_headings_to_correct_chapter_pages() {
    let toc = parse_toc_str(
        r#"{
            "Chapter 1": 1,
            "Introduction": 2,
            "Exercises": 15,
            "Chapter 2": 20,
            "Introduction": 21,
            "Exercises": 38,
            "Chapter 3": 40,
            "Introduction": 41
        }"#,
    )
    .unwrap();

    let mut chunks = vec![
        make_chunk("book.md", &["Chapter 1"], None, "ch1"),
        make_chunk("book.md", &["Chapter 1", "Introduction"], None, "ch1 intro"),
        make_chunk("book.md", &["Chapter 1", "Exercises"], None, "ch1 ex"),
        make_chunk("book.md", &["Chapter 2"], None, "ch2"),
        make_chunk("book.md", &["Chapter 2", "Introduction"], None, "ch2 intro"),
        make_chunk("book.md", &["Chapter 2", "Exercises"], None, "ch2 ex"),
        make_chunk("book.md", &["Chapter 3", "Introduction"], None, "ch3 intro"),
    ];

    let report = update_chunk_pages(&mut chunks, &toc, &PageUpdateOptions::default());

    assert_eq!(report.total_chunks, 7);
    assert_eq!(report.sources_processed, 1);
    assert_eq!(report.matched_chunks, 7);
    assert_eq!(report.preserved_chunks, 0);
    assert_eq!(report.fallback_chunks, 0);
    assert_eq!(report.unmatched_chunks, 0);

    let pages: Vec<Option<u32>> = chunks.iter().map(|c| c.metadata.page_number).collect();
    assert_eq!(
        pages,
        vec![
            Some(1),
            Some(2),
            Some(15),
            Some(20),
            Some(21),
            Some(38),
            Some(41),
        ]
    );
}

#[test]
fn update_supports_child_heading_fallback_for_chapter_range_inference() {
    // Top-level chapter headings are absent from the TOC; ranges must be inferred from children.
    let toc = parse_toc_str(
        r#"[
            {"title": "Overview", "page": 3},
            {"title": "Summary", "page": 12},
            {"title": "Overview", "page": 25},
            {"title": "Summary", "page": 35}
        ]"#,
    )
    .unwrap();

    let mut chunks = vec![
        make_chunk("book.md", &["Part One", "Overview"], None, "p1 overview"),
        make_chunk("book.md", &["Part One", "Summary"], None, "p1 summary"),
        make_chunk("book.md", &["Part Two", "Overview"], None, "p2 overview"),
        make_chunk("book.md", &["Part Two", "Summary"], None, "p2 summary"),
    ];

    let report = update_chunk_pages(&mut chunks, &toc, &PageUpdateOptions::default());
    assert_eq!(report.matched_chunks, 4);
    assert_eq!(
        chunks
            .iter()
            .map(|c| c.metadata.page_number)
            .collect::<Vec<_>>(),
        vec![Some(3), Some(12), Some(25), Some(35)]
    );
}

#[test]
fn update_matches_turkish_headings_roman_numerals_and_list_prefixes() {
    let toc = parse_toc_str(
        r#"[
            {"title": "İSTANBUL ve ÂLEM", "page": 5},
            {"title": "Iğdır Çevre Planı", "page": 12},
            {"title": "İkinci Kısım", "page": 20},
            {"title": "Üçüncü Madde", "page": 27},
            {"title": "Özel Durumlar", "page": 33},
            {"title": "Son Değerlendirme", "page": 45}
        ]"#,
    )
    .unwrap();

    let mut chunks = vec![
        make_chunk("tr.md", &["**I. İstanbul ve Alem:**"], None, "c1"),
        make_chunk(
            "tr.md",
            &["**I. İstanbul ve Alem:**", "a) IĞDIR Çevre Planı."],
            None,
            "c2",
        ),
        make_chunk("tr.md", &["II. **İKİNCİ KISIM**"], None, "c3"),
        make_chunk(
            "tr.md",
            &["II. **İKİNCİ KISIM**", "aa) _Üçüncü Madde_!"],
            None,
            "c4",
        ),
        make_chunk(
            "tr.md",
            &["II. **İKİNCİ KISIM**", "1. Özel Durumlar?"],
            None,
            "c5",
        ),
        make_chunk("tr.md", &["XIV. 1) Son Değerlendirme;"], None, "c6"),
    ];

    let options = PageUpdateOptions {
        locale: Locale::Tr,
        ..PageUpdateOptions::default()
    };

    let report = update_chunk_pages(&mut chunks, &toc, &options);
    assert_eq!(report.matched_chunks, 6);
    assert_eq!(report.unmatched_chunks, 0);
    assert_eq!(
        chunks
            .iter()
            .map(|c| c.metadata.page_number)
            .collect::<Vec<_>>(),
        vec![Some(5), Some(12), Some(20), Some(27), Some(33), Some(45)]
    );
}

#[test]
fn update_preserves_inline_pages_unless_overwrite_enabled() {
    let mut cfg = Config::default();
    cfg.metadata.rename_headers = true;
    let md = "\
<!-- page: 99 -->
# Chapter 1
Inline page chunk.

## Details
Sub chunk without inline page.
";
    let mut chunks = chunk_markdown(md, "doc.md", &cfg).unwrap();
    // Both chunks inherit inline page 99 from chunk_markdown; clear second chunk's page to test
    // mixed preservation and floor advancement.
    chunks[1].metadata.page_number = None;

    let toc = parse_toc_str(r#"{"Chapter 1": 10, "Details": 105}"#).unwrap();

    // Default: preserve existing page 99, match Details at 105 (above floor 99).
    let mut kept = chunks.clone();
    let report = update_chunk_pages(&mut kept, &toc, &PageUpdateOptions::default());
    assert_eq!(report.preserved_chunks, 1);
    assert_eq!(report.matched_chunks, 1);
    assert_eq!(kept[0].metadata.page_number, Some(99));
    assert_eq!(kept[1].metadata.page_number, Some(105));

    // With overwrite_existing = true: Chapter 1 gets overwritten with TOC page 10.
    let mut overwritten = chunks;
    let report_ow = update_chunk_pages(
        &mut overwritten,
        &toc,
        &PageUpdateOptions {
            overwrite_existing: true,
            ..PageUpdateOptions::default()
        },
    );
    assert_eq!(report_ow.preserved_chunks, 0);
    assert_eq!(report_ow.matched_chunks, 2);
    assert_eq!(overwritten[0].metadata.page_number, Some(10));
    assert_eq!(overwritten[1].metadata.page_number, Some(105));
}

#[test]
fn update_reports_fallback_to_floor_separately_from_matched_and_unmatched() {
    let toc = parse_toc_str(
        r#"{
            "Chapter 1": 10,
            "Section 1.1": 14
        }"#,
    )
    .unwrap();

    let base_chunks = vec![
        // Before any match: search_floor == 0, so even fallback_to_floor must leave None.
        make_chunk("doc.md", &["Unknown Preface"], None, "preface"),
        make_chunk("doc.md", &["Chapter 1"], None, "ch1"),
        make_chunk("doc.md", &["Chapter 1", "Section 1.1"], None, "s11"),
        // Chapter 1 (10) is below global_last_page (14), and "Unlisted" is absent from TOC.
        make_chunk("doc.md", &["Chapter 1", "Unlisted"], None, "unlisted"),
    ];

    // Strict mode (fallback_to_floor = false)
    let mut strict_chunks = base_chunks.clone();
    let strict_report = update_chunk_pages(&mut strict_chunks, &toc, &PageUpdateOptions::default());
    assert_eq!(strict_report.matched_chunks, 2);
    assert_eq!(strict_report.fallback_chunks, 0);
    assert_eq!(strict_report.unmatched_chunks, 2);
    assert_eq!(strict_chunks[0].metadata.page_number, None);
    assert_eq!(strict_chunks[1].metadata.page_number, Some(10));
    assert_eq!(strict_chunks[2].metadata.page_number, Some(14));
    assert_eq!(strict_chunks[3].metadata.page_number, None);

    // Fallback mode (fallback_to_floor = true)
    let mut fb_chunks = base_chunks;
    let fb_report = update_chunk_pages(
        &mut fb_chunks,
        &toc,
        &PageUpdateOptions {
            fallback_to_floor: true,
            ..PageUpdateOptions::default()
        },
    );
    assert_eq!(fb_report.matched_chunks, 2);
    assert_eq!(fb_report.fallback_chunks, 1);
    assert_eq!(fb_report.unmatched_chunks, 1);
    assert_eq!(fb_chunks[0].metadata.page_number, None);
    assert_eq!(fb_chunks[1].metadata.page_number, Some(10));
    assert_eq!(fb_chunks[2].metadata.page_number, Some(14));
    assert_eq!(fb_chunks[3].metadata.page_number, Some(14));
}

#[test]
fn update_sort_by_page_is_stable_on_ties_and_places_none_last() {
    let toc = parse_toc_str(r#"{"Alpha": 10}"#).unwrap();

    // Pre-populated pages out of order with ties and None.
    let mut chunks = vec![
        make_chunk("doc.md", &["Missing"], None, "missing-1"),
        make_chunk("doc.md", &["P20 First"], Some(20), "p20-a"),
        make_chunk("doc.md", &["P5"], Some(5), "p5"),
        make_chunk("doc.md", &["P20 Second"], Some(20), "p20-b"),
        make_chunk("doc.md", &["Alpha"], None, "p10"),
    ];

    let report = update_chunk_pages(
        &mut chunks,
        &toc,
        &PageUpdateOptions {
            sort_by_page: true,
            ..PageUpdateOptions::default()
        },
    );
    assert_eq!(report.preserved_chunks, 3);
    assert_eq!(report.matched_chunks, 1);
    assert_eq!(report.unmatched_chunks, 1);

    let ordered: Vec<(&str, Option<u32>)> = chunks
        .iter()
        .map(|c| (c.text.as_str(), c.metadata.page_number))
        .collect();
    assert_eq!(
        ordered,
        vec![
            ("p5", Some(5)),
            ("p10", Some(10)),
            ("p20-a", Some(20)),
            ("p20-b", Some(20)),
            ("missing-1", None),
        ]
    );
}

#[test]
fn update_precision_key_preserves_list_prefix_and_default_locale_strips_diacritics() {
    // Precision index preserves "a) " vs "b) " so exact match wins over fuzzy collision.
    let toc = parse_toc_str(
        r#"[
            {"title": "a) Notes", "page": 10},
            {"title": "b) Notes", "page": 14},
            {"title": "\"Cafe\" & Resume", "page": 22}
        ]"#,
    )
    .unwrap();

    let mut chunks = vec![
        make_chunk("doc.md", &["b) **Notes**"], None, "b-notes"),
        make_chunk("doc.md", &["“Café” & Résumé!"], None, "cafe"),
    ];

    let report = update_chunk_pages(&mut chunks, &toc, &PageUpdateOptions::default());
    assert_eq!(report.matched_chunks, 2);
    // "b) **Notes**" precision-matches "b) Notes" (14) instead of fuzzy-matching "a) Notes" (10).
    assert_eq!(chunks[0].metadata.page_number, Some(14));
    // Smart quotes + NFD accents + trailing '!' match "Cafe & Resume" (22) under Locale::Default.
    assert_eq!(chunks[1].metadata.page_number, Some(22));
}

#[test]
fn update_recovers_when_search_floor_exceeds_chapter_end() {
    let toc = parse_toc_str(
        r#"[
            {"title": "Chapter 1", "page": 1},
            {"title": "Section 1A", "page": 5},
            {"title": "Chapter 2", "page": 20}
        ]"#,
    )
    .unwrap();

    let mut chunks = vec![
        // Pre-existing inline page 30 pushes global_last_page above Chapter 1's chapter_end (20).
        make_chunk("doc.md", &["Chapter 1"], Some(30), "c1"),
        // search_floor = max(1, 30) = 30 >= chapter_end (20) -> must fall back to chapter_start (1)
        // and still match Section 1A at page 5.
        make_chunk("doc.md", &["Chapter 1", "Section 1A"], None, "s1a"),
        make_chunk("doc.md", &["Chapter 2"], None, "c2"),
    ];

    let report = update_chunk_pages(&mut chunks, &toc, &PageUpdateOptions::default());
    assert_eq!(report.preserved_chunks, 1);
    assert_eq!(report.matched_chunks, 2);
    assert_eq!(chunks[0].metadata.page_number, Some(30));
    assert_eq!(chunks[1].metadata.page_number, Some(5));
    assert_eq!(chunks[2].metadata.page_number, Some(20));
}

#[test]
fn update_isolates_page_tracking_across_multiple_sources() {
    let toc = parse_toc_str(
        r#"[
            {"title": "Start", "page": 1},
            {"title": "End", "page": 50}
        ]"#,
    )
    .unwrap();

    let mut chunks = vec![
        make_chunk("doc_a.md", &["Start"], None, "a1"),
        make_chunk("doc_a.md", &["End"], None, "a2"),
        // Second document starts back at page 1 — must NOT inherit doc_a's floor of 50!
        make_chunk("doc_b.md", &["Start"], None, "b1"),
        make_chunk("doc_b.md", &["End"], None, "b2"),
    ];

    let report = update_chunk_pages(&mut chunks, &toc, &PageUpdateOptions::default());
    assert_eq!(report.sources_processed, 2);
    assert_eq!(report.matched_chunks, 4);
    assert_eq!(
        chunks
            .iter()
            .map(|c| c.metadata.page_number)
            .collect::<Vec<_>>(),
        vec![Some(1), Some(50), Some(1), Some(50)]
    );
}

// ============================================================================
// 3. Page Auditing (audit_chunk_pages) Tests
// ============================================================================

#[test]
fn audit_clean_document_reports_zero_issues() {
    let chunks = vec![
        make_chunk("clean.md", &["Ch 1", "Sec 1"], Some(1), "a"),
        make_chunk("clean.md", &["Ch 1", "Sec 2"], Some(1), "b"),
        make_chunk("clean.md", &["Ch 1", "Sec 3"], Some(1), "c"),
        make_chunk("clean.md", &["Ch 2", "Sec 1"], Some(2), "d"),
        make_chunk("clean.md", &["Ch 2", "Sec 2"], Some(3), "e"),
    ];

    let report = audit_chunk_pages(&chunks, &PageAuditOptions::default()).unwrap();
    assert_eq!(report.total_chunks, 5);
    assert_eq!(report.sources_audited, 1);
    assert_eq!(report.issue_count, 0);
    assert!(report.issues.is_empty());
}

#[test]
fn audit_detects_all_five_anomaly_types_including_eof_streak() {
    let chunks = vec![
        // 0: MissingPage (None)
        make_chunk("book.md", &["Ch 1", "Intro"], None, "t0"),
        // 1: MissingPage (Some(0))
        make_chunk("book.md", &["Ch 1", "Zero"], Some(0), "t1"),
        // 2: Valid page 10
        make_chunk("book.md", &["Ch 1", "Overview"], Some(10), "t2"),
        // 3: ChapterStall (Ch 1 -> Ch 2 on same page 10) + GhostDuplicate ("Overview" under Ch 2 on p.10)
        make_chunk("book.md", &["Ch 2", "Overview"], Some(10), "t3"),
        // 4: PageRegression (10 -> 8)
        make_chunk("book.md", &["Ch 2", "Backtrack"], Some(8), "t4"),
        // 5..=8: ExcessiveRepetition at EOF (4 consecutive chunks on page 20, max_consecutive = 3)
        make_chunk("book.md", &["Ch 3", "S1"], Some(20), "t5"),
        make_chunk("book.md", &["Ch 3", "S2"], Some(20), "t6"),
        make_chunk("book.md", &["Ch 3", "S3"], Some(20), "t7"),
        make_chunk("book.md", &["Ch 3", "S4"], Some(20), "t8"),
    ];

    let report = audit_chunk_pages(&chunks, &PageAuditOptions::default()).unwrap();
    assert_eq!(report.total_chunks, 9);
    assert_eq!(report.sources_audited, 1);
    assert_eq!(report.issue_count, report.issues.len());

    let kinds: Vec<PageIssueKind> = report.issues.iter().map(|i| i.kind).collect();
    assert_eq!(
        kinds,
        vec![
            PageIssueKind::MissingPage,
            PageIssueKind::MissingPage,
            PageIssueKind::ChapterStall,
            PageIssueKind::GhostDuplicate,
            PageIssueKind::PageRegression,
            PageIssueKind::ExcessiveRepetition,
        ]
    );
    assert_eq!(report.issues[5].page_number, Some(20));
    assert_eq!(report.issues[5].chunk_index, 8);
}

#[test]
fn audit_isolates_multiple_sources_without_false_regressions() {
    let chunks = vec![
        make_chunk("file1.md", &["Ch 1", "Intro"], Some(1), "a"),
        make_chunk("file1.md", &["Ch 2", "Body"], Some(15), "b"),
        make_chunk("file1.md", &["Ch 3", "End"], Some(30), "c"),
        // file2 restarts at page 1 — must NOT trigger PageRegression or GhostDuplicate.
        make_chunk("file2.md", &["Ch 1", "Intro"], Some(1), "d"),
        make_chunk("file2.md", &["Ch 2", "Body"], Some(10), "e"),
    ];

    let report = audit_chunk_pages(&chunks, &PageAuditOptions::default()).unwrap();
    assert_eq!(report.total_chunks, 5);
    assert_eq!(report.sources_audited, 2);
    assert_eq!(report.issue_count, 0);
}

#[test]
fn audit_fails_closed_when_max_consecutive_is_zero() {
    let chunks = vec![make_chunk("doc.md", &["H1"], Some(1), "x")];
    let err = audit_chunk_pages(
        &chunks,
        &PageAuditOptions {
            max_consecutive: 0,
            ..PageAuditOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, Md2RagError::Validation(_)));
}

// ============================================================================
// 4. CLI Integration Tests
// ============================================================================

#[test]
fn cli_pages_update_file_and_stdin_pipe() {
    let dir = TempDir::new().unwrap();
    let chunks_path = dir.path().join("chunks.jsonl");
    let toc_path = dir.path().join("toc.json");
    let out_path = dir.path().join("updated.json");

    let input_chunks = [
        make_chunk("book.md", &["Chapter 1"], None, "ch1"),
        make_chunk("book.md", &["Chapter 1", "Intro"], None, "intro1"),
        make_chunk("book.md", &["Chapter 2"], None, "ch2"),
        make_chunk("book.md", &["Chapter 2", "Intro"], None, "intro2"),
    ];
    let jsonl = input_chunks
        .iter()
        .map(|c| serde_json::to_string(c).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(&chunks_path, &jsonl).unwrap();

    std::fs::write(
        &toc_path,
        r#"{
            "Chapter 1": 1,
            "Intro": 2,
            "Chapter 2": 10,
            "Intro": 11
        }"#,
    )
    .unwrap();

    // File -> file (pretty JSON), stdout stays empty, summary printed to stderr.
    md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "pages",
            "update",
            "chunks.jsonl",
            "--toc",
            "toc.json",
            "-o",
            "updated.json",
            "--format",
            "json",
            "--pretty",
        ])
        .assert()
        .success()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("matched: 4"));

    let updated: Vec<Chunk> =
        serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    assert_eq!(
        updated
            .iter()
            .map(|c| c.metadata.page_number)
            .collect::<Vec<_>>(),
        vec![Some(1), Some(2), Some(10), Some(11)]
    );

    // Stdin -> stdout pipe (JSONL): stdout is strictly parseable JSONL, stats go to stderr.
    let output = md2rag_cmd()
        .current_dir(dir.path())
        .args(["pages", "update", "-", "--toc", "toc.json"])
        .write_stdin(jsonl)
        .assert()
        .success()
        .stderr(predicate::str::contains("pages update:"))
        .get_output()
        .stdout
        .clone();

    let stdout_str = String::from_utf8(output).unwrap();
    let piped_chunks: Vec<Chunk> = stdout_str
        .lines()
        .map(|line| serde_json::from_str(line).expect("pure JSONL on stdout"))
        .collect();
    assert_eq!(piped_chunks.len(), 4);
    assert_eq!(piped_chunks[3].metadata.page_number, Some(11));
}

#[test]
fn cli_pages_audit_human_json_and_strict_exit_codes() {
    let dir = TempDir::new().unwrap();
    let clean_path = dir.path().join("clean.jsonl");
    let bad_path = dir.path().join("bad.jsonl");

    let clean_chunks = [
        make_chunk("doc.md", &["Ch 1"], Some(1), "a"),
        make_chunk("doc.md", &["Ch 2"], Some(5), "b"),
    ];
    let clean_jsonl = clean_chunks
        .iter()
        .map(|c| serde_json::to_string(c).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(&clean_path, &clean_jsonl).unwrap();

    let bad_chunks = [
        make_chunk("doc.md", &["Ch 1"], Some(10), "a"),
        make_chunk("doc.md", &["Ch 2"], Some(5), "b"),
        make_chunk("doc.md", &["Ch 3"], None, "c"),
    ];
    let bad_jsonl = bad_chunks
        .iter()
        .map(|c| serde_json::to_string(c).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(&bad_path, &bad_jsonl).unwrap();

    // Clean audit with --strict exits 0
    md2rag_cmd()
        .current_dir(dir.path())
        .args(["pages", "audit", "clean.jsonl", "--strict"])
        .assert()
        .success()
        .stdout(predicate::str::contains("0 issue(s)"))
        .stderr(predicate::str::is_empty());

    // Bad audit human output (without --strict exits 0)
    md2rag_cmd()
        .current_dir(dir.path())
        .args(["pages", "audit", "bad.jsonl"])
        .assert()
        .success()
        .stdout(predicate::str::contains("page_regression"))
        .stdout(predicate::str::contains("missing_page"))
        .stderr(predicate::str::is_empty());

    // Bad audit with --json (from stdin '-')
    let json_out = md2rag_cmd()
        .current_dir(dir.path())
        .args(["pages", "audit", "-", "--json"])
        .write_stdin(bad_jsonl)
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let report: PageAuditReport = serde_json::from_slice(&json_out).expect("valid audit JSON");
    assert_eq!(report.total_chunks, 3);
    assert_eq!(report.issue_count, 2);
    assert_eq!(report.issues[0].kind, PageIssueKind::PageRegression);
    assert_eq!(report.issues[1].kind, PageIssueKind::MissingPage);

    // Bad audit with --strict exits non-zero
    md2rag_cmd()
        .current_dir(dir.path())
        .args(["pages", "audit", "bad.jsonl", "--strict"])
        .assert()
        .failure()
        .stdout(predicate::str::contains("2 issue(s)"))
        .stderr(predicate::str::contains("validation error"));

    // Invalid --max-consecutive 0 fails closed
    md2rag_cmd()
        .current_dir(dir.path())
        .args(["pages", "audit", "clean.jsonl", "--max-consecutive", "0"])
        .assert()
        .failure()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("max_consecutive"));
}
