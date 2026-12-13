use std::collections::BTreeMap;

use assert_cmd::Command;
use md2rag::{
    audit_chunk_pages, content_hash, deterministic_chunk_id_with_occurrence, parse_toc_str,
    update_chunk_pages, write_chunks, Chunk, ChunkMetadata, Locale, Md2RagError, OutputFormat,
    PageAuditOptions, PageAuditReport, PageIssueKind, PageUpdateOptions, TocEntry,
};
use tempfile::TempDir;

fn make_chunk(
    source: &str,
    heading_path: &[&str],
    occurrence: usize,
    page_number: Option<u32>,
    text: &str,
) -> Chunk {
    let path: Vec<String> = heading_path.iter().map(|s| (*s).to_string()).collect();
    let mut headings = BTreeMap::new();
    for (idx, h) in path.iter().enumerate() {
        headings.insert(format!("h{}", idx + 1), h.clone());
    }
    Chunk {
        id: deterministic_chunk_id_with_occurrence(source, &path, occurrence, 0),
        text: text.to_string(),
        original_text: None,
        content_hash: content_hash(text),
        token_count: text.split_whitespace().count().max(1),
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
// Fix 3 (Red -> Green): Locale support in pages audit (API + CLI)
// ============================================================================

#[test]
fn fix3_audit_locale_tr_catches_turkish_ghost_duplicates_and_avoids_false_positives() {
    // 1. `IĞDIR` vs `ığdır` and `İSTANBUL` vs `istanbul` under different chapters on same page.
    let chunks_igdir = vec![
        make_chunk("tr.md", &["Bölüm 1", "IĞDIR"], 0, Some(10), "Birinci metin"),
        make_chunk("tr.md", &["Bölüm 2", "ığdır"], 0, Some(10), "İkinci metin"),
    ];

    // Under Locale::Default, `I` folds to `i` while `ı` stays `ı` -> GhostDuplicate is MISSED.
    let default_report = audit_chunk_pages(&chunks_igdir, &PageAuditOptions::default()).unwrap();
    assert!(
        !default_report
            .issues
            .iter()
            .any(|i| i.kind == PageIssueKind::GhostDuplicate),
        "Locale::Default cannot fold Turkish dotless I/ı into a match"
    );

    // Under Locale::Tr, `IĞDIR` and `ığdır` fold identically -> GhostDuplicate IS caught!
    let tr_opts = PageAuditOptions {
        locale: Locale::Tr,
        ..PageAuditOptions::default()
    };
    let tr_report = audit_chunk_pages(&chunks_igdir, &tr_opts).unwrap();
    assert!(
        tr_report
            .issues
            .iter()
            .any(|i| i.kind == PageIssueKind::GhostDuplicate),
        "expected GhostDuplicate for IĞDIR vs ığdır under Locale::Tr, got: {:?}",
        tr_report.issues
    );

    // 2. `İSTANBUL` vs `istanbul` under Locale::Tr.
    let chunks_istanbul = vec![
        make_chunk(
            "tr.md",
            &["Kısım 1", "İSTANBUL"],
            0,
            Some(20),
            "Birinci metin",
        ),
        make_chunk(
            "tr.md",
            &["Kısım 2", "istanbul"],
            0,
            Some(20),
            "İkinci metin",
        ),
    ];
    let ist_report = audit_chunk_pages(&chunks_istanbul, &tr_opts).unwrap();
    assert!(ist_report
        .issues
        .iter()
        .any(|i| i.kind == PageIssueKind::GhostDuplicate));

    // 3. Same top-level Turkish chapter with different case (`IĞDIR` vs `ığdır`) on the same page
    // must NOT trigger a false ChapterStall under Locale::Tr.
    let same_chapter = vec![
        make_chunk("tr.md", &["IĞDIR", "Giriş"], 0, Some(15), "Paragraf 1"),
        make_chunk("tr.md", &["ığdır", "Gelişme"], 0, Some(15), "Paragraf 2"),
    ];
    let same_chapter_tr = audit_chunk_pages(&same_chapter, &tr_opts).unwrap();
    assert_eq!(
        same_chapter_tr.issue_count, 0,
        "IĞDIR and ığdır are the same chapter under Locale::Tr, got: {:?}",
        same_chapter_tr.issues
    );

    // 4. Distinct Turkish words `ILK` (ılk) vs `İLK` (ilk) under different chapters on same page
    // must NOT falsely collide as GhostDuplicate under Locale::Tr.
    let distinct_tr = vec![
        make_chunk("tr.md", &["Bölüm 1", "ILK"], 0, Some(30), "Metin 1"),
        make_chunk("tr.md", &["Bölüm 2", "İLK"], 0, Some(30), "Metin 2"),
    ];
    let distinct_report = audit_chunk_pages(&distinct_tr, &tr_opts).unwrap();
    assert!(
        !distinct_report
            .issues
            .iter()
            .any(|i| i.kind == PageIssueKind::GhostDuplicate),
        "ILK and İLK are distinct in Turkish and must not trigger GhostDuplicate"
    );
}

#[test]
fn fix3_cli_pages_audit_locale_tr_catches_turkish_ghost_duplicates() {
    let dir = TempDir::new().unwrap();
    let chunks_path = dir.path().join("tr_chunks.jsonl");
    let chunks = vec![
        make_chunk(
            "book.md",
            &["Bölüm 1", "IĞDIR"],
            0,
            Some(10),
            "Bölüm 1 metin",
        ),
        make_chunk(
            "book.md",
            &["Bölüm 2", "ığdır"],
            0,
            Some(10),
            "Bölüm 2 metin",
        ),
    ];
    write_chunks(&chunks, Some(&chunks_path), OutputFormat::Jsonl, false).unwrap();

    let output = Command::cargo_bin("md2rag")
        .unwrap()
        .args([
            "pages",
            "audit",
            chunks_path.to_str().unwrap(),
            "--locale",
            "tr",
            "--json",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "expected pages audit --locale tr to succeed, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: PageAuditReport = serde_json::from_slice(&output.stdout).unwrap();
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.kind == PageIssueKind::GhostDuplicate),
        "expected GhostDuplicate for IĞDIR vs ığdır with --locale tr, got: {:?}",
        report.issues
    );
}

// ============================================================================
// 200+ Entry Large-Book TOC & Audit Stress Test
// ============================================================================

#[test]
fn large_book_220_entry_toc_with_repeated_subheadings_assigns_exact_pages_and_audits_clean() {
    let repeated_subheadings = [
        "Giriş",
        "a) Tanım",
        "b) Örnek",
        "I. Kısım",
        "II. Kısım",
        "III. Kısım",
        "Değerlendirme",
        "Tartışma",
        "Özet",
        "Sorular",
    ];

    let mut toc: Vec<TocEntry> = Vec::with_capacity(220);
    let mut chunks: Vec<Chunk> = Vec::with_capacity(200);
    let mut expected_pages: Vec<u32> = Vec::with_capacity(200);

    let mut page_cursor: u32 = 1;
    for ch in 1..=20u32 {
        let chapter_title = format!("Bölüm {ch}: Konu {ch}");
        toc.push(TocEntry {
            title: chapter_title.clone(),
            page: page_cursor,
        });

        for (sub_idx, &sub_title) in repeated_subheadings.iter().enumerate() {
            let sub_page = page_cursor + (sub_idx as u32) * 2 + 1;
            toc.push(TocEntry {
                title: sub_title.to_string(),
                page: sub_page,
            });
            chunks.push(make_chunk(
                "buyuk_kitap.md",
                &[&chapter_title, sub_title],
                0,
                None,
                &format!("Bölüm {ch} / {sub_title} içeriği."),
            ));
            expected_pages.push(sub_page);
        }

        page_cursor += 25;
    }

    assert_eq!(toc.len(), 220);
    assert_eq!(chunks.len(), 200);

    let update_opts = PageUpdateOptions {
        locale: Locale::Tr,
        overwrite_existing: false,
        fallback_to_floor: false,
        sort_by_page: false,
    };
    let update_report = update_chunk_pages(&mut chunks, &toc, &update_opts);
    assert_eq!(update_report.total_chunks, 200);
    assert_eq!(update_report.matched_chunks, 200);
    assert_eq!(update_report.unmatched_chunks, 0);
    assert_eq!(update_report.fallback_chunks, 0);

    for (idx, (chunk, &expected)) in chunks.iter().zip(&expected_pages).enumerate() {
        assert_eq!(
            chunk.metadata.page_number,
            Some(expected),
            "wrong page at chunk {idx} ({:?})",
            chunk.metadata.heading_path
        );
    }

    let audit_report = audit_chunk_pages(
        &chunks,
        &PageAuditOptions {
            max_consecutive: 3,
            locale: Locale::Tr,
        },
    )
    .unwrap();
    assert_eq!(
        audit_report.issue_count, 0,
        "expected zero audit issues on 200-chunk book, got: {:?}",
        audit_report.issues
    );
}

// ============================================================================
// Interleaved Multi-Source Chunks (Update + Audit Isolation)
// ============================================================================

#[test]
fn interleaved_multi_source_chunks_have_zero_cross_source_leakage() {
    let toc = vec![
        TocEntry {
            title: "Chapter 1".to_string(),
            page: 1,
        },
        TocEntry {
            title: "Intro".to_string(),
            page: 5,
        },
        TocEntry {
            title: "Chapter 2".to_string(),
            page: 40,
        },
        TocEntry {
            title: "Intro".to_string(),
            page: 45,
        },
        TocEntry {
            title: "Chapter 3".to_string(),
            page: 80,
        },
    ];

    // Interleaved stream: [A1, B1, A2, B2, A3, B3] where A and B progress independently.
    let mut chunks = vec![
        make_chunk("bookA.md", &["Chapter 2", "Intro"], 0, None, "A ch2 intro"),
        make_chunk("bookB.md", &["Chapter 1", "Intro"], 0, None, "B ch1 intro"),
        make_chunk("bookA.md", &["Chapter 3"], 0, None, "A ch3"),
        make_chunk("bookB.md", &["Chapter 2", "Intro"], 0, None, "B ch2 intro"),
        make_chunk("bookA.md", &["Chapter 3"], 1, None, "A ch3 part 2"),
        make_chunk("bookB.md", &["Chapter 3"], 0, None, "B ch3"),
    ];

    let report = update_chunk_pages(&mut chunks, &toc, &PageUpdateOptions::default());
    assert_eq!(report.sources_processed, 2);
    assert_eq!(report.matched_chunks, 6);

    // bookA starts at Chapter 2 -> page 45, then Chapter 3 -> page 80, 80.
    assert_eq!(chunks[0].metadata.page_number, Some(45));
    assert_eq!(chunks[2].metadata.page_number, Some(80));
    assert_eq!(chunks[4].metadata.page_number, Some(80));

    // bookB starts independently at Chapter 1 -> page 5, then Chapter 2 -> 45, then Chapter 3 -> 80.
    assert_eq!(chunks[1].metadata.page_number, Some(5));
    assert_eq!(chunks[3].metadata.page_number, Some(45));
    assert_eq!(chunks[5].metadata.page_number, Some(80));

    // Auditing the interleaved stream must report ZERO regressions, ZERO chapter stalls,
    // ZERO ghost duplicates (even though both books have "Intro" on page 45 under different order!),
    // and ZERO repetition streaks.
    let audit = audit_chunk_pages(
        &chunks,
        &PageAuditOptions {
            max_consecutive: 2,
            locale: Locale::Default,
        },
    )
    .unwrap();
    assert_eq!(audit.sources_audited, 2);
    assert_eq!(
        audit.issue_count, 0,
        "interleaved sources should not leak state: {:?}",
        audit.issues
    );

    // Verify sort_by_page works cleanly on non-contiguous interleaved source slots.
    let mut unsorted = vec![
        make_chunk("bookA.md", &["Ch2"], 0, Some(50), "A late"),
        make_chunk("bookB.md", &["Ch2"], 0, Some(90), "B late"),
        make_chunk("bookA.md", &["Ch1"], 0, Some(10), "A early"),
        make_chunk("bookB.md", &["Ch1"], 0, Some(20), "B early"),
    ];
    let sort_opts = PageUpdateOptions {
        sort_by_page: true,
        ..PageUpdateOptions::default()
    };
    update_chunk_pages(&mut unsorted, &toc, &sort_opts);
    // bookA's slots (0, 2) sorted: 10, 50; bookB's slots (1, 3) sorted: 20, 90.
    assert_eq!(unsorted[0].metadata.page_number, Some(10));
    assert_eq!(unsorted[1].metadata.page_number, Some(20));
    assert_eq!(unsorted[2].metadata.page_number, Some(50));
    assert_eq!(unsorted[3].metadata.page_number, Some(90));
}

// ============================================================================
// Streak Boundaries
// ============================================================================

#[test]
fn streak_boundaries_exact_threshold_multiple_streaks_and_missing_page_reset() {
    let opts = PageAuditOptions {
        max_consecutive: 3,
        locale: Locale::Default,
    };

    // 1. streak == max_consecutive (3) -> 0 issues.
    let at_limit = vec![
        make_chunk("doc.md", &["Ch1"], 0, Some(5), "a"),
        make_chunk("doc.md", &["Ch1"], 1, Some(5), "b"),
        make_chunk("doc.md", &["Ch1"], 2, Some(5), "c"),
    ];
    let r_limit = audit_chunk_pages(&at_limit, &opts).unwrap();
    assert_eq!(r_limit.issue_count, 0);

    // 2. streak == max_consecutive + 1 (4) -> exactly 1 ExcessiveRepetition.
    let over_limit = vec![
        make_chunk("doc.md", &["Ch1"], 0, Some(5), "a"),
        make_chunk("doc.md", &["Ch1"], 1, Some(5), "b"),
        make_chunk("doc.md", &["Ch1"], 2, Some(5), "c"),
        make_chunk("doc.md", &["Ch1"], 3, Some(5), "d"),
    ];
    let r_over = audit_chunk_pages(&over_limit, &opts).unwrap();
    assert_eq!(r_over.issue_count, 1);
    assert_eq!(r_over.issues[0].kind, PageIssueKind::ExcessiveRepetition);
    assert_eq!(r_over.issues[0].page_number, Some(5));
    assert_eq!(r_over.issues[0].chunk_index, 3);

    // 3. Multiple separate streaks in one document report each streak, and a missing page resets streak.
    let multi_streak = vec![
        // Streak 1: page 10 x 4 -> ExcessiveRepetition
        make_chunk("doc.md", &["Ch1"], 0, Some(10), "1"),
        make_chunk("doc.md", &["Ch1"], 1, Some(10), "2"),
        make_chunk("doc.md", &["Ch1"], 2, Some(10), "3"),
        make_chunk("doc.md", &["Ch1"], 3, Some(10), "4"),
        // Interrupted by page 11 x 2, then missing page None (resets streak), then page 11 x 2 -> NO repetition issue for page 11!
        make_chunk("doc.md", &["Ch1"], 4, Some(11), "5"),
        make_chunk("doc.md", &["Ch1"], 5, Some(11), "6"),
        make_chunk("doc.md", &["Ch1"], 6, None, "missing"),
        make_chunk("doc.md", &["Ch1"], 7, Some(11), "7"),
        make_chunk("doc.md", &["Ch1"], 8, Some(11), "8"),
        // Streak 2 at EOF: page 12 x 5 -> ExcessiveRepetition
        make_chunk("doc.md", &["Ch1"], 9, Some(12), "9"),
        make_chunk("doc.md", &["Ch1"], 10, Some(12), "10"),
        make_chunk("doc.md", &["Ch1"], 11, Some(12), "11"),
        make_chunk("doc.md", &["Ch1"], 12, Some(12), "12"),
        make_chunk("doc.md", &["Ch1"], 13, Some(12), "13"),
    ];

    let r_multi = audit_chunk_pages(&multi_streak, &opts).unwrap();
    let rep_pages: Vec<Option<u32>> = r_multi
        .issues
        .iter()
        .filter(|i| i.kind == PageIssueKind::ExcessiveRepetition)
        .map(|i| i.page_number)
        .collect();
    let missing_count = r_multi
        .issues
        .iter()
        .filter(|i| i.kind == PageIssueKind::MissingPage)
        .count();
    assert_eq!(rep_pages, vec![Some(10), Some(12)]);
    assert_eq!(missing_count, 1);
}

// ============================================================================
// TOC Validation Matrix
// ============================================================================

#[test]
fn toc_validation_matrix_max_u32_succeeds_and_all_invalid_shapes_fail_closed() {
    // u32::MAX succeeds in both object and array formats.
    let max_u32_obj = format!("{{\"End\": {}}}", u32::MAX);
    let parsed_obj = parse_toc_str(&max_u32_obj).expect("u32::MAX should succeed");
    assert_eq!(parsed_obj[0].page, u32::MAX);

    let max_u32_arr = format!("[{{\"title\": \"End\", \"page\": {}}}]", u32::MAX);
    let parsed_arr = parse_toc_str(&max_u32_arr).expect("u32::MAX array should succeed");
    assert_eq!(parsed_arr[0].page, u32::MAX);

    let invalid_cases = [
        // u64::MAX overflows u32
        format!("{{\"Overflow\": {}}}", u64::MAX),
        // u32::MAX + 1 overflows u32
        format!("{{\"OverflowPlus1\": {}}}", u64::from(u32::MAX) + 1),
        // floats
        r#"{"Float": 12.5}"#.to_string(),
        r#"{"FloatZero": 12.0}"#.to_string(),
        // non-numeric types
        r#"{"Str": "12"}"#.to_string(),
        r#"{"Null": null}"#.to_string(),
        r#"{"Bool": true}"#.to_string(),
        // non-positive
        r#"{"Zero": 0}"#.to_string(),
        r#"{"Neg": -1}"#.to_string(),
        // whitespace-only keys & duplicate whitespace keys
        r#"{"   ": 5}"#.to_string(),
        r#"{"Valid": 1, "  ": 2, "  ": 3}"#.to_string(),
        // empty structures
        r#"{}"#.to_string(),
        r#"[]"#.to_string(),
        r#"   "#.to_string(),
        // unknown field in array item
        r#"[{"title": "A", "page": 1, "extra": true}]"#.to_string(),
    ];

    for raw in &invalid_cases {
        let err = parse_toc_str(raw).unwrap_err();
        assert!(
            matches!(err, Md2RagError::Validation(_) | Md2RagError::Parse(_)),
            "expected Validation/Parse error for invalid TOC {raw:?}, got: {err:?}"
        );
    }
}

// ============================================================================
// Preamble Chunks Mixed With Headed Chunks
// ============================================================================

#[test]
fn preamble_chunks_mixed_with_headed_chunks_in_update_and_audit() {
    let toc = vec![
        TocEntry {
            title: "Chapter 1".to_string(),
            page: 10,
        },
        TocEntry {
            title: "Chapter 2".to_string(),
            page: 25,
        },
    ];

    // Preamble (empty heading_path) before Chapter 1, plus an unheaded chunk between chapters.
    let mut chunks = vec![
        make_chunk("book.md", &[], 0, None, "Cover preamble text"),
        make_chunk("book.md", &["Chapter 1"], 0, None, "Ch1 body"),
        make_chunk("book.md", &[], 1, None, "Unheaded interlude"),
        make_chunk("book.md", &["Chapter 2"], 0, None, "Ch2 body"),
    ];

    // Without fallback_to_floor: preambles stay unmatched (None), headed chunks match cleanly.
    let r1 = update_chunk_pages(&mut chunks, &toc, &PageUpdateOptions::default());
    assert_eq!(r1.matched_chunks, 2);
    assert_eq!(r1.unmatched_chunks, 2);
    assert_eq!(chunks[0].metadata.page_number, None);
    assert_eq!(chunks[1].metadata.page_number, Some(10));
    assert_eq!(chunks[2].metadata.page_number, None);
    assert_eq!(chunks[3].metadata.page_number, Some(25));

    // With fallback_to_floor + overwrite_existing: initial preamble has floor 0 -> still None;
    // middle unheaded chunk falls back to floor 10!
    let r2 = update_chunk_pages(
        &mut chunks,
        &toc,
        &PageUpdateOptions {
            overwrite_existing: true,
            fallback_to_floor: true,
            ..PageUpdateOptions::default()
        },
    );
    assert_eq!(r2.matched_chunks, 2);
    assert_eq!(r2.fallback_chunks, 1);
    assert_eq!(r2.unmatched_chunks, 1);
    assert_eq!(chunks[0].metadata.page_number, None);
    assert_eq!(chunks[1].metadata.page_number, Some(10));
    assert_eq!(chunks[2].metadata.page_number, Some(10));
    assert_eq!(chunks[3].metadata.page_number, Some(25));

    // Audit: preamble with None -> MissingPage; unheaded interlude on page 10 does NOT trigger
    // false ChapterStall or GhostDuplicate.
    let audit = audit_chunk_pages(&chunks, &PageAuditOptions::default()).unwrap();
    assert_eq!(audit.issue_count, 1);
    assert_eq!(audit.issues[0].kind, PageIssueKind::MissingPage);
    assert_eq!(audit.issues[0].chunk_index, 0);
}
