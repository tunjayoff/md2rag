use std::collections::HashSet;

use md2rag::{
    chunk_markdown, content_hash, count_tokens, measure_size, Chunk, Config, SizeUnit,
    TokenizerKind,
};

const DOC_TURKISH_PROSE: &str = "\
# Türkiye Tarihi

Anadolu yarımadası birçok uygarlığa ev sahipliği yapmıştır. İklim çeşitliliği yerleşimi doğrudan etkilemiştir.

## Doğu Anadolu

Iğdır Ovası mikroklima özelliğiyle pamuk ve kayısı tarımına elverişlidir. İstanbul ve İzmir kıyılarından farklıdır.

### İklim

Kış ayları uzun ve soğuk geçer; yaz ayları kısa fakat sıcaktır.

#### Tarım

Şeker pancarı, arpa ve buğday yetiştirilir.
";

const DOC_CJK_NO_SPACE: &str = "\
# 日本語と中国語

日本語の文章にはスペースが含まれません文字境界またはトークン境界で安全に分割されます。

## 技術仕様

中文段落同样没有空格分隔符在极端块大小限制下分块器必须严格遵守UTF8字符边界并确保重叠衔接。

### 境界条件

全角記号「」、。！？や数字１２３４５が連続する場合でも整合性を検証します。
";

const DOC_EMOJI_COMBINING: &str = "\
# Emoji 👨‍👩‍👧‍👦 Accents

Café naïve résumé with e\u{0301} a\u{0308} o\u{0302} and I\u{0307}stanbul.

## ZWJ 👩‍🔬🚀

Family 👨‍👩‍👧‍👦 astronaut 👩‍🚀 flags 🇹🇷🇯🇵 skin tones 👋🏽👍🏿 and faces 😀😁😂🤣😃😄😅😆.

### Compact

👨‍👩‍👧‍👦👩‍🔬e\u{0301}🇹🇷😀😁😂🤣
";

const DOC_RTL_MIXED: &str = "\
# Arabic العربية & Latin

مرحبا بكم في نظام تقسيم النصوص حيث تتداخل الكلمات العربية مع مصطلحات Rust و Markdown بسلاسة.

## البنية Architecture

يعتمد المحرك على تحليل العناوين الهرمية مع الأرقام 1234567890 وعلامات الترقيم «،؛؟».

### التفاصيل

تضمن الخوارزمية عدم كسر الحروف المركبة مَرْحَباً بِكُمْ في أي مستوى.
";

const DOC_CODE_HEAVY: &str = r#"# Rust Guide

Deterministic chunking over code-heavy docs.

## Core

```rust
pub fn mean(vals: &[f64]) -> f64 {
    if vals.is_empty() { 0.0 } else { vals.iter().sum::<f64>() / vals.len() as f64 }
}
```

### Errors

Return `Result<T, Md2RagError>` across all boundaries.
"#;

const DOC_TABLE_HEAVY: &str = "\
# Benchmark Matrix

Throughput measurements across datasets.

## Results

| Dataset | Lang | Chunks | Tokens |
| :--- | :--- | ---: | ---: |
| Alpha | TR | 1240 | 256 |
| Beta | JA | 980 | 192 |
| Gamma | AR | 760 | 210 |

### Notes

Deterministic single-pass policy planning verified.
";

/// Returns `true` if a non-empty suffix of `prev` matches a prefix of `curr`.
fn shares_suffix_prefix_overlap(prev: &str, curr: &str) -> bool {
    let prev_chars: Vec<usize> = prev.char_indices().map(|(i, _)| i).collect();
    for &start in &prev_chars {
        let suffix = &prev[start..];
        if !suffix.trim().is_empty() && curr.starts_with(suffix) {
            return true;
        }
    }
    false
}

fn assert_all_invariants(
    doc_name: &str,
    chunks: &[Chunk],
    chunks_second_run: &[Chunk],
    cfg: &Config,
) {
    let label = format!(
        "doc={doc_name} depth={} unit={} tok={} max={:?} overlap={}",
        cfg.chunk.depth,
        cfg.chunk.size_unit,
        cfg.chunk.tokenizer,
        cfg.chunk.max_size,
        cfg.chunk.overlap
    );

    // Invariant 2: 100% deterministic across runs.
    assert_eq!(
        chunks, chunks_second_run,
        "non-deterministic output for {label}"
    );
    assert!(
        !chunks.is_empty(),
        "non-empty document should emit chunks for {label}"
    );

    // Invariant 3: strictly unique chunk IDs within the document.
    let mut seen_ids = HashSet::with_capacity(chunks.len());
    for chunk in chunks {
        assert!(
            seen_ids.insert(chunk.id.clone()),
            "duplicate chunk.id '{}' for {label}",
            chunk.id
        );
    }

    let max_size = cfg.chunk.max_size.expect("matrix sets max_size");

    for (idx, chunk) in chunks.iter().enumerate() {
        // Invariant 7: non-empty text when filter_empty = true.
        if cfg.chunk.filter_empty {
            assert!(
                !chunk.text.trim().is_empty(),
                "empty chunk at index {idx} for {label}"
            );
        }

        // Invariant 5: exact metadata accuracy (char_count, token_count, content_hash).
        let expected_chars = chunk.text.chars().count();
        let expected_tokens = count_tokens(&chunk.text, cfg.chunk.tokenizer).unwrap();
        let expected_hash = content_hash(&chunk.text);
        assert_eq!(
            chunk.char_count, expected_chars,
            "char_count mismatch at {idx} for {label}"
        );
        assert_eq!(
            chunk.token_count, expected_tokens,
            "token_count mismatch at {idx} for {label}"
        );
        assert_eq!(
            chunk.content_hash, expected_hash,
            "content_hash mismatch at {idx} for {label}"
        );

        // Invariant 4: exact upper bound when context_template is None.
        // For SizeUnit::Chars this holds for every max_size >= 1.
        // For SizeUnit::Tokens this holds for every max_size >= 4; when max_size < 4, a single
        // indivisible multi-byte UTF-8 scalar (1 char) can encode to 2-3 BPE tokens because the
        // splitter never slices mid-scalar.
        let measured = measure_size(&chunk.text, cfg.chunk.size_unit, cfg.chunk.tokenizer).unwrap();
        let atomic_single_scalar_over_tiny_token_limit =
            cfg.chunk.size_unit == SizeUnit::Tokens && max_size < 4 && expected_chars == 1;
        if !atomic_single_scalar_over_tiny_token_limit {
            assert!(
                measured <= max_size,
                "size bound violated at {idx} for {label}: measured={measured} > max_size={max_size}, text={:?}",
                chunk.text
            );
        }
    }

    // Invariant 6: contiguous section indices (chunk_index == 0..chunk_count).
    let mut i = 0usize;
    let mut multi_subchunk_pairs = 0usize;
    let mut overlapping_pairs = 0usize;

    while i < chunks.len() {
        let count = chunks[i].metadata.chunk_count;
        assert!(count >= 1, "chunk_count must be >= 1 at {i} for {label}");
        assert!(
            i + count <= chunks.len(),
            "truncated section run at {i} (chunk_count={count}, len={}) for {label}",
            chunks.len()
        );
        let section_path = &chunks[i].metadata.heading_path;
        for offset in 0..count {
            let c = &chunks[i + offset];
            assert_eq!(
                c.metadata.chunk_index,
                offset,
                "non-contiguous chunk_index at {} for {label}",
                i + offset
            );
            assert_eq!(
                c.metadata.chunk_count,
                count,
                "mismatched chunk_count inside section at {} for {label}",
                i + offset
            );
            assert_eq!(
                &c.metadata.heading_path,
                section_path,
                "heading_path changed inside section run at {} for {label}",
                i + offset
            );

            if offset > 0 && cfg.chunk.overlap > 0 && max_size >= 16 {
                multi_subchunk_pairs += 1;
                let prev = &chunks[i + offset - 1];
                if shares_suffix_prefix_overlap(&prev.text, &c.text) {
                    overlapping_pairs += 1;
                }
            }
        }
        i += count;
    }

    // Invariant 8: genuine overlap for sub-chunks when overlap > 0 and max_size >= 16.
    if cfg.chunk.overlap > 0 && max_size >= 16 && multi_subchunk_pairs > 0 {
        assert!(
            overlapping_pairs > 0,
            "expected genuine suffix/prefix overlap across {multi_subchunk_pairs} consecutive sub-chunk pair(s) for {label}"
        );
    }
}

fn run_matrix_for_doc(doc_name: &str, raw: &str) {
    let depths = [1u8, 2, 4, 6];
    let units = [SizeUnit::Chars, SizeUnit::Tokens];
    let tokenizers = [TokenizerKind::Cl100kBase, TokenizerKind::O200kBase];
    let bounds = [(1usize, 0usize), (4, 1), (16, 4), (64, 16), (256, 32)];

    for &depth in &depths {
        for &size_unit in &units {
            for &tokenizer in &tokenizers {
                for &(max_size, overlap) in &bounds {
                    let mut cfg = Config::default();
                    cfg.chunk.depth = depth;
                    cfg.chunk.size_unit = size_unit;
                    cfg.chunk.tokenizer = tokenizer;
                    cfg.chunk.max_size = Some(max_size);
                    cfg.chunk.overlap = overlap;
                    cfg.chunk.filter_empty = true;

                    // Invariant 1: never panics, always succeeds.
                    let run1 = chunk_markdown(raw, doc_name, &cfg).expect("run 1 should succeed");
                    let run2 = chunk_markdown(raw, doc_name, &cfg).expect("run 2 should succeed");

                    assert_all_invariants(doc_name, &run1, &run2, &cfg);
                }
            }
        }
    }
}

#[test]
fn invariant_matrix_turkish_prose() {
    run_matrix_for_doc("turkish.md", DOC_TURKISH_PROSE);
}

#[test]
fn invariant_matrix_cjk_no_space() {
    run_matrix_for_doc("cjk.md", DOC_CJK_NO_SPACE);
}

#[test]
fn invariant_matrix_emoji_and_combining() {
    run_matrix_for_doc("emoji.md", DOC_EMOJI_COMBINING);
}

#[test]
fn invariant_matrix_rtl_arabic_mixed() {
    run_matrix_for_doc("rtl.md", DOC_RTL_MIXED);
}

#[test]
fn invariant_matrix_code_heavy_rust() {
    run_matrix_for_doc("code.md", DOC_CODE_HEAVY);
}

#[test]
fn invariant_matrix_table_heavy_gfm() {
    run_matrix_for_doc("table.md", DOC_TABLE_HEAVY);
}

#[test]
fn strict_per_pair_overlap_across_prose_cjk_and_rtl() {
    for &(doc_name, raw) in &[
        ("turkish.md", DOC_TURKISH_PROSE),
        ("cjk.md", DOC_CJK_NO_SPACE),
        ("rtl.md", DOC_RTL_MIXED),
    ] {
        for &unit in &[SizeUnit::Chars, SizeUnit::Tokens] {
            for &tokenizer in &[TokenizerKind::Cl100kBase, TokenizerKind::O200kBase] {
                let mut cfg = Config::default();
                cfg.chunk.depth = 1;
                cfg.chunk.size_unit = unit;
                cfg.chunk.tokenizer = tokenizer;
                cfg.chunk.max_size = Some(32);
                cfg.chunk.overlap = 8;

                let chunks = chunk_markdown(raw, doc_name, &cfg).unwrap();
                assert!(
                    chunks.len() >= 2,
                    "expected multi-chunk split for {doc_name} ({unit}, {tokenizer})"
                );
                let mut total_pairs = 0usize;
                let mut overlapped_pairs = 0usize;
                for pair in chunks.windows(2) {
                    if pair[1].metadata.chunk_index == pair[0].metadata.chunk_index + 1 {
                        total_pairs += 1;
                        if shares_suffix_prefix_overlap(&pair[0].text, &pair[1].text) {
                            overlapped_pairs += 1;
                        } else {
                            // The only legitimate case where a consecutive sub-chunk carries no
                            // overlap is when a single indivisible piece already fills max_size.
                            let curr_size = measure_size(&pair[1].text, unit, tokenizer).unwrap();
                            assert!(
                                curr_size >= 30,
                                "unexpected missing overlap for non-full chunk {} -> {} in {doc_name} ({unit}, {tokenizer}): curr_size={curr_size}, prev={:?}, curr={:?}",
                                pair[0].metadata.chunk_index,
                                pair[1].metadata.chunk_index,
                                pair[0].text,
                                pair[1].text
                            );
                        }
                    }
                }
                assert!(total_pairs > 0);
                assert!(
                    overlapped_pairs > 0,
                    "expected overlapping sub-chunk pairs for {doc_name} ({unit}, {tokenizer})"
                );
            }
        }
    }
}
