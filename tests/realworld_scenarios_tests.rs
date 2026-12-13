use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::Path;
use std::process::{Command as StdCommand, Stdio};
use std::sync::{Arc, Mutex};

use assert_cmd::Command;
use md2rag::{
    audit_chunk_pages, chunk_markdown, decode_embedding_f32, deterministic_chunk_id, read_chunks,
    Chunk, ChunkMetadata, Config, ElementPolicy, InspectReport, OutputFormat, PageAuditOptions,
    PageAuditReport, PageIssueKind, SizeUnit, UploadReport,
};
use predicates::prelude::*;
use rusqlite::Connection;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

fn md2rag_cmd() -> Command {
    Command::cargo_bin("md2rag").expect("binary md2rag should build")
}

fn md2rag_bin_path() -> std::path::PathBuf {
    assert_cmd::cargo::cargo_bin("md2rag")
}

#[derive(Debug, Clone)]
struct RecordedRequest {
    method: String,
    path: String,
    body: String,
}

struct MockEmbedServer {
    base_url: String,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for MockEmbedServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

impl MockEmbedServer {
    async fn start(dim: usize) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind local mock listener");
        let addr = listener.local_addr().expect("local addr");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = Arc::clone(&requests);

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let reqs_inner = Arc::clone(&reqs_clone);
                tokio::spawn(async move {
                    if let Some(req) = read_http_request(&mut stream).await {
                        let response_body = if req.method == "POST" && req.path == "/v1/embeddings"
                        {
                            let parsed: Value =
                                serde_json::from_str(&req.body).expect("valid embed JSON");
                            let inputs = parsed["input"].as_array().expect("input array");
                            let data: Vec<Value> = inputs
                                .iter()
                                .enumerate()
                                .map(|(idx, item)| {
                                    let text = item.as_str().expect("string input");
                                    json!({
                                        "index": idx,
                                        "embedding": deterministic_vec_for_text(text, dim),
                                    })
                                })
                                .collect();
                            reqs_inner.lock().unwrap().push(req);
                            (200u16, "OK", json!({ "data": data }).to_string())
                        } else {
                            reqs_inner.lock().unwrap().push(req);
                            (
                                404u16,
                                "Not Found",
                                json!({ "error": "not found" }).to_string(),
                            )
                        };

                        let (status, reason, body) = response_body;
                        let response = format!(
                            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(response.as_bytes()).await;
                        let _ = stream.shutdown().await;
                    }
                });
            }
        });

        Self {
            base_url: format!("http://{addr}"),
            requests,
            handle,
        }
    }

    fn request_count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }
}

async fn read_http_request(stream: &mut tokio::net::TcpStream) -> Option<RecordedRequest> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 2048];

    let header_end = loop {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header_str.split("\r\n");
    let request_line = lines.next()?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();

    let mut content_length: usize = 0;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }

    while buf.len() < header_end + content_length {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }

    let body_end = (header_end + content_length).min(buf.len());
    let body = String::from_utf8_lossy(&buf[header_end..body_end]).to_string();

    Some(RecordedRequest { method, path, body })
}

fn deterministic_vec_for_text(text: &str, dim: usize) -> Vec<f32> {
    let hash = blake3::hash(text.as_bytes());
    let raw = hash.as_bytes();
    (0..dim)
        .map(|i| f32::from(raw[i % raw.len()]) / 255.0)
        .collect()
}

/// Scenario 1: Math inequalities & autolinks under `--html flatten` + `--links` policies.
#[test]
fn math_inequalities_and_autolinks_under_html_flatten_and_link_policies() {
    let md = "# Algebra\n\n\
If a < b and c > d then $x < y$ and $a <= b$. Visit <https://example.com> or <user@example.com>. Also <em>tagged</em> text.\n";

    // --html flatten --links flatten
    let flatten_out = md2rag_cmd()
        .args([
            "chunk", "-", "--html", "flatten", "--links", "flatten", "--format", "json",
        ])
        .write_stdin(md)
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let flatten_chunks: Vec<Chunk> = serde_json::from_slice(&flatten_out).unwrap();
    assert_eq!(flatten_chunks.len(), 1);
    let flat_text = &flatten_chunks[0].text;
    assert!(flat_text.contains("If a < b and c > d then $x < y$ and $a <= b$."));
    assert!(flat_text.contains("Visit https://example.com or user@example.com."));
    assert!(!flat_text.contains("<https://example.com>"));
    assert!(!flat_text.contains("<user@example.com>"));
    assert!(flat_text.contains("Also tagged text."));
    assert!(!flat_text.contains("<em>"));
    assert!(!flat_text.contains("</em>"));

    // --html flatten --links strip
    let strip_out = md2rag_cmd()
        .args([
            "chunk", "-", "--html", "flatten", "--links", "strip", "--format", "json",
        ])
        .write_stdin(md)
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let strip_chunks: Vec<Chunk> = serde_json::from_slice(&strip_out).unwrap();
    assert_eq!(strip_chunks.len(), 1);
    let strip_text = &strip_chunks[0].text;
    assert!(strip_text.contains("If a < b and c > d then $x < y$ and $a <= b$."));
    assert!(!strip_text.contains("https://example.com"));
    assert!(!strip_text.contains("user@example.com"));
    assert!(strip_text.contains("Also tagged text."));
    assert!(!strip_text.contains("<em>"));

    // --html flatten --links keep
    let keep_out = md2rag_cmd()
        .args([
            "chunk", "-", "--html", "flatten", "--links", "keep", "--format", "json",
        ])
        .write_stdin(md)
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let keep_chunks: Vec<Chunk> = serde_json::from_slice(&keep_out).unwrap();
    assert_eq!(keep_chunks.len(), 1);
    let keep_text = &keep_chunks[0].text;
    assert!(keep_text.contains("If a < b and c > d then $x < y$ and $a <= b$."));
    assert!(keep_text.contains("<https://example.com>"));
    assert!(keep_text.contains("<user@example.com>"));
    assert!(keep_text.contains("Also tagged text."));
}

/// Scenario 2: Obsidian / GFM dialect quirks (callouts, wikilinks, tasklists, strikethrough,
/// escaped pipes in GFM table cells, and inline-formatted headings).
#[test]
fn obsidian_and_gfm_dialect_quirks() {
    let md = "\
# Vault Notes

> [!NOTE]
> Callout body referencing [[Page|Alias]] and [[SimpleNote]].

- [x] Done
- [ ] Todo

Legacy ~~old~~ behavior.

| Op | Syntax |
| --- | --- |
| OR | `a \\| b` |
| AND | `a & b` |

## 1. `foo_bar` — **Önemli** *Yıldız* [Link](https://x.com)

Formatted heading section body.
";

    // Default config: tables=keep, links=flatten
    let default_chunks = chunk_markdown(md, "vault.md", &Config::default()).unwrap();
    assert_eq!(default_chunks.len(), 2);

    let vault = &default_chunks[0];
    assert_eq!(vault.metadata.heading_path, vec!["Vault Notes"]);
    assert!(vault.text.contains("> [!NOTE]"));
    assert!(vault.text.contains("[[Page|Alias]]"));
    assert!(vault.text.contains("[[SimpleNote]]"));
    assert!(vault.text.contains("- [x] Done"));
    assert!(vault.text.contains("- [ ] Todo"));
    assert!(vault.text.contains("~~old~~"));
    assert!(vault.text.contains("| OR | `a \\| b` |"));

    let formatted = &default_chunks[1];
    assert_eq!(
        formatted.metadata.heading_path,
        vec!["Vault Notes", "1. foo_bar — Önemli Yıldız Link"]
    );
    assert_eq!(
        formatted.metadata.headings.get("h2").map(String::as_str),
        Some("1. foo_bar — Önemli Yıldız Link")
    );
    assert!(!formatted.metadata.heading_path[1].contains('`'));
    assert!(!formatted.metadata.heading_path[1].contains('*'));
    assert!(!formatted.metadata.heading_path[1].contains("https://x.com"));
    assert!(formatted.text.contains("Formatted heading section body."));

    // Flattened tables: escaped pipe inside GFM table cell becomes literal `a | b` cleanly
    let mut flat_cfg = Config::default();
    flat_cfg.transform.tables = ElementPolicy::Flatten;
    let flat_chunks = chunk_markdown(md, "vault.md", &flat_cfg).unwrap();
    assert_eq!(flat_chunks.len(), 2);
    assert!(flat_chunks[0].text.contains("Op Syntax"));
    assert!(flat_chunks[0].text.contains("OR a | b"));
    assert!(flat_chunks[0].text.contains("AND a & b"));

    // Normalized mode with strip_markdown & strip_list_prefixes cleans callout `>`, task boxes, strikethrough
    let mut norm_cfg = Config::default();
    norm_cfg.transform.tables = ElementPolicy::Flatten;
    norm_cfg.transform.normalize.enabled = true;
    norm_cfg.transform.normalize.strip_markdown = true;
    norm_cfg.transform.normalize.strip_list_prefixes = true;
    let norm_chunks = chunk_markdown(md, "vault.md", &norm_cfg).unwrap();
    assert_eq!(norm_chunks.len(), 2);
    assert!(norm_chunks[0].text.contains("[!note]"));
    assert!(norm_chunks[0]
        .text
        .contains("callout body referencing [[page|alias]]"));
    assert!(norm_chunks[0].text.contains("\ndone\ntodo\n"));
    assert!(norm_chunks[0].text.contains("legacy old behavior."));
    assert!(!norm_chunks[0].text.contains("~~"));
}

/// Scenario 3: Skipped heading levels, `--rename-headers`, `--depth 3` folding, and
/// nested identical headings producing distinct deterministic IDs.
#[test]
fn skipped_heading_levels_depth_folding_and_nested_identical_headings() {
    let skipped_md = "\
### Start H3
Body under H3.

##### Deep H5
Body under H5.

# Reset H1
Body under H1.

#### Jump H4
Body under H4.
";

    let full_out = md2rag_cmd()
        .args(["chunk", "-", "--rename-headers", "--format", "json"])
        .write_stdin(skipped_md)
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let full_chunks: Vec<Chunk> = serde_json::from_slice(&full_out).unwrap();
    assert_eq!(full_chunks.len(), 4);

    assert_eq!(full_chunks[0].metadata.heading_path, vec!["Start H3"]);
    assert_eq!(
        full_chunks[0].metadata.headings,
        BTreeMap::from([("subsection".to_string(), "Start H3".to_string())])
    );

    assert_eq!(
        full_chunks[1].metadata.heading_path,
        vec!["Start H3", "Deep H5"]
    );
    assert_eq!(
        full_chunks[1].metadata.headings,
        BTreeMap::from([
            ("subsection".to_string(), "Start H3".to_string()),
            ("subtopic".to_string(), "Deep H5".to_string()),
        ])
    );

    assert_eq!(full_chunks[2].metadata.heading_path, vec!["Reset H1"]);
    assert_eq!(
        full_chunks[2].metadata.headings,
        BTreeMap::from([("chapter".to_string(), "Reset H1".to_string())])
    );

    assert_eq!(
        full_chunks[3].metadata.heading_path,
        vec!["Reset H1", "Jump H4"]
    );
    assert_eq!(
        full_chunks[3].metadata.headings,
        BTreeMap::from([
            ("chapter".to_string(), "Reset H1".to_string()),
            ("topic".to_string(), "Jump H4".to_string()),
        ])
    );

    // With --depth 3, H5 folds into H3 and H4 folds into H1
    let depth3_out = md2rag_cmd()
        .args([
            "chunk",
            "-",
            "--rename-headers",
            "--depth",
            "3",
            "--format",
            "json",
        ])
        .write_stdin(skipped_md)
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let depth3_chunks: Vec<Chunk> = serde_json::from_slice(&depth3_out).unwrap();
    assert_eq!(depth3_chunks.len(), 2);

    assert_eq!(depth3_chunks[0].metadata.heading_path, vec!["Start H3"]);
    assert_eq!(
        depth3_chunks[0].metadata.headings,
        BTreeMap::from([("subsection".to_string(), "Start H3".to_string())])
    );
    assert!(depth3_chunks[0].text.contains("Deep H5"));
    assert!(depth3_chunks[0].text.contains("Body under H5."));

    assert_eq!(depth3_chunks[1].metadata.heading_path, vec!["Reset H1"]);
    assert_eq!(
        depth3_chunks[1].metadata.headings,
        BTreeMap::from([("chapter".to_string(), "Reset H1".to_string())])
    );
    assert!(depth3_chunks[1].text.contains("Jump H4"));
    assert!(depth3_chunks[1].text.contains("Body under H4."));

    // Nested identical headings: # Overview -> ## Overview -> ### Overview
    let nested_md = "\
# Overview
Top overview content.

## Overview
Second level overview content.

### Overview
Third level overview content.
";
    let nested_chunks = chunk_markdown(nested_md, "nested.md", &Config::default()).unwrap();
    assert_eq!(nested_chunks.len(), 3);
    assert_eq!(nested_chunks[0].metadata.heading_path, vec!["Overview"]);
    assert_eq!(
        nested_chunks[1].metadata.heading_path,
        vec!["Overview", "Overview"]
    );
    assert_eq!(
        nested_chunks[2].metadata.heading_path,
        vec!["Overview", "Overview", "Overview"]
    );

    let unique_ids: HashSet<&str> = nested_chunks.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(unique_ids.len(), 3);
    for chunk in &nested_chunks {
        assert_eq!(
            chunk.id,
            deterministic_chunk_id("nested.md", &chunk.metadata.heading_path, 0)
        );
    }
}

/// Scenario 4: Zero-heading documents under both `include_preamble = false` and `true`,
/// with `max_size`, `overlap`, and `<!-- page: 5 -->`.
#[test]
fn zero_heading_document_emits_bounded_paged_chunks_regardless_of_preamble_flag() {
    let mut body = String::from("<!-- page: 5 -->\n");
    for i in 1..=6 {
        body.push_str(&format!(
            "Paragraph {i} discusses deterministic document segmentation for retrieval systems, \
ensuring bounded token budgets, clear overlap semantics, and lossless page attribution across paragraphs.\n\n"
        ));
    }

    let mut cfg_false = Config::default();
    cfg_false.chunk.include_preamble = false;
    cfg_false.chunk.max_size = Some(60);
    cfg_false.chunk.overlap = 10;
    cfg_false.chunk.size_unit = SizeUnit::Tokens;

    let mut cfg_true = cfg_false.clone();
    cfg_true.chunk.include_preamble = true;

    let chunks_false = chunk_markdown(&body, "no_headings.md", &cfg_false).unwrap();
    let chunks_true = chunk_markdown(&body, "no_headings.md", &cfg_true).unwrap();

    assert_eq!(chunks_false, chunks_true);
    assert!(chunks_false.len() >= 3);

    let mut seen_ids = HashSet::new();
    for (idx, chunk) in chunks_false.iter().enumerate() {
        assert!(chunk.metadata.heading_path.is_empty());
        assert!(chunk.metadata.headings.is_empty());
        assert_eq!(chunk.metadata.page_number, Some(5));
        assert_eq!(chunk.metadata.chunk_index, idx);
        assert_eq!(chunk.metadata.chunk_count, chunks_false.len());
        assert!(
            chunk.token_count <= 60,
            "chunk {idx} exceeded max_size 60: {}",
            chunk.token_count
        );
        assert!(!chunk.text.contains("<!-- page:"));
        assert!(seen_ids.insert(chunk.id.clone()));
    }
}

/// Scenario 5: Multi-page transitions inside a single long section split across sub-chunks.
#[test]
fn multi_page_transitions_inside_single_long_section_audit_cleanly() {
    let md = "\
# Book

<!-- page: 10 -->

Page ten opening discusses foundational indexing concepts, deterministic hashing, canonical text splitting, and boundary alignment across archival chapters for search pipelines. Carefully tuned token budgets prevent arbitrary mid-sentence cuts while keeping retrieval contexts compact, readable, and semantically coherent for downstream reranking models and vector similarity queries across large technical manuals.

Page ten continuation explains why balanced sub-chunk sizes improve recall, reduce irrelevant context noise, and preserve semantic coherence across adjacent paragraphs. When long prose spans multiple printed pages inside a single chapter, accurate offset tracking ensures every resulting fragment points back to the exact printed page where its primary content begins.

<!-- page: 11 -->

Page eleven introduces incremental embedding pipelines, change detection through content digests, cache reuse invariants, and reproducible vector persistence for local stores. By pairing deterministic UUIDv5 chunk identifiers with cryptographic content hashes, unchanged sections skip redundant API requests while modified sections update cleanly in place without leaving orphaned records behind.

Page eleven continuation covers batch scheduling, retry policies for transient HTTP status codes, and strict validation of floating-point embedding dimensions. Failing closed on dimension mismatches, non-finite floats, or out-of-range batch indices protects downstream vector databases from silent corruption during large-scale ingestion runs.

<!-- page: 12 -->

Page twelve concludes with page-number auditing, regression detection, duplicate subheading disambiguation across chapters, and strict continuous integration verification. Automated audits catch missing page markers, backward regressions, stalled chapter transitions, ghost duplicate subheadings, and excessive consecutive page repetition before corpora reach production search indexes.

Page twelve closing summarizes operational best practices for multi-chapter reference works, metadata templates, and Unicode-safe text normalization. Combining locale-aware case folding, non-destructive context templates, and deterministic serialization formats makes command-line pipelines predictable, composable, and easy to verify end to end.
";

    let out = md2rag_cmd()
        .args([
            "chunk",
            "-",
            "--max-size",
            "80",
            "--overlap",
            "10",
            "--size-unit",
            "tokens",
            "--format",
            "json",
        ])
        .write_stdin(md)
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let chunks: Vec<Chunk> = serde_json::from_slice(&out).unwrap();
    assert!(
        chunks.len() >= 5,
        "expected >= 5 sub-chunks, got {}",
        chunks.len()
    );

    let pages: Vec<u32> = chunks
        .iter()
        .map(|c| {
            assert_eq!(c.metadata.heading_path, vec!["Book"]);
            assert!(
                c.token_count <= 80,
                "chunk {} exceeded 80 tokens: {}",
                c.metadata.chunk_index,
                c.token_count
            );
            assert!(!c.text.contains("<!-- page:"));
            c.metadata.page_number.expect("chunk should carry a page")
        })
        .collect();

    assert_eq!(*pages.first().unwrap(), 10);
    assert_eq!(*pages.last().unwrap(), 12);
    assert!(pages.contains(&10));
    assert!(pages.contains(&11));
    assert!(pages.contains(&12));
    for window in pages.windows(2) {
        assert!(
            window[0] <= window[1],
            "page regressed inside section: {pages:?}"
        );
    }

    // Verify page numbers align with the actual prose beginning each page
    let page11_chunks: Vec<&Chunk> = chunks
        .iter()
        .filter(|c| c.metadata.page_number == Some(11))
        .collect();
    assert!(page11_chunks.iter().any(|c| c.text.contains("Page eleven")));
    let page12_chunks: Vec<&Chunk> = chunks
        .iter()
        .filter(|c| c.metadata.page_number == Some(12))
        .collect();
    assert!(page12_chunks.iter().any(|c| c.text.contains("Page twelve")));

    let report = audit_chunk_pages(&chunks, &PageAuditOptions::default()).unwrap();
    let regressions = report
        .issues
        .iter()
        .filter(|i| i.kind == PageIssueKind::PageRegression)
        .count();
    assert_eq!(regressions, 0);
    assert_eq!(
        report.issue_count, 0,
        "unexpected audit issues: {:?}",
        report.issues
    );
}

/// Scenario 6: Realistic Turkish book end-to-end workflow with Roman numerals, lettered/numbered
/// subheadings, repeated subheadings across all 3 chapters, circumflex terms, normalization,
/// TOC page enrichment, and strict Turkish page audit.
#[test]
fn realistic_turkish_book_end_to_end_workflow() {
    let dir = TempDir::new().unwrap();
    let book_path = dir.path().join("ilmihal.md");
    let toc_path = dir.path().join("toc.json");
    let chunks_path = dir.path().join("chunks.jsonl");
    let paged_path = dir.path().join("paged.jsonl");

    let book_md = "\
---
title: Büyük İslâm İlmihali
author: Örnek Müellif
---
# I. İMAN ESASLARI

## A) İmanın Mahiyeti
İslâm inancının temeli Âmentü esaslarına ve Kur'ân-ı Kerîm beyanlarına dayanır.

### a) Tanımı ve Hükmü
İman, kalp ile tasdik ve dil ile ikrar etmek suretiyle gerçekleşir.

#### aa) Şartları
İmanın geçerli olması için kesin tasdik ve samimiyet gerekir.

# II. İBADETLER

## A) Namaz
Namaz, İslâm dininin temel ibadetlerinden biridir.

### a) Tanımı ve Hükmü
Namazın tanımı ve hükmü Kur'ân-ı Kerîm ve sünnet ile sabittir.

#### aa) Farzları
Namazın farzları konusunda İctihâd farklılıkları fıkıh kitaplarında açıklanır.

##### 1. Hadesten Taharet
Abdest ve gusül ile manevî temizlik sağlanır.

##### 2. Necasetten Taharet
Bedenin, elbisenin ve namaz kılınacak yerin temiz olması gerekir.

# III. AHLÂK

## A) İslâm Ahlâkı
Güzel ahlâk, toplum düzeninin ve bireysel olgunluğun temelidir.

### a) Tanımı ve Hükmü
Ahlâkın tanımı ve hükmü hikmet ve adalet ilkeleriyle ele alınır.

#### aa) Kaynakları
İslâm ahlâkının başlıca kaynakları Kur'ân-ı Kerîm ve sünnettir.
";
    std::fs::write(&book_path, book_md).unwrap();

    // JSON object TOC preserving duplicate `"a) Tanımı ve Hükmü"` keys in document order,
    // with realistic circumflex/casing differences handled by Turkish fuzzy matching.
    let toc_json = r#"{
  "I. İMAN ESASLARI": 15,
  "A) İmanın Mahiyeti": 16,
  "a) Tanımı ve Hükmü": 18,
  "aa) Şartları": 21,
  "II. İBADETLER": 60,
  "A) Namaz": 62,
  "a) Tanımı ve Hükmü": 65,
  "aa) Farzları": 68,
  "1. Hadesten Taharet": 70,
  "2. Necasetten Taharet": 73,
  "III. AHLAK": 120,
  "A) İSLAM AHLAKI": 122,
  "a) Tanımı ve Hükmü": 125,
  "aa) Kaynakları": 128
}"#;
    std::fs::write(&toc_path, toc_json).unwrap();

    // Stage 1: Chunk with Turkish normalization, accent folding, renamed headers, and context template
    md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "chunk",
            "ilmihal.md",
            "--rename-headers",
            "--context-template",
            "{title} | {heading_path}\n{text}",
            "--normalize",
            "--locale",
            "tr",
            "--strip-accents",
            "-o",
            chunks_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stderr(predicate::str::is_empty());

    // Stage 2: Enrich pages with TOC using Turkish locale
    md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "pages",
            "update",
            chunks_path.to_str().unwrap(),
            "--toc",
            toc_path.to_str().unwrap(),
            "--locale",
            "tr",
            "-o",
            paged_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stderr(predicate::str::contains("unmatched: 0"));

    // Stage 3: Strict Turkish page audit must pass with 0 issues
    let audit_out = md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "pages",
            "audit",
            paged_path.to_str().unwrap(),
            "--locale",
            "tr",
            "--strict",
            "--json",
        ])
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let audit_report: PageAuditReport = serde_json::from_slice(&audit_out).unwrap();
    assert_eq!(audit_report.issue_count, 0);
    assert!(audit_report.issues.is_empty());

    // Inspect enriched chunks in detail
    let paged_chunks = read_chunks(Some(&paged_path)).unwrap();
    assert_eq!(paged_chunks.len(), 11);

    // Verify exact chapter-disambiguated page numbers across all 11 leaf/body sections
    let expected_pages: Vec<(&str, &str, u32)> = vec![
        ("I. İMAN ESASLARI", "A) İmanın Mahiyeti", 16),
        ("I. İMAN ESASLARI", "a) Tanımı ve Hükmü", 18),
        ("I. İMAN ESASLARI", "aa) Şartları", 21),
        ("II. İBADETLER", "A) Namaz", 62),
        ("II. İBADETLER", "a) Tanımı ve Hükmü", 65),
        ("II. İBADETLER", "aa) Farzları", 68),
        ("II. İBADETLER", "1. Hadesten Taharet", 70),
        ("II. İBADETLER", "2. Necasetten Taharet", 73),
        ("III. AHLÂK", "A) İslâm Ahlâkı", 122),
        ("III. AHLÂK", "a) Tanımı ve Hükmü", 125),
        ("III. AHLÂK", "aa) Kaynakları", 128),
    ];

    for (chunk, (exp_chapter, exp_leaf, exp_page)) in paged_chunks.iter().zip(expected_pages.iter())
    {
        assert_eq!(
            chunk.metadata.headings.get("chapter").map(String::as_str),
            Some(*exp_chapter)
        );
        assert_eq!(
            chunk.metadata.heading_path.last().map(String::as_str),
            Some(*exp_leaf)
        );
        assert_eq!(
            chunk.metadata.page_number,
            Some(*exp_page),
            "wrong page for {:?}",
            chunk.metadata.heading_path
        );
        assert!(chunk.text.starts_with("Büyük İslâm İlmihali | "));
    }

    // Verify renamed heading keys at deepest H5 section (`1. Hadesten Taharet`)
    let hades = &paged_chunks[6];
    assert_eq!(
        hades.metadata.headings.get("chapter").map(String::as_str),
        Some("II. İBADETLER")
    );
    assert_eq!(
        hades.metadata.headings.get("section").map(String::as_str),
        Some("A) Namaz")
    );
    assert_eq!(
        hades
            .metadata
            .headings
            .get("subsection")
            .map(String::as_str),
        Some("a) Tanımı ve Hükmü")
    );
    assert_eq!(
        hades.metadata.headings.get("topic").map(String::as_str),
        Some("aa) Farzları")
    );
    assert_eq!(
        hades.metadata.headings.get("subtopic").map(String::as_str),
        Some("1. Hadesten Taharet")
    );

    // Verify Turkish circumflex folding & Turkish letter preservation in normalized body text
    assert!(paged_chunks[0]
        .text
        .contains("islam inancının temeli amentü esaslarına ve kur'an-ı kerim"));
    assert!(paged_chunks[5]
        .text
        .contains("ictihad farklılıkları fıkıh kitaplarında"));
    assert!(paged_chunks[10]
        .text
        .contains("kur'an-ı kerim ve sünnettir."));
}

/// Helper executing a genuine 4-stage Unix OS-piped CLI pipeline:
/// `md2rag chunk - | md2rag pages update - | md2rag embed - | md2rag upload - --to sqlite`
fn run_four_stage_unix_pipe(
    markdown: &str,
    toc_path: &Path,
    base_url: &str,
    sqlite_path: &Path,
    format: OutputFormat,
) -> UploadReport {
    let bin = md2rag_bin_path();
    let format_args: Vec<&str> = match format {
        OutputFormat::Jsonl => Vec::new(),
        OutputFormat::Json => vec!["--format", "json"],
    };

    // Stage 1: chunk -
    let mut stage1 = StdCommand::new(&bin)
        .arg("chunk")
        .arg("-")
        .args(&format_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn stage 1 (chunk)");

    let stage1_stdout = stage1.stdout.take().expect("stage 1 stdout");

    // Stage 2: pages update - --toc ...
    let mut stage2 = StdCommand::new(&bin)
        .arg("pages")
        .arg("update")
        .arg("-")
        .arg("--toc")
        .arg(toc_path)
        .args(&format_args)
        .stdin(Stdio::from(stage1_stdout))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn stage 2 (pages update)");

    let stage2_stdout = stage2.stdout.take().expect("stage 2 stdout");

    // Stage 3: embed - --base-url ...
    let mut stage3 = StdCommand::new(&bin)
        .arg("embed")
        .arg("-")
        .arg("--base-url")
        .arg(format!("{base_url}/v1"))
        .arg("--model")
        .arg("pipe-embed")
        .arg("--dimensions")
        .arg("4")
        .args(&format_args)
        .stdin(Stdio::from(stage2_stdout))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn stage 3 (embed)");

    let stage3_stdout = stage3.stdout.take().expect("stage 3 stdout");

    // Stage 4: upload - --to sqlite --sqlite-path ... --json
    let stage4 = StdCommand::new(&bin)
        .arg("upload")
        .arg("-")
        .arg("--to")
        .arg("sqlite")
        .arg("--sqlite-path")
        .arg(sqlite_path)
        .arg("--json")
        .stdin(Stdio::from(stage3_stdout))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn stage 4 (upload)");

    // Feed Markdown into stage 1 stdin and close it to signal EOF down the pipeline.
    {
        let mut stdin1 = stage1.stdin.take().expect("stage 1 stdin");
        stdin1
            .write_all(markdown.as_bytes())
            .expect("write markdown to stage 1");
    }

    let out4 = stage4.wait_with_output().expect("wait stage 4");
    let out3 = stage3.wait_with_output().expect("wait stage 3");
    let out2 = stage2.wait_with_output().expect("wait stage 2");
    let out1 = stage1.wait_with_output().expect("wait stage 1");

    assert!(
        out1.status.success(),
        "stage 1 failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    assert!(
        out2.status.success(),
        "stage 2 failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    assert!(
        out3.status.success(),
        "stage 3 failed: {}",
        String::from_utf8_lossy(&out3.stderr)
    );
    assert!(
        out4.status.success(),
        "stage 4 failed: {}",
        String::from_utf8_lossy(&out4.stderr)
    );

    serde_json::from_slice(&out4.stdout).expect("stage 4 should emit valid UploadReport JSON")
}

/// Scenario 7: Full 4-stage Unix stdin/stdout CLI pipe in both JSONL and JSON array formats.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_four_stage_unix_stdin_stdout_cli_pipe_jsonl_and_json() {
    let server = MockEmbedServer::start(4).await;
    let dir = TempDir::new().unwrap();
    let toc_path = dir.path().join("toc.json");

    let markdown = "\
---
title: Pipeline Handbook
---
# Chapter One
Introduction to Unix pipelines.

## Section A
Streaming chunks through stdin and stdout.

# Chapter Two
Persisting dense vectors.

## Section B
Verifying SQLite rows and binary embeddings.
";
    let toc_json = r#"{
  "Chapter One": 10,
  "Section A": 12,
  "Chapter Two": 20,
  "Section B": 24
}"#;
    std::fs::write(&toc_path, toc_json).unwrap();

    for (label, format) in [("jsonl", OutputFormat::Jsonl), ("json", OutputFormat::Json)] {
        let db_path = dir.path().join(format!("pipe_{label}.db"));
        let toc_clone = toc_path.clone();
        let db_clone = db_path.clone();
        let base_url = server.base_url.clone();
        let md_owned = markdown.to_string();

        let report = tokio::task::spawn_blocking(move || {
            run_four_stage_unix_pipe(&md_owned, &toc_clone, &base_url, &db_clone, format)
        })
        .await
        .expect("pipe worker task joined");

        assert_eq!(report.target, "sqlite");
        assert_eq!(report.uploaded_chunks, 4);
        assert!(report.collection_created);

        let conn = Connection::open(&db_path).expect("open sqlite db");
        let mut stmt = conn
            .prepare(
                "SELECT id, source, title, text, page_number, metadata_json, embedding_model, embedding_dim, embedding \
                 FROM chunks ORDER BY page_number ASC",
            )
            .unwrap();

        struct PipeRow {
            id: String,
            source: String,
            title: Option<String>,
            text: String,
            page_number: Option<i64>,
            metadata_json: String,
            model: String,
            dim: i64,
            blob: Vec<u8>,
        }

        let rows: Vec<PipeRow> = stmt
            .query_map([], |row| {
                Ok(PipeRow {
                    id: row.get(0)?,
                    source: row.get(1)?,
                    title: row.get(2)?,
                    text: row.get(3)?,
                    page_number: row.get(4)?,
                    metadata_json: row.get(5)?,
                    model: row.get(6)?,
                    dim: row.get(7)?,
                    blob: row.get(8)?,
                })
            })
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();

        assert_eq!(rows.len(), 4, "format={label}");

        let expected = [
            (vec!["Chapter One"], 10i64),
            (vec!["Chapter One", "Section A"], 12i64),
            (vec!["Chapter Two"], 20i64),
            (vec!["Chapter Two", "Section B"], 24i64),
        ];

        for (row, (exp_path, exp_page)) in rows.iter().zip(expected.iter()) {
            assert_eq!(row.source, "<stdin>");
            assert_eq!(row.title.as_deref(), Some("Pipeline Handbook"));
            assert_eq!(row.page_number, Some(*exp_page));
            assert_eq!(row.model, "pipe-embed");
            assert_eq!(row.dim, 4);

            let meta: ChunkMetadata = serde_json::from_str(&row.metadata_json).unwrap();
            let exp_path_vec: Vec<String> = exp_path.iter().map(|s| (*s).to_string()).collect();
            assert_eq!(meta.heading_path, exp_path_vec);
            assert_eq!(meta.page_number, Some(*exp_page as u32));
            assert_eq!(row.id, deterministic_chunk_id("<stdin>", &exp_path_vec, 0));

            let decoded = decode_embedding_f32(&row.blob).unwrap();
            let expected_vec = deterministic_vec_for_text(&row.text, 4);
            assert_eq!(decoded.len(), 4);
            for (got, exp) in decoded.iter().zip(expected_vec.iter()) {
                assert_eq!(got.to_bits(), exp.to_bits());
            }
        }
    }

    assert_eq!(server.request_count(), 2);
}

/// Scenario 8: Input discovery deduplication, `.markdown` discovery, nonexistent `MD2RAG_CONFIG`
/// fail-closed behavior, and 1-to-1 `inspect --json` vs `chunk` parity.
#[test]
fn input_discovery_config_env_and_inspect_chunk_parity() {
    let dir = TempDir::new().unwrap();
    let docs_dir = dir.path().join("corpus");
    std::fs::create_dir_all(&docs_dir).unwrap();

    let file_a = docs_dir.join("alpha.md");
    let file_b = docs_dir.join("beta.markdown");
    std::fs::write(
        &file_a,
        "---\ntitle: Alpha Doc\n---\n# Intro\n\
Alpha introductory paragraph with enough characters to trigger char-based splitting and overlap verification cleanly.\n\n\
Second alpha paragraph providing additional content so multiple bounded sub-chunks are emitted.\n",
    )
    .unwrap();
    std::fs::write(
        &file_b,
        "# Beta Guide\n\
Beta content in a dot-markdown file covering deterministic discovery, token counting with o200k_base, and inspect parity.\n\n\
## Beta Details\n\
More details inside the second section of the dot-markdown document for multi-section parity checks.\n",
    )
    .unwrap();

    // 1. Passing the exact same file twice deduplicates cleanly
    let single_out = md2rag_cmd()
        .current_dir(dir.path())
        .args(["chunk", "corpus/alpha.md", "--format", "json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let dup_out = md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "chunk",
            "corpus/alpha.md",
            "corpus/alpha.md",
            "--format",
            "json",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();

    let single_chunks: Vec<Chunk> = serde_json::from_slice(&single_out).unwrap();
    let dup_chunks: Vec<Chunk> = serde_json::from_slice(&dup_out).unwrap();
    assert_eq!(single_chunks, dup_chunks);
    let unique_ids: HashSet<&str> = dup_chunks.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(unique_ids.len(), dup_chunks.len());

    // 2. Nonexistent MD2RAG_CONFIG fails closed
    md2rag_cmd()
        .current_dir(dir.path())
        .env("MD2RAG_CONFIG", "/nonexistent/path/md2rag.toml")
        .args(["chunk", "corpus/alpha.md"])
        .assert()
        .failure()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("does not exist"));

    // 3. `.markdown` discovered alongside `.md` AND `inspect --json` matches `chunk` 1-to-1
    let inspect_out = md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "inspect",
            "corpus",
            "--json",
            "--max-size",
            "120",
            "--overlap",
            "20",
            "--size-unit",
            "chars",
            "--tokenizer",
            "o200k_base",
        ])
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let chunk_out = md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "chunk",
            "corpus",
            "--format",
            "json",
            "--max-size",
            "120",
            "--overlap",
            "20",
            "--size-unit",
            "chars",
            "--tokenizer",
            "o200k_base",
        ])
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let report: InspectReport = serde_json::from_slice(&inspect_out).unwrap();
    let chunks: Vec<Chunk> = serde_json::from_slice(&chunk_out).unwrap();

    assert_eq!(report.total_files, 2);
    assert_eq!(report.files[0].source, "corpus/alpha.md");
    assert_eq!(report.files[1].source, "corpus/beta.markdown");
    assert_eq!(report.tokenizer, "o200k_base");
    assert_eq!(report.max_size, Some(120));
    assert_eq!(report.overlap, 20);

    let sum_tokens: usize = chunks.iter().map(|c| c.token_count).sum();
    let sum_chars: usize = chunks.iter().map(|c| c.char_count).sum();
    let min_tokens = chunks.iter().map(|c| c.token_count).min().unwrap_or(0);
    let max_tokens = chunks.iter().map(|c| c.token_count).max().unwrap_or(0);

    assert_eq!(report.total_chunks, chunks.len());
    assert_eq!(report.total_tokens, sum_tokens);
    assert_eq!(report.total_chars, sum_chars);
    assert_eq!(report.min_chunk_tokens, min_tokens);
    assert_eq!(report.max_chunk_tokens, max_tokens);
    assert!((report.avg_chunk_tokens - (sum_tokens as f64 / chunks.len() as f64)).abs() < 1e-9);

    // Per-file parity
    let mut by_source: HashMap<&str, Vec<&Chunk>> = HashMap::new();
    for chunk in &chunks {
        by_source
            .entry(chunk.metadata.source.as_str())
            .or_default()
            .push(chunk);
    }
    for file_summary in &report.files {
        let file_chunks = by_source
            .get(file_summary.source.as_str())
            .expect("source present in chunks");
        assert_eq!(file_summary.estimated_chunks, file_chunks.len());
        assert_eq!(
            file_summary.total_tokens,
            file_chunks.iter().map(|c| c.token_count).sum::<usize>()
        );
        assert_eq!(
            file_summary.total_chars,
            file_chunks.iter().map(|c| c.char_count).sum::<usize>()
        );
    }
}

/// Scenario 9: Partial `[metadata.header_map]` + `rename_headers = true`, `include_frontmatter = false`
/// preserving full 5-tier title precedence, and 5-placeholder template with zero double-expansion.
#[test]
fn metadata_header_map_frontmatter_title_precedence_and_template_no_double_expansion() {
    let dir = TempDir::new().unwrap();

    // Part A: Partial header_map override combined with rename_headers = true
    let partial_cfg_toml = r#"
[metadata]
rename_headers = true

[metadata.header_map]
h1 = "book"
h3 = "clause"
"#;
    let partial_cfg = Config::from_toml_str(partial_cfg_toml).unwrap();
    let deep_md = "\
# Level1
## Level2
### Level3
#### Level4
##### Level5
###### Level6
Leaf body text.
";
    let deep_chunks = chunk_markdown(deep_md, "law.md", &partial_cfg).unwrap();
    assert_eq!(deep_chunks.len(), 1);
    assert_eq!(
        deep_chunks[0].metadata.headings,
        BTreeMap::from([
            ("book".to_string(), "Level1".to_string()),
            ("section".to_string(), "Level2".to_string()),
            ("clause".to_string(), "Level3".to_string()),
            ("topic".to_string(), "Level4".to_string()),
            ("subtopic".to_string(), "Level5".to_string()),
            ("item".to_string(), "Level6".to_string()),
        ])
    );

    // Part B: include_frontmatter = false omits metadata.frontmatter while preserving title precedence:
    // CLI --title > config title > frontmatter title > first H1 > filename stem
    let doc_with_fm = dir.path().join("stem_name.md");
    std::fs::write(
        &doc_with_fm,
        "---\ntitle: Frontmatter Title\ncategory: reference\n---\n# Heading One Title\nBody.\n",
    )
    .unwrap();

    let cfg_no_fm_path = dir.path().join("no_fm.toml");
    std::fs::write(&cfg_no_fm_path, "[metadata]\ninclude_frontmatter = false\n").unwrap();

    // Tier 3: frontmatter title wins over H1 and filename stem even when include_frontmatter = false
    let fm_tier_out = md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "--config",
            cfg_no_fm_path.to_str().unwrap(),
            "chunk",
            "stem_name.md",
            "--format",
            "json",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let fm_tier_raw = String::from_utf8(fm_tier_out).unwrap();
    assert!(!fm_tier_raw.contains("\"frontmatter\""));
    let fm_tier_chunks: Vec<Chunk> = serde_json::from_str(&fm_tier_raw).unwrap();
    assert_eq!(fm_tier_chunks.len(), 1);
    assert!(fm_tier_chunks[0].metadata.frontmatter.is_empty());
    assert_eq!(
        fm_tier_chunks[0].metadata.title.as_deref(),
        Some("Frontmatter Title")
    );

    // Tier 2: config title beats frontmatter title
    let cfg_with_title_path = dir.path().join("with_title.toml");
    std::fs::write(
        &cfg_with_title_path,
        "[metadata]\ninclude_frontmatter = false\ntitle = \"Config Title\"\n",
    )
    .unwrap();
    let cfg_tier_out = md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "--config",
            cfg_with_title_path.to_str().unwrap(),
            "chunk",
            "stem_name.md",
            "--format",
            "json",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let cfg_tier_chunks: Vec<Chunk> = serde_json::from_slice(&cfg_tier_out).unwrap();
    assert!(cfg_tier_chunks[0].metadata.frontmatter.is_empty());
    assert_eq!(
        cfg_tier_chunks[0].metadata.title.as_deref(),
        Some("Config Title")
    );

    // Tier 1: CLI --title beats config title
    let cli_tier_out = md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "--config",
            cfg_with_title_path.to_str().unwrap(),
            "chunk",
            "stem_name.md",
            "--title",
            "CLI Title",
            "--format",
            "json",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let cli_tier_chunks: Vec<Chunk> = serde_json::from_slice(&cli_tier_out).unwrap();
    assert!(cli_tier_chunks[0].metadata.frontmatter.is_empty());
    assert_eq!(
        cli_tier_chunks[0].metadata.title.as_deref(),
        Some("CLI Title")
    );

    // Tier 4 & Tier 5: H1 beats filename stem; filename stem used when no H1 or frontmatter title
    let mut no_fm_cfg = Config::default();
    no_fm_cfg.metadata.include_frontmatter = false;
    let h1_chunks = chunk_markdown("# First H1\nBody.\n", "fallback_stem.md", &no_fm_cfg).unwrap();
    assert_eq!(h1_chunks[0].metadata.title.as_deref(), Some("First H1"));

    let stem_chunks =
        chunk_markdown("## Only H2\nBody.\n", "fallback_stem.md", &no_fm_cfg).unwrap();
    assert_eq!(
        stem_chunks[0].metadata.title.as_deref(),
        Some("fallback_stem")
    );

    // Part C: Context template with all 5 placeholders and literal placeholders inside body
    let mut tpl_cfg = Config::default();
    tpl_cfg.metadata.title = Some("Manual".to_string());
    tpl_cfg.transform.context_template =
        Some("[{title} | {heading_path} | {source} | p.{page}]\n{text}".to_string());

    let tpl_md = "\
<!-- page: 42 -->
# Intro
## Tokens
Literal placeholders in body: {title}, {page}, {source}, {heading_path}, and {text}.
";
    let tpl_chunks = chunk_markdown(tpl_md, "docs/manual.md", &tpl_cfg).unwrap();
    assert_eq!(tpl_chunks.len(), 1);
    assert_eq!(
        tpl_chunks[0].text,
        "[Manual | Intro > Tokens | docs/manual.md | p.42]\n\
## Tokens\n\
Literal placeholders in body: {title}, {page}, {source}, {heading_path}, and {text}."
    );
}
