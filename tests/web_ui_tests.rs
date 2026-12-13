use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use assert_cmd::Command;
use md2rag::{build_router, chunk_markdown, decode_embedding_f32, Chunk, Config};
use predicates::prelude::*;
use reqwest::StatusCode;
use rusqlite::Connection;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

struct TestServer {
    base_url: String,
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

impl TestServer {
    async fn start(config: Config) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind local test listener");
        let addr = listener.local_addr().expect("local addr");
        let router = build_router(config);

        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        Self {
            base_url: format!("http://{addr}"),
            handle,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }
}

#[derive(Debug, Clone)]
struct RecordedHttpRequest {
    headers: HashMap<String, String>,
    body: String,
}

struct MockEmbedServer {
    base_url: String,
    requests: Arc<Mutex<Vec<RecordedHttpRequest>>>,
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
            .expect("bind mock embed server");
        let addr = listener.local_addr().expect("mock local addr");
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
                        let parsed: Value =
                            serde_json::from_str(&req.body).unwrap_or_else(|_| json!({}));
                        let count = parsed["input"].as_array().map_or(0, Vec::len);
                        let data: Vec<Value> = (0..count)
                            .map(|idx| {
                                let vec: Vec<f32> = (0..dim)
                                    .map(|d| (idx as f32) + (d as f32) * 0.25 + 0.5)
                                    .collect();
                                json!({
                                    "object": "embedding",
                                    "index": idx,
                                    "embedding": vec
                                })
                            })
                            .collect();
                        reqs_inner.lock().expect("lock requests").push(req);

                        let body = json!({ "data": data }).to_string();
                        let response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(response.as_bytes()).await;
                        let _ = stream.shutdown().await;
                    }
                });
            }
        });

        Self {
            base_url: format!("http://{addr}/v1"),
            requests,
            handle,
        }
    }

    fn recorded(&self) -> Vec<RecordedHttpRequest> {
        self.requests.lock().expect("lock requests").clone()
    }
}

async fn read_http_request(stream: &mut tokio::net::TcpStream) -> Option<RecordedHttpRequest> {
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
    let _request_line = lines.next()?;

    let mut headers = HashMap::new();
    let mut content_length = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_length = val.parse().unwrap_or(0);
            }
            headers.insert(key, val);
        }
    }

    while buf.len() < header_end + content_length {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }

    let body = String::from_utf8_lossy(&buf[header_end..header_end + content_length]).to_string();
    Some(RecordedHttpRequest { headers, body })
}

#[tokio::test]
async fn static_assets_serve_exact_content_types_and_hallmark_cobalt_stamp() {
    let server = TestServer::start(Config::default()).await;
    let client = reqwest::Client::new();

    let html_resp = client.get(server.url("/")).send().await.expect("GET /");
    assert_eq!(html_resp.status(), StatusCode::OK);
    assert_eq!(
        html_resp.headers().get("content-type").unwrap(),
        "text/html; charset=utf-8"
    );
    let html = html_resp.text().await.unwrap();
    assert!(!html.is_empty());
    assert!(html.contains("id=\"cmdkModal\""));
    assert!(html.contains("id=\"depthSummary\""));

    let css_resp = client
        .get(server.url("/styles.css"))
        .send()
        .await
        .expect("GET /styles.css");
    assert_eq!(css_resp.status(), StatusCode::OK);
    assert_eq!(
        css_resp.headers().get("content-type").unwrap(),
        "text/css; charset=utf-8"
    );
    let css = css_resp.text().await.unwrap();
    assert!(
        css.starts_with(
            "/* Hallmark · genre: modern-minimal · macrostructure: Workbench · theme: Cobalt · nav: N13 · footer: none"
        ),
        "missing Hallmark Cobalt stamp at top of styles.css"
    );
    assert!(css.contains("--color-paper: oklch(98.5% 0.004 250);"));
    assert!(css.contains("--color-accent: oklch(56% 0.21 256);"));
    assert!(!css.contains("backdrop-filter"));
    assert!(!css.contains("linear-gradient"));
    assert!(!css.contains("transition: all"));

    // Verify locked OKLCH tokens: no raw color literals outside :root.
    let after_root = css
        .split_once('}')
        .map(|(_, rest)| rest)
        .expect("root block");
    assert!(!after_root.contains("oklch("));
    assert!(!after_root.contains("rgb("));
    assert!(!after_root.contains("rgba("));
    assert!(!after_root.contains('#'));

    let js_resp = client
        .get(server.url("/app.js"))
        .send()
        .await
        .expect("GET /app.js");
    assert_eq!(js_resp.status(), StatusCode::OK);
    assert_eq!(
        js_resp.headers().get("content-type").unwrap(),
        "application/javascript; charset=utf-8"
    );
    let js = js_resp.text().await.unwrap();
    assert!(!js.is_empty());
    assert!(js.contains("/api/chunk"));
    assert!(js.contains("/api/export"));
    assert!(js.contains("/api/pipeline/run"));
}

#[tokio::test]
async fn defaults_endpoint_returns_config_parseable_toml_and_three_samples() {
    let mut base = Config::default();
    base.chunk.depth = 4;
    base.chunk.max_size = Some(512);
    base.chunk.overlap = 64;

    let server = TestServer::start(base.clone()).await;
    let client = reqwest::Client::new();

    let resp = client
        .get(server.url("/api/defaults"))
        .send()
        .await
        .expect("GET /api/defaults");
    assert_eq!(resp.status(), StatusCode::OK);

    let body: Value = resp.json().await.expect("parse defaults JSON");
    assert_eq!(body["version"].as_str(), Some(env!("CARGO_PKG_VERSION")));
    assert_eq!(body["config"]["chunk"]["depth"].as_u64(), Some(4));
    assert_eq!(body["config"]["chunk"]["max_size"].as_u64(), Some(512));
    assert_eq!(body["config"]["chunk"]["overlap"].as_u64(), Some(64));

    let toml_str = body["toml"].as_str().expect("toml string");
    let parsed_toml = Config::from_toml_str(toml_str).expect("defaults TOML must parse cleanly");
    assert_eq!(parsed_toml, base);

    let samples = body["samples"].as_array().expect("samples array");
    assert_eq!(samples.len(), 3);
    let ids: Vec<&str> = samples
        .iter()
        .map(|s| s["id"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(
        ids,
        vec!["technical_guide", "turkish_book", "dirty_web_readme"]
    );
    assert!(samples[1]["toc_json"].as_str().is_some());
}

#[tokio::test]
async fn chunk_endpoint_applies_policies_bounds_and_returns_valid_toml() {
    let server = TestServer::start(Config::default()).await;
    let client = reqwest::Client::new();

    let markdown = r#"# Service Architecture

<style>.hidden { display: none; }</style>
<div class="lead">Distributed queue &amp; worker pool.</div>

Read the [Protocol Spec](https://docs.example.org/spec) for framing details.

![Diagram](https://docs.example.org/diagram.png)

Workers continuously pull batches from partitioned topics, validate checksums, update lease timestamps, acknowledge offsets, and emit structured telemetry metrics for operators monitoring throughput, queue depth, retry latency, and dead-letter spillovers across clusters.

When a consumer misses its heartbeat deadline, the coordinator reclaims the expired partition lease, replays unacknowledged messages from the write-ahead log in deterministic order, and enforces idempotency keys so downstream sinks never persist duplicate side effects during failovers.
"#;

    let mut cfg = Config::default();
    cfg.chunk.max_size = Some(64);
    cfg.chunk.overlap = 8;
    cfg.transform.html = md2rag::ElementPolicy::Flatten;
    cfg.transform.links = md2rag::ElementPolicy::Flatten;
    cfg.transform.images = md2rag::ElementPolicy::Strip;

    let resp = client
        .post(server.url("/api/chunk"))
        .json(&json!({
            "markdown": markdown,
            "source": "arch.md",
            "config": cfg
        }))
        .send()
        .await
        .expect("POST /api/chunk");
    assert_eq!(resp.status(), StatusCode::OK);

    let body: Value = resp.json().await.expect("chunk response JSON");
    let chunks: Vec<Chunk> = serde_json::from_value(body["chunks"].clone()).expect("chunks array");
    assert!(chunks.len() >= 2, "expected bounded sub-chunks");

    let combined_text: String = chunks
        .iter()
        .map(|c| c.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!combined_text.contains(".hidden"));
    assert!(!combined_text.contains("<div"));
    assert!(combined_text.contains("Distributed queue & worker pool."));
    assert!(combined_text.contains("Protocol Spec"));
    assert!(!combined_text.contains("https://docs.example.org/spec"));
    assert!(!combined_text.contains("diagram.png"));

    for chunk in &chunks {
        assert!(
            chunk.token_count <= 64,
            "chunk exceeded max_size=64: {} tokens",
            chunk.token_count
        );
    }

    assert_eq!(
        body["stats"]["chunk_count"].as_u64(),
        Some(chunks.len() as u64)
    );
    assert!(body["stats"]["total_tokens"].as_u64().unwrap() > 0);
    assert!(body["duration_ms"].as_f64().is_some());

    let toml_cfg = body["toml_config"].as_str().expect("toml_config string");
    let parsed = Config::from_toml_str(toml_cfg).expect("returned toml_config must be valid");
    assert_eq!(parsed.chunk.max_size, Some(64));
    assert_eq!(parsed.chunk.overlap, 8);
}

#[tokio::test]
async fn chunk_endpoint_aligns_turkish_book_toc_with_clean_page_audit() {
    let server = TestServer::start(Config::default()).await;
    let client = reqwest::Client::new();

    let defaults: Value = client
        .get(server.url("/api/defaults"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let turkish = defaults["samples"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "turkish_book")
        .expect("turkish_book sample");

    // 1) Without TOC: inline <!-- page: 12 --> still triggers live page_audit_report.
    let without_toc: Value = client
        .post(server.url("/api/chunk"))
        .json(&json!({
            "markdown": turkish["markdown"].as_str().unwrap(),
            "source": "turkish_book.md",
            "config": Config::default(),
            "toc_locale": "tr"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(without_toc["page_update_report"].is_null());
    assert!(without_toc["page_audit_report"].is_object());
    assert!(
        without_toc["page_audit_report"]["issue_count"]
            .as_u64()
            .unwrap()
            > 0,
        "expected missing_page issues before TOC alignment"
    );

    // 2) With TOC + Turkish locale: matched chunks > 0 and clean audit (issue_count == 0).
    let with_toc_resp = client
        .post(server.url("/api/chunk"))
        .json(&json!({
            "markdown": turkish["markdown"].as_str().unwrap(),
            "source": "turkish_book.md",
            "config": Config::default(),
            "toc_json": turkish["toc_json"].as_str().unwrap(),
            "toc_locale": "tr"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(with_toc_resp.status(), StatusCode::OK);
    let with_toc: Value = with_toc_resp.json().await.unwrap();

    let update_report = &with_toc["page_update_report"];
    assert_eq!(update_report["matched_chunks"].as_u64(), Some(9));
    assert_eq!(update_report["preserved_chunks"].as_u64(), Some(1));
    assert_eq!(update_report["unmatched_chunks"].as_u64(), Some(0));

    let audit_report = &with_toc["page_audit_report"];
    assert_eq!(audit_report["issue_count"].as_u64(), Some(0));
    assert!(audit_report["issues"].as_array().unwrap().is_empty());

    assert_eq!(with_toc["stats"]["max_heading_level"].as_u64(), Some(4));
    assert_eq!(
        with_toc["stats"]["heading_counts"],
        json!({ "h1": 2, "h2": 4, "h3": 2, "h4": 2 })
    );

    // 3) With toc_overwrite = true: 100% of chunks matched from TOC and 0 audit issues.
    let overwrite_toc: Value = client
        .post(server.url("/api/chunk"))
        .json(&json!({
            "markdown": turkish["markdown"].as_str().unwrap(),
            "source": "turkish_book.md",
            "config": Config::default(),
            "toc_json": turkish["toc_json"].as_str().unwrap(),
            "toc_locale": "tr",
            "toc_overwrite": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let total = overwrite_toc["page_update_report"]["total_chunks"]
        .as_u64()
        .unwrap();
    assert_eq!(total, 10);
    assert_eq!(
        overwrite_toc["page_update_report"]["matched_chunks"].as_u64(),
        Some(total)
    );
    assert_eq!(
        overwrite_toc["page_update_report"]["unmatched_chunks"].as_u64(),
        Some(0)
    );
    assert_eq!(
        overwrite_toc["page_audit_report"]["issue_count"].as_u64(),
        Some(0)
    );
}

#[tokio::test]
async fn chunk_endpoint_reports_accurate_heading_counts_excluding_code_and_blockquotes() {
    let server = TestServer::start(Config::default()).await;
    let client = reqwest::Client::new();

    let markdown = r#"---
title: Heading Stats Verification
---

# Top Heading

Intro paragraph.

```bash
# Not an H1 comment
### Not an H3 comment
```

> ## Not an H2 inside blockquote
>
> > ##### Not an H5 nested blockquote

- ###### Not an H6 inside list item

## First Section

Body text.

#### Deep Detail

Nested details.

## Second Section

Closing text.
"#;

    let resp = client
        .post(server.url("/api/chunk"))
        .json(&json!({
            "markdown": markdown,
            "source": "headings.md",
            "config": Config::default()
        }))
        .send()
        .await
        .expect("POST /api/chunk");
    assert_eq!(resp.status(), StatusCode::OK);

    let body: Value = resp.json().await.expect("parse chunk response");
    assert_eq!(body["stats"]["max_heading_level"].as_u64(), Some(4));
    assert_eq!(
        body["stats"]["heading_counts"],
        json!({ "h1": 1, "h2": 2, "h4": 1 })
    );

    // Document with no headings reports empty counts and max_heading_level == 0.
    let no_headings: Value = client
        .post(server.url("/api/chunk"))
        .json(&json!({
            "markdown": "Just plain prose without any headings.\n\n```python\n# comment\n```\n",
            "source": "plain.md",
            "config": Config::default()
        }))
        .send()
        .await
        .expect("POST /api/chunk plain")
        .json()
        .await
        .expect("parse plain response");
    assert_eq!(no_headings["stats"]["max_heading_level"].as_u64(), Some(0));
    assert_eq!(no_headings["stats"]["heading_counts"], json!({}));
}

#[tokio::test]
async fn turkish_book_depth_progression_yields_strictly_increasing_chunks_and_clean_audit() {
    let server = TestServer::start(Config::default()).await;
    let client = reqwest::Client::new();

    let defaults: Value = client
        .get(server.url("/api/defaults"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let turkish = defaults["samples"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "turkish_book")
        .expect("turkish_book sample");

    let md = turkish["markdown"].as_str().unwrap();
    let toc = turkish["toc_json"].as_str().unwrap();

    let mut counts = Vec::new();
    for depth in 1..=4u8 {
        let mut cfg = Config::default();
        cfg.chunk.depth = depth;

        let resp = client
            .post(server.url("/api/chunk"))
            .json(&json!({
                "markdown": md,
                "source": "turkish_book.md",
                "config": cfg,
                "toc_json": toc,
                "toc_locale": "tr"
            }))
            .send()
            .await
            .expect("POST /api/chunk depth progression");
        assert_eq!(resp.status(), StatusCode::OK);

        let body: Value = resp.json().await.expect("parse depth response");
        let chunk_count = body["stats"]["chunk_count"].as_u64().unwrap();
        counts.push(chunk_count);

        assert_eq!(body["stats"]["max_heading_level"].as_u64(), Some(4));
        assert_eq!(
            body["page_update_report"]["unmatched_chunks"].as_u64(),
            Some(0),
            "expected 0 unmatched chunks at depth {depth}"
        );
        assert_eq!(
            body["page_audit_report"]["issue_count"].as_u64(),
            Some(0),
            "expected 0 audit issues at depth {depth}: {:?}",
            body["page_audit_report"]["issues"]
        );
    }

    assert!(
        counts[0] < counts[1] && counts[1] < counts[2] && counts[2] < counts[3],
        "expected strictly increasing chunk counts for depth 1..=4, got {counts:?}"
    );
}

#[tokio::test]
async fn chunk_endpoint_fails_closed_on_invalid_config_yaml_and_toc() {
    let server = TestServer::start(Config::default()).await;
    let client = reqwest::Client::new();

    // 1. overlap >= max_size
    let mut bad_overlap = Config::default();
    bad_overlap.chunk.max_size = Some(32);
    bad_overlap.chunk.overlap = 32;
    let resp = client
        .post(server.url("/api/chunk"))
        .json(&json!({ "markdown": "# A\n\nBody.", "config": bad_overlap }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body: Value = resp.json().await.unwrap();
    assert!(body["error"].as_str().unwrap().contains("overlap"));

    // 2. depth == 0
    let mut bad_depth = Config::default();
    bad_depth.chunk.depth = 0;
    let resp = client
        .post(server.url("/api/chunk"))
        .json(&json!({ "markdown": "# A\n\nBody.", "config": bad_depth }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body: Value = resp.json().await.unwrap();
    assert!(body["error"].as_str().unwrap().contains("depth"));

    // 3. context_template missing {text}
    let mut bad_tpl = Config::default();
    bad_tpl.transform.context_template = Some("{title} > {heading_path}".to_string());
    let resp = client
        .post(server.url("/api/chunk"))
        .json(&json!({ "markdown": "# A\n\nBody.", "config": bad_tpl }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body: Value = resp.json().await.unwrap();
    assert!(body["error"].as_str().unwrap().contains("{text}"));

    // 4. Malformed YAML frontmatter
    let resp = client
        .post(server.url("/api/chunk"))
        .json(&json!({
            "markdown": "---\ntitle: [unterminated\n---\n# Heading\n\nText.",
            "config": Config::default()
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body: Value = resp.json().await.unwrap();
    assert!(body["error"].as_str().is_some());

    // 5. Malformed toc_json
    let resp = client
        .post(server.url("/api/chunk"))
        .json(&json!({
            "markdown": "# Heading\n\nText.",
            "config": Config::default(),
            "toc_json": "{not valid json"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body: Value = resp.json().await.unwrap();
    assert!(body["error"].as_str().unwrap().contains("TOC"));
}

#[tokio::test]
async fn export_endpoint_returns_downloadable_jsonl_and_pretty_json() {
    let server = TestServer::start(Config::default()).await;
    let client = reqwest::Client::new();

    let chunks = chunk_markdown(
        "# Alpha\n\nFirst paragraph.\n\n## Beta\n\nSecond paragraph.\n",
        "sample.md",
        &Config::default(),
    )
    .expect("chunk markdown");

    // JSONL export
    let jsonl_resp = client
        .post(server.url("/api/export"))
        .json(&json!({
            "chunks": chunks,
            "format": "jsonl",
            "pretty": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(jsonl_resp.status(), StatusCode::OK);
    assert!(jsonl_resp
        .headers()
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .starts_with("application/x-ndjson"));
    assert_eq!(
        jsonl_resp.headers().get("content-disposition").unwrap(),
        "attachment; filename=\"chunks.jsonl\""
    );
    let jsonl_body = jsonl_resp.text().await.unwrap();
    let lines: Vec<&str> = jsonl_body.lines().collect();
    assert_eq!(lines.len(), chunks.len());
    for line in lines {
        let parsed: Chunk = serde_json::from_str(line).expect("valid JSONL line");
        assert!(!parsed.id.is_empty());
    }

    // Pretty JSON export
    let json_resp = client
        .post(server.url("/api/export"))
        .json(&json!({
            "chunks": chunks,
            "format": "json",
            "pretty": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(json_resp.status(), StatusCode::OK);
    assert!(json_resp
        .headers()
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .starts_with("application/json"));
    assert_eq!(
        json_resp.headers().get("content-disposition").unwrap(),
        "attachment; filename=\"chunks.json\""
    );
    let json_body = json_resp.text().await.unwrap();
    assert!(json_body.contains("\n  {"));
    let parsed_chunks: Vec<Chunk> = serde_json::from_str(&json_body).expect("valid JSON array");
    assert_eq!(parsed_chunks.len(), chunks.len());
}

#[tokio::test]
async fn pipeline_run_embeds_writes_sqlite_and_never_leaks_secrets() {
    let server = TestServer::start(Config::default()).await;
    let mock_embed = MockEmbedServer::start(4).await;
    let client = reqwest::Client::new();
    let temp = TempDir::new().expect("temp dir");
    let db_path = temp.path().join("workbench_pipeline.db");

    // 1. Empty chunks fails closed with 400
    let empty_resp = client
        .post(server.url("/api/pipeline/run"))
        .json(&json!({
            "chunks": [],
            "embed": {
                "base_url": mock_embed.base_url,
                "model": "test-embed-v1"
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(empty_resp.status(), StatusCode::BAD_REQUEST);
    let empty_err: Value = empty_resp.json().await.unwrap();
    assert!(empty_err["error"].as_str().unwrap().contains("empty"));

    // 2. Valid chunks -> embed via local mock + upsert into SQLite
    let chunks = chunk_markdown(
        "# One\n\nAlpha body text.\n\n# Two\n\nBeta body text.\n",
        "pipeline.md",
        &Config::default(),
    )
    .expect("chunk markdown");
    let secret = "sk-ephemeral-secret-do-not-leak";

    let run_resp = client
        .post(server.url("/api/pipeline/run"))
        .json(&json!({
            "chunks": chunks,
            "embed": {
                "base_url": mock_embed.base_url,
                "model": "test-embed-v1",
                "batch_size": 16
            },
            "embed_api_key": secret,
            "sink": {
                "target": "sqlite",
                "use_original_text": false,
                "sqlite": {
                    "path": db_path.to_str().unwrap()
                }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(run_resp.status(), StatusCode::OK);
    let raw_body = run_resp.text().await.unwrap();
    assert!(
        !raw_body.contains(secret),
        "API key must never be echoed in response body"
    );

    let parsed: Value = serde_json::from_str(&raw_body).unwrap();
    assert_eq!(parsed["embedded_count"].as_u64(), Some(chunks.len() as u64));
    assert_eq!(
        parsed["embed_report"]["embedded_chunks"].as_u64(),
        Some(chunks.len() as u64)
    );
    assert_eq!(parsed["embed_report"]["embedding_dim"].as_u64(), Some(4));
    assert_eq!(parsed["upload_report"]["target"].as_str(), Some("sqlite"));
    assert_eq!(
        parsed["upload_report"]["uploaded_chunks"].as_u64(),
        Some(chunks.len() as u64)
    );

    // Verify mock server received Authorization Bearer token
    let recorded = mock_embed.recorded();
    assert_eq!(recorded.len(), 1);
    assert_eq!(
        recorded[0].headers.get("authorization").map(String::as_str),
        Some("Bearer sk-ephemeral-secret-do-not-leak")
    );

    // Verify exact rows in SQLite
    let conn = Connection::open(&db_path).expect("open sqlite db");
    let mut stmt = conn
        .prepare("SELECT id, text, embedding_dim, embedding FROM chunks ORDER BY rowid ASC")
        .expect("prepare query");
    let rows: Vec<(String, String, usize, Vec<f32>)> = stmt
        .query_map([], |row| {
            let id: String = row.get(0)?;
            let text: String = row.get(1)?;
            let dim: usize = row.get(2)?;
            let blob: Vec<u8> = row.get(3)?;
            Ok((id, text, dim, decode_embedding_f32(&blob).unwrap()))
        })
        .unwrap()
        .map(|r| r.unwrap())
        .collect();

    assert_eq!(rows.len(), chunks.len());
    for (idx, (id, text, dim, vec)) in rows.iter().enumerate() {
        assert_eq!(id, &chunks[idx].id);
        assert_eq!(text, &chunks[idx].text);
        assert_eq!(*dim, 4);
        assert_eq!(vec.len(), 4);
    }
}

#[tokio::test]
async fn chunk_endpoint_rejects_oversized_payload_with_413() {
    let server = TestServer::start(Config::default()).await;
    let client = reqwest::Client::new();

    let huge = "a".repeat(md2rag::web::MAX_BODY_BYTES + 1024);
    let resp = client
        .post(server.url("/api/chunk"))
        .header("content-type", "application/json")
        .body(format!("{{\"markdown\":\"{huge}\"}}"))
        .send()
        .await
        .expect("send oversized request");
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
}

#[test]
fn cli_serve_help_displays_host_port_and_open_flags() {
    let mut cmd = Command::cargo_bin("md2rag").expect("binary md2rag");
    cmd.args(["serve", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("--host"))
        .stdout(predicate::str::contains("--port"))
        .stdout(predicate::str::contains("--open"));
}
