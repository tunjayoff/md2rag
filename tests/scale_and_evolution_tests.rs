use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use assert_cmd::Command;
use md2rag::{
    content_hash, decode_embedding_f32, deterministic_chunk_id, read_embedded_chunks, Chunk,
    ChunkMetadata, DistanceMetric, EmbedConfig, EmbeddedChunk, EmbeddingClient, HnswConfig,
    QdrantConfig, QdrantSink, SqliteConfig, SqliteSink, VectorSink,
};
use rusqlite::Connection;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use uuid::Uuid;

fn md2rag_cmd() -> Command {
    Command::cargo_bin("md2rag").expect("binary md2rag should build")
}

#[derive(Debug, Clone)]
struct RecordedRequest {
    method: String,
    path: String,
    body: String,
}

struct MockServer {
    base_url: String,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

impl MockServer {
    async fn start<F>(handler: F) -> Self
    where
        F: Fn(&RecordedRequest) -> (u16, String) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind local mock listener");
        let addr = listener.local_addr().expect("local addr");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = Arc::clone(&requests);
        let handler = Arc::new(handler);

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let reqs_inner = Arc::clone(&reqs_clone);
                let handler_inner = Arc::clone(&handler);

                tokio::spawn(async move {
                    if let Some(req) = read_http_request(&mut stream).await {
                        let (status, body) = handler_inner(&req);
                        reqs_inner.lock().unwrap().push(req);
                        let reason = match status {
                            200 => "OK",
                            400 => "Bad Request",
                            404 => "Not Found",
                            500 => "Internal Server Error",
                            _ => "Status",
                        };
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

    fn recorded(&self) -> Vec<RecordedRequest> {
        self.requests.lock().unwrap().clone()
    }

    fn clear(&self) {
        self.requests.lock().unwrap().clear();
    }
}

async fn read_http_request(stream: &mut tokio::net::TcpStream) -> Option<RecordedRequest> {
    let mut buf = Vec::with_capacity(8192);
    let mut tmp = [0u8; 4096];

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
        .map(|i| {
            let b = raw[i % raw.len()];
            (f32::from(b) - 127.5) / 127.5
        })
        .collect()
}

fn build_synthetic_chunk(source: &str, section_idx: usize, text: &str) -> Chunk {
    let heading = format!("Section {section_idx:04}");
    let heading_path = vec![heading.clone()];
    let mut headings = BTreeMap::new();
    headings.insert("h1".to_string(), heading);
    Chunk {
        id: deterministic_chunk_id(source, &heading_path, 0),
        text: text.to_string(),
        original_text: Some(format!("# Section {section_idx:04}\n{text}")),
        content_hash: content_hash(text),
        token_count: text.split_whitespace().count().max(1),
        char_count: text.chars().count(),
        metadata: ChunkMetadata {
            source: source.to_string(),
            title: Some("Stress Corpus".to_string()),
            headings,
            heading_path,
            page_number: Some((section_idx + 1) as u32),
            chunk_index: 0,
            chunk_count: 1,
            frontmatter: BTreeMap::new(),
        },
    }
}

#[derive(Debug, Clone)]
struct StoredRow {
    source: String,
    text: String,
    content_hash: String,
    embedding: Vec<f32>,
}

fn read_sqlite_rows(db_path: &std::path::Path) -> HashMap<String, StoredRow> {
    let conn = Connection::open(db_path).expect("open sqlite db");
    let mut stmt = conn
        .prepare("SELECT id, source, text, content_hash, embedding FROM chunks")
        .unwrap();
    let rows = stmt
        .query_map([], |row| {
            let id: String = row.get(0)?;
            let source: String = row.get(1)?;
            let text: String = row.get(2)?;
            let content_hash: String = row.get(3)?;
            let blob: Vec<u8> = row.get(4)?;
            Ok((id, source, text, content_hash, blob))
        })
        .unwrap();

    let mut out = HashMap::new();
    for item in rows {
        let (id, source, text, content_hash, blob) = item.unwrap();
        let embedding = decode_embedding_f32(&blob).unwrap();
        out.insert(
            id,
            StoredRow {
                source,
                text,
                content_hash,
                embedding,
            },
        );
    }
    out
}

/// Scenario 1: 3-run incremental corpus evolution (`md2rag run` + `--cache` + `SqliteSink`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn three_run_incremental_corpus_evolution_with_cache_and_sqlite() {
    let server = MockServer::start(|req| {
        if req.method == "POST" && req.path == "/v1/embeddings" {
            let parsed: Value = serde_json::from_str(&req.body).unwrap();
            let inputs = parsed["input"].as_array().unwrap();
            let data: Vec<Value> = inputs
                .iter()
                .enumerate()
                .map(|(idx, item)| {
                    let text = item.as_str().unwrap();
                    json!({
                        "index": idx,
                        "embedding": deterministic_vec_for_text(text, 8),
                    })
                })
                .collect();
            (200, json!({ "data": data }).to_string())
        } else {
            (404, json!({ "error": "not found" }).to_string())
        }
    })
    .await;

    let dir = TempDir::new().unwrap();
    let corpus_dir = dir.path().join("docs");
    std::fs::create_dir_all(&corpus_dir).unwrap();

    let doc_a = corpus_dir.join("doc_a.md");
    let doc_b = corpus_dir.join("doc_b.md");
    let doc_c = corpus_dir.join("doc_c.md");
    let cache_path = dir.path().join("cache.jsonl");
    let db_path = dir.path().join("vectors.db");

    std::fs::write(
        &doc_a,
        "# Alpha One\nAlpha first body.\n\n## Alpha Two\nAlpha second body.\n",
    )
    .unwrap();
    std::fs::write(
        &doc_b,
        "# Beta One\nBeta stable section.\n\n## Beta Two\nBeta original mutable section.\n",
    )
    .unwrap();
    std::fs::write(
        &doc_c,
        "# Gamma One\nGamma first body.\n\n## Gamma Two\nGamma second body.\n",
    )
    .unwrap();

    let run_pipeline = |work_dir: std::path::PathBuf,
                        base_url: String,
                        cache: std::path::PathBuf,
                        db: std::path::PathBuf| {
        tokio::task::spawn_blocking(move || {
            md2rag_cmd()
                .current_dir(&work_dir)
                .args([
                    "run",
                    "docs",
                    "--to",
                    "sqlite",
                    "--sqlite-path",
                    db.to_str().unwrap(),
                    "--base-url",
                    &format!("{base_url}/v1"),
                    "--model",
                    "evo-embed",
                    "--dimensions",
                    "8",
                    "--cache",
                    cache.to_str().unwrap(),
                    "--output",
                    cache.to_str().unwrap(),
                ])
                .assert()
                .success()
                .get_output()
                .stderr
                .clone()
        })
    };

    // --- Run 1: Initial full embed of 3 files (6 chunks) ---
    let stderr1 = run_pipeline(
        dir.path().to_path_buf(),
        server.base_url.clone(),
        cache_path.clone(),
        db_path.clone(),
    )
    .await
    .unwrap();
    let stderr1_str = String::from_utf8(stderr1).unwrap();
    assert!(
        stderr1_str.contains("Embedded 6 chunk(s) (6 new, 0 cached"),
        "unexpected run 1 stderr: {stderr1_str}"
    );

    let run1_embedded_inputs: Vec<String> = server
        .recorded()
        .iter()
        .flat_map(|req| {
            let parsed: Value = serde_json::from_str(&req.body).unwrap();
            parsed["input"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(run1_embedded_inputs.len(), 6);

    let cache_records_run1 = read_embedded_chunks(Some(&cache_path)).unwrap();
    assert_eq!(cache_records_run1.len(), 6);
    let rows_run1 = read_sqlite_rows(&db_path);
    assert_eq!(rows_run1.len(), 6);

    let beta_two_id = deterministic_chunk_id(
        "docs/doc_b.md",
        &["Beta One".to_string(), "Beta Two".to_string()],
        0,
    );
    let beta_two_before = rows_run1
        .get(&beta_two_id)
        .expect("Beta Two chunk must exist after run 1")
        .clone();
    assert!(beta_two_before
        .text
        .contains("Beta original mutable section."));

    // --- Run 2: Zero changes -> 0 API requests, SQLite untouched ---
    server.clear();
    let stderr2 = run_pipeline(
        dir.path().to_path_buf(),
        server.base_url.clone(),
        cache_path.clone(),
        db_path.clone(),
    )
    .await
    .unwrap();
    let stderr2_str = String::from_utf8(stderr2).unwrap();
    assert!(
        stderr2_str.contains("Embedded 6 chunk(s) (0 new, 6 cached"),
        "unexpected run 2 stderr: {stderr2_str}"
    );
    assert_eq!(
        server.recorded().len(),
        0,
        "run 2 with zero changes must send 0 API requests"
    );

    let rows_run2 = read_sqlite_rows(&db_path);
    assert_eq!(rows_run2.len(), 6);
    for (id, before) in &rows_run1 {
        let after = rows_run2.get(id).expect("chunk id preserved in run 2");
        assert_eq!(after.content_hash, before.content_hash);
        assert_eq!(after.text, before.text);
        assert_eq!(after.embedding, before.embedding);
    }

    // --- Run 3: Edit 1 section in doc_b.md + add new doc_d.md (2 sections) ---
    server.clear();
    std::fs::write(
        &doc_b,
        "# Beta One\nBeta stable section.\n\n## Beta Two\nBeta UPDATED content in run three.\n",
    )
    .unwrap();
    std::fs::write(
        corpus_dir.join("doc_d.md"),
        "# Delta One\nDelta brand new first section.\n\n## Delta Two\nDelta brand new second section.\n",
    )
    .unwrap();

    let stderr3 = run_pipeline(
        dir.path().to_path_buf(),
        server.base_url.clone(),
        cache_path.clone(),
        db_path.clone(),
    )
    .await
    .unwrap();
    let stderr3_str = String::from_utf8(stderr3).unwrap();
    assert!(
        stderr3_str.contains("Embedded 8 chunk(s) (3 new, 5 cached"),
        "unexpected run 3 stderr: {stderr3_str}"
    );

    let run3_embedded_inputs: Vec<String> = server
        .recorded()
        .iter()
        .flat_map(|req| {
            let parsed: Value = serde_json::from_str(&req.body).unwrap();
            parsed["input"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(
        run3_embedded_inputs.len(),
        3,
        "only 1 edited section + 2 new sections should be sent to API, got: {run3_embedded_inputs:?}"
    );
    assert!(run3_embedded_inputs
        .iter()
        .any(|t| t.contains("Beta UPDATED content in run three.")));
    assert!(run3_embedded_inputs
        .iter()
        .any(|t| t.contains("Delta brand new first section.")));
    assert!(run3_embedded_inputs
        .iter()
        .any(|t| t.contains("Delta brand new second section.")));
    assert!(!run3_embedded_inputs.iter().any(|t| t.contains("Alpha")));
    assert!(!run3_embedded_inputs.iter().any(|t| t.contains("Gamma")));
    assert!(!run3_embedded_inputs
        .iter()
        .any(|t| t.contains("Beta stable section.")));

    let rows_run3 = read_sqlite_rows(&db_path);
    assert_eq!(rows_run3.len(), 8);

    // Edited chunk kept the EXACT same deterministic ID with updated text, content_hash, and vector
    let beta_two_after = rows_run3
        .get(&beta_two_id)
        .expect("edited chunk keeps same deterministic ID");
    assert!(beta_two_after
        .text
        .contains("Beta UPDATED content in run three."));
    assert_ne!(beta_two_after.content_hash, beta_two_before.content_hash);
    assert_eq!(
        beta_two_after.embedding,
        deterministic_vec_for_text(&beta_two_after.text, 8)
    );

    // All 5 unchanged chunks from doc_a, doc_b (section 1), and doc_c are untouched
    let mut untouched_count = 0usize;
    for (id, before) in &rows_run1 {
        if id == &beta_two_id {
            continue;
        }
        let after = rows_run3
            .get(id)
            .expect("unchanged chunk must remain in SQLite");
        assert_eq!(after.source, before.source);
        assert_eq!(after.content_hash, before.content_hash);
        assert_eq!(after.text, before.text);
        assert_eq!(after.embedding, before.embedding);
        untouched_count += 1;
    }
    assert_eq!(untouched_count, 5);

    // New chunks from doc_d.md are persisted
    let delta_count = rows_run3
        .values()
        .filter(|r| r.source == "docs/doc_d.md")
        .count();
    assert_eq!(delta_count, 2);
}

/// Scenario 2: Large multi-batch embedding stress (`EmbeddingClient`) with odd `batch_size = 17`
/// across 250 chunks, followed by partial re-embedding with 123 pre-cached entries.
#[tokio::test]
async fn large_multi_batch_embedding_client_stress_and_partial_cache() {
    let server = MockServer::start(|req| {
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/embeddings");
        let parsed: Value = serde_json::from_str(&req.body).unwrap();
        let inputs = parsed["input"].as_array().unwrap();
        // Return items in reversed index order to exercise index re-ordering at scale
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .rev()
            .map(|(idx, item)| {
                let text = item.as_str().unwrap();
                json!({
                    "index": idx,
                    "embedding": deterministic_vec_for_text(text, 8),
                })
            })
            .collect();
        (200, json!({ "data": data }).to_string())
    })
    .await;

    let chunks: Vec<Chunk> = (0..250)
        .map(|i| {
            build_synthetic_chunk(
                "scale.md",
                i,
                &format!("Scale embedding payload number {i:04} with deterministic text."),
            )
        })
        .collect();

    let cfg = EmbedConfig {
        base_url: format!("{}/v1", server.base_url),
        model: "stress-embed".to_string(),
        batch_size: 17,
        max_retries: 1,
        timeout_secs: 15,
        dimensions: Some(8),
        ..EmbedConfig::default()
    };

    let client = EmbeddingClient::new(cfg, None)
        .unwrap()
        .with_retry_base_delay(Duration::from_millis(1));

    // Pass 1: Cold embed of 250 chunks -> ceil(250 / 17) = 15 batches (14 x 17 + 1 x 12)
    let (embedded_all, report_cold) = client.embed_chunks(&chunks, &[]).await.unwrap();
    assert_eq!(report_cold.total_chunks, 250);
    assert_eq!(report_cold.embedded_chunks, 250);
    assert_eq!(report_cold.cached_chunks, 0);
    assert_eq!(report_cold.embedding_dim, 8);
    assert_eq!(embedded_all.len(), 250);

    let cold_batch_sizes: Vec<usize> = server
        .recorded()
        .iter()
        .map(|req| {
            let parsed: Value = serde_json::from_str(&req.body).unwrap();
            parsed["input"].as_array().unwrap().len()
        })
        .collect();
    assert_eq!(cold_batch_sizes.len(), 15);
    assert_eq!(cold_batch_sizes.iter().sum::<usize>(), 250);
    assert!(cold_batch_sizes[..14].iter().all(|&n| n == 17));
    assert_eq!(cold_batch_sizes[14], 12);

    for (chunk, rec) in chunks.iter().zip(embedded_all.iter()) {
        assert_eq!(rec.chunk.id, chunk.id);
        assert_eq!(rec.chunk.text, chunk.text);
        assert_eq!(rec.embedding, deterministic_vec_for_text(&chunk.text, 8));
    }

    // Pass 2: Re-embed with 123 scattered pre-cached entries -> 127 uncached in ceil(127/17) = 8 batches
    server.clear();
    let partial_cache: Vec<EmbeddedChunk> = embedded_all
        .iter()
        .enumerate()
        .filter(|(idx, _)| idx % 2 == 0)
        .take(123)
        .map(|(_, rec)| rec.clone())
        .collect();
    assert_eq!(partial_cache.len(), 123);

    let (embedded_warm, report_warm) = client.embed_chunks(&chunks, &partial_cache).await.unwrap();
    assert_eq!(report_warm.total_chunks, 250);
    assert_eq!(report_warm.cached_chunks, 123);
    assert_eq!(report_warm.embedded_chunks, 127);
    assert_eq!(report_warm.embedding_dim, 8);
    assert_eq!(embedded_warm.len(), 250);

    let warm_batch_sizes: Vec<usize> = server
        .recorded()
        .iter()
        .map(|req| {
            let parsed: Value = serde_json::from_str(&req.body).unwrap();
            parsed["input"].as_array().unwrap().len()
        })
        .collect();
    assert_eq!(warm_batch_sizes.len(), 8);
    assert_eq!(warm_batch_sizes.iter().sum::<usize>(), 127);
    assert!(warm_batch_sizes[..7].iter().all(|&n| n == 17));
    assert_eq!(warm_batch_sizes[7], 8);

    // Exact order and vector fidelity preserved across mixed cached + newly embedded slots
    for (orig, warm) in embedded_all.iter().zip(embedded_warm.iter()) {
        assert_eq!(warm.chunk.id, orig.chunk.id);
        assert_eq!(warm.chunk.text, orig.chunk.text);
        assert_eq!(warm.embedding, orig.embedding);
    }
}

/// Scenario 3: Large multi-batch Qdrant upload stress (`QdrantSink`) with odd `batch_size = 37`
/// across 250 embedded chunks (7 batches: 6x37 + 1x28).
#[tokio::test]
async fn large_multi_batch_qdrant_upload_stress() {
    let created = Arc::new(Mutex::new(false));
    let created_flag = Arc::clone(&created);

    let server = MockServer::start(move |req| {
        if req.method == "GET" && req.path == "/collections/stress_col" {
            let exists = *created_flag.lock().unwrap();
            if exists {
                (200, json!({ "status": "ok" }).to_string())
            } else {
                (
                    404,
                    json!({ "status": { "error": "Not found" } }).to_string(),
                )
            }
        } else if req.method == "PUT" && req.path.starts_with("/collections/stress_col?timeout=") {
            *created_flag.lock().unwrap() = true;
            (200, json!({ "result": true, "status": "ok" }).to_string())
        } else if req.method == "PUT" && req.path == "/collections/stress_col/points?wait=true" {
            (
                200,
                json!({ "result": { "status": "completed" } }).to_string(),
            )
        } else {
            (404, json!({ "error": "unexpected route" }).to_string())
        }
    })
    .await;

    let records: Vec<EmbeddedChunk> = (0..250)
        .map(|i| {
            let text = format!("Qdrant stress point body {i:04}.");
            let chunk = build_synthetic_chunk("qdrant_scale.md", i, &text);
            let vec = deterministic_vec_for_text(&text, 8);
            EmbeddedChunk {
                chunk,
                embedding: vec,
                embedding_model: "stress-embed".to_string(),
                embedding_dim: 8,
            }
        })
        .collect();

    let cfg = QdrantConfig {
        url: server.base_url.clone(),
        collection: "stress_col".to_string(),
        distance: DistanceMetric::Cosine,
        create_collection: true,
        batch_size: 37,
        timeout_secs: 15,
        hnsw: HnswConfig::default(),
        ..QdrantConfig::default()
    };

    let sink = QdrantSink::new(cfg, None, false).unwrap();
    let report = sink.upsert(&records).await.unwrap();

    assert_eq!(report.target, "qdrant");
    assert_eq!(report.uploaded_chunks, 250);
    assert!(report.collection_created);

    let recorded = server.recorded();
    let upsert_reqs: Vec<&RecordedRequest> = recorded
        .iter()
        .filter(|r| r.method == "PUT" && r.path == "/collections/stress_col/points?wait=true")
        .collect();

    assert_eq!(upsert_reqs.len(), 7);

    let mut batch_sizes = Vec::new();
    let mut uploaded_ids = HashSet::new();
    for req in upsert_reqs {
        let parsed: Value = serde_json::from_str(&req.body).unwrap();
        let points = parsed["points"].as_array().unwrap();
        batch_sizes.push(points.len());
        for pt in points {
            let id = pt["id"].as_str().unwrap();
            let parsed_uuid = Uuid::parse_str(id).expect("valid UUID");
            assert_eq!(parsed_uuid.get_version_num(), 5);
            assert!(
                uploaded_ids.insert(id.to_string()),
                "duplicate point ID {id}"
            );
        }
    }

    assert_eq!(batch_sizes, vec![37, 37, 37, 37, 37, 37, 28]);
    let expected_ids: HashSet<String> = records.iter().map(|r| r.chunk.id.clone()).collect();
    assert_eq!(uploaded_ids.len(), 250);
    assert_eq!(uploaded_ids, expected_ids);
}

/// Scenario 4: Large SQLite upsert & idempotency stress (`SqliteSink`) with 500 dim-16 records.
#[tokio::test]
async fn large_sqlite_upsert_and_idempotency_stress() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("stress_500.db");

    let sink = SqliteSink::new(
        SqliteConfig {
            path: db_path.to_str().unwrap().to_string(),
        },
        false,
    )
    .unwrap();

    // First upsert: 500 embedded chunks (dim 16)
    let initial_records: Vec<EmbeddedChunk> = (0..500)
        .map(|i| {
            let text = format!("SQLite initial payload record {i:04}.");
            let chunk = build_synthetic_chunk("sqlite_scale.md", i, &text);
            let vec = deterministic_vec_for_text(&text, 16);
            EmbeddedChunk {
                chunk,
                embedding: vec,
                embedding_model: "stress-embed-16".to_string(),
                embedding_dim: 16,
            }
        })
        .collect();

    let report1 = sink.upsert(&initial_records).await.unwrap();
    assert_eq!(report1.target, "sqlite");
    assert_eq!(report1.uploaded_chunks, 500);
    assert!(report1.collection_created);

    let rows_after_first = read_sqlite_rows(&db_path);
    assert_eq!(rows_after_first.len(), 500);

    // Second upsert: modify all 500 texts, content_hashes, and dim-16 vectors keeping exact same IDs
    let updated_records: Vec<EmbeddedChunk> = initial_records
        .iter()
        .enumerate()
        .map(|(i, rec)| {
            let new_text = format!("SQLite UPDATED payload record {i:04} v2.");
            let mut updated_chunk = rec.chunk.clone();
            updated_chunk.text = new_text.clone();
            updated_chunk.content_hash = content_hash(&new_text);
            updated_chunk.char_count = new_text.chars().count();
            updated_chunk.token_count = new_text.split_whitespace().count();
            // Craft distinct non-trivial IEEE-754 f32 values including negative & fractional values
            let new_vec: Vec<f32> = (0..16)
                .map(|d| ((i * 16 + d) as f32 * 0.125) - 31.375)
                .collect();
            EmbeddedChunk {
                chunk: updated_chunk,
                embedding: new_vec,
                embedding_model: "stress-embed-16".to_string(),
                embedding_dim: 16,
            }
        })
        .collect();

    let report2 = sink.upsert(&updated_records).await.unwrap();
    assert_eq!(report2.uploaded_chunks, 500);
    assert!(!report2.collection_created);

    let rows_after_second = read_sqlite_rows(&db_path);
    assert_eq!(rows_after_second.len(), 500);

    // Verify all 500 rows updated in place and vectors decode bit-for-bit identically
    for rec in &updated_records {
        let row = rows_after_second
            .get(&rec.chunk.id)
            .expect("id must exist after re-upsert");
        assert_eq!(row.text, rec.chunk.text);
        assert_eq!(row.content_hash, rec.chunk.content_hash);
        assert_eq!(row.embedding.len(), 16);
        for (got, exp) in row.embedding.iter().zip(rec.embedding.iter()) {
            assert_eq!(got.to_bits(), exp.to_bits());
        }
    }
}
