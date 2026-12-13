use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use assert_cmd::Command;
use md2rag::{
    content_hash, decode_embedding_f32, deterministic_chunk_id, read_embedded_chunks, write_chunks,
    write_embedded_chunks, Chunk, ChunkMetadata, Config, ConfigOverrides, DistanceMetric,
    EmbedConfig, EmbeddedChunk, EmbeddingClient, HnswConfig, Md2RagError, OutputFormat,
    QdrantConfig, QdrantSink, SqliteConfig, SqliteSink, UploadReport, VectorSink,
};
use predicates::prelude::*;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[derive(Debug, Clone)]
struct RecordedRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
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
        F: Fn(usize, &RecordedRequest) -> (u16, String) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind local mock listener");
        let addr = listener.local_addr().expect("local addr");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = Arc::clone(&requests);
        let handler = Arc::new(handler);

        let handle = tokio::spawn(async move {
            let mut seq: usize = 0;
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let req_num = seq;
                seq += 1;
                let reqs_inner = Arc::clone(&reqs_clone);
                let handler_inner = Arc::clone(&handler);

                tokio::spawn(async move {
                    if let Some(req) = read_http_request(&mut stream).await {
                        let (status, body) = handler_inner(req_num, &req);
                        reqs_inner.lock().unwrap().push(req);
                        let reason = match status {
                            200 => "OK",
                            400 => "Bad Request",
                            401 => "Unauthorized",
                            404 => "Not Found",
                            429 => "Too Many Requests",
                            500 => "Internal Server Error",
                            503 => "Service Unavailable",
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

    let mut headers = HashMap::new();
    let mut content_length: usize = 0;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let key = name.trim().to_ascii_lowercase();
            let val = value.trim().to_string();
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

    let body_end = (header_end + content_length).min(buf.len());
    let body = String::from_utf8_lossy(&buf[header_end..body_end]).to_string();

    Some(RecordedRequest {
        method,
        path,
        headers,
        body,
    })
}

fn sample_chunk(
    source: &str,
    heading: &str,
    idx: usize,
    text: &str,
    original: Option<&str>,
) -> Chunk {
    let heading_path = vec![heading.to_string()];
    let mut headings = BTreeMap::new();
    headings.insert("h1".to_string(), heading.to_string());
    Chunk {
        id: deterministic_chunk_id(source, &heading_path, idx),
        text: text.to_string(),
        original_text: original.map(str::to_string),
        content_hash: content_hash(text),
        token_count: text.split_whitespace().count().max(1),
        char_count: text.chars().count(),
        metadata: ChunkMetadata {
            source: source.to_string(),
            title: Some("Test Doc".to_string()),
            headings,
            heading_path,
            page_number: Some((idx + 1) as u32),
            chunk_index: idx,
            chunk_count: 1,
            frontmatter: BTreeMap::new(),
        },
    }
}

fn deterministic_vec_for_text(text: &str, dim: usize) -> Vec<f32> {
    let bytes = blake3::hash(text.as_bytes());
    let raw = bytes.as_bytes();
    (0..dim)
        .map(|i| f32::from(raw[i % raw.len()]) / 255.0)
        .collect()
}

fn md2rag_cmd() -> Command {
    Command::cargo_bin("md2rag").expect("binary md2rag should build")
}

#[tokio::test]
async fn embedding_client_batches_sorts_out_of_order_and_handles_optional_auth() {
    let server = MockServer::start(|_seq, req| {
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/embeddings");
        let parsed: Value = serde_json::from_str(&req.body).unwrap();
        let inputs = parsed["input"].as_array().unwrap();
        // Deliberately return items in reverse index order to test sorting.
        let mut data = Vec::new();
        for (idx, item) in inputs.iter().enumerate().rev() {
            let text = item.as_str().unwrap();
            data.push(json!({
                "index": idx,
                "embedding": deterministic_vec_for_text(text, 4),
            }));
        }
        (200, json!({ "data": data }).to_string())
    })
    .await;

    let chunks: Vec<Chunk> = (0..5)
        .map(|i| {
            sample_chunk(
                "doc.md",
                &format!("Sec {i}"),
                0,
                &format!("chunk body number {i}"),
                None,
            )
        })
        .collect();

    let cfg = EmbedConfig {
        base_url: format!("{}/v1/", server.base_url),
        model: "test-embed".to_string(),
        batch_size: 2,
        max_retries: 1,
        timeout_secs: 10,
        dimensions: Some(4),
        ..EmbedConfig::default()
    };

    // With API key -> Authorization: Bearer header sent
    let client = EmbeddingClient::new(cfg.clone(), Some("secret-key".to_string()))
        .unwrap()
        .with_retry_base_delay(Duration::from_millis(1));
    let (embedded, report) = client.embed_chunks(&chunks, &[]).await.unwrap();

    assert_eq!(report.total_chunks, 5);
    assert_eq!(report.embedded_chunks, 5);
    assert_eq!(report.cached_chunks, 0);
    assert_eq!(report.embedding_dim, 4);
    assert_eq!(report.model, "test-embed");
    assert_eq!(embedded.len(), 5);

    for (chunk, rec) in chunks.iter().zip(embedded.iter()) {
        assert_eq!(rec.chunk.id, chunk.id);
        assert_eq!(rec.embedding, deterministic_vec_for_text(&chunk.text, 4));
        assert_eq!(rec.embedding_dim, 4);
    }

    let reqs = server.recorded();
    assert_eq!(reqs.len(), 3); // 2 + 2 + 1
    for req in &reqs {
        assert_eq!(
            req.headers.get("authorization").map(String::as_str),
            Some("Bearer secret-key")
        );
    }

    // Without API key (e.g. Ollama / vLLM) -> Authorization header omitted
    let no_auth_client = EmbeddingClient::new(cfg, None).unwrap();
    let (embedded2, _) = no_auth_client
        .embed_chunks(&chunks[..1], &[])
        .await
        .unwrap();
    assert_eq!(embedded2.len(), 1);
    let all_reqs = server.recorded();
    assert_eq!(all_reqs.len(), 4);
    assert!(!all_reqs[3].headers.contains_key("authorization"));
}

#[tokio::test]
async fn embedding_client_retries_transient_429_and_503() {
    let server = MockServer::start(|seq, req| {
        if seq == 0 {
            return (429, json!({"error": "rate limited"}).to_string());
        }
        if seq == 1 {
            return (503, json!({"error": "temporarily unavailable"}).to_string());
        }
        let parsed: Value = serde_json::from_str(&req.body).unwrap();
        let inputs = parsed["input"].as_array().unwrap();
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .map(|(i, v)| {
                json!({
                    "index": i,
                    "embedding": deterministic_vec_for_text(v.as_str().unwrap(), 3),
                })
            })
            .collect();
        (200, json!({"data": data}).to_string())
    })
    .await;

    let cfg = EmbedConfig {
        base_url: server.base_url.clone(),
        model: "retry-model".to_string(),
        batch_size: 4,
        max_retries: 3,
        timeout_secs: 10,
        dimensions: None,
        ..EmbedConfig::default()
    };

    let client = EmbeddingClient::new(cfg, None)
        .unwrap()
        .with_retry_base_delay(Duration::from_millis(1));
    let chunks = vec![sample_chunk("a.md", "H1", 0, "hello retry", None)];

    let (embedded, report) = client.embed_chunks(&chunks, &[]).await.unwrap();
    assert_eq!(embedded.len(), 1);
    assert_eq!(report.embedding_dim, 3);
    assert_eq!(server.recorded().len(), 3);
}

#[tokio::test]
async fn embedding_client_fails_closed_on_errors_and_invalid_payloads() {
    // 1. Persistent HTTP 500
    let server_500 = MockServer::start(|_, _| (500, "internal server failure".to_string())).await;
    let client_500 = EmbeddingClient::new(
        EmbedConfig {
            base_url: server_500.base_url.clone(),
            max_retries: 1,
            ..EmbedConfig::default()
        },
        None,
    )
    .unwrap()
    .with_retry_base_delay(Duration::from_millis(1));
    let chunks = vec![
        sample_chunk("a.md", "A", 0, "alpha", None),
        sample_chunk("a.md", "B", 0, "beta", None),
    ];
    let err = client_500.embed_chunks(&chunks, &[]).await.unwrap_err();
    assert!(matches!(err, Md2RagError::Embedding(_)));
    assert_eq!(server_500.recorded().len(), 2); // initial + 1 retry

    // 2. Non-retryable HTTP 401 fails immediately without retrying
    let server_401 = MockServer::start(|_, _| (401, "unauthorized".to_string())).await;
    let client_401 = EmbeddingClient::new(
        EmbedConfig {
            base_url: server_401.base_url.clone(),
            max_retries: 3,
            ..EmbedConfig::default()
        },
        None,
    )
    .unwrap()
    .with_retry_base_delay(Duration::from_millis(1));
    let err = client_401.embed_chunks(&chunks, &[]).await.unwrap_err();
    assert!(matches!(err, Md2RagError::Embedding(_)));
    assert_eq!(server_401.recorded().len(), 1);

    // 3. Dimension mismatch vs configured dimensions
    let server_dim = MockServer::start(|_, _| {
        (
            200,
            json!({
                "data": [
                    {"index": 0, "embedding": [0.1, 0.2]},
                    {"index": 1, "embedding": [0.3, 0.4]}
                ]
            })
            .to_string(),
        )
    })
    .await;
    let client_dim = EmbeddingClient::new(
        EmbedConfig {
            base_url: server_dim.base_url.clone(),
            dimensions: Some(4),
            ..EmbedConfig::default()
        },
        None,
    )
    .unwrap();
    let err = client_dim.embed_chunks(&chunks, &[]).await.unwrap_err();
    assert!(matches!(err, Md2RagError::Embedding(msg) if msg.contains("dimension mismatch")));

    // 4. Empty vector rejected
    let server_empty = MockServer::start(|_, _| {
        (
            200,
            json!({
                "data": [
                    {"index": 0, "embedding": []},
                    {"index": 1, "embedding": []}
                ]
            })
            .to_string(),
        )
    })
    .await;
    let client_empty = EmbeddingClient::new(
        EmbedConfig {
            base_url: server_empty.base_url.clone(),
            ..EmbedConfig::default()
        },
        None,
    )
    .unwrap();
    let err = client_empty.embed_chunks(&chunks, &[]).await.unwrap_err();
    assert!(matches!(err, Md2RagError::Embedding(msg) if msg.contains("empty embedding vector")));

    // 5. Count mismatch rejected
    let server_count = MockServer::start(|_, _| {
        (
            200,
            json!({
                "data": [
                    {"index": 0, "embedding": [0.1, 0.2, 0.3]}
                ]
            })
            .to_string(),
        )
    })
    .await;
    let client_count = EmbeddingClient::new(
        EmbedConfig {
            base_url: server_count.base_url.clone(),
            ..EmbedConfig::default()
        },
        None,
    )
    .unwrap();
    let err = client_count.embed_chunks(&chunks, &[]).await.unwrap_err();
    assert!(matches!(err, Md2RagError::Embedding(msg) if msg.contains("count mismatch")));
}

#[tokio::test]
async fn embedding_client_incremental_cache_reuses_unchanged_and_reembeds_modified() {
    let server = MockServer::start(|_, req| {
        let parsed: Value = serde_json::from_str(&req.body).unwrap();
        let inputs = parsed["input"].as_array().unwrap();
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .map(|(i, v)| {
                json!({
                    "index": i,
                    "embedding": deterministic_vec_for_text(v.as_str().unwrap(), 4),
                })
            })
            .collect();
        (200, json!({"data": data}).to_string())
    })
    .await;

    let client = EmbeddingClient::new(
        EmbedConfig {
            base_url: server.base_url.clone(),
            model: "cache-model".to_string(),
            batch_size: 16,
            ..EmbedConfig::default()
        },
        None,
    )
    .unwrap();

    let c1 = sample_chunk("doc.md", "One", 0, "unchanged one", None);
    let c2 = sample_chunk("doc.md", "Two", 0, "original two", None);
    let c3 = sample_chunk("doc.md", "Three", 0, "unchanged three", None);

    let (initial_embedded, initial_report) = client
        .embed_chunks(&[c1.clone(), c2.clone(), c3.clone()], &[])
        .await
        .unwrap();
    assert_eq!(initial_report.embedded_chunks, 3);
    assert_eq!(initial_report.cached_chunks, 0);

    // Prepare updated chunks: c1 unchanged (with updated title metadata), c2 text modified, c3 unchanged, c4 new.
    let mut c1_updated_meta = c1.clone();
    c1_updated_meta.metadata.title = Some("Updated Title".to_string());
    let c2_modified = sample_chunk("doc.md", "Two", 0, "modified two text", None);
    let c4_new = sample_chunk("doc.md", "Four", 0, "brand new four", None);

    assert_eq!(c2.id, c2_modified.id);
    assert_ne!(c2.content_hash, c2_modified.content_hash);

    let (updated_embedded, updated_report) = client
        .embed_chunks(
            &[
                c1_updated_meta.clone(),
                c2_modified.clone(),
                c3.clone(),
                c4_new.clone(),
            ],
            &initial_embedded,
        )
        .await
        .unwrap();

    assert_eq!(updated_report.total_chunks, 4);
    assert_eq!(updated_report.cached_chunks, 2);
    assert_eq!(updated_report.embedded_chunks, 2);
    assert_eq!(updated_report.embedding_dim, 4);

    // Verify original ordering preserved and metadata updated on cached entry
    assert_eq!(updated_embedded[0].chunk.id, c1.id);
    assert_eq!(
        updated_embedded[0].chunk.metadata.title.as_deref(),
        Some("Updated Title")
    );
    assert_eq!(updated_embedded[0].embedding, initial_embedded[0].embedding);
    assert_eq!(updated_embedded[1].chunk.id, c2_modified.id);
    assert_eq!(
        updated_embedded[1].embedding,
        deterministic_vec_for_text(&c2_modified.text, 4)
    );
    assert_eq!(updated_embedded[2].chunk.id, c3.id);
    assert_eq!(updated_embedded[3].chunk.id, c4_new.id);

    // Assert the second HTTP request ONLY sent the 2 uncached chunks!
    let reqs = server.recorded();
    assert_eq!(reqs.len(), 2);
    let second_body: Value = serde_json::from_str(&reqs[1].body).unwrap();
    let sent_inputs: Vec<&str> = second_body["input"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(sent_inputs, vec!["modified two text", "brand new four"]);
}

#[tokio::test]
async fn qdrant_sink_creates_missing_collection_and_upserts_points() {
    let server = MockServer::start(|_, req| {
        if req.method == "GET" && req.path == "/collections/my_docs" {
            return (404, json!({"status": {"error": "Not found"}}).to_string());
        }
        (200, json!({"status": "ok", "result": true}).to_string())
    })
    .await;

    let qdrant_cfg = QdrantConfig {
        url: format!("{}/", server.base_url),
        collection: "my_docs".to_string(),
        distance: DistanceMetric::Dot,
        create_collection: true,
        batch_size: 2,
        timeout_secs: 30,
        hnsw: HnswConfig {
            m: 24,
            ef_construct: 256,
            full_scan_threshold: 15_000,
            max_indexing_threads: 2,
            on_disk: true,
        },
        ..QdrantConfig::default()
    };

    let sink = QdrantSink::new(qdrant_cfg, Some("qdrant-secret".to_string()), false).unwrap();

    let records: Vec<EmbeddedChunk> = (0..3)
        .map(|i| {
            let chunk = sample_chunk(
                "guide.md",
                &format!("Part {i}"),
                0,
                &format!("clean text {i}"),
                Some(&format!("# Part {i}\nraw **markdown** {i}")),
            );
            EmbeddedChunk {
                embedding: vec![0.1, 0.2, 0.3, 0.4],
                embedding_model: "test-model".to_string(),
                embedding_dim: 4,
                chunk,
            }
        })
        .collect();

    let report = sink.upsert(&records).await.unwrap();
    assert_eq!(report.target, "qdrant");
    assert_eq!(report.uploaded_chunks, 3);
    assert!(report.collection_created);

    let reqs = server.recorded();
    assert_eq!(reqs.len(), 4); // GET check + PUT create + 2 PUT point batches

    // Verify api-key header on every request
    for req in &reqs {
        assert_eq!(
            req.headers.get("api-key").map(String::as_str),
            Some("qdrant-secret")
        );
    }

    // Verify collection creation body
    assert_eq!(reqs[1].method, "PUT");
    assert_eq!(reqs[1].path, "/collections/my_docs?timeout=30");
    let create_body: Value = serde_json::from_str(&reqs[1].body).unwrap();
    assert_eq!(create_body["vectors"]["size"], 4);
    assert_eq!(create_body["vectors"]["distance"], "Dot");
    assert_eq!(create_body["hnsw_config"]["m"], 24);
    assert_eq!(create_body["hnsw_config"]["ef_construct"], 256);
    assert_eq!(create_body["hnsw_config"]["full_scan_threshold"], 15_000);
    assert_eq!(create_body["hnsw_config"]["max_indexing_threads"], 2);
    assert_eq!(create_body["hnsw_config"]["on_disk"], true);

    // Verify first points batch
    assert_eq!(reqs[2].method, "PUT");
    assert_eq!(reqs[2].path, "/collections/my_docs/points?wait=true");
    let batch1: Value = serde_json::from_str(&reqs[2].body).unwrap();
    let pts1 = batch1["points"].as_array().unwrap();
    assert_eq!(pts1.len(), 2);
    assert_eq!(pts1[0]["id"], records[0].chunk.id);
    assert_eq!(pts1[0]["payload"]["text"], "clean text 0");
    assert_eq!(
        pts1[0]["payload"]["content_hash"],
        records[0].chunk.content_hash
    );
    assert_eq!(pts1[0]["payload"]["embedding_model"], "test-model");
    assert_eq!(pts1[0]["payload"]["metadata"]["source"], "guide.md");

    // Verify second points batch
    let batch2: Value = serde_json::from_str(&reqs[3].body).unwrap();
    assert_eq!(batch2["points"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn qdrant_sink_existing_collection_and_original_text_toggle() {
    let server = MockServer::start(|_, _| (200, json!({"status": "ok"}).to_string())).await;

    let qdrant_cfg = QdrantConfig {
        url: server.base_url.clone(),
        collection: "existing_col".to_string(),
        create_collection: true,
        ..QdrantConfig::default()
    };

    let chunk = sample_chunk(
        "doc.md",
        "Intro",
        0,
        "transformed text",
        Some("# Intro\n**raw markdown**"),
    );
    let record = EmbeddedChunk {
        embedding: vec![1.0, 2.0],
        embedding_model: "m".to_string(),
        embedding_dim: 2,
        chunk,
    };

    // use_original_text = true, no api_key
    let sink_orig = QdrantSink::new(qdrant_cfg.clone(), None, true).unwrap();
    let report = sink_orig
        .upsert(std::slice::from_ref(&record))
        .await
        .unwrap();
    assert!(!report.collection_created);
    assert_eq!(report.uploaded_chunks, 1);

    // use_original_text = false
    let sink_clean = QdrantSink::new(qdrant_cfg, None, false).unwrap();
    sink_clean.upsert(&[record]).await.unwrap();

    let reqs = server.recorded();
    // 2 calls per upsert: GET check + PUT points (no PUT create)
    assert_eq!(reqs.len(), 4);
    assert!(!reqs[0].headers.contains_key("api-key"));

    let orig_body: Value = serde_json::from_str(&reqs[1].body).unwrap();
    assert_eq!(
        orig_body["points"][0]["payload"]["text"],
        "# Intro\n**raw markdown**"
    );

    let clean_body: Value = serde_json::from_str(&reqs[3].body).unwrap();
    assert_eq!(
        clean_body["points"][0]["payload"]["text"],
        "transformed text"
    );
}

#[tokio::test]
async fn qdrant_sink_fails_closed_on_http_400_and_500() {
    let record = EmbeddedChunk {
        chunk: sample_chunk("a.md", "H", 0, "body", None),
        embedding: vec![0.5, 0.5],
        embedding_model: "m".to_string(),
        embedding_dim: 2,
    };

    // 400 on points upsert
    let server_400 = MockServer::start(|_, req| {
        if req.method == "GET" {
            (200, json!({"status": "ok"}).to_string())
        } else {
            (400, json!({"error": "invalid vector dim"}).to_string())
        }
    })
    .await;
    let sink_400 = QdrantSink::new(
        QdrantConfig {
            url: server_400.base_url.clone(),
            ..QdrantConfig::default()
        },
        None,
        false,
    )
    .unwrap();
    let err = sink_400
        .upsert(std::slice::from_ref(&record))
        .await
        .unwrap_err();
    assert!(matches!(err, Md2RagError::Sink(msg) if msg.contains("HTTP 400")));

    // 500 on collection lookup
    let server_500 = MockServer::start(|_, _| (500, "qdrant crashed".to_string())).await;
    let sink_500 = QdrantSink::new(
        QdrantConfig {
            url: server_500.base_url.clone(),
            ..QdrantConfig::default()
        },
        None,
        false,
    )
    .unwrap();
    let err = sink_500.upsert(&[record]).await.unwrap_err();
    assert!(matches!(err, Md2RagError::Sink(msg) if msg.contains("HTTP 500")));
}

#[tokio::test]
async fn sqlite_sink_roundtrips_vectors_and_is_idempotent() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("nested/rag.db");

    let sink = SqliteSink::new(
        SqliteConfig {
            path: db_path.to_string_lossy().to_string(),
        },
        false,
    )
    .unwrap();

    let rec1 = EmbeddedChunk {
        chunk: sample_chunk("book.md", "Ch 1", 0, "first text", Some("# Ch 1\nfirst")),
        embedding: vec![0.25, -0.5, 1.75, 0.0],
        embedding_model: "local-embed".to_string(),
        embedding_dim: 4,
    };
    let rec2 = EmbeddedChunk {
        chunk: sample_chunk("book.md", "Ch 2", 0, "second text", None),
        embedding: vec![-1.0, 0.125, 3.5, 2.0],
        embedding_model: "local-embed".to_string(),
        embedding_dim: 4,
    };

    let report1 = sink.upsert(&[rec1.clone(), rec2.clone()]).await.unwrap();
    assert_eq!(report1.target, "sqlite");
    assert_eq!(report1.uploaded_chunks, 2);
    assert!(report1.collection_created);

    // Inspect stored rows directly
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 2);

        let (stored_text, stored_dim, stored_blob): (String, i64, Vec<u8>) = conn
            .query_row(
                "SELECT text, embedding_dim, embedding FROM chunks WHERE id = ?1",
                [&rec1.chunk.id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap();
        assert_eq!(stored_text, "first text");
        assert_eq!(stored_dim, 4);
        assert_eq!(decode_embedding_f32(&stored_blob).unwrap(), rec1.embedding);
    }

    // Re-upsert modified text & vector with the exact same chunk.id -> idempotent replace
    let mut rec1_updated = rec1.clone();
    rec1_updated.chunk.text = "updated first text".to_string();
    rec1_updated.chunk.content_hash = content_hash(&rec1_updated.chunk.text);
    rec1_updated.embedding = vec![9.0, 8.0, 7.0, 6.0];

    let report2 = sink.upsert(&[rec1_updated.clone()]).await.unwrap();
    assert!(!report2.collection_created);
    assert_eq!(report2.uploaded_chunks, 1);

    let conn = rusqlite::Connection::open(&db_path).unwrap();
    let count: i64 = conn
        .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 2);

    let (stored_text, stored_hash, stored_blob): (String, String, Vec<u8>) = conn
        .query_row(
            "SELECT text, content_hash, embedding FROM chunks WHERE id = ?1",
            [&rec1.chunk.id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .unwrap();
    assert_eq!(stored_text, "updated first text");
    assert_eq!(stored_hash, rec1_updated.chunk.content_hash);
    assert_eq!(
        decode_embedding_f32(&stored_blob).unwrap(),
        vec![9.0, 8.0, 7.0, 6.0]
    );
}

#[tokio::test]
async fn sqlite_sink_fails_closed_on_inconsistent_dimensions() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("should_not_exist.db");

    let sink = SqliteSink::new(
        SqliteConfig {
            path: db_path.to_string_lossy().to_string(),
        },
        false,
    )
    .unwrap();

    let r1 = EmbeddedChunk {
        chunk: sample_chunk("a.md", "A", 0, "one", None),
        embedding: vec![0.1, 0.2, 0.3],
        embedding_model: "m".to_string(),
        embedding_dim: 3,
    };
    let r2 = EmbeddedChunk {
        chunk: sample_chunk("a.md", "B", 0, "two", None),
        embedding: vec![0.1, 0.2, 0.3, 0.4],
        embedding_model: "m".to_string(),
        embedding_dim: 4,
    };

    let err = sink.upsert(&[r1, r2]).await.unwrap_err();
    assert!(
        matches!(err, Md2RagError::Sink(msg) if msg.contains("inconsistent embedding dimension"))
    );
    assert!(!db_path.exists());

    // Non-finite float and invalid blob length fail closed
    let nan_record = EmbeddedChunk {
        chunk: sample_chunk("a.md", "NaN", 0, "nan", None),
        embedding: vec![0.1, f32::NAN, 0.3],
        embedding_model: "m".to_string(),
        embedding_dim: 3,
    };
    let err = sink.upsert(&[nan_record]).await.unwrap_err();
    assert!(matches!(err, Md2RagError::Sink(msg) if msg.contains("non-finite")));
    assert!(decode_embedding_f32(&[1, 2, 3]).is_err());
}

#[test]
fn config_backward_compatibility_env_and_validation_for_embed_and_sink() {
    // Phase 1 TOML without [embed] or [sink] parses cleanly with defaults
    let legacy_toml = "[chunk]\ndepth = 3\n";
    let cfg = Config::from_toml_str(legacy_toml).unwrap();
    assert_eq!(cfg.chunk.depth, 3);
    assert_eq!(cfg.embed.model, "text-embedding-3-small");
    assert_eq!(cfg.sink.qdrant.collection, "md2rag");
    assert_eq!(cfg.sink.sqlite.path, "md2rag.db");

    // Env precedence: MD2RAG_EMBED_BASE_URL > OPENAI_BASE_URL, MD2RAG_QDRANT_URL > QDRANT_URL
    let env_map: HashMap<&str, &str> = [
        ("OPENAI_BASE_URL", "http://openai-fallback"),
        ("MD2RAG_EMBED_BASE_URL", "http://md2rag-primary"),
        ("QDRANT_URL", "http://qdrant-fallback:6333"),
        ("MD2RAG_QDRANT_COLLECTION", "env_col"),
        ("MD2RAG_SQLITE_PATH", "custom.db"),
    ]
    .into_iter()
    .collect();

    let resolved = Config::load_with_env(
        None,
        std::path::Path::new("nonexistent.toml"),
        |k| env_map.get(k).map(|v| (*v).to_string()),
        &ConfigOverrides::default(),
    )
    .unwrap();
    assert_eq!(resolved.embed.base_url, "http://md2rag-primary");
    assert_eq!(resolved.sink.qdrant.url, "http://qdrant-fallback:6333");
    assert_eq!(resolved.sink.qdrant.collection, "env_col");
    assert_eq!(resolved.sink.sqlite.path, "custom.db");

    // Fail-closed validation checks
    assert!(Config::from_toml_str("[embed]\nbatch_size = 0\n").is_err());
    assert!(Config::from_toml_str("[embed]\ntimeout_secs = 0\n").is_err());
    assert!(Config::from_toml_str("[embed]\ndimensions = 0\n").is_err());
    assert!(Config::from_toml_str("[sink.qdrant]\nbatch_size = 0\n").is_err());
    assert!(Config::from_toml_str("[sink.sqlite]\npath = \"   \"\n").is_err());
}

#[test]
fn cli_embed_with_cache_against_mock_server() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let server = rt.block_on(MockServer::start(|_, req| {
        let parsed: Value = serde_json::from_str(&req.body).unwrap();
        let inputs = parsed["input"].as_array().unwrap();
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .map(|(i, v)| {
                json!({
                    "index": i,
                    "embedding": deterministic_vec_for_text(v.as_str().unwrap(), 4),
                })
            })
            .collect();
        (200, json!({"data": data}).to_string())
    }));

    let dir = TempDir::new().unwrap();
    let chunks_path = dir.path().join("chunks.jsonl");
    let embedded_path = dir.path().join("embedded.jsonl");
    let updated_chunks_path = dir.path().join("chunks_v2.jsonl");
    let embedded_v2_path = dir.path().join("embedded_v2.jsonl");

    let c1 = sample_chunk("doc.md", "A", 0, "stable chunk", None);
    let c2 = sample_chunk("doc.md", "B", 0, "changing chunk v1", None);
    write_chunks(
        &[c1.clone(), c2],
        Some(&chunks_path),
        OutputFormat::Jsonl,
        false,
    )
    .unwrap();

    // First embed run
    md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "embed",
            chunks_path.to_str().unwrap(),
            "-o",
            embedded_path.to_str().unwrap(),
            "--base-url",
            &server.base_url,
            "--model",
            "cli-embed-model",
            "--batch-size",
            "8",
        ])
        .assert()
        .success()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("2 new, 0 cached"));

    // Second embed run with --cache where only c2 changed
    let c2_v2 = sample_chunk("doc.md", "B", 0, "changing chunk v2", None);
    write_chunks(
        &[c1.clone(), c2_v2.clone()],
        Some(&updated_chunks_path),
        OutputFormat::Jsonl,
        false,
    )
    .unwrap();

    md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "embed",
            updated_chunks_path.to_str().unwrap(),
            "-o",
            embedded_v2_path.to_str().unwrap(),
            "--cache",
            embedded_path.to_str().unwrap(),
            "--base-url",
            &server.base_url,
            "--model",
            "cli-embed-model",
        ])
        .assert()
        .success()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("1 new, 1 cached"));

    let out = read_embedded_chunks(Some(&embedded_v2_path)).unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].chunk.id, c1.id);
    assert_eq!(out[1].chunk.text, "changing chunk v2");

    let reqs = server.recorded();
    assert_eq!(reqs.len(), 2);
    let second_body: Value = serde_json::from_str(&reqs[1].body).unwrap();
    assert_eq!(second_body["input"], json!(["changing chunk v2"]));
}

#[test]
fn cli_upload_qdrant_and_sqlite() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let server = rt.block_on(MockServer::start(|_, req| {
        if req.method == "GET" {
            (404, json!({"error": "missing"}).to_string())
        } else {
            (200, json!({"status": "ok"}).to_string())
        }
    }));

    let dir = TempDir::new().unwrap();
    let embedded_path = dir.path().join("embedded.jsonl");
    let db_path = dir.path().join("local.db");

    let records = vec![
        EmbeddedChunk {
            chunk: sample_chunk("a.md", "H1", 0, "alpha text", None),
            embedding: vec![0.1, 0.2, 0.3],
            embedding_model: "m".to_string(),
            embedding_dim: 3,
        },
        EmbeddedChunk {
            chunk: sample_chunk("a.md", "H2", 0, "beta text", None),
            embedding: vec![0.4, 0.5, 0.6],
            embedding_model: "m".to_string(),
            embedding_dim: 3,
        },
    ];
    write_embedded_chunks(&records, Some(&embedded_path), OutputFormat::Jsonl, false).unwrap();

    // Upload to Qdrant with --json report
    let qdrant_out = md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "upload",
            embedded_path.to_str().unwrap(),
            "--to",
            "qdrant",
            "--url",
            &server.base_url,
            "--collection",
            "cli_col",
            "--distance",
            "cosine",
            "--json",
        ])
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let report: UploadReport = serde_json::from_slice(&qdrant_out).unwrap();
    assert_eq!(report.target, "qdrant");
    assert_eq!(report.uploaded_chunks, 2);
    assert!(report.collection_created);
    assert_eq!(server.recorded().len(), 3); // GET + PUT create + PUT points

    // Upload to SQLite
    md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "upload",
            embedded_path.to_str().unwrap(),
            "--to",
            "sqlite",
            "--sqlite-path",
            db_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("Uploaded 2 chunk(s) to sqlite"));

    let conn = rusqlite::Connection::open(&db_path).unwrap();
    let count: i64 = conn
        .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 2);
}

#[test]
fn cli_run_end_to_end_markdown_to_sqlite_and_jsonl() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let server = rt.block_on(MockServer::start(|_, req| {
        let parsed: Value = serde_json::from_str(&req.body).unwrap();
        let inputs = parsed["input"].as_array().unwrap();
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .map(|(i, v)| {
                json!({
                    "index": i,
                    "embedding": deterministic_vec_for_text(v.as_str().unwrap(), 6),
                })
            })
            .collect();
        (200, json!({"data": data}).to_string())
    }));

    let dir = TempDir::new().unwrap();
    let md_path = dir.path().join("guide.md");
    let db_path = dir.path().join("out/vectors.db");
    let jsonl_path = dir.path().join("out/embedded.jsonl");

    std::fs::write(
        &md_path,
        "---\ntitle: Pipeline Guide\n---\n# Intro\nWelcome to md2rag.\n\n## Usage\nRun the pipeline end-to-end.\n",
    )
    .unwrap();

    md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "run",
            "guide.md",
            "--base-url",
            &server.base_url,
            "--model",
            "e2e-model",
            "--to",
            "sqlite",
            "--sqlite-path",
            db_path.to_str().unwrap(),
            "-o",
            jsonl_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("Embedded 2 chunk(s)"))
        .stderr(predicate::str::contains("Uploaded 2 chunk(s) to sqlite"));

    let written = read_embedded_chunks(Some(&jsonl_path)).unwrap();
    assert_eq!(written.len(), 2);
    assert_eq!(written[0].embedding_dim, 6);
    assert_eq!(written[0].embedding_model, "e2e-model");

    let conn = rusqlite::Connection::open(&db_path).unwrap();
    for rec in &written {
        let blob: Vec<u8> = conn
            .query_row(
                "SELECT embedding FROM chunks WHERE id = ?1",
                [&rec.chunk.id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(decode_embedding_f32(&blob).unwrap(), rec.embedding);
    }
}

#[test]
fn cli_init_generates_valid_config_loadable_with_embed_and_sink() {
    let dir = TempDir::new().unwrap();
    let cfg_path = dir.path().join("md2rag.toml");

    md2rag_cmd()
        .current_dir(dir.path())
        .args(["init"])
        .assert()
        .success();

    let cfg = Config::load(Some(&cfg_path), &ConfigOverrides::default())
        .expect("md2rag init output must load cleanly via Config::load");
    assert_eq!(cfg.embed.base_url, "https://api.openai.com/v1");
    assert_eq!(cfg.embed.model, "text-embedding-3-small");
    assert_eq!(cfg.embed.api_key_env, "OPENAI_API_KEY");
    assert_eq!(cfg.sink.qdrant.url, "http://localhost:6333");
    assert_eq!(cfg.sink.qdrant.collection, "md2rag");
    assert_eq!(cfg.sink.sqlite.path, "md2rag.db");
}
