use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use md2rag::{
    content_hash, decode_embedding_f32, deterministic_chunk_id, encode_embedding_f32, Chunk,
    ChunkMetadata, Config, ConfigOverrides, EmbedConfig, EmbeddedChunk, EmbeddingClient,
    Md2RagError, QdrantConfig, QdrantSink, SqliteConfig, SqliteSink, VectorSink,
};
use rusqlite::Connection;
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[derive(Debug, Clone)]
struct RecordedRequest {
    method: String,
    path: String,
    body: String,
}

enum MockReply {
    Http { status: u16, body: String },
    DropConnection,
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
        F: Fn(usize, &RecordedRequest) -> MockReply + Send + Sync + 'static,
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
                        let reply = handler_inner(req_num, &req);
                        reqs_inner.lock().unwrap().push(req);
                        match reply {
                            MockReply::DropConnection => {
                                drop(stream);
                            }
                            MockReply::Http { status, body } => {
                                let reason = match status {
                                    200 => "OK",
                                    400 => "Bad Request",
                                    401 => "Unauthorized",
                                    403 => "Forbidden",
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
                        }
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

fn make_chunk(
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
            title: Some("Adversarial Doc".to_string()),
            headings,
            heading_path,
            page_number: Some((idx + 1) as u32),
            chunk_index: idx,
            chunk_count: 1,
            frontmatter: BTreeMap::new(),
        },
    }
}

fn make_embedded(chunk: Chunk, embedding: Vec<f32>, model: &str) -> EmbeddedChunk {
    let dim = embedding.len();
    EmbeddedChunk {
        chunk,
        embedding,
        embedding_model: model.to_string(),
        embedding_dim: dim,
    }
}

// ============================================================================
// 1. EmbeddingClient Adversarial Tests
// ============================================================================

#[tokio::test]
async fn embedding_client_non_retryable_400_401_403_fail_immediately_on_attempt_1() {
    for status in [400u16, 401, 403] {
        let server = MockServer::start(move |_seq, _req| MockReply::Http {
            status,
            body: format!(r#"{{"error": "http {status}"}}"#),
        })
        .await;

        let cfg = EmbedConfig {
            base_url: format!("{}/v1", server.base_url),
            model: "test-model".to_string(),
            max_retries: 3,
            timeout_secs: 5,
            ..EmbedConfig::default()
        };
        let client = EmbeddingClient::new(cfg, Some("secret".to_string()))
            .unwrap()
            .with_retry_base_delay(Duration::from_millis(5));
        let chunks = vec![make_chunk("doc.md", "H1", 0, "hello", None)];

        let err = client.embed_chunks(&chunks, &[]).await.unwrap_err();
        assert!(matches!(err, Md2RagError::Embedding(_)));
        assert!(err.to_string().contains(&status.to_string()));
        assert_eq!(
            server.recorded().len(),
            1,
            "HTTP {status} must fail immediately on attempt 1 with zero retries"
        );
    }
}

#[tokio::test]
async fn embedding_client_rejects_duplicate_and_out_of_range_indices_and_wrong_dimensions() {
    let chunks = vec![
        make_chunk("doc.md", "H1", 0, "first", None),
        make_chunk("doc.md", "H2", 1, "second", None),
    ];

    // 1. Duplicate response index [0, 0].
    let dup_server = MockServer::start(|_seq, _req| MockReply::Http {
        status: 200,
        body: json!({
            "data": [
                {"index": 0, "embedding": [0.1, 0.2]},
                {"index": 0, "embedding": [0.3, 0.4]}
            ]
        })
        .to_string(),
    })
    .await;
    let client_dup = EmbeddingClient::new(
        EmbedConfig {
            base_url: format!("{}/v1", dup_server.base_url),
            model: "m".to_string(),
            max_retries: 0,
            ..EmbedConfig::default()
        },
        None,
    )
    .unwrap();
    let err = client_dup.embed_chunks(&chunks, &[]).await.unwrap_err();
    assert!(matches!(err, Md2RagError::Embedding(_)));
    assert!(err.to_string().contains("invalid embedding item index"));

    // 2. Out-of-range response index [0, 2].
    let oor_server = MockServer::start(|_seq, _req| MockReply::Http {
        status: 200,
        body: json!({
            "data": [
                {"index": 0, "embedding": [0.1, 0.2]},
                {"index": 2, "embedding": [0.3, 0.4]}
            ]
        })
        .to_string(),
    })
    .await;
    let client_oor = EmbeddingClient::new(
        EmbedConfig {
            base_url: format!("{}/v1", oor_server.base_url),
            model: "m".to_string(),
            max_retries: 0,
            ..EmbedConfig::default()
        },
        None,
    )
    .unwrap();
    let err = client_oor.embed_chunks(&chunks, &[]).await.unwrap_err();
    assert!(matches!(err, Md2RagError::Embedding(_)));
    assert!(err.to_string().contains("invalid embedding item index"));

    // 3. Requested dimensions: Some(8), server returns 4-dim vectors.
    let dim_server = MockServer::start(|_seq, _req| MockReply::Http {
        status: 200,
        body: json!({
            "data": [
                {"index": 0, "embedding": [0.1, 0.2, 0.3, 0.4]},
                {"index": 1, "embedding": [0.5, 0.6, 0.7, 0.8]}
            ]
        })
        .to_string(),
    })
    .await;
    let client_dim = EmbeddingClient::new(
        EmbedConfig {
            base_url: format!("{}/v1", dim_server.base_url),
            model: "m".to_string(),
            dimensions: Some(8),
            max_retries: 0,
            ..EmbedConfig::default()
        },
        None,
    )
    .unwrap();
    let err = client_dim.embed_chunks(&chunks, &[]).await.unwrap_err();
    assert!(matches!(err, Md2RagError::Embedding(_)));
    assert!(err.to_string().contains("expected 8, got 4"));
}

#[tokio::test]
async fn embedding_client_ignores_corrupted_cache_entries_and_reembeds_cleanly() {
    let server = MockServer::start(|_seq, req| {
        let body: Value = serde_json::from_str(&req.body).unwrap();
        let inputs = body["input"].as_array().unwrap();
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .map(|(i, _)| json!({"index": i, "embedding": [1.0, 2.0, 3.0, 4.0]}))
            .collect();
        MockReply::Http {
            status: 200,
            body: json!({"data": data}).to_string(),
        }
    })
    .await;

    let c0 = make_chunk("doc.md", "H0", 0, "empty vec cache", None);
    let c1 = make_chunk("doc.md", "H1", 1, "wrong dim metadata cache", None);
    let c2 = make_chunk("doc.md", "H2", 2, "wrong model cache", None);
    let c3 = make_chunk("doc.md", "H3", 3, "nan float cache", None);
    let c4 = make_chunk("doc.md", "H4", 4, "valid cache hit", None);

    let cache = vec![
        // Empty vector
        EmbeddedChunk {
            chunk: c0.clone(),
            embedding: vec![],
            embedding_model: "m-target".to_string(),
            embedding_dim: 0,
        },
        // Mismatched embedding_dim field vs actual len
        EmbeddedChunk {
            chunk: c1.clone(),
            embedding: vec![0.1, 0.2, 0.3, 0.4],
            embedding_model: "m-target".to_string(),
            embedding_dim: 99,
        },
        // Different embedding_model
        EmbeddedChunk {
            chunk: c2.clone(),
            embedding: vec![0.1, 0.2, 0.3, 0.4],
            embedding_model: "old-model".to_string(),
            embedding_dim: 4,
        },
        // Non-finite NaN value
        EmbeddedChunk {
            chunk: c3.clone(),
            embedding: vec![0.1, f32::NAN, 0.3, 0.4],
            embedding_model: "m-target".to_string(),
            embedding_dim: 4,
        },
        // Valid cached entry
        EmbeddedChunk {
            chunk: c4.clone(),
            embedding: vec![9.0, 8.0, 7.0, 6.0],
            embedding_model: "m-target".to_string(),
            embedding_dim: 4,
        },
    ];

    let client = EmbeddingClient::new(
        EmbedConfig {
            base_url: format!("{}/v1", server.base_url),
            model: "m-target".to_string(),
            dimensions: Some(4),
            ..EmbedConfig::default()
        },
        None,
    )
    .unwrap();

    let (results, report) = client
        .embed_chunks(&[c0, c1, c2, c3, c4], &cache)
        .await
        .unwrap();

    assert_eq!(report.total_chunks, 5);
    assert_eq!(report.cached_chunks, 1);
    assert_eq!(report.embedded_chunks, 4);
    assert_eq!(report.embedding_dim, 4);
    assert_eq!(server.recorded().len(), 1);
    // Valid cached entry kept its cached vector; corrupted 4 were re-embedded.
    assert_eq!(results[4].embedding, vec![9.0, 8.0, 7.0, 6.0]);
    for item in &results[..4] {
        assert_eq!(item.embedding, vec![1.0, 2.0, 3.0, 4.0]);
    }
}

#[tokio::test]
async fn embedding_client_empty_slice_sends_zero_requests_and_transport_or_json_errors_fail_closed()
{
    // 1. Empty slice sends 0 requests.
    let idle_server = MockServer::start(|_seq, _req| MockReply::Http {
        status: 500,
        body: "should never be called".to_string(),
    })
    .await;
    let client_idle = EmbeddingClient::new(
        EmbedConfig {
            base_url: format!("{}/v1", idle_server.base_url),
            model: "m".to_string(),
            ..EmbedConfig::default()
        },
        None,
    )
    .unwrap();
    let (out, report) = client_idle.embed_chunks(&[], &[]).await.unwrap();
    assert!(out.is_empty());
    assert_eq!(report.total_chunks, 0);
    assert_eq!(report.embedded_chunks, 0);
    assert_eq!(report.embedding_dim, 0);
    assert_eq!(idle_server.recorded().len(), 0);

    let chunks = vec![make_chunk("doc.md", "H1", 0, "hello", None)];

    // 2. Premature connection close fails closed cleanly.
    let drop_server = MockServer::start(|_seq, _req| MockReply::DropConnection).await;
    let client_drop = EmbeddingClient::new(
        EmbedConfig {
            base_url: format!("{}/v1", drop_server.base_url),
            model: "m".to_string(),
            max_retries: 0,
            timeout_secs: 5,
            ..EmbedConfig::default()
        },
        None,
    )
    .unwrap();
    let err_drop = client_drop.embed_chunks(&chunks, &[]).await.unwrap_err();
    assert!(matches!(err_drop, Md2RagError::Embedding(_)));

    // 3. Invalid JSON body fails closed cleanly.
    let bad_json_server = MockServer::start(|_seq, _req| MockReply::Http {
        status: 200,
        body: "{not valid json".to_string(),
    })
    .await;
    let client_bad_json = EmbeddingClient::new(
        EmbedConfig {
            base_url: format!("{}/v1", bad_json_server.base_url),
            model: "m".to_string(),
            max_retries: 0,
            timeout_secs: 5,
            ..EmbedConfig::default()
        },
        None,
    )
    .unwrap();
    let err_json = client_bad_json
        .embed_chunks(&chunks, &[])
        .await
        .unwrap_err();
    assert!(matches!(err_json, Md2RagError::Embedding(_)));
    assert!(err_json.to_string().contains("failed to parse"));
}

// ============================================================================
// 2. QdrantSink Adversarial Tests
// ============================================================================

#[tokio::test]
async fn qdrant_collection_creation_failure_sends_zero_points_requests() {
    for fail_status in [403u16, 500] {
        let server = MockServer::start(move |_seq, req| {
            if req.method == "GET" && req.path == "/collections/docs" {
                MockReply::Http {
                    status: 404,
                    body: r#"{"status":"error"}"#.to_string(),
                }
            } else if req.method == "PUT" && req.path.starts_with("/collections/docs?") {
                MockReply::Http {
                    status: fail_status,
                    body: format!(r#"{{"error":"denied {fail_status}"}}"#),
                }
            } else {
                MockReply::Http {
                    status: 200,
                    body: r#"{"status":"ok"}"#.to_string(),
                }
            }
        })
        .await;

        let sink = QdrantSink::new(
            QdrantConfig {
                url: server.base_url.clone(),
                collection: "docs".to_string(),
                create_collection: true,
                ..QdrantConfig::default()
            },
            None,
            false,
        )
        .unwrap();

        let rec = make_embedded(
            make_chunk("a.md", "H1", 0, "hello", None),
            vec![0.1, 0.2],
            "m",
        );
        let err = sink.upsert(&[rec]).await.unwrap_err();
        assert!(matches!(err, Md2RagError::Sink(_)));
        assert!(err.to_string().contains(&fail_status.to_string()));

        let reqs = server.recorded();
        assert!(
            !reqs.iter().any(|r| r.path.contains("/points")),
            "must send ZERO /points requests when collection creation fails"
        );
    }
}

#[tokio::test]
async fn qdrant_partial_batch_failure_create_false_and_trailing_slashes() {
    // 1. Partial batch failure (batch 1 succeeds 200, batch 2 returns 500).
    let partial_server = MockServer::start(|seq, _req| {
        if seq == 0 {
            MockReply::Http {
                status: 200,
                body: r#"{"status":"ok"}"#.to_string(),
            }
        } else {
            MockReply::Http {
                status: 500,
                body: r#"{"error":"boom on batch 2"}"#.to_string(),
            }
        }
    })
    .await;

    let sink_partial = QdrantSink::new(
        QdrantConfig {
            url: format!("{}///", partial_server.base_url),
            collection: "my_col".to_string(),
            create_collection: false,
            batch_size: 1,
            ..QdrantConfig::default()
        },
        None,
        false,
    )
    .unwrap();

    let records = vec![
        make_embedded(
            make_chunk("a.md", "H1", 0, "one", None),
            vec![0.1, 0.2],
            "m",
        ),
        make_embedded(
            make_chunk("a.md", "H2", 1, "two", None),
            vec![0.3, 0.4],
            "m",
        ),
    ];
    let err = sink_partial.upsert(&records).await.unwrap_err();
    assert!(matches!(err, Md2RagError::Sink(_)));
    assert!(err.to_string().contains("500"));

    let reqs = partial_server.recorded();
    assert_eq!(reqs.len(), 2);
    // create_collection = false -> ZERO GET/PUT /collections/my_col requests, only /points?wait=true,
    // and trailing slashes normalized cleanly (no double slashes).
    for r in &reqs {
        assert_eq!(r.method, "PUT");
        assert_eq!(r.path, "/collections/my_col/points?wait=true");
        assert!(!r.path.contains("//"));
    }
}

#[tokio::test]
async fn qdrant_invalid_records_fail_closed_before_any_network_request() {
    let server = MockServer::start(|_seq, _req| MockReply::Http {
        status: 200,
        body: r#"{"status":"ok"}"#.to_string(),
    })
    .await;

    let sink = QdrantSink::new(
        QdrantConfig {
            url: server.base_url.clone(),
            collection: "docs".to_string(),
            ..QdrantConfig::default()
        },
        None,
        false,
    )
    .unwrap();

    // NaN float
    let bad_nan = make_embedded(
        make_chunk("a.md", "H1", 0, "hello", None),
        vec![0.1, f32::NAN],
        "m",
    );
    assert!(matches!(
        sink.upsert(&[bad_nan]).await.unwrap_err(),
        Md2RagError::Sink(_)
    ));

    // Blank id
    let mut blank_chunk = make_chunk("a.md", "H1", 0, "hello", None);
    blank_chunk.id = "   ".to_string();
    let bad_id = make_embedded(blank_chunk, vec![0.1, 0.2], "m");
    assert!(matches!(
        sink.upsert(&[bad_id]).await.unwrap_err(),
        Md2RagError::Sink(_)
    ));

    // embedding_dim != embedding.len()
    let mut bad_dim = make_embedded(
        make_chunk("a.md", "H1", 0, "hello", None),
        vec![0.1, 0.2],
        "m",
    );
    bad_dim.embedding_dim = 5;
    assert!(matches!(
        sink.upsert(&[bad_dim]).await.unwrap_err(),
        Md2RagError::Sink(_)
    ));

    assert_eq!(
        server.recorded().len(),
        0,
        "invalid records must fail closed BEFORE any network request"
    );
}

// ============================================================================
// 3. SqliteSink Adversarial Tests
// ============================================================================

#[tokio::test]
async fn sqlite_sink_sql_injection_utf8_original_text_toggle_and_atomicity() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("adversarial.db");
    let db_str = db_path.to_string_lossy().into_owned();

    let mut tricky_chunk = make_chunk(
        "kitap/Iğdır's \"Book\"; DROP TABLE chunks; --.md",
        "Bölüm 1: '; DROP TABLE chunks; -- 😀",
        0,
        "Normalized: '; DROP TABLE chunks; -- İğdır Şehir Çağı 😀 \"quoted\"",
        Some("Original: **'; DROP TABLE chunks; --** İğdır Şehir Çağı 😀"),
    );
    tricky_chunk
        .metadata
        .frontmatter
        .insert("sql".to_string(), json!("'); DELETE FROM chunks; --"));

    let rec = make_embedded(tricky_chunk, vec![-1.5, 0.0, 0.25, 3.75], "embed-v1");

    // 1. Upsert with use_original_text = false.
    let sink_norm = SqliteSink::new(
        SqliteConfig {
            path: db_str.clone(),
        },
        false,
    )
    .unwrap();
    let report1 = sink_norm.upsert(std::slice::from_ref(&rec)).await.unwrap();
    assert!(report1.collection_created);
    assert_eq!(report1.uploaded_chunks, 1);

    {
        let conn = Connection::open(&db_path).unwrap();
        let (text, original_text, source, meta_json, blob): (
            String,
            Option<String>,
            String,
            String,
            Vec<u8>,
        ) = conn
            .query_row(
                "SELECT text, original_text, source, metadata_json, embedding FROM chunks WHERE id = ?1",
                [&rec.chunk.id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)),
            )
            .unwrap();
        assert_eq!(text, rec.chunk.text);
        assert_eq!(original_text, rec.chunk.original_text);
        assert_eq!(source, rec.chunk.metadata.source);
        let parsed_meta: ChunkMetadata = serde_json::from_str(&meta_json).unwrap();
        assert_eq!(parsed_meta, rec.chunk.metadata);
        assert_eq!(decode_embedding_f32(&blob).unwrap(), rec.embedding);
    }

    // 2. Upsert same record with use_original_text = true updates `text` while preserving `original_text`.
    let sink_orig = SqliteSink::new(
        SqliteConfig {
            path: db_str.clone(),
        },
        true,
    )
    .unwrap();
    let report2 = sink_orig.upsert(std::slice::from_ref(&rec)).await.unwrap();
    assert!(!report2.collection_created);
    assert_eq!(report2.uploaded_chunks, 1);

    {
        let conn = Connection::open(&db_path).unwrap();
        let (text, original_text): (String, Option<String>) = conn
            .query_row(
                "SELECT text, original_text FROM chunks WHERE id = ?1",
                [&rec.chunk.id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(text, rec.chunk.original_text.as_deref().unwrap());
        assert_eq!(original_text, rec.chunk.original_text);
    }

    // 3. Invalid batch (1 valid new record + 1 invalid record) fails closed without writing partial rows.
    let valid_new = make_embedded(
        make_chunk("new.md", "New", 0, "should not be inserted", None),
        vec![0.1, 0.2, 0.3, 0.4],
        "embed-v1",
    );
    let invalid_nan = make_embedded(
        make_chunk("bad.md", "Bad", 1, "bad vector", None),
        vec![0.1, f32::INFINITY, 0.3, 0.4],
        "embed-v1",
    );
    let err = sink_norm
        .upsert(&[valid_new, invalid_nan])
        .await
        .unwrap_err();
    assert!(matches!(err, Md2RagError::Sink(_)));

    {
        let conn = Connection::open(&db_path).unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))
            .unwrap();
        assert_eq!(
            count, 1,
            "failed batch must not insert partial rows into SQLite"
        );
    }
}

#[test]
fn sqlite_decode_embedding_f32_rejects_bad_lengths_and_roundtrips_vectors() {
    for bad_len in [1usize, 2, 3, 5, 7] {
        let bytes = vec![0u8; bad_len];
        let err = decode_embedding_f32(&bytes).unwrap_err();
        assert!(matches!(err, Md2RagError::Sink(_)));
    }

    assert_eq!(decode_embedding_f32(&[]).unwrap(), Vec::<f32>::new());

    let vec_in = vec![0.0f32, -0.0, 1.0, -42.5, f32::MIN_POSITIVE, 1e20, -1e-20];
    let encoded = encode_embedding_f32(&vec_in);
    let decoded = decode_embedding_f32(&encoded).unwrap();
    assert_eq!(decoded.len(), vec_in.len());
    for (a, b) in vec_in.iter().zip(&decoded) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

// ============================================================================
// 4. Config Fail-Closed Matrix (Env Vars, Unknown TOML Fields, Validation)
// ============================================================================

#[test]
fn config_env_vars_fail_closed_without_process_env_mutation() {
    let bad_env_cases: [(&str, &str); 12] = [
        ("MD2RAG_DEPTH", "abc"),
        ("MD2RAG_DEPTH", "9"),
        ("MD2RAG_DEPTH", "0"),
        ("MD2RAG_HTML", "bogus"),
        ("MD2RAG_EMBED_BATCH_SIZE", "0"),
        ("MD2RAG_SIZE_UNIT", "invalid"),
        ("MD2RAG_TOKENIZER", "gpt2"),
        ("MD2RAG_NORMALIZE", "maybe"),
        ("MD2RAG_LOCALE", "fr"),
        ("MD2RAG_FORMAT", "xml"),
        ("MD2RAG_SINK_TARGET", "pinecone"),
        ("MD2RAG_QDRANT_DISTANCE", "hamming"),
    ];

    let nonexistent_default = Path::new("/nonexistent_md2rag_test_config.toml");

    for &(key, val) in &bad_env_cases {
        let mut map = HashMap::new();
        map.insert(key, val);
        let res = Config::load_with_env(
            None,
            nonexistent_default,
            |k| map.get(k).map(|s| (*s).to_string()),
            &ConfigOverrides::default(),
        );
        let err = res.unwrap_err();
        assert!(
            matches!(err, Md2RagError::Config(_) | Md2RagError::Validation(_)),
            "expected Config/Validation error for {key}={val}, got: {err:?}"
        );
    }
}

#[test]
fn config_unknown_toml_fields_at_every_nesting_level_fail_closed() {
    let toml_cases = [
        ("root", "bogus_root = 1\n"),
        ("[chunk]", "[chunk]\nbogus_chunk = 1\n"),
        ("[metadata]", "[metadata]\nbogus_meta = true\n"),
        ("[transform]", "[transform]\nbogus_transform = \"x\"\n"),
        (
            "[transform.normalize]",
            "[transform.normalize]\nbogus_norm = true\n",
        ),
        ("[output]", "[output]\nbogus_out = 1\n"),
        ("[embed]", "[embed]\nbogus_embed = 1\n"),
        ("[sink]", "[sink]\nbogus_sink = 1\n"),
        ("[sink.qdrant]", "[sink.qdrant]\nbogus_qdrant = 1\n"),
        ("[sink.qdrant.hnsw]", "[sink.qdrant.hnsw]\nbogus_hnsw = 1\n"),
        ("[sink.sqlite]", "[sink.sqlite]\nbogus_sqlite = 1\n"),
    ];

    for (section, toml_str) in toml_cases {
        let err = Config::from_toml_str(toml_str).unwrap_err();
        assert!(
            matches!(err, Md2RagError::Config(_)),
            "unknown field in {section} should fail closed with Config error, got: {err:?}"
        );
        assert!(
            err.to_string().contains("unknown field"),
            "error for {section} should mention unknown field: {err}"
        );
    }
}

#[test]
fn config_validation_invariants_fail_closed() {
    let invalid_tomls = [
        // context_template missing {text}
        r#"[transform]
context_template = "{title} | {heading_path}"
"#,
        // blank context_template
        r#"[transform]
context_template = "   "
"#,
        // overlap == max_size
        r#"[chunk]
max_size = 64
overlap = 64
"#,
        // overlap > max_size
        r#"[chunk]
max_size = 64
overlap = 100
"#,
        // overlap > 0 with max_size omitted (None)
        r#"[chunk]
overlap = 10
"#,
        // max_size = 0
        r#"[chunk]
max_size = 0
"#,
    ];

    for toml_str in invalid_tomls {
        let err = Config::from_toml_str(toml_str).unwrap_err();
        assert!(
            matches!(err, Md2RagError::Validation(_)),
            "expected Validation error for:\n{toml_str}\ngot: {err:?}"
        );
    }
}
