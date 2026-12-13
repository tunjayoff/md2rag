use assert_cmd::Command;
use md2rag::{Chunk, InspectReport};
use predicates::prelude::*;
use tempfile::TempDir;

fn md2rag_cmd() -> Command {
    Command::cargo_bin("md2rag").expect("binary md2rag should build")
}

#[test]
fn cli_init_creates_config_and_refuses_overwrite_without_force() {
    let dir = TempDir::new().unwrap();
    let cfg_path = dir.path().join("md2rag.toml");

    // First init succeeds
    md2rag_cmd()
        .current_dir(dir.path())
        .args(["init"])
        .assert()
        .success()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("Initialized configuration"));

    assert!(cfg_path.exists());
    let contents = std::fs::read_to_string(&cfg_path).unwrap();
    md2rag::Config::from_toml_str(&contents).expect("generated config must be valid");

    // Second init without --force fails closed
    md2rag_cmd()
        .current_dir(dir.path())
        .args(["init"])
        .assert()
        .failure()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("already exists"));

    // With --force succeeds
    md2rag_cmd()
        .current_dir(dir.path())
        .args(["init", "--force"])
        .assert()
        .success();
}

#[test]
fn cli_inspect_table_and_json() {
    let dir = TempDir::new().unwrap();
    let doc = dir.path().join("guide.md");
    std::fs::write(
        &doc,
        "---\ntitle: CLI Guide\n---\n<!-- page: 1 -->\n# Intro\nHello world.\n## Details\nMore text.\n",
    )
    .unwrap();

    // Human table output
    md2rag_cmd()
        .current_dir(dir.path())
        .args(["inspect", "guide.md"])
        .assert()
        .success()
        .stdout(predicate::str::contains("guide.md"))
        .stdout(predicate::str::contains("Total: 1 file(s), 2 chunk(s)"));

    // Machine-readable JSON output
    let output = md2rag_cmd()
        .current_dir(dir.path())
        .args(["inspect", "guide.md", "--json"])
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let report: InspectReport = serde_json::from_slice(&output).expect("valid inspect JSON");
    assert_eq!(report.total_files, 1);
    assert_eq!(report.total_chunks, 2);
    assert_eq!(report.files[0].title.as_deref(), Some("CLI Guide"));
    assert_eq!(report.files[0].page_markers, 1);
    assert!(report.files[0].has_frontmatter);
}

#[test]
fn cli_chunk_single_file_jsonl_and_pretty_json() {
    let dir = TempDir::new().unwrap();
    let doc = dir.path().join("doc.md");
    std::fs::write(
        &doc,
        "# Chapter One\nSee [Reference](https://example.com).\n\n## Section A\nBody A.\n",
    )
    .unwrap();

    // Default JSONL to stdout
    let jsonl_out = md2rag_cmd()
        .current_dir(dir.path())
        .args(["chunk", "doc.md", "--rename-headers"])
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let jsonl_str = String::from_utf8(jsonl_out).unwrap();
    let lines: Vec<&str> = jsonl_str.lines().collect();
    assert_eq!(lines.len(), 2);
    let first: Chunk = serde_json::from_str(lines[0]).unwrap();
    let second: Chunk = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(
        first.metadata.headings.get("chapter").map(String::as_str),
        Some("Chapter One")
    );
    assert_eq!(
        second.metadata.headings.get("section").map(String::as_str),
        Some("Section A")
    );
    assert!(!first.text.contains("https://example.com")); // default links=flatten

    // Pretty JSON to file
    let out_file = dir.path().join("out/chunks.json");
    md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "chunk",
            "doc.md",
            "--format",
            "json",
            "--pretty",
            "--no-keep-original",
            "-o",
            out_file.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicate::str::is_empty());

    let raw_json = std::fs::read_to_string(&out_file).unwrap();
    assert!(raw_json.contains('\n'));
    assert!(!raw_json.contains("original_text"));
    let parsed: Vec<Chunk> = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(parsed.len(), 2);
}

#[test]
fn cli_chunk_directory_and_stdin_pipe() {
    let dir = TempDir::new().unwrap();
    std::fs::create_dir_all(dir.path().join("docs")).unwrap();
    std::fs::write(dir.path().join("docs/01.md"), "# One\nFirst file.\n").unwrap();
    std::fs::write(dir.path().join("docs/02.md"), "# Two\nSecond file.\n").unwrap();

    let dir_out = md2rag_cmd()
        .current_dir(dir.path())
        .args(["chunk", "docs", "--format", "json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let dir_chunks: Vec<Chunk> = serde_json::from_slice(&dir_out).unwrap();
    assert_eq!(dir_chunks.len(), 2);
    assert_eq!(dir_chunks[0].metadata.source, "docs/01.md");
    assert_eq!(dir_chunks[1].metadata.source, "docs/02.md");

    // Stdin -> stdout pipe with Turkish normalization & context template
    let stdin_out = md2rag_cmd()
        .current_dir(dir.path())
        .args([
            "chunk",
            "-",
            "--title",
            "Notlar",
            "--normalize",
            "--locale",
            "tr",
            "--strip-accents",
            "--context-template",
            "{title} | {heading_path}: {text}",
            "--format",
            "json",
        ])
        .write_stdin("# İstanbul\nÂlem ve IĞDIR.\n")
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let stdin_chunks: Vec<Chunk> = serde_json::from_slice(&stdin_out).unwrap();
    assert_eq!(stdin_chunks.len(), 1);
    assert_eq!(stdin_chunks[0].metadata.source, "<stdin>");
    assert_eq!(
        stdin_chunks[0].text,
        "Notlar | İstanbul: istanbul\nalem ve ığdır."
    );
}

#[test]
fn cli_config_precedence_and_fail_closed_errors() {
    let dir = TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("sample.md"),
        "# H1\nBody 1.\n## H2\nBody 2.\n### H3\nBody 3.\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("md2rag.toml"), "[chunk]\ndepth = 1\n").unwrap();

    // Auto-loaded md2rag.toml uses depth = 1 -> 1 chunk
    let out_toml = md2rag_cmd()
        .current_dir(dir.path())
        .args(["chunk", "sample.md", "--format", "json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let chunks_toml: Vec<Chunk> = serde_json::from_slice(&out_toml).unwrap();
    assert_eq!(chunks_toml.len(), 1);

    // Env var overrides md2rag.toml (depth = 2 -> 2 chunks)
    let out_env = md2rag_cmd()
        .current_dir(dir.path())
        .env("MD2RAG_DEPTH", "2")
        .args(["chunk", "sample.md", "--format", "json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let chunks_env: Vec<Chunk> = serde_json::from_slice(&out_env).unwrap();
    assert_eq!(chunks_env.len(), 2);

    // CLI flag overrides both env and md2rag.toml (depth = 3 -> 3 chunks)
    let out_cli = md2rag_cmd()
        .current_dir(dir.path())
        .env("MD2RAG_DEPTH", "2")
        .args(["chunk", "sample.md", "--depth", "3", "--format", "json"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let chunks_cli: Vec<Chunk> = serde_json::from_slice(&out_cli).unwrap();
    assert_eq!(chunks_cli.len(), 3);

    // Fail-closed error cases: stdout must remain empty, stderr explains error.
    md2rag_cmd()
        .current_dir(dir.path())
        .args(["chunk", "does_not_exist.md"])
        .assert()
        .failure()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("input not found"));

    md2rag_cmd()
        .current_dir(dir.path())
        .args(["chunk", "sample.md", "--depth", "0"])
        .assert()
        .failure()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("validation error"));

    md2rag_cmd()
        .current_dir(dir.path())
        .args(["chunk", "sample.md", "--max-size", "50", "--overlap", "50"])
        .assert()
        .failure()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("overlap"));

    // Invalid UTF-8 file fails closed
    let bad_utf8 = dir.path().join("bad.md");
    std::fs::write(&bad_utf8, [0xff, 0xfe, 0xfd]).unwrap();
    md2rag_cmd()
        .current_dir(dir.path())
        .args(["chunk", "bad.md"])
        .assert()
        .failure()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("invalid UTF-8"));

    // Malformed auto-discovered md2rag.toml fails closed
    let bad_toml_dir = TempDir::new().unwrap();
    std::fs::write(
        bad_toml_dir.path().join("md2rag.toml"),
        "[chunk\ndepth = 2\n",
    )
    .unwrap();
    std::fs::write(bad_toml_dir.path().join("a.md"), "# A\nBody.\n").unwrap();
    md2rag_cmd()
        .current_dir(bad_toml_dir.path())
        .args(["chunk", "a.md"])
        .assert()
        .failure()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("configuration error"));
}

#[test]
fn cli_chunk_glob_pattern_and_unmatched_glob_error() {
    let dir = TempDir::new().unwrap();
    std::fs::create_dir_all(dir.path().join("notes/sub")).unwrap();
    std::fs::write(dir.path().join("notes/a.md"), "# A\nAlpha.\n").unwrap();
    std::fs::write(dir.path().join("notes/sub/b.md"), "# B\nBeta.\n").unwrap();
    std::fs::write(dir.path().join("notes/ignore.txt"), "plain").unwrap();

    let out = md2rag_cmd()
        .current_dir(dir.path())
        .args(["chunk", "notes/**/*.md", "--format", "json"])
        .assert()
        .success()
        .stderr(predicate::str::is_empty())
        .get_output()
        .stdout
        .clone();

    let chunks: Vec<Chunk> = serde_json::from_slice(&out).unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].metadata.source, "notes/a.md");
    assert_eq!(chunks[1].metadata.source, "notes/sub/b.md");

    // Unmatched glob fails closed
    md2rag_cmd()
        .current_dir(dir.path())
        .args(["chunk", "notes/**/*.rst"])
        .assert()
        .failure()
        .stdout(predicate::str::is_empty())
        .stderr(predicate::str::contains("input not found"));
}
