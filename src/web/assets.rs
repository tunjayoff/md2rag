use serde::Serialize;

use crate::config::Locale;

/// Embedded HTML document for the local web workbench.
pub const INDEX_HTML: &str = include_str!("../../web/index.html");

/// Embedded Hallmark Cobalt stylesheet for the local web workbench.
pub const STYLES_CSS: &str = include_str!("../../web/styles.css");

/// Embedded vanilla JavaScript client for the local web workbench.
pub const APP_JS: &str = include_str!("../../web/app.js");

/// A curated built-in Markdown sample exposed by `/api/defaults`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SampleDoc {
    pub id: &'static str,
    pub label: &'static str,
    pub filename: &'static str,
    pub description: &'static str,
    pub markdown: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub toc_json: Option<&'static str>,
    pub default_locale: Locale,
}

const TECHNICAL_GUIDE_MD: &str = r#"---
title: Write-Ahead Log Storage Engine
author: Mert Kaya
component: wal-storage
revision: "2.4"
---

# Write-Ahead Log Architecture

A write-ahead log (WAL) guarantees crash durability by appending every state mutation to a sequential log segment before acknowledging the write to the caller. Readers consult the in-memory memtable first and fall back to immutable sorted table files on disk.

See the [Recovery Protocol](https://docs.internal.dev/storage/recovery) and the [Checksum Specification](https://docs.internal.dev/storage/crc32c) for wire-level guarantees.

![Segment layout diagram](https://docs.internal.dev/assets/wal-segments.svg)

## Segment Layout and Framing

Each WAL segment is capped at 64 MiB and divided into fixed 32 KiB blocks. Records never split across segment boundaries without an explicit continuation trailer.

```rust
// Append a framed record and verify CRC32C before flush.
#[repr(C)]
pub struct RecordHeader {
    pub crc32c: u32,
    pub payload_len: u32,
    pub kind: u8,
}

pub fn append_frame(buf: &mut Vec<u8>, payload: &[u8]) {
    // # Note: hash comments inside code blocks must not split sections.
    let checksum = crc32c_compute(payload);
    buf.extend_from_slice(&checksum.to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    buf.push(1);
    buf.extend_from_slice(payload);
}
```

### Operational Parameters

| Parameter | Default | Upper Bound | Notes |
| --- | --- | --- | --- |
| `segment_bytes` | 64 MiB | 512 MiB | Rotated atomically on size threshold |
| `sync_mode` | `fdatasync` | `fsync` | Group-commit window of 2 ms |
| `checksum` | `CRC32C` | `BLAKE3` | Verified on every replay frame |
| `compression` | `lz4` | `zstd` | Applied only to payloads over 4 KiB |

## Crash Recovery Replay

During startup, the engine scans the active directory in ascending segment order, validates every frame checksum, and stops cleanly at the first truncated tail record.

```bash
# Inspect and verify segments before bringing the node online
walctl verify --dir /var/lib/engine/wal --strict
# Compact sealed segments older than the latest checkpoint
walctl compact --dir /var/lib/engine/wal --retain-checkpoints 2
```

Once replay completes, the recovered sequence number advances past the last valid frame so subsequent writes remain strictly monotonic.
"#;

const TURKISH_BOOK_MD: &str = r#"# I. İMAN ESASLARI

İslâm düşüncesinde iman, kalp ile tasdik ve dil ile ikrar temeline dayanır. İnsanın varlık gayesini kavraması, sorumluluk bilinciyle hareket etmesi ve sağlam bir değerler sistemine bağlanması bu esasların doğru anlaşılmasıyla mümkün olur.

## a) Tanımı ve Hükmü

İman sözlükte güvenmek, doğrulamak ve içtenlikle benimsemek anlamına gelir. Terim olarak ise vahiy yoluyla bildirilen temel hakikatleri tereddütsüz kabul etmeyi ifade eder. Kelâm ve fıkıh kaynaklarında imanın geçerliliği için tasdikin özgür iradeye dayanması şart koşulur.

## b) Kur'ân-ı Kerîm ve İslâm Kaynakları

Kur'ân-ı Kerîm ayetlerinde iman, sadece zihinsel bir onay değil aynı zamanda salih amelle desteklenen canlı bir bilinç hâli olarak ele alınır. İslâm literatüründe bu bütünlük, itikadî ilkelerin günlük hayata yansıması bakımından temel ölçüt sayılır.

### 1. İman ve Salih Amel Bütünlüğü

Ayetlerde iman edenlerin salih amellerle birlikte anılması, inancın ahlakî davranışa dönüşmesi gerektiğini gösterir. İtikat ile amel arasındaki bu bağ, Müslümanın hem bireysel tutarlılığını hem de toplumsal sorumluluğunu pekiştirir.

# II. İBADETLER

İbadet, kulun yaratıcıya karşı saygı, şükür ve bağlılığını belirlenmiş usuller çerçevesinde yerine getirmesidir. İslâm hukukunda ibadetler hem bireysel disiplini hem de toplumsal dayanışmayı güçlendiren düzenli uygulamalardır.

## a) Tanımı ve Hükmü

İbadet sözlükte boyun eğmek, itaat etmek ve kulluk göstermek demektir. Fıkıh ilminde mükellefin rıza gözeterek yerine getirdiği namaz, oruç, zekât ve hac gibi belirli fiilleri kapsar. Bu fiillerin sahih sayılması için niyet ve belirlenen şartlara riayet esastır.

## b) Namazın Şartları ve İbadet Bilinci

Namaz, belirli rükünler ve şartlar çerçevesinde eda edilen temel bir kulluk görevidir. Düzenli eda edilen ibadetler, zaman yönetimini ve içsel dinginliği doğrudan destekler.

### 1. Dışındaki Şartlar (Hazırlık)

Namaza başlamadan önce yerine getirilmesi gereken hazırlık şartları hadesten taharet, necasetten taharet, setr-i avret, istikbal-i kıble, vakit ve niyet olarak altı başlıkta toplanır. Bu şartların tamamı namazın sıhhati için gereklidir.

#### Hadesten Taharet

Hadesten taharet, abdestsizlik veya gusül gerektiren hükmî kirlilik hâlinden su ile yahut su bulunmadığında teyemmüm ile arınmayı ifade eder. Bu hazırlık, ibadete bilinçli ve düzenli bir geçiş sağlar.

#### Necasetten Taharet

<!-- page: 12 -->

Necasetten taharet, namaz kılacak kimsenin bedeninde, elbisesinde ve namaz kılacağı yerde dinen temiz sayılmayan maddelerin giderilmesidir. Maddi temizlik, ibadet mekânına ve vakte duyulan özenin somut göstergesidir.
"#;

const TURKISH_BOOK_TOC_JSON: &str = r#"[
  { "title": "I. İMAN ESASLARI", "page": 3 },
  { "title": "a) Tanımı ve Hükmü", "page": 4 },
  { "title": "b) Kur'ân-ı Kerîm ve İslâm Kaynakları", "page": 5 },
  { "title": "1. İman ve Salih Amel Bütünlüğü", "page": 6 },
  { "title": "II. İBADETLER", "page": 7 },
  { "title": "a) Tanımı ve Hükmü", "page": 8 },
  { "title": "b) Namazın Şartları ve İbadet Bilinci", "page": 9 },
  { "title": "1. Dışındaki Şartlar (Hazırlık)", "page": 10 },
  { "title": "Hadesten Taharet", "page": 11 },
  { "title": "Necasetten Taharet", "page": 12 }
]"#;

const DIRTY_WEB_README_MD: &str = r#"<div align="center">
  <h1>Kestrel Queue</h1>
  <p>Deterministic background job runner for Rust &amp; Go services.</p>
</div>

<style>
  .badge-strip { display: flex; gap: 6px; margin-bottom: 12px; }
</style>

<script>
  window.__telemetry = { page: "readme", sampling: 0.25 };
</script>

# Kestrel Queue Overview

[![Build Status](https://img.shields.io/badge/build-passing-2563eb.svg)](https://ci.kestrel.dev/runs/latest) [![Crate Version](https://img.shields.io/badge/crates.io-v1.8.2-0f172a.svg)](https://crates.io/crates/kestrel-queue)

Kestrel Queue dispatches retries, dead-letter queues, and rate-limited webhooks across worker pools.<br>Read the [Architecture Guide][arch-guide] or inspect the [Wire Schema][wire-schema] for payload envelopes &lt;v2&gt;.

> ## Note on Backpressure
>
> Headings nested inside blockquotes are callouts, not top-level section splits. Workers pause polling automatically when in-flight memory exceeds `max_queue_bytes`.

## Queue Guarantees &amp; Delivery Semantics

Every job envelope carries an idempotency key and visibility timeout.<span class="tag">at-least-once</span> Consumers acknowledge completion via the [Worker API][worker-api] before the lease expires, otherwise the broker requeues the message with exponential jitter.

<details>
  <summary>Legacy v1 migration flags</summary>
  <p>Pass <code>--compat-envelope=v1</code> during rolling upgrades so older consumers can drain in-flight batches.</p>
</details>

[arch-guide]: https://docs.kestrel.dev/architecture
[wire-schema]: https://docs.kestrel.dev/wire-schema
[worker-api]: https://docs.kestrel.dev/worker-api
"#;

/// Returns the curated built-in sample documents for the workbench.
pub fn builtin_samples() -> Vec<SampleDoc> {
    vec![
        SampleDoc {
            id: "technical_guide",
            label: "Technical Guide",
            filename: "technical_guide.md",
            description: "Systems engineering doc with YAML frontmatter, fenced code, GFM table, and links.",
            markdown: TECHNICAL_GUIDE_MD,
            toc_json: None,
            default_locale: Locale::Default,
        },
        SampleDoc {
            id: "turkish_book",
            label: "Turkish Book",
            filename: "turkish_book.md",
            description: "Turkish book excerpt (H1-H4) with repeated subheadings, diacritics, inline page marker, and sample TOC.",
            markdown: TURKISH_BOOK_MD,
            toc_json: Some(TURKISH_BOOK_TOC_JSON),
            default_locale: Locale::Tr,
        },
        SampleDoc {
            id: "dirty_web_readme",
            label: "Dirty Web README",
            filename: "dirty_web_readme.md",
            description: "Scraped README with raw HTML, style/script blocks, nested badges, reference links, and blockquote heading.",
            markdown: DIRTY_WEB_README_MD,
            toc_json: None,
            default_locale: Locale::Default,
        },
    ]
}
