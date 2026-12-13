//! General-purpose Table of Contents page-number matching and page anomaly auditing.

pub mod audit;
pub mod toc;

pub use audit::{
    audit_chunk_pages, PageAuditOptions, PageAuditReport, PageIssue, PageIssueKind,
    DEFAULT_MAX_CONSECUTIVE,
};
pub use toc::{
    load_toc, parse_toc_str, update_chunk_pages, PageUpdateOptions, PageUpdateReport, TocEntry,
};
