//! In-memory hybrid retrieval: per-tenant Okapi BM25 plus cosine-similarity
//! vector search over caller-supplied embeddings, fused with Reciprocal Rank
//! Fusion (RRF).
//!
//! See [`HybridIndex`] for the main entry point and [`rrf_fuse`] for the
//! stand-alone fusion function.
//!
//! - Search modes and title/body boosts: [`HybridIndex::search_with`],
//!   [`SearchOptions`].
//! - Why a hit scored what it did: [`HybridIndex::explain`].
//! - Save and load: [`HybridIndex::to_snapshot`],
//!   [`HybridIndex::from_snapshot`] (a versioned line format with per-line
//!   checksums).
//! - Tokenization rules, including non-ASCII text: [`tokenize`].
//!
//! ```
//! use ruftyi_hybrid_rag::{Document, HybridIndex};
//!
//! let mut index = HybridIndex::new();
//! index.insert(Document {
//!     id: "doc-1".into(),
//!     tenant_id: "acme".into(),
//!     title: "Ownership".into(),
//!     text: "Rust ownership and borrowing explained".into(),
//!     embedding: Some(vec![0.9, 0.1, 0.0]),
//! })?;
//! index.insert(Document {
//!     id: "doc-9".into(),
//!     tenant_id: "globex".into(),
//!     text: "Rust borrowing rules".into(),
//!     ..Default::default()
//! })?;
//!
//! let hits = index.search("acme", "borrowing", Some(&[0.85, 0.05, 0.2]), 5)?;
//! assert_eq!(hits.len(), 1); // globex's document is never visible to acme
//! assert_eq!(hits[0].id, "doc-1");
//! # Ok::<(), ruftyi_hybrid_rag::Error>(())
//! ```
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod error;
mod explain;
mod fusion;
mod index;
mod snapshot;
mod tokenize;

pub use error::Error;
pub use explain::{Contribution, Explanation, Signal};
pub use fusion::{rrf_fuse, DEFAULT_RRF_K};
pub use index::{Config, Document, Hit, HybridIndex, SearchMode, SearchOptions};
pub use snapshot::{SnapshotError, SNAPSHOT_VERSION};
pub use tokenize::tokenize;
