//! In-memory hybrid retrieval: per-tenant Okapi BM25 plus cosine-similarity
//! vector search over caller-supplied embeddings, fused with Reciprocal Rank
//! Fusion (RRF).
//!
//! See [`HybridIndex`] for the main entry point and [`rrf_fuse`] for the
//! stand-alone fusion function.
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
