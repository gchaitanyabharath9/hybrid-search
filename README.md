# ruftyi-hybrid-rag

In-memory hybrid retrieval in pure Rust: per-tenant BM25 and cosine vector search fused with Reciprocal Rank Fusion.

No dependencies outside the standard library, `#![forbid(unsafe_code)]`, Rust edition 2021.

## What it does

- **Documents**: `Document { id, tenant_id, text, embedding: Option<Vec<f32>> }`, stored in a `HybridIndex`.
- **BM25** (Okapi) over a simple tokenizer: lowercase, split on every character that is not alphanumeric (Unicode `char::is_alphanumeric`). No stemming, no stop words. Defaults `k1 = 1.2`, `b = 0.75`, configurable through `Config`. IDF is the non-negative form `ln(1 + (N - n + 0.5) / (n + 0.5))`. Repeated query terms count once. Only documents containing at least one query term enter the BM25 list.
- **Vector search**: cosine similarity between the caller-supplied query embedding and every document of the tenant that has an embedding (brute force). Embeddings are produced by the caller; this crate does not compute them.
- **Fusion**: Reciprocal Rank Fusion, `score = sum 1 / (k + rank)`, `k = 60` by default. Hits carry the fused score plus the per-signal rank and raw score (`bm25_rank`, `bm25_score`, `vector_rank`, `cosine`). Ordering is by score descending, then id ascending, so equal scores are broken the same way every time and the result does not depend on insertion order. `rrf_fuse` is also exported for use on your own ranked lists.
- **Tenant isolation**: each tenant has its own documents, document-frequency table, average document length and embedding dimension. A search reads only the requested tenant, so another tenant's documents can neither appear in results nor change scores (tested by comparing scores bit for bit against an index that holds only that tenant).
- **Duplicate ids**: inserting a document whose id already exists in the same tenant **replaces** it; the old version's statistics are removed first and `insert` returns the old document. The same id in different tenants means two separate documents.
- **Removal**: `remove(tenant_id, id)` returns the removed document and restores the statistics.
- **Validation** (`Error`): empty id or tenant id; empty embedding; NaN or infinite components; the all-zero vector; a dimension different from the tenant's. A tenant's dimension is set by its first stored embedding and stays fixed while any of its documents has one. Query embeddings get the same checks. A rejected insert leaves the index unchanged.
- `top_k = 0`, an unknown tenant, or a query with no tokens and no embedding return an empty list.

## Usage

```rust
use ruftyi_hybrid_rag::{Document, HybridIndex};

fn main() -> Result<(), ruftyi_hybrid_rag::Error> {
    let mut index = HybridIndex::new();
    let docs = [
        ("acme", "doc-1", "Rust ownership and borrowing explained", [0.9, 0.1, 0.0]),
        ("acme", "doc-2", "Borrowing books from the city library", [0.1, 0.9, 0.2]),
        ("acme", "doc-3", "Memory safety without a garbage collector", [0.8, 0.0, 0.3]),
        ("globex", "doc-9", "Rust borrowing rules for beginners", [0.9, 0.1, 0.0]),
    ];
    for (tenant, id, text, emb) in docs {
        index.insert(Document {
            id: id.into(),
            tenant_id: tenant.into(),
            text: text.into(),
            embedding: Some(emb.to_vec()),
        })?;
    }

    // Embeddings come from the caller; this vector stands in for a real model.
    let query_embedding = [0.85f32, 0.05, 0.2];
    let hits = index.search("acme", "rust borrowing", Some(&query_embedding), 3)?;
    for h in &hits {
        println!(
            "{:<6} rrf={:.6} bm25_rank={:?} bm25={:?} vector_rank={:?} cosine={:?}",
            h.id,
            h.score,
            h.bm25_rank,
            h.bm25_score.map(|s| (s * 1e4).round() / 1e4),
            h.vector_rank,
            h.cosine.map(|c| (c * 1e4).round() / 1e4),
        );
    }
    Ok(())
}
```

The same code is in `examples/basic.rs`. Output of `cargo run --example basic`:

```text
doc-1  rrf=0.032522 bm25_rank=Some(1) bm25=Some(1.5242) vector_rank=Some(2) cosine=Some(0.9722)
doc-2  rrf=0.032002 bm25_rank=Some(2) bm25=Some(0.459) vector_rank=Some(3) cosine=Some(0.2096)
doc-3  rrf=0.016393 bm25_rank=None bm25=None vector_rank=Some(1) cosine=Some(0.9902)
```

`doc-9` contains both query terms but belongs to tenant `globex`, so it is absent. `doc-3` has the highest cosine but no query term, so it gets only one RRF contribution.

## Tests

`cargo test` runs 21 tests in `tests/retrieval.rs`, including: hand-computed BM25 known answers, configured `k1`/`b`, cosine ordering, RRF scores and tie-breaks, insertion-order independence, tenant isolation including IDF and average-length leakage, empty queries, `top_k = 0`, dimension mismatch, NaN/infinity/zero/empty embeddings, replacement, removal, and two property-style tests driven by a small built-in xorshift generator (RRF output sorted, duplicate-free and complete; search results sorted, duplicate-free, within `top_k` and within the tenant).

## Limitations

- Everything is in memory; there is no persistence, snapshotting or serialization.
- Vector search is exact brute force over a tenant's documents (O(N x dim) per query); there is no approximate nearest-neighbour index.
- BM25 also scans every document of the tenant per query (no inverted posting lists).
- The tokenizer has no stemming, stop words, n-grams or language-specific handling.
- No embedding model is included; callers supply vectors.
- No internal locking: share across threads with your own `RwLock` or similar.
- No benchmarks are published.

## License

Apache-2.0 (see `LICENSE-APACHE`). © Chaitanya Bharath Gopu.
