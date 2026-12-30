# hybrid-search

In-memory hybrid retrieval in pure Rust: per-tenant BM25 and cosine vector search fused with Reciprocal Rank Fusion.

[![ci](https://github.com/gchaitanyabharath9/hybrid-search/actions/workflows/ci.yml/badge.svg)](https://github.com/gchaitanyabharath9/hybrid-search/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/hybrid-search.svg)](https://crates.io/crates/hybrid-search)
[![docs.rs](https://docs.rs/hybrid-search/badge.svg)](https://docs.rs/hybrid-search)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/gchaitanyabharath9/hybrid-search/badge)](https://securityscorecards.dev/viewer/?uri=github.com/gchaitanyabharath9/hybrid-search)

Standard library only, `#![forbid(unsafe_code)]`, Rust 1.78 or newer.

## Install

Add it from crates.io:

```toml
[dependencies]
hybrid-search = "0.3"
```

## Quick start

```rust
use hybrid_search::{Document, HybridIndex};

fn main() -> Result<(), hybrid_search::Error> {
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
            title: String::new(),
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
    // How the top hit's fused score was formed.
    println!("{}", index.explain(&hits[0]));
    Ok(())
}
```

This is `examples/basic.rs`. Output of `cargo run --example basic`:

```text
doc-1  rrf=0.032522 bm25_rank=Some(1) bm25=Some(1.5242) vector_rank=Some(2) cosine=Some(0.9722)
doc-2  rrf=0.032002 bm25_rank=Some(2) bm25=Some(0.459) vector_rank=Some(3) cosine=Some(0.2096)
doc-3  rrf=0.016393 bm25_rank=None bm25=None vector_rank=Some(1) cosine=Some(0.9902)
doc-1: 0.032522 = 1/(60 + 1) [bm25 1.5242] + 1/(60 + 2) [vector 0.9722]
```

`doc-9` contains both query terms but belongs to tenant `globex`, so it is absent. `doc-3` has the highest cosine but no query term, so it gets only one RRF contribution.

## Features

- **Documents**: `Document { id, tenant_id, title, text, embedding: Option<Vec<f32>> }` in a `HybridIndex`. `Document` implements `Default`, so `..Default::default()` fills unused fields.
- **BM25** (Okapi): defaults `k1 = 1.2`, `b = 0.75`, configurable through `Config`. IDF is `ln(1 + (N - n + 0.5) / (n + 0.5))`. Repeated query terms count once. Only documents containing a query term enter the BM25 list.
- **Title and body boosts**: `search_with` takes `SearchOptions { title_boost, body_boost, .. }` (default `1.0` each). A field's term frequency and length are multiplied by its boost (simplified BM25F, one shared `b`). A zero boost removes that field from term frequency, length and document frequency. With default boosts, a title scores like extra body text.
- **Vector search**: exact cosine similarity between the caller's query embedding and every embedded document of the tenant.
- **Fusion**: Reciprocal Rank Fusion, `score = sum 1 / (k + rank)`, `k = 60` by default. Hits carry the fused score and each list's rank and raw score. Order is score descending, then id ascending, so results never depend on insertion order. `rrf_fuse` is exported for your own lists.
- **Search modes**: `SearchMode::Hybrid` (default), `Bm25Only`, `VectorOnly`. In a single-list mode the score is `1 / (k + rank)` from that list.
- **Explain**: `index.explain(&hit)` lists the RRF terms that make up `hit.score`; its `score` equals `hit.score` exactly. `Display` prints one line, as above.
- **Snapshots**: `to_snapshot` / `write_snapshot` and `from_snapshot` / `read_snapshot` (format below). Loading rebuilds every tenant's statistics from the stored documents.
- **Tenant isolation**: each tenant has its own documents, document frequencies, lengths and embedding dimension. Another tenant's documents can neither appear in results nor change scores. Tests compare scores bit for bit against an index that holds only that tenant, before and after a snapshot round trip.
- **Replacement and removal**: inserting an existing `(tenant, id)` replaces it and returns the old document; `remove` returns it and restores the statistics.
- **Validation** (`Error`): empty id or tenant; empty, NaN, infinite or all-zero embeddings; a dimension different from the tenant's; out-of-range `Config` or boosts; `VectorOnly` without a query embedding. A rejected insert leaves the index unchanged.

### Tokenizer

`tokenize` lowercases with `str::to_lowercase` and splits on characters that are not alphanumeric, with these rules for non-ASCII text:

- Combining marks continue the word they follow, so decomposed accents (`e` + U+0301) and Indic words with a virama (`हिन्दी`) stay whole. The list is fixed: U+0300–036F, U+0483–0489, U+1AB0–1AFF, U+1DC0–1DFF, U+20D0–20FF, U+FE00–FE0F, U+FE20–FE2F, ZWNJ/ZWJ (U+200C/D, dropped at the end of a word), and the nukta/virama signs of Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam, Sinhala, Myanmar and Khmer.
- Han ideographs and Hiragana become one token per character, so `北京` matches inside `我爱北京天安门`. Katakana and Hangul runs are words.
- No Unicode normalisation: precomposed `é` and decomposed `e` + U+0301 are different tokens. Normalise to NFC first if your text mixes forms. No accent folding (`creme` does not match `crème`), stemming or stop words.

### Snapshot format

UTF-8 text, one record per line, each line `<FNV-1a 64-bit checksum, 16 hex digits>\t<record>`:

```text
hybrid-search snapshot\t1
config\t<k1>\t<b>\t<rrf_k>                          f64 bit patterns
doc\t<tenant>\t<id>\t<title>\t<text>\t<embedding>    one per document
end\t<number of doc records>
```

Text fields escape `\`, tab, newline and CR. An embedding is `-` or comma-separated f32 bit patterns, so values round-trip exactly. Documents are sorted by tenant and id, so equal indexes produce equal bytes. A loader checks every checksum, the count, the version and that nothing follows `end`. Bad files return `SnapshotError::Corrupt { line, .. }`, `UnsupportedVersion` or `Invalid { line, error }`. CRLF line endings are accepted.

## Tests

`cargo test` runs the original 21 retrieval tests plus tests for tokenization, search modes, boosts, `explain`, snapshots and hostile input, and doctests. The hostile-input tests feed 10,000 fixed-seed pseudo-random or mutated inputs to the tokenizer, insert/remove/search, the snapshot reader and `rrf_fuse`. They check for panics and for the invariants above. They need no extra crates and no network.

## Limitations

- Everything is in memory. Snapshots are whole-index files read fully into memory; there is no incremental save or memory mapping.
- Vector search is exact brute force over a tenant's documents (O(N x dim) per query); there is no approximate nearest-neighbour index.
- BM25 scans every document of the tenant per query (no posting lists).
- Two text fields only (title and body). Boosts use one shared `b`, not per-field length normalisation.
- Tokenizer: no normalisation, folding, stemming or stop words. CJK uses unigrams, which favours recall over precision. Thai, Lao, Khmer and Myanmar text without spaces stays one token per run.
- No embedding model is included; callers supply vectors.
- No internal locking: share across threads with your own `RwLock` or similar, as in [`examples/threads.rs`](examples/threads.rs) (`cargo run --example threads`).
- The API may change before 1.0 (see `CHANGELOG.md`).

## Security

Report vulnerabilities privately, as described in [SECURITY.md](SECURITY.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). In short: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` and `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps` must pass, and existing tests are never weakened. Report security issues as described in [SECURITY.md](SECURITY.md).

## Licence

Apache-2.0 (see `LICENSE`). © Chaitanya Bharath Gopu.
