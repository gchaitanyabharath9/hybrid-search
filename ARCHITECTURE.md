# Architecture

| File | Role |
| :--- | :--- |
| `src/lib.rs` | public exports |
| `src/index.rs` | `HybridIndex`: per-tenant documents, BM25 and cosine search, options, hits |
| `src/fusion.rs` | `rrf_fuse`, Reciprocal Rank Fusion over ranked lists |
| `src/explain.rs` | breakdown of a hit's fused score |
| `src/snapshot.rs` | versioned, checksummed line format to save and load an index |
| `src/tokenize.rs` | `tokenize`, including the rules for non-ASCII text |
| `src/error.rs` | `Error` |

## Query flow

1. The query is tokenized; BM25 ranks the tenant's documents that contain a query term.
2. If a query embedding is given, cosine similarity ranks the tenant's embedded documents.
3. The ranked lists are fused; ties are ordered by id.

The caller supplies embeddings. Everything is held in memory and search is exact (no
posting lists and no approximate index). There is no internal locking.

Snapshot checksums (FNV-1a) detect corruption; they do not authenticate a file.
