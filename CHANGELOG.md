# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [Semantic Versioning](https://semver.org/) (pre-1.0: minor versions may
break the API).

## [Unreleased]

### Security scan, 2026-12-29 (not released)

- fix(security): address the 2026-12-28 scan findings (#21)
- build(deps): bump the github_actions group with 4 updates (#22)


## [0.3.2] - 2026-12-27

### Added

- CI: CodeQL analysis of the Rust code on pull requests, pushes to main and weekly.
- `threads` example: one index behind `Arc<RwLock<_>>`, searched from several threads while another adds documents.

## [0.3.1] - 2026-12-24

No change to the library or its behavior; you can skip this release if you are on 0.3.0.

### Changed

- README: install from crates.io (`hybrid-search = "0.3"`) and status badges. The README shipped with 0.3.0 still said the crate was not on crates.io and installed from git.
- Added the `bench_10k_100k` example, which inserts 10,000 and then 100,000 documents and prints the timings (not part of the library API).

## [0.3.0] - 2026-12-10

### Changed

- Renamed from `ruftyi-hybrid-rag` to `hybrid-search` (repository, package). GitHub redirects the old repository URL.
- The snapshot header line now reads `hybrid-search snapshot`; snapshots saved by earlier builds must be re-saved.

### Added

- `HybridIndex::search_with` with `SearchOptions`: `SearchMode::Hybrid`,
  `Bm25Only` and `VectorOnly`, plus per-field BM25 boosts
  (`title_boost`, `body_boost`; simplified BM25F).
- `Document::title`, indexed as a separate field.
- `HybridIndex::explain(&hit)` returning an `Explanation` of the RRF terms
  that form the fused score.
- Snapshots: `to_snapshot` / `write_snapshot` and `from_snapshot` /
  `read_snapshot`, a versioned line format with per-line FNV-1a checksums,
  a document count and `SnapshotError` for corrupt, truncated or
  unsupported files.
- `HybridIndex::documents()` (sorted by tenant, then id).
- Deterministic 10,000-case hostile-input tests for the tokenizer, index
  operations, snapshot reader and `rrf_fuse`.
- CI on Linux, Windows and macOS, an MSRV job (1.78) and a `cargo doc` job;
  Dependabot; contributing guide and issue/PR templates.

### Changed

- **Breaking:** `Document` has a new public field `title`, so struct
  literals must set it (or use `..Default::default()`; `Document` now
  implements `Default`).
- Tokenizer: combining marks, Indic virama/nukta signs, variation
  selectors and ZWJ/ZWNJ no longer split a word; Han ideographs and
  Hiragana are emitted one character per token. Scores for ASCII-only text
  are unchanged.

### Fixed

- Decomposed accents (`e` + U+0301) and Devanagari words such as "हिन्दी"
  were split into several tokens.
- Chinese and Japanese text without spaces became one token per sentence,
  so no word inside it could be found.

## [0.2.0] - 2026-12-10

Rewrite. The earlier code was a placeholder; this version is the first
working implementation.

### Added

- `HybridIndex`: in-memory documents partitioned by tenant, each tenant
  with its own BM25 statistics and embedding dimension.
- Okapi BM25 (`k1`, `b` configurable) and brute-force cosine similarity
  over caller-supplied embeddings.
- `rrf_fuse`: Reciprocal Rank Fusion with deterministic tie-breaking.
- Validation of ids, tenants, configuration and embeddings (empty, NaN,
  infinite, zero vector, dimension mismatch); failed inserts leave the
  index unchanged.
- Replacement on duplicate id, removal with statistics restored.
- 21 tests, including hand-computed BM25 values, tenant isolation checks
  and property-style tests.

