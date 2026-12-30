# AGENTS.md

In-memory BM25 and cosine vector search fused with Reciprocal Rank Fusion. Rust library,
standard library only, Rust 1.78 or newer.

## Build, test, lint

```sh
cargo build
cargo test
cargo fmt --check
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo run --example basic

# fuzzing (nightly, cargo-fuzz 0.13.2)
cargo +nightly fuzz run snapshot -- -max_total_time=60 -max_len=65536
```

## Layout

- `src/`: the library. `tests/`: retrieval, search option, snapshot, tokenizer and hostile-input tests.
- `examples/`: basic use, threads and a benchmark. `fuzz/`: the `snapshot` fuzz target.
- `.github/workflows/`: CI, fuzz, CodeQL and Scorecard.

## Scanning

- CodeQL, fuzzing and OpenSSF Scorecard run from `.github/workflows/`.
- `cargo audit` and `cargo deny` are run locally; CI has no advisory job.

The tools used for the last recorded scan are listed in [SECURITY.md](SECURITY.md).

A clean run shows that no known pattern was found, not that the code has no flaws.

## Rules for AI agents

- No new dependencies without discussion; `#![forbid(unsafe_code)]` stays.
- Results stay deterministic: equal inputs give equal outputs, whatever the insertion order.
- One tenant's documents must not appear in, or change the scores of, another tenant's results.
- Tests must not use the network.
- Do not delete, weaken or `#[ignore]` an existing test to make a change pass.
- Do not edit `LICENSE`. Do not commit or print secrets.
- Keep LF line endings (`.gitattributes`).
- Put only numbers and claims that a command or file in this repository supports.
- Commit, push, publish or merge only when the maintainer asks.
