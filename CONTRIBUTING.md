# Contributing

Issues and pull requests are welcome. Please keep changes small and focused,
and add a test for every behaviour change.

## Gates

Every pull request must pass the same checks as CI:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

CI also runs `cargo test` on Windows and macOS and with the minimum supported
Rust version (`rust-version` in `Cargo.toml`, currently 1.78).

## Ground rules

- No new dependencies without discussion; the crate uses only the standard
  library.
- `#![forbid(unsafe_code)]` stays.
- Existing tests are never deleted or weakened to make a change pass.
- Results must stay deterministic: equal inputs give equal outputs, bit for
  bit, regardless of insertion order.
- Tests must not use the network.
- Use LF line endings.
