## What and why

## Checklist

- [ ] `cargo fmt --check`
- [ ] `cargo clippy --all-targets -- -D warnings`
- [ ] `cargo test` (no existing test removed or weakened)
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`
- [ ] Public items documented; README and CHANGELOG updated if behaviour changed
