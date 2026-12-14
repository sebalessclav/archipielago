# Contributing to Archipiélago

Thank you for your interest in contributing to **Archipiélago**!

## Design Principles

Archipiélago is built to stay **minimal, fast, portable, and zero-dependency**:

1. **Zero external Rust crates (`std`-only):** All workspace crates compile offline with `cargo build --release --offline` and `cargo test --offline`. Do not add third-party crates unless explicitly approved in an issue.
2. **Vendor-neutral hardware support:** Optimizations must preserve portable fallbacks across `x86_64` (`AVX2+FMA`), `ARM64` (`NEON`), scalar CPU, and vendor-neutral GPU (`OpenCL`).
3. **Numerical parity:** Any SIMD or GPU kernel change must include a unit test verifying numerical parity against the scalar reference.

## Local Development

```bash
# Run all unit tests (100% offline)
cargo test --offline

# Build optimized release binary & C-ABI library
cargo build --release --offline

# Verify formatting
cargo fmt --all -- --check
```

## Commit Convention

This repository follows **[Conventional Commits](https://www.conventionalcommits.org/)**:

- `feat(scope): ...` — new user-facing capability
- `perf(scope): ...` — verified performance improvement (include before/after numbers)
- `fix(scope): ...` — bug fix
- `test(scope): ...` — adding or updating tests
- `docs(scope): ...` — documentation updates
- `chore(scope): ...` — maintenance, CI, or workspace config

Example:
```text
perf(hal): add ARM64 NEON 4-row INT8 GEMV kernel
```

## License

By contributing to Archipiélago, you agree that your contributions will be licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).
