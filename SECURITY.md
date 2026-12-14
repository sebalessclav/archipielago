# Security Policy

## Scope

Archipiélago executes local inference using low-level `unsafe` primitives (`OS mmap`, SIMD intrinsics, dynamic `OpenCL` FFI, and C-ABI bindings) and handles user prompts with volatile state zeroization (`volatile_zero` on `Drop`). We take memory safety, cartridge parsing integrity, and data privacy seriously.

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.8.x` | Yes |
| `< 0.8.0` | No (upgrade to latest) |

## Reporting a Vulnerability

**Please do not open public GitHub issues for security vulnerabilities.**

Instead, report vulnerabilities privately by emailing **sebasclavijoalessandri@gmail.com** with:
1. A clear description of the vulnerability (e.g., malformed `.dwc` header bounds check, C-ABI buffer overflow, HTTP parser edge case).
2. Minimal steps to reproduce or a proof-of-concept.
3. Affected version and platform/OS.

We aim to acknowledge reports within **72 hours** and coordinate a fix before public disclosure.
