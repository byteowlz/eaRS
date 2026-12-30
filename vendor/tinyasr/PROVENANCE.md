# TinyASR Rust source

The `src/`, `Cargo.toml` and `LICENSE` come from
[dkaraush/tinyasr at c2e03f2](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84)
under the [Apache License 2.0](LICENSE). The browser WebAssembly builder pins
both the original and vendored source manifests and verifies the license. No trained weights, upstream web
application, benchmarks or C headers are included. Vendoring the library alone
keeps the upstream model collection out of every Cargo checkout.

## Local modification

In `src/tinypar.rs` the three references to an optional model in the test
module use `tests/fixtures/tinypar_v5_q4g64.tpar` in place of the author's
absolute path. This file is optional and is excluded from distribution.
The runtime source is unchanged.

To verify a refresh, compare the code, manifest and license with the upstream
revision. Check the original and vendored hashes separately in
`packages/browser/scripts/build-tiny-wasm.sh`. The crates.io 0.1.0 release
has a different license.
