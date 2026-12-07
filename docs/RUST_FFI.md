# Optional Rust GEMV FFI

Production inference stays **pure C**. When `RABBIT_RUST_GEMV=1`, the engine may
`dlopen` a Rust `cdylib` and call a validated C ABI for int4-grouped GEMV.

## Build the library

```bash
cd rust
cargo build -p rabbit-gemv --release
# Linux:  target/release/librabbit_gemv.so
# macOS:  target/release/librabbit_gemv.dylib
```

## Enable at runtime

```bash
export RABBIT_RUST_GEMV=1
export RABBIT_RUST_GEMV_PATH=$PWD/rust/target/release/librabbit_gemv.so
./rabbit bench --model models/ref-v2.rabbit --tokens 16
```

If load or ABI check fails, Rabbit **silently keeps the C kernel** (with a stderr note).

## Safety contract

| Rule | Detail |
|------|--------|
| C owns buffers | Rust only borrows for the call |
| No panics across FFI | `catch_unwind` → error code |
| Length checks | dims, `w_len`, `x_len`, `y_len` validated before slices |
| ABI version | `rabbit_rust_abi_version()` must equal `1` |
| Fallback | any Rust error → C `rabbit_gemv_int4_grouped` |

See [RUST.md](RUST.md) and `rust/rabbit-gemv/src/ffi.rs`.
