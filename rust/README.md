# Rabbit — optional Rust workspace

The **production inference path stays pure C** (`src/`).  
This tree is an **optional** companion for experiments, safer tooling, and parallel kernels.

## Why Rust here?

| Keep in C | Useful in Rust |
|-----------|----------------|
| Embeddable core, minimal deps | Memory-safe header / format tools |
| Existing int4 fused GEMV | Multi-core expert GEMV experiments (`rayon`) |
| mmap / pread expert cache | Future optional `cdylib` acceleration |

## Crates

- **`rabbit-header`** — parse `RABBIT01` headers without loading experts
- **`rabbit-gemv`** — parallel f32 GEMV + experimental grouped-int4 helper

## Build

```bash
cd rust
cargo test
cargo build --release
```

Requires a stable Rust toolchain (`rustup`).

## Non-goals (for now)

- Replacing `forward_v2.c` / `moe.c`
- Shipping Rust as a hard dependency of `make`
- Claiming bit-exact parity of experimental int4 layout with C until a dedicated parity test exists

## Next steps

1. Bit-exact parity test vs `rabbit_gemv_int4_grouped`
2. Optional `cdylib` + weak-link from C behind `RABBIT_RUST_GEMV=1`
3. Streaming converter pieces that benefit from safe concurrency
