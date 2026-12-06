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
- **`rabbit-gemv`** — parallel f32 GEMV + **C-layout** grouped int4 pack/GEMV

## Build

```bash
cd rust
cargo test
cargo build --release
```

Requires a stable Rust toolchain (`rustup`).

## Int4 layout (parity with C)

Matches `src/quant.c`:

```
u32  group_size
f32  scales[ceil(n / group_size)]
u8   packed[(n+1)/2]     // nibbles biased +8
```

`gemv_int4_grouped` uses the same fused row-major indexing as
`rabbit_gemv_int4_grouped`. A full C↔Rust golden test (shared fixture)
is the next step for bit-exact CI.

## Non-goals (for now)

- Replacing `forward_v2.c` / `moe.c`
- Shipping Rust as a hard dependency of `make`

## Next steps

1. Shared fixture + C test binary vs `rabbit-gemv` for bit-exact int4
2. Optional `cdylib` + weak-link from C behind `RABBIT_RUST_GEMV=1`
3. Streaming converter pieces that benefit from safe concurrency
