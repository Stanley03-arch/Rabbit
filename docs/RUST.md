# Optional Rust components

See [rust/README.md](../rust/README.md).

Rabbit’s default build remains:

```bash
make          # pure C
```

Rust is **opt-in** for contributors who want parallel GEMV experiments or safer format tooling:

```bash
cd rust && cargo test
```
