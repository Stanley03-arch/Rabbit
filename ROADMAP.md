# Roadmap

## Phase A — Correctness spine (complete)

See [docs/PHASE_A.md](docs/PHASE_A.md).

## Phase B — Engine depth (mostly complete)

Memory + SwiGLU + multi-head RoPE done.

Expert cache (2026-11-08): max 64 slots, RABBIT_CACHE_SLOTS override, pin shared experts, eviction/byte stats.

## Phase C — Product surface (mostly complete)

OpenAI API + SSE, `rabbit stats`, `rabbit bench`, dashboard engine metrics.

## Phase D — Quality spine

See [docs/PHASE_D.md](docs/PHASE_D.md).

## Phase E — Scale & polish (complete)

- [x] Incremental ref-v2 decode, mmap-free path, OLMoE recipe

## Phase F — Production hardening (complete)

- [x] SSE metrics, `rabbit bench --json`, `rabbit warm`, Windows notes
- [x] CLI `warm` + `bench --json` implemented in C (v0.4.30)

## Phase G — Observability & API fidelity (mostly complete)

- [x] OpenAI `usage` on chat completions + final stream chunk
- [x] Machine-readable `rabbit bench --json`
- [x] Multi-model registry / dashboard model switcher
- [x] Structured request log (`tools/request_log.py`, `--request-log` / `RABBIT_REQUEST_LOG` on server + dashboard)
- [ ] Baseline bench table for micro + TinyBrainBot + OLMoE recipes (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md))
- [ ] Expand request-log coverage to stream endpoints with cache deltas

## Near-term contribution targets (high impact)

These are the best places for new contributors right now:

1. **Fill [docs/BENCHMARKS.md](docs/BENCHMARKS.md)** with real `rabbit bench --json` numbers (tiny-test, TinyBrainBot, OLMoE) — highest impact
2. **Windows troubleshooting** — concrete recipes and failure symptoms in [docs/WINDOWS.md](docs/WINDOWS.md)
3. **HF name-map coverage** — more families and shared/router variants
4. **Extra offline stream tests** (Mixtral / Qwen / DeepSeek edge cases)
5. **Request-log enhancements** — stream endpoints + cache hit/miss deltas
6. **Good-first-issue friendly** micro fixes: error messages, help text, CI notes, docs clarity
7. **Optional Rust** — parity tests for `rust/rabbit-gemv` vs C int4 path; see [docs/RUST.md](docs/RUST.md)

See [CONTRIBUTING.md](CONTRIBUTING.md) for labels and workflow.

## Longer-term ideas (not committed)

- Optional CUDA / Metal expert kernels for higher throughput hosts
- Optional Rust `cdylib` kernels behind an env flag (C remains default)
- Better tokenizer coverage and special-token handling
- Lightweight model registry format for multi-host deployments

## Non-goals

- Claiming Colibrì parity without real-model transformers parity
- Copying Colibrì engines, UI, or containers
- Making Rust a hard dependency of `make` / the default binary
