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

1. **Fill [docs/BENCHMARKS.md](docs/BENCHMARKS.md)** with real `rabbit bench --json` numbers (tiny-test, TinyBrainBot, OLMoE)
2. **HF name-map coverage** — broadened (transformer.*, Phi-MoE w1/w2/w3, more shared/router variants); more families still welcome
3. **Docs polish** — Windows troubleshooting examples, clearer convert errors (converter messages improved in v0.4.x)
4. **Extra offline stream tests** (Mixtral / Qwen / DeepSeek edge cases)
5. **Request-log enhancements** — stream endpoints + cache hit/miss deltas
6. **Good-first-issue friendly** micro fixes: error messages, help text, CI notes

See [CONTRIBUTING.md](CONTRIBUTING.md) for labels and workflow.

## Longer-term ideas (not committed)

- Optional CUDA / Metal expert kernels for higher throughput hosts
- Better tokenizer coverage and special-token handling
- Lightweight model registry format for multi-host deployments

## Non-goals

- Claiming Colibrì parity without real-model transformers parity
- Copying Colibrì engines, UI, or containers
