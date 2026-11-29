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

## Phase G — Observability & API fidelity (in progress)

- [x] OpenAI `usage` on chat completions + final stream chunk
- [x] Machine-readable `rabbit bench --json`
- [x] Multi-model registry / dashboard model switcher
- [x] Structured request log (`tools/request_log.py`, `--request-log` / `RABBIT_REQUEST_LOG` on server + dashboard)
- [ ] Baseline bench table for micro + TinyBrainBot + OLMoE recipes (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md))

## Near-term contribution targets

1. Fill [docs/BENCHMARKS.md](docs/BENCHMARKS.md) with real `rabbit bench --json` numbers
2. HF name-map coverage for more MoE families
3. Docs / clearer convert errors
4. Extra offline stream tests
5. Expand request-log to stream endpoints with cache deltas

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Non-goals

- Claiming Colibrì parity without real-model transformers parity
- Copying Colibrì engines, UI, or containers
