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

### M1 — micro oracle
- [x] `rabbit-ref-v2` + NumPy oracle + C `forward_v2.c`
- [x] `make parity-v2` + CI
- [x] Chat uses ref-v2 path for matching models

### M2 — HF-shaped conversion
- [x] Streaming converter multi-shard + quant 0|4 (`tools/convert_hf_stream.py`)
- [x] Live public MoE end-to-end (TinyBrainBot 360M)
- [x] Mixtral / Qwen / DeepSeek shared experts name maps

## Phase E — Scale & polish (complete)

- [x] Incremental ref-v2 decode, mmap-free path, OLMoE recipe

## Phase F — Production hardening (complete)

- [x] SSE metrics, `rabbit bench --json`, `rabbit warm`, Windows notes

## Phase G — Observability & API fidelity (in progress)

- [x] OpenAI `usage` on chat completions + final stream chunk
- [x] Machine-readable `rabbit bench --json`
- [x] Multi-model registry / dashboard model switcher
- [x] Structured request log helper (`tools/request_log.py`, `docs/REQUEST_LOG.md`, `--request-log` / `RABBIT_REQUEST_LOG` patches under `tools/PATCHES/`)
- [ ] Wire request log fully into server/dashboard on main (see tools/PATCHES/README.md if restore needed)
- [ ] Baseline bench table for micro + TinyBrainBot + OLMoE recipes (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md))

## Near-term contribution targets

1. Finish wiring request log into server/dashboard
2. Fill [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
3. HF name-map coverage
4. Docs / clearer convert errors
5. Tests

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Non-goals

- Claiming Colibrì parity without real-model transformers parity
- Copying Colibrì engines, UI, or containers
