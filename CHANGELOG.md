## [Unreleased]

### Features
- **JSONL request log** helper (`tools/request_log.py`) + docs (`docs/REQUEST_LOG.md`)
  - Enable with `--request-log PATH` or `RABBIT_REQUEST_LOG`
  - Patches to wire into server/dashboard live under `tools/PATCHES/`

### Model support
- Expanded HF name maps (`tools/rabbit_name_maps.py`):
  - `transformer.layers.*` prefixes
  - Phi-MoE style `mlp.experts.*.w1/w2/w3`
  - Additional shared-expert and router variants
  - Broader attention / norm / embed templates
- Matching unit tests in `tests/test_name_maps.py`

### Converter UX
- Clearer, actionable error messages in `tools/convert_hf_stream.py`
  (missing dir/config/experts, truncated shards, unsupported dtype, name-map hints)
- Negative-path tests: `tests/test_convert_errors.py` (wired into `make check`)

### Docs & contribution surface
- Contribution infrastructure, Windows troubleshooting, BENCHMARKS stub, QUICKSTART, SECURITY
- ROADMAP near-term contribution targets
- Expanded contribution guidelines and high-value areas
- Clearer Phase G status and next milestones

## [0.4.31] - 2026-12-02

### Engine performance
- **Fused int4-grouped GEMV** (`rabbit_gemv_int4_grouped`): dequant + dot in one pass, no per-row allocation
- **Cache-aware expert fetch** in ref-v2 MoE path (`rabbit_fetch_expert_layer` + promote)
- **Prefetch top-k + shared experts** into LRU before SwiGLU compute
- Light unroll on dense `gemv_f32` inner loop
- Version bumped to 0.4.31

## [0.4.30] - 2026-12-01

### CLI completeness
- **`rabbit warm`**: one-shot expert-cache warm-up from a prompt trace (prints cache deltas)
- **`rabbit bench --json`**: machine-readable output with avg/min/max latency, tokens/sec, and cache hit/miss/insert/evict deltas
- Help text updated; version bumped to 0.4.30

## [0.4.29] - 2026-11-30

### Polish & observability
- Refined README status line and feature matrix for clarity
- ROADMAP: Phase G items marked complete where applicable; sharper near-term targets
- BENCHMARKS.md: improved reproduction instructions and table guidance
- CONTRIBUTING.md: expanded high-value areas and labels for new contributors

## [0.4.28] - 2026-11-11

### Multi-model dashboard registry
- Scans `models/**/*.rabbit` at dashboard start; pairs sibling `.tok` files automatically
- **GET `/api/models`**, **POST `/api/models/select`**, **POST `/api/models/rescan`**
- Sidebar **model dropdown** switches active weights + tokenizer; cache counters reset on switch
- Chat / SSE use the active model from registry (not only the CLI `--model`)

## [0.4.27] - 2026-11-11

### Phase F close + Phase G start
- **`rabbit bench --json`**: latency (avg/min/max), tokens/sec, cache hit/miss/insert/evict deltas
- **`rabbit warm`**: one-shot expert-cache warm-up from a prompt trace
- **`docs/WINDOWS.md`**: `RABBIT_NO_MMAP` / WSL guidance for large models
- OpenAI server: shared `estimate_tokens`; stream final chunk includes `usage`
- Phase F complete; Phase G (observability & API fidelity) seeded
