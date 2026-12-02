## [Unreleased]

### Features
- **JSONL request log** helper (`tools/request_log.py`) + docs (`docs/REQUEST_LOG.md`)
  - Enable with `--request-log PATH` or `RABBIT_REQUEST_LOG`
  - Patches to wire into server/dashboard live under `tools/PATCHES/`

### Model support
- Expanded HF name maps (`tools/rabbit_name_maps.py`)
- Matching unit tests in `tests/test_name_maps.py`

### Converter UX
- Clearer, actionable error messages in `tools/convert_hf_stream.py`
- Negative-path tests: `tests/test_convert_errors.py`

## [0.4.32] - 2026-12-02

### Incremental decode (major)
- **Implemented `RabbitRefV2Ctx`** (was declared in the header, never linked)
  - `rabbit_ref_v2_ctx_create` / `free` / `reset` / `prefill` / `step`
- **`rabbit_ref_v2_greedy` now O(n)**: prefill once, then step — no full re-forward per token
- Sliding-window KV when context is full (shift instead of drop)
- Version 0.4.32

## [0.4.31] - 2026-12-02

### Engine performance
- Fused int4-grouped GEMV (no row buffer)
- Cache-aware expert fetch + prefetch top-k/shared before SwiGLU
- Light unroll on dense `gemv_f32`

## [0.4.30] - 2026-12-01

### CLI completeness
- `rabbit warm` + `rabbit bench --json` with cache deltas

## [0.4.29] - 2026-11-30

### Polish & observability
- README / ROADMAP / BENCHMARKS / CONTRIBUTING refinements

## [0.4.28] - 2026-11-11

### Multi-model dashboard registry

## [0.4.27] - 2026-11-11

### Phase F close + Phase G start
