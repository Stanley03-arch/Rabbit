## [Unreleased]

### Fixes
- Honor `RABBIT_NO_MMAP=1` when loading experts from disk on WSL and other POSIX systems.

### Features
- JSONL request log helper + patches under `tools/PATCHES/`
- Expanded HF name maps + converter error tests

## [0.4.33] - 2026-12-02

### Chat uses incremental decode
- **`generate_v2` / `rabbit chat`** now uses `RabbitRefV2Ctx` (prefill + step)
- Interactive chat is O(n) per reply, not O(n²)
- Status line shows `ref-v2 (incremental)`

## [0.4.32] - 2026-12-02

### Incremental decode (major)
- Implemented `RabbitRefV2Ctx` API
- `rabbit_ref_v2_greedy` is O(n)
- Sliding-window KV when context is full

## [0.4.31] - 2026-12-02

### Engine performance
- Fused int4-grouped GEMV
- Cache-aware expert fetch + prefetch

## [0.4.30] - 2026-12-01

### CLI completeness
- `rabbit warm` + `rabbit bench --json`

## [0.4.29] - 2026-11-30

### Polish & observability

## [0.4.28] - 2026-11-11

### Multi-model dashboard registry

## [0.4.27] - 2026-11-11

### Phase F close + Phase G start
