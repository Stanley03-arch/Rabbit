# Benchmarks

Reproducible performance baselines for Rabbit.

Use `rabbit bench --json` (and optionally `rabbit warm` first) so results include latency and expert-cache deltas.

## How to reproduce

```bash
make && make test-model   # or use a real converted model

# Warm cache (recommended for real MoEs)
./rabbit warm --model models/tiny-test.rabbit --tokens 16

# Timed run
./rabbit bench --model models/tiny-test.rabbit --tokens 32 --runs 5 --json
```

Environment that affects numbers:

- `RABBIT_CACHE_SLOTS` (default budget-driven, max 64)
- `RABBIT_REF_V2_CTX` (KV window, 16–256)
- `RABBIT_NO_MMAP=1` (pread path; can change first-token latency)
- `RABBIT_MEM_BUDGET_MB`

## Baseline table (fill in)

| Model | Hardware note | Tokens | Runs | Avg latency (ms) | Tok/s | Cache hit rate / notes | Date |
|-------|---------------|--------|------|------------------|-------|------------------------|------|
| tiny-test / ref-v2 micro | CI / typical laptop | 32 | 5 | — | — | — | — |
| TinyBrainBot 360M int4 | ~8–16 GB RAM laptop | 32 | 5 | — | — | often >95% after warm | — |
| OLMoE-1B-7B int4 | 16 GB+ recommended | 16–32 | 3–5 | — | — | use `RABBIT_NO_MMAP=1` + warm | — |

Paste real `rabbit bench --json` output or summarized rows above. Keep hardware and env vars noted so comparisons stay fair.

## CI smoke

`make bench-smoke` runs a short check so the harness itself does not regress.
