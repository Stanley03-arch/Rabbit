# Benchmarks

Reproducible performance baselines for Rabbit.

Use `rabbit bench --json` (and optionally `rabbit warm` first) so results include latency and expert-cache deltas.

## How to reproduce

```bash
make && make test-model   # or use a real converted model
# optional: make ref-v2

# Warm cache (recommended for real MoEs)
./rabbit warm --model models/tiny-test.rabbit --tokens 16

# Timed run
./rabbit bench --model models/tiny-test.rabbit --tokens 32 --runs 5 --json
./rabbit bench --model models/ref-v2.rabbit --tokens 32 --runs 5 --json
```

Environment that affects numbers:

- `RABBIT_CACHE_SLOTS` (default budget-driven, max 64)
- `RABBIT_REF_V2_CTX` (KV window, 16–256)
- `RABBIT_NO_MMAP=1` (pread path; can change first-token latency)
- `RABBIT_MEM_BUDGET_MB`

## Baseline table

| Model | Hardware note | Tokens | Runs | Avg latency (ms) | Tok/s | Cache hit rate / notes | Date |
|-------|---------------|--------|------|------------------|-------|------------------------|------|
| ref-v2 synthetic | Xeon Platinum 8481C @ 2.70 GHz, 2 vCPU, 1.2 GB RAM | 34 | 5 | 2.335 | 14558 | 99.5% after warm | 2026-12-13 |
| tiny-test / ref-v2 micro | CI / typical laptop | 32 | 5 | — | — | — | — |
| TinyBrainBot 360M int4 | ~8–16 GB RAM laptop | 32 | 5 | — | — | often >95% after warm | — |
| OLMoE-1B-7B int4 | 16 GB+ recommended | 16–32 | 3–5 | — | — | use `RABBIT_NO_MMAP=1` + warm | — |

**This table is intentionally incomplete.** Filling real numbers is one of the highest-value contributions right now.

### How to contribute a row (step-by-step)

1. Build: `make && make test-model`
2. (Optional but recommended) Warm: `./rabbit warm --model models/tiny-test.rabbit --tokens 16`
3. Bench: `./rabbit bench --model models/tiny-test.rabbit --tokens 32 --runs 5 --json`
4. Note your hardware (CPU model, RAM) and any env vars (`RABBIT_NO_MMAP`, `RABBIT_CACHE_SLOTS`, etc.)
5. Open a PR that adds one new row (or fills an empty one) with the measured numbers + date

Example row format:

```
| tiny-test | Ryzen 5 / 16 GB | 32 | 5 | 12.4 | 80.6 | 98% after warm | 2026-12-03 |
```

Paste the raw `rabbit bench --json` output in the PR description if you want. Keep hardware and env vars noted so comparisons stay fair.

## Example raw JSON (ref-v2, 2026-12-13)

```json
{"mode":"ref-v2","runs":5,"tokens":34,"avg_ms":2.335,"min_ms":2.030,"max_ms":2.773,"tokens_per_sec":14558.38,"cache":{"hit_delta":1360,"miss_delta":0,"insert_delta":0,"evict_delta":0,"bytes_copied_delta":0}}
```

## CI smoke

`make bench-smoke` runs a short check so the harness itself does not regress.
