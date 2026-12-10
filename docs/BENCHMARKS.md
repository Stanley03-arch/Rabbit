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

## Baseline table

| Model | Hardware note | Tokens | Runs | Avg latency (ms) | Tok/s | Cache hit rate / notes | Date |
|-------|---------------|--------|------|------------------|-------|------------------------|------|
| tiny-test / ref-v2 micro | CI / typical laptop | 32 | 5 | — | — | — | — |
| ref-v2 micro | Apple M1 Pro / 16 GB, macOS 26.6.2, arm64 | 32 requested (34 incl. prompt) | 5 | 1.201 | 28,319.17 | 1,360 hits, 0 misses during timed decode | 2026-12-10 |
| TinyBrainBot 360M int4 | ~8–16 GB RAM laptop | 32 | 5 | — | — | often >95% after warm | — |
| OLMoE-1B-7B int4 | 16 GB+ recommended | 16–32 | 3–5 | — | — | use `RABBIT_NO_MMAP=1` + warm | — |

**This table is intentionally incomplete.** Filling real numbers is one of the highest-value contributions right now.

The Apple M1 Pro row used commit `7c68fbe`, Apple Clang 21.0.0 and default
Rabbit environment settings. Build with `make`, generate the model with
`make ref-v2` (requires NumPy), then run:

```bash
./rabbit warm --model models/ref-v2.rabbit --tokens 16
./rabbit bench --model models/ref-v2.rabbit --tokens 32 --runs 5 --json
```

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

## CI smoke

`make bench-smoke` runs a short check so the harness itself does not regress.
