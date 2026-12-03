# Rabbit

**Local MoE inference for constrained hardware.**

Rabbit is a pure-C engine that keeps dense weights in RAM and streams routed experts from disk. Target: limited-memory machines (including ~4 GB class laptops).

Inspired by the *idea* behind [Colibrì](https://github.com/JustVugg/colibri) — not a clone of its product or UI.

> **Status:** v0.4.33 — Phase A–G. Incremental ref-v2 decode in greedy + chat, fused int4 GEMV, cache-aware expert prefetch, `warm` + `bench --json`, multi-model dashboard. **Windows/WSL:** `RABBIT_NO_MMAP=1` (see `docs/WINDOWS.md`).

[![Dashboard in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Stanley03-arch/Rabbit/blob/main/notebooks/rabbit_colab_dashboard.ipynb)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![CI](https://github.com/Stanley03-arch/Rabbit/actions/workflows/ci.yml/badge.svg)](https://github.com/Stanley03-arch/Rabbit/actions/workflows/ci.yml)

**Start here:** [docs/QUICKSTART.md](docs/QUICKSTART.md) · [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/GOOD_FIRST_ISSUES.md](docs/GOOD_FIRST_ISSUES.md) · [ROADMAP.md](ROADMAP.md)

---

## Why Rabbit?

- **Low RAM first** — dense in memory, experts streamed + LRU-cached (mmap or pread).
- **Real MoE formats** — Mixtral, Qwen-style, DeepSeek shared experts, OLMoE via streaming HF converter.
- **Usable surface** — CLI (`chat` / `bench` / `warm` / `stats`), OpenAI-compatible HTTP + SSE, dark multi-model dashboard with voice.
- **Pure C core** — minimal dependencies, easy to embed or ship.

---

## Interfaces

| Interface | Description |
|-----------|-------------|
| **CLI** | `./rabbit chat --model …` (`--top-p`, `--seed`) |
| **Stats** | `./rabbit stats --model …` (JSON) |
| **Bench** | `./rabbit bench --model … [--json]` (latency + cache deltas) |
| **Warm** | `./rabbit warm --model …` (prime expert cache) |
| **HTTP API** | OpenAI-compatible + SSE streaming + `usage` |
| **Dashboard** | Dark cockpit: multi-model switcher, SSE, voice, metrics |
| **Gradio** | Simple browser chat (`tools/rabbit_ui.py`) |
| **Windows** | `rabbit.bat` menu · `start-dashboard.bat` one-click |

### OpenAI-compatible API

```bash
make && make test-model
pip install flask
python tools/rabbit_server.py --model models/tiny-test.rabbit --port 8080

curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"rabbit","messages":[{"role":"user","content":"hello"}],"max_tokens":32}'
```

### Engine dashboard

```bash
make && make test-model
pip install flask
python tools/rabbit_dashboard.py --model models/tiny-test.rabbit
# open http://127.0.0.1:7860/  — use the model dropdown to switch .rabbit files
```

---

## Build

```bash
git clone https://github.com/Stanley03-arch/Rabbit.git
cd Rabbit
make
make test-model
./rabbit chat --model models/tiny-test.rabbit --temp 0.8 --top-p 0.9 --seed 42
./rabbit stats --model models/tiny-test.rabbit
./rabbit bench --model models/ref-v2.rabbit --tokens 16 --runs 5 --json
./rabbit warm  --model models/ref-v2.rabbit --tokens 16
```

Environment knobs:
```bash
export RABBIT_MEM_BUDGET_MB=1024    # default 1536
export RABBIT_CACHE_SLOTS=32        # expert cache slots (max 64)
export RABBIT_REF_V2_CTX=64         # ref-v2 KV window (16–256; lower = less RAM)
export RABBIT_NO_MMAP=1             # pread experts when mmap/FUSE is flaky
export RABBIT_FORCE_REF_V2=1        # force faithful ref-v2 forward path
export RABBIT_FORCE_LEGACY=1        # force legacy toy forward (debug)
```

---

## Features

- Dense RAM + expert `mmap` / **pread** + LRU cache with pin/eviction stats
- Multi-head attention with per-head RoPE → dense residual → MoE
- Incremental ref-v2 decode (`RabbitRefV2Ctx` prefill/step, sliding KV)
- Group-scaled int4 (group=32) + GQA metadata in header
- **Fused int4-grouped GEMV** (dequant + dot, no row buffer)
- Expert **prefetch** of top-k + shared into cache before SwiGLU
- DeepSeek-style **shared experts** (header + forward)
- HF → `.rabbit` low-RAM **streaming** converter (Mixtral / Qwen / OLMoE / DeepSeek)
- OpenAI-compatible HTTP API with SSE + `usage`
- Dashboard: multi-model registry, SSE tok/s, voice STT/TTS
- `rabbit bench --json` / `rabbit warm` for CI and cache priming
- Structured request logging (`--request-log` / `RABBIT_REQUEST_LOG`)

---

## Convert HF MoE

```bash
pip install safetensors numpy

python tools/convert_hf_stream.py --model-dir /path/to/hf \
  --out models/m.rabbit --quant 4 --name my-moe

make stream-mixtral    # block_sparse_moe + w1/w2/w3
make stream-qwen       # mlp.experts + gate/up/down_proj
make stream-deepseek   # + shared_experts (E+S records)
```

Live public models:
```bash
pip install huggingface_hub safetensors numpy transformers
make live-moe                 # TinyBrainBot 360M → quant 4
make live-moe LIVE_QUANT=0    # f32 experts
make live-olmoe               # OLMoE-1B-7B (~14 GB HF → ~6 GB int4)
make live-olmoe LIVE_QUANT=0  # f32 experts (large disk)
```

See [docs/QUICKSTART.md](docs/QUICKSTART.md), [docs/WINDOWS.md](docs/WINDOWS.md), [docs/PHASE_D.md](docs/PHASE_D.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [ROADMAP.md](ROADMAP.md).

---

## Contributing

**PRs are very welcome.** We deliberately want high volume of small, high-quality contributions.

- Read [CONTRIBUTING.md](CONTRIBUTING.md)
- Look for issues labeled `good first issue` or `help wanted` — starter map: [docs/GOOD_FIRST_ISSUES.md](docs/GOOD_FIRST_ISSUES.md)
- Docs, tests, name-map additions, clearer error messages, and Windows polish are excellent entry points
- Keep PRs focused (one logical change)

We aim to review and merge small PRs quickly. See the [near-term contribution targets](ROADMAP.md#near-term-contribution-targets-high-impact) for the highest-impact work right now.

---

## Limitations

- Synthetic weights do not produce real language.
- Dashboard is **Rabbit’s own UI**, not Colibrì’s.
- Large real MoEs still need aggressive quant / expert limits on 4 GB hosts.
- Voice STT needs a Chromium browser and microphone permission.
- `make live-moe` needs enough free disk/RAM for the checkpoint; prefer local disk + `RABBIT_NO_MMAP=1` on FUSE.

## Security

See [SECURITY.md](SECURITY.md). The HTTP server and dashboard are intended for trusted local use.

## License

Apache-2.0
