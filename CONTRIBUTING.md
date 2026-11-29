# Contributing to Rabbit

Thank you. Rabbit aims for a high volume of small, focused, high-quality PRs.

## Setup

```bash
git clone https://github.com/Stanley03-arch/Rabbit.git
cd Rabbit
make
make test-model
./rabbit chat --model models/tiny-test.rabbit
```

Python tools:

```bash
pip install numpy safetensors flask
python tools/rabbit_server.py --model models/tiny-test.rabbit
python tools/rabbit_dashboard.py --model models/tiny-test.rabbit
```

Full check before a PR:

```bash
make check
```

## Guidelines

- **C:** C11, clear control flow, low-RAM first. Prefer helpers in `src/utils.c`.
- **Commits:** Small, focused, imperative messages.
- **PRs:** One logical change. Fill the template. Describe what you tested.
- Prefer many small PRs over one large one.

## Labels

| Label | Meaning |
|-------|---------|
| `good first issue` | Small, low-risk, ideal first contribution |
| `help wanted` | We want community help |
| `docs` | Documentation |
| `tests` | Tests / CI / parity |
| `bug` | Something broken |
| `enhancement` | New capability |
| `model-support` | New HF name maps / families |
| `windows` | Windows / WSL |
| `observability` | Bench, metrics, request logs |

Comment "I'd like to take this" on issues you want to work on.

## High-value areas right now

These areas give the most impact with the least risk:

1. **Benchmarks** — Fill [docs/BENCHMARKS.md](docs/BENCHMARKS.md) with real `rabbit bench --json` numbers
2. **Micro documentation PRs** — clearer error messages, better help text, Windows examples
3. **Extra offline stream tests** — edge cases for Mixtral / Qwen / DeepSeek converters
4. **HF expert-name coverage** (`tools/rabbit_name_maps.py`) — more MoE families
5. **Request-log expansion** — stream endpoints + cache deltas (Phase G)
6. **Windows / WSL polish** — especially large-model paths with `RABBIT_NO_MMAP=1`

## Good first contributions

- Add a missing note to QUICKSTART or WINDOWS.md
- Improve an error message in the converter or CLI
- Add a small test case under `tests/`
- Document a new environment variable
- Expand the baseline table in BENCHMARKS.md

We review and merge small, well-scoped PRs quickly.

## License

Contributions are licensed under Apache-2.0.
