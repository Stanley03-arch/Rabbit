# Quick start

## 1. Build

```bash
git clone https://github.com/Stanley03-arch/Rabbit.git
cd Rabbit
make
make test-model
```

## 2. Chat (synthetic / micro model)

```bash
./rabbit chat --model models/tiny-test.rabbit --temp 0.8 --top-p 0.9 --seed 42
```

## 3. Stats & bench

```bash
./rabbit stats --model models/tiny-test.rabbit
./rabbit bench --model models/tiny-test.rabbit --tokens 16 --runs 3 --json
./rabbit warm  --model models/tiny-test.rabbit --tokens 16
```

To try cache warm-up with the synthetic v2 reference model, install NumPy for `python3`, then run:

```bash
make ref-v2
./rabbit warm --model models/ref-v2.rabbit --tokens 16
```

## 4. Dashboard (optional)

```bash
pip install flask
python tools/rabbit_dashboard.py --model models/tiny-test.rabbit
# open http://127.0.0.1:7860/
```

## 5. Real MoE (optional, needs disk + RAM)

```bash
pip install huggingface_hub safetensors numpy transformers
make live-moe          # TinyBrainBot 360M → int4
# or
make live-olmoe        # OLMoE-1B-7B (larger)
```

### Windows / WSL (large models)

For a large checkpoint on a network or FUSE mount, start with a local copy.
The [WSL2 Bash and PowerShell examples](WINDOWS.md) show how to run it with
`RABBIT_NO_MMAP=1` and verify the read path with `rabbit stats`.

See also [BENCHMARKS.md](BENCHMARKS.md) for how to record numbers.
