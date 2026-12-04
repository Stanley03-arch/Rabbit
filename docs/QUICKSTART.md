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

Large checkpoints on network or FUSE drives often need the pread path:

```bash
export RABBIT_NO_MMAP=1
export RABBIT_CACHE_SLOTS=64
./rabbit warm --model models/your-model.rabbit --tokens 16
./rabbit chat --model models/your-model.rabbit
```

Prefer copying the `.rabbit` file to a local disk first.  
Full recipes and failure symptoms: **[WINDOWS.md](WINDOWS.md)**.

See also [BENCHMARKS.md](BENCHMARKS.md) for how to record numbers.
