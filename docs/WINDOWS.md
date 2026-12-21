# Large MoE models on Windows and WSL2

Use the Linux build of Rabbit in WSL2 for large checkpoints. If a network or
FUSE mount stalls on the first token, reports an `mmap` error, or raises
`SIGBUS` partway through a run, try the same checkpoint on local disk first.
Copy the source shards locally **before** conversion, or copy the finished
`.rabbit` file and its matching `.tok` together before running Rabbit.

## 1. Copy an OLMoE checkpoint and check the read path (WSL2 Bash)

Run the Bash examples from `~/Rabbit`, the checkout in your default WSL2 distribution.
Replace `/mnt/c/Model Share` with the directory holding your converted files
(`C:\Model Share` in Windows). Check that you have room for a second copy.

```bash
make
src="/mnt/c/Model Share"
mkdir -p models/local
cp -i "$src/olmoe-v2.rabbit" "$src/olmoe.tok" models/local/

export RABBIT_NO_MMAP=1
export RABBIT_CACHE_SLOTS=64
export RABBIT_MEM_BUDGET_MB=3072
./rabbit stats --model models/local/olmoe-v2.rabbit
```

Look for `"expert_mapped": false` and `"cache_slots": 64`. With
`RABBIT_NO_MMAP=1`, Rabbit keeps the file open and uses `pread` to read an
expert on a cache miss. Dense weights still occupy RAM. The 3072 MiB budget
is an example for a machine with that much memory to spare. If `over_budget`
is true, reduce the slot count and check again before starting chat.

In the same shell, try a short run with the matching tokenizer.

```bash
./rabbit warm --model models/local/olmoe-v2.rabbit --tokenizer models/local/olmoe.tok --tokens 16
./rabbit chat --model models/local/olmoe-v2.rabbit --tokenizer models/local/olmoe.tok
```

`warm` prints a `WARM` line with cache hits and misses. It can warm the OS
file cache. Each new `chat` process starts with its own expert cache.
Run `unset RABBIT_NO_MMAP RABBIT_CACHE_SLOTS RABBIT_MEM_BUDGET_MB` to restore
automatic settings in this shell.

## 2. Start the same local model from PowerShell

After the copy above, run either line from PowerShell. Each command sets the
variables inside WSL for that invocation. Single quotes keep the Linux commands
together, and `~/Rabbit` refers to the Linux checkout.

```powershell
wsl.exe --exec bash -c 'cd ~/Rabbit && RABBIT_NO_MMAP=1 RABBIT_CACHE_SLOTS=64 RABBIT_MEM_BUDGET_MB=3072 ./rabbit stats --model models/local/olmoe-v2.rabbit'
wsl.exe --exec bash -c 'cd ~/Rabbit && RABBIT_NO_MMAP=1 RABBIT_CACHE_SLOTS=64 RABBIT_MEM_BUDGET_MB=3072 ./rabbit chat --model models/local/olmoe-v2.rabbit --tokenizer models/local/olmoe.tok'
```

The Windows launchers (`rabbit.bat` and `rabbit.ps1`) expect a Windows
executable. Use `wsl.exe` for the Linux binary built by `make`.

## 3. Check a small model first (WSL2 Bash)

To separate a build problem from a storage or memory issue, generate the
reference model locally with Python 3 and NumPy. This needs no checkpoint download.

```bash
make all ref-v2
RABBIT_NO_MMAP=1 RABBIT_CACHE_SLOTS=2 ./rabbit warm --model models/ref-v2.rabbit --tokens 8
```

## Troubleshooting

| Symptom | What to check |
|---|---|
| Hang, `SIGBUS`, or I/O error on a mounted drive | Check that the copy finished and the file is unchanged. Retry from the WSL filesystem with `RABBIT_NO_MMAP=1`. |
| First token is slow, then generation speeds up | Compare two short runs on local disk. A cold file cache can also delay the first read. |
| `expert_mapped` is still true | Rebuild with `make` and set the variables in the same Linux command or shell that launches Rabbit. |
| `dense section ... exceeds memory budget` | Choose a smaller model or raise `RABBIT_MEM_BUDGET_MB` only if RAM permits. Reducing the expert cache cannot shrink the dense weights. |
| Memory pressure during chat | Lower `RABBIT_CACHE_SLOTS` (1–64). For ref-v2, try `RABBIT_REF_V2_CTX=64` to shorten the KV window (16–256). |
