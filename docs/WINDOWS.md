# Windows notes — large models, mmap, and pread

Rabbit's expert path prefers `mmap` for speed. On Windows (and on flaky
FUSE/network mounts under WSL), full-file mapping of multi-GB `.rabbit`
files can fail or later raise I/O errors.

## Recommended settings

```bat
set RABBIT_NO_MMAP=1
set RABBIT_CACHE_SLOTS=64
rabbit.exe chat --model models\olmoe-v2.rabbit --tokenizer models\olmoe.tok
```

Or PowerShell:

```powershell
$env:RABBIT_NO_MMAP = "1"
$env:RABBIT_CACHE_SLOTS = "64"
.\rabbit.exe chat --model models\olmoe-v2.rabbit --tokenizer models\olmoe.tok
```

## What `RABBIT_NO_MMAP=1` does

- Skips `mmap` of the model file.
- Keeps an open file descriptor and loads experts with **`pread`** into the
  expert cache on miss (see v0.4.24).
- Shared-expert pinning still works.

## Practical recipes for large MoE (WSL2)

### OLMoE-1B-7B style (int4, ~6 GB)

```bat
REM Copy model to local disk first (important)
copy \\network\share\olmoe-int4.rabbit C:\Models\

set RABBIT_NO_MMAP=1
set RABBIT_CACHE_SLOTS=64
set RABBIT_REF_V2_CTX=64
set RABBIT_MEM_BUDGET_MB=2048

rabbit.exe warm  --model C:\Models\olmoe-int4.rabbit --tokens 16
rabbit.exe chat  --model C:\Models\olmoe-int4.rabbit --temp 0.7
rabbit.exe bench --model C:\Models\olmoe-int4.rabbit --tokens 32 --runs 3 --json
```

### Tiny / constrained 4 GB laptop

```bat
set RABBIT_NO_MMAP=1
set RABBIT_CACHE_SLOTS=24
set RABBIT_REF_V2_CTX=32
set RABBIT_MEM_BUDGET_MB=1024

rabbit.exe warm --model models\tiny-test.rabbit --tokens 8
rabbit.exe chat --model models\tiny-test.rabbit
```

### PowerShell one-liner (WSL-friendly)

```powershell
$env:RABBIT_NO_MMAP="1"; $env:RABBIT_CACHE_SLOTS="64"; .\rabbit.exe warm --model models\olmoe.rabbit --tokens 16; .\rabbit.exe chat --model models\olmoe.rabbit
```

## WSL / network drives

1. Prefer copying the `.rabbit` file to a local NTFS or ext4 path (`/tmp`,
   `C:\Models\...`) before chat.
2. If you must keep the file on a network share, always set `RABBIT_NO_MMAP=1`.
3. Warm the cache once so subsequent tokens hit RAM:

```bat
set RABBIT_NO_MMAP=1
rabbit.exe warm --model models\olmoe-v2.rabbit --tokens 16
rabbit.exe chat --model models\olmoe-v2.rabbit
```

## What "flaky mmap" looks like

| Symptom | What is happening | Fix |
|---------|-------------------|-----|
| Hang on first token, then SIGBUS / crash | mmap of large file on FUSE/network failed mid-page | `RABBIT_NO_MMAP=1` + copy to local disk |
| Extremely slow first 5–10 tokens, then normal | Cold expert cache + slow network reads | Run `rabbit warm` once |
| Instant crash or `mmap` error on load | Large model on network/FUSE drive | `RABBIT_NO_MMAP=1` + copy to local disk |
| High RAM use / OOM on 4 GB machine | Too many cache slots + large KV | Lower `RABBIT_CACHE_SLOTS` and `RABBIT_REF_V2_CTX` |
| `rabbit.bat` fails to find binary | Not built yet | Run `make` under WSL or rebuild |

## Build

Use the included `rabbit.bat` / `rabbit.ps1` helpers, or build under WSL with
the normal `Makefile` (`make`). The pread path is POSIX (`pread`); on native
Win32 without WSL, map or copy experts through the C runtime read path as
needed — WSL is the supported large-model path today.

## Related env vars

| Variable | Purpose |
|----------|---------|
| `RABBIT_NO_MMAP=1` | Expert load via pread + cache |
| `RABBIT_CACHE_SLOTS=N` | Expert cache capacity (max 64) |
| `RABBIT_REF_V2_CTX=N` | KV window (16–256) for low-RAM decode |
| `RABBIT_MEM_BUDGET_MB` | Dense + cache budget |
