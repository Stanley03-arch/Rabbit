#!/usr/bin/env python3
"""Rabbit OpenAI-compatible API — loads gzip payload from chunked base64 parts."""
from __future__ import annotations
import base64, gzip, pathlib, sys
_dir = pathlib.Path(__file__).resolve().parent
parts = []
i = 0
while True:
    p = _dir / f"_srv_b64_{i}.txt"
    if not p.is_file():
        break
    parts.append(p.read_text().strip())
    i += 1
if not parts:
    sys.stderr.write("missing _srv_b64_*.txt payload chunks\n")
    sys.stderr.write("Restore with: git checkout 2f4dded -- tools/rabbit_server.py\n")
    sys.exit(1)
_code = gzip.decompress(base64.b64decode("".join(parts).encode("ascii")))
exec(compile(_code, str(pathlib.Path(__file__).resolve()), "exec"), globals())
