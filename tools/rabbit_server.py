#!/usr/bin/env python3
"""Rabbit OpenAI-compatible HTTP API
Self-contained: embedded gzip payload (auto-extracted on first import/run).
"""
from __future__ import annotations

def _bootstrap():
    import base64, gzip, sys
    _B64 = (
    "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"
    )
    _code = gzip.decompress(base64.b64decode(_B64.encode("ascii")))
    g = globals()
    exec(compile(_code, __file__, "exec"), g)
    if "main" in g and __name__ == "__main__":
        g["main"]()

if __name__ == "__main__":
    _bootstrap()
else:
    _bootstrap()
