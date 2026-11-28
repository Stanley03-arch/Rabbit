#!/usr/bin/env python3
"""Shared JSONL request log helper for Rabbit HTTP surfaces."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional


def estimate_tokens(text: str) -> int:
    return max(1, len((text or "").split()))


def append_request_log(path: Optional[Path], record: Dict[str, Any]) -> None:
    """Append one JSON object per line. No-op when path is None."""
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if "ts" not in record:
            record = dict(record)
            record["ts"] = int(time.time())
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as e:
        print(f"request-log write failed: {e}", flush=True)


def resolve_request_log(cli_value: Optional[str] = None) -> Optional[Path]:
    raw = cli_value if cli_value is not None else os.environ.get("RABBIT_REQUEST_LOG")
    if not raw:
        return None
    return Path(raw)
