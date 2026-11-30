#!/usr/bin/env python3
"""Negative-path tests for tools/convert_hf_stream.py error messages."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONV = ROOT / "tools" / "convert_hf_stream.py"


def _run(model_dir: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(CONV),
            "--model-dir",
            str(model_dir),
            "--out",
            str(out),
            "--quant",
            "4",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def test_missing_dir() -> None:
    with tempfile.TemporaryDirectory() as td:
        missing = Path(td) / "does-not-exist"
        out = Path(td) / "out.rabbit"
        r = _run(missing, out)
        assert r.returncode != 0
        combined = (r.stdout or "") + (r.stderr or "")
        assert "does not exist" in combined.lower() or "No config.json" in combined


def test_missing_config() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        out = d / "out.rabbit"
        r = _run(d, out)
        assert r.returncode != 0
        combined = (r.stdout or "") + (r.stderr or "")
        assert "config.json" in combined.lower()


def test_missing_expert_count() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "config.json").write_text(
            json.dumps(
                {
                    "hidden_size": 64,
                    "num_hidden_layers": 2,
                    "vocab_size": 128,
                    "num_attention_heads": 4,
                }
            )
        )
        # empty safetensors not required — should fail on expert count first
        out = d / "out.rabbit"
        r = _run(d, out)
        assert r.returncode != 0
        combined = (r.stdout or "") + (r.stderr or "")
        assert (
            "num_local_experts" in combined
            or "num_experts" in combined
            or "n_routed_experts" in combined
            or "expert count" in combined.lower()
        )


def main() -> int:
    test_missing_dir()
    test_missing_config()
    test_missing_expert_count()
    print("test_convert_errors: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
