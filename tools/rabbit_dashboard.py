#!/usr/bin/env python3
"""Bootstrap: loads gzip+base64 payload _rabbit_dashboard.py.gz.b64."""
from __future__ import annotations
import base64, gzip, pathlib, sys
_payload = pathlib.Path(__file__).with_name("_rabbit_dashboard.py.gz.b64")
if not _payload.is_file():
    sys.stderr.write(f"missing payload: {_payload}\n")
    sys.exit(1)
_code = gzip.decompress(base64.b64decode(_payload.read_text().encode("ascii")))
exec(compile(_code, str(pathlib.Path(__file__).resolve()), "exec"), globals())
