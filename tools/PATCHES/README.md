# Emergency restore + request-log patches

`tools/rabbit_server.py` and `tools/rabbit_dashboard.py` were briefly overwritten during an automated push.

## Restore (run locally)

```bash
git fetch origin
git checkout 2f4dded -- tools/rabbit_server.py tools/rabbit_dashboard.py

# Optional: apply Phase G request-log hooks
patch -p0 < tools/PATCHES/server_request_log.patch
patch -p0 < tools/PATCHES/dash_request_log.patch

# Helper module already on main:
#   tools/request_log.py
#   docs/REQUEST_LOG.md
```

Then:

```bash
export RABBIT_REQUEST_LOG=/tmp/rabbit-requests.jsonl
python tools/rabbit_server.py --model models/tiny-test.rabbit --request-log /tmp/rabbit-requests.jsonl
```
