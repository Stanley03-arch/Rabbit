# Request log (JSONL)

Optional structured log of completed HTTP / dashboard generations.

## Enable

```bash
# OpenAI-compatible server
python tools/rabbit_server.py --model models/tiny-test.rabbit \
  --request-log /tmp/rabbit-requests.jsonl

# Dashboard
python tools/rabbit_dashboard.py --model models/tiny-test.rabbit \
  --request-log /tmp/rabbit-requests.jsonl

# Or environment variable (either tool)
export RABBIT_REQUEST_LOG=/tmp/rabbit-requests.jsonl
```

## Format

One JSON object per line. Typical fields:

| Field | Meaning |
|-------|---------|
| `ts` | Unix timestamp |
| `endpoint` | Path (`/v1/chat/completions`, `/api/chat/stream`, …) |
| `stream` | Whether the request used SSE |
| `id` | Completion id when available |
| `model` | Requested / active model id or filename |
| `prompt_tokens` | Estimated prompt tokens (whitespace split) |
| `completion_tokens` | Estimated completion tokens |
| `total_tokens` | Sum of the above |
| `duration_ms` | Wall time for the generation |
| `tps` | completion_tokens / seconds |
| `cache_hits` / `cache_misses` | Dashboard stream path when available |
| `ok` | Success flag |
| `error` | Present on failure |

Token counts are estimates (same heuristic as OpenAI `usage` on the server) unless the engine later exposes exact counts.

## Notes

- Logging is append-only and best-effort; failures to write never break responses.
- Disable by omitting the flag and env var (zero overhead).
