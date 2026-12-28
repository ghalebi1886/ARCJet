# Client Integration Guide

`arcjet-server` exposes OpenAI-compatible and Anthropic Messages-compatible endpoints on port `8089` (default `http://127.0.0.1:8089`).

---

## 1. OpenAI-Compatible Clients

- **Base URL:** `http://<your-host>:8089/v1`
- **Model ID:** `Qwen4-35B-A3B` (or any alias configured in `ARCJET_MODEL_ALIASES`)
- **API Key:** Any placeholder string if no upstream auth proxy is configured (e.g. `arcjet-local`)

### Python (`openai` SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8089/v1", api_key="arcjet-local")

resp = client.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "Explain why USM_Device beats USM_Host on Intel Arc."}],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

### Per-Request Context Cap Suffixes

Clients can request a specific context cap using a `:Nk` suffix on the model name (up to the server's configured `ARCJET_CTX_LEN`), for example:

- `Qwen4-35B-A3B:64k`
- `Qwen4-35B-A3B:200k`
- `Qwen4-35B-A3B:500k`

---

## 2. Claude Code & Anthropic Messages Clients

ARCJet implements `/v1/messages` and `/v1/messages/count_tokens`, including streaming SSE events, tool use, thinking blocks, prompt caching telemetry, and prefill keepalive pings (`event: ping`).

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8089"
export ANTHROPIC_API_KEY="arcjet-local"
export ANTHROPIC_MODEL="Qwen4-35B-A3B"
```

---

## 3. Open WebUI

See [deploy/open-webui-config.md](../deploy/open-webui-config.md) for step-by-step setup (add `http://<your-host>:8089/v1` as an OpenAI-compatible connection and disable unnecessary title/tag auto-generation if you want the GPU dedicated to chat).

---

## 4. Vision & Video Requests

ARCJet accepts inline base64 `data:` URLs for images (`image/png`, `image/jpeg`, `image/webp`) and videos (`video/mp4`, `video/quicktime`, `video/webm`, `video/x-matroska`). Remote `http://`, `https://`, and `file://` media URLs are rejected by design to prevent SSRF.

### Local Video Helper CLI / Drag-and-Drop Web Page

The repo includes a zero-dependency Python helper (`scripts/arcjet-video-try.py`):

```bash
# Ask about a video clip from your terminal (streams live)
python3 scripts/arcjet-video-try.py clip.mp4 "Summarize what happens in this clip" \
  --url http://127.0.0.1:8089

# Launch a localhost drag-and-drop browser UI at http://127.0.0.1:8091
python3 scripts/arcjet-video-try.py --web --port 8091 --url http://127.0.0.1:8089
```

---

## 5. Model Switching & Admin Endpoints

- `GET /v1/models` — lists the active model and any aliases from `ARCJET_MODEL_ALIASES`.
- `GET /admin/model` — returns active model status and swap telemetry.
- `POST /admin/model` — drains in-flight requests and swaps active weights in place (`{"model": "<name>"}`).
- `POST /admin/index-workspace` — indexes a local workspace directory (within `ARCJET_WORKSPACE_ROOT`) into the suffix-matching ring for higher speculative draft acceptance on repo edits.

> **Security note:** `/admin/*` endpoints accept loopback connections only when `ARCJET_ADMIN_TOKEN` is unset. When `ARCJET_ADMIN_TOKEN` is set, include `-H "Authorization: Bearer <token>"` (or `-H "X-Admin-Token: <token>"`) on every `/admin/*` call.
