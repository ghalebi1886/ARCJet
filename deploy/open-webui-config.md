# Connecting Open WebUI to ARCJet (`Qwen4-35B-A3B`)

> **Note:** This guide is **ready-to-paste**. Never modify live Open WebUI containers or databases automatically.

## 1. Add OpenAI-Compatible Connection in Open WebUI

1. Open Open WebUI → **Admin Panel** → **Settings** → **Connections**.
2. Under **OpenAI API**, click **+** (Add Connection) and enter:
   - **URL:**
     - If Open WebUI runs in host network mode or on another machine:
       `http://127.0.0.1:8089/v1` (or `http://<your-host-ip>:8089/v1` on a trusted LAN)
     - If Open WebUI runs on the same Docker host with bridge networking:
       `http://host.docker.internal:8089/v1` (or `http://arcjet:8089/v1` if sharing a Docker network)
   - **API Key:** `sk-arcjet-local` (ARCJet does not require a secret key on LAN; any non-empty placeholder satisfies Open WebUI).
   - **Model IDs:** Leave blank to auto-discover `Qwen4-35B-A3B` from `GET /v1/models`, or explicitly add `Qwen4-35B-A3B`. If the server has extra named models (`ARCJET_MODEL_ALIASES`, see `docs/clients.md`), they all appear in the same drop-down.
3. Click **Verify Connection** (should return green) and **Save**.

## 2. Recommended Model Parameters & `<think>` Reasoning Display

- **Temperature:** `1.0` (or `0.6`–`0.7` for coding; `0.0` for deterministic output)
- **Top P:** `0.95`
- **Top K:** `20`
- **Reasoning (`<think>`):**
  - By default (`ARCJET_SPLIT_THINKING=1`), `arcjet-server` splits `<think>...</think>` into OpenAI's `reasoning_content` delta field so Open WebUI renders a collapsible **Thought for ...** block cleanly.
  - If your Open WebUI version expects inline `<think>` tags instead, set `ARCJET_SPLIT_THINKING=0` in `deploy/.env` and restart the container.

## 3. Quick Verification (`curl`)

```bash
curl -fsS http://127.0.0.1:8089/health
curl -fsS http://127.0.0.1:8089/v1/models
```
