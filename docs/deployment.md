# Deployment Guide

This guide covers deploying ARCJet on Linux hosts with Intel Arc Xe GPUs (workstations, mini-PCs, home servers, and Intel Arc NAS appliances) using Docker Compose.

---

## 1. Prerequisites

1. **Linux kernel & Intel GPU driver:**
   - Verify `/dev/dri/renderD128` and `/dev/dri/card0` exist on the host.
   - Linux `6.12+` with the `xe` kernel driver is recommended for Arrow Lake / Battlemage; `i915` is also supported.
2. **Host GPU group IDs:**
   ```bash
   getent group render video
   ```
   Note the numeric GIDs (commonly `105` for `render` and `44` for `video`) and set `RENDER_GID` and `VIDEO_GID` in `deploy/.env`.
3. **NVMe SSD storage:**
   - Place `.arcjet` model packs, `.arcjet-engram` tables, and the `/kvcache` persistent SSD prefix cache on fast NVMe/SSD storage.
   - ARCJet refuses to stream Engram tables or write `/kvcache` blocks to rotational HDDs (`queue/rotational == 1`) or container `/overlay` mounts.
4. **Target `ocloc` GPU architecture:**
   - Find your Intel GPU device identifier (for example `arl-h` for Arrow Lake-P Arc Pro 130T/140T, `bmg-g21` for Battlemage, `mtl-h` for Meteor Lake, `dg2-g10` / `dg2-g11` for Alchemist).

---

## 2. Build the Production Container

```bash
docker build \
  -f docker/Dockerfile.prod \
  --build-arg ARCJET_OCLOC_DEVICE=arl-h \
  -t arcjet-prod:latest .
```

The multi-stage image installs only the minimal Level Zero runtime (`libze1`, `libze-intel-gpu1`), `libwebp7`, and the FFmpeg shared libraries used exclusively by the isolated `arcjet-video-decode` helper—no oneAPI, SYCL, MKL, or Python runtime bloat.

---

## 3. Configure `deploy/.env`

```bash
cp deploy/.env.example deploy/.env
```

Key settings in `deploy/.env`:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `ARCJET_BIND_HOST` | `127.0.0.1` | Host interface to bind port `8089`. Change to `0.0.0.0` or your LAN/VPN IP only when remote clients need access. |
| `ARCJET_ADMIN_TOKEN` | *(empty)* | Shared secret required on `/admin/model` and `/admin/index-workspace` via `Authorization: Bearer <token>` or `X-Admin-Token: <token>`. When empty, `/admin/*` accepts loopback only. |
| `ARCJET_CORS_ORIGIN` | `*` | `Access-Control-Allow-Origin` value for `/v1/*` and `/health` (`none`/`off` disables CORS; `/admin/*` never sends CORS headers). |
| `RENDER_GID` / `VIDEO_GID` | `105` / `44` | Host group IDs for `/dev/dri/renderD128` and `/dev/dri/card0`. |
| `ARCJET_MODELS_DIR` | `./models` | Host directory mounted read-only at `/models`. |
| `ARCJET_KVCACHE_DIR` | `./kvcache` | Host NVMe/SSD directory mounted read-write at `/kvcache` (50 GB default cap, stops writing below 25 GB free). |
| `ARCJET_MODEL` | *(empty)* | Explicit container path to a `.arcjet` file (e.g. `/models/qwen4-35b-a3b.arcjet`). Overrides `ARCJET_QUANT`. |
| `ARCJET_ENGRAM` | *(empty)* | Explicit container path to `.arcjet-engram` (optional if colocated). |
| `ARCJET_QUANT` | `ud-iq4-xs` | Preset selector used when `ARCJET_MODEL` is empty (see `deploy/entrypoint.sh`). |
| `ARCJET_CTX_LEN` | `32768` | Default context window (`32768`, `200000`, `524288`, etc.). |
| `ARCJET_KV_POOL_ROWS` | `819200` | Total `Q8g32` KV pool rows shared across up to 8 resident conversation slots (auto-grows if `ARCJET_CTX_LEN` exceeds `819200`). |
| `ARCJET_MEM_LIMIT` | `40g` | Container memory ceiling. Adjust to leave `>= 6–12 GiB` free for the host OS and other services. |
| `ARCJET_MTP_K` | `3` | Speculative draft depth (`3` is recommended; `0` disables MTP). |
| `ARCJET_ENGRAM_MODE` | `direct` | `direct` streams Engram rows via `O_DIRECT`/`io_uring` from NVMe (lowest RAM); `pin` pins the table in RAM. |

---

## 4. Launch & Verify

```bash
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d
```

Wait for warmup to complete (Docker's healthcheck polls `http://127.0.0.1:8089/health` until it transitions from `503 warming_up` to `200 ready`):

```bash
docker compose -f deploy/docker-compose.yml ps
curl -s http://127.0.0.1:8089/health | python3 -m json.tool
```

### Container Security & `io_uring`

`deploy/docker-compose.yml` does **not** use `--privileged`. Instead, it mounts `deploy/seccomp-iouring.json`, which allows only `io_uring_setup`, `io_uring_enter`, and `io_uring_register` on top of Docker's default unprivileged seccomp profile, while mounting `/models` read-only and `/tmp` as `noexec,nosuid`.

---

## 5. Multi-Model Switching (Optional)

To switch between multiple `.arcjet` packs without restarting the container:

1. Set `ARCJET_MODEL_ALIASES` in `deploy/.env`:
   ```env
   ARCJET_MODEL_ALIASES=Qwen4-35B-A3B-Q6=/models/arcjet-ud-q6-k/qwen4-35b-a3b-ud-q6-k.arcjet
   ```
2. Switch either automatically by naming the alias in `/v1/chat/completions` / `/v1/messages`, or explicitly via `/admin/model`:
   ```bash
   curl -X POST http://127.0.0.1:8089/admin/model \
     -H "Content-Type: application/json" \
     -H "Authorization: Bearer ${ARCJET_ADMIN_TOKEN}" \
     -d '{"model":"Qwen4-35B-A3B-Q6"}'
   ```

---

## 6. Operational Tips (Shared Hosts & NAS)

- **Single-GPU lock:** When running offline benchmarks or secondary GPU containers on a single-iGPU host, wrap GPU jobs with `flock -x /tmp/arcjet-gpu.lock` so workloads never contend for unified GPU memory.
- **CPU pinning on hybrid Intel CPUs:** Leave Docker's `cpuset` unset so ARCJet's sysfs topology discovery pins worker threads to L3-ring cores and automatically excludes off-ring SoC LPE cores.
- **Graceful shutdown:** Keep `stop_grace_period: 30s` (already configured in `deploy/docker-compose.yml`) so deferred large SSD prefix checkpoints finish writing cleanly before the container exits.
- **Vision & Video tuning:** Video decoding is enabled automatically when `arcjet-video-decode` is present; tune limits via `ARCJET_VIDEO_FPS`, `ARCJET_VIDEO_MAX_FRAMES`, `ARCJET_VIDEO_MAX_BYTES`, and `ARCJET_VIDEO_TIMEOUT_S` in `deploy/.env`.
