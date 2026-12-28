# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in ARCJet, please **do not open a public GitHub issue** with exploit details.

Instead, report it privately via **GitHub Security Advisories** ("Report a vulnerability" under the **Security** tab of this repository) and include:

1. A description of the vulnerability and affected component (`arcjet-server`, `arcjet-video-decode`, `arcjet-pack`, kernels, or container config).
2. Minimal reproduction steps or proof-of-concept payload.
3. Any suggested mitigation or patch.

We aim to acknowledge reports within 7 days and coordinate disclosure once a fix is verified.

---

## Security Architecture & Deployment Defaults

ARCJet is designed primarily for **local workstation, homelab, and trusted LAN deployments**. Review these built-in safeguards before exposing `arcjet-server` beyond localhost:

1. **Loopback binding by default:** `deploy/docker-compose.yml` binds `${ARCJET_BIND_HOST:-127.0.0.1}:8089:8089`. Set `ARCJET_BIND_HOST=0.0.0.0` (or a specific LAN/VPN interface IP) only when you intentionally want remote access, and put TLS + authentication in front of it on untrusted networks.
2. **Admin endpoints (`/admin/model`, `/admin/index-workspace`):**
   - When `ARCJET_ADMIN_TOKEN` is unset, `/admin/*` only accepts requests from loopback (`127.0.0.1` / `::1`) unless `ARCJET_ALLOW_REMOTE_ADMIN=1` is explicitly enabled.
   - When `ARCJET_ADMIN_TOKEN` is set, **every** request to `/admin/*` (including loopback) must present a matching token via `Authorization: Bearer <token>` or `X-Admin-Token: <token>` (compared in constant time).
   - CORS headers (`Access-Control-Allow-Origin`) are **disabled on all `/admin/*` responses** (including `OPTIONS` preflight) to block cross-origin browser attacks.
   - `/admin/index-workspace` rejects path traversal (`..`), symlinks, system roots (`/etc`, `/proc`, `/sys`, `/dev`, `/root`, `/boot`, `/var/run`, `/run`), and paths outside `ARCJET_WORKSPACE_ROOT` (or the working directory).
3. **Configurable CORS on inference routes:** `/v1/*` and `/health` honor `ARCJET_CORS_ORIGIN` (default `*`, or set to an explicit origin or `none`/`off` to disable CORS headers).
4. **Media & URL safety (no SSRF):**
   - `arcjet-server` never fetches arbitrary remote `http://`, `https://`, or `file://` URLs from image/video payloads; only inline `data:` URLs are decoded, with strict byte, frame, pixel, and work-budget caps.
   - Video decoding runs inside a separate child binary (`arcjet-video-decode`) connected over pipes / `memfd`, using Landlock filesystem sandboxing (on supported Linux kernels), `RLIMIT_AS`/`RLIMIT_CPU` limits, a hard per-video timeout, and zero FFmpeg linkage inside `arcjet-server`.
5. **Minimal container privileges:** `deploy/docker-compose.yml` runs without `--privileged`, using a tailored seccomp profile (`deploy/seccomp-iouring.json`) that allows `io_uring` syscalls on top of Docker's default unprivileged profile, plus a read-only `/models` mount and `noexec,nosuid` `/tmp` tmpfs.
6. **Memory & storage safety:**
   - Binary readers (`gguf_reader`, `format_io`, `safetensors_reader`, `ajdump`) enforce bounds and overflow-checked offset arithmetic.
   - HTTP connections enforce read/send timeouts, request-size caps, and a `128`-connection ceiling.
   - GPU/RAM allocations preserve host memory headroom (`>= 6 GiB` default), and the SSD prefix cache refuses container `/overlay` mounts and rotational HDDs (`ROTA=1`).
