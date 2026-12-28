# ARCJet

**A from-scratch C++20 inference engine for Intel Arc Xe GPUs (oneAPI Level Zero + AOT OpenCL C) built for `Qwen4-35B-A3B`.**

ARCJet talks directly to Intel Arc hardware through **oneAPI Level Zero (`libze`)** and **ahead-of-time compiled OpenCL C (`ocloc`)** kernels—with zero PyTorch, zero SYCL/oneAPI toolkit bloat, and zero runtime kernel JIT overhead. On an Intel Core Ultra 7 255H + Arc Pro 140T iGPU with 64 GB unified LPDDR5X (`93.8 GB/s` raw RAM ceiling), ARCJet v4.1 serves `Qwen4-35B-A3B` at **38–61 tok/s solo**, **53–56 tok/s across 4–9 concurrent agents**, and **565–655 tok/s prompt processing**, with up to **512K context**, **image + video understanding**, **persistent NVMe prefix caching**, and native **OpenAI + Anthropic Messages APIs**.

---

## Measured Performance (`v4.1`)

All numbers below were measured directly on **Intel Core Ultra 7 255H + Arc Pro 140T (`arl-h`) / 64 GB LPDDR5X** (`93.8 GB/s` STREAM ceiling, Linux 6.18.15 `xe`, NEO 26.44, IGC 2.43.10) running a single-quant `21.31 GB` (`19.82 GiB` USM) `.arcjet` pack (`6.50-bpw W6_XE` dense projections + `4.50-bpw` scale-word ZP `W4_XE` routed MoE + `Q8g32` KV cache + `K=3` speculative decoding):

| Workload | ARCJet v4.1 (Measured) | Notes |
| :--- | :--- | :--- |
| **Cold prompt reading (`~2.2K` live / `512–16K` lab)** | **565 tok/s** live / **611–655 tok/s** lab | `645` @ 512, `655` @ 2K, `622` @ 8K, `611` @ 16K |
| **Solo chat (`<think>`)** | **38.0 tok/s** (`58.6 ms/step`) | `[37.1–38.8]` |
| **Solo coding (C++ / Python)** | **37.7 tok/s** (`56.5 ms/step`) | `[37.1–38.3]` |
| **Solo code diffs / edits** | **61.2 tok/s** (`TTFT 1.00 s`) | `[55.1–67.3]` |
| **Solo JSON tool calls** | **45.0 tok/s** (`60.1 ms/step`) | `[44.7–45.2]` |
| **4 concurrent agents (`B=4`, 8.5K shared prefix)** | **581.0 tok/s** prefill · **8.18 s** TTFT p50 · **53.1 / 44.8 tok/s** decode/wall | `p95` TTFT `16.14 s` |
| **9 concurrent agents (`B=9`, 2.9K cold prompts)** | **522.0 tok/s** prefill · **34.75 s** TTFT p50 · **56.3 / 40.4 tok/s** decode/wall | Peak prefill `573 tok/s` |
| **190K cached context decode** | **45.5 tok/s** (`190,785` cached tokens) | Full 30-case tool & anti-loop gate: `0` loops, `100%` `<think>` closure |
| **Quality vs 8-bit `W8_XE` FP16-KV teacher** | **0.03899 nats KLD** · **98.16%** confident top-1 (`3,417/3,481`) | `0` NaN/Inf across `8×4096` + `72` long prompts |
| **AOT GPU kernel audit (`ocloc -device arl-h`)** | **633 kernels · 0 GRF register spills** | `32` compiled `*_arl-h.bin` modules |

See [docs/benchmarks.md](docs/benchmarks.md) for the full `v1.8 -> v4.1` version progression and the list of optimizations tested on hardware and honestly rejected.

---

## Key Features

- **Native Intel Arc Xe Backend (No SYCL / oneAPI Bloat):**
  - Direct Level Zero (`libze`) runtime with `USM_Device` arenas (`<= 2 GiB` each to avoid i915/xe limits), pre-recorded **Mutable Command Lists** (`0.76 µs/dispatch`), and **zero steady-state heap/USM allocations** during decode.
  - Ahead-of-time compiled OpenCL C (`ocloc`) kernels using `SG=8` coalesced `intel_sub_group_block_read`, XMX `dpas` shared-activation prefill tiles (`W4_XE`, `W6_XE`, `FP16` MoE router, 8-head QSA attention), and strict `0` GRF register spill discipline.
  - Parameterized target device via `-DARCJET_OCLOC_DEVICE=<target>` (default `arl-h` for Arrow Lake-P Arc Pro 130T/140T; override for other Intel Arc GPUs).
- **Full `Qwen4-35B-A3B` Architecture Support:**
  - Interleaved 30 **Gated DeltaNet** recurrent layers + 10 **Qwen Sparse Attention (QSA)** layers with **QSA Indexer**, 4-stream **Hyper-Connection** residuals, 256-expert routed MoE (top-8) + shared expert, and sparse 20B **Engram (PLE)** n-gram table with async NVMe `O_DIRECT`/`io_uring` prefetch or RAM pinning.
  - Native `.arcjet` offline packer (`arcjet-pack`) supporting **single-quant FP8/BF16 safetensors** (`W6_XE` dense + `W4_XE` scale-word ZP MoE + `FP16_XE` routers) and **GGUF format-preserving packs** (`IQ4_XS`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`).
- **Exact Speculative Decoding & Multi-Agent Concurrency:**
  - `K=3` **MTP Head (`blk.40`)** + 3-stage N-gram cascade + **Two-Level Screened LM Head** + snapshot-free **TreeWY / Block Verification** (`TV == 0.0` exact distribution preservation) + optional `CodeMTP` / `DFlash2` / `EAGLE-3` draft sidecars.
  - Multi-conversation `SlotPool` (`819,200`-row `Q8g32` KV pool supporting up to `512K` context or 8 concurrent agent slots), fair prefill/decode time-slicing scheduler, and **content-addressed persistent NVMe SSD prefix cache** (`2,048`-token deduplicated KV blocks with RAM-free and `ROTA=1` HDD guards).
- **Vision & Sandboxed Video Understanding:**
  - Native Qwen2VL/Qwen3VL vision encoder (`PNG`, `JPEG`, `WebP`) with inline `data:` URLs (no SSRF).
  - Sandboxed video frame decoding (`MP4`, `MOV`, `WebM`, `MKV`) in an isolated child process (`arcjet-video-decode`) using Landlock filesystem confinement, `memfd`, resource caps, and zero FFmpeg linkage in `arcjet-server`.
- **Drop-In API Server (`arcjet-server`):**
  - OpenAI-compatible (`/v1/chat/completions`, `/v1/models`) and Anthropic Messages-compatible (`/v1/messages`, `/v1/messages/count_tokens`) streaming & non-streaming APIs, native `<think>` reasoning separation, grammar-constrained tool calling, prefill keepalive pings, and live model switching (`/admin/model`, loopback/token protected).

---

## Hardware & Software Requirements

- **GPU Runtime (Linux):**
  - Intel Arc Xe GPU supported by `libze-intel-gpu1` and `intel-ocloc` (reference hardware: **Intel Core Ultra 7 255H / Arrow Lake-P Arc Pro 140T**, `-DARCJET_OCLOC_DEVICE=arl-h`).
  - Linux kernel with Intel `xe` (recommended) or `i915` DRM driver exposing `/dev/dri/renderD128` and `/dev/dri/card0`.
  - **Memory:** `>= 48 GB` unified RAM recommended (`64 GB` LPDDR5X comfortably holds the `~20 GiB` model pack + `819K`-row `Q8g32` KV pool + host headroom).
  - **Storage:** NVMe SSD recommended for `.arcjet` weights, `.arcjet-engram`, and the persistent SSD prefix cache (rotational HDDs are rejected by default for Engram streaming and KV caching).
- **CPU / Emulation Development Build:**
  - Works on **Linux** (GCC 13 / Clang) and **macOS** (Apple Clang / Xcode) with `-DARCJET_ENABLE_GPU=OFF` to build `arcjet-pack`, `arcjet-server --mock`, and the full CPU + OpenCL-kernel-emulation test suite (`230+` tests).

---

## Quick Start

### 1. Build the Slim Production Docker Image (Linux + Intel Arc)

```bash
docker build \
  -f docker/Dockerfile.prod \
  --build-arg ARCJET_OCLOC_DEVICE=arl-h \
  -t arcjet-prod:latest .
```

> Replace `arl-h` with your target Intel GPU architecture (`ocloc compile -help` lists supported device names).

### 2. Pack `Qwen4-35B-A3B` into `.arcjet` Format

ARCJet does not ship model weights. Download an open `Qwen4-35B-A3B` FP8/BF16 safetensors or GGUF checkpoint, then pack it offline with `arcjet-pack`:

```bash
# Example A: Pack directly from FP8/BF16 safetensors (single-quant mixed W8/W4 + 4.50-bpw scale-word ZP MoE)
docker run --rm --entrypoint /app/bin/arcjet-pack \
  -v /path/to/downloads:/downloads:ro \
  -v /path/to/models:/models \
  arcjet-prod:latest pack /downloads/qwen4-35b-a3b-fp8 \
  -o /models/qwen4-35b-a3b-mixed \
  --profile v18-mixed-w8-w4-asym \
  --moe-scale-word-zp \
  --threads 8

# Example B: Pack preserving an existing GGUF quantization (e.g., UD-IQ4_XS)
docker run --rm --entrypoint /app/bin/arcjet-pack \
  -v /path/to/downloads:/downloads:ro \
  -v /path/to/models:/models \
  arcjet-prod:latest pack /downloads/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -o /models/arcjet-ud-iq4-xs \
  --preserve-gguf \
  --threads 8
```

Run `docker run --rm --entrypoint /app/bin/arcjet-pack arcjet-prod:latest --help` for the full list of quantization profiles, `--dtype-override` (`w6_xe_zp_g32`, etc.), Hessian/imatrix, `--patch-mtp`, and Engram options.

### 3. Configure & Run with Docker Compose

```bash
cp deploy/.env.example deploy/.env
# Edit deploy/.env to point ARCJET_MODELS_DIR and ARCJET_KVCACHE_DIR to your NVMe paths,
# verify RENDER_GID / VIDEO_GID (`getent group render video`), and set ARCJET_MODEL or ARCJET_QUANT.

docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d
```

Verify readiness (returns `503` while warming up, `200` when ready):

```bash
curl -s http://127.0.0.1:8089/health | python3 -m json.tool
```

By default, `deploy/docker-compose.yml` binds to **`127.0.0.1:8089`** and restricts `/admin/*` to loopback (or `ARCJET_ADMIN_TOKEN`). See [docs/deployment.md](docs/deployment.md) and [SECURITY.md](SECURITY.md) before exposing ARCJet on your LAN.

### 4. Send Your First Request

**OpenAI API:**

```bash
curl http://127.0.0.1:8089/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Write a concise C++20 ring buffer."}],
    "max_tokens": 512,
    "stream": true
  }'
```

**Anthropic Messages API (Claude Code compatible):**

```bash
curl http://127.0.0.1:8089/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Explain Level Zero mutable command lists in 3 bullets."}]
  }'
```

See [docs/clients.md](docs/clients.md) for Claude Code, Open WebUI, vision/video, context-suffix (`:200k` / `:500k`), and live model-switching examples.

---

## Building from Source (Without Docker)

```bash
# macOS (CPU + OpenCL emulation test suite; requires `brew install webp ninja`)
./scripts/build-local.sh -DCMAKE_CXX_FLAGS="-Werror"
ctest --test-dir build-local --output-on-failure -j4

# Linux (Intel Arc GPU + AOT kernels)
cmake -S . -B build-gpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DARCJET_ENABLE_GPU=ON \
  -DARCJET_OCLOC_DEVICE=arl-h \
  -DARCJET_X86_V3=ON \
  -DARCJET_REQUIRE_VIDEO_DECODE=ON \
  -DCMAKE_CXX_FLAGS="-Werror"
cmake --build build-gpu -j"$(nproc)"
ctest --test-dir build-gpu --output-on-failure -j4
```

---

## Documentation

- [docs/architecture.md](docs/architecture.md) — Engine architecture, memory model, kernel design, and speculative verification pipeline
- [docs/benchmarks.md](docs/benchmarks.md) — Full `v1.8 -> v4.1` hardware benchmarks, quality gates, and rejected experiments
- [docs/deployment.md](docs/deployment.md) — Docker Compose, GPU permissions, NVMe caching, tuning knobs, and NAS setup
- [docs/clients.md](docs/clients.md) — OpenAI, Anthropic / Claude Code, Open WebUI, vision/video, and live model switching
- [CODING_STANDARDS.md](CODING_STANDARDS.md) & [GLOSSARY.md](GLOSSARY.md) — Engineering guardrails and domain terminology
- [SECURITY.md](SECURITY.md) & [CONTRIBUTING.md](CONTRIBUTING.md) — Security defaults, vulnerability reporting, and contribution guide

---

## License & Notices

ARCJet is released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attributions (`stb_image.h`, Basalt Qwen4 draft vocabulary, `libwebp`, Intel Level Zero / `ocloc`, and FFmpeg dynamic-linking notes for `arcjet-video-decode`).

*ARCJet is an independent project and is not affiliated with Intel Corporation, Alibaba Cloud / Qwen, Anthropic, OpenAI, or UGREEN.*
