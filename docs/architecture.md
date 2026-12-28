# ARCJet Architecture

ARCJet is a dedicated C++20 inference engine targeting `Qwen4-35B-A3B` on Intel Arc Xe integrated and discrete GPUs via **oneAPI Level Zero (`libze`)** and **ahead-of-time compiled OpenCL C (`ocloc`)** kernels.

---

## 1. Layered Codebase Structure

ARCJet enforces a strict separation between reusable Intel Xe primitives and Qwen4 model logic:

```text
include/arcjet/        Public headers, binary container spec (.arcjet / .arcjet-engram), policy modules
src/runtime/           Model-agnostic Level Zero runtime:
  ze_context.*           Device init, queues, command lists, mutable command lists
  ze_arena.*             <= 2 GiB USM_Device arena allocator with >= 6 GiB host headroom guard
  ze_module.*            AOT *_<device>.bin loader + kernel cache
  kvdisk/                Content-addressed 2,048-token NVMe SSD prefix cache (PrefixDiskCache)
  engram/                Async O_DIRECT / io_uring / THP RAM Engram table prefetcher + ROTA=1 guard
src/kernels/xe/        Model-agnostic Intel Xe OpenCL C kernels + host dispatch:
  gemv/                  SG=8 zero-SLM block-read GEMV, MoE fused decode, Two-Level Screened LM Head
  gemm/                  XMX dpas prefill GEMM, shared-activation SLM-A MoE/W6/FP16 router kernels
  seq/                   Gated DeltaNet, QSA attention, XMX 8-head QSA prefill, Hyper-Connection norms
  mtp/                   Small-M W6/hc_up fast decode, TreeWY/block verify, expert-union routing
  dflash2/               Optional parallel block-diffusion drafter kernels
  vision/                Qwen2VL/Qwen3VL GPU vision tower kernels
src/pack/              Offline .arcjet / .arcjet-engram packer (FP8/BF16 safetensors + GGUF)
src/vision/            Image decoder (stb_image + libwebp) & Landlock-sandboxed arcjet-video-decode
src/models/qwen4_35b_a3b/
                       Qwen4-35B-A3B topology, runner, MTP speculative loop, SlotPool, roofline model
src/server/            HTTP/1.1 server (OpenAI + Anthropic Messages), SSE, tool grammar, fair scheduler
```

`src/runtime/` and `src/kernels/` contain **zero `Qwen4` symbols**, allowing the runtime and kernel stack to serve additional models without coupling.

---

## 2. Memory & Command-List Model

1. **`USM_Device` for all hot weights and states:** On unified LPDDR5X platforms (such as Arrow Lake-P Arc Pro 140T), `USM_Device` sustains `~93.5 GB/s` STREAM whereas `USM_Host`/`USM_Shared` pays a ~17% CPU cache-snoop penalty. Weights, KV caches, DeltaNet states, and scratch buffers live strictly in `USM_Device`; `USM_Host` is reserved for small staging buffers (logits, token IDs, Engram row slots).
2. **`<= 2 GiB` arena partitioning:** Weight tables are partitioned across `<= 2 GiB` arenas (`ZeArenaAllocator`) to remain inside Intel driver stability limits, with a `>= 6 GiB` `/proc/meminfo` `MemAvailable` guard preventing Linux OOM kills on shared hosts.
3. **Pre-recorded Mutable Command Lists (`DecodeGraph`):** Steady-state decode executes pre-recorded Level Zero mutable command lists (`0.76 µs/dispatch`), updating only scalar arguments (`seq_pos`, token ID, slot offsets) between steps with zero steady-state heap or USM allocations.
4. **CPU ring-core topology awareness:** On hybrid Arrow Lake CPUs (`Core Ultra 7 255H`), host worker threads discover ring-attached P- and E-cores (`cpu0–13`) via Linux sysfs and explicitly exclude off-ring SoC LPE cores (`cpu14–15`, no L3 cache) to avoid barrier stalls.

---

## 3. Weight Format & Quantization (`.arcjet`)

The offline packer (`arcjet-pack`) lays out weights into **Xe-Tile Layout** aligned to `SG=8` subgroup loads and XMX `dpas` tiles, with CRC32C/SHA-256 integrity verification:

- **Single-Quant FP8/BF16 Production Pack (`~21.3 GB` / `19.82 GiB` USM):**
  - All 10 dense projections per layer: `6.50-bpw` `W6_XE` (`g32`).
  - 256 routed MoE experts per layer: `4.50-bpw` scale-word zero-point `W4_XE` (`g32`, zero extra metadata bytes).
  - MoE routers: `FP16_XE` (`155.87 dB` SQNR, `100%` top-8 routing match).
  - Hyper-Connection `hc_{down,up}`: `W8_XE` (preserving `< 0.045` KLD vs 8-bit teacher).
- **Format-Preserving GGUF Packs (`--preserve-gguf`):** Direct repacking of `UD-IQ4_XS`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, and `Q8_0` without double quantization.
- **KV Cache:** `Q8g32` quantized KV cache with load-time QK smooth folding (`ARCJET_KV_SMOOTH_FOLD=1`) and INT8 QSA Indexer (`ARCJET_QSA_INDEXER_I8=1`), supporting an `819,200`-row decoupled `SlotPool` (up to `512K` context or 8 concurrent resident conversations).

---

## 4. OpenCL C / AOT Kernel Design

All GPU kernels are compiled offline with `ocloc -device ${ARCJET_OCLOC_DEVICE} -cl-std=CL3.0` and audited via ELF64 `.ze_info` for **`0` GRF spills and `0` private-memory spills**:

- **Decode (`M=1..8`):**
  - Zero-SLM `SG=8` `intel_sub_group_block_read` + Split-K GEMV (`~83–87 GB/s` sustained on real MoE weights).
  - Bit-identical `128-GRF` vectorized `W6_XE` + `hc_up` decode kernels (`xe_w6_decode.cl`, 32 floats/message with L1+L2 cached activations and L2-bypass weight streams).
  - **Two-Level Screened LM Head:** 1-bit sign + empirical top-32 outlier LUT8 pass -> 2-bit `K1=4096` rescore -> exact `W8_XE` top-`K2` (`64` greedy / `128` sampled + forced draft rows for exact `TV == 0.0` verification).
- **Prefill (Prompt Reading):**
  - Shared-activation SLM-A XMX `dpas` kernels (`xe_gemm_slm_a.cl`) for MoE `gate+up`/`down` (`W4_XE` ZP), dense `W6_XE`, and single-launch FP32->FP16 MoE routers (`gemm_fp16_xe_slm_a`).
  - XMX 8-head QSA prompt attention (`qsa_prefill_xmx.cl`) with dynamic per-16-position power-of-two hi/lo FP16 scaling and tail-slot zero masking.
  - `128-GRF` Hyper-Connection prefill (`xe_hc_prefill.cl`), coalesced activation quantizers (`prep_a_f32_to_i8_row*_128`), shared-input quantization dedup, parallel 2-level MoE histogram/tile scan, and asynchronous next-chunk SSD Engram prefetch (`ARCJET_ENGRAM_WARM_NEXT`).

---

## 5. Speculative Decoding, Prefix Caching & Scheduler

- **Speculative Decoding (`K=3` default):** Combines a 3-stage N-gram suffix cascade, the Qwen4 **MTP Head (`blk.40`)** (optionally replaced by a `CodeMTP` distilled head or `DFlash2`/`EAGLE-3` sidecar), **TreeWY / Block Verification** (`TV == 0.0` lossless acceptance), and atomic rollback across all 5 state subsystems (QSA KV, QSA Indexer, 30 DeltaNet states + `conv1d` rings, Engram dilation ring, and MTP KV).
- **Two-Tier Prefix Caching:**
  - **RAM Tier:** Multi-conversation `SlotPool` plus `24` FP32 `Prefix Checkpoints` (bit-exact `cos = 1.000000` restores).
  - **SSD Cold Tier (`PrefixDiskCache`):** Content-addressed immutable `2,048`-token KV blocks hashed by parent block, tokens, and `(model_id, quant, kernel_binary_hash)`. Capped at `50 GB` by default and automatically pauses writes below `25 GB` free space.
- **Multi-Agent Scheduler:** Interleaves long prefills (`512`-token contended chunks) with batched decode (`B=2..12`) using fair prefill/decode time-sharing, client-disconnect cancellation, and SSE keepalive pings for multi-minute cold prompts.

---

## 6. Multimodal Pipeline (Vision & Sandboxed Video)

- Images (`PNG`, `JPEG`, `WebP`) are decoded in-process via hardened `stb_image` (with pixel/work-budget guards) and `libwebp`, resized to Qwen2VL/Qwen3VL patch grids, and encoded on the Intel Arc GPU (`vision_encoder.cl`).
- Videos (`MP4`, `MOV`, `WebM`, `MKV`) are decoded strictly inside a dedicated helper process (`arcjet-video-decode`) using FFmpeg libraries (`libavformat`, `libavcodec`, `libswscale`, `libavutil`). The helper drops filesystem access via Linux **Landlock**, enforces memory/CPU/timeout limits, returns raw RGB frames over `memfd`/pipes, and leaves `arcjet-server` completely free of FFmpeg linkage.
