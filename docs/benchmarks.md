# ARCJet Benchmarks & Hardware Verification (`v1.8 -> v4.1`)

All benchmark numbers in this document were measured on real hardware with zero extrapolation.

---

## Reference Test System

- **Platform:** Intel Core Ultra 7 255H (`6P` Lion Cove + `8E` Skymont + `2LPE` Crestmont) + **Intel Arc Pro 140T iGPU** (`arl-h`, Xe-LPG+, 8 Xe-cores, XMX)
- **Memory:** 64 GB LPDDR5X unified memory (`62 GiB` usable, `93.8 GB/s` synthetic STREAM ceiling)
- **Software Stack:** Linux `6.18.15` (`xe` DRM driver), Intel Compute Runtime NEO `26.44`, IGC `2.43.10`, Docker unprivileged + `seccomp-iouring.json`
- **Production Model Pack (`v3.0–v4.1`):** `Qwen4-35B-A3B` single-quant `.arcjet` (`21.31 GB` on disk / `19.82 GiB` `USM_Device`: `6.50-bpw W6_XE` dense + `4.50-bpw` scale-word ZP `W4_XE` routed MoE + `FP16_XE` routers + `W8_XE` hyper-connections + `Q8g32` KV cache + `K=3` MTP with Apache-2.0 `CodeMTP` head)

---

## 1. Version Progression (`v1.8 -> v4.1`)

| Metric | v1.8 / v1.9 | v2.0 | v2.1 | v3.0 | v3.5 | v4.0 | **v4.1 (Current)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cold Prompt Reading (~2,155 tok)** | — | — | 430 tok/s | 334 tok/s | 324 tok/s | 552 tok/s `[539–560]` | **565 tok/s `[561–591]`** |
| **Lab Prefill 512 / 2K / 8K / 16K** | — | — | — | 439 / 407 / 364 / — | — | 621 / 626 / 596 / 585 | **645 / 655 / 622 / 611 tok/s** |
| **4 Agents (`B=4`) Cold Prefill (8.5K)** | — | — | — | 313 tok/s | 312 tok/s | 554.5 tok/s | **581.0 tok/s `[580–582]`** |
| **4 Agents (`B=4`) TTFT p50 / p95** | — | — | — | 15.35 s / 29.40 s | ~16 s / ~29 s | 8.72 s / 17.15 s | **8.18 s / 16.14 s** |
| **4 Agents (`B=4`) Decode / Wall** | — | — | — / 35.8 | 50.5 / 38.1 tok/s | 46.1 / — | 54.4 / 43.4 tok/s | **53.1 / 44.8 tok/s** |
| **9 Agents (`B=9`) Cold Prefill (2.9K)** | — | — | — | 318 tok/s | — | 504.9 (peak 546) | **522.0 tok/s (peak 573)** |
| **9 Agents (`B=9`) TTFT p50 / p95** | — | — | — | 56.3 s / 100.3 s | — | 36.44 s / 64.57 s | **34.75 s / 61.73 s** |
| **9 Agents (`B=9`) Decode / Wall** | — | — | — | 48.7 / 30.8 tok/s | — | 59.1 / 40.2 tok/s | **56.3 / 40.4 tok/s** |
| **Solo Chat (`<think>`)** | ~26–28 | 31.7 | 28.9 | 31.6 (68.3 ms) | 32.8 | 37.2 (58.2 ms) | **38.0 tok/s** (58.6 ms) |
| **Solo Coding (C++/Python)** | ~28–30 | 33.5 | 30.5 | 35.0 (63.9 ms) | 34.1 | 38.8 (56.7 ms) | **37.7 tok/s** (56.5 ms) |
| **Solo Diffs (`unified_diff`)** | ~35–38 | 46.1 | 44.9 | 54.2 | 50.0 | 57.6 | **61.2 tok/s `[55.1–67.3]`** |
| **Solo JSON Tool Calls** | ~32–35 | 36.6 | 39.2 | 47.3 | 45.9 | 44.3 (60.0 ms) | **45.0 tok/s** (60.1 ms) |
| **30-Case Tool + 190K Gate (Wall / tg)** | — | — | 497 s* / 37.9 | 1,795 s / 37.0 | — | 1,155 s / 44.0 | **1,110 s / 45.9 tok/s** |
| **190K Cached Context Decode** | — | — | — | — | — | 42.6 tok/s | **45.5 tok/s** (`190,785` tok) |
| **8×4096 Quality (KLD / Conf. Top-1)** | 0.0398 / 98.1% | 0.0398 / 98.1% | 0.0398 / 98.1% | 0.03912 / 98.22% | 0.03912 / 98.22% | 0.03899 / 98.16% | **0.03899 / 98.16%** (`0` NaN) |
| **72 Long-Prompt Gate (KLD ratio / net)** | — | — | — | baseline | — | 1.0022 / `-6` | **1.0048 / `-10` (limit `-21`)** |
| **Video + Image Suite (15 tests)** | — | — | Smoke | 15/15 (12.7 co-chat) | — | 15/15 (18.5 co-chat) | **15/15 PASS (17.9 co-chat)** |
| **Compiled GPU Kernels / Spills** | 24 legacy | 24 legacy | 0 spills | 607 / 0 spills | 607 / 0 spills | 630 / 0 spills | **633 / 0 spills (32 bins)** |

*\*v2.1 tool gate ran with a smaller KV pool allocation (`75,712` rows vs `446,080` rows in v3.0–v4.1).*

---

## 2. Quality & Reliability Gates (`v4.1`)

- **8×4096 Stratified Teacher Gate** (vs 8-bit `W8_XE` FP16-KV unscreened reference):
  - `mean_kld = 0.038993 nats` (gate: `<= 0.045`)
  - `confident_top1 = 98.16%` (`3,417 / 3,481`, gate: `>= 98.0%`)
  - `0` NaN / Inf values
- **72-Prompt Long-Context Gate** (`9,216` tokens, live `q8g32` KV, up to 8K prompts):
  - `KLD 0.127815 -> 0.128430` (ratio `1.0048 <= 1.050`)
  - Confident top-1 `7,449 -> 7,439 / 7,855` (`net_loss = +10`, limit `<= 21`)
- **Resumed Cached-Prefix Gate** (512-token chunks):
  - `KLD 0.320060 -> 0.316068` (`net +2` confident tokens vs baseline)
- **30-Case Tool, Anti-Loop & 190K Context Gate:**
  - `100.0%` clean `<think>` closure (`42/42` turns), `0` repetition loops (`0.00%`), `100.0%` multi-turn prefix reuse (`12/12`), `29/30` case pass (single case is model choosing valid `Bash` instead of `Edit` consistently across v2.1–v4.1).
- **15-Case Multimodal Suite (`scripts/verify-video-v0.py`):**
  - `15/15 PASS`: WebP, 1080p PNG, 5s & 60s MP4, 10s VP9 WebM, rotated MOV, `0.36 s` repeat video cache hit, `17.9 tok/s` chat co-scheduled during video encoding, 4/4 hostile/corrupted/oversized media rejections, `0` zombie helper processes.

---

## 3. Hardware Roofline & Bandwidth Analysis

On Core Ultra 7 255H + Arc Pro 140T (`93.8 GB/s` synthetic STREAM peak), real inference sustains **`83–87 GB/s`** across hot MoE/memory-bound stages (`~90–95%` of achievable real-world bandwidth):

- `deltanet_conv_split_l2_prefill_kernel`: `31.5 GB / 0.332 s = 94.8 GB/s` (L3+DRAM saturated)
- `moe_weighted_reduce_f32_vec4`: `48.3 GB / 0.546 s = 88.5 GB/s` (DRAM saturated)
- `gemm_w6_i8_slm_a` (`m32`): XMX-compute saturated on 8 Xe-cores
- `qsa_prefill_gqa8_xmx_q8g32_kernel`: scattered-KV memory read bound

Real-world token decode executes ~400 dependent dispatches per step with mixed read/write turnarounds and scattered 8-of-256 expert reads, making ~`84–87 GB/s` sustained effectively the physical ceiling on this LPDDR5X platform without lowering model precision.

---

## 4. Honestly Rejected Experiments

Every optimization candidate was tested against real hardware latency and quality gates; the following were **rejected or reverted** so they never regress users:

| Experiment | Measured Result on Arc Pro 140T | Decision |
| :--- | :--- | :--- |
| **Default `chunk = 2048` prefill** | Faster lab prefill (`659` @ 8K), **but failed 72-prompt quality gate** (`net_loss = +42` vs `<= 21` limit, `p = 0.0024`) | Reverted default to `896` (`ARCJET_PREFILL_CHUNK=2048` remains opt-in) |
| **FP16 intermediate MoE down output** | Only `-0.6%` (`75 ms` @ 8K) while degrading 72-prompt quality | Reverted; kept exact FP32 MoE reduction |
| **2-K-Half XMX DeltaNet** | `2.07×` slower on GPU (`615.8` vs `298.1 ms` @ 2K) | Reverted |
| **4-Token Multi-Query XMX QSA** | `+574 ms` slower @ 8K, `+1,954 ms` slower @ 16K | Reverted |
| **SLM-Transposed K-Load QSA** | `+496 ms` slower @ 8K (`2,806` vs `2,310 ms`) | Reverted |
| **Centered `q - 128` Single-Pass QSA** | `+6 to +20 ms` slower @ 8K–16K (KV read bound, not XMX bound) | Reverted |
| **64×256 Dense `W6_XE` Tile (`m64`)** | `+2 to +10 ms` slower than `m32` across 512–8K | Reverted |
| **Multi-Stream Heterogeneous Draft Depth Allocator** | `-10%` slower at `B=4` (`42.8` vs `47.6 tok/s`) & `-8%` at `B=8` (`49–54%` graph rebuilds) | Disabled by default (`ARCJET_BATCH_SPEC_ALLOCATOR=0`) |
| **32K Draft Shortlist Head** | `-7%` slower in live A/B (`32.4` vs `34.7 tok/s`) | Opt-in only |
| **Sub-3.5-bit Routed MoE (`XT-WF` 3.32/3.50 bpw)** | `3.32 bpw` failed KLD (`0.0477–0.0496`) and top-1 (`3,393/3,481`); `3.50 bpw` sat on knife-edge | Rejected (NO-GO) |
| **`XT5.0` Dense Repack** | Degraded KLD (`+0.0024` to `+0.0035`) for only `~2 ms/step` over bit-identical `W6` fast decode | Rejected (NO-GO) |
| **CPU+GPU Doorbell Co-Execution** | `+4.1 ms` slower, `31/100` timeouts, output corruption | Rejected |
| **Fixed `K=4` MTP Drafting** | `88.5 ms/step` (slower than fixed `K=3`) | Rejected; default `K=3` |
| **Frozen-Union 3-Tier Proxy Verify** | `-4.6%` slower on real 2,391-step draft log | Rejected |
| **Double-Quantizing 4-bit GGUF into `W4_XE`** | Degraded KLD `0.0358 -> 0.1239 nats`, top-1 `98.42% -> 94.37%` | Forbidden; always single-quant from FP8/BF16 or `--preserve-gguf` |
| **`ARCJET_MTP_XMX_VERIFY=1` on Xe-LPG+** | `+33.9 to +50.4 ms` slower at `M=5..8` | Locked OFF (`0`) by default |
