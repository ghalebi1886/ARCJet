# ARCJet Coding Standards & Engineering Guardrails

Durable engineering rules distilled from **ARCJet v1.0–v4.1** (`Qwen4-35B-A3B` on Intel Core Ultra 7 255H + Arrow Lake-P Arc Pro 140T / 64 GB LPDDR5X; see [GLOSSARY.md](GLOSSARY.md) and [docs/architecture.md](docs/architecture.md)). Every code review checks diffs against these rules.

---

## 1. Backend, CPU Topology & Memory Discipline

1. **`USM_Device` only for hot weights and activations (`-17%` snoop penalty rule).**
   - Phase 0 `hw-probe` proved `USM_Device` sustains `93.51 GB/s` STREAM on LPDDR5X, whereas `USM_Host`/`USM_Shared` incurs a ~17% CPU coherence snoop penalty.
   - **Rule:** Allocate all weight arenas, KV caches, DeltaNet states, and scratch buffers with `zeMemAllocDevice`. Reserve `USM_Host` strictly for small staging buffers (logits copy, Engram prefetch slot, token IDs).
2. **`<= 2 GiB` per-allocation arena cap (ADR-0002 / ADR-0003).**
   - Intel `i915` / Level Zero imposes driver stability and allocation limits on giant single buffers.
   - **Rule:** Partition weight tables across `<= 2 GiB` arenas via `ZeArena`; never allocate a single contiguous multi-gigabyte device buffer.
3. **ADR-0003 `>= 6 GiB` host RAM headroom guard.**
   - Before every large GPU/RAM allocation (`ZeArena::alloc_device`, Engram `--pin-engram`, MTP `blk.40` arena), check `/proc/meminfo` `MemAvailable` and refuse the allocation cleanly with a structured error if post-allocation headroom would drop below `6 GiB`.
   - **Real incidents:** `Q8_0` (`35.23 GiB` `USM_Device`) left `6,643 MiB` `MemAvailable`; the `872 MiB` MTP arena was cleanly rejected (`373 MiB` over floor). Similarly, `W8_XE` (`~35.6 GiB`) was cleanly rejected on its final `1,722 MiB` arena (`avail=6,536 MiB`), preventing the Linux OOM-killer from terminating co-hosted services.
4. **NVMe SSD free-space guard (`>= 25 GB`) & zero rotational HDD I/O (`ROTA=1` guard).**
   - Never `mmap` Engram tables or place the SSD prefix cache on rotational HDDs (`queue/rotational == 1`) or container overlayfs (`/overlay`).
   - Enforce sysfs `queue/rotational == 1` detection in `EngramPrefetcher` and `PrefixDiskCache`.
5. **Zero steady-state heap or USM allocations in decode loops.**
   - Pre-size all scratch buffers and lookup rings during `init()` (e.g., `M=2048, K=8192, P=16384` in `XeGemmContext`, fixed-capacity rings/tables in **EAGLE-3 Drafter** and 3-stage N-gram cascade) so decode, slot-rebind, and prefill hot paths perform zero `malloc`/`new`/`zeMemAlloc*` calls.
6. **Arrow Lake (`Core Ultra 7 255H`) ring-core pinning & `cpu14–15` SoC LPE exclusion.**
   - On `255H`, `cpu0–5` (`6P` Lion Cove) and `cpu6–13` (`8E` Skymont) share the `24 MiB` L3 ring, whereas `cpu14–15` (`2LPE` SoC low-power cores, `L3=NONE`) sit off the ring; scheduling hot barrier workers onto `cpu14–15` caused a **`+83% to +94%` barrier collapse** (`0.832 -> 1.617 ms` on **EAGLE-3 Drafter** `M=5` tree).
   - **Rule:** Pin hot CPU worker threads (**EAGLE-3 Drafter**, CPU **Two-Level Screened LM Head**, **Heterogeneous MoE Split** `CpuMoeWorker`) strictly to ring cores — `6P` (`cpu0–5`) or `6P+8E` (`cpu0–13`) discovered via `/sys/devices/cpu_core/cpus` and L3 `shared_cpu_list` (`/sys/devices/system/cpu/cpu0/cache/index*/shared_cpu_list`), explicitly excluding `/sys/devices/cpu_lowpower/cpus` (`cpu14–15`) — and **never mutate the caller thread's CPU affinity**.
   - **Heterogeneous MoE Split memory rule:** Partition routed experts across `USM_Device` (`I_gpu=320` on `W4_XE(g32)`, `256` on `IQ4_XS_XE`) and `2 MiB`-THP-aligned non-snooped host RAM (`I_cpu=192` / `256` + shared expert on `6P` `AVX-VNNI`) with zero weight replication (`gpu_routed + cpu_routed == monolithic_routed`) and `<= 128 KiB` `USM_Host` mailbox staging (well below the `16 MiB` `USM_Host` cap).

---

## 2. Level Zero & Command List Discipline

1. **Pre-recorded Mutable Command Lists (`0.76 us/dispatch`) — zero Immediate CLs in hot decode.**
   - Steady-state single-token decode MUST execute through the pre-recorded `MutableCommandList` (`DecodeGraph`), updating only dynamic kernel arguments (`seq_pos`, token ID, Engram buffer) between steps.
   - When mutating scalar topology or position arguments on cached `PreRecordedCmdList` graphs (e.g., **TreeWY Verification**), always call `commit_mutable_updates()` before `execute_sync()` (`v1.8` T08 `9f07bfd`) and track every dispatch-affecting parameter (such as `wide_mode` and **Two-Level Screened LM Head** `K2`) in the graph cache key (`87203ff`).
   - Do not use `zeCommandListCreateImmediate` in per-token inference paths.
2. **NEVER call `zeMemFree` mid-recording (UAF bug caught in T08 cold review).**
   - **Anti-pattern:** Reallocating a scratch buffer and calling `zeMemFree(old_ptr)` while an open command list has already appended kernels referencing `old_ptr`.
   - **Pattern:** Push replaced pointers into `retired_ptrs_` and release them ONLY after command-list completion / synchronization (in `init()`, `reset()`, or destructor).
3. **Internal multi-stage launches MUST force `internal_exec.auto_barrier = true` (caught in T08 cold review).**
   - When a high-level op (e.g., GEMM dequant -> DPAS -> epilogue, or Split-K partial -> reduce) dispatches multiple kernels internally, construct a local `internal_exec` with `internal_exec.auto_barrier = true` for all intermediate stages, and honor the caller's `exec.auto_barrier` **only** on the final launch.
4. **Check every `ze_result_t`, including host event signals.**
   - Never ignore return codes from `zeEventHostSignal` (`engram_ready_event_.signal_from_host()`), `zeCommandListClose`, or `zeCommandQueueSynchronize`. Propagate via `Result<T>`.
5. **RAII guards for cross-thread / cross-step state (caught in T10 & T12 cold reviews).**
   - Wrap async Engram prefetch in `EngramWaitGuard` so `engram_.wait_ready()` is guaranteed on every early error return after `submit_prefetch()`.
   - Wrap speculative host-side state mutations in `HostStateGuard` so failed MTP verify/rollback paths never leave `seq_pos_` or rings partially mutated.

---

## 3. Intel Arc 140T OpenCL C / IGC Kernel Rules

1. **Canonical `SG=8` coalesced `u32` Xe-Tile layout (`align_up(N, 8)` padding).**
   - Pack quantized weights for `intel_reqd_sub_group_size(8)` with contiguous `u32` loads across the 8 lanes; pad output dimensions to `align_up(N, 8)` at pack time so decode/prefill kernels avoid tail-branch divergence.
2. **Zero-SLM `intel_sub_group_block_read` + Split-K for bandwidth-bound decode GEMV/MTP (`95.8 GB/s`).**
   - **Lesson (T07b):** Scalar loads with SLM staging capped `LMHead` and MoE GEMV below 50% STREAM. Switching to zero-SLM `intel_sub_group_block_read` + Split-K + branch-free unrolled dequant hit `95.8 / 95.3 / 93.4 GB/s` (100% of STREAM).
3. **Zero GRF register spills and zero `private_size` verified via `ocloc` output.**
   - Every new or modified AOT kernel compiled with `ocloc compile -device arl-h` MUST be audited for both `0` GRF spills (`spill_mem_size == 0` / `spill_size == 0`) and `0` private-memory spills (`private_size == 0`). Keep accumulator tiles and unroll factors strictly within GRF budget.
4. **Mandatory trailing `barrier(CLK_LOCAL_MEM_FENCE)` in every SLM helper (caught in T09 cold review).**
   - **Anti-pattern:** Returning from an SLM reduction/broadcast helper immediately after reading `slm[0]` without a trailing barrier; the next call overwrites `slm[]` while other subgroups are still reading (SLM WAR race).
   - **Pattern:** End every reusable SLM helper with `barrier(CLK_LOCAL_MEM_FENCE);`.
5. **Double-buffer SLM (`cbuf = iter & 1u`) across variable-length loops (caught in T09b cold review).**
   - When an iterative kernel (e.g., chunkwise WY DeltaNet or QSA) reuses SLM across loop iterations, index ping-pong buffers via `cbuf = iter & 1u` AND guard loop exit so odd-iteration exits cannot race with post-loop SLM reads.
6. **`barrier(CLK_GLOBAL_MEM_FENCE)` on multi-WG global reductions/zeroing & zero cross-subgroup mask races.**
   - Never rely on `CLK_LOCAL_MEM_FENCE` when synchronizing global memory writes across work-items/subgroups; use `CLK_GLOBAL_MEM_FENCE` (or separate kernel launches with `auto_barrier = true`) for multi-WG reductions, and never mutate shared bitmasks across subgroups without atomic ops or subgroup-private storage + barrier.
7. **OpenCL C 3.0 outermost-scope `__local` declaration rule (`v1.8` Gate 1 `5f78987`).**
   - `ocloc -device arl-h` under `-cl-std=CL3.0` rejects `__local` array declarations nested inside inner compound blocks — including `do { __local float red[...]; ... } while (0)` macro bodies — with `CL_BUILD_PROGRAM_FAILURE (-11)`.
   - **Rule:** Declare all `__local` (SLM) arrays at the outermost kernel function scope; body-generating OpenCL macros that allocate `__local` storage MUST expand directly at outermost kernel scope without `do { ... } while (0)` wrappers.
8. **`ARCJET_MTP_XMX_VERIFY=0` default lock & `M=4..8` SIMT / MoE dispatch rule on Xe-LPG+.**
   - Live Probe 2C on `Arc Pro 140T` (`Xe-LPG+`) proved `ARCJET_MTP_XMX_VERIFY=1` regresses `M=5..8` verification by **`+33.9 to +50.4 ms`** (dynamic `[M, 8192]` activation quantization overhead on 36-row **Hyper-Connection** projections plus `<2` tokens/expert underfilling `8x8` `dpas` tiles), while routing `FP32` MoE routers to naive `matmul_f32` added **`+22.5 ms`** (`+33.0 ms` total) at `M=8`.
   - **Rule:** Keep `ARCJET_MTP_XMX_VERIFY=0` locked as default. Route `M <= 8` dense projections, **Hyper-Connection** matrices, and `FP32`/`FP16_XE` MoE routers through coalesced SIMT `SG=8` `small_m_matmul` (`VerifyDispatchPlan`, never naive `matmul_f32`), reserving XMX `moe_swiglu_prefill` exclusively for routed-expert union (`moe_eu`) crossover where active expert density amortizes `dpas`.

---

## 4. Qwen4 Architecture, Quantization Quality & Speculative State Rules

1. **Read `ple_layer_id` dynamically from the `.arcjet` header.**
   - Never hardcode `layer == 1` for Engram injection; always compare against `header.ple_layer_id`.
2. **Exact Qwen4 math invariants (verified against CPU oracle to `cos >= 0.9999`):**
   - **Gated DeltaNet:** `RMSNorm(o) * sigmoid(z)` (`cos = 1.000000` vs reference).
   - **IMROPE:** NeoX half-split pairing (`(i, i + half)`), NOT interleaved `(2i, 2i+1)`.
   - **Short `conv1d`:** Ring tap order is `[oldest .. newest]`.
   - **Engram hash:** `sgn(0) == 0` (exact signum semantics, not `x >= 0 ? 1 : -1`).
3. **MTP Speculative Decoding exactness (100% greedy parity, 128/128):**
   - Zero `mtp_kv_arena_` on both `init()` and `reset()`.
   - When all `K` draft tokens are accepted (full acceptance), explicitly zero the skipped MTP KV slot so future steps never read stale KV data.
   - Guard against non-finite (`NaN`/`Inf`) logits before argmax/sampling.
   - Rollback MUST atomically restore all 5 subsystems: QSA KV cache, QSA Indexer, 30 Gated DeltaNet FP32 states + `conv1d` rings, Engram `dilation=3` ring, and MTP QSA KV cache.
4. **Tokenizer & Server Protocol Fidelity (T06 & T15):**
   - Preserve Qwen4's 6 structural special tokens (`248058..248069`: `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`) as `is_added = true, is_special = false` so `StreamingDetokenizer(..., skip_special_tokens=true)` never strips tool or reasoning delimiters, while keeping `<|im_start|>`, `<|im_end|>`, `<|endoftext|>` as `is_special = true`.
   - Use `StopStringFilter` trailing-prefix buffering on streaming SSE outputs so multi-token stop sequences are never leaked across chunk boundaries.
5. **Fair 8-bit KLD Quality Yardstick & Single-Quant / Zero Double-Quant Law:**
   - **Mandatory yardstick:** Evaluate every new **`.arcjet` Container** or weight-precision change on `>= 4,096` stratified multi-domain tokens against the 8-bit `W8_XE` `FP16`-KV reference (`a1_w8_xe_fp16kv_ref.ajref`, `FP16` KV, unscreened LM head), requiring **`mean_kld <= 0.045 nats`** and **`confident_top1 >= 98.0%`**.
   - **Zero double-quantization:** Quantize weights **once** from FP8/BF16 safetensors (**Single-Quant FP8 Pack**) or preserve GGUF block formats directly into **Xe-Tile Layout** via `--preserve-gguf`. Never dequantize an already 4-bit GGUF (`UD-IQ4_XS`) into linear `W4_XE` (double-quantization degraded `arcjet-w4-xe` to `mean_kld = 0.1239 nats`, `confident_top1 = 94.37%` vs. single-quant `arcjet-ud-iq4-xs` `0.0358 nats` / `98.42%` and `arcjet-ud-q4-k-m` `0.0241 nats` / `98.99%`).
   - **Locked empirical rejections (never enable as defaults):**
     - `--apex top-5, rc3_nrm=6` (`+0.1070 nats` KLD, `+8.65%` PPL) and `top-6, rc3_nrm=7` (`+0.0396 nats` KLD, `+3.03%` PPL) — ship native **`top-8`** routing (`num_experts_per_tok = 8`).
     - Uniform linear `W4_XE(g128)` (`+0.0313 nats` KLD, `+3.14%` PPL) and sub-4-bit routed experts (`IQ3`/`IQ2`).
     - `--hc-w4-mse` 4-bit **Hyper-Connection** weights (`+0.0305 nats` KLD on `20,480` live NAS tokens in `v1.8` T09: `0.1177` vs. `0.0873 nats`, `6x` over the `+0.005 nats` gate) — keep **Hyper-Connection** `hc_{down,up}` in **`W8_XE`** (and `hc_*_inject` in `FP16_XE`/`FP32`).
     - All-dense-4-bit linear `W4_XE` (`mean_kld = 0.0873 nats` / `0.0993` 4K > `0.045` gate) and `fp8-hybrid-w4` (`0.0683 nats` > `0.045` gate in `v1.8` T10) — keep **Backbone** dense layers in **`W8_XE`** (`v18-fp8-mixed-w8-w4-asym-down`: `0.039732 nats`, `3.12x` cleaner than `v15`, `+47%` faster than `ud-iq4-xs`) or non-linear **`IQ4_XS`** (`--preserve-gguf`: `0.036247 nats`, `98.28%` conf top-1).
   - **Verified lossless byte cuts & runtime mode locks (calibrated on Deploy #15 `v1.8` T10):**
     - `FP16_XE` MoE routers (`155.87 dB` SQNR, `100.0000%` top-8 match across `20,480` checks, `ΔKLD = -0.000689 nats`, `-41.94 MB/pass`).
     - **Two-Level Screened LM Head** (`1b + empirical h_final top-32 outlier LUT8 -> 2b K1=4096 -> exact W8_XE K2=64` greedy / `K2=128` sampled + `forced_row_ids` preserving exact `TV == 0.0` `verify_tree_stochastic_multicandidate`, `4,096/4,096` `100.0000%` greedy match, `-362.5 MB/pass` vs. `HI6`). Prefer `ARCJET_LM_HEAD_2LVL=gpu` (`4`-stripe `dp4a`, `0` spills) over `cpu` on `Arc Pro 140T` (`33.1` vs `31.4 tok/s` real-chat, `402` vs `263 tok/s` `pp512`, `0.64s` vs `0.76s` TTFT).
     - Keep `ARCJET_DRAFT_PROVIDER=mtp` (`blk.40` `K=3`) as default for general open-`<think>` chat/coding; mount `DFlash2-Agent` sidecars as opt-in (`ARCJET_DRAFT_PROVIDER=auto`) for structured/copy-heavy regimes (`51.89` / `78.57 tok/s`).
6. **`TreeWY Verification`, `HCW_LAZY` Ping-Pong Discipline & `QSA_SKIP` Immutable-Capacity Rule (`v1.8` T03/T08 `364a14d` / `9f07bfd` / `87203ff`):**
   - **`HCW_LAZY` non-aliasing slots:** Never alias `prev_slot == active_slot` in `deltanet_tree_wy_lazy` (first-step and post-flush launches MUST pass `non_aliasing_prev_slot()` = `active_slot ^ 1u` with `lazy_Step == 0`).
   - **Unconditional `flush_lazy_deltanet_commit()` boundaries:** Flush lazy **Gated DeltaNet** state on turn end, conversation slot park/bind, **Prefix Checkpoint** capture/restore, non-tree fallback (including `<tool_call>` grammar activation entering `run_verify_batch()`), batched decode / batched speculative decode, `rewind_committed_tail()`, and mid-step error paths.
   - **Branching-tree MTP Head (`blk.40`) & EAGLE-3 Drafter state upkeep:** Track exact `mtp_kv_written` across cascade stages (`0` Stage 0 N-gram, `1` Stage 1.5 / **EAGLE-3 Drafter**, `fb_cnt` `blk.40` fallback), compact winning-branch `res_hc_dev` rows forward (`win_path[i] >= i`), and fill `[valid_mtp_end, new_mtp_seq)` via `plan_tree_mtp_kv_upkeep` before overwriting `h_backbone_last_dev_` so `blk.40` never hits KV holes. Align **EAGLE-3 Drafter** auxiliary state across multi-turn prefill/rewind (`push_eagle3_aux_aligned` / `sync_eagle3_to_pos`) to clear stale Turn-1 `async_fc` caches.
   - **`QSA_SKIP` immutable bound:** Gate `QSA_SKIP` (`pos0 + B <= 2048` **QSA Indexer** bypass) against **immutable `state_->max_context_rows()`**, NEVER dynamic `state_->max_seq_len()` (which starts `<= 2048` and grows dynamically up to `200K+` in `SlotPool`, leaving unpopulated `idx_k` holes once context exceeds `2,048` tokens).
   - **Scratch row caps & post-prefill `mixed_dev` safety:** Always cap calibration/scratch rows against `state_.gate_hc_rows()` (`63` under default `hc_fuse_up=1`, never hardcoded `64` — prevents a `32 KiB` `gate_hc_dev` overflow) and stage post-prefill outlier calibration through idle `state_.y_sub_dev`, never overwriting `state_.mixed_dev[0]` before `download_last_logits()`.
7. **`SlotPool` Speculative Clamping (`809,088 / 819,200`) & Tool & Loop Regression Gate (`v1.8` T07/T08 `b8817da` / `1e6c850`):**
   - Clamp every solo, tree, copy-block, and batched speculative verify width via `clamp_speculative_verify_rows(slot_base, slot_rows, seq_len, pool_rows, requested_m)` so unconsumed draft rows never cross a slot's extent or the `819,200`-row `SlotPool` ceiling (preventing the `809,088 / 819,200` boundary crash).
   - Run the automated 30-case **Tool & Loop Regression Gate** (`scripts/tool-and-loop-gate.py`, covering multi-turn tool calls, forced `64K–128K` KV-slot relocations, and `temp = 0.7` sampling) before every production deploy, requiring **`100%` valid tool-call JSON** and **`0` unclosed `<think>` blocks or repetition loops**.

---

## 5. Architectural Boundaries, Security & Build Hygiene

1. **Strict layer boundary: zero `Qwen4` symbols in `src/runtime/` or `src/kernels/`.**
   - `src/runtime/` and `src/kernels/` are model-agnostic reusable Intel Xe primitives (for future LLMs and v2 DiT frontends). All Qwen4 topology, layer schedules, and tensor names live strictly under `src/models/qwen4_35b_a3b/`.
2. **Zero virtual dispatch in hot loops.**
   - Virtual interfaces (`InferenceEngine`) exist only at the coarse request/session boundary (`src/server/` -> `src/models/`). Per-layer and per-token loops use direct concrete calls and static/template dispatch.
3. **Overflow-safe binary & network parsing (caught in T02, T03, T06 reviews).**
   - Guard all offset/size arithmetic in `gguf_reader`, `format_io`, `ajdump`, and `manifest_loader` against `uint64_t` overflow and out-of-bounds reads.
   - Enforce HTTP server resource caps: `30s` socket read deadline and `128` max concurrent connections.
4. **Zero-warning C++20 builds (`-Werror`).**
   - Every commit MUST pass `./scripts/build-local.sh -DCMAKE_CXX_FLAGS="-Werror"` on macOS AND clean Release GPU build on Linux with zero warnings under `-Wall -Wextra -Wpedantic`.
5. **Cross-platform macOS Clang / Linux GCC 13 (`ARCJET_ENABLE_GPU=ON`) build & test parity.**
   - Configure Linux GPU builds with `-DARCJET_ENABLE_GPU=ON -DARCJET_X86_V3=ON -DARCJET_OCLOC_DEVICE=<target>` (default `arl-h`) so `AVX2`/`AVX-VNNI` (`x86-64-v3`) codegen and AOT kernel targets match production silicon.
   - Audit `#ifdef ARCJET_ENABLE_GPU` blocks for variable/lambda declaration order, and branch GPU-entry unit tests on `#ifdef ARCJET_ENABLE_GPU` when CPU-only builds return `ErrorCode::UNSUPPORTED` while GPU builds validate arguments and return `ErrorCode::INVALID_ARGUMENT`.
   - Annotate custom test `operator new` / `operator delete` overrides (`ScopedAllocCounter` zero-allocation tests) with `__attribute__((noinline))` so GCC 13 `-O3` inlining does not trigger `-Werror=mismatched-new-delete`.
   - Avoid brittle strict boundary comparisons on `std::normal_distribution` draws, whose libc++ (macOS) and libstdc++ (GCC 13 Linux) algorithms produce different sequences from identical PRNG seeds.

---

## 6. GPU Operations, Review & Honesty Rules

1. **Single GPU Lock (`flock /tmp/arcjet-gpu.lock`).**
   - On single-iGPU hosts, wrap GPU benchmarks and container smoke/soak runs with `flock -x /tmp/arcjet-gpu.lock` so only one GPU workload executes at a time.
2. **Slim Production Image (`< 550 MB`, zero oneAPI/SYCL/MKL bloat) & Safe Shell Pipes.**
   - `arcjet-prod:latest` MUST copy only `*_${ARCJET_OCLOC_DEVICE}.bin` into `/app/xe_bins/`, pass `0` non-allowlisted GRF spills across all ELF64 `.ze_info` sections, and link zero `sycl`, `oneapi`, `mkl`, or `ipex` runtime libraries.
   - **Shell script rule:** Never combine a pipeline with a heredoc on the same stdin (`producer | python3 - <<'EOF'` overrides fd 0 with the heredoc and silently feeds empty data to `sys.stdin`); stage binary streams to a trap-cleaned temp file and pass its path as `sys.argv[1]`.
3. **Strict Honesty & Verbatim Evidence.**
   - Every speed or parity claim MUST be backed by reproducible hardware measurements (see [docs/benchmarks.md](docs/benchmarks.md)).
   - Never fabricate or extrapolate numbers; anything skipped or unmeasured MUST be explicitly labeled as unverified.
