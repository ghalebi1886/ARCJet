# ARCJet

ARCJet is a dedicated C++20 inference engine targeting `Qwen4-35B-A3B` on Intel Arrow Lake-P Arc Pro 130T/140T graphics and unified LPDDR5X memory (reference hardware: Intel Core Ultra 7 255H + 64 GB LPDDR5X).

## Language

### Model Architecture

**Backbone**:
The 40-layer core transformer trunk of `Qwen4-35B-A3B` containing interleaved **Gated DeltaNet** and **Qwen Sparse Attention (QSA)** blocks paired with **MoE / Shared Expert** layers, excluding the **Engram (PLE)** table and **MTP Head**.
_Avoid_: Main trunk, base model, `-00001` split

**Engram (PLE)**:
The sparse 20B-parameter n-gram token embedding table injected at layer 2 via a gated dilated convolution, held either in pinned RAM or memory-mapped from NVMe storage.
_Avoid_: PLE table, per-layer embedding, n-gram sidecar, `-00002` split

**Hyper-Connection**:
The four-stream residual routing mechanism across every **Backbone** and **MTP Head** sub-block that mixes and injects parallel hidden streams instead of using a single residual path.
_Avoid_: Multi-stream residual, HC mixer, 4-stream skip

**Gated DeltaNet**:
The recurrent linear-attention block used in 30 of the 40 **Backbone** layers, maintaining a fixed-size state per sequence without a growing KV cache.
_Avoid_: Linear attention, SSM layer, Mamba block

**Qwen Sparse Attention (QSA)**:
The full-attention block used every fourth **Backbone** layer and in the **MTP Head**, pairing grouped-query attention with an output gate and **QSA Indexer** token selection.
_Avoid_: Full attention, sparse attention, GQA block

**QSA Indexer**:
The lightweight scoring stage inside **Qwen Sparse Attention (QSA)** that selects the top compressed key blocks within a fixed token budget for attention.
_Avoid_: Lightning indexer, block selector, KV pruner

**MoE / Shared Expert**:
The feed-forward block pairing 256 routed sparse experts (8 active per token) with one always-active gated shared expert at every **Backbone** and **MTP Head** layer.
_Avoid_: Sparse FFN, routed MLP, dense-plus-routed block

**MTP Head**:
The single-layer multi-token prediction module that drafts candidate future tokens from the **Backbone** state for batched speculative verification.
_Avoid_: Speculative draft model, draft head, sidecar predictor

**Distilled MTP Head**:
A drop-in weight replacement for the **MTP Head** trained via multi-step recursive teacher forcing on the **Backbone**'s own outputs so multi-token drafts achieve higher acceptance without altering verified output.
_Avoid_: Fine-tuned MTP, FastMTP model, custom draft checkpoint

**Block Drafter**:
The multi-layer parallel block-diffusion draft module tapped off five intermediate **Backbone** **Hyper-Connection** inputs that proposes an entire block of candidate future tokens in one matrix pass.
_Avoid_: Sidecar model, EAGLE drafter, parallel MTP

**Screened LM Head**:
An exact upper-bound or coarse-to-fine pre-filter over the full output vocabulary during verification and decode that skips full-precision row reads for tokens that cannot enter the winning top candidates.
_Avoid_: Approximate head, pruned output layer, lossy classifier

**Two-Level Screened LM Head**:
A two-stage coarse-to-fine **Screened LM Head** that scans the full vocabulary with a compact one-bit sign-plus-outlier pass, rescores survivors with a compact two-bit pass, and evaluates only the final top candidates at full precision, preserving exact greedy output and near-exact sampled distributions.
_Avoid_: Binary head, lossy shortlist, 1-bit head

**Single-Quant FP8 Pack**:
An **`.arcjet` Container** quantized once directly from FP8 or BF16 source tensors with MSE clipping and FP16 routers, avoiding the compounding accuracy loss of re-quantizing an already-quantized GGUF checkpoint.
_Avoid_: Re-packed GGUF, FP8 model, clean W4

**TreeWY Verification**:
Snapshot-free multi-branch speculative verification through **Gated DeltaNet**, **Engram (PLE)**, **Qwen Sparse Attention (QSA)**, and **MoE / Shared Expert** layers in a single read-only state pass, using deferred rank-1 replay on commit instead of a separate rollback sweep.
_Avoid_: Branch snapshot verify, recursive verify, tree rollback

**EAGLE-3 Drafter**:
A compact two-layer speculative draft model fed by unweighted four-stream **Hyper-Connection** mean taps from three **Backbone** depths, paired with hybrid N-gram suffix grafting to propose branching candidate token trees.
_Avoid_: Sidecar model, tiny LLM, third-party MTP

**Heterogeneous MoE Split**:
A zero-duplication split of each routed expert's intermediate width between GPU device memory and CPU hugepage memory so the GPU and CPU P-cores stream from unified LPDDR5X simultaneously.
_Avoid_: CPU offloading, weight duplication, hybrid spill

**Tool & Loop Regression Gate**:
An automated multi-turn long-context verification gate asserting valid tool-call JSON formatting, clean `<think>` termination, and zero repetitive reasoning loops across forced KV-slot relocations and sampled decoding.
_Avoid_: Chat smoke test, prompt sanity check

### Storage & Packing

**`.arcjet` Container**:
ARCJet's offline-packed, checksummed weight format built from GGUF or FP8/BF16 safetensors and arranged in **Xe-Tile Layout** for direct execution.
_Avoid_: Packed checkpoint, custom GGUF, runtime blob

**Xe-Tile Layout**:
A weight memory arrangement aligned to Intel Arc Xe-core subgroup and XMX matrix tiles to eliminate runtime bit-unpacking overhead.
_Avoid_: Repacked layout, subgroup-aligned weights, XMX format

### Runtime & Verification

**GPU Lock**:
The exclusive host-wide mutex required before any workload touches the NAS iGPU or allocates heavy GPU memory, ensuring only one benchmark or inference run executes at a time.
_Avoid_: Device mutex, NAS lock, `renderD128` lock

**Parity Gate**:
The numerical accuracy threshold requiring layer activations and greedy token outputs to match reference `llama.cpp` across every supported precision before any optimization is accepted.
_Avoid_: Accuracy check, cosine test, correctness gate

**Throughput Gates (`pp`/`tg`)**:
The measured prompt-processing (`pp`) and token-generation (`tg`) speed thresholds on the target NAS hardware required to accept a kernel or precision tier.
_Avoid_: Perf targets, tok/s goals, speed benchmarks

**Stage Bandwidth Budget**:
The per-stage record of GPU milliseconds, bytes necessarily read, and effective `GB/s` against the measured `93.51 GB/s` LPDDR5X ceiling that every speed claim must carry; a stage below `60 GB/s` is an opportunity, never a hardware limit.
_Avoid_: Roofline claim, perf profile, bandwidth estimate

**Time to First Token (TTFT)**:
Wall-clock latency from an HTTP request arriving at `arcjet-server` to the first streamed token, reported at a stated prefix-cache hit ratio and after both a warm and a cold container start.
_Avoid_: Latency, startup time, prefill speed

**Prefix Checkpoint**:
A snapshot of the recurrent state (Gated DeltaNet, Engram convolution rings) taken at a conversation boundary, so a later turn can reuse the matching prefix in the **Qwen Sparse Attention (QSA)** KV cache and prefill only its uncached suffix.
_Avoid_: KV cache save, context cache, session state

**Draft Vocabulary Head**:
A draft-only copy of a subset of the LM head's rows (a frequency-ranked **Draft Vocabulary**, plus an id map) that the **MTP Head** scores when proposing tokens; verification always scores the full LM head, so it changes only speed and acceptance, never output.
_Avoid_: Shadow head, pruned lm_head (when the full head is meant), draft head

**SSD Cold Tier**:
The persistent copy of the prefix cache on NVMe/SSD storage: content-addressed **KV Blocks** (2,048 tokens of QSA K/V and Indexer rows, shared across turns) plus on-disk **Prefix Checkpoints** that reference them. A request restores from it only when it reuses more tokens than the RAM tier; it survives eviction and server restarts, is capped at 50 GB and never writes below 25 GB free.
_Avoid_: swap, disk KV cache, session file

**KV Block**:
One immutable SSD file holding the QSA KV + Indexer rows for a fixed 2,048-token span of a conversation, named by a hash of its parent block, its tokens, and the model key (model, quant, kernel-binary hash); identical spans are written once.
_Avoid_: page, chunk (chunk means a prefill chunk)

**Prefix Match**:
How much of a request's prompt a perfect cache could reuse: the longest start it shares with one of the last four **lineages**, counted in tokens by the server itself (`/health.prefix_match`, `timings.prefix_match_tokens`). A lineage is a conversation the server remembers: its latest prompt plus the answer the server gave; a request that continues it replaces it, any other request starts a new lineage and drops the least recently used. It is a measuring stick, not a cache: what the engine really reused is the separate `cached_tokens` of that request, and the two differ on purpose (an interleaved side request can evict the engine's single-conversation cache while the match still sees the conversation).
_Avoid_: cache hit (that is `cached_tokens`), prefix hit ratio without saying which of the two

**Match End**:
The reason a **Prefix Match** stopped, one of eight values written on every request: `no_history`, `system_changed`, `edited`, `identical_prompt`, `reused_all`, `thinking_stripped` (the client re-sent the answer without its reasoning), `retokenized` (same text, other token ids) and `render_drift` (the answer re-rendered from the client's copy differs from what the model wrote; a known server-side loss, never counted as a client edit).
_Avoid_: miss reason, invalidation cause

**Prefill Keepalive**:
The bytes a streaming request receives while it waits for the engine or while the engine reads its prompt, before the first generated token: after one keepalive interval (`--keepalive-ms`, default 5 s) the response is committed and then pinged every interval (`event: ping` on the Anthropic route, an empty role chunk on the OpenAI route). It exists because a cold 200,000-token prompt takes minutes to read and clients with a byte-idle limit give up and retry. A request that finishes within one interval gets no keepalive and exactly the bytes it always got.
_Avoid_: heartbeat, early flush, progress event
