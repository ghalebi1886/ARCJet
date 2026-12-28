#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "arcjet/depth_allocator.h"
#include "arcjet/engine_iface.h"
#include "arcjet/engram_prefetch.h"
#include "arcjet/parity.h"
#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"
#include "decode_graph.h"
#include "dflash2_gpu.h"
#include "hessian_capture.h"
#include "imatrix_capture.h"
#include "mtp_runner.h"
#include "prefix_disk_cache.h"
#include "prefix_plan.h"
#include "slot_pool.h"
#include "state.h"
#include "weights.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_device_session.h"
#include "ze_module.h"

namespace arcjet::models::qwen4 {

/// Ticket 43: Resolve effective prefill `max_chunk` (`64..4096`, default `2048`) from
/// `ARCJET_PREFILL_CHUNK`, `max_seq_len`, and whether compact QSA scratch is active.
uint32_t resolve_prefill_max_chunk(const char* env_chunk,
                                   uint32_t max_seq_len,
                                   bool compact_qsa = true) noexcept;

/// v1.9: Compute effective prefill chunk size from hardware `hw_max_chunk` and optional
/// scheduler `cap` (`0` = uncapped solo default). When `align64` is true and `cap < hw_max_chunk`,
/// rounds `cap` down to a 64-token multiple clamped to `>= 64` (preserving chunk64 bit-exactness).
uint32_t effective_prefill_chunk_size(uint32_t hw_max_chunk,
                                      uint32_t cap,
                                      bool align64) noexcept;

/// v1.9: Pure helper deciding whether one `decode_batch` request permits the two-level screened
/// LM head (`K2=64` greedy or `K2=128` bounded `top_k <= 128` sampled). Unbounded sampled
/// requests (`temp > 0` and `top_k == 0`, or `top_k > 128`, or `min_p > 0`) MUST return `false`
/// so exact full-vocab logits run with `TV == 0.0` (never truncating 248,192 tokens to `-INF`).
bool batch_row_allows_screened_logits(const GenerationRequest& req) noexcept;

/// Ticket 43: Strict boolean operator env parser (case-insensitive `1/true/on` vs `0/false/off`,
/// warning + `default_val` on unrecognized non-empty strings).
bool parse_runner_bool_env(const char* name, const char* raw, bool default_val) noexcept;

/// Ticket 43: Resolve number of Backbone layers executed per `prefill_continue()` turn
/// (`ARCJET_LAYERED_PREFILL=1` default ON, `ARCJET_PREFILL_LAYER_GROUP=8` default).
uint32_t resolve_prefill_layer_group(const char* env_layered,
                                     const char* env_group,
                                     uint32_t num_layers) noexcept;

/// v1.8 Review 1 (#2): True iff layer `l`'s pre-attention HC transition MUST apply layer `l-1`'s
/// deferred post-FFN combine. Tracks actual `prev_combined_explicit` so EAGLE-3 tap layers
/// `{1, 19, 37}` and `ARCJET_HETERO_MOE=1` layers NEVER suffer double `hc_combine`!
bool pre_attn_should_apply_deferred_combine(uint32_t l,
                                            uint32_t l_begin,
                                            bool prev_combined_explicit) noexcept;

/// v1.8 T08 Re-Review 2 (#1): Safe row count for 1-shot empirical TwoLevelScreenedHead top-32
/// outlier calibration, clamped to `min({T, 64, max_chunk, gate_hc_rows})` so `gate_hc_dev`
/// (`63` rows under default `hc_fuse_up=1`) NEVER overflows into `mixed_dev`!
uint32_t two_level_calib_take_rows(uint32_t T,
                                   uint32_t max_chunk,
                                   uint32_t gate_hc_rows) noexcept;

/// Ticket 43: Resolve `EngramOpenOptions` mode from `ARCJET_ENGRAM_MODE` and `LoadOptions::pin_engram_ram`.
/// Defaults to `direct_io = true` when `!opt_pin_engram_ram`, with `ARCJET_ENGRAM_MODE=mmap` opt-out.
struct ResolvedEngramMode {
  bool pin_in_ram = false;
  bool direct_io = true;
};
ResolvedEngramMode resolve_engram_open_mode(const char* env_mode,
                                            bool opt_pin_engram_ram) noexcept;

/// Ticket 45b: Resolve `ARCJET_BATCHED_SPEC_DECODE` (`1/true/on` -> true, `0/false/off` -> false,
/// unset/empty -> `default_val` = true, unrecognized -> warning + `default_val`).
bool resolve_batched_spec_decode(const char* env_val, bool default_val = true) noexcept;

/// v2.0 Speed Track S4: Resolve `ARCJET_FAST_BATCH_SPEC` kill switch (`1/true/on` default ON ->
/// upgraded v1.8/v1.9 fast batched speculative decode; `0/false/off` -> legacy path for NAS A/B).
bool resolve_fast_batch_spec_env(const char* env_val, bool default_val = true) noexcept;

/// v2.1 SPEC-1/SPEC-2: Resolve `ARCJET_V21_BATCH_SPEC` gate (default OFF after live Stage A
/// interleaved O-N-N-O on Arc Pro 140T showed round-by-round neural `v21::draft_batch` +
/// dummy-padded >16 buckets regressed B=4 decode 41.3 -> 36.5 tok/s, policy_spec_tok_s_4
/// 54.3 -> 25.8 tok/s; opt-in via `ARCJET_V21_BATCH_SPEC=1`).
bool resolve_v21_batch_spec_env(const char* env_val, bool default_val = false) noexcept;

/// v3.5: Resolve `ARCJET_BATCH_SPEC_ALLOCATOR` (`1/true/on` default ON -> multi-stream
/// heterogeneous draft depth allocator with `TV == 0.000`; `0/false/off` -> legacy behavior).
bool resolve_batch_spec_allocator_env(const char* env_val, bool default_val = false) noexcept;

/// v2.0 Speed Track S4: Resolved fast-path dispatch plan for `batched_speculative_decode_step`.
struct FastBatchSpecPlan {
  bool fast_enabled = false;
  bool use_fast_linear = false;
  bool use_fused_hc_norm = false;
  bool eliminate_redundant_dn_copies = false;
  Qwen4MtpRunner::BatchedHeadMode head_mode = Qwen4MtpRunner::BatchedHeadMode::kFullUnscreened;
  uint32_t head_k2 = 0u;

  uint64_t signature_bits() const noexcept;
};

FastBatchSpecPlan plan_fast_batch_spec(bool fast_enabled,
                                       uint32_t N_tot,
                                       uint32_t hidden_size,
                                       bool all_greedy,
                                       bool all_screened_sampled_ok,
                                       bool use_stochastic_draft,
                                       xe::gemv::TwoLevelHeadBackend tl_backend) noexcept;

/// v2.0 Speed Track S4: Pure host planner for single-submission batched `park_sequence` /
/// `unpark_sequence` GPU copies (fusing pending lazy DeltaNet flush, direct-from-shadow S copy,
/// `h_backbone_last`, and optional partial-layer `res_hc` into 1 command-list submission).
struct ParkCopyBatchPlan {
  bool needs_lazy_flush = false;
  bool direct_from_shadow = false;
  uint32_t num_copy_ops = 0u;
  uint32_t num_submissions = 1u;
  bool includes_h_backbone = false;
  bool includes_partial_res_hc = false;
};

ParkCopyBatchPlan plan_park_copy_batch(bool has_lazy_pending,
                                       bool shadow_parity_odd,
                                       uint32_t num_deltanet_layers,
                                       uint64_t h_backbone_bytes,
                                       uint64_t partial_res_hc_bytes) noexcept;

ParkCopyBatchPlan plan_unpark_copy_batch(uint64_t h_backbone_bytes,
                                         uint64_t partial_res_hc_bytes) noexcept;

/// v2.0 Speed Track S4: Lightweight vocab piece table + flat contiguous byte-trie greedy
/// longest-match encoder extracted from `.arcjet` embedded tokenizer metadata (drives
/// `classify_prompt_is_code_or_tool` and AgSpec prompt suffix shadows with zero server dependency,
/// zero string hashing / zero heap allocations during `encode()`, and vision placeholder fencing).
struct EmbeddedVocabTable {
  struct TrieNode {
    uint32_t first_edge = 0u;
    uint32_t token_id = UINT32_MAX;  // UINT32_MAX = non-terminal
    uint16_t edge_count = 0u;        // 0..256 sorted outgoing byte edges
    uint16_t pad = 0u;
  };

  EmbeddedVocabTable() { root_next.fill(0u); }
  EmbeddedVocabTable(const EmbeddedVocabTable&) = delete;
  EmbeddedVocabTable& operator=(const EmbeddedVocabTable&) = delete;
  EmbeddedVocabTable(EmbeddedVocabTable&&) = delete;
  EmbeddedVocabTable& operator=(EmbeddedVocabTable&&) = delete;

  std::vector<std::string> id_to_piece;
  std::array<uint32_t, 256> root_next{};  // O(1) first-byte dispatch from root (0 = absent)
  std::vector<TrieNode> trie_nodes;
  std::vector<uint8_t> trie_edge_bytes;
  std::vector<uint32_t> trie_edge_children;

  void build_trie();
  size_t trie_bytes() const noexcept {
    return sizeof(root_next) + trie_nodes.size() * sizeof(TrieNode) +
           trie_edge_bytes.size() * sizeof(uint8_t) +
           trie_edge_children.size() * sizeof(uint32_t);
  }
  bool encode(std::string_view text, std::vector<uint32_t>* out) const;
};

Result<std::shared_ptr<EmbeddedVocabTable>> parse_embedded_vocab_json(std::string_view json_text);
Result<std::shared_ptr<EmbeddedVocabTable>> load_embedded_vocab_from_arcjet(
    const std::string& arcjet_path);

/// Ticket 52 (v1.4): Pure host planner for `ARCJET_MOE_SUPERCHUNK` (default `0` = legacy
/// `max_chunk`; opt-in multiples of `u_micro = 512` up to `4096`, clamped to `max_seq_len` and
/// capped to `<= max_chunk` when `!compact_qsa` to preserve the ADR-0002 2 GiB scratch cap).
uint32_t resolve_moe_superchunk_size(const char* env_val,
                                     uint32_t max_chunk,
                                     uint32_t max_seq_len,
                                     bool compact_qsa = true) noexcept;

/// Ticket 52 (v1.4): Pure host capability check for `xe::gemm::matmul_f16_in` (`W4_XE`/`W8_XE`/
/// `Q8_0_XE` with `group_size in {32, 128}` and `K_pad % tile_k == 0`, or `FP16_XE` with `K_pad % 32 == 0`).
bool prefill_f16_in_supported(const xe::QuantMatrixView& W, uint32_t K_pad) noexcept;

/// Ticket 52 (v1.4): Opt-in `ARCJET_HYBRID_PREFILL_DECODE` parser (default OFF = false).
bool resolve_hybrid_prefill_decode(const char* env_val, bool default_val = false) noexcept;

/// Wave 2 Track W2-2: Pure host policy deciding whether pre-recorded `DecodeGraph`, `MtpRunner`,
/// `DFlash2`, and `BatchSpec` MUST be inhibited and torn down for the active KV/weight mode
/// (`NvFp4`, FWHT-rotated `Q8G32`, per-tensor FWHT rotations, or untied `[4096]` `ssm_norm`).
struct FastDecodeAndMtpPolicy {
  bool inhibit = false;
  bool effective_use_decode_graph = false;
};

inline FastDecodeAndMtpPolicy evaluate_fast_decode_and_mtp_policy(
    bool requested_use_decode_graph,
    KvQuantMode kv_quant,
    bool kv_smooth_fwht,
    bool has_any_tensor_rotation,
    bool has_any_untied_ssm_norm) noexcept {
  const bool inhibit = (kv_quant == KvQuantMode::NvFp4) ||
                       (kv_smooth_fwht && kv_quant == KvQuantMode::Q8G32) ||
                       has_any_tensor_rotation || has_any_untied_ssm_norm;
  return FastDecodeAndMtpPolicy{inhibit, !inhibit && requested_use_decode_graph};
}

/// Ticket 52 (v1.4): Pure host predicate for greedy decode_step_select routing
/// (`temperature <= 0 || top_k == 1 || top_p <= 0 || min_p > 1`).
bool decode_select_is_greedy(const GenerationRequest& req) noexcept;

/// Ticket 52 (v1.4): Sarathi-Serve hybrid chunked-prefill piggyback planner seam.
struct HybridPrefillPlan {
  uint32_t prefill_tokens = 0u;
  uint32_t decode_tokens = 0u;
  uint32_t total_tokens = 0u;
  bool piggybacked = false;
};
HybridPrefillPlan plan_hybrid_prefill_batch(uint32_t prefill_rem,
                                            uint32_t active_decodes,
                                            uint32_t token_budget) noexcept;

/// v1.8 Ticket 08 (Req 4): On-policy EAGLE-3 trace binary format (`AJTRAC01`) matching
/// `scripts/train-eagle3-onpolicy.py::inspect_ajtrac01` byte-for-byte.
struct AjTraceMtpTop3 {
  std::array<uint32_t, 3> ids{};
  std::array<float, 3> probs{};
};

struct AjTraceData {
  uint32_t prompt_len = 0u;
  uint32_t gen_len = 0u;
  uint32_t hidden_size = 0u;
  uint32_t aux_dim = 0u;  // 3 * hidden_size
  bool has_mtp = false;
  std::vector<uint32_t> tokens;           // [prompt_len + gen_len]
  std::vector<uint16_t> emb_f16;          // [(prompt_len + gen_len) * hidden_size]
  std::vector<uint16_t> aux_f16;          // [(prompt_len + gen_len) * aux_dim]
  std::vector<uint16_t> gen_hidden_f16;   // [gen_len * hidden_size]
  std::vector<AjTraceMtpTop3> mtp_top3;   // [gen_len] if has_mtp
};

/// Atomically write `AJTRAC01` binary trace file (`.tmp` + rename).
Result<void> write_ajtrac01(const std::string& path, const AjTraceData& trace);

/// Ticket 43 / T41 zero-conflict seam: evaluates to `false` before T41 merges and automatically
/// activates `Qwen4Weights::can_reload_in_place` + `reload_in_place` once T41 merges.
template <typename W>
concept HasInPlaceWeightReload = requires(W& w, const W& cw, const std::string& p, bool m) {
  cw.can_reload_in_place(p, m);
  w.reload_in_place(p, m);
};

/// Per-stage GPU timing breakdown for prefill chunks via Level Zero global timestamps.
struct PrefillStageProfile {
  double embed_and_hc_init_us = 0.0;
  double engram_wait_and_copy_us = 0.0;
  double engram_compute_us = 0.0;
  double hc_norm_and_gemm_us = 0.0;
  double deltanet_gemm_us = 0.0;
  double deltanet_seq_us = 0.0;
  double qsa_gemm_us = 0.0;
  double qsa_seq_us = 0.0;  // == qsa_prep_us + qsa_idx_score_us + qsa_idx_select_us + qsa_attn_us
  double qsa_prep_us = 0.0;        // QKV norm/RoPE/KV append + indexer Q/K update
  double qsa_idx_score_us = 0.0;   // indexer score sweep over pooled keys
  double qsa_idx_select_us = 0.0;  // top-block selection -> visible mask
  double qsa_attn_us = 0.0;        // sparse attention + output gate
  double moe_gemm_us = 0.0;
  double moe_seq_us = 0.0;
  double lm_head_us = 0.0;
  double gpu_total_us = 0.0;
  double host_wall_us = 0.0;
  uint32_t num_tokens = 0;
};

/// Ticket 32a (ADR-0005): one resident conversation: a row range of the KV pool plus what is needed to
/// resume it. The BOUND slot's live history / length are authoritative in `Qwen4State`; a slot's copy
/// here is synced when the engine leaves it.
struct ConversationSlot {
  int id = -1;
  uint32_t base = 0;
  uint32_t rows = 0;
  std::vector<uint32_t> history;  // tokens whose KV rows [0, seq_len) are valid
  uint32_t seq_len = 0;
  uint32_t own_from = 0;          // end of the last complete message of its last prompt (slot_own_from)
  uint64_t last_use = 0;
  MtpSlotState mtp{};
  // v1.6 T07: per-slot INT8/HISA indexer watermarks (preserved across slot switches and trims).
  std::vector<uint32_t> qsa_i8_built_pools;
  std::vector<uint32_t> qsa_hisa_built_super;
  // SSD block ids of full blocks this slot's rows still match (streamed capture skips re-reading them).
  std::vector<uint64_t> disk_chain;
  uint32_t disk_chain_sections = 0;
  /// Ticket 32b: a request is in flight on this slot (prefilling, decoding, or parked between turns):
  /// never evicted, moved, relocated or reused in place by another request's placement.
  bool busy = false;
  /// Ticket 32b: a large SSD capture deferred to idle is still owed for this slot. The runner's
  /// `ssd_capture_pending_` is the bound slot's flag; it moves here when the engine leaves the slot.
  bool capture_owed = false;
  /// Ticket 02 (v1.6): exact pre-<think> prompt-end checkpoint not yet saved for this slot's current
  /// request. Per-slot so an interleaved peer bound to another slot cannot steal it.
  bool prompt_end_cp_pending = false;
  /// v1.8 Wave 4: collision-free DFlash2 KV-ring slot (`0..7`), or `-1` if unassigned.
  int dflash2_ring_slot = -1;
  /// V08 (ADR-0010 section 4): the images inside `history`. A prompt may reuse this slot's rows
  /// only up to where its own spans agree with these.
  arcjet::vision::SpanQuery vision{};
  /// v2.0 vision drafting: conversation 3-axis M-RoPE spans & decode offset (persisted across
  /// slot switches, park/unpark, batched decode, and multi-turn continuation).
  arcjet::vision::RopeState rope{};
};

/// Ticket 32b: a prompt read one chunk at a time, so the scheduler can run other requests between
/// chunks. The chunk boundaries and checkpoint targets are exactly those of the one-call prefill.
struct PrefillCursor {
  bool active = false;
  std::vector<uint32_t> tokens;
  std::vector<std::pair<uint32_t, bool>> targets;  // (position, pin) sorted, unique
  size_t tidx = 0;
  uint32_t cursor = 0;
  uint32_t total = 0;
  bool align64 = false;
  bool short_tail = false;
  uint32_t layer_cursor = 0;
  uint32_t chunk_len = 0;
  uint32_t chunk_stop = 0;
  bool chunk_hit_target = false;
  bool chunk_pin_at_stop = false;
  // v1.8 Wave 4: DFlash2 prefill tap capture window (persisted across mid-prefill park/unpark).
  bool dflash2_capture_active = false;
  uint32_t dflash2_capture_start = 0u;
  uint32_t dflash2_capture_end = 0u;
  // V05: the request's pictures. They travel with the cursor through park / unpark and slot
  // switches; empty for every text-only request.
  vision::VisionInput vision;
};

/// Ticket 32b: everything a request in flight needs to continue after another request used the engine.
/// The KV rows stay in its slot (never moved while busy); the recurrent arena (63 MiB) and the last
/// hidden state are parked by a device copy; host-side decoder state is copied.
struct ParkedSequence {
  int slot_id = -1;
  bool parked = false;
  bool recurrent_trimmed = false;  // true if unconsumed speculative tail was trimmed while parked
  void* dev = nullptr;  // device: recurrent arena bytes, then h_backbone_last bytes
  uint64_t dev_bytes = 0;
  std::vector<uint32_t> dn_conv_pos;
  uint32_t engram_conv_pos = 0;
  MtpParkedState mtp{};
  PrefillCursor prefill{};
  arcjet::vision::RopeState rope{};
};

/// Hardcoded zero-overhead 40-layer `Qwen4-35B-A3B` GPU forward-pass runner.
class Qwen4Runner {
 public:
  /// Owns a private device session (tests, tools): one runner per process, as before ticket 31.
  Qwen4Runner();
  /// Borrows a process-lifetime device session, so a model can be destroyed and the next one built
  /// on the same Level Zero context (model switching, ticket 31). The session must outlive the
  /// runner. Destroying the runner releases every device allocation it made (each component's
  /// destructor frees its own arenas through the session's allocator).
  explicit Qwen4Runner(runtime::ZeDeviceSession& session);
  ~Qwen4Runner();

  Qwen4Runner(const Qwen4Runner&) = delete;
  Qwen4Runner& operator=(const Qwen4Runner&) = delete;

  Result<void> load(const LoadOptions& opts);
  /// Ticket 43: pure non-mutating eligibility check for `< 4 s` in-place weight swap.
  /// Returns `ErrorCode::UNSUPPORTED` (or `INVALID_ARGUMENT`) without touching any engine state.
  Result<void> check_swap_weights_in_place(const LoadOptions& opts) const;
  bool can_swap_weights_in_place(const LoadOptions& opts) const {
    return check_swap_weights_in_place(opts).ok();
  }
  /// Ticket 43: fast `< 4 s` in-place weight swap preserving resident Engram + KV/scratch/MTP arenas.
  /// Returns `ErrorCode::UNSUPPORTED` without mutating state when ineligible.
  Result<void> swap_weights_in_place(const LoadOptions& opts);
  const WeightReloadReport& last_reload_report() const noexcept { return last_reload_report_; }
  uint32_t last_reload_total_arenas() const noexcept { return last_reload_total_arenas_; }
  Result<void> reset();

  // ---- V05 (ADR-0010): picture requests ----
  /// Attach the pictures of the next request: spans with absolute token indices into its prompt
  /// and the encoder rows (sum of tok_len x 2048 floats, in span order). Consumed by the next
  /// `prefill_begin`; a request that never arrives leaves nothing behind. Empty = text-only.
  void set_vision_input(vision::VisionInput in) { next_vision_ = std::move(in); }
  /// True while the bound request carries pictures (used for cache-capture gating and telemetry).
  bool vision_request_active() const noexcept { return !prefill_.vision.empty(); }
  /// Maximum concurrent picture conversations that fit inside the batched M-RoPE `pool_pos3`
  /// USM_Host budget (`>= 1` whenever the runner is loaded with Q8G32 KV and no vision refusal).
  uint32_t max_batched_vision_rows() const noexcept;
  /// Why this engine cannot serve a picture request, or an empty string when it can.
  std::string vision_refusal_reason() const;
  /// The bound conversation carried pictures: its live recurrent state must not be captured into a
  /// prefix checkpoint or an SSD entry. The cache keys do tell pictures apart (V08); the block stays
  /// because that capture path has not run with pictures on the NAS yet. Call before the
  /// end-of-request path.
  void mark_vision_state_not_reusable() noexcept { recurrent_live_ = false; }
  /// The reply is over: nothing of its pictures stays behind (the slot keeps its keys and angles).
  void end_vision_request() noexcept { prefill_.vision = vision::VisionInput{}; }
  /// Drop a deferred SSD capture owed by another conversation's slot. A picture request never
  /// captures its own rows, and must not write someone else's under its own tokens.
  void drop_pending_disk_capture() noexcept { ssd_capture_pending_ = false; }

  /// Run `T` tokens through the full Backbone, updating KV/DeltaNet/Engram caches, and
  /// writing the last token's FP32 logits (`[vocab_size]`) to `logits_out`.
  /// If `dump_out != nullptr`, captures intermediate activations for `dump_step` (0 or 1).
  Result<void> forward_tokens(const uint32_t* tokens,
                              uint32_t T,
                              std::vector<float>& logits_out,
                              parity::ParityDump* dump_out = nullptr,
                              int32_t dump_step = 0);

  /// Multi-turn prefix-cached prefill: reuses the longest matching cached prefix in GPU QSA KV
  /// cache + host-backed DeltaNet/Engram recurrent checkpoints (zero extra GPU VRAM), then
  /// prefills only the uncached suffix and snapshots recurrent state at `checkpoint_hints`.
  /// Writes the number of reused prefix tokens to `cached_tokens_out` (if non-null).
  Result<void> prefill_with_prefix_cache(const std::vector<uint32_t>& tokens,
                                         const std::vector<uint32_t>& checkpoint_hints,
                                         std::vector<float>& logits_out,
                                         uint32_t* cached_tokens_out = nullptr);

  // ---- Ticket 32b: chunked prefill and parking (several requests in flight) ----
  /// First part of `prefill_with_prefix_cache`: place / bind the slot, restore the best cached prefix
  /// and plan the chunks. Returns the tokens still to read (always >= 1).
  /// UNAVAILABLE = no room for this request's rows while other requests are in flight (retry later;
  /// nothing was changed).
  Result<uint32_t> prefill_begin(const std::vector<uint32_t>& tokens,
                                 const std::vector<uint32_t>& checkpoint_hints,
                                 uint32_t* cached_tokens_out = nullptr);
  /// Reads the next chunk of the prefill started by `prefill_begin` (the last chunk writes
  /// `logits_out`). Returns the tokens still to read (0 = done).
  Result<uint32_t> prefill_continue(std::vector<float>& logits_out);
  /// v1.9: Optional cap on prompt tokens processed per `prefill_continue()` chunk (`0` = uncapped).
  void set_prefill_chunk_cap(uint32_t max_tokens) noexcept { prefill_chunk_cap_ = max_tokens; }
  runtime::ZeContext& ze_context() noexcept { return ctx_; }
  /// Benchmarks only: the experts picked for `rows` rows by the last layer that ran.
  Result<std::vector<uint32_t>> download_expert_ids(uint32_t rows);
  uint32_t prefill_chunk_cap() const noexcept { return prefill_chunk_cap_; }
  /// v1.9: Monotonic allocation generation tracker for `ParkedSequence::dev` (ALWAYS active, ABA-safe).
  ParkedDevGenerationTracker& parked_dev_tracker() noexcept { return parked_gen_; }
  const ParkedDevGenerationTracker& parked_dev_tracker() const noexcept { return parked_gen_; }
  bool prefill_in_progress() const noexcept { return prefill_.active; }
  uint32_t prefill_layer_cursor() const noexcept {
    return prefill_.active ? prefill_.layer_cursor : 0u;
  }
  bool has_partial_layer_group() const noexcept {
    return prefill_.active && prefill_.layer_cursor > 0u;
  }
  /// Ticket 43: clear an aborted mid-chunk prefill (`0 < layer_cursor < L`) BEFORE
  /// `end_bound_sequence()` so partially mutated recurrent state is never marked `recurrent_live_`.
  void abort_partial_layer_group() noexcept;
  /// Ticket 43: lazily save/restore `state_.res_hc_dev` (`[chunk_len, FLAT]`) across mid-chunk
  /// sequence preemption (`park_sequence` / `unpark_sequence`).
  Result<void> park_partial_layer_res_hc(void** dev_io,
                                         uint64_t* cap_bytes_io,
                                         uint64_t* valid_bytes_out);
  Result<void> unpark_partial_layer_res_hc(const void* dev_src, uint64_t valid_bytes);
  void free_partial_layer_res_hc(void*& dev_io,
                                 uint64_t& cap_bytes_io,
                                 uint64_t& valid_bytes_io) noexcept;
  /// Tokens the bound request's prefill still has to read (0 when none is in progress).
  uint32_t prefill_remaining() const noexcept {
    return prefill_.active ? prefill_.total - prefill_.cursor : 0u;
  }
  /// The bound slot has a request in flight (call after `prefill_begin`): other requests' placement
  /// never evicts, moves or reuses it in place until `end_bound_sequence` / `end_parked_sequence`.
  void mark_bound_busy() noexcept;
  /// Park the bound request (its slot stays busy and resident) so another request can use the engine.
  /// When optional `partial_res_hc_*` pointers are provided and a mid-chunk layer group is active,
  /// batches the `res_hc_dev` save into the same single GPU command-list submission.
  Result<void> park_sequence(ParkedSequence* out,
                             void** partial_res_hc_dev_io = nullptr,
                             uint64_t* partial_res_hc_cap_io = nullptr,
                             uint64_t* partial_res_hc_valid_out = nullptr);
  /// Continue a parked request: bind its slot and put its recurrent and decoder state back.
  /// When `partial_res_hc_src != nullptr && partial_res_hc_valid_bytes > 0`, batches the
  /// `res_hc_dev` restore into the same single GPU command-list submission.
  Result<void> unpark_sequence(ParkedSequence& in,
                               const void* partial_res_hc_src = nullptr,
                               uint64_t partial_res_hc_valid_bytes = 0u);
  /// The bound request is over (finished or cancelled): its slot becomes an idle cache slot. A prefill
  /// still in progress is dropped (rows up to the last chunk read stay valid and reusable).
  void end_bound_sequence();
  /// A parked request is over without being continued (cancelled while waiting): its slot becomes idle
  /// and gives back its unused rows; its parked device copy is freed.
  void end_parked_sequence(ParkedSequence& p);
  /// Frees the device copy of a parked request (idempotent).
  void free_parked(ParkedSequence& p) noexcept;
  /// Ticket 32c + v1.9: one decode step for `M` (1..12) parked requests at once, each a different
  /// conversation: `tokens[i]` is fed to `seqs[i]` at its own position, `next_out[i]` gets its argmax.
  /// Every request stays parked (its slot rows and its parked recurrent copy are advanced in place).
  Result<void> batched_decode_step(ParkedSequence* const* seqs,
                                   const uint32_t* tokens,
                                   uint32_t M,
                                   uint32_t* next_out,
                                   Qwen4MtpRunner::BatchedProfile* prof = nullptr,
                                   bool need_logits = false,
                                   bool allow_screened_logits = true);
  Result<const float*> download_batched_logits_row(uint32_t row_idx,
                                                   bool require_exact_unscreened = false) {
    return mtp_runner_.download_batched_logits_row(row_idx, require_exact_unscreened);
  }
  bool batched_decode_ready() const noexcept {
    return !graph_and_mtp_inhibited_ && !weights_.has_hetero_moe() && loaded_ && max_slots_ > 1u &&
           mtp_runner_.is_ready();
  }

  /// Ticket 45b: Batched `M = 2..4` XMX `m16` speculative decode request & output descriptors.
  struct BatchedSpecRequest {
    ParkedSequence* parked = nullptr;
    uint32_t cur_token = 0u;
    const GenerationRequest* req = nullptr;
    std::mt19937_64* rng = nullptr;
    uint64_t max_remaining_tokens = 0ULL;  // 0 = unlimited
  };

  struct BatchedSpecOutput {
    std::vector<uint32_t> emitted;  // 1 .. 1 + accepted_k (stop-token / budget truncated)
    uint32_t drafted_k = 0u;
    uint32_t accepted_k = 0u;
    uint32_t raw_accepted_k = 0u;
    bool used_lookup = false;
    bool hit_stop_token = false;
  };

  bool batched_spec_decode_enabled() const noexcept { return batched_spec_decode_; }
  void set_batched_spec_decode(bool on) noexcept {
    batched_spec_decode_ = on;
    sync_batched_spec_ready_published();
  }
  bool batched_spec_decode_ready() const noexcept {
    return !graph_and_mtp_inhibited_ && !weights_.has_hetero_moe() && loaded_ &&
           batched_spec_decode_ && max_slots_ > 1u && mtp_runner_.is_ready() &&
           weights_.has_mtp() && batch_spec_.ready;
  }
  /// Ticket 45b: Single-pass 128-GRF XMX `m16` speculative decode across `M in {2, 3, 4}` parked
  /// sequences (`Twig` dynamic slot budget `N_tot in {8, 12, 16}`, `0 ms` `PromptLookupProposer` +
  /// batched `blk.40` neural draft, sequential-in-L3 read-only DeltaNet ping-pong into a single
  /// `2.0 MiB` scratch buffer, greedy & position-keyed Philox sampled verification, and post-verify
  /// `c_i = 1 + a_i` in-place commit).
  Result<void> batched_speculative_decode_step(const BatchedSpecRequest* reqs,
                                               uint32_t M,
                                               BatchedSpecOutput* outs);
  /// Ticket 45b: Trim `rollback_tokens` unconsumed speculative bonus tokens from `parked` (or the
  /// bound slot when `parked == nullptr`) on mid-queue stop-token hit or mid-stream cancellation.
  /// Ticket 45b + v2.1: Pure host byte-budget calculator for `BatchSpecWorkspace`'s primary
  /// `USM_Device` arena (`0 B` `USM_Host`, `~58.9 MiB < 64 MiB` at `kMaxTotalRows = 32`).
  static uint64_t batch_spec_workspace_bytes(const ArcjetModelConfig& cfg,
                                             uint32_t num_deltanet_layers) noexcept;
  /// v2.1 SPEC-1/SPEC-2: Pure host byte-budget calculator for `BatchSpecExtState`'s extended
  /// `N_tot = 32` QKV + DeltaNet 1-pass tape + compact K2=128 candidate device arenas (`<< 2 GiB`).
  static uint64_t batch_spec_ext_workspace_bytes(const ArcjetModelConfig& cfg,
                                                 uint32_t num_deltanet_layers) noexcept;
  void trim_unconsumed_slot_tail(ParkedSequence* parked, uint32_t rollback_tokens) noexcept;
  /// Ticket 32d: expected solo tokens/ms if `parked` (or bound slot when `parked == nullptr`) is in
  /// a hot greedy copy-block match; 0.0 otherwise. Pure host check.
  double sequence_copy_hot_rate(ParkedSequence* parked,
                                uint32_t cur_token,
                                const GenerationRequest& req);
  /// Slots with a request in flight (diagnostics).
  uint32_t busy_slots() const noexcept;
  /// A deferred large capture is owed by the bound slot or by an idle one (run them with
  /// `run_owed_captures` when no request is in flight).
  bool any_capture_owed() const noexcept;
  /// Writes every owed capture (binds each idle slot that owes one). Only when nothing is in flight.
  Result<void> run_owed_captures();

  /// Snapshot current recurrent state (DeltaNet + Engram conv1d) at `state_.seq_len()` into
  /// the bounded host-RAM checkpoint cache (at most `kMaxPrefixCheckpoints` entries).
  Result<void> save_prefix_checkpoint(bool pinned = false,
                                     bool allow_unaligned_turn_boundary = true);
  /// Ticket 02 (v1.6): at the first speculative decode step of a request, snapshot the recurrent
  /// state at the exact prompt end (the pre-<think> turn boundary) even when unaligned.

  /// SSD cold tier (ticket 16): capture the deepest RAM checkpoint that still matches the live
  /// history (plus up to 3 shallower ones, pinned first) together with its QSA KV/Indexer rows
  /// (D2H) and hand it to the background writer. Call between requests, never during decode.
  /// `allow_streamed = false`: a capture big enough for the streamed path is not done now; it returns
  /// Ok with `last_ssd_capture_deferred()` set so the caller can run it when idle (ticket 32a: the
  /// synchronous 120K capture took 4.3 s, delaying an immediate follow-up by that much).
  Result<void> spill_prefix_to_disk(bool allow_streamed = true);
  bool last_ssd_capture_deferred() const noexcept { return last_ssd_capture_deferred_; }
  /// A deferred capture of the bound conversation is still owed. It is cleared by any later
  /// spill_prefix_to_disk call and by reset(). plan_and_bind_slot runs it before the bound
  /// conversation is left (other conversation, eviction, move), so it is never lost to that.
  bool ssd_capture_pending() const noexcept { return ssd_capture_pending_; }
  /// Build (but do not submit) the SSD write job `spill_prefix_to_disk` would submit; `out->tokens`
  /// stays empty when there is nothing to capture (or it is already on SSD and skip_if_covered).
  Result<void> capture_disk_job(bool skip_if_covered, runtime::PrefixDiskWriteJob* out);
  runtime::PrefixDiskCache* disk_cache() noexcept {
    ensure_disk_cache_ready();
    return disk_cache_.get();
  }
  bool has_disk_cache() const noexcept {
    ensure_disk_cache_ready();
    return disk_cache_ && disk_cache_->is_open();
  }
  runtime::PrefixDiskStats disk_cache_stats() const;
  /// Wait until queued SSD writes are on disk.
  void flush_disk_cache();
  /// Close and re-open the SSD cache (index rebuilt by directory scan, as after a restart).
  Result<void> reopen_disk_cache();
  /// Tokens restored from SSD by the most recent prefix-cached prefill (0 = RAM/none).
  uint32_t last_ssd_restored_tokens() const noexcept { return last_ssd_restored_tokens_; }
  double last_ssd_restore_ms() const noexcept { return last_ssd_restore_ms_; }
  uint64_t last_ssd_restore_bytes() const noexcept { return last_ssd_restore_bytes_; }
  double last_ssd_capture_ms() const noexcept { return last_ssd_capture_ms_; }
  /// MTP prompt rows (slots) the most recent SSD restore put back into the MTP layer's KV arena
  /// (0 = none: no SSD restore, the entry had no MTP rows, or the rows are switched off).
  uint32_t last_ssd_mtp_slots_restored() const noexcept { return last_ssd_mtp_slots_restored_; }
  /// MTP slots the most recent `capture_disk_job` stored (0 = the job carried no MTP rows).
  uint32_t last_ssd_capture_mtp_slots() const noexcept { return last_ssd_capture_mtp_slots_; }
  /// Ticket 32a: block counts of the most recent streamed capture (all zero for the async path).
  const runtime::PrefixDiskStreamResult& last_ssd_stream() const noexcept { return last_ssd_stream_; }
  /// Tests / tools: use the streamed capture for every size.
  void set_force_streamed_capture(bool on) noexcept { force_streamed_capture_ = on; }
  /// Ticket 43: scoped preemption predicate polled between 2,048-token SSD blocks during idle capture.
  void set_active_stream_abort(runtime::PrefixDiskAbortFn fn) {
    active_stream_abort_ = std::move(fn);
  }
  /// Whether SSD entries carry / restore the MTP layer's prompt rows (ticket 21 follow-up).
  /// Default on; `ARCJET_KV_CACHE_MTP_ROWS=0|false|off` at `open_disk_cache` switches it off.
  /// Switching it off at run time (the verification control arm) restores entries without
  /// putting their MTP rows back and stops new jobs from carrying them.
  bool ssd_mtp_rows() const noexcept {
    ensure_disk_cache_ready();
    return ssd_mtp_rows_;
  }
  void set_ssd_mtp_rows(bool on) noexcept {
    ensure_disk_cache_ready();
    ssd_mtp_rows_ = on;
  }

  /// Zero-heap-allocation single-token decode step returning a direct pointer into
  /// `state_.logits_host()` (`[vocab_size]` FP32). Uses the static Pre-Recorded Decode Graph
  /// when available, falling back cleanly to regular command list execution otherwise.
  Result<void> decode_step_fast(uint32_t token_id, const float** logits_host_out);

  /// Single-token decode step with on-device GPU greedy argmax (copies only 8 bytes D2H
  /// when the pre-recorded decode graph is active, with deterministic lowest-ID tie-breaking
  /// and NaN guard matching the host sampler).
  Result<void> decode_step_greedy(uint32_t token_id,
                                  uint32_t* next_token_out,
                                  float* max_logit_out = nullptr,
                                  size_t* host_bytes_copied_out = nullptr,
                                  bool allow_hi4 = true);

  /// Single-token decode step with on-device GPU token selection (greedy argmax or top-K/top-P
  /// candidate extraction) producing bit-exact output matching `sample_logits_host` for the same
  /// `req` and `rng` state, with automatic lossless fallback when full logits are required.
  Result<void> decode_step_select(uint32_t token_id,
                                  const GenerationRequest& req,
                                  std::mt19937_64& rng,
                                  uint32_t* next_token_out,
                                  size_t* host_bytes_copied_out = nullptr);

  /// Exact host reference sampler (NaN/-Inf safe, lowest-ID tie-break, matching server::Sampler).
  static Result<uint32_t> sample_logits_host(const float* logits,
                                             size_t vocab_size,
                                             const GenerationRequest& req,
                                             std::mt19937_64& rng);

  /// Ticket 19 redraw: `sample_logits_host` over the masked logits (tokens the constraint refuses
  /// removed before top-k / temperature / top-p). Falls back to `constraint.fallback_token()` when
  /// no allowed token has a finite logit. Used only after the unmasked draw was refused.
  static uint32_t sample_logits_host_masked(const float* logits,
                                            size_t vocab_size,
                                            const GenerationRequest& req,
                                            std::mt19937_64& rng,
                                            const TokenConstraint& constraint);

  /// Copies the last decode step's logits (already on device) to the host and returns them
  /// (nullptr on failure). Only needed after a ticket-19 refusal on the on-device selection path.
  const float* download_last_logits();

  /// Run one instrumented decode step and populate per-stage Level Zero GPU timestamps.
  Result<void> profile_decode_step(uint32_t token_id,
                                   DecodeStageProfile& profile_out,
                                   const float** logits_host_out = nullptr);

  /// Run one instrumented decode step with explicit on-device selection mode (`FullLogits`,
  /// `Greedy`, or `TopK`).
  Result<void> profile_decode_step_select(
      uint32_t token_id,
      DecodeSelectMode mode,
      uint32_t top_k,
      bool compute_z_all,
      float inv_temperature,
      DecodeStageProfile& profile_out,
      xe::gemv::TokenSelectGreedyResult* greedy_out = nullptr,
      const xe::gemv::TokenSelectTopKOutput** topk_out = nullptr,
      const float** logits_host_out = nullptr);

  /// Run an instrumented prefill pass and populate per-stage Level Zero GPU timestamps.
  Result<void> profile_prefill_tokens(const uint32_t* tokens,
                                      uint32_t T,
                                      PrefillStageProfile& profile_out,
                                      const float** logits_host_out = nullptr);

  // ---- Ticket 32a: conversation slots (ADR-0005) ----
  /// Turn conversation slots on (`max_slots >= 2`) or off (1 = one conversation owns the whole pool,
  /// the pre-32a behaviour; the default for tools that drive the runner directly). Call after `load`.
  void enable_conversation_slots(uint32_t max_slots);
  /// The answer budget of the next `prefill_with_prefix_cache` (rows reserved = prompt + budget + 64).
  /// Unset (or 0 after a request): the request reserves the whole remaining pool.
  void set_next_request_budget(uint32_t max_new_tokens) noexcept { next_budget_ = max_new_tokens; }
  /// Track D (T36): optional per-request context cap (clamped to `state_.max_context_rows()`),
  /// e.g. 204,800 (`:200k`) when the server runs at `ARCJET_CTX_LEN=524288` (`:500k`).
  void set_next_request_context_cap(uint32_t max_context_tokens) noexcept {
    next_request_context_cap_ = max_context_tokens;
  }
  KvQuantMode kv_quant_mode() const noexcept { return state_.kv_quant_mode(); }
  uint32_t kv_pool_rows() const noexcept { return state_.arena_rows(); }
  uint32_t max_context_rows() const noexcept { return state_.max_context_rows(); }
  /// Tests: turn off the sticky base for new conversations (on by default).
  void set_sticky_new_slots(bool on) noexcept { sticky_new_slots_ = on; }
  /// Request finished: trim the bound slot to its used rows + slack so idle slots hold no answer budget.
  void finish_request_slot();
  SlotStats slot_stats() const;
  /// Test/diagnostic: the resident slots (the bound one synced first).
  std::vector<ConversationSlot> resident_slots();
  int bound_slot_id() const noexcept { return bound_slot_; }

  bool is_loaded() const noexcept { return loaded_; }
  bool is_decode_graph_ready() const noexcept {
    return !graph_and_mtp_inhibited_ && !weights_.has_hetero_moe() &&
           eagle3_trace_sink_ == nullptr && imatrix_capture_ == nullptr &&
           hessian_capture_ == nullptr && acts_dump_capture_ == nullptr &&
           !mtp_runner_.eagle3_loaded() && use_decode_graph_ && decode_graph_.is_ready();
  }
  bool has_mtp() const noexcept { return mtp_runner_.is_ready(); }
  bool has_dflash2_drafter() const noexcept {
    return dflash2_drafter_.ready() && mtp_runner_.dflash2_attached();
  }
  DraftProviderKind draft_provider_kind() const noexcept { return draft_provider_kind_; }
  uint32_t dflash2_draft_k() const noexcept { return mtp_runner_.dflash2_draft_k(); }
  const Dflash2GpuMemoryStats& dflash2_memory_stats() const noexcept {
    return dflash2_drafter_.memory_stats();
  }
  void set_mtp_config(const MtpConfig& cfg) noexcept { mtp_runner_.set_config(cfg); }
  const MtpConfig& mtp_config() const noexcept { return mtp_runner_.config(); }
  const MtpStats& mtp_stats() const noexcept { return mtp_runner_.stats(); }
  /// Ticket 21: is the MTP KV-only prompt pass active in this process?
  bool mtp_prompt_kv_enabled() const noexcept { return mtp_runner_.prompt_kv_enabled(); }
  void reset_mtp_stats() noexcept { mtp_runner_.reset_stats(); }
  /// v2.0 Speed Track S4: Attach optional vocab piece table + encoder callback for AgSpec prompt
  /// shadows (defaults to auto-loaded embedded `.arcjet` tokenizer metadata on `load()`).
  void set_shadow_piece_table(const std::vector<std::string>* id_to_piece,
                              PromptLookupProposer::ShadowEncodeFn encode_fn);
  /// v2.0 Speed Track S4: Classify prompt (`code/tool` vs `plain chat`) and ingest into
  /// `Qwen4MtpRunner::ingest_prompt(...)` (wired into `prefill_begin` and `forward_tokens`).
  PromptIngestStats ingest_prompt_tokens(const uint32_t* tokens, size_t count);
  bool last_prompt_is_code_or_tool() const noexcept {
    return mtp_runner_.last_prompt_is_code_or_tool();
  }
  const PromptIngestStats& last_prompt_ingest() const noexcept {
    return mtp_runner_.last_prompt_ingest();
  }
  const PromptLookupProposer& lookup_proposer() const noexcept {
    return mtp_runner_.lookup_proposer();
  }

  void maybe_save_prompt_end_checkpoint();

  Result<void> mtp_speculative_step_greedy(uint32_t cur_token,
                                           std::vector<uint32_t>& emitted_out) {
    if (prefill_.vision.empty()) maybe_save_prompt_end_checkpoint();  // V05: never for a picture
    const uint32_t pos0 = state_.seq_len();
    const uint64_t drafted_before = mtp_runner_.stats().total_drafted;
    const uint64_t tree_steps_before = mtp_runner_.stats().tree_steps;
    auto res = mtp_runner_.speculative_step_greedy(cur_token, emitted_out);
    if (res.ok() && state_.seq_len() > pos0) {
      const uint64_t drafted = mtp_runner_.stats().total_drafted - drafted_before;
      last_verify_.slot_id = bound_slot_;
      last_verify_.pos0 = pos0;
      last_verify_.commit_n = state_.seq_len() - pos0;
      last_verify_.verify_m = static_cast<uint32_t>(drafted) + 1u;
      last_verify_.used_tree = (mtp_runner_.stats().tree_steps > tree_steps_before);
      last_verify_.used_tape = !last_verify_.used_tree &&
                               mtp_runner_.rollback_mode() == MtpRollbackMode::kPingPongTape &&
                               last_verify_.verify_m <= xe::seq::kDeltaNetTapeMaxRows;
    }
    return res;
  }

  Result<void> mtp_speculative_step_sample(uint32_t cur_token,
                                           const GenerationRequest& req,
                                           std::mt19937_64& rng,
                                           std::vector<uint32_t>& emitted_out) {
    if (prefill_.vision.empty()) maybe_save_prompt_end_checkpoint();  // V05: never for a picture
    const uint32_t pos0 = state_.seq_len();
    const uint64_t drafted_before = mtp_runner_.stats().total_drafted;
    const uint64_t tree_steps_before = mtp_runner_.stats().tree_steps;
    auto res = mtp_runner_.speculative_step_sample(cur_token, req, rng, emitted_out);
    if (res.ok() && state_.seq_len() > pos0) {
      const uint64_t drafted = mtp_runner_.stats().total_drafted - drafted_before;
      last_verify_.slot_id = bound_slot_;
      last_verify_.pos0 = pos0;
      last_verify_.commit_n = state_.seq_len() - pos0;
      last_verify_.verify_m = static_cast<uint32_t>(drafted) + 1u;
      last_verify_.used_tree = (mtp_runner_.stats().tree_steps > tree_steps_before);
      last_verify_.used_tape = !last_verify_.used_tree &&
                               mtp_runner_.rollback_mode() == MtpRollbackMode::kPingPongTape &&
                               last_verify_.verify_m <= xe::seq::kDeltaNetTapeMaxRows;
    }
    return res;
  }

  Result<void> mtp_forward_step_debug(uint32_t token_id,
                                      const float* h_in_host,
                                      float* h_out_host,
                                      float* logits_out_host) {
    return mtp_runner_.forward_step_debug(token_id, h_in_host, h_out_host, logits_out_host);
  }

  Result<void> mtp_verify_forced_draft_greedy_debug(uint32_t cur_token,
                                                    const std::vector<uint32_t>& forced_draft,
                                                    std::vector<uint32_t>& emitted_out,
                                                    uint32_t* accepted_out = nullptr) {
    return mtp_runner_.verify_forced_draft_greedy_debug(cur_token, forced_draft, emitted_out,
                                                        accepted_out);
  }

  /// Ticket 25: wide copy-block debug verify (1..32 forced drafts; needs the wide path active, the default).
  Result<void> mtp_verify_forced_copy_block_greedy_debug(uint32_t cur_token,
                                                         const std::vector<uint32_t>& forced_draft,
                                                         std::vector<uint32_t>& emitted_out,
                                                         uint32_t* accepted_out = nullptr) {
    return mtp_runner_.verify_forced_copy_block_greedy_debug(cur_token, forced_draft, emitted_out,
                                                             accepted_out);
  }
  bool mtp_copy_block_active() const noexcept { return mtp_runner_.copy_block_active(); }

  const ArcjetModelConfig& config() const noexcept { return weights_.config(); }
  const std::string& dtype_summary() const noexcept { return weights_.dtype_summary(); }
  bool has_hi4_lo4_lm_head() const noexcept { return weights_.has_hi4_lo4_lm_head(); }
  bool has_hi6_lm_head() const noexcept { return weights_.has_hi6_lm_head(); }
  bool has_proxy3_lm_head() const noexcept { return weights_.has_proxy3_lm_head(); }
  bool deltanet_state_bf16() const noexcept { return state_.deltanet_state_bf16(); }
  bool has_hadamard_w4() const noexcept { return weights_.has_hadamard_w4(); }
  bool has_qk_smooth_fold() const noexcept { return weights_.has_qk_smooth_fold(); }
  bool io_uring_weights_active() const noexcept;
  bool cb_events_active() const noexcept;
  uint64_t resident_device_bytes() const noexcept { return allocator_.total_device_bytes(); }
  uint64_t host_handoff_bytes() const noexcept { return allocator_.total_host_handoff_bytes(); }
  uint32_t seq_len() const noexcept { return state_.seq_len(); }
  /// Tokens the live request state holds: the prompt plus every decoded token that was fed back.
  const std::vector<uint32_t>& token_history() const noexcept { return state_.token_history(); }
  /// Prefill chunk size (tokens per forward_chunk) chosen at load.
  uint32_t max_prefill_chunk() const noexcept { return state_.max_chunk(); }
  /// Same value; name used by the SSD prefix-cache verify path (T16).
  uint32_t max_chunk() const noexcept { return state_.max_chunk(); }
  size_t prefix_checkpoint_count() const noexcept { return prefix_cache_.size(); }
  uint64_t prefix_checkpoint_host_bytes() const noexcept { return prefix_cache_.total_host_bytes(); }
  static constexpr size_t max_prefix_checkpoints() noexcept { return kMaxPrefixCheckpoints; }
  void set_deltanet_sigmoid_gate(bool v) noexcept { deltanet_sigmoid_gate_ = v; }
  void set_use_decode_graph(bool v) noexcept {
    requested_decode_graph_ = v;
    use_decode_graph_ = !graph_and_mtp_inhibited_ && v;
  }
  bool requested_use_decode_graph() const noexcept { return requested_decode_graph_; }
  bool graph_and_mtp_inhibited() const noexcept { return graph_and_mtp_inhibited_; }
  /// v1.8 T08 (Req 4): Attach/detach an `AjTraceData` sink for `--dump-eagle3-traces`.
  void set_eagle3_trace_capture(AjTraceData* sink, bool is_gen_step = false) noexcept {
    eagle3_trace_sink_ = sink;
    eagle3_trace_gen_step_ = is_gen_step;
  }
  /// v2.1 D01C: True iff loaded backbone layer `l` is a QSA attention layer (false = DeltaNet).
  bool layer_is_qsa(uint32_t l) const noexcept {
    return l < weights_.layers().size() && weights_.layers()[l].is_qsa;
  }
  /// v2.1 D01C: Attach/detach an `ImatrixCapture` sink for `--dump-imatrix`.
  /// When `nullptr` (100% of normal inference/prefill/scoring), adds zero GPU/host overhead.
  void set_imatrix_capture(ImatrixCapture* capture) noexcept { imatrix_capture_ = capture; }
  void set_hessian_capture(HessianCapture* capture) noexcept { hessian_capture_ = capture; }
  void set_acts_dump_capture(ActsDumpCapture* capture) noexcept { acts_dump_capture_ = capture; }

 private:
  template <typename W>
  Result<void> check_swap_weights_in_place_impl(const W& weights, const LoadOptions& opts) const;

  template <typename W>
  Result<void> swap_weights_in_place_impl(W& weights, const LoadOptions& opts);

  Result<void> forward_layer_group(const uint32_t* tokens,
                                   uint32_t T,
                                   uint32_t l_begin,
                                   uint32_t l_end,
                                   const uint32_t* full_history_override,
                                   bool compute_logits,
                                   std::vector<float>* logits_out,
                                   parity::ParityDump* dump_out,
                                   int32_t dump_step,
                                   PrefillStageProfile* prof_out,
                                   MtpPromptChunkInfo prompt_info);

  Result<void> forward_chunk(const uint32_t* tokens,
                             uint32_t T,
                             bool compute_logits,
                             std::vector<float>* logits_out,
                             parity::ParityDump* dump_out,
                             int32_t dump_step,
                             PrefillStageProfile* prof_out = nullptr,
                             MtpPromptChunkInfo prompt_info = {});

  Result<void> run_hc_mix(const HcLayerWeights& hc,
                          const float* res_hc_dev,
                          uint32_t T,
                          bool with_inject);

  /// Ticket 20: one HC transition = [optional combine] + norm + down + SiLU +
  /// up + mix. Uses the fused XMX chain when `plan_hc_prefill` allows it and
  /// falls back to the legacy launch sequence otherwise (decode, head, T < 64,
  /// unsupported dtypes), so both paths stay bit-identical to pre-T20.
  Result<void> run_hc_transition(const HcLayerWeights& hc,
                                 float* res_hc_dev,
                                 const float* y_sub_dev,
                                 uint32_t T,
                                 bool with_inject,
                                 bool elide_x_norm = false);

  static constexpr size_t kMaxPrefixCheckpoints = PrefixCheckpointCache::kDefaultMaxEntries;
  // 64-token alignment keeps both DeltaNet's C=32 chunkwise WY sub-chunks AND Xe GEMM's
  // M>=64 Split-K dispatch identical between full prefill and cached-suffix prefill (bit-exact).
  static constexpr uint32_t kPrefixChunkAlign = 64u;

  bool uses_chunk64_prefill_align() const noexcept;
  Result<uint32_t> restore_best_prefix_checkpoint(const std::vector<uint32_t>& new_tokens);

  // SSD cold tier helpers. Bump kEngineKvFormatVersion whenever KV/recurrent numerics or layout
  // change (kernels, quant paths) so stale files become a miss, never a wrong restore.
  static constexpr uint32_t kEngineKvFormatVersion = 1u;
  static constexpr size_t kMaxDiskSnapshotsPerEntry = 4u;
  Result<void> open_disk_cache(const LoadOptions& opts, uint32_t max_seq, uint32_t max_chunk);
  Result<void> open_disk_cache_sync(const LoadOptions& opts, uint32_t max_seq, uint32_t max_chunk);
  void ensure_disk_cache_ready() const noexcept;
  /// Sections (per QSA layer: K, V, Indexer raw-K, Indexer pooled-K) holding rows `[0, P)`.
  void disk_sections(uint32_t P, std::vector<runtime::PrefixDiskSection>* sections,
                     std::vector<uint8_t*>* dev_bases) const;
  /// Geometry of the four MTP-layer sections (K, V, Indexer raw-K, pooled Indexer-K) for
  /// `slots` raw rows and `pool_rows` pooled rows (same row sizes as the Backbone's QSA layers).
  void mtp_disk_sections(uint32_t slots, uint32_t pool_rows,
                         std::vector<runtime::PrefixDiskSection>* sections) const;
  /// K + V + Indexer raw-K + pooled Indexer-K bytes one QSA layer stores per token.
  uint64_t disk_layer_bytes_per_token() const noexcept;
  Result<uint32_t> restore_from_disk(const runtime::PrefixDiskMatch& m,
                                     const std::vector<uint32_t>& new_tokens);
  /// Ticket 02 (v1.6): restore an unaligned turn-end snapshot from the SSD cold tier (same path
  /// as restore_from_disk, without the 64-alignment refusal) and capture the exact turn-boundary
  /// checkpoint into the cold tier when it is small enough for the non-deferred path.
  Result<uint32_t> restore_from_disk_turn_boundary(const runtime::PrefixDiskMatch& m,
                                                   const std::vector<uint32_t>& new_tokens);
  Result<void> capture_turn_boundary_to_disk();
  /// Ticket 32a: where the capture's section rows live and how many MTP rows are real.
  struct CaptureLayout {
    std::vector<uint8_t*> bases;
    size_t n_main = 0;
    uint32_t n_sections = 0;
    uint32_t mtp_valid_slots = 0;
    uint32_t mtp_valid_pool = 0;
    uint32_t capture_pos = 0;
  };
  /// Captures below this many KV bytes keep the deploy #5 path (host copy + async write).
  static constexpr uint64_t kStreamedCaptureMinBytes = 256ULL << 20;
  /// A vouched block must end this many rows below the capture position (MTP slot P-1 etc.).
  static constexpr uint64_t kDiskChainMarginRows = 64u;
  Result<void> capture_disk_job_meta(bool skip_if_covered, runtime::PrefixDiskWriteJob* out,
                                     CaptureLayout* lay);
  Result<void> download_capture_data(const CaptureLayout& lay, runtime::PrefixDiskWriteJob* out);
  /// Known SSD chain of the bound slot (the legacy chain when slots are off).
  std::vector<uint64_t>& bound_disk_chain();
  uint32_t bound_disk_chain_sections() const;
  void set_bound_disk_chain_sections(uint32_t n);
  /// Forget chain blocks that reach past `pos` (rows from `pos` on are about to change).
  void trim_bound_disk_chain(uint32_t pos);

  // ---- Ticket 32a: conversation slots ----
  /// Reuse limits `restore_best_prefix_checkpoint` applies (shared with the slot planner).
  void reuse_limits(uint32_t total_len, uint32_t* max_reuse, uint32_t* align_mod) const;
  /// Choose / place / bind the slot for `tokens` before the prefix-cache restore runs.
  Result<void> plan_and_bind_slot(const std::vector<uint32_t>& tokens, uint32_t max_new_tokens,
                                  uint32_t max_slot_rows = 0u);
  /// Copy the bound slot's live history / length / MTP bookkeeping into its table entry.
  void sync_bound_slot();
  /// Bind slot `idx` (KV views, MTP views, graph invalidation when the base changes).
  Result<void> bind_slot_index(size_t idx);
  /// Drop checkpoints no resident conversation can pair with any more.
  void gc_checkpoints();
  /// Request-start miss inside the bound slot: zero its recurrent / MTP state, keep other slots.
  Result<void> reset_bound_slot();
  int slot_index(int id) const noexcept;

  // v1.8 Wave 4: DFlash2 GPU block drafter hooks, lifecycle, and collision-free ring ownership.
  struct Dflash2HookCtx {
    const Qwen4Weights* weights = nullptr;
    uint32_t* block_ids_dev = nullptr;
    xe::QuantMatrixView lm_head{};
    const uint32_t* lm_head_map = nullptr;
    uint32_t lm_head_rows = 0u;
  };
  static Result<void> dflash2_embed_hook(const xe::XeExecContext& exec,
                                         const uint32_t* token_ids_host,
                                         uint32_t count,
                                         float* out_hidden_dev,
                                         void* user);
  static Result<void> dflash2_lm_head_hook(const xe::XeExecContext& exec,
                                           const float* hidden_normed_dev,
                                           uint32_t count,
                                           float* logits_out_dev,
                                           uint32_t* out_vocab_size,
                                           const uint32_t** out_vocab_id_map_dev,
                                           void* user);
  Result<void> init_dflash2_provider(const LoadOptions& opts);
  void shutdown_dflash2_provider() noexcept;
  void disable_fast_decode_and_mtp() noexcept;
  uint32_t dflash2_ring_for_slot(int slot_id) noexcept;
  uint32_t dflash2_ring_for_bound_slot() noexcept;
  void release_dflash2_ring_slot(int slot_id) noexcept;
  void reset_all_dflash2_rings() noexcept;

  bool loaded_ = false;
  LoadOptions loaded_opts_{};
  bool deltanet_sigmoid_gate_ = true;  // Real Qwen4-35B-A3B uses sigmoid(z) in build_norm_gated
  bool requested_decode_graph_ = true;
  bool use_decode_graph_ = true;
  bool graph_and_mtp_inhibited_ = false;
  DraftProviderKind requested_draft_provider_ = DraftProviderKind::kMtp;
  uint32_t requested_dflash2_k_ = 7u;
  bool deltanet_fused_prefill_ = true;
  bool qsa_compact_prefill_ = true;
  bool layered_prefill_ = true;
  bool batched_spec_decode_ = true;
  uint32_t prefill_layer_group_ = 8u;
  uint32_t moe_superchunk_ = 0u;
  bool qsa_hisa_ = false;
  bool qsa_indexer_i8_ = false;
  bool qsa_indexer_i8_verify_ = false;
  bool qsa_radix_topk_ = false;
  bool dn_state_bf16_ = false;
  bool prefill_shared_i8_ = false;
  bool kv_smooth_fwht_ = false;
  bool prefill_w4a16_ = true;
  bool hybrid_prefill_decode_ = false;
  runtime::PrefixDiskAbortFn active_stream_abort_{};
  PrefixCheckpointCache prefix_cache_{kMaxPrefixCheckpoints};
  std::unique_ptr<runtime::PrefixDiskCache> disk_cache_;
  runtime::PrefixDiskCacheConfig disk_cfg_{};
  bool kv_block_compress_ = false;
  mutable std::mutex disk_reopen_mu_;
  mutable std::thread disk_reopen_thread_;
  mutable Result<void> disk_reopen_status_ = Result<void>::Ok();
  uint32_t last_ssd_restored_tokens_ = 0;
  double last_ssd_restore_ms_ = 0.0;
  uint64_t last_ssd_restore_bytes_ = 0;
  double last_ssd_capture_ms_ = 0.0;
  uint32_t last_ssd_mtp_slots_restored_ = 0;
  uint32_t last_ssd_capture_mtp_slots_ = 0;
  runtime::PrefixDiskStreamResult last_ssd_stream_{};
  bool force_streamed_capture_ = false;
  bool last_ssd_capture_deferred_ = false;
  bool ssd_capture_pending_ = false;
  std::vector<uint64_t> legacy_disk_chain_;
  uint32_t legacy_disk_chain_sections_ = 0;
  uint32_t legacy_own_from_ = 0;  // slots off: slot_own_from of the last prompt (deferred-capture rule)
  // V08: the request's spans (derived in prefill_begin from the pictures the engine was handed,
  // with digests over their rows) and the spans of the conversation the live state belongs to.
  std::vector<arcjet::vision::KeySpan> request_spans_;
  arcjet::vision::SpanQuery live_vision_;
  bool ssd_mtp_rows_ = true;
  // Ticket 32a: conversation slots. `slots_.size() <= max_slots_`; empty while slots are off.
  uint32_t max_slots_ = 1u;
  std::vector<ConversationSlot> slots_;
  int bound_slot_ = -1;
  bool sticky_new_slots_ = true;
  int next_slot_id_ = 0;
  uint64_t slot_clock_ = 0;
  bool recurrent_live_ = true;  // the state arena holds the bound conversation's state at seq_len
  // Slots off (ARCJET_KV_SLOTS=1): one conversation, legacy flag; with slots on the flag is per-slot.
  bool prompt_end_checkpoint_pending_ = false;
  /// Ticket 02 (v1.6): metadata of the last solo speculative verify step, so an unconsumed
  /// committed tail can be rewound bit-exactly through the MTP runner's own pre-verify snapshot/tape.
  struct LastVerifyTail {
    int slot_id = -1;
    uint32_t pos0 = 0;
    uint32_t commit_n = 0;
    uint32_t verify_m = 0;
    bool used_tape = false;
    bool used_tree = false;
  } last_verify_{};
  uint32_t next_budget_ = 0;
  uint32_t next_request_context_cap_ = 0;
  uint32_t prefill_chunk_cap_ = 0u;  // v1.9: contended prefill chunk cap (0 = uncapped solo)
  ParkedDevGenerationTracker parked_gen_{};  // v1.9: always-active ABA generation tracker
  PrefillCursor prefill_{};  // ticket 32b: the bound request's prefill in progress
  vision::VisionInput next_vision_{};  // V05: pictures of the request that has not begun yet
  /// V05: the rows of a request whose prefill failed. A list whose final wait failed may still be
  /// running, so the rows it copies from are kept alive until the next chunk starts (by then the
  /// list has finished or was discarded by `prefill_cl_.reset()`).
  vision::VisionInput retired_vision_{};
  /// Ticket 32b: run the owed captures of idle slots except `keep` (the in-place target). Rebinds.
  Result<void> run_owed_captures_except(int keep);
  SlotStats slot_stats_{};
  // Declared before everything that uses the device so it is destroyed after all of it.
  std::unique_ptr<runtime::ZeDeviceSession> owned_dev_;  // null when the session is borrowed
  runtime::ZeContext& ctx_;
  runtime::ZeModuleCache& modules_;
  runtime::ZeArenaAllocator& allocator_;
  runtime::ZeDeviceSession& dev_;
  runtime::EngramPrefetcher engram_;
  runtime::GpuHostEvent prefill_engram_event_;
  runtime::PreRecordedCmdList prefill_cl_;
  runtime::PreRecordedCmdList park_cl_;
  bool prefill_cl_has_parked_dev_ = false;  // v1.9: true if uncached batched verify baked ParkedSequence::dev into prefill_cl_
  std::shared_ptr<const EmbeddedVocabTable> embedded_vocab_;
  const std::vector<std::string>* shadow_piece_table_ = nullptr;
  Qwen4Weights weights_;
  Qwen4State state_;
  Qwen4DecodeGraph decode_graph_;
  Qwen4MtpRunner mtp_runner_;
  DraftProviderKind draft_provider_kind_ = DraftProviderKind::kMtp;
  Dflash2GpuDrafter dflash2_drafter_;
  Dflash2HookCtx dflash2_hooks_{};
  uint32_t* dflash2_block_ids_dev_ = nullptr;
  std::array<int, kDflash2MaxConversationSlots> dflash2_ring_owner_{-1, -1, -1, -1, -1, -1, -1, -1};
  bool dflash2_cap_window_active_ = false;
  uint32_t dflash2_cap_window_start_ = 0u;
  uint32_t dflash2_cap_window_end_ = 0u;

  struct BatchSpecWorkspace {
    static constexpr uint32_t kMaxSeqs = Qwen4MtpRunner::kMaxBatchRows;
    static constexpr uint32_t kMaxRows = TwigBatchPlanner::kMaxTotalRows;

    runtime::ZeContext* ctx = nullptr;
    runtime::ZeArenaAllocator* allocator = nullptr;
    void* arena_dev = nullptr;
    uint64_t arena_bytes = 0ULL;
    uint32_t allocated_rows = 0u;
    bool ready = false;

    float* tmp_ssm_dev = nullptr;             // [num_v_heads, head_k_dim, head_v_dim] (2.0 MiB)
    float* tmp_dn_conv_dev = nullptr;         // [3, dn_cch] (96 KiB)
    float* tmp_ple_conv_dev = nullptr;        // [ple_hist, FLAT] (288 KiB)
    float* mtp_h_seq_dev = nullptr;           // [kMaxSeqs, FLAT]
    float* mtp_h_batch_dev = nullptr;         // [kMaxSeqs, FLAT]
    float* mtp_eh_cat_dev = nullptr;          // [kMaxSeqs * HC, 2 * D]
    float* saved_res_hc_final_dev = nullptr;  // [kMaxRows, FLAT]
    float* saved_ple_normed_dev = nullptr;    // [kMaxRows, FLAT]
    uint32_t dn_qkv_max_stride = 0u;
    std::vector<float*> saved_dn_qkv_dev;     // per layer [kMaxRows, dn_qkv_max_stride]
    std::vector<float*> saved_dn_k_dev;       // per layer [kMaxRows, dn_kdim]
    std::vector<float*> saved_dn_v_dev;       // per layer [kMaxRows, dn_vdim]
    std::vector<float*> saved_dn_gd_dev;      // per layer [kMaxRows, nvh]
    std::vector<float*> saved_dn_beta_dev;    // per layer [kMaxRows, nvh]
    float* verify_logits_dev = nullptr;       // [kMaxRows, vocab_size]
    uint32_t* selected_tokens_dev = nullptr;  // [kMaxRows]

    xe::gemv::TokenSelectScratch select_scratch{};
    runtime::PreRecordedCmdList draft_cl;
    runtime::PreRecordedCmdList commit_cl;

    BatchSpecWorkspace() = default;
    ~BatchSpecWorkspace() { shutdown(); }
    BatchSpecWorkspace(const BatchSpecWorkspace&) = delete;
    BatchSpecWorkspace& operator=(const BatchSpecWorkspace&) = delete;

    Result<void> init(runtime::ZeContext* ze_ctx,
                      runtime::ZeArenaAllocator* ze_alloc,
                      const Qwen4Weights& weights);
    void shutdown() noexcept;
  };
  BatchSpecWorkspace batch_spec_;
  arcjet::BatchedSpecReadyPublisher batch_spec_ready_pub_{};
  void sync_batched_spec_ready_published() noexcept {
    batch_spec_ready_pub_.set_ready(batched_spec_decode_ready());
  }
  xe::XeExecContext exec_{};
  // Ticket 52 (v1.4): Pre-allocated GPU Dual-Pivot token-select scratch (zero steady-state allocs).
  xe::gemv::TokenSelectScratch dual_pivot_scratch_{};
  uint32_t* dual_pivot_tok_dev_ = nullptr;
  WeightReloadReport last_reload_report_{};
  uint32_t last_reload_total_arenas_ = 0u;
  AjTraceData* eagle3_trace_sink_ = nullptr;
  bool eagle3_trace_gen_step_ = false;
  ImatrixCapture* imatrix_capture_ = nullptr;
  HessianCapture* hessian_capture_ = nullptr;
  ActsDumpCapture* acts_dump_capture_ = nullptr;
  std::vector<float> imatrix_host_scratch_;
  std::vector<float> calib_aux_host_scratch_;
  std::vector<uint32_t> calib_eids_host_scratch_;
  std::array<std::vector<float>, 3> eagle3_prefill_tap_bufs_{};
  std::array<bool, 3> eagle3_prefill_tap_valid_{false, false, false};
  // v1.8 Review 1 (#16): Pre-allocated scratch for hetero/EAGLE-3/trace + one-shot outlier calib.
  std::vector<float> hetero_mixed_scratch_;
  std::vector<float> hetero_cpu_out_scratch_;
  std::vector<uint32_t> hetero_eids_scratch_;
  std::vector<float> hetero_ewts_scratch_;
  std::vector<float> eagle3_aux_scratch_;
  std::vector<float> eagle3_gh_scratch_;
  std::vector<float> eagle3_emb_scratch_;
  bool two_level_outliers_calibrated_ = false;
  std::vector<float> two_level_calib_samples_;
  uint32_t two_level_calib_count_ = 0u;
  void maybe_calibrate_two_level_outliers(uint32_t T);
};

}  // namespace arcjet::models::qwen4

namespace arcjet {

/// Factory functions linked by `arcjet-server` (`src/server/main_server.cpp`).
std::shared_ptr<InferenceEngine> create_qwen4_engine();
std::shared_ptr<InferenceEngine> create_qwen4_engine(
    std::shared_ptr<runtime::ZeDeviceSession> session);

}  // namespace arcjet
