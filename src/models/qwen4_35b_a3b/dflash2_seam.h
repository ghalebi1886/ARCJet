#pragma once

// Ticket 07 (v15): DFlash2 seam v2 -- block-draft request/result and pure-host gating policy.
//
// Why a v2 seam: the v1 DFlash2DraftProvider::propose_block(h_backbone, cur_tok, k, out_drafts)
// passes only the last backbone hidden pointer ([HC * D] FP32), caps K at 4 (runner kMaxDraftK)
// and has no way to receive the five target-layer taps, the anchor position, draft-KV updates or
// to return per-position candidate distributions.  DFlash2 needs:
//   * 5 tap tensors (layers 20/24/28/32/36 attention inputs = block input of target layer i+1),
//   * rows of taps to append to the drafter's own sliding-window KV ring,
//   * anchor token + absolute position,
//   * up to 7 proposals (block_size 8 = anchor + 7 masks), verified as M = 8 target rows,
//   * optional per-position top-k candidates + probabilities for lossless sampled verification.
//
// No runner call site is wired to v2 yet (the GPU provider is future work); a provider that
// implements only v1 keeps working unchanged because the new virtuals have safe defaults.

#include <cstdint>

#include "dflash2_config.h"

namespace arcjet::models::qwen4 {

inline constexpr uint32_t kDflash2MaxTaps = Dflash2Config::kNumTargetLayers;  // 5
inline constexpr uint32_t kDflash2MaxBlockDrafts = 7u;  // block_size 8 - anchor
inline constexpr uint32_t kDflash2MaxSelectorTopK = 16u;
inline constexpr uint32_t kDflash2NarrowMaxDrafts = 4u;  // runner kMaxDraftK (M <= 5 narrow verify)
inline constexpr uint32_t kDflash2MaxTapRows = 2048u;  // sliding-window context tap rows held per layer
inline constexpr uint32_t kDflash2MaxVerifyRows = kDflash2MaxBlockDrafts + 1u;  // 8 = anchor + 7 drafts
inline constexpr uint32_t kDflash2MaxVerifyTapRows = 33u;  // covers DFlash2 M<=8, TreeWY B<=16, copy-block M<=33
inline constexpr uint32_t kDflash2MaxConversationSlots = 8u;  // per-slot sliding-window KV rings

/// Input to one DFlash2 block proposal (seam v2).  Pointers are owned by the caller for the
/// duration of the call; a GPU provider may read device memory, a host reference reads host memory.
struct Dflash2BlockRequest {
  /// Target tap tensors; tap slot s is the attention input of backbone layer target_layer_ids[s]+1.
  /// Each tensor is row-major [tap_rows, hidden_size] FP32.  After the provider appends
  /// tap_rows rows to its draft KV ring it drafts from the anchor below.
  const float* taps[kDflash2MaxTaps] = {};
  uint32_t tap_count = 0u;
  uint32_t tap_rows = 0u;
  /// Optional absolute token position of each tap row (host array [tap_rows]); nullptr means the
  /// provider uses its own running position counter (contiguous from its current sequence length).
  const uint32_t* tap_positions = nullptr;
  /// Last committed token (the next verify anchor) and its absolute position (also the block
  /// position of slot 0: block positions are anchor_position .. anchor_position + 7).
  uint32_t anchor_token = 0u;
  uint32_t anchor_position = 0u;
  /// Requested proposal count, clamped to [1, min(7, provider.max_block_drafts())].
  uint32_t max_drafts = 0u;
  /// Greedy draft walk (true) or sampled candidate walk (false; requires candidate support).
  bool greedy = true;
  float temperature = 0.0f;
  /// Optional per-request RNG seed for sampled candidate walk (0 = provider default seed).
  uint32_t sample_seed = 0u;
};

/// Result of one DFlash2 block proposal.
struct Dflash2BlockResult {
  uint32_t count = 0u;
  uint32_t tokens[kDflash2MaxBlockDrafts] = {};
  /// Optional candidate support for lossless sampled verification.  candidate_count == 0 means
  /// the proposal is deterministic (greedy) or candidates are unsupported.
  uint32_t candidate_count = 0u;
  uint32_t candidates[kDflash2MaxBlockDrafts][kDflash2MaxSelectorTopK] = {};
  float probs[kDflash2MaxBlockDrafts][kDflash2MaxSelectorTopK] = {};
  /// v1.9 T03 + v3.0 TV == 0.0 fix: Per-position pre-sample draft confidence probability in
  /// [0, 1], exported for pre-verify adaptive confidence truncation (`M=8 -> M*`). In sampled
  /// mode this MUST be the pre-sample selector maximum `max_c probs[i][c]` (independent of the
  /// realized drawn `tokens[i]`, preventing the proven TV = 0.1343 post-sample truncation leak);
  /// in greedy mode it is the post-head top-K (`K = selector_top_k`) relative softmax probability
  /// of `tokens[i]` over the candidate shortlist. Default zeroed / false for legacy callers.
  float top1_probs[kDflash2MaxBlockDrafts] = {};
  bool has_top1_probs = false;
};

/// Clamp a requested block draft count to [1, min(capacity, 7)]; 0 when no draft is allowed.
inline uint32_t dflash2_clamp_drafts(uint32_t requested, uint32_t capacity) noexcept {
  if (requested == 0u || capacity == 0u) return 0u;
  uint32_t cap = (capacity < kDflash2MaxBlockDrafts) ? capacity : kDflash2MaxBlockDrafts;
  return (requested < cap) ? requested : cap;
}

/// Pure-host gating decision for using DFlash2 on a step (mirrors the runner's draft dispatch:
/// grammar/lookup deterministic drafts win; wide verify is required for K > 4 because the narrow
/// verify buffers cap M = K + 1 at 5).
struct Dflash2StepPlan {
  bool use_v2 = false;
  uint32_t drafts = 0u;        // proposals to request (M = drafts + 1 verify rows)
  const char* reason = "";     // short reason for logs/tests
  uint32_t verify_rows() const noexcept { return drafts + 1u; }
};

Dflash2StepPlan plan_dflash2_step(bool provider_ready,
                                  bool provider_wants_taps,
                                  bool lookup_hit,
                                  bool constrained,
                                  bool wide_verify_available,
                                  uint32_t max_remaining_tokens,
                                  uint32_t runner_max_drafts,
                                  uint32_t requested_drafts = kDflash2MaxBlockDrafts) noexcept;

}  // namespace arcjet::models::qwen4
