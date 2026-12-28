#pragma once

#include <cstddef>
#include <cstdint>

#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"

namespace arcjet::xe::gemv {

inline constexpr uint32_t kTokenSelectMaxTopK = 256u;
inline constexpr uint32_t kTokenSelectInvalidId = 0xFFFFFFFFu;
inline constexpr uint32_t kTokenSelectArgmaxGroups = 128u;
inline constexpr uint32_t kTokenSelectRadixGroups = 64u;

/// 8-byte greedy argmax result copied from device to host.
/// `token_id == kTokenSelectInvalidId` iff every unmasked logit in the vocabulary is NaN.
struct TokenSelectGreedyResult {
  uint32_t token_id = kTokenSelectInvalidId;
  float max_logit = 0.0f;
};
static_assert(sizeof(TokenSelectGreedyResult) == 8u,
              "TokenSelectGreedyResult must be exactly 8 bytes");

/// 8-byte candidate pair for on-device top-K selection.
struct TokenSelectCandidate {
  float logit = 0.0f;
  uint32_t id = 0u;
};
static_assert(sizeof(TokenSelectCandidate) == 8u,
              "TokenSelectCandidate must be exactly 8 bytes");

/// 16-byte header preceding the sorted candidate array in `TokenSelectTopKOutput`.
struct TokenSelectTopKHeader {
  uint32_t count = 0u;        // actual number of valid candidates (<= requested top_k)
  uint32_t total_valid = 0u;  // total non-NaN, > -inf unmasked logits in vocabulary
  float z_all_hi = 0.0f;      // full-vocab softmax sum high part (when compute_z_all=true)
  float z_all_lo = 0.0f;      // full-vocab softmax sum low compensation part
};
static_assert(sizeof(TokenSelectTopKHeader) == 16u,
              "TokenSelectTopKHeader must be exactly 16 bytes");

/// Fixed-capacity staging layout for on-device top-K selection (`16 + 256 * 8 = 2,064 B`).
/// For a given `top_k <= 256`, only `token_select_topk_copy_bytes(top_k)` bytes need to be copied.
struct TokenSelectTopKOutput {
  TokenSelectTopKHeader header{};
  TokenSelectCandidate candidates[kTokenSelectMaxTopK]{};
};

inline constexpr size_t token_select_topk_copy_bytes(uint32_t top_k) noexcept {
  const uint32_t clamped = (top_k > kTokenSelectMaxTopK) ? kTokenSelectMaxTopK : top_k;
  return sizeof(TokenSelectTopKHeader) +
         static_cast<size_t>(clamped) * sizeof(TokenSelectCandidate);
}

/// Counter-based Random123 Philox-4x32-10 output (bit-identical between CPU C++ and OpenCL C).
struct Philox4x32Out {
  uint32_t v[4]{};
};

/// Exact 10-round Philox-4x32 counter PRNG parameterized by 64-bit key `(seed_lo, seed_hi)` and
/// 128-bit counter `(c0, c1, c2, c3)` (e.g. `(seq_pos, subseq, elem_idx, stream_tag)`).
inline constexpr Philox4x32Out philox4x32_10(uint32_t seed_lo,
                                             uint32_t seed_hi,
                                             uint32_t c0,
                                             uint32_t c1,
                                             uint32_t c2 = 0u,
                                             uint32_t c3 = 0u) noexcept {
  constexpr uint32_t kM0 = 0xD2511F53u;
  constexpr uint32_t kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u;
  constexpr uint32_t kW1 = 0xBB67AE85u;

  uint32_t k0 = seed_lo;
  uint32_t k1 = seed_hi;
  uint32_t x0 = c0;
  uint32_t x1 = c1;
  uint32_t x2 = c2;
  uint32_t x3 = c3;

  for (uint32_t r = 0u; r < 10u; ++r) {
    const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(x0);
    const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(x2);
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
    const uint32_t lo1 = static_cast<uint32_t>(p1);
    const uint32_t nx0 = hi1 ^ x1 ^ k0;
    const uint32_t nx1 = lo1;
    const uint32_t nx2 = hi0 ^ x3 ^ k1;
    const uint32_t nx3 = lo0;
    x0 = nx0;
    x1 = nx1;
    x2 = nx2;
    x3 = nx3;
    k0 += kW0;
    k1 += kW1;
  }
  return {{x0, x1, x2, x3}};
}

/// Convert a 32-bit uniform word into an exact 23-bit IEEE-754 midpoint float strictly in `(0, 1)`
/// (`[2^-24, 1 - 2^-24]`), avoiding half-ULP round-up to `1.0f` and `0.0f`/`1.0f` singularities.
inline constexpr float philox_uniform_01(uint32_t r) noexcept {
  return static_cast<float>(r >> 9u) * (1.0f / 8388608.0f) + (0.5f / 8388608.0f);
}

/// Pre-allocated device scratchpad for zero-allocation steady-state on-device token selection.
/// Allocate once in `init()`, free ONLY after GPU completion (in `shutdown()` / destructor).
struct TokenSelectScratch {
  void* device_buf = nullptr;
  size_t device_bytes = 0;

  // Derived USM_Device sub-buffer views inside `device_buf`:
  float* argmax_part_val = nullptr;                   // [128]
  uint32_t* argmax_part_id = nullptr;                 // [128]
  uint32_t* argmax_part_valid = nullptr;              // [128]
  TokenSelectGreedyResult* greedy_out_dev = nullptr;  // [1] (8 B)

  uint32_t* radix_hist = nullptr;                     // [2048] (8 KiB)
  uint32_t* radix_state = nullptr;                    // [16]   (64 B; slot 15 = ST_NEED_GUMBEL)
  uint32_t* wg_eq_counts = nullptr;                   // [64]   (256 B)
  float* cand_val_tmp = nullptr;                      // [256]  (1 KiB)
  uint32_t* cand_id_tmp = nullptr;                    // [256]  (1 KiB)
  float* exp_part_hi = nullptr;                       // [64]   (256 B)
  float* exp_part_lo = nullptr;                       // [64]   (256 B)
  TokenSelectTopKOutput* topk_out_dev = nullptr;      // [1]    (2,064 B)
  uint32_t* pivot_state = nullptr;                    // [16]   (64 B, FlashInfer dual-pivot state)
  float* pivot_part_sums = nullptr;                   // [128*4] (2 KiB, dual-pivot mass partials)
};

/// Optional recording-time hook for registering mutable `uint32_t` scalar argument patches into a
/// `PreRecordedCmdList` without introducing a library dependency on `arcjet_cmdlist`.
struct TokenSelectMutablePatcher {
  void* user = nullptr;
  Result<uint64_t> (*next_cmd_id)(void* user) = nullptr;
  Result<void> (*register_u32)(void* user,
                               uint64_t cmd_id,
                               uint32_t arg_index,
                               const uint32_t* value_ptr) = nullptr;

  const uint32_t* inv_temp_bits = nullptr;
  const uint32_t* top_p_bits = nullptr;
  const uint32_t* top_k = nullptr;
  const uint32_t* seed_lo = nullptr;
  const uint32_t* seed_hi = nullptr;
  const uint32_t* seq_pos = nullptr;
  const uint32_t* subseq = nullptr;
  const uint32_t* num_updates = nullptr;
  const uint32_t* min_p_bits = nullptr;
};

/// `(dst_row, src_tok)` update pair for `token_select_update_dynamic_w4_rows`.
/// `src_tok == kTokenSelectInvalidId` masks `draft_vocab_map_dev[dst_row] = 0xFFFFFFFFu`.
struct DynamicW4RowUpdate {
  uint32_t dst_row = 0u;
  uint32_t src_tok = kTokenSelectInvalidId;
};
static_assert(sizeof(DynamicW4RowUpdate) == 8u, "DynamicW4RowUpdate must be 8 bytes (uint2)");

/// Preload the AOT `xe_token_select` OpenCL module into `exec.modules`.
Result<void> token_select_init(const XeExecContext& exec);

/// Allocate the tiny (~16 KiB) USM_Device scratchpad for on-device token selection.
Result<void> token_select_alloc_scratch(runtime::ZeContext* ctx, TokenSelectScratch& scratch);

/// Free the USM_Device scratchpad (must only be called after GPU sync / in shutdown).
void token_select_free_scratch(runtime::ZeContext* ctx, TokenSelectScratch& scratch) noexcept;

/// Append 2-stage deterministic GPU greedy argmax into `exec.cmd_list`.
/// Ignores NaN logits and masked entries (`vocab_map_dev != nullptr && vocab_map_dev[r] == 0xFFFFFFFFu`)
/// and breaks ties deterministically in favor of the smallest token ID.
/// Writes 8-byte `TokenSelectGreedyResult` to `scratch.greedy_out_dev`.
Result<void> token_select_argmax(const XeExecContext& exec,
                                 const float* logits_dev,
                                 uint32_t vocab_size,
                                 const TokenSelectScratch& scratch,
                                 const uint32_t* vocab_map_dev = nullptr);

/// Remap a selected subset index (`sel_dev[0]`, defaulting to `scratch.greedy_out_dev->token_id`)
/// over a compact subset head to a real vocabulary id: `out_dev[0] = map_dev[sel]` when `sel < map_size`.
Result<void> token_select_remap(const XeExecContext& exec,
                                const TokenSelectScratch& scratch,
                                const uint32_t* map_dev,
                                uint32_t map_size,
                                uint32_t* out_dev,
                                const uint32_t* sel_dev = nullptr);

/// Append exact deterministic GPU top-K candidate selection (`1 <= top_k <= 256`) into
/// `exec.cmd_list`. Excludes NaN, -Inf, and masked (`vocab_map_dev[r] == 0xFFFFFFFFu`) logits,
/// breaks ties by smallest token ID, and sorts the selected candidates in descending `(logit, -id)`
/// order into `scratch.topk_out_dev`.
/// When `compute_z_all` is true, additionally computes the full-vocabulary compensated FP32
/// partition function `sum exp((logit - max_logit) * inv_temperature)` into `header.z_all_{hi,lo}`.
Result<void> token_select_topk(const XeExecContext& exec,
                               const float* logits_dev,
                               uint32_t vocab_size,
                               uint32_t top_k,
                               const TokenSelectScratch& scratch,
                               bool compute_z_all = false,
                               float inv_temperature = 1.0f,
                               const uint32_t* vocab_map_dev = nullptr,
                               const TokenSelectMutablePatcher* patcher = nullptr);

/// Returns true when FlashInfer GPU Dual-Pivot Rejection Sampling is enabled via
/// `ARCJET_TOKEN_SELECT_DUAL_PIVOT` (default `true`; set `0/false/off` for legacy Gumbel-max).
bool token_select_dual_pivot_enabled() noexcept;

/// Append full position-keyed Philox-4x32-10 on-device stochastic sampling (`temperature > 0`,
/// `top_k`, `top_p`, `min_p`) writing `out_token_dev[0]` (4 B D2H, 0 B full-logit download).
/// Uses FlashInfer GPU Dual-Pivot Rejection Sampling on wide-vocab `top_p`/`min_p` when
/// `use_dual_pivot || min_p > 0.0f || token_select_dual_pivot_enabled()`.
Result<void> token_select_sample(const XeExecContext& exec,
                                 const float* logits_dev,
                                 uint32_t vocab_size,
                                 float temperature,
                                 uint32_t top_k,
                                 float top_p,
                                 uint32_t seed_lo,
                                 uint32_t seed_hi,
                                 uint32_t seq_pos,
                                 uint32_t subseq,
                                 const TokenSelectScratch& scratch,
                                 uint32_t* out_token_dev,
                                 bool use_wide_vocab_mode,
                                 const uint32_t* vocab_map_dev = nullptr,
                                 TokenSelectTopKOutput* out_active_probs_dev = nullptr,
                                 const TokenSelectMutablePatcher* patcher = nullptr,
                                 float min_p = 0.0f,
                                 bool use_dual_pivot = false);

/// Launch `SG = 8` on-GPU dynamic draft-vocab row updater: reads `num_updates` source rows
/// directly from `lm_head` (`W8_XE` or `Q8_0_XE` in `USM_Device`), quantizes each into symmetric
/// `g32` `W4_XE` at `draft_head` row `updates_dev[i].dst_row` (leaving fixed `draft_head.rows` and
/// Plane 2 `p2_offset` invariant!), and writes `draft_vocab_map_dev[dst_row] = src_tok`.
Result<void> token_select_update_dynamic_w4_rows(
    const XeExecContext& exec,
    const QuantMatrixView& src_w8_head,
    const QuantMatrixView& dst_w4_head,
    uint32_t* draft_vocab_map_dev,
    const DynamicW4RowUpdate* updates_dev,
    uint32_t num_updates,
    uint32_t launch_groups = 0u,
    const TokenSelectMutablePatcher* patcher = nullptr);

/// Pure CPU reference mirror of `token_select_sample` (exact Philox-4x32-10 counter schedule,
/// `0xFFFFFFFFu` `vocab_map` masking, `min_p` filtering, top-256 `Z_all` nucleus check,
/// FlashInfer Dual-Pivot Rejection Sampling for wide-vocab `top_p`/`min_p`, and `-Inf` fallback).
uint32_t token_select_sample_cpu_ref(const float* logits,
                                     uint32_t vocab_size,
                                     float temperature,
                                     uint32_t top_k,
                                     float top_p,
                                     uint64_t seed64,
                                     uint32_t seq_pos,
                                     uint32_t subseq = 0u,
                                     const uint32_t* vocab_map = nullptr,
                                     TokenSelectTopKOutput* out_active_probs = nullptr,
                                     float min_p = 0.0f,
                                     bool use_dual_pivot = false) noexcept;

}  // namespace arcjet::xe::gemv
