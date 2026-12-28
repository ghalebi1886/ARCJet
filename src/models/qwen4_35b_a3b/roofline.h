#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "arcjet/format.h"
#include "arcjet/types.h"
#include "decode_graph.h"
#include "runner.h"

namespace arcjet::models::qwen4 {

/// Measured LPDDR5X STREAM ceiling on Intel Core Ultra 7 255H + Arc Pro 140T.
inline constexpr double kMeasuredStreamCeilingGBs = 93.51;

/// Necessary bytes per timed pipeline stage, derived directly from `.arcjet`
/// container metadata (`ArcjetModelConfig` + `ArcjetTensorDesc` table) and
/// the dynamic sequence shapes touched at runtime.
struct StageByteBudget {
  uint64_t embed_and_hc_init = 0;
  uint64_t engram_compute = 0;
  uint64_t hc_norm_and_proj = 0;
  uint64_t deltanet_proj = 0;
  uint64_t deltanet_seq = 0;
  uint64_t qsa_proj = 0;
  uint64_t qsa_seq = 0;
  uint64_t moe_gemv = 0;  // Decode active experts + router + shared, or prefill touched experts
  uint64_t moe_seq = 0;
  uint64_t lm_head = 0;
  uint64_t logits_copy = 0;

  // Diagnostic: K/V traffic under per-query-head GQA duplication (informational only;
  // `qsa_seq` holds the necessary unique bytes including norms/writes).
  uint64_t qsa_seq_unique_kv_bytes = 0;
  uint64_t qsa_seq_current_duplicated_bytes = 0;

  // T17 informational `qsa_seq` sub-stage rows (not added to `total_necessary()`):
  // prep = K/V append, idx_score = pooled indexer keys read once, idx_select = per-query score
  // read + byte-mask write, attn = unique K/V read (clamped to the budget for decode).
  uint64_t qsa_prep = 0;
  uint64_t qsa_idx_score = 0;
  uint64_t qsa_idx_select = 0;
  uint64_t qsa_attn = 0;

  uint64_t total_necessary() const noexcept {
    return embed_and_hc_init + engram_compute + hc_norm_and_proj + deltanet_proj + deltanet_seq +
           qsa_proj + qsa_seq + moe_gemv + moe_seq + lm_head + logits_copy;
  }
};

/// Derive necessary per-stage bytes for single-token decode (`M = 1`) at `seq_len`
/// from container metadata without hardcoded quant constants.
StageByteBudget derive_decode_stage_bytes(const ArcjetModelConfig& cfg,
                                          const std::vector<ArcjetTensorDesc>& tensors,
                                          uint32_t seq_len) noexcept;

/// Derive necessary per-stage bytes for a prefill pass of `num_tokens` starting at
/// `seq_offset` from container metadata.
StageByteBudget derive_prefill_stage_bytes(const ArcjetModelConfig& cfg,
                                           const std::vector<ArcjetTensorDesc>& tensors,
                                           uint32_t num_tokens,
                                           uint32_t seq_offset = 0) noexcept;

/// Convenience helpers that open an `.arcjet` container header/directory (metadata only,
/// no weight allocation) and compute the per-stage byte budget.
Result<StageByteBudget> derive_decode_stage_bytes_from_file(const std::string& arcjet_path,
                                                            uint32_t seq_len);
Result<StageByteBudget> derive_prefill_stage_bytes_from_file(const std::string& arcjet_path,
                                                             uint32_t num_tokens,
                                                             uint32_t seq_offset = 0);

/// Format the ADR-0004 Stage Bandwidth Budget table for decode (`M = 1`).
std::string format_decode_roofline_table(const DecodeStageProfile& prof,
                                         const StageByteBudget& bytes,
                                         double ceiling_gbs = kMeasuredStreamCeilingGBs);

/// Format the ADR-0004 Stage Bandwidth Budget table for prefill (`T = prof.num_tokens`).
std::string format_prefill_roofline_table(const PrefillStageProfile& prof,
                                          const StageByteBudget& bytes,
                                          double ceiling_gbs = kMeasuredStreamCeilingGBs);

/// Format runtime-verified arena page-size and MoE pages-touched-per-token telemetry.
std::string format_arena_locality_report(const WeightArenaTelemetry& tel);

/// Ticket 54 (v1.4 Roadmap #8): Paged QSA RadixCache telemetry & `USM_Device` KV pool-size
/// trimming recommendations (`ARCJET_KV_POOL_ROWS` headroom across Q8g32 vs NVFP4 vs FP16).
struct PagedKvRooflineMetrics {
  bool paged_kv_enabled = false;
  uint32_t total_pages = 0u;
  uint32_t pinned_pages = 0u;
  uint32_t cached_unpinned_pages = 0u;
  uint32_t free_pages = 0u;
  uint64_t shared_page_hits = 0ULL;
  uint64_t cow_tail_pages = 0ULL;
  uint64_t evicted_pages = 0ULL;
  uint64_t zero_copy_rows_saved = 0ULL;
  uint64_t bytes_per_row = 0ULL;
  uint64_t zero_copy_bytes_saved = 0ULL;
  uint32_t recommended_q8g32_rows = 0u;
  uint32_t recommended_nvfp4_rows = 0u;
};

/// Compute paged KV roofline metrics and `ARCJET_KV_POOL_ROWS` trimming recommendations for a given
/// `USM_Device` KV memory budget (default 8 GiB headroom).
PagedKvRooflineMetrics derive_paged_kv_roofline(const ArcjetModelConfig& cfg,
                                                uint32_t total_pages,
                                                uint32_t pinned_pages,
                                                uint32_t cached_unpinned_pages,
                                                uint32_t free_pages,
                                                uint64_t shared_page_hits,
                                                uint64_t cow_tail_pages,
                                                uint64_t evicted_pages,
                                                bool paged_enabled,
                                                bool is_q8g32 = true,
                                                bool is_nvfp4 = false,
                                                uint64_t kv_budget_bytes = (8ULL << 30)) noexcept;

/// Format a human-readable paged QSA RadixCache & KV pool trimming report line.
std::string format_paged_kv_roofline_report(const PagedKvRooflineMetrics& m);

/// Read Intel GPU clock telemetry from `/sys/class/drm/card*/gt_*_freq_mhz` if available.
std::string read_gpu_clock_telemetry();

}  // namespace arcjet::models::qwen4
