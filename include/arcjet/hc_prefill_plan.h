#pragma once

#include <cstdint>

#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"

namespace arcjet::xe {

/// Ticket 20 — plan for one Hyper-Connection prefill transition
/// (combine + grouped RMSNorm + INT8 encode -> down GEMM -> SiLU/split ->
///  up GEMM -> sigmoid gate + stream mix).
///
/// Pure host-side description: no GPU handle, no Level Zero call, so it is
/// unit-testable on a CPU-only build. The GPU dispatcher
/// (`xe::hc::prefill_mix`) and `Qwen4Runner` both gate on `fused`.
///
/// `k_segments` is the FIXED Split-K segmentation of the down projection. It
/// must not depend on `T`: the four partial sums are added in a fixed order by
/// the reduce kernel, so changing the segmentation changes the bits.
struct HcPrefillPlan {
  bool fused = false;        ///< true when the fused XMX chain may be used
  uint32_t k_segments = 0;   ///< fixed Split-K count for the down GEMM (4 when fused)
  uint32_t tile_k = 0;       ///< K tile implied by the weight group size
  uint32_t k_pad = 0;        ///< padded K of the down GEMM (= HC * D when fused)
  uint32_t launches = 0;     ///< kernel launches per transition (default fused chain)
};

/// Kernel launches of the pre-T20 unfused chain for one transition that also
/// performs the preceding HC combine (hc_combine + grouped_rms_norm +
/// prep_a_i8 + down GEMM + splitk reduce + silu/split + prep_a_i8 + up GEMM +
/// mix collapse). Kept here so tests can assert the fused chain is strictly
/// shorter.
inline constexpr uint32_t kHcLegacyLaunches = 9u;

/// Mirror of `gemm::tile_k_for_dtype` for the three Split-K capable dtypes.
inline uint32_t hc_tile_k(ArcjetDType dtype, uint32_t group_size) noexcept {
  switch (dtype) {
    case ArcjetDType::Q8_0_XE:
      return 32u;
    case ArcjetDType::W8_XE:
    case ArcjetDType::W4_XE:
      return (group_size == 0u) ? 32u : group_size;
    default:
      return 1u;
  }
}

/// Decide whether the fused chain applies to `w_down_inject` at `T` tokens.
///
/// The conditions are exactly the ones under which `gemm::matmul_f32` today
/// takes its Split-K branch (M >= 64, N <= 512, K_pad >= 2048, K_pad / tile_k
/// >= 8) plus the shape preconditions of the fused norm/encode kernel
/// (hc_count in {2, 4}, hidden_size % 4 == 0 and <= 2048). Anything else keeps
/// the legacy chain, so no supported configuration changes its bits.
inline HcPrefillPlan plan_hc_prefill(const QuantMatrixView& w_down_inject,
                                     uint32_t T,
                                     uint32_t hc_count,
                                     uint32_t hidden_size,
                                     uint32_t hc_lowrank) noexcept {
  HcPrefillPlan p{};
  if (T < 64u) return p;
  if (hc_count != 2u && hc_count != 4u) return p;
  if (hidden_size == 0u || (hidden_size & 3u) != 0u || hidden_size > 2048u) return p;
  const uint32_t flat = hc_count * hidden_size;
  if (w_down_inject.rows != hc_lowrank + hc_count) return p;
  if (w_down_inject.cols != flat) return p;
  if (w_down_inject.has_zero_point) return p;
  if (w_down_inject.dtype != ArcjetDType::W4_XE &&
      w_down_inject.dtype != ArcjetDType::W8_XE &&
      w_down_inject.dtype != ArcjetDType::Q8_0_XE) {
    return p;
  }
  const uint32_t gs = (w_down_inject.dtype == ArcjetDType::Q8_0_XE)
                          ? 32u
                          : ((w_down_inject.group_size == 0u)
                                 ? 32u
                                 : static_cast<uint32_t>(w_down_inject.group_size));
  if (gs != 32u && gs != 128u) return p;
  const uint32_t tile_k = hc_tile_k(w_down_inject.dtype, gs);
  if ((flat % tile_k) != 0u) return p;
  if (w_down_inject.rows > 512u) return p;
  if (flat < 2048u || (flat / tile_k) < 8u) return p;

  p.fused = true;
  p.k_segments = 4u;
  p.tile_k = tile_k;
  p.k_pad = flat;
  // Default fused chain: combine+norm, prep_a_i8, Split-K GEMM, Split-K reduce,
  // silu/split, up prep_a_i8, up GEMM, mix collapse.
  p.launches = 8u;
  return p;
}

/// Ticket 20 — layer schedule for the deferred post-FFN `hc_combine`.
///
/// Ticket 20 defers layer `l`'s post-FFN combine (step 2f) into layer
/// `l + 1`'s pre-attention HC transition (step 2a), which removes one
/// `res_hc` round-trip per layer. Two consumers read `res_hc` before that
/// deferred combine can run:
///
///   * the head collapse, immediately after the final layer;
///   * the Engram (PLE) block at `ple_layer_id`, which gates on and
///     residual-adds into `res_hc` BEFORE the pre-attention transition.
///
/// Both layers must therefore run the combine explicitly at 2f, and the
/// following pre-attention transition must NOT apply it a second time.
/// `Qwen4Runner::forward_chunk` calls exactly these two predicates; the
/// decode graph carries the same rule inline for its own fused combine+norm
/// (`!(use_ple_ && (l + 1u) == cfg.ple_layer_id)`, decode_graph.cpp).
///
/// `use_ple == false` means no Engram block runs, so the deferral is
/// unconditional.
inline bool hc_post_ffn_combine_is_explicit(uint32_t l, uint32_t num_layers, bool use_ple,
                                            uint32_t ple_layer_id) noexcept {
  if (l + 1u >= num_layers) return true;
  return use_ple && (l + 1u) == ple_layer_id;
}

/// True when layer `l`'s pre-attention transition (2a) must apply layer
/// `l - 1`'s deferred post-FFN combine, i.e. when `Qwen4Runner` passes
/// `y_sub` to `run_hc_transition`.
inline bool hc_pre_attn_applies_deferred_combine(uint32_t l, bool use_ple,
                                                 uint32_t ple_layer_id) noexcept {
  if (l == 0u) return false;
  return !(use_ple && l == ple_layer_id);
}

}  // namespace arcjet::xe
