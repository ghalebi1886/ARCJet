#include "xe_moe_w4_dpas.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>

#include "xe_moe_w4_common.h"

#ifdef ARCJET_ENABLE_GPU
#include "xe_launch_util.h"
#endif

namespace arcjet::xe::mtp {
namespace {

using detail_moe_w4::SwitchState;
using detail_moe_w4::ascii_digits_only;
using detail_moe_w4::parse_env_bool_default_on;
using detail_moe_w4::view_label;
using detail_moe_w4::w4_g32;

constexpr uint64_t kGateUpBytes = 589824u;  // 512 x 2048 nibbles + FP16 scale per 32
constexpr uint64_t kDownBytes = 655360u;    // the same + FP16 zero-offset per 32

uint64_t align64(uint64_t v) noexcept { return (v + 63u) & ~uint64_t{63u}; }

const SwitchState& switch_state() noexcept {
  static const SwitchState s = parse_env_bool_default_on("ARCJET_MOE_W4_DPAS");
  return s;
}

struct MinMState {
  uint32_t value = kMoeW4DpasMinM;
  std::string raw;
};

const MinMState& min_m_state() noexcept {
  static const MinMState s = [] {
    MinMState st;
    const char* v = std::getenv("ARCJET_MOE_W4_DPAS_MIN_M");
    st.raw = (v != nullptr) ? v : "";
    if (st.raw.empty()) {
      return st;
    }
    char* end = nullptr;
    errno = 0;
    const bool digits = ascii_digits_only(st.raw);
    const unsigned long parsed = digits ? std::strtoul(st.raw.c_str(), &end, 10) : 0ul;
    if (digits && errno == 0 && end != st.raw.c_str() && *end == '\0' &&
        parsed >= kMoeW4DpasHardMinM && parsed <= kMoeW4DpasMaxM) {
      st.value = static_cast<uint32_t>(parsed);
    } else {
      std::fprintf(stderr,
                   "[arcjet] warning: invalid ARCJET_MOE_W4_DPAS_MIN_M='%s' "
                   "(expected integer in [%u, %u]; default %u); using default %u\n",
                   st.raw.c_str(), kMoeW4DpasHardMinM, kMoeW4DpasMaxM, kMoeW4DpasMinM,
                   kMoeW4DpasMinM);
    }
    return st;
  }();
  return s;
}

}  // namespace

bool moe_w4_dpas_enabled() noexcept { return switch_state().on; }

uint32_t moe_w4_dpas_min_m() noexcept { return min_m_state().value; }

bool moe_w4_dpas_supported(const QuantMatrixView& W_gate_exps,
                           const QuantMatrixView& W_up_exps,
                           const QuantMatrixView& W_down_exps,
                           uint32_t M,
                           uint32_t top_k,
                           uint32_t i_active) noexcept {
  const bool sym_gu =
      w4_g32(W_gate_exps, kMoeW4DpasInter, kMoeW4DpasHidden, false, kGateUpBytes, false) &&
      w4_g32(W_up_exps, kMoeW4DpasInter, kMoeW4DpasHidden, false, kGateUpBytes, false);
  const bool swzp_gu =
      w4_g32(W_gate_exps, kMoeW4DpasInter, kMoeW4DpasHidden, false, kGateUpBytes, true) &&
      w4_g32(W_up_exps, kMoeW4DpasInter, kMoeW4DpasHidden, false, kGateUpBytes, true);
  const bool asym_dn =
      w4_g32(W_down_exps, kMoeW4DpasHidden, kMoeW4DpasInter, true, kDownBytes, false) ||
      w4_g32(W_down_exps, kMoeW4DpasHidden, kMoeW4DpasInter, false, kGateUpBytes, true);
  return M >= kMoeW4DpasHardMinM && M <= kMoeW4DpasMaxM && top_k > 0u &&
         (i_active == 0u || i_active == kMoeW4DpasInter) && (sym_gu || swzp_gu) && asym_dn &&
         moe_w4_dpas_buffers(nullptr, M, top_k).bytes <=
             uint64_t{M} * top_k * kMoeW4DpasInter * sizeof(float);
}

bool moe_w4_dpas_selected(const QuantMatrixView& W_gate_exps,
                          const QuantMatrixView& W_up_exps,
                          const QuantMatrixView& W_down_exps,
                          uint32_t M,
                          uint32_t top_k,
                          uint32_t i_active) noexcept {
  return moe_w4_dpas_enabled() && M >= moe_w4_dpas_min_m() &&
         moe_w4_dpas_supported(W_gate_exps, W_up_exps, W_down_exps, M, top_k, i_active);
}

std::string moe_w4_dpas_load_summary(const QuantMatrixView& W_gate_exps,
                                     const QuantMatrixView& W_up_exps,
                                     const QuantMatrixView& W_down_exps,
                                     uint32_t top_k) {
  const SwitchState& sw = switch_state();
  const uint32_t min_m = moe_w4_dpas_min_m();
  if (!sw.on) {
    if (sw.unrecognized) {
      return "MoE W4 dpas path OFF (unrecognized ARCJET_MOE_W4_DPAS='" + sw.raw +
             "'); using today's kernels";
    }
    return "MoE W4 dpas path OFF (ARCJET_MOE_W4_DPAS=" + sw.raw +
           "); using today's kernels";
  }
  if (top_k == 0u) {
    return "MoE W4 dpas path OFF (top_k=0); using today's kernels";
  }
  bool all_m = true;
  for (uint32_t M = min_m; M <= kMoeW4DpasMaxM; ++M) {
    if (!moe_w4_dpas_supported(W_gate_exps, W_up_exps, W_down_exps, M, top_k, 0u)) {
      all_m = false;
      break;
    }
  }
  const std::string formats = "gate " + view_label(W_gate_exps) + ", up " +
                              view_label(W_up_exps) + ", down " + view_label(W_down_exps);
  if (all_m) {
    const std::string sw_desc = sw.raw.empty()
                                    ? std::string("ARCJET_MOE_W4_DPAS unset/empty (default on)")
                                    : std::string("ARCJET_MOE_W4_DPAS=") + sw.raw;
    return "MoE W4 dpas path ON for M=" + std::to_string(min_m) + "..16 (" + sw_desc +
           "; experts gate/up " + view_label(W_gate_exps) + ", down " + view_label(W_down_exps) +
           "); M<" + std::to_string(min_m) + " and prefill keep 2100 MHz SIMT / prefill kernels";
  }
  if (W_gate_exps.data == nullptr || W_up_exps.data == nullptr || W_down_exps.data == nullptr) {
    return "MoE W4 dpas path OFF (experts not loaded: " + formats +
           "); using today's kernels";
  }
  if (W_gate_exps.rows != kMoeW4DpasInter || W_gate_exps.cols != kMoeW4DpasHidden ||
      W_up_exps.rows != kMoeW4DpasInter || W_up_exps.cols != kMoeW4DpasHidden ||
      W_down_exps.rows != kMoeW4DpasHidden || W_down_exps.cols != kMoeW4DpasInter) {
    return "MoE W4 dpas path OFF (expert shapes " + formats +
           "; need 512x2048 gate/up and 2048x512 down); using today's kernels";
  }
  const auto fmt_gu = [](const QuantMatrixView& W, bool want_swzp) {
    return W.dtype == ArcjetDType::W4_XE && (W.group_size == 32u || W.group_size == 0u) &&
           !W.has_zero_point && W.scale_word_zp == want_swzp;
  };
  const bool gu_ok = (fmt_gu(W_gate_exps, false) && fmt_gu(W_up_exps, false)) ||
                     (fmt_gu(W_gate_exps, true) && fmt_gu(W_up_exps, true));
  const bool dn_ok =
      W_down_exps.dtype == ArcjetDType::W4_XE &&
      (W_down_exps.group_size == 32u || W_down_exps.group_size == 0u) &&
      (W_down_exps.has_zero_point != W_down_exps.scale_word_zp);
  if (!gu_ok || !dn_ok) {
    return "MoE W4 dpas path OFF (experts " + formats +
           "; need W4_XE g32 sym/swzp gate/up and asym/swzp down); using today's kernels";
  }
  const auto stride_ok = [](const QuantMatrixView& W, uint64_t min_bytes) {
    return W.expert_stride_bytes >= min_bytes && (W.expert_stride_bytes & 63u) == 0u &&
           (reinterpret_cast<uintptr_t>(W.data) & 63u) == 0u;
  };
  const uint64_t min_dn_bytes = W_down_exps.scale_word_zp ? kGateUpBytes : kDownBytes;
  if (!stride_ok(W_gate_exps, kGateUpBytes) || !stride_ok(W_up_exps, kGateUpBytes) ||
      !stride_ok(W_down_exps, min_dn_bytes)) {
    return "MoE W4 dpas path OFF (expert strides gate=" +
           std::to_string(W_gate_exps.expert_stride_bytes) + " up=" +
           std::to_string(W_up_exps.expert_stride_bytes) + " down=" +
           std::to_string(W_down_exps.expert_stride_bytes) +
           " or data alignment unsupported; need 64-byte aligned data and strides >= "
           "589824/589824/655360, multiple of 64); using today's kernels";
  }
  return "MoE W4 dpas path OFF (scratch budget too small for top_k=" + std::to_string(top_k) +
         " over M=" + std::to_string(min_m) + "..16); using today's kernels";
}

MoeW4DpasBuffers moe_w4_dpas_buffers(float* mid_buf_dev, uint32_t M, uint32_t top_k) noexcept {
  const uint64_t pairs = uint64_t{M} * top_k;
  MoeW4DpasBuffers b;
  auto* p = reinterpret_cast<uint8_t*>(mid_buf_dev);
  uint64_t off = 0u;
  auto take = [&](uint64_t bytes) {
    uint8_t* q = (p != nullptr) ? p + off : nullptr;
    off = align64(off + bytes);
    return q;
  };
  b.h_a = take(pairs * 8u * 128u);
  b.h_q = reinterpret_cast<float*>(take(pairs * 8u * sizeof(float)));
  b.h_sum = reinterpret_cast<int32_t*>(take(pairs * 16u * sizeof(int32_t)));
  b.x_a = take(uint64_t{M} * 32u * 128u);
  b.x_q = reinterpret_cast<float*>(take(uint64_t{M} * sizeof(float)));
  b.x_sum = reinterpret_cast<int32_t*>(take(uint64_t{M} * 64u * sizeof(int32_t)));
  b.bytes = off;
  return b;
}

Result<void> moe_swiglu_expert_union_w4_dpas(const XeExecContext& exec,
                                             const QuantMatrixView& W_gate_exps,
                                             const QuantMatrixView& W_up_exps,
                                             const QuantMatrixView& W_down_exps,
                                             const uint32_t* expert_ids_dev,
                                             const float* expert_weights_dev,
                                             uint32_t M,
                                             uint32_t top_k,
                                             uint32_t num_experts,
                                             const float* x_dev,
                                             const ExpertUnionScratch& scratch,
                                             float* y_out_dev,
                                             uint32_t max_unique_experts,
                                             const float* row_weights_dev) {
  if (!moe_w4_dpas_supported(W_gate_exps, W_up_exps, W_down_exps, M, top_k, 0u)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "moe_swiglu_expert_union_w4_dpas: unsupported shape/format/M");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)expert_ids_dev; (void)expert_weights_dev; (void)num_experts; (void)x_dev;
  (void)scratch; (void)y_out_dev; (void)max_unique_experts; (void)row_weights_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !expert_ids_dev || !expert_weights_dev || !x_dev || !y_out_dev || !scratch.mid_buf_dev ||
      !scratch.exp_out_buf_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "moe_swiglu_expert_union_w4_dpas: missing device buffers");
  }
  constexpr const char* kMod = "xe_moe_w4_dpas";
  const uint32_t budget = (max_unique_experts > 0u) ? max_unique_experts : moe_spec_budget_from_env();
  const bool budgeted = budget > 0u && scratch.budgeted_weights_dev != nullptr;
  const uint32_t launch_y = std::min(M * top_k, budget > 0u ? budget : num_experts);
  const MoeW4DpasBuffers b = moe_w4_dpas_buffers(scratch.mid_buf_dev, M, top_k);

  Result<void> r = Result<void>::Ok();
  auto run = [&](const XeExecContext& ex, const char* name, uint32_t gx, uint32_t lx, uint32_t gy, const auto&... args) {
    auto k = ex.modules->get_kernel(kMod, name);
    if (!k.ok()) { r = Result<void>::Err(k.error(), k.message()); return false; }
    uint32_t a = 0u;
    ((r.ok() ? (void)(r = detail::set_arg(k.value(), a++, args)) : (void)0), ...);
    if (r.ok()) r = detail::launch_1d(ex, k.value(), gx, lx, gy, 1u);
    return r.ok();
  };

  // Intermediate stages always end in a barrier (CODING_STANDARDS 2.3), except the first: packing x and
  // building the union table touch disjoint buffers, so they share the table's barrier.
  const uint32_t gu_zp_mode = quant_w4_zp_mode(W_gate_exps);
  const uint32_t dn_zp_mode = quant_w4_zp_mode(W_down_exps);
  XeExecContext with_barrier = exec, no_barrier = exec;
  with_barrier.auto_barrier = true;
  no_barrier.auto_barrier = false;
  if (!run(no_barrier, "moe_w4_dpas_prep_x", 1u, 256u, M, x_dev, b.x_a, b.x_q, b.x_sum)) return r;
  r = moe_build_expert_union(with_barrier, expert_ids_dev, expert_weights_dev, M, top_k, num_experts, scratch, budget,
                             row_weights_dev);
  if (!r.ok()) return r;
  if (!run(with_barrier, "moe_w4_dpas_gate_up", 8u, 128u, launch_y, W_gate_exps.data, W_up_exps.data,
           W_gate_exps.expert_stride_bytes, W_up_exps.expert_stride_bytes, scratch.unique_expert_ids_dev,
           scratch.unique_pair_offsets_dev, scratch.unique_pair_counts_dev, scratch.sorted_token_ids_dev,
           scratch.num_unique_dev, b.x_a, b.x_q, b.h_a, b.h_q, b.h_sum, b.x_sum, gu_zp_mode)) return r;
  if (!run(with_barrier, "moe_w4_dpas_down_asym", 32u, 64u, launch_y, W_down_exps.data, W_down_exps.expert_stride_bytes,
           scratch.unique_expert_ids_dev, scratch.unique_pair_offsets_dev, scratch.unique_pair_counts_dev,
           scratch.num_unique_dev, b.h_a, b.h_q, b.h_sum, scratch.exp_out_buf_dev, dn_zp_mode)) return r;
  return moe_expert_union_reduce(exec, scratch.exp_out_buf_dev,
                                 budgeted ? scratch.budgeted_weights_dev : expert_weights_dev,
                                 scratch.inv_pair_pos_dev, y_out_dev, M, top_k, kMoeW4DpasHidden);
#endif
}

}  // namespace arcjet::xe::mtp
