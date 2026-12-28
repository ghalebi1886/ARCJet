#include "xe_moe_w4_fused.h"

#include <algorithm>
#include <atomic>
#include <climits>

#include "xe_moe_w4_common.h"
#include "xe_moe_w4_dpas.h"

#ifdef ARCJET_ENABLE_GPU
#include "xe_launch_util.h"
#endif

namespace arcjet::xe::mtp {
namespace {

using detail_moe_w4::SwitchState;
using detail_moe_w4::parse_env_bool_default_on;
using detail_moe_w4::view_label;
using detail_moe_w4::w4_g32;

const SwitchState& switch_state() noexcept {
  static const SwitchState s = parse_env_bool_default_on("ARCJET_MOE_W4_FUSED_SIMT");
  return s;
}

std::atomic<bool>& module_ready_flag() noexcept {
  static std::atomic<bool> ready{true};
  return ready;
}

constexpr bool inter_dim_ok(uint32_t inter) noexcept {
  return inter >= 64u && inter <= kMoeW4FusedInter && (inter & 63u) == 0u;
}

}  // namespace

bool moe_w4_fused_simt_enabled() noexcept { return switch_state().on; }

bool moe_w4_fused_simt_module_ready() noexcept {
  return module_ready_flag().load(std::memory_order_acquire);
}

void set_moe_w4_fused_simt_module_ready(bool ready) noexcept {
  module_ready_flag().store(ready, std::memory_order_release);
}

uint32_t moe_w4_fused_launch_tasks(uint32_t M,
                                   uint32_t top_k,
                                   uint32_t num_experts,
                                   uint32_t budget,
                                   bool has_budgeted_weights,
                                   uint32_t i_active) noexcept {
  if (M == 0u || top_k == 0u || num_experts == 0u) return 1u;
  const uint64_t pairs = uint64_t{M} * uint64_t{top_k};
  const bool budgeted = (budget > 0u && has_budgeted_weights);
  // mtp_expert_union_build_budgeted_kernel pins all unique root-row experts (up to top_k),
  // and when budgeted == false (e.g. budgeted_weights_dev == nullptr), moe_build_expert_union
  // runs unbudgeted (up to num_experts).
  const uint32_t expert_cap =
      budgeted ? std::min(num_experts, std::max(budget, top_k)) : num_experts;
  const uint64_t max_u = std::min<uint64_t>(pairs, expert_cap);
  // Exact global upper bound across any U <= max_u active experts with counts c_i >= 1,
  // sum(c_i) = P <= pairs (even with duplicate expert IDs or top_k > num_experts):
  // sum ceil(c_i / 4) = sum (1 + floor((c_i - 1) / 4)) <= U + floor((P - U) / 4)
  //                   = floor((3 * U + P) / 4) <= floor((3 * max_u + pairs) / 4).
  const uint64_t max_chunks = (3ULL * max_u + pairs) / 4ULL;
  const uint64_t tasks = uint64_t{moe_w4_fused_num_parts(i_active)} * max_chunks;
  if (tasks == 0ULL) return 1u;
  return (tasks <= UINT32_MAX) ? static_cast<uint32_t>(tasks) : UINT32_MAX;
}

bool moe_w4_fused_simt_supported(const QuantMatrixView& W_gate_exps,
                                 const QuantMatrixView& W_up_exps,
                                 const QuantMatrixView& W_down_exps,
                                 uint32_t M,
                                 uint32_t top_k,
                                 uint32_t i_active) noexcept {
  if (M < kMoeW4FusedSimtMinM || M > kMoeW4FusedSimtMaxM || top_k == 0u ||
      top_k > kMoeW4FusedMaxTopK) {
    return false;
  }
  const uint32_t inter_storage = W_gate_exps.rows;
  if (!inter_dim_ok(inter_storage)) return false;
  const uint32_t eff_inter = (i_active == 0u) ? inter_storage : i_active;
  if (!inter_dim_ok(eff_inter) || eff_inter > inter_storage) return false;

  // Planar W4_XE(g32) per-expert byte footprints for inter_storage (e.g. 512 or compact 320):
  //   2-plane (4.50 bpw sym or 0-extra-byte scale-word ZP): p1 = inter * 1024 B, p2 = inter * 128 B
  //   3-plane (5.00 bpw Plane-3 asymmetric down):           p1 = inter * 1024 B, p2 = p3 = inter * 128 B
  const uint64_t min_2plane_bytes = uint64_t{inter_storage} * 1152ULL;
  const uint64_t min_3plane_bytes = uint64_t{inter_storage} * 1280ULL;
  const bool sym_gu =
      w4_g32(W_gate_exps, inter_storage, kMoeW4FusedHidden, false, min_2plane_bytes, false) &&
      w4_g32(W_up_exps, inter_storage, kMoeW4FusedHidden, false, min_2plane_bytes, false);
  const bool swzp_gu =
      w4_g32(W_gate_exps, inter_storage, kMoeW4FusedHidden, false, min_2plane_bytes, true) &&
      w4_g32(W_up_exps, inter_storage, kMoeW4FusedHidden, false, min_2plane_bytes, true);
  const bool asym_dn =
      w4_g32(W_down_exps, kMoeW4FusedHidden, inter_storage, true, min_3plane_bytes, false) ||
      w4_g32(W_down_exps, kMoeW4FusedHidden, inter_storage, false, min_2plane_bytes, true);
  return (sym_gu || swzp_gu) && asym_dn &&
         moe_w4_fused_mid_scratch_bytes(M, top_k, eff_inter) <=
             uint64_t{M} * uint64_t{top_k} * uint64_t{eff_inter} * sizeof(float);
}

bool moe_w4_fused_simt_selected(const QuantMatrixView& W_gate_exps,
                                const QuantMatrixView& W_up_exps,
                                const QuantMatrixView& W_down_exps,
                                uint32_t M,
                                uint32_t top_k,
                                uint32_t i_active) noexcept {
  if (!moe_w4_fused_simt_enabled() || !moe_w4_fused_simt_module_ready()) return false;
  if (moe_w4_dpas_selected(W_gate_exps, W_up_exps, W_down_exps, M, top_k, i_active)) {
    return false;
  }
  return moe_w4_fused_simt_supported(W_gate_exps, W_up_exps, W_down_exps, M, top_k, i_active);
}

MoeW4RouteV30 select_moe_w4_route_v30(const QuantMatrixView& W_gate_exps,
                                      const QuantMatrixView& W_up_exps,
                                      const QuantMatrixView& W_down_exps,
                                      uint32_t M,
                                      uint32_t top_k,
                                      uint32_t i_active) noexcept {
  if (moe_w4_dpas_selected(W_gate_exps, W_up_exps, W_down_exps, M, top_k, i_active)) {
    return MoeW4RouteV30::kXmxDpas;
  }
  if (moe_w4_fused_simt_selected(W_gate_exps, W_up_exps, W_down_exps, M, top_k, i_active)) {
    return MoeW4RouteV30::kFusedQuarterSimt;
  }
  return MoeW4RouteV30::kFallbackSimtV4;
}

std::string moe_w4_fused_simt_load_summary(const QuantMatrixView& W_gate_exps,
                                           const QuantMatrixView& W_up_exps,
                                           const QuantMatrixView& W_down_exps,
                                           uint32_t top_k) {
  const SwitchState& sw = switch_state();
  if (!sw.on) {
    if (sw.unrecognized) {
      return "MoE W4 fused quarter-SIMT path OFF (unrecognized ARCJET_MOE_W4_FUSED_SIMT='" +
             sw.raw + "'); using fallback V4 SIMT";
    }
    return "MoE W4 fused quarter-SIMT path OFF (ARCJET_MOE_W4_FUSED_SIMT=" + sw.raw +
           "); using fallback V4 SIMT";
  }
  if (!moe_w4_fused_simt_module_ready()) {
    return "MoE W4 fused quarter-SIMT path OFF (xe_moe_w4_fused AOT module unavailable); "
           "using fallback V4 SIMT";
  }
  if (top_k == 0u) {
    return "MoE W4 fused quarter-SIMT path OFF (top_k=0); using fallback V4 SIMT";
  }
  bool all_m = true;
  for (uint32_t M = kMoeW4FusedSimtMinM; M <= kMoeW4FusedSimtMaxM; ++M) {
    if (!moe_w4_fused_simt_supported(W_gate_exps, W_up_exps, W_down_exps, M, top_k, 0u)) {
      all_m = false;
      break;
    }
  }
  const std::string formats = "gate " + view_label(W_gate_exps) + ", up " +
                              view_label(W_up_exps) + ", down " + view_label(W_down_exps);
  if (all_m) {
    const std::string sw_desc =
        sw.raw.empty() ? std::string("ARCJET_MOE_W4_FUSED_SIMT unset/empty (default on)")
                       : std::string("ARCJET_MOE_W4_FUSED_SIMT=") + sw.raw;
    return "MoE W4 fused quarter-SIMT path ON for M=1..7 (" + sw_desc + "; experts " + formats +
           "; 2100 MHz dp4a)";
  }
  return "MoE W4 fused quarter-SIMT path OFF (experts " + formats + ", top_k=" +
         std::to_string(top_k) + "); using fallback V4 SIMT";
}

MoeW4FusedSimtBuffers moe_w4_fused_simt_buffers(float* mid_buf_dev,
                                                uint32_t M,
                                                uint32_t top_k,
                                                uint32_t i_active) noexcept {
  MoeW4FusedSimtBuffers b;
  b.num_parts = moe_w4_fused_num_parts(i_active);
  const uint64_t max_tasks64 = uint64_t{b.num_parts} * uint64_t{M} * uint64_t{top_k};
  b.max_tasks = (max_tasks64 <= UINT32_MAX) ? static_cast<uint32_t>(max_tasks64) : UINT32_MAX;
  auto* p = reinterpret_cast<uint8_t*>(mid_buf_dev);
  uint64_t off = 0ULL;
  auto take = [&](uint64_t bytes) {
    uint8_t* q = (p != nullptr) ? (p + off) : nullptr;
    off = moe_w4_fused_align64(off + bytes);
    return q;
  };
  b.tasks = reinterpret_cast<uint32_t*>(take(max_tasks64 * 4ULL * sizeof(uint32_t)));
  b.ntask = reinterpret_cast<uint32_t*>(take(sizeof(uint32_t)));
  b.x_i8 = reinterpret_cast<uint32_t*>(take(uint64_t{M} * (kMoeW4FusedHidden / 4u) * 4ULL));
  b.x_scale = reinterpret_cast<float*>(
      take(uint64_t{M} * (kMoeW4FusedHidden / 32u) * sizeof(float)));
  b.x_gsum = reinterpret_cast<float*>(
      take(uint64_t{M} * (kMoeW4FusedHidden / 32u) * sizeof(float)));
  b.bytes = off;
  return b;
}

Result<void> moe_swiglu_expert_union_w4_fused_simt(const XeExecContext& exec,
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
                                                   const float* row_weights_dev,
                                                   uint32_t i_active) {
  if (!moe_w4_fused_simt_supported(W_gate_exps, W_up_exps, W_down_exps, M, top_k, i_active)) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "moe_swiglu_expert_union_w4_fused_simt: unsupported shape/format/M/i_active");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)expert_ids_dev; (void)expert_weights_dev; (void)num_experts; (void)x_dev;
  (void)scratch; (void)y_out_dev; (void)max_unique_experts; (void)row_weights_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  // Validate all device buffers (including scratch.unique_* required by moe_build_expert_union)
  // BEFORE appending prep_x so an invalid argument never partially records onto the command list.
  if (!exec.modules || !expert_ids_dev || !expert_weights_dev || !x_dev || !y_out_dev ||
      !scratch.mid_buf_dev || !scratch.exp_out_buf_dev || !scratch.unique_expert_ids_dev ||
      !scratch.unique_pair_offsets_dev || !scratch.unique_pair_counts_dev ||
      !scratch.sorted_token_ids_dev || !scratch.inv_pair_pos_dev || !scratch.num_unique_dev ||
      num_experts == 0u || num_experts > 512u) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "moe_swiglu_expert_union_w4_fused_simt: missing device buffers or invalid num_experts");
  }
  constexpr const char* kMod = "xe_moe_w4_fused";
  const uint32_t inter_storage = W_gate_exps.rows;
  const uint32_t eff_inter = (i_active == 0u) ? inter_storage : i_active;
  const uint32_t budget =
      (max_unique_experts > 0u) ? max_unique_experts : moe_spec_budget_from_env();
  const bool budgeted = (budget > 0u && scratch.budgeted_weights_dev != nullptr);
  const MoeW4FusedSimtBuffers b =
      moe_w4_fused_simt_buffers(scratch.mid_buf_dev, M, top_k, eff_inter);
  const uint32_t launch_tasks =
      moe_w4_fused_launch_tasks(M, top_k, num_experts, budget, budgeted, eff_inter);

  Result<void> r = Result<void>::Ok();
  auto run = [&](const XeExecContext& ex, const char* name, uint32_t gx, uint32_t lx, uint32_t gy,
                 const auto&... args) {
    auto k = ex.modules->get_kernel(kMod, name);
    if (!k.ok()) {
      r = Result<void>::Err(k.error(), k.message());
      return false;
    }
    uint32_t a = 0u;
    ((r.ok() ? (void)(r = detail::set_arg(k.value(), a++, args)) : (void)0), ...);
    if (r.ok()) r = detail::launch_1d(ex, k.value(), gx, lx, gy, 1u);
    return r.ok();
  };

  // CODING_STANDARDS §2.3: intermediate stages end in a barrier; prep_x and moe_build_expert_union
  // touch disjoint buffers so they share moe_build_expert_union's trailing barrier; final reduce
  // honors caller's exec.auto_barrier.
  XeExecContext with_barrier = exec;
  XeExecContext no_barrier = exec;
  with_barrier.auto_barrier = true;
  no_barrier.auto_barrier = false;

  const uint32_t gu_zp_mode = quant_w4_zp_mode(W_gate_exps);
  const uint32_t dn_zp_mode = quant_w4_zp_mode(W_down_exps);
  if (!run(no_barrier, "moe_w4_fused_prep_x", 1u, 256u, M, x_dev, b.x_i8, b.x_scale, b.x_gsum)) {
    return r;
  }
  r = moe_build_expert_union(with_barrier, expert_ids_dev, expert_weights_dev, M, top_k,
                             num_experts, scratch, budget, row_weights_dev);
  if (!r.ok()) return r;
  if (!run(with_barrier, "moe_w4_fused_build_tasks", 1u, 256u, 1u, scratch.unique_expert_ids_dev,
           scratch.unique_pair_offsets_dev, scratch.unique_pair_counts_dev,
           scratch.sorted_token_ids_dev, scratch.num_unique_dev, b.num_parts, b.tasks, b.ntask)) {
    return r;
  }
  const uint64_t stride_g = static_cast<uint64_t>(W_gate_exps.expert_stride_bytes);
  const uint64_t stride_u = static_cast<uint64_t>(W_up_exps.expert_stride_bytes);
  const uint64_t stride_d = static_cast<uint64_t>(W_down_exps.expert_stride_bytes);
  if (!run(with_barrier, "moe_w4_quarter_simt_dp4a", launch_tasks, 512u, 1u, W_gate_exps.data,
           W_up_exps.data, W_down_exps.data, stride_g, stride_u, stride_d, b.tasks, b.ntask,
           b.x_i8, b.x_scale, scratch.exp_out_buf_dev, inter_storage, eff_inter, b.x_gsum,
           gu_zp_mode, dn_zp_mode)) {
    return r;
  }
  const float* reduce_weights = budgeted ? scratch.budgeted_weights_dev : expert_weights_dev;
  (void)run(exec, "moe_w4_fused_reduce", (kMoeW4FusedHidden >> 2) / 64u, 64u, M,
            scratch.exp_out_buf_dev, reduce_weights, scratch.inv_pair_pos_dev, y_out_dev, M, top_k,
            b.num_parts);
  return r;
#endif
}

}  // namespace arcjet::xe::mtp
