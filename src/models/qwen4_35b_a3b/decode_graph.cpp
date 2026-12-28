#include "decode_graph.h"
#include "xe_seq_mrope.h"
#include "xe_seq_v16.h"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#ifdef ARCJET_ENABLE_GPU
#include <algorithm>
#include <array>
#include <mutex>
#endif

namespace arcjet::xe::seq {
// Defined in xe_seq_dispatch.cpp (QSA host policy); not declared in xe_dispatch.h.
uint32_t qsa_decode_splits(uint32_t pos0, uint32_t T) noexcept;
bool qsa_q8g32_split_fast_enabled() noexcept;
}  // namespace arcjet::xe::seq

namespace arcjet::models::qwen4 {

namespace {

#ifdef ARCJET_ENABLE_GPU
Result<uint64_t> dg_cmdlist_next_id_cb(void* user) {
  return static_cast<runtime::PreRecordedCmdList*>(user)->next_mutable_command_id();
}

Result<void> dg_cmdlist_reg_u32_cb(void* user,
                                   uint64_t cmd_id,
                                   uint32_t arg_index,
                                   const uint32_t* value_ptr) {
  return static_cast<runtime::PreRecordedCmdList*>(user)->register_mutable_u32_arg(cmd_id,
                                                                                   arg_index,
                                                                                   value_ptr);
}

constexpr const char* kModHcNorm = "hc_and_norm";
constexpr const char* kModGemvOpt = "xe_gemv_opt";
constexpr const char* kModEngram = "engram_conv";
constexpr const char* kModQsa = "qsa_fused";
constexpr uint32_t kDecodeGraphQsaSplits = 32u;
constexpr uint32_t kDecodeGraphIdxScoreWgs = 32u;

// Ticket 15: fixed-grid T=1 partition for qsa_indexer_scores_i8_xmx_prefill_kernel. With T=1
// there is one 8-query tile, so the 32 query-splits partition the visible pools; each split gets
// align16(max(16, ceil(max_pools / 32))) pools so 16-pool tiles align with split boundaries.
inline uint32_t decode_qsa_i8_blocks_per_split(uint32_t pos0, uint32_t kpool) noexcept {
  const uint32_t max_pools = (pos0 + 1u) / kpool;
  const uint32_t per = (max_pools + 31u) >> 5;
  const uint32_t b = (per < 16u) ? 16u : per;
  return (b + 15u) & ~15u;
}

struct DecodeGraphQsaScratchSlot {
  const Qwen4DecodeGraph* owner = nullptr;
  float* ptr = nullptr;
};

struct DecodeGraphQsaScratchTable {
  std::mutex mu;
  std::array<DecodeGraphQsaScratchSlot, 16u> slots{};
};

DecodeGraphQsaScratchTable& qsa_graph_scratch_table() {
  static DecodeGraphQsaScratchTable tbl;
  return tbl;
}

Result<void> register_qsa_graph_scratch(const Qwen4DecodeGraph* owner, float* ptr) {
  auto& tbl = qsa_graph_scratch_table();
  std::lock_guard<std::mutex> lock(tbl.mu);
  for (auto& s : tbl.slots) {
    if (s.owner == owner) {
      s.ptr = ptr;
      return Result<void>::Ok();
    }
  }
  for (auto& s : tbl.slots) {
    if (s.owner == nullptr) {
      s.owner = owner;
      s.ptr = ptr;
      return Result<void>::Ok();
    }
  }
  return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "DecodeGraph QSA scratch table full");
}

float* lookup_qsa_graph_scratch(const Qwen4DecodeGraph* owner) noexcept {
  auto& tbl = qsa_graph_scratch_table();
  std::lock_guard<std::mutex> lock(tbl.mu);
  for (const auto& s : tbl.slots) {
    if (s.owner == owner) return s.ptr;
  }
  return nullptr;
}

float* unregister_qsa_graph_scratch(const Qwen4DecodeGraph* owner) noexcept {
  auto& tbl = qsa_graph_scratch_table();
  std::lock_guard<std::mutex> lock(tbl.mu);
  for (auto& s : tbl.slots) {
    if (s.owner == owner) {
      float* p = s.ptr;
      s.owner = nullptr;
      s.ptr = nullptr;
      return p;
    }
  }
  return nullptr;
}

inline uint32_t hc_group_size_to_shift(ArcjetDType dtype, uint16_t gs) noexcept {
  if (dtype == ArcjetDType::Q8_0_XE) return 0u;
  const uint32_t eff = (gs == 0u) ? 32u : static_cast<uint32_t>(gs);
  if (eff <= 32u) return 0u;
  uint32_t shift = 0u;
  uint32_t v = eff >> 5;
  while (v > 1u) {
    v >>= 1;
    ++shift;
  }
  return shift;
}

inline const char* hc_down_silu_split_kernel_name(ArcjetDType dtype) noexcept {
  switch (dtype) {
    case ArcjetDType::FP16_XE: return "hc_down_silu_split_fp16_xe";
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE: return "hc_down_silu_split_w8_xe";
    case ArcjetDType::W4_XE: return "hc_down_silu_split_w4_xe";
    case ArcjetDType::IQ4_XS_XE: return "hc_down_silu_split_iq4_xs_xe";
    case ArcjetDType::Q4_K_XE: return "hc_down_silu_split_q4_k_xe";
    case ArcjetDType::Q5_K_XE: return "hc_down_silu_split_q5_k_xe";
    case ArcjetDType::Q6_K_XE: return "hc_down_silu_split_q6_k_xe";
    default: return nullptr;
  }
}

inline const char* hc_up_mix_collapse_kernel_name(ArcjetDType dtype) noexcept {
  switch (dtype) {
    case ArcjetDType::FP16_XE: return "hc_up_mix_collapse_fp16_xe";
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE: return "hc_up_mix_collapse_w8_xe";
    case ArcjetDType::W4_XE: return "hc_up_mix_collapse_w4_xe";
    case ArcjetDType::IQ4_XS_XE: return "hc_up_mix_collapse_iq4_xs_xe";
    case ArcjetDType::Q4_K_XE: return "hc_up_mix_collapse_q4_k_xe";
    case ArcjetDType::Q5_K_XE: return "hc_up_mix_collapse_q5_k_xe";
    case ArcjetDType::Q6_K_XE: return "hc_up_mix_collapse_q6_k_xe";
    default: return nullptr;
  }
}

template <typename T>
inline Result<void> ze_set_arg(ze_kernel_handle_t kern, uint32_t idx, const T& val) {
  const ze_result_t rc = zeKernelSetArgumentValue(kern, idx, sizeof(T), &val);
  if (rc != ZE_RESULT_SUCCESS) {
    std::ostringstream oss;
    oss << "zeKernelSetArgumentValue(idx=" << idx << ") failed rc=0x" << std::hex
        << static_cast<uint32_t>(rc);
    return Result<void>::Err(ErrorCode::GPU_ERROR, oss.str());
  }
  return Result<void>::Ok();
}

inline Result<void> ze_launch_1d(const xe::XeExecContext& exec,
                                 ze_kernel_handle_t kern,
                                 uint32_t gx,
                                 uint32_t lx) {
  auto cl = static_cast<ze_command_list_handle_t>(exec.cmd_list);
  if (!cl) return Result<void>::Err(ErrorCode::GPU_ERROR, "Null command list");
  ze_result_t rc = zeKernelSetGroupSize(kern, lx, 1u, 1u);
  if (rc != ZE_RESULT_SUCCESS) {
    std::ostringstream oss;
    oss << "zeKernelSetGroupSize(" << lx << ") failed rc=0x" << std::hex
        << static_cast<uint32_t>(rc);
    return Result<void>::Err(ErrorCode::GPU_ERROR, oss.str());
  }
  ze_group_count_t gc{gx, 1u, 1u};
  rc = zeCommandListAppendLaunchKernel(cl, kern, &gc, nullptr, 0u, nullptr);
  if (rc != ZE_RESULT_SUCCESS) {
    std::ostringstream oss;
    oss << "zeCommandListAppendLaunchKernel failed rc=0x" << std::hex << static_cast<uint32_t>(rc);
    return Result<void>::Err(ErrorCode::GPU_ERROR, oss.str());
  }
  return Result<void>::Ok();
}

Result<void> launch_hc_combine_rms_norm_f4(const xe::XeExecContext& exec_nb,
                                           runtime::ZeModuleCache* modules,
                                           float* res_hc_dev,
                                           const float* y_dev,
                                           const float* inject_dev,
                                           const float* w_norm_dev,
                                           float* x_norm_dev,
                                           uint32_t hc_count,
                                           uint32_t hidden_size,
                                           float eps) {
  auto kres = modules->get_kernel(kModHcNorm, "hc_combine_rms_norm_f4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t one = 1u;
  const uint32_t dim4 = hidden_size >> 2;
  uint32_t a = 0;
  auto r = ze_set_arg(k, a++, res_hc_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, y_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, inject_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, w_norm_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, hc_count); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, dim4); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, eps); if (!r.ok()) return r;
  return ze_launch_1d(exec_nb, k, hc_count, 128u);
}

// Ticket 14: fused post-FFN shared-expert gate-add + HC combine + next-subblock RMSNorm.
// Bit-identical to shared_expert_gate_add_f4_kernel followed by
// hc_combine_rms_norm_f4_kernel (T=1), removing 1 launch + 1 barrier per layer.
// y_old_dev is read-only (pre-gate y_sub); y_sub is intentionally not rewritten.
Result<void> launch_shared_gate_hc_combine_rms_norm_f4(
    const xe::XeExecContext& exec_nb,
    runtime::ZeModuleCache* modules,
    const float* mixed_dev,
    const float* w_gate_dev,
    const float* sh_out_dev,
    const float* y_old_dev,
    float* res_hc_dev,
    const float* inject_dev,
    const float* w_norm_dev,
    float* x_norm_dev,
    uint32_t hc_count,
    uint32_t hidden_size,
    float eps) {
  auto kres = modules->get_kernel(kModHcNorm, "shared_gate_hc_combine_rms_norm_f4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t one = 1u;
  const uint32_t dim4 = hidden_size >> 2;
  uint32_t a = 0;
  auto r = ze_set_arg(k, a++, mixed_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, w_gate_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, sh_out_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, y_old_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, res_hc_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, inject_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, w_norm_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, hc_count); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, dim4); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, eps); if (!r.ok()) return r;
  return ze_launch_1d(exec_nb, k, hc_count, 128u);
}

struct DeferredHcInject {
  bool active = false;
  const HcLayerWeights* hc = nullptr;
  uint32_t nb_offset = 0u;
  uint32_t nb_tail = 0u;
  uint32_t k_par = 1u;
};

Result<void> launch_deferred_hc_inject(const xe::XeExecContext& exec_nb,
                                       const ArcjetModelConfig& cfg,
                                       runtime::ZeModuleCache* modules,
                                       Qwen4State* state,
                                       const DeferredHcInject& def) {
  if (!def.active || def.hc == nullptr) return Result<void>::Ok();
  const auto& w_dn = def.hc->w_down_inject;
  const char* kname = hc_down_silu_split_kernel_name(w_dn.dtype);
  if (kname == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "deferred hc inject: unsupported dtype");
  }
  auto kres = modules->get_kernel(kModGemvOpt, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t ki = kres.value();
  const uint32_t gs_shift_dn = hc_group_size_to_shift(w_dn.dtype, w_dn.group_size);
  const uint32_t hz_dn = w_dn.has_zero_point ? 1u : 0u;
  uint32_t ia = 0;
  auto r = ze_set_arg(ki, ia++, w_dn.data); if (!r.ok()) return r;
  r = ze_set_arg(ki, ia++, state->x_norm_dev); if (!r.ok()) return r;
  r = ze_set_arg(ki, ia++, state->lo_dev); if (!r.ok()) return r;
  r = ze_set_arg(ki, ia++, state->inject_dev); if (!r.ok()) return r;
  r = ze_set_arg(ki, ia++, w_dn.rows); if (!r.ok()) return r;
  r = ze_set_arg(ki, ia++, w_dn.cols); if (!r.ok()) return r;
  r = ze_set_arg(ki, ia++, gs_shift_dn); if (!r.ok()) return r;
  r = ze_set_arg(ki, ia++, hz_dn); if (!r.ok()) return r;
  r = ze_set_arg(ki, ia++, cfg.hc_lowrank); if (!r.ok()) return r;
  r = ze_set_arg(ki, ia++, cfg.hc_count); if (!r.ok()) return r;
  r = ze_set_arg(ki, ia++, def.nb_offset); if (!r.ok()) return r;
  return ze_launch_1d(exec_nb, ki, def.nb_tail, def.k_par * 8u);
}

Result<void> record_hc_mix_fused(runtime::PreRecordedCmdList& cl,
                                 const xe::XeExecContext& exec_nb,
                                 const ArcjetModelConfig& cfg,
                                 runtime::ZeModuleCache* modules,
                                 Qwen4State* state,
                                 const HcLayerWeights& hc,
                                 const float* res_hc_dev,
                                 bool with_inject,
                                 bool skip_norm,
                                 DeferredHcInject* defer_out = nullptr) {
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t LR = cfg.hc_lowrank;
  if (defer_out != nullptr) *defer_out = DeferredHcInject{};

  if (!skip_norm) {
    auto r = xe::seq::grouped_rms_norm(exec_nb, res_hc_dev, hc.w_norm, state->x_norm_dev, 1u, HC,
                                       D, cfg.rms_norm_eps);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  }

  // v1.8 T04/T08: When split W4_XE(g32)/W8_XE(g32)/Q5_K_XE + FP16_XE hc_inject is packed, use
  // decoupled single-pass fused kernels directly on M=1 decode too (eliminating separate hc_inject).
  if (with_inject && !hc.fused_down_inject && hc.w_inject.dtype == ArcjetDType::FP16_XE) {
    const HcFusedDownMode dm = hc_fused_down_mode(hc, 1u, /*with_inject=*/true, LR, HC);
    const HcFusedUpMode um = hc_fused_up_mode(hc, 1u, D, HC);
    const bool dm_ok = (dm == HcFusedDownMode::kW4G32Fp16Inj ||
                        dm == HcFusedDownMode::kW8G32Fp16Inj || dm == HcFusedDownMode::kQ5KXe);
    const bool um_ok = (um == HcFusedUpMode::kW4G32 || um == HcFusedUpMode::kW8G32 ||
                        um == HcFusedUpMode::kQ5KXe || um == HcFusedUpMode::kQ6KXe);
    if (dm_ok && um_ok) {
      Result<void> r = Result<void>::Ok();
      if (dm == HcFusedDownMode::kW4G32Fp16Inj) {
        r = xe::mtp::hc_down_silu_split_w4_g32_fp16inj(
            exec_nb, hc.w_down, &hc.w_inject, state->x_norm_dev, state->lo_dev, state->inject_dev,
            1u, LR, HC);
      } else if (dm == HcFusedDownMode::kW8G32Fp16Inj) {
        r = xe::mtp::hc_down_silu_split_w8_g32_fp16inj(
            exec_nb, hc.w_down, &hc.w_inject, state->x_norm_dev, state->lo_dev, state->inject_dev,
            1u, LR, HC);
      } else {
        r = xe::mtp::hc_down_silu_split_q5_k_xe(
            exec_nb, hc.w_down, &hc.w_inject, state->x_norm_dev, state->lo_dev, state->inject_dev,
            1u, LR, HC);
      }
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      if (um == HcFusedUpMode::kW4G32) {
        r = xe::mtp::hc_up_mix_collapse_w4_g32(exec_nb, hc.w_up, state->lo_dev, state->x_norm_dev,
                                               state->mixed_dev, 1u, HC, D);
      } else if (um == HcFusedUpMode::kW8G32) {
        r = xe::mtp::hc_up_mix_collapse_w8_g32(exec_nb, hc.w_up, state->lo_dev, state->x_norm_dev,
                                               state->mixed_dev, 1u, HC, D);
      } else if (um == HcFusedUpMode::kQ5KXe) {
        r = xe::mtp::hc_up_mix_collapse_q5_k_xe(exec_nb, hc.w_up, state->lo_dev, state->x_norm_dev,
                                                state->mixed_dev, 1u, HC, D);
      } else {
        r = xe::mtp::hc_up_mix_collapse_q6_k_xe(exec_nb, hc.w_up, state->lo_dev, state->x_norm_dev,
                                                state->mixed_dev, 1u, HC, D);
      }
      if (!r.ok()) return r;
      return cl.append_barrier();
    }
  }

  // Fused single-launch HC down (+ optional inject) + /hc_count + SiLU + split.
  const bool can_fuse_down =
      (hc.fused_down_inject || !with_inject) &&
      (hc_down_silu_split_kernel_name(hc.fused_down_inject ? hc.w_down_inject.dtype
                                                           : hc.w_down.dtype) != nullptr);
  DeferredHcInject local_def{};
  if (can_fuse_down) {
    const auto& w_dn = hc.fused_down_inject ? hc.w_down_inject : hc.w_down;
    const char* kname = hc_down_silu_split_kernel_name(w_dn.dtype);
    auto kres = modules->get_kernel(kModGemvOpt, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();

    const uint32_t nb_cnt = (w_dn.rows + 7u) >> 3;
    const uint32_t lr_nb_cnt = (LR + 7u) >> 3;
    const uint32_t active_kb =
        (w_dn.dtype == ArcjetDType::FP16_XE) ? ((w_dn.cols + 15u) >> 4) : ((w_dn.cols + 31u) >> 5);
    const uint32_t max_kpar = std::max(1u, std::min(32u, active_kb / 4u));

    // When N=260 (LR=256 -> 32 nb + 1 inject-only nb) and active_kb >= 128, launching 32 WGs x 32
    // SGs (1024 SGs = exact 4 WGs/Xe-core, 0 load-imbalance tail!) for lo[0..255] and deferring
    // the 1-WG inject[0..3] tail (34 KB) into the next under-occupied launch group eliminates
    // the 25% 33rd-WG load-imbalance tail without hurting hc_up_mix_collapse's 1.0-wave grid!
    uint32_t launch_nb = nb_cnt;
    uint32_t k_par = std::min(max_kpar, (1024u + nb_cnt - 1u) / nb_cnt);
    if (with_inject && hc.fused_down_inject && (LR & 7u) == 0u && lr_nb_cnt == 32u &&
        nb_cnt > lr_nb_cnt && max_kpar >= 32u) {
      launch_nb = lr_nb_cnt;
      k_par = 32u;
      local_def.active = true;
      local_def.hc = &hc;
      local_def.nb_offset = lr_nb_cnt;
      local_def.nb_tail = nb_cnt - lr_nb_cnt;
      local_def.k_par = 32u;
    } else if (nb_cnt > 32u && nb_cnt <= 40u && k_par > 24u) {
      k_par = 24u;  // Keep all 33 WGs in a single wave across 8 Xe-cores.
    }
    if (k_par < 1u) k_par = 1u;

    const uint32_t gs_shift = hc_group_size_to_shift(w_dn.dtype, w_dn.group_size);
    const uint32_t hz = w_dn.has_zero_point ? 1u : 0u;
    const uint32_t nb_offset = 0u;
    float* inj_ptr = (with_inject && !local_def.active) ? state->inject_dev : nullptr;
    uint32_t a = 0;
    auto r = ze_set_arg(k, a++, w_dn.data); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, state->x_norm_dev); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, state->lo_dev); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, inj_ptr); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, w_dn.rows); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, w_dn.cols); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, gs_shift); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, hz); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, LR); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, HC); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, nb_offset); if (!r.ok()) return r;

    r = ze_launch_1d(exec_nb, k, launch_nb, k_par * 8u);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  } else if (hc.fused_down_inject) {
    auto r = xe::gemv::matvec_f32(exec_nb, hc.w_down_inject, state->x_norm_dev,
                                  state->down_inject_dev);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = xe::seq::hc_down_silu_split(exec_nb, state->down_inject_dev, state->lo_dev,
                                    with_inject ? state->inject_dev : nullptr, 1u, LR, HC,
                                    hc.w_down_inject.rows);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  } else {
    auto r = xe::gemv::matvec_f32(exec_nb, hc.w_down, state->x_norm_dev, state->down_inject_dev);
    if (!r.ok()) return r;
    if (with_inject) {
      r = xe::gemv::matvec_f32(exec_nb, hc.w_inject, state->x_norm_dev, state->inject_dev);
      if (!r.ok()) return r;
    }
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = xe::seq::hc_down_silu_split(exec_nb, state->down_inject_dev, state->lo_dev, nullptr, 1u,
                                    LR, HC, LR);
    if (!r.ok()) return r;
    if (with_inject) {
      r = xe::seq::hc_down_silu_split(exec_nb, state->inject_dev, state->lo_dev,
                                      state->inject_dev, 1u, 0u, HC, HC);
      if (!r.ok()) return r;
    }
    r = cl.append_barrier();
    if (!r.ok()) return r;
  }

  // Fused single-launch HC up + FP32 sigmoid + 4-stream collapse (zero gate[8192] DRAM traffic!).
  const char* k_up_name = hc_up_mix_collapse_kernel_name(hc.w_up.dtype);
  const bool can_fuse_up = (k_up_name != nullptr) && ((D & 7u) == 0u) && (HC >= 1u && HC <= 8u) &&
                           (hc.w_up.rows == HC * D);
  if (can_fuse_up) {
    auto kres = modules->get_kernel(kModGemvOpt, k_up_name);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();

    const uint32_t nb_d_cnt = D >> 3;
    const uint32_t active_kb = (hc.w_up.dtype == ArcjetDType::FP16_XE)
                                   ? ((hc.w_up.cols + 15u) >> 4)
                                   : ((hc.w_up.cols + 31u) >> 5);
    // When nb_d_cnt * HC >= 1024 (e.g. 35B D=2048, HC=4 -> 1024 SGs), k_par=1 already saturates
    // all 1024 HW SG=8 threads in 1 single wave (128 WGs x 8 SGs/WG) with 1 contiguous pass!
    uint32_t k_par = 1u;
    if (nb_d_cnt * HC < 1024u) {
      if (active_kb >= 8u && HC * 4u <= 32u) {
        k_par = 4u;
      } else if (active_kb >= 4u && HC * 2u <= 32u) {
        k_par = 2u;
      }
    }
    const uint32_t sgs_per_nbd = HC * k_par;
    uint32_t nb_per_wg = 1u;
    if (sgs_per_nbd < 8u && nb_d_cnt >= 2u) {
      nb_per_wg = std::min(8u / sgs_per_nbd, 32u / sgs_per_nbd);
      if (nb_per_wg < 1u) nb_per_wg = 1u;
    }
    const uint32_t groups_x = (nb_d_cnt + nb_per_wg - 1u) / nb_per_wg;
    const uint32_t local_x = nb_per_wg * sgs_per_nbd * 8u;

    const uint32_t gs_shift = hc_group_size_to_shift(hc.w_up.dtype, hc.w_up.group_size);
    const uint32_t hz = hc.w_up.has_zero_point ? 1u : 0u;
    uint32_t a = 0;
    auto r = ze_set_arg(k, a++, hc.w_up.data); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, state->lo_dev); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, state->x_norm_dev); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, state->mixed_dev); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, D); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, hc.w_up.cols); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, gs_shift); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, hz); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, HC); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, k_par); if (!r.ok()) return r;

    r = ze_launch_1d(exec_nb, k, groups_x, local_x);
    if (!r.ok()) return r;
    if (local_def.active) {
      if (defer_out != nullptr) {
        *defer_out = local_def;
      } else {
        r = launch_deferred_hc_inject(exec_nb, cfg, modules, state, local_def);
        if (!r.ok()) return r;
      }
    }
    return cl.append_barrier();
  }

  if (local_def.active) {
    if (defer_out != nullptr) {
      *defer_out = local_def;
    } else {
      auto r2 = launch_deferred_hc_inject(exec_nb, cfg, modules, state, local_def);
      if (!r2.ok()) return r2;
    }
  }
  auto r = xe::gemv::matvec_f32(exec_nb, hc.w_up, state->lo_dev, state->gate_hc_dev);
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;
  if (xe::seq::hc_mix_norm_fused_enabled() &&
      xe::seq::hc_mix_collapse_rms_norm_f4_eligible(D, HC)) {
    r = xe::seq::hc_mix_collapse_q8(exec_nb, state->x_norm_dev, state->gate_hc_dev,
                                    state->mixed_dev, nullptr, nullptr, 1u, HC, D);
  } else {
    r = xe::seq::hc_mix_collapse(exec_nb, state->x_norm_dev, state->gate_hc_dev, state->mixed_dev,
                                 1u, HC, D);
  }
  if (!r.ok()) return r;
  return cl.append_barrier();
}

inline bool env_flag_is_false_dg(const char* v) noexcept {
  if (v == nullptr || v[0] == '\0') return false;
  return std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
         std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0;
}

inline bool can_coschedule_decode_moe(const MoeLayerWeights& moe, bool flag_enabled) noexcept {
  if (!flag_enabled) return false;
  // Shared experts (w_sh_*) use dense matvec_f32 (supports W6_XE/W5_XE); only routed experts
  // (w_exp_*) must use a fused moe_swiglu_decode dtype so private scratch never races with w_sh_*.
  auto is_cosched_routed_dtype = [](ArcjetDType dt) noexcept {
    return dt != ArcjetDType::FP32 && dt != ArcjetDType::W6_XE && dt != ArcjetDType::W5_XE;
  };
  return moe.w_sh_gate.dtype != ArcjetDType::FP32 &&
         moe.w_sh_up.dtype != ArcjetDType::FP32 &&
         moe.w_sh_down.dtype != ArcjetDType::FP32 &&
         is_cosched_routed_dtype(moe.w_exp_gate.dtype) &&
         is_cosched_routed_dtype(moe.w_exp_down.dtype) &&
         moe.w_exp_gate.dtype == moe.w_exp_up.dtype &&
         moe.w_exp_gate.group_size == moe.w_exp_up.group_size &&
         xe::quant_w4_zp_mode(moe.w_exp_gate) == xe::quant_w4_zp_mode(moe.w_exp_up);
}
#endif

}  // namespace

void Qwen4DecodeGraph::PerSlotDecodeGraphs::clear_recorded() noexcept {
  radix_regime_valid = false;
  mrope_regime_valid = false;
  unpruned_recorded = false;
  pruned_recorded = false;
  unpruned_greedy_recorded = false;
  pruned_greedy_recorded = false;
  unpruned_topk_recorded = false;
  pruned_topk_recorded = false;
  cached_topk = 0;
  cached_topk_z_all = false;
  cached_topk_inv_temp = 1.0f;
  unpruned_sample_recorded = false;
  pruned_sample_recorded = false;
  cached_sample_wide = false;
  cached_sample_tl_k2 = 0u;
  unpruned_hi4_head_recorded = false;
  pruned_hi4_head_recorded = false;
}

void Qwen4DecodeGraph::PerSlotDecodeGraphs::shutdown_all() noexcept {
  graph_pruned_hi4_head.shutdown();
  graph_unpruned_hi4_head.shutdown();
  graph_pruned_sample.shutdown();
  graph_unpruned_sample.shutdown();
  graph_pruned_topk.shutdown();
  graph_unpruned_topk.shutdown();
  graph_pruned_greedy.shutdown();
  graph_unpruned_greedy.shutdown();
  graph_pruned.shutdown();
  graph_unpruned.shutdown();
  clear_recorded();
}

bool parse_qsa_radix_topk_env(const char* env_value, bool default_val) noexcept {
  if (env_value == nullptr || env_value[0] == '\0') return default_val;
  auto eq_icase = [](const char* a, const char* b) noexcept {
    while (*a != '\0' && *b != '\0') {
      if (std::tolower(static_cast<unsigned char>(*a)) !=
          std::tolower(static_cast<unsigned char>(*b))) {
        return false;
      }
      ++a;
      ++b;
    }
    return *a == '\0' && *b == '\0';
  };
  if (eq_icase(env_value, "1") || eq_icase(env_value, "true") || eq_icase(env_value, "on")) {
    return true;
  }
  if (eq_icase(env_value, "0") || eq_icase(env_value, "false") || eq_icase(env_value, "off")) {
    return false;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_QSA_RADIX_TOPK='%s' "
                 "(expected 1/true/on or 0/false/off); defaulting to %s\n",
                 env_value, default_val ? "enabled" : "disabled");
  }
  return default_val;
}

uint32_t decode_graph_screened_top_k(DecodeSelectMode mode,
                                     uint32_t top_k,
                                     bool compute_z_all) noexcept {
  if (compute_z_all) return 0u;
  if (mode == DecodeSelectMode::Greedy) return 1u;
  if (mode == DecodeSelectMode::TopK && top_k >= 1u &&
      top_k <= xe::gemv::kScreenedMaxTopK) {
    return top_k;
  }
  return 0u;
}

uint32_t decode_graph_two_level_k2(DecodeSelectMode mode,
                                   uint32_t top_k,
                                   bool compute_z_all,
                                   float min_p) noexcept {
  if (compute_z_all) return 0u;
  if (mode == DecodeSelectMode::Greedy) return xe::gemv::kTwoLevelDefaultK2Greedy;
  if (mode == DecodeSelectMode::TopK) {
    return (top_k >= 1u && top_k <= xe::gemv::kTwoLevelDefaultK2Sampled)
               ? xe::gemv::kTwoLevelDefaultK2Sampled
               : 0u;
  }
  if (mode == DecodeSelectMode::DualPivotSample) {
    if (min_p > 0.0f) return 0u;
    if (top_k == 0u || top_k <= xe::gemv::kTwoLevelDefaultK2Sampled) {
      return xe::gemv::kTwoLevelDefaultK2Sampled;
    }
    return 0u;
  }
  return 0u;
}

bool decode_graph_sample_cache_stale(bool cached_wide,
                                     uint32_t cached_tl_k2,
                                     bool req_wide,
                                     uint32_t req_tl_k2) noexcept {
  return (cached_wide != req_wide) || (cached_tl_k2 != req_tl_k2);
}

void Qwen4DecodeGraph::arm_radix_regime(bool radix_active) noexcept {
  auto& sg = cur_slot_graphs();
  if (!sg.radix_regime_valid || sg.radix_regime != radix_active) {
    const bool keep_mrope = sg.mrope_regime;
    const bool keep_mrope_valid = sg.mrope_regime_valid;
    sg.clear_recorded();
    sg.radix_regime = radix_active;
    sg.radix_regime_valid = true;
    sg.mrope_regime = keep_mrope;
    sg.mrope_regime_valid = keep_mrope_valid;
  }
}

void Qwen4DecodeGraph::arm_mrope_regime(bool mrope_active) noexcept {
  auto& sg = cur_slot_graphs();
  if (!sg.mrope_regime_valid || sg.mrope_regime != mrope_active) {
    const bool keep_radix = sg.radix_regime;
    const bool keep_radix_valid = sg.radix_regime_valid;
    sg.clear_recorded();
    sg.mrope_regime = mrope_active;
    sg.mrope_regime_valid = true;
    sg.radix_regime = keep_radix;
    sg.radix_regime_valid = keep_radix_valid;
  }
}

Result<void> Qwen4DecodeGraph::ensure_backbone_i8_pools(uint32_t pool_begin) {
#ifndef ARCJET_ENABLE_GPU
  (void)pool_begin;
  return Result<void>::Ok();
#else
  if (pool_begin == 0u || state_ == nullptr || weights_ == nullptr ||
      !state_->qsa_indexer_i8_enabled() || weights_->indexer_n_heads() != 4u ||
      weights_->indexer_head_dim() != 128u) {
    return Result<void>::Ok();
  }
  if (!ready_ || ctx_ == nullptr || !ctx_->is_initialized() || modules_ == nullptr) {
    return Result<void>::Ok();
  }
  auto& built = state_->qsa_i8_built_pools();
  auto& qs_all = state_->qsa_states();
  if (built.size() != qs_all.size()) return Result<void>::Ok();
  bool any = false;
  for (size_t l = 0; l < qs_all.size(); ++l) {
    if (qs_all[l].idx_k_pool_i8 != nullptr && qs_all[l].idx_k_pool != nullptr &&
        built[l] < pool_begin) {
      any = true;
      break;
    }
  }
  if (!any) return Result<void>::Ok();
  auto cr = ctx_->reset_cmd_list();
  if (!cr.ok()) return cr;
  xe::XeExecContext exec{};
  exec.ctx = ctx_;
  exec.modules = modules_;
  exec.cmd_list = ctx_->primary_cmd_list();
  exec.auto_barrier = true;
  const uint32_t idx_hd = weights_->indexer_head_dim();
  for (size_t l = 0; l < qs_all.size(); ++l) {
    auto& qs = qs_all[l];
    if (qs.idx_k_pool_i8 == nullptr || qs.idx_k_pool == nullptr ||
        qs.idx_k_pool_scale_fp16 == nullptr) {
      continue;
    }
    const uint32_t start = built[l];
    if (pool_begin <= start) continue;
    cr = xe::seq::qsa_indexer_k_pool_i8(exec, qs.idx_k_pool, qs.idx_k_pool_i8,
                                        qs.idx_k_pool_scale_fp16, start, pool_begin - start,
                                        idx_hd);
    if (!cr.ok()) return cr;
  }
  cr = ctx_->submit_and_sync();
  if (!cr.ok()) return cr;
  for (size_t l = 0; l < qs_all.size(); ++l) {
    if (qs_all[l].idx_k_pool_i8 != nullptr && built[l] < pool_begin) built[l] = pool_begin;
  }
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4DecodeGraph::ensure_mutable_cl(runtime::PreRecordedCmdList& cl) {
  if (cl.is_initialized()) return Result<void>::Ok();
  return cl.init(ctx_, /*request_mutable=*/true);
}

uint64_t Qwen4DecodeGraph::compute_binding_fingerprint() const noexcept {
  if (weights_ == nullptr || state_ == nullptr) return 0ULL;
  uint64_t h = 0xCBF29CE484222325ULL;
  auto mix_u64 = [&](uint64_t v) noexcept {
    h ^= v;
    h *= 0x100000001B3ULL;
  };
  auto mix_f32 = [&](float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    mix_u64(bits);
  };
  auto mix_ptr = [&](const void* p) noexcept {
    mix_u64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)));
  };
  auto mix_mat = [&](const xe::QuantMatrixView& m) noexcept {
    mix_ptr(m.data);
    mix_u64((static_cast<uint64_t>(m.rows) << 32u) | static_cast<uint64_t>(m.cols));
    mix_u64((static_cast<uint64_t>(static_cast<uint32_t>(m.dtype)) << 24u) |
            (static_cast<uint64_t>(m.scale_word_zp ? 1u : 0u) << 17u) |
            (static_cast<uint64_t>(m.has_zero_point ? 1u : 0u) << 16u) |
            static_cast<uint64_t>(m.group_size));
    mix_u64(m.expert_stride_bytes);
  };
  auto mix_hc = [&](const HcLayerWeights& hc) noexcept {
    mix_ptr(hc.w_norm);
    mix_u64(hc.fused_down_inject ? 1ULL : 0ULL);
    mix_mat(hc.w_down_inject);
    mix_mat(hc.w_down);
    mix_mat(hc.w_inject);
    mix_mat(hc.w_up);
  };

  const auto& cfg = weights_->config();
  mix_u64((static_cast<uint64_t>(cfg.hidden_size) << 32u) | cfg.num_hidden_layers);
  mix_u64((static_cast<uint64_t>(cfg.vocab_size) << 32u) |
          (static_cast<uint64_t>(cfg.hc_count) << 16u) | cfg.hc_lowrank);
  mix_u64((static_cast<uint64_t>(cfg.num_experts) << 32u) | cfg.num_experts_per_tok);
  mix_u64((static_cast<uint64_t>(cfg.moe_intermediate_size) << 32u) |
          cfg.shared_expert_intermediate_size);
  mix_u64((static_cast<uint64_t>(cfg.qsa_num_attention_heads) << 32u) |
          (static_cast<uint64_t>(cfg.qsa_num_kv_heads) << 16u) | cfg.qsa_head_dim);
  mix_u64((static_cast<uint64_t>(cfg.indexer_budget) << 32u) |
          (static_cast<uint64_t>(cfg.indexer_compress_ratio) << 16u) | cfg.ple_layer_id);
  mix_f32(cfg.rms_norm_eps);
  mix_f32(cfg.qsa_rope_theta);
  mix_ptr(router_tail_cfg_.expert_nu);
  mix_f32(router_tail_cfg_.rho_out);
  mix_f32(router_tail_cfg_.eps2_tail);

  mix_mat(weights_->tok_embd());
  mix_mat(weights_->lm_head());
  mix_u64(weights_->has_hi6_lm_head() ? 1ULL : 0ULL);
  mix_ptr(weights_->hi6_lm_head().hi6_p1_dev);
  mix_u64(weights_->has_proxy3_lm_head() ? 1ULL : 0ULL);
  mix_ptr(weights_->proxy3_lm_head().q3_p1_dev);
  mix_u64(weights_->has_two_level_lm_head_gpu() ? 1ULL : 0ULL);
  mix_ptr(weights_->two_level_lm_head_gpu().h1_gpu_bits_dev);
  mix_u64(weights_->has_two_level_lm_head_cpu() ? 1ULL : 0ULL);
  mix_u64(static_cast<uint64_t>(static_cast<uint8_t>(weights_->two_level_lm_head_backend())));
  mix_u64(state_->deltanet_state_bf16() ? 1ULL : 0ULL);
  mix_hc(weights_->hc_head());
  const auto& ple = weights_->ple();
  mix_u64(ple.present ? 1ULL : 0ULL);
  if (ple.present) {
    mix_mat(ple.w_key);
    mix_mat(ple.w_value);
    mix_ptr(ple.w_norm_key);
    mix_ptr(ple.w_norm_query);
    mix_ptr(ple.w_norm_conv);
    mix_ptr(ple.w_conv);
  }

  mix_ptr(state_->recurrent_arena_dev());
  mix_ptr(state_->mixed_dev);
  mix_ptr(state_->logits_dev);
  mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(state_->kv_quant_mode())));

  const auto& layers = weights_->layers();
  for (size_t l = 0u; l < layers.size(); ++l) {
    const auto& lw = layers[l];
    mix_u64(lw.is_qsa ? 1ULL : 0ULL);
    mix_hc(lw.hc_attn);
    mix_hc(lw.hc_ffn);
    mix_mat(lw.moe.w_router);
    mix_mat(lw.moe.w_exp_gate);
    mix_mat(lw.moe.w_exp_up);
    mix_mat(lw.moe.w_exp_down);
    mix_ptr(lw.moe.w_sh_gate_scalar);
    mix_mat(lw.moe.w_sh_gate);
    mix_mat(lw.moe.w_sh_up);
    mix_mat(lw.moe.w_sh_down);
    if (lw.is_qsa) {
      mix_mat(lw.qsa.wq);
      mix_mat(lw.qsa.wk);
      mix_mat(lw.qsa.wv);
      mix_mat(lw.qsa.wo);
      mix_ptr(lw.qsa.q_norm);
      mix_ptr(lw.qsa.k_norm);
      mix_mat(lw.qsa.idx_q_proj);
      mix_mat(lw.qsa.idx_k_proj);
      mix_ptr(lw.qsa.idx_q_norm);
      mix_ptr(lw.qsa.idx_k_norm);
      const QsaLayerState v0 = state_->qsa_view_at(l, 0u);
      mix_ptr(v0.k_cache);
      mix_ptr(v0.v_cache);
      mix_ptr(v0.idx_k_raw);
      mix_ptr(v0.idx_k_pool);
    } else {
      mix_u64(lw.deltanet.fused_qkvz ? 1ULL : 0ULL);
      mix_mat(lw.deltanet.w_qkvz);
      mix_mat(lw.deltanet.w_qkv);
      mix_mat(lw.deltanet.w_z);
      mix_u64(lw.deltanet.fused_ba ? 1ULL : 0ULL);
      mix_mat(lw.deltanet.w_beta_alpha);
      mix_mat(lw.deltanet.w_beta);
      mix_mat(lw.deltanet.w_alpha);
      mix_ptr(lw.deltanet.dt_bias);
      mix_ptr(lw.deltanet.ssm_a);
      mix_ptr(lw.deltanet.w_conv);
      mix_ptr(lw.deltanet.ssm_norm);
      mix_mat(lw.deltanet.w_out);
    }
  }
  return h;
}

void Qwen4DecodeGraph::cleanup_hi4_resources() noexcept {
  hi4_bound_cl_.shutdown();
  hi4_refine_cl_.shutdown();
  if (allocator_ && hi4_z_cutoff_host_) {
    allocator_->free_host_handoff(hi4_z_cutoff_host_);
  }
  if (allocator_ && hi4_mixed_host_) {
    allocator_->free_host_handoff(hi4_mixed_host_);
  }
  if (allocator_ && hi4_scratch_dev_) {
    allocator_->free_device_arena(hi4_scratch_dev_);
  }
  hi4_ready_ = false;
  hi4_bound_recorded_ = false;
  hi4_refine_recorded_ = false;
  hi4_z_cutoff_host_ = nullptr;
  hi4_mixed_host_ = nullptr;
  hi4_scratch_dev_ = nullptr;
  hi4_z_hi_dev_ = nullptr;
  hi4_z_lb_dev_ = nullptr;
  hi4_z_ub_dev_ = nullptr;
  hi4_part_max_dev_ = nullptr;
  hi4_z_cutoff_dev_ = nullptr;
}

void Qwen4DecodeGraph::invalidate_recorded() noexcept {
  if (!ready_ || state_ == nullptr || weights_ == nullptr) {
    slot_cache_policy_.invalidate_all();
    for (auto& s : slot_cache_) s.clear_recorded();
    hi4_bound_recorded_ = false;
    hi4_refine_recorded_ = false;
    active_slot_idx_ = 0u;
    bound_slot_base_ = 0u;
    binding_fingerprint_ = 0ULL;
    return;
  }
  const uint64_t fp = compute_binding_fingerprint();
  const uint32_t cur_base = state_->slot_base();
  if (fp != binding_fingerprint_ || cur_base == bound_slot_base_) {
    // Full invalidation (`decode_graph_.invalidate_recorded()` without a slot move, `reset()`,
    // or in-place model/arena swap): clear ALL 4 cached per-slot graph entries!
    slot_cache_policy_.invalidate_all();
    for (auto& s : slot_cache_) s.clear_recorded();
    hi4_bound_recorded_ = false;
    hi4_refine_recorded_ = false;
    binding_fingerprint_ = fp;
    bound_slot_base_ = cur_base;
    active_slot_idx_ = slot_cache_policy_.lookup_or_assign(cur_base).entry_index;
    return;
  }
  // `runner_slots.cpp` conversation slot switch (`cur_base != bound_slot_base_`, same bindings):
  // look up or assign in the 4-way per-slot_base LRU cache (`0.00 ms` hit when resident).
  bound_slot_base_ = cur_base;
  const auto lr = slot_cache_policy_.lookup_or_assign(cur_base);
  active_slot_idx_ = lr.entry_index;
  if (!lr.hit) {
    slot_cache_[active_slot_idx_].clear_recorded();
  }
}

void Qwen4DecodeGraph::sync_active_slot() noexcept {
  if (!ready_ || state_ == nullptr || weights_ == nullptr) return;
  const uint64_t fp = compute_binding_fingerprint();
  const uint32_t cur_base = state_->slot_base();
  if (fp != binding_fingerprint_) {
    slot_cache_policy_.invalidate_all();
    for (auto& s : slot_cache_) s.clear_recorded();
    hi4_bound_recorded_ = false;
    hi4_refine_recorded_ = false;
    binding_fingerprint_ = fp;
    bound_slot_base_ = cur_base;
    active_slot_idx_ = slot_cache_policy_.lookup_or_assign(cur_base).entry_index;
    return;
  }
  if (cur_base != bound_slot_base_) {
    bound_slot_base_ = cur_base;
    const auto lr = slot_cache_policy_.lookup_or_assign(cur_base);
    active_slot_idx_ = lr.entry_index;
    if (!lr.hit) {
      slot_cache_[active_slot_idx_].clear_recorded();
    }
  }
}

Qwen4DecodeGraph::~Qwen4DecodeGraph() {
  shutdown();
}

void Qwen4DecodeGraph::shutdown() noexcept {
  for (auto& s : slot_cache_) {
    s.shutdown_all();
  }
  slot_cache_policy_ = SlotGraphLruPolicy{kMaxSlotGraphCacheWays};
  active_slot_idx_ = 0u;
  bound_slot_base_ = 0u;
  binding_fingerprint_ = 0ULL;
  mutable_enabled_ = false;
  engram_ready_event_.shutdown();
  xe::gemv::token_select_free_scratch(ctx_, select_scratch_);
  xe::gemv::free_hi6_screen_scratch(allocator_, hi6_scratch_);
  xe::gemv::free_proxy3_scratch(allocator_, proxy3_scratch_);
  xe::gemv::free_two_level_head_gpu_scratch(allocator_, two_level_scratch_);
  if (allocator_ && two_level_cand_arena_) {
    allocator_->free_device_arena(two_level_cand_arena_);
  }
  two_level_cand_arena_ = nullptr;
  two_level_cand_ids_dev_ = nullptr;
  two_level_cand_logits_dev_ = nullptr;
  if (allocator_ && decode_mixed_host_) {
    allocator_->free_host_handoff(decode_mixed_host_);
  }
  decode_mixed_host_ = nullptr;
  if (allocator_ && proxy3_cand_arena_) {
    allocator_->free_device_arena(proxy3_cand_arena_);
  }
  proxy3_cand_arena_ = nullptr;
  proxy3_cand_ids_dev_ = nullptr;
  proxy3_cand_logits_dev_ = nullptr;
  cleanup_hi4_resources();
  if (allocator_ && sampled_token_host_) {
    allocator_->free_host_handoff(sampled_token_host_);
  }
  if (allocator_ && sampled_token_dev_) {
    allocator_->free_device_arena(sampled_token_dev_);
  }
  if (allocator_ && topk_host_) {
    allocator_->free_host_handoff(topk_host_);
  }
  if (allocator_ && greedy_host_) {
    allocator_->free_host_handoff(greedy_host_);
  }
#ifdef ARCJET_ENABLE_GPU
  if (float* qsa_scr = unregister_qsa_graph_scratch(this); qsa_scr != nullptr && allocator_) {
    allocator_->free_device_arena(qsa_scr);
  }
#endif
  if (allocator_ && uniform_host_) {
    allocator_->free_host_handoff(uniform_host_);
  }
  sampled_token_host_ = nullptr;
  sampled_token_dev_ = nullptr;
  topk_host_ = nullptr;
  greedy_host_ = nullptr;
  uniform_host_ = nullptr;
  patched_dn_conv_pos_.clear();
  ready_ = false;
  ctx_ = nullptr;
  modules_ = nullptr;
  allocator_ = nullptr;
  engram_ = nullptr;
  weights_ = nullptr;
  state_ = nullptr;
}

Result<void> Qwen4DecodeGraph::init(runtime::ZeContext* ctx,
                                    runtime::ZeModuleCache* modules,
                                    runtime::ZeArenaAllocator* allocator,
                                    runtime::EngramPrefetcher* engram,
                                    const Qwen4Weights* weights,
                                    Qwen4State* state,
                                    bool deltanet_sigmoid_gate) {
  shutdown();
#ifndef ARCJET_ENABLE_GPU
  (void)ctx;
  (void)modules;
  (void)allocator;
  (void)engram;
  (void)weights;
  (void)state;
  (void)deltanet_sigmoid_gate;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!ctx || !modules || !allocator || !weights || !state) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Qwen4DecodeGraph::init: null args");
  }

  ctx_ = ctx;
  modules_ = modules;
  allocator_ = allocator;
  engram_ = engram;
  weights_ = weights;
  state_ = state;
  deltanet_sigmoid_gate_ = deltanet_sigmoid_gate;
  use_ple_ = weights_->ple().present && (engram_ != nullptr) && engram_->is_open();

  const auto& cfg = weights_->config();
  patched_dn_conv_pos_.assign(cfg.num_hidden_layers, 0u);

  if (cfg.qsa_head_dim == 256u && cfg.qsa_num_kv_heads > 0u &&
      (cfg.qsa_num_attention_heads % cfg.qsa_num_kv_heads) == 0u) {
    const size_t slices =
        static_cast<size_t>(cfg.qsa_num_attention_heads) * kDecodeGraphQsaSplits;
    const uint64_t bytes =
        std::max<uint64_t>(static_cast<uint64_t>(slices) * (256ULL + 2ULL) * sizeof(float), 4096ULL);
    auto qres = allocator_->alloc_device_arena(bytes);
    if (!qres.ok()) {
      shutdown();
      return Result<void>::Err(qres.error(), qres.message());
    }
    auto reg_r = register_qsa_graph_scratch(this, static_cast<float*>(qres.value()));
    if (!reg_r.ok()) {
      allocator_->free_device_arena(qres.value());
      shutdown();
      return reg_r;
    }
  }

  auto ures = allocator_->alloc_host_handoff(sizeof(runtime::DecodeStepUniform));
  if (!ures.ok()) {
    shutdown();
    return Result<void>::Err(ures.error(), ures.message());
  }
  uniform_host_ = static_cast<runtime::DecodeStepUniform*>(ures.value());
  *uniform_host_ = runtime::DecodeStepUniform{};

  xe::XeExecContext sel_exec{};
  sel_exec.ctx = ctx_;
  sel_exec.modules = modules_;
  // v1.8 Review 1 fix (#1): register MTP fused HC modules unconditionally so standalone
  // DecodeGraph & --no-mtp runs work cleanly on --hc-w4-mse (W4_XE + FP16_XE hc_inject) packs!
  auto mtp_init_r = xe::mtp::init(sel_exec);
  if (!mtp_init_r.ok()) {
    shutdown();
    return mtp_init_r;
  }
  auto sr = xe::gemv::token_select_init(sel_exec);
  if (!sr.ok()) {
    shutdown();
    return sr;
  }
  sr = xe::gemv::token_select_alloc_scratch(ctx_, select_scratch_);
  if (!sr.ok()) {
    shutdown();
    return sr;
  }
  qsa_i8_verify_enabled_ = xe::seq::qsa_indexer_i8_verify_enabled();
  qsa_radix_topk_enabled_ = parse_qsa_radix_topk_env(std::getenv("ARCJET_QSA_RADIX_TOPK"));
  qsa_skip_enabled_ = parse_qsa_skip_env(std::getenv("ARCJET_QSA_SKIP"), /*default_val=*/true);
  if (weights_->has_two_level_lm_head_cpu()) {
    auto dm = allocator_->alloc_host_handoff(static_cast<uint64_t>(cfg.hidden_size) * sizeof(float));
    if (dm.ok()) {
      decode_mixed_host_ = static_cast<float*>(dm.value());
    }
  }
  if (weights_->has_hi6_lm_head() || weights_->has_proxy3_lm_head() ||
      weights_->has_two_level_lm_head_gpu()) {
    auto scr_init = xe::gemv::screened_lm_head_init(sel_exec);
    if (!scr_init.ok()) {
      std::fprintf(stderr, "[DecodeGraph] warning: screened_lm_head_init failed: %s\n",
                   scr_init.message().c_str());
    } else {
      if (weights_->has_two_level_lm_head_gpu()) {
        const uint32_t k1_cap =
            std::min<uint32_t>(cfg.vocab_size, xe::gemv::kTwoLevelDefaultK1) +
            xe::gemv::kTwoLevelS1Slack;
        auto tr = xe::gemv::alloc_two_level_head_gpu_scratch(
            allocator_, cfg.vocab_size, cfg.hidden_size, /*max_m=*/1u, k1_cap,
            xe::gemv::kTwoLevelMaxK2, two_level_scratch_);
        if (tr.ok()) {
          auto cres = allocator_->alloc_device_arena(4096ULL, /*zero_fill=*/true);
          if (cres.ok()) {
            two_level_cand_arena_ = cres.value();
            auto* cb = static_cast<uint8_t*>(two_level_cand_arena_);
            two_level_cand_ids_dev_ = reinterpret_cast<uint32_t*>(cb);
            two_level_cand_logits_dev_ = reinterpret_cast<float*>(cb + 1024u);
          } else {
            xe::gemv::free_two_level_head_gpu_scratch(allocator_, two_level_scratch_);
          }
        }
      }
      if (weights_->has_hi6_lm_head()) {
        auto hr = xe::gemv::alloc_hi6_screen_scratch(
            allocator_, cfg.vocab_size, cfg.hidden_size, /*max_m=*/1u,
            xe::gemv::kScreenedDefaultMaxSurvivors, hi6_scratch_);
        if (!hr.ok()) {
          std::fprintf(stderr, "[DecodeGraph] warning: alloc_hi6_screen_scratch skipped: %s\n",
                       hr.message().c_str());
        }
      }
      if (weights_->has_proxy3_lm_head()) {
        auto pr = xe::gemv::alloc_proxy3_scratch(allocator_, cfg.vocab_size, cfg.hidden_size,
                                                 /*max_m=*/1u, proxy3_scratch_);
        if (!pr.ok()) {
          std::fprintf(stderr, "[DecodeGraph] warning: alloc_proxy3_scratch skipped: %s\n",
                       pr.message().c_str());
        } else {
          auto cres = allocator_->alloc_device_arena(4096ULL, /*zero_fill=*/true);
          if (cres.ok()) {
            proxy3_cand_arena_ = cres.value();
            auto* cb = static_cast<uint8_t*>(proxy3_cand_arena_);
            proxy3_cand_ids_dev_ = reinterpret_cast<uint32_t*>(cb);
            proxy3_cand_logits_dev_ = reinterpret_cast<float*>(cb + 1024u);
          } else {
            xe::gemv::free_proxy3_scratch(allocator_, proxy3_scratch_);
          }
        }
      }
    }
  }
  auto gres = allocator_->alloc_host_handoff(sizeof(xe::gemv::TokenSelectGreedyResult));
  if (!gres.ok()) {
    shutdown();
    return Result<void>::Err(gres.error(), gres.message());
  }
  greedy_host_ = static_cast<xe::gemv::TokenSelectGreedyResult*>(gres.value());
  *greedy_host_ = xe::gemv::TokenSelectGreedyResult{};

  auto tres = allocator_->alloc_host_handoff(sizeof(xe::gemv::TokenSelectTopKOutput));
  if (!tres.ok()) {
    shutdown();
    return Result<void>::Err(tres.error(), tres.message());
  }
  topk_host_ = static_cast<xe::gemv::TokenSelectTopKOutput*>(tres.value());
  *topk_host_ = xe::gemv::TokenSelectTopKOutput{};

  auto sdres = allocator_->alloc_device_arena(4096ULL);
  if (!sdres.ok()) {
    shutdown();
    return Result<void>::Err(sdres.error(), sdres.message());
  }
  sampled_token_dev_ = static_cast<uint32_t*>(sdres.value());
  auto shres = allocator_->alloc_host_handoff(sizeof(uint32_t));
  if (!shres.ok()) {
    shutdown();
    return Result<void>::Err(shres.error(), shres.message());
  }
  sampled_token_host_ = static_cast<uint32_t*>(shres.value());
  *sampled_token_host_ = 0u;

  auto r = engram_ready_event_.init(ctx_);
  if (!r.ok()) {
    shutdown();
    return r;
  }

  coschedule_moe_enabled_ = !env_flag_is_false_dg(std::getenv("ARCJET_COSCHEDULE_MOE"));
  router_tail_cfg_ = router_tail_config_from_env();
  slot_cache_policy_ =
      SlotGraphLruPolicy{parse_slot_graph_cache_ways(std::getenv("ARCJET_SLOT_GRAPH_CACHE"))};
  bound_slot_base_ = state_->slot_base();
  binding_fingerprint_ = compute_binding_fingerprint();
  active_slot_idx_ = slot_cache_policy_.lookup_or_assign(bound_slot_base_).entry_index;

  auto& sg0 = cur_slot_graphs();
  r = ensure_mutable_cl(sg0.graph_unpruned);
  if (!r.ok()) {
    shutdown();
    return r;
  }

  if (!sg0.graph_unpruned.is_mutable()) {
    // Driver does not support ZE_experimental_mutable_command_list: degrade gracefully so
    // Qwen4Runner falls back to standard Regular Command List Reset+Record+Execute.
    shutdown();
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "ZE_experimental_mutable_command_list unavailable");
  }
  mutable_enabled_ = true;

  // Record the unpruned 40-layer decode graph once up front for the initial slot.
  sg0.radix_regime = false;
  sg0.radix_regime_valid = true;
  sg0.mrope_regime = false;
  sg0.mrope_regime_valid = true;
  GraphRecordConfig rec_cfg{};
  rec_cfg.use_qsa_mask = false;
  rec_cfg.enable_timestamps = false;
  r = record_graph(sg0.graph_unpruned, rec_cfg, nullptr, nullptr);
  if (!r.ok()) {
    shutdown();
    return r;
  }
  sg0.unpruned_recorded = true;

  ready_ = true;
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4DecodeGraph::record_hc_mix(runtime::PreRecordedCmdList& cl,
                                             const xe::XeExecContext& exec_nb,
                                             const HcLayerWeights& hc,
                                             const float* res_hc_dev,
                                             bool with_inject) {
#ifndef ARCJET_ENABLE_GPU
  (void)cl;
  (void)exec_nb;
  (void)hc;
  (void)res_hc_dev;
  (void)with_inject;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  return record_hc_mix_fused(cl, exec_nb, weights_->config(), modules_, state_, hc, res_hc_dev,
                             with_inject, /*skip_norm=*/false);
#endif
}

Result<void> Qwen4DecodeGraph::record_graph(runtime::PreRecordedCmdList& cl,
                                            const GraphRecordConfig& rec_cfg,
                                            runtime::GpuTimestampProfiler* profiler,
                                            std::vector<uint32_t>* stage_ts_slots) {
#ifndef ARCJET_ENABLE_GPU
  (void)cl;
  (void)rec_cfg;
  (void)profiler;
  (void)stage_ts_slots;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const auto& cfg = weights_->config();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t idx_nh = weights_->indexer_n_heads();
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t ple_dim = weights_->ple_embed_dim();
  const bool decode_i8_indexer =
      state_->qsa_indexer_i8_enabled() && idx_nh == 4u && idx_hd == 128u;
  // v1.6 T07 cold-review fix: radix_active = qsa_radix_topk_ && (pos >= 32768).
  const bool radix_active =
      xe::seq::qsa_radix_long_context_active(qsa_radix_topk_enabled_, state_->seq_len());
  const bool use_compact_split = qsa_compact_split_verify_active(
      state_->qsa_compact_scratch() && state_->qsa_selected_blocks_dev != nullptr &&
          state_->qsa_selected_counts_dev != nullptr,
      state_->kv_quant_mode(), rec_cfg.use_qsa_mask, radix_active, /*M=*/1u,
      cfg.qsa_head_dim, kpool, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
      parse_qsa_compact_split_env(std::getenv("ARCJET_QSA_COMPACT_SPLIT")));
  const bool mrope_active = state_->rope().active();
  const uint32_t mrope_sec_h = Qwen4Config::qsa_mrope_section[1];
  const uint32_t mrope_sec_w = Qwen4Config::qsa_mrope_section[2];
  if (mrope_active) {
    if (state_->kv_quant_mode() != KvQuantMode::Q8G32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "Qwen4DecodeGraph: 3-axis M-RoPE requires Q8G32 KV");
    }
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) return eb;
  }

  if (use_ple_ && ((D & 3u) != 0u || D > 2048u)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "Qwen4DecodeGraph requires hidden_size <= 2048 and % 4 == 0 for PLE");
  }

  auto r = cl.reset();
  if (!r.ok()) return r;
  // ~11 mutable patches per QSA layer (adaptive split/reduce + I8 pool/scores + optional 8x
  // multi-WG radix top-K) plus per-DN-layer and token-selection patches; reserved up front so
  // recording stays heap-free.
  cl.reserve_mutable_patches(radix_active ? (360u + 8u * L) : 360u);
  patched_qsa_splits_ = xe::seq::qsa_decode_splits(state_->seq_len(), 1u);
  patched_qsa_score_blocks_ = decode_qsa_i8_blocks_per_split(state_->seq_len(), kpool);

  xe::XeExecContext exec_nb{};
  exec_nb.ctx = ctx_;
  exec_nb.modules = modules_;
  exec_nb.cmd_list = cl.raw_cmd_list();
  exec_nb.auto_barrier = false;

  uint32_t ts_cursor = 0;
  auto mark_ts = [&]() -> Result<uint32_t> {
    if (!rec_cfg.enable_timestamps || !profiler) return Result<uint32_t>::Ok(0u);
    if (ts_cursor >= profiler->max_slots()) {
      return Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "Timestamp slot overflow");
    }
    auto tr = cl.append_write_global_timestamp(profiler->slot_ptr(ts_cursor));
    if (!tr.ok()) return Result<uint32_t>::Err(tr.error(), tr.message());
    const uint32_t idx = ts_cursor++;
    if (stage_ts_slots) stage_ts_slots->push_back(idx);
    return Result<uint32_t>::Ok(idx);
  };

  auto ts0 = mark_ts();
  if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

  // 1. Copy 4-byte token_id from USM_Host uniform -> USM_Device, embed lookup, hc_init.
  r = cl.append_memcpy(state_->token_ids_dev, &uniform_host_->token_id, sizeof(uint32_t));
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  r = xe::gemv::embed_lookup_f32(exec_nb, weights_->tok_embd(), state_->token_ids_dev, 1u,
                                 state_->tok_emb_dev);
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  r = xe::seq::hc_init(exec_nb, state_->tok_emb_dev, state_->res_hc_dev, 1u, HC, D);
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  ts0 = mark_ts();  // end embed+hc_init
  if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

  // 2. Hardcoded 40-layer Backbone
  const bool can_fuse_combine_norm = ((D & 3u) == 0u && D <= 2048u);
  bool prev_fused_next_norm = false;
  for (uint32_t l = 0; l < L; ++l) {
    const auto& lw = weights_->layers()[l];

    // 2.0 Dynamic Engram (PLE) injection at `ple_layer_id` before attention
    if (use_ple_ && l == cfg.ple_layer_id) {
      ts0 = mark_ts();  // start engram wait+copy
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      // GPU waits on host-signaled event (typically already signaled during Layer 0!).
      r = cl.append_wait_event(engram_ready_event_);
      if (!r.ok()) return r;
      r = cl.append_memcpy(state_->ple_emb_dev, state_->engram_emb_host(),
                           static_cast<size_t>(ple_dim) * sizeof(float));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end engram wait+copy / start engram compute
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      const auto& pw = weights_->ple();
      // Independent projections: w_key and w_value run concurrently with a single barrier!
      r = xe::gemv::matvec_f32(exec_nb, pw.w_key, state_->ple_emb_dev, state_->ple_key_dev);
      if (!r.ok()) return r;
      r = xe::gemv::matvec_f32(exec_nb, pw.w_value, state_->ple_emb_dev, state_->ple_val_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      // Engram Pass 1 (static): fused key/query norm + signed-sqrt gate + conv norm
      float* normed = state_->ple_scratch_dev;
      float* gate_scalars = state_->ple_scratch_dev + FLAT;
      {
        auto kres = modules_->get_kernel(kModEngram, "engram_fused_gate_norm_f4_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        float* null_f = nullptr;
        const uint32_t one = 1u;
        const uint32_t dim4 = D >> 2;
        uint32_t a = 0;
        r = ze_set_arg(k, a++, state_->res_hc_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->ple_key_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->ple_val_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, pw.w_norm_key); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, pw.w_norm_query); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, pw.w_norm_conv); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, normed); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, gate_scalars); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, HC); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, dim4); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.rms_norm_eps); if (!r.ok()) return r;
        r = ze_launch_1d(exec_nb, k, HC, 128u);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }

      // Engram Pass 2 (mutable arg 7 = conv_pos): dilated causal conv1d (k=4, d=3) + add
      {
        auto kres = modules_->get_kernel(kModEngram, "engram_dilated_conv_add_k4d3_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        float* null_f = nullptr;
        const uint32_t one = 1u;
        uint32_t a = 0;
        r = ze_set_arg(k, a++, state_->res_hc_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->ple_val_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, gate_scalars); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, normed); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, pw.w_conv); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->engram_conv_state()); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_ple_conv_pos_); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, HC); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, D); if (!r.ok()) return r;

        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = ze_launch_1d(exec_nb, k, (FLAT + 63u) / 64u, 64u);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_ple_conv_pos_);
          if (!r.ok()) return r;
        }
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }

      ts0 = mark_ts();  // end engram compute
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());
    }

    // 2a. Pre-attention Hyper-Connection mix
    ts0 = mark_ts();  // start hc_attn
    if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());
    DeferredHcInject attn_def_inj{};
    r = record_hc_mix_fused(cl, exec_nb, cfg, modules_, state_, lw.hc_attn, state_->res_hc_dev,
                            /*with_inject=*/true, /*skip_norm=*/prev_fused_next_norm,
                            &attn_def_inj);
    if (!r.ok()) return r;
    prev_fused_next_norm = false;
    ts0 = mark_ts();  // end hc_attn
    if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

    // 2b. Attention sub-block (Gated DeltaNet or QSA)
    if (!lw.is_qsa) {
      const auto& dn = lw.deltanet;
      auto& dns = state_->deltanet_states()[l];
      uint32_t qkv_stride = dn_cch;
      const float* z_ptr = state_->dn_qkvz_dev;
      uint32_t z_off = dn_cch;
      uint32_t z_stride = dn_cch + dn_vdim;

      // Parallel input projections: w_qkvz (1.5 waves) + w_beta_alpha + 1-WG hc_inject tail!
      r = launch_deferred_hc_inject(exec_nb, cfg, modules_, state_, attn_def_inj);
      if (!r.ok()) return r;
      if (dn.fused_qkvz) {
        r = xe::gemv::matvec_f32(exec_nb, dn.w_qkvz, state_->mixed_dev, state_->dn_qkvz_dev);
        if (!r.ok()) return r;
        qkv_stride = dn_cch + dn_vdim;
      } else {
        r = xe::gemv::matvec_f32(exec_nb, dn.w_qkv, state_->mixed_dev, state_->dn_qkvz_dev);
        if (!r.ok()) return r;
        float* z_dst = state_->dn_qkvz_dev + dn_cch;
        r = xe::gemv::matvec_f32(exec_nb, dn.w_z, state_->mixed_dev, z_dst);
        if (!r.ok()) return r;
        qkv_stride = dn_cch;
        z_ptr = z_dst;
        z_off = 0u;
        z_stride = dn_vdim;
      }
      if (!dn.fused_ba) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED,
                                 "Qwen4DecodeGraph: split ssm_beta/ssm_alpha not wired");
      }
      r = xe::gemv::matvec_f32(exec_nb, dn.w_beta_alpha, state_->mixed_dev, state_->dn_ba_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end dn_in_proj / start dn_seq
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      // Independent seq ops: deltanet_prep_gates and causal_conv1d_silu run concurrently!
      r = xe::seq::deltanet_prep_gates(exec_nb, state_->dn_ba_dev, dn.dt_bias, dn.ssm_a,
                                       state_->dn_gd_dev, state_->dn_beta_dev, nullptr, 1u,
                                       cfg.deltanet_num_v_heads, 0u, cfg.deltanet_num_v_heads,
                                       2u * cfg.deltanet_num_v_heads);
      if (!r.ok()) return r;

      {
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = xe::seq::causal_conv1d_silu(exec_nb, state_->dn_qkvz_dev, qkv_stride, dn.w_conv,
                                        nullptr, state_->dn_conv_silu_dev, dns.conv_state,
                                        patched_dn_conv_pos_[l], 1u, dn_cch, 4u);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_dn_conv_pos_[l]);
          if (!r.ok()) return r;
        }
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = xe::seq::deltanet_split_l2_norm(exec_nb, state_->dn_conv_silu_dev, state_->dn_q_dev,
                                          state_->dn_k_dev, state_->dn_v_dev, 1u,
                                          cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
                                          cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim,
                                          cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      if (state_->deltanet_state_bf16() && dns.ssm_state_bf16 != nullptr) {
        r = xe::seq::deltanet_bf16_decode(exec_nb, state_->dn_q_dev, state_->dn_k_dev,
                                          state_->dn_v_dev, state_->dn_gd_dev, state_->dn_beta_dev,
                                          dns.ssm_state_bf16, state_->dn_o_dev,
                                          cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
                                          cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim);
      } else {
        r = xe::seq::deltanet_recurrent(exec_nb, state_->dn_q_dev, state_->dn_k_dev,
                                        state_->dn_v_dev, state_->dn_gd_dev, state_->dn_beta_dev,
                                        dns.ssm_state, state_->dn_o_dev, 1u,
                                        cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
                                        cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim);
      }
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = xe::seq::deltanet_norm_gated(exec_nb, state_->dn_o_dev, dn.ssm_norm, z_ptr, z_off,
                                       z_stride, state_->dn_onorm_dev, 1u, cfg.deltanet_num_v_heads,
                                       cfg.deltanet_head_v_dim, cfg.rms_norm_eps,
                                       deltanet_sigmoid_gate_);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end dn_seq / start dn_out_proj
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      r = xe::gemv::matvec_f32(exec_nb, dn.w_out, state_->dn_onorm_dev, state_->y_sub_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end dn_out_proj
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());
    } else {
      const auto& q = lw.qsa;
      auto& qs = state_->qsa_states()[l];

      // All 5 QSA input projections + 1-WG hc_inject tail are independent -> 1 barrier!
      // v1.8 T08 lossless QSA_SKIP: when !rec_cfg.use_qsa_mask (pos0 + 1 <= budget), skip
      // idx_q_proj (and also idx_k_proj + indexer update ONLY when immutable max_context_rows
      // <= budget so growing conversation slots never lose indexer pools [0..511]).
      const bool dg_skip_idx_q = !rec_cfg.use_qsa_mask && qsa_skip_enabled_;
      const bool dg_skip_idx_k =
          dg_skip_idx_q && (state_->max_context_rows() <= cfg.indexer_budget);
      r = launch_deferred_hc_inject(exec_nb, cfg, modules_, state_, attn_def_inj);
      if (!r.ok()) return r;
      r = xe::gemv::matvec_f32(exec_nb, q.wq, state_->mixed_dev, state_->qsa_qg_raw_dev);
      if (!r.ok()) return r;
      r = xe::gemv::matvec_f32(exec_nb, q.wk, state_->mixed_dev, state_->qsa_k_raw_dev);
      if (!r.ok()) return r;
      r = xe::gemv::matvec_f32(exec_nb, q.wv, state_->mixed_dev, state_->qsa_v_raw_dev);
      if (!r.ok()) return r;
      if (!dg_skip_idx_q) {
        r = xe::gemv::matvec_f32(exec_nb, q.idx_q_proj, state_->mixed_dev,
                                 state_->qsa_idx_q_raw_dev);
        if (!r.ok()) return r;
      }
      if (!dg_skip_idx_k) {
        r = xe::gemv::matvec_f32(exec_nb, q.idx_k_proj, state_->mixed_dev,
                                 state_->qsa_idx_k_raw_dev);
        if (!r.ok()) return r;
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end qsa_in_proj / start qsa_seq
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      // Fused indexer Q + K_raw + conditional K_pool update (mutable arg 7 = pos0).
      // When pruned (use_qsa_mask), defer qsa_prepare_qkv (18 WGs) to overlap with the
      // 1-WG qsa_indexer_select_from_scores kernel on the 7 otherwise-idle Xe-cores!
      auto record_qsa_prepare_qkv = [&]() -> Result<void> {
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        Result<void> pr = Result<void>::Ok();
        if (mrope_active) {
          pr = xe::seq::qsa_prepare_qkv_q8g32_mrope(
              exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev,
              q.q_norm, q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
              reinterpret_cast<uint8_t*>(qs.k_cache), reinterpret_cast<uint8_t*>(qs.v_cache),
              nullptr, nullptr, patched_pos0_, 1u, cfg.qsa_num_attention_heads,
              cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
              cfg.rms_norm_eps, state_->vision_pos3(), mrope_sec_h, mrope_sec_w);
        } else if (state_->kv_quant_mode() == KvQuantMode::Q8G32) {
          pr = xe::seq::qsa_prepare_qkv_q8g32(
              exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev,
              q.q_norm, q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
              reinterpret_cast<uint8_t*>(qs.k_cache), reinterpret_cast<uint8_t*>(qs.v_cache),
              nullptr, nullptr, patched_pos0_, 1u, cfg.qsa_num_attention_heads,
              cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
              cfg.rms_norm_eps);
        } else {
          pr = xe::seq::qsa_prepare_qkv(exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev,
                                        state_->qsa_v_raw_dev, q.q_norm, q.k_norm,
                                        state_->qsa_q_dev, state_->qsa_gate_dev, qs.k_cache,
                                        qs.v_cache, nullptr, nullptr, patched_pos0_, 1u,
                                        cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
                                        cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
                                        cfg.rms_norm_eps);
        }
        if (!pr.ok()) return pr;
        if (cl.is_mutable()) {
          pr = cl.register_mutable_u32_arg(cmd_id, 11u, &patched_pos0_);
          if (!pr.ok()) return pr;
        }
        return Result<void>::Ok();
      };

      if (!rec_cfg.use_qsa_mask) {
        r = record_qsa_prepare_qkv();
        if (!r.ok()) return r;
      }

      const bool layer_i8_indexer = decode_i8_indexer && qs.idx_k_pool != nullptr &&
                                    qs.idx_k_pool_i8 != nullptr &&
                                    qs.idx_k_pool_scale_fp16 != nullptr;
      xe::XeMutableU32Patcher mut_pos0{};
      if (cl.is_mutable()) {
        mut_pos0.user = &cl;
        mut_pos0.next_cmd_id = &dg_cmdlist_next_id_cb;
        mut_pos0.register_u32 = &dg_cmdlist_reg_u32_cb;
        mut_pos0.value_ptr = &patched_pos0_;
      }

      if (dg_skip_idx_k) {
        r = cl.append_barrier();
        if (!r.ok()) return r;
      } else if (qsa_i8_verify_enabled_ && layer_i8_indexer) {
        // v1.6 Ticket 04/07: single-launch fused Q + K_raw + conditional FP16/INT8 K_pool update
        if (mrope_active) {
          r = xe::seq::qsa_indexer_update_i8_mrope(
              exec_nb, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm,
              q.idx_k_norm, state_->qsa_idx_q_dev, qs.idx_k_raw, qs.idx_k_pool, qs.idx_k_pool_i8,
              qs.idx_k_pool_scale_fp16, patched_pos0_, 1u, idx_nh, idx_hd, cfg.qsa_rotary_dim,
              cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps, state_->vision_pos3(),
              state_->vision_pool_pos3(), mrope_sec_h, mrope_sec_w, xe::seq::PagedKvDesc{},
              cl.is_mutable() ? &mut_pos0 : nullptr);
        } else {
          r = xe::seq::qsa_indexer_update_i8(
              exec_nb, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm,
              q.idx_k_norm, state_->qsa_idx_q_dev, qs.idx_k_raw, qs.idx_k_pool, qs.idx_k_pool_i8,
              qs.idx_k_pool_scale_fp16, patched_pos0_, 1u, idx_nh, idx_hd, cfg.qsa_rotary_dim,
              cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps, xe::seq::PagedKvDesc{},
              cl.is_mutable() ? &mut_pos0 : nullptr);
        }
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      } else {
        if (mrope_active) {
          r = xe::seq::qsa_indexer_update_mrope(
              exec_nb, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm,
              q.idx_k_norm, state_->qsa_idx_q_dev, qs.idx_k_raw, qs.idx_k_pool, patched_pos0_, 1u,
              idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps,
              state_->vision_pos3(), state_->vision_pool_pos3(), mrope_sec_h, mrope_sec_w,
              cl.is_mutable() ? &mut_pos0 : nullptr);
          if (!r.ok()) return r;
        } else {
          auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_q_kraw_kpool_decode_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->qsa_idx_q_raw_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_idx_k_raw_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, q.idx_q_norm); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, q.idx_k_norm); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_idx_q_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_raw); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_pool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_pos0_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_nh); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_rotary_dim); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_rope_theta); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.rms_norm_eps); if (!r.ok()) return r;

          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, idx_nh + 1u, 64u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_pos0_);
            if (!r.ok()) return r;
          }
        }
        r = cl.append_barrier();
        if (!r.ok()) return r;
        // Ticket 15: incremental INT8 indexer pool for the pool completed by this token (1-WG kernel
        // early-returns when num_new_pools == 0). Kept in every graph (pruned or not) so the I8 cache
        // is already current when the sequence later crosses the indexer budget.
        if (layer_i8_indexer) {
          auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_k_pool_i8_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          const uint32_t* null_pt = nullptr;
          uint32_t a = 0;
          r = ze_set_arg(k, a++, qs.idx_k_pool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_pool_i8); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_pool_scale_fp16); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_first_pool_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_num_new_pools_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, 1u, 16u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 5u, &patched_first_pool_);
            if (!r.ok()) return r;
            r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_num_new_pools_);
            if (!r.ok()) return r;
          }
          if (rec_cfg.use_qsa_mask) {
            r = cl.append_barrier();
            if (!r.ok()) return r;
          }
        }
      }
      ts0 = mark_ts();  // end qsa prep / start indexer scores (T17 sub-stage split)
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      if (rec_cfg.use_qsa_mask) {
        // Stage 1: parallel multi-WG indexer score computation across all 8 Xe-cores
        if (qsa_i8_verify_enabled_ && layer_i8_indexer) {
          r = xe::seq::qsa_indexer_scores_i8_verify(
              exec_nb, state_->qsa_idx_q_dev, qs.idx_k_pool_i8, qs.idx_k_pool_scale_fp16,
              state_->qsa_idx_scores_dev, patched_pos0_, 1u, idx_nh, idx_hd, kpool,
              cfg.indexer_budget, xe::seq::PagedKvDesc{}, cl.is_mutable() ? &mut_pos0 : nullptr);
          if (!r.ok()) return r;
          r = cl.append_barrier();
          if (!r.ok()) return r;
        } else if (layer_i8_indexer) {
          auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_scores_i8_xmx_prefill_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          const uint32_t one = 1u;
          const uint32_t* null_pt = nullptr;
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->qsa_idx_q_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_pool_i8); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_pool_scale_fp16); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_idx_scores_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_pos0_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.indexer_budget); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_qsa_score_blocks_); if (!r.ok()) return r;
          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, kDecodeGraphIdxScoreWgs, 64u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_pos0_);
            if (!r.ok()) return r;
            r = cl.register_mutable_u32_arg(cmd_id, 11u, &patched_qsa_score_blocks_);
            if (!r.ok()) return r;
          }
          r = cl.append_barrier();
          if (!r.ok()) return r;
        } else {
          auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_scores_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          const uint32_t one = 1u;
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->qsa_idx_q_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_pool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_idx_scores_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_pos0_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_nh); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.indexer_budget); if (!r.ok()) return r;

          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, kDecodeGraphIdxScoreWgs, 64u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 3u, &patched_pos0_);
            if (!r.ok()) return r;
          }
          r = cl.append_barrier();
          if (!r.ok()) return r;
        }
        ts0 = mark_ts();  // end indexer scores / start indexer select
        if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());
        // Stage 2: top-512 block selection -> compact block IDs (when compact_split is active) or
        // visible_mask_dev (multi-WG partitioned radix when ARCJET_QSA_RADIX_TOPK=1, else legacy
        // 1-WG 8-way binary search) OVERLAPPED with qsa_prepare_qkv -> 1 shared barrier!
        if (radix_active) {
          r = xe::seq::qsa_indexer_select_compact_partitioned(
              exec_nb, state_->qsa_idx_scores_dev,
              use_compact_split ? state_->qsa_selected_blocks_dev : nullptr,
              use_compact_split ? state_->qsa_selected_counts_dev : nullptr,
              patched_pos0_, 1u, kpool, cfg.indexer_budget, /*forced_partitions=*/0u,
              cl.is_mutable() ? &mut_pos0 : nullptr,
              use_compact_split ? nullptr : state_->qsa_visible_mask_dev,
              /*visible_mask_stride=*/0u);
          if (!r.ok()) return r;
        } else {
          auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_select_from_scores_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          const uint32_t one = 1u;
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->qsa_idx_scores_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_visible_mask_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_pos0_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.indexer_budget); if (!r.ok()) return r;

          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, 1u, 256u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 2u, &patched_pos0_);
            if (!r.ok()) return r;
          }
        }
        r = record_qsa_prepare_qkv();
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      } else {
        ts0 = mark_ts();  // unpruned: empty indexer-scores interval keeps slot order fixed
        if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());
      }
      ts0 = mark_ts();  // end indexer select / start attention
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      // Flash QSA decode attention: GQA-8 shared-KV Split-S + FP32 log-sum-exp reduce
      // (can overlap Stage 1 with k_pool when !use_qsa_mask!)
      {
        float* qsa_split_scr = lookup_qsa_graph_scratch(this);
        const bool use_gqa_split = (cfg.qsa_head_dim == 256u) && (cfg.qsa_num_kv_heads > 0u) &&
                                   ((cfg.qsa_num_attention_heads % cfg.qsa_num_kv_heads) == 0u) &&
                                   (qsa_split_scr != nullptr);
        if (use_compact_split) {
          r = xe::seq::qsa_flash_compact_gqa8_split_q8g32(
              exec_nb, state_->qsa_q_dev, state_->qsa_gate_dev,
              reinterpret_cast<const uint8_t*>(qs.k_cache),
              reinterpret_cast<const uint8_t*>(qs.v_cache),
              state_->qsa_selected_blocks_dev, state_->qsa_selected_counts_dev, nullptr,
              state_->qsa_attn_gated_dev, patched_pos0_, 1u, cfg.qsa_num_attention_heads,
              cfg.qsa_num_kv_heads, cfg.qsa_head_dim, kpool, cfg.indexer_budget,
              xe::seq::PagedKvDesc{}, cl.is_mutable() ? &mut_pos0 : nullptr);
          if (!r.ok()) return r;
          r = cl.append_barrier();
          if (!r.ok()) return r;
        } else if (use_gqa_split) {
          const uint32_t one = 1u;
          const uint32_t use_mask_u32 = rec_cfg.use_qsa_mask ? 1u : 0u;
          const uint32_t gqa_group = cfg.qsa_num_attention_heads / cfg.qsa_num_kv_heads;
          const uint32_t q_chunks = (gqa_group + 7u) >> 3;
          const uint32_t split_wgs = cfg.qsa_num_kv_heads * q_chunks * kDecodeGraphQsaSplits;
          float* split_acc_dev = qsa_split_scr;
          float* split_ml_dev = qsa_split_scr +
                                static_cast<size_t>(cfg.qsa_num_attention_heads) *
                                    kDecodeGraphQsaSplits * 256u;

          // Stage 1: GQA-8 shared-KV Split-S (mutable arg 6 = pos0)
          {
            const char* split_kname =
                (state_->kv_quant_mode() == KvQuantMode::Q8G32)
                    ? (xe::seq::qsa_q8g32_split_fast_enabled()
                           ? "qsa_flash_decode_gqa8_split_q8g32_kernel"
                           : "qsa_flash_decode_gqa8_split_q8g32_legacy_kernel")
                    : "qsa_flash_decode_gqa8_split_kernel";
            auto kres = modules_->get_kernel(kModQsa, split_kname);
            if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
            ze_kernel_handle_t k = kres.value();
            uint32_t a = 0;
            r = ze_set_arg(k, a++, state_->qsa_q_dev); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, qs.k_cache); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, qs.v_cache); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, state_->qsa_visible_mask_dev); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, split_acc_dev); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, split_ml_dev); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, patched_pos0_); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, cfg.qsa_num_attention_heads); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, cfg.qsa_num_kv_heads); if (!r.ok()) return r;
            // Fixed max-split grid + fixed max-split split_ml base; num_splits is patched per
            // step (adaptive policy, recomputed from patched_pos0_). Non-mutable fallback bakes 32.
            const uint32_t splits_arg =
                cl.is_mutable() ? patched_qsa_splits_ : kDecodeGraphQsaSplits;
            r = ze_set_arg(k, a++, splits_arg); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, use_mask_u32); if (!r.ok()) return r;

            uint64_t cmd_id = 0;
            if (cl.is_mutable()) {
              auto cid = cl.next_mutable_command_id();
              if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
              cmd_id = cid.value();
            }
            r = ze_launch_1d(exec_nb, k, split_wgs, 128u);
            if (!r.ok()) return r;
            if (cl.is_mutable()) {
              r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_pos0_);
              if (!r.ok()) return r;
              r = cl.register_mutable_u32_arg(cmd_id, 10u, &patched_qsa_splits_);
              if (!r.ok()) return r;
            }
            r = cl.append_barrier();
            if (!r.ok()) return r;
          }

          // Stage 2: FP32 log-sum-exp combine + sigmoid gate (mutable arg 7 = num_splits)
          {
            auto kres = modules_->get_kernel(kModQsa, "qsa_flash_decode_gqa8_reduce_kernel");
            if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
            ze_kernel_handle_t k = kres.value();
            float* null_f = nullptr;
            uint32_t a = 0;
            r = ze_set_arg(k, a++, split_acc_dev); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, split_ml_dev); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, state_->qsa_gate_dev); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, state_->qsa_attn_gated_dev); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, cfg.qsa_num_attention_heads); if (!r.ok()) return r;
            const uint32_t reduce_splits_arg =
                cl.is_mutable() ? patched_qsa_splits_ : kDecodeGraphQsaSplits;
            r = ze_set_arg(k, a++, reduce_splits_arg); if (!r.ok()) return r;
            uint64_t cmd_id = 0;
            if (cl.is_mutable()) {
              auto cid = cl.next_mutable_command_id();
              if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
              cmd_id = cid.value();
            }
            r = ze_launch_1d(exec_nb, k, cfg.qsa_num_attention_heads * 2u, 64u);
            if (!r.ok()) return r;
            if (cl.is_mutable()) {
              r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_qsa_splits_);
              if (!r.ok()) return r;
            }
            r = cl.append_barrier();
            if (!r.ok()) return r;
          }
        } else {
          const char* sg16_kname = (state_->kv_quant_mode() == KvQuantMode::Q8G32)
                                       ? "qsa_flash_decode_sg16_q8g32_kernel"
                                       : "qsa_flash_decode_sg16_kernel";
          auto kres = modules_->get_kernel(kModQsa, sg16_kname);
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          float* null_f = nullptr;
          const uint32_t one = 1u;
          const uint32_t use_mask_u32 = rec_cfg.use_qsa_mask ? 1u : 0u;
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->qsa_q_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_gate_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.k_cache); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.v_cache); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_visible_mask_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_attn_gated_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_pos0_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_num_attention_heads); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_num_kv_heads); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_head_dim); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, use_mask_u32); if (!r.ok()) return r;

          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, cfg.qsa_num_attention_heads, 16u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_pos0_);
            if (!r.ok()) return r;
          }
          r = cl.append_barrier();
          if (!r.ok()) return r;
        }
      }

      ts0 = mark_ts();  // end qsa_seq / start qsa_out_proj
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      r = xe::gemv::matvec_f32(exec_nb, q.wo, state_->qsa_attn_gated_dev, state_->y_sub_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end qsa_out_proj
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());
    }

    // 2c + 2d. Post-attention HC combine + Pre-FFN HC mix (fused combine + RMSNorm!)
    DeferredHcInject ffn_def_inj{};
    if (can_fuse_combine_norm) {
      r = launch_hc_combine_rms_norm_f4(exec_nb, modules_, state_->res_hc_dev, state_->y_sub_dev,
                                        state_->inject_dev, lw.hc_ffn.w_norm, state_->x_norm_dev,
                                        HC, D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = record_hc_mix_fused(cl, exec_nb, cfg, modules_, state_, lw.hc_ffn, state_->res_hc_dev,
                              /*with_inject=*/true, /*skip_norm=*/true, &ffn_def_inj);
      if (!r.ok()) return r;
    } else {
      r = xe::seq::hc_combine(exec_nb, state_->res_hc_dev, state_->y_sub_dev, state_->inject_dev,
                              1u, HC, D);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = record_hc_mix(cl, exec_nb, lw.hc_ffn, state_->res_hc_dev, /*with_inject=*/true);
      if (!r.ok()) return r;
    }

    ts0 = mark_ts();  // end hc_ffn / start moe_gemv
    if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

    // 2e. MoE + Shared Expert FFN (Ticket 42: 4-barrier co-scheduled wave when quantized -> -120 barriers/tok)
    const auto& moe = lw.moe;
    // Ticket 14: when next subblock is HC attention, fuse stage-4 shared_expert_gate_add into
    // the post-FFN combine+norm kernel (skips Stage 4 launch + barrier; time stays attributed
    // to the hc_post_ffn interval below).
    const bool fuse_gate_post_ffn_norm =
        can_fuse_combine_norm && !(use_ple_ && (l + 1u) == cfg.ple_layer_id);
    const bool coschedule_moe = can_coschedule_decode_moe(moe, coschedule_moe_enabled_);
    // Ticket 20: single-launch fused shared gate+up+SwiGLU (bit-identical to two W4 v2
    // matvecs + swiglu_mul_f4_kernel). Falls back to the legacy 2-launch + swiglu_mul
    // sequence when the shared matrices are not eligible (e.g. non-W4 or A/B kill-switch).
    const bool fuse_shared_gate_up =
        coschedule_moe &&
        xe::gemv::dense_gate_up_swiglu_supported(moe.w_sh_gate, moe.w_sh_up);
    if (coschedule_moe) {
      // Stage 1: deferred_hc_inject + shared gate+up(+SwiGLU) + w_router -> barrier 1.
      // Both Ticket 20 fused kernels are single launches with no internal barrier
      // (router FP32 256x2048 uses intra-WG Split-K instead of stage1 -> barrier -> reduce).
      r = launch_deferred_hc_inject(exec_nb, cfg, modules_, state_, ffn_def_inj);
      if (!r.ok()) return r;
      if (fuse_shared_gate_up) {
        r = xe::gemv::dense_gate_up_swiglu_f32(exec_nb, moe.w_sh_gate, moe.w_sh_up,
                                                state_->mixed_dev, state_->moe_gate_dev);
        if (!r.ok()) return r;
      } else {
        r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_gate, state_->mixed_dev, state_->moe_gate_dev);
        if (!r.ok()) return r;
        r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_up, state_->mixed_dev, state_->moe_up_dev);
        if (!r.ok()) return r;
      }
      r = xe::gemv::matvec_f32(exec_nb, moe.w_router, state_->mixed_dev,
                               state_->moe_router_logits_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end stage 1 (moe_gemv) / start stage 2 (moe_seq)
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      // Stage 2: moe_router_topk_softmax (+ legacy swiglu_mul when shared fusion is off) ->
      // barrier 2
      r = xe::seq::moe_router_topk_softmax(exec_nb, state_->moe_router_logits_dev,
                                           state_->moe_expert_ids_dev,
                                           state_->moe_expert_weights_dev, 1u, cfg.num_experts,
                                           cfg.num_experts_per_tok, router_tail_cfg_);
      if (!r.ok()) return r;
      if (!fuse_shared_gate_up) {
        r = xe::seq::swiglu_mul(exec_nb, state_->moe_gate_dev, state_->moe_up_dev,
                                state_->moe_gate_dev, cfg.shared_expert_intermediate_size);
        if (!r.ok()) return r;
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end stage 2 (moe_seq) / start stage 3 (moe_gemv)
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      // Stage 3: moe_swiglu_decode (uses private h_dev, writes y_sub_dev) + w_sh_down (writes
      // moe_out_dev) -> barrier 3
      r = xe::gemv::moe_swiglu_decode(exec_nb, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down,
                                      state_->moe_expert_ids_dev, state_->moe_expert_weights_dev,
                                      cfg.num_experts_per_tok, state_->mixed_dev,
                                      state_->moe_gate_dev, state_->moe_up_dev, state_->moe_out_dev,
                                      state_->y_sub_dev);
      if (!r.ok()) return r;
      r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_down, state_->moe_gate_dev, state_->moe_out_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end stage 3 (moe_gemv) / start stage 4 (moe_seq)
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      // Stage 4: shared_expert_gate_add -> barrier 4 (fused into post-FFN kernel when enabled)
      if (!fuse_gate_post_ffn_norm) {
        r = xe::seq::shared_expert_gate_add(exec_nb, state_->mixed_dev, moe.w_sh_gate_scalar,
                                            state_->moe_out_dev, state_->y_sub_dev, 1u, D);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }

      ts0 = mark_ts();  // end stage 4 (moe_seq) / start hc_post_ffn
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());
    } else {
      r = xe::gemv::matvec_f32(exec_nb, moe.w_router, state_->mixed_dev,
                               state_->moe_router_logits_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end router_gemv / start router_topk
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      // Overlap 1-WG hc_inject tail (34 KB) with 1-WG router_topk (7 idle Xe-cores, 0 extra barrier!)
      r = launch_deferred_hc_inject(exec_nb, cfg, modules_, state_, ffn_def_inj);
      if (!r.ok()) return r;
      r = xe::seq::moe_router_topk_softmax(exec_nb, state_->moe_router_logits_dev,
                                           state_->moe_expert_ids_dev,
                                           state_->moe_expert_weights_dev, 1u, cfg.num_experts,
                                           cfg.num_experts_per_tok, router_tail_cfg_);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end router_topk / start moe_swiglu_decode
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      // GPU-side indirect MoE decode (internally synchronizes its gate+up -> down stages)
      r = xe::gemv::moe_swiglu_decode(exec_nb, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down,
                                      state_->moe_expert_ids_dev, state_->moe_expert_weights_dev,
                                      cfg.num_experts_per_tok, state_->mixed_dev,
                                      state_->moe_gate_dev, state_->moe_up_dev, state_->moe_out_dev,
                                      state_->y_sub_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      // Shared expert gate + up are independent -> single barrier!
      r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_gate, state_->mixed_dev, state_->moe_gate_dev);
      if (!r.ok()) return r;
      r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_up, state_->mixed_dev, state_->moe_up_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end sh_gate+up / start swiglu_mul
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      r = xe::seq::swiglu_mul(exec_nb, state_->moe_gate_dev, state_->moe_up_dev,
                              state_->moe_gate_dev, cfg.shared_expert_intermediate_size);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end swiglu_mul / start sh_down
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_down, state_->moe_gate_dev, state_->moe_out_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      ts0 = mark_ts();  // end sh_down / start sh_gate_add
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

      if (!fuse_gate_post_ffn_norm) {
        r = xe::seq::shared_expert_gate_add(exec_nb, state_->mixed_dev, moe.w_sh_gate_scalar,
                                            state_->moe_out_dev, state_->y_sub_dev, 1u, D);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }

      ts0 = mark_ts();  // end sh_gate_add / start hc_post_ffn
      if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());
    }

    // 2f. Post-FFN Hyper-Connection combine (fuses shared-expert gate-add + next HC RMSNorm
    // unless Engram precedes it!)
    if (fuse_gate_post_ffn_norm) {
      const float* next_w_norm =
          (l + 1u < L) ? weights_->layers()[l + 1u].hc_attn.w_norm : weights_->hc_head().w_norm;
      r = launch_shared_gate_hc_combine_rms_norm_f4(
          exec_nb, modules_, state_->mixed_dev, moe.w_sh_gate_scalar, state_->moe_out_dev,
          state_->y_sub_dev, state_->res_hc_dev, state_->inject_dev, next_w_norm,
          state_->x_norm_dev, HC, D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = true;
    } else {
      r = xe::seq::hc_combine(exec_nb, state_->res_hc_dev, state_->y_sub_dev, state_->inject_dev,
                              1u, HC, D);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = false;
    }

    ts0 = mark_ts();  // end layer
    if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());
  }

  // 3. Final head collapse -> lm_head -> copy logits to USM_Host (all in same single command list!)
  r = record_hc_mix_fused(cl, exec_nb, cfg, modules_, state_, weights_->hc_head(),
                          state_->res_hc_dev, /*with_inject=*/false,
                          /*skip_norm=*/prev_fused_next_norm);
  if (!r.ok()) return r;

  ts0 = mark_ts();  // end head_hc / start lm_head
  if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

  if (rec_cfg.select_mode == DecodeSelectMode::HeadHiddenOnly) {
    if (hi4_mixed_host_ != nullptr) {
      r = cl.append_memcpy(hi4_mixed_host_, state_->mixed_dev,
                           static_cast<size_t>(cfg.hidden_size) * sizeof(float));
      if (!r.ok()) return r;
    }
    if (decode_mixed_host_ != nullptr) {
      r = cl.append_memcpy(decode_mixed_host_, state_->mixed_dev,
                           static_cast<size_t>(cfg.hidden_size) * sizeof(float));
      if (!r.ok()) return r;
    }
    ts0 = mark_ts();
    if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());
    return cl.close();
  }

  const uint32_t tl_k2 = decode_graph_two_level_k2(
      rec_cfg.select_mode, rec_cfg.top_k, rec_cfg.compute_z_all, rec_cfg.min_p);
  const xe::gemv::TwoLevelHeadBackend tl_backend = xe::gemv::resolve_two_level_backend(
      weights_->two_level_lm_head_backend(),
      weights_->has_two_level_lm_head_cpu() && decode_mixed_host_ != nullptr,
      weights_->has_two_level_lm_head_gpu() && two_level_scratch_.device_buf != nullptr &&
          two_level_cand_ids_dev_ != nullptr && two_level_cand_logits_dev_ != nullptr);
  const uint32_t screen_top_k =
      decode_graph_screened_top_k(rec_cfg.select_mode, rec_cfg.top_k, rec_cfg.compute_z_all);
  if (tl_k2 > 0u && tl_backend == xe::gemv::TwoLevelHeadBackend::GpuXe) {
    const uint32_t k1 = std::min<uint32_t>(cfg.vocab_size, xe::gemv::kTwoLevelDefaultK1);
    r = xe::gemv::lm_head_two_level_gpu_f32(
        exec_nb, weights_->two_level_lm_head_gpu(), state_->mixed_dev, 1u, k1,
        std::min<uint32_t>(tl_k2, cfg.vocab_size), two_level_scratch_, two_level_cand_ids_dev_,
        two_level_cand_logits_dev_, /*argmax_out_dev=*/nullptr, /*forced_row_ids_dev=*/nullptr,
        state_->logits_dev, cfg.vocab_size);
  } else if (screen_top_k > 0u && weights_->has_proxy3_lm_head() &&
      proxy3_scratch_.device_buf != nullptr && proxy3_cand_ids_dev_ != nullptr &&
      proxy3_cand_logits_dev_ != nullptr) {
    r = xe::gemv::lm_head_proxy3_topk_rescore_f32(
        exec_nb, weights_->proxy3_lm_head(), state_->mixed_dev, 1u,
        xe::gemv::kScreenedMaxTopK, proxy3_scratch_, proxy3_cand_ids_dev_,
        proxy3_cand_logits_dev_, /*forced_row_ids_dev=*/nullptr, state_->logits_dev);
  } else if (screen_top_k > 0u && weights_->has_hi6_lm_head() &&
             hi6_scratch_.device_buf != nullptr) {
    r = xe::gemv::lm_head_hi6_screen_f32(exec_nb, weights_->hi6_lm_head(), state_->mixed_dev, 1u,
                                         screen_top_k, hi6_scratch_, state_->logits_dev,
                                         /*forced_row_ids_dev=*/nullptr);
  } else {
    r = xe::gemv::matvec_f32(exec_nb, weights_->lm_head(), state_->mixed_dev, state_->logits_dev);
  }
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  ts0 = mark_ts();  // end lm_head / start logits_copy or on-device token selection
  if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

  if (rec_cfg.select_mode == DecodeSelectMode::Greedy) {
    r = xe::gemv::token_select_argmax(exec_nb, state_->logits_dev, cfg.vocab_size, select_scratch_);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = cl.append_memcpy(greedy_host_, select_scratch_.greedy_out_dev,
                         sizeof(xe::gemv::TokenSelectGreedyResult));
    if (!r.ok()) return r;
  } else if (rec_cfg.select_mode == DecodeSelectMode::TopK) {
    r = xe::gemv::token_select_topk(exec_nb, state_->logits_dev, cfg.vocab_size, rec_cfg.top_k,
                                    select_scratch_, rec_cfg.compute_z_all,
                                    rec_cfg.inv_temperature);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = cl.append_memcpy(topk_host_, select_scratch_.topk_out_dev,
                         xe::gemv::token_select_topk_copy_bytes(rec_cfg.top_k));
    if (!r.ok()) return r;
  } else if (rec_cfg.select_mode == DecodeSelectMode::DualPivotSample) {
    const bool wide_vocab_mode =
        (rec_cfg.top_k == 0u || rec_cfg.top_k > xe::gemv::kTokenSelectMaxTopK);
    xe::gemv::TokenSelectMutablePatcher patcher{};
    if (cl.is_mutable()) {
      patcher.user = &cl;
      patcher.next_cmd_id = &dg_cmdlist_next_id_cb;
      patcher.register_u32 = &dg_cmdlist_reg_u32_cb;
      patcher.inv_temp_bits = &patched_sample_inv_temp_bits_;
      patcher.top_p_bits = &patched_sample_top_p_bits_;
      patcher.min_p_bits = &patched_sample_min_p_bits_;
      patcher.top_k = &patched_sample_top_k_;
      patcher.seed_lo = &patched_sample_seed_lo_;
      patcher.seed_hi = &patched_sample_seed_hi_;
      patcher.seq_pos = &patched_pos0_;
    }
    r = xe::gemv::token_select_sample(
        exec_nb, state_->logits_dev, cfg.vocab_size, rec_cfg.temperature, patched_sample_top_k_,
        rec_cfg.top_p, patched_sample_seed_lo_, patched_sample_seed_hi_, patched_pos0_,
        /*subseq=*/0u, select_scratch_, sampled_token_dev_, wide_vocab_mode,
        /*vocab_map_dev=*/nullptr, /*out_active_probs_dev=*/nullptr,
        cl.is_mutable() ? &patcher : nullptr, rec_cfg.min_p, /*use_dual_pivot=*/true);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = cl.append_memcpy(sampled_token_host_, sampled_token_dev_, sizeof(uint32_t));
    if (!r.ok()) return r;
  } else {
    r = cl.append_memcpy(state_->logits_host(), state_->logits_dev,
                         static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    if (!r.ok()) return r;
  }

  ts0 = mark_ts();  // end total
  if (!ts0.ok()) return Result<void>::Err(ts0.error(), ts0.message());

  return cl.close();
#endif
}

Result<void> Qwen4DecodeGraph::execute_recorded_graph(runtime::PreRecordedCmdList& active_cl,
                                                      uint32_t token_id,
                                                      uint32_t pos0,
                                                      uint32_t max_visible_pools) {
#ifndef ARCJET_ENABLE_GPU
  (void)active_cl;
  (void)token_id;
  (void)pos0;
  (void)max_visible_pools;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const auto& cfg = weights_->config();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  {
    auto eir = ensure_backbone_i8_pools(pos0 / kpool);
    if (!eir.ok()) return eir;
  }

  // 1. Append token to pre-reserved history (zero heap alloc!) and kick off async P-core Engram prefetch.
  state_->token_history().push_back(token_id);
  if (use_ple_) {
    auto er = engram_ready_event_.reset_from_host();
    if (!er.ok()) return er;
    er = engram_->prefetch_async(state_->token_history().data(), pos0, 1u,
                                 state_->engram_emb_host());
    if (!er.ok()) return er;
  }

  // 2. Update USM_Host uniform & pre-allocated scalar patch values (zero heap allocs!).
  uniform_host_->token_id = token_id;
  uniform_host_->seq_pos = pos0;
  uniform_host_->kv_len = pos0 + 1u;
  uniform_host_->n_pool = max_visible_pools;
  uniform_host_->engram_slot = state_->engram_conv_pos();
  uniform_host_->step_seq = pos0 + 1u;

  patched_pos0_ = pos0;
  patched_ple_conv_pos_ = state_->engram_conv_pos();
  const uint32_t old_pools = pos0 / kpool;
  const uint32_t new_pools = (pos0 + 1u) / kpool;
  patched_first_pool_ = old_pools;
  patched_num_new_pools_ = (new_pools > old_pools) ? (new_pools - old_pools) : 0u;
  patched_qsa_splits_ = xe::seq::qsa_decode_splits(pos0, 1u);
  patched_qsa_score_blocks_ = decode_qsa_i8_blocks_per_split(pos0, kpool);
  if (state_->rope().active()) {
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) {
      if (use_ple_) (void)engram_->wait_ready();
      return eb;
    }
    vision::fill_rope_pos3(state_->rope(), pos0, 1u, state_->vision_pos3());
    if (new_pools > old_pools) {
      vision::write_pool_pos3(state_->rope(), old_pools, new_pools, kpool,
                              state_->vision_pool_pos3());
    }
  }

  auto& dn_states = state_->deltanet_states();
  const uint32_t L = cfg.num_hidden_layers;
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      patched_dn_conv_pos_[l] = dn_states[l].conv_pos;
    }
  }

  // 3. Patch mutable scalar args & submit 1 x zeCommandQueueExecuteCommandLists asynchronously!
  auto r = active_cl.commit_mutable_updates();
  if (!r.ok()) {
    if (use_ple_) {
      (void)engram_->wait_ready();
    }
    return r;
  }
  r = active_cl.execute_async();
  if (!r.ok()) {
    if (use_ple_) {
      (void)engram_->wait_ready();
    }
    return r;
  }

  // 4. Overlap window: GPU executes Embedding + Layer 0 while CPU waits for P-core Engram prefetch
  //    and signals `engram_ready_event_` before GPU enters Layer `ple_layer_id`.
  if (use_ple_) {
    r = engram_->wait_ready();
    if (!r.ok()) {
      (void)engram_ready_event_.signal_from_host();
      (void)active_cl.wait_complete();
      return r;
    }
    r = engram_ready_event_.signal_from_host();
    if (!r.ok()) {
      (void)active_cl.wait_complete();
      return r;
    }
  }

  // 5. Wait for single fence completion.
  r = active_cl.wait_complete();
  if (!r.ok()) return r;

  // 6. Advance CPU-side position / ring-buffer counters.
  if (use_ple_) {
    const uint32_t ple_hist =
        (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;
    state_->engram_conv_pos() = (state_->engram_conv_pos() + 1u) % ple_hist;
  }
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      dn_states[l].conv_pos = (dn_states[l].conv_pos + 1u) % 3u;
    } else if (state_->qsa_indexer_i8_enabled() && weights_->indexer_n_heads() == 4u &&
               weights_->indexer_head_dim() == 128u && new_pools > old_pools &&
               l < state_->qsa_i8_built_pools().size() &&
               state_->qsa_i8_built_pools()[l] >= old_pools) {
      state_->qsa_i8_built_pools()[l] = new_pools;
    }
  }
  state_->set_seq_len(pos0 + 1u);
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4DecodeGraph::execute_step(uint32_t token_id, const float** logits_host_out) {
#ifndef ARCJET_ENABLE_GPU
  (void)token_id;
  (void)logits_host_out;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4DecodeGraph not initialized");
  }
  sync_active_slot();
  auto& sg = cur_slot_graphs();
  const auto& cfg = weights_->config();
  const uint32_t pos0 = state_->seq_len();
  if (pos0 + 1u > state_->max_seq_len()) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds allocated context");
  }

  arm_radix_regime(xe::seq::qsa_radix_long_context_active(qsa_radix_topk_enabled_, pos0));
  arm_mrope_regime(state_->rope().active());
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t max_visible_pools = (pos0 + 1u) / kpool;
  const uint32_t max_top_pools = cfg.indexer_budget / kpool;
  const bool need_pruned = (max_visible_pools > max_top_pools);

  // Lazy-build pruned graph once when sequence crosses indexer_budget (outside steady-state steps).
  if (need_pruned && !sg.pruned_recorded) {
    auto pr = ensure_mutable_cl(sg.graph_pruned);
    if (!pr.ok()) return pr;
    GraphRecordConfig rec_cfg{};
    rec_cfg.use_qsa_mask = true;
    rec_cfg.enable_timestamps = false;
    rec_cfg.select_mode = DecodeSelectMode::FullLogits;
    pr = record_graph(sg.graph_pruned, rec_cfg, nullptr, nullptr);
    if (!pr.ok()) return pr;
    sg.pruned_recorded = true;
  }

  if (!need_pruned && !sg.unpruned_recorded) {
    auto ur = ensure_mutable_cl(sg.graph_unpruned);
    if (!ur.ok()) return ur;
    GraphRecordConfig rec_cfg{};
    rec_cfg.use_qsa_mask = false;
    rec_cfg.enable_timestamps = false;
    ur = record_graph(sg.graph_unpruned, rec_cfg, nullptr, nullptr);
    if (!ur.ok()) return ur;
    sg.unpruned_recorded = true;
  }
  runtime::PreRecordedCmdList& active_cl = need_pruned ? sg.graph_pruned : sg.graph_unpruned;
  auto r = execute_recorded_graph(active_cl, token_id, pos0, max_visible_pools);
  if (!r.ok()) return r;

  if (logits_host_out) {
    *logits_host_out = state_->logits_host();
  }
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4DecodeGraph::execute_step_greedy(uint32_t token_id,
                                                   xe::gemv::TokenSelectGreedyResult* result_out,
                                                   bool allow_hi4) {
#ifndef ARCJET_ENABLE_GPU
  (void)token_id;
  (void)result_out;
  (void)allow_hi4;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4DecodeGraph not initialized");
  }
  if (!result_out) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "execute_step_greedy: null result_out");
  }
  sync_active_slot();
  auto& sg = cur_slot_graphs();
  const auto& cfg = weights_->config();
  const uint32_t pos0 = state_->seq_len();
  if (pos0 + 1u > state_->max_seq_len()) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds allocated context");
  }
  arm_radix_regime(xe::seq::qsa_radix_long_context_active(qsa_radix_topk_enabled_, pos0));
  arm_mrope_regime(state_->rope().active());

  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t max_visible_pools = (pos0 + 1u) / kpool;
  const uint32_t max_top_pools = cfg.indexer_budget / kpool;
  const bool need_pruned = (max_visible_pools > max_top_pools);

  // Ticket 53 (v1.4): Opt-in progressive `HI4/LO4` `lm_head` (`ARCJET_LM_HEAD_HI4=1`, default OFF).
  // Wrapped in a generic lambda so `w` is type-dependent per C++20 `[stmt.if]/2` (compiles cleanly
  // on Linux GCC 13 `-Werror` before T51 merges AND activates automatically once T51 merges).
  bool hi4_handled = false;
  auto try_hi4_greedy = [&](const auto* w) -> Result<void> {
    using WType = std::remove_cvref_t<decltype(*w)>;
    if constexpr (HasHi4Lo4LmHead<WType>) {
      if (xe::gemv::lm_head_hi4_enabled() && w->has_hi4_lo4_lm_head()) {
        const uint32_t V = cfg.vocab_size;
        const uint32_t D = cfg.hidden_size;
        if (!hi4_ready_) {
          const uint64_t vec_bytes = static_cast<uint64_t>(V) * sizeof(float);
          const uint64_t total_bytes = 3ULL * vec_bytes + (128ULL + 16ULL) * sizeof(float);
          auto hdev = allocator_->alloc_device_arena(std::max<uint64_t>(total_bytes, 4096ULL));
          if (!hdev.ok()) {
            cleanup_hi4_resources();
            return Result<void>::Err(hdev.error(), hdev.message());
          }
          hi4_scratch_dev_ = hdev.value();
          auto* base = static_cast<uint8_t*>(hi4_scratch_dev_);
          hi4_z_hi_dev_ = reinterpret_cast<float*>(base);
          hi4_z_lb_dev_ = reinterpret_cast<float*>(base + vec_bytes);
          hi4_z_ub_dev_ = reinterpret_cast<float*>(base + 2ULL * vec_bytes);
          hi4_part_max_dev_ = reinterpret_cast<float*>(base + 3ULL * vec_bytes);
          hi4_z_cutoff_dev_ = hi4_part_max_dev_ + 128u;

          auto hmix = allocator_->alloc_host_handoff(static_cast<size_t>(D) * sizeof(float));
          if (!hmix.ok()) {
            cleanup_hi4_resources();
            return Result<void>::Err(hmix.error(), hmix.message());
          }
          hi4_mixed_host_ = static_cast<float*>(hmix.value());

          auto hcut = allocator_->alloc_host_handoff(sizeof(float));
          if (!hcut.ok()) {
            cleanup_hi4_resources();
            return Result<void>::Err(hcut.error(), hcut.message());
          }
          hi4_z_cutoff_host_ = static_cast<float*>(hcut.value());
          *hi4_z_cutoff_host_ = -1e30f;

          auto cr1 = hi4_bound_cl_.init(ctx_, /*request_mutable=*/true);
          if (!cr1.ok()) {
            cleanup_hi4_resources();
            return cr1;
          }
          auto cr2 = hi4_refine_cl_.init(ctx_, /*request_mutable=*/true);
          if (!cr2.ok()) {
            cleanup_hi4_resources();
            return cr2;
          }
          hi4_ready_ = true;
        }

        if (need_pruned && !sg.pruned_hi4_head_recorded) {
          auto pr = ensure_mutable_cl(sg.graph_pruned_hi4_head);
          if (!pr.ok()) return pr;
          GraphRecordConfig rec_cfg{};
          rec_cfg.use_qsa_mask = true;
          rec_cfg.select_mode = DecodeSelectMode::HeadHiddenOnly;
          pr = record_graph(sg.graph_pruned_hi4_head, rec_cfg, nullptr, nullptr);
          if (!pr.ok()) return pr;
          sg.pruned_hi4_head_recorded = true;
        } else if (!need_pruned && !sg.unpruned_hi4_head_recorded) {
          auto ur = ensure_mutable_cl(sg.graph_unpruned_hi4_head);
          if (!ur.ok()) return ur;
          GraphRecordConfig rec_cfg{};
          rec_cfg.use_qsa_mask = false;
          rec_cfg.select_mode = DecodeSelectMode::HeadHiddenOnly;
          ur = record_graph(sg.graph_unpruned_hi4_head, rec_cfg, nullptr, nullptr);
          if (!ur.ok()) return ur;
          sg.unpruned_hi4_head_recorded = true;
        }

        runtime::PreRecordedCmdList& head_cl =
            need_pruned ? sg.graph_pruned_hi4_head : sg.graph_unpruned_hi4_head;
        auto r = execute_recorded_graph(head_cl, token_id, pos0, max_visible_pools);
        if (!r.ok()) return r;

        double sq = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
          const double v = static_cast<double>(hi4_mixed_host_[d]);
          sq += v * v;
        }
        const float x_norm = static_cast<float>(std::sqrt(sq));
        std::memcpy(&patched_hi4_x_norm_bits_, &x_norm, sizeof(uint32_t));
        const xe::gemv::Hi4Lo4MatrixView hi4_view = w->hi4_lo4_lm_head();

        // Pass 1: Pre-recorded mutable HI4 upper-plane bound + max lower bound cutoff (0 steady allocs!)
        if (!hi4_bound_recorded_ || !hi4_bound_cl_.is_mutable()) {
          r = hi4_bound_cl_.reset();
          if (!r.ok()) return r;
          xe::XeExecContext exec_hi4{};
          exec_hi4.ctx = ctx_;
          exec_hi4.modules = modules_;
          exec_hi4.cmd_list = hi4_bound_cl_.raw_cmd_list();
          exec_hi4.auto_barrier = true;
          uint64_t bound_cmd_id = 0ULL;
          if (hi4_bound_cl_.is_mutable()) {
            auto cid = hi4_bound_cl_.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            bound_cmd_id = cid.value();
          }
          r = xe::gemv::lm_head_hi4_bound(exec_hi4, hi4_view, state_->mixed_dev, x_norm,
                                          hi4_z_hi_dev_, hi4_z_lb_dev_, hi4_z_ub_dev_);
          if (!r.ok()) return r;
          if (hi4_bound_cl_.is_mutable()) {
            // `lm_head_hi4_bound_kernel` arg 4 = `float x_norm`
            r = hi4_bound_cl_.register_mutable_u32_arg(bound_cmd_id, 4u, &patched_hi4_x_norm_bits_);
            if (!r.ok()) return r;
          }
          r = xe::gemv::lm_head_hi4_max_lb(exec_hi4, hi4_z_lb_dev_, V, hi4_part_max_dev_,
                                           hi4_z_cutoff_dev_);
          if (!r.ok()) return r;
          r = hi4_bound_cl_.append_memcpy(hi4_z_cutoff_host_, hi4_z_cutoff_dev_, sizeof(float));
          if (!r.ok()) return r;
          r = hi4_bound_cl_.close();
          if (!r.ok()) return r;
          hi4_bound_recorded_ = hi4_bound_cl_.is_mutable();
        }
        if (hi4_bound_cl_.is_mutable()) {
          r = hi4_bound_cl_.commit_mutable_updates();
          if (!r.ok()) return r;
        }
        r = hi4_bound_cl_.execute_sync();
        if (!r.ok()) return r;

        const float z_cutoff = *hi4_z_cutoff_host_;
        std::memcpy(&patched_hi4_z_cutoff_bits_, &z_cutoff, sizeof(uint32_t));

        // Pass 2: Pre-recorded mutable LO4 exact refinement of surviving rows + 8-byte GPU argmax
        if (!hi4_refine_recorded_ || !hi4_refine_cl_.is_mutable()) {
          r = hi4_refine_cl_.reset();
          if (!r.ok()) return r;
          xe::XeExecContext exec_hi4{};
          exec_hi4.ctx = ctx_;
          exec_hi4.modules = modules_;
          exec_hi4.cmd_list = hi4_refine_cl_.raw_cmd_list();
          exec_hi4.auto_barrier = true;
          uint64_t refine_cmd_id = 0ULL;
          if (hi4_refine_cl_.is_mutable()) {
            auto cid = hi4_refine_cl_.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            refine_cmd_id = cid.value();
          }
          r = xe::gemv::lm_head_lo4_refine(exec_hi4, hi4_view, state_->mixed_dev, hi4_z_hi_dev_,
                                           hi4_z_ub_dev_, z_cutoff, state_->logits_dev);
          if (!r.ok()) return r;
          if (hi4_refine_cl_.is_mutable()) {
            // `lm_head_lo4_refine_kernel` arg 5 = `float z_cutoff`
            r = hi4_refine_cl_.register_mutable_u32_arg(refine_cmd_id, 5u,
                                                        &patched_hi4_z_cutoff_bits_);
            if (!r.ok()) return r;
          }
          r = xe::gemv::token_select_argmax(exec_hi4, state_->logits_dev, V, select_scratch_);
          if (!r.ok()) return r;
          r = hi4_refine_cl_.append_memcpy(greedy_host_, select_scratch_.greedy_out_dev,
                                           sizeof(xe::gemv::TokenSelectGreedyResult));
          if (!r.ok()) return r;
          r = hi4_refine_cl_.close();
          if (!r.ok()) return r;
          hi4_refine_recorded_ = hi4_refine_cl_.is_mutable();
        }
        if (hi4_refine_cl_.is_mutable()) {
          r = hi4_refine_cl_.commit_mutable_updates();
          if (!r.ok()) return r;
        }
        r = hi4_refine_cl_.execute_sync();
        if (!r.ok()) return r;

        *result_out = *greedy_host_;
        hi4_handled = true;
      }
    } else {
      (void)w;
    }
    return Result<void>::Ok();
  };
  if (allow_hi4) {
    auto hr = try_hi4_greedy(weights_);
    if (!hr.ok()) return hr;
    if (hi4_handled) return Result<void>::Ok();
  }

  // v1.8 Review 1 (#10): Explicit `ARCJET_LM_HEAD_2LVL=cpu` (`CpuTmac`) path runs HeadHiddenOnly
  // on GPU and scores the final hidden vector on CPU via `TwoLevelScreenedHead::score_cpu_tmac`.
  {
    const xe::gemv::TwoLevelHeadBackend tl_backend = xe::gemv::resolve_two_level_backend(
        weights_->two_level_lm_head_backend(),
        weights_->has_two_level_lm_head_cpu() && decode_mixed_host_ != nullptr,
        weights_->has_two_level_lm_head_gpu() && two_level_scratch_.device_buf != nullptr &&
            two_level_cand_ids_dev_ != nullptr && two_level_cand_logits_dev_ != nullptr);
    if (tl_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac &&
        weights_->two_level_lm_head() != nullptr) {
      if (need_pruned && !sg.pruned_hi4_head_recorded) {
        auto pr = ensure_mutable_cl(sg.graph_pruned_hi4_head);
        if (!pr.ok()) return pr;
        GraphRecordConfig rec_cfg{};
        rec_cfg.use_qsa_mask = true;
        rec_cfg.select_mode = DecodeSelectMode::HeadHiddenOnly;
        pr = record_graph(sg.graph_pruned_hi4_head, rec_cfg, nullptr, nullptr);
        if (!pr.ok()) return pr;
        sg.pruned_hi4_head_recorded = true;
      } else if (!need_pruned && !sg.unpruned_hi4_head_recorded) {
        auto ur = ensure_mutable_cl(sg.graph_unpruned_hi4_head);
        if (!ur.ok()) return ur;
        GraphRecordConfig rec_cfg{};
        rec_cfg.use_qsa_mask = false;
        rec_cfg.select_mode = DecodeSelectMode::HeadHiddenOnly;
        ur = record_graph(sg.graph_unpruned_hi4_head, rec_cfg, nullptr, nullptr);
        if (!ur.ok()) return ur;
        sg.unpruned_hi4_head_recorded = true;
      }
      runtime::PreRecordedCmdList& head_cl =
          need_pruned ? sg.graph_pruned_hi4_head : sg.graph_unpruned_hi4_head;
      auto r = execute_recorded_graph(head_cl, token_id, pos0, max_visible_pools);
      if (!r.ok()) return r;
      uint32_t best_id = 0u;
      float best_logit = 0.0f;
      xe::gemv::TwoLevelHeadCpuOutput out{};
      out.argmax_ids = &best_id;
      out.argmax_logits = &best_logit;
      xe::gemv::TwoLevelHeadRunOptions ropts{};
      ropts.k1_override = std::min<uint32_t>(cfg.vocab_size, xe::gemv::kTwoLevelDefaultK1);
      ropts.k2_override = std::min<uint32_t>(cfg.vocab_size, xe::gemv::kTwoLevelDefaultK2Greedy);
      r = weights_->two_level_lm_head()->score_cpu_tmac(decode_mixed_host_, 1u, out, ropts);
      if (!r.ok()) return r;
      result_out->token_id = best_id;
      result_out->max_logit = best_logit;
      return Result<void>::Ok();
    }
  }

  if (need_pruned) {
    if (!sg.pruned_greedy_recorded) {
      auto pr = ensure_mutable_cl(sg.graph_pruned_greedy);
      if (!pr.ok()) return pr;
      GraphRecordConfig rec_cfg{};
      rec_cfg.use_qsa_mask = true;
      rec_cfg.enable_timestamps = false;
      rec_cfg.select_mode = DecodeSelectMode::Greedy;
      pr = record_graph(sg.graph_pruned_greedy, rec_cfg, nullptr, nullptr);
      if (!pr.ok()) return pr;
      sg.pruned_greedy_recorded = true;
    }
  } else {
    if (!sg.unpruned_greedy_recorded) {
      auto ur = ensure_mutable_cl(sg.graph_unpruned_greedy);
      if (!ur.ok()) return ur;
      GraphRecordConfig rec_cfg{};
      rec_cfg.use_qsa_mask = false;
      rec_cfg.enable_timestamps = false;
      rec_cfg.select_mode = DecodeSelectMode::Greedy;
      ur = record_graph(sg.graph_unpruned_greedy, rec_cfg, nullptr, nullptr);
      if (!ur.ok()) return ur;
      sg.unpruned_greedy_recorded = true;
    }
  }

  runtime::PreRecordedCmdList& active_cl =
      need_pruned ? sg.graph_pruned_greedy : sg.graph_unpruned_greedy;
  auto r = execute_recorded_graph(active_cl, token_id, pos0, max_visible_pools);
  if (!r.ok()) return r;

  *result_out = *greedy_host_;
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4DecodeGraph::execute_step_topk(uint32_t token_id,
                                                 uint32_t top_k,
                                                 bool compute_z_all,
                                                 float inv_temperature,
                                                 const xe::gemv::TokenSelectTopKOutput** out_ptr,
                                                 size_t* bytes_copied_out) {
#ifndef ARCJET_ENABLE_GPU
  (void)token_id;
  (void)top_k;
  (void)compute_z_all;
  (void)inv_temperature;
  (void)out_ptr;
  (void)bytes_copied_out;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4DecodeGraph not initialized");
  }
  if (!out_ptr || top_k == 0u || top_k > xe::gemv::kTokenSelectMaxTopK) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "execute_step_topk: invalid args");
  }
  sync_active_slot();
  auto& sg = cur_slot_graphs();
  const auto& cfg = weights_->config();
  const uint32_t pos0 = state_->seq_len();
  if (pos0 + 1u > state_->max_seq_len()) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds allocated context");
  }

  const bool cfg_changed = (sg.cached_topk != top_k) || (sg.cached_topk_z_all != compute_z_all) ||
                           (compute_z_all && sg.cached_topk_inv_temp != inv_temperature);
  if (cfg_changed) {
    sg.unpruned_topk_recorded = false;
    sg.pruned_topk_recorded = false;
    sg.cached_topk = top_k;
    sg.cached_topk_z_all = compute_z_all;
    sg.cached_topk_inv_temp = inv_temperature;
  }

  arm_radix_regime(xe::seq::qsa_radix_long_context_active(qsa_radix_topk_enabled_, pos0));
  arm_mrope_regime(state_->rope().active());
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t max_visible_pools = (pos0 + 1u) / kpool;
  const uint32_t max_top_pools = cfg.indexer_budget / kpool;
  const bool need_pruned = (max_visible_pools > max_top_pools);

  // v1.8 Review 1 (#10): Explicit `ARCJET_LM_HEAD_2LVL=cpu` (`CpuTmac`) TopK path.
  {
    const uint32_t tl_k2 =
        decode_graph_two_level_k2(DecodeSelectMode::TopK, top_k, compute_z_all, 0.0f);
    const xe::gemv::TwoLevelHeadBackend tl_backend = xe::gemv::resolve_two_level_backend(
        weights_->two_level_lm_head_backend(),
        weights_->has_two_level_lm_head_cpu() && decode_mixed_host_ != nullptr,
        weights_->has_two_level_lm_head_gpu() && two_level_scratch_.device_buf != nullptr &&
            two_level_cand_ids_dev_ != nullptr && two_level_cand_logits_dev_ != nullptr);
    if (tl_k2 > 0u && tl_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac &&
        weights_->two_level_lm_head() != nullptr) {
      if (need_pruned && !sg.pruned_hi4_head_recorded) {
        auto pr = ensure_mutable_cl(sg.graph_pruned_hi4_head);
        if (!pr.ok()) return pr;
        GraphRecordConfig rec_cfg{};
        rec_cfg.use_qsa_mask = true;
        rec_cfg.select_mode = DecodeSelectMode::HeadHiddenOnly;
        pr = record_graph(sg.graph_pruned_hi4_head, rec_cfg, nullptr, nullptr);
        if (!pr.ok()) return pr;
        sg.pruned_hi4_head_recorded = true;
      } else if (!need_pruned && !sg.unpruned_hi4_head_recorded) {
        auto ur = ensure_mutable_cl(sg.graph_unpruned_hi4_head);
        if (!ur.ok()) return ur;
        GraphRecordConfig rec_cfg{};
        rec_cfg.use_qsa_mask = false;
        rec_cfg.select_mode = DecodeSelectMode::HeadHiddenOnly;
        ur = record_graph(sg.graph_unpruned_hi4_head, rec_cfg, nullptr, nullptr);
        if (!ur.ok()) return ur;
        sg.unpruned_hi4_head_recorded = true;
      }
      runtime::PreRecordedCmdList& head_cl =
          need_pruned ? sg.graph_pruned_hi4_head : sg.graph_unpruned_hi4_head;
      auto r = execute_recorded_graph(head_cl, token_id, pos0, max_visible_pools);
      if (!r.ok()) return r;
      uint32_t dummy_argmax = 0u;
      r = score_verify_rows_two_level_cpu(*weights_->two_level_lm_head(), decode_mixed_host_, 1u,
                                          /*is_greedy=*/false, nullptr, &dummy_argmax, topk_host_);
      if (!r.ok()) return r;
      if (topk_host_->header.count > top_k) topk_host_->header.count = top_k;
      *out_ptr = topk_host_;
      if (bytes_copied_out) {
        *bytes_copied_out = static_cast<size_t>(cfg.hidden_size) * sizeof(float);
      }
      return Result<void>::Ok();
    }
  }

  if (need_pruned) {
    if (!sg.pruned_topk_recorded) {
      auto pr = ensure_mutable_cl(sg.graph_pruned_topk);
      if (!pr.ok()) return pr;
      GraphRecordConfig rec_cfg{};
      rec_cfg.use_qsa_mask = true;
      rec_cfg.enable_timestamps = false;
      rec_cfg.select_mode = DecodeSelectMode::TopK;
      rec_cfg.top_k = top_k;
      rec_cfg.compute_z_all = compute_z_all;
      rec_cfg.inv_temperature = inv_temperature;
      pr = record_graph(sg.graph_pruned_topk, rec_cfg, nullptr, nullptr);
      if (!pr.ok()) return pr;
      sg.pruned_topk_recorded = true;
    }
  } else {
    if (!sg.unpruned_topk_recorded) {
      auto ur = ensure_mutable_cl(sg.graph_unpruned_topk);
      if (!ur.ok()) return ur;
      GraphRecordConfig rec_cfg{};
      rec_cfg.use_qsa_mask = false;
      rec_cfg.enable_timestamps = false;
      rec_cfg.select_mode = DecodeSelectMode::TopK;
      rec_cfg.top_k = top_k;
      rec_cfg.compute_z_all = compute_z_all;
      rec_cfg.inv_temperature = inv_temperature;
      ur = record_graph(sg.graph_unpruned_topk, rec_cfg, nullptr, nullptr);
      if (!ur.ok()) return ur;
      sg.unpruned_topk_recorded = true;
    }
  }

  runtime::PreRecordedCmdList& active_cl =
      need_pruned ? sg.graph_pruned_topk : sg.graph_unpruned_topk;
  auto r = execute_recorded_graph(active_cl, token_id, pos0, max_visible_pools);
  if (!r.ok()) return r;

  *out_ptr = topk_host_;
  if (bytes_copied_out) {
    *bytes_copied_out = xe::gemv::token_select_topk_copy_bytes(top_k);
  }
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4DecodeGraph::execute_step_sample(uint32_t token_id,
                                                   float temperature,
                                                   uint32_t top_k,
                                                   float top_p,
                                                   float min_p,
                                                   uint64_t seed64,
                                                   uint32_t* token_out,
                                                   size_t* bytes_copied_out) {
#ifndef ARCJET_ENABLE_GPU
  (void)token_id;
  (void)temperature;
  (void)top_k;
  (void)top_p;
  (void)min_p;
  (void)seed64;
  (void)token_out;
  (void)bytes_copied_out;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4DecodeGraph not initialized");
  }
  if (!token_out || !(temperature > 0.0f)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "execute_step_sample: invalid args");
  }
  sync_active_slot();
  auto& sg = cur_slot_graphs();
  const auto& cfg = weights_->config();
  const uint32_t pos0 = state_->seq_len();
  if (pos0 + 1u > state_->max_seq_len()) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds allocated context");
  }

  const bool wide_mode = (top_k == 0u || top_k > xe::gemv::kTokenSelectMaxTopK);
  const uint32_t tl_k2 =
      decode_graph_two_level_k2(DecodeSelectMode::DualPivotSample, top_k, false, min_p);
  if (decode_graph_sample_cache_stale(sg.cached_sample_wide, sg.cached_sample_tl_k2, wide_mode,
                                      tl_k2)) {
    sg.unpruned_sample_recorded = false;
    sg.pruned_sample_recorded = false;
    sg.cached_sample_wide = wide_mode;
    sg.cached_sample_tl_k2 = tl_k2;
  }

  const float inv_temp = 1.0f / temperature;
  std::memcpy(&patched_sample_inv_temp_bits_, &inv_temp, sizeof(uint32_t));
  std::memcpy(&patched_sample_top_p_bits_, &top_p, sizeof(uint32_t));
  std::memcpy(&patched_sample_min_p_bits_, &min_p, sizeof(uint32_t));
  patched_sample_top_k_ = top_k;
  patched_sample_seed_lo_ = static_cast<uint32_t>(seed64 & 0xFFFFFFFFULL);
  patched_sample_seed_hi_ = static_cast<uint32_t>(seed64 >> 32u);

  arm_radix_regime(xe::seq::qsa_radix_long_context_active(qsa_radix_topk_enabled_, pos0));
  arm_mrope_regime(state_->rope().active());
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t max_visible_pools = (pos0 + 1u) / kpool;
  const uint32_t max_top_pools = cfg.indexer_budget / kpool;
  const bool need_pruned = (max_visible_pools > max_top_pools);

  // v1.8 Review 1 (#10): Explicit `ARCJET_LM_HEAD_2LVL=cpu` (`CpuTmac`) sampled decode path.
  {
    const xe::gemv::TwoLevelHeadBackend tl_backend = xe::gemv::resolve_two_level_backend(
        weights_->two_level_lm_head_backend(),
        weights_->has_two_level_lm_head_cpu() && decode_mixed_host_ != nullptr,
        weights_->has_two_level_lm_head_gpu() && two_level_scratch_.device_buf != nullptr &&
            two_level_cand_ids_dev_ != nullptr && two_level_cand_logits_dev_ != nullptr);
    if (tl_k2 > 0u && tl_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac &&
        weights_->two_level_lm_head() != nullptr) {
      if (need_pruned && !sg.pruned_hi4_head_recorded) {
        auto pr = ensure_mutable_cl(sg.graph_pruned_hi4_head);
        if (!pr.ok()) return pr;
        GraphRecordConfig rec_cfg{};
        rec_cfg.use_qsa_mask = true;
        rec_cfg.select_mode = DecodeSelectMode::HeadHiddenOnly;
        pr = record_graph(sg.graph_pruned_hi4_head, rec_cfg, nullptr, nullptr);
        if (!pr.ok()) return pr;
        sg.pruned_hi4_head_recorded = true;
      } else if (!need_pruned && !sg.unpruned_hi4_head_recorded) {
        auto ur = ensure_mutable_cl(sg.graph_unpruned_hi4_head);
        if (!ur.ok()) return ur;
        GraphRecordConfig rec_cfg{};
        rec_cfg.use_qsa_mask = false;
        rec_cfg.select_mode = DecodeSelectMode::HeadHiddenOnly;
        ur = record_graph(sg.graph_unpruned_hi4_head, rec_cfg, nullptr, nullptr);
        if (!ur.ok()) return ur;
        sg.unpruned_hi4_head_recorded = true;
      }
      runtime::PreRecordedCmdList& head_cl =
          need_pruned ? sg.graph_pruned_hi4_head : sg.graph_unpruned_hi4_head;
      auto r = execute_recorded_graph(head_cl, token_id, pos0, max_visible_pools);
      if (!r.ok()) return r;
      uint32_t dummy_argmax = 0u;
      r = score_verify_rows_two_level_cpu(*weights_->two_level_lm_head(), decode_mixed_host_, 1u,
                                          /*is_greedy=*/false, nullptr, &dummy_argmax, topk_host_);
      if (!r.ok()) return r;
      *token_out = sample_sparse_topk_philox(*topk_host_, temperature, top_p, top_k, seed64, pos0,
                                             /*subseq=*/0u);
      if (bytes_copied_out) {
        *bytes_copied_out = static_cast<size_t>(cfg.hidden_size) * sizeof(float);
      }
      return Result<void>::Ok();
    }
  }

  if (need_pruned) {
    if (!sg.pruned_sample_recorded) {
      auto pr = ensure_mutable_cl(sg.graph_pruned_sample);
      if (!pr.ok()) return pr;
      GraphRecordConfig rec_cfg{};
      rec_cfg.use_qsa_mask = true;
      rec_cfg.enable_timestamps = false;
      rec_cfg.select_mode = DecodeSelectMode::DualPivotSample;
      rec_cfg.top_k = top_k;
      rec_cfg.temperature = temperature;
      rec_cfg.top_p = top_p;
      rec_cfg.min_p = min_p;
      pr = record_graph(sg.graph_pruned_sample, rec_cfg, nullptr, nullptr);
      if (!pr.ok()) return pr;
      sg.pruned_sample_recorded = true;
    }
  } else {
    if (!sg.unpruned_sample_recorded) {
      auto ur = ensure_mutable_cl(sg.graph_unpruned_sample);
      if (!ur.ok()) return ur;
      GraphRecordConfig rec_cfg{};
      rec_cfg.use_qsa_mask = false;
      rec_cfg.enable_timestamps = false;
      rec_cfg.select_mode = DecodeSelectMode::DualPivotSample;
      rec_cfg.top_k = top_k;
      rec_cfg.temperature = temperature;
      rec_cfg.top_p = top_p;
      rec_cfg.min_p = min_p;
      ur = record_graph(sg.graph_unpruned_sample, rec_cfg, nullptr, nullptr);
      if (!ur.ok()) return ur;
      sg.unpruned_sample_recorded = true;
    }
  }

  runtime::PreRecordedCmdList& active_cl =
      need_pruned ? sg.graph_pruned_sample : sg.graph_unpruned_sample;
  auto r = execute_recorded_graph(active_cl, token_id, pos0, max_visible_pools);
  if (!r.ok()) return r;

  *token_out = *sampled_token_host_;
  if (bytes_copied_out) {
    *bytes_copied_out = sizeof(uint32_t);
  }
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4DecodeGraph::profile_step(uint32_t token_id,
                                            DecodeStageProfile& profile_out,
                                            const float** logits_host_out) {
  return profile_step_select(token_id, DecodeSelectMode::FullLogits, 0u, false, 1.0f, profile_out,
                             nullptr, nullptr, logits_host_out);
}

Result<void> Qwen4DecodeGraph::profile_step_select(
    uint32_t token_id,
    DecodeSelectMode mode,
    uint32_t top_k,
    bool compute_z_all,
    float inv_temperature,
    DecodeStageProfile& profile_out,
    xe::gemv::TokenSelectGreedyResult* greedy_out,
    const xe::gemv::TokenSelectTopKOutput** topk_out,
    const float** logits_host_out) {
#ifndef ARCJET_ENABLE_GPU
  (void)token_id;
  (void)mode;
  (void)top_k;
  (void)compute_z_all;
  (void)inv_temperature;
  (void)profile_out;
  (void)greedy_out;
  (void)topk_out;
  (void)logits_host_out;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4DecodeGraph not initialized");
  }
  profile_out = DecodeStageProfile{};
  const auto& cfg = weights_->config();
  const uint32_t pos0 = state_->seq_len();
  if (pos0 + 1u > state_->max_seq_len()) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds allocated context");
  }

  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t max_visible_pools = (pos0 + 1u) / kpool;
  const uint32_t max_top_pools = cfg.indexer_budget / kpool;
  const bool need_pruned = (max_visible_pools > max_top_pools);
  {
    auto eir = ensure_backbone_i8_pools(pos0 / kpool);
    if (!eir.ok()) return eir;
  }

  runtime::GpuTimestampProfiler profiler;
  auto r = profiler.init(ctx_, allocator_, 1024u);
  if (!r.ok()) return r;

  runtime::PreRecordedCmdList prof_cl;
  r = prof_cl.init(ctx_, /*request_mutable=*/true);
  if (!r.ok()) return r;

  std::vector<uint32_t> slots;
  slots.reserve(512);
  GraphRecordConfig rec_cfg{};
  rec_cfg.use_qsa_mask = need_pruned;
  rec_cfg.enable_timestamps = true;
  rec_cfg.select_mode = mode;
  rec_cfg.top_k = top_k;
  rec_cfg.compute_z_all = compute_z_all;
  rec_cfg.inv_temperature = inv_temperature;
  if (mode == DecodeSelectMode::DualPivotSample) {
    const float eff_inv_t = (inv_temperature > 0.0f) ? inv_temperature : 1.0f;
    const float eff_temp = 1.0f / eff_inv_t;
    const float eff_top_p = 0.95f;
    const float eff_min_p = 0.0f;
    rec_cfg.temperature = eff_temp;
    rec_cfg.top_p = eff_top_p;
    rec_cfg.min_p = eff_min_p;
    std::memcpy(&patched_sample_inv_temp_bits_, &eff_inv_t, sizeof(uint32_t));
    std::memcpy(&patched_sample_top_p_bits_, &eff_top_p, sizeof(uint32_t));
    std::memcpy(&patched_sample_min_p_bits_, &eff_min_p, sizeof(uint32_t));
    patched_sample_top_k_ = top_k;
    patched_sample_seed_lo_ = 0x5A17CAFEu;
    patched_sample_seed_hi_ = 0x00000001u;
  }
  r = record_graph(prof_cl, rec_cfg, &profiler, &slots);
  if (!r.ok()) return r;

  state_->token_history().push_back(token_id);
  const auto t_wall0 = std::chrono::steady_clock::now();
  if (use_ple_) {
    r = engram_ready_event_.reset_from_host();
    if (!r.ok()) return r;
    r = engram_->prefetch_async(state_->token_history().data(), pos0, 1u,
                                state_->engram_emb_host());
    if (!r.ok()) return r;
  }

  uniform_host_->token_id = token_id;
  uniform_host_->seq_pos = pos0;
  uniform_host_->kv_len = pos0 + 1u;
  uniform_host_->n_pool = max_visible_pools;
  uniform_host_->engram_slot = state_->engram_conv_pos();
  uniform_host_->step_seq = pos0 + 1u;

  patched_pos0_ = pos0;
  patched_ple_conv_pos_ = state_->engram_conv_pos();
  const uint32_t old_pools = pos0 / kpool;
  const uint32_t new_pools = (pos0 + 1u) / kpool;
  patched_first_pool_ = old_pools;
  patched_num_new_pools_ = (new_pools > old_pools) ? (new_pools - old_pools) : 0u;
  patched_qsa_splits_ = xe::seq::qsa_decode_splits(pos0, 1u);
  patched_qsa_score_blocks_ = decode_qsa_i8_blocks_per_split(pos0, kpool);
  if (state_->rope().active()) {
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) {
      if (use_ple_) (void)engram_->wait_ready();
      return eb;
    }
    vision::fill_rope_pos3(state_->rope(), pos0, 1u, state_->vision_pos3());
    if (new_pools > old_pools) {
      vision::write_pool_pos3(state_->rope(), old_pools, new_pools, kpool,
                              state_->vision_pool_pos3());
    }
  }
  auto& dn_states = state_->deltanet_states();
  const uint32_t L = cfg.num_hidden_layers;
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      patched_dn_conv_pos_[l] = dn_states[l].conv_pos;
    }
  }

  const auto t_mut0 = std::chrono::steady_clock::now();
  r = prof_cl.commit_mutable_updates();
  const auto t_mut1 = std::chrono::steady_clock::now();
  if (!r.ok()) {
    if (use_ple_) (void)engram_->wait_ready();
    return r;
  }

  r = prof_cl.execute_async();
  if (!r.ok()) {
    if (use_ple_) (void)engram_->wait_ready();
    return r;
  }

  if (use_ple_) {
    r = engram_->wait_ready();
    if (!r.ok()) {
      (void)engram_ready_event_.signal_from_host();
      (void)prof_cl.wait_complete();
      return r;
    }
    r = engram_ready_event_.signal_from_host();
    if (!r.ok()) {
      (void)prof_cl.wait_complete();
      return r;
    }
  }

  r = prof_cl.wait_complete();
  const auto t_wall1 = std::chrono::steady_clock::now();
  if (!r.ok()) return r;

  // Advance state counters identically to execute_step.
  if (use_ple_) {
    const uint32_t ple_hist =
        (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;
    state_->engram_conv_pos() = (state_->engram_conv_pos() + 1u) % ple_hist;
  }
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      dn_states[l].conv_pos = (dn_states[l].conv_pos + 1u) % 3u;
    } else if (state_->qsa_indexer_i8_enabled() && weights_->indexer_n_heads() == 4u &&
               weights_->indexer_head_dim() == 128u && new_pools > old_pools &&
               l < state_->qsa_i8_built_pools().size() &&
               state_->qsa_i8_built_pools()[l] >= old_pools) {
      state_->qsa_i8_built_pools()[l] = new_pools;
    }
  }
  state_->set_seq_len(pos0 + 1u);
  if (greedy_out && mode == DecodeSelectMode::Greedy) {
    *greedy_out = *greedy_host_;
  }
  if (topk_out && mode == DecodeSelectMode::TopK) {
    *topk_out = topk_host_;
  }
  if (logits_host_out && mode == DecodeSelectMode::FullLogits) {
    *logits_host_out = state_->logits_host();
  }

  // Decode timestamp intervals in the exact order recorded in record_graph().
  size_t k = 0;
  auto next_dur = [&]() -> double {
    if (k + 1 >= slots.size()) return 0.0;
    const double d = profiler.elapsed_us(slots[k], slots[k + 1]);
    ++k;
    return d;
  };

  profile_out.seq_pos = pos0;
  profile_out.used_mutable_graph = prof_cl.is_mutable();
  if (mode == DecodeSelectMode::Greedy) {
    profile_out.host_bytes_copied = sizeof(xe::gemv::TokenSelectGreedyResult);
  } else if (mode == DecodeSelectMode::TopK) {
    profile_out.host_bytes_copied = xe::gemv::token_select_topk_copy_bytes(top_k);
  } else if (mode == DecodeSelectMode::DualPivotSample) {
    profile_out.host_bytes_copied = sizeof(uint32_t);
  } else {
    profile_out.host_bytes_copied = static_cast<uint64_t>(cfg.vocab_size) * sizeof(float);
  }
  profile_out.mutable_update_us =
      std::chrono::duration<double, std::micro>(t_mut1 - t_mut0).count();
  profile_out.host_wall_us =
      std::chrono::duration<double, std::micro>(t_wall1 - t_wall0).count();
  if (slots.size() >= 2) {
    profile_out.gpu_total_us = profiler.elapsed_us(slots.front(), slots.back());
  }
  profile_out.host_and_dispatch_overhead_us =
      (profile_out.host_wall_us > profile_out.gpu_total_us)
          ? (profile_out.host_wall_us - profile_out.gpu_total_us)
          : 0.0;

  // Slot 0 -> Slot 1: embed + hc_init
  profile_out.embed_and_hc_init_us = next_dur();
  for (uint32_t l = 0; l < L; ++l) {
    if (use_ple_ && l == cfg.ple_layer_id) {
      ++k;  // mark_ts() at start of engram
      profile_out.engram_wait_and_copy_us += next_dur();
      profile_out.engram_compute_us += next_dur();
    }
    ++k;  // start hc_attn
    profile_out.hc_norm_and_proj_us += next_dur();
    if (!weights_->layers()[l].is_qsa) {
      profile_out.deltanet_proj_us += next_dur();
      profile_out.deltanet_seq_us += next_dur();
      profile_out.deltanet_proj_us += next_dur();
    } else {
      profile_out.qsa_proj_us += next_dur();
      const double prep = next_dur();
      const double score = next_dur();
      const double select = next_dur();  // pruned: select overlapped with qsa_prepare_qkv
      const double attn = next_dur();
      profile_out.qsa_prep_us += prep;
      profile_out.qsa_idx_score_us += score;
      profile_out.qsa_idx_select_us += select;
      profile_out.qsa_attn_us += attn;
      profile_out.qsa_seq_us += prep + score + select + attn;
      profile_out.qsa_proj_us += next_dur();
    }
    profile_out.hc_norm_and_proj_us += next_dur();  // hc_combine + hc_ffn
    if (can_coschedule_decode_moe(weights_->layers()[l].moe, coschedule_moe_enabled_)) {
      profile_out.moe_gemv_us += next_dur();        // deferred_hc_inject + shared gate/up + router
      profile_out.moe_seq_us += next_dur();         // router_topk (+ legacy swiglu_mul)
      profile_out.moe_gemv_us += next_dur();        // moe_swiglu_decode + sh_down
      profile_out.moe_seq_us += next_dur();         // sh_gate_add
    } else {
      profile_out.moe_gemv_us += next_dur();        // router_gemv
      profile_out.moe_seq_us += next_dur();         // router_topk
      profile_out.moe_gemv_us += next_dur();        // moe_swiglu + sh_gate + sh_up
      profile_out.moe_seq_us += next_dur();         // swiglu_mul
      profile_out.moe_gemv_us += next_dur();        // sh_down
      profile_out.moe_seq_us += next_dur();         // sh_gate_add
    }
    profile_out.hc_norm_and_proj_us += next_dur();  // hc_post_ffn
  }
  profile_out.hc_norm_and_proj_us += next_dur();  // hc_head
  profile_out.lm_head_us = next_dur();
  profile_out.logits_copy_us = next_dur();

  return Result<void>::Ok();
#endif
}

}  // namespace arcjet::models::qwen4
