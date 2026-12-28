#include "arcjet/xe_dispatch.h"
#include "arcjet/xe_decode_v14.h"
#include "xe_launch_util.h"
#include "xe_screened_lm_head.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

namespace arcjet::xe::gemv {

namespace {

#ifdef ARCJET_ENABLE_GPU
constexpr const char* kNaiveModuleName = "xe_gemv_naive";
constexpr const char* kOptModuleName = "xe_gemv_opt";
constexpr uint32_t kSplitKRingSlots = 8u;
constexpr uint32_t kSplitKSlotFloats = 131072u;  // 512 KiB per slot
constexpr size_t kSplitKSlotBytes = static_cast<size_t>(kSplitKSlotFloats) * sizeof(float);
constexpr size_t kSplitKRingBytes = kSplitKRingSlots * kSplitKSlotBytes;  // 4 MiB total

struct GemvScratchState {
  std::mutex mu;
  ze_context_handle_t ctx_handle = nullptr;
  float* moe_h_dev = nullptr;
  size_t moe_h_bytes = 0;
  float* splitk_ring_dev = nullptr;
  size_t splitk_ring_bytes = 0;
  uint32_t splitk_slot_cursor = 0;
  uint32_t* q8_words_dev = nullptr;
  float* q8_scale_dev = nullptr;
  size_t q8_cap_kb32 = 0;
};

GemvScratchState& scratch_state() {
  static GemvScratchState st;
  return st;
}

Result<float*> ensure_moe_scratch(const XeExecContext& exec, size_t min_bytes) {
  if (!exec.ctx || !exec.ctx->context() || !exec.ctx->device()) {
    return Result<float*>::Err(ErrorCode::INVALID_ARGUMENT, "gemv: invalid ZeContext for scratch");
  }
  auto& st = scratch_state();
  std::lock_guard<std::mutex> lock(st.mu);
  ze_context_handle_t cur_ctx = exec.ctx->context();
  const size_t want_bytes = std::max<size_t>(min_bytes, 262144u);  // 256 KiB pre-sized in init()

  if (st.ctx_handle == cur_ctx && st.moe_h_dev != nullptr && st.moe_h_bytes >= min_bytes) {
    return Result<float*>::Ok(st.moe_h_dev);
  }
  // Never zeMemFree an old buffer mid-command-list recording (DecodeGraph compatibility).
  if (st.ctx_handle != cur_ctx) {
    st.moe_h_dev = nullptr;
    st.moe_h_bytes = 0;
    st.splitk_ring_dev = nullptr;
    st.splitk_ring_bytes = 0;
    st.splitk_slot_cursor = 0;
    st.q8_words_dev = nullptr;
    st.q8_scale_dev = nullptr;
    st.q8_cap_kb32 = 0;
  }

  ze_device_mem_alloc_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  void* ptr = nullptr;
  const ze_result_t rc =
      zeMemAllocDevice(cur_ctx, &desc, want_bytes, 256u, exec.ctx->device(), &ptr);
  if (rc != ZE_RESULT_SUCCESS || ptr == nullptr) {
    return Result<float*>::Err(ErrorCode::OUT_OF_MEMORY, "gemv: zeMemAllocDevice scratch failed");
  }
  st.ctx_handle = cur_ctx;
  st.moe_h_dev = static_cast<float*>(ptr);
  st.moe_h_bytes = want_bytes;
  return Result<float*>::Ok(st.moe_h_dev);
}

Result<float*> acquire_splitk_slot(const XeExecContext& exec) {
  if (!exec.ctx || !exec.ctx->context() || !exec.ctx->device()) {
    return Result<float*>::Err(ErrorCode::INVALID_ARGUMENT, "gemv: invalid ZeContext for split-k");
  }
  auto& st = scratch_state();
  std::lock_guard<std::mutex> lock(st.mu);
  ze_context_handle_t cur_ctx = exec.ctx->context();

  if (st.ctx_handle != cur_ctx) {
    st.moe_h_dev = nullptr;
    st.moe_h_bytes = 0;
    st.splitk_ring_dev = nullptr;
    st.splitk_ring_bytes = 0;
    st.splitk_slot_cursor = 0;
    st.q8_words_dev = nullptr;
    st.q8_scale_dev = nullptr;
    st.q8_cap_kb32 = 0;
  }

  if (st.splitk_ring_dev == nullptr || st.splitk_ring_bytes < kSplitKRingBytes) {
    ze_device_mem_alloc_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    void* ptr = nullptr;
    const ze_result_t rc =
        zeMemAllocDevice(cur_ctx, &desc, kSplitKRingBytes, 256u, exec.ctx->device(), &ptr);
    if (rc != ZE_RESULT_SUCCESS || ptr == nullptr) {
      return Result<float*>::Err(ErrorCode::OUT_OF_MEMORY,
                                 "gemv: zeMemAllocDevice split-k ring failed");
    }
    st.ctx_handle = cur_ctx;
    st.splitk_ring_dev = static_cast<float*>(ptr);
    st.splitk_ring_bytes = kSplitKRingBytes;
  }

  const uint32_t slot = st.splitk_slot_cursor++ & (kSplitKRingSlots - 1u);
  return Result<float*>::Ok(st.splitk_ring_dev + static_cast<size_t>(slot) * kSplitKSlotFloats);
}

struct Q8ScratchViews {
  uint32_t* words_dev = nullptr;
  float* scale_dev = nullptr;
};

Result<Q8ScratchViews> ensure_q8_scratch(const XeExecContext& exec, size_t min_kb32) {
  if (!exec.ctx || !exec.ctx->context() || !exec.ctx->device()) {
    return Result<Q8ScratchViews>::Err(ErrorCode::INVALID_ARGUMENT, "gemv: invalid ZeContext");
  }
  auto& st = scratch_state();
  std::lock_guard<std::mutex> lock(st.mu);
  ze_context_handle_t cur_ctx = exec.ctx->context();
  const size_t want_kb32 = std::max<size_t>(min_kb32, 1024u);  // >= K=32768
  if (st.ctx_handle == cur_ctx && st.q8_words_dev != nullptr && st.q8_cap_kb32 >= min_kb32) {
    return Result<Q8ScratchViews>::Ok({st.q8_words_dev, st.q8_scale_dev});
  }
  if (st.ctx_handle != cur_ctx) {
    st.moe_h_dev = nullptr;
    st.moe_h_bytes = 0;
    st.splitk_ring_dev = nullptr;
    st.splitk_ring_bytes = 0;
    st.splitk_slot_cursor = 0;
    st.q8_words_dev = nullptr;
    st.q8_scale_dev = nullptr;
    st.q8_cap_kb32 = 0;
  }
  const size_t words_bytes = ((want_kb32 * 8u * sizeof(uint32_t)) + 63u) & ~size_t(63u);
  const size_t scale_bytes = ((want_kb32 * sizeof(float)) + 63u) & ~size_t(63u);
  ze_device_mem_alloc_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  void* ptr = nullptr;
  const ze_result_t rc = zeMemAllocDevice(cur_ctx, &desc, words_bytes + scale_bytes, 256u,
                                          exec.ctx->device(), &ptr);
  if (rc != ZE_RESULT_SUCCESS || ptr == nullptr) {
    return Result<Q8ScratchViews>::Err(ErrorCode::OUT_OF_MEMORY,
                                       "gemv: zeMemAllocDevice q8 scratch failed");
  }
  st.ctx_handle = cur_ctx;
  st.q8_words_dev = static_cast<uint32_t*>(ptr);
  st.q8_scale_dev = reinterpret_cast<float*>(static_cast<uint8_t*>(ptr) + words_bytes);
  st.q8_cap_kb32 = want_kb32;
  return Result<Q8ScratchViews>::Ok({st.q8_words_dev, st.q8_scale_dev});
}

uint32_t group_size_to_shift(ArcjetDType dtype, uint16_t gs) {
  if (dtype == ArcjetDType::Q8_0_XE) return 0u;
  if (dtype == ArcjetDType::W6_XE || dtype == ArcjetDType::W5_XE) {
    const uint32_t eff = (gs == 32u || gs == 64u) ? static_cast<uint32_t>(gs) : 64u;
    return (eff == 64u) ? 1u : 0u;
  }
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

const char* sg8_gemv_kernel_name(ArcjetDType dtype) {
  switch (dtype) {
    case ArcjetDType::FP16_XE: return "gemv_sg8_fp16_xe";
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE: return "gemv_sg8_w8_xe";
    case ArcjetDType::W4_XE: return "gemv_sg8_w4_xe";
    case ArcjetDType::IQ4_XS_XE: return "gemv_sg8_iq4_xs_xe";
    case ArcjetDType::Q4_K_XE: return "gemv_sg8_q4_k_xe";
    case ArcjetDType::Q5_K_XE: return "gemv_sg8_q5_k_xe";
    case ArcjetDType::Q6_K_XE: return "gemv_sg8_q6_k_xe";
    case ArcjetDType::W6_XE: return "gemv_sg8_w6_xe";
    case ArcjetDType::W5_XE: return "gemv_sg8_w5_xe";
    default: return nullptr;
  }
}

const char* sg8_kpar_gemv_kernel_name(ArcjetDType dtype) {
  switch (dtype) {
    case ArcjetDType::FP16_XE: return "gemv_sg8_kpar_fp16_xe";
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE: return "gemv_sg8_kpar_w8_xe";
    case ArcjetDType::W4_XE: return "gemv_sg8_kpar_w4_xe";
    case ArcjetDType::IQ4_XS_XE: return "gemv_sg8_kpar_iq4_xs_xe";
    case ArcjetDType::Q4_K_XE: return "gemv_sg8_kpar_q4_k_xe";
    case ArcjetDType::Q5_K_XE: return "gemv_sg8_kpar_q5_k_xe";
    case ArcjetDType::Q6_K_XE: return "gemv_sg8_kpar_q6_k_xe";
    case ArcjetDType::W6_XE: return "gemv_sg8_kpar_w6_xe";
    case ArcjetDType::W5_XE: return "gemv_sg8_kpar_w5_xe";
    default: return nullptr;
  }
}

const char* moe_gate_up_kernel_name(ArcjetDType dtype) {
  switch (dtype) {
    case ArcjetDType::FP16_XE: return "moe_gate_up_fp16_xe";
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE: return "moe_gate_up_w8_xe";
    case ArcjetDType::W4_XE: return "moe_gate_up_w4_xe";
    case ArcjetDType::IQ4_XS_XE: return "moe_gate_up_iq4_xs_xe";
    case ArcjetDType::Q4_K_XE: return "moe_gate_up_q4_k_xe";
    case ArcjetDType::Q5_K_XE: return "moe_gate_up_q5_k_xe";
    case ArcjetDType::Q6_K_XE: return "moe_gate_up_q6_k_xe";
    default: return nullptr;
  }
}

const char* moe_down_kernel_name(ArcjetDType dtype) {
  switch (dtype) {
    case ArcjetDType::FP16_XE: return "moe_down_fp16_xe";
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE: return "moe_down_w8_xe";
    case ArcjetDType::W4_XE: return "moe_down_w4_xe";
    case ArcjetDType::IQ4_XS_XE: return "moe_down_iq4_xs_xe";
    case ArcjetDType::Q4_K_XE: return "moe_down_q4_k_xe";
    case ArcjetDType::Q5_K_XE: return "moe_down_q5_k_xe";
    case ArcjetDType::Q6_K_XE: return "moe_down_q6_k_xe";
    default: return nullptr;
  }
}

struct Sg8IntraWgPlan {
  uint32_t k_par = 1u;
  uint32_t nb_per_wg = 8u;
  uint32_t groups_x = 1u;
  uint32_t local_x = 64u;
};

Sg8IntraWgPlan choose_sg8_intrawg_plan(ArcjetDType dtype, uint32_t N, uint32_t K) {
  Sg8IntraWgPlan plan{};
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t active_kb =
      (dtype == ArcjetDType::FP16_XE)
          ? ((K + 15u) >> 4)
          : ((dtype == ArcjetDType::W5_XE) ? (K >> 6) : ((K + 31u) >> 5));
  const uint32_t min_kb_per_slice =
      (dtype == ArcjetDType::FP16_XE) ? 8u : ((dtype == ArcjetDType::W5_XE) ? 2u : 4u);
  const uint32_t max_by_k = active_kb / min_kb_per_slice;

  // Matrices with nb_cnt >= 1024 (N >= 8192, e.g. w_qkvz [12288x2048], wq [8192x2048],
  // hc_up [8192x256], lm_head [248320x2048]) already saturate all 1024 HW SG=8 threads with
  // ZERO SLM and ZERO WG barriers! Adding SLM k_par on N >= 8192 hurts both 2MB & 4KB pages.
  if (nb_cnt >= 1024u || max_by_k < 2u) {
    plan.k_par = 1u;
    if (nb_cnt < 16u) {
      plan.local_x = 16u;
    } else if (nb_cnt < 64u) {
      plan.local_x = 32u;
    } else {
      plan.local_x = 64u;
    }
    plan.nb_per_wg = plan.local_x >> 3;
    plan.groups_x = (nb_cnt + plan.nb_per_wg - 1u) / plan.nb_per_wg;
    return plan;
  }

  // TLB-coalesced single-launch intra-WG Split-K for nb_cnt < 1024 (w_out/wo [2048x4096],
  // wk/wv/idx_q/sh_gu [512x2048], idx_k [128x2048], w_beta_alpha [64x2048], hc_down [260x8192]):
  // 16 interleaved subgroups/WG read 16 * 256B = 4096B (1 single 4KB page!) simultaneously,
  // capping concurrent GPU working set to <= 64 4KB pages with ZERO global scratch & ZERO
  // hidden internal barriers!
  const bool tlb_strided_dtype =
      (dtype == ArcjetDType::W4_XE || dtype == ArcjetDType::W8_XE ||
       dtype == ArcjetDType::Q8_0_XE || dtype == ArcjetDType::W6_XE ||
       dtype == ArcjetDType::W5_XE);
  const uint32_t tlb_high_steps = (dtype == ArcjetDType::W5_XE) ? 64u : 128u;
  if (tlb_strided_dtype && active_kb >= 32u) {
    uint32_t k_par = 16u;
    if (nb_cnt <= 32u && active_kb >= tlb_high_steps) {
      k_par = 32u;  // e.g. HC head down [256x8192]: 32 WGs x 32 SGs = 1024 SGs, 64 pages
    } else if (nb_cnt > 32u && nb_cnt <= 40u && active_kb >= tlb_high_steps) {
      k_par = 24u;  // e.g. HC down_inject [260x8192]: 33 WGs x 24 SGs = 792 SGs in 1 wave
    }
    plan.k_par = k_par;
    plan.nb_per_wg = 1u;
    plan.local_x = k_par * 8u;
    plan.groups_x = nb_cnt;
    return plan;
  }

  // Target 1024 active SG=8 threads (1 full wave on 8 Xe-cores) for 256-elem superblock K-quants
  // so each SG covers >= 2 full superblocks (16 kb) without extra wave/barrier overhead, and
  // 2048 threads for FP16_XE (16-elem kb, active_kb >= 128).
  const uint32_t target_sgs = (dtype == ArcjetDType::FP16_XE && nb_cnt >= 128u && active_kb >= 64u)
                                  ? 2048u
                                  : 1024u;
  uint32_t want = (target_sgs + nb_cnt - 1u) / nb_cnt;
  // Round k_par up to a clean factor of 8/16/24/32 so nb_per_wg packs evenly into local_x.
  uint32_t k_par = 1u;
  if (want <= 2u) {
    k_par = 2u;
  } else if (want <= 4u) {
    k_par = 4u;
  } else if (want <= 8u) {
    k_par = 8u;
  } else if (want <= 16u) {
    k_par = 16u;
  } else if (want <= 24u) {
    k_par = 24u;
  } else {
    k_par = 32u;
  }
  k_par = std::min({k_par, max_by_k, 32u});

  // Avoid 2-wave tail when nb_cnt is just above 32 (e.g. N=260 -> nb_cnt=33):
  // 8 Xe-cores * floor(128 / 24) = 40 concurrent WGs >= 33 -> single wave!
  if (nb_cnt > 32u && nb_cnt <= 40u && k_par > 24u) {
    k_par = 24u;
  }
  if (k_par < 2u) {
    plan.k_par = 1u;
    plan.local_x = (nb_cnt < 16u) ? 16u : ((nb_cnt < 64u) ? 32u : 64u);
    plan.nb_per_wg = plan.local_x >> 3;
    plan.groups_x = (nb_cnt + plan.nb_per_wg - 1u) / plan.nb_per_wg;
    return plan;
  }

  // Keep >= 8 SGs/WG (local_x >= 64) for 100% EU occupancy without exceeding 32 SGs/WG.
  uint32_t nb_per_wg = 1u;
  if (k_par < 8u && nb_cnt >= 8u) {
    nb_per_wg = 8u / k_par;
  }
  plan.k_par = k_par;
  plan.nb_per_wg = nb_per_wg;
  plan.local_x = nb_per_wg * k_par * 8u;
  plan.groups_x = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
  return plan;
}

uint32_t choose_split_k(ArcjetDType dtype, uint32_t N, uint32_t K, bool has_ctx) {
  if (!has_ctx || N == 0u || K == 0u) return 1u;
  const uint32_t max_by_scratch = kSplitKSlotFloats / N;
  if (max_by_scratch < 2u) return 1u;

  if (dtype == ArcjetDType::FP32) {
    // 1 SG=16 per row; target >= 1024 active SG=16 threads with >= 64 float4/slice.
    const uint32_t total_k4 = K >> 2;
    const uint32_t max_by_k = total_k4 / 64u;
    if (N >= 1024u || max_by_k < 2u) return 1u;
    uint32_t sk = (1024u + N - 1u) / N;
    sk = std::min({sk, max_by_k, max_by_scratch, 16u});
    return std::max(sk, 1u);
  }

  // SG=8 Xe dtypes use single-launch intra-WG Split-K (choose_sg8_intrawg_plan) with zero
  // global scratch and zero hidden internal barriers!
  return 1u;
}

Result<void> launch_splitk_reduce(const XeExecContext& exec,
                                  const float* partials_dev,
                                  float* y_dev,
                                  uint32_t N,
                                  uint32_t split_k,
                                  float alpha,
                                  float beta) {
  auto kres = exec.modules->get_kernel(kOptModuleName, "gemv_splitk_reduce_f32");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, partials_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, y_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, N);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, split_k);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, alpha);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, beta);
  if (!r.ok()) return r;

  constexpr uint32_t kLocalX = 64u;
  const uint32_t gx = (N + kLocalX - 1u) / kLocalX;
  return detail::launch_1d(exec, kern, gx, kLocalX);
}

// Ticket 20: single-launch intra-WG Split-K FP32 GEMV (router). Replaces the legacy 2-launch
// gemv_sg16_fp32 (grid Y=split_k) -> internal barrier -> gemv_splitk_reduce_f32 path with
// one kernel and zero global scratch; arithmetic and partial-sum order are identical.
Result<void> dispatch_fp32_kpar_gemv(const XeExecContext& exec,
                                     const QuantMatrixView& W,
                                     const uint32_t* expert_ids_dev,
                                     uint32_t slot_idx,
                                     const float* x_dev,
                                     float* y_dev,
                                     uint32_t split_k,
                                     float alpha,
                                     float beta) {
  auto kres = exec.modules->get_kernel(kOptModuleName, "gemv_sg16_fp32_kpar");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();
  const uint32_t gs_shift = group_size_to_shift(W.dtype, W.group_size);
  const uint32_t hz = quant_w4_zp_mode(W);
  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, W.data);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, y_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, expert_ids_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, slot_idx);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.expert_stride_bytes);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, gs_shift);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, hz);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, split_k);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, alpha);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, beta);
  if (!r.ok()) return r;
  // nb_per_wg rows x split_k slices per WG, capped at 16 SGs (256 threads) per WG so the
  // 32-entry SLM table is never exceeded. Same total SG count as the legacy grid + reduce.
  const uint32_t nb_per_wg = std::max<uint32_t>(1u, 16u / split_k);
  const uint32_t local_x = nb_per_wg * split_k * 16u;
  const uint32_t groups_x = (W.rows + nb_per_wg - 1u) / nb_per_wg;
  return detail::launch_1d(exec, kern, groups_x, local_x, 1u, 1u);
}

Result<void> dispatch_gemv_impl(const XeExecContext& exec,
                                const QuantMatrixView& W,
                                const uint32_t* expert_ids_dev,
                                uint32_t slot_idx,
                                const float* x_dev,
                                float* y_dev,
                                float alpha,
                                float beta) {
  if (!exec.modules || !W.data || !x_dev || !y_dev || W.rows == 0 || W.cols == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "gemv: invalid arguments");
  }
  if ((W.dtype == ArcjetDType::W6_XE || W.dtype == ArcjetDType::W5_XE) &&
      W.group_size != 0u && W.group_size != 32u && W.group_size != 64u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "gemv: W6_XE/W5_XE require group_size 32 or 64");
  }

  if (W.dtype != ArcjetDType::FP32) {
    const Sg8IntraWgPlan plan = choose_sg8_intrawg_plan(W.dtype, W.rows, W.cols);
    const uint32_t gs_shift = group_size_to_shift(W.dtype, W.group_size);
    const uint32_t hz = quant_w4_zp_mode(W);
    if (plan.k_par > 1u) {
      const char* kp_name = sg8_kpar_gemv_kernel_name(W.dtype);
      // T48 (#7): Route dense W4_XE k_par > 1 (w_out/wo) through 256B block_read8 v2 kernel.
      if (expert_ids_dev == nullptr && W.dtype == ArcjetDType::W4_XE && w4_opt_v2_enabled()) {
        auto kres = exec.modules->get_kernel(kOptModuleName, "gemv_sg8_kpar_w4_xe_v2");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t kern = kres.value();
        uint32_t arg = 0;
        auto r = detail::set_arg(kern, arg++, W.data);
        if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, x_dev);
        if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, y_dev);
        if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, W.rows);
        if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, W.cols);
        if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, gs_shift);
        if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, hz);
        if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, plan.k_par);
        if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, alpha);
        if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, beta);
        if (!r.ok()) return r;
        return detail::launch_1d(exec, kern, plan.groups_x, plan.local_x, 1u, 1u);
      }

      if (kp_name == nullptr) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "gemv: unsupported ArcjetDType");
      }
      auto kres = exec.modules->get_kernel(kOptModuleName, kp_name);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();

      uint32_t arg = 0;
      auto r = detail::set_arg(kern, arg++, W.data);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, x_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, y_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, expert_ids_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, slot_idx);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W.expert_stride_bytes);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W.rows);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W.cols);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, gs_shift);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, hz);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, plan.k_par);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, alpha);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, beta);
      if (!r.ok()) return r;

      return detail::launch_1d(exec, kern, plan.groups_x, plan.local_x, 1u, 1u);
    }
  }

  // T48 (#7): Opt-in dp4a Q8_1-activation W4_XE path (ARCJET_W4_DP4A=1) or default v2 path.
  if (expert_ids_dev == nullptr && W.dtype == ArcjetDType::W4_XE) {
    if (w4_dp4a_enabled() && !quant_w4_any_zp(W) && exec.ctx != nullptr &&
        exec.ctx->context() != nullptr) {
      const size_t kb32 = (static_cast<size_t>(W.cols) + 31u) >> 5;
      auto qres = ensure_q8_scratch(exec, kb32);
      if (!qres.ok()) return Result<void>::Err(qres.error(), qres.message());
      XeExecContext internal_exec = exec;
      internal_exec.auto_barrier = true;
      auto r = quantize_x_q8_1_g32(internal_exec, x_dev, qres.value().words_dev,
                                   qres.value().scale_dev, W.cols);
      if (!r.ok()) return r;
      return matvec_w4_dp4a_f32(exec, W, qres.value().words_dev, qres.value().scale_dev, y_dev,
                                alpha, beta);
    }
    if (w4_opt_v2_enabled()) {
      return matvec_w4_v2_f32(exec, W, x_dev, nullptr, y_dev, alpha, beta);
    }
  }

  const char* kname = (W.dtype == ArcjetDType::FP32) ? "gemv_sg16_fp32"
                                                     : sg8_gemv_kernel_name(W.dtype);
  if (kname == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "gemv: unsupported ArcjetDType");
  }

  const bool has_ctx = (exec.ctx != nullptr && exec.ctx->context() != nullptr);
  const uint32_t split_k = choose_split_k(W.dtype, W.rows, W.cols, has_ctx);

  // Ticket 20: single-launch intra-WG Split-K for the FP32 router (no internal barrier and
  // no reduce launch). Bit-identical to the legacy 2-launch stage1 + reduce path; honors the
  // caller's auto_barrier on its single final launch. Disabled by ARCJET_DECODE_MOE_FUSION=0.
  if (W.dtype == ArcjetDType::FP32 && split_k > 1u && has_ctx &&
      decode_moe_fusion_enabled()) {
    return dispatch_fp32_kpar_gemv(exec, W, expert_ids_dev, slot_idx, x_dev, y_dev, split_k,
                                   alpha, beta);
  }

  float* stage1_out = y_dev;
  if (split_k > 1u) {
    auto sres = acquire_splitk_slot(exec);
    if (!sres.ok()) return Result<void>::Err(sres.error(), sres.message());
    stage1_out = sres.value();
  }

  auto kres = exec.modules->get_kernel(kOptModuleName, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  const uint32_t gs_shift = group_size_to_shift(W.dtype, W.group_size);
  const uint32_t hz = quant_w4_zp_mode(W);

  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, W.data);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, stage1_out);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, expert_ids_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, slot_idx);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.expert_stride_bytes);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, gs_shift);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, hz);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, alpha);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, beta);
  if (!r.ok()) return r;

  uint32_t local_x = 64u;
  uint32_t groups_x = 1u;
  if (W.dtype == ArcjetDType::FP32) {
    local_x = (W.rows <= 128u) ? 32u : 64u;
    const uint32_t rows_per_wg = local_x >> 4;
    groups_x = (W.rows + rows_per_wg - 1u) / rows_per_wg;
  } else {
    const uint32_t nb_cnt = (W.rows + 7u) >> 3;
    if (nb_cnt < 16u) {
      local_x = 16u;
    } else if (nb_cnt < 64u) {
      local_x = 32u;
    } else {
      local_x = 64u;
    }
    const uint32_t nb_per_wg = local_x >> 3;
    groups_x = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
  }

  if (split_k == 1u) {
    return detail::launch_1d(exec, kern, groups_x, local_x, 1u, 1u);
  }

  // Split-K Stage 1 (X = nb_groups, Y = split_k -> L1 x4 reuse!) -> unconditional barrier -> L2 reduce.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  r = detail::launch_1d(internal_exec, kern, groups_x, local_x, split_k, 1u);
  if (!r.ok()) return r;

  return launch_splitk_reduce(exec, stage1_out, y_dev, W.rows, split_k, alpha, beta);
}
#endif

}  // namespace

Result<void> init(const XeExecContext& exec) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "gemv::init: null module cache");
  }
  auto r = exec.modules->load_module(kNaiveModuleName);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kOptModuleName);
  if (!r.ok()) return r;
  if (exec.ctx && exec.ctx->context()) {
    auto sr = ensure_moe_scratch(exec, 262144u);
    if (!sr.ok()) return Result<void>::Err(sr.error(), sr.message());
    auto sk = acquire_splitk_slot(exec);
    if (!sk.ok()) return Result<void>::Err(sk.error(), sk.message());
  }
  return Result<void>::Ok();
#endif
}

Result<void> matvec_f32_tall(const XeExecContext& exec,
                             const QuantMatrixView& W,
                             const float* x_dev,
                             float* y_dev,
                             float alpha,
                             float beta) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)x_dev; (void)y_dev; (void)alpha; (void)beta;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const uint32_t gs = (W.group_size == 0u) ? 32u : static_cast<uint32_t>(W.group_size);
  if (W.dtype != ArcjetDType::W4_XE || W.expert_stride_bytes != 0u || W.cols == 0u ||
      (W.cols % gs) != 0u) {
    return dispatch_gemv_impl(exec, W, nullptr, 0, x_dev, y_dev, alpha, beta);
  }
  if (!exec.modules || !W.data || !x_dev || !y_dev || W.rows == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "gemv_tall: invalid arguments");
  }
  // Scope opt-in ARCJET_W4_DRAFT_FAST inside generic matvec_f32_tall strictly to pruned
  // draft-head shapes (rows <= 65536) and honor ARCJET_W4_OPT_V2=0; explicit draft callers
  // invoke draft_head_w4_fast_f32 / draft_head_with_bonus_f32 directly.
  if (w4_draft_fast_enabled() && w4_opt_v2_enabled() && W.rows <= kDraftFastTallMaxRows) {
    return draft_head_w4_fast_f32(exec, W, x_dev, y_dev, alpha, beta);
  }
  const bool use_rb4_v2 = w4_opt_v2_enabled() && !quant_w4_any_zp(W) &&
                          (gs == 32u || gs == 128u) && ((W.cols & 63u) == 0u);
  auto kres = exec.modules->get_kernel(
      kOptModuleName, use_rb4_v2 ? "gemv_sg8_w4_xe_rb4_v2" : "gemv_sg8_w4_xe_rb4");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();
  const uint32_t gs_shift = group_size_to_shift(W.dtype, W.group_size);
  const uint32_t hz = quant_w4_zp_mode(W);
  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, W.data);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, y_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, gs_shift);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, hz);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, alpha);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, beta);
  if (!r.ok()) return r;
  // One SG=8 thread per 4 row-blocks; 8 SGs per work-group.
  const uint32_t nb_cnt = (W.rows + 7u) >> 3;
  const uint32_t sgs = (nb_cnt + 3u) / 4u;
  constexpr uint32_t kLocalX = 64u;
  const uint32_t groups = (sgs * 8u + kLocalX - 1u) / kLocalX;
  return detail::launch_1d(exec, kern, groups, kLocalX);
#endif
}

Result<void> matvec_f32(const XeExecContext& exec,
                        const QuantMatrixView& W,
                        const float* x_dev,
                        float* y_dev,
                        float alpha,
                        float beta) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)x_dev; (void)y_dev; (void)alpha; (void)beta;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  return dispatch_gemv_impl(exec, W, nullptr, 0, x_dev, y_dev, alpha, beta);
#endif
}

Result<void> moe_expert_matvec_f32(const XeExecContext& exec,
                                   const QuantMatrixView& W_exps,
                                   const uint32_t* expert_ids_dev,
                                   uint32_t slot_idx,
                                   const float* x_dev,
                                   float* y_dev,
                                   float alpha,
                                   float beta) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_exps; (void)expert_ids_dev; (void)slot_idx; (void)x_dev; (void)y_dev;
  (void)alpha; (void)beta;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  return dispatch_gemv_impl(exec, W_exps, expert_ids_dev, slot_idx, x_dev, y_dev, alpha, beta);
#endif
}

Result<void> moe_swiglu_decode(const XeExecContext& exec,
                               const QuantMatrixView& W_gate_exps,
                               const QuantMatrixView& W_up_exps,
                               const QuantMatrixView& W_down_exps,
                               const uint32_t* expert_ids_dev,
                               const float* expert_weights_dev,
                               uint32_t top_k,
                               const float* x_dev,
                               float* gate_scratch_dev,
                               float* up_scratch_dev,
                               float* exp_out_scratch_dev,
                               float* y_out_dev) {
  auto is_unsupported_moe_dtype = [](ArcjetDType dt) noexcept {
    return dt == ArcjetDType::W6_XE || dt == ArcjetDType::W5_XE;
  };
  if (is_unsupported_moe_dtype(W_gate_exps.dtype) || is_unsupported_moe_dtype(W_up_exps.dtype) ||
      is_unsupported_moe_dtype(W_down_exps.dtype)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "moe_swiglu_decode: W6_XE/W5_XE routed experts unsupported");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_gate_exps; (void)W_up_exps; (void)W_down_exps; (void)expert_ids_dev;
  (void)expert_weights_dev; (void)top_k; (void)x_dev; (void)gate_scratch_dev; (void)up_scratch_dev;
  (void)exp_out_scratch_dev; (void)y_out_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !W_gate_exps.data || !W_up_exps.data || !W_down_exps.data ||
      !expert_ids_dev || !expert_weights_dev || !x_dev || !y_out_dev || top_k == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "moe_swiglu_decode: invalid arguments");
  }

  const uint32_t inter = W_gate_exps.rows;
  const uint32_t D = W_down_exps.rows;
  if (inter == 0u || D == 0u || W_gate_exps.cols != D || W_up_exps.rows != inter ||
      W_up_exps.cols != D || W_down_exps.cols != inter) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_swiglu_decode: matrix dimension mismatch");
  }

  // Internal dependent stages MUST always synchronize with a barrier even when
  // caller sets exec.auto_barrier = false (e.g., T10 pre-recorded command lists).
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  const char* k_gate_up = moe_gate_up_kernel_name(W_gate_exps.dtype);
  const char* k_down = moe_down_kernel_name(W_down_exps.dtype);

  const bool gate_up_same_format =
      (W_gate_exps.dtype == W_up_exps.dtype) &&
      (W_gate_exps.group_size == W_up_exps.group_size) &&
      (quant_w4_zp_mode(W_gate_exps) == quant_w4_zp_mode(W_up_exps));

  // 2-Launch Fused SG=8 MoE supporting arbitrary inter and completely independent
  // W_gate/W_up vs W_down dtypes (e.g. IQ4_XS+Q4_K, Q5_K+Q6_K, W4+Q8_0)!
  const bool can_fuse = (k_gate_up != nullptr) && (k_down != nullptr) && gate_up_same_format &&
                        (exec.ctx != nullptr && exec.ctx->context() != nullptr);

  if (can_fuse) {
    const uint32_t h_stride = (inter + 3u) & ~3u;
    const size_t h_bytes = static_cast<size_t>(top_k) * h_stride * sizeof(float);
    auto h_res = ensure_moe_scratch(exec, h_bytes);
    if (!h_res.ok()) return Result<void>::Err(h_res.error(), h_res.message());
    float* h_dev = h_res.value();

    // Launch 1: Double-Buffered Interleaved-k_par Gate+Up+SiLU (default k_par=2, nb_per_wg=1)
    {
      auto kres = exec.modules->get_kernel(kOptModuleName, k_gate_up);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();

      const uint32_t gs_shift = group_size_to_shift(W_gate_exps.dtype, W_gate_exps.group_size);
      const uint32_t hz = quant_w4_zp_mode(W_gate_exps);
      const uint32_t nb_cnt = (inter + 7u) >> 3;
      const bool is_256b_single_kb =
          (W_gate_exps.dtype == ArcjetDType::FP16_XE || W_gate_exps.dtype == ArcjetDType::W8_XE ||
           W_gate_exps.dtype == ArcjetDType::Q8_0_XE);
      const uint32_t active_kb =
          (W_gate_exps.dtype == ArcjetDType::FP16_XE) ? ((D + 15u) >> 4) : ((D + 31u) >> 5);
      const uint32_t unit_blocks = is_256b_single_kb ? active_kb : (active_kb >> 1);
      // Empirically tuned on Arc 140T (arl-h) across both 4 KiB & 2 MiB pages:
      // k_par=2, nb_per_wg=1 (2 SGs/WG = 1024 SGs for inter=512, top_k=8) minimizes barrier
      // straggler waits while pairing 2 SGs on the same 4 KiB page & 64B Plane-2 cacheline.
      uint32_t k_par = 2u;
      if (nb_cnt * top_k >= 1024u || unit_blocks < 2u) {
        k_par = 1u;
      } else {
        const uint32_t want = (1024u + nb_cnt * top_k - 1u) / (nb_cnt * top_k);
        if (want <= 2u) {
          k_par = 2u;
        } else if (want <= 4u) {
          k_par = 4u;
        } else {
          k_par = 8u;
        }
        k_par = std::min(k_par, unit_blocks);
        if (k_par < 1u) k_par = 1u;
      }
      uint32_t nb_per_wg = 1u;
      if (k_par == 1u && nb_cnt >= 2u) {
        nb_per_wg = std::min(8u, nb_cnt);
      }
      const uint32_t groups_x = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
      const uint32_t local_x = nb_per_wg * k_par * 8u;

      uint32_t arg = 0;
      auto r = detail::set_arg(kern, arg++, W_gate_exps.data);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.data);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, expert_ids_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, x_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, h_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_gate_exps.expert_stride_bytes);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.expert_stride_bytes);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, h_stride);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, gs_shift);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, hz);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, k_par);
      if (!r.ok()) return r;

      r = detail::launch_1d(internal_exec, kern, groups_x, local_x, top_k, 1u);
      if (!r.ok()) return r;
    }

    // Launch 2: Single-Launch Double-Buffered (k_par, e_par)-Parallel Down Projection
    // (default k_par=2, e_par=min(top_k, 8), nb_per_wg=1: pairs 2 SGs per expert on the same
    // 4 KiB page & 64B Plane-2 cacheline while hiding page-walk latency across active experts).
    {
      auto kres = exec.modules->get_kernel(kOptModuleName, k_down);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();

      const uint32_t gs_shift = group_size_to_shift(W_down_exps.dtype, W_down_exps.group_size);
      const uint32_t hz = quant_w4_zp_mode(W_down_exps);
      const uint32_t nb_cnt = (D + 7u) >> 3;
      const bool is_256b_single_kb =
          (W_down_exps.dtype == ArcjetDType::FP16_XE || W_down_exps.dtype == ArcjetDType::W8_XE ||
           W_down_exps.dtype == ArcjetDType::Q8_0_XE);
      const uint32_t active_kb =
          (W_down_exps.dtype == ArcjetDType::FP16_XE) ? ((inter + 15u) >> 4)
                                                      : ((inter + 31u) >> 5);
      const uint32_t unit_blocks = is_256b_single_kb ? active_kb : (active_kb >> 1);
      // Empirically tuned on Arc 140T (arl-h): k_par=2 + e_par=min(top_k, 8) pairs 2 SGs on the
      // same 4 KiB page & 64B Plane-2 cacheline while hiding 4 KiB page-walk latency across all
      // active experts with zero outer slot-loop overhead for top_k <= 8.
      const uint32_t k_par = (unit_blocks >= 2u) ? 2u : 1u;
      const uint32_t e_par = std::min(top_k, 8u);
      const uint32_t sgs_per_nb = k_par * e_par;
      uint32_t nb_per_wg = 1u;
      if (sgs_per_nb < 8u && nb_cnt >= 2u) {
        nb_per_wg = std::min(8u / sgs_per_nb, nb_cnt);
      }
      const uint32_t groups_x = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
      const uint32_t local_x = nb_per_wg * sgs_per_nb * 8u;

      uint32_t arg = 0;
      auto r = detail::set_arg(kern, arg++, W_down_exps.data);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, expert_ids_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, expert_weights_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, h_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, y_out_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_down_exps.expert_stride_bytes);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, h_stride);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, top_k);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, gs_shift);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, hz);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, k_par);
      if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, e_par);
      if (!r.ok()) return r;

      return detail::launch_1d(exec, kern, groups_x, local_x, 1u, 1u);
    }
  }

  auto r = seq::zero_buffer(internal_exec, y_out_dev, static_cast<uint64_t>(D) * sizeof(float));
  if (!r.ok()) return r;

  for (uint32_t i = 0; i < top_k; ++i) {
    r = moe_expert_matvec_f32(internal_exec, W_gate_exps, expert_ids_dev, i, x_dev, gate_scratch_dev);
    if (!r.ok()) return r;
    r = moe_expert_matvec_f32(internal_exec, W_up_exps, expert_ids_dev, i, x_dev, up_scratch_dev);
    if (!r.ok()) return r;
    r = seq::swiglu_mul(internal_exec, gate_scratch_dev, up_scratch_dev, gate_scratch_dev, inter);
    if (!r.ok()) return r;
    r = moe_expert_matvec_f32(internal_exec, W_down_exps, expert_ids_dev, i, gate_scratch_dev,
                              exp_out_scratch_dev);
    if (!r.ok()) return r;
    const XeExecContext& tail_exec = (i + 1u == top_k) ? exec : internal_exec;
    r = seq::weighted_accum(tail_exec, exp_out_scratch_dev, expert_weights_dev, i, y_out_dev, D);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

Result<void> dense_gate_up_swiglu_f32(const XeExecContext& exec,
                                      const QuantMatrixView& W_gate,
                                      const QuantMatrixView& W_up,
                                      const float* x_dev,
                                      float* act_out_dev) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_gate; (void)W_up; (void)x_dev; (void)act_out_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!dense_gate_up_swiglu_supported(W_gate, W_up)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "dense_gate_up_swiglu_f32: unsupported matrix");
  }
  if (!exec.modules || x_dev == nullptr || act_out_dev == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dense_gate_up_swiglu_f32: invalid arguments");
  }
  const Sg8IntraWgPlan plan = choose_sg8_intrawg_plan(W_gate.dtype, W_gate.rows, W_gate.cols);
  if (plan.k_par <= 1u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "dense_gate_up_swiglu_f32: intra-WG k_par <= 1");
  }
  auto kres = exec.modules->get_kernel(kOptModuleName, "gemv_sg8_kpar_w4_xe_gate_up_swiglu_v2");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();
  const uint32_t gs_shift = group_size_to_shift(W_gate.dtype, W_gate.group_size);
  const uint32_t hz = quant_w4_zp_mode(W_gate);
  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, W_gate.data);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W_up.data);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, act_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W_gate.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W_gate.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, gs_shift);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, hz);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, plan.k_par);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, kern, plan.groups_x, plan.local_x, 1u, 1u);
#endif
}

Result<void> embed_lookup_f32(const XeExecContext& exec,
                              const QuantMatrixView& tok_embd,
                              const uint32_t* token_ids_dev,
                              uint32_t T,
                              float* out_dev) {
  if ((tok_embd.dtype == ArcjetDType::W6_XE || tok_embd.dtype == ArcjetDType::W5_XE) &&
      tok_embd.group_size != 0u && tok_embd.group_size != 32u && tok_embd.group_size != 64u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "embed_lookup: W6_XE/W5_XE require group_size 32 or 64");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)tok_embd; (void)token_ids_dev; (void)T; (void)out_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !tok_embd.data || !token_ids_dev || !out_dev || T == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "embed_lookup: invalid arguments");
  }
  auto kres = exec.modules->get_kernel(kNaiveModuleName, "embed_lookup_any");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  const uint32_t dt = static_cast<uint32_t>(tok_embd.dtype);
  const uint32_t gs = tok_embd.group_size;
  const uint32_t hz = quant_w4_zp_mode(tok_embd);

  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, tok_embd.data);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, token_ids_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, dt);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, tok_embd.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, tok_embd.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, gs);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, hz);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, T);
  if (!r.ok()) return r;

  constexpr uint32_t kWg = 64u;
  const uint32_t gx = (tok_embd.cols + kWg - 1u) / kWg;
  return detail::launch_1d(exec, kern, gx, kWg, T, 1u);
#endif
}

namespace {

bool iequals_ascii_gemv(const char* a, const char* b) noexcept {
  while (*a != '\0' && *b != '\0') {
    if (std::tolower(static_cast<unsigned char>(*a)) !=
        std::tolower(static_cast<unsigned char>(*b))) {
      return false;
    }
    ++a;
    ++b;
  }
  return *a == '\0' && *b == '\0';
}

inline float fp16_bits_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp_bits = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0u;
  if (exp_bits == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 15u + 1u;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp_bits == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp_bits + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

}  // namespace

bool w4_opt_v2_enabled() noexcept {
  const char* v = std::getenv("ARCJET_W4_OPT_V2");
  if (v == nullptr || v[0] == '\0') return true;
  if (iequals_ascii_gemv(v, "1") || iequals_ascii_gemv(v, "true") || iequals_ascii_gemv(v, "on")) {
    return true;
  }
  if (iequals_ascii_gemv(v, "0") || iequals_ascii_gemv(v, "false") ||
      iequals_ascii_gemv(v, "off")) {
    return false;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_W4_OPT_V2='%s' "
                 "(expected 1/true/on or 0/false/off); defaulting to enabled\n",
                 v);
  }
  return true;
}

bool w4_dp4a_enabled() noexcept {
  const char* v = std::getenv("ARCJET_W4_DP4A");
  if (v == nullptr || v[0] == '\0') return false;
  if (iequals_ascii_gemv(v, "1") || iequals_ascii_gemv(v, "true") || iequals_ascii_gemv(v, "on")) {
    return true;
  }
  if (iequals_ascii_gemv(v, "0") || iequals_ascii_gemv(v, "false") ||
      iequals_ascii_gemv(v, "off")) {
    return false;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_W4_DP4A='%s' "
                 "(expected 1/true/on or 0/false/off); defaulting to disabled\n",
                 v);
  }
  return false;
}

bool lm_head_hi4_enabled() noexcept {
  const char* v = std::getenv("ARCJET_LM_HEAD_HI4");
  if (v == nullptr || v[0] == '\0') return false;
  if (iequals_ascii_gemv(v, "1") || iequals_ascii_gemv(v, "true") || iequals_ascii_gemv(v, "on")) {
    return true;
  }
  if (iequals_ascii_gemv(v, "0") || iequals_ascii_gemv(v, "false") ||
      iequals_ascii_gemv(v, "off")) {
    return false;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_LM_HEAD_HI4='%s' "
                 "(expected 1/true/on or 0/false/off); defaulting to disabled\n",
                 v);
  }
  return false;
}

bool decode_moe_fusion_enabled() noexcept {
  // NAS gate (window 15): fused decode MoE path measured slightly slower than legacy
  // (moe_gemv 14.95 vs 14.65 ms, wall 44.1-44.6 vs 43.9-44.0 ms), so it is opt-in.
  const char* v = std::getenv("ARCJET_DECODE_MOE_FUSION");
  if (v == nullptr || v[0] == '\0') return false;
  if (iequals_ascii_gemv(v, "1") || iequals_ascii_gemv(v, "true") ||
      iequals_ascii_gemv(v, "on")) {
    return true;
  }
  if (iequals_ascii_gemv(v, "0") || iequals_ascii_gemv(v, "false") ||
      iequals_ascii_gemv(v, "off")) {
    return false;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_DECODE_MOE_FUSION='%s' "
                 "(expected 1/true/on or 0/false/off); defaulting to disabled\n",
                 v);
  }
  return false;
}

bool dense_gate_up_swiglu_supported(const QuantMatrixView& W_gate,
                                    const QuantMatrixView& W_up) noexcept {
  if (!decode_moe_fusion_enabled()) return false;
  // Legacy gate/up for k_par > 1 uses gemv_sg8_kpar_w4_xe_v2 only when v2 is enabled; the
  // fused kernel reproduces that kernel's arithmetic (dp4a is not consulted for k_par > 1).
  if (!w4_opt_v2_enabled()) return false;
  if (W_gate.dtype != ArcjetDType::W4_XE || W_up.dtype != ArcjetDType::W4_XE) return false;
  if (W_gate.data == nullptr || W_up.data == nullptr) return false;
  if (W_gate.expert_stride_bytes != 0u || W_up.expert_stride_bytes != 0u) return false;
  if (W_gate.rows == 0u || W_gate.cols == 0u || W_up.rows != W_gate.rows ||
      W_up.cols != W_gate.cols) {
    return false;
  }
  if (W_gate.group_size != W_up.group_size ||
      quant_w4_zp_mode(W_gate) != quant_w4_zp_mode(W_up)) {
    return false;
  }
  const uint32_t nb_cnt = (W_gate.rows + 7u) >> 3;
  const uint32_t active_kb = (W_gate.cols + 31u) >> 5;
  // Mirrors choose_sg8_intrawg_plan: k_par > 1 iff nb_cnt < 1024 and active_kb/4 >= 2.
  return nb_cnt < 1024u && active_kb >= 8u;
}

bool pack_w8_to_hi4_lo4(const uint8_t* w8_xe_data,
                        uint32_t rows,
                        uint32_t cols,
                        uint16_t group_size,
                        Hi4Lo4PackedHost& out) {
  if (w8_xe_data == nullptr || rows == 0u || cols == 0u) return false;
  const uint32_t gs = (group_size == 0u) ? 32u : static_cast<uint32_t>(group_size);
  if ((gs % 32u) != 0u) return false;
  uint32_t gs_shift = 0u;
  for (uint32_t v = gs >> 5; v > 1u; v >>= 1) ++gs_shift;
  if ((32u << gs_shift) != gs) return false;

  const uint64_t nb_cnt = (static_cast<uint64_t>(rows) + 7ULL) >> 3;
  const uint64_t k_pad =
      (static_cast<uint64_t>(cols) + gs - 1ULL) & ~(static_cast<uint64_t>(gs) - 1ULL);
  const uint64_t kb32 = k_pad >> 5;
  const uint64_t num_kg = kb32 >> gs_shift;

  // Overflow guards (CODING_STANDARDS.md §5.3)
  constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
  if (kb32 == 0ULL || num_kg == 0ULL) return false;
  if (nb_cnt > kMaxU64 / kb32) return false;
  const uint64_t nb_kb = nb_cnt * kb32;
  if (nb_kb > kMaxU64 / 256ULL) return false;
  if (nb_cnt > kMaxU64 / num_kg) return false;
  const uint64_t nb_kg = nb_cnt * num_kg;
  if (nb_kg > kMaxU64 / 8ULL) return false;
  const uint64_t p1_words = nb_kb * 32ULL;
  const uint64_t p2_elems = nb_kg * 8ULL;
  if (p1_words > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
      p2_elems > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    return false;
  }

  const auto* src_p1 = reinterpret_cast<const uint32_t*>(w8_xe_data);
  const auto* src_p2 = reinterpret_cast<const uint16_t*>(w8_xe_data + nb_cnt * kb32 * 256ULL);

  out.rows = rows;
  out.cols = cols;
  out.group_size = static_cast<uint16_t>(gs);
  out.hi4_p1.assign(static_cast<size_t>(nb_cnt * kb32 * 32ULL), 0u);
  out.lo4_p1.assign(static_cast<size_t>(nb_cnt * kb32 * 32ULL), 0u);
  out.p2_scales.assign(src_p2, src_p2 + static_cast<size_t>(nb_cnt * num_kg * 8ULL));
  out.row_res_l2.assign(rows, 0.0f);

  std::vector<double> res_sq(rows, 0.0);

  for (uint64_t nb = 0; nb < nb_cnt; ++nb) {
    for (uint64_t kb = 0; kb < kb32; ++kb) {
      const uint64_t kg = kb >> gs_shift;
      const uint64_t src_blk = (nb * kb32 + kb) * 64ULL;
      const uint64_t dst_blk = (nb * kb32 + kb) * 32ULL;
      const uint64_t sc_blk = (nb * num_kg + kg) * 8ULL;
      for (uint32_t lane = 0u; lane < 8u; ++lane) {
        const uint32_t row = static_cast<uint32_t>(nb * 8ULL + lane);
        const double sc = static_cast<double>(fp16_bits_to_f32(out.p2_scales[sc_blk + lane]));
        for (uint32_t u = 0u; u < 4u; ++u) {
          // 2 W8 words (u*2, u*2+1) -> 8 int8 weights -> 1 HI4 word + 1 LO4 word
          const uint32_t w8_a = src_p1[src_blk + (u * 2u + 0u) * 8ULL + lane];
          const uint32_t w8_b = src_p1[src_blk + (u * 2u + 1u) * 8ULL + lane];
          uint32_t hi_word = 0u;
          uint32_t lo_word = 0u;
          for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t raw_word = (j < 4u) ? w8_a : w8_b;
            const uint32_t byte_shift = (j & 3u) * 8u;
            const int8_t q = static_cast<int8_t>((raw_word >> byte_shift) & 0xFFu);
            const int q_hi = (static_cast<int>(q) >> 4);       // [-8, 7]
            const uint32_t u_hi = static_cast<uint32_t>(q_hi + 8);  // [0, 15]
            const uint32_t u_lo = static_cast<uint32_t>(q & 0x0F);  // [0, 15]
            hi_word |= (u_hi << (j * 4u));
            lo_word |= (u_lo << (j * 4u));

            const uint32_t k = static_cast<uint32_t>(kb * 32ULL + u * 8u + j);
            if (row < rows && k < cols) {
              const double r = sc * (static_cast<double>(u_lo) - 8.0);
              res_sq[row] += r * r;
            }
          }
          out.hi4_p1[dst_blk + u * 8ULL + lane] = hi_word;
          out.lo4_p1[dst_blk + u * 8ULL + lane] = lo_word;
        }
      }
    }
  }

  for (uint32_t r = 0u; r < rows; ++r) {
    // 1e-5 safety margin covers FP32 rounding in Pass 1 dot product.
    out.row_res_l2[r] = static_cast<float>(std::sqrt(res_sq[r]) * (1.0 + 1e-5));
  }
  return true;
}

Result<void> precompute_x_sum_g32(const XeExecContext& exec,
                                  const float* x_dev,
                                  float* x_sum_g32_dev,
                                  uint32_t K) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_dev; (void)x_sum_g32_dev; (void)K;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !x_dev || !x_sum_g32_dev || K == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "precompute_x_sum_g32: invalid args");
  }
  auto kres = exec.modules->get_kernel(kOptModuleName, "precompute_x_sum_g32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_sum_g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, K);
  if (!r.ok()) return r;
  const uint32_t kb_cnt = (K + 31u) >> 5;
  // 1 SG16 per 32-element block; 4 SGs (64 threads) per work-group.
  constexpr uint32_t kLx = 64u;
  const uint32_t gx = (kb_cnt + 3u) >> 2;
  return detail::launch_1d(exec, k, gx, kLx);
#endif
}

Result<void> quantize_x_q8_1_g32(const XeExecContext& exec,
                                 const float* x_dev,
                                 uint32_t* x_q8_words_dev,
                                 float* x_q8_scale_dev,
                                 uint32_t K) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_dev; (void)x_q8_words_dev; (void)x_q8_scale_dev; (void)K;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !x_dev || !x_q8_words_dev || !x_q8_scale_dev || K == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "quantize_x_q8_1_g32: invalid args");
  }
  auto kres = exec.modules->get_kernel(kOptModuleName, "quantize_x_q8_1_g32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_q8_words_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_q8_scale_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, K);
  if (!r.ok()) return r;
  const uint32_t kb_cnt = (K + 31u) >> 5;
  // 1 SG16 per 32-element block; 4 SGs (64 threads) per work-group.
  constexpr uint32_t kLx = 64u;
  const uint32_t gx = (kb_cnt + 3u) >> 2;
  return detail::launch_1d(exec, k, gx, kLx);
#endif
}

Result<void> matvec_w4_v2_f32(const XeExecContext& exec,
                              const QuantMatrixView& W,
                              const float* x_dev,
                              const float* x_sum_g32_dev,
                              float* y_dev,
                              float alpha,
                              float beta) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)x_dev; (void)x_sum_g32_dev; (void)y_dev; (void)alpha; (void)beta;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !W.data || !x_dev || !y_dev || W.dtype != ArcjetDType::W4_XE ||
      W.rows == 0u || W.cols == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "matvec_w4_v2_f32: invalid args");
  }
  auto kres = exec.modules->get_kernel(kOptModuleName, "gemv_sg8_w4_xe_v2");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t gs_shift = group_size_to_shift(W.dtype, W.group_size);
  const uint32_t hz = quant_w4_zp_mode(W);
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, W.data);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_sum_g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, y_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gs_shift);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hz);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, alpha);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta);
  if (!r.ok()) return r;
  const uint32_t nb_cnt = (W.rows + 7u) >> 3;
  constexpr uint32_t kLx = 64u;
  const uint32_t gx = (nb_cnt * 8u + kLx - 1u) / kLx;
  return detail::launch_1d(exec, k, gx, kLx);
#endif
}

Result<void> matvec_w4_dp4a_f32(const XeExecContext& exec,
                                const QuantMatrixView& W,
                                const uint32_t* x_q8_words_dev,
                                const float* x_q8_scale_dev,
                                float* y_dev,
                                float alpha,
                                float beta) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)x_q8_words_dev; (void)x_q8_scale_dev; (void)y_dev;
  (void)alpha; (void)beta;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !W.data || !x_q8_words_dev || !x_q8_scale_dev || !y_dev ||
      W.dtype != ArcjetDType::W4_XE || quant_w4_any_zp(W) || W.rows == 0u || W.cols == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "matvec_w4_dp4a_f32: invalid args");
  }
  auto kres = exec.modules->get_kernel(kOptModuleName, "gemv_sg8_w4_xe_dp4a");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t gs_shift = group_size_to_shift(W.dtype, W.group_size);
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, W.data);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_q8_words_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_q8_scale_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, y_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gs_shift);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, alpha);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta);
  if (!r.ok()) return r;
  const uint32_t nb_cnt = (W.rows + 7u) >> 3;
  constexpr uint32_t kLx = 64u;
  const uint32_t gx = (nb_cnt * 8u + kLx - 1u) / kLx;
  return detail::launch_1d(exec, k, gx, kLx);
#endif
}

Result<void> lm_head_hi4_bound(const XeExecContext& exec,
                               const Hi4Lo4MatrixView& W,
                               const float* x_dev,
                               float x_norm,
                               float* z_hi_dev,
                               float* z_lb_dev,
                               float* z_ub_dev) {
  if (!std::isfinite(x_norm) || x_norm < 0.0f) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "lm_head_hi4_bound: x_norm must be finite and >= 0");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)x_dev; (void)z_hi_dev; (void)z_lb_dev; (void)z_ub_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !W.hi4_p1_dev || !W.p2_scales_dev || !W.row_res_l2_dev || !x_dev ||
      !z_hi_dev || !z_lb_dev || !z_ub_dev || W.rows == 0u || W.cols == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "lm_head_hi4_bound: invalid args");
  }
  auto kres = exec.modules->get_kernel(kOptModuleName, "lm_head_hi4_bound_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t gs_shift = group_size_to_shift(ArcjetDType::W8_XE, W.group_size);
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, W.hi4_p1_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.p2_scales_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.row_res_l2_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_norm);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, z_hi_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, z_lb_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, z_ub_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gs_shift);
  if (!r.ok()) return r;
  const uint32_t nb_cnt = (W.rows + 7u) >> 3;
  constexpr uint32_t kLx = 64u;
  const uint32_t gx = (nb_cnt * 8u + kLx - 1u) / kLx;
  return detail::launch_1d(exec, k, gx, kLx);
#endif
}

Result<void> lm_head_hi4_max_lb(const XeExecContext& exec,
                                const float* z_lb_dev,
                                uint32_t V,
                                float* part_max_dev,
                                float* z_cutoff_out_dev) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)z_lb_dev; (void)V; (void)part_max_dev; (void)z_cutoff_out_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !z_lb_dev || !part_max_dev || !z_cutoff_out_dev || V == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "lm_head_hi4_max_lb: invalid args");
  }
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  const uint32_t num_groups = std::min<uint32_t>(128u, std::max<uint32_t>(1u, (V + 255u) / 256u));
  {
    auto k1_res = exec.modules->get_kernel(kOptModuleName, "lm_head_hi4_max_lb_stage1");
    if (!k1_res.ok()) return Result<void>::Err(k1_res.error(), k1_res.message());
    ze_kernel_handle_t k1 = k1_res.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k1, a++, z_lb_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k1, a++, V);
    if (!r.ok()) return r;
    r = detail::set_arg(k1, a++, part_max_dev);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k1, num_groups, 256u);
    if (!r.ok()) return r;
  }
  {
    auto k2_res = exec.modules->get_kernel(kOptModuleName, "lm_head_hi4_max_lb_stage2");
    if (!k2_res.ok()) return Result<void>::Err(k2_res.error(), k2_res.message());
    ze_kernel_handle_t k2 = k2_res.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k2, a++, part_max_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k2, a++, num_groups);
    if (!r.ok()) return r;
    r = detail::set_arg(k2, a++, z_cutoff_out_dev);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k2, 1u, 128u);
  }
#endif
}

Result<void> lm_head_lo4_refine(const XeExecContext& exec,
                                const Hi4Lo4MatrixView& W,
                                const float* x_dev,
                                const float* z_hi_dev,
                                const float* z_ub_dev,
                                float z_cutoff,
                                float* logits_out_dev) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)x_dev; (void)z_hi_dev; (void)z_ub_dev; (void)z_cutoff;
  (void)logits_out_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !W.lo4_p1_dev || !W.p2_scales_dev || !x_dev || !z_hi_dev || !z_ub_dev ||
      !logits_out_dev || W.rows == 0u || W.cols == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "lm_head_lo4_refine: invalid args");
  }
  auto kres = exec.modules->get_kernel(kOptModuleName, "lm_head_lo4_refine_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t gs_shift = group_size_to_shift(ArcjetDType::W8_XE, W.group_size);
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, W.lo4_p1_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.p2_scales_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, z_hi_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, z_ub_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, z_cutoff);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, logits_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gs_shift);
  if (!r.ok()) return r;
  const uint32_t nb_cnt = (W.rows + 7u) >> 3;
  constexpr uint32_t kLx = 64u;
  const uint32_t gx = (nb_cnt * 8u + kLx - 1u) / kLx;
  return detail::launch_1d(exec, k, gx, kLx);
#endif
}

DraftHeadFastPlan choose_draft_head_w4_plan(uint32_t N, uint32_t K) noexcept {
  DraftHeadFastPlan plan{};
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t full_kb32 = K >> 5;
  plan.use_slm_x = (K > 0u && K <= 4096u);
  if (full_kb32 >= 8u) {
    plan.k_par = 4u;
    plan.nb_per_wg = 4u;  // 16 SGs/WG = 128 threads, 4 contiguous 4KB pages/WG!
  } else if (full_kb32 >= 4u) {
    plan.k_par = 2u;
    plan.nb_per_wg = 4u;  // 8 SGs/WG = 64 threads
  } else {
    plan.k_par = 1u;
    plan.nb_per_wg = 8u;  // 8 SGs/WG = 64 threads
  }
  plan.local_x = plan.nb_per_wg * plan.k_par * 8u;
  plan.groups_x = (nb_cnt > 0u) ? ((nb_cnt + plan.nb_per_wg - 1u) / plan.nb_per_wg) : 0u;
  return plan;
}

Result<void> draft_head_w4_fast_f32(const XeExecContext& exec,
                                    const QuantMatrixView& W_draft,
                                    const float* x_dev,
                                    float* y_dev,
                                    float alpha,
                                    float beta) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_draft; (void)x_dev; (void)y_dev; (void)alpha; (void)beta;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !W_draft.data || !x_dev || !y_dev ||
      W_draft.dtype != ArcjetDType::W4_XE || W_draft.expert_stride_bytes != 0u ||
      W_draft.rows == 0u || W_draft.cols == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "draft_head_w4_fast_f32: invalid arguments");
  }
  auto kres = exec.modules->get_kernel(kOptModuleName, "gemv_sg8_w4_xe_draft_fast");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  const DraftHeadFastPlan plan = choose_draft_head_w4_plan(W_draft.rows, W_draft.cols);
  const uint32_t gs_shift = group_size_to_shift(W_draft.dtype, W_draft.group_size);
  const uint32_t hz = quant_w4_zp_mode(W_draft);
  const uint32_t use_slm = plan.use_slm_x ? 1u : 0u;

  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, W_draft.data);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, y_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_draft.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_draft.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gs_shift);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hz);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, plan.k_par);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, plan.nb_per_wg);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, use_slm);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, alpha);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta);
  if (!r.ok()) return r;

  return detail::launch_1d(exec, k, plan.groups_x, plan.local_x);
#endif
}

Result<void> draft_head_bonus_w8_f32(const XeExecContext& exec,
                                     const QuantMatrixView& W_full_w8,
                                     const float* x_dev,
                                     const uint32_t* bonus_token_ids_dev,
                                     uint32_t num_bonus,
                                     float* y_bonus_dev,
                                     float alpha,
                                     float beta) {
  if (num_bonus == 0u) return Result<void>::Ok();
  if (num_bonus > kScreenedMaxBonusTokens) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "draft_head_bonus_w8_f32: num_bonus exceeds 512");
  }
  if (W_full_w8.dtype == ArcjetDType::W8_XE && W_full_w8.group_size != 0u &&
      W_full_w8.group_size != 32u && W_full_w8.group_size != 128u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "draft_head_bonus_w8_f32: W8_XE group_size must be 32 or 128");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_full_w8; (void)x_dev; (void)bonus_token_ids_dev;
  (void)y_bonus_dev; (void)alpha; (void)beta;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !W_full_w8.data || !x_dev || !bonus_token_ids_dev || !y_bonus_dev ||
      (W_full_w8.dtype != ArcjetDType::W8_XE && W_full_w8.dtype != ArcjetDType::Q8_0_XE) ||
      W_full_w8.rows == 0u || W_full_w8.cols == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "draft_head_bonus_w8_f32: invalid arguments");
  }
  auto kres = exec.modules->get_kernel(kOptModuleName, "gemv_w8_xe_gather_bonus_rows");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  const uint32_t gs_shift = group_size_to_shift(W_full_w8.dtype, W_full_w8.group_size);
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, W_full_w8.data);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, bonus_token_ids_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, y_bonus_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_full_w8.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_full_w8.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gs_shift);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_bonus);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, alpha);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta);
  if (!r.ok()) return r;

  constexpr uint32_t kLocalX = 64u;  // 8 SGs/WG
  const uint32_t gx = (num_bonus + 7u) >> 3;
  return detail::launch_1d(exec, k, gx, kLocalX);
#endif
}

Result<void> draft_head_with_bonus_f32(const XeExecContext& exec,
                                       const QuantMatrixView& W_draft,
                                       const QuantMatrixView& W_full_w8,
                                       const float* x_dev,
                                       const uint32_t* bonus_token_ids_dev,
                                       uint32_t num_bonus,
                                       float* y_out_dev,
                                       float alpha,
                                       float beta) {
  if (num_bonus > kScreenedMaxBonusTokens) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "draft_head_with_bonus_f32: num_bonus exceeds 512");
  }
  if (num_bonus == 0u) {
    return draft_head_w4_fast_f32(exec, W_draft, x_dev, y_out_dev, alpha, beta);
  }
  if (W_draft.cols != W_full_w8.cols) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "draft_head_with_bonus_f32: K dimension mismatch");
  }
  // CODING_STANDARDS §2.3: internal multi-stage launches MUST force auto_barrier = true
  // on intermediate stages and honor caller's exec.auto_barrier ONLY on the final launch.
  XeExecContext first_exec = exec;
  first_exec.auto_barrier = true;
  auto r = draft_head_w4_fast_f32(first_exec, W_draft, x_dev, y_out_dev, alpha, beta);
  if (!r.ok()) return r;
  return draft_head_bonus_w8_f32(exec, W_full_w8, x_dev, bonus_token_ids_dev, num_bonus,
                                 y_out_dev + W_draft.rows, alpha, beta);
}

}  // namespace arcjet::xe::gemv
