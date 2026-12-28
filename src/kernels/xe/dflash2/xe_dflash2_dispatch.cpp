#include "xe_dflash2_dispatch.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>

#include "xe_launch_util.h"

namespace arcjet::xe::dflash2 {

namespace {

std::atomic<const HostExecutor*> g_host_exec{nullptr};

#ifdef ARCJET_ENABLE_GPU
constexpr const char* kModDflash2 = "dflash2_ops";

Result<void> launch_3d(const XeExecContext& exec,
                       ze_kernel_handle_t kern,
                       uint32_t gx,
                       uint32_t gy,
                       uint32_t gz,
                       uint32_t lx,
                       uint32_t ly = 1u,
                       uint32_t lz = 1u) {
  ze_command_list_handle_t cl = detail::get_cmd_list(exec);
  if (!cl) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "dflash2: null Level Zero command list");
  }
  ze_result_t rc = zeKernelSetGroupSize(kern, lx, ly, lz);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "dflash2: zeKernelSetGroupSize failed");
  }
  ze_group_count_t gc{gx, gy, gz};
  rc = zeCommandListAppendLaunchKernel(cl, kern, &gc, nullptr, 0, nullptr);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "dflash2: zeCommandListAppendLaunchKernel failed");
  }
  if (exec.auto_barrier) {
    rc = zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
    if (rc != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "dflash2: zeCommandListAppendBarrier failed");
    }
  }
  return Result<void>::Ok();
}
#endif

inline uint32_t eff_group_size(ArcjetDType dtype, uint16_t gs) noexcept {
  if (dtype == ArcjetDType::Q8_0_XE) return 32u;
  return (gs == 0u) ? 32u : static_cast<uint32_t>(gs);
}

inline uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
  return ((v + a - 1u) / a) * a;
}

inline bool use_host_exec(const XeExecContext& exec) noexcept {
  return exec.ctx == nullptr;
}

}  // namespace

void set_host_executor(const HostExecutor* executor) noexcept {
  g_host_exec.store(executor, std::memory_order_release);
}

const HostExecutor* get_host_executor() noexcept {
  return g_host_exec.load(std::memory_order_acquire);
}

uint32_t choose_rmsnorm_local_x(uint32_t dim) noexcept {
  if (dim == 0u) return 8u;
  const uint32_t sgs = std::clamp<uint32_t>((dim + 7u) / 8u, 1u, 8u);
  return sgs * 8u;
}

uint32_t choose_topk_groups(uint32_t vocab_size) noexcept {
  if (vocab_size <= 256u) return 1u;
  const uint32_t g = (vocab_size + 4095u) / 4096u;
  return std::clamp<uint32_t>(g, 1u, kMaxTopKGroups);
}

uint32_t gemm_k_pad(ArcjetDType dtype, uint32_t K, uint16_t group_size) noexcept {
  switch (dtype) {
    case ArcjetDType::FP32:
      return K;
    case ArcjetDType::FP16_XE:
      return align_up_u32(K, 16u);
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE:
    case ArcjetDType::W4_XE: {
      const uint32_t gs = eff_group_size(dtype, group_size);
      return align_up_u32(K, std::max<uint32_t>(32u, gs));
    }
    default:
      return K;
  }
}

uint32_t choose_gemm_split_k(ArcjetDType dtype,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K_pad,
                             uint32_t max_splitk_floats) noexcept {
  if (dtype == ArcjetDType::FP32 || M == 0u || N == 0u) return 1u;
  const uint32_t k_blocks = (dtype == ArcjetDType::FP16_XE) ? (K_pad >> 4) : (K_pad >> 5);
  if (k_blocks < 4u) return 1u;
  const uint32_t m_tiles = (M + 7u) >> 3;
  const uint32_t n_tiles = (N + 31u) >> 5;
  const uint32_t base_wgs = m_tiles * n_tiles;
  // Target >= 64 WGs (256 SGs) to saturate Arrow Lake 8 Xe-cores without starving occupancy.
  uint32_t split_k = 1u;
  if (base_wgs < 64u) {
    split_k = std::min<uint32_t>(8u, (64u + base_wgs - 1u) / base_wgs);
  }
  split_k = std::min<uint32_t>(split_k, k_blocks / 2u);
  if (split_k <= 1u) return 1u;
  const uint64_t per_split = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
  if (per_split == 0ULL || max_splitk_floats == 0u) return 1u;
  const uint64_t cap = static_cast<uint64_t>(max_splitk_floats) / per_split;
  if (cap < 2ULL) return 1u;
  return static_cast<uint32_t>(std::min<uint64_t>(split_k, cap));
}

Result<void> init(const XeExecContext& exec) {
  if (use_host_exec(exec)) {
    return (get_host_executor() != nullptr)
               ? Result<void>::Ok()
               : Result<void>::Err(ErrorCode::UNSUPPORTED,
                                   "dflash2: no GPU context and no host executor registered");
  }
#ifdef ARCJET_ENABLE_GPU
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "dflash2: null ZeModuleCache");
  }
  return exec.modules->load_module(kModDflash2);
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU backend not enabled in build");
#endif
}

Result<void> concat_taps_f32(const XeExecContext& exec,
                             const float* const taps[5],
                             float* out_dev,
                             uint32_t rows,
                             uint32_t hidden_size) {
  if (rows == 0u || hidden_size == 0u) return Result<void>::Ok();
  if (!taps || !out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "dflash2::concat_taps_f32: null arg");
  }
  for (uint32_t s = 0u; s < 5u; ++s) {
    if (taps[s] == nullptr) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "dflash2::concat_taps_f32: null tap");
    }
  }
  if (use_host_exec(exec)) {
    const auto* h = get_host_executor();
    if (!h || !h->concat_taps_f32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host concat_taps_f32 unavailable");
    }
    h->concat_taps_f32(taps[0], taps[1], taps[2], taps[3], taps[4], out_dev, rows, hidden_size);
    return Result<void>::Ok();
  }
#ifdef ARCJET_ENABLE_GPU
  auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_concat_taps_f32");
  if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
  ze_kernel_handle_t k = kr.value();
  for (uint32_t s = 0u; s < 5u; ++s) {
    auto r = detail::set_arg(k, s, taps[s]);
    if (!r.ok()) return r;
  }
  auto r = detail::set_arg(k, 5u, out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 6u, rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 7u, hidden_size);
  if (!r.ok()) return r;
  const uint32_t lx = 64u;
  const uint32_t gx = (hidden_size + lx - 1u) / lx;
  return detail::launch_1d(exec, k, gx, lx, rows, 1u);
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
}

Result<void> gather_block_embed_f32(const XeExecContext& exec,
                                    const float* embed_table_dev,
                                    float* out_hidden_dev,
                                    uint32_t anchor_token,
                                    uint32_t mask_token,
                                    uint32_t block_rows,
                                    uint32_t hidden_size) {
  if (block_rows == 0u || hidden_size == 0u) return Result<void>::Ok();
  if (!embed_table_dev || !out_hidden_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dflash2::gather_block_embed_f32: null arg");
  }
  if (use_host_exec(exec)) {
    const auto* h = get_host_executor();
    if (!h || !h->gather_block_embed_f32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "dflash2: host gather_block_embed_f32 unavailable");
    }
    h->gather_block_embed_f32(embed_table_dev, out_hidden_dev, anchor_token, mask_token,
                              block_rows, hidden_size);
    return Result<void>::Ok();
  }
#ifdef ARCJET_ENABLE_GPU
  auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_gather_block_embed_f32");
  if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
  ze_kernel_handle_t k = kr.value();
  auto r = detail::set_arg(k, 0u, embed_table_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 1u, out_hidden_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 2u, anchor_token);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 3u, mask_token);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 4u, block_rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 5u, hidden_size);
  if (!r.ok()) return r;
  const uint32_t lx = 64u;
  const uint32_t gx = (hidden_size + lx - 1u) / lx;
  return detail::launch_1d(exec, k, gx, lx, block_rows, 1u);
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
}

Result<void> append_copy(const XeExecContext& exec,
                         void* dst,
                         const void* src,
                         size_t bytes) {
  if (bytes == 0u) return Result<void>::Ok();
  if (!dst || !src) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "dflash2::append_copy: null ptr");
  }
  if (use_host_exec(exec)) {
    std::memcpy(dst, src, bytes);
    return Result<void>::Ok();
  }
#ifdef ARCJET_ENABLE_GPU
  ze_command_list_handle_t cl = detail::get_cmd_list(exec);
  if (!cl) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "dflash2::append_copy: null command list");
  }
  ze_result_t rc = zeCommandListAppendMemoryCopy(cl, dst, src, bytes, nullptr, 0, nullptr);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             "dflash2::append_copy: zeCommandListAppendMemoryCopy failed");
  }
  if (exec.auto_barrier) {
    rc = zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
    if (rc != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(ErrorCode::GPU_ERROR,
                               "dflash2::append_copy: zeCommandListAppendBarrier failed");
    }
  }
  return Result<void>::Ok();
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
}

Result<void> prep_a_f32_to_f16(const XeExecContext& exec,
                               const float* A_dev,
                               uint32_t* A_f16_dev,
                               uint32_t M,
                               uint32_t K,
                               uint32_t K_pad) {
  if (M == 0u || K == 0u) return Result<void>::Ok();
  if (!A_dev || !A_f16_dev || K_pad < K || (K_pad & 1u) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "dflash2::prep_a_f32_to_f16: bad args");
  }
  if (use_host_exec(exec)) {
    const auto* h = get_host_executor();
    if (!h || !h->prep_a_f32_to_f16) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host prep_a_f32_to_f16 unavailable");
    }
    h->prep_a_f32_to_f16(A_dev, A_f16_dev, M, K, K_pad);
    return Result<void>::Ok();
  }
#ifdef ARCJET_ENABLE_GPU
  auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_prep_a_f32_to_f16");
  if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
  ze_kernel_handle_t k = kr.value();
  auto r = detail::set_arg(k, 0u, A_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 1u, A_f16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 2u, M);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 3u, K);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 4u, K_pad);
  if (!r.ok()) return r;
  const uint32_t k_pad2 = K_pad >> 1;
  const uint32_t lx = 64u;
  const uint32_t gx = (k_pad2 + lx - 1u) / lx;
  return detail::launch_1d(exec, k, gx, lx, M, 1u);
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
}

Result<void> gemm_f16_in(const XeExecContext& exec,
                         const QuantMatrixView& W,
                         const float* A_f32_dev,
                         const uint32_t* A_f16_dev,
                         uint32_t K_pad_ready,
                         float* C_dev,
                         uint32_t M,
                         float* splitk_partial_dev,
                         uint32_t max_splitk_floats) {
  if (M == 0u || W.rows == 0u || W.cols == 0u) return Result<void>::Ok();
  if (!W.data || !C_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "dflash2::gemm_f16_in: null W or C");
  }

  const uint32_t N = W.rows;
  const uint32_t K = W.cols;
  if (W.dtype == ArcjetDType::FP32) {
    if (!A_f32_dev) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "dflash2::gemm_f16_in: null A_f32");
    }
    if (use_host_exec(exec)) {
      const auto* h = get_host_executor();
      if (!h || !h->gemm_fp32) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host gemm_fp32 unavailable");
      }
      h->gemm_fp32(static_cast<const float*>(W.data), A_f32_dev, C_dev, M, N, K);
      return Result<void>::Ok();
    }
#ifdef ARCJET_ENABLE_GPU
    auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_gemm_fp32");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    auto r = detail::set_arg(k, 0u, W.data);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 1u, A_f32_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 2u, C_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 3u, M);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 4u, N);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 5u, K);
    if (!r.ok()) return r;
    const uint32_t lx = 64u;
    const uint32_t gx = (N + lx - 1u) / lx;
    return detail::launch_1d(exec, k, gx, lx, M, 1u);
#else
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
  }

  if (!A_f16_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "dflash2::gemm_f16_in: null A_f16");
  }
  const uint32_t req_k_pad = gemm_k_pad(W.dtype, K, W.group_size);
  if (K_pad_ready != req_k_pad) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "dflash2::gemm_f16_in: K_pad mismatch");
  }

  const uint32_t split_k =
      (splitk_partial_dev != nullptr)
          ? choose_gemm_split_k(W.dtype, M, N, req_k_pad, max_splitk_floats)
          : 1u;
  float* stage_out = (split_k > 1u) ? splitk_partial_dev : C_dev;

  if (use_host_exec(exec)) {
    const auto* h = get_host_executor();
    if (!h) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host executor unavailable");
    }
    if (W.dtype == ArcjetDType::W4_XE) {
      if (!h->gemm_w4_xe_xmx) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host gemm_w4 unavailable");
      }
      h->gemm_w4_xe_xmx(static_cast<const uint8_t*>(W.data), A_f16_dev, stage_out, M, N, req_k_pad,
                        eff_group_size(W.dtype, W.group_size), W.has_zero_point ? 1u : 0u,
                        split_k);
    } else if (W.dtype == ArcjetDType::W8_XE || W.dtype == ArcjetDType::Q8_0_XE) {
      if (!h->gemm_w8_xe_xmx) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host gemm_w8 unavailable");
      }
      h->gemm_w8_xe_xmx(static_cast<const uint8_t*>(W.data), A_f16_dev, stage_out, M, N, req_k_pad,
                        eff_group_size(W.dtype, W.group_size), split_k);
    } else if (W.dtype == ArcjetDType::FP16_XE) {
      if (!h->gemm_fp16_xe_xmx) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host gemm_fp16 unavailable");
      }
      h->gemm_fp16_xe_xmx(static_cast<const uint32_t*>(W.data), A_f16_dev, stage_out, M, N,
                          req_k_pad, split_k);
    } else {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2::gemm_f16_in: unsupported dtype");
    }
    if (split_k > 1u) {
      if (!h->splitk_reduce) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host splitk_reduce unavailable");
      }
      h->splitk_reduce(splitk_partial_dev, C_dev, M * N, split_k);
    }
    return Result<void>::Ok();
  }

#ifdef ARCJET_ENABLE_GPU
  // CODING_STANDARDS.md §2.3: internal intermediate stage MUST force auto_barrier = true.
  XeExecContext stage_exec = exec;
  if (split_k > 1u) stage_exec.auto_barrier = true;

  const uint32_t gx = (M + 7u) >> 3;
  const uint32_t gy = (N + 31u) >> 5;
  const uint32_t lx = 32u;  // 4 SGs * SG=8

  if (W.dtype == ArcjetDType::W4_XE) {
    auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_gemm_w4_xe_xmx");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    const uint32_t gs = eff_group_size(W.dtype, W.group_size);
    const uint32_t has_zp = W.has_zero_point ? 1u : 0u;
    auto r = detail::set_arg(k, 0u, W.data);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 1u, A_f16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 2u, stage_out);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 3u, M);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 4u, N);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 5u, req_k_pad);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 6u, gs);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 7u, has_zp);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 8u, split_k);
    if (!r.ok()) return r;
    r = launch_3d(stage_exec, k, gx, gy, split_k, lx);
    if (!r.ok()) return r;
  } else if (W.dtype == ArcjetDType::W8_XE || W.dtype == ArcjetDType::Q8_0_XE) {
    auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_gemm_w8_xe_xmx");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    const uint32_t gs = eff_group_size(W.dtype, W.group_size);
    auto r = detail::set_arg(k, 0u, W.data);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 1u, A_f16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 2u, stage_out);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 3u, M);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 4u, N);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 5u, req_k_pad);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 6u, gs);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 7u, split_k);
    if (!r.ok()) return r;
    r = launch_3d(stage_exec, k, gx, gy, split_k, lx);
    if (!r.ok()) return r;
  } else if (W.dtype == ArcjetDType::FP16_XE) {
    auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_gemm_fp16_xe_xmx");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    auto r = detail::set_arg(k, 0u, W.data);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 1u, A_f16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 2u, stage_out);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 3u, M);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 4u, N);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 5u, req_k_pad);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 6u, split_k);
    if (!r.ok()) return r;
    r = launch_3d(stage_exec, k, gx, gy, split_k, lx);
    if (!r.ok()) return r;
  } else {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2::gemm_f16_in: unsupported dtype");
  }

  if (split_k > 1u) {
    auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_splitk_reduce");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    const uint32_t count = M * N;
    auto r = detail::set_arg(k, 0u, splitk_partial_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 1u, C_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 2u, count);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 3u, split_k);
    if (!r.ok()) return r;
    const uint32_t rlx = 64u;
    const uint32_t rgx = (count + rlx - 1u) / rlx;
    return detail::launch_1d(exec, k, rgx, rlx);
  }
  return Result<void>::Ok();
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
}

Result<void> gemm_f32(const XeExecContext& exec,
                      const QuantMatrixView& W,
                      const float* A_dev,
                      float* C_dev,
                      uint32_t M,
                      uint32_t* a_f16_scratch_dev,
                      float* splitk_partial_dev,
                      uint32_t max_splitk_floats) {
  if (M == 0u || W.rows == 0u || W.cols == 0u) return Result<void>::Ok();
  if (W.dtype == ArcjetDType::FP32) {
    return gemm_f16_in(exec, W, A_dev, nullptr, W.cols, C_dev, M, splitk_partial_dev,
                       max_splitk_floats);
  }
  const uint32_t k_pad = gemm_k_pad(W.dtype, W.cols, W.group_size);
  XeExecContext prep_exec = exec;
  prep_exec.auto_barrier = true;
  auto r = prep_a_f32_to_f16(prep_exec, A_dev, a_f16_scratch_dev, M, W.cols, k_pad);
  if (!r.ok()) return r;
  return gemm_f16_in(exec, W, A_dev, a_f16_scratch_dev, k_pad, C_dev, M, splitk_partial_dev,
                     max_splitk_floats);
}

Result<void> swiglu_mul_f32(const XeExecContext& exec,
                            const float* gate_dev,
                            const float* up_dev,
                            float* out_dev,
                            uint32_t count) {
  if (count == 0u) return Result<void>::Ok();
  if (!gate_dev || !up_dev || !out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "dflash2::swiglu_mul_f32: null arg");
  }
  if (use_host_exec(exec)) {
    const auto* h = get_host_executor();
    if (!h || !h->swiglu_mul_f32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host swiglu_mul unavailable");
    }
    h->swiglu_mul_f32(gate_dev, up_dev, out_dev, count);
    return Result<void>::Ok();
  }
#ifdef ARCJET_ENABLE_GPU
  auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_swiglu_mul_f32");
  if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
  ze_kernel_handle_t k = kr.value();
  auto r = detail::set_arg(k, 0u, gate_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 1u, up_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 2u, out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 3u, count);
  if (!r.ok()) return r;
  const uint32_t lx = 64u;
  const uint32_t gx = (count + lx - 1u) / lx;
  return detail::launch_1d(exec, k, gx, lx);
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
}

Result<void> gemm_swiglu_f32(const XeExecContext& exec,
                             const QuantMatrixView& W_gate,
                             const QuantMatrixView& W_up,
                             const float* A_f32_dev,
                             uint32_t* a_f16_scratch_dev,
                             bool a_f16_ready,
                             uint32_t K_pad_ready,
                             float* gate_scratch_dev,
                             float* up_scratch_dev,
                             float* splitk_partial_dev,
                             uint32_t max_splitk_floats,
                             float* out_dev,
                             uint32_t M) {
  if (M == 0u || W_gate.rows == 0u || W_gate.cols == 0u) return Result<void>::Ok();
  if (W_gate.rows != W_up.rows || W_gate.cols != W_up.cols) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dflash2::gemm_swiglu_f32: gate/up shape mismatch");
  }

  const bool can_fuse_w4 =
      (W_gate.dtype == ArcjetDType::W4_XE && W_up.dtype == ArcjetDType::W4_XE &&
       eff_group_size(W_gate.dtype, W_gate.group_size) ==
           eff_group_size(W_up.dtype, W_up.group_size) &&
       W_gate.has_zero_point == W_up.has_zero_point);

  if (can_fuse_w4) {
    const uint32_t k_pad = gemm_k_pad(W_gate.dtype, W_gate.cols, W_gate.group_size);
    if (!a_f16_ready || K_pad_ready != k_pad) {
      XeExecContext prep_exec = exec;
      prep_exec.auto_barrier = true;
      auto r = prep_a_f32_to_f16(prep_exec, A_f32_dev, a_f16_scratch_dev, M, W_gate.cols, k_pad);
      if (!r.ok()) return r;
    }
    const uint32_t gs = eff_group_size(W_gate.dtype, W_gate.group_size);
    const uint32_t has_zp = W_gate.has_zero_point ? 1u : 0u;
    if (use_host_exec(exec)) {
      const auto* h = get_host_executor();
      if (!h || !h->gemm_swiglu_w4_xe_xmx) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED,
                                 "dflash2: host gemm_swiglu_w4 unavailable");
      }
      h->gemm_swiglu_w4_xe_xmx(static_cast<const uint8_t*>(W_gate.data),
                               static_cast<const uint8_t*>(W_up.data), a_f16_scratch_dev, out_dev,
                               M, W_gate.rows, k_pad, gs, has_zp);
      return Result<void>::Ok();
    }
#ifdef ARCJET_ENABLE_GPU
    auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_gemm_swiglu_w4_xe_xmx");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    auto r = detail::set_arg(k, 0u, W_gate.data);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 1u, W_up.data);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 2u, a_f16_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 3u, out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 4u, M);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 5u, W_gate.rows);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 6u, k_pad);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 7u, gs);
    if (!r.ok()) return r;
    r = detail::set_arg(k, 8u, has_zp);
    if (!r.ok()) return r;
    const uint32_t gx = (M + 7u) >> 3;
    const uint32_t gy = (W_gate.rows + 31u) >> 5;
    return launch_3d(exec, k, gx, gy, 1u, 32u);
#else
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
  }

  // Generic path for W8_XE / FP16_XE / FP32: prepare A_f16 once if quantized, run gate + up + swiglu.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  uint32_t k_pad_gate = gemm_k_pad(W_gate.dtype, W_gate.cols, W_gate.group_size);
  if (W_gate.dtype != ArcjetDType::FP32 && (!a_f16_ready || K_pad_ready != k_pad_gate)) {
    auto r = prep_a_f32_to_f16(internal_exec, A_f32_dev, a_f16_scratch_dev, M, W_gate.cols,
                               k_pad_gate);
    if (!r.ok()) return r;
    a_f16_ready = true;
    K_pad_ready = k_pad_gate;
  }
  auto r = gemm_f16_in(internal_exec, W_gate, A_f32_dev, a_f16_scratch_dev, K_pad_ready,
                       gate_scratch_dev, M, splitk_partial_dev, max_splitk_floats);
  if (!r.ok()) return r;

  uint32_t k_pad_up = gemm_k_pad(W_up.dtype, W_up.cols, W_up.group_size);
  if (W_up.dtype != ArcjetDType::FP32 && (!a_f16_ready || K_pad_ready != k_pad_up)) {
    r = prep_a_f32_to_f16(internal_exec, A_f32_dev, a_f16_scratch_dev, M, W_up.cols, k_pad_up);
    if (!r.ok()) return r;
    K_pad_ready = k_pad_up;
  }
  r = gemm_f16_in(internal_exec, W_up, A_f32_dev, a_f16_scratch_dev, K_pad_ready, up_scratch_dev, M,
                  splitk_partial_dev, max_splitk_floats);
  if (!r.ok()) return r;

  return swiglu_mul_f32(exec, gate_scratch_dev, up_scratch_dev, out_dev, M * W_gate.rows);
}

Result<void> rmsnorm_f32(const XeExecContext& exec,
                         const float* x_dev,
                         const float* weight_dev,
                         float* out_dev,
                         uint32_t rows,
                         uint32_t dim,
                         float eps) {
  if (rows == 0u || dim == 0u) return Result<void>::Ok();
  if (!x_dev || !weight_dev || !out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "dflash2::rmsnorm_f32: null arg");
  }
  const uint32_t lx = choose_rmsnorm_local_x(dim);
  if (use_host_exec(exec)) {
    const auto* h = get_host_executor();
    if (!h || !h->rmsnorm_f32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host rmsnorm_f32 unavailable");
    }
    h->rmsnorm_f32(x_dev, weight_dev, out_dev, rows, dim, eps, lx);
    return Result<void>::Ok();
  }
#ifdef ARCJET_ENABLE_GPU
  auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_rmsnorm_f32");
  if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
  ze_kernel_handle_t k = kr.value();
  auto r = detail::set_arg(k, 0u, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 1u, weight_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 2u, out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 3u, rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 4u, dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 5u, eps);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, rows, lx);
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
}

Result<void> qk_norm_rope_neox_f32(const XeExecContext& exec,
                                   const float* in_dev,
                                   const float* norm_w_dev,
                                   const float* inv_freq_dev,
                                   const uint32_t* positions_dev,
                                   float* out_dev,
                                   uint32_t rows,
                                   uint32_t num_heads,
                                   uint32_t head_dim,
                                   uint32_t base_position,
                                   float eps) {
  if (rows == 0u || num_heads == 0u) return Result<void>::Ok();
  if (!in_dev || !norm_w_dev || !inv_freq_dev || !out_dev || head_dim < 2u ||
      (head_dim & 1u) != 0u || head_dim > kMaxHeadDim) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dflash2::qk_norm_rope_neox_f32: invalid args");
  }
  const uint32_t use_pos = (positions_dev != nullptr) ? 1u : 0u;
  if (use_host_exec(exec)) {
    const auto* h = get_host_executor();
    if (!h || !h->qk_norm_rope_neox_f32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "dflash2: host qk_norm_rope_neox_f32 unavailable");
    }
    h->qk_norm_rope_neox_f32(in_dev, norm_w_dev, inv_freq_dev, positions_dev, out_dev, rows,
                             num_heads, head_dim, base_position, use_pos, eps);
    return Result<void>::Ok();
  }
#ifdef ARCJET_ENABLE_GPU
  auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_qk_norm_rope_neox_f32");
  if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
  ze_kernel_handle_t k = kr.value();
  auto r = detail::set_arg(k, 0u, in_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 1u, norm_w_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 2u, inv_freq_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 3u, positions_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 4u, out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 5u, rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 6u, num_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 7u, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 8u, base_position);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 9u, use_pos);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 10u, eps);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, num_heads, 8u, rows, 1u);
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
}

Result<void> kv_ring_append_f16(const XeExecContext& exec,
                                const float* k_raw_dev,
                                const float* v_raw_dev,
                                const float* k_norm_w_dev,
                                const float* inv_freq_dev,
                                const uint32_t* positions_dev,
                                uint16_t* k_ring_dev,
                                uint16_t* v_ring_dev,
                                uint32_t* ring_pos_dev,
                                uint32_t rows,
                                uint32_t num_kv_heads,
                                uint32_t head_dim,
                                uint32_t ring_next,
                                uint32_t ring_capacity,
                                uint32_t base_position,
                                bool write_ring_pos,
                                float eps) {
  if (rows == 0u || num_kv_heads == 0u) return Result<void>::Ok();
  // CODING_STANDARDS.md §3.6: launching rows > ring_capacity WGs would alias slots across WGs!
  if (rows > ring_capacity) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dflash2::kv_ring_append_f16: rows exceeds ring_capacity");
  }
  if (!k_raw_dev || !v_raw_dev || !k_norm_w_dev || !inv_freq_dev || !k_ring_dev || !v_ring_dev ||
      (write_ring_pos && !ring_pos_dev) || ring_capacity == 0u || head_dim < 2u ||
      (head_dim & 1u) != 0u || head_dim > kMaxHeadDim) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dflash2::kv_ring_append_f16: invalid args");
  }
  const uint32_t use_pos = (positions_dev != nullptr) ? 1u : 0u;
  const uint32_t wr_pos = write_ring_pos ? 1u : 0u;
  if (use_host_exec(exec)) {
    const auto* h = get_host_executor();
    if (!h || !h->kv_ring_append_f16) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "dflash2: host kv_ring_append_f16 unavailable");
    }
    h->kv_ring_append_f16(k_raw_dev, v_raw_dev, k_norm_w_dev, inv_freq_dev, positions_dev,
                          k_ring_dev, v_ring_dev, ring_pos_dev, rows, num_kv_heads, head_dim,
                          ring_next, ring_capacity, base_position, use_pos, wr_pos, eps);
    return Result<void>::Ok();
  }
#ifdef ARCJET_ENABLE_GPU
  auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_kv_ring_append_f16");
  if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
  ze_kernel_handle_t k = kr.value();
  auto r = detail::set_arg(k, 0u, k_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 1u, v_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 2u, k_norm_w_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 3u, inv_freq_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 4u, positions_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 5u, k_ring_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 6u, v_ring_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 7u, ring_pos_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 8u, rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 9u, num_kv_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 10u, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 11u, ring_next);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 12u, ring_capacity);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 13u, base_position);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 14u, use_pos);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 15u, wr_pos);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 16u, eps);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, num_kv_heads, 8u, rows, 1u);
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
}

Result<void> grouped_conv_f32(const XeExecContext& exec,
                              const float* x_dev,
                              const float* base_kernel_dev,
                              const float* deltas_dev,
                              const float* residual_dev,
                              float* out_dev,
                              uint32_t rows,
                              uint32_t hidden_size,
                              uint32_t conv_kernel,
                              uint32_t group_size,
                              uint32_t side) {
  if (rows == 0u || hidden_size == 0u) return Result<void>::Ok();
  if (!x_dev || !base_kernel_dev || !deltas_dev || !out_dev || conv_kernel == 0u ||
      group_size == 0u || (hidden_size % group_size) != 0u || side > 1u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dflash2::grouped_conv_f32: invalid args");
  }
  const uint32_t add_res = (residual_dev != nullptr) ? 1u : 0u;
  if (use_host_exec(exec)) {
    const auto* h = get_host_executor();
    if (!h || !h->grouped_conv_f32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host grouped_conv_f32 unavailable");
    }
    h->grouped_conv_f32(x_dev, base_kernel_dev, deltas_dev, residual_dev, out_dev, rows,
                        hidden_size, conv_kernel, group_size, side, add_res);
    return Result<void>::Ok();
  }
#ifdef ARCJET_ENABLE_GPU
  auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_grouped_conv_f32");
  if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
  ze_kernel_handle_t k = kr.value();
  auto r = detail::set_arg(k, 0u, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 1u, base_kernel_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 2u, deltas_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 3u, residual_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 4u, out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 5u, rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 6u, hidden_size);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 7u, conv_kernel);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 8u, group_size);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 9u, side);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 10u, add_res);
  if (!r.ok()) return r;
  const uint32_t lx = 64u;
  const uint32_t gx = (hidden_size + lx - 1u) / lx;
  return detail::launch_1d(exec, k, gx, lx, rows, 1u);
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
}

Result<void> block_gqa_f32(const XeExecContext& exec,
                           const float* q_rope_dev,
                           const uint16_t* k_ring_dev,
                           const uint16_t* v_ring_dev,
                           const uint32_t* ring_pos_dev,
                           const float* k_blk_rope_dev,
                           const float* v_blk_dev,
                           float* attn_out_dev,
                           uint32_t block_rows,
                           uint32_t num_q_heads,
                           uint32_t num_kv_heads,
                           uint32_t head_dim,
                           uint32_t anchor_position,
                           uint32_t sliding_window,
                           uint32_t ring_start,
                           uint32_t ring_rows,
                           uint32_t ring_capacity) {
  if (block_rows == 0u || num_q_heads == 0u || num_kv_heads == 0u) return Result<void>::Ok();
  if (!q_rope_dev || !k_blk_rope_dev || !v_blk_dev || !attn_out_dev ||
      (ring_rows > 0u && (!k_ring_dev || !v_ring_dev || !ring_pos_dev || ring_capacity == 0u)) ||
      (num_q_heads % num_kv_heads) != 0u || head_dim == 0u || head_dim > kMaxHeadDim) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "dflash2::block_gqa_f32: invalid args");
  }
  const uint32_t heads_per_kv = num_q_heads / num_kv_heads;
  if (heads_per_kv > kMaxHeadsPerKv) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "dflash2::block_gqa_f32: heads_per_kv exceeds 8");
  }
  if (use_host_exec(exec)) {
    const auto* h = get_host_executor();
    if (!h || !h->block_gqa_f32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host block_gqa_f32 unavailable");
    }
    h->block_gqa_f32(q_rope_dev, k_ring_dev, v_ring_dev, ring_pos_dev, k_blk_rope_dev, v_blk_dev,
                     attn_out_dev, block_rows, num_q_heads, num_kv_heads, head_dim, anchor_position,
                     sliding_window, ring_start, ring_rows, ring_capacity);
    return Result<void>::Ok();
  }
#ifdef ARCJET_ENABLE_GPU
  auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_block_gqa_f32");
  if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
  ze_kernel_handle_t k = kr.value();
  auto r = detail::set_arg(k, 0u, q_rope_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 1u, k_ring_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 2u, v_ring_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 3u, ring_pos_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 4u, k_blk_rope_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 5u, v_blk_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 6u, attn_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 7u, block_rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 8u, num_q_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 9u, num_kv_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 10u, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 11u, anchor_position);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 12u, sliding_window);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 13u, ring_start);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 14u, ring_rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 15u, ring_capacity);
  if (!r.ok()) return r;
  const uint32_t lx = heads_per_kv * 8u;
  return detail::launch_1d(exec, k, block_rows, lx, num_kv_heads, 1u);
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
}

Result<void> topk_candidates_f32(const XeExecContext& exec,
                                 const float* logits_dev,
                                 const uint32_t* vocab_id_map_dev,
                                 uint32_t* part_ids_scratch_dev,
                                 float* part_vals_scratch_dev,
                                 uint32_t* out_ids_dev,
                                 float* out_vals_dev,
                                 uint32_t num_rows,
                                 uint32_t vocab_size,
                                 uint32_t top_k) {
  if (num_rows == 0u || vocab_size == 0u) return Result<void>::Ok();
  if (!logits_dev || !out_ids_dev || !out_vals_dev || top_k == 0u || top_k > kMaxSelectorTopK) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dflash2::topk_candidates_f32: invalid args");
  }
  const uint32_t num_groups = choose_topk_groups(vocab_size);
  if (num_groups > 1u && (!part_ids_scratch_dev || !part_vals_scratch_dev)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dflash2::topk_candidates_f32: missing stage1 scratch");
  }
  uint32_t* s1_ids = (num_groups == 1u) ? out_ids_dev : part_ids_scratch_dev;
  float* s1_vals = (num_groups == 1u) ? out_vals_dev : part_vals_scratch_dev;
  const uint32_t use_map = (vocab_id_map_dev != nullptr) ? 1u : 0u;

  if (use_host_exec(exec)) {
    const auto* h = get_host_executor();
    if (!h || !h->topk_stage1_f32 || (num_groups > 1u && !h->topk_stage2_f32)) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host topk unavailable");
    }
    h->topk_stage1_f32(logits_dev, vocab_id_map_dev, s1_ids, s1_vals, num_rows, vocab_size, top_k,
                       num_groups, use_map);
    if (num_groups > 1u) {
      h->topk_stage2_f32(s1_ids, s1_vals, out_ids_dev, out_vals_dev, num_rows, num_groups, top_k);
    }
    return Result<void>::Ok();
  }
#ifdef ARCJET_ENABLE_GPU
  XeExecContext s1_exec = exec;
  if (num_groups > 1u) s1_exec.auto_barrier = true;

  auto kr1 = exec.modules->get_kernel(kModDflash2, "dflash2_topk_stage1_f32");
  if (!kr1.ok()) return Result<void>::Err(kr1.error(), kr1.message());
  ze_kernel_handle_t k1 = kr1.value();
  auto r = detail::set_arg(k1, 0u, logits_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k1, 1u, vocab_id_map_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k1, 2u, s1_ids);
  if (!r.ok()) return r;
  r = detail::set_arg(k1, 3u, s1_vals);
  if (!r.ok()) return r;
  r = detail::set_arg(k1, 4u, num_rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k1, 5u, vocab_size);
  if (!r.ok()) return r;
  r = detail::set_arg(k1, 6u, top_k);
  if (!r.ok()) return r;
  r = detail::set_arg(k1, 7u, num_groups);
  if (!r.ok()) return r;
  r = detail::set_arg(k1, 8u, use_map);
  if (!r.ok()) return r;
  r = detail::launch_1d(s1_exec, k1, num_groups, 64u, num_rows, 1u);
  if (!r.ok()) return r;

  if (num_groups > 1u) {
    auto kr2 = exec.modules->get_kernel(kModDflash2, "dflash2_topk_stage2_f32");
    if (!kr2.ok()) return Result<void>::Err(kr2.error(), kr2.message());
    ze_kernel_handle_t k2 = kr2.value();
    r = detail::set_arg(k2, 0u, s1_ids);
    if (!r.ok()) return r;
    r = detail::set_arg(k2, 1u, s1_vals);
    if (!r.ok()) return r;
    r = detail::set_arg(k2, 2u, out_ids_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k2, 3u, out_vals_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k2, 4u, num_rows);
    if (!r.ok()) return r;
    r = detail::set_arg(k2, 5u, num_groups);
    if (!r.ok()) return r;
    r = detail::set_arg(k2, 6u, top_k);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k2, num_rows, 32u);
  }
  return Result<void>::Ok();
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
}

Result<void> selector_walk_f32(const XeExecContext& exec,
                               const float* hidden_proj_dev,
                               const uint32_t* cand_ids_dev,
                               const float* cand_logits_dev,
                               const void* pred_codebook_dev,
                               const void* succ_codebook_dev,
                               uint32_t* out_tokens_dev,
                               float* out_probs_dev,
                               uint32_t anchor_token,
                               uint32_t num_proposals,
                               uint32_t top_k,
                               uint32_t vocab_size,
                               uint32_t rank,
                               CodebookDType cb_dtype,
                               bool compute_probs,
                               float temperature,
                               uint32_t sample_seed) {
  if (num_proposals == 0u) return Result<void>::Ok();
  if (!hidden_proj_dev || !cand_ids_dev || !cand_logits_dev || !pred_codebook_dev ||
      !succ_codebook_dev || !out_tokens_dev || (compute_probs && !out_probs_dev) || top_k == 0u ||
      top_k > kMaxSelectorTopK || vocab_size == 0u || rank == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dflash2::selector_walk_f32: invalid args");
  }
  const uint32_t dt_u32 = static_cast<uint32_t>(cb_dtype);
  const uint32_t cp_u32 = compute_probs ? 1u : 0u;

  if (use_host_exec(exec)) {
    const auto* h = get_host_executor();
    if (!h || !h->selector_walk_f32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: host selector_walk unavailable");
    }
    h->selector_walk_f32(hidden_proj_dev, cand_ids_dev, cand_logits_dev,
                         static_cast<const uint8_t*>(pred_codebook_dev),
                         static_cast<const uint8_t*>(succ_codebook_dev), out_tokens_dev,
                         out_probs_dev, anchor_token, num_proposals, top_k, vocab_size, rank,
                         dt_u32, cp_u32, temperature, sample_seed);
    return Result<void>::Ok();
  }
#ifdef ARCJET_ENABLE_GPU
  auto kr = exec.modules->get_kernel(kModDflash2, "dflash2_selector_walk_f32");
  if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
  ze_kernel_handle_t k = kr.value();
  auto r = detail::set_arg(k, 0u, hidden_proj_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 1u, cand_ids_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 2u, cand_logits_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 3u, pred_codebook_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 4u, succ_codebook_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 5u, out_tokens_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 6u, out_probs_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 7u, anchor_token);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 8u, num_proposals);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 9u, top_k);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 10u, vocab_size);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 11u, rank);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 12u, dt_u32);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 13u, cp_u32);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 14u, temperature);
  if (!r.ok()) return r;
  r = detail::set_arg(k, 15u, sample_seed);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, 1u, 128u);
#else
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "dflash2: GPU disabled");
#endif
}

}  // namespace arcjet::xe::dflash2
