#include "xe_mtp_dispatch.h"
#include "xe_dense_w8_dpas.h"
#include "xe_moe_w4_dpas.h"
#include "xe_moe_w4_fused.h"
#include "xe_w6_decode.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include "xe_launch_util.h"

namespace arcjet::xe::mtp {

namespace {

uint32_t group_size_to_shift(ArcjetDType dtype, uint16_t gs) noexcept {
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

// v15 T16: draft W4_XE dispatch accepts g32 plus power-of-two g64/g128/... (dedicated _g128
// kernel entries). Zero / non-power-of-two group sizes are rejected.
bool draft_w4_group_size_ok(uint16_t gs) noexcept {
  if (gs < 32u) return false;
  const uint32_t v = static_cast<uint32_t>(gs);
  return (v & (v - 1u)) == 0u;
}

bool hc_mix_dtype_supported(ArcjetDType dt) noexcept {
  switch (dt) {
    case ArcjetDType::FP16_XE:
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE:
    case ArcjetDType::W4_XE:
    case ArcjetDType::IQ4_XS_XE:
    case ArcjetDType::Q4_K_XE:
    case ArcjetDType::Q5_K_XE:
    case ArcjetDType::Q6_K_XE: return true;
    default: return false;
  }
}

bool is_v18_small_m_dtype(ArcjetDType dt) noexcept {
  return is_v18_small_m_single_pass_dtype(dt);
}

uint32_t clamp_pow2_le_host(uint32_t v, uint32_t hi) noexcept {
  uint32_t p = 1u;
  while ((p << 1) <= v && (p << 1) <= hi) p <<= 1;
  return p;
}

uint32_t compute_v18_strided_steps(ArcjetDType dt, uint32_t K) noexcept {
  if (dt == ArcjetDType::FP16_XE) {
    return std::max(1u, (K + 15u) >> 4);
  }
  if (dt == ArcjetDType::W5_XE) {
    return std::max(1u, K >> 6);
  }
  const uint32_t active_kb = (K + 31u) >> 5;
  if (dt == ArcjetDType::W4_XE || dt == ArcjetDType::IQ4_XS_XE ||
      dt == ArcjetDType::Q4_K_XE || dt == ArcjetDType::Q5_K_XE || dt == ArcjetDType::Q6_K_XE) {
    return std::max(1u, active_kb >> 1);
  }
  return std::max(1u, active_kb);
}

#ifdef ARCJET_ENABLE_GPU
constexpr const char* kModMtp = "xe_mtp_ops";
constexpr uint32_t kArgmaxGroups = 32u;
constexpr uint32_t kArgmaxMaxRows = 8u;
constexpr uint32_t kArgmaxSlots = kArgmaxGroups * kArgmaxMaxRows;
// 3 arrays of kArgmaxSlots (float val, uint32 id, uint32 ok) -> 3 * 256 * 4 = 3072 B -> 4096 B
constexpr size_t kArgmaxScratchBytes = 4096u;

struct MtpScratchState {
  std::mutex mu;
  ze_context_handle_t ctx_handle = nullptr;
  void* argmax_buf_dev = nullptr;
  float* argmax_part_val = nullptr;
  uint32_t* argmax_part_id = nullptr;
  uint32_t* argmax_part_ok = nullptr;
  std::vector<void*> retired_ptrs;
};

MtpScratchState& scratch_state() {
  static MtpScratchState st;
  return st;
}

struct ArgmaxScratchViews {
  float* part_val = nullptr;
  uint32_t* part_id = nullptr;
  uint32_t* part_ok = nullptr;
};

Result<ArgmaxScratchViews> acquire_argmax_scratch(const XeExecContext& exec) {
  if (!exec.ctx || !exec.ctx->context() || !exec.ctx->device()) {
    return Result<ArgmaxScratchViews>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "mtp: invalid ZeContext for argmax scratch");
  }
  auto& st = scratch_state();
  std::lock_guard<std::mutex> lock(st.mu);
  ze_context_handle_t cur_ctx = exec.ctx->context();

  if (st.ctx_handle != cur_ctx) {
    // Never zeMemFree an old context's buffer mid-recording; reset handles for new context.
    st.retired_ptrs.clear();
    st.argmax_buf_dev = nullptr;
    st.argmax_part_val = nullptr;
    st.argmax_part_id = nullptr;
    st.argmax_part_ok = nullptr;
  }

  if (st.argmax_buf_dev == nullptr) {
    ze_device_mem_alloc_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    void* ptr = nullptr;
    const ze_result_t rc =
        zeMemAllocDevice(cur_ctx, &desc, kArgmaxScratchBytes, 256u, exec.ctx->device(), &ptr);
    if (rc != ZE_RESULT_SUCCESS || ptr == nullptr) {
      return Result<ArgmaxScratchViews>::Err(ErrorCode::OUT_OF_MEMORY,
                                             "mtp: zeMemAllocDevice argmax scratch failed");
    }
    st.ctx_handle = cur_ctx;
    st.argmax_buf_dev = ptr;
    auto* base = static_cast<uint8_t*>(ptr);
    st.argmax_part_val = reinterpret_cast<float*>(base);
    st.argmax_part_id = reinterpret_cast<uint32_t*>(base + kArgmaxSlots * sizeof(float));
    st.argmax_part_ok =
        reinterpret_cast<uint32_t*>(base + kArgmaxSlots * (sizeof(float) + sizeof(uint32_t)));
  }

  return Result<ArgmaxScratchViews>::Ok(
      ArgmaxScratchViews{st.argmax_part_val, st.argmax_part_id, st.argmax_part_ok});
}

void flush_retired_in_init(ze_context_handle_t cur_ctx) noexcept {
  auto& st = scratch_state();
  std::lock_guard<std::mutex> lock(st.mu);
  if (st.ctx_handle == cur_ctx) {
    for (void* p : st.retired_ptrs) {
      if (p) (void)zeMemFree(cur_ctx, p);
    }
    st.retired_ptrs.clear();
  }
}

const char* dtype_suffix(ArcjetDType dt) noexcept {
  switch (dt) {
    case ArcjetDType::FP32: return "fp32";
    case ArcjetDType::FP16_XE: return "fp16_xe";
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE: return "w8_xe";
    case ArcjetDType::W4_XE: return "w4_xe";
    case ArcjetDType::IQ4_XS_XE: return "iq4_xs_xe";
    case ArcjetDType::Q4_K_XE: return "q4_k_xe";
    case ArcjetDType::Q5_K_XE: return "q5_k_xe";
    case ArcjetDType::Q6_K_XE: return "q6_k_xe";
    default: return nullptr;
  }
}

bool is_paired_256b_dtype(ArcjetDType dt) noexcept {
  return dt == ArcjetDType::W4_XE || dt == ArcjetDType::IQ4_XS_XE ||
         dt == ArcjetDType::Q4_K_XE || dt == ArcjetDType::Q5_K_XE ||
         dt == ArcjetDType::Q6_K_XE;
}

uint32_t compute_strided_steps(ArcjetDType dt, uint32_t K, uint16_t gs, bool has_zp) noexcept {
  // Ticket 05: g128 no-zp now steps in 256B pairs exactly like g32, so `gs` is unused here.
  (void)gs;
  if (dt == ArcjetDType::W5_XE) {
    return K >> 6;
  }
  const uint32_t active_kb = (dt == ArcjetDType::FP16_XE) ? ((K + 15u) >> 4) : ((K + 31u) >> 5);
  if (dt == ArcjetDType::W4_XE && has_zp) {
    return active_kb;
  }
  return is_paired_256b_dtype(dt) ? (active_kb >> 1) : active_kb;
}

uint32_t clamp_pow2_le(uint32_t v, uint32_t hi) noexcept {
  uint32_t p = 1u;
  while ((p << 1) <= v && (p << 1) <= hi) p <<= 1;
  return p;
}

/// Launch geometry of the small-M matmul kernels. Depends only on the weight matrix (never on M),
/// which is what lets the wide kernel reproduce the chunked path bit for bit.
struct SmallMGeometry {
  uint32_t k_par = 1u;
  uint32_t local_x = 64u;
  uint32_t groups_x = 1u;
};

SmallMGeometry small_m_geometry(const QuantMatrixView& W) noexcept {
  uint32_t k_par = 1u;
  uint32_t local_x = 64u;
  uint32_t groups_x = 1u;

  if (W.dtype == ArcjetDType::FP32) {
    const uint32_t total_k4 = W.cols >> 2;
    if (W.rows >= 128u) {
      // Zero-SLM, zero-barrier fast path (e.g. router [256x2048] -> 256 SGs = 4096 threads!)
      k_par = 1u;
      const uint32_t rows_per_wg = std::max(1u, std::min(4u, W.rows));
      local_x = rows_per_wg * 16u;
      groups_x = (W.rows + rows_per_wg - 1u) / rows_per_wg;
    } else {
      const uint32_t max_kpar = std::max(1u, std::min(8u, total_k4 / 64u));
      const uint32_t desired = (256u + W.rows - 1u) / W.rows;
      k_par = clamp_pow2_le(std::min(desired, max_kpar), 8u);
      const uint32_t rows_per_wg = std::max(1u, std::min(16u / k_par, W.rows));
      local_x = rows_per_wg * k_par * 16u;
      groups_x = (W.rows + rows_per_wg - 1u) / rows_per_wg;
    }
  } else {
    const uint32_t nb_cnt = (W.rows + 7u) >> 3;
    const uint32_t n_steps =
        compute_strided_steps(W.dtype, W.cols, W.group_size, quant_w4_any_zp(W));
    // Keep >= 8 loop iterations per SG so SLM barrier overhead never dominates short K (e.g. K=512).
    const uint32_t max_kpar = std::max(1u, std::min(16u, n_steps / 8u));
    if (nb_cnt < 512u && max_kpar >= 2u) {
      const uint32_t desired = (512u + nb_cnt - 1u) / nb_cnt;
      k_par = clamp_pow2_le(std::min(desired, max_kpar), 16u);
    }
    uint32_t nb_per_wg = 1u;
    if (k_par == 1u) {
      if (nb_cnt < 16u) {
        nb_per_wg = 2u;
      } else if (nb_cnt < 64u) {
        nb_per_wg = 4u;
      } else {
        nb_per_wg = 8u;
      }
    } else if (k_par <= 16u) {
      nb_per_wg = std::max(1u, std::min(16u / k_par, nb_cnt));
    } else {
      nb_per_wg = 1u;
    }
    local_x = nb_per_wg * k_par * 8u;
    groups_x = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
  }
  return SmallMGeometry{k_par, local_x, groups_x};
}

const std::string& mod_mtp_name() {
  static const std::string kName("xe_mtp_ops");
  return kName;
}

const std::string* small_m_kernel_name(const QuantMatrixView& W,
                                       uint32_t M,
                                       bool wide) noexcept {
  const bool m4 = (!wide && M <= 4u);
  switch (W.dtype) {
    case ArcjetDType::FP16_XE: {
      static const std::string kM4("mtp_small_m_matmul_fp16_xe_m4_v18");
      static const std::string kM8("mtp_small_m_matmul_fp16_xe_v18");
      static const std::string kW("mtp_small_m_matmul_wide_fp16_xe_v18");
      return wide ? &kW : (m4 ? &kM4 : &kM8);
    }
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE: {
      static const std::string kM4("mtp_small_m_matmul_w8_xe_m4_v18");
      static const std::string kM8("mtp_small_m_matmul_w8_xe_v18");
      static const std::string kW("mtp_small_m_matmul_wide_w8_xe_v18");
      return wide ? &kW : (m4 ? &kM4 : &kM8);
    }
    case ArcjetDType::W4_XE: {
      static const std::string kM4("mtp_small_m_matmul_w4_xe_m4_v18");
      static const std::string kM8("mtp_small_m_matmul_w4_xe_v18");
      static const std::string kW("mtp_small_m_matmul_wide_w4_xe_v18");
      return wide ? &kW : (m4 ? &kM4 : &kM8);
    }
    case ArcjetDType::IQ4_XS_XE: {
      static const std::string kM4("mtp_small_m_matmul_iq4_xs_xe_m4_v18");
      static const std::string kM8("mtp_small_m_matmul_iq4_xs_xe_v18");
      static const std::string kW("mtp_small_m_matmul_wide_iq4_xs_xe_v18");
      return wide ? &kW : (m4 ? &kM4 : &kM8);
    }
    case ArcjetDType::Q4_K_XE: {
      static const std::string kM4("mtp_small_m_matmul_q4_k_xe_m4_v18");
      static const std::string kM8("mtp_small_m_matmul_q4_k_xe_v18");
      static const std::string kW("mtp_small_m_matmul_wide_q4_k_xe_v18");
      return wide ? &kW : (m4 ? &kM4 : &kM8);
    }
    case ArcjetDType::Q5_K_XE: {
      static const std::string kM4("mtp_small_m_matmul_q5_k_xe_m4_v18");
      static const std::string kM8("mtp_small_m_matmul_q5_k_xe_v18");
      static const std::string kW("mtp_small_m_matmul_wide_q5_k_xe_v18");
      return wide ? &kW : (m4 ? &kM4 : &kM8);
    }
    case ArcjetDType::Q6_K_XE: {
      static const std::string kM4("mtp_small_m_matmul_q6_k_xe_m4_v18");
      static const std::string kM8("mtp_small_m_matmul_q6_k_xe_v18");
      static const std::string kW("mtp_small_m_matmul_wide_q6_k_xe_v18");
      return wide ? &kW : (m4 ? &kM4 : &kM8);
    }
    case ArcjetDType::W6_XE: {
      static const std::string kM4("mtp_small_m_matmul_w6_xe_m4_v18");
      static const std::string kM8("mtp_small_m_matmul_w6_xe_v18");
      static const std::string kW("mtp_small_m_matmul_wide_w6_xe_v18");
      return wide ? &kW : (m4 ? &kM4 : &kM8);
    }
    case ArcjetDType::W5_XE: {
      static const std::string kM4("mtp_small_m_matmul_w5_xe_m4_v18");
      static const std::string kM8("mtp_small_m_matmul_w5_xe_v18");
      static const std::string kW("mtp_small_m_matmul_wide_w5_xe_v18");
      return wide ? &kW : (m4 ? &kM4 : &kM8);
    }
    case ArcjetDType::FP32: {
      static const std::string kN("mtp_small_m_matmul_fp32");
      return wide ? nullptr : &kN;
    }
    default:
      return nullptr;
  }
}

Result<void> dispatch_small_m_chunk(const XeExecContext& exec,
                                    const QuantMatrixView& W,
                                    const float* A_dev,
                                    float* C_dev,
                                    uint32_t M) {
  if ((W.dtype == ArcjetDType::W6_XE || W.dtype == ArcjetDType::W5_XE) &&
      W.group_size != 0u && W.group_size != 32u && W.group_size != 64u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "small_m_matmul_f32: W6_XE/W5_XE require group_size 32 or 64");
  }
  const std::string* kname = small_m_kernel_name(W, M, /*wide=*/false);
  if (!kname) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "small_m_matmul_f32: unsupported dtype");
  }
  const bool use_v18 = is_v18_small_m_dtype(W.dtype);
  uint32_t k_par = 1u;
  uint32_t local_x = 64u;
  uint32_t groups_x = 1u;
  if (use_v18) {
    const SmallMVerifyGeometry vgeo = small_m_verify_geometry(W);
    k_par = vgeo.k_par;
    local_x = vgeo.local_x;
    groups_x = vgeo.groups_x;
  } else {
    const SmallMGeometry geo = small_m_geometry(W);
    k_par = geo.k_par;
    local_x = geo.local_x;
    groups_x = geo.groups_x;
  }

  // Same arguments, geometry and results; only the fetching differs (`xe_w6_decode.cl`).
  const std::string* fast = select_w6_decode_kernel(W, M, k_par);
  auto kres = fast ? exec.modules->get_kernel(w6_decode_module_name(), *fast)
                   : exec.modules->get_kernel(mod_mtp_name(), *kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  const uint32_t gs_shift = group_size_to_shift(W.dtype, W.group_size);
  const uint32_t has_zp = quant_w4_zp_mode(W);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W.data);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, A_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, C_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gs_shift);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, has_zp);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_par);
  if (!r.ok()) return r;

  return detail::launch_1d(exec, k, groups_x, local_x, 1u, 1u);
}

/// One launch for any `M >= 1` (non-FP32 weights): same geometry and per-row arithmetic as the
/// chunked path, weights read from DRAM once (see `mtp_small_m_matmul_wide_*`).
Result<void> dispatch_small_m_wide(const XeExecContext& exec,
                                   const QuantMatrixView& W,
                                   const float* A_dev,
                                   float* C_dev,
                                   uint32_t M) {
  if ((W.dtype == ArcjetDType::W6_XE || W.dtype == ArcjetDType::W5_XE) &&
      W.group_size != 0u && W.group_size != 32u && W.group_size != 64u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "small_m_matmul_wide_f32: W6_XE/W5_XE require group_size 32 or 64");
  }
  const std::string* kname = small_m_kernel_name(W, M, /*wide=*/true);
  if (!kname) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "small_m_matmul_wide_f32: unsupported dtype");
  }
  const bool use_v18 = is_v18_small_m_dtype(W.dtype);
  auto kres = exec.modules->get_kernel(mod_mtp_name(), *kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  uint32_t k_par = 1u;
  uint32_t local_x = 64u;
  uint32_t groups_x = 1u;
  if (use_v18) {
    const SmallMVerifyGeometry vgeo = small_m_verify_geometry(W);
    k_par = vgeo.k_par;
    local_x = vgeo.local_x;
    groups_x = vgeo.groups_x;
  } else {
    const SmallMGeometry geo = small_m_geometry(W);
    k_par = geo.k_par;
    local_x = geo.local_x;
    groups_x = geo.groups_x;
  }
  const uint32_t gs_shift = group_size_to_shift(W.dtype, W.group_size);
  const uint32_t has_zp = quant_w4_zp_mode(W);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W.data);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, A_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, C_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gs_shift);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, has_zp);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_par);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, groups_x, local_x, 1u, 1u);
}
#endif

inline uint64_t align_up_64(uint64_t v) noexcept {
  return (v + 63ULL) & ~63ULL;
}

bool ieq_ascii_t02(const char* a, const char* b) noexcept {
  if (a == nullptr || b == nullptr) return false;
  while (*a != '\0' && *b != '\0') {
    const unsigned char ca = static_cast<unsigned char>(*a++);
    const unsigned char cb = static_cast<unsigned char>(*b++);
    if (std::tolower(ca) != std::tolower(cb)) return false;
  }
  return *a == '\0' && *b == '\0';
}

// True when the default W4_XE decode GEMV arithmetic (gemv_sg8_w4_xe_v2 /
// gemv_sg8_kpar_w4_xe_v2 / gemv_sg8_w4_xe_rb4_v2) is active: ARCJET_W4_OPT_V2 is not
// disabled and ARCJET_W4_DP4A is not enabled. Unknown spellings follow gemv's own defaults.
bool w4_default_arith_enabled_t02() noexcept {
  const char* opt = std::getenv("ARCJET_W4_OPT_V2");
  if (opt != nullptr && opt[0] != '\0') {
    if (ieq_ascii_t02(opt, "0") || ieq_ascii_t02(opt, "false") || ieq_ascii_t02(opt, "off")) {
      return false;
    }
  }
  const char* dp4a = std::getenv("ARCJET_W4_DP4A");
  if (dp4a != nullptr && dp4a[0] != '\0') {
    if (ieq_ascii_t02(dp4a, "1") || ieq_ascii_t02(dp4a, "true") || ieq_ascii_t02(dp4a, "on")) {
      return false;
    }
  }
  return true;
}

// Returns 0 (mode 0 / k_par=1), 1 (mode 1 / k_par=16), or -1 (unsupported for the T02 kernels).
// Mirrors `choose_sg8_intrawg_plan` in xe_gemv_dispatch.cpp for W4_XE with group_size 32.
int draft_w4_mode_t02(const QuantMatrixView& W) noexcept {
  if (W.data == nullptr || W.rows == 0u || W.cols == 0u) return -1;
  if (W.dtype != ArcjetDType::W4_XE) return -1;
  if (W.has_zero_point || W.scale_word_zp) return -1;
  if (W.expert_stride_bytes != 0u) return -1;
  if (!draft_w4_group_size_ok(W.group_size)) return -1;
  if ((W.cols & 63u) != 0u) return -1;
  if (!w4_default_arith_enabled_t02()) return -1;
  const uint32_t nb_cnt = (W.rows + 7u) >> 3;
  const uint32_t active_kb = (W.cols + 31u) >> 5;
  const uint32_t max_by_k = active_kb / 4u;
  if (nb_cnt >= 1024u || max_by_k < 2u) return 0;
  if (active_kb >= 32u) {
    uint32_t kp = 16u;
    if (nb_cnt <= 32u && active_kb >= 128u) {
      kp = 32u;
    } else if (nb_cnt > 32u && nb_cnt <= 40u && active_kb >= 128u) {
      kp = 24u;
    }
    return (kp == 16u) ? 1 : -1;
  }
  return -1;
}

}  // namespace

namespace {
bool verify_env_iequals_ascii(const char* a, const char* b) noexcept {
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

bool verify_env_default_enabled(const char* name, const char* what, bool default_val) noexcept {
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') return default_val;
  if (verify_env_iequals_ascii(v, "1") || verify_env_iequals_ascii(v, "true") ||
      verify_env_iequals_ascii(v, "on")) {
    return true;
  }
  if (verify_env_iequals_ascii(v, "0") || verify_env_iequals_ascii(v, "false") ||
      verify_env_iequals_ascii(v, "off")) {
    return false;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized %s='%s' "
                 "(expected 1/true/on or 0/false/off); defaulting to %s\n",
                 name, v, what);
  }
  return default_val;
}
}  // namespace

VerifySharedGeometry verify_shared_gate_up_geometry(uint32_t rows, uint32_t cols) noexcept {
  // Mirrors the pre-T17 W4_XE g32 no-zp dense small-M geometry (K % 64 == 0 => paired steps).
  const uint32_t nb_cnt = (rows + 7u) >> 3;
  const uint32_t n_steps = cols >> 6;
  const uint32_t max_kpar = std::max(1u, std::min(16u, n_steps / 8u));
  uint32_t k_par = 1u;
  if (nb_cnt < 512u && max_kpar >= 2u) {
    const uint32_t desired = (512u + nb_cnt - 1u) / nb_cnt;
    const uint32_t want = std::min(desired, max_kpar);
    uint32_t p = 1u;
    while ((p << 1) <= want && (p << 1) <= 16u) p <<= 1;
    k_par = p;
  }
  uint32_t nb_per_wg = 1u;
  if (k_par == 1u) {
    if (nb_cnt < 16u) {
      nb_per_wg = 2u;
    } else if (nb_cnt < 64u) {
      nb_per_wg = 4u;
    } else {
      nb_per_wg = 8u;
    }
  } else {
    nb_per_wg = std::max(1u, std::min(16u / k_par, nb_cnt));
  }
  VerifySharedGeometry out{};
  out.k_par = k_par;
  out.local_x = nb_per_wg * k_par * 8u;
  out.groups_x = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
  return out;
}

bool verify_router_fusion_enabled() noexcept {
  // Window-19 NAS gate: fused verify router measured 1.86 vs 1.83 ms legacy and throughput
  // slightly slower; opt-in only (ARCJET_MTP_VERIFY_ROUTER_FUSE=1 enables).
  return verify_env_default_enabled("ARCJET_MTP_VERIFY_ROUTER_FUSE", "disabled", /*default_val=*/false);
}

bool verify_shared_fusion_enabled() noexcept {
  // Window-19 NAS gate: fused verify shared measured 2.67 vs 2.40 ms legacy; opt-in only.
  return verify_env_default_enabled("ARCJET_MTP_VERIFY_SHARED_FUSE", "disabled", /*default_val=*/false);
}

VerifyRouterGeometry verify_router_f32_geometry(uint32_t rows, uint32_t cols) noexcept {
  uint32_t k_par = 2u;
  const uint32_t total_k4 = cols >> 2;
  if (total_k4 < 32u) k_par = 1u;
  constexpr uint32_t kSgsPerWg = 8u;
  const uint32_t row_groups_per_wg = kSgsPerWg / k_par;
  const uint32_t rows_per_wg = row_groups_per_wg * 2u;
  const uint32_t groups_x = (rows + rows_per_wg - 1u) / rows_per_wg;
  VerifyRouterGeometry out{};
  out.k_par = k_par;
  out.local_x = kSgsPerWg * 16u;
  out.groups_x = groups_x;
  return out;
}

bool verify_router_f32_supported(const QuantMatrixView& W, uint32_t M) noexcept {
  // Verify production M=1 uses linear_op -> matvec_f32 (gemv_sg16_fp32), not the small-M
  // matmul path these fused kernels mirror; gate to M=2..5 so M=1 stays exact legacy.
  if (M < 2u || M > 5u) return false;
  if (W.dtype != ArcjetDType::FP32 || W.has_zero_point) return false;
  if (W.expert_stride_bytes != 0u || W.data == nullptr) return false;
  if (W.rows < 2u || (W.rows & 1u) != 0u) return false;
  if (W.cols < 16u || (W.cols & 3u) != 0u) return false;
  return true;
}

bool verify_router_topk_supported(uint32_t num_experts, uint32_t top_k) noexcept {
  return num_experts > 0u && num_experts <= 256u && top_k > 0u && top_k <= 32u &&
         top_k <= num_experts;
}

bool verify_shared_gate_up_supported(const QuantMatrixView& W_gate,
                                     const QuantMatrixView& W_up,
                                     uint32_t M) noexcept {
  // Verify production M=1 uses linear_op -> matvec_f32 W4 v2/kpar kernels, not the small-M
  // path this fused kernel mirrors; gate to M=2..5 so M=1 stays exact legacy.
  if (M < 2u || M > 5u) return false;
  auto ok = [](const QuantMatrixView& W) noexcept {
    if (W.dtype != ArcjetDType::W4_XE || quant_w4_any_zp(W)) return false;
    if (W.expert_stride_bytes != 0u || W.data == nullptr) return false;
    if (W.rows == 0u || W.cols == 0u || (W.cols % 64u) != 0u) return false;
    const uint32_t eff = (W.group_size == 0u) ? 32u : static_cast<uint32_t>(W.group_size);
    return eff == 32u;
  };
  if (!ok(W_gate) || !ok(W_up)) return false;
  if (W_gate.rows != W_up.rows || W_gate.cols != W_up.cols) return false;
  return true;
}

bool w4_g128_kernels_selected(const QuantMatrixView& W) noexcept {
  if (W.dtype != ArcjetDType::W4_XE || quant_w4_any_zp(W)) return false;
  const uint32_t eff = (W.group_size == 0u) ? 32u : static_cast<uint32_t>(W.group_size);
  uint32_t v = eff >> 5;
  uint32_t shift = 0u;
  while (v > 1u) {
    v >>= 1;
    ++shift;
  }
  return shift != 0u;
}

uint32_t draft_head_rb_from_env() noexcept {
  // NAS gate (window 15): rb4 lm_head 2.34 ms vs rb1 3.53 ms / rb2 2.78 ms at K=3,
  // so the default stays rb4; rb1/rb2 remain available for A/B via the env override.
  const char* v = std::getenv("ARCJET_MTP_DRAFT_HEAD_RB");
  if (v != nullptr) {
    if (std::strcmp(v, "1") == 0) return 1u;
    if (std::strcmp(v, "2") == 0) return 2u;
    if (std::strcmp(v, "4") == 0) return 4u;
  }
  return 4u;
}

DraftHeadLaunchGeometry draft_head_w4_geometry(uint32_t rows, uint32_t rb) noexcept {
  if (rb != 1u && rb != 2u && rb != 4u) return DraftHeadLaunchGeometry{0u, 0u};
  const uint32_t nb_cnt = (rows + 7u) >> 3;
  const uint32_t sgs = (nb_cnt + rb - 1u) / rb;
  constexpr uint32_t kLocalX = 64u;
  return DraftHeadLaunchGeometry{(sgs + 7u) >> 3, kLocalX};
}

const char* draft_head_w4_kernel_name(const QuantMatrixView& W, uint32_t rb) noexcept {
  if (draft_w4_mode_t02(W) < 0) return nullptr;
  if (rb != 1u && rb != 2u && rb != 4u) return nullptr;
  const bool g128 = group_size_to_shift(W.dtype, W.group_size) != 0u;
  if (g128) {
    switch (rb) {
      case 1u: return "mtp_draft_head_w4_gemv_rb1_g128_kernel";
      case 2u: return "mtp_draft_head_w4_gemv_rb2_g128_kernel";
      default: return "mtp_draft_head_w4_gemv_rb4_g128_kernel";
    }
  }
  switch (rb) {
    case 1u: return "mtp_draft_head_w4_gemv_rb1_kernel";
    case 2u: return "mtp_draft_head_w4_gemv_rb2_kernel";
    default: return "mtp_draft_head_w4_gemv_kernel";
  }
}

bool draft_embed_eh_supported(const QuantMatrixView& tok_emb) noexcept {
  if (tok_emb.data == nullptr || tok_emb.rows == 0u || tok_emb.cols == 0u) return false;
  if (tok_emb.dtype != ArcjetDType::W8_XE) return false;
  if (tok_emb.has_zero_point || tok_emb.expert_stride_bytes != 0u) return false;
  const uint32_t eff = (tok_emb.group_size == 0u) ? 32u : static_cast<uint32_t>(tok_emb.group_size);
  if (eff < 32u || (eff & (eff - 1u)) != 0u) return false;
  return true;
}

const char* draft_embed_eh_kernel_name(const QuantMatrixView& tok_emb) noexcept {
  if (!draft_embed_eh_supported(tok_emb)) return nullptr;
  const uint32_t shift = group_size_to_shift(tok_emb.dtype, tok_emb.group_size);
  return (shift == 0u) ? "mtp_draft_embed_eh_w8_kernel" : "mtp_draft_embed_eh_w8_g128_kernel";
}

bool draft_hc_mix_geometry(const QuantMatrixView& w_down_inject,
                           const QuantMatrixView& w_down,
                           const QuantMatrixView& w_up,
                           uint32_t hc_lowrank,
                           uint32_t hc_count,
                           uint32_t hidden_size,
                           bool with_inject,
                           bool fused_down_inject,
                           DraftHcMixGeometry& out) noexcept {
  out = DraftHcMixGeometry{};
  if (hidden_size == 0u || hc_count == 0u || hc_count > 8u || hc_lowrank == 0u) return false;
  const QuantMatrixView& w_dn = fused_down_inject ? w_down_inject : w_down;
  if (w_dn.data == nullptr || w_dn.rows == 0u || w_dn.cols == 0u) return false;
  if (w_up.data == nullptr || w_up.rows == 0u || w_up.cols == 0u) return false;
  if (!hc_mix_dtype_supported(w_dn.dtype) || !hc_mix_dtype_supported(w_up.dtype)) return false;
  if (!(fused_down_inject || !with_inject)) return false;
  if ((hidden_size & 7u) != 0u || w_up.rows != hc_count * hidden_size) return false;

  // Down: contiguous kb chunks per SG, same geometry as decode_graph.cpp::record_hc_mix_fused.
  const uint32_t nb_cnt = (w_dn.rows + 7u) >> 3;
  const uint32_t lr_nb_cnt = (hc_lowrank + 7u) >> 3;
  const uint32_t active_kb = (w_dn.dtype == ArcjetDType::FP16_XE)
                                 ? ((w_dn.cols + 15u) >> 4)
                                 : ((w_dn.cols + 31u) >> 5);
  const uint32_t max_kpar = std::max(1u, std::min(32u, active_kb / 4u));
  uint32_t launch_nb = nb_cnt;
  uint32_t k_par = std::min(max_kpar, (1024u + nb_cnt - 1u) / nb_cnt);
  if (with_inject && fused_down_inject && (hc_lowrank & 7u) == 0u && lr_nb_cnt == 32u &&
      nb_cnt > lr_nb_cnt && max_kpar >= 32u) {
    launch_nb = lr_nb_cnt;
    k_par = 32u;
    out.deferred_inject = true;
    out.deferred_nb_offset = lr_nb_cnt;
    out.deferred_nb_tail = nb_cnt - lr_nb_cnt;
    out.deferred_k_par = 32u;
  } else if (nb_cnt > 32u && nb_cnt <= 40u && k_par > 24u) {
    k_par = 24u;  // Keep all 33 WGs in one wave across 8 Xe-cores.
  }
  if (k_par < 1u) k_par = 1u;
  out.down_groups = launch_nb;
  out.down_k_par = k_par;
  out.down_local_x = k_par * 8u;

  // Up: same k_par / nb_per_wg selection as decode_graph.cpp::record_hc_mix_fused.
  const uint32_t nb_d_cnt = hidden_size >> 3;
  const uint32_t up_active_kb = (w_up.dtype == ArcjetDType::FP16_XE)
                                    ? ((w_up.cols + 15u) >> 4)
                                    : ((w_up.cols + 31u) >> 5);
  uint32_t up_k_par = 1u;
  if (nb_d_cnt * hc_count < 1024u) {
    if (up_active_kb >= 8u && hc_count * 4u <= 32u) {
      up_k_par = 4u;
    } else if (up_active_kb >= 4u && hc_count * 2u <= 32u) {
      up_k_par = 2u;
    }
  }
  const uint32_t sgs_per_nbd = hc_count * up_k_par;
  uint32_t nb_per_wg = 1u;
  if (sgs_per_nbd < 8u && nb_d_cnt >= 2u) {
    nb_per_wg = std::min(8u / sgs_per_nbd, 32u / sgs_per_nbd);
    if (nb_per_wg < 1u) nb_per_wg = 1u;
  }
  out.up_groups = (nb_d_cnt + nb_per_wg - 1u) / nb_per_wg;
  out.up_k_par = up_k_par;
  out.up_local_x = nb_per_wg * sgs_per_nbd * 8u;
  out.fuse_down = true;
  out.fuse_up = true;
  return true;
}

Result<void> init(const XeExecContext& exec) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "xe::mtp::init: null module cache");
  }
  auto r = exec.modules->load_module(kModMtp);
  if (!r.ok()) return Result<void>::Err(r.error(), r.message());
  if (exec.modules->resolve_module_path("xe_moe_w4_fused").empty()) {
    // Cleanly disable fused quarter-expert SIMT if its standalone AOT binary was not staged,
    // so moe_swiglu_expert_union falls back to V4 SIMT rather than failing on first dispatch.
    set_moe_w4_fused_simt_module_ready(false);
  } else {
    auto fr = exec.modules->load_module("xe_moe_w4_fused");
    if (!fr.ok()) {
      set_moe_w4_fused_simt_module_ready(false);
      return Result<void>::Err(fr.error(), fr.message());
    }
    constexpr const char* kFusedKernels[] = {
        "moe_w4_fused_prep_x",
        "moe_w4_fused_build_tasks",
        "moe_w4_quarter_simt_dp4a",
        "moe_w4_fused_reduce",
    };
    for (const char* kname : kFusedKernels) {
      auto kr = exec.modules->get_kernel("xe_moe_w4_fused", kname);
      if (!kr.ok()) {
        set_moe_w4_fused_simt_module_ready(false);
        return Result<void>::Err(kr.error(), kr.message());
      }
    }
    set_moe_w4_fused_simt_module_ready(true);
  }
  // Without its AOT binary the W6 decode path stays on the xe_mtp_ops kernels.
  const bool w6_staged = !exec.modules->resolve_module_path(w6_decode_module_name()).empty();
  set_w6_decode_module_ready(false);
  if (w6_staged && w6_decode_enabled()) {
    auto wr = exec.modules->load_module(w6_decode_module_name());
    if (!wr.ok()) return Result<void>::Err(wr.error(), wr.message());
    set_w6_decode_module_ready(true);
  }
  static std::atomic<bool> w6_announced{false};
  if (!w6_announced.exchange(true)) {
    std::fprintf(stderr, "[arcjet] W6 decode kernels %s (ARCJET_DECODE_W6_FAST=%d, module %s): W6 g32 at M=2..8, hc_up W8 at M=2..4\n",
                 (w6_staged && w6_decode_enabled()) ? "ON" : "OFF", w6_decode_enabled() ? 1 : 0,
                 w6_staged ? "present" : "missing");
  }
  if (exec.ctx && exec.ctx->context()) {
    flush_retired_in_init(exec.ctx->context());
    auto as = acquire_argmax_scratch(exec);
    if (!as.ok()) return Result<void>::Err(as.error(), as.message());
  }
  return Result<void>::Ok();
#endif
}

namespace {

constexpr uint64_t expert_union_exp_out_rows(uint32_t max_M, uint32_t top_k) noexcept {
  const uint64_t max_pairs = static_cast<uint64_t>(max_M) * static_cast<uint64_t>(top_k);
  const uint64_t quarter_pairs =
      4ULL * static_cast<uint64_t>(std::min<uint32_t>(max_M, kMoeW4FusedSimtMaxM)) *
      static_cast<uint64_t>(top_k);
  return std::max<uint64_t>(max_pairs, quarter_pairs);
}

}  // namespace

uint64_t expert_union_scratch_bytes(uint32_t max_M,
                                    uint32_t top_k,
                                    uint32_t /*num_experts*/,
                                    uint32_t hidden_size,
                                    uint32_t intermediate_size) noexcept {
  const uint64_t max_pairs = static_cast<uint64_t>(max_M) * static_cast<uint64_t>(top_k);
  uint64_t off = 0;
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  off = align_up_64(off + sizeof(uint32_t));
  const uint64_t exp_out_rows = expert_union_exp_out_rows(max_M, top_k);
  off = align_up_64(off + max_pairs * intermediate_size * sizeof(float));
  off = align_up_64(off + exp_out_rows * hidden_size * sizeof(float));
  off = align_up_64(off + max_pairs * sizeof(float));
  // v1.9 dual-tier partition tables (zero host sync):
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  off = align_up_64(off + sizeof(uint32_t));
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  off = align_up_64(off + sizeof(uint32_t));
  return std::max<uint64_t>(off, 4096ULL);
}

void bind_expert_union_scratch(void* base_dev,
                               uint32_t max_M,
                               uint32_t top_k,
                               uint32_t /*num_experts*/,
                               uint32_t hidden_size,
                               uint32_t intermediate_size,
                               ExpertUnionScratch& out) noexcept {
  if (base_dev == nullptr) {
    out = ExpertUnionScratch{};
    return;
  }
  auto* b = static_cast<uint8_t*>(base_dev);
  const uint64_t max_pairs = static_cast<uint64_t>(max_M) * static_cast<uint64_t>(top_k);
  uint64_t off = 0;

  out.unique_expert_ids_dev = reinterpret_cast<uint32_t*>(b + off);
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  out.unique_pair_offsets_dev = reinterpret_cast<uint32_t*>(b + off);
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  out.unique_pair_counts_dev = reinterpret_cast<uint32_t*>(b + off);
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  out.sorted_token_ids_dev = reinterpret_cast<uint32_t*>(b + off);
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  out.inv_pair_pos_dev = reinterpret_cast<uint32_t*>(b + off);
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  out.num_unique_dev = reinterpret_cast<uint32_t*>(b + off);
  off = align_up_64(off + sizeof(uint32_t));
  const uint64_t exp_out_rows = expert_union_exp_out_rows(max_M, top_k);
  out.mid_buf_dev = reinterpret_cast<float*>(b + off);
  off = align_up_64(off + max_pairs * intermediate_size * sizeof(float));
  out.exp_out_buf_dev = reinterpret_cast<float*>(b + off);
  off = align_up_64(off + exp_out_rows * hidden_size * sizeof(float));
  out.budgeted_weights_dev = reinterpret_cast<float*>(b + off);
  off = align_up_64(off + max_pairs * sizeof(float));
  out.sparse_expert_ids_dev = reinterpret_cast<uint32_t*>(b + off);
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  out.sparse_pair_offsets_dev = reinterpret_cast<uint32_t*>(b + off);
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  out.sparse_pair_counts_dev = reinterpret_cast<uint32_t*>(b + off);
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  out.num_sparse_dev = reinterpret_cast<uint32_t*>(b + off);
  off = align_up_64(off + sizeof(uint32_t));
  out.dense_expert_ids_dev = reinterpret_cast<uint32_t*>(b + off);
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  out.dense_pair_offsets_dev = reinterpret_cast<uint32_t*>(b + off);
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  out.dense_pair_counts_dev = reinterpret_cast<uint32_t*>(b + off);
  off = align_up_64(off + max_pairs * sizeof(uint32_t));
  out.num_dense_dev = reinterpret_cast<uint32_t*>(b + off);
}

bool small_m_should_hijack_xmx(const QuantMatrixView& W,
                               uint32_t M,
                               bool allow_xmx_verify) noexcept {
  return allow_xmx_verify && xmx_verify_should_dispatch_dense(W, M);
}

namespace {
Result<void> small_m_matmul_impl(const XeExecContext& exec,
                                 const QuantMatrixView& W,
                                 const float* A_dev,
                                 float* C_dev,
                                 uint32_t M,
                                 bool allow_xmx_verify) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)A_dev; (void)C_dev; (void)M; (void)allow_xmx_verify;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (M == 0u || W.rows == 0u || W.cols == 0u || !W.data || !A_dev || !C_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "small_m_matmul_f32: invalid args");
  }
  if (allow_xmx_verify && dense_w8_dpas_selected(W, M)) {
    return dense_w8_dpas_matmul_f32(exec, W, A_dev, C_dev, M);
  }
  if (M == 5u && small_m_should_hijack_xmx(W, M, allow_xmx_verify)) {
    return xmx_verify_matmul_f32(exec, W, A_dev, C_dev, M);
  }
  const uint32_t chunk_step = is_v18_small_m_dtype(W.dtype) ? 8u : 5u;
  if (M <= chunk_step) {
    return dispatch_small_m_chunk(exec, W, A_dev, C_dev, M);
  }
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  for (uint32_t j0 = 0u; j0 < M; j0 += chunk_step) {
    const uint32_t cnt = std::min(chunk_step, M - j0);
    const bool last = (j0 + cnt >= M);
    auto r = dispatch_small_m_chunk(
        last ? exec : internal_exec, W,
        A_dev + static_cast<size_t>(j0) * static_cast<size_t>(W.cols),
        C_dev + static_cast<size_t>(j0) * static_cast<size_t>(W.rows), cnt);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

Result<void> small_m_matmul_wide_impl(const XeExecContext& exec,
                                      const QuantMatrixView& W,
                                      const float* A_dev,
                                      float* C_dev,
                                      uint32_t M,
                                      bool allow_xmx_verify) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)A_dev; (void)C_dev; (void)M; (void)allow_xmx_verify;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (M == 0u || W.rows == 0u || W.cols == 0u || !W.data || !A_dev || !C_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "small_m_matmul_wide_f32: invalid args");
  }
  if (allow_xmx_verify && dense_w8_dpas_selected(W, M)) {
    return dense_w8_dpas_matmul_f32(exec, W, A_dev, C_dev, M);
  }
  if (small_m_should_hijack_xmx(W, M, allow_xmx_verify)) {
    return xmx_verify_matmul_f32(exec, W, A_dev, C_dev, M);
  }
  const uint32_t chunk_step = is_v18_small_m_dtype(W.dtype) ? 8u : 5u;
  if (M <= chunk_step || W.dtype == ArcjetDType::FP32) {
    return small_m_matmul_impl(exec, W, A_dev, C_dev, M, allow_xmx_verify);
  }
  return dispatch_small_m_wide(exec, W, A_dev, C_dev, M);
#endif
}
}  // namespace

Result<void> small_m_matmul_f32(const XeExecContext& exec,
                                const QuantMatrixView& W,
                                const float* A_dev,
                                float* C_dev,
                                uint32_t M) {
  return small_m_matmul_impl(exec, W, A_dev, C_dev, M, /*allow_xmx_verify=*/true);
}

Result<void> small_m_matmul_wide_f32(const XeExecContext& exec,
                                     const QuantMatrixView& W,
                                     const float* A_dev,
                                     float* C_dev,
                                     uint32_t M) {
  return small_m_matmul_wide_impl(exec, W, A_dev, C_dev, M, /*allow_xmx_verify=*/true);
}

Result<void> small_m_matmul_simt_f32(const XeExecContext& exec,
                                     const QuantMatrixView& W,
                                     const float* A_dev,
                                     float* C_dev,
                                     uint32_t M) {
  return small_m_matmul_impl(exec, W, A_dev, C_dev, M, /*allow_xmx_verify=*/false);
}

Result<void> small_m_matmul_wide_simt_f32(const XeExecContext& exec,
                                          const QuantMatrixView& W,
                                          const float* A_dev,
                                          float* C_dev,
                                          uint32_t M) {
  return small_m_matmul_wide_impl(exec, W, A_dev, C_dev, M, /*allow_xmx_verify=*/false);
}

bool iequals_ascii(const char* a, const char* b) noexcept {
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

bool moe_eu_v2_enabled() noexcept {
  const char* v = std::getenv("ARCJET_T34_MOE_EU_V2");
  if (v == nullptr || v[0] == '\0') return false;
  if (iequals_ascii(v, "1") || iequals_ascii(v, "true") || iequals_ascii(v, "on")) return true;
  if (iequals_ascii(v, "0") || iequals_ascii(v, "false") || iequals_ascii(v, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_T34_MOE_EU_V2='%s' "
                 "(expected 1/true/on or 0/false/off); defaulting to disabled\n",
                 v);
  }
  return false;
}

bool moe_eu_v3_enabled() noexcept {
  const char* v = std::getenv("ARCJET_T38_MOE_EU_V3");
  if (v == nullptr || v[0] == '\0') return true;
  if (iequals_ascii(v, "1") || iequals_ascii(v, "true") || iequals_ascii(v, "on")) return true;
  if (iequals_ascii(v, "0") || iequals_ascii(v, "false") || iequals_ascii(v, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_T38_MOE_EU_V3='%s' "
                 "(expected 1/true/on or 0/false/off); defaulting to enabled\n",
                 v);
  }
  return true;
}

bool moe_eu_v4_enabled() noexcept {
  const char* v = std::getenv("ARCJET_MTP_EU_V4");
  if (v == nullptr || v[0] == '\0') return true;
  if (iequals_ascii(v, "1") || iequals_ascii(v, "true") || iequals_ascii(v, "on")) return true;
  if (iequals_ascii(v, "0") || iequals_ascii(v, "false") || iequals_ascii(v, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_MTP_EU_V4='%s' "
                 "(expected 1/true/on or 0/false/off); defaulting to enabled\n",
                 v);
  }
  return true;
}

bool moe_eu_m5_single_enabled() noexcept {
  const char* v = std::getenv("ARCJET_MTP_EU_M5_SINGLE");
  if (v == nullptr || v[0] == '\0') return true;
  if (iequals_ascii(v, "1") || iequals_ascii(v, "true") || iequals_ascii(v, "on")) return true;
  if (iequals_ascii(v, "0") || iequals_ascii(v, "false") || iequals_ascii(v, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_MTP_EU_M5_SINGLE='%s' "
                 "(expected 1/true/on or 0/false/off); defaulting to enabled\n",
                 v);
  }
  return true;
}

MoeEuW4Route moe_eu_select_w4_route(uint32_t M, bool v4_enabled, bool v2_enabled, bool v3_enabled,
                                    bool m5_single_enabled) noexcept {
  (void)M;
  (void)v2_enabled;
  const uint32_t m_chunk = m5_single_enabled ? 5u : 4u;
  // Ticket 02 + v2.0 spill cleanup: V4 stays compiled BM<=4 (zero GRF spills) and loops over the
  // expert's token list in 4-row chunks (`j_base += 4`). Legacy V1/V2 W4_XE SIMT kernels were
  // removed in v2.0, so V3 is the sole non-V4 W4_XE SIMT fallback when ARCJET_MTP_EU_V4=0 (even if
  // ARCJET_T34_MOE_EU_V2 is set); disabling both V4 and V3 returns {false, false, false, m_chunk}
  // so W4_XE SIMT fails explicitly with ErrorCode::UNSUPPORTED instead of missing-kernel lookup.
  const bool use_v4 = v4_enabled;
  const bool use_v3 = !use_v4 && v3_enabled;
  return {use_v4, use_v3, false, m_chunk};
}

uint32_t moe_spec_budget_from_env() noexcept {
  const char* v = std::getenv("ARCJET_MOE_SPEC_BUDGET");
  if (v == nullptr || v[0] == '\0') return 0u;
  char* end = nullptr;
  const unsigned long parsed = std::strtoul(v, &end, 10);
  if (end == v || *end != '\0' || parsed > 512ul) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(stderr,
                   "[arcjet] warning: invalid ARCJET_MOE_SPEC_BUDGET='%s' "
                   "(expected 0..512); defaulting to 0 (disabled)\n",
                   v);
    }
    return 0u;
  }
  return static_cast<uint32_t>(parsed);
}

#ifdef ARCJET_ENABLE_GPU
namespace {

const char* eu_simt_kernel_name(const QuantMatrixView& W,
                                const MoeEuW4Route& route,
                                bool is_gate_up) noexcept {
  if (W.dtype == ArcjetDType::W4_XE) {
    if (!route.use_v3) return nullptr;
    const bool g128 = w4_g128_kernels_selected(W);
    if (is_gate_up) {
      return g128 ? "mtp_eu_gate_up_swiglu_w4_xe_v3_g128" : "mtp_eu_gate_up_swiglu_w4_xe_v3";
    }
    return g128 ? "mtp_eu_down_w4_xe_v3_g128" : "mtp_eu_down_w4_xe_v3";
  }
  switch (W.dtype) {
    case ArcjetDType::FP32:
      return is_gate_up ? "mtp_eu_gate_up_swiglu_fp32" : "mtp_eu_down_fp32";
    case ArcjetDType::FP16_XE:
      return is_gate_up ? "mtp_eu_gate_up_swiglu_fp16_xe" : "mtp_eu_down_fp16_xe";
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE:
      return is_gate_up ? "mtp_eu_gate_up_swiglu_w8_xe" : "mtp_eu_down_w8_xe";
    case ArcjetDType::IQ4_XS_XE:
      return is_gate_up ? "mtp_eu_gate_up_swiglu_iq4_xs_xe" : "mtp_eu_down_iq4_xs_xe";
    case ArcjetDType::Q4_K_XE:
      return is_gate_up ? "mtp_eu_gate_up_swiglu_q4_k_xe" : "mtp_eu_down_q4_k_xe";
    case ArcjetDType::Q5_K_XE:
      return is_gate_up ? "mtp_eu_gate_up_swiglu_q5_k_xe" : "mtp_eu_down_q5_k_xe";
    case ArcjetDType::Q6_K_XE:
      return is_gate_up ? "mtp_eu_gate_up_swiglu_q6_k_xe" : "mtp_eu_down_q6_k_xe";
    default:
      return nullptr;
  }
}

Result<void> launch_eu_gate_up_simt(const XeExecContext& exec,
                                    const QuantMatrixView& W_gate_exps,
                                    const QuantMatrixView& W_up_exps,
                                    const uint32_t* expert_ids_list_dev,
                                    const uint32_t* pair_offsets_list_dev,
                                    const uint32_t* pair_counts_list_dev,
                                    const uint32_t* sorted_token_ids_dev,
                                    const uint32_t* num_experts_list_dev,
                                    const float* x_dev,
                                    float* mid_buf_dev,
                                    uint32_t inter_active,
                                    uint32_t inter_full,
                                    uint32_t hidden_size,
                                    uint32_t i_active,
                                    const MoeEuW4Route& route,
                                    uint32_t max_launch_y) {
  const bool gu_v4_capable = moe_eu_v4_v18_supported_dtype(W_gate_exps.dtype);
  if (route.use_v4 && gu_v4_capable) {
    const bool is_w4 = (W_gate_exps.dtype == ArcjetDType::W4_XE);
    const char* kname_cstr = moe_eu_v4_kernel_name(W_gate_exps, /*is_gate_up=*/true, i_active);
    if (kname_cstr == nullptr) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "moe_swiglu_expert_union: unsupported V4 gate/up dtype");
    }
    const bool use_legacy_v4 =
        (is_w4 && inter_active == inter_full && !quant_w4_any_zp(W_gate_exps));
    auto kres = exec.modules->get_kernel(kModMtp, kname_cstr);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t nb_cnt = (inter_active + 7u) >> 3;
    const uint32_t active_kb = (hidden_size + 31u) >> 5;
    const uint32_t k_par = (active_kb >= 4u) ? 2u : 1u;
    const uint32_t nb_per_wg = 8u / k_par;
    const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, W_gate_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_up_exps.data); if (!r.ok()) return r;
    if (is_w4) {
      const uint32_t g_gs_shift = group_size_to_shift(W_gate_exps.dtype, W_gate_exps.group_size);
      const uint32_t g_zp = quant_w4_zp_mode(W_gate_exps);
      r = detail::set_arg(k, a++, g_gs_shift); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, g_zp); if (!r.ok()) return r;
    }
    r = detail::set_arg(k, a++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, expert_ids_list_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pair_offsets_list_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pair_counts_list_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, sorted_token_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_experts_list_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, x_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, mid_buf_dev); if (!r.ok()) return r;
    if (use_legacy_v4) {
      r = detail::set_arg(k, a++, inter_full); if (!r.ok()) return r;
    } else {
      r = detail::set_arg(k, a++, inter_active); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, inter_full); if (!r.ok()) return r;
    }
    r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
    constexpr uint32_t kV4LocalX = 64u;
    static_assert(kV4LocalX <= 64u, "V4 SLM reduction buffers assume local_x <= 64");
    return detail::launch_1d(exec, k, gx, kV4LocalX, max_launch_y, 1u);
  }

  const char* kname = eu_simt_kernel_name(W_gate_exps, route, /*is_gate_up=*/true);
  if (kname == nullptr) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        (W_gate_exps.dtype == ArcjetDType::W4_XE)
            ? "moe_swiglu_expert_union: W4_XE V1/V2 SIMT kernels removed; enable V4 or V3"
            : "moe_swiglu_expert_union: unsupported gate/up dtype");
  }
  const uint32_t inter_dim = inter_full;
  const bool use_v3_gu = (W_gate_exps.dtype == ArcjetDType::W4_XE) && route.use_v3;
  auto kres = exec.modules->get_kernel(kModMtp, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t g_gs_shift = group_size_to_shift(W_gate_exps.dtype, W_gate_exps.group_size);
  const uint32_t g_zp = quant_w4_zp_mode(W_gate_exps);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W_gate_exps.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_up_exps.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, g_gs_shift); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, g_zp); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, expert_ids_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pair_offsets_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pair_counts_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, sorted_token_ids_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_experts_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mid_buf_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inter_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;

  if (W_gate_exps.dtype == ArcjetDType::FP32) {
    constexpr uint32_t kLx = 64u;
    const uint32_t rows_per_wg = kLx >> 4;
    const uint32_t gx = (inter_dim + rows_per_wg - 1u) / rows_per_wg;
    return detail::launch_1d(exec, k, gx, kLx, max_launch_y, 1u);
  }
  if (use_v3_gu) {
    const uint32_t nb_cnt = (inter_dim + 7u) >> 3;
    const uint32_t active_kb = (hidden_size + 31u) >> 5;
    const uint32_t k_par = (active_kb >= 4u) ? 2u : 1u;
    const uint32_t nb_per_wg = 8u / k_par;
    constexpr uint32_t kLocalX = 64u;
    const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
    r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, route.m_chunk); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, gx, kLocalX, max_launch_y, 1u);
  }
  const uint32_t nb_cnt = (inter_dim + 7u) >> 3;
  const uint32_t k_par = 1u;
  const uint32_t nb_per_wg = std::max(1u, std::min(8u, nb_cnt));
  const uint32_t local_x = nb_per_wg * 8u;
  const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
  r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, gx, local_x, max_launch_y, 1u);
}

Result<void> launch_eu_down_simt(const XeExecContext& exec,
                                 const QuantMatrixView& W_down_exps,
                                 const uint32_t* expert_ids_list_dev,
                                 const uint32_t* pair_offsets_list_dev,
                                 const uint32_t* pair_counts_list_dev,
                                 const uint32_t* num_experts_list_dev,
                                 const float* mid_buf_dev,
                                 float* exp_out_buf_dev,
                                 uint32_t hidden_size,
                                 uint32_t inter_active,
                                 uint32_t inter_full,
                                 uint32_t i_active,
                                 const MoeEuW4Route& route,
                                 uint32_t max_launch_y) {
  const bool dn_v4_capable = moe_eu_v4_v18_supported_dtype(W_down_exps.dtype);
  if (route.use_v4 && dn_v4_capable) {
    const bool is_w4 = (W_down_exps.dtype == ArcjetDType::W4_XE);
    const char* kname_cstr = moe_eu_v4_kernel_name(W_down_exps, /*is_gate_up=*/false, i_active);
    if (kname_cstr == nullptr) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "moe_swiglu_expert_union: unsupported V4 down dtype");
    }
    const bool use_legacy_v4 =
        (is_w4 && inter_active == inter_full && !quant_w4_any_zp(W_down_exps));
    auto kres = exec.modules->get_kernel(kModMtp, kname_cstr);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t nb_cnt = (hidden_size + 7u) >> 3;
    const uint32_t active_kb = (inter_active + 31u) >> 5;
    const uint32_t k_par = (active_kb >= 4u) ? 2u : 1u;
    const uint32_t nb_per_wg = 8u / k_par;
    const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, W_down_exps.data); if (!r.ok()) return r;
    if (is_w4) {
      const uint32_t d_gs_shift = group_size_to_shift(W_down_exps.dtype, W_down_exps.group_size);
      const uint32_t d_zp = quant_w4_zp_mode(W_down_exps);
      r = detail::set_arg(k, a++, d_gs_shift); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, d_zp); if (!r.ok()) return r;
    }
    r = detail::set_arg(k, a++, W_down_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, expert_ids_list_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pair_offsets_list_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pair_counts_list_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_experts_list_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, mid_buf_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, exp_out_buf_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
    if (use_legacy_v4) {
      r = detail::set_arg(k, a++, inter_full); if (!r.ok()) return r;
    } else {
      r = detail::set_arg(k, a++, inter_active); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, inter_full); if (!r.ok()) return r;
    }
    r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
    constexpr uint32_t kV4LocalX = 64u;
    static_assert(kV4LocalX <= 64u, "V4 SLM reduction buffers assume local_x <= 64");
    return detail::launch_1d(exec, k, gx, kV4LocalX, max_launch_y, 1u);
  }

  const char* kname = eu_simt_kernel_name(W_down_exps, route, /*is_gate_up=*/false);
  if (kname == nullptr) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        (W_down_exps.dtype == ArcjetDType::W4_XE)
            ? "moe_swiglu_expert_union: W4_XE V1/V2 SIMT kernels removed; enable V4 or V3"
            : "moe_swiglu_expert_union: unsupported down dtype");
  }
  const uint32_t inter_dim = inter_full;
  const bool use_v3_dn = (W_down_exps.dtype == ArcjetDType::W4_XE) && route.use_v3;
  auto kres = exec.modules->get_kernel(kModMtp, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t d_gs_shift = group_size_to_shift(W_down_exps.dtype, W_down_exps.group_size);
  const uint32_t d_zp = quant_w4_zp_mode(W_down_exps);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W_down_exps.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, d_gs_shift); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, d_zp); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_down_exps.expert_stride_bytes); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, expert_ids_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pair_offsets_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pair_counts_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_experts_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mid_buf_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, exp_out_buf_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inter_dim); if (!r.ok()) return r;

  if (W_down_exps.dtype == ArcjetDType::FP32) {
    constexpr uint32_t kLx = 64u;
    const uint32_t rows_per_wg = kLx >> 4;
    const uint32_t gx = (hidden_size + rows_per_wg - 1u) / rows_per_wg;
    return detail::launch_1d(exec, k, gx, kLx, max_launch_y, 1u);
  }
  if (use_v3_dn) {
    const uint32_t nb_cnt = (hidden_size + 7u) >> 3;
    const uint32_t active_kb = (inter_dim + 31u) >> 5;
    const uint32_t k_par = (active_kb >= 4u) ? 2u : 1u;
    const uint32_t nb_per_wg = 8u / k_par;
    constexpr uint32_t kLocalX = 64u;
    const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
    r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, route.m_chunk); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, gx, kLocalX, max_launch_y, 1u);
  }
  const uint32_t nb_cnt = (hidden_size + 7u) >> 3;
  const uint32_t k_par = 1u;
  const uint32_t nb_per_wg = std::max(1u, std::min(8u, nb_cnt));
  const uint32_t local_x = nb_per_wg * 8u;
  const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
  r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, gx, local_x, max_launch_y, 1u);
}

Result<void> launch_eu_gate_up_xmx(const XeExecContext& exec,
                                   const QuantMatrixView& W_gate_exps,
                                   const QuantMatrixView& W_up_exps,
                                   const uint32_t* expert_ids_list_dev,
                                   const uint32_t* pair_offsets_list_dev,
                                   const uint32_t* pair_counts_list_dev,
                                   const uint32_t* sorted_token_ids_dev,
                                   const uint32_t* num_experts_list_dev,
                                   const float* x_dev,
                                   float* mid_buf_dev,
                                   uint32_t inter_dim,
                                   uint32_t hidden_size,
                                   uint32_t max_launch_y) {
  const bool gu_w4 = (W_gate_exps.dtype == ArcjetDType::W4_XE);
  const char* kname = gu_w4 ? "mtp_eu_gate_up_swiglu_w4_xe_xmx"
                            : "mtp_eu_gate_up_swiglu_w8_xe_xmx";
  auto kres = exec.modules->get_kernel(kModMtp, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t g_gs_shift = group_size_to_shift(W_gate_exps.dtype, W_gate_exps.group_size);
  const uint32_t g_zp = quant_w4_zp_mode(W_gate_exps);
  const uint32_t nb_cnt = (inter_dim + 7u) >> 3;
  const uint32_t active_kb = (hidden_size + 31u) >> 5;
  const uint32_t k_par = (active_kb >= 4u) ? 2u : 1u;
  const uint32_t nb_per_wg = 8u / k_par;
  const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;

  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W_gate_exps.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_up_exps.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, g_gs_shift); if (!r.ok()) return r;
  if (gu_w4) {
    r = detail::set_arg(k, a++, g_zp); if (!r.ok()) return r;
  }
  r = detail::set_arg(k, a++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, expert_ids_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pair_offsets_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pair_counts_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, sorted_token_ids_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_experts_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mid_buf_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inter_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, gx, 64u, max_launch_y, 1u);
}

Result<void> launch_eu_down_xmx(const XeExecContext& exec,
                                const QuantMatrixView& W_down_exps,
                                const uint32_t* expert_ids_list_dev,
                                const uint32_t* pair_offsets_list_dev,
                                const uint32_t* pair_counts_list_dev,
                                const uint32_t* num_experts_list_dev,
                                const float* mid_buf_dev,
                                float* exp_out_buf_dev,
                                uint32_t hidden_size,
                                uint32_t inter_dim,
                                uint32_t max_launch_y) {
  const bool dn_w4 = (W_down_exps.dtype == ArcjetDType::W4_XE);
  const char* kname = dn_w4 ? "mtp_eu_down_w4_xe_xmx" : "mtp_eu_down_w8_xe_xmx";
  auto kres = exec.modules->get_kernel(kModMtp, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t d_gs_shift = group_size_to_shift(W_down_exps.dtype, W_down_exps.group_size);
  const uint32_t d_zp = quant_w4_zp_mode(W_down_exps);
  const uint32_t nb_cnt = (hidden_size + 7u) >> 3;
  const uint32_t active_kb = (inter_dim + 31u) >> 5;
  const uint32_t k_par = (active_kb >= 4u) ? 2u : 1u;
  const uint32_t nb_per_wg = 8u / k_par;
  const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;

  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W_down_exps.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, d_gs_shift); if (!r.ok()) return r;
  if (dn_w4) {
    r = detail::set_arg(k, a++, d_zp); if (!r.ok()) return r;
  }
  r = detail::set_arg(k, a++, W_down_exps.expert_stride_bytes); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, expert_ids_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pair_offsets_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pair_counts_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_experts_list_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mid_buf_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, exp_out_buf_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inter_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, gx, 64u, max_launch_y, 1u);
}

Result<void> launch_eu_reduce(const XeExecContext& exec,
                              const float* exp_out_buf_dev,
                              const float* reduce_weights_dev,
                              const uint32_t* inv_pair_pos_dev,
                              float* y_out_dev,
                              uint32_t M,
                              uint32_t top_k,
                              uint32_t hidden_size) {
  auto kres = exec.modules->get_kernel(kModMtp, "mtp_expert_union_reduce_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, exp_out_buf_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, reduce_weights_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inv_pair_pos_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, y_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, top_k); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
  const uint32_t work = ((hidden_size & 3u) == 0u) ? (hidden_size >> 2) : hidden_size;
  const uint32_t gx = (work + 63u) / 64u;
  return detail::launch_1d(exec, k, gx, 64u, M, 1u);
}

}  // namespace
#endif

Result<void> moe_expert_union_reduce(const XeExecContext& exec,
                                     const float* exp_out_buf_dev,
                                     const float* reduce_weights_dev,
                                     const uint32_t* inv_pair_pos_dev,
                                     float* y_out_dev,
                                     uint32_t M,
                                     uint32_t top_k,
                                     uint32_t hidden_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)exp_out_buf_dev; (void)reduce_weights_dev; (void)inv_pair_pos_dev;
  (void)y_out_dev; (void)M; (void)top_k; (void)hidden_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  return launch_eu_reduce(exec, exp_out_buf_dev, reduce_weights_dev, inv_pair_pos_dev, y_out_dev, M,
                          top_k, hidden_size);
#endif
}

Result<void> moe_swiglu_expert_union(const XeExecContext& exec,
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
  auto is_unsupported_moe_eu_dtype = [](ArcjetDType dt) noexcept {
    return dt == ArcjetDType::W6_XE || dt == ArcjetDType::W5_XE;
  };
  if (is_unsupported_moe_eu_dtype(W_gate_exps.dtype) ||
      is_unsupported_moe_eu_dtype(W_up_exps.dtype) ||
      is_unsupported_moe_eu_dtype(W_down_exps.dtype)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "moe_swiglu_expert_union: W6_XE/W5_XE routed experts unsupported");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_gate_exps; (void)W_up_exps; (void)W_down_exps;
  (void)expert_ids_dev; (void)expert_weights_dev; (void)M; (void)top_k;
  (void)num_experts; (void)x_dev; (void)scratch; (void)y_out_dev;
  (void)max_unique_experts; (void)row_weights_dev; (void)i_active;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (M == 0u || top_k == 0u || num_experts == 0u || num_experts > 512u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_swiglu_expert_union: invalid M/top_k/num_experts");
  }
  const uint32_t inter_full = W_gate_exps.rows;
  const uint32_t inter_active = (i_active > 0u) ? i_active : inter_full;
  if (inter_active == 0u || inter_active > inter_full || W_up_exps.rows != inter_full ||
      W_down_exps.cols != inter_full) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_swiglu_expert_union: invalid i_active or mismatched expert dims");
  }
  if (moe_w4_dpas_selected(W_gate_exps, W_up_exps, W_down_exps, M, top_k, i_active)) {
    return moe_swiglu_expert_union_w4_dpas(exec, W_gate_exps, W_up_exps, W_down_exps, expert_ids_dev,
                                           expert_weights_dev, M, top_k, num_experts, x_dev, scratch,
                                           y_out_dev, max_unique_experts, row_weights_dev);
  }
  if (moe_w4_fused_simt_selected(W_gate_exps, W_up_exps, W_down_exps, M, top_k, i_active)) {
    auto fr = moe_swiglu_expert_union_w4_fused_simt(
        exec, W_gate_exps, W_up_exps, W_down_exps, expert_ids_dev, expert_weights_dev, M, top_k,
        num_experts, x_dev, scratch, y_out_dev, max_unique_experts, row_weights_dev, i_active);
    if (fr.ok() || fr.error() != ErrorCode::IO_ERROR) {
      return fr;
    }
    // If xe::mtp::init() was bypassed and xe_moe_w4_fused_arl-h.bin is absent on disk,
    // load_module returns IO_ERROR before touching the command list; latch unavailability and
    // fall through cleanly to V4 SIMT.
    set_moe_w4_fused_simt_module_ready(false);
  }
  if (inter_active == inter_full && xmx_verify_enabled() &&
      xmx_verify_moe_supported(W_gate_exps, W_up_exps, W_down_exps, M)) {
    return moe_swiglu_expert_union_xmx(exec, W_gate_exps, W_up_exps, W_down_exps, expert_ids_dev,
                                       expert_weights_dev, M, top_k, num_experts, x_dev, scratch,
                                       y_out_dev, max_unique_experts, row_weights_dev);
  }
  const char* gu_sfx = dtype_suffix(W_gate_exps.dtype);
  const char* dn_sfx = dtype_suffix(W_down_exps.dtype);
  if (!gu_sfx || !dn_sfx || W_gate_exps.dtype != W_up_exps.dtype ||
      W_gate_exps.group_size != W_up_exps.group_size ||
      quant_w4_zp_mode(W_gate_exps) != quant_w4_zp_mode(W_up_exps)) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "moe_swiglu_expert_union: unsupported or mismatched gate/up quant parameters");
  }

  const uint32_t hidden_size = W_gate_exps.cols;
  const uint32_t max_pairs = M * top_k;
  const MoeEuW4Route route =
      moe_eu_select_w4_route(M, moe_eu_v4_enabled(), moe_eu_v2_enabled(), moe_eu_v3_enabled(),
                             moe_eu_m5_single_enabled());
  const bool gu_v4_capable = moe_eu_v4_v18_supported_dtype(W_gate_exps.dtype);
  const bool dn_v4_capable = moe_eu_v4_v18_supported_dtype(W_down_exps.dtype);
  if (inter_active < inter_full && !(route.use_v4 && gu_v4_capable && dn_v4_capable)) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "moe_swiglu_expert_union: partial i_active requires V4 W4_XE, IQ4_XS_XE, or Q4_K_XE");
  }

  const uint32_t eff_budget =
      (max_unique_experts > 0u) ? max_unique_experts : moe_spec_budget_from_env();
  const bool use_budgeted = (eff_budget > 0u && scratch.budgeted_weights_dev != nullptr);
  const float* reduce_weights_dev =
      use_budgeted ? scratch.budgeted_weights_dev : expert_weights_dev;
  const uint32_t max_unique_launch =
      std::min(max_pairs, (eff_budget > 0u) ? eff_budget : num_experts);

  // Internal dependent stages MUST always synchronize with a barrier even when
  // caller sets exec.auto_barrier = false (CODING_STANDARDS §2.3).
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  // 1. Build compact APEX_FLOW ascending address-ordered unique-expert table on GPU (0 CPU sync)
  auto r = moe_build_expert_union(internal_exec, expert_ids_dev, expert_weights_dev, M, top_k,
                                  num_experts, scratch, eff_budget, row_weights_dev);
  if (!r.ok()) return r;

  // 2. Gate + Up + SwiGLU
  r = launch_eu_gate_up_simt(internal_exec, W_gate_exps, W_up_exps, scratch.unique_expert_ids_dev,
                             scratch.unique_pair_offsets_dev, scratch.unique_pair_counts_dev,
                             scratch.sorted_token_ids_dev, scratch.num_unique_dev, x_dev,
                             scratch.mid_buf_dev, inter_active, inter_full, hidden_size, i_active,
                             route, max_unique_launch);
  if (!r.ok()) return r;

  // 3. Down projection
  r = launch_eu_down_simt(internal_exec, W_down_exps, scratch.unique_expert_ids_dev,
                          scratch.unique_pair_offsets_dev, scratch.unique_pair_counts_dev,
                          scratch.num_unique_dev, scratch.mid_buf_dev, scratch.exp_out_buf_dev,
                          hidden_size, inter_active, inter_full, i_active, route,
                          max_unique_launch);
  if (!r.ok()) return r;

  // 4. Deterministic vectorized weighted reduction into y_out_dev[M, hidden_size]
  //    Honors caller's exec.auto_barrier on the final launch!
  return launch_eu_reduce(exec, scratch.exp_out_buf_dev, reduce_weights_dev,
                          scratch.inv_pair_pos_dev, y_out_dev, M, top_k, hidden_size);
#endif
}

bool moe_dual_tier_enabled() noexcept {
  return verify_env_default_enabled("ARCJET_MOE_DUAL_TIER", "enabled", /*default_val=*/true);
}

MoeDualTierPlan plan_moe_dual_tier_dispatch(const QuantMatrixView& W_gate_exps,
                                            const QuantMatrixView& W_up_exps,
                                            const QuantMatrixView& W_down_exps,
                                            uint32_t M,
                                            uint32_t top_k,
                                            uint32_t num_experts,
                                            bool dual_tier_enabled,
                                            bool xmx_verify_all_enabled,
                                            uint32_t max_unique_experts,
                                            uint32_t i_active,
                                            uint32_t split_threshold) noexcept {
  MoeDualTierPlan plan{};
  plan.split_threshold = split_threshold;
  if (M == 0u || top_k == 0u || num_experts == 0u || num_experts > 512u) return plan;
  const uint64_t pairs_u64 = static_cast<uint64_t>(M) * static_cast<uint64_t>(top_k);
  if (pairs_u64 > std::numeric_limits<uint32_t>::max()) return plan;
  plan.max_pairs = static_cast<uint32_t>(pairs_u64);
  plan.max_sparse_launch = std::min<uint32_t>(plan.max_pairs, num_experts);

  const uint32_t inter_full = W_gate_exps.rows;
  const uint32_t inter_active = (i_active > 0u) ? i_active : inter_full;
  // Distinct top-K routing guarantees every active expert has cnt <= M.
  // When M <= split_threshold (e.g. M in {5, 6, 7} at default threshold 7),
  // num_dense is guaranteed 0 — route directly to single-tier SIMT so we
  // skip guaranteed-no-op XMX launches and barriers across all MoE layers.
  if (!dual_tier_enabled || xmx_verify_all_enabled || max_unique_experts > 0u ||
      M < kMoeDualTierMinM || M > kMoeDualTierMaxM || M <= split_threshold ||
      inter_full == 0u || inter_active != inter_full || W_down_exps.cols != inter_full ||
      W_down_exps.rows != W_gate_exps.cols ||
      !xmx_verify_moe_supported(W_gate_exps, W_up_exps, W_down_exps, M)) {
    return plan;
  }

  const uint64_t dense_min_cnt = static_cast<uint64_t>(split_threshold) + 1ULL;
  const uint32_t max_dense =
      static_cast<uint32_t>(std::min<uint64_t>(num_experts, pairs_u64 / dense_min_cnt));
  if (max_dense == 0u) return plan;
  plan.use_dual_tier = true;
  plan.max_dense_launch = max_dense;
  plan.dense_gu_is_w4 = (W_gate_exps.dtype == ArcjetDType::W4_XE);
  plan.dense_dn_is_w4 = (W_down_exps.dtype == ArcjetDType::W4_XE);
  return plan;
}

Result<void> moe_build_expert_union_dual_tier(const XeExecContext& exec,
                                              const uint32_t* expert_ids_dev,
                                              uint32_t M,
                                              uint32_t top_k,
                                              uint32_t num_experts,
                                              uint32_t split_threshold,
                                              const ExpertUnionScratch& scratch) {
  if (M == 0u || top_k == 0u || num_experts == 0u || num_experts > 512u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_build_expert_union_dual_tier: invalid M/top_k/num_experts");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  (void)expert_ids_dev;
  (void)split_threshold;
  (void)scratch;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !expert_ids_dev || !scratch.unique_expert_ids_dev ||
      !scratch.unique_pair_offsets_dev || !scratch.unique_pair_counts_dev ||
      !scratch.sorted_token_ids_dev || !scratch.inv_pair_pos_dev || !scratch.num_unique_dev ||
      !scratch.sparse_expert_ids_dev || !scratch.sparse_pair_offsets_dev ||
      !scratch.sparse_pair_counts_dev || !scratch.num_sparse_dev ||
      !scratch.dense_expert_ids_dev || !scratch.dense_pair_offsets_dev ||
      !scratch.dense_pair_counts_dev || !scratch.num_dense_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_build_expert_union_dual_tier: missing device buffers");
  }
  auto kres = exec.modules->get_kernel(kModMtp, "mtp_moe_build_expert_union_dual_tier_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, expert_ids_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, top_k); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_experts); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, split_threshold); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.unique_expert_ids_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.unique_pair_offsets_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.unique_pair_counts_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.sorted_token_ids_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.inv_pair_pos_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.num_unique_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.sparse_expert_ids_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.sparse_pair_offsets_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.sparse_pair_counts_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.num_sparse_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.dense_expert_ids_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.dense_pair_offsets_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.dense_pair_counts_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.num_dense_dev); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, 1u, 256u);
#endif
}

Result<void> moe_swiglu_expert_union_dual_tier(const XeExecContext& exec,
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
                                               uint32_t i_active,
                                               uint32_t split_threshold) {
  auto is_unsupported_moe_eu_dtype = [](ArcjetDType dt) noexcept {
    return dt == ArcjetDType::W6_XE || dt == ArcjetDType::W5_XE;
  };
  if (is_unsupported_moe_eu_dtype(W_gate_exps.dtype) ||
      is_unsupported_moe_eu_dtype(W_up_exps.dtype) ||
      is_unsupported_moe_eu_dtype(W_down_exps.dtype)) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "moe_swiglu_expert_union_dual_tier: W6_XE/W5_XE routed experts unsupported");
  }
  if (M == 0u || top_k == 0u || num_experts == 0u || num_experts > 512u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_swiglu_expert_union_dual_tier: invalid M/top_k/num_experts");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_gate_exps; (void)W_up_exps; (void)W_down_exps;
  (void)expert_ids_dev; (void)expert_weights_dev; (void)x_dev; (void)scratch;
  (void)y_out_dev; (void)max_unique_experts; (void)row_weights_dev; (void)i_active;
  (void)split_threshold;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const uint32_t eff_budget =
      (max_unique_experts > 0u) ? max_unique_experts : moe_spec_budget_from_env();
  const MoeDualTierPlan plan = plan_moe_dual_tier_dispatch(
      W_gate_exps, W_up_exps, W_down_exps, M, top_k, num_experts, moe_dual_tier_enabled(),
      xmx_verify_enabled(), eff_budget, i_active, split_threshold);
  const bool scratch_dual_ready =
      (scratch.sparse_expert_ids_dev != nullptr && scratch.sparse_pair_offsets_dev != nullptr &&
       scratch.sparse_pair_counts_dev != nullptr && scratch.num_sparse_dev != nullptr &&
       scratch.dense_expert_ids_dev != nullptr && scratch.dense_pair_offsets_dev != nullptr &&
       scratch.dense_pair_counts_dev != nullptr && scratch.num_dense_dev != nullptr);
  const bool w4_special =
      moe_w4_dpas_selected(W_gate_exps, W_up_exps, W_down_exps, M, top_k, i_active) ||
      moe_w4_fused_simt_selected(W_gate_exps, W_up_exps, W_down_exps, M, top_k, i_active);
  if (w4_special || !plan.use_dual_tier || !scratch_dual_ready) {
    return moe_swiglu_expert_union(exec, W_gate_exps, W_up_exps, W_down_exps, expert_ids_dev,
                                   expert_weights_dev, M, top_k, num_experts, x_dev, scratch,
                                   y_out_dev, max_unique_experts, row_weights_dev, i_active);
  }
  if (!exec.modules || !expert_ids_dev || !expert_weights_dev || !x_dev || !y_out_dev ||
      !scratch.mid_buf_dev || !scratch.exp_out_buf_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_swiglu_expert_union_dual_tier: missing device buffers");
  }

  const uint32_t inter_dim = W_gate_exps.rows;
  const uint32_t hidden_size = W_gate_exps.cols;
  const MoeEuW4Route route =
      moe_eu_select_w4_route(M, moe_eu_v4_enabled(), moe_eu_v2_enabled(), moe_eu_v3_enabled(),
                             moe_eu_m5_single_enabled());

  // CODING_STANDARDS §2.3: force auto_barrier = true on ALL intermediate stages;
  // honor caller's exec.auto_barrier ONLY on the final reduce launch.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  // 1. Single-launch GPU dual-tier builder (cnt <= threshold -> sparse, cnt > threshold -> dense)
  auto r = moe_build_expert_union_dual_tier(internal_exec, expert_ids_dev, M, top_k, num_experts,
                                            plan.split_threshold, scratch);
  if (!r.ok()) return r;

  // 2a. Sparse tier Gate+Up+SwiGLU (coalesced SG=8 SIMT)
  r = launch_eu_gate_up_simt(internal_exec, W_gate_exps, W_up_exps, scratch.sparse_expert_ids_dev,
                             scratch.sparse_pair_offsets_dev, scratch.sparse_pair_counts_dev,
                             scratch.sorted_token_ids_dev, scratch.num_sparse_dev, x_dev,
                             scratch.mid_buf_dev, inter_dim, inter_dim, hidden_size, /*i_active=*/0u,
                             route, plan.max_sparse_launch);
  if (!r.ok()) return r;

  // 2b. Dense tier Gate+Up+SwiGLU (SG=8 XMX dpas 8x8x16, disjoint mid_buf spans)
  if (plan.max_dense_launch > 0u) {
    r = launch_eu_gate_up_xmx(internal_exec, W_gate_exps, W_up_exps, scratch.dense_expert_ids_dev,
                              scratch.dense_pair_offsets_dev, scratch.dense_pair_counts_dev,
                              scratch.sorted_token_ids_dev, scratch.num_dense_dev, x_dev,
                              scratch.mid_buf_dev, inter_dim, hidden_size, plan.max_dense_launch);
    if (!r.ok()) return r;
  }

  // 3a. Sparse tier Down (coalesced SG=8 SIMT)
  r = launch_eu_down_simt(internal_exec, W_down_exps, scratch.sparse_expert_ids_dev,
                          scratch.sparse_pair_offsets_dev, scratch.sparse_pair_counts_dev,
                          scratch.num_sparse_dev, scratch.mid_buf_dev, scratch.exp_out_buf_dev,
                          hidden_size, inter_dim, inter_dim, /*i_active=*/0u, route,
                          plan.max_sparse_launch);
  if (!r.ok()) return r;

  // 3b. Dense tier Down (SG=8 XMX dpas 8x8x16, disjoint exp_out_buf spans)
  if (plan.max_dense_launch > 0u) {
    r = launch_eu_down_xmx(internal_exec, W_down_exps, scratch.dense_expert_ids_dev,
                           scratch.dense_pair_offsets_dev, scratch.dense_pair_counts_dev,
                           scratch.num_dense_dev, scratch.mid_buf_dev, scratch.exp_out_buf_dev,
                           hidden_size, inter_dim, plan.max_dense_launch);
    if (!r.ok()) return r;
  }

  // 4. Deterministic atomic-free weighted reduction across ALL M * top_k exact pairs!
  return launch_eu_reduce(exec, scratch.exp_out_buf_dev, expert_weights_dev,
                          scratch.inv_pair_pos_dev, y_out_dev, M, top_k, hidden_size);
#endif
}

Result<void> hc_down_silu_split_small_m(const XeExecContext& exec,
                                        const QuantMatrixView& W_down_or_di,
                                        const float* x_norm_dev,
                                        float* lo_out_dev,
                                        float* inject_out_dev,
                                        uint32_t M,
                                        uint32_t hc_lowrank,
                                        uint32_t hc_count) {
  if (!hc_mix_dtype_supported(W_down_or_di.dtype)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_down_silu_split_small_m: unsupported dtype");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_down_or_di; (void)x_norm_dev; (void)lo_out_dev;
  (void)inject_out_dev; (void)M; (void)hc_lowrank; (void)hc_count;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "hc_down_silu_split_small_m: null module cache");
  }
  if (M == 0u || M > 16u || !W_down_or_di.data || !x_norm_dev || !lo_out_dev || hc_count == 0u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_down_silu_split_small_m: unsupported args/dtype");
  }
  const uint32_t eff_gs =
      (W_down_or_di.dtype == ArcjetDType::Q8_0_XE || W_down_or_di.group_size == 0u)
          ? 32u
          : static_cast<uint32_t>(W_down_or_di.group_size);
  if (W_down_or_di.dtype == ArcjetDType::W4_XE) {
    if (eff_gs == 32u) {
      return hc_down_silu_split_w4_g32_fp16inj(exec, W_down_or_di, nullptr, x_norm_dev, lo_out_dev,
                                               inject_out_dev, M, hc_lowrank, hc_count);
    }
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "hc_down_silu_split_small_m: W4_XE requires group_size == 32 (non-g32 W4 HC kernels removed)");
  }
  if ((W_down_or_di.dtype == ArcjetDType::W8_XE || W_down_or_di.dtype == ArcjetDType::Q8_0_XE) &&
      eff_gs == 32u) {
    return hc_down_silu_split_w8_g32_fp16inj(exec, W_down_or_di, nullptr, x_norm_dev, lo_out_dev,
                                             inject_out_dev, M, hc_lowrank, hc_count);
  }
  if (W_down_or_di.dtype == ArcjetDType::Q5_K_XE) {
    return hc_down_silu_split_q5_k_xe(exec, W_down_or_di, nullptr, x_norm_dev, lo_out_dev,
                                      inject_out_dev, M, hc_lowrank, hc_count);
  }
  const char* sfx = dtype_suffix(W_down_or_di.dtype);
  if (!sfx) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "hc_down_silu_split_small_m: unsupported dtype");
  }
  const std::string kname = std::string("mtp_hc_down_silu_split_") + sfx;
  auto kres = exec.modules->get_kernel(kModMtp, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  const uint32_t nb_cnt = (W_down_or_di.rows + 7u) >> 3;
  const uint32_t n_steps = compute_strided_steps(
      W_down_or_di.dtype, W_down_or_di.cols, W_down_or_di.group_size,
      quant_w4_any_zp(W_down_or_di));
  const uint32_t max_kpar = std::max(1u, std::min(16u, n_steps / 4u));
  uint32_t k_par = clamp_pow2_le(std::min(max_kpar, (512u + nb_cnt - 1u) / nb_cnt), 16u);
  if (k_par < 1u) k_par = 1u;

  const uint32_t gs_shift = group_size_to_shift(W_down_or_di.dtype, W_down_or_di.group_size);
  const uint32_t has_zp = quant_w4_zp_mode(W_down_or_di);
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  for (uint32_t j0 = 0u; j0 < M; j0 += 5u) {
    const uint32_t cnt = std::min(5u, M - j0);
    const bool last = (j0 + cnt >= M);
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, W_down_or_di.data); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, x_norm_dev + static_cast<size_t>(j0) * W_down_or_di.cols); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, lo_out_dev + static_cast<size_t>(j0) * hc_lowrank); if (!r.ok()) return r;
    float* inj_chunk = inject_out_dev ? (inject_out_dev + static_cast<size_t>(j0) * hc_count) : nullptr;
    r = detail::set_arg(k, a++, inj_chunk); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, cnt); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_down_or_di.rows); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_down_or_di.cols); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gs_shift); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, has_zp); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_lowrank); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
    r = detail::launch_1d(last ? exec : internal_exec, k, nb_cnt, k_par * 8u);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

Result<void> hc_up_mix_collapse_small_m(const XeExecContext& exec,
                                        const QuantMatrixView& W_up,
                                        const float* lo_dev,
                                        const float* x_norm_dev,
                                        float* mixed_out_dev,
                                        uint32_t M,
                                        uint32_t hc_count,
                                        uint32_t hidden_size) {
  if (!hc_mix_dtype_supported(W_up.dtype)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_up_mix_collapse_small_m: unsupported dtype");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_up; (void)lo_dev; (void)x_norm_dev;
  (void)mixed_out_dev; (void)M; (void)hc_count; (void)hidden_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "hc_up_mix_collapse_small_m: null module cache");
  }
  if (M == 0u || M > 16u || !W_up.data || !lo_dev || !x_norm_dev || !mixed_out_dev ||
      (hidden_size & 7u) != 0u || hc_count == 0u || hc_count > 8u ||
      W_up.rows != hc_count * hidden_size) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_up_mix_collapse_small_m: unsupported args/dtype");
  }
  const uint32_t eff_gs =
      (W_up.dtype == ArcjetDType::Q8_0_XE || W_up.group_size == 0u)
          ? 32u
          : static_cast<uint32_t>(W_up.group_size);
  if (W_up.dtype == ArcjetDType::W4_XE) {
    if (eff_gs == 32u) {
      return hc_up_mix_collapse_w4_g32(exec, W_up, lo_dev, x_norm_dev, mixed_out_dev, M, hc_count,
                                       hidden_size);
    }
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "hc_up_mix_collapse_small_m: W4_XE requires group_size == 32 (non-g32 W4 HC kernels removed)");
  }
  if ((W_up.dtype == ArcjetDType::W8_XE || W_up.dtype == ArcjetDType::Q8_0_XE) && eff_gs == 32u) {
    return hc_up_mix_collapse_w8_g32(exec, W_up, lo_dev, x_norm_dev, mixed_out_dev, M, hc_count,
                                     hidden_size);
  }
  if (W_up.dtype == ArcjetDType::Q6_K_XE) {
    return hc_up_mix_collapse_q6_k_xe(exec, W_up, lo_dev, x_norm_dev, mixed_out_dev, M, hc_count,
                                      hidden_size);
  }
  if (W_up.dtype == ArcjetDType::Q5_K_XE) {
    return hc_up_mix_collapse_q5_k_xe(exec, W_up, lo_dev, x_norm_dev, mixed_out_dev, M, hc_count,
                                      hidden_size);
  }
  const char* sfx = dtype_suffix(W_up.dtype);
  if (!sfx) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "hc_up_mix_collapse_small_m: unsupported dtype");
  }
  const std::string kname = std::string("mtp_hc_up_mix_collapse_") + sfx;
  auto kres = exec.modules->get_kernel(kModMtp, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  const uint32_t nb_d_cnt = hidden_size >> 3;
  const uint32_t n_steps =
      compute_strided_steps(W_up.dtype, W_up.cols, W_up.group_size, quant_w4_any_zp(W_up));
  uint32_t k_par = 1u;
  if (nb_d_cnt * hc_count < 512u) {
    if (n_steps >= 16u && hc_count * 4u <= 32u) {
      k_par = 4u;
    } else if (n_steps >= 8u && hc_count * 2u <= 32u) {
      k_par = 2u;
    }
  }
  const uint32_t sgs_per_nbd = hc_count * k_par;
  uint32_t nb_per_wg = 1u;
  if (sgs_per_nbd < 8u && nb_d_cnt >= 2u) {
    nb_per_wg = std::max(1u, std::min(8u / sgs_per_nbd, 32u / sgs_per_nbd));
  }
  const uint32_t groups_x = (nb_d_cnt + nb_per_wg - 1u) / nb_per_wg;
  const uint32_t local_x = nb_per_wg * sgs_per_nbd * 8u;

  const uint32_t gs_shift = group_size_to_shift(W_up.dtype, W_up.group_size);
  const uint32_t has_zp = quant_w4_zp_mode(W_up);
  const size_t flat = static_cast<size_t>(hc_count) * hidden_size;
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  for (uint32_t j0 = 0u; j0 < M; j0 += 5u) {
    const uint32_t cnt = std::min(5u, M - j0);
    const bool last = (j0 + cnt >= M);
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, W_up.data); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, lo_dev + static_cast<size_t>(j0) * W_up.cols); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, x_norm_dev + static_cast<size_t>(j0) * flat); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, mixed_out_dev + static_cast<size_t>(j0) * hidden_size); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, cnt); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_up.cols); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gs_shift); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, has_zp); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
    r = detail::launch_1d(last ? exec : internal_exec, k, groups_x, local_x);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

Result<void> eh_fuse_concat(const XeExecContext& exec,
                            const float* tok_emb_dev,
                            const float* h_backbone_dev,
                            const float* w_e_norm_dev,
                            const float* w_h_norm_dev,
                            float* eh_cat_out_dev,
                            uint32_t T,
                            uint32_t hc_count,
                            uint32_t hidden_size,
                            float eps) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)tok_emb_dev; (void)h_backbone_dev; (void)w_e_norm_dev;
  (void)w_h_norm_dev; (void)eh_cat_out_dev; (void)T; (void)hc_count;
  (void)hidden_size; (void)eps;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  auto kres = exec.modules->get_kernel(kModMtp, "mtp_eh_fuse_concat_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, tok_emb_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, h_backbone_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_e_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_h_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eh_cat_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * hc_count, 256u);
#endif
}

Result<void> draft_embed_eh_f32(const XeExecContext& exec,
                                const QuantMatrixView& tok_emb,
                                const uint32_t* token_ids_dev,
                                const float* h_backbone_dev,
                                const float* w_e_norm_dev,
                                const float* w_h_norm_dev,
                                float* eh_cat_out_dev,
                                uint32_t hc_count,
                                uint32_t hidden_size,
                                float eps) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)tok_emb; (void)token_ids_dev; (void)h_backbone_dev;
  (void)w_e_norm_dev; (void)w_h_norm_dev; (void)eh_cat_out_dev;
  (void)hc_count; (void)hidden_size; (void)eps;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const char* kname = draft_embed_eh_kernel_name(tok_emb);
  if (kname == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "draft_embed_eh_f32: unsupported tok_emb");
  }
  if (!exec.modules || token_ids_dev == nullptr || h_backbone_dev == nullptr ||
      w_e_norm_dev == nullptr || w_h_norm_dev == nullptr || eh_cat_out_dev == nullptr ||
      hc_count == 0u || hidden_size == 0u || tok_emb.cols != hidden_size) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "draft_embed_eh_f32: invalid args");
  }
  auto kres = exec.modules->get_kernel(kModMtp, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, tok_emb.data);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, token_ids_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, h_backbone_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_e_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_h_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eh_cat_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tok_emb.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tok_emb.cols);
  if (!r.ok()) return r;
  const uint32_t gs_shift = group_size_to_shift(tok_emb.dtype, tok_emb.group_size);
  if (gs_shift != 0u) {
    r = detail::set_arg(k, a++, gs_shift);
    if (!r.ok()) return r;
  }
  r = detail::set_arg(k, a++, eps);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, hc_count, 256u);
#endif
}

Result<void> conv1d_state_advance(const XeExecContext& exec,
                                  const float* x_dev,
                                  uint32_t x_stride,
                                  float* conv_state_dev,
                                  uint32_t conv_pos,
                                  uint32_t hist_len,
                                  uint32_t commit_n,
                                  uint32_t channels) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_dev; (void)x_stride; (void)conv_state_dev;
  (void)conv_pos; (void)hist_len; (void)commit_n; (void)channels;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (commit_n == 0u || channels == 0u) return Result<void>::Ok();
  auto kres = exec.modules->get_kernel(kModMtp, "mtp_conv1d_state_advance_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_stride);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, conv_state_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, conv_pos);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hist_len);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, commit_n);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, channels);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (channels + 63u) / 64u, 64u);
#endif
}

Result<void> argmax_f32(const XeExecContext& exec,
                        const float* logits_dev,
                        uint32_t* argmax_out_dev,
                        uint32_t M,
                        uint32_t vocab_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)logits_dev; (void)argmax_out_dev; (void)M; (void)vocab_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (M == 0u || vocab_size == 0u) return Result<void>::Ok();

  if (M <= kArgmaxMaxRows && vocab_size >= 1024u && exec.ctx != nullptr &&
      exec.ctx->context() != nullptr) {
    auto sres = acquire_argmax_scratch(exec);
    if (!sres.ok()) return Result<void>::Err(sres.error(), sres.message());
    const auto sv = sres.value();

    XeExecContext internal_exec = exec;
    internal_exec.auto_barrier = true;
    {
      auto kres = exec.modules->get_kernel(kModMtp, "mtp_argmax_stage1_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0;
      auto r = detail::set_arg(k, a++, logits_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, sv.part_val);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, sv.part_id);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, sv.part_ok);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, vocab_size);
      if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, k, kArgmaxGroups, 256u, M, 1u);
      if (!r.ok()) return r;
    }
    {
      auto kres = exec.modules->get_kernel(kModMtp, "mtp_argmax_stage2_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0;
      auto r = detail::set_arg(k, a++, sv.part_val);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, sv.part_id);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, sv.part_ok);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, argmax_out_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, kArgmaxGroups);
      if (!r.ok()) return r;
      return detail::launch_1d(exec, k, M, 32u);
    }
  }

  auto kres = exec.modules->get_kernel(kModMtp, "mtp_argmax_f32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, logits_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, argmax_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, vocab_size);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, M, 256u);
#endif
}

Result<void> full_accept_commit(const XeExecContext& exec,
                                const float* res_hc_dev,
                                float* h_last_dev,
                                uint32_t accepted_count,
                                uint32_t flat_dim,
                                uint16_t* mtp_k_cache_dev,
                                uint16_t* mtp_v_cache_dev,
                                uint16_t* mtp_idx_k_raw_dev,
                                uint16_t* mtp_idx_k_pool_dev,
                                uint32_t zero_skipped_slot,
                                uint32_t skipped_pos,
                                uint32_t qsa_kvdim,
                                uint32_t idx_hd,
                                uint32_t kpool) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)res_hc_dev; (void)h_last_dev; (void)accepted_count; (void)flat_dim;
  (void)mtp_k_cache_dev; (void)mtp_v_cache_dev; (void)mtp_idx_k_raw_dev; (void)mtp_idx_k_pool_dev;
  (void)zero_skipped_slot; (void)skipped_pos; (void)qsa_kvdim; (void)idx_hd; (void)kpool;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  auto kres = exec.modules->get_kernel(kModMtp, "mtp_full_accept_commit_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, res_hc_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, h_last_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, accepted_count);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, flat_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mtp_k_cache_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mtp_v_cache_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mtp_idx_k_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mtp_idx_k_pool_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, zero_skipped_slot);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, skipped_pos);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, qsa_kvdim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_hd);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool);
  if (!r.ok()) return r;

  const uint32_t copy_work = ((flat_dim & 3u) == 0u) ? (flat_dim >> 2) : flat_dim;
  const uint32_t work = std::max({copy_work, qsa_kvdim, idx_hd, 1u});
  return detail::launch_1d(exec, k, (work + 63u) / 64u, 64u);
#endif
}

Result<void> copy_f4(const XeExecContext& exec,
                     void* dst_dev,
                     const void* src_dev,
                     uint64_t bytes) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)dst_dev; (void)src_dev; (void)bytes;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (bytes == 0ULL) return Result<void>::Ok();
  if (!dst_dev || !src_dev || (bytes & 15ULL) != 0ULL) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "copy_f4: invalid args or unaligned size");
  }
  auto kres = exec.modules->get_kernel(kModMtp, "mtp_copy_f4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint64_t count4 = bytes >> 4;
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, dst_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, src_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, count4);
  if (!r.ok()) return r;
  constexpr uint32_t kLx = 256u;
  const uint32_t gx = static_cast<uint32_t>(
      std::min<uint64_t>(2048ULL, (count4 + kLx - 1ULL) / kLx));
  return detail::launch_1d(exec, k, gx, kLx);
#endif
}

Result<void> qsa_flash_verify_gqa8_split(const XeExecContext& exec,
                                         const float* q_dev,
                                         const uint16_t* k_cache_fp16_dev,
                                         const uint16_t* v_cache_fp16_dev,
                                         const uint8_t* visible_mask_dev,
                                         float* split_acc_dev,
                                         float* split_ml_dev,
                                         uint32_t pos0,
                                         uint32_t M,
                                         uint32_t num_q_heads,
                                         uint32_t num_kv_heads,
                                         uint32_t num_splits,
                                         bool use_mask) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)k_cache_fp16_dev; (void)v_cache_fp16_dev;
  (void)visible_mask_dev; (void)split_acc_dev; (void)split_ml_dev; (void)pos0;
  (void)M; (void)num_q_heads; (void)num_kv_heads; (void)num_splits; (void)use_mask;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (M == 0u || M > 8u || num_kv_heads == 0u || (num_q_heads % num_kv_heads) != 0u ||
      num_splits == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_flash_verify_gqa8_split: invalid args");
  }
  const uint32_t gqa_group = num_q_heads / num_kv_heads;
  if (M * gqa_group < 8u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "qsa_flash_verify_gqa8_split: M*gqa_group must be >= 8");
  }
  const uint32_t local_x = M * gqa_group * 16u;
  if (local_x > 1024u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "qsa_flash_verify_gqa8_split: M*gqa_group*16 exceeds 1024");
  }
  auto kres = exec.modules->get_kernel(kModMtp, "mtp_qsa_flash_verify_gqa8_split_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t use_mask_u32 = use_mask ? 1u : 0u;
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, visible_mask_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, split_acc_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, split_ml_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_splits); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, use_mask_u32); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, num_kv_heads * num_splits, local_x);
#endif
}

bool draft_w4_gemv_supported(const QuantMatrixView& W) noexcept {
  return draft_w4_mode_t02(W) >= 0;
}

bool draft_multi_w4_gemv_compatible(const QuantMatrixView* Ws, uint32_t count) noexcept {
  if (Ws == nullptr || count == 0u || count > 5u) return false;
  const uint32_t K = Ws[0].cols;
  const bool g128 = w4_g128_kernels_selected(Ws[0]);
  const uint32_t gs_shift0 = group_size_to_shift(Ws[0].dtype, Ws[0].group_size);
  for (uint32_t i = 0u; i < count; ++i) {
    const QuantMatrixView& W = Ws[i];
    if (draft_w4_mode_t02(W) < 0 || W.cols != K) return false;
    if (w4_g128_kernels_selected(W) != g128) return false;
    if (g128 && group_size_to_shift(W.dtype, W.group_size) != gs_shift0) return false;
  }
  return true;
}

Result<void> draft_head_w4_matvec_f32(const XeExecContext& exec,
                                      const QuantMatrixView& W,
                                      const float* x_dev,
                                      float* y_dev) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)x_dev; (void)y_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || W.data == nullptr || x_dev == nullptr || y_dev == nullptr ||
      W.rows == 0u || W.cols == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "draft_head_w4_matvec_f32: invalid arguments");
  }
  const uint32_t rb = draft_head_rb_from_env();
  const char* kname = draft_head_w4_kernel_name(W, rb);
  if (kname == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "draft_head_w4_matvec_f32: unsupported matrix");
  }
  auto kres = exec.modules->get_kernel(kModMtp, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W.data);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, y_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.cols);
  if (!r.ok()) return r;
  const uint32_t gs_shift = group_size_to_shift(W.dtype, W.group_size);
  if (gs_shift != 0u) {
    r = detail::set_arg(k, a++, gs_shift);
    if (!r.ok()) return r;
  }
  const DraftHeadLaunchGeometry geo = draft_head_w4_geometry(W.rows, rb);
  if (geo.groups_x == 0u) return Result<void>::Ok();
  return detail::launch_1d(exec, k, geo.groups_x, geo.local_x, 1u, 1u);
#endif
}

Result<void> draft_multi_w4_gemv_f32(const XeExecContext& exec,
                                     const float* x_dev,
                                     const QuantMatrixView* Ws,
                                     float* const* y_devs,
                                     uint32_t count) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_dev; (void)Ws; (void)y_devs; (void)count;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || x_dev == nullptr || Ws == nullptr || y_devs == nullptr || count == 0u ||
      count > 5u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "draft_multi_w4_gemv_f32: invalid arguments");
  }
  const uint32_t K = Ws[0].cols;
  const bool g128 = w4_g128_kernels_selected(Ws[0]);
  const uint32_t gs_shift0 = group_size_to_shift(Ws[0].dtype, Ws[0].group_size);
  uint32_t mode_mask = 0u;
  uint32_t groups = 0u;
  const void* w_ptr[5] = {};
  const void* y_ptr[5] = {};
  uint32_t n_arg[5] = {};
  for (uint32_t i = 0u; i < 5u; ++i) {
    if (i >= count) {
      // Unused slots: N = 0 yields zero work-groups; keep valid non-null pointers.
      w_ptr[i] = Ws[0].data;
      y_ptr[i] = y_devs[0];
      n_arg[i] = 0u;
      continue;
    }
    const QuantMatrixView& W = Ws[i];
    if (W.data == nullptr || y_devs[i] == nullptr || W.rows == 0u || W.cols != K) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "draft_multi_w4_gemv_f32: invalid matrix/output");
    }
    const int mode = draft_w4_mode_t02(W);
    if (mode < 0) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "draft_multi_w4_gemv_f32: unsupported matrix");
    }
    if (w4_g128_kernels_selected(W) != g128 ||
        (g128 && group_size_to_shift(W.dtype, W.group_size) != gs_shift0)) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "draft_multi_w4_gemv_f32: mixed group sizes unsupported");
    }
    if (mode == 1) mode_mask |= (1u << i);
    const uint32_t nb_cnt = (W.rows + 7u) >> 3;
    groups += (mode == 1) ? nb_cnt : ((nb_cnt + 15u) >> 4);
    w_ptr[i] = W.data;
    y_ptr[i] = y_devs[i];
    n_arg[i] = W.rows;
  }
  if (groups == 0u) return Result<void>::Ok();
  const char* kname = g128 ? "mtp_draft_multi_w4_gemv_g128_kernel"
                           : "mtp_draft_multi_w4_gemv_kernel";
  auto kres = exec.modules->get_kernel(kModMtp, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  for (uint32_t i = 0u; i < 5u; ++i) {
    auto r = detail::set_arg(k, a++, w_ptr[i]);
    if (!r.ok()) return r;
  }
  auto r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  for (uint32_t i = 0u; i < 5u; ++i) {
    r = detail::set_arg(k, a++, y_ptr[i]);
    if (!r.ok()) return r;
  }
  for (uint32_t i = 0u; i < 5u; ++i) {
    r = detail::set_arg(k, a++, n_arg[i]);
    if (!r.ok()) return r;
  }
  r = detail::set_arg(k, a++, K);
  if (!r.ok()) return r;
  if (g128) {
    r = detail::set_arg(k, a++, gs_shift0);
    if (!r.ok()) return r;
  }
  r = detail::set_arg(k, a++, mode_mask);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, groups, 128u, 1u, 1u);
#endif
}


Result<void> verify_router_f32(const XeExecContext& exec,
                               const QuantMatrixView& W,
                               const float* A_dev,
                               float* C_dev,
                               uint32_t M) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)A_dev; (void)C_dev; (void)M;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!verify_router_f32_supported(W, M)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "verify_router_f32: unsupported matrix/M");
  }
  if (!exec.modules || !A_dev || !C_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "verify_router_f32: invalid args");
  }
  auto kres = exec.modules->get_kernel(kModMtp, "mtp_verify_router_f32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const VerifyRouterGeometry geo = verify_router_f32_geometry(W.rows, W.cols);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W.data);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, A_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, C_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, geo.k_par);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, geo.groups_x, geo.local_x, 1u, 1u);
#endif
}

Result<void> verify_router_topk_softmax(const XeExecContext& exec,
                                        const float* router_logits_dev,
                                        uint32_t* expert_ids_out_dev,
                                        float* expert_weights_out_dev,
                                        uint32_t T,
                                        uint32_t num_experts,
                                        uint32_t top_k,
                                        const RouterTailConfig& tail_cfg) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)router_logits_dev; (void)expert_ids_out_dev;
  (void)expert_weights_out_dev; (void)T; (void)num_experts; (void)top_k; (void)tail_cfg;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (T == 0u || !verify_router_topk_supported(num_experts, top_k)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "verify_router_topk_softmax: unsupported shape");
  }
  if (!exec.modules || !router_logits_dev || !expert_ids_out_dev || !expert_weights_out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "verify_router_topk_softmax: invalid args");
  }
  auto kres = exec.modules->get_kernel(kModMtp, "mtp_verify_router_topk_softmax_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, router_logits_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, expert_ids_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, expert_weights_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_experts);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, top_k);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tail_cfg.expert_nu);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tail_cfg.rho_out);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tail_cfg.eps2_tail);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T, 64u, 1u, 1u);
#endif
}

Result<void> verify_router_topk_softmax(const XeExecContext& exec,
                                        const float* router_logits_dev,
                                        uint32_t* expert_ids_out_dev,
                                        float* expert_weights_out_dev,
                                        uint32_t T,
                                        uint32_t num_experts,
                                        uint32_t top_k) {
  return verify_router_topk_softmax(exec, router_logits_dev, expert_ids_out_dev,
                                    expert_weights_out_dev, T, num_experts, top_k,
                                    router_tail_config_from_env());
}

Result<void> verify_shared_gate_up_swiglu(const XeExecContext& exec,
                                          const QuantMatrixView& W_gate,
                                          const QuantMatrixView& W_up,
                                          const float* x_dev,
                                          float* swiglu_out_dev,
                                          uint32_t M) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_gate; (void)W_up; (void)x_dev; (void)swiglu_out_dev; (void)M;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!verify_shared_gate_up_supported(W_gate, W_up, M)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "verify_shared_gate_up_swiglu: unsupported matrices/M");
  }
  if (!exec.modules || !x_dev || !swiglu_out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "verify_shared_gate_up_swiglu: invalid args");
  }
  auto kres = exec.modules->get_kernel(kModMtp, "mtp_verify_shared_gate_up_swiglu_w4_xe_g32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const VerifySharedGeometry geo = verify_shared_gate_up_geometry(W_gate.rows, W_gate.cols);
  if (geo.local_x == 0u || geo.local_x > 128u || geo.k_par == 0u ||
      (geo.local_x >> 3) % geo.k_par != 0u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "verify_shared_gate_up_swiglu: unsupported geometry");
  }
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W_gate.data);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_up.data);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, swiglu_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_gate.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_gate.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, geo.k_par);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, geo.groups_x, geo.local_x, 1u, 1u);
#endif
}

bool xmx_verify_enabled() noexcept {
  return verify_env_default_enabled("ARCJET_MTP_XMX_VERIFY", "disabled", /*default_val=*/false);
}

bool xmx_verify_matmul_supported(const QuantMatrixView& W, uint32_t M) noexcept {
  if (M < 5u || M > 16u) return false;
  if (W.data == nullptr || W.rows == 0u || W.cols == 0u) return false;
  if (W.dtype != ArcjetDType::W4_XE && W.dtype != ArcjetDType::W8_XE &&
      W.dtype != ArcjetDType::Q8_0_XE) {
    return false;
  }
  const uint32_t eff_gs =
      (W.dtype == ArcjetDType::Q8_0_XE || W.group_size == 0u)
          ? 32u
          : static_cast<uint32_t>(W.group_size);
  if (eff_gs != 32u && eff_gs != 128u) return false;
  if (W.dtype != ArcjetDType::W4_XE && W.has_zero_point) return false;
  return true;
}

bool xmx_verify_should_dispatch_dense(const QuantMatrixView& W, uint32_t M) noexcept {
  return xmx_verify_enabled() && xmx_verify_matmul_supported(W, M);
}

XmxVerifyMatmulGeometry xmx_verify_matmul_geometry(const QuantMatrixView& W, uint32_t M) noexcept {
  XmxVerifyMatmulGeometry out{};
  out.two_tile = (M > 8u);
  const uint32_t nb_cnt = (W.rows + 7u) >> 3;
  const uint32_t eff_gs =
      (W.dtype == ArcjetDType::Q8_0_XE || W.group_size == 0u)
          ? 32u
          : static_cast<uint32_t>(W.group_size);
  const uint32_t k_pad = ((W.cols + eff_gs - 1u) / eff_gs) * eff_gs;
  const uint32_t kb32 = k_pad >> 5;
  uint32_t k_par = 1u;
  if (!out.two_tile && nb_cnt <= 32u && kb32 >= 16u) {
    k_par = 4u;
  } else if (nb_cnt < 128u && kb32 >= 8u) {
    k_par = 2u;
  }
  out.k_par = k_par;
  out.nb_per_wg = 8u / k_par;
  out.local_x = 64u;
  out.groups_x = (nb_cnt + out.nb_per_wg - 1u) / out.nb_per_wg;
  return out;
}

Result<void> xmx_verify_matmul_f32(const XeExecContext& exec,
                                   const QuantMatrixView& W,
                                   const float* A_dev,
                                   float* C_dev,
                                   uint32_t M) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)A_dev; (void)C_dev; (void)M;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !A_dev || !C_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "xmx_verify_matmul_f32: invalid args");
  }
  if (!xmx_verify_matmul_supported(W, M)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "xmx_verify_matmul_f32: unsupported matrix or M");
  }
  const XmxVerifyMatmulGeometry geo = xmx_verify_matmul_geometry(W, M);
  const bool is_w4 = (W.dtype == ArcjetDType::W4_XE);
  const char* kname = is_w4
                          ? (geo.two_tile ? "mtp_xmx_verify_matmul_w4_xe_m16"
                                          : "mtp_xmx_verify_matmul_w4_xe_m8")
                          : (geo.two_tile ? "mtp_xmx_verify_matmul_w8_xe_m16"
                                          : "mtp_xmx_verify_matmul_w8_xe_m8");
  auto kres = exec.modules->get_kernel(kModMtp, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  const uint32_t gs_shift = group_size_to_shift(W.dtype, W.group_size);
  const uint32_t has_zp = quant_w4_zp_mode(W);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W.data);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, A_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, C_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gs_shift);
  if (!r.ok()) return r;
  if (is_w4) {
    r = detail::set_arg(k, a++, has_zp);
    if (!r.ok()) return r;
  }
  r = detail::set_arg(k, a++, geo.k_par);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, geo.groups_x, geo.local_x, 1u, 1u);
#endif
}

bool xmx_verify_moe_supported(const QuantMatrixView& W_gate_exps,
                              const QuantMatrixView& W_up_exps,
                              const QuantMatrixView& W_down_exps,
                              uint32_t M) noexcept {
  if (M < 5u || M > 16u) return false;
  if (!xmx_verify_matmul_supported(W_gate_exps, M) ||
      !xmx_verify_matmul_supported(W_up_exps, M) ||
      !xmx_verify_matmul_supported(W_down_exps, M)) {
    return false;
  }
  if (W_gate_exps.dtype != W_up_exps.dtype || W_gate_exps.group_size != W_up_exps.group_size ||
      quant_w4_zp_mode(W_gate_exps) != quant_w4_zp_mode(W_up_exps) ||
      W_gate_exps.rows != W_up_exps.rows || W_gate_exps.cols != W_up_exps.cols) {
    return false;
  }
  return true;
}

Result<void> moe_swiglu_expert_union_xmx(const XeExecContext& exec,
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
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_gate_exps; (void)W_up_exps; (void)W_down_exps;
  (void)expert_ids_dev; (void)expert_weights_dev; (void)M; (void)top_k;
  (void)num_experts; (void)x_dev; (void)scratch; (void)y_out_dev;
  (void)max_unique_experts; (void)row_weights_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !expert_ids_dev || !expert_weights_dev || !x_dev || !y_out_dev ||
      M == 0u || top_k == 0u || num_experts == 0u || num_experts > 512u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_swiglu_expert_union_xmx: invalid args");
  }
  if (!xmx_verify_moe_supported(W_gate_exps, W_up_exps, W_down_exps, M)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "moe_swiglu_expert_union_xmx: unsupported matrix/M");
  }

  const uint32_t inter_dim = W_gate_exps.rows;
  const uint32_t hidden_size = W_gate_exps.cols;
  const uint32_t max_pairs = M * top_k;
  const uint32_t eff_budget =
      (max_unique_experts > 0u) ? max_unique_experts : moe_spec_budget_from_env();
  const bool use_budgeted = (eff_budget > 0u && scratch.budgeted_weights_dev != nullptr);
  const float* reduce_weights_dev =
      use_budgeted ? scratch.budgeted_weights_dev : expert_weights_dev;

  // CODING_STANDARDS §2.3: force barriers on all internal stages; honor exec.auto_barrier on final.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  // 1. Build compact unique-expert table on GPU (0 CPU sync)
  if (use_budgeted) {
    static const std::string kBuildBudget("mtp_expert_union_build_budgeted_kernel");
    auto kres = exec.modules->get_kernel(mod_mtp_name(), kBuildBudget);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, expert_weights_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, row_weights_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, top_k); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_experts); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eff_budget); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_pair_offsets_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_pair_counts_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.sorted_token_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.inv_pair_pos_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.budgeted_weights_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.num_unique_dev); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, 1u, 256u);
    if (!r.ok()) return r;
  } else {
    auto kres = exec.modules->get_kernel(kModMtp, "mtp_expert_union_build_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, top_k); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_experts); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_pair_offsets_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_pair_counts_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.sorted_token_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.inv_pair_pos_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.num_unique_dev); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, 1u, 256u);
    if (!r.ok()) return r;
  }

  // 2. Single-pass SG=8 XMX Gate+Up+SwiGLU
  {
    const bool gu_w4 = (W_gate_exps.dtype == ArcjetDType::W4_XE);
    const char* kname = gu_w4 ? "mtp_eu_gate_up_swiglu_w4_xe_xmx"
                              : "mtp_eu_gate_up_swiglu_w8_xe_xmx";
    auto kres = exec.modules->get_kernel(kModMtp, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t g_gs_shift = group_size_to_shift(W_gate_exps.dtype, W_gate_exps.group_size);
    const uint32_t g_zp = quant_w4_zp_mode(W_gate_exps);
    const uint32_t nb_cnt = (inter_dim + 7u) >> 3;
    const uint32_t active_kb = (hidden_size + 31u) >> 5;
    const uint32_t k_par = (active_kb >= 4u) ? 2u : 1u;
    const uint32_t nb_per_wg = 8u / k_par;
    const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;

    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, W_gate_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_up_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, g_gs_shift); if (!r.ok()) return r;
    if (gu_w4) {
      r = detail::set_arg(k, a++, g_zp); if (!r.ok()) return r;
    }
    r = detail::set_arg(k, a++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_pair_offsets_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_pair_counts_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.sorted_token_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.num_unique_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, x_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.mid_buf_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, inter_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, gx, 64u, max_pairs, 1u);
    if (!r.ok()) return r;
  }

  // 3. Single-pass SG=8 XMX Down projection
  {
    const bool dn_w4 = (W_down_exps.dtype == ArcjetDType::W4_XE);
    const char* kname = dn_w4 ? "mtp_eu_down_w4_xe_xmx" : "mtp_eu_down_w8_xe_xmx";
    auto kres = exec.modules->get_kernel(kModMtp, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t d_gs_shift = group_size_to_shift(W_down_exps.dtype, W_down_exps.group_size);
    const uint32_t d_zp = quant_w4_zp_mode(W_down_exps);
    const uint32_t nb_cnt = (hidden_size + 7u) >> 3;
    const uint32_t active_kb = (inter_dim + 31u) >> 5;
    const uint32_t k_par = (active_kb >= 4u) ? 2u : 1u;
    const uint32_t nb_per_wg = 8u / k_par;
    const uint32_t gx = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;

    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, W_down_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, d_gs_shift); if (!r.ok()) return r;
    if (dn_w4) {
      r = detail::set_arg(k, a++, d_zp); if (!r.ok()) return r;
    }
    r = detail::set_arg(k, a++, W_down_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_pair_offsets_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_pair_counts_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.num_unique_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.mid_buf_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.exp_out_buf_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, inter_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, gx, 64u, max_pairs, 1u);
    if (!r.ok()) return r;
  }

  // 4. Deterministic vectorized weighted reduction into y_out_dev[M, hidden_size]
  {
    auto kres = exec.modules->get_kernel(kModMtp, "mtp_expert_union_reduce_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, scratch.exp_out_buf_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, reduce_weights_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.inv_pair_pos_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, y_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, top_k); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
    const uint32_t work = ((hidden_size & 3u) == 0u) ? (hidden_size >> 2) : hidden_size;
    const uint32_t gx = (work + 63u) / 64u;
    return detail::launch_1d(exec, k, gx, 64u, M, 1u);
  }
#endif
}

// ============================================================================
// v1.8 T04: APEX_FLOW Expert Union, W4(g32)+FP16inj HC, and VerifyDispatchPlan
// ============================================================================

Result<void> moe_build_expert_union(const XeExecContext& exec,
                                    const uint32_t* expert_ids_dev,
                                    const float* expert_weights_dev,
                                    uint32_t M,
                                    uint32_t top_k,
                                    uint32_t num_experts,
                                    const ExpertUnionScratch& scratch,
                                    uint32_t max_unique_experts,
                                    const float* row_weights_dev) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)expert_ids_dev; (void)expert_weights_dev; (void)M; (void)top_k;
  (void)num_experts; (void)scratch; (void)max_unique_experts; (void)row_weights_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !expert_ids_dev || M == 0u || top_k == 0u || num_experts == 0u ||
      num_experts > 512u || !scratch.unique_expert_ids_dev || !scratch.unique_pair_offsets_dev ||
      !scratch.unique_pair_counts_dev || !scratch.sorted_token_ids_dev ||
      !scratch.inv_pair_pos_dev || !scratch.num_unique_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_build_expert_union: invalid arguments");
  }
  const uint32_t eff_budget =
      (max_unique_experts > 0u) ? max_unique_experts : moe_spec_budget_from_env();
  const bool use_budgeted =
      (eff_budget > 0u && expert_weights_dev != nullptr && scratch.budgeted_weights_dev != nullptr);
  if (use_budgeted) {
    static const std::string kBuildBudget("mtp_expert_union_build_budgeted_kernel");
    auto kres = exec.modules->get_kernel(mod_mtp_name(), kBuildBudget);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, expert_weights_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, row_weights_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, top_k); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_experts); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eff_budget); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_pair_offsets_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.unique_pair_counts_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.sorted_token_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.inv_pair_pos_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.budgeted_weights_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.num_unique_dev); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, 1u, 256u);
  }
  static const std::string kBuildV18("mtp_moe_build_expert_union_v18_kernel");
  auto kres = exec.modules->get_kernel(mod_mtp_name(), kBuildV18);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, expert_ids_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, top_k); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_experts); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.unique_expert_ids_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.unique_pair_offsets_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.unique_pair_counts_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.sorted_token_ids_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.inv_pair_pos_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, scratch.num_unique_dev); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, 1u, 256u);
#endif
}

bool is_v18_small_m_single_pass_dtype(ArcjetDType dt) noexcept {
  return dt == ArcjetDType::FP16_XE || dt == ArcjetDType::W8_XE || dt == ArcjetDType::Q8_0_XE ||
         dt == ArcjetDType::W4_XE || dt == ArcjetDType::IQ4_XS_XE || dt == ArcjetDType::Q4_K_XE ||
         dt == ArcjetDType::Q5_K_XE || dt == ArcjetDType::Q6_K_XE || dt == ArcjetDType::W6_XE ||
         dt == ArcjetDType::W5_XE;
}

const char* small_m_v18_kernel_name(const QuantMatrixView& W,
                                    uint32_t M,
                                    bool wide) noexcept {
  const bool m4 = (!wide && M <= 4u);
  switch (W.dtype) {
    case ArcjetDType::FP16_XE:
      return wide ? "mtp_small_m_matmul_wide_fp16_xe_v18"
                  : (m4 ? "mtp_small_m_matmul_fp16_xe_m4_v18" : "mtp_small_m_matmul_fp16_xe_v18");
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE:
      return wide ? "mtp_small_m_matmul_wide_w8_xe_v18"
                  : (m4 ? "mtp_small_m_matmul_w8_xe_m4_v18" : "mtp_small_m_matmul_w8_xe_v18");
    case ArcjetDType::W4_XE:
      return wide ? "mtp_small_m_matmul_wide_w4_xe_v18"
                  : (m4 ? "mtp_small_m_matmul_w4_xe_m4_v18" : "mtp_small_m_matmul_w4_xe_v18");
    case ArcjetDType::IQ4_XS_XE:
      return wide ? "mtp_small_m_matmul_wide_iq4_xs_xe_v18"
                  : (m4 ? "mtp_small_m_matmul_iq4_xs_xe_m4_v18"
                        : "mtp_small_m_matmul_iq4_xs_xe_v18");
    case ArcjetDType::Q4_K_XE:
      return wide ? "mtp_small_m_matmul_wide_q4_k_xe_v18"
                  : (m4 ? "mtp_small_m_matmul_q4_k_xe_m4_v18" : "mtp_small_m_matmul_q4_k_xe_v18");
    case ArcjetDType::Q5_K_XE:
      return wide ? "mtp_small_m_matmul_wide_q5_k_xe_v18"
                  : (m4 ? "mtp_small_m_matmul_q5_k_xe_m4_v18" : "mtp_small_m_matmul_q5_k_xe_v18");
    case ArcjetDType::Q6_K_XE:
      return wide ? "mtp_small_m_matmul_wide_q6_k_xe_v18"
                  : (m4 ? "mtp_small_m_matmul_q6_k_xe_m4_v18" : "mtp_small_m_matmul_q6_k_xe_v18");
    case ArcjetDType::W6_XE:
      return wide ? "mtp_small_m_matmul_wide_w6_xe_v18"
                  : (m4 ? "mtp_small_m_matmul_w6_xe_m4_v18" : "mtp_small_m_matmul_w6_xe_v18");
    case ArcjetDType::W5_XE:
      return wide ? "mtp_small_m_matmul_wide_w5_xe_v18"
                  : (m4 ? "mtp_small_m_matmul_w5_xe_m4_v18" : "mtp_small_m_matmul_w5_xe_v18");
    case ArcjetDType::FP32:
      return wide ? nullptr : "mtp_small_m_matmul_fp32";
    default:
      return nullptr;
  }
}

bool moe_eu_v4_v18_supported_dtype(ArcjetDType dt) noexcept {
  return dt == ArcjetDType::W4_XE || dt == ArcjetDType::IQ4_XS_XE ||
         dt == ArcjetDType::Q4_K_XE;
}

const char* moe_eu_v4_kernel_name(const QuantMatrixView& W,
                                  bool is_gate_up,
                                  uint32_t i_active) noexcept {
  const uint32_t inter_full = is_gate_up ? W.rows : W.cols;
  const bool full_width = (i_active == 0u || (inter_full > 0u && i_active >= inter_full));
  if (W.dtype == ArcjetDType::W4_XE) {
    if (full_width && !quant_w4_any_zp(W)) {
      if (w4_g128_kernels_selected(W)) {
        return is_gate_up ? "mtp_eu_gate_up_swiglu_w4_xe_v4_g128"
                          : "mtp_eu_down_w4_xe_v4_g128";
      }
      return is_gate_up ? "mtp_eu_gate_up_swiglu_w4_xe_v4" : "mtp_eu_down_w4_xe_v4";
    }
    return is_gate_up ? "mtp_eu_gate_up_swiglu_w4_xe_v4_v18"
                      : "mtp_eu_down_w4_xe_v4_v18";
  }
  if (W.dtype == ArcjetDType::IQ4_XS_XE) {
    return is_gate_up ? "mtp_eu_gate_up_swiglu_iq4_xs_xe_v4_v18"
                      : "mtp_eu_down_iq4_xs_xe_v4_v18";
  }
  if (W.dtype == ArcjetDType::Q4_K_XE) {
    return is_gate_up ? "mtp_eu_gate_up_swiglu_q4_k_xe_v4_v18"
                      : "mtp_eu_down_q4_k_xe_v4_v18";
  }
  return nullptr;
}

const char* hc_down_v18_kernel_name(const QuantMatrixView& W_down,
                                    bool separate_fp16_inject,
                                    uint32_t M) noexcept {
  if (M == 0u) return nullptr;
  const uint32_t eff_gs =
      (W_down.dtype == ArcjetDType::Q8_0_XE || W_down.group_size == 0u)
          ? 32u
          : static_cast<uint32_t>(W_down.group_size);
  if ((W_down.dtype == ArcjetDType::W8_XE || W_down.dtype == ArcjetDType::Q8_0_XE) &&
      eff_gs == 32u) {
    if (!separate_fp16_inject && M <= 5u) return "mtp_hc_down_silu_split_w8_xe";
    return (M <= 4u) ? "hc_down_silu_split_w8_g32_fp16inj_m4"
                     : "hc_down_silu_split_w8_g32_fp16inj";
  }
  if (W_down.dtype == ArcjetDType::Q5_K_XE) {
    if (!separate_fp16_inject && M <= 5u) return "mtp_hc_down_silu_split_q5_k_xe";
    return (M <= 4u) ? "hc_down_silu_split_q5_k_xe_m4_v18" : "hc_down_silu_split_q5_k_xe_v18";
  }
  if (W_down.dtype == ArcjetDType::W4_XE && eff_gs == 32u && !W_down.scale_word_zp) {
    if (M <= 4u) {
      return W_down.has_zero_point ? "hc_down_silu_split_w4_asym_g32_fp16inj_m4"
                                   : "hc_down_silu_split_w4_sym_g32_fp16inj_m4";
    }
    return W_down.has_zero_point ? "hc_down_silu_split_w4_asym_g32_fp16inj"
                                 : "hc_down_silu_split_w4_sym_g32_fp16inj";
  }
  return nullptr;
}

const char* hc_up_v18_kernel_name(const QuantMatrixView& W_up, uint32_t M) noexcept {
  if (M == 0u) return nullptr;
  const uint32_t eff_gs =
      (W_up.dtype == ArcjetDType::Q8_0_XE || W_up.group_size == 0u)
          ? 32u
          : static_cast<uint32_t>(W_up.group_size);
  if ((W_up.dtype == ArcjetDType::W8_XE || W_up.dtype == ArcjetDType::Q8_0_XE) &&
      eff_gs == 32u) {
    return (M <= 5u) ? "mtp_hc_up_mix_collapse_w8_xe" : "hc_up_mix_collapse_w8_g32";
  }
  if (W_up.dtype == ArcjetDType::Q5_K_XE) {
    return (M <= 5u) ? "mtp_hc_up_mix_collapse_q5_k_xe" : "hc_up_mix_collapse_q5_k_xe_v18";
  }
  if (W_up.dtype == ArcjetDType::Q6_K_XE) {
    return (M <= 5u) ? "mtp_hc_up_mix_collapse_q6_k_xe" : "hc_up_mix_collapse_q6_k_xe_v18";
  }
  if (W_up.dtype == ArcjetDType::W4_XE && eff_gs == 32u && !W_up.scale_word_zp) {
    if (M <= 4u) {
      return W_up.has_zero_point ? "hc_up_mix_collapse_w4_asym_g32_m4"
                                 : "hc_up_mix_collapse_w4_sym_g32_m4";
    }
    return W_up.has_zero_point ? "hc_up_mix_collapse_w4_asym_g32"
                               : "hc_up_mix_collapse_w4_sym_g32";
  }
  return nullptr;
}

SmallMVerifyGeometry small_m_verify_geometry(const QuantMatrixView& W) noexcept {
  uint32_t k_par = 1u;
  uint32_t local_x = 64u;
  uint32_t groups_x = 1u;
  if (W.rows == 0u || W.cols == 0u) return SmallMVerifyGeometry{1u, 64u, 1u};

  if (W.dtype == ArcjetDType::FP32) {
    const uint32_t total_k4 = W.cols >> 2;
    if (W.rows >= 128u) {
      k_par = 1u;
      const uint32_t rows_per_wg = std::max(1u, std::min(4u, W.rows));
      local_x = rows_per_wg * 16u;
      groups_x = (W.rows + rows_per_wg - 1u) / rows_per_wg;
    } else {
      const uint32_t max_kpar = std::max(1u, std::min(8u, total_k4 / 64u));
      const uint32_t desired = (256u + W.rows - 1u) / W.rows;
      k_par = clamp_pow2_le_host(std::min(desired, max_kpar), 8u);
      const uint32_t rows_per_wg = std::max(1u, std::min(16u / k_par, W.rows));
      local_x = rows_per_wg * k_par * 16u;
      groups_x = (W.rows + rows_per_wg - 1u) / rows_per_wg;
    }
    return SmallMVerifyGeometry{k_par, local_x, groups_x};
  }

  const uint32_t nb_cnt = (W.rows + 7u) >> 3;
  const uint32_t n_steps = compute_v18_strided_steps(W.dtype, W.cols);
  const uint32_t max_kpar = std::max(1u, std::min(16u, n_steps / 8u));
  if (nb_cnt < 512u && max_kpar >= 2u) {
    const uint32_t desired = (512u + nb_cnt - 1u) / nb_cnt;
    k_par = clamp_pow2_le_host(std::min(desired, max_kpar), 16u);
  }
  uint32_t nb_per_wg = 1u;
  if (k_par == 1u) {
    if (nb_cnt < 16u) {
      nb_per_wg = 2u;
    } else if (nb_cnt < 64u) {
      nb_per_wg = 4u;
    } else {
      nb_per_wg = 8u;
    }
  } else if (k_par <= 16u) {
    if (nb_cnt <= 8u && k_par >= 4u) {
      // Spread narrow-N projections (e.g. [64, 2048], nb_cnt=8) across all 8 Xe-cores.
      nb_per_wg = 1u;
    } else {
      nb_per_wg = std::max(1u, std::min(16u / k_par, nb_cnt));
    }
  }
  local_x = nb_per_wg * k_par * 8u;
  groups_x = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
  return SmallMVerifyGeometry{k_par, local_x, groups_x};
}

HcDownW4Fp16InjGeometry hc_down_w4_g32_fp16inj_geometry(uint32_t down_rows,
                                                        uint32_t flat_cols,
                                                        uint32_t hc_lowrank,
                                                        uint32_t hc_count,
                                                        bool separate_fp16_inject) noexcept {
  const uint32_t lr_nb_cnt = (hc_lowrank + 7u) >> 3;
  const uint32_t down_nb_cnt = (down_rows + 7u) >> 3;
  const uint32_t inj_nb_cnt = separate_fp16_inject ? ((hc_count + 7u) >> 3) : 0u;
  const uint32_t groups_x =
      std::max(1u, (separate_fp16_inject ? lr_nb_cnt : down_nb_cnt) + inj_nb_cnt);
  const uint32_t n_steps = std::max(1u, ((flat_cols + 31u) >> 5) >> 1);
  const uint32_t max_kpar = std::max(1u, std::min(16u, n_steps / 2u));
  const uint32_t k_par =
      clamp_pow2_le_host(std::min(max_kpar, (512u + groups_x - 1u) / groups_x), 16u);
  return HcDownW4Fp16InjGeometry{k_par, k_par * 8u, groups_x};
}

HcUpW4Geometry hc_up_w4_g32_geometry(uint32_t hidden_size,
                                     uint32_t hc_lowrank,
                                     uint32_t hc_count) noexcept {
  if (hidden_size == 0u || hc_count == 0u) return HcUpW4Geometry{1u, 64u, 1u};
  const uint32_t nb_d_cnt = std::max(1u, hidden_size >> 3);
  const uint32_t n_steps = std::max(1u, ((hc_lowrank + 31u) >> 5) >> 1);
  uint32_t k_par = 1u;
  if (nb_d_cnt * hc_count < 512u) {
    if (n_steps >= 8u && hc_count * 4u <= 32u) {
      k_par = 4u;
    } else if (n_steps >= 2u && hc_count * 2u <= 32u) {
      k_par = 2u;
    }
  }
  const uint32_t sgs_per_nbd = hc_count * k_par;
  uint32_t nb_per_wg = 1u;
  if (sgs_per_nbd < 8u && nb_d_cnt >= 2u) {
    nb_per_wg = std::max(1u, std::min(8u / sgs_per_nbd, nb_d_cnt));
  }
  const uint32_t groups_x = (nb_d_cnt + nb_per_wg - 1u) / nb_per_wg;
  const uint32_t local_x = nb_per_wg * sgs_per_nbd * 8u;
  return HcUpW4Geometry{k_par, local_x, groups_x};
}

Result<void> hc_down_silu_split_w4_g32_fp16inj(const XeExecContext& exec,
                                               const QuantMatrixView& W_down,
                                               const QuantMatrixView* W_inject_fp16_opt,
                                               const float* x_norm_dev,
                                               float* lo_out_dev,
                                               float* inject_out_dev,
                                               uint32_t M,
                                               uint32_t hc_lowrank,
                                               uint32_t hc_count) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_down; (void)W_inject_fp16_opt; (void)x_norm_dev;
  (void)lo_out_dev; (void)inject_out_dev; (void)M; (void)hc_lowrank; (void)hc_count;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const uint32_t eff_gs =
      (W_down.group_size == 0u) ? 32u : static_cast<uint32_t>(W_down.group_size);
  if (!exec.modules || M == 0u || hc_count == 0u || hc_lowrank == 0u || !W_down.data ||
      W_down.dtype != ArcjetDType::W4_XE || eff_gs != 32u || !x_norm_dev || !lo_out_dev) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_down_silu_split_w4_g32_fp16inj: requires W4_XE(g32) W_down");
  }
  const bool sep_inj = (W_inject_fp16_opt != nullptr);
  if (sep_inj) {
    if (W_inject_fp16_opt->data == nullptr || inject_out_dev == nullptr ||
        W_inject_fp16_opt->dtype != ArcjetDType::FP16_XE ||
        W_inject_fp16_opt->rows != hc_count || W_inject_fp16_opt->cols != W_down.cols ||
        (hc_lowrank & 7u) != 0u || W_down.rows < hc_lowrank) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "hc_down_silu_split_w4_g32_fp16inj: W_inject must be FP16_XE [hc_count, flat]");
    }
  } else {
    const uint32_t expected_rows =
        (inject_out_dev != nullptr) ? (hc_lowrank + hc_count) : hc_lowrank;
    if (W_down.rows < expected_rows) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "hc_down_silu_split_w4_g32_fp16inj: fused W_down rows smaller than hc_lowrank+hc_count");
    }
  }
  const char* kname_cstr = hc_down_v18_kernel_name(W_down, sep_inj, M);
  if (kname_cstr == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_down_silu_split_w4_g32_fp16inj: unsupported kernel");
  }
  auto kres = exec.modules->get_kernel(mod_mtp_name(), std::string(kname_cstr));
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  const auto geo =
      hc_down_w4_g32_fp16inj_geometry(W_down.rows, W_down.cols, hc_lowrank, hc_count, sep_inj);
  const void* inj_w_ptr = sep_inj ? W_inject_fp16_opt->data : nullptr;
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W_down.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inj_w_ptr); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, lo_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inject_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_down.rows); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_down.cols); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_lowrank); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, geo.groups_x, geo.local_x);
#endif
}

Result<void> hc_up_mix_collapse_w4_g32(const XeExecContext& exec,
                                       const QuantMatrixView& W_up,
                                       const float* lo_dev,
                                       const float* x_norm_dev,
                                       float* mixed_out_dev,
                                       uint32_t M,
                                       uint32_t hc_count,
                                       uint32_t hidden_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_up; (void)lo_dev; (void)x_norm_dev;
  (void)mixed_out_dev; (void)M; (void)hc_count; (void)hidden_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const uint32_t eff_gs = (W_up.group_size == 0u) ? 32u : static_cast<uint32_t>(W_up.group_size);
  if (!exec.modules || M == 0u || !W_up.data || W_up.dtype != ArcjetDType::W4_XE ||
      eff_gs != 32u || !lo_dev || !x_norm_dev || !mixed_out_dev || (hidden_size & 7u) != 0u ||
      hc_count == 0u || hc_count > 8u || W_up.rows != hc_count * hidden_size) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_up_mix_collapse_w4_g32: requires W4_XE(g32) W_up");
  }
  const char* kname_cstr = hc_up_v18_kernel_name(W_up, M);
  if (kname_cstr == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_up_mix_collapse_w4_g32: unsupported kernel");
  }
  auto kres = exec.modules->get_kernel(mod_mtp_name(), std::string(kname_cstr));
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  const auto geo = hc_up_w4_g32_geometry(hidden_size, W_up.cols, hc_count);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W_up.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, lo_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mixed_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_up.cols); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, geo.k_par); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, geo.groups_x, geo.local_x);
#endif
}

uint32_t verify_prefill_moe_min_m_from_env() noexcept {
  const char* v = std::getenv("ARCJET_VERIFY_PREFILL_MOE_MIN_M");
  if (v == nullptr || v[0] == '\0') return 8u;
  for (const char* p = v; *p != '\0'; ++p) {
    const unsigned char c = static_cast<unsigned char>(*p);
    if (c < '0' || c > '9') return 8u;
  }
  char* end = nullptr;
  errno = 0;
  const unsigned long parsed = std::strtoul(v, &end, 10);
  if (errno != 0 || end == v || *end != '\0' || parsed < 2ul || parsed > 64ul) {
    return 8u;
  }
  return static_cast<uint32_t>(parsed);
}

VerifyDispatchOptions verify_dispatch_options_from_env() noexcept {
  VerifyDispatchOptions opts{};
  // Locked SIMT baseline: ARCJET_MTP_XMX_VERIFY=0 by default (Probe 2C & Gate A4).
  opts.xmx_verify_enabled = xmx_verify_enabled();
  opts.force_simt =
      verify_env_default_enabled("ARCJET_WIDE_VERIFY_SIMT", "disabled", /*default_val=*/false);
  opts.force_dense_xmx_wide =
      verify_env_default_enabled("ARCJET_WIDE_VERIFY_DENSE_XMX", "disabled", /*default_val=*/false);
  opts.prefill_moe_min_m = verify_prefill_moe_min_m_from_env();
  return opts;
}

VerifyLinearRoute plan_verify_linear_route(const QuantMatrixView& W,
                                           uint32_t M,
                                           bool is_router,
                                           const VerifyDispatchOptions& opts) noexcept {
  if (M <= 1u) return VerifyLinearRoute::kGemv;

  // CRITICAL INVARIANT (Ticket 04): FP32 and FP16_XE routers ALWAYS execute on coalesced SIMT
  // small_m_matmul / small_m_matmul_wide — NEVER naive matmul_f32 (kGemmPrefill) or kXmxVerify!
  if (is_router || W.dtype == ArcjetDType::FP32) {
    if (W.dtype == ArcjetDType::FP32) {
      return VerifyLinearRoute::kSmallM;
    }
    const uint32_t chunk_cap = is_v18_small_m_dtype(W.dtype) ? 8u : 5u;
    return (M <= chunk_cap) ? VerifyLinearRoute::kSmallM : VerifyLinearRoute::kSmallMWide;
  }

  if (opts.xmx_verify_enabled && !opts.force_simt && xmx_verify_matmul_supported(W, M)) {
    return VerifyLinearRoute::kXmxVerify;
  }

  // Dense projections stay on coalesced small_m_matmul for M <= 8 (single-pass weight stream)
  // and small_m_matmul_wide for M = 9..16 unless explicitly overridden by force_dense_xmx_wide.
  const uint32_t chunk_cap = is_v18_small_m_dtype(W.dtype) ? 8u : 5u;
  if (M <= chunk_cap) {
    return VerifyLinearRoute::kSmallM;
  }
  if (opts.force_dense_xmx_wide && !opts.force_simt && M > 8u) {
    return VerifyLinearRoute::kGemmPrefill;
  }
  return VerifyLinearRoute::kSmallMWide;
}

VerifyDispatchPlan plan_verify_dispatch(uint32_t M,
                                        const QuantMatrixView& w_router,
                                        const QuantMatrixView& w_dense,
                                        const QuantMatrixView& w_moe_gate,
                                        const QuantMatrixView& w_moe_up,
                                        const QuantMatrixView& w_moe_down,
                                        const VerifyDispatchOptions& opts) noexcept {
  VerifyDispatchPlan plan{};
  plan.M = M;
  plan.router_route = plan_verify_linear_route(w_router, M, /*is_router=*/true, opts);
  plan.dense_route = plan_verify_linear_route(w_dense, M, /*is_router=*/false, opts);
  plan.xmx_verify_active = (opts.xmx_verify_enabled && !opts.force_simt);
  plan.fuse_hc_small_m = (M >= 1u && M <= 16u);

  if (M <= 1u) {
    plan.moe_route = VerifyMoeRoute::kDecodeGemv;
    return plan;
  }

  if (plan.xmx_verify_active &&
      xmx_verify_moe_supported(w_moe_gate, w_moe_up, w_moe_down, M)) {
    plan.moe_route = VerifyMoeRoute::kExpertUnionXmx;
    return plan;
  }

  auto effective_gs_host = [](const QuantMatrixView& W) noexcept -> uint32_t {
    if (W.dtype == ArcjetDType::Q8_0_XE) return 32u;
    if (W.dtype == ArcjetDType::W6_XE || W.dtype == ArcjetDType::W5_XE) {
      return (W.group_size == 32u || W.group_size == 64u) ? static_cast<uint32_t>(W.group_size)
                                                          : 64u;
    }
    return (W.group_size == 0u) ? 32u : static_cast<uint32_t>(W.group_size);
  };
  auto is_prefill_moe_dtype = [](ArcjetDType dt) noexcept -> bool {
    return dt != ArcjetDType::FP32 && dt != ArcjetDType::FP16_XE &&
           dt != ArcjetDType::W6_XE && dt != ArcjetDType::W5_XE;
  };
  const bool prefill_moe_eligible =
      (is_prefill_moe_dtype(w_moe_gate.dtype) && w_moe_up.dtype == w_moe_gate.dtype &&
       is_prefill_moe_dtype(w_moe_down.dtype) &&
       quant_w4_zp_mode(w_moe_gate) == quant_w4_zp_mode(w_moe_up) &&
       effective_gs_host(w_moe_gate) == effective_gs_host(w_moe_up));
  const uint32_t min_prefill_m = std::max(2u, opts.prefill_moe_min_m);
  if (!opts.force_simt && prefill_moe_eligible && M >= min_prefill_m) {
    plan.moe_route = VerifyMoeRoute::kGemmPrefill;
    return plan;
  }

  plan.moe_route = VerifyMoeRoute::kExpertUnionV4;
  return plan;
}

VerifyDispatchPlan plan_verify_dispatch(uint32_t M,
                                        const QuantMatrixView& w_router,
                                        const QuantMatrixView& w_dense,
                                        const QuantMatrixView& w_moe_gate,
                                        const QuantMatrixView& w_moe_up,
                                        const QuantMatrixView& w_moe_down) noexcept {
  return plan_verify_dispatch(M, w_router, w_dense, w_moe_gate, w_moe_up, w_moe_down,
                              verify_dispatch_options_from_env());
}

VerifyLinearRoute effective_verify_linear_dispatch_route(
    const QuantMatrixView& W,
    uint32_t M,
    bool is_router,
    const VerifyDispatchOptions& opts) noexcept {
  const VerifyLinearRoute r = plan_verify_linear_route(W, M, is_router, opts);
  if ((r == VerifyLinearRoute::kSmallM || r == VerifyLinearRoute::kSmallMWide) &&
      small_m_should_hijack_xmx(W, M, /*allow_xmx_verify=*/false)) {
    return VerifyLinearRoute::kXmxVerify;
  }
  return r;
}

HcDownW4Fp16InjGeometry hc_down_w8_g32_fp16inj_geometry(uint32_t down_rows,
                                                        uint32_t flat_cols,
                                                        uint32_t hc_lowrank,
                                                        uint32_t hc_count,
                                                        bool separate_fp16_inject) noexcept {
  const uint32_t lr_nb_cnt = (hc_lowrank + 7u) >> 3;
  const uint32_t down_nb_cnt = (down_rows + 7u) >> 3;
  const uint32_t inj_nb_cnt = separate_fp16_inject ? ((hc_count + 7u) >> 3) : 0u;
  const uint32_t groups_x =
      std::max(1u, (separate_fp16_inject ? lr_nb_cnt : down_nb_cnt) + inj_nb_cnt);
  const uint32_t n_steps = std::max(1u, (flat_cols + 31u) >> 5);
  const uint32_t max_kpar = std::max(1u, std::min(16u, n_steps / 2u));
  const uint32_t k_par =
      clamp_pow2_le_host(std::min(max_kpar, (512u + groups_x - 1u) / groups_x), 16u);
  return HcDownW4Fp16InjGeometry{k_par, k_par * 8u, groups_x};
}

HcUpW4Geometry hc_up_w8_g32_geometry(uint32_t hidden_size,
                                     uint32_t hc_lowrank,
                                     uint32_t hc_count) noexcept {
  if (hidden_size == 0u || hc_count == 0u) return HcUpW4Geometry{1u, 64u, 1u};
  const uint32_t nb_d_cnt = std::max(1u, hidden_size >> 3);
  const uint32_t n_steps = std::max(1u, (hc_lowrank + 31u) >> 5);
  uint32_t k_par = 1u;
  if (nb_d_cnt * hc_count < 512u) {
    if (n_steps >= 8u && hc_count * 4u <= 32u) {
      k_par = 4u;
    } else if (n_steps >= 2u && hc_count * 2u <= 32u) {
      k_par = 2u;
    }
  }
  const uint32_t sgs_per_nbd = hc_count * k_par;
  uint32_t nb_per_wg = 1u;
  if (sgs_per_nbd < 8u && nb_d_cnt >= 2u) {
    nb_per_wg = std::max(1u, std::min(8u / sgs_per_nbd, nb_d_cnt));
  }
  const uint32_t groups_x = (nb_d_cnt + nb_per_wg - 1u) / nb_per_wg;
  const uint32_t local_x = nb_per_wg * sgs_per_nbd * 8u;
  return HcUpW4Geometry{k_par, local_x, groups_x};
}

Result<void> hc_down_silu_split_w8_g32_fp16inj(const XeExecContext& exec,
                                               const QuantMatrixView& W_down,
                                               const QuantMatrixView* W_inject_fp16_opt,
                                               const float* x_norm_dev,
                                               float* lo_out_dev,
                                               float* inject_out_dev,
                                               uint32_t M,
                                               uint32_t hc_lowrank,
                                               uint32_t hc_count) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_down; (void)W_inject_fp16_opt; (void)x_norm_dev;
  (void)lo_out_dev; (void)inject_out_dev; (void)M; (void)hc_lowrank; (void)hc_count;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const uint32_t eff_gs =
      (W_down.dtype == ArcjetDType::Q8_0_XE || W_down.group_size == 0u)
          ? 32u
          : static_cast<uint32_t>(W_down.group_size);
  if (!exec.modules || M == 0u || hc_count == 0u || hc_lowrank == 0u || !W_down.data ||
      (W_down.dtype != ArcjetDType::W8_XE && W_down.dtype != ArcjetDType::Q8_0_XE) ||
      eff_gs != 32u || !x_norm_dev || !lo_out_dev) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_down_silu_split_w8_g32_fp16inj: requires W8_XE(g32) W_down");
  }
  if (dense_w8_dpas_hc_down_selected(W_down, W_inject_fp16_opt, M, hc_lowrank, hc_count,
                                     inject_out_dev != nullptr)) {
    return hc_down_silu_split_w8_dpas(exec, W_down, W_inject_fp16_opt, x_norm_dev, lo_out_dev,
                                      inject_out_dev, M, hc_lowrank, hc_count);
  }
  const bool sep_inj = (W_inject_fp16_opt != nullptr);
  if (sep_inj) {
    if (W_inject_fp16_opt->data == nullptr || inject_out_dev == nullptr ||
        W_inject_fp16_opt->dtype != ArcjetDType::FP16_XE ||
        W_inject_fp16_opt->rows != hc_count || W_inject_fp16_opt->cols != W_down.cols ||
        (hc_lowrank & 7u) != 0u || W_down.rows < hc_lowrank) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "hc_down_silu_split_w8_g32_fp16inj: W_inject must be FP16_XE [hc_count, flat]");
    }
  } else {
    const uint32_t expected_rows =
        (inject_out_dev != nullptr) ? (hc_lowrank + hc_count) : hc_lowrank;
    if (W_down.rows < expected_rows) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "hc_down_silu_split_w8_g32_fp16inj: fused W_down rows smaller than hc_lowrank+hc_count");
    }
  }
  const char* kname_cstr = hc_down_v18_kernel_name(W_down, sep_inj, M);
  if (kname_cstr == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_down_silu_split_w8_g32_fp16inj: unsupported kernel");
  }
  auto kres = exec.modules->get_kernel(mod_mtp_name(), std::string(kname_cstr));
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  if (!sep_inj && M <= 5u) {
    const uint32_t nb_cnt = (W_down.rows + 7u) >> 3;
    const uint32_t n_steps = compute_strided_steps(
        W_down.dtype, W_down.cols, W_down.group_size, W_down.has_zero_point);
    const uint32_t max_kpar = std::max(1u, std::min(16u, n_steps / 4u));
    uint32_t k_par = clamp_pow2_le(std::min(max_kpar, (512u + nb_cnt - 1u) / nb_cnt), 16u);
    if (k_par < 1u) k_par = 1u;
    const uint32_t gs_shift = group_size_to_shift(W_down.dtype, W_down.group_size);
    const uint32_t has_zp = W_down.has_zero_point ? 1u : 0u;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, W_down.data); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, lo_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, inject_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_down.rows); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_down.cols); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gs_shift); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, has_zp); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_lowrank); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, nb_cnt, k_par * 8u);
  }

  const auto geo =
      hc_down_w8_g32_fp16inj_geometry(W_down.rows, W_down.cols, hc_lowrank, hc_count, sep_inj);
  const void* inj_w_ptr = sep_inj ? W_inject_fp16_opt->data : nullptr;
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W_down.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inj_w_ptr); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, lo_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inject_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_down.rows); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_down.cols); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_lowrank); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, geo.groups_x, geo.local_x);
#endif
}

Result<void> hc_up_mix_collapse_w8_g32(const XeExecContext& exec,
                                       const QuantMatrixView& W_up,
                                       const float* lo_dev,
                                       const float* x_norm_dev,
                                       float* mixed_out_dev,
                                       uint32_t M,
                                       uint32_t hc_count,
                                       uint32_t hidden_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_up; (void)lo_dev; (void)x_norm_dev;
  (void)mixed_out_dev; (void)M; (void)hc_count; (void)hidden_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const uint32_t eff_gs =
      (W_up.dtype == ArcjetDType::Q8_0_XE || W_up.group_size == 0u)
          ? 32u
          : static_cast<uint32_t>(W_up.group_size);
  if (!exec.modules || M == 0u || !W_up.data ||
      (W_up.dtype != ArcjetDType::W8_XE && W_up.dtype != ArcjetDType::Q8_0_XE) || eff_gs != 32u ||
      !lo_dev || !x_norm_dev || !mixed_out_dev || (hidden_size & 7u) != 0u || hc_count == 0u ||
      hc_count > 8u || W_up.rows != hc_count * hidden_size) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_up_mix_collapse_w8_g32: requires W8_XE(g32) W_up");
  }
  if (dense_w8_dpas_hc_up_selected(W_up, M, hc_count, hidden_size)) {
    return hc_up_mix_collapse_w8_dpas(exec, W_up, lo_dev, x_norm_dev, mixed_out_dev, M, hc_count,
                                      hidden_size);
  }
  const char* kname_cstr = hc_up_v18_kernel_name(W_up, M);
  if (kname_cstr == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_up_mix_collapse_w8_g32: unsupported kernel");
  }
  const std::string* fast = select_hc_up_decode_kernel(W_up, M, hc_count, hidden_size);
  auto kres = fast ? exec.modules->get_kernel(w6_decode_module_name(), *fast)
                   : exec.modules->get_kernel(mod_mtp_name(), std::string(kname_cstr));
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  if (M <= 5u) {
    const uint32_t nb_d_cnt = hidden_size >> 3;
    const uint32_t n_steps =
        compute_strided_steps(W_up.dtype, W_up.cols, W_up.group_size, W_up.has_zero_point);
    uint32_t k_par = 1u;
    if (nb_d_cnt * hc_count < 512u) {
      if (n_steps >= 16u && hc_count * 4u <= 32u) {
        k_par = 4u;
      } else if (n_steps >= 8u && hc_count * 2u <= 32u) {
        k_par = 2u;
      }
    }
    const uint32_t sgs_per_nbd = hc_count * k_par;
    uint32_t nb_per_wg = 1u;
    if (sgs_per_nbd < 8u && nb_d_cnt >= 2u) {
      nb_per_wg = std::max(1u, std::min(8u / sgs_per_nbd, 32u / sgs_per_nbd));
    }
    const uint32_t groups_x = (nb_d_cnt + nb_per_wg - 1u) / nb_per_wg;
    const uint32_t local_x = nb_per_wg * sgs_per_nbd * 8u;
    const uint32_t gs_shift = group_size_to_shift(W_up.dtype, W_up.group_size);
    const uint32_t has_zp = W_up.has_zero_point ? 1u : 0u;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, W_up.data); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, lo_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, mixed_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_up.cols); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gs_shift); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, has_zp); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, groups_x, local_x);
  }

  const auto geo = hc_up_w8_g32_geometry(hidden_size, W_up.cols, hc_count);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W_up.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, lo_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mixed_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_up.cols); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, geo.k_par); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, geo.groups_x, geo.local_x);
#endif
}

HcDownW4Fp16InjGeometry hc_down_q5_k_xe_geometry(uint32_t down_rows,
                                                 uint32_t flat_cols,
                                                 uint32_t hc_lowrank,
                                                 uint32_t hc_count,
                                                 bool separate_fp16_inject) noexcept {
  return hc_down_w4_g32_fp16inj_geometry(down_rows, flat_cols, hc_lowrank, hc_count,
                                         separate_fp16_inject);
}

HcUpW4Geometry hc_up_q5_k_xe_geometry(uint32_t hidden_size,
                                      uint32_t hc_lowrank,
                                      uint32_t hc_count) noexcept {
  return hc_up_w4_g32_geometry(hidden_size, hc_lowrank, hc_count);
}

HcUpW4Geometry hc_up_q6_k_xe_geometry(uint32_t hidden_size,
                                      uint32_t hc_lowrank,
                                      uint32_t hc_count) noexcept {
  return hc_up_w4_g32_geometry(hidden_size, hc_lowrank, hc_count);
}

Result<void> hc_down_silu_split_q5_k_xe(const XeExecContext& exec,
                                        const QuantMatrixView& W_down,
                                        const QuantMatrixView* W_inject_fp16_opt,
                                        const float* x_norm_dev,
                                        float* lo_out_dev,
                                        float* inject_out_dev,
                                        uint32_t M,
                                        uint32_t hc_lowrank,
                                        uint32_t hc_count) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_down; (void)W_inject_fp16_opt; (void)x_norm_dev;
  (void)lo_out_dev; (void)inject_out_dev; (void)M; (void)hc_lowrank; (void)hc_count;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || M == 0u || hc_count == 0u || hc_lowrank == 0u || !W_down.data ||
      W_down.dtype != ArcjetDType::Q5_K_XE || !x_norm_dev || !lo_out_dev) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_down_silu_split_q5_k_xe: requires Q5_K_XE W_down");
  }
  const bool sep_inj = (W_inject_fp16_opt != nullptr);
  if (sep_inj) {
    if (W_inject_fp16_opt->data == nullptr || inject_out_dev == nullptr ||
        W_inject_fp16_opt->dtype != ArcjetDType::FP16_XE ||
        W_inject_fp16_opt->rows != hc_count || W_inject_fp16_opt->cols != W_down.cols ||
        (hc_lowrank & 7u) != 0u || W_down.rows < hc_lowrank) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "hc_down_silu_split_q5_k_xe: W_inject must be FP16_XE [hc_count, flat]");
    }
  } else {
    const uint32_t expected_rows =
        (inject_out_dev != nullptr) ? (hc_lowrank + hc_count) : hc_lowrank;
    if (W_down.rows < expected_rows) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "hc_down_silu_split_q5_k_xe: fused W_down rows smaller than hc_lowrank+hc_count");
    }
  }
  const char* kname_cstr = hc_down_v18_kernel_name(W_down, sep_inj, M);
  if (kname_cstr == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_down_silu_split_q5_k_xe: unsupported kernel");
  }
  auto kres = exec.modules->get_kernel(mod_mtp_name(), std::string(kname_cstr));
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  if (!sep_inj && M <= 5u) {
    const uint32_t nb_cnt = (W_down.rows + 7u) >> 3;
    const uint32_t n_steps = compute_strided_steps(
        W_down.dtype, W_down.cols, W_down.group_size, W_down.has_zero_point);
    const uint32_t max_kpar = std::max(1u, std::min(16u, n_steps / 4u));
    uint32_t k_par = clamp_pow2_le(std::min(max_kpar, (512u + nb_cnt - 1u) / nb_cnt), 16u);
    if (k_par < 1u) k_par = 1u;
    const uint32_t gs_shift = group_size_to_shift(W_down.dtype, W_down.group_size);
    const uint32_t has_zp = W_down.has_zero_point ? 1u : 0u;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, W_down.data); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, lo_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, inject_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_down.rows); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_down.cols); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gs_shift); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, has_zp); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_lowrank); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, nb_cnt, k_par * 8u);
  }

  const auto geo =
      hc_down_q5_k_xe_geometry(W_down.rows, W_down.cols, hc_lowrank, hc_count, sep_inj);
  const void* inj_w_ptr = sep_inj ? W_inject_fp16_opt->data : nullptr;
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W_down.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inj_w_ptr); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, lo_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inject_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_down.rows); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_down.cols); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_lowrank); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, geo.groups_x, geo.local_x);
#endif
}

Result<void> hc_up_mix_collapse_q5_k_xe(const XeExecContext& exec,
                                        const QuantMatrixView& W_up,
                                        const float* lo_dev,
                                        const float* x_norm_dev,
                                        float* mixed_out_dev,
                                        uint32_t M,
                                        uint32_t hc_count,
                                        uint32_t hidden_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_up; (void)lo_dev; (void)x_norm_dev;
  (void)mixed_out_dev; (void)M; (void)hc_count; (void)hidden_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || M == 0u || !W_up.data || W_up.dtype != ArcjetDType::Q5_K_XE || !lo_dev ||
      !x_norm_dev || !mixed_out_dev || (hidden_size & 7u) != 0u || hc_count == 0u ||
      hc_count > 8u || W_up.rows != hc_count * hidden_size) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_up_mix_collapse_q5_k_xe: requires Q5_K_XE W_up");
  }
  const char* kname_cstr = hc_up_v18_kernel_name(W_up, M);
  if (kname_cstr == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_up_mix_collapse_q5_k_xe: unsupported kernel");
  }
  auto kres = exec.modules->get_kernel(mod_mtp_name(), std::string(kname_cstr));
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  if (M <= 5u) {
    const uint32_t nb_d_cnt = hidden_size >> 3;
    const uint32_t n_steps =
        compute_strided_steps(W_up.dtype, W_up.cols, W_up.group_size, W_up.has_zero_point);
    uint32_t k_par = 1u;
    if (nb_d_cnt * hc_count < 512u) {
      if (n_steps >= 16u && hc_count * 4u <= 32u) {
        k_par = 4u;
      } else if (n_steps >= 8u && hc_count * 2u <= 32u) {
        k_par = 2u;
      }
    }
    const uint32_t sgs_per_nbd = hc_count * k_par;
    uint32_t nb_per_wg = 1u;
    if (sgs_per_nbd < 8u && nb_d_cnt >= 2u) {
      nb_per_wg = std::max(1u, std::min(8u / sgs_per_nbd, 32u / sgs_per_nbd));
    }
    const uint32_t groups_x = (nb_d_cnt + nb_per_wg - 1u) / nb_per_wg;
    const uint32_t local_x = nb_per_wg * sgs_per_nbd * 8u;
    const uint32_t gs_shift = group_size_to_shift(W_up.dtype, W_up.group_size);
    const uint32_t has_zp = W_up.has_zero_point ? 1u : 0u;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, W_up.data); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, lo_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, mixed_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_up.cols); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gs_shift); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, has_zp); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, groups_x, local_x);
  }

  const auto geo = hc_up_q5_k_xe_geometry(hidden_size, W_up.cols, hc_count);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W_up.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, lo_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mixed_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_up.cols); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, geo.k_par); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, geo.groups_x, geo.local_x);
#endif
}

Result<void> hc_up_mix_collapse_q6_k_xe(const XeExecContext& exec,
                                        const QuantMatrixView& W_up,
                                        const float* lo_dev,
                                        const float* x_norm_dev,
                                        float* mixed_out_dev,
                                        uint32_t M,
                                        uint32_t hc_count,
                                        uint32_t hidden_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_up; (void)lo_dev; (void)x_norm_dev;
  (void)mixed_out_dev; (void)M; (void)hc_count; (void)hidden_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || M == 0u || !W_up.data || W_up.dtype != ArcjetDType::Q6_K_XE || !lo_dev ||
      !x_norm_dev || !mixed_out_dev || (hidden_size & 7u) != 0u || hc_count == 0u ||
      hc_count > 8u || W_up.rows != hc_count * hidden_size) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_up_mix_collapse_q6_k_xe: requires Q6_K_XE W_up");
  }
  const char* kname_cstr = hc_up_v18_kernel_name(W_up, M);
  if (kname_cstr == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_up_mix_collapse_q6_k_xe: unsupported kernel");
  }
  auto kres = exec.modules->get_kernel(mod_mtp_name(), std::string(kname_cstr));
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  if (M <= 5u) {
    const uint32_t nb_d_cnt = hidden_size >> 3;
    const uint32_t n_steps =
        compute_strided_steps(W_up.dtype, W_up.cols, W_up.group_size, W_up.has_zero_point);
    uint32_t k_par = 1u;
    if (nb_d_cnt * hc_count < 512u) {
      if (n_steps >= 16u && hc_count * 4u <= 32u) {
        k_par = 4u;
      } else if (n_steps >= 8u && hc_count * 2u <= 32u) {
        k_par = 2u;
      }
    }
    const uint32_t sgs_per_nbd = hc_count * k_par;
    uint32_t nb_per_wg = 1u;
    if (sgs_per_nbd < 8u && nb_d_cnt >= 2u) {
      nb_per_wg = std::max(1u, std::min(8u / sgs_per_nbd, 32u / sgs_per_nbd));
    }
    const uint32_t groups_x = (nb_d_cnt + nb_per_wg - 1u) / nb_per_wg;
    const uint32_t local_x = nb_per_wg * sgs_per_nbd * 8u;
    const uint32_t gs_shift = group_size_to_shift(W_up.dtype, W_up.group_size);
    const uint32_t has_zp = W_up.has_zero_point ? 1u : 0u;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, W_up.data); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, lo_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, mixed_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, W_up.cols); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gs_shift); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, has_zp); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_par); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, groups_x, local_x);
  }

  const auto geo = hc_up_q6_k_xe_geometry(hidden_size, W_up.cols, hc_count);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, W_up.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, lo_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mixed_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_up.cols); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, geo.k_par); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, geo.groups_x, geo.local_x);
#endif
}

}  // namespace arcjet::xe::mtp
