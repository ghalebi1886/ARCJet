#include "xe_dense_w8_dpas.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string_view>

#ifdef ARCJET_ENABLE_GPU
#include "xe_launch_util.h"
#endif

namespace arcjet::xe::mtp {
namespace {

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    unsigned char ca = static_cast<unsigned char>(a[i]);
    unsigned char cb = static_cast<unsigned char>(b[i]);
    if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
    if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb - 'A' + 'a');
    if (ca != cb) return false;
  }
  return true;
}

struct DenseSwitchState {
  bool on = false;
  bool unrecognized = false;
  std::string raw;
};

const DenseSwitchState& dense_switch_state() noexcept {
  static const DenseSwitchState s = [] {
    DenseSwitchState st;
    const char* v = std::getenv("ARCJET_DENSE_W8_DPAS");
    st.raw = (v != nullptr) ? v : "";
    if (st.raw.empty() || ascii_iequals(st.raw, "1") || ascii_iequals(st.raw, "true") ||
        ascii_iequals(st.raw, "on")) {
      st.on = true;
    } else if (!ascii_iequals(st.raw, "0") && !ascii_iequals(st.raw, "false") &&
               !ascii_iequals(st.raw, "off")) {
      st.unrecognized = true;
      std::fprintf(stderr,
                   "[arcjet] warning: unrecognized ARCJET_DENSE_W8_DPAS='%s' "
                   "(expected 1/true/on or 0/false/off; default on); staying off\n",
                   st.raw.c_str());
    }
    return st;
  }();
  return s;
}

struct MinMState {
  uint32_t value = kDenseW8DpasDefaultMinM;
  std::string raw;
};

const MinMState& dense_min_m_state() noexcept {
  static const MinMState s = [] {
    MinMState st;
    const char* v = std::getenv("ARCJET_DENSE_W8_DPAS_MIN_M");
    st.raw = (v != nullptr) ? v : "";
    if (st.raw.empty()) {
      return st;
    }
    char* end = nullptr;
    errno = 0;
    const unsigned long parsed = std::strtoul(st.raw.c_str(), &end, 10);
    if (errno == 0 && end != st.raw.c_str() && *end == '\0' && parsed >= kDenseW8DpasHardMinM &&
        parsed <= kDenseW8DpasMaxMinM) {
      st.value = static_cast<uint32_t>(parsed);
    } else {
      std::fprintf(stderr,
                   "[arcjet] warning: invalid ARCJET_DENSE_W8_DPAS_MIN_M='%s' "
                   "(expected integer in [%u, %u]; default %u); using default %u\n",
                   st.raw.c_str(), kDenseW8DpasHardMinM, kDenseW8DpasMaxMinM,
                   kDenseW8DpasDefaultMinM, kDenseW8DpasDefaultMinM);
    }
    return st;
  }();
  return s;
}

const char* dtype_label(ArcjetDType dt) noexcept {
  switch (dt) {
    case ArcjetDType::FP32: return "FP32";
    case ArcjetDType::FP16_XE: return "FP16_XE";
    case ArcjetDType::W8_XE: return "W8_XE";
    case ArcjetDType::Q8_0_XE: return "Q8_0_XE";
    case ArcjetDType::W4_XE: return "W4_XE";
    case ArcjetDType::IQ4_XS_XE: return "IQ4_XS_XE";
    case ArcjetDType::Q4_K_XE: return "Q4_K_XE";
    case ArcjetDType::Q5_K_XE: return "Q5_K_XE";
    case ArcjetDType::Q6_K_XE: return "Q6_K_XE";
    case ArcjetDType::W6_XE: return "W6_XE";
    case ArcjetDType::W5_XE: return "W5_XE";
    default: return "OTHER";
  }
}

uint32_t effective_group_size(const QuantMatrixView& W) noexcept {
  if (W.dtype == ArcjetDType::Q8_0_XE || W.group_size == 0u) return 32u;
  return static_cast<uint32_t>(W.group_size);
}

bool w8_g32_matrix_ok(const QuantMatrixView& W) noexcept {
  if (W.data == nullptr || W.rows == 0u || W.cols == 0u) return false;
  if (W.dtype != ArcjetDType::W8_XE && W.dtype != ArcjetDType::Q8_0_XE) return false;
  if (W.has_zero_point) return false;
  if (effective_group_size(W) != 32u) return false;
  if ((reinterpret_cast<uintptr_t>(W.data) & 3u) != 0u) return false;
  return true;
}

std::string view_label(const QuantMatrixView& W) {
  if (W.data == nullptr) return "missing";
  char buf[128];
  std::snprintf(buf, sizeof(buf), "%s g%u %s %ux%u", dtype_label(W.dtype), effective_group_size(W),
                W.has_zero_point ? "asym" : "sym", W.rows, W.cols);
  return buf;
}

}  // namespace

bool dense_w8_dpas_enabled() noexcept { return dense_switch_state().on; }

uint32_t dense_w8_dpas_min_m() noexcept { return dense_min_m_state().value; }

bool dense_w8_dpas_supported(const QuantMatrixView& W, uint32_t M) noexcept {
  return M >= kDenseW8DpasHardMinM && w8_g32_matrix_ok(W);
}

bool dense_w8_dpas_selected(const QuantMatrixView& W, uint32_t M) noexcept {
  return dense_w8_dpas_enabled() && M >= dense_w8_dpas_min_m() && dense_w8_dpas_supported(W, M);
}

bool dense_w8_dpas_hc_down_supported(const QuantMatrixView& W_down,
                                     const QuantMatrixView* W_inject_fp16_opt,
                                     uint32_t M,
                                     uint32_t hc_lowrank,
                                     uint32_t hc_count,
                                     bool has_inject_out) noexcept {
  if (M < kDenseW8DpasHardMinM || hc_lowrank == 0u || hc_count == 0u) return false;
  if (!w8_g32_matrix_ok(W_down)) return false;
  if (W_inject_fp16_opt != nullptr) {
    if (!has_inject_out) return false;
    if (W_inject_fp16_opt->data == nullptr || W_inject_fp16_opt->dtype != ArcjetDType::FP16_XE ||
        W_inject_fp16_opt->rows != hc_count || W_inject_fp16_opt->cols != W_down.cols ||
        (reinterpret_cast<uintptr_t>(W_inject_fp16_opt->data) & 3u) != 0u ||
        (hc_lowrank & 7u) != 0u || W_down.rows < hc_lowrank) {
      return false;
    }
  } else {
    const uint32_t expected_rows = has_inject_out ? (hc_lowrank + hc_count) : hc_lowrank;
    if (W_down.rows < expected_rows) return false;
  }
  return true;
}

bool dense_w8_dpas_hc_down_selected(const QuantMatrixView& W_down,
                                    const QuantMatrixView* W_inject_fp16_opt,
                                    uint32_t M,
                                    uint32_t hc_lowrank,
                                    uint32_t hc_count,
                                    bool has_inject_out) noexcept {
  return dense_w8_dpas_enabled() && M >= dense_w8_dpas_min_m() &&
         dense_w8_dpas_hc_down_supported(W_down, W_inject_fp16_opt, M, hc_lowrank, hc_count,
                                         has_inject_out);
}

bool dense_w8_dpas_hc_up_supported(const QuantMatrixView& W_up,
                                   uint32_t M,
                                   uint32_t hc_count,
                                   uint32_t hidden_size) noexcept {
  if (M < kDenseW8DpasHardMinM || hc_count == 0u || hc_count > 8u || hidden_size == 0u ||
      (hidden_size & 7u) != 0u) {
    return false;
  }
  if (!w8_g32_matrix_ok(W_up)) return false;
  return W_up.rows == hc_count * hidden_size;
}

bool dense_w8_dpas_hc_up_selected(const QuantMatrixView& W_up,
                                  uint32_t M,
                                  uint32_t hc_count,
                                  uint32_t hidden_size) noexcept {
  return dense_w8_dpas_enabled() && M >= dense_w8_dpas_min_m() &&
         dense_w8_dpas_hc_up_supported(W_up, M, hc_count, hidden_size);
}

DenseW8DpasPlan dense_w8_dpas_plan(const QuantMatrixView& W, uint32_t M) noexcept {
  DenseW8DpasPlan out{};
  if (!dense_w8_dpas_supported(W, M)) return out;
  const uint32_t nb_cnt = (W.rows + 7u) >> 3;
  const uint32_t kb32 = (W.cols + 31u) >> 5;
  const bool use_kpar8 = (nb_cnt < 128u && kb32 >= 16u);
  if (use_kpar8) {
    out.local_x = 64u;
    out.groups_x = nb_cnt;
    if (M <= 4u) {
      out.kind = DenseW8DpasKernelKind::kKpar8M4;
      out.kernel_name = "dense_w8_dpas_kpar8_m4";
      out.groups_y = 1u;
    } else if (M <= 8u) {
      out.kind = DenseW8DpasKernelKind::kKpar8M8;
      out.kernel_name = "dense_w8_dpas_kpar8_m8";
      out.groups_y = 1u;
    } else {
      out.kind = DenseW8DpasKernelKind::kKpar8M16;
      out.kernel_name = "dense_w8_dpas_kpar8_m16";
      out.groups_y = (M + 15u) / 16u;
    }
  } else {
    out.local_x = 128u;
    out.groups_x = (nb_cnt + 15u) / 16u;
    if (M <= 4u) {
      out.kind = DenseW8DpasKernelKind::kCoopM4;
      out.kernel_name = "dense_w8_dpas_coop_m4";
      out.groups_y = 1u;
    } else if (M <= 8u) {
      out.kind = DenseW8DpasKernelKind::kCoopM8;
      out.kernel_name = "dense_w8_dpas_coop_m8";
      out.groups_y = 1u;
    } else {
      out.kind = DenseW8DpasKernelKind::kCoopM16;
      out.kernel_name = "dense_w8_dpas_coop_m16";
      out.groups_y = (M + 15u) / 16u;
    }
  }
  return out;
}

DenseW8DpasHcPlan dense_w8_dpas_hc_down_plan(const QuantMatrixView& W_down,
                                             const QuantMatrixView* W_inject_fp16_opt,
                                             uint32_t M,
                                             uint32_t hc_lowrank,
                                             uint32_t hc_count,
                                             bool has_inject_out) noexcept {
  DenseW8DpasHcPlan out{};
  if (!dense_w8_dpas_hc_down_supported(W_down, W_inject_fp16_opt, M, hc_lowrank, hc_count,
                                       has_inject_out)) {
    return out;
  }
  const bool sep_inj = (W_inject_fp16_opt != nullptr);
  const uint32_t lr_nb_cnt = (hc_lowrank + 7u) >> 3;
  const uint32_t down_nb_cnt = (W_down.rows + 7u) >> 3;
  const uint32_t inj_nb_cnt = sep_inj ? ((hc_count + 7u) >> 3) : 0u;
  out.groups_x = (sep_inj ? lr_nb_cnt : down_nb_cnt) + inj_nb_cnt;
  out.local_x = 64u;
  if (M <= 4u) {
    out.kernel_name = "hc_down_w8_dpas_m4";
    out.groups_y = 1u;
  } else if (M <= 8u) {
    out.kernel_name = "hc_down_w8_dpas_m8";
    out.groups_y = 1u;
  } else {
    out.kernel_name = "hc_down_w8_dpas_m16";
    out.groups_y = (M + 15u) / 16u;
  }
  return out;
}

DenseW8DpasHcPlan dense_w8_dpas_hc_up_plan(const QuantMatrixView& W_up,
                                           uint32_t M,
                                           uint32_t hc_count,
                                           uint32_t hidden_size) noexcept {
  DenseW8DpasHcPlan out{};
  if (!dense_w8_dpas_hc_up_supported(W_up, M, hc_count, hidden_size)) return out;
  const uint32_t nb_d_cnt = hidden_size >> 3;
  const uint32_t nb_d_per_wg = 16u / hc_count;
  out.groups_x = (nb_d_cnt + nb_d_per_wg - 1u) / nb_d_per_wg;
  out.local_x = 128u;
  if (M <= 4u) {
    out.kernel_name = "hc_up_w8_dpas_m4";
    out.groups_y = 1u;
  } else if (M <= 8u) {
    out.kernel_name = "hc_up_w8_dpas_m8";
    out.groups_y = 1u;
  } else {
    out.kernel_name = "hc_up_w8_dpas_m16";
    out.groups_y = (M + 15u) / 16u;
  }
  return out;
}

std::string dense_w8_dpas_load_summary(const QuantMatrixView& W_sample) {
  const DenseSwitchState& sw = dense_switch_state();
  const uint32_t min_m = dense_w8_dpas_min_m();
  if (!sw.on) {
    if (sw.unrecognized) {
      return "Dense W8 dpas path OFF (unrecognized ARCJET_DENSE_W8_DPAS='" + sw.raw +
             "'); using SIMT kernels";
    }
    return "Dense W8 dpas path OFF (ARCJET_DENSE_W8_DPAS=" + sw.raw + "); using SIMT kernels";
  }
  if (!w8_g32_matrix_ok(W_sample)) {
    return "Dense W8 dpas path OFF (sample weight " + view_label(W_sample) +
           "; need W8_XE/Q8_0_XE g32 sym); using SIMT kernels";
  }
  const std::string sw_desc = sw.raw.empty()
                                  ? std::string("ARCJET_DENSE_W8_DPAS unset/empty (default on)")
                                  : std::string("ARCJET_DENSE_W8_DPAS=") + sw.raw;
  return "Dense W8 dpas path ON for M>=" + std::to_string(min_m) + " (" + sw_desc + "; sample " +
         view_label(W_sample) + "); M=1 keeps legacy SIMT";
}

Result<void> dense_w8_dpas_matmul_f32(const XeExecContext& exec,
                                      const QuantMatrixView& W,
                                      const float* A_dev,
                                      float* C_dev,
                                      uint32_t M,
                                      float beta) {
  const DenseW8DpasPlan plan = dense_w8_dpas_plan(W, M);
  if (plan.kernel_name == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "dense_w8_dpas_matmul_f32: unsupported matrix/M");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)A_dev; (void)C_dev; (void)beta;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !A_dev || !C_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dense_w8_dpas_matmul_f32: missing device buffers");
  }
  constexpr const char* kMod = "xe_dense_w8_dpas";
  auto kres = exec.modules->get_kernel(kMod, plan.kernel_name);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, W.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, A_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, C_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.rows); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W.cols); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, plan.groups_x, plan.local_x, plan.groups_y, 1u);
#endif
}

Result<void> hc_down_silu_split_w8_dpas(const XeExecContext& exec,
                                        const QuantMatrixView& W_down,
                                        const QuantMatrixView* W_inject_fp16_opt,
                                        const float* x_norm_dev,
                                        float* lo_out_dev,
                                        float* inject_out_dev,
                                        uint32_t M,
                                        uint32_t hc_lowrank,
                                        uint32_t hc_count) {
  const DenseW8DpasHcPlan plan = dense_w8_dpas_hc_down_plan(
      W_down, W_inject_fp16_opt, M, hc_lowrank, hc_count, inject_out_dev != nullptr);
  if (plan.kernel_name == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_down_silu_split_w8_dpas: unsupported matrix/shape/M");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_norm_dev; (void)lo_out_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !x_norm_dev || !lo_out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "hc_down_silu_split_w8_dpas: missing device buffers");
  }
  constexpr const char* kMod = "xe_dense_w8_dpas";
  auto kres = exec.modules->get_kernel(kMod, plan.kernel_name);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const void* inj_w_ptr = (W_inject_fp16_opt != nullptr) ? W_inject_fp16_opt->data : nullptr;
  uint32_t a = 0u;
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
  return detail::launch_1d(exec, k, plan.groups_x, plan.local_x, plan.groups_y, 1u);
#endif
}

Result<void> hc_up_mix_collapse_w8_dpas(const XeExecContext& exec,
                                        const QuantMatrixView& W_up,
                                        const float* lo_dev,
                                        const float* x_norm_dev,
                                        float* mixed_out_dev,
                                        uint32_t M,
                                        uint32_t hc_count,
                                        uint32_t hidden_size) {
  const DenseW8DpasHcPlan plan = dense_w8_dpas_hc_up_plan(W_up, M, hc_count, hidden_size);
  if (plan.kernel_name == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_up_mix_collapse_w8_dpas: unsupported matrix/shape/M");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)lo_dev; (void)x_norm_dev; (void)mixed_out_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !lo_dev || !x_norm_dev || !mixed_out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "hc_up_mix_collapse_w8_dpas: missing device buffers");
  }
  constexpr const char* kMod = "xe_dense_w8_dpas";
  auto kres = exec.modules->get_kernel(kMod, plan.kernel_name);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, W_up.data); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, lo_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mixed_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, W_up.cols); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, plan.groups_x, plan.local_x, plan.groups_y, 1u);
#endif
}

}  // namespace arcjet::xe::mtp
