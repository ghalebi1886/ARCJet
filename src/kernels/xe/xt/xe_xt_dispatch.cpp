#include "xe_xt_dispatch.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string_view>

#ifdef ARCJET_ENABLE_GPU
#include "xe_launch_util.h"
#endif

namespace arcjet::xe::xt_ops {
namespace {

constexpr uint64_t align64(uint64_t v) noexcept { return (v + 63ULL) & ~63ULL; }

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

bool parse_env_bool_default_on(const char* name) noexcept {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return true;
  const std::string_view sv(raw);
  if (ascii_iequals(sv, "1") || ascii_iequals(sv, "true") || ascii_iequals(sv, "on")) return true;
  if (ascii_iequals(sv, "0") || ascii_iequals(sv, "false") || ascii_iequals(sv, "off")) {
    return false;
  }
  std::fprintf(stderr,
               "[arcjet] warning: unrecognized %s='%s' (expected 1/true/on or 0/false/off); "
               "staying off\n",
               name, raw);
  return false;
}

uint32_t parse_env_u32_range(const char* name,
                             uint32_t lo,
                             uint32_t hi,
                             uint32_t def_val) noexcept {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return def_val;
  if (raw[0] < '0' || raw[0] > '9') {
    std::fprintf(stderr, "[arcjet] warning: invalid %s='%s'; using default %u\n", name, raw,
                 def_val);
    return def_val;
  }
  char* end = nullptr;
  errno = 0;
  const unsigned long v = std::strtoul(raw, &end, 10);
  if (errno == 0 && end != raw && *end == '\0' && v >= lo && v <= hi) {
    return static_cast<uint32_t>(v);
  }
  std::fprintf(stderr, "[arcjet] warning: out-of-range %s='%s' (expected [%u, %u]); using %u\n",
               name, raw, lo, hi, def_val);
  return def_val;
}

constexpr bool inter_dim_ok(uint32_t inter) noexcept {
  return inter >= 64u && inter <= kMoeXt30MaxInter && (inter & 63u) == 0u;
}

bool xt30_single_matrix_ok(const XtMatrixView& W, uint32_t want_rows, uint32_t want_cols) noexcept {
  if (W.data == nullptr || W.rows != want_rows || W.cols != want_cols) return false;
  if ((reinterpret_cast<uintptr_t>(W.data) & 63u) != 0u) return false;
  if (!W.plan.valid() || W.plan.cols != want_cols) return false;
  if (W.plan.rate_a != xt::XtRate::XT30 || (W.plan.cols_b() > 0u && W.plan.rate_b != xt::XtRate::XT30)) {
    return false;
  }
  const uint64_t min_bytes = W.plan.total_packed_bytes(want_rows);
  if (W.expert_stride_bytes < min_bytes || (W.expert_stride_bytes & 63ULL) != 0ULL) return false;
  return true;
}

}  // namespace

uint64_t xt_act_scratch_bytes(uint32_t max_M, uint32_t max_K, bool enable_i16) noexcept {
  if (max_M == 0u || max_K == 0u || (max_K & 31u) != 0u) return 0ULL;
  const uint64_t plane_bytes = align64(static_cast<uint64_t>(max_M) * max_K);
  const uint64_t sx_bytes = align64(static_cast<uint64_t>(max_M) * sizeof(float));
  return plane_bytes * (enable_i16 ? 2ULL : 1ULL) + sx_bytes;
}

XtActScratch bind_xt_act_scratch(void* base_dev,
                                 uint32_t max_M,
                                 uint32_t max_K,
                                 bool enable_i16) noexcept {
  XtActScratch out{};
  if (base_dev == nullptr || max_M == 0u || max_K == 0u || (max_K & 31u) != 0u) return out;
  auto* p = static_cast<uint8_t*>(base_dev);
  uint64_t off = 0ULL;
  const uint64_t plane_bytes = align64(static_cast<uint64_t>(max_M) * max_K);
  out.x_hi_i8_dev = reinterpret_cast<uint32_t*>(p + off);
  off += plane_bytes;
  if (enable_i16) {
    out.x_lo_i8_dev = reinterpret_cast<uint32_t*>(p + off);
    off += plane_bytes;
  }
  out.sx_dev = reinterpret_cast<float*>(p + off);
  return out;
}

bool xt_m1_simt_default_enabled() noexcept {
  static const bool enabled = parse_env_bool_default_on("ARCJET_XT_M1_SIMT");
  return enabled;
}

bool dense_xt_supported(const XtMatrixView& W, uint32_t M) noexcept {
  if (M == 0u || W.data == nullptr || W.rows == 0u || W.cols == 0u) return false;
  if ((reinterpret_cast<uintptr_t>(W.data) & 63u) != 0u) return false;
  if ((W.cols & 31u) != 0u || W.plan.cols != W.cols || !W.plan.valid()) return false;
  return true;
}

DenseXtDispatchPlan plan_dense_xt_dispatch(const XtMatrixView& W,
                                           uint32_t M,
                                           bool prefer_m1_simt) noexcept {
  DenseXtDispatchPlan out{};
  if (!dense_xt_supported(W, M)) return out;
  const uint32_t nb_cnt = (W.rows + 7u) >> 3;
  out.local_x = 128u;
  out.groups_x = (nb_cnt + 15u) / 16u;

  if (M == 1u) {
    out.groups_y = 1u;
    if (prefer_m1_simt) {
      out.kind = DenseXtKernelKind::kSimtDp4aM1;
      out.kernel_name = "dense_xt_simt_dp4a_m1";
    } else {
      out.kind = DenseXtKernelKind::kDpasM1;
      out.kernel_name = "dense_xt_dpas_m1";
    }
  } else if (M <= 4u) {
    out.kind = DenseXtKernelKind::kDpasM4;
    out.kernel_name = "dense_xt_dpas_m4";
    out.groups_y = 1u;
  } else if (M <= 8u) {
    out.kind = DenseXtKernelKind::kDpasM8;
    out.kernel_name = "dense_xt_dpas_m8";
    out.groups_y = 1u;
  } else {
    out.kind = DenseXtKernelKind::kDpasM16;
    out.kernel_name = "dense_xt_dpas_m16";
    out.groups_y = (M + 15u) / 16u;
  }
  return out;
}

Result<void> init(const XeExecContext& exec) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (exec.modules == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "xe::xt_ops::init: null modules cache");
  }
  return exec.modules->load_module("xe_xt_ops");
#endif
}

Result<void> xt_quantize_activations_i8(const XeExecContext& exec,
                                        const float* A_dev,
                                        uint32_t M,
                                        uint32_t K,
                                        uint32_t* X_i8_dev,
                                        float* Sx_dev) {
  if (M == 0u || K == 0u || (K & 31u) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "xt_quantize_activations_i8: invalid M/K");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)A_dev; (void)X_i8_dev; (void)Sx_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !A_dev || !X_i8_dev || !Sx_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "xt_quantize_activations_i8: missing device pointers");
  }
  auto kres = exec.modules->get_kernel("xe_xt_ops", "xt_quant_x_i8");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, A_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, X_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, Sx_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, K); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, 1u, 256u, M, 1u);
#endif
}

Result<void> xt_quantize_activations_i16(const XeExecContext& exec,
                                         const float* A_dev,
                                         uint32_t M,
                                         uint32_t K,
                                         uint32_t* X_hi_i8_dev,
                                         uint32_t* X_lo_i8_dev,
                                         float* Sx_dev) {
  if (M == 0u || K == 0u || (K & 31u) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "xt_quantize_activations_i16: invalid M/K");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)A_dev; (void)X_hi_i8_dev; (void)X_lo_i8_dev; (void)Sx_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !A_dev || !X_hi_i8_dev || !X_lo_i8_dev || !Sx_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "xt_quantize_activations_i16: missing device pointers");
  }
  auto kres = exec.modules->get_kernel("xe_xt_ops", "xt_quant_x_i16");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, A_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, X_hi_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, X_lo_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, Sx_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, K); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, 1u, 256u, M, 1u);
#endif
}

Result<void> dense_xt_matmul_prequant_f32(const XeExecContext& exec,
                                          const XtMatrixView& W,
                                          const uint32_t* X_i8_dev,
                                          const uint32_t* X_lo_i8_dev,
                                          const float* Sx_dev,
                                          float* C_dev,
                                          uint32_t M,
                                          float beta,
                                          bool prefer_m1_simt) {
  const DenseXtDispatchPlan plan = plan_dense_xt_dispatch(W, M, prefer_m1_simt);
  if (plan.kernel_name == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "dense_xt_matmul_prequant_f32: unsupported XtMatrixView or M");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)X_i8_dev; (void)X_lo_i8_dev; (void)Sx_dev; (void)C_dev; (void)beta;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !X_i8_dev || !Sx_dev || !C_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dense_xt_matmul_prequant_f32: missing device buffers");
  }
  auto kres = exec.modules->get_kernel("xe_xt_ops", plan.kernel_name);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  const uint32_t* w_pay = W.payload_ptr();
  const uint16_t* w_sc = W.scales_ptr();
  const uint32_t* x_lo = (X_lo_i8_dev != nullptr) ? X_lo_i8_dev : X_i8_dev;
  const uint32_t has_x_lo = (X_lo_i8_dev != nullptr) ? 1u : 0u;
  const uint32_t tiles_a = W.plan.tiles_a();
  const uint32_t rate_a = static_cast<uint32_t>(W.plan.rate_a);
  const uint32_t tiles_b = W.plan.tiles_b();
  const uint32_t rate_b = static_cast<uint32_t>(W.plan.rate_b);
  const uint32_t seg_b_off = W.plan.seg_b_offset_u32();
  const uint32_t stride_u32 = W.plan.band_stride_u32();

  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, w_pay); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_sc); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, X_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_lo); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, Sx_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, C_dev); if (!r.ok()) return r;
  if (M > 1u) {
    r = detail::set_arg(k, a++, M); if (!r.ok()) return r;
  }
  r = detail::set_arg(k, a++, W.rows); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tiles_a); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rate_a); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tiles_b); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rate_b); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, seg_b_off); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, stride_u32); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, has_x_lo); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, plan.groups_x, plan.local_x, plan.groups_y, 1u);
#endif
}

Result<void> dense_xt_matmul_f32(const XeExecContext& exec,
                                 const XtMatrixView& W,
                                 const float* A_dev,
                                 const XtActScratch& scratch,
                                 float* C_dev,
                                 uint32_t M,
                                 float beta,
                                 bool use_i16_acts,
                                 bool prefer_m1_simt) {
  if (!dense_xt_supported(W, M)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "dense_xt_matmul_f32: unsupported XtMatrixView or M");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)A_dev; (void)scratch; (void)C_dev; (void)beta; (void)use_i16_acts;
  (void)prefer_m1_simt;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !A_dev || !C_dev || !scratch.x_hi_i8_dev || !scratch.sx_dev ||
      (use_i16_acts && !scratch.x_lo_i8_dev)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dense_xt_matmul_f32: missing device or scratch buffers");
  }
  // CODING_STANDARDS §2.3: intermediate stage forces auto_barrier = true; final stage honors exec.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  if (use_i16_acts) {
    auto qr = xt_quantize_activations_i16(internal_exec, A_dev, M, W.cols, scratch.x_hi_i8_dev,
                                          scratch.x_lo_i8_dev, scratch.sx_dev);
    if (!qr.ok()) return qr;
  } else {
    auto qr = xt_quantize_activations_i8(internal_exec, A_dev, M, W.cols, scratch.x_hi_i8_dev,
                                         scratch.sx_dev);
    if (!qr.ok()) return qr;
  }
  return dense_xt_matmul_prequant_f32(exec, W, scratch.x_hi_i8_dev,
                                      use_i16_acts ? scratch.x_lo_i8_dev : nullptr, scratch.sx_dev,
                                      C_dev, M, beta, prefer_m1_simt);
#endif
}

uint32_t moe_xt30_num_parts(uint32_t i_active) noexcept {
  const uint32_t eff = (i_active == 0u) ? kMoeXt30MaxInter : i_active;
  return (eff + 127u) >> 7;
}

uint32_t moe_xt30_launch_tasks(uint32_t M,
                               uint32_t top_k,
                               uint32_t num_experts,
                               uint32_t budget,
                               bool has_budgeted_weights,
                               uint32_t i_active) noexcept {
  if (M == 0u || top_k == 0u || num_experts == 0u) return 1u;
  const uint64_t pairs = static_cast<uint64_t>(M) * top_k;
  const bool budgeted = (budget > 0u && has_budgeted_weights);
  const uint32_t cap = budgeted ? std::min(num_experts, std::max(budget, top_k)) : num_experts;
  const uint64_t max_u = std::min<uint64_t>(pairs, cap);
  const uint64_t max_chunks = (3ULL * max_u + pairs) / 4ULL;
  const uint64_t tasks = static_cast<uint64_t>(moe_xt30_num_parts(i_active)) * max_chunks;
  if (tasks == 0ULL) return 1u;
  return (tasks <= UINT32_MAX) ? static_cast<uint32_t>(tasks) : UINT32_MAX;
}

uint64_t moe_xt30_scratch_bytes(uint32_t max_M,
                                uint32_t top_k,
                                uint32_t max_experts,
                                uint32_t max_inter,
                                bool include_budgeted_weights) noexcept {
  return bind_moe_xt30_scratch(nullptr, max_M, top_k, max_experts, max_inter,
                               include_budgeted_weights)
      .total_bytes;
}

MoeXt30Scratch bind_moe_xt30_scratch(void* base_dev,
                                     uint32_t max_M,
                                     uint32_t top_k,
                                     uint32_t max_experts,
                                     uint32_t max_inter,
                                     bool include_budgeted_weights) noexcept {
  MoeXt30Scratch s{};
  if (max_M == 0u || top_k == 0u || max_experts == 0u || max_inter == 0u) return s;

  const uint64_t max_pairs = static_cast<uint64_t>(max_M) * top_k;
  const uint64_t max_u = std::min<uint64_t>(max_pairs, std::max(max_experts, 1u));
  const uint64_t max_parts = moe_xt30_num_parts(max_inter);
  const uint64_t simt_pairs =
      static_cast<uint64_t>(std::min(max_M, kMoeXt30SimtMaxM)) * top_k;
  const uint64_t max_exp_rows = std::max(max_pairs, max_parts * simt_pairs);
  const uint64_t gd64 = ( std::max(max_inter, kMoeXt30MaxInter) + 63u) / 64u;

  auto* p = static_cast<uint8_t*>(base_dev);
  uint64_t off = 0ULL;
  auto take = [&](uint64_t bytes) -> uint8_t* {
    uint8_t* q = (p != nullptr) ? (p + off) : nullptr;
    off = align64(off + bytes);
    return q;
  };

  s.unique_expert_ids_dev = reinterpret_cast<uint32_t*>(take(max_u * sizeof(uint32_t)));
  s.unique_pair_offsets_dev = reinterpret_cast<uint32_t*>(take(max_u * sizeof(uint32_t)));
  s.unique_pair_counts_dev = reinterpret_cast<uint32_t*>(take(max_u * sizeof(uint32_t)));
  s.sorted_token_ids_dev = reinterpret_cast<uint32_t*>(take(max_pairs * sizeof(uint32_t)));
  s.inv_pair_pos_dev = reinterpret_cast<uint32_t*>(take(max_pairs * sizeof(uint32_t)));
  if (include_budgeted_weights) {
    s.budgeted_weights_dev = reinterpret_cast<float*>(take(max_pairs * sizeof(float)));
    s.dummy_float_dev = s.budgeted_weights_dev;
  } else {
    s.budgeted_weights_dev = nullptr;
    s.dummy_float_dev = reinterpret_cast<float*>(take(sizeof(float)));
  }
  s.num_unique_dev = reinterpret_cast<uint32_t*>(take(sizeof(uint32_t)));
  s.tasks_dev =
      reinterpret_cast<uint32_t*>(take(max_parts * max_pairs * 4ULL * sizeof(uint32_t)));
  s.num_tasks_dev = reinterpret_cast<uint32_t*>(take(sizeof(uint32_t)));
  s.x_hi_i8_dev = reinterpret_cast<uint32_t*>(take(static_cast<uint64_t>(max_M) * kMoeXt30Hidden));
  s.x_lo_i8_dev = reinterpret_cast<uint32_t*>(take(static_cast<uint64_t>(max_M) * kMoeXt30Hidden));
  s.x_scale_dev = reinterpret_cast<float*>(take(static_cast<uint64_t>(max_M) * sizeof(float)));
  s.h_mid_f32_dev =
      reinterpret_cast<float*>(take(max_pairs * kMoeXt30MaxInter * sizeof(float)));
  s.h_hi_i8_dev = reinterpret_cast<uint32_t*>(take(max_pairs * gd64 * 64ULL));
  s.h_lo_i8_dev = reinterpret_cast<uint32_t*>(take(max_pairs * gd64 * 64ULL));
  s.h_scale_dev = reinterpret_cast<float*>(take(max_pairs * gd64 * sizeof(float)));
  s.exp_out_dev =
      reinterpret_cast<float*>(take(max_exp_rows * kMoeXt30Hidden * sizeof(float)));
  s.total_bytes = off;
  return s;
}

uint32_t moe_xt30_dpas_min_m() noexcept {
  static const uint32_t min_m = parse_env_u32_range(
      "ARCJET_MOE_XT30_DPAS_MIN_M", 2u, kMoeXt30DpasDefaultMinM, kMoeXt30DpasDefaultMinM);
  return min_m;
}

bool moe_xt30_supported(const XtMatrixView& W_gate_exps,
                        const XtMatrixView& W_up_exps,
                        const XtMatrixView& W_down_exps,
                        uint32_t M,
                        uint32_t top_k,
                        uint32_t i_active,
                        bool down_fwht512) noexcept {
  if (M == 0u || top_k == 0u || top_k > kMoeXt30MaxTopK) return false;
  const uint32_t inter_storage = W_gate_exps.rows;
  if (!inter_dim_ok(inter_storage)) return false;
  if (down_fwht512 && inter_storage != kMoeXt30MaxInter) return false;
  const uint32_t eff_inter = (i_active == 0u) ? inter_storage : i_active;
  if (!inter_dim_ok(eff_inter) || eff_inter > inter_storage) return false;

  return xt30_single_matrix_ok(W_gate_exps, inter_storage, kMoeXt30Hidden) &&
         xt30_single_matrix_ok(W_up_exps, inter_storage, kMoeXt30Hidden) &&
         xt30_single_matrix_ok(W_down_exps, kMoeXt30Hidden, inter_storage);
}

MoeXt30Route select_moe_xt30_route(const XtMatrixView& W_gate_exps,
                                   const XtMatrixView& W_up_exps,
                                   const XtMatrixView& W_down_exps,
                                   uint32_t M,
                                   uint32_t top_k,
                                   uint32_t i_active,
                                   bool down_fwht512) noexcept {
  if (!moe_xt30_supported(W_gate_exps, W_up_exps, W_down_exps, M, top_k, i_active, down_fwht512)) {
    return MoeXt30Route::kUnsupported;
  }
  if (!down_fwht512) {
    const uint32_t min_dpas = moe_xt30_dpas_min_m();
    if (M <= kMoeXt30SimtMaxM && M < min_dpas) {
      return MoeXt30Route::kQuarterSimtDp4a;
    }
  }
  return MoeXt30Route::kXmxDpas;
}

Result<void> moe_xt30_fwht512_quant(const XeExecContext& exec,
                                    const float* h_mid_f32_dev,
                                    const uint32_t* poff_dev,
                                    const uint32_t* pcnt_dev,
                                    const uint32_t* nuniq_dev,
                                    uint32_t max_pairs,
                                    uint32_t eff_inter,
                                    bool use_i16_h,
                                    uint32_t* h_hi_i8_dev,
                                    uint32_t* h_lo_i8_dev,
                                    float* h_scale_dev) {
  if (max_pairs == 0u || !inter_dim_ok(eff_inter)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_xt30_fwht512_quant: invalid max_pairs or eff_inter");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)h_mid_f32_dev; (void)poff_dev; (void)pcnt_dev; (void)nuniq_dev;
  (void)use_i16_h; (void)h_hi_i8_dev; (void)h_lo_i8_dev; (void)h_scale_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !h_mid_f32_dev || !poff_dev || !pcnt_dev || !nuniq_dev || !h_hi_i8_dev ||
      (use_i16_h && !h_lo_i8_dev) || !h_scale_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_xt30_fwht512_quant: missing device pointers");
  }
  auto kres = exec.modules->get_kernel("xe_xt_ops", "moe_xt30_fwht512_quant_i8");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t* h_lo = use_i16_h ? h_lo_i8_dev : h_hi_i8_dev;
  const uint32_t write_h_lo = use_i16_h ? 1u : 0u;
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, h_mid_f32_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, poff_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pcnt_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, nuniq_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, h_hi_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, h_lo); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, h_scale_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eff_inter); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, write_h_lo); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, max_pairs, 256u, 1u, 1u);
#endif
}

Result<void> moe_swiglu_xt30(const XeExecContext& exec,
                             const XtMatrixView& W_gate_exps,
                             const XtMatrixView& W_up_exps,
                             const XtMatrixView& W_down_exps,
                             const uint32_t* expert_ids_dev,
                             const float* expert_weights_dev,
                             uint32_t M,
                             uint32_t top_k,
                             uint32_t num_experts,
                             const float* x_dev,
                             const MoeXt30Scratch& scratch,
                             float* y_out_dev,
                             uint32_t max_unique_experts,
                             uint32_t i_active,
                             bool use_i16_acts,
                             float beta,
                             bool down_fwht512) {
  const MoeXt30Route route = select_moe_xt30_route(W_gate_exps, W_up_exps, W_down_exps, M, top_k,
                                                   i_active, down_fwht512);
  if (route == MoeXt30Route::kUnsupported) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "moe_swiglu_xt30: unsupported shape/format/M/i_active");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)expert_ids_dev; (void)expert_weights_dev; (void)num_experts; (void)x_dev;
  (void)scratch; (void)y_out_dev; (void)max_unique_experts; (void)use_i16_acts; (void)beta;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const bool budgeted = (max_unique_experts > 0u && scratch.budgeted_weights_dev != nullptr);
  float* bud_ptr = budgeted ? scratch.budgeted_weights_dev : scratch.dummy_float_dev;
  if (!exec.modules || !expert_ids_dev || !expert_weights_dev || !x_dev || !y_out_dev ||
      !scratch.unique_expert_ids_dev || !scratch.unique_pair_offsets_dev ||
      !scratch.unique_pair_counts_dev || !scratch.sorted_token_ids_dev ||
      !scratch.inv_pair_pos_dev || !scratch.num_unique_dev || !scratch.x_hi_i8_dev ||
      !scratch.x_scale_dev || !scratch.exp_out_dev || !bud_ptr ||
      ((reinterpret_cast<uintptr_t>(scratch.exp_out_dev) & 15u) != 0u) ||
      (use_i16_acts && !scratch.x_lo_i8_dev) ||
      (route == MoeXt30Route::kQuarterSimtDp4a &&
       (!scratch.tasks_dev || !scratch.num_tasks_dev)) ||
      (route == MoeXt30Route::kXmxDpas &&
       (!scratch.h_hi_i8_dev || !scratch.h_lo_i8_dev || !scratch.h_scale_dev)) ||
      (down_fwht512 && !scratch.h_mid_f32_dev) ||
      num_experts == 0u || num_experts > 512u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_swiglu_xt30: missing device buffers or invalid num_experts");
  }

  constexpr const char* kMod = "xe_xt_ops";
  const uint32_t inter_storage = W_gate_exps.rows;
  const uint32_t eff_inter = (i_active == 0u) ? inter_storage : i_active;

  // CODING_STANDARDS §2.3: intermediate launches use auto_barrier = true; prep_x and union_build
  // write disjoint buffers so prep_x runs with auto_barrier = false before union_build's barrier.
  XeExecContext no_barrier = exec;
  XeExecContext with_barrier = exec;
  no_barrier.auto_barrier = false;
  with_barrier.auto_barrier = true;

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

  if (use_i16_acts) {
    r = xt_quantize_activations_i16(no_barrier, x_dev, M, kMoeXt30Hidden, scratch.x_hi_i8_dev,
                                    scratch.x_lo_i8_dev, scratch.x_scale_dev);
  } else {
    r = xt_quantize_activations_i8(no_barrier, x_dev, M, kMoeXt30Hidden, scratch.x_hi_i8_dev,
                                   scratch.x_scale_dev);
  }
  if (!r.ok()) return r;

  const uint32_t write_bud = budgeted ? 1u : 0u;
  if (!run(with_barrier, "xt_moe_build_expert_union", 1u, 256u, 1u, expert_ids_dev,
           expert_weights_dev, M, top_k, num_experts, max_unique_experts, write_bud,
           scratch.unique_expert_ids_dev, scratch.unique_pair_offsets_dev,
           scratch.unique_pair_counts_dev, scratch.sorted_token_ids_dev, scratch.inv_pair_pos_dev,
           bud_ptr, scratch.num_unique_dev)) {
    return r;
  }

  const uint32_t* x_lo_ptr =
      (use_i16_acts || scratch.x_lo_i8_dev != nullptr) ? scratch.x_lo_i8_dev : scratch.x_hi_i8_dev;
  const uint32_t has_x_lo = use_i16_acts ? 1u : 0u;
  const uint64_t stride_g = W_gate_exps.expert_stride_bytes;
  const uint64_t stride_u = W_up_exps.expert_stride_bytes;
  const uint64_t stride_d = W_down_exps.expert_stride_bytes;
  const float* reduce_w = budgeted ? scratch.budgeted_weights_dev : expert_weights_dev;

  if (route == MoeXt30Route::kQuarterSimtDp4a) {
    const uint32_t num_parts = moe_xt30_num_parts(eff_inter);
    const uint32_t launch_tasks =
        moe_xt30_launch_tasks(M, top_k, num_experts, max_unique_experts, budgeted, eff_inter);
    if (!run(with_barrier, "moe_xt30_build_tasks", 1u, 256u, 1u, scratch.unique_expert_ids_dev,
             scratch.unique_pair_offsets_dev, scratch.unique_pair_counts_dev,
             scratch.sorted_token_ids_dev, scratch.num_unique_dev, num_parts, scratch.tasks_dev,
             scratch.num_tasks_dev)) {
      return r;
    }
    if (!run(with_barrier, "moe_xt30_quarter_simt_dp4a", launch_tasks, 512u, 1u, W_gate_exps.data,
             W_up_exps.data, W_down_exps.data, stride_g, stride_u, stride_d, scratch.tasks_dev,
             scratch.num_tasks_dev, scratch.x_hi_i8_dev, x_lo_ptr, scratch.x_scale_dev,
             scratch.exp_out_dev, inter_storage, eff_inter, has_x_lo)) {
      return r;
    }
    (void)run(exec, "moe_xt30_fused_reduce", (kMoeXt30Hidden >> 2) / 64u, 64u, M,
              scratch.exp_out_dev, reduce_w, scratch.inv_pair_pos_dev, y_out_dev, M, top_k,
              num_parts, beta);
    return r;
  }

  const uint32_t cap =
      budgeted ? std::min(num_experts, std::max(max_unique_experts, top_k)) : num_experts;
  const uint32_t max_pairs = M * top_k;
  const uint32_t max_u = static_cast<uint32_t>(std::min<uint64_t>(max_pairs, cap));
  float* h_mid_ptr = down_fwht512 ? scratch.h_mid_f32_dev : scratch.dummy_float_dev;
  const uint32_t write_h_f32 = down_fwht512 ? 1u : 0u;

  if (!run(with_barrier, "moe_xt30_dpas_gate_up", eff_inter / 64u, 128u, max_u, W_gate_exps.data,
           W_up_exps.data, stride_g, stride_u, scratch.unique_expert_ids_dev,
           scratch.unique_pair_offsets_dev, scratch.unique_pair_counts_dev,
           scratch.sorted_token_ids_dev, scratch.num_unique_dev, scratch.x_hi_i8_dev, x_lo_ptr,
           scratch.x_scale_dev, scratch.h_hi_i8_dev, scratch.h_lo_i8_dev, scratch.h_scale_dev,
           h_mid_ptr, inter_storage, eff_inter, has_x_lo, write_h_f32)) {
    return r;
  }

  uint32_t down_inter = eff_inter;
  uint32_t has_h_lo = 1u;
  if (down_fwht512) {
    r = moe_xt30_fwht512_quant(with_barrier, scratch.h_mid_f32_dev,
                               scratch.unique_pair_offsets_dev, scratch.unique_pair_counts_dev,
                               scratch.num_unique_dev, max_pairs, eff_inter, use_i16_acts,
                               scratch.h_hi_i8_dev, scratch.h_lo_i8_dev, scratch.h_scale_dev);
    if (!r.ok()) return r;
    down_inter = kMoeXt30MaxInter;
    has_h_lo = use_i16_acts ? 1u : 0u;
  }

  if (!run(with_barrier, "moe_xt30_dpas_down", kMoeXt30Hidden / 64u, 64u, max_u, W_down_exps.data,
           stride_d, scratch.unique_expert_ids_dev, scratch.unique_pair_offsets_dev,
           scratch.unique_pair_counts_dev, scratch.num_unique_dev, scratch.h_hi_i8_dev,
           scratch.h_lo_i8_dev, scratch.h_scale_dev, scratch.exp_out_dev, inter_storage,
           down_inter, has_h_lo)) {
    return r;
  }
  (void)run(exec, "moe_xt30_fused_reduce", (kMoeXt30Hidden >> 2) / 64u, 64u, M,
            scratch.exp_out_dev, reduce_w, scratch.inv_pair_pos_dev, y_out_dev, M, top_k, 1u,
            beta);
  return r;
#endif
}

}  // namespace arcjet::xe::xt_ops
