#include "arcjet/hc_prefill_plan.h"
#include "arcjet/xe_dispatch.h"
#include "xe_fwht_dispatch.h"
#include "xe_gemm_i8.h"
#include "xe_launch_util.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace arcjet::xe::gemm {

namespace {

inline bool gemm_eq_icase(const char* s, const char* lower_lit) noexcept {
  for (; *s != '\0' && *lower_lit != '\0'; ++s, ++lower_lit) {
    if (std::tolower(static_cast<unsigned char>(*s)) != static_cast<unsigned char>(*lower_lit)) {
      return false;
    }
  }
  return *s == '\0' && *lower_lit == '\0';
}

inline uint32_t effective_gs(const QuantMatrixView& W) noexcept {
  if (W.dtype == ArcjetDType::Q8_0_XE) return 32u;
  if (W.dtype == ArcjetDType::W6_XE || W.dtype == ArcjetDType::W5_XE) {
    return (W.group_size == 0u) ? 64u : static_cast<uint32_t>(W.group_size);
  }
  return (W.group_size == 0u) ? 32u : static_cast<uint32_t>(W.group_size);
}

inline uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
  return ((v + a - 1u) / a) * a;
}

inline uint32_t tile_k_for_dtype(ArcjetDType dtype, uint32_t gs) noexcept {
  switch (dtype) {
    case ArcjetDType::FP16_XE:
      return 16u;
    case ArcjetDType::Q8_0_XE:
      return 32u;
    case ArcjetDType::W8_XE:
    case ArcjetDType::W4_XE:
      return (gs == 0u) ? 32u : gs;
    case ArcjetDType::W6_XE:
      return (gs == 32u) ? 32u : 64u;
    case ArcjetDType::W5_XE:
      return 64u;
    case ArcjetDType::IQ4_XS_XE:
    case ArcjetDType::Q4_K_XE:
    case ArcjetDType::Q5_K_XE:
    case ArcjetDType::Q6_K_XE:
      return 256u;
    default:
      return 1u;
  }
}

#ifdef ARCJET_ENABLE_GPU
inline bool valid_w5_w6_gs(const QuantMatrixView& W) noexcept {
  if (W.dtype != ArcjetDType::W6_XE && W.dtype != ArcjetDType::W5_XE) return true;
  const uint32_t gs = effective_gs(W);
  return gs == 32u || gs == 64u;
}

constexpr const char* kNaiveModule = "xe_gemm_naive";
constexpr const char* kXmxModule = "xe_gemm_xmx";
constexpr const char* kMoeModule = "xe_gemm_moe";
constexpr const char* kMoeM16Module = "xe_gemm_moe_m16";
constexpr const char* kMoeW4A16Module = "xe_gemm_moe_w4a16";
constexpr const char* kSlmAModule = "xe_gemm_slm_a";
constexpr const char* kSmallMModule = "xe_gemm_small_m";
constexpr const char* kHcPrefillModuleName = "xe_hc_prefill";

inline uint32_t gs_to_shift(uint32_t gs) noexcept {
  return (gs == 128u) ? 2u : 0u;
}

inline bool uses_i8_xmx(const QuantMatrixView& W) noexcept {
  return W.dtype == ArcjetDType::W8_XE || W.dtype == ArcjetDType::Q8_0_XE ||
         W.dtype == ArcjetDType::W6_XE || W.dtype == ArcjetDType::W5_XE ||
         (W.dtype == ArcjetDType::W4_XE && !quant_w4_any_zp(W)) ||
         W.dtype == ArcjetDType::IQ4_XS_XE;
}

/// T35 prefill V2 GEMM/MoE gate: opt-in (=0 default after NAS Arc 140T warmed A/B showed V1
/// grf=128 faster than V2 grf=256 on LPDDR5X); parses 1/true/on vs 0/false/off case-insensitively
/// and warns once on unrecognized spellings.
inline bool t35_prefill_v2_enabled() noexcept {
  const char* e = std::getenv("ARCJET_T35_PREFILL_V2");
  if (e == nullptr || *e == '\0') return false;
  if (gemm_eq_icase(e, "1") || gemm_eq_icase(e, "true") || gemm_eq_icase(e, "on")) return true;
  if (gemm_eq_icase(e, "0") || gemm_eq_icase(e, "false") || gemm_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_T35_PREFILL_V2='%s', defaulting to 0\n", e);
  }
  return false;
}

Result<void> launch_3d(const XeExecContext& exec,
                       ze_kernel_handle_t kern,
                       uint32_t group_count_x,
                       uint32_t group_size_x,
                       uint32_t group_count_y,
                       uint32_t group_count_z) {
  ze_command_list_handle_t cl = detail::get_cmd_list(exec);
  if (!cl) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "Null Level Zero command list");
  }
  ze_result_t rc = zeKernelSetGroupSize(kern, group_size_x, 1u, 1u);
  if (rc != ZE_RESULT_SUCCESS) {
    std::ostringstream oss;
    oss << "zeKernelSetGroupSize(" << group_size_x << ") failed rc=0x" << std::hex
        << static_cast<uint32_t>(rc);
    return Result<void>::Err(ErrorCode::GPU_ERROR, oss.str());
  }
  auto* const prof = runtime::LaunchProfiler::installed();
  if (prof != nullptr) prof->begin(cl);
  ze_group_count_t gc{group_count_x, group_count_y, group_count_z};
  rc = zeCommandListAppendLaunchKernel(cl, kern, &gc, nullptr, 0, nullptr);
  if (rc != ZE_RESULT_SUCCESS) {
    std::ostringstream oss;
    oss << "zeCommandListAppendLaunchKernel failed rc=0x" << std::hex << static_cast<uint32_t>(rc);
    return Result<void>::Err(ErrorCode::GPU_ERROR, oss.str());
  }
  if (exec.auto_barrier) {
    rc = zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
    if (rc != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "zeCommandListAppendBarrier failed");
    }
  }
  if (prof != nullptr) prof->end(cl, kern);
  return Result<void>::Ok();
}

/// Persistent grow-on-demand USM_Device workspace keyed by ze_context_handle_t.
/// Allocated via exec.ctx inside gemm::init(exec) (never USM_Host/USM_Shared).
struct GemmWorkspace {
  ze_context_handle_t ctx_handle = nullptr;
  ze_device_handle_t dev_handle = nullptr;

  // Dense activation prep scratch (A_f16 / A_i8 + A_scale + A_sum) and Split-K partial sums
  void* a_buf = nullptr;
  size_t a_buf_bytes = 0;
  void* a_scale = nullptr;
  size_t a_scale_bytes = 0;
  void* a_sum = nullptr;
  size_t a_sum_bytes = 0;
  void* splitk_partial = nullptr;
  size_t splitk_partial_bytes = 0;

  // Grouped-MoE token-sort metadata & activation/intermediate buffers
  void* expert_cursors = nullptr;  // 256 * u32
  size_t expert_cursors_bytes = 0;
  void* tile_count = nullptr;  // 16 * u32 ([0]=num_tiles)
  size_t tile_count_bytes = 0;
  void* tile_desc = nullptr;  // max_tiles * uint4 (flat adjacent m<=16 tiles, LPT-ordered)
  size_t tile_desc_bytes = 0;
  void* sorted_token_ids = nullptr;  // P * u32
  size_t sorted_token_bytes = 0;
  void* inv_pos = nullptr;  // P * u32
  size_t inv_pos_bytes = 0;

  void* moe_x_buf = nullptr;
  size_t moe_x_bytes = 0;
  void* moe_x_scale = nullptr;
  size_t moe_x_scale_bytes = 0;
  void* moe_x_sum = nullptr;
  size_t moe_x_sum_bytes = 0;

  void* moe_mid_buf = nullptr;
  size_t moe_mid_bytes = 0;
  void* moe_mid_i8 = nullptr;
  size_t moe_mid_i8_bytes = 0;
  void* moe_mid_scale = nullptr;
  size_t moe_mid_scale_bytes = 0;
  void* moe_mid_sum = nullptr;
  size_t moe_mid_sum_bytes = 0;

  void* moe_out_buf = nullptr;
  size_t moe_out_bytes = 0;

  // Deferred free list: never call zeMemFree mid-recording while prior kernels in the same
  // command list may still reference an old buffer pointer; flushed only on init().
  std::vector<void*> retired_ptrs;

  void flush_retired() noexcept {
    for (void* p : retired_ptrs) {
      if (p) zeMemFree(ctx_handle, p);
    }
    retired_ptrs.clear();
  }

  Result<void> ensure_buf(void*& ptr, size_t& cap, size_t need) {
    if (need <= cap && ptr != nullptr) return Result<void>::Ok();
    const size_t alloc_sz = std::max(need, cap * 2u);
    void* new_ptr = nullptr;
    ze_device_mem_alloc_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    const ze_result_t rc = zeMemAllocDevice(ctx_handle, &desc, alloc_sz, 64, dev_handle, &new_ptr);
    if (rc != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "gemm workspace zeMemAllocDevice failed");
    }
    if (ptr != nullptr) {
      retired_ptrs.push_back(ptr);
    }
    ptr = new_ptr;
    cap = alloc_sz;
    return Result<void>::Ok();
  }

  Result<void> init_defaults(ze_context_handle_t c, ze_device_handle_t d) {
    ctx_handle = c;
    dev_handle = d;
    auto r = ensure_buf(expert_cursors, expert_cursors_bytes, 256u * sizeof(uint32_t));
    if (!r.ok()) return r;
    r = ensure_buf(tile_count, tile_count_bytes, 16u * sizeof(uint32_t));
    if (!r.ok()) return r;
    r = ensure_buf(tile_desc, tile_desc_bytes, 4096u * 4u * sizeof(uint32_t));
    if (!r.ok()) return r;
    // Pre-size for pp2048/pp4096 & K=8192 (incl. per-group INT8 scales & sums, CODING_STANDARDS §1.5)
    r = ensure_buf(a_buf, a_buf_bytes, 4096u * 8192u * sizeof(uint16_t));
    if (!r.ok()) return r;
    r = ensure_buf(a_scale, a_scale_bytes, 4096u * 256u * sizeof(float));
    if (!r.ok()) return r;
    r = ensure_buf(a_sum, a_sum_bytes, 4096u * 256u * sizeof(float));
    if (!r.ok()) return r;
    r = ensure_buf(splitk_partial, splitk_partial_bytes, 4u * 4096u * 512u * sizeof(float));
    if (!r.ok()) return r;
    // T39: Pre-size MoE & Split-K workspace buffers for T=4096, top_k=8 (P=32768), D=2048, inter=512
    // (~384.45 MiB total, all individual buffers <= 256 MiB << 2 GiB ADR-0002 cap) so layered
    // super-chunk prefill and serving never allocate/retire mid-recording (CODING_STANDARDS §1.5).
    r = ensure_buf(sorted_token_ids, sorted_token_bytes, 32768u * sizeof(uint32_t));
    if (!r.ok()) return r;
    r = ensure_buf(inv_pos, inv_pos_bytes, 32768u * sizeof(uint32_t));
    if (!r.ok()) return r;
    r = ensure_buf(moe_x_buf, moe_x_bytes, 4096u * 2048u * sizeof(uint16_t));
    if (!r.ok()) return r;
    r = ensure_buf(moe_x_scale, moe_x_scale_bytes, 4096u * 64u * sizeof(float));
    if (!r.ok()) return r;
    r = ensure_buf(moe_x_sum, moe_x_sum_bytes, 4096u * 64u * sizeof(float));
    if (!r.ok()) return r;
    r = ensure_buf(moe_mid_buf, moe_mid_bytes, 32768u * 512u * sizeof(uint16_t));
    if (!r.ok()) return r;
    r = ensure_buf(moe_mid_i8, moe_mid_i8_bytes, 32768u * 512u * sizeof(int8_t));
    if (!r.ok()) return r;
    r = ensure_buf(moe_mid_scale, moe_mid_scale_bytes, 32768u * 16u * sizeof(float));
    if (!r.ok()) return r;
    r = ensure_buf(moe_mid_sum, moe_mid_sum_bytes, 32768u * 16u * sizeof(float));
    if (!r.ok()) return r;
    r = ensure_buf(moe_out_buf, moe_out_bytes, 32768u * 2048u * sizeof(float));
    return r;
  }
  void free_all() noexcept {
    flush_retired();
    auto free_ptr = [&](void*& p, size_t& sz) noexcept {
      if (p && ctx_handle) (void)zeMemFree(ctx_handle, p);
      p = nullptr;
      sz = 0;
    };
    free_ptr(a_buf, a_buf_bytes);
    free_ptr(a_scale, a_scale_bytes);
    free_ptr(a_sum, a_sum_bytes);
    free_ptr(splitk_partial, splitk_partial_bytes);
    free_ptr(expert_cursors, expert_cursors_bytes);
    free_ptr(tile_count, tile_count_bytes);
    free_ptr(tile_desc, tile_desc_bytes);
    free_ptr(sorted_token_ids, sorted_token_bytes);
    free_ptr(inv_pos, inv_pos_bytes);
    free_ptr(moe_x_buf, moe_x_bytes);
    free_ptr(moe_x_scale, moe_x_scale_bytes);
    free_ptr(moe_x_sum, moe_x_sum_bytes);
    free_ptr(moe_mid_buf, moe_mid_bytes);
    free_ptr(moe_mid_i8, moe_mid_i8_bytes);
    free_ptr(moe_mid_scale, moe_mid_scale_bytes);
    free_ptr(moe_mid_sum, moe_mid_sum_bytes);
    free_ptr(moe_out_buf, moe_out_bytes);
  }
};

std::mutex g_ws_mutex;
std::unordered_map<ze_context_handle_t, GemmWorkspace> g_workspaces;

void cleanup_gemm_workspace_for_ctx(void* raw_ctx) noexcept {
  if (!raw_ctx) return;
  const auto ch = static_cast<ze_context_handle_t>(raw_ctx);
  std::lock_guard<std::mutex> lk(g_ws_mutex);
  auto it = g_workspaces.find(ch);
  if (it != g_workspaces.end()) {
    it->second.free_all();
    g_workspaces.erase(it);
  }
}

Result<GemmWorkspace*> get_or_init_workspace(const XeExecContext& exec) {
  if (!exec.ctx || !exec.ctx->context() || !exec.ctx->device()) {
    return Result<GemmWorkspace*>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "gemm: null ZeContext in XeExecContext");
  }
  static std::once_flag reg_flag;
  std::call_once(reg_flag, []() {
    runtime::ZeContext::register_pre_destroy_hook(&cleanup_gemm_workspace_for_ctx);
  });
  std::lock_guard<std::mutex> lk(g_ws_mutex);
  const ze_context_handle_t ch = exec.ctx->context();
  auto it = g_workspaces.find(ch);
  if (it != g_workspaces.end()) {
    return Result<GemmWorkspace*>::Ok(&it->second);
  }
  GemmWorkspace& ws = g_workspaces[ch];
  auto r = ws.init_defaults(ch, exec.ctx->device());
  if (!r.ok()) {
    ws.free_all();
    g_workspaces.erase(ch);
    return Result<GemmWorkspace*>::Err(r.error(), r.message());
  }
  return Result<GemmWorkspace*>::Ok(&ws);
}

Result<void> launch_prep_a_f16(const XeExecContext& exec, const float* A_dev, void* A_f16_dev,
                               uint32_t M, uint32_t K, uint32_t K_pad) {
  auto kres = exec.modules->get_kernel(kXmxModule, "prep_a_f32_to_f16");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, A_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_f16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, M);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K_pad);
  if (!r.ok()) return r;

  constexpr uint32_t kWg = 64u;
  const uint32_t gx = ((K_pad >> 2) + kWg - 1u) / kWg;
  return detail::launch_1d(exec, kern, gx, kWg, M, 1u);
}

Result<void> launch_prep_a_i8(const XeExecContext& exec, const float* A_dev, void* A_i8_dev,
                              void* A_scale_dev, uint32_t M, uint32_t K, uint32_t K_pad) {
  const bool use_128 = prep_a_128_selected(exec.prompt_read, M, K, K_pad);
  auto kres = exec.modules->get_kernel(
      use_128 ? kHcPrefillModuleName : kXmxModule,
      use_128 ? "prep_a_f32_to_i8_row_128" : "prep_a_f32_to_i8_row");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, A_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_i8_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_scale_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, M);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K_pad);
  if (!r.ok()) return r;

  const uint32_t lsz = use_128
      ? 128u
      : ((K == K_pad && K_pad > 2048u && K_pad <= 8192u) ? 256u : 128u);
  return detail::launch_1d(exec, kern, M, lsz, 1u, 1u);
}

Result<void> launch_prep_a_i8_row_sum(const XeExecContext& exec, const float* A_dev,
                                      void* A_i8_dev, void* A_scale_dev, void* A_sum_i32_dev,
                                      uint32_t M, uint32_t K, uint32_t K_pad) {
  const bool use_128 = prep_a_128_selected(exec.prompt_read, M, K, K_pad);
  auto kres = exec.modules->get_kernel(
      use_128 ? kHcPrefillModuleName : kXmxModule,
      use_128 ? "prep_a_f32_to_i8_row_sum_128" : "prep_a_f32_to_i8_row_sum");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, A_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_i8_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_scale_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_sum_i32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, M);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K_pad);
  if (!r.ok()) return r;

  const uint32_t lsz = use_128
      ? 128u
      : ((K == K_pad && K_pad > 2048u && K_pad <= 8192u) ? 256u : 128u);
  return detail::launch_1d(exec, kern, M, lsz, 1u, 1u);
}

Result<void> launch_w5_w6_i8_xmx(const XeExecContext& exec, const QuantMatrixView& W,
                                 const void* A_i8_dev, const void* A_scale_dev,
                                 const void* A_sum_i32_dev, float* C_dev, uint32_t M,
                                 uint32_t K_pad, uint32_t gs, float alpha, float beta) {
  if (gs != 32u && gs != 64u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "gemm: W6_XE/W5_XE group_size must be 32 or 64");
  }
  if (W.has_zero_point && A_sum_i32_dev == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "gemm: A_sum_i32_dev required when W.has_zero_point");
  }
  const bool is_w6 = (W.dtype == ArcjetDType::W6_XE);
  if (gemm_w6_slm_a_selected(exec.prompt_read, W, gs, M, K_pad, beta)) {
    static const bool logged_once = [] {
      std::fprintf(stderr, "[arcjet] prompt dense W6 products: gemm_w6_i8_slm_a\n");
      return true;
    }();
    (void)logged_once;
    auto kx = exec.modules->get_kernel(kSlmAModule, "gemm_w6_i8_slm_a");
    if (!kx.ok()) return Result<void>::Err(kx.error(), kx.message());
    ze_kernel_handle_t kern = kx.value();
    uint32_t arg = 0;
    auto r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_i8_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_scale_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_sum_i32_dev != nullptr ? A_sum_i32_dev : A_scale_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, C_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W.has_zero_point ? 1u : 0u); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, alpha * 0.25f); if (!r.ok()) return r;
    return detail::launch_1d(exec, kern, (M + 31u) / 32u, 256u, (W.rows + 511u) / 512u, 1u);
  }
  const bool use_bn128 = (M >= 256u && W.rows >= 512u);
  const uint32_t bn = use_bn128 ? 128u : 64u;
  const uint32_t gx_m = (M + 31u) / 32u;
  const uint32_t gy_n = (W.rows + bn - 1u) / bn;
  const char* kname = is_w6 ? (use_bn128 ? "gemm_w6_xe_xmx_bn128" : "gemm_w6_xe_xmx_bn64")
                            : (use_bn128 ? "gemm_w5_xe_xmx_bn128" : "gemm_w5_xe_xmx_bn64");
  auto kres = exec.modules->get_kernel(kXmxModule, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  const uint32_t hz = W.has_zero_point ? 1u : 0u;
  const float alpha_eff = alpha * (is_w6 ? 0.25f : 0.125f);
  const void* sum_arg = (A_sum_i32_dev != nullptr) ? A_sum_i32_dev : A_scale_dev;

  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, W.data);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_i8_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_scale_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, sum_arg);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, C_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, M);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K_pad);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, gs);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, hz);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, alpha_eff);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, beta);
  if (!r.ok()) return r;

  return detail::launch_1d(exec, kern, gx_m, 32u, gy_n, 1u);
}

Result<void> launch_prep_a_i8_fwht32(const XeExecContext& exec, const float* A_dev, void* A_i8_dev,
                                     void* A_scale_dev, uint32_t M, uint32_t K, uint32_t K_pad) {
  auto kres = exec.modules->get_kernel(kXmxModule, "prep_a_f32_fwht32_to_i8_row");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, A_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_scale_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;

  const uint32_t lsz = (K_pad > 2048u) ? 256u : 128u;
  return detail::launch_1d(exec, kern, M, lsz, 1u, 1u);
}

Result<void> launch_prep_a_i8_group(const XeExecContext& exec, const float* A_dev, void* A_i8_dev,
                                    void* A_scale_grp_dev, void* A_sum_grp_dev, uint32_t M,
                                    uint32_t K, uint32_t K_pad, uint32_t gs, bool use_fwht32) {
  auto kres = exec.modules->get_kernel(kXmxModule, "prep_a_f32_to_i8_group");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  const uint32_t fwht_u32 = use_fwht32 ? 1u : 0u;
  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, A_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_scale_grp_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_sum_grp_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, gs); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, fwht_u32); if (!r.ok()) return r;

  const uint32_t num_kg = K_pad / gs;
  return detail::launch_1d(exec, kern, (num_kg + 7u) / 8u, 64u, M, 1u);
}

Result<void> launch_small_m_splitk_reduce(const XeExecContext& exec, const void* partial_dev,
                                          float* C_dev, uint32_t count, uint32_t split_k,
                                          float alpha, float beta) {
  auto kres = exec.modules->get_kernel(kSmallMModule, "gemm_small_m_splitk_reduce");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, partial_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, C_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, count);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, split_k);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, alpha);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, beta);
  if (!r.ok()) return r;

  constexpr uint32_t kWg = 64u;
  const uint32_t gx = (count + kWg - 1u) / kWg;
  return detail::launch_1d(exec, kern, gx, kWg, 1u, 1u);
}

inline bool supports_w4a16_path(const QuantMatrixView& W) noexcept {
  if (W.dtype == ArcjetDType::FP16_XE) return true;
  if (W.dtype == ArcjetDType::W4_XE || W.dtype == ArcjetDType::W8_XE ||
      W.dtype == ArcjetDType::Q8_0_XE) {
    const uint32_t gs = effective_gs(W);
    return (gs == 32u || gs == 128u);
  }
  return false;
}

Result<void> launch_splitk_reduce(const XeExecContext& exec, const void* partial_dev, float* C_dev,
                                  uint32_t count, uint32_t split_k, float alpha, float beta) {
  auto kres = exec.modules->get_kernel(kXmxModule, "gemm_splitk_reduce");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, partial_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, C_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, count);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, split_k);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, alpha);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, beta);
  if (!r.ok()) return r;

  constexpr uint32_t kWg = 64u;
  const uint32_t gx = (count + kWg - 1u) / kWg;
  return detail::launch_1d(exec, kern, gx, kWg, 1u, 1u);
}

Result<void> launch_naive_gemm(const XeExecContext& exec, const QuantMatrixView& W,
                               const float* A_dev, float* C_dev, uint32_t M, float alpha,
                               float beta) {
  const char* kname = nullptr;
  bool pass_gs = false;
  bool pass_zp = false;
  uint32_t gs = W.group_size;

  switch (W.dtype) {
    case ArcjetDType::FP32:      kname = "gemm_fp32"; break;
    case ArcjetDType::FP16_XE:   kname = "gemm_fp16_xe"; break;
    case ArcjetDType::W8_XE:     kname = "gemm_w8_xe"; pass_gs = true; if (gs == 0) gs = 32; break;
    case ArcjetDType::Q8_0_XE:   kname = "gemm_w8_xe"; pass_gs = true; gs = 32; break;
    case ArcjetDType::W4_XE:     kname = "gemm_w4_xe"; pass_gs = true; pass_zp = true; if (gs == 0) gs = 32; break;
    case ArcjetDType::IQ4_XS_XE: kname = "gemm_iq4_xs_xe"; break;
    case ArcjetDType::Q4_K_XE:   kname = "gemm_q4_k_xe"; break;
    case ArcjetDType::Q5_K_XE:   kname = "gemm_q5_k_xe"; break;
    case ArcjetDType::Q6_K_XE:   kname = "gemm_q6_k_xe"; break;
    case ArcjetDType::W6_XE:
      if (!valid_w5_w6_gs(W)) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED,
                                 "gemm: W6_XE/W5_XE group_size must be 32 or 64");
      }
      kname = "gemm_w6_xe";
      pass_gs = true;
      pass_zp = true;
      gs = effective_gs(W);
      break;
    case ArcjetDType::W5_XE:
      if (!valid_w5_w6_gs(W)) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED,
                                 "gemm: W6_XE/W5_XE group_size must be 32 or 64");
      }
      kname = "gemm_w5_xe";
      pass_gs = true;
      pass_zp = true;
      gs = effective_gs(W);
      break;
    default:
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "gemm: unsupported ArcjetDType");
  }

  auto kres = exec.modules->get_kernel(kNaiveModule, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, W.data);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, C_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, M);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.cols);
  if (!r.ok()) return r;
  if (pass_gs) {
    r = detail::set_arg(kern, arg++, gs);
    if (!r.ok()) return r;
  }
  if (pass_zp) {
    const uint32_t hz = quant_w4_zp_mode(W);
    r = detail::set_arg(kern, arg++, hz);
    if (!r.ok()) return r;
  }
  r = detail::set_arg(kern, arg++, alpha);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, beta);
  if (!r.ok()) return r;

  constexpr uint32_t kWg = 64u;
  const uint32_t gx = (W.rows + kWg - 1u) / kWg;
  return detail::launch_1d(exec, kern, gx, kWg, M, 1u);
}

Result<void> launch_moe_slot_naive(const XeExecContext& exec, const QuantMatrixView& W_exps,
                                   const float* A_dev, float* C_dev, const uint32_t* expert_ids_dev,
                                   const float* expert_weights_dev, uint32_t slot_idx,
                                   uint32_t top_k, uint32_t T, bool accum_weighted) {
  auto kres = exec.modules->get_kernel(kNaiveModule, "moe_batched_slot_gemm");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  const uint32_t dt = static_cast<uint32_t>(W_exps.dtype);
  const uint32_t gs = effective_gs(W_exps);
  const uint32_t hz = quant_w4_zp_mode(W_exps);
  const uint32_t aw = accum_weighted ? 1u : 0u;

  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, W_exps.data);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, C_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, expert_ids_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, expert_weights_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, slot_idx);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, top_k);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W_exps.expert_stride_bytes);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, dt);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W_exps.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W_exps.cols);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, gs);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, hz);
  if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, aw);
  if (!r.ok()) return r;

  constexpr uint32_t kWg = 64u;
  const uint32_t gx = (W_exps.rows + kWg - 1u) / kWg;
  return detail::launch_1d(exec, kern, gx, kWg, T, 1u);
}
#endif

}  // namespace

Result<void> init(const XeExecContext& exec) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !exec.ctx) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "gemm::init: null module cache or ZeContext");
  }
  auto r = exec.modules->load_module(kNaiveModule);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kXmxModule);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kMoeModule);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kMoeM16Module);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kMoeW4A16Module);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kSlmAModule);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kSmallMModule);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kHcPrefillModuleName);
  if (!r.ok()) return r;
  auto ws = get_or_init_workspace(exec);
  if (!ws.ok()) return Result<void>::Err(ws.error(), ws.message());
  ws.value()->flush_retired();
  return Result<void>::Ok();
#endif
}

bool prefill_w4a16_enabled() noexcept {
  // v1.5: default OFF = native INT8-XMX prefill (measured +47% pp2048 / +48% pp8192 vs
  // W4A16 swizzled XMX; FP16-ref KLD 0.0243 nats / 96.94% top1, within v14 q8g32 gate band).
  // ARCJET_PREFILL_W4A16=1 restores the higher-accuracy FP16-activation XMX path.
  const char* e = std::getenv("ARCJET_PREFILL_W4A16");
  if (e == nullptr || *e == '\0') return false;
  if (gemm_eq_icase(e, "1") || gemm_eq_icase(e, "true") || gemm_eq_icase(e, "on")) return true;
  if (gemm_eq_icase(e, "0") || gemm_eq_icase(e, "false") || gemm_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_PREFILL_W4A16='%s', defaulting to 0\n", e);
  }
  return false;
}

bool small_m_splitk_enabled() noexcept {
  const char* e = std::getenv("ARCJET_SMALL_M_SPLITK");
  if (e == nullptr || *e == '\0') return true;
  if (gemm_eq_icase(e, "1") || gemm_eq_icase(e, "true") || gemm_eq_icase(e, "on")) return true;
  if (gemm_eq_icase(e, "0") || gemm_eq_icase(e, "false") || gemm_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_SMALL_M_SPLITK='%s', defaulting to 1\n", e);
  }
  return true;
}

uint32_t moe_xmx_min_avg_m_e() noexcept {
  const char* e = std::getenv("ARCJET_MOE_XMX_MIN_AVG_ME");
  if (e == nullptr || *e == '\0') return 24u;
  char* end = nullptr;
  const unsigned long parsed = std::strtoul(e, &end, 10);
  if (end == e || *end != '\0' || parsed == 0ul || parsed > 256ul) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(stderr,
                   "[arcjet] warning: invalid ARCJET_MOE_XMX_MIN_AVG_ME='%s', defaulting to 24\n",
                   e);
    }
    return 24u;
  }
  return static_cast<uint32_t>(parsed);
}

bool moe_xmx_min_avg_explicit() noexcept {
  const char* e = std::getenv("ARCJET_MOE_XMX_MIN_AVG_ME");
  if (e == nullptr || *e == '\0') return false;
  char* end = nullptr;
  const unsigned long v = std::strtoul(e, &end, 10);
  return end != e && *end == '\0' && v >= 1ul && v <= 256ul;  // what `moe_xmx_min_avg_m_e` accepts
}

bool prefill_i8_group_enabled() noexcept {
  const char* e = std::getenv("ARCJET_PREFILL_I8_GROUP");
  if (e == nullptr || *e == '\0') return true;
  if (gemm_eq_icase(e, "1") || gemm_eq_icase(e, "true") || gemm_eq_icase(e, "on")) return true;
  if (gemm_eq_icase(e, "0") || gemm_eq_icase(e, "false") || gemm_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_PREFILL_I8_GROUP='%s', defaulting to 1\n",
                 e);
  }
  return true;
}

bool prefill_moe_opt_enabled() noexcept {
  const char* e = std::getenv("ARCJET_PREFILL_MOE_OPT");
  if (e == nullptr || *e == '\0') return true;
  if (gemm_eq_icase(e, "1") || gemm_eq_icase(e, "true") || gemm_eq_icase(e, "on")) return true;
  if (gemm_eq_icase(e, "0") || gemm_eq_icase(e, "false") || gemm_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_PREFILL_MOE_OPT='%s', defaulting to 1\n",
                 e);
  }
  return true;
}

/// Default on; a value that is neither on nor off is reported and ignored.
static bool slm_a_switch(const char* name, std::atomic<bool>& warned) noexcept {
  const char* e = std::getenv(name);
  if (e == nullptr || *e == '\0') return true;
  if (gemm_eq_icase(e, "1") || gemm_eq_icase(e, "true") || gemm_eq_icase(e, "on")) return true;
  if (gemm_eq_icase(e, "0") || gemm_eq_icase(e, "false") || gemm_eq_icase(e, "off")) return false;
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr, "[arcjet] warning: unrecognized %s='%s', defaulting to 1\n", name, e);
  }
  return true;
}

bool prefill_moe_slm_a_enabled() noexcept {
  static std::atomic<bool> warned{false};
  return slm_a_switch("ARCJET_PREFILL_MOE_SHARED_A", warned);
}
bool prefill_dense_slm_a_enabled() noexcept {
  static std::atomic<bool> warned{false};
  return slm_a_switch("ARCJET_PREFILL_DENSE_SHARED_A", warned);
}
bool prefill_hc_xmx_enabled() noexcept {
  static std::atomic<bool> warned{false};
  return slm_a_switch("ARCJET_PREFILL_HC_XMX", warned);
}
bool prefill_prep_a_128_enabled() noexcept {
  static std::atomic<bool> warned{false};
  return slm_a_switch("ARCJET_PREFILL_PREP_A_128", warned);
}
bool prep_a_128_selected(bool prompt_read, uint32_t M, uint32_t K, uint32_t K_pad) noexcept {
  return prompt_read && M >= 32u && K == K_pad && K > 0u && (K & 31u) == 0u && K <= 4096u &&
         prefill_prep_a_128_enabled();
}

bool hc_prefill_xmx_selected(bool prompt_read, uint32_t T, ArcjetDType down, uint32_t down_gs, uint32_t up_gs,
                             uint32_t K_pad, uint32_t N, uint32_t LR, uint32_t D, uint32_t k_segments) noexcept {
  const bool down_w8 = (down == ArcjetDType::W8_XE || down == ArcjetDType::Q8_0_XE);
  return prompt_read && T >= 32u && down_w8 && down_gs == 32u && up_gs == 32u && LR == 256u &&
         D != 0u && (D % 512u) == 0u && N > 240u && N <= 512u && k_segments != 0u &&
         (K_pad % (k_segments * 128u)) == 0u && prefill_hc_xmx_enabled();
}

bool gemm_w6_slm_a_selected(bool prompt_read, const QuantMatrixView& W, uint32_t gs, uint32_t M,
                            uint32_t K_pad, float beta) noexcept {
  return prompt_read && W.dtype == ArcjetDType::W6_XE && gs == 32u && beta == 0.0f && M >= 32u &&
         K_pad != 0u && (K_pad % 512u) == 0u && K_pad <= 4096u && W.rows != 0u &&
         (W.rows % 16u) == 0u && prefill_dense_slm_a_enabled();
}

bool gemm_fp16_slm_a_selected(bool prompt_read, const QuantMatrixView& W, uint32_t M,
                              uint32_t K_pad, float beta) noexcept {
  return prompt_read && W.dtype == ArcjetDType::FP16_XE && beta == 0.0f && M >= 32u &&
         K_pad != 0u && W.cols == K_pad && (K_pad % 64u) == 0u && W.rows != 0u &&
         (W.rows % 16u) == 0u && prefill_dense_slm_a_enabled();
}

bool moe_prefill_slm_a_supported(const QuantMatrixView& W_gate_exps,
                                 const QuantMatrixView& W_up_exps,
                                 const QuantMatrixView& W_down_exps,
                                 uint32_t x_group_size,
                                 bool w_down_fwht32) noexcept {
  for (const QuantMatrixView* W : {&W_gate_exps, &W_up_exps, &W_down_exps}) {
    if (W->dtype != ArcjetDType::W4_XE || effective_gs(*W) != 32u || quant_w4_zp_mode(*W) != 2u) {
      return false;
    }
  }
  const uint32_t D = W_gate_exps.cols;
  return x_group_size == 32u && !w_down_fwht32 && W_gate_exps.rows == 512u &&
         W_up_exps.rows == 512u && W_up_exps.cols == D && W_down_exps.cols == 512u &&
         W_down_exps.rows == D && (D == 1024u || D == 2048u);
}

MoePrefillI8Route moe_prefill_select_i8_route(const QuantMatrixView& W_gate_exps,
                                              const QuantMatrixView& W_down_exps,
                                              uint32_t T,
                                              uint32_t top_k,
                                              uint32_t x_group_size,
                                              bool w_down_fwht32,
                                              bool prefill_moe_opt,
                                              uint32_t min_avg_m_e,
                                              uint32_t num_experts,
                                              MoeSlmAChoice slm_a) noexcept {
  MoePrefillI8Route route{};
  const uint32_t P = T * top_k;
  const uint32_t eff_experts = (num_experts == 0u) ? 256u : num_experts;
  const uint32_t avg_m_e = P / eff_experts;
  const uint32_t gu_gs = effective_gs(W_gate_exps);
  const uint32_t dn_gs = effective_gs(W_down_exps);
  const bool x_is_per_row = (x_group_size == 0u);
  const bool gu_sym_input = x_is_per_row && !quant_w4_any_zp(W_gate_exps);
  route.use_grp_mid = !x_is_per_row || quant_w4_any_zp(W_gate_exps) ||
                      quant_w4_any_zp(W_down_exps) || w_down_fwht32;

  if (!prefill_moe_opt) {
    // Legacy kill-switch path: forces BM=32 unified ZP kernels whenever use_grp_mid is active.
    route.tile_m = (route.use_grp_mid || avg_m_e >= min_avg_m_e) ? 32u : 16u;
    const bool m32 = (route.tile_m == 32u);
    route.gu_lsz = m32 ? 512u : 256u;
    if (route.use_grp_mid) {
      route.gu_use_sym_kernel = false;
      route.gu_kernel = "moe_gu_w4_zp_i8_fused_m32";
      route.dn_kernel = "moe_dn_w4_zp_i8_m32";
    } else {
      route.gu_use_sym_kernel = true;
      route.gu_kernel =
          (gu_gs == 128u)
              ? (m32 ? "moe_gu_w4_sym_g128_fused_i8_m32" : "moe_gu_w4_sym_g128_fused_i8")
              : (m32 ? "moe_gu_w4_sym_g32_fused_i8_m32" : "moe_gu_w4_sym_g32_fused_i8");
      route.dn_kernel = (dn_gs == 128u) ? (m32 ? "moe_dn_w4_sym_g128_m32" : "moe_dn_w4_sym_g128_m16")
                                        : (m32 ? "moe_dn_w4_sym_g32_m32" : "moe_dn_w4_sym_g32_m16");
    }
    return route;
  }

  if (slm_a.prompt_read && slm_a.enabled && slm_a.supported &&
      (!slm_a.min_avg_explicit || avg_m_e >= min_avg_m_e)) {
    return {/*use_grp_mid=*/true,
            /*gu_use_sym_kernel=*/false,
            /*tile_m=*/32u,
            /*gu_lsz=*/512u,
            "moe_gu_w4_swzp_i8_slm_a",
            "moe_dn_w4_swzp_i8_slm_a",
            /*slm_a=*/true};
  }

  // Optimized S1 path: adaptive BM=16 (avg_m_e < min_avg_m_e, e.g. pp512 avg_m_e=16) vs BM=32
  // (avg_m_e >= min_avg_m_e, e.g. pp896/pp1024/pp2048), plus symmetric-GU / asymmetric-DN split.
  route.tile_m = (avg_m_e >= min_avg_m_e) ? 32u : 16u;
  const bool m32 = (route.tile_m == 32u);
  route.gu_lsz = m32 ? 512u : 256u;

  if (!route.use_grp_mid) {
    route.gu_use_sym_kernel = true;
    route.gu_kernel =
        (gu_gs == 128u)
            ? (m32 ? "moe_gu_w4_sym_g128_fused_i8_m32" : "moe_gu_w4_sym_g128_fused_i8")
            : (m32 ? "moe_gu_w4_sym_g32_fused_i8_m32" : "moe_gu_w4_sym_g32_fused_i8");
    route.dn_kernel = (dn_gs == 128u) ? (m32 ? "moe_dn_w4_sym_g128_m32" : "moe_dn_w4_sym_g128_m16")
                                      : (m32 ? "moe_dn_w4_sym_g32_m32" : "moe_dn_w4_sym_g32_m16");
    return route;
  }

  if (gu_sym_input) {
    route.gu_use_sym_kernel = true;
    route.gu_kernel =
        (gu_gs == 128u)
            ? (m32 ? "moe_gu_w4_sym_g128_fused_i8_grp_m32" : "moe_gu_w4_sym_g128_fused_i8_grp_m16")
            : (m32 ? "moe_gu_w4_sym_g32_fused_i8_grp_m32" : "moe_gu_w4_sym_g32_fused_i8_grp_m16");
  } else {
    route.gu_use_sym_kernel = false;
    route.gu_kernel = m32 ? "moe_gu_w4_zp_i8_fused_m32" : "moe_gu_w4_zp_i8_fused_m16";
  }
  route.dn_kernel = m32 ? "moe_dn_w4_zp_i8_m32" : "moe_dn_w4_zp_i8_m16";
  return route;
}

MoePrefillPlan moe_prefill_select_plan(const QuantMatrixView& W_gate_exps,
                                       const QuantMatrixView& W_down_exps,
                                       uint32_t T,
                                       uint32_t top_k,
                                       bool w4a16_enabled,
                                       bool i8_group_enabled,
                                       uint32_t min_avg_m_e,
                                       uint32_t num_experts) noexcept {
  MoePrefillPlan plan{};
  const uint32_t P = T * top_k;
  const uint32_t eff_experts = (num_experts == 0u) ? 256u : num_experts;
  plan.avg_m_e = P / eff_experts;
  const uint32_t gu_gs = effective_gs(W_gate_exps);
  const uint32_t dn_gs = effective_gs(W_down_exps);
  const bool w4_both = (W_gate_exps.dtype == ArcjetDType::W4_XE &&
                        W_down_exps.dtype == ArcjetDType::W4_XE &&
                        (gu_gs == 32u || gu_gs == 128u) &&
                        (dn_gs == 32u || dn_gs == 128u));
  if (w4a16_enabled && plan.avg_m_e >= min_avg_m_e && w4_both) {
    plan.use_w4a16 = true;
    plan.tile_m = (plan.avg_m_e >= 64u) ? 64u : 32u;
    return plan;
  }
  const uint32_t inter_pad = ((W_gate_exps.rows + dn_gs - 1u) / dn_gs) * dn_gs;
  const bool both_sym = !quant_w4_any_zp(W_gate_exps) && !quant_w4_any_zp(W_down_exps);
  const bool any_zp = quant_w4_any_zp(W_gate_exps) || quant_w4_any_zp(W_down_exps);
  if (!w4a16_enabled && w4_both && inter_pad <= 512u && plan.avg_m_e >= min_avg_m_e) {
    if (both_sym) {
      plan.use_i8_m32 = true;
      plan.tile_m = 32u;
      return plan;
    }
    if (any_zp && i8_group_enabled) {
      plan.use_i8_m32 = true;
      plan.use_i8_zp = true;
      plan.tile_m = 32u;
      return plan;
    }
  }
  plan.tile_m = 16u;
  return plan;
}

bool matmul_i8_in_supported(const QuantMatrixView& W, uint32_t a_group_size) noexcept {
  if (W.data == nullptr || W.rows == 0u || W.cols == 0u) return false;
  const uint32_t gs = effective_gs(W);
  if (a_group_size == 0u) {
    if (W.dtype == ArcjetDType::W8_XE || W.dtype == ArcjetDType::Q8_0_XE) {
      return !W.has_zero_point && (gs == 32u || gs == 128u);
    }
    if (W.dtype == ArcjetDType::W6_XE || W.dtype == ArcjetDType::W5_XE) {
      return !W.has_zero_point && (gs == 32u || gs == 64u);
    }
    if (W.dtype == ArcjetDType::W4_XE) {
      return !quant_w4_any_zp(W) && (gs == 32u || gs == 128u);
    }
    return W.dtype == ArcjetDType::IQ4_XS_XE;
  }
  if (a_group_size != 32u && a_group_size != 128u) return false;
  if (W.dtype == ArcjetDType::W4_XE) {
    return !W.scale_word_zp && (gs == 32u || gs == 128u) && gs == a_group_size;
  }
  if (W.dtype == ArcjetDType::W8_XE || W.dtype == ArcjetDType::Q8_0_XE) {
    return !W.has_zero_point && (gs == 32u || gs == 128u) && gs == a_group_size;
  }
  return false;
}

bool matmul_shared_a_i8_supported(const QuantMatrixView* Ws,
                                  uint32_t count,
                                  bool use_fwht32,
                                  uint32_t a_group_size) noexcept {
  if (Ws == nullptr || count == 0u || count > 6u) return false;
  const uint32_t K = Ws[0].cols;
  if (K == 0u) return false;
  uint32_t max_tile_k = (a_group_size != 0u) ? a_group_size : 32u;
  for (uint32_t i = 0u; i < count; ++i) {
    const bool w56_zp_per_row =
        (a_group_size == 0u && !use_fwht32 && Ws[i].data != nullptr && Ws[i].rows != 0u &&
         (Ws[i].dtype == ArcjetDType::W6_XE || Ws[i].dtype == ArcjetDType::W5_XE) &&
         Ws[i].has_zero_point && (effective_gs(Ws[i]) == 32u || effective_gs(Ws[i]) == 64u));
    if (Ws[i].cols != K || (!matmul_i8_in_supported(Ws[i], a_group_size) && !w56_zp_per_row)) {
      return false;
    }
    if (use_fwht32 && Ws[i].dtype != ArcjetDType::W4_XE) {
      return false;
    }
    max_tile_k = std::max(max_tile_k, tile_k_for_dtype(Ws[i].dtype, effective_gs(Ws[i])));
  }
  const uint32_t shared_k_pad = align_up_u32(K, max_tile_k);
  for (uint32_t i = 0u; i < count; ++i) {
    if (Ws[i].dtype == ArcjetDType::W6_XE || Ws[i].dtype == ArcjetDType::W5_XE) {
      const uint32_t w_tile_k = tile_k_for_dtype(Ws[i].dtype, effective_gs(Ws[i]));
      if (shared_k_pad != align_up_u32(K, w_tile_k)) {
        return false;
      }
    }
  }
  return true;
}

Result<void> prep_a_i8_row(const XeExecContext& exec,
                           const float* A_dev,
                           int8_t* A_i8_dev,
                           float* A_scale_dev,
                           uint32_t M,
                           uint32_t K,
                           uint32_t K_pad,
                           bool use_fwht32) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)A_dev; (void)A_i8_dev; (void)A_scale_dev; (void)M; (void)K; (void)K_pad;
  (void)use_fwht32;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !exec.ctx || !A_dev || !A_i8_dev || !A_scale_dev || M == 0u || K == 0u ||
      K_pad < K || (K_pad & 31u) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "gemm::prep_a_i8_row: invalid arguments");
  }
  if (use_fwht32) {
    return launch_prep_a_i8_fwht32(exec, A_dev, A_i8_dev, A_scale_dev, M, K, K_pad);
  }
  return launch_prep_a_i8(exec, A_dev, A_i8_dev, A_scale_dev, M, K, K_pad);
#endif
}

Result<void> prep_a_i8_group(const XeExecContext& exec,
                             const float* A_dev,
                             int8_t* A_i8_dev,
                             float* A_scale_grp_dev,
                             float* A_sum_grp_dev,
                             uint32_t M,
                             uint32_t K,
                             uint32_t K_pad,
                             uint32_t group_size,
                             bool use_fwht32) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)A_dev; (void)A_i8_dev; (void)A_scale_grp_dev; (void)A_sum_grp_dev; (void)M;
  (void)K; (void)K_pad; (void)group_size; (void)use_fwht32;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !exec.ctx || !A_dev || !A_i8_dev || !A_scale_grp_dev || M == 0u || K == 0u ||
      K_pad < K || (group_size != 32u && group_size != 128u) || (K_pad % group_size) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "gemm::prep_a_i8_group: invalid arguments");
  }
  return launch_prep_a_i8_group(exec, A_dev, A_i8_dev, A_scale_grp_dev, A_sum_grp_dev, M, K, K_pad,
                                group_size, use_fwht32);
#endif
}

Result<void> matmul_i8_in(const XeExecContext& exec,
                          const QuantMatrixView& W,
                          const int8_t* A_i8_dev,
                          const float* A_scale_dev,
                          float* C_dev,
                          uint32_t M,
                          uint32_t K_pad,
                          float alpha,
                          float beta,
                          const float* A_sum_grp_dev,
                          uint32_t a_group_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)A_i8_dev; (void)A_scale_dev; (void)C_dev; (void)M; (void)K_pad;
  (void)alpha; (void)beta; (void)A_sum_grp_dev; (void)a_group_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !exec.ctx || !W.data || !A_i8_dev || !A_scale_dev || !C_dev || M == 0u ||
      W.rows == 0u || W.cols == 0u || K_pad < W.cols) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "gemm::matmul_i8_in: invalid arguments");
  }
  if (!matmul_i8_in_supported(W, a_group_size)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "gemm::matmul_i8_in: unsupported matrix or group_size");
  }
  if (W.has_zero_point && A_sum_grp_dev == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "gemm::matmul_i8_in: A_sum_grp_dev required when W.has_zero_point");
  }
  const uint32_t gs = effective_gs(W);
  const uint32_t tile_k = tile_k_for_dtype(W.dtype, gs);
  if ((K_pad % tile_k) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "gemm::matmul_i8_in: K_pad must be a multiple of tile_k");
  }
  if ((W.dtype == ArcjetDType::W6_XE || W.dtype == ArcjetDType::W5_XE) &&
      K_pad != align_up_u32(W.cols, tile_k)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "gemm::matmul_i8_in: K_pad must equal align_up(W.cols, tile_k)");
  }

  const bool use_bn128 = (M >= 256u && W.rows >= 512u);
  const uint32_t bn = use_bn128 ? 128u : 64u;
  const uint32_t gx_m = (M + 31u) / 32u;
  const uint32_t gy_n = (W.rows + bn - 1u) / bn;

  // Per-group INT8 XMX path (supports sym & asym has_zp=1 W4_XE g32/g128 and W8_XE g32/g128)
  if (a_group_size != 0u) {
    const uint32_t gsh = gs_to_shift(gs);
    if (W.dtype == ArcjetDType::W4_XE) {
      const char* kname = use_bn128 ? "gemm_w4_grp_i8_xmx_bn128" : "gemm_w4_grp_i8_xmx_bn64";
      auto kres = exec.modules->get_kernel(kXmxModule, kname);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      const uint32_t hz = W.has_zero_point ? 1u : 0u;
      const float* sum_arg = A_sum_grp_dev ? A_sum_grp_dev : A_scale_dev;
      uint32_t arg = 0;
      auto r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, A_i8_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, A_scale_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, sum_arg); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, C_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, gsh); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, hz); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, alpha); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, beta); if (!r.ok()) return r;
      return detail::launch_1d(exec, kern, gx_m, use_bn128 ? 64u : 32u, gy_n, 1u);
    }
    auto kres = exec.modules->get_kernel(kXmxModule, "gemm_w8_grp_i8_xmx_bn64");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    auto r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_i8_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_scale_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, C_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, gsh); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, alpha); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, beta); if (!r.ok()) return r;
    return detail::launch_1d(exec, kern, gx_m, 32u, (W.rows + 63u) / 64u, 1u);
  }

  // Per-row INT8 XMX path (zero redundant prep_a launch!)
  auto ws_res = get_or_init_workspace(exec);
  if (!ws_res.ok()) return Result<void>::Err(ws_res.error(), ws_res.message());
  GemmWorkspace* ws = ws_res.value();

  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  const bool splitk_supported = (W.dtype == ArcjetDType::W8_XE ||
                                 W.dtype == ArcjetDType::Q8_0_XE ||
                                 W.dtype == ArcjetDType::W4_XE);
  const bool use_split_k = splitk_supported && (M >= 64u && W.rows <= 512u && K_pad >= 2048u &&
                                                (K_pad / tile_k) >= 8u);
  if (use_split_k) {
    constexpr uint32_t kSplitK = 4u;
    const uint32_t count = M * W.rows;
    auto r = ws->ensure_buf(ws->splitk_partial, ws->splitk_partial_bytes,
                            static_cast<size_t>(kSplitK) * count * sizeof(float));
    if (!r.ok()) return r;
    const uint32_t gy_64 = (W.rows + 63u) / 64u;
    if (W.dtype == ArcjetDType::W4_XE) {
      const bool use_v2 = t35_prefill_v2_enabled();
      auto kres = exec.modules->get_kernel(
          kXmxModule, use_v2 ? "gemm_w4_sym_splitk_bm64_bn64" : "gemm_w4_sym_splitk_bn64");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, A_i8_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, A_scale_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->splitk_partial); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, gs_to_shift(gs)); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, kSplitK); if (!r.ok()) return r;
      const uint32_t sk_gx = use_v2 ? ((M + 63u) / 64u) : gx_m;
      const uint32_t sk_wg = use_v2 ? 64u : 32u;
      r = launch_3d(internal_exec, kern, sk_gx, sk_wg, gy_64, kSplitK);
      if (!r.ok()) return r;
    } else {
      const char* kname = (gs == 128u) ? "gemm_w8_g128_splitk_bn64" : "gemm_w8_g32_splitk_bn64";
      auto kres = exec.modules->get_kernel(kXmxModule, kname);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, A_i8_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, A_scale_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->splitk_partial); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, kSplitK); if (!r.ok()) return r;
      r = launch_3d(internal_exec, kern, gx_m, 32u, gy_64, kSplitK);
      if (!r.ok()) return r;
    }
    return launch_splitk_reduce(exec, ws->splitk_partial, C_dev, count, kSplitK, alpha, beta);
  }

  if (W.dtype == ArcjetDType::W4_XE) {
    if (gs == 128u && use_bn128) {
      auto kres = exec.modules->get_kernel(kXmxModule, "gemm_w4_sym_g128_i8_xmx_bn128");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      auto r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, A_i8_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, A_scale_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, C_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, alpha); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, beta); if (!r.ok()) return r;
      return detail::launch_1d(exec, kern, gx_m, 64u, gy_n, 1u);
    }
    const bool use_bm64 = use_bn128 && t35_prefill_v2_enabled();
    const char* kname = use_bm64
                            ? "gemm_w4_sym_i8_xmx_bm64_bn128"
                            : (use_bn128 ? "gemm_w4_sym_i8_xmx_bn128" : "gemm_w4_sym_i8_xmx_bn64");
    auto kres = exec.modules->get_kernel(kXmxModule, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    auto r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_i8_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_scale_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, C_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, gs_to_shift(gs)); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, alpha); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, beta); if (!r.ok()) return r;
    const uint32_t w4_gx = use_bm64 ? ((M + 63u) / 64u) : gx_m;
    const uint32_t w4_wg = use_bm64 ? 64u : 32u;
    return detail::launch_1d(exec, kern, w4_gx, w4_wg, gy_n, 1u);
  }

  if (W.dtype == ArcjetDType::W6_XE || W.dtype == ArcjetDType::W5_XE) {
    return launch_w5_w6_i8_xmx(exec, W, A_i8_dev, A_scale_dev, nullptr, C_dev, M, K_pad, gs,
                               alpha, beta);
  }

  if (W.dtype == ArcjetDType::IQ4_XS_XE) {
    const char* kname = use_bn128 ? "gemm_iq4_xs_i8_xmx_bn128" : "gemm_iq4_xs_i8_xmx_bn64";
    auto kres = exec.modules->get_kernel(kXmxModule, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    auto r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_i8_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_scale_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, C_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, alpha); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, beta); if (!r.ok()) return r;
    return detail::launch_1d(exec, kern, gx_m, use_bn128 ? 64u : 32u, gy_n, 1u);
  }

  const char* kname = (gs == 128u) ? "gemm_w8_g128_xmx_bn64"
                                   : (use_bn128 ? "gemm_w8_g32_xmx_bn128" : "gemm_w8_g32_xmx_bn64");
  const uint32_t eff_gy_n = (gs == 128u) ? ((W.rows + 63u) / 64u) : gy_n;
  auto kres = exec.modules->get_kernel(kXmxModule, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();
  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_scale_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, C_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, alpha); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, beta); if (!r.ok()) return r;
  return detail::launch_1d(exec, kern, gx_m, 32u, eff_gy_n, 1u);
#endif
}

Result<void> matmul_shared_a_i8_f32(const XeExecContext& exec,
                                    const float* A_dev,
                                    const QuantMatrixView* Ws,
                                    float* const* C_devs,
                                    uint32_t count,
                                    uint32_t M,
                                    bool use_fwht32,
                                    uint32_t a_group_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)A_dev; (void)Ws; (void)C_devs; (void)count; (void)M; (void)use_fwht32;
  (void)a_group_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !exec.ctx || !A_dev || !Ws || !C_devs || count == 0u || count > 6u ||
      M == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "gemm::matmul_shared_a_i8_f32: invalid arguments");
  }
  if (!matmul_shared_a_i8_supported(Ws, count, use_fwht32, a_group_size)) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        use_fwht32 ? "gemm::matmul_shared_a_i8_f32: use_fwht32 requires W4_XE weights for all projections"
                   : "gemm::matmul_shared_a_i8_f32: incompatible matrix in group");
  }
  const uint32_t K = Ws[0].cols;
  uint32_t max_tile_k = (a_group_size != 0u) ? a_group_size : 32u;
  bool any_zp = false;
  bool any_w56_zp = false;
  for (uint32_t i = 0u; i < count; ++i) {
    if (!C_devs[i]) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "gemm::matmul_shared_a_i8_f32: null output pointer");
    }
    max_tile_k = std::max(max_tile_k, tile_k_for_dtype(Ws[i].dtype, effective_gs(Ws[i])));
    any_zp = any_zp || Ws[i].has_zero_point;
    if ((Ws[i].dtype == ArcjetDType::W6_XE || Ws[i].dtype == ArcjetDType::W5_XE) &&
        Ws[i].has_zero_point) {
      any_w56_zp = true;
    }
  }
  // Keep M < 8 (e.g. MTP verify) bit-identical with matmul_f32's naive path for W5/W6 ZP groups.
  if (any_w56_zp && M < 8u) {
    XeExecContext internal_exec = exec;
    internal_exec.auto_barrier = true;
    for (uint32_t i = 0u; i < count; ++i) {
      const bool last = (i + 1u == count);
      auto r = matmul_f32(last ? exec : internal_exec, Ws[i], A_dev, C_devs[i], M, 1.0f, 0.0f);
      if (!r.ok()) return r;
    }
    return Result<void>::Ok();
  }
  const uint32_t K_pad = align_up_u32(K, max_tile_k);

  auto ws_res = get_or_init_workspace(exec);
  if (!ws_res.ok()) return Result<void>::Err(ws_res.error(), ws_res.message());
  GemmWorkspace* ws = ws_res.value();

  auto r = ws->ensure_buf(ws->a_buf, ws->a_buf_bytes, static_cast<size_t>(M) * K_pad);
  if (!r.ok()) return r;

  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  if (a_group_size != 0u) {
    const uint32_t num_kg = K_pad / a_group_size;
    const size_t grp_bytes = static_cast<size_t>(M) * num_kg * sizeof(float);
    r = ws->ensure_buf(ws->a_scale, ws->a_scale_bytes, grp_bytes);
    if (!r.ok()) return r;
    if (any_zp) {
      r = ws->ensure_buf(ws->a_sum, ws->a_sum_bytes, grp_bytes);
      if (!r.ok()) return r;
    }
    r = prep_a_i8_group(internal_exec, A_dev, static_cast<int8_t*>(ws->a_buf),
                        static_cast<float*>(ws->a_scale),
                        any_zp ? static_cast<float*>(ws->a_sum) : nullptr,
                        M, K, K_pad, a_group_size, use_fwht32);
    if (!r.ok()) return r;
  } else if (any_w56_zp) {
    const uint32_t K32 = K_pad >> 5;
    r = ws->ensure_buf(ws->a_scale, ws->a_scale_bytes, static_cast<size_t>(M) * sizeof(float));
    if (!r.ok()) return r;
    r = ws->ensure_buf(ws->a_sum, ws->a_sum_bytes,
                       static_cast<size_t>(M) * K32 * sizeof(int32_t));
    if (!r.ok()) return r;
    r = launch_prep_a_i8_row_sum(internal_exec, A_dev, ws->a_buf, ws->a_scale, ws->a_sum, M, K,
                                 K_pad);
    if (!r.ok()) return r;
  } else {
    r = ws->ensure_buf(ws->a_scale, ws->a_scale_bytes, static_cast<size_t>(M) * sizeof(float));
    if (!r.ok()) return r;
    r = prep_a_i8_row(internal_exec, A_dev, static_cast<int8_t*>(ws->a_buf),
                      static_cast<float*>(ws->a_scale), M, K, K_pad, use_fwht32);
    if (!r.ok()) return r;
  }

  for (uint32_t i = 0u; i < count; ++i) {
    const bool last = (i + 1u == count);
    if (a_group_size == 0u &&
        (Ws[i].dtype == ArcjetDType::W6_XE || Ws[i].dtype == ArcjetDType::W5_XE)) {
      r = launch_w5_w6_i8_xmx(last ? exec : internal_exec, Ws[i], ws->a_buf, ws->a_scale,
                              Ws[i].has_zero_point ? ws->a_sum : nullptr, C_devs[i], M, K_pad,
                              effective_gs(Ws[i]), 1.0f, 0.0f);
    } else {
      r = matmul_i8_in(last ? exec : internal_exec, Ws[i], static_cast<const int8_t*>(ws->a_buf),
                       static_cast<const float*>(ws->a_scale), C_devs[i], M, K_pad, 1.0f, 0.0f,
                       (a_group_size != 0u && any_zp) ? static_cast<const float*>(ws->a_sum)
                                                      : nullptr,
                       a_group_size);
    }
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

Result<void> prep_a_f16(const XeExecContext& exec,
                        const float* A_dev,
                        uint16_t* A_f16_dev,
                        uint32_t M,
                        uint32_t K,
                        uint32_t K_pad) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)A_dev; (void)A_f16_dev; (void)M; (void)K; (void)K_pad;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !exec.ctx || !A_dev || !A_f16_dev || M == 0u || K == 0u || K_pad < K ||
      (K_pad & 3u) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "gemm::prep_a_f16: invalid arguments");
  }
  return launch_prep_a_f16(exec, A_dev, A_f16_dev, M, K, K_pad);
#endif
}

Result<void> matmul_f16_in(const XeExecContext& exec,
                           const QuantMatrixView& W,
                           const uint16_t* A_f16_dev,
                           float* C_dev,
                           uint32_t M,
                           uint32_t K_pad,
                           float alpha,
                           float beta) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)A_f16_dev; (void)C_dev; (void)M; (void)K_pad; (void)alpha; (void)beta;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !exec.ctx || !W.data || !A_f16_dev || !C_dev || M == 0u || W.rows == 0u ||
      W.cols == 0u || K_pad < W.cols) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "gemm::matmul_f16_in: invalid arguments");
  }
  if (!supports_w4a16_path(W)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "gemm::matmul_f16_in: requires W4_XE/W8_XE/Q8_0_XE(g32/g128) or FP16_XE");
  }
  const uint32_t gs = effective_gs(W);
  const uint32_t tile_k = tile_k_for_dtype(W.dtype, gs);
  if ((K_pad % tile_k) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "gemm::matmul_f16_in: K_pad must be a multiple of tile_k");
  }

  auto ws_res = get_or_init_workspace(exec);
  if (!ws_res.ok()) return Result<void>::Err(ws_res.error(), ws_res.message());
  GemmWorkspace* ws = ws_res.value();

  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  // 1. 128-GRF High-Occupancy Small-M Split-K for M in [8, 32]
  // Cap split_k so M * N * split_k * sizeof(float) never exceeds the 32 MiB pre-allocated
  // splitk_partial buffer mid-recording (CODING_STANDARDS §1.5 & §2.2).
  const size_t slice_bytes = static_cast<size_t>(M) * W.rows * sizeof(float);
  if (M >= 8u && M <= 32u && small_m_splitk_enabled() &&
      slice_bytes > 0u && slice_bytes <= ws->splitk_partial_bytes) {
    const uint32_t gx_m = (M + 15u) / 16u;
    const uint32_t gy_n = (W.rows + 31u) / 32u;
    const uint32_t base_wgs = gx_m * gy_n;
    const uint32_t k_blocks = (W.dtype == ArcjetDType::FP16_XE) ? (K_pad >> 4) : (K_pad >> 5);
    const uint32_t max_sk_by_buf = static_cast<uint32_t>(ws->splitk_partial_bytes / slice_bytes);
    uint32_t split_k = (base_wgs < 64u) ? ((64u + base_wgs - 1u) / base_wgs) : 1u;
    split_k = std::min<uint32_t>(
        split_k,
        std::min<uint32_t>(max_sk_by_buf, std::min<uint32_t>(16u, std::max<uint32_t>(1u, k_blocks))));
    const uint32_t count = M * W.rows;
    auto r = ws->ensure_buf(ws->splitk_partial, ws->splitk_partial_bytes,
                            static_cast<size_t>(split_k) * slice_bytes);
    if (!r.ok()) return r;

    const char* kname = (W.dtype == ArcjetDType::FP16_XE)
                            ? "gemm_small_m_fp16_splitk_bn32"
                            : ((W.dtype == ArcjetDType::W4_XE) ? "gemm_small_m_w4a16_splitk_bn32"
                                                               : "gemm_small_m_w8a16_splitk_bn32");
    auto kres = exec.modules->get_kernel(kSmallMModule, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_f16_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->splitk_partial); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
    if (W.dtype != ArcjetDType::FP16_XE) {
      r = detail::set_arg(kern, arg++, gs); if (!r.ok()) return r;
      if (W.dtype == ArcjetDType::W4_XE) {
        const uint32_t hz = W.has_zero_point ? 1u : 0u;
        r = detail::set_arg(kern, arg++, hz); if (!r.ok()) return r;
      }
    }
    r = detail::set_arg(kern, arg++, split_k); if (!r.ok()) return r;
    r = launch_3d(internal_exec, kern, gx_m, 32u, gy_n, split_k);
    if (!r.ok()) return r;
    return launch_small_m_splitk_reduce(exec, ws->splitk_partial, C_dev, count, split_k, alpha, beta);
  }

  // 2. Tall-K / Narrow-N Split-K (FP16 Router N=256, HC down N=260, DN_ba N=64)
  const uint32_t max_sk_tall =
      (slice_bytes > 0u && slice_bytes <= ws->splitk_partial_bytes)
          ? static_cast<uint32_t>(ws->splitk_partial_bytes / slice_bytes)
          : 0u;
  const uint32_t tall_split_k = std::min<uint32_t>(4u, max_sk_tall);
  if (M >= 32u && W.rows <= 512u && K_pad >= 1024u && (K_pad / tile_k) >= 8u &&
      tall_split_k >= 2u) {
    const uint32_t count = M * W.rows;
    auto r = ws->ensure_buf(ws->splitk_partial, ws->splitk_partial_bytes,
                            static_cast<size_t>(tall_split_k) * slice_bytes);
    if (!r.ok()) return r;
    const char* kname = (W.dtype == ArcjetDType::FP16_XE)
                            ? "gemm_fp16_xe_splitk_bn64"
                            : ((W.dtype == ArcjetDType::W4_XE) ? "gemm_w4a16_splitk_bn64"
                                                               : "gemm_w8a16_splitk_bn64");
    auto kres = exec.modules->get_kernel(kXmxModule, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_f16_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->splitk_partial); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
    if (W.dtype != ArcjetDType::FP16_XE) {
      r = detail::set_arg(kern, arg++, gs); if (!r.ok()) return r;
      if (W.dtype == ArcjetDType::W4_XE) {
        const uint32_t hz = W.has_zero_point ? 1u : 0u;
        r = detail::set_arg(kern, arg++, hz); if (!r.ok()) return r;
      }
    }
    r = detail::set_arg(kern, arg++, tall_split_k); if (!r.ok()) return r;
    r = launch_3d(internal_exec, kern, (M + 31u) / 32u, 32u, (W.rows + 63u) / 64u, tall_split_k);
    if (!r.ok()) return r;
    return launch_splitk_reduce(exec, ws->splitk_partial, C_dev, count, tall_split_k, alpha, beta);
  }

  // 3. Swizzled High-Utilization W4A16 / W8A16 / FP16_XE XMX
  if (W.dtype == ArcjetDType::FP16_XE) {
    const bool use_bn128 = (M >= 256u && W.rows >= 512u);
    const char* kname = use_bn128 ? "gemm_fp16_xe_xmx_bn128" : "gemm_fp16_xe_xmx_bn64";
    auto kres = exec.modules->get_kernel(kXmxModule, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    auto r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_f16_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, C_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, alpha); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, beta); if (!r.ok()) return r;
    const uint32_t bn = use_bn128 ? 128u : 64u;
    return detail::launch_1d(exec, kern, (M + 31u) / 32u, 32u, (W.rows + bn - 1u) / bn, 1u);
  }

  const bool is_w4 = (W.dtype == ArcjetDType::W4_XE);
  const bool use_bm128 = (M >= 128u && W.rows >= 128u);
  const bool use_bm64 = (!use_bm128 && M >= 64u && W.rows >= 128u);
  const uint32_t bm = use_bm128 ? 128u : (use_bm64 ? 64u : 32u);
  const uint32_t bn = (use_bm128 || use_bm64) ? 128u : 64u;
  const uint32_t wg = use_bm128 ? 128u : (use_bm64 ? 64u : 32u);
  const char* kname = is_w4
                          ? (use_bm128 ? "gemm_w4a16_xmx_bm128_bn128"
                                       : (use_bm64 ? "gemm_w4a16_xmx_bm64_bn128"
                                                   : "gemm_w4a16_xmx_bm32_bn64"))
                          : (use_bm128 ? "gemm_w8a16_xmx_bm128_bn128"
                                       : (use_bm64 ? "gemm_w8a16_xmx_bm64_bn128"
                                                   : "gemm_w8a16_xmx_bm32_bn64"));
  auto kres = exec.modules->get_kernel(kXmxModule, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();
  uint32_t arg = 0;
  auto r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, A_f16_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, C_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, gs); if (!r.ok()) return r;
  if (is_w4) {
    const uint32_t hz = W.has_zero_point ? 1u : 0u;
    r = detail::set_arg(kern, arg++, hz); if (!r.ok()) return r;
  }
  r = detail::set_arg(kern, arg++, alpha); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, beta); if (!r.ok()) return r;
  return detail::launch_1d(exec, kern, (M + bm - 1u) / bm, wg, (W.rows + bn - 1u) / bn, 1u);
#endif
}

Result<void> matmul_f32(const XeExecContext& exec,
                        const QuantMatrixView& W,
                        const float* A_dev,
                        float* C_dev,
                        uint32_t M,
                        float alpha,
                        float beta) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W; (void)A_dev; (void)C_dev; (void)M; (void)alpha; (void)beta;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !exec.ctx || !W.data || !A_dev || !C_dev || M == 0 || W.rows == 0 ||
      W.cols == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "gemm: invalid arguments");
  }
  if (M == 1u) {
    return gemv::matvec_f32(exec, W, A_dev, C_dev, alpha, beta);
  }
  if (M < 8u) {
    return launch_naive_gemm(exec, W, A_dev, C_dev, M, alpha, beta);
  }
  if (W.dtype == ArcjetDType::FP32) {
    auto kres = exec.modules->get_kernel(kXmxModule, "gemm_fp32_tiled");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    auto r = detail::set_arg(kern, arg++, W.data);
    if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, C_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, M);
    if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W.rows);
    if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W.cols);
    if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, alpha);
    if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, beta);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, kern, (M + 63u) / 64u, 64u, (W.rows + 63u) / 64u, 1u);
  }

  if (!valid_w5_w6_gs(W)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "gemm: W6_XE/W5_XE group_size must be 32 or 64");
  }
  if (W.dtype == ArcjetDType::W4_XE && W.scale_word_zp) {
    return launch_naive_gemm(exec, W, A_dev, C_dev, M, alpha, beta);
  }

  auto ws_res = get_or_init_workspace(exec);
  if (!ws_res.ok()) return Result<void>::Err(ws_res.error(), ws_res.message());
  GemmWorkspace* ws = ws_res.value();

  const uint32_t gs = effective_gs(W);
  const uint32_t tile_k = tile_k_for_dtype(W.dtype, gs);
  const uint32_t K_pad = align_up_u32(W.cols, tile_k);

  // Tile specialization: only use BN=128 when both M >= 256 and N >= 512 (avoid wasting narrow N!)
  const bool use_bn128 = (M >= 256u && W.rows >= 512u);
  const uint32_t bn = use_bn128 ? 128u : 64u;
  const uint32_t gx_m = (M + 31u) / 32u;
  const uint32_t gy_n = (W.rows + bn - 1u) / bn;

  // Force barriers between internal dependent sub-kernel launches; honor exec.auto_barrier on final launch.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  // 128-GRF direct FP32 -> FP16_XE XMX (e.g. MoE router during prompt reading), skipping
  // `prep_a_f32_to_f16`. Checked before `use_v14_w4a16` so M == 32 and ARCJET_PREFILL_W4A16=1
  // take the single-launch path.
  if (gemm_fp16_slm_a_selected(exec.prompt_read, W, M, K_pad, beta)) {
    static const bool logged_fp16_slm_a = [] {
      std::fprintf(stderr, "[arcjet] prompt dense FP16 products: gemm_fp16_xe_slm_a\n");
      return true;
    }();
    (void)logged_fp16_slm_a;
    auto kx = exec.modules->get_kernel(kSlmAModule, "gemm_fp16_xe_slm_a");
    if (!kx.ok()) return Result<void>::Err(kx.error(), kx.message());
    ze_kernel_handle_t kern = kx.value();
    uint32_t arg = 0;
    auto r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, A_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, C_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, alpha); if (!r.ok()) return r;
    return detail::launch_1d(exec, kern, (M + 31u) / 32u, 128u, (W.rows + 255u) / 256u, 1u);
  }

  // v1.4 T49: Route W4_XE / W8_XE / Q8_0_XE / FP16_XE through swizzled W4A16/W8A16 XMX
  // (or 128-GRF Small-M Split-K for M in [8, 32]) when ARCJET_PREFILL_W4A16=1!
  const bool use_v14_w4a16 =
      supports_w4a16_path(W) &&
      (prefill_w4a16_enabled() || (M <= 32u && small_m_splitk_enabled()));
  if (use_v14_w4a16) {
    const size_t a_f16_bytes = static_cast<size_t>(M) * K_pad * sizeof(uint16_t);
    auto r = ws->ensure_buf(ws->a_buf, ws->a_buf_bytes, a_f16_bytes);
    if (!r.ok()) return r;
    r = launch_prep_a_f16(internal_exec, A_dev, ws->a_buf, M, W.cols, K_pad);
    if (!r.ok()) return r;
    return matmul_f16_in(exec, W, static_cast<const uint16_t*>(ws->a_buf), C_dev, M, K_pad, alpha,
                         beta);
  }

  // 1a. Native per-group INT8 XMX (dpas.8x8x32) for asymmetric W4_XE (has_zp=1, AutoRound g32/g128)
  if (W.dtype == ArcjetDType::W4_XE && W.has_zero_point && prefill_i8_group_enabled() &&
      (gs == 32u || gs == 128u)) {
    const uint32_t num_kg = K_pad / gs;
    const size_t a_i8_bytes = static_cast<size_t>(M) * K_pad * sizeof(int8_t);
    const size_t grp_bytes = static_cast<size_t>(M) * num_kg * sizeof(float);
    auto r = ws->ensure_buf(ws->a_buf, ws->a_buf_bytes, a_i8_bytes);
    if (!r.ok()) return r;
    r = ws->ensure_buf(ws->a_scale, ws->a_scale_bytes, grp_bytes);
    if (!r.ok()) return r;
    r = ws->ensure_buf(ws->a_sum, ws->a_sum_bytes, grp_bytes);
    if (!r.ok()) return r;
    r = launch_prep_a_i8_group(internal_exec, A_dev, ws->a_buf, ws->a_scale, ws->a_sum, M, W.cols,
                               K_pad, gs, /*use_fwht32=*/false);
    if (!r.ok()) return r;
    return matmul_i8_in(exec, W, static_cast<const int8_t*>(ws->a_buf),
                        static_cast<const float*>(ws->a_scale), C_dev, M, K_pad, alpha, beta,
                        static_cast<const float*>(ws->a_sum), gs);
  }

  // 1b. Native INT8 XMX (dpas.8x8x32) for W8_XE, Q8_0_XE, W6_XE, W5_XE, symmetric W4_XE, and IQ4_XS_XE
  if (uses_i8_xmx(W)) {
    const size_t a_i8_bytes = static_cast<size_t>(M) * K_pad * sizeof(int8_t);
    const size_t a_sc_bytes = static_cast<size_t>(M) * sizeof(float);
    auto r = ws->ensure_buf(ws->a_buf, ws->a_buf_bytes, a_i8_bytes);
    if (!r.ok()) return r;
    r = ws->ensure_buf(ws->a_scale, ws->a_scale_bytes, a_sc_bytes);
    if (!r.ok()) return r;

    if (W.dtype == ArcjetDType::W6_XE || W.dtype == ArcjetDType::W5_XE) {
      if (W.has_zero_point) {
        const uint32_t K32 = K_pad >> 5;
        r = ws->ensure_buf(ws->a_sum, ws->a_sum_bytes,
                           static_cast<size_t>(M) * K32 * sizeof(int32_t));
        if (!r.ok()) return r;
        r = launch_prep_a_i8_row_sum(internal_exec, A_dev, ws->a_buf, ws->a_scale, ws->a_sum, M,
                                     W.cols, K_pad);
        if (!r.ok()) return r;
        return launch_w5_w6_i8_xmx(exec, W, ws->a_buf, ws->a_scale, ws->a_sum, C_dev, M, K_pad,
                                   gs, alpha, beta);
      }
      r = launch_prep_a_i8(internal_exec, A_dev, ws->a_buf, ws->a_scale, M, W.cols, K_pad);
      if (!r.ok()) return r;
      return launch_w5_w6_i8_xmx(exec, W, ws->a_buf, ws->a_scale, nullptr, C_dev, M, K_pad,
                                 gs, alpha, beta);
    }

    r = launch_prep_a_i8(internal_exec, A_dev, ws->a_buf, ws->a_scale, M, W.cols, K_pad);
    if (!r.ok()) return r;
    return matmul_i8_in(exec, W, static_cast<const int8_t*>(ws->a_buf),
                        static_cast<const float*>(ws->a_scale), C_dev, M, K_pad, alpha, beta,
                        nullptr, 0u);
  }

  // 2. FP16 XMX (dpas.8x8x16) for FP16_XE + Fused Register Dequant (W4(zp)/Q4_K/Q5_K/Q6_K)
  const size_t a_f16_bytes = static_cast<size_t>(M) * K_pad * sizeof(uint16_t);
  auto r = ws->ensure_buf(ws->a_buf, ws->a_buf_bytes, a_f16_bytes);
  if (!r.ok()) return r;
  r = launch_prep_a_f16(internal_exec, A_dev, ws->a_buf, M, W.cols, K_pad);
  if (!r.ok()) return r;

  if (W.dtype == ArcjetDType::FP16_XE) {
    const char* kname = use_bn128 ? "gemm_fp16_xe_xmx_bn128" : "gemm_fp16_xe_xmx_bn64";
    auto kres = exec.modules->get_kernel(kXmxModule, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();

    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->a_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, C_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, alpha); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, beta); if (!r.ok()) return r;

    return detail::launch_1d(exec, kern, gx_m, 32u, gy_n, 1u);
  }

  const uint32_t fp16_bm = use_bn128 ? 64u : 32u;
  const uint32_t fp16_gx_m = (M + fp16_bm - 1u) / fp16_bm;
  const uint32_t fp16_wg = use_bn128 ? 64u : 32u;

  const char* kname = nullptr;
  switch (W.dtype) {
    case ArcjetDType::W4_XE:
      kname = use_bn128 ? "gemm_w4_xe_xmx_bn128" : "gemm_w4_xe_xmx_bn64";
      break;
    case ArcjetDType::Q4_K_XE:
      kname = use_bn128 ? "gemm_q4_k_xe_xmx_bn128" : "gemm_q4_k_xe_xmx_bn64";
      break;
    case ArcjetDType::Q5_K_XE:
      kname = use_bn128 ? "gemm_q5_k_xe_xmx_bn128" : "gemm_q5_k_xe_xmx_bn64";
      break;
    case ArcjetDType::Q6_K_XE:
      kname = use_bn128 ? "gemm_q6_k_xe_xmx_bn128" : "gemm_q6_k_xe_xmx_bn64";
      break;
    default:
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "gemm: unsupported ArcjetDType");
  }

  auto kres = exec.modules->get_kernel(kXmxModule, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();

  const uint32_t hz = W.has_zero_point ? 1u : 0u;
  uint32_t arg = 0;
  r = detail::set_arg(kern, arg++, W.data); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, ws->a_buf); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, C_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, M); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, W.rows); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, gs); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, hz); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, alpha); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, beta); if (!r.ok()) return r;

  return detail::launch_1d(exec, kern, fp16_gx_m, fp16_wg, gy_n, 1u);
#endif
}

bool t39_moe_persist_enabled() noexcept {
  const char* e = std::getenv("ARCJET_T39_MOE_PERSIST");
  if (e == nullptr || *e == '\0') return false;
  if (gemm_eq_icase(e, "1") || gemm_eq_icase(e, "true") || gemm_eq_icase(e, "on")) return true;
  if (gemm_eq_icase(e, "0") || gemm_eq_icase(e, "false") || gemm_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_T39_MOE_PERSIST='%s', defaulting to 0\n",
                 e);
  }
  return false;
}

Result<void> moe_swiglu_prefill(const XeExecContext& exec,
                                const QuantMatrixView& W_gate_exps,
                                const QuantMatrixView& W_up_exps,
                                const QuantMatrixView& W_down_exps,
                                const uint32_t* expert_ids_dev,
                                const float* expert_weights_dev,
                                uint32_t T,
                                uint32_t top_k,
                                const float* x_dev,
                                float* gate_scratch_dev,
                                float* up_scratch_dev,
                                float* exp_out_scratch_dev,
                                float* y_out_dev) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_gate_exps; (void)W_up_exps; (void)W_down_exps; (void)expert_ids_dev;
  (void)expert_weights_dev; (void)T; (void)top_k; (void)x_dev; (void)gate_scratch_dev;
  (void)up_scratch_dev; (void)exp_out_scratch_dev; (void)y_out_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !exec.ctx || !W_gate_exps.data || !W_up_exps.data || !W_down_exps.data ||
      !expert_ids_dev || !expert_weights_dev || !x_dev || !y_out_dev || T == 0u || top_k == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "moe_swiglu_prefill: invalid arguments");
  }
  if (T == 1u) {
    if (W_down_exps.rotation.enabled()) {
      return Result<void>::Err(
          ErrorCode::UNSUPPORTED,
          "moe_swiglu_prefill: rotated W_down_exps at T==1 must use runner decode path");
    }
    return gemv::moe_swiglu_decode(exec, W_gate_exps, W_up_exps, W_down_exps, expert_ids_dev,
                                   expert_weights_dev, top_k, x_dev, gate_scratch_dev,
                                   up_scratch_dev, exp_out_scratch_dev, y_out_dev);
  }

  // Force barriers between all internal dependent launches; honor exec.auto_barrier only on final launch.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  // Fallback ONLY for FP32 / W6_XE / W5_XE experts or mismatched gate vs up
  if (!valid_w5_w6_gs(W_gate_exps) || !valid_w5_w6_gs(W_up_exps) || !valid_w5_w6_gs(W_down_exps)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "moe: W6_XE/W5_XE group_size must be 32 or 64");
  }
  if (W_gate_exps.dtype == ArcjetDType::FP32 || W_up_exps.dtype == ArcjetDType::FP32 ||
      W_down_exps.dtype == ArcjetDType::FP32 ||
      W_gate_exps.dtype == ArcjetDType::W6_XE || W_gate_exps.dtype == ArcjetDType::W5_XE ||
      W_down_exps.dtype == ArcjetDType::W6_XE || W_down_exps.dtype == ArcjetDType::W5_XE ||
      W_up_exps.dtype != W_gate_exps.dtype ||
      quant_w4_zp_mode(W_up_exps) != quant_w4_zp_mode(W_gate_exps) ||
      effective_gs(W_up_exps) != effective_gs(W_gate_exps)) {
    auto r = seq::zero_buffer(internal_exec, y_out_dev,
                              static_cast<uint64_t>(T) * W_down_exps.rows * sizeof(float));
    if (!r.ok()) return r;
    for (uint32_t s = 0; s < top_k; ++s) {
      r = launch_moe_slot_naive(internal_exec, W_gate_exps, x_dev, gate_scratch_dev, expert_ids_dev,
                                expert_weights_dev, s, top_k, T, false);
      if (!r.ok()) return r;
      r = launch_moe_slot_naive(internal_exec, W_up_exps, x_dev, up_scratch_dev, expert_ids_dev,
                                expert_weights_dev, s, top_k, T, false);
      if (!r.ok()) return r;
      r = seq::swiglu_mul(internal_exec, gate_scratch_dev, up_scratch_dev, gate_scratch_dev,
                          T * W_gate_exps.rows);
      if (!r.ok()) return r;
      if (W_down_exps.rotation.enabled()) {
        r = seq::fwht_transform_f32(internal_exec, gate_scratch_dev, gate_scratch_dev, T,
                                    W_gate_exps.rows, W_down_exps.rotation);
        if (!r.ok()) return r;
      }
      const XeExecContext& down_ctx = (s + 1u == top_k) ? exec : internal_exec;
      r = launch_moe_slot_naive(down_ctx, W_down_exps, gate_scratch_dev, y_out_dev, expert_ids_dev,
                                expert_weights_dev, s, top_k, T, true);
      if (!r.ok()) return r;
    }
    return Result<void>::Ok();
  }

  auto ws_res = get_or_init_workspace(exec);
  if (!ws_res.ok()) return Result<void>::Err(ws_res.error(), ws_res.message());
  GemmWorkspace* ws = ws_res.value();

  const ArcjetDType gu_dtype = W_gate_exps.dtype;
  const ArcjetDType dn_dtype = W_down_exps.dtype;
  const uint32_t D = W_gate_exps.cols;
  const uint32_t inter = W_gate_exps.rows;
  const uint32_t P = T * top_k;

  const uint32_t gu_gs = effective_gs(W_gate_exps);
  const uint32_t dn_gs = effective_gs(W_down_exps);
  const uint32_t gu_tile_k = tile_k_for_dtype(gu_dtype, gu_gs);
  const uint32_t dn_tile_k = tile_k_for_dtype(dn_dtype, dn_gs);
  const uint32_t D_pad = align_up_u32(D, gu_tile_k);
  const uint32_t inter_pad = align_up_u32(inter, dn_tile_k);

  const bool dn_rot = W_down_exps.rotation.enabled();
  if (dn_rot && (W_down_exps.rotation.kind != RotationKind::FWHT_512 || inter != 512u ||
                 inter_pad != 512u)) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "moe_swiglu_prefill: rotated W_down_exps on XMX path requires FWHT_512 with inter==512");
  }

  // v1.6 T06: Unified BM=32/64 Grouped-MoE Prefill Routing (default min avg_m_e = 24 so BOTH
  // chunk = 896 [avg_m_e = 28] AND chunk = 1024 [avg_m_e = 32] hit BM=32 XMX grouped MoE!).
  const MoePrefillPlan moe_plan = moe_prefill_select_plan(
      W_gate_exps, W_down_exps, T, top_k, prefill_w4a16_enabled(), prefill_i8_group_enabled(),
      moe_xmx_min_avg_m_e());
  const bool use_v14_moe_w4a16 = moe_plan.use_w4a16;
  if (use_v14_moe_w4a16) {
    const uint32_t tile_m = moe_plan.tile_m;
    const uint32_t max_tiles = std::min<uint32_t>(P, (P + tile_m - 1u) / tile_m + 256u);
    auto r = ws->ensure_buf(ws->tile_desc, ws->tile_desc_bytes,
                            static_cast<size_t>(max_tiles) * 4u * sizeof(uint32_t));
    if (!r.ok()) return r;
    r = ws->ensure_buf(ws->sorted_token_ids, ws->sorted_token_bytes, P * sizeof(uint32_t));
    if (!r.ok()) return r;
    r = ws->ensure_buf(ws->inv_pos, ws->inv_pos_bytes, P * sizeof(uint32_t));
    if (!r.ok()) return r;
    r = ws->ensure_buf(ws->moe_x_buf, ws->moe_x_bytes,
                       static_cast<size_t>(T) * D_pad * sizeof(uint16_t));
    if (!r.ok()) return r;
    r = ws->ensure_buf(ws->moe_mid_buf, ws->moe_mid_bytes,
                       static_cast<size_t>(P) * inter_pad * sizeof(uint16_t));
    if (!r.ok()) return r;
    r = ws->ensure_buf(ws->moe_out_buf, ws->moe_out_bytes,
                       static_cast<size_t>(P) * D * sizeof(uint16_t));
    if (!r.ok()) return r;

    {
      auto kres = exec.modules->get_kernel(kMoeModule, "moe_sort_histogram_and_tiles");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, expert_ids_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, P); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, tile_m); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->expert_cursors); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, 1u, 256u, 1u, 1u);
      if (!r.ok()) return r;
    }
    {
      auto kres = exec.modules->get_kernel(kMoeModule, "moe_sort_scatter");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, expert_ids_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, P); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, top_k); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->expert_cursors); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->inv_pos); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, (P + 63u) / 64u, 64u, 1u, 1u);
      if (!r.ok()) return r;
    }
    r = launch_prep_a_f16(internal_exec, x_dev, ws->moe_x_buf, T, D, D_pad);
    if (!r.ok()) return r;

    const uint32_t wg_sz = (tile_m == 64u) ? 256u : 128u;
    const uint32_t gu_hz = quant_w4_zp_mode(W_gate_exps);
    const uint32_t dn_hz = quant_w4_zp_mode(W_down_exps);
    {
      auto kres = exec.modules->get_kernel(
          kMoeW4A16Module, (tile_m == 64u) ? "moe_gu_w4a16_m64" : "moe_gu_w4a16_m32");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, W_gate_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_x_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, gu_gs); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, gu_hz); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, (inter_pad + 63u) / 64u, wg_sz, max_tiles, 1u);
      if (!r.ok()) return r;
    }
    if (dn_rot) {
      r = seq::fwht512_f16_in_f32(internal_exec, static_cast<const uint16_t*>(ws->moe_mid_buf),
                                  static_cast<uint16_t*>(ws->moe_mid_buf), P,
                                  W_down_exps.rotation.seed_id,
                                  W_down_exps.rotation.signs_online);
      if (!r.ok()) return r;
    }
    {
      auto kres = exec.modules->get_kernel(
          kMoeW4A16Module, (tile_m == 64u) ? "moe_dn_w4a16_m64" : "moe_dn_w4a16_m32");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, W_down_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_down_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, dn_gs); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, dn_hz); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, (D + 127u) / 128u, wg_sz, max_tiles, 1u);
      if (!r.ok()) return r;
    }
    if ((D & 3u) == 0u) {
      auto kres = exec.modules->get_kernel(kMoeModule, "moe_weighted_reduce_f16_vec4");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      const uint32_t D4 = D >> 2;
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->inv_pos); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, expert_weights_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, y_out_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, top_k); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D4); if (!r.ok()) return r;
      return detail::launch_1d(exec, kern, (D4 + 63u) / 64u, 64u, T, 1u);
    }
    auto kres = exec.modules->get_kernel(kMoeModule, "moe_weighted_reduce_f16");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->inv_pos); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, expert_weights_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, y_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, top_k); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
    return detail::launch_1d(exec, kern, (D + 63u) / 64u, 64u, T, 1u);
  }

  // v1.6 T06 / v1.8: Native per-group INT8 XMX MoE path for asymmetric W4_XE (has_zp=1) across ALL
  // T >= 2 (including pp512 T=512 and TreeWY B=6..16 where avg_m_e < 24!), avoiding the slow
  // unfused 256-GRF FP16-dequant moe_gu_w4_zp_m16 fallback while leaving moe_prefill_select_plan
  // contract unchanged.
  const bool w4_zp_i8_ok =
      !dn_rot && !use_v14_moe_w4a16 && prefill_i8_group_enabled() &&
      gu_dtype == ArcjetDType::W4_XE && dn_dtype == ArcjetDType::W4_XE &&
      (gu_gs == 32u || gu_gs == 128u) && (dn_gs == 32u || dn_gs == 128u) && inter_pad <= 512u &&
      (quant_w4_any_zp(W_gate_exps) || quant_w4_any_zp(W_down_exps));
  if (!dn_rot && ((moe_plan.use_i8_m32 && moe_plan.use_i8_zp) || w4_zp_i8_ok)) {
    auto r = ws->ensure_buf(ws->moe_x_buf, ws->moe_x_bytes, static_cast<size_t>(T) * D_pad);
    if (!r.ok()) return r;
    if (quant_w4_any_zp(W_gate_exps)) {
      const uint32_t x_num_kg = D_pad / gu_gs;
      r = ws->ensure_buf(ws->moe_x_scale, ws->moe_x_scale_bytes,
                         static_cast<size_t>(T) * x_num_kg * sizeof(float));
      if (!r.ok()) return r;
      r = ws->ensure_buf(ws->moe_x_sum, ws->moe_x_sum_bytes,
                         static_cast<size_t>(T) * x_num_kg * sizeof(float));
      if (!r.ok()) return r;
      r = launch_prep_a_i8_group(internal_exec, x_dev, ws->moe_x_buf, ws->moe_x_scale,
                                 ws->moe_x_sum, T, D, D_pad, gu_gs, /*use_fwht32=*/false);
      if (!r.ok()) return r;
      return moe_swiglu_prefill_i8_in(
          exec, W_gate_exps, W_up_exps, W_down_exps, expert_ids_dev, expert_weights_dev, T, top_k,
          static_cast<const int8_t*>(ws->moe_x_buf), static_cast<const float*>(ws->moe_x_scale),
          static_cast<const float*>(ws->moe_x_sum), gu_gs, y_out_dev);
    }
    r = ws->ensure_buf(ws->moe_x_scale, ws->moe_x_scale_bytes,
                       static_cast<size_t>(T) * sizeof(float));
    if (!r.ok()) return r;
    r = launch_prep_a_i8(internal_exec, x_dev, ws->moe_x_buf, ws->moe_x_scale, T, D, D_pad);
    if (!r.ok()) return r;
    return moe_swiglu_prefill_i8_in(
        exec, W_gate_exps, W_up_exps, W_down_exps, expert_ids_dev, expert_weights_dev, T, top_k,
        static_cast<const int8_t*>(ws->moe_x_buf), static_cast<const float*>(ws->moe_x_scale),
        nullptr, /*x_group_size=*/0u, y_out_dev);
  }

  const bool gu_i8 = uses_i8_xmx(W_gate_exps);
  const bool dn_i8 = uses_i8_xmx(W_down_exps);
  const bool gu_is_dequant = (gu_dtype == ArcjetDType::IQ4_XS_XE ||
                              gu_dtype == ArcjetDType::Q4_K_XE ||
                              gu_dtype == ArcjetDType::Q5_K_XE ||
                              gu_dtype == ArcjetDType::Q6_K_XE);
  const bool dn_supports_m32 = (dn_dtype == ArcjetDType::IQ4_XS_XE ||
                                dn_dtype == ArcjetDType::Q4_K_XE ||
                                dn_dtype == ArcjetDType::Q5_K_XE ||
                                dn_dtype == ArcjetDType::Q6_K_XE ||
                                ((dn_dtype == ArcjetDType::W8_XE || dn_dtype == ArcjetDType::Q8_0_XE) &&
                                 dn_gs == 32u));
  const bool use_m32 =
      (gu_is_dequant && dn_supports_m32 && moe_plan.avg_m_e >= moe_xmx_min_avg_m_e());
  const bool use_w4_m32 =
      !dn_rot &&
      ((moe_plan.use_i8_m32 && !moe_plan.use_i8_zp) ||
       (t35_prefill_v2_enabled() && (gu_i8 && dn_i8 && inter_pad <= 512u) &&
        gu_dtype == ArcjetDType::W4_XE && dn_dtype == ArcjetDType::W4_XE &&
        (gu_gs == 32u || gu_gs == 128u) && (dn_gs == 32u || dn_gs == 128u)));
  const bool use_w4_persist = !dn_rot && !use_w4_m32 && t39_moe_persist_enabled() && gu_i8 &&
                              dn_i8 && gu_dtype == ArcjetDType::W4_XE &&
                              dn_dtype == ArcjetDType::W4_XE && gu_gs == 32u && dn_gs == 32u &&
                              P >= 256u;
  const bool use_fused_gu_i8 = !dn_rot && !use_w4_persist && (gu_i8 && dn_i8 && inter_pad <= 512u);
  const uint32_t tile_m = use_w4_persist ? 0xFFFFFFFFu : ((use_m32 || use_w4_m32) ? 32u : 16u);
  const uint32_t max_tiles =
      use_w4_persist ? std::min<uint32_t>(256u, P)
                     : std::min<uint32_t>(P, (P + tile_m - 1u) / tile_m + 256u);

  // Ensure persistent USM_Device workspace buffers
  auto r = ws->ensure_buf(ws->tile_desc, ws->tile_desc_bytes,
                          static_cast<size_t>(max_tiles) * 4u * sizeof(uint32_t));
  if (!r.ok()) return r;
  r = ws->ensure_buf(ws->sorted_token_ids, ws->sorted_token_bytes, P * sizeof(uint32_t));
  if (!r.ok()) return r;
  r = ws->ensure_buf(ws->inv_pos, ws->inv_pos_bytes, P * sizeof(uint32_t));
  if (!r.ok()) return r;
  // X is prepared ONCE per token (T rows, NOT P=8*T rows!) -> fits 100% in 8 MiB L2!
  r = ws->ensure_buf(ws->moe_x_buf, ws->moe_x_bytes,
                     static_cast<size_t>(T) * D_pad * (gu_i8 ? sizeof(int8_t) : sizeof(uint16_t)));
  if (!r.ok()) return r;
  if (gu_i8) {
    r = ws->ensure_buf(ws->moe_x_scale, ws->moe_x_scale_bytes, T * sizeof(float));
    if (!r.ok()) return r;
  }
  if (!use_fused_gu_i8) {
    r = ws->ensure_buf(ws->moe_mid_buf, ws->moe_mid_bytes,
                       static_cast<size_t>(P) * inter_pad * sizeof(uint16_t));
    if (!r.ok()) return r;
  }
  if (dn_i8) {
    r = ws->ensure_buf(ws->moe_mid_i8, ws->moe_mid_i8_bytes,
                       static_cast<size_t>(P) * inter_pad * sizeof(int8_t));
    if (!r.ok()) return r;
    r = ws->ensure_buf(ws->moe_mid_scale, ws->moe_mid_scale_bytes, P * sizeof(float));
    if (!r.ok()) return r;
  }
  // Exact IEEE FP32 Out_f32 (zero overflow & full 23-bit mantissa -> 128/128 greedy parity!)
  r = ws->ensure_buf(ws->moe_out_buf, ws->moe_out_bytes,
                     static_cast<size_t>(P) * D * sizeof(float));
  if (!r.ok()) return r;

  // Step 1: 256-bucket GPU histogram + prefix sum + LPT flat adjacent tile partition
  {
    auto kres = exec.modules->get_kernel(kMoeModule, "moe_sort_histogram_and_tiles");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, P); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, tile_m); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->expert_cursors); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, 1u, 256u, 1u, 1u);
    if (!r.ok()) return r;
  }

  // Step 2: Scatter token indices into sorted expert order
  {
    auto kres = exec.modules->get_kernel(kMoeModule, "moe_sort_scatter");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, P); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, top_k); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->expert_cursors); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->inv_pos); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, (P + 63u) / 64u, 64u, 1u, 1u);
    if (!r.ok()) return r;
  }

  // Step 3: Prepare X ONCE for T tokens (eliminates 8x redundant moe_gather_x!)
  if (gu_i8) {
    r = launch_prep_a_i8(internal_exec, x_dev, ws->moe_x_buf, ws->moe_x_scale, T, D, D_pad);
  } else {
    r = launch_prep_a_f16(internal_exec, x_dev, ws->moe_x_buf, T, D, D_pad);
  }
  if (!r.ok()) return r;

  // Step 4: Flat Adjacent Tile-Parallel Gate+Up SwiGLU XMX dpas
  //   - Fast fused path (dn_i8 && inter_pad <= 512): 32-SG BN=512 (gx=1) -> direct Mid_i8!
  //   - Generic path (inter_pad > 512 or !dn_i8): 16-SG BN=256 -> Mid_f16
  if (use_fused_gu_i8) {
    const char* kname = nullptr;
    const char* mod_name = kMoeM16Module;
    uint32_t gu_lsz = 256u;
    if (gu_dtype == ArcjetDType::W8_XE || gu_dtype == ArcjetDType::Q8_0_XE) {
      if (gu_gs == 128u) kname = "moe_gu_w8_g128_fused_i8";
      else if (gu_gs == 32u) kname = "moe_gu_w8_g32_fused_i8";
      else return Result<void>::Err(ErrorCode::UNSUPPORTED, "moe: W8_XE gs must be 32 or 128");
    } else if (gu_dtype == ArcjetDType::W4_XE) {
      if (gu_gs == 128u) {
        if (use_w4_m32) {
          kname = "moe_gu_w4_sym_g128_fused_i8_m32";
          gu_lsz = 512u;
        } else {
          kname = "moe_gu_w4_sym_g128_fused_i8";
        }
      } else if (gu_gs == 32u) {
        if (use_w4_m32) {
          kname = "moe_gu_w4_sym_g32_fused_i8_m32";
          gu_lsz = 512u;
        } else {
          kname = "moe_gu_w4_sym_g32_fused_i8";
        }
      } else {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "moe: W4_XE gs must be 32 or 128");
      }
    } else if (gu_dtype == ArcjetDType::IQ4_XS_XE) {
      kname = use_m32 ? "moe_gu_iq4_xs_fused_m32" : "moe_gu_iq4_xs_fused_i8";
      mod_name = use_m32 ? kMoeModule : kMoeM16Module;
    } else {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "moe: unsupported INT8 fused gate_up dtype");
    }
    auto kres = exec.modules->get_kernel(mod_name, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, W_gate_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_up_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_x_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_x_scale); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_i8); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_scale); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, inter); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D_pad); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, max_tiles, gu_lsz, 1u, 1u);
    if (!r.ok()) return r;
  } else {
    const uint32_t gx_inter =
        use_w4_persist ? ((inter_pad + 31u) / 32u) : ((inter_pad + 255u) / 256u);
    if (gu_i8) {
      const char* kname = nullptr;
      const char* mod_name = kMoeM16Module;
      const uint32_t gu_lsz = use_w4_persist ? 64u : 128u;
      if (gu_dtype == ArcjetDType::W8_XE || gu_dtype == ArcjetDType::Q8_0_XE) {
        if (gu_gs == 128u) kname = "moe_gu_w8_g128_m16";
        else if (gu_gs == 32u) kname = "moe_gu_w8_g32_m16";
        else return Result<void>::Err(ErrorCode::UNSUPPORTED, "moe: W8_XE gs must be 32 or 128");
      } else if (gu_dtype == ArcjetDType::W4_XE) {
        if (gu_gs == 128u) kname = "moe_gu_w4_sym_g128_m16";
        else if (gu_gs == 32u) {
          kname = use_w4_persist ? "moe_gu_w4_sym_g32_persist_m16" : "moe_gu_w4_sym_g32_m16";
        } else {
          return Result<void>::Err(ErrorCode::UNSUPPORTED, "moe: W4_XE gs must be 32 or 128");
        }
      } else if (gu_dtype == ArcjetDType::IQ4_XS_XE) {
        kname = use_m32 ? "moe_gu_iq4_xs_m32" : "moe_gu_iq4_xs_m16";
        mod_name = use_m32 ? kMoeModule : kMoeM16Module;
      } else {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "moe: unsupported INT8 gate_up dtype");
      }
      auto kres = exec.modules->get_kernel(mod_name, kname);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, W_gate_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_x_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_x_scale); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D_pad); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, gx_inter, gu_lsz, max_tiles, 1u);
      if (!r.ok()) return r;
    } else if (gu_dtype == ArcjetDType::FP16_XE) {
      auto kres = exec.modules->get_kernel(kMoeM16Module, "moe_gu_fp16_m16");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, W_gate_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_x_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D_pad); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, gx_inter, 128u, max_tiles, 1u);
      if (!r.ok()) return r;
    } else {
      const char* kname = nullptr;
      switch (gu_dtype) {
        case ArcjetDType::W4_XE:   kname = "moe_gu_w4_zp_m16"; break;
        case ArcjetDType::Q4_K_XE: kname = use_m32 ? "moe_gu_q4_k_m32" : "moe_gu_q4_k_m16"; break;
        case ArcjetDType::Q5_K_XE: kname = use_m32 ? "moe_gu_q5_k_m32" : "moe_gu_q5_k_m16"; break;
        case ArcjetDType::Q6_K_XE: kname = use_m32 ? "moe_gu_q6_k_m32" : "moe_gu_q6_k_m16"; break;
        default:
          return Result<void>::Err(ErrorCode::UNSUPPORTED, "moe: unsupported FP16 gate_up dtype");
      }
      const uint32_t gu_zp_tag =
          (gu_dtype == ArcjetDType::W4_XE)
              ? ((quant_w4_zp_mode(W_gate_exps) == 0u ? 3u : quant_w4_zp_mode(W_gate_exps)) << 8)
              : 0u;
      const uint32_t gsh = gs_to_shift(gu_gs) | gu_zp_tag;
      auto kres = exec.modules->get_kernel(kMoeModule, kname);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, W_gate_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_x_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, gsh); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, gx_inter, 128u, max_tiles, 1u);
      if (!r.ok()) return r;
    }

    // Step 4a-rot: Batched O(1)-launch 512-pt FWHT in FP32 SLM on ws->moe_mid_buf [P, 512] FP16
    if (dn_rot) {
      r = seq::fwht512_f16_in_f32(internal_exec, static_cast<const uint16_t*>(ws->moe_mid_buf),
                                  static_cast<uint16_t*>(ws->moe_mid_buf), P,
                                  W_down_exps.rotation.seed_id,
                                  W_down_exps.rotation.signs_online);
      if (!r.ok()) return r;
    }

    // Step 4b: L2-resident Mid_f16 -> Mid_i8 fallback (ONLY when non-fused && dn_i8!)
    if (dn_i8) {
      auto kres = exec.modules->get_kernel(kMoeModule, "moe_prep_mid_f16_to_i8");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, ws->moe_mid_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_i8); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_scale); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, P); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
      const uint32_t prep_lsz = (inter_pad <= 512u) ? 32u : 64u;
      r = detail::launch_1d(internal_exec, kern, P, prep_lsz, 1u, 1u);
      if (!r.ok()) return r;
    }
  }

  // Step 5: Flat Adjacent Tile-Parallel Down Projection -> Out_f16!
  //   W4_XE symmetric m16 uses 32 SGs (BN=1024 -> 2 WGs/tile!); others use 16 SGs (BN=512).
  if (dn_i8) {
    const char* kname = nullptr;
    const char* mod_name = kMoeM16Module;
    uint32_t dn_lsz = 128u;
    uint32_t dn_bn = 512u;
    if (dn_dtype == ArcjetDType::W8_XE || dn_dtype == ArcjetDType::Q8_0_XE) {
      if (dn_gs == 128u) {
        kname = "moe_dn_w8_g128_m16";
      } else if (dn_gs == 32u) {
        kname = use_m32 ? "moe_dn_w8_g32_m32" : "moe_dn_w8_g32_m16";
        mod_name = use_m32 ? kMoeModule : kMoeM16Module;
      } else {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "moe: W8_XE down gs must be 32 or 128");
      }
    } else if (dn_dtype == ArcjetDType::W4_XE) {
      if (dn_gs == 128u) {
        kname = use_w4_m32 ? "moe_dn_w4_sym_g128_m32" : "moe_dn_w4_sym_g128_m16";
      } else if (dn_gs == 32u) {
        if (use_w4_persist) {
          kname = "moe_dn_w4_sym_g32_persist_m16";
          dn_bn = 256u;
        } else {
          kname = use_w4_m32 ? "moe_dn_w4_sym_g32_m32" : "moe_dn_w4_sym_g32_m16";
        }
      } else {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "moe: W4_XE down gs must be 32 or 128");
      }
    } else if (dn_dtype == ArcjetDType::IQ4_XS_XE) {
      kname = use_m32 ? "moe_dn_iq4_xs_m32" : "moe_dn_iq4_xs_m16";
      mod_name = use_m32 ? kMoeModule : kMoeM16Module;
    } else {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "moe: unsupported INT8 down dtype");
    }
    const uint32_t gx_d = (D + dn_bn - 1u) / dn_bn;
    auto kres = exec.modules->get_kernel(mod_name, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, W_down_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_down_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_i8); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_scale); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, gx_d, dn_lsz, max_tiles, 1u);
    if (!r.ok()) return r;
  } else if (dn_dtype == ArcjetDType::FP16_XE) {
    const uint32_t gx_d = (D + 511u) / 512u;
    auto kres = exec.modules->get_kernel(kMoeM16Module, "moe_dn_fp16_m16");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, W_down_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_down_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, gx_d, 128u, max_tiles, 1u);
    if (!r.ok()) return r;
  } else {
    const uint32_t gx_d = (D + 511u) / 512u;
    const char* kname = nullptr;
    switch (dn_dtype) {
      case ArcjetDType::W4_XE:   kname = "moe_dn_w4_zp_m16"; break;
      case ArcjetDType::Q4_K_XE: kname = use_m32 ? "moe_dn_q4_k_m32" : "moe_dn_q4_k_m16"; break;
      case ArcjetDType::Q5_K_XE: kname = use_m32 ? "moe_dn_q5_k_m32" : "moe_dn_q5_k_m16"; break;
      case ArcjetDType::Q6_K_XE: kname = use_m32 ? "moe_dn_q6_k_m32" : "moe_dn_q6_k_m16"; break;
      default:
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "moe: unsupported FP16 down dtype");
    }
    const uint32_t dn_zp_tag =
        (dn_dtype == ArcjetDType::W4_XE)
            ? ((quant_w4_zp_mode(W_down_exps) == 0u ? 3u : quant_w4_zp_mode(W_down_exps)) << 8)
            : 0u;
    const uint32_t gsh = gs_to_shift(dn_gs) | dn_zp_tag;
    auto kres = exec.modules->get_kernel(kMoeModule, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, W_down_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_down_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, gsh); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, gx_d, 128u, max_tiles, 1u);
    if (!r.ok()) return r;
  }

  // Step 6: Deterministic FP32 weighted reduce from Out_f32 -> Y_f32 [T, D]
  if ((D & 3u) == 0u) {
    auto kres = exec.modules->get_kernel(kMoeModule, "moe_weighted_reduce_f32_vec4");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    const uint32_t D4 = D >> 2;
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->inv_pos); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, expert_weights_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, y_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, top_k); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D4); if (!r.ok()) return r;
    return detail::launch_1d(exec, kern, (D4 + 63u) / 64u, 64u, T, 1u);
  }
  {
    auto kres = exec.modules->get_kernel(kMoeModule, "moe_weighted_reduce_f32");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->inv_pos); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, expert_weights_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, y_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, top_k); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
    return detail::launch_1d(exec, kern, (D + 63u) / 64u, 64u, T, 1u);
  }
#endif
}

Result<void> moe_swiglu_prefill_i8_in(const XeExecContext& exec,
                                      const QuantMatrixView& W_gate_exps,
                                      const QuantMatrixView& W_up_exps,
                                      const QuantMatrixView& W_down_exps,
                                      const uint32_t* expert_ids_dev,
                                      const float* expert_weights_dev,
                                      uint32_t T,
                                      uint32_t top_k,
                                      const int8_t* X_i8_dev,
                                      const float* X_scale_dev,
                                      const float* X_sum_grp_dev,
                                      uint32_t x_group_size,
                                      float* y_out_dev,
                                      bool w_down_fwht32) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_gate_exps; (void)W_up_exps; (void)W_down_exps; (void)expert_ids_dev;
  (void)expert_weights_dev; (void)T; (void)top_k; (void)X_i8_dev; (void)X_scale_dev;
  (void)X_sum_grp_dev; (void)x_group_size; (void)y_out_dev; (void)w_down_fwht32;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !exec.ctx || !W_gate_exps.data || !W_up_exps.data || !W_down_exps.data ||
      !expert_ids_dev || !expert_weights_dev || !X_i8_dev || !X_scale_dev || !y_out_dev ||
      T == 0u || top_k == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_swiglu_prefill_i8_in: invalid arguments");
  }
  if (W_down_exps.rotation.enabled()) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "moe_swiglu_prefill_i8_in: rotated W_down_exps must route through moe_swiglu_prefill");
  }
  if (W_gate_exps.dtype != ArcjetDType::W4_XE || W_up_exps.dtype != ArcjetDType::W4_XE ||
      W_down_exps.dtype != ArcjetDType::W4_XE ||
      quant_w4_zp_mode(W_gate_exps) != quant_w4_zp_mode(W_up_exps) ||
      effective_gs(W_gate_exps) != effective_gs(W_up_exps)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "moe_swiglu_prefill_i8_in: requires matching W4_XE experts");
  }
  const uint32_t gu_gs = effective_gs(W_gate_exps);
  const uint32_t dn_gs = effective_gs(W_down_exps);
  const uint32_t D = W_gate_exps.cols;
  const uint32_t inter = W_gate_exps.rows;
  const uint32_t D_pad = align_up_u32(D, gu_gs);
  const uint32_t inter_pad = align_up_u32(inter, dn_gs);
  if ((gu_gs != 32u && gu_gs != 128u) || (dn_gs != 32u && dn_gs != 128u) || inter_pad > 512u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "moe_swiglu_prefill_i8_in: requires gs in {32,128} and inter_pad<=512");
  }
  const bool x_is_per_row = (x_group_size == 0u);
  if (quant_w4_any_zp(W_gate_exps) && (x_group_size != gu_gs || !X_sum_grp_dev)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_swiglu_prefill_i8_in: per-group scale/sum required for has_zp");
  }
  if (!x_is_per_row && x_group_size != gu_gs) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_swiglu_prefill_i8_in: x_group_size must be 0 or match W_gate gs");
  }
  const MoePrefillI8Route route = moe_prefill_select_i8_route(
      W_gate_exps, W_down_exps, T, top_k, x_group_size, w_down_fwht32, prefill_moe_opt_enabled(),
      moe_xmx_min_avg_m_e(), /*num_experts=*/256u,
      {exec.prompt_read, prefill_moe_slm_a_enabled(),
       moe_prefill_slm_a_supported(W_gate_exps, W_up_exps, W_down_exps, x_group_size, w_down_fwht32),
       moe_xmx_min_avg_explicit()});
  const bool use_grp = route.use_grp_mid;

  auto ws_res = get_or_init_workspace(exec);
  if (!ws_res.ok()) return Result<void>::Err(ws_res.error(), ws_res.message());
  GemmWorkspace* ws = ws_res.value();

  const uint32_t P = T * top_k;
  const uint32_t tile_m = route.tile_m;
  const uint32_t max_tiles = std::min<uint32_t>(P, (P + tile_m - 1u) / tile_m + 256u);

  static std::atomic<bool> logged_s1[2];  // one line for prompt reading's own pair, one for the rest
  if (!logged_s1[route.slm_a ? 1 : 0].exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr, "[arcjet-s1] moe_prefill_opt=%d tile_m=%u gu=%s dn=%s\n",
                 prefill_moe_opt_enabled() ? 1 : 0, route.tile_m, route.gu_kernel, route.dn_kernel);
  }

  auto r = ws->ensure_buf(ws->tile_desc, ws->tile_desc_bytes,
                          static_cast<size_t>(max_tiles) * 4u * sizeof(uint32_t));
  if (!r.ok()) return r;
  r = ws->ensure_buf(ws->sorted_token_ids, ws->sorted_token_bytes, P * sizeof(uint32_t));
  if (!r.ok()) return r;
  r = ws->ensure_buf(ws->inv_pos, ws->inv_pos_bytes, P * sizeof(uint32_t));
  if (!r.ok()) return r;
  r = ws->ensure_buf(ws->moe_mid_i8, ws->moe_mid_i8_bytes,
                     static_cast<size_t>(P) * inter_pad * sizeof(int8_t));
  if (!r.ok()) return r;
  const uint32_t mid_ng = use_grp ? (inter_pad / dn_gs) : 1u;
  r = ws->ensure_buf(ws->moe_mid_scale, ws->moe_mid_scale_bytes,
                     static_cast<size_t>(P) * mid_ng * sizeof(float));
  if (!r.ok()) return r;
  if (use_grp) {
    r = ws->ensure_buf(ws->moe_mid_sum, ws->moe_mid_sum_bytes,
                       static_cast<size_t>(P) * mid_ng * sizeof(float));
    if (!r.ok()) return r;
  }
  r = ws->ensure_buf(ws->moe_out_buf, ws->moe_out_bytes, static_cast<size_t>(P) * D * sizeof(float));
  if (!r.ok()) return r;

  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  // Step 1: Sort histogram + LPT tiles
  {
    auto kres = exec.modules->get_kernel(kMoeModule, "moe_sort_histogram_and_tiles");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, P); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, tile_m); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->expert_cursors); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, 1u, 256u, 1u, 1u);
    if (!r.ok()) return r;
  }
  // Step 2: Scatter
  {
    auto kres = exec.modules->get_kernel(kMoeModule, "moe_sort_scatter");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, P); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, top_k); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->expert_cursors); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->inv_pos); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, (P + 63u) / 64u, 64u, 1u, 1u);
    if (!r.ok()) return r;
  }

  // Step 3+4: Gate+Up+SwiGLU and Down (ZERO prep_a launch — consumes shared X_i8_dev!)
  if (route.slm_a) {
    auto kres = exec.modules->get_kernel(kSlmAModule, route.gu_kernel);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, W_gate_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_up_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, X_i8_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, X_scale_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, X_sum_grp_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_i8); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_scale); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_sum); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, inter); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, max_tiles, route.gu_lsz, 1u, 1u);
    if (!r.ok()) return r;

    kres = exec.modules->get_kernel(kSlmAModule, route.dn_kernel);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    kern = kres.value();
    arg = 0;
    r = detail::set_arg(kern, arg++, W_down_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_down_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_i8); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_scale); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_sum); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, max_tiles, D / 4u, 1u, 1u);
    if (!r.ok()) return r;
  } else if (use_grp) {
    if (route.gu_use_sym_kernel) {
      auto kres = exec.modules->get_kernel(kMoeM16Module, route.gu_kernel);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, W_gate_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, X_i8_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, X_scale_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_i8); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_scale); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_sum); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, dn_gs); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, w_down_fwht32 ? 1u : 0u); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, max_tiles, route.gu_lsz, 1u, 1u);
      if (!r.ok()) return r;
    } else {
      auto kres = exec.modules->get_kernel(kMoeM16Module, route.gu_kernel);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      const float* sum_arg = X_sum_grp_dev ? X_sum_grp_dev : X_scale_dev;
      const uint32_t gu_hz = quant_w4_zp_mode(W_gate_exps);
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, W_gate_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, X_i8_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, X_scale_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, sum_arg); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_i8); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_scale); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_sum); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, gs_to_shift(gu_gs)); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, gu_hz); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, dn_gs); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, x_is_per_row ? 1u : 0u); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, w_down_fwht32 ? 1u : 0u); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, max_tiles, route.gu_lsz, 1u, 1u);
      if (!r.ok()) return r;
    }
    {
      auto kres = exec.modules->get_kernel(kMoeM16Module, route.dn_kernel);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      const uint32_t dn_hz = quant_w4_zp_mode(W_down_exps);
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, W_down_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_down_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_i8); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_scale); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_sum); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, gs_to_shift(dn_gs)); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, dn_hz); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, (D + 511u) / 512u, 128u, max_tiles, 1u);
      if (!r.ok()) return r;
    }
  } else {
    {
      auto kres = exec.modules->get_kernel(kMoeM16Module, route.gu_kernel);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, W_gate_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, X_i8_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, X_scale_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_i8); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_scale); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D_pad); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, max_tiles, route.gu_lsz, 1u, 1u);
      if (!r.ok()) return r;
    }
    {
      auto kres = exec.modules->get_kernel(kMoeM16Module, route.dn_kernel);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, W_down_exps.data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, W_down_exps.expert_stride_bytes); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_i8); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_mid_scale); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, inter_pad); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, (D + 511u) / 512u, 128u, max_tiles, 1u);
      if (!r.ok()) return r;
    }
  }

  // Step 5: Deterministic weighted reduce (FP32 inputs, honors caller exec.auto_barrier!)
  if ((D & 3u) == 0u) {
    auto kres = exec.modules->get_kernel(kMoeModule, "moe_weighted_reduce_f32_vec4");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    const uint32_t D4 = D >> 2;
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->inv_pos); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, expert_weights_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, y_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, top_k); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D4); if (!r.ok()) return r;
    return detail::launch_1d(exec, kern, (D4 + 63u) / 64u, 64u, T, 1u);
  }
  auto kres = exec.modules->get_kernel(kMoeModule, "moe_weighted_reduce_f32");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();
  uint32_t arg = 0;
  r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, ws->inv_pos); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, expert_weights_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, y_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, top_k); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
  return detail::launch_1d(exec, kern, (D + 63u) / 64u, 64u, T, 1u);
#endif
}

bool moe_swiglu_prefill_partial_supported(const QuantMatrixView& W_gate_exps,
                                          const QuantMatrixView& W_up_exps,
                                          const QuantMatrixView& W_down_exps,
                                          uint32_t i_active) noexcept {
  if (!W_gate_exps.data || !W_up_exps.data || !W_down_exps.data) return false;
  const uint32_t inter_full = W_gate_exps.rows;
  if (inter_full == 0u || W_gate_exps.cols == 0u) return false;
  const uint32_t eff_active = (i_active == 0u) ? inter_full : i_active;
  if (eff_active == 0u || eff_active > inter_full || W_up_exps.rows != inter_full ||
      W_down_exps.cols != inter_full || W_gate_exps.cols != W_up_exps.cols ||
      W_gate_exps.cols != W_down_exps.rows || W_gate_exps.dtype != W_up_exps.dtype ||
      W_gate_exps.dtype != W_down_exps.dtype ||
      quant_w4_zp_mode(W_gate_exps) != quant_w4_zp_mode(W_up_exps)) {
    return false;
  }
  auto eff_gs_u32 = [](const QuantMatrixView& W) noexcept -> uint32_t {
    if (W.dtype == ArcjetDType::Q8_0_XE || W.group_size == 0u) return 32u;
    return static_cast<uint32_t>(W.group_size);
  };
  const ArcjetDType dt = W_gate_exps.dtype;
  const uint32_t gu_gs = eff_gs_u32(W_gate_exps);
  const uint32_t up_gs = eff_gs_u32(W_up_exps);
  const uint32_t dn_gs = eff_gs_u32(W_down_exps);
  const bool w4_sym_g32 = (dt == ArcjetDType::W4_XE && !quant_w4_any_zp(W_gate_exps) &&
                           !quant_w4_any_zp(W_up_exps) && !quant_w4_any_zp(W_down_exps) &&
                           gu_gs == 32u && up_gs == 32u && dn_gs == 32u);
  const bool iq4_xs = (dt == ArcjetDType::IQ4_XS_XE);
  if (!w4_sym_g32 && !iq4_xs) return false;
  if ((eff_active & 31u) != 0u) return false;
  const uint32_t tile_k = iq4_xs ? 256u : 32u;
  const uint32_t inter_act_pad = ((eff_active + tile_k - 1u) / tile_k) * tile_k;
  return inter_act_pad <= 512u;
}

Result<void> moe_swiglu_prefill_partial(const XeExecContext& exec,
                                        const QuantMatrixView& W_gate_exps,
                                        const QuantMatrixView& W_up_exps,
                                        const QuantMatrixView& W_down_exps,
                                        const uint32_t* expert_ids_dev,
                                        const float* expert_weights_dev,
                                        uint32_t T,
                                        uint32_t top_k,
                                        const float* x_dev,
                                        float* y_out_dev,
                                        uint32_t i_active) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)W_gate_exps; (void)W_up_exps; (void)W_down_exps;
  (void)expert_ids_dev; (void)expert_weights_dev; (void)T; (void)top_k;
  (void)x_dev; (void)y_out_dev; (void)i_active;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !exec.ctx || !W_gate_exps.data || !W_up_exps.data || !W_down_exps.data ||
      !expert_ids_dev || !expert_weights_dev || !x_dev || !y_out_dev || T == 0u || top_k == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "moe_swiglu_prefill_partial: invalid arguments");
  }
  const uint32_t inter_full = W_gate_exps.rows;
  if (i_active == 0u || i_active == inter_full) {
    return moe_swiglu_prefill(exec, W_gate_exps, W_up_exps, W_down_exps, expert_ids_dev,
                              expert_weights_dev, T, top_k, x_dev, nullptr, nullptr, nullptr,
                              y_out_dev);
  }
  if (!moe_swiglu_prefill_partial_supported(W_gate_exps, W_up_exps, W_down_exps, i_active)) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "moe_swiglu_prefill_partial: requires matching W4_XE(g32,sym) or IQ4_XS_XE and i_active % 32 == 0");
  }

  const ArcjetDType dt = W_gate_exps.dtype;
  const bool iq4_xs = (dt == ArcjetDType::IQ4_XS_XE);

  const uint32_t D = W_gate_exps.cols;
  const uint32_t tile_k = iq4_xs ? 256u : 32u;
  const uint32_t D_pad = align_up_u32(D, tile_k);
  const uint32_t inter_act_pad = align_up_u32(i_active, tile_k);

  auto ws_res = get_or_init_workspace(exec);
  if (!ws_res.ok()) return Result<void>::Err(ws_res.error(), ws_res.message());
  GemmWorkspace* ws = ws_res.value();

  const uint32_t P = T * top_k;
  constexpr uint32_t kTileM = 16u;
  const uint32_t max_tiles = std::min<uint32_t>(P, (P + kTileM - 1u) / kTileM + 256u);

  auto r = ws->ensure_buf(ws->tile_desc, ws->tile_desc_bytes,
                          static_cast<size_t>(max_tiles) * 4u * sizeof(uint32_t));
  if (!r.ok()) return r;
  r = ws->ensure_buf(ws->sorted_token_ids, ws->sorted_token_bytes, P * sizeof(uint32_t));
  if (!r.ok()) return r;
  r = ws->ensure_buf(ws->inv_pos, ws->inv_pos_bytes, P * sizeof(uint32_t));
  if (!r.ok()) return r;
  r = ws->ensure_buf(ws->moe_x_buf, ws->moe_x_bytes, static_cast<size_t>(T) * D_pad);
  if (!r.ok()) return r;
  r = ws->ensure_buf(ws->moe_x_scale, ws->moe_x_scale_bytes, T * sizeof(float));
  if (!r.ok()) return r;
  r = ws->ensure_buf(ws->moe_mid_i8, ws->moe_mid_i8_bytes,
                     static_cast<size_t>(P) * inter_act_pad * sizeof(int8_t));
  if (!r.ok()) return r;
  r = ws->ensure_buf(ws->moe_mid_scale, ws->moe_mid_scale_bytes, P * sizeof(float));
  if (!r.ok()) return r;
  r = ws->ensure_buf(ws->moe_out_buf, ws->moe_out_bytes,
                     static_cast<size_t>(P) * D * sizeof(float));
  if (!r.ok()) return r;

  // Internal dependent stages MUST force auto_barrier = true (CODING_STANDARDS §2.3).
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  static const std::string kModMoeStr(kMoeModule);
  static const std::string kModMoeM16Str(kMoeM16Module);
  static const std::string kKernSortHist("moe_sort_histogram_and_tiles");
  static const std::string kKernSortScatter("moe_sort_scatter");
  static const std::string kKernGuIq4Part("moe_gu_iq4_xs_fused_i8_partial");
  static const std::string kKernGuW4Part("moe_gu_w4_sym_g32_fused_i8_partial");
  static const std::string kKernDnIq4Part("moe_dn_iq4_xs_m16_partial");
  static const std::string kKernDnW4Part("moe_dn_w4_sym_g32_m16_partial");
  static const std::string kKernRedVec4("moe_weighted_reduce_f32_vec4");
  static const std::string kKernRedScalar("moe_weighted_reduce_f32");

  {
    auto kres = exec.modules->get_kernel(kModMoeStr, kKernSortHist);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, P); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, kTileM); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->expert_cursors); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, 1u, 256u, 1u, 1u);
    if (!r.ok()) return r;
  }
  {
    auto kres = exec.modules->get_kernel(kModMoeStr, kKernSortScatter);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, expert_ids_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, P); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, top_k); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->expert_cursors); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->inv_pos); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, (P + 63u) / 64u, 64u, 1u, 1u);
    if (!r.ok()) return r;
  }
  r = launch_prep_a_i8(internal_exec, x_dev, ws->moe_x_buf, ws->moe_x_scale, T, D, D_pad);
  if (!r.ok()) return r;

  {
    auto kres =
        exec.modules->get_kernel(kModMoeM16Str, iq4_xs ? kKernGuIq4Part : kKernGuW4Part);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, W_gate_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_up_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_gate_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_up_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_x_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_x_scale); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->sorted_token_ids); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_i8); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_scale); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, i_active); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, inter_full); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, inter_act_pad); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D_pad); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, max_tiles, 256u, 1u, 1u);
    if (!r.ok()) return r;
  }
  {
    auto kres =
        exec.modules->get_kernel(kModMoeM16Str, iq4_xs ? kKernDnIq4Part : kKernDnW4Part);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, W_down_exps.data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, W_down_exps.expert_stride_bytes); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_i8); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_mid_scale); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_desc); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->tile_count); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, i_active); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, inter_full); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kern, (D + 511u) / 512u, 128u, max_tiles, 1u);
    if (!r.ok()) return r;
  }

  // Final weighted reduction honors caller's exec.auto_barrier!
  if ((D & 3u) == 0u) {
    auto kres = exec.modules->get_kernel(kModMoeStr, kKernRedVec4);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    const uint32_t D4 = D >> 2;
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->inv_pos); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, expert_weights_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, y_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, top_k); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D4); if (!r.ok()) return r;
    return detail::launch_1d(exec, kern, (D4 + 63u) / 64u, 64u, T, 1u);
  }
  auto kres = exec.modules->get_kernel(kModMoeStr, kKernRedScalar);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kern = kres.value();
  uint32_t arg = 0;
  r = detail::set_arg(kern, arg++, ws->moe_out_buf); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, ws->inv_pos); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, expert_weights_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, y_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, top_k); if (!r.ok()) return r;
  r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
  return detail::launch_1d(exec, kern, (D + 63u) / 64u, 64u, T, 1u);
#endif
}

}  // namespace arcjet::xe::gemm
// ============================================================================
// Ticket 20 — Hyper-Connection prefill chain
//
// Default path (bit-identical to the pre-T20 chain by construction):
//   1. hc_combine_rms_norm_f4_kernel  (hc_and_norm)  — combine + grouped RMSNorm
//      fused inside ONE module (hc_and_norm.cl is AOT-compiled WITHOUT
//      -cl-fast-relaxed-math, exactly like the two kernels it replaces).
//   2. prep_a_f32_to_i8_row           (xe_gemm_xmx)  — unchanged kernel
//   3. gemm_*_splitk_bn64             (xe_gemm_xmx)  — unchanged kernel, fixed Split-K = 4
//   4. gemm_splitk_reduce             (xe_gemm_xmx)  — unchanged kernel
//   5. hc_down_silu_split_kernel      (hc_and_norm)  — unchanged kernel
//   6. gemm::matmul_f32(w_up)                        — unchanged path
//   7. hc_mix_collapse_f4_kernel      (hc_and_norm)  — unchanged kernel
//
// Fusions: ARCJET_T20_FUSE_ENCODE (default ON since deploy #5, =0 turns it off; measured
// byte-identical on the NAS in xe_gemm_hc_prefill_chain_default_path_is_bit_exact) and
// ARCJET_T20_FUSE_SILU (default OFF, =1 turns it on; changes intermediate bytes):
//   * FUSE_ENCODE merges prep_a_f32_to_i8_row into the norm kernel;
//   * FUSE_SILU   merges hc_down_silu_split into the Split-K reduce epilogue.
// Both move arithmetic between modules with DIFFERENT AOT math flags
// (xe_gemm_xmx.cl uses -cl-fast-relaxed-math, hc_and_norm.cl does not), so their
// bit-identity with the default path is NOT provable on a CPU-only host and must
// be measured on the NAS before either is enabled for production.
//
// Steps 1-6 run with auto_barrier forced on (dependent launches); only the final
// launch honours the caller's exec.auto_barrier (CODING_STANDARDS 2.3).
// ============================================================================

namespace arcjet::xe {
namespace hc {

#ifdef ARCJET_ENABLE_GPU
namespace {

constexpr const char* kHcNormModule = "hc_and_norm";
constexpr const char* kHcPrefillModule = "xe_hc_prefill";

bool env_flag(const char* name, bool fallback) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') return fallback;
  return !(v[0] == '0' && v[1] == '\0');
}

}  // namespace
#endif

/// T39 fused HC `w_up` + sigmoid + multi-stream collapse gate (default ON = 1): skips `gate_dev`
/// DRAM write+reread when `w_up` is symmetric W8_XE / Q8_0_XE (`gs=32` or `gs=128`, `LR <= 256`).
bool t39_hc_fuse_up_enabled() noexcept {
  const char* e = std::getenv("ARCJET_T39_HC_FUSE_UP");
  if (e == nullptr || *e == '\0') return true;
  if (gemm::gemm_eq_icase(e, "1") || gemm::gemm_eq_icase(e, "true") ||
      gemm::gemm_eq_icase(e, "on")) {
    return true;
  }
  if (gemm::gemm_eq_icase(e, "0") || gemm::gemm_eq_icase(e, "false") ||
      gemm::gemm_eq_icase(e, "off")) {
    return false;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_T39_HC_FUSE_UP='%s', defaulting to 1\n", e);
  }
  return true;
}

Result<void> prefill_mix(const XeExecContext& exec, const HcPrefillArgs& a) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  (void)a;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !exec.ctx || !a.w_down_inject || !a.w_up || !a.w_norm_dev ||
      !a.res_hc_dev || !a.x_norm_dev || !a.lo_dev || !a.mixed_dev ||
      !a.down_inject_scratch_dev || a.T == 0u || a.hc_count == 0u || a.hidden_size == 0u ||
      a.hc_lowrank == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "hc::prefill_mix: invalid arguments");
  }
  if ((a.y_sub_dev == nullptr) != (a.inject_in_dev == nullptr)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "hc::prefill_mix: y_sub/inject must be both null or both set");
  }

  const HcPrefillPlan plan = plan_hc_prefill(*a.w_down_inject, a.T, a.hc_count, a.hidden_size,
                                             a.hc_lowrank);
  if (!plan.fused) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc::prefill_mix: shape not supported by the fused chain");
  }

  const uint32_t up_gs =
      (a.w_up->dtype == ArcjetDType::Q8_0_XE)
          ? 32u
          : ((a.w_up->group_size == 0u) ? 32u : static_cast<uint32_t>(a.w_up->group_size));
  const bool can_fuse_up =
      t39_hc_fuse_up_enabled() && a.w_up->data != nullptr &&
      (a.w_up->dtype == ArcjetDType::W8_XE || a.w_up->dtype == ArcjetDType::Q8_0_XE) &&
      !a.w_up->has_zero_point && (up_gs == 32u || up_gs == 128u) &&
      a.w_up->rows == a.hc_count * a.hidden_size && a.w_up->cols == a.hc_lowrank &&
      (a.hc_count == 2u || a.hc_count == 4u) && (a.hidden_size & 7u) == 0u &&
      a.hc_lowrank <= 256u && (a.hc_lowrank & 31u) == 0u && (a.hc_lowrank % up_gs) == 0u;
  if (!can_fuse_up && !a.gate_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "hc::prefill_mix: gate_dev required when fused w_up is inactive");
  }

  const bool moe_opt = gemm::prefill_moe_opt_enabled();
  const bool fuse_encode = env_flag("ARCJET_T20_FUSE_ENCODE", true);  // deploy #5 default
  // v2.0 S1: FUSE_SILU measured 0 byte mismatches on inject/gate/mixed (mixed cos=1.0000000) in
  // NAS T20 verification; enabled by default under ARCJET_PREFILL_MOE_OPT=1 (overrideable via
  // explicit ARCJET_T20_FUSE_SILU=0/1).
  const bool fuse_silu = env_flag("ARCJET_T20_FUSE_SILU", moe_opt);
  const bool use_up_bd64 = can_fuse_up && moe_opt && !gemm::prefill_w4a16_enabled() &&
                           a.hidden_size >= 64u && (a.hidden_size & 15u) == 0u;
  // One line per process so a NAS A/B can prove which chain actually ran.
  static const bool logged_once = [&] {
    std::fprintf(stderr,
                 "[arcjet-t20] hc prefill chain: fused fuse_encode=%d fuse_silu=%d fuse_up=%d "
                 "up_bd64=%d\n",
                 fuse_encode ? 1 : 0, fuse_silu ? 1 : 0, can_fuse_up ? 1 : 0,
                 use_up_bd64 ? 1 : 0);
    return true;
  }();
  (void)logged_once;

  const uint32_t T = a.T;
  const uint32_t HC = a.hc_count;
  const uint32_t D = a.hidden_size;
  const uint32_t LR = a.hc_lowrank;
  const uint32_t N = a.w_down_inject->rows;  // LR + HC
  const uint32_t K_pad = plan.k_pad;         // HC * D; tile_k divides it
  const uint32_t dim4 = D >> 2;
  const uint32_t count = T * N;
  const uint32_t down_gs = (a.w_down_inject->dtype == ArcjetDType::Q8_0_XE || a.w_down_inject->group_size == 0u)
                               ? 32u
                               : static_cast<uint32_t>(a.w_down_inject->group_size);
  // v1.4 T49: Route HC_dn (w_down_inject) through W8A16/W4A16 Split-K or 128-GRF Small-M (M=8..32)
  // when ARCJET_PREFILL_W4A16=1 or M=8..32 (instead of hardcoding 256-GRF INT8 Split-K).
  const bool use_w4a16_dn =
      gemm::supports_w4a16_path(*a.w_down_inject) &&
      (gemm::prefill_w4a16_enabled() ||
       (T >= 8u && T <= 32u && gemm::small_m_splitk_enabled()));

  // Same results at 128 GRF, without storing the normalised rows (xe_hc_prefill.cl).
  // Requires !use_w4a16_dn so ws->a_scale is always allocated with T*(1+HC) floats for rms_inv.
  const bool hc_xmx = !use_w4a16_dn && use_up_bd64 && fuse_encode && fuse_silu &&
                      !a.w_down_inject->has_zero_point &&
                      gemm::hc_prefill_xmx_selected(exec.prompt_read, T, a.w_down_inject->dtype, down_gs, up_gs, K_pad,
                                                    N, LR, D, plan.k_segments);

  auto ws_res = gemm::get_or_init_workspace(exec);
  if (!ws_res.ok()) return Result<void>::Err(ws_res.error(), ws_res.message());
  gemm::GemmWorkspace* ws = ws_res.value();

  auto r = ws->ensure_buf(
      ws->a_buf, ws->a_buf_bytes,
      static_cast<size_t>(T) * std::max(K_pad, LR) *
          (use_w4a16_dn ? sizeof(uint16_t) : sizeof(int8_t)));
  if (!r.ok()) return r;
  if (!use_w4a16_dn) {
    r = ws->ensure_buf(ws->a_scale, ws->a_scale_bytes, static_cast<size_t>(T) * (1u + HC) * sizeof(float));
    if (!r.ok()) return r;
    r = ws->ensure_buf(ws->splitk_partial, ws->splitk_partial_bytes,
                       static_cast<size_t>(plan.k_segments) * count * sizeof(float));
    if (!r.ok()) return r;
  }

  // Row factors of the norm, behind the T activation steps.
  float* const rms_inv = hc_xmx ? static_cast<float*>(ws->a_scale) + T : nullptr;

  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  if (use_w4a16_dn) {
    // ---- 1. combine + grouped RMSNorm -> x_norm_dev --------------------------
    if (a.y_sub_dev != nullptr) {
      auto kres = exec.modules->get_kernel(kHcNormModule, "hc_combine_rms_norm_f4_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, a.res_hc_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, a.y_sub_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, a.inject_in_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, a.w_norm_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, a.x_norm_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, HC); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, dim4); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, a.eps); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, T * HC, 128u);
      if (!r.ok()) return r;
    } else {
      r = seq::grouped_rms_norm(internal_exec, a.res_hc_dev, a.w_norm_dev, a.x_norm_dev, T, HC, D,
                                a.eps);
      if (!r.ok()) return r;
    }
    // ---- 2+3+4. FP16 prep + W8A16/W4A16 or 128-GRF Small-M Split-K down GEMM -
    r = gemm::launch_prep_a_f16(internal_exec, a.x_norm_dev, ws->a_buf, T, K_pad, K_pad);
    if (!r.ok()) return r;
    r = gemm::matmul_f16_in(internal_exec, *a.w_down_inject,
                            static_cast<const uint16_t*>(ws->a_buf), a.down_inject_scratch_dev, T,
                            K_pad, 1.0f, 0.0f);
    if (!r.ok()) return r;
    // ---- 5. SiLU + inject split ----------------------------------------------
    r = seq::hc_down_silu_split(internal_exec, a.down_inject_scratch_dev, a.lo_dev,
                                a.inject_out_dev, T, LR, HC, N);
    if (!r.ok()) return r;
  } else {
    // ---- 1. combine + grouped RMSNorm (one module, same AOT math flags) --------
    if (!fuse_encode) {
      if (a.y_sub_dev != nullptr) {
        auto kres = exec.modules->get_kernel(kHcNormModule, "hc_combine_rms_norm_f4_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t kern = kres.value();
        uint32_t arg = 0;
        r = detail::set_arg(kern, arg++, a.res_hc_dev); if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, a.y_sub_dev); if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, a.inject_in_dev); if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, a.w_norm_dev); if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, a.x_norm_dev); if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, HC); if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, dim4); if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, a.eps); if (!r.ok()) return r;
        r = detail::launch_1d(internal_exec, kern, T * HC, 128u);
        if (!r.ok()) return r;
      } else {
        r = seq::grouped_rms_norm(internal_exec, a.res_hc_dev, a.w_norm_dev, a.x_norm_dev, T, HC, D,
                                  a.eps);
        if (!r.ok()) return r;
      }
      // ---- 2. INT8 activation encode (unchanged kernel) ------------------------
      r = gemm::launch_prep_a_i8(internal_exec, a.x_norm_dev, ws->a_buf, ws->a_scale, T, K_pad,
                                 K_pad);
      if (!r.ok()) return r;
    } else {
      const char* kname = (a.y_sub_dev != nullptr) ? "hc_combine_norm_encode_f4_kernel"
                                                   : "hc_norm_encode_f4_kernel";
      auto kres = exec.modules->get_kernel(kHcNormModule, kname);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, a.res_hc_dev); if (!r.ok()) return r;
      if (a.y_sub_dev != nullptr) {
        r = detail::set_arg(kern, arg++, a.y_sub_dev); if (!r.ok()) return r;
        r = detail::set_arg(kern, arg++, a.inject_in_dev); if (!r.ok()) return r;
      }
      r = detail::set_arg(kern, arg++, a.w_norm_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, (hc_xmx && a.elide_x_norm) ? nullptr : a.x_norm_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->a_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->a_scale); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, HC); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, dim4); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, a.eps); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, rms_inv); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, T, 256u);
      if (!r.ok()) return r;
    }

    // ---- 3. down GEMM, fixed Split-K (same kernel + args as gemm::matmul_f32) ---
    if (hc_xmx) {
      auto kres = exec.modules->get_kernel(kHcPrefillModule, "hc_down_w8_g32_segment");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, a.w_down_inject->data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->a_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->a_scale); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->splitk_partial); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, N); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, plan.k_segments); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, kern, (T + 31u) / 32u, ((N + 15u) / 16u) * 8u, plan.k_segments, 1u);
      if (!r.ok()) return r;
    } else {
      const bool use_w4_v2 = (a.w_down_inject->dtype == ArcjetDType::W4_XE) &&
                             gemm::t35_prefill_v2_enabled();
      const uint32_t gx_m = use_w4_v2 ? ((T + 63u) / 64u) : ((T + 31u) / 32u);
      const uint32_t sk_wg = use_w4_v2 ? 64u : 32u;
      const uint32_t gy_64 = (N + 63u) / 64u;
      const uint32_t gs = (a.w_down_inject->dtype == ArcjetDType::Q8_0_XE)
                              ? 32u
                              : ((a.w_down_inject->group_size == 0u)
                                     ? 32u
                                     : static_cast<uint32_t>(a.w_down_inject->group_size));
      const char* kname = (a.w_down_inject->dtype == ArcjetDType::W4_XE)
                              ? (use_w4_v2 ? "gemm_w4_sym_splitk_bm64_bn64" : "gemm_w4_sym_splitk_bn64")
                              : ((gs == 128u) ? "gemm_w8_g128_splitk_bn64"
                                              : "gemm_w8_g32_splitk_bn64");
      auto kres = exec.modules->get_kernel(gemm::kXmxModule, kname);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, a.w_down_inject->data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->a_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->a_scale); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->splitk_partial); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, N); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, K_pad); if (!r.ok()) return r;
      if (a.w_down_inject->dtype == ArcjetDType::W4_XE) {
        r = detail::set_arg(kern, arg++, gemm::gs_to_shift(gs)); if (!r.ok()) return r;
      }
      r = detail::set_arg(kern, arg++, plan.k_segments); if (!r.ok()) return r;
      r = gemm::launch_3d(internal_exec, kern, gx_m, sk_wg, gy_64, plan.k_segments);
      if (!r.ok()) return r;
    }

    // ---- 4. Split-K reduce (+ optional fused SiLU / inject split) --------------
    if (fuse_silu) {
      auto kres = exec.modules->get_kernel(gemm::kXmxModule, "gemm_splitk_reduce_hc_silu");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, ws->splitk_partial); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, a.lo_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, a.inject_out_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, count); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, N); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, LR); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, HC); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, plan.k_segments); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, 1.0f / static_cast<float>(HC)); if (!r.ok()) return r;
      constexpr uint32_t kWg = 64u;
      r = detail::launch_1d(internal_exec, kern, (count + kWg - 1u) / kWg, kWg);
      if (!r.ok()) return r;
    } else {
      r = gemm::launch_splitk_reduce(internal_exec, ws->splitk_partial, a.down_inject_scratch_dev,
                                    count, plan.k_segments, 1.0f, 0.0f);
      if (!r.ok()) return r;
      // ---- 5. SiLU + inject split (unchanged kernel) ---------------------------
      r = seq::hc_down_silu_split(internal_exec, a.down_inject_scratch_dev, a.lo_dev,
                                  a.inject_out_dev, T, LR, HC, N);
      if (!r.ok()) return r;
    }
  }

  // ---- 6+7. T39/v1.4 fused w_up + sigmoid + stream collapse (skips gate_dev DRAM I/O) ---
  if (can_fuse_up) {
    if (gemm::prefill_w4a16_enabled()) {
      r = ws->ensure_buf(ws->a_buf, ws->a_buf_bytes,
                         static_cast<size_t>(T) * LR * sizeof(uint16_t));
      if (!r.ok()) return r;
      r = gemm::launch_prep_a_f16(internal_exec, a.lo_dev, ws->a_buf, T, LR, LR);
      if (!r.ok()) return r;
      auto kres = exec.modules->get_kernel(gemm::kXmxModule, "gemm_hc_up_mix_collapse_w8a16_xmx");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t kern = kres.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, a.w_up->data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->a_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, a.x_norm_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, a.mixed_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, HC); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, LR); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, up_gs); if (!r.ok()) return r;
      return gemm::launch_3d(exec, kern, (T + 31u) / 32u, 32u, (D + 31u) / 32u, 1u);
    }
    r = gemm::launch_prep_a_i8(internal_exec, a.lo_dev, ws->a_buf, ws->a_scale, T, LR, LR);
    if (!r.ok()) return r;
    if (hc_xmx) {
      auto kx = exec.modules->get_kernel(kHcPrefillModule, "hc_up_mix_w8_g32_from_res");
      if (!kx.ok()) return Result<void>::Err(kx.error(), kx.message());
      ze_kernel_handle_t kern = kx.value();
      uint32_t arg = 0;
      r = detail::set_arg(kern, arg++, a.w_up->data); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->a_buf); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, ws->a_scale); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, a.res_hc_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, rms_inv); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, a.w_norm_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, a.mixed_dev); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, HC); if (!r.ok()) return r;
      r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
      return detail::launch_1d(exec, kern, (T + 31u) / 32u, 512u, D / 512u, 1u);
    }
    const char* up_kname = use_up_bd64 ? "gemm_hc_up_mix_collapse_w8_i8_xmx_bd64"
                                       : "gemm_hc_up_mix_collapse_w8_i8_xmx";
    auto kres = exec.modules->get_kernel(gemm::kXmxModule, up_kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t kern = kres.value();
    const uint32_t gs_shift = (up_gs == 128u) ? 2u : 0u;
    uint32_t arg = 0;
    r = detail::set_arg(kern, arg++, a.w_up->data); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->a_buf); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, ws->a_scale); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, a.x_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, a.mixed_dev); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, T); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, HC); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, D); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, LR); if (!r.ok()) return r;
    r = detail::set_arg(kern, arg++, gs_shift); if (!r.ok()) return r;
    const uint32_t gy_d = use_up_bd64 ? ((D + 63u) / 64u) : ((D + 31u) / 32u);
    return gemm::launch_3d(exec, kern, (T + 31u) / 32u, 32u, gy_d, 1u);
  }

  // ---- 6. up GEMM (unchanged path: its own prep_a + kernel selection) -------
  r = gemm::matmul_f32(internal_exec, *a.w_up, a.lo_dev, a.gate_dev, T);
  if (!r.ok()) return r;

  // ---- 7. sigmoid gate + stream mix (unchanged kernel, caller's barrier) ----
  return seq::hc_mix_collapse(exec, a.x_norm_dev, a.gate_dev, a.mixed_dev, T, HC, D);
#endif
}

}  // namespace hc
}  // namespace arcjet::xe
