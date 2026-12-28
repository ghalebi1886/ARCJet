#include "xe_token_select.h"
#include "xe_launch_util.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace arcjet::xe::gemv {

namespace {

bool iequals_ascii_ts(const char* a, const char* b) noexcept {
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

inline void cpu_twosum_add(float a_hi,
                           float a_lo,
                           float b_hi,
                           float b_lo,
                           float* out_hi,
                           float* out_lo) noexcept {
  const float s = a_hi + b_hi;
  const float bb = s - a_hi;
  const float e = (a_hi - (s - bb)) + (b_hi - bb) + a_lo + b_lo;
  const float hi = s + e;
  *out_hi = hi;
  *out_lo = e - (hi - s);
}

#ifdef ARCJET_ENABLE_GPU
constexpr const char* kTokenSelectModuleName = "xe_token_select";

inline uint32_t f32_to_bits(float v) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &v, sizeof(uint32_t));
  return u;
}

inline size_t align_up_64(size_t v) noexcept {
  return (v + 63u) & ~size_t(63u);
}

inline bool patcher_active(const TokenSelectMutablePatcher* p) noexcept {
  return p != nullptr && p->next_cmd_id != nullptr && p->register_u32 != nullptr;
}
#endif

}  // namespace

Result<void> token_select_init(const XeExecContext& exec) {
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "token_select_init: null ZeModuleCache");
  }
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  return exec.modules->load_module(kTokenSelectModuleName);
#endif
}

Result<void> token_select_alloc_scratch(runtime::ZeContext* ctx, TokenSelectScratch& scratch) {
  token_select_free_scratch(ctx, scratch);
#ifndef ARCJET_ENABLE_GPU
  (void)ctx;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!ctx || !ctx->context() || !ctx->device()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "token_select_alloc_scratch: invalid ZeContext");
  }

  size_t off = 0u;
  auto carve = [&](size_t bytes) -> size_t {
    const size_t cur = off;
    off = align_up_64(off + bytes);
    return cur;
  };

  const size_t o_apv = carve(static_cast<size_t>(kTokenSelectArgmaxGroups) * sizeof(float));
  const size_t o_api = carve(static_cast<size_t>(kTokenSelectArgmaxGroups) * sizeof(uint32_t));
  const size_t o_apf = carve(static_cast<size_t>(kTokenSelectArgmaxGroups) * sizeof(uint32_t));
  const size_t o_gout = carve(sizeof(TokenSelectGreedyResult));
  const size_t o_hist = carve(2048u * sizeof(uint32_t));
  const size_t o_st = carve(16u * sizeof(uint32_t));
  const size_t o_weq = carve(static_cast<size_t>(kTokenSelectRadixGroups) * sizeof(uint32_t));
  const size_t o_cv = carve(static_cast<size_t>(kTokenSelectMaxTopK) * sizeof(float));
  const size_t o_ci = carve(static_cast<size_t>(kTokenSelectMaxTopK) * sizeof(uint32_t));
  const size_t o_ehi = carve(static_cast<size_t>(kTokenSelectRadixGroups) * sizeof(float));
  const size_t o_elo = carve(static_cast<size_t>(kTokenSelectRadixGroups) * sizeof(float));
  const size_t o_tout = carve(sizeof(TokenSelectTopKOutput));
  const size_t o_pst = carve(16u * sizeof(uint32_t));
  const size_t o_psum = carve(static_cast<size_t>(kTokenSelectArgmaxGroups) * 4u * sizeof(float));

  const size_t total_bytes = std::max<size_t>(off, 4096u);
  ze_device_mem_alloc_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  void* ptr = nullptr;
  const ze_result_t rc =
      zeMemAllocDevice(ctx->context(), &desc, total_bytes, 256u, ctx->device(), &ptr);
  if (rc != ZE_RESULT_SUCCESS || ptr == nullptr) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                             "token_select_alloc_scratch: zeMemAllocDevice failed");
  }

  auto* base = static_cast<uint8_t*>(ptr);
  scratch.device_buf = ptr;
  scratch.device_bytes = total_bytes;
  scratch.argmax_part_val = reinterpret_cast<float*>(base + o_apv);
  scratch.argmax_part_id = reinterpret_cast<uint32_t*>(base + o_api);
  scratch.argmax_part_valid = reinterpret_cast<uint32_t*>(base + o_apf);
  scratch.greedy_out_dev = reinterpret_cast<TokenSelectGreedyResult*>(base + o_gout);
  scratch.radix_hist = reinterpret_cast<uint32_t*>(base + o_hist);
  scratch.radix_state = reinterpret_cast<uint32_t*>(base + o_st);
  scratch.wg_eq_counts = reinterpret_cast<uint32_t*>(base + o_weq);
  scratch.cand_val_tmp = reinterpret_cast<float*>(base + o_cv);
  scratch.cand_id_tmp = reinterpret_cast<uint32_t*>(base + o_ci);
  scratch.exp_part_hi = reinterpret_cast<float*>(base + o_ehi);
  scratch.exp_part_lo = reinterpret_cast<float*>(base + o_elo);
  scratch.topk_out_dev = reinterpret_cast<TokenSelectTopKOutput*>(base + o_tout);
  scratch.pivot_state = reinterpret_cast<uint32_t*>(base + o_pst);
  scratch.pivot_part_sums = reinterpret_cast<float*>(base + o_psum);
  return Result<void>::Ok();
#endif
}

void token_select_free_scratch(runtime::ZeContext* ctx, TokenSelectScratch& scratch) noexcept {
#ifdef ARCJET_ENABLE_GPU
  if (ctx && ctx->context() && scratch.device_buf) {
    (void)zeMemFree(ctx->context(), scratch.device_buf);
  }
#else
  (void)ctx;
#endif
  scratch = TokenSelectScratch{};
}

Result<void> token_select_remap(const XeExecContext& exec,
                                const TokenSelectScratch& scratch,
                                const uint32_t* map_dev,
                                uint32_t map_size,
                                uint32_t* out_dev,
                                const uint32_t* sel_dev) {
  const uint32_t* src_sel =
      (sel_dev != nullptr) ? sel_dev : reinterpret_cast<const uint32_t*>(scratch.greedy_out_dev);
  if (!exec.modules || !src_sel || !map_dev || map_size == 0u || !out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "token_select_remap: invalid arguments");
  }
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  auto kres = exec.modules->get_kernel(kTokenSelectModuleName, "token_select_remap_u32");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, src_sel);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, map_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, map_size);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, out_dev);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, 1u, 16u);
#endif
}

Result<void> token_select_argmax(const XeExecContext& exec,
                                 const float* logits_dev,
                                 uint32_t vocab_size,
                                 const TokenSelectScratch& scratch,
                                 const uint32_t* vocab_map_dev) {
  if (!exec.modules || !logits_dev || vocab_size == 0u || !scratch.device_buf ||
      !scratch.greedy_out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "token_select_argmax: invalid arguments");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)vocab_map_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  // Per CODING_STANDARDS.md §2.3: force auto_barrier = true on intermediate stages,
  // honoring caller's exec.auto_barrier only on the final launch.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  const uint32_t num_groups = std::min<uint32_t>(
      kTokenSelectArgmaxGroups, std::max<uint32_t>(1u, (vocab_size + 255u) / 256u));

  // Stage 1: per-WG parallel argmax over `logits_dev[0..vocab_size-1]`.
  auto k1_res = exec.modules->get_kernel(kTokenSelectModuleName, "token_select_argmax_stage1");
  if (!k1_res.ok()) return Result<void>::Err(k1_res.error(), k1_res.message());
  ze_kernel_handle_t k1 = k1_res.value();

  uint32_t a = 0u;
  auto r = detail::set_arg(k1, a++, logits_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k1, a++, vocab_size);
  if (!r.ok()) return r;
  r = detail::set_arg(k1, a++, vocab_map_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k1, a++, scratch.argmax_part_val);
  if (!r.ok()) return r;
  r = detail::set_arg(k1, a++, scratch.argmax_part_id);
  if (!r.ok()) return r;
  r = detail::set_arg(k1, a++, scratch.argmax_part_valid);
  if (!r.ok()) return r;

  r = detail::launch_1d(internal_exec, k1, num_groups, 256u);
  if (!r.ok()) return r;

  // Stage 2: single-WG final reduction -> 8-byte `scratch.greedy_out_dev`.
  auto k2_res = exec.modules->get_kernel(kTokenSelectModuleName, "token_select_argmax_stage2");
  if (!k2_res.ok()) return Result<void>::Err(k2_res.error(), k2_res.message());
  ze_kernel_handle_t k2 = k2_res.value();

  a = 0u;
  r = detail::set_arg(k2, a++, scratch.argmax_part_val);
  if (!r.ok()) return r;
  r = detail::set_arg(k2, a++, scratch.argmax_part_id);
  if (!r.ok()) return r;
  r = detail::set_arg(k2, a++, scratch.argmax_part_valid);
  if (!r.ok()) return r;
  r = detail::set_arg(k2, a++, num_groups);
  if (!r.ok()) return r;
  auto* out_u32 = reinterpret_cast<uint32_t*>(scratch.greedy_out_dev);
  r = detail::set_arg(k2, a++, out_u32);
  if (!r.ok()) return r;

  return detail::launch_1d(exec, k2, 1u, 128u);
#endif
}

Result<void> token_select_topk(const XeExecContext& exec,
                               const float* logits_dev,
                               uint32_t vocab_size,
                               uint32_t top_k,
                               const TokenSelectScratch& scratch,
                               bool compute_z_all,
                               float inv_temperature,
                               const uint32_t* vocab_map_dev,
                               const TokenSelectMutablePatcher* patcher) {
  if (!exec.modules || !logits_dev || vocab_size == 0u || top_k == 0u ||
      top_k > kTokenSelectMaxTopK || !scratch.device_buf || !scratch.topk_out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "token_select_topk: invalid arguments");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)compute_z_all;
  (void)inv_temperature;
  (void)vocab_map_dev;
  (void)patcher;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  // Per CODING_STANDARDS.md §2.3: force auto_barrier = true on all intermediate stages,
  // honoring caller's exec.auto_barrier only on the final launch.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  auto* out_u32 = reinterpret_cast<uint32_t*>(scratch.topk_out_dev);

  // 0. Reset radix histogram & state (makes every call self-contained and idempotent).
  {
    auto kr = exec.modules->get_kernel(kTokenSelectModuleName, "token_select_radix_reset");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, scratch.radix_hist);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.radix_state);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.wg_eq_counts);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, 1u, 256u);
    if (!r.ok()) return r;
  }

  // 1. Three radix passes: 11 bits (shift=21) -> 11 bits (shift=10) -> 10 bits (shift=0).
  struct RadixPassSpec {
    uint32_t pass;
    uint32_t shift;
    uint32_t num_bins;
    uint32_t bin_mask;
    uint32_t prefix_mask;
  };
  constexpr RadixPassSpec kPasses[3] = {
      {0u, 21u, 2048u, 0x7FFu, 0x00000000u},
      {1u, 10u, 2048u, 0x7FFu, 0xFFE00000u},
      {2u, 0u, 1024u, 0x3FFu, 0xFFFFFC00u},
  };

  auto kh_res = exec.modules->get_kernel(kTokenSelectModuleName, "token_select_radix_hist");
  if (!kh_res.ok()) return Result<void>::Err(kh_res.error(), kh_res.message());
  ze_kernel_handle_t kh = kh_res.value();

  auto ks_res = exec.modules->get_kernel(kTokenSelectModuleName, "token_select_radix_step");
  if (!ks_res.ok()) return Result<void>::Err(ks_res.error(), ks_res.message());
  ze_kernel_handle_t ks = ks_res.value();

  for (const auto& p : kPasses) {
    uint32_t a = 0u;
    auto r = detail::set_arg(kh, a++, logits_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(kh, a++, vocab_size);
    if (!r.ok()) return r;
    r = detail::set_arg(kh, a++, vocab_map_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(kh, a++, p.shift);
    if (!r.ok()) return r;
    r = detail::set_arg(kh, a++, p.bin_mask);
    if (!r.ok()) return r;
    r = detail::set_arg(kh, a++, p.prefix_mask);
    if (!r.ok()) return r;
    r = detail::set_arg(kh, a++, scratch.radix_state);
    if (!r.ok()) return r;
    r = detail::set_arg(kh, a++, scratch.radix_hist);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kh, kTokenSelectRadixGroups, 256u);
    if (!r.ok()) return r;

    a = 0u;
    r = detail::set_arg(ks, a++, p.pass);
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, p.shift);
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, p.num_bins);
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, top_k);
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, scratch.radix_hist);
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, scratch.radix_state);
    if (!r.ok()) return r;

    uint64_t step_cid = 0;
    const bool patch_topk = patcher_active(patcher) && patcher->top_k != nullptr;
    if (patch_topk) {
      auto cid = patcher->next_cmd_id(patcher->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      step_cid = cid.value();
    }
    r = detail::launch_1d(internal_exec, ks, 1u, 256u);
    if (!r.ok()) return r;
    if (patch_topk) {
      r = patcher->register_u32(patcher->user, step_cid, 3u, patcher->top_k);
      if (!r.ok()) return r;
    }
  }

  // 2. Gather strictly-greater elements (and all threshold elements when untied).
  {
    auto kg_res = exec.modules->get_kernel(kTokenSelectModuleName, "token_select_radix_gather");
    if (!kg_res.ok()) return Result<void>::Err(kg_res.error(), kg_res.message());
    ze_kernel_handle_t kg = kg_res.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(kg, a++, logits_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(kg, a++, vocab_size);
    if (!r.ok()) return r;
    r = detail::set_arg(kg, a++, vocab_map_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(kg, a++, scratch.radix_state);
    if (!r.ok()) return r;
    r = detail::set_arg(kg, a++, scratch.wg_eq_counts);
    if (!r.ok()) return r;
    r = detail::set_arg(kg, a++, scratch.cand_val_tmp);
    if (!r.ok()) return r;
    r = detail::set_arg(kg, a++, scratch.cand_id_tmp);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, kg, kTokenSelectRadixGroups, 256u);
    if (!r.ok()) return r;
  }

  // 3. Finalize: resolve threshold ties in ascending ID order + 256-element SLM Bitonic Sort.
  {
    auto kf_res = exec.modules->get_kernel(kTokenSelectModuleName, "token_select_radix_finalize");
    if (!kf_res.ok()) return Result<void>::Err(kf_res.error(), kf_res.message());
    ze_kernel_handle_t kf = kf_res.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(kf, a++, logits_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(kf, a++, vocab_size);
    if (!r.ok()) return r;
    r = detail::set_arg(kf, a++, vocab_map_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(kf, a++, scratch.radix_state);
    if (!r.ok()) return r;
    r = detail::set_arg(kf, a++, scratch.wg_eq_counts);
    if (!r.ok()) return r;
    r = detail::set_arg(kf, a++, scratch.cand_val_tmp);
    if (!r.ok()) return r;
    r = detail::set_arg(kf, a++, scratch.cand_id_tmp);
    if (!r.ok()) return r;
    r = detail::set_arg(kf, a++, out_u32);
    if (!r.ok()) return r;
    r = detail::launch_1d(compute_z_all ? internal_exec : exec, kf, 1u, 256u);
    if (!r.ok()) return r;
  }

  if (!compute_z_all) {
    return Result<void>::Ok();
  }

  // 4. Optional full-vocab compensated FP32 exp-sum for lossless top_k=0 top_p sampling.
  {
    auto ke1_res = exec.modules->get_kernel(kTokenSelectModuleName, "token_select_exp_sum_stage1");
    if (!ke1_res.ok()) return Result<void>::Err(ke1_res.error(), ke1_res.message());
    ze_kernel_handle_t ke1 = ke1_res.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(ke1, a++, logits_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(ke1, a++, vocab_size);
    if (!r.ok()) return r;
    r = detail::set_arg(ke1, a++, vocab_map_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(ke1, a++, inv_temperature);
    if (!r.ok()) return r;
    r = detail::set_arg(ke1, a++, out_u32);
    if (!r.ok()) return r;
    r = detail::set_arg(ke1, a++, scratch.exp_part_hi);
    if (!r.ok()) return r;
    r = detail::set_arg(ke1, a++, scratch.exp_part_lo);
    if (!r.ok()) return r;

    uint64_t exp_cid = 0;
    const bool patch_temp = patcher_active(patcher) && patcher->inv_temp_bits != nullptr;
    if (patch_temp) {
      auto cid = patcher->next_cmd_id(patcher->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      exp_cid = cid.value();
    }
    r = detail::launch_1d(internal_exec, ke1, kTokenSelectRadixGroups, 256u);
    if (!r.ok()) return r;
    if (patch_temp) {
      r = patcher->register_u32(patcher->user, exp_cid, 3u, patcher->inv_temp_bits);
      if (!r.ok()) return r;
    }
  }

  {
    auto ke2_res = exec.modules->get_kernel(kTokenSelectModuleName, "token_select_exp_sum_stage2");
    if (!ke2_res.ok()) return Result<void>::Err(ke2_res.error(), ke2_res.message());
    ze_kernel_handle_t ke2 = ke2_res.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(ke2, a++, scratch.exp_part_hi);
    if (!r.ok()) return r;
    r = detail::set_arg(ke2, a++, scratch.exp_part_lo);
    if (!r.ok()) return r;
    r = detail::set_arg(ke2, a++, kTokenSelectRadixGroups);
    if (!r.ok()) return r;
    r = detail::set_arg(ke2, a++, out_u32);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, ke2, 1u, 64u);
  }
#endif
}

bool token_select_dual_pivot_enabled() noexcept {
  const char* v = std::getenv("ARCJET_TOKEN_SELECT_DUAL_PIVOT");
  if (v == nullptr || v[0] == '\0') return true;
  if (iequals_ascii_ts(v, "1") || iequals_ascii_ts(v, "true") || iequals_ascii_ts(v, "on")) {
    return true;
  }
  if (iequals_ascii_ts(v, "0") || iequals_ascii_ts(v, "false") || iequals_ascii_ts(v, "off")) {
    return false;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_TOKEN_SELECT_DUAL_PIVOT='%s' "
                 "(expected 1/true/on or 0/false/off); defaulting to enabled\n",
                 v);
  }
  return true;
}

Result<void> token_select_sample(const XeExecContext& exec,
                                 const float* logits_dev,
                                 uint32_t vocab_size,
                                 float temperature,
                                 uint32_t top_k,
                                 float top_p,
                                 uint32_t seed_lo,
                                 uint32_t seed_hi,
                                 uint32_t seq_pos,
                                 uint32_t subseq,
                                 const TokenSelectScratch& scratch,
                                 uint32_t* out_token_dev,
                                 bool use_wide_vocab_mode,
                                 const uint32_t* vocab_map_dev,
                                 TokenSelectTopKOutput* out_active_probs_dev,
                                 const TokenSelectMutablePatcher* patcher,
                                 float min_p,
                                 bool use_dual_pivot) {
  if (!exec.modules || !logits_dev || vocab_size == 0u || !scratch.device_buf ||
      !scratch.topk_out_dev || !out_token_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "token_select_sample: invalid arguments");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)temperature;
  (void)top_k;
  (void)top_p;
  (void)seed_lo;
  (void)seed_hi;
  (void)seq_pos;
  (void)subseq;
  (void)use_wide_vocab_mode;
  (void)vocab_map_dev;
  (void)out_active_probs_dev;
  (void)patcher;
  (void)min_p;
  (void)use_dual_pivot;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  // Per CODING_STANDARDS.md §2.3: intermediate launches force auto_barrier = true;
  // final launch honors caller's exec.auto_barrier.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  const float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 0.0f;
  const uint32_t inv_temp_bits = f32_to_bits(inv_temp);
  const uint32_t top_p_bits = f32_to_bits(top_p);
  const uint32_t min_p_bits = f32_to_bits(min_p);

  TokenSelectMutablePatcher topk_patcher{};
  if (use_wide_vocab_mode && patcher_active(patcher) && patcher->inv_temp_bits != nullptr) {
    topk_patcher.user = patcher->user;
    topk_patcher.next_cmd_id = patcher->next_cmd_id;
    topk_patcher.register_u32 = patcher->register_u32;
    topk_patcher.inv_temp_bits = patcher->inv_temp_bits;
  }
  auto r = token_select_topk(internal_exec, logits_dev, vocab_size, kTokenSelectMaxTopK, scratch,
                             /*compute_z_all=*/use_wide_vocab_mode, inv_temp, vocab_map_dev,
                             use_wide_vocab_mode ? &topk_patcher : nullptr);
  if (!r.ok()) return r;

  auto* topk_u32 = reinterpret_cast<const uint32_t*>(scratch.topk_out_dev);
  auto* probs_u32 = reinterpret_cast<uint32_t*>(out_active_probs_dev);
  const uint32_t use_z_u32 = use_wide_vocab_mode ? 1u : 0u;

  {
    auto ks_res =
        exec.modules->get_kernel(kTokenSelectModuleName, "token_select_sample_topk_kernel");
    if (!ks_res.ok()) return Result<void>::Err(ks_res.error(), ks_res.message());
    ze_kernel_handle_t ks = ks_res.value();
    uint32_t a = 0u;
    r = detail::set_arg(ks, a++, logits_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, vocab_size);
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, vocab_map_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, topk_u32);
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, scratch.radix_state);
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, inv_temp_bits);   // arg 5
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, top_p_bits);      // arg 6
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, top_k);           // arg 7
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, use_z_u32);       // arg 8
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, seed_lo);         // arg 9
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, seed_hi);         // arg 10
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, seq_pos);         // arg 11
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, subseq);          // arg 12
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, out_token_dev);   // arg 13
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, probs_u32);       // arg 14
    if (!r.ok()) return r;
    r = detail::set_arg(ks, a++, min_p_bits);      // arg 15
    if (!r.ok()) return r;

    uint64_t cid = 0;
    const bool do_patch = patcher_active(patcher);
    if (do_patch) {
      auto cr = patcher->next_cmd_id(patcher->user);
      if (!cr.ok()) return Result<void>::Err(cr.error(), cr.message());
      cid = cr.value();
    }
    r = detail::launch_1d(use_wide_vocab_mode ? internal_exec : exec, ks, 1u, 256u);
    if (!r.ok()) return r;
    if (do_patch) {
      auto reg = [&](uint32_t idx, const uint32_t* ptr) -> Result<void> {
        if (!ptr) return Result<void>::Ok();
        return patcher->register_u32(patcher->user, cid, idx, ptr);
      };
      if (!(r = reg(5u, patcher->inv_temp_bits)).ok()) return r;
      if (!(r = reg(6u, patcher->top_p_bits)).ok()) return r;
      if (!(r = reg(7u, patcher->top_k)).ok()) return r;
      if (!(r = reg(9u, patcher->seed_lo)).ok()) return r;
      if (!(r = reg(10u, patcher->seed_hi)).ok()) return r;
      if (!(r = reg(11u, patcher->seq_pos)).ok()) return r;
      if (!(r = reg(12u, patcher->subseq)).ok()) return r;
      if (!(r = reg(15u, patcher->min_p_bits)).ok()) return r;
    }
  }

  if (!use_wide_vocab_mode) {
    return Result<void>::Ok();
  }

  const uint32_t num_groups = std::min<uint32_t>(
      kTokenSelectArgmaxGroups, std::max<uint32_t>(1u, (vocab_size + 255u) / 256u));

  // T48 (#4): FlashInfer Sorting-Free GPU Dual-Pivot Rejection Sampling for wide-vocab top_p/min_p.
  const bool run_dual_pivot =
      (use_dual_pivot || min_p > 0.0f || token_select_dual_pivot_enabled()) &&
      scratch.pivot_state != nullptr && scratch.pivot_part_sums != nullptr;
  if (run_dual_pivot) {
    {
      auto ki_res =
          exec.modules->get_kernel(kTokenSelectModuleName, "token_select_pivot_init_kernel");
      if (!ki_res.ok()) return Result<void>::Err(ki_res.error(), ki_res.message());
      ze_kernel_handle_t ki = ki_res.value();
      uint32_t a = 0u;
      if (!(r = detail::set_arg(ki, a++, scratch.radix_state)).ok()) return r;
      if (!(r = detail::set_arg(ki, a++, scratch.pivot_state)).ok()) return r;
      if (!(r = detail::set_arg(ki, a++, topk_u32)).ok()) return r;
      if (!(r = detail::set_arg(ki, a++, min_p_bits)).ok()) return r;
      uint64_t cid = 0;
      const bool do_patch = patcher_active(patcher) && (patcher->min_p_bits != nullptr);
      if (do_patch) {
        auto cr = patcher->next_cmd_id(patcher->user);
        if (!cr.ok()) return Result<void>::Err(cr.error(), cr.message());
        cid = cr.value();
      }
      if (!(r = detail::launch_1d(internal_exec, ki, 1u, 16u)).ok()) return r;
      if (do_patch) {
        if (!(r = patcher->register_u32(patcher->user, cid, 3u, patcher->min_p_bits)).ok()) {
          return r;
        }
      }
    }

    auto kd1_res =
        exec.modules->get_kernel(kTokenSelectModuleName, "token_select_pivot_draw_stage1");
    auto kd2_res =
        exec.modules->get_kernel(kTokenSelectModuleName, "token_select_pivot_draw_stage2");
    auto kc1_res =
        exec.modules->get_kernel(kTokenSelectModuleName, "token_select_pivot_check_stage1");
    auto kc2_res =
        exec.modules->get_kernel(kTokenSelectModuleName, "token_select_pivot_check_stage2");
    if (!kd1_res.ok()) return Result<void>::Err(kd1_res.error(), kd1_res.message());
    if (!kd2_res.ok()) return Result<void>::Err(kd2_res.error(), kd2_res.message());
    if (!kc1_res.ok()) return Result<void>::Err(kc1_res.error(), kc1_res.message());
    if (!kc2_res.ok()) return Result<void>::Err(kc2_res.error(), kc2_res.message());

    constexpr uint32_t kMaxPivotRounds = 16u;
    for (uint32_t rnd = 0u; rnd < kMaxPivotRounds; ++rnd) {
      const uint32_t is_last = (rnd + 1u == kMaxPivotRounds) ? 1u : 0u;
      // Draw stage 1
      {
        ze_kernel_handle_t k = kd1_res.value();
        uint32_t a = 0u;
        if (!(r = detail::set_arg(k, a++, logits_dev)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, vocab_size)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, vocab_map_dev)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, topk_u32)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.pivot_state)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, inv_temp_bits)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, min_p_bits)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, seed_lo)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, seed_hi)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, seq_pos)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, subseq)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, rnd)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.argmax_part_val)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.argmax_part_id)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.argmax_part_valid)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.pivot_part_sums)).ok()) return r;
        uint64_t cid = 0;
        const bool do_patch = patcher_active(patcher);
        if (do_patch) {
          auto cr = patcher->next_cmd_id(patcher->user);
          if (!cr.ok()) return Result<void>::Err(cr.error(), cr.message());
          cid = cr.value();
        }
        if (!(r = detail::launch_1d(internal_exec, k, num_groups, 256u)).ok()) return r;
        if (do_patch) {
          auto reg = [&](uint32_t idx, const uint32_t* ptr) -> Result<void> {
            return ptr ? patcher->register_u32(patcher->user, cid, idx, ptr) : Result<void>::Ok();
          };
          if (!(r = reg(5u, patcher->inv_temp_bits)).ok()) return r;
          if (!(r = reg(6u, patcher->min_p_bits)).ok()) return r;
          if (!(r = reg(7u, patcher->seed_lo)).ok()) return r;
          if (!(r = reg(8u, patcher->seed_hi)).ok()) return r;
          if (!(r = reg(9u, patcher->seq_pos)).ok()) return r;
          if (!(r = reg(10u, patcher->subseq)).ok()) return r;
        }
      }
      // Draw stage 2
      {
        ze_kernel_handle_t k = kd2_res.value();
        uint32_t a = 0u;
        if (!(r = detail::set_arg(k, a++, logits_dev)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, topk_u32)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.pivot_state)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, inv_temp_bits)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, top_p_bits)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, min_p_bits)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, rnd)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.argmax_part_val)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.argmax_part_id)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.argmax_part_valid)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.pivot_part_sums)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, num_groups)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, out_token_dev)).ok()) return r;
        uint64_t cid = 0;
        const bool do_patch = patcher_active(patcher);
        if (do_patch) {
          auto cr = patcher->next_cmd_id(patcher->user);
          if (!cr.ok()) return Result<void>::Err(cr.error(), cr.message());
          cid = cr.value();
        }
        if (!(r = detail::launch_1d(internal_exec, k, 1u, 128u)).ok()) return r;
        if (do_patch) {
          auto reg = [&](uint32_t idx, const uint32_t* ptr) -> Result<void> {
            return ptr ? patcher->register_u32(patcher->user, cid, idx, ptr) : Result<void>::Ok();
          };
          if (!(r = reg(3u, patcher->inv_temp_bits)).ok()) return r;
          if (!(r = reg(4u, patcher->top_p_bits)).ok()) return r;
          if (!(r = reg(5u, patcher->min_p_bits)).ok()) return r;
        }
      }
      // Check stage 1
      {
        ze_kernel_handle_t k = kc1_res.value();
        uint32_t a = 0u;
        if (!(r = detail::set_arg(k, a++, logits_dev)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, vocab_size)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, vocab_map_dev)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, topk_u32)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.pivot_state)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, inv_temp_bits)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, min_p_bits)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.pivot_part_sums)).ok()) return r;
        uint64_t cid = 0;
        const bool do_patch = patcher_active(patcher);
        if (do_patch) {
          auto cr = patcher->next_cmd_id(patcher->user);
          if (!cr.ok()) return Result<void>::Err(cr.error(), cr.message());
          cid = cr.value();
        }
        if (!(r = detail::launch_1d(internal_exec, k, num_groups, 256u)).ok()) return r;
        if (do_patch) {
          auto reg = [&](uint32_t idx, const uint32_t* ptr) -> Result<void> {
            return ptr ? patcher->register_u32(patcher->user, cid, idx, ptr) : Result<void>::Ok();
          };
          if (!(r = reg(5u, patcher->inv_temp_bits)).ok()) return r;
          if (!(r = reg(6u, patcher->min_p_bits)).ok()) return r;
        }
      }
      // Check stage 2
      {
        ze_kernel_handle_t k = kc2_res.value();
        uint32_t a = 0u;
        if (!(r = detail::set_arg(k, a++, topk_u32)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.pivot_state)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, top_p_bits)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, scratch.pivot_part_sums)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, num_groups)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, is_last)).ok()) return r;
        if (!(r = detail::set_arg(k, a++, out_token_dev)).ok()) return r;
        uint64_t cid = 0;
        const bool do_patch = patcher_active(patcher) && (patcher->top_p_bits != nullptr);
        if (do_patch) {
          auto cr = patcher->next_cmd_id(patcher->user);
          if (!cr.ok()) return Result<void>::Err(cr.error(), cr.message());
          cid = cr.value();
        }
        if (!(r = detail::launch_1d(is_last ? exec : internal_exec, k, 1u, 128u)).ok()) return r;
        if (do_patch) {
          if (!(r = patcher->register_u32(patcher->user, cid, 2u, patcher->top_p_bits)).ok()) {
            return r;
          }
        }
      }
    }
    return Result<void>::Ok();
  }

  // Legacy 2-stage full-vocab Gumbel-max fallback when ARCJET_TOKEN_SELECT_DUAL_PIVOT=0.

  {
    auto kg1_res = exec.modules->get_kernel(kTokenSelectModuleName, "token_select_gumbel_stage1");
    if (!kg1_res.ok()) return Result<void>::Err(kg1_res.error(), kg1_res.message());
    ze_kernel_handle_t kg1 = kg1_res.value();
    uint32_t a = 0u;
    r = detail::set_arg(kg1, a++, logits_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(kg1, a++, vocab_size);
    if (!r.ok()) return r;
    r = detail::set_arg(kg1, a++, vocab_map_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(kg1, a++, topk_u32);
    if (!r.ok()) return r;
    r = detail::set_arg(kg1, a++, scratch.radix_state);
    if (!r.ok()) return r;
    r = detail::set_arg(kg1, a++, inv_temp_bits);   // arg 5
    if (!r.ok()) return r;
    r = detail::set_arg(kg1, a++, seed_lo);         // arg 6
    if (!r.ok()) return r;
    r = detail::set_arg(kg1, a++, seed_hi);         // arg 7
    if (!r.ok()) return r;
    r = detail::set_arg(kg1, a++, seq_pos);         // arg 8
    if (!r.ok()) return r;
    r = detail::set_arg(kg1, a++, subseq);          // arg 9
    if (!r.ok()) return r;
    r = detail::set_arg(kg1, a++, scratch.argmax_part_val);
    if (!r.ok()) return r;
    r = detail::set_arg(kg1, a++, scratch.argmax_part_id);
    if (!r.ok()) return r;
    r = detail::set_arg(kg1, a++, scratch.argmax_part_valid);
    if (!r.ok()) return r;

    uint64_t cid = 0;
    const bool do_patch = patcher_active(patcher);
    if (do_patch) {
      auto cr = patcher->next_cmd_id(patcher->user);
      if (!cr.ok()) return Result<void>::Err(cr.error(), cr.message());
      cid = cr.value();
    }
    r = detail::launch_1d(internal_exec, kg1, num_groups, 256u);
    if (!r.ok()) return r;
    if (do_patch) {
      auto reg = [&](uint32_t idx, const uint32_t* ptr) -> Result<void> {
        if (!ptr) return Result<void>::Ok();
        return patcher->register_u32(patcher->user, cid, idx, ptr);
      };
      if (!(r = reg(5u, patcher->inv_temp_bits)).ok()) return r;
      if (!(r = reg(6u, patcher->seed_lo)).ok()) return r;
      if (!(r = reg(7u, patcher->seed_hi)).ok()) return r;
      if (!(r = reg(8u, patcher->seq_pos)).ok()) return r;
      if (!(r = reg(9u, patcher->subseq)).ok()) return r;
    }
  }

  {
    auto kg2_res = exec.modules->get_kernel(kTokenSelectModuleName, "token_select_gumbel_stage2");
    if (!kg2_res.ok()) return Result<void>::Err(kg2_res.error(), kg2_res.message());
    ze_kernel_handle_t kg2 = kg2_res.value();
    uint32_t a = 0u;
    r = detail::set_arg(kg2, a++, scratch.radix_state);
    if (!r.ok()) return r;
    r = detail::set_arg(kg2, a++, scratch.argmax_part_val);
    if (!r.ok()) return r;
    r = detail::set_arg(kg2, a++, scratch.argmax_part_id);
    if (!r.ok()) return r;
    r = detail::set_arg(kg2, a++, scratch.argmax_part_valid);
    if (!r.ok()) return r;
    r = detail::set_arg(kg2, a++, num_groups);
    if (!r.ok()) return r;
    r = detail::set_arg(kg2, a++, out_token_dev);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, kg2, 1u, 128u);
  }
#endif
}

Result<void> token_select_update_dynamic_w4_rows(const XeExecContext& exec,
                                                 const QuantMatrixView& src_w8_head,
                                                 const QuantMatrixView& dst_w4_head,
                                                 uint32_t* draft_vocab_map_dev,
                                                 const DynamicW4RowUpdate* updates_dev,
                                                 uint32_t num_updates,
                                                 uint32_t launch_groups,
                                                 const TokenSelectMutablePatcher* patcher) {
  if (num_updates == 0u && launch_groups == 0u) return Result<void>::Ok();
  if (!exec.modules || !src_w8_head.data || !dst_w4_head.data || !draft_vocab_map_dev ||
      !updates_dev || src_w8_head.cols == 0u || src_w8_head.cols != dst_w4_head.cols ||
      (src_w8_head.cols % 32u) != 0u ||
      (src_w8_head.dtype != ArcjetDType::W8_XE && src_w8_head.dtype != ArcjetDType::Q8_0_XE) ||
      dst_w4_head.dtype != ArcjetDType::W4_XE || dst_w4_head.group_size != 32u ||
      dst_w4_head.has_zero_point) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "token_select_update_dynamic_w4_rows: invalid matrix views");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)patcher;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const uint32_t cols = src_w8_head.cols;
  const uint32_t src_gs =
      (src_w8_head.dtype == ArcjetDType::Q8_0_XE || src_w8_head.group_size == 0u)
          ? 32u
          : static_cast<uint32_t>(src_w8_head.group_size);
  if ((src_gs % 32u) != 0u || (cols % src_gs) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "token_select_update_dynamic_w4_rows: unsupported W8 group_size");
  }

  const uint64_t src_nb_cnt = (static_cast<uint64_t>(src_w8_head.rows) + 7ULL) / 8ULL;
  const uint64_t dst_nb_cnt = (static_cast<uint64_t>(dst_w4_head.rows) + 7ULL) / 8ULL;
  const uint64_t kb32 = static_cast<uint64_t>(cols) / 32ULL;
  const uint64_t src_p2_off = src_nb_cnt * kb32 * 256ULL;
  const uint64_t dst_p2_off = dst_nb_cnt * kb32 * 128ULL;

  const auto* src_base = static_cast<const uint8_t*>(src_w8_head.data);
  auto* dst_base = static_cast<uint8_t*>(const_cast<void*>(dst_w4_head.data));

  const auto* src_p1 = reinterpret_cast<const uint32_t*>(src_base);
  const auto* src_p2 = reinterpret_cast<const uint16_t*>(src_base + src_p2_off);
  auto* dst_p1 = reinterpret_cast<uint32_t*>(dst_base);
  auto* dst_p2 = reinterpret_cast<uint16_t*>(dst_base + dst_p2_off);

  auto kres =
      exec.modules->get_kernel(kTokenSelectModuleName, "token_select_update_dynamic_w4_rows");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, src_p1);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, src_p2);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, src_w8_head.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, cols);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, src_gs);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, dst_p1);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, dst_p2);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, draft_vocab_map_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, dst_w4_head.rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, updates_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_updates);
  if (!r.ok()) return r;

  const bool want_patch = patcher && patcher->next_cmd_id && patcher->register_u32 &&
                          (patcher->num_updates != nullptr);
  uint64_t cmd_id = 0ULL;
  if (want_patch) {
    auto cid = patcher->next_cmd_id(patcher->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
  }
  const uint32_t gx = (launch_groups > 0u) ? launch_groups : num_updates;
  r = detail::launch_1d(exec, k, gx, 64u);
  if (!r.ok()) return r;
  if (want_patch) {
    r = patcher->register_u32(patcher->user, cmd_id, 10u, patcher->num_updates);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

uint32_t token_select_sample_cpu_ref(const float* logits,
                                     uint32_t vocab_size,
                                     float temperature,
                                     uint32_t top_k,
                                     float top_p,
                                     uint64_t seed64,
                                     uint32_t seq_pos,
                                     uint32_t subseq,
                                     const uint32_t* vocab_map,
                                     TokenSelectTopKOutput* out_active_probs,
                                     float min_p,
                                     bool use_dual_pivot) noexcept {
  if (out_active_probs) *out_active_probs = TokenSelectTopKOutput{};
  if (!logits || vocab_size == 0u) return kTokenSelectInvalidId;

  const auto is_unmasked = [&](uint32_t idx) noexcept -> bool {
    return (vocab_map == nullptr) || (vocab_map[idx] != kTokenSelectInvalidId);
  };

  // Collect valid (> -Inf, non-NaN, unmasked) candidates for top-256 selection.
  TokenSelectCandidate stack_buf[512];
  std::vector<TokenSelectCandidate> heap_buf;
  TokenSelectCandidate* valid_ptr = stack_buf;
  if (vocab_size > 512u) {
    heap_buf.resize(vocab_size);
    valid_ptr = heap_buf.data();
  }
  uint32_t total_valid = 0u;
  for (uint32_t i = 0u; i < vocab_size; ++i) {
    if (!is_unmasked(i)) continue;
    const float v = logits[i];
    if (!std::isnan(v) && v > -std::numeric_limits<float>::infinity()) {
      valid_ptr[total_valid++] = {v, i};
    }
  }

  // Fallback to deterministic argmax if all unmasked logits are -Inf or NaN.
  if (total_valid == 0u) {
    uint32_t best_id = kTokenSelectInvalidId;
    float best_v = 0.0f;
    bool found = false;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
      if (!is_unmasked(i)) continue;
      const float v = logits[i];
      if (std::isnan(v)) continue;
      if (!found || v > best_v) {
        best_v = v;
        best_id = i;
        found = true;
      }
    }
    if (out_active_probs && best_id != kTokenSelectInvalidId) {
      out_active_probs->header.count = 1u;
      out_active_probs->candidates[0] = {1.0f, vocab_map ? vocab_map[best_id] : best_id};
    }
    return best_id;
  }

  const uint32_t actual_k = std::min<uint32_t>(total_valid, kTokenSelectMaxTopK);
  auto cmp = [](const TokenSelectCandidate& a, const TokenSelectCandidate& b) noexcept {
    if (a.logit != b.logit) return a.logit > b.logit;
    return a.id < b.id;
  };
  if (actual_k < total_valid) {
    std::partial_sort(valid_ptr, valid_ptr + actual_k, valid_ptr + total_valid, cmp);
  } else {
    std::sort(valid_ptr, valid_ptr + total_valid, cmp);
  }
  const TokenSelectCandidate* valid = valid_ptr;

  const bool use_wide = (top_k == 0u || top_k > kTokenSelectMaxTopK);
  const uint32_t eff_k =
      (!use_wide && top_k > 0u && top_k < actual_k) ? top_k : actual_k;
  const float max_l = valid[0].logit;
  const uint32_t top0_id = valid[0].id;
  const float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 0.0f;

  if (inv_temp <= 0.0f || top_p <= 0.0f || (!use_wide && eff_k <= 1u) || !std::isfinite(max_l)) {
    if (out_active_probs) {
      out_active_probs->header.count = 1u;
      out_active_probs->header.total_valid = total_valid;
      out_active_probs->candidates[0] = {1.0f, vocab_map ? vocab_map[top0_id] : top0_id};
    }
    return top0_id;
  }

  float w[kTokenSelectMaxTopK]{};
  float pfx[kTokenSelectMaxTopK]{};
  float sum_top = 0.0f;
  for (uint32_t i = 0u; i < eff_k; ++i) {
    const float wr = std::exp((valid[i].logit - max_l) * inv_temp);
    w[i] = (i == 0u || !(min_p > 0.0f) || wr >= min_p) ? wr : 0.0f;
    sum_top += w[i];
    pfx[i] = sum_top;
  }
  if (!(sum_top > 0.0f) || !std::isfinite(sum_top)) {
    if (out_active_probs) {
      out_active_probs->header.count = 1u;
      out_active_probs->header.total_valid = total_valid;
      out_active_probs->candidates[0] = {1.0f, vocab_map ? vocab_map[top0_id] : top0_id};
    }
    return top0_id;
  }

  const uint32_t seed_lo = static_cast<uint32_t>(seed64);
  const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);

  float denom = sum_top;
  if (use_wide) {
    float z_hi = 0.0f;
    float z_lo = 0.0f;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
      if (!is_unmasked(i)) continue;
      const float v = logits[i];
      if (!std::isnan(v) && v > -std::numeric_limits<float>::infinity()) {
        const float p = std::exp((v - max_l) * inv_temp);
        cpu_twosum_add(z_hi, z_lo, p, 0.0f, &z_hi, &z_lo);
      }
    }
    const float z_all = z_hi + z_lo;
    const float last_w = std::exp((valid[actual_k - 1u].logit - max_l) * inv_temp);
    const bool minp_fit_256 = (min_p > 0.0f && last_w < min_p);
    const bool all_fit_256 =
        (actual_k == total_valid || minp_fit_256) && (top_k == 0u || top_k >= actual_k);
    const bool nucleus_in_256 = (top_k == 0u && !(min_p > 0.0f) && top_p > 0.0f && top_p < 1.0f &&
                                 z_all > 0.0f && std::isfinite(z_all) && sum_top >= top_p * z_all);
    if (all_fit_256) {
      denom = sum_top;
    } else if (nucleus_in_256) {
      denom = z_all;
    } else if (use_dual_pivot || min_p > 0.0f ||
               (std::getenv("ARCJET_TOKEN_SELECT_DUAL_PIVOT") != nullptr &&
                token_select_dual_pivot_enabled())) {
      // Exact FlashInfer Dual-Pivot Rejection Sampling (strict total-order (w, -idx) tie handling,
      // bit-exact mirror of GPU pivot kernels).
      float low_w = (min_p > 0.0f) ? min_p : 0.0f;
      uint32_t low_id = 0xFFFFFFFFu;
      float high_w = 1.0f;
      float z_minp = z_all;
      if (min_p > 0.0f) {
        double zs = 0.0;
        for (uint32_t idx = 0u; idx < vocab_size; ++idx) {
          if (!is_unmasked(idx)) continue;
          const float v = logits[idx];
          if (std::isnan(v) || v <= -std::numeric_limits<float>::infinity()) continue;
          const float wi = std::exp((v - max_l) * inv_temp);
          if (idx == top0_id || wi >= min_p) zs += static_cast<double>(wi);
        }
        z_minp = static_cast<float>(zs);
      }
      const float thresh = top_p * z_minp;
      constexpr uint32_t kMaxRounds = 16u;
      for (uint32_t rnd_idx = 0u; rnd_idx < kMaxRounds; ++rnd_idx) {
        uint32_t best_id = top0_id;
        float best_score = -std::numeric_limits<float>::infinity();
        bool found = false;
        for (uint32_t idx = 0u; idx < vocab_size; ++idx) {
          if (!is_unmasked(idx)) continue;
          const float v = logits[idx];
          if (std::isnan(v) || v <= -std::numeric_limits<float>::infinity()) continue;
          const float wi = std::exp((v - max_l) * inv_temp);
          const bool pass_minp = (idx == top0_id || !(min_p > 0.0f) || wi >= min_p);
          const bool in_order = (wi > low_w) || (wi == low_w && idx < low_id);
          const bool eligible =
              (rnd_idx == 0u) ? (pass_minp && wi > 0.0f) : (pass_minp && in_order && wi > 0.0f);
          if (!eligible) continue;
          const auto rnd = philox4x32_10(seed_lo, seed_hi, seq_pos, subseq, idx, 1u + rnd_idx);
          const float u = philox_uniform_01(rnd.v[0]);
          const float score = (v - max_l) * inv_temp - std::log(-std::log(u));
          if (!found || score > best_score || (score == best_score && idx < best_id)) {
            best_score = score;
            best_id = idx;
            found = true;
          }
        }
        if (!found || !(top_p > 0.0f && top_p < 1.0f)) {
          return best_id;
        }
        const float p1 = std::exp((logits[best_id] - max_l) * inv_temp);
        const float p2 = 0.5f * (p1 + high_w);
        double mass_ahead_p1 = 0.0;
        double mass_strict_p1 = 0.0;
        double mass_strict_p2 = 0.0;
        for (uint32_t idx = 0u; idx < vocab_size; ++idx) {
          if (!is_unmasked(idx)) continue;
          const float v = logits[idx];
          if (std::isnan(v) || v <= -std::numeric_limits<float>::infinity()) continue;
          const float wi = std::exp((v - max_l) * inv_temp);
          if (idx != top0_id && min_p > 0.0f && wi < min_p) continue;
          if (wi > p1) {
            mass_strict_p1 += static_cast<double>(wi);
            mass_ahead_p1 += static_cast<double>(wi);
          } else if (wi == p1 && idx < best_id) {
            mass_ahead_p1 += static_cast<double>(wi);
          }
          if (wi > p2) mass_strict_p2 += static_cast<double>(wi);
        }
        if (static_cast<float>(mass_ahead_p1) < thresh) {
          return best_id;
        }
        if (static_cast<float>(mass_strict_p2) >= thresh) {
          low_w = p2;
          low_id = 0u;
        } else if (static_cast<float>(mass_strict_p1) >= thresh) {
          low_w = p1;
          low_id = 0u;
          high_w = p2;
        } else {
          // Cutoff lies inside tied plateau w == p1: keep {w > p1} U {w == p1 && idx < best_id}!
          low_w = p1;
          low_id = best_id;
          high_w = p1;
        }
      }
      return top0_id;
    } else {
      // Legacy full-vocab Gumbel-max fallback when ARCJET_TOKEN_SELECT_DUAL_PIVOT=0.
      uint32_t best_id = top0_id;
      float best_score = -std::numeric_limits<float>::infinity();
      bool found = false;
      for (uint32_t idx = 0u; idx < vocab_size; ++idx) {
        if (!is_unmasked(idx)) continue;
        const float v = logits[idx];
        if (std::isnan(v) || v <= -std::numeric_limits<float>::infinity()) continue;
        const auto rnd = philox4x32_10(seed_lo, seed_hi, seq_pos, subseq, idx, 1u);
        const float u = philox_uniform_01(rnd.v[0]);
        const float score = (v - max_l) * inv_temp - std::log(-std::log(u));
        if (!found || score > best_score || (score == best_score && idx < best_id)) {
          best_score = score;
          best_id = idx;
          found = true;
        }
      }
      return best_id;
    }
  }

  uint32_t active = eff_k;
  if (top_p > 0.0f && top_p < 1.0f) {
    const float thresh = top_p * denom;
    for (uint32_t i = 0u; i < eff_k; ++i) {
      if (pfx[i] >= thresh) {
        active = i + 1u;
        break;
      }
    }
  }

  const float active_sum = pfx[active - 1u];
  const auto rnd = philox4x32_10(seed_lo, seed_hi, seq_pos, subseq, 0u, 0u);
  const float r_draw = philox_uniform_01(rnd.v[0]) * active_sum;
  uint32_t chosen_slot = active - 1u;
  for (uint32_t i = 0u; i < active; ++i) {
    if (pfx[i] >= r_draw) {
      chosen_slot = i;
      break;
    }
  }

  if (out_active_probs) {
    out_active_probs->header.count = active;
    out_active_probs->header.total_valid = total_valid;
    for (uint32_t i = 0u; i < active; ++i) {
      const uint32_t raw_id = valid[i].id;
      out_active_probs->candidates[i] = {w[i] / active_sum,
                                         vocab_map ? vocab_map[raw_id] : raw_id};
    }
  }
  return valid[chosen_slot].id;
}

}  // namespace arcjet::xe::gemv
