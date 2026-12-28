#include "test_harness.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "sampler.h"
#include "xe_token_select.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

namespace {

using arcjet::server::Sampler;
using arcjet::server::SamplingParams;
using arcjet::server::TokenCandidate;
using namespace arcjet::xe::gemv;

struct SelectGpuEnv {
  arcjet::runtime::ZeContext ctx;
  arcjet::runtime::ZeModuleCache modules;
  arcjet::runtime::ZeArenaAllocator alloc;
  arcjet::xe::XeExecContext exec{};
  TokenSelectScratch scratch{};

  ~SelectGpuEnv() {
    token_select_free_scratch(&ctx, scratch);
  }

  void init() {
    ASSERT_TRUE(ctx.init().ok());
    ASSERT_TRUE(modules.init(&ctx).ok());
    ASSERT_TRUE(alloc.init(&ctx, 1ULL * 1024 * 1024 * 1024).ok());
    exec.ctx = &ctx;
    exec.modules = &modules;
    exec.cmd_list = ctx.primary_cmd_list();
    exec.auto_barrier = true;
    ASSERT_TRUE(token_select_init(exec).ok());
    ASSERT_TRUE(token_select_alloc_scratch(&ctx, scratch).ok());
  }

  TokenSelectGreedyResult run_argmax(const float* logits_dev, uint32_t vocab_size) {
    ASSERT_TRUE(ctx.reset_cmd_list().ok());
    ASSERT_TRUE(token_select_argmax(exec, logits_dev, vocab_size, scratch).ok());
    ASSERT_TRUE(ctx.submit_and_sync().ok());
    TokenSelectGreedyResult res{};
    ASSERT_TRUE(alloc.download_from_device(&res, scratch.greedy_out_dev, sizeof(res)).ok());
    return res;
  }

  TokenSelectTopKOutput run_topk(const float* logits_dev, uint32_t vocab_size, uint32_t top_k,
                                 bool compute_z_all = false, float inv_temp = 1.0f) {
    ASSERT_TRUE(ctx.reset_cmd_list().ok());
    ASSERT_TRUE(
        token_select_topk(exec, logits_dev, vocab_size, top_k, scratch, compute_z_all, inv_temp)
            .ok());
    ASSERT_TRUE(ctx.submit_and_sync().ok());
    TokenSelectTopKOutput out{};
    const size_t copy_bytes = token_select_topk_copy_bytes(top_k);
    ASSERT_TRUE(alloc.download_from_device(&out, scratch.topk_out_dev, copy_bytes).ok());
    return out;
  }
};

std::vector<TokenCandidate> host_topk_reference(const std::vector<float>& logits, uint32_t top_k) {
  std::vector<TokenCandidate> valid;
  valid.reserve(logits.size());
  for (uint32_t i = 0; i < static_cast<uint32_t>(logits.size()); ++i) {
    const float v = logits[i];
    if (!std::isnan(v) && v > -std::numeric_limits<float>::infinity()) {
      valid.push_back({v, i});
    }
  }
  const size_t keep = std::min<size_t>(valid.size(), top_k);
  if (keep < valid.size()) {
    std::partial_sort(valid.begin(), valid.begin() + static_cast<ptrdiff_t>(keep), valid.end(),
                      [](const TokenCandidate& a, const TokenCandidate& b) {
                        if (a.logit != b.logit) return a.logit > b.logit;
                        return a.id < b.id;
                      });
    valid.resize(keep);
  } else {
    std::sort(valid.begin(), valid.end(), [](const TokenCandidate& a, const TokenCandidate& b) {
      if (a.logit != b.logit) return a.logit > b.logit;
      return a.id < b.id;
    });
  }
  return valid;
}

}  // namespace

ARCJET_TEST(token_select_zero_grf_spills) {
  SelectGpuEnv env;
  env.init();

  const char* kNames[] = {
      "token_select_argmax_stage1",
      "token_select_argmax_stage2",
      "token_select_radix_reset",
      "token_select_radix_hist",
      "token_select_radix_step",
      "token_select_radix_gather",
      "token_select_radix_finalize",
      "token_select_exp_sum_stage1",
      "token_select_exp_sum_stage2",
      "token_select_remap_u32",
      "token_select_sample_topk_kernel",
      "token_select_gumbel_stage1",
      "token_select_gumbel_stage2",
      "token_select_update_dynamic_w4_rows",
  };
  for (const char* name : kNames) {
    auto kr = env.modules.get_kernel("xe_token_select", name);
    ASSERT_TRUE(kr.ok());
    ze_kernel_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    const ze_result_t rc = zeKernelGetProperties(kr.value(), &props);
    ASSERT_EQ(rc, ZE_RESULT_SUCCESS);
    std::printf("[TOKEN-SELECT-KERNEL] %-30s | localMem=%u B | privateMem=%u B | spillMem=%u B\n",
                name, props.localMemSize, props.privateMemSize, props.spillMemSize);
    ASSERT_EQ(props.spillMemSize, uint32_t(0));
  }
}

ARCJET_TEST(token_select_argmax_exact_edges_and_vocab248320) {
  SelectGpuEnv env;
  env.init();

  constexpr uint32_t kVocab = 248320u;
  void* logits_dev = env.alloc.alloc_device_arena(static_cast<size_t>(kVocab) * sizeof(float)).value();
  auto* logits_f = static_cast<float*>(logits_dev);

  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  const float ninf = -std::numeric_limits<float>::infinity();
  const float pinf = std::numeric_limits<float>::infinity();

  Sampler host_sampler(1);
  SamplingParams greedy{};
  greedy.temperature = 0.0f;

  // 1. Random vocab=248,320 with cross-WG tie (lowest ID must win)
  {
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-20.0f, 15.0f);
    std::vector<float> h(kVocab);
    for (auto& v : h) v = dist(rng);
    h[199999] = 19.75f;
    h[4097] = 19.75f;
    h[248319] = 19.75f;
    h[0] = nan_v;
    h[100] = nan_v;
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h.data(), h.size() * sizeof(float)).ok());
    const auto g = env.run_argmax(logits_f, kVocab);
    const auto ref = host_sampler.sample(h, greedy);
    ASSERT_TRUE(ref.ok());
    ASSERT_EQ(g.token_id, uint32_t(4097));
    ASSERT_EQ(g.token_id, ref.value());
    ASSERT_EQ(g.max_logit, 19.75f);
  }

  // 2. All negative logits
  {
    std::vector<float> h(kVocab, -1000.0f);
    h[123456] = -0.125f;
    h[200000] = -0.125f;
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h.data(), h.size() * sizeof(float)).ok());
    const auto g = env.run_argmax(logits_f, kVocab);
    ASSERT_EQ(g.token_id, uint32_t(123456));
    ASSERT_EQ(g.max_logit, -0.125f);
  }

  // 3. -0.0f vs +0.0f tie -> lowest index wins
  {
    std::vector<float> h(kVocab, -5.0f);
    h[500] = -0.0f;
    h[50000] = +0.0f;
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h.data(), h.size() * sizeof(float)).ok());
    const auto g = env.run_argmax(logits_f, kVocab);
    const auto ref = host_sampler.sample(h, greedy);
    ASSERT_TRUE(ref.ok());
    ASSERT_EQ(g.token_id, uint32_t(500));
    ASSERT_EQ(g.token_id, ref.value());
  }

  // 4. All NaN -> kTokenSelectInvalidId
  {
    std::vector<float> h(kVocab, nan_v);
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h.data(), h.size() * sizeof(float)).ok());
    const auto g = env.run_argmax(logits_f, kVocab);
    ASSERT_EQ(g.token_id, kTokenSelectInvalidId);
  }

  // 5. All NaN + -Inf -> lowest -Inf index wins; +Inf beats everything
  {
    std::vector<float> h(kVocab, nan_v);
    h[77777] = ninf;
    h[88888] = ninf;
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h.data(), h.size() * sizeof(float)).ok());
    const auto g = env.run_argmax(logits_f, kVocab);
    const auto ref = host_sampler.sample(h, greedy);
    ASSERT_TRUE(ref.ok());
    ASSERT_EQ(g.token_id, uint32_t(77777));
    ASSERT_EQ(g.token_id, ref.value());

    h[150000] = 9999.0f;
    h[240000] = pinf;
    h[12345] = pinf;
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h.data(), h.size() * sizeof(float)).ok());
    const auto g2 = env.run_argmax(logits_f, kVocab);
    const auto ref2 = host_sampler.sample(h, greedy);
    ASSERT_TRUE(ref2.ok());
    ASSERT_EQ(g2.token_id, uint32_t(12345));
    ASSERT_EQ(g2.token_id, ref2.value());
  }

  // 6. Small & non-multiple-of-4 vocab sizes
  for (uint32_t vlen : {1u, 3u, 7u, 17u, 257u, 4099u}) {
    std::vector<float> h(vlen);
    for (uint32_t i = 0; i < vlen; ++i) h[i] = -static_cast<float>(vlen - i);
    h[vlen / 2u] = 42.5f;
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h.data(), h.size() * sizeof(float)).ok());
    const auto g = env.run_argmax(logits_f, vlen);
    ASSERT_EQ(g.token_id, vlen / 2u);
    ASSERT_EQ(g.max_logit, 42.5f);
  }

  env.alloc.free_device_arena(logits_dev);
}

ARCJET_TEST(token_select_topk_exact_edges_and_ties) {
  SelectGpuEnv env;
  env.init();

  constexpr uint32_t kVocab = 248320u;
  void* logits_dev = env.alloc.alloc_device_arena(static_cast<size_t>(kVocab) * sizeof(float)).value();
  auto* logits_f = static_cast<float*>(logits_dev);

  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  const float ninf = -std::numeric_limits<float>::infinity();
  const float pinf = std::numeric_limits<float>::infinity();

  // 1. Random vocab=248,320 across top_k = 1, 20, 40, 256
  {
    std::mt19937 rng(2026u);
    std::normal_distribution<float> nd(0.0f, 4.0f);
    std::vector<float> h(kVocab);
    for (auto& v : h) v = nd(rng);
    h[11] = nan_v;
    h[22] = ninf;
    h[3333] = 22.5f;
    h[123456] = 22.5f;
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h.data(), h.size() * sizeof(float)).ok());

    for (uint32_t k : {1u, 20u, 40u, 256u}) {
      const auto out = env.run_topk(logits_f, kVocab, k);
      const auto ref = host_topk_reference(h, k);
      ASSERT_EQ(out.header.count, static_cast<uint32_t>(ref.size()));
      ASSERT_EQ(out.header.total_valid, kVocab - 2u);
      for (uint32_t i = 0; i < k; ++i) {
        ASSERT_EQ(out.candidates[i].id, ref[i].id);
        ASSERT_EQ(out.candidates[i].logit, ref[i].logit);
      }
    }
  }

  // 2. Extreme tie: ALL 248,320 logits identical (-0.0f and +0.0f interleaved) -> IDs 0..39
  {
    std::vector<float> h(kVocab);
    for (uint32_t i = 0; i < kVocab; ++i) h[i] = (i & 1u) ? -0.0f : +0.0f;
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h.data(), h.size() * sizeof(float)).ok());
    const auto out = env.run_topk(logits_f, kVocab, 40u);
    ASSERT_EQ(out.header.count, uint32_t(40));
    ASSERT_EQ(out.header.total_valid, kVocab);
    for (uint32_t i = 0; i < 40u; ++i) {
      ASSERT_EQ(out.candidates[i].id, i);
      ASSERT_EQ(out.candidates[i].logit, 0.0f);
    }
  }

  // 3. Boundary ties: 15 strictly greater + 50,000 tied at threshold -> exact lowest 25 tied IDs
  {
    std::vector<float> h(kVocab, -10.0f);
    for (uint32_t i = 10000u; i < 60000u; ++i) h[i] = 5.0f;
    for (uint32_t j = 0; j < 15u; ++j) h[200000u + j * 100u] = 6.0f + static_cast<float>(j) * 0.25f;
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h.data(), h.size() * sizeof(float)).ok());
    const auto out = env.run_topk(logits_f, kVocab, 40u);
    const auto ref = host_topk_reference(h, 40u);
    ASSERT_EQ(out.header.count, uint32_t(40));
    for (uint32_t i = 0; i < 40u; ++i) {
      ASSERT_EQ(out.candidates[i].id, ref[i].id);
      ASSERT_EQ(out.candidates[i].logit, ref[i].logit);
    }
  }

  // 4. Fewer valid logits than top_k, plus +Inf, plus all invalid
  {
    std::vector<float> h(kVocab, ninf);
    h[10] = nan_v;
    h[500] = -3.0f;
    h[90000] = pinf;
    h[12] = 1.5f;
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h.data(), h.size() * sizeof(float)).ok());
    const auto out = env.run_topk(logits_f, kVocab, 40u);
    ASSERT_EQ(out.header.count, uint32_t(3));
    ASSERT_EQ(out.header.total_valid, uint32_t(3));
    ASSERT_EQ(out.candidates[0].id, uint32_t(90000));
    ASSERT_TRUE(std::isinf(out.candidates[0].logit) && out.candidates[0].logit > 0.0f);
    ASSERT_EQ(out.candidates[1].id, uint32_t(12));
    ASSERT_EQ(out.candidates[2].id, uint32_t(500));

    std::fill(h.begin(), h.end(), nan_v);
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h.data(), h.size() * sizeof(float)).ok());
    const auto out_empty = env.run_topk(logits_f, kVocab, 40u);
    ASSERT_EQ(out_empty.header.count, uint32_t(0));
    ASSERT_EQ(out_empty.header.total_valid, uint32_t(0));
  }

  env.alloc.free_device_arena(logits_dev);
}

ARCJET_TEST(token_select_128_step_fixed_seed_parity_vocab248320) {
  SelectGpuEnv env;
  env.init();

  constexpr uint32_t kVocab = 248320u;
  constexpr uint32_t kSteps = 128u;
  void* logits_dev = env.alloc.alloc_device_arena(static_cast<size_t>(kVocab) * sizeof(float)).value();
  auto* logits_f = static_cast<float*>(logits_dev);

  std::mt19937 gen(1337u);
  std::normal_distribution<float> bg(-4.0f, 1.5f);

  SamplingParams greedy_p{};
  greedy_p.temperature = 0.0f;

  SamplingParams topk_p{};
  topk_p.temperature = 1.0f;
  topk_p.top_k = 40u;
  topk_p.top_p = 0.95f;

  SamplingParams topp_only_p{};
  topp_only_p.temperature = 1.0f;
  topp_only_p.top_k = 0u;
  topp_only_p.top_p = 0.95f;

  Sampler host_greedy(1), host_topk(99999ULL), gpu_topk(99999ULL), host_topp(54321ULL),
      gpu_topp(54321ULL);

  std::vector<float> h(kVocab);
  // Pre-fill realistic background once, then perturb top peaks + deterministic slice each step.
  for (auto& v : h) v = bg(gen);

  for (uint32_t step = 0; step < kSteps; ++step) {
    // Perturb 64 realistic LLM-like peak logits (gap ~20 above background, matching Qwen4 logits)
    for (uint32_t j = 0; j < 64u; ++j) {
      const uint32_t idx = (step * 1999u + j * 3877u) % kVocab;
      h[idx] = 16.0f - 0.18f * static_cast<float>(j) + 0.05f * static_cast<float>((step + j) & 7u);
    }
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h.data(), h.size() * sizeof(float)).ok());

    // 1. Greedy exact match
    const auto g_gpu = env.run_argmax(logits_f, kVocab);
    const auto g_host = host_greedy.sample(h, greedy_p);
    ASSERT_TRUE(g_host.ok());
    ASSERT_EQ(g_gpu.token_id, g_host.value());

    // 2. Fixed-seed sampled (temp=1.0, top_k=40, top_p=0.95) exact match
    const auto tk_out = env.run_topk(logits_f, kVocab, topk_p.top_k);
    std::vector<TokenCandidate> cands(tk_out.header.count);
    for (uint32_t i = 0; i < tk_out.header.count; ++i) {
      cands[i] = {tk_out.candidates[i].logit, tk_out.candidates[i].id};
    }
    const auto s_gpu = gpu_topk.sample_candidates(cands, topk_p, /*already_sorted=*/true);
    const auto s_host = host_topk.sample(h, topk_p);
    ASSERT_TRUE(s_gpu.ok());
    ASSERT_TRUE(s_host.ok());
    ASSERT_EQ(s_gpu.value(), s_host.value());

    // 3. Fixed-seed nucleus-only (temp=1.0, top_k=0, top_p=0.95) with on-device Z_all
    const auto tp_out =
        env.run_topk(logits_f, kVocab, kTokenSelectMaxTopK, /*compute_z_all=*/true, 1.0f);
    std::vector<TokenCandidate> cands256(tp_out.header.count);
    for (uint32_t i = 0; i < tp_out.header.count; ++i) {
      cands256[i] = {tp_out.candidates[i].logit, tp_out.candidates[i].id};
    }
    const double z_est =
        static_cast<double>(tp_out.header.z_all_hi) + static_cast<double>(tp_out.header.z_all_lo);
    const auto sp_gpu = gpu_topp.sample_candidates_with_z(cands256, topp_only_p, z_est, 1e-4);
    const auto sp_host = host_topp.sample(h, topp_only_p);
    ASSERT_TRUE(sp_gpu.ok());
    ASSERT_TRUE(sp_host.ok());
    ASSERT_EQ(sp_gpu.value(), sp_host.value());

    // Reset peaks back to background so next step has fresh peaks
    for (uint32_t j = 0; j < 64u; ++j) {
      const uint32_t idx = (step * 1999u + j * 3877u) % kVocab;
      h[idx] = -4.0f;
    }
  }

  // 4. Verify lossless fallback on flat/high-entropy distribution where top-256 < 95% mass
  {
    std::vector<float> flat(kVocab, 0.0f);
    ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, flat.data(), flat.size() * sizeof(float)).ok());
    const auto tp_out =
        env.run_topk(logits_f, kVocab, kTokenSelectMaxTopK, /*compute_z_all=*/true, 1.0f);
    std::vector<TokenCandidate> cands256(tp_out.header.count);
    for (uint32_t i = 0; i < tp_out.header.count; ++i) {
      cands256[i] = {tp_out.candidates[i].logit, tp_out.candidates[i].id};
    }
    const double z_est =
        static_cast<double>(tp_out.header.z_all_hi) + static_cast<double>(tp_out.header.z_all_lo);
    const auto sp_fb = gpu_topp.sample_candidates_with_z(cands256, topp_only_p, z_est, 1e-4);
    ASSERT_TRUE(!sp_fb.ok());
    ASSERT_EQ(static_cast<int>(sp_fb.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
    // RNG must remain untouched by failed speculative check so full fallback matches host exactly
    const auto r_host = host_topp.sample(flat, topp_only_p);
    const auto r_gpu_fb = gpu_topp.sample(flat, topp_only_p);
    ASSERT_TRUE(r_host.ok());
    ASSERT_TRUE(r_gpu_fb.ok());
    ASSERT_EQ(r_gpu_fb.value(), r_host.value());
  }

  std::printf("[TOKEN-SELECT-UNIT] 128/128 exact match PASS on vocab=%u "
              "(greedy, top_k=40+top_p=0.95, top_k=0+top_p=0.95)\n",
              kVocab);
  env.alloc.free_device_arena(logits_dev);
}

ARCJET_TEST(token_select_latency_microbench_vocab248320) {
  SelectGpuEnv env;
  env.init();

  constexpr uint32_t kVocab = 248320u;
  constexpr uint32_t kIters = 64u;
  void* logits_dev = env.alloc.alloc_device_arena(static_cast<size_t>(kVocab) * sizeof(float)).value();
  void* logits_host = env.alloc.alloc_host_handoff(static_cast<size_t>(kVocab) * sizeof(float)).value();
  void* greedy_host = env.alloc.alloc_host_handoff(sizeof(TokenSelectGreedyResult)).value();
  void* topk_host = env.alloc.alloc_host_handoff(sizeof(TokenSelectTopKOutput)).value();
  auto* logits_f = static_cast<float*>(logits_dev);

  std::mt19937 gen(777u);
  std::normal_distribution<float> nd(-3.0f, 2.0f);
  std::vector<float> init_h(kVocab);
  for (auto& v : init_h) v = nd(gen);
  for (uint32_t j = 0; j < 40u; ++j) init_h[j * 1000u] = 12.0f - 0.1f * static_cast<float>(j);
  ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, init_h.data(), init_h.size() * sizeof(float)).ok());

  Sampler s_host(42), s_gpu(42);
  SamplingParams greedy_p{};
  greedy_p.temperature = 0.0f;
  SamplingParams sampled_p{};
  sampled_p.temperature = 1.0f;
  sampled_p.top_k = 40u;
  sampled_p.top_p = 0.95f;

  // Warmup
  (void)env.run_argmax(logits_f, kVocab);
  (void)env.run_topk(logits_f, kVocab, 40u);

  // 1. Host greedy (D2H 993,280 B + CPU scan)
  const auto t0 = std::chrono::steady_clock::now();
  uint32_t sink = 0;
  for (uint32_t it = 0; it < kIters; ++it) {
    ASSERT_TRUE(env.alloc.download_from_device(logits_host, logits_dev, kVocab * sizeof(float)).ok());
    auto r = s_host.sample({static_cast<const float*>(logits_host), kVocab}, greedy_p);
    ASSERT_TRUE(r.ok());
    sink ^= r.value();
  }
  const auto t1 = std::chrono::steady_clock::now();

  // 2. GPU greedy (argmax + 8 B D2H)
  for (uint32_t it = 0; it < kIters; ++it) {
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(token_select_argmax(env.exec, logits_f, kVocab, env.scratch).ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    ASSERT_TRUE(
        env.alloc.download_from_device(greedy_host, env.scratch.greedy_out_dev, 8u).ok());
    sink ^= static_cast<const TokenSelectGreedyResult*>(greedy_host)->token_id;
  }
  const auto t2 = std::chrono::steady_clock::now();

  // 3. Host sampled (D2H 993,280 B + CPU partial_sort over 248,320)
  for (uint32_t it = 0; it < kIters; ++it) {
    ASSERT_TRUE(env.alloc.download_from_device(logits_host, logits_dev, kVocab * sizeof(float)).ok());
    auto r = s_host.sample({static_cast<const float*>(logits_host), kVocab}, sampled_p);
    ASSERT_TRUE(r.ok());
    sink ^= r.value();
  }
  const auto t3 = std::chrono::steady_clock::now();

  // 4. GPU sampled (topk K=40 + 336 B D2H + CPU sample 40 candidates)
  const size_t k40_bytes = token_select_topk_copy_bytes(40u);
  std::vector<TokenCandidate> cands(40u);
  for (uint32_t it = 0; it < kIters; ++it) {
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(token_select_topk(env.exec, logits_f, kVocab, 40u, env.scratch).ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    ASSERT_TRUE(
        env.alloc.download_from_device(topk_host, env.scratch.topk_out_dev, k40_bytes).ok());
    const auto* out = static_cast<const TokenSelectTopKOutput*>(topk_host);
    cands.resize(out->header.count);
    for (uint32_t i = 0; i < out->header.count; ++i) {
      cands[i] = {out->candidates[i].logit, out->candidates[i].id};
    }
    auto r = s_gpu.sample_candidates(cands, sampled_p, /*already_sorted=*/true);
    ASSERT_TRUE(r.ok());
    sink ^= r.value();
  }
  const auto t4 = std::chrono::steady_clock::now();

  const double host_greedy_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
  const double gpu_greedy_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / kIters;
  const double host_samp_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / kIters;
  const double gpu_samp_ms = std::chrono::duration<double, std::milli>(t4 - t3).count() / kIters;

  std::printf("[TOKEN-SELECT-BENCH] vocab=%u (sink=%u)\n"
              "  Greedy  : host(993280 B)=%.3f ms vs gpu(  8 B)=%.3f ms (delta=%.3f ms)\n"
              "  Sampled : host(993280 B)=%.3f ms vs gpu(%zu B)=%.3f ms (delta=%.3f ms)\n",
              kVocab, sink, host_greedy_ms, gpu_greedy_ms, host_greedy_ms - gpu_greedy_ms,
              host_samp_ms, k40_bytes, gpu_samp_ms, host_samp_ms - gpu_samp_ms);

  env.alloc.free_host_handoff(topk_host);
  env.alloc.free_host_handoff(greedy_host);
  env.alloc.free_host_handoff(logits_host);
  env.alloc.free_device_arena(logits_dev);
}

ARCJET_TEST(token_select_t42_philox_sample_and_masked_vocab_parity) {
  SelectGpuEnv env;
  env.init();

  constexpr uint32_t kVocab = 41312u;
  void* logits_dev =
      env.alloc.alloc_device_arena(static_cast<size_t>(kVocab) * sizeof(float)).value();
  void* vmap_dev =
      env.alloc.alloc_device_arena(static_cast<size_t>(kVocab) * sizeof(uint32_t)).value();
  void* out_tok_dev = env.alloc.alloc_device_arena(sizeof(uint32_t)).value();
  void* probs_dev = env.alloc.alloc_device_arena(sizeof(TokenSelectTopKOutput)).value();

  std::mt19937 rng(20261213u);
  std::normal_distribution<float> dist(-2.0f, 3.0f);
  std::vector<float> h_logits(kVocab);
  std::vector<uint32_t> h_vmap(kVocab);
  for (uint32_t i = 0; i < kVocab; ++i) {
    h_logits[i] = dist(rng);
    h_vmap[i] = (i < 40282u) ? (i * 3u) : kTokenSelectInvalidId;
  }
  // Put giant logits on masked dynamic slots [40282..41311] except 2 active OOV entries:
  for (uint32_t i = 40282u; i < kVocab; ++i) h_logits[i] = 50.0f;
  h_vmap[40288u] = 240111u;
  h_logits[40288u] = 14.5f;
  h_vmap[40289u] = 240222u;
  h_logits[40289u] = 14.2f;

  ASSERT_TRUE(env.alloc.upload_to_device(logits_dev, h_logits.data(), kVocab * sizeof(float)).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(vmap_dev, h_vmap.data(), kVocab * sizeof(uint32_t)).ok());

  auto* lf = static_cast<const float*>(logits_dev);
  auto* vm = static_cast<const uint32_t*>(vmap_dev);
  auto* out_u32 = static_cast<uint32_t*>(out_tok_dev);
  auto* probs_ptr = static_cast<TokenSelectTopKOutput*>(probs_dev);

  // 1. Masked greedy argmax must pick 40288 (14.5f), ignoring masked 50.0f slots!
  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(token_select_argmax(env.exec, lf, kVocab, env.scratch, vm).ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());
  TokenSelectGreedyResult gres{};
  ASSERT_TRUE(env.alloc.download_from_device(&gres, env.scratch.greedy_out_dev, sizeof(gres)).ok());
  ASSERT_EQ(gres.token_id, 40288u);

  // 2. Philox on-device sampling exact match with CPU reference across top_k=20 and wide top_k=0
  const uint64_t seed64 = 0xCAFEBABE12345678ULL;
  for (uint32_t tk : {20u, 0u}) {
    for (float tp : {0.95f, 1.0f}) {
      for (uint32_t pos = 0; pos < 16u; ++pos) {
        const bool wide_mode = (tk == 0u);
        ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
        ASSERT_TRUE(token_select_sample(env.exec, lf, kVocab, /*temperature=*/0.7f, tk, tp,
                                        static_cast<uint32_t>(seed64),
                                        static_cast<uint32_t>(seed64 >> 32u), pos, /*subseq=*/0u,
                                        env.scratch, out_u32, wide_mode, vm,
                                        wide_mode ? nullptr : probs_ptr)
                        .ok());
        ASSERT_TRUE(env.ctx.submit_and_sync().ok());
        uint32_t gpu_tok = kTokenSelectInvalidId;
        ASSERT_TRUE(env.alloc.download_from_device(&gpu_tok, out_u32, sizeof(uint32_t)).ok());
        TokenSelectTopKOutput ref_probs{};
        const uint32_t ref_tok = token_select_sample_cpu_ref(
            h_logits.data(), kVocab, 0.7f, tk, tp, seed64, pos, 0u, h_vmap.data(),
            wide_mode ? nullptr : &ref_probs);
        ASSERT_EQ(gpu_tok, ref_tok);
        ASSERT_TRUE(h_vmap[gpu_tok] != kTokenSelectInvalidId);
      }
    }
  }

  env.alloc.free_device_arena(probs_dev);
  env.alloc.free_device_arena(out_tok_dev);
  env.alloc.free_device_arena(vmap_dev);
  env.alloc.free_device_arena(logits_dev);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
