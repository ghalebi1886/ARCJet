#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/repack_xe.h"
#include "xe_mtp_dispatch.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

namespace {

std::vector<float> rand_f32(std::mt19937& rng, size_t n, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

void run_expert_union_dtype_test(arcjet::ArcjetDType dtype,
                                 uint16_t group_size,
                                 uint32_t M,
                                 float tol) {
  constexpr uint32_t E = 16;
  constexpr uint32_t D = 256;
  constexpr uint32_t INTER = 256;
  constexpr uint32_t TOP_K = 4;

  std::mt19937 rng(1000u + static_cast<uint32_t>(dtype) * 31u + M);

  const auto w_gate_src = rand_f32(rng, E * INTER * D, 0.25f);
  const auto w_up_src = rand_f32(rng, E * INTER * D, 0.25f);
  const auto w_down_src = rand_f32(rng, E * D * INTER, 0.25f);
  const auto x_host = rand_f32(rng, M * D, 0.5f);

  // Pack experts and collect exact dequantized FP32 weights for CPU reference
  auto pack_exps = [&](const std::vector<float>& src, uint32_t N, uint32_t K,
                       std::vector<uint8_t>& packed_out, std::vector<float>& deq_out,
                       uint64_t& stride_out) {
    deq_out.resize(static_cast<size_t>(E) * N * K);
    packed_out.clear();
    for (uint32_t e = 0; e < E; ++e) {
      std::vector<uint8_t> pe;
      if (dtype == arcjet::ArcjetDType::FP32) {
        pe.resize(static_cast<size_t>(N) * K * sizeof(float));
        std::memcpy(pe.data(), src.data() + static_cast<size_t>(e) * N * K, pe.size());
        std::memcpy(deq_out.data() + static_cast<size_t>(e) * N * K,
                    src.data() + static_cast<size_t>(e) * N * K, pe.size());
      } else if (dtype == arcjet::ArcjetDType::FP16_XE || dtype == arcjet::ArcjetDType::W8_XE ||
                 dtype == arcjet::ArcjetDType::Q8_0_XE || dtype == arcjet::ArcjetDType::W4_XE) {
        auto r = arcjet::pack::quantize_f32_to_xe(
            dtype, group_size, N, K, src.data() + static_cast<size_t>(e) * N * K, pe);
        ASSERT_TRUE(r.ok());
        ASSERT_TRUE(arcjet::cpu::dequant_matrix(
            dtype, pe.data(), deq_out.data() + static_cast<size_t>(e) * N * K, N, K, group_size,
            false));
      } else {
        // Synthesize valid Xe-Tile K-quant payload with finite FP16 superblock scales
        const size_t nb_cnt = (N + 7u) / 8u;
        const size_t k_pad = (K + 255u) & ~255u;
        const size_t kb32 = k_pad / 32u;
        const size_t kb16 = k_pad / 16u;
        const size_t kb256 = k_pad / 256u;
        const uint16_t fp16_scale = 0x1000u;  // ~2.44e-4 so weights are O(0.1), max_ref ~ O(1)
        if (dtype == arcjet::ArcjetDType::IQ4_XS_XE) {
          const size_t p1 = nb_cnt * kb32 * 128u;
          const size_t p2 = nb_cnt * kb32 * 8u;
          const size_t p3 = nb_cnt * kb256 * 16u;
          pe.resize(p1 + p2 + p3, 0);
          for (size_t i = 0; i < p1; ++i) pe[i] = static_cast<uint8_t>(rng() & 0xFFu);
          for (size_t i = 0; i < p2; ++i) pe[p1 + i] = static_cast<uint8_t>(static_cast<int8_t>((rng() % 21) - 10));
          auto* s3 = reinterpret_cast<uint16_t*>(pe.data() + p1 + p2);
          for (size_t i = 0; i < p3 / 2u; ++i) s3[i] = fp16_scale;
        } else if (dtype == arcjet::ArcjetDType::Q4_K_XE) {
          const size_t p1 = nb_cnt * kb32 * 128u;
          const size_t p2 = nb_cnt * kb32 * 16u;
          const size_t p3 = nb_cnt * kb256 * 32u;
          pe.resize(p1 + p2 + p3, 0);
          for (size_t i = 0; i < p1; ++i) pe[i] = static_cast<uint8_t>(rng() & 0xFFu);
          for (size_t i = 0; i < p2; ++i) pe[p1 + i] = static_cast<uint8_t>(rng() % 16u);
          auto* s3 = reinterpret_cast<uint16_t*>(pe.data() + p1 + p2);
          for (size_t i = 0; i < p3 / 2u; ++i) s3[i] = fp16_scale;
        } else if (dtype == arcjet::ArcjetDType::Q5_K_XE) {
          const size_t p1 = nb_cnt * kb32 * 128u;
          const size_t p2 = nb_cnt * kb32 * 32u;
          const size_t p3 = nb_cnt * kb32 * 16u;
          const size_t p4 = nb_cnt * kb256 * 32u;
          pe.resize(p1 + p2 + p3 + p4, 0);
          for (size_t i = 0; i < p1 + p2; ++i) pe[i] = static_cast<uint8_t>(rng() & 0xFFu);
          for (size_t i = 0; i < p3; ++i) pe[p1 + p2 + i] = static_cast<uint8_t>(rng() % 16u);
          auto* s4 = reinterpret_cast<uint16_t*>(pe.data() + p1 + p2 + p3);
          for (size_t i = 0; i < p4 / 2u; ++i) s4[i] = fp16_scale;
        } else if (dtype == arcjet::ArcjetDType::Q6_K_XE) {
          const size_t p1 = nb_cnt * kb32 * 128u;
          const size_t p2 = nb_cnt * kb32 * 64u;
          const size_t p3 = nb_cnt * kb16 * 8u;
          const size_t p4 = nb_cnt * kb256 * 16u;
          pe.resize(p1 + p2 + p3 + p4, 0);
          for (size_t i = 0; i < p1 + p2; ++i) pe[i] = static_cast<uint8_t>(rng() & 0xFFu);
          for (size_t i = 0; i < p3; ++i) pe[p1 + p2 + i] = static_cast<uint8_t>(static_cast<int8_t>((rng() % 17) - 8));
          auto* s4 = reinterpret_cast<uint16_t*>(pe.data() + p1 + p2 + p3);
          for (size_t i = 0; i < p4 / 2u; ++i) s4[i] = fp16_scale;
        }
        ASSERT_TRUE(arcjet::cpu::dequant_matrix(
            dtype, pe.data(), deq_out.data() + static_cast<size_t>(e) * N * K, N, K, group_size,
            false));
      }
      if (e == 0) stride_out = pe.size();
      packed_out.insert(packed_out.end(), pe.begin(), pe.end());
    }
  };

  std::vector<uint8_t> wg_bytes, wu_bytes, wd_bytes;
  std::vector<float> wg_deq, wu_deq, wd_deq;
  uint64_t wg_stride = 0, wu_stride = 0, wd_stride = 0;
  pack_exps(w_gate_src, INTER, D, wg_bytes, wg_deq, wg_stride);
  pack_exps(w_up_src, INTER, D, wu_bytes, wu_deq, wu_stride);
  pack_exps(w_down_src, D, INTER, wd_bytes, wd_deq, wd_stride);

  // Construct overlapping expert assignments across M tokens so deduplication is heavily exercised!
  std::vector<uint32_t> eids(M * TOP_K);
  std::vector<float> ewts(M * TOP_K);
  std::set<uint32_t> unique_set;
  for (uint32_t t = 0; t < M; ++t) {
    // Share experts 1 and 5 across ALL tokens, plus token-specific experts
    eids[t * TOP_K + 0] = 1u;
    eids[t * TOP_K + 1] = 5u;
    eids[t * TOP_K + 2] = (2u + t) % E;
    eids[t * TOP_K + 3] = (8u + (t / 2u)) % E;
    float sum = 0.0f;
    for (uint32_t s = 0; s < TOP_K; ++s) {
      unique_set.insert(eids[t * TOP_K + s]);
      ewts[t * TOP_K + s] = 0.1f * static_cast<float>(s + 1u + t);
      sum += ewts[t * TOP_K + s];
    }
    for (uint32_t s = 0; s < TOP_K; ++s) ewts[t * TOP_K + s] /= sum;
  }
  ASSERT_TRUE(unique_set.size() < M * TOP_K);

  // CPU exact reference: independent per-token MoE SwiGLU
  std::vector<float> y_ref(M * D, 0.0f);
  for (uint32_t t = 0; t < M; ++t) {
    const float* xt = x_host.data() + t * D;
    for (uint32_t s = 0; s < TOP_K; ++s) {
      const uint32_t e = eids[t * TOP_K + s];
      const float w = ewts[t * TOP_K + s];
      std::vector<float> g(INTER), u(INTER), mid(INTER), out(D);
      arcjet::cpu::gemv_f32_nt(xt, wg_deq.data() + static_cast<size_t>(e) * INTER * D, g.data(),
                               INTER, D);
      arcjet::cpu::gemv_f32_nt(xt, wu_deq.data() + static_cast<size_t>(e) * INTER * D, u.data(),
                               INTER, D);
      for (uint32_t i = 0; i < INTER; ++i) {
        const float sg = g[i] / (1.0f + std::exp(-g[i]));
        mid[i] = sg * u[i];
      }
      arcjet::cpu::gemv_f32_nt(mid.data(), wd_deq.data() + static_cast<size_t>(e) * D * INTER,
                               out.data(), D, INTER);
      for (uint32_t d = 0; d < D; ++d) {
        y_ref[t * D + d] += w * out[d];
      }
    }
  }

  // GPU setup
  arcjet::runtime::ZeContext ctx;
  ASSERT_TRUE(ctx.init().ok());
  arcjet::runtime::ZeModuleCache modules;
  ASSERT_TRUE(modules.init(&ctx, "arl-h").ok());
  arcjet::runtime::ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, 1ULL * 1024 * 1024 * 1024).ok());

  arcjet::xe::XeExecContext exec{};
  exec.ctx = &ctx;
  exec.modules = &modules;
  exec.cmd_list = ctx.primary_cmd_list();
  exec.auto_barrier = true;

  ASSERT_TRUE(arcjet::xe::mtp::init(exec).ok());

  auto alloc_up = [&](const void* src, size_t bytes) -> void* {
    auto r = alloc.alloc_device_arena(std::max<size_t>(bytes, 4096));
    ASSERT_TRUE(r.ok());
    if (src && bytes > 0) {
      ASSERT_TRUE(alloc.upload_to_device(r.value(), src, bytes).ok());
    }
    return r.value();
  };

  void* wg_dev = alloc_up(wg_bytes.data(), wg_bytes.size());
  void* wu_dev = alloc_up(wu_bytes.data(), wu_bytes.size());
  void* wd_dev = alloc_up(wd_bytes.data(), wd_bytes.size());
  auto* x_dev = static_cast<float*>(alloc_up(x_host.data(), x_host.size() * sizeof(float)));
  auto* eids_dev = static_cast<uint32_t*>(alloc_up(eids.data(), eids.size() * sizeof(uint32_t)));
  auto* ewts_dev = static_cast<float*>(alloc_up(ewts.data(), ewts.size() * sizeof(float)));
  auto* y_dev = static_cast<float*>(alloc_up(nullptr, M * D * sizeof(float)));

  arcjet::xe::mtp::ExpertUnionScratch scratch{};
  const uint64_t scratch_bytes =
      arcjet::xe::mtp::expert_union_scratch_bytes(M, TOP_K, E, D, INTER);
  void* scratch_dev = alloc_up(nullptr, scratch_bytes);
  arcjet::xe::mtp::bind_expert_union_scratch(scratch_dev, M, TOP_K, E, D, INTER, scratch);

  arcjet::xe::QuantMatrixView vg{wg_dev, dtype, INTER, D, group_size, false, wg_stride};
  arcjet::xe::QuantMatrixView vu{wu_dev, dtype, INTER, D, group_size, false, wu_stride};
  arcjet::xe::QuantMatrixView vd{wd_dev, dtype, D, INTER, group_size, false, wd_stride};

  ASSERT_TRUE(ctx.reset_cmd_list().ok());
  auto dr = arcjet::xe::mtp::moe_swiglu_expert_union(exec, vg, vu, vd, eids_dev, ewts_dev, M,
                                                     TOP_K, E, x_dev, scratch, y_dev);
  ASSERT_TRUE(dr.ok());
  ASSERT_TRUE(ctx.submit_and_sync().ok());

  // Verify exact unique expert count
  uint32_t gpu_num_unique = 0;
  ASSERT_TRUE(alloc.download_from_device(&gpu_num_unique, scratch.num_unique_dev, sizeof(uint32_t))
                  .ok());
  ASSERT_EQ(gpu_num_unique, static_cast<uint32_t>(unique_set.size()));

  // Verify numerical equivalence vs naive per-token MoE
  std::vector<float> y_gpu(M * D);
  ASSERT_TRUE(alloc.download_from_device(y_gpu.data(), y_dev, y_gpu.size() * sizeof(float)).ok());

  double max_err = 0.0;
  double max_ref = 0.0;
  for (size_t i = 0; i < y_ref.size(); ++i) {
    max_err = std::max(max_err, static_cast<double>(std::fabs(y_ref[i] - y_gpu[i])));
    max_ref = std::max(max_ref, static_cast<double>(std::fabs(y_ref[i])));
  }
  std::printf("  [expert_union] dtype=%u M=%u unique=%u/%u max_abs_err=%.3e max_ref=%.3e (tol=%.3e)\n",
              static_cast<uint32_t>(dtype), M, gpu_num_unique, M * TOP_K, max_err, max_ref,
              static_cast<double>(tol));
  ASSERT_TRUE(max_err <= static_cast<double>(tol));

  alloc.free_device_arena(wg_dev);
  alloc.free_device_arena(wu_dev);
  alloc.free_device_arena(wd_dev);
  alloc.free_device_arena(x_dev);
  alloc.free_device_arena(eids_dev);
  alloc.free_device_arena(ewts_dev);
  alloc.free_device_arena(y_dev);
  alloc.free_device_arena(scratch_dev);
}

}  // namespace

ARCJET_TEST(gpu_mtp_expert_union_all_dtypes) {
  run_expert_union_dtype_test(arcjet::ArcjetDType::FP32, 32, 4, 1e-5f);
  run_expert_union_dtype_test(arcjet::ArcjetDType::FP16_XE, 32, 4, 2e-5f);
  run_expert_union_dtype_test(arcjet::ArcjetDType::W8_XE, 32, 4, 2e-5f);
  run_expert_union_dtype_test(arcjet::ArcjetDType::Q8_0_XE, 32, 5, 2e-5f);
  run_expert_union_dtype_test(arcjet::ArcjetDType::W4_XE, 32, 4, 2e-5f);
  run_expert_union_dtype_test(arcjet::ArcjetDType::IQ4_XS_XE, 256, 3, 2e-5f);
  run_expert_union_dtype_test(arcjet::ArcjetDType::Q4_K_XE, 256, 4, 2e-5f);
  run_expert_union_dtype_test(arcjet::ArcjetDType::Q5_K_XE, 256, 4, 2e-5f);
  run_expert_union_dtype_test(arcjet::ArcjetDType::Q6_K_XE, 256, 5, 2e-5f);
}

ARCJET_TEST(gpu_mtp_fused_hc_small_m_and_argmax_nan_tiebreak) {
  arcjet::runtime::ZeContext ctx;
  ASSERT_TRUE(ctx.init().ok());
  arcjet::runtime::ZeModuleCache modules;
  ASSERT_TRUE(modules.init(&ctx, "arl-h").ok());
  arcjet::runtime::ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, 1ULL * 1024 * 1024 * 1024).ok());

  arcjet::xe::XeExecContext exec{};
  exec.ctx = &ctx;
  exec.modules = &modules;
  exec.cmd_list = ctx.primary_cmd_list();
  exec.auto_barrier = true;
  ASSERT_TRUE(arcjet::xe::mtp::init(exec).ok());

  auto alloc_up = [&](const void* src, size_t bytes) -> void* {
    auto r = alloc.alloc_device_arena(std::max<size_t>(bytes, 4096));
    ASSERT_TRUE(r.ok());
    if (src && bytes > 0) {
      ASSERT_TRUE(alloc.upload_to_device(r.value(), src, bytes).ok());
    }
    return r.value();
  };

  // 1. Fused HC down+silu+split and HC up+mix+collapse for M=4, HC=4, D=256, LR=64 across W8_XE & W4_XE
  {
    constexpr uint32_t M = 4;
    constexpr uint32_t HC = 4;
    constexpr uint32_t D = 256;
    constexpr uint32_t FLAT = HC * D;
    constexpr uint32_t LR = 64;
    constexpr uint32_t N_DI = LR + HC;

    std::mt19937 rng(9001u);
    const auto x_norm = rand_f32(rng, M * FLAT, 0.4f);
    const auto w_di_f32 = rand_f32(rng, N_DI * FLAT, 0.15f);
    const auto w_up_f32 = rand_f32(rng, FLAT * LR, 0.15f);

    for (arcjet::ArcjetDType dt :
         {arcjet::ArcjetDType::W8_XE, arcjet::ArcjetDType::W4_XE, arcjet::ArcjetDType::FP16_XE}) {
      std::vector<uint8_t> w_di_p, w_up_p;
      ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(dt, 32, N_DI, FLAT, w_di_f32.data(), w_di_p).ok());
      ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(dt, 32, FLAT, LR, w_up_f32.data(), w_up_p).ok());
      std::vector<float> w_di_deq(N_DI * FLAT), w_up_deq(FLAT * LR);
      ASSERT_TRUE(arcjet::cpu::dequant_matrix(dt, w_di_p.data(), w_di_deq.data(), N_DI, FLAT, 32, false));
      ASSERT_TRUE(arcjet::cpu::dequant_matrix(dt, w_up_p.data(), w_up_deq.data(), FLAT, LR, 32, false));

      // CPU reference
      std::vector<float> lo_ref(M * LR, 0.0f), inj_ref(M * HC, 0.0f), mix_ref(M * D, 0.0f);
      const float inv_hc = 1.0f / static_cast<float>(HC);
      for (uint32_t t = 0; t < M; ++t) {
        std::vector<float> di_t(N_DI);
        arcjet::cpu::gemv_f32_nt(x_norm.data() + t * FLAT, w_di_deq.data(), di_t.data(), N_DI, FLAT);
        for (uint32_t r = 0; r < LR; ++r) {
          const float v = di_t[r] * inv_hc;
          lo_ref[t * LR + r] = v / (1.0f + std::exp(-v));
        }
        for (uint32_t s = 0; s < HC; ++s) {
          inj_ref[t * HC + s] = di_t[LR + s] * inv_hc;
        }
        std::vector<float> gate_t(FLAT);
        arcjet::cpu::gemv_f32_nt(lo_ref.data() + t * LR, w_up_deq.data(), gate_t.data(), FLAT, LR);
        for (uint32_t d = 0; d < D; ++d) {
          float acc = 0.0f;
          for (uint32_t s = 0; s < HC; ++s) {
            const float g = 1.0f / (1.0f + std::exp(-gate_t[s * D + d]));
            acc += x_norm[t * FLAT + s * D + d] * g;
          }
          mix_ref[t * D + d] = acc * inv_hc;
        }
      }

      void* w_di_dev = alloc_up(w_di_p.data(), w_di_p.size());
      void* w_up_dev = alloc_up(w_up_p.data(), w_up_p.size());
      auto* x_dev = static_cast<float*>(alloc_up(x_norm.data(), x_norm.size() * sizeof(float)));
      auto* lo_dev = static_cast<float*>(alloc_up(nullptr, M * LR * sizeof(float)));
      auto* inj_dev = static_cast<float*>(alloc_up(nullptr, M * HC * sizeof(float)));
      auto* mix_dev = static_cast<float*>(alloc_up(nullptr, M * D * sizeof(float)));

      arcjet::xe::QuantMatrixView vdi{w_di_dev, dt, N_DI, FLAT, 32, false, 0};
      arcjet::xe::QuantMatrixView vup{w_up_dev, dt, FLAT, LR, 32, false, 0};

      ASSERT_TRUE(ctx.reset_cmd_list().ok());
      ASSERT_TRUE(arcjet::xe::mtp::hc_down_silu_split_small_m(exec, vdi, x_dev, lo_dev, inj_dev,
                                                              M, LR, HC)
                      .ok());
      ASSERT_TRUE(arcjet::xe::mtp::hc_up_mix_collapse_small_m(exec, vup, lo_dev, x_dev, mix_dev,
                                                              M, HC, D)
                      .ok());
      ASSERT_TRUE(ctx.submit_and_sync().ok());

      std::vector<float> lo_gpu(M * LR), inj_gpu(M * HC), mix_gpu(M * D);
      ASSERT_TRUE(alloc.download_from_device(lo_gpu.data(), lo_dev, lo_gpu.size() * sizeof(float)).ok());
      ASSERT_TRUE(alloc.download_from_device(inj_gpu.data(), inj_dev, inj_gpu.size() * sizeof(float)).ok());
      ASSERT_TRUE(alloc.download_from_device(mix_gpu.data(), mix_dev, mix_gpu.size() * sizeof(float)).ok());

      double err_lo = 0.0, err_inj = 0.0, err_mix = 0.0;
      for (size_t i = 0; i < lo_ref.size(); ++i) err_lo = std::max<double>(err_lo, std::fabs(lo_ref[i] - lo_gpu[i]));
      for (size_t i = 0; i < inj_ref.size(); ++i) err_inj = std::max<double>(err_inj, std::fabs(inj_ref[i] - inj_gpu[i]));
      for (size_t i = 0; i < mix_ref.size(); ++i) err_mix = std::max<double>(err_mix, std::fabs(mix_ref[i] - mix_gpu[i]));
      ASSERT_TRUE(err_lo < 2e-5);
      ASSERT_TRUE(err_inj < 2e-5);
      ASSERT_TRUE(err_mix < 2e-5);

      alloc.free_device_arena(w_di_dev);
      alloc.free_device_arena(w_up_dev);
      alloc.free_device_arena(x_dev);
      alloc.free_device_arena(lo_dev);
      alloc.free_device_arena(inj_dev);
      alloc.free_device_arena(mix_dev);
    }
  }

  // 2. Multi-WG batched argmax: NaN guard + lowest-ID tiebreak + large vocab (248,320)
  {
    constexpr uint32_t M = 4;
    constexpr uint32_t V = 248320;
    std::vector<float> logits(static_cast<size_t>(M) * V, -5.0f);
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    // Row 0: unique max near end + NaNs scattered
    logits[0u * V + 17u] = nan_v;
    logits[0u * V + 200123u] = 12.5f;
    logits[0u * V + 248319u] = nan_v;
    // Row 1: exact tie -> must choose lowest token ID (12345 < 99999)
    logits[1u * V + 12345u] = 7.25f;
    logits[1u * V + 99999u] = 7.25f;
    // Row 2: all very negative values
    for (uint32_t i = 0; i < V; ++i) logits[2u * V + i] = -1e30f;
    logits[2u * V + 42u] = -1e20f;
    // Row 3: all NaNs -> deterministic fallback 0
    for (uint32_t i = 0; i < V; ++i) logits[3u * V + i] = nan_v;

    auto* logits_dev = static_cast<float*>(alloc_up(logits.data(), logits.size() * sizeof(float)));
    auto* out_dev = static_cast<uint32_t*>(alloc_up(nullptr, M * sizeof(uint32_t)));
    ASSERT_TRUE(ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::mtp::argmax_f32(exec, logits_dev, out_dev, M, V).ok());
    ASSERT_TRUE(ctx.submit_and_sync().ok());

    std::vector<uint32_t> out_host(M, 999u);
    ASSERT_TRUE(alloc.download_from_device(out_host.data(), out_dev, M * sizeof(uint32_t)).ok());
    ASSERT_EQ(out_host[0], 200123u);
    ASSERT_EQ(out_host[1], 12345u);
    ASSERT_EQ(out_host[2], 42u);
    ASSERT_EQ(out_host[3], 0u);

    alloc.free_device_arena(logits_dev);
    alloc.free_device_arena(out_dev);
  }
}

ARCJET_TEST(gpu_mtp_qsa_verify_gqa8_split_and_reduce_match_ref) {
  arcjet::runtime::ZeContext ctx;
  ASSERT_TRUE(ctx.init().ok());
  arcjet::runtime::ZeModuleCache modules;
  ASSERT_TRUE(modules.init(&ctx, "arl-h").ok());
  arcjet::runtime::ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, 1ULL * 1024 * 1024 * 1024).ok());

  arcjet::xe::XeExecContext exec{};
  exec.ctx = &ctx;
  exec.modules = &modules;
  exec.cmd_list = ctx.primary_cmd_list();
  exec.auto_barrier = true;
  ASSERT_TRUE(arcjet::xe::mtp::init(exec).ok());
  ASSERT_TRUE(arcjet::xe::seq::init(exec).ok());

  auto alloc_up = [&](const void* src, size_t bytes) -> void* {
    auto r = alloc.alloc_device_arena(std::max<size_t>(bytes, 4096));
    ASSERT_TRUE(r.ok());
    if (src && bytes > 0) {
      ASSERT_TRUE(alloc.upload_to_device(r.value(), src, bytes).ok());
    }
    return r.value();
  };

  // End-to-end GPU test: mtp_qsa_flash_verify_gqa8_split_kernel -> qsa_flash_decode_gqa8_reduce_kernel
  // Verifies exact log2-space softmax, block_write4 lane layout, causal mask, and sparse mask!
  constexpr uint32_t M = 4, NQ = 16, NKV = 2, HD = 256, POS0 = 73, SPLITS = 8;
  constexpr uint32_t SEQ = POS0 + M;
  std::mt19937 rng(8080u);
  const auto q = rand_f32(rng, M * NQ * HD, 0.2f);
  const auto gate = rand_f32(rng, M * NQ * HD, 0.5f);
  const auto k_f32 = rand_f32(rng, SEQ * NKV * HD, 0.2f);
  const auto v_f32 = rand_f32(rng, SEQ * NKV * HD, 0.2f);
  std::vector<uint16_t> k_f16(k_f32.size()), v_f16(v_f32.size());
  std::vector<float> k_deq(k_f32.size()), v_deq(v_f32.size());
  for (size_t i = 0; i < k_f32.size(); ++i) {
    k_f16[i] = arcjet::cpu::fp32_to_fp16(k_f32[i]);
    v_f16[i] = arcjet::cpu::fp32_to_fp16(v_f32[i]);
    k_deq[i] = arcjet::cpu::fp16_to_fp32(k_f16[i]);
    v_deq[i] = arcjet::cpu::fp16_to_fp32(v_f16[i]);
  }
  std::vector<uint8_t> mask(M * SEQ, 0u);
  for (uint32_t t = 0; t < M; ++t) {
    for (uint32_t p = 0; p <= POS0 + t; ++p) {
      if ((p % 3u) != 1u || p >= POS0) mask[t * SEQ + p] = 1u;
    }
  }

  auto* q_d = static_cast<float*>(alloc_up(q.data(), q.size() * sizeof(float)));
  auto* gate_d = static_cast<float*>(alloc_up(gate.data(), gate.size() * sizeof(float)));
  auto* kc_d = static_cast<uint16_t*>(alloc_up(k_f16.data(), k_f16.size() * sizeof(uint16_t)));
  auto* vc_d = static_cast<uint16_t*>(alloc_up(v_f16.data(), v_f16.size() * sizeof(uint16_t)));
  auto* mask_d = static_cast<uint8_t*>(alloc_up(mask.data(), mask.size()));
  const size_t slices = static_cast<size_t>(M) * NQ * SPLITS;
  auto* acc_d = static_cast<float*>(alloc_up(nullptr, slices * HD * sizeof(float)));
  auto* ml_d = static_cast<float*>(alloc_up(nullptr, slices * 2u * sizeof(float)));
  auto* out_d = static_cast<float*>(alloc_up(nullptr, M * NQ * HD * sizeof(float)));

  auto rk_res = modules.get_kernel("qsa_fused", "qsa_flash_decode_gqa8_reduce_kernel");
  ASSERT_TRUE(rk_res.ok());
  ze_kernel_handle_t reduce_k = rk_res.value();

  for (bool use_mask : {false, true}) {
    ASSERT_TRUE(ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::mtp::qsa_flash_verify_gqa8_split(exec, q_d, kc_d, vc_d, mask_d, acc_d,
                                                             ml_d, POS0, M, NQ, NKV, SPLITS,
                                                             use_mask)
                    .ok());
    float* null_f = nullptr;
    uint32_t a = 0;
    ASSERT_EQ(zeKernelSetArgumentValue(reduce_k, a++, sizeof(acc_d), &acc_d), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(reduce_k, a++, sizeof(ml_d), &ml_d), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(reduce_k, a++, sizeof(gate_d), &gate_d), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(reduce_k, a++, sizeof(null_f), &null_f), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(reduce_k, a++, sizeof(out_d), &out_d), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(reduce_k, a++, sizeof(M), &M), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(reduce_k, a++, sizeof(NQ), &NQ), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(reduce_k, a++, sizeof(SPLITS), &SPLITS), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetGroupSize(reduce_k, 64u, 1u, 1u), ZE_RESULT_SUCCESS);
    ze_group_count_t gc{M * NQ * 2u, 1u, 1u};
    ASSERT_EQ(zeCommandListAppendLaunchKernel(
                  static_cast<ze_command_list_handle_t>(ctx.primary_cmd_list()), reduce_k, &gc,
                  nullptr, 0u, nullptr),
              ZE_RESULT_SUCCESS);
    ASSERT_TRUE(ctx.submit_and_sync().ok());

    std::vector<float> out_h(M * NQ * HD);
    ASSERT_TRUE(alloc.download_from_device(out_h.data(), out_d, out_h.size() * sizeof(float)).ok());

    float max_err = 0.0f;
    const uint32_t gqa = NQ / NKV;
    for (uint32_t t = 0; t < M; ++t) {
      for (uint32_t h = 0; h < NQ; ++h) {
        const uint32_t h_kv = h / gqa;
        float m_ref = -3.402823466e+38f;
        std::vector<float> scores(POS0 + t + 1u, -3.402823466e+38f);
        for (uint32_t p = 0; p <= POS0 + t; ++p) {
          if (use_mask && mask[t * SEQ + p] == 0u) continue;
          float dot = 0.0f;
          for (uint32_t d = 0; d < HD; ++d) {
            dot += q[(t * NQ + h) * HD + d] * k_deq[(p * NKV + h_kv) * HD + d];
          }
          scores[p] = dot * 0.0625f;
          m_ref = std::max(m_ref, scores[p]);
        }
        float l_ref = 0.0f;
        std::vector<float> ref_out(HD, 0.0f);
        for (uint32_t p = 0; p <= POS0 + t; ++p) {
          if (use_mask && mask[t * SEQ + p] == 0u) continue;
          const float pw = std::exp(scores[p] - m_ref);
          l_ref += pw;
          for (uint32_t d = 0; d < HD; ++d) {
            ref_out[d] += pw * v_deq[(p * NKV + h_kv) * HD + d];
          }
        }
        for (uint32_t d = 0; d < HD; ++d) {
          const size_t idx = (t * NQ + h) * HD + d;
          const float sig = 1.0f / (1.0f + std::exp(-gate[idx]));
          const float expected = (ref_out[d] / l_ref) * sig;
          max_err = std::max(max_err, std::fabs(out_h[idx] - expected));
        }
      }
    }
    ASSERT_TRUE(max_err <= 2e-5f);
  }

  alloc.free_device_arena(q_d);
  alloc.free_device_arena(gate_d);
  alloc.free_device_arena(kc_d);
  alloc.free_device_arena(vc_d);
  alloc.free_device_arena(mask_d);
  alloc.free_device_arena(acc_d);
  alloc.free_device_arena(ml_d);
  alloc.free_device_arena(out_d);
}

ARCJET_TEST(gpu_mtp_expert_union_w4_v2_vs_v1_parity) {
  // Verify T34 W4_XE V2 (ARCJET_T34_MOE_EU_V2=1) matches both V1 (ARCJET_T34_MOE_EU_V2=0)
  // and CPU reference within existing 2e-5 tolerance across:
  //   - Qwen4-scale shape (D=2048, INTER=512, TOP_K=8, gs=32) at M=1, M=2, and M=4
  //   - M=5 (chunk boundary > 4) with gs=32
  //   - gs=128 and has_zp=true fallback paths
  //   - K=96 (active_kb=3 -> k_par=1 path)
  //   - D=300, INTER=100 (multiple of 4, non-multiple of 32 tail)
  //   - D=302, INTER=102 ((K & 3) != 0 unaligned fallback)
  //   - D=520, INTER=256 (odd nb_cnt=65 with nb_per_wg=2 in Down)
  struct Case {
    uint32_t E;
    uint32_t D;
    uint32_t INTER;
    uint32_t TOP_K;
    uint32_t M;
    uint16_t gs;
    bool has_zp;
  };
  const Case cases[] = {
      {16u, 2048u, 512u, 8u, 1u, 32u, false},
      {16u, 2048u, 512u, 8u, 2u, 32u, false},
      {16u, 2048u, 512u, 8u, 4u, 32u, false},
      {16u, 256u, 256u, 4u, 5u, 32u, false},
      {16u, 256u, 256u, 4u, 4u, 128u, false},
      {16u, 256u, 256u, 4u, 4u, 32u, true},
      {16u, 96u, 96u, 4u, 2u, 32u, false},
      {16u, 300u, 100u, 4u, 3u, 32u, false},
      {16u, 302u, 102u, 4u, 3u, 32u, false},
      {16u, 520u, 256u, 4u, 2u, 32u, false},
  };

  arcjet::runtime::ZeContext ctx;
  ASSERT_TRUE(ctx.init().ok());
  arcjet::runtime::ZeModuleCache modules;
  ASSERT_TRUE(modules.init(&ctx, "arl-h").ok());
  arcjet::runtime::ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, 1ULL * 1024 * 1024 * 1024).ok());

  arcjet::xe::XeExecContext exec{};
  exec.ctx = &ctx;
  exec.modules = &modules;
  exec.cmd_list = ctx.primary_cmd_list();
  exec.auto_barrier = true;
  ASSERT_TRUE(arcjet::xe::mtp::init(exec).ok());

  auto alloc_up = [&](const void* src, size_t bytes) -> void* {
    auto r = alloc.alloc_device_arena(std::max<size_t>(bytes, 4096));
    ASSERT_TRUE(r.ok());
    if (src && bytes > 0) {
      ASSERT_TRUE(alloc.upload_to_device(r.value(), src, bytes).ok());
    }
    return r.value();
  };

  const char* orig_env = std::getenv("ARCJET_T34_MOE_EU_V2");
  const bool had_orig = (orig_env != nullptr);
  const std::string saved_env = orig_env ? orig_env : "";
  const char* orig_v3_env = std::getenv("ARCJET_T38_MOE_EU_V3");
  const bool had_orig_v3 = (orig_v3_env != nullptr);
  const std::string saved_v3_env = orig_v3_env ? orig_v3_env : "";

  for (const auto& tc : cases) {
    std::mt19937 rng(34000u + tc.D * 7u + tc.M * 13u + tc.gs + (tc.has_zp ? 101u : 0u));
    const auto w_gate_src = rand_f32(rng, static_cast<size_t>(tc.E) * tc.INTER * tc.D, 0.20f);
    const auto w_up_src = rand_f32(rng, static_cast<size_t>(tc.E) * tc.INTER * tc.D, 0.20f);
    const auto w_down_src = rand_f32(rng, static_cast<size_t>(tc.E) * tc.D * tc.INTER, 0.20f);
    const auto x_host = rand_f32(rng, static_cast<size_t>(tc.M) * tc.D, 0.4f);

    auto pack_exps = [&](const std::vector<float>& src, uint32_t N, uint32_t K,
                         std::vector<uint8_t>& packed_out, std::vector<float>& deq_out,
                         uint64_t& stride_out) {
      deq_out.resize(static_cast<size_t>(tc.E) * N * K);
      packed_out.clear();
      for (uint32_t e = 0; e < tc.E; ++e) {
        std::vector<uint8_t> pe;
        ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(
                        arcjet::ArcjetDType::W4_XE, tc.gs, N, K,
                        src.data() + static_cast<size_t>(e) * N * K, pe)
                        .ok());
        if (tc.has_zp) {
          const size_t nb_cnt = (N + 7u) / 8u;
          const size_t k_pad = (K + tc.gs - 1u) & ~(static_cast<size_t>(tc.gs) - 1u);
          const size_t num_kg = k_pad / tc.gs;
          const size_t p3_bytes = nb_cnt * num_kg * 16u;
          const size_t old_sz = pe.size();
          pe.resize(old_sz + p3_bytes);
          auto* zp16 = reinterpret_cast<uint16_t*>(pe.data() + old_sz);
          for (size_t i = 0; i < p3_bytes / sizeof(uint16_t); ++i) {
            zp16[i] = 0x2800u;  // FP16 0.03125
          }
        }
        ASSERT_TRUE(arcjet::cpu::dequant_matrix(
            arcjet::ArcjetDType::W4_XE, pe.data(),
            deq_out.data() + static_cast<size_t>(e) * N * K, N, K, tc.gs, tc.has_zp));
        if (e == 0) stride_out = pe.size();
        packed_out.insert(packed_out.end(), pe.begin(), pe.end());
      }
    };

    std::vector<uint8_t> wg_bytes, wu_bytes, wd_bytes;
    std::vector<float> wg_deq, wu_deq, wd_deq;
    uint64_t wg_stride = 0, wu_stride = 0, wd_stride = 0;
    pack_exps(w_gate_src, tc.INTER, tc.D, wg_bytes, wg_deq, wg_stride);
    pack_exps(w_up_src, tc.INTER, tc.D, wu_bytes, wu_deq, wu_stride);
    pack_exps(w_down_src, tc.D, tc.INTER, wd_bytes, wd_deq, wd_stride);

    // Mix of unique (cnt=1) and shared (cnt=2..M) experts
    std::vector<uint32_t> eids(tc.M * tc.TOP_K);
    std::vector<float> ewts(tc.M * tc.TOP_K);
    for (uint32_t t = 0; t < tc.M; ++t) {
      float sum = 0.0f;
      for (uint32_t s = 0; s < tc.TOP_K; ++s) {
        if (s == 0u) eids[t * tc.TOP_K + s] = 1u;
        else if (s == 1u) eids[t * tc.TOP_K + s] = (t / 2u) % tc.E;
        else eids[t * tc.TOP_K + s] = (2u + t * 3u + s) % tc.E;
        ewts[t * tc.TOP_K + s] = 0.1f * static_cast<float>(s + 1u + t);
        sum += ewts[t * tc.TOP_K + s];
      }
      for (uint32_t s = 0; s < tc.TOP_K; ++s) ewts[t * tc.TOP_K + s] /= sum;
    }

    std::vector<float> y_ref(static_cast<size_t>(tc.M) * tc.D, 0.0f);
    for (uint32_t t = 0; t < tc.M; ++t) {
      const float* xt = x_host.data() + static_cast<size_t>(t) * tc.D;
      for (uint32_t s = 0; s < tc.TOP_K; ++s) {
        const uint32_t e = eids[t * tc.TOP_K + s];
        const float w = ewts[t * tc.TOP_K + s];
        std::vector<float> g(tc.INTER), u(tc.INTER), mid(tc.INTER), out(tc.D);
        arcjet::cpu::gemv_f32_nt(xt, wg_deq.data() + static_cast<size_t>(e) * tc.INTER * tc.D,
                                 g.data(), tc.INTER, tc.D);
        arcjet::cpu::gemv_f32_nt(xt, wu_deq.data() + static_cast<size_t>(e) * tc.INTER * tc.D,
                                 u.data(), tc.INTER, tc.D);
        for (uint32_t i = 0; i < tc.INTER; ++i) {
          mid[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
        }
        arcjet::cpu::gemv_f32_nt(mid.data(),
                                 wd_deq.data() + static_cast<size_t>(e) * tc.D * tc.INTER,
                                 out.data(), tc.D, tc.INTER);
        for (uint32_t d = 0; d < tc.D; ++d) y_ref[t * tc.D + d] += w * out[d];
      }
    }

    void* wg_dev = alloc_up(wg_bytes.data(), wg_bytes.size());
    void* wu_dev = alloc_up(wu_bytes.data(), wu_bytes.size());
    void* wd_dev = alloc_up(wd_bytes.data(), wd_bytes.size());
    auto* x_dev = static_cast<float*>(alloc_up(x_host.data(), x_host.size() * sizeof(float)));
    auto* eids_dev = static_cast<uint32_t*>(alloc_up(eids.data(), eids.size() * sizeof(uint32_t)));
    auto* ewts_dev = static_cast<float*>(alloc_up(ewts.data(), ewts.size() * sizeof(float)));
    auto* y_v1_dev = static_cast<float*>(alloc_up(nullptr, y_ref.size() * sizeof(float)));
    auto* y_v2_dev = static_cast<float*>(alloc_up(nullptr, y_ref.size() * sizeof(float)));

    arcjet::xe::mtp::ExpertUnionScratch scratch{};
    const uint64_t scratch_bytes =
        arcjet::xe::mtp::expert_union_scratch_bytes(tc.M, tc.TOP_K, tc.E, tc.D, tc.INTER);
    void* scratch_dev = alloc_up(nullptr, scratch_bytes);
    arcjet::xe::mtp::bind_expert_union_scratch(scratch_dev, tc.M, tc.TOP_K, tc.E, tc.D, tc.INTER,
                                               scratch);

    arcjet::xe::QuantMatrixView vg{wg_dev, arcjet::ArcjetDType::W4_XE, tc.INTER, tc.D, tc.gs,
                                   tc.has_zp, wg_stride};
    arcjet::xe::QuantMatrixView vu{wu_dev, arcjet::ArcjetDType::W4_XE, tc.INTER, tc.D, tc.gs,
                                   tc.has_zp, wu_stride};
    arcjet::xe::QuantMatrixView vd{wd_dev, arcjet::ArcjetDType::W4_XE, tc.D, tc.INTER, tc.gs,
                                   tc.has_zp, wd_stride};

    // Run V1 (escape hatch = 0 on both V2 and V3)
    setenv("ARCJET_T34_MOE_EU_V2", "0", 1);
    setenv("ARCJET_T38_MOE_EU_V3", "0", 1);
    ASSERT_TRUE(ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::mtp::moe_swiglu_expert_union(exec, vg, vu, vd, eids_dev, ewts_dev, tc.M,
                                                         tc.TOP_K, tc.E, x_dev, scratch, y_v1_dev)
                    .ok());
    ASSERT_TRUE(ctx.submit_and_sync().ok());

    // Run V2 (default = 1)
    setenv("ARCJET_T34_MOE_EU_V2", "1", 1);
    ASSERT_TRUE(ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::mtp::moe_swiglu_expert_union(exec, vg, vu, vd, eids_dev, ewts_dev, tc.M,
                                                         tc.TOP_K, tc.E, x_dev, scratch, y_v2_dev)
                    .ok());
    ASSERT_TRUE(ctx.submit_and_sync().ok());

    std::vector<float> y_v1(y_ref.size()), y_v2(y_ref.size());
    ASSERT_TRUE(alloc.download_from_device(y_v1.data(), y_v1_dev, y_v1.size() * sizeof(float)).ok());
    ASSERT_TRUE(alloc.download_from_device(y_v2.data(), y_v2_dev, y_v2.size() * sizeof(float)).ok());

    double err_v2_ref = 0.0, err_v2_v1 = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
      err_v2_ref = std::max(err_v2_ref, static_cast<double>(std::fabs(y_ref[i] - y_v2[i])));
      err_v2_v1 = std::max(err_v2_v1, static_cast<double>(std::fabs(y_v1[i] - y_v2[i])));
    }
    std::printf(
        "  [expert_union_v2] D=%u INTER=%u M=%u gs=%u zp=%u err_vs_ref=%.3e err_vs_v1=%.3e\n",
        tc.D, tc.INTER, tc.M, tc.gs, tc.has_zp ? 1u : 0u, err_v2_ref, err_v2_v1);
    ASSERT_TRUE(err_v2_ref <= 2e-5);
    ASSERT_TRUE(err_v2_v1 <= 2e-5);

    alloc.free_device_arena(wg_dev);
    alloc.free_device_arena(wu_dev);
    alloc.free_device_arena(wd_dev);
    alloc.free_device_arena(x_dev);
    alloc.free_device_arena(eids_dev);
    alloc.free_device_arena(ewts_dev);
    alloc.free_device_arena(y_v1_dev);
    alloc.free_device_arena(y_v2_dev);
    alloc.free_device_arena(scratch_dev);
  }

  if (had_orig) {
    setenv("ARCJET_T34_MOE_EU_V2", saved_env.c_str(), 1);
  } else {
    unsetenv("ARCJET_T34_MOE_EU_V2");
  }
  if (had_orig_v3) {
    setenv("ARCJET_T38_MOE_EU_V3", saved_v3_env.c_str(), 1);
  } else {
    unsetenv("ARCJET_T38_MOE_EU_V3");
  }
}

ARCJET_TEST(gpu_t38_mtp_expert_union_w4_v3_vs_v1_and_wide_m) {
  // Verify T38 W4_XE V3 (default ARCJET_T38_MOE_EU_V3=1) matches both V1
  // (ARCJET_T38_MOE_EU_V3=0) and CPU FP32 reference within 2e-5 across:
  //   - Qwen4-scale (D=2048, INTER=512, TOP_K=8, gs=32) at M=1..5 and wide M=9, 17, 25
  //   - E=256 and E=512 parallel SLM expert-union table builder
  //   - gs=128, has_zp=true, K=96 (k_par=1), non-multiple-of-32/4 tails, and odd nb_cnt
  struct Case {
    uint32_t E;
    uint32_t D;
    uint32_t INTER;
    uint32_t TOP_K;
    uint32_t M;
    uint16_t gs;
    bool has_zp;
  };
  const Case cases[] = {
      {16u, 2048u, 512u, 8u, 1u, 32u, false},
      {16u, 2048u, 512u, 8u, 2u, 32u, false},
      {16u, 2048u, 512u, 8u, 4u, 32u, false},
      {16u, 2048u, 512u, 8u, 5u, 32u, false},
      {32u, 2048u, 512u, 8u, 9u, 32u, false},
      {32u, 2048u, 512u, 8u, 17u, 32u, false},
      {32u, 2048u, 512u, 8u, 25u, 32u, false},
      {256u, 256u, 128u, 8u, 5u, 32u, false},
      {512u, 128u, 64u, 8u, 9u, 32u, false},
      {16u, 256u, 256u, 4u, 4u, 128u, false},
      {16u, 256u, 256u, 4u, 4u, 32u, true},
      {16u, 96u, 96u, 4u, 2u, 32u, false},
      {16u, 300u, 100u, 4u, 3u, 32u, false},
      {16u, 302u, 102u, 4u, 3u, 32u, false},
      {16u, 520u, 256u, 4u, 2u, 32u, false},
  };

  arcjet::runtime::ZeContext ctx;
  ASSERT_TRUE(ctx.init().ok());
  arcjet::runtime::ZeModuleCache modules;
  ASSERT_TRUE(modules.init(&ctx, "arl-h").ok());
  arcjet::runtime::ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, 1ULL * 1024 * 1024 * 1024).ok());

  arcjet::xe::XeExecContext exec{};
  exec.ctx = &ctx;
  exec.modules = &modules;
  exec.cmd_list = ctx.primary_cmd_list();
  exec.auto_barrier = true;
  ASSERT_TRUE(arcjet::xe::mtp::init(exec).ok());

  auto alloc_up = [&](const void* src, size_t bytes) -> void* {
    auto r = alloc.alloc_device_arena(std::max<size_t>(bytes, 4096));
    ASSERT_TRUE(r.ok());
    if (src && bytes > 0) {
      ASSERT_TRUE(alloc.upload_to_device(r.value(), src, bytes).ok());
    }
    return r.value();
  };

  const char* orig_v2 = std::getenv("ARCJET_T34_MOE_EU_V2");
  const bool had_v2 = (orig_v2 != nullptr);
  const std::string saved_v2 = orig_v2 ? orig_v2 : "";
  const char* orig_v3 = std::getenv("ARCJET_T38_MOE_EU_V3");
  const bool had_v3 = (orig_v3 != nullptr);
  const std::string saved_v3 = orig_v3 ? orig_v3 : "";
  setenv("ARCJET_T34_MOE_EU_V2", "0", 1);

  for (const auto& tc : cases) {
    std::mt19937 rng(38000u + tc.E * 3u + tc.D * 7u + tc.M * 13u + tc.gs + (tc.has_zp ? 101u : 0u));
    const auto w_gate_src = rand_f32(rng, static_cast<size_t>(tc.E) * tc.INTER * tc.D, 0.20f);
    const auto w_up_src = rand_f32(rng, static_cast<size_t>(tc.E) * tc.INTER * tc.D, 0.20f);
    const auto w_down_src = rand_f32(rng, static_cast<size_t>(tc.E) * tc.D * tc.INTER, 0.20f);
    const auto x_host = rand_f32(rng, static_cast<size_t>(tc.M) * tc.D, 0.4f);

    auto pack_exps = [&](const std::vector<float>& src, uint32_t N, uint32_t K,
                         std::vector<uint8_t>& packed_out, std::vector<float>& deq_out,
                         uint64_t& stride_out) {
      deq_out.resize(static_cast<size_t>(tc.E) * N * K);
      packed_out.clear();
      for (uint32_t e = 0; e < tc.E; ++e) {
        std::vector<uint8_t> pe;
        ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(
                        arcjet::ArcjetDType::W4_XE, tc.gs, N, K,
                        src.data() + static_cast<size_t>(e) * N * K, pe)
                        .ok());
        if (tc.has_zp) {
          const size_t nb_cnt = (N + 7u) / 8u;
          const size_t k_pad = (K + tc.gs - 1u) & ~(static_cast<size_t>(tc.gs) - 1u);
          const size_t num_kg = k_pad / tc.gs;
          const size_t p3_bytes = nb_cnt * num_kg * 16u;
          const size_t old_sz = pe.size();
          pe.resize(old_sz + p3_bytes);
          auto* zp16 = reinterpret_cast<uint16_t*>(pe.data() + old_sz);
          for (size_t i = 0; i < p3_bytes / sizeof(uint16_t); ++i) {
            zp16[i] = 0x2800u;
          }
        }
        ASSERT_TRUE(arcjet::cpu::dequant_matrix(
            arcjet::ArcjetDType::W4_XE, pe.data(),
            deq_out.data() + static_cast<size_t>(e) * N * K, N, K, tc.gs, tc.has_zp));
        if (e == 0) stride_out = pe.size();
        packed_out.insert(packed_out.end(), pe.begin(), pe.end());
      }
    };

    std::vector<uint8_t> wg_bytes, wu_bytes, wd_bytes;
    std::vector<float> wg_deq, wu_deq, wd_deq;
    uint64_t wg_stride = 0, wu_stride = 0, wd_stride = 0;
    pack_exps(w_gate_src, tc.INTER, tc.D, wg_bytes, wg_deq, wg_stride);
    pack_exps(w_up_src, tc.INTER, tc.D, wu_bytes, wu_deq, wu_stride);
    pack_exps(w_down_src, tc.D, tc.INTER, wd_bytes, wd_deq, wd_stride);

    std::vector<uint32_t> eids(tc.M * tc.TOP_K);
    std::vector<float> ewts(tc.M * tc.TOP_K);
    for (uint32_t t = 0; t < tc.M; ++t) {
      float sum = 0.0f;
      for (uint32_t s = 0; s < tc.TOP_K; ++s) {
        if (s == 0u) eids[t * tc.TOP_K + s] = 1u;
        else if (s == 1u) eids[t * tc.TOP_K + s] = (tc.E - 1u) - ((t / 2u) % tc.E);
        else eids[t * tc.TOP_K + s] = (2u + t * 5u + s * 11u) % tc.E;
        ewts[t * tc.TOP_K + s] = 0.1f * static_cast<float>(s + 1u + (t % 5u));
        sum += ewts[t * tc.TOP_K + s];
      }
      for (uint32_t s = 0; s < tc.TOP_K; ++s) ewts[t * tc.TOP_K + s] /= sum;
    }

    std::vector<float> y_ref(static_cast<size_t>(tc.M) * tc.D, 0.0f);
    for (uint32_t t = 0; t < tc.M; ++t) {
      const float* xt = x_host.data() + static_cast<size_t>(t) * tc.D;
      for (uint32_t s = 0; s < tc.TOP_K; ++s) {
        const uint32_t e = eids[t * tc.TOP_K + s];
        const float w = ewts[t * tc.TOP_K + s];
        std::vector<float> g(tc.INTER), u(tc.INTER), mid(tc.INTER), out(tc.D);
        arcjet::cpu::gemv_f32_nt(xt, wg_deq.data() + static_cast<size_t>(e) * tc.INTER * tc.D,
                                 g.data(), tc.INTER, tc.D);
        arcjet::cpu::gemv_f32_nt(xt, wu_deq.data() + static_cast<size_t>(e) * tc.INTER * tc.D,
                                 u.data(), tc.INTER, tc.D);
        for (uint32_t i = 0; i < tc.INTER; ++i) {
          mid[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
        }
        arcjet::cpu::gemv_f32_nt(mid.data(),
                                 wd_deq.data() + static_cast<size_t>(e) * tc.D * tc.INTER,
                                 out.data(), tc.D, tc.INTER);
        for (uint32_t d = 0; d < tc.D; ++d) y_ref[t * tc.D + d] += w * out[d];
      }
    }

    void* wg_dev = alloc_up(wg_bytes.data(), wg_bytes.size());
    void* wu_dev = alloc_up(wu_bytes.data(), wu_bytes.size());
    void* wd_dev = alloc_up(wd_bytes.data(), wd_bytes.size());
    auto* x_dev = static_cast<float*>(alloc_up(x_host.data(), x_host.size() * sizeof(float)));
    auto* eids_dev = static_cast<uint32_t*>(alloc_up(eids.data(), eids.size() * sizeof(uint32_t)));
    auto* ewts_dev = static_cast<float*>(alloc_up(ewts.data(), ewts.size() * sizeof(float)));
    auto* y_v1_dev = static_cast<float*>(alloc_up(nullptr, y_ref.size() * sizeof(float)));
    auto* y_v3_dev = static_cast<float*>(alloc_up(nullptr, y_ref.size() * sizeof(float)));

    arcjet::xe::mtp::ExpertUnionScratch scratch{};
    const uint64_t scratch_bytes =
        arcjet::xe::mtp::expert_union_scratch_bytes(tc.M, tc.TOP_K, tc.E, tc.D, tc.INTER);
    void* scratch_dev = alloc_up(nullptr, scratch_bytes);
    arcjet::xe::mtp::bind_expert_union_scratch(scratch_dev, tc.M, tc.TOP_K, tc.E, tc.D, tc.INTER,
                                               scratch);

    arcjet::xe::QuantMatrixView vg{wg_dev, arcjet::ArcjetDType::W4_XE, tc.INTER, tc.D, tc.gs,
                                   tc.has_zp, wg_stride};
    arcjet::xe::QuantMatrixView vu{wu_dev, arcjet::ArcjetDType::W4_XE, tc.INTER, tc.D, tc.gs,
                                   tc.has_zp, wu_stride};
    arcjet::xe::QuantMatrixView vd{wd_dev, arcjet::ArcjetDType::W4_XE, tc.D, tc.INTER, tc.gs,
                                   tc.has_zp, wd_stride};

    setenv("ARCJET_T38_MOE_EU_V3", "0", 1);
    ASSERT_TRUE(arcjet::xe::mtp::moe_eu_v3_enabled() == false);
    ASSERT_TRUE(ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::mtp::moe_swiglu_expert_union(exec, vg, vu, vd, eids_dev, ewts_dev, tc.M,
                                                         tc.TOP_K, tc.E, x_dev, scratch, y_v1_dev)
                    .ok());
    ASSERT_TRUE(ctx.submit_and_sync().ok());

    unsetenv("ARCJET_T38_MOE_EU_V3");
    ASSERT_TRUE(arcjet::xe::mtp::moe_eu_v3_enabled() == true);
    ASSERT_TRUE(ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::mtp::moe_swiglu_expert_union(exec, vg, vu, vd, eids_dev, ewts_dev, tc.M,
                                                         tc.TOP_K, tc.E, x_dev, scratch, y_v3_dev)
                    .ok());
    ASSERT_TRUE(ctx.submit_and_sync().ok());

    std::vector<float> y_v1(y_ref.size()), y_v3(y_ref.size());
    ASSERT_TRUE(alloc.download_from_device(y_v1.data(), y_v1_dev, y_v1.size() * sizeof(float)).ok());
    ASSERT_TRUE(alloc.download_from_device(y_v3.data(), y_v3_dev, y_v3.size() * sizeof(float)).ok());

    double err_v3_ref = 0.0, err_v3_v1 = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
      err_v3_ref = std::max(err_v3_ref, static_cast<double>(std::fabs(y_ref[i] - y_v3[i])));
      err_v3_v1 = std::max(err_v3_v1, static_cast<double>(std::fabs(y_v1[i] - y_v3[i])));
    }
    std::printf(
        "  [expert_union_v3] E=%u D=%u INTER=%u M=%u gs=%u zp=%u err_vs_ref=%.3e err_vs_v1=%.3e\n",
        tc.E, tc.D, tc.INTER, tc.M, tc.gs, tc.has_zp ? 1u : 0u, err_v3_ref, err_v3_v1);
    ASSERT_TRUE(err_v3_ref <= 2e-5);
    ASSERT_TRUE(err_v3_v1 <= 2e-5);

    alloc.free_device_arena(wg_dev);
    alloc.free_device_arena(wu_dev);
    alloc.free_device_arena(wd_dev);
    alloc.free_device_arena(x_dev);
    alloc.free_device_arena(eids_dev);
    alloc.free_device_arena(ewts_dev);
    alloc.free_device_arena(y_v1_dev);
    alloc.free_device_arena(y_v3_dev);
    alloc.free_device_arena(scratch_dev);
  }

  if (had_v2) {
    setenv("ARCJET_T34_MOE_EU_V2", saved_v2.c_str(), 1);
  } else {
    unsetenv("ARCJET_T34_MOE_EU_V2");
  }
  if (had_v3) {
    setenv("ARCJET_T38_MOE_EU_V3", saved_v3.c_str(), 1);
  } else {
    unsetenv("ARCJET_T38_MOE_EU_V3");
  }
}

ARCJET_TEST(gpu_t38_ze_arena_skip_zero_preserves_residency_and_telemetry) {
  arcjet::runtime::ZeContext ctx;
  ASSERT_TRUE(ctx.init().ok());
  arcjet::runtime::ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, 1ULL * 1024 * 1024 * 1024).ok());

  ASSERT_EQ(alloc.total_shmem_huge_bytes(), 0ULL);
  ASSERT_TRUE(std::fabs(alloc.hugepage_coverage_ratio() - 0.0) <= 1e-12);

  // Unaligned >= 2 MiB request with zero_fill=false: must round to 2 MiB multiple (6 MiB),
  // align base pointer to >= 2 MiB, preserve residency, skip gpu_fill_zero, and track hugepages.
  constexpr uint64_t kReqBytes = 4ULL * 1024 * 1024 + 4096ULL;
  constexpr uint64_t kExpectedMapped = 6ULL * 1024 * 1024;
  auto r = alloc.alloc_device_arena(kReqBytes, /*zero_fill=*/false);
  ASSERT_TRUE(r.ok());
  void* ptr = r.value();
  ASSERT_TRUE(ptr != nullptr);
  ASSERT_EQ(reinterpret_cast<uintptr_t>(ptr) % arcjet::runtime::kGpuPageSize2M, uintptr_t(0));

  const auto* info = alloc.get_arena_info(ptr);
  ASSERT_TRUE(info != nullptr);
  ASSERT_EQ(info->requested_bytes, kReqBytes);
  ASSERT_EQ(info->mapped_bytes, kExpectedMapped);
  ASSERT_TRUE(info->resident);
  ASSERT_TRUE(!info->prefaulted);

  std::vector<uint32_t> pattern(1024, 0xA55A3CC3u);
  ASSERT_TRUE(alloc.upload_to_device(ptr, pattern.data(), pattern.size() * sizeof(uint32_t)).ok());
  alloc.record_arena_upload_complete(ptr);

  std::vector<uint32_t> readback(1024, 0u);
  ASSERT_TRUE(alloc.download_from_device(readback.data(), ptr, readback.size() * sizeof(uint32_t)).ok());
  ASSERT_EQ(std::memcmp(pattern.data(), readback.data(), pattern.size() * sizeof(uint32_t)), 0);

  const auto* info_after = alloc.get_arena_info(ptr);
  ASSERT_TRUE(info_after != nullptr);
  ASSERT_EQ(alloc.total_shmem_huge_bytes(), info_after->shmem_huge_delta_bytes);
  const double cov = alloc.hugepage_coverage_ratio();
  ASSERT_TRUE(cov >= 0.0 && cov <= 1.0);

  alloc.free_device_arena(ptr);
  ASSERT_EQ(alloc.total_device_bytes(), 0ULL);
  ASSERT_EQ(alloc.total_shmem_huge_bytes(), 0ULL);
  ASSERT_TRUE(std::fabs(alloc.hugepage_coverage_ratio() - 0.0) <= 1e-12);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
