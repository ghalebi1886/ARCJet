#include "test_harness.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/xe_dispatch.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

namespace {

using Clock = std::chrono::steady_clock;

std::vector<float> random_floats(size_t n, uint32_t seed, float scale = 0.25f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

std::vector<uint8_t> random_bytes(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> v(n);
  for (auto& x : v) x = static_cast<uint8_t>(rng() & 0xFFu);
  return v;
}

std::vector<uint8_t> pack_dummy_matrix(arcjet::ArcjetDType dtype, size_t N, size_t K,
                                       uint16_t gs, uint32_t seed) {
  switch (dtype) {
    case arcjet::ArcjetDType::FP32: {
      auto wf = random_floats(N * K, seed);
      std::vector<uint8_t> out(wf.size() * sizeof(float));
      std::memcpy(out.data(), wf.data(), out.size());
      return out;
    }
    case arcjet::ArcjetDType::FP16_XE: {
      auto wf = random_floats(N * K, seed);
      std::vector<uint8_t> out(arcjet::cpu::fp16_xe_bytes(N, K));
      arcjet::cpu::pack_fp16_xe(wf.data(), out.data(), N, K);
      return out;
    }
    case arcjet::ArcjetDType::Q8_0_XE:
    case arcjet::ArcjetDType::W8_XE: {
      const size_t ng = (K + gs - 1) / gs;
      std::vector<int8_t> q(N * K, 3);
      std::vector<uint16_t> sc(N * ng, arcjet::cpu::fp32_to_fp16(0.01f));
      std::vector<uint8_t> out(arcjet::cpu::w8_xe_bytes(N, K, gs));
      arcjet::cpu::pack_w8_xe(q.data(), sc.data(), out.data(), N, K, gs);
      return out;
    }
    case arcjet::ArcjetDType::W4_XE: {
      const size_t ng = (K + gs - 1) / gs;
      std::vector<uint8_t> q4(N * K, 9);
      std::vector<uint16_t> sc(N * ng, arcjet::cpu::fp32_to_fp16(0.02f));
      std::vector<uint8_t> out(arcjet::cpu::w4_xe_bytes(N, K, gs, false));
      arcjet::cpu::pack_w4_xe(q4.data(), sc.data(), nullptr, out.data(), N, K, gs);
      return out;
    }
    case arcjet::ArcjetDType::IQ4_XS_XE: {
      auto gguf = random_bytes(N * (K / 256) * 136, seed);
      std::vector<uint8_t> out(arcjet::cpu::iq4_xs_xe_bytes(N, K));
      arcjet::cpu::pack_iq4_xs_xe_from_gguf(gguf.data(), out.data(), N, K);
      return out;
    }
    case arcjet::ArcjetDType::Q4_K_XE: {
      auto gguf = random_bytes(N * (K / 256) * 144, seed);
      std::vector<uint8_t> out(arcjet::cpu::q4_k_xe_bytes(N, K));
      arcjet::cpu::pack_q4_k_xe_from_gguf(gguf.data(), out.data(), N, K);
      return out;
    }
    case arcjet::ArcjetDType::Q5_K_XE: {
      auto gguf = random_bytes(N * (K / 256) * 176, seed);
      std::vector<uint8_t> out(arcjet::cpu::q5_k_xe_bytes(N, K));
      arcjet::cpu::pack_q5_k_xe_from_gguf(gguf.data(), out.data(), N, K);
      return out;
    }
    case arcjet::ArcjetDType::Q6_K_XE: {
      auto gguf = random_bytes(N * (K / 256) * 210, seed);
      std::vector<uint8_t> out(arcjet::cpu::q6_k_xe_bytes(N, K));
      arcjet::cpu::pack_q6_k_xe_from_gguf(gguf.data(), out.data(), N, K);
      return out;
    }
    default:
      return {};
  }
}

struct BenchEnv {
  arcjet::runtime::ZeContext ctx;
  arcjet::runtime::ZeModuleCache modules;
  arcjet::runtime::ZeArenaAllocator alloc;
  arcjet::xe::XeExecContext exec;

  void init() {
    ASSERT_TRUE(ctx.init().ok());
    ASSERT_TRUE(modules.init(&ctx).ok());
    ASSERT_TRUE(alloc.init(&ctx, 1ULL * 1024 * 1024 * 1024).ok());
    exec.ctx = &ctx;
    exec.modules = &modules;
    exec.cmd_list = ctx.primary_cmd_list();
    exec.auto_barrier = true;
    ASSERT_TRUE(arcjet::xe::gemv::init(exec).ok());
    ASSERT_TRUE(arcjet::xe::seq::init(exec).ok());
    ASSERT_TRUE(arcjet::xe::gemm::init(exec).ok());
  }
};

double bench_dense(BenchEnv& env, const char* label, arcjet::ArcjetDType dtype, uint16_t gs,
                   uint32_t M, uint32_t N, uint32_t K, int iters = 20) {
  auto packed = pack_dummy_matrix(dtype, N, K, gs, 42);
  auto a_host = random_floats(static_cast<size_t>(M) * K, 43);

  void* w_dev = env.alloc.alloc_device_arena(packed.size()).value();
  void* a_dev = env.alloc.alloc_device_arena(a_host.size() * sizeof(float)).value();
  void* c_dev = env.alloc.alloc_device_arena(static_cast<size_t>(M) * N * sizeof(float)).value();
  ASSERT_TRUE(env.alloc.upload_to_device(w_dev, packed.data(), packed.size()).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(a_dev, a_host.data(), a_host.size() * sizeof(float)).ok());

  arcjet::xe::QuantMatrixView view{w_dev, dtype, N, K, gs, false, 0};

  // Pre-record 10 back-to-back dispatches inside a single command list to measure kernel compute
  constexpr int kBatch = 10;
  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  for (int b = 0; b < kBatch; ++b) {
    ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, view, static_cast<const float*>(a_dev),
                                             static_cast<float*>(c_dev), M)
                    .ok());
  }

  // Warmup
  for (int w = 0; w < 3; ++w) {
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
  }

  std::vector<double> us_samples;
  us_samples.reserve(iters);
  for (int it = 0; it < iters; ++it) {
    const auto t0 = Clock::now();
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    const auto t1 = Clock::now();
    const double us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kBatch);
    us_samples.push_back(us);
  }
  std::sort(us_samples.begin(), us_samples.end());
  const double med_us = us_samples[us_samples.size() / 2];
  const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
  const double tflops = flops / (med_us * 1e6);

  std::printf("[BENCH] dense %-12s M=%3u N=%4u K=%4u : %8.2f us | %6.2f TFLOPS/TOPS\n", label, M, N,
              K, med_us, tflops);

  env.alloc.free_device_arena(w_dev);
  env.alloc.free_device_arena(a_dev);
  env.alloc.free_device_arena(c_dev);
  return tflops;
}

double bench_moe_mixed(BenchEnv& env, const char* label, arcjet::ArcjetDType gu_dtype,
                       uint16_t gu_gs, arcjet::ArcjetDType dn_dtype, uint16_t dn_gs, uint32_t T,
                       uint32_t num_experts = 256, uint32_t top_k = 8, uint32_t D = 2048,
                       uint32_t inter = 512, int iters = 15, bool skewed = false) {
  auto g1 = pack_dummy_matrix(gu_dtype, inter, D, gu_gs, 100);
  auto u1 = pack_dummy_matrix(gu_dtype, inter, D, gu_gs, 101);
  auto d1 = pack_dummy_matrix(dn_dtype, D, inter, dn_gs, 102);

  const uint64_t g_stride = g1.size();
  const uint64_t u_stride = u1.size();
  const uint64_t d_stride = d1.size();

  void* wg_dev = env.alloc.alloc_device_arena(g_stride * num_experts).value();
  void* wu_dev = env.alloc.alloc_device_arena(u_stride * num_experts).value();
  void* wd_dev = env.alloc.alloc_device_arena(d_stride * num_experts).value();
  std::vector<uint8_t> g_all(g_stride * num_experts);
  std::vector<uint8_t> u_all(u_stride * num_experts);
  std::vector<uint8_t> d_all(d_stride * num_experts);
  for (uint32_t e = 0; e < num_experts; ++e) {
    std::memcpy(g_all.data() + e * g_stride, g1.data(), g_stride);
    std::memcpy(u_all.data() + e * u_stride, u1.data(), u_stride);
    std::memcpy(d_all.data() + e * d_stride, d1.data(), d_stride);
  }
  ASSERT_TRUE(env.alloc.upload_to_device(wg_dev, g_all.data(), g_all.size()).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(wu_dev, u_all.data(), u_all.size()).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(wd_dev, d_all.data(), d_all.size()).ok());

  std::mt19937 rng(777 + T);
  std::vector<uint32_t> eids(T * top_k);
  std::vector<float> ew(T * top_k, 1.0f / static_cast<float>(top_k));
  std::vector<uint32_t> counts(num_experts, 0u);
  for (uint32_t i = 0; i < T * top_k; ++i) {
    uint32_t eid;
    if (skewed && (i % top_k) < 3u) {
      // 37.5% of traffic clustered into 24 hot experts -> exercises c=60..200 multi-M buckets
      eid = rng() % std::min(24u, num_experts);
    } else {
      eid = rng() % num_experts;
    }
    eids[i] = eid;
    counts[eid]++;
  }
  const bool gu_is_dequant = (gu_dtype == arcjet::ArcjetDType::IQ4_XS_XE ||
                              gu_dtype == arcjet::ArcjetDType::Q4_K_XE ||
                              gu_dtype == arcjet::ArcjetDType::Q5_K_XE ||
                              gu_dtype == arcjet::ArcjetDType::Q6_K_XE);
  const bool dn_supports_m32 = (dn_dtype == arcjet::ArcjetDType::IQ4_XS_XE ||
                                dn_dtype == arcjet::ArcjetDType::Q4_K_XE ||
                                dn_dtype == arcjet::ArcjetDType::Q5_K_XE ||
                                dn_dtype == arcjet::ArcjetDType::Q6_K_XE ||
                                ((dn_dtype == arcjet::ArcjetDType::W8_XE ||
                                  dn_dtype == arcjet::ArcjetDType::Q8_0_XE) &&
                                 dn_gs == 32u));
  const uint32_t tile_m = (gu_is_dequant && dn_supports_m32) ? 32u : 16u;
  uint32_t active_e = 0u;
  uint32_t total_tiles = 0u;
  for (uint32_t c : counts) {
    if (c > 0u) {
      ++active_e;
      total_tiles += (c + tile_m - 1u) / tile_m;
    }
  }
  auto x_host = random_floats(static_cast<size_t>(T) * D, 778);

  void* x_dev = env.alloc.alloc_device_arena(x_host.size() * sizeof(float)).value();
  void* eids_dev = env.alloc.alloc_device_arena(eids.size() * sizeof(uint32_t)).value();
  void* ew_dev = env.alloc.alloc_device_arena(ew.size() * sizeof(float)).value();
  void* g_scr = env.alloc.alloc_device_arena(static_cast<size_t>(T) * inter * sizeof(float)).value();
  void* u_scr = env.alloc.alloc_device_arena(static_cast<size_t>(T) * inter * sizeof(float)).value();
  void* o_scr = env.alloc.alloc_device_arena(static_cast<size_t>(T) * D * sizeof(float)).value();
  void* y_dev = env.alloc.alloc_device_arena(static_cast<size_t>(T) * D * sizeof(float)).value();

  ASSERT_TRUE(env.alloc.upload_to_device(x_dev, x_host.data(), x_host.size() * sizeof(float)).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(eids_dev, eids.data(), eids.size() * sizeof(uint32_t)).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(ew_dev, ew.data(), ew.size() * sizeof(float)).ok());

  arcjet::xe::QuantMatrixView wg{wg_dev, gu_dtype, inter, D, gu_gs, false, g_stride};
  arcjet::xe::QuantMatrixView wu{wu_dev, gu_dtype, inter, D, gu_gs, false, u_stride};
  arcjet::xe::QuantMatrixView wd{wd_dev, dn_dtype, D, inter, dn_gs, false, d_stride};

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::gemm::moe_swiglu_prefill(
                  env.exec, wg, wu, wd, static_cast<const uint32_t*>(eids_dev),
                  static_cast<const float*>(ew_dev), T, top_k, static_cast<const float*>(x_dev),
                  static_cast<float*>(g_scr), static_cast<float*>(u_scr),
                  static_cast<float*>(o_scr), static_cast<float*>(y_dev))
                  .ok());

  for (int w = 0; w < 3; ++w) ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  std::vector<double> us_samples;
  us_samples.reserve(iters);
  for (int it = 0; it < iters; ++it) {
    const auto t0 = Clock::now();
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    const auto t1 = Clock::now();
    us_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  std::sort(us_samples.begin(), us_samples.end());
  const double med_us = us_samples[us_samples.size() / 2];
  const double flops = 3.0 * 2.0 * static_cast<double>(T) * static_cast<double>(top_k) *
                       static_cast<double>(D) * static_cast<double>(inter);
  const double tflops = flops / (med_us * 1e6);
  const double touched_bytes =
      static_cast<double>(active_e) * static_cast<double>(g_stride + u_stride + d_stride);
  const double eff_gbs = touched_bytes / (med_us * 1e3);

  const double tiles_per_e =
      (active_e > 0u) ? (static_cast<double>(total_tiles) / static_cast<double>(active_e)) : 0.0;
  std::printf("[BENCH] moe   %-18s T=%4u E=%3u(%3u) tiles=%4u(%.2fx m%u) K=%u %s: %8.2f us | %6.2f TOPS | %6.2f GB/s\n",
              label, T, num_experts, active_e, total_tiles, tiles_per_e, tile_m, top_k,
              skewed ? "skew" : "unif", med_us, tflops, eff_gbs);

  env.alloc.free_device_arena(wg_dev);
  env.alloc.free_device_arena(wu_dev);
  env.alloc.free_device_arena(wd_dev);
  env.alloc.free_device_arena(x_dev);
  env.alloc.free_device_arena(eids_dev);
  env.alloc.free_device_arena(ew_dev);
  env.alloc.free_device_arena(g_scr);
  env.alloc.free_device_arena(u_scr);
  env.alloc.free_device_arena(o_scr);
  env.alloc.free_device_arena(y_dev);
  return tflops;
}

double bench_moe(BenchEnv& env, const char* label, arcjet::ArcjetDType dtype, uint16_t gs,
                 uint32_t T, uint32_t num_experts = 256, uint32_t top_k = 8, uint32_t D = 2048,
                 uint32_t inter = 512, int iters = 15, bool skewed = false) {
  return bench_moe_mixed(env, label, dtype, gs, dtype, gs, T, num_experts, top_k, D, inter, iters,
                         skewed);
}

}  // namespace

ARCJET_TEST(xe_gemm_prefill_xmx_throughput_gates) {
  BenchEnv env;
  env.init();

  std::printf("\n=== ARCJet T08 Dense XMX Prefill Microbenchmarks [M,2048]x[2048,2048] ===\n");
  const double w8_32 = bench_dense(env, "W8_XE(128)", arcjet::ArcjetDType::W8_XE, 128, 32, 2048, 2048);
  const double w8_128 = bench_dense(env, "W8_XE(128)", arcjet::ArcjetDType::W8_XE, 128, 128, 2048, 2048);
  const double w8_512 = bench_dense(env, "W8_XE(128)", arcjet::ArcjetDType::W8_XE, 128, 512, 2048, 2048);
  (void)w8_32;

  bench_dense(env, "Q8_0_XE(32)", arcjet::ArcjetDType::Q8_0_XE, 32, 128, 2048, 2048);
  bench_dense(env, "Q8_0_XE(32)", arcjet::ArcjetDType::Q8_0_XE, 32, 512, 2048, 2048);

  bench_dense(env, "FP16_XE", arcjet::ArcjetDType::FP16_XE, 0, 32, 2048, 2048);
  bench_dense(env, "FP16_XE", arcjet::ArcjetDType::FP16_XE, 0, 128, 2048, 2048);
  const double fp16_512 = bench_dense(env, "FP16_XE", arcjet::ArcjetDType::FP16_XE, 0, 512, 2048, 2048);

  bench_dense(env, "W4_XE(32)", arcjet::ArcjetDType::W4_XE, 32, 128, 2048, 2048);
  const double w4_512 = bench_dense(env, "W4_XE(32)", arcjet::ArcjetDType::W4_XE, 32, 512, 2048, 2048);
  bench_dense(env, "W4_XE(128)", arcjet::ArcjetDType::W4_XE, 128, 512, 2048, 2048);
  bench_dense(env, "IQ4_XS_XE", arcjet::ArcjetDType::IQ4_XS_XE, 256, 512, 2048, 2048);
  bench_dense(env, "Q4_K_XE", arcjet::ArcjetDType::Q4_K_XE, 256, 512, 2048, 2048);
  bench_dense(env, "Q5_K_XE", arcjet::ArcjetDType::Q5_K_XE, 256, 512, 2048, 2048);
  bench_dense(env, "Q6_K_XE", arcjet::ArcjetDType::Q6_K_XE, 256, 512, 2048, 2048);

  std::printf("\n=== ARCJet T08b HC / Router / DeltaNet Prefill Shapes (M=512) ===\n");
  bench_dense(env, "Q8_0 HC_dn", arcjet::ArcjetDType::Q8_0_XE, 32, 512, 260, 8192);
  bench_dense(env, "W8_128 HC_dn", arcjet::ArcjetDType::W8_XE, 128, 512, 260, 8192);
  bench_dense(env, "Q8_0 HC_up", arcjet::ArcjetDType::Q8_0_XE, 32, 512, 8192, 256);
  bench_dense(env, "FP32 Router", arcjet::ArcjetDType::FP32, 0, 512, 256, 2048);
  bench_dense(env, "Q8_0 DN_qkvz", arcjet::ArcjetDType::Q8_0_XE, 32, 512, 12288, 2048);
  bench_dense(env, "W4_32 DN_qkvz", arcjet::ArcjetDType::W4_XE, 32, 512, 12288, 2048);
  bench_dense(env, "IQ4_XS DN_qkvz", arcjet::ArcjetDType::IQ4_XS_XE, 256, 512, 12288, 2048);
  bench_dense(env, "Q8_0 DN_ba", arcjet::ArcjetDType::Q8_0_XE, 32, 512, 64, 2048);

  std::printf("\n=== ARCJet T07 Grouped-MoE SwiGLU Prefill [T,2048]->512->2048 (256E, top-8) ===\n");
  for (uint32_t T : {32u, 128u, 512u, 1024u, 2048u}) {
    const int iters = (T >= 1024u) ? 8 : 15;
    bench_moe(env, "W8_XE(128)", arcjet::ArcjetDType::W8_XE, 128, T, 256, 8, 2048, 512, iters);
    bench_moe(env, "Q8_0_XE(32)", arcjet::ArcjetDType::Q8_0_XE, 32, T, 256, 8, 2048, 512, iters);
    bench_moe(env, "W4_XE(128)", arcjet::ArcjetDType::W4_XE, 128, T, 256, 8, 2048, 512, iters);
    bench_moe(env, "W4_XE(32)", arcjet::ArcjetDType::W4_XE, 32, T, 256, 8, 2048, 512, iters);
    bench_moe(env, "IQ4_XS_XE", arcjet::ArcjetDType::IQ4_XS_XE, 256, T, 256, 8, 2048, 512, iters);
    bench_moe(env, "Q6_K_XE", arcjet::ArcjetDType::Q6_K_XE, 256, T, 256, 8, 2048, 512, iters);
    bench_moe_mixed(env, "IQ4_XS+Q6_K(mix)", arcjet::ArcjetDType::IQ4_XS_XE, 256,
                    arcjet::ArcjetDType::Q6_K_XE, 256, T, 256, 8, 2048, 512, iters);
    bench_moe_mixed(env, "Q6_K+Q8_0(mix)", arcjet::ArcjetDType::Q6_K_XE, 256,
                    arcjet::ArcjetDType::Q8_0_XE, 32, T, 256, 8, 2048, 512, iters);
  }
  std::printf("\n=== ARCJet T07 Skewed-Routing Grouped-MoE Prefill (Hot Experts c=60..200) ===\n");
  for (uint32_t T : {512u, 1024u, 2048u}) {
    const int iters = (T >= 1024u) ? 8 : 15;
    bench_moe(env, "W4_XE(32)", arcjet::ArcjetDType::W4_XE, 32, T, 256, 8, 2048, 512, iters, true);
    bench_moe(env, "W4_XE(128)", arcjet::ArcjetDType::W4_XE, 128, T, 256, 8, 2048, 512, iters, true);
    bench_moe(env, "W8_XE(128)", arcjet::ArcjetDType::W8_XE, 128, T, 256, 8, 2048, 512, iters, true);
    bench_moe(env, "IQ4_XS_XE", arcjet::ArcjetDType::IQ4_XS_XE, 256, T, 256, 8, 2048, 512, iters, true);
    bench_moe(env, "Q6_K_XE", arcjet::ArcjetDType::Q6_K_XE, 256, T, 256, 8, 2048, 512, iters, true);
  }

  // End-to-end matmul_f32 (FP32 A -> dynamic INT8/FP16 prep -> XMX dpas + group scales -> FP32 C)
  // throughput gates (>25x-45x faster than T05 naive 0.16-0.38 TFLOPS/TOPS):
  ASSERT_TRUE(w8_128 >= 9.0);
  ASSERT_TRUE(w8_512 >= 8.5);
  ASSERT_TRUE(fp16_512 >= 7.0);
  ASSERT_TRUE(w4_512 >= 5.5);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
