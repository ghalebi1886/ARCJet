// Ticket 25: GPU tests for the wide-M dense matmul behind the wide copy-block verify.
//
//   * gpu_wide_matmul_bit_identical_to_chunked: `small_m_matmul_wide_f32` must reproduce the existing
//     host-chunked `small_m_matmul_f32` BIT FOR BIT for every M the wide verify uses, on shapes that
//     hit both the k_par == 1 and the k_par > 1 kernel paths, and must agree with a CPU reference.
//   * gpu_wide_matmul_microbench: one launch vs ceil(M/5) launches over weights that do not fit in
//     cache (prints ms and effective weight GB/s; asserts nothing about speed). Only with
//     ARCJET_WIDE_BENCH=1 so the unit run stays fast.
//
// NOT run by the builder (no GPU on the build host): the NAS runner executes it under the GPU lock.
#include "test_harness.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

struct Gpu {
  arcjet::runtime::ZeContext ctx;
  arcjet::runtime::ZeModuleCache modules;
  arcjet::runtime::ZeArenaAllocator alloc;
  arcjet::xe::XeExecContext exec{};

  bool init(uint64_t arena_bytes) {
    if (!ctx.init().ok()) return false;
    if (!modules.init(&ctx, "arl-h").ok()) return false;
    if (!alloc.init(&ctx, arena_bytes).ok()) return false;
    exec.ctx = &ctx;
    exec.modules = &modules;
    exec.cmd_list = ctx.primary_cmd_list();
    exec.auto_barrier = true;
    return arcjet::xe::mtp::init(exec).ok();
  }
  void* up(const void* src, size_t bytes) {
    auto r = alloc.alloc_device_arena(std::max<size_t>(bytes, 4096));
    if (!r.ok()) return nullptr;
    if (src && bytes > 0 && !alloc.upload_to_device(r.value(), src, bytes).ok()) return nullptr;
    return r.value();
  }
};

struct PackedMatrix {
  std::vector<uint8_t> bytes;
  std::vector<float> deq;  // exact dequantized FP32 weights, row-major [N, K]
  uint32_t N = 0;
  uint32_t K = 0;
  uint16_t group_size = 32;
  arcjet::ArcjetDType dtype = arcjet::ArcjetDType::W4_XE;
};

bool make_matrix(arcjet::ArcjetDType dtype, uint32_t N, uint32_t K, std::mt19937& rng,
                 PackedMatrix& out) {
  out.dtype = dtype;
  out.N = N;
  out.K = K;
  out.group_size = 32;
  const auto src = rand_f32(rng, static_cast<size_t>(N) * K, 0.25f);
  out.deq.resize(static_cast<size_t>(N) * K);
  if (dtype == arcjet::ArcjetDType::FP32) {
    out.bytes.resize(src.size() * sizeof(float));
    std::memcpy(out.bytes.data(), src.data(), out.bytes.size());
    out.deq = src;
    return true;
  }
  if (!arcjet::pack::quantize_f32_to_xe(dtype, out.group_size, N, K, src.data(), out.bytes).ok()) {
    return false;
  }
  return arcjet::cpu::dequant_matrix(dtype, out.bytes.data(), out.deq.data(), N, K, out.group_size,
                                     false);
}

}  // namespace

ARCJET_TEST(gpu_wide_matmul_bit_identical_to_chunked) {
  Gpu g;
  ASSERT_TRUE(g.init(1ULL * 1024 * 1024 * 1024));

  struct Shape {
    uint32_t N;
    uint32_t K;
    const char* why;
  };
  // (512, 2048): few column blocks -> intra-work-group k_par > 1 (barrier / reduction path).
  // (2048, 512): many column blocks, short K -> k_par == 1.
  // (104, 1024): N not a multiple of 16 -> tail column-block guards.
  const Shape shapes[] = {{512, 2048, "k_par>1"}, {2048, 512, "k_par==1"}, {104, 1024, "tail"}};
  const arcjet::ArcjetDType dtypes[] = {arcjet::ArcjetDType::FP16_XE, arcjet::ArcjetDType::W8_XE,
                                        arcjet::ArcjetDType::W4_XE, arcjet::ArcjetDType::FP32};
  const uint32_t Ms[] = {1, 2, 5, 6, 7, 9, 10, 11, 13, 17, 25, 33};

  std::mt19937 rng(25025u);
  for (auto dtype : dtypes) {
    for (const auto& sh : shapes) {
      PackedMatrix pm;
      ASSERT_TRUE(make_matrix(dtype, sh.N, sh.K, rng, pm));
      void* w_dev = g.up(pm.bytes.data(), pm.bytes.size());
      ASSERT_TRUE(w_dev != nullptr);
      arcjet::xe::QuantMatrixView W{w_dev, dtype, sh.N, sh.K, pm.group_size, false,
                                    static_cast<uint64_t>(pm.bytes.size())};
      for (uint32_t M : Ms) {
        const auto a_host = rand_f32(rng, static_cast<size_t>(M) * sh.K, 0.5f);
        auto* a_dev = static_cast<float*>(g.up(a_host.data(), a_host.size() * sizeof(float)));
        auto* c_chunk = static_cast<float*>(g.up(nullptr, static_cast<size_t>(M) * sh.N * 4));
        auto* c_wide = static_cast<float*>(g.up(nullptr, static_cast<size_t>(M) * sh.N * 4));
        ASSERT_TRUE(a_dev && c_chunk && c_wide);

        ASSERT_TRUE(g.ctx.reset_cmd_list().ok());
        ASSERT_TRUE(arcjet::xe::mtp::small_m_matmul_f32(g.exec, W, a_dev, c_chunk, M).ok());
        ASSERT_TRUE(arcjet::xe::mtp::small_m_matmul_wide_f32(g.exec, W, a_dev, c_wide, M).ok());
        ASSERT_TRUE(g.ctx.submit_and_sync().ok());

        std::vector<float> h_chunk(static_cast<size_t>(M) * sh.N), h_wide(h_chunk.size());
        ASSERT_TRUE(
            g.alloc.download_from_device(h_chunk.data(), c_chunk, h_chunk.size() * 4).ok());
        ASSERT_TRUE(g.alloc.download_from_device(h_wide.data(), c_wide, h_wide.size() * 4).ok());
        // 1. Bit identity with the chunked path (the property the wide verify relies on).
        const bool identical =
            std::memcmp(h_chunk.data(), h_wide.data(), h_chunk.size() * sizeof(float)) == 0;
        if (!identical) {
          size_t first = 0;
          while (first < h_chunk.size() && h_chunk[first] == h_wide[first]) ++first;
          std::printf("  [wide-matmul] MISMATCH dtype=%u %s M=%u first differing element %zu "
                      "(chunked=%.9g wide=%.9g)\n",
                      static_cast<uint32_t>(dtype), sh.why, M, first, h_chunk[first], h_wide[first]);
        }
        ASSERT_TRUE(identical);

        // 2. Both agree with a CPU reference (so "identical" cannot mean "identically wrong").
        double max_err = 0.0, max_ref = 0.0;
        for (uint32_t t = 0; t < M; ++t) {
          std::vector<float> y(sh.N);
          arcjet::cpu::gemv_f32_nt(a_host.data() + static_cast<size_t>(t) * sh.K, pm.deq.data(),
                                   y.data(), sh.N, sh.K);
          for (uint32_t n = 0; n < sh.N; ++n) {
            max_err = std::max(max_err,
                               static_cast<double>(std::fabs(y[n] - h_wide[t * sh.N + n])));
            max_ref = std::max(max_ref, static_cast<double>(std::fabs(y[n])));
          }
        }
        ASSERT_TRUE(max_err <= 1e-3 * std::max(1.0, max_ref));

        g.alloc.free_device_arena(a_dev);
        g.alloc.free_device_arena(c_chunk);
        g.alloc.free_device_arena(c_wide);
      }
      std::printf("  [wide-matmul] dtype=%u N=%u K=%u (%s): wide == chunked bitwise for M in "
                  "{1,2,5,6,7,9,10,11,13,17,25,33}\n",
                  static_cast<uint32_t>(dtype), sh.N, sh.K, sh.why);
      g.alloc.free_device_arena(w_dev);
    }
  }
}

ARCJET_TEST(gpu_wide_matmul_microbench) {
  const char* env = std::getenv("ARCJET_WIDE_BENCH");
  if (env == nullptr || env[0] != '1') {
    std::printf("  [wide-bench] skipped (set ARCJET_WIDE_BENCH=1)\n");
    return;
  }
  Gpu g;
  ASSERT_TRUE(g.init(2ULL * 1024 * 1024 * 1024));

  // lm_head-class matrix (W4, 8192 x 2048 = 8.5 MB); 16 distinct copies are swept round-robin so a
  // call never finds its weights in cache (128 MB >> the GPU caches).
  constexpr uint32_t N = 8192, K = 2048, kCopies = 16, kReps = 64;
  std::mt19937 rng(777u);
  PackedMatrix pm;
  ASSERT_TRUE(make_matrix(arcjet::ArcjetDType::W4_XE, N, K, rng, pm));
  std::vector<void*> w_dev;
  for (uint32_t i = 0; i < kCopies; ++i) {
    void* p = g.up(pm.bytes.data(), pm.bytes.size());
    ASSERT_TRUE(p != nullptr);
    w_dev.push_back(p);
  }
  const double w_bytes = static_cast<double>(pm.bytes.size());

  for (uint32_t M : {9u, 13u, 17u, 25u, 33u}) {
    const auto a_host = rand_f32(rng, static_cast<size_t>(M) * K, 0.5f);
    auto* a_dev = static_cast<float*>(g.up(a_host.data(), a_host.size() * 4));
    auto* c_dev = static_cast<float*>(g.up(nullptr, static_cast<size_t>(M) * N * 4));
    ASSERT_TRUE(a_dev && c_dev);
    double ms[2] = {0.0, 0.0};
    for (int variant = 0; variant < 2; ++variant) {  // 0 = host-chunked, 1 = wide
      // warm-up
      for (uint32_t rep = 0; rep < 2; ++rep) {
        arcjet::xe::QuantMatrixView W{w_dev[rep % kCopies], arcjet::ArcjetDType::W4_XE, N, K, 32,
                                      false, static_cast<uint64_t>(pm.bytes.size())};
        ASSERT_TRUE(g.ctx.reset_cmd_list().ok());
        ASSERT_TRUE((variant == 0
                         ? arcjet::xe::mtp::small_m_matmul_f32(g.exec, W, a_dev, c_dev, M)
                         : arcjet::xe::mtp::small_m_matmul_wide_f32(g.exec, W, a_dev, c_dev, M))
                        .ok());
        ASSERT_TRUE(g.ctx.submit_and_sync().ok());
      }
      ASSERT_TRUE(g.ctx.reset_cmd_list().ok());
      for (uint32_t rep = 0; rep < kReps; ++rep) {
        arcjet::xe::QuantMatrixView W{w_dev[rep % kCopies], arcjet::ArcjetDType::W4_XE, N, K, 32,
                                      false, static_cast<uint64_t>(pm.bytes.size())};
        ASSERT_TRUE((variant == 0
                         ? arcjet::xe::mtp::small_m_matmul_f32(g.exec, W, a_dev, c_dev, M)
                         : arcjet::xe::mtp::small_m_matmul_wide_f32(g.exec, W, a_dev, c_dev, M))
                        .ok());
      }
      const auto t0 = std::chrono::steady_clock::now();
      ASSERT_TRUE(g.ctx.submit_and_sync().ok());
      const auto t1 = std::chrono::steady_clock::now();
      ms[variant] = std::chrono::duration<double, std::milli>(t1 - t0).count() / kReps;
    }
    std::printf("  [wide-bench] W4 %ux%u M=%2u: chunked=%.3f ms (%.1f GB/s of weights)  wide=%.3f ms "
                "(%.1f GB/s)  speedup=%.2fx\n",
                N, K, M, ms[0], w_bytes / (ms[0] * 1e6), ms[1], w_bytes / (ms[1] * 1e6),
                ms[0] / ms[1]);
    g.alloc.free_device_arena(a_dev);
    g.alloc.free_device_arena(c_dev);
  }
  for (void* p : w_dev) g.alloc.free_device_arena(p);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
