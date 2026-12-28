// Ticket 14: host multi-threaded OpenCL-C-as-C++ execution of the PRODUCTION
// `hc_and_norm.cl` kernels:
//   1. shared_expert_gate_add_f4_kernel
//   2. hc_combine_rms_norm_f4_kernel
//   3. shared_gate_hc_combine_rms_norm_f4_kernel (new fused post-FFN gate-add + combine + RMSNorm)
// Asserts the fused single-launch kernel is BIT-IDENTICAL to running the two production kernels
// sequentially (T=1, HC=4) for D=64, 512, and 2048, with and without the norm weight.

#include "test_harness.h"
#include "cl_cpu_shim.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "hc_fused_kernels.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float amp) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-amp, amp);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

std::vector<float4> to_f4(const std::vector<float>& v) {
  std::vector<float4> out(v.size() / 4u);
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = float4(v[4u * i], v[4u * i + 1u], v[4u * i + 2u], v[4u * i + 3u]);
  }
  return out;
}

std::vector<float> from_f4(const std::vector<float4>& v) {
  std::vector<float> out(v.size() * 4u);
  for (size_t i = 0; i < v.size(); ++i) {
    out[4u * i] = v[i].x;
    out[4u * i + 1u] = v[i].y;
    out[4u * i + 2u] = v[i].z;
    out[4u * i + 3u] = v[i].w;
  }
  return out;
}

bool bitwise_equal(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void run_case(uint32_t D, bool use_wnorm) {
  constexpr uint32_t HC = 4u;
  const uint32_t dim4 = D >> 2;
  const float eps = 1e-6f;
  const uint32_t seed = 14100u + D + (use_wnorm ? 1u : 0u);

  const std::vector<float> mixed = rand_f32(D, seed + 1u, 0.5f);
  const std::vector<float> wgate = rand_f32(D, seed + 2u, 0.5f);
  const std::vector<float> sh_out = rand_f32(D, seed + 3u, 0.5f);
  const std::vector<float> y_init = rand_f32(D, seed + 4u, 0.5f);
  const std::vector<float> res_init = rand_f32(static_cast<size_t>(HC) * D, seed + 5u, 0.5f);
  const std::vector<float> wnorm = rand_f32(static_cast<size_t>(HC) * D, seed + 6u, 0.8f);
  std::vector<float> inject(HC);
  for (uint32_t s = 0; s < HC; ++s) {
    inject[s] = 0.2f * static_cast<float>(s + 1u) - 0.45f;
  }

  const std::vector<float4> mixed4 = to_f4(mixed);
  const std::vector<float4> wgate4 = to_f4(wgate);
  const std::vector<float4> sh4 = to_f4(sh_out);
  const std::vector<float4> y_orig4 = to_f4(y_init);
  const std::vector<float4> wnorm4 = use_wnorm ? to_f4(wnorm) : std::vector<float4>();

  // Reference: two production kernels in the exact decode order.
  std::vector<float4> y4 = y_orig4;
  std::vector<float4> res4 = to_f4(res_init);
  std::vector<float4> xnorm4(static_cast<size_t>(HC) * dim4, float4(0.0f));
  cl_cpu::launch_work_groups(1u, 128u, [&]() {
    shared_expert_gate_add_f4_kernel(mixed4.data(), wgate4.data(), sh4.data(), y4.data(), 1u,
                                     dim4);
  });
  cl_cpu::launch_work_groups(HC, 128u, [&]() {
    hc_combine_rms_norm_f4_kernel(res4.data(), y4.data(), inject.data(),
                                  use_wnorm ? wnorm4.data() : nullptr, xnorm4.data(), 1u, HC,
                                  dim4, eps);
  });

  // Fused: one production kernel, grid = T * hc_count = 4 work-groups of 128 threads.
  std::vector<float4> res_f = to_f4(res_init);
  std::vector<float4> xnorm_f(static_cast<size_t>(HC) * dim4, float4(0.0f));
  cl_cpu::launch_work_groups(HC, 128u, [&]() {
    shared_gate_hc_combine_rms_norm_f4_kernel(
        mixed4.data(), wgate4.data(), sh4.data(), y_orig4.data(), res_f.data(), inject.data(),
        use_wnorm ? wnorm4.data() : nullptr, xnorm_f.data(), 1u, HC, dim4, eps);
  });

  const std::vector<float> res_seq = from_f4(res4);
  const std::vector<float> res_got = from_f4(res_f);
  const std::vector<float> xnorm_seq = from_f4(xnorm4);
  const std::vector<float> xnorm_got = from_f4(xnorm_f);
  ASSERT_TRUE(bitwise_equal(res_got, res_seq));
  ASSERT_TRUE(bitwise_equal(xnorm_got, xnorm_seq));
  for (float v : res_got) ASSERT_TRUE(std::isfinite(v));
  for (float v : xnorm_got) ASSERT_TRUE(std::isfinite(v));

  // Gate add must have had a visible effect on y (the sequential kernel writes y_sub).
  const std::vector<float> y_seq = from_f4(y4);
  bool y_changed = false;
  for (uint32_t i = 0; i < D; ++i) {
    if (std::fabs(y_seq[i] - y_init[i]) > 1e-6f) y_changed = true;
  }
  ASSERT_TRUE(y_changed);
}

}  // namespace

ARCJET_TEST(v14_hc_fused_gate_combine_rms_norm_bit_exact) {
  run_case(64u, true);
  run_case(64u, false);
  run_case(512u, true);
  run_case(2048u, true);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
