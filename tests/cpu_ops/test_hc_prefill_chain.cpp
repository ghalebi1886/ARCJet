#include "arcjet/cpu_ops.h"
#include "arcjet/hc_prefill_plan.h"
#include "test_harness.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

using namespace arcjet::cpu;
using arcjet::ArcjetDType;
namespace xe = arcjet::xe;

namespace {

xe::QuantMatrixView down_view(ArcjetDType dtype, uint16_t gs, uint32_t rows, uint32_t cols,
                              bool zero_point = false) {
  xe::QuantMatrixView v{};
  v.dtype = dtype;
  v.group_size = gs;
  v.rows = rows;
  v.cols = cols;
  v.has_zero_point = zero_point;
  return v;
}

std::vector<float> rand_vec(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
  return v;
}

}  // namespace

// ---------------------------------------------------------------------------
// Plan: the fused chain must apply to the production W4_XE shape and must use
// a FIXED K segmentation that does not depend on T.
// ---------------------------------------------------------------------------

ARCJET_TEST(hc_plan_fuses_the_production_w4_shape) {
  const auto w = down_view(ArcjetDType::W4_XE, 32, 260u, 8192u);
  const auto plan = xe::plan_hc_prefill(w, 512u, 4u, 2048u, 256u);
  ASSERT_TRUE(plan.fused);
  ASSERT_EQ(plan.k_segments, 4u);
  ASSERT_EQ(plan.tile_k, 32u);
  ASSERT_EQ(plan.k_pad, 8192u);
  ASSERT_EQ(plan.launches, 8u);
  ASSERT_TRUE(plan.launches < xe::kHcLegacyLaunches);
}

ARCJET_TEST(hc_plan_k_segmentation_is_independent_of_T) {
  const auto w = down_view(ArcjetDType::W4_XE, 32, 260u, 8192u);
  const auto ref = xe::plan_hc_prefill(w, 64u, 4u, 2048u, 256u);
  ASSERT_TRUE(ref.fused);
  for (uint32_t T : {64u, 65u, 100u, 128u, 511u, 512u, 1024u, 2048u, 8192u}) {
    const auto p = xe::plan_hc_prefill(w, T, 4u, 2048u, 256u);
    ASSERT_TRUE(p.fused);
    ASSERT_EQ(p.k_segments, ref.k_segments);
    ASSERT_EQ(p.tile_k, ref.tile_k);
    ASSERT_EQ(p.k_pad, ref.k_pad);
    ASSERT_EQ(p.launches, ref.launches);
  }
}

ARCJET_TEST(hc_plan_supports_g128_and_w8_splitk_dtypes) {
  const auto w4g128 = down_view(ArcjetDType::W4_XE, 128, 260u, 8192u);
  const auto p1 = xe::plan_hc_prefill(w4g128, 512u, 4u, 2048u, 256u);
  ASSERT_TRUE(p1.fused);
  ASSERT_EQ(p1.tile_k, 128u);
  ASSERT_EQ(p1.k_segments, 4u);

  const auto w8 = down_view(ArcjetDType::W8_XE, 32, 260u, 8192u);
  const auto p2 = xe::plan_hc_prefill(w8, 512u, 4u, 2048u, 256u);
  ASSERT_TRUE(p2.fused);

  const auto q8 = down_view(ArcjetDType::Q8_0_XE, 32, 260u, 8192u);
  const auto p3 = xe::plan_hc_prefill(q8, 512u, 4u, 2048u, 256u);
  ASSERT_TRUE(p3.fused);
  ASSERT_EQ(p3.tile_k, 32u);
}

ARCJET_TEST(hc_plan_rejects_shapes_that_would_change_bits) {
  // Decode / head / short chunks keep the legacy chain.
  ASSERT_TRUE(!xe::plan_hc_prefill(down_view(ArcjetDType::W4_XE, 32, 260u, 8192u), 1u, 4u, 2048u,
                                   256u).fused);
  ASSERT_TRUE(!xe::plan_hc_prefill(down_view(ArcjetDType::W4_XE, 32, 260u, 8192u), 63u, 4u, 2048u,
                                   256u).fused);
  // Asymmetric W4 and FP32 have no Split-K INT8 path.
  ASSERT_TRUE(!xe::plan_hc_prefill(down_view(ArcjetDType::W4_XE, 32, 260u, 8192u, true), 512u, 4u,
                                   2048u, 256u).fused);
  ASSERT_TRUE(!xe::plan_hc_prefill(down_view(ArcjetDType::FP32, 32, 260u, 8192u), 512u, 4u, 2048u,
                                   256u).fused);
  // Unsupported group size.
  ASSERT_TRUE(!xe::plan_hc_prefill(down_view(ArcjetDType::W4_XE, 64, 260u, 8192u), 512u, 4u, 2048u,
                                   256u).fused);
  // hc_count must be 2 or 4 (fused norm/encode kernel partition).
  ASSERT_TRUE(!xe::plan_hc_prefill(down_view(ArcjetDType::W4_XE, 32, 259u, 6144u), 512u, 3u, 2048u,
                                   256u).fused);
  // Narrow N > 512 has no Split-K branch in gemm::matmul_f32.
  ASSERT_TRUE(!xe::plan_hc_prefill(down_view(ArcjetDType::W4_XE, 32, 513u, 8192u), 512u, 4u, 2048u,
                                   257u).fused);
  // hidden_size must be % 4 and <= 2048.
  ASSERT_TRUE(!xe::plan_hc_prefill(down_view(ArcjetDType::W4_XE, 32, 260u, 8190u), 512u, 4u, 2046u,
                                   256u).fused);
  ASSERT_TRUE(!xe::plan_hc_prefill(down_view(ArcjetDType::W4_XE, 32, 260u, 16384u), 512u, 4u, 4096u,
                                   256u).fused);
  // rows / cols must match the HC geometry exactly.
  ASSERT_TRUE(!xe::plan_hc_prefill(down_view(ArcjetDType::W4_XE, 32, 256u, 8192u), 512u, 4u, 2048u,
                                   256u).fused);
}

// ---------------------------------------------------------------------------
// Bit-exactness: the fused CPU mirror must equal hc_combine + hc_mix bit for bit.
// ---------------------------------------------------------------------------

ARCJET_TEST(hc_fused_chain_is_bit_identical_to_unfused) {
  struct Shape {
    size_t T, HC, D, LR;
  };
  const Shape shapes[] = {{1, 4, 8, 4}, {3, 4, 64, 32}, {5, 2, 32, 16}, {2, 4, 2048, 256}};
  uint32_t seed = 7u;
  for (const auto& sh : shapes) {
    const size_t flat = sh.HC * sh.D;
    const auto res0 = rand_vec(sh.T * flat, seed++);
    const auto y = rand_vec(sh.T * sh.D, seed++);
    const auto inj = rand_vec(sh.T * sh.HC, seed++);
    const auto w_norm = rand_vec(flat, seed++);
    const auto w_down = rand_vec(sh.LR * flat, seed++);
    const auto w_up = rand_vec(flat * sh.LR, seed++);
    const auto w_inj = rand_vec(sh.HC * flat, seed++);

    std::vector<float> res_a = res0, res_b = res0;
    std::vector<float> mixed_a(sh.T * sh.D, 0.0f), mixed_b(sh.T * sh.D, 0.0f);
    std::vector<float> inject_a(sh.T * sh.HC, 0.0f), inject_b(sh.T * sh.HC, 0.0f);
    std::vector<float> scr_a(hc_mix_scratch_floats(sh.HC, sh.D, sh.LR), 0.0f);
    std::vector<float> scr_b(hc_mix_scratch_floats(sh.HC, sh.D, sh.LR), 0.0f);

    hc_combine(res_a.data(), y.data(), inj.data(), sh.T, sh.HC, sh.D);
    hc_mix(res_a.data(), w_norm.data(), w_down.data(), w_up.data(), w_inj.data(), mixed_a.data(),
           inject_a.data(), scr_a.data(), sh.T, sh.HC, sh.D, sh.LR, 1e-6f);

    hc_mix_fused(res_b.data(), y.data(), inj.data(), w_norm.data(), w_down.data(), w_up.data(),
                 w_inj.data(), mixed_b.data(), inject_b.data(), scr_b.data(), sh.T, sh.HC, sh.D,
                 sh.LR, 1e-6f);

    ASSERT_EQ(std::memcmp(res_a.data(), res_b.data(), res_a.size() * sizeof(float)), 0);
    ASSERT_EQ(std::memcmp(mixed_a.data(), mixed_b.data(), mixed_a.size() * sizeof(float)), 0);
    ASSERT_EQ(std::memcmp(inject_a.data(), inject_b.data(), inject_a.size() * sizeof(float)), 0);
  }
}

ARCJET_TEST(hc_fused_chain_without_combine_and_without_inject) {
  const size_t T = 3, HC = 4, D = 32, LR = 8;
  const size_t flat = HC * D;
  const auto res0 = rand_vec(T * flat, 101u);
  const auto w_norm = rand_vec(flat, 102u);
  const auto w_down = rand_vec(LR * flat, 103u);
  const auto w_up = rand_vec(flat * LR, 104u);

  std::vector<float> res_a = res0, res_b = res0;
  std::vector<float> mixed_a(T * D, 0.0f), mixed_b(T * D, 0.0f);
  std::vector<float> scr_a(hc_mix_scratch_floats(HC, D, LR), 0.0f);
  std::vector<float> scr_b(hc_mix_scratch_floats(HC, D, LR), 0.0f);

  hc_mix(res_a.data(), w_norm.data(), w_down.data(), w_up.data(), nullptr, mixed_a.data(), nullptr,
         scr_a.data(), T, HC, D, LR, 1e-6f);
  hc_mix_fused(res_b.data(), nullptr, nullptr, w_norm.data(), w_down.data(), w_up.data(), nullptr,
               mixed_b.data(), nullptr, scr_b.data(), T, HC, D, LR, 1e-6f);

  ASSERT_EQ(std::memcmp(res_a.data(), res_b.data(), res_a.size() * sizeof(float)), 0);
  ASSERT_EQ(std::memcmp(mixed_a.data(), mixed_b.data(), mixed_a.size() * sizeof(float)), 0);
}

// ---------------------------------------------------------------------------
// The INT8 activation encode must be independent of the reduction partition,
// which is what makes fusing it into the norm kernel bit-exact.
// ---------------------------------------------------------------------------

ARCJET_TEST(hc_int8_encode_is_partition_invariant) {
  const size_t n = 8192;
  const auto x = rand_vec(n, 999u);
  std::vector<int8_t> ref_q(n);
  float ref_scale = 0.0f;
  hc_encode_row_i8(x.data(), n, ref_q.data(), &ref_scale);

  // Two different work-group partitions of the same max-of-abs reduction.
  for (size_t lsz : {size_t(128), size_t(256)}) {
    std::vector<float> chunk_max(lsz, 0.0f);
    for (size_t i = 0; i < n; ++i) {
      const size_t lane = i % lsz;
      chunk_max[lane] = std::fmax(chunk_max[lane], std::fabs(x[i]));
    }
    float rmax = 0.0f;
    for (size_t l = 0; l < lsz; ++l) rmax = std::fmax(rmax, chunk_max[l]);

    const float scale = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
    const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    ASSERT_EQ(std::memcmp(&scale, &ref_scale, sizeof(float)), 0);

    std::vector<int8_t> q(n);
    for (size_t i = 0; i < n; ++i) {
      float v = std::nearbyint(x[i] * inv_scale);
      if (v > 127.0f) v = 127.0f;
      if (v < -127.0f) v = -127.0f;
      q[i] = static_cast<int8_t>(v);
    }
    ASSERT_EQ(std::memcmp(q.data(), ref_q.data(), n), 0);
  }
}

ARCJET_TEST(hc_int8_encode_handles_an_all_zero_row) {
  std::vector<float> x(64, 0.0f);
  std::vector<int8_t> q(64, 7);
  float scale = -1.0f;
  hc_encode_row_i8(x.data(), x.size(), q.data(), &scale);
  ASSERT_EQ(scale, 0.0f);
  for (int8_t v : q) ASSERT_EQ(static_cast<int>(v), 0);
}

// ---------------------------------------------------------------------------
// Deferred post-FFN combine schedule. The Engram (PLE) block reads res_hc at
// the top of layer `ple_layer_id`, so the previous layer must combine
// explicitly; every other non-final layer defers into the next transition.
// ---------------------------------------------------------------------------

ARCJET_TEST(hc_deferred_combine_schedule_without_engram) {
  const uint32_t L = 40u;
  for (uint32_t l = 0; l < L; ++l) {
    const bool last = (l + 1u == L);
    ASSERT_EQ(xe::hc_post_ffn_combine_is_explicit(l, L, false, 3u), last);
    ASSERT_EQ(xe::hc_pre_attn_applies_deferred_combine(l, false, 3u), l != 0u);
  }
}

ARCJET_TEST(hc_deferred_combine_schedule_with_engram_runs_combine_before_ple) {
  const uint32_t L = 40u;
  const uint32_t ple = 12u;
  for (uint32_t l = 0; l < L; ++l) {
    const bool explicit_here = xe::hc_post_ffn_combine_is_explicit(l, L, true, ple);
    ASSERT_EQ(explicit_here, (l + 1u == L) || (l + 1u == ple));
  }
  // The combine is applied exactly once per layer boundary: either explicitly
  // at 2f of layer l-1 or by the pre-attention transition of layer l.
  for (uint32_t l = 1; l < L; ++l) {
    const bool by_2f = xe::hc_post_ffn_combine_is_explicit(l - 1u, L, true, ple);
    const bool by_2a = xe::hc_pre_attn_applies_deferred_combine(l, true, ple);
    ASSERT_TRUE(by_2f != by_2a);
  }
  // Final layer always combines explicitly (head collapse reads res_hc).
  ASSERT_TRUE(xe::hc_post_ffn_combine_is_explicit(L - 1u, L, true, ple));
  ASSERT_TRUE(!xe::hc_pre_attn_applies_deferred_combine(0u, true, ple));
}

ARCJET_TEST(hc_deferred_combine_schedule_ple_at_layer_zero_or_beyond_last) {
  const uint32_t L = 8u;
  // PLE at layer 0: nothing precedes it, so no layer boundary is affected.
  for (uint32_t l = 0; l < L; ++l) {
    ASSERT_EQ(xe::hc_post_ffn_combine_is_explicit(l, L, true, 0u), l + 1u == L);
  }
  // PLE id outside the stack never triggers.
  for (uint32_t l = 0; l < L; ++l) {
    ASSERT_EQ(xe::hc_post_ffn_combine_is_explicit(l, L, true, 99u), l + 1u == L);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
