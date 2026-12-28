// Wave 2 Track W2-2: Red -> Green tests for:
//   Slice 1: All 4 DeltaNet ssm_norm GPU kernels with untied [num_v_heads * head_v_dim]
//            vs tied [head_v_dim] (exact FP64 reference, < 1e-6).
//   Slice 3: Zero-spill online FWHT kernels (256 / 512 / 2048 / 4096) in `xe_fwht_ops.cl`
//            vs independent exact FP64 FWHT (< 1e-5), both with & without online Philox signs,
//            in-place & dual-output `x_norm_dev -> x_norm_rot_dev`, plus C5 FP32 overflow immunity.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/rotation.h"
#include "cl_xmx_cpu_shim.h"
#include "xe_fwht_dispatch.h"

using std::log1p;
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu_f(float x) { return x * sigmoid_f(x); }
inline float softplus_f(float x) { return (x > 20.0f) ? x : log1p(std::exp(x)); }
inline uint mul_hi(uint a, uint b) {
  return static_cast<uint>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}

#define reqd_work_group_size(x, y, z)
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "dn_norm_gated_kernels.inc"
#include "dn_prep_gates_kernel.inc"
#include "dn_chunk_t39_kernels.inc"
#include "xe_fwht_ops_kernels.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.45f, float hi = 0.45f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

// Independent FP64 reference for gated per-v-head RMSNorm supporting both tied [head_v_dim]
// and untied [num_v_heads * head_v_dim] ssm_norm weights.
std::vector<float> ref_deltanet_norm_gated_f64(const float* o,
                                               const float* ssm_norm,
                                               const float* z,
                                               uint32_t z_offset,
                                               uint32_t z_stride,
                                               uint32_t T,
                                               uint32_t num_v_heads,
                                               uint32_t head_v_dim,
                                               float eps,
                                               bool use_sigmoid_gate,
                                               bool untied) {
  const size_t v_dim = static_cast<size_t>(num_v_heads) * head_v_dim;
  std::vector<float> out(static_cast<size_t>(T) * v_dim, 0.0f);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t hv = 0; hv < num_v_heads; ++hv) {
      const float* oh = o + static_cast<size_t>(t) * v_dim + static_cast<size_t>(hv) * head_v_dim;
      const float* zh =
          z + static_cast<size_t>(t) * z_stride + z_offset + static_cast<size_t>(hv) * head_v_dim;
      const float* nw = ssm_norm + (untied ? static_cast<size_t>(hv) * head_v_dim : 0u);
      float* dst = out.data() + static_cast<size_t>(t) * v_dim + static_cast<size_t>(hv) * head_v_dim;

      double sq = 0.0;
      for (uint32_t d = 0; d < head_v_dim; ++d) {
        const double v = static_cast<double>(oh[d]);
        sq += v * v;
      }
      const double inv_rms =
          1.0 / std::sqrt(sq / static_cast<double>(head_v_dim) + static_cast<double>(eps));
      for (uint32_t d = 0; d < head_v_dim; ++d) {
        const double zv = static_cast<double>(zh[d]);
        const double sg = 1.0 / (1.0 + std::exp(-zv));
        const double g = use_sigmoid_gate ? sg : (zv * sg);
        dst[d] = static_cast<float>(static_cast<double>(oh[d]) * inv_rms *
                                    static_cast<double>(nw[d]) * g);
      }
    }
  }
  return out;
}

// Build untied ssm_norm[num_v_heads * head_v_dim] where head 0 is strictly positive and
// heads 1..num_v_heads-1 have distinct negative/mixed signs & magnitudes.
std::vector<float> make_distinct_head_ssm_norm(uint32_t num_v_heads, uint32_t head_v_dim) {
  std::vector<float> w(static_cast<size_t>(num_v_heads) * head_v_dim, 0.0f);
  std::mt19937 rng(9001u);
  std::uniform_real_distribution<float> mag(0.6f, 1.5f);
  for (uint32_t hv = 0; hv < num_v_heads; ++hv) {
    for (uint32_t d = 0; d < head_v_dim; ++d) {
      float m = mag(rng);
      float sign = 1.0f;
      if (hv > 0u) {
        sign = ((hv == 1u) || (((hv * 31u + d * 7u) & 1u) != 0u)) ? -1.0f : 1.0f;
      }
      w[static_cast<size_t>(hv) * head_v_dim + d] = sign * m;
    }
  }
  return w;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double mx = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return mx;
}

// Independent FP64 orthonormal Sylvester FWHT reference (with optional Philox sign flips).
std::vector<float> ref_fwht_f64(const float* src,
                                uint32_t num_rows,
                                uint32_t N,
                                uint32_t seed_id,
                                bool apply_signs) {
  std::vector<float> out(static_cast<size_t>(num_rows) * N, 0.0f);
  std::vector<double> buf(N, 0.0);
  for (uint32_t r = 0u; r < num_rows; ++r) {
    const float* sr = src + static_cast<size_t>(r) * N;
    for (uint32_t i = 0u; i < N; ++i) {
      double v = static_cast<double>(sr[i]);
      if (apply_signs) {
        v *= arcjet::rotation_sign_f64(seed_id, i);
      }
      buf[i] = v;
    }
    arcjet::fwht_inplace_f64(buf.data(), N);
    float* dr = out.data() + static_cast<size_t>(r) * N;
    for (uint32_t i = 0u; i < N; ++i) dr[i] = static_cast<float>(buf[i]);
  }
  return out;
}

}  // namespace

// Kernel 1 & 2: deltanet_norm_gated_f4_kernel ([32*128 = 4096]) and
//               deltanet_norm_gated_generic_kernel (non-multiple-of-4 130).
ARCJET_TEST(ssm_norm_untied_f4_and_generic_exact_vs_f64_and_tied_bit_identical) {
  constexpr uint32_t T = 2u;
  constexpr uint32_t HV = 32u;
  constexpr uint32_t DV = 128u;
  constexpr uint32_t VDIM = HV * DV;  // 4096
  constexpr uint32_t Z_OFF = 64u;
  constexpr uint32_t Z_STRIDE = Z_OFF + VDIM;
  constexpr float EPS = 1e-6f;

  const auto o = rand_f32(static_cast<size_t>(T) * VDIM, 101u, 0.1f, 0.9f);
  const auto z = rand_f32(static_cast<size_t>(T) * Z_STRIDE, 102u, 0.1f, 1.2f);
  const auto w_untied = make_distinct_head_ssm_norm(HV, DV);

  // Poisoned tied buffer: valid [0..DV-1], NaN in [DV..VDIM-1] to guarantee untied=0 never reads past DV.
  std::vector<float> w_tied_poisoned(VDIM, std::numeric_limits<float>::quiet_NaN());
  std::memcpy(w_tied_poisoned.data(), w_untied.data(), DV * sizeof(float));

  for (uint32_t use_sig : {1u, 0u}) {
    const auto ref_untied =
        ref_deltanet_norm_gated_f64(o.data(), w_untied.data(), z.data(), Z_OFF, Z_STRIDE, T, HV, DV,
                                    EPS, use_sig != 0u, /*untied=*/true);
    const auto ref_tied =
        ref_deltanet_norm_gated_f64(o.data(), w_untied.data(), z.data(), Z_OFF, Z_STRIDE, T, HV, DV,
                                    EPS, use_sig != 0u, /*untied=*/false);

    // 1a. f4 kernel with untied=0 fails against untied reference (proves Trap 1 bug existed!)
    std::vector<float> got_f4_tied(static_cast<size_t>(T) * VDIM, 0.0f);
    cl_xmx::launch_nd(T * HV, 1u, 32u, 16u, [&] {
      deltanet_norm_gated_f4_kernel(reinterpret_cast<const float4*>(o.data()),
                                    reinterpret_cast<const float4*>(w_tied_poisoned.data()),
                                    z.data(), Z_OFF, Z_STRIDE,
                                    reinterpret_cast<float4*>(got_f4_tied.data()), T, HV, DV / 4u,
                                    EPS, use_sig, /*ssm_norm_untied=*/0u);
    });
    ASSERT_TRUE(max_abs_diff(ref_untied, got_f4_tied) > 0.5);
    ASSERT_TRUE(max_abs_diff(ref_tied, got_f4_tied) < 1e-6);

    // 1b. f4 kernel with untied=1 matches FP64 reference < 1e-6 across all 32 heads (4096 dims)!
    std::vector<float> got_f4_untied(static_cast<size_t>(T) * VDIM, 0.0f);
    cl_xmx::launch_nd(T * HV, 1u, 32u, 16u, [&] {
      deltanet_norm_gated_f4_kernel(reinterpret_cast<const float4*>(o.data()),
                                    reinterpret_cast<const float4*>(w_untied.data()), z.data(),
                                    Z_OFF, Z_STRIDE,
                                    reinterpret_cast<float4*>(got_f4_untied.data()), T, HV, DV / 4u,
                                    EPS, use_sig, /*ssm_norm_untied=*/1u);
    });
    ASSERT_TRUE(max_abs_diff(ref_untied, got_f4_untied) < 1e-6);

    // 1c. Bit-identical verification: tiled-by-head untied buffer with identical head-0 copy == untied=0!
    std::vector<float> w_tiled(VDIM);
    for (uint32_t hv = 0; hv < HV; ++hv) {
      std::memcpy(w_tiled.data() + static_cast<size_t>(hv) * DV, w_untied.data(),
                  DV * sizeof(float));
    }
    std::vector<float> got_f4_tiled(static_cast<size_t>(T) * VDIM, 0.0f);
    cl_xmx::launch_nd(T * HV, 1u, 32u, 16u, [&] {
      deltanet_norm_gated_f4_kernel(reinterpret_cast<const float4*>(o.data()),
                                    reinterpret_cast<const float4*>(w_tiled.data()), z.data(),
                                    Z_OFF, Z_STRIDE,
                                    reinterpret_cast<float4*>(got_f4_tiled.data()), T, HV, DV / 4u,
                                    EPS, use_sig, /*ssm_norm_untied=*/1u);
    });
    ASSERT_EQ(std::memcmp(got_f4_tied.data(), got_f4_tiled.data(), got_f4_tied.size() * sizeof(float)),
              0);

    // 2. generic kernel (non-multiple-of-4 head_v_dim = 130, 8 heads)
    constexpr uint32_t HV_G = 8u;
    constexpr uint32_t DV_G = 130u;
    constexpr uint32_t VDIM_G = HV_G * DV_G;
    constexpr uint32_t Z_OFF_G = 19u;
    constexpr uint32_t Z_STRIDE_G = Z_OFF_G + VDIM_G;
    const auto o_g = rand_f32(static_cast<size_t>(T) * VDIM_G, 201u + use_sig, 0.1f, 0.9f);
    const auto z_g = rand_f32(static_cast<size_t>(T) * Z_STRIDE_G, 202u + use_sig, 0.1f, 1.2f);
    const auto w_g = make_distinct_head_ssm_norm(HV_G, DV_G);
    std::vector<float> w_g_tied_poison(VDIM_G, std::numeric_limits<float>::quiet_NaN());
    std::memcpy(w_g_tied_poison.data(), w_g.data(), DV_G * sizeof(float));

    const auto ref_g_untied = ref_deltanet_norm_gated_f64(
        o_g.data(), w_g.data(), z_g.data(), Z_OFF_G, Z_STRIDE_G, T, HV_G, DV_G, EPS, use_sig != 0u,
        /*untied=*/true);
    const auto ref_g_tied = ref_deltanet_norm_gated_f64(
        o_g.data(), w_g.data(), z_g.data(), Z_OFF_G, Z_STRIDE_G, T, HV_G, DV_G, EPS, use_sig != 0u,
        /*untied=*/false);

    std::vector<float> got_g_tied(static_cast<size_t>(T) * VDIM_G, 0.0f);
    cl_xmx::launch_nd(T * HV_G, 1u, 64u, 16u, [&] {
      deltanet_norm_gated_generic_kernel(o_g.data(), w_g_tied_poison.data(), z_g.data(), Z_OFF_G,
                                         Z_STRIDE_G, got_g_tied.data(), T, HV_G, DV_G, EPS, use_sig,
                                         /*ssm_norm_untied=*/0u);
    });
    ASSERT_TRUE(max_abs_diff(ref_g_untied, got_g_tied) > 0.5);
    ASSERT_TRUE(max_abs_diff(ref_g_tied, got_g_tied) < 1e-6);

    std::vector<float> got_g_untied(static_cast<size_t>(T) * VDIM_G, 0.0f);
    cl_xmx::launch_nd(T * HV_G, 1u, 64u, 16u, [&] {
      deltanet_norm_gated_generic_kernel(o_g.data(), w_g.data(), z_g.data(), Z_OFF_G, Z_STRIDE_G,
                                         got_g_untied.data(), T, HV_G, DV_G, EPS, use_sig,
                                         /*ssm_norm_untied=*/1u);
    });
    ASSERT_TRUE(max_abs_diff(ref_g_untied, got_g_untied) < 1e-6);
  }
}

// Kernel 3 & 4: deltanet_chunk_state_c16_kernel AND deltanet_chunk64_h_and_o_xmx_kernel
//               with untied [HV * 128] vs tied [128] ssm_norm!
ARCJET_TEST(ssm_norm_untied_chunk_c16_and_chunk64_xmx_exact_vs_f64) {
  constexpr uint32_t T = 64u;
  constexpr uint32_t HK = 1u;
  constexpr uint32_t DK = 128u;
  constexpr uint32_t HV = 2u;
  constexpr uint32_t DV = 128u;
  constexpr uint32_t KDIM = HK * DK;
  constexpr uint32_t VDIM = HV * DV;
  constexpr uint32_t CCH = 2u * KDIM + VDIM;
  constexpr uint32_t Z_OFF = CCH;
  constexpr uint32_t Z_STRIDE = CCH + VDIM;
  constexpr float EPS = 1e-6f;

  auto q = rand_f32(static_cast<size_t>(T) * KDIM, 301u, -0.35f, 0.35f);
  auto k = rand_f32(static_cast<size_t>(T) * KDIM, 302u, -0.35f, 0.35f);
  for (uint32_t t = 0; t < T; ++t) {
    arcjet::cpu::gdn_l2_norm(q.data() + static_cast<size_t>(t) * KDIM,
                             q.data() + static_cast<size_t>(t) * KDIM, HK, DK, EPS);
    arcjet::cpu::gdn_l2_norm(k.data() + static_cast<size_t>(t) * KDIM,
                             k.data() + static_cast<size_t>(t) * KDIM, HK, DK, EPS);
  }
  const auto v = rand_f32(static_cast<size_t>(T) * VDIM, 303u, 0.1f, 0.8f);
  const auto gd = rand_f32(static_cast<size_t>(T) * HV, 304u, -0.4f, -0.05f);
  const auto beta = rand_f32(static_cast<size_t>(T) * HV, 305u, 0.1f, 0.9f);
  const auto z_buf = rand_f32(static_cast<size_t>(T) * Z_STRIDE, 306u, 0.1f, 1.2f);
  const auto init_ssm = rand_f32(static_cast<size_t>(HV) * DK * DV, 307u, 0.05f, 0.2f);
  const auto w_untied = make_distinct_head_ssm_norm(HV, DV);
  std::vector<float> w_tied_poison(VDIM, std::numeric_limits<float>::quiet_NaN());
  std::memcpy(w_tied_poison.data(), w_untied.data(), DV * sizeof(float));

  // --- Kernel 3: deltanet_chunk_state_c16_kernel (T16 = 17 = 1 full + 1 tail chunk) ---
  {
    constexpr uint32_t T16 = 17u;
    const uint32_t num_chunks = (T16 + 15u) / 16u;
    std::vector<float> ws_c16(static_cast<size_t>(num_chunks) * HV * 1024u, 0.0f);
    cl_xmx::launch_nd((num_chunks * HK + 7u) / 8u, 1u, 128u, 16u, [&] {
      deltanet_chunk_prep_c16_kernel(q.data(), k.data(), gd.data(), beta.data(), ws_c16.data(), T16,
                                     HK, HV);
    });

    std::vector<float> ssm_raw = init_ssm;
    std::vector<float> o_raw(static_cast<size_t>(T16) * VDIM, 0.0f);
    cl_xmx::launch_nd(HV, 1u, 128u, 8u, [&] {
      deltanet_chunk_state_c16_kernel(q.data(), k.data(), v.data(), ws_c16.data(), ssm_raw.data(),
                                      o_raw.data(), T16, HK, HV, nullptr, nullptr, Z_OFF, Z_STRIDE,
                                      EPS, 1u, 0u);
    });

    const auto ref_untied_sig = ref_deltanet_norm_gated_f64(
        o_raw.data(), w_untied.data(), z_buf.data(), Z_OFF, Z_STRIDE, T16, HV, DV, EPS, true,
        /*untied=*/true);
    const auto ref_tied_sig = ref_deltanet_norm_gated_f64(
        o_raw.data(), w_untied.data(), z_buf.data(), Z_OFF, Z_STRIDE, T16, HV, DV, EPS, true,
        /*untied=*/false);

    std::vector<float> ssm_t = init_ssm;
    std::vector<float> out_tied(static_cast<size_t>(T16) * VDIM, 0.0f);
    cl_xmx::launch_nd(HV, 1u, 128u, 8u, [&] {
      deltanet_chunk_state_c16_kernel(q.data(), k.data(), v.data(), ws_c16.data(), ssm_t.data(),
                                      out_tied.data(), T16, HK, HV, w_tied_poison.data(),
                                      z_buf.data(), Z_OFF, Z_STRIDE, EPS, 1u, /*norm_untied=*/0u);
    });
    ASSERT_TRUE(max_abs_diff(ref_untied_sig, out_tied) > 0.5);
    ASSERT_TRUE(max_abs_diff(ref_tied_sig, out_tied) < 1e-6);

    std::vector<float> ssm_u = init_ssm;
    std::vector<float> out_untied(static_cast<size_t>(T16) * VDIM, 0.0f);
    cl_xmx::launch_nd(HV, 1u, 128u, 8u, [&] {
      deltanet_chunk_state_c16_kernel(q.data(), k.data(), v.data(), ws_c16.data(), ssm_u.data(),
                                      out_untied.data(), T16, HK, HV, w_untied.data(), z_buf.data(),
                                      Z_OFF, Z_STRIDE, EPS, 1u, /*norm_untied=*/1u);
    });
    ASSERT_TRUE(max_abs_diff(ref_untied_sig, out_untied) < 1e-6);
    ASSERT_EQ(std::memcmp(ssm_raw.data(), ssm_u.data(), ssm_raw.size() * sizeof(float)), 0);
  }

  // --- Kernel 4: deltanet_chunk64_h_and_o_xmx_kernel ---
  {
    const uint32_t num_chunks = (T + 63u) / 64u;
    constexpr uint32_t DN64_F32_REC_SZ = 4480u;
    constexpr uint32_t DN64_F16_REC_SZ = 28672u;
    std::vector<float> ws_f32(static_cast<size_t>(num_chunks) * HV * DN64_F32_REC_SZ, 0.0f);
    std::vector<uint16_t> ws_f16(static_cast<size_t>(num_chunks) * HV * DN64_F16_REC_SZ, 0u);

    cl_xmx::launch_nd(num_chunks * HV, 1u, 128u, 8u, [&] {
      deltanet_chunk64_kkt_xmx_kernel(q.data(), k.data(), gd.data(), beta.data(), ws_f32.data(),
                                      ws_f16.data(), T, HK, HV);
    });
    cl_xmx::launch_nd(num_chunks * HV, 1u, 64u, 16u, [&] {
      deltanet_chunk64_solve_tril_kernel(ws_f32.data(), ws_f16.data(), num_chunks, HV);
    });
    cl_xmx::launch_nd(num_chunks * HV, 1u, 128u, 8u, [&] {
      deltanet_chunk64_wy_xmx_kernel(k.data(), v.data(), ws_f16.data(), T, HK, HV);
    });

    std::vector<float> ssm_raw = init_ssm;
    std::vector<float> o_raw(static_cast<size_t>(T) * VDIM, 0.0f);
    cl_xmx::launch_nd(HV, 1u, 256u, 8u, [&] {
      deltanet_chunk64_h_and_o_xmx_kernel(q.data(), k.data(), ws_f32.data(), ws_f16.data(),
                                          ssm_raw.data(), o_raw.data(), T, HK, HV, nullptr, nullptr,
                                          Z_OFF, Z_STRIDE, EPS, 1u, 0u);
    });

    const auto ref_untied = ref_deltanet_norm_gated_f64(
        o_raw.data(), w_untied.data(), z_buf.data(), Z_OFF, Z_STRIDE, T, HV, DV, EPS, true,
        /*untied=*/true);
    const auto ref_tied = ref_deltanet_norm_gated_f64(
        o_raw.data(), w_untied.data(), z_buf.data(), Z_OFF, Z_STRIDE, T, HV, DV, EPS, true,
        /*untied=*/false);

    std::vector<float> ssm_t = init_ssm;
    std::vector<float> out_tied(static_cast<size_t>(T) * VDIM, 0.0f);
    cl_xmx::launch_nd(HV, 1u, 256u, 8u, [&] {
      deltanet_chunk64_h_and_o_xmx_kernel(q.data(), k.data(), ws_f32.data(), ws_f16.data(),
                                          ssm_t.data(), out_tied.data(), T, HK, HV,
                                          w_tied_poison.data(), z_buf.data(), Z_OFF, Z_STRIDE, EPS,
                                          1u, /*norm_untied=*/0u);
    });
    ASSERT_TRUE(max_abs_diff(ref_untied, out_tied) > 0.5);
    ASSERT_TRUE(max_abs_diff(ref_tied, out_tied) < 1e-6);

    std::vector<float> ssm_u = init_ssm;
    std::vector<float> out_untied(static_cast<size_t>(T) * VDIM, 0.0f);
    cl_xmx::launch_nd(HV, 1u, 256u, 8u, [&] {
      deltanet_chunk64_h_and_o_xmx_kernel(q.data(), k.data(), ws_f32.data(), ws_f16.data(),
                                          ssm_u.data(), out_untied.data(), T, HK, HV,
                                          w_untied.data(), z_buf.data(), Z_OFF, Z_STRIDE, EPS, 1u,
                                          /*norm_untied=*/1u);
    });
    ASSERT_TRUE(max_abs_diff(ref_untied, out_untied) < 1e-6);
    ASSERT_EQ(std::memcmp(ssm_raw.data(), ssm_u.data(), ssm_raw.size() * sizeof(float)), 0);
  }
}

// Slice 3: All 4 SG=8 zero-spill online FWHT kernels (`256 / 512 / 2048 / 4096`)
//          vs exact independent FP64 FWHT (< 1e-5)!
ARCJET_TEST(xe_fwht_all_four_sizes_exact_vs_f64_with_and_without_signs) {
  // 0. Bit-exact Philox parity between C++ `arcjet::philox2x32_hash` and OpenCL `philox2x32_hash`!
  const uint32_t seed_d = arcjet::rotation_derive_seed(arcjet::rotation_site_tag::kSiteDAttn, 7u);
  const uint32_t seed_e = arcjet::rotation_derive_seed(arcjet::rotation_site_tag::kSiteE, 11u);
  for (uint32_t i = 0u; i < 4096u; ++i) {
    ASSERT_EQ(philox2x32_hash(seed_d, i), arcjet::philox2x32_hash(seed_d, i));
    ASSERT_EQ(philox2x32_hash(seed_e, i), arcjet::philox2x32_hash(seed_e, i));
  }

  // 1. fwht256_signs_f32_kernel (Site d: both signs=0 and signs=1, out-of-place & in-place)
  {
    constexpr uint32_t ROWS = 3u;
    constexpr uint32_t N = 256u;
    const auto src = rand_f32(ROWS * N, 501u, -2.0f, 2.0f);
    for (uint32_t apply_signs : {0u, 1u}) {
      const auto ref = ref_fwht_f64(src.data(), ROWS, N, seed_d, apply_signs != 0u);
      std::vector<float> dst(ROWS * N, -999.0f);
      cl_xmx::launch_nd(ROWS, 1u, 64u, 8u, [&] {
        fwht256_signs_f32_kernel(src.data(), dst.data(), ROWS, seed_d, apply_signs);
      });
      ASSERT_TRUE(max_abs_diff(ref, dst) < 1e-5);

      // In-place safety (dst == src)
      std::vector<float> inp = src;
      cl_xmx::launch_nd(ROWS, 1u, 64u, 8u, [&] {
        fwht256_signs_f32_kernel(inp.data(), inp.data(), ROWS, seed_d, apply_signs);
      });
      ASSERT_EQ(std::memcmp(dst.data(), inp.data(), dst.size() * sizeof(float)), 0);
    }
  }

  // 2. fwht512_f32_kernel (Site b: pure FP32, signs=0 and signs=1, PLUS C5 >65504 overflow immunity!)
  {
    constexpr uint32_t ROWS = 3u;
    constexpr uint32_t N = 512u;
    const auto src = rand_f32(ROWS * N, 502u, -2.0f, 2.0f);
    for (uint32_t apply_signs : {0u, 1u}) {
      const auto ref = ref_fwht_f64(src.data(), ROWS, N, seed_d, apply_signs != 0u);
      std::vector<float> dst(ROWS * N, -999.0f);
      cl_xmx::launch_nd(ROWS, 1u, 64u, 8u, [&] {
        fwht512_f32_kernel(src.data(), dst.data(), ROWS, seed_d, apply_signs);
      });
      ASSERT_TRUE(max_abs_diff(ref, dst) < 1e-5);

      std::vector<float> inp = src;
      cl_xmx::launch_nd(ROWS, 1u, 64u, 8u, [&] {
        fwht512_f32_kernel(inp.data(), inp.data(), ROWS, seed_d, apply_signs);
      });
      ASSERT_EQ(std::memcmp(dst.data(), inp.data(), dst.size() * sizeof(float)), 0);
    }

    // C5 FP16-overflow immunity check: SwiGLU activations exceeding FP16 max (65504) stay finite & exact!
    std::vector<float> big(N, 0.0f);
    big[0] = 120000.0f;
    big[17] = -85000.0f;
    big[511] = 72000.0f;
    const auto ref_big = ref_fwht_f64(big.data(), 1u, N, 0u, false);
    std::vector<float> got_big(N, 0.0f);
    cl_xmx::launch_nd(1u, 1u, 64u, 8u, [&] {
      fwht512_f32_kernel(big.data(), got_big.data(), 1u, 0u, 0u);
    });
    for (float v : got_big) ASSERT_TRUE(std::isfinite(v));
    ASSERT_TRUE(max_abs_diff(ref_big, got_big) < 1e-2);  // relative err < 1e-6 at 1e5 magnitude!
  }

  // 3. fwht2048_f32_kernel (Sites c1/c2 + dual-output c3 4-stream HC: src NEVER overwritten!)
  {
    constexpr uint32_t BLOCKS = 4u;  // 1 token x 4 HC streams = [4, 2048]
    constexpr uint32_t N = 2048u;
    const auto src = rand_f32(BLOCKS * N, 503u, -1.5f, 1.5f);
    const std::vector<float> src_copy = src;
    for (uint32_t apply_signs : {0u, 1u}) {
      const auto ref = ref_fwht_f64(src.data(), BLOCKS, N, seed_d, apply_signs != 0u);
      std::vector<float> dst(BLOCKS * N, -999.0f);
      cl_xmx::launch_nd(BLOCKS, 1u, 256u, 8u, [&] {
        fwht2048_f32_kernel(src.data(), dst.data(), BLOCKS, seed_d, apply_signs);
      });
      ASSERT_TRUE(max_abs_diff(ref, dst) < 1e-5);
      // Dual-output contract: x_norm_dev (src) MUST remain 100% untouched!
      ASSERT_EQ(std::memcmp(src.data(), src_copy.data(), src.size() * sizeof(float)), 0);

      // In-place safety (sites c1/c2 on mixed_dev)
      std::vector<float> inp = src;
      cl_xmx::launch_nd(BLOCKS, 1u, 256u, 8u, [&] {
        fwht2048_f32_kernel(inp.data(), inp.data(), BLOCKS, seed_d, apply_signs);
      });
      ASSERT_EQ(std::memcmp(dst.data(), inp.data(), dst.size() * sizeof(float)), 0);
    }
  }

  // 4. fwht4096_signs_f32_kernel (Sites a ssm_out & e QSA o_proj: 16 KiB SLM, 1 WG per token!)
  {
    constexpr uint32_t ROWS = 2u;
    constexpr uint32_t N = 4096u;
    const auto src = rand_f32(ROWS * N, 504u, -1.5f, 1.5f);
    for (uint32_t apply_signs : {0u, 1u}) {
      const auto ref = ref_fwht_f64(src.data(), ROWS, N, seed_e, apply_signs != 0u);
      std::vector<float> dst(ROWS * N, -999.0f);
      cl_xmx::launch_nd(ROWS, 1u, 256u, 8u, [&] {
        fwht4096_signs_f32_kernel(src.data(), dst.data(), ROWS, seed_e, apply_signs);
      });
      ASSERT_TRUE(max_abs_diff(ref, dst) < 1e-5);

      // Verify involution property: H(H(x)) == x when apply_signs == 0!
      if (apply_signs == 0u) {
        std::vector<float> roundtrip(ROWS * N, 0.0f);
        cl_xmx::launch_nd(ROWS, 1u, 256u, 8u, [&] {
          fwht4096_signs_f32_kernel(dst.data(), roundtrip.data(), ROWS, 0u, 0u);
        });
        ASSERT_TRUE(max_abs_diff(src, roundtrip) < 1e-5);
      }

      // In-place safety
      std::vector<float> inp = src;
      cl_xmx::launch_nd(ROWS, 1u, 256u, 8u, [&] {
        fwht4096_signs_f32_kernel(inp.data(), inp.data(), ROWS, seed_e, apply_signs);
      });
      ASSERT_EQ(std::memcmp(dst.data(), inp.data(), dst.size() * sizeof(float)), 0);
    }
  }
}

// Batched MoE prefill O(1)-launch kernel: `fwht512_f16_f32_kernel` (FP16 I/O, pure FP32 SLM!).
ARCJET_TEST(xe_fwht512_f16_f32_batched_moe_kernel_exact_vs_f64) {
  constexpr uint32_t N = 512u;
  const uint32_t seed_b = arcjet::rotation_derive_seed(arcjet::rotation_site_tag::kSiteBMoe, 5u);

  for (uint32_t P : {1u, 8u, 32u}) {
    const auto src_f32 = rand_f32(static_cast<size_t>(P) * N, 700u + P, -2.0f, 2.0f);
    std::vector<half> src_h(src_f32.size());
    std::vector<float> src_q_f32(src_f32.size());
    for (size_t i = 0; i < src_f32.size(); ++i) {
      src_h[i] = half(src_f32[i]);
      src_q_f32[i] = static_cast<float>(src_h[i]);
    }

    for (uint32_t apply_signs : {0u, 1u}) {
      const auto ref = ref_fwht_f64(src_q_f32.data(), P, N, seed_b, apply_signs != 0u);
      std::vector<half> dst_h(src_h.size(), half(-99.0f));
      cl_xmx::launch_nd(P, 1u, 64u, 8u, [&] {
        fwht512_f16_f32_kernel(src_h.data(), dst_h.data(), P, seed_b, apply_signs);
      });

      std::vector<float> got(dst_h.size());
      for (size_t i = 0; i < dst_h.size(); ++i) got[i] = static_cast<float>(dst_h[i]);
      ASSERT_TRUE(max_abs_diff(ref, got) < 3e-3);

      // In-place safety (dst == src) MUST be bit-identical to out-of-place!
      std::vector<half> inp_h = src_h;
      cl_xmx::launch_nd(P, 1u, 64u, 8u, [&] {
        fwht512_f16_f32_kernel(inp_h.data(), inp_h.data(), P, seed_b, apply_signs);
      });
      ASSERT_EQ(std::memcmp(dst_h.data(), inp_h.data(), dst_h.size() * sizeof(half)), 0);
    }
  }

  // C5 FP32-SLM intermediate overflow immunity: 32 entries of +20000.0h have unscaled butterfly
  // sums of 640,000 >> 65,504 (FP16 max), yet normalized output is 640000/sqrt(512) ~= 28284 < 65504!
  std::vector<half> big_h(N, half(0.0f));
  std::vector<float> big_f32(N, 0.0f);
  for (uint32_t i = 0u; i < 32u; ++i) {
    big_h[i] = half(20000.0f);
    big_f32[i] = static_cast<float>(big_h[i]);
  }
  const auto ref_big = ref_fwht_f64(big_f32.data(), 1u, N, 0u, false);
  std::vector<half> got_big_h(N, half(0.0f));
  cl_xmx::launch_nd(1u, 1u, 64u, 8u, [&] {
    fwht512_f16_f32_kernel(big_h.data(), got_big_h.data(), 1u, 0u, 0u);
  });
  for (uint32_t i = 0u; i < N; ++i) {
    const float gv = static_cast<float>(got_big_h[i]);
    ASSERT_TRUE(std::isfinite(gv));
    ASSERT_TRUE(std::fabs(gv - ref_big[i]) <= 32.0f);  // < 1 FP16 ULP at 28,284!
  }
}

ARCJET_TEST(xe_fwht_dispatcher_none_is_zero_cost_noop_and_validates_dim) {
  arcjet::xe::XeExecContext exec{};
  // RotationKind::NONE is a zero-cost no-op even with null exec/pointers!
  const arcjet::TensorRotationMeta kNone{};
  ASSERT_TRUE(arcjet::xe::seq::fwht_transform_f32(exec, nullptr, nullptr, 4u, 2048u, kNone).ok());
  // Zero-row FP16 batched FWHT is also a safe no-op.
  ASSERT_TRUE(arcjet::xe::seq::fwht512_f16_in_f32(exec, nullptr, nullptr, 0u, 0u, false).ok());

  // Non-multiple row_dim fails with INVALID_ARGUMENT on both CPU & GPU builds.
  const arcjet::TensorRotationMeta m2048{arcjet::RotationKind::FWHT_2048, 123u, false};
  auto bad_dim = arcjet::xe::seq::fwht_transform_f32(exec, nullptr, nullptr, 1u, 1000u, m2048);
  ASSERT_TRUE(!bad_dim.ok());
  ASSERT_EQ(static_cast<int>(bad_dim.error()), static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));

#ifndef ARCJET_ENABLE_GPU
  auto r_init = arcjet::xe::seq::fwht_init(exec);
  ASSERT_TRUE(!r_init.ok());
  ASSERT_EQ(static_cast<int>(r_init.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  auto r_2048 = arcjet::xe::seq::fwht_transform_f32(exec, nullptr, nullptr, 1u, 2048u, m2048);
  ASSERT_TRUE(!r_2048.ok());
  ASSERT_EQ(static_cast<int>(r_2048.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  auto r_f16 = arcjet::xe::seq::fwht512_f16_in_f32(exec, nullptr, nullptr, 4u, 0u, false);
  ASSERT_TRUE(!r_f16.ok());
  ASSERT_EQ(static_cast<int>(r_f16.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
#endif
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
