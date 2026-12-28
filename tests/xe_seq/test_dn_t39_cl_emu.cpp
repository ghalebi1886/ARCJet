// Ticket 39 -- host multi-threaded OpenCL-C-as-C++ execution of the PRODUCTION `deltanet_chunk.cl`
// fused pipeline (`deltanet_conv_split_l2_prefill_kernel` -> `deltanet_chunk_prep_c16_kernel` ->
// `deltanet_chunk_state_c16_kernel` with `DnNormEpilogue` active) across multi-chunk `conv_state`
// ring wraps (`T = 1, 2, 17, 35`) and strided `qkvz` rows vs CPU FP32 reference.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "cl_xmx_cpu_shim.h"

using std::log1p;
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float softplus_f(float x) { return (x > 20.0f) ? x : log1p(exp(x)); }

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "dn_prep_gates_kernel.inc"
#include "dn_chunk_t39_kernels.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.35f, float hi = 0.35f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

}  // namespace

ARCJET_TEST(dn_t39_cl_emu_fused_conv_split_l2_chunk_c16_norm_multi_chunk_ring_wrap) {
  constexpr uint32_t HK = 1u, DK = 128u, HV = 2u, DV = 128u, KSIZE = 4u;
  constexpr uint32_t KDIM = HK * DK;         // 128
  constexpr uint32_t VDIM = HV * DV;         // 256
  constexpr uint32_t CCH = 2u * KDIM + VDIM; // 512
  constexpr uint32_t QKVZ_STRIDE = CCH + VDIM;  // 768 (fused qkvz strided layout!)
  constexpr uint32_t BA_STRIDE = 2u * HV;    // 4
  constexpr float EPS = 1e-6f;
  const auto w_conv = rand_f32(static_cast<size_t>(CCH) * KSIZE, 6103u, -0.3f, 0.3f);
  const auto dt_bias = rand_f32(HV, 6104u, -0.4f, 0.2f);
  const auto ssm_a = rand_f32(HV, 6105u, -0.35f, -0.05f);
  const auto ssm_norm = rand_f32(DV, 6106u, 0.7f, 1.3f);
  const auto init_conv = rand_f32(3u * CCH, 6107u, -0.25f, 0.25f);
  const auto init_ssm = rand_f32(static_cast<size_t>(HV) * DK * DV, 6108u, -0.1f, 0.1f);

  for (bool use_sig : {true, false}) {
    const std::vector<uint32_t> chunks_T =
        use_sig ? std::vector<uint32_t>{1u, 2u, 17u} : std::vector<uint32_t>{2u, 33u};
    uint32_t T_tot = 0u;
    for (uint32_t t : chunks_T) T_tot += t;

    const auto qkvz_all =
        rand_f32(static_cast<size_t>(T_tot) * QKVZ_STRIDE, use_sig ? 6101u : 6201u, -0.4f, 0.4f);
    const auto ba_all =
        rand_f32(static_cast<size_t>(T_tot) * BA_STRIDE, use_sig ? 6102u : 6202u, -0.5f, 0.5f);
    // 1. Single-shot full-sequence CPU FP32 oracle
    std::vector<float> conv_ref = init_conv;
    std::vector<float> ssm_ref = init_ssm;
    std::vector<float> out_ref(static_cast<size_t>(T_tot) * VDIM, 0.0f);
    {
      std::vector<float> qkv_dense(static_cast<size_t>(T_tot) * CCH);
      for (uint32_t t = 0; t < T_tot; ++t) {
        std::memcpy(qkv_dense.data() + static_cast<size_t>(t) * CCH,
                    qkvz_all.data() + static_cast<size_t>(t) * QKVZ_STRIDE, CCH * sizeof(float));
      }
      std::vector<float> conv_silu(static_cast<size_t>(T_tot) * CCH);
      size_t conv_pos_ref = 0u;
      arcjet::cpu::causal_conv1d_silu(qkv_dense.data(), w_conv.data(), conv_silu.data(),
                                      conv_ref.data(), conv_pos_ref, T_tot, CCH, KSIZE);

      std::vector<float> q(static_cast<size_t>(T_tot) * KDIM);
      std::vector<float> k(static_cast<size_t>(T_tot) * KDIM);
      std::vector<float> v(static_cast<size_t>(T_tot) * VDIM);
      for (uint32_t t = 0; t < T_tot; ++t) {
        const float* row = conv_silu.data() + static_cast<size_t>(t) * CCH;
        arcjet::cpu::gdn_l2_norm(row, q.data() + static_cast<size_t>(t) * KDIM, HK, DK, EPS);
        arcjet::cpu::gdn_l2_norm(row + KDIM, k.data() + static_cast<size_t>(t) * KDIM, HK, DK, EPS);
        std::memcpy(v.data() + static_cast<size_t>(t) * VDIM, row + 2u * KDIM,
                    VDIM * sizeof(float));
      }

      std::vector<float> gd(static_cast<size_t>(T_tot) * HV);
      std::vector<float> beta(static_cast<size_t>(T_tot) * HV);
      for (uint32_t t = 0; t < T_tot; ++t) {
        const float* bar = ba_all.data() + static_cast<size_t>(t) * BA_STRIDE;
        for (uint32_t hv = 0; hv < HV; ++hv) {
          beta[t * HV + hv] = arcjet::cpu::sigmoid_f32(bar[hv]);
          const float x = bar[HV + hv] + dt_bias[hv];
          const float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
          gd[t * HV + hv] = sp * ssm_a[hv];
        }
      }

      std::vector<float> o_raw(static_cast<size_t>(T_tot) * VDIM);
      std::vector<float> scr(DV, 0.0f);
      arcjet::cpu::deltanet_recurrent(q.data(), k.data(), v.data(), gd.data(), beta.data(),
                                      ssm_ref.data(), o_raw.data(), scr.data(), T_tot, HK, DK, HV,
                                      DV);

      for (uint32_t t = 0; t < T_tot; ++t) {
        const float* zr = qkvz_all.data() + static_cast<size_t>(t) * QKVZ_STRIDE + CCH;
        for (uint32_t hv = 0; hv < HV; ++hv) {
          float normed[DV];
          arcjet::cpu::rms_norm(o_raw.data() + (static_cast<size_t>(t) * HV + hv) * DV,
                                ssm_norm.data(), normed, DV, EPS);
          float* dst = out_ref.data() + (static_cast<size_t>(t) * HV + hv) * DV;
          for (uint32_t d = 0; d < DV; ++d) {
            const float zv = zr[hv * DV + d];
            const float gv = use_sig ? arcjet::cpu::sigmoid_f32(zv) : arcjet::cpu::silu_f32(zv);
            dst[d] = normed[d] * gv;
          }
        }
      }
    }

    // 2. Multi-chunk OpenCL-C-as-C++ execution of production deltanet_chunk.cl kernels
    std::vector<float> conv_got = init_conv;
    std::vector<float> ssm_got = init_ssm;
    std::vector<float> out_got(static_cast<size_t>(T_tot) * VDIM, -99.0f);
    uint32_t conv_pos = 0u;
    uint32_t tok_off = 0u;

    for (uint32_t T : chunks_T) {
      const float* qkvz_c = qkvz_all.data() + static_cast<size_t>(tok_off) * QKVZ_STRIDE;
      const float* ba_c = ba_all.data() + static_cast<size_t>(tok_off) * BA_STRIDE;
      float* out_c = out_got.data() + static_cast<size_t>(tok_off) * VDIM;

      std::vector<float> gd_c(static_cast<size_t>(T) * HV, 0.0f);
      std::vector<float> beta_c(static_cast<size_t>(T) * HV, 0.0f);
      std::vector<float> q_c(static_cast<size_t>(T) * KDIM, 0.0f);
      std::vector<float> k_c(static_cast<size_t>(T) * KDIM, 0.0f);
      std::vector<float> v_c(static_cast<size_t>(T) * VDIM, 0.0f);
      const uint32_t num_chunks = (T + 15u) / 16u;
      std::vector<float> ws_c(static_cast<size_t>(num_chunks) * HV * 1024u, 0.0f);

      cl_xmx::launch_nd((HV + 15u) / 16u, T, 16u, 16u, [&] {
        deltanet_prep_gates_kernel(ba_c, dt_bias.data(), ssm_a.data(), gd_c.data(), beta_c.data(),
                                   nullptr, T, HV, 0u, HV, BA_STRIDE);
      });

      const uint32_t num_slices = 2u * HK + HV;
      const uint32_t num_tb = (T + 31u) / 32u;
      cl_xmx::launch_nd((num_slices * num_tb + 7u) / 8u, 1u, 128u, 16u, [&] {
        deltanet_conv_split_l2_prefill_kernel(
            reinterpret_cast<const float4*>(qkvz_c), QKVZ_STRIDE / 4u, w_conv.data(), nullptr,
            reinterpret_cast<float4*>(conv_got.data()), conv_pos,
            reinterpret_cast<float4*>(q_c.data()), reinterpret_cast<float4*>(k_c.data()),
            reinterpret_cast<float4*>(v_c.data()), T, HK, HV, EPS);
      });
      conv_pos = (conv_pos + T) % 3u;

      cl_xmx::launch_nd((num_chunks * HK + 7u) / 8u, 1u, 128u, 16u, [&] {
        deltanet_chunk_prep_c16_kernel(q_c.data(), k_c.data(), gd_c.data(), beta_c.data(),
                                       ws_c.data(), T, HK, HV);
      });

      cl_xmx::launch_nd(HV, 1u, 128u, 8u, [&] {
        deltanet_chunk_state_c16_kernel(q_c.data(), k_c.data(), v_c.data(), ws_c.data(),
                                        ssm_got.data(), out_c, T, HK, HV, ssm_norm.data(), qkvz_c,
                                        CCH, QKVZ_STRIDE, EPS, use_sig ? 1u : 0u, 0u);
      });

      tok_off += T;
    }

    // Verify conv_state circular ring is byte-for-byte identical across all 3 taps!
    ASSERT_EQ(std::memcmp(conv_ref.data(), conv_got.data(), conv_ref.size() * sizeof(float)), 0);

    double max_o_err = 0.0;
    for (size_t i = 0; i < out_ref.size(); ++i) {
      max_o_err = std::max(max_o_err, std::fabs(static_cast<double>(out_ref[i]) - out_got[i]));
    }
    double max_s_err = 0.0;
    for (size_t i = 0; i < ssm_ref.size(); ++i) {
      max_s_err = std::max(max_s_err, std::fabs(static_cast<double>(ssm_ref[i]) - ssm_got[i]));
    }
    ASSERT_TRUE(max_o_err <= 1e-5);
    ASSERT_TRUE(max_s_err <= 1e-5);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
