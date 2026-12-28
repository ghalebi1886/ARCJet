// Ticket 39 -- host multi-threaded OpenCL-C-as-C++ execution of the PRODUCTION fused
// Hyper-Connection `w_up` + sigmoid + 4-stream collapse XMX kernel
// (`gemm_hc_up_mix_collapse_w8_i8_xmx`) across W8_XE (gs=32 & gs=128) and tail M/D shapes.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "../xe_seq/cl_xmx_cpu_shim.h"

inline float u16_to_f32(ushort h) { return (float)as_half(h); }
inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) {
  return ((ulong)nb * (ulong)num_kg + (ulong)kg) * 8ul + (ulong)lane;
}
inline float8 load_a_scale8(const float* A_scale, uint m0, uint row_off, uint M) {
  const uint r = m0 + row_off;
  return float8((r + 0u < M) ? A_scale[r + 0u] : 0.0f, (r + 1u < M) ? A_scale[r + 1u] : 0.0f,
                (r + 2u < M) ? A_scale[r + 2u] : 0.0f, (r + 3u < M) ? A_scale[r + 3u] : 0.0f,
                (r + 4u < M) ? A_scale[r + 4u] : 0.0f, (r + 5u < M) ? A_scale[r + 5u] : 0.0f,
                (r + 6u < M) ? A_scale[r + 6u] : 0.0f, (r + 7u < M) ? A_scale[r + 7u] : 0.0f);
}
inline void write_c_elem(float* C, ulong idx, float val, float alpha, float beta) {
  C[idx] = (beta == 0.0f) ? (alpha * val) : fma(alpha, val, beta * C[idx]);
}
#define STORE_TILE_8X8(C_ptr, m0_val, row_off, cn_val, M_val, N_val, v_f8, alpha_v, beta_v)       \
  do {                                                                                            \
    if ((cn_val) < (N_val)) {                                                                     \
      const uint _r0 = (m0_val) + (row_off);                                                      \
      if (_r0 + 0u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 0u) * (N_val) + (cn_val), (v_f8).s0, (alpha_v), (beta_v)); \
      if (_r0 + 1u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 1u) * (N_val) + (cn_val), (v_f8).s1, (alpha_v), (beta_v)); \
      if (_r0 + 2u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 2u) * (N_val) + (cn_val), (v_f8).s2, (alpha_v), (beta_v)); \
      if (_r0 + 3u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 3u) * (N_val) + (cn_val), (v_f8).s3, (alpha_v), (beta_v)); \
      if (_r0 + 4u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 4u) * (N_val) + (cn_val), (v_f8).s4, (alpha_v), (beta_v)); \
      if (_r0 + 5u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 5u) * (N_val) + (cn_val), (v_f8).s5, (alpha_v), (beta_v)); \
      if (_r0 + 6u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 6u) * (N_val) + (cn_val), (v_f8).s6, (alpha_v), (beta_v)); \
      if (_r0 + 7u < (M_val)) write_c_elem((C_ptr), (ulong)(_r0 + 7u) * (N_val) + (cn_val), (v_f8).s7, (alpha_v), (beta_v)); \
    }                                                                                             \
  } while (0)
#define STORE_TILE_8X8_SCALED(C_ptr, m0_val, row_off, cn_val, M_val, N_val, v_f8, asc_f8, a_v, b_v) \
  do {                                                                                              \
    const float8 _sv = (v_f8) * (asc_f8);                                                           \
    STORE_TILE_8X8((C_ptr), (m0_val), (row_off), (cn_val), (M_val), (N_val), _sv, (a_v), (b_v));    \
  } while (0)

#include "hc_up_t39_kernels.inc"

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

}  // namespace

ARCJET_TEST(hc_up_t39_cl_emu_w8_g32_and_g128_fused_mix_collapse_exact) {
  struct Case {
    uint32_t T;
    uint32_t HC;
    uint32_t D;
    uint32_t LR;
    uint16_t gs;
  };
  const Case cases[] = {
      {64u, 4u, 128u, 256u, 32u},   // gs=32, aligned M=64, HC=4
      {71u, 4u, 128u, 256u, 128u},  // gs=128, tail M=71 (M % 32 != 0), HC=4
      {37u, 2u, 72u, 128u, 32u},    // gs=32, HC=2, tail D=72 (D % 32 != 0, D % 8 == 0)
  };

  for (const auto& c : cases) {
    const uint32_t N = c.HC * c.D;
    const uint32_t ng = c.LR / c.gs;
    std::vector<int8_t> w_q(static_cast<size_t>(N) * c.LR);
    std::vector<uint16_t> w_sc(static_cast<size_t>(N) * ng);
    std::mt19937 rng(7100u + c.T + c.gs);
    for (auto& v : w_q) v = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
    for (auto& s : w_sc) s = arcjet::cpu::fp32_to_fp16(0.01f * (1.0f + static_cast<float>(rng() % 5u)));
    std::vector<uint8_t> w_pack(arcjet::cpu::w8_xe_bytes(N, c.LR, c.gs));
    arcjet::cpu::pack_w8_xe(w_q.data(), w_sc.data(), w_pack.data(), N, c.LR, c.gs);

    const auto lo_f32 = rand_f32(static_cast<size_t>(c.T) * c.LR, 7200u + c.T);
    const auto x_norm = rand_f32(static_cast<size_t>(c.T) * N, 7300u + c.T);

    // Encode lo_f32 -> A_i8 + A_scale using production prep_a_f32_to_i8_row
    std::vector<uint32_t> a_i8(static_cast<size_t>(c.T) * (c.LR / 4u), 0u);
    std::vector<float> a_sc(c.T, 0.0f);
    cl_xmx::launch_nd(c.T, 1u, 128u, 8u, [&] {
      prep_a_f32_to_i8_row(lo_f32.data(), a_i8.data(), a_sc.data(), c.T, c.LR, c.LR);
    });

    // Reference: unfused gemm_w8_{g32,g128}_xmx_bn64 -> gate [T, HC*D] -> stream collapse
    std::vector<float> gate_ref(static_cast<size_t>(c.T) * N, 0.0f);
    if (c.gs == 32u) {
      cl_xmx::launch_nd((c.T + 31u) / 32u, (N + 63u) / 64u, 32u, 8u, [&] {
        gemm_w8_g32_xmx_bn64(w_pack.data(), a_i8.data(), a_sc.data(), gate_ref.data(), c.T, N, c.LR,
                             1.0f, 0.0f);
      });
    } else {
      cl_xmx::launch_nd((c.T + 31u) / 32u, (N + 63u) / 64u, 32u, 8u, [&] {
        gemm_w8_g128_xmx_bn64(w_pack.data(), a_i8.data(), a_sc.data(), gate_ref.data(), c.T, N,
                              c.LR, 1.0f, 0.0f);
      });
    }
    std::vector<float> mix_ref(static_cast<size_t>(c.T) * c.D, 0.0f);
    const float inv_hc = 1.0f / static_cast<float>(c.HC);
    for (uint32_t t = 0; t < c.T; ++t) {
      for (uint32_t d = 0; d < c.D; ++d) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < c.HC; ++s) {
          const float gv = gate_ref[static_cast<size_t>(t) * N + s * c.D + d];
          const float sig = 1.0f / (1.0f + std::exp(-gv));
          const float xn = x_norm[static_cast<size_t>(t) * N + s * c.D + d];
          acc = std::fma(xn, sig, acc);
        }
        mix_ref[static_cast<size_t>(t) * c.D + d] = acc * inv_hc;
      }
    }

    // Fused: gemm_hc_up_mix_collapse_w8_i8_xmx (zero gate_dev!)
    std::vector<float> mix_got(static_cast<size_t>(c.T) * c.D, -99.0f);
    cl_xmx::launch_nd((c.T + 31u) / 32u, (c.D + 31u) / 32u, 32u, 8u, [&] {
      gemm_hc_up_mix_collapse_w8_i8_xmx(w_pack.data(), a_i8.data(), a_sc.data(), x_norm.data(),
                                        mix_got.data(), c.T, c.HC, c.D, c.LR,
                                        (c.gs == 128u) ? 2u : 0u);
    });

    // Under -ffp-contract=off IEEE FP32, must be byte-for-byte identical!
    ASSERT_EQ(std::memcmp(mix_ref.data(), mix_got.data(), mix_ref.size() * sizeof(float)), 0);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
