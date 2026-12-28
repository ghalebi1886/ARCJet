// v15 Ticket 02 -- host execution of the PRODUCTION draft W4_XE GEMV kernel text.
//
// The new draft kernels (`mtp_draft_head_w4_gemv_kernel`, `mtp_draft_multi_w4_gemv_kernel`) are
// extracted verbatim from `src/kernels/xe/mtp/xe_mtp_ops.cl` at build time, and the production
// reference decode GEMV kernels (`gemv_sg8_w4_xe_v2`, `gemv_sg8_kpar_w4_xe_v2`,
// `gemv_sg8_w4_xe_rb4_v2`) from `src/kernels/xe/gemv/xe_gemv_opt.cl`, and both are compiled as
// C++ through `tests/xe_seq/cl_cpu_shim.h`. Every work-group runs with real threads and (for the
// k_par=16 kernels) a real WG barrier.
//
// WHAT THIS SHOWS (host, IEEE binary32, -ffp-contract=off):
//   * the draft-head kernel is bitwise equal to `gemv_sg8_w4_xe_rb4_v2` for full and partial
//     row blocks (N % 32 != 0) and K = 64..512;
//   * the fused multi-matrix kernel is bitwise equal, per matrix, to `gemv_sg8_w4_xe_v2`
//     (mode 0 / k_par=1) and `gemv_sg8_kpar_w4_xe_v2` (mode 1 / k_par=16), including the
//     5-matrix QSA-projection fusion, 2-matrix shared-expert fusion, padded/unused slots,
//     multi-pair k_slice striding order (K = 2048), zero-slice reductions and non-multiple-of-8 N;
//   * the host guard `draft_w4_gemv_supported` accepts the default W4_XE g32 no-zp path and
//     rejects other dtypes / zero-point / expert / non-64-aligned K / k_par=24|32 plans /
//     non-default ARCJET_W4_* env.
// WHAT IT DOES NOT SHOW: ocloc / IGC code generation, GRF pressure, spills, scheduling or FP
// contraction decisions on the Arc 140T. Those need the NAS build + GPU tests.
#include "test_harness.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "arcjet/repack_xe.h"
#include "arcjet/xe_dispatch.h"
#include "xe_mtp_dispatch.h"

#include "cl_cpu_shim.h"

namespace {

inline float fp16_to_f32_host(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp_bits = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0u;
  if (exp_bits == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 15u + 1u;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp_bits == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp_bits + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline uint16_t f32_to_fp16_host(float f) noexcept {
  uint32_t x = 0u;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  const uint32_t h_mant = (mant + 0x00001000u) >> 13;
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                               (h_mant & 0x03FFu));
}

constexpr uint32_t kSentinelBits = 0x7fc0deadu;

float sentinel() {
  float f;
  std::memcpy(&f, &kSentinelBits, sizeof(f));
  return f;
}

bool is_sentinel(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u == kSentinelBits;
}

std::vector<float> rnd(size_t n, uint32_t seed, float lo, float hi) {
  std::mt19937 g(seed);
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = d(g);
  return v;
}

}  // namespace

// ============================================================================
// CPU-emulation namespace (mirrors tests/xe_gemv/test_xe_gemv_v14_host.cpp's t48_gemv_emu)
// ============================================================================
namespace t02_emu {

using uchar = uint8_t;
using ushort = uint16_t;
using schar = int8_t;

struct uchar4 {
  uchar x, y, z, w;
};
struct char4 {
  schar x, y, z, w;
};
struct ushort2 {
  ushort s0, s1;
};
struct uint4 {
  uint s0, s1, s2, s3;
};
struct uint8 {
  uint s0, s1, s2, s3, s4, s5, s6, s7;
};
struct half4 {
  float x, y, z, w;
};

inline thread_local uint tl_wg_y = 0;
inline thread_local uint tl_local_size = 64;
inline thread_local uint tl_num_groups = 1;

inline uint get_group_id(int dim) noexcept { return (dim == 1) ? tl_wg_y : cl_cpu::tl_wg; }
inline uint get_num_groups(int) noexcept { return tl_num_groups; }
inline uint get_local_id(int) noexcept { return cl_cpu::tl_lane; }
inline uint get_local_size(int) noexcept { return tl_local_size; }
inline uint get_global_id(int) noexcept { return cl_cpu::tl_wg * tl_local_size + cl_cpu::tl_lane; }
inline uint get_sub_group_id() noexcept { return cl_cpu::tl_lane >> 3; }
inline uint get_sub_group_local_id() noexcept { return cl_cpu::tl_lane & 7u; }
inline void barrier(int) { cl_cpu::g_barrier->wait(); }

inline float g_sg16_f[16]{};
inline uint g_sg16_u[16]{};
inline float sub_group_reduce_max(float v) {
  const uint l = get_sub_group_local_id();
  g_sg16_f[l] = v;
  cl_cpu::g_barrier->wait();
  float m = g_sg16_f[0];
  for (uint i = 1u; i < 16u; ++i) m = std::fmax(m, g_sg16_f[i]);
  cl_cpu::g_barrier->wait();
  return m;
}
inline uint intel_sub_group_shuffle_down(uint cur, uint /*next*/, uint delta) {
  const uint l = get_sub_group_local_id();
  g_sg16_u[l] = cur;
  cl_cpu::g_barrier->wait();
  const uint res = (l + delta < 16u) ? g_sg16_u[l + delta] : cur;
  cl_cpu::g_barrier->wait();
  return res;
}
inline bool isfinite(float x) noexcept { return std::isfinite(x); }
inline uint min(uint a, uint b) noexcept { return (a < b) ? a : b; }
inline float fabs(float x) noexcept { return std::fabs(x); }
inline float fmax(float a, float b) noexcept { return std::fmax(a, b); }
using std::fma;

inline constexpr schar kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};
inline uint align_up_u32(uint v, uint a) noexcept { return ((v + a - 1u) / a) * a; }
inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) noexcept {
  return ((ulong)nb * (ulong)num_kg + (ulong)kg) * 8ul + (ulong)lane;
}

inline float4 operator+(float4 a, float4 b) noexcept {
  return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}
inline float dot(float4 a, float4 b) noexcept {
  return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}
inline float sum_f4(float4 v) noexcept { return (v.x + v.y) + (v.z + v.w); }
inline float mtp_sum_f4(float4 v) noexcept { return (v.x + v.y) + (v.z + v.w); }
inline float u16_to_f32(ushort h) noexcept { return fp16_to_f32_host(h); }
inline float decode_w4_sw_scale(ushort sw) noexcept {
  return u16_to_f32(static_cast<ushort>((sw & 0x0FFFu) << 3));
}
inline float decode_w4_sw_zero(ushort sw) noexcept {
  return static_cast<float>(sw >> 12);
}
inline void decode_w4_scale_and_zp(ushort sw,
                                   const ushort* p3_ptr,
                                   ulong p3_idx,
                                   uint has_zp,
                                   float* sc_out,
                                   float* zp_out) noexcept {
  if (has_zp == 2u) {
    const float sc = decode_w4_sw_scale(sw);
    *sc_out = sc;
    *zp_out = sc * decode_w4_sw_zero(sw);
  } else {
    const float sc = u16_to_f32(sw);
    *sc_out = sc;
    *zp_out = (has_zp != 0u) ? u16_to_f32(p3_ptr[p3_idx]) : 0.0f;
  }
}
inline float round_f16(float f) noexcept { return fp16_to_f32_host(f32_to_fp16_host(f)); }

inline half4 convert_half4(float4 v) noexcept {
  return {round_f16(v.x), round_f16(v.y), round_f16(v.z), round_f16(v.w)};
}
inline half4 convert_half4(uchar4 v) noexcept {
  return {round_f16(static_cast<float>(v.x)), round_f16(static_cast<float>(v.y)),
          round_f16(static_cast<float>(v.z)), round_f16(static_cast<float>(v.w))};
}
inline float dot_h4_f32(half4 a, float4 b) noexcept {
  return dot(float4(a.x, a.y, a.z, a.w), b);
}

inline uchar4 as_uchar4(uint u) noexcept {
  return {static_cast<uchar>(u & 0xFFu), static_cast<uchar>((u >> 8) & 0xFFu),
          static_cast<uchar>((u >> 16) & 0xFFu), static_cast<uchar>((u >> 24) & 0xFFu)};
}
inline float4 convert_float4(uchar4 v) noexcept {
  return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z),
          static_cast<float>(v.w)};
}
inline float dot_nib8_u4(uint wu, float4 xa, float4 xb) noexcept {
  const float4 q_even = convert_float4(as_uchar4(wu & 0x0F0F0F0Fu));
  const float4 q_odd = convert_float4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
  const float4 x_even = {xa.x, xa.z, xb.x, xb.z};
  const float4 x_odd = {xa.y, xa.w, xb.y, xb.w};
  return dot(q_even, x_even) + dot(q_odd, x_odd);
}
inline void unpack_nib8_u4(uint wu, float4* qe, float4* qo) noexcept {
  *qe = convert_float4(as_uchar4(wu & 0x0F0F0F0Fu));
  *qo = convert_float4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
}
inline int dp4a_ss_i32(uint a, uint b, int acc) noexcept {
  int sum = acc;
  for (uint i = 0u; i < 4u; ++i) {
    const int8_t sa = static_cast<int8_t>((a >> (i * 8u)) & 0xFFu);
    const int8_t sb = static_cast<int8_t>((b >> (i * 8u)) & 0xFFu);
    sum += static_cast<int>(sa) * static_cast<int>(sb);
  }
  return sum;
}

inline float4 OPT_LOAD_X4(const float4* base_f4, int imm_off) noexcept { return base_f4[imm_off]; }
inline float4 OPT_LOAD_X4(const float* base_f, int imm_off) noexcept {
  const float* q = base_f + static_cast<ptrdiff_t>(imm_off) * 4;
  return {q[0], q[1], q[2], q[3]};
}
inline float OPT_LOAD_F32(const float* p) noexcept { return *p; }
inline uint OPT_LOAD_U32(const uint* p) noexcept { return *p; }

inline ushort2 intel_sub_group_block_read_us2(const ushort* base) noexcept {
  const uint lane = get_sub_group_local_id();
  return {base[0u * 8u + lane], base[1u * 8u + lane]};
}
inline uint4 intel_sub_group_block_read4(const uint* base) noexcept {
  const uint lane = get_sub_group_local_id();
  return {base[0u * 8u + lane], base[1u * 8u + lane], base[2u * 8u + lane], base[3u * 8u + lane]};
}
inline uint8 intel_sub_group_block_read8(const uint* base) noexcept {
  const uint lane = get_sub_group_local_id();
  return {base[0u * 8u + lane], base[1u * 8u + lane], base[2u * 8u + lane], base[3u * 8u + lane],
          base[4u * 8u + lane], base[5u * 8u + lane], base[6u * 8u + lane], base[7u * 8u + lane]};
}
inline void opt_write_y(float* y, uint n, float val, float alpha, float beta) noexcept {
  if (beta == 0.0f) {
    y[n] = alpha * val;
  } else {
    y[n] = std::fma(alpha, val, beta * y[n]);
  }
}

#define __restrict__
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "gemv_v14.inc"
#include "draft_w4.inc"
#include "eh_fuse_ref.inc"
#include "draft_embed_eh.inc"
#include "w8_dequant_ref.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef __restrict__

}  // namespace t02_emu

namespace {

// Spawns `lanes` real threads per work-group (one WG at a time) with a real WG barrier.
template <typename F>
void run_wgs(uint32_t num_wgs, uint32_t lanes, F&& fn) {
  if (num_wgs == 0u || lanes == 0u) return;
  cl_cpu::Barrier bar(lanes);
  cl_cpu::g_barrier = &bar;
  for (uint32_t wg = 0u; wg < num_wgs; ++wg) {
    std::vector<std::thread> ths;
    ths.reserve(lanes);
    for (uint32_t l = 0u; l < lanes; ++l) {
      ths.emplace_back([&, wg, l]() {
        cl_cpu::tl_wg = wg;
        cl_cpu::tl_lane = l;
        t02_emu::tl_local_size = lanes;
        fn(wg, l);
      });
    }
    for (auto& th : ths) th.join();
  }
  cl_cpu::g_barrier = nullptr;
}

void run_ref_head(const std::vector<uint8_t>& Wp, const std::vector<float>& x,
                  std::vector<float>& y, uint32_t N, uint32_t K) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t sgs = (nb_cnt + 3u) / 4u;
  const uint32_t groups = (sgs * 8u + 63u) / 64u;
  run_wgs(groups, 64u, [&](uint32_t, uint32_t) {
    t02_emu::gemv_sg8_w4_xe_rb4_v2(Wp.data(), x.data(), y.data(), N, K, 0u, 0u, 1.0f, 0.0f);
  });
}

void run_new_head(const std::vector<uint8_t>& Wp, const std::vector<float>& x,
                  std::vector<float>& y, uint32_t N, uint32_t K) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t sgs = (nb_cnt + 3u) / 4u;
  const uint32_t groups = (sgs * 8u + 63u) / 64u;
  run_wgs(groups, 64u, [&](uint32_t, uint32_t) {
    t02_emu::mtp_draft_head_w4_gemv_kernel(Wp.data(), x.data(), y.data(), N, K);
  });
}

void run_ref_v2(const std::vector<uint8_t>& Wp, const std::vector<float>& x,
                std::vector<float>& y, uint32_t N, uint32_t K) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t local_x = (nb_cnt < 16u) ? 16u : ((nb_cnt < 64u) ? 32u : 64u);
  const uint32_t nb_per_wg = local_x >> 3;
  const uint32_t groups = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
  run_wgs(groups, local_x, [&](uint32_t, uint32_t) {
    t02_emu::gemv_sg8_w4_xe_v2(Wp.data(), x.data(), nullptr, y.data(), N, K, 0u, 0u, 1.0f, 0.0f);
  });
}

void run_ref_kpar16(const std::vector<uint8_t>& Wp, const std::vector<float>& x,
                    std::vector<float>& y, uint32_t N, uint32_t K) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  run_wgs(nb_cnt, 128u, [&](uint32_t, uint32_t) {
    t02_emu::gemv_sg8_kpar_w4_xe_v2(Wp.data(), x.data(), y.data(), N, K, 0u, 0u, 16u, 1.0f, 0.0f);
  });
}

void run_new_multi(const std::vector<const std::vector<uint8_t>*>& w_data,
                   const std::vector<uint32_t>& Ns,
                   const std::vector<float>& x,
                   const std::vector<std::vector<float>*>& ys,
                   uint32_t K,
                   uint32_t mode_mask) {
  uint32_t groups = 0u;
  for (uint32_t i = 0u; i < 5u; ++i) {
    const uint32_t nbi = (Ns[i] + 7u) >> 3;
    groups += ((mode_mask >> i) & 1u) ? nbi : ((nbi + 15u) >> 4);
  }
  run_wgs(groups, 128u, [&](uint32_t, uint32_t) {
    t02_emu::mtp_draft_multi_w4_gemv_kernel(
        w_data[0]->data(), w_data[1]->data(), w_data[2]->data(), w_data[3]->data(),
        w_data[4]->data(), x.data(), ys[0]->data(), ys[1]->data(), ys[2]->data(), ys[3]->data(),
        ys[4]->data(), Ns[0], Ns[1], Ns[2], Ns[3], Ns[4], K, mode_mask);
  });
}

void run_ref_head_g128(const std::vector<uint8_t>& Wp, const std::vector<float>& x,
                       std::vector<float>& y, uint32_t N, uint32_t K, uint32_t gs_shift) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t sgs = (nb_cnt + 3u) / 4u;
  const uint32_t groups = (sgs * 8u + 63u) / 64u;
  run_wgs(groups, 64u, [&](uint32_t, uint32_t) {
    t02_emu::gemv_sg8_w4_xe_rb4_v2(Wp.data(), x.data(), y.data(), N, K, gs_shift, 0u, 1.0f, 0.0f);
  });
}

void run_new_head_rb1(const std::vector<uint8_t>& Wp, const std::vector<float>& x,
                      std::vector<float>& y, uint32_t N, uint32_t K) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t groups = (nb_cnt + 7u) / 8u;
  run_wgs(groups, 64u, [&](uint32_t, uint32_t) {
    t02_emu::mtp_draft_head_w4_gemv_rb1_kernel(Wp.data(), x.data(), y.data(), N, K);
  });
}

void run_new_head_rb2(const std::vector<uint8_t>& Wp, const std::vector<float>& x,
                      std::vector<float>& y, uint32_t N, uint32_t K) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t sgs = (nb_cnt + 1u) / 2u;
  const uint32_t groups = (sgs + 7u) / 8u;
  run_wgs(groups, 64u, [&](uint32_t, uint32_t) {
    t02_emu::mtp_draft_head_w4_gemv_rb2_kernel(Wp.data(), x.data(), y.data(), N, K);
  });
}

void run_new_head_rb1_g128(const std::vector<uint8_t>& Wp, const std::vector<float>& x,
                           std::vector<float>& y, uint32_t N, uint32_t K, uint32_t gs_shift) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t groups = (nb_cnt + 7u) / 8u;
  run_wgs(groups, 64u, [&](uint32_t, uint32_t) {
    t02_emu::mtp_draft_head_w4_gemv_rb1_g128_kernel(Wp.data(), x.data(), y.data(), N, K, gs_shift);
  });
}

void run_new_head_rb2_g128(const std::vector<uint8_t>& Wp, const std::vector<float>& x,
                           std::vector<float>& y, uint32_t N, uint32_t K, uint32_t gs_shift) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t sgs = (nb_cnt + 1u) / 2u;
  const uint32_t groups = (sgs + 7u) / 8u;
  run_wgs(groups, 64u, [&](uint32_t, uint32_t) {
    t02_emu::mtp_draft_head_w4_gemv_rb2_g128_kernel(Wp.data(), x.data(), y.data(), N, K, gs_shift);
  });
}

void run_new_head_rb4_g128(const std::vector<uint8_t>& Wp, const std::vector<float>& x,
                           std::vector<float>& y, uint32_t N, uint32_t K, uint32_t gs_shift) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t sgs = (nb_cnt + 3u) / 4u;
  const uint32_t groups = (sgs * 8u + 63u) / 64u;
  run_wgs(groups, 64u, [&](uint32_t, uint32_t) {
    t02_emu::mtp_draft_head_w4_gemv_rb4_g128_kernel(Wp.data(), x.data(), y.data(), N, K, gs_shift);
  });
}

void run_ref_v2_g128(const std::vector<uint8_t>& Wp, const std::vector<float>& x,
                     std::vector<float>& y, uint32_t N, uint32_t K, uint32_t gs_shift) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  const uint32_t local_x = (nb_cnt < 16u) ? 16u : ((nb_cnt < 64u) ? 32u : 64u);
  const uint32_t nb_per_wg = local_x >> 3;
  const uint32_t groups = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
  run_wgs(groups, local_x, [&](uint32_t, uint32_t) {
    t02_emu::gemv_sg8_w4_xe_v2(Wp.data(), x.data(), nullptr, y.data(), N, K, gs_shift, 0u, 1.0f,
                               0.0f);
  });
}

void run_ref_kpar16_g128(const std::vector<uint8_t>& Wp, const std::vector<float>& x,
                         std::vector<float>& y, uint32_t N, uint32_t K, uint32_t gs_shift) {
  const uint32_t nb_cnt = (N + 7u) >> 3;
  run_wgs(nb_cnt, 128u, [&](uint32_t, uint32_t) {
    t02_emu::gemv_sg8_kpar_w4_xe_v2(Wp.data(), x.data(), y.data(), N, K, gs_shift, 0u, 16u, 1.0f,
                                    0.0f);
  });
}

void run_new_multi_g128(const std::vector<const std::vector<uint8_t>*>& w_data,
                        const std::vector<uint32_t>& Ns, const std::vector<float>& x,
                        const std::vector<std::vector<float>*>& ys, uint32_t K,
                        uint32_t gs_shift, uint32_t mode_mask) {
  uint32_t groups = 0u;
  for (uint32_t i = 0u; i < 5u; ++i) {
    const uint32_t nbi = (Ns[i] + 7u) >> 3;
    groups += ((mode_mask >> i) & 1u) ? nbi : ((nbi + 15u) >> 4);
  }
  run_wgs(groups, 128u, [&](uint32_t, uint32_t) {
    t02_emu::mtp_draft_multi_w4_gemv_g128_kernel(
        w_data[0]->data(), w_data[1]->data(), w_data[2]->data(), w_data[3]->data(),
        w_data[4]->data(), x.data(), ys[0]->data(), ys[1]->data(), ys[2]->data(), ys[3]->data(),
        ys[4]->data(), Ns[0], Ns[1], Ns[2], Ns[3], Ns[4], K, gs_shift, mode_mask);
  });
}

std::vector<uint8_t> pack_w4_gs(uint32_t N, uint32_t K, uint32_t seed, uint16_t gs) {
  const std::vector<float> Wf = rnd(static_cast<size_t>(N) * K, seed, -0.8f, 0.8f);
  std::vector<uint8_t> Wp;
  const auto r = arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, gs, N, K,
                                                  Wf.data(), Wp);
  ASSERT_TRUE(r.ok());
  return Wp;
}

std::vector<uint8_t> pack_w8_gs(uint32_t N, uint32_t K, uint32_t seed, uint16_t gs) {
  const std::vector<float> Wf = rnd(static_cast<size_t>(N) * K, seed, -0.9f, 0.9f);
  std::vector<uint8_t> Wp;
  const auto r = arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, N, K,
                                                  Wf.data(), Wp);
  ASSERT_TRUE(r.ok());
  return Wp;
}

std::vector<uint8_t> pack_w4(uint32_t N, uint32_t K, uint32_t seed) {
  return pack_w4_gs(N, K, seed, 32u);
}

void assert_outputs_valid_and_equal(const std::vector<float>& ref, const std::vector<float>& got,
                                    uint32_t N) {
  for (uint32_t i = 0u; i < N; ++i) {
    ASSERT_TRUE(!is_sentinel(got[i]));
    ASSERT_TRUE(std::isfinite(got[i]));
    ASSERT_TRUE(!is_sentinel(ref[i]));
  }
  ASSERT_EQ(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)), 0);
}

void run_embed_ref_eh(const std::vector<uint8_t>& Wp, uint32_t N, uint32_t K, uint32_t gs,
                      uint32_t token, const std::vector<float>& h, const std::vector<float>& w_e,
                      const std::vector<float>& w_h, uint32_t HC, float eps,
                      std::vector<float>& out) {
  std::vector<float> tok(static_cast<size_t>(K));
  for (uint32_t c = 0u; c < K; ++c) {
    tok[c] = (token < N) ? t02_emu::dequant_elem_any(Wp.data(), 2u, N, K, gs, 0u, token, c)
                         : 0.0f;
  }
  run_wgs(HC, 256u, [&](uint32_t, uint32_t) {
    t02_emu::mtp_eh_fuse_concat_kernel(tok.data(), h.data(), w_e.data(), w_h.data(), out.data(),
                                       HC, K, eps);
  });
}

void run_embed_fused_w8(const std::vector<uint8_t>& Wp, uint32_t N, uint32_t K, uint32_t gs,
                        uint32_t token, const std::vector<float>& h, const std::vector<float>& w_e,
                        const std::vector<float>& w_h, uint32_t HC, float eps,
                        std::vector<float>& out) {
  uint tid = token;
  if (gs == 32u) {
    run_wgs(HC, 256u, [&](uint32_t, uint32_t) {
      t02_emu::mtp_draft_embed_eh_w8_kernel(Wp.data(), &tid, h.data(), w_e.data(), w_h.data(),
                                            out.data(), N, K, eps);
    });
  } else {
    const uint32_t gs_shift = (gs == 64u) ? 1u : ((gs == 128u) ? 2u : 3u);
    run_wgs(HC, 256u, [&](uint32_t, uint32_t) {
      t02_emu::mtp_draft_embed_eh_w8_g128_kernel(Wp.data(), &tid, h.data(), w_e.data(),
                                                 w_h.data(), out.data(), N, K, gs_shift, eps);
    });
  }
}

}  // namespace

ARCJET_TEST(t02_draft_w4_guard_shapes_and_env) {
  using arcjet::ArcjetDType;
  using arcjet::xe::QuantMatrixView;
  auto mk = [](ArcjetDType dt, uint32_t rows, uint32_t cols) {
    QuantMatrixView W{};
    W.data = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x1000u));
    W.dtype = dt;
    W.rows = rows;
    W.cols = cols;
    W.group_size = 32;
    W.has_zero_point = false;
    W.expert_stride_bytes = 0;
    return W;
  };
  unsetenv("ARCJET_W4_OPT_V2");
  unsetenv("ARCJET_W4_DP4A");

  // Real draft matrices: wq [8192, 2048] (mode 0), wk/wv/idx_q/sh_gate/sh_up [512, 2048] and
  // idx_k [128, 2048] (mode 1), draft_head [40282, 2048] (mode 0 plan).
  ASSERT_TRUE(arcjet::xe::mtp::draft_w4_gemv_supported(mk(ArcjetDType::W4_XE, 8192, 2048)));
  ASSERT_TRUE(arcjet::xe::mtp::draft_w4_gemv_supported(mk(ArcjetDType::W4_XE, 512, 2048)));
  ASSERT_TRUE(arcjet::xe::mtp::draft_w4_gemv_supported(mk(ArcjetDType::W4_XE, 128, 2048)));
  ASSERT_TRUE(arcjet::xe::mtp::draft_w4_gemv_supported(mk(ArcjetDType::W4_XE, 40282, 2048)));
  // k_par=1 plan via active_kb/4 < 2 (K = 128).
  ASSERT_TRUE(arcjet::xe::mtp::draft_w4_gemv_supported(mk(ArcjetDType::W4_XE, 64, 128)));

  // Rejections: wrong dtype / zero-point / expert stride / group size / K % 64 != 0.
  ASSERT_TRUE(!arcjet::xe::mtp::draft_w4_gemv_supported(mk(ArcjetDType::W8_XE, 512, 2048)));
  ASSERT_TRUE(!arcjet::xe::mtp::draft_w4_gemv_supported(mk(ArcjetDType::FP32, 512, 2048)));
  auto W = mk(ArcjetDType::W4_XE, 512, 2048);
  W.has_zero_point = true;
  ASSERT_TRUE(!arcjet::xe::mtp::draft_w4_gemv_supported(W));
  W = mk(ArcjetDType::W4_XE, 512, 2048);
  W.expert_stride_bytes = 1024u;
  ASSERT_TRUE(!arcjet::xe::mtp::draft_w4_gemv_supported(W));
  // v15 T16: g64/g128 W4_XE are supported through dedicated _g128 kernel entries; non-power-of-
  // two / < 32 / zero group sizes stay rejected.
  W = mk(ArcjetDType::W4_XE, 512, 2048);
  W.group_size = 128;
  ASSERT_TRUE(arcjet::xe::mtp::draft_w4_gemv_supported(W));
  W.group_size = 64;
  ASSERT_TRUE(arcjet::xe::mtp::draft_w4_gemv_supported(W));
  W.group_size = 96;
  ASSERT_TRUE(!arcjet::xe::mtp::draft_w4_gemv_supported(W));
  W.group_size = 16;
  ASSERT_TRUE(!arcjet::xe::mtp::draft_w4_gemv_supported(W));
  W.group_size = 0;
  ASSERT_TRUE(!arcjet::xe::mtp::draft_w4_gemv_supported(W));
  ASSERT_TRUE(!arcjet::xe::mtp::draft_w4_gemv_supported(mk(ArcjetDType::W4_XE, 512, 2056)));
  // k_par=32 (nb_cnt <= 32) and k_par=24 (32 < nb_cnt <= 40) plans are not implemented here.
  ASSERT_TRUE(!arcjet::xe::mtp::draft_w4_gemv_supported(mk(ArcjetDType::W4_XE, 256, 8192)));
  ASSERT_TRUE(!arcjet::xe::mtp::draft_w4_gemv_supported(mk(ArcjetDType::W4_XE, 260, 8192)));

  // Env overrides: ARCJET_W4_DP4A=1 or ARCJET_W4_OPT_V2=0 change the reference arithmetic.
  setenv("ARCJET_W4_DP4A", "1", 1);
  ASSERT_TRUE(!arcjet::xe::mtp::draft_w4_gemv_supported(mk(ArcjetDType::W4_XE, 512, 2048)));
  unsetenv("ARCJET_W4_DP4A");
  setenv("ARCJET_W4_OPT_V2", "0", 1);
  ASSERT_TRUE(!arcjet::xe::mtp::draft_w4_gemv_supported(mk(ArcjetDType::W4_XE, 512, 2048)));
  unsetenv("ARCJET_W4_OPT_V2");
  ASSERT_TRUE(arcjet::xe::mtp::draft_w4_gemv_supported(mk(ArcjetDType::W4_XE, 512, 2048)));
}

ARCJET_TEST(t02_draft_head_w4_gemv_bitwise_matches_rb4_v2) {
  struct Shape {
    uint32_t N, K;
  };
  const Shape shapes[] = {{37, 64}, {37, 128}, {37, 512}, {256, 256}, {128, 512}};
  uint32_t seed = 202601u;
  for (const auto& s : shapes) {
    const std::vector<uint8_t> Wp = pack_w4(s.N, s.K, seed++);
    const std::vector<float> x = rnd(s.K, seed++, -1.2f, 1.2f);
    const size_t cap = static_cast<size_t>(s.N) + 16u;
    std::vector<float> y_ref(cap, sentinel());
    std::vector<float> y_new(cap, sentinel());
    run_ref_head(Wp, x, y_ref, s.N, s.K);
    run_new_head(Wp, x, y_new, s.N, s.K);
    bool any_nonzero = false;
    for (uint32_t i = 0u; i < s.N; ++i) {
      ASSERT_TRUE(std::isfinite(y_ref[i]));
      if (y_ref[i] != 0.0f) any_nonzero = true;
    }
    ASSERT_TRUE(any_nonzero);
    assert_outputs_valid_and_equal(y_ref, y_new, s.N);
  }
}

ARCJET_TEST(t02_draft_multi_w4_gemv_mode1_kpar16_matches_reference) {
  // Mode 1 (k_par=16) with the real draft shape K = 2048 (2 kb-pairs per k_slice -> exercises the
  // interleaved pair order k_slice, k_slice + 16) and the 5-matrix QSA-projection fusion.
  const uint32_t K = 2048u;
  const uint32_t Ns_arr[5] = {64u, 16u, 24u, 8u, 32u};
  std::vector<uint8_t> Wps[5];
  std::vector<std::vector<float>> x_shapes(5);
  // Fused launch shares one x across all 5 matrices.
  const std::vector<float> x = rnd(K, 202620u, -1.1f, 1.1f);
  std::vector<float> y_refs[5];
  std::vector<float> y_new[5];
  for (uint32_t i = 0u; i < 5u; ++i) {
    Wps[i] = pack_w4(Ns_arr[i], K, 202621u + i);
    const size_t cap = static_cast<size_t>(Ns_arr[i]) + 13u;
    y_refs[i].assign(cap, sentinel());
    y_new[i].assign(cap, sentinel());
    run_ref_kpar16(Wps[i], x, y_refs[i], Ns_arr[i], K);
    // Fused launch must hit the same per-matrix numbers as the reference k_par=16 kernel.
  }
  std::vector<const std::vector<uint8_t>*> w_ptrs;
  std::vector<std::vector<float>*> y_ptrs;
  std::vector<uint32_t> Ns;
  for (uint32_t i = 0u; i < 5u; ++i) {
    w_ptrs.push_back(&Wps[i]);
    y_ptrs.push_back(&y_new[i]);
    Ns.push_back(Ns_arr[i]);
  }
  // All 5 slots are mode 1 (bit i = 1) on K = 2048.
  run_new_multi(w_ptrs, Ns, x, y_ptrs, K, 0x1Fu);
  for (uint32_t i = 0u; i < 5u; ++i) {
    bool any_nonzero = false;
    for (uint32_t r = 0u; r < Ns_arr[i]; ++r) {
      ASSERT_TRUE(std::isfinite(y_refs[i][r]));
      if (y_refs[i][r] != 0.0f) any_nonzero = true;
    }
    ASSERT_TRUE(any_nonzero);
    assert_outputs_valid_and_equal(y_refs[i], y_new[i], Ns_arr[i]);
  }

  // 2-matrix shared-expert fusion (count = 2): slots 2..4 are unused padding (N = 0) and must
  // not write anything.
  {
    const uint32_t n0 = 24u, n1 = 16u;
    const std::vector<uint8_t> W0 = pack_w4(n0, K, 202640u);
    const std::vector<uint8_t> W1 = pack_w4(n1, K, 202641u);
    std::vector<float> r0(n0 + 7u, sentinel()), r1(n1 + 7u, sentinel());
    std::vector<float> g0(n0 + 7u, sentinel()), g1(n1 + 7u, sentinel());
    std::vector<float> dummy(16u, sentinel());
    run_ref_kpar16(W0, x, r0, n0, K);
    run_ref_kpar16(W1, x, r1, n1, K);
    const std::vector<const std::vector<uint8_t>*> w2 = {&W0, &W1, &W0, &W0, &W0};
    const std::vector<std::vector<float>*> y2 = {&g0, &g1, &dummy, &dummy, &dummy};
    const std::vector<uint32_t> n2 = {n0, n1, 0u, 0u, 0u};
    run_new_multi(w2, n2, x, y2, K, 0x03u);
    assert_outputs_valid_and_equal(r0, g0, n0);
    assert_outputs_valid_and_equal(r1, g1, n1);
    for (float v : dummy) ASSERT_TRUE(is_sentinel(v));
  }

  // K = 1024 (active_kb = 32 -> one kb-pair per k_slice) with a partial row block N = 37.
  {
    const uint32_t N = 37u, K2 = 1024u;
    const std::vector<uint8_t> W = pack_w4(N, K2, 202650u);
    const std::vector<float> x2 = rnd(K2, 202651u, -1.1f, 1.1f);
    std::vector<float> r(N + 9u, sentinel()), g(N + 9u, sentinel());
    std::vector<float> dummy(8u, sentinel());
    run_ref_kpar16(W, x2, r, N, K2);
    const std::vector<const std::vector<uint8_t>*> w3 = {&W, &W, &W, &W, &W};
    const std::vector<std::vector<float>*> y3 = {&g, &dummy, &dummy, &dummy, &dummy};
    const std::vector<uint32_t> n3 = {N, 0u, 0u, 0u, 0u};
    run_new_multi(w3, n3, x2, y3, K2, 0x01u);
    assert_outputs_valid_and_equal(r, g, N);
    for (float v : dummy) ASSERT_TRUE(is_sentinel(v));
  }
}

ARCJET_TEST(t02_draft_multi_w4_gemv_mode0_and_mixed_modes_match_reference) {
  // K = 128 -> active_kb/4 = 1 < 2, the k_par=1 plan that dispatches mode 0 for small matrices.
  // Mixed mode_mask exercises both bodies (and zero-work k_slices for mode 1) in one launch.
  {
    const uint32_t K = 128u;
    const uint32_t Ns_arr[5] = {37u, 16u, 21u, 8u, 33u};
    const uint32_t mode_mask = 0x0Au;  // slots 1 and 3 are mode 1, slots 0/2/4 mode 0
    const std::vector<float> x = rnd(K, 202660u, -1.3f, 1.3f);
    std::vector<uint8_t> Wps[5];
    std::vector<float> y_refs[5];
    std::vector<float> y_new[5];
    for (uint32_t i = 0u; i < 5u; ++i) {
      Wps[i] = pack_w4(Ns_arr[i], K, 202661u + i);
      const size_t cap = static_cast<size_t>(Ns_arr[i]) + 11u;
      y_refs[i].assign(cap, sentinel());
      y_new[i].assign(cap, sentinel());
      if ((mode_mask >> i) & 1u) {
        run_ref_kpar16(Wps[i], x, y_refs[i], Ns_arr[i], K);
      } else {
        run_ref_v2(Wps[i], x, y_refs[i], Ns_arr[i], K);
      }
    }
    std::vector<const std::vector<uint8_t>*> w_ptrs;
    std::vector<std::vector<float>*> y_ptrs;
    std::vector<uint32_t> Ns;
    for (uint32_t i = 0u; i < 5u; ++i) {
      w_ptrs.push_back(&Wps[i]);
      y_ptrs.push_back(&y_new[i]);
      Ns.push_back(Ns_arr[i]);
    }
    run_new_multi(w_ptrs, Ns, x, y_ptrs, K, mode_mask);
    for (uint32_t i = 0u; i < 5u; ++i) {
      bool any_nonzero = false;
      for (uint32_t r = 0u; r < Ns_arr[i]; ++r) {
        ASSERT_TRUE(std::isfinite(y_refs[i][r]));
        if (y_refs[i][r] != 0.0f) any_nonzero = true;
      }
      ASSERT_TRUE(any_nonzero);
      assert_outputs_valid_and_equal(y_refs[i], y_new[i], Ns_arr[i]);
    }
  }

  // K = 64 (single kb-pair) mode 0 with a non-multiple-of-8 row count.
  {
    const uint32_t N = 37u, K = 64u;
    const std::vector<uint8_t> W = pack_w4(N, K, 202670u);
    const std::vector<float> x = rnd(K, 202671u, -1.3f, 1.3f);
    std::vector<float> r(N + 5u, sentinel()), g(N + 5u, sentinel());
    std::vector<float> dummy(8u, sentinel());
    run_ref_v2(W, x, r, N, K);
    const std::vector<const std::vector<uint8_t>*> w2 = {&W, &W, &W, &W, &W};
    const std::vector<std::vector<float>*> y2 = {&g, &dummy, &dummy, &dummy, &dummy};
    const std::vector<uint32_t> n2 = {N, 0u, 0u, 0u, 0u};
    run_new_multi(w2, n2, x, y2, K, 0x00u);
    assert_outputs_valid_and_equal(r, g, N);
    for (float v : dummy) ASSERT_TRUE(is_sentinel(v));
  }
}

ARCJET_TEST(t16_draft_head_and_embed_contract) {
  using arcjet::ArcjetDType;
  using arcjet::xe::QuantMatrixView;
  auto mk = [](ArcjetDType dt, uint32_t rows, uint32_t cols, uint16_t gs) {
    QuantMatrixView W{};
    W.data = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x1000u));
    W.dtype = dt;
    W.rows = rows;
    W.cols = cols;
    W.group_size = gs;
    W.has_zero_point = false;
    W.expert_stride_bytes = 0;
    return W;
  };
  auto name_is = [](const char* got, const char* want) {
    return got != nullptr && std::strcmp(got, want) == 0;
  };

  // ARCJET_MTP_DRAFT_HEAD_RB parser: exact "1" / "2" / "4" select geometry, default rb4.
  unsetenv("ARCJET_MTP_DRAFT_HEAD_RB");
  ASSERT_TRUE(arcjet::xe::mtp::draft_head_rb_from_env() == 4u);
  setenv("ARCJET_MTP_DRAFT_HEAD_RB", "1", 1);
  ASSERT_TRUE(arcjet::xe::mtp::draft_head_rb_from_env() == 1u);
  setenv("ARCJET_MTP_DRAFT_HEAD_RB", "2", 1);
  ASSERT_TRUE(arcjet::xe::mtp::draft_head_rb_from_env() == 2u);
  setenv("ARCJET_MTP_DRAFT_HEAD_RB", "4", 1);
  ASSERT_TRUE(arcjet::xe::mtp::draft_head_rb_from_env() == 4u);
  setenv("ARCJET_MTP_DRAFT_HEAD_RB", "3", 1);
  ASSERT_TRUE(arcjet::xe::mtp::draft_head_rb_from_env() == 4u);
  setenv("ARCJET_MTP_DRAFT_HEAD_RB", "02", 1);
  ASSERT_TRUE(arcjet::xe::mtp::draft_head_rb_from_env() == 4u);
  setenv("ARCJET_MTP_DRAFT_HEAD_RB", "", 1);
  ASSERT_TRUE(arcjet::xe::mtp::draft_head_rb_from_env() == 4u);
  unsetenv("ARCJET_MTP_DRAFT_HEAD_RB");

  // Draft lm_head geometry: real Qwen4 vocab 40282 rows (nb_cnt = 5036) plus partial rows.
  {
    const auto g1 = arcjet::xe::mtp::draft_head_w4_geometry(40282u, 1u);
    ASSERT_TRUE(g1.groups_x == 630u && g1.local_x == 64u);
    const auto g2 = arcjet::xe::mtp::draft_head_w4_geometry(40282u, 2u);
    ASSERT_TRUE(g2.groups_x == 315u && g2.local_x == 64u);
    const auto g4 = arcjet::xe::mtp::draft_head_w4_geometry(40282u, 4u);
    ASSERT_TRUE(g4.groups_x == 158u && g4.local_x == 64u);
    // 37 rows -> nb_cnt 5; 65 rows -> nb_cnt 9; 1 row -> nb_cnt 1.
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_geometry(37u, 1u).groups_x == 1u);
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_geometry(37u, 2u).groups_x == 1u);
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_geometry(37u, 4u).groups_x == 1u);
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_geometry(65u, 1u).groups_x == 2u);
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_geometry(65u, 2u).groups_x == 1u);
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_geometry(65u, 4u).groups_x == 1u);
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_geometry(1u, 1u).groups_x == 1u);
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_geometry(1u, 2u).local_x == 64u);
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_geometry(37u, 2u).local_x == 64u);
    const auto bad0 = arcjet::xe::mtp::draft_head_w4_geometry(40282u, 0u);
    ASSERT_TRUE(bad0.groups_x == 0u && bad0.local_x == 0u);
    const auto bad3 = arcjet::xe::mtp::draft_head_w4_geometry(40282u, 3u);
    ASSERT_TRUE(bad3.groups_x == 0u && bad3.local_x == 0u);
    const auto bad5 = arcjet::xe::mtp::draft_head_w4_geometry(65u, 5u);
    ASSERT_TRUE(bad5.groups_x == 0u && bad5.local_x == 0u);
  }

  // Draft lm_head entry selection: g32 and g64/g128 use dedicated kernel names.
  {
    const auto Wg32 = mk(ArcjetDType::W4_XE, 40282, 2048, 32);
    ASSERT_TRUE(name_is(arcjet::xe::mtp::draft_head_w4_kernel_name(Wg32, 1u),
                        "mtp_draft_head_w4_gemv_rb1_kernel"));
    ASSERT_TRUE(name_is(arcjet::xe::mtp::draft_head_w4_kernel_name(Wg32, 2u),
                        "mtp_draft_head_w4_gemv_rb2_kernel"));
    ASSERT_TRUE(name_is(arcjet::xe::mtp::draft_head_w4_kernel_name(Wg32, 4u),
                        "mtp_draft_head_w4_gemv_kernel"));
    const auto Wg128 = mk(ArcjetDType::W4_XE, 40282, 2048, 128);
    ASSERT_TRUE(name_is(arcjet::xe::mtp::draft_head_w4_kernel_name(Wg128, 1u),
                        "mtp_draft_head_w4_gemv_rb1_g128_kernel"));
    ASSERT_TRUE(name_is(arcjet::xe::mtp::draft_head_w4_kernel_name(Wg128, 2u),
                        "mtp_draft_head_w4_gemv_rb2_g128_kernel"));
    ASSERT_TRUE(name_is(arcjet::xe::mtp::draft_head_w4_kernel_name(Wg128, 4u),
                        "mtp_draft_head_w4_gemv_rb4_g128_kernel"));
    const auto Wg64 = mk(ArcjetDType::W4_XE, 40282, 2048, 64);
    ASSERT_TRUE(name_is(arcjet::xe::mtp::draft_head_w4_kernel_name(Wg64, 1u),
                        "mtp_draft_head_w4_gemv_rb1_g128_kernel"));
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_kernel_name(Wg32, 3u) == nullptr);
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_kernel_name(Wg32, 0u) == nullptr);
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_kernel_name(
                    mk(ArcjetDType::W8_XE, 40282, 2048, 32), 1u) == nullptr);
    auto Wzp = Wg32;
    Wzp.has_zero_point = true;
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_kernel_name(Wzp, 1u) == nullptr);
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_kernel_name(
                    mk(ArcjetDType::W4_XE, 40282, 2056, 32), 1u) == nullptr);
    // k_par=32 plan (nb_cnt <= 32, active_kb >= 128) is not implemented.
    ASSERT_TRUE(arcjet::xe::mtp::draft_head_w4_kernel_name(
                    mk(ArcjetDType::W4_XE, 256, 8192, 32), 1u) == nullptr);
  }

  // Fused embed+EH support and entry selection (W8_XE, no zp, power-of-two gs >= 32).
  {
    const auto We32 = mk(ArcjetDType::W8_XE, 151936, 2048, 32);
    ASSERT_TRUE(arcjet::xe::mtp::draft_embed_eh_supported(We32));
    ASSERT_TRUE(name_is(arcjet::xe::mtp::draft_embed_eh_kernel_name(We32),
                        "mtp_draft_embed_eh_w8_kernel"));
    const auto We0 = mk(ArcjetDType::W8_XE, 151936, 2048, 0);
    ASSERT_TRUE(arcjet::xe::mtp::draft_embed_eh_supported(We0));
    ASSERT_TRUE(name_is(arcjet::xe::mtp::draft_embed_eh_kernel_name(We0),
                        "mtp_draft_embed_eh_w8_kernel"));
    const auto We128 = mk(ArcjetDType::W8_XE, 151936, 2048, 128);
    ASSERT_TRUE(arcjet::xe::mtp::draft_embed_eh_supported(We128));
    ASSERT_TRUE(name_is(arcjet::xe::mtp::draft_embed_eh_kernel_name(We128),
                        "mtp_draft_embed_eh_w8_g128_kernel"));
    const auto We64 = mk(ArcjetDType::W8_XE, 151936, 2048, 64);
    ASSERT_TRUE(arcjet::xe::mtp::draft_embed_eh_supported(We64));
    ASSERT_TRUE(name_is(arcjet::xe::mtp::draft_embed_eh_kernel_name(We64),
                        "mtp_draft_embed_eh_w8_g128_kernel"));
    ASSERT_TRUE(!arcjet::xe::mtp::draft_embed_eh_supported(
        mk(ArcjetDType::W8_XE, 151936, 2048, 48)));
    ASSERT_TRUE(!arcjet::xe::mtp::draft_embed_eh_supported(
        mk(ArcjetDType::W8_XE, 151936, 2048, 16)));
    ASSERT_TRUE(arcjet::xe::mtp::draft_embed_eh_kernel_name(
                    mk(ArcjetDType::W8_XE, 151936, 2048, 48)) == nullptr);
    auto Wezp = We32;
    Wezp.has_zero_point = true;
    ASSERT_TRUE(!arcjet::xe::mtp::draft_embed_eh_supported(Wezp));
    ASSERT_TRUE(arcjet::xe::mtp::draft_embed_eh_kernel_name(Wezp) == nullptr);
    auto Weexp = We32;
    Weexp.expert_stride_bytes = 1024u;
    ASSERT_TRUE(!arcjet::xe::mtp::draft_embed_eh_supported(Weexp));
    ASSERT_TRUE(!arcjet::xe::mtp::draft_embed_eh_supported(
        mk(ArcjetDType::W4_XE, 151936, 2048, 32)));
    ASSERT_TRUE(!arcjet::xe::mtp::draft_embed_eh_supported(
        mk(ArcjetDType::Q8_0_XE, 151936, 2048, 32)));
    ASSERT_TRUE(!arcjet::xe::mtp::draft_embed_eh_supported(
        mk(ArcjetDType::FP32, 151936, 2048, 32)));
    auto WeNull = We32;
    WeNull.data = nullptr;
    ASSERT_TRUE(!arcjet::xe::mtp::draft_embed_eh_supported(WeNull));
    ASSERT_TRUE(arcjet::xe::mtp::draft_embed_eh_kernel_name(WeNull) == nullptr);
    ASSERT_TRUE(!arcjet::xe::mtp::draft_embed_eh_supported(
        mk(ArcjetDType::W8_XE, 0, 2048, 32)));
    ASSERT_TRUE(!arcjet::xe::mtp::draft_embed_eh_supported(
        mk(ArcjetDType::W8_XE, 151936, 0, 32)));
  }

  // Multi-W4 GEMV compatibility gate (callers fall back to per-matrix matvec on mismatch).
  {
    const auto W32 = mk(ArcjetDType::W4_XE, 2048, 2048, 32);
    const auto W32b = mk(ArcjetDType::W4_XE, 512, 2048, 32);
    const auto W128 = mk(ArcjetDType::W4_XE, 512, 2048, 128);
    const auto W64 = mk(ArcjetDType::W4_XE, 512, 2048, 64);
    const auto W32c = mk(ArcjetDType::W4_XE, 512, 1024, 32);
    const QuantMatrixView same32[2] = {W32, W32b};
    ASSERT_TRUE(arcjet::xe::mtp::draft_multi_w4_gemv_compatible(same32, 2u));
    const QuantMatrixView same128[2] = {W128, W128};
    ASSERT_TRUE(arcjet::xe::mtp::draft_multi_w4_gemv_compatible(same128, 2u));
    const QuantMatrixView same64[2] = {W64, W64};
    ASSERT_TRUE(arcjet::xe::mtp::draft_multi_w4_gemv_compatible(same64, 2u));
    const QuantMatrixView mixed32_128[2] = {W32, W128};
    ASSERT_TRUE(!arcjet::xe::mtp::draft_multi_w4_gemv_compatible(mixed32_128, 2u));
    const QuantMatrixView mixed128_64[2] = {W128, W64};
    ASSERT_TRUE(!arcjet::xe::mtp::draft_multi_w4_gemv_compatible(mixed128_64, 2u));
    const QuantMatrixView mixed_cols[2] = {W32, W32c};
    ASSERT_TRUE(!arcjet::xe::mtp::draft_multi_w4_gemv_compatible(mixed_cols, 2u));
    const QuantMatrixView with_unsupported[2] = {W32, mk(ArcjetDType::W8_XE, 512, 2048, 32)};
    ASSERT_TRUE(!arcjet::xe::mtp::draft_multi_w4_gemv_compatible(with_unsupported, 2u));
    ASSERT_TRUE(!arcjet::xe::mtp::draft_multi_w4_gemv_compatible(nullptr, 2u));
    ASSERT_TRUE(!arcjet::xe::mtp::draft_multi_w4_gemv_compatible(same32, 0u));
    ASSERT_TRUE(!arcjet::xe::mtp::draft_multi_w4_gemv_compatible(same32, 6u));
  }
}

ARCJET_TEST(t16_draft_hc_mix_geometry_contract) {
  using arcjet::ArcjetDType;
  using arcjet::xe::QuantMatrixView;
  using arcjet::xe::mtp::DraftHcMixGeometry;
  using arcjet::xe::mtp::draft_hc_mix_geometry;
  auto mk = [](ArcjetDType dt, uint32_t rows, uint32_t cols, uint16_t gs) {
    QuantMatrixView W{};
    W.data = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x2000u));
    W.dtype = dt;
    W.rows = rows;
    W.cols = cols;
    W.group_size = gs;
    W.has_zero_point = false;
    W.expert_stride_bytes = 0;
    return W;
  };
  const auto w_di = mk(ArcjetDType::W8_XE, 260, 2048, 32);
  const auto w_d = mk(ArcjetDType::W8_XE, 256, 2048, 32);
  const auto w_up = mk(ArcjetDType::W8_XE, 8192, 256, 32);

  // Real Qwen4 W8 g32 attn/ffn (down_inject [260, 2048], down [256, 2048], up [8192, 256]).
  DraftHcMixGeometry hc{};
  ASSERT_TRUE(draft_hc_mix_geometry(w_di, w_d, w_up, 256u, 4u, 2048u, true, true, hc));
  ASSERT_TRUE(hc.fuse_down && hc.fuse_up && !hc.deferred_inject);
  ASSERT_TRUE(hc.down_groups == 33u && hc.down_k_par == 16u && hc.down_local_x == 128u);
  ASSERT_TRUE(hc.up_groups == 128u && hc.up_k_par == 1u && hc.up_local_x == 64u);
  ASSERT_TRUE(hc.deferred_nb_offset == 0u && hc.deferred_nb_tail == 0u && hc.deferred_k_par == 0u);

  // Head (hc_head: w_down [256, 2048], with_inject=false, fused_down_inject=false).
  ASSERT_TRUE(draft_hc_mix_geometry(w_di, w_d, w_up, 256u, 4u, 2048u, false, false, hc));
  ASSERT_TRUE(hc.fuse_down && hc.fuse_up && !hc.deferred_inject);
  ASSERT_TRUE(hc.down_groups == 32u && hc.down_k_par == 16u && hc.down_local_x == 128u);
  ASSERT_TRUE(hc.up_groups == 128u && hc.up_k_par == 1u && hc.up_local_x == 64u);

  // Wide down [260, 8192]: active_kb=256 -> max_kpar=32; deferred inject tail becomes active.
  const auto w_di_big = mk(ArcjetDType::W8_XE, 260, 8192, 32);
  ASSERT_TRUE(draft_hc_mix_geometry(w_di_big, w_d, w_up, 256u, 4u, 2048u, true, true, hc));
  ASSERT_TRUE(hc.fuse_down && hc.fuse_up && hc.deferred_inject);
  ASSERT_TRUE(hc.down_groups == 32u && hc.down_k_par == 32u && hc.down_local_x == 256u);
  ASSERT_TRUE(hc.deferred_nb_offset == 32u && hc.deferred_nb_tail == 1u &&
              hc.deferred_k_par == 32u);
  ASSERT_TRUE(hc.up_groups == 128u && hc.up_k_par == 1u && hc.up_local_x == 64u);

  // Head wide down: no deferred inject; k_par clamps 32 -> 24 for 33 WGs (one wave).
  const auto w_d_big = mk(ArcjetDType::W8_XE, 260, 8192, 32);
  ASSERT_TRUE(draft_hc_mix_geometry(w_di_big, w_d_big, w_up, 256u, 4u, 2048u, false, false, hc));
  ASSERT_TRUE(!hc.deferred_inject);
  ASSERT_TRUE(hc.down_groups == 33u && hc.down_k_par == 24u && hc.down_local_x == 192u);
  ASSERT_TRUE(hc.up_groups == 128u && hc.up_k_par == 1u && hc.up_local_x == 64u);

  // D = 1024: down k_par 8; up [4096, 256] k_par 4 with nb_per_wg = 1.
  const auto w_di_1024 = mk(ArcjetDType::W8_XE, 260, 1024, 32);
  const auto w_up_1024 = mk(ArcjetDType::W8_XE, 4096, 256, 32);
  ASSERT_TRUE(draft_hc_mix_geometry(w_di_1024, w_d, w_up_1024, 256u, 4u, 1024u, true, true, hc));
  ASSERT_TRUE(!hc.deferred_inject);
  ASSERT_TRUE(hc.down_groups == 33u && hc.down_k_par == 8u && hc.down_local_x == 64u);
  ASSERT_TRUE(hc.up_groups == 128u && hc.up_k_par == 4u && hc.up_local_x == 128u);

  // Rejections: out must be fully zeroed on failure.
  auto expect_reject = [&](const QuantMatrixView& wdi, const QuantMatrixView& wd,
                           const QuantMatrixView& wu, uint32_t lr, uint32_t hcc,
                           uint32_t hidden, bool with_inj, bool fused) {
    DraftHcMixGeometry out{};
    out.fuse_down = true;
    out.fuse_up = true;
    out.deferred_inject = true;
    out.down_groups = 77u;
    out.up_groups = 99u;
    const bool ok = draft_hc_mix_geometry(wdi, wd, wu, lr, hcc, hidden, with_inj, fused, out);
    ASSERT_TRUE(!ok);
    ASSERT_TRUE(!out.fuse_down && !out.fuse_up && !out.deferred_inject);
    ASSERT_TRUE(out.down_groups == 0u && out.down_k_par == 0u && out.down_local_x == 0u);
    ASSERT_TRUE(out.deferred_nb_offset == 0u && out.deferred_nb_tail == 0u &&
                out.deferred_k_par == 0u);
    ASSERT_TRUE(out.up_groups == 0u && out.up_k_par == 0u && out.up_local_x == 0u);
  };
  expect_reject(w_di, w_d, w_up, 256u, 4u, 2045u, true, true);  // D % 8 != 0
  expect_reject(w_di, w_d, w_up, 256u, 0u, 2048u, true, true);  // hc_count 0
  expect_reject(w_di, w_d, w_up, 256u, 9u, 2048u, true, true);  // hc_count > 8
  expect_reject(w_di, w_d, w_up, 0u, 4u, 2048u, true, true);    // lowrank 0
  expect_reject(w_di, w_d, mk(ArcjetDType::W8_XE, 8191, 256, 32), 256u, 4u, 2048u, true, true);
  expect_reject(w_di, w_d, mk(ArcjetDType::W8_XE, 2048, 256, 32), 256u, 4u, 2048u, true, true);
  expect_reject(mk(ArcjetDType::FP32, 260, 2048, 32), w_d, w_up, 256u, 4u, 2048u, true, true);
  expect_reject(w_di, w_d, mk(ArcjetDType::FP32, 8192, 256, 32), 256u, 4u, 2048u, true, true);
  expect_reject(w_di, w_d, w_up, 256u, 4u, 2048u, true, false);  // inject requires fused down
  QuantMatrixView w_null{};
  expect_reject(w_null, w_d, w_up, 256u, 4u, 2048u, true, true);
  expect_reject(w_di, w_d, w_null, 256u, 4u, 2048u, false, false);
}

ARCJET_TEST(t16_draft_head_occupancy_variants_match_reference) {
  // All three g32 draft-head occupancy variants (rb1 / rb2 / rb4) must be bit-identical to the
  // decode reference rb4 kernel for partial rows, boundary row counts and the real 40282-row
  // draft lm_head (nb_cnt = 5036 -> 630 / 315 / 158 WGs).
  struct Shape {
    uint32_t N, K;
  };
  const Shape shapes[] = {{1, 64}, {37, 2048}, {65, 256}, {40282, 2048}};
  uint32_t seed = 202616u;
  for (const auto& s : shapes) {
    const std::vector<uint8_t> Wp = pack_w4_gs(s.N, s.K, seed++, 32u);
    const std::vector<float> x = rnd(s.K, seed++, -1.2f, 1.2f);
    const size_t cap = static_cast<size_t>(s.N) + 16u;
    std::vector<float> y_ref(cap, sentinel());
    std::vector<float> y_rb1(cap, sentinel());
    std::vector<float> y_rb2(cap, sentinel());
    std::vector<float> y_rb4(cap, sentinel());
    run_ref_head(Wp, x, y_ref, s.N, s.K);
    run_new_head_rb1(Wp, x, y_rb1, s.N, s.K);
    run_new_head_rb2(Wp, x, y_rb2, s.N, s.K);
    run_new_head(Wp, x, y_rb4, s.N, s.K);
    bool any_nonzero = false;
    for (uint32_t i = 0u; i < s.N; ++i) {
      ASSERT_TRUE(std::isfinite(y_ref[i]));
      if (y_ref[i] != 0.0f) any_nonzero = true;
    }
    ASSERT_TRUE(any_nonzero);
    assert_outputs_valid_and_equal(y_ref, y_rb1, s.N);
    assert_outputs_valid_and_equal(y_ref, y_rb2, s.N);
    assert_outputs_valid_and_equal(y_ref, y_rb4, s.N);
  }
}

ARCJET_TEST(t16_draft_head_g128_matches_reference) {
  // Dedicated W4_XE g64/g128 draft-head entries (rb1 / rb2 / rb4) must be bit-identical to the
  // reference rb4 kernel's gs_shift != 0 branch (shared scale per kb pair).
  struct Shape {
    uint32_t N, K;
    uint16_t gs;
    uint32_t shift;
  };
  const Shape shapes[] = {
      {1, 128, 128, 2},   {37, 128, 128, 2},  {37, 256, 128, 2}, {37, 512, 128, 2},
      {65, 1024, 128, 2}, {32, 2048, 128, 2}, {37, 512, 64, 1},  {65, 2048, 64, 1},
  };
  uint32_t seed = 202630u;
  for (const auto& s : shapes) {
    const std::vector<uint8_t> Wp = pack_w4_gs(s.N, s.K, seed++, s.gs);
    const std::vector<float> x = rnd(s.K, seed++, -1.2f, 1.2f);
    const size_t cap = static_cast<size_t>(s.N) + 16u;
    std::vector<float> y_ref(cap, sentinel());
    std::vector<float> y_rb1(cap, sentinel());
    std::vector<float> y_rb2(cap, sentinel());
    std::vector<float> y_rb4(cap, sentinel());
    run_ref_head_g128(Wp, x, y_ref, s.N, s.K, s.shift);
    run_new_head_rb1_g128(Wp, x, y_rb1, s.N, s.K, s.shift);
    run_new_head_rb2_g128(Wp, x, y_rb2, s.N, s.K, s.shift);
    run_new_head_rb4_g128(Wp, x, y_rb4, s.N, s.K, s.shift);
    bool any_nonzero = false;
    for (uint32_t i = 0u; i < s.N; ++i) {
      ASSERT_TRUE(std::isfinite(y_ref[i]));
      if (y_ref[i] != 0.0f) any_nonzero = true;
    }
    ASSERT_TRUE(any_nonzero);
    assert_outputs_valid_and_equal(y_ref, y_rb1, s.N);
    assert_outputs_valid_and_equal(y_ref, y_rb2, s.N);
    assert_outputs_valid_and_equal(y_ref, y_rb4, s.N);
  }
}

ARCJET_TEST(t16_draft_multi_w4_gemv_g128_matches_reference) {
  // gs = 128 / gs = 64 fused multi-matrix W4_XE GEMV entry must match the per-matrix reference
  // kernels for mode 0 (gemv_sg8_w4_xe_v2) and mode 1 (gemv_sg8_kpar_w4_xe_v2), k_par = 16.
  {
    const uint32_t K = 2048u, shift = 2u;
    const uint32_t Ns_arr[5] = {64u, 16u, 24u, 8u, 32u};
    std::vector<uint8_t> Wps[5];
    const std::vector<float> x = rnd(K, 202700u, -1.1f, 1.1f);
    std::vector<float> y_refs[5];
    std::vector<float> y_new[5];
    for (uint32_t i = 0u; i < 5u; ++i) {
      Wps[i] = pack_w4_gs(Ns_arr[i], K, 202701u + i, 128u);
      const size_t cap = static_cast<size_t>(Ns_arr[i]) + 13u;
      y_refs[i].assign(cap, sentinel());
      y_new[i].assign(cap, sentinel());
      run_ref_kpar16_g128(Wps[i], x, y_refs[i], Ns_arr[i], K, shift);
    }
    std::vector<const std::vector<uint8_t>*> w_ptrs;
    std::vector<std::vector<float>*> y_ptrs;
    std::vector<uint32_t> Ns;
    for (uint32_t i = 0u; i < 5u; ++i) {
      w_ptrs.push_back(&Wps[i]);
      y_ptrs.push_back(&y_new[i]);
      Ns.push_back(Ns_arr[i]);
    }
    run_new_multi_g128(w_ptrs, Ns, x, y_ptrs, K, shift, 0x1Fu);
    for (uint32_t i = 0u; i < 5u; ++i) {
      bool any_nonzero = false;
      for (uint32_t r = 0u; r < Ns_arr[i]; ++r) {
        ASSERT_TRUE(std::isfinite(y_refs[i][r]));
        if (y_refs[i][r] != 0.0f) any_nonzero = true;
      }
      ASSERT_TRUE(any_nonzero);
      assert_outputs_valid_and_equal(y_refs[i], y_new[i], Ns_arr[i]);
    }
  }

  // 2-matrix shared-expert fusion; unused padded slots must not be written.
  {
    const uint32_t K = 2048u, shift = 2u;
    const uint32_t n0 = 24u, n1 = 16u;
    const std::vector<uint8_t> W0 = pack_w4_gs(n0, K, 202720u, 128u);
    const std::vector<uint8_t> W1 = pack_w4_gs(n1, K, 202721u, 128u);
    const std::vector<float> x = rnd(K, 202722u, -1.1f, 1.1f);
    std::vector<float> r0(n0 + 7u, sentinel()), r1(n1 + 7u, sentinel());
    std::vector<float> g0(n0 + 7u, sentinel()), g1(n1 + 7u, sentinel());
    std::vector<float> dummy(16u, sentinel());
    run_ref_kpar16_g128(W0, x, r0, n0, K, shift);
    run_ref_kpar16_g128(W1, x, r1, n1, K, shift);
    const std::vector<const std::vector<uint8_t>*> w2 = {&W0, &W1, &W0, &W0, &W0};
    const std::vector<std::vector<float>*> y2 = {&g0, &g1, &dummy, &dummy, &dummy};
    const std::vector<uint32_t> n2 = {n0, n1, 0u, 0u, 0u};
    run_new_multi_g128(w2, n2, x, y2, K, shift, 0x03u);
    assert_outputs_valid_and_equal(r0, g0, n0);
    assert_outputs_valid_and_equal(r1, g1, n1);
    for (float v : dummy) ASSERT_TRUE(is_sentinel(v));
  }

  // K = 1024 (four kb-pairs per k_slice), partial row block N = 37, single slot mode 1.
  {
    const uint32_t N = 37u, K = 1024u, shift = 2u;
    const std::vector<uint8_t> W = pack_w4_gs(N, K, 202730u, 128u);
    const std::vector<float> x = rnd(K, 202731u, -1.1f, 1.05f);
    std::vector<float> r(N + 9u, sentinel()), g(N + 9u, sentinel());
    std::vector<float> dummy(8u, sentinel());
    run_ref_kpar16_g128(W, x, r, N, K, shift);
    const std::vector<const std::vector<uint8_t>*> w3 = {&W, &W, &W, &W, &W};
    const std::vector<std::vector<float>*> y3 = {&g, &dummy, &dummy, &dummy, &dummy};
    const std::vector<uint32_t> n3 = {N, 0u, 0u, 0u, 0u};
    run_new_multi_g128(w3, n3, x, y3, K, shift, 0x01u);
    assert_outputs_valid_and_equal(r, g, N);
    for (float v : dummy) ASSERT_TRUE(is_sentinel(v));
  }

  // Mixed mode_mask 0x0A (slots 1/3 mode 1, slots 0/2/4 mode 0), K = 512, gs = 128.
  {
    const uint32_t K = 512u, shift = 2u;
    const uint32_t Ns_arr[5] = {37u, 16u, 21u, 8u, 33u};
    const uint32_t mode_mask = 0x0Au;
    const std::vector<float> x = rnd(K, 202740u, -1.3f, 1.3f);
    std::vector<uint8_t> Wps[5];
    std::vector<float> y_refs[5];
    std::vector<float> y_new[5];
    for (uint32_t i = 0u; i < 5u; ++i) {
      Wps[i] = pack_w4_gs(Ns_arr[i], K, 202741u + i, 128u);
      const size_t cap = static_cast<size_t>(Ns_arr[i]) + 11u;
      y_refs[i].assign(cap, sentinel());
      y_new[i].assign(cap, sentinel());
      if ((mode_mask >> i) & 1u) {
        run_ref_kpar16_g128(Wps[i], x, y_refs[i], Ns_arr[i], K, shift);
      } else {
        run_ref_v2_g128(Wps[i], x, y_refs[i], Ns_arr[i], K, shift);
      }
    }
    std::vector<const std::vector<uint8_t>*> w_ptrs;
    std::vector<std::vector<float>*> y_ptrs;
    std::vector<uint32_t> Ns;
    for (uint32_t i = 0u; i < 5u; ++i) {
      w_ptrs.push_back(&Wps[i]);
      y_ptrs.push_back(&y_new[i]);
      Ns.push_back(Ns_arr[i]);
    }
    run_new_multi_g128(w_ptrs, Ns, x, y_ptrs, K, shift, mode_mask);
    for (uint32_t i = 0u; i < 5u; ++i) {
      bool any_nonzero = false;
      for (uint32_t r = 0u; r < Ns_arr[i]; ++r) {
        ASSERT_TRUE(std::isfinite(y_refs[i][r]));
        if (y_refs[i][r] != 0.0f) any_nonzero = true;
      }
      ASSERT_TRUE(any_nonzero);
      assert_outputs_valid_and_equal(y_refs[i], y_new[i], Ns_arr[i]);
    }
  }

  // gs = 64 (gs_shift = 1) parity through the same dedicated _g128 multi entry.
  {
    const uint32_t K = 512u, shift = 1u, N = 24u;
    const std::vector<uint8_t> W = pack_w4_gs(N, K, 202750u, 64u);
    const std::vector<float> x = rnd(K, 202751u, -1.2f, 1.2f);
    std::vector<float> r(N + 6u, sentinel()), g(N + 6u, sentinel());
    std::vector<float> dummy(8u, sentinel());
    run_ref_kpar16_g128(W, x, r, N, K, shift);
    const std::vector<const std::vector<uint8_t>*> w4 = {&W, &W, &W, &W, &W};
    const std::vector<std::vector<float>*> y4 = {&g, &dummy, &dummy, &dummy, &dummy};
    const std::vector<uint32_t> n4 = {N, 0u, 0u, 0u, 0u};
    run_new_multi_g128(w4, n4, x, y4, K, shift, 0x01u);
    assert_outputs_valid_and_equal(r, g, N);
    for (float v : dummy) ASSERT_TRUE(is_sentinel(v));
  }
}

ARCJET_TEST(t16_draft_embed_eh_w8_matches_dequant_and_eh_ref) {
  // Fused draft W8 embedding lookup + EH RMSNorm/concat must be bit-identical to the extracted
  // production W8 reference dequant (dequant_elem_any used by embed_lookup_any) followed by
  // mtp_eh_fuse_concat_kernel, for g32 and g64/g128 entries, valid and out-of-range tokens,
  // partial rows, non-multiple-of-32 K, and partial scale groups.
  struct Shape {
    uint32_t N, K, HC;
    uint16_t gs;
  };
  const Shape shapes[] = {
      {37, 64, 4, 32},   {37, 100, 4, 32},  {256, 128, 2, 32}, {33, 2048, 4, 32},
      {37, 256, 4, 128}, {37, 200, 4, 128}, {33, 512, 4, 128}, {65, 256, 2, 64},
  };
  const float eps = 1e-6f;
  uint32_t seed = 202660u;
  for (const auto& s : shapes) {
    const std::vector<uint8_t> Wp = pack_w8_gs(s.N, s.K, seed++, s.gs);
    const std::vector<float> h = rnd(static_cast<size_t>(s.HC) * s.K, seed++, -1.5f, 1.5f);
    const std::vector<float> w_e = rnd(s.K, seed++, 0.5f, 1.5f);
    const std::vector<float> w_h = rnd(static_cast<size_t>(s.HC) * s.K, seed++, 0.5f, 1.5f);
    const size_t out_elems = static_cast<size_t>(s.HC) * 2u * s.K;
    const uint32_t tokens[] = {0u, 13u, s.N - 1u, s.N, s.N + 7u};
    for (uint32_t tok : tokens) {
      std::vector<float> out_ref(out_elems, sentinel());
      std::vector<float> out_new(out_elems, sentinel());
      run_embed_ref_eh(Wp, s.N, s.K, s.gs, tok, h, w_e, w_h, s.HC, eps, out_ref);
      run_embed_fused_w8(Wp, s.N, s.K, s.gs, tok, h, w_e, w_h, s.HC, eps, out_new);
      bool any_nonzero = false;
      for (size_t i = 0u; i < out_elems; ++i) {
        ASSERT_TRUE(std::isfinite(out_ref[i]));
        ASSERT_TRUE(std::isfinite(out_new[i]));
        if (out_ref[i] != 0.0f) any_nonzero = true;
      }
      ASSERT_TRUE(any_nonzero);
      ASSERT_EQ(std::memcmp(out_ref.data(), out_new.data(), out_elems * sizeof(float)), 0);
    }
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
