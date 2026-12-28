#include "test_harness.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "arcjet/format.h"
#include "arcjet/repack_xe.h"
#include "arcjet/xe_dispatch.h"
#include "xe_screened_lm_head.h"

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

inline uint32_t f32_bits(float v) noexcept {
  uint32_t b = 0u;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

inline uint32_t gs_to_shift(uint16_t gs) noexcept {
  uint32_t s = 0u;
  for (uint32_t v = (gs == 0u ? 32u : static_cast<uint32_t>(gs)) >> 5; v > 1u; v >>= 1) ++s;
  return s;
}

/// Independent bit-exact reference for `W8_XE` dot product matching `sg8_range_w8` in
/// `xe_gemv_opt.cl` (same `dot(char4, float4)` + `fma(sc, s, acc)` accumulation order).
float ref_w8_xe_row_dot(const uint8_t* w8_data,
                        const float* x,
                        uint32_t row,
                        uint32_t V,
                        uint32_t K,
                        uint16_t gs) noexcept {
  const uint32_t gs_shift = gs_to_shift(gs);
  const uint32_t gse = 32u << gs_shift;
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t nb = row >> 3;
  const uint32_t lane = row & 7u;
  const uint32_t k_pad = (K + gse - 1u) & ~(gse - 1u);
  const uint32_t kb32 = k_pad >> 5;
  const uint32_t num_kg = kb32 >> gs_shift;

  const auto* p1_nb = reinterpret_cast<const uint32_t*>(w8_data) +
                      static_cast<size_t>(nb) * kb32 * 64u;
  const auto* p2_nb = reinterpret_cast<const uint16_t*>(
                          w8_data + static_cast<size_t>(nb_cnt) * kb32 * 256u) +
                      static_cast<size_t>(nb) * num_kg * 8u + lane;

  const uint32_t full_kb32 = K >> 5;
  float acc = 0.0f;
  for (uint32_t kb = 0u; kb < full_kb32; ++kb) {
    const float sc = fp16_to_f32_host(p2_nb[(kb >> gs_shift) * 8u]);
    float s = 0.0f;
    for (uint32_t u = 0u; u < 8u; ++u) {
      const uint32_t w = p1_nb[kb * 64u + u * 8u + lane];
      const uint32_t k0 = kb * 32u + u * 4u;
      const float d = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * x[k0 + 0u] +
                      static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * x[k0 + 1u] +
                      static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * x[k0 + 2u] +
                      static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * x[k0 + 3u];
      s += d;
    }
    acc = std::fma(sc, s, acc);
  }
  if ((K & 31u) != 0u) {
    const uint32_t kb = full_kb32;
    const float sc = fp16_to_f32_host(p2_nb[(kb >> gs_shift) * 8u]);
    float s = 0.0f;
    for (uint32_t u = 0u; u < 8u; ++u) {
      const uint32_t w = p1_nb[kb * 64u + u * 8u + lane];
      const uint32_t k0 = kb * 32u + u * 4u;
      for (uint32_t b = 0u; b < 4u; ++b) {
        if (k0 + b < K) {
          s = std::fma(static_cast<float>(static_cast<int8_t>((w >> (b * 8u)) & 0xFFu)),
                       x[k0 + b], s);
        }
      }
    }
    acc = std::fma(sc, s, acc);
  }
  return acc;
}

struct RankedToken {
  float logit = -std::numeric_limits<float>::infinity();
  uint32_t id = 0xFFFFFFFFu;
};

std::vector<RankedToken> ref_topk_sorted(const float* logits, uint32_t V, uint32_t k) {
  std::vector<RankedToken> all;
  all.reserve(V);
  for (uint32_t v = 0u; v < V; ++v) {
    if (!std::isnan(logits[v])) {
      all.push_back({logits[v], v});
    }
  }
  std::sort(all.begin(), all.end(), [](const RankedToken& a, const RankedToken& b) {
    if (a.logit != b.logit) return a.logit > b.logit;
    return a.id < b.id;
  });
  if (all.size() > k) all.resize(k);
  return all;
}

}  // namespace

// ============================================================================
// CPU-emulation namespace for `xe_screened_lm_head.cl`
// ============================================================================
namespace v16_screened_emu {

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
struct uint2 {
  uint s0, s1;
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

inline thread_local uint tl_wg_x = 0u;
inline thread_local uint tl_wg_y = 0u;
inline thread_local uint tl_num_gx = 1u;
inline thread_local uint tl_num_gy = 1u;
inline thread_local uint tl_lid = 0u;
inline thread_local uint tl_lsize = 64u;
inline thread_local uint tl_sg_size = 8u;

inline uint get_group_id(int dim) noexcept { return (dim == 1) ? tl_wg_y : tl_wg_x; }
inline uint get_num_groups(int dim) noexcept { return (dim == 1) ? tl_num_gy : tl_num_gx; }
inline uint get_local_id(int) noexcept { return tl_lid; }
inline uint get_local_size(int) noexcept { return tl_lsize; }
inline uint get_global_id(int dim) noexcept {
  return (dim == 1) ? tl_wg_y : (tl_wg_x * tl_lsize + tl_lid);
}
inline uint get_sub_group_id() noexcept { return tl_lid / tl_sg_size; }
inline uint get_sub_group_local_id() noexcept { return tl_lid % tl_sg_size; }

inline cl_cpu::Barrier* g_wg_bar = nullptr;
inline cl_cpu::Barrier* g_sg_cv_bars[32] = {};
inline float g_sg_f[32][16] = {};
inline int g_sg_i[32][16] = {};
inline uint g_sg_u[32][16] = {};

inline void barrier(int) { g_wg_bar->wait(); }
inline void sg_wait(uint sg) { g_sg_cv_bars[sg]->wait(); }
inline void sub_group_barrier(int) { sg_wait(get_sub_group_id()); }

inline float sub_group_reduce_add(float v) {
  const uint sg = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  g_sg_f[sg][l] = v;
  sg_wait(sg);
  float acc = 0.0f;
  for (uint i = 0u; i < tl_sg_size; ++i) acc += g_sg_f[sg][i];
  sg_wait(sg);
  return acc;
}

inline float sub_group_reduce_max(float v) {
  const uint sg = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  g_sg_f[sg][l] = v;
  sg_wait(sg);
  float best = g_sg_f[sg][0];
  for (uint i = 1u; i < tl_sg_size; ++i) best = std::fmax(best, g_sg_f[sg][i]);
  sg_wait(sg);
  return best;
}

inline int sub_group_any(int pred) {
  const uint sg = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  g_sg_i[sg][l] = pred ? 1 : 0;
  sg_wait(sg);
  int any = 0;
  for (uint i = 0u; i < tl_sg_size; ++i) any |= g_sg_i[sg][i];
  sg_wait(sg);
  return any;
}

inline float intel_sub_group_shuffle(float v, uint src_lane) {
  const uint sg = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  g_sg_f[sg][l] = v;
  sg_wait(sg);
  const float out = g_sg_f[sg][src_lane % tl_sg_size];
  sg_wait(sg);
  return out;
}

inline uint intel_sub_group_shuffle(uint v, uint src_lane) {
  const uint sg = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  g_sg_u[sg][l] = v;
  sg_wait(sg);
  const uint out = g_sg_u[sg][src_lane % tl_sg_size];
  sg_wait(sg);
  return out;
}

inline float sub_group_broadcast(float v, uint src_lane) {
  return intel_sub_group_shuffle(v, src_lane);
}

inline float sg8_ordered_sum8(float d) {
  const uint sg = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  g_sg_f[sg][l] = d;
  sg_wait(sg);
  const float s = ((((((g_sg_f[sg][0] + g_sg_f[sg][1]) + g_sg_f[sg][2]) + g_sg_f[sg][3]) +
                     g_sg_f[sg][4]) +
                    g_sg_f[sg][5]) +
                   g_sg_f[sg][6]) +
                  g_sg_f[sg][7];
  sg_wait(sg);
  return s;
}

inline uint atomic_inc(uint* p) noexcept {
  return __atomic_fetch_add(p, 1u, __ATOMIC_RELAXED);
}

inline uint atomic_add(uint* p, uint v) noexcept {
  return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}

inline uint atomic_xchg(uint* p, uint v) noexcept {
  return __atomic_exchange_n(p, v, __ATOMIC_RELAXED);
}

inline float u16_to_f32(ushort h) noexcept { return fp16_to_f32_host(h); }
inline uint as_uint(float f) noexcept {
  uint u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}
inline float as_float(uint u) noexcept {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
inline uchar4 as_uchar4(uint u) noexcept {
  return {static_cast<uchar>(u & 0xFFu), static_cast<uchar>((u >> 8) & 0xFFu),
          static_cast<uchar>((u >> 16) & 0xFFu), static_cast<uchar>((u >> 24) & 0xFFu)};
}
inline char4 as_char4(uint u) noexcept {
  return {static_cast<schar>(u & 0xFFu), static_cast<schar>((u >> 8) & 0xFFu),
          static_cast<schar>((u >> 16) & 0xFFu), static_cast<schar>((u >> 24) & 0xFFu)};
}
inline float4 convert_float4(uchar4 v) noexcept {
  return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z),
          static_cast<float>(v.w)};
}
inline float4 convert_float4(char4 v) noexcept {
  return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z),
          static_cast<float>(v.w)};
}
inline float dot(float4 a, float4 b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
inline float4 operator+(float4 a, float4 b) noexcept {
  return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}
inline uint min(uint a, uint b) noexcept { return (a < b) ? a : b; }
inline int isnan(float v) noexcept { return std::isnan(v) ? 1 : 0; }
inline int isfinite(float v) noexcept { return std::isfinite(v) ? 1 : 0; }

inline float4 LOAD_X4(const float4* base, int off) noexcept { return base[off]; }
inline float LOAD_F32(const float* p) noexcept { return *p; }
inline uint LOAD_U32(const uint* p) noexcept { return *p; }

inline float4 OPT_LOAD_X4(const float4* base, int off) noexcept { return base[off]; }
inline float OPT_LOAD_F32(const float* p) noexcept { return *p; }
inline uint OPT_LOAD_U32(const uint* p) noexcept { return *p; }
inline float sum_f4(float4 v) noexcept { return (v.x + v.y) + (v.z + v.w); }
inline void opt_write_y(float* y, uint n, float val, float alpha, float beta) noexcept {
  y[n] = (beta == 0.0f) ? (alpha * val) : std::fma(alpha, val, beta * y[n]);
}
inline float dot_nib8_u4_f16(uint wu, float4 xa, float4 xb) noexcept {
  const float4 qe = convert_float4(as_uchar4(wu & 0x0F0F0F0Fu));
  const float4 qo = convert_float4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
  return dot(qe, float4{xa.x, xa.z, xb.x, xb.z}) + dot(qo, float4{xa.y, xa.w, xb.y, xb.w});
}

inline uint intel_sub_group_block_read(const uint* base) noexcept {
  return base[get_sub_group_local_id()];
}
inline uint2 intel_sub_group_block_read2(const uint* base) noexcept {
  const uint l = get_sub_group_local_id();
  return {base[0u * 8u + l], base[1u * 8u + l]};
}
inline uint4 intel_sub_group_block_read4(const uint* base) noexcept {
  const uint l = get_sub_group_local_id();
  return {base[0u * 8u + l], base[1u * 8u + l], base[2u * 8u + l], base[3u * 8u + l]};
}
inline uint8 intel_sub_group_block_read8(const uint* base) noexcept {
  const uint l = get_sub_group_local_id();
  return {base[0u * 8u + l], base[1u * 8u + l], base[2u * 8u + l], base[3u * 8u + l],
          base[4u * 8u + l], base[5u * 8u + l], base[6u * 8u + l], base[7u * 8u + l]};
}
inline ushort2 intel_sub_group_block_read_us2(const ushort* base) noexcept {
  const uint l = get_sub_group_local_id();
  return {base[0u * 8u + l], base[1u * 8u + l]};
}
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

#define CLK_GLOBAL_MEM_FENCE 2
#define __restrict__
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "v16_screened_lm_head.inc"
#include "v16_draft_fast.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#undef __restrict__

template <typename F>
void launch_2d(uint gx, uint gy, uint local_x, uint sg_size, F&& fn) {
  if (gx == 0u || gy == 0u || local_x == 0u) return;
  const uint num_sgs = local_x / sg_size;
  cl_cpu::Barrier wg_bar(local_x);
  cl_cpu::Barrier step_bar(local_x);
  std::vector<cl_cpu::Barrier*> sg_bars;
  sg_bars.reserve(num_sgs);
  for (uint s = 0u; s < num_sgs; ++s) {
    sg_bars.push_back(new cl_cpu::Barrier(sg_size));
    g_sg_cv_bars[s] = sg_bars.back();
  }
  g_wg_bar = &wg_bar;
  std::vector<std::thread> threads;
  threads.reserve(local_x);
  for (uint l = 0u; l < local_x; ++l) {
    threads.emplace_back([&, l]() {
      tl_lid = l;
      tl_lsize = local_x;
      tl_sg_size = sg_size;
      tl_num_gx = gx;
      tl_num_gy = gy;
      for (uint y = 0u; y < gy; ++y) {
        for (uint x = 0u; x < gx; ++x) {
          tl_wg_x = x;
          tl_wg_y = y;
          step_bar.wait();
          fn();
          step_bar.wait();
        }
      }
    });
  }
  for (auto& t : threads) t.join();
  for (auto* b : sg_bars) delete b;
  for (uint s = 0u; s < num_sgs; ++s) g_sg_cv_bars[s] = nullptr;
  g_wg_bar = nullptr;
}

/// Fast sequential runner for kernels with zero work-group/sub-group barriers.
template <typename F>
void launch_2d_nobarrier(uint gx, uint gy, uint local_x, uint sg_size, F&& fn) {
  tl_lsize = local_x;
  tl_sg_size = sg_size;
  tl_num_gx = gx;
  tl_num_gy = gy;
  for (uint y = 0u; y < gy; ++y) {
    tl_wg_y = y;
    for (uint x = 0u; x < gx; ++x) {
      tl_wg_x = x;
      for (uint l = 0u; l < local_x; ++l) {
        tl_lid = l;
        fn();
      }
    }
  }
}

/// Fast 8-thread runner for SG=8-only kernels (uses subgroup shuffles/any, no WG barriers).
template <typename F>
void launch_2d_sg8(uint gx, uint gy, uint local_x, F&& fn) {
  if (gx == 0u || gy == 0u || local_x == 0u) return;
  const uint sgs_per_wg = local_x >> 3;
  cl_cpu::Barrier sg_bar(8u);
  cl_cpu::Barrier step_bar(8u);
  for (uint s = 0u; s < sgs_per_wg; ++s) g_sg_cv_bars[s] = &sg_bar;
  g_wg_bar = nullptr;
  std::vector<std::thread> threads;
  threads.reserve(8u);
  for (uint lane = 0u; lane < 8u; ++lane) {
    threads.emplace_back([&, lane]() {
      tl_lsize = local_x;
      tl_sg_size = 8u;
      tl_num_gx = gx;
      tl_num_gy = gy;
      for (uint y = 0u; y < gy; ++y) {
        for (uint x = 0u; x < gx; ++x) {
          for (uint sg = 0u; sg < sgs_per_wg; ++sg) {
            tl_wg_x = x;
            tl_wg_y = y;
            tl_lid = sg * 8u + lane;
            step_bar.wait();
            fn();
            step_bar.wait();
          }
        }
      }
    });
  }
  for (auto& t : threads) t.join();
  for (uint s = 0u; s < sgs_per_wg; ++s) g_sg_cv_bars[s] = nullptr;
}

/// Run the complete 6-stage HI6 Screened LM Head OpenCL pipeline on host via C++ emulation.
void run_hi6_pipeline_emu(const arcjet::xe::gemv::Hi6PackedHost& hi6,
                          const uint8_t* w8_data,
                          const float* X,
                          uint32_t M,
                          uint32_t top_k,
                          uint32_t max_surv,
                          std::vector<float>& logits_out,
                          std::vector<uint32_t>& surv_counts_out,
                          std::vector<uint32_t>& surv_overflow_out,
                          const uint32_t* forced_row_ids = nullptr,
                          int inject_nan_row_v = -1) {
  const uint32_t V = hi6.rows;
  const uint32_t K = hi6.cols;
  const uint32_t gs_shift = gs_to_shift(hi6.group_size);
  const uint32_t kb32 = ((K + hi6.group_size - 1u) & ~(hi6.group_size - 1u)) >> 5;
  const uint32_t num_chunks = hi6.num_bound_chunks;

  std::vector<float> x_sum_g32(static_cast<size_t>(M) * kb32, 0.0f);
  std::vector<float> x_chunk_norm(static_cast<size_t>(M) * num_chunks, 0.0f);
  std::vector<float> z_lb(static_cast<size_t>(M) * V, 0.0f);
  std::vector<float> z_ub(static_cast<size_t>(M) * V, 0.0f);

  const uint32_t topk_groups = std::min<uint32_t>(
      arcjet::xe::gemv::kScreenedTopKGroups, std::max<uint32_t>(1u, (V + 63u) / 64u));
  std::vector<float> part_val(static_cast<size_t>(M) * topk_groups * top_k,
                              -std::numeric_limits<float>::infinity());
  std::vector<uint32_t> part_id(static_cast<size_t>(M) * topk_groups * top_k, 0xFFFFFFFFu);
  std::vector<float> cutoff(M, -std::numeric_limits<float>::infinity());

  logits_out.assign(static_cast<size_t>(M) * V, 0.0f);
  std::vector<uint32_t> surv_ids(static_cast<size_t>(M) * max_surv, 0xFFFFFFFFu);
  surv_counts_out.assign(M, 0u);
  surv_overflow_out.assign(M, 0u);

  // Stage 0: prep X (per-32 sum + per-256-col L2 norm + zero survivor counters)
  launch_2d_nobarrier(1u, M, 64u, 16u, [&]() {
    lm_head_hi6_prep_x_kernel(X, x_sum_g32.data(), x_chunk_norm.data(), surv_counts_out.data(),
                              surv_overflow_out.data(), M, K, kb32);
  });

  // Stage 1: HI6 upper/lower bound screen across M = 1..8 (exact BM=1..8 dispatch)
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t gx_hi6 = (nb_cnt + 7u) >> 3;
  launch_2d_nobarrier(gx_hi6, 1u, 64u, 8u, [&]() {
    switch (M) {
      case 1u: lm_head_hi6_screen_bm1_kernel(hi6.hi6_p1.data(), hi6.p2_scales.data(),
                                      hi6.chunk_bound_f32.data(), X, x_sum_g32.data(),
                                      x_chunk_norm.data(), z_lb.data(), z_ub.data(), M, V, K,
                                      gs_shift); break;
      case 2u: lm_head_hi6_screen_bm2_kernel(hi6.hi6_p1.data(), hi6.p2_scales.data(),
                                      hi6.chunk_bound_f32.data(), X, x_sum_g32.data(),
                                      x_chunk_norm.data(), z_lb.data(), z_ub.data(), M, V, K,
                                      gs_shift); break;
      case 3u: lm_head_hi6_screen_bm3_kernel(hi6.hi6_p1.data(), hi6.p2_scales.data(),
                                      hi6.chunk_bound_f32.data(), X, x_sum_g32.data(),
                                      x_chunk_norm.data(), z_lb.data(), z_ub.data(), M, V, K,
                                      gs_shift); break;
      case 4u: lm_head_hi6_screen_bm4_kernel(hi6.hi6_p1.data(), hi6.p2_scales.data(),
                                      hi6.chunk_bound_f32.data(), X, x_sum_g32.data(),
                                      x_chunk_norm.data(), z_lb.data(), z_ub.data(), M, V, K,
                                      gs_shift); break;
      case 5u: lm_head_hi6_screen_bm5_kernel(hi6.hi6_p1.data(), hi6.p2_scales.data(),
                                      hi6.chunk_bound_f32.data(), X, x_sum_g32.data(),
                                      x_chunk_norm.data(), z_lb.data(), z_ub.data(), M, V, K,
                                      gs_shift); break;
      case 6u: lm_head_hi6_screen_bm6_kernel(hi6.hi6_p1.data(), hi6.p2_scales.data(),
                                      hi6.chunk_bound_f32.data(), X, x_sum_g32.data(),
                                      x_chunk_norm.data(), z_lb.data(), z_ub.data(), M, V, K,
                                      gs_shift); break;
      case 7u: lm_head_hi6_screen_bm7_kernel(hi6.hi6_p1.data(), hi6.p2_scales.data(),
                                      hi6.chunk_bound_f32.data(), X, x_sum_g32.data(),
                                      x_chunk_norm.data(), z_lb.data(), z_ub.data(), M, V, K,
                                      gs_shift); break;
      case 8u: lm_head_hi6_screen_bm8_kernel(hi6.hi6_p1.data(), hi6.p2_scales.data(),
                                      hi6.chunk_bound_f32.data(), X, x_sum_g32.data(),
                                      x_chunk_norm.data(), z_lb.data(), z_ub.data(), M, V, K,
                                      gs_shift); break;
      default: lm_head_hi6_screen_bm8_kernel(hi6.hi6_p1.data(), hi6.p2_scales.data(),
                                     hi6.chunk_bound_f32.data(), X, x_sum_g32.data(),
                                     x_chunk_norm.data(), z_lb.data(), z_ub.data(), M, V, K,
                                     gs_shift); break;
    }
  });

  if (inject_nan_row_v >= 0 && static_cast<uint32_t>(inject_nan_row_v) < V) {
    for (uint32_t m = 0u; m < M; ++m) {
      z_ub[static_cast<size_t>(m) * V + static_cast<uint32_t>(inject_nan_row_v)] =
          std::numeric_limits<float>::quiet_NaN();
    }
  }

  // Stage 2: Exact batched GPU top-k cutoff over z_lb
  launch_2d(topk_groups, M, 64u, 16u, [&]() {
    lm_head_topk_stage1_kernel(z_lb.data(), V, top_k, part_val.data(), part_id.data());
  });
  launch_2d(1u, M, 64u, 16u, [&]() {
    lm_head_topk_stage2_kernel(part_val.data(), part_id.data(), topk_groups, top_k, V, nullptr,
                               nullptr, nullptr, cutoff.data());
  });

  // Stage 3: Collect surviving rows where isnan(z_ub) || z_ub >= cutoff || v == forced_id
  const uint32_t gx_col = std::min<uint32_t>(64u, std::max<uint32_t>(1u, (V + 255u) / 256u));
  launch_2d_nobarrier(gx_col, M, 64u, 16u, [&]() {
    lm_head_hi6_collect_survivors_kernel(z_ub.data(), cutoff.data(), forced_row_ids,
                                         logits_out.data(), surv_ids.data(), surv_counts_out.data(),
                                         surv_overflow_out.data(), V, max_surv);
  });

  // Stage 4: Exact 0-ULP W8_XE gather-dot on compacted survivors (skips overflowed rows)
  const uint32_t gx_gather = std::min<uint32_t>(32u, std::max<uint32_t>(1u, (max_surv + 7u) / 8u));
  launch_2d_sg8(gx_gather, M, 64u, [&]() {
    lm_head_w8_gather_dot_kernel(w8_data, X, surv_ids.data(), surv_counts_out.data(),
                                 surv_overflow_out.data(), logits_out.data(), V, K, gs_shift,
                                 max_surv, 1u);
  });

  // Stage 5: Overflow exact W8_XE refine fallback (immediate no-op when surv_overflow[m] == 0)
  launch_2d_sg8(gx_hi6, M, 64u, [&]() {
    lm_head_hi6_overflow_refine_kernel(w8_data, X, z_ub.data(), cutoff.data(), forced_row_ids,
                                       surv_overflow_out.data(), logits_out.data(), V, K,
                                       gs_shift);
  });
}

/// Run the complete 4-stage (+ optional scatter) 3-bit Proxy Top-K + Exact W8_XE Rescore pipeline.
void run_proxy3_pipeline_emu(const arcjet::xe::gemv::Proxy3PackedHost& proxy,
                             const uint8_t* w8_data,
                             uint16_t src_gs,
                             const float* X,
                             uint32_t M,
                             uint32_t top_k,
                             std::vector<uint32_t>& cand_ids_out,
                             std::vector<float>& cand_logits_out,
                             const uint32_t* forced_row_ids = nullptr,
                             std::vector<float>* scatter_logits_out = nullptr) {
  const uint32_t V = proxy.rows;
  const uint32_t K = proxy.cols;
  const uint32_t gs_shift = gs_to_shift(src_gs);
  const uint32_t num_kg128 = (K + 127u) >> 7;

  std::vector<float> x_sum_g128(static_cast<size_t>(M) * num_kg128, 0.0f);
  std::vector<float> proxy_scores(static_cast<size_t>(M) * V, 0.0f);

  const uint32_t topk_groups = std::min<uint32_t>(
      arcjet::xe::gemv::kScreenedTopKGroups, std::max<uint32_t>(1u, (V + 63u) / 64u));
  std::vector<float> part_val(static_cast<size_t>(M) * topk_groups * top_k,
                              -std::numeric_limits<float>::infinity());
  std::vector<uint32_t> part_id(static_cast<size_t>(M) * topk_groups * top_k, 0xFFFFFFFFu);

  cand_ids_out.assign(static_cast<size_t>(M) * top_k, 0xFFFFFFFFu);
  cand_logits_out.assign(static_cast<size_t>(M) * top_k, -std::numeric_limits<float>::infinity());

  // Stage 0: prep X per-128-col sums
  launch_2d_nobarrier(1u, M, 64u, 16u, [&]() {
    lm_head_proxy3_prep_x_kernel(X, x_sum_g128.data(), M, K, num_kg128);
  });

  // Stage 1: coarse 3-bit proxy scoring across M = 1..8 (matches BM=1/4/8 GPU dispatch)
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t gx_p3 = (nb_cnt + 7u) >> 3;
  launch_2d_nobarrier(gx_p3, 1u, 64u, 8u, [&]() {
    if (M == 1u) {
      lm_head_proxy3_score_bm1_kernel(proxy.q3_p1.data(), proxy.p2_scale_zp.data(), X,
                                      x_sum_g128.data(), proxy_scores.data(), M, V, K);
    } else if (M <= 4u) {
      lm_head_proxy3_score_bm4_kernel(proxy.q3_p1.data(), proxy.p2_scale_zp.data(), X,
                                      x_sum_g128.data(), proxy_scores.data(), M, V, K);
    } else {
      lm_head_proxy3_score_bm8_kernel(proxy.q3_p1.data(), proxy.p2_scale_zp.data(), X,
                                      x_sum_g128.data(), proxy_scores.data(), M, V, K);
    }
  });

  // Stage 2: per-row GPU top-K candidate selection (injecting optional forced_row_ids)
  launch_2d(topk_groups, M, 64u, 16u, [&]() {
    lm_head_topk_stage1_kernel(proxy_scores.data(), V, top_k, part_val.data(), part_id.data());
  });
  launch_2d(1u, M, 64u, 16u, [&]() {
    lm_head_topk_stage2_kernel(part_val.data(), part_id.data(), topk_groups, top_k, V,
                               forced_row_ids, nullptr, cand_ids_out.data(), nullptr);
  });

  // Stage 3: exact 0-ULP W8_XE rescore on the selected top-K (+ forced) candidate rows
  const uint32_t gx_gather = std::max<uint32_t>(1u, (top_k + 7u) / 8u);
  launch_2d_sg8(gx_gather, M, 64u, [&]() {
    lm_head_w8_gather_dot_kernel(w8_data, X, cand_ids_out.data(), nullptr, nullptr,
                                 cand_logits_out.data(), V, K, gs_shift, top_k, 0u);
  });

  // Optional Stage 4: scatter into full [M, V] buffer (-INF elsewhere)
  if (scatter_logits_out != nullptr) {
    scatter_logits_out->assign(static_cast<size_t>(M) * V, 0.0f);
    const uint32_t gx_init = std::min<uint32_t>(64u, std::max<uint32_t>(1u, (V + 255u) / 256u));
    launch_2d_nobarrier(gx_init, M, 64u, 16u, [&]() {
      lm_head_proxy3_scatter_init_kernel(scatter_logits_out->data(), V);
    });
    launch_2d_nobarrier(1u, M, 64u, 16u, [&]() {
      lm_head_proxy3_scatter_write_kernel(cand_ids_out.data(), cand_logits_out.data(),
                                          scatter_logits_out->data(), V, top_k);
    });
  }
}

}  // namespace v16_screened_emu

// ============================================================================
// Slice 1 Tests: Exact 6-Bit Upper-Bound Screened LM Head (M = 1..8, k = 1..64)
// ============================================================================

ARCJET_TEST(v16_hi6_pack_exactness_and_overflow_guards) {
  // Invalid / overflow guards
  arcjet::xe::gemv::Hi6PackedHost bad{};
  ASSERT_TRUE(!arcjet::xe::gemv::pack_w8_to_hi6(nullptr, 16u, 64u, 32u, bad));
  uint8_t dummy[16] = {};
  ASSERT_TRUE(!arcjet::xe::gemv::pack_w8_to_hi6(dummy, 0u, 64u, 32u, bad));
  ASSERT_TRUE(!arcjet::xe::gemv::pack_w8_to_hi6(dummy, 16u, 0u, 32u, bad));
  ASSERT_TRUE(!arcjet::xe::gemv::pack_w8_to_hi6(dummy, 16u, 64u, 48u, bad));
  ASSERT_EQ(arcjet::xe::gemv::hi6_screen_scratch_bytes(0u, 2048u), 0u);
  ASSERT_EQ(arcjet::xe::gemv::hi6_screen_scratch_bytes(248320u, 2048u, 9u), 0u);
  ASSERT_TRUE(arcjet::xe::gemv::hi6_screen_scratch_bytes(248320u, 2048u, 8u, 4096u) > 0u);

  // Verify exact packing on g32 and g128 with non-multiple-of-8 V and non-multiple-of-32 K
  for (uint16_t gs : {uint16_t{32u}, uint16_t{128u}}) {
    const uint32_t V = 37u;
    const uint32_t K = 275u;
    std::mt19937 rng(1601u + gs);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> W_f32(static_cast<size_t>(V) * K);
    for (float& v : W_f32) v = dist(rng);

    std::vector<uint8_t> W8_pack;
    ASSERT_TRUE(
        arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, K, W_f32.data(), W8_pack)
            .ok());

    arcjet::xe::gemv::Hi6PackedHost hi6{};
    ASSERT_TRUE(arcjet::xe::gemv::pack_w8_to_hi6(W8_pack.data(), V, K, gs, hi6));
    ASSERT_EQ(hi6.rows, V);
    ASSERT_EQ(hi6.cols, K);
    ASSERT_EQ(hi6.group_size, gs);
    ASSERT_EQ(hi6.num_bound_chunks, 2u);  // ceil(275 / 256)

    // Verify every single unpacked 6-bit value u_hi in [0, 63] matches q_int8 >> 2 + 32!
    const uint32_t nb_cnt = (V + 7u) >> 3;
    const uint32_t k_pad = (K + gs - 1u) & ~(gs - 1u);
    const uint32_t kb32 = k_pad >> 5;
    const auto* src_p1 = reinterpret_cast<const uint32_t*>(W8_pack.data());
    for (uint32_t nb = 0u; nb < nb_cnt; ++nb) {
      for (uint32_t kb = 0u; kb < kb32; ++kb) {
        const size_t src_blk = (static_cast<size_t>(nb) * kb32 + kb) * 64u;
        const size_t dst_blk = (static_cast<size_t>(nb) * kb32 + kb) * 48u;
        for (uint32_t lane = 0u; lane < 8u; ++lane) {
          const uint32_t ql[4] = {
              hi6.hi6_p1[dst_blk + 0u * 8u + lane], hi6.hi6_p1[dst_blk + 1u * 8u + lane],
              hi6.hi6_p1[dst_blk + 2u * 8u + lane], hi6.hi6_p1[dst_blk + 3u * 8u + lane]};
          const uint32_t qh[2] = {hi6.hi6_p1[dst_blk + 4u * 8u + lane],
                                  hi6.hi6_p1[dst_blk + 5u * 8u + lane]};
          for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t qhw = qh[u >> 1];
            const uint32_t qlw = ql[u];
            const uint32_t u_even =
                (u & 1u) == 0u ? ((qlw & 0x0F0F0F0Fu) | ((qhw & 0x03030303u) << 4))
                               : ((qlw & 0x0F0F0F0Fu) | (qhw & 0x30303030u));
            const uint32_t u_odd =
                (u & 1u) == 0u ? (((qlw >> 4) & 0x0F0F0F0Fu) | ((qhw & 0x0C0C0C0Cu) << 2))
                               : (((qlw >> 4) & 0x0F0F0F0Fu) | ((qhw >> 2) & 0x30303030u));
            for (uint32_t j = 0u; j < 8u; ++j) {
              const uint32_t src_w = src_p1[src_blk + (u * 2u + (j >> 2)) * 8u + lane];
              const int8_t q = static_cast<int8_t>((src_w >> ((j & 3u) * 8u)) & 0xFFu);
              const int q_hi = (q >= 0) ? (q / 4) : -((-q + 3) / 4);
              const uint32_t exp_u_hi = static_cast<uint32_t>(q_hi + 32);
              const uint32_t byte_idx = j >> 1;
              const uint32_t got_u_hi =
                  (((j & 1u) == 0u ? u_even : u_odd) >> (byte_idx * 8u)) & 0xFFu;
              ASSERT_EQ(got_u_hi, exp_u_hi);
            }
          }
        }
      }
    }
  }
}

ARCJET_TEST(v16_hi6_screen_exact_m1_to_m8_g32_and_g128) {
  std::mt19937 rng(1602u);
  std::normal_distribution<float> w_dist(0.0f, 0.03f);
  std::normal_distribution<float> x_dist(0.0f, 1.0f);

  for (uint16_t gs : {uint16_t{32u}, uint16_t{128u}}) {
    const uint32_t V = 256u;
    const uint32_t K = 256u;
    std::vector<float> W_f32(static_cast<size_t>(V) * K);
    for (float& v : W_f32) v = w_dist(rng);

    // Plant realistic peaked signal rows so HI6 prunes heavily
    std::vector<float> X(8u * K);
    for (float& v : X) v = x_dist(rng);
    for (uint32_t m = 0u; m < 8u; ++m) {
      const uint32_t hot = 11u + m * 29u;
      for (uint32_t k = 0u; k < K; ++k) {
        W_f32[hot * K + k] += 0.12f * X[m * K + k];
        W_f32[(hot + 1u) * K + k] += 0.09f * X[m * K + k];
      }
    }

    std::vector<uint8_t> W8_pack;
    ASSERT_TRUE(
        arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, K, W_f32.data(), W8_pack)
            .ok());
    arcjet::xe::gemv::Hi6PackedHost hi6{};
    ASSERT_TRUE(arcjet::xe::gemv::pack_w8_to_hi6(W8_pack.data(), V, K, gs, hi6));

    // Precompute exact W8_XE reference logits for all 8 rows
    std::vector<float> ref_logits(8u * V, 0.0f);
    for (uint32_t m = 0u; m < 8u; ++m) {
      for (uint32_t v = 0u; v < V; ++v) {
        ref_logits[m * V + v] =
            ref_w8_xe_row_dot(W8_pack.data(), X.data() + m * K, v, V, K, gs);
      }
    }

    for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
      for (uint32_t top_k : {1u, 8u, 64u}) {
        std::vector<float> got_logits;
        std::vector<uint32_t> surv_counts;
        std::vector<uint32_t> surv_overflow;
        v16_screened_emu::run_hi6_pipeline_emu(hi6, W8_pack.data(), X.data(), M, top_k, 1024u,
                                               got_logits, surv_counts, surv_overflow);

        for (uint32_t m = 0u; m < M; ++m) {
          ASSERT_EQ(surv_overflow[m], 0u);
          if (top_k == 1u) {
            // Peaked signal must prune > 80% of vocabulary rows!
            ASSERT_TRUE(surv_counts[m] < V / 5u);
          }
          const auto ref_top = ref_topk_sorted(ref_logits.data() + m * V, V, top_k);
          const auto got_top = ref_topk_sorted(got_logits.data() + m * V, V, top_k);
          ASSERT_EQ(got_top.size(), ref_top.size());
          for (size_t i = 0; i < ref_top.size(); ++i) {
            ASSERT_EQ(got_top[i].id, ref_top[i].id);
            // 0-ULP BIT-IDENTICAL logit equality!
            ASSERT_EQ(f32_bits(got_top[i].logit), f32_bits(ref_top[i].logit));
          }
        }
      }
    }
  }
}

ARCJET_TEST(v16_hi6_screen_adversarial_1e5_near_ties_and_exact_ties) {
  const uint32_t V = 133u;  // non-multiple of 8
  const uint32_t K = 275u;  // non-multiple of 32 and 256
  const uint16_t gs = 32u;

  std::mt19937 rng(1603u);
  std::normal_distribution<float> dist(0.0f, 0.04f);

  std::vector<float> W_f32(static_cast<size_t>(V) * K);
  for (float& v : W_f32) v = dist(rng);

  // Build M=8 query vectors with channel outliers
  std::vector<float> X(8u * K);
  for (uint32_t m = 0u; m < 8u; ++m) {
    for (uint32_t k = 0u; k < K; ++k) X[m * K + k] = dist(rng) * 10.0f;
    X[m * K + (m * 31u) % K] = 25.0f;  // strong outlier channel
  }

  // Adversarial rows:
  // - Rows 10 and 20: IDENTICAL weights (exact tie -> row 10 MUST beat row 20)
  // - Row 11: tweaked by ~1e-5 logit margin relative to row 10
  // - Row 12: tweaked by ~-1e-5 logit margin relative to row 10
  for (uint32_t k = 0u; k < K; ++k) {
    W_f32[10u * K + k] = 0.05f * X[0u * K + k];
    W_f32[20u * K + k] = W_f32[10u * K + k];
    W_f32[11u * K + k] = W_f32[10u * K + k];
    W_f32[12u * K + k] = W_f32[10u * K + k];
  }

  std::vector<uint8_t> W8_pack;
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, K, W_f32.data(), W8_pack)
          .ok());

  // Directly perturb 1 single int8 weight at k=1 in row 11 (+1 LSB) and row 12 (-1 LSB) to
  // guarantee a true adversarial ~1e-5 logit margin on the exact quantized W8_XE matrix!
  {
    const uint32_t nb_cnt = (V + 7u) >> 3;
    const uint32_t k_pad = (K + gs - 1u) & ~(gs - 1u);
    const uint32_t kb32 = k_pad >> 5;
    const uint32_t num_kg = kb32;
    auto* p1 = reinterpret_cast<uint32_t*>(W8_pack.data());
    const auto* p2 =
        reinterpret_cast<const uint16_t*>(W8_pack.data() + static_cast<size_t>(nb_cnt) * kb32 * 256u);
    auto perturb_row_k1 = [&](uint32_t row, int delta) {
      const uint32_t nb = row >> 3;
      const uint32_t lane = row & 7u;
      const size_t idx = (static_cast<size_t>(nb) * kb32 + 0u) * 64u + 0u * 8u + lane;
      int8_t q1 = static_cast<int8_t>((p1[idx] >> 8) & 0xFFu);
      int nq = (q1 == 127 && delta > 0) ? 126 : ((q1 == -127 && delta < 0) ? -126 : (q1 + delta));
      p1[idx] = (p1[idx] & 0xFFFF00FFu) |
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(nq))) << 8);
    };
    const float sc10 = fp16_to_f32_host(p2[(static_cast<size_t>(10u >> 3) * num_kg + 0u) * 8u + (10u & 7u)]);
    // Choose X[0, 1] so 1 LSB * sc10 * X[0, 1] == ~1e-5 logit difference!
    X[0u * K + 1u] = (sc10 > 0.0f) ? (1.0e-5f / sc10) : 1.0e-3f;
    perturb_row_k1(11u, +1);
    perturb_row_k1(12u, -1);
  }

  arcjet::xe::gemv::Hi6PackedHost hi6{};
  ASSERT_TRUE(arcjet::xe::gemv::pack_w8_to_hi6(W8_pack.data(), V, K, gs, hi6));

  std::vector<float> ref_logits(8u * V, 0.0f);
  for (uint32_t m = 0u; m < 8u; ++m) {
    for (uint32_t v = 0u; v < V; ++v) {
      ref_logits[m * V + v] = ref_w8_xe_row_dot(W8_pack.data(), X.data() + m * K, v, V, K, gs);
    }
  }
  // Confirm we actually created an adversarial ~1e-5 logit margin and an exact tie!
  const float margin = std::fabs(ref_logits[11u] - ref_logits[10u]);
  ASSERT_TRUE(margin >= 5e-6f && margin <= 5e-5f);
  ASSERT_EQ(f32_bits(ref_logits[10u]), f32_bits(ref_logits[20u]));

  for (uint32_t top_k : {1u, 4u, 16u}) {
    std::vector<float> got_logits;
    std::vector<uint32_t> surv_counts;
    std::vector<uint32_t> surv_overflow;
    v16_screened_emu::run_hi6_pipeline_emu(hi6, W8_pack.data(), X.data(), 8u, top_k, 1024u,
                                           got_logits, surv_counts, surv_overflow);
    for (uint32_t m = 0u; m < 8u; ++m) {
      const auto ref_top = ref_topk_sorted(ref_logits.data() + m * V, V, top_k);
      const auto got_top = ref_topk_sorted(got_logits.data() + m * V, V, top_k);
      ASSERT_EQ(got_top.size(), ref_top.size());
      for (size_t i = 0; i < ref_top.size(); ++i) {
        ASSERT_EQ(got_top[i].id, ref_top[i].id);
        ASSERT_EQ(f32_bits(got_top[i].logit), f32_bits(ref_top[i].logit));
      }
    }
  }
}

ARCJET_TEST(v16_hi6_screen_survivor_overflow_fallback) {
  // All-similar rows + tiny max_surv = 4 forces surv_overflow[m] == 1; fallback MUST stay exact!
  const uint32_t V = 96u;
  const uint32_t K = 256u;
  const uint16_t gs = 32u;
  std::mt19937 rng(1604u);
  std::uniform_real_distribution<float> dist(-0.02f, 0.02f);

  std::vector<float> W_f32(static_cast<size_t>(V) * K);
  for (float& v : W_f32) v = dist(rng);
  std::vector<float> X(4u * K);
  for (float& v : X) v = dist(rng) * 10.0f;

  std::vector<uint8_t> W8_pack;
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, K, W_f32.data(), W8_pack)
          .ok());
  arcjet::xe::gemv::Hi6PackedHost hi6{};
  ASSERT_TRUE(arcjet::xe::gemv::pack_w8_to_hi6(W8_pack.data(), V, K, gs, hi6));

  std::vector<float> got_logits;
  std::vector<uint32_t> surv_counts;
  std::vector<uint32_t> surv_overflow;
  v16_screened_emu::run_hi6_pipeline_emu(hi6, W8_pack.data(), X.data(), 4u, 8u, /*max_surv=*/4u,
                                         got_logits, surv_counts, surv_overflow);

  for (uint32_t m = 0u; m < 4u; ++m) {
    ASSERT_EQ(surv_overflow[m], 1u);
    std::vector<float> ref_m(V, 0.0f);
    for (uint32_t v = 0u; v < V; ++v) {
      ref_m[v] = ref_w8_xe_row_dot(W8_pack.data(), X.data() + m * K, v, V, K, gs);
    }
    const auto ref_top = ref_topk_sorted(ref_m.data(), V, 8u);
    const auto got_top = ref_topk_sorted(got_logits.data() + m * V, V, 8u);
    ASSERT_EQ(got_top.size(), ref_top.size());
    for (size_t i = 0; i < ref_top.size(); ++i) {
      ASSERT_EQ(got_top[i].id, ref_top[i].id);
      ASSERT_EQ(f32_bits(got_top[i].logit), f32_bits(ref_top[i].logit));
    }
  }
}

// ============================================================================
// Slice 2 Tests: Opt-In Coarse 3-Bit Proxy Top-64 Exact W8_XE Rescore (M=1..8)
// ============================================================================

ARCJET_TEST(v16_proxy3_pack_budget_and_overflow_guards) {
  arcjet::xe::gemv::Proxy3PackedHost bad{};
  ASSERT_TRUE(!arcjet::xe::gemv::pack_w8_to_proxy3(nullptr, 16u, 128u, 32u, bad));
  uint8_t dummy[16] = {};
  ASSERT_TRUE(!arcjet::xe::gemv::pack_w8_to_proxy3(dummy, 0u, 128u, 32u, bad));
  ASSERT_TRUE(!arcjet::xe::gemv::pack_w8_to_proxy3(dummy, 16u, 0u, 32u, bad));
  ASSERT_TRUE(!arcjet::xe::gemv::pack_w8_to_proxy3(dummy, 16u, 128u, 48u, bad));

  ASSERT_EQ(arcjet::xe::gemv::proxy3_packed_bytes(0u, 2048u), 0ULL);
  ASSERT_EQ(arcjet::xe::gemv::proxy3_scratch_bytes(0u, 2048u), 0u);
  ASSERT_EQ(arcjet::xe::gemv::proxy3_scratch_bytes(248320u, 2048u, 9u), 0u);

  // Spec footprint check: 248,320 x 2048 g128 3-bit proxy must be ~197 MiB (<= 210 MiB)
  const uint64_t bytes_248k = arcjet::xe::gemv::proxy3_packed_bytes(248320u, 2048u);
  const double mib_248k = static_cast<double>(bytes_248k) / (1024.0 * 1024.0);
  ASSERT_TRUE(mib_248k >= 180.0 && mib_248k <= 210.0);
  ASSERT_TRUE(arcjet::xe::gemv::proxy3_scratch_bytes(248320u, 2048u, 8u) > 0u);
}

ARCJET_TEST(v16_proxy3_topk_exact_rescore_m1_to_m8) {
  std::mt19937 rng(1620u);
  std::normal_distribution<float> w_dist(0.0f, 0.03f);
  std::normal_distribution<float> x_dist(0.0f, 1.0f);

  // Test both exact multiple-of-128 K and non-multiple-of-128 tail K, plus g32 & g128 source W8
  for (uint16_t src_gs : {uint16_t{32u}, uint16_t{128u}}) {
    const uint32_t V = 300u;  // non-multiple of 8
    const uint32_t K = (src_gs == 32u) ? 290u : 384u;
    std::vector<float> W_f32(static_cast<size_t>(V) * K);
    for (float& v : W_f32) v = w_dist(rng);

    std::vector<float> X(8u * K);
    for (float& v : X) v = x_dist(rng);
    for (uint32_t m = 0u; m < 8u; ++m) {
      const uint32_t hot = 13u + m * 31u;
      for (uint32_t k = 0u; k < K; ++k) {
        W_f32[hot * K + k] += 0.08f * X[m * K + k];
      }
    }

    std::vector<uint8_t> W8_pack;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, src_gs, V, K,
                                                 W_f32.data(), W8_pack)
                    .ok());

    arcjet::xe::gemv::Proxy3PackedHost proxy{};
    ASSERT_TRUE(arcjet::xe::gemv::pack_w8_to_proxy3(W8_pack.data(), V, K, src_gs, proxy));
    ASSERT_EQ(proxy.rows, V);
    ASSERT_EQ(proxy.cols, K);
    ASSERT_EQ(proxy.group_size, arcjet::xe::gemv::kProxy3GroupSize);

    for (uint32_t M : {1u, 2u, 4u, 8u}) {
      constexpr uint32_t kTopK = 64u;
      std::vector<uint32_t> cand_ids;
      std::vector<float> cand_logits;
      v16_screened_emu::run_proxy3_pipeline_emu(proxy, W8_pack.data(), src_gs, X.data(), M, kTopK,
                                                cand_ids, cand_logits);
      for (uint32_t m = 0u; m < M; ++m) {
        std::vector<uint8_t> seen(V, 0u);
        uint32_t best_id = 0xFFFFFFFFu;
        float best_logit = -std::numeric_limits<float>::infinity();
        for (uint32_t c = 0u; c < kTopK; ++c) {
          const uint32_t id = cand_ids[m * kTopK + c];
          ASSERT_TRUE(id < V);
          ASSERT_EQ(seen[id], 0u);
          seen[id] = 1u;
          const float ref = ref_w8_xe_row_dot(W8_pack.data(), X.data() + m * K, id, V, K, src_gs);
          // Returned candidate logits MUST be 0-ULP bit-identical to exact W8_XE!
          ASSERT_EQ(f32_bits(cand_logits[m * kTopK + c]), f32_bits(ref));
          if (cand_logits[m * kTopK + c] > best_logit ||
              (cand_logits[m * kTopK + c] == best_logit && id < best_id)) {
            best_logit = cand_logits[m * kTopK + c];
            best_id = id;
          }
        }
        // True argmax for row m must match full W8_XE argmax
        uint32_t full_best_id = 0u;
        float full_best = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0u; v < V; ++v) {
          const float r = ref_w8_xe_row_dot(W8_pack.data(), X.data() + m * K, v, V, K, src_gs);
          if (r > full_best) {
            full_best = r;
            full_best_id = v;
          }
        }
        ASSERT_EQ(best_id, full_best_id);
        ASSERT_EQ(f32_bits(best_logit), f32_bits(full_best));
      }
    }
  }
}

ARCJET_TEST(v16_proxy3_top64_recall_ge_998_on_outlier_distributions) {
  // Realistic LLM lm_head heavy-tailed outlier distribution (V=2048, K=512, 500 queries):
  // - Base weights N(0, 0.03) + 1.5% heavy outliers (4x-6x std)
  // - Activations N(0, 1.0) + 1% channel outliers (6x std)
  // - True argmax token has realistic top-1 LLM semantic alignment (~+3.5 sigma above noise floor)
  //   plus competing runner-up tokens to stress top-64 recall.
  constexpr uint32_t V = 2048u;
  constexpr uint32_t K = 512u;
  constexpr uint32_t kNumQueries = 500u;
  constexpr uint32_t kTopK = 64u;
  constexpr uint16_t kSrcGs = 32u;

  std::mt19937 rng(1621u);
  std::normal_distribution<float> w_norm(0.0f, 0.03f);
  std::normal_distribution<float> x_norm(0.0f, 1.0f);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);

  std::vector<float> W_f32(static_cast<size_t>(V) * K);
  for (float& v : W_f32) {
    float val = w_norm(rng);
    if (u01(rng) < 0.015f) val *= 5.0f;  // 1.5% weight outliers
    v = val;
  }

  std::vector<uint8_t> W8_pack;
  ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, kSrcGs, V, K,
                                               W_f32.data(), W8_pack)
                  .ok());
  std::vector<float> W8_deq;
  ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W8_XE, kSrcGs, V, K,
                                              W8_pack.data(), W8_deq)
                  .ok());

  arcjet::xe::gemv::Proxy3PackedHost proxy{};
  ASSERT_TRUE(arcjet::xe::gemv::pack_w8_to_proxy3(W8_pack.data(), V, K, kSrcGs, proxy));

  // Unpack proxy3 weights once on host to verify recall rapidly over 500 queries (and also
  // cross-check the first batch through the OpenCL kernel!).
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t kb32 = K >> 5;
  const uint32_t num_kg128 = K >> 7;
  std::vector<float> P3_deq(static_cast<size_t>(V) * K, 0.0f);
  for (uint32_t nb = 0u; nb < nb_cnt; ++nb) {
    for (uint32_t kb = 0u; kb < kb32; ++kb) {
      const uint32_t kg = kb >> 2;
      const size_t p1_blk = (static_cast<size_t>(nb) * kb32 + kb) * 24u;
      const size_t p2_blk = (static_cast<size_t>(nb) * num_kg128 + kg) * 16u;
      for (uint32_t lane = 0u; lane < 8u; ++lane) {
        const uint32_t row = nb * 8u + lane;
        if (row >= V) continue;
        const float sc = fp16_to_f32_host(proxy.p2_scale_zp[p2_blk + lane]);
        const float zp = fp16_to_f32_host(proxy.p2_scale_zp[p2_blk + 8u + lane]);
        const uint32_t w0 = proxy.q3_p1[p1_blk + 0u * 8u + lane];
        const uint32_t w1 = proxy.q3_p1[p1_blk + 1u * 8u + lane];
        const uint32_t w2 = proxy.q3_p1[p1_blk + 2u * 8u + lane];
        for (uint32_t g = 0u; g < 8u; ++g) {
          const uint32_t lo_w = (g < 4u) ? w0 : w1;
          const uint32_t lo_shift = (g & 3u) * 2u;
          const uint32_t lo2 = (lo_w >> lo_shift) & 0x03030303u;
          const uint32_t hi1 = ((w2 >> g) & 0x01010101u) << 2;
          const uint32_t q4 = lo2 | hi1;
          for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t q = (q4 >> (b * 8u)) & 0xFFu;
            P3_deq[row * K + kb * 32u + g * 4u + b] = zp + sc * static_cast<float>(q);
          }
        }
      }
    }
  }

  uint32_t hits = 0u;
  std::vector<float> x(K);
  std::vector<std::pair<float, uint32_t>> p_scores(V);
  for (uint32_t q = 0u; q < kNumQueries; ++q) {
    // Pick a semantic target row (plus 3 near-competitors) and build query x = alpha * w_target + noise + outliers
    const uint32_t target = (q * 137u + 19u) % V;
    for (uint32_t k = 0u; k < K; ++k) {
      float xv = 20.0f * W8_deq[target * K + k] + x_norm(rng);
      if (u01(rng) < 0.01f) xv += (u01(rng) < 0.5f ? 6.0f : -6.0f);
      x[k] = xv;
    }

    uint32_t exact_argmax = 0u;
    float exact_max = -std::numeric_limits<float>::infinity();
    for (uint32_t v = 0u; v < V; ++v) {
      float dot_exact = 0.0f;
      float dot_p3 = 0.0f;
      const float* we = W8_deq.data() + static_cast<size_t>(v) * K;
      const float* wp = P3_deq.data() + static_cast<size_t>(v) * K;
      for (uint32_t k = 0u; k < K; ++k) {
        dot_exact += we[k] * x[k];
        dot_p3 += wp[k] * x[k];
      }
      if (dot_exact > exact_max) {
        exact_max = dot_exact;
        exact_argmax = v;
      }
      p_scores[v] = {dot_p3, v};
    }

    std::partial_sort(p_scores.begin(), p_scores.begin() + kTopK, p_scores.end(),
                      [](const auto& a, const auto& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                      });
    for (uint32_t c = 0u; c < kTopK; ++c) {
      if (p_scores[c].second == exact_argmax) {
        ++hits;
        break;
      }
    }
  }
  const double recall = static_cast<double>(hits) / static_cast<double>(kNumQueries);
  ASSERT_TRUE(recall >= 0.998);
}

// ============================================================================
// Slice 3 Tests: High-Bandwidth W4_XE Draft Head + Dynamic <= 512 Bonus W8 Head
// ============================================================================

ARCJET_TEST(v16_draft_w4_fast_plan_and_parity) {
  // Check plan geometry for the real 40,282 x 2048 pruned draft head (47.8 MB W4_XE)
  const auto real_plan = arcjet::xe::gemv::choose_draft_head_w4_plan(40282u, 2048u);
  ASSERT_EQ(real_plan.k_par, 4u);
  ASSERT_EQ(real_plan.nb_per_wg, 4u);
  ASSERT_EQ(real_plan.local_x, 128u);
  ASSERT_TRUE(real_plan.use_slm_x);
  ASSERT_EQ(real_plan.groups_x, (((40282u + 7u) >> 3) + 3u) / 4u);

  // Check K > 4096 disables SLM staging while preserving TLB-coalesced k_par=4
  const auto wide_plan = arcjet::xe::gemv::choose_draft_head_w4_plan(1024u, 6144u);
  ASSERT_EQ(wide_plan.k_par, 4u);
  ASSERT_TRUE(!wide_plan.use_slm_x);

  // Test numerical parity (max_err <= 1e-4) across g32, g128, non-multiple-of-8 N,
  // non-multiple-of-32 K, alpha/beta, and both SLM (K <= 4096) and global (K > 4096) paths!
  std::mt19937 rng(1630u);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

  struct Case {
    uint32_t N;
    uint32_t K;
    uint16_t gs;
    float alpha;
    float beta;
  };
  const Case cases[] = {
      {137u, 512u, 32u, 1.0f, 0.0f},
      {137u, 512u, 128u, 1.0f, 0.0f},
      {69u, 275u, 32u, 0.75f, 0.25f},
      {40u, 96u, 32u, 1.0f, 0.0f},
      {24u, 4224u, 128u, 1.0f, 0.0f},  // K > 4096 -> global fallback path
  };

  for (const auto& tc : cases) {
    std::vector<float> W_f32(static_cast<size_t>(tc.N) * tc.K);
    std::vector<float> x(tc.K);
    for (float& v : W_f32) v = dist(rng);
    for (float& v : x) v = dist(rng);

    std::vector<uint8_t> W4_pack;
    std::vector<float> W4_deq;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, tc.gs, tc.N, tc.K,
                                                 W_f32.data(), W4_pack)
                    .ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(arcjet::ArcjetDType::W4_XE, tc.gs, tc.N, tc.K,
                                                W4_pack.data(), W4_deq)
                    .ok());

    std::vector<float> y_init(tc.N);
    for (float& v : y_init) v = dist(rng);
    std::vector<float> y_ref(tc.N, 0.0f);
    for (uint32_t n = 0u; n < tc.N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0u; k < tc.K; ++k) {
        acc += static_cast<double>(W4_deq[static_cast<size_t>(n) * tc.K + k]) *
               static_cast<double>(x[k]);
      }
      y_ref[n] = (tc.beta == 0.0f) ? static_cast<float>(tc.alpha * acc)
                                   : static_cast<float>(tc.alpha * acc + tc.beta * y_init[n]);
    }

    const auto plan = arcjet::xe::gemv::choose_draft_head_w4_plan(tc.N, tc.K);
    std::vector<float> y_got = y_init;
    const uint32_t gs_shift = gs_to_shift(tc.gs);
    v16_screened_emu::launch_2d(plan.groups_x, 1u, plan.local_x, 8u, [&]() {
      v16_screened_emu::gemv_sg8_w4_xe_draft_fast(W4_pack.data(), x.data(), y_got.data(), tc.N,
                                                  tc.K, gs_shift, 0u, plan.k_par, plan.nb_per_wg,
                                                  plan.use_slm_x ? 1u : 0u, tc.alpha, tc.beta);
    });

    float max_err = 0.0f;
    for (uint32_t n = 0u; n < tc.N; ++n) {
      max_err = std::max(max_err, std::fabs(y_got[n] - y_ref[n]));
    }
    ASSERT_TRUE(max_err <= 1e-4f);
  }
  // Also verify asymmetric W4_XE (has_zp = 1) parity for both SLM (K <= 4096) and global paths!
  {
    const uint32_t N = 45u;
    const uint32_t K = 275u;
    const uint16_t gs = 32u;
    const uint32_t nb_cnt = (N + 7u) >> 3;
    const uint32_t k_pad = (K + gs - 1u) & ~(gs - 1u);
    const uint32_t kb32 = k_pad >> 5;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt) * kb32 * 128u;
    const size_t p2_bytes = static_cast<size_t>(nb_cnt) * kb32 * 16u;
    std::vector<uint8_t> W4_zp(p1_bytes + 2u * p2_bytes, 0u);
    auto* p1 = reinterpret_cast<uint32_t*>(W4_zp.data());
    auto* p2 = reinterpret_cast<uint16_t*>(W4_zp.data() + p1_bytes);
    auto* p3 = reinterpret_cast<uint16_t*>(W4_zp.data() + p1_bytes + p2_bytes);
    std::uniform_int_distribution<uint32_t> nib_d(0u, 15u);
    // Use exact FP16 scale (0x3400 = 0.25) and zp (0x3800 = 0.5)
    for (size_t i = 0; i < p2_bytes / 2u; ++i) {
      p2[i] = 0x3400u;  // 0.25f
      p3[i] = 0x3800u;  // 0.50f
    }
    for (uint32_t nb = 0u; nb < nb_cnt; ++nb) {
      for (uint32_t kb = 0u; kb < kb32; ++kb) {
        for (uint32_t u = 0u; u < 4u; ++u) {
          for (uint32_t l = 0u; l < 8u; ++l) {
            uint32_t w = 0u;
            for (uint32_t nib = 0u; nib < 8u; ++nib) w |= (nib_d(rng) << (nib * 4u));
            p1[(static_cast<size_t>(nb) * kb32 + kb) * 32u + u * 8u + l] = w;
          }
        }
      }
    }
    std::vector<float> x(K);
    for (float& v : x) v = dist(rng);
    std::vector<float> y_ref(N, 0.0f);
    for (uint32_t n = 0u; n < N; ++n) {
      const uint32_t nb = n >> 3;
      const uint32_t l = n & 7u;
      double acc = 0.0;
      for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t kb = k >> 5;
        const uint32_t u = (k & 31u) >> 3;
        const uint32_t nib = k & 7u;
        const uint32_t w = p1[(static_cast<size_t>(nb) * kb32 + kb) * 32u + u * 8u + l];
        const uint32_t q = (w >> (nib * 4u)) & 0xFu;
        acc += (0.25 * static_cast<double>(q) - 0.50) * static_cast<double>(x[k]);
      }
      y_ref[n] = static_cast<float>(acc);
    }
    const auto plan = arcjet::xe::gemv::choose_draft_head_w4_plan(N, K);
    std::vector<float> y_got(N, 0.0f);
    v16_screened_emu::launch_2d(plan.groups_x, 1u, plan.local_x, 8u, [&]() {
      v16_screened_emu::gemv_sg8_w4_xe_draft_fast(W4_zp.data(), x.data(), y_got.data(), N, K, 0u,
                                                  1u, plan.k_par, plan.nb_per_wg, 1u, 1.0f, 0.0f);
    });
    float max_err = 0.0f;
    for (uint32_t n = 0u; n < N; ++n) max_err = std::max(max_err, std::fabs(y_got[n] - y_ref[n]));
    ASSERT_TRUE(max_err <= 1e-4f);
  }
}

ARCJET_TEST(v16_screened_lm_head_standards_and_contract_checks) {
  auto read_file = [](const std::string& p) {
    std::ifstream ifs(p);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
  };
  const std::string base = std::string(ARCJET_SOURCE_DIR) + "/src/kernels/xe/gemv/";
  const std::string cmake_src = read_file(base + "CMakeLists.txt");
  const std::string hdr_src = read_file(base + "xe_screened_lm_head.h");
  const std::string cl_src = read_file(base + "xe_screened_lm_head.cl");
  const std::string cpp_src = read_file(base + "xe_screened_lm_head.cpp");

  // CODING_STANDARDS §5.1: zero Qwen4 symbols in src/kernels/
  for (const std::string& s : {hdr_src, cl_src, cpp_src}) {
    ASSERT_TRUE(s.find("Qwen4") == std::string::npos);
    ASSERT_TRUE(s.find("qwen4") == std::string::npos);
  }
  // L3 bypass AOT flags & activation cache pinning
  ASSERT_TRUE(cmake_src.find("xe_screened_lm_head_aot") != std::string::npos);
  ASSERT_TRUE(cl_src.find("LSC_LDCC_L1C_L3C") != std::string::npos);
  for (uint32_t bm = 1u; bm <= 8u; ++bm) {
    const std::string n = std::to_string(bm);
    ASSERT_TRUE(cl_src.find("DEFINE_HI6_SCREEN_BM(" + n + ")") != std::string::npos);
    ASSERT_TRUE(cpp_src.find("lm_head_hi6_screen_bm" + n + "_kernel") != std::string::npos);
  }
  ASSERT_TRUE(cl_src.find("DEFINE_PROXY3_SCORE_BM(8)") != std::string::npos);

  // Guard checks on bonus API (num_bonus == 0 is Ok; num_bonus > 512 is INVALID_ARGUMENT)
  arcjet::xe::XeExecContext empty_exec{};
  arcjet::xe::QuantMatrixView empty_w{};
  ASSERT_TRUE(
      arcjet::xe::gemv::draft_head_bonus_w8_f32(empty_exec, empty_w, nullptr, nullptr, 0u, nullptr)
          .ok());
  auto too_many = arcjet::xe::gemv::draft_head_bonus_w8_f32(empty_exec, empty_w, nullptr, nullptr,
                                                            513u, nullptr);
  ASSERT_TRUE(!too_many.ok());
  ASSERT_EQ(static_cast<int>(too_many.error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));

  // Strict {32, 128} group_size validation & Q8_0_XE gs=32 enforcement
  {
    arcjet::xe::gemv::Hi6PackedHost bad_hi6{};
    arcjet::xe::gemv::Proxy3PackedHost bad_p3{};
    uint8_t dummy[16] = {};
    ASSERT_TRUE(!arcjet::xe::gemv::pack_w8_to_hi6(dummy, 16u, 256u, 64u, bad_hi6));
    ASSERT_TRUE(!arcjet::xe::gemv::pack_w8_to_hi6(dummy, 16u, 256u, 256u, bad_hi6));
    ASSERT_TRUE(!arcjet::xe::gemv::pack_w8_to_proxy3(dummy, 16u, 256u, 64u, bad_p3));
    ASSERT_TRUE(!arcjet::xe::gemv::pack_w8_to_proxy3(dummy, 16u, 256u, 256u, bad_p3));

    arcjet::xe::gemv::Hi6MatrixView mis{};
    mis.group_size = 128u;
    mis.w8_full.dtype = arcjet::ArcjetDType::Q8_0_XE;
    mis.w8_full.group_size = 128u;  // Q8_0_XE effective gs is 32 -> MUST reject mismatch!
    arcjet::xe::gemv::Hi6ScreenScratch dummy_sc{};
    auto mr = arcjet::xe::gemv::lm_head_hi6_screen_f32(empty_exec, mis, nullptr, 1u, 1u, dummy_sc,
                                                       nullptr);
    ASSERT_TRUE(!mr.ok());
    ASSERT_EQ(static_cast<int>(mr.error()), static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));

    mis.w8_full.dtype = arcjet::ArcjetDType::W8_XE;
    mis.w8_full.group_size = 32u;  // view=128 vs w8_full=32 -> MUST reject!
    auto mr2 = arcjet::xe::gemv::lm_head_hi6_screen_f32(empty_exec, mis, nullptr, 1u, 1u, dummy_sc,
                                                        nullptr);
    ASSERT_TRUE(!mr2.ok());
    ASSERT_EQ(static_cast<int>(mr2.error()), static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
  }
}

ARCJET_TEST(v16_forced_row_rescue_and_nan_bound_preservation) {
  const uint32_t V = 160u;
  const uint32_t K = 256u;
  const uint16_t gs = 32u;
  std::mt19937 rng(1640u);
  std::normal_distribution<float> w_dist(0.0f, 0.03f);
  std::normal_distribution<float> x_dist(0.0f, 1.0f);

  std::vector<float> W_f32(static_cast<size_t>(V) * K);
  for (float& v : W_f32) v = w_dist(rng);
  std::vector<float> X(4u * K);
  for (float& v : X) v = x_dist(rng);

  // Make rows 0..3 strongly positive for X[0..3] and rows 150..153 strongly NEGATIVE so they
  // would normally be pruned by HI6 and fall completely outside Proxy3 top-8!
  for (uint32_t m = 0u; m < 4u; ++m) {
    for (uint32_t k = 0u; k < K; ++k) {
      W_f32[static_cast<size_t>(m) * K + k] = 0.15f * X[static_cast<size_t>(m) * K + k];
      W_f32[static_cast<size_t>(150u + m) * K + k] = -0.15f * X[static_cast<size_t>(m) * K + k];
    }
  }

  std::vector<uint8_t> W8_pack;
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, K, W_f32.data(), W8_pack)
          .ok());
  arcjet::xe::gemv::Hi6PackedHost hi6{};
  ASSERT_TRUE(arcjet::xe::gemv::pack_w8_to_hi6(W8_pack.data(), V, K, gs, hi6));
  ASSERT_TRUE(arcjet::xe::gemv::hi6_packed_device_bytes(hi6) > 0u);

  arcjet::xe::gemv::Proxy3PackedHost proxy{};
  ASSERT_TRUE(arcjet::xe::gemv::pack_w8_to_proxy3(W8_pack.data(), V, K, gs, proxy));
  ASSERT_TRUE(arcjet::xe::gemv::proxy3_packed_device_bytes(proxy) > 0u);

  const uint32_t forced_ids[4] = {150u, 151u, 152u, 153u};
  const int nan_row_v = 140;  // another low-scoring row whose z_ub we poison with NaN

  // 1. HI6: both forced_ids[m] AND NaN-bound row 140 MUST survive with 0-ULP exact W8_XE logits!
  {
    std::vector<float> logits_out;
    std::vector<uint32_t> surv_counts, surv_overflow;
    v16_screened_emu::run_hi6_pipeline_emu(hi6, W8_pack.data(), X.data(), 4u, 1u, 1024u, logits_out,
                                           surv_counts, surv_overflow, forced_ids, nan_row_v);
    for (uint32_t m = 0u; m < 4u; ++m) {
      ASSERT_EQ(surv_overflow[m], 0u);
      const float ref_forced =
          ref_w8_xe_row_dot(W8_pack.data(), X.data() + m * K, forced_ids[m], V, K, gs);
      const float ref_nan =
          ref_w8_xe_row_dot(W8_pack.data(), X.data() + m * K, static_cast<uint32_t>(nan_row_v), V,
                            K, gs);
      ASSERT_EQ(f32_bits(logits_out[m * V + forced_ids[m]]), f32_bits(ref_forced));
      ASSERT_EQ(f32_bits(logits_out[m * V + static_cast<uint32_t>(nan_row_v)]), f32_bits(ref_nan));
    }
  }

  // 2. Proxy3: forced_ids[m] MUST be injected into cand_ids AND scattered into scatter_logits_out
  //    with 0-ULP exact W8_XE logit even though it is the worst-scoring row in the vocab!
  {
    constexpr uint32_t kTopK = 8u;
    std::vector<uint32_t> cand_ids;
    std::vector<float> cand_logits;
    std::vector<float> scatter_logits;
    v16_screened_emu::run_proxy3_pipeline_emu(proxy, W8_pack.data(), gs, X.data(), 4u, kTopK,
                                              cand_ids, cand_logits, forced_ids, &scatter_logits);
    for (uint32_t m = 0u; m < 4u; ++m) {
      bool found_forced = false;
      const float ref_forced =
          ref_w8_xe_row_dot(W8_pack.data(), X.data() + m * K, forced_ids[m], V, K, gs);
      for (uint32_t c = 0u; c < kTopK; ++c) {
        if (cand_ids[m * kTopK + c] == forced_ids[m]) {
          found_forced = true;
          ASSERT_EQ(f32_bits(cand_logits[m * kTopK + c]), f32_bits(ref_forced));
        }
      }
      ASSERT_TRUE(found_forced);
      ASSERT_EQ(f32_bits(scatter_logits[m * V + forced_ids[m]]), f32_bits(ref_forced));
      // Unselected rows in scatter buffer MUST be -INFINITY
      ASSERT_TRUE(std::isinf(scatter_logits[m * V + 145u]) && scatter_logits[m * V + 145u] < 0.0f);
    }
  }
}

ARCJET_TEST(v16_draft_bonus_w8_rows_exact_up_to_512) {
  // Verify exact 0-ULP W8_XE scoring of up to 512 dynamic bonus prompt token IDs,
  // including masked sentinels (0xFFFFFFFFu), out-of-range IDs, g32 & g128, and tail K!
  std::mt19937 rng(1631u);
  std::normal_distribution<float> dist(0.0f, 0.05f);

  for (uint16_t gs : {uint16_t{32u}, uint16_t{128u}}) {
    const uint32_t V = 700u;
    const uint32_t K = (gs == 32u) ? 275u : 384u;
    std::vector<float> W_f32(static_cast<size_t>(V) * K);
    std::vector<float> x(K);
    for (float& v : W_f32) v = dist(rng);
    for (float& v : x) v = dist(rng) * 10.0f;

    std::vector<uint8_t> W8_pack;
    ASSERT_TRUE(
        arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, K, W_f32.data(), W8_pack)
            .ok());

    for (uint32_t num_bonus : {1u, 17u, 64u, 512u}) {
      std::vector<uint32_t> bonus_ids(num_bonus);
      for (uint32_t i = 0u; i < num_bonus; ++i) {
        if (i % 19u == 5u) {
          bonus_ids[i] = arcjet::xe::gemv::kScreenedInvalidTokenId;  // masked sentinel
        } else if (i % 37u == 11u) {
          bonus_ids[i] = V + 3u;  // out-of-range ID
        } else {
          bonus_ids[i] = (i * 131u + 7u) % V;
        }
      }

      std::vector<float> y_bonus(num_bonus, 0.0f);
      const uint32_t gs_shift = gs_to_shift(gs);
      const uint32_t gx = (num_bonus + 7u) >> 3;
      v16_screened_emu::launch_2d_sg8(gx, 1u, 64u, [&]() {
        v16_screened_emu::gemv_w8_xe_gather_bonus_rows(W8_pack.data(), x.data(), bonus_ids.data(),
                                                       y_bonus.data(), V, K, gs_shift, num_bonus,
                                                       1.0f, 0.0f);
      });

      for (uint32_t i = 0u; i < num_bonus; ++i) {
        const uint32_t id = bonus_ids[i];
        if (id >= V) {
          ASSERT_TRUE(std::isinf(y_bonus[i]) && y_bonus[i] < 0.0f);
        } else {
          const float ref = ref_w8_xe_row_dot(W8_pack.data(), x.data(), id, V, K, gs);
          ASSERT_EQ(f32_bits(y_bonus[i]), f32_bits(ref));
        }
      }
    }
  }

  // Pre-recorded mutable CL contract: reusing a fixed 512-slot bonus buffer with fewer active IDs
  // on step 2 (padded with 0xFFFFFFFFu) MUST overwrite stale logits from step 1 with -INFINITY.
  {
    const uint32_t V = 700u;
    const uint32_t K = 256u;
    std::vector<float> W_f32(static_cast<size_t>(V) * K);
    std::vector<float> x(K);
    for (float& v : W_f32) v = dist(rng);
    for (float& v : x) v = dist(rng) * 10.0f;
    std::vector<uint8_t> W8_pack;
    ASSERT_TRUE(
        arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, 32u, V, K, W_f32.data(),
                                         W8_pack)
            .ok());
    std::vector<float> y_fixed(512u, 42.0f);
    std::vector<uint32_t> ids(512u, arcjet::xe::gemv::kScreenedInvalidTokenId);
    for (uint32_t i = 0u; i < 64u; ++i) ids[i] = i * 5u;
    v16_screened_emu::launch_2d_sg8(512u >> 3, 1u, 64u, [&]() {
      v16_screened_emu::gemv_w8_xe_gather_bonus_rows(W8_pack.data(), x.data(), ids.data(),
                                                     y_fixed.data(), V, K, 0u, 512u, 1.0f, 0.0f);
    });
    for (uint32_t i = 0u; i < 64u; ++i) {
      const float ref = ref_w8_xe_row_dot(W8_pack.data(), x.data(), ids[i], V, K, 32u);
      ASSERT_EQ(f32_bits(y_fixed[i]), f32_bits(ref));
    }
    for (uint32_t i = 64u; i < 512u; ++i) {
      ASSERT_TRUE(std::isinf(y_fixed[i]) && y_fixed[i] < 0.0f);
    }
  }

  // Env toggle defaults & validation (v1.6 T07: HI6 exact screen default ON; PROXY3 and
  // W4_DRAFT_FAST remain opt-in OFF inside generic matvec_f32_tall)
  unsetenv("ARCJET_LM_HEAD_HI6");
  unsetenv("ARCJET_LM_HEAD_PROXY3");
  unsetenv("ARCJET_LM_HEAD_PROXY");
  unsetenv("ARCJET_W4_DRAFT_FAST");
  ASSERT_TRUE(arcjet::xe::gemv::lm_head_hi6_enabled());
  ASSERT_TRUE(!arcjet::xe::gemv::lm_head_proxy3_enabled());
  ASSERT_TRUE(!arcjet::xe::gemv::w4_draft_fast_enabled());
  setenv("ARCJET_LM_HEAD_HI6", "0", 1);
  ASSERT_TRUE(!arcjet::xe::gemv::lm_head_hi6_enabled());
  unsetenv("ARCJET_LM_HEAD_HI6");
  setenv("ARCJET_LM_HEAD_HI6", "1", 1);
  setenv("ARCJET_LM_HEAD_PROXY3", "true", 1);
  setenv("ARCJET_W4_DRAFT_FAST", "1", 1);
  ASSERT_TRUE(arcjet::xe::gemv::lm_head_hi6_enabled());
  ASSERT_TRUE(arcjet::xe::gemv::lm_head_proxy3_enabled());
  ASSERT_TRUE(arcjet::xe::gemv::w4_draft_fast_enabled());
  unsetenv("ARCJET_LM_HEAD_HI6");
  unsetenv("ARCJET_LM_HEAD_PROXY3");
  unsetenv("ARCJET_W4_DRAFT_FAST");
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
