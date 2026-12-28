#include "test_harness.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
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
#include "xe_two_level_head.h"

#include "cl_cpu_shim.h"

// ============================================================================
// Global allocation counter for verifying ZERO steady-state heap allocations
// across both calling thread and RingCorePool worker threads during decode.
// ============================================================================
namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<uint64_t> g_alloc_count{0ULL};

struct ScopedAllocCounter {
  ScopedAllocCounter() noexcept {
    g_alloc_count.store(0ULL, std::memory_order_seq_cst);
    g_track_allocs.store(true, std::memory_order_seq_cst);
  }
  ~ScopedAllocCounter() noexcept { g_track_allocs.store(false, std::memory_order_seq_cst); }
  uint64_t count() const noexcept { return g_alloc_count.load(std::memory_order_seq_cst); }
};

void* tracked_malloc(std::size_t sz) {
  if (g_track_allocs.load(std::memory_order_relaxed)) {
    g_alloc_count.fetch_add(1ULL, std::memory_order_relaxed);
  }
  const std::size_t req = (sz == 0u) ? 1u : sz;
  void* p = std::malloc(req);
  if (p == nullptr) throw std::bad_alloc();
  return p;
}

void* tracked_aligned_malloc(std::size_t sz, std::align_val_t al) {
  if (g_track_allocs.load(std::memory_order_relaxed)) {
    g_alloc_count.fetch_add(1ULL, std::memory_order_relaxed);
  }
  const std::size_t align = std::max<std::size_t>(static_cast<std::size_t>(al), sizeof(void*));
  const std::size_t req = (sz == 0u) ? align : sz;
  void* p = nullptr;
  if (::posix_memalign(&p, align, req) != 0 || p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_TEST_ALLOC_NOINLINE __attribute__((noinline))
#else
#define ARCJET_TEST_ALLOC_NOINLINE
#endif

ARCJET_TEST_ALLOC_NOINLINE void* operator new(std::size_t sz) { return tracked_malloc(sz); }
ARCJET_TEST_ALLOC_NOINLINE void* operator new[](std::size_t sz) { return tracked_malloc(sz); }
ARCJET_TEST_ALLOC_NOINLINE void* operator new(std::size_t sz, std::align_val_t al) {
  return tracked_aligned_malloc(sz, al);
}
ARCJET_TEST_ALLOC_NOINLINE void* operator new[](std::size_t sz, std::align_val_t al) {
  return tracked_aligned_malloc(sz, al);
}
ARCJET_TEST_ALLOC_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_TEST_ALLOC_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
ARCJET_TEST_ALLOC_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
ARCJET_TEST_ALLOC_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
ARCJET_TEST_ALLOC_NOINLINE void operator delete(void* p, std::align_val_t) noexcept {
  std::free(p);
}
ARCJET_TEST_ALLOC_NOINLINE void operator delete[](void* p, std::align_val_t) noexcept {
  std::free(p);
}
ARCJET_TEST_ALLOC_NOINLINE void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
ARCJET_TEST_ALLOC_NOINLINE void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}

// ============================================================================
// Independent Exact Reference Helpers (W8_XE, W4_XE, Softmax KLD)
// ============================================================================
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
  const uint32_t exp_raw = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp_raw == 255u) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  const int32_t exp = static_cast<int32_t>(exp_raw) - 127 + 15;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t full_m = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    const uint32_t round_bit = 1u << (shift - 1u);
    const uint32_t sub = (full_m + round_bit) >> shift;
    return static_cast<uint16_t>(sign | (sub & 0x03FFu));
  }
  const uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
  if (rounded & 0x00800000u) {
    const int32_t e2 = exp + 1;
    if (e2 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e2) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                               ((rounded >> 13) & 0x03FFu));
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

  const auto* p1_nb =
      reinterpret_cast<const uint32_t*>(w8_data) + static_cast<size_t>(nb) * kb32 * 64u;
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
          s = std::fma(static_cast<float>(static_cast<int8_t>((w >> (b * 8u)) & 0xFFu)), x[k0 + b],
                       s);
        }
      }
    }
    acc = std::fma(sc, s, acc);
  }
  return acc;
}

float ref_w4_xe_row_dot(const uint8_t* w4_data,
                        const float* x,
                        uint32_t row,
                        uint32_t V,
                        uint32_t K,
                        uint16_t gs,
                        bool has_zp) noexcept {
  const uint32_t gs_shift = gs_to_shift(gs);
  const uint32_t gse = 32u << gs_shift;
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t nb = row >> 3;
  const uint32_t lane = row & 7u;
  const uint32_t k_pad = (K + gse - 1u) & ~(gse - 1u);
  const uint32_t kb32 = k_pad >> 5;
  const uint32_t num_kg = kb32 >> gs_shift;
  const size_t p1_bytes = static_cast<size_t>(nb_cnt) * kb32 * 128u;
  const size_t p2_bytes = static_cast<size_t>(nb_cnt) * num_kg * 16u;

  const auto* p1_nb =
      reinterpret_cast<const uint32_t*>(w4_data) + static_cast<size_t>(nb) * kb32 * 32u;
  const auto* p2_nb =
      reinterpret_cast<const uint16_t*>(w4_data + p1_bytes) + static_cast<size_t>(nb) * num_kg * 8u +
      lane;
  const auto* p3_nb = reinterpret_cast<const uint16_t*>(w4_data + p1_bytes + p2_bytes) +
                      static_cast<size_t>(nb) * num_kg * 8u + lane;

  float acc = 0.0f;
  for (uint32_t kb = 0u; kb < kb32; ++kb) {
    const uint32_t kg = kb >> gs_shift;
    const float sc = fp16_to_f32_host(p2_nb[kg * 8u]);
    const float zp = has_zp ? fp16_to_f32_host(p3_nb[kg * 8u]) : 0.0f;
    float qx = 0.0f;
    float sx = 0.0f;
    for (uint32_t u = 0u; u < 4u; ++u) {
      const uint32_t w = p1_nb[kb * 32u + u * 8u + lane];
      const uint32_t k0 = kb * 32u + u * 8u;
      for (uint32_t nib = 0u; nib < 8u; ++nib) {
        const uint32_t k = k0 + nib;
        if (k < K) {
          const float xv = x[k];
          qx = std::fma(static_cast<float>((w >> (nib * 4u)) & 0xFu), xv, qx);
          sx += xv;
        }
      }
    }
    if (has_zp) {
      acc = std::fma(sc, qx, std::fma(-zp, sx, acc));
    } else {
      acc = std::fma(sc, std::fma(-8.0f, sx, qx), acc);
    }
  }
  return acc;
}

/// Compute `KL(p_ref || p_approx)` and probability mass captured inside exact top-K2 candidates
/// at temperature `temp`. For `p_approx`, `exact_cands` receive their exact logits while all
/// non-selected tokens receive their Stage-1 proxy logit (finite hybrid KL, matching Probe 3A).
struct SoftmaxKlStats {
  double kl_hyb = 0.0;
  double mass_captured = 0.0;
};

SoftmaxKlStats compute_hybrid_kl(const std::vector<float>& ref_logits,
                                 const std::vector<float>& s1_logits,
                                 const arcjet::xe::gemv::TwoLevelHeadCandidate* cands,
                                 uint32_t n_cands,
                                 float temp) {
  const size_t V = ref_logits.size();
  std::vector<float> hyb = s1_logits;
  std::vector<uint8_t> in_s3(V, 0u);
  for (uint32_t i = 0u; i < n_cands; ++i) {
    if (cands[i].token_id < V) {
      hyb[cands[i].token_id] = cands[i].logit;
      in_s3[cands[i].token_id] = 1u;
    }
  }
  const double inv_t = 1.0 / static_cast<double>(temp);
  double max_ref = -std::numeric_limits<double>::infinity();
  double max_hyb = -std::numeric_limits<double>::infinity();
  for (size_t v = 0u; v < V; ++v) {
    max_ref = std::max(max_ref, static_cast<double>(ref_logits[v]) * inv_t);
    max_hyb = std::max(max_hyb, static_cast<double>(hyb[v]) * inv_t);
  }
  double z_ref = 0.0;
  double z_hyb = 0.0;
  for (size_t v = 0u; v < V; ++v) {
    z_ref += std::exp(static_cast<double>(ref_logits[v]) * inv_t - max_ref);
    z_hyb += std::exp(static_cast<double>(hyb[v]) * inv_t - max_hyb);
  }
  const double log_z_ref = max_ref + std::log(z_ref);
  const double log_z_hyb = max_hyb + std::log(z_hyb);

  SoftmaxKlStats out{};
  for (size_t v = 0u; v < V; ++v) {
    const double lr = static_cast<double>(ref_logits[v]) * inv_t - log_z_ref;
    const double lh = static_cast<double>(hyb[v]) * inv_t - log_z_hyb;
    const double pr = std::exp(lr);
    if (in_s3[v] != 0u) out.mass_captured += pr;
    if (pr > 1e-18) {
      out.kl_hyb += pr * (lr - lh);
    }
  }
  return out;
}

/// Generate a realistic synthetic LM head with 32 massive-activation outlier channels and peaked
/// top-token distributions (representative of real transformer hidden states).
void generate_realistic_vocab_and_x(uint32_t V,
                                    uint32_t H,
                                    uint32_t M,
                                    const std::vector<uint32_t>& outlier_cols,
                                    uint32_t seed,
                                    std::vector<float>& W_f32,
                                    std::vector<float>& X_f32,
                                    float outlier_x_scale = 12.0f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> w_dist(0.0f, 0.035f);
  std::normal_distribution<float> x_dist(0.0f, 0.85f);

  std::vector<uint8_t> is_outl(H, 0u);
  for (uint32_t c : outlier_cols) {
    if (c < H) is_outl[c] = 1u;
  }

  W_f32.resize(static_cast<size_t>(V) * H);
  const float outl_w_atten = 1.0f / std::max(1.0f, outlier_x_scale * 0.25f);
  for (uint32_t r = 0u; r < V; ++r) {
    for (uint32_t k = 0u; k < H; ++k) {
      float wv = w_dist(rng);
      if (is_outl[k] != 0u) wv *= outl_w_atten;
      W_f32[static_cast<size_t>(r) * H + k] = wv;
    }
  }

  X_f32.resize(static_cast<size_t>(M) * H);
  for (uint32_t m = 0u; m < M; ++m) {
    double ss_norm = 0.0;
    double ss_outl = 0.0;
    for (uint32_t k = 0u; k < H; ++k) {
      float val = x_dist(rng);
      if (is_outl[k] != 0u) {
        val *= outlier_x_scale;
        ss_outl += static_cast<double>(val) * static_cast<double>(val);
      } else {
        ss_norm += static_cast<double>(val) * static_cast<double>(val);
      }
      X_f32[static_cast<size_t>(m) * H + k] = val;
    }
    // Implant a realistic peaked neighborhood of 32 competing high-probability tokens per row
    // with target logits ~14.0 stepping down by 0.35 (realistic T=0.7 softmax entropy!).
    const uint32_t base_tok = (m * 317u + 41u) % (V > 64u ? (V - 64u) : 1u);
    const float inv_norm = (ss_norm > 1e-6) ? static_cast<float>(1.0 / ss_norm) : 0.0f;
    const float inv_outl = (ss_outl > 1e-6) ? static_cast<float>(1.0 / ss_outl) : 0.0f;
    for (uint32_t rank = 0u; rank < 32u && base_tok + rank < V; ++rank) {
      const uint32_t row = base_tok + rank;
      const float target_logit = 14.0f - 0.35f * static_cast<float>(rank);
      const float scale_norm = (0.80f * target_logit) * inv_norm;
      const float scale_outl = (0.20f * target_logit) * inv_outl;
      for (uint32_t k = 0u; k < H; ++k) {
        const float xv = X_f32[static_cast<size_t>(m) * H + k];
        W_f32[static_cast<size_t>(row) * H + k] += ((is_outl[k] != 0u) ? scale_outl : scale_norm) * xv;
      }
    }
  }
}

}  // namespace

// ============================================================================
// CPU Host-Emulation Namespace for `xe_screened_lm_head.cl` (v16 + v18)
// ============================================================================
namespace v18_two_level_emu {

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

inline int sub_group_reduce_add(int v) {
  const uint sg = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  g_sg_i[sg][l] = v;
  sg_wait(sg);
  int acc = 0;
  for (uint i = 0u; i < tl_sg_size; ++i) acc += g_sg_i[sg][i];
  sg_wait(sg);
  return acc;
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

inline uint atomic_inc(uint* p) noexcept { return __atomic_fetch_add(p, 1u, __ATOMIC_RELAXED); }
inline uint atomic_add(uint* p, uint v) noexcept {
  return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}
inline uint atomic_xchg(uint* p, uint v) noexcept {
  return __atomic_exchange_n(p, v, __ATOMIC_RELAXED);
}
inline uint atomic_min(uint* p, uint v) noexcept {
  uint cur = __atomic_load_n(p, __ATOMIC_RELAXED);
  while (v < cur && !__atomic_compare_exchange_n(p, &cur, v, true, __ATOMIC_RELAXED,
                                                 __ATOMIC_RELAXED)) {
  }
  return cur;
}
inline uint atomic_max(uint* p, uint v) noexcept {
  uint cur = __atomic_load_n(p, __ATOMIC_RELAXED);
  while (v > cur && !__atomic_compare_exchange_n(p, &cur, v, true, __ATOMIC_RELAXED,
                                                 __ATOMIC_RELAXED)) {
  }
  return cur;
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
inline uint max(uint a, uint b) noexcept { return (a > b) ? a : b; }
inline int clamp(int v, int lo, int hi) noexcept { return (v < lo) ? lo : ((v > hi) ? hi : v); }
inline float clamp(float v, float lo, float hi) noexcept {
  return (v < lo) ? lo : ((v > hi) ? hi : v);
}
inline float fmin(float a, float b) noexcept { return std::fmin(a, b); }
inline float rint(float x) noexcept { return std::nearbyint(x); }
inline int isnan(float v) noexcept { return std::isnan(v) ? 1 : 0; }
inline int isfinite(float v) noexcept { return std::isfinite(v) ? 1 : 0; }

inline float4 LOAD_X4(const float4* base, int off) noexcept { return base[off]; }
inline float LOAD_F32(const float* p) noexcept { return *p; }
inline uint LOAD_U32(const void* p) noexcept {
  uint v = 0u;
  std::memcpy(&v, p, sizeof(v));
  return v;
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
#include "v18_two_level_head.inc"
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

struct GpuEmuResult {
  std::vector<float> s1_scores;
  std::vector<uint32_t> s1_cand_ids;
  std::vector<uint32_t> s1_counts;
  uint32_t s1_stride = 0u;
  std::vector<uint32_t> cand_ids;
  std::vector<float> cand_logits;
  std::vector<uint32_t> argmax_ids;
  std::vector<float> scatter_logits;
};

GpuEmuResult run_two_level_gpu_emu(const arcjet::xe::gemv::TwoLevelHeadPackedHost& packed,
                                   arcjet::ArcjetDType src_dtype,
                                   uint16_t src_gs,
                                   bool src_has_zp,
                                   const uint8_t* w_full_data,
                                   const float* X,
                                   uint32_t M,
                                   uint32_t K1,
                                   uint32_t K2,
                                   const uint32_t* forced_row_ids = nullptr,
                                   bool do_scatter = false,
                                   uint32_t scatter_vocab_stride = 0u,
                                   uint32_t max_k1_cap_override = 0u,
                                   bool use_4stripe_s1 = false) {
  const uint32_t V = packed.V;
  const uint32_t H = packed.H;
  const uint32_t H_pad = packed.H_pad;
  const uint32_t ng = packed.num_groups_128;
  const uint32_t top_outl = packed.top_outl;
  const uint32_t max_k1_cap =
      (max_k1_cap_override > 0u) ? std::min<uint32_t>(V, max_k1_cap_override)
                                 : std::min<uint32_t>(V, std::max<uint32_t>(1u, K1) + 4096u);
  const uint32_t k1_eff = std::max<uint32_t>(1u, std::min<uint32_t>({K1, V, max_k1_cap}));
  const uint32_t k2_eff = std::max<uint32_t>(1u, std::min({K2, k1_eff, 128u}));

  std::vector<char> x_q(static_cast<size_t>(M) * H_pad, 0);
  std::vector<float> x_s(M, 1.0f);
  std::vector<float> x_g(static_cast<size_t>(M) * ng, 0.0f);
  std::vector<int16_t> x_o(static_cast<size_t>(M) * 32u, 0);
  std::vector<float> x_os(M, 1.0f);
  std::vector<int16_t> lut_i16(static_cast<size_t>(M) * (H_pad / 4u) * 16u, 0);
  std::vector<float> out_lut(static_cast<size_t>(M) * 8u * 16u, 0.0f);
  std::vector<uint32_t> s1_minmax(static_cast<size_t>(M) * 2u, 0u);
  std::vector<uint32_t> s1_hist(static_cast<size_t>(M) * 2048u, 0u);
  std::vector<uint32_t> s1_cut_bin(M, 0u);
  std::vector<uint32_t> s1_eq_budget(M, 0u);
  std::vector<uint32_t> s1_eq_used(M, 0u);
  std::vector<uint32_t> s1_cand_ids(static_cast<size_t>(M) * max_k1_cap, 0xFFFFFFFFu);
  std::vector<uint32_t> s1_count(M, 0u);
  std::vector<float> s2_scores(static_cast<size_t>(M) * max_k1_cap,
                               -std::numeric_limits<float>::infinity());

  GpuEmuResult res{};
  res.s1_scores.assign(static_cast<size_t>(M) * V, 0.0f);
  res.cand_ids.assign(static_cast<size_t>(M) * k2_eff, 0xFFFFFFFFu);
  res.cand_logits.assign(static_cast<size_t>(M) * k2_eff, -std::numeric_limits<float>::infinity());
  res.argmax_ids.assign(M, 0xFFFFFFFFu);

  const uint32_t* ocols = packed.outlier_cols.empty() ? nullptr : packed.outlier_cols.data();
  const uint32_t* sids = packed.subset_ids.empty() ? nullptr : packed.subset_ids.data();

  // Stage 0: prep X + LUT16 + out_lut + clear hist/minmax/counters
  launch_2d(1u, M, 64u, 16u, [&]() {
    lm_head_2lvl_prep_x_kernel(X, ocols, x_q.data(), x_s.data(), x_g.data(), x_o.data(),
                               x_os.data(), lut_i16.data(), out_lut.data(), s1_minmax.data(),
                               s1_hist.data(), s1_eq_used.data(), s1_count.data(), M, H, H_pad,
                               top_outl);
  });

  // Stage 1: 1-bit + 32-outlier LUT8/dp4a scan across M = 1..16 rows via <= 8-row slices
  // (exact BM=1..8 kernels, 1-stripe or 4-stripe, mirroring `lm_head_two_level_gpu_f32`).
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t total_wg64 = (nb_cnt + 7u) >> 3;
  const uint32_t gx_s1 =
      use_4stripe_s1 ? std::max<uint32_t>(1u, (total_wg64 + 3u) >> 2) : total_wg64;
  const uint32_t ngrp4 = H_pad >> 2;
  for (uint32_t row_off = 0u; row_off < M; row_off += 8u) {
    const uint32_t chunk = std::min<uint32_t>(8u, M - row_off);
    const int16_t* lut_ptr = lut_i16.data() + static_cast<size_t>(row_off) * ngrp4 * 16u;
    const float* olut_ptr = out_lut.data() + static_cast<size_t>(row_off) * 128u;
    const float* xs_ptr = x_s.data() + row_off;
    float* s1_ptr = res.s1_scores.data() + static_cast<size_t>(row_off) * V;
    uint32_t* mm_ptr = s1_minmax.data() + static_cast<size_t>(row_off) * 2u;
    launch_2d(gx_s1, 1u, 64u, 8u, [&]() {
      switch (chunk) {
        case 1u:
          lm_head_2lvl_stage1_bm1_kernel(packed.h1_gpu_bits.data(), packed.h1_out_masks.data(),
                                         packed.h1_alpha.data(), lut_ptr, olut_ptr, xs_ptr, s1_ptr,
                                         mm_ptr, chunk, V, H_pad);
          break;
        case 2u:
          lm_head_2lvl_stage1_bm2_kernel(packed.h1_gpu_bits.data(), packed.h1_out_masks.data(),
                                         packed.h1_alpha.data(), lut_ptr, olut_ptr, xs_ptr, s1_ptr,
                                         mm_ptr, chunk, V, H_pad);
          break;
        case 3u:
          lm_head_2lvl_stage1_bm3_kernel(packed.h1_gpu_bits.data(), packed.h1_out_masks.data(),
                                         packed.h1_alpha.data(), lut_ptr, olut_ptr, xs_ptr, s1_ptr,
                                         mm_ptr, chunk, V, H_pad);
          break;
        case 4u:
          lm_head_2lvl_stage1_bm4_kernel(packed.h1_gpu_bits.data(), packed.h1_out_masks.data(),
                                         packed.h1_alpha.data(), lut_ptr, olut_ptr, xs_ptr, s1_ptr,
                                         mm_ptr, chunk, V, H_pad);
          break;
        case 5u:
          lm_head_2lvl_stage1_bm5_kernel(packed.h1_gpu_bits.data(), packed.h1_out_masks.data(),
                                         packed.h1_alpha.data(), lut_ptr, olut_ptr, xs_ptr, s1_ptr,
                                         mm_ptr, chunk, V, H_pad);
          break;
        case 6u:
          lm_head_2lvl_stage1_bm6_kernel(packed.h1_gpu_bits.data(), packed.h1_out_masks.data(),
                                         packed.h1_alpha.data(), lut_ptr, olut_ptr, xs_ptr, s1_ptr,
                                         mm_ptr, chunk, V, H_pad);
          break;
        case 7u:
          lm_head_2lvl_stage1_bm7_kernel(packed.h1_gpu_bits.data(), packed.h1_out_masks.data(),
                                         packed.h1_alpha.data(), lut_ptr, olut_ptr, xs_ptr, s1_ptr,
                                         mm_ptr, chunk, V, H_pad);
          break;
        default:
          lm_head_2lvl_stage1_bm8_kernel(packed.h1_gpu_bits.data(), packed.h1_out_masks.data(),
                                         packed.h1_alpha.data(), lut_ptr, olut_ptr, xs_ptr, s1_ptr,
                                         mm_ptr, chunk, V, H_pad);
          break;
      }
    });
  }

  // Stage 1b/1c/1d: 2,048-bin SLM histogram -> cutoff (+ forced slot-0 pre-seed) -> collect K1
  const uint32_t gx_hist = std::min<uint32_t>(32u, std::max<uint32_t>(1u, (V + 63u) / 64u));
  launch_2d(gx_hist, M, 64u, 16u, [&]() {
    lm_head_2lvl_hist_kernel(res.s1_scores.data(), s1_minmax.data(), s1_hist.data(), V);
  });
  launch_2d(1u, M, 64u, 16u, [&]() {
    lm_head_2lvl_hist_cutoff_kernel(s1_hist.data(), s1_cut_bin.data(), s1_eq_budget.data(),
                                    forced_row_ids, s1_cand_ids.data(), s1_count.data(), V, k1_eff,
                                    max_k1_cap);
  });
  launch_2d(gx_hist, M, 64u, 16u, [&]() {
    lm_head_2lvl_collect_s1_kernel(res.s1_scores.data(), s1_minmax.data(), s1_cut_bin.data(),
                                   s1_eq_budget.data(), s1_eq_used.data(), forced_row_ids,
                                   s1_cand_ids.data(), s1_count.data(), V, max_k1_cap);
  });
  res.s1_cand_ids = s1_cand_ids;
  res.s1_counts = s1_count;
  res.s1_stride = max_k1_cap;

  // Stage 2: sparse 2-bit asymmetric g128 + exact INT8 outliers over Stage-1 survivors
  const auto* h2_q_u32 = reinterpret_cast<const uint32_t*>(packed.h2_q.data());
  const char* h2_out_w = reinterpret_cast<const char*>(packed.h2_out_w.data());
  const uint32_t gx_s2 = std::min<uint32_t>(64u, std::max<uint32_t>(1u, (max_k1_cap + 7u) / 8u));
  launch_2d_sg8(gx_s2, M, 64u, [&]() {
    lm_head_2lvl_stage2_kernel(h2_q_u32, packed.h2_sm.data(), h2_out_w, packed.h2_out_scale.data(),
                               x_q.data(), x_g.data(), x_s.data(), x_o.data(), x_os.data(),
                               s1_cand_ids.data(), s1_count.data(), s2_scores.data(), H_pad, ng,
                               top_outl, max_k1_cap);
  });

  // Stage 2b: batched GPU top-K2 (1 <= K2 <= 128)
  const uint32_t topk_groups =
      std::min<uint32_t>(32u, std::max<uint32_t>(1u, (max_k1_cap + 127u) / 128u));
  std::vector<float> part_val(static_cast<size_t>(M) * topk_groups * k2_eff,
                              -std::numeric_limits<float>::infinity());
  std::vector<uint32_t> part_id(static_cast<size_t>(M) * topk_groups * k2_eff, 0xFFFFFFFFu);
  launch_2d(topk_groups, M, 128u, 16u, [&]() {
    lm_head_2lvl_topk_s2_stage1_kernel(s2_scores.data(), s1_cand_ids.data(), s1_count.data(),
                                       max_k1_cap, k2_eff, part_val.data(), part_id.data());
  });
  launch_2d(1u, M, 128u, 16u, [&]() {
    lm_head_2lvl_topk_s2_stage2_kernel(part_val.data(), part_id.data(), topk_groups, k2_eff, V,
                                       forced_row_ids, res.cand_ids.data());
  });

  // Stage 3: exact W8_XE or W4_XE gather-dot on K2 survivors
  const uint32_t gs_shift = gs_to_shift(src_gs);
  const uint32_t gx_s3 = std::max<uint32_t>(1u, (k2_eff + 7u) / 8u);
  if (src_dtype == arcjet::ArcjetDType::W4_XE) {
    launch_2d_sg8(gx_s3, M, 64u, [&]() {
      lm_head_w4_gather_dot_kernel(w_full_data, X, res.cand_ids.data(), res.cand_logits.data(), V,
                                   H, gs_shift, src_has_zp ? 1u : 0u, k2_eff);
    });
  } else {
    launch_2d_sg8(gx_s3, M, 64u, [&]() {
      lm_head_w8_gather_dot_kernel(w_full_data, X, res.cand_ids.data(), nullptr, nullptr,
                                   res.cand_logits.data(), V, H, gs_shift, k2_eff, 0u);
    });
  }

  // Stage 3b: optional scatter init + finalize (sort desc, remap subset_ids, argmax, scatter)
  float* scatter_ptr = nullptr;
  if (do_scatter) {
    const uint32_t stride = (scatter_vocab_stride > 0u) ? scatter_vocab_stride : V;
    res.scatter_logits.assign(static_cast<size_t>(M) * stride, 0.0f);
    scatter_ptr = res.scatter_logits.data();
    const uint32_t gx_init = std::min<uint32_t>(64u, std::max<uint32_t>(1u, (stride + 63u) / 64u));
    launch_2d(gx_init, M, 64u, 16u, [&]() {
      lm_head_proxy3_scatter_init_kernel(scatter_ptr, stride);
    });
  }
  launch_2d(1u, M, 128u, 16u, [&]() {
    lm_head_2lvl_finalize_kernel(res.cand_ids.data(), res.cand_logits.data(), sids,
                                 res.argmax_ids.data(), scatter_ptr, k2_eff, V,
                                 do_scatter ? ((scatter_vocab_stride > 0u) ? scatter_vocab_stride : V)
                                            : 0u);
  });

  return res;
}

}  // namespace v18_two_level_emu

// ============================================================================
// Test 1: Synthetic W8_XE vocab (V=4096, H=2048) with massive-activation
// outliers -> 100% greedy top-1 match across M=1,4,5,8 & KL < 0.001 at T=0.7.
// ============================================================================
ARCJET_TEST(v18_two_level_w8_xe_accuracy_and_kl) {
  constexpr uint32_t V = 4096u;
  constexpr uint32_t H = 2048u;
  constexpr uint16_t gs = 32u;

  std::vector<uint32_t> outlier_cols(32u);
  for (uint32_t i = 0u; i < 32u; ++i) outlier_cols[i] = 17u + i * 61u;

  std::vector<float> W_f32, X_f32;
  generate_realistic_vocab_and_x(V, H, 8u, outlier_cols, 20261221u, W_f32, X_f32, 12.0f);

  std::vector<uint8_t> W8_pack;
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, H, W_f32.data(), W8_pack)
          .ok());

  arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
  cfg.V = V;
  cfg.H = H;
  cfg.K1 = 256u;
  cfg.K2 = 64u;
  cfg.max_k2 = 128u;
  cfg.top_outl = 32u;
  cfg.max_m = 8u;

  arcjet::xe::gemv::TwoLevelScreenedHead head;
  auto bres = head.build_from_w8_xe(W8_pack.data(), gs, cfg, outlier_cols.data(), 32u);
  ASSERT_TRUE(bres.ok());
  ASSERT_TRUE(head.is_initialized());

  // Compute exact full W8_XE reference logits for all 8 rows.
  std::vector<std::vector<float>> ref_logits(8u, std::vector<float>(V, 0.0f));
  std::vector<uint32_t> ref_argmax(8u, 0u);
  for (uint32_t m = 0u; m < 8u; ++m) {
    float best_v = -std::numeric_limits<float>::infinity();
    uint32_t best_id = 0u;
    for (uint32_t v = 0u; v < V; ++v) {
      const float val = ref_w8_xe_row_dot(W8_pack.data(), X_f32.data() + m * H, v, V, H, gs);
      ref_logits[m][v] = val;
      if (val > best_v) {
        best_v = val;
        best_id = v;
      }
    }
    ref_argmax[m] = best_id;
  }

  for (uint32_t M : {1u, 4u, 5u, 8u}) {
    std::vector<uint32_t> argmax_ids(M, arcjet::xe::gemv::kTwoLevelInvalidTokenId);
    std::vector<float> argmax_logits(M, 0.0f);
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> topk(static_cast<size_t>(M) * 64u);
    std::vector<uint32_t> topk_counts(M, 0u);

    arcjet::xe::gemv::TwoLevelHeadCpuOutput out{};
    out.argmax_ids = argmax_ids.data();
    out.argmax_logits = argmax_logits.data();
    out.topk = topk.data();
    out.topk_counts = topk_counts.data();
    out.topk_stride = 64u;

    auto sres = head.score_cpu_tmac(X_f32.data(), M, out);
    ASSERT_TRUE(sres.ok());

    std::vector<float> s1_scores(static_cast<size_t>(M) * V, 0.0f);
    ASSERT_TRUE(head.debug_stage1_scores(X_f32.data(), M, s1_scores.data()).ok());

    for (uint32_t m = 0u; m < M; ++m) {
      ASSERT_EQ(argmax_ids[m], ref_argmax[m]);
      ASSERT_EQ(topk_counts[m], 64u);
      ASSERT_EQ(topk[m * 64u].token_id, ref_argmax[m]);
      ASSERT_NEAR(argmax_logits[m], ref_logits[m][ref_argmax[m]], 1e-4);

      // Every candidate logit in Stage-3 output must match exact W8_XE!
      for (uint32_t c = 0u; c < topk_counts[m]; ++c) {
        const uint32_t tid = topk[m * 64u + c].token_id;
        ASSERT_TRUE(tid < V);
        ASSERT_NEAR(topk[m * 64u + c].logit, ref_logits[m][tid], 1e-4);
        if (c > 0u) {
          ASSERT_TRUE(topk[m * 64u + c - 1u].logit >= topk[m * 64u + c].logit);
        }
      }

      std::vector<float> s1_row(s1_scores.begin() + static_cast<std::ptrdiff_t>(m * V),
                                s1_scores.begin() + static_cast<std::ptrdiff_t>((m + 1u) * V));
      const SoftmaxKlStats kl =
          compute_hybrid_kl(ref_logits[m], s1_row, topk.data() + m * 64u, topk_counts[m], 0.7f);
      ASSERT_TRUE(kl.kl_hyb < 0.001);
      ASSERT_TRUE(kl.mass_captured > 0.995);
    }
  }

  // Verify forced_row_ids rescue: even the worst-scoring token must appear in Stage-3 candidates
  // with exact W8_XE logit (required for Leviathan-Chen sampled speculative verification).
  {
    std::vector<uint32_t> forced(4u, 0u);
    for (uint32_t m = 0u; m < 4u; ++m) {
      uint32_t worst = 0u;
      for (uint32_t v = 1u; v < V; ++v) {
        if (ref_logits[m][v] < ref_logits[m][worst]) worst = v;
      }
      forced[m] = worst;
    }
    std::vector<uint32_t> argmax_ids(4u, 0u);
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> topk(4u * 64u);
    std::vector<uint32_t> topk_counts(4u, 0u);
    arcjet::xe::gemv::TwoLevelHeadCpuOutput out{};
    out.argmax_ids = argmax_ids.data();
    out.topk = topk.data();
    out.topk_counts = topk_counts.data();
    out.topk_stride = 64u;
    arcjet::xe::gemv::TwoLevelHeadRunOptions opts{};
    opts.forced_row_ids = forced.data();
    ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), 4u, out, opts).ok());
    for (uint32_t m = 0u; m < 4u; ++m) {
      ASSERT_EQ(argmax_ids[m], ref_argmax[m]);
      bool found = false;
      for (uint32_t c = 0u; c < topk_counts[m]; ++c) {
        if (topk[m * 64u + c].token_id == forced[m]) {
          found = true;
          ASSERT_NEAR(topk[m * 64u + c].logit, ref_logits[m][forced[m]], 1e-4);
        }
      }
      ASSERT_TRUE(found);
    }
  }
}

// ============================================================================
// Test 2: Empirical outlier channel calibration strictly reduces Stage-1 score
// error & sampling KL vs. uncalibrated random channels.
// ============================================================================
ARCJET_TEST(v18_two_level_empirical_outlier_calibration) {
  constexpr uint32_t V = 2048u;
  constexpr uint32_t H = 2048u;
  constexpr uint16_t gs = 32u;
  constexpr uint32_t num_samples = 64u;

  // Ground-truth massive-activation channels disjoint from 0..31.
  // Realistic LLM massive activations have ~80-120x larger RMS than normal channels (crushing
  // normal channels to near-zero if uncalibrated INT8 activation quantization includes them).
  std::vector<uint32_t> true_outliers(32u);
  for (uint32_t i = 0u; i < 32u; ++i) true_outliers[i] = 100u + i * 59u;

  std::vector<float> W_f32, h_samples;
  generate_realistic_vocab_and_x(V, H, num_samples, true_outliers, 7777u, W_f32, h_samples, 24.0f);

  // Calibrate outlier channels empirically from activation RMS.
  auto cal = arcjet::xe::gemv::calibrate_outlier_channels(h_samples.data(), num_samples, H, 32u);
  ASSERT_TRUE(cal.ok());
  ASSERT_EQ(cal.value().size(), 32u);
  for (uint32_t i = 0u; i < 32u; ++i) {
    ASSERT_EQ(cal.value()[i], true_outliers[i]);
  }

  std::vector<uint8_t> W8_pack;
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, H, W_f32.data(), W8_pack)
          .ok());

  // Uncalibrated random/wrong outlier channels (0..31 -> zero overlap with true_outliers!).
  std::vector<uint32_t> bad_outliers(32u);
  std::iota(bad_outliers.begin(), bad_outliers.end(), 0u);

  arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
  cfg.V = V;
  cfg.H = H;
  cfg.K1 = 96u;
  cfg.K2 = 24u;
  cfg.max_k2 = 64u;
  cfg.top_outl = 32u;
  cfg.max_m = 8u;

  arcjet::xe::gemv::TwoLevelScreenedHead head;
  ASSERT_TRUE(head.build_from_w8_xe(W8_pack.data(), gs, cfg, bad_outliers.data(), 32u).ok());

  constexpr uint32_t M_eval = 8u;
  std::vector<std::vector<float>> ref_logits(M_eval, std::vector<float>(V, 0.0f));
  for (uint32_t m = 0u; m < M_eval; ++m) {
    for (uint32_t v = 0u; v < V; ++v) {
      ref_logits[m][v] =
          ref_w8_xe_row_dot(W8_pack.data(), h_samples.data() + m * H, v, V, H, gs);
    }
  }

  auto eval_head = [&](double& mean_s1_mse, double& mean_kl) {
    std::vector<float> s1(static_cast<size_t>(M_eval) * V, 0.0f);
    ASSERT_TRUE(head.debug_stage1_scores(h_samples.data(), M_eval, s1.data()).ok());
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> topk(static_cast<size_t>(M_eval) * 24u);
    std::vector<uint32_t> cnts(M_eval, 0u);
    arcjet::xe::gemv::TwoLevelHeadCpuOutput out{};
    out.topk = topk.data();
    out.topk_counts = cnts.data();
    out.topk_stride = 24u;
    ASSERT_TRUE(head.score_cpu_tmac(h_samples.data(), M_eval, out).ok());

    double mse_sum = 0.0;
    double kl_sum = 0.0;
    for (uint32_t m = 0u; m < M_eval; ++m) {
      double row_mse = 0.0;
      std::vector<float> s1_row(V);
      for (uint32_t v = 0u; v < V; ++v) {
        s1_row[v] = s1[m * V + v];
        const double d = static_cast<double>(s1_row[v]) - static_cast<double>(ref_logits[m][v]);
        row_mse += d * d;
      }
      mse_sum += row_mse / static_cast<double>(V);
      const SoftmaxKlStats st =
          compute_hybrid_kl(ref_logits[m], s1_row, topk.data() + m * 24u, cnts[m], 0.7f);
      kl_sum += st.kl_hyb;
    }
    mean_s1_mse = mse_sum / static_cast<double>(M_eval);
    mean_kl = kl_sum / static_cast<double>(M_eval);
  };

  double bad_mse = 0.0, bad_kl = 0.0;
  eval_head(bad_mse, bad_kl);

  // Recalibrate in-place with empirical h_final RMS outliers.
  ASSERT_TRUE(head.recalibrate_outliers(cal.value().data(), 32u).ok());

  double cal_mse = 0.0, cal_kl = 0.0;
  eval_head(cal_mse, cal_kl);

  ASSERT_TRUE(cal_mse < bad_mse);
  ASSERT_TRUE(cal_kl < bad_kl);
}

// ============================================================================
// Test 3: AVX2 T-MAC vs. portable scalar bit-exactness (`max_diff == 0.0f`)
// + Arrow Lake ring-core selection excluding L3-less LPE cores (`cpu14-15`).
// ============================================================================
ARCJET_TEST(v18_two_level_avx2_tmac_vs_scalar_bit_exact) {
  // 3a. Ring-core topology selection (explicit LPE exclusion on Arrow Lake 6P+8E+2LPE).
  {
    const std::vector<int> p_cpus = {0, 1, 2, 3, 4, 5};
    const std::vector<int> atom_cpus = {6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const std::vector<int> l3_shared = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    const auto ring = arcjet::xe::gemv::select_ring_core_cpus(p_cpus, atom_cpus, l3_shared);
    ASSERT_EQ(ring.size(), 14u);
    for (int i = 0; i < 14; ++i) ASSERT_EQ(ring[static_cast<size_t>(i)], i);
    for (int c : ring) {
      ASSERT_TRUE(c != 14 && c != 15);
    }

    // Container fallback when L3 sysfs is hidden: 6P + 10 atom still drops trailing 2 LPE cores.
    const auto ring_fb = arcjet::xe::gemv::select_ring_core_cpus(p_cpus, atom_cpus, {});
    ASSERT_EQ(ring_fb.size(), 14u);
    for (int c : ring_fb) {
      ASSERT_TRUE(c != 14 && c != 15);
    }

    // L3-only fallback when /sys/devices/cpu_core/cpus is absent: still keeps only L3-shared
    // ring cores (0..13) and excludes off-L3 LPE cores (14-15).
    const auto ring_l3_only = arcjet::xe::gemv::select_ring_core_cpus({}, {}, l3_shared);
    ASSERT_EQ(ring_l3_only.size(), 14u);
    for (int i = 0; i < 14; ++i) ASSERT_EQ(ring_l3_only[static_cast<size_t>(i)], i);
    for (int c : ring_l3_only) {
      ASSERT_TRUE(c != 14 && c != 15);
    }

    const auto detected = arcjet::xe::gemv::detect_ring_core_cpus();
    ASSERT_TRUE(!detected.empty());
  }

  // 3b. Bit-exactness between default (AVX2 T-MAC on x86_64) and force_scalar across both
  // aligned (V=1024, H=2048, g32) and non-aligned/g128 (V=523, H=640, g128) shapes.
  struct ShapeCase {
    uint32_t V;
    uint32_t H;
    uint16_t gs;
    uint32_t M;
  };
  const ShapeCase cases[] = {
      {1024u, 2048u, 32u, 1u},
      {1024u, 2048u, 32u, 5u},
      {523u, 640u, 128u, 8u},
  };

  for (const auto& tc : cases) {
    std::vector<uint32_t> ocols(32u);
    for (uint32_t i = 0u; i < 32u; ++i) ocols[i] = i * (tc.H / 32u);

    std::vector<float> W_f32, X_f32;
    generate_realistic_vocab_and_x(tc.V, tc.H, tc.M, ocols, 3300u + tc.V + tc.M, W_f32, X_f32,
                                   10.0f);
    std::vector<uint8_t> W8_pack;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, tc.gs, tc.V, tc.H,
                                                 W_f32.data(), W8_pack)
                    .ok());

    arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
    cfg.V = tc.V;
    cfg.H = tc.H;
    cfg.K1 = 128u;
    cfg.K2 = 32u;
    cfg.max_k2 = 64u;
    cfg.top_outl = 32u;
    cfg.max_m = 16u;

    arcjet::xe::gemv::TwoLevelScreenedHead head;
    ASSERT_TRUE(head.build_from_w8_xe(W8_pack.data(), tc.gs, cfg, ocols.data(), 32u).ok());

    std::vector<float> s1_fast(static_cast<size_t>(tc.M) * tc.V, 0.0f);
    std::vector<float> s1_scalar(static_cast<size_t>(tc.M) * tc.V, 0.0f);
    ASSERT_TRUE(head.debug_stage1_scores(X_f32.data(), tc.M, s1_fast.data(), false).ok());
    ASSERT_TRUE(head.debug_stage1_scores(X_f32.data(), tc.M, s1_scalar.data(), true).ok());

    float max_diff_s1 = 0.0f;
    for (size_t i = 0u; i < s1_fast.size(); ++i) {
      max_diff_s1 = std::max(max_diff_s1, std::fabs(s1_fast[i] - s1_scalar[i]));
    }
    ASSERT_EQ(max_diff_s1, 0.0f);

    std::vector<uint32_t> arg_fast(tc.M), arg_scalar(tc.M);
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> topk_fast(tc.M * 32u);
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> topk_scalar(tc.M * 32u);
    std::vector<uint32_t> cnt_fast(tc.M), cnt_scalar(tc.M);

    arcjet::xe::gemv::TwoLevelHeadCpuOutput out_fast{};
    out_fast.argmax_ids = arg_fast.data();
    out_fast.topk = topk_fast.data();
    out_fast.topk_counts = cnt_fast.data();
    out_fast.topk_stride = 32u;

    arcjet::xe::gemv::TwoLevelHeadCpuOutput out_scalar{};
    out_scalar.argmax_ids = arg_scalar.data();
    out_scalar.topk = topk_scalar.data();
    out_scalar.topk_counts = cnt_scalar.data();
    out_scalar.topk_stride = 32u;

    arcjet::xe::gemv::TwoLevelHeadRunOptions opt_fast{};
    opt_fast.force_scalar = false;
    arcjet::xe::gemv::TwoLevelHeadRunOptions opt_scalar{};
    opt_scalar.force_scalar = true;

    ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), tc.M, out_fast, opt_fast).ok());
    ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), tc.M, out_scalar, opt_scalar).ok());

    float max_diff_s3 = 0.0f;
    for (uint32_t m = 0u; m < tc.M; ++m) {
      ASSERT_EQ(arg_fast[m], arg_scalar[m]);
      ASSERT_EQ(cnt_fast[m], cnt_scalar[m]);
      for (uint32_t c = 0u; c < cnt_fast[m]; ++c) {
        ASSERT_EQ(topk_fast[m * 32u + c].token_id, topk_scalar[m * 32u + c].token_id);
        max_diff_s3 = std::max(
            max_diff_s3, std::fabs(topk_fast[m * 32u + c].logit - topk_scalar[m * 32u + c].logit));
      }
    }
    ASSERT_EQ(max_diff_s3, 0.0f);
  }
}

// ============================================================================
// Test 4: `MTP_SCREEN_V` (`V=16384` subset mapped via `subset_ids`) backed by
// `W4_XE` -> asserts 100% top-3 agreement with full `W4_XE` subset head.
// ============================================================================
ARCJET_TEST(v18_two_level_mtp_screen_v_subset_w4_xe) {
  constexpr uint32_t V = arcjet::xe::gemv::kTwoLevelDraftScreenV;  // 16384
  constexpr uint32_t H = 2048u;
  constexpr uint16_t gs = 32u;
  constexpr uint32_t M = 4u;

  std::vector<uint32_t> outlier_cols(32u);
  for (uint32_t i = 0u; i < 32u; ++i) outlier_cols[i] = 11u + i * 63u;

  std::vector<float> W_f32, X_f32;
  generate_realistic_vocab_and_x(V, H, M, outlier_cols, 40961u, W_f32, X_f32, 10.0f);

  std::vector<uint8_t> W4_pack;
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, gs, V, H, W_f32.data(), W4_pack)
          .ok());

  // Non-trivial subset_ids mapping logical draft rows [0..16383] to full vocabulary IDs.
  std::vector<uint32_t> subset_ids(V);
  for (uint32_t r = 0u; r < V; ++r) {
    subset_ids[r] = r * 15u + 7u;  // strictly < 248320 and unique
  }

  arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
  cfg.V = V;
  cfg.H = H;
  cfg.K1 = arcjet::xe::gemv::kTwoLevelDraftK1;  // 512
  cfg.K2 = arcjet::xe::gemv::kTwoLevelDraftK2;  // 32
  cfg.max_k2 = 64u;
  cfg.top_outl = 32u;
  cfg.max_m = M;
  cfg.build_gpu_plane = false;

  arcjet::xe::gemv::TwoLevelScreenedHead draft_head;
  ASSERT_TRUE(draft_head
                  .build_from_w4_xe(W4_pack.data(), gs, /*has_zero_point=*/false, cfg,
                                    outlier_cols.data(), 32u, nullptr, subset_ids.data(), V)
                  .ok());

  // Verify ~14 MB compact host footprint for MTP_SCREEN_V=16384.
  ASSERT_TRUE(draft_head.total_host_bytes() > 10ULL * 1024 * 1024);
  ASSERT_TRUE(draft_head.total_host_bytes() < 24ULL * 1024 * 1024);

  std::vector<uint32_t> argmax_ids(M);
  std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> topk(M * 32u);
  std::vector<uint32_t> topk_counts(M);
  arcjet::xe::gemv::TwoLevelHeadCpuOutput out{};
  out.argmax_ids = argmax_ids.data();
  out.topk = topk.data();
  out.topk_counts = topk_counts.data();
  out.topk_stride = 32u;

  ASSERT_TRUE(draft_head.score_cpu_tmac(X_f32.data(), M, out).ok());

  for (uint32_t m = 0u; m < M; ++m) {
    // Compute exact full W4_XE subset top-3.
    struct Pair {
      float logit;
      uint32_t tok;
    };
    std::vector<Pair> exact(V);
    for (uint32_t r = 0u; r < V; ++r) {
      exact[r] = {ref_w4_xe_row_dot(W4_pack.data(), X_f32.data() + m * H, r, V, H, gs, false),
                  subset_ids[r]};
    }
    std::partial_sort(exact.begin(), exact.begin() + 3, exact.end(),
                      [](const Pair& a, const Pair& b) {
                        return (a.logit != b.logit) ? (a.logit > b.logit) : (a.tok < b.tok);
                      });

    ASSERT_EQ(argmax_ids[m], exact[0].tok);
    ASSERT_TRUE(topk_counts[m] >= 3u);
    for (uint32_t k = 0u; k < 3u; ++k) {
      ASSERT_EQ(topk[m * 32u + k].token_id, exact[k].tok);
      ASSERT_NEAR(topk[m * 32u + k].logit, exact[k].logit, 1e-4);
    }
  }
}

// ============================================================================
// Test 5: OpenCL C host-emulation parity test for GPU Stage-1/2/3 kernels
// matching CPU oracle (`max_err < 1e-4`, `100%` top-1 agreement) on both
// `W8_XE` (`K2=16` & `K2=96`) and `W4_XE` (with `subset_ids` and `has_zp`).
// ============================================================================
ARCJET_TEST(v18_two_level_opencl_host_emulation_parity) {
  // 5a. W8_XE parity across M=1, 5, 8 (testing both K2 <= 64 and K2 = 96 > 64 + forced_row_ids +
  //     scatter output!).
  {
    constexpr uint32_t V = 512u;
    constexpr uint32_t H = 512u;
    constexpr uint16_t gs = 32u;

    std::vector<uint32_t> ocols(32u);
    for (uint32_t i = 0u; i < 32u; ++i) ocols[i] = 5u + i * 15u;

    std::vector<float> W_f32, X_f32;
    generate_realistic_vocab_and_x(V, H, 8u, ocols, 55101u, W_f32, X_f32, 10.0f);
    std::vector<uint8_t> W8_pack;
    ASSERT_TRUE(
        arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, H, W_f32.data(),
                                         W8_pack)
            .ok());

    arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
    cfg.V = V;
    cfg.H = H;
    cfg.K1 = 128u;
    cfg.K2 = 32u;
    cfg.max_k2 = 128u;
    cfg.top_outl = 32u;
    cfg.max_m = 8u;
    cfg.build_gpu_plane = true;

    arcjet::xe::gemv::TwoLevelScreenedHead head;
    ASSERT_TRUE(head.build_from_w8_xe(W8_pack.data(), gs, cfg, ocols.data(), 32u).ok());
    ASSERT_TRUE(arcjet::xe::gemv::two_level_head_packed_device_bytes(head.packed_host()) > 0u);
    ASSERT_TRUE(arcjet::xe::gemv::two_level_head_gpu_scratch_bytes(V, H, 8u, 256u, 128u) > 0u);

    for (uint32_t M : {1u, 5u, 8u}) {
      const uint32_t k2 = (M == 5u) ? 96u : 32u;  // exercise K2 > 64 (sampled 128 path)!
      std::vector<uint32_t> forced(M);
      for (uint32_t m = 0u; m < M; ++m) forced[m] = V - 1u - m;

      std::vector<float> cpu_s1(static_cast<size_t>(M) * V, 0.0f);
      ASSERT_TRUE(head.debug_stage1_scores(X_f32.data(), M, cpu_s1.data()).ok());

      std::vector<uint32_t> cpu_argmax(M);
      std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> cpu_topk(static_cast<size_t>(M) * k2);
      std::vector<uint32_t> cpu_counts(M);
      arcjet::xe::gemv::TwoLevelHeadCpuOutput cpu_out{};
      cpu_out.argmax_ids = cpu_argmax.data();
      cpu_out.topk = cpu_topk.data();
      cpu_out.topk_counts = cpu_counts.data();
      cpu_out.topk_stride = k2;
      arcjet::xe::gemv::TwoLevelHeadRunOptions ropts{};
      ropts.k2_override = k2;
      ropts.forced_row_ids = forced.data();
      ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), M, cpu_out, ropts).ok());

      const auto gpu = v18_two_level_emu::run_two_level_gpu_emu(
          head.packed_host(), arcjet::ArcjetDType::W8_XE, gs, false, W8_pack.data(), X_f32.data(),
          M, cfg.K1, k2, forced.data(), /*do_scatter=*/(M == 1u), V);

      // Stage-1 parity between GPU OpenCL C kernel and CPU oracle.
      float max_s1_err = 0.0f;
      for (size_t i = 0u; i < cpu_s1.size(); ++i) {
        max_s1_err = std::max(max_s1_err, std::fabs(gpu.s1_scores[i] - cpu_s1[i]));
      }
      ASSERT_TRUE(max_s1_err < 1e-4f);

      for (uint32_t m = 0u; m < M; ++m) {
        ASSERT_EQ(gpu.argmax_ids[m], cpu_argmax[m]);
        ASSERT_EQ(gpu.cand_ids[m * k2], cpu_topk[m * k2].token_id);
        ASSERT_NEAR(gpu.cand_logits[m * k2], cpu_topk[m * k2].logit, 1e-4);

        // Verify forced row present in GPU output with exact W8_XE logit.
        bool found_forced = false;
        const float ref_f = ref_w8_xe_row_dot(W8_pack.data(), X_f32.data() + m * H, forced[m], V,
                                              H, gs);
        for (uint32_t c = 0u; c < k2; ++c) {
          const uint32_t tid = gpu.cand_ids[m * k2 + c];
          ASSERT_TRUE(tid < V);
          const float ref_v = ref_w8_xe_row_dot(W8_pack.data(), X_f32.data() + m * H, tid, V, H, gs);
          ASSERT_NEAR(gpu.cand_logits[m * k2 + c], ref_v, 1e-4);
          if (tid == forced[m]) {
            found_forced = true;
            ASSERT_EQ(f32_bits(gpu.cand_logits[m * k2 + c]), f32_bits(ref_f));
          }
        }
        ASSERT_TRUE(found_forced);
        if (M == 1u) {
          ASSERT_EQ(f32_bits(gpu.scatter_logits[forced[0]]), f32_bits(ref_f));
          ASSERT_NEAR(gpu.scatter_logits[gpu.argmax_ids[0]], cpu_topk[0].logit, 1e-4);
        }
      }
    }
  }

  // 5b. W4_XE GPU host-emulation parity (both symmetric and asymmetric zero-point + subset_ids).
  for (bool has_zp : {false, true}) {
    constexpr uint32_t V = 256u;
    constexpr uint32_t H = 512u;
    constexpr uint16_t gs = 32u;
    constexpr uint32_t M = 4u;

    std::vector<uint32_t> ocols(32u);
    for (uint32_t i = 0u; i < 32u; ++i) ocols[i] = 3u + i * 15u;
    std::vector<uint32_t> subset_ids(V);
    for (uint32_t r = 0u; r < V; ++r) subset_ids[r] = 1000u + r * 7u;

    std::vector<float> W_f32, X_f32;
    generate_realistic_vocab_and_x(V, H, M, ocols, has_zp ? 9002u : 9001u, W_f32, X_f32, 9.0f);

    std::vector<uint8_t> W4_pack;
    if (!has_zp) {
      ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W4_XE, gs, V, H,
                                                   W_f32.data(), W4_pack)
                      .ok());
    } else {
      // Pack explicit asymmetric W4_XE with zero-point plane.
      const uint32_t num_kg = H / gs;
      std::vector<uint8_t> q_nk(static_cast<size_t>(V) * H, 0u);
      std::vector<uint16_t> sc_ng(static_cast<size_t>(V) * num_kg, 0u);
      std::vector<uint16_t> zp_ng(static_cast<size_t>(V) * num_kg, 0u);
      for (uint32_t r = 0u; r < V; ++r) {
        for (uint32_t kg = 0u; kg < num_kg; ++kg) {
          float lo = W_f32[r * H + kg * gs];
          float hi = lo;
          for (uint32_t i = 1u; i < gs; ++i) {
            lo = std::min(lo, W_f32[r * H + kg * gs + i]);
            hi = std::max(hi, W_f32[r * H + kg * gs + i]);
          }
          const float sc = (hi > lo + 1e-8f) ? ((hi - lo) / 15.0f) : 0.0f;
          // Encode via pack_w4_xe_quantized (zp_bias = -lo so q*sc - zp_bias = q*sc + lo).
          const uint16_t sc_h = f32_to_fp16_host(sc);
          const uint16_t zp_h = f32_to_fp16_host(-lo);
          sc_ng[r * num_kg + kg] = sc_h;
          zp_ng[r * num_kg + kg] = zp_h;
          const float sc_q = fp16_to_f32_host(sc_h);
          const float lo_q = -fp16_to_f32_host(zp_h);
          for (uint32_t i = 0u; i < gs; ++i) {
            const float qf =
                (sc_q > 1e-12f)
                    ? std::clamp(std::nearbyint((W_f32[r * H + kg * gs + i] - lo_q) / sc_q), 0.0f,
                                 15.0f)
                    : 0.0f;
            q_nk[r * H + kg * gs + i] = static_cast<uint8_t>(qf);
          }
        }
      }
      ASSERT_TRUE(arcjet::pack::pack_w4_xe_quantized(V, H, gs, q_nk.data(), sc_ng.data(),
                                                     zp_ng.data(), W4_pack)
                      .ok());
    }

    arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
    cfg.V = V;
    cfg.H = H;
    cfg.K1 = 64u;
    cfg.K2 = 16u;
    cfg.max_k2 = 32u;
    cfg.top_outl = 32u;
    cfg.max_m = M;
    cfg.build_gpu_plane = true;

    arcjet::xe::gemv::TwoLevelScreenedHead head;
    ASSERT_TRUE(head.build_from_w4_xe(W4_pack.data(), gs, has_zp, cfg, ocols.data(), 32u, nullptr,
                                      subset_ids.data(), V)
                    .ok());

    std::vector<uint32_t> cpu_argmax(M);
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> cpu_topk(M * 16u);
    arcjet::xe::gemv::TwoLevelHeadCpuOutput cpu_out{};
    cpu_out.argmax_ids = cpu_argmax.data();
    cpu_out.topk = cpu_topk.data();
    cpu_out.topk_stride = 16u;
    ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), M, cpu_out).ok());

    const auto gpu = v18_two_level_emu::run_two_level_gpu_emu(
        head.packed_host(), arcjet::ArcjetDType::W4_XE, gs, has_zp, W4_pack.data(), X_f32.data(), M,
        cfg.K1, cfg.K2);

    for (uint32_t m = 0u; m < M; ++m) {
      ASSERT_EQ(gpu.argmax_ids[m], cpu_argmax[m]);
      ASSERT_EQ(gpu.cand_ids[m * 16u], cpu_topk[m * 16u].token_id);
      ASSERT_NEAR(gpu.cand_logits[m * 16u], cpu_topk[m * 16u].logit, 1e-4);
    }
  }

  // 5c. Layer boundary guard (CODING_STANDARDS.md §5.1): ZERO Qwen4 symbols in new gemv files.
  {
    const char* files[] = {
        ARCJET_SOURCE_DIR "/src/kernels/xe/gemv/xe_two_level_head.h",
        ARCJET_SOURCE_DIR "/src/kernels/xe/gemv/xe_two_level_head.cpp",
        ARCJET_SOURCE_DIR "/src/kernels/xe/gemv/xe_screened_lm_head.cl",
    };
    for (const char* path : files) {
      std::ifstream ifs(path);
      ASSERT_TRUE(ifs.is_open());
      std::ostringstream oss;
      oss << ifs.rdbuf();
      std::string content = oss.str();
      std::transform(content.begin(), content.end(), content.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      ASSERT_TRUE(content.find("qwen4") == std::string::npos);
    }
  }
}

// ============================================================================
// Test 6: Resource & bounds test — zero steady-state heap allocations,
// M=0 / K1 > V / K2 > K1 edge clamping, ADR-0003 >= 6 GiB headroom guard,
// env backend selector, and clean error on invalid inputs.
// ============================================================================
ARCJET_TEST(v18_two_level_resource_bounds_zero_alloc_and_guards) {
  // 6a. Env backend selector (`ARCJET_LM_HEAD_2LVL=1|cpu|gpu|0`)
  unsetenv("ARCJET_LM_HEAD_2LVL");
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::lm_head_two_level_backend()),
            static_cast<int>(arcjet::xe::gemv::TwoLevelHeadBackend::Auto));
  setenv("ARCJET_LM_HEAD_2LVL", "0", 1);
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::lm_head_two_level_backend()),
            static_cast<int>(arcjet::xe::gemv::TwoLevelHeadBackend::Disabled));
  setenv("ARCJET_LM_HEAD_2LVL", "cpu", 1);
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::lm_head_two_level_backend()),
            static_cast<int>(arcjet::xe::gemv::TwoLevelHeadBackend::CpuTmac));
  setenv("ARCJET_LM_HEAD_2LVL", "gpu", 1);
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::lm_head_two_level_backend()),
            static_cast<int>(arcjet::xe::gemv::TwoLevelHeadBackend::GpuXe));
  setenv("ARCJET_LM_HEAD_2LVL", "1", 1);
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::lm_head_two_level_backend()),
            static_cast<int>(arcjet::xe::gemv::TwoLevelHeadBackend::Auto));
  unsetenv("ARCJET_LM_HEAD_2LVL");

  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::resolve_two_level_backend(
                arcjet::xe::gemv::TwoLevelHeadBackend::Auto, true, true)),
            static_cast<int>(arcjet::xe::gemv::TwoLevelHeadBackend::CpuTmac));
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::resolve_two_level_backend(
                arcjet::xe::gemv::TwoLevelHeadBackend::Auto, false, true)),
            static_cast<int>(arcjet::xe::gemv::TwoLevelHeadBackend::GpuXe));
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::resolve_two_level_backend(
                arcjet::xe::gemv::TwoLevelHeadBackend::Auto, true, false)),
            static_cast<int>(arcjet::xe::gemv::TwoLevelHeadBackend::CpuTmac));
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::resolve_two_level_backend(
                arcjet::xe::gemv::TwoLevelHeadBackend::GpuXe, true, false)),
            static_cast<int>(arcjet::xe::gemv::TwoLevelHeadBackend::Disabled));
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::resolve_two_level_backend(
                arcjet::xe::gemv::TwoLevelHeadBackend::CpuTmac, true, false)),
            static_cast<int>(arcjet::xe::gemv::TwoLevelHeadBackend::CpuTmac));

  // v1.8 perf-boost: Load-time backend planner (`Auto` prefers `CpuTmac` on AVX2/FMA/F16C or
  // CPU-only hosts and skips building/uploading the ~240 MiB GPU sidecar; falls back cleanly to
  // `GpuXe` only on non-AVX2 GPU hosts; explicit `cpu`/`gpu`/`0` always honored).
  using arcjet::xe::gemv::TwoLevelHeadBackend;
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::plan_two_level_load_backend(
                TwoLevelHeadBackend::Auto, /*host_has_avx2=*/true, /*gpu_available=*/true)),
            static_cast<int>(TwoLevelHeadBackend::CpuTmac));
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::plan_two_level_load_backend(
                TwoLevelHeadBackend::Auto, /*host_has_avx2=*/true, /*gpu_available=*/false)),
            static_cast<int>(TwoLevelHeadBackend::CpuTmac));
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::plan_two_level_load_backend(
                TwoLevelHeadBackend::Auto, /*host_has_avx2=*/false, /*gpu_available=*/false)),
            static_cast<int>(TwoLevelHeadBackend::CpuTmac));
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::plan_two_level_load_backend(
                TwoLevelHeadBackend::Auto, /*host_has_avx2=*/false, /*gpu_available=*/true)),
            static_cast<int>(TwoLevelHeadBackend::GpuXe));
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::plan_two_level_load_backend(
                TwoLevelHeadBackend::CpuTmac, /*host_has_avx2=*/false, /*gpu_available=*/true)),
            static_cast<int>(TwoLevelHeadBackend::CpuTmac));
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::plan_two_level_load_backend(
                TwoLevelHeadBackend::GpuXe, /*host_has_avx2=*/true, /*gpu_available=*/true)),
            static_cast<int>(TwoLevelHeadBackend::GpuXe));
  ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::plan_two_level_load_backend(
                TwoLevelHeadBackend::Disabled, /*host_has_avx2=*/true, /*gpu_available=*/true)),
            static_cast<int>(TwoLevelHeadBackend::Disabled));
  {
    arcjet::xe::gemv::TwoLevelScreenedHead probe_head;
    ASSERT_EQ(arcjet::xe::gemv::two_level_head_host_has_avx2(), probe_head.cpu_avx2_available());
  }

  // 6b. Invalid input guards
  {
    arcjet::xe::gemv::TwoLevelScreenedHead head;
    arcjet::xe::gemv::TwoLevelHeadCpuOutput out{};
    ASSERT_EQ(static_cast<int>(head.score_cpu_tmac(nullptr, 1u, out).error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));

    uint8_t dummy[64] = {};
    arcjet::xe::gemv::TwoLevelHeadConfig bad{};
    ASSERT_EQ(static_cast<int>(head.build_from_w8_xe(nullptr, 32u, bad).error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
    bad.V = 64u;
    bad.H = 256u;
    ASSERT_EQ(static_cast<int>(head.build_from_w8_xe(dummy, 64u, bad).error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
    bad.top_outl = 33u;
    ASSERT_EQ(static_cast<int>(head.build_from_w8_xe(dummy, 32u, bad).error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
    bad.top_outl = 32u;
    bad.max_m = 17u;
    ASSERT_EQ(static_cast<int>(head.build_from_w8_xe(dummy, 32u, bad).error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
    bad.max_m = 4u;
    const uint32_t dup_cols[2] = {5u, 5u};
    bad.top_outl = 2u;
    ASSERT_EQ(
        static_cast<int>(head.build_from_w8_xe(dummy, 32u, bad, dup_cols, 2u).error()),
        static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
    const uint32_t oob_cols[2] = {5u, 256u};
    ASSERT_EQ(
        static_cast<int>(head.build_from_w8_xe(dummy, 32u, bad, oob_cols, 2u).error()),
        static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));

    // ADR-0003 >= 6 GiB headroom guard rejects cleanly with OUT_OF_MEMORY
    bad.mem_available_override_bytes = 6ULL * 1024 * 1024 * 1024;
    ASSERT_EQ(static_cast<int>(head.build_from_w8_xe(dummy, 32u, bad).error()),
              static_cast<int>(arcjet::ErrorCode::OUT_OF_MEMORY));
  }

  // 6c. Edge clamping (M=0, K1 > V, K2 > K1), all-tie adversarial input & ZERO steady-state allocs!
  {
    constexpr uint32_t V = 96u;
    constexpr uint32_t H = 512u;
    constexpr uint16_t gs = 32u;
    std::vector<float> W_f32(static_cast<size_t>(V) * H, 0.0f);
    std::vector<float> X_f32(4u * H, 0.25f);
    for (uint32_t r = 0u; r < V; ++r) {
      for (uint32_t k = 0u; k < H; ++k) {
        W_f32[r * H + k] = (r == 42u) ? 0.1f : 0.01f * std::sin(static_cast<float>(r * 13u + k));
      }
    }
    std::vector<uint8_t> W8_pack;
    ASSERT_TRUE(
        arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, H, W_f32.data(),
                                         W8_pack)
            .ok());

    arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
    cfg.V = V;
    cfg.H = H;
    cfg.K1 = 4096u;  // K1 > V -> must clamp to V=96
    cfg.K2 = 128u;   // K2 > K1_clamped -> must clamp to 96
    cfg.max_k2 = 128u;
    cfg.top_outl = 16u;
    cfg.max_m = 4u;

    arcjet::xe::gemv::TwoLevelScreenedHead head;
    ASSERT_TRUE(head.build_from_w8_xe(W8_pack.data(), gs, cfg).ok());

    std::vector<uint32_t> argmax_ids(4u, 0u);
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> topk(4u * 128u);
    std::vector<uint32_t> topk_counts(4u, 0u);
    std::vector<float> scatter(4u * V, 0.0f);

    arcjet::xe::gemv::TwoLevelHeadCpuOutput out{};
    out.argmax_ids = argmax_ids.data();
    out.topk = topk.data();
    out.topk_counts = topk_counts.data();
    out.topk_stride = 128u;
    out.full_logits_scatter = scatter.data();
    out.scatter_vocab_stride = V;

    // Warm up once before measuring zero steady-state allocations.
    ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), 4u, out).ok());

    {
      ScopedAllocCounter allocs;
      // M=0 clean no-op
      ASSERT_TRUE(head.score_cpu_tmac(nullptr, 0u, out).ok());
      // K1 > V and K2 > K1 edge clamping
      arcjet::xe::gemv::TwoLevelHeadRunOptions opts{};
      opts.k1_override = 5000u;
      opts.k2_override = 9000u;
      ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), 4u, out, opts).ok());
      // K2 > K1 explicit small override
      opts.k1_override = 24u;
      opts.k2_override = 64u;
      ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), 4u, out, opts).ok());
      ASSERT_EQ(allocs.count(), 0ULL);
    }

    for (uint32_t m = 0u; m < 4u; ++m) {
      ASSERT_EQ(argmax_ids[m], 42u);
      ASSERT_EQ(topk_counts[m], 24u);
    }

    // M > max_m -> INVALID_ARGUMENT
    ASSERT_EQ(static_cast<int>(head.score_cpu_tmac(X_f32.data(), 5u, out).error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
    // topk_stride too small -> INVALID_ARGUMENT
    out.topk_stride = 4u;
    arcjet::xe::gemv::TwoLevelHeadRunOptions opts{};
    opts.k1_override = 24u;
    opts.k2_override = 16u;
    ASSERT_EQ(static_cast<int>(head.score_cpu_tmac(X_f32.data(), 1u, out, opts).error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
  }

  // 6d. Adversarial all-zero (all-tie) matrix: histogram tie-splitting must not crash or alloc.
  {
    constexpr uint32_t V = 256u;
    constexpr uint32_t H = 256u;
    std::vector<float> W_zero(static_cast<size_t>(V) * H, 0.0f);
    std::vector<float> X_one(2u * H, 1.0f);
    std::vector<uint8_t> W8_pack;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, 32u, V, H,
                                                 W_zero.data(), W8_pack)
                    .ok());

    arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
    cfg.V = V;
    cfg.H = H;
    cfg.K1 = 32u;
    cfg.K2 = 8u;
    cfg.max_k2 = 16u;
    cfg.top_outl = 8u;
    cfg.max_m = 2u;
    arcjet::xe::gemv::TwoLevelScreenedHead head;
    ASSERT_TRUE(head.build_from_w8_xe(W8_pack.data(), 32u, cfg).ok());

    std::vector<uint32_t> argmax_ids(2u, 999u);
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> topk(2u * 8u);
    std::vector<uint32_t> counts(2u, 0u);
    arcjet::xe::gemv::TwoLevelHeadCpuOutput out{};
    out.argmax_ids = argmax_ids.data();
    out.topk = topk.data();
    out.topk_counts = counts.data();
    out.topk_stride = 8u;
    {
      ScopedAllocCounter allocs;
      ASSERT_TRUE(head.score_cpu_tmac(X_one.data(), 2u, out).ok());
      ASSERT_EQ(allocs.count(), 0ULL);
    }
    for (uint32_t m = 0u; m < 2u; ++m) {
      ASSERT_TRUE(argmax_ids[m] < V);
      ASSERT_EQ(counts[m], 8u);
    }
  }

  // 6e. Review 1 regression tests:
  //   - `forced_row_ids` overflow edge (`cnt == cap`, low-scoring forced_id at end of vocab) on CPU
  //     (forces Stage-1 saturation by setting V=4608 > K1+4096 with all-tie rows before forced_id).
  //   - GPU `lm_head_two_level_gpu_f32` K2 > 128 clamping (must NOT return INVALID_ARGUMENT!).
  //   - Multi-thread concurrent `score_cpu_tmac` serialization safety (zero race / deadlock).
  {
    // GPU K2 > 128 clamping check (M=0 -> Ok, K2=0 -> INVALID_ARGUMENT, K2=256 -> clamped, reaches
    // UNSUPPORTED on CPU-only macOS build instead of INVALID_ARGUMENT).
    arcjet::xe::XeExecContext empty_exec{};
    arcjet::xe::gemv::TwoLevelHeadMatrixView dummy_view{};
    dummy_view.w_full.dtype = arcjet::ArcjetDType::W8_XE;
    dummy_view.w_full.group_size = 32u;
    arcjet::xe::gemv::TwoLevelHeadGpuScratch dummy_scratch{};
    ASSERT_TRUE(arcjet::xe::gemv::lm_head_two_level_gpu_f32(empty_exec, dummy_view, nullptr, 0u,
                                                            64u, 32u, dummy_scratch, nullptr,
                                                            nullptr)
                    .ok());
    ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::lm_head_two_level_gpu_f32(
                                   empty_exec, dummy_view, nullptr, 1u, 64u, 0u, dummy_scratch,
                                   nullptr, nullptr)
                                   .error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
#ifdef ARCJET_ENABLE_GPU
    ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::lm_head_two_level_gpu_f32(
                                   empty_exec, dummy_view, nullptr, 1u, 64u, 256u, dummy_scratch,
                                   nullptr, nullptr)
                                   .error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
#else
    ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::lm_head_two_level_gpu_f32(
                                   empty_exec, dummy_view, nullptr, 1u, 64u, 256u, dummy_scratch,
                                   nullptr, nullptr)
                                   .error()),
              static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
#endif

    // Forced row ID overflow edge: V = 4200, K1 = 64 -> s1_cand_cap = 4160 < V.
    // Rows 0..4159 (exactly 4,160 rows!) have positive weight so Stage-1 hits cnt == cap = 4160
    // BEFORE v = 4199, while rows 4160..4199 have negative weight and forced_id = 4199!
    // Verify BOTH CPU and GPU keep forced_id = 4199 in Stage-1 survivors AND Stage-3 exact output!
    constexpr uint32_t Vf = 4200u;
    constexpr uint32_t Hf = 256u;
    std::vector<float> Wf(static_cast<size_t>(Vf) * Hf, -0.20f);
    for (uint32_t r = 0u; r < 4160u; ++r) {
      for (uint32_t k = 0u; k < Hf; ++k) {
        Wf[static_cast<size_t>(r) * Hf + k] = (r == 10u) ? 0.20f : 0.05f;
      }
    }
    std::vector<float> Xf(2u * Hf, 1.0f);
    std::vector<uint8_t> W8f;
    ASSERT_TRUE(
        arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, 32u, Vf, Hf, Wf.data(), W8f)
            .ok());

    arcjet::xe::gemv::TwoLevelHeadConfig cf{};
    cf.V = Vf;
    cf.H = Hf;
    cf.K1 = 64u;
    cf.K2 = 16u;
    cf.max_k2 = 32u;
    cf.top_outl = 8u;
    cf.max_m = 2u;
    cf.build_gpu_plane = true;

    arcjet::xe::gemv::TwoLevelScreenedHead head_f;
    ASSERT_TRUE(head_f.build_from_w8_xe(W8f.data(), 32u, cf).ok());

    const uint32_t forced_ids[2] = {Vf - 1u, Vf - 1u};
    std::vector<uint32_t> argmax_f(2u, 0u);
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> topk_f(2u * 16u);
    std::vector<uint32_t> cnt_f(2u, 0u);
    arcjet::xe::gemv::TwoLevelHeadCpuOutput out_f{};
    out_f.argmax_ids = argmax_f.data();
    out_f.topk = topk_f.data();
    out_f.topk_counts = cnt_f.data();
    out_f.topk_stride = 16u;
    arcjet::xe::gemv::TwoLevelHeadRunOptions opt_f{};
    opt_f.forced_row_ids = forced_ids;
    ASSERT_TRUE(head_f.score_cpu_tmac(Xf.data(), 2u, out_f, opt_f).ok());

    const float ref_forced = ref_w8_xe_row_dot(W8f.data(), Xf.data(), Vf - 1u, Vf, Hf, 32u);
    for (uint32_t m = 0u; m < 2u; ++m) {
      ASSERT_EQ(argmax_f[m], 10u);
      bool found = false;
      for (uint32_t c = 0u; c < cnt_f[m]; ++c) {
        if (topk_f[m * 16u + c].token_id == Vf - 1u) {
          found = true;
          ASSERT_EQ(f32_bits(topk_f[m * 16u + c].logit), f32_bits(ref_forced));
        }
      }
      ASSERT_TRUE(found);
    }

    // GPU Stage-1 saturation test: cap Stage-1 strictly at max_k1_cap = 32 < 4160, verifying
    // forced_id = Vf - 1 is STILL pre-seeded in s1_cand_ids[0] with zero duplicates AND present
    // in final Stage-3 output with exact W8_XE logit!
    {
      const auto gpu_sat = v18_two_level_emu::run_two_level_gpu_emu(
          head_f.packed_host(), arcjet::ArcjetDType::W8_XE, 32u, false, W8f.data(), Xf.data(), 2u,
          32u, 16u, forced_ids, false, 0u, /*max_k1_cap_override=*/32u);
      for (uint32_t m = 0u; m < 2u; ++m) {
        ASSERT_EQ(gpu_sat.s1_cand_ids[m * gpu_sat.s1_stride + 0u], Vf - 1u);
        uint32_t dup_cnt = 0u;
        const uint32_t s1_n = std::min(gpu_sat.s1_counts[m], gpu_sat.s1_stride);
        for (uint32_t i = 0u; i < s1_n; ++i) {
          if (gpu_sat.s1_cand_ids[m * gpu_sat.s1_stride + i] == Vf - 1u) ++dup_cnt;
        }
        ASSERT_EQ(dup_cnt, 1u);
        bool found_s3 = false;
        for (uint32_t c = 0u; c < 16u; ++c) {
          if (gpu_sat.cand_ids[m * 16u + c] == Vf - 1u) {
            found_s3 = true;
            ASSERT_EQ(f32_bits(gpu_sat.cand_logits[m * 16u + c]), f32_bits(ref_forced));
          }
        }
        ASSERT_TRUE(found_s3);
      }
    }

    // Concurrent multi-thread caller safety on shared TwoLevelScreenedHead instance.
    std::atomic<int> failures{0};
    std::vector<std::thread> callers;
    for (int tid = 0; tid < 4; ++tid) {
      callers.emplace_back([&]() {
        for (int iter = 0; iter < 5; ++iter) {
          uint32_t am[2] = {};
          arcjet::xe::gemv::TwoLevelHeadCandidate tk[32] = {};
          uint32_t cnts[2] = {};
          arcjet::xe::gemv::TwoLevelHeadCpuOutput co{};
          co.argmax_ids = am;
          co.topk = tk;
          co.topk_counts = cnts;
          co.topk_stride = 16u;
          auto r = head_f.score_cpu_tmac(Xf.data(), 2u, co, opt_f);
          if (!r.ok() || am[0] != 10u || am[1] != 10u || cnts[0] != 16u) {
            failures.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }
    for (auto& th : callers) th.join();
    ASSERT_EQ(failures.load(), 0);

    // Adversarial NaN / -Inf / extreme-magnitude activation values must never trigger UB or OOB
    // histogram bin access in either fast or scalar paths.
    {
      std::vector<float> X_nan(2u * Hf, 1.0f);
      X_nan[head_f.packed_host().outlier_cols[0]] = std::numeric_limits<float>::quiet_NaN();
      X_nan[Hf + head_f.packed_host().outlier_cols[0]] = -std::numeric_limits<float>::infinity();
      X_nan[Hf + 1u] = 1e30f;
      uint32_t am_nan[2] = {};
      arcjet::xe::gemv::TwoLevelHeadCandidate tk_nan[32] = {};
      uint32_t cnt_nan[2] = {};
      arcjet::xe::gemv::TwoLevelHeadCpuOutput co_nan{};
      co_nan.argmax_ids = am_nan;
      co_nan.topk = tk_nan;
      co_nan.topk_counts = cnt_nan;
      co_nan.topk_stride = 16u;
      ASSERT_TRUE(head_f.score_cpu_tmac(X_nan.data(), 2u, co_nan).ok());
      ASSERT_EQ(cnt_nan[0], 16u);
      ASSERT_EQ(cnt_nan[1], 16u);
      ASSERT_TRUE(am_nan[0] < Vf && am_nan[1] < Vf);
    }
  }
}

// ============================================================================
// Test 7: Multi-row M = 1, 4, 8, 12, 16 batched `score_cpu_tmac` matches
// single-row M = 1 bit-for-bit (`max_diff == 0.0f`, exact `f32_bits`) across
// Stage-1 scores, Stage-3 exact logits, forced_row_ids, and scatter output,
// preserves top-(K2-1) Stage-2 winners on forced-row injection, and performs
// ZERO steady-state heap allocations across repeated multi-row calls.
// ============================================================================
ARCJET_TEST(v18_two_level_multirow_batch_bit_exact_and_zero_alloc) {
  struct BatchCase {
    arcjet::ArcjetDType dtype;
    uint16_t gs;
    bool has_zp;
    uint32_t V;
    uint32_t H;
    uint32_t K1;
    uint32_t K2;
    bool use_subset;
    uint32_t seed;
  };
  const BatchCase cases[] = {
      {arcjet::ArcjetDType::W8_XE, 32u, false, 1536u, 1024u, 192u, 48u, false, 71001u},
      {arcjet::ArcjetDType::W8_XE, 128u, false, 523u, 640u, 128u, 32u, true, 71002u},
      {arcjet::ArcjetDType::W4_XE, 32u, false, 640u, 512u, 128u, 32u, false, 71003u},
      {arcjet::ArcjetDType::W4_XE, 32u, true, 512u, 512u, 128u, 24u, true, 71004u},
  };

  for (const auto& tc : cases) {
    constexpr uint32_t kMaxM = 16u;
    std::vector<uint32_t> ocols(32u);
    for (uint32_t i = 0u; i < 32u; ++i) ocols[i] = (i * (tc.H / 32u) + 3u) % tc.H;

    std::vector<float> W_f32, X_f32;
    generate_realistic_vocab_and_x(tc.V, tc.H, kMaxM, ocols, tc.seed, W_f32, X_f32, 11.0f);

    // Induce realistic speculative-tree sibling overlap (rows 1, 5, 9, 13 perturb rows 0, 4, 8, 12)
    // so Stage-2 and Stage-3 cross-token weight sharing is heavily exercised!
    for (uint32_t m : {1u, 5u, 9u, 13u}) {
      for (uint32_t k = 0u; k < tc.H; ++k) {
        X_f32[static_cast<size_t>(m) * tc.H + k] =
            0.92f * X_f32[static_cast<size_t>(m - 1u) * tc.H + k] +
            0.08f * X_f32[static_cast<size_t>(m) * tc.H + k];
      }
    }

    std::vector<uint8_t> W_pack;
    if (tc.dtype == arcjet::ArcjetDType::W8_XE) {
      ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(tc.dtype, tc.gs, tc.V, tc.H, W_f32.data(), W_pack)
                      .ok());
    } else if (!tc.has_zp) {
      ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(tc.dtype, tc.gs, tc.V, tc.H, W_f32.data(), W_pack)
                      .ok());
    } else {
      const uint32_t num_kg = tc.H / tc.gs;
      std::vector<uint8_t> q_nk(static_cast<size_t>(tc.V) * tc.H, 0u);
      std::vector<uint16_t> sc_ng(static_cast<size_t>(tc.V) * num_kg, 0u);
      std::vector<uint16_t> zp_ng(static_cast<size_t>(tc.V) * num_kg, 0u);
      for (uint32_t r = 0u; r < tc.V; ++r) {
        for (uint32_t kg = 0u; kg < num_kg; ++kg) {
          float lo = W_f32[static_cast<size_t>(r) * tc.H + kg * tc.gs];
          float hi = lo;
          for (uint32_t i = 1u; i < tc.gs; ++i) {
            const float v = W_f32[static_cast<size_t>(r) * tc.H + kg * tc.gs + i];
            lo = std::min(lo, v);
            hi = std::max(hi, v);
          }
          const float sc = (hi > lo + 1e-8f) ? ((hi - lo) / 15.0f) : 0.0f;
          const uint16_t sc_h = f32_to_fp16_host(sc);
          const uint16_t zp_h = f32_to_fp16_host(-lo);
          sc_ng[static_cast<size_t>(r) * num_kg + kg] = sc_h;
          zp_ng[static_cast<size_t>(r) * num_kg + kg] = zp_h;
          const float sc_q = fp16_to_f32_host(sc_h);
          const float lo_q = -fp16_to_f32_host(zp_h);
          for (uint32_t i = 0u; i < tc.gs; ++i) {
            const float v = W_f32[static_cast<size_t>(r) * tc.H + kg * tc.gs + i];
            const float qf =
                (sc_q > 1e-12f) ? std::clamp(std::nearbyint((v - lo_q) / sc_q), 0.0f, 15.0f) : 0.0f;
            q_nk[static_cast<size_t>(r) * tc.H + kg * tc.gs + i] = static_cast<uint8_t>(qf);
          }
        }
      }
      ASSERT_TRUE(arcjet::pack::pack_w4_xe_quantized(tc.V, tc.H, tc.gs, q_nk.data(), sc_ng.data(),
                                                     zp_ng.data(), W_pack)
                      .ok());
    }

    std::vector<uint32_t> subset_ids;
    if (tc.use_subset) {
      subset_ids.resize(tc.V);
      for (uint32_t r = 0u; r < tc.V; ++r) subset_ids[r] = r * 11u + 5u;
    }
    const uint32_t scatter_stride = tc.use_subset ? (tc.V * 11u + 16u) : tc.V;

    arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
    cfg.V = tc.V;
    cfg.H = tc.H;
    cfg.K1 = tc.K1;
    cfg.K2 = tc.K2;
    cfg.max_k2 = 128u;
    cfg.top_outl = 32u;
    cfg.max_m = kMaxM;
    cfg.build_gpu_plane = false;

    arcjet::xe::gemv::TwoLevelScreenedHead head;
    if (tc.dtype == arcjet::ArcjetDType::W4_XE) {
      ASSERT_TRUE(head.build_from_w4_xe(W_pack.data(), tc.gs, tc.has_zp, cfg, ocols.data(), 32u,
                                        nullptr, subset_ids.empty() ? nullptr : subset_ids.data(),
                                        static_cast<uint32_t>(subset_ids.size()))
                      .ok());
    } else {
      ASSERT_TRUE(head.build_from_w8_xe(W_pack.data(), tc.gs, cfg, ocols.data(), 32u, nullptr,
                                        subset_ids.empty() ? nullptr : subset_ids.data(),
                                        static_cast<uint32_t>(subset_ids.size()))
                      .ok());
    }

    // Build per-row forced_row_ids (guaranteed outside Stage-2 top-K2 for half the rows, and
    // shared across sibling pairs to stress cross-token Stage-3 dedup!).
    std::vector<uint32_t> forced_ids(kMaxM, 0u);
    std::vector<float> ref_s1_single(static_cast<size_t>(kMaxM) * tc.V, 0.0f);
    std::vector<uint32_t> ref_arg_unforced(kMaxM, 0u);
    std::vector<float> ref_arg_logit_unforced(kMaxM, 0.0f);
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> ref_topk_unforced(
        static_cast<size_t>(kMaxM) * tc.K2);
    std::vector<uint32_t> ref_cnt_unforced(kMaxM, 0u);

    for (uint32_t m = 0u; m < kMaxM; ++m) {
      ASSERT_TRUE(head.debug_stage1_scores(X_f32.data() + static_cast<size_t>(m) * tc.H, 1u,
                                           ref_s1_single.data() + static_cast<size_t>(m) * tc.V,
                                           false)
                      .ok());
      arcjet::xe::gemv::TwoLevelHeadCpuOutput out1{};
      out1.argmax_ids = &ref_arg_unforced[m];
      out1.argmax_logits = &ref_arg_logit_unforced[m];
      out1.topk = ref_topk_unforced.data() + static_cast<size_t>(m) * tc.K2;
      out1.topk_counts = &ref_cnt_unforced[m];
      out1.topk_stride = tc.K2;
      ASSERT_TRUE(head.score_cpu_tmac(X_f32.data() + static_cast<size_t>(m) * tc.H, 1u, out1).ok());

      // Pick the worst Stage-1 row as forced_id (shared across m & m+1 on even indices).
      if ((m & 1u) == 0u) {
        uint32_t worst = 0u;
        const float* s1m = ref_s1_single.data() + static_cast<size_t>(m) * tc.V;
        for (uint32_t v = 1u; v < tc.V; ++v) {
          if (s1m[v] < s1m[worst]) worst = v;
        }
        forced_ids[m] = worst;
      } else {
        forced_ids[m] = forced_ids[m - 1u];
      }
    }

    // Single-row (M = 1) reference with forced_row_ids and full_logits_scatter.
    std::vector<uint32_t> ref_arg_forced(kMaxM, 0u);
    std::vector<float> ref_arg_logit_forced(kMaxM, 0.0f);
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> ref_topk_forced(
        static_cast<size_t>(kMaxM) * tc.K2);
    std::vector<uint32_t> ref_cnt_forced(kMaxM, 0u);
    std::vector<float> ref_scatter_forced(static_cast<size_t>(kMaxM) * scatter_stride, 0.0f);

    for (uint32_t m = 0u; m < kMaxM; ++m) {
      arcjet::xe::gemv::TwoLevelHeadCpuOutput out1{};
      out1.argmax_ids = &ref_arg_forced[m];
      out1.argmax_logits = &ref_arg_logit_forced[m];
      out1.topk = ref_topk_forced.data() + static_cast<size_t>(m) * tc.K2;
      out1.topk_counts = &ref_cnt_forced[m];
      out1.topk_stride = tc.K2;
      out1.full_logits_scatter = ref_scatter_forced.data() + static_cast<size_t>(m) * scatter_stride;
      out1.scatter_vocab_stride = scatter_stride;
      arcjet::xe::gemv::TwoLevelHeadRunOptions ropts{};
      ropts.forced_row_ids = &forced_ids[m];
      ASSERT_TRUE(
          head.score_cpu_tmac(X_f32.data() + static_cast<size_t>(m) * tc.H, 1u, out1, ropts).ok());

      // Deterministic forced-row eviction check: injecting a low-scoring forced_row_id must NEVER
      // evict the unforced top-1..top-(K2/2) Stage-3 winners (it must evict ONLY the worst Stage-2
      // survivor, not an arbitrary nth_element boundary element!).
      const uint32_t forced_tok = tc.use_subset ? subset_ids[forced_ids[m]] : forced_ids[m];
      bool saw_forced = false;
      for (uint32_t c = 0u; c < ref_cnt_forced[m]; ++c) {
        if (ref_topk_forced[static_cast<size_t>(m) * tc.K2 + c].token_id == forced_tok) {
          saw_forced = true;
        }
      }
      ASSERT_TRUE(saw_forced);
      // Unforced exact top-1 must remain preserved in forced topk AND remain argmax!
      ASSERT_EQ(ref_arg_forced[m], ref_arg_unforced[m]);
      ASSERT_EQ(f32_bits(ref_arg_logit_forced[m]), f32_bits(ref_arg_logit_unforced[m]));
      // Verify at most ONE unforced candidate was displaced (and check deterministic lowest-Stage-2
      // eviction by comparing against K2-1 unforced run: all K2-1 top Stage-2 candidates MUST stay!).
      std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> topk_km1(tc.K2 - 1u);
      uint32_t cnt_km1 = 0u;
      arcjet::xe::gemv::TwoLevelHeadCpuOutput out_km1{};
      out_km1.topk = topk_km1.data();
      out_km1.topk_counts = &cnt_km1;
      out_km1.topk_stride = tc.K2 - 1u;
      arcjet::xe::gemv::TwoLevelHeadRunOptions ropts_km1{};
      ropts_km1.k2_override = tc.K2 - 1u;
      ASSERT_TRUE(
          head.score_cpu_tmac(X_f32.data() + static_cast<size_t>(m) * tc.H, 1u, out_km1, ropts_km1)
              .ok());
      for (uint32_t c = 0u; c < cnt_km1; ++c) {
        const uint32_t req_tok = topk_km1[c].token_id;
        bool kept = false;
        for (uint32_t j = 0u; j < ref_cnt_forced[m]; ++j) {
          if (ref_topk_forced[static_cast<size_t>(m) * tc.K2 + j].token_id == req_tok) {
            kept = true;
            break;
          }
        }
        ASSERT_TRUE(kept);
      }
    }

    // Pre-allocate batch output buffers before measuring zero steady-state allocations.
    std::vector<float> s1_batch(static_cast<size_t>(kMaxM) * tc.V, 0.0f);
    std::vector<uint32_t> arg_batch(kMaxM, 0u);
    std::vector<float> arg_logit_batch(kMaxM, 0.0f);
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> topk_batch(
        static_cast<size_t>(kMaxM) * tc.K2);
    std::vector<uint32_t> cnt_batch(kMaxM, 0u);
    std::vector<float> scatter_batch(static_cast<size_t>(kMaxM) * scatter_stride, 0.0f);

    std::vector<uint32_t> arg_scalar(kMaxM, 0u);
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> topk_scalar(
        static_cast<size_t>(kMaxM) * tc.K2);
    std::vector<uint32_t> cnt_scalar(kMaxM, 0u);

    for (uint32_t M : {1u, 4u, 8u, 12u, 16u}) {
      // Zero steady-state heap allocations across repeated multi-row calls!
      {
        ScopedAllocCounter allocs;
        ASSERT_TRUE(head.debug_stage1_scores(X_f32.data(), M, s1_batch.data(), false).ok());

        arcjet::xe::gemv::TwoLevelHeadCpuOutput out_b{};
        out_b.argmax_ids = arg_batch.data();
        out_b.argmax_logits = arg_logit_batch.data();
        out_b.topk = topk_batch.data();
        out_b.topk_counts = cnt_batch.data();
        out_b.topk_stride = tc.K2;
        out_b.full_logits_scatter = scatter_batch.data();
        out_b.scatter_vocab_stride = scatter_stride;

        arcjet::xe::gemv::TwoLevelHeadRunOptions ropts{};
        ropts.forced_row_ids = forced_ids.data();
        ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), M, out_b, ropts).ok());

        // Repeat a second call back-to-back to ensure steady-state stability.
        ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), M, out_b, ropts).ok());

        // Also check force_scalar=true path executes with zero allocations.
        arcjet::xe::gemv::TwoLevelHeadCpuOutput out_s{};
        out_s.argmax_ids = arg_scalar.data();
        out_s.topk = topk_scalar.data();
        out_s.topk_counts = cnt_scalar.data();
        out_s.topk_stride = tc.K2;
        arcjet::xe::gemv::TwoLevelHeadRunOptions ropts_s{};
        ropts_s.forced_row_ids = forced_ids.data();
        ropts_s.force_scalar = true;
        ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), M, out_s, ropts_s).ok());

        ASSERT_EQ(allocs.count(), 0ULL);
      }

      // Bit-for-bit Stage-1 parity (`M > 1` batched == `M = 1` single-row).
      for (size_t i = 0u; i < static_cast<size_t>(M) * tc.V; ++i) {
        ASSERT_EQ(f32_bits(s1_batch[i]), f32_bits(ref_s1_single[i]));
      }

      // Bit-for-bit Stage-3 parity (`M > 1` batched == `M = 1` single-row == `force_scalar`).
      for (uint32_t m = 0u; m < M; ++m) {
        ASSERT_EQ(arg_batch[m], ref_arg_forced[m]);
        ASSERT_EQ(arg_batch[m], arg_scalar[m]);
        ASSERT_EQ(f32_bits(arg_logit_batch[m]), f32_bits(ref_arg_logit_forced[m]));
        ASSERT_EQ(cnt_batch[m], ref_cnt_forced[m]);
        ASSERT_EQ(cnt_batch[m], cnt_scalar[m]);
        for (uint32_t c = 0u; c < cnt_batch[m]; ++c) {
          const size_t idx = static_cast<size_t>(m) * tc.K2 + c;
          ASSERT_EQ(topk_batch[idx].token_id, ref_topk_forced[idx].token_id);
          ASSERT_EQ(f32_bits(topk_batch[idx].logit), f32_bits(ref_topk_forced[idx].logit));
          ASSERT_EQ(topk_batch[idx].token_id, topk_scalar[idx].token_id);
          ASSERT_EQ(f32_bits(topk_batch[idx].logit), f32_bits(topk_scalar[idx].logit));
        }
        for (uint32_t v = 0u; v < scatter_stride; ++v) {
          const size_t idx = static_cast<size_t>(m) * scatter_stride + v;
          ASSERT_EQ(f32_bits(scatter_batch[idx]), f32_bits(ref_scatter_forced[idx]));
        }
      }
    }
  }
}

// ============================================================================
// Test 8: Multi-row weight-reuse micro-benchmark (`M = 1, 4, 8, 16`)
// Verifies batched multi-row scoring amortizes H1/H2/W8_XE weight bandwidth
// over M separate M = 1 calls with 0 steady-state heap allocations.
// ============================================================================
ARCJET_TEST(v18_two_level_multirow_batch_throughput_microbench) {
  constexpr uint32_t V = 16384u;
  constexpr uint32_t H = 2048u;
  constexpr uint16_t gs = 32u;
  constexpr uint32_t kMaxM = 16u;
  constexpr uint32_t kK1 = 512u;
  constexpr uint32_t kK2 = 64u;

  std::vector<uint32_t> ocols(32u);
  for (uint32_t i = 0u; i < 32u; ++i) ocols[i] = 13u + i * 61u;

  std::vector<float> W_f32, X_f32;
  generate_realistic_vocab_and_x(V, H, kMaxM, ocols, 88001u, W_f32, X_f32, 12.0f);
  // Give half the batch realistic speculative sibling overlap.
  for (uint32_t m = 1u; m < kMaxM; m += 2u) {
    for (uint32_t k = 0u; k < H; ++k) {
      X_f32[static_cast<size_t>(m) * H + k] =
          0.90f * X_f32[static_cast<size_t>(m - 1u) * H + k] +
          0.10f * X_f32[static_cast<size_t>(m) * H + k];
    }
  }

  std::vector<uint8_t> W8_pack;
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, H, W_f32.data(), W8_pack)
          .ok());

  arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
  cfg.V = V;
  cfg.H = H;
  cfg.K1 = kK1;
  cfg.K2 = kK2;
  cfg.max_k2 = 128u;
  cfg.top_outl = 32u;
  cfg.max_m = kMaxM;
  cfg.build_gpu_plane = false;

  arcjet::xe::gemv::TwoLevelScreenedHead head;
  ASSERT_TRUE(head.build_from_w8_xe(W8_pack.data(), gs, cfg, ocols.data(), 32u).ok());

  std::vector<uint32_t> argmax_ids(kMaxM, 0u);
  std::vector<float> argmax_logits(kMaxM, 0.0f);
  std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> topk(static_cast<size_t>(kMaxM) * kK2);
  std::vector<uint32_t> topk_counts(kMaxM, 0u);

  arcjet::xe::gemv::TwoLevelHeadCpuOutput out{};
  out.argmax_ids = argmax_ids.data();
  out.argmax_logits = argmax_logits.data();
  out.topk = topk.data();
  out.topk_counts = topk_counts.data();
  out.topk_stride = kK2;

  auto bench_ms = [&](uint32_t M, int iters) -> double {
    // Warm up twice.
    ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), M, out).ok());
    ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), M, out).ok());

    double best_ms = 1e9;
    ScopedAllocCounter allocs;
    for (int it = 0; it < iters; ++it) {
      const auto t0 = std::chrono::steady_clock::now();
      ASSERT_TRUE(head.score_cpu_tmac(X_f32.data(), M, out).ok());
      const auto t1 = std::chrono::steady_clock::now();
      const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      if (ms < best_ms) best_ms = ms;
    }
    ASSERT_EQ(allocs.count(), 0ULL);
    return best_ms;
  };

  const double t1 = bench_ms(1u, 10);
  const double t4 = bench_ms(4u, 8);
  const double t8 = bench_ms(8u, 6);
  const double t16 = bench_ms(16u, 5);

  const double speed4 = (4.0 * t1) / std::max(t4, 1e-6);
  const double speed8 = (8.0 * t1) / std::max(t8, 1e-6);
  const double speed16 = (16.0 * t1) / std::max(t16, 1e-6);
  std::fprintf(stderr,
               "[bench-2lvl] V=%u H=%u nw=%u avx2=%d | M=1: %.3fms | M=4: %.3fms (%.2fx vs 4xM1) "
               "| M=8: %.3fms (%.2fx vs 8xM1) | M=16: %.3fms (%.2fx vs 16xM1)\n",
               V, H, head.num_worker_threads(), head.cpu_avx2_available() ? 1 : 0, t1, t4, speed4,
               t8, speed8, t16, speed16);

  // Multi-row batching must genuinely amortize weight loads vs M independent M=1 calls
  // (also allow sub-0.30 ms / sub-0.50 ms absolute latency when M=1 itself is ~50 us on 255H AVX2).
  ASSERT_TRUE(t4 < 0.92 * 4.0 * t1 || t4 < 0.30);
  ASSERT_TRUE(t8 < 0.80 * 8.0 * t1 || t8 < 0.50);
}

// ============================================================================
// Test 9: Bottleneck forensics regression suite:
//   9a. `recalibrate_outliers` preserves invariant `H1` tables (`h1_lut_cpu`,
//       `h1_gpu_bits`, `h1_alpha`, `h1_alpha_mean`) untouched, matches a fresh
//       `build_from_w8_xe` / `build_from_w4_xe` with the new outliers byte-for-byte
//       across ALL `H1` & `H2` tables, and idempotent re-recalibration is an exact
//       no-op (`0` diffs).
//   9b. Exhaustive `M = 1..8, 12, 16` (covering 4-tok, 2-tok, and 1-tok T-MAC tiles
//       simultaneously, e.g. `M = 7 = 4 + 2 + 1`, plus non-multiple-of-32 `H = 276`)
//       `0.0f` bit-exactness (`f32_bits` equality) vs `force_scalar` and `M = 1`,
//       including post-session worker park & sleep/wake cycles (`ScopedAllocCounter == 0`).
//   9c. GPU 4-stripe (`gx_s1 = ceil(total_wg64 / 4)`) vs 1-stripe OpenCL host-emulation
//       bit-for-bit Stage-1 & Stage-3 parity across `M = 1..8`, non-multiple-of-256 `V = 590`,
//       parallel 64-lane `hist_cutoff`, and `dp4a` Stage-2 rescore!
// ============================================================================
ARCJET_TEST(v18_two_level_recalibrate_fast_invariant_and_4tok_4stripe_parity) {
  // 9a. recalibrate_outliers byte-for-byte parity vs fresh build (W8_XE & W4_XE) + H1 invariance.
  for (bool is_w4 : {false, true}) {
    constexpr uint32_t V = 320u;
    constexpr uint32_t H = 276u;  // non-multiple of 32 & 128 (`H_pad = 384`)
    constexpr uint16_t gs = 32u;

    std::vector<uint32_t> ocols_a(32u);
    std::vector<uint32_t> ocols_b(32u);
    for (uint32_t i = 0u; i < 32u; ++i) {
      ocols_a[i] = i * 7u;
      ocols_b[i] = 3u + i * 8u;
    }

    std::vector<float> W_f32, X_f32;
    generate_realistic_vocab_and_x(V, H, 16u, ocols_b, is_w4 ? 91002u : 91001u, W_f32, X_f32,
                                   11.0f);
    // Include explicit -0.0f weights to verify IEEE-754 `-0.0f >= 0.0f` sign-bit packing parity!
    for (uint32_t r = 0u; r < V; r += 17u) {
      W_f32[static_cast<size_t>(r) * H + 5u] = -0.0f;
    }

    std::vector<uint8_t> W_pack;
    const auto dt = is_w4 ? arcjet::ArcjetDType::W4_XE : arcjet::ArcjetDType::W8_XE;
    ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(dt, gs, V, H, W_f32.data(), W_pack).ok());

    arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
    cfg.V = V;
    cfg.H = H;
    cfg.K1 = 96u;
    cfg.K2 = 32u;
    cfg.max_k2 = 64u;
    cfg.top_outl = 32u;
    cfg.max_m = 16u;
    cfg.build_gpu_plane = true;

    arcjet::xe::gemv::TwoLevelScreenedHead head_recal;
    arcjet::xe::gemv::TwoLevelScreenedHead head_fresh;
    if (is_w4) {
      ASSERT_TRUE(head_recal.build_from_w4_xe(W_pack.data(), gs, false, cfg, ocols_a.data(), 32u).ok());
      ASSERT_TRUE(head_fresh.build_from_w4_xe(W_pack.data(), gs, false, cfg, ocols_b.data(), 32u).ok());
    } else {
      ASSERT_TRUE(head_recal.build_from_w8_xe(W_pack.data(), gs, cfg, ocols_a.data(), 32u).ok());
      ASSERT_TRUE(head_fresh.build_from_w8_xe(W_pack.data(), gs, cfg, ocols_b.data(), 32u).ok());
    }

    const auto h1_lut_before = head_recal.packed_host().h1_lut_cpu;
    const auto h1_gpu_before = head_recal.packed_host().h1_gpu_bits;
    const auto h1_alpha_before = head_recal.packed_host().h1_alpha;
    const float h1_mean_before = head_recal.packed_host().h1_alpha_mean;

    // Pass unsorted ocols_b to exercise sorting + recalibrate fast path.
    std::vector<uint32_t> ocols_b_unsorted = ocols_b;
    std::reverse(ocols_b_unsorted.begin(), ocols_b_unsorted.end());
    ASSERT_TRUE(head_recal.recalibrate_outliers(ocols_b_unsorted.data(), 32u).ok());

    const auto& pr = head_recal.packed_host();
    const auto& pf = head_fresh.packed_host();

    // H1 tables must be 100% invariant across outlier recalibration AND match fresh build!
    ASSERT_TRUE(pr.h1_lut_cpu == h1_lut_before);
    ASSERT_TRUE(pr.h1_gpu_bits == h1_gpu_before);
    ASSERT_TRUE(pr.h1_alpha == h1_alpha_before);
    ASSERT_EQ(f32_bits(pr.h1_alpha_mean), f32_bits(h1_mean_before));

    ASSERT_TRUE(pr.outlier_cols == pf.outlier_cols);
    ASSERT_TRUE(pr.h1_lut_cpu == pf.h1_lut_cpu);
    ASSERT_TRUE(pr.h1_gpu_bits == pf.h1_gpu_bits);
    ASSERT_TRUE(pr.h1_out_masks == pf.h1_out_masks);
    ASSERT_TRUE(pr.h1_alpha == pf.h1_alpha);
    ASSERT_EQ(f32_bits(pr.h1_alpha_mean), f32_bits(pf.h1_alpha_mean));
    ASSERT_TRUE(pr.h2_q == pf.h2_q);
    ASSERT_TRUE(pr.h2_sm == pf.h2_sm);
    ASSERT_TRUE(pr.h2_out_w == pf.h2_out_w);
    for (uint32_t r = 0u; r < V; ++r) {
      ASSERT_EQ(f32_bits(pr.h2_out_scale[r]), f32_bits(pf.h2_out_scale[r]));
    }

    // Idempotent second call with identical outliers takes fast O(1) early return with 0 allocs
    // inside tables and identical state.
    ASSERT_TRUE(head_recal.recalibrate_outliers(ocols_b.data(), 32u).ok());
    ASSERT_TRUE(head_recal.packed_host().h2_q == pf.h2_q);
    ASSERT_TRUE(head_recal.packed_host().h2_sm == pf.h2_sm);

    // 9b. Exhaustive M = 1, 2, 3, 4, 5, 6, 7, 8, 12, 16 (4-tok + 2-tok + 1-tok T-MAC tiles!)
    //     + sleep/wake cycles across ScopedSession boundaries (`0` steady-state heap allocs).
    std::vector<float> s1_fast(16u * V, 0.0f);
    std::vector<float> s1_scal(16u * V, 0.0f);
    std::vector<uint32_t> arg_fast(16u), arg_scal(16u);
    std::vector<arcjet::xe::gemv::TwoLevelHeadCandidate> tk_fast(16u * 32u), tk_scal(16u * 32u);
    std::vector<uint32_t> cnt_fast(16u), cnt_scal(16u);

    for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 12u, 16u}) {
      if (M == 3u || M == 7u) {
        // Force workers past kPostSessionSpin (~10 us) into kernel sleep to exercise wakeups!
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      {
        ScopedAllocCounter allocs;
        ASSERT_TRUE(head_recal.debug_stage1_scores(X_f32.data(), M, s1_fast.data(), false).ok());
        ASSERT_TRUE(head_recal.debug_stage1_scores(X_f32.data(), M, s1_scal.data(), true).ok());

        arcjet::xe::gemv::TwoLevelHeadCpuOutput of{};
        of.argmax_ids = arg_fast.data();
        of.topk = tk_fast.data();
        of.topk_counts = cnt_fast.data();
        of.topk_stride = 32u;
        ASSERT_TRUE(head_recal.score_cpu_tmac(X_f32.data(), M, of).ok());

        arcjet::xe::gemv::TwoLevelHeadCpuOutput os{};
        os.argmax_ids = arg_scal.data();
        os.topk = tk_scal.data();
        os.topk_counts = cnt_scal.data();
        os.topk_stride = 32u;
        arcjet::xe::gemv::TwoLevelHeadRunOptions ro_s{};
        ro_s.force_scalar = true;
        ASSERT_TRUE(head_recal.score_cpu_tmac(X_f32.data(), M, os, ro_s).ok());

        ASSERT_EQ(allocs.count(), 0ULL);
      }

      for (size_t i = 0u; i < static_cast<size_t>(M) * V; ++i) {
        ASSERT_EQ(f32_bits(s1_fast[i]), f32_bits(s1_scal[i]));
      }
      for (uint32_t m = 0u; m < M; ++m) {
        ASSERT_EQ(arg_fast[m], arg_scal[m]);
        ASSERT_EQ(cnt_fast[m], cnt_scal[m]);
        for (uint32_t c = 0u; c < cnt_fast[m]; ++c) {
          ASSERT_EQ(tk_fast[m * 32u + c].token_id, tk_scal[m * 32u + c].token_id);
          ASSERT_EQ(f32_bits(tk_fast[m * 32u + c].logit), f32_bits(tk_scal[m * 32u + c].logit));
        }
      }
    }
  }

  // 9c. GPU 4-stripe Stage-1 (`use_4stripe_s1=true`) vs 1-stripe & CPU oracle across non-aligned
  //     V = 590 (`total_wg64 = 10 -> gx_s1 = 3` WGs, exercising full 4-stripe AND partial 2-stripe
  //     work-groups simultaneously!) and M = 1, 4, 7, 8.
  {
    constexpr uint32_t V = 590u;
    constexpr uint32_t H = 384u;
    constexpr uint16_t gs = 32u;

    std::vector<uint32_t> ocols(32u);
    for (uint32_t i = 0u; i < 32u; ++i) ocols[i] = 2u + i * 11u;

    std::vector<float> W_f32, X_f32;
    generate_realistic_vocab_and_x(V, H, 8u, ocols, 93005u, W_f32, X_f32, 10.0f);
    std::vector<uint8_t> W8_pack;
    ASSERT_TRUE(
        arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, H, W_f32.data(),
                                         W8_pack)
            .ok());

    arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
    cfg.V = V;
    cfg.H = H;
    cfg.K1 = 128u;
    cfg.K2 = 32u;
    cfg.max_k2 = 64u;
    cfg.top_outl = 32u;
    cfg.max_m = 8u;
    cfg.build_gpu_plane = true;

    arcjet::xe::gemv::TwoLevelScreenedHead head;
    ASSERT_TRUE(head.build_from_w8_xe(W8_pack.data(), gs, cfg, ocols.data(), 32u).ok());

    for (uint32_t M : {1u, 4u, 7u, 8u}) {
      std::vector<uint32_t> forced(M);
      for (uint32_t m = 0u; m < M; ++m) forced[m] = V - 1u - m * 3u;

      std::vector<float> cpu_s1(static_cast<size_t>(M) * V, 0.0f);
      ASSERT_TRUE(head.debug_stage1_scores(X_f32.data(), M, cpu_s1.data()).ok());

      const auto gpu_1s = v18_two_level_emu::run_two_level_gpu_emu(
          head.packed_host(), arcjet::ArcjetDType::W8_XE, gs, false, W8_pack.data(), X_f32.data(),
          M, cfg.K1, cfg.K2, forced.data(), false, 0u, 0u, /*use_4stripe_s1=*/false);
      const auto gpu_4s = v18_two_level_emu::run_two_level_gpu_emu(
          head.packed_host(), arcjet::ArcjetDType::W8_XE, gs, false, W8_pack.data(), X_f32.data(),
          M, cfg.K1, cfg.K2, forced.data(), false, 0u, 0u, /*use_4stripe_s1=*/true);

      // 4-stripe GPU Stage-1 must match 1-stripe GPU Stage-1 BIT-FOR-BIT (`f32_bits` == `0` diff)
      // AND match CPU Stage-1 to < 1e-4f!
      for (size_t i = 0u; i < cpu_s1.size(); ++i) {
        ASSERT_EQ(f32_bits(gpu_4s.s1_scores[i]), f32_bits(gpu_1s.s1_scores[i]));
        ASSERT_NEAR(gpu_4s.s1_scores[i], cpu_s1[i], 1e-4);
      }
      for (uint32_t m = 0u; m < M; ++m) {
        ASSERT_EQ(gpu_4s.argmax_ids[m], gpu_1s.argmax_ids[m]);
        for (uint32_t c = 0u; c < cfg.K2; ++c) {
          ASSERT_EQ(gpu_4s.cand_ids[m * cfg.K2 + c], gpu_1s.cand_ids[m * cfg.K2 + c]);
          ASSERT_EQ(f32_bits(gpu_4s.cand_logits[m * cfg.K2 + c]),
                    f32_bits(gpu_1s.cand_logits[m * cfg.K2 + c]));
        }
      }
    }
  }
}

// ============================================================================
// Test 10: Exhaustive M = 1..8 (`lm_head_2lvl_stage1_bm1..bm8_kernel`) 4-stripe
// vs 1-stripe bit-exactness (`f32_bits` == 0 diff) & CPU Stage-1/Stage-3 parity.
// ============================================================================
ARCJET_TEST(v18_two_level_exhaustive_bm1_to_bm8_4stripe_bit_exact) {
  constexpr uint32_t V = 653u;  // non-multiple of 8, 64, 256 (`nb_cnt = 82`, `total_wg64 = 11`, `gx_s1 = 3`)
  constexpr uint32_t H = 384u;
  constexpr uint16_t gs = 32u;

  std::vector<uint32_t> ocols(32u);
  for (uint32_t i = 0u; i < 32u; ++i) ocols[i] = 4u + i * 11u;

  std::vector<float> W_f32, X_f32;
  generate_realistic_vocab_and_x(V, H, 8u, ocols, 94011u, W_f32, X_f32, 10.5f);
  std::vector<uint8_t> W8_pack;
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, H, W_f32.data(), W8_pack)
          .ok());

  arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
  cfg.V = V;
  cfg.H = H;
  cfg.K1 = 128u;
  cfg.K2 = 32u;
  cfg.max_k2 = 64u;
  cfg.top_outl = 32u;
  cfg.max_m = 8u;
  cfg.build_gpu_plane = true;

  arcjet::xe::gemv::TwoLevelScreenedHead head;
  ASSERT_TRUE(head.build_from_w8_xe(W8_pack.data(), gs, cfg, ocols.data(), 32u).ok());

  // Reference M = 1 GPU 4-stripe Stage-1 scores row-by-row so every bm2..bm8 specialization is
  // verified bit-for-bit identical to bm1 (`lm_head_2lvl_stage1_bm1_kernel`)!
  std::vector<float> bm1_ref_s1(8u * V, 0.0f);
  for (uint32_t m = 0u; m < 8u; ++m) {
    const auto g1 = v18_two_level_emu::run_two_level_gpu_emu(
        head.packed_host(), arcjet::ArcjetDType::W8_XE, gs, false, W8_pack.data(),
        X_f32.data() + static_cast<size_t>(m) * H, 1u, cfg.K1, cfg.K2, nullptr, false, 0u, 0u,
        /*use_4stripe_s1=*/true);
    std::copy(g1.s1_scores.begin(), g1.s1_scores.end(),
              bm1_ref_s1.begin() + static_cast<std::ptrdiff_t>(m * V));
  }

  for (uint32_t M = 1u; M <= 8u; ++M) {
    std::vector<uint32_t> forced(M);
    for (uint32_t m = 0u; m < M; ++m) forced[m] = V - 1u - m * 5u;

    const auto gpu_1s = v18_two_level_emu::run_two_level_gpu_emu(
        head.packed_host(), arcjet::ArcjetDType::W8_XE, gs, false, W8_pack.data(), X_f32.data(), M,
        cfg.K1, cfg.K2, forced.data(), false, 0u, 0u, /*use_4stripe_s1=*/false);
    const auto gpu_4s = v18_two_level_emu::run_two_level_gpu_emu(
        head.packed_host(), arcjet::ArcjetDType::W8_XE, gs, false, W8_pack.data(), X_f32.data(), M,
        cfg.K1, cfg.K2, forced.data(), false, 0u, 0u, /*use_4stripe_s1=*/true);

    for (size_t i = 0u; i < static_cast<size_t>(M) * V; ++i) {
      ASSERT_EQ(f32_bits(gpu_4s.s1_scores[i]), f32_bits(bm1_ref_s1[i]));
      ASSERT_EQ(f32_bits(gpu_4s.s1_scores[i]), f32_bits(gpu_1s.s1_scores[i]));
    }
    for (uint32_t m = 0u; m < M; ++m) {
      ASSERT_EQ(gpu_4s.argmax_ids[m], gpu_1s.argmax_ids[m]);
      for (uint32_t c = 0u; c < cfg.K2; ++c) {
        ASSERT_EQ(gpu_4s.cand_ids[m * cfg.K2 + c], gpu_1s.cand_ids[m * cfg.K2 + c]);
        ASSERT_EQ(f32_bits(gpu_4s.cand_logits[m * cfg.K2 + c]),
                  f32_bits(gpu_1s.cand_logits[m * cfg.K2 + c]));
      }
    }
  }
}

// ============================================================================
// Test 11: Static OpenCL C 3.0 & IGC `arl-h` zero-spill hygiene guard on
// `DEFINE_TWO_LVL_STAGE1_SCALAR_BM` (`bm2..bm8`): verifies 0 private C arrays
// and outermost-scope-only `__local` declarations.
// ============================================================================
ARCJET_TEST(v18_two_level_stage1_bm2_to_bm8_zero_private_array_audit) {
  std::ifstream ifs(ARCJET_SOURCE_DIR "/src/kernels/xe/gemv/xe_screened_lm_head.cl");
  ASSERT_TRUE(ifs.is_open());
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const std::string cl_src = oss.str();

  const auto pos_beg = cl_src.find("#define DEFINE_TWO_LVL_STAGE1_SCALAR_BM(BM)");
  const auto pos_end = cl_src.find("DEFINE_TWO_LVL_STAGE1_SCALAR_BM(2)");
  ASSERT_TRUE(pos_beg != std::string::npos);
  ASSERT_TRUE(pos_end != std::string::npos && pos_end > pos_beg);
  const std::string macro_body = cl_src.substr(pos_beg, pos_end - pos_beg);

  // Every array declaration `[` inside DEFINE_TWO_LVL_STAGE1_SCALAR_BM must be `__local` or an
  // indexing expression (never a private C array `int dt[...]`, `float acc[...]`, `uint tmp[...]`).
  std::istringstream lines(macro_body);
  std::string line;
  int brace_depth = 0;
  while (std::getline(lines, line)) {
    const bool has_local_decl = (line.find("__local ") != std::string::npos);
    if (has_local_decl) {
      // CODING_STANDARDS §3.7: `__local` arrays must be at outermost kernel scope (`brace_depth == 1`).
      ASSERT_EQ(brace_depth, 1);
    }
    if (!has_local_decl && line.find("__kernel") == std::string::npos) {
      // Forbid private C array declarations (`int foo[`, `uint foo[`, `float foo[`, `short foo[`).
      for (const char* t : {"int ", "uint ", "float ", "short ", "ushort ", "char ", "uchar "}) {
        const auto tp = line.find(t);
        if (tp != std::string::npos && line.find("__global") == std::string::npos) {
          const auto eq = line.find('=', tp);
          const auto br = line.find('[', tp);
          if (br != std::string::npos && (eq == std::string::npos || br < eq)) {
            ASSERT_TRUE(false);
          }
        }
      }
    }
    for (char ch : line) {
      if (ch == '{') ++brace_depth;
      else if (ch == '}') --brace_depth;
    }
  }
}

// ============================================================================
// Test 12 (v1.9 T04): Batched M = 1..16 GPU Two-Level Screened LM Head
//   - Verifies `kTwoLevelGpuMaxM == 16`, `kTwoLevelGpuStage1MaxChunk == 8`,
//     scratch sizing up to M = 16 (including full 248,320 x 2,048 production vocab
//     well under 32 MiB), `plan_two_level_gpu_dispatch` Stage-1 chunking across
//     M = 1..16, and `two_level_head_gpu_screen_and_refine` validation parity
//     under both `#ifdef ARCJET_ENABLE_GPU` and CPU-only builds.
//   - Verifies end-to-end OpenCL-C-as-C++ GPU emulation across M = 9, 12, 13, 16
//     (covering kMaxBatchRows = 12 and TwigBatchPlanner::kMaxTotalRows = 16) for
//     bit-exact Stage-1 parity vs M = 1, 100% greedy argmax parity vs exact full
//     W8_XE, forced_row_ids preservation, and sparse logits scatter.
// ============================================================================
ARCJET_TEST(v19_two_level_gpu_batched_m1_to_m16_scratch_plan_and_parity) {
  ASSERT_EQ(arcjet::xe::gemv::kTwoLevelGpuMaxM, 16u);
  ASSERT_EQ(arcjet::xe::gemv::kTwoLevelGpuStage1MaxChunk, 8u);

  // 12a. Scratch sizing across M = 1..16 and boundary rejections (0, 17).
  const size_t b1 = arcjet::xe::gemv::two_level_head_gpu_scratch_bytes(
      248320u, 2048u, 1u, 8192u, 128u);
  const size_t b8 = arcjet::xe::gemv::two_level_head_gpu_scratch_bytes(
      248320u, 2048u, 8u, 8192u, 128u);
  const size_t b12 = arcjet::xe::gemv::two_level_head_gpu_scratch_bytes(
      248320u, 2048u, 12u, 8192u, 128u);
  const size_t b16 = arcjet::xe::gemv::two_level_head_gpu_scratch_bytes(
      248320u, 2048u, 16u, 8192u, 128u);
  ASSERT_TRUE(b1 > 0u);
  ASSERT_TRUE(b8 > b1);
  ASSERT_TRUE(b12 > b8);
  ASSERT_TRUE(b16 > b12);
  ASSERT_TRUE(b16 < 32ULL * 1024u * 1024u);  // ~18 MiB for full 248K vocab at M=16
  ASSERT_EQ(arcjet::xe::gemv::two_level_head_gpu_scratch_bytes(248320u, 2048u, 0u, 8192u, 128u),
            0u);
  ASSERT_EQ(arcjet::xe::gemv::two_level_head_gpu_scratch_bytes(248320u, 2048u, 17u, 8192u, 128u),
            0u);

  // 12b. Pure host dispatch planner across M = 1..16.
  arcjet::xe::gemv::TwoLevelGpuDispatchPlan plan{};
  ASSERT_TRUE(!arcjet::xe::gemv::plan_two_level_gpu_dispatch(
      248320u, 0u, 4096u, 64u, 16u, 8192u, 128u, plan));
  ASSERT_TRUE(!arcjet::xe::gemv::plan_two_level_gpu_dispatch(
      248320u, 17u, 4096u, 64u, 16u, 8192u, 128u, plan));
  ASSERT_TRUE(!arcjet::xe::gemv::plan_two_level_gpu_dispatch(
      248320u, 12u, 4096u, 64u, 8u, 8192u, 128u, plan));  // M > scratch_max_m
  ASSERT_TRUE(!arcjet::xe::gemv::plan_two_level_gpu_dispatch(
      248320u, 12u, 4096u, 0u, 16u, 8192u, 128u, plan));  // K2 == 0

  for (uint32_t M = 1u; M <= 16u; ++M) {
    ASSERT_TRUE(arcjet::xe::gemv::plan_two_level_gpu_dispatch(
        248320u, M, 4096u, 64u, 16u, 8192u, 128u, plan));
    ASSERT_EQ(plan.M, M);
    ASSERT_EQ(plan.k1_eff, 4096u);
    ASSERT_EQ(plan.k2_eff, 64u);
    if (M <= 8u) {
      ASSERT_EQ(plan.num_stage1_slices, 1u);
      ASSERT_EQ(plan.stage1_slices[0].row_offset, 0u);
      ASSERT_EQ(plan.stage1_slices[0].row_count, M);
      ASSERT_TRUE(plan.stage1_slices[0].kernel_name != nullptr);
    } else {
      ASSERT_EQ(plan.num_stage1_slices, 2u);
      ASSERT_EQ(plan.stage1_slices[0].row_offset, 0u);
      ASSERT_EQ(plan.stage1_slices[0].row_count, 8u);
      ASSERT_EQ(std::string(plan.stage1_slices[0].kernel_name),
                std::string("lm_head_2lvl_stage1_bm8_kernel"));
      ASSERT_EQ(plan.stage1_slices[1].row_offset, 8u);
      ASSERT_EQ(plan.stage1_slices[1].row_count, M - 8u);
      ASSERT_EQ(std::string(plan.stage1_slices[1].kernel_name),
                std::string("lm_head_2lvl_stage1_bm") + std::to_string(M - 8u) + "_kernel");
    }
  }

  // 12c. `lm_head_two_level_gpu_f32` & `two_level_head_gpu_screen_and_refine` validation parity
  //      across M = 0, 12, 16, 17 (CODING_STANDARDS §5.5 `#ifdef ARCJET_ENABLE_GPU`).
  {
    arcjet::xe::XeExecContext empty_exec{};
    arcjet::xe::gemv::TwoLevelHeadMatrixView dummy_view{};
    dummy_view.w_full.dtype = arcjet::ArcjetDType::W8_XE;
    dummy_view.w_full.group_size = 32u;
    arcjet::xe::gemv::TwoLevelHeadGpuScratch dummy_scratch{};

    uint32_t dummy_argmax = 0u;
    arcjet::xe::gemv::TwoLevelHeadGpuOutput greedy_out{};
    greedy_out.argmax_ids_dev = &dummy_argmax;
    arcjet::xe::gemv::TwoLevelHeadGpuOutput empty_out{};

    ASSERT_TRUE(arcjet::xe::gemv::two_level_head_gpu_screen_and_refine(
                    empty_exec, dummy_view, nullptr, 0u, 64u, 32u, dummy_scratch, greedy_out)
                    .ok());
    ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::two_level_head_gpu_screen_and_refine(
                                   empty_exec, dummy_view, nullptr, 12u, 64u, 32u, dummy_scratch,
                                   empty_out)
                                   .error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
    ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::two_level_head_gpu_screen_and_refine(
                                   empty_exec, dummy_view, nullptr, 17u, 64u, 32u, dummy_scratch,
                                   greedy_out)
                                   .error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
    ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::lm_head_two_level_gpu_f32(
                                   empty_exec, dummy_view, nullptr, 17u, 64u, 32u, dummy_scratch,
                                   nullptr, nullptr)
                                   .error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
#ifdef ARCJET_ENABLE_GPU
    constexpr auto kExpectedErr = arcjet::ErrorCode::INVALID_ARGUMENT;
#else
    constexpr auto kExpectedErr = arcjet::ErrorCode::UNSUPPORTED;
#endif
    for (uint32_t M : {12u, 16u}) {
      ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::lm_head_two_level_gpu_f32(
                                     empty_exec, dummy_view, nullptr, M, 64u, 32u, dummy_scratch,
                                     nullptr, nullptr, &dummy_argmax)
                                     .error()),
                static_cast<int>(kExpectedErr));
      ASSERT_EQ(static_cast<int>(arcjet::xe::gemv::two_level_head_gpu_screen_and_refine(
                                     empty_exec, dummy_view, nullptr, M, 64u, 32u, dummy_scratch,
                                     greedy_out)
                                     .error()),
                static_cast<int>(kExpectedErr));
    }
  }

  // 12d. End-to-end OpenCL-C-as-C++ GPU emulation across M = 9, 12, 13, 16 (non-aligned V = 653,
  //      H = 384, W8_XE g32): bit-exact Stage-1 parity vs M = 1, 100% greedy argmax parity vs
  //      exact full-vocab W8_XE reference, forced_row_ids preservation, and sparse scatter.
  {
    constexpr uint32_t V = 653u;
    constexpr uint32_t H = 384u;
    constexpr uint16_t gs = 32u;
    constexpr uint32_t kMaxM = 16u;
    constexpr uint32_t kK1 = 160u;
    constexpr uint32_t kK2 = 32u;

    std::vector<uint32_t> ocols(32u);
    for (uint32_t i = 0u; i < 32u; ++i) ocols[i] = 4u + i * 11u;

    std::vector<float> W_f32, X_f32;
    generate_realistic_vocab_and_x(V, H, kMaxM, ocols, 95019u, W_f32, X_f32, 11.5f);
    std::vector<uint8_t> W8_pack;
    ASSERT_TRUE(
        arcjet::pack::quantize_f32_to_xe(arcjet::ArcjetDType::W8_XE, gs, V, H, W_f32.data(),
                                         W8_pack)
            .ok());

    arcjet::xe::gemv::TwoLevelHeadConfig cfg{};
    cfg.V = V;
    cfg.H = H;
    cfg.K1 = kK1;
    cfg.K2 = kK2;
    cfg.max_k2 = 64u;
    cfg.top_outl = 32u;
    cfg.max_m = kMaxM;
    cfg.build_gpu_plane = true;

    arcjet::xe::gemv::TwoLevelScreenedHead head;
    ASSERT_TRUE(head.build_from_w8_xe(W8_pack.data(), gs, cfg, ocols.data(), 32u).ok());

    // Exact full-vocab W8_XE argmax & M=1 GPU reference across all 16 rows.
    std::vector<uint32_t> exact_argmax(kMaxM, 0u);
    std::vector<float> ref_s1(static_cast<size_t>(kMaxM) * V, 0.0f);
    std::vector<uint32_t> ref_forced(kMaxM, 0u);
    std::vector<uint32_t> ref_cand_ids(static_cast<size_t>(kMaxM) * kK2, 0u);
    std::vector<float> ref_cand_logits(static_cast<size_t>(kMaxM) * kK2, 0.0f);
    for (uint32_t m = 0u; m < kMaxM; ++m) {
      float best_v = -std::numeric_limits<float>::infinity();
      uint32_t best_id = 0u;
      for (uint32_t v = 0u; v < V; ++v) {
        const float dot_v =
            ref_w8_xe_row_dot(W8_pack.data(), X_f32.data() + static_cast<size_t>(m) * H, v, V, H, gs);
        if (dot_v > best_v) {
          best_v = dot_v;
          best_id = v;
        }
      }
      exact_argmax[m] = best_id;
      ref_forced[m] = (best_id + 137u + m * 7u) % V;

      const auto g1 = v18_two_level_emu::run_two_level_gpu_emu(
          head.packed_host(), arcjet::ArcjetDType::W8_XE, gs, false, W8_pack.data(),
          X_f32.data() + static_cast<size_t>(m) * H, 1u, kK1, kK2, &ref_forced[m], false, 0u, 0u,
          /*use_4stripe_s1=*/true);
      ASSERT_EQ(g1.argmax_ids[0], exact_argmax[m]);
      std::copy(g1.s1_scores.begin(), g1.s1_scores.end(),
                ref_s1.begin() + static_cast<std::ptrdiff_t>(m * V));
      std::copy(g1.cand_ids.begin(), g1.cand_ids.end(),
                ref_cand_ids.begin() + static_cast<std::ptrdiff_t>(m * kK2));
      std::copy(g1.cand_logits.begin(), g1.cand_logits.end(),
                ref_cand_logits.begin() + static_cast<std::ptrdiff_t>(m * kK2));
    }

    for (uint32_t M : {9u, 12u, 13u, 16u}) {
      const auto gm = v18_two_level_emu::run_two_level_gpu_emu(
          head.packed_host(), arcjet::ArcjetDType::W8_XE, gs, false, W8_pack.data(), X_f32.data(),
          M, kK1, kK2, ref_forced.data(), /*do_scatter=*/true, V, 0u, /*use_4stripe_s1=*/true);

      // Bit-for-bit Stage-1 parity across all M rows (both bm8 slice 0 and bm{M-8} slice 1).
      for (size_t i = 0u; i < static_cast<size_t>(M) * V; ++i) {
        ASSERT_EQ(f32_bits(gm.s1_scores[i]), f32_bits(ref_s1[i]));
      }
      for (uint32_t m = 0u; m < M; ++m) {
        // 100% exact greedy parity vs full W8_XE.
        ASSERT_EQ(gm.argmax_ids[m], exact_argmax[m]);
        // Exact candidate ID & logit parity vs M=1 + forced_row_id presence + scatter check.
        bool saw_forced = false;
        for (uint32_t c = 0u; c < kK2; ++c) {
          const uint32_t id = gm.cand_ids[static_cast<size_t>(m) * kK2 + c];
          const float lg = gm.cand_logits[static_cast<size_t>(m) * kK2 + c];
          ASSERT_EQ(id, ref_cand_ids[static_cast<size_t>(m) * kK2 + c]);
          ASSERT_EQ(f32_bits(lg), f32_bits(ref_cand_logits[static_cast<size_t>(m) * kK2 + c]));
          if (id == ref_forced[m]) saw_forced = true;
          ASSERT_EQ(f32_bits(gm.scatter_logits[static_cast<size_t>(m) * V + id]), f32_bits(lg));
        }
        ASSERT_TRUE(saw_forced);
      }
    }
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
