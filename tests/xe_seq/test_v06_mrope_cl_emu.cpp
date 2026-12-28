// V06 (branch vision/v06-mrope) -- host execution of the PRODUCTION 3-axis M-RoPE kernels
// (`*_mrope`, appended to qsa_fused.cl) next to their legacy twins, through the
// OpenCL-C-as-C++ shim.
//
// Two properties are checked for every kernel:
//   1. with pos3 = (row, row, row) the mrope kernel is BIT-IDENTICAL to today's kernel
//      (same bytes in every output buffer), and
//   2. with distinct (t, h, w) it matches `arcjet::cpu::apply_partial_mrope_interleaved`
//      (src/kernels/cpu/qsa_ref.cpp) applied to the kernel's own pre-rope values, and the
//      same comparison against the legacy `row` angle is far outside tolerance.
//
// The legacy kernels are extracted from the same file and run unchanged, so a change to
// their text would break this test as well as the extraction diff in
// scripts/v06_mrope_kernel_unchanged.py.

#include "test_harness.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "cl_xmx_cpu_shim.h"

#include "v06_mrope_kernels.inc"

#include "xe_seq_mrope.h"

namespace {

constexpr uint kHd = 64;        // head_dim (q8g32 needs a multiple of 32)
constexpr uint kRot = 64;       // rotary_dim
constexpr uint kIdxHd = 64;     // indexer_head_dim
constexpr uint kNqh = 2;        // num_q_heads
constexpr uint kNkh = 1;        // num_kv_heads
constexpr uint kIdxNh = 2;      // indexer_n_heads
constexpr uint kKpool = 4;
constexpr float kTheta = 10000.0f;
constexpr float kEps = 1e-6f;
// ADR-0010 section 2.1 [read]: 32 frequencies, H overwrites 1,4,...,31 and W overwrites
// 2,5,...,29, i.e. mrope_section = {11, 11, 10} for this head. The axis map itself is what
// the test exercises; the value only has to match between kernel and CPU reference.
constexpr uint kSecH = 11u;
constexpr uint kSecW = 10u;

template <typename F>
void run_wgs(uint num_wgs, F&& body) {
  cl_xmx::launch_nd(num_wgs, 1u, 64u, 16u, std::forward<F>(body));
}

std::vector<float> rand_vec(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

template <typename T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

/// Rotate one head in place with the CPU reference (`qsa_ref.cpp`).
void ref_rope(std::vector<float>& x, size_t head_dim, size_t rotary_dim, uint32_t pt, uint32_t ph,
              uint32_t pw) {
  // section = {t, h, w}: the reference reads [1] for H and [2] for W.
  arcjet::cpu::apply_partial_mrope_interleaved(x.data(), 1, head_dim, rotary_dim, pt, ph, pw,
                                               kTheta, {11u, kSecH, kSecW});
}

// ---------------------------------------------------------------------------
// 1. Fused QKV prep + Q8g32 KV append
// ---------------------------------------------------------------------------
struct PrepOut {
  std::vector<float> q, gate, dbg_q, dbg_k;
  std::vector<uchar> k_cache, v_cache;
};

PrepOut run_prepare(bool mrope, const std::vector<float>& qg, const std::vector<float>& k,
                    const std::vector<float>& v, const std::vector<float>& q_norm,
                    const std::vector<float>& k_norm, uint pos0, uint T,
                    const std::vector<uint32_t>& pos3) {
  const uint q_dim = kNqh * kHd;
  const uint kv_dim = kNkh * kHd;
  const uint num_groups = kHd >> 5;
  const uint head_bytes = kHd + num_groups * 4u;
  const uint kv_row_bytes = kNkh * head_bytes;
  PrepOut o;
  o.q.assign(T * q_dim, 0.0f);
  o.gate.assign(T * q_dim, 0.0f);
  o.dbg_q.assign(T * q_dim, 0.0f);
  o.dbg_k.assign(T * kv_dim, 0.0f);
  o.k_cache.assign((pos0 + T) * kv_row_bytes, 0u);
  o.v_cache.assign((pos0 + T) * kv_row_bytes, 0u);
  const uint wgs = T * (kNqh + kNkh);
  if (mrope) {
    run_wgs(wgs, [&] {
      qsa_prepare_qkv_q8g32_mrope_kernel(qg.data(), k.data(), v.data(), q_norm.data(),
                                         k_norm.data(), o.q.data(), o.gate.data(),
                                         o.k_cache.data(), o.v_cache.data(), o.dbg_q.data(),
                                         o.dbg_k.data(), pos0, T, kNqh, kNkh, kHd, kRot, kTheta,
                                         kEps, pos3.data(), kSecH, kSecW);
    });
  } else {
    run_wgs(wgs, [&] {
      qsa_prepare_qkv_q8g32_kernel(qg.data(), k.data(), v.data(), q_norm.data(), k_norm.data(),
                                   o.q.data(), o.gate.data(), o.k_cache.data(), o.v_cache.data(),
                                   o.dbg_q.data(), o.dbg_k.data(), pos0, T, kNqh, kNkh, kHd,
                                   kRot, kTheta, kEps);
    });
  }
  return o;
}

/// Dequantize one q8g32 head row (`code * scale + min`, group of 32 elements).
std::vector<float> deq_row(const uchar* row, uint head_dim) {
  const uint num_groups = head_dim >> 5;
  std::vector<float> out(head_dim);
  for (uint g = 0; g < num_groups; ++g) {
    half2 sm;
    std::memcpy(&sm, row + head_dim + 4u * g, sizeof(sm));
    const float scale = static_cast<float>(sm.x);
    const float mn = static_cast<float>(sm.y);
    for (uint i = 0; i < 32u; ++i) {
      out[g * 32u + i] = mn + static_cast<float>(row[g * 32u + i]) * scale;
    }
  }
  return out;
}

}  // namespace

ARCJET_TEST(v06_prepare_q8g32_mrope_bit_exact_and_matches_cpu_ref) {
  const uint T = 3u, pos0 = 5u;
  const uint q_dim = kNqh * kHd, kv_dim = kNkh * kHd;
  const uint num_groups = kHd >> 5;
  const uint head_bytes = kHd + num_groups * 4u;
  const uint kv_row_bytes = kNkh * head_bytes;
  const auto qg = rand_vec(T * 2u * q_dim, 11u);
  const auto k = rand_vec(T * kv_dim, 12u);
  const auto v = rand_vec(T * kv_dim, 13u);
  const auto q_norm = rand_vec(kHd, 14u);
  const auto k_norm = rand_vec(kHd, 15u);

  // (a) t == h == w == row: the mrope kernel must reproduce today's kernel bit for bit.
  std::vector<uint32_t> same(T * 3u);
  for (uint t = 0; t < T; ++t) {
    same[3u * t + 0u] = pos0 + t;
    same[3u * t + 1u] = pos0 + t;
    same[3u * t + 2u] = pos0 + t;
  }
  const PrepOut legacy = run_prepare(false, qg, k, v, q_norm, k_norm, pos0, T, same);
  const PrepOut twin = run_prepare(true, qg, k, v, q_norm, k_norm, pos0, T, same);
  ASSERT_TRUE(same_bytes(legacy.q, twin.q));
  ASSERT_TRUE(same_bytes(legacy.gate, twin.gate));
  ASSERT_TRUE(same_bytes(legacy.k_cache, twin.k_cache));
  ASSERT_TRUE(same_bytes(legacy.v_cache, twin.v_cache));

  // (b) image rows: t constant, h = row, w = column (ADR-0010 section 2.1 layout).
  const uint32_t axes[3][3] = {{3u, 3u, 3u}, {3u, 3u, 4u}, {3u, 4u, 3u}};
  std::vector<uint32_t> pos3(T * 3u);
  for (uint t = 0; t < T; ++t) {
    pos3[3u * t + 0u] = axes[t][0];
    pos3[3u * t + 1u] = axes[t][1];
    pos3[3u * t + 2u] = axes[t][2];
  }
  const PrepOut img = run_prepare(true, qg, k, v, q_norm, k_norm, pos0, T, pos3);

  float worst_q = 0.0f, worst_q_row = 0.0f;
  for (uint t = 0; t < T; ++t) {
    for (uint h = 0; h < kNqh; ++h) {
      std::vector<float> want(img.dbg_q.begin() + t * q_dim + h * kHd,
                              img.dbg_q.begin() + t * q_dim + (h + 1u) * kHd);
      std::vector<float> row_ref = want;
      ref_rope(want, kHd, kRot, axes[t][0], axes[t][1], axes[t][2]);
      ref_rope(row_ref, kHd, kRot, pos0 + t, pos0 + t, pos0 + t);
      const float* got = img.q.data() + t * q_dim + h * kHd;
      for (uint d = 0; d < kHd; ++d) {
        worst_q = std::fmax(worst_q, std::fabs(got[d] - want[d]));
        worst_q_row = std::fmax(worst_q_row, std::fabs(got[d] - row_ref[d]));
      }
    }
  }
  ASSERT_TRUE(worst_q < 2e-4f);
  ASSERT_TRUE(worst_q_row > 20.0f * worst_q);

  // K: the cache row is quantised, so compare the dequantised value inside one step.
  float worst_k = 0.0f, worst_k_row = 0.0f;
  for (uint t = 0; t < T; ++t) {
    std::vector<float> want(img.dbg_k.begin() + t * kv_dim, img.dbg_k.begin() + (t + 1u) * kv_dim);
    std::vector<float> row_ref = want;
    ref_rope(want, kHd, kRot, axes[t][0], axes[t][1], axes[t][2]);
    ref_rope(row_ref, kHd, kRot, pos0 + t, pos0 + t, pos0 + t);
    const std::vector<float> got =
        deq_row(img.k_cache.data() + (pos0 + t) * kv_row_bytes, kHd);
    float scale = 0.0f;
    for (uint g = 0; g < num_groups; ++g) {
      half2 sm;
      std::memcpy(&sm, img.k_cache.data() + (pos0 + t) * kv_row_bytes + kHd + 4u * g, sizeof(sm));
      scale = std::fmax(scale, static_cast<float>(sm.x));
    }
    for (uint d = 0; d < kHd; ++d) {
      worst_k = std::fmax(worst_k, std::fabs(got[d] - want[d]));
      worst_k_row = std::fmax(worst_k_row, std::fabs(got[d] - row_ref[d]));
    }
    ASSERT_TRUE(worst_k <= scale + 1e-3f);
  }
  ASSERT_TRUE(worst_k_row > 20.0f * worst_k);
}

// ---------------------------------------------------------------------------
// 2. Indexer Q + idx_k_raw append
// ---------------------------------------------------------------------------
ARCJET_TEST(v06_indexer_q_kraw_mrope_bit_exact_and_matches_cpu_ref) {
  const uint T = 3u, pos0 = 5u;
  const auto iq = rand_vec(T * kIdxNh * kIdxHd, 21u);
  const auto ik = rand_vec(T * kIdxHd, 22u);
  const auto iq_norm = rand_vec(kIdxHd, 23u);

  auto run = [&](bool mrope, const std::vector<uint32_t>& pos3, std::vector<float>& q_out,
                 std::vector<ushort>& kraw) {
    q_out.assign(T * kIdxNh * kIdxHd, 0.0f);
    kraw.assign((pos0 + T) * kIdxHd, 0u);
    const uint wgs = T * (kIdxNh + 1u);
    if (mrope) {
      run_wgs(wgs, [&] {
        qsa_indexer_q_kraw_fused_mrope_kernel(iq.data(), ik.data(), iq_norm.data(), q_out.data(),
                                              kraw.data(), pos0, T, kIdxNh, kIdxHd, kRot, kTheta,
                                              kEps, pos3.data(), kSecH, kSecW);
      });
    } else {
      run_wgs(wgs, [&] {
        qsa_indexer_q_kraw_fused_kernel(iq.data(), ik.data(), iq_norm.data(), q_out.data(),
                                        kraw.data(), pos0, T, kIdxNh, kIdxHd, kRot, kTheta, kEps);
      });
    }
  };

  std::vector<uint32_t> same(T * 3u);
  for (uint t = 0; t < T; ++t) {
    same[3u * t + 0u] = pos0 + t;
    same[3u * t + 1u] = pos0 + t;
    same[3u * t + 2u] = pos0 + t;
  }
  std::vector<float> q_legacy, q_twin;
  std::vector<ushort> kraw_legacy, kraw_twin;
  run(false, same, q_legacy, kraw_legacy);
  run(true, same, q_twin, kraw_twin);
  ASSERT_TRUE(same_bytes(q_legacy, q_twin));
  ASSERT_TRUE(same_bytes(kraw_legacy, kraw_twin));

  const uint32_t axes[3][3] = {{7u, 2u, 9u}, {7u, 3u, 9u}, {7u, 3u, 10u}};
  std::vector<uint32_t> pos3(T * 3u);
  for (uint t = 0; t < T; ++t) {
    pos3[3u * t + 0u] = axes[t][0];
    pos3[3u * t + 1u] = axes[t][1];
    pos3[3u * t + 2u] = axes[t][2];
  }
  std::vector<float> q_img;
  std::vector<ushort> kraw_img;
  run(true, pos3, q_img, kraw_img);

  float worst = 0.0f, worst_row = 0.0f;
  for (uint t = 0; t < T; ++t) {
    for (uint h = 0; h < kIdxNh; ++h) {
      const float* src = iq.data() + (t * kIdxNh + h) * kIdxHd;
      double sq = 0.0;
      for (uint d = 0; d < kIdxHd; ++d) sq += static_cast<double>(src[d]) * src[d];
      const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / kIdxHd) + kEps);
      std::vector<float> want(kIdxHd), row_ref(kIdxHd);
      for (uint d = 0; d < kIdxHd; ++d) {
        want[d] = src[d] * inv_rms * iq_norm[d];
        row_ref[d] = want[d];
      }
      ref_rope(want, kIdxHd, kRot, axes[t][0], axes[t][1], axes[t][2]);
      ref_rope(row_ref, kIdxHd, kRot, pos0 + t, pos0 + t, pos0 + t);
      const float* got = q_img.data() + (t * kIdxNh + h) * kIdxHd;
      for (uint d = 0; d < kIdxHd; ++d) {
        worst = std::fmax(worst, std::fabs(got[d] - want[d]));
        worst_row = std::fmax(worst_row, std::fabs(got[d] - row_ref[d]));
      }
    }
  }
  ASSERT_TRUE(worst < 2e-5f);
  ASSERT_TRUE(worst_row > 20.0f * worst);
}

// ---------------------------------------------------------------------------
// 3. Pooled indexer keys (FP16 and INT8) with a host-chosen per-pool position
// ---------------------------------------------------------------------------
ARCJET_TEST(v06_pooled_key_mrope_bit_exact_and_matches_cpu_ref) {
  const uint num_pools = 2u;
  const uint rows = num_pools * kKpool;
  std::vector<ushort> kraw(rows * kIdxHd);
  {
    const auto vals = rand_vec(rows * kIdxHd, 31u);
    for (size_t i = 0; i < vals.size(); ++i) kraw[i] = f32_to_u16(vals[i]);
  }
  const auto ik_norm = rand_vec(kIdxHd, 32u);

  auto run_fp16 = [&](bool mrope, const std::vector<uint32_t>& pool_pos3,
                      std::vector<ushort>& pool) {
    pool.assign(num_pools * kIdxHd, 0u);
    if (mrope) {
      run_wgs(num_pools, [&] {
        qsa_indexer_k_pool_mrope_kernel(kraw.data(), ik_norm.data(), pool.data(), 0u, num_pools,
                                        kIdxHd, kRot, kTheta, kKpool, kEps, pool_pos3.data(),
                                        kSecH, kSecW);
      });
    } else {
      run_wgs(num_pools, [&] {
        qsa_indexer_k_pool_kernel(kraw.data(), ik_norm.data(), pool.data(), 0u, num_pools, kIdxHd,
                                  kRot, kTheta, kKpool, kEps);
      });
    }
  };
  auto run_i8 = [&](bool mrope, const std::vector<uint32_t>& pool_pos3, std::vector<char>& pool,
                    std::vector<ushort>& scale) {
    pool.assign(num_pools * kIdxHd, 0);
    scale.assign(num_pools, 0u);
    if (mrope) {
      run_wgs(num_pools, [&] {
        qsa_indexer_k_pool_i8_append_mrope_kernel(kraw.data(), ik_norm.data(), nullptr,
                                                  pool.data(), scale.data(), 0u, num_pools,
                                                  kIdxHd, kRot, kTheta, kKpool, kEps,
                                                  pool_pos3.data(), kSecH, kSecW);
      });
    } else {
      run_wgs(num_pools, [&] {
        qsa_indexer_k_pool_i8_append_kernel(kraw.data(), ik_norm.data(), nullptr, pool.data(),
                                            scale.data(), nullptr, 0u, 0u, num_pools, kIdxHd,
                                            kRot, kTheta, kKpool, kEps);
      });
    }
  };

  std::vector<uint32_t> same(num_pools * 3u);
  for (uint b = 0; b < num_pools; ++b) {
    for (uint a = 0; a < 3u; ++a) same[3u * b + a] = b * kKpool;
  }
  std::vector<ushort> p_legacy, p_twin, s_legacy, s_twin;
  std::vector<char> i8_legacy, i8_twin;
  run_fp16(false, same, p_legacy);
  run_fp16(true, same, p_twin);
  run_i8(false, same, i8_legacy, s_legacy);
  run_i8(true, same, i8_twin, s_twin);
  ASSERT_TRUE(same_bytes(p_legacy, p_twin));
  ASSERT_TRUE(same_bytes(i8_legacy, i8_twin));
  ASSERT_TRUE(same_bytes(s_legacy, s_twin));

  // A pooled block inside an image: the host decides the position (first token of the block).
  const uint32_t axes[2][3] = {{3u, 3u, 3u}, {3u, 4u, 3u}};
  std::vector<uint32_t> pool_pos3(num_pools * 3u);
  for (uint b = 0; b < num_pools; ++b) {
    pool_pos3[3u * b + 0u] = axes[b][0];
    pool_pos3[3u * b + 1u] = axes[b][1];
    pool_pos3[3u * b + 2u] = axes[b][2];
  }
  std::vector<ushort> p_img, s_img;
  std::vector<char> i8_img;
  run_fp16(true, pool_pos3, p_img);
  run_i8(true, pool_pos3, i8_img, s_img);

  float worst = 0.0f, worst_row = 0.0f, worst_i8 = 0.0f, worst_i8_row = 0.0f;
  for (uint b = 0; b < num_pools; ++b) {
    std::vector<float> mean(kIdxHd);
    for (uint d = 0; d < kIdxHd; ++d) {
      float acc = 0.0f;
      for (uint r = 0; r < kKpool; ++r) {
        acc += static_cast<float>(as_half(kraw[(b * kKpool + r) * kIdxHd + d]));
      }
      mean[d] = acc / static_cast<float>(kKpool);
    }
    double sq = 0.0;
    for (uint d = 0; d < kIdxHd; ++d) sq += static_cast<double>(mean[d]) * mean[d];
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / kIdxHd) + kEps);
    std::vector<float> want(kIdxHd), row_ref(kIdxHd);
    for (uint d = 0; d < kIdxHd; ++d) {
      want[d] = mean[d] * inv_rms * ik_norm[d];
      row_ref[d] = want[d];
    }
    ref_rope(want, kIdxHd, kRot, axes[b][0], axes[b][1], axes[b][2]);
    ref_rope(row_ref, kIdxHd, kRot, b * kKpool, b * kKpool, b * kKpool);
    const float scale = static_cast<float>(as_half(s_img[b]));
    for (uint d = 0; d < kIdxHd; ++d) {
      const float got = static_cast<float>(as_half(p_img[b * kIdxHd + d]));
      worst = std::fmax(worst, std::fabs(got - want[d]));
      worst_row = std::fmax(worst_row, std::fabs(got - row_ref[d]));
      const float got_i8 = static_cast<float>(i8_img[b * kIdxHd + d]) * scale;
      worst_i8 = std::fmax(worst_i8, std::fabs(got_i8 - want[d]));
      worst_i8_row = std::fmax(worst_i8_row, std::fabs(got_i8 - row_ref[d]));
    }
  }
  ASSERT_TRUE(worst < 5e-3f);
  ASSERT_TRUE(worst_row > 20.0f * worst);
  ASSERT_TRUE(worst_i8 < 5e-2f);
  ASSERT_TRUE(worst_i8_row > 5.0f * worst_i8);
}

// ---------------------------------------------------------------------------
// 4. Single-token fused decode (FP16 and INT8 pool variants)
// ---------------------------------------------------------------------------
ARCJET_TEST(v06_decode_fused_mrope_bit_exact_and_matches_cpu_ref) {
  const uint pos0 = 7u;  // (pos0 + 1) % kpool == 0 -> the pooled branch runs for block 1
  const uint b = pos0 / kKpool;
  const auto iq = rand_vec(kIdxNh * kIdxHd, 41u);
  const auto ik = rand_vec(kIdxHd, 42u);
  const auto iq_norm = rand_vec(kIdxHd, 43u);
  const auto ik_norm = rand_vec(kIdxHd, 44u);
  std::vector<ushort> kraw_seed((pos0 + 1u) * kIdxHd);
  {
    const auto vals = rand_vec(kraw_seed.size(), 45u);
    for (size_t i = 0; i < vals.size(); ++i) kraw_seed[i] = f32_to_u16(vals[i]);
  }

  struct Out {
    std::vector<float> q;
    std::vector<ushort> kraw, pool, scale;
    std::vector<char> i8;
  };
  auto run = [&](bool mrope, bool i8_path, const std::vector<uint32_t>& pos3,
                 const std::vector<uint32_t>& pool_pos3) {
    Out o;
    o.q.assign(kIdxNh * kIdxHd, 0.0f);
    o.kraw = kraw_seed;
    o.pool.assign((b + 1u) * kIdxHd, 0u);
    o.scale.assign(b + 1u, 0u);
    o.i8.assign((b + 1u) * kIdxHd, 0);
    const uint wgs = kIdxNh + 1u;
    if (!i8_path && !mrope) {
      run_wgs(wgs, [&] {
        qsa_indexer_q_kraw_kpool_decode_kernel(iq.data(), ik.data(), iq_norm.data(),
                                               ik_norm.data(), o.q.data(), o.kraw.data(),
                                               o.pool.data(), pos0, kIdxNh, kIdxHd, kRot, kTheta,
                                               kKpool, kEps);
      });
    } else if (!i8_path && mrope) {
      run_wgs(wgs, [&] {
        qsa_indexer_q_kraw_kpool_decode_mrope_kernel(iq.data(), ik.data(), iq_norm.data(),
                                                     ik_norm.data(), o.q.data(), o.kraw.data(),
                                                     o.pool.data(), pos0, kIdxNh, kIdxHd, kRot,
                                                     kTheta, kKpool, kEps, pos3.data(),
                                                     pool_pos3.data(), kSecH, kSecW);
      });
    } else if (i8_path && !mrope) {
      run_wgs(wgs, [&] {
        qsa_indexer_q_kraw_kpool_i8_decode_kernel(iq.data(), ik.data(), iq_norm.data(),
                                                  ik_norm.data(), o.q.data(), o.kraw.data(),
                                                  o.pool.data(), o.i8.data(), o.scale.data(),
                                                  nullptr, 0u, pos0, kIdxNh, kIdxHd, kRot, kTheta,
                                                  kKpool, kEps);
      });
    } else {
      run_wgs(wgs, [&] {
        qsa_indexer_q_kraw_kpool_i8_decode_mrope_kernel(
            iq.data(), ik.data(), iq_norm.data(), ik_norm.data(), o.q.data(), o.kraw.data(),
            o.pool.data(), o.i8.data(), o.scale.data(), pos0, kIdxNh, kIdxHd, kRot, kTheta,
            kKpool, kEps, pos3.data(), pool_pos3.data(), kSecH, kSecW);
      });
    }
    return o;
  };

  const std::vector<uint32_t> same_row = {pos0, pos0, pos0};
  // `pool_pos3` holds 3 entries per pool block, indexed by block: fill every block up to b.
  std::vector<uint32_t> same_pool((b + 1u) * 3u);
  for (uint pb = 0; pb <= b; ++pb) {
    for (uint a = 0; a < 3u; ++a) same_pool[3u * pb + a] = pb * kKpool;
  }
  const Out legacy = run(false, false, same_row, same_pool);
  const Out twin = run(true, false, same_row, same_pool);
  ASSERT_TRUE(same_bytes(legacy.q, twin.q));
  ASSERT_TRUE(same_bytes(legacy.kraw, twin.kraw));
  if (!same_bytes(legacy.pool, twin.pool)) {
    for (size_t i = 0; i < legacy.pool.size(); ++i) {
      if (legacy.pool[i] != twin.pool[i]) {
        std::printf("  [dbg] pool differs at %zu: legacy=%u twin=%u\n", i,
                    static_cast<unsigned>(legacy.pool[i]), static_cast<unsigned>(twin.pool[i]));
        break;
      }
    }
  }
  ASSERT_TRUE(same_bytes(legacy.pool, twin.pool));
  const Out legacy_i8 = run(false, true, same_row, same_pool);
  const Out twin_i8 = run(true, true, same_row, same_pool);
  ASSERT_TRUE(same_bytes(legacy_i8.q, twin_i8.q));
  ASSERT_TRUE(same_bytes(legacy_i8.pool, twin_i8.pool));
  ASSERT_TRUE(same_bytes(legacy_i8.i8, twin_i8.i8));
  ASSERT_TRUE(same_bytes(legacy_i8.scale, twin_i8.scale));

  // Decode after an image: all three axes carry the conversation offset.
  const std::vector<uint32_t> pos3 = {63u, 63u, 63u};
  std::vector<uint32_t> pool_pos3((b + 1u) * 3u, 0u);
  pool_pos3[3u * b + 0u] = 3u;
  pool_pos3[3u * b + 1u] = 4u;
  pool_pos3[3u * b + 2u] = 3u;
  const Out img = run(true, false, pos3, pool_pos3);
  const Out img_i8 = run(true, true, pos3, pool_pos3);

  float worst = 0.0f, worst_row = 0.0f;
  for (uint h = 0; h < kIdxNh; ++h) {
    const float* src = iq.data() + h * kIdxHd;
    double sq = 0.0;
    for (uint d = 0; d < kIdxHd; ++d) sq += static_cast<double>(src[d]) * src[d];
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / kIdxHd) + kEps);
    std::vector<float> want(kIdxHd), row_ref(kIdxHd);
    for (uint d = 0; d < kIdxHd; ++d) {
      want[d] = src[d] * inv_rms * iq_norm[d];
      row_ref[d] = want[d];
    }
    ref_rope(want, kIdxHd, kRot, pos3[0], pos3[1], pos3[2]);
    ref_rope(row_ref, kIdxHd, kRot, pos0, pos0, pos0);
    for (uint d = 0; d < kIdxHd; ++d) {
      worst = std::fmax(worst, std::fabs(img.q[h * kIdxHd + d] - want[d]));
      worst_row = std::fmax(worst_row, std::fabs(img.q[h * kIdxHd + d] - row_ref[d]));
    }
  }
  ASSERT_TRUE(worst < 5e-5f);
  ASSERT_TRUE(worst_row > 20.0f * worst);

  // The pooled key of block b, rotated with the host-chosen pool position.
  std::vector<float> mean(kIdxHd);
  for (uint d = 0; d < kIdxHd; ++d) {
    float acc = 0.0f;
    for (uint r = 0; r < kKpool; ++r) {
      acc += static_cast<float>(as_half(img.kraw[(b * kKpool + r) * kIdxHd + d]));
    }
    mean[d] = acc / static_cast<float>(kKpool);
  }
  double sq = 0.0;
  for (uint d = 0; d < kIdxHd; ++d) sq += static_cast<double>(mean[d]) * mean[d];
  const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / kIdxHd) + kEps);
  std::vector<float> want(kIdxHd), row_ref(kIdxHd);
  for (uint d = 0; d < kIdxHd; ++d) {
    want[d] = mean[d] * inv_rms * ik_norm[d];
    row_ref[d] = want[d];
  }
  ref_rope(want, kIdxHd, kRot, pool_pos3[3u * b + 0u], pool_pos3[3u * b + 1u],
           pool_pos3[3u * b + 2u]);
  ref_rope(row_ref, kIdxHd, kRot, b * kKpool, b * kKpool, b * kKpool);
  float worst_pool = 0.0f, worst_pool_row = 0.0f;
  for (uint d = 0; d < kIdxHd; ++d) {
    const float got = static_cast<float>(as_half(img.pool[b * kIdxHd + d]));
    worst_pool = std::fmax(worst_pool, std::fabs(got - want[d]));
    worst_pool_row = std::fmax(worst_pool_row, std::fabs(got - row_ref[d]));
  }
  ASSERT_TRUE(worst_pool < 5e-3f);
  ASSERT_TRUE(worst_pool_row > 20.0f * worst_pool);

  // The INT8 twin must agree with the FP16 twin's pooled key up to its own quantisation.
  const float scale = static_cast<float>(as_half(img_i8.scale[b]));
  float worst_i8 = 0.0f;
  for (uint d = 0; d < kIdxHd; ++d) {
    const float got = static_cast<float>(img_i8.i8[b * kIdxHd + d]) * scale;
    worst_i8 = std::fmax(worst_i8, std::fabs(got - want[d]));
  }
  ASSERT_TRUE(worst_i8 < 5e-2f);
}

// ===========================================================================
// V06 follow-up: cases that kill the mutations the first review found surviving.
// ===========================================================================

namespace {

/// Rotate one head in place with an explicit (H, W) section size.
void ref_rope_sec(std::vector<float>& x, size_t head_dim, size_t rotary_dim, uint32_t pt,
                  uint32_t ph, uint32_t pw, uint32_t sec_h, uint32_t sec_w) {
  arcjet::cpu::apply_partial_mrope_interleaved(x.data(), 1, head_dim, rotary_dim, pt, ph, pw,
                                               kTheta, {11u, sec_h, sec_w});
}

/// Host reference for one pooled block: mean over `kpool` FP16 rows, RMSNorm, norm weight.
std::vector<float> pool_pre_rope(const std::vector<ushort>& kraw, uint b, uint head_dim,
                                 const std::vector<float>& k_norm) {
  std::vector<float> mean(head_dim);
  for (uint d = 0; d < head_dim; ++d) {
    float acc = 0.0f;
    for (uint r = 0; r < kKpool; ++r) {
      acc += static_cast<float>(as_half(kraw[(b * kKpool + r) * head_dim + d]));
    }
    mean[d] = acc / static_cast<float>(kKpool);
  }
  double sq = 0.0;
  for (uint d = 0; d < head_dim; ++d) sq += static_cast<double>(mean[d]) * mean[d];
  const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / head_dim) + kEps);
  std::vector<float> out(head_dim);
  for (uint d = 0; d < head_dim; ++d) out[d] = mean[d] * inv_rms * k_norm[d];
  return out;
}

constexpr ushort kPoolSentinel = 0xBEEFu;
constexpr ushort kScaleSentinel = 0x1234u;
constexpr char kI8Sentinel = 0x5A;

struct DecodeOut {
  std::vector<float> q;
  std::vector<ushort> kraw, pool, scale;
  std::vector<char> i8;
};

}  // namespace

// ---------------------------------------------------------------------------
// 5. Half-block guard: a pooled key may only be written when its block is complete.
//    Kills: `((pos0 + 1) % kpool) == 0` removed from the two fused decode kernels.
// ---------------------------------------------------------------------------
ARCJET_TEST(v06_decode_pool_guard_every_pos0_mod_kpool) {
  const uint kMaxPos0 = 7u;
  const auto iq = rand_vec(kIdxNh * kIdxHd, 51u);
  const auto ik = rand_vec(kIdxHd, 52u);
  const auto iq_norm = rand_vec(kIdxHd, 53u);
  const auto ik_norm = rand_vec(kIdxHd, 54u);
  std::vector<ushort> kraw_seed((kMaxPos0 + 1u) * kIdxHd);
  {
    const auto vals = rand_vec(kraw_seed.size(), 55u);
    for (size_t i = 0; i < vals.size(); ++i) kraw_seed[i] = f32_to_u16(vals[i]);
  }

  for (uint pos0 = 0u; pos0 <= kMaxPos0; ++pos0) {
    const uint b = pos0 / kKpool;
    const bool complete = ((pos0 + 1u) % kKpool) == 0u;
    const uint num_blocks = b + 1u;
    const std::vector<uint32_t> pos3 = {pos0, pos0, pos0};
    std::vector<uint32_t> pool_pos3(num_blocks * 3u);
    for (uint pb = 0; pb < num_blocks; ++pb) {
      for (uint a = 0; a < 3u; ++a) pool_pos3[3u * pb + a] = pb * kKpool;
    }

    auto run = [&](bool mrope, bool i8_path) {
      DecodeOut o;
      o.q.assign(kIdxNh * kIdxHd, 0.0f);
      o.kraw = kraw_seed;
      o.pool.assign(num_blocks * kIdxHd, kPoolSentinel);
      o.scale.assign(num_blocks, kScaleSentinel);
      o.i8.assign(num_blocks * kIdxHd, kI8Sentinel);
      const uint wgs = kIdxNh + 1u;
      if (!i8_path && !mrope) {
        run_wgs(wgs, [&] {
          qsa_indexer_q_kraw_kpool_decode_kernel(iq.data(), ik.data(), iq_norm.data(),
                                                 ik_norm.data(), o.q.data(), o.kraw.data(),
                                                 o.pool.data(), pos0, kIdxNh, kIdxHd, kRot, kTheta,
                                                 kKpool, kEps);
        });
      } else if (!i8_path && mrope) {
        run_wgs(wgs, [&] {
          qsa_indexer_q_kraw_kpool_decode_mrope_kernel(
              iq.data(), ik.data(), iq_norm.data(), ik_norm.data(), o.q.data(), o.kraw.data(),
              o.pool.data(), pos0, kIdxNh, kIdxHd, kRot, kTheta, kKpool, kEps, pos3.data(),
              pool_pos3.data(), kSecH, kSecW);
        });
      } else if (i8_path && !mrope) {
        run_wgs(wgs, [&] {
          qsa_indexer_q_kraw_kpool_i8_decode_kernel(
              iq.data(), ik.data(), iq_norm.data(), ik_norm.data(), o.q.data(), o.kraw.data(),
              o.pool.data(), o.i8.data(), o.scale.data(), nullptr, 0u, pos0, kIdxNh, kIdxHd, kRot,
              kTheta, kKpool, kEps);
        });
      } else {
        run_wgs(wgs, [&] {
          qsa_indexer_q_kraw_kpool_i8_decode_mrope_kernel(
              iq.data(), ik.data(), iq_norm.data(), ik_norm.data(), o.q.data(), o.kraw.data(),
              o.pool.data(), o.i8.data(), o.scale.data(), pos0, kIdxNh, kIdxHd, kRot, kTheta,
              kKpool, kEps, pos3.data(), pool_pos3.data(), kSecH, kSecW);
        });
      }
      return o;
    };

    const DecodeOut legacy = run(false, false);
    const DecodeOut twin = run(true, false);
    ASSERT_TRUE(same_bytes(legacy.q, twin.q));
    ASSERT_TRUE(same_bytes(legacy.kraw, twin.kraw));
    ASSERT_TRUE(same_bytes(legacy.pool, twin.pool));
    const DecodeOut legacy_i8 = run(false, true);
    const DecodeOut twin_i8 = run(true, true);
    ASSERT_TRUE(same_bytes(legacy_i8.q, twin_i8.q));
    ASSERT_TRUE(same_bytes(legacy_i8.pool, twin_i8.pool));
    ASSERT_TRUE(same_bytes(legacy_i8.i8, twin_i8.i8));
    ASSERT_TRUE(same_bytes(legacy_i8.scale, twin_i8.scale));

    if (!complete) {
      // Half block: neither the FP16 nor the INT8 twin may touch any pooled row.
      for (size_t i = 0; i < twin.pool.size(); ++i) {
        ASSERT_EQ(twin.pool[i], kPoolSentinel);
        ASSERT_EQ(twin_i8.pool[i], kPoolSentinel);
        ASSERT_EQ(twin_i8.i8[i], kI8Sentinel);
      }
      for (size_t i = 0; i < twin.scale.size(); ++i) {
        ASSERT_EQ(twin.scale[i], kScaleSentinel);
        ASSERT_EQ(twin_i8.scale[i], kScaleSentinel);
      }
    } else {
      bool any_written = false;
      for (uint d = 0; d < kIdxHd; ++d) {
        if (twin.pool[b * kIdxHd + d] != kPoolSentinel) any_written = true;
      }
      ASSERT_TRUE(any_written);
    }
  }
}

// ---------------------------------------------------------------------------
// 6. `pool_pos3` is indexed by pool block `b`, not by work group `pi`.
//    Kills: `pool_pos3[3 * pi]` in the FP16 pool and the INT8 append kernels.
// ---------------------------------------------------------------------------
ARCJET_TEST(v06_pool_position_indexed_by_block_not_work_group) {
  const uint first_pool = 2u, num_new_pools = 2u, total_pools = 4u;
  const uint rows = total_pools * kKpool;
  std::vector<ushort> kraw(rows * kIdxHd);
  {
    const auto vals = rand_vec(kraw.size(), 61u);
    for (size_t i = 0; i < vals.size(); ++i) kraw[i] = f32_to_u16(vals[i]);
  }
  const auto ik_norm = rand_vec(kIdxHd, 62u);

  auto run_fp16 = [&](bool mrope, const std::vector<uint32_t>& pool_pos3,
                      std::vector<ushort>& pool) {
    pool.assign(total_pools * kIdxHd, 0u);
    if (mrope) {
      run_wgs(num_new_pools, [&] {
        qsa_indexer_k_pool_mrope_kernel(kraw.data(), ik_norm.data(), pool.data(), first_pool,
                                        num_new_pools, kIdxHd, kRot, kTheta, kKpool, kEps,
                                        pool_pos3.data(), kSecH, kSecW);
      });
    } else {
      run_wgs(num_new_pools, [&] {
        qsa_indexer_k_pool_kernel(kraw.data(), ik_norm.data(), pool.data(), first_pool,
                                  num_new_pools, kIdxHd, kRot, kTheta, kKpool, kEps);
      });
    }
  };
  auto run_i8 = [&](const std::vector<uint32_t>& pool_pos3, std::vector<ushort>& pool,
                    std::vector<char>& i8, std::vector<ushort>& scale) {
    pool.assign(total_pools * kIdxHd, 0u);
    i8.assign(total_pools * kIdxHd, 0);
    scale.assign(total_pools, 0u);
    run_wgs(num_new_pools, [&] {
      qsa_indexer_k_pool_i8_append_mrope_kernel(kraw.data(), ik_norm.data(), pool.data(),
                                                i8.data(), scale.data(), first_pool,
                                                num_new_pools, kIdxHd, kRot, kTheta, kKpool, kEps,
                                                pool_pos3.data(), kSecH, kSecW);
    });
  };

  // (a) block-indexed position equal to the block start row: bit-exact with the legacy kernel.
  std::vector<uint32_t> same(total_pools * 3u);
  for (uint b = 0; b < total_pools; ++b) {
    for (uint a = 0; a < 3u; ++a) same[3u * b + a] = b * kKpool;
  }
  std::vector<ushort> pool_legacy, pool_twin;
  run_fp16(false, same, pool_legacy);
  run_fp16(true, same, pool_twin);
  ASSERT_TRUE(same_bytes(pool_legacy, pool_twin));

  // (b) every block gets its own position, different from the block the work group would
  //     read if the kernel indexed `pool_pos3` with `pi`.
  std::vector<uint32_t> pos3(total_pools * 3u);
  for (uint b = 0; b < total_pools; ++b) {
    pos3[3u * b + 0u] = 100u + b;
    pos3[3u * b + 1u] = 7u + b;
    pos3[3u * b + 2u] = 3u;
  }
  std::vector<ushort> pool_img, scale_img;
  std::vector<char> i8_img;
  run_fp16(true, pos3, pool_img);
  run_i8(pos3, pool_img, i8_img, scale_img);

  float worst = 0.0f, worst_wrong = 0.0f, worst_i8 = 0.0f;
  for (uint pi = 0; pi < num_new_pools; ++pi) {
    const uint b = first_pool + pi;
    std::vector<float> want = pool_pre_rope(kraw, b, kIdxHd, ik_norm);
    std::vector<float> wrong = want;
    ref_rope(want, kIdxHd, kRot, pos3[3u * b + 0u], pos3[3u * b + 1u], pos3[3u * b + 2u]);
    ref_rope(wrong, kIdxHd, kRot, pos3[3u * pi + 0u], pos3[3u * pi + 1u], pos3[3u * pi + 2u]);
    const float scale = static_cast<float>(as_half(scale_img[b]));
    for (uint d = 0; d < kIdxHd; ++d) {
      const float got = static_cast<float>(as_half(pool_img[b * kIdxHd + d]));
      worst = std::fmax(worst, std::fabs(got - want[d]));
      worst_wrong = std::fmax(worst_wrong, std::fabs(got - wrong[d]));
      const float got_i8 = static_cast<float>(i8_img[b * kIdxHd + d]) * scale;
      worst_i8 = std::fmax(worst_i8, std::fabs(got_i8 - want[d]));
    }
  }
  ASSERT_TRUE(worst < 5e-3f);
  ASSERT_TRUE(worst_wrong > 20.0f * worst);
  ASSERT_TRUE(worst_i8 < 5e-2f);
}

// ---------------------------------------------------------------------------
// 7. The INT8 append writes the FP16 pool exactly like the FP16 pool kernel.
//    Production passes a non-null `idx_k_pool` (decode_graph.cpp:1657), so the halves
//    must land in the same slots. Kills: FP16 pool halves swapped in the INT8 append.
// ---------------------------------------------------------------------------
ARCJET_TEST(v06_i8_append_writes_fp16_pool_as_production_does) {
  const uint num_pools = 2u;
  const uint rows = num_pools * kKpool;
  std::vector<ushort> kraw(rows * kIdxHd);
  {
    const auto vals = rand_vec(kraw.size(), 71u);
    for (size_t i = 0; i < vals.size(); ++i) kraw[i] = f32_to_u16(vals[i]);
  }
  const auto ik_norm = rand_vec(kIdxHd, 72u);
  std::vector<uint32_t> pos3(num_pools * 3u);
  for (uint b = 0; b < num_pools; ++b) {
    pos3[3u * b + 0u] = 3u;
    pos3[3u * b + 1u] = 3u + b;
    pos3[3u * b + 2u] = 9u;
  }

  std::vector<ushort> pool_fp16(num_pools * kIdxHd, 0u);
  run_wgs(num_pools, [&] {
    qsa_indexer_k_pool_mrope_kernel(kraw.data(), ik_norm.data(), pool_fp16.data(), 0u, num_pools,
                                    kIdxHd, kRot, kTheta, kKpool, kEps, pos3.data(), kSecH, kSecW);
  });

  std::vector<ushort> pool_from_i8(num_pools * kIdxHd, 0u);
  std::vector<char> i8_with_pool(num_pools * kIdxHd, 0);
  std::vector<ushort> scale_with_pool(num_pools, 0u);
  run_wgs(num_pools, [&] {
    qsa_indexer_k_pool_i8_append_mrope_kernel(kraw.data(), ik_norm.data(), pool_from_i8.data(),
                                              i8_with_pool.data(), scale_with_pool.data(), 0u,
                                              num_pools, kIdxHd, kRot, kTheta, kKpool, kEps,
                                              pos3.data(), kSecH, kSecW);
  });

  std::vector<ushort> pool_null(num_pools * kIdxHd, 0u);
  std::vector<char> i8_null(num_pools * kIdxHd, 0);
  std::vector<ushort> scale_null(num_pools, 0u);
  run_wgs(num_pools, [&] {
    qsa_indexer_k_pool_i8_append_mrope_kernel(kraw.data(), ik_norm.data(), nullptr,
                                              i8_null.data(), scale_null.data(), 0u, num_pools,
                                              kIdxHd, kRot, kTheta, kKpool, kEps, pos3.data(),
                                              kSecH, kSecW);
  });

  ASSERT_TRUE(same_bytes(pool_fp16, pool_from_i8));
  ASSERT_TRUE(same_bytes(i8_null, i8_with_pool));
  ASSERT_TRUE(same_bytes(scale_null, scale_with_pool));
}

// ---------------------------------------------------------------------------
// 8. Sections that do not cover every pair: `j < 3 * section` must stay.
//    Kills: the limit dropped in `mrope_axis_pos`.
// ---------------------------------------------------------------------------
ARCJET_TEST(v06_mrope_section_partial_coverage) {
  const uint T = 2u, pos0 = 4u;
  const uint sec_h = 2u, sec_w = 1u;  // H covers pairs 1,4; W covers pair 2; rest use T
  const auto iq = rand_vec(T * kIdxNh * kIdxHd, 81u);
  const auto ik = rand_vec(T * kIdxHd, 82u);
  const auto iq_norm = rand_vec(kIdxHd, 83u);
  const uint32_t axes[2][3] = {{5u, 11u, 23u}, {5u, 12u, 24u}};
  std::vector<uint32_t> pos3(T * 3u);
  for (uint t = 0; t < T; ++t) {
    pos3[3u * t + 0u] = axes[t][0];
    pos3[3u * t + 1u] = axes[t][1];
    pos3[3u * t + 2u] = axes[t][2];
  }
  std::vector<float> q_out(T * kIdxNh * kIdxHd, 0.0f);
  std::vector<ushort> kraw((pos0 + T) * kIdxHd, 0u);
  run_wgs(T * (kIdxNh + 1u), [&] {
    qsa_indexer_q_kraw_fused_mrope_kernel(iq.data(), ik.data(), iq_norm.data(), q_out.data(),
                                          kraw.data(), pos0, T, kIdxNh, kIdxHd, kRot, kTheta, kEps,
                                          pos3.data(), sec_h, sec_w);
  });

  float worst = 0.0f, worst_unlimited = 0.0f;
  for (uint t = 0; t < T; ++t) {
    for (uint h = 0; h < kIdxNh; ++h) {
      const float* src = iq.data() + (t * kIdxNh + h) * kIdxHd;
      double sq = 0.0;
      for (uint d = 0; d < kIdxHd; ++d) sq += static_cast<double>(src[d]) * src[d];
      const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / kIdxHd) + kEps);
      std::vector<float> want(kIdxHd), unlimited(kIdxHd);
      for (uint d = 0; d < kIdxHd; ++d) {
        want[d] = src[d] * inv_rms * iq_norm[d];
        unlimited[d] = want[d];
      }
      ref_rope_sec(want, kIdxHd, kRot, axes[t][0], axes[t][1], axes[t][2], sec_h, sec_w);
      ref_rope_sec(unlimited, kIdxHd, kRot, axes[t][0], axes[t][1], axes[t][2], kSecH, kSecW);
      const float* got = q_out.data() + (t * kIdxNh + h) * kIdxHd;
      for (uint d = 0; d < kIdxHd; ++d) {
        worst = std::fmax(worst, std::fabs(got[d] - want[d]));
        worst_unlimited = std::fmax(worst_unlimited, std::fabs(got[d] - unlimited[d]));
      }
    }
  }
  ASSERT_TRUE(worst < 2e-5f);
  ASSERT_TRUE(worst_unlimited > 20.0f * worst);
}

// ---------------------------------------------------------------------------
// 9. Dims past `rotary_dim` pass through, at the production shapes
//    (QSA 256/64, indexer 128/64). Kills: the unrotated tail zeroed.
// ---------------------------------------------------------------------------
ARCJET_TEST(v06_unrotated_tail_passes_through_at_production_shapes) {
  // (a) QSA prepare: head_dim 256, rotary_dim 64.
  {
    const uint hd = 256u, rot = 64u, nqh = 1u, nkh = 1u, T = 1u, pos0 = 9u;
    const uint q_dim = nqh * hd, kv_dim = nkh * hd;
    const uint num_groups = hd >> 5;
    const uint head_bytes = hd + num_groups * 4u;
    const uint kv_row_bytes = nkh * head_bytes;
    const auto qg = rand_vec(T * 2u * q_dim, 91u);
    const auto k = rand_vec(T * kv_dim, 92u);
    const auto v = rand_vec(T * kv_dim, 93u);
    const auto q_norm = rand_vec(hd, 94u);
    const auto k_norm = rand_vec(hd, 95u);
    const std::vector<uint32_t> pos3 = {4u, 5u, 6u};
    std::vector<float> q_out(T * q_dim, 0.0f), gate_out(T * q_dim, 0.0f);
    std::vector<float> dbg_q(T * q_dim, 0.0f), dbg_k(T * kv_dim, 0.0f);
    std::vector<uchar> k_cache((pos0 + T) * kv_row_bytes, 0u);
    std::vector<uchar> v_cache((pos0 + T) * kv_row_bytes, 0u);
    run_wgs(T * (nqh + nkh), [&] {
      qsa_prepare_qkv_q8g32_mrope_kernel(qg.data(), k.data(), v.data(), q_norm.data(),
                                         k_norm.data(), q_out.data(), gate_out.data(),
                                         k_cache.data(), v_cache.data(), dbg_q.data(),
                                         dbg_k.data(), pos0, T, nqh, nkh, hd, rot, kTheta, kEps,
                                         pos3.data(), kSecH, kSecW);
    });

    double sq = 0.0;
    for (uint d = 0; d < hd; ++d) sq += static_cast<double>(qg[d]) * qg[d];
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / hd) + kEps);
    std::vector<float> want(hd);
    for (uint d = 0; d < hd; ++d) want[d] = qg[d] * inv_rms * q_norm[d];
    std::vector<float> rotated = want;
    ref_rope(rotated, hd, rot, pos3[0], pos3[1], pos3[2]);
    float worst_rot = 0.0f, worst_tail = 0.0f;
    for (uint d = 0; d < hd; ++d) {
      if (d < rot) {
        worst_rot = std::fmax(worst_rot, std::fabs(q_out[d] - rotated[d]));
      } else {
        worst_tail = std::fmax(worst_tail, std::fabs(q_out[d] - want[d]));
        ASSERT_TRUE(std::fabs(q_out[d]) > 1e-4f);  // not zeroed
      }
    }
    ASSERT_TRUE(worst_rot < 2e-5f);
    ASSERT_TRUE(worst_tail < 2e-5f);

    // K tail through the q8g32 cache: dequantised value must still be the raw normed value.
    const std::vector<float> k_deq = deq_row(k_cache.data() + pos0 * kv_row_bytes, hd);
    double ksq = 0.0;
    for (uint d = 0; d < hd; ++d) ksq += static_cast<double>(k[d]) * k[d];
    const float k_inv = 1.0f / std::sqrt(static_cast<float>(ksq / hd) + kEps);
    float k_scale = 0.0f;
    for (uint g = 0; g < num_groups; ++g) {
      half2 sm;
      std::memcpy(&sm, k_cache.data() + pos0 * kv_row_bytes + hd + 4u * g, sizeof(sm));
      k_scale = std::fmax(k_scale, static_cast<float>(sm.x));
    }
    for (uint d = rot; d < hd; ++d) {
      ASSERT_TRUE(std::fabs(k_deq[d] - k[d] * k_inv * k_norm[d]) <= k_scale + 1e-3f);
    }
  }

  // (b) Indexer Q: indexer_head_dim 128, rotary_dim 64.
  {
    const uint hd = 128u, rot = 64u, T = 1u, pos0 = 3u;
    const auto iq = rand_vec(T * kIdxNh * hd, 96u);
    const auto ik = rand_vec(T * hd, 97u);
    const auto iq_norm = rand_vec(hd, 98u);
    const std::vector<uint32_t> pos3 = {7u, 2u, 5u};
    std::vector<float> q_out(T * kIdxNh * hd, 0.0f);
    std::vector<ushort> kraw((pos0 + T) * hd, 0u);
    run_wgs(T * (kIdxNh + 1u), [&] {
      qsa_indexer_q_kraw_fused_mrope_kernel(iq.data(), ik.data(), iq_norm.data(), q_out.data(),
                                            kraw.data(), pos0, T, kIdxNh, hd, rot, kTheta, kEps,
                                            pos3.data(), kSecH, kSecW);
    });
    for (uint h = 0; h < kIdxNh; ++h) {
      const float* src = iq.data() + h * hd;
      double sq = 0.0;
      for (uint d = 0; d < hd; ++d) sq += static_cast<double>(src[d]) * src[d];
      const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / hd) + kEps);
      std::vector<float> want(hd);
      for (uint d = 0; d < hd; ++d) want[d] = src[d] * inv_rms * iq_norm[d];
      std::vector<float> rotated = want;
      ref_rope(rotated, hd, rot, pos3[0], pos3[1], pos3[2]);
      float worst_rot = 0.0f, worst_tail = 0.0f;
      for (uint d = 0; d < hd; ++d) {
        if (d < rot) {
          worst_rot = std::fmax(worst_rot, std::fabs(q_out[h * hd + d] - rotated[d]));
        } else {
          worst_tail = std::fmax(worst_tail, std::fabs(q_out[h * hd + d] - want[d]));
          ASSERT_TRUE(std::fabs(q_out[h * hd + d]) > 1e-4f);
        }
      }
      ASSERT_TRUE(worst_rot < 2e-5f);
      ASSERT_TRUE(worst_tail < 2e-5f);
    }
  }
}
// ---------------------------------------------------------------------------
// 10. Dispatch contract: the unreached variants refuse by name, and the reached
//     entry points validate their arguments before touching the backend.
// ---------------------------------------------------------------------------
ARCJET_TEST(v06_unreached_variants_refuse_and_reached_entry_points_validate) {
  using arcjet::ErrorCode;
  using namespace arcjet::xe::seq;
  const arcjet::xe::XeExecContext exec{};
  const uint32_t anc[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
  const PagedKvDesc paged_off{};
  PagedKvDesc paged_on{};
  paged_on.page_tables_dev = reinterpret_cast<const uint32_t*>(&anc[0]);
  paged_on.slot_id = 0u;
  paged_on.page_table_stride = 16u;

  auto expect_refused = [](const arcjet::Result<void>& r, const char* name) {
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(r.error(), ErrorCode::UNSUPPORTED);
    ASSERT_TRUE(r.message().find(name) != std::string::npos);
    ASSERT_TRUE(r.message().find("no 3-axis mrope kernel") != std::string::npos);
  };

  expect_refused(qsa_prepare_qkv_mrope(exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 0u, 0u, 0u,
                                       0u, 0u, 0.0f, 0.0f, nullptr, 0u, 0u),
                 "qsa_prepare_qkv_mrope");
  expect_refused(qsa_prepare_qkv_nvfp4_mrope(exec, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f, nullptr, 0u, 0u),
                 "qsa_prepare_qkv_nvfp4_mrope");
  expect_refused(qsa_prepare_qkv_q8g32_paged_mrope(exec, nullptr, nullptr, nullptr, nullptr,
                                                   nullptr, nullptr, nullptr, nullptr, nullptr,
                                                   nullptr, nullptr, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f,
                                                   0.0f, nullptr, 0u, 0u),
                 "qsa_prepare_qkv_q8g32_paged_mrope");
  expect_refused(qsa_prepare_qkv_paged_mrope(exec, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f, paged_off,
                                             nullptr, 0u, 0u),
                 "qsa_prepare_qkv_paged_mrope");
  expect_refused(qsa_prepare_qkv_tree_mrope(exec, nullptr, nullptr, nullptr, nullptr, nullptr,
                                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                            0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f, anc, nullptr, 0u,
                                            0u),
                 "qsa_prepare_qkv_tree_mrope");
  expect_refused(qsa_prepare_qkv_tree_q8g32_mrope(exec, nullptr, nullptr, nullptr, nullptr,
                                                  nullptr, nullptr, nullptr, nullptr, nullptr,
                                                  nullptr, nullptr, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f,
                                                  0.0f, anc, nullptr, 0u, 0u),
                 "qsa_prepare_qkv_tree_q8g32_mrope");
  expect_refused(qsa_indexer_q_kraw_tree_mrope(exec, nullptr, nullptr, nullptr, nullptr, nullptr,
                                               0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f, anc, nullptr, 0u,
                                               0u),
                 "qsa_indexer_q_kraw_tree_mrope");
  expect_refused(qsa_indexer_update_paged_mrope(exec, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                nullptr, nullptr, 0u, 0u, 0u, 0u, 0u, 0.0f, 0u,
                                                0.0f, paged_off, nullptr, nullptr, 0u, 0u),
                 "qsa_indexer_update_paged_mrope");
  expect_refused(qsa_indexer_scores_i8_tree_mrope(exec, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                  nullptr, 0u, 0u, 0u, 0u, 0u, 0.0f, anc, 0u, 0u,
                                                  0.0f, true, paged_off, nullptr, nullptr, nullptr,
                                                  0u, 0u),
                 "qsa_indexer_scores_i8_tree_mrope");

  // Reached entry points: argument validation happens before the backend guard.
  const uint32_t pos3[3] = {1u, 2u, 3u};
  ASSERT_EQ(qsa_prepare_qkv_q8g32_mrope(exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 1u, 1u, 1u,
                                        256u, 64u, 10000.0f, 1e-6f, nullptr, 11u, 10u)
                .error(),
            ErrorCode::INVALID_ARGUMENT);
  ASSERT_EQ(qsa_prepare_qkv_q8g32_mrope(exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 0u, 1u, 1u,
                                        256u, 64u, 10000.0f, 1e-6f, pos3, 11u, 10u)
                .error(),
            ErrorCode::INVALID_ARGUMENT);
  ASSERT_EQ(qsa_indexer_update_mrope(exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                     nullptr, 0u, 1u, 4u, 128u, 64u, 10000.0f, 4u, 1e-6f, nullptr,
                                     pos3, 11u, 10u)
                .error(),
            ErrorCode::INVALID_ARGUMENT);
  // Paged KV is refused by name on the INT8 path even though everything else is valid
  // (the shape guard runs first, so every buffer must be a real address).
  static unsigned char dummy[4096];
  const float* f_ptr = reinterpret_cast<const float*>(dummy);
  float* f_mut = reinterpret_cast<float*>(dummy);
  uint16_t* h_ptr = reinterpret_cast<uint16_t*>(dummy);
  int8_t* i8_ptr = reinterpret_cast<int8_t*>(dummy);
  const auto paged_i8 = qsa_indexer_update_i8_mrope(
      exec, f_ptr, f_ptr, f_ptr, f_ptr, f_mut, h_ptr, h_ptr, i8_ptr, h_ptr, 0u, 1u, 4u, 128u, 64u,
      10000.0f, 4u, 1e-6f, pos3, pos3, 11u, 10u, paged_on);
  ASSERT_TRUE(!paged_i8.ok());
  ASSERT_EQ(paged_i8.error(), ErrorCode::UNSUPPORTED);
  ASSERT_TRUE(paged_i8.message().find("paged KV") != std::string::npos);
}

// ---------------------------------------------------------------------------
// 11. Speculative verify (M = 4) vs 4 sequential T = 1 decode launches under
//     3-axis M-RoPE after an image span, crossing a kpool boundary (15 -> 16)
//     where pool 3's first token (row 12) lies inside the image span.
//     Verifies bit-exact parity of Q, gate, K/V Q8g32 caches, idx_Q, idx_K_raw,
//     FP16 idx_K_pool, and INT8 idx_K_pool + scale.
// ---------------------------------------------------------------------------
ARCJET_TEST(v06_mrope_linear_verify_M4_equals_sequential_decode_T1) {
  // Conversation layout:
  //   row 0        : text token -> (0, 0, 0)
  //   rows 1..12   : 3x4 image span (H=3, W=4, base=1) -> (1, 1+r, 1+c)
  //                  row 12 is (r=2, c=3) -> (1, 3, 4); max_pos = 1 + max(3,4) = 5, delta = -8.
  //   rows 13..16  : post-image decode/verify tokens -> (row - 8, row - 8, row - 8)
  //                  i.e. (5,5,5), (6,6,6), (7,7,7), (8,8,8).
  const uint pos0 = 13u;
  const uint M = 4u;
  const uint total_rows = pos0 + M;  // 17 rows -> 5 pool slots (0..4), pool 3 completes at row 15
  const uint total_pools = (total_rows / kKpool) + 1u;

  auto pos3_for_row = [](uint row) -> std::array<uint32_t, 3> {
    if (row == 0u) return {0u, 0u, 0u};
    if (row >= 1u && row < 13u) {
      const uint rel = row - 1u;
      const uint r = rel / 4u;
      const uint c = rel % 4u;
      return {1u, 1u + r, 1u + c};
    }
    const uint p = row - 8u;
    return {p, p, p};
  };

  std::vector<uint32_t> pos3_verify(M * 3u);
  for (uint t = 0u; t < M; ++t) {
    const auto p = pos3_for_row(pos0 + t);
    pos3_verify[3u * t + 0u] = p[0];
    pos3_verify[3u * t + 1u] = p[1];
    pos3_verify[3u * t + 2u] = p[2];
  }
  std::vector<uint32_t> pool_pos3(total_pools * 3u, 0u);
  for (uint b = 0u; b < total_pools; ++b) {
    const auto p = pos3_for_row(b * kKpool);
    pool_pos3[3u * b + 0u] = p[0];
    pool_pos3[3u * b + 1u] = p[1];
    pool_pos3[3u * b + 2u] = p[2];
  }

  const uint q_dim = kNqh * kHd;
  const uint kv_dim = kNkh * kHd;
  const uint num_groups = kHd >> 5;
  const uint kv_row_bytes = kNkh * (kHd + num_groups * 4u);

  const auto qg = rand_vec(M * 2u * q_dim, 111u);
  const auto k = rand_vec(M * kv_dim, 112u);
  const auto v = rand_vec(M * kv_dim, 113u);
  const auto q_norm = rand_vec(kHd, 114u);
  const auto k_norm = rand_vec(kHd, 115u);
  const auto iq = rand_vec(M * kIdxNh * kIdxHd, 116u);
  const auto ik = rand_vec(M * kIdxHd, 117u);
  const auto iq_norm = rand_vec(kIdxHd, 118u);
  const auto ik_norm = rand_vec(kIdxHd, 119u);

  // Pre-seed rows [0, pos0) in KV and idx_k_raw caches (simulating finished vision prefill).
  std::vector<uchar> k_cache_seed(total_rows * kv_row_bytes, 0u);
  std::vector<uchar> v_cache_seed(total_rows * kv_row_bytes, 0u);
  for (size_t i = 0; i < pos0 * kv_row_bytes; ++i) {
    k_cache_seed[i] = static_cast<uchar>((i * 37u + 11u) & 0xFFu);
    v_cache_seed[i] = static_cast<uchar>((i * 53u + 7u) & 0xFFu);
  }
  std::vector<ushort> kraw_seed(total_rows * kIdxHd, 0u);
  {
    const auto vals = rand_vec(pos0 * kIdxHd, 120u);
    for (size_t i = 0; i < vals.size(); ++i) kraw_seed[i] = f32_to_u16(vals[i]);
  }
  std::vector<ushort> pool_seed(total_pools * kIdxHd, kPoolSentinel);
  std::vector<char> i8_seed(total_pools * kIdxHd, kI8Sentinel);
  std::vector<ushort> scale_seed(total_pools, kScaleSentinel);

  // (A) Batched linear verify (M = 4): exact production verify graph kernel sequence.
  std::vector<float> q_ver(M * q_dim, 0.0f), gate_ver(M * q_dim, 0.0f);
  std::vector<float> dbg_q_ver(M * q_dim, 0.0f), dbg_k_ver(M * kv_dim, 0.0f);
  std::vector<uchar> kc_ver = k_cache_seed, vc_ver = v_cache_seed;
  std::vector<float> iq_ver(M * kIdxNh * kIdxHd, 0.0f);
  std::vector<ushort> kraw_ver = kraw_seed;
  std::vector<ushort> pool_fp16_ver = pool_seed;
  std::vector<ushort> pool_i8_fp16_ver = pool_seed;
  std::vector<char> i8_ver = i8_seed;
  std::vector<ushort> scale_ver = scale_seed;

  const uint first_pool = pos0 / kKpool;                           // 3
  const uint num_new_pools = ((pos0 + M) / kKpool) - first_pool;   // 4 - 3 = 1
  ASSERT_EQ(first_pool, 3u);
  ASSERT_EQ(num_new_pools, 1u);

  run_wgs(M * (kNqh + kNkh), [&] {
    qsa_prepare_qkv_q8g32_mrope_kernel(qg.data(), k.data(), v.data(), q_norm.data(), k_norm.data(),
                                       q_ver.data(), gate_ver.data(), kc_ver.data(), vc_ver.data(),
                                       dbg_q_ver.data(), dbg_k_ver.data(), pos0, M, kNqh, kNkh, kHd,
                                       kRot, kTheta, kEps, pos3_verify.data(), kSecH, kSecW);
  });
  run_wgs(M * (kIdxNh + 1u), [&] {
    qsa_indexer_q_kraw_fused_mrope_kernel(iq.data(), ik.data(), iq_norm.data(), iq_ver.data(),
                                          kraw_ver.data(), pos0, M, kIdxNh, kIdxHd, kRot, kTheta,
                                          kEps, pos3_verify.data(), kSecH, kSecW);
  });
  // Use the mutable-verify over-provisioned WG counts (`(M/kpool)+1` and `(M+kpool-1)/kpool+1`)
  // to simultaneously test the early-return guard for `pi >= num_new_pools`.
  run_wgs((M / kKpool) + 1u, [&] {
    qsa_indexer_k_pool_mrope_kernel(kraw_ver.data(), ik_norm.data(), pool_fp16_ver.data(),
                                    first_pool, num_new_pools, kIdxHd, kRot, kTheta, kKpool, kEps,
                                    pool_pos3.data(), kSecH, kSecW);
  });
  run_wgs((M + kKpool - 1u) / kKpool + 1u, [&] {
    qsa_indexer_k_pool_i8_append_mrope_kernel(kraw_ver.data(), ik_norm.data(),
                                              pool_i8_fp16_ver.data(), i8_ver.data(),
                                              scale_ver.data(), first_pool, num_new_pools, kIdxHd,
                                              kRot, kTheta, kKpool, kEps, pool_pos3.data(), kSecH,
                                              kSecW);
  });

  // (B) 4 sequential T = 1 decode steps at pos = 13, 14, 15, 16.
  std::vector<float> q_seq(M * q_dim, 0.0f), gate_seq(M * q_dim, 0.0f);
  std::vector<float> dbg_q_seq(M * q_dim, 0.0f), dbg_k_seq(M * kv_dim, 0.0f);
  std::vector<uchar> kc_seq = k_cache_seed, vc_seq = v_cache_seed;
  std::vector<float> iq_seq(M * kIdxNh * kIdxHd, 0.0f);
  std::vector<float> iq_seq_i8(M * kIdxNh * kIdxHd, 0.0f);
  std::vector<ushort> kraw_seq = kraw_seed, kraw_seq_i8 = kraw_seed;
  std::vector<ushort> pool_fp16_seq = pool_seed;
  std::vector<ushort> pool_i8_fp16_seq = pool_seed;
  std::vector<char> i8_seq = i8_seed;
  std::vector<ushort> scale_seq = scale_seed;

  for (uint t = 0u; t < M; ++t) {
    const uint cur_pos = pos0 + t;
    const uint32_t* p3 = pos3_verify.data() + 3u * t;
    run_wgs(kNqh + kNkh, [&] {
      qsa_prepare_qkv_q8g32_mrope_kernel(
          qg.data() + t * 2u * q_dim, k.data() + t * kv_dim, v.data() + t * kv_dim, q_norm.data(),
          k_norm.data(), q_seq.data() + t * q_dim, gate_seq.data() + t * q_dim, kc_seq.data(),
          vc_seq.data(), dbg_q_seq.data() + t * q_dim, dbg_k_seq.data() + t * kv_dim, cur_pos, 1u,
          kNqh, kNkh, kHd, kRot, kTheta, kEps, p3, kSecH, kSecW);
    });
    run_wgs(kIdxNh + 1u, [&] {
      qsa_indexer_q_kraw_kpool_decode_mrope_kernel(
          iq.data() + t * kIdxNh * kIdxHd, ik.data() + t * kIdxHd, iq_norm.data(), ik_norm.data(),
          iq_seq.data() + t * kIdxNh * kIdxHd, kraw_seq.data(), pool_fp16_seq.data(), cur_pos,
          kIdxNh, kIdxHd, kRot, kTheta, kKpool, kEps, p3, pool_pos3.data(), kSecH, kSecW);
    });
    run_wgs(kIdxNh + 1u, [&] {
      qsa_indexer_q_kraw_kpool_i8_decode_mrope_kernel(
          iq.data() + t * kIdxNh * kIdxHd, ik.data() + t * kIdxHd, iq_norm.data(), ik_norm.data(),
          iq_seq_i8.data() + t * kIdxNh * kIdxHd, kraw_seq_i8.data(), pool_i8_fp16_seq.data(),
          i8_seq.data(), scale_seq.data(), cur_pos, kIdxNh, kIdxHd, kRot, kTheta, kKpool, kEps, p3,
          pool_pos3.data(), kSecH, kSecW);
    });
  }

  ASSERT_TRUE(same_bytes(q_ver, q_seq));
  ASSERT_TRUE(same_bytes(gate_ver, gate_seq));
  ASSERT_TRUE(same_bytes(kc_ver, kc_seq));
  ASSERT_TRUE(same_bytes(vc_ver, vc_seq));
  ASSERT_TRUE(same_bytes(iq_ver, iq_seq));
  ASSERT_TRUE(same_bytes(iq_ver, iq_seq_i8));
  ASSERT_TRUE(same_bytes(kraw_ver, kraw_seq));
  ASSERT_TRUE(same_bytes(kraw_ver, kraw_seq_i8));
  ASSERT_TRUE(same_bytes(pool_fp16_ver, pool_fp16_seq));
  ASSERT_TRUE(same_bytes(pool_i8_fp16_ver, pool_i8_fp16_seq));
  ASSERT_TRUE(same_bytes(i8_ver, i8_seq));
  ASSERT_TRUE(same_bytes(scale_ver, scale_seq));

  // Pool 4 (rows 16..19, incomplete) MUST remain untouched sentinel.
  for (uint d = 0u; d < kIdxHd; ++d) {
    ASSERT_EQ(pool_fp16_ver[4u * kIdxHd + d], kPoolSentinel);
    ASSERT_EQ(i8_ver[4u * kIdxHd + d], kI8Sentinel);
  }
  ASSERT_EQ(scale_ver[4u], kScaleSentinel);

  // Sanity: unshifted legacy verify (without delta = -8) would produce completely different Q.
  std::vector<float> q_legacy(M * q_dim, 0.0f), gate_legacy(M * q_dim, 0.0f);
  std::vector<uchar> kc_legacy = k_cache_seed, vc_legacy = v_cache_seed;
  run_wgs(M * (kNqh + kNkh), [&] {
    qsa_prepare_qkv_q8g32_kernel(qg.data(), k.data(), v.data(), q_norm.data(), k_norm.data(),
                                 q_legacy.data(), gate_legacy.data(), kc_legacy.data(),
                                 vc_legacy.data(), nullptr, nullptr, pos0, M, kNqh, kNkh, kHd, kRot,
                                 kTheta, kEps);
  });
  ASSERT_TRUE(!same_bytes(q_ver, q_legacy));
}

// ---------------------------------------------------------------------------
// 12. Rejected draft rollback + subsequent M-RoPE overwrite across a pool
//     boundary: M = 4 verify at pos0 = 13 (accepts 2 -> pos0 = 15, discards
//     rejected rows 15..16 and dirty pool 3), followed by M = 2 at pos0 = 15
//     with new tokens must produce bit-identical KV + indexer caches to a clean
//     4-step T = 1 decode that never saw the rejected drafts.
// ---------------------------------------------------------------------------
ARCJET_TEST(v06_mrope_rejected_draft_rollback_overwrite_bit_exact) {
  const uint pos0 = 13u;
  const uint total_rows = 17u;
  const uint total_pools = (total_rows / kKpool) + 1u;

  auto pos3_for_row = [](uint row) -> std::array<uint32_t, 3> {
    if (row == 0u) return {0u, 0u, 0u};
    if (row >= 1u && row < 13u) {
      const uint rel = row - 1u;
      return {1u, 1u + (rel / 4u), 1u + (rel % 4u)};
    }
    const uint p = row - 8u;
    return {p, p, p};
  };
  std::vector<uint32_t> pool_pos3(total_pools * 3u, 0u);
  for (uint b = 0u; b < total_pools; ++b) {
    const auto p = pos3_for_row(b * kKpool);
    pool_pos3[3u * b + 0u] = p[0];
    pool_pos3[3u * b + 1u] = p[1];
    pool_pos3[3u * b + 2u] = p[2];
  }

  const uint q_dim = kNqh * kHd;
  const uint kv_dim = kNkh * kHd;
  const uint kv_row_bytes = kNkh * (kHd + (kHd >> 5) * 4u);

  // Accepted stream: [A0, A1, B0, B1] at rows 13, 14, 15, 16.
  // Rejected drafts in step 1: [R2, R3] temporarily written to rows 15, 16 (and pool 3!).
  const auto qg_acc = rand_vec(4u * 2u * q_dim, 211u);
  const auto k_acc = rand_vec(4u * kv_dim, 212u);
  const auto v_acc = rand_vec(4u * kv_dim, 213u);
  const auto iq_acc = rand_vec(4u * kIdxNh * kIdxHd, 214u);
  const auto ik_acc = rand_vec(4u * kIdxHd, 215u);

  const auto qg_rej = rand_vec(2u * 2u * q_dim, 311u);
  const auto k_rej = rand_vec(2u * kv_dim, 312u);
  const auto v_rej = rand_vec(2u * kv_dim, 313u);
  const auto iq_rej = rand_vec(2u * kIdxNh * kIdxHd, 314u);
  const auto ik_rej = rand_vec(2u * kIdxHd, 315u);

  const auto q_norm = rand_vec(kHd, 216u);
  const auto k_norm = rand_vec(kHd, 217u);
  const auto iq_norm = rand_vec(kIdxHd, 218u);
  const auto ik_norm = rand_vec(kIdxHd, 219u);

  // Build step-1 M=4 inputs: [A0, A1, R2, R3]
  std::vector<float> qg_s1 = qg_acc, k_s1 = k_acc, v_s1 = v_acc, iq_s1 = iq_acc, ik_s1 = ik_acc;
  std::copy(qg_rej.begin(), qg_rej.end(), qg_s1.begin() + 2u * 2u * q_dim);
  std::copy(k_rej.begin(), k_rej.end(), k_s1.begin() + 2u * kv_dim);
  std::copy(v_rej.begin(), v_rej.end(), v_s1.begin() + 2u * kv_dim);
  std::copy(iq_rej.begin(), iq_rej.end(), iq_s1.begin() + 2u * kIdxNh * kIdxHd);
  std::copy(ik_rej.begin(), ik_rej.end(), ik_s1.begin() + 2u * kIdxHd);

  std::vector<uchar> kc_seed(total_rows * kv_row_bytes, 0u);
  std::vector<uchar> vc_seed(total_rows * kv_row_bytes, 0u);
  std::vector<ushort> kraw_seed(total_rows * kIdxHd, 0u);
  {
    const auto vals = rand_vec(pos0 * kIdxHd, 220u);
    for (size_t i = 0; i < vals.size(); ++i) kraw_seed[i] = f32_to_u16(vals[i]);
  }
  std::vector<ushort> pool_seed(total_pools * kIdxHd, kPoolSentinel);
  std::vector<char> i8_seed(total_pools * kIdxHd, kI8Sentinel);
  std::vector<ushort> scale_seed(total_pools, kScaleSentinel);

  // (A) Speculative verify with rollback:
  //   Step 1: M=4 at pos0=13 with [A0, A1, R2, R3] -> writes rows 13..16 and dirty pool 3
  //   Rollback: accept 2 (seq_len = 15)
  //   Step 2: M=2 at pos0=15 with [B0, B1] -> overwrites rows 15..16 and recomputes pool 3
  std::vector<uchar> kc_spec = kc_seed, vc_spec = vc_seed;
  std::vector<ushort> kraw_spec = kraw_seed, pool_spec = pool_seed, scale_spec = scale_seed;
  std::vector<char> i8_spec = i8_seed;

  std::vector<uint32_t> pos3_s1(4u * 3u);
  for (uint t = 0u; t < 4u; ++t) {
    const auto p = pos3_for_row(13u + t);
    pos3_s1[3u * t + 0u] = p[0];
    pos3_s1[3u * t + 1u] = p[1];
    pos3_s1[3u * t + 2u] = p[2];
  }
  {
    std::vector<float> q1(4u * q_dim), g1(4u * q_dim), iq1(4u * kIdxNh * kIdxHd);
    run_wgs(4u * (kNqh + kNkh), [&] {
      qsa_prepare_qkv_q8g32_mrope_kernel(qg_s1.data(), k_s1.data(), v_s1.data(), q_norm.data(),
                                         k_norm.data(), q1.data(), g1.data(), kc_spec.data(),
                                         vc_spec.data(), nullptr, nullptr, 13u, 4u, kNqh, kNkh, kHd,
                                         kRot, kTheta, kEps, pos3_s1.data(), kSecH, kSecW);
    });
    run_wgs(4u * (kIdxNh + 1u), [&] {
      qsa_indexer_q_kraw_fused_mrope_kernel(iq_s1.data(), ik_s1.data(), iq_norm.data(), iq1.data(),
                                            kraw_spec.data(), 13u, 4u, kIdxNh, kIdxHd, kRot, kTheta,
                                            kEps, pos3_s1.data(), kSecH, kSecW);
    });
    run_wgs(2u, [&] {
      qsa_indexer_k_pool_i8_append_mrope_kernel(kraw_spec.data(), ik_norm.data(), pool_spec.data(),
                                                i8_spec.data(), scale_spec.data(), 3u, 1u, kIdxHd,
                                                kRot, kTheta, kKpool, kEps, pool_pos3.data(), kSecH,
                                                kSecW);
    });
  }
  const std::vector<ushort> dirty_pool_after_s1 = pool_spec;

  // Step 2: M=2 at pos0=15 with [B0, B1]
  std::vector<uint32_t> pos3_s2(2u * 3u);
  for (uint t = 0u; t < 2u; ++t) {
    const auto p = pos3_for_row(15u + t);
    pos3_s2[3u * t + 0u] = p[0];
    pos3_s2[3u * t + 1u] = p[1];
    pos3_s2[3u * t + 2u] = p[2];
  }
  std::vector<float> q2_spec(2u * q_dim), g2_spec(2u * q_dim), iq2_spec(2u * kIdxNh * kIdxHd);
  run_wgs(2u * (kNqh + kNkh), [&] {
    qsa_prepare_qkv_q8g32_mrope_kernel(qg_acc.data() + 2u * 2u * q_dim, k_acc.data() + 2u * kv_dim,
                                       v_acc.data() + 2u * kv_dim, q_norm.data(), k_norm.data(),
                                       q2_spec.data(), g2_spec.data(), kc_spec.data(),
                                       vc_spec.data(), nullptr, nullptr, 15u, 2u, kNqh, kNkh, kHd,
                                       kRot, kTheta, kEps, pos3_s2.data(), kSecH, kSecW);
  });
  run_wgs(2u * (kIdxNh + 1u), [&] {
    qsa_indexer_q_kraw_fused_mrope_kernel(iq_acc.data() + 2u * kIdxNh * kIdxHd,
                                          ik_acc.data() + 2u * kIdxHd, iq_norm.data(),
                                          iq2_spec.data(), kraw_spec.data(), 15u, 2u, kIdxNh,
                                          kIdxHd, kRot, kTheta, kEps, pos3_s2.data(), kSecH, kSecW);
  });
  // At pos0=15, M=2: first_pool = 15/4 = 3, new_pools = 17/4 = 4 -> num_new_pools = 1 (rebuilds pool 3!)
  run_wgs(2u, [&] {
    qsa_indexer_k_pool_i8_append_mrope_kernel(kraw_spec.data(), ik_norm.data(), pool_spec.data(),
                                              i8_spec.data(), scale_spec.data(), 3u, 1u, kIdxHd,
                                              kRot, kTheta, kKpool, kEps, pool_pos3.data(), kSecH,
                                              kSecW);
  });

  // (B) Clean reference: 4 sequential T=1 decodes over [A0, A1, B0, B1] with no rejected drafts.
  std::vector<uchar> kc_ref = kc_seed, vc_ref = vc_seed;
  std::vector<ushort> kraw_ref = kraw_seed, pool_ref = pool_seed, scale_ref = scale_seed;
  std::vector<char> i8_ref = i8_seed;
  std::vector<float> q_ref(4u * q_dim), g_ref(4u * q_dim), iq_ref(4u * kIdxNh * kIdxHd);
  for (uint t = 0u; t < 4u; ++t) {
    const uint cur_pos = 13u + t;
    const auto p = pos3_for_row(cur_pos);
    const uint32_t p3[3] = {p[0], p[1], p[2]};
    run_wgs(kNqh + kNkh, [&] {
      qsa_prepare_qkv_q8g32_mrope_kernel(
          qg_acc.data() + t * 2u * q_dim, k_acc.data() + t * kv_dim, v_acc.data() + t * kv_dim,
          q_norm.data(), k_norm.data(), q_ref.data() + t * q_dim, g_ref.data() + t * q_dim,
          kc_ref.data(), vc_ref.data(), nullptr, nullptr, cur_pos, 1u, kNqh, kNkh, kHd, kRot,
          kTheta, kEps, p3, kSecH, kSecW);
    });
    run_wgs(kIdxNh + 1u, [&] {
      qsa_indexer_q_kraw_kpool_i8_decode_mrope_kernel(
          iq_acc.data() + t * kIdxNh * kIdxHd, ik_acc.data() + t * kIdxHd, iq_norm.data(),
          ik_norm.data(), iq_ref.data() + t * kIdxNh * kIdxHd, kraw_ref.data(), pool_ref.data(),
          i8_ref.data(), scale_ref.data(), cur_pos, kIdxNh, kIdxHd, kRot, kTheta, kKpool, kEps, p3,
          pool_pos3.data(), kSecH, kSecW);
    });
  }

  // Dirty pool 3 from step 1 MUST have differed from the clean pool, proving overwrite healed it.
  ASSERT_TRUE(!same_bytes(dirty_pool_after_s1, pool_ref));
  ASSERT_TRUE(same_bytes(kc_spec, kc_ref));
  ASSERT_TRUE(same_bytes(vc_spec, vc_ref));
  ASSERT_TRUE(same_bytes(kraw_spec, kraw_ref));
  ASSERT_TRUE(same_bytes(pool_spec, pool_ref));
  ASSERT_TRUE(same_bytes(i8_spec, i8_ref));
  ASSERT_TRUE(same_bytes(scale_spec, scale_ref));

  // Step-2 query outputs for [B0, B1] must also match rows 2..3 of clean sequential decode bit-for-bit.
  ASSERT_EQ(std::memcmp(q2_spec.data(), q_ref.data() + 2u * q_dim, 2u * q_dim * sizeof(float)), 0);
  ASSERT_EQ(std::memcmp(g2_spec.data(), g_ref.data() + 2u * q_dim, 2u * q_dim * sizeof(float)), 0);
  ASSERT_EQ(std::memcmp(iq2_spec.data(), iq_ref.data() + 2u * kIdxNh * kIdxHd,
                        2u * kIdxNh * kIdxHd * sizeof(float)),
            0);
}
int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
