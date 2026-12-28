// v1.7 Ticket 01: Host multi-threaded OpenCL-C-as-C++ parity & edge-case tests for
// `qsa_flash_compact_gqa8_split_q8g32_kernel` + `qsa_flash_decode_gqa8_reduce_kernel`
// against `qsa_flash_decode_gqa8_split_q8g32_kernel` and an independent CPU FP32 oracle.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "cl_xmx_cpu_shim.h"
#include "xe_seq_v16.h"

inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline uint paged_kv_row(uint pos, const uint* page_table, uint pt_offset) {
  if (page_table == 0) return pos;
  return (page_table[pt_offset + (pos >> 6)] << 6) | (pos & 63u);
}
inline uint q8g32_acc_slot(uint e) {
  const uint k = e >> 5;
  const uint r = e & 31u;
  return 32u * k + 16u * (r & 1u) + (r >> 1);
}
inline void q8g32_store_acc4(float* dst, uint c, uint lane, float4 a) {
  const uint e = (c << 6) + (lane << 2);
  dst[q8g32_acc_slot(e + 0u)] = a.x;
  dst[q8g32_acc_slot(e + 1u)] = a.y;
  dst[q8g32_acc_slot(e + 2u)] = a.z;
  dst[q8g32_acc_slot(e + 3u)] = a.w;
}

#include "qsa_v17_compact_split_kernels.inc"

namespace {

constexpr uint32_t kHeadDim = 256u;
constexpr uint32_t kHeadGroups = kHeadDim / 32u;
constexpr uint32_t kHeadBytes = kHeadDim + kHeadGroups * 4u;  // 288 B
constexpr uint32_t kKPool = 4u;
constexpr float kSentinelNegMax = -3.402823466e+38f;

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.35f, float hi = 0.35f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

void write_q8g32_row(uint8_t* kv_buf, uint32_t row, uint32_t num_kv_heads, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.45f, 0.45f);
  float vals[32];
  for (uint32_t h = 0u; h < num_kv_heads; ++h) {
    uint8_t* dh = kv_buf + (static_cast<size_t>(row) * num_kv_heads + h) * kHeadBytes;
    uint16_t* sm = reinterpret_cast<uint16_t*>(dh + kHeadDim);
    for (uint32_t g = 0u; g < kHeadGroups; ++g) {
      float gmin = 1e30f;
      float gmax = -1e30f;
      for (uint32_t i = 0u; i < 32u; ++i) {
        vals[i] = dist(rng);
        gmin = std::fmin(gmin, vals[i]);
        gmax = std::fmax(gmax, vals[i]);
      }
      const uint16_t h_mn = cl_xmx_detail::f32_to_f16_rne(gmin);
      const float f_mn = cl_xmx_detail::f16_to_f32_exact(h_mn);
      const float raw_sc = std::fmax(gmax - f_mn, 0.0f) / 255.0f;
      uint16_t h_sc = cl_xmx_detail::f32_to_f16_rne(raw_sc);
      if (cl_xmx_detail::f16_to_f32_exact(h_sc) < raw_sc && h_sc < 0x7BFFu) h_sc += 1u;
      const float f_sc = cl_xmx_detail::f16_to_f32_exact(h_sc);
      const float inv = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;
      sm[g * 2u + 0u] = h_sc;
      sm[g * 2u + 1u] = h_mn;
      for (uint32_t i = 0u; i < 32u; ++i) {
        const float qv = std::clamp(std::rint((vals[i] - f_mn) * inv), 0.0f, 255.0f);
        dh[g * 32u + i] = static_cast<uint8_t>(qv);
      }
    }
  }
}

void poison_q8g32_buffer(std::vector<uint8_t>& buf) {
  // Fill every row with huge finite values (code=255, scale=0x7BFF=65504, min=0x7BFF=65504)
  // so reading any unselected/OOB KV row immediately blows up parity checks.
  std::fill(buf.begin(), buf.end(), static_cast<uint8_t>(0xFFu));
  const size_t total_heads = buf.size() / kHeadBytes;
  for (size_t th = 0u; th < total_heads; ++th) {
    uint16_t* sm = reinterpret_cast<uint16_t*>(buf.data() + th * kHeadBytes + kHeadDim);
    for (uint32_t g = 0u; g < kHeadGroups; ++g) {
      sm[g * 2u + 0u] = 0x5640u;  // +100.0 in FP16
      sm[g * 2u + 1u] = 0x5640u;  // +100.0 in FP16
    }
  }
}

void dequant_q8g32_row(const uint8_t* kv_buf,
                       uint32_t phys_row,
                       uint32_t h_kv,
                       uint32_t num_kv_heads,
                       float* out_256) {
  const uint8_t* sh =
      kv_buf + (static_cast<size_t>(phys_row) * num_kv_heads + h_kv) * kHeadBytes;
  const uint16_t* sm = reinterpret_cast<const uint16_t*>(sh + kHeadDim);
  for (uint32_t g = 0u; g < kHeadGroups; ++g) {
    const float sc = cl_xmx_detail::f16_to_f32_exact(sm[g * 2u + 0u]);
    const float mn = cl_xmx_detail::f16_to_f32_exact(sm[g * 2u + 1u]);
    for (uint32_t i = 0u; i < 32u; ++i) {
      out_256[g * 32u + i] = std::fma(sc, static_cast<float>(sh[g * 32u + i]), mn);
    }
  }
}

// Independent CPU FP32 oracle over dequantized Q8G32 K/V + selected blocks + causal tail.
void cpu_qsa_compact_ref(const std::vector<float>& q,
                         const std::vector<float>& gate,
                         const std::vector<uint8_t>& k_q8,
                         const std::vector<uint8_t>& v_q8,
                         const uint32_t* selected_blocks,
                         const uint32_t* selected_counts,
                         const uint32_t* page_table,
                         uint32_t pt_offset,
                         uint32_t pos0,
                         uint32_t T,
                         uint32_t num_q_heads,
                         uint32_t num_kv_heads,
                         uint32_t max_blocks,
                         uint32_t use_compact,
                         std::vector<float>& pre_out,
                         std::vector<float>& gat_out) {
  const uint32_t gqa_group = num_q_heads / num_kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  pre_out.assign(static_cast<size_t>(T) * num_q_heads * kHeadDim, 0.0f);
  gat_out.assign(static_cast<size_t>(T) * num_q_heads * kHeadDim, 0.0f);

  std::vector<uint32_t> active_pos;
  float k_row[kHeadDim];
  float v_row[kHeadDim];
  for (uint32_t t = 0u; t < T; ++t) {
    const uint32_t vis = pos0 + t + 1u;
    const uint32_t n_pool = vis / kKPool;
    const uint32_t tail_start = n_pool * kKPool;
    active_pos.clear();
    if (use_compact != 0u && selected_blocks != nullptr && selected_counts != nullptr) {
      const uint32_t cnt = std::min(selected_counts[t], std::min(n_pool, max_blocks));
      const uint32_t* sel = selected_blocks + static_cast<size_t>(t) * max_blocks;
      for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t b = sel[i];
        if (b >= n_pool) continue;
        for (uint32_t r = 0u; r < kKPool; ++r) active_pos.push_back(b * kKPool + r);
      }
    } else {
      for (uint32_t p = 0u; p < tail_start; ++p) active_pos.push_back(p);
    }
    for (uint32_t p = tail_start; p < vis; ++p) active_pos.push_back(p);

    for (uint32_t h = 0u; h < num_q_heads; ++h) {
      const uint32_t h_kv = h / gqa_group;
      const float* qh = q.data() + (static_cast<size_t>(t) * num_q_heads + h) * kHeadDim;
      const float* gh = gate.data() + (static_cast<size_t>(t) * num_q_heads + h) * kHeadDim;
      float* dst_pre = pre_out.data() + (static_cast<size_t>(t) * num_q_heads + h) * kHeadDim;
      float* dst_gat = gat_out.data() + (static_cast<size_t>(t) * num_q_heads + h) * kHeadDim;

      if (active_pos.empty()) {
        for (uint32_t d = 0u; d < kHeadDim; ++d) {
          dst_pre[d] = 0.0f;
          dst_gat[d] = 0.0f;
        }
        continue;
      }

      std::vector<double> scores(active_pos.size(), 0.0);
      double max_s = -1e300;
      for (size_t i = 0u; i < active_pos.size(); ++i) {
        const uint32_t pp = paged_kv_row(active_pos[i], page_table, pt_offset);
        dequant_q8g32_row(k_q8.data(), pp, h_kv, num_kv_heads, k_row);
        double dot = 0.0;
        for (uint32_t d = 0u; d < kHeadDim; ++d) {
          dot += static_cast<double>(qh[d]) * static_cast<double>(k_row[d]);
        }
        scores[i] = dot * static_cast<double>(scale);
        max_s = std::max(max_s, scores[i]);
      }

      double acc[kHeadDim] = {};
      double lsum = 0.0;
      for (size_t i = 0u; i < active_pos.size(); ++i) {
        const double w = std::exp(scores[i] - max_s);
        lsum += w;
        const uint32_t pp = paged_kv_row(active_pos[i], page_table, pt_offset);
        dequant_q8g32_row(v_q8.data(), pp, h_kv, num_kv_heads, v_row);
        for (uint32_t d = 0u; d < kHeadDim; ++d) {
          acc[d] += w * static_cast<double>(v_row[d]);
        }
      }
      const double inv_l = (lsum > 0.0) ? (1.0 / lsum) : 0.0;
      for (uint32_t d = 0u; d < kHeadDim; ++d) {
        const float pre = static_cast<float>(acc[d] * inv_l);
        dst_pre[d] = pre;
        dst_gat[d] = pre * (1.0f / (1.0f + std::exp(-gh[d])));
      }
    }
  }
}

void build_scattered_selection(uint32_t pos0,
                               uint32_t T,
                               uint32_t max_blocks,
                               const std::vector<uint32_t>& target_counts,
                               uint32_t seed,
                               std::vector<uint32_t>& sel_blocks,
                               std::vector<uint32_t>& sel_counts) {
  sel_blocks.assign(static_cast<size_t>(T) * max_blocks, 0u);
  sel_counts.assign(T, 0u);
  std::mt19937 rng(seed);
  for (uint32_t t = 0u; t < T; ++t) {
    const uint32_t vis = pos0 + t + 1u;
    const uint32_t n_pool = vis / kKPool;
    const uint32_t want = std::min(target_counts[t], std::min(n_pool, max_blocks));
    sel_counts[t] = want;
    if (want == 0u) continue;
    std::vector<uint32_t> chosen;
    chosen.reserve(want);
    // Guarantee block 0 and last pool block are represented + scattered stride across [0, n_pool)
    if (want == n_pool) {
      for (uint32_t b = 0u; b < n_pool; ++b) chosen.push_back(b);
    } else {
      const double step = static_cast<double>(n_pool) / static_cast<double>(want);
      uint32_t prev = 0u;
      for (uint32_t i = 0u; i < want; ++i) {
        const uint32_t lo = (i == 0u) ? 0u : (prev + 1u);
        const uint32_t hi_max = n_pool - (want - i);
        const uint32_t ideal = static_cast<uint32_t>(static_cast<double>(i) * step);
        const uint32_t jitter = (hi_max > lo) ? (rng() % std::min<uint32_t>(7u, hi_max - lo + 1u)) : 0u;
        uint32_t b = std::clamp(ideal + jitter, lo, hi_max);
        if (i == want - 1u) b = hi_max;  // include highest pool block near pos0
        chosen.push_back(b);
        prev = b;
      }
    }
    for (uint32_t i = 0u; i < want; ++i) {
      sel_blocks[static_cast<size_t>(t) * max_blocks + i] = chosen[i];
    }
  }
}

void build_mask_from_selection(uint32_t pos0,
                               uint32_t T,
                               uint32_t max_blocks,
                               const std::vector<uint32_t>& sel_blocks,
                               const std::vector<uint32_t>& sel_counts,
                               std::vector<uint8_t>& vmask) {
  const uint32_t seq_stride = pos0 + T;
  vmask.assign(static_cast<size_t>(T) * seq_stride, 0u);
  for (uint32_t t = 0u; t < T; ++t) {
    const uint32_t vis = pos0 + t + 1u;
    const uint32_t n_pool = vis / kKPool;
    const uint32_t cnt = std::min(sel_counts[t], std::min(n_pool, max_blocks));
    uint8_t* row = vmask.data() + static_cast<size_t>(t) * seq_stride;
    for (uint32_t i = 0u; i < cnt; ++i) {
      const uint32_t b = sel_blocks[static_cast<size_t>(t) * max_blocks + i];
      if (b >= n_pool) continue;
      for (uint32_t r = 0u; r < kKPool; ++r) row[b * kKPool + r] = 1u;
    }
    for (uint32_t p = n_pool * kKPool; p < vis; ++p) row[p] = 1u;
  }
}

void populate_selected_kv_rows(std::vector<uint8_t>& k_q8,
                               std::vector<uint8_t>& v_q8,
                               uint32_t pos0,
                               uint32_t T,
                               uint32_t num_kv_heads,
                               uint32_t max_blocks,
                               const std::vector<uint32_t>& sel_blocks,
                               const std::vector<uint32_t>& sel_counts,
                               uint32_t seed_base) {
  for (uint32_t t = 0u; t < T; ++t) {
    const uint32_t vis = pos0 + t + 1u;
    const uint32_t n_pool = vis / kKPool;
    const uint32_t cnt = std::min(sel_counts[t], std::min(n_pool, max_blocks));
    for (uint32_t i = 0u; i < cnt; ++i) {
      const uint32_t b = sel_blocks[static_cast<size_t>(t) * max_blocks + i];
      if (b >= n_pool) continue;
      for (uint32_t r = 0u; r < kKPool; ++r) {
        const uint32_t p = b * kKPool + r;
        write_q8g32_row(k_q8.data(), p, num_kv_heads, seed_base + p * 2u + 0u);
        write_q8g32_row(v_q8.data(), p, num_kv_heads, seed_base + p * 2u + 1u);
      }
    }
    for (uint32_t p = n_pool * kKPool; p < vis; ++p) {
      write_q8g32_row(k_q8.data(), p, num_kv_heads, seed_base + p * 2u + 0u);
      write_q8g32_row(v_q8.data(), p, num_kv_heads, seed_base + p * 2u + 1u);
    }
  }
}

void poison_q8g32_row(uint8_t* kv_buf, uint32_t row, uint32_t num_kv_heads) {
  for (uint32_t h = 0u; h < num_kv_heads; ++h) {
    uint8_t* dh = kv_buf + (static_cast<size_t>(row) * num_kv_heads + h) * kHeadBytes;
    std::memset(dh, 0xFF, kHeadDim);
    uint16_t* sm = reinterpret_cast<uint16_t*>(dh + kHeadDim);
    for (uint32_t g = 0u; g < kHeadGroups; ++g) {
      sm[g * 2u + 0u] = 0x5640u;  // +100.0 in FP16
      sm[g * 2u + 1u] = 0x5640u;  // +100.0 in FP16
    }
  }
}

void repoison_selected_kv_rows(std::vector<uint8_t>& k_q8,
                               std::vector<uint8_t>& v_q8,
                               uint32_t pos0,
                               uint32_t T,
                               uint32_t num_kv_heads,
                               uint32_t max_blocks,
                               const std::vector<uint32_t>& sel_blocks,
                               const std::vector<uint32_t>& sel_counts) {
  for (uint32_t t = 0u; t < T; ++t) {
    const uint32_t vis = pos0 + t + 1u;
    const uint32_t n_pool = vis / kKPool;
    const uint32_t cnt = std::min(sel_counts[t], std::min(n_pool, max_blocks));
    for (uint32_t i = 0u; i < cnt; ++i) {
      const uint32_t b = sel_blocks[static_cast<size_t>(t) * max_blocks + i];
      if (b >= n_pool) continue;
      for (uint32_t r = 0u; r < kKPool; ++r) {
        poison_q8g32_row(k_q8.data(), b * kKPool + r, num_kv_heads);
        poison_q8g32_row(v_q8.data(), b * kKPool + r, num_kv_heads);
      }
    }
    for (uint32_t p = n_pool * kKPool; p < vis; ++p) {
      poison_q8g32_row(k_q8.data(), p, num_kv_heads);
      poison_q8g32_row(v_q8.data(), p, num_kv_heads);
    }
  }
}

}  // namespace

ARCJET_TEST(v17_qsa_compact_split_short_ctx_unpruned_and_small_selected) {
  constexpr uint32_t MAX_BLOCKS = 512u;
  const float nan = std::numeric_limits<float>::quiet_NaN();

  struct ShortCase {
    uint32_t pos0;
    uint32_t M;
    uint32_t nqh;
    uint32_t nkvh;
    bool run_dense;
  };
  // Covers M = 1, 4, 5, 8 across both aligned (pos0 = 256) and causal-tail (pos0 = 257).
  const ShortCase cases[] = {
      {256u, 1u, 16u, 2u, true},
      {257u, 4u,  8u, 1u, true},
      {256u, 4u, 16u, 2u, false},
      {257u, 5u, 16u, 2u, false},
      {256u, 8u, 16u, 2u, false},
  };

  float worst_vs_split = 0.0f;
  float worst_vs_cpu = 0.0f;

  for (const auto& sc : cases) {
    const uint32_t pos0 = sc.pos0;
    const uint32_t M = sc.M;
    const uint32_t NQH = sc.nqh;
    const uint32_t NKVH = sc.nkvh;
    {
      const uint32_t total_rows = pos0 + M;
      const uint32_t splits =
          arcjet::xe::seq::qsa_compact_split_choose_splits(M, NQH, NKVH, MAX_BLOCKS);
      ASSERT_TRUE(splits >= 1u && splits <= 32u);
      ASSERT_TRUE(M * NKVH * splits >= 64u);

      const auto q = rand_f32(static_cast<size_t>(M) * NQH * kHeadDim, 1000u + pos0 + M);
      const auto gate = rand_f32(static_cast<size_t>(M) * NQH * kHeadDim, 2000u + pos0 + M);

      // (A) Unpruned dense mode (use_compact = 0, nullptr selection buffers)
      if (sc.run_dense) {
        std::vector<uint8_t> k_q8(static_cast<size_t>(total_rows) * NKVH * kHeadBytes, 0u);
        std::vector<uint8_t> v_q8(static_cast<size_t>(total_rows) * NKVH * kHeadBytes, 0u);
        for (uint32_t p = 0u; p < total_rows; ++p) {
          write_q8g32_row(k_q8.data(), p, NKVH, 3000u + p * 2u);
          write_q8g32_row(v_q8.data(), p, NKVH, 3000u + p * 2u + 1u);
        }
        const size_t slices = static_cast<size_t>(M) * NQH * splits;
        std::vector<float> ref_acc(slices * kHeadDim, 0.0f);
        std::vector<float2> ref_ml(slices, float2(0.0f, 0.0f));
        std::vector<float> ref_pre(static_cast<size_t>(M) * NQH * kHeadDim, 0.0f);
        std::vector<float> ref_gat(static_cast<size_t>(M) * NQH * kHeadDim, 0.0f);
        cl_xmx::launch_nd(M * NKVH * splits, 1u, 128u, 16u, [&] {
          qsa_flash_decode_gqa8_split_q8g32_kernel(q.data(), k_q8.data(), v_q8.data(), nullptr,
                                                   ref_acc.data(), ref_ml.data(), pos0, M, NQH,
                                                   NKVH, splits, 0u);
        });
        cl_xmx::launch_nd(M * NQH * 2u, 1u, 64u, 16u, [&] {
          qsa_flash_decode_gqa8_reduce_kernel(ref_acc.data(), ref_ml.data(), gate.data(),
                                              ref_pre.data(), ref_gat.data(), M, NQH, splits);
        });

        std::vector<float> got_acc(slices * kHeadDim, nan);
        std::vector<float2> got_ml(slices, float2(nan, nan));
        std::vector<float> got_pre(static_cast<size_t>(M) * NQH * kHeadDim, nan);
        std::vector<float> got_gat(static_cast<size_t>(M) * NQH * kHeadDim, nan);
        cl_xmx::launch_nd(M * NKVH * splits, 1u, 128u, 16u, [&] {
          qsa_flash_compact_gqa8_split_q8g32_kernel(q.data(), k_q8.data(), v_q8.data(), nullptr,
                                                    nullptr, nullptr, 0u, got_acc.data(),
                                                    got_ml.data(), pos0, M, NQH, NKVH, MAX_BLOCKS,
                                                    splits, 0u);
        });
        cl_xmx::launch_nd(M * NQH * 2u, 1u, 64u, 16u, [&] {
          qsa_flash_decode_gqa8_reduce_kernel(got_acc.data(), got_ml.data(), gate.data(),
                                              got_pre.data(), got_gat.data(), M, NQH, splits);
        });

        std::vector<float> cpu_pre, cpu_gat;
        cpu_qsa_compact_ref(q, gate, k_q8, v_q8, nullptr, nullptr, nullptr, 0u, pos0, M, NQH,
                            NKVH, MAX_BLOCKS, 0u, cpu_pre, cpu_gat);

        for (size_t i = 0u; i < got_gat.size(); ++i) {
          ASSERT_TRUE(std::isfinite(got_pre[i]) && std::isfinite(got_gat[i]));
          worst_vs_split = std::fmax(worst_vs_split, std::fabs(got_pre[i] - ref_pre[i]));
          worst_vs_split = std::fmax(worst_vs_split, std::fabs(got_gat[i] - ref_gat[i]));
          worst_vs_cpu = std::fmax(worst_vs_cpu, std::fabs(got_pre[i] - cpu_pre[i]));
          worst_vs_cpu = std::fmax(worst_vs_cpu, std::fabs(got_gat[i] - cpu_gat[i]));
        }
      }

      // (B) Small selected count (< num_splits) with empty splits + poisoned unselected rows
      {
        std::vector<uint32_t> target_cnt(M);
        for (uint32_t t = 0u; t < M; ++t) target_cnt[t] = (t % 4u);  // 0, 1, 2, 3 blocks
        std::vector<uint32_t> sel_blocks, sel_counts;
        build_scattered_selection(pos0, M, MAX_BLOCKS, target_cnt, 4000u + pos0 + M, sel_blocks,
                                  sel_counts);

        // Poison unselected KV rows so any stray read fails immediately
        std::vector<uint8_t> k_sparse(static_cast<size_t>(total_rows) * NKVH * kHeadBytes);
        std::vector<uint8_t> v_sparse(static_cast<size_t>(total_rows) * NKVH * kHeadBytes);
        poison_q8g32_buffer(k_sparse);
        poison_q8g32_buffer(v_sparse);
        populate_selected_kv_rows(k_sparse, v_sparse, pos0, M, NKVH, MAX_BLOCKS, sel_blocks,
                                  sel_counts, 5000u + pos0);

        std::vector<uint8_t> vmask;
        build_mask_from_selection(pos0, M, MAX_BLOCKS, sel_blocks, sel_counts, vmask);

        const size_t slices = static_cast<size_t>(M) * NQH * splits;
        std::vector<float> ref_acc(slices * kHeadDim, 0.0f);
        std::vector<float2> ref_ml(slices, float2(0.0f, 0.0f));
        std::vector<float> ref_pre(static_cast<size_t>(M) * NQH * kHeadDim, 0.0f);
        std::vector<float> ref_gat(static_cast<size_t>(M) * NQH * kHeadDim, 0.0f);
        cl_xmx::launch_nd(M * NKVH * splits, 1u, 128u, 16u, [&] {
          qsa_flash_decode_gqa8_split_q8g32_kernel(q.data(), k_sparse.data(), v_sparse.data(),
                                                   vmask.data(), ref_acc.data(), ref_ml.data(),
                                                   pos0, M, NQH, NKVH, splits, 1u);
        });
        cl_xmx::launch_nd(M * NQH * 2u, 1u, 64u, 16u, [&] {
          qsa_flash_decode_gqa8_reduce_kernel(ref_acc.data(), ref_ml.data(), gate.data(),
                                              ref_pre.data(), ref_gat.data(), M, NQH, splits);
        });

        std::vector<float> got_acc(slices * kHeadDim, nan);
        std::vector<float2> got_ml(slices, float2(nan, nan));
        std::vector<float> got_pre(static_cast<size_t>(M) * NQH * kHeadDim, nan);
        std::vector<float> got_gat(static_cast<size_t>(M) * NQH * kHeadDim, nan);
        cl_xmx::launch_nd(M * NKVH * splits, 1u, 128u, 16u, [&] {
          qsa_flash_compact_gqa8_split_q8g32_kernel(q.data(), k_sparse.data(), v_sparse.data(),
                                                    sel_blocks.data(), sel_counts.data(), nullptr,
                                                    0u, got_acc.data(), got_ml.data(), pos0, M,
                                                    NQH, NKVH, MAX_BLOCKS, splits, 1u);
        });

        // Verify empty splits (split_id >= active_blocks) emit exact (-FLT_MAX, 0.0f)
        for (uint32_t t = 0u; t < M; ++t) {
          const uint32_t vis = pos0 + t + 1u;
          const uint32_t has_tail = ((vis % kKPool) != 0u) ? 1u : 0u;
          const uint32_t active_blocks = sel_counts[t] + has_tail;
          for (uint32_t h = 0u; h < NQH; ++h) {
            for (uint32_t s = 0u; s < splits; ++s) {
              const float2 ml = got_ml[(static_cast<size_t>(t) * NQH + h) * splits + s];
              if (s >= active_blocks) {
                ASSERT_EQ(ml.x, kSentinelNegMax);
                ASSERT_EQ(ml.y, 0.0f);
              } else {
                ASSERT_TRUE(std::isfinite(ml.x) && ml.y > 0.0f);
              }
            }
          }
        }

        cl_xmx::launch_nd(M * NQH * 2u, 1u, 64u, 16u, [&] {
          qsa_flash_decode_gqa8_reduce_kernel(got_acc.data(), got_ml.data(), gate.data(),
                                              got_pre.data(), got_gat.data(), M, NQH, splits);
        });

        std::vector<float> cpu_pre, cpu_gat;
        cpu_qsa_compact_ref(q, gate, k_sparse, v_sparse, sel_blocks.data(), sel_counts.data(),
                            nullptr, 0u, pos0, M, NQH, NKVH, MAX_BLOCKS, 1u, cpu_pre, cpu_gat);

        for (size_t i = 0u; i < got_gat.size(); ++i) {
          ASSERT_TRUE(std::isfinite(got_pre[i]) && std::isfinite(got_gat[i]));
          worst_vs_split = std::fmax(worst_vs_split, std::fabs(got_pre[i] - ref_pre[i]));
          worst_vs_split = std::fmax(worst_vs_split, std::fabs(got_gat[i] - ref_gat[i]));
          worst_vs_cpu = std::fmax(worst_vs_cpu, std::fabs(got_pre[i] - cpu_pre[i]));
          worst_vs_cpu = std::fmax(worst_vs_cpu, std::fabs(got_gat[i] - cpu_gat[i]));
        }
      }
    }
  }
  std::printf("[v17_qsa_compact_split short_ctx] max_abs_err vs_split=%.3e vs_cpu=%.3e\n",
              static_cast<double>(worst_vs_split), static_cast<double>(worst_vs_cpu));
  ASSERT_TRUE(worst_vs_split < 1e-4f);
  ASSERT_TRUE(worst_vs_cpu < 1e-4f);
}

ARCJET_TEST(v17_qsa_compact_split_long_ctx_64k_and_200k) {
  constexpr uint32_t MAX_BLOCKS = 512u;
  const float nan = std::numeric_limits<float>::quiet_NaN();

  struct LongCase {
    uint32_t pos0;
    uint32_t M;
    uint32_t nqh;
    uint32_t nkvh;
    uint32_t sel_cnt;
    bool compare_split_kernel;
  };
  // Covers M = 1, 4, 5, 8 at 64K and 200K (both aligned and pos0 % 4 != 0 causal tail),
  // full selected_counts = 512 at 64K and 200K, HQ=16/HKV=2 production split counts (32,8,7,4),
  // and direct comparison against both qsa_flash_decode_gqa8_split_q8g32_kernel and CPU oracle.
  const LongCase cases[] = {
      {65537u, 1u,  8u, 1u, 512u, true},   // 64K, pos0%4==1, M=1, full 512 vs split + CPU
      {200000u, 1u, 16u, 2u, 512u, false}, // 200K (50K blocks), M=1, HQ=16/HKV=2, full 512 vs CPU
      {65536u, 4u, 16u, 2u,  24u, true},   // 64K, M=4, HQ=16/HKV=2 (splits=8) vs split + CPU
      {200001u, 4u,  8u, 1u, 128u, false}, // 200K, pos0%4==1, M=4, scattered 128 blocks vs CPU
      {200003u, 5u, 16u, 2u,  24u, true},  // 200K, pos0%4==3, M=5 (A3 cliff), splits=7 vs split + CPU
      {200000u, 8u, 16u, 2u,  16u, true},  // 200K, M=8, HQ=16/HKV=2 (splits=4) vs split + CPU
  };

  // Allocate one reusable 200K+16 poisoned KV buffer (avoids repeated 220 MiB allocations)
  constexpr uint32_t kMaxRows = 200016u;
  constexpr uint32_t kMaxKvHeads = 2u;
  std::vector<uint8_t> k_q8(static_cast<size_t>(kMaxRows) * kMaxKvHeads * kHeadBytes);
  std::vector<uint8_t> v_q8(static_cast<size_t>(kMaxRows) * kMaxKvHeads * kHeadBytes);
  poison_q8g32_buffer(k_q8);
  poison_q8g32_buffer(v_q8);

  float worst_vs_split = 0.0f;
  float worst_vs_cpu = 0.0f;

  for (const auto& c : cases) {
    const uint32_t splits =
        arcjet::xe::seq::qsa_compact_split_choose_splits(c.M, c.nqh, c.nkvh, MAX_BLOCKS);
    ASSERT_TRUE(splits >= 1u && splits <= 32u);
    if (c.M * c.nkvh >= 2u) {
      ASSERT_TRUE(c.M * c.nkvh * splits >= 64u);
    }

    const auto q = rand_f32(static_cast<size_t>(c.M) * c.nqh * kHeadDim, 7000u + c.pos0 + c.M);
    const auto gate = rand_f32(static_cast<size_t>(c.M) * c.nqh * kHeadDim, 8000u + c.pos0 + c.M);
    std::vector<uint32_t> target_cnt(c.M, c.sel_cnt);
    std::vector<uint32_t> sel_blocks, sel_counts;
    build_scattered_selection(c.pos0, c.M, MAX_BLOCKS, target_cnt, 9000u + c.pos0 + c.M + c.sel_cnt,
                              sel_blocks, sel_counts);
    populate_selected_kv_rows(k_q8, v_q8, c.pos0, c.M, c.nkvh, MAX_BLOCKS, sel_blocks, sel_counts,
                              10000u + c.M * 97u + c.sel_cnt);

    const size_t slices = static_cast<size_t>(c.M) * c.nqh * splits;
    std::vector<float> got_acc(slices * kHeadDim, nan);
    std::vector<float2> got_ml(slices, float2(nan, nan));
    std::vector<float> got_pre(static_cast<size_t>(c.M) * c.nqh * kHeadDim, nan);
    std::vector<float> got_gat(static_cast<size_t>(c.M) * c.nqh * kHeadDim, nan);

    cl_xmx::launch_nd(c.M * c.nkvh * splits, 1u, 128u, 16u, [&] {
      qsa_flash_compact_gqa8_split_q8g32_kernel(q.data(), k_q8.data(), v_q8.data(),
                                                sel_blocks.data(), sel_counts.data(), nullptr, 0u,
                                                got_acc.data(), got_ml.data(), c.pos0, c.M, c.nqh,
                                                c.nkvh, MAX_BLOCKS, splits, 1u);
    });
    cl_xmx::launch_nd(c.M * c.nqh * 2u, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(got_acc.data(), got_ml.data(), gate.data(),
                                          got_pre.data(), got_gat.data(), c.M, c.nqh, splits);
    });

    std::vector<float> cpu_pre, cpu_gat;
    cpu_qsa_compact_ref(q, gate, k_q8, v_q8, sel_blocks.data(), sel_counts.data(), nullptr, 0u,
                        c.pos0, c.M, c.nqh, c.nkvh, MAX_BLOCKS, 1u, cpu_pre, cpu_gat);

    float case_vs_cpu = 0.0f;
    for (size_t i = 0u; i < got_gat.size(); ++i) {
      ASSERT_TRUE(std::isfinite(got_pre[i]) && std::isfinite(got_gat[i]));
      case_vs_cpu = std::fmax(case_vs_cpu, std::fabs(got_pre[i] - cpu_pre[i]));
      case_vs_cpu = std::fmax(case_vs_cpu, std::fabs(got_gat[i] - cpu_gat[i]));
    }
    worst_vs_cpu = std::fmax(worst_vs_cpu, case_vs_cpu);

    float case_vs_split = 0.0f;
    if (c.compare_split_kernel) {
      std::vector<uint8_t> vmask;
      build_mask_from_selection(c.pos0, c.M, MAX_BLOCKS, sel_blocks, sel_counts, vmask);
      std::vector<float> ref_acc(slices * kHeadDim, 0.0f);
      std::vector<float2> ref_ml(slices, float2(0.0f, 0.0f));
      std::vector<float> ref_pre(static_cast<size_t>(c.M) * c.nqh * kHeadDim, 0.0f);
      std::vector<float> ref_gat(static_cast<size_t>(c.M) * c.nqh * kHeadDim, 0.0f);
      cl_xmx::launch_nd(c.M * c.nkvh * splits, 1u, 128u, 16u, [&] {
        qsa_flash_decode_gqa8_split_q8g32_kernel(q.data(), k_q8.data(), v_q8.data(), vmask.data(),
                                                 ref_acc.data(), ref_ml.data(), c.pos0, c.M, c.nqh,
                                                 c.nkvh, splits, 1u);
      });
      cl_xmx::launch_nd(c.M * c.nqh * 2u, 1u, 64u, 16u, [&] {
        qsa_flash_decode_gqa8_reduce_kernel(ref_acc.data(), ref_ml.data(), gate.data(),
                                            ref_pre.data(), ref_gat.data(), c.M, c.nqh, splits);
      });
      for (size_t i = 0u; i < got_gat.size(); ++i) {
        case_vs_split = std::fmax(case_vs_split, std::fabs(got_pre[i] - ref_pre[i]));
        case_vs_split = std::fmax(case_vs_split, std::fabs(got_gat[i] - ref_gat[i]));
      }
      worst_vs_split = std::fmax(worst_vs_split, case_vs_split);
    }

    if (c.compare_split_kernel) {
      std::printf(
          "[v17_qsa_compact_split pos0=%u M=%u HQ=%u HKV=%u sel=%u splits=%u] vs_split=%.3e vs_cpu=%.3e\n",
          c.pos0, c.M, c.nqh, c.nkvh, c.sel_cnt, splits, static_cast<double>(case_vs_split),
          static_cast<double>(case_vs_cpu));
    } else {
      std::printf(
          "[v17_qsa_compact_split pos0=%u M=%u HQ=%u HKV=%u sel=%u splits=%u] vs_split=n/a vs_cpu=%.3e\n",
          c.pos0, c.M, c.nqh, c.nkvh, c.sel_cnt, splits, static_cast<double>(case_vs_cpu));
    }
    ASSERT_TRUE(case_vs_cpu < 1e-4f);
    ASSERT_TRUE(case_vs_split < 1e-4f);
    repoison_selected_kv_rows(k_q8, v_q8, c.pos0, c.M, c.nkvh, MAX_BLOCKS, sel_blocks, sel_counts);
  }

  ASSERT_TRUE(worst_vs_cpu < 1e-4f);
  ASSERT_TRUE(worst_vs_split < 1e-4f);
}

ARCJET_TEST(v17_qsa_compact_split_oob_guards_slack_wgs_and_paged_kv) {
  const float nan = std::numeric_limits<float>::quiet_NaN();

  // 1. OOB block IDs, clamped selected_counts, slack WGs, and zero-active all-empty row
  {
    constexpr uint32_t NQH = 10u, NKVH = 1u, MAX_BLOCKS = 16u;  // gqa_group=10 -> q_chunks=2!
    constexpr uint32_t M = 2u, pos0 = 3u, splits = 8u;
    // t=0: vis=4 -> n_pool=1, tail_len=0; t=1: vis=5 -> n_pool=1, tail_len=1
    const uint32_t total_rows = pos0 + M;
    const auto q = rand_f32(static_cast<size_t>(M) * NQH * kHeadDim, 12001u);
    const auto gate = rand_f32(static_cast<size_t>(M) * NQH * kHeadDim, 12002u);
    std::vector<uint8_t> k_q8(static_cast<size_t>(total_rows) * NKVH * kHeadBytes);
    std::vector<uint8_t> v_q8(static_cast<size_t>(total_rows) * NKVH * kHeadBytes);
    for (uint32_t p = 0u; p < total_rows; ++p) {
      write_q8g32_row(k_q8.data(), p, NKVH, 12100u + p * 2u);
      write_q8g32_row(v_q8.data(), p, NKVH, 12100u + p * 2u + 1u);
    }

    // t=0: selected_counts=0 and tail_len=0 -> 0 active blocks (all splits empty -> output 0.0f)
    // t=1: selected_counts=999 (clamped to min(n_pool=1, max_blocks=16)=1) with OOB block id
    //      b=77 >= n_pool -> skipped cleanly, only tail token p=4 attended!
    std::vector<uint32_t> sel_blocks(static_cast<size_t>(M) * MAX_BLOCKS, 0xFFFFFFFFu);
    sel_blocks[MAX_BLOCKS + 0u] = 77u;  // OOB block ID for t=1
    std::vector<uint32_t> sel_counts = {0u, 999u};

    const uint32_t q_chunks = ((NQH / NKVH) + 7u) >> 3;  // 2
    const uint32_t base_wgs = M * NKVH * q_chunks;
    const size_t slices = static_cast<size_t>(M) * NQH * splits;
    // Extra guard slots after buffer to verify slack WGs never write out of bounds
    constexpr size_t kGuard = 64u;
    std::vector<float> got_acc(slices * kHeadDim + kGuard, nan);
    std::vector<float2> got_ml(slices + kGuard, float2(nan, nan));
    for (size_t i = 0u; i < kGuard; ++i) {
      got_acc[slices * kHeadDim + i] = -777.0f;
      got_ml[slices + i] = float2(-777.0f, -777.0f);
    }
    std::vector<float> got_pre(static_cast<size_t>(M) * NQH * kHeadDim, nan);
    std::vector<float> got_gat(static_cast<size_t>(M) * NQH * kHeadDim, nan);

    // Launch with +2 slack splits!
    cl_xmx::launch_nd(base_wgs * (splits + 2u), 1u, 128u, 16u, [&] {
      qsa_flash_compact_gqa8_split_q8g32_kernel(q.data(), k_q8.data(), v_q8.data(),
                                                sel_blocks.data(), sel_counts.data(), nullptr, 0u,
                                                got_acc.data(), got_ml.data(), pos0, M, NQH, NKVH,
                                                MAX_BLOCKS, splits, 1u);
    });
    for (size_t i = 0u; i < kGuard; ++i) {
      ASSERT_EQ(got_acc[slices * kHeadDim + i], -777.0f);
      ASSERT_EQ(got_ml[slices + i].x, -777.0f);
      ASSERT_EQ(got_ml[slices + i].y, -777.0f);
    }
    // Row t=0: every split must have (-FLT_MAX, 0.0f)
    for (uint32_t h = 0u; h < NQH; ++h) {
      for (uint32_t s = 0u; s < splits; ++s) {
        const float2 ml = got_ml[static_cast<size_t>(h) * splits + s];
        ASSERT_EQ(ml.x, kSentinelNegMax);
        ASSERT_EQ(ml.y, 0.0f);
      }
    }
    // Row t=1: split 0 had only OOB block 77 -> (-FLT_MAX, 0.0f); split 1 had tail token -> l > 0;
    // splits 2..7 -> empty sentinel (-FLT_MAX, 0.0f)
    for (uint32_t h = 0u; h < NQH; ++h) {
      const size_t base_ml = (static_cast<size_t>(1u) * NQH + h) * splits;
      ASSERT_EQ(got_ml[base_ml + 0u].x, kSentinelNegMax);
      ASSERT_EQ(got_ml[base_ml + 0u].y, 0.0f);
      ASSERT_TRUE(std::isfinite(got_ml[base_ml + 1u].x) && got_ml[base_ml + 1u].y > 0.0f);
      for (uint32_t s = 2u; s < splits; ++s) {
        ASSERT_EQ(got_ml[base_ml + s].x, kSentinelNegMax);
        ASSERT_EQ(got_ml[base_ml + s].y, 0.0f);
      }
    }

    cl_xmx::launch_nd(M * NQH * 2u, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(got_acc.data(), got_ml.data(), gate.data(),
                                          got_pre.data(), got_gat.data(), M, NQH, splits);
    });

    std::vector<float> cpu_pre, cpu_gat;
    cpu_qsa_compact_ref(q, gate, k_q8, v_q8, sel_blocks.data(), sel_counts.data(), nullptr, 0u,
                        pos0, M, NQH, NKVH, MAX_BLOCKS, 1u, cpu_pre, cpu_gat);
    for (size_t i = 0u; i < got_gat.size(); ++i) {
      ASSERT_TRUE(std::isfinite(got_pre[i]) && std::isfinite(got_gat[i]));
      ASSERT_TRUE(std::fabs(got_pre[i] - cpu_pre[i]) < 1e-4f);
      ASSERT_TRUE(std::fabs(got_gat[i] - cpu_gat[i]) < 1e-4f);
    }
    for (size_t i = 0u; i < static_cast<size_t>(NQH) * kHeadDim; ++i) {
      ASSERT_EQ(got_pre[i], 0.0f);
      ASSERT_EQ(got_gat[i], 0.0f);
    }
  }

  // 2. 64-token Paged KV (shuffled page table with pt_offset > 0) bit-exact vs contiguous
  {
    constexpr uint32_t NQH = 16u, NKVH = 2u, MAX_BLOCKS = 64u;
    constexpr uint32_t M = 4u, pos0 = 323u;  // 6 pages (384 rows), pos0 % 4 == 3
    constexpr uint32_t NUM_PAGES = 8u;
    constexpr uint32_t POOL_ROWS = NUM_PAGES * 64u;
    const uint32_t splits =
        arcjet::xe::seq::qsa_compact_split_choose_splits(M, NQH, NKVH, MAX_BLOCKS);

    const uint32_t shuffled[NUM_PAGES] = {5u, 2u, 7u, 0u, 3u, 1u, 6u, 4u};
    std::vector<uint32_t> page_tables(16u, 0u);
    constexpr uint32_t pt_off = 8u;
    for (uint32_t i = 0u; i < NUM_PAGES; ++i) page_tables[pt_off + i] = shuffled[i];

    const auto q = rand_f32(static_cast<size_t>(M) * NQH * kHeadDim, 13001u);
    const auto gate = rand_f32(static_cast<size_t>(M) * NQH * kHeadDim, 13002u);
    std::vector<uint8_t> k_cont(static_cast<size_t>(POOL_ROWS) * NKVH * kHeadBytes);
    std::vector<uint8_t> v_cont(static_cast<size_t>(POOL_ROWS) * NKVH * kHeadBytes);
    std::vector<uint8_t> k_paged(static_cast<size_t>(POOL_ROWS) * NKVH * kHeadBytes);
    std::vector<uint8_t> v_paged(static_cast<size_t>(POOL_ROWS) * NKVH * kHeadBytes);
    poison_q8g32_buffer(k_cont);
    poison_q8g32_buffer(v_cont);
    poison_q8g32_buffer(k_paged);
    poison_q8g32_buffer(v_paged);

    std::vector<uint32_t> target_cnt(M, 24u);
    std::vector<uint32_t> sel_blocks, sel_counts;
    build_scattered_selection(pos0, M, MAX_BLOCKS, target_cnt, 13003u, sel_blocks, sel_counts);
    populate_selected_kv_rows(k_cont, v_cont, pos0, M, NKVH, MAX_BLOCKS, sel_blocks, sel_counts,
                              13100u);
    for (uint32_t lp = 0u; lp < pos0 + M; ++lp) {
      const uint32_t pp = paged_kv_row(lp, page_tables.data(), pt_off);
      const size_t row_bytes = static_cast<size_t>(NKVH) * kHeadBytes;
      std::memcpy(k_paged.data() + static_cast<size_t>(pp) * row_bytes,
                  k_cont.data() + static_cast<size_t>(lp) * row_bytes, row_bytes);
      std::memcpy(v_paged.data() + static_cast<size_t>(pp) * row_bytes,
                  v_cont.data() + static_cast<size_t>(lp) * row_bytes, row_bytes);
    }

    const size_t slices = static_cast<size_t>(M) * NQH * splits;
    std::vector<float> acc_c(slices * kHeadDim, nan), acc_p(slices * kHeadDim, nan);
    std::vector<float2> ml_c(slices, float2(nan, nan)), ml_p(slices, float2(nan, nan));
    std::vector<float> pre_c(static_cast<size_t>(M) * NQH * kHeadDim, nan);
    std::vector<float> gat_c(static_cast<size_t>(M) * NQH * kHeadDim, nan);
    std::vector<float> pre_p(static_cast<size_t>(M) * NQH * kHeadDim, nan);
    std::vector<float> gat_p(static_cast<size_t>(M) * NQH * kHeadDim, nan);

    cl_xmx::launch_nd(M * NKVH * splits, 1u, 128u, 16u, [&] {
      qsa_flash_compact_gqa8_split_q8g32_kernel(q.data(), k_cont.data(), v_cont.data(),
                                                sel_blocks.data(), sel_counts.data(), nullptr, 0u,
                                                acc_c.data(), ml_c.data(), pos0, M, NQH, NKVH,
                                                MAX_BLOCKS, splits, 1u);
    });
    cl_xmx::launch_nd(M * NQH * 2u, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(acc_c.data(), ml_c.data(), gate.data(), pre_c.data(),
                                          gat_c.data(), M, NQH, splits);
    });

    cl_xmx::launch_nd(M * NKVH * splits, 1u, 128u, 16u, [&] {
      qsa_flash_compact_gqa8_split_q8g32_kernel(q.data(), k_paged.data(), v_paged.data(),
                                                sel_blocks.data(), sel_counts.data(),
                                                page_tables.data(), pt_off, acc_p.data(),
                                                ml_p.data(), pos0, M, NQH, NKVH, MAX_BLOCKS,
                                                splits, 1u);
    });
    cl_xmx::launch_nd(M * NQH * 2u, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(acc_p.data(), ml_p.data(), gate.data(), pre_p.data(),
                                          gat_p.data(), M, NQH, splits);
    });

    for (size_t i = 0u; i < gat_c.size(); ++i) {
      ASSERT_EQ(pre_c[i], pre_p[i]);
      ASSERT_EQ(gat_c[i], gat_p[i]);
    }
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
