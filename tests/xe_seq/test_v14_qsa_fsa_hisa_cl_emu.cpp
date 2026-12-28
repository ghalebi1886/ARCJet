// Ticket 49 (Pillar 2) -- host multi-threaded OpenCL-C-as-C++ execution of the PRODUCTION
// v1.4 FSA union-block query-batched XMX QSA (Q8g32 & FP16), Low-SLM (<=12 KiB) FP16 & INT8
// XMX Indexer, HISA 64-tok coarse-to-fine selector, and M=4 shared-KV Q8g32 verify kernel.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <unordered_set>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "cl_xmx_cpu_shim.h"

inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float u16_to_f32(ushort h) { return (float)as_half(h); }
inline ushort f32_to_u16(float f) { return as_ushort((half)f); }
inline uint float_to_sortable_u32(float f) {
  const uint bits = as_uint(f + 0.0f);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}
inline uint paged_kv_row(uint pos, const uint* page_table, uint pt_offset) {
  if (page_table == 0) return pos;
  return (page_table[pt_offset + (pos >> 6)] << 6) | (pos & 63u);
}
inline uint paged_pool_row(uint pool, const uint* page_table, uint pt_offset) {
  if (page_table == 0) return pool;
  return (page_table[pt_offset + (pool >> 4)] << 4) | (pool & 15u);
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
inline float qk_dot_q8g32_slm(const uint* k_row, uint g_half,
                              float4 q0, float4 q1, float4 q2, float4 q3) {
  const uint4 kb = intel_sub_group_block_read4(k_row);
  float part;
  {
    const float2 sm = convert_float2(as_half2(k_row[64u + 0u + g_half]));
    const float4 k = convert_float4(as_uchar4(kb.x));
    const float d = fma(q0.x, k.x, fma(q0.y, k.y, fma(q0.z, k.z, q0.w * k.w)));
    part = fma(sm.x, d, sm.y * ((q0.x + q0.y) + (q0.z + q0.w)));
  }
  {
    const float2 sm = convert_float2(as_half2(k_row[64u + 2u + g_half]));
    const float4 k = convert_float4(as_uchar4(kb.y));
    const float d = fma(q1.x, k.x, fma(q1.y, k.y, fma(q1.z, k.z, q1.w * k.w)));
    part = fma(sm.x, d, fma(sm.y, (q1.x + q1.y) + (q1.z + q1.w), part));
  }
  {
    const float2 sm = convert_float2(as_half2(k_row[64u + 4u + g_half]));
    const float4 k = convert_float4(as_uchar4(kb.z));
    const float d = fma(q2.x, k.x, fma(q2.y, k.y, fma(q2.z, k.z, q2.w * k.w)));
    part = fma(sm.x, d, fma(sm.y, (q2.x + q2.y) + (q2.z + q2.w), part));
  }
  {
    const float2 sm = convert_float2(as_half2(k_row[64u + 6u + g_half]));
    const float4 k = convert_float4(as_uchar4(kb.w));
    const float d = fma(q3.x, k.x, fma(q3.y, k.y, fma(q3.z, k.z, q3.w * k.w)));
    part = fma(sm.x, d, fma(sm.y, (q3.x + q3.y) + (q3.z + q3.w), part));
  }
  return sub_group_reduce_add(part);
}

#include "qsa_v14_p2_kernels.inc"

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.4f, float hi = 0.4f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

void quantize_kv_q8g32(const std::vector<float>& src, uint32_t rows, uint32_t num_kv_heads,
                       uint32_t head_dim, std::vector<uint8_t>& dst) {
  const uint32_t num_groups = head_dim / 32u;
  const uint32_t head_bytes = head_dim + num_groups * 4u;
  dst.assign(static_cast<size_t>(rows) * num_kv_heads * head_bytes, 0u);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t h = 0; h < num_kv_heads; ++h) {
      const float* sh = src.data() + (static_cast<size_t>(r) * num_kv_heads + h) * head_dim;
      uint8_t* dh = dst.data() + (static_cast<size_t>(r) * num_kv_heads + h) * head_bytes;
      uint16_t* sm = reinterpret_cast<uint16_t*>(dh + head_dim);
      for (uint32_t g = 0; g < num_groups; ++g) {
        float gmin = sh[g * 32u], gmax = gmin;
        for (uint32_t i = 1; i < 32u; ++i) {
          gmin = std::fmin(gmin, sh[g * 32u + i]);
          gmax = std::fmax(gmax, sh[g * 32u + i]);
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
        for (uint32_t i = 0; i < 32u; ++i) {
          float q = std::clamp(std::rint((sh[g * 32u + i] - f_mn) * inv), 0.0f, 255.0f);
          dh[g * 32u + i] = static_cast<uint8_t>(q);
        }
      }
    }
  }
}

}  // namespace

ARCJET_TEST(v14_fsa_query_batched_xmx_qsa_q8g32_and_fp16_parity) {
  constexpr uint32_t NQH = 8u, NKVH = 1u, HD = 256u, KPOOL = 4u, MAX_BLOCKS = 16u;
  struct Case {
    uint32_t pos0;
    uint32_t T;
    uint32_t use_compact;
  };
  const Case cases[] = {
      {250u, 19u, 1u},  // sparse union blocks + straddling pool boundary + tail T%16 != 0
      {12u, 19u, 0u},   // dense causal path
  };

  for (const auto& c : cases) {
    const uint32_t total_rows = c.pos0 + c.T;
    const auto q = rand_f32(static_cast<size_t>(c.T) * NQH * HD, 100u + c.pos0);
    const auto gate = rand_f32(static_cast<size_t>(c.T) * NQH * HD, 200u + c.pos0);
    const auto k_f32 = rand_f32(static_cast<size_t>(total_rows) * NKVH * HD, 300u + c.pos0);
    const auto v_f32 = rand_f32(static_cast<size_t>(total_rows) * NKVH * HD, 400u + c.pos0);

    std::vector<uint8_t> k_q8, v_q8;
    quantize_kv_q8g32(k_f32, total_rows, NKVH, HD, k_q8);
    quantize_kv_q8g32(v_f32, total_rows, NKVH, HD, v_q8);

    std::vector<uint16_t> k_fp16(k_f32.size()), v_fp16(v_f32.size());
    for (size_t i = 0; i < k_f32.size(); ++i) {
      k_fp16[i] = arcjet::cpu::fp32_to_fp16(k_f32[i]);
      v_fp16[i] = arcjet::cpu::fp32_to_fp16(v_f32[i]);
    }

    // Build realistic overlapping selected_blocks across consecutive tokens (~80% overlap)
    std::vector<uint32_t> sel_blocks(static_cast<size_t>(c.T) * MAX_BLOCKS, 0u);
    std::vector<uint32_t> sel_counts(c.T, 0u);
    std::mt19937 rng(500u + c.pos0);
    for (uint32_t t = 0; t < c.T; ++t) {
      const uint32_t n_pool = (c.pos0 + t + 1u) / KPOOL;
      const uint32_t cnt = std::min(n_pool, MAX_BLOCKS);
      sel_counts[t] = cnt;
      std::vector<uint32_t> chosen;
      // Shared base blocks + token-specific blocks
      for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t blk = (i < 12u) ? (i * 3u) : ((n_pool - 1u) - ((i - 12u) + (t % 3u)));
        blk = std::min(blk, n_pool - 1u);
        chosen.push_back(blk);
      }
      std::sort(chosen.begin(), chosen.end());
      chosen.erase(std::unique(chosen.begin(), chosen.end()), chosen.end());
      sel_counts[t] = static_cast<uint32_t>(chosen.size());
      for (size_t i = 0; i < chosen.size(); ++i) {
        sel_blocks[static_cast<size_t>(t) * MAX_BLOCKS + i] = chosen[i];
      }
    }

    // Reference: exact production scalar compact QSA (Q8g32 & FP16)
    std::vector<float> pre_ref_q8(static_cast<size_t>(c.T) * NQH * HD, 0.0f);
    std::vector<float> gat_ref_q8(static_cast<size_t>(c.T) * NQH * HD, 0.0f);
    cl_xmx::launch_nd(c.T * NKVH, 1u, 128u, 16u, [&] {
      qsa_flash_prefill_gqa_compact_q8g32_kernel(q.data(), gate.data(), k_q8.data(), v_q8.data(),
                                                 sel_blocks.data(), sel_counts.data(),
                                                 pre_ref_q8.data(), gat_ref_q8.data(), c.pos0, c.T,
                                                 NQH, NKVH, HD, KPOOL, MAX_BLOCKS, c.use_compact);
    });

    std::vector<float> pre_ref_fp16(static_cast<size_t>(c.T) * NQH * HD, 0.0f);
    std::vector<float> gat_ref_fp16(static_cast<size_t>(c.T) * NQH * HD, 0.0f);
    cl_xmx::launch_nd(c.T * NKVH, 1u, 128u, 16u, [&] {
      qsa_flash_prefill_gqa_compact_kernel(q.data(), gate.data(),
                                           reinterpret_cast<const half*>(k_fp16.data()),
                                           reinterpret_cast<const half*>(v_fp16.data()),
                                           sel_blocks.data(), sel_counts.data(),
                                           pre_ref_fp16.data(), gat_ref_fp16.data(), c.pos0, c.T,
                                           NQH, NKVH, HD, KPOOL, MAX_BLOCKS, c.use_compact);
    });

    // FSA Stage 1: build sorted deduplicated union blocks per 16-query tile
    const uint32_t n_qtiles = (c.T + 15u) / 16u;
    const uint32_t max_union = 16u * MAX_BLOCKS;
    std::vector<uint32_t> union_blocks(static_cast<size_t>(n_qtiles) * max_union, 0u);
    std::vector<uint16_t> union_qmask(static_cast<size_t>(n_qtiles) * max_union, 0u);
    std::vector<uint32_t> union_counts(n_qtiles, 0u);
    if (c.use_compact) {
      cl_xmx::launch_nd(n_qtiles, 1u, 16u, 16u, [&] {
        qsa_fsa_build_union_kernel(sel_blocks.data(), sel_counts.data(), union_blocks.data(),
                                   union_qmask.data(), union_counts.data(), c.pos0, c.T, KPOOL,
                                   MAX_BLOCKS, max_union);
      });
    }

    // FSA Stage 2: Q8g32 XMX & FP16 XMX (BM=8 zero-spill tiles consuming 16-tok union)
    const uint32_t n_qtiles8 = (c.T + 7u) / 8u;
    std::vector<float> pre_fsa_q8(static_cast<size_t>(c.T) * NQH * HD, -99.0f);
    std::vector<float> gat_fsa_q8(static_cast<size_t>(c.T) * NQH * HD, -99.0f);
    cl_xmx::launch_nd(n_qtiles8 * NKVH * 2u, 1u, 256u, 8u, [&] {
      qsa_fsa_prefill_gqa8_xmx_q8g32_kernel(q.data(), gate.data(), k_q8.data(), v_q8.data(),
                                            union_blocks.data(), union_qmask.data(),
                                            union_counts.data(), nullptr, 0u, pre_fsa_q8.data(),
                                            gat_fsa_q8.data(), c.pos0, c.T, NQH, NKVH, KPOOL,
                                            max_union, c.use_compact);
    });

    std::vector<float> pre_fsa_fp16(static_cast<size_t>(c.T) * NQH * HD, -99.0f);
    std::vector<float> gat_fsa_fp16(static_cast<size_t>(c.T) * NQH * HD, -99.0f);
    cl_xmx::launch_nd(n_qtiles8 * NKVH * 2u, 1u, 256u, 8u, [&] {
      qsa_fsa_prefill_gqa8_xmx_fp16_kernel(q.data(), gate.data(), k_fp16.data(), v_fp16.data(),
                                           union_blocks.data(), union_qmask.data(),
                                           union_counts.data(), nullptr, 0u, pre_fsa_fp16.data(),
                                           gat_fsa_fp16.data(), c.pos0, c.T, NQH, NKVH, KPOOL,
                                           max_union, c.use_compact);
    });

    float max_diff_q8 = 0.0f, max_diff_fp16 = 0.0f;
    for (size_t i = 0; i < gat_ref_q8.size(); ++i) {
      max_diff_q8 = std::fmax(max_diff_q8, std::fabs(gat_ref_q8[i] - gat_fsa_q8[i]));
      max_diff_fp16 = std::fmax(max_diff_fp16, std::fabs(gat_ref_fp16[i] - gat_fsa_fp16[i]));
    }
    ASSERT_TRUE(max_diff_q8 <= 1e-4f);
    ASSERT_TRUE(max_diff_fp16 <= 1e-4f);
  }
}

ARCJET_TEST(v14_lowslm_fp16_and_int8_xmx_indexer_and_hisa_recall) {
  constexpr uint32_t IQH = 4u, IHD = 128u, KPOOL = 4u, BUDGET = 256u;  // max_top_pools = 64
  const uint32_t pos0 = 4096u, T = 11u;
  const uint32_t seq_stride = pos0 + T;
  const uint32_t max_pools = seq_stride / KPOOL;  // 1026 pools -> 64 super-blocks
  const uint32_t pool_stride = max_pools + 1u;

  auto ikp_f32 = rand_f32(static_cast<size_t>(max_pools) * IHD, 1001u, -0.35f, 0.35f);
  // Inject 16 strong needle pools scattered across history so top-K recall is nontrivial
  for (uint32_t n = 0; n < 16u; ++n) {
    const uint32_t b = 13u + n * 59u;
    if (b < max_pools) {
      for (uint32_t d = 0; d < IHD; ++d) ikp_f32[static_cast<size_t>(b) * IHD + d] = 1.2f;
    }
  }
  std::vector<uint16_t> ikp_fp16(ikp_f32.size());
  for (size_t i = 0; i < ikp_f32.size(); ++i) {
    ikp_fp16[i] = arcjet::cpu::fp32_to_fp16(ikp_f32[i]);
  }
  auto iq = rand_f32(static_cast<size_t>(T) * IQH * IHD, 1002u, -0.1f, 0.5f);

  // Reference FP32 EU scores
  std::vector<float> scores_ref(static_cast<size_t>(T) * pool_stride, -999.0f);
  constexpr uint32_t kSplit = 512u;
  const uint32_t n_splits = (max_pools + kSplit - 1u) / kSplit;
  cl_xmx::launch_nd(n_splits * ((T + 7u) / 8u), 1u, 128u, 16u, [&] {
    qsa_indexer_scores_prefill_kernel(iq.data(), ikp_fp16.data(), scores_ref.data(), pos0, T, IHD,
                                      KPOOL, BUDGET, kSplit);
  });

  // 1. Low-SLM (<= 12 KiB) single-slice FP16 XMX Indexer
  std::vector<float> scores_lowslm(static_cast<size_t>(T) * pool_stride, -999.0f);
  cl_xmx::launch_nd(n_splits * ((T + 7u) / 8u), 1u, 64u, 8u, [&] {
    qsa_indexer_scores_xmx_lowslm_prefill_kernel(iq.data(), ikp_fp16.data(), nullptr, 0u,
                                                 scores_lowslm.data(), pos0, T, IHD, KPOOL, BUDGET,
                                                 kSplit);
  });
  float max_fp16_err = 0.0f;
  for (uint32_t t = 0; t < T; ++t) {
    const uint32_t np = (pos0 + t + 1u) / KPOOL;
    for (uint32_t b = 0; b < np; ++b) {
      max_fp16_err = std::fmax(max_fp16_err, std::fabs(scores_ref[t * pool_stride + b] -
                                                       scores_lowslm[t * pool_stride + b]));
    }
  }
  ASSERT_TRUE(max_fp16_err <= 2e-3f);

  // 2. Quantized INT8 idx_k_pool + INT8 dpas.8x8x32 XMX Indexer
  std::vector<int8_t> ikp_i8(static_cast<size_t>(max_pools) * IHD, 0);
  std::vector<uint16_t> ikp_i8_sc(max_pools, 0u);
  cl_xmx::launch_nd(max_pools, 1u, 16u, 16u, [&] {
    qsa_indexer_k_pool_i8_kernel(ikp_fp16.data(), nullptr, 0u,
                                 reinterpret_cast<char*>(ikp_i8.data()), ikp_i8_sc.data(), 0u,
                                 max_pools, IHD);
  });
  std::vector<float> scores_i8(static_cast<size_t>(T) * pool_stride, -999.0f);
  cl_xmx::launch_nd(n_splits * ((T + 7u) / 8u), 1u, 64u, 8u, [&] {
    qsa_indexer_scores_i8_xmx_prefill_kernel(iq.data(), reinterpret_cast<const char*>(ikp_i8.data()),
                                             ikp_i8_sc.data(), nullptr, 0u, scores_i8.data(), pos0,
                                             T, IHD, KPOOL, BUDGET, kSplit);
  });
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (uint32_t t = 0; t < T; ++t) {
    const uint32_t np = (pos0 + t + 1u) / KPOOL;
    for (uint32_t b = 0; b < np; ++b) {
      const double a = scores_ref[t * pool_stride + b];
      const double s = scores_i8[t * pool_stride + b];
      dot += a * s;
      na += a * a;
      nb += s * s;
    }
  }
  ASSERT_TRUE(dot / std::sqrt(na * nb) >= 0.999);

  // 3. HISA 64-tok super-block coarse-to-fine selector top-K recall test
  const uint32_t num_super = max_pools / 16u;
  std::vector<uint16_t> super_k(static_cast<size_t>(num_super) * IHD, 0u);
  std::vector<float> super_rmax(num_super, 0.0f);
  cl_xmx::launch_nd(num_super, 1u, 16u, 16u, [&] {
    qsa_hisa_build_superpool_kernel(ikp_fp16.data(), nullptr, 0u, super_k.data(), super_rmax.data(),
                                    0u, num_super, IHD);
  });
  const uint32_t coarse_budget = 24u;  // 24 / 64 super-blocks = 384 fine pools -> select top 64
  const uint32_t max_top = BUDGET / KPOOL;
  std::vector<uint32_t> coarse_sel(static_cast<size_t>(T) * coarse_budget, 0u);
  std::vector<uint32_t> coarse_cnt(T, 0u);
  cl_xmx::launch_nd(T, 1u, 64u, 16u, [&] {
    qsa_hisa_coarse_select_kernel(iq.data(), super_k.data(), super_rmax.data(), coarse_sel.data(),
                                  coarse_cnt.data(), pos0, T, IHD, KPOOL, coarse_budget);
  });
  std::vector<uint32_t> fine_blocks(static_cast<size_t>(T) * max_top, 0u);
  std::vector<uint32_t> fine_counts(T, 0u);
  cl_xmx::launch_nd(T, 1u, 64u, 16u, [&] {
    qsa_hisa_fine_select_compact_kernel(iq.data(), ikp_fp16.data(), nullptr, 0u, coarse_sel.data(),
                                        coarse_cnt.data(), fine_blocks.data(), fine_counts.data(),
                                        pos0, T, IHD, KPOOL, BUDGET, coarse_budget);
  });
  // Verify all 16 strong needle blocks are recalled with >= 95% needle recall and high top-64 overlap
  uint32_t needle_hits = 0u, needle_total = 0u;
  for (uint32_t t = 0; t < T; ++t) {
    ASSERT_EQ(fine_counts[t], max_top);
    std::unordered_set<uint32_t> got_set(
        fine_blocks.begin() + t * max_top, fine_blocks.begin() + t * max_top + fine_counts[t]);
    // Verify strictly sorted ascending
    for (uint32_t i = 1; i < fine_counts[t]; ++i) {
      ASSERT_TRUE(fine_blocks[t * max_top + i - 1] < fine_blocks[t * max_top + i]);
    }
    const uint32_t np = (pos0 + t + 1u) / KPOOL;
    for (uint32_t n = 0; n < 16u; ++n) {
      const uint32_t b = 13u + n * 59u;
      if (b < np) {
        needle_total++;
        if (got_set.count(b)) needle_hits++;
      }
    }
  }
  ASSERT_TRUE(needle_hits * 100u >= needle_total * 95u);
}

ARCJET_TEST(v14_m4_shared_kv_verify_gqa8_q8g32_parity) {
  constexpr uint32_t HD = 256u;
  auto run_case = [&](uint32_t NQH, uint32_t NKVH, uint32_t M, uint32_t use_mask, uint32_t pos0,
                      uint32_t num_splits, uint32_t seed_base) {
    const uint32_t total_rows = pos0 + M;
    const auto q = rand_f32(static_cast<size_t>(M) * NQH * HD, seed_base);
    const auto gate = rand_f32(static_cast<size_t>(M) * NQH * HD, seed_base + 100u);
    const auto k_f32 = rand_f32(static_cast<size_t>(total_rows) * NKVH * HD, seed_base + 200u);
    const auto v_f32 = rand_f32(static_cast<size_t>(total_rows) * NKVH * HD, seed_base + 300u);
    std::vector<uint8_t> k_q8, v_q8;
    quantize_kv_q8g32(k_f32, total_rows, NKVH, HD, k_q8);
    quantize_kv_q8g32(v_f32, total_rows, NKVH, HD, v_q8);

    // Mask: sparse visibility test (some blocks visible, some masked); nullptr when unmasked.
    std::vector<uint8_t> vmask(static_cast<size_t>(M) * total_rows, 0u);
    for (uint32_t t = 0; t < M; ++t) {
      for (uint32_t p = 0; p <= pos0 + t; ++p) {
        vmask[t * total_rows + p] = ((p % 12u) < 8u || p >= pos0) ? 1u : 0u;
      }
    }
    const uint8_t* mask_ptr = use_mask ? vmask.data() : nullptr;
    const size_t slices = static_cast<size_t>(M) * NQH * num_splits;

    // Reference: existing per-token qsa_flash_decode_gqa8_split_q8g32_kernel + reduce
    std::vector<float> ref_acc(slices * HD, 0.0f);
    std::vector<float2> ref_ml(slices, float2(0.0f, 0.0f));
    std::vector<float> ref_pre(static_cast<size_t>(M) * NQH * HD, 0.0f);
    std::vector<float> ref_gat(static_cast<size_t>(M) * NQH * HD, 0.0f);
    cl_xmx::launch_nd(M * NKVH * num_splits, 1u, 128u, 16u, [&] {
      qsa_flash_decode_gqa8_split_q8g32_kernel(q.data(), k_q8.data(), v_q8.data(), mask_ptr,
                                               ref_acc.data(), ref_ml.data(), pos0, M, NQH, NKVH,
                                               num_splits, use_mask);
    });
    cl_xmx::launch_nd(M * NQH * 2u, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(ref_acc.data(), ref_ml.data(), gate.data(),
                                          ref_pre.data(), ref_gat.data(), M, NQH, num_splits);
    });

    // Shared-KV M=2..5 verify kernel (launches ONLY NKVH * q_chunks * num_splits WGs!)
    std::vector<float> got_acc(slices * HD, 0.0f);
    std::vector<float2> got_ml(slices, float2(0.0f, 0.0f));
    std::vector<float> got_pre(static_cast<size_t>(M) * NQH * HD, -99.0f);
    std::vector<float> got_gat(static_cast<size_t>(M) * NQH * HD, -99.0f);
    cl_xmx::launch_nd(NKVH * num_splits, 1u, M * 64u, 8u, [&] {
      qsa_flash_verify_gqa8_split_q8g32_kernel(q.data(), k_q8.data(), v_q8.data(), mask_ptr,
                                               nullptr, 0u, got_acc.data(), got_ml.data(), pos0, M,
                                               NQH, NKVH, num_splits, use_mask);
    });
    cl_xmx::launch_nd(M * NQH * 2u, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(got_acc.data(), got_ml.data(), gate.data(),
                                          got_pre.data(), got_gat.data(), M, NQH, num_splits);
    });

    float max_diff = 0.0f;
    for (size_t i = 0; i < ref_gat.size(); ++i) {
      max_diff = std::fmax(max_diff, std::fabs(ref_gat[i] - got_gat[i]));
    }
    ASSERT_TRUE(max_diff <= 1e-5f);
  };

  // Unit shape (1 KV head) across all verify widths M=2..5, masked and unmasked.
  for (uint32_t M : {2u, 3u, 4u, 5u}) {
    for (uint32_t use_mask : {0u, 1u}) {
      run_case(8u, 1u, M, use_mask, 67u, 4u, 2000u + M + use_mask * 500u);
    }
  }
  // Production Qwen4 shape (16 Q / 2 KV heads, gqa_group=8), including a very short context
  // (pos0=0, splits > total_blocks -> sentinel/empty split path in the shared kernel).
  for (uint32_t M : {2u, 3u, 5u}) {
    for (uint32_t use_mask : {0u, 1u}) {
      for (uint32_t pos0 : {0u, 131u}) {
        const uint32_t splits = (M == 2u) ? 24u : ((M == 3u) ? 16u : 9u);
        run_case(16u, 2u, M, use_mask, pos0, splits,
                 4000u + M * 10u + use_mask * 3u + (pos0 != 0u ? 1u : 0u));
      }
    }
  }
}

ARCJET_TEST(v14_t03_i8_indexer_fixed_grid_and_incremental_pool) {
  constexpr uint32_t IQH = 4u, IHD = 128u, KPOOL = 4u, BUDGET = 256u;  // max_top_pools = 64
  const uint32_t pos0 = 4096u;
  constexpr uint32_t kMaxT = 33u;  // narrow verify M<=5 plus wide copy-block widths up to 33
  const uint32_t max_pools = (pos0 + kMaxT) / KPOOL;  // 1032 pools

  auto ikp_f32 = rand_f32(static_cast<size_t>(max_pools) * IHD, 3001u, -0.35f, 0.35f);
  for (uint32_t n = 0; n < 16u; ++n) {
    const uint32_t b = 13u + n * 59u;
    if (b < max_pools) {
      for (uint32_t d = 0; d < IHD; ++d) ikp_f32[static_cast<size_t>(b) * IHD + d] = 1.2f;
    }
  }
  std::vector<uint16_t> ikp_fp16(ikp_f32.size());
  for (size_t i = 0; i < ikp_f32.size(); ++i) {
    ikp_fp16[i] = arcjet::cpu::fp32_to_fp16(ikp_f32[i]);
  }

  // 1. Incremental INT8 pool builder: single-pool/range launches with fixed-grid slack groups
  //    (idx >= num_pools early-returns) must match the bulk conversion bit-exactly.
  std::vector<int8_t> ikp_i8_bulk(static_cast<size_t>(max_pools) * IHD, 0);
  std::vector<uint16_t> ikp_i8_sc_bulk(max_pools, 0u);
  cl_xmx::launch_nd(max_pools, 1u, 16u, 16u, [&] {
    qsa_indexer_k_pool_i8_kernel(ikp_fp16.data(), nullptr, 0u,
                                 reinterpret_cast<char*>(ikp_i8_bulk.data()),
                                 ikp_i8_sc_bulk.data(), 0u, max_pools, IHD);
  });
  std::vector<int8_t> ikp_i8_inc(static_cast<size_t>(max_pools) * IHD, 0x5A);
  std::vector<uint16_t> ikp_i8_sc_inc(max_pools, 0xDEADu);
  auto pool_matches_bulk = [&](uint32_t p) -> bool {
    if (ikp_i8_sc_inc[p] != ikp_i8_sc_bulk[p]) return false;
    return std::memcmp(&ikp_i8_inc[static_cast<size_t>(p) * IHD],
                       &ikp_i8_bulk[static_cast<size_t>(p) * IHD], IHD) == 0;
  };
  auto pool_untouched = [&](uint32_t p) -> bool {
    if (ikp_i8_sc_inc[p] != 0xDEADu) return false;
    for (uint32_t d = 0; d < IHD; ++d) {
      if (static_cast<uint8_t>(ikp_i8_inc[static_cast<size_t>(p) * IHD + d]) != 0x5Au) {
        return false;
      }
    }
    return true;
  };
  // num_pools = 0 with slack grid: full no-op.
  cl_xmx::launch_nd(2u, 1u, 16u, 16u, [&] {
    qsa_indexer_k_pool_i8_kernel(ikp_fp16.data(), nullptr, 0u,
                                 reinterpret_cast<char*>(ikp_i8_inc.data()),
                                 ikp_i8_sc_inc.data(), 0u, 0u, IHD);
  });
  ASSERT_TRUE(pool_untouched(0u));
  ASSERT_TRUE(pool_untouched(1u));
  // Single completed pool with slack grid (verify graph shape: grid = (M/kpool)+1 = 2).
  cl_xmx::launch_nd(2u, 1u, 16u, 16u, [&] {
    qsa_indexer_k_pool_i8_kernel(ikp_fp16.data(), nullptr, 0u,
                                 reinterpret_cast<char*>(ikp_i8_inc.data()),
                                 ikp_i8_sc_inc.data(), 500u, 1u, IHD);
  });
  ASSERT_TRUE(pool_matches_bulk(500u));
  ASSERT_TRUE(pool_untouched(501u));
  ASSERT_TRUE(pool_untouched(0u));
  // Draft/upkeep graph shape: grid 1, one pool at a time.
  cl_xmx::launch_nd(1u, 1u, 16u, 16u, [&] {
    qsa_indexer_k_pool_i8_kernel(ikp_fp16.data(), nullptr, 0u,
                                 reinterpret_cast<char*>(ikp_i8_inc.data()),
                                 ikp_i8_sc_inc.data(), 0u, 1u, IHD);
  });
  ASSERT_TRUE(pool_matches_bulk(0u));
  ASSERT_TRUE(pool_untouched(1u));
  // Tail range [1023, 1025) with one slack group (n>1 upkeep graph shape: grid (n/kpool)+1 = 3).
  cl_xmx::launch_nd(3u, 1u, 16u, 16u, [&] {
    qsa_indexer_k_pool_i8_kernel(ikp_fp16.data(), nullptr, 0u,
                                 reinterpret_cast<char*>(ikp_i8_inc.data()),
                                 ikp_i8_sc_inc.data(), 1023u, 2u, IHD);
  });
  ASSERT_TRUE(pool_matches_bulk(1023u));
  ASSERT_TRUE(pool_matches_bulk(1024u));
  ASSERT_TRUE(pool_untouched(1022u));

  // 2. Fixed-grid query-tiled INT8 XMX score kernel (MTP verify narrow M<=5, wide M<=33 and draft
  //    T=1) must be bit-exact against the kSplit=512 partition and cosine >= 0.999 vs FP32 ref.
  auto i8_align16 = [](uint32_t v) noexcept { return (v + 15u) & ~15u; };
  for (uint32_t T : {1u, 2u, 3u, 4u, 5u, 9u, 17u, 25u, 33u}) {
    const uint32_t seq_stride = pos0 + T;
    const uint32_t stride = (seq_stride / KPOOL) + 1u;
    const auto iq = rand_f32(static_cast<size_t>(T) * IQH * IHD, 3100u + T, -0.1f, 0.5f);
    const uint32_t max_pools_t = seq_stride / KPOOL;
    const uint32_t n_qtiles = (T + 7u) / 8u;
    const uint32_t n_splits_ref = (max_pools_t + 511u) / 512u;

    std::vector<float> scores_ref(static_cast<size_t>(T) * stride, -999.0f);
    cl_xmx::launch_nd(n_splits_ref * n_qtiles, 1u, 128u, 16u, [&] {
      qsa_indexer_scores_prefill_kernel(iq.data(), ikp_fp16.data(), scores_ref.data(), pos0, T,
                                        IHD, KPOOL, BUDGET, 512u);
    });
    std::vector<float> scores_part(static_cast<size_t>(T) * stride, -999.0f);
    cl_xmx::launch_nd(n_splits_ref * n_qtiles, 1u, 64u, 8u, [&] {
      qsa_indexer_scores_i8_xmx_prefill_kernel(
          iq.data(), reinterpret_cast<const char*>(ikp_i8_bulk.data()), ikp_i8_sc_bulk.data(),
          nullptr, 0u, scores_part.data(), pos0, T, IHD, KPOOL, BUDGET, 512u);
    });

    const uint32_t splits = std::max(1u, 32u / std::max(1u, n_qtiles));
    const uint32_t score_wgs = std::max(1u, n_qtiles) * splits;
    if (T <= 5u) ASSERT_EQ(score_wgs, 32u);
    const uint32_t per = (max_pools_t + splits - 1u) / splits;
    const uint32_t blocks_per_split = i8_align16(std::max(16u, per));
    std::vector<float> scores_fixed(static_cast<size_t>(T) * stride, -999.0f);
    cl_xmx::launch_nd(score_wgs, 1u, 64u, 8u, [&] {
      qsa_indexer_scores_i8_xmx_prefill_kernel(
          iq.data(), reinterpret_cast<const char*>(ikp_i8_bulk.data()), ikp_i8_sc_bulk.data(),
          nullptr, 0u, scores_fixed.data(), pos0, T, IHD, KPOOL, BUDGET, blocks_per_split);
    });

    // Bit-exact: blocks_per_split is a multiple of 16, so 16-pool tiles match the kSplit=512 grid.
    ASSERT_TRUE(scores_fixed.size() == scores_part.size());
    for (size_t i = 0; i < scores_fixed.size(); ++i) {
      ASSERT_TRUE(scores_fixed[i] == scores_part[i]);
    }

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t t = 0; t < T; ++t) {
      const uint32_t np = (pos0 + t + 1u) / KPOOL;
      for (uint32_t b = 0; b < np; ++b) {
        const double a = scores_ref[t * stride + b];
        const double s = scores_fixed[t * stride + b];
        dot += a * s;
        na += a * a;
        nb += s * s;
      }
    }
    ASSERT_TRUE(dot / std::sqrt(na * nb) >= 0.999);
  }
}

ARCJET_TEST(v15_shared_verify_masked_fast_skip_long_ctx_parity) {
  constexpr uint32_t HD = 256u, NQH = 16u, NKVH = 2u;
  struct Case {
    uint32_t pos0;
    uint32_t M;
    uint32_t splits;
    bool all_zero;
  };
  const Case cases[] = {
      {4200u, 2u, 32u, false},  // >1024 blocks, unaligned row stride -> byte mask fallback
      {4202u, 2u, 32u, false},  // >1024 blocks, 4B-aligned stride -> u32 block/stripe fast skip
      {1u, 2u, 8u, false},      // empty active splits -> (-FLT_MAX, 0) sentinels
      {131u, 2u, 8u, true},     // all-zero rows -> sentinel-only output, reduce skips
  };
  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const Case& c = cases[ci];
    const uint32_t total_rows = c.pos0 + c.M;
    const auto q = rand_f32(static_cast<size_t>(c.M) * NQH * HD, 9000u + ci * 31u);
    const auto gate = rand_f32(static_cast<size_t>(c.M) * NQH * HD, 9100u + ci * 31u);
    const auto k_f32 = rand_f32(static_cast<size_t>(total_rows) * NKVH * HD, 9200u + ci * 31u);
    const auto v_f32 = rand_f32(static_cast<size_t>(total_rows) * NKVH * HD, 9300u + ci * 31u);
    std::vector<uint8_t> k_q8, v_q8;
    quantize_kv_q8g32(k_f32, total_rows, NKVH, HD, k_q8);
    quantize_kv_q8g32(v_f32, total_rows, NKVH, HD, v_q8);

    // Sparse visibility with spread blocks + last partial boundary block (all-zero when asked).
    std::vector<uint8_t> vmask(static_cast<size_t>(c.M) * total_rows, 0u);
    if (!c.all_zero) {
      const uint32_t blocks[] = {0u, 9u, 17u, 300u, 700u, 1040u};
      for (uint32_t t = 0u; t < c.M; ++t) {
        const uint32_t row_vis = c.pos0 + t + 1u;
        for (uint32_t b : blocks) {
          for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t p = b * 4u + r;
            if (p < row_vis) vmask[static_cast<size_t>(t) * total_rows + p] = 1u;
          }
        }
        const uint32_t last_b = (row_vis - 1u) >> 2;
        for (uint32_t r = 0u; r < 4u; ++r) {
          const uint32_t last_p = last_b * 4u + r;
          if (last_p < row_vis) vmask[static_cast<size_t>(t) * total_rows + last_p] = 1u;
        }
      }
    }

    // Reference: per-row Q8g32 split kernel + reduce.
    const size_t slices = static_cast<size_t>(c.M) * NQH * c.splits;
    std::vector<float> ref_acc(slices * HD, 0.0f);
    std::vector<float2> ref_ml(slices, float2(0.0f, 0.0f));
    std::vector<float> ref_pre(static_cast<size_t>(c.M) * NQH * HD, 0.0f);
    std::vector<float> ref_gat(static_cast<size_t>(c.M) * NQH * HD, 0.0f);
    cl_xmx::launch_nd(c.M * NKVH * c.splits, 1u, 128u, 16u, [&] {
      qsa_flash_decode_gqa8_split_q8g32_kernel(q.data(), k_q8.data(), v_q8.data(), vmask.data(),
                                               ref_acc.data(), ref_ml.data(), c.pos0, c.M, NQH,
                                               NKVH, c.splits, 1u);
    });
    cl_xmx::launch_nd(c.M * NQH * 2u, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(ref_acc.data(), ref_ml.data(), gate.data(),
                                          ref_pre.data(), ref_gat.data(), c.M, NQH, c.splits);
    });

    // Shared-KV verify kernel with 2 slack splits on the grid (extra WGs must early-return and
    // never write); NaN-filled scratch proves empty splits' split_acc is never consumed.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> got_acc(slices * HD, nan);
    std::vector<float2> got_ml(slices, float2(nan, nan));
    std::vector<float> got_pre(static_cast<size_t>(c.M) * NQH * HD, -99.0f);
    std::vector<float> got_gat(static_cast<size_t>(c.M) * NQH * HD, -99.0f);
    cl_xmx::launch_nd(NKVH * (c.splits + 2u), 1u, c.M * 64u, 8u, [&] {
      qsa_flash_verify_gqa8_split_q8g32_kernel(q.data(), k_q8.data(), v_q8.data(), vmask.data(),
                                               nullptr, 0u, got_acc.data(), got_ml.data(), c.pos0,
                                               c.M, NQH, NKVH, c.splits, 1u);
    });
    cl_xmx::launch_nd(c.M * NQH * 2u, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(got_acc.data(), got_ml.data(), gate.data(),
                                          got_pre.data(), got_gat.data(), c.M, NQH, c.splits);
    });

    float max_pre_diff = 0.0f, max_gat_diff = 0.0f;
    for (size_t i = 0; i < got_gat.size(); ++i) {
      ASSERT_TRUE(std::isfinite(got_pre[i]) && std::isfinite(got_gat[i]));
      max_pre_diff = std::fmax(max_pre_diff, std::fabs(ref_pre[i] - got_pre[i]));
      max_gat_diff = std::fmax(max_gat_diff, std::fabs(ref_gat[i] - got_gat[i]));
    }
    ASSERT_TRUE(max_pre_diff <= 1e-5f);
    ASSERT_TRUE(max_gat_diff <= 1e-5f);

    if (c.pos0 == 1u) {
      // total_blocks = 1 with 8 splits: only split 7 owns block 0; splits 0..6 are empty sentinels.
      ASSERT_EQ(c.splits, 8u);
      for (uint32_t t = 0u; t < c.M; ++t) {
        for (uint32_t h = 0u; h < NQH; ++h) {
          for (uint32_t s = 0u; s < c.splits; ++s) {
            const float2 ml =
                got_ml[(static_cast<size_t>(t) * NQH + h) * c.splits + s];
            if (s == c.splits - 1u) {
              ASSERT_TRUE(ml.y > 0.0f);
            } else {
              ASSERT_TRUE(ml.x == -3.402823466e+38f && ml.y == 0.0f);
            }
          }
        }
      }
    }
    if (c.all_zero) {
      for (size_t i = 0; i < got_gat.size(); ++i) {
        ASSERT_TRUE(ref_pre[i] == 0.0f && ref_gat[i] == 0.0f);
        ASSERT_TRUE(got_pre[i] == 0.0f && got_gat[i] == 0.0f);
      }
    }
  }
}

ARCJET_TEST(v15_decode_split_mutable_replay_at_patched_pos0) {
  constexpr uint32_t HD = 256u, NQH = 16u, NKVH = 2u, MAXS = 32u, MAX_ROW = 8192u;
  struct Step {
    uint32_t pos0;
    uint32_t splits;
  };
  // Adaptive splits at these pos0 values: 4, 8, 20, 32.
  const Step steps[] = {
      {0u, 4u}, {1024u, 8u}, {4096u, 20u}, {8191u, 32u},
  };
  const auto q = rand_f32(static_cast<size_t>(NQH) * HD, 9800u);
  const auto gate = rand_f32(static_cast<size_t>(NQH) * HD, 9900u);
  const auto k_f32 = rand_f32(static_cast<size_t>(MAX_ROW) * NKVH * HD, 9910u);
  const auto v_f32 = rand_f32(static_cast<size_t>(MAX_ROW) * NKVH * HD, 9920u);
  std::vector<uint8_t> k_q8, v_q8;
  quantize_kv_q8g32(k_f32, MAX_ROW, NKVH, HD, k_q8);
  quantize_kv_q8g32(v_f32, MAX_ROW, NKVH, HD, v_q8);

  // Fixed max-split scratch layout: split_ml starts at NQH * MAXS * 256; inside split_ml the
  // kernel/reduce index compactly with the runtime num_splits (h * num_splits + split_id).
  const size_t acc_floats = static_cast<size_t>(NQH) * MAXS * HD;
  std::vector<float> scratch(acc_floats + static_cast<size_t>(NQH) * MAXS * 2u);
  float* split_acc = scratch.data();
  float2* split_ml = reinterpret_cast<float2*>(scratch.data() + acc_floats);
  const float nan = std::numeric_limits<float>::quiet_NaN();

  for (const Step& st : steps) {
    // Sparse visible mask (spread blocks + boundary partial block) keeps the test fast while
    // exercising empty active splits and the long-context striped path at 8191.
    const uint32_t row_vis = st.pos0 + 1u;
    std::vector<uint8_t> vmask(row_vis, 0u);
    const uint32_t blocks[] = {0u, 9u, 300u, 1023u};
    for (uint32_t b : blocks) {
      for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t p = b * 4u + r;
        if (p < row_vis) vmask[p] = 1u;
      }
    }
    const uint32_t last_b = (row_vis - 1u) >> 2;
    for (uint32_t r = 0u; r < 4u; ++r) {
      const uint32_t last_p = last_b * 4u + r;
      if (last_p < row_vis) vmask[last_p] = 1u;
    }

    // Stale scratch from a longer-split step: everything NaN before every replay.
    std::fill(scratch.begin(), scratch.end(), nan);

    std::vector<float> ref_acc(static_cast<size_t>(NQH) * st.splits * HD, 0.0f);
    std::vector<float2> ref_ml(static_cast<size_t>(NQH) * st.splits, float2(0.0f, 0.0f));
    std::vector<float> ref_pre(static_cast<size_t>(NQH) * HD, 0.0f);
    std::vector<float> ref_gat(static_cast<size_t>(NQH) * HD, 0.0f);
    cl_xmx::launch_nd(NKVH * st.splits, 1u, 128u, 16u, [&] {
      qsa_flash_decode_gqa8_split_q8g32_kernel(q.data(), k_q8.data(), v_q8.data(), vmask.data(),
                                               ref_acc.data(), ref_ml.data(), st.pos0, 1u, NQH,
                                               NKVH, st.splits, 1u);
    });
    cl_xmx::launch_nd(NQH * 2u, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(ref_acc.data(), ref_ml.data(), gate.data(),
                                          ref_pre.data(), ref_gat.data(), 1u, NQH, st.splits);
    });

    // Mutable graph replay shape: fixed max-32 grid, mutable num_splits + fixed split_ml base.
    cl_xmx::launch_nd(NKVH * MAXS, 1u, 128u, 16u, [&] {
      qsa_flash_decode_gqa8_split_q8g32_kernel(q.data(), k_q8.data(), v_q8.data(), vmask.data(),
                                               split_acc, split_ml, st.pos0, 1u, NQH, NKVH,
                                               st.splits, 1u);
    });
    std::vector<float> got_pre(static_cast<size_t>(NQH) * HD, -99.0f);
    std::vector<float> got_gat(static_cast<size_t>(NQH) * HD, -99.0f);
    cl_xmx::launch_nd(NQH * 2u, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(split_acc, split_ml, gate.data(), got_pre.data(),
                                          got_gat.data(), 1u, NQH, st.splits);
    });

    for (size_t i = 0; i < got_gat.size(); ++i) {
      ASSERT_TRUE(std::isfinite(got_pre[i]) && std::isfinite(got_gat[i]));
      ASSERT_TRUE(std::fabs(ref_pre[i] - got_pre[i]) <= 1e-5f);
      ASSERT_TRUE(std::fabs(ref_gat[i] - got_gat[i]) <= 1e-5f);
    }
    // Active slices were all written (real or sentinel); slack slices never overwrite stale NaN.
    for (size_t i = 0; i < static_cast<size_t>(NQH) * st.splits; ++i) {
      const float2 ml = split_ml[i];
      ASSERT_TRUE(!(ml.x != ml.x) && !(ml.y != ml.y));
    }
    for (size_t i = static_cast<size_t>(NQH) * st.splits;
         i < static_cast<size_t>(NQH) * MAXS; ++i) {
      const float2 ml = split_ml[i];
      ASSERT_TRUE(ml.x != ml.x && ml.y != ml.y);
    }
    for (size_t i = static_cast<size_t>(NQH) * st.splits * HD; i < acc_floats; ++i) {
      ASSERT_TRUE(scratch[i] != scratch[i]);
    }
    if (st.pos0 == 0u) {
      // total_blocks = 1: split 3 owns block 0; splits 0..2 write the (-FLT_MAX, 0) sentinel.
      ASSERT_EQ(st.splits, 4u);
      for (uint32_t h = 0u; h < NQH; ++h) {
        for (uint32_t s = 0u; s < 3u; ++s) {
          const float2 ml = split_ml[static_cast<size_t>(h) * st.splits + s];
          ASSERT_TRUE(ml.x == -3.402823466e+38f && ml.y == 0.0f);
        }
        const float2 last = split_ml[static_cast<size_t>(h) * st.splits + 3u];
        ASSERT_TRUE(last.y > 0.0f);
      }
    }
  }
}

ARCJET_TEST(v15_i8_decode_t1_indexer_scores_and_selection_parity) {
  constexpr uint32_t IQH = 4u, IHD = 128u, KPOOL = 4u, BUDGET = 256u;
  const uint32_t pos0 = 4095u, T = 1u;
  const uint32_t max_pools = (pos0 + T) / KPOOL;          // 1024
  const uint32_t pool_stride = (pos0 + T) / KPOOL + 1u;   // 1025

  auto ikp_f32 = rand_f32(static_cast<size_t>(max_pools) * IHD, 15001u, -0.35f, 0.35f);
  for (uint32_t n = 0; n < 16u; ++n) {
    const uint32_t b = 13u + n * 59u;
    if (b < max_pools) {
      for (uint32_t d = 0u; d < IHD; ++d) ikp_f32[static_cast<size_t>(b) * IHD + d] = 1.2f;
    }
  }
  std::vector<uint16_t> ikp_fp16(ikp_f32.size());
  for (size_t i = 0; i < ikp_f32.size(); ++i) {
    ikp_fp16[i] = arcjet::cpu::fp32_to_fp16(ikp_f32[i]);
  }
  const auto iq = rand_f32(static_cast<size_t>(T) * IQH * IHD, 15002u, -0.1f, 0.5f);

  std::vector<int8_t> ikp_i8(static_cast<size_t>(max_pools) * IHD, 0);
  std::vector<uint16_t> ikp_i8_sc(max_pools, 0u);
  cl_xmx::launch_nd(max_pools, 1u, 16u, 16u, [&] {
    qsa_indexer_k_pool_i8_kernel(ikp_fp16.data(), nullptr, 0u,
                                 reinterpret_cast<char*>(ikp_i8.data()), ikp_i8_sc.data(), 0u,
                                 max_pools, IHD);
  });

  // Decode T=1 fp16 indexer path (32 WGs, fixed grid in decode_graph).
  std::vector<float> scores_fp16(static_cast<size_t>(T) * pool_stride, -999.0f);
  cl_xmx::launch_nd(32u, 1u, 64u, 16u, [&] {
    qsa_indexer_scores_kernel(iq.data(), ikp_fp16.data(), scores_fp16.data(), pos0, T, IQH, IHD,
                              KPOOL, BUDGET);
  });
  // Decode T=1 INT8 XMX indexer path (T=1 -> 1 query tile x 32 splits = 32 WGs).
  const uint32_t blocks_per_split = 32u;  // align16(max(16, ceil(1024 / 32)))
  std::vector<float> scores_i8(static_cast<size_t>(T) * pool_stride, -999.0f);
  cl_xmx::launch_nd(32u, 1u, 64u, 8u, [&] {
    qsa_indexer_scores_i8_xmx_prefill_kernel(
        iq.data(), reinterpret_cast<const char*>(ikp_i8.data()), ikp_i8_sc.data(), nullptr, 0u,
        scores_i8.data(), pos0, T, IHD, KPOOL, BUDGET, blocks_per_split);
  });

  double dot = 0.0, na = 0.0, nb = 0.0;
  for (uint32_t b = 0u; b < max_pools; ++b) {
    const double a = scores_fp16[b];
    const double s = scores_i8[b];
    ASSERT_TRUE(std::isfinite(scores_fp16[b]) && std::isfinite(scores_i8[b]));
    dot += a * s;
    na += a * a;
    nb += s * s;
  }
  ASSERT_TRUE(dot / std::sqrt(na * nb) >= 0.999);

  // Selection parity: both score arrays produce nearly identical visible masks.
  const uint32_t seq_stride = pos0 + T;  // 4096
  std::vector<uint8_t> mask_fp16(seq_stride, 0u), mask_i8(seq_stride, 0u);
  cl_xmx::launch_nd(1u, 1u, 256u, 16u, [&] {
    qsa_indexer_select_from_scores_kernel(scores_fp16.data(), mask_fp16.data(), pos0, T, KPOOL,
                                          BUDGET);
  });
  cl_xmx::launch_nd(1u, 1u, 256u, 16u, [&] {
    qsa_indexer_select_from_scores_kernel(scores_i8.data(), mask_i8.data(), pos0, T, KPOOL,
                                          BUDGET);
  });
  uint32_t both = 0u, only_fp16 = 0u, only_i8 = 0u;
  for (uint32_t p = 0u; p < seq_stride; ++p) {
    if (mask_fp16[p] && mask_i8[p]) {
      ++both;
    } else if (mask_fp16[p]) {
      ++only_fp16;
    } else if (mask_i8[p]) {
      ++only_i8;
    }
  }
  ASSERT_TRUE(both > 0u);
  ASSERT_TRUE(only_fp16 * 100u <= both * 20u);
  ASSERT_TRUE(only_i8 * 100u <= both * 20u);
}

namespace {

float dequant_q8g32_elem(const uint8_t* head_row, uint32_t head_dim, uint32_t d) {
  const uint32_t g = d >> 5;
  const uint16_t* sm = reinterpret_cast<const uint16_t*>(head_row + head_dim);
  const float sc = cl_xmx_detail::f16_to_f32_exact(sm[g * 2u + 0u]);
  const float mn = cl_xmx_detail::f16_to_f32_exact(sm[g * 2u + 1u]);
  return sc * static_cast<float>(head_row[d]) + mn;
}

struct SplitOut {
  std::vector<float> pre;
  std::vector<float> gat;
};

SplitOut run_split_q8g32(bool legacy, uint32_t NQH, uint32_t NKVH, uint32_t M, uint32_t pos0,
                         uint32_t splits, uint32_t use_mask, const std::vector<float>& q,
                         const std::vector<float>& gate, const std::vector<uint8_t>& k_q8,
                         const std::vector<uint8_t>& v_q8, const uint8_t* mask_ptr) {
  constexpr uint32_t HD = 256u;
  const size_t slices = static_cast<size_t>(M) * NQH * splits;
  SplitOut out;
  out.pre.assign(static_cast<size_t>(M) * NQH * HD, 0.0f);
  out.gat.assign(static_cast<size_t>(M) * NQH * HD, 0.0f);
  std::vector<float> acc(slices * HD, 0.0f);
  std::vector<float2> ml(slices, float2(0.0f, 0.0f));
  if (legacy) {
    cl_xmx::launch_nd(M * NKVH * splits, 1u, 128u, 16u, [&] {
      qsa_flash_decode_gqa8_split_q8g32_legacy_kernel(
          q.data(), k_q8.data(), v_q8.data(), mask_ptr, acc.data(), ml.data(), pos0, M, NQH,
          NKVH, splits, use_mask);
    });
  } else {
    cl_xmx::launch_nd(M * NKVH * splits, 1u, 128u, 16u, [&] {
      qsa_flash_decode_gqa8_split_q8g32_kernel(
          q.data(), k_q8.data(), v_q8.data(), mask_ptr, acc.data(), ml.data(), pos0, M, NQH,
          NKVH, splits, use_mask);
    });
  }
  cl_xmx::launch_nd(M * NQH * 2u, 1u, 64u, 16u, [&] {
    qsa_flash_decode_gqa8_reduce_kernel(acc.data(), ml.data(), gate.data(), out.pre.data(),
                                        out.gat.data(), M, NQH, splits);
  });
  return out;
}

// FP64 CPU oracle over the same causal/mask semantics and dequantized Q8G32 KV rows.
void cpu_ref_q8g32_attention(uint32_t NQH, uint32_t NKVH, uint32_t M, uint32_t pos0,
                             uint32_t use_mask, const std::vector<float>& q,
                             const std::vector<float>& gate, const std::vector<uint8_t>& k_q8,
                             const std::vector<uint8_t>& v_q8, const std::vector<uint8_t>& mask,
                             std::vector<float>* pre_out, std::vector<float>* gat_out) {
  constexpr uint32_t HD = 256u;
  const uint32_t seq_stride = pos0 + M;
  const uint32_t gqa = NQH / NKVH;
  const uint32_t head_bytes = HD + (HD >> 5) * 4u;
  const double q_scale = 0.0625 * 1.4426950408889634;
  pre_out->assign(static_cast<size_t>(M) * NQH * HD, 0.0f);
  gat_out->assign(static_cast<size_t>(M) * NQH * HD, 0.0f);
  for (uint32_t t = 0u; t < M; ++t) {
    const uint32_t visible = pos0 + t + 1u;
    for (uint32_t h = 0u; h < NQH; ++h) {
      const uint32_t h_kv = h / gqa;
      const float* qrow = q.data() + (static_cast<size_t>(t) * NQH + h) * HD;
      const uint8_t* mask_row = mask.data() + static_cast<size_t>(t) * seq_stride;
      std::vector<double> scores;
      std::vector<uint32_t> pos_list;
      double mmax = -1e300;
      for (uint32_t p = 0u; p < visible; ++p) {
        if (use_mask && mask_row[p] == 0u) continue;
        const uint8_t* kh =
            k_q8.data() + (static_cast<size_t>(p) * NKVH + h_kv) * head_bytes;
        double sc = 0.0;
        for (uint32_t d = 0u; d < HD; ++d) {
          sc += static_cast<double>(qrow[d]) * q_scale *
                static_cast<double>(dequant_q8g32_elem(kh, HD, d));
        }
        scores.push_back(sc);
        pos_list.push_back(p);
        if (sc > mmax) mmax = sc;
      }
      double denom = 0.0;
      std::vector<double> w(scores.size(), 0.0);
      for (size_t i = 0; i < scores.size(); ++i) {
        w[i] = std::exp2(scores[i] - mmax);
        denom += w[i];
      }
      std::vector<double> acc(HD, 0.0);
      for (size_t i = 0; i < pos_list.size(); ++i) {
        const uint8_t* vh =
            v_q8.data() + (static_cast<size_t>(pos_list[i]) * NKVH + h_kv) * head_bytes;
        for (uint32_t d = 0u; d < HD; ++d) {
          acc[d] += w[i] * static_cast<double>(dequant_q8g32_elem(vh, HD, d));
        }
      }
      const size_t off = (static_cast<size_t>(t) * NQH + h) * HD;
      for (uint32_t d = 0u; d < HD; ++d) {
        const double pv = (denom > 0.0) ? (acc[d] / denom) : 0.0;
        const double gv = static_cast<double>(gate[off + d]);
        (*pre_out)[off + d] = static_cast<float>(pv);
        (*gat_out)[off + d] = static_cast<float>(pv / (1.0 + std::exp(-gv)));
      }
    }
  }
}

}  // namespace

// v15 Ticket 21: dense short-context pruned verify shape (M=2/4/5, pos0=37, production
// choose_qsa_splits = ceil(64/(M*NKVH)) so M=2 has empty splits) on the dequant-once-to-SMEM
// q8g32 split kernel vs the legacy kernel and an FP64 CPU oracle. Exercises the 4-token blocked
// softmax (m4 == 0x01010101), partial last blocks (cnt 1..3 scalar path) and empty-split
// sentinels.
ARCJET_TEST(v21_q8g32_split_dequant_smem_short_ctx_pruned_parity) {
  constexpr uint32_t HD = 256u, NQH = 16u, NKVH = 2u;
  struct Case {
    uint32_t M;
    uint32_t pos0;
  };
  const Case cases[] = {{2u, 37u}, {4u, 37u}, {5u, 37u}};
  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const Case c = cases[ci];
    const uint32_t total_rows = c.pos0 + c.M;
    const uint32_t base_wgs = c.M * NKVH;
    const uint32_t splits = (64u + base_wgs - 1u) / base_wgs;  // matches choose_qsa_splits
    const auto q = rand_f32(static_cast<size_t>(c.M) * NQH * HD, 21000u + ci * 17u);
    const auto gate = rand_f32(static_cast<size_t>(c.M) * NQH * HD, 21100u + ci * 17u);
    const auto k_f32 = rand_f32(static_cast<size_t>(total_rows) * NKVH * HD, 21200u + ci * 17u);
    const auto v_f32 = rand_f32(static_cast<size_t>(total_rows) * NKVH * HD, 21300u + ci * 17u);
    std::vector<uint8_t> k_q8, v_q8;
    quantize_kv_q8g32(k_f32, total_rows, NKVH, HD, k_q8);
    quantize_kv_q8g32(v_f32, total_rows, NKVH, HD, v_q8);
    std::vector<uint8_t> vmask(static_cast<size_t>(c.M) * total_rows, 0u);
    for (uint32_t t = 0u; t < c.M; ++t) {
      for (uint32_t p = 0u; p <= c.pos0 + t; ++p) vmask[t * total_rows + p] = 1u;
    }
    for (uint32_t use_mask : {1u, 0u}) {
      const uint8_t* mp = use_mask ? vmask.data() : nullptr;
      const SplitOut ref = run_split_q8g32(true, NQH, NKVH, c.M, c.pos0, splits, use_mask, q, gate,
                                            k_q8, v_q8, mp);
      const SplitOut got = run_split_q8g32(false, NQH, NKVH, c.M, c.pos0, splits, use_mask, q, gate,
                                            k_q8, v_q8, mp);
      std::vector<float> cpu_pre, cpu_gat;
      cpu_ref_q8g32_attention(NQH, NKVH, c.M, c.pos0, use_mask, q, gate, k_q8, v_q8, vmask,
                              &cpu_pre, &cpu_gat);
      float max_legacy = 0.0f, max_cpu_new = 0.0f, max_cpu_old = 0.0f;
      for (size_t i = 0; i < got.gat.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got.pre[i]) && std::isfinite(got.gat[i]));
        max_legacy = std::fmax(max_legacy, std::fabs(got.gat[i] - ref.gat[i]));
        max_cpu_new = std::fmax(max_cpu_new, std::fabs(got.gat[i] - cpu_gat[i]));
        max_cpu_old = std::fmax(max_cpu_old, std::fabs(ref.gat[i] - cpu_gat[i]));
      }
      ASSERT_NEAR(max_legacy, 0.0, 1e-5);
      ASSERT_NEAR(max_cpu_new, 0.0, 1e-4);
      ASSERT_NEAR(max_cpu_old, 0.0, 1e-4);
    }
  }
}

// v15 Ticket 21: pruned mask (use_mask=1) at the 2048 indexer-budget boundary. Sparse visible
// blocks keep host emulation bounded while covering: blocks after the boundary (512/513), partial
// boundary blocks (cnt=1..4), empty splits (M=2 splits=16 over 513 blocks), and new vs legacy
// parity on both sides of the boundary.
ARCJET_TEST(v21_q8g32_split_2048_boundary_pruned_parity) {
  constexpr uint32_t HD = 256u, NQH = 16u, NKVH = 2u;
  struct Case {
    uint32_t M;
    uint32_t pos0;
  };
  const Case cases[] = {{2u, 2047u}, {2u, 2048u}, {4u, 2051u}, {5u, 2051u}};
  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const Case c = cases[ci];
    const uint32_t total_rows = c.pos0 + c.M;
    const uint32_t base_wgs = c.M * NKVH;
    const uint32_t splits = (64u + base_wgs - 1u) / base_wgs;
    const auto q = rand_f32(static_cast<size_t>(c.M) * NQH * HD, 22000u + ci * 29u);
    const auto gate = rand_f32(static_cast<size_t>(c.M) * NQH * HD, 22100u + ci * 29u);
    const auto k_f32 = rand_f32(static_cast<size_t>(total_rows) * NKVH * HD, 22200u + ci * 29u);
    const auto v_f32 = rand_f32(static_cast<size_t>(total_rows) * NKVH * HD, 22300u + ci * 29u);
    std::vector<uint8_t> k_q8, v_q8;
    quantize_kv_q8g32(k_f32, total_rows, NKVH, HD, k_q8);
    quantize_kv_q8g32(v_f32, total_rows, NKVH, HD, v_q8);
    std::vector<uint8_t> vmask(static_cast<size_t>(c.M) * total_rows, 0u);
    const uint32_t sparse_blocks[] = {0u, 1u, 300u, 511u, 512u, 513u};
    for (uint32_t t = 0u; t < c.M; ++t) {
      const uint32_t row_vis = c.pos0 + t + 1u;
      for (uint32_t b : sparse_blocks) {
        for (uint32_t r = 0u; r < 4u; ++r) {
          const uint32_t p = b * 4u + r;
          if (p < row_vis) vmask[static_cast<size_t>(t) * total_rows + p] = 1u;
        }
      }
      const uint32_t last_b = (row_vis - 1u) >> 2;
      for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t p = last_b * 4u + r;
        if (p < row_vis) vmask[static_cast<size_t>(t) * total_rows + p] = 1u;
      }
    }
    const SplitOut ref =
        run_split_q8g32(true, NQH, NKVH, c.M, c.pos0, splits, 1u, q, gate, k_q8, v_q8, vmask.data());
    const SplitOut got =
        run_split_q8g32(false, NQH, NKVH, c.M, c.pos0, splits, 1u, q, gate, k_q8, v_q8, vmask.data());
    float max_legacy = 0.0f;
    for (size_t i = 0; i < got.gat.size(); ++i) {
      ASSERT_TRUE(std::isfinite(got.pre[i]) && std::isfinite(got.gat[i]));
      max_legacy = std::fmax(max_legacy, std::fabs(got.gat[i] - ref.gat[i]));
    }
    ASSERT_NEAR(max_legacy, 0.0, 1e-5);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
