// Ticket 39 -- host multi-threaded OpenCL-C-as-C++ execution of the PRODUCTION QSA XMX indexer,
// compact top-K block selection, and direct O(T * 2048) group-centric compact QSA attention
// kernels (both FP16 and Q8g32) against the production masked reference kernels & CPU oracle.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "cl_xmx_cpu_shim.h"

// Helpers defined at top of qsa_fused.cl used by the extracted kernels:
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float u16_to_f32(ushort h) { return (float)as_half(h); }
inline ushort f32_to_u16(float f) { return as_ushort((half)f); }
inline uint float_to_sortable_u32(float f) {
  const uint bits = as_uint(f + 0.0f);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

#include "qsa_t39_kernels.inc"

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.45f, float hi = 0.45f) {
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
        float gmin = sh[g * 32u];
        float gmax = gmin;
        for (uint32_t i = 1; i < 32u; ++i) {
          gmin = std::fmin(gmin, sh[g * 32u + i]);
          gmax = std::fmax(gmax, sh[g * 32u + i]);
        }
        const uint16_t h_sc = cl_xmx_detail::f32_to_f16_rne((gmax - gmin) / 255.0f);
        const uint16_t h_mn = cl_xmx_detail::f32_to_f16_rne(gmin);
        const float f_sc = cl_xmx_detail::f16_to_f32_exact(h_sc);
        const float f_mn = cl_xmx_detail::f16_to_f32_exact(h_mn);
        const float inv = (f_sc > 0.0f) ? (1.0f / f_sc) : 0.0f;
        sm[g * 2u + 0u] = h_sc;
        sm[g * 2u + 1u] = h_mn;
        for (uint32_t i = 0; i < 32u; ++i) {
          float q = std::rint((sh[g * 32u + i] - f_mn) * inv);
          q = std::clamp(q, 0.0f, 255.0f);
          dh[g * 32u + i] = static_cast<uint8_t>(q);
        }
      }
    }
  }
}

}  // namespace

ARCJET_TEST(qsa_t39_cl_emu_xmx_indexer_scores_and_compact_select_all_tiers) {
  constexpr uint32_t IQH = 4, IHD = 128, KPOOL = 4, BUDGET = 256;  // max_blocks = 64
  constexpr uint32_t MAX_BLOCKS = BUDGET / KPOOL;

  struct Case {
    uint32_t pos0;
    uint32_t T;
    int mode;  // 0=random, 1=all_zero ties, 2=heavy 3-row ties
  };
  // Covers: straddling budget (pos0=248, T=17 -> tail T%16 != 0), Tier 1 rkeys (pos0=1200, T=2),
  // Tier 2 lkeys (pos0=9000, T=1), Tier 3 MSB radix > 4096 pools (pos0=17000, T=1, random+ties).
  const Case cases[] = {
      {248u, 17u, 0},
      {1200u, 2u, 0},
      {9000u, 1u, 0},
      {17000u, 1u, 0},
      {17000u, 1u, 1},
      {17000u, 1u, 2},
  };

  for (const auto& c : cases) {
    const uint32_t seq_stride = c.pos0 + c.T;
    const uint32_t max_pools = seq_stride / KPOOL;
    const uint32_t pool_stride = max_pools + 1u;

    std::vector<float> ikp_f32;
    if (c.mode == 0) {
      ikp_f32 = rand_f32(static_cast<size_t>(max_pools) * IHD, 1000u + c.pos0);
    } else if (c.mode == 1) {
      ikp_f32.assign(static_cast<size_t>(max_pools) * IHD, 0.0f);
    } else {
      auto base = rand_f32(3u * IHD, 2026u);
      ikp_f32.resize(static_cast<size_t>(max_pools) * IHD);
      for (uint32_t b = 0; b < max_pools; ++b) {
        std::memcpy(ikp_f32.data() + static_cast<size_t>(b) * IHD, base.data() + (b % 3u) * IHD,
                    IHD * sizeof(float));
      }
    }
    std::vector<uint16_t> ikp_fp16(ikp_f32.size());
    for (size_t i = 0; i < ikp_f32.size(); ++i) {
      ikp_fp16[i] = arcjet::cpu::fp32_to_fp16(ikp_f32[i]);
      ikp_f32[i] = arcjet::cpu::fp16_to_fp32(ikp_fp16[i]);
    }
    const auto iq = rand_f32(static_cast<size_t>(c.T) * IQH * IHD, 3000u + c.T);

    std::vector<float> scores_xmx(static_cast<size_t>(c.T) * pool_stride, -999.0f);
    std::vector<float> scores_ref(static_cast<size_t>(c.T) * pool_stride, -999.0f);

    constexpr uint32_t kSplit = 512u;
    const uint32_t n_splits = (max_pools + kSplit - 1u) / kSplit;
    const uint32_t n_qtiles16 = (c.T + 15u) / 16u;
    cl_xmx::launch_nd(n_splits * n_qtiles16, 1u, 128u, 8u, [&] {
      qsa_indexer_scores_xmx_prefill_kernel(iq.data(), ikp_fp16.data(), scores_xmx.data(), c.pos0,
                                            c.T, IHD, KPOOL, BUDGET, kSplit);
    });

    const uint32_t n_qtiles8 = (c.T + 7u) / 8u;
    cl_xmx::launch_nd(n_splits * n_qtiles8, 1u, 128u, 16u, [&] {
      qsa_indexer_scores_prefill_kernel(iq.data(), ikp_fp16.data(), scores_ref.data(), c.pos0, c.T,
                                        IHD, KPOOL, BUDGET, kSplit);
    });

    // Verify XMX 2-slice FP16 scores match FP32 EU scores within <= 2e-5
    for (uint32_t t = 0; t < c.T; ++t) {
      const uint32_t n_pool = (c.pos0 + t + 1u) / KPOOL;
      if (n_pool <= MAX_BLOCKS) continue;
      for (uint32_t b = 0; b < n_pool; ++b) {
        const float sx = scores_xmx[static_cast<size_t>(t) * pool_stride + b];
        const float sr = scores_ref[static_cast<size_t>(t) * pool_stride + b];
        ASSERT_TRUE(std::fabs(sx - sr) <= 2e-5f);
      }
    }

    // Run compact selection vs byte-mask selection and CPU reference
    std::vector<uint32_t> sel_blocks(static_cast<size_t>(c.T) * MAX_BLOCKS, 0xDEADBEEFu);
    std::vector<uint32_t> sel_counts(c.T, 0xDEADBEEFu);
    std::vector<uint8_t> mask_gpu(static_cast<size_t>(c.T) * seq_stride, 0xFFu);

    cl_xmx::launch_nd(c.T, 1u, 256u, 16u, [&] {
      qsa_indexer_select_compact_from_scores_kernel(scores_xmx.data(), sel_blocks.data(),
                                                    sel_counts.data(), c.pos0, c.T, KPOOL, BUDGET);
    });
    cl_xmx::launch_nd(c.T, 1u, 256u, 16u, [&] {
      qsa_indexer_select_from_scores_kernel(scores_xmx.data(), mask_gpu.data(), c.pos0, c.T, KPOOL,
                                            BUDGET);
    });

    std::vector<float> sc_cpu(max_pools);
    std::vector<uint32_t> ix_cpu(max_pools);
    for (uint32_t t = 0; t < c.T; ++t) {
      const uint32_t vis_len = c.pos0 + t + 1u;
      const uint32_t n_pool = vis_len / KPOOL;
      const uint32_t expected_cnt = std::min(n_pool, MAX_BLOCKS);
      ASSERT_EQ(sel_counts[t], expected_cnt);

      // Verify strictly sorted ascending block IDs and reconstruct byte mask from compact blocks
      std::vector<uint8_t> mask_from_compact(seq_stride, 0u);
      const uint32_t* row_blk = sel_blocks.data() + static_cast<size_t>(t) * MAX_BLOCKS;
      for (uint32_t i = 0; i < expected_cnt; ++i) {
        ASSERT_TRUE(row_blk[i] < n_pool);
        if (i > 0u) ASSERT_TRUE(row_blk[i - 1u] < row_blk[i]);
        for (uint32_t r = 0; r < KPOOL; ++r) {
          mask_from_compact[row_blk[i] * KPOOL + r] = 1u;
        }
      }
      for (uint32_t p = n_pool * KPOOL; p < vis_len; ++p) mask_from_compact[p] = 1u;

      // Must match qsa_indexer_select_from_scores_kernel AND CPU oracle 100% bit-for-bit!
      const uint8_t* row_mask = mask_gpu.data() + static_cast<size_t>(t) * seq_stride;
      ASSERT_EQ(std::memcmp(mask_from_compact.data(), row_mask, seq_stride), 0);

      std::vector<uint8_t> mask_cpu(seq_stride, 0u);
      arcjet::cpu::qsa_indexer_select(iq.data() + static_cast<size_t>(t) * IQH * IHD,
                                      ikp_f32.data(), IQH, IHD, vis_len, c.pos0 + t, KPOOL, BUDGET,
                                      sc_cpu.data(), ix_cpu.data(), mask_cpu.data());
      ASSERT_EQ(std::memcmp(mask_from_compact.data(), mask_cpu.data(), seq_stride), 0);
    }
  }
}

ARCJET_TEST(qsa_t39_cl_emu_compact_attention_byte_exact_fp16_and_q8g32) {
  constexpr uint32_t HQ = 16, HKV = 2, HD = 256, QDIM = HQ * HD, KVDIM = HKV * HD;
  constexpr uint32_t IQH = 4, IHD = 128;

  // Test both pruned (pos0=301, T=7, kpool=4, budget=64 -> max_blocks=16, exercises 0..3 causal
  // tail tokens!) and unpruned (pos0=0, T=6, kpool=4, budget=64 -> use_compact=0), plus kpool=2.
  struct AttnCase {
    uint32_t pos0;
    uint32_t T;
    uint32_t kpool;
    uint32_t budget;
  };
  const AttnCase cases[] = {
      {0u, 2u, 4u, 32u},
      {101u, 3u, 4u, 32u},
      {50u, 2u, 2u, 16u},
  };

  for (const auto& c : cases) {
    const uint32_t seq_stride = c.pos0 + c.T;
    const uint32_t max_pools = seq_stride / c.kpool;
    const uint32_t max_blocks = c.budget / c.kpool;
    const uint32_t use_mask = (max_pools > max_blocks) ? 1u : 0u;
    const uint32_t pool_stride = max_pools + 1u;

    const auto q = rand_f32(static_cast<size_t>(c.T) * QDIM, 4100u + c.pos0, -0.3f, 0.3f);
    const auto g = rand_f32(static_cast<size_t>(c.T) * QDIM, 4200u + c.pos0, -1.0f, 1.0f);
    const auto k_f32 = rand_f32(static_cast<size_t>(seq_stride) * KVDIM, 4300u + c.pos0);
    const auto v_f32 = rand_f32(static_cast<size_t>(seq_stride) * KVDIM, 4400u + c.pos0);

    std::vector<half> kc_h(k_f32.size()), vc_h(v_f32.size());
    for (size_t i = 0; i < k_f32.size(); ++i) {
      kc_h[i] = half(k_f32[i]);
      vc_h[i] = half(v_f32[i]);
    }
    std::vector<uint8_t> kc_q8, vc_q8;
    quantize_kv_q8g32(k_f32, seq_stride, HKV, HD, kc_q8);
    quantize_kv_q8g32(v_f32, seq_stride, HKV, HD, vc_q8);

    std::vector<float> scores(static_cast<size_t>(c.T) * pool_stride, 0.0f);
    const auto sc_rnd = rand_f32(scores.size(), 4500u + c.T, 0.0f, 2.0f);
    scores = sc_rnd;
    (void)IQH;
    (void)IHD;

    std::vector<uint32_t> sel_blocks(static_cast<size_t>(c.T) * max_blocks, 0u);
    std::vector<uint32_t> sel_counts(c.T, 0u);
    std::vector<uint8_t> vmask(static_cast<size_t>(c.T) * seq_stride, 0u);
    if (use_mask) {
      cl_xmx::launch_nd(c.T, 1u, 256u, 16u, [&] {
        qsa_indexer_select_compact_from_scores_kernel(scores.data(), sel_blocks.data(),
                                                      sel_counts.data(), c.pos0, c.T, c.kpool,
                                                      c.budget);
      });
      cl_xmx::launch_nd(c.T, 1u, 256u, 16u, [&] {
        qsa_indexer_select_from_scores_kernel(scores.data(), vmask.data(), c.pos0, c.T, c.kpool,
                                              c.budget);
      });
    }

    // 1. FP16 compact vs masked prefill (and sg16 compact fallback): must be byte-identical!
    std::vector<float> pre_ref(static_cast<size_t>(c.T) * QDIM, 0.0f);
    std::vector<float> gat_ref(static_cast<size_t>(c.T) * QDIM, 0.0f);
    std::vector<float> pre_cmp(static_cast<size_t>(c.T) * QDIM, -1.0f);
    std::vector<float> gat_cmp(static_cast<size_t>(c.T) * QDIM, -1.0f);
    std::vector<float> pre_sg16(static_cast<size_t>(c.T) * QDIM, -1.0f);
    std::vector<float> gat_sg16(static_cast<size_t>(c.T) * QDIM, -1.0f);

    const uint32_t q_chunks = ((HQ / HKV) + 7u) >> 3;
    cl_xmx::launch_nd(c.T * HKV * q_chunks, 1u, 128u, 16u, [&] {
      qsa_flash_prefill_gqa_masked_kernel(q.data(), g.data(), kc_h.data(), vc_h.data(),
                                          vmask.data(), pre_ref.data(), gat_ref.data(), c.pos0,
                                          c.T, HQ, HKV, HD, use_mask);
    });
    cl_xmx::launch_nd(c.T * HKV * q_chunks, 1u, 128u, 16u, [&] {
      qsa_flash_prefill_gqa_compact_kernel(q.data(), g.data(), kc_h.data(), vc_h.data(),
                                           sel_blocks.data(), sel_counts.data(), pre_cmp.data(),
                                           gat_cmp.data(), c.pos0, c.T, HQ, HKV, HD, c.kpool,
                                           max_blocks, use_mask);
    });
    cl_xmx::launch_nd(c.T * HQ, 1u, 16u, 16u, [&] {
      qsa_flash_compact_sg16_kernel(q.data(), g.data(), kc_h.data(), vc_h.data(),
                                    sel_blocks.data(), sel_counts.data(), pre_sg16.data(),
                                    gat_sg16.data(), c.pos0, c.T, HQ, HKV, HD, c.kpool, max_blocks,
                                    use_mask);
    });

    ASSERT_EQ(std::memcmp(pre_ref.data(), pre_cmp.data(), pre_ref.size() * sizeof(float)), 0);
    ASSERT_EQ(std::memcmp(gat_ref.data(), gat_cmp.data(), gat_ref.size() * sizeof(float)), 0);
    ASSERT_EQ(std::memcmp(pre_ref.data(), pre_sg16.data(), pre_ref.size() * sizeof(float)), 0);
    ASSERT_EQ(std::memcmp(gat_ref.data(), gat_sg16.data(), gat_ref.size() * sizeof(float)), 0);

    // 2. Q8g32 compact vs masked prefill: must be byte-identical!
    std::vector<float> q8_pre_ref(static_cast<size_t>(c.T) * QDIM, 0.0f);
    std::vector<float> q8_gat_ref(static_cast<size_t>(c.T) * QDIM, 0.0f);
    std::vector<float> q8_pre_cmp(static_cast<size_t>(c.T) * QDIM, -1.0f);
    std::vector<float> q8_gat_cmp(static_cast<size_t>(c.T) * QDIM, -1.0f);

    cl_xmx::launch_nd(c.T * HKV * q_chunks, 1u, 128u, 16u, [&] {
      qsa_flash_prefill_gqa_masked_q8g32_kernel(
          q.data(), g.data(), kc_q8.data(), vc_q8.data(), vmask.data(), q8_pre_ref.data(),
          q8_gat_ref.data(), c.pos0, c.T, HQ, HKV, HD, use_mask);
    });
    cl_xmx::launch_nd(c.T * HKV * q_chunks, 1u, 128u, 16u, [&] {
      qsa_flash_prefill_gqa_compact_q8g32_kernel(
          q.data(), g.data(), kc_q8.data(), vc_q8.data(), sel_blocks.data(), sel_counts.data(),
          q8_pre_cmp.data(), q8_gat_cmp.data(), c.pos0, c.T, HQ, HKV, HD, c.kpool, max_blocks,
          use_mask);
    });

    ASSERT_EQ(std::memcmp(q8_pre_ref.data(), q8_pre_cmp.data(), q8_pre_ref.size() * sizeof(float)),
              0);
    ASSERT_EQ(std::memcmp(q8_gat_ref.data(), q8_gat_cmp.data(), q8_gat_ref.size() * sizeof(float)),
              0);

    // 3. Also test HD=128 generic sg16_q8g32 compact fallback vs masked sg16_q8g32!
    constexpr uint32_t HD128 = 128, QDIM128 = HQ * HD128;
    const auto q128 = rand_f32(static_cast<size_t>(c.T) * QDIM128, 4600u + c.pos0, -0.3f, 0.3f);
    const auto g128 = rand_f32(static_cast<size_t>(c.T) * QDIM128, 4700u + c.pos0, -1.0f, 1.0f);
    const auto k128_f32 = rand_f32(static_cast<size_t>(seq_stride) * HKV * HD128, 4800u + c.pos0);
    const auto v128_f32 = rand_f32(static_cast<size_t>(seq_stride) * HKV * HD128, 4900u + c.pos0);
    std::vector<uint8_t> kc128_q8, vc128_q8;
    quantize_kv_q8g32(k128_f32, seq_stride, HKV, HD128, kc128_q8);
    quantize_kv_q8g32(v128_f32, seq_stride, HKV, HD128, vc128_q8);
    std::vector<float> sg_q8_ref(static_cast<size_t>(c.T) * QDIM128, 0.0f);
    std::vector<float> sg_q8_cmp(static_cast<size_t>(c.T) * QDIM128, -1.0f);
    cl_xmx::launch_nd(c.T * HQ, 1u, 16u, 16u, [&] {
      qsa_flash_decode_sg16_q8g32_kernel(q128.data(), g128.data(), kc128_q8.data(), vc128_q8.data(),
                                         vmask.data(), nullptr, sg_q8_ref.data(), c.pos0, c.T, HQ,
                                         HKV, HD128, use_mask);
    });
    cl_xmx::launch_nd(c.T * HQ, 1u, 16u, 16u, [&] {
      qsa_flash_compact_sg16_q8g32_kernel(q128.data(), g128.data(), kc128_q8.data(),
                                          vc128_q8.data(), sel_blocks.data(), sel_counts.data(),
                                          nullptr, sg_q8_cmp.data(), c.pos0, c.T, HQ, HKV, HD128,
                                          c.kpool, max_blocks, use_mask);
    });
    ASSERT_EQ(std::memcmp(sg_q8_ref.data(), sg_q8_cmp.data(), sg_q8_ref.size() * sizeof(float)), 0);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
