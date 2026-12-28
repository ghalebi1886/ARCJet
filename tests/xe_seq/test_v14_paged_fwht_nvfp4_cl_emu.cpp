// Ticket 49 (Pillar 3) -- host multi-threaded OpenCL-C-as-C++ execution of the PRODUCTION
// v1.4 64-token Paged KV kernels (prepare, indexer update, decode, verify, prefill),
// Q8g32 h_scale-ceil + 32-pt FWHT outlier RMSE fix, and Native QAT NVFP4 (E2M1 + E4M3 g16,
// 144 B/head) QSA KV kernels vs contiguous & CPU FP32 oracles.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "cl_xmx_cpu_shim.h"

inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float u16_to_f32(ushort h) { return (float)as_half(h); }
inline ushort f32_to_u16(float f) { return as_ushort((half)f); }
inline uint paged_kv_row(uint pos, const uint* page_table, uint pt_offset) {
  if (page_table == 0) return pos;
  return (page_table[pt_offset + (pos >> 6)] << 6) | (pos & 63u);
}
inline uint paged_pool_row(uint pool, const uint* page_table, uint pt_offset) {
  if (page_table == 0) return pool;
  return (page_table[pt_offset + (pool >> 4)] << 4) | (pool & 15u);
}
inline float wg_reduce_sum_64_sg16(float val, float* sg_sums) {
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const float s = sub_group_reduce_add(val);
  if (lane == 0u) sg_sums[sg_id] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float total = 0.0f;
  if (sg_id == 0u) {
    const float v = (lane < 4u) ? sg_sums[lane] : 0.0f;
    total = sub_group_reduce_add(v);
    if (lane == 0u) sg_sums[0] = total;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  total = sg_sums[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  return total;
}
inline void rope_neox_pair(float x0, float x1, uint j, uint rotary_dim, uint pos, float theta,
                           float* out0, float* out1) {
  const float inv_freq = 1.0f / powr(theta, (2.0f * (float)j) / (float)rotary_dim);
  const float angle = (float)pos * inv_freq;
  float c = 0.0f;
  const float s = sincos(angle, &c);
  *out0 = fma(x0, c, -x1 * s);
  *out1 = fma(x0, s, x1 * c);
}
inline float q8g32_sanitize_f32(float v) {
  if (isnan(v)) return 0.0f;
  return clamp(v, -65504.0f, 65504.0f);
}
inline float2 fwht32_sg16(float2 v, uint lane) {
  v = float2(v.x + v.y, v.x - v.y);
  for (uint bit = 1u; bit <= 8u; bit <<= 1) {
    const float px = intel_sub_group_shuffle_xor(v.x, bit);
    const float py = intel_sub_group_shuffle_xor(v.y, bit);
    const bool hi = (lane & bit) != 0u;
    v.x = hi ? (px - v.x) : (v.x + px);
    v.y = hi ? (py - v.y) : (v.y + py);
  }
  return v * 0.17677669529663689f;
}
inline void q8g32_store_group_sg16(float2 x, uint lane, uchar* dst_codes_grp,
                                   half2* dst_sm_slot) {
  x = float2(q8g32_sanitize_f32(x.x), q8g32_sanitize_f32(x.y));
  const float gmin = sub_group_reduce_min(fmin(x.x, x.y));
  const float gmax = sub_group_reduce_max(fmax(x.x, x.y));
  ushort h_min_bits = as_ushort((half)gmin);
  if ((float)as_half(h_min_bits) > gmin) {
    if ((h_min_bits & 0x8000u) == 0u) {
      if (h_min_bits > 0u) h_min_bits -= 1u;
      else h_min_bits = 0x8001u;
    } else if (h_min_bits < 0xFBFFu) {
      h_min_bits += 1u;
    }
  }
  const half h_min = as_half(h_min_bits);
  const float f_min = (float)h_min;
  const float raw_scale = clamp(fmax(gmax - f_min, 0.0f) * (1.0f / 255.0f), 0.0f, 65504.0f);
  ushort h_sc_bits = as_ushort((half)raw_scale);
  if ((float)as_half(h_sc_bits) < raw_scale && h_sc_bits < 0x7BFFu) {
    h_sc_bits += 1u;
  }
  const half h_scale = as_half(h_sc_bits);
  const float f_scale = (float)h_scale;
  const float inv = (f_scale > 0.0f) ? (1.0f / f_scale) : 0.0f;
  const uchar2 q = convert_uchar2_sat_rte((x - float2(f_min)) * inv);
  vstore2(q, lane, dst_codes_grp);
  if (lane == 0u) *dst_sm_slot = half2(h_scale, h_min);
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
inline float nvfp4_e2m1_decode(uint nib) {
  static const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float mag = lut[nib & 7u];
  return ((nib & 8u) != 0u) ? -mag : mag;
}
inline uint nvfp4_e2m1_encode(float v) {
  const uint sgn = (v < 0.0f) ? 8u : 0u;
  const float a = fabs(v);
  uint code = 7u;
  if (a <= 0.25f) code = 0u;
  else if (a < 0.75f) code = 1u;
  else if (a <= 1.25f) code = 2u;
  else if (a < 1.75f) code = 3u;
  else if (a <= 2.5f) code = 4u;
  else if (a < 3.5f) code = 5u;
  else if (a <= 5.0f) code = 6u;
  return sgn | code;
}
inline float fp8_e4m3_to_f32(uchar b) {
  const uint exp_bits = (b >> 3) & 0xFu;
  const uint mant = b & 0x7u;
  if (exp_bits == 0u) return (float)mant * (1.0f / 512.0f);
  if (exp_bits == 15u && mant == 7u) return 448.0f;
  const uint f32_bits = ((exp_bits + 120u) << 23) | (mant << 20);
  return as_float(f32_bits);
}
inline uchar f32_to_fp8_e4m3_pos(float x) {
  if (!(x > 0.0f)) return 0u;
  if (x >= 448.0f) return 0x7Eu;
  const uint bits = as_uint(x);
  int exp = (int)((bits >> 23) & 0xFFu) - 127;
  uint mant = bits & 0x7FFFFFu;
  if (exp < -9) return 0x01u;  // smallest positive subnormal (ceil prevents zero-clip)
  if (exp <= -7) {
    const float sc = x * 512.0f;
    uint m = (uint)clamp(std::ceil(sc), 1.0f, 8.0f);
    if (m >= 8u) return 0x08u;
    return (uchar)m;
  }
  uint e4 = (uint)(exp + 7);
  uint m3 = (mant + 0xFFFFFu) >> 20;  // ceil to next E4M3 ULP so max_abs never clips
  if (m3 >= 8u) {
    m3 = 0u;
    e4 += 1u;
  }
  if (e4 > 15u || (e4 == 15u && m3 >= 7u)) return 0x7Eu;
  return (uchar)((e4 << 3) | m3);
}

#include "qsa_v14_p3_kernels.inc"

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

}  // namespace

ARCJET_TEST(v14_paged_64tok_qsa_shuffled_pages_bit_exact_vs_contiguous) {
  constexpr uint32_t NQH = 8u, NKVH = 1u, HD = 256u, ROT = 64u, IHD = 128u, IQH = 4u, KPOOL = 4u;
  constexpr uint32_t T_PRE = 150u;  // spans 3 pages (0, 1, 2) with non-multiple-of-64 tail
  constexpr uint32_t T_DEC = 4u;
  constexpr uint32_t TOTAL = T_PRE + T_DEC;
  constexpr uint32_t NUM_PAGES = 8u;
  constexpr uint32_t POOL_ROWS = NUM_PAGES * 64u;
  constexpr uint32_t POOL_BLOCKS = NUM_PAGES * 16u;
  constexpr float THETA = 10000.0f, EPS = 1e-6f;

  // Shuffled non-contiguous page table at slot_id=1 (pt_offset=8)
  std::vector<uint32_t> page_tables(16u, 0u);
  const uint32_t shuffled[8] = {5u, 2u, 7u, 0u, 3u, 1u, 6u, 4u};
  for (uint32_t i = 0; i < 8u; ++i) page_tables[8u + i] = shuffled[i];
  const uint32_t pt_off = 8u;

  const auto qg_all = rand_f32(static_cast<size_t>(TOTAL) * 2u * NQH * HD, 3001u);
  const auto k_all = rand_f32(static_cast<size_t>(TOTAL) * NKVH * HD, 3002u);
  const auto v_all = rand_f32(static_cast<size_t>(TOTAL) * NKVH * HD, 3003u);
  const auto q_norm = rand_f32(HD, 3004u, 0.8f, 1.2f);
  const auto k_norm = rand_f32(HD, 3005u, 0.8f, 1.2f);
  const auto idx_q_raw = rand_f32(static_cast<size_t>(TOTAL) * IQH * IHD, 3006u);
  const auto idx_k_raw = rand_f32(static_cast<size_t>(TOTAL) * IHD, 3007u);
  const auto idx_qn = rand_f32(IHD, 3008u, 0.8f, 1.2f);
  const auto idx_kn = rand_f32(IHD, 3009u, 0.8f, 1.2f);

  // 1. Contiguous Q8g32 prepare + indexer update + verify decode + FSA prefill
  std::vector<float> q_cont(static_cast<size_t>(TOTAL) * NQH * HD, 0.0f);
  std::vector<float> g_cont(static_cast<size_t>(TOTAL) * NQH * HD, 0.0f);
  std::vector<uint8_t> k_cont(static_cast<size_t>(POOL_ROWS) * NKVH * 288u, 0u);
  std::vector<uint8_t> v_cont(static_cast<size_t>(POOL_ROWS) * NKVH * 288u, 0u);
  cl_xmx::launch_nd(TOTAL * (NQH + NKVH), 1u, 64u, 16u, [&] {
    qsa_prepare_qkv_q8g32_paged_kernel(qg_all.data(), k_all.data(), v_all.data(), q_norm.data(),
                                       k_norm.data(), q_cont.data(), g_cont.data(), k_cont.data(),
                                       v_cont.data(), nullptr, 0u, nullptr, nullptr, 0u, TOTAL,
                                       NQH, NKVH, HD, ROT, THETA, EPS, 0u);
  });

  // Paged Q8g32 prepare using shuffled page_table
  std::vector<float> q_paged(static_cast<size_t>(TOTAL) * NQH * HD, -99.0f);
  std::vector<float> g_paged(static_cast<size_t>(TOTAL) * NQH * HD, -99.0f);
  std::vector<uint8_t> k_paged(static_cast<size_t>(POOL_ROWS) * NKVH * 288u, 0xAAu);
  std::vector<uint8_t> v_paged(static_cast<size_t>(POOL_ROWS) * NKVH * 288u, 0xAAu);
  cl_xmx::launch_nd(TOTAL * (NQH + NKVH), 1u, 64u, 16u, [&] {
    qsa_prepare_qkv_q8g32_paged_kernel(qg_all.data(), k_all.data(), v_all.data(), q_norm.data(),
                                       k_norm.data(), q_paged.data(), g_paged.data(), k_paged.data(),
                                       v_paged.data(), page_tables.data(), pt_off, nullptr, nullptr,
                                       0u, TOTAL, NQH, NKVH, HD, ROT, THETA, EPS, 0u);
  });
  ASSERT_EQ(std::memcmp(q_cont.data(), q_paged.data(), q_cont.size() * sizeof(float)), 0);

  // Indexer update: contiguous vs shuffled paged
  std::vector<float> iq_cont(static_cast<size_t>(TOTAL) * IQH * IHD, 0.0f);
  std::vector<float> iq_paged(static_cast<size_t>(TOTAL) * IQH * IHD, 0.0f);
  std::vector<uint16_t> ikraw_cont(static_cast<size_t>(POOL_ROWS) * IHD, 0u);
  std::vector<uint16_t> ikraw_paged(static_cast<size_t>(POOL_ROWS) * IHD, 0u);
  std::vector<uint16_t> ikp_cont(static_cast<size_t>(POOL_BLOCKS) * IHD, 0u);
  std::vector<uint16_t> ikp_paged(static_cast<size_t>(POOL_BLOCKS) * IHD, 0u);

  cl_xmx::launch_nd(TOTAL * (IQH + 1u), 1u, 64u, 16u, [&] {
    qsa_indexer_q_kraw_paged_kernel(idx_q_raw.data(), idx_k_raw.data(), idx_qn.data(),
                                    iq_cont.data(), ikraw_cont.data(), nullptr, 0u, 0u, TOTAL, IQH,
                                    IHD, ROT, THETA, EPS);
  });
  cl_xmx::launch_nd(TOTAL * (IQH + 1u), 1u, 64u, 16u, [&] {
    qsa_indexer_q_kraw_paged_kernel(idx_q_raw.data(), idx_k_raw.data(), idx_qn.data(),
                                    iq_paged.data(), ikraw_paged.data(), page_tables.data(), pt_off,
                                    0u, TOTAL, IQH, IHD, ROT, THETA, EPS);
  });
  const uint32_t n_pools = TOTAL / KPOOL;
  cl_xmx::launch_nd(n_pools, 1u, 64u, 16u, [&] {
    qsa_indexer_k_pool_paged_kernel(ikraw_cont.data(), idx_kn.data(), ikp_cont.data(), nullptr, 0u,
                                    0u, n_pools, IHD, ROT, THETA, KPOOL, EPS);
  });
  cl_xmx::launch_nd(n_pools, 1u, 64u, 16u, [&] {
    qsa_indexer_k_pool_paged_kernel(ikraw_paged.data(), idx_kn.data(), ikp_paged.data(),
                                    page_tables.data(), pt_off, 0u, n_pools, IHD, ROT, THETA, KPOOL,
                                    EPS);
  });
  // Verify every logical pool matches bit-for-bit at its physical paged slot!
  for (uint32_t b = 0; b < n_pools; ++b) {
    const uint32_t pb = (shuffled[b >> 4] << 4) | (b & 15u);
    ASSERT_EQ(std::memcmp(ikp_cont.data() + b * IHD, ikp_paged.data() + pb * IHD,
                          IHD * sizeof(uint16_t)),
              0);
  }

  // Decode split (T=1 at pos0=T_PRE) contiguous vs paged -> must be BIT-EXACT (max_abs == 0)!
  const uint32_t num_splits = 4u;
  const size_t sl1 = static_cast<size_t>(NQH) * num_splits;
  std::vector<float> acc_c(sl1 * HD, 0.0f), acc_p(sl1 * HD, 0.0f);
  std::vector<float2> ml_c(sl1, float2(0.0f, 0.0f)), ml_p(sl1, float2(0.0f, 0.0f));
  std::vector<float> pre_c(NQH * HD, 0.0f), pre_p(NQH * HD, -1.0f);
  std::vector<float> gat_c(NQH * HD, 0.0f), gat_p(NQH * HD, -1.0f);
  const float* q_dec = q_cont.data() + static_cast<size_t>(T_PRE) * NQH * HD;
  const float* g_dec = g_cont.data() + static_cast<size_t>(T_PRE) * NQH * HD;
  cl_xmx::launch_nd(NKVH * num_splits, 1u, 128u, 16u, [&] {
    qsa_flash_decode_gqa8_split_q8g32_paged_kernel(q_dec, k_cont.data(), v_cont.data(), nullptr,
                                                   nullptr, 0u, acc_c.data(), ml_c.data(), T_PRE,
                                                   1u, NQH, NKVH, num_splits, 0u);
  });
  cl_xmx::launch_nd(NQH * 2u, 1u, 64u, 16u, [&] {
    qsa_flash_decode_gqa8_reduce_kernel(acc_c.data(), ml_c.data(), g_dec, pre_c.data(),
                                        gat_c.data(), 1u, NQH, num_splits);
  });
  cl_xmx::launch_nd(NKVH * num_splits, 1u, 128u, 16u, [&] {
    qsa_flash_decode_gqa8_split_q8g32_paged_kernel(q_dec, k_paged.data(), v_paged.data(), nullptr,
                                                   page_tables.data(), pt_off, acc_p.data(),
                                                   ml_p.data(), T_PRE, 1u, NQH, NKVH, num_splits,
                                                   0u);
  });
  cl_xmx::launch_nd(NQH * 2u, 1u, 64u, 16u, [&] {
    qsa_flash_decode_gqa8_reduce_kernel(acc_p.data(), ml_p.data(), g_dec, pre_p.data(),
                                        gat_p.data(), 1u, NQH, num_splits);
  });
  ASSERT_EQ(std::memcmp(gat_c.data(), gat_p.data(), gat_c.size() * sizeof(float)), 0);

  // Verify M=4 contiguous vs paged -> BIT-EXACT (max_abs == 0)!
  const size_t sl4 = static_cast<size_t>(T_DEC) * NQH * num_splits;
  std::vector<float> vacc_c(sl4 * HD, 0.0f), vacc_p(sl4 * HD, 0.0f);
  std::vector<float2> vml_c(sl4, float2(0.0f, 0.0f)), vml_p(sl4, float2(0.0f, 0.0f));
  std::vector<float> vpre_c(T_DEC * NQH * HD, 0.0f), vpre_p(T_DEC * NQH * HD, -1.0f);
  std::vector<float> vgat_c(T_DEC * NQH * HD, 0.0f), vgat_p(T_DEC * NQH * HD, -1.0f);
  cl_xmx::launch_nd(NKVH * num_splits, 1u, T_DEC * 64u, 8u, [&] {
    qsa_flash_verify_gqa8_split_q8g32_kernel(q_dec, k_cont.data(), v_cont.data(), nullptr, nullptr,
                                             0u, vacc_c.data(), vml_c.data(), T_PRE, T_DEC, NQH,
                                             NKVH, num_splits, 0u);
  });
  cl_xmx::launch_nd(T_DEC * NQH * 2u, 1u, 64u, 16u, [&] {
    qsa_flash_decode_gqa8_reduce_kernel(vacc_c.data(), vml_c.data(), g_dec, vpre_c.data(),
                                        vgat_c.data(), T_DEC, NQH, num_splits);
  });
  cl_xmx::launch_nd(NKVH * num_splits, 1u, T_DEC * 64u, 8u, [&] {
    qsa_flash_verify_gqa8_split_q8g32_kernel(q_dec, k_paged.data(), v_paged.data(), nullptr,
                                             page_tables.data(), pt_off, vacc_p.data(),
                                             vml_p.data(), T_PRE, T_DEC, NQH, NKVH, num_splits, 0u);
  });
  cl_xmx::launch_nd(T_DEC * NQH * 2u, 1u, 64u, 16u, [&] {
    qsa_flash_decode_gqa8_reduce_kernel(vacc_p.data(), vml_p.data(), g_dec, vpre_p.data(),
                                        vgat_p.data(), T_DEC, NQH, num_splits);
  });
  ASSERT_EQ(std::memcmp(vgat_c.data(), vgat_p.data(), vgat_c.size() * sizeof(float)), 0);

  // Paged FP16 indexer scores (T=4 decode/verify) contiguous vs shuffled pages -> BIT-EXACT!
  const uint32_t idx_budget = 16u;  // max_top_pools = 4 < n_pools (~38)
  const uint32_t idx_pool_stride = (TOTAL / KPOOL) + 1u;
  std::vector<float> idx_sc_c(static_cast<size_t>(T_DEC) * idx_pool_stride, -99.0f);
  std::vector<float> idx_sc_p(static_cast<size_t>(T_DEC) * idx_pool_stride, -99.0f);
  const float* iq_dec = iq_cont.data() + static_cast<size_t>(T_PRE) * IQH * IHD;
  cl_xmx::launch_nd(T_DEC * 4u, 1u, 64u, 16u, [&] {
    qsa_indexer_scores_paged_kernel(iq_dec, ikp_cont.data(), nullptr, 0u, idx_sc_c.data(), T_PRE,
                                    T_DEC, IQH, IHD, KPOOL, idx_budget);
  });
  cl_xmx::launch_nd(T_DEC * 4u, 1u, 64u, 16u, [&] {
    qsa_indexer_scores_paged_kernel(iq_dec, ikp_paged.data(), page_tables.data(), pt_off,
                                    idx_sc_p.data(), T_PRE, T_DEC, IQH, IHD, KPOOL, idx_budget);
  });
  ASSERT_EQ(std::memcmp(idx_sc_c.data(), idx_sc_p.data(), idx_sc_c.size() * sizeof(float)), 0);

  // Prefill FSA contiguous vs paged (T=18 at pos0=132 -> crosses pages 2,3) -> BIT-EXACT!
  const uint32_t p_pos0 = 132u, p_T = 18u;
  const uint32_t n_qtiles8 = (p_T + 7u) / 8u;
  std::vector<float> fpre_c(p_T * NQH * HD, 0.0f), fpre_p(p_T * NQH * HD, -1.0f);
  std::vector<float> fgat_c(p_T * NQH * HD, 0.0f), fgat_p(p_T * NQH * HD, -1.0f);
  const float* q_pre = q_cont.data() + static_cast<size_t>(p_pos0) * NQH * HD;
  const float* g_pre = g_cont.data() + static_cast<size_t>(p_pos0) * NQH * HD;
  cl_xmx::launch_nd(n_qtiles8 * NKVH * 2u, 1u, 256u, 8u, [&] {
    qsa_fsa_prefill_gqa8_xmx_q8g32_kernel(q_pre, g_pre, k_cont.data(), v_cont.data(), nullptr,
                                          nullptr, nullptr, nullptr, 0u, fpre_c.data(),
                                          fgat_c.data(), p_pos0, p_T, NQH, NKVH, KPOOL, 1u, 0u);
  });
  cl_xmx::launch_nd(n_qtiles8 * NKVH * 2u, 1u, 256u, 8u, [&] {
    qsa_fsa_prefill_gqa8_xmx_q8g32_kernel(q_pre, g_pre, k_paged.data(), v_paged.data(), nullptr,
                                          nullptr, nullptr, page_tables.data(), pt_off,
                                          fpre_p.data(), fgat_p.data(), p_pos0, p_T, NQH, NKVH,
                                          KPOOL, 1u, 0u);
  });
  ASSERT_EQ(std::memcmp(fgat_c.data(), fgat_p.data(), fgat_c.size() * sizeof(float)), 0);

  // Paged non-FSA compact fallback (ARCJET_QSA_FSA=0) contiguous vs shuffled pages -> BIT-EXACT!
  std::vector<float> cpre_c(p_T * NQH * HD, 0.0f), cpre_p(p_T * NQH * HD, -1.0f);
  std::vector<float> cgat_c(p_T * NQH * HD, 0.0f), cgat_p(p_T * NQH * HD, -1.0f);
  cl_xmx::launch_nd(p_T * NQH, 1u, 16u, 16u, [&] {
    qsa_flash_compact_sg16_q8g32_paged_kernel(q_pre, g_pre, k_cont.data(), v_cont.data(), nullptr,
                                              nullptr, nullptr, 0u, cpre_c.data(), cgat_c.data(),
                                              p_pos0, p_T, NQH, NKVH, HD, KPOOL, 1u, 0u);
  });
  cl_xmx::launch_nd(p_T * NQH, 1u, 16u, 16u, [&] {
    qsa_flash_compact_sg16_q8g32_paged_kernel(q_pre, g_pre, k_paged.data(), v_paged.data(), nullptr,
                                              nullptr, page_tables.data(), pt_off, cpre_p.data(),
                                              cgat_p.data(), p_pos0, p_T, NQH, NKVH, HD, KPOOL, 1u,
                                              0u);
  });
  ASSERT_EQ(std::memcmp(cgat_c.data(), cgat_p.data(), cgat_c.size() * sizeof(float)), 0);
}

ARCJET_TEST(v14_fwht_and_hscale_ceil_q8g32_outlier_rmse_improvement) {
  constexpr uint32_t T = 32u, NQH = 8u, NKVH = 1u, HD = 256u, ROT = 64u;
  constexpr float THETA = 10000.0f, EPS = 1e-6f;

  auto qg = rand_f32(static_cast<size_t>(T) * 2u * NQH * HD, 4001u, -0.3f, 0.3f);
  auto k = rand_f32(static_cast<size_t>(T) * NKVH * HD, 4002u, -0.3f, 0.3f);
  auto v = rand_f32(static_cast<size_t>(T) * NKVH * HD, 4003u, -0.3f, 0.3f);
  std::vector<float> q_norm(HD, 1.0f), k_norm(HD, 1.0f);

  // Inject massive persistent +15 / -15 outlier channels in K (non-RoPE dims)
  for (uint32_t t = 0; t < T; ++t) {
    k[static_cast<size_t>(t) * HD + 64u] = 0.25f;
    k[static_cast<size_t>(t) * HD + 128u] = 0.25f;
    k[static_cast<size_t>(t) * HD + 192u] = 0.25f;
    k[static_cast<size_t>(t) * HD + 224u] = 0.25f;
  }
  k_norm[64u] = 15.0f;
  k_norm[128u] = -15.0f;
  k_norm[192u] = 15.0f;
  k_norm[224u] = -15.0f;

  // Exact FP32 reference Q.K dot products (no quantization)
  std::vector<float> q_raw_out(static_cast<size_t>(T) * NQH * HD, 0.0f);
  std::vector<float> g_out(static_cast<size_t>(T) * NQH * HD, 0.0f);
  std::vector<uint8_t> k_q8_plain(static_cast<size_t>(T) * NKVH * 288u, 0u);
  std::vector<uint8_t> v_q8_plain(static_cast<size_t>(T) * NKVH * 288u, 0u);
  std::vector<float> k_dbg(static_cast<size_t>(T) * NKVH * HD, 0.0f);

  cl_xmx::launch_nd(T * (NQH + NKVH), 1u, 64u, 16u, [&] {
    qsa_prepare_qkv_q8g32_paged_kernel(qg.data(), k.data(), v.data(), q_norm.data(), k_norm.data(),
                                       q_raw_out.data(), g_out.data(), k_q8_plain.data(),
                                       v_q8_plain.data(), nullptr, 0u, nullptr, k_dbg.data(), 0u, T,
                                       NQH, NKVH, HD, ROT, THETA, EPS, 0u);
  });

  // FWHT + h_scale ceil Q8g32
  std::vector<float> q_fwht_out(static_cast<size_t>(T) * NQH * HD, 0.0f);
  std::vector<uint8_t> k_q8_fwht(static_cast<size_t>(T) * NKVH * 288u, 0u);
  std::vector<uint8_t> v_q8_fwht(static_cast<size_t>(T) * NKVH * 288u, 0u);
  cl_xmx::launch_nd(T * (NQH + NKVH), 1u, 64u, 16u, [&] {
    qsa_prepare_qkv_q8g32_paged_kernel(qg.data(), k.data(), v.data(), q_norm.data(), k_norm.data(),
                                       q_fwht_out.data(), g_out.data(), k_q8_fwht.data(),
                                       v_q8_fwht.data(), nullptr, 0u, nullptr, nullptr, 0u, T, NQH,
                                       NKVH, HD, ROT, THETA, EPS, 1u);
  });

  // Compute exact post-RoPE FP32 K on CPU to evaluate exact Q.K ground truth
  auto deq_q8_row = [](const uint8_t* row_ptr) {
    std::vector<float> out(HD);
    const uint16_t* sm = reinterpret_cast<const uint16_t*>(row_ptr + HD);
    for (uint32_t g = 0; g < HD / 32u; ++g) {
      const float sc = cl_xmx_detail::f16_to_f32_exact(sm[g * 2u + 0u]);
      const float mn = cl_xmx_detail::f16_to_f32_exact(sm[g * 2u + 1u]);
      for (uint32_t i = 0; i < 32u; ++i) {
        out[g * 32u + i] = mn + sc * static_cast<float>(row_ptr[g * 32u + i]);
      }
    }
    return out;
  };

  // Reconstruct post-RoPE exact K from k_dbg
  std::vector<float> k_exact(static_cast<size_t>(T) * HD, 0.0f);
  for (uint32_t t = 0; t < T; ++t) {
    const float* src = k_dbg.data() + static_cast<size_t>(t) * HD;
    float* dst = k_exact.data() + static_cast<size_t>(t) * HD;
    for (uint32_t j = 0; j < ROT / 2u; ++j) {
      float r0 = 0.0f, r1 = 0.0f;
      rope_neox_pair(src[j], src[j + ROT / 2u], j, ROT, t, THETA, &r0, &r1);
      dst[j] = r0;
      dst[j + ROT / 2u] = r1;
    }
    for (uint32_t d = ROT; d < HD; ++d) dst[d] = src[d];
  }

  // Verify h_min floor & h_scale ceil guarantee zero range clipping on every group
  for (uint32_t t = 0; t < T; ++t) {
    const float* ke = k_exact.data() + static_cast<size_t>(t) * HD;
    const uint16_t* sm =
        reinterpret_cast<const uint16_t*>(k_q8_plain.data() + static_cast<size_t>(t) * 288u + HD);
    for (uint32_t g = 0; g < HD / 32u; ++g) {
      float gmin = ke[g * 32u], gmax = ke[g * 32u];
      for (uint32_t i = 1u; i < 32u; ++i) {
        gmin = std::min(gmin, ke[g * 32u + i]);
        gmax = std::max(gmax, ke[g * 32u + i]);
      }
      const float sc = cl_xmx_detail::f16_to_f32_exact(sm[g * 2u + 0u]);
      const float mn = cl_xmx_detail::f16_to_f32_exact(sm[g * 2u + 1u]);
      ASSERT_TRUE(mn <= gmin + 1e-6f);
      ASSERT_TRUE(mn + 255.0f * sc >= gmax - 1e-5f);
    }
  }

  double mse_plain = 0.0, mse_fwht = 0.0;
  size_t count = 0;
  for (uint32_t t = 0; t < T; ++t) {
    const auto kp = deq_q8_row(k_q8_plain.data() + static_cast<size_t>(t) * 288u);
    const auto kf = deq_q8_row(k_q8_fwht.data() + static_cast<size_t>(t) * 288u);
    const float* ke = k_exact.data() + static_cast<size_t>(t) * HD;
    for (uint32_t h = 0; h < NQH; ++h) {
      const float* qr = q_raw_out.data() + (static_cast<size_t>(t) * NQH + h) * HD;
      const float* qf = q_fwht_out.data() + (static_cast<size_t>(t) * NQH + h) * HD;
      double dot_exact = 0.0, dot_plain = 0.0, dot_fwht = 0.0;
      for (uint32_t d = 0; d < HD; ++d) {
        dot_exact += static_cast<double>(qr[d]) * ke[d];
        dot_plain += static_cast<double>(qr[d]) * kp[d];
        dot_fwht += static_cast<double>(qf[d]) * kf[d];
      }
      mse_plain += (dot_plain - dot_exact) * (dot_plain - dot_exact);
      mse_fwht += (dot_fwht - dot_exact) * (dot_fwht - dot_exact);
      count++;
    }
  }
  const double rmse_plain = std::sqrt(mse_plain / static_cast<double>(count));
  const double rmse_fwht = std::sqrt(mse_fwht / static_cast<double>(count));
  // Requirement: prove >= 3x lower error on +15/-15 channel outliers!
  ASSERT_TRUE(rmse_plain > 0.0);
  ASSERT_TRUE(rmse_fwht * 3.0 <= rmse_plain);
}

ARCJET_TEST(v14_nvfp4_e2m1_e4m3_g16_encode_decode_and_attention_parity) {
  constexpr uint32_t T = 24u, NQH = 8u, NKVH = 1u, HD = 256u, ROT = 64u;
  constexpr uint32_t NVFP4_HEAD_BYTES = 144u;  // 128 B E2M1 + 16 B E4M3 g16 scales
  constexpr float THETA = 10000.0f, EPS = 1e-6f;

  // 1. Exact IEEE E2M1 + OCP E4M3 round-trip check
  const float e2m1_vals[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  for (uint32_t i = 0; i < 16u; ++i) {
    ASSERT_EQ(nvfp4_e2m1_decode(i), e2m1_vals[i]);
    if (i != 8u) {
      ASSERT_EQ(nvfp4_e2m1_decode(nvfp4_e2m1_encode(e2m1_vals[i])), e2m1_vals[i]);
    }
  }
  ASSERT_TRUE(fp8_e4m3_to_f32(f32_to_fp8_e4m3_pos(1.0f)) == 1.0f);
  ASSERT_TRUE(fp8_e4m3_to_f32(f32_to_fp8_e4m3_pos(0.125f)) == 0.125f);
  ASSERT_TRUE(fp8_e4m3_to_f32(f32_to_fp8_e4m3_pos(448.0f)) == 448.0f);
  // Review item #3: subnormal ceil promotion for x in (7/512, 8/512) -> 0x08u (normal 2^-6 = 8/512)
  ASSERT_EQ(static_cast<uint32_t>(f32_to_fp8_e4m3_pos(7.5f / 512.0f)), 0x08u);
  ASSERT_TRUE(fp8_e4m3_to_f32(f32_to_fp8_e4m3_pos(7.5f / 512.0f)) == (8.0f / 512.0f));
  ASSERT_EQ(static_cast<uint32_t>(f32_to_fp8_e4m3_pos(7.0f / 512.0f)), 0x07u);

  // 2. End-to-end NVFP4 prepare -> decode split+reduce & prefill vs CPU dequantized NVFP4 oracle
  const auto qg = rand_f32(static_cast<size_t>(T) * 2u * NQH * HD, 5001u, -0.5f, 0.5f);
  const auto k = rand_f32(static_cast<size_t>(T) * NKVH * HD, 5002u, -0.5f, 0.5f);
  const auto v = rand_f32(static_cast<size_t>(T) * NKVH * HD, 5003u, -0.5f, 0.5f);
  const auto q_norm = rand_f32(HD, 5004u, 0.8f, 1.2f);
  const auto k_norm = rand_f32(HD, 5005u, 0.8f, 1.2f);

  std::vector<float> q_out(static_cast<size_t>(T) * NQH * HD, 0.0f);
  std::vector<float> g_out(static_cast<size_t>(T) * NQH * HD, 0.0f);
  std::vector<uint8_t> k_nvfp4(static_cast<size_t>(T) * NKVH * NVFP4_HEAD_BYTES, 0u);
  std::vector<uint8_t> v_nvfp4(static_cast<size_t>(T) * NKVH * NVFP4_HEAD_BYTES, 0u);

  cl_xmx::launch_nd(T * (NQH + NKVH), 1u, 64u, 16u, [&] {
    qsa_prepare_qkv_nvfp4_kernel(qg.data(), k.data(), v.data(), q_norm.data(), k_norm.data(),
                                 q_out.data(), g_out.data(), k_nvfp4.data(), v_nvfp4.data(),
                                 nullptr, 0u, 0u, T, NQH, NKVH, HD, ROT, THETA, EPS);
  });

  // Dequantize NVFP4 KV on CPU and compute exact CPU attention oracle
  auto deq_nvfp4 = [](const uint8_t* row) {
    std::vector<float> out(HD);
    const uint8_t* scales = row + 128u;
    for (uint32_t g = 0; g < 16u; ++g) {
      const float sc = fp8_e4m3_to_f32(scales[g]);
      for (uint32_t i = 0; i < 8u; ++i) {
        const uint8_t packed = row[g * 8u + i];
        out[g * 16u + i * 2u + 0u] = sc * nvfp4_e2m1_decode(packed & 0xFu);
        out[g * 16u + i * 2u + 1u] = sc * nvfp4_e2m1_decode(packed >> 4);
      }
    }
    return out;
  };
  std::vector<float> ref_gat(static_cast<size_t>(T) * NQH * HD, 0.0f);
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t h = 0; h < NQH; ++h) {
      const float* qh = q_out.data() + (static_cast<size_t>(t) * NQH + h) * HD;
      const float* gh = g_out.data() + (static_cast<size_t>(t) * NQH + h) * HD;
      std::vector<float> scores(t + 1u, 0.0f);
      float mx = -1e30f;
      for (uint32_t p = 0; p <= t; ++p) {
        const auto kp = deq_nvfp4(k_nvfp4.data() + static_cast<size_t>(p) * NVFP4_HEAD_BYTES);
        double d = 0.0;
        for (uint32_t i = 0; i < HD; ++i) d += static_cast<double>(qh[i]) * kp[i];
        scores[p] = static_cast<float>(d) * scale;
        mx = std::fmax(mx, scores[p]);
      }
      double lsum = 0.0;
      std::vector<double> acc(HD, 0.0);
      for (uint32_t p = 0; p <= t; ++p) {
        const double w = std::exp(static_cast<double>(scores[p] - mx));
        lsum += w;
        const auto vp = deq_nvfp4(v_nvfp4.data() + static_cast<size_t>(p) * NVFP4_HEAD_BYTES);
        for (uint32_t i = 0; i < HD; ++i) acc[i] += w * vp[i];
      }
      float* dst = ref_gat.data() + (static_cast<size_t>(t) * NQH + h) * HD;
      for (uint32_t i = 0; i < HD; ++i) {
        dst[i] = static_cast<float>(acc[i] / lsum) * sigmoid_f(gh[i]);
      }
    }
  }

  // Test NVFP4 Prefill kernel
  std::vector<float> pre_got(static_cast<size_t>(T) * NQH * HD, -99.0f);
  std::vector<float> gat_got(static_cast<size_t>(T) * NQH * HD, -99.0f);
  cl_xmx::launch_nd(T * NKVH, 1u, 64u, 8u, [&] {
    qsa_flash_prefill_nvfp4_kernel(q_out.data(), g_out.data(), k_nvfp4.data(), v_nvfp4.data(),
                                   nullptr, nullptr, nullptr, 0u, pre_got.data(), gat_got.data(),
                                   0u, T, NQH, NKVH, 4u, 0u, 0u);
  });
  float max_pre_diff = 0.0f;
  for (size_t i = 0; i < ref_gat.size(); ++i) {
    max_pre_diff = std::fmax(max_pre_diff, std::fabs(ref_gat[i] - gat_got[i]));
  }
  ASSERT_TRUE(max_pre_diff <= 1e-5f);

  // Test NVFP4 Decode Split+Reduce at last token (pos0 = T - 1, T = 1)
  const uint32_t num_splits = 4u;
  const size_t sl = static_cast<size_t>(NQH) * num_splits;
  std::vector<float> dacc(sl * HD, 0.0f);
  std::vector<float2> dml(sl, float2(0.0f, 0.0f));
  std::vector<float> dpre(NQH * HD, 0.0f), dgat(NQH * HD, -99.0f);
  const float* q_last = q_out.data() + static_cast<size_t>(T - 1u) * NQH * HD;
  const float* g_last = g_out.data() + static_cast<size_t>(T - 1u) * NQH * HD;
  cl_xmx::launch_nd(NKVH * num_splits, 1u, 64u, 8u, [&] {
    qsa_flash_decode_gqa8_split_nvfp4_kernel(q_last, k_nvfp4.data(), v_nvfp4.data(), nullptr,
                                             nullptr, 0u, dacc.data(), dml.data(), T - 1u, 1u, NQH,
                                             NKVH, num_splits, 0u);
  });
  cl_xmx::launch_nd(NQH * 2u, 1u, 64u, 16u, [&] {
    qsa_flash_decode_gqa8_reduce_kernel(dacc.data(), dml.data(), g_last, dpre.data(), dgat.data(),
                                        1u, NQH, num_splits);
  });
  float max_dec_diff = 0.0f;
  const float* ref_last = ref_gat.data() + static_cast<size_t>(T - 1u) * NQH * HD;
  for (uint32_t i = 0; i < NQH * HD; ++i) {
    max_dec_diff = std::fmax(max_dec_diff, std::fabs(ref_last[i] - dgat[i]));
  }
  ASSERT_TRUE(max_dec_diff <= 1e-5f);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
