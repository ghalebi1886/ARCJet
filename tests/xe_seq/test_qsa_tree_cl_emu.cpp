// Ticket 45a -- host multi-threaded OpenCL-C-as-C++ execution of the PRODUCTION TreeWY QSA
// kernels (`qsa_prepare_qkv_tree_*`, `qsa_indexer_q_kraw_tree_fused_kernel`,
// `qsa_indexer_scores_tree_kernel`, `qsa_indexer_select_tree_from_scores_kernel`,
// `qsa_flash_decode_gqa8_split_tree_*`, `qsa_flash_decode_sg16_tree_*`, and
// `qsa_tree_kv_compact_kernel`) on both FP16 and Q8g32 KV layouts against sequential linear
// per-branch execution.

#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "cl_xmx_cpu_shim.h"

// Inline helpers from qsa_fused.cl used by the extracted kernels:
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float u16_to_f32(ushort h) { return (float)as_half(h); }
inline ushort f32_to_u16(float f) { return as_ushort((half)f); }

inline float wg_reduce_sum_64_sg16(float val, float* sg_sums) {
  val = sub_group_reduce_add(val);
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  if (sg_lid == 0u) sg_sums[sg_id] = val;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float partial = (sg_lid < 4u) ? sg_sums[sg_lid] : 0.0f;
  const float total = sub_group_reduce_add(partial);
  barrier(CLK_LOCAL_MEM_FENCE);
  return total;
}

inline void rope_neox_pair(float x0, float x1, uint j, uint rotary_dim, uint pos, float rope_theta,
                           float* o0, float* o1) {
  const float exp_arg = -2.0f * (float)j / (float)rotary_dim;
  const float freq = powr(rope_theta, exp_arg);
  const float angle = (float)pos * freq;
  float c;
  const float s = sincos(angle, &c);
  *o0 = fma(x0, c, -x1 * s);
  *o1 = fma(x0, s, x1 * c);
}

inline uint float_to_sortable_u32(float f) {
  const uint bits = as_uint(f + 0.0f);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

inline float qk_dot_slm_u32(const uint* k_row, float2 q0, float2 q1, float2 q2, float2 q3,
                            float2 q4, float2 q5, float2 q6, float2 q7) {
  const uint4 kb0 = intel_sub_group_block_read4(k_row);
  float2 kf = convert_float2(as_half2(kb0.x));
  float p0 = fma(q0.x, kf.x, q0.y * kf.y);
  kf = convert_float2(as_half2(kb0.y));
  float p1 = fma(q1.x, kf.x, q1.y * kf.y);
  kf = convert_float2(as_half2(kb0.z));
  p0 = fma(q2.x, kf.x, fma(q2.y, kf.y, p0));
  kf = convert_float2(as_half2(kb0.w));
  p1 = fma(q3.x, kf.x, fma(q3.y, kf.y, p1));
  const uint4 kb1 = intel_sub_group_block_read4(k_row + 64u);
  kf = convert_float2(as_half2(kb1.x));
  p0 = fma(q4.x, kf.x, fma(q4.y, kf.y, p0));
  kf = convert_float2(as_half2(kb1.y));
  p1 = fma(q5.x, kf.x, fma(q5.y, kf.y, p1));
  kf = convert_float2(as_half2(kb1.z));
  p0 = fma(q6.x, kf.x, fma(q6.y, kf.y, p0));
  kf = convert_float2(as_half2(kb1.w));
  p1 = fma(q7.x, kf.x, fma(q7.y, kf.y, p1));
  return sub_group_reduce_add(p0 + p1);
}

inline float q8g32_sanitize_f32(float v) {
  if (isnan(v)) return 0.0f;
  return clamp(v, -65504.0f, 65504.0f);
}

inline void q8g32_store_group_sg16(float2 x, uint lane, uchar* dst_codes_grp, half2* dst_sm_slot) {
  x = float2(q8g32_sanitize_f32(x.x), q8g32_sanitize_f32(x.y));
  const float gmin = sub_group_reduce_min(fmin(x.x, x.y));
  const float gmax = sub_group_reduce_max(fmax(x.x, x.y));
  const float raw_scale = clamp((gmax - gmin) * (1.0f / 255.0f), 0.0f, 65504.0f);
  const half h_min = (half)gmin;
  const half h_scale = (half)raw_scale;
  const float f_min = (float)h_min;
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

inline float qk_dot_q8g32_slm(const uint* k_row, uint g_half, float4 q0, float4 q1, float4 q2,
                              float4 q3) {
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

inline ushort unpack_qsa_tree_anc16(uint anc_lo0, uint anc_lo1, uint anc_lo2, uint anc_lo3,
                                    uint anc_hi0, uint anc_hi1, uint anc_hi2, uint anc_hi3,
                                    uint idx) {
  uint w = 0u;
  switch (idx >> 1) {
    case 0u: w = anc_lo0; break;
    case 1u: w = anc_lo1; break;
    case 2u: w = anc_lo2; break;
    case 3u: w = anc_lo3; break;
    case 4u: w = anc_hi0; break;
    case 5u: w = anc_hi1; break;
    case 6u: w = anc_hi2; break;
    default: w = anc_hi3; break;
  }
  return (ushort)(((idx & 1u) != 0u) ? (w >> 16) : (w & 0xFFFFu));
}

#include "qsa_tree_kernels.inc"

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.6f, float hi = 0.6f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

struct TreeFixture12 {
  static constexpr uint32_t B_active = 10u;
  static constexpr uint32_t B_padded = 12u;  // Padded to XMX B=12 with 2 zero-mask dummy rows!
  // 0 (root) -> [1 -> 2 -> 3] (primary), [4 -> 5] (secondary), [6 -> 7 -> 8 -> 9] (Suffix)
  int parent[16] = {-1, 0, 1, 2, 0, 4, 0, 6, 7, 8, -1, -1, -1, -1, -1, -1};
  uint16_t anc[16] = {};
  uint32_t anc_packed[8] = {};

  TreeFixture12() {
    anc[0] = 1u;
    for (uint32_t i = 1u; i < B_active; ++i) {
      anc[i] = static_cast<uint16_t>(anc[parent[i]] | (1u << i));
    }
    // Dummy padded rows [10, 11] keep anc[10] = anc[11] = 0u!
    for (uint32_t k = 0u; k < 8u; ++k) {
      anc_packed[k] = static_cast<uint32_t>(anc[2u * k]) |
                      (static_cast<uint32_t>(anc[2u * k + 1u]) << 16u);
    }
  }

  std::vector<uint32_t> path_to(uint32_t node) const {
    std::vector<uint32_t> rev;
    int cur = static_cast<int>(node);
    while (cur >= 0) {
      rev.push_back(static_cast<uint32_t>(cur));
      cur = parent[cur];
    }
    return std::vector<uint32_t>(rev.rbegin(), rev.rend());
  }
};

void pack_path(const std::vector<uint32_t>& path, uint32_t* out_lo, uint32_t* out_hi) {
  uint32_t lo = 0u, hi = 0u;
  for (size_t s = 0; s < path.size() && s < 16u; ++s) {
    const uint32_t nib = path[s] & 0xFu;
    if (s < 8u) lo |= (nib << (4u * static_cast<uint32_t>(s)));
    else hi |= (nib << (4u * static_cast<uint32_t>(s - 8u)));
  }
  *out_lo = lo;
  *out_hi = hi;
}

float max_abs_diff(const float* a, const float* b, size_t n) {
  float m = 0.0f;
  for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

void run_qsa_tree_case(bool is_q8g32, uint32_t head_dim, uint32_t pos0, uint32_t indexer_budget,
                       uint32_t seed) {
  const TreeFixture12 tf;
  constexpr uint32_t QH = 16u;
  constexpr uint32_t KVH = 2u;
  constexpr uint32_t IQH = 4u;
  constexpr uint32_t IHD = 128u;
  constexpr uint32_t KPOOL = 4u;
  const uint32_t ROT = head_dim / 4u;
  constexpr float THETA = 1000000.0f;
  constexpr float EPS = 1e-6f;
  constexpr uint32_t B = TreeFixture12::B_padded;
  const uint32_t max_seq = pos0 + B + 8u;
  const uint32_t q_dim = QH * head_dim;
  const uint32_t kv_dim = KVH * head_dim;
  const uint32_t num_groups = head_dim >> 5;
  const uint32_t q8_head_bytes = head_dim + num_groups * 4u;
  const uint32_t kv_row_bytes = is_q8g32 ? (KVH * q8_head_bytes) : (kv_dim * 2u);
  const uint32_t kv_row_u32 = kv_row_bytes / 4u;

  // Prefix + tree inputs
  const std::vector<float> pre_qg = rand_f32(static_cast<size_t>(pos0) * 2u * q_dim, seed + 1u);
  const std::vector<float> pre_k = rand_f32(static_cast<size_t>(pos0) * kv_dim, seed + 2u);
  const std::vector<float> pre_v = rand_f32(static_cast<size_t>(pos0) * kv_dim, seed + 3u);
  const std::vector<float> pre_iq = rand_f32(static_cast<size_t>(pos0) * IQH * IHD, seed + 4u);
  const std::vector<float> pre_ik = rand_f32(static_cast<size_t>(pos0) * IHD, seed + 5u);

  const std::vector<float> tree_qg = rand_f32(static_cast<size_t>(B) * 2u * q_dim, seed + 6u);
  const std::vector<float> tree_k = rand_f32(static_cast<size_t>(B) * kv_dim, seed + 7u);
  const std::vector<float> tree_v = rand_f32(static_cast<size_t>(B) * kv_dim, seed + 8u);
  const std::vector<float> tree_iq = rand_f32(static_cast<size_t>(B) * IQH * IHD, seed + 9u);
  const std::vector<float> tree_ik = rand_f32(static_cast<size_t>(B) * IHD, seed + 10u);

  const std::vector<float> q_norm = rand_f32(head_dim, seed + 11u, 0.5f, 1.5f);
  const std::vector<float> k_norm = rand_f32(head_dim, seed + 12u, 0.5f, 1.5f);
  const std::vector<float> iq_norm = rand_f32(IHD, seed + 13u, 0.5f, 1.5f);
  const std::vector<float> ik_norm = rand_f32(IHD, seed + 14u, 0.5f, 1.5f);

  // Build committed prefix caches [0 .. pos0 - 1] using production linear kernels
  std::vector<uint8_t> base_k_cache(static_cast<size_t>(max_seq) * kv_row_bytes, 0u);
  std::vector<uint8_t> base_v_cache(static_cast<size_t>(max_seq) * kv_row_bytes, 0u);
  std::vector<uint16_t> base_ik_raw(static_cast<size_t>(max_seq) * IHD, 0u);
  std::vector<uint16_t> base_ik_pool(static_cast<size_t>((max_seq / KPOOL) + 2u) * IHD, 0u);

  {
    std::vector<float> pre_q_out(static_cast<size_t>(pos0) * q_dim, 0.0f);
    std::vector<float> pre_g_out(static_cast<size_t>(pos0) * q_dim, 0.0f);
    std::vector<float> pre_iq_out(static_cast<size_t>(pos0) * IQH * IHD, 0.0f);
    if (is_q8g32) {
      cl_xmx::launch_nd(pos0 * (QH + KVH), 1u, 64u, 16u, [&] {
        qsa_prepare_qkv_q8g32_kernel(pre_qg.data(), pre_k.data(), pre_v.data(), q_norm.data(),
                                     k_norm.data(), pre_q_out.data(), pre_g_out.data(),
                                     base_k_cache.data(), base_v_cache.data(), nullptr, nullptr, 0u,
                                     pos0, QH, KVH, head_dim, ROT, THETA, EPS);
      });
    } else {
      cl_xmx::launch_nd(pos0 * (QH + KVH), 1u, 64u, 16u, [&] {
        qsa_prepare_qkv_fused_kernel(
            pre_qg.data(), pre_k.data(), pre_v.data(), q_norm.data(), k_norm.data(),
            pre_q_out.data(), pre_g_out.data(), reinterpret_cast<ushort*>(base_k_cache.data()),
            reinterpret_cast<ushort*>(base_v_cache.data()), nullptr, nullptr, 0u, pos0, QH, KVH,
            head_dim, ROT, THETA, EPS);
      });
    }
    cl_xmx::launch_nd(pos0 * (IQH + 1u), 1u, 64u, 16u, [&] {
      qsa_indexer_q_kraw_fused_kernel(pre_iq.data(), pre_ik.data(), iq_norm.data(),
                                      pre_iq_out.data(), base_ik_raw.data(), 0u, pos0, IQH, IHD,
                                      ROT, THETA, EPS);
    });
    const uint32_t pre_pools = pos0 / KPOOL;
    if (pre_pools > 0u) {
      cl_xmx::launch_nd(pre_pools, 1u, 64u, 16u, [&] {
        qsa_indexer_k_pool_kernel(base_ik_raw.data(), ik_norm.data(), base_ik_pool.data(), 0u,
                                  pre_pools, IHD, ROT, THETA, KPOOL, EPS);
      });
    }
  }

  // Run ONE batched TreeWY QSA pass over all B=12 nodes (10 active + 2 padded dummy rows)
  std::vector<uint8_t> tree_k_cache = base_k_cache;
  std::vector<uint8_t> tree_v_cache = base_v_cache;
  std::vector<uint16_t> tree_ik_raw = base_ik_raw;
  std::vector<uint16_t> tree_ik_pool = base_ik_pool;
  std::vector<float> tree_q(static_cast<size_t>(B) * q_dim, 0.0f);
  std::vector<float> tree_gate(static_cast<size_t>(B) * q_dim, 0.0f);
  std::vector<float> tree_iq_out(static_cast<size_t>(B) * IQH * IHD, 0.0f);

  if (is_q8g32) {
    cl_xmx::launch_nd(B * (QH + KVH), 1u, 64u, 16u, [&] {
      qsa_prepare_qkv_tree_q8g32_kernel(
          tree_qg.data(), tree_k.data(), tree_v.data(), q_norm.data(), k_norm.data(), tree_q.data(),
          tree_gate.data(), tree_k_cache.data(), tree_v_cache.data(), nullptr, nullptr, pos0, B, QH,
          KVH, head_dim, ROT, THETA, EPS, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
          tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
    });
  } else {
    cl_xmx::launch_nd(B * (QH + KVH), 1u, 64u, 16u, [&] {
      qsa_prepare_qkv_tree_fused_kernel(
          tree_qg.data(), tree_k.data(), tree_v.data(), q_norm.data(), k_norm.data(), tree_q.data(),
          tree_gate.data(), reinterpret_cast<ushort*>(tree_k_cache.data()),
          reinterpret_cast<ushort*>(tree_v_cache.data()), nullptr, nullptr, pos0, B, QH, KVH,
          head_dim, ROT, THETA, EPS, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
          tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
    });
  }

  // Note: qsa_indexer_k_pool_kernel is INTENTIONALLY SKIPPED during tree verify (Requirement 2)!
  cl_xmx::launch_nd(B * (IQH + 1u), 1u, 64u, 16u, [&] {
    qsa_indexer_q_kraw_tree_fused_kernel(
        tree_iq.data(), tree_ik.data(), iq_norm.data(), tree_iq_out.data(), tree_ik_raw.data(),
        pos0, B, IQH, IHD, ROT, THETA, EPS, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
        tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
  });

  const bool use_mask = ((pos0 / KPOOL) > (indexer_budget / KPOOL));
  const uint32_t seq_stride = pos0 + B;
  const uint32_t pool_stride = (seq_stride / KPOOL) + 1u;
  std::vector<float> idx_scores(static_cast<size_t>(B) * pool_stride, 0.0f);
  std::vector<uint8_t> visible_mask(static_cast<size_t>(B) * seq_stride, 0u);
  if (use_mask) {
    cl_xmx::launch_nd(B * 4u, 1u, 64u, 16u, [&] {
      qsa_indexer_scores_tree_kernel(tree_iq_out.data(), tree_ik_pool.data(), idx_scores.data(),
                                     pos0, B, IQH, IHD, KPOOL, indexer_budget);
    });
    cl_xmx::launch_nd(B, 1u, 256u, 16u, [&] {
      qsa_indexer_select_tree_from_scores_kernel(idx_scores.data(), visible_mask.data(), pos0, B,
                                                 KPOOL, indexer_budget);
    });
  }

  std::vector<float> tree_attn_gated(static_cast<size_t>(B) * q_dim, 0.0f);
  if (head_dim == 256u) {
    constexpr uint32_t splits = 2u;
    const uint32_t q_chunks = ((QH / KVH) + 7u) >> 3;
    const uint32_t split_wgs = B * KVH * q_chunks * splits;
    std::vector<float> split_acc(static_cast<size_t>(B) * QH * splits * 256u, 0.0f);
    std::vector<float2> split_ml(static_cast<size_t>(B) * QH * splits, float2(0.0f));
    if (is_q8g32) {
      cl_xmx::launch_nd(split_wgs, 1u, 128u, 16u, [&] {
        qsa_flash_decode_gqa8_split_tree_q8g32_kernel(
            tree_q.data(), tree_k_cache.data(), tree_v_cache.data(), visible_mask.data(),
            split_acc.data(), split_ml.data(), pos0, B, QH, KVH, splits, use_mask ? 1u : 0u,
            tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2], tf.anc_packed[3],
            tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
      });
    } else {
      cl_xmx::launch_nd(split_wgs, 1u, 128u, 16u, [&] {
        qsa_flash_decode_gqa8_split_tree_kernel(
            tree_q.data(), reinterpret_cast<const half*>(tree_k_cache.data()),
            reinterpret_cast<const half*>(tree_v_cache.data()), visible_mask.data(),
            split_acc.data(), split_ml.data(), pos0, B, QH, KVH, splits, use_mask ? 1u : 0u,
            tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2], tf.anc_packed[3],
            tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
      });
    }
    cl_xmx::launch_nd(B * QH * 2u, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(split_acc.data(), split_ml.data(), tree_gate.data(),
                                          nullptr, tree_attn_gated.data(), B, QH, splits);
    });
  } else {
    if (is_q8g32) {
      cl_xmx::launch_nd(B * QH, 1u, 16u, 16u, [&] {
        qsa_flash_decode_sg16_tree_q8g32_kernel(
            tree_q.data(), tree_gate.data(), tree_k_cache.data(), tree_v_cache.data(),
            visible_mask.data(), nullptr, tree_attn_gated.data(), pos0, B, QH, KVH, head_dim,
            use_mask ? 1u : 0u, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
            tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6],
            tf.anc_packed[7]);
      });
    } else {
      cl_xmx::launch_nd(B * QH, 1u, 16u, 16u, [&] {
        qsa_flash_decode_sg16_tree_kernel(
            tree_q.data(), tree_gate.data(), reinterpret_cast<const half*>(tree_k_cache.data()),
            reinterpret_cast<const half*>(tree_v_cache.data()), visible_mask.data(), nullptr,
            tree_attn_gated.data(), pos0, B, QH, KVH, head_dim, use_mask ? 1u : 0u,
            tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2], tf.anc_packed[3],
            tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
      });
    }
  }

  // Compare EVERY active tree node (0..B_active-1) against an independent sequential linear branch
  // starting from a clean clone of the prefix caches, AND verify post-accept KV + idx_k_raw
  // compaction + k_pool update!
  for (uint32_t node = 0u; node < TreeFixture12::B_active; ++node) {
    const std::vector<uint32_t> path = tf.path_to(node);
    const uint32_t plen = static_cast<uint32_t>(path.size());

    std::vector<uint8_t> ref_k = base_k_cache;
    std::vector<uint8_t> ref_v = base_v_cache;
    std::vector<uint16_t> ref_ikr = base_ik_raw;
    std::vector<uint16_t> ref_ikp = base_ik_pool;
    std::vector<float> ref_out(q_dim, 0.0f);

    // Gather linear branch inputs along root-to-node path
    std::vector<float> lin_qg(static_cast<size_t>(plen) * 2u * q_dim);
    std::vector<float> lin_k(static_cast<size_t>(plen) * kv_dim);
    std::vector<float> lin_v(static_cast<size_t>(plen) * kv_dim);
    std::vector<float> lin_iq(static_cast<size_t>(plen) * IQH * IHD);
    std::vector<float> lin_ik(static_cast<size_t>(plen) * IHD);
    for (uint32_t s = 0u; s < plen; ++s) {
      const uint32_t u = path[s];
      std::memcpy(lin_qg.data() + static_cast<size_t>(s) * 2u * q_dim,
                  tree_qg.data() + static_cast<size_t>(u) * 2u * q_dim,
                  2u * q_dim * sizeof(float));
      std::memcpy(lin_k.data() + static_cast<size_t>(s) * kv_dim,
                  tree_k.data() + static_cast<size_t>(u) * kv_dim, kv_dim * sizeof(float));
      std::memcpy(lin_v.data() + static_cast<size_t>(s) * kv_dim,
                  tree_v.data() + static_cast<size_t>(u) * kv_dim, kv_dim * sizeof(float));
      std::memcpy(lin_iq.data() + static_cast<size_t>(s) * IQH * IHD,
                  tree_iq.data() + static_cast<size_t>(u) * IQH * IHD,
                  IQH * IHD * sizeof(float));
      std::memcpy(lin_ik.data() + static_cast<size_t>(s) * IHD,
                  tree_ik.data() + static_cast<size_t>(u) * IHD, IHD * sizeof(float));
    }

    std::vector<float> lin_q(static_cast<size_t>(plen) * q_dim, 0.0f);
    std::vector<float> lin_gate(static_cast<size_t>(plen) * q_dim, 0.0f);
    std::vector<float> lin_iq_out(static_cast<size_t>(plen) * IQH * IHD, 0.0f);
    if (is_q8g32) {
      cl_xmx::launch_nd(plen * (QH + KVH), 1u, 64u, 16u, [&] {
        qsa_prepare_qkv_q8g32_kernel(lin_qg.data(), lin_k.data(), lin_v.data(), q_norm.data(),
                                     k_norm.data(), lin_q.data(), lin_gate.data(), ref_k.data(),
                                     ref_v.data(), nullptr, nullptr, pos0, plen, QH, KVH, head_dim,
                                     ROT, THETA, EPS);
      });
    } else {
      cl_xmx::launch_nd(plen * (QH + KVH), 1u, 64u, 16u, [&] {
        qsa_prepare_qkv_fused_kernel(
            lin_qg.data(), lin_k.data(), lin_v.data(), q_norm.data(), k_norm.data(), lin_q.data(),
            lin_gate.data(), reinterpret_cast<ushort*>(ref_k.data()),
            reinterpret_cast<ushort*>(ref_v.data()), nullptr, nullptr, pos0, plen, QH, KVH,
            head_dim, ROT, THETA, EPS);
      });
    }
    cl_xmx::launch_nd(plen * (IQH + 1u), 1u, 64u, 16u, [&] {
      qsa_indexer_q_kraw_fused_kernel(lin_iq.data(), lin_ik.data(), iq_norm.data(),
                                      lin_iq_out.data(), ref_ikr.data(), pos0, plen, IQH, IHD, ROT,
                                      THETA, EPS);
    });

    // Note: during verify, committed-prefix mask uses pools < pos0/KPOOL; test attention output
    // equivalence at the node (step plen - 1):
    std::vector<uint8_t> lin_mask(static_cast<size_t>(plen) * (pos0 + plen), 1u);
    if (use_mask) {
      // Score & select over committed pools [0 .. pos0/KPOOL), keeping unpooled tail + in-branch [pos0..pos0+s] visible
      const uint32_t lin_pstride = ((pos0 + plen) / KPOOL) + 1u;
      std::vector<float> lin_sc(static_cast<size_t>(plen) * lin_pstride, 0.0f);
      cl_xmx::launch_nd(plen * 4u, 1u, 64u, 16u, [&] {
        qsa_indexer_scores_tree_kernel(lin_iq_out.data(), ref_ikp.data(), lin_sc.data(), pos0, plen,
                                       IQH, IHD, KPOOL, indexer_budget);
      });
      cl_xmx::launch_nd(plen, 1u, 256u, 16u, [&] {
        qsa_indexer_select_tree_from_scores_kernel(lin_sc.data(), lin_mask.data(), pos0, plen,
                                                   KPOOL, indexer_budget);
      });
      for (uint32_t s = 0u; s < plen; ++s) {
        for (uint32_t j = 0u; j <= s; ++j) {
          lin_mask[static_cast<size_t>(s) * (pos0 + plen) + pos0 + j] = 1u;
        }
      }
    }

    std::vector<float> lin_attn(static_cast<size_t>(plen) * q_dim, 0.0f);
    if (head_dim == 256u) {
      constexpr uint32_t splits = 2u;
      const uint32_t q_chunks = ((QH / KVH) + 7u) >> 3;
      std::vector<float> s_acc(static_cast<size_t>(plen) * QH * splits * 256u, 0.0f);
      std::vector<float2> s_ml(static_cast<size_t>(plen) * QH * splits, float2(0.0f));
      if (is_q8g32) {
        cl_xmx::launch_nd(plen * KVH * q_chunks * splits, 1u, 128u, 16u, [&] {
          qsa_flash_decode_gqa8_split_q8g32_kernel(
              lin_q.data(), ref_k.data(), ref_v.data(), lin_mask.data(), s_acc.data(), s_ml.data(),
              pos0, plen, QH, KVH, splits, use_mask ? 1u : 0u);
        });
      } else {
        cl_xmx::launch_nd(plen * KVH * q_chunks * splits, 1u, 128u, 16u, [&] {
          qsa_flash_decode_gqa8_split_kernel(
              lin_q.data(), reinterpret_cast<const half*>(ref_k.data()),
              reinterpret_cast<const half*>(ref_v.data()), lin_mask.data(), s_acc.data(),
              s_ml.data(), pos0, plen, QH, KVH, splits, use_mask ? 1u : 0u);
        });
      }
      cl_xmx::launch_nd(plen * QH * 2u, 1u, 64u, 16u, [&] {
        qsa_flash_decode_gqa8_reduce_kernel(s_acc.data(), s_ml.data(), lin_gate.data(), nullptr,
                                            lin_attn.data(), plen, QH, splits);
      });
    } else {
      if (is_q8g32) {
        cl_xmx::launch_nd(plen * QH, 1u, 16u, 16u, [&] {
          qsa_flash_decode_sg16_q8g32_kernel(
              lin_q.data(), lin_gate.data(), ref_k.data(), ref_v.data(), lin_mask.data(), nullptr,
              lin_attn.data(), pos0, plen, QH, KVH, head_dim, use_mask ? 1u : 0u);
        });
      } else {
        cl_xmx::launch_nd(plen * QH, 1u, 16u, 16u, [&] {
          qsa_flash_decode_sg16_kernel(
              lin_q.data(), lin_gate.data(), reinterpret_cast<const half*>(ref_k.data()),
              reinterpret_cast<const half*>(ref_v.data()), lin_mask.data(), nullptr,
              lin_attn.data(), pos0, plen, QH, KVH, head_dim, use_mask ? 1u : 0u);
        });
      }
    }

    const float diff = max_abs_diff(tree_attn_gated.data() + static_cast<size_t>(node) * q_dim,
                                    lin_attn.data() + static_cast<size_t>(plen - 1u) * q_dim,
                                    q_dim);
    ASSERT_TRUE(diff < 1e-5f);

    // Complete linear reference k_pool for [pos0/KPOOL .. (pos0 + plen)/KPOOL)
    const uint32_t first_pool = pos0 / KPOOL;
    const uint32_t new_pools = ((pos0 + plen) / KPOOL) - first_pool;
    if (new_pools > 0u) {
      cl_xmx::launch_nd(new_pools, 1u, 64u, 16u, [&] {
        qsa_indexer_k_pool_kernel(ref_ikr.data(), ik_norm.data(), ref_ikp.data(), first_pool,
                                  new_pools, IHD, ROT, THETA, KPOOL, EPS);
      });
    }

    // Post-accept ascending KV + idx_k_raw compaction + k_pool update on a clone of tree caches!
    uint32_t path_lo = 0u, path_hi = 0u;
    pack_path(path, &path_lo, &path_hi);
    std::vector<uint8_t> cmp_k = tree_k_cache;
    std::vector<uint8_t> cmp_v = tree_v_cache;
    std::vector<uint16_t> cmp_ikr = tree_ik_raw;
    std::vector<uint16_t> cmp_ikp = tree_ik_pool;
    const uint32_t max_cols = std::max(kv_row_u32, IHD);
    const uint32_t cmp_wgs = (max_cols + 63u) / 64u;
    cl_xmx::launch_nd(cmp_wgs, 1u, 64u, 16u, [&] {
      qsa_tree_kv_compact_kernel(reinterpret_cast<uint*>(cmp_k.data()),
                                 reinterpret_cast<uint*>(cmp_v.data()), cmp_ikr.data(), pos0,
                                 path_lo, path_hi, plen, kv_row_u32, IHD);
    });
    if (new_pools > 0u) {
      cl_xmx::launch_nd(new_pools, 1u, 64u, 16u, [&] {
        qsa_indexer_k_pool_kernel(cmp_ikr.data(), ik_norm.data(), cmp_ikp.data(), first_pool,
                                  new_pools, IHD, ROT, THETA, KPOOL, EPS);
      });
    }

    // Rows [0 .. pos0 + plen - 1] of K, V, idx_k_raw and completed pools [0 .. (pos0 + plen)/KPOOL - 1]
    // MUST BE BITWISE IDENTICAL to sequential linear decode!
    ASSERT_EQ(std::memcmp(cmp_k.data(), ref_k.data(), static_cast<size_t>(pos0 + plen) * kv_row_bytes), 0);
    ASSERT_EQ(std::memcmp(cmp_v.data(), ref_v.data(), static_cast<size_t>(pos0 + plen) * kv_row_bytes), 0);
    ASSERT_EQ(std::memcmp(cmp_ikr.data(), ref_ikr.data(),
                          static_cast<size_t>(pos0 + plen) * IHD * sizeof(uint16_t)),
              0);
    const uint32_t total_valid_pools = (pos0 + plen) / KPOOL;
    ASSERT_EQ(std::memcmp(cmp_ikp.data(), ref_ikp.data(),
                          static_cast<size_t>(total_valid_pools) * IHD * sizeof(uint16_t)),
              0);
  }
}

}  // namespace

ARCJET_TEST(qsa_tree_cl_emu_fp16_gqa8_hd256_unpruned_and_compaction) {
  run_qsa_tree_case(/*is_q8g32=*/false, /*head_dim=*/256u, /*pos0=*/13u, /*indexer_budget=*/2048u, 1001u);
}

ARCJET_TEST(qsa_tree_cl_emu_q8g32_gqa8_hd256_unpruned_and_compaction) {
  run_qsa_tree_case(/*is_q8g32=*/true, /*head_dim=*/256u, /*pos0=*/13u, /*indexer_budget=*/2048u, 2002u);
}

ARCJET_TEST(qsa_tree_cl_emu_sparse_indexer_unaligned_tail_fp16_and_q8g32) {
  // pos0 = 38 (38 % 4 == 2 unpooled tail [36, 37]!), budget = 16 (4 pools selected out of 9)
  run_qsa_tree_case(/*is_q8g32=*/false, /*head_dim=*/256u, /*pos0=*/38u, /*indexer_budget=*/16u, 3003u);
  run_qsa_tree_case(/*is_q8g32=*/true, /*head_dim=*/64u, /*pos0=*/38u, /*indexer_budget=*/16u, 4004u);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
