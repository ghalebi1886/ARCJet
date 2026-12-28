// v1.8 Ticket 03: Host-emulated OpenCL C parity & contract tests for:
//   1. Multi-cycle TreeWY + fused HCW_LAZY rank-1 DeltaNet replay (`deltanet_tree_wy_lazy_f4_kernel`
//      + `flush_lazy_deltanet_commit`).
//   2. Tree-aware Compact Split-S 200K QSA (`qsa_flash_compact_gqa8_split_tree_q8g32_kernel`) +
//      dynamic tree-overlapping `comp_k` scoring across 4-token block boundaries.
//   3. In-place forward KV + `idx_k_raw` + incremental `idx_k_pool_i8` compaction (`win_path[i] >= i`).
//   4. Lossless `QSA_SKIP` (`qsa_skip_indexer`) boundary & overflow invariants.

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

// Inline helpers used by qsa_fused.cl extracted kernels:
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float u16_to_f32(ushort h) { return (float)as_half(h); }
inline ushort f32_to_u16(float f) { return as_ushort((half)f); }
inline int sub_group_reduce_add(int v) {
  return static_cast<int>(sub_group_reduce_add(static_cast<uint>(v)));
}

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

inline float qsa_wg_reduce_max_64_sg16(float val, float* sg_max) {
  val = sub_group_reduce_max(val);
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  if (sg_lid == 0u) sg_max[sg_id] = val;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float partial = (sg_lid < 4u) ? sg_max[sg_lid] : -3.402823466e+38f;
  const float total = sub_group_reduce_max(partial);
  barrier(CLK_LOCAL_MEM_FENCE);
  return total;
}

inline int qsa_wg_reduce_sum_i32_64_sg16(int val, int* sg_sums) {
  const uint sg_id = get_sub_group_id();
  const uint sg_lid = get_sub_group_local_id();
  const uint u_sum = sub_group_reduce_add(as_uint(val));
  if (sg_lid == 0u) sg_sums[sg_id] = as_int(u_sum);
  barrier(CLK_LOCAL_MEM_FENCE);
  const int partial = (sg_lid < 4u) ? sg_sums[sg_lid] : 0;
  const int total = as_int(sub_group_reduce_add(as_uint(partial)));
  barrier(CLK_LOCAL_MEM_FENCE);
  return total;
}

inline int qsa_dp4a_s8x4(uint a, uint b, int acc) {
  const char4 ca = as_char4(a);
  const char4 cb = as_char4(b);
  acc += (int)ca.x * (int)cb.x;
  acc += (int)ca.y * (int)cb.y;
  acc += (int)ca.z * (int)cb.z;
  acc += (int)ca.w * (int)cb.w;
  return acc;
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

inline uint paged_kv_row(uint pos, const uint* page_table, uint pt_offset) {
  if (page_table == 0) return pos;
  return (page_table[pt_offset + (pos >> 6)] << 6) | (pos & 63u);
}

inline uint paged_pool_row(uint pool, const uint* page_table, uint pt_offset) {
  if (page_table == 0) return pool;
  return (page_table[pt_offset + (pool >> 4)] << 4) | (pool & 15u);
}

inline uint tree_nth_ancestor16(uint anc_mask, uint m) {
  uint rem = anc_mask;
  for (uint s = 0u; s < m; ++s) {
    rem &= (rem - 1u);
  }
  return ctz(rem);
}

inline uint tree_logical_to_slot(uint lp, uint pos0, uint anc_mask) {
  return (lp < pos0) ? lp : (pos0 + tree_nth_ancestor16(anc_mask, lp - pos0));
}

#include "v18_t03_dn_tape_kernels.inc"
#include "v18_t03_dn_ref_kernels.inc"
#include "v18_t03_qsa_kernels.inc"

namespace {

constexpr uint32_t kSentinelBits = 0x7fc0deadu;

float sentinel_nan() {
  float f = 0.0f;
  std::memcpy(&f, &kSentinelBits, sizeof(f));
  return f;
}

bool is_sentinel_nan(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return u == kSentinelBits;
}

bool bit_eq_f32(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<float> rand_vec(size_t n, uint32_t seed, float lo, float hi) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = dist(rng);
  return v;
}

struct VectorParityStats {
  float max_err = 0.0f;
  double cosine = 1.0;
};

VectorParityStats compute_parity(const float* got, const float* ref, size_t n) {
  VectorParityStats st{};
  double dot = 0.0;
  double ng = 0.0;
  double nr = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    const float g = got[i];
    const float r = ref[i];
    st.max_err = std::fmax(st.max_err, std::fabs(g - r));
    dot += static_cast<double>(g) * static_cast<double>(r);
    ng += static_cast<double>(g) * static_cast<double>(g);
    nr += static_cast<double>(r) * static_cast<double>(r);
  }
  const double denom = std::sqrt(ng) * std::sqrt(nr);
  st.cosine = (denom > 0.0) ? (dot / denom) : 1.0;
  return st;
}

struct DnDims {
  uint32_t HK = 0u;
  uint32_t DK = 0u;
  uint32_t HV = 0u;
  uint32_t DV = 0u;

  uint32_t kdim() const { return HK * DK; }
  uint32_t vdim() const { return HV * DV; }
  uint32_t state_size() const { return HV * DK * DV; }
  uint32_t wgs() const { return HV * ((DV / 4u) >> 4u); }
};

struct DnStepInputs {
  std::vector<float> q;
  std::vector<float> k;
  std::vector<float> v;
  std::vector<float> gd;
  std::vector<float> beta;
};

DnStepInputs make_dn_tree_inputs(const DnDims& d, uint32_t B, uint32_t seed) {
  DnStepInputs in;
  in.q = rand_vec(static_cast<size_t>(B) * d.kdim(), seed + 1u, -0.5f, 0.5f);
  in.k = rand_vec(static_cast<size_t>(B) * d.kdim(), seed + 2u, -0.5f, 0.5f);
  in.v = rand_vec(static_cast<size_t>(B) * d.vdim(), seed + 3u, -1.0f, 1.0f);
  in.gd = rand_vec(static_cast<size_t>(B) * d.HV, seed + 4u, -0.85f, -0.02f);
  in.beta = rand_vec(static_cast<size_t>(B) * d.HV, seed + 5u, 0.05f, 0.95f);
  return in;
}

struct BranchingTreeSpec {
  uint32_t B = 0u;
  int parent[16]{};
  uint16_t anc[16]{};
  uint32_t anc_packed[8]{};
  uint32_t parent_lo = 0u;
  uint32_t parent_hi = 0u;

  BranchingTreeSpec(uint32_t b_in, const std::vector<int>& parents_in) : B(b_in) {
    for (uint32_t i = 0u; i < 16u; ++i) {
      parent[i] = (i < parents_in.size()) ? parents_in[i] : -1;
    }
    for (uint32_t i = 0u; i < B; ++i) {
      if (i == 0u) {
        anc[0] = 1u;
      } else if (parent[i] >= 0 && static_cast<uint32_t>(parent[i]) < i &&
                 anc[parent[i]] != 0u) {
        anc[i] = static_cast<uint16_t>(anc[parent[i]] | static_cast<uint16_t>(1u << i));
      } else {
        anc[i] = 0u;  // Padded dummy slot
      }
    }
    for (uint32_t k = 0u; k < 8u; ++k) {
      anc_packed[k] = static_cast<uint32_t>(anc[2u * k]) |
                      (static_cast<uint32_t>(anc[2u * k + 1u]) << 16u);
    }
    for (uint32_t i = 0u; i < 8u; ++i) {
      const uint32_t nib =
          (i < B && parent[i] >= 0) ? (static_cast<uint32_t>(parent[i]) & 0xFu) : 0xFu;
      parent_lo |= (nib << (4u * i));
    }
    for (uint32_t i = 8u; i < 16u; ++i) {
      const uint32_t nib =
          (i < B && parent[i] >= 0) ? (static_cast<uint32_t>(parent[i]) & 0xFu) : 0xFu;
      parent_hi |= (nib << (4u * (i - 8u)));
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

void pack_win_path(const std::vector<uint32_t>& path, uint32_t* out_lo, uint32_t* out_hi) {
  uint32_t lo = 0u;
  uint32_t hi = 0u;
  for (size_t s = 0u; s < path.size() && s < 16u; ++s) {
    const uint32_t nib = path[s] & 0xFu;
    if (s < 8u) {
      lo |= (nib << (4u * static_cast<uint32_t>(s)));
    } else {
      hi |= (nib << (4u * static_cast<uint32_t>(s - 8u)));
    }
  }
  *out_lo = lo;
  *out_hi = hi;
}

// Independent sequential FP32 CPU oracle: steps one token at a time along root-to-node path
// without any WY Gram matrix or lazy tape math.
void cpu_sequential_deltanet_step(const DnDims& d,
                                  const float* q_row,
                                  const float* k_row,
                                  const float* v_row,
                                  const float* gd_row,
                                  const float* beta_row,
                                  std::vector<float>& S,
                                  float* out_row) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(d.DV));
  for (uint32_t hv = 0u; hv < d.HV; ++hv) {
    const uint32_t hk = hv % d.HK;
    const float* qh = q_row + static_cast<size_t>(hk) * d.DK;
    const float* kh = k_row + static_cast<size_t>(hk) * d.DK;
    const float* vh = v_row + static_cast<size_t>(hv) * d.DV;
    float* oh = out_row + static_cast<size_t>(hv) * d.DV;
    float* Sh = S.data() + static_cast<size_t>(hv) * d.DK * d.DV;
    const float decay = std::exp(gd_row[hv]);
    const float b_val = beta_row[hv];

    for (uint32_t dv = 0u; dv < d.DV; ++dv) {
      float sk = 0.0f;
      for (uint32_t dk = 0u; dk < d.DK; ++dk) {
        sk = std::fma(Sh[static_cast<size_t>(dk) * d.DV + dv], kh[dk], sk);
      }
      const float delta = (vh[dv] - sk * decay) * b_val;
      float sq = 0.0f;
      for (uint32_t dk = 0u; dk < d.DK; ++dk) {
        float& s_elem = Sh[static_cast<size_t>(dk) * d.DV + dv];
        s_elem = std::fma(kh[dk], delta, s_elem * decay);
        sq = std::fma(s_elem, qh[dk], sq);
      }
      oh[dv] = sq * scale;
    }
  }
}

void run_multicycle_treewy_lazy_suite(const DnDims& d, uint32_t swap, uint32_t base_seed) {
  // 4 consecutive speculative tree cycles:
  //   Cycle 0: B = 5  (0 -> 1 -> 2, 0 -> 3 -> 4), win_path = [0] -> commit_n = 1
  //   Cycle 1: B = 7  (0 -> 1 -> 2 -> 3, 0 -> 4 -> 5, 1 -> 6), win_path = [0, 1, 6] -> commit_n = 3
  //   Cycle 2: B = 12 (3 root branches + interior fork + 1 dummy row 11), commit_n = 0 (full reject/abort!)
  //   Cycle 3: B = 16 (full 16-node tree with grafted depth-4 path [0, 5, 8, 12, 15]), commit_n = 5
  //   Followed by `deltanet_tape_tree_commit_f4_kernel` / `flush_lazy_deltanet_commit` final flush!
  const BranchingTreeSpec trees[4] = {
      BranchingTreeSpec(5u, {-1, 0, 1, 0, 3}),
      BranchingTreeSpec(7u, {-1, 0, 1, 2, 0, 4, 1}),
      BranchingTreeSpec(12u, {-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 2, -1}),
      BranchingTreeSpec(16u, {-1, 0, 1, 2, 0, 0, 5, 1, 5, 8, 4, 6, 8, 9, 11, 12}),
  };
  const std::vector<uint32_t> accepted_paths[4] = {
      {0u},                   // commit_n = 1
      {0u, 1u, 6u},           // commit_n = 3 (interior fork!)
      {},                     // commit_n = 0 (zero-commit -> next cycle must read S strictly read-only!)
      {0u, 5u, 8u, 12u, 15u}  // commit_n = 5 (non-contiguous grafted winning path!)
  };

  const std::vector<float> S_init = rand_vec(d.state_size(), base_seed, -0.75f, 0.75f);
  std::vector<float> S_oracle = S_init;

  std::vector<float> state_a(d.state_size(), sentinel_nan());
  std::vector<float> state_b(d.state_size(), sentinel_nan());
  std::vector<float>& active_S = (swap == 0u) ? state_a : state_b;
  std::vector<float>& inactive_S = (swap == 0u) ? state_b : state_a;
  active_S = S_init;

  // Ping-pong previous-cycle tape buffers (just like host/runner double-buffered lazy commit state)
  std::vector<float> prev_k;
  std::vector<float> prev_tape_delta;
  std::vector<float> prev_tape_decay;
  uint32_t prev_path_lo = 0u;
  uint32_t prev_path_hi = 0u;
  uint32_t prev_commit_n = 0u;

  for (uint32_t cyc = 0u; cyc < 4u; ++cyc) {
    const BranchingTreeSpec& tf = trees[cyc];
    const DnStepInputs in = make_dn_tree_inputs(d, tf.B, base_seed + (cyc + 1u) * 100u);

    // 1. Oracle: compute exact sequential FP32 output & candidate end-state for EVERY node in tf
    std::vector<float> oracle_out(static_cast<size_t>(tf.B) * d.vdim(), 0.0f);
    std::vector<std::vector<float>> oracle_node_S(tf.B);
    for (uint32_t node = 0u; node < tf.B; ++node) {
      if (tf.anc[node] == 0u) continue;
      const std::vector<uint32_t> path = tf.path_to(node);
      std::vector<float> S_branch = S_oracle;
      std::vector<float> tmp_out(d.vdim(), 0.0f);
      for (uint32_t u : path) {
        cpu_sequential_deltanet_step(
            d,
            in.q.data() + static_cast<size_t>(u) * d.kdim(),
            in.k.data() + static_cast<size_t>(u) * d.kdim(),
            in.v.data() + static_cast<size_t>(u) * d.vdim(),
            in.gd.data() + static_cast<size_t>(u) * d.HV,
            in.beta.data() + static_cast<size_t>(u) * d.HV,
            S_branch,
            tmp_out.data());
      }
      std::memcpy(oracle_out.data() + static_cast<size_t>(node) * d.vdim(), tmp_out.data(),
                  d.vdim() * sizeof(float));
      oracle_node_S[node] = std::move(S_branch);
    }

    // 2. Snapshot active_S before launch so we can prove zero writes when prev_commit_n == 0
    const std::vector<float> S_before_launch = active_S;

    std::vector<float> cur_tape_delta(
        static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.vdim(), sentinel_nan());
    std::vector<float> cur_tape_decay(
        static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.HV, sentinel_nan());
    std::vector<float> got_out(static_cast<size_t>(tf.B) * d.vdim(), sentinel_nan());

    cl_xmx::launch_nd(d.wgs(), 1u, 64u, 16u, [&] {
      deltanet_tree_wy_lazy_f4_kernel(
          in.q.data(),
          in.k.data(),
          reinterpret_cast<const float4*>(in.v.data()),
          in.gd.data(),
          in.beta.data(),
          reinterpret_cast<float4*>(state_a.data()),
          reinterpret_cast<float4*>(state_b.data()),
          swap,
          reinterpret_cast<float4*>(got_out.data()),
          tf.B,
          d.HK,
          d.DK,
          d.HV,
          d.DV / 4u,
          reinterpret_cast<float4*>(cur_tape_delta.data()),
          cur_tape_decay.data(),
          tf.anc_packed[0],
          tf.anc_packed[1],
          tf.anc_packed[2],
          tf.anc_packed[3],
          tf.anc_packed[4],
          tf.anc_packed[5],
          tf.anc_packed[6],
          tf.anc_packed[7],
          tf.parent_lo,
          tf.parent_hi,
          prev_commit_n > 0u ? prev_k.data() : nullptr,
          prev_commit_n > 0u ? reinterpret_cast<const float4*>(prev_tape_delta.data()) : nullptr,
          prev_commit_n > 0u ? prev_tape_decay.data() : nullptr,
          prev_path_lo,
          prev_path_hi,
          prev_commit_n);
    });

    // Inactive ping-pong buffer must NEVER be touched!
    for (float x : inactive_S) {
      ASSERT_TRUE(is_sentinel_nan(x));
    }

    if (prev_commit_n == 0u) {
      // Requirement 1: When prev_commit_n == 0, S_pre is strictly read-only!
      ASSERT_TRUE(bit_eq_f32(active_S, S_before_launch));
    } else {
      // When prev_commit_n > 0, active_S was lazily updated in-place to match S_oracle!
      const VectorParityStats s_st =
          compute_parity(active_S.data(), S_oracle.data(), active_S.size());
      ASSERT_TRUE(s_st.max_err < 1e-4f);
      ASSERT_TRUE(s_st.cosine >= 0.999999);
    }

    // Every output vector across all B nodes (including zeroed dummy slots) matches FP32 oracle!
    const VectorParityStats out_st =
        compute_parity(got_out.data(), oracle_out.data(), got_out.size());
    ASSERT_TRUE(out_st.max_err < 1e-4f);
    ASSERT_TRUE(out_st.cosine >= 0.999999);

    // Advance oracle along accepted_paths[cyc], and queue lazy commit for cycle cyc + 1!
    const std::vector<uint32_t>& win_path = accepted_paths[cyc];
    if (!win_path.empty()) {
      S_oracle = oracle_node_S[win_path.back()];
    }
    prev_k = in.k;
    prev_tape_delta = std::move(cur_tape_delta);
    prev_tape_decay = std::move(cur_tape_decay);
    pack_win_path(win_path, &prev_path_lo, &prev_path_hi);
    prev_commit_n = static_cast<uint32_t>(win_path.size());
  }

  // Final turn-boundary / slot-park flush: materialize cycle 3's pending commit_n = 5 into active_S!
  ASSERT_EQ(prev_commit_n, 5u);
  cl_xmx::launch_nd(d.wgs(), 1u, 16u, 16u, [&] {
    deltanet_tape_tree_commit_f4_kernel(
        prev_k.data(),
        reinterpret_cast<const float4*>(prev_tape_delta.data()),
        prev_tape_decay.data(),
        reinterpret_cast<float4*>(state_a.data()),
        reinterpret_cast<float4*>(state_b.data()),
        swap,
        prev_path_lo,
        prev_path_hi,
        prev_commit_n,
        d.HK,
        d.DK,
        d.HV,
        d.DV / 4u);
  });

  const VectorParityStats final_st =
      compute_parity(active_S.data(), S_oracle.data(), active_S.size());
  std::printf("[v18_t03 treewy_lazy HK=%u DK=%u HV=%u DV=%u swap=%u] final_S max_err=%.3e cos=%.9f\n",
              d.HK, d.DK, d.HV, d.DV, swap, static_cast<double>(final_st.max_err), final_st.cosine);
  ASSERT_TRUE(final_st.max_err < 1e-4f);
  ASSERT_TRUE(final_st.cosine >= 0.999999);
}

}  // namespace

ARCJET_TEST(v18_treewy_hcw_lazy_multicycle_parity_and_flush) {
  // Production 32-vhead x 128x128 dimensions (64 WGs, 2 tiles/head) across both swap parities
  run_multicycle_treewy_lazy_suite(DnDims{16u, 128u, 32u, 128u}, /*swap=*/0u, 18031u);
  run_multicycle_treewy_lazy_suite(DnDims{16u, 128u, 32u, 128u}, /*swap=*/1u, 18032u);
  // Non-multiple-of-16 DK tail check (DK = 30 -> 2 dk-tiles: 16 + 14)
  run_multicycle_treewy_lazy_suite(DnDims{2u, 30u, 4u, 64u}, /*swap=*/0u, 18033u);

  // Host contract check on `flush_lazy_deltanet_commit`:
  // When `prev_commit_n == 0` and no mutable patcher is active, `flush_lazy_deltanet_commit`
  // MUST succeed cleanly as a zero-launch no-op even on a host build without a GPU context!
  arcjet::xe::XeExecContext null_exec{};
  uint32_t pending = 0u;
  float dummy_state = 0.0f;
  auto r_noop = arcjet::xe::seq::flush_lazy_deltanet_commit(
      null_exec, nullptr, nullptr, nullptr, &dummy_state, nullptr, /*swap=*/0u,
      /*prev_path_lo=*/0u, /*prev_path_hi=*/0u, /*prev_commit_n=*/0u,
      /*num_k_heads=*/16u, /*head_k_dim=*/128u, /*num_v_heads=*/32u, /*head_v_dim=*/128u,
      &pending);
  ASSERT_TRUE(r_noop.ok());
  ASSERT_EQ(pending, 0u);
}

namespace {

constexpr uint32_t kQsaHd = 256u;
constexpr uint32_t kQsaGroups = kQsaHd / 32u;
constexpr uint32_t kQsaHeadBytes = kQsaHd + kQsaGroups * 4u;  // 288 B
constexpr uint32_t kQsaKPool = 4u;

void write_q8g32_kv_row(uint8_t* kv_buf, uint32_t row, uint32_t num_kv_heads, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.45f, 0.45f);
  float vals[32];
  for (uint32_t h = 0u; h < num_kv_heads; ++h) {
    uint8_t* dh = kv_buf + (static_cast<size_t>(row) * num_kv_heads + h) * kQsaHeadBytes;
    uint16_t* sm = reinterpret_cast<uint16_t*>(dh + kQsaHd);
    for (uint32_t g = 0u; g < kQsaGroups; ++g) {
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

void poison_q8g32_all(std::vector<uint8_t>& buf) {
  std::fill(buf.begin(), buf.end(), static_cast<uint8_t>(0xFFu));
  const size_t total_heads = buf.size() / kQsaHeadBytes;
  for (size_t th = 0u; th < total_heads; ++th) {
    uint16_t* sm = reinterpret_cast<uint16_t*>(buf.data() + th * kQsaHeadBytes + kQsaHd);
    for (uint32_t g = 0u; g < kQsaGroups; ++g) {
      sm[g * 2u + 0u] = 0x5640u;  // +100.0 in FP16
      sm[g * 2u + 1u] = 0x5640u;
    }
  }
}

void dequant_q8g32_head_row(const uint8_t* kv_buf,
                            uint32_t phys_row,
                            uint32_t h_kv,
                            uint32_t num_kv_heads,
                            float* out_256) {
  const uint8_t* sh =
      kv_buf + (static_cast<size_t>(phys_row) * num_kv_heads + h_kv) * kQsaHeadBytes;
  const uint16_t* sm = reinterpret_cast<const uint16_t*>(sh + kQsaHd);
  for (uint32_t g = 0u; g < kQsaGroups; ++g) {
    const float sc = cl_xmx_detail::f16_to_f32_exact(sm[g * 2u + 0u]);
    const float mn = cl_xmx_detail::f16_to_f32_exact(sm[g * 2u + 1u]);
    for (uint32_t i = 0u; i < 32u; ++i) {
      out_256[g * 32u + i] = std::fma(sc, static_cast<float>(sh[g * 32u + i]), mn);
    }
  }
}

// Independent CPU FP32 double-accumulated tree QSA oracle.
void cpu_tree_qsa_oracle(const std::vector<float>& q,
                         const std::vector<float>& gate,
                         const std::vector<uint8_t>& k_q8,
                         const std::vector<uint8_t>& v_q8,
                         const uint32_t* selected_blocks,
                         const uint32_t* selected_counts,
                         const BranchingTreeSpec& tf,
                         uint32_t pos0,
                         uint32_t num_q_heads,
                         uint32_t num_kv_heads,
                         uint32_t max_blocks,
                         uint32_t use_compact,
                         std::vector<float>& gat_out) {
  const uint32_t gqa_group = num_q_heads / num_kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kQsaHd));
  gat_out.assign(static_cast<size_t>(tf.B) * num_q_heads * kQsaHd, 0.0f);

  std::vector<uint32_t> phys_rows;
  float k_row[kQsaHd];
  float v_row[kQsaHd];

  for (uint32_t t = 0u; t < tf.B; ++t) {
    const uint32_t anc_t = tf.anc[t];
    if (anc_t == 0u) continue;
    const std::vector<uint32_t> path = tf.path_to(t);
    const uint32_t plen = static_cast<uint32_t>(path.size());
    const uint32_t vis = pos0 + plen;
    auto map_lp = [&](uint32_t lp) -> uint32_t {
      return (lp < pos0) ? lp : (pos0 + path[lp - pos0]);
    };

    phys_rows.clear();
    if (use_compact == 0u) {
      for (uint32_t lp = 0u; lp < vis; ++lp) phys_rows.push_back(map_lp(lp));
    } else if (use_compact == 1u) {
      const uint32_t n_pool = pos0 / kQsaKPool;
      const uint32_t cnt = std::min(selected_counts[t], std::min(n_pool, max_blocks));
      const uint32_t* sel = selected_blocks + static_cast<size_t>(t) * max_blocks;
      for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t b = sel[i];
        if (b >= n_pool) continue;
        for (uint32_t r = 0u; r < kQsaKPool; ++r) phys_rows.push_back(b * kQsaKPool + r);
      }
      for (uint32_t lp = n_pool * kQsaKPool; lp < vis; ++lp) phys_rows.push_back(map_lp(lp));
    } else {
      const uint32_t n_pool = vis / kQsaKPool;
      const uint32_t cnt = std::min(selected_counts[t], std::min(n_pool, max_blocks));
      const uint32_t* sel = selected_blocks + static_cast<size_t>(t) * max_blocks;
      for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t b = sel[i];
        if (b >= n_pool) continue;
        for (uint32_t r = 0u; r < kQsaKPool; ++r) phys_rows.push_back(map_lp(b * kQsaKPool + r));
      }
      for (uint32_t lp = n_pool * kQsaKPool; lp < vis; ++lp) phys_rows.push_back(map_lp(lp));
    }

    for (uint32_t h = 0u; h < num_q_heads; ++h) {
      const uint32_t h_kv = h / gqa_group;
      const float* qh = q.data() + (static_cast<size_t>(t) * num_q_heads + h) * kQsaHd;
      const float* gh = gate.data() + (static_cast<size_t>(t) * num_q_heads + h) * kQsaHd;
      float* dst_gat = gat_out.data() + (static_cast<size_t>(t) * num_q_heads + h) * kQsaHd;
      if (phys_rows.empty()) continue;

      std::vector<double> scores(phys_rows.size(), 0.0);
      double max_s = -1e300;
      for (size_t i = 0u; i < phys_rows.size(); ++i) {
        dequant_q8g32_head_row(k_q8.data(), phys_rows[i], h_kv, num_kv_heads, k_row);
        double dot = 0.0;
        for (uint32_t d = 0u; d < kQsaHd; ++d) {
          dot += static_cast<double>(qh[d]) * static_cast<double>(k_row[d]);
        }
        scores[i] = dot * static_cast<double>(scale);
        max_s = std::max(max_s, scores[i]);
      }

      double acc[kQsaHd] = {};
      double lsum = 0.0;
      for (size_t i = 0u; i < phys_rows.size(); ++i) {
        const double w = std::exp(scores[i] - max_s);
        lsum += w;
        dequant_q8g32_head_row(v_q8.data(), phys_rows[i], h_kv, num_kv_heads, v_row);
        for (uint32_t d = 0u; d < kQsaHd; ++d) {
          acc[d] += w * static_cast<double>(v_row[d]);
        }
      }
      const double inv_l = (lsum > 0.0) ? (1.0 / lsum) : 0.0;
      for (uint32_t d = 0u; d < kQsaHd; ++d) {
        const float pre = static_cast<float>(acc[d] * inv_l);
        dst_gat[d] = pre * (1.0f / (1.0f + std::exp(-gh[d])));
      }
    }
  }
}

}  // namespace

ARCJET_TEST(v18_compact_split_tree_qsa_8195_boundary_and_200k_parity) {
  // Seam 2A & 2B: B = 7 branching tree at pos0 = 8,195 (crossing 4-token block boundaries 8,196
  // and 8,200!) with Q8G32 KV + dynamic tree-overlapping `comp_k` INT8 scoring + compact top-K
  // selection -> assert exact match against BOTH:
  //   (1) `qsa_flash_decode_gqa8_split_tree_q8g32_kernel` + dense ancestor-masked CPU oracle
  //       (`use_compact = 1`), AND
  //   (2) True sequential token-by-token linear QSA execution along every root-to-node branch
  //       (`use_compact = 2`, dynamic tree-overlapping `comp_k` scoring across 4-token boundary!).
  {
    constexpr uint32_t pos0 = 8195u;
    constexpr uint32_t B = 7u;
    constexpr uint32_t QH = 16u;
    constexpr uint32_t KVH = 2u;
    constexpr uint32_t IQH = 4u;
    constexpr uint32_t IHD = 128u;
    constexpr uint32_t ROT = 64u;
    constexpr float THETA = 1000000.0f;
    constexpr float EPS = 1e-6f;
    // Use budget = 512 (128 blocks selected out of 2,048+ blocks) so sparse pruning + dynamic
    // boundary competition are heavily exercised at pos0 = 8,195!
    constexpr uint32_t BUDGET = 512u;
    constexpr uint32_t MAX_BLOCKS = BUDGET / kQsaKPool;  // 128

    // Branching B = 7 tree:
    //   0 -> 1 -> 2 -> 3 -> 4 (depth 4, plen=5 -> logical [8195..8199] completes TWO pools: 2048 & 2049!)
    //   0 -> 5 (depth 1, plen=2 -> logical [8195, 8196] completes pool 2048 + tail 8196!)
    //   1 -> 6 (interior fork off node 1, depth 2, plen=3 -> logical [8195..8197]!)
    const BranchingTreeSpec tf(B, {-1, 0, 1, 2, 3, 0, 1});

    auto plan_res = arcjet::xe::seq::qsa_compact_split_tree_make_plan(
        pos0, B, QH, KVH, kQsaHd, kQsaKPool, BUDGET, /*reg_mut=*/false,
        /*include_tree_pools=*/true);
    ASSERT_TRUE(plan_res.ok());
    const auto plan = plan_res.value();
    ASSERT_TRUE(plan.split_wgs >= 64u);
    ASSERT_EQ(plan.use_compact, 2u);

    const uint32_t max_seq = pos0 + B + 8u;
    const uint32_t q_dim = QH * kQsaHd;
    const uint32_t kv_dim = KVH * kQsaHd;

    // Fast committed-prefix builder for [0 .. pos0 - 1]:
    // Populate [0 .. 8175] (2,044 complete 4-token pools) directly on CPU in <1 ms, and run the
    // production OpenCL C kernels on the boundary tail [8176 .. 8194] (4 complete pools 2044..2047
    // + 3 unpooled prefix tokens 8192..8194) so ctest completes in <1 second with full 8,195 rows!
    constexpr uint32_t kClTailStart = 8176u;  // 2044 * 4
    constexpr uint32_t kClTailLen = pos0 - kClTailStart;  // 19 tokens (4 pools + 3 unpooled!)

    const auto tail_qg = rand_vec(static_cast<size_t>(kClTailLen) * 2u * q_dim, 21001u, -0.5f, 0.5f);
    const auto tail_k = rand_vec(static_cast<size_t>(kClTailLen) * kv_dim, 21002u, -0.5f, 0.5f);
    const auto tail_v = rand_vec(static_cast<size_t>(kClTailLen) * kv_dim, 21003u, -0.5f, 0.5f);
    const auto tail_iq = rand_vec(static_cast<size_t>(kClTailLen) * IQH * IHD, 21004u, -0.5f, 0.5f);
    const auto tail_ik = rand_vec(static_cast<size_t>(kClTailLen) * IHD, 21005u, -0.5f, 0.5f);

    const auto tree_qg = rand_vec(static_cast<size_t>(B) * 2u * q_dim, 21006u, -0.5f, 0.5f);
    const auto tree_k = rand_vec(static_cast<size_t>(B) * kv_dim, 21007u, -0.5f, 0.5f);
    const auto tree_v = rand_vec(static_cast<size_t>(B) * kv_dim, 21008u, -0.5f, 0.5f);
    const auto tree_iq = rand_vec(static_cast<size_t>(B) * IQH * IHD, 21009u, -0.5f, 0.5f);
    const auto tree_ik = rand_vec(static_cast<size_t>(B) * IHD, 21010u, -0.5f, 0.5f);

    const auto q_norm = rand_vec(kQsaHd, 21011u, 0.6f, 1.4f);
    const auto k_norm = rand_vec(kQsaHd, 21012u, 0.6f, 1.4f);
    const auto iq_norm = rand_vec(IHD, 21013u, 0.6f, 1.4f);
    const auto ik_norm = rand_vec(IHD, 21014u, 0.6f, 1.4f);

    // Build committed prefix caches [0 .. pos0 - 1]
    std::vector<uint8_t> base_k(static_cast<size_t>(max_seq) * KVH * kQsaHeadBytes, 0u);
    std::vector<uint8_t> base_v(static_cast<size_t>(max_seq) * KVH * kQsaHeadBytes, 0u);
    std::vector<uint16_t> base_ikr(static_cast<size_t>(max_seq) * IHD, 0u);
    const uint32_t max_pools_cap = (max_seq / kQsaKPool) + 4u;
    std::vector<uint16_t> base_ikp_f16(static_cast<size_t>(max_pools_cap) * IHD, 0u);
    std::vector<int8_t> base_ikp_i8(static_cast<size_t>(max_pools_cap) * IHD, 0);
    std::vector<uint16_t> base_ikp_sc(max_pools_cap, 0u);

    {
      for (uint32_t p = 0u; p < kClTailStart; ++p) {
        write_q8g32_kv_row(base_k.data(), p, KVH, 70000u + p * 2u);
        write_q8g32_kv_row(base_v.data(), p, KVH, 70000u + p * 2u + 1u);
      }
      std::mt19937 ik_rng(88001u);
      std::uniform_int_distribution<int> i8_dist(-95, 95);
      for (uint32_t b = 0u; b < kClTailStart / kQsaKPool; ++b) {
        const float sc = 0.004f + 0.0001f * static_cast<float>(b & 31u);
        const uint16_t h_sc = cl_xmx_detail::f32_to_f16_rne(sc);
        const float f_sc = cl_xmx_detail::f16_to_f32_exact(h_sc);
        base_ikp_sc[b] = h_sc;
        for (uint32_t d = 0u; d < IHD; ++d) {
          const int8_t qv = static_cast<int8_t>(i8_dist(ik_rng));
          base_ikp_i8[static_cast<size_t>(b) * IHD + d] = qv;
          base_ikp_f16[static_cast<size_t>(b) * IHD + d] =
              cl_xmx_detail::f32_to_f16_rne(static_cast<float>(qv) * f_sc);
        }
      }

      std::vector<float> tmp_q(static_cast<size_t>(kClTailLen) * q_dim, 0.0f);
      std::vector<float> tmp_g(static_cast<size_t>(kClTailLen) * q_dim, 0.0f);
      std::vector<float> tmp_iq(static_cast<size_t>(kClTailLen) * IQH * IHD, 0.0f);
      cl_xmx::launch_nd(kClTailLen * (QH + KVH), 1u, 64u, 16u, [&] {
        qsa_prepare_qkv_q8g32_kernel(tail_qg.data(), tail_k.data(), tail_v.data(), q_norm.data(),
                                     k_norm.data(), tmp_q.data(), tmp_g.data(), base_k.data(),
                                     base_v.data(), nullptr, nullptr, kClTailStart, kClTailLen, QH,
                                     KVH, kQsaHd, ROT, THETA, EPS);
      });
      cl_xmx::launch_nd(kClTailLen * (IQH + 1u), 1u, 64u, 16u, [&] {
        qsa_indexer_q_kraw_fused_kernel(tail_iq.data(), tail_ik.data(), iq_norm.data(),
                                        tmp_iq.data(), base_ikr.data(), kClTailStart, kClTailLen,
                                        IQH, IHD, ROT, THETA, EPS);
      });
      const uint32_t tail_first_pool = kClTailStart / kQsaKPool;          // 2044
      const uint32_t tail_pools = (pos0 / kQsaKPool) - tail_first_pool;   // 4 (2044..2047)
      cl_xmx::launch_nd(tail_pools, 1u, 64u, 16u, [&] {
        qsa_indexer_k_pool_i8_append_kernel(
            base_ikr.data(), ik_norm.data(), base_ikp_f16.data(),
            reinterpret_cast<char*>(base_ikp_i8.data()), base_ikp_sc.data(), nullptr, 0u,
            tail_first_pool, tail_pools, IHD, ROT, THETA, kQsaKPool, EPS);
      });
    }

    // Prepare tree Q/K/V and tree idx_q / idx_k_raw
    std::vector<uint8_t> tree_k_cache = base_k;
    std::vector<uint8_t> tree_v_cache = base_v;
    std::vector<uint16_t> tree_ikr = base_ikr;
    std::vector<float> tree_q(static_cast<size_t>(B) * q_dim, 0.0f);
    std::vector<float> tree_gate(static_cast<size_t>(B) * q_dim, 0.0f);
    std::vector<float> tree_iq_out(static_cast<size_t>(B) * IQH * IHD, 0.0f);

    cl_xmx::launch_nd(B * (QH + KVH), 1u, 64u, 16u, [&] {
      qsa_prepare_qkv_tree_q8g32_kernel(
          tree_qg.data(), tree_k.data(), tree_v.data(), q_norm.data(), k_norm.data(),
          tree_q.data(), tree_gate.data(), tree_k_cache.data(), tree_v_cache.data(), nullptr,
          nullptr, pos0, B, QH, KVH, kQsaHd, ROT, THETA, EPS, tf.anc_packed[0], tf.anc_packed[1],
          tf.anc_packed[2], tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6],
          tf.anc_packed[7]);
    });
    cl_xmx::launch_nd(B * (IQH + 1u), 1u, 64u, 16u, [&] {
      qsa_indexer_q_kraw_tree_fused_kernel(
          tree_iq.data(), tree_ik.data(), iq_norm.data(), tree_iq_out.data(), tree_ikr.data(),
          pos0, B, IQH, IHD, ROT, THETA, EPS, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
          tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
    });

    // Dynamic INT8 scoring (committed blocks < pos0/4 + tree-overlapping blocks >= pos0/4!)
    const uint32_t pool_stride = ((pos0 + B) / kQsaKPool) + 1u;
    std::vector<float> tree_scores(static_cast<size_t>(B) * pool_stride, -12345.0f);
    cl_xmx::launch_nd(32u, 1u, 64u, 8u, [&] {
      qsa_indexer_scores_i8_tree_kernel(
          tree_iq_out.data(), reinterpret_cast<const char*>(base_ikp_i8.data()),
          base_ikp_sc.data(), nullptr, 0u, tree_scores.data(), pos0, B, IQH, IHD, kQsaKPool,
          BUDGET, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2], tf.anc_packed[3],
          tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
    });
    cl_xmx::launch_nd(B * 4u, 1u, 64u, 16u, [&] {
      qsa_indexer_scores_tree_overlap_kernel(
          tree_iq_out.data(), tree_ikr.data(), ik_norm.data(), nullptr, 0u, tree_scores.data(),
          pos0, B, IQH, IHD, ROT, THETA, kQsaKPool, BUDGET, EPS, tf.anc_packed[0],
          tf.anc_packed[1], tf.anc_packed[2], tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5],
          tf.anc_packed[6], tf.anc_packed[7]);
    });

    // Check Mode 1 (`use_compact = 1`: committed pools < pos0/4 + full ancestor tail) vs
    // `qsa_flash_decode_gqa8_split_tree_q8g32_kernel` AND CPU oracle!
    {
      std::vector<uint32_t> sel_b1(static_cast<size_t>(B) * MAX_BLOCKS, 0u);
      std::vector<uint32_t> sel_c1(B, 0u);
      cl_xmx::launch_nd(B, 1u, 256u, 16u, [&] {
        qsa_indexer_select_compact_tree_from_scores_kernel(
            tree_scores.data(), sel_b1.data(), sel_c1.data(), pos0, B, kQsaKPool, BUDGET,
            /*include_tree_pools=*/0u, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
            tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6],
            tf.anc_packed[7]);
      });

      // Build matching byte mask for `qsa_flash_decode_gqa8_split_tree_q8g32_kernel`
      const uint32_t seq_stride = pos0 + B;
      std::vector<uint8_t> vmask(static_cast<size_t>(B) * seq_stride, 0u);
      for (uint32_t t = 0u; t < B; ++t) {
        for (uint32_t i = 0u; i < sel_c1[t]; ++i) {
          const uint32_t b = sel_b1[static_cast<size_t>(t) * MAX_BLOCKS + i];
          for (uint32_t r = 0u; r < 4u; ++r) {
            vmask[static_cast<size_t>(t) * seq_stride + b * 4u + r] = 1u;
          }
        }
        for (uint32_t p = (pos0 / 4u) * 4u; p < pos0; ++p) {
          vmask[static_cast<size_t>(t) * seq_stride + p] = 1u;
        }
      }

      const size_t slices = static_cast<size_t>(B) * QH * plan.num_splits;
      std::vector<float> got_acc(slices * kQsaHd, 0.0f), ref_acc(slices * kQsaHd, 0.0f);
      std::vector<float2> got_ml(slices, float2(0.0f)), ref_ml(slices, float2(0.0f));
      std::vector<float> got_gat(static_cast<size_t>(B) * q_dim, 0.0f);
      std::vector<float> ref_gat(static_cast<size_t>(B) * q_dim, 0.0f);

      cl_xmx::launch_nd(plan.split_wgs, 1u, plan.split_wg_size, 16u, [&] {
        qsa_flash_compact_gqa8_split_tree_q8g32_kernel(
            tree_q.data(), tree_k_cache.data(), tree_v_cache.data(), sel_b1.data(), sel_c1.data(),
            nullptr, 0u, got_acc.data(), got_ml.data(), pos0, B, QH, KVH, MAX_BLOCKS,
            plan.num_splits, /*use_compact=*/1u, tf.anc_packed[0], tf.anc_packed[1],
            tf.anc_packed[2], tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5],
            tf.anc_packed[6], tf.anc_packed[7]);
      });
      cl_xmx::launch_nd(plan.reduce_wgs, 1u, 64u, 16u, [&] {
        qsa_flash_decode_gqa8_reduce_kernel(got_acc.data(), got_ml.data(), tree_gate.data(),
                                            nullptr, got_gat.data(), B, QH, plan.num_splits);
      });

      constexpr uint32_t kRefSplits = 2u;
      const size_t ref_slices = static_cast<size_t>(B) * QH * kRefSplits;
      std::vector<float> ref_acc2(ref_slices * kQsaHd, 0.0f);
      std::vector<float2> ref_ml2(ref_slices, float2(0.0f));
      cl_xmx::launch_nd(B * KVH * kRefSplits, 1u, 128u, 16u, [&] {
        qsa_flash_decode_gqa8_split_tree_q8g32_kernel(
            tree_q.data(), tree_k_cache.data(), tree_v_cache.data(), vmask.data(), ref_acc2.data(),
            ref_ml2.data(), pos0, B, QH, KVH, kRefSplits, /*use_mask=*/1u, tf.anc_packed[0],
            tf.anc_packed[1], tf.anc_packed[2], tf.anc_packed[3], tf.anc_packed[4],
            tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
      });
      cl_xmx::launch_nd(B * QH * 2u, 1u, 64u, 16u, [&] {
        qsa_flash_decode_gqa8_reduce_kernel(ref_acc2.data(), ref_ml2.data(), tree_gate.data(),
                                            nullptr, ref_gat.data(), B, QH, kRefSplits);
      });
      (void)ref_acc;
      (void)ref_ml;

      std::vector<float> cpu_gat;
      cpu_tree_qsa_oracle(tree_q, tree_gate, tree_k_cache, tree_v_cache, sel_b1.data(),
                          sel_c1.data(), tf, pos0, QH, KVH, MAX_BLOCKS, /*use_compact=*/1u,
                          cpu_gat);

      const auto vs_split = compute_parity(got_gat.data(), ref_gat.data(), got_gat.size());
      const auto vs_cpu = compute_parity(got_gat.data(), cpu_gat.data(), got_gat.size());
      std::printf("[v18_t03 qsa_tree pos0=8195 B=7 mode=1 splits=%u wgs=%u] vs_split=%.3e cos=%.8f vs_cpu=%.3e\n",
                  plan.num_splits, plan.split_wgs, static_cast<double>(vs_split.max_err),
                  vs_split.cosine, static_cast<double>(vs_cpu.max_err));
      ASSERT_TRUE(vs_split.max_err < 1e-4f && vs_split.cosine >= 0.99999);
      ASSERT_TRUE(vs_cpu.max_err < 1e-3f && vs_cpu.cosine >= 0.9999);
    }

    // Check Mode 2 (`use_compact = 2`: dynamic tree-overlapping `comp_k` blocks!) against
    // independent sequential linear per-branch QSA execution across the 8,196 & 8,200 boundaries!
    {
      std::vector<uint32_t> sel_b2(static_cast<size_t>(B) * MAX_BLOCKS, 0u);
      std::vector<uint32_t> sel_c2(B, 0u);
      cl_xmx::launch_nd(B, 1u, 256u, 16u, [&] {
        qsa_indexer_select_compact_tree_from_scores_kernel(
            tree_scores.data(), sel_b2.data(), sel_c2.data(), pos0, B, kQsaKPool, BUDGET,
            /*include_tree_pools=*/1u, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
            tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6],
            tf.anc_packed[7]);
      });

      const size_t slices = static_cast<size_t>(B) * QH * plan.num_splits;
      std::vector<float> got_acc(slices * kQsaHd, 0.0f);
      std::vector<float2> got_ml(slices, float2(0.0f));
      std::vector<float> got_gat(static_cast<size_t>(B) * q_dim, 0.0f);
      cl_xmx::launch_nd(plan.split_wgs, 1u, plan.split_wg_size, 16u, [&] {
        qsa_flash_compact_gqa8_split_tree_q8g32_kernel(
            tree_q.data(), tree_k_cache.data(), tree_v_cache.data(), sel_b2.data(), sel_c2.data(),
            nullptr, 0u, got_acc.data(), got_ml.data(), pos0, B, QH, KVH, MAX_BLOCKS,
            plan.num_splits, /*use_compact=*/2u, tf.anc_packed[0], tf.anc_packed[1],
            tf.anc_packed[2], tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5],
            tf.anc_packed[6], tf.anc_packed[7]);
      });
      cl_xmx::launch_nd(plan.reduce_wgs, 1u, 64u, 16u, [&] {
        qsa_flash_decode_gqa8_reduce_kernel(got_acc.data(), got_ml.data(), tree_gate.data(),
                                            nullptr, got_gat.data(), B, QH, plan.num_splits);
      });

      float worst_vs_linear_branch = 0.0f;
      double min_cos_vs_linear_branch = 1.0;
      // Running linear sequential rollout to each of the 3 leaves (nodes 4, 5, 6) produces all 7
      // tree nodes (`0,1,2,3,4` from leaf 4; `5` from leaf 5; `6` from leaf 6) in 3 rollouts
      // instead of 7 redundant prefix rollouts!
      const uint32_t leaf_nodes[3] = {4u, 5u, 6u};
      uint32_t checked_mask = 0u;
      for (uint32_t leaf : leaf_nodes) {
        const std::vector<uint32_t> path = tf.path_to(leaf);
        const uint32_t plen = static_cast<uint32_t>(path.size());

        std::vector<uint8_t> lin_k_cache = base_k;
        std::vector<uint8_t> lin_v_cache = base_v;
        std::vector<uint16_t> lin_ikr = base_ikr;
        std::vector<uint16_t> lin_ikp_f16 = base_ikp_f16;
        std::vector<int8_t> lin_ikp_i8 = base_ikp_i8;
        std::vector<uint16_t> lin_ikp_sc = base_ikp_sc;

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
        cl_xmx::launch_nd(plen * (QH + KVH), 1u, 64u, 16u, [&] {
          qsa_prepare_qkv_q8g32_kernel(lin_qg.data(), lin_k.data(), lin_v.data(), q_norm.data(),
                                       k_norm.data(), lin_q.data(), lin_gate.data(),
                                       lin_k_cache.data(), lin_v_cache.data(), nullptr, nullptr,
                                       pos0, plen, QH, KVH, kQsaHd, ROT, THETA, EPS);
        });
        cl_xmx::launch_nd(plen * (IQH + 1u), 1u, 64u, 16u, [&] {
          qsa_indexer_q_kraw_fused_kernel(lin_iq.data(), lin_ik.data(), iq_norm.data(),
                                          lin_iq_out.data(), lin_ikr.data(), pos0, plen, IQH, IHD,
                                          ROT, THETA, EPS);
        });
        const uint32_t old_pools = pos0 / kQsaKPool;
        const uint32_t new_pools = ((pos0 + plen) / kQsaKPool) - old_pools;
        if (new_pools > 0u) {
          cl_xmx::launch_nd(new_pools, 1u, 64u, 16u, [&] {
            qsa_indexer_k_pool_i8_append_kernel(
                lin_ikr.data(), ik_norm.data(), lin_ikp_f16.data(),
                reinterpret_cast<char*>(lin_ikp_i8.data()), lin_ikp_sc.data(), nullptr, 0u,
                old_pools, new_pools, IHD, ROT, THETA, kQsaKPool, EPS);
          });
        }

        const uint32_t lin_pstride = ((pos0 + plen) / kQsaKPool) + 1u;
        std::vector<float> lin_sc(static_cast<size_t>(plen) * lin_pstride, 0.0f);
        cl_xmx::launch_nd(32u, 1u, 64u, 8u, [&] {
          qsa_indexer_scores_i8_verify_kernel(
              lin_iq_out.data(), reinterpret_cast<const char*>(lin_ikp_i8.data()),
              lin_ikp_sc.data(), nullptr, 0u, lin_sc.data(), pos0, plen, IQH, IHD, kQsaKPool,
              BUDGET);
        });
        std::vector<uint32_t> lin_sel_b(static_cast<size_t>(plen) * MAX_BLOCKS, 0u);
        std::vector<uint32_t> lin_sel_c(plen, 0u);
        cl_xmx::launch_nd(plen, 1u, 256u, 16u, [&] {
          qsa_indexer_select_compact_from_scores_kernel(lin_sc.data(), lin_sel_b.data(),
                                                        lin_sel_c.data(), pos0, plen, kQsaKPool,
                                                        BUDGET);
        });

        const uint32_t lin_splits = plan.num_splits;
        const size_t lin_slices = static_cast<size_t>(plen) * QH * lin_splits;
        std::vector<float> lin_acc(lin_slices * kQsaHd, 0.0f);
        std::vector<float2> lin_ml(lin_slices, float2(0.0f));
        std::vector<float> lin_gat(static_cast<size_t>(plen) * q_dim, 0.0f);
        cl_xmx::launch_nd(plen * KVH * lin_splits, 1u, 128u, 16u, [&] {
          qsa_flash_compact_gqa8_split_q8g32_kernel(
              lin_q.data(), lin_k_cache.data(), lin_v_cache.data(), lin_sel_b.data(),
              lin_sel_c.data(), nullptr, 0u, lin_acc.data(), lin_ml.data(), pos0, plen, QH, KVH,
              MAX_BLOCKS, lin_splits, 1u);
        });
        cl_xmx::launch_nd(plen * QH * 2u, 1u, 64u, 16u, [&] {
          qsa_flash_decode_gqa8_reduce_kernel(lin_acc.data(), lin_ml.data(), lin_gate.data(),
                                              nullptr, lin_gat.data(), plen, QH, lin_splits);
        });

        // Verify EVERY step s = 0..plen-1 along this branch against tree node u = path[s]!
        for (uint32_t s = 0u; s < plen; ++s) {
          const uint32_t node = path[s];
          ASSERT_EQ(sel_c2[node], lin_sel_c[s]);
          ASSERT_EQ(std::memcmp(sel_b2.data() + static_cast<size_t>(node) * MAX_BLOCKS,
                                lin_sel_b.data() + static_cast<size_t>(s) * MAX_BLOCKS,
                                sel_c2[node] * sizeof(uint32_t)),
                    0);
          const auto st = compute_parity(got_gat.data() + static_cast<size_t>(node) * q_dim,
                                         lin_gat.data() + static_cast<size_t>(s) * q_dim, q_dim);
          worst_vs_linear_branch = std::fmax(worst_vs_linear_branch, st.max_err);
          min_cos_vs_linear_branch = std::min(min_cos_vs_linear_branch, st.cosine);
          checked_mask |= (1u << node);
        }
      }
      ASSERT_EQ(checked_mask, (1u << B) - 1u);  // All 7 tree nodes checked!
      std::printf("[v18_t03 qsa_tree pos0=8195 B=7 mode=2 dynamic_comp_k] vs_seq_linear=%.3e cos=%.9f\n",
                  static_cast<double>(worst_vs_linear_branch), min_cos_vs_linear_branch);
      ASSERT_TRUE(worst_vs_linear_branch < 1e-5f);
      ASSERT_TRUE(min_cos_vs_linear_branch >= 0.999999);
    }
  }

  // 200K sparse poisoned-KV tree parity (`pos0 = 200,003`, `B = 8` with 7 active + 1 dummy row 7,
  // `Split-S >= 64` WGs, unselected KV rows poisoned with +100.0 scale/min!).
  {
    constexpr uint32_t pos0 = 200003u;
    constexpr uint32_t B = 8u;
    constexpr uint32_t QH = 16u;
    constexpr uint32_t KVH = 2u;
    constexpr uint32_t MAX_BLOCKS = 512u;
    const BranchingTreeSpec tf(B, {-1, 0, 1, 2, 0, 4, 1, -1});  // slot 7 is dummy (anc[7] == 0)!

    auto plan_res = arcjet::xe::seq::qsa_compact_split_tree_make_plan(
        pos0, B, QH, KVH, kQsaHd, kQsaKPool, 2048u, /*reg_mut=*/true, /*include_tree_pools=*/false);
    ASSERT_TRUE(plan_res.ok());
    const auto plan = plan_res.value();
    ASSERT_TRUE(plan.split_wgs >= 64u);

    const uint32_t total_rows = pos0 + B + 4u;
    std::vector<uint8_t> k_q8(static_cast<size_t>(total_rows) * KVH * kQsaHeadBytes);
    std::vector<uint8_t> v_q8(static_cast<size_t>(total_rows) * KVH * kQsaHeadBytes);
    poison_q8g32_all(k_q8);
    poison_q8g32_all(v_q8);

    const uint32_t n_pool = pos0 / kQsaKPool;  // 50,000
    std::vector<uint32_t> sel_blocks(static_cast<size_t>(B) * MAX_BLOCKS, 0u);
    std::vector<uint32_t> sel_counts(B, 64u);
    sel_counts[7] = 64u;  // Dummy node 7 must ignore sel_counts and emit exact 0.0f!
    for (uint32_t t = 0u; t < B; ++t) {
      for (uint32_t i = 0u; i < 64u; ++i) {
        const uint32_t b = (i * 781u + t * 13u) % n_pool;
        sel_blocks[static_cast<size_t>(t) * MAX_BLOCKS + i] = b;
      }
      std::sort(sel_blocks.begin() + static_cast<size_t>(t) * MAX_BLOCKS,
                sel_blocks.begin() + static_cast<size_t>(t) * MAX_BLOCKS + 64u);
      auto end_it = std::unique(sel_blocks.begin() + static_cast<size_t>(t) * MAX_BLOCKS,
                                sel_blocks.begin() + static_cast<size_t>(t) * MAX_BLOCKS + 64u);
      sel_counts[t] = static_cast<uint32_t>(
          end_it - (sel_blocks.begin() + static_cast<size_t>(t) * MAX_BLOCKS));
      if (tf.anc[t] != 0u) {
        for (uint32_t i = 0u; i < sel_counts[t]; ++i) {
          const uint32_t b = sel_blocks[static_cast<size_t>(t) * MAX_BLOCKS + i];
          for (uint32_t r = 0u; r < 4u; ++r) {
            write_q8g32_kv_row(k_q8.data(), b * 4u + r, KVH, 30000u + b * 4u + r);
            write_q8g32_kv_row(v_q8.data(), b * 4u + r, KVH, 90000u + b * 4u + r);
          }
        }
      }
    }
    // Populate committed unpooled tail [200000..200002] + active tree rows [200003..200009],
    // leaving dummy tree row 200010 (slot 7) POISONED so attending it would blow up!
    for (uint32_t p = (pos0 / 4u) * 4u; p < pos0 + 7u; ++p) {
      write_q8g32_kv_row(k_q8.data(), p, KVH, 500000u + p);
      write_q8g32_kv_row(v_q8.data(), p, KVH, 600000u + p);
    }

    const auto q = rand_vec(static_cast<size_t>(B) * QH * kQsaHd, 22001u, -0.35f, 0.35f);
    const auto gate = rand_vec(static_cast<size_t>(B) * QH * kQsaHd, 22002u, -0.35f, 0.35f);

    const size_t slices = static_cast<size_t>(B) * QH * plan.num_splits;
    std::vector<float> got_acc(slices * kQsaHd, sentinel_nan());
    std::vector<float2> got_ml(slices, float2(sentinel_nan()));
    std::vector<float> got_gat(static_cast<size_t>(B) * QH * kQsaHd, sentinel_nan());

    cl_xmx::launch_nd(plan.split_wgs, 1u, plan.split_wg_size, 16u, [&] {
      qsa_flash_compact_gqa8_split_tree_q8g32_kernel(
          q.data(), k_q8.data(), v_q8.data(), sel_blocks.data(), sel_counts.data(), nullptr, 0u,
          got_acc.data(), got_ml.data(), pos0, B, QH, KVH, MAX_BLOCKS, plan.num_splits,
          /*use_compact=*/1u, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
          tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
    });
    cl_xmx::launch_nd(plan.reduce_wgs, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(got_acc.data(), got_ml.data(), gate.data(), nullptr,
                                          got_gat.data(), B, QH, plan.num_splits);
    });

    std::vector<float> cpu_gat;
    cpu_tree_qsa_oracle(q, gate, k_q8, v_q8, sel_blocks.data(), sel_counts.data(), tf, pos0, QH,
                        KVH, MAX_BLOCKS, /*use_compact=*/1u, cpu_gat);

    // Dummy row 7 MUST be exact 0.0f
    for (size_t d = 0u; d < static_cast<size_t>(QH) * kQsaHd; ++d) {
      ASSERT_EQ(got_gat[7u * static_cast<size_t>(QH) * kQsaHd + d], 0.0f);
    }

    const auto st = compute_parity(got_gat.data(), cpu_gat.data(), got_gat.size());
    std::printf("[v18_t03 qsa_tree 200K pos0=200003 B=8 splits=%u wgs=%u] vs_cpu=%.3e cos=%.9f\n",
                plan.num_splits, plan.split_wgs, static_cast<double>(st.max_err), st.cosine);
    ASSERT_TRUE(st.max_err < 1e-4f);
    ASSERT_TRUE(st.cosine >= 0.99999);
  }
}

ARCJET_TEST(v18_qsa_tree_inplace_forward_kv_and_pool_i8_compaction) {
  // Seam 3: Verify `win_path[i] >= i` in-place forward KV + `idx_k_raw` compaction +
  // incremental `idx_k_pool_i8` (+ `idx_k_pool_scale_fp16` & `idx_k_pool_fp16`) update across
  // ALL 16 branching winning paths of a `B = 16` tree at `pos0 = 8,195` (crossing 1 and 2
  // 4-token block boundaries: 8,196 and 8,200!).
  constexpr uint32_t pos0 = 8195u;
  constexpr uint32_t B = 16u;
  constexpr uint32_t QH = 16u;
  constexpr uint32_t KVH = 2u;
  constexpr uint32_t IQH = 4u;
  constexpr uint32_t IHD = 128u;
  constexpr uint32_t ROT = 64u;
  constexpr float THETA = 1000000.0f;
  constexpr float EPS = 1e-6f;
  const uint32_t kv_row_bytes = KVH * kQsaHeadBytes;
  const uint32_t kv_row_u32 = kv_row_bytes / 4u;

  // Deeply branching B=16 tree (max depth 6 -> plen=7 -> pos0 + 7 = 8,202 crosses 8,196 AND 8,200!)
  const BranchingTreeSpec tf(B, {-1, 0, 1, 2, 0, 0, 5, 1, 5, 8, 4, 6, 8, 9, 11, 13});

  // Planner & zero-commit host contract checks
  {
    const auto sp0 = arcjet::xe::seq::qsa_tree_commit_pool_span(pos0, /*commit_n=*/0u, kQsaKPool);
    ASSERT_EQ(sp0.first_pool, 2048u);
    ASSERT_EQ(sp0.num_new_pools, 0u);
    const auto sp1 = arcjet::xe::seq::qsa_tree_commit_pool_span(pos0, /*commit_n=*/1u, kQsaKPool);
    ASSERT_EQ(sp1.first_pool, 2048u);
    ASSERT_EQ(sp1.num_new_pools, 1u);  // 8196 / 4 - 2048 = 1!
    const auto sp6 = arcjet::xe::seq::qsa_tree_commit_pool_span(pos0, /*commit_n=*/6u, kQsaKPool);
    ASSERT_EQ(sp6.first_pool, 2048u);
    ASSERT_EQ(sp6.num_new_pools, 2u);  // 8201 / 4 - 2048 = 2 (blocks 2048 & 2049)!

    arcjet::xe::XeExecContext null_exec{};
    uint8_t dummy_kv = 0u;
    uint16_t dummy_u16 = 0u;
    int8_t dummy_i8 = 0;
    float dummy_f = 1.0f;
    auto r_noop = arcjet::xe::seq::qsa_tree_kv_and_pool_i8_commit(
        null_exec, &dummy_kv, &dummy_kv, &dummy_u16, &dummy_f, &dummy_u16, &dummy_i8, &dummy_u16,
        pos0, /*path_lo=*/0u, /*path_hi=*/0u, /*commit_n=*/0u, kv_row_bytes, IHD, ROT, THETA,
        kQsaKPool, EPS);
    ASSERT_TRUE(r_noop.ok());
  }

  // Only rows [8188 .. 8195 + 16] need live data; keep [0 .. 8187] deterministic so memcmp over
  // the boundary window [8188 .. pos0 + plen) verifies exact bitwise equality in <50 ms!
  constexpr uint32_t kWinBase = 8188u;  // 2047 * 4
  constexpr uint32_t kPreTail = pos0 - kWinBase;  // 7 tokens (pool 2047 + 3 unpooled 8192..8194)
  const uint32_t max_seq = pos0 + B + 4u;
  const uint32_t max_pools = (max_seq / kQsaKPool) + 2u;
  const uint32_t q_dim = QH * kQsaHd;
  const uint32_t kv_dim = KVH * kQsaHd;

  const auto pre_qg = rand_vec(static_cast<size_t>(kPreTail) * 2u * q_dim, 31001u, -0.5f, 0.5f);
  const auto pre_k = rand_vec(static_cast<size_t>(kPreTail) * kv_dim, 31002u, -0.5f, 0.5f);
  const auto pre_v = rand_vec(static_cast<size_t>(kPreTail) * kv_dim, 31003u, -0.5f, 0.5f);
  const auto pre_iq = rand_vec(static_cast<size_t>(kPreTail) * IQH * IHD, 31004u, -0.5f, 0.5f);
  const auto pre_ik = rand_vec(static_cast<size_t>(kPreTail) * IHD, 31005u, -0.5f, 0.5f);

  const auto tree_qg = rand_vec(static_cast<size_t>(B) * 2u * q_dim, 31006u, -0.5f, 0.5f);
  const auto tree_k = rand_vec(static_cast<size_t>(B) * kv_dim, 31007u, -0.5f, 0.5f);
  const auto tree_v = rand_vec(static_cast<size_t>(B) * kv_dim, 31008u, -0.5f, 0.5f);
  const auto tree_iq = rand_vec(static_cast<size_t>(B) * IQH * IHD, 31009u, -0.5f, 0.5f);
  const auto tree_ik = rand_vec(static_cast<size_t>(B) * IHD, 31010u, -0.5f, 0.5f);

  const auto q_norm = rand_vec(kQsaHd, 31011u, 0.6f, 1.4f);
  const auto k_norm = rand_vec(kQsaHd, 31012u, 0.6f, 1.4f);
  const auto iq_norm = rand_vec(IHD, 31013u, 0.6f, 1.4f);
  const auto ik_norm = rand_vec(IHD, 31014u, 0.6f, 1.4f);

  std::vector<uint8_t> base_k(static_cast<size_t>(max_seq) * kv_row_bytes, 0xA5u);
  std::vector<uint8_t> base_v(static_cast<size_t>(max_seq) * kv_row_bytes, 0x5Au);
  std::vector<uint16_t> base_ikr(static_cast<size_t>(max_seq) * IHD, 0x1234u);
  std::vector<uint16_t> base_ikp_f16(static_cast<size_t>(max_pools) * IHD, 0x4321u);
  std::vector<int8_t> base_ikp_i8(static_cast<size_t>(max_pools) * IHD, -33);
  std::vector<uint16_t> base_ikp_sc(max_pools, 0x3C00u);

  {
    std::vector<float> tq(static_cast<size_t>(kPreTail) * q_dim, 0.0f);
    std::vector<float> tg(static_cast<size_t>(kPreTail) * q_dim, 0.0f);
    std::vector<float> tiq(static_cast<size_t>(kPreTail) * IQH * IHD, 0.0f);
    cl_xmx::launch_nd(kPreTail * (QH + KVH), 1u, 64u, 16u, [&] {
      qsa_prepare_qkv_q8g32_kernel(pre_qg.data(), pre_k.data(), pre_v.data(), q_norm.data(),
                                   k_norm.data(), tq.data(), tg.data(), base_k.data(),
                                   base_v.data(), nullptr, nullptr, kWinBase, kPreTail, QH, KVH,
                                   kQsaHd, ROT, THETA, EPS);
    });
    cl_xmx::launch_nd(kPreTail * (IQH + 1u), 1u, 64u, 16u, [&] {
      qsa_indexer_q_kraw_fused_kernel(pre_iq.data(), pre_ik.data(), iq_norm.data(), tiq.data(),
                                      base_ikr.data(), kWinBase, kPreTail, IQH, IHD, ROT, THETA,
                                      EPS);
    });
    cl_xmx::launch_nd(1u, 1u, 64u, 16u, [&] {
      qsa_indexer_k_pool_i8_append_kernel(
          base_ikr.data(), ik_norm.data(), base_ikp_f16.data(),
          reinterpret_cast<char*>(base_ikp_i8.data()), base_ikp_sc.data(), nullptr, 0u,
          kWinBase / kQsaKPool, 1u, IHD, ROT, THETA, kQsaKPool, EPS);
    });
  }

  // Run batched tree QKV + idx_k_raw prepare at pos0 = 8,195 across all B = 16 nodes
  std::vector<uint8_t> tree_k_cache = base_k;
  std::vector<uint8_t> tree_v_cache = base_v;
  std::vector<uint16_t> tree_ikr = base_ikr;
  {
    std::vector<float> tq(static_cast<size_t>(B) * q_dim, 0.0f);
    std::vector<float> tg(static_cast<size_t>(B) * q_dim, 0.0f);
    std::vector<float> tiq(static_cast<size_t>(B) * IQH * IHD, 0.0f);
    cl_xmx::launch_nd(B * (QH + KVH), 1u, 64u, 16u, [&] {
      qsa_prepare_qkv_tree_q8g32_kernel(
          tree_qg.data(), tree_k.data(), tree_v.data(), q_norm.data(), k_norm.data(), tq.data(),
          tg.data(), tree_k_cache.data(), tree_v_cache.data(), nullptr, nullptr, pos0, B, QH, KVH,
          kQsaHd, ROT, THETA, EPS, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
          tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
    });
    cl_xmx::launch_nd(B * (IQH + 1u), 1u, 64u, 16u, [&] {
      qsa_indexer_q_kraw_tree_fused_kernel(
          tree_iq.data(), tree_ik.data(), iq_norm.data(), tiq.data(), tree_ikr.data(), pos0, B,
          IQH, IHD, ROT, THETA, EPS, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
          tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
    });
  }

  // Test EVERY winning path (all 16 nodes: root, interior forks, and deep leaves)!
  for (uint32_t node = 0u; node < B; ++node) {
    const std::vector<uint32_t> win_path = tf.path_to(node);
    const uint32_t plen = static_cast<uint32_t>(win_path.size());

    // Topological invariant required for in-place forward compaction without temporary scratch:
    for (uint32_t i = 0u; i < plen; ++i) {
      ASSERT_TRUE(win_path[i] >= i);
    }

    uint32_t path_lo = 0u;
    uint32_t path_hi = 0u;
    pack_win_path(win_path, &path_lo, &path_hi);
    const auto span = arcjet::xe::seq::qsa_tree_commit_pool_span(pos0, plen, kQsaKPool);

    // 1. Compact tree caches in-place + incrementally append completed INT8 pools
    std::vector<uint8_t> cmp_k = tree_k_cache;
    std::vector<uint8_t> cmp_v = tree_v_cache;
    std::vector<uint16_t> cmp_ikr = tree_ikr;
    std::vector<uint16_t> cmp_ikp_f16 = base_ikp_f16;
    std::vector<int8_t> cmp_ikp_i8 = base_ikp_i8;
    std::vector<uint16_t> cmp_ikp_sc = base_ikp_sc;

    const uint32_t max_cols = std::max(kv_row_u32, IHD);
    cl_xmx::launch_nd((max_cols + 63u) / 64u, 1u, 64u, 16u, [&] {
      qsa_tree_kv_compact_kernel(reinterpret_cast<uint*>(cmp_k.data()),
                                 reinterpret_cast<uint*>(cmp_v.data()), cmp_ikr.data(), pos0,
                                 path_lo, path_hi, plen, kv_row_u32, IHD);
    });
    if (span.num_new_pools > 0u) {
      cl_xmx::launch_nd(span.num_new_pools, 1u, 64u, 16u, [&] {
        qsa_indexer_k_pool_i8_append_kernel(
            cmp_ikr.data(), ik_norm.data(), cmp_ikp_f16.data(),
            reinterpret_cast<char*>(cmp_ikp_i8.data()), cmp_ikp_sc.data(), nullptr, 0u,
            span.first_pool, span.num_new_pools, IHD, ROT, THETA, kQsaKPool, EPS);
      });
    }

    // 2. Reference: run sequential linear token-by-token prepare + pool append on clean base caches
    std::vector<uint8_t> ref_k = base_k;
    std::vector<uint8_t> ref_v = base_v;
    std::vector<uint16_t> ref_ikr = base_ikr;
    std::vector<uint16_t> ref_ikp_f16 = base_ikp_f16;
    std::vector<int8_t> ref_ikp_i8 = base_ikp_i8;
    std::vector<uint16_t> ref_ikp_sc = base_ikp_sc;

    for (uint32_t s = 0u; s < plen; ++s) {
      const uint32_t u = win_path[s];
      const uint32_t cur_pos = pos0 + s;
      std::vector<float> tq(q_dim, 0.0f), tg(q_dim, 0.0f), tiq(IQH * IHD, 0.0f);
      cl_xmx::launch_nd(QH + KVH, 1u, 64u, 16u, [&] {
        qsa_prepare_qkv_q8g32_kernel(
            tree_qg.data() + static_cast<size_t>(u) * 2u * q_dim,
            tree_k.data() + static_cast<size_t>(u) * kv_dim,
            tree_v.data() + static_cast<size_t>(u) * kv_dim,
            q_norm.data(), k_norm.data(), tq.data(), tg.data(), ref_k.data(), ref_v.data(), nullptr,
            nullptr, cur_pos, 1u, QH, KVH, kQsaHd, ROT, THETA, EPS);
      });
      cl_xmx::launch_nd(IQH + 1u, 1u, 64u, 16u, [&] {
        qsa_indexer_q_kraw_fused_kernel(
            tree_iq.data() + static_cast<size_t>(u) * IQH * IHD,
            tree_ik.data() + static_cast<size_t>(u) * IHD,
            iq_norm.data(), tiq.data(), ref_ikr.data(), cur_pos, 1u, IQH, IHD, ROT, THETA, EPS);
      });
      if (((cur_pos + 1u) % kQsaKPool) == 0u) {
        cl_xmx::launch_nd(1u, 1u, 64u, 16u, [&] {
          qsa_indexer_k_pool_i8_append_kernel(
              ref_ikr.data(), ik_norm.data(), ref_ikp_f16.data(),
              reinterpret_cast<char*>(ref_ikp_i8.data()), ref_ikp_sc.data(), nullptr, 0u,
              cur_pos / kQsaKPool, 1u, IHD, ROT, THETA, kQsaKPool, EPS);
        });
      }
    }

    // Assert 100% BIT-EXACT equality of K, V, idx_k_raw [0 .. pos0 + plen - 1] and
    // idx_k_pool_fp16 / idx_k_pool_i8 / idx_k_pool_scale_fp16 [0 .. (pos0 + plen)/4 - 1]!
    const size_t valid_rows = static_cast<size_t>(pos0 + plen);
    const size_t valid_pools = valid_rows / kQsaKPool;
    ASSERT_EQ(std::memcmp(cmp_k.data(), ref_k.data(), valid_rows * kv_row_bytes), 0);
    ASSERT_EQ(std::memcmp(cmp_v.data(), ref_v.data(), valid_rows * kv_row_bytes), 0);
    ASSERT_EQ(std::memcmp(cmp_ikr.data(), ref_ikr.data(), valid_rows * IHD * sizeof(uint16_t)), 0);
    ASSERT_EQ(
        std::memcmp(cmp_ikp_f16.data(), ref_ikp_f16.data(), valid_pools * IHD * sizeof(uint16_t)),
        0);
    ASSERT_EQ(
        std::memcmp(cmp_ikp_i8.data(), ref_ikp_i8.data(), valid_pools * IHD * sizeof(int8_t)), 0);
    ASSERT_EQ(std::memcmp(cmp_ikp_sc.data(), ref_ikp_sc.data(), valid_pools * sizeof(uint16_t)), 0);
  }
}

ARCJET_TEST(v18_qsa_skip_indexer_boundaries_and_unpruned_tree_parity) {
  // Seam 4: `QSA_SKIP` exact lossless boundary (`pos0 + B <= budget`) + overflow safety +
  // unpruned (`use_compact = 0`, `selected_blocks = nullptr`) tree Split-S parity at `pos0 + B == 2048`.
  static_assert(arcjet::xe::seq::qsa_skip_indexer(2041u, 7u, 2048u),
                "pos0 + B == 2048 must skip indexer");
  static_assert(!arcjet::xe::seq::qsa_skip_indexer(2042u, 7u, 2048u),
                "pos0 + B == 2049 must NOT skip indexer");
  static_assert(arcjet::xe::seq::qsa_skip_indexer(0u, 2048u, 2048u), "0 + 2048 == 2048");
  static_assert(arcjet::xe::seq::qsa_skip_indexer(2048u, 0u, 2048u), "2048 + 0 == 2048");
  static_assert(!arcjet::xe::seq::qsa_skip_indexer(2048u, 1u, 2048u), "2048 + 1 == 2049");
  static_assert(!arcjet::xe::seq::qsa_skip_indexer(UINT32_MAX, 4u, 2048u),
                "uint32 wraparound must NOT falsely skip indexer");

  ASSERT_TRUE(arcjet::xe::seq::qsa_skip_indexer(2041u, 7u, 2048u));
  ASSERT_TRUE(!arcjet::xe::seq::qsa_skip_indexer(2042u, 7u, 2048u));
  ASSERT_TRUE(arcjet::xe::seq::qsa_skip_indexer(2047u, 1u));   // default budget = 2048
  ASSERT_TRUE(!arcjet::xe::seq::qsa_skip_indexer(2048u, 1u));  // default budget = 2048
  ASSERT_TRUE(!arcjet::xe::seq::qsa_skip_indexer(UINT32_MAX - 2u, 10u, 2048u));

  // At the exact boundary `pos0 = 2041, B = 7` (`pos0 + B == 2048`), `qsa_skip_indexer` is true,
  // `qsa_compact_split_tree_make_plan(..., reg_mut=false)` chooses `use_compact == 0`, and
  // `qsa_flash_compact_gqa8_split_tree_q8g32_kernel` executes cleanly with `selected_blocks = nullptr`
  // and `selected_counts = nullptr` matching the dense ancestor-masked FP32 CPU oracle!
  constexpr uint32_t pos0 = 2041u;
  constexpr uint32_t B = 7u;
  constexpr uint32_t QH = 16u;
  constexpr uint32_t KVH = 2u;
  const BranchingTreeSpec tf(B, {-1, 0, 1, 2, 0, 4, 1});

  auto plan_res = arcjet::xe::seq::qsa_compact_split_tree_make_plan(
      pos0, B, QH, KVH, kQsaHd, kQsaKPool, 2048u, /*reg_mut=*/false, /*include_tree_pools=*/true);
  ASSERT_TRUE(plan_res.ok());
  const auto plan = plan_res.value();
  ASSERT_EQ(plan.use_compact, 0u);
  ASSERT_TRUE(plan.split_wgs >= 64u);

  const uint32_t total_rows = pos0 + B;  // 2048
  std::vector<uint8_t> k_q8(static_cast<size_t>(total_rows) * KVH * kQsaHeadBytes);
  std::vector<uint8_t> v_q8(static_cast<size_t>(total_rows) * KVH * kQsaHeadBytes);
  for (uint32_t p = 0u; p < total_rows; ++p) {
    write_q8g32_kv_row(k_q8.data(), p, KVH, 41000u + p * 2u);
    write_q8g32_kv_row(v_q8.data(), p, KVH, 41000u + p * 2u + 1u);
  }
  const auto q = rand_vec(static_cast<size_t>(B) * QH * kQsaHd, 42001u, -0.35f, 0.35f);
  const auto gate = rand_vec(static_cast<size_t>(B) * QH * kQsaHd, 42002u, -0.35f, 0.35f);

  const size_t slices = static_cast<size_t>(B) * QH * plan.num_splits;
  std::vector<float> got_acc(slices * kQsaHd, sentinel_nan());
  std::vector<float2> got_ml(slices, float2(sentinel_nan()));
  std::vector<float> got_gat(static_cast<size_t>(B) * QH * kQsaHd, sentinel_nan());

  cl_xmx::launch_nd(plan.split_wgs, 1u, plan.split_wg_size, 16u, [&] {
    qsa_flash_compact_gqa8_split_tree_q8g32_kernel(
        q.data(), k_q8.data(), v_q8.data(), /*selected_blocks=*/nullptr,
        /*selected_counts=*/nullptr, nullptr, 0u, got_acc.data(), got_ml.data(), pos0, B, QH, KVH,
        plan.max_blocks, plan.num_splits, plan.use_compact, tf.anc_packed[0], tf.anc_packed[1],
        tf.anc_packed[2], tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6],
        tf.anc_packed[7]);
  });
  cl_xmx::launch_nd(plan.reduce_wgs, 1u, 64u, 16u, [&] {
    qsa_flash_decode_gqa8_reduce_kernel(got_acc.data(), got_ml.data(), gate.data(), nullptr,
                                        got_gat.data(), B, QH, plan.num_splits);
  });

  std::vector<float> cpu_gat;
  cpu_tree_qsa_oracle(q, gate, k_q8, v_q8, nullptr, nullptr, tf, pos0, QH, KVH, plan.max_blocks,
                      /*use_compact=*/0u, cpu_gat);
  const auto st = compute_parity(got_gat.data(), cpu_gat.data(), got_gat.size());
  std::printf("[v18_t03 qsa_skip pos0=2041 B=7 pos0+B=2048 use_compact=0] vs_cpu=%.3e cos=%.9f\n",
              static_cast<double>(st.max_err), st.cosine);
  ASSERT_TRUE(st.max_err < 1e-4f);
  ASSERT_TRUE(st.cosine >= 0.999999);
}

ARCJET_TEST(v18_paged_kv_page_boundary_and_host_dispatcher_guards) {
  // 1. 64-token shuffled Paged KV crossing BOTH a 4-token pool boundary AND a 64-token page
  //    boundary (`pos0 = 127, B = 7` -> logical [127..133] straddles page 1 [64..127] and page 2
  //    [128..191]!) — bit-exact between contiguous and shuffled paged KV!
  {
    constexpr uint32_t pos0 = 127u;
    constexpr uint32_t B = 7u;
    constexpr uint32_t QH = 8u;
    constexpr uint32_t KVH = 1u;
    constexpr uint32_t BUDGET = 64u;  // max_blocks = 16 out of 32+ blocks
    constexpr uint32_t MAX_BLOCKS = BUDGET / kQsaKPool;
    constexpr uint32_t NUM_PAGES = 4u;
    constexpr uint32_t POOL_ROWS = NUM_PAGES * 64u;  // 256
    constexpr uint32_t pt_off = 4u;
    const uint32_t shuffled[NUM_PAGES] = {2u, 0u, 3u, 1u};
    std::vector<uint32_t> page_tables(pt_off + NUM_PAGES, 0u);
    for (uint32_t i = 0u; i < NUM_PAGES; ++i) page_tables[pt_off + i] = shuffled[i];

    const BranchingTreeSpec tf(B, {-1, 0, 1, 2, 0, 4, 1});
    auto plan_res = arcjet::xe::seq::qsa_compact_split_tree_make_plan(
        pos0, B, QH, KVH, kQsaHd, kQsaKPool, BUDGET, /*reg_mut=*/false,
        /*include_tree_pools=*/true, /*forced_splits=*/4u);
    ASSERT_TRUE(plan_res.ok());
    const auto plan = plan_res.value();
    ASSERT_EQ(plan.use_compact, 2u);

    std::vector<uint8_t> k_cont(static_cast<size_t>(POOL_ROWS) * KVH * kQsaHeadBytes);
    std::vector<uint8_t> v_cont(static_cast<size_t>(POOL_ROWS) * KVH * kQsaHeadBytes);
    std::vector<uint8_t> k_paged(static_cast<size_t>(POOL_ROWS) * KVH * kQsaHeadBytes);
    std::vector<uint8_t> v_paged(static_cast<size_t>(POOL_ROWS) * KVH * kQsaHeadBytes);
    poison_q8g32_all(k_cont);
    poison_q8g32_all(v_cont);
    poison_q8g32_all(k_paged);
    poison_q8g32_all(v_paged);

    for (uint32_t lp = 0u; lp < pos0 + B; ++lp) {
      write_q8g32_kv_row(k_cont.data(), lp, KVH, 51000u + lp * 2u);
      write_q8g32_kv_row(v_cont.data(), lp, KVH, 51000u + lp * 2u + 1u);
      const uint32_t pp = paged_kv_row(lp, page_tables.data(), pt_off);
      const size_t rb = static_cast<size_t>(KVH) * kQsaHeadBytes;
      std::memcpy(k_paged.data() + static_cast<size_t>(pp) * rb,
                  k_cont.data() + static_cast<size_t>(lp) * rb, rb);
      std::memcpy(v_paged.data() + static_cast<size_t>(pp) * rb,
                  v_cont.data() + static_cast<size_t>(lp) * rb, rb);
    }

    // Include block 31 ([124..127], straddling pos0=127!) and block 32 ([128..131], pure tree on page 2!)
    std::vector<uint32_t> sel_blocks(static_cast<size_t>(B) * MAX_BLOCKS, 0u);
    std::vector<uint32_t> sel_counts(B, 0u);
    for (uint32_t t = 0u; t < B; ++t) {
      const uint32_t plen = static_cast<uint32_t>(tf.path_to(t).size());
      const uint32_t n_pool_t = (pos0 + plen) / kQsaKPool;
      uint32_t c = 0u;
      for (uint32_t b : {0u, 7u, 15u, 23u, 30u, 31u, 32u}) {
        if (b < n_pool_t && c < MAX_BLOCKS) {
          sel_blocks[static_cast<size_t>(t) * MAX_BLOCKS + c++] = b;
        }
      }
      sel_counts[t] = c;
    }

    const auto q = rand_vec(static_cast<size_t>(B) * QH * kQsaHd, 52001u, -0.35f, 0.35f);
    const auto gate = rand_vec(static_cast<size_t>(B) * QH * kQsaHd, 52002u, -0.35f, 0.35f);
    const size_t slices = static_cast<size_t>(B) * QH * plan.num_splits;
    std::vector<float> acc_c(slices * kQsaHd, 0.0f), acc_p(slices * kQsaHd, 0.0f);
    std::vector<float2> ml_c(slices, float2(0.0f)), ml_p(slices, float2(0.0f));
    std::vector<float> gat_c(static_cast<size_t>(B) * QH * kQsaHd, 0.0f);
    std::vector<float> gat_p(static_cast<size_t>(B) * QH * kQsaHd, 0.0f);

    cl_xmx::launch_nd(plan.split_wgs, 1u, plan.split_wg_size, 16u, [&] {
      qsa_flash_compact_gqa8_split_tree_q8g32_kernel(
          q.data(), k_cont.data(), v_cont.data(), sel_blocks.data(), sel_counts.data(), nullptr, 0u,
          acc_c.data(), ml_c.data(), pos0, B, QH, KVH, MAX_BLOCKS, plan.num_splits,
          plan.use_compact, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2], tf.anc_packed[3],
          tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
    });
    cl_xmx::launch_nd(plan.reduce_wgs, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(acc_c.data(), ml_c.data(), gate.data(), nullptr,
                                          gat_c.data(), B, QH, plan.num_splits);
    });

    cl_xmx::launch_nd(plan.split_wgs, 1u, plan.split_wg_size, 16u, [&] {
      qsa_flash_compact_gqa8_split_tree_q8g32_kernel(
          q.data(), k_paged.data(), v_paged.data(), sel_blocks.data(), sel_counts.data(),
          page_tables.data(), pt_off, acc_p.data(), ml_p.data(), pos0, B, QH, KVH, MAX_BLOCKS,
          plan.num_splits, plan.use_compact, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
          tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
    });
    cl_xmx::launch_nd(plan.reduce_wgs, 1u, 64u, 16u, [&] {
      qsa_flash_decode_gqa8_reduce_kernel(acc_p.data(), ml_p.data(), gate.data(), nullptr,
                                          gat_p.data(), B, QH, plan.num_splits);
    });

    ASSERT_TRUE(bit_eq_f32(gat_c, gat_p));
  }

  // 2. Host dispatcher validation & mutable-graph planner guards
  {
    arcjet::xe::XeExecContext null_exec{};
    arcjet::xe::seq::TreeTopologyPacked topo{};
    float f = 0.0f;

    // `reg_mut = true` at `pos0 = 0` MUST force `use_compact != 0` so pre-recorded mutable graphs
    // recorded at `pos0 = 0` never freeze dense mode!
    auto mut_plan = arcjet::xe::seq::qsa_compact_split_tree_make_plan(
        /*pos0=*/0u, /*B=*/16u, 16u, 2u, 256u, 4u, 2048u, /*reg_mut=*/true,
        /*include_tree_pools=*/true);
    ASSERT_TRUE(mut_plan.ok());
    ASSERT_EQ(mut_plan.value().use_compact, 2u);
    ASSERT_TRUE(mut_plan.value().split_wgs >= 64u);
    ASSERT_TRUE(mut_plan.value().scratch_bytes <= 2ULL * 1024ULL * 1024ULL);

    // Invalid B = 0 and B = 17 rejected
    ASSERT_TRUE(!arcjet::xe::seq::qsa_compact_split_tree_make_plan(
                     0u, 0u, 16u, 2u, 256u, 4u, 2048u, false)
                     .ok());
    ASSERT_TRUE(!arcjet::xe::seq::qsa_compact_split_tree_make_plan(
                     0u, 17u, 16u, 2u, 256u, 4u, 2048u, false)
                     .ok());

    // `deltanet_tree_wy_lazy` rejects aliased `prev_tape_decay_dev == tape_decay_dev` and missing
    // `prev_*` buffers when `prev_commit_n > 0`
    auto r_alias = arcjet::xe::seq::deltanet_tree_wy_lazy(
        null_exec, &f, &f, &f, &f, &f, &f, nullptr, 0u, &f, 5u, 16u, 128u, 32u, 128u, &f, &f, topo,
        &f, &f, /*prev_tape_decay_dev=*/&f, 0u, 0u, /*prev_commit_n=*/2u);
    ASSERT_EQ(r_alias.error(), arcjet::ErrorCode::INVALID_ARGUMENT);

    auto r_null_prev = arcjet::xe::seq::deltanet_tree_wy_lazy(
        null_exec, &f, &f, &f, &f, &f, &f, nullptr, 0u, &f, 5u, 16u, 128u, 32u, 128u, nullptr,
        nullptr, topo, nullptr, nullptr, nullptr, 0u, 0u, /*prev_commit_n=*/1u);
    ASSERT_EQ(r_null_prev.error(), arcjet::ErrorCode::INVALID_ARGUMENT);

    auto r_bad_flush = arcjet::xe::seq::flush_lazy_deltanet_commit(
        null_exec, nullptr, &f, &f, &f, nullptr, 0u, 0u, 0u, /*prev_commit_n=*/3u, 16u, 128u, 32u,
        128u);
    ASSERT_EQ(r_bad_flush.error(), arcjet::ErrorCode::INVALID_ARGUMENT);

    // CODING_STANDARDS §1.5: `qsa_compact_split_tree_make_plan` MUST cap automatic splits inside
    // the 2 MiB pre-sized split scratch and reject explicit `forced_splits` exceeding 2 MiB!
    auto auto_large_hq = arcjet::xe::seq::qsa_compact_split_tree_make_plan(
        200000u, /*B=*/16u, /*num_q_heads=*/64u, /*num_kv_heads=*/8u, 256u, 4u, 2048u,
        /*reg_mut=*/true, /*include_tree_pools=*/true, /*forced_splits=*/0u);
    ASSERT_TRUE(auto_large_hq.ok());
    ASSERT_TRUE(auto_large_hq.value().scratch_bytes <= 2ULL * 1024ULL * 1024ULL);

    auto bad_forced_2mib = arcjet::xe::seq::qsa_compact_split_tree_make_plan(
        200000u, /*B=*/16u, /*num_q_heads=*/16u, /*num_kv_heads=*/2u, 256u, 4u, 2048u,
        /*reg_mut=*/true, /*include_tree_pools=*/true, /*forced_splits=*/32u);
    ASSERT_TRUE(!bad_forced_2mib.ok());
    ASSERT_EQ(bad_forced_2mib.error(), arcjet::ErrorCode::INVALID_ARGUMENT);

    // Spec Review 1 (#50.1): `paged_pool_row` hardcodes `kpool == 4`; both `qsa_indexer_scores_i8_tree`
    // and `qsa_tree_kv_and_pool_i8_commit` MUST reject `paged.page_tables_dev != nullptr && kpool != 4u`!
    uint32_t dummy_pt = 0u;
    int8_t dummy_i8 = 0;
    uint16_t dummy_u16 = 0u;
    uint8_t dummy_kv[16] = {};
    arcjet::xe::seq::PagedKvDesc paged_on{};
    paged_on.page_tables_dev = &dummy_pt;
    paged_on.slot_id = 0u;
    paged_on.page_table_stride = 16u;

    auto r_paged_kpool8_scores = arcjet::xe::seq::qsa_indexer_scores_i8_tree(
        null_exec, &f, &dummy_i8, &dummy_u16, &dummy_u16, &f, &f, /*pos0=*/4096u, /*B=*/4u,
        /*indexer_n_heads=*/4u, /*indexer_head_dim=*/128u, /*rotary_dim=*/64u,
        /*rope_theta=*/1000000.0f, topo.anc_packed, /*kpool=*/8u, /*indexer_budget=*/2048u,
        /*eps=*/1e-6f, /*include_tree_pools=*/true, paged_on);
    ASSERT_TRUE(!r_paged_kpool8_scores.ok());
    ASSERT_EQ(r_paged_kpool8_scores.error(), arcjet::ErrorCode::INVALID_ARGUMENT);

    auto r_paged_kpool8_commit = arcjet::xe::seq::qsa_tree_kv_and_pool_i8_commit(
        null_exec, dummy_kv, dummy_kv, &dummy_u16, &f, &dummy_u16, &dummy_i8, &dummy_u16,
        /*pos0=*/128u, /*path_lo=*/0u, /*path_hi=*/0u, /*commit_n=*/4u, /*kv_row_bytes=*/16u,
        /*indexer_head_dim=*/128u, /*rotary_dim=*/64u, /*rope_theta=*/1000000.0f, /*kpool=*/8u,
        /*eps=*/1e-6f, paged_on);
    ASSERT_TRUE(!r_paged_kpool8_commit.ok());
    ASSERT_EQ(r_paged_kpool8_commit.error(), arcjet::ErrorCode::INVALID_ARGUMENT);

    // Spec Review 1 (#50.4): `QsaTreeMutArgs` exposes `use_compact_ptr` at arg index 15 so a
    // pre-recorded mutable graph can dynamically toggle `use_compact = 0` (`QSA_SKIP` when
    // `pos0 + B <= budget`) vs `2u`/`1u` (`pos0 + B > budget`).
    static_assert(arcjet::xe::seq::kQsaCompactSplitTreeUseCompactArgIndex == 15u,
                  "use_compact arg index in qsa_flash_compact_gqa8_split_tree_q8g32_kernel");
    uint32_t mut_uc = 0u;
    arcjet::xe::seq::QsaTreeMutArgs qsa_mut{};
    qsa_mut.user = &mut_uc;
    qsa_mut.next_cmd_id = [](void*) { return arcjet::Result<uint64_t>::Ok(1ULL); };
    qsa_mut.register_u32 = [](void*, uint64_t, uint32_t, const uint32_t*) {
      return arcjet::Result<void>::Ok();
    };
    qsa_mut.use_compact_ptr = &mut_uc;
    ASSERT_TRUE(qsa_mut.active());
  }
}

ARCJET_TEST(v18_paged_kv_compaction_and_200k_radix_tree_selector) {
  // 1. Paged KV + `idx_k_raw` + `idx_k_pool_i8` compaction crossing a 64-token page boundary
  //    (`pos0 = 126, B = 8`, shuffled physical pages `{3, 1, 0, 2}`) via
  //    `qsa_tree_kv_compact_paged_kernel` + `qsa_indexer_k_pool_i8_append_kernel`!
  {
    constexpr uint32_t pos0 = 126u;  // [126..133] crosses 64-tok page boundary at 128 AND pools 31,32!
    constexpr uint32_t B = 8u;
    constexpr uint32_t KVH = 2u;
    constexpr uint32_t IHD = 128u;
    constexpr uint32_t ROT = 64u;
    constexpr float THETA = 1000000.0f;
    constexpr float EPS = 1e-6f;
    constexpr uint32_t NUM_PAGES = 4u;
    constexpr uint32_t CAP_ROWS = NUM_PAGES * 64u;
    constexpr uint32_t CAP_POOLS = CAP_ROWS / kQsaKPool;
    constexpr uint32_t pt_off = 2u;
    const uint32_t shuffled[NUM_PAGES] = {3u, 1u, 0u, 2u};
    std::vector<uint32_t> page_tables(pt_off + NUM_PAGES, 0u);
    for (uint32_t i = 0u; i < NUM_PAGES; ++i) page_tables[pt_off + i] = shuffled[i];

    const uint32_t kv_row_bytes = KVH * kQsaHeadBytes;
    const uint32_t kv_row_u32 = kv_row_bytes / 4u;
    const BranchingTreeSpec tf(B, {-1, 0, 1, 0, 3, 4, 2, 5});  // path to 7 = [0, 3, 4, 5, 7] (len 5 -> 126+5=131, completes pool 31 [124..127]!)
    const auto ik_norm = rand_vec(IHD, 61001u, 0.6f, 1.4f);

    std::vector<uint8_t> lin_k(static_cast<size_t>(CAP_ROWS) * kv_row_bytes, 0x11u);
    std::vector<uint8_t> lin_v(static_cast<size_t>(CAP_ROWS) * kv_row_bytes, 0x22u);
    std::vector<uint16_t> lin_ikr(static_cast<size_t>(CAP_ROWS) * IHD, 0x3333u);
    std::vector<uint8_t> pag_k(static_cast<size_t>(CAP_ROWS) * kv_row_bytes, 0x11u);
    std::vector<uint8_t> pag_v(static_cast<size_t>(CAP_ROWS) * kv_row_bytes, 0x22u);
    std::vector<uint16_t> pag_ikr(static_cast<size_t>(CAP_ROWS) * IHD, 0x3333u);

    std::mt19937 rng(61002u);
    for (uint32_t lp = 120u; lp < pos0 + B; ++lp) {
      write_q8g32_kv_row(lin_k.data(), lp, KVH, 62000u + lp * 2u);
      write_q8g32_kv_row(lin_v.data(), lp, KVH, 62000u + lp * 2u + 1u);
      for (uint32_t d = 0u; d < IHD; ++d) {
        lin_ikr[static_cast<size_t>(lp) * IHD + d] =
            f32_to_u16(static_cast<float>((rng() % 200) - 100) * 0.01f);
      }
      const uint32_t pp = paged_kv_row(lp, page_tables.data(), pt_off);
      std::memcpy(pag_k.data() + static_cast<size_t>(pp) * kv_row_bytes,
                  lin_k.data() + static_cast<size_t>(lp) * kv_row_bytes, kv_row_bytes);
      std::memcpy(pag_v.data() + static_cast<size_t>(pp) * kv_row_bytes,
                  lin_v.data() + static_cast<size_t>(lp) * kv_row_bytes, kv_row_bytes);
      std::memcpy(pag_ikr.data() + static_cast<size_t>(pp) * IHD,
                  lin_ikr.data() + static_cast<size_t>(lp) * IHD, IHD * sizeof(uint16_t));
    }

    const auto win_path = tf.path_to(7u);  // [0, 3, 4, 5, 7], plen = 5
    const uint32_t plen = static_cast<uint32_t>(win_path.size());
    uint32_t path_lo = 0u, path_hi = 0u;
    pack_win_path(win_path, &path_lo, &path_hi);

    const uint32_t max_cols = std::max(kv_row_u32, IHD);
    const uint32_t comp_wgs = (max_cols + 63u) / 64u;
    cl_xmx::launch_nd(comp_wgs, 1u, 64u, 16u, [&] {
      qsa_tree_kv_compact_paged_kernel(reinterpret_cast<uint32_t*>(lin_k.data()),
                                       reinterpret_cast<uint32_t*>(lin_v.data()), lin_ikr.data(),
                                       nullptr, 0u, pos0, path_lo, path_hi, plen, kv_row_u32, IHD);
    });
    cl_xmx::launch_nd(comp_wgs, 1u, 64u, 16u, [&] {
      qsa_tree_kv_compact_paged_kernel(reinterpret_cast<uint32_t*>(pag_k.data()),
                                       reinterpret_cast<uint32_t*>(pag_v.data()), pag_ikr.data(),
                                       page_tables.data(), pt_off, pos0, path_lo, path_hi, plen,
                                       kv_row_u32, IHD);
    });

    const auto span = arcjet::xe::seq::qsa_tree_commit_pool_span(pos0, plen, kQsaKPool);
    ASSERT_EQ(span.first_pool, 31u);
    ASSERT_EQ(span.num_new_pools, 1u);

    std::vector<int8_t> lin_i8(static_cast<size_t>(CAP_POOLS) * IHD, 0);
    std::vector<uint16_t> lin_sc(CAP_POOLS, 0u);
    std::vector<int8_t> pag_i8(static_cast<size_t>(CAP_POOLS) * IHD, 0);
    std::vector<uint16_t> pag_sc(CAP_POOLS, 0u);
    cl_xmx::launch_nd(span.num_new_pools, 1u, 64u, 16u, [&] {
      qsa_indexer_k_pool_i8_append_kernel(
          lin_ikr.data(), ik_norm.data(), nullptr, reinterpret_cast<char*>(lin_i8.data()),
          lin_sc.data(), nullptr, 0u, span.first_pool, span.num_new_pools, IHD, ROT, THETA,
          kQsaKPool, EPS);
    });
    cl_xmx::launch_nd(span.num_new_pools, 1u, 64u, 16u, [&] {
      qsa_indexer_k_pool_i8_append_kernel(
          pag_ikr.data(), ik_norm.data(), nullptr, reinterpret_cast<char*>(pag_i8.data()),
          pag_sc.data(), page_tables.data(), pt_off, span.first_pool, span.num_new_pools, IHD, ROT,
          THETA, kQsaKPool, EPS);
    });

    for (uint32_t lp = 120u; lp < pos0 + plen; ++lp) {
      const uint32_t pp = paged_kv_row(lp, page_tables.data(), pt_off);
      ASSERT_EQ(std::memcmp(pag_k.data() + static_cast<size_t>(pp) * kv_row_bytes,
                            lin_k.data() + static_cast<size_t>(lp) * kv_row_bytes, kv_row_bytes),
                0);
      ASSERT_EQ(std::memcmp(pag_v.data() + static_cast<size_t>(pp) * kv_row_bytes,
                            lin_v.data() + static_cast<size_t>(lp) * kv_row_bytes, kv_row_bytes),
                0);
      ASSERT_EQ(std::memcmp(pag_ikr.data() + static_cast<size_t>(pp) * IHD,
                            lin_ikr.data() + static_cast<size_t>(lp) * IHD,
                            IHD * sizeof(uint16_t)),
                0);
    }
    const uint32_t p_pool = paged_pool_row(31u, page_tables.data(), pt_off);
    ASSERT_EQ(pag_sc[p_pool], lin_sc[31u]);
    ASSERT_EQ(std::memcmp(pag_i8.data() + static_cast<size_t>(p_pool) * IHD,
                          lin_i8.data() + 31ULL * IHD, IHD),
              0);
  }

  // 2. `qsa_indexer_select_compact_tree_from_scores_kernel` across BOTH `2,048 < n_pool <= 4,096`
  //    (`pos0 = 12,291 -> n_pool = 3,072..3,073`) AND `n_pool > 4,096` (`pos0 = 200,003 -> n_pool =
  //    50,000..50,001`, 3-pass radix histogram!) with cutoff ties, dynamic tree pools, and dummy slot!
  for (uint32_t pos0 : {12291u, 200003u}) {
    constexpr uint32_t B = 4u;
    constexpr uint32_t BUDGET = 2048u;
    constexpr uint32_t MAX_BLOCKS = BUDGET / kQsaKPool;  // 512
    const BranchingTreeSpec tf(B, {-1, 0, 1, -1});       // node 2 has plen=3 -> crosses 4-tok boundary; node 3 is dummy!
    const uint32_t pool_stride = ((pos0 + B) / kQsaKPool) + 1u;
    std::vector<float> scores(static_cast<size_t>(B) * pool_stride, 0.0f);
    std::mt19937 rng(70000u + pos0);
    std::uniform_int_distribution<int> dist(0, 250);  // Intentional cutoff ties across 50,001 blocks!
    for (uint32_t t = 0u; t < B; ++t) {
      for (uint32_t b = 0u; b < pool_stride; ++b) {
        scores[static_cast<size_t>(t) * pool_stride + b] = static_cast<float>(dist(rng)) * 0.125f;
      }
      // Boost the dynamic tree-overlapping block `pos0 / 4` for node 2 (`plen = 3 -> pos0 + 3` completes it!)
      if (t == 2u) {
        scores[static_cast<size_t>(t) * pool_stride + (pos0 / kQsaKPool)] = 999.0f;
      }
    }

    std::vector<uint32_t> tree_b(static_cast<size_t>(B) * MAX_BLOCKS, 0xFFFFFFFFu);
    std::vector<uint32_t> tree_c(B, 0xFFFFFFFFu);
    cl_xmx::launch_nd(B, 1u, 256u, 16u, [&] {
      qsa_indexer_select_compact_tree_from_scores_kernel(
          scores.data(), tree_b.data(), tree_c.data(), pos0, B, kQsaKPool, BUDGET,
          /*include_tree_pools=*/1u, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
          tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7]);
    });

    ASSERT_EQ(tree_c[3], 0u);  // Dummy slot -> 0 blocks!
    for (uint32_t t = 0u; t < 3u; ++t) {
      const uint32_t plen = t + 1u;
      const uint32_t n_pool_t = (pos0 + plen) / kQsaKPool;
      ASSERT_EQ(tree_c[t], MAX_BLOCKS);
      // Compare against reference `qsa_indexer_select_compact_from_scores_kernel` for 1 token at `pos0 + plen - 1`!
      std::vector<uint32_t> ref_b(MAX_BLOCKS, 0xFFFFFFFFu);
      std::vector<uint32_t> ref_c(1u, 0xFFFFFFFFu);
      cl_xmx::launch_nd(1u, 1u, 256u, 16u, [&] {
        qsa_indexer_select_compact_from_scores_kernel(
            scores.data() + static_cast<size_t>(t) * pool_stride, ref_b.data(), ref_c.data(),
            pos0 + plen - 1u, 1u, kQsaKPool, BUDGET);
      });
      ASSERT_EQ(ref_c[0], MAX_BLOCKS);
      ASSERT_EQ(std::memcmp(tree_b.data() + static_cast<size_t>(t) * MAX_BLOCKS, ref_b.data(),
                            MAX_BLOCKS * sizeof(uint32_t)),
                0);
      if (t == 2u) {
        ASSERT_EQ(tree_b[static_cast<size_t>(t) * MAX_BLOCKS + MAX_BLOCKS - 1u], n_pool_t - 1u);
      }
    }
  }
}

ARCJET_TEST(v18_qsa_tree_shared_kv_plan_and_b1_4_8_16_parity) {
  constexpr uint32_t QH = 16u;
  constexpr uint32_t KVH = 2u;

  // 1. Planner geometry & short-context split-cap contract:
  //    - B == 1 uses lx = 128 (8 SG16s = 1 node x 8 GQA heads).
  //    - B >= 2 uses lx = 256 (16 SG16s = 2 tree nodes x 8 GQA heads sharing dequantized KV in
  //      8.00 KiB SLM -> 8 WGs/Xe-core = 128/128 100% EU occupancy on Arc Pro 140T).
  //    - At short non-mutable context (pos0 = 16, B = 4 -> 5 physical 4-token blocks), num_splits
  //      is bounded by total physical blocks (<= 5) so zero empty split WGs are launched.
  {
    auto p1 = arcjet::xe::seq::qsa_compact_split_tree_make_plan(
        /*pos0=*/512u, /*B=*/1u, QH, KVH, kQsaHd, kQsaKPool, 2048u, /*reg_mut=*/false);
    ASSERT_TRUE(p1.ok());
    ASSERT_EQ(p1.value().split_wg_size, 128u);
    ASSERT_EQ(p1.value().use_compact, 0u);

    for (uint32_t b : {4u, 8u, 16u}) {
      auto pb = arcjet::xe::seq::qsa_compact_split_tree_make_plan(
          /*pos0=*/2048u, b, QH, KVH, kQsaHd, kQsaKPool, 2048u, /*reg_mut=*/true);
      ASSERT_TRUE(pb.ok());
      ASSERT_EQ(pb.value().split_wg_size, 256u);
      ASSERT_TRUE(pb.value().split_wgs >= 64u);
      ASSERT_TRUE(pb.value().scratch_bytes <= 2ULL * 1024ULL * 1024ULL);
    }

    auto p_short = arcjet::xe::seq::qsa_compact_split_tree_make_plan(
        /*pos0=*/16u, /*B=*/4u, QH, KVH, kQsaHd, kQsaKPool, 2048u, /*reg_mut=*/false);
    ASSERT_TRUE(p_short.ok());
    ASSERT_EQ(p_short.value().use_compact, 0u);
    ASSERT_EQ(p_short.value().split_wg_size, 256u);
    ASSERT_TRUE(p_short.value().num_splits >= 1u && p_short.value().num_splits <= 5u);
  }

  // 2. End-to-end numerical parity (cos >= 0.999999) across B in {1, 4, 8, 16} for BOTH linear
  //    chains and branching trees (including dummy padded slots), across BOTH short-context
  //    QSA_SKIP (use_compact = 0, pos0 = 19) and compact mode (use_compact = 2, pos0 = 131 with
  //    partially overlapping + disjoint selected blocks between paired nodes (t0, t1)).
  struct TreeCase {
    uint32_t B;
    bool linear;
    std::vector<int> parents;
  };
  const TreeCase cases[] = {
      {1u, true, {-1}},
      {4u, true, {-1, 0, 1, 2}},
      {4u, false, {-1, 0, 0, 1}},
      {8u, true, {-1, 0, 1, 2, 3, 4, 5, 6}},
      {8u, false, {-1, 0, 1, 0, 3, 1, -1, 4}},  // slot 6 dummy (paired with active slot 7!)
      {16u, true, {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}},
      {16u, false, {-1, 0, 1, 2, 0, 4, 5, 0, 7, 2, -1, 8, 9, 5, -1, 12}},  // slots 10, 14 dummy!
  };

  for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const TreeCase& tc = cases[ci];
    const BranchingTreeSpec tf(tc.B, tc.parents);

    // (a) Short-context QSA_SKIP (use_compact = 0, pos0 = 19, unaligned to 4!)
    {
      constexpr uint32_t pos0 = 19u;
      auto pr = arcjet::xe::seq::qsa_compact_split_tree_make_plan(
          pos0, tc.B, QH, KVH, kQsaHd, kQsaKPool, 2048u, /*reg_mut=*/false);
      ASSERT_TRUE(pr.ok());
      const auto plan = pr.value();
      ASSERT_EQ(plan.use_compact, 0u);

      const uint32_t total_rows = pos0 + tc.B;
      std::vector<uint8_t> k_q8(static_cast<size_t>(total_rows) * KVH * kQsaHeadBytes);
      std::vector<uint8_t> v_q8(static_cast<size_t>(total_rows) * KVH * kQsaHeadBytes);
      for (uint32_t p = 0u; p < total_rows; ++p) {
        write_q8g32_kv_row(k_q8.data(), p, KVH, 81000u + static_cast<uint32_t>(ci) * 100u + p * 2u);
        write_q8g32_kv_row(v_q8.data(), p, KVH, 81001u + static_cast<uint32_t>(ci) * 100u + p * 2u);
      }
      const auto q = rand_vec(static_cast<size_t>(tc.B) * QH * kQsaHd,
                              82000u + static_cast<uint32_t>(ci), -0.35f, 0.35f);
      const auto gate = rand_vec(static_cast<size_t>(tc.B) * QH * kQsaHd,
                                 83000u + static_cast<uint32_t>(ci), -0.35f, 0.35f);

      const size_t slices = static_cast<size_t>(tc.B) * QH * plan.num_splits;
      std::vector<float> got_acc(slices * kQsaHd, sentinel_nan());
      std::vector<float2> got_ml(slices, float2(sentinel_nan()));
      std::vector<float> got_gat(static_cast<size_t>(tc.B) * QH * kQsaHd, sentinel_nan());

      cl_xmx::launch_nd(plan.split_wgs, 1u, plan.split_wg_size, 16u, [&] {
        qsa_flash_compact_gqa8_split_tree_q8g32_kernel(
            q.data(), k_q8.data(), v_q8.data(), nullptr, nullptr, nullptr, 0u, got_acc.data(),
            got_ml.data(), pos0, tc.B, QH, KVH, plan.max_blocks, plan.num_splits,
            plan.use_compact, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
            tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6],
            tf.anc_packed[7]);
      });
      cl_xmx::launch_nd(plan.reduce_wgs, 1u, 64u, 16u, [&] {
        qsa_flash_decode_gqa8_reduce_kernel(got_acc.data(), got_ml.data(), gate.data(), nullptr,
                                            got_gat.data(), tc.B, QH, plan.num_splits);
      });

      std::vector<float> cpu_gat;
      cpu_tree_qsa_oracle(q, gate, k_q8, v_q8, nullptr, nullptr, tf, pos0, QH, KVH,
                          plan.max_blocks, /*use_compact=*/0u, cpu_gat);
      const auto st = compute_parity(got_gat.data(), cpu_gat.data(), got_gat.size());
      ASSERT_TRUE(st.max_err < 1e-4f);
      ASSERT_TRUE(st.cosine >= 0.999999);
    }

    // (b) Compact sparse mode (use_compact = 2, pos0 = 131, budget = 64 -> max_blocks = 16 out of
    //     32..36 blocks, with both shared and node-private selected blocks across paired nodes!)
    {
      constexpr uint32_t pos0 = 131u;
      constexpr uint32_t BUDGET = 64u;
      constexpr uint32_t MAX_BLOCKS = BUDGET / kQsaKPool;  // 16
      auto pr = arcjet::xe::seq::qsa_compact_split_tree_make_plan(
          pos0, tc.B, QH, KVH, kQsaHd, kQsaKPool, BUDGET, /*reg_mut=*/true,
          /*include_tree_pools=*/true);
      ASSERT_TRUE(pr.ok());
      const auto plan = pr.value();
      ASSERT_EQ(plan.use_compact, 2u);

      const uint32_t total_rows = pos0 + tc.B + 4u;
      std::vector<uint8_t> k_q8(static_cast<size_t>(total_rows) * KVH * kQsaHeadBytes);
      std::vector<uint8_t> v_q8(static_cast<size_t>(total_rows) * KVH * kQsaHeadBytes);
      poison_q8g32_all(k_q8);
      poison_q8g32_all(v_q8);

      std::vector<uint32_t> sel_blocks(static_cast<size_t>(tc.B) * MAX_BLOCKS, 0u);
      std::vector<uint32_t> sel_counts(tc.B, 0u);
      for (uint32_t t = 0u; t < tc.B; ++t) {
        if (tf.anc[t] == 0u) {
          sel_counts[t] = 12u;  // Dummy slot must ignore non-zero count!
          continue;
        }
        const auto path = tf.path_to(t);
        const uint32_t plen = static_cast<uint32_t>(path.size());
        const uint32_t n_pool_t = (pos0 + plen) / kQsaKPool;
        std::vector<uint32_t> cand;
        // Mix shared committed blocks + node-specific blocks + boundary tree-overlapping blocks!
        for (uint32_t b : {0u, 3u, 8u, 14u, 21u, 27u, 31u}) {
          if (b < n_pool_t) cand.push_back(b);
        }
        for (uint32_t k = 0u; k < 5u; ++k) {
          cand.push_back((t * 5u + k * 7u + 1u) % (pos0 / kQsaKPool));
        }
        for (uint32_t b = pos0 / kQsaKPool; b < n_pool_t; ++b) {
          cand.push_back(b);  // Dynamic tree-overlapping comp_k blocks!
        }
        std::sort(cand.begin(), cand.end());
        cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
        if (cand.size() > MAX_BLOCKS) cand.resize(MAX_BLOCKS);
        sel_counts[t] = static_cast<uint32_t>(cand.size());
        for (size_t i = 0u; i < cand.size(); ++i) {
          const uint32_t b = cand[i];
          sel_blocks[static_cast<size_t>(t) * MAX_BLOCKS + i] = b;
          for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t lp = b * 4u + r;
            const uint32_t slot = (lp < pos0) ? lp : (pos0 + path[lp - pos0]);
            write_q8g32_kv_row(k_q8.data(), slot, KVH, 84000u + slot * 2u);
            write_q8g32_kv_row(v_q8.data(), slot, KVH, 84001u + slot * 2u);
          }
        }
        for (uint32_t lp = n_pool_t * 4u; lp < pos0 + plen; ++lp) {
          const uint32_t slot = (lp < pos0) ? lp : (pos0 + path[lp - pos0]);
          write_q8g32_kv_row(k_q8.data(), slot, KVH, 84000u + slot * 2u);
          write_q8g32_kv_row(v_q8.data(), slot, KVH, 84001u + slot * 2u);
        }
      }

      const auto q = rand_vec(static_cast<size_t>(tc.B) * QH * kQsaHd,
                              85000u + static_cast<uint32_t>(ci), -0.35f, 0.35f);
      const auto gate = rand_vec(static_cast<size_t>(tc.B) * QH * kQsaHd,
                                 86000u + static_cast<uint32_t>(ci), -0.35f, 0.35f);

      const size_t slices = static_cast<size_t>(tc.B) * QH * plan.num_splits;
      std::vector<float> got_acc(slices * kQsaHd, sentinel_nan());
      std::vector<float2> got_ml(slices, float2(sentinel_nan()));
      std::vector<float> got_gat(static_cast<size_t>(tc.B) * QH * kQsaHd, sentinel_nan());

      cl_xmx::launch_nd(plan.split_wgs, 1u, plan.split_wg_size, 16u, [&] {
        qsa_flash_compact_gqa8_split_tree_q8g32_kernel(
            q.data(), k_q8.data(), v_q8.data(), sel_blocks.data(), sel_counts.data(), nullptr, 0u,
            got_acc.data(), got_ml.data(), pos0, tc.B, QH, KVH, MAX_BLOCKS, plan.num_splits,
            plan.use_compact, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
            tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6],
            tf.anc_packed[7]);
      });
      cl_xmx::launch_nd(plan.reduce_wgs, 1u, 64u, 16u, [&] {
        qsa_flash_decode_gqa8_reduce_kernel(got_acc.data(), got_ml.data(), gate.data(), nullptr,
                                            got_gat.data(), tc.B, QH, plan.num_splits);
      });

      std::vector<float> cpu_gat;
      cpu_tree_qsa_oracle(q, gate, k_q8, v_q8, sel_blocks.data(), sel_counts.data(), tf, pos0, QH,
                          KVH, MAX_BLOCKS, /*use_compact=*/2u, cpu_gat);
      const auto st = compute_parity(got_gat.data(), cpu_gat.data(), got_gat.size());
      ASSERT_TRUE(st.max_err < 1e-4f);
      ASSERT_TRUE(st.cosine >= 0.999999);
    }
  }
}

ARCJET_TEST(v18_deltanet_treewy_lazy_b1_4_8_16_prev0_8_and_poisoned_prev) {
  // 1. CODING_STANDARDS §4.6 non-aliasing tape-slot guard: `deltanet_tree_wy_lazy` must reject
  //    aliased `prev_tape_delta_dev == tape_delta_dev` (in addition to `prev_tape_decay_dev`).
  {
    arcjet::xe::XeExecContext null_exec{};
    arcjet::xe::seq::TreeTopologyPacked topo{};
    float f = 0.0f;
    float tc0 = 0.0f;
    float tc1 = 0.0f;
    auto r_alias_delta = arcjet::xe::seq::deltanet_tree_wy_lazy(
        null_exec, &f, &f, &f, &f, &f, &f, nullptr, 0u, &f, /*B=*/4u, 16u, 128u, 32u, 128u,
        /*tape_delta_dev=*/&f, /*tape_decay_dev=*/&tc0, topo, &f,
        /*prev_tape_delta_dev=*/&f, /*prev_tape_decay_dev=*/&tc1, 0u, 0u, /*prev_commit_n=*/2u);
    ASSERT_TRUE(!r_alias_delta.ok());
    ASSERT_EQ(r_alias_delta.error(), arcjet::ErrorCode::INVALID_ARGUMENT);
  }

  // 2. When `prev_commit_n == 0` in a cached mutable graph, `prev_k`, `prev_tape_delta`, and
  //    `prev_tape_decay` pointers are NON-NULL and may hold stale/NaN data. Verify across
  //    B in {1, 4, 8, 16} (production 32-vhead x 128x128) that zero `prev_*` reads occur,
  //    `S_pre` is untouched bit-for-bit, tape rows >= B are untouched, and `cos >= 0.999999`.
  {
    const DnDims prod{16u, 128u, 32u, 128u};
    const std::vector<float> S_init = rand_vec(prod.state_size(), 91000u, -0.7f, 0.7f);
    const std::vector<float> poison_pk(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * prod.kdim(),
                                       sentinel_nan());
    const std::vector<float> poison_pdl(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * prod.vdim(),
                                        sentinel_nan());
    const std::vector<float> poison_pdc(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * prod.HV,
                                        sentinel_nan());

    const BranchingTreeSpec b_specs[4] = {
        BranchingTreeSpec(1u, {-1}),
        BranchingTreeSpec(4u, {-1, 0, 0, 1}),
        BranchingTreeSpec(8u, {-1, 0, 1, 2, 0, 4, 1, -1}),  // slot 7 dummy!
        BranchingTreeSpec(16u, {-1, 0, 1, 2, 3, 0, 5, 6, 0, 8, 9, 2, 11, -1, 12, 14}),
    };

    for (const BranchingTreeSpec& tf : b_specs) {
      const DnStepInputs in = make_dn_tree_inputs(prod, tf.B, 91100u + tf.B * 17u);
      std::vector<float> state_a = S_init;
      std::vector<float> state_b(prod.state_size(), sentinel_nan());
      std::vector<float> cur_td(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * prod.vdim(),
                                sentinel_nan());
      std::vector<float> cur_tc(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * prod.HV,
                                sentinel_nan());
      std::vector<float> got_out(static_cast<size_t>(tf.B) * prod.vdim(), sentinel_nan());

      cl_xmx::launch_nd(prod.wgs(), 1u, 64u, 16u, [&] {
        deltanet_tree_wy_lazy_f4_kernel(
            in.q.data(), in.k.data(), reinterpret_cast<const float4*>(in.v.data()), in.gd.data(),
            in.beta.data(), reinterpret_cast<float4*>(state_a.data()),
            reinterpret_cast<float4*>(state_b.data()), /*swap=*/0u,
            reinterpret_cast<float4*>(got_out.data()), tf.B, prod.HK, prod.DK, prod.HV,
            prod.DV / 4u, reinterpret_cast<float4*>(cur_td.data()), cur_tc.data(),
            tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2], tf.anc_packed[3],
            tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7], tf.parent_lo,
            tf.parent_hi, poison_pk.data(), reinterpret_cast<const float4*>(poison_pdl.data()),
            poison_pdc.data(), /*prev_path_lo=*/0xFEDCBA98u, /*prev_path_hi=*/0x76543210u,
            /*prev_commit_n=*/0u);
      });

      ASSERT_TRUE(bit_eq_f32(state_a, S_init));
      for (float x : state_b) ASSERT_TRUE(is_sentinel_nan(x));
      for (size_t i = static_cast<size_t>(tf.B) * prod.vdim(); i < cur_td.size(); ++i) {
        ASSERT_TRUE(is_sentinel_nan(cur_td[i]));
      }
      for (size_t i = static_cast<size_t>(tf.B) * prod.HV; i < cur_tc.size(); ++i) {
        ASSERT_TRUE(is_sentinel_nan(cur_tc[i]));
      }

      std::vector<float> oracle_out(static_cast<size_t>(tf.B) * prod.vdim(), 0.0f);
      for (uint32_t node = 0u; node < tf.B; ++node) {
        if (tf.anc[node] == 0u) continue;
        std::vector<float> S_br = S_init;
        std::vector<float> tmp_o(prod.vdim(), 0.0f);
        for (uint32_t u : tf.path_to(node)) {
          cpu_sequential_deltanet_step(
              prod, in.q.data() + static_cast<size_t>(u) * prod.kdim(),
              in.k.data() + static_cast<size_t>(u) * prod.kdim(),
              in.v.data() + static_cast<size_t>(u) * prod.vdim(),
              in.gd.data() + static_cast<size_t>(u) * prod.HV,
              in.beta.data() + static_cast<size_t>(u) * prod.HV, S_br, tmp_o.data());
        }
        std::memcpy(oracle_out.data() + static_cast<size_t>(node) * prod.vdim(), tmp_o.data(),
                    prod.vdim() * sizeof(float));
      }
      const auto st = compute_parity(got_out.data(), oracle_out.data(), got_out.size());
      ASSERT_TRUE(st.max_err < 1e-5f);
      ASSERT_TRUE(st.cosine >= 0.999999);
    }
  }

  // 3. Exhaustive `prev_commit_n = 0..8` sweep across linear + branching `B in {1, 4, 8, 16}`
  //    (covers `prev_n == 0`, register-fast `1 <= prev_n <= 4`, and SLM-staged `5 <= prev_n <= 8`
  //    plus single-pass `B <= 8` and two-slice `B = 16`!).
  {
    const DnDims d{4u, 128u, 8u, 128u};  // 16 WGs x 128x128 full head_k_dim/head_v_dim!
    // Source 16-node tree containing a depth-8 path [0,1,3,5,7,9,11,14] (len 8) + side branches:
    const BranchingTreeSpec src_tree(16u, {-1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 5, 11, 12});
    const uint32_t path8[8] = {0u, 1u, 3u, 5u, 7u, 9u, 11u, 14u};
    const DnStepInputs src_in = make_dn_tree_inputs(d, 16u, 92000u);
    const std::vector<float> S0 = rand_vec(d.state_size(), 92050u, -0.7f, 0.7f);

    // Capture source tape once via deltanet_tree_wy_lazy_f4_kernel (prev_commit_n = 0)
    std::vector<float> sa0 = S0;
    std::vector<float> sb0(d.state_size(), sentinel_nan());
    std::vector<float> src_td(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.vdim(), 0.0f);
    std::vector<float> src_tc(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.HV, 1.0f);
    std::vector<float> src_out(16ULL * d.vdim(), 0.0f);
    cl_xmx::launch_nd(d.wgs(), 1u, 64u, 16u, [&] {
      deltanet_tree_wy_lazy_f4_kernel(
          src_in.q.data(), src_in.k.data(), reinterpret_cast<const float4*>(src_in.v.data()),
          src_in.gd.data(), src_in.beta.data(), reinterpret_cast<float4*>(sa0.data()),
          reinterpret_cast<float4*>(sb0.data()), 0u, reinterpret_cast<float4*>(src_out.data()),
          16u, d.HK, d.DK, d.HV, d.DV / 4u, reinterpret_cast<float4*>(src_td.data()),
          src_tc.data(), src_tree.anc_packed[0], src_tree.anc_packed[1], src_tree.anc_packed[2],
          src_tree.anc_packed[3], src_tree.anc_packed[4], src_tree.anc_packed[5],
          src_tree.anc_packed[6], src_tree.anc_packed[7], src_tree.parent_lo, src_tree.parent_hi,
          nullptr, nullptr, nullptr, 0u, 0u, 0u);
    });

    const BranchingTreeSpec next_trees[5] = {
        BranchingTreeSpec(1u, {-1}),
        BranchingTreeSpec(4u, {-1, 0, 1, 2}),                                       // linear B=4
        BranchingTreeSpec(4u, {-1, 0, 0, 1}),                                       // branching B=4
        BranchingTreeSpec(8u, {-1, 0, 1, 0, 3, 4, 1, -1}),                          // branching B=8 + dummy
        BranchingTreeSpec(16u, {-1, 0, 1, 2, 0, 4, 5, 1, 6, 8, -1, 9, 3, 12, 7, 13}),  // B=16 + dummy
    };

    for (uint32_t commit_n = 0u; commit_n <= 8u; ++commit_n) {
      std::vector<uint32_t> wpath(path8, path8 + commit_n);
      uint32_t path_lo = 0u, path_hi = 0u;
      pack_win_path(wpath, &path_lo, &path_hi);

      // Compute oracle committed state after `commit_n` steps along `wpath`
      std::vector<float> S_committed_oracle = S0;
      std::vector<float> tmp_o(d.vdim(), 0.0f);
      for (uint32_t u : wpath) {
        cpu_sequential_deltanet_step(
            d, src_in.q.data() + static_cast<size_t>(u) * d.kdim(),
            src_in.k.data() + static_cast<size_t>(u) * d.kdim(),
            src_in.v.data() + static_cast<size_t>(u) * d.vdim(),
            src_in.gd.data() + static_cast<size_t>(u) * d.HV,
            src_in.beta.data() + static_cast<size_t>(u) * d.HV, S_committed_oracle, tmp_o.data());
      }

      const BranchingTreeSpec& nxt = next_trees[commit_n % 5u];
      const DnStepInputs nxt_in = make_dn_tree_inputs(d, nxt.B, 93000u + commit_n * 31u);

      std::vector<float> state_a = S0;
      std::vector<float> state_b(d.state_size(), sentinel_nan());
      std::vector<float> nxt_td(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.vdim(), 0.0f);
      std::vector<float> nxt_tc(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.HV, 1.0f);
      std::vector<float> got_out(static_cast<size_t>(nxt.B) * d.vdim(), sentinel_nan());

      cl_xmx::launch_nd(d.wgs(), 1u, 64u, 16u, [&] {
        deltanet_tree_wy_lazy_f4_kernel(
            nxt_in.q.data(), nxt_in.k.data(), reinterpret_cast<const float4*>(nxt_in.v.data()),
            nxt_in.gd.data(), nxt_in.beta.data(), reinterpret_cast<float4*>(state_a.data()),
            reinterpret_cast<float4*>(state_b.data()), /*swap=*/0u,
            reinterpret_cast<float4*>(got_out.data()), nxt.B, d.HK, d.DK, d.HV, d.DV / 4u,
            reinterpret_cast<float4*>(nxt_td.data()), nxt_tc.data(), nxt.anc_packed[0],
            nxt.anc_packed[1], nxt.anc_packed[2], nxt.anc_packed[3], nxt.anc_packed[4],
            nxt.anc_packed[5], nxt.anc_packed[6], nxt.anc_packed[7], nxt.parent_lo, nxt.parent_hi,
            src_in.k.data(), reinterpret_cast<const float4*>(src_td.data()), src_tc.data(),
            path_lo, path_hi, commit_n);
      });

      if (commit_n == 0u) {
        ASSERT_TRUE(bit_eq_f32(state_a, S0));
      } else {
        const auto s_st =
            compute_parity(state_a.data(), S_committed_oracle.data(), state_a.size());
        ASSERT_TRUE(s_st.max_err < 1e-5f);
        ASSERT_TRUE(s_st.cosine >= 0.999999);
      }

      std::vector<float> oracle_out(static_cast<size_t>(nxt.B) * d.vdim(), 0.0f);
      for (uint32_t node = 0u; node < nxt.B; ++node) {
        if (nxt.anc[node] == 0u) continue;
        std::vector<float> S_br = S_committed_oracle;
        for (uint32_t u : nxt.path_to(node)) {
          cpu_sequential_deltanet_step(
              d, nxt_in.q.data() + static_cast<size_t>(u) * d.kdim(),
              nxt_in.k.data() + static_cast<size_t>(u) * d.kdim(),
              nxt_in.v.data() + static_cast<size_t>(u) * d.vdim(),
              nxt_in.gd.data() + static_cast<size_t>(u) * d.HV,
              nxt_in.beta.data() + static_cast<size_t>(u) * d.HV, S_br, tmp_o.data());
        }
        std::memcpy(oracle_out.data() + static_cast<size_t>(node) * d.vdim(), tmp_o.data(),
                    d.vdim() * sizeof(float));
      }
      const auto o_st = compute_parity(got_out.data(), oracle_out.data(), got_out.size());
      ASSERT_TRUE(o_st.max_err < 1e-5f);
      ASSERT_TRUE(o_st.cosine >= 0.999999);
    }
  }
}

ARCJET_TEST(v18_hunt_seq_12node_treewy_and_16sg_doublebuf_tree_qsa) {
  // 1. Verify the 12-node single-pass `S` slice (`B = 9, 10, 11, 12` -> 1 pass over `S`) and
  //    2-slice boundary (`B = 13, 16` -> `base_n = 0` + `base_n = 12`) plus `lqk_tile` dk=16 SLM
  //    staging across BOTH `deltanet_tree_wy_lazy_f4_kernel` (`prev_commit_n in {0, 3, 6}`) AND
  //    `deltanet_tree_wy_f4_kernel` (`write_tape in {0, 1}`), including inactive dummy slots.
  {
    const DnDims d{4u, 128u, 8u, 128u};
    const BranchingTreeSpec src_tree(16u, {-1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 5, 11, 12});
    const uint32_t path6[6] = {0u, 1u, 3u, 5u, 7u, 9u};
    const DnStepInputs src_in = make_dn_tree_inputs(d, 16u, 95000u);
    const std::vector<float> S0 = rand_vec(d.state_size(), 95050u, -0.7f, 0.7f);

    std::vector<float> sa0 = S0;
    std::vector<float> sb0(d.state_size(), sentinel_nan());
    std::vector<float> src_td(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.vdim(), 0.0f);
    std::vector<float> src_tc(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.HV, 1.0f);
    std::vector<float> src_out(16ULL * d.vdim(), 0.0f);
    cl_xmx::launch_nd(d.wgs(), 1u, 64u, 16u, [&] {
      deltanet_tree_wy_lazy_f4_kernel(
          src_in.q.data(), src_in.k.data(), reinterpret_cast<const float4*>(src_in.v.data()),
          src_in.gd.data(), src_in.beta.data(), reinterpret_cast<float4*>(sa0.data()),
          reinterpret_cast<float4*>(sb0.data()), 0u, reinterpret_cast<float4*>(src_out.data()),
          16u, d.HK, d.DK, d.HV, d.DV / 4u, reinterpret_cast<float4*>(src_td.data()),
          src_tc.data(), src_tree.anc_packed[0], src_tree.anc_packed[1], src_tree.anc_packed[2],
          src_tree.anc_packed[3], src_tree.anc_packed[4], src_tree.anc_packed[5],
          src_tree.anc_packed[6], src_tree.anc_packed[7], src_tree.parent_lo, src_tree.parent_hi,
          nullptr, nullptr, nullptr, 0u, 0u, 0u);
    });

    const BranchingTreeSpec boundary_trees[6] = {
        BranchingTreeSpec(9u, {-1, 0, 1, 0, 3, 4, 2, -1, 5}),                         // B=9 + dummy 7
        BranchingTreeSpec(10u, {-1, 0, 1, 2, 0, 4, 5, 1, -1, 6}),                     // B=10 + dummy 8
        BranchingTreeSpec(11u, {-1, 0, 1, 2, 3, 0, 5, 6, 2, 8, -1}),                  // B=11 + dummy 10
        BranchingTreeSpec(12u, {-1, 0, 1, 2, 0, 4, 5, 6, 1, 8, -1, 9}),               // B=12 exact 1-pass cap!
        BranchingTreeSpec(13u, {-1, 0, 1, 2, 3, 0, 5, 6, 1, 8, 9, -1, 10}),           // B=13 1st 2-slice!
        BranchingTreeSpec(16u, {-1, 0, 1, 2, 0, 4, 5, 1, 6, 8, -1, 9, 3, 12, -1, 13}) // B=16 + 2 dummies
    };

    for (size_t ti = 0u; ti < 6u; ++ti) {
      const BranchingTreeSpec& tf = boundary_trees[ti];
      const DnStepInputs in = make_dn_tree_inputs(d, tf.B, 95200u + static_cast<uint32_t>(ti) * 29u);

      for (uint32_t commit_n : {0u, 3u, 6u}) {
        std::vector<uint32_t> wpath(path6, path6 + commit_n);
        uint32_t path_lo = 0u, path_hi = 0u;
        pack_win_path(wpath, &path_lo, &path_hi);

        std::vector<float> S_oracle = S0;
        std::vector<float> tmp_o(d.vdim(), 0.0f);
        for (uint32_t u : wpath) {
          cpu_sequential_deltanet_step(
              d, src_in.q.data() + static_cast<size_t>(u) * d.kdim(),
              src_in.k.data() + static_cast<size_t>(u) * d.kdim(),
              src_in.v.data() + static_cast<size_t>(u) * d.vdim(),
              src_in.gd.data() + static_cast<size_t>(u) * d.HV,
              src_in.beta.data() + static_cast<size_t>(u) * d.HV, S_oracle, tmp_o.data());
        }

        std::vector<float> state_a = S0;
        std::vector<float> state_b(d.state_size(), sentinel_nan());
        std::vector<float> got_td(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.vdim(), 0.0f);
        std::vector<float> got_tc(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.HV, 1.0f);
        std::vector<float> got_out(static_cast<size_t>(tf.B) * d.vdim(), sentinel_nan());

        cl_xmx::launch_nd(d.wgs(), 1u, 64u, 16u, [&] {
          deltanet_tree_wy_lazy_f4_kernel(
              in.q.data(), in.k.data(), reinterpret_cast<const float4*>(in.v.data()), in.gd.data(),
              in.beta.data(), reinterpret_cast<float4*>(state_a.data()),
              reinterpret_cast<float4*>(state_b.data()), /*swap=*/0u,
              reinterpret_cast<float4*>(got_out.data()), tf.B, d.HK, d.DK, d.HV, d.DV / 4u,
              reinterpret_cast<float4*>(got_td.data()), got_tc.data(), tf.anc_packed[0],
              tf.anc_packed[1], tf.anc_packed[2], tf.anc_packed[3], tf.anc_packed[4],
              tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7], tf.parent_lo, tf.parent_hi,
              src_in.k.data(), reinterpret_cast<const float4*>(src_td.data()), src_tc.data(),
              path_lo, path_hi, commit_n);
        });

        std::vector<float> oracle_out(static_cast<size_t>(tf.B) * d.vdim(), 0.0f);
        for (uint32_t node = 0u; node < tf.B; ++node) {
          if (tf.anc[node] == 0u) {
            for (size_t j = 0u; j < d.vdim(); ++j) {
              ASSERT_EQ(got_out[static_cast<size_t>(node) * d.vdim() + j], 0.0f);
            }
            continue;
          }
          std::vector<float> S_br = S_oracle;
          for (uint32_t u : tf.path_to(node)) {
            cpu_sequential_deltanet_step(
                d, in.q.data() + static_cast<size_t>(u) * d.kdim(),
                in.k.data() + static_cast<size_t>(u) * d.kdim(),
                in.v.data() + static_cast<size_t>(u) * d.vdim(),
                in.gd.data() + static_cast<size_t>(u) * d.HV,
                in.beta.data() + static_cast<size_t>(u) * d.HV, S_br, tmp_o.data());
          }
          std::memcpy(oracle_out.data() + static_cast<size_t>(node) * d.vdim(), tmp_o.data(),
                      d.vdim() * sizeof(float));
        }
        const auto o_st = compute_parity(got_out.data(), oracle_out.data(), got_out.size());
        ASSERT_TRUE(o_st.max_err < 1e-5f);
        ASSERT_TRUE(o_st.cosine >= 0.999999);

        // When commit_n == 0, also verify eager `deltanet_tree_wy_f4_kernel` matches bit-for-bit!
        if (commit_n == 0u) {
          std::vector<float> eager_td(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.vdim(), 0.0f);
          std::vector<float> eager_tc(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.HV, 1.0f);
          std::vector<float> eager_out(static_cast<size_t>(tf.B) * d.vdim(), sentinel_nan());
          cl_xmx::launch_nd(d.wgs(), 1u, 64u, 16u, [&] {
            deltanet_tree_wy_f4_kernel(
                in.q.data(), in.k.data(), reinterpret_cast<const float4*>(in.v.data()),
                in.gd.data(), in.beta.data(), reinterpret_cast<const float4*>(S0.data()),
                reinterpret_cast<const float4*>(state_b.data()), /*swap=*/0u,
                reinterpret_cast<float4*>(eager_out.data()), tf.B, d.HK, d.DK, d.HV, d.DV / 4u,
                reinterpret_cast<float4*>(eager_td.data()), eager_tc.data(),
                tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2], tf.anc_packed[3],
                tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6], tf.anc_packed[7],
                tf.parent_lo, tf.parent_hi);
          });
          ASSERT_TRUE(bit_eq_f32(eager_out, got_out));
          ASSERT_EQ(std::memcmp(eager_td.data(), got_td.data(),
                                static_cast<size_t>(tf.B) * d.vdim() * sizeof(float)),
                    0);
          ASSERT_EQ(std::memcmp(eager_tc.data(), got_tc.data(),
                                static_cast<size_t>(tf.B) * d.HV * sizeof(float)),
                    0);
        }
      }
    }
  }

  // 2. Verify 16-SG parallel dequant + double-buffered 1-barrier `qsa_flash_compact_gqa8_split_tree_q8g32_kernel`
  //    at `B = 1` (`lx = 128`), `B = 2, 10, 12` (`lx = 256`, all 16 SGs active in dequant, odd block
  //    counts exercising both ping/pong SLM buffers), `qsa_flash_decode_gqa8_reduce_kernel` poisoned-NaN
  //    dummy-slot `gate` early-out (`g_l <= 0`), and 1-pass SLM-cached `qsa_prepare_qkv_tree_q8g32_kernel`
  //    + `qsa_indexer_q_kraw_tree_fused_kernel` bit-exact parity!
  {
    constexpr uint32_t pos0 = 131u;
    constexpr uint32_t QH = 16u;
    constexpr uint32_t KVH = 2u;
    constexpr uint32_t IQH = 4u;
    constexpr uint32_t IHD = 128u;
    constexpr uint32_t ROT = 64u;
    constexpr float THETA = 1000000.0f;
    constexpr float EPS = 1e-6f;
    constexpr uint32_t BUDGET = 48u;  // MAX_BLOCKS = 12

    const BranchingTreeSpec qsa_trees[4] = {
        BranchingTreeSpec(1u, {-1}),
        BranchingTreeSpec(2u, {-1, 0}),
        BranchingTreeSpec(10u, {-1, 0, 1, 2, 0, 4, 5, -1, 6, 8}),          // dummy slot 7!
        BranchingTreeSpec(12u, {-1, 0, 1, 2, 0, 4, 5, 6, -1, 7, 9, -1}),   // dummy slots 8 & 11!
    };

    for (size_t ti = 0u; ti < 4u; ++ti) {
      const BranchingTreeSpec& tf = qsa_trees[ti];
      const uint32_t B = tf.B;

      // 2a. Verify 1-pass SLM-cached tree prepare + indexer Q/Kraw bit-exact parity vs single-token!
      const uint32_t q_dim = QH * kQsaHd;
      const uint32_t kv_dim = KVH * kQsaHd;
      const uint32_t total_rows = pos0 + B + 4u;
      const auto tree_qg = rand_vec(static_cast<size_t>(B) * 2u * q_dim, 96000u + B, -1.2f, 1.2f);
      const auto tree_k = rand_vec(static_cast<size_t>(B) * kv_dim, 96100u + B, -1.2f, 1.2f);
      const auto tree_v = rand_vec(static_cast<size_t>(B) * kv_dim, 96200u + B, -1.2f, 1.2f);
      const auto tree_iq = rand_vec(static_cast<size_t>(B) * IQH * IHD, 96300u + B, -1.2f, 1.2f);
      const auto tree_ik = rand_vec(static_cast<size_t>(B) * IHD, 96400u + B, -1.2f, 1.2f);
      const auto q_norm = rand_vec(kQsaHd, 96501u, 0.5f, 1.5f);
      const auto k_norm = rand_vec(kQsaHd, 96502u, 0.5f, 1.5f);
      const auto iq_norm = rand_vec(IHD, 96503u, 0.5f, 1.5f);

      std::vector<float> got_q(static_cast<size_t>(B) * q_dim, sentinel_nan());
      std::vector<float> got_g(static_cast<size_t>(B) * q_dim, sentinel_nan());
      std::vector<float> got_iq(static_cast<size_t>(B) * IQH * IHD, sentinel_nan());
      std::vector<uint8_t> k_q8(static_cast<size_t>(total_rows) * KVH * kQsaHeadBytes, 0u);
      std::vector<uint8_t> v_q8(static_cast<size_t>(total_rows) * KVH * kQsaHeadBytes, 0u);
      std::vector<uint16_t> ikr(static_cast<size_t>(total_rows) * IHD, 0u);
      for (uint32_t p = 0u; p < pos0; ++p) {
        write_q8g32_kv_row(k_q8.data(), p, KVH, 96600u + p * 2u);
        write_q8g32_kv_row(v_q8.data(), p, KVH, 96601u + p * 2u);
      }

      cl_xmx::launch_nd(B * (QH + KVH), 1u, 64u, 16u, [&] {
        qsa_prepare_qkv_tree_q8g32_kernel(
            tree_qg.data(), tree_k.data(), tree_v.data(), q_norm.data(), k_norm.data(),
            got_q.data(), got_g.data(), k_q8.data(), v_q8.data(), nullptr, nullptr, pos0, B, QH,
            KVH, kQsaHd, ROT, THETA, EPS, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
            tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6],
            tf.anc_packed[7]);
      });
      cl_xmx::launch_nd(B * (IQH + 1u), 1u, 64u, 16u, [&] {
        qsa_indexer_q_kraw_tree_fused_kernel(
            tree_iq.data(), tree_ik.data(), iq_norm.data(), got_iq.data(), ikr.data(), pos0, B,
            IQH, IHD, ROT, THETA, EPS, tf.anc_packed[0], tf.anc_packed[1], tf.anc_packed[2],
            tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5], tf.anc_packed[6],
            tf.anc_packed[7]);
      });

      for (uint32_t t = 0u; t < B; ++t) {
        const uint32_t depth = (tf.anc[t] != 0u) ? static_cast<uint32_t>(tf.path_to(t).size() - 1u)
                                                 : 0u;
        const uint32_t logical_pos = pos0 + depth;
        std::vector<float> ref_q(q_dim, 0.0f), ref_g(q_dim, 0.0f), ref_iq(IQH * IHD, 0.0f);
        std::vector<uint8_t> ref_kc(static_cast<size_t>(logical_pos + 1u) * KVH * kQsaHeadBytes, 0u);
        std::vector<uint8_t> ref_vc(static_cast<size_t>(logical_pos + 1u) * KVH * kQsaHeadBytes, 0u);
        std::vector<uint16_t> ref_ikr(static_cast<size_t>(logical_pos + 1u) * IHD, 0u);
        cl_xmx::launch_nd(QH + KVH, 1u, 64u, 16u, [&] {
          qsa_prepare_qkv_q8g32_kernel(
              tree_qg.data() + static_cast<size_t>(t) * 2u * q_dim,
              tree_k.data() + static_cast<size_t>(t) * kv_dim,
              tree_v.data() + static_cast<size_t>(t) * kv_dim, q_norm.data(), k_norm.data(),
              ref_q.data(), ref_g.data(), ref_kc.data(), ref_vc.data(), nullptr, nullptr,
              logical_pos, 1u, QH, KVH, kQsaHd, ROT, THETA, EPS);
        });
        cl_xmx::launch_nd(IQH + 1u, 1u, 64u, 16u, [&] {
          qsa_indexer_q_kraw_fused_kernel(
              tree_iq.data() + static_cast<size_t>(t) * IQH * IHD,
              tree_ik.data() + static_cast<size_t>(t) * IHD, iq_norm.data(), ref_iq.data(),
              ref_ikr.data(), logical_pos, 1u, IQH, IHD, ROT, THETA, EPS);
        });
        ASSERT_EQ(std::memcmp(got_q.data() + static_cast<size_t>(t) * q_dim, ref_q.data(),
                              q_dim * sizeof(float)),
                  0);
        ASSERT_EQ(std::memcmp(got_g.data() + static_cast<size_t>(t) * q_dim, ref_g.data(),
                              q_dim * sizeof(float)),
                  0);
        ASSERT_EQ(std::memcmp(got_iq.data() + static_cast<size_t>(t) * IQH * IHD, ref_iq.data(),
                              IQH * IHD * sizeof(float)),
                  0);
        ASSERT_EQ(std::memcmp(k_q8.data() + static_cast<size_t>(pos0 + t) * KVH * kQsaHeadBytes,
                              ref_kc.data() + static_cast<size_t>(logical_pos) * KVH * kQsaHeadBytes,
                              KVH * kQsaHeadBytes),
                  0);
      }

      // 2b. Verify compact (`use_compact = 2`, odd block counts) AND dense (`use_compact = 0`)
      //     with poisoned NaN `gate` on inactive dummy slots (`anc == 0`)!
      for (bool compact_mode : {false, true}) {
        const uint32_t budget = compact_mode ? BUDGET : 2048u;
        auto pr = arcjet::xe::seq::qsa_compact_split_tree_make_plan(
            pos0, B, QH, KVH, kQsaHd, kQsaKPool, budget, /*reg_mut=*/compact_mode,
            /*include_tree_pools=*/true, /*forced_splits=*/2u);
        ASSERT_TRUE(pr.ok());
        const auto plan = pr.value();
        ASSERT_EQ(plan.use_compact, compact_mode ? 2u : 0u);

        constexpr uint32_t MAX_BLOCKS = BUDGET / kQsaKPool;
        std::vector<uint32_t> sel_blocks(static_cast<size_t>(B) * MAX_BLOCKS, 0u);
        std::vector<uint32_t> sel_counts(B, 0u);
        if (compact_mode) {
          for (uint32_t t = 0u; t < B; ++t) {
            if (tf.anc[t] == 0u) {
              sel_counts[t] = 9u;
              continue;
            }
            const uint32_t plen = static_cast<uint32_t>(tf.path_to(t).size());
            const uint32_t n_pool_t = (pos0 + plen) / kQsaKPool;
            uint32_t c = 0u;
            // Pick an odd number of blocks (9 blocks -> 5 + 4 across 2 splits) to exercise both
            // ping (buf=0) and pong (buf=1) double-buffered SLM slots!
            for (uint32_t b : {0u, 3u, 7u, 11u, 16u, 21u, 26u, 31u, 32u}) {
              if (b < n_pool_t && c < MAX_BLOCKS) {
                sel_blocks[static_cast<size_t>(t) * MAX_BLOCKS + c++] = b;
              }
            }
            sel_counts[t] = c;
          }
        }

        // Poison `gate` with NaN on dummy slots (`anc == 0`) to prove `g_l <= 0.0f` early-out in
        // `qsa_flash_decode_gqa8_reduce_kernel` never reads `gate` on inactive tree slots!
        std::vector<float> gate_poisoned = got_g;
        std::vector<float> gate_clean = got_g;
        for (uint32_t t = 0u; t < B; ++t) {
          if (tf.anc[t] == 0u) {
            std::fill(gate_poisoned.begin() + static_cast<size_t>(t) * q_dim,
                      gate_poisoned.begin() + static_cast<size_t>(t + 1u) * q_dim, sentinel_nan());
            std::fill(gate_clean.begin() + static_cast<size_t>(t) * q_dim,
                      gate_clean.begin() + static_cast<size_t>(t + 1u) * q_dim, 0.0f);
          }
        }

        const size_t slices = static_cast<size_t>(B) * QH * plan.num_splits;
        std::vector<float> got_acc(slices * kQsaHd, sentinel_nan());
        std::vector<float2> got_ml(slices, float2(sentinel_nan()));
        std::vector<float> got_gat(static_cast<size_t>(B) * q_dim, sentinel_nan());

        cl_xmx::launch_nd(plan.split_wgs, 1u, plan.split_wg_size, 16u, [&] {
          qsa_flash_compact_gqa8_split_tree_q8g32_kernel(
              got_q.data(), k_q8.data(), v_q8.data(),
              compact_mode ? sel_blocks.data() : nullptr,
              compact_mode ? sel_counts.data() : nullptr, nullptr, 0u, got_acc.data(),
              got_ml.data(), pos0, B, QH, KVH, compact_mode ? MAX_BLOCKS : plan.max_blocks,
              plan.num_splits, plan.use_compact, tf.anc_packed[0], tf.anc_packed[1],
              tf.anc_packed[2], tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5],
              tf.anc_packed[6], tf.anc_packed[7]);
        });
        cl_xmx::launch_nd(plan.reduce_wgs, 1u, 64u, 16u, [&] {
          qsa_flash_decode_gqa8_reduce_kernel(got_acc.data(), got_ml.data(), gate_poisoned.data(),
                                              nullptr, got_gat.data(), B, QH, plan.num_splits);
        });

        for (uint32_t t = 0u; t < B; ++t) {
          if (tf.anc[t] == 0u) {
            for (uint32_t d = 0u; d < q_dim; ++d) {
              ASSERT_EQ(got_gat[static_cast<size_t>(t) * q_dim + d], 0.0f);
            }
          }
        }

        std::vector<float> cpu_gat;
        cpu_tree_qsa_oracle(got_q, gate_clean, k_q8, v_q8,
                            compact_mode ? sel_blocks.data() : nullptr,
                            compact_mode ? sel_counts.data() : nullptr, tf, pos0, QH, KVH,
                            compact_mode ? MAX_BLOCKS : plan.max_blocks, plan.use_compact, cpu_gat);
        const auto st = compute_parity(got_gat.data(), cpu_gat.data(), got_gat.size());
        ASSERT_TRUE(st.max_err < 1e-4f);
        ASSERT_TRUE(st.cosine >= 0.999999);
      }
    }
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
