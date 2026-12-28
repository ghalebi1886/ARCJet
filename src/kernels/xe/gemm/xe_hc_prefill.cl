#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef SA_CPU_EMULATION
#include "xe_quant_dequant.h"
#endif

// Hyper-connection prefill products at 128 GRF. Same results, bit for bit, as `gemm_w8_g32_splitk_bn64` and
// `gemm_hc_up_mix_collapse_w8_i8_xmx_bd64`: every sum runs over the same terms in the same order.
//
// What differs, and why:
//   - 8 threads per EU instead of 4, block reads instead of one message per row and lane, larger work-groups
//     so that an activation tile is loaded once for more columns.
//   - The up product recomputes the normalised rows from the residual streams and the stored row factor. The
//     normalised rows (32 KiB per token and mix) are then never written to memory.

#define HCP_FMA(C, D, F) C = fma(convert_float8(D), F, C);
#define HCP_STEP2(A, WA, FA, WB, FB, CA, CB)                                                       \
  {                                                                                                \
    const int8 _a = as_int8(intel_sub_group_block_read8(A));                                       \
    HCP_FMA(CA, intel_sub_group_i8_i8_matrix_mad_k32(_a, (WA), (int8)(0)), FA)                       \
    HCP_FMA(CB, intel_sub_group_i8_i8_matrix_mad_k32(_a, (WB), (int8)(0)), FB)                       \
  }

// Partial[kz][M][N]: one K segment of A_i8 W^T times the activation step. One work-group: 32 rows, all N
// columns, 16 columns per sub-group. K / split_k % 128 == 0, N > 240. 8 KiB SLM.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_down_w8_g32_segment(__global const uchar* restrict W,
                                     __global const uint* restrict A_i8,
                                     __global const float* restrict A_step,
                                     __global float* restrict Partial,
                                     uint M, uint N, uint K, uint split_k) {
  __local uint Buf[2048];  // [2][4 K-blocks][4 row blocks][64]; reused as uint-encoded floats for A_step after the loop
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id(), nsg = get_num_sub_groups();
  const uint m0 = get_group_id(0) * 32u, kz = get_group_id(1), m_cnt = min(32u, M - m0);
  const uint kbs = K >> 5, seg = kbs / split_k, kb_begin = kz * seg, nbs = (N + 7u) >> 3;
  const uint nb = sg * 2u;
  const bool has_b = nb + 1u < nbs;
  __global const uint* pa = (__global const uint*)W + ((ulong)nb * (ulong)kbs + (ulong)kb_begin) * 64ul;
  __global const uint* pb = has_b ? pa + kbs * 64u : pa;
  __global const ushort* sa =
      (__global const ushort*)(W + (ulong)nbs * (ulong)kbs * 256ul) + ((ulong)nb * (ulong)kbs + (ulong)kb_begin) * 8ul;
  __global const ushort* sb = has_b ? sa + kbs * 8u : sa;

#define HCP_LOAD4(KB)                                                                              \
  __attribute__((opencl_unroll_hint(1)))                                                           \
  for (uint r = sg; r < 32u; r += nsg) {                                                           \
    const uint4 _v = (r < m_cnt) ? intel_sub_group_block_read4(A_i8 + (ulong)(m0 + r) * (ulong)(K >> 2) + (kb_begin + (KB)) * 8u) \
                                 : (uint4)(0u);                                                    \
    __local uint* _d = Buf + (((KB) >> 2) & 1u) * 1024u + r * 8u;                                  \
    intel_sub_group_block_write(_d, _v.x);                                                         \
    intel_sub_group_block_write(_d + 256, _v.y);                                                   \
    intel_sub_group_block_write(_d + 512, _v.z);                                                   \
    intel_sub_group_block_write(_d + 768, _v.w);                                                   \
  }
  HCP_LOAD4(0u)
  barrier(CLK_LOCAL_MEM_FENCE);
  float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f);
  float8 b0 = (float8)(0.0f), b1 = (float8)(0.0f), b2 = (float8)(0.0f), b3 = (float8)(0.0f);
  __attribute__((opencl_unroll_hint(1)))
  for (uint kb0 = 0u; kb0 < seg; kb0 += 4u) {
    if (kb0 + 4u < seg) HCP_LOAD4(kb0 + 4u)
    __attribute__((opencl_unroll_hint(1)))
    for (uint s = 0u; s < 4u; ++s) {
      const uint kb = kb0 + s;
      __local const uint* act = Buf + (((kb0 >> 2) & 1u) * 4u + s) * 256u;
      const int8 wa = as_int8(intel_sub_group_block_read8(pa + kb * 64u));
      const int8 wb = as_int8(intel_sub_group_block_read8(pb + kb * 64u));
      const float fa = u16_to_f32(intel_sub_group_block_read_us(sa + kb * 8u));
      const float fb = u16_to_f32(intel_sub_group_block_read_us(sb + kb * 8u));
      HCP_STEP2(act, wa, fa, wb, fb, a0, b0)
      if (m_cnt > 8u) HCP_STEP2(act + 64, wa, fa, wb, fb, a1, b1)
      if (m_cnt > 16u) HCP_STEP2(act + 128, wa, fa, wb, fb, a2, b2)
      if (m_cnt > 24u) HCP_STEP2(act + 192, wa, fa, wb, fb, a3, b3)
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#undef HCP_LOAD4
  if (sg < 4u) {
    const uint r = sg * 8u + lane;
    Buf[r] = as_uint((r < m_cnt) ? A_step[m0 + r] : 0.0f);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  __global float* o = Partial + ((ulong)kz * (ulong)M + (ulong)m0) * (ulong)N + nb * 8u;
  const uint ca = nb * 8u + lane, cb = ca + 8u;
#define HCP_OUT1(R0, CA, CB, J)                                                                    \
  if (m_cnt > (R0) + J##u) {                                                                       \
    const float _st = as_float(Buf[(R0) + J##u]);                                                  \
    if (ca < N) o[((R0) + J##u) * N + lane] = (CA).s##J * _st;                                     \
    if (cb < N) o[((R0) + J##u) * N + 8u + lane] = (CB).s##J * _st;                                \
  }
#define HCP_OUT(R0, CA, CB)                                                                        \
  HCP_OUT1(R0, CA, CB, 0) HCP_OUT1(R0, CA, CB, 1) HCP_OUT1(R0, CA, CB, 2) HCP_OUT1(R0, CA, CB, 3)  \
  HCP_OUT1(R0, CA, CB, 4) HCP_OUT1(R0, CA, CB, 5) HCP_OUT1(R0, CA, CB, 6) HCP_OUT1(R0, CA, CB, 7)
  HCP_OUT(0u, a0, b0)
  if (m_cnt > 8u) { HCP_OUT(8u, a1, b1) }
  if (m_cnt > 16u) { HCP_OUT(16u, a2, b2) }
  if (m_cnt > 24u) { HCP_OUT(24u, a3, b3) }
#undef HCP_OUT
#undef HCP_OUT1
}

// mixed[M][D] = 1/streams * sum_s sigmoid(step[row] * (Lo_i8 W_s^T)) * res[s] * (rms_inv[s] * w_norm[s]).
// One work-group: 32 rows x 512 columns; a sub-group owns 16 rows x 16 columns. K == 256, D % 512 == 0. 8 KiB SLM.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_up_mix_w8_g32_from_res(__global const uchar* restrict W,
                                        __global const uint* restrict Lo_i8,
                                        __global const float* restrict Lo_step,
                                        __global const float* restrict res,
                                        __global const float* restrict rms_inv,
                                        __global const float* restrict w_norm,
                                        __global float* restrict mixed,
                                        uint M, uint streams, uint D) {
  __local uint Buf[2048];  // [8 K-blocks][4 row blocks][64]
  const uint sg = get_sub_group_id();
  const uint m0 = get_group_id(0) * 32u, m_cnt = min(32u, M - m0);
  if (sg < 32u) {
    __global const uint* src = Lo_i8 + (ulong)(m0 + ((sg < m_cnt) ? sg : 0u)) * 64ul;
    __attribute__((opencl_unroll_hint(1)))
    for (uint h = 0u; h < 8u; h += 4u) {
      const uint4 v = (sg < m_cnt) ? intel_sub_group_block_read4(src + h * 8u) : (uint4)(0u);
      __local uint* d = Buf + h * 256u + sg * 8u;
      intel_sub_group_block_write(d, v.x);
      intel_sub_group_block_write(d + 256, v.y);
      intel_sub_group_block_write(d + 512, v.z);
      intel_sub_group_block_write(d + 768, v.w);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint r0 = (sg >> 5) * 16u;
  if (r0 >= m_cnt) return;
  const uint rows = min(16u, m_cnt - r0);
  const uint col = get_group_id(1) * 512u + (sg & 31u) * 16u;
  const ulong plane = (ulong)streams * (ulong)D * 256ul;  // 256 bytes per 32 codes and 8 columns, 8 K-blocks
  __local const uint* act0 = Buf + (sg >> 5) * 128u;
  float8 m0a = (float8)(0.0f), m0b = (float8)(0.0f), m1a = (float8)(0.0f), m1b = (float8)(0.0f);
  __attribute__((opencl_unroll_hint(1)))
  for (uint s = 0u; s < streams; ++s) {
    const uint nb = (s * D + col) >> 3;
    __global const uint* pa = (__global const uint*)W + (ulong)nb * 512ul;
    __global const ushort* sa = (__global const ushort*)(W + plane) + (ulong)nb * 64ul;
    float8 c0a = (float8)(0.0f), c0b = (float8)(0.0f), c1a = (float8)(0.0f), c1b = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint kb = 0u; kb < 8u; ++kb) {
      const int8 wa = as_int8(intel_sub_group_block_read8(pa + kb * 64u));
      const int8 wb = as_int8(intel_sub_group_block_read8(pa + 512u + kb * 64u));
      const float fa = u16_to_f32(intel_sub_group_block_read_us(sa + kb * 8u));
      const float fb = u16_to_f32(intel_sub_group_block_read_us(sa + 64u + kb * 8u));
      HCP_STEP2(act0 + kb * 256u, wa, fa, wb, fb, c0a, c0b)
      if (rows > 8u) HCP_STEP2(act0 + kb * 256u + 64u, wa, fa, wb, fb, c1a, c1b)
    }
    const float2 wn = as_float2(intel_sub_group_block_read2((__global const uint*)w_norm + s * D + col));
    __global const uint* x = (__global const uint*)res + ((ulong)(m0 + r0) * (ulong)streams + (ulong)s) * (ulong)D + col;
    __global const float* ri = rms_inv + (ulong)(m0 + r0) * (ulong)streams + s;
    __global const float* st = Lo_step + m0 + r0;
#define HCP_SIG(V) native_recip(1.0f + native_exp(-(V)))
#define HCP_MIX1(R0, CA, CB, MA, MB, J)                                                            \
  if (rows > (R0) + J##u) {                                                                        \
    const float2 _x = as_float2(intel_sub_group_block_read2(x + ((R0) + J##u) * streams * D));     \
    const float _i = ri[((R0) + J##u) * streams], _t = st[(R0) + J##u];                              \
    (MA).s##J = fma(_x.x * (_i * wn.x), HCP_SIG((CA).s##J * _t), (MA).s##J);                         \
    (MB).s##J = fma(_x.y * (_i * wn.y), HCP_SIG((CB).s##J * _t), (MB).s##J);                         \
  }
#define HCP_MIX(R0, CA, CB, MA, MB)                                                                \
  HCP_MIX1(R0, CA, CB, MA, MB, 0) HCP_MIX1(R0, CA, CB, MA, MB, 1) HCP_MIX1(R0, CA, CB, MA, MB, 2)  \
  HCP_MIX1(R0, CA, CB, MA, MB, 3) HCP_MIX1(R0, CA, CB, MA, MB, 4) HCP_MIX1(R0, CA, CB, MA, MB, 5)  \
  HCP_MIX1(R0, CA, CB, MA, MB, 6) HCP_MIX1(R0, CA, CB, MA, MB, 7)
    HCP_MIX(0u, c0a, c0b, m0a, m0b)
    HCP_MIX(8u, c1a, c1b, m1a, m1b)
  }
  const float inv = 1.0f / (float)streams;
  __global uint* o = (__global uint*)mixed + (ulong)(m0 + r0) * (ulong)D + col;
#define HCP_OUT1(R0, MA, MB, J)                                                                    \
  if (rows > (R0) + J##u) intel_sub_group_block_write2(o + ((R0) + J##u) * D, as_uint2((float2)(inv * (MA).s##J, inv * (MB).s##J)));
#define HCP_OUT(R0, MA, MB)                                                                        \
  HCP_OUT1(R0, MA, MB, 0) HCP_OUT1(R0, MA, MB, 1) HCP_OUT1(R0, MA, MB, 2) HCP_OUT1(R0, MA, MB, 3)  \
  HCP_OUT1(R0, MA, MB, 4) HCP_OUT1(R0, MA, MB, 5) HCP_OUT1(R0, MA, MB, 6) HCP_OUT1(R0, MA, MB, 7)
  HCP_OUT(0u, m0a, m0b)
  HCP_OUT(8u, m1a, m1b)
#undef HCP_OUT
#undef HCP_OUT1
#undef HCP_MIX
#undef HCP_MIX1
#undef HCP_SIG
}
#undef HCP_STEP2
#undef HCP_FMA

// 128-GRF single-pass per-row FP32 -> INT8 quantisation (K == K_pad <= 4096, K % 32 == 0, lsz = 128).
// IEEE-exact single-pass rounding (compiled without `-cl-fast-relaxed-math`), at 4 WGs/Xe-core
// and with coalesced `A_sum_i32` writes through 512 B SLM.
#define PA128_REDUCE(LOCAL_MAX)                                                                    \
  {                                                                                                \
    const float _smax = sub_group_reduce_max((LOCAL_MAX));                                         \
    if (lane == 0u) sg_max[sg] = _smax;                                                            \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
    if (sg == 0u) {                                                                                \
      const float _rmax = sub_group_reduce_max(fmax(sg_max[lane], sg_max[lane + 8u]));             \
      if (lane == 0u) {                                                                            \
        sg_max[0] = _rmax;                                                                         \
        A_scale[m] = (_rmax > 0.0f) ? (_rmax * (1.0f / 127.0f)) : 0.0f;                            \
      }                                                                                            \
    }                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
  }

#define PA128_STORE(R, KB)                                                                         \
  if ((KB) < K32) {                                                                                \
    intel_sub_group_block_write(dst + (KB) * 8u, as_uint(convert_char4_sat_rte((R) * inv_scale))); \
  }

#define PA128_STORE_SUM(R, KB)                                                                     \
  if ((KB) < K32) {                                                                                \
    const char4 _q = convert_char4_sat_rte((R) * inv_scale);                                       \
    intel_sub_group_block_write(dst + (KB) * 8u, as_uint(_q));                                     \
    const int _bs = sub_group_reduce_add((int)_q.x + (int)_q.y + (int)_q.z + (int)_q.w);           \
    if (lane == 0u) sg_sum[(KB)] = _bs;                                                            \
  }

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void prep_a_f32_to_i8_row_128(__global const float* restrict A,
                                       __global uint* restrict A_i8,
                                       __global float* restrict A_scale,
                                       uint M, uint K, uint K_pad) {
  __local float sg_max[16];
  const uint m = get_group_id(0);
  if (m >= M) return;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint K32 = K_pad >> 5;
  __global const float* row = A + (ulong)m * (ulong)K;
  __global uint* dst = A_i8 + (ulong)m * (ulong)(K_pad >> 2);

  if (K32 <= 16u) {
    const float4 r0 = (sg < K32) ? vload4(sg * 8u + lane, row) : (float4)(0.0f);
    const float4 vmax4 = fabs(r0);
    PA128_REDUCE(fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w)))
    const float rmax = sg_max[0];
    const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    PA128_STORE(r0, sg)
    return;
  }

  if (K32 <= 64u) {
    const uint kb0 = sg, kb1 = sg + 16u, kb2 = sg + 32u, kb3 = sg + 48u;
    const float4 r0 = (kb0 < K32) ? vload4(kb0 * 8u + lane, row) : (float4)(0.0f);
    const float4 r1 = (kb1 < K32) ? vload4(kb1 * 8u + lane, row) : (float4)(0.0f);
    const float4 r2 = (kb2 < K32) ? vload4(kb2 * 8u + lane, row) : (float4)(0.0f);
    const float4 r3 = (kb3 < K32) ? vload4(kb3 * 8u + lane, row) : (float4)(0.0f);
    const float4 vmax4 = fmax(fmax(fabs(r0), fabs(r1)), fmax(fabs(r2), fabs(r3)));
    PA128_REDUCE(fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w)))
    const float rmax = sg_max[0];
    const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    PA128_STORE(r0, kb0)
    PA128_STORE(r1, kb1)
    PA128_STORE(r2, kb2)
    PA128_STORE(r3, kb3)
    return;
  }

  const uint kb0 = sg, kb1 = sg + 16u, kb2 = sg + 32u, kb3 = sg + 48u;
  const uint kb4 = sg + 64u, kb5 = sg + 80u, kb6 = sg + 96u, kb7 = sg + 112u;
  const float4 r0 = (kb0 < K32) ? vload4(kb0 * 8u + lane, row) : (float4)(0.0f);
  const float4 r1 = (kb1 < K32) ? vload4(kb1 * 8u + lane, row) : (float4)(0.0f);
  const float4 r2 = (kb2 < K32) ? vload4(kb2 * 8u + lane, row) : (float4)(0.0f);
  const float4 r3 = (kb3 < K32) ? vload4(kb3 * 8u + lane, row) : (float4)(0.0f);
  const float4 r4 = (kb4 < K32) ? vload4(kb4 * 8u + lane, row) : (float4)(0.0f);
  const float4 r5 = (kb5 < K32) ? vload4(kb5 * 8u + lane, row) : (float4)(0.0f);
  const float4 r6 = (kb6 < K32) ? vload4(kb6 * 8u + lane, row) : (float4)(0.0f);
  const float4 r7 = (kb7 < K32) ? vload4(kb7 * 8u + lane, row) : (float4)(0.0f);
  const float4 vmax4 = fmax(fmax(fmax(fabs(r0), fabs(r1)), fmax(fabs(r2), fabs(r3))),
                            fmax(fmax(fabs(r4), fabs(r5)), fmax(fabs(r6), fabs(r7))));
  PA128_REDUCE(fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w)))
  const float rmax = sg_max[0];
  const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  PA128_STORE(r0, kb0)
  PA128_STORE(r1, kb1)
  PA128_STORE(r2, kb2)
  PA128_STORE(r3, kb3)
  PA128_STORE(r4, kb4)
  PA128_STORE(r5, kb5)
  PA128_STORE(r6, kb6)
  PA128_STORE(r7, kb7)
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void prep_a_f32_to_i8_row_sum_128(__global const float* restrict A,
                                           __global uint* restrict A_i8,
                                           __global float* restrict A_scale,
                                           __global int* restrict A_sum_i32,
                                           uint M, uint K, uint K_pad) {
  __local float sg_max[16];
  __local int sg_sum[128];
  const uint m = get_group_id(0);
  if (m >= M) return;
  const uint lid = get_local_id(0);
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint K32 = K_pad >> 5;
  __global const float* row = A + (ulong)m * (ulong)K;
  __global uint* dst = A_i8 + (ulong)m * (ulong)(K_pad >> 2);
  __global int* dst_sum = A_sum_i32 + (ulong)m * (ulong)K32;

  if (K32 <= 16u) {
    const float4 r0 = (sg < K32) ? vload4(sg * 8u + lane, row) : (float4)(0.0f);
    const float4 vmax4 = fabs(r0);
    PA128_REDUCE(fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w)))
    const float rmax = sg_max[0];
    const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    PA128_STORE_SUM(r0, sg)
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < K32) dst_sum[lid] = sg_sum[lid];
    return;
  }

  if (K32 <= 64u) {
    const uint kb0 = sg, kb1 = sg + 16u, kb2 = sg + 32u, kb3 = sg + 48u;
    const float4 r0 = (kb0 < K32) ? vload4(kb0 * 8u + lane, row) : (float4)(0.0f);
    const float4 r1 = (kb1 < K32) ? vload4(kb1 * 8u + lane, row) : (float4)(0.0f);
    const float4 r2 = (kb2 < K32) ? vload4(kb2 * 8u + lane, row) : (float4)(0.0f);
    const float4 r3 = (kb3 < K32) ? vload4(kb3 * 8u + lane, row) : (float4)(0.0f);
    const float4 vmax4 = fmax(fmax(fabs(r0), fabs(r1)), fmax(fabs(r2), fabs(r3)));
    PA128_REDUCE(fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w)))
    const float rmax = sg_max[0];
    const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    PA128_STORE_SUM(r0, kb0)
    PA128_STORE_SUM(r1, kb1)
    PA128_STORE_SUM(r2, kb2)
    PA128_STORE_SUM(r3, kb3)
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < K32) dst_sum[lid] = sg_sum[lid];
    return;
  }

  const uint kb0 = sg, kb1 = sg + 16u, kb2 = sg + 32u, kb3 = sg + 48u;
  const uint kb4 = sg + 64u, kb5 = sg + 80u, kb6 = sg + 96u, kb7 = sg + 112u;
  const float4 r0 = (kb0 < K32) ? vload4(kb0 * 8u + lane, row) : (float4)(0.0f);
  const float4 r1 = (kb1 < K32) ? vload4(kb1 * 8u + lane, row) : (float4)(0.0f);
  const float4 r2 = (kb2 < K32) ? vload4(kb2 * 8u + lane, row) : (float4)(0.0f);
  const float4 r3 = (kb3 < K32) ? vload4(kb3 * 8u + lane, row) : (float4)(0.0f);
  const float4 r4 = (kb4 < K32) ? vload4(kb4 * 8u + lane, row) : (float4)(0.0f);
  const float4 r5 = (kb5 < K32) ? vload4(kb5 * 8u + lane, row) : (float4)(0.0f);
  const float4 r6 = (kb6 < K32) ? vload4(kb6 * 8u + lane, row) : (float4)(0.0f);
  const float4 r7 = (kb7 < K32) ? vload4(kb7 * 8u + lane, row) : (float4)(0.0f);
  const float4 vmax4 = fmax(fmax(fmax(fabs(r0), fabs(r1)), fmax(fabs(r2), fabs(r3))),
                            fmax(fmax(fabs(r4), fabs(r5)), fmax(fabs(r6), fabs(r7))));
  PA128_REDUCE(fmax(fmax(vmax4.x, vmax4.y), fmax(vmax4.z, vmax4.w)))
  const float rmax = sg_max[0];
  const float inv_scale = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  PA128_STORE_SUM(r0, kb0)
  PA128_STORE_SUM(r1, kb1)
  PA128_STORE_SUM(r2, kb2)
  PA128_STORE_SUM(r3, kb3)
  PA128_STORE_SUM(r4, kb4)
  PA128_STORE_SUM(r5, kb5)
  PA128_STORE_SUM(r6, kb6)
  PA128_STORE_SUM(r7, kb7)
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < K32) dst_sum[lid] = sg_sum[lid];
}

#undef PA128_STORE_SUM
#undef PA128_STORE
#undef PA128_REDUCE
