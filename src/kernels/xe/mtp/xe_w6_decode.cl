// Decode kernels for W6_XE (g32, scale-word zero point) at M = 2..8 and for the fused hyper-connection up projection
// (W8_XE g32) at M = 2..4. Drop-in for `mtp_small_m_matmul_w6_xe_{m4_,}v18` and `mtp_hc_up_mix_collapse_w8_xe`: same arguments,
// same launch geometry, and the same float operations in the same order, so results are bit-identical.
//
// What differs is only how data is fetched. The older kernels read each input row 4 floats per message (8 messages per row and
// weight group: 32 at M=4, 64 at M=8), and those messages, not DRAM, set their speed. Here one message brings 32 inputs, and
// where K is not split across sub-groups two weight groups and both scales arrive together.
//
// Compiled with loads bypassing L2 (weights are read once); the input rows are shared by all threads and ask for L1+L2 explicitly.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#ifdef __OPENCL_C_VERSION__
#include "xe_quant_dequant.h"
enum LSC_LDCC { LSC_LDCC_L1C_L3C = 4 };
__attribute__((pure)) uint4 __builtin_IB_lsc_load_global_uint4(const __global uint4* base, int immElemOff,
                                                               enum LSC_LDCC cacheOpt);
// Lane l receives p[4l .. 4l+3]: 32 floats in one message.
#define W6D_LOAD_X32(P, LANE) \
  as_float4(__builtin_IB_lsc_load_global_uint4((const __global uint4*)(P) + (LANE), 0, LSC_LDCC_L1C_L3C))
#define W6D_BCAST_F4(V, SRC_LANE) sub_group_broadcast((V), (SRC_LANE))
#define W6D_ROWS(M) __attribute__((opencl_unroll_hint(M))) for (uint r = 0u; r < (M); ++r)
#else
#define W6D_ROWS(M) for (uint r = 0u; r < (M); ++r)
#endif

#define W6D_SG8 __attribute__((intel_reqd_sub_group_size(8)))

// Four weights of each lane's row against x[4u .. 4u+3] of every input row.
#define W6D_STEP(M, WORD, SRC_LANE)                                               \
  {                                                                               \
    const float4 q = fma(convert_float4(as_char4(WORD)), s4, o4);                 \
    W6D_ROWS(M) acc[r] += dot(q, W6D_BCAST_F4(xv[r], SRC_LANE));                  \
  }

#define W6D_GROUP(M, LO4, HI2, SW, GROUP)                                         \
  {                                                                               \
    const float sc = decode_w6_scale((SW), has_zp);                               \
    const float nz = -(sc * (float)decode_w6_zs((SW), has_zp));                   \
    const float4 s4 = (float4)(sc * 0.25f), o4 = (float4)(nz);                    \
    const int8 w = unpack_w6_xe_k32((LO4), (HI2));                                \
    float4 xv[M];                                                                 \
    W6D_ROWS(M) xv[r] = W6D_LOAD_X32(A + r * K + (GROUP) * 32u, lane);            \
    W6D_STEP(M, as_uint(w.s0), 0u)                                                \
    W6D_STEP(M, as_uint(w.s1), 1u)                                                \
    W6D_STEP(M, as_uint(w.s2), 2u)                                                \
    W6D_STEP(M, as_uint(w.s3), 3u)                                                \
    W6D_STEP(M, as_uint(w.s4), 4u)                                                \
    W6D_STEP(M, as_uint(w.s5), 5u)                                                \
    W6D_STEP(M, as_uint(w.s6), 6u)                                                \
    W6D_STEP(M, as_uint(w.s7), 7u)                                                \
  }

#define W6D_ARGS                                                                  \
  __global const uchar *__restrict__ W, __global const float *__restrict__ A,     \
      __global float *__restrict__ C, uint rows_m, uint N, uint K, uint gs_shift, uint has_zp, uint k_par

// The host picks the kernel from (M, K, k_par); rows_m and gs_shift only keep the argument list of the kernels replaced.
#define DEFINE_W6_DECODE(M)                                                                              \
  /* K split over k_par sub-groups, partial sums added in slice order. */                                \
  W6D_SG8 __kernel void w6_decode_split_m##M(W6D_ARGS) {                                                 \
    __local float red[16 * 8 * M];                                                                       \
    const uint lane = get_sub_group_local_id(), sg = get_sub_group_id();                                 \
    const uint local_nb = sg / k_par, k_slice = sg - local_nb * k_par;                                   \
    const uint nb = get_group_id(0) * ((get_local_size(0) >> 3) / k_par) + local_nb;                     \
    const uint nb_cnt = (N + 7u) >> 3, groups = K >> 5, n = nb * 8u + lane;                              \
    float acc[M];                                                                                        \
    W6D_ROWS(M) acc[r] = 0.0f;                                                                           \
    if (nb < nb_cnt) {                                                                                   \
      __global const uint* p1 = (__global const uint*)W + (ulong)nb * (ulong)(groups * 48u);             \
      __global const ushort* p2 = (__global const ushort*)(W + (ulong)nb_cnt * (ulong)(groups * 192u)) + \
                                  (ulong)nb * (ulong)(groups * 8u);                                      \
      __attribute__((opencl_unroll_hint(1))) for (uint g = k_slice; g < groups; g += k_par) {            \
        const uint4 lo = intel_sub_group_block_read4(p1 + g * 48u);                                      \
        const uint2 hi = intel_sub_group_block_read2(p1 + g * 48u + 32u);                                \
        const ushort sw = intel_sub_group_block_read_us(p2 + g * 8u);                                    \
        W6D_GROUP(M, lo, hi, sw, g)                                                                      \
      }                                                                                                  \
    }                                                                                                    \
    if (k_par > 1u) {                                                                                    \
      W6D_ROWS(M) red[(sg * M + r) * 8u + lane] = acc[r];                                                \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                      \
      if (k_slice != 0u) return;                                                                         \
      for (uint s = 1u; s < k_par; ++s) {                                                                \
        W6D_ROWS(M) acc[r] += red[((sg + s) * M + r) * 8u + lane];                                       \
      }                                                                                                  \
    }                                                                                                    \
    if (n < N) {                                                                                         \
      W6D_ROWS(M) C[r * N + n] = acc[r];                                                                 \
    }                                                                                                    \
  }                                                                                                      \
  /* K not split (k_par == 1) and K a multiple of 64: two weight groups per turn. */                     \
  W6D_SG8 __kernel void w6_decode_pair_m##M(W6D_ARGS) {                                                  \
    const uint lane = get_sub_group_local_id();                                                          \
    const uint nb = get_group_id(0) * (get_local_size(0) >> 3) + get_sub_group_id();                     \
    const uint nb_cnt = (N + 7u) >> 3, groups = K >> 5, n = nb * 8u + lane;                              \
    if (nb >= nb_cnt) return;                                                                            \
    float acc[M];                                                                                        \
    W6D_ROWS(M) acc[r] = 0.0f;                                                                           \
    __global const uint* p1 = (__global const uint*)W + (ulong)nb * (ulong)(groups * 48u);               \
    __global const ushort* p2 = (__global const ushort*)(W + (ulong)nb_cnt * (ulong)(groups * 192u)) +   \
                                (ulong)nb * (ulong)(groups * 8u);                                        \
    __attribute__((opencl_unroll_hint(1))) for (uint g = 0u; g < groups; g += 2u) {                      \
      const uint8 a = intel_sub_group_block_read8(p1 + g * 48u);                                         \
      const uint4 b = intel_sub_group_block_read4(p1 + g * 48u + 64u);                                   \
      const ushort2 sw = intel_sub_group_block_read_us2(p2 + g * 8u);                                    \
      const uint4 lo0 = (uint4)(a.s0, a.s1, a.s2, a.s3), lo1 = (uint4)(a.s6, a.s7, b.x, b.y);            \
      const uint2 hi0 = (uint2)(a.s4, a.s5), hi1 = (uint2)(b.z, b.w);                                    \
      W6D_GROUP(M, lo0, hi0, sw.x, g)                                                                    \
      W6D_GROUP(M, lo1, hi1, sw.y, g + 1u)                                                               \
    }                                                                                                    \
    if (n < N) {                                                                                         \
      W6D_ROWS(M) C[r * N + n] = acc[r];                                                                 \
    }                                                                                                    \
  }

DEFINE_W6_DECODE(2)
DEFINE_W6_DECODE(3)
DEFINE_W6_DECODE(4)
DEFINE_W6_DECODE(5)
DEFINE_W6_DECODE(6)
DEFINE_W6_DECODE(7)
DEFINE_W6_DECODE(8)

#define W6D_HC_STEP(M, WORD, SRC_LANE)                                            \
  {                                                                               \
    const float4 q = convert_float4(as_char4(WORD));                              \
    W6D_ROWS(M) part[r] += dot(q, W6D_BCAST_F4(xv[r], SRC_LANE));                 \
  }

// lo[M][K] @ W_up[4*D][K]^T -> sigmoid gate on x_norm[M][4*D], mean over the 4 streams -> mixed_out[M][D].
// Work-group of 8 sub-groups: 2 row blocks x 4 streams. One SLM barrier for all rows.
#define DEFINE_HC_UP_DECODE(M)                                                                           \
  W6D_SG8 __kernel void hc_up_decode_w8_m##M(                                                            \
      __global const uchar *__restrict__ W, __global const float *__restrict__ A,                        \
      __global const float *__restrict__ x_norm, __global float *__restrict__ mixed_out, uint rows_m,    \
      uint D, uint K, uint gs_shift, uint has_zp, uint hc_count, uint k_par) {                           \
    __local float red[8 * 8 * M];                                                                        \
    const uint lane = get_sub_group_local_id(), sg = get_sub_group_id();                                 \
    const uint stream = sg & 3u, nb_d = get_group_id(0) * 2u + (sg >> 2);                                \
    const uint nb = stream * (D >> 3) + nb_d, groups = K >> 5, d = nb_d * 8u + lane;                     \
    __global const uint* p1 = (__global const uint*)W + (ulong)nb * (ulong)(groups * 64u);               \
    __global const ushort* p2 = (__global const ushort*)(W + (ulong)(D >> 1) * (ulong)(groups * 256u)) + \
                                (ulong)nb * (ulong)(groups * 8u);                                        \
    float acc[M];                                                                                        \
    W6D_ROWS(M) acc[r] = 0.0f;                                                                           \
    __attribute__((opencl_unroll_hint(1))) for (uint g = 0u; g < groups; ++g) {                          \
      const uint8 w = intel_sub_group_block_read8(p1 + g * 64u);                                         \
      const float sc = u16_to_f32(intel_sub_group_block_read_us(p2 + g * 8u));                           \
      float4 xv[M];                                                                                      \
      float part[M];                                                                                     \
      W6D_ROWS(M) {                                                                                      \
        xv[r] = W6D_LOAD_X32(A + r * K + g * 32u, lane);                                                 \
        part[r] = 0.0f;                                                                                  \
      }                                                                                                  \
      W6D_HC_STEP(M, w.s0, 0u)                                                                           \
      W6D_HC_STEP(M, w.s1, 1u)                                                                           \
      W6D_HC_STEP(M, w.s2, 2u)                                                                           \
      W6D_HC_STEP(M, w.s3, 3u)                                                                           \
      W6D_HC_STEP(M, w.s4, 4u)                                                                           \
      W6D_HC_STEP(M, w.s5, 5u)                                                                           \
      W6D_HC_STEP(M, w.s6, 6u)                                                                           \
      W6D_HC_STEP(M, w.s7, 7u)                                                                           \
      W6D_ROWS(M) acc[r] = fma(sc, part[r], acc[r]);                                                     \
    }                                                                                                    \
    W6D_ROWS(M) {                                                                                        \
      red[(sg * M + r) * 8u + lane] =                                                                    \
          x_norm[(r * 4u + stream) * D + d] * (1.0f / (1.0f + exp(-acc[r])));                            \
    }                                                                                                    \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                        \
    if (stream != 0u) return;                                                                            \
    W6D_ROWS(M) {                                                                                        \
      float sum = red[(sg * M + r) * 8u + lane];                                                         \
      for (uint h = 1u; h < 4u; ++h) sum += red[((sg + h) * M + r) * 8u + lane];                         \
      mixed_out[r * D + d] = sum * 0.25f;                                                                \
    }                                                                                                    \
  }

DEFINE_HC_UP_DECODE(2)
DEFINE_HC_UP_DECODE(3)
DEFINE_HC_UP_DECODE(4)
