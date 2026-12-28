#include "xe_quant_dequant.h"

// ============================================================================
// Naive SG=8 Coalesced Quantized GEMM Kernels (all 11 canonical matrix dtypes)
// C[m, n] = alpha * dot(dequant(W[n, :]), A[m, :]) + beta * C[m, n]
// ============================================================================

inline void write_c(__global float* C, ulong idx, float val, float alpha, float beta) {
  if (beta == 0.0f) {
    C[idx] = alpha * val;
  } else {
    C[idx] = fma(alpha, val, beta * C[idx]);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_fp32(__global const float* W,
                        __global const float* A,
                        __global float* C,
                        uint M,
                        uint N,
                        uint K,
                        float alpha,
                        float beta) {
  const uint n = get_global_id(0);
  const uint m = get_global_id(1);
  if (n >= N || m >= M) return;
  const float val = dot_row_fp32(W, A + (ulong)m * (ulong)K, n, K);
  write_c(C, (ulong)m * (ulong)N + (ulong)n, val, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_fp16_xe(__global const uchar* W,
                           __global const float* A,
                           __global float* C,
                           uint M,
                           uint N,
                           uint K,
                           float alpha,
                           float beta) {
  const uint n = get_global_id(0);
  const uint m = get_global_id(1);
  if (n >= N || m >= M) return;
  const float val = dot_row_fp16_xe(W, A + (ulong)m * (ulong)K, n, K);
  write_c(C, (ulong)m * (ulong)N + (ulong)n, val, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w8_xe(__global const uchar* W,
                         __global const float* A,
                         __global float* C,
                         uint M,
                         uint N,
                         uint K,
                         uint group_size,
                         float alpha,
                         float beta) {
  const uint n = get_global_id(0);
  const uint m = get_global_id(1);
  if (n >= N || m >= M) return;
  const float val = dot_row_w8_xe(W, A + (ulong)m * (ulong)K, n, N, K, group_size);
  write_c(C, (ulong)m * (ulong)N + (ulong)n, val, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w4_xe(__global const uchar* W,
                         __global const float* A,
                         __global float* C,
                         uint M,
                         uint N,
                         uint K,
                         uint group_size,
                         uint has_zp,
                         float alpha,
                         float beta) {
  const uint n = get_global_id(0);
  const uint m = get_global_id(1);
  if (n >= N || m >= M) return;
  const float val = dot_row_w4_xe(W, A + (ulong)m * (ulong)K, n, N, K, group_size, has_zp);
  write_c(C, (ulong)m * (ulong)N + (ulong)n, val, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_iq4_xs_xe(__global const uchar* W,
                             __global const float* A,
                             __global float* C,
                             uint M,
                             uint N,
                             uint K,
                             float alpha,
                             float beta) {
  const uint n = get_global_id(0);
  const uint m = get_global_id(1);
  if (n >= N || m >= M) return;
  const float val = dot_row_iq4_xs_xe(W, A + (ulong)m * (ulong)K, n, N, K);
  write_c(C, (ulong)m * (ulong)N + (ulong)n, val, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q4_k_xe(__global const uchar* W,
                           __global const float* A,
                           __global float* C,
                           uint M,
                           uint N,
                           uint K,
                           float alpha,
                           float beta) {
  const uint n = get_global_id(0);
  const uint m = get_global_id(1);
  if (n >= N || m >= M) return;
  const float val = dot_row_q4_k_xe(W, A + (ulong)m * (ulong)K, n, N, K);
  write_c(C, (ulong)m * (ulong)N + (ulong)n, val, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q5_k_xe(__global const uchar* W,
                           __global const float* A,
                           __global float* C,
                           uint M,
                           uint N,
                           uint K,
                           float alpha,
                           float beta) {
  const uint n = get_global_id(0);
  const uint m = get_global_id(1);
  if (n >= N || m >= M) return;
  const float val = dot_row_q5_k_xe(W, A + (ulong)m * (ulong)K, n, N, K);
  write_c(C, (ulong)m * (ulong)N + (ulong)n, val, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_q6_k_xe(__global const uchar* W,
                           __global const float* A,
                           __global float* C,
                           uint M,
                           uint N,
                           uint K,
                           float alpha,
                           float beta) {
  const uint n = get_global_id(0);
  const uint m = get_global_id(1);
  if (n >= N || m >= M) return;
  const float val = dot_row_q6_k_xe(W, A + (ulong)m * (ulong)K, n, N, K);
  write_c(C, (ulong)m * (ulong)N + (ulong)n, val, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w6_xe(__global const uchar* W,
                         __global const float* A,
                         __global float* C,
                         uint M,
                         uint N,
                         uint K,
                         uint group_size,
                         uint has_zp,
                         float alpha,
                         float beta) {
  const uint n = get_global_id(0);
  const uint m = get_global_id(1);
  if (n >= N || m >= M) return;
  const float val = dot_row_w6_xe(W, A + (ulong)m * (ulong)K, n, N, K, group_size, has_zp);
  write_c(C, (ulong)m * (ulong)N + (ulong)n, val, alpha, beta);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemm_w5_xe(__global const uchar* W,
                         __global const float* A,
                         __global float* C,
                         uint M,
                         uint N,
                         uint K,
                         uint group_size,
                         uint has_zp,
                         float alpha,
                         float beta) {
  const uint n = get_global_id(0);
  const uint m = get_global_id(1);
  if (n >= N || m >= M) return;
  const float val = dot_row_w5_xe(W, A + (ulong)m * (ulong)K, n, N, K, group_size, has_zp);
  write_c(C, (ulong)m * (ulong)N + (ulong)n, val, alpha, beta);
}

// ============================================================================
// Batched MoE Expert GEMM over [T, top_k] slots (T08 replaces with grouped XMX)
// For each token t in [0, T) and fixed slot_idx s in [0, top_k):
//   e = expert_ids[t * top_k + s]
//   C[t, n] = dot(W_exps[e][n, :], A[t, :])
// ============================================================================

inline float dot_row_dispatch(__global const uchar* W, __global const float* x,
                              uint dtype, uint n, uint N, uint K, uint gs, uint has_zp) {
  switch (dtype) {
    case 0u: return dot_row_fp32((__global const float*)W, x, n, K);
    case 1u: return dot_row_fp16_xe(W, x, n, K);
    case 2u: return dot_row_w8_xe(W, x, n, N, K, gs);
    case 3u: return dot_row_w8_xe(W, x, n, N, K, 32u);
    case 4u: return dot_row_w4_xe(W, x, n, N, K, gs, has_zp);
    case 5u: return dot_row_iq4_xs_xe(W, x, n, N, K);
    case 6u: return dot_row_q4_k_xe(W, x, n, N, K);
    case 7u: return dot_row_q5_k_xe(W, x, n, N, K);
    case 8u: return dot_row_q6_k_xe(W, x, n, N, K);
    case 9u: return dot_row_w6_xe(W, x, n, N, K, gs, has_zp);
    case 10u: return dot_row_w5_xe(W, x, n, N, K, gs, has_zp);
    default: return 0.0f;
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_batched_slot_gemm(__global const uchar* W_exps,
                                    __global const float* A,
                                    __global float* C,
                                    __global const uint* expert_ids,
                                    __global const float* expert_weights,
                                    uint slot_idx,
                                    uint top_k,
                                    ulong expert_stride_bytes,
                                    uint dtype,
                                    uint T,
                                    uint N,
                                    uint K,
                                    uint group_size,
                                    uint has_zp,
                                    uint accum_weighted) {
  const uint n = get_global_id(0);
  const uint t = get_global_id(1);
  if (n >= N || t >= T) return;

  const uint eid = expert_ids[(ulong)t * (ulong)top_k + (ulong)slot_idx];
  const ulong out_idx = (ulong)t * (ulong)N + (ulong)n;
  if (eid == 0xFFFFFFFFu) {
    if (!accum_weighted) {
      C[out_idx] = 0.0f;
    }
    return;
  }
  if (accum_weighted) {
    const float w = expert_weights[(ulong)t * (ulong)top_k + (ulong)slot_idx];
    if (w == 0.0f) return;
    __global const uchar* W = W_exps + (ulong)eid * expert_stride_bytes;
    const float val =
        dot_row_dispatch(W, A + (ulong)t * (ulong)K, dtype, n, N, K, group_size, has_zp);
    C[out_idx] = fma(w, val, C[out_idx]);
  } else {
    __global const uchar* W = W_exps + (ulong)eid * expert_stride_bytes;
    C[out_idx] = dot_row_dispatch(W, A + (ulong)t * (ulong)K, dtype, n, N, K, group_size, has_zp);
  }
}
