// V03 vision tower (Qwen4-35B-A3B model.visual.*) kernels for Arc 140T (arl-h).
//
// FP16 storage, FP32 accumulation. Shapes: width 1152, 16 heads x 72, MLP 4304, merge 2x2.
// Token order is (frame, block_row, block_col, intra_row, intra_col); a qkv row is [Q | K | V].
//
//   vision_f32_to_f16          pixels f32 -> f16
//   vision_pos_embed_add_f16   bilinear 48x48 position table -> token order, added in place
//   vision_rotary_tables_f16   2D rotary cos/sin, one 72-wide row per token
//   vision_layernorm_f16       rows x width, eps 1e-6
//   vision_matmul_f16_xmx      C = act(A * W^T + bias) + residual, dpas.8x8x16 (subgroup 8)
//   vision_matmul_f16          the same for few rows, one work-item per element
//   vision_rotary_qkv_f16      in-place rotary on the Q and K thirds
//   vision_pack_qkv_f16        Q, K, V of one layer into dpas operand order (80-wide head dim)
//   vision_attention_xmx       per-frame attention on dpas.8x8x16, online softmax per 16 keys
//
// The host decides all launch geometry (see src/vision/encoder_gpu.h); nothing here assumes a
// sequence length.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define VIS_WIDTH 1152u
#define VIS_HEADS 16u
#define VIS_HEAD_DIM 72u
#define VIS_MERGE 2u
#define VIS_POS_SIDE 48u

__kernel void vision_f32_to_f16(__global const float* __restrict__ src,
                                __global half* __restrict__ dst,
                                uint count) {
  const uint i = get_global_id(0);
  if (i >= count) return;
  dst[i] = (half)src[i];
}

// Token m of a frame -> (row, col) of the h x w patch grid.
#define VIS_TOKEN_ROW_COL(m, blocks_w, row, col)      \
  do {                                                \
    const uint iw_ = (m) & 1u;                        \
    const uint t1_ = (m) >> 1;                        \
    const uint ih_ = t1_ & 1u;                        \
    const uint t2_ = t1_ >> 1;                        \
    const uint bw_ = t2_ % (blocks_w);                \
    const uint bh_ = t2_ / (blocks_w);                \
    (row) = bh_ * VIS_MERGE + ih_;                    \
    (col) = bw_ * VIS_MERGE + iw_;                    \
  } while (0)

__kernel void vision_pos_embed_add_f16(__global const half* __restrict__ table,
                                       __global float* __restrict__ x,
                                       uint grid_h,
                                       uint grid_w,
                                       uint frames) {
  const uint m = get_global_id(0);
  const uint f = get_global_id(1);
  const uint frame = grid_h * grid_w;
  if (m >= frame || f >= frames) return;

  uint row, col;
  VIS_TOKEN_ROW_COL(m, grid_w >> 1, row, col);

  // linspace(0, side-1, steps): start + i * step, exactly as transformers computes it.
  const float hstep = (grid_h > 1u) ? (float)(VIS_POS_SIDE - 1u) / (float)(grid_h - 1u) : 0.0f;
  const float wstep = (grid_w > 1u) ? (float)(VIS_POS_SIDE - 1u) / (float)(grid_w - 1u) : 0.0f;
  const float hi = (float)row * hstep;
  const float wi = (float)col * wstep;
  const uint h0 = (uint)hi;
  const uint w0 = (uint)wi;
  const uint h1 = min(h0 + 1u, VIS_POS_SIDE - 1u);
  const uint w1 = min(w0 + 1u, VIS_POS_SIDE - 1u);
  const float dh = hi - (float)h0;
  const float dw = wi - (float)w0;
  const float a00 = (1.0f - dh) * (1.0f - dw);
  const float a01 = (1.0f - dh) * dw;
  const float a10 = dh * (1.0f - dw);
  const float a11 = dh * dw;

  __global const half* t00 = table + (ulong)(h0 * VIS_POS_SIDE + w0) * VIS_WIDTH;
  __global const half* t01 = table + (ulong)(h0 * VIS_POS_SIDE + w1) * VIS_WIDTH;
  __global const half* t10 = table + (ulong)(h1 * VIS_POS_SIDE + w0) * VIS_WIDTH;
  __global const half* t11 = table + (ulong)(h1 * VIS_POS_SIDE + w1) * VIS_WIDTH;
  __global float* dst = x + (ulong)(f * frame + m) * VIS_WIDTH;
  for (uint d = 0u; d < VIS_WIDTH; ++d) {
    const float p = a00 * (float)t00[d] + a01 * (float)t01[d] + a10 * (float)t10[d] + a11 * (float)t11[d];
    dst[d] += p;
  }
}

__kernel void vision_rotary_tables_f16(__global half* __restrict__ cosv,
                                       __global half* __restrict__ sinv,
                                       uint grid_h,
                                       uint grid_w,
                                       uint frames) {
  const uint m = get_global_id(0);
  const uint f = get_global_id(1);
  const uint frame = grid_h * grid_w;
  if (m >= frame || f >= frames) return;

  uint row, col;
  VIS_TOKEN_ROW_COL(m, grid_w >> 1, row, col);

  const uint half_dim = VIS_HEAD_DIM / 2u;  // 36
  const uint freq = half_dim / 2u;          // 18
  __global half* co = cosv + (ulong)(f * frame + m) * VIS_HEAD_DIM;
  __global half* si = sinv + (ulong)(f * frame + m) * VIS_HEAD_DIM;
  for (uint j = 0u; j < freq; ++j) {
    const float inv_freq = 1.0f / pow(10000.0f, (float)(2u * j) / (float)half_dim);
    const float a = (float)row * inv_freq;
    const float b = (float)col * inv_freq;
    const float ca = cos(a), sa = sin(a);
    const float cb = cos(b), sb = sin(b);
    co[j] = (half)ca;
    si[j] = (half)sa;
    co[freq + j] = (half)cb;
    si[freq + j] = (half)sb;
    co[half_dim + j] = (half)ca;
    si[half_dim + j] = (half)sa;
    co[half_dim + freq + j] = (half)cb;
    si[half_dim + freq + j] = (half)sb;
  }
}

// x is the FP32 residual stream (in_f32 != 0) or an FP16 activation. width is a multiple of 8.
// Subgroup 8 and eight elements per load on purpose: 256 rows then run on 32 threads instead of 8,
// and each pass over a row is width / 8 messages.
#define VIS_ROW8(i)                                                                          \
  ((in_f32 != 0u) ? vload8(0u, xfr + (i))                                                    \
                  : (float8)((float)xr[(i)], (float)xr[(i) + 1u], (float)xr[(i) + 2u],       \
                             (float)xr[(i) + 3u], (float)xr[(i) + 4u], (float)xr[(i) + 5u],  \
                             (float)xr[(i) + 6u], (float)xr[(i) + 7u]))
#define VIS_SUM8(v) \
  ((((v).s0 + (v).s1) + ((v).s2 + (v).s3)) + (((v).s4 + (v).s5) + ((v).s6 + (v).s7)))
#define VIS_LN_OUT(k) orow[i + k##u] = (half)((v.s##k - mean) * inv * (float)w[i + k##u] + (float)b[i + k##u])

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void vision_layernorm_f16(__global const half* __restrict__ x,
                                   __global const float* __restrict__ xf,
                                   __global const half* __restrict__ w,
                                   __global const half* __restrict__ b,
                                   __global half* __restrict__ out,
                                   uint rows,
                                   uint width,
                                   uint in_f32) {
  const uint r = get_global_id(0);
  if (r >= rows) return;
  // The unused input is a null pointer: no arithmetic on it.
  __global const half* xr = (in_f32 != 0u) ? x : x + (ulong)r * width;
  __global const float* xfr = (in_f32 != 0u) ? xf + (ulong)r * width : xf;
  float8 acc = (float8)(0.0f);
  for (uint i = 0u; i < width; i += 8u) acc = acc + VIS_ROW8(i);
  const float mean = VIS_SUM8(acc) / (float)width;
  const float8 minus_mean = (float8)(-mean);
  acc = (float8)(0.0f);
  for (uint i = 0u; i < width; i += 8u) {
    const float8 d = VIS_ROW8(i) + minus_mean;
    acc = acc + d * d;
  }
  const float inv = 1.0f / sqrt(VIS_SUM8(acc) / (float)width + 1.0e-6f);
  __global half* orow = out + (ulong)r * width;
  for (uint i = 0u; i < width; i += 8u) {
    const float8 v = VIS_ROW8(i);
    VIS_LN_OUT(0);
    VIS_LN_OUT(1);
    VIS_LN_OUT(2);
    VIS_LN_OUT(3);
    VIS_LN_OUT(4);
    VIS_LN_OUT(5);
    VIS_LN_OUT(6);
    VIS_LN_OUT(7);
  }
}

// C[M,N] = act(A[M,K] * W[N,K]^T + bias[N]) + residual[M,N].
// act: 0 none, 1 gelu_pytorch_tanh, 2 gelu (erf); bit 2 set adds the residual buffer.
//
// W is packed on the host (GpuPipeline::pack_matmul_weight) in the order of the dpas B operand:
// column tiles of 8 (the last one padded), then k in steps of 16, then 8 k-pairs x 8 columns, so
// one block read fills the operand. K must be a multiple of 16. A is row-major: 16 consecutive
// halves of a row are one register of the A operand, one block read.
#define VIS_MM_WINDEX(n, k2, K) \
  ((ulong)((n) >> 3) * ((K) >> 1) * 8u + (ulong)(k2) * 8u + ((n) & 7u))

// 0.5 * x * (1 + tanh(z)) written as x / (1 + exp(-2 z)): the same function, one exp.
#define VIS_ACT(x_)                                                                       \
  do {                                                                                    \
    if ((act & 3u) == 1u) {                                                               \
      x_ = x_ / (1.0f + exp(-1.5957691216057308f * (x_ + 0.044715f * x_ * x_ * x_)));      \
    } else if ((act & 3u) == 2u) {                                                        \
      x_ = 0.5f * x_ * (1.0f + erf(x_ * 0.70710678118654752f));                           \
    }                                                                                     \
  } while (0)

// Tiling: one subgroup of 8 lanes per 16 rows x 16 columns; the work-group is a stack of row
// tiles over the same 16 columns, so its subgroups share one sweep over that part of W.
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void vision_matmul_f16_xmx(__global const half* __restrict__ a,
                                    __global const half* __restrict__ w,
                                    __global const half* __restrict__ bias,
                                    __global const float* __restrict__ resid,
                                    __global half* __restrict__ c,
                                    uint M,
                                    uint N,
                                    uint K,
                                    uint act,
                                    uint out_f32) {
  const uint lane = get_sub_group_local_id();
  const uint m0 = (get_group_id(1) * get_num_sub_groups() + get_sub_group_id()) * 16u;
  const uint n0 = get_group_id(0) * 16u;
  if (m0 >= M || n0 >= N) return;
  const uint K2 = K >> 1;

  __global const uint* ap = (__global const uint*)a + (ulong)m0 * K2;
  __global const uint* wp = (__global const uint*)w;
  __global const uint* w0 = wp + VIS_MM_WINDEX(n0, 0u, K);
  // A last tile without a second half reads the first one twice; the store drops it.
  __global const uint* w1 = wp + VIS_MM_WINDEX((n0 + 8u < N) ? n0 + 8u : n0, 0u, K);
  __global float* c_f = (__global float*)c;

  // Rows past the end repeat the last row; the store drops them.
  const uint last = M - 1u - m0;
  const uint off0 = min(0u, last) * K2;
  const uint off1 = min(1u, last) * K2;
  const uint off2 = min(2u, last) * K2;
  const uint off3 = min(3u, last) * K2;
  const uint off4 = min(4u, last) * K2;
  const uint off5 = min(5u, last) * K2;
  const uint off6 = min(6u, last) * K2;
  const uint off7 = min(7u, last) * K2;
  const uint off8 = min(8u, last) * K2;
  const uint off9 = min(9u, last) * K2;
  const uint off10 = min(10u, last) * K2;
  const uint off11 = min(11u, last) * K2;
  const uint off12 = min(12u, last) * K2;
  const uint off13 = min(13u, last) * K2;
  const uint off14 = min(14u, last) * K2;
  const uint off15 = min(15u, last) * K2;

#define VIS_LOAD_A8(o0, o1, o2, o3, o4, o5, o6, o7)                                             \
  as_int8((uint8)(intel_sub_group_block_read(ap + o0 + k2), intel_sub_group_block_read(ap + o1 + k2), \
                  intel_sub_group_block_read(ap + o2 + k2), intel_sub_group_block_read(ap + o3 + k2), \
                  intel_sub_group_block_read(ap + o4 + k2), intel_sub_group_block_read(ap + o5 + k2), \
                  intel_sub_group_block_read(ap + o6 + k2), intel_sub_group_block_read(ap + o7 + k2)))

  float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c10 = (float8)(0.0f), c11 = (float8)(0.0f);
  for (uint k2 = 0u; k2 < K2; k2 += 8u) {
    const int8 a0 = VIS_LOAD_A8(off0, off1, off2, off3, off4, off5, off6, off7);
    const int8 a1 = VIS_LOAD_A8(off8, off9, off10, off11, off12, off13, off14, off15);
    const int8 b0 = as_int8(intel_sub_group_block_read8(w0 + k2 * 8u));
    const int8 b1 = as_int8(intel_sub_group_block_read8(w1 + k2 * 8u));
    c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);
    c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);
    c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);
    c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);
  }

#define VIS_STORE(v, i, row, col_, bias_)                             \
  do {                                                                \
    const uint row_ = (row);                                          \
    if (row_ < M && col_ < N) {                                       \
      float x_ = v.s##i + bias_;                                      \
      VIS_ACT(x_);                                                    \
      if ((act & 4u) != 0u) x_ += resid[(ulong)row_ * N + col_];      \
      if (out_f32 != 0u) c_f[(ulong)row_ * N + col_] = x_;            \
      else c[(ulong)row_ * N + col_] = (half)x_;                      \
    }                                                                 \
  } while (0)

  const uint col0 = n0 + lane, col1 = n0 + 8u + lane;
  const float bias0 = (col0 < N) ? (float)bias[col0] : 0.0f;
  const float bias1 = (col1 < N) ? (float)bias[col1] : 0.0f;
  VIS_STORE(c00, 0, m0 + 0u, col0, bias0);
  VIS_STORE(c00, 1, m0 + 1u, col0, bias0);
  VIS_STORE(c00, 2, m0 + 2u, col0, bias0);
  VIS_STORE(c00, 3, m0 + 3u, col0, bias0);
  VIS_STORE(c00, 4, m0 + 4u, col0, bias0);
  VIS_STORE(c00, 5, m0 + 5u, col0, bias0);
  VIS_STORE(c00, 6, m0 + 6u, col0, bias0);
  VIS_STORE(c00, 7, m0 + 7u, col0, bias0);
  VIS_STORE(c01, 0, m0 + 0u, col1, bias1);
  VIS_STORE(c01, 1, m0 + 1u, col1, bias1);
  VIS_STORE(c01, 2, m0 + 2u, col1, bias1);
  VIS_STORE(c01, 3, m0 + 3u, col1, bias1);
  VIS_STORE(c01, 4, m0 + 4u, col1, bias1);
  VIS_STORE(c01, 5, m0 + 5u, col1, bias1);
  VIS_STORE(c01, 6, m0 + 6u, col1, bias1);
  VIS_STORE(c01, 7, m0 + 7u, col1, bias1);
  VIS_STORE(c10, 0, m0 + 8u, col0, bias0);
  VIS_STORE(c10, 1, m0 + 9u, col0, bias0);
  VIS_STORE(c10, 2, m0 + 10u, col0, bias0);
  VIS_STORE(c10, 3, m0 + 11u, col0, bias0);
  VIS_STORE(c10, 4, m0 + 12u, col0, bias0);
  VIS_STORE(c10, 5, m0 + 13u, col0, bias0);
  VIS_STORE(c10, 6, m0 + 14u, col0, bias0);
  VIS_STORE(c10, 7, m0 + 15u, col0, bias0);
  VIS_STORE(c11, 0, m0 + 8u, col1, bias1);
  VIS_STORE(c11, 1, m0 + 9u, col1, bias1);
  VIS_STORE(c11, 2, m0 + 10u, col1, bias1);
  VIS_STORE(c11, 3, m0 + 11u, col1, bias1);
  VIS_STORE(c11, 4, m0 + 12u, col1, bias1);
  VIS_STORE(c11, 5, m0 + 13u, col1, bias1);
  VIS_STORE(c11, 6, m0 + 14u, col1, bias1);
  VIS_STORE(c11, 7, m0 + 15u, col1, bias1);
}

// Same contract as vision_matmul_f16_xmx, one work-item per output element. Used when M < 32,
// where the dpas tiles would be mostly padding.
__kernel void vision_matmul_f16(__global const half* __restrict__ a,
                                __global const half* __restrict__ w,
                                __global const half* __restrict__ bias,
                                __global const float* __restrict__ resid,
                                __global half* __restrict__ c,
                                uint M,
                                uint N,
                                uint K,
                                uint act,
                                uint out_f32) {
  const uint n = get_global_id(0);
  const uint m = get_global_id(1);
  if (m >= M || n >= N) return;
  __global const half* ar = a + (ulong)m * K;
  __global const half* wr = w + 2u * VIS_MM_WINDEX(n, 0u, K);
  float x = 0.0f;
  for (uint k2 = 0u; k2 < (K >> 1); ++k2) {
    x += (float)ar[2u * k2] * (float)wr[16u * k2] + (float)ar[2u * k2 + 1u] * (float)wr[16u * k2 + 1u];
  }
  x += (float)bias[n];
  VIS_ACT(x);
  if ((act & 4u) != 0u) x += resid[(ulong)m * N + n];
  if (out_f32 != 0u) ((__global float*)c)[(ulong)m * N + n] = x;
  else c[(ulong)m * N + n] = (half)x;
}

// Work-item (token, head) with heads 0..15 = Q and 16..31 = K.
__kernel void vision_rotary_qkv_f16(__global half* __restrict__ qkv,
                                    __global const half* __restrict__ cosv,
                                    __global const half* __restrict__ sinv,
                                    uint tokens) {
  const uint t = get_global_id(0);
  const uint qk_head = get_global_id(1);
  if (t >= tokens || qk_head >= 2u * VIS_HEADS) return;
  __global const half* co = cosv + (ulong)t * VIS_HEAD_DIM;
  __global const half* si = sinv + (ulong)t * VIS_HEAD_DIM;
  const uint half_dim = VIS_HEAD_DIM / 2u;
  __global half* v = qkv + (ulong)t * 3u * VIS_WIDTH + qk_head * VIS_HEAD_DIM;
  // One (d, d + half_dim) pair at a time, both read before either is written: no scratch array.
  for (uint d = 0u; d < half_dim; ++d) {
    const float lo = (float)v[d];
    const float hi = (float)v[d + half_dim];
    v[d] = (half)(lo * (float)co[d] + (-hi) * (float)si[d]);
    v[d + half_dim] = (half)(hi * (float)co[d + half_dim] + lo * (float)si[d + half_dim]);
  }
}

// ---- attention on the XMX ---------------------------------------------------------------------
// vision_pack_qkv_f16 writes, per (frame, head), three blocks of uint (2 halves each). A tile is
// 64 uints = one dpas operand = one 8-register block read, element [r * 8 + lane]:
//   Q  2 * F16 query tiles x 5 steps:  r = k-pair, lane = query          (B operand)
//   K  2 * F16 key tiles x 5 steps:    r = key,    lane = k-pair         (A operand)
//   V  F16 key steps x 9 dim tiles:    r = dim,    lane = pair of keys   (A operand)
// with F16 = ceil(frame / 16). The head dim is padded from 72 to 80 (5 x 16) and the token count
// to F16 * 16, both with zeros.
#define VIS_ATT_STEPS 5u
#define VIS_ATT_DTILES 9u
#define VIS_ATT_QK_TILE 320u  // 5 steps x 64 uints
#define VIS_ATT_V_TILE 576u   // 9 dim tiles x 64 uints
#define VIS_ATT_BLOCK(f16) ((f16) * (4u * VIS_ATT_QK_TILE + VIS_ATT_V_TILE))
#define VIS_ATT_NEG -3.0e38f

__kernel void vision_pack_qkv_f16(__global const half* __restrict__ qkv,
                                  __global uint* __restrict__ packed,
                                  uint frame,
                                  uint frames) {
  const uint pair = get_global_id(0);  // two tokens per work-item
  const uint fh = get_global_id(1);    // frame * 16 + head
  if (fh >= frames * VIS_HEADS) return;
  const uint hd = fh % VIS_HEADS;
  const uint f16 = (frame + 15u) >> 4;
  if (pair >= f16 * 8u) return;

  const uint t0 = pair * 2u;
  const uint t1 = t0 + 1u;
  const uint ok0 = (t0 < frame) ? 0xFFFFFFFFu : 0u;
  const uint ok1 = (t1 < frame) ? 0xFFFFFFFFu : 0u;
  __global const uint* qkv_u =
      (__global const uint*)qkv + (ulong)(fh / VIS_HEADS) * frame * 1728u;  // this frame's tokens
  __global const uint* src0 = qkv_u + (ulong)(ok0 != 0u ? t0 : 0u) * 1728u + hd * 36u;
  __global const uint* src1 = qkv_u + (ulong)(ok1 != 0u ? t1 : 0u) * 1728u + hd * 36u;

  __global uint* q_dst = packed + (ulong)fh * VIS_ATT_BLOCK(f16);
  __global uint* k_dst = q_dst + (ulong)(2u * f16) * VIS_ATT_QK_TILE;
  __global uint* v_dst = k_dst + (ulong)(2u * f16) * VIS_ATT_QK_TILE;

  const uint tile0 = t0 >> 3, lane0 = t0 & 7u;
  const uint tile1 = t1 >> 3, lane1 = t1 & 7u;
  for (uint s = 0u; s < VIS_ATT_STEPS; ++s) {
    const uint n = (s < 4u) ? 8u : 4u;  // the fifth step is half padding (dims 72..79)
    for (uint u = 0u; u < 8u; ++u) {
      // A token row is [Q | K | V]: 576 uints each, 36 per head.
      const uint q0 = ((u < n) ? src0[s * 8u + u] : 0u) & ok0;
      const uint q1 = ((u < n) ? src1[s * 8u + u] : 0u) & ok1;
      const uint k0v = ((u < n) ? src0[576u + s * 8u + u] : 0u) & ok0;
      const uint k1v = ((u < n) ? src1[576u + s * 8u + u] : 0u) & ok1;
      q_dst[tile0 * VIS_ATT_QK_TILE + s * 64u + u * 8u + lane0] = q0;
      q_dst[tile1 * VIS_ATT_QK_TILE + s * 64u + u * 8u + lane1] = q1;
      k_dst[tile0 * VIS_ATT_QK_TILE + s * 64u + lane0 * 8u + u] = k0v;
      k_dst[tile1 * VIS_ATT_QK_TILE + s * 64u + lane1 * 8u + u] = k1v;
    }
  }
  const uint step = t0 >> 4, ku = (t0 & 15u) >> 1;
  for (uint d = 0u; d < VIS_ATT_DTILES; ++d) {
    for (uint m = 0u; m < 8u; ++m) {
      // V[k][8d + m] of both tokens: the half at (m & 1) of uint d * 4 + (m >> 1).
      const uint idx = d * 4u + (m >> 1);
      const uint sh = (m & 1u) * 16u;
      const uint v0 = (src0[1152u + idx] & ok0) >> sh;
      const uint v1 = (src1[1152u + idx] & ok1) >> sh;
      v_dst[(step * VIS_ATT_DTILES + d) * 64u + m * 8u + ku] = (v0 & 0xFFFFu) | (v1 << 16);
    }
  }
}

#define VIS_SCALE8(v, c)                                                                    \
  (v) = (float8)((v).s0 * (c), (v).s1 * (c), (v).s2 * (c), (v).s3 * (c), (v).s4 * (c),       \
                 (v).s5 * (c), (v).s6 * (c), (v).s7 * (c))
#define VIS_EXP8(v, m)                                                                      \
  (float8)(exp((v).s0 - (m)), exp((v).s1 - (m)), exp((v).s2 - (m)), exp((v).s3 - (m)),       \
           exp((v).s4 - (m)), exp((v).s5 - (m)), exp((v).s6 - (m)), exp((v).s7 - (m)))
#define VIS_MAX8(v)                                                                          \
  fmax(fmax(fmax((v).s0, (v).s1), fmax((v).s2, (v).s3)), fmax(fmax((v).s4, (v).s5), fmax((v).s6, (v).s7)))
#define VIS_STORE8(v, o, inv)                                                                \
  do {                                                                                       \
    (o)[0] = (half)((v).s0 * (inv));                                                         \
    (o)[1] = (half)((v).s1 * (inv));                                                         \
    (o)[2] = (half)((v).s2 * (inv));                                                         \
    (o)[3] = (half)((v).s3 * (inv));                                                         \
    (o)[4] = (half)((v).s4 * (inv));                                                         \
    (o)[5] = (half)((v).s5 * (inv));                                                         \
    (o)[6] = (half)((v).s6 * (inv));                                                         \
    (o)[7] = (half)((v).s7 * (inv));                                                         \
  } while (0)
// Keys past the end of the frame are padding and must not enter the softmax.
#define VIS_MASK_KEYS(v, kb)                              \
  do {                                                    \
    if ((kb) + 0u >= frame) (v).s0 = VIS_ATT_NEG;         \
    if ((kb) + 1u >= frame) (v).s1 = VIS_ATT_NEG;         \
    if ((kb) + 2u >= frame) (v).s2 = VIS_ATT_NEG;         \
    if ((kb) + 3u >= frame) (v).s3 = VIS_ATT_NEG;         \
    if ((kb) + 4u >= frame) (v).s4 = VIS_ATT_NEG;         \
    if ((kb) + 5u >= frame) (v).s5 = VIS_ATT_NEG;         \
    if ((kb) + 6u >= frame) (v).s6 = VIS_ATT_NEG;         \
    if ((kb) + 7u >= frame) (v).s7 = VIS_ATT_NEG;         \
  } while (0)
// Probabilities of the 16 keys as the B operand of the V product: component u is key pair u of
// this lane's query (keys are the rows of the score tiles, so no lane crosses another).
#define VIS_PACK_PB(dst, e0, e1)                                                                        \
  do {                                                                                                  \
    (dst).s0 = (uint)as_ushort((half)(e0).s0) | ((uint)as_ushort((half)(e0).s1) << 16);                 \
    (dst).s1 = (uint)as_ushort((half)(e0).s2) | ((uint)as_ushort((half)(e0).s3) << 16);                 \
    (dst).s2 = (uint)as_ushort((half)(e0).s4) | ((uint)as_ushort((half)(e0).s5) << 16);                 \
    (dst).s3 = (uint)as_ushort((half)(e0).s6) | ((uint)as_ushort((half)(e0).s7) << 16);                 \
    (dst).s4 = (uint)as_ushort((half)(e1).s0) | ((uint)as_ushort((half)(e1).s1) << 16);                 \
    (dst).s5 = (uint)as_ushort((half)(e1).s2) | ((uint)as_ushort((half)(e1).s3) << 16);                 \
    (dst).s6 = (uint)as_ushort((half)(e1).s4) | ((uint)as_ushort((half)(e1).s5) << 16);                 \
    (dst).s7 = (uint)as_ushort((half)(e1).s6) | ((uint)as_ushort((half)(e1).s7) << 16);                 \
  } while (0)

// One subgroup per 8 queries (lane = query) and per (frame, head). Keys are walked in steps of 16
// with an online softmax: the score tiles are transposed (keys are the rows, the lane's query is
// the column), which makes the probabilities the B operand of the V product without any shuffle.
// Per 16 keys: 10 dpas for Q * K^T (80 padded dims) and 9 for P * V. The scores are FP32 (the dpas
// accumulator) and scaled there, so nothing can overflow FP16; the probabilities are FP16 in [0, 1].
// Q stays in registers. All subgroups of a work-group walk the same K and V, so while
// they stay in step one DRAM or L2 read serves all of them. q_base must be a multiple of 8.
#define VIS_READ_TILE(p) as_int8(intel_sub_group_block_read8(p))
#define VIS_ATT_SCORE(s)                                                                             \
  do {                                                                                               \
    s0 = intel_sub_group_f16_f16_matrix_mad_k16(VIS_READ_TILE(kt + s * 64u), q##s, s0);              \
    s1 = intel_sub_group_f16_f16_matrix_mad_k16(VIS_READ_TILE(kt + VIS_ATT_QK_TILE + s * 64u), q##s, s1); \
  } while (0)

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void vision_attention_xmx(__global const uint* __restrict__ packed,
                                   __global half* __restrict__ out,
                                   uint frame,
                                   uint frames,
                                   uint q_base,
                                   uint q_count) {
  const uint tile = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint fh = get_group_id(1);
  if (tile * 8u >= q_count || fh >= frames * VIS_HEADS) return;
  const uint f = fh / VIS_HEADS;
  const uint hd = fh % VIS_HEADS;

  const uint f16 = (frame + 15u) >> 4;
  __global const uint* head = packed + (ulong)fh * VIS_ATT_BLOCK(f16);
  __global const uint* qp = head + (ulong)((q_base >> 3) + tile) * VIS_ATT_QK_TILE;
  __global const uint* kp = head + (ulong)(2u * f16) * VIS_ATT_QK_TILE;
  __global const uint* vp = kp + (ulong)(2u * f16) * VIS_ATT_QK_TILE;
  const int8 q0 = VIS_READ_TILE(qp);
  const int8 q1 = VIS_READ_TILE(qp + 64u);
  const int8 q2 = VIS_READ_TILE(qp + 128u);
  const int8 q3 = VIS_READ_TILE(qp + 192u);
  const int8 q4 = VIS_READ_TILE(qp + 256u);

  float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
  float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
  float8 o8 = (float8)(0.0f);
  float run_max = VIS_ATT_NEG;
  float run_sum = 0.0f;
  const float scale = 1.0f / sqrt((float)VIS_HEAD_DIM);

  for (uint j = 0u; j < f16; ++j) {
    __global const uint* kt = kp + (ulong)j * (2u * VIS_ATT_QK_TILE);
    float8 s0 = (float8)(0.0f), s1 = (float8)(0.0f);
    VIS_ATT_SCORE(0);
    VIS_ATT_SCORE(1);
    VIS_ATT_SCORE(2);
    VIS_ATT_SCORE(3);
    VIS_ATT_SCORE(4);
    VIS_SCALE8(s0, scale);
    VIS_SCALE8(s1, scale);
    const uint k0 = j * 16u;
    if (k0 + 16u > frame) {
      VIS_MASK_KEYS(s0, k0);
      VIS_MASK_KEYS(s1, k0 + 8u);
    }

    const float new_max = fmax(run_max, fmax(VIS_MAX8(s0), VIS_MAX8(s1)));
    const float corr = exp(run_max - new_max);
    const float8 e0 = VIS_EXP8(s0, new_max);
    const float8 e1 = VIS_EXP8(s1, new_max);
    // Summed here and not after the V product: e0 and e1 are 16 registers that would otherwise stay
    // live next to the V tiles and make the kernel spill.
    run_sum = run_sum * corr + (VIS_SUM8(e0) + VIS_SUM8(e1));
    uint8 pb;
    VIS_PACK_PB(pb, e0, e1);
    const int8 pbi = as_int8(pb);

    __global const uint* vt = vp + (ulong)j * VIS_ATT_V_TILE;
    VIS_SCALE8(o0, corr);
    VIS_SCALE8(o1, corr);
    VIS_SCALE8(o2, corr);
    VIS_SCALE8(o3, corr);
    VIS_SCALE8(o4, corr);
    VIS_SCALE8(o5, corr);
    VIS_SCALE8(o6, corr);
    VIS_SCALE8(o7, corr);
    VIS_SCALE8(o8, corr);
    o0 = intel_sub_group_f16_f16_matrix_mad_k16(VIS_READ_TILE(vt + 0u), pbi, o0);
    o1 = intel_sub_group_f16_f16_matrix_mad_k16(VIS_READ_TILE(vt + 64u), pbi, o1);
    o2 = intel_sub_group_f16_f16_matrix_mad_k16(VIS_READ_TILE(vt + 128u), pbi, o2);
    o3 = intel_sub_group_f16_f16_matrix_mad_k16(VIS_READ_TILE(vt + 192u), pbi, o3);
    o4 = intel_sub_group_f16_f16_matrix_mad_k16(VIS_READ_TILE(vt + 256u), pbi, o4);
    o5 = intel_sub_group_f16_f16_matrix_mad_k16(VIS_READ_TILE(vt + 320u), pbi, o5);
    o6 = intel_sub_group_f16_f16_matrix_mad_k16(VIS_READ_TILE(vt + 384u), pbi, o6);
    o7 = intel_sub_group_f16_f16_matrix_mad_k16(VIS_READ_TILE(vt + 448u), pbi, o7);
    o8 = intel_sub_group_f16_f16_matrix_mad_k16(VIS_READ_TILE(vt + 512u), pbi, o8);
    run_max = new_max;
  }

  const uint qi = tile * 8u + lane;
  if (qi >= q_count) return;
  const float inv = 1.0f / run_sum;
  __global half* o = out + (ulong)(f * frame + q_base + qi) * VIS_WIDTH + hd * VIS_HEAD_DIM;
  VIS_STORE8(o0, o + 0, inv);
  VIS_STORE8(o1, o + 8, inv);
  VIS_STORE8(o2, o + 16, inv);
  VIS_STORE8(o3, o + 24, inv);
  VIS_STORE8(o4, o + 32, inv);
  VIS_STORE8(o5, o + 40, inv);
  VIS_STORE8(o6, o + 48, inv);
  VIS_STORE8(o7, o + 56, inv);
  VIS_STORE8(o8, o + 64, inv);
}
