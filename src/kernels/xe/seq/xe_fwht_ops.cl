// Wave 2 Track W2-2: Dedicated zero-spill SG=8 128-GRF online FP32 FWHT kernels for
// topology-exact orthogonal rotations on Arrow Lake-P Arc Pro 140T (`arl-h`).
//
// Kernels:
//   1. `fwht256_signs_f32_kernel`  -- 256-pt FP32 FWHT + optional online Philox signs (1 KiB SLM)
//   2. `fwht512_f32_kernel`        -- 512-pt FP32 FWHT + optional online Philox signs (2 KiB SLM)
//   3. `fwht2048_f32_kernel`       -- 2048-pt FP32 FWHT + optional online Philox signs (8 KiB SLM)
//   4. `fwht4096_signs_f32_kernel` -- 4096-pt FP32 FWHT + optional online Philox signs (16 KiB SLM)
//
// All 4 kernels:
//   - SG=8 (`intel_reqd_sub_group_size(8)`), 128-GRF budget, zero private arrays (`private_size == 0`),
//     zero GRF spills (`igc-do-not-spill`), outermost-scope `__local` only (OpenCL C 3.0).
//   - Only 2 work-group barriers per transform (stages 0..2 and 3..5 via SG=8 shuffle_xor,
//     stages 6..8 and 9..11 in scalar registers).
//   - Support both out-of-place (`dst != src`, e.g. dual-output `x_norm_dev -> x_norm_rot_dev`)
//     and in-place (`dst == src`) execution safely.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#ifdef __OPENCL_C_VERSION__
#define FWHT_NOSPILL __attribute__((annotate("igc-do-not-spill")))
#else
#define FWHT_NOSPILL
#endif

// Exact 7-round Philox-2x32 mixer (bit-identical to `arcjet::philox2x32_hash` in rotation.h).
inline uint philox2x32_hash(uint seed_id, uint idx) {
  const uint kPhiloxM = 0xD256D193u;
  const uint kPhiloxW = 0x9E3779B9u;
  uint lo = idx;
  uint hi = seed_id ^ 0xA5A55A5Au;
  uint key = seed_id;
  for (int r = 0; r < 7; ++r) {
    const uint p_lo = kPhiloxM * lo;
    const uint p_hi = mul_hi(kPhiloxM, lo);
    lo = p_hi ^ key ^ hi;
    hi = p_lo;
    key += kPhiloxW;
  }
  return lo ^ hi;
}

inline float philox2x32_apply_sign(float x, uint seed_id, uint idx) {
  const uint sign_mask = (philox2x32_hash(seed_id, idx) & 1u) << 31;
  return as_float(as_uint(x) ^ sign_mask);
}

// 3-stage (8-point) unnormalized Sylvester FWHT across 8 lanes of an SG=8 subgroup.
inline float fwht8_sg8(float v, uint lane) {
  float p = intel_sub_group_shuffle_xor(v, 1u);
  v = ((lane & 1u) == 0u) ? (v + p) : (p - v);
  p = intel_sub_group_shuffle_xor(v, 2u);
  v = ((lane & 2u) == 0u) ? (v + p) : (p - v);
  p = intel_sub_group_shuffle_xor(v, 4u);
  v = ((lane & 4u) == 0u) ? (v + p) : (p - v);
  return v;
}

// 3-stage (8-point) unnormalized Sylvester FWHT on 8 scalar registers (zero private memory).
#define FWHT8_IN_REGS(a0, a1, a2, a3, a4, a5, a6, a7) \
  do {                                                \
    float _t0 = (a0) + (a1); float _t1 = (a0) - (a1); \
    float _t2 = (a2) + (a3); float _t3 = (a2) - (a3); \
    float _t4 = (a4) + (a5); float _t5 = (a4) - (a5); \
    float _t6 = (a6) + (a7); float _t7 = (a6) - (a7); \
    float _u0 = _t0 + _t2;   float _u2 = _t0 - _t2;   \
    float _u1 = _t1 + _t3;   float _u3 = _t1 - _t3;   \
    float _u4 = _t4 + _t6;   float _u6 = _t4 - _t6;   \
    float _u5 = _t5 + _t7;   float _u7 = _t5 - _t7;   \
    (a0) = _u0 + _u4;        (a4) = _u0 - _u4;        \
    (a1) = _u1 + _u5;        (a5) = _u1 - _u5;        \
    (a2) = _u2 + _u6;        (a6) = _u2 - _u6;        \
    (a3) = _u3 + _u7;        (a7) = _u3 - _u7;        \
  } while (0)

// ============================================================================
// 1. 256-point orthonormal FP32 FWHT + optional online Philox signs
//    Grid: num_rows WGs, local size = 64 (8 SIMD8 subgroups), SLM = 1 KiB.
//    Stages: {0,1,2} (SG=8) -> SLM -> {3,4,5} (SG=8) + {6,7} (regs) -> SLM -> store.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
FWHT_NOSPILL
__kernel void fwht256_signs_f32_kernel(__global const float* src,
                                       __global float* dst,
                                       uint num_rows,
                                       uint seed_id,
                                       uint apply_signs) {
  __local float smem[256];

  const uint row = get_group_id(0);
  if (row >= num_rows) return;

  const uint lid = get_local_id(0);            // 0..63
  const uint sg = get_sub_group_id();          // 0..7
  const uint lane = get_sub_group_local_id();  // 0..7

  __global const float* src_row = src + (ulong)row * 256ul;
  __global float* dst_row = dst + (ulong)row * 256ul;

  // Pass 1: coalesced load + optional signs + stages 0..2 (bits 0..2 via SG=8 shuffle).
  float v0 = src_row[0u * 64u + lid];
  float v1 = src_row[1u * 64u + lid];
  float v2 = src_row[2u * 64u + lid];
  float v3 = src_row[3u * 64u + lid];
  if (apply_signs != 0u) {
    v0 = philox2x32_apply_sign(v0, seed_id, 0u * 64u + lid);
    v1 = philox2x32_apply_sign(v1, seed_id, 1u * 64u + lid);
    v2 = philox2x32_apply_sign(v2, seed_id, 2u * 64u + lid);
    v3 = philox2x32_apply_sign(v3, seed_id, 3u * 64u + lid);
  }
  smem[0u * 64u + lid] = fwht8_sg8(v0, lane);
  smem[1u * 64u + lid] = fwht8_sg8(v1, lane);
  smem[2u * 64u + lid] = fwht8_sg8(v2, lane);
  smem[3u * 64u + lid] = fwht8_sg8(v3, lane);
  barrier(CLK_LOCAL_MEM_FENCE);

  // Pass 2: transposed read (lane covers bits 3..5, sg covers bits 0..2), stages 3..5 + 6..7.
  const uint t_off = lane * 8u + sg;
  float r0 = fwht8_sg8(smem[0u * 64u + t_off], lane);
  float r1 = fwht8_sg8(smem[1u * 64u + t_off], lane);
  float r2 = fwht8_sg8(smem[2u * 64u + t_off], lane);
  float r3 = fwht8_sg8(smem[3u * 64u + t_off], lane);

  // Stages 6..7 (strides 64, 128) + orthonormal scale 1/sqrt(256) = 1/16 = 0.0625f.
  const float a0 = r0 + r1;
  const float a1 = r0 - r1;
  const float a2 = r2 + r3;
  const float a3 = r2 - r3;
  const float scale = 0.0625f;
  smem[0u * 64u + t_off] = (a0 + a2) * scale;
  smem[1u * 64u + t_off] = (a1 + a3) * scale;
  smem[2u * 64u + t_off] = (a0 - a2) * scale;
  smem[3u * 64u + t_off] = (a1 - a3) * scale;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Pass 3: coalesced contiguous store.
  dst_row[0u * 64u + lid] = smem[0u * 64u + lid];
  dst_row[1u * 64u + lid] = smem[1u * 64u + lid];
  dst_row[2u * 64u + lid] = smem[2u * 64u + lid];
  dst_row[3u * 64u + lid] = smem[3u * 64u + lid];
}

// ============================================================================
// 2. 512-point orthonormal FP32 FWHT (pure FP32, avoiding C5 FP16 overflow!)
//    Grid: num_rows WGs, local size = 64 (8 SIMD8 subgroups), SLM = 2 KiB.
//    Stages: {0,1,2} (SG=8) -> SLM -> {3,4,5} (SG=8) + {6,7,8} (regs) -> SLM -> store.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
FWHT_NOSPILL
__kernel void fwht512_f32_kernel(__global const float* src,
                                 __global float* dst,
                                 uint num_rows,
                                 uint seed_id,
                                 uint apply_signs) {
  __local float smem[512];

  const uint row = get_group_id(0);
  if (row >= num_rows) return;

  const uint lid = get_local_id(0);            // 0..63
  const uint sg = get_sub_group_id();          // 0..7
  const uint lane = get_sub_group_local_id();  // 0..7

  __global const float* src_row = src + (ulong)row * 512ul;
  __global float* dst_row = dst + (ulong)row * 512ul;

  // Pass 1: coalesced load + optional signs + stages 0..2 (bits 0..2 via SG=8 shuffle).
  for (uint k = 0u; k < 8u; ++k) {
    const uint idx = k * 64u + lid;
    float v = src_row[idx];
    if (apply_signs != 0u) {
      v = philox2x32_apply_sign(v, seed_id, idx);
    }
    smem[idx] = fwht8_sg8(v, lane);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Pass 2: transposed read (lane covers bits 3..5, k covers bits 6..8), stages 3..5 + 6..8.
  const uint t_off = lane * 8u + sg;
  float v0 = fwht8_sg8(smem[0u * 64u + t_off], lane);
  float v1 = fwht8_sg8(smem[1u * 64u + t_off], lane);
  float v2 = fwht8_sg8(smem[2u * 64u + t_off], lane);
  float v3 = fwht8_sg8(smem[3u * 64u + t_off], lane);
  float v4 = fwht8_sg8(smem[4u * 64u + t_off], lane);
  float v5 = fwht8_sg8(smem[5u * 64u + t_off], lane);
  float v6 = fwht8_sg8(smem[6u * 64u + t_off], lane);
  float v7 = fwht8_sg8(smem[7u * 64u + t_off], lane);

  FWHT8_IN_REGS(v0, v1, v2, v3, v4, v5, v6, v7);

  // Orthonormal scale 1/sqrt(512) = 1/(16*sqrt(2)).
  const float scale = 0.04419417382415922f;
  smem[0u * 64u + t_off] = v0 * scale;
  smem[1u * 64u + t_off] = v1 * scale;
  smem[2u * 64u + t_off] = v2 * scale;
  smem[3u * 64u + t_off] = v3 * scale;
  smem[4u * 64u + t_off] = v4 * scale;
  smem[5u * 64u + t_off] = v5 * scale;
  smem[6u * 64u + t_off] = v6 * scale;
  smem[7u * 64u + t_off] = v7 * scale;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Pass 3: coalesced contiguous store.
  for (uint k = 0u; k < 8u; ++k) {
    const uint idx = k * 64u + lid;
    dst_row[idx] = smem[idx];
  }
}

// ============================================================================
// 2b. 512-point FP16-I/O orthonormal FWHT computed strictly in FP32 SLM
//     Used by batched MoE prefill (`P = T * top_k` rows in 1 launch!) on `moe_mid_buf` [P, 512].
//     Grid: num_rows WGs, local size = 64 (8 SIMD8 subgroups), SLM = 2 KiB FP32.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
FWHT_NOSPILL
__kernel void fwht512_f16_f32_kernel(__global const half* src,
                                     __global half* dst,
                                     uint num_rows,
                                     uint seed_id,
                                     uint apply_signs) {
  __local float smem[512];

  const uint row = get_group_id(0);
  if (row >= num_rows) return;

  const uint lid = get_local_id(0);            // 0..63
  const uint sg = get_sub_group_id();          // 0..7
  const uint lane = get_sub_group_local_id();  // 0..7

  __global const half* src_row = src + (ulong)row * 512ul;
  __global half* dst_row = dst + (ulong)row * 512ul;

  for (uint k = 0u; k < 8u; ++k) {
    const uint idx = k * 64u + lid;
    float v = (float)src_row[idx];
    if (apply_signs != 0u) {
      v = philox2x32_apply_sign(v, seed_id, idx);
    }
    smem[idx] = fwht8_sg8(v, lane);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint t_off = lane * 8u + sg;
  float v0 = fwht8_sg8(smem[0u * 64u + t_off], lane);
  float v1 = fwht8_sg8(smem[1u * 64u + t_off], lane);
  float v2 = fwht8_sg8(smem[2u * 64u + t_off], lane);
  float v3 = fwht8_sg8(smem[3u * 64u + t_off], lane);
  float v4 = fwht8_sg8(smem[4u * 64u + t_off], lane);
  float v5 = fwht8_sg8(smem[5u * 64u + t_off], lane);
  float v6 = fwht8_sg8(smem[6u * 64u + t_off], lane);
  float v7 = fwht8_sg8(smem[7u * 64u + t_off], lane);

  FWHT8_IN_REGS(v0, v1, v2, v3, v4, v5, v6, v7);

  const float scale = 0.04419417382415922f;
  smem[0u * 64u + t_off] = v0 * scale;
  smem[1u * 64u + t_off] = v1 * scale;
  smem[2u * 64u + t_off] = v2 * scale;
  smem[3u * 64u + t_off] = v3 * scale;
  smem[4u * 64u + t_off] = v4 * scale;
  smem[5u * 64u + t_off] = v5 * scale;
  smem[6u * 64u + t_off] = v6 * scale;
  smem[7u * 64u + t_off] = v7 * scale;
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint k = 0u; k < 8u; ++k) {
    const uint idx = k * 64u + lid;
    dst_row[idx] = (half)smem[idx];
  }
}

// ============================================================================
// 3. 2048-point orthonormal FP32 FWHT (sites (c1)/(c2) and dual-output (c3))
//    Grid: num_blocks WGs, local size = 256 (32 SIMD8 subgroups), SLM = 8 KiB.
//    Stages: {0,1,2} (SG=8) -> SLM -> {3,4,5} (SG=8) + {6,7,8} (regs) -> SLM -> {9,10} + store.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(256, 1, 1)))
FWHT_NOSPILL
__kernel void fwht2048_f32_kernel(__global const float* src,
                                  __global float* dst,
                                  uint num_blocks,
                                  uint seed_id,
                                  uint apply_signs) {
  __local float smem[2048];

  const uint blk = get_group_id(0);
  if (blk >= num_blocks) return;

  const uint lid = get_local_id(0);            // 0..255
  const uint sg = get_sub_group_id();          // 0..31
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint g_hi = sg >> 3;                   // 0..3 (bits 9..10)
  const uint g_lo = sg & 7u;                   // 0..7 (bits 0..2)

  __global const float* src_blk = src + (ulong)blk * 2048ul;
  __global float* dst_blk = dst + (ulong)blk * 2048ul;

  // Pass 1: coalesced load + optional signs + stages 0..2 (bits 0..2 via SG=8 shuffle).
  for (uint k = 0u; k < 8u; ++k) {
    const uint idx = k * 256u + lid;
    float v = src_blk[idx];
    if (apply_signs != 0u) {
      v = philox2x32_apply_sign(v, seed_id, idx);
    }
    smem[idx] = fwht8_sg8(v, lane);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Pass 2: bijective ownership (g_hi: bits 9..10, k: bits 6..8, lane: bits 3..5, g_lo: bits 0..2).
  const uint base = g_hi * 512u + lane * 8u + g_lo;
  float v0 = fwht8_sg8(smem[base + 0u * 64u], lane);
  float v1 = fwht8_sg8(smem[base + 1u * 64u], lane);
  float v2 = fwht8_sg8(smem[base + 2u * 64u], lane);
  float v3 = fwht8_sg8(smem[base + 3u * 64u], lane);
  float v4 = fwht8_sg8(smem[base + 4u * 64u], lane);
  float v5 = fwht8_sg8(smem[base + 5u * 64u], lane);
  float v6 = fwht8_sg8(smem[base + 6u * 64u], lane);
  float v7 = fwht8_sg8(smem[base + 7u * 64u], lane);

  FWHT8_IN_REGS(v0, v1, v2, v3, v4, v5, v6, v7);

  smem[base + 0u * 64u] = v0;
  smem[base + 1u * 64u] = v1;
  smem[base + 2u * 64u] = v2;
  smem[base + 3u * 64u] = v3;
  smem[base + 4u * 64u] = v4;
  smem[base + 5u * 64u] = v5;
  smem[base + 6u * 64u] = v6;
  smem[base + 7u * 64u] = v7;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Pass 3: stages 9..10 (bits 9..10, stride 512 & 1024) + scale 1/sqrt(2048) + coalesced store.
  const float scale = 0.02209708691207961f;
  for (uint b = 0u; b < 2u; ++b) {
    const uint off = b * 256u + lid;  // 0..511 (bits 0..8)
    const float a0 = smem[off + 0u];
    const float a1 = smem[off + 512u];
    const float a2 = smem[off + 1024u];
    const float a3 = smem[off + 1536u];
    const float t0 = a0 + a1;
    const float t1 = a0 - a1;
    const float t2 = a2 + a3;
    const float t3 = a2 - a3;
    dst_blk[off + 0u] = (t0 + t2) * scale;
    dst_blk[off + 512u] = (t1 + t3) * scale;
    dst_blk[off + 1024u] = (t0 - t2) * scale;
    dst_blk[off + 1536u] = (t1 - t3) * scale;
  }
}

// ============================================================================
// 4. 4096-point orthonormal FP32 FWHT + optional online Philox signs
//    Sites (a) ssm_out and (e) QSA o_proj: 16 KiB FP32 SLM, 1 WG per token!
//    Grid: num_rows WGs, local size = 256 (32 SIMD8 subgroups), SLM = 16 KiB.
//    Stages: {0,1,2} -> SLM -> {3,4,5} + {6,7,8} -> SLM -> {9,10,11} + store.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(256, 1, 1)))
FWHT_NOSPILL
__kernel void fwht4096_signs_f32_kernel(__global const float* src,
                                        __global float* dst,
                                        uint num_rows,
                                        uint seed_id,
                                        uint apply_signs) {
  __local float smem[4096];

  const uint row = get_group_id(0);
  if (row >= num_rows) return;

  const uint lid = get_local_id(0);            // 0..255
  const uint sg = get_sub_group_id();          // 0..31
  const uint lane = get_sub_group_local_id();  // 0..7
  const uint g_hi = sg >> 3;                   // 0..3 (bits 9..10)
  const uint g_lo = sg & 7u;                   // 0..7 (bits 0..2)

  __global const float* src_row = src + (ulong)row * 4096ul;
  __global float* dst_row = dst + (ulong)row * 4096ul;

  // Pass 1: coalesced load + optional signs + stages 0..2 (bits 0..2 via SG=8 shuffle).
  for (uint k = 0u; k < 16u; ++k) {
    const uint idx = k * 256u + lid;
    float v = src_row[idx];
    if (apply_signs != 0u) {
      v = philox2x32_apply_sign(v, seed_id, idx);
    }
    smem[idx] = fwht8_sg8(v, lane);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Pass 2: two 2048-halves (bit 11 = half_hi); stages 3..5 (SG=8) + 6..8 (in-register).
  for (uint half_hi = 0u; half_hi < 2u; ++half_hi) {
    const uint base = (half_hi * 4u + g_hi) * 512u + lane * 8u + g_lo;
    float v0 = fwht8_sg8(smem[base + 0u * 64u], lane);
    float v1 = fwht8_sg8(smem[base + 1u * 64u], lane);
    float v2 = fwht8_sg8(smem[base + 2u * 64u], lane);
    float v3 = fwht8_sg8(smem[base + 3u * 64u], lane);
    float v4 = fwht8_sg8(smem[base + 4u * 64u], lane);
    float v5 = fwht8_sg8(smem[base + 5u * 64u], lane);
    float v6 = fwht8_sg8(smem[base + 6u * 64u], lane);
    float v7 = fwht8_sg8(smem[base + 7u * 64u], lane);

    FWHT8_IN_REGS(v0, v1, v2, v3, v4, v5, v6, v7);

    smem[base + 0u * 64u] = v0;
    smem[base + 1u * 64u] = v1;
    smem[base + 2u * 64u] = v2;
    smem[base + 3u * 64u] = v3;
    smem[base + 4u * 64u] = v4;
    smem[base + 5u * 64u] = v5;
    smem[base + 6u * 64u] = v6;
    smem[base + 7u * 64u] = v7;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Pass 3: stages 9..11 (bits 9..11, stride 512/1024/2048) + scale 1/64 = 0.015625f + store.
  const float scale = 0.015625f;
  for (uint b = 0u; b < 2u; ++b) {
    const uint off = b * 256u + lid;  // 0..511 (bits 0..8)
    float v0 = smem[off + 0u * 512u];
    float v1 = smem[off + 1u * 512u];
    float v2 = smem[off + 2u * 512u];
    float v3 = smem[off + 3u * 512u];
    float v4 = smem[off + 4u * 512u];
    float v5 = smem[off + 5u * 512u];
    float v6 = smem[off + 6u * 512u];
    float v7 = smem[off + 7u * 512u];

    FWHT8_IN_REGS(v0, v1, v2, v3, v4, v5, v6, v7);

    dst_row[off + 0u * 512u] = v0 * scale;
    dst_row[off + 1u * 512u] = v1 * scale;
    dst_row[off + 2u * 512u] = v2 * scale;
    dst_row[off + 3u * 512u] = v3 * scale;
    dst_row[off + 4u * 512u] = v4 * scale;
    dst_row[off + 5u * 512u] = v5 * scale;
    dst_row[off + 6u * 512u] = v6 * scale;
    dst_row[off + 7u * 512u] = v7 * scale;
  }
}

#undef FWHT8_IN_REGS
