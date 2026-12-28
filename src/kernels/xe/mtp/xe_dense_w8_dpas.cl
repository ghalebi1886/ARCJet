// v2.0 S3: SG=8 INT8 `dpas.8x{4,8}x32` kernels for dense W8_XE(g32) / Q8_0_XE projections
// and fused Hyper-Connection (hc_down / hc_up) at M >= 2.
//
// Zero-scratch, single-launch design:
//   - Activations are quantized on-the-fly per 32-element K-block into exact 16-bit signed
//     fixed point: x = q * (256 * hi + lo) with hi, lo in [-128, 127], q = max|x| / 32512.
//     Zero global activation scratch, zero concurrent-launch races under auto_barrier=false.
//   - Native W8_XE(g32) Plane 1 VNNI4 int8 bytes match `intel_sub_group_i8_i8_matrix_mad_k32`
//     directly with zero bit-unpacking.
//   - Outermost-scope `__local` only (OpenCL 3.0), double-buffered SLM (`cbuf = iter & 1u`),
//     zero local C arrays (`private_size == 0`), and `opencl_unroll_hint(1)` on all K-loops
//     for 0 GRF spills on `arl-h`.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define DW_QMAX 32512.0f
#define DW_INV_QMAX (1.0f / 32512.0f)
#define DW_ABS_INF 0x7F800000u
#define DW_TINY 1.0e-30f
#define DW_MAD intel_sub_group_i8_i8_matrix_mad_k32

#define DW_LOAD_F4_SAFE(PTR, K_OFF, K_DIM, OUT_F4)                                               \
  do {                                                                                           \
    const uint _ko = (K_OFF);                                                                    \
    if (_ko + 4u <= (K_DIM)) {                                                                   \
      (OUT_F4) = vload4(0u, (PTR) + _ko);                                                        \
    } else {                                                                                     \
      (OUT_F4) = (float4)((_ko < (K_DIM)) ? (PTR)[_ko] : 0.0f,                                   \
                          (_ko + 1u < (K_DIM)) ? (PTR)[_ko + 1u] : 0.0f,                         \
                          (_ko + 2u < (K_DIM)) ? (PTR)[_ko + 2u] : 0.0f,                         \
                          (_ko + 3u < (K_DIM)) ? (PTR)[_ko + 3u] : 0.0f);                        \
    }                                                                                            \
  } while (0)

#define DW_SPLIT_I16(A16, HI_B, LO_B)                                                            \
  const int _lo_##HI_B = ((A16) & 255) - (((A16) & 128) << 1);                                   \
  const uchar LO_B = (uchar)_lo_##HI_B;                                                          \
  const uchar HI_B = (uchar)(((A16) - _lo_##HI_B) >> 8)

// Subgroup-uniform quantization of 32 FP32 activations (row ROW_IDX, block KB) across 8 lanes:
// lane `l` holds k = KB*32 + 4*l .. +3, producing exact 16-bit (HI_OUT, LO_OUT) in dpas layout.
#define DW_QUANT_BLK32(A_PTR, ROW_IDX, M_LIM, KB, K_DIM, LANE, HI_OUT, LO_OUT, Q_OUT)            \
  do {                                                                                           \
    if ((ROW_IDX) < (M_LIM)) {                                                                   \
      __global const float* _rp = (A_PTR) + (ulong)(ROW_IDX) * (ulong)(K_DIM);                   \
      float4 _v;                                                                                 \
      DW_LOAD_F4_SAFE(_rp, ((KB) << 5) + ((LANE) << 2), (K_DIM), _v);                            \
      const uint4 _ab = as_uint4(_v) & (uint4)(0x7FFFFFFFu);                                     \
      const uint _mb = sub_group_reduce_max(max(max(_ab.x, _ab.y), max(_ab.z, _ab.w)));          \
      const float _mx = fmax(as_float(_mb), DW_TINY);                                            \
      const int4 _a16 = (_mb == 0u || _mb >= DW_ABS_INF)                                         \
                            ? (int4)(0)                                                          \
                            : convert_int4_rte(_v * (DW_QMAX / _mx));                            \
      DW_SPLIT_I16(_a16.s0, _h0, _l0);                                                           \
      DW_SPLIT_I16(_a16.s1, _h1, _l1);                                                           \
      DW_SPLIT_I16(_a16.s2, _h2, _l2);                                                           \
      DW_SPLIT_I16(_a16.s3, _h3, _l3);                                                           \
      (HI_OUT) = as_int((uchar4)(_h0, _h1, _h2, _h3));                                           \
      (LO_OUT) = as_int((uchar4)(_l0, _l1, _l2, _l3));                                           \
      (Q_OUT) = (_mb >= DW_ABS_INF) ? NAN : ((_mb == 0u) ? 0.0f : (_mx * DW_INV_QMAX));          \
    } else {                                                                                     \
      (HI_OUT) = 0;                                                                              \
      (LO_OUT) = 0;                                                                              \
      (Q_OUT) = 0.0f;                                                                            \
    }                                                                                            \
  } while (0)

#define DW_QUANT_REG_ONE(A_PTR, ROW_IDX, M_LIM, KB, K_DIM, LANE, HI_FIELD, LO_FIELD, Q_PACK,     \
                         SLOT_U)                                                                 \
  do {                                                                                           \
    float _qr;                                                                                   \
    DW_QUANT_BLK32((A_PTR), (ROW_IDX), (M_LIM), (KB), (K_DIM), (LANE), (HI_FIELD), (LO_FIELD),   \
                   _qr);                                                                         \
    if ((LANE) == (SLOT_U)) (Q_PACK) = _qr;                                                      \
  } while (0)

#define DW_MAD4_ACC(A_HI, A_LO, W8, SC, Q0, Q1, Q2, Q3, Y4)                                      \
  do {                                                                                           \
    int4 _c = DW_MAD((A_HI), (W8), (int4)(0));                                                   \
    _c = DW_MAD((A_LO), (W8), _c * 256);                                                         \
    (Y4).x = fma((Q0), (float)_c.s0 * (SC), (Y4).x);                                             \
    (Y4).y = fma((Q1), (float)_c.s1 * (SC), (Y4).y);                                             \
    (Y4).z = fma((Q2), (float)_c.s2 * (SC), (Y4).z);                                             \
    (Y4).w = fma((Q3), (float)_c.s3 * (SC), (Y4).w);                                             \
  } while (0)

#define DW_MAD8_ACC(A_HI, A_LO, W8, SC, Q0, Q1, Q2, Q3, Q4, Q5, Q6, Q7, Y8)                      \
  do {                                                                                           \
    int8 _c = DW_MAD((A_HI), (W8), (int8)(0));                                                   \
    _c = DW_MAD((A_LO), (W8), _c * 256);                                                         \
    (Y8).s0 = fma((Q0), (float)_c.s0 * (SC), (Y8).s0);                                           \
    (Y8).s1 = fma((Q1), (float)_c.s1 * (SC), (Y8).s1);                                           \
    (Y8).s2 = fma((Q2), (float)_c.s2 * (SC), (Y8).s2);                                           \
    (Y8).s3 = fma((Q3), (float)_c.s3 * (SC), (Y8).s3);                                           \
    (Y8).s4 = fma((Q4), (float)_c.s4 * (SC), (Y8).s4);                                           \
    (Y8).s5 = fma((Q5), (float)_c.s5 * (SC), (Y8).s5);                                           \
    (Y8).s6 = fma((Q6), (float)_c.s6 * (SC), (Y8).s6);                                           \
    (Y8).s7 = fma((Q7), (float)_c.s7 * (SC), (Y8).s7);                                           \
  } while (0)

#define DW_STORE_BETA(C_PTR, IDX, VAL, BETA)                                                     \
  do {                                                                                           \
    if ((BETA) != 0.0f) {                                                                        \
      (C_PTR)[(IDX)] = fma((BETA), (C_PTR)[(IDX)], (VAL));                                       \
    } else {                                                                                     \
      (C_PTR)[(IDX)] = (VAL);                                                                    \
    }                                                                                            \
  } while (0)

#define DW_KPAR8_BODY_M4(W_PTR, A_PTR, M_LIM, NB_CNT, NB, K_DIM, KS, LANE, Y4)                   \
  do {                                                                                           \
    if ((NB) < (NB_CNT)) {                                                                       \
      const uint _kb32 = ((K_DIM) + 31u) >> 5;                                                   \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 256ul;                            \
      __global const uint* _p1 =                                                                 \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 64ul;                   \
      __global const ushort* _p2 =                                                               \
          (__global const ushort*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_kb32) * 8ul;    \
      __attribute__((opencl_unroll_hint(1)))                                                     \
      for (uint _kb = (KS); _kb < _kb32; _kb += 8u) {                                            \
        const int8 _w = as_int8(intel_sub_group_block_read8(_p1 + (ulong)_kb * 64ul));           \
        const float _sc = (float)as_half(_p2[(ulong)_kb * 8ul + (LANE)]);                        \
        int4 _ahi = (int4)(0), _alo = (int4)(0);                                                 \
        float _qp = 0.0f;                                                                        \
        DW_QUANT_REG_ONE((A_PTR), 0u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s0, _alo.s0, _qp, 0u); \
        DW_QUANT_REG_ONE((A_PTR), 1u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s1, _alo.s1, _qp, 1u); \
        DW_QUANT_REG_ONE((A_PTR), 2u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s2, _alo.s2, _qp, 2u); \
        DW_QUANT_REG_ONE((A_PTR), 3u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s3, _alo.s3, _qp, 3u); \
        DW_MAD4_ACC(_ahi, _alo, _w, _sc, sub_group_broadcast(_qp, 0u),                           \
                    sub_group_broadcast(_qp, 1u), sub_group_broadcast(_qp, 2u),                  \
                    sub_group_broadcast(_qp, 3u), (Y4));                                         \
      }                                                                                          \
    }                                                                                            \
  } while (0)

#define DW_KPAR8_BODY_M8(W_PTR, A_PTR, M_LIM, NB_CNT, NB, K_DIM, KS, LANE, Y8)                   \
  do {                                                                                           \
    if ((NB) < (NB_CNT)) {                                                                       \
      const uint _kb32 = ((K_DIM) + 31u) >> 5;                                                   \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 256ul;                            \
      __global const uint* _p1 =                                                                 \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 64ul;                   \
      __global const ushort* _p2 =                                                               \
          (__global const ushort*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_kb32) * 8ul;    \
      __attribute__((opencl_unroll_hint(1)))                                                     \
      for (uint _kb = (KS); _kb < _kb32; _kb += 8u) {                                            \
        const int8 _w = as_int8(intel_sub_group_block_read8(_p1 + (ulong)_kb * 64ul));           \
        const float _sc = (float)as_half(_p2[(ulong)_kb * 8ul + (LANE)]);                        \
        int8 _ahi = (int8)(0), _alo = (int8)(0);                                                 \
        float _qp = 0.0f;                                                                        \
        DW_QUANT_REG_ONE((A_PTR), 0u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s0, _alo.s0, _qp, 0u); \
        DW_QUANT_REG_ONE((A_PTR), 1u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s1, _alo.s1, _qp, 1u); \
        DW_QUANT_REG_ONE((A_PTR), 2u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s2, _alo.s2, _qp, 2u); \
        DW_QUANT_REG_ONE((A_PTR), 3u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s3, _alo.s3, _qp, 3u); \
        DW_QUANT_REG_ONE((A_PTR), 4u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s4, _alo.s4, _qp, 4u); \
        DW_QUANT_REG_ONE((A_PTR), 5u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s5, _alo.s5, _qp, 5u); \
        DW_QUANT_REG_ONE((A_PTR), 6u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s6, _alo.s6, _qp, 6u); \
        DW_QUANT_REG_ONE((A_PTR), 7u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s7, _alo.s7, _qp, 7u); \
        DW_MAD8_ACC(_ahi, _alo, _w, _sc, sub_group_broadcast(_qp, 0u),                           \
                    sub_group_broadcast(_qp, 1u), sub_group_broadcast(_qp, 2u),                  \
                    sub_group_broadcast(_qp, 3u), sub_group_broadcast(_qp, 4u),                  \
                    sub_group_broadcast(_qp, 5u), sub_group_broadcast(_qp, 6u),                  \
                    sub_group_broadcast(_qp, 7u), (Y8));                                         \
      }                                                                                          \
    }                                                                                            \
  } while (0)

#define DW_KPAR8_BODY_M16(W_PTR, A_PTR, M0, M_LIM, CNT, NB_CNT, NB, K_DIM, KS, LANE, Y0, Y1)     \
  do {                                                                                           \
    if ((NB) < (NB_CNT)) {                                                                       \
      const uint _kb32 = ((K_DIM) + 31u) >> 5;                                                   \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 256ul;                            \
      __global const uint* _p1 =                                                                 \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 64ul;                   \
      __global const ushort* _p2 =                                                               \
          (__global const ushort*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_kb32) * 8ul;    \
      __attribute__((opencl_unroll_hint(1)))                                                     \
      for (uint _kb = (KS); _kb < _kb32; _kb += 8u) {                                            \
        const int8 _w = as_int8(intel_sub_group_block_read8(_p1 + (ulong)_kb * 64ul));           \
        const float _sc = (float)as_half(_p2[(ulong)_kb * 8ul + (LANE)]);                        \
        {                                                                                        \
          int8 _ahi = (int8)(0), _alo = (int8)(0);                                               \
          float _qp = 0.0f;                                                                      \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 0u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s0, _alo.s0,  \
                           _qp, 0u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 1u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s1, _alo.s1,  \
                           _qp, 1u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 2u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s2, _alo.s2,  \
                           _qp, 2u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 3u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s3, _alo.s3,  \
                           _qp, 3u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 4u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s4, _alo.s4,  \
                           _qp, 4u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 5u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s5, _alo.s5,  \
                           _qp, 5u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 6u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s6, _alo.s6,  \
                           _qp, 6u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 7u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s7, _alo.s7,  \
                           _qp, 7u);                                                             \
          DW_MAD8_ACC(_ahi, _alo, _w, _sc, sub_group_broadcast(_qp, 0u),                         \
                      sub_group_broadcast(_qp, 1u), sub_group_broadcast(_qp, 2u),                \
                      sub_group_broadcast(_qp, 3u), sub_group_broadcast(_qp, 4u),                \
                      sub_group_broadcast(_qp, 5u), sub_group_broadcast(_qp, 6u),                \
                      sub_group_broadcast(_qp, 7u), (Y0));                                       \
        }                                                                                        \
        if ((CNT) > 8u) {                                                                        \
          int8 _ahi = (int8)(0), _alo = (int8)(0);                                               \
          float _qp = 0.0f;                                                                      \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 8u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s0, _alo.s0,  \
                           _qp, 0u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 9u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s1, _alo.s1,  \
                           _qp, 1u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 10u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s2, _alo.s2, \
                           _qp, 2u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 11u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s3, _alo.s3, \
                           _qp, 3u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 12u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s4, _alo.s4, \
                           _qp, 4u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 13u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s5, _alo.s5, \
                           _qp, 5u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 14u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s6, _alo.s6, \
                           _qp, 6u);                                                             \
          DW_QUANT_REG_ONE((A_PTR), (M0) + 15u, (M_LIM), _kb, (K_DIM), (LANE), _ahi.s7, _alo.s7, \
                           _qp, 7u);                                                             \
          DW_MAD8_ACC(_ahi, _alo, _w, _sc, sub_group_broadcast(_qp, 0u),                         \
                      sub_group_broadcast(_qp, 1u), sub_group_broadcast(_qp, 2u),                \
                      sub_group_broadcast(_qp, 3u), sub_group_broadcast(_qp, 4u),                \
                      sub_group_broadcast(_qp, 5u), sub_group_broadcast(_qp, 6u),                \
                      sub_group_broadcast(_qp, 7u), (Y1));                                       \
        }                                                                                        \
      }                                                                                          \
    }                                                                                            \
  } while (0)

#define DW_FP16_DOT_ROW(X_PTR, ROW_IDX, M_LIM, KBASE, K_DIM, WF0, WF1, WF2, WF3, ACC)            \
  do {                                                                                           \
    if ((ROW_IDX) < (M_LIM)) {                                                                   \
      __global const float* _xp = (X_PTR) + (ulong)(ROW_IDX) * (ulong)(K_DIM);                   \
      float4 _x0, _x1, _x2, _x3;                                                                 \
      DW_LOAD_F4_SAFE(_xp, (KBASE) + 0u, (K_DIM), _x0);                                          \
      DW_LOAD_F4_SAFE(_xp, (KBASE) + 4u, (K_DIM), _x1);                                          \
      DW_LOAD_F4_SAFE(_xp, (KBASE) + 8u, (K_DIM), _x2);                                          \
      DW_LOAD_F4_SAFE(_xp, (KBASE) + 12u, (K_DIM), _x3);                                         \
      (ACC) += dot((WF0), _x0) + dot((WF1), _x1) + dot((WF2), _x2) + dot((WF3), _x3);            \
    }                                                                                            \
  } while (0)

#define DW_FP16_UNPACK4(WU, WF0, WF1, WF2, WF3)                                                  \
  const float2 _ha0 = convert_float2(as_half2((WU).s0));                                         \
  const float2 _hb0 = convert_float2(as_half2((WU).s1));                                         \
  const float4 WF0 = (float4)(_ha0.x, _ha0.y, _hb0.x, _hb0.y);                                   \
  const float2 _ha1 = convert_float2(as_half2((WU).s2));                                         \
  const float2 _hb1 = convert_float2(as_half2((WU).s3));                                         \
  const float4 WF1 = (float4)(_ha1.x, _ha1.y, _hb1.x, _hb1.y);                                   \
  const float2 _ha2 = convert_float2(as_half2((WU).s4));                                         \
  const float2 _hb2 = convert_float2(as_half2((WU).s5));                                         \
  const float4 WF2 = (float4)(_ha2.x, _ha2.y, _hb2.x, _hb2.y);                                   \
  const float2 _ha3 = convert_float2(as_half2((WU).s6));                                         \
  const float2 _hb3 = convert_float2(as_half2((WU).s7));                                         \
  const float4 WF3 = (float4)(_ha3.x, _ha3.y, _hb3.x, _hb3.y)

// ============================================================================
// Family 1: Cooperative-SLM Dense W8_XE(g32) DPAS (k_par = 1, local_x = 128)
//   16 SGs/WG = 16 output row-blocks (128 output rows per WG).
//   Double-buffered SLM (cbuf = iter & 1u) -> 1 barrier per K-step.
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void dense_w8_dpas_coop_m4(__global const uchar* restrict W,
                                    __global const float* restrict A,
                                    __global float* restrict C, uint M, uint N, uint K,
                                    float beta) {
  __local uint slm_hi[2][64];
  __local uint slm_lo[2][64];
  __local float slm_q[2][8];

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = get_group_id(0) * 16u + sg;
  const bool valid_nb = (nb < nb_cnt);
  const uint kb32 = (K + 31u) >> 5;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;
  __global const uint* p1 =
      (__global const uint*)W + (valid_nb ? ((ulong)nb * (ulong)kb32) * 64ul : 0ul);
  __global const ushort* p2 =
      (__global const ushort*)(W + p1_bytes) + (valid_nb ? ((ulong)nb * (ulong)kb32) * 8ul : 0ul);

  float4 y = (float4)(0.0f);
  const uint n_iters = (kb32 + 1u) >> 1;
  __attribute__((opencl_unroll_hint(1)))
  for (uint iter = 0u; iter < n_iters; ++iter) {
    const uint cbuf = iter & 1u;
    const uint kb0 = iter << 1;
    const bool has_b1 = (kb0 + 1u < kb32);

    if (sg < 8u) {
      const uint b = sg >> 2;
      const uint r = sg & 3u;
      const uint kb = kb0 + b;
      if (kb < kb32) {
        int wh = 0, wl = 0;
        float q = 0.0f;
        DW_QUANT_BLK32(A, r, M, kb, K, lane, wh, wl, q);
        slm_hi[cbuf][b * 32u + r * 8u + lane] = as_uint(wh);
        slm_lo[cbuf][b * 32u + r * 8u + lane] = as_uint(wl);
        if (lane == 0u) slm_q[cbuf][b * 4u + r] = q;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid_nb) {
      if (has_b1) {
        const ushort2 s2 = intel_sub_group_block_read_us2(p2 + (ulong)kb0 * 8ul);
        const float2 sc = convert_float2(as_half2(s2));
        {
          const int8 w0 = as_int8(intel_sub_group_block_read8(p1 + (ulong)kb0 * 64ul));
          const int4 ah0 = as_int4(intel_sub_group_block_read4((__local const uint*)slm_hi[cbuf]));
          const int4 al0 = as_int4(intel_sub_group_block_read4((__local const uint*)slm_lo[cbuf]));
          DW_MAD4_ACC(ah0, al0, w0, sc.x, slm_q[cbuf][0], slm_q[cbuf][1], slm_q[cbuf][2],
                      slm_q[cbuf][3], y);
        }
        {
          const int8 w1 = as_int8(intel_sub_group_block_read8(p1 + (ulong)(kb0 + 1u) * 64ul));
          const int4 ah1 =
              as_int4(intel_sub_group_block_read4((__local const uint*)(slm_hi[cbuf] + 32u)));
          const int4 al1 =
              as_int4(intel_sub_group_block_read4((__local const uint*)(slm_lo[cbuf] + 32u)));
          DW_MAD4_ACC(ah1, al1, w1, sc.y, slm_q[cbuf][4], slm_q[cbuf][5], slm_q[cbuf][6],
                      slm_q[cbuf][7], y);
        }
      } else {
        const float sc0 = (float)as_half(p2[(ulong)kb0 * 8ul + lane]);
        const int8 w0 = as_int8(intel_sub_group_block_read8(p1 + (ulong)kb0 * 64ul));
        const int4 ah0 = as_int4(intel_sub_group_block_read4((__local const uint*)slm_hi[cbuf]));
        const int4 al0 = as_int4(intel_sub_group_block_read4((__local const uint*)slm_lo[cbuf]));
        DW_MAD4_ACC(ah0, al0, w0, sc0, slm_q[cbuf][0], slm_q[cbuf][1], slm_q[cbuf][2],
                    slm_q[cbuf][3], y);
      }
    }
  }

  const uint out_row = nb * 8u + lane;
  if (valid_nb && out_row < N) {
    if (M > 0u) DW_STORE_BETA(C, 0ul * (ulong)N + (ulong)out_row, y.x, beta);
    if (M > 1u) DW_STORE_BETA(C, 1ul * (ulong)N + (ulong)out_row, y.y, beta);
    if (M > 2u) DW_STORE_BETA(C, 2ul * (ulong)N + (ulong)out_row, y.z, beta);
    if (M > 3u) DW_STORE_BETA(C, 3ul * (ulong)N + (ulong)out_row, y.w, beta);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void dense_w8_dpas_coop_m8(__global const uchar* restrict W,
                                    __global const float* restrict A,
                                    __global float* restrict C, uint M, uint N, uint K,
                                    float beta) {
  __local uint slm_hi[2][128];
  __local uint slm_lo[2][128];
  __local float slm_q[2][16];

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = get_group_id(0) * 16u + sg;
  const bool valid_nb = (nb < nb_cnt);
  const uint kb32 = (K + 31u) >> 5;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;
  __global const uint* p1 =
      (__global const uint*)W + (valid_nb ? ((ulong)nb * (ulong)kb32) * 64ul : 0ul);
  __global const ushort* p2 =
      (__global const ushort*)(W + p1_bytes) + (valid_nb ? ((ulong)nb * (ulong)kb32) * 8ul : 0ul);

  float8 y = (float8)(0.0f);
  const uint n_iters = (kb32 + 1u) >> 1;
  __attribute__((opencl_unroll_hint(1)))
  for (uint iter = 0u; iter < n_iters; ++iter) {
    const uint cbuf = iter & 1u;
    const uint kb0 = iter << 1;
    const bool has_b1 = (kb0 + 1u < kb32);

    const uint b = sg >> 3;
    const uint r = sg & 7u;
    const uint kb = kb0 + b;
    if (kb < kb32) {
      int wh = 0, wl = 0;
      float q = 0.0f;
      DW_QUANT_BLK32(A, r, M, kb, K, lane, wh, wl, q);
      slm_hi[cbuf][b * 64u + r * 8u + lane] = as_uint(wh);
      slm_lo[cbuf][b * 64u + r * 8u + lane] = as_uint(wl);
      if (lane == 0u) slm_q[cbuf][b * 8u + r] = q;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid_nb) {
      if (has_b1) {
        const ushort2 s2 = intel_sub_group_block_read_us2(p2 + (ulong)kb0 * 8ul);
        const float2 sc = convert_float2(as_half2(s2));
        {
          const int8 w0 = as_int8(intel_sub_group_block_read8(p1 + (ulong)kb0 * 64ul));
          const int8 ah0 = as_int8(intel_sub_group_block_read8((__local const uint*)slm_hi[cbuf]));
          const int8 al0 = as_int8(intel_sub_group_block_read8((__local const uint*)slm_lo[cbuf]));
          DW_MAD8_ACC(ah0, al0, w0, sc.x, slm_q[cbuf][0], slm_q[cbuf][1], slm_q[cbuf][2],
                      slm_q[cbuf][3], slm_q[cbuf][4], slm_q[cbuf][5], slm_q[cbuf][6],
                      slm_q[cbuf][7], y);
        }
        {
          const int8 w1 = as_int8(intel_sub_group_block_read8(p1 + (ulong)(kb0 + 1u) * 64ul));
          const int8 ah1 =
              as_int8(intel_sub_group_block_read8((__local const uint*)(slm_hi[cbuf] + 64u)));
          const int8 al1 =
              as_int8(intel_sub_group_block_read8((__local const uint*)(slm_lo[cbuf] + 64u)));
          DW_MAD8_ACC(ah1, al1, w1, sc.y, slm_q[cbuf][8], slm_q[cbuf][9], slm_q[cbuf][10],
                      slm_q[cbuf][11], slm_q[cbuf][12], slm_q[cbuf][13], slm_q[cbuf][14],
                      slm_q[cbuf][15], y);
        }
      } else {
        const float sc0 = (float)as_half(p2[(ulong)kb0 * 8ul + lane]);
        const int8 w0 = as_int8(intel_sub_group_block_read8(p1 + (ulong)kb0 * 64ul));
        const int8 ah0 = as_int8(intel_sub_group_block_read8((__local const uint*)slm_hi[cbuf]));
        const int8 al0 = as_int8(intel_sub_group_block_read8((__local const uint*)slm_lo[cbuf]));
        DW_MAD8_ACC(ah0, al0, w0, sc0, slm_q[cbuf][0], slm_q[cbuf][1], slm_q[cbuf][2],
                    slm_q[cbuf][3], slm_q[cbuf][4], slm_q[cbuf][5], slm_q[cbuf][6], slm_q[cbuf][7],
                    y);
      }
    }
  }

  const uint out_row = nb * 8u + lane;
  if (valid_nb && out_row < N) {
    if (M > 0u) DW_STORE_BETA(C, 0ul * (ulong)N + (ulong)out_row, y.s0, beta);
    if (M > 1u) DW_STORE_BETA(C, 1ul * (ulong)N + (ulong)out_row, y.s1, beta);
    if (M > 2u) DW_STORE_BETA(C, 2ul * (ulong)N + (ulong)out_row, y.s2, beta);
    if (M > 3u) DW_STORE_BETA(C, 3ul * (ulong)N + (ulong)out_row, y.s3, beta);
    if (M > 4u) DW_STORE_BETA(C, 4ul * (ulong)N + (ulong)out_row, y.s4, beta);
    if (M > 5u) DW_STORE_BETA(C, 5ul * (ulong)N + (ulong)out_row, y.s5, beta);
    if (M > 6u) DW_STORE_BETA(C, 6ul * (ulong)N + (ulong)out_row, y.s6, beta);
    if (M > 7u) DW_STORE_BETA(C, 7ul * (ulong)N + (ulong)out_row, y.s7, beta);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void dense_w8_dpas_coop_m16(__global const uchar* restrict W,
                                     __global const float* restrict A,
                                     __global float* restrict C, uint M, uint N, uint K,
                                     float beta) {
  __local uint slm_hi[2][128];
  __local uint slm_lo[2][128];
  __local float slm_q[2][16];

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint m0 = get_group_id(1) * 16u;
  if (m0 >= M) return;
  const uint cnt = min(16u, M - m0);
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = get_group_id(0) * 16u + sg;
  const bool valid_nb = (nb < nb_cnt);
  const uint kb32 = (K + 31u) >> 5;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;
  __global const uint* p1 =
      (__global const uint*)W + (valid_nb ? ((ulong)nb * (ulong)kb32) * 64ul : 0ul);
  __global const ushort* p2 =
      (__global const ushort*)(W + p1_bytes) + (valid_nb ? ((ulong)nb * (ulong)kb32) * 8ul : 0ul);

  float8 y0 = (float8)(0.0f);
  float8 y1 = (float8)(0.0f);
  __attribute__((opencl_unroll_hint(1)))
  for (uint kb = 0u; kb < kb32; ++kb) {
    const uint cbuf = kb & 1u;
    {
      int wh = 0, wl = 0;
      float q = 0.0f;
      DW_QUANT_BLK32(A, m0 + sg, M, kb, K, lane, wh, wl, q);
      slm_hi[cbuf][sg * 8u + lane] = as_uint(wh);
      slm_lo[cbuf][sg * 8u + lane] = as_uint(wl);
      if (lane == 0u) slm_q[cbuf][sg] = q;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid_nb) {
      const int8 w = as_int8(intel_sub_group_block_read8(p1 + (ulong)kb * 64ul));
      const float sc = (float)as_half(p2[(ulong)kb * 8ul + lane]);
      {
        const int8 ah = as_int8(intel_sub_group_block_read8((__local const uint*)slm_hi[cbuf]));
        const int8 al = as_int8(intel_sub_group_block_read8((__local const uint*)slm_lo[cbuf]));
        DW_MAD8_ACC(ah, al, w, sc, slm_q[cbuf][0], slm_q[cbuf][1], slm_q[cbuf][2], slm_q[cbuf][3],
                    slm_q[cbuf][4], slm_q[cbuf][5], slm_q[cbuf][6], slm_q[cbuf][7], y0);
      }
      if (cnt > 8u) {
        const int8 ah =
            as_int8(intel_sub_group_block_read8((__local const uint*)(slm_hi[cbuf] + 64u)));
        const int8 al =
            as_int8(intel_sub_group_block_read8((__local const uint*)(slm_lo[cbuf] + 64u)));
        DW_MAD8_ACC(ah, al, w, sc, slm_q[cbuf][8], slm_q[cbuf][9], slm_q[cbuf][10],
                    slm_q[cbuf][11], slm_q[cbuf][12], slm_q[cbuf][13], slm_q[cbuf][14],
                    slm_q[cbuf][15], y1);
      }
    }
  }

  const uint out_row = nb * 8u + lane;
  if (valid_nb && out_row < N) {
    if (cnt > 0u) DW_STORE_BETA(C, (ulong)(m0 + 0u) * (ulong)N + (ulong)out_row, y0.s0, beta);
    if (cnt > 1u) DW_STORE_BETA(C, (ulong)(m0 + 1u) * (ulong)N + (ulong)out_row, y0.s1, beta);
    if (cnt > 2u) DW_STORE_BETA(C, (ulong)(m0 + 2u) * (ulong)N + (ulong)out_row, y0.s2, beta);
    if (cnt > 3u) DW_STORE_BETA(C, (ulong)(m0 + 3u) * (ulong)N + (ulong)out_row, y0.s3, beta);
    if (cnt > 4u) DW_STORE_BETA(C, (ulong)(m0 + 4u) * (ulong)N + (ulong)out_row, y0.s4, beta);
    if (cnt > 5u) DW_STORE_BETA(C, (ulong)(m0 + 5u) * (ulong)N + (ulong)out_row, y0.s5, beta);
    if (cnt > 6u) DW_STORE_BETA(C, (ulong)(m0 + 6u) * (ulong)N + (ulong)out_row, y0.s6, beta);
    if (cnt > 7u) DW_STORE_BETA(C, (ulong)(m0 + 7u) * (ulong)N + (ulong)out_row, y0.s7, beta);
    if (cnt > 8u) {
      DW_STORE_BETA(C, (ulong)(m0 + 8u) * (ulong)N + (ulong)out_row, y1.s0, beta);
      if (cnt > 9u) DW_STORE_BETA(C, (ulong)(m0 + 9u) * (ulong)N + (ulong)out_row, y1.s1, beta);
      if (cnt > 10u) DW_STORE_BETA(C, (ulong)(m0 + 10u) * (ulong)N + (ulong)out_row, y1.s2, beta);
      if (cnt > 11u) DW_STORE_BETA(C, (ulong)(m0 + 11u) * (ulong)N + (ulong)out_row, y1.s3, beta);
      if (cnt > 12u) DW_STORE_BETA(C, (ulong)(m0 + 12u) * (ulong)N + (ulong)out_row, y1.s4, beta);
      if (cnt > 13u) DW_STORE_BETA(C, (ulong)(m0 + 13u) * (ulong)N + (ulong)out_row, y1.s5, beta);
      if (cnt > 14u) DW_STORE_BETA(C, (ulong)(m0 + 14u) * (ulong)N + (ulong)out_row, y1.s6, beta);
      if (cnt > 15u) DW_STORE_BETA(C, (ulong)(m0 + 15u) * (ulong)N + (ulong)out_row, y1.s7, beta);
    }
  }
}

// ============================================================================
// Family 2: Narrow-N In-Register Dense W8_XE(g32) DPAS (k_par = 8, local_x = 64)
//   8 SGs/WG = 8 K-slices for 1 output row-block (8 output rows).
//   ZERO barriers in the K-loop; 1 SLM reduction barrier at the end.
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void dense_w8_dpas_kpar8_m4(__global const uchar* restrict W,
                                     __global const float* restrict A,
                                     __global float* restrict C, uint M, uint N, uint K,
                                     float beta) {
  __local float red[8 * 4 * 8];
  const uint ks = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = get_group_id(0);

  float4 y = (float4)(0.0f);
  DW_KPAR8_BODY_M4(W, A, M, nb_cnt, nb, K, ks, lane, y);

  red[(ks * 4u + 0u) * 8u + lane] = y.x;
  red[(ks * 4u + 1u) * 8u + lane] = y.y;
  red[(ks * 4u + 2u) * 8u + lane] = y.z;
  red[(ks * 4u + 3u) * 8u + lane] = y.w;
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint out_row = nb * 8u + lane;
  if (ks < M && ks < 4u && nb < nb_cnt && out_row < N) {
    float sum = red[(0u * 4u + ks) * 8u + lane];
    for (uint s = 1u; s < 8u; ++s) sum += red[(s * 4u + ks) * 8u + lane];
    DW_STORE_BETA(C, (ulong)ks * (ulong)N + (ulong)out_row, sum, beta);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void dense_w8_dpas_kpar8_m8(__global const uchar* restrict W,
                                     __global const float* restrict A,
                                     __global float* restrict C, uint M, uint N, uint K,
                                     float beta) {
  __local float red[8 * 8 * 8];
  const uint ks = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = get_group_id(0);

  float8 y = (float8)(0.0f);
  DW_KPAR8_BODY_M8(W, A, M, nb_cnt, nb, K, ks, lane, y);

  red[(ks * 8u + 0u) * 8u + lane] = y.s0;
  red[(ks * 8u + 1u) * 8u + lane] = y.s1;
  red[(ks * 8u + 2u) * 8u + lane] = y.s2;
  red[(ks * 8u + 3u) * 8u + lane] = y.s3;
  red[(ks * 8u + 4u) * 8u + lane] = y.s4;
  red[(ks * 8u + 5u) * 8u + lane] = y.s5;
  red[(ks * 8u + 6u) * 8u + lane] = y.s6;
  red[(ks * 8u + 7u) * 8u + lane] = y.s7;
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint out_row = nb * 8u + lane;
  if (ks < M && nb < nb_cnt && out_row < N) {
    float sum = red[(0u * 8u + ks) * 8u + lane];
    for (uint s = 1u; s < 8u; ++s) sum += red[(s * 8u + ks) * 8u + lane];
    DW_STORE_BETA(C, (ulong)ks * (ulong)N + (ulong)out_row, sum, beta);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void dense_w8_dpas_kpar8_m16(__global const uchar* restrict W,
                                      __global const float* restrict A,
                                      __global float* restrict C, uint M, uint N, uint K,
                                      float beta) {
  __local float red[8 * 8 * 8];
  const uint ks = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint m0 = get_group_id(1) * 16u;
  if (m0 >= M) return;
  const uint cnt = min(16u, M - m0);
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = get_group_id(0);

  float8 y0 = (float8)(0.0f);
  float8 y1 = (float8)(0.0f);
  DW_KPAR8_BODY_M16(W, A, m0, M, cnt, nb_cnt, nb, K, ks, lane, y0, y1);

  red[(ks * 8u + 0u) * 8u + lane] = y0.s0;
  red[(ks * 8u + 1u) * 8u + lane] = y0.s1;
  red[(ks * 8u + 2u) * 8u + lane] = y0.s2;
  red[(ks * 8u + 3u) * 8u + lane] = y0.s3;
  red[(ks * 8u + 4u) * 8u + lane] = y0.s4;
  red[(ks * 8u + 5u) * 8u + lane] = y0.s5;
  red[(ks * 8u + 6u) * 8u + lane] = y0.s6;
  red[(ks * 8u + 7u) * 8u + lane] = y0.s7;
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint out_row = nb * 8u + lane;
  if (ks < cnt && nb < nb_cnt && out_row < N) {
    float sum = red[(0u * 8u + ks) * 8u + lane];
    for (uint s = 1u; s < 8u; ++s) sum += red[(s * 8u + ks) * 8u + lane];
    DW_STORE_BETA(C, (ulong)(m0 + ks) * (ulong)N + (ulong)out_row, sum, beta);
  }

  if (cnt > 8u) {
    barrier(CLK_LOCAL_MEM_FENCE);
    red[(ks * 8u + 0u) * 8u + lane] = y1.s0;
    red[(ks * 8u + 1u) * 8u + lane] = y1.s1;
    red[(ks * 8u + 2u) * 8u + lane] = y1.s2;
    red[(ks * 8u + 3u) * 8u + lane] = y1.s3;
    red[(ks * 8u + 4u) * 8u + lane] = y1.s4;
    red[(ks * 8u + 5u) * 8u + lane] = y1.s5;
    red[(ks * 8u + 6u) * 8u + lane] = y1.s6;
    red[(ks * 8u + 7u) * 8u + lane] = y1.s7;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (8u + ks < cnt && nb < nb_cnt && out_row < N) {
      float sum = red[(0u * 8u + ks) * 8u + lane];
      for (uint s = 1u; s < 8u; ++s) sum += red[(s * 8u + ks) * 8u + lane];
      DW_STORE_BETA(C, (ulong)(m0 + 8u + ks) * (ulong)N + (ulong)out_row, sum, beta);
    }
  }
}

// ============================================================================
// Family 3: Fused HC Down (+ optional separate FP16_XE inject) + /hc_count +
//           SiLU + split (k_par = 8, local_x = 64, 0 loop barriers)
// ============================================================================

#define DW_HC_DOWN_STORE(ROW_ABS, VAL, IS_INJ, SEP_FP16, INJ_N, DOWN_N)                          \
  do {                                                                                           \
    const float _v = (VAL) * inv_hc;                                                             \
    if ((IS_INJ) != 0u) {                                                                        \
      if (inject_out != 0 && (INJ_N) < hc_count) {                                               \
        inject_out[(ulong)(ROW_ABS) * (ulong)hc_count + (ulong)(INJ_N)] = _v;                    \
      }                                                                                          \
    } else if (wg_id < down_nb_cnt && (DOWN_N) < N_down) {                                       \
      if ((DOWN_N) < hc_lowrank) {                                                               \
        lo_out[(ulong)(ROW_ABS) * (ulong)hc_lowrank + (ulong)(DOWN_N)] =                         \
            _v / (1.0f + exp(-_v));                                                              \
      } else if ((SEP_FP16) == 0u && inject_out != 0 && ((DOWN_N) - hc_lowrank) < hc_count) {    \
        inject_out[(ulong)(ROW_ABS) * (ulong)hc_count + (ulong)((DOWN_N) - hc_lowrank)] = _v;    \
      }                                                                                          \
    }                                                                                            \
  } while (0)

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void hc_down_w8_dpas_m4(__global const uchar* restrict W_down,
                                 __global const uchar* restrict W_inject_fp16,
                                 __global const float* restrict X,
                                 __global float* restrict lo_out,
                                 __global float* restrict inject_out, uint M, uint N_down, uint K,
                                 uint hc_lowrank, uint hc_count) {
  __local float red[8 * 4 * 8];
  const uint ks = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint wg_id = get_group_id(0);
  const uint lr_nb_cnt = (hc_lowrank + 7u) >> 3;
  const uint down_nb_cnt = (N_down + 7u) >> 3;
  const uint sep_fp16 = (W_inject_fp16 != 0) ? 1u : 0u;
  const uint is_inj_wg = (sep_fp16 != 0u && wg_id >= lr_nb_cnt) ? 1u : 0u;
  const float inv_hc = 1.0f / (float)hc_count;
  const uint inj_n = (wg_id - lr_nb_cnt) * 8u + lane;
  const uint down_n = wg_id * 8u + lane;

  float4 y = (float4)(0.0f);
  if (is_inj_wg != 0u) {
    const uint inj_nb = wg_id - lr_nb_cnt;
    const uint inj_nb_cnt = (hc_count + 7u) >> 3;
    if (inj_nb < inj_nb_cnt) {
      const uint kb16_stride = (K + 15u) >> 4;
      __global const uint* p1 =
          (__global const uint*)W_inject_fp16 + ((ulong)inj_nb * (ulong)kb16_stride) * 64ul;
      __attribute__((opencl_unroll_hint(1)))
      for (uint kb16 = ks; kb16 < kb16_stride; kb16 += 8u) {
        const uint8 wu = intel_sub_group_block_read8(p1 + (ulong)kb16 * 64ul);
        DW_FP16_UNPACK4(wu, wf0, wf1, wf2, wf3);
        const uint kbase = kb16 << 4;
        DW_FP16_DOT_ROW(X, 0u, M, kbase, K, wf0, wf1, wf2, wf3, y.x);
        DW_FP16_DOT_ROW(X, 1u, M, kbase, K, wf0, wf1, wf2, wf3, y.y);
        DW_FP16_DOT_ROW(X, 2u, M, kbase, K, wf0, wf1, wf2, wf3, y.z);
        DW_FP16_DOT_ROW(X, 3u, M, kbase, K, wf0, wf1, wf2, wf3, y.w);
      }
    }
  } else {
    DW_KPAR8_BODY_M4(W_down, X, M, down_nb_cnt, wg_id, K, ks, lane, y);
  }

  red[(ks * 4u + 0u) * 8u + lane] = y.x;
  red[(ks * 4u + 1u) * 8u + lane] = y.y;
  red[(ks * 4u + 2u) * 8u + lane] = y.z;
  red[(ks * 4u + 3u) * 8u + lane] = y.w;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (ks < M && ks < 4u) {
    float sum = red[(0u * 4u + ks) * 8u + lane];
    for (uint s = 1u; s < 8u; ++s) sum += red[(s * 4u + ks) * 8u + lane];
    DW_HC_DOWN_STORE(ks, sum, is_inj_wg, sep_fp16, inj_n, down_n);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void hc_down_w8_dpas_m8(__global const uchar* restrict W_down,
                                 __global const uchar* restrict W_inject_fp16,
                                 __global const float* restrict X,
                                 __global float* restrict lo_out,
                                 __global float* restrict inject_out, uint M, uint N_down, uint K,
                                 uint hc_lowrank, uint hc_count) {
  __local float red[8 * 8 * 8];
  const uint ks = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint wg_id = get_group_id(0);
  const uint lr_nb_cnt = (hc_lowrank + 7u) >> 3;
  const uint down_nb_cnt = (N_down + 7u) >> 3;
  const uint sep_fp16 = (W_inject_fp16 != 0) ? 1u : 0u;
  const uint is_inj_wg = (sep_fp16 != 0u && wg_id >= lr_nb_cnt) ? 1u : 0u;
  const float inv_hc = 1.0f / (float)hc_count;
  const uint inj_n = (wg_id - lr_nb_cnt) * 8u + lane;
  const uint down_n = wg_id * 8u + lane;

  float8 y = (float8)(0.0f);
  if (is_inj_wg != 0u) {
    const uint inj_nb = wg_id - lr_nb_cnt;
    const uint inj_nb_cnt = (hc_count + 7u) >> 3;
    if (inj_nb < inj_nb_cnt) {
      const uint kb16_stride = (K + 15u) >> 4;
      __global const uint* p1 =
          (__global const uint*)W_inject_fp16 + ((ulong)inj_nb * (ulong)kb16_stride) * 64ul;
      __attribute__((opencl_unroll_hint(1)))
      for (uint kb16 = ks; kb16 < kb16_stride; kb16 += 8u) {
        const uint8 wu = intel_sub_group_block_read8(p1 + (ulong)kb16 * 64ul);
        DW_FP16_UNPACK4(wu, wf0, wf1, wf2, wf3);
        const uint kbase = kb16 << 4;
        DW_FP16_DOT_ROW(X, 0u, M, kbase, K, wf0, wf1, wf2, wf3, y.s0);
        DW_FP16_DOT_ROW(X, 1u, M, kbase, K, wf0, wf1, wf2, wf3, y.s1);
        DW_FP16_DOT_ROW(X, 2u, M, kbase, K, wf0, wf1, wf2, wf3, y.s2);
        DW_FP16_DOT_ROW(X, 3u, M, kbase, K, wf0, wf1, wf2, wf3, y.s3);
        DW_FP16_DOT_ROW(X, 4u, M, kbase, K, wf0, wf1, wf2, wf3, y.s4);
        DW_FP16_DOT_ROW(X, 5u, M, kbase, K, wf0, wf1, wf2, wf3, y.s5);
        DW_FP16_DOT_ROW(X, 6u, M, kbase, K, wf0, wf1, wf2, wf3, y.s6);
        DW_FP16_DOT_ROW(X, 7u, M, kbase, K, wf0, wf1, wf2, wf3, y.s7);
      }
    }
  } else {
    DW_KPAR8_BODY_M8(W_down, X, M, down_nb_cnt, wg_id, K, ks, lane, y);
  }

  red[(ks * 8u + 0u) * 8u + lane] = y.s0;
  red[(ks * 8u + 1u) * 8u + lane] = y.s1;
  red[(ks * 8u + 2u) * 8u + lane] = y.s2;
  red[(ks * 8u + 3u) * 8u + lane] = y.s3;
  red[(ks * 8u + 4u) * 8u + lane] = y.s4;
  red[(ks * 8u + 5u) * 8u + lane] = y.s5;
  red[(ks * 8u + 6u) * 8u + lane] = y.s6;
  red[(ks * 8u + 7u) * 8u + lane] = y.s7;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (ks < M) {
    float sum = red[(0u * 8u + ks) * 8u + lane];
    for (uint s = 1u; s < 8u; ++s) sum += red[(s * 8u + ks) * 8u + lane];
    DW_HC_DOWN_STORE(ks, sum, is_inj_wg, sep_fp16, inj_n, down_n);
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void hc_down_w8_dpas_m16(__global const uchar* restrict W_down,
                                  __global const uchar* restrict W_inject_fp16,
                                  __global const float* restrict X,
                                  __global float* restrict lo_out,
                                  __global float* restrict inject_out, uint M, uint N_down, uint K,
                                  uint hc_lowrank, uint hc_count) {
  __local float red[8 * 8 * 8];
  const uint ks = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint m0 = get_group_id(1) * 16u;
  if (m0 >= M) return;
  const uint cnt = min(16u, M - m0);
  const uint wg_id = get_group_id(0);
  const uint lr_nb_cnt = (hc_lowrank + 7u) >> 3;
  const uint down_nb_cnt = (N_down + 7u) >> 3;
  const uint sep_fp16 = (W_inject_fp16 != 0) ? 1u : 0u;
  const uint is_inj_wg = (sep_fp16 != 0u && wg_id >= lr_nb_cnt) ? 1u : 0u;
  const float inv_hc = 1.0f / (float)hc_count;
  const uint inj_n = (wg_id - lr_nb_cnt) * 8u + lane;
  const uint down_n = wg_id * 8u + lane;

  float8 y0 = (float8)(0.0f);
  float8 y1 = (float8)(0.0f);
  if (is_inj_wg != 0u) {
    const uint inj_nb = wg_id - lr_nb_cnt;
    const uint inj_nb_cnt = (hc_count + 7u) >> 3;
    if (inj_nb < inj_nb_cnt) {
      const uint kb16_stride = (K + 15u) >> 4;
      __global const uint* p1 =
          (__global const uint*)W_inject_fp16 + ((ulong)inj_nb * (ulong)kb16_stride) * 64ul;
      __attribute__((opencl_unroll_hint(1)))
      for (uint kb16 = ks; kb16 < kb16_stride; kb16 += 8u) {
        const uint8 wu = intel_sub_group_block_read8(p1 + (ulong)kb16 * 64ul);
        DW_FP16_UNPACK4(wu, wf0, wf1, wf2, wf3);
        const uint kbase = kb16 << 4;
        DW_FP16_DOT_ROW(X, m0 + 0u, M, kbase, K, wf0, wf1, wf2, wf3, y0.s0);
        DW_FP16_DOT_ROW(X, m0 + 1u, M, kbase, K, wf0, wf1, wf2, wf3, y0.s1);
        DW_FP16_DOT_ROW(X, m0 + 2u, M, kbase, K, wf0, wf1, wf2, wf3, y0.s2);
        DW_FP16_DOT_ROW(X, m0 + 3u, M, kbase, K, wf0, wf1, wf2, wf3, y0.s3);
        DW_FP16_DOT_ROW(X, m0 + 4u, M, kbase, K, wf0, wf1, wf2, wf3, y0.s4);
        DW_FP16_DOT_ROW(X, m0 + 5u, M, kbase, K, wf0, wf1, wf2, wf3, y0.s5);
        DW_FP16_DOT_ROW(X, m0 + 6u, M, kbase, K, wf0, wf1, wf2, wf3, y0.s6);
        DW_FP16_DOT_ROW(X, m0 + 7u, M, kbase, K, wf0, wf1, wf2, wf3, y0.s7);
        if (cnt > 8u) {
          DW_FP16_DOT_ROW(X, m0 + 8u, M, kbase, K, wf0, wf1, wf2, wf3, y1.s0);
          DW_FP16_DOT_ROW(X, m0 + 9u, M, kbase, K, wf0, wf1, wf2, wf3, y1.s1);
          DW_FP16_DOT_ROW(X, m0 + 10u, M, kbase, K, wf0, wf1, wf2, wf3, y1.s2);
          DW_FP16_DOT_ROW(X, m0 + 11u, M, kbase, K, wf0, wf1, wf2, wf3, y1.s3);
          DW_FP16_DOT_ROW(X, m0 + 12u, M, kbase, K, wf0, wf1, wf2, wf3, y1.s4);
          DW_FP16_DOT_ROW(X, m0 + 13u, M, kbase, K, wf0, wf1, wf2, wf3, y1.s5);
          DW_FP16_DOT_ROW(X, m0 + 14u, M, kbase, K, wf0, wf1, wf2, wf3, y1.s6);
          DW_FP16_DOT_ROW(X, m0 + 15u, M, kbase, K, wf0, wf1, wf2, wf3, y1.s7);
        }
      }
    }
  } else {
    DW_KPAR8_BODY_M16(W_down, X, m0, M, cnt, down_nb_cnt, wg_id, K, ks, lane, y0, y1);
  }

  red[(ks * 8u + 0u) * 8u + lane] = y0.s0;
  red[(ks * 8u + 1u) * 8u + lane] = y0.s1;
  red[(ks * 8u + 2u) * 8u + lane] = y0.s2;
  red[(ks * 8u + 3u) * 8u + lane] = y0.s3;
  red[(ks * 8u + 4u) * 8u + lane] = y0.s4;
  red[(ks * 8u + 5u) * 8u + lane] = y0.s5;
  red[(ks * 8u + 6u) * 8u + lane] = y0.s6;
  red[(ks * 8u + 7u) * 8u + lane] = y0.s7;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (ks < cnt) {
    float sum = red[(0u * 8u + ks) * 8u + lane];
    for (uint s = 1u; s < 8u; ++s) sum += red[(s * 8u + ks) * 8u + lane];
    DW_HC_DOWN_STORE(m0 + ks, sum, is_inj_wg, sep_fp16, inj_n, down_n);
  }

  if (cnt > 8u) {
    barrier(CLK_LOCAL_MEM_FENCE);
    red[(ks * 8u + 0u) * 8u + lane] = y1.s0;
    red[(ks * 8u + 1u) * 8u + lane] = y1.s1;
    red[(ks * 8u + 2u) * 8u + lane] = y1.s2;
    red[(ks * 8u + 3u) * 8u + lane] = y1.s3;
    red[(ks * 8u + 4u) * 8u + lane] = y1.s4;
    red[(ks * 8u + 5u) * 8u + lane] = y1.s5;
    red[(ks * 8u + 6u) * 8u + lane] = y1.s6;
    red[(ks * 8u + 7u) * 8u + lane] = y1.s7;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (8u + ks < cnt) {
      float sum = red[(0u * 8u + ks) * 8u + lane];
      for (uint s = 1u; s < 8u; ++s) sum += red[(s * 8u + ks) * 8u + lane];
      DW_HC_DOWN_STORE(m0 + 8u + ks, sum, is_inj_wg, sep_fp16, inj_n, down_n);
    }
  }
}

// ============================================================================
// Family 4: Fused HC Up + FP32 Sigmoid + Multi-Stream Collapse
//   Cooperative-SLM DPAS (local_x = 128, 16 SGs = nb_d_per_wg * hc_count).
//   hc_count in 1..8 => nb_d_per_wg = 16 / hc_count >= 2; all 16 SGs share lo.
// ============================================================================

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void hc_up_w8_dpas_m4(__global const uchar* restrict W_up,
                               __global const float* restrict lo,
                               __global const float* restrict x_norm,
                               __global float* restrict mixed_out, uint M, uint D, uint K,
                               uint hc_count) {
  __local uint slm_hi[2][64];
  __local uint slm_lo[2][64];
  __local float slm_q[2][8];
  __local float col[16 * 4 * 8];

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb_d_per_wg = 16u / hc_count;
  const uint active_sgs = nb_d_per_wg * hc_count;
  const uint local_nb = (sg < active_sgs) ? (sg / hc_count) : 0u;
  const uint s = (sg < active_sgs) ? (sg - local_nb * hc_count) : 0u;
  const uint nb_d_cnt = D >> 3;
  const uint nb_d = get_group_id(0) * nb_d_per_wg + local_nb;
  const uint nb_cnt = hc_count * nb_d_cnt;
  const uint nb = s * nb_d_cnt + nb_d;
  const bool valid_sg = (sg < active_sgs) && (nb_d < nb_d_cnt);
  const uint kb32 = (K + 31u) >> 5;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;
  __global const uint* p1 =
      (__global const uint*)W_up + (valid_sg ? ((ulong)nb * (ulong)kb32) * 64ul : 0ul);
  __global const ushort* p2 =
      (__global const ushort*)(W_up + p1_bytes) +
      (valid_sg ? ((ulong)nb * (ulong)kb32) * 8ul : 0ul);

  float4 y = (float4)(0.0f);
  const uint n_iters = (kb32 + 1u) >> 1;
  __attribute__((opencl_unroll_hint(1)))
  for (uint iter = 0u; iter < n_iters; ++iter) {
    const uint cbuf = iter & 1u;
    const uint kb0 = iter << 1;
    const bool has_b1 = (kb0 + 1u < kb32);

    if (sg < 8u) {
      const uint b = sg >> 2;
      const uint r = sg & 3u;
      const uint kb = kb0 + b;
      if (kb < kb32) {
        int wh = 0, wl = 0;
        float q = 0.0f;
        DW_QUANT_BLK32(lo, r, M, kb, K, lane, wh, wl, q);
        slm_hi[cbuf][b * 32u + r * 8u + lane] = as_uint(wh);
        slm_lo[cbuf][b * 32u + r * 8u + lane] = as_uint(wl);
        if (lane == 0u) slm_q[cbuf][b * 4u + r] = q;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid_sg) {
      if (has_b1) {
        const ushort2 s2 = intel_sub_group_block_read_us2(p2 + (ulong)kb0 * 8ul);
        const float2 sc = convert_float2(as_half2(s2));
        {
          const int8 w0 = as_int8(intel_sub_group_block_read8(p1 + (ulong)kb0 * 64ul));
          const int4 ah0 = as_int4(intel_sub_group_block_read4((__local const uint*)slm_hi[cbuf]));
          const int4 al0 = as_int4(intel_sub_group_block_read4((__local const uint*)slm_lo[cbuf]));
          DW_MAD4_ACC(ah0, al0, w0, sc.x, slm_q[cbuf][0], slm_q[cbuf][1], slm_q[cbuf][2],
                      slm_q[cbuf][3], y);
        }
        {
          const int8 w1 = as_int8(intel_sub_group_block_read8(p1 + (ulong)(kb0 + 1u) * 64ul));
          const int4 ah1 =
              as_int4(intel_sub_group_block_read4((__local const uint*)(slm_hi[cbuf] + 32u)));
          const int4 al1 =
              as_int4(intel_sub_group_block_read4((__local const uint*)(slm_lo[cbuf] + 32u)));
          DW_MAD4_ACC(ah1, al1, w1, sc.y, slm_q[cbuf][4], slm_q[cbuf][5], slm_q[cbuf][6],
                      slm_q[cbuf][7], y);
        }
      } else {
        const float sc0 = (float)as_half(p2[(ulong)kb0 * 8ul + lane]);
        const int8 w0 = as_int8(intel_sub_group_block_read8(p1 + (ulong)kb0 * 64ul));
        const int4 ah0 = as_int4(intel_sub_group_block_read4((__local const uint*)slm_hi[cbuf]));
        const int4 al0 = as_int4(intel_sub_group_block_read4((__local const uint*)slm_lo[cbuf]));
        DW_MAD4_ACC(ah0, al0, w0, sc0, slm_q[cbuf][0], slm_q[cbuf][1], slm_q[cbuf][2],
                    slm_q[cbuf][3], y);
      }
    }
  }

  const uint d = nb_d * 8u + lane;
  const ulong flat = (ulong)hc_count * (ulong)D;
  if (valid_sg) {
    const ulong xb = (ulong)s * (ulong)D + (ulong)d;
    const uint cb = sg * 4u * 8u + lane;
    if (M > 0u) col[cb + 0u * 8u] = x_norm[0ul * flat + xb] * (1.0f / (1.0f + exp(-y.x)));
    if (M > 1u) col[cb + 1u * 8u] = x_norm[1ul * flat + xb] * (1.0f / (1.0f + exp(-y.y)));
    if (M > 2u) col[cb + 2u * 8u] = x_norm[2ul * flat + xb] * (1.0f / (1.0f + exp(-y.z)));
    if (M > 3u) col[cb + 3u * 8u] = x_norm[3ul * flat + xb] * (1.0f / (1.0f + exp(-y.w)));
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (valid_sg && s == 0u) {
    const float inv_hc = 1.0f / (float)hc_count;
    const uint hb = (local_nb * hc_count) * 4u * 8u + lane;
    const uint cnt = min(4u, M);
    for (uint r = 0u; r < cnt; ++r) {
      float sum = col[hb + r * 8u];
      for (uint h = 1u; h < hc_count; ++h) sum += col[hb + h * 32u + r * 8u];
      mixed_out[(ulong)r * (ulong)D + (ulong)d] = sum * inv_hc;
    }
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void hc_up_w8_dpas_m8(__global const uchar* restrict W_up,
                               __global const float* restrict lo,
                               __global const float* restrict x_norm,
                               __global float* restrict mixed_out, uint M, uint D, uint K,
                               uint hc_count) {
  __local uint slm_hi[2][128];
  __local uint slm_lo[2][128];
  __local float slm_q[2][16];
  __local float col[16 * 8 * 8];

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb_d_per_wg = 16u / hc_count;
  const uint active_sgs = nb_d_per_wg * hc_count;
  const uint local_nb = (sg < active_sgs) ? (sg / hc_count) : 0u;
  const uint s = (sg < active_sgs) ? (sg - local_nb * hc_count) : 0u;
  const uint nb_d_cnt = D >> 3;
  const uint nb_d = get_group_id(0) * nb_d_per_wg + local_nb;
  const uint nb_cnt = hc_count * nb_d_cnt;
  const uint nb = s * nb_d_cnt + nb_d;
  const bool valid_sg = (sg < active_sgs) && (nb_d < nb_d_cnt);
  const uint kb32 = (K + 31u) >> 5;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;
  __global const uint* p1 =
      (__global const uint*)W_up + (valid_sg ? ((ulong)nb * (ulong)kb32) * 64ul : 0ul);
  __global const ushort* p2 =
      (__global const ushort*)(W_up + p1_bytes) +
      (valid_sg ? ((ulong)nb * (ulong)kb32) * 8ul : 0ul);

  float8 y = (float8)(0.0f);
  const uint n_iters = (kb32 + 1u) >> 1;
  __attribute__((opencl_unroll_hint(1)))
  for (uint iter = 0u; iter < n_iters; ++iter) {
    const uint cbuf = iter & 1u;
    const uint kb0 = iter << 1;
    const bool has_b1 = (kb0 + 1u < kb32);

    const uint b = sg >> 3;
    const uint r = sg & 7u;
    const uint kb = kb0 + b;
    if (kb < kb32) {
      int wh = 0, wl = 0;
      float q = 0.0f;
      DW_QUANT_BLK32(lo, r, M, kb, K, lane, wh, wl, q);
      slm_hi[cbuf][b * 64u + r * 8u + lane] = as_uint(wh);
      slm_lo[cbuf][b * 64u + r * 8u + lane] = as_uint(wl);
      if (lane == 0u) slm_q[cbuf][b * 8u + r] = q;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid_sg) {
      if (has_b1) {
        const ushort2 s2 = intel_sub_group_block_read_us2(p2 + (ulong)kb0 * 8ul);
        const float2 sc = convert_float2(as_half2(s2));
        {
          const int8 w0 = as_int8(intel_sub_group_block_read8(p1 + (ulong)kb0 * 64ul));
          const int8 ah0 = as_int8(intel_sub_group_block_read8((__local const uint*)slm_hi[cbuf]));
          const int8 al0 = as_int8(intel_sub_group_block_read8((__local const uint*)slm_lo[cbuf]));
          DW_MAD8_ACC(ah0, al0, w0, sc.x, slm_q[cbuf][0], slm_q[cbuf][1], slm_q[cbuf][2],
                      slm_q[cbuf][3], slm_q[cbuf][4], slm_q[cbuf][5], slm_q[cbuf][6],
                      slm_q[cbuf][7], y);
        }
        {
          const int8 w1 = as_int8(intel_sub_group_block_read8(p1 + (ulong)(kb0 + 1u) * 64ul));
          const int8 ah1 =
              as_int8(intel_sub_group_block_read8((__local const uint*)(slm_hi[cbuf] + 64u)));
          const int8 al1 =
              as_int8(intel_sub_group_block_read8((__local const uint*)(slm_lo[cbuf] + 64u)));
          DW_MAD8_ACC(ah1, al1, w1, sc.y, slm_q[cbuf][8], slm_q[cbuf][9], slm_q[cbuf][10],
                      slm_q[cbuf][11], slm_q[cbuf][12], slm_q[cbuf][13], slm_q[cbuf][14],
                      slm_q[cbuf][15], y);
        }
      } else {
        const float sc0 = (float)as_half(p2[(ulong)kb0 * 8ul + lane]);
        const int8 w0 = as_int8(intel_sub_group_block_read8(p1 + (ulong)kb0 * 64ul));
        const int8 ah0 = as_int8(intel_sub_group_block_read8((__local const uint*)slm_hi[cbuf]));
        const int8 al0 = as_int8(intel_sub_group_block_read8((__local const uint*)slm_lo[cbuf]));
        DW_MAD8_ACC(ah0, al0, w0, sc0, slm_q[cbuf][0], slm_q[cbuf][1], slm_q[cbuf][2],
                    slm_q[cbuf][3], slm_q[cbuf][4], slm_q[cbuf][5], slm_q[cbuf][6], slm_q[cbuf][7],
                    y);
      }
    }
  }

  const uint d = nb_d * 8u + lane;
  const ulong flat = (ulong)hc_count * (ulong)D;
  if (valid_sg) {
    const ulong xb = (ulong)s * (ulong)D + (ulong)d;
    const uint cb = sg * 8u * 8u + lane;
    if (M > 0u) col[cb + 0u * 8u] = x_norm[0ul * flat + xb] * (1.0f / (1.0f + exp(-y.s0)));
    if (M > 1u) col[cb + 1u * 8u] = x_norm[1ul * flat + xb] * (1.0f / (1.0f + exp(-y.s1)));
    if (M > 2u) col[cb + 2u * 8u] = x_norm[2ul * flat + xb] * (1.0f / (1.0f + exp(-y.s2)));
    if (M > 3u) col[cb + 3u * 8u] = x_norm[3ul * flat + xb] * (1.0f / (1.0f + exp(-y.s3)));
    if (M > 4u) col[cb + 4u * 8u] = x_norm[4ul * flat + xb] * (1.0f / (1.0f + exp(-y.s4)));
    if (M > 5u) col[cb + 5u * 8u] = x_norm[5ul * flat + xb] * (1.0f / (1.0f + exp(-y.s5)));
    if (M > 6u) col[cb + 6u * 8u] = x_norm[6ul * flat + xb] * (1.0f / (1.0f + exp(-y.s6)));
    if (M > 7u) col[cb + 7u * 8u] = x_norm[7ul * flat + xb] * (1.0f / (1.0f + exp(-y.s7)));
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (valid_sg && s == 0u) {
    const float inv_hc = 1.0f / (float)hc_count;
    const uint hb = (local_nb * hc_count) * 8u * 8u + lane;
    const uint cnt = min(8u, M);
    for (uint r = 0u; r < cnt; ++r) {
      float sum = col[hb + r * 8u];
      for (uint h = 1u; h < hc_count; ++h) sum += col[hb + h * 64u + r * 8u];
      mixed_out[(ulong)r * (ulong)D + (ulong)d] = sum * inv_hc;
    }
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void hc_up_w8_dpas_m16(__global const uchar* restrict W_up,
                                __global const float* restrict lo,
                                __global const float* restrict x_norm,
                                __global float* restrict mixed_out, uint M, uint D, uint K,
                                uint hc_count) {
  __local uint slm_hi[2][128];
  __local uint slm_lo[2][128];
  __local float slm_q[2][16];
  __local float col[16 * 8 * 8];

  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint m0 = get_group_id(1) * 16u;
  if (m0 >= M) return;
  const uint cnt = min(16u, M - m0);
  const uint nb_d_per_wg = 16u / hc_count;
  const uint active_sgs = nb_d_per_wg * hc_count;
  const uint local_nb = (sg < active_sgs) ? (sg / hc_count) : 0u;
  const uint s = (sg < active_sgs) ? (sg - local_nb * hc_count) : 0u;
  const uint nb_d_cnt = D >> 3;
  const uint nb_d = get_group_id(0) * nb_d_per_wg + local_nb;
  const uint nb_cnt = hc_count * nb_d_cnt;
  const uint nb = s * nb_d_cnt + nb_d;
  const bool valid_sg = (sg < active_sgs) && (nb_d < nb_d_cnt);
  const uint kb32 = (K + 31u) >> 5;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;
  __global const uint* p1 =
      (__global const uint*)W_up + (valid_sg ? ((ulong)nb * (ulong)kb32) * 64ul : 0ul);
  __global const ushort* p2 =
      (__global const ushort*)(W_up + p1_bytes) +
      (valid_sg ? ((ulong)nb * (ulong)kb32) * 8ul : 0ul);

  float8 y0 = (float8)(0.0f);
  float8 y1 = (float8)(0.0f);
  __attribute__((opencl_unroll_hint(1)))
  for (uint kb = 0u; kb < kb32; ++kb) {
    const uint cbuf = kb & 1u;
    {
      int wh = 0, wl = 0;
      float q = 0.0f;
      DW_QUANT_BLK32(lo, m0 + sg, M, kb, K, lane, wh, wl, q);
      slm_hi[cbuf][sg * 8u + lane] = as_uint(wh);
      slm_lo[cbuf][sg * 8u + lane] = as_uint(wl);
      if (lane == 0u) slm_q[cbuf][sg] = q;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid_sg) {
      const int8 w = as_int8(intel_sub_group_block_read8(p1 + (ulong)kb * 64ul));
      const float sc = (float)as_half(p2[(ulong)kb * 8ul + lane]);
      {
        const int8 ah = as_int8(intel_sub_group_block_read8((__local const uint*)slm_hi[cbuf]));
        const int8 al = as_int8(intel_sub_group_block_read8((__local const uint*)slm_lo[cbuf]));
        DW_MAD8_ACC(ah, al, w, sc, slm_q[cbuf][0], slm_q[cbuf][1], slm_q[cbuf][2], slm_q[cbuf][3],
                    slm_q[cbuf][4], slm_q[cbuf][5], slm_q[cbuf][6], slm_q[cbuf][7], y0);
      }
      if (cnt > 8u) {
        const int8 ah =
            as_int8(intel_sub_group_block_read8((__local const uint*)(slm_hi[cbuf] + 64u)));
        const int8 al =
            as_int8(intel_sub_group_block_read8((__local const uint*)(slm_lo[cbuf] + 64u)));
        DW_MAD8_ACC(ah, al, w, sc, slm_q[cbuf][8], slm_q[cbuf][9], slm_q[cbuf][10],
                    slm_q[cbuf][11], slm_q[cbuf][12], slm_q[cbuf][13], slm_q[cbuf][14],
                    slm_q[cbuf][15], y1);
      }
    }
  }

  const uint d = nb_d * 8u + lane;
  const ulong flat = (ulong)hc_count * (ulong)D;
  const float inv_hc = 1.0f / (float)hc_count;
  const uint hb = (local_nb * hc_count) * 8u * 8u + lane;
  const uint cb = sg * 8u * 8u + lane;
  const ulong xb = (ulong)s * (ulong)D + (ulong)d;

  if (valid_sg) {
    if (cnt > 0u) col[cb + 0u * 8u] = x_norm[(ulong)(m0 + 0u) * flat + xb] * (1.0f / (1.0f + exp(-y0.s0)));
    if (cnt > 1u) col[cb + 1u * 8u] = x_norm[(ulong)(m0 + 1u) * flat + xb] * (1.0f / (1.0f + exp(-y0.s1)));
    if (cnt > 2u) col[cb + 2u * 8u] = x_norm[(ulong)(m0 + 2u) * flat + xb] * (1.0f / (1.0f + exp(-y0.s2)));
    if (cnt > 3u) col[cb + 3u * 8u] = x_norm[(ulong)(m0 + 3u) * flat + xb] * (1.0f / (1.0f + exp(-y0.s3)));
    if (cnt > 4u) col[cb + 4u * 8u] = x_norm[(ulong)(m0 + 4u) * flat + xb] * (1.0f / (1.0f + exp(-y0.s4)));
    if (cnt > 5u) col[cb + 5u * 8u] = x_norm[(ulong)(m0 + 5u) * flat + xb] * (1.0f / (1.0f + exp(-y0.s5)));
    if (cnt > 6u) col[cb + 6u * 8u] = x_norm[(ulong)(m0 + 6u) * flat + xb] * (1.0f / (1.0f + exp(-y0.s6)));
    if (cnt > 7u) col[cb + 7u * 8u] = x_norm[(ulong)(m0 + 7u) * flat + xb] * (1.0f / (1.0f + exp(-y0.s7)));
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (valid_sg && s == 0u) {
    const uint cnt0 = min(8u, cnt);
    for (uint r = 0u; r < cnt0; ++r) {
      float sum = col[hb + r * 8u];
      for (uint h = 1u; h < hc_count; ++h) sum += col[hb + h * 64u + r * 8u];
      mixed_out[(ulong)(m0 + r) * (ulong)D + (ulong)d] = sum * inv_hc;
    }
  }

  if (cnt > 8u) {
    barrier(CLK_LOCAL_MEM_FENCE);
    if (valid_sg) {
      col[cb + 0u * 8u] = x_norm[(ulong)(m0 + 8u) * flat + xb] * (1.0f / (1.0f + exp(-y1.s0)));
      if (cnt > 9u) col[cb + 1u * 8u] = x_norm[(ulong)(m0 + 9u) * flat + xb] * (1.0f / (1.0f + exp(-y1.s1)));
      if (cnt > 10u) col[cb + 2u * 8u] = x_norm[(ulong)(m0 + 10u) * flat + xb] * (1.0f / (1.0f + exp(-y1.s2)));
      if (cnt > 11u) col[cb + 3u * 8u] = x_norm[(ulong)(m0 + 11u) * flat + xb] * (1.0f / (1.0f + exp(-y1.s3)));
      if (cnt > 12u) col[cb + 4u * 8u] = x_norm[(ulong)(m0 + 12u) * flat + xb] * (1.0f / (1.0f + exp(-y1.s4)));
      if (cnt > 13u) col[cb + 5u * 8u] = x_norm[(ulong)(m0 + 13u) * flat + xb] * (1.0f / (1.0f + exp(-y1.s5)));
      if (cnt > 14u) col[cb + 6u * 8u] = x_norm[(ulong)(m0 + 14u) * flat + xb] * (1.0f / (1.0f + exp(-y1.s6)));
      if (cnt > 15u) col[cb + 7u * 8u] = x_norm[(ulong)(m0 + 15u) * flat + xb] * (1.0f / (1.0f + exp(-y1.s7)));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid_sg && s == 0u) {
      const uint cnt1 = cnt - 8u;
      for (uint r = 0u; r < cnt1; ++r) {
        float sum = col[hb + r * 8u];
        for (uint h = 1u; h < hc_count; ++h) sum += col[hb + h * 64u + r * 8u];
        mixed_out[(ulong)(m0 + 8u + r) * (ulong)D + (ulong)d] = sum * inv_hc;
      }
    }
  }
}
