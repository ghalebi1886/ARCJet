// ARCJet v1.8 Kernel Speed Optimization: Shared OpenCL C / Host-Emulation Macro Definitions
// for High-Bandwidth Zero-Spill SG=8 SIMT Dense (M<=4 fast path + M<=8 / M<=12 single-pass across
// FP16/W8/W4/IQ4_XS/Q4_K/Q5_K/Q6_K), Fused HC Down/Up (W4/W8/Q5_K/Q6_K + FP16inj, M<=4 & wide),
// and Single-Buffered Low-GRF L1+L3-Cached BM=1..4 V4 MoE Kernels (W4/IQ4_XS/Q4_K).
//
// Included directly by `xe_mtp_ops.cl` (AOT `ocloc`) and `test_v18_verify_kernels.cpp`
// so host-emulation tests execute the single exact production kernel source.
//
// Zero-spill & OpenCL 3.0 invariants (CODING_STANDARDS §3.4 / §3.7):
//   - Zero `__local` declarations inside macros or nested blocks (outermost kernel scope only).
//   - Zero local C arrays (`private_size == 0` guaranteed on `arl-h`).
//   - Single-buffered low-GRF weight streaming + branchless clamped-offset parallel `dot()` /
//     `dot_eo_pair()` (zero inner-loop `if (CNT > ...)` branches, zero serial RAW FMA chains).
//   - Identical per-token arithmetic across `m4_v18`, `*_v18`, and `wide_*_v18` (`memcmp == 0`).

#ifndef ARCJET_XE_MTP_V18_MACROS_H_
#define ARCJET_XE_MTP_V18_MACROS_H_

#ifdef __OPENCL_C_VERSION__
#define MTP_V18_F4(A, B, C, D) ((float4)((A), (B), (C), (D)))
#define MTP_V18_F4_SPLAT(S) ((float4)(S))
#define MTP_V18_F4_ZERO ((float4)(0.0f))
#define MTP_V18_U4(A, B, C, D) ((uint4)((A), (B), (C), (D)))
#define MTP_V18_NO_UNROLL __attribute__((opencl_unroll_hint(1)))
#define MTP_V18_MOE_LOAD_X4(BASE_F, IMM_OFF) OPT_LOAD_X4((BASE_F), (IMM_OFF))
#define MTP_V18_UNPACK_I8X4(WU, QF) ((QF) = convert_float4(as_char4(WU)))
#define MTP_V18_UNPACK_W6_K32(LO4, HI2, WOUT) ((WOUT) = as_uint8(unpack_w6_xe_k32((LO4), (HI2))))
#define MTP_V18_UNPACK_W5_K32(PV, QV, WOUT) ((WOUT) = as_uint8(unpack_w5_xe_k32((PV), (QV))))
#define MTP_V18_W6_SCALE(SW, HAS_ZP) decode_w6_scale((SW), (HAS_ZP))
#define MTP_V18_W6_ZS(SW, HAS_ZP) ((float)decode_w6_zs((SW), (HAS_ZP)))
#define MTP_V18_W5_SCALE(SW, HAS_ZP) decode_w5_scale((SW), (HAS_ZP))
#define MTP_V18_W5_ZS(SW, HAS_ZP) ((float)decode_w5_zs((SW), (HAS_ZP)))
#else
#define MTP_V18_F4(A, B, C, D) float4((A), (B), (C), (D))
#define MTP_V18_F4_SPLAT(S) float4(S)
#define MTP_V18_F4_ZERO float4(0.0f)
#define MTP_V18_U4(A, B, C, D) uint4((A), (B), (C), (D))
#define MTP_V18_NO_UNROLL
#define MTP_V18_MOE_LOAD_X4(BASE_F, IMM_OFF) vload4((uint)(IMM_OFF), (BASE_F))
#define MTP_V18_UNPACK_I8X4(WU, QF)                                                                \
  do {                                                                                             \
    const char4 _i8c = as_char4(WU);                                                               \
    (QF) = float4((float)_i8c.x, (float)_i8c.y, (float)_i8c.z, (float)_i8c.w);                     \
  } while (0)
#define MTP_V18_UNPACK_W6_K32(LO4, HI2, WOUT)                                                      \
  do {                                                                                             \
    const uint _b0 = (LO4).x & 0xFCFCFCFCu;                                                        \
    const uint _b1 = (LO4).y & 0xFCFCFCFCu;                                                        \
    const uint _b2 = (LO4).z & 0xFCFCFCFCu;                                                        \
    const uint _t01 = (((LO4).x << 2) & 0x0C0C0C0Cu) | (((LO4).y << 4) & 0x30303030u);             \
    const uint _b3 = (((LO4).z << 6) & ~0x3F3F3F3Fu) | (_t01 & 0x3F3F3F3Fu);                       \
    const uint _b4 = (LO4).w & 0xFCFCFCFCu;                                                        \
    const uint _b5 = (HI2).x & 0xFCFCFCFCu;                                                        \
    const uint _b6 = (HI2).y & 0xFCFCFCFCu;                                                        \
    const uint _t45 = (((LO4).w << 2) & 0x0C0C0C0Cu) | (((HI2).x << 4) & 0x30303030u);             \
    const uint _b7 = (((HI2).y << 6) & ~0x3F3F3F3Fu) | (_t45 & 0x3F3F3F3Fu);                       \
    (WOUT) = uint8(_b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7);                                        \
  } while (0)
#define MTP_V18_UNPACK_W5_K32(PV, QV, WOUT)                                                        \
  do {                                                                                             \
    const uint _b0 = (PV).x & 0xF8F8F8F8u;                                                         \
    const uint _b1 = (PV).y & 0xF8F8F8F8u;                                                         \
    const uint _b2 = (PV).z & 0xF8F8F8F8u;                                                         \
    const uint _b3 = (PV).w & 0xF8F8F8F8u;                                                         \
    const uint _b4 = (((PV).x << 5) & ~0x1F1F1F1Fu) | (((QV) << 3) & 0x18181818u);                 \
    const uint _b5 = (((PV).y << 5) & ~0x1F1F1F1Fu) | (((QV) << 1) & 0x18181818u);                 \
    const uint _b6 = (((PV).z << 5) & ~0x1F1F1F1Fu) | (((QV) >> 1) & 0x18181818u);                 \
    const uint _b7 = (((PV).w << 5) & ~0x1F1F1F1Fu) | (((QV) >> 3) & 0x18181818u);                 \
    (WOUT) = uint8(_b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7);                                        \
  } while (0)
#define MTP_V18_W6_SCALE(SW, HAS_ZP) \
  u16_to_f32((HAS_ZP) ? (ushort)(((SW) & 0x03FFu) << 5) : (SW))
#define MTP_V18_W6_ZS(SW, HAS_ZP) \
  ((float)((HAS_ZP) ? ((int)((SW) >> 10) - 32) : 0))
#define MTP_V18_W5_SCALE(SW, HAS_ZP) \
  u16_to_f32((HAS_ZP) ? (ushort)(((SW) & 0x07FFu) << 4) : (SW))
#define MTP_V18_W5_ZS(SW, HAS_ZP) \
  ((float)((HAS_ZP) ? ((int)((SW) >> 11) - 16) : 0))
#endif

// Register-only element selectors (zero local C arrays -> private_size == 0).
#define MTP_V18_W4_SW_SCALE(SW) u16_to_f32((ushort)(((SW) & 0x0FFFu) << 3))
#define MTP_V18_W4_SW_NZ(SW, SC) (-((SC) * (float)((SW) >> 12)))

#define MTP_V18_PICK4(IDX, A0, A1, A2, A3)                                                         \
  (((IDX) == 0u) ? (A0) : (((IDX) == 1u) ? (A1) : (((IDX) == 2u) ? (A2) : (A3))))

#define MTP_V18_PICK8(IDX, A0, A1, A2, A3, A4, A5, A6, A7)                                         \
  (((IDX) < 4u) ? MTP_V18_PICK4((IDX), (A0), (A1), (A2), (A3))                                     \
                : MTP_V18_PICK4((IDX) - 4u, (A4), (A5), (A6), (A7)))

// ============================================================================
// Core Parallel-Dot Branchless Clamped-Offset Fan-Outs
//   - Identical per-token dot() / dot_eo_pair() order across M1, M4, M8, M12 (`memcmp == 0`).
//   - Zero inner-loop `if (CNT > ...)` branches; unused slots clamp safely to row 0 (L1-hot).
//   - 32-bit scaled `vload4(_k4, AC_PTR + _oj)` avoids 64-bit pointer stepping overhead.
// ============================================================================

#define MTP_V18_DECL_OFF4(CNT, KD)                                                                 \
  const uint _o1 = ((CNT) > 1u) ? (KD) : 0u;                                                       \
  const uint _o2 = ((CNT) > 2u) ? (2u * (KD)) : 0u;                                                \
  const uint _o3 = ((CNT) > 3u) ? (3u * (KD)) : 0u

#define MTP_V18_DECL_OFF8(CNT, KD)                                                                 \
  const uint _o1 = (KD);                                                                           \
  const uint _o2 = 2u * (KD);                                                                      \
  const uint _o3 = 3u * (KD);                                                                      \
  const uint _o4 = 4u * (KD);                                                                      \
  const uint _o5 = ((CNT) > 5u) ? (5u * (KD)) : 0u;                                                \
  const uint _o6 = ((CNT) > 6u) ? (6u * (KD)) : 0u;                                                \
  const uint _o7 = ((CNT) > 7u) ? (7u * (KD)) : 0u

#define MTP_V18_DECL_OFF12(CNT, KD)                                                                \
  const uint _o1 = (KD);                                                                           \
  const uint _o2 = 2u * (KD);                                                                      \
  const uint _o3 = 3u * (KD);                                                                      \
  const uint _o4 = 4u * (KD);                                                                      \
  const uint _o5 = 5u * (KD);                                                                      \
  const uint _o6 = 6u * (KD);                                                                      \
  const uint _o7 = 7u * (KD);                                                                      \
  const uint _o8 = 8u * (KD);                                                                      \
  const uint _o9 = ((CNT) > 9u) ? (9u * (KD)) : 0u;                                                \
  const uint _o10 = ((CNT) > 10u) ? (10u * (KD)) : 0u;                                             \
  const uint _o11 = ((CNT) > 11u) ? (11u * (KD)) : 0u

// 4-element parallel dot fan-outs (FP16 / W8).
#define MTP_V18_APPLY_F4_M1(WF, K4, AC_PTR, R0)                                                    \
  do {                                                                                             \
    (R0) += dot((WF), vload4((K4), (AC_PTR)));                                                     \
  } while (0)

#define MTP_V18_APPLY_F4_M4(WF, K4, AC_PTR, R0, R1, R2, R3)                                        \
  do {                                                                                             \
    (R0) += dot((WF), vload4((K4), (AC_PTR)));                                                     \
    (R1) += dot((WF), vload4((K4), (AC_PTR) + _o1));                                               \
    (R2) += dot((WF), vload4((K4), (AC_PTR) + _o2));                                               \
    (R3) += dot((WF), vload4((K4), (AC_PTR) + _o3));                                               \
  } while (0)

#define MTP_V18_APPLY_F4_M8(WF, K4, AC_PTR, R0, R1, R2, R3, R4, R5, R6, R7)                        \
  do {                                                                                             \
    (R0) += dot((WF), vload4((K4), (AC_PTR)));                                                     \
    (R1) += dot((WF), vload4((K4), (AC_PTR) + _o1));                                               \
    (R2) += dot((WF), vload4((K4), (AC_PTR) + _o2));                                               \
    (R3) += dot((WF), vload4((K4), (AC_PTR) + _o3));                                               \
    (R4) += dot((WF), vload4((K4), (AC_PTR) + _o4));                                               \
    (R5) += dot((WF), vload4((K4), (AC_PTR) + _o5));                                               \
    (R6) += dot((WF), vload4((K4), (AC_PTR) + _o6));                                               \
    (R7) += dot((WF), vload4((K4), (AC_PTR) + _o7));                                               \
  } while (0)

#define MTP_V18_APPLY_F4_M12(WF, K4, AC_PTR, R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11)     \
  do {                                                                                             \
    (R0) += dot((WF), vload4((K4), (AC_PTR)));                                                     \
    (R1) += dot((WF), vload4((K4), (AC_PTR) + _o1));                                               \
    (R2) += dot((WF), vload4((K4), (AC_PTR) + _o2));                                               \
    (R3) += dot((WF), vload4((K4), (AC_PTR) + _o3));                                               \
    (R4) += dot((WF), vload4((K4), (AC_PTR) + _o4));                                               \
    (R5) += dot((WF), vload4((K4), (AC_PTR) + _o5));                                               \
    (R6) += dot((WF), vload4((K4), (AC_PTR) + _o6));                                               \
    (R7) += dot((WF), vload4((K4), (AC_PTR) + _o7));                                               \
    (R8) += dot((WF), vload4((K4), (AC_PTR) + _o8));                                               \
    (R9) += dot((WF), vload4((K4), (AC_PTR) + _o9));                                               \
    (R10) += dot((WF), vload4((K4), (AC_PTR) + _o10));                                             \
    (R11) += dot((WF), vload4((K4), (AC_PTR) + _o11));                                             \
  } while (0)

// 8-element even/odd parallel dot_eo_pair fan-outs (W4 / Q4_K / Q5_K / Q6_K).
#define MTP_V18_EO_ONE(QE, QO, K4, PTR, ACC)                                                       \
  {                                                                                                \
    const float4 _xa = vload4((K4), (PTR)), _xb = vload4((K4) + 1u, (PTR));                        \
    (ACC) += dot_eo_pair((QE), (QO), _xa, _xb);                                                    \
  }

#define MTP_V18_APPLY_EO_M1(QE, QO, K4, AC_PTR, R0)                                                \
  do {                                                                                             \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR), (R0))                                               \
  } while (0)

#define MTP_V18_APPLY_EO_M4(QE, QO, K4, AC_PTR, R0, R1, R2, R3)                                    \
  do {                                                                                             \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR), (R0))                                               \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o1, (R1))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o2, (R2))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o3, (R3))                                         \
  } while (0)

#define MTP_V18_APPLY_EO_M8(QE, QO, K4, AC_PTR, R0, R1, R2, R3, R4, R5, R6, R7)                    \
  do {                                                                                             \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR), (R0))                                               \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o1, (R1))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o2, (R2))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o3, (R3))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o4, (R4))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o5, (R5))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o6, (R6))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o7, (R7))                                         \
  } while (0)

#define MTP_V18_APPLY_EO_M12(QE, QO, K4, AC_PTR, R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11) \
  do {                                                                                             \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR), (R0))                                               \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o1, (R1))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o2, (R2))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o3, (R3))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o4, (R4))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o5, (R5))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o6, (R6))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o7, (R7))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o8, (R8))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o9, (R9))                                         \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o10, (R10))                                       \
    MTP_V18_EO_ONE((QE), (QO), (K4), (AC_PTR) + _o11, (R11))                                       \
  } while (0)

// 8-element sequential parallel dot fan-outs (IQ4_XS).
#define MTP_V18_SEQ8_ONE(Q0, Q1, K4, PTR, ACC)                                                     \
  {                                                                                                \
    const float4 _xa = vload4((K4), (PTR)), _xb = vload4((K4) + 1u, (PTR));                        \
    (ACC) += dot((Q0), _xa) + dot((Q1), _xb);                                                      \
  }

#define MTP_V18_APPLY_SEQ8_M1(Q0, Q1, K4, AC_PTR, B0)                                              \
  do {                                                                                             \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR), (B0))                                             \
  } while (0)

#define MTP_V18_APPLY_SEQ8_M4(Q0, Q1, K4, AC_PTR, B0, B1, B2, B3)                                  \
  do {                                                                                             \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR), (B0))                                             \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o1, (B1))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o2, (B2))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o3, (B3))                                       \
  } while (0)

#define MTP_V18_APPLY_SEQ8_M8(Q0, Q1, K4, AC_PTR, B0, B1, B2, B3, B4, B5, B6, B7)                  \
  do {                                                                                             \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR), (B0))                                             \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o1, (B1))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o2, (B2))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o3, (B3))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o4, (B4))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o5, (B5))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o6, (B6))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o7, (B7))                                       \
  } while (0)

#define MTP_V18_APPLY_SEQ8_M12(Q0, Q1, K4, AC_PTR, B0, B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11) \
  do {                                                                                             \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR), (B0))                                             \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o1, (B1))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o2, (B2))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o3, (B3))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o4, (B4))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o5, (B5))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o6, (B6))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o7, (B7))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o8, (B8))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o9, (B9))                                       \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o10, (B10))                                     \
    MTP_V18_SEQ8_ONE((Q0), (Q1), (K4), (AC_PTR) + _o11, (B11))                                     \
  } while (0)

// Scalar tail step helpers (zero local arrays).
#define MTP_V18_SCALAR_STEP_4(WV, K_IDX, AC_PTR, KS, CNT, R0, R1, R2, R3)                          \
  do {                                                                                             \
    __global const float* _sp = (AC_PTR) + (ulong)(K_IDX);                                         \
    (R0) = fma((WV), *_sp, (R0));                                                                  \
    if ((CNT) > 1u) { _sp += (KS); (R1) = fma((WV), *_sp, (R1));                                   \
      if ((CNT) > 2u) { _sp += (KS); (R2) = fma((WV), *_sp, (R2));                                 \
        if ((CNT) > 3u) { _sp += (KS); (R3) = fma((WV), *_sp, (R3)); } } }                         \
  } while (0)

#define MTP_V18_SCALAR_STEP_8(WV, K_IDX, AC_PTR, KS, CNT, R0, R1, R2, R3, R4, R5, R6, R7)          \
  do {                                                                                             \
    __global const float* _sp = (AC_PTR) + (ulong)(K_IDX);                                         \
    (R0) = fma((WV), *_sp, (R0));                                                                  \
    if ((CNT) > 1u) { _sp += (KS); (R1) = fma((WV), *_sp, (R1));                                   \
      if ((CNT) > 2u) { _sp += (KS); (R2) = fma((WV), *_sp, (R2));                                 \
        if ((CNT) > 3u) { _sp += (KS); (R3) = fma((WV), *_sp, (R3));                               \
          if ((CNT) > 4u) { _sp += (KS); (R4) = fma((WV), *_sp, (R4));                             \
            if ((CNT) > 5u) { _sp += (KS); (R5) = fma((WV), *_sp, (R5));                           \
              if ((CNT) > 6u) { _sp += (KS); (R6) = fma((WV), *_sp, (R6));                         \
                if ((CNT) > 7u) { _sp += (KS); (R7) = fma((WV), *_sp, (R7)); } } } } } } }         \
  } while (0)

#define MTP_V18_SCALAR_STEP_12(WV, K_IDX, AC_PTR, KS, CNT,                                         \
                               R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11)                   \
  do {                                                                                             \
    __global const float* _sp = (AC_PTR) + (ulong)(K_IDX);                                         \
    (R0) = fma((WV), *_sp, (R0));                                                                  \
    if ((CNT) > 1u) { _sp += (KS); (R1) = fma((WV), *_sp, (R1));                                   \
      if ((CNT) > 2u) { _sp += (KS); (R2) = fma((WV), *_sp, (R2));                                 \
        if ((CNT) > 3u) { _sp += (KS); (R3) = fma((WV), *_sp, (R3));                               \
          if ((CNT) > 4u) { _sp += (KS); (R4) = fma((WV), *_sp, (R4));                             \
            if ((CNT) > 5u) { _sp += (KS); (R5) = fma((WV), *_sp, (R5));                           \
              if ((CNT) > 6u) { _sp += (KS); (R6) = fma((WV), *_sp, (R6));                         \
                if ((CNT) > 7u) { _sp += (KS); (R7) = fma((WV), *_sp, (R7));                       \
                  if ((CNT) > 8u) { _sp += (KS); (R8) = fma((WV), *_sp, (R8));                     \
                    if ((CNT) > 9u) { _sp += (KS); (R9) = fma((WV), *_sp, (R9));                   \
                      if ((CNT) > 10u) { _sp += (KS); (R10) = fma((WV), *_sp, (R10));              \
                        if ((CNT) > 11u) { _sp += (KS); (R11) = fma((WV), *_sp, (R11)); } } } } } } } } } } } \
  } while (0)

// ============================================================================
// Epilogue Reductions (M<=4, M<=8, M<=12; Identical Reduction Order + Zero-Barrier k_par==1)
// ============================================================================

#define MTP_V18_REDUCE_GROUP4_TO(RED, SG_ID, LANE, LOCAL_NB, K_SLICE, K_PAR, NB_VALID,             \
                                 N_COL, N_MAX, CC_PTR, ROW_BASE, C_GRP, V0, V1, V2, V3)            \
  do {                                                                                             \
    const uint _sbase = (SG_ID) * 32u + (LANE);                                                    \
    (RED)[_sbase + 0u * 8u] = (V0);                                                                \
    if ((C_GRP) > 1u) (RED)[_sbase + 1u * 8u] = (V1);                                              \
    if ((C_GRP) > 2u) (RED)[_sbase + 2u * 8u] = (V2);                                              \
    if ((C_GRP) > 3u) (RED)[_sbase + 3u * 8u] = (V3);                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
    if ((NB_VALID) && (K_SLICE) == 0u && (N_COL) < (N_MAX)) {                                      \
      const uint _b0 = (LOCAL_NB) * (K_PAR) * 32u + (LANE);                                        \
      for (uint _j = 0u; _j < (C_GRP); ++_j) {                                                     \
        float _s = (RED)[_b0 + _j * 8u];                                                           \
        for (uint _k = 1u; _k < (K_PAR); ++_k) _s += (RED)[_b0 + _k * 32u + _j * 8u];              \
        (CC_PTR)[(ulong)((ROW_BASE) + _j) * (ulong)(N_MAX) + (ulong)(N_COL)] = _s;                 \
      }                                                                                            \
    }                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
  } while (0)

#define MTP_V18_REDUCE_STORE_4(RED, SG_ID, LANE, LOCAL_NB, K_SLICE, K_PAR, NB_VALID, N_COL, N_MAX, \
                               CC_PTR, CNT, R0, R1, R2, R3)                                        \
  do {                                                                                             \
    if ((K_PAR) == 1u) {                                                                           \
      if ((NB_VALID) && (N_COL) < (N_MAX)) {                                                       \
        if ((CNT) > 0u) (CC_PTR)[0ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R0);                    \
        if ((CNT) > 1u) (CC_PTR)[1ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R1);                    \
        if ((CNT) > 2u) (CC_PTR)[2ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R2);                    \
        if ((CNT) > 3u) (CC_PTR)[3ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R3);                    \
      }                                                                                            \
    } else {                                                                                       \
      MTP_V18_REDUCE_GROUP4_TO(RED, SG_ID, LANE, LOCAL_NB, K_SLICE, K_PAR, NB_VALID,               \
                               N_COL, N_MAX, CC_PTR, 0u, (CNT), R0, R1, R2, R3);                   \
    }                                                                                              \
  } while (0)

#define MTP_V18_REDUCE_STORE_8(RED, SG_ID, LANE, LOCAL_NB, K_SLICE, K_PAR, NB_VALID, N_COL, N_MAX, \
                               CC_PTR, CNT, R0, R1, R2, R3, R4, R5, R6, R7)                        \
  do {                                                                                             \
    if ((K_PAR) == 1u) {                                                                           \
      if ((NB_VALID) && (N_COL) < (N_MAX)) {                                                       \
        if ((CNT) > 0u) (CC_PTR)[0ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R0);                    \
        if ((CNT) > 1u) (CC_PTR)[1ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R1);                    \
        if ((CNT) > 2u) (CC_PTR)[2ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R2);                    \
        if ((CNT) > 3u) (CC_PTR)[3ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R3);                    \
        if ((CNT) > 4u) (CC_PTR)[4ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R4);                    \
        if ((CNT) > 5u) (CC_PTR)[5ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R5);                    \
        if ((CNT) > 6u) (CC_PTR)[6ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R6);                    \
        if ((CNT) > 7u) (CC_PTR)[7ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R7);                    \
      }                                                                                            \
    } else {                                                                                       \
      const uint _c_lo = min(4u, (CNT));                                                           \
      MTP_V18_REDUCE_GROUP4_TO(RED, SG_ID, LANE, LOCAL_NB, K_SLICE, K_PAR, NB_VALID,               \
                               N_COL, N_MAX, CC_PTR, 0u, _c_lo, R0, R1, R2, R3);                   \
      if ((CNT) > 4u) {                                                                            \
        const uint _c_hi = (CNT) - 4u;                                                             \
        MTP_V18_REDUCE_GROUP4_TO(RED, SG_ID, LANE, LOCAL_NB, K_SLICE, K_PAR, NB_VALID,             \
                                 N_COL, N_MAX, CC_PTR, 4u, _c_hi, R4, R5, R6, R7);                 \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_REDUCE_STORE_12(RED, SG_ID, LANE, LOCAL_NB, K_SLICE, K_PAR, NB_VALID, N_COL, N_MAX,\
                                CC_PTR, CNT, R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11)     \
  do {                                                                                             \
    if ((K_PAR) == 1u) {                                                                           \
      if ((NB_VALID) && (N_COL) < (N_MAX)) {                                                       \
        if ((CNT) > 0u) (CC_PTR)[0ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R0);                    \
        if ((CNT) > 1u) (CC_PTR)[1ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R1);                    \
        if ((CNT) > 2u) (CC_PTR)[2ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R2);                    \
        if ((CNT) > 3u) (CC_PTR)[3ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R3);                    \
        if ((CNT) > 4u) (CC_PTR)[4ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R4);                    \
        if ((CNT) > 5u) (CC_PTR)[5ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R5);                    \
        if ((CNT) > 6u) (CC_PTR)[6ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R6);                    \
        if ((CNT) > 7u) (CC_PTR)[7ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R7);                    \
        if ((CNT) > 8u) (CC_PTR)[8ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R8);                    \
        if ((CNT) > 9u) (CC_PTR)[9ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R9);                    \
        if ((CNT) > 10u) (CC_PTR)[10ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R10);                 \
        if ((CNT) > 11u) (CC_PTR)[11ul * (ulong)(N_MAX) + (ulong)(N_COL)] = (R11);                 \
      }                                                                                            \
    } else {                                                                                       \
      const uint _c0 = min(4u, (CNT));                                                             \
      MTP_V18_REDUCE_GROUP4_TO(RED, SG_ID, LANE, LOCAL_NB, K_SLICE, K_PAR, NB_VALID,               \
                               N_COL, N_MAX, CC_PTR, 0u, _c0, R0, R1, R2, R3);                     \
      if ((CNT) > 4u) {                                                                            \
        const uint _c1 = min(4u, (CNT) - 4u);                                                      \
        MTP_V18_REDUCE_GROUP4_TO(RED, SG_ID, LANE, LOCAL_NB, K_SLICE, K_PAR, NB_VALID,             \
                                 N_COL, N_MAX, CC_PTR, 4u, _c1, R4, R5, R6, R7);                   \
      }                                                                                            \
      if ((CNT) > 8u) {                                                                            \
        const uint _c2 = (CNT) - 8u;                                                               \
        MTP_V18_REDUCE_GROUP4_TO(RED, SG_ID, LANE, LOCAL_NB, K_SLICE, K_PAR, NB_VALID,             \
                                 N_COL, N_MAX, CC_PTR, 8u, _c2, R8, R9, R10, R11);                 \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// ============================================================================
// 1. FP16_XE Dense Small-M (Single-Buffered Low-GRF M<=4 / M<=8 / M<=12)
// ============================================================================

#define MTP_V18_FP16_BLK16_M1(WV, KB, AC_PTR, R0)                                                  \
  do {                                                                                             \
    const uint _k4 = (KB) << 2;                                                                    \
    { const float2 _a = convert_float2(as_half2((WV).s0)), _b = convert_float2(as_half2((WV).s1)); \
      MTP_V18_APPLY_F4_M1(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 0u, (AC_PTR), R0); }           \
    { const float2 _a = convert_float2(as_half2((WV).s2)), _b = convert_float2(as_half2((WV).s3)); \
      MTP_V18_APPLY_F4_M1(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 1u, (AC_PTR), R0); }           \
    { const float2 _a = convert_float2(as_half2((WV).s4)), _b = convert_float2(as_half2((WV).s5)); \
      MTP_V18_APPLY_F4_M1(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 2u, (AC_PTR), R0); }           \
    { const float2 _a = convert_float2(as_half2((WV).s6)), _b = convert_float2(as_half2((WV).s7)); \
      MTP_V18_APPLY_F4_M1(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 3u, (AC_PTR), R0); }           \
  } while (0)

#define MTP_V18_FP16_BLK16_M4(WV, KB, AC_PTR, R0, R1, R2, R3)                                      \
  do {                                                                                             \
    const uint _k4 = (KB) << 2;                                                                    \
    { const float2 _a = convert_float2(as_half2((WV).s0)), _b = convert_float2(as_half2((WV).s1)); \
      MTP_V18_APPLY_F4_M4(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 0u, (AC_PTR), R0, R1, R2, R3); } \
    { const float2 _a = convert_float2(as_half2((WV).s2)), _b = convert_float2(as_half2((WV).s3)); \
      MTP_V18_APPLY_F4_M4(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 1u, (AC_PTR), R0, R1, R2, R3); } \
    { const float2 _a = convert_float2(as_half2((WV).s4)), _b = convert_float2(as_half2((WV).s5)); \
      MTP_V18_APPLY_F4_M4(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 2u, (AC_PTR), R0, R1, R2, R3); } \
    { const float2 _a = convert_float2(as_half2((WV).s6)), _b = convert_float2(as_half2((WV).s7)); \
      MTP_V18_APPLY_F4_M4(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 3u, (AC_PTR), R0, R1, R2, R3); } \
  } while (0)

#define MTP_V18_FP16_BLK16_M8(WV, KB, AC_PTR, R0, R1, R2, R3, R4, R5, R6, R7)                      \
  do {                                                                                             \
    const uint _k4 = (KB) << 2;                                                                    \
    { const float2 _a = convert_float2(as_half2((WV).s0)), _b = convert_float2(as_half2((WV).s1)); \
      MTP_V18_APPLY_F4_M8(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 0u, (AC_PTR),                  \
                          R0, R1, R2, R3, R4, R5, R6, R7); }                                       \
    { const float2 _a = convert_float2(as_half2((WV).s2)), _b = convert_float2(as_half2((WV).s3)); \
      MTP_V18_APPLY_F4_M8(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 1u, (AC_PTR),                  \
                          R0, R1, R2, R3, R4, R5, R6, R7); }                                       \
    { const float2 _a = convert_float2(as_half2((WV).s4)), _b = convert_float2(as_half2((WV).s5)); \
      MTP_V18_APPLY_F4_M8(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 2u, (AC_PTR),                  \
                          R0, R1, R2, R3, R4, R5, R6, R7); }                                       \
    { const float2 _a = convert_float2(as_half2((WV).s6)), _b = convert_float2(as_half2((WV).s7)); \
      MTP_V18_APPLY_F4_M8(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 3u, (AC_PTR),                  \
                          R0, R1, R2, R3, R4, R5, R6, R7); }                                       \
  } while (0)

#define MTP_V18_FP16_BLK16_M12(WV, KB, AC_PTR, R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11)   \
  do {                                                                                             \
    const uint _k4 = (KB) << 2;                                                                    \
    { const float2 _a = convert_float2(as_half2((WV).s0)), _b = convert_float2(as_half2((WV).s1)); \
      MTP_V18_APPLY_F4_M12(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 0u, (AC_PTR),                 \
                           R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11); }                    \
    { const float2 _a = convert_float2(as_half2((WV).s2)), _b = convert_float2(as_half2((WV).s3)); \
      MTP_V18_APPLY_F4_M12(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 1u, (AC_PTR),                 \
                           R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11); }                    \
    { const float2 _a = convert_float2(as_half2((WV).s4)), _b = convert_float2(as_half2((WV).s5)); \
      MTP_V18_APPLY_F4_M12(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 2u, (AC_PTR),                 \
                           R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11); }                    \
    { const float2 _a = convert_float2(as_half2((WV).s6)), _b = convert_float2(as_half2((WV).s7)); \
      MTP_V18_APPLY_F4_M12(MTP_V18_F4(_a.x, _a.y, _b.x, _b.y), _k4 + 3u, (AC_PTR),                 \
                           R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11); }                    \
  } while (0)

#define MTP_V18_FP16_M4_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM, K_SLICE, K_PAR,          \
                             R0, R1, R2, R3)                                                       \
  do {                                                                                             \
    (void)(LANE);                                                                                  \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _kb16_stride = (((K_DIM) + 15u) & ~15u) >> 4;                                     \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb16_stride) * 64ul;              \
      const uint _full_kb16 = (K_DIM) >> 4;                                                        \
      const uint _act_kb16 = ((K_DIM) + 15u) >> 4;                                                 \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb16; _kb += (K_PAR)) {                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_FP16_BLK16_M1(_w, _kb, (AC_PTR), R0);                                            \
        }                                                                                          \
      } else {                                                                                     \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb16; _kb += (K_PAR)) {                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_FP16_BLK16_M4(_w, _kb, (AC_PTR), R0, R1, R2, R3);                                \
        }                                                                                          \
      }                                                                                            \
      if ((K_SLICE) == 0u && _act_kb16 > _full_kb16) {                                             \
        const uint _kbt = _full_kb16;                                                              \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        const uint8 _w = intel_sub_group_block_read8(_p1 + _kbt * 64u);                            \
        for (uint _u = 0u; _u < 8u; ++_u) {                                                        \
          const uint _k0 = _kbt * 16u + _u * 2u;                                                   \
          const uint _wu = MTP_V18_PICK8(_u, _w.s0, _w.s1, _w.s2, _w.s3, _w.s4, _w.s5, _w.s6, _w.s7); \
          for (uint _hi = 0u; _hi < 2u; ++_hi) {                                                   \
            const uint _k = _k0 + _hi;                                                             \
            if (_k < (K_DIM)) {                                                                    \
              const float _wv = u16_to_f32((ushort)((_hi == 0u) ? (_wu & 0xFFFFu) : (_wu >> 16))); \
              MTP_V18_SCALAR_STEP_4(_wv, _k, (AC_PTR), _ks, (CNT), R0, R1, R2, R3);                \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_FP16_CHUNK8_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM, K_SLICE, K_PAR,      \
                                 R0, R1, R2, R3, R4, R5, R6, R7)                                   \
  do {                                                                                             \
    (void)(LANE);                                                                                  \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _kb16_stride = (((K_DIM) + 15u) & ~15u) >> 4;                                     \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb16_stride) * 64ul;              \
      const uint _full_kb16 = (K_DIM) >> 4;                                                        \
      const uint _act_kb16 = ((K_DIM) + 15u) >> 4;                                                 \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb16; _kb += (K_PAR)) {                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_FP16_BLK16_M1(_w, _kb, (AC_PTR), R0);                                            \
        }                                                                                          \
      } else if ((CNT) <= 4u) {                                                                    \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb16; _kb += (K_PAR)) {                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_FP16_BLK16_M4(_w, _kb, (AC_PTR), R0, R1, R2, R3);                                \
        }                                                                                          \
      } else {                                                                                     \
        MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                         \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb16; _kb += (K_PAR)) {                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_FP16_BLK16_M8(_w, _kb, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);                \
        }                                                                                          \
      }                                                                                            \
      if ((K_SLICE) == 0u && _act_kb16 > _full_kb16) {                                             \
        const uint _kbt = _full_kb16;                                                              \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        const uint8 _w = intel_sub_group_block_read8(_p1 + _kbt * 64u);                            \
        for (uint _u = 0u; _u < 8u; ++_u) {                                                        \
          const uint _k0 = _kbt * 16u + _u * 2u;                                                   \
          const uint _wu = MTP_V18_PICK8(_u, _w.s0, _w.s1, _w.s2, _w.s3, _w.s4, _w.s5, _w.s6, _w.s7); \
          for (uint _hi = 0u; _hi < 2u; ++_hi) {                                                   \
            const uint _k = _k0 + _hi;                                                             \
            if (_k < (K_DIM)) {                                                                    \
              const float _wv = u16_to_f32((ushort)((_hi == 0u) ? (_wu & 0xFFFFu) : (_wu >> 16))); \
              MTP_V18_SCALAR_STEP_8(_wv, _k, (AC_PTR), _ks, (CNT),                                 \
                                    R0, R1, R2, R3, R4, R5, R6, R7);                               \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_FP16_CHUNK12_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM, K_SLICE, K_PAR,     \
                                  R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11)                \
  do {                                                                                             \
    (void)(LANE);                                                                                  \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _kb16_stride = (((K_DIM) + 15u) & ~15u) >> 4;                                     \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb16_stride) * 64ul;              \
      const uint _full_kb16 = (K_DIM) >> 4;                                                        \
      const uint _act_kb16 = ((K_DIM) + 15u) >> 4;                                                 \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb16; _kb += (K_PAR)) {                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_FP16_BLK16_M1(_w, _kb, (AC_PTR), R0);                                            \
        }                                                                                          \
      } else if ((CNT) <= 4u) {                                                                    \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb16; _kb += (K_PAR)) {                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_FP16_BLK16_M4(_w, _kb, (AC_PTR), R0, R1, R2, R3);                                \
        }                                                                                          \
      } else if ((CNT) <= 8u) {                                                                    \
        MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                         \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb16; _kb += (K_PAR)) {                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_FP16_BLK16_M8(_w, _kb, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);                \
        }                                                                                          \
      } else {                                                                                     \
        MTP_V18_DECL_OFF12((CNT), (K_DIM));                                                        \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb16; _kb += (K_PAR)) {                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_FP16_BLK16_M12(_w, _kb, (AC_PTR),                                                \
                                 R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11);                \
        }                                                                                          \
      }                                                                                            \
      if ((K_SLICE) == 0u && _act_kb16 > _full_kb16) {                                             \
        const uint _kbt = _full_kb16;                                                              \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        const uint8 _w = intel_sub_group_block_read8(_p1 + _kbt * 64u);                            \
        for (uint _u = 0u; _u < 8u; ++_u) {                                                        \
          const uint _k0 = _kbt * 16u + _u * 2u;                                                   \
          const uint _wu = MTP_V18_PICK8(_u, _w.s0, _w.s1, _w.s2, _w.s3, _w.s4, _w.s5, _w.s6, _w.s7); \
          for (uint _hi = 0u; _hi < 2u; ++_hi) {                                                   \
            const uint _k = _k0 + _hi;                                                             \
            if (_k < (K_DIM)) {                                                                    \
              const float _wv = u16_to_f32((ushort)((_hi == 0u) ? (_wu & 0xFFFFu) : (_wu >> 16))); \
              MTP_V18_SCALAR_STEP_12(_wv, _k, (AC_PTR), _ks, (CNT),                                \
                                     R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11);            \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// ============================================================================
// 2. W8_XE / Q8_0_XE Dense Small-M (Single-Buffered Low-GRF M<=4 / M<=8 / M<=12)
// ============================================================================

#define MTP_V18_W8_BLK32_M1(WV, SC, KB, AC_PTR, R0)                                                \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    float _b0 = 0.0f;                                                                              \
    float4 _qf;                                                                                    \
    MTP_V18_UNPACK_I8X4((WV).s0, _qf); MTP_V18_APPLY_F4_M1(_qf, _k4 + 0u, (AC_PTR), _b0);          \
    MTP_V18_UNPACK_I8X4((WV).s1, _qf); MTP_V18_APPLY_F4_M1(_qf, _k4 + 1u, (AC_PTR), _b0);          \
    MTP_V18_UNPACK_I8X4((WV).s2, _qf); MTP_V18_APPLY_F4_M1(_qf, _k4 + 2u, (AC_PTR), _b0);          \
    MTP_V18_UNPACK_I8X4((WV).s3, _qf); MTP_V18_APPLY_F4_M1(_qf, _k4 + 3u, (AC_PTR), _b0);          \
    MTP_V18_UNPACK_I8X4((WV).s4, _qf); MTP_V18_APPLY_F4_M1(_qf, _k4 + 4u, (AC_PTR), _b0);          \
    MTP_V18_UNPACK_I8X4((WV).s5, _qf); MTP_V18_APPLY_F4_M1(_qf, _k4 + 5u, (AC_PTR), _b0);          \
    MTP_V18_UNPACK_I8X4((WV).s6, _qf); MTP_V18_APPLY_F4_M1(_qf, _k4 + 6u, (AC_PTR), _b0);          \
    MTP_V18_UNPACK_I8X4((WV).s7, _qf); MTP_V18_APPLY_F4_M1(_qf, _k4 + 7u, (AC_PTR), _b0);          \
    (R0) = fma((SC), _b0, (R0));                                                                   \
  } while (0)

#define MTP_V18_W8_BLK32_M4(WV, SC, KB, AC_PTR, R0, R1, R2, R3)                                    \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                          \
    float4 _qf;                                                                                    \
    MTP_V18_UNPACK_I8X4((WV).s0, _qf); MTP_V18_APPLY_F4_M4(_qf, _k4 + 0u, (AC_PTR), _b0, _b1, _b2, _b3); \
    MTP_V18_UNPACK_I8X4((WV).s1, _qf); MTP_V18_APPLY_F4_M4(_qf, _k4 + 1u, (AC_PTR), _b0, _b1, _b2, _b3); \
    MTP_V18_UNPACK_I8X4((WV).s2, _qf); MTP_V18_APPLY_F4_M4(_qf, _k4 + 2u, (AC_PTR), _b0, _b1, _b2, _b3); \
    MTP_V18_UNPACK_I8X4((WV).s3, _qf); MTP_V18_APPLY_F4_M4(_qf, _k4 + 3u, (AC_PTR), _b0, _b1, _b2, _b3); \
    MTP_V18_UNPACK_I8X4((WV).s4, _qf); MTP_V18_APPLY_F4_M4(_qf, _k4 + 4u, (AC_PTR), _b0, _b1, _b2, _b3); \
    MTP_V18_UNPACK_I8X4((WV).s5, _qf); MTP_V18_APPLY_F4_M4(_qf, _k4 + 5u, (AC_PTR), _b0, _b1, _b2, _b3); \
    MTP_V18_UNPACK_I8X4((WV).s6, _qf); MTP_V18_APPLY_F4_M4(_qf, _k4 + 6u, (AC_PTR), _b0, _b1, _b2, _b3); \
    MTP_V18_UNPACK_I8X4((WV).s7, _qf); MTP_V18_APPLY_F4_M4(_qf, _k4 + 7u, (AC_PTR), _b0, _b1, _b2, _b3); \
    (R0) = fma((SC), _b0, (R0)); (R1) = fma((SC), _b1, (R1));                                      \
    (R2) = fma((SC), _b2, (R2)); (R3) = fma((SC), _b3, (R3));                                      \
  } while (0)

#define MTP_V18_W8_BLK32_M8(WV, SC, KB, AC_PTR, R0, R1, R2, R3, R4, R5, R6, R7)                    \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                          \
    float _b4 = 0.0f, _b5 = 0.0f, _b6 = 0.0f, _b7 = 0.0f;                                          \
    float4 _qf;                                                                                    \
    MTP_V18_UNPACK_I8X4((WV).s0, _qf); MTP_V18_APPLY_F4_M8(_qf, _k4 + 0u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7); \
    MTP_V18_UNPACK_I8X4((WV).s1, _qf); MTP_V18_APPLY_F4_M8(_qf, _k4 + 1u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7); \
    MTP_V18_UNPACK_I8X4((WV).s2, _qf); MTP_V18_APPLY_F4_M8(_qf, _k4 + 2u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7); \
    MTP_V18_UNPACK_I8X4((WV).s3, _qf); MTP_V18_APPLY_F4_M8(_qf, _k4 + 3u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7); \
    MTP_V18_UNPACK_I8X4((WV).s4, _qf); MTP_V18_APPLY_F4_M8(_qf, _k4 + 4u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7); \
    MTP_V18_UNPACK_I8X4((WV).s5, _qf); MTP_V18_APPLY_F4_M8(_qf, _k4 + 5u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7); \
    MTP_V18_UNPACK_I8X4((WV).s6, _qf); MTP_V18_APPLY_F4_M8(_qf, _k4 + 6u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7); \
    MTP_V18_UNPACK_I8X4((WV).s7, _qf); MTP_V18_APPLY_F4_M8(_qf, _k4 + 7u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7); \
    (R0) = fma((SC), _b0, (R0)); (R1) = fma((SC), _b1, (R1));                                      \
    (R2) = fma((SC), _b2, (R2)); (R3) = fma((SC), _b3, (R3));                                      \
    (R4) = fma((SC), _b4, (R4)); (R5) = fma((SC), _b5, (R5));                                      \
    (R6) = fma((SC), _b6, (R6)); (R7) = fma((SC), _b7, (R7));                                      \
  } while (0)

#define MTP_V18_W8_BLK32_M12(WV, SC, KB, AC_PTR, R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11) \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                          \
    float _b4 = 0.0f, _b5 = 0.0f, _b6 = 0.0f, _b7 = 0.0f;                                          \
    float _b8 = 0.0f, _b9 = 0.0f, _b10 = 0.0f, _b11 = 0.0f;                                        \
    float4 _qf;                                                                                    \
    MTP_V18_UNPACK_I8X4((WV).s0, _qf); MTP_V18_APPLY_F4_M12(_qf, _k4 + 0u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _b8, _b9, _b10, _b11); \
    MTP_V18_UNPACK_I8X4((WV).s1, _qf); MTP_V18_APPLY_F4_M12(_qf, _k4 + 1u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _b8, _b9, _b10, _b11); \
    MTP_V18_UNPACK_I8X4((WV).s2, _qf); MTP_V18_APPLY_F4_M12(_qf, _k4 + 2u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _b8, _b9, _b10, _b11); \
    MTP_V18_UNPACK_I8X4((WV).s3, _qf); MTP_V18_APPLY_F4_M12(_qf, _k4 + 3u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _b8, _b9, _b10, _b11); \
    MTP_V18_UNPACK_I8X4((WV).s4, _qf); MTP_V18_APPLY_F4_M12(_qf, _k4 + 4u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _b8, _b9, _b10, _b11); \
    MTP_V18_UNPACK_I8X4((WV).s5, _qf); MTP_V18_APPLY_F4_M12(_qf, _k4 + 5u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _b8, _b9, _b10, _b11); \
    MTP_V18_UNPACK_I8X4((WV).s6, _qf); MTP_V18_APPLY_F4_M12(_qf, _k4 + 6u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _b8, _b9, _b10, _b11); \
    MTP_V18_UNPACK_I8X4((WV).s7, _qf); MTP_V18_APPLY_F4_M12(_qf, _k4 + 7u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _b8, _b9, _b10, _b11); \
    (R0) = fma((SC), _b0, (R0)); (R1) = fma((SC), _b1, (R1));                                      \
    (R2) = fma((SC), _b2, (R2)); (R3) = fma((SC), _b3, (R3));                                      \
    (R4) = fma((SC), _b4, (R4)); (R5) = fma((SC), _b5, (R5));                                      \
    (R6) = fma((SC), _b6, (R6)); (R7) = fma((SC), _b7, (R7));                                      \
    (R8) = fma((SC), _b8, (R8)); (R9) = fma((SC), _b9, (R9));                                      \
    (R10) = fma((SC), _b10, (R10)); (R11) = fma((SC), _b11, (R11));                                \
  } while (0)

#define MTP_V18_W8_M4_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM, GS_SHIFT,                  \
                           K_SLICE, K_PAR, R0, R1, R2, R3)                                         \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _gs = 32u << (GS_SHIFT);                                                          \
      const uint _k_pad = ((K_DIM) + _gs - 1u) & ~(_gs - 1u);                                      \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _num_kg = _kb32 >> (GS_SHIFT);                                                    \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 64ul;                     \
      __global const ushort* _p2 =                                                                 \
          (__global const ushort*)((W_PTR) + (ulong)(NB_CNT) * (ulong)_kb32 * 256ul) +             \
          ((ulong)(NB) * (ulong)_num_kg) * 8ul + (LANE);                                           \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb32; _kb += (K_PAR)) {                             \
          const float _sc = u16_to_f32(_p2[(_kb >> (GS_SHIFT)) * 8u]);                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_W8_BLK32_M1(_w, _sc, _kb, (AC_PTR), R0);                                         \
        }                                                                                          \
      } else {                                                                                     \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb32; _kb += (K_PAR)) {                             \
          const float _sc = u16_to_f32(_p2[(_kb >> (GS_SHIFT)) * 8u]);                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_W8_BLK32_M4(_w, _sc, _kb, (AC_PTR), R0, R1, R2, R3);                             \
        }                                                                                          \
      }                                                                                            \
      if ((K_SLICE) == 0u && _act_kb32 > _full_kb32) {                                             \
        const uint _kbt = _full_kb32;                                                              \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        const float _sc = u16_to_f32(_p2[(_kbt >> (GS_SHIFT)) * 8u]);                              \
        const uint8 _w = intel_sub_group_block_read8(_p1 + _kbt * 64u);                            \
        float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                      \
        for (uint _u = 0u; _u < 8u; ++_u) {                                                        \
          const uint _wu = MTP_V18_PICK8(_u, _w.s0, _w.s1, _w.s2, _w.s3, _w.s4, _w.s5, _w.s6, _w.s7); \
          for (uint _bi = 0u; _bi < 4u; ++_bi) {                                                   \
            const uint _k = _kbt * 32u + _u * 4u + _bi;                                            \
            if (_k < (K_DIM)) {                                                                    \
              const float _qv = (float)(char)((_wu >> (_bi * 8u)) & 0xFFu);                        \
              MTP_V18_SCALAR_STEP_4(_qv, _k, (AC_PTR), _ks, (CNT), _b0, _b1, _b2, _b3);            \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
        (R0) = fma(_sc, _b0, (R0));                                                                \
        if ((CNT) > 1u) (R1) = fma(_sc, _b1, (R1));                                                \
        if ((CNT) > 2u) (R2) = fma(_sc, _b2, (R2));                                                \
        if ((CNT) > 3u) (R3) = fma(_sc, _b3, (R3));                                                \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_W8_CHUNK8_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM, GS_SHIFT,              \
                               K_SLICE, K_PAR, R0, R1, R2, R3, R4, R5, R6, R7)                     \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _gs = 32u << (GS_SHIFT);                                                          \
      const uint _k_pad = ((K_DIM) + _gs - 1u) & ~(_gs - 1u);                                      \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _num_kg = _kb32 >> (GS_SHIFT);                                                    \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 64ul;                     \
      __global const ushort* _p2 =                                                                 \
          (__global const ushort*)((W_PTR) + (ulong)(NB_CNT) * (ulong)_kb32 * 256ul) +             \
          ((ulong)(NB) * (ulong)_num_kg) * 8ul + (LANE);                                           \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb32; _kb += (K_PAR)) {                             \
          const float _sc = u16_to_f32(_p2[(_kb >> (GS_SHIFT)) * 8u]);                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_W8_BLK32_M1(_w, _sc, _kb, (AC_PTR), R0);                                         \
        }                                                                                          \
      } else if ((CNT) <= 4u) {                                                                    \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb32; _kb += (K_PAR)) {                             \
          const float _sc = u16_to_f32(_p2[(_kb >> (GS_SHIFT)) * 8u]);                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_W8_BLK32_M4(_w, _sc, _kb, (AC_PTR), R0, R1, R2, R3);                             \
        }                                                                                          \
      } else {                                                                                     \
        MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                         \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb32; _kb += (K_PAR)) {                             \
          const float _sc = u16_to_f32(_p2[(_kb >> (GS_SHIFT)) * 8u]);                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_W8_BLK32_M8(_w, _sc, _kb, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
        }                                                                                          \
      }                                                                                            \
      if ((K_SLICE) == 0u && _act_kb32 > _full_kb32) {                                             \
        const uint _kbt = _full_kb32;                                                              \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        const float _sc = u16_to_f32(_p2[(_kbt >> (GS_SHIFT)) * 8u]);                              \
        const uint8 _w = intel_sub_group_block_read8(_p1 + _kbt * 64u);                            \
        float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                      \
        float _b4 = 0.0f, _b5 = 0.0f, _b6 = 0.0f, _b7 = 0.0f;                                      \
        for (uint _u = 0u; _u < 8u; ++_u) {                                                        \
          const uint _wu = MTP_V18_PICK8(_u, _w.s0, _w.s1, _w.s2, _w.s3, _w.s4, _w.s5, _w.s6, _w.s7); \
          for (uint _bi = 0u; _bi < 4u; ++_bi) {                                                   \
            const uint _k = _kbt * 32u + _u * 4u + _bi;                                            \
            if (_k < (K_DIM)) {                                                                    \
              const float _qv = (float)(char)((_wu >> (_bi * 8u)) & 0xFFu);                        \
              MTP_V18_SCALAR_STEP_8(_qv, _k, (AC_PTR), _ks, (CNT),                                 \
                                    _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7);                       \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
        (R0) = fma(_sc, _b0, (R0));                                                                \
        if ((CNT) > 1u) (R1) = fma(_sc, _b1, (R1));                                                \
        if ((CNT) > 2u) (R2) = fma(_sc, _b2, (R2));                                                \
        if ((CNT) > 3u) (R3) = fma(_sc, _b3, (R3));                                                \
        if ((CNT) > 4u) (R4) = fma(_sc, _b4, (R4));                                                \
        if ((CNT) > 5u) (R5) = fma(_sc, _b5, (R5));                                                \
        if ((CNT) > 6u) (R6) = fma(_sc, _b6, (R6));                                                \
        if ((CNT) > 7u) (R7) = fma(_sc, _b7, (R7));                                                \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_W8_CHUNK12_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM, GS_SHIFT,             \
                                K_SLICE, K_PAR, R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11)  \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _gs = 32u << (GS_SHIFT);                                                          \
      const uint _k_pad = ((K_DIM) + _gs - 1u) & ~(_gs - 1u);                                      \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _num_kg = _kb32 >> (GS_SHIFT);                                                    \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 64ul;                     \
      __global const ushort* _p2 =                                                                 \
          (__global const ushort*)((W_PTR) + (ulong)(NB_CNT) * (ulong)_kb32 * 256ul) +             \
          ((ulong)(NB) * (ulong)_num_kg) * 8ul + (LANE);                                           \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb32; _kb += (K_PAR)) {                             \
          const float _sc = u16_to_f32(_p2[(_kb >> (GS_SHIFT)) * 8u]);                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_W8_BLK32_M1(_w, _sc, _kb, (AC_PTR), R0);                                         \
        }                                                                                          \
      } else if ((CNT) <= 4u) {                                                                    \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb32; _kb += (K_PAR)) {                             \
          const float _sc = u16_to_f32(_p2[(_kb >> (GS_SHIFT)) * 8u]);                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_W8_BLK32_M4(_w, _sc, _kb, (AC_PTR), R0, R1, R2, R3);                             \
        }                                                                                          \
      } else if ((CNT) <= 8u) {                                                                    \
        MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                         \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb32; _kb += (K_PAR)) {                             \
          const float _sc = u16_to_f32(_p2[(_kb >> (GS_SHIFT)) * 8u]);                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_W8_BLK32_M8(_w, _sc, _kb, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
        }                                                                                          \
      } else {                                                                                     \
        MTP_V18_DECL_OFF12((CNT), (K_DIM));                                                        \
        MTP_V18_NO_UNROLL                                                                          \
        for (uint _kb = (K_SLICE); _kb < _full_kb32; _kb += (K_PAR)) {                             \
          const float _sc = u16_to_f32(_p2[(_kb >> (GS_SHIFT)) * 8u]);                             \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 64u);                           \
          MTP_V18_W8_BLK32_M12(_w, _sc, _kb, (AC_PTR),                                             \
                               R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11);                  \
        }                                                                                          \
      }                                                                                            \
      if ((K_SLICE) == 0u && _act_kb32 > _full_kb32) {                                             \
        const uint _kbt = _full_kb32;                                                              \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        const float _sc = u16_to_f32(_p2[(_kbt >> (GS_SHIFT)) * 8u]);                              \
        const uint8 _w = intel_sub_group_block_read8(_p1 + _kbt * 64u);                            \
        float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                      \
        float _b4 = 0.0f, _b5 = 0.0f, _b6 = 0.0f, _b7 = 0.0f;                                      \
        float _b8 = 0.0f, _b9 = 0.0f, _b10 = 0.0f, _b11 = 0.0f;                                    \
        for (uint _u = 0u; _u < 8u; ++_u) {                                                        \
          const uint _wu = MTP_V18_PICK8(_u, _w.s0, _w.s1, _w.s2, _w.s3, _w.s4, _w.s5, _w.s6, _w.s7); \
          for (uint _bi = 0u; _bi < 4u; ++_bi) {                                                   \
            const uint _k = _kbt * 32u + _u * 4u + _bi;                                            \
            if (_k < (K_DIM)) {                                                                    \
              const float _qv = (float)(char)((_wu >> (_bi * 8u)) & 0xFFu);                        \
              MTP_V18_SCALAR_STEP_12(_qv, _k, (AC_PTR), _ks, (CNT),                                \
                                     _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7,                       \
                                     _b8, _b9, _b10, _b11);                                        \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
        (R0) = fma(_sc, _b0, (R0));                                                                \
        if ((CNT) > 1u) (R1) = fma(_sc, _b1, (R1));                                                \
        if ((CNT) > 2u) (R2) = fma(_sc, _b2, (R2));                                                \
        if ((CNT) > 3u) (R3) = fma(_sc, _b3, (R3));                                                \
        if ((CNT) > 4u) (R4) = fma(_sc, _b4, (R4));                                                \
        if ((CNT) > 5u) (R5) = fma(_sc, _b5, (R5));                                                \
        if ((CNT) > 6u) (R6) = fma(_sc, _b6, (R6));                                                \
        if ((CNT) > 7u) (R7) = fma(_sc, _b7, (R7));                                                \
        if ((CNT) > 8u) (R8) = fma(_sc, _b8, (R8));                                                \
        if ((CNT) > 9u) (R9) = fma(_sc, _b9, (R9));                                                \
        if ((CNT) > 10u) (R10) = fma(_sc, _b10, (R10));                                            \
        if ((CNT) > 11u) (R11) = fma(_sc, _b11, (R11));                                            \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// ============================================================================
// 3. W4_XE & Q4_K_XE Shared Single-Buffered 4-Bit Subblock Helpers
//    w_deq = fma(sc, q, neg_zp) where neg_zp = has_zp ? -zp : -8*sc (or -dm for Q4_K).
//    Hoisted has_zp & gs_shift loops -> zero inner branches, zero _p3 reads in sym mode!
// ============================================================================

#define MTP_V18_U4_SUBBLK32_M1(W0, W1, W2, W3, SC, NZ, KB, AC_PTR, R0)                             \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    const float4 _sc4 = MTP_V18_F4_SPLAT(SC);                                                      \
    const float4 _nz4 = MTP_V18_F4_SPLAT(NZ);                                                      \
    float4 _qe, _qo;                                                                               \
    unpack_nib8_u4((W0), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M1(_qe, _qo, _k4 + 0u, (AC_PTR), R0);                                         \
    unpack_nib8_u4((W1), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M1(_qe, _qo, _k4 + 2u, (AC_PTR), R0);                                         \
    unpack_nib8_u4((W2), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M1(_qe, _qo, _k4 + 4u, (AC_PTR), R0);                                         \
    unpack_nib8_u4((W3), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M1(_qe, _qo, _k4 + 6u, (AC_PTR), R0);                                         \
  } while (0)

#define MTP_V18_U4_SUBBLK32_M4(W0, W1, W2, W3, SC, NZ, KB, AC_PTR, R0, R1, R2, R3)                 \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    const float4 _sc4 = MTP_V18_F4_SPLAT(SC);                                                      \
    const float4 _nz4 = MTP_V18_F4_SPLAT(NZ);                                                      \
    float4 _qe, _qo;                                                                               \
    unpack_nib8_u4((W0), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M4(_qe, _qo, _k4 + 0u, (AC_PTR), R0, R1, R2, R3);                             \
    unpack_nib8_u4((W1), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M4(_qe, _qo, _k4 + 2u, (AC_PTR), R0, R1, R2, R3);                             \
    unpack_nib8_u4((W2), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M4(_qe, _qo, _k4 + 4u, (AC_PTR), R0, R1, R2, R3);                             \
    unpack_nib8_u4((W3), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M4(_qe, _qo, _k4 + 6u, (AC_PTR), R0, R1, R2, R3);                             \
  } while (0)

#define MTP_V18_U4_SUBBLK32_M8(W0, W1, W2, W3, SC, NZ, KB, AC_PTR,                                 \
                               R0, R1, R2, R3, R4, R5, R6, R7)                                     \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    const float4 _sc4 = MTP_V18_F4_SPLAT(SC);                                                      \
    const float4 _nz4 = MTP_V18_F4_SPLAT(NZ);                                                      \
    float4 _qe, _qo;                                                                               \
    unpack_nib8_u4((W0), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M8(_qe, _qo, _k4 + 0u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
    unpack_nib8_u4((W1), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M8(_qe, _qo, _k4 + 2u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
    unpack_nib8_u4((W2), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M8(_qe, _qo, _k4 + 4u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
    unpack_nib8_u4((W3), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M8(_qe, _qo, _k4 + 6u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
  } while (0)

#define MTP_V18_U4_SUBBLK32_M12(W0, W1, W2, W3, SC, NZ, KB, AC_PTR,                                \
                                R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11)                  \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    const float4 _sc4 = MTP_V18_F4_SPLAT(SC);                                                      \
    const float4 _nz4 = MTP_V18_F4_SPLAT(NZ);                                                      \
    float4 _qe, _qo;                                                                               \
    unpack_nib8_u4((W0), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M12(_qe, _qo, _k4 + 0u, (AC_PTR),                                             \
                         R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11);                        \
    unpack_nib8_u4((W1), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M12(_qe, _qo, _k4 + 2u, (AC_PTR),                                             \
                         R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11);                        \
    unpack_nib8_u4((W2), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M12(_qe, _qo, _k4 + 4u, (AC_PTR),                                             \
                         R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11);                        \
    unpack_nib8_u4((W3), &_qe, &_qo); _qe = fma(_qe, _sc4, _nz4); _qo = fma(_qo, _sc4, _nz4);      \
    MTP_V18_APPLY_EO_M12(_qe, _qo, _k4 + 6u, (AC_PTR),                                             \
                         R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11);                        \
  } while (0)

#define MTP_V18_W4_RUN_PAIR_LOOP(SUBBLK, HINT, GS_SHIFT, HZ, LANE, K_SLICE, AC_PTR, ...)           \
  do {                                                                                             \
    if ((GS_SHIFT) == 0u) {                                                                        \
      if ((HZ) == 0u) {                                                                            \
        HINT                                                                                       \
        for (uint _kb = (K_SLICE) << 1; _kb < _pair_end; _kb += _kb_step) {                        \
          const ushort2 _sc2 = intel_sub_group_block_read_us2(_p2 + _kb * 8u);                     \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 32u);                           \
          const float _sc0 = u16_to_f32(_sc2.x), _sc1 = u16_to_f32(_sc2.y);                        \
          SUBBLK(_w.s0, _w.s1, _w.s2, _w.s3, _sc0, -8.0f * _sc0, _kb, (AC_PTR), __VA_ARGS__);      \
          SUBBLK(_w.s4, _w.s5, _w.s6, _w.s7, _sc1, -8.0f * _sc1, _kb + 1u, (AC_PTR), __VA_ARGS__); \
        }                                                                                          \
      } else if ((HZ) == 2u) {                                                                     \
        HINT                                                                                       \
        for (uint _kb = (K_SLICE) << 1; _kb < _pair_end; _kb += _kb_step) {                        \
          const ushort2 _sw2 = intel_sub_group_block_read_us2(_p2 + _kb * 8u);                     \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 32u);                           \
          const float _sc0 = MTP_V18_W4_SW_SCALE(_sw2.x), _sc1 = MTP_V18_W4_SW_SCALE(_sw2.y);      \
          SUBBLK(_w.s0, _w.s1, _w.s2, _w.s3, _sc0, MTP_V18_W4_SW_NZ(_sw2.x, _sc0), _kb, (AC_PTR),  \
                 __VA_ARGS__);                                                                     \
          SUBBLK(_w.s4, _w.s5, _w.s6, _w.s7, _sc1, MTP_V18_W4_SW_NZ(_sw2.y, _sc1), _kb + 1u,       \
                 (AC_PTR), __VA_ARGS__);                                                           \
        }                                                                                          \
      } else {                                                                                     \
        HINT                                                                                       \
        for (uint _kb = (K_SLICE) << 1; _kb < _pair_end; _kb += _kb_step) {                        \
          const ushort2 _sc2 = intel_sub_group_block_read_us2(_p2 + _kb * 8u);                     \
          const ushort2 _zp2 = intel_sub_group_block_read_us2(_p3 + _kb * 8u);                     \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 32u);                           \
          const float _sc0 = u16_to_f32(_sc2.x), _sc1 = u16_to_f32(_sc2.y);                        \
          const float _nz0 = -u16_to_f32(_zp2.x), _nz1 = -u16_to_f32(_zp2.y);                      \
          SUBBLK(_w.s0, _w.s1, _w.s2, _w.s3, _sc0, _nz0, _kb, (AC_PTR), __VA_ARGS__);              \
          SUBBLK(_w.s4, _w.s5, _w.s6, _w.s7, _sc1, _nz1, _kb + 1u, (AC_PTR), __VA_ARGS__);         \
        }                                                                                          \
      }                                                                                            \
    } else {                                                                                       \
      if ((HZ) == 0u) {                                                                            \
        HINT                                                                                       \
        for (uint _kb = (K_SLICE) << 1; _kb < _pair_end; _kb += _kb_step) {                        \
          const float _sc = u16_to_f32(_p2[(_kb >> (GS_SHIFT)) * 8u + (LANE)]);                    \
          const float _nz = -8.0f * _sc;                                                           \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 32u);                           \
          SUBBLK(_w.s0, _w.s1, _w.s2, _w.s3, _sc, _nz, _kb, (AC_PTR), __VA_ARGS__);                \
          SUBBLK(_w.s4, _w.s5, _w.s6, _w.s7, _sc, _nz, _kb + 1u, (AC_PTR), __VA_ARGS__);           \
        }                                                                                          \
      } else if ((HZ) == 2u) {                                                                     \
        HINT                                                                                       \
        for (uint _kb = (K_SLICE) << 1; _kb < _pair_end; _kb += _kb_step) {                        \
          const ushort _sw = _p2[(_kb >> (GS_SHIFT)) * 8u + (LANE)];                               \
          const float _sc = MTP_V18_W4_SW_SCALE(_sw);                                              \
          const float _nz = MTP_V18_W4_SW_NZ(_sw, _sc);                                            \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 32u);                           \
          SUBBLK(_w.s0, _w.s1, _w.s2, _w.s3, _sc, _nz, _kb, (AC_PTR), __VA_ARGS__);                \
          SUBBLK(_w.s4, _w.s5, _w.s6, _w.s7, _sc, _nz, _kb + 1u, (AC_PTR), __VA_ARGS__);           \
        }                                                                                          \
      } else {                                                                                     \
        HINT                                                                                       \
        for (uint _kb = (K_SLICE) << 1; _kb < _pair_end; _kb += _kb_step) {                        \
          const uint _kg8 = (_kb >> (GS_SHIFT)) * 8u + (LANE);                                     \
          const float _sc = u16_to_f32(_p2[_kg8]);                                                 \
          const float _nz = -u16_to_f32(_p3[_kg8]);                                                \
          const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 32u);                           \
          SUBBLK(_w.s0, _w.s1, _w.s2, _w.s3, _sc, _nz, _kb, (AC_PTR), __VA_ARGS__);                \
          SUBBLK(_w.s4, _w.s5, _w.s6, _w.s7, _sc, _nz, _kb + 1u, (AC_PTR), __VA_ARGS__);           \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_W4_M4_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM, GS_SHIFT, HAS_ZP,          \
                           K_SLICE, K_PAR, R0, R1, R2, R3)                                         \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _gs = 32u << (GS_SHIFT);                                                          \
      const uint _k_pad = ((K_DIM) + _gs - 1u) & ~(_gs - 1u);                                      \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _num_kg = _kb32 >> (GS_SHIFT);                                                    \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 128ul;                              \
      const ulong _p2_bytes = (ulong)(NB_CNT) * (ulong)_num_kg * 16ul;                             \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 32ul;                     \
      __global const ushort* _p2 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_num_kg) * 8ul;    \
      __global const ushort* _p3 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes + _p2_bytes) +                              \
          ((ulong)(NB) * (ulong)_num_kg) * 8ul;                                                    \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      const uint _pair_end = _full_kb32 & ~1u;                                                     \
      const uint _kb_step = (K_PAR) << 1;                                                          \
      const uint _hz = (HAS_ZP);                                                                   \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_W4_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M1, MTP_V18_NO_UNROLL, (GS_SHIFT), _hz, (LANE), (K_SLICE),     \
                                 (AC_PTR), R0);                                                    \
      } else {                                                                                     \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_W4_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M4, MTP_V18_NO_UNROLL, (GS_SHIFT), _hz, (LANE), (K_SLICE),     \
                                 (AC_PTR), R0, R1, R2, R3);                                        \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _pair_end; _kbt < _act_kb32; ++_kbt) {                                    \
          const uint _kg8 = (_kbt >> (GS_SHIFT)) * 8u + (LANE);                                    \
          const ushort _sw = _p2[_kg8];                                                            \
          const float _sc = (_hz == 2u) ? MTP_V18_W4_SW_SCALE(_sw) : u16_to_f32(_sw);              \
          const float _nz = (_hz == 2u) ? MTP_V18_W4_SW_NZ(_sw, _sc)                               \
                                        : ((_hz != 0u) ? -u16_to_f32(_p3[_kg8]) : (-8.0f * _sc));  \
          const uint4 _w4 = intel_sub_group_block_read4(_p1 + _kbt * 32u);                         \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_U4_SUBBLK32_M1(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kbt, (AC_PTR), R0);    \
            } else {                                                                               \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_U4_SUBBLK32_M4(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kbt, (AC_PTR),         \
                                     R0, R1, R2, R3);                                              \
            }                                                                                      \
          } else {                                                                                 \
            for (uint _u = 0u; _u < 4u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK4(_u, _w4.x, _w4.y, _w4.z, _w4.w);                      \
              for (uint _nib = 0u; _nib < 8u; ++_nib) {                                            \
                const uint _k = _kbt * 32u + _u * 8u + _nib;                                       \
                if (_k < (K_DIM)) {                                                                \
                  const float _wv = fma(_sc, (float)((_wu >> (_nib * 4u)) & 0xFu), _nz);           \
                  MTP_V18_SCALAR_STEP_4(_wv, _k, (AC_PTR), _ks, (CNT), R0, R1, R2, R3);            \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_W4_CHUNK8_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM, GS_SHIFT, HAS_ZP,      \
                               K_SLICE, K_PAR, R0, R1, R2, R3, R4, R5, R6, R7)                     \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _gs = 32u << (GS_SHIFT);                                                          \
      const uint _k_pad = ((K_DIM) + _gs - 1u) & ~(_gs - 1u);                                      \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _num_kg = _kb32 >> (GS_SHIFT);                                                    \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 128ul;                              \
      const ulong _p2_bytes = (ulong)(NB_CNT) * (ulong)_num_kg * 16ul;                             \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 32ul;                     \
      __global const ushort* _p2 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_num_kg) * 8ul;    \
      __global const ushort* _p3 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes + _p2_bytes) +                              \
          ((ulong)(NB) * (ulong)_num_kg) * 8ul;                                                    \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      const uint _pair_end = _full_kb32 & ~1u;                                                     \
      const uint _kb_step = (K_PAR) << 1;                                                          \
      const uint _hz = (HAS_ZP);                                                                   \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_W4_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M1, MTP_V18_NO_UNROLL, (GS_SHIFT), _hz, (LANE), (K_SLICE),     \
                                 (AC_PTR), R0);                                                    \
      } else if ((CNT) <= 4u) {                                                                    \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_W4_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M4, MTP_V18_NO_UNROLL, (GS_SHIFT), _hz, (LANE), (K_SLICE),     \
                                 (AC_PTR), R0, R1, R2, R3);                                        \
      } else {                                                                                     \
        MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                         \
        MTP_V18_W4_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M8, MTP_V18_NO_UNROLL, (GS_SHIFT), _hz,       \
                                 (LANE), (K_SLICE), (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);     \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _pair_end; _kbt < _act_kb32; ++_kbt) {                                    \
          const uint _kg8 = (_kbt >> (GS_SHIFT)) * 8u + (LANE);                                    \
          const ushort _sw = _p2[_kg8];                                                            \
          const float _sc = (_hz == 2u) ? MTP_V18_W4_SW_SCALE(_sw) : u16_to_f32(_sw);              \
          const float _nz = (_hz == 2u) ? MTP_V18_W4_SW_NZ(_sw, _sc)                               \
                                        : ((_hz != 0u) ? -u16_to_f32(_p3[_kg8]) : (-8.0f * _sc));  \
          const uint4 _w4 = intel_sub_group_block_read4(_p1 + _kbt * 32u);                         \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_U4_SUBBLK32_M1(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kbt, (AC_PTR), R0);    \
            } else if ((CNT) <= 4u) {                                                              \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_U4_SUBBLK32_M4(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kbt, (AC_PTR),         \
                                     R0, R1, R2, R3);                                              \
            } else {                                                                               \
              MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                   \
              MTP_V18_U4_SUBBLK32_M8(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kbt, (AC_PTR),         \
                                     R0, R1, R2, R3, R4, R5, R6, R7);                              \
            }                                                                                      \
          } else {                                                                                 \
            for (uint _u = 0u; _u < 4u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK4(_u, _w4.x, _w4.y, _w4.z, _w4.w);                      \
              for (uint _nib = 0u; _nib < 8u; ++_nib) {                                            \
                const uint _k = _kbt * 32u + _u * 8u + _nib;                                       \
                if (_k < (K_DIM)) {                                                                \
                  const float _wv = fma(_sc, (float)((_wu >> (_nib * 4u)) & 0xFu), _nz);           \
                  MTP_V18_SCALAR_STEP_8(_wv, _k, (AC_PTR), _ks, (CNT),                             \
                                        R0, R1, R2, R3, R4, R5, R6, R7);                           \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_W4_CHUNK12_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM, GS_SHIFT, HAS_ZP,     \
                                K_SLICE, K_PAR, R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11)  \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _gs = 32u << (GS_SHIFT);                                                          \
      const uint _k_pad = ((K_DIM) + _gs - 1u) & ~(_gs - 1u);                                      \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _num_kg = _kb32 >> (GS_SHIFT);                                                    \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 128ul;                              \
      const ulong _p2_bytes = (ulong)(NB_CNT) * (ulong)_num_kg * 16ul;                             \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 32ul;                     \
      __global const ushort* _p2 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_num_kg) * 8ul;    \
      __global const ushort* _p3 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes + _p2_bytes) +                              \
          ((ulong)(NB) * (ulong)_num_kg) * 8ul;                                                    \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      const uint _pair_end = _full_kb32 & ~1u;                                                     \
      const uint _kb_step = (K_PAR) << 1;                                                          \
      const uint _hz = (HAS_ZP);                                                                   \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_W4_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M1, MTP_V18_NO_UNROLL, (GS_SHIFT), _hz, (LANE), (K_SLICE),     \
                                 (AC_PTR), R0);                                                    \
      } else if ((CNT) <= 4u) {                                                                    \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_W4_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M4, MTP_V18_NO_UNROLL, (GS_SHIFT), _hz, (LANE), (K_SLICE),     \
                                 (AC_PTR), R0, R1, R2, R3);                                        \
      } else if ((CNT) <= 8u) {                                                                    \
        MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                         \
        MTP_V18_W4_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M8, MTP_V18_NO_UNROLL, (GS_SHIFT), _hz,       \
                                 (LANE), (K_SLICE), (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);     \
      } else {                                                                                     \
        MTP_V18_DECL_OFF12((CNT), (K_DIM));                                                        \
        MTP_V18_W4_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M12, MTP_V18_NO_UNROLL, (GS_SHIFT), _hz,      \
                                 (LANE), (K_SLICE), (AC_PTR),                                      \
                                 R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11);                \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _pair_end; _kbt < _act_kb32; ++_kbt) {                                    \
          const uint _kg8 = (_kbt >> (GS_SHIFT)) * 8u + (LANE);                                    \
          const ushort _sw = _p2[_kg8];                                                            \
          const float _sc = (_hz == 2u) ? MTP_V18_W4_SW_SCALE(_sw) : u16_to_f32(_sw);              \
          const float _nz = (_hz == 2u) ? MTP_V18_W4_SW_NZ(_sw, _sc)                               \
                                        : ((_hz != 0u) ? -u16_to_f32(_p3[_kg8]) : (-8.0f * _sc));  \
          const uint4 _w4 = intel_sub_group_block_read4(_p1 + _kbt * 32u);                         \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_U4_SUBBLK32_M1(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kbt, (AC_PTR), R0);    \
            } else if ((CNT) <= 4u) {                                                              \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_U4_SUBBLK32_M4(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kbt, (AC_PTR),         \
                                     R0, R1, R2, R3);                                              \
            } else if ((CNT) <= 8u) {                                                              \
              MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                   \
              MTP_V18_U4_SUBBLK32_M8(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kbt, (AC_PTR),         \
                                     R0, R1, R2, R3, R4, R5, R6, R7);                              \
            } else {                                                                               \
              MTP_V18_DECL_OFF12((CNT), (K_DIM));                                                  \
              MTP_V18_U4_SUBBLK32_M12(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kbt, (AC_PTR),        \
                                      R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11);           \
            }                                                                                      \
          } else {                                                                                 \
            for (uint _u = 0u; _u < 4u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK4(_u, _w4.x, _w4.y, _w4.z, _w4.w);                      \
              for (uint _nib = 0u; _nib < 8u; ++_nib) {                                            \
                const uint _k = _kbt * 32u + _u * 8u + _nib;                                       \
                if (_k < (K_DIM)) {                                                                \
                  const float _wv = fma(_sc, (float)((_wu >> (_nib * 4u)) & 0xFu), _nz);           \
                  MTP_V18_SCALAR_STEP_12(_wv, _k, (AC_PTR), _ks, (CNT),                            \
                                         R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11);        \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// ============================================================================
// 4. IQ4_XS_XE Dense Small-M (Single-Buffered Low-GRF M<=4 / M<=8 / M<=12)
// ============================================================================

#define MTP_V18_IQ4_SUBBLK32_M1(W0, W1, W2, W3, DL, KB, AC_PTR, R0)                                \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    float _b0 = 0.0f;                                                                              \
    float4 _q0, _q1;                                                                               \
    unpack_iq4_8((W0), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M1(_q0, _q1, _k4 + 0u, (AC_PTR), _b0);      \
    unpack_iq4_8((W1), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M1(_q0, _q1, _k4 + 2u, (AC_PTR), _b0);      \
    unpack_iq4_8((W2), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M1(_q0, _q1, _k4 + 4u, (AC_PTR), _b0);      \
    unpack_iq4_8((W3), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M1(_q0, _q1, _k4 + 6u, (AC_PTR), _b0);      \
    (R0) = fma((DL), _b0, (R0));                                                                   \
  } while (0)

#define MTP_V18_IQ4_SUBBLK32_M4(W0, W1, W2, W3, DL, KB, AC_PTR, R0, R1, R2, R3)                    \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                          \
    float4 _q0, _q1;                                                                               \
    unpack_iq4_8((W0), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M4(_q0, _q1, _k4 + 0u, (AC_PTR), _b0, _b1, _b2, _b3); \
    unpack_iq4_8((W1), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M4(_q0, _q1, _k4 + 2u, (AC_PTR), _b0, _b1, _b2, _b3); \
    unpack_iq4_8((W2), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M4(_q0, _q1, _k4 + 4u, (AC_PTR), _b0, _b1, _b2, _b3); \
    unpack_iq4_8((W3), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M4(_q0, _q1, _k4 + 6u, (AC_PTR), _b0, _b1, _b2, _b3); \
    (R0) = fma((DL), _b0, (R0)); (R1) = fma((DL), _b1, (R1));                                      \
    (R2) = fma((DL), _b2, (R2)); (R3) = fma((DL), _b3, (R3));                                      \
  } while (0)

#define MTP_V18_IQ4_SUBBLK32_M8(W0, W1, W2, W3, DL, KB, AC_PTR,                                    \
                                R0, R1, R2, R3, R4, R5, R6, R7)                                    \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                          \
    float _b4 = 0.0f, _b5 = 0.0f, _b6 = 0.0f, _b7 = 0.0f;                                          \
    float4 _q0, _q1;                                                                               \
    unpack_iq4_8((W0), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M8(_q0, _q1, _k4 + 0u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7); \
    unpack_iq4_8((W1), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M8(_q0, _q1, _k4 + 2u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7); \
    unpack_iq4_8((W2), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M8(_q0, _q1, _k4 + 4u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7); \
    unpack_iq4_8((W3), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M8(_q0, _q1, _k4 + 6u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7); \
    (R0) = fma((DL), _b0, (R0)); (R1) = fma((DL), _b1, (R1));                                      \
    (R2) = fma((DL), _b2, (R2)); (R3) = fma((DL), _b3, (R3));                                      \
    (R4) = fma((DL), _b4, (R4)); (R5) = fma((DL), _b5, (R5));                                      \
    (R6) = fma((DL), _b6, (R6)); (R7) = fma((DL), _b7, (R7));                                      \
  } while (0)

#define MTP_V18_IQ4_SUBBLK32_M12(W0, W1, W2, W3, DL, KB, AC_PTR,                                   \
                                 R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11)                 \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                          \
    float _b4 = 0.0f, _b5 = 0.0f, _b6 = 0.0f, _b7 = 0.0f;                                          \
    float _b8 = 0.0f, _b9 = 0.0f, _b10 = 0.0f, _b11 = 0.0f;                                        \
    float4 _q0, _q1;                                                                               \
    unpack_iq4_8((W0), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M12(_q0, _q1, _k4 + 0u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _b8, _b9, _b10, _b11); \
    unpack_iq4_8((W1), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M12(_q0, _q1, _k4 + 2u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _b8, _b9, _b10, _b11); \
    unpack_iq4_8((W2), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M12(_q0, _q1, _k4 + 4u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _b8, _b9, _b10, _b11); \
    unpack_iq4_8((W3), &_q0, &_q1); MTP_V18_APPLY_SEQ8_M12(_q0, _q1, _k4 + 6u, (AC_PTR), _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7, _b8, _b9, _b10, _b11); \
    (R0) = fma((DL), _b0, (R0)); (R1) = fma((DL), _b1, (R1));                                      \
    (R2) = fma((DL), _b2, (R2)); (R3) = fma((DL), _b3, (R3));                                      \
    (R4) = fma((DL), _b4, (R4)); (R5) = fma((DL), _b5, (R5));                                      \
    (R6) = fma((DL), _b6, (R6)); (R7) = fma((DL), _b7, (R7));                                      \
    (R8) = fma((DL), _b8, (R8)); (R9) = fma((DL), _b9, (R9));                                      \
    (R10) = fma((DL), _b10, (R10)); (R11) = fma((DL), _b11, (R11));                                \
  } while (0)

#define MTP_V18_IQ4_RUN_PAIR_LOOP(SUBBLK, HINT, K_SLICE, AC_PTR, ...)                              \
  do {                                                                                             \
    uint _cur_sb = 0xFFFFFFFFu;                                                                    \
    float _d = 0.0f;                                                                               \
    HINT                                                                                           \
    for (uint _kb = (K_SLICE) << 1; _kb < _pair_end; _kb += _kb_step) {                            \
      const uint _sb = _kb >> 3;                                                                   \
      if (_sb != _cur_sb) { _cur_sb = _sb; _d = u16_to_f32(_p3[_sb * 8u]); }                       \
      const float _dl0 = _d * (float)_p2[_kb * 8u];                                                \
      const float _dl1 = _d * (float)_p2[(_kb + 1u) * 8u];                                         \
      const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 32u);                               \
      SUBBLK(_w.s0, _w.s1, _w.s2, _w.s3, _dl0, _kb, (AC_PTR), __VA_ARGS__);                        \
      SUBBLK(_w.s4, _w.s5, _w.s6, _w.s7, _dl1, _kb + 1u, (AC_PTR), __VA_ARGS__);                   \
    }                                                                                              \
  } while (0)

#define MTP_V18_IQ4_M4_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM,                           \
                            K_SLICE, K_PAR, R0, R1, R2, R3)                                        \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _k_pad = ((K_DIM) + 255u) & ~255u;                                                \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _kb256 = _k_pad >> 8;                                                             \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 128ul;                              \
      const ulong _p2_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 8ul;                                \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 32ul;                     \
      __global const char* _p2 =                                                                   \
          (__global const char*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_kb32) * 8ul +       \
          (LANE);                                                                                  \
      __global const ushort* _p3 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes + _p2_bytes) +                              \
          ((ulong)(NB) * (ulong)_kb256) * 8ul + (LANE);                                            \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      const uint _pair_end = _full_kb32 & ~1u;                                                     \
      const uint _kb_step = (K_PAR) << 1;                                                          \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_IQ4_RUN_PAIR_LOOP(MTP_V18_IQ4_SUBBLK32_M1, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0);                                                   \
      } else {                                                                                     \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_IQ4_RUN_PAIR_LOOP(MTP_V18_IQ4_SUBBLK32_M4, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0, R1, R2, R3);                                       \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _pair_end; _kbt < _act_kb32; ++_kbt) {                                    \
          const float _dl = u16_to_f32(_p3[(_kbt >> 3) * 8u]) * (float)_p2[_kbt * 8u];             \
          const uint4 _w4 = intel_sub_group_block_read4(_p1 + _kbt * 32u);                         \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_IQ4_SUBBLK32_M1(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kbt, (AC_PTR), R0);        \
            } else {                                                                               \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_IQ4_SUBBLK32_M4(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kbt, (AC_PTR),             \
                                      R0, R1, R2, R3);                                             \
            }                                                                                      \
          } else {                                                                                 \
            float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                  \
            for (uint _u = 0u; _u < 4u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK4(_u, _w4.x, _w4.y, _w4.z, _w4.w);                      \
              for (uint _nib = 0u; _nib < 8u; ++_nib) {                                            \
                const uint _k = _kbt * 32u + _u * 8u + _nib;                                       \
                if (_k < (K_DIM)) {                                                                \
                  const float _qv = mtp_iq4_lookup_reg((_wu >> (_nib * 4u)) & 0xFu);               \
                  MTP_V18_SCALAR_STEP_4(_qv, _k, (AC_PTR), _ks, (CNT), _b0, _b1, _b2, _b3);        \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
            (R0) = fma(_dl, _b0, (R0));                                                            \
            if ((CNT) > 1u) (R1) = fma(_dl, _b1, (R1));                                            \
            if ((CNT) > 2u) (R2) = fma(_dl, _b2, (R2));                                            \
            if ((CNT) > 3u) (R3) = fma(_dl, _b3, (R3));                                            \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_IQ4_CHUNK8_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM,                       \
                                K_SLICE, K_PAR, R0, R1, R2, R3, R4, R5, R6, R7)                    \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _k_pad = ((K_DIM) + 255u) & ~255u;                                                \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _kb256 = _k_pad >> 8;                                                             \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 128ul;                              \
      const ulong _p2_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 8ul;                                \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 32ul;                     \
      __global const char* _p2 =                                                                   \
          (__global const char*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_kb32) * 8ul +       \
          (LANE);                                                                                  \
      __global const ushort* _p3 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes + _p2_bytes) +                              \
          ((ulong)(NB) * (ulong)_kb256) * 8ul + (LANE);                                            \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      const uint _pair_end = _full_kb32 & ~1u;                                                     \
      const uint _kb_step = (K_PAR) << 1;                                                          \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_IQ4_RUN_PAIR_LOOP(MTP_V18_IQ4_SUBBLK32_M1, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0);                                                   \
      } else if ((CNT) <= 4u) {                                                                    \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_IQ4_RUN_PAIR_LOOP(MTP_V18_IQ4_SUBBLK32_M4, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0, R1, R2, R3);                                       \
      } else {                                                                                     \
        MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                         \
        MTP_V18_IQ4_RUN_PAIR_LOOP(MTP_V18_IQ4_SUBBLK32_M8, MTP_V18_NO_UNROLL, (K_SLICE),           \
                                  (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);                       \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _pair_end; _kbt < _act_kb32; ++_kbt) {                                    \
          const float _dl = u16_to_f32(_p3[(_kbt >> 3) * 8u]) * (float)_p2[_kbt * 8u];             \
          const uint4 _w4 = intel_sub_group_block_read4(_p1 + _kbt * 32u);                         \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_IQ4_SUBBLK32_M1(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kbt, (AC_PTR), R0);        \
            } else if ((CNT) <= 4u) {                                                              \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_IQ4_SUBBLK32_M4(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kbt, (AC_PTR),             \
                                      R0, R1, R2, R3);                                             \
            } else {                                                                               \
              MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                   \
              MTP_V18_IQ4_SUBBLK32_M8(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kbt, (AC_PTR),             \
                                      R0, R1, R2, R3, R4, R5, R6, R7);                             \
            }                                                                                      \
          } else {                                                                                 \
            float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                  \
            float _b4 = 0.0f, _b5 = 0.0f, _b6 = 0.0f, _b7 = 0.0f;                                  \
            for (uint _u = 0u; _u < 4u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK4(_u, _w4.x, _w4.y, _w4.z, _w4.w);                      \
              for (uint _nib = 0u; _nib < 8u; ++_nib) {                                            \
                const uint _k = _kbt * 32u + _u * 8u + _nib;                                       \
                if (_k < (K_DIM)) {                                                                \
                  const float _qv = mtp_iq4_lookup_reg((_wu >> (_nib * 4u)) & 0xFu);               \
                  MTP_V18_SCALAR_STEP_8(_qv, _k, (AC_PTR), _ks, (CNT),                             \
                                        _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7);                   \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
            (R0) = fma(_dl, _b0, (R0));                                                            \
            if ((CNT) > 1u) (R1) = fma(_dl, _b1, (R1));                                            \
            if ((CNT) > 2u) (R2) = fma(_dl, _b2, (R2));                                            \
            if ((CNT) > 3u) (R3) = fma(_dl, _b3, (R3));                                            \
            if ((CNT) > 4u) (R4) = fma(_dl, _b4, (R4));                                            \
            if ((CNT) > 5u) (R5) = fma(_dl, _b5, (R5));                                            \
            if ((CNT) > 6u) (R6) = fma(_dl, _b6, (R6));                                            \
            if ((CNT) > 7u) (R7) = fma(_dl, _b7, (R7));                                            \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_IQ4_CHUNK12_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM,                      \
                                 K_SLICE, K_PAR, R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11) \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _k_pad = ((K_DIM) + 255u) & ~255u;                                                \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _kb256 = _k_pad >> 8;                                                             \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 128ul;                              \
      const ulong _p2_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 8ul;                                \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 32ul;                     \
      __global const char* _p2 =                                                                   \
          (__global const char*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_kb32) * 8ul +       \
          (LANE);                                                                                  \
      __global const ushort* _p3 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes + _p2_bytes) +                              \
          ((ulong)(NB) * (ulong)_kb256) * 8ul + (LANE);                                            \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      const uint _pair_end = _full_kb32 & ~1u;                                                     \
      const uint _kb_step = (K_PAR) << 1;                                                          \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_IQ4_RUN_PAIR_LOOP(MTP_V18_IQ4_SUBBLK32_M1, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0);                                                   \
      } else if ((CNT) <= 4u) {                                                                    \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_IQ4_RUN_PAIR_LOOP(MTP_V18_IQ4_SUBBLK32_M4, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0, R1, R2, R3);                                       \
      } else if ((CNT) <= 8u) {                                                                    \
        MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                         \
        MTP_V18_IQ4_RUN_PAIR_LOOP(MTP_V18_IQ4_SUBBLK32_M8, MTP_V18_NO_UNROLL, (K_SLICE),           \
                                  (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);                       \
      } else {                                                                                     \
        MTP_V18_DECL_OFF12((CNT), (K_DIM));                                                        \
        MTP_V18_IQ4_RUN_PAIR_LOOP(MTP_V18_IQ4_SUBBLK32_M12, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11);     \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _pair_end; _kbt < _act_kb32; ++_kbt) {                                    \
          const float _dl = u16_to_f32(_p3[(_kbt >> 3) * 8u]) * (float)_p2[_kbt * 8u];             \
          const uint4 _w4 = intel_sub_group_block_read4(_p1 + _kbt * 32u);                         \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_IQ4_SUBBLK32_M1(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kbt, (AC_PTR), R0);        \
            } else if ((CNT) <= 4u) {                                                              \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_IQ4_SUBBLK32_M4(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kbt, (AC_PTR),             \
                                      R0, R1, R2, R3);                                             \
            } else if ((CNT) <= 8u) {                                                              \
              MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                   \
              MTP_V18_IQ4_SUBBLK32_M8(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kbt, (AC_PTR),             \
                                      R0, R1, R2, R3, R4, R5, R6, R7);                             \
            } else {                                                                               \
              MTP_V18_DECL_OFF12((CNT), (K_DIM));                                                  \
              MTP_V18_IQ4_SUBBLK32_M12(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kbt, (AC_PTR),            \
                                       R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11);          \
            }                                                                                      \
          } else {                                                                                 \
            float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                  \
            float _b4 = 0.0f, _b5 = 0.0f, _b6 = 0.0f, _b7 = 0.0f;                                  \
            float _b8 = 0.0f, _b9 = 0.0f, _b10 = 0.0f, _b11 = 0.0f;                                \
            for (uint _u = 0u; _u < 4u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK4(_u, _w4.x, _w4.y, _w4.z, _w4.w);                      \
              for (uint _nib = 0u; _nib < 8u; ++_nib) {                                            \
                const uint _k = _kbt * 32u + _u * 8u + _nib;                                       \
                if (_k < (K_DIM)) {                                                                \
                  const float _qv = mtp_iq4_lookup_reg((_wu >> (_nib * 4u)) & 0xFu);               \
                  MTP_V18_SCALAR_STEP_12(_qv, _k, (AC_PTR), _ks, (CNT),                            \
                                         _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7,                   \
                                         _b8, _b9, _b10, _b11);                                    \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
            (R0) = fma(_dl, _b0, (R0));                                                            \
            if ((CNT) > 1u) (R1) = fma(_dl, _b1, (R1));                                            \
            if ((CNT) > 2u) (R2) = fma(_dl, _b2, (R2));                                            \
            if ((CNT) > 3u) (R3) = fma(_dl, _b3, (R3));                                            \
            if ((CNT) > 4u) (R4) = fma(_dl, _b4, (R4));                                            \
            if ((CNT) > 5u) (R5) = fma(_dl, _b5, (R5));                                            \
            if ((CNT) > 6u) (R6) = fma(_dl, _b6, (R6));                                            \
            if ((CNT) > 7u) (R7) = fma(_dl, _b7, (R7));                                            \
            if ((CNT) > 8u) (R8) = fma(_dl, _b8, (R8));                                            \
            if ((CNT) > 9u) (R9) = fma(_dl, _b9, (R9));                                            \
            if ((CNT) > 10u) (R10) = fma(_dl, _b10, (R10));                                        \
            if ((CNT) > 11u) (R11) = fma(_dl, _b11, (R11));                                        \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// ============================================================================
// 5. Q4_K_XE Dense Small-M (Single-Buffered Low-GRF M<=4 / M<=8)
// ============================================================================

#define MTP_V18_Q4K_RUN_PAIR_LOOP(SUBBLK, HINT, K_SLICE, AC_PTR, ...)                              \
  do {                                                                                             \
    uint _cur_sb = 0xFFFFFFFFu;                                                                    \
    float _d = 0.0f, _dmin = 0.0f;                                                                 \
    HINT                                                                                           \
    for (uint _kb = (K_SLICE) << 1; _kb < _pair_end; _kb += _kb_step) {                            \
      const uint _sb = _kb >> 3;                                                                   \
      if (_sb != _cur_sb) {                                                                        \
        _cur_sb = _sb;                                                                             \
        const uint _dd = _p3[_sb * 8u];                                                            \
        _d = u16_to_f32((ushort)(_dd & 0xFFFFu));                                                  \
        _dmin = u16_to_f32((ushort)(_dd >> 16));                                                   \
      }                                                                                            \
      const ushort2 _scm = intel_sub_group_block_read_us2(_p2 + _kb * 8u);                         \
      const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 32u);                               \
      const float _ds0 = _d * (float)(_scm.x & 0xFFu);                                             \
      const float _nm0 = -(_dmin * (float)(_scm.x >> 8));                                          \
      const float _ds1 = _d * (float)(_scm.y & 0xFFu);                                             \
      const float _nm1 = -(_dmin * (float)(_scm.y >> 8));                                          \
      SUBBLK(_w.s0, _w.s1, _w.s2, _w.s3, _ds0, _nm0, _kb, (AC_PTR), __VA_ARGS__);                  \
      SUBBLK(_w.s4, _w.s5, _w.s6, _w.s7, _ds1, _nm1, _kb + 1u, (AC_PTR), __VA_ARGS__);             \
    }                                                                                              \
  } while (0)

#define MTP_V18_Q4K_M4_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM,                           \
                            K_SLICE, K_PAR, R0, R1, R2, R3)                                        \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _k_pad = ((K_DIM) + 255u) & ~255u;                                                \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _kb256 = _k_pad >> 8;                                                             \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 128ul;                              \
      const ulong _p2_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 16ul;                               \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 32ul;                     \
      __global const ushort* _p2 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_kb32) * 8ul;      \
      __global const uint* _p3 =                                                                   \
          (__global const uint*)((W_PTR) + _p1_bytes + _p2_bytes) +                                \
          ((ulong)(NB) * (ulong)_kb256) * 8ul + (LANE);                                            \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      const uint _pair_end = _full_kb32 & ~1u;                                                     \
      const uint _kb_step = (K_PAR) << 1;                                                          \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_Q4K_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M1, MTP_V18_NO_UNROLL, (K_SLICE),           \
                                  (AC_PTR), R0);                                                   \
      } else {                                                                                     \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_Q4K_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M4, MTP_V18_NO_UNROLL, (K_SLICE),           \
                                  (AC_PTR), R0, R1, R2, R3);                                       \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _pair_end; _kbt < _act_kb32; ++_kbt) {                                    \
          const uint _dd = _p3[(_kbt >> 3) * 8u];                                                  \
          const float _d = u16_to_f32((ushort)(_dd & 0xFFFFu));                                    \
          const float _dmin = u16_to_f32((ushort)(_dd >> 16));                                     \
          const ushort _scm = _p2[_kbt * 8u + (LANE)];                                             \
          const float _ds = _d * (float)(_scm & 0xFFu);                                            \
          const float _nm = -(_dmin * (float)(_scm >> 8));                                         \
          const uint4 _w4 = intel_sub_group_block_read4(_p1 + _kbt * 32u);                         \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_U4_SUBBLK32_M1(_w4.x, _w4.y, _w4.z, _w4.w, _ds, _nm, _kbt, (AC_PTR), R0);    \
            } else {                                                                               \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_U4_SUBBLK32_M4(_w4.x, _w4.y, _w4.z, _w4.w, _ds, _nm, _kbt, (AC_PTR),         \
                                     R0, R1, R2, R3);                                              \
            }                                                                                      \
          } else {                                                                                 \
            for (uint _u = 0u; _u < 4u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK4(_u, _w4.x, _w4.y, _w4.z, _w4.w);                      \
              for (uint _nib = 0u; _nib < 8u; ++_nib) {                                            \
                const uint _k = _kbt * 32u + _u * 8u + _nib;                                       \
                if (_k < (K_DIM)) {                                                                \
                  const float _wv = fma(_ds, (float)((_wu >> (_nib * 4u)) & 0xFu), _nm);           \
                  MTP_V18_SCALAR_STEP_4(_wv, _k, (AC_PTR), _ks, (CNT), R0, R1, R2, R3);            \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_Q4K_CHUNK8_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM,                       \
                                K_SLICE, K_PAR, R0, R1, R2, R3, R4, R5, R6, R7)                    \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _k_pad = ((K_DIM) + 255u) & ~255u;                                                \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _kb256 = _k_pad >> 8;                                                             \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 128ul;                              \
      const ulong _p2_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 16ul;                               \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 32ul;                     \
      __global const ushort* _p2 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_kb32) * 8ul;      \
      __global const uint* _p3 =                                                                   \
          (__global const uint*)((W_PTR) + _p1_bytes + _p2_bytes) +                                \
          ((ulong)(NB) * (ulong)_kb256) * 8ul + (LANE);                                            \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      const uint _pair_end = _full_kb32 & ~1u;                                                     \
      const uint _kb_step = (K_PAR) << 1;                                                          \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_Q4K_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M1, MTP_V18_NO_UNROLL, (K_SLICE),           \
                                  (AC_PTR), R0);                                                   \
      } else if ((CNT) <= 4u) {                                                                    \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_Q4K_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M4, MTP_V18_NO_UNROLL, (K_SLICE),           \
                                  (AC_PTR), R0, R1, R2, R3);                                       \
      } else {                                                                                     \
        MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                         \
        MTP_V18_Q4K_RUN_PAIR_LOOP(MTP_V18_U4_SUBBLK32_M8, MTP_V18_NO_UNROLL, (K_SLICE),            \
                                  (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);                       \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _pair_end; _kbt < _act_kb32; ++_kbt) {                                    \
          const uint _dd = _p3[(_kbt >> 3) * 8u];                                                  \
          const float _d = u16_to_f32((ushort)(_dd & 0xFFFFu));                                    \
          const float _dmin = u16_to_f32((ushort)(_dd >> 16));                                     \
          const ushort _scm = _p2[_kbt * 8u + (LANE)];                                             \
          const float _ds = _d * (float)(_scm & 0xFFu);                                            \
          const float _nm = -(_dmin * (float)(_scm >> 8));                                         \
          const uint4 _w4 = intel_sub_group_block_read4(_p1 + _kbt * 32u);                         \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_U4_SUBBLK32_M1(_w4.x, _w4.y, _w4.z, _w4.w, _ds, _nm, _kbt, (AC_PTR), R0);    \
            } else if ((CNT) <= 4u) {                                                              \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_U4_SUBBLK32_M4(_w4.x, _w4.y, _w4.z, _w4.w, _ds, _nm, _kbt, (AC_PTR),         \
                                     R0, R1, R2, R3);                                              \
            } else {                                                                               \
              MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                   \
              MTP_V18_U4_SUBBLK32_M8(_w4.x, _w4.y, _w4.z, _w4.w, _ds, _nm, _kbt, (AC_PTR),         \
                                     R0, R1, R2, R3, R4, R5, R6, R7);                              \
            }                                                                                      \
          } else {                                                                                 \
            for (uint _u = 0u; _u < 4u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK4(_u, _w4.x, _w4.y, _w4.z, _w4.w);                      \
              for (uint _nib = 0u; _nib < 8u; ++_nib) {                                            \
                const uint _k = _kbt * 32u + _u * 8u + _nib;                                       \
                if (_k < (K_DIM)) {                                                                \
                  const float _wv = fma(_ds, (float)((_wu >> (_nib * 4u)) & 0xFu), _nm);           \
                  MTP_V18_SCALAR_STEP_8(_wv, _k, (AC_PTR), _ks, (CNT),                             \
                                        R0, R1, R2, R3, R4, R5, R6, R7);                           \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// ============================================================================
// 6. Q5_K_XE Dense Small-M (Single-Buffered Low-GRF M<=4 / M<=8)
// ============================================================================

#define MTP_V18_Q5K_SUBBLK32_M1(W0, W1, W2, W3, HIW, DS, NM, KB, AC_PTR, R0)                       \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    const float4 _ds4 = MTP_V18_F4_SPLAT(DS);                                                      \
    const float4 _nm4 = MTP_V18_F4_SPLAT(NM);                                                      \
    float4 _qe, _qo;                                                                               \
    unpack_q5_8((W0), (HIW) & 0xFFu, &_qe, &_qo);         _qe = fma(_qe, _ds4, _nm4); _qo = fma(_qo, _ds4, _nm4); \
    MTP_V18_APPLY_EO_M1(_qe, _qo, _k4 + 0u, (AC_PTR), R0);                                         \
    unpack_q5_8((W1), ((HIW) >> 8) & 0xFFu, &_qe, &_qo);  _qe = fma(_qe, _ds4, _nm4); _qo = fma(_qo, _ds4, _nm4); \
    MTP_V18_APPLY_EO_M1(_qe, _qo, _k4 + 2u, (AC_PTR), R0);                                         \
    unpack_q5_8((W2), ((HIW) >> 16) & 0xFFu, &_qe, &_qo); _qe = fma(_qe, _ds4, _nm4); _qo = fma(_qo, _ds4, _nm4); \
    MTP_V18_APPLY_EO_M1(_qe, _qo, _k4 + 4u, (AC_PTR), R0);                                         \
    unpack_q5_8((W3), (HIW) >> 24, &_qe, &_qo);           _qe = fma(_qe, _ds4, _nm4); _qo = fma(_qo, _ds4, _nm4); \
    MTP_V18_APPLY_EO_M1(_qe, _qo, _k4 + 6u, (AC_PTR), R0);                                         \
  } while (0)

#define MTP_V18_Q5K_SUBBLK32_M4(W0, W1, W2, W3, HIW, DS, NM, KB, AC_PTR, R0, R1, R2, R3)           \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    const float4 _ds4 = MTP_V18_F4_SPLAT(DS);                                                      \
    const float4 _nm4 = MTP_V18_F4_SPLAT(NM);                                                      \
    float4 _qe, _qo;                                                                               \
    unpack_q5_8((W0), (HIW) & 0xFFu, &_qe, &_qo);         _qe = fma(_qe, _ds4, _nm4); _qo = fma(_qo, _ds4, _nm4); \
    MTP_V18_APPLY_EO_M4(_qe, _qo, _k4 + 0u, (AC_PTR), R0, R1, R2, R3);                             \
    unpack_q5_8((W1), ((HIW) >> 8) & 0xFFu, &_qe, &_qo);  _qe = fma(_qe, _ds4, _nm4); _qo = fma(_qo, _ds4, _nm4); \
    MTP_V18_APPLY_EO_M4(_qe, _qo, _k4 + 2u, (AC_PTR), R0, R1, R2, R3);                             \
    unpack_q5_8((W2), ((HIW) >> 16) & 0xFFu, &_qe, &_qo); _qe = fma(_qe, _ds4, _nm4); _qo = fma(_qo, _ds4, _nm4); \
    MTP_V18_APPLY_EO_M4(_qe, _qo, _k4 + 4u, (AC_PTR), R0, R1, R2, R3);                             \
    unpack_q5_8((W3), (HIW) >> 24, &_qe, &_qo);           _qe = fma(_qe, _ds4, _nm4); _qo = fma(_qo, _ds4, _nm4); \
    MTP_V18_APPLY_EO_M4(_qe, _qo, _k4 + 6u, (AC_PTR), R0, R1, R2, R3);                             \
  } while (0)

#define MTP_V18_Q5K_SUBBLK32_M8(W0, W1, W2, W3, HIW, DS, NM, KB, AC_PTR,                           \
                                R0, R1, R2, R3, R4, R5, R6, R7)                                    \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    const float4 _ds4 = MTP_V18_F4_SPLAT(DS);                                                      \
    const float4 _nm4 = MTP_V18_F4_SPLAT(NM);                                                      \
    float4 _qe, _qo;                                                                               \
    unpack_q5_8((W0), (HIW) & 0xFFu, &_qe, &_qo);         _qe = fma(_qe, _ds4, _nm4); _qo = fma(_qo, _ds4, _nm4); \
    MTP_V18_APPLY_EO_M8(_qe, _qo, _k4 + 0u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
    unpack_q5_8((W1), ((HIW) >> 8) & 0xFFu, &_qe, &_qo);  _qe = fma(_qe, _ds4, _nm4); _qo = fma(_qo, _ds4, _nm4); \
    MTP_V18_APPLY_EO_M8(_qe, _qo, _k4 + 2u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
    unpack_q5_8((W2), ((HIW) >> 16) & 0xFFu, &_qe, &_qo); _qe = fma(_qe, _ds4, _nm4); _qo = fma(_qo, _ds4, _nm4); \
    MTP_V18_APPLY_EO_M8(_qe, _qo, _k4 + 4u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
    unpack_q5_8((W3), (HIW) >> 24, &_qe, &_qo);           _qe = fma(_qe, _ds4, _nm4); _qo = fma(_qo, _ds4, _nm4); \
    MTP_V18_APPLY_EO_M8(_qe, _qo, _k4 + 6u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
  } while (0)

#define MTP_V18_Q5K_RUN_PAIR_LOOP(SUBBLK, HINT, K_SLICE, AC_PTR, ...)                              \
  do {                                                                                             \
    uint _cur_sb = 0xFFFFFFFFu;                                                                    \
    float _d = 0.0f, _dmin = 0.0f;                                                                 \
    HINT                                                                                           \
    for (uint _kb = (K_SLICE) << 1; _kb < _pair_end; _kb += _kb_step) {                            \
      const uint _sb = _kb >> 3;                                                                   \
      if (_sb != _cur_sb) {                                                                        \
        _cur_sb = _sb;                                                                             \
        const uint _dd = _p4[_sb * 8u];                                                            \
        _d = u16_to_f32((ushort)(_dd & 0xFFFFu));                                                  \
        _dmin = u16_to_f32((ushort)(_dd >> 16));                                                   \
      }                                                                                            \
      const ushort2 _scm = intel_sub_group_block_read_us2(_p3 + _kb * 8u);                         \
      const uint2 _hi = intel_sub_group_block_read2(_p2 + _kb * 8u);                               \
      const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 32u);                               \
      const float _ds0 = _d * (float)(_scm.x & 0xFFu);                                             \
      const float _nm0 = -(_dmin * (float)(_scm.x >> 8));                                          \
      const float _ds1 = _d * (float)(_scm.y & 0xFFu);                                             \
      const float _nm1 = -(_dmin * (float)(_scm.y >> 8));                                          \
      SUBBLK(_w.s0, _w.s1, _w.s2, _w.s3, _hi.x, _ds0, _nm0, _kb, (AC_PTR), __VA_ARGS__);           \
      SUBBLK(_w.s4, _w.s5, _w.s6, _w.s7, _hi.y, _ds1, _nm1, _kb + 1u, (AC_PTR), __VA_ARGS__);      \
    }                                                                                              \
  } while (0)

#define MTP_V18_Q5K_M4_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM,                           \
                            K_SLICE, K_PAR, R0, R1, R2, R3)                                        \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _k_pad = ((K_DIM) + 255u) & ~255u;                                                \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _kb256 = _k_pad >> 8;                                                             \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 128ul;                              \
      const ulong _p2_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 32ul;                               \
      const ulong _p3_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 16ul;                               \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 32ul;                     \
      __global const uint* _p2 =                                                                   \
          (__global const uint*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_kb32) * 8ul;        \
      __global const ushort* _p3 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes + _p2_bytes) +                              \
          ((ulong)(NB) * (ulong)_kb32) * 8ul;                                                      \
      __global const uint* _p4 =                                                                   \
          (__global const uint*)((W_PTR) + _p1_bytes + _p2_bytes + _p3_bytes) +                    \
          ((ulong)(NB) * (ulong)_kb256) * 8ul + (LANE);                                            \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      const uint _pair_end = _full_kb32 & ~1u;                                                     \
      const uint _kb_step = (K_PAR) << 1;                                                          \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_Q5K_RUN_PAIR_LOOP(MTP_V18_Q5K_SUBBLK32_M1, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0);                                                   \
      } else {                                                                                     \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_Q5K_RUN_PAIR_LOOP(MTP_V18_Q5K_SUBBLK32_M4, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0, R1, R2, R3);                                       \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _pair_end; _kbt < _act_kb32; ++_kbt) {                                    \
          const uint _dd = _p4[(_kbt >> 3) * 8u];                                                  \
          const float _d = u16_to_f32((ushort)(_dd & 0xFFFFu));                                    \
          const float _dmin = u16_to_f32((ushort)(_dd >> 16));                                     \
          const ushort _scm = _p3[_kbt * 8u + (LANE)];                                             \
          const float _ds = _d * (float)(_scm & 0xFFu);                                            \
          const float _nm = -(_dmin * (float)(_scm >> 8));                                         \
          const uint4 _w4 = intel_sub_group_block_read4(_p1 + _kbt * 32u);                         \
          const uint _hi = intel_sub_group_block_read(_p2 + _kbt * 8u);                            \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_Q5K_SUBBLK32_M1(_w4.x, _w4.y, _w4.z, _w4.w, _hi, _ds, _nm, _kbt, (AC_PTR), R0); \
            } else {                                                                               \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_Q5K_SUBBLK32_M4(_w4.x, _w4.y, _w4.z, _w4.w, _hi, _ds, _nm, _kbt, (AC_PTR),   \
                                      R0, R1, R2, R3);                                             \
            }                                                                                      \
          } else {                                                                                 \
            for (uint _u = 0u; _u < 4u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK4(_u, _w4.x, _w4.y, _w4.z, _w4.w);                      \
              const uint _hb = (_hi >> (_u * 8u)) & 0xFFu;                                         \
              for (uint _nib = 0u; _nib < 8u; ++_nib) {                                            \
                const uint _k = _kbt * 32u + _u * 8u + _nib;                                       \
                if (_k < (K_DIM)) {                                                                \
                  const uint _q = ((_wu >> (_nib * 4u)) & 0xFu) | (((_hb >> _nib) & 1u) << 4);     \
                  const float _wv = fma(_ds, (float)_q, _nm);                                      \
                  MTP_V18_SCALAR_STEP_4(_wv, _k, (AC_PTR), _ks, (CNT), R0, R1, R2, R3);            \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_Q5K_CHUNK8_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM,                       \
                                K_SLICE, K_PAR, R0, R1, R2, R3, R4, R5, R6, R7)                    \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _k_pad = ((K_DIM) + 255u) & ~255u;                                                \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _kb256 = _k_pad >> 8;                                                             \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 128ul;                              \
      const ulong _p2_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 32ul;                               \
      const ulong _p3_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 16ul;                               \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 32ul;                     \
      __global const uint* _p2 =                                                                   \
          (__global const uint*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_kb32) * 8ul;        \
      __global const ushort* _p3 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes + _p2_bytes) +                              \
          ((ulong)(NB) * (ulong)_kb32) * 8ul;                                                      \
      __global const uint* _p4 =                                                                   \
          (__global const uint*)((W_PTR) + _p1_bytes + _p2_bytes + _p3_bytes) +                    \
          ((ulong)(NB) * (ulong)_kb256) * 8ul + (LANE);                                            \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      const uint _pair_end = _full_kb32 & ~1u;                                                     \
      const uint _kb_step = (K_PAR) << 1;                                                          \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_Q5K_RUN_PAIR_LOOP(MTP_V18_Q5K_SUBBLK32_M1, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0);                                                   \
      } else if ((CNT) <= 4u) {                                                                    \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_Q5K_RUN_PAIR_LOOP(MTP_V18_Q5K_SUBBLK32_M4, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0, R1, R2, R3);                                       \
      } else {                                                                                     \
        MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                         \
        MTP_V18_Q5K_RUN_PAIR_LOOP(MTP_V18_Q5K_SUBBLK32_M8, MTP_V18_NO_UNROLL, (K_SLICE),           \
                                  (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);                       \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _pair_end; _kbt < _act_kb32; ++_kbt) {                                    \
          const uint _dd = _p4[(_kbt >> 3) * 8u];                                                  \
          const float _d = u16_to_f32((ushort)(_dd & 0xFFFFu));                                    \
          const float _dmin = u16_to_f32((ushort)(_dd >> 16));                                     \
          const ushort _scm = _p3[_kbt * 8u + (LANE)];                                             \
          const float _ds = _d * (float)(_scm & 0xFFu);                                            \
          const float _nm = -(_dmin * (float)(_scm >> 8));                                         \
          const uint4 _w4 = intel_sub_group_block_read4(_p1 + _kbt * 32u);                         \
          const uint _hi = intel_sub_group_block_read(_p2 + _kbt * 8u);                            \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_Q5K_SUBBLK32_M1(_w4.x, _w4.y, _w4.z, _w4.w, _hi, _ds, _nm, _kbt, (AC_PTR), R0); \
            } else if ((CNT) <= 4u) {                                                              \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_Q5K_SUBBLK32_M4(_w4.x, _w4.y, _w4.z, _w4.w, _hi, _ds, _nm, _kbt, (AC_PTR),   \
                                      R0, R1, R2, R3);                                             \
            } else {                                                                               \
              MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                   \
              MTP_V18_Q5K_SUBBLK32_M8(_w4.x, _w4.y, _w4.z, _w4.w, _hi, _ds, _nm, _kbt, (AC_PTR),   \
                                      R0, R1, R2, R3, R4, R5, R6, R7);                             \
            }                                                                                      \
          } else {                                                                                 \
            for (uint _u = 0u; _u < 4u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK4(_u, _w4.x, _w4.y, _w4.z, _w4.w);                      \
              const uint _hb = (_hi >> (_u * 8u)) & 0xFFu;                                         \
              for (uint _nib = 0u; _nib < 8u; ++_nib) {                                            \
                const uint _k = _kbt * 32u + _u * 8u + _nib;                                       \
                if (_k < (K_DIM)) {                                                                \
                  const uint _q = ((_wu >> (_nib * 4u)) & 0xFu) | (((_hb >> _nib) & 1u) << 4);     \
                  const float _wv = fma(_ds, (float)_q, _nm);                                      \
                  MTP_V18_SCALAR_STEP_8(_wv, _k, (AC_PTR), _ks, (CNT),                             \
                                        R0, R1, R2, R3, R4, R5, R6, R7);                           \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// ============================================================================
// 7. Q6_K_XE Dense Small-M (Single-Buffered Low-GRF M<=4 / M<=8)
// ============================================================================

#define MTP_V18_Q6K_SUBBLK32_M1(W0, W1, W2, W3, C0, C1, DSC0, DSC1, KB, AC_PTR, R0)                \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    const float4 _sc0 = MTP_V18_F4_SPLAT(DSC0), _of0 = MTP_V18_F4_SPLAT(-32.0f * (DSC0));          \
    const float4 _sc1 = MTP_V18_F4_SPLAT(DSC1), _of1 = MTP_V18_F4_SPLAT(-32.0f * (DSC1));          \
    float4 _qe, _qo;                                                                               \
    unpack_q6_8((W0), (C0) & 0xFFFFu, &_qe, &_qo); _qe = fma(_qe, _sc0, _of0); _qo = fma(_qo, _sc0, _of0); \
    MTP_V18_APPLY_EO_M1(_qe, _qo, _k4 + 0u, (AC_PTR), R0);                                         \
    unpack_q6_8((W1), (C0) >> 16, &_qe, &_qo);     _qe = fma(_qe, _sc0, _of0); _qo = fma(_qo, _sc0, _of0); \
    MTP_V18_APPLY_EO_M1(_qe, _qo, _k4 + 2u, (AC_PTR), R0);                                         \
    unpack_q6_8((W2), (C1) & 0xFFFFu, &_qe, &_qo); _qe = fma(_qe, _sc1, _of1); _qo = fma(_qo, _sc1, _of1); \
    MTP_V18_APPLY_EO_M1(_qe, _qo, _k4 + 4u, (AC_PTR), R0);                                         \
    unpack_q6_8((W3), (C1) >> 16, &_qe, &_qo);     _qe = fma(_qe, _sc1, _of1); _qo = fma(_qo, _sc1, _of1); \
    MTP_V18_APPLY_EO_M1(_qe, _qo, _k4 + 6u, (AC_PTR), R0);                                         \
  } while (0)

#define MTP_V18_Q6K_SUBBLK32_M4(W0, W1, W2, W3, C0, C1, DSC0, DSC1, KB, AC_PTR, R0, R1, R2, R3)    \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    const float4 _sc0 = MTP_V18_F4_SPLAT(DSC0), _of0 = MTP_V18_F4_SPLAT(-32.0f * (DSC0));          \
    const float4 _sc1 = MTP_V18_F4_SPLAT(DSC1), _of1 = MTP_V18_F4_SPLAT(-32.0f * (DSC1));          \
    float4 _qe, _qo;                                                                               \
    unpack_q6_8((W0), (C0) & 0xFFFFu, &_qe, &_qo); _qe = fma(_qe, _sc0, _of0); _qo = fma(_qo, _sc0, _of0); \
    MTP_V18_APPLY_EO_M4(_qe, _qo, _k4 + 0u, (AC_PTR), R0, R1, R2, R3);                             \
    unpack_q6_8((W1), (C0) >> 16, &_qe, &_qo);     _qe = fma(_qe, _sc0, _of0); _qo = fma(_qo, _sc0, _of0); \
    MTP_V18_APPLY_EO_M4(_qe, _qo, _k4 + 2u, (AC_PTR), R0, R1, R2, R3);                             \
    unpack_q6_8((W2), (C1) & 0xFFFFu, &_qe, &_qo); _qe = fma(_qe, _sc1, _of1); _qo = fma(_qo, _sc1, _of1); \
    MTP_V18_APPLY_EO_M4(_qe, _qo, _k4 + 4u, (AC_PTR), R0, R1, R2, R3);                             \
    unpack_q6_8((W3), (C1) >> 16, &_qe, &_qo);     _qe = fma(_qe, _sc1, _of1); _qo = fma(_qo, _sc1, _of1); \
    MTP_V18_APPLY_EO_M4(_qe, _qo, _k4 + 6u, (AC_PTR), R0, R1, R2, R3);                             \
  } while (0)

#define MTP_V18_Q6K_SUBBLK32_M8(W0, W1, W2, W3, C0, C1, DSC0, DSC1, KB, AC_PTR,                    \
                                R0, R1, R2, R3, R4, R5, R6, R7)                                    \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    const float4 _sc0 = MTP_V18_F4_SPLAT(DSC0), _of0 = MTP_V18_F4_SPLAT(-32.0f * (DSC0));          \
    const float4 _sc1 = MTP_V18_F4_SPLAT(DSC1), _of1 = MTP_V18_F4_SPLAT(-32.0f * (DSC1));          \
    float4 _qe, _qo;                                                                               \
    unpack_q6_8((W0), (C0) & 0xFFFFu, &_qe, &_qo); _qe = fma(_qe, _sc0, _of0); _qo = fma(_qo, _sc0, _of0); \
    MTP_V18_APPLY_EO_M8(_qe, _qo, _k4 + 0u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
    unpack_q6_8((W1), (C0) >> 16, &_qe, &_qo);     _qe = fma(_qe, _sc0, _of0); _qo = fma(_qo, _sc0, _of0); \
    MTP_V18_APPLY_EO_M8(_qe, _qo, _k4 + 2u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
    unpack_q6_8((W2), (C1) & 0xFFFFu, &_qe, &_qo); _qe = fma(_qe, _sc1, _of1); _qo = fma(_qo, _sc1, _of1); \
    MTP_V18_APPLY_EO_M8(_qe, _qo, _k4 + 4u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
    unpack_q6_8((W3), (C1) >> 16, &_qe, &_qo);     _qe = fma(_qe, _sc1, _of1); _qo = fma(_qo, _sc1, _of1); \
    MTP_V18_APPLY_EO_M8(_qe, _qo, _k4 + 6u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
  } while (0)

#define MTP_V18_Q6K_RUN_PAIR_LOOP(SUBBLK, HINT, K_SLICE, AC_PTR, ...)                              \
  do {                                                                                             \
    uint _cur_sb = 0xFFFFFFFFu;                                                                    \
    float _d = 0.0f;                                                                               \
    HINT                                                                                           \
    for (uint _kb = (K_SLICE) << 1; _kb < _pair_end; _kb += _kb_step) {                            \
      const uint _sb = _kb >> 3;                                                                   \
      if (_sb != _cur_sb) { _cur_sb = _sb; _d = u16_to_f32(_p4[_sb * 8u]); }                       \
      const uint4 _c = intel_sub_group_block_read4(_p2 + _kb * 16u);                               \
      const uint8 _w = intel_sub_group_block_read8(_p1 + _kb * 32u);                               \
      const float _da0 = _d * (float)_p3[(_kb * 2u) * 8u];                                         \
      const float _da1 = _d * (float)_p3[(_kb * 2u + 1u) * 8u];                                    \
      const float _db0 = _d * (float)_p3[(_kb * 2u + 2u) * 8u];                                    \
      const float _db1 = _d * (float)_p3[(_kb * 2u + 3u) * 8u];                                    \
      SUBBLK(_w.s0, _w.s1, _w.s2, _w.s3, _c.x, _c.y, _da0, _da1, _kb, (AC_PTR), __VA_ARGS__);      \
      SUBBLK(_w.s4, _w.s5, _w.s6, _w.s7, _c.z, _c.w, _db0, _db1, _kb + 1u, (AC_PTR), __VA_ARGS__); \
    }                                                                                              \
  } while (0)

#define MTP_V18_Q6K_M4_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM,                           \
                            K_SLICE, K_PAR, R0, R1, R2, R3)                                        \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _k_pad = ((K_DIM) + 255u) & ~255u;                                                \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _kb16 = _k_pad >> 4;                                                              \
      const uint _kb256 = _k_pad >> 8;                                                             \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 128ul;                              \
      const ulong _p2_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 64ul;                               \
      const ulong _p3_bytes = (ulong)(NB_CNT) * (ulong)_kb16 * 8ul;                                \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 32ul;                     \
      __global const uint* _p2 =                                                                   \
          (__global const uint*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_kb32) * 16ul;       \
      __global const char* _p3 =                                                                   \
          (__global const char*)((W_PTR) + _p1_bytes + _p2_bytes) +                                \
          ((ulong)(NB) * (ulong)_kb16) * 8ul + (LANE);                                             \
      __global const ushort* _p4 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes + _p2_bytes + _p3_bytes) +                  \
          ((ulong)(NB) * (ulong)_kb256) * 8ul + (LANE);                                            \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      const uint _pair_end = _full_kb32 & ~1u;                                                     \
      const uint _kb_step = (K_PAR) << 1;                                                          \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_Q6K_RUN_PAIR_LOOP(MTP_V18_Q6K_SUBBLK32_M1, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0);                                                   \
      } else {                                                                                     \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_Q6K_RUN_PAIR_LOOP(MTP_V18_Q6K_SUBBLK32_M4, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0, R1, R2, R3);                                       \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _pair_end; _kbt < _act_kb32; ++_kbt) {                                    \
          const float _d = u16_to_f32(_p4[(_kbt >> 3) * 8u]);                                      \
          const float _dsc0 = _d * (float)_p3[(_kbt * 2u) * 8u];                                   \
          const float _dsc1 = _d * (float)_p3[(_kbt * 2u + 1u) * 8u];                              \
          const uint4 _w4 = intel_sub_group_block_read4(_p1 + _kbt * 32u);                         \
          const uint2 _c2 = intel_sub_group_block_read2(_p2 + _kbt * 16u);                         \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_Q6K_SUBBLK32_M1(_w4.x, _w4.y, _w4.z, _w4.w, _c2.x, _c2.y, _dsc0, _dsc1,      \
                                      _kbt, (AC_PTR), R0);                                         \
            } else {                                                                               \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_Q6K_SUBBLK32_M4(_w4.x, _w4.y, _w4.z, _w4.w, _c2.x, _c2.y, _dsc0, _dsc1,      \
                                      _kbt, (AC_PTR), R0, R1, R2, R3);                             \
            }                                                                                      \
          } else {                                                                                 \
            for (uint _u = 0u; _u < 4u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK4(_u, _w4.x, _w4.y, _w4.z, _w4.w);                      \
              const uint _cw = (_u < 2u) ? _c2.x : _c2.y;                                          \
              const uint _c_base = (_u & 1u) * 8u;                                                 \
              const float _dsc = (_u < 2u) ? _dsc0 : _dsc1;                                        \
              for (uint _nib = 0u; _nib < 8u; ++_nib) {                                            \
                const uint _k = _kbt * 32u + _u * 8u + _nib;                                       \
                if (_k < (K_DIM)) {                                                                \
                  const uint _lo = (_wu >> (_nib * 4u)) & 0xFu;                                    \
                  const uint _hi = (_cw >> ((_c_base + _nib) * 2u)) & 3u;                          \
                  const float _wv = _dsc * (float)((int)(_lo | (_hi << 4)) - 32);                  \
                  MTP_V18_SCALAR_STEP_4(_wv, _k, (AC_PTR), _ks, (CNT), R0, R1, R2, R3);            \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_Q6K_CHUNK8_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM,                       \
                                K_SLICE, K_PAR, R0, R1, R2, R3, R4, R5, R6, R7)                    \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _k_pad = ((K_DIM) + 255u) & ~255u;                                                \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _kb16 = _k_pad >> 4;                                                              \
      const uint _kb256 = _k_pad >> 8;                                                             \
      const ulong _p1_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 128ul;                              \
      const ulong _p2_bytes = (ulong)(NB_CNT) * (ulong)_kb32 * 64ul;                               \
      const ulong _p3_bytes = (ulong)(NB_CNT) * (ulong)_kb16 * 8ul;                                \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 32ul;                     \
      __global const uint* _p2 =                                                                   \
          (__global const uint*)((W_PTR) + _p1_bytes) + ((ulong)(NB) * (ulong)_kb32) * 16ul;       \
      __global const char* _p3 =                                                                   \
          (__global const char*)((W_PTR) + _p1_bytes + _p2_bytes) +                                \
          ((ulong)(NB) * (ulong)_kb16) * 8ul + (LANE);                                             \
      __global const ushort* _p4 =                                                                 \
          (__global const ushort*)((W_PTR) + _p1_bytes + _p2_bytes + _p3_bytes) +                  \
          ((ulong)(NB) * (ulong)_kb256) * 8ul + (LANE);                                            \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      const uint _pair_end = _full_kb32 & ~1u;                                                     \
      const uint _kb_step = (K_PAR) << 1;                                                          \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_Q6K_RUN_PAIR_LOOP(MTP_V18_Q6K_SUBBLK32_M1, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0);                                                   \
      } else if ((CNT) <= 4u) {                                                                    \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_Q6K_RUN_PAIR_LOOP(MTP_V18_Q6K_SUBBLK32_M4, MTP_V18_NO_UNROLL, (K_SLICE),          \
                                  (AC_PTR), R0, R1, R2, R3);                                       \
      } else {                                                                                     \
        MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                         \
        MTP_V18_Q6K_RUN_PAIR_LOOP(MTP_V18_Q6K_SUBBLK32_M8, MTP_V18_NO_UNROLL, (K_SLICE),           \
                                  (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);                       \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _pair_end; _kbt < _act_kb32; ++_kbt) {                                    \
          const float _d = u16_to_f32(_p4[(_kbt >> 3) * 8u]);                                      \
          const float _dsc0 = _d * (float)_p3[(_kbt * 2u) * 8u];                                   \
          const float _dsc1 = _d * (float)_p3[(_kbt * 2u + 1u) * 8u];                              \
          const uint4 _w4 = intel_sub_group_block_read4(_p1 + _kbt * 32u);                         \
          const uint2 _c2 = intel_sub_group_block_read2(_p2 + _kbt * 16u);                         \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_Q6K_SUBBLK32_M1(_w4.x, _w4.y, _w4.z, _w4.w, _c2.x, _c2.y, _dsc0, _dsc1,      \
                                      _kbt, (AC_PTR), R0);                                         \
            } else if ((CNT) <= 4u) {                                                              \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_Q6K_SUBBLK32_M4(_w4.x, _w4.y, _w4.z, _w4.w, _c2.x, _c2.y, _dsc0, _dsc1,      \
                                      _kbt, (AC_PTR), R0, R1, R2, R3);                             \
            } else {                                                                               \
              MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                   \
              MTP_V18_Q6K_SUBBLK32_M8(_w4.x, _w4.y, _w4.z, _w4.w, _c2.x, _c2.y, _dsc0, _dsc1,      \
                                      _kbt, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7);             \
            }                                                                                      \
          } else {                                                                                 \
            for (uint _u = 0u; _u < 4u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK4(_u, _w4.x, _w4.y, _w4.z, _w4.w);                      \
              const uint _cw = (_u < 2u) ? _c2.x : _c2.y;                                          \
              const uint _c_base = (_u & 1u) * 8u;                                                 \
              const float _dsc = (_u < 2u) ? _dsc0 : _dsc1;                                        \
              for (uint _nib = 0u; _nib < 8u; ++_nib) {                                            \
                const uint _k = _kbt * 32u + _u * 8u + _nib;                                       \
                if (_k < (K_DIM)) {                                                                \
                  const uint _lo = (_wu >> (_nib * 4u)) & 0xFu;                                    \
                  const uint _hi = (_cw >> ((_c_base + _nib) * 2u)) & 3u;                          \
                  const float _wv = _dsc * (float)((int)(_lo | (_hi << 4)) - 32);                  \
                  MTP_V18_SCALAR_STEP_8(_wv, _k, (AC_PTR), _ks, (CNT),                             \
                                        R0, R1, R2, R3, R4, R5, R6, R7);                           \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// ============================================================================
// 7b. W6_XE & W5_XE Native Dual-Plane Dense Small-M (Single-Buffered Low-GRF
//     M<=4 / M<=8 / Wide; 0 spills, 0 local arrays, 0 nested __local)
// ============================================================================

#define MTP_V18_PRESCALED_I8_BLK32_M1(WV, SC_Q, NEG_SZ, KB, AC_PTR, R0)                            \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    const float4 _sc4 = MTP_V18_F4_SPLAT(SC_Q), _of4 = MTP_V18_F4_SPLAT(NEG_SZ);                   \
    float4 _qf;                                                                                    \
    MTP_V18_UNPACK_I8X4((WV).s0, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M1(_qf, _k4 + 0u, (AC_PTR), R0); \
    MTP_V18_UNPACK_I8X4((WV).s1, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M1(_qf, _k4 + 1u, (AC_PTR), R0); \
    MTP_V18_UNPACK_I8X4((WV).s2, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M1(_qf, _k4 + 2u, (AC_PTR), R0); \
    MTP_V18_UNPACK_I8X4((WV).s3, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M1(_qf, _k4 + 3u, (AC_PTR), R0); \
    MTP_V18_UNPACK_I8X4((WV).s4, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M1(_qf, _k4 + 4u, (AC_PTR), R0); \
    MTP_V18_UNPACK_I8X4((WV).s5, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M1(_qf, _k4 + 5u, (AC_PTR), R0); \
    MTP_V18_UNPACK_I8X4((WV).s6, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M1(_qf, _k4 + 6u, (AC_PTR), R0); \
    MTP_V18_UNPACK_I8X4((WV).s7, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M1(_qf, _k4 + 7u, (AC_PTR), R0); \
  } while (0)

#define MTP_V18_PRESCALED_I8_BLK32_M4(WV, SC_Q, NEG_SZ, KB, AC_PTR, R0, R1, R2, R3)                \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    const float4 _sc4 = MTP_V18_F4_SPLAT(SC_Q), _of4 = MTP_V18_F4_SPLAT(NEG_SZ);                   \
    float4 _qf;                                                                                    \
    MTP_V18_UNPACK_I8X4((WV).s0, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M4(_qf, _k4 + 0u, (AC_PTR), R0, R1, R2, R3); \
    MTP_V18_UNPACK_I8X4((WV).s1, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M4(_qf, _k4 + 1u, (AC_PTR), R0, R1, R2, R3); \
    MTP_V18_UNPACK_I8X4((WV).s2, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M4(_qf, _k4 + 2u, (AC_PTR), R0, R1, R2, R3); \
    MTP_V18_UNPACK_I8X4((WV).s3, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M4(_qf, _k4 + 3u, (AC_PTR), R0, R1, R2, R3); \
    MTP_V18_UNPACK_I8X4((WV).s4, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M4(_qf, _k4 + 4u, (AC_PTR), R0, R1, R2, R3); \
    MTP_V18_UNPACK_I8X4((WV).s5, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M4(_qf, _k4 + 5u, (AC_PTR), R0, R1, R2, R3); \
    MTP_V18_UNPACK_I8X4((WV).s6, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M4(_qf, _k4 + 6u, (AC_PTR), R0, R1, R2, R3); \
    MTP_V18_UNPACK_I8X4((WV).s7, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M4(_qf, _k4 + 7u, (AC_PTR), R0, R1, R2, R3); \
  } while (0)

#define MTP_V18_PRESCALED_I8_BLK32_M8(WV, SC_Q, NEG_SZ, KB, AC_PTR,                                \
                                      R0, R1, R2, R3, R4, R5, R6, R7)                              \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    const float4 _sc4 = MTP_V18_F4_SPLAT(SC_Q), _of4 = MTP_V18_F4_SPLAT(NEG_SZ);                   \
    float4 _qf;                                                                                    \
    MTP_V18_UNPACK_I8X4((WV).s0, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M8(_qf, _k4 + 0u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7); \
    MTP_V18_UNPACK_I8X4((WV).s1, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M8(_qf, _k4 + 1u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7); \
    MTP_V18_UNPACK_I8X4((WV).s2, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M8(_qf, _k4 + 2u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7); \
    MTP_V18_UNPACK_I8X4((WV).s3, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M8(_qf, _k4 + 3u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7); \
    MTP_V18_UNPACK_I8X4((WV).s4, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M8(_qf, _k4 + 4u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7); \
    MTP_V18_UNPACK_I8X4((WV).s5, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M8(_qf, _k4 + 5u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7); \
    MTP_V18_UNPACK_I8X4((WV).s6, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M8(_qf, _k4 + 6u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7); \
    MTP_V18_UNPACK_I8X4((WV).s7, _qf); _qf = fma(_qf, _sc4, _of4); MTP_V18_APPLY_F4_M8(_qf, _k4 + 7u, (AC_PTR), R0, R1, R2, R3, R4, R5, R6, R7); \
  } while (0)

#define MTP_V18_W6_RUN_LOOP(SUBBLK, HINT, K_SLICE, K_PAR, HAS_ZP, AC_PTR, ...)                     \
  do {                                                                                             \
    HINT                                                                                           \
    for (uint _kb = (K_SLICE); _kb < _full_kb32; _kb += (K_PAR)) {                                 \
      const ushort _sw = _p2[(_kb >> _eff_shift) * 8u];                                            \
      const float _sc = MTP_V18_W6_SCALE(_sw, (HAS_ZP));                                           \
      const float _neg_sz = ((HAS_ZP) != 0u) ? -(_sc * MTP_V18_W6_ZS(_sw, 1u)) : 0.0f;             \
      const uint4 _lo4 = intel_sub_group_block_read4(_p1 + _kb * 48u);                             \
      const uint2 _hi2 = intel_sub_group_block_read2(_p1 + _kb * 48u + 32u);                       \
      uint8 _w;                                                                                    \
      MTP_V18_UNPACK_W6_K32(_lo4, _hi2, _w);                                                       \
      SUBBLK(_w, _sc * 0.25f, _neg_sz, _kb, (AC_PTR), __VA_ARGS__);                                \
    }                                                                                              \
  } while (0)

#define MTP_V18_W6_M4_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM, GS_SHIFT, HAS_ZP,          \
                           K_SLICE, K_PAR, R0, R1, R2, R3)                                         \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _eff_shift = ((GS_SHIFT) != 0u) ? 1u : 0u;                                        \
      const uint _gs = 32u << _eff_shift;                                                          \
      const uint _k_pad = ((K_DIM) + _gs - 1u) & ~(_gs - 1u);                                      \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _num_kg = _kb32 >> _eff_shift;                                                    \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 48ul;                     \
      __global const ushort* _p2 =                                                                 \
          (__global const ushort*)((W_PTR) + (ulong)(NB_CNT) * (ulong)_kb32 * 192ul) +             \
          ((ulong)(NB) * (ulong)_num_kg) * 8ul + (LANE);                                           \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_W6_RUN_LOOP(MTP_V18_PRESCALED_I8_BLK32_M1, MTP_V18_NO_UNROLL,                      \
                            (K_SLICE), (K_PAR), (HAS_ZP), (AC_PTR), R0);                           \
      } else {                                                                                     \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_W6_RUN_LOOP(MTP_V18_PRESCALED_I8_BLK32_M4, MTP_V18_NO_UNROLL,                      \
                            (K_SLICE), (K_PAR), (HAS_ZP), (AC_PTR), R0, R1, R2, R3);               \
      }                                                                                            \
      if ((K_SLICE) == 0u && _act_kb32 > _full_kb32) {                                             \
        const uint _kbt = _full_kb32;                                                              \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        const ushort _sw = _p2[(_kbt >> _eff_shift) * 8u];                                         \
        const float _sc = MTP_V18_W6_SCALE(_sw, (HAS_ZP));                                         \
        const float _sc_q = _sc * 0.25f;                                                           \
        const float _neg_sz = ((HAS_ZP) != 0u) ? -(_sc * MTP_V18_W6_ZS(_sw, 1u)) : 0.0f;           \
        const uint4 _lo4 = intel_sub_group_block_read4(_p1 + _kbt * 48u);                          \
        const uint2 _hi2 = intel_sub_group_block_read2(_p1 + _kbt * 48u + 32u);                    \
        uint8 _w;                                                                                  \
        MTP_V18_UNPACK_W6_K32(_lo4, _hi2, _w);                                                     \
        for (uint _u = 0u; _u < 8u; ++_u) {                                                        \
          const uint _wu = MTP_V18_PICK8(_u, _w.s0, _w.s1, _w.s2, _w.s3, _w.s4, _w.s5, _w.s6, _w.s7); \
          for (uint _bi = 0u; _bi < 4u; ++_bi) {                                                   \
            const uint _k = _kbt * 32u + _u * 4u + _bi;                                            \
            if (_k < (K_DIM)) {                                                                    \
              const float _wv = fma((float)(char)((_wu >> (_bi * 8u)) & 0xFFu), _sc_q, _neg_sz);   \
              MTP_V18_SCALAR_STEP_4(_wv, _k, (AC_PTR), _ks, (CNT), R0, R1, R2, R3);                \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_W6_CHUNK8_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM, GS_SHIFT, HAS_ZP,      \
                               K_SLICE, K_PAR, R0, R1, R2, R3, R4, R5, R6, R7)                     \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _eff_shift = ((GS_SHIFT) != 0u) ? 1u : 0u;                                        \
      const uint _gs = 32u << _eff_shift;                                                          \
      const uint _k_pad = ((K_DIM) + _gs - 1u) & ~(_gs - 1u);                                      \
      const uint _kb32 = _k_pad >> 5;                                                              \
      const uint _num_kg = _kb32 >> _eff_shift;                                                    \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb32) * 48ul;                     \
      __global const ushort* _p2 =                                                                 \
          (__global const ushort*)((W_PTR) + (ulong)(NB_CNT) * (ulong)_kb32 * 192ul) +             \
          ((ulong)(NB) * (ulong)_num_kg) * 8ul + (LANE);                                           \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_W6_RUN_LOOP(MTP_V18_PRESCALED_I8_BLK32_M1, MTP_V18_NO_UNROLL,                      \
                            (K_SLICE), (K_PAR), (HAS_ZP), (AC_PTR), R0);                           \
      } else if ((CNT) <= 4u) {                                                                    \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_W6_RUN_LOOP(MTP_V18_PRESCALED_I8_BLK32_M4, MTP_V18_NO_UNROLL,                      \
                            (K_SLICE), (K_PAR), (HAS_ZP), (AC_PTR), R0, R1, R2, R3);               \
      } else {                                                                                     \
        MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                         \
        MTP_V18_W6_RUN_LOOP(MTP_V18_PRESCALED_I8_BLK32_M8, MTP_V18_NO_UNROLL,                      \
                            (K_SLICE), (K_PAR), (HAS_ZP), (AC_PTR),                                \
                            R0, R1, R2, R3, R4, R5, R6, R7);                                       \
      }                                                                                            \
      if ((K_SLICE) == 0u && _act_kb32 > _full_kb32) {                                             \
        const uint _kbt = _full_kb32;                                                              \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        const ushort _sw = _p2[(_kbt >> _eff_shift) * 8u];                                         \
        const float _sc = MTP_V18_W6_SCALE(_sw, (HAS_ZP));                                         \
        const float _sc_q = _sc * 0.25f;                                                           \
        const float _neg_sz = ((HAS_ZP) != 0u) ? -(_sc * MTP_V18_W6_ZS(_sw, 1u)) : 0.0f;           \
        const uint4 _lo4 = intel_sub_group_block_read4(_p1 + _kbt * 48u);                          \
        const uint2 _hi2 = intel_sub_group_block_read2(_p1 + _kbt * 48u + 32u);                    \
        uint8 _w;                                                                                  \
        MTP_V18_UNPACK_W6_K32(_lo4, _hi2, _w);                                                     \
        for (uint _u = 0u; _u < 8u; ++_u) {                                                        \
          const uint _wu = MTP_V18_PICK8(_u, _w.s0, _w.s1, _w.s2, _w.s3, _w.s4, _w.s5, _w.s6, _w.s7); \
          for (uint _bi = 0u; _bi < 4u; ++_bi) {                                                   \
            const uint _k = _kbt * 32u + _u * 4u + _bi;                                            \
            if (_k < (K_DIM)) {                                                                    \
              const float _wv = fma((float)(char)((_wu >> (_bi * 8u)) & 0xFFu), _sc_q, _neg_sz);   \
              MTP_V18_SCALAR_STEP_8(_wv, _k, (AC_PTR), _ks, (CNT),                                 \
                                    R0, R1, R2, R3, R4, R5, R6, R7);                               \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_W5_RUN_K64_LOOP(SUBBLK, HINT, K_SLICE, K_PAR, HAS_ZP, AC_PTR, ...)                 \
  do {                                                                                             \
    HINT                                                                                           \
    for (uint _k64 = (K_SLICE); _k64 < _full_kb64; _k64 += (K_PAR)) {                              \
      const uint8 _w8 = intel_sub_group_block_read8(_p1 + _k64 * 80u);                             \
      const uint2 _w2 = intel_sub_group_block_read2(_p1 + _k64 * 80u + 64u);                       \
      const uint _kb0 = _k64 << 1;                                                                 \
      const ushort _sw0 = _p2[(_kb0 >> _eff_shift) * 8u];                                          \
      const float _sc0 = MTP_V18_W5_SCALE(_sw0, (HAS_ZP));                                         \
      const float _neg_sz0 = ((HAS_ZP) != 0u) ? -(_sc0 * MTP_V18_W5_ZS(_sw0, 1u)) : 0.0f;          \
      {                                                                                            \
        uint8 _w;                                                                                  \
        MTP_V18_UNPACK_W5_K32(MTP_V18_U4(_w8.s0, _w8.s1, _w8.s2, _w8.s3), _w8.s4, _w);             \
        SUBBLK(_w, _sc0 * 0.125f, _neg_sz0, _kb0, (AC_PTR), __VA_ARGS__);                          \
      }                                                                                            \
      {                                                                                            \
        const ushort _sw1 = (_eff_shift != 0u) ? _sw0 : _p2[(_kb0 + 1u) * 8u];                     \
        const float _sc1 = (_eff_shift != 0u) ? _sc0 : MTP_V18_W5_SCALE(_sw1, (HAS_ZP));           \
        const float _neg_sz1 =                                                                     \
            (_eff_shift != 0u) ? _neg_sz0                                                          \
                               : (((HAS_ZP) != 0u) ? -(_sc1 * MTP_V18_W5_ZS(_sw1, 1u)) : 0.0f);    \
        uint8 _w;                                                                                  \
        MTP_V18_UNPACK_W5_K32(MTP_V18_U4(_w8.s5, _w8.s6, _w8.s7, _w2.x), _w2.y, _w);               \
        SUBBLK(_w, _sc1 * 0.125f, _neg_sz1, _kb0 + 1u, (AC_PTR), __VA_ARGS__);                     \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_W5_M4_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM, GS_SHIFT, HAS_ZP,          \
                           K_SLICE, K_PAR, R0, R1, R2, R3)                                         \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _eff_shift = ((GS_SHIFT) != 0u) ? 1u : 0u;                                        \
      const uint _k_pad = ((K_DIM) + 63u) & ~63u;                                                  \
      const uint _kb64 = _k_pad >> 6;                                                              \
      const uint _num_kg = (_k_pad >> 5) >> _eff_shift;                                            \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb64) * 80ul;                     \
      __global const ushort* _p2 =                                                                 \
          (__global const ushort*)((W_PTR) + (ulong)(NB_CNT) * (ulong)_kb64 * 320ul) +             \
          ((ulong)(NB) * (ulong)_num_kg) * 8ul + (LANE);                                           \
      const uint _full_kb64 = (K_DIM) >> 6;                                                        \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_W5_RUN_K64_LOOP(MTP_V18_PRESCALED_I8_BLK32_M1, MTP_V18_NO_UNROLL,                  \
                                (K_SLICE), (K_PAR), (HAS_ZP), (AC_PTR), R0);                       \
      } else {                                                                                     \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_W5_RUN_K64_LOOP(MTP_V18_PRESCALED_I8_BLK32_M4, MTP_V18_NO_UNROLL,                  \
                                (K_SLICE), (K_PAR), (HAS_ZP), (AC_PTR), R0, R1, R2, R3);           \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _full_kb64 << 1; _kbt < _act_kb32; ++_kbt) {                              \
          __global const uint* _sp = _p1 + (_kbt >> 1) * 80u + (_kbt & 1u) * 40u;                  \
          const uint4 _pv = intel_sub_group_block_read4(_sp);                                      \
          const uint _qv = intel_sub_group_block_read(_sp + 32u);                                  \
          uint8 _w;                                                                                \
          MTP_V18_UNPACK_W5_K32(_pv, _qv, _w);                                                     \
          const ushort _sw = _p2[(_kbt >> _eff_shift) * 8u];                                       \
          const float _sc = MTP_V18_W5_SCALE(_sw, (HAS_ZP));                                       \
          const float _sc_q = _sc * 0.125f;                                                        \
          const float _neg_sz = ((HAS_ZP) != 0u) ? -(_sc * MTP_V18_W5_ZS(_sw, 1u)) : 0.0f;         \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_PRESCALED_I8_BLK32_M1(_w, _sc_q, _neg_sz, _kbt, (AC_PTR), R0);               \
            } else {                                                                               \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_PRESCALED_I8_BLK32_M4(_w, _sc_q, _neg_sz, _kbt, (AC_PTR), R0, R1, R2, R3);   \
            }                                                                                      \
          } else {                                                                                 \
            for (uint _u = 0u; _u < 8u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK8(_u, _w.s0, _w.s1, _w.s2, _w.s3, _w.s4, _w.s5, _w.s6, _w.s7); \
              for (uint _bi = 0u; _bi < 4u; ++_bi) {                                               \
                const uint _k = _kbt * 32u + _u * 4u + _bi;                                        \
                if (_k < (K_DIM)) {                                                                \
                  const float _wv = fma((float)(char)((_wu >> (_bi * 8u)) & 0xFFu), _sc_q, _neg_sz); \
                  MTP_V18_SCALAR_STEP_4(_wv, _k, (AC_PTR), _ks, (CNT), R0, R1, R2, R3);            \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_W5_CHUNK8_BODY(W_PTR, AC_PTR, CNT, NB_CNT, NB, LANE, K_DIM, GS_SHIFT, HAS_ZP,      \
                               K_SLICE, K_PAR, R0, R1, R2, R3, R4, R5, R6, R7)                     \
  do {                                                                                             \
    if ((NB) < (NB_CNT)) {                                                                         \
      const uint _eff_shift = ((GS_SHIFT) != 0u) ? 1u : 0u;                                        \
      const uint _k_pad = ((K_DIM) + 63u) & ~63u;                                                  \
      const uint _kb64 = _k_pad >> 6;                                                              \
      const uint _num_kg = (_k_pad >> 5) >> _eff_shift;                                            \
      __global const uint* _p1 =                                                                   \
          (__global const uint*)(W_PTR) + ((ulong)(NB) * (ulong)_kb64) * 80ul;                     \
      __global const ushort* _p2 =                                                                 \
          (__global const ushort*)((W_PTR) + (ulong)(NB_CNT) * (ulong)_kb64 * 320ul) +             \
          ((ulong)(NB) * (ulong)_num_kg) * 8ul + (LANE);                                           \
      const uint _full_kb64 = (K_DIM) >> 6;                                                        \
      const uint _full_kb32 = (K_DIM) >> 5;                                                        \
      const uint _act_kb32 = ((K_DIM) + 31u) >> 5;                                                 \
      if ((CNT) == 1u) {                                                                           \
        MTP_V18_W5_RUN_K64_LOOP(MTP_V18_PRESCALED_I8_BLK32_M1, MTP_V18_NO_UNROLL,                  \
                                (K_SLICE), (K_PAR), (HAS_ZP), (AC_PTR), R0);                       \
      } else if ((CNT) <= 4u) {                                                                    \
        MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                         \
        MTP_V18_W5_RUN_K64_LOOP(MTP_V18_PRESCALED_I8_BLK32_M4, MTP_V18_NO_UNROLL,                  \
                                (K_SLICE), (K_PAR), (HAS_ZP), (AC_PTR), R0, R1, R2, R3);           \
      } else {                                                                                     \
        MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                         \
        MTP_V18_W5_RUN_K64_LOOP(MTP_V18_PRESCALED_I8_BLK32_M8, MTP_V18_NO_UNROLL,                  \
                                (K_SLICE), (K_PAR), (HAS_ZP), (AC_PTR),                            \
                                R0, R1, R2, R3, R4, R5, R6, R7);                                   \
      }                                                                                            \
      if ((K_SLICE) == 0u) {                                                                       \
        const ulong _ks = (ulong)(K_DIM);                                                          \
        for (uint _kbt = _full_kb64 << 1; _kbt < _act_kb32; ++_kbt) {                              \
          __global const uint* _sp = _p1 + (_kbt >> 1) * 80u + (_kbt & 1u) * 40u;                  \
          const uint4 _pv = intel_sub_group_block_read4(_sp);                                      \
          const uint _qv = intel_sub_group_block_read(_sp + 32u);                                  \
          uint8 _w;                                                                                \
          MTP_V18_UNPACK_W5_K32(_pv, _qv, _w);                                                     \
          const ushort _sw = _p2[(_kbt >> _eff_shift) * 8u];                                       \
          const float _sc = MTP_V18_W5_SCALE(_sw, (HAS_ZP));                                       \
          const float _sc_q = _sc * 0.125f;                                                        \
          const float _neg_sz = ((HAS_ZP) != 0u) ? -(_sc * MTP_V18_W5_ZS(_sw, 1u)) : 0.0f;         \
          if (_kbt < _full_kb32) {                                                                 \
            if ((CNT) == 1u) {                                                                     \
              MTP_V18_PRESCALED_I8_BLK32_M1(_w, _sc_q, _neg_sz, _kbt, (AC_PTR), R0);               \
            } else if ((CNT) <= 4u) {                                                              \
              MTP_V18_DECL_OFF4((CNT), (K_DIM));                                                   \
              MTP_V18_PRESCALED_I8_BLK32_M4(_w, _sc_q, _neg_sz, _kbt, (AC_PTR), R0, R1, R2, R3);   \
            } else {                                                                               \
              MTP_V18_DECL_OFF8((CNT), (K_DIM));                                                   \
              MTP_V18_PRESCALED_I8_BLK32_M8(_w, _sc_q, _neg_sz, _kbt, (AC_PTR),                    \
                                            R0, R1, R2, R3, R4, R5, R6, R7);                       \
            }                                                                                      \
          } else {                                                                                 \
            for (uint _u = 0u; _u < 8u; ++_u) {                                                    \
              const uint _wu = MTP_V18_PICK8(_u, _w.s0, _w.s1, _w.s2, _w.s3, _w.s4, _w.s5, _w.s6, _w.s7); \
              for (uint _bi = 0u; _bi < 4u; ++_bi) {                                               \
                const uint _k = _kbt * 32u + _u * 4u + _bi;                                        \
                if (_k < (K_DIM)) {                                                                \
                  const float _wv = fma((float)(char)((_wu >> (_bi * 8u)) & 0xFFu), _sc_q, _neg_sz); \
                  MTP_V18_SCALAR_STEP_8(_wv, _k, (AC_PTR), _ks, (CNT),                             \
                                        R0, R1, R2, R3, R4, R5, R6, R7);                           \
                }                                                                                  \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// ============================================================================
// 8. Fused Hyper-Connection Down/Up Kernels (M<=4 Fast Path, M<=8 Q5_K/Q6_K,
//    Single-Pass M<=12 W8/W4; Outermost RED: 16*4*8 for HC Down, 32*4*8 for HC Up;
//    Modes: 0=W4_sym, 1=W4_asym, 2=W8, 3=Q5_K, 4=Q6_K)
// ============================================================================

#define MTP_V18_HC_DOWN_STORE_ROW(J_IDX, VAL, IS_INJ, SEP_FP16, INJ_N, DOWN_N)                     \
  do {                                                                                             \
    const float _v = (VAL) * inv_hc;                                                               \
    if ((IS_INJ) != 0u) {                                                                          \
      if (inject_out != 0 && (INJ_N) < hc_count) {                                                 \
        inject_out[(ulong)(j0 + (J_IDX)) * (ulong)hc_count + (ulong)(INJ_N)] = _v;                 \
      }                                                                                            \
    } else if (wg_id < down_nb_cnt && (DOWN_N) < N_down) {                                         \
      if ((DOWN_N) < hc_lowrank) {                                                                 \
        lo_out[(ulong)(j0 + (J_IDX)) * (ulong)hc_lowrank + (ulong)(DOWN_N)] = mtp_silu(_v);        \
      } else if ((SEP_FP16) == 0u && inject_out != 0 && ((DOWN_N) - hc_lowrank) < hc_count) {      \
        inject_out[(ulong)(j0 + (J_IDX)) * (ulong)hc_count + (ulong)((DOWN_N) - hc_lowrank)] = _v; \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_HC_DOWN_REDUCE_STORE_GROUP4(RED, J_OFF, C_GRP, V0, V1, V2, V3)                     \
  do {                                                                                             \
    float _d0 = (V0), _d1 = (V1), _d2 = (V2), _d3 = (V3);                                          \
    if (k_par > 1u) {                                                                              \
      const uint _sbase = k_slice * 32u + lane;                                                    \
      (RED)[_sbase + 0u * 8u] = _d0;                                                               \
      if ((C_GRP) > 1u) (RED)[_sbase + 1u * 8u] = _d1;                                             \
      if ((C_GRP) > 2u) (RED)[_sbase + 2u * 8u] = _d2;                                             \
      if ((C_GRP) > 3u) (RED)[_sbase + 3u * 8u] = _d3;                                             \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                \
      if (k_slice == 0u) {                                                                         \
        _d0 = (RED)[lane + 0u * 8u];                                                               \
        _d1 = ((C_GRP) > 1u) ? (RED)[lane + 1u * 8u] : 0.0f;                                       \
        _d2 = ((C_GRP) > 2u) ? (RED)[lane + 2u * 8u] : 0.0f;                                       \
        _d3 = ((C_GRP) > 3u) ? (RED)[lane + 3u * 8u] : 0.0f;                                       \
        for (uint _k = 1u; _k < k_par; ++_k) {                                                     \
          _d0 += (RED)[_k * 32u + 0u * 8u + lane];                                                 \
          if ((C_GRP) > 1u) _d1 += (RED)[_k * 32u + 1u * 8u + lane];                               \
          if ((C_GRP) > 2u) _d2 += (RED)[_k * 32u + 2u * 8u + lane];                               \
          if ((C_GRP) > 3u) _d3 += (RED)[_k * 32u + 3u * 8u + lane];                               \
        }                                                                                          \
      }                                                                                            \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                \
    }                                                                                              \
    if (k_slice == 0u) {                                                                           \
      MTP_V18_HC_DOWN_STORE_ROW((J_OFF) + 0u, _d0, is_inj_wg, sep_fp16, inj_n, down_n);            \
      if ((C_GRP) > 1u) MTP_V18_HC_DOWN_STORE_ROW((J_OFF) + 1u, _d1, is_inj_wg, sep_fp16, inj_n, down_n); \
      if ((C_GRP) > 2u) MTP_V18_HC_DOWN_STORE_ROW((J_OFF) + 2u, _d2, is_inj_wg, sep_fp16, inj_n, down_n); \
      if ((C_GRP) > 3u) MTP_V18_HC_DOWN_STORE_ROW((J_OFF) + 3u, _d3, is_inj_wg, sep_fp16, inj_n, down_n); \
    }                                                                                              \
  } while (0)

#define MTP_V18_HC_DOWN_M4_BODY(RED, MODE_CONST)                                                   \
  do {                                                                                             \
    if (get_local_size(0) > 128u) return;                                                          \
    const uint k_par = get_local_size(0) >> 3;                                                     \
    const uint k_slice = get_sub_group_id();                                                       \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint wg_id = get_group_id(0);                                                            \
    const uint lr_nb_cnt = (hc_lowrank + 7u) >> 3;                                                 \
    const uint down_nb_cnt = (N_down + 7u) >> 3;                                                   \
    const uint sep_fp16 = (W_inject_fp16 != 0) ? 1u : 0u;                                          \
    const uint is_inj_wg = (sep_fp16 != 0u && wg_id >= lr_nb_cnt) ? 1u : 0u;                       \
    const float inv_hc = 1.0f / (float)hc_count;                                                   \
    const uint inj_n = (wg_id - lr_nb_cnt) * 8u + lane;                                            \
    const uint down_n = wg_id * 8u + lane;                                                         \
    const uint j0 = 0u;                                                                            \
    const uint cnt = min(4u, M);                                                                   \
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                                              \
    if (is_inj_wg != 0u) {                                                                         \
      const uint inj_nb = wg_id - lr_nb_cnt;                                                       \
      const uint inj_nb_cnt = (hc_count + 7u) >> 3;                                                \
      MTP_V18_FP16_M4_BODY(W_inject_fp16, X, cnt, inj_nb_cnt, inj_nb, lane, K, k_slice,            \
                           k_par, a0, a1, a2, a3);                                                 \
    } else if ((MODE_CONST) == 2u) {                                                               \
      MTP_V18_W8_M4_BODY(W_down, X, cnt, down_nb_cnt, wg_id, lane, K, 0u, k_slice, k_par,          \
                         a0, a1, a2, a3);                                                          \
    } else if ((MODE_CONST) == 3u) {                                                               \
      MTP_V18_Q5K_M4_BODY(W_down, X, cnt, down_nb_cnt, wg_id, lane, K, k_slice, k_par,             \
                          a0, a1, a2, a3);                                                         \
    } else {                                                                                       \
      MTP_V18_W4_M4_BODY(W_down, X, cnt, down_nb_cnt, wg_id, lane, K, 0u,                          \
                         ((MODE_CONST) == 1u ? 1u : 0u), k_slice, k_par, a0, a1, a2, a3);          \
    }                                                                                              \
    MTP_V18_HC_DOWN_REDUCE_STORE_GROUP4((RED), 0u, cnt, a0, a1, a2, a3);                           \
  } while (0)

#define MTP_V18_HC_DOWN_BODY(RED, MODE_CONST)                                                      \
  do {                                                                                             \
    if (get_local_size(0) > 128u) return;                                                          \
    const uint k_par = get_local_size(0) >> 3;                                                     \
    const uint k_slice = get_sub_group_id();                                                       \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint wg_id = get_group_id(0);                                                            \
    const uint lr_nb_cnt = (hc_lowrank + 7u) >> 3;                                                 \
    const uint down_nb_cnt = (N_down + 7u) >> 3;                                                   \
    const uint sep_fp16 = (W_inject_fp16 != 0) ? 1u : 0u;                                          \
    const uint is_inj_wg = (sep_fp16 != 0u && wg_id >= lr_nb_cnt) ? 1u : 0u;                       \
    const float inv_hc = 1.0f / (float)hc_count;                                                   \
    const uint inj_n = (wg_id - lr_nb_cnt) * 8u + lane;                                            \
    const uint down_n = wg_id * 8u + lane;                                                         \
    for (uint j0 = 0u; j0 < M; j0 += 8u) {                                                         \
      const uint cnt = min(8u, M - j0);                                                            \
      __global const float* Xc = X + (ulong)j0 * (ulong)K;                                         \
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                                            \
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;                                            \
      if (is_inj_wg != 0u) {                                                                       \
        const uint inj_nb = wg_id - lr_nb_cnt;                                                     \
        const uint inj_nb_cnt = (hc_count + 7u) >> 3;                                              \
        MTP_V18_FP16_CHUNK8_BODY(W_inject_fp16, Xc, cnt, inj_nb_cnt, inj_nb, lane, K, k_slice,     \
                                 k_par, a0, a1, a2, a3, a4, a5, a6, a7);                           \
      } else if ((MODE_CONST) == 2u) {                                                             \
        MTP_V18_W8_CHUNK8_BODY(W_down, Xc, cnt, down_nb_cnt, wg_id, lane, K, 0u, k_slice, k_par,   \
                               a0, a1, a2, a3, a4, a5, a6, a7);                                    \
      } else if ((MODE_CONST) == 3u) {                                                             \
        MTP_V18_Q5K_CHUNK8_BODY(W_down, Xc, cnt, down_nb_cnt, wg_id, lane, K, k_slice, k_par,      \
                                a0, a1, a2, a3, a4, a5, a6, a7);                                   \
      } else {                                                                                     \
        MTP_V18_W4_CHUNK8_BODY(W_down, Xc, cnt, down_nb_cnt, wg_id, lane, K, 0u,                   \
                               ((MODE_CONST) == 1u ? 1u : 0u), k_slice, k_par,                     \
                               a0, a1, a2, a3, a4, a5, a6, a7);                                    \
      }                                                                                            \
      const uint c_lo = min(4u, cnt);                                                              \
      MTP_V18_HC_DOWN_REDUCE_STORE_GROUP4((RED), 0u, c_lo, a0, a1, a2, a3);                        \
      if (cnt > 4u) {                                                                              \
        const uint c_hi = cnt - 4u;                                                                \
        MTP_V18_HC_DOWN_REDUCE_STORE_GROUP4((RED), 4u, c_hi, a4, a5, a6, a7);                      \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_HC_DOWN_CHUNK12_BODY(RED, MODE_CONST)                                              \
  do {                                                                                             \
    if (get_local_size(0) > 128u) return;                                                          \
    const uint k_par = get_local_size(0) >> 3;                                                     \
    const uint k_slice = get_sub_group_id();                                                       \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint wg_id = get_group_id(0);                                                            \
    const uint lr_nb_cnt = (hc_lowrank + 7u) >> 3;                                                 \
    const uint down_nb_cnt = (N_down + 7u) >> 3;                                                   \
    const uint sep_fp16 = (W_inject_fp16 != 0) ? 1u : 0u;                                          \
    const uint is_inj_wg = (sep_fp16 != 0u && wg_id >= lr_nb_cnt) ? 1u : 0u;                       \
    const float inv_hc = 1.0f / (float)hc_count;                                                   \
    const uint inj_n = (wg_id - lr_nb_cnt) * 8u + lane;                                            \
    const uint down_n = wg_id * 8u + lane;                                                         \
    for (uint j0 = 0u; j0 < M; j0 += 12u) {                                                        \
      const uint cnt = min(12u, M - j0);                                                           \
      __global const float* Xc = X + (ulong)j0 * (ulong)K;                                         \
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                                            \
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;                                            \
      float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;                                          \
      if (is_inj_wg != 0u) {                                                                       \
        const uint inj_nb = wg_id - lr_nb_cnt;                                                     \
        const uint inj_nb_cnt = (hc_count + 7u) >> 3;                                              \
        MTP_V18_FP16_CHUNK12_BODY(W_inject_fp16, Xc, cnt, inj_nb_cnt, inj_nb, lane, K, k_slice,    \
                                  k_par, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11);        \
      } else if ((MODE_CONST) == 2u) {                                                             \
        MTP_V18_W8_CHUNK12_BODY(W_down, Xc, cnt, down_nb_cnt, wg_id, lane, K, 0u, k_slice, k_par,  \
                                a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11);                 \
      } else {                                                                                     \
        MTP_V18_W4_CHUNK12_BODY(W_down, Xc, cnt, down_nb_cnt, wg_id, lane, K, 0u,                  \
                                ((MODE_CONST) == 1u ? 1u : 0u), k_slice, k_par,                    \
                                a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11);                 \
      }                                                                                            \
      const uint c0 = min(4u, cnt);                                                                \
      MTP_V18_HC_DOWN_REDUCE_STORE_GROUP4((RED), 0u, c0, a0, a1, a2, a3);                          \
      if (cnt > 4u) {                                                                              \
        const uint c1 = min(4u, cnt - 4u);                                                         \
        MTP_V18_HC_DOWN_REDUCE_STORE_GROUP4((RED), 4u, c1, a4, a5, a6, a7);                        \
      }                                                                                            \
      if (cnt > 8u) {                                                                              \
        const uint c2 = cnt - 8u;                                                                  \
        MTP_V18_HC_DOWN_REDUCE_STORE_GROUP4((RED), 8u, c2, a8, a9, a10, a11);                      \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// Batched 4-row SLM reduction + stream collapse for HC Up (4x fewer barriers vs per-row loop).
#define MTP_V18_HC_UP_REDUCE_GROUP4(RED, J_OFF, C_GRP, V0, V1, V2, V3)                             \
  do {                                                                                             \
    float _g0 = (V0), _g1 = (V1), _g2 = (V2), _g3 = (V3);                                          \
    if (k_par > 1u) {                                                                              \
      const uint _sb = sg_id * 32u + lane;                                                         \
      (RED)[_sb + 0u * 8u] = _g0;                                                                  \
      if ((C_GRP) > 1u) (RED)[_sb + 1u * 8u] = _g1;                                                \
      if ((C_GRP) > 2u) (RED)[_sb + 2u * 8u] = _g2;                                                \
      if ((C_GRP) > 3u) (RED)[_sb + 3u * 8u] = _g3;                                                \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                \
      if (k_slice == 0u) {                                                                         \
        const uint _b = (local_nb * sgs_per_nbd + s * k_par) * 32u + lane;                         \
        _g0 = (RED)[_b + 0u * 8u];                                                                 \
        _g1 = ((C_GRP) > 1u) ? (RED)[_b + 1u * 8u] : 0.0f;                                         \
        _g2 = ((C_GRP) > 2u) ? (RED)[_b + 2u * 8u] : 0.0f;                                         \
        _g3 = ((C_GRP) > 3u) ? (RED)[_b + 3u * 8u] : 0.0f;                                         \
        for (uint _k = 1u; _k < k_par; ++_k) {                                                     \
          _g0 += (RED)[_b + _k * 32u + 0u * 8u];                                                   \
          if ((C_GRP) > 1u) _g1 += (RED)[_b + _k * 32u + 1u * 8u];                                 \
          if ((C_GRP) > 2u) _g2 += (RED)[_b + _k * 32u + 2u * 8u];                                 \
          if ((C_GRP) > 3u) _g3 += (RED)[_b + _k * 32u + 3u * 8u];                                 \
        }                                                                                          \
      }                                                                                            \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                \
    }                                                                                              \
    if (k_slice == 0u) {                                                                           \
      const uint _cb = (local_nb * hc_count + s) * 32u + lane;                                     \
      const ulong _xbase = (ulong)(j0 + (J_OFF)) * flat + (ulong)s * (ulong)D + (ulong)d;          \
      (RED)[_cb + 0u * 8u] =                                                                       \
          (nb_d < nb_d_cnt) ? (x_norm[_xbase + 0ul * flat] * mtp_sigmoid(_g0)) : 0.0f;             \
      if ((C_GRP) > 1u) {                                                                          \
        (RED)[_cb + 1u * 8u] =                                                                     \
            (nb_d < nb_d_cnt) ? (x_norm[_xbase + 1ul * flat] * mtp_sigmoid(_g1)) : 0.0f;           \
      }                                                                                            \
      if ((C_GRP) > 2u) {                                                                          \
        (RED)[_cb + 2u * 8u] =                                                                     \
            (nb_d < nb_d_cnt) ? (x_norm[_xbase + 2ul * flat] * mtp_sigmoid(_g2)) : 0.0f;           \
      }                                                                                            \
      if ((C_GRP) > 3u) {                                                                          \
        (RED)[_cb + 3u * 8u] =                                                                     \
            (nb_d < nb_d_cnt) ? (x_norm[_xbase + 3ul * flat] * mtp_sigmoid(_g3)) : 0.0f;           \
      }                                                                                            \
    }                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
    if (nb_d < nb_d_cnt && rem == 0u) {                                                            \
      const uint _hb = (local_nb * hc_count) * 32u + lane;                                         \
      for (uint _j = 0u; _j < (C_GRP); ++_j) {                                                     \
        float _sum = (RED)[_hb + _j * 8u];                                                         \
        for (uint _h = 1u; _h < hc_count; ++_h) _sum += (RED)[_hb + _h * 32u + _j * 8u];           \
        mixed_out[(ulong)(j0 + (J_OFF) + _j) * (ulong)D + (ulong)d] = _sum * inv_hc;               \
      }                                                                                            \
    }                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
  } while (0)

#define MTP_V18_HC_UP_M4_BODY(RED, MODE_CONST)                                                     \
  do {                                                                                             \
    if (get_local_size(0) > 256u) return;                                                          \
    const uint sg_id = get_sub_group_id();                                                         \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint total_sgs = get_local_size(0) >> 3;                                                 \
    const uint sgs_per_nbd = hc_count * k_par;                                                     \
    const uint nb_per_wg = total_sgs / sgs_per_nbd;                                                \
    const uint local_nb = sg_id / sgs_per_nbd;                                                     \
    const uint rem = sg_id - local_nb * sgs_per_nbd;                                               \
    const uint s = rem / k_par;                                                                    \
    const uint k_slice = rem - s * k_par;                                                          \
    const uint nb_d_cnt = D >> 3;                                                                  \
    const uint nb_d = get_group_id(0) * nb_per_wg + local_nb;                                      \
    const uint nb_cnt = hc_count * nb_d_cnt;                                                       \
    const uint nb = s * nb_d_cnt + nb_d;                                                           \
    const uint d = nb_d * 8u + lane;                                                               \
    const float inv_hc = 1.0f / (float)hc_count;                                                   \
    const ulong flat = (ulong)hc_count * (ulong)D;                                                 \
    const uint j0 = 0u;                                                                            \
    const uint cnt = min(4u, M);                                                                   \
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                                              \
    if (nb_d < nb_d_cnt) {                                                                         \
      if ((MODE_CONST) == 2u) {                                                                    \
        MTP_V18_W8_M4_BODY(W_up, lo, cnt, nb_cnt, nb, lane, K, 0u, k_slice, k_par,                 \
                           a0, a1, a2, a3);                                                        \
      } else if ((MODE_CONST) == 3u) {                                                             \
        MTP_V18_Q5K_M4_BODY(W_up, lo, cnt, nb_cnt, nb, lane, K, k_slice, k_par,                    \
                            a0, a1, a2, a3);                                                       \
      } else if ((MODE_CONST) == 4u) {                                                             \
        MTP_V18_Q6K_M4_BODY(W_up, lo, cnt, nb_cnt, nb, lane, K, k_slice, k_par,                    \
                            a0, a1, a2, a3);                                                       \
      } else {                                                                                     \
        MTP_V18_W4_M4_BODY(W_up, lo, cnt, nb_cnt, nb, lane, K, 0u,                                 \
                           ((MODE_CONST) == 1u ? 1u : 0u), k_slice, k_par, a0, a1, a2, a3);        \
      }                                                                                            \
    }                                                                                              \
    MTP_V18_HC_UP_REDUCE_GROUP4((RED), 0u, cnt, a0, a1, a2, a3);                                   \
  } while (0)

#define MTP_V18_HC_UP_BODY(RED, MODE_CONST)                                                        \
  do {                                                                                             \
    if (get_local_size(0) > 256u) return;                                                          \
    const uint sg_id = get_sub_group_id();                                                         \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint total_sgs = get_local_size(0) >> 3;                                                 \
    const uint sgs_per_nbd = hc_count * k_par;                                                     \
    const uint nb_per_wg = total_sgs / sgs_per_nbd;                                                \
    const uint local_nb = sg_id / sgs_per_nbd;                                                     \
    const uint rem = sg_id - local_nb * sgs_per_nbd;                                               \
    const uint s = rem / k_par;                                                                    \
    const uint k_slice = rem - s * k_par;                                                          \
    const uint nb_d_cnt = D >> 3;                                                                  \
    const uint nb_d = get_group_id(0) * nb_per_wg + local_nb;                                      \
    const uint nb_cnt = hc_count * nb_d_cnt;                                                       \
    const uint nb = s * nb_d_cnt + nb_d;                                                           \
    const uint d = nb_d * 8u + lane;                                                               \
    const float inv_hc = 1.0f / (float)hc_count;                                                   \
    const ulong flat = (ulong)hc_count * (ulong)D;                                                 \
    for (uint j0 = 0u; j0 < M; j0 += 8u) {                                                         \
      const uint cnt = min(8u, M - j0);                                                            \
      __global const float* loc = lo + (ulong)j0 * (ulong)K;                                       \
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                                            \
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;                                            \
      if (nb_d < nb_d_cnt) {                                                                       \
        if ((MODE_CONST) == 2u) {                                                                  \
          MTP_V18_W8_CHUNK8_BODY(W_up, loc, cnt, nb_cnt, nb, lane, K, 0u, k_slice, k_par,          \
                                 a0, a1, a2, a3, a4, a5, a6, a7);                                  \
        } else if ((MODE_CONST) == 3u) {                                                           \
          MTP_V18_Q5K_CHUNK8_BODY(W_up, loc, cnt, nb_cnt, nb, lane, K, k_slice, k_par,             \
                                  a0, a1, a2, a3, a4, a5, a6, a7);                                 \
        } else if ((MODE_CONST) == 4u) {                                                           \
          MTP_V18_Q6K_CHUNK8_BODY(W_up, loc, cnt, nb_cnt, nb, lane, K, k_slice, k_par,             \
                                  a0, a1, a2, a3, a4, a5, a6, a7);                                 \
        } else {                                                                                   \
          MTP_V18_W4_CHUNK8_BODY(W_up, loc, cnt, nb_cnt, nb, lane, K, 0u,                          \
                                 ((MODE_CONST) == 1u ? 1u : 0u), k_slice, k_par,                   \
                                 a0, a1, a2, a3, a4, a5, a6, a7);                                  \
        }                                                                                          \
      }                                                                                            \
      const uint c_lo = min(4u, cnt);                                                              \
      MTP_V18_HC_UP_REDUCE_GROUP4((RED), 0u, c_lo, a0, a1, a2, a3);                                \
      if (cnt > 4u) {                                                                              \
        const uint c_hi = cnt - 4u;                                                                \
        MTP_V18_HC_UP_REDUCE_GROUP4((RED), 4u, c_hi, a4, a5, a6, a7);                              \
      }                                                                                            \
    }                                                                                              \
  } while (0)

#define MTP_V18_HC_UP_CHUNK12_BODY(RED, MODE_CONST)                                                \
  do {                                                                                             \
    if (get_local_size(0) > 256u) return;                                                          \
    const uint sg_id = get_sub_group_id();                                                         \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint total_sgs = get_local_size(0) >> 3;                                                 \
    const uint sgs_per_nbd = hc_count * k_par;                                                     \
    const uint nb_per_wg = total_sgs / sgs_per_nbd;                                                \
    const uint local_nb = sg_id / sgs_per_nbd;                                                     \
    const uint rem = sg_id - local_nb * sgs_per_nbd;                                               \
    const uint s = rem / k_par;                                                                    \
    const uint k_slice = rem - s * k_par;                                                          \
    const uint nb_d_cnt = D >> 3;                                                                  \
    const uint nb_d = get_group_id(0) * nb_per_wg + local_nb;                                      \
    const uint nb_cnt = hc_count * nb_d_cnt;                                                       \
    const uint nb = s * nb_d_cnt + nb_d;                                                           \
    const uint d = nb_d * 8u + lane;                                                               \
    const float inv_hc = 1.0f / (float)hc_count;                                                   \
    const ulong flat = (ulong)hc_count * (ulong)D;                                                 \
    for (uint j0 = 0u; j0 < M; j0 += 12u) {                                                        \
      const uint cnt = min(12u, M - j0);                                                           \
      __global const float* loc = lo + (ulong)j0 * (ulong)K;                                       \
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                                            \
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;                                            \
      float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;                                          \
      if (nb_d < nb_d_cnt) {                                                                       \
        if ((MODE_CONST) == 2u) {                                                                  \
          MTP_V18_W8_CHUNK12_BODY(W_up, loc, cnt, nb_cnt, nb, lane, K, 0u, k_slice, k_par,         \
                                  a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11);               \
        } else {                                                                                   \
          MTP_V18_W4_CHUNK12_BODY(W_up, loc, cnt, nb_cnt, nb, lane, K, 0u,                         \
                                  ((MODE_CONST) == 1u ? 1u : 0u), k_slice, k_par,                  \
                                  a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11);               \
        }                                                                                          \
      }                                                                                            \
      const uint c0 = min(4u, cnt);                                                                \
      MTP_V18_HC_UP_REDUCE_GROUP4((RED), 0u, c0, a0, a1, a2, a3);                                  \
      if (cnt > 4u) {                                                                              \
        const uint c1 = min(4u, cnt - 4u);                                                         \
        MTP_V18_HC_UP_REDUCE_GROUP4((RED), 4u, c1, a4, a5, a6, a7);                                \
      }                                                                                            \
      if (cnt > 8u) {                                                                              \
        const uint c2 = cnt - 8u;                                                                  \
        MTP_V18_HC_UP_REDUCE_GROUP4((RED), 8u, c2, a8, a9, a10, a11);                              \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// ============================================================================
// 9. V4 Zero-Spill Expert-Union MoE Kernels (W4_XE, IQ4_XS_XE, Q4_K_XE)
//    - Restores all proven v1.5 21.9ms V4 invariants with single-buffered low-GRF
//      register discipline (<= 64 GRF full occupancy, 0 spills, private_size == 0):
//        1. Branchless uniform L1+L3 cached MTP_V18_MOE_LOAD_X4 (OPT_LOAD_X4)
//        2. Sequential Gate sweep THEN Up sweep (half live GRFs, linear DRAM)
//        3. Compile-time BM in {1, 2, 3, 4} specialization (0 inner branches)
//        4. Parallel dot_eo_pair() / dot() + deferred scaling (0 serial RAW stalls,
//           0 pre-scale FMAs, 0 _sc4/_nz4 vector GRFs) + hoisted has_zp sym/asym loops
//        5. Single-buffered uint8 256B block_read8 + 32-bit inner offsets + <= 2 KiB SLM
// ============================================================================

#define MTP_V18_MOE_U4_ACC_1(QE, QO, K4, XP, Q0, Q1, Q2, Q3, S0, S1, S2, S3)                       \
  { __global const float* _p = (XP) + o0 + ((K4) << 2);                                            \
    const float4 _xa = MTP_V18_MOE_LOAD_X4(_p, 0), _xb = MTP_V18_MOE_LOAD_X4(_p, 1);               \
    (S0) += mtp_sum_f4(_xa + _xb); (Q0) += dot_eo_pair((QE), (QO), _xa, _xb); }

#define MTP_V18_MOE_U4_ACC_2(QE, QO, K4, XP, Q0, Q1, Q2, Q3, S0, S1, S2, S3)                       \
  MTP_V18_MOE_U4_ACC_1(QE, QO, K4, XP, Q0, Q1, Q2, Q3, S0, S1, S2, S3)                             \
  { __global const float* _p = (XP) + o1 + ((K4) << 2);                                            \
    const float4 _xa = MTP_V18_MOE_LOAD_X4(_p, 0), _xb = MTP_V18_MOE_LOAD_X4(_p, 1);               \
    (S1) += mtp_sum_f4(_xa + _xb); (Q1) += dot_eo_pair((QE), (QO), _xa, _xb); }

#define MTP_V18_MOE_U4_ACC_3(QE, QO, K4, XP, Q0, Q1, Q2, Q3, S0, S1, S2, S3)                       \
  MTP_V18_MOE_U4_ACC_2(QE, QO, K4, XP, Q0, Q1, Q2, Q3, S0, S1, S2, S3)                             \
  { __global const float* _p = (XP) + o2 + ((K4) << 2);                                            \
    const float4 _xa = MTP_V18_MOE_LOAD_X4(_p, 0), _xb = MTP_V18_MOE_LOAD_X4(_p, 1);               \
    (S2) += mtp_sum_f4(_xa + _xb); (Q2) += dot_eo_pair((QE), (QO), _xa, _xb); }

#define MTP_V18_MOE_U4_ACC_4(QE, QO, K4, XP, Q0, Q1, Q2, Q3, S0, S1, S2, S3)                       \
  MTP_V18_MOE_U4_ACC_3(QE, QO, K4, XP, Q0, Q1, Q2, Q3, S0, S1, S2, S3)                             \
  { __global const float* _p = (XP) + o3 + ((K4) << 2);                                            \
    const float4 _xa = MTP_V18_MOE_LOAD_X4(_p, 0), _xb = MTP_V18_MOE_LOAD_X4(_p, 1);               \
    (S3) += mtp_sum_f4(_xa + _xb); (Q3) += dot_eo_pair((QE), (QO), _xa, _xb); }

#define MTP_V18_MOE_U4_FINAL_SYM_1(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)             \
  (A0) = fma((SC), fma(-8.0f, (S0), (Q0)), (A0));

#define MTP_V18_MOE_U4_FINAL_SYM_2(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)             \
  MTP_V18_MOE_U4_FINAL_SYM_1(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)                   \
  (A1) = fma((SC), fma(-8.0f, (S1), (Q1)), (A1));

#define MTP_V18_MOE_U4_FINAL_SYM_3(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)             \
  MTP_V18_MOE_U4_FINAL_SYM_2(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)                   \
  (A2) = fma((SC), fma(-8.0f, (S2), (Q2)), (A2));

#define MTP_V18_MOE_U4_FINAL_SYM_4(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)             \
  MTP_V18_MOE_U4_FINAL_SYM_3(SC, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)                   \
  (A3) = fma((SC), fma(-8.0f, (S3), (Q3)), (A3));

#define MTP_V18_MOE_U4_FINAL_ASYM_1(SC, NZ, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)        \
  (A0) = fma((SC), (Q0), fma((NZ), (S0), (A0)));

#define MTP_V18_MOE_U4_FINAL_ASYM_2(SC, NZ, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)        \
  MTP_V18_MOE_U4_FINAL_ASYM_1(SC, NZ, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)              \
  (A1) = fma((SC), (Q1), fma((NZ), (S1), (A1)));

#define MTP_V18_MOE_U4_FINAL_ASYM_3(SC, NZ, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)        \
  MTP_V18_MOE_U4_FINAL_ASYM_2(SC, NZ, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)              \
  (A2) = fma((SC), (Q2), fma((NZ), (S2), (A2)));

#define MTP_V18_MOE_U4_FINAL_ASYM_4(SC, NZ, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)        \
  MTP_V18_MOE_U4_FINAL_ASYM_3(SC, NZ, Q0, Q1, Q2, Q3, S0, S1, S2, S3, A0, A1, A2, A3)              \
  (A3) = fma((SC), (Q3), fma((NZ), (S3), (A3)));

#define MTP_V18_MOE_U4_BLK32_SYM(BM, W0, W1, W2, W3, SC, KB, XP, A0, A1, A2, A3)                   \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    float _q0 = 0.0f, _q1 = 0.0f, _q2 = 0.0f, _q3 = 0.0f;                                          \
    float _s0 = 0.0f, _s1 = 0.0f, _s2 = 0.0f, _s3 = 0.0f;                                          \
    (void)_q1; (void)_q2; (void)_q3; (void)_s1; (void)_s2; (void)_s3;                              \
    float4 _qe, _qo;                                                                               \
    unpack_nib8_u4((W0), &_qe, &_qo);                                                              \
    MTP_V18_MOE_U4_ACC_##BM(_qe, _qo, _k4 + 0u, (XP), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3)      \
    unpack_nib8_u4((W1), &_qe, &_qo);                                                              \
    MTP_V18_MOE_U4_ACC_##BM(_qe, _qo, _k4 + 2u, (XP), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3)      \
    unpack_nib8_u4((W2), &_qe, &_qo);                                                              \
    MTP_V18_MOE_U4_ACC_##BM(_qe, _qo, _k4 + 4u, (XP), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3)      \
    unpack_nib8_u4((W3), &_qe, &_qo);                                                              \
    MTP_V18_MOE_U4_ACC_##BM(_qe, _qo, _k4 + 6u, (XP), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3)      \
    MTP_V18_MOE_U4_FINAL_SYM_##BM((SC), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3, A0, A1, A2, A3)    \
  } while (0)

#define MTP_V18_MOE_U4_BLK32_ASYM(BM, W0, W1, W2, W3, SC, NZ, KB, XP, A0, A1, A2, A3)              \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    float _q0 = 0.0f, _q1 = 0.0f, _q2 = 0.0f, _q3 = 0.0f;                                          \
    float _s0 = 0.0f, _s1 = 0.0f, _s2 = 0.0f, _s3 = 0.0f;                                          \
    (void)_q1; (void)_q2; (void)_q3; (void)_s1; (void)_s2; (void)_s3;                              \
    float4 _qe, _qo;                                                                               \
    unpack_nib8_u4((W0), &_qe, &_qo);                                                              \
    MTP_V18_MOE_U4_ACC_##BM(_qe, _qo, _k4 + 0u, (XP), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3)      \
    unpack_nib8_u4((W1), &_qe, &_qo);                                                              \
    MTP_V18_MOE_U4_ACC_##BM(_qe, _qo, _k4 + 2u, (XP), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3)      \
    unpack_nib8_u4((W2), &_qe, &_qo);                                                              \
    MTP_V18_MOE_U4_ACC_##BM(_qe, _qo, _k4 + 4u, (XP), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3)      \
    unpack_nib8_u4((W3), &_qe, &_qo);                                                              \
    MTP_V18_MOE_U4_ACC_##BM(_qe, _qo, _k4 + 6u, (XP), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3)      \
    MTP_V18_MOE_U4_FINAL_ASYM_##BM((SC), (NZ), _q0, _q1, _q2, _q3, _s0, _s1, _s2, _s3, A0, A1, A2, A3) \
  } while (0)

// Generic U4 block32 (handles partial/unaligned tail or gs_shift!=0, deferred scaling, 0 local arrays).
#define MTP_V18_MOE_U4_BLK32_GEN(W0, W1, W2, W3, SC, NZ, KB, K_DIM, XP, CNT, A0, A1, A2, A3)       \
  do {                                                                                             \
    const uint _kb_off = (KB) << 5;                                                                \
    if ((((K_DIM) & 3u) == 0u) && (_kb_off + 32u <= (K_DIM))) {                                    \
      const uint _k4 = (KB) << 3;                                                                  \
      float _q0 = 0.0f, _q1 = 0.0f, _q2 = 0.0f, _q3 = 0.0f;                                        \
      float _s0 = 0.0f, _s1 = 0.0f, _s2 = 0.0f, _s3 = 0.0f;                                        \
      for (uint _u = 0u; _u < 4u; ++_u) {                                                          \
        float4 _qe, _qo;                                                                           \
        unpack_nib8_u4(MTP_V18_PICK4(_u, (W0), (W1), (W2), (W3)), &_qe, &_qo);                     \
        const uint _koff = (_k4 + (_u << 1)) << 2;                                                 \
        { __global const float* _p = (XP) + o0 + _koff;                                            \
          const float4 _xa = MTP_V18_MOE_LOAD_X4(_p, 0), _xb = MTP_V18_MOE_LOAD_X4(_p, 1);         \
          _s0 += mtp_sum_f4(_xa + _xb); _q0 += dot_eo_pair(_qe, _qo, _xa, _xb); }                  \
        if ((CNT) > 1u) { __global const float* _p = (XP) + o1 + _koff;                            \
          const float4 _xa = MTP_V18_MOE_LOAD_X4(_p, 0), _xb = MTP_V18_MOE_LOAD_X4(_p, 1);         \
          _s1 += mtp_sum_f4(_xa + _xb); _q1 += dot_eo_pair(_qe, _qo, _xa, _xb); }                  \
        if ((CNT) > 2u) { __global const float* _p = (XP) + o2 + _koff;                            \
          const float4 _xa = MTP_V18_MOE_LOAD_X4(_p, 0), _xb = MTP_V18_MOE_LOAD_X4(_p, 1);         \
          _s2 += mtp_sum_f4(_xa + _xb); _q2 += dot_eo_pair(_qe, _qo, _xa, _xb); }                  \
        if ((CNT) > 3u) { __global const float* _p = (XP) + o3 + _koff;                            \
          const float4 _xa = MTP_V18_MOE_LOAD_X4(_p, 0), _xb = MTP_V18_MOE_LOAD_X4(_p, 1);         \
          _s3 += mtp_sum_f4(_xa + _xb); _q3 += dot_eo_pair(_qe, _qo, _xa, _xb); }                  \
      }                                                                                            \
      (A0) = fma((SC), _q0, fma((NZ), _s0, (A0)));                                                 \
      if ((CNT) > 1u) (A1) = fma((SC), _q1, fma((NZ), _s1, (A1)));                                 \
      if ((CNT) > 2u) (A2) = fma((SC), _q2, fma((NZ), _s2, (A2)));                                 \
      if ((CNT) > 3u) (A3) = fma((SC), _q3, fma((NZ), _s3, (A3)));                                 \
    } else {                                                                                       \
      for (uint _u = 0u; _u < 4u; ++_u) {                                                          \
        const uint _wu = MTP_V18_PICK4(_u, (W0), (W1), (W2), (W3));                                \
        for (uint _nib = 0u; _nib < 8u; ++_nib) {                                                  \
          const uint _k = _kb_off + _u * 8u + _nib;                                                \
          if (_k < (K_DIM)) {                                                                      \
            const float _wv = fma((SC), (float)((_wu >> (_nib * 4u)) & 0xFu), (NZ));               \
            (A0) = fma(_wv, OPT_LOAD_F32((XP) + o0 + _k), (A0));                                   \
            if ((CNT) > 1u) (A1) = fma(_wv, OPT_LOAD_F32((XP) + o1 + _k), (A1));                   \
            if ((CNT) > 2u) (A2) = fma(_wv, OPT_LOAD_F32((XP) + o2 + _k), (A2));                   \
            if ((CNT) > 3u) (A3) = fma(_wv, OPT_LOAD_F32((XP) + o3 + _k), (A3));                   \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  } while (0)

// Single-buffered low-GRF W4_XE V4 sweeps (hoisted sym vs asym: 0 P3 reads / 0 has_zp branches in sym).
#define MTP_V18_MOE_W4_SYM_SWEEP(BM, P1, P2, XP, A0, A1, A2, A3)                                   \
  do {                                                                                             \
    MTP_V18_NO_UNROLL                                                                              \
    for (uint _kb = k_slice << 1; _kb < pair_end; _kb += kb_step) {                                \
      const ushort2 _sc2 = intel_sub_group_block_read_us2((P2) + _kb * 8u);                        \
      const uint8 _w = intel_sub_group_block_read8((P1) + _kb * 32u);                              \
      MTP_V18_MOE_U4_BLK32_SYM(BM, _w.s0, _w.s1, _w.s2, _w.s3, u16_to_f32(_sc2.x), _kb,            \
                               (XP), A0, A1, A2, A3);                                              \
      MTP_V18_MOE_U4_BLK32_SYM(BM, _w.s4, _w.s5, _w.s6, _w.s7, u16_to_f32(_sc2.y), _kb + 1u,       \
                               (XP), A0, A1, A2, A3);                                              \
    }                                                                                              \
  } while (0)

#define MTP_V18_MOE_W4_ASYM_SWEEP(BM, P1, P2, P3, XP, A0, A1, A2, A3)                              \
  do {                                                                                             \
    MTP_V18_NO_UNROLL                                                                              \
    for (uint _kb = k_slice << 1; _kb < pair_end; _kb += kb_step) {                                \
      const ushort2 _sc2 = intel_sub_group_block_read_us2((P2) + _kb * 8u);                        \
      const ushort2 _zp2 = intel_sub_group_block_read_us2((P3) + _kb * 8u);                        \
      const uint8 _w = intel_sub_group_block_read8((P1) + _kb * 32u);                              \
      MTP_V18_MOE_U4_BLK32_ASYM(BM, _w.s0, _w.s1, _w.s2, _w.s3,                                    \
                                u16_to_f32(_sc2.x), -u16_to_f32(_zp2.x), _kb,                      \
                                (XP), A0, A1, A2, A3);                                             \
      MTP_V18_MOE_U4_BLK32_ASYM(BM, _w.s4, _w.s5, _w.s6, _w.s7,                                    \
                                u16_to_f32(_sc2.y), -u16_to_f32(_zp2.y), _kb + 1u,                 \
                                (XP), A0, A1, A2, A3);                                             \
    }                                                                                              \
  } while (0)

#define MTP_V18_MOE_W4_SWZP_SWEEP(BM, P1, P2, XP, A0, A1, A2, A3)                                   \
  do {                                                                                             \
    MTP_V18_NO_UNROLL                                                                              \
    for (uint _kb = k_slice << 1; _kb < pair_end; _kb += kb_step) {                                \
      const ushort2 _sw2 = intel_sub_group_block_read_us2((P2) + _kb * 8u);                        \
      const uint8 _w = intel_sub_group_block_read8((P1) + _kb * 32u);                              \
      const float _sc0 = MTP_V18_W4_SW_SCALE(_sw2.x);                                              \
      const float _sc1 = MTP_V18_W4_SW_SCALE(_sw2.y);                                              \
      MTP_V18_MOE_U4_BLK32_ASYM(BM, _w.s0, _w.s1, _w.s2, _w.s3,                                    \
                                _sc0, MTP_V18_W4_SW_NZ(_sw2.x, _sc0), _kb,                         \
                                (XP), A0, A1, A2, A3);                                             \
      MTP_V18_MOE_U4_BLK32_ASYM(BM, _w.s4, _w.s5, _w.s6, _w.s7,                                    \
                                _sc1, MTP_V18_W4_SW_NZ(_sw2.y, _sc1), _kb + 1u,                    \
                                (XP), A0, A1, A2, A3);                                             \
    }                                                                                              \
  } while (0)

// Single-buffered low-GRF IQ4_XS V4 helpers (BM=1..4 + parallel dot() + L1+L3 OPT_LOAD_X4).
#define MTP_V18_MOE_SEQ8_1(Q0, Q1, K4, XP, B0, B1, B2, B3)                                         \
  { __global const float* _p = (XP) + o0 + ((K4) << 2);                                            \
    (B0) += dot((Q0), MTP_V18_MOE_LOAD_X4(_p, 0)) + dot((Q1), MTP_V18_MOE_LOAD_X4(_p, 1)); }

#define MTP_V18_MOE_SEQ8_2(Q0, Q1, K4, XP, B0, B1, B2, B3)                                         \
  MTP_V18_MOE_SEQ8_1(Q0, Q1, K4, XP, B0, B1, B2, B3)                                               \
  { __global const float* _p = (XP) + o1 + ((K4) << 2);                                            \
    (B1) += dot((Q0), MTP_V18_MOE_LOAD_X4(_p, 0)) + dot((Q1), MTP_V18_MOE_LOAD_X4(_p, 1)); }

#define MTP_V18_MOE_SEQ8_3(Q0, Q1, K4, XP, B0, B1, B2, B3)                                         \
  MTP_V18_MOE_SEQ8_2(Q0, Q1, K4, XP, B0, B1, B2, B3)                                               \
  { __global const float* _p = (XP) + o2 + ((K4) << 2);                                            \
    (B2) += dot((Q0), MTP_V18_MOE_LOAD_X4(_p, 0)) + dot((Q1), MTP_V18_MOE_LOAD_X4(_p, 1)); }

#define MTP_V18_MOE_SEQ8_4(Q0, Q1, K4, XP, B0, B1, B2, B3)                                         \
  MTP_V18_MOE_SEQ8_3(Q0, Q1, K4, XP, B0, B1, B2, B3)                                               \
  { __global const float* _p = (XP) + o3 + ((K4) << 2);                                            \
    (B3) += dot((Q0), MTP_V18_MOE_LOAD_X4(_p, 0)) + dot((Q1), MTP_V18_MOE_LOAD_X4(_p, 1)); }

#define MTP_V18_MOE_IQ4_SCALE_1(DL, B0, B1, B2, B3, A0, A1, A2, A3)                                \
  (A0) = fma((DL), (B0), (A0));

#define MTP_V18_MOE_IQ4_SCALE_2(DL, B0, B1, B2, B3, A0, A1, A2, A3)                                \
  MTP_V18_MOE_IQ4_SCALE_1(DL, B0, B1, B2, B3, A0, A1, A2, A3)                                      \
  (A1) = fma((DL), (B1), (A1));

#define MTP_V18_MOE_IQ4_SCALE_3(DL, B0, B1, B2, B3, A0, A1, A2, A3)                                \
  MTP_V18_MOE_IQ4_SCALE_2(DL, B0, B1, B2, B3, A0, A1, A2, A3)                                      \
  (A2) = fma((DL), (B2), (A2));

#define MTP_V18_MOE_IQ4_SCALE_4(DL, B0, B1, B2, B3, A0, A1, A2, A3)                                \
  MTP_V18_MOE_IQ4_SCALE_3(DL, B0, B1, B2, B3, A0, A1, A2, A3)                                      \
  (A3) = fma((DL), (B3), (A3));

#define MTP_V18_MOE_IQ4_BLK32(BM, W0, W1, W2, W3, DL, KB, XP, A0, A1, A2, A3)                      \
  do {                                                                                             \
    const uint _k4 = (KB) << 3;                                                                    \
    float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                          \
    (void)_b1; (void)_b2; (void)_b3;                                                               \
    float4 _q0, _q1;                                                                               \
    unpack_iq4_8((W0), &_q0, &_q1); MTP_V18_MOE_SEQ8_##BM(_q0, _q1, _k4 + 0u, (XP), _b0, _b1, _b2, _b3) \
    unpack_iq4_8((W1), &_q0, &_q1); MTP_V18_MOE_SEQ8_##BM(_q0, _q1, _k4 + 2u, (XP), _b0, _b1, _b2, _b3) \
    unpack_iq4_8((W2), &_q0, &_q1); MTP_V18_MOE_SEQ8_##BM(_q0, _q1, _k4 + 4u, (XP), _b0, _b1, _b2, _b3) \
    unpack_iq4_8((W3), &_q0, &_q1); MTP_V18_MOE_SEQ8_##BM(_q0, _q1, _k4 + 6u, (XP), _b0, _b1, _b2, _b3) \
    MTP_V18_MOE_IQ4_SCALE_##BM((DL), _b0, _b1, _b2, _b3, A0, A1, A2, A3)                           \
  } while (0)

#define MTP_V18_MOE_IQ4_BLK32_GEN(W0, W1, W2, W3, DL, KB, K_DIM, XP, CNT, A0, A1, A2, A3)          \
  do {                                                                                             \
    const uint _kb_off = (KB) << 5;                                                                \
    float _b0 = 0.0f, _b1 = 0.0f, _b2 = 0.0f, _b3 = 0.0f;                                          \
    if ((((K_DIM) & 3u) == 0u) && (_kb_off + 32u <= (K_DIM))) {                                    \
      const uint _k4 = (KB) << 3;                                                                  \
      for (uint _u = 0u; _u < 4u; ++_u) {                                                          \
        float4 _q0, _q1;                                                                           \
        unpack_iq4_8(MTP_V18_PICK4(_u, (W0), (W1), (W2), (W3)), &_q0, &_q1);                       \
        const uint _koff = (_k4 + (_u << 1)) << 2;                                                 \
        { __global const float* _p = (XP) + o0 + _koff;                                            \
          _b0 += dot(_q0, MTP_V18_MOE_LOAD_X4(_p, 0)) + dot(_q1, MTP_V18_MOE_LOAD_X4(_p, 1)); }    \
        if ((CNT) > 1u) { __global const float* _p = (XP) + o1 + _koff;                            \
          _b1 += dot(_q0, MTP_V18_MOE_LOAD_X4(_p, 0)) + dot(_q1, MTP_V18_MOE_LOAD_X4(_p, 1)); }    \
        if ((CNT) > 2u) { __global const float* _p = (XP) + o2 + _koff;                            \
          _b2 += dot(_q0, MTP_V18_MOE_LOAD_X4(_p, 0)) + dot(_q1, MTP_V18_MOE_LOAD_X4(_p, 1)); }    \
        if ((CNT) > 3u) { __global const float* _p = (XP) + o3 + _koff;                            \
          _b3 += dot(_q0, MTP_V18_MOE_LOAD_X4(_p, 0)) + dot(_q1, MTP_V18_MOE_LOAD_X4(_p, 1)); }    \
      }                                                                                            \
    } else {                                                                                       \
      for (uint _u = 0u; _u < 4u; ++_u) {                                                          \
        const uint _wu = MTP_V18_PICK4(_u, (W0), (W1), (W2), (W3));                                \
        for (uint _nib = 0u; _nib < 8u; ++_nib) {                                                  \
          const uint _k = _kb_off + _u * 8u + _nib;                                                \
          if (_k < (K_DIM)) {                                                                      \
            const float _qv = mtp_iq4_lookup_reg((_wu >> (_nib * 4u)) & 0xFu);                     \
            _b0 = fma(_qv, OPT_LOAD_F32((XP) + o0 + _k), _b0);                                     \
            if ((CNT) > 1u) _b1 = fma(_qv, OPT_LOAD_F32((XP) + o1 + _k), _b1);                     \
            if ((CNT) > 2u) _b2 = fma(_qv, OPT_LOAD_F32((XP) + o2 + _k), _b2);                     \
            if ((CNT) > 3u) _b3 = fma(_qv, OPT_LOAD_F32((XP) + o3 + _k), _b3);                     \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
    (A0) = fma((DL), _b0, (A0));                                                                   \
    if ((CNT) > 1u) (A1) = fma((DL), _b1, (A1));                                                   \
    if ((CNT) > 2u) (A2) = fma((DL), _b2, (A2));                                                   \
    if ((CNT) > 3u) (A3) = fma((DL), _b3, (A3));                                                   \
  } while (0)

#define MTP_V18_MOE_IQ4_SWEEP(BM, P1, P2, P3, XP, A0, A1, A2, A3)                                  \
  do {                                                                                             \
    uint _cur_sb = 0xFFFFFFFFu;                                                                    \
    float _d = 0.0f;                                                                               \
    MTP_V18_NO_UNROLL                                                                              \
    for (uint _kb = k_slice << 1; _kb < pair_end; _kb += kb_step) {                                \
      const uint _sb = _kb >> 3;                                                                   \
      if (_sb != _cur_sb) { _cur_sb = _sb; _d = u16_to_f32((P3)[_cur_sb * 8u]); }                  \
      const float _dl0 = _d * (float)(P2)[_kb * 8u];                                               \
      const float _dl1 = _d * (float)(P2)[(_kb + 1u) * 8u];                                        \
      const uint8 _w = intel_sub_group_block_read8((P1) + _kb * 32u);                              \
      MTP_V18_MOE_IQ4_BLK32(BM, _w.s0, _w.s1, _w.s2, _w.s3, _dl0, _kb, (XP), A0, A1, A2, A3);      \
      MTP_V18_MOE_IQ4_BLK32(BM, _w.s4, _w.s5, _w.s6, _w.s7, _dl1, _kb + 1u, (XP), A0, A1, A2, A3); \
    }                                                                                              \
  } while (0)

// Single-buffered low-GRF Q4_K_XE V4 sweep (BM=1..4 + deferred scaling + parallel dot_eo_pair).
#define MTP_V18_MOE_Q4K_SWEEP(BM, P1, P2, P3, XP, A0, A1, A2, A3)                                  \
  do {                                                                                             \
    uint _cur_sb = 0xFFFFFFFFu;                                                                    \
    float _d = 0.0f, _dmin = 0.0f;                                                                 \
    MTP_V18_NO_UNROLL                                                                              \
    for (uint _kb = k_slice << 1; _kb < pair_end; _kb += kb_step) {                                \
      const uint _sb = _kb >> 3;                                                                   \
      if (_sb != _cur_sb) {                                                                        \
        _cur_sb = _sb;                                                                             \
        const uint _dd = (P3)[_cur_sb * 8u];                                                       \
        _d = u16_to_f32((ushort)(_dd & 0xFFFFu));                                                  \
        _dmin = u16_to_f32((ushort)(_dd >> 16));                                                   \
      }                                                                                            \
      const ushort2 _scm = intel_sub_group_block_read_us2((P2) + _kb * 8u);                        \
      const uint8 _w = intel_sub_group_block_read8((P1) + _kb * 32u);                              \
      const float _ds0 = _d * (float)(_scm.x & 0xFFu);                                             \
      const float _nm0 = -(_dmin * (float)(_scm.x >> 8));                                          \
      const float _ds1 = _d * (float)(_scm.y & 0xFFu);                                             \
      const float _nm1 = -(_dmin * (float)(_scm.y >> 8));                                          \
      MTP_V18_MOE_U4_BLK32_ASYM(BM, _w.s0, _w.s1, _w.s2, _w.s3, _ds0, _nm0, _kb,                   \
                                (XP), A0, A1, A2, A3);                                             \
      MTP_V18_MOE_U4_BLK32_ASYM(BM, _w.s4, _w.s5, _w.s6, _w.s7, _ds1, _nm1, _kb + 1u,              \
                                (XP), A0, A1, A2, A3);                                             \
    }                                                                                              \
  } while (0)

// Shared V4 Epilogue Macros (Gate+Up SwiGLU & Down; outermost RED_G/RED_U/RED <= 2 KiB).
#define MTP_V18_EU_GU_EPILOGUE(RED_G, RED_U)                                                       \
  do {                                                                                             \
    if (k_par == 1u) {                                                                             \
      if (nb < nb_cnt_act && n < inter_active) {                                                   \
        mid_out[(ulong)(p0 + j_base + 0u) * (ulong)inter_active + (ulong)n] = mtp_silu(g0) * u0;   \
        if (cnt > 1u) mid_out[(ulong)(p0 + j_base + 1u) * (ulong)inter_active + (ulong)n] = mtp_silu(g1) * u1; \
        if (cnt > 2u) mid_out[(ulong)(p0 + j_base + 2u) * (ulong)inter_active + (ulong)n] = mtp_silu(g2) * u2; \
        if (cnt > 3u) mid_out[(ulong)(p0 + j_base + 3u) * (ulong)inter_active + (ulong)n] = mtp_silu(g3) * u3; \
      }                                                                                            \
    } else {                                                                                       \
      (RED_G)[(slot_base + 0u) * 8u + lane] = g0; (RED_U)[(slot_base + 0u) * 8u + lane] = u0;      \
      if (cnt > 1u) { (RED_G)[(slot_base + 1u) * 8u + lane] = g1; (RED_U)[(slot_base + 1u) * 8u + lane] = u1; } \
      if (cnt > 2u) { (RED_G)[(slot_base + 2u) * 8u + lane] = g2; (RED_U)[(slot_base + 2u) * 8u + lane] = u2; } \
      if (cnt > 3u) { (RED_G)[(slot_base + 3u) * 8u + lane] = g3; (RED_U)[(slot_base + 3u) * 8u + lane] = u3; } \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                \
      if (nb < nb_cnt_act && k_slice == 0u && n < inter_active) {                                  \
        const uint nb_base = local_nb * k_par * 4u;                                                \
        for (uint j = 0u; j < cnt; ++j) {                                                          \
          float gv = (RED_G)[(nb_base + j) * 8u + lane];                                           \
          float uv = (RED_U)[(nb_base + j) * 8u + lane];                                           \
          for (uint k = 1u; k < k_par; ++k) {                                                      \
            gv += (RED_G)[(nb_base + k * 4u + j) * 8u + lane];                                     \
            uv += (RED_U)[(nb_base + k * 4u + j) * 8u + lane];                                     \
          }                                                                                        \
          mid_out[(ulong)(p0 + j_base + j) * (ulong)inter_active + (ulong)n] = mtp_silu(gv) * uv;  \
        }                                                                                          \
      }                                                                                            \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                \
    }                                                                                              \
  } while (0)

#define MTP_V18_EU_DN_EPILOGUE(RED)                                                                \
  do {                                                                                             \
    if (k_par == 1u) {                                                                             \
      if (nb < nb_cnt && n < hidden_size) {                                                        \
        exp_out[(ulong)(p0 + j_base + 0u) * (ulong)hidden_size + (ulong)n] = a0;                   \
        if (cnt > 1u) exp_out[(ulong)(p0 + j_base + 1u) * (ulong)hidden_size + (ulong)n] = a1;     \
        if (cnt > 2u) exp_out[(ulong)(p0 + j_base + 2u) * (ulong)hidden_size + (ulong)n] = a2;     \
        if (cnt > 3u) exp_out[(ulong)(p0 + j_base + 3u) * (ulong)hidden_size + (ulong)n] = a3;     \
      }                                                                                            \
    } else {                                                                                       \
      (RED)[(slot_base + 0u) * 8u + lane] = a0;                                                    \
      if (cnt > 1u) (RED)[(slot_base + 1u) * 8u + lane] = a1;                                      \
      if (cnt > 2u) (RED)[(slot_base + 2u) * 8u + lane] = a2;                                      \
      if (cnt > 3u) (RED)[(slot_base + 3u) * 8u + lane] = a3;                                      \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                \
      if (nb < nb_cnt && k_slice == 0u && n < hidden_size) {                                       \
        const uint nb_base = local_nb * k_par * 4u;                                                \
        for (uint j = 0u; j < cnt; ++j) {                                                          \
          float sum = (RED)[(nb_base + j) * 8u + lane];                                            \
          for (uint k = 1u; k < k_par; ++k) sum += (RED)[(nb_base + k * 4u + j) * 8u + lane];      \
          exp_out[(ulong)(p0 + j_base + j) * (ulong)hidden_size + (ulong)n] = sum;                 \
        }                                                                                          \
      }                                                                                            \
      barrier(CLK_LOCAL_MEM_FENCE);                                                                \
    }                                                                                              \
  } while (0)

// Full V4 MoE Kernel Bodies (shared between xe_mtp_ops.cl & host-emulated tests).
#define MTP_V18_EU_GU_W4_V4_KERNEL_BODY(RED_G, RED_U)                                              \
  do {                                                                                             \
    if (get_local_size(0) > 64u) return;                                                           \
    const uint u_idx = get_group_id(1);                                                            \
    if (u_idx >= OPT_LOAD_U32(num_unique_dev)) return;                                             \
    const uint sg_id = get_sub_group_id();                                                         \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint total_sgs = get_local_size(0) >> 3;                                                 \
    const uint nb_per_wg = total_sgs / k_par;                                                      \
    const uint local_nb = sg_id / k_par;                                                           \
    const uint k_slice = sg_id - local_nb * k_par;                                                 \
    const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                        \
    const uint nb_cnt_act = (inter_active + 7u) >> 3;                                              \
    const uint nb_cnt_full = (inter_full + 7u) >> 3;                                               \
    const uint n = nb * 8u + lane;                                                                 \
    const uint e = OPT_LOAD_U32(unique_expert_ids + u_idx);                                        \
    const uint p0 = OPT_LOAD_U32(unique_pair_offsets + u_idx);                                     \
    const uint total_cnt = OPT_LOAD_U32(unique_pair_counts + u_idx);                               \
    __global const uchar* wg_ptr = W_gate_exps + (ulong)e * gate_stride;                           \
    __global const uchar* wu_ptr = W_up_exps + (ulong)e * up_stride;                               \
    const uint gs = 32u << gs_shift;                                                               \
    const uint k_pad = (hidden_size + gs - 1u) & ~(gs - 1u);                                       \
    const uint kb32 = k_pad >> 5;                                                                  \
    const uint num_kg = kb32 >> gs_shift;                                                          \
    const ulong p1_bytes = (ulong)nb_cnt_full * (ulong)kb32 * 128ul;                               \
    const ulong p2_bytes = (ulong)nb_cnt_full * (ulong)num_kg * 16ul;                              \
    const uint full_kb32 = hidden_size >> 5;                                                       \
    const uint active_kb = (hidden_size + 31u) >> 5;                                               \
    const uint pair_end = full_kb32 & ~1u;                                                         \
    const uint kb_step = k_par << 1;                                                               \
    const uint nb_safe = (nb < nb_cnt_act) ? nb : 0u;                                              \
    __global const uint* gp1 = (__global const uint*)wg_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul; \
    __global const ushort* gp2 =                                                                   \
        (__global const ushort*)(wg_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;      \
    __global const ushort* gp3 = (__global const ushort*)(wg_ptr + p1_bytes + p2_bytes) +          \
                                 ((ulong)nb_safe * (ulong)num_kg) * 8ul;                           \
    __global const uint* up1 = (__global const uint*)wu_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul; \
    __global const ushort* up2 =                                                                   \
        (__global const ushort*)(wu_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg) * 8ul;      \
    __global const ushort* up3 = (__global const ushort*)(wu_ptr + p1_bytes + p2_bytes) +          \
                                 ((ulong)nb_safe * (ulong)num_kg) * 8ul;                           \
    const uint slot_base = sg_id * 4u;                                                             \
    for (uint j_base = 0u; j_base < total_cnt; j_base += 4u) {                                     \
      const uint cnt = min(4u, total_cnt - j_base);                                                \
      const uint o0 = OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 0u) * hidden_size;             \
      const uint o1 = (cnt > 1u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 1u) * hidden_size) : o0; \
      const uint o2 = (cnt > 2u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 2u) * hidden_size) : o0; \
      const uint o3 = (cnt > 3u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 3u) * hidden_size) : o0; \
      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;                                            \
      float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;                                            \
      if (nb < nb_cnt_act) {                                                                       \
        if (gs_shift == 0u && ((hidden_size & 3u) == 0u)) {                                        \
          if (has_zp == 0u) {                                                                      \
            if (cnt == 1u) {                                                                       \
              MTP_V18_MOE_W4_SYM_SWEEP(1, gp1, gp2, X, g0, g1, g2, g3);                            \
              MTP_V18_MOE_W4_SYM_SWEEP(1, up1, up2, X, u0, u1, u2, u3);                            \
            } else if (cnt == 2u) {                                                                \
              MTP_V18_MOE_W4_SYM_SWEEP(2, gp1, gp2, X, g0, g1, g2, g3);                            \
              MTP_V18_MOE_W4_SYM_SWEEP(2, up1, up2, X, u0, u1, u2, u3);                            \
            } else if (cnt == 3u) {                                                                \
              MTP_V18_MOE_W4_SYM_SWEEP(3, gp1, gp2, X, g0, g1, g2, g3);                            \
              MTP_V18_MOE_W4_SYM_SWEEP(3, up1, up2, X, u0, u1, u2, u3);                            \
            } else {                                                                               \
              MTP_V18_MOE_W4_SYM_SWEEP(4, gp1, gp2, X, g0, g1, g2, g3);                            \
              MTP_V18_MOE_W4_SYM_SWEEP(4, up1, up2, X, u0, u1, u2, u3);                            \
            }                                                                                      \
          } else if (has_zp == 2u) {                                                               \
            if (cnt == 1u) {                                                                       \
              MTP_V18_MOE_W4_SWZP_SWEEP(1, gp1, gp2, X, g0, g1, g2, g3);                           \
              MTP_V18_MOE_W4_SWZP_SWEEP(1, up1, up2, X, u0, u1, u2, u3);                           \
            } else if (cnt == 2u) {                                                                \
              MTP_V18_MOE_W4_SWZP_SWEEP(2, gp1, gp2, X, g0, g1, g2, g3);                           \
              MTP_V18_MOE_W4_SWZP_SWEEP(2, up1, up2, X, u0, u1, u2, u3);                           \
            } else if (cnt == 3u) {                                                                \
              MTP_V18_MOE_W4_SWZP_SWEEP(3, gp1, gp2, X, g0, g1, g2, g3);                           \
              MTP_V18_MOE_W4_SWZP_SWEEP(3, up1, up2, X, u0, u1, u2, u3);                           \
            } else {                                                                               \
              MTP_V18_MOE_W4_SWZP_SWEEP(4, gp1, gp2, X, g0, g1, g2, g3);                           \
              MTP_V18_MOE_W4_SWZP_SWEEP(4, up1, up2, X, u0, u1, u2, u3);                           \
            }                                                                                      \
          } else {                                                                                 \
            if (cnt == 1u) {                                                                       \
              MTP_V18_MOE_W4_ASYM_SWEEP(1, gp1, gp2, gp3, X, g0, g1, g2, g3);                      \
              MTP_V18_MOE_W4_ASYM_SWEEP(1, up1, up2, up3, X, u0, u1, u2, u3);                      \
            } else if (cnt == 2u) {                                                                \
              MTP_V18_MOE_W4_ASYM_SWEEP(2, gp1, gp2, gp3, X, g0, g1, g2, g3);                      \
              MTP_V18_MOE_W4_ASYM_SWEEP(2, up1, up2, up3, X, u0, u1, u2, u3);                      \
            } else if (cnt == 3u) {                                                                \
              MTP_V18_MOE_W4_ASYM_SWEEP(3, gp1, gp2, gp3, X, g0, g1, g2, g3);                      \
              MTP_V18_MOE_W4_ASYM_SWEEP(3, up1, up2, up3, X, u0, u1, u2, u3);                      \
            } else {                                                                               \
              MTP_V18_MOE_W4_ASYM_SWEEP(4, gp1, gp2, gp3, X, g0, g1, g2, g3);                      \
              MTP_V18_MOE_W4_ASYM_SWEEP(4, up1, up2, up3, X, u0, u1, u2, u3);                      \
            }                                                                                      \
          }                                                                                        \
          if (k_slice == 0u) {                                                                     \
            for (uint _kbt = pair_end; _kbt < active_kb; ++_kbt) {                                 \
              const uint _kg8 = _kbt * 8u + lane;                                                  \
              {                                                                                    \
                const ushort _sw = gp2[_kg8];                                                      \
                const float _sc = (has_zp == 2u) ? MTP_V18_W4_SW_SCALE(_sw) : u16_to_f32(_sw);     \
                const float _nz = (has_zp == 2u)                                                   \
                                      ? MTP_V18_W4_SW_NZ(_sw, _sc)                                 \
                                      : ((has_zp != 0u) ? -u16_to_f32(gp3[_kg8]) : (-8.0f * _sc)); \
                const uint4 _w4 = intel_sub_group_block_read4(gp1 + _kbt * 32u);                   \
                MTP_V18_MOE_U4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kbt, hidden_size,  \
                                         X, cnt, g0, g1, g2, g3);                                  \
              }                                                                                    \
              {                                                                                    \
                const ushort _sw = up2[_kg8];                                                      \
                const float _sc = (has_zp == 2u) ? MTP_V18_W4_SW_SCALE(_sw) : u16_to_f32(_sw);     \
                const float _nz = (has_zp == 2u)                                                   \
                                      ? MTP_V18_W4_SW_NZ(_sw, _sc)                                 \
                                      : ((has_zp != 0u) ? -u16_to_f32(up3[_kg8]) : (-8.0f * _sc)); \
                const uint4 _w4 = intel_sub_group_block_read4(up1 + _kbt * 32u);                   \
                MTP_V18_MOE_U4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kbt, hidden_size,  \
                                         X, cnt, u0, u1, u2, u3);                                  \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        } else {                                                                                   \
          MTP_V18_NO_UNROLL                                                                        \
          for (uint _kb = k_slice; _kb < active_kb; _kb += k_par) {                                \
            const uint _kg8 = (_kb >> gs_shift) * 8u + lane;                                       \
            const ushort _sw = gp2[_kg8];                                                          \
            const float _sc = (has_zp == 2u) ? MTP_V18_W4_SW_SCALE(_sw) : u16_to_f32(_sw);         \
            const float _nz = (has_zp == 2u)                                                       \
                                  ? MTP_V18_W4_SW_NZ(_sw, _sc)                                     \
                                  : ((has_zp != 0u) ? -u16_to_f32(gp3[_kg8]) : (-8.0f * _sc));     \
            const uint4 _w4 = intel_sub_group_block_read4(gp1 + _kb * 32u);                        \
            MTP_V18_MOE_U4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kb, hidden_size,       \
                                     X, cnt, g0, g1, g2, g3);                                      \
          }                                                                                        \
          MTP_V18_NO_UNROLL                                                                        \
          for (uint _kb = k_slice; _kb < active_kb; _kb += k_par) {                                \
            const uint _kg8 = (_kb >> gs_shift) * 8u + lane;                                       \
            const ushort _sw = up2[_kg8];                                                          \
            const float _sc = (has_zp == 2u) ? MTP_V18_W4_SW_SCALE(_sw) : u16_to_f32(_sw);         \
            const float _nz = (has_zp == 2u)                                                       \
                                  ? MTP_V18_W4_SW_NZ(_sw, _sc)                                     \
                                  : ((has_zp != 0u) ? -u16_to_f32(up3[_kg8]) : (-8.0f * _sc));     \
            const uint4 _w4 = intel_sub_group_block_read4(up1 + _kb * 32u);                        \
            MTP_V18_MOE_U4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kb, hidden_size,       \
                                     X, cnt, u0, u1, u2, u3);                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
      MTP_V18_EU_GU_EPILOGUE((RED_G), (RED_U));                                                    \
    }                                                                                              \
  } while (0)

#define MTP_V18_EU_DN_W4_V4_KERNEL_BODY(RED)                                                       \
  do {                                                                                             \
    if (get_local_size(0) > 64u) return;                                                           \
    const uint u_idx = get_group_id(1);                                                            \
    if (u_idx >= OPT_LOAD_U32(num_unique_dev)) return;                                             \
    const uint sg_id = get_sub_group_id();                                                         \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint total_sgs = get_local_size(0) >> 3;                                                 \
    const uint nb_per_wg = total_sgs / k_par;                                                      \
    const uint local_nb = sg_id / k_par;                                                           \
    const uint k_slice = sg_id - local_nb * k_par;                                                 \
    const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                        \
    const uint nb_cnt = (hidden_size + 7u) >> 3;                                                   \
    const uint n = nb * 8u + lane;                                                                 \
    const uint e = OPT_LOAD_U32(unique_expert_ids + u_idx);                                        \
    const uint p0 = OPT_LOAD_U32(unique_pair_offsets + u_idx);                                     \
    const uint total_cnt = OPT_LOAD_U32(unique_pair_counts + u_idx);                               \
    __global const uchar* wd_ptr = W_down_exps + (ulong)e * down_stride;                           \
    const uint gs = 32u << gs_shift;                                                               \
    const uint k_pad_full = (inter_full + gs - 1u) & ~(gs - 1u);                                   \
    const uint kb32_full = k_pad_full >> 5;                                                        \
    const uint num_kg_full = kb32_full >> gs_shift;                                                \
    const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32_full * 128ul;                               \
    const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg_full * 16ul;                              \
    const uint full_kb32 = inter_active >> 5;                                                      \
    const uint active_kb = (inter_active + 31u) >> 5;                                              \
    const uint pair_end = full_kb32 & ~1u;                                                         \
    const uint kb_step = k_par << 1;                                                               \
    const uint nb_safe = (nb < nb_cnt) ? nb : 0u;                                                  \
    __global const uint* dp1 =                                                                     \
        (__global const uint*)wd_ptr + ((ulong)nb_safe * (ulong)kb32_full) * 32ul;                 \
    __global const ushort* dp2 =                                                                   \
        (__global const ushort*)(wd_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)num_kg_full) * 8ul; \
    __global const ushort* dp3 = (__global const ushort*)(wd_ptr + p1_bytes + p2_bytes) +          \
                                 ((ulong)nb_safe * (ulong)num_kg_full) * 8ul;                      \
    const uint slot_base = sg_id * 4u;                                                             \
    for (uint j_base = 0u; j_base < total_cnt; j_base += 4u) {                                     \
      const uint cnt = min(4u, total_cnt - j_base);                                                \
      const uint o0 = (p0 + j_base + 0u) * inter_active;                                           \
      const uint o1 = (cnt > 1u) ? ((p0 + j_base + 1u) * inter_active) : o0;                       \
      const uint o2 = (cnt > 2u) ? ((p0 + j_base + 2u) * inter_active) : o0;                       \
      const uint o3 = (cnt > 3u) ? ((p0 + j_base + 3u) * inter_active) : o0;                       \
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                                            \
      if (nb < nb_cnt) {                                                                           \
        if (gs_shift == 0u && ((inter_active & 3u) == 0u)) {                                       \
          if (has_zp == 0u) {                                                                      \
            if (cnt == 1u) {                                                                       \
              MTP_V18_MOE_W4_SYM_SWEEP(1, dp1, dp2, mid_in, a0, a1, a2, a3);                       \
            } else if (cnt == 2u) {                                                                \
              MTP_V18_MOE_W4_SYM_SWEEP(2, dp1, dp2, mid_in, a0, a1, a2, a3);                       \
            } else if (cnt == 3u) {                                                                \
              MTP_V18_MOE_W4_SYM_SWEEP(3, dp1, dp2, mid_in, a0, a1, a2, a3);                       \
            } else {                                                                               \
              MTP_V18_MOE_W4_SYM_SWEEP(4, dp1, dp2, mid_in, a0, a1, a2, a3);                       \
            }                                                                                      \
          } else if (has_zp == 2u) {                                                               \
            if (cnt == 1u) {                                                                       \
              MTP_V18_MOE_W4_SWZP_SWEEP(1, dp1, dp2, mid_in, a0, a1, a2, a3);                      \
            } else if (cnt == 2u) {                                                                \
              MTP_V18_MOE_W4_SWZP_SWEEP(2, dp1, dp2, mid_in, a0, a1, a2, a3);                      \
            } else if (cnt == 3u) {                                                                \
              MTP_V18_MOE_W4_SWZP_SWEEP(3, dp1, dp2, mid_in, a0, a1, a2, a3);                      \
            } else {                                                                               \
              MTP_V18_MOE_W4_SWZP_SWEEP(4, dp1, dp2, mid_in, a0, a1, a2, a3);                      \
            }                                                                                      \
          } else {                                                                                 \
            if (cnt == 1u) {                                                                       \
              MTP_V18_MOE_W4_ASYM_SWEEP(1, dp1, dp2, dp3, mid_in, a0, a1, a2, a3);                 \
            } else if (cnt == 2u) {                                                                \
              MTP_V18_MOE_W4_ASYM_SWEEP(2, dp1, dp2, dp3, mid_in, a0, a1, a2, a3);                 \
            } else if (cnt == 3u) {                                                                \
              MTP_V18_MOE_W4_ASYM_SWEEP(3, dp1, dp2, dp3, mid_in, a0, a1, a2, a3);                 \
            } else {                                                                               \
              MTP_V18_MOE_W4_ASYM_SWEEP(4, dp1, dp2, dp3, mid_in, a0, a1, a2, a3);                 \
            }                                                                                      \
          }                                                                                        \
          if (k_slice == 0u) {                                                                     \
            for (uint _kbt = pair_end; _kbt < active_kb; ++_kbt) {                                 \
              const uint _kg8 = _kbt * 8u + lane;                                                  \
              const ushort _sw = dp2[_kg8];                                                        \
              const float _sc = (has_zp == 2u) ? MTP_V18_W4_SW_SCALE(_sw) : u16_to_f32(_sw);       \
              const float _nz = (has_zp == 2u)                                                     \
                                    ? MTP_V18_W4_SW_NZ(_sw, _sc)                                   \
                                    : ((has_zp != 0u) ? -u16_to_f32(dp3[_kg8]) : (-8.0f * _sc));   \
              const uint4 _w4 = intel_sub_group_block_read4(dp1 + _kbt * 32u);                     \
              MTP_V18_MOE_U4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kbt, inter_active,   \
                                       mid_in, cnt, a0, a1, a2, a3);                               \
            }                                                                                      \
          }                                                                                        \
        } else {                                                                                   \
          MTP_V18_NO_UNROLL                                                                        \
          for (uint _kb = k_slice; _kb < active_kb; _kb += k_par) {                                \
            const uint _kg8 = (_kb >> gs_shift) * 8u + lane;                                       \
            const ushort _sw = dp2[_kg8];                                                          \
            const float _sc = (has_zp == 2u) ? MTP_V18_W4_SW_SCALE(_sw) : u16_to_f32(_sw);         \
            const float _nz = (has_zp == 2u)                                                       \
                                  ? MTP_V18_W4_SW_NZ(_sw, _sc)                                     \
                                  : ((has_zp != 0u) ? -u16_to_f32(dp3[_kg8]) : (-8.0f * _sc));     \
            const uint4 _w4 = intel_sub_group_block_read4(dp1 + _kb * 32u);                        \
            MTP_V18_MOE_U4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _sc, _nz, _kb, inter_active,      \
                                     mid_in, cnt, a0, a1, a2, a3);                                 \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
      MTP_V18_EU_DN_EPILOGUE((RED));                                                               \
    }                                                                                              \
  } while (0)

#define MTP_V18_EU_GU_IQ4_V4_KERNEL_BODY(RED_G, RED_U)                                             \
  do {                                                                                             \
    if (get_local_size(0) > 64u) return;                                                           \
    const uint u_idx = get_group_id(1);                                                            \
    if (u_idx >= OPT_LOAD_U32(num_unique_dev)) return;                                             \
    const uint sg_id = get_sub_group_id();                                                         \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint total_sgs = get_local_size(0) >> 3;                                                 \
    const uint nb_per_wg = total_sgs / k_par;                                                      \
    const uint local_nb = sg_id / k_par;                                                           \
    const uint k_slice = sg_id - local_nb * k_par;                                                 \
    const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                        \
    const uint nb_cnt_act = (inter_active + 7u) >> 3;                                              \
    const uint nb_cnt_full = (inter_full + 7u) >> 3;                                               \
    const uint n = nb * 8u + lane;                                                                 \
    const uint e = OPT_LOAD_U32(unique_expert_ids + u_idx);                                        \
    const uint p0 = OPT_LOAD_U32(unique_pair_offsets + u_idx);                                     \
    const uint total_cnt = OPT_LOAD_U32(unique_pair_counts + u_idx);                               \
    __global const uchar* wg_ptr = W_gate_exps + (ulong)e * gate_stride;                           \
    __global const uchar* wu_ptr = W_up_exps + (ulong)e * up_stride;                               \
    const uint k_pad = (hidden_size + 255u) & ~255u;                                               \
    const uint kb32 = k_pad >> 5;                                                                  \
    const uint kb256 = k_pad >> 8;                                                                 \
    const ulong p1_bytes = (ulong)nb_cnt_full * (ulong)kb32 * 128ul;                               \
    const ulong p2_bytes = (ulong)nb_cnt_full * (ulong)kb32 * 8ul;                                 \
    const uint full_kb32 = hidden_size >> 5;                                                       \
    const uint active_kb = (hidden_size + 31u) >> 5;                                               \
    const uint pair_end = full_kb32 & ~1u;                                                         \
    const uint kb_step = k_par << 1;                                                               \
    const uint nb_safe = (nb < nb_cnt_act) ? nb : 0u;                                              \
    __global const uint* gp1 = (__global const uint*)wg_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul; \
    __global const char* gp2 =                                                                     \
        (__global const char*)(wg_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)kb32) * 8ul + lane;   \
    __global const ushort* gp3 = (__global const ushort*)(wg_ptr + p1_bytes + p2_bytes) +          \
                                 ((ulong)nb_safe * (ulong)kb256) * 8ul + lane;                     \
    __global const uint* up1 = (__global const uint*)wu_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul; \
    __global const char* up2 =                                                                     \
        (__global const char*)(wu_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)kb32) * 8ul + lane;   \
    __global const ushort* up3 = (__global const ushort*)(wu_ptr + p1_bytes + p2_bytes) +          \
                                 ((ulong)nb_safe * (ulong)kb256) * 8ul + lane;                     \
    const uint slot_base = sg_id * 4u;                                                             \
    for (uint j_base = 0u; j_base < total_cnt; j_base += 4u) {                                     \
      const uint cnt = min(4u, total_cnt - j_base);                                                \
      const uint o0 = OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 0u) * hidden_size;             \
      const uint o1 = (cnt > 1u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 1u) * hidden_size) : o0; \
      const uint o2 = (cnt > 2u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 2u) * hidden_size) : o0; \
      const uint o3 = (cnt > 3u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 3u) * hidden_size) : o0; \
      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;                                            \
      float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;                                            \
      if (nb < nb_cnt_act) {                                                                       \
        if ((hidden_size & 3u) == 0u) {                                                            \
          if (cnt == 1u) {                                                                         \
            MTP_V18_MOE_IQ4_SWEEP(1, gp1, gp2, gp3, X, g0, g1, g2, g3);                            \
            MTP_V18_MOE_IQ4_SWEEP(1, up1, up2, up3, X, u0, u1, u2, u3);                            \
          } else if (cnt == 2u) {                                                                  \
            MTP_V18_MOE_IQ4_SWEEP(2, gp1, gp2, gp3, X, g0, g1, g2, g3);                            \
            MTP_V18_MOE_IQ4_SWEEP(2, up1, up2, up3, X, u0, u1, u2, u3);                            \
          } else if (cnt == 3u) {                                                                  \
            MTP_V18_MOE_IQ4_SWEEP(3, gp1, gp2, gp3, X, g0, g1, g2, g3);                            \
            MTP_V18_MOE_IQ4_SWEEP(3, up1, up2, up3, X, u0, u1, u2, u3);                            \
          } else {                                                                                 \
            MTP_V18_MOE_IQ4_SWEEP(4, gp1, gp2, gp3, X, g0, g1, g2, g3);                            \
            MTP_V18_MOE_IQ4_SWEEP(4, up1, up2, up3, X, u0, u1, u2, u3);                            \
          }                                                                                        \
          if (k_slice == 0u) {                                                                     \
            for (uint _kbt = pair_end; _kbt < active_kb; ++_kbt) {                                 \
              {                                                                                    \
                const float _dl = u16_to_f32(gp3[(_kbt >> 3) * 8u]) * (float)gp2[_kbt * 8u];       \
                const uint4 _w4 = intel_sub_group_block_read4(gp1 + _kbt * 32u);                   \
                MTP_V18_MOE_IQ4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kbt, hidden_size,      \
                                          X, cnt, g0, g1, g2, g3);                                 \
              }                                                                                    \
              {                                                                                    \
                const float _dl = u16_to_f32(up3[(_kbt >> 3) * 8u]) * (float)up2[_kbt * 8u];       \
                const uint4 _w4 = intel_sub_group_block_read4(up1 + _kbt * 32u);                   \
                MTP_V18_MOE_IQ4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kbt, hidden_size,      \
                                          X, cnt, u0, u1, u2, u3);                                 \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        } else {                                                                                   \
          MTP_V18_NO_UNROLL                                                                        \
          for (uint _kb = k_slice; _kb < active_kb; _kb += k_par) {                                \
            const float _dl = u16_to_f32(gp3[(_kb >> 3) * 8u]) * (float)gp2[_kb * 8u];             \
            const uint4 _w4 = intel_sub_group_block_read4(gp1 + _kb * 32u);                        \
            MTP_V18_MOE_IQ4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kb, hidden_size,           \
                                      X, cnt, g0, g1, g2, g3);                                     \
          }                                                                                        \
          MTP_V18_NO_UNROLL                                                                        \
          for (uint _kb = k_slice; _kb < active_kb; _kb += k_par) {                                \
            const float _dl = u16_to_f32(up3[(_kb >> 3) * 8u]) * (float)up2[_kb * 8u];             \
            const uint4 _w4 = intel_sub_group_block_read4(up1 + _kb * 32u);                        \
            MTP_V18_MOE_IQ4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kb, hidden_size,           \
                                      X, cnt, u0, u1, u2, u3);                                     \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
      MTP_V18_EU_GU_EPILOGUE((RED_G), (RED_U));                                                    \
    }                                                                                              \
  } while (0)

#define MTP_V18_EU_DN_IQ4_V4_KERNEL_BODY(RED)                                                      \
  do {                                                                                             \
    if (get_local_size(0) > 64u) return;                                                           \
    const uint u_idx = get_group_id(1);                                                            \
    if (u_idx >= OPT_LOAD_U32(num_unique_dev)) return;                                             \
    const uint sg_id = get_sub_group_id();                                                         \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint total_sgs = get_local_size(0) >> 3;                                                 \
    const uint nb_per_wg = total_sgs / k_par;                                                      \
    const uint local_nb = sg_id / k_par;                                                           \
    const uint k_slice = sg_id - local_nb * k_par;                                                 \
    const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                        \
    const uint nb_cnt = (hidden_size + 7u) >> 3;                                                   \
    const uint n = nb * 8u + lane;                                                                 \
    const uint e = OPT_LOAD_U32(unique_expert_ids + u_idx);                                        \
    const uint p0 = OPT_LOAD_U32(unique_pair_offsets + u_idx);                                     \
    const uint total_cnt = OPT_LOAD_U32(unique_pair_counts + u_idx);                               \
    __global const uchar* wd_ptr = W_down_exps + (ulong)e * down_stride;                           \
    const uint k_pad_full = (inter_full + 255u) & ~255u;                                           \
    const uint kb32_full = k_pad_full >> 5;                                                        \
    const uint kb256_full = k_pad_full >> 8;                                                       \
    const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32_full * 128ul;                               \
    const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32_full * 8ul;                                 \
    const uint full_kb32 = inter_active >> 5;                                                      \
    const uint active_kb = (inter_active + 31u) >> 5;                                              \
    const uint pair_end = full_kb32 & ~1u;                                                         \
    const uint kb_step = k_par << 1;                                                               \
    const uint nb_safe = (nb < nb_cnt) ? nb : 0u;                                                  \
    __global const uint* dp1 =                                                                     \
        (__global const uint*)wd_ptr + ((ulong)nb_safe * (ulong)kb32_full) * 32ul;                 \
    __global const char* dp2 = (__global const char*)(wd_ptr + p1_bytes) +                         \
                               ((ulong)nb_safe * (ulong)kb32_full) * 8ul + lane;                   \
    __global const ushort* dp3 = (__global const ushort*)(wd_ptr + p1_bytes + p2_bytes) +          \
                                 ((ulong)nb_safe * (ulong)kb256_full) * 8ul + lane;                \
    const uint slot_base = sg_id * 4u;                                                             \
    for (uint j_base = 0u; j_base < total_cnt; j_base += 4u) {                                     \
      const uint cnt = min(4u, total_cnt - j_base);                                                \
      const uint o0 = (p0 + j_base + 0u) * inter_active;                                           \
      const uint o1 = (cnt > 1u) ? ((p0 + j_base + 1u) * inter_active) : o0;                       \
      const uint o2 = (cnt > 2u) ? ((p0 + j_base + 2u) * inter_active) : o0;                       \
      const uint o3 = (cnt > 3u) ? ((p0 + j_base + 3u) * inter_active) : o0;                       \
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                                            \
      if (nb < nb_cnt) {                                                                           \
        if ((inter_active & 3u) == 0u) {                                                           \
          if (cnt == 1u) {                                                                         \
            MTP_V18_MOE_IQ4_SWEEP(1, dp1, dp2, dp3, mid_in, a0, a1, a2, a3);                       \
          } else if (cnt == 2u) {                                                                  \
            MTP_V18_MOE_IQ4_SWEEP(2, dp1, dp2, dp3, mid_in, a0, a1, a2, a3);                       \
          } else if (cnt == 3u) {                                                                  \
            MTP_V18_MOE_IQ4_SWEEP(3, dp1, dp2, dp3, mid_in, a0, a1, a2, a3);                       \
          } else {                                                                                 \
            MTP_V18_MOE_IQ4_SWEEP(4, dp1, dp2, dp3, mid_in, a0, a1, a2, a3);                       \
          }                                                                                        \
          if (k_slice == 0u) {                                                                     \
            for (uint _kbt = pair_end; _kbt < active_kb; ++_kbt) {                                 \
              const float _dl = u16_to_f32(dp3[(_kbt >> 3) * 8u]) * (float)dp2[_kbt * 8u];         \
              const uint4 _w4 = intel_sub_group_block_read4(dp1 + _kbt * 32u);                     \
              MTP_V18_MOE_IQ4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kbt, inter_active,       \
                                        mid_in, cnt, a0, a1, a2, a3);                              \
            }                                                                                      \
          }                                                                                        \
        } else {                                                                                   \
          MTP_V18_NO_UNROLL                                                                        \
          for (uint _kb = k_slice; _kb < active_kb; _kb += k_par) {                                \
            const float _dl = u16_to_f32(dp3[(_kb >> 3) * 8u]) * (float)dp2[_kb * 8u];             \
            const uint4 _w4 = intel_sub_group_block_read4(dp1 + _kb * 32u);                        \
            MTP_V18_MOE_IQ4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _dl, _kb, inter_active,          \
                                      mid_in, cnt, a0, a1, a2, a3);                                \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
      MTP_V18_EU_DN_EPILOGUE((RED));                                                               \
    }                                                                                              \
  } while (0)

#define MTP_V18_EU_GU_Q4K_V4_KERNEL_BODY(RED_G, RED_U)                                             \
  do {                                                                                             \
    if (get_local_size(0) > 64u) return;                                                           \
    const uint u_idx = get_group_id(1);                                                            \
    if (u_idx >= OPT_LOAD_U32(num_unique_dev)) return;                                             \
    const uint sg_id = get_sub_group_id();                                                         \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint total_sgs = get_local_size(0) >> 3;                                                 \
    const uint nb_per_wg = total_sgs / k_par;                                                      \
    const uint local_nb = sg_id / k_par;                                                           \
    const uint k_slice = sg_id - local_nb * k_par;                                                 \
    const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                        \
    const uint nb_cnt_act = (inter_active + 7u) >> 3;                                              \
    const uint nb_cnt_full = (inter_full + 7u) >> 3;                                               \
    const uint n = nb * 8u + lane;                                                                 \
    const uint e = OPT_LOAD_U32(unique_expert_ids + u_idx);                                        \
    const uint p0 = OPT_LOAD_U32(unique_pair_offsets + u_idx);                                     \
    const uint total_cnt = OPT_LOAD_U32(unique_pair_counts + u_idx);                               \
    __global const uchar* wg_ptr = W_gate_exps + (ulong)e * gate_stride;                           \
    __global const uchar* wu_ptr = W_up_exps + (ulong)e * up_stride;                               \
    const uint k_pad = (hidden_size + 255u) & ~255u;                                               \
    const uint kb32 = k_pad >> 5;                                                                  \
    const uint kb256 = k_pad >> 8;                                                                 \
    const ulong p1_bytes = (ulong)nb_cnt_full * (ulong)kb32 * 128ul;                               \
    const ulong p2_bytes = (ulong)nb_cnt_full * (ulong)kb32 * 16ul;                                \
    const uint full_kb32 = hidden_size >> 5;                                                       \
    const uint active_kb = (hidden_size + 31u) >> 5;                                               \
    const uint pair_end = full_kb32 & ~1u;                                                         \
    const uint kb_step = k_par << 1;                                                               \
    const uint nb_safe = (nb < nb_cnt_act) ? nb : 0u;                                              \
    __global const uint* gp1 = (__global const uint*)wg_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul; \
    __global const ushort* gp2 =                                                                   \
        (__global const ushort*)(wg_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)kb32) * 8ul;        \
    __global const uint* gp3 = (__global const uint*)(wg_ptr + p1_bytes + p2_bytes) +              \
                               ((ulong)nb_safe * (ulong)kb256) * 8ul + lane;                       \
    __global const uint* up1 = (__global const uint*)wu_ptr + ((ulong)nb_safe * (ulong)kb32) * 32ul; \
    __global const ushort* up2 =                                                                   \
        (__global const ushort*)(wu_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)kb32) * 8ul;        \
    __global const uint* up3 = (__global const uint*)(wu_ptr + p1_bytes + p2_bytes) +              \
                               ((ulong)nb_safe * (ulong)kb256) * 8ul + lane;                       \
    const uint slot_base = sg_id * 4u;                                                             \
    for (uint j_base = 0u; j_base < total_cnt; j_base += 4u) {                                     \
      const uint cnt = min(4u, total_cnt - j_base);                                                \
      const uint o0 = OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 0u) * hidden_size;             \
      const uint o1 = (cnt > 1u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 1u) * hidden_size) : o0; \
      const uint o2 = (cnt > 2u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 2u) * hidden_size) : o0; \
      const uint o3 = (cnt > 3u) ? (OPT_LOAD_U32(sorted_token_ids + p0 + j_base + 3u) * hidden_size) : o0; \
      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;                                            \
      float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;                                            \
      if (nb < nb_cnt_act) {                                                                       \
        if ((hidden_size & 3u) == 0u) {                                                            \
          if (cnt == 1u) {                                                                         \
            MTP_V18_MOE_Q4K_SWEEP(1, gp1, gp2, gp3, X, g0, g1, g2, g3);                            \
            MTP_V18_MOE_Q4K_SWEEP(1, up1, up2, up3, X, u0, u1, u2, u3);                            \
          } else if (cnt == 2u) {                                                                  \
            MTP_V18_MOE_Q4K_SWEEP(2, gp1, gp2, gp3, X, g0, g1, g2, g3);                            \
            MTP_V18_MOE_Q4K_SWEEP(2, up1, up2, up3, X, u0, u1, u2, u3);                            \
          } else if (cnt == 3u) {                                                                  \
            MTP_V18_MOE_Q4K_SWEEP(3, gp1, gp2, gp3, X, g0, g1, g2, g3);                            \
            MTP_V18_MOE_Q4K_SWEEP(3, up1, up2, up3, X, u0, u1, u2, u3);                            \
          } else {                                                                                 \
            MTP_V18_MOE_Q4K_SWEEP(4, gp1, gp2, gp3, X, g0, g1, g2, g3);                            \
            MTP_V18_MOE_Q4K_SWEEP(4, up1, up2, up3, X, u0, u1, u2, u3);                            \
          }                                                                                        \
          if (k_slice == 0u) {                                                                     \
            for (uint _kbt = pair_end; _kbt < active_kb; ++_kbt) {                                 \
              {                                                                                    \
                const uint _dd = gp3[(_kbt >> 3) * 8u];                                            \
                const ushort _scm = gp2[_kbt * 8u + lane];                                         \
                const float _ds = u16_to_f32((ushort)(_dd & 0xFFFFu)) * (float)(_scm & 0xFFu);     \
                const float _nm = -(u16_to_f32((ushort)(_dd >> 16)) * (float)(_scm >> 8));         \
                const uint4 _w4 = intel_sub_group_block_read4(gp1 + _kbt * 32u);                   \
                MTP_V18_MOE_U4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _ds, _nm, _kbt, hidden_size,  \
                                         X, cnt, g0, g1, g2, g3);                                  \
              }                                                                                    \
              {                                                                                    \
                const uint _dd = up3[(_kbt >> 3) * 8u];                                            \
                const ushort _scm = up2[_kbt * 8u + lane];                                         \
                const float _ds = u16_to_f32((ushort)(_dd & 0xFFFFu)) * (float)(_scm & 0xFFu);     \
                const float _nm = -(u16_to_f32((ushort)(_dd >> 16)) * (float)(_scm >> 8));         \
                const uint4 _w4 = intel_sub_group_block_read4(up1 + _kbt * 32u);                   \
                MTP_V18_MOE_U4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _ds, _nm, _kbt, hidden_size,  \
                                         X, cnt, u0, u1, u2, u3);                                  \
              }                                                                                    \
            }                                                                                      \
          }                                                                                        \
        } else {                                                                                   \
          MTP_V18_NO_UNROLL                                                                        \
          for (uint _kb = k_slice; _kb < active_kb; _kb += k_par) {                                \
            const uint _dd = gp3[(_kb >> 3) * 8u];                                                 \
            const ushort _scm = gp2[_kb * 8u + lane];                                              \
            const float _ds = u16_to_f32((ushort)(_dd & 0xFFFFu)) * (float)(_scm & 0xFFu);         \
            const float _nm = -(u16_to_f32((ushort)(_dd >> 16)) * (float)(_scm >> 8));             \
            const uint4 _w4 = intel_sub_group_block_read4(gp1 + _kb * 32u);                        \
            MTP_V18_MOE_U4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _ds, _nm, _kb, hidden_size,       \
                                     X, cnt, g0, g1, g2, g3);                                      \
          }                                                                                        \
          MTP_V18_NO_UNROLL                                                                        \
          for (uint _kb = k_slice; _kb < active_kb; _kb += k_par) {                                \
            const uint _dd = up3[(_kb >> 3) * 8u];                                                 \
            const ushort _scm = up2[_kb * 8u + lane];                                              \
            const float _ds = u16_to_f32((ushort)(_dd & 0xFFFFu)) * (float)(_scm & 0xFFu);         \
            const float _nm = -(u16_to_f32((ushort)(_dd >> 16)) * (float)(_scm >> 8));             \
            const uint4 _w4 = intel_sub_group_block_read4(up1 + _kb * 32u);                        \
            MTP_V18_MOE_U4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _ds, _nm, _kb, hidden_size,       \
                                     X, cnt, u0, u1, u2, u3);                                      \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
      MTP_V18_EU_GU_EPILOGUE((RED_G), (RED_U));                                                    \
    }                                                                                              \
  } while (0)

#define MTP_V18_EU_DN_Q4K_V4_KERNEL_BODY(RED)                                                      \
  do {                                                                                             \
    if (get_local_size(0) > 64u) return;                                                           \
    const uint u_idx = get_group_id(1);                                                            \
    if (u_idx >= OPT_LOAD_U32(num_unique_dev)) return;                                             \
    const uint sg_id = get_sub_group_id();                                                         \
    const uint lane = get_sub_group_local_id();                                                    \
    const uint total_sgs = get_local_size(0) >> 3;                                                 \
    const uint nb_per_wg = total_sgs / k_par;                                                      \
    const uint local_nb = sg_id / k_par;                                                           \
    const uint k_slice = sg_id - local_nb * k_par;                                                 \
    const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                        \
    const uint nb_cnt = (hidden_size + 7u) >> 3;                                                   \
    const uint n = nb * 8u + lane;                                                                 \
    const uint e = OPT_LOAD_U32(unique_expert_ids + u_idx);                                        \
    const uint p0 = OPT_LOAD_U32(unique_pair_offsets + u_idx);                                     \
    const uint total_cnt = OPT_LOAD_U32(unique_pair_counts + u_idx);                               \
    __global const uchar* wd_ptr = W_down_exps + (ulong)e * down_stride;                           \
    const uint k_pad_full = (inter_full + 255u) & ~255u;                                           \
    const uint kb32_full = k_pad_full >> 5;                                                        \
    const uint kb256_full = k_pad_full >> 8;                                                       \
    const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32_full * 128ul;                               \
    const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32_full * 16ul;                                \
    const uint full_kb32 = inter_active >> 5;                                                      \
    const uint active_kb = (inter_active + 31u) >> 5;                                              \
    const uint pair_end = full_kb32 & ~1u;                                                         \
    const uint kb_step = k_par << 1;                                                               \
    const uint nb_safe = (nb < nb_cnt) ? nb : 0u;                                                  \
    __global const uint* dp1 =                                                                     \
        (__global const uint*)wd_ptr + ((ulong)nb_safe * (ulong)kb32_full) * 32ul;                 \
    __global const ushort* dp2 =                                                                   \
        (__global const ushort*)(wd_ptr + p1_bytes) + ((ulong)nb_safe * (ulong)kb32_full) * 8ul;   \
    __global const uint* dp3 = (__global const uint*)(wd_ptr + p1_bytes + p2_bytes) +              \
                               ((ulong)nb_safe * (ulong)kb256_full) * 8ul + lane;                  \
    const uint slot_base = sg_id * 4u;                                                             \
    for (uint j_base = 0u; j_base < total_cnt; j_base += 4u) {                                     \
      const uint cnt = min(4u, total_cnt - j_base);                                                \
      const uint o0 = (p0 + j_base + 0u) * inter_active;                                           \
      const uint o1 = (cnt > 1u) ? ((p0 + j_base + 1u) * inter_active) : o0;                       \
      const uint o2 = (cnt > 2u) ? ((p0 + j_base + 2u) * inter_active) : o0;                       \
      const uint o3 = (cnt > 3u) ? ((p0 + j_base + 3u) * inter_active) : o0;                       \
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                                            \
      if (nb < nb_cnt) {                                                                           \
        if ((inter_active & 3u) == 0u) {                                                           \
          if (cnt == 1u) {                                                                         \
            MTP_V18_MOE_Q4K_SWEEP(1, dp1, dp2, dp3, mid_in, a0, a1, a2, a3);                       \
          } else if (cnt == 2u) {                                                                  \
            MTP_V18_MOE_Q4K_SWEEP(2, dp1, dp2, dp3, mid_in, a0, a1, a2, a3);                       \
          } else if (cnt == 3u) {                                                                  \
            MTP_V18_MOE_Q4K_SWEEP(3, dp1, dp2, dp3, mid_in, a0, a1, a2, a3);                       \
          } else {                                                                                 \
            MTP_V18_MOE_Q4K_SWEEP(4, dp1, dp2, dp3, mid_in, a0, a1, a2, a3);                       \
          }                                                                                        \
          if (k_slice == 0u) {                                                                     \
            for (uint _kbt = pair_end; _kbt < active_kb; ++_kbt) {                                 \
              const uint _dd = dp3[(_kbt >> 3) * 8u];                                              \
              const ushort _scm = dp2[_kbt * 8u + lane];                                           \
              const float _ds = u16_to_f32((ushort)(_dd & 0xFFFFu)) * (float)(_scm & 0xFFu);       \
              const float _nm = -(u16_to_f32((ushort)(_dd >> 16)) * (float)(_scm >> 8));           \
              const uint4 _w4 = intel_sub_group_block_read4(dp1 + _kbt * 32u);                     \
              MTP_V18_MOE_U4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _ds, _nm, _kbt, inter_active,   \
                                       mid_in, cnt, a0, a1, a2, a3);                               \
            }                                                                                      \
          }                                                                                        \
        } else {                                                                                   \
          MTP_V18_NO_UNROLL                                                                        \
          for (uint _kb = k_slice; _kb < active_kb; _kb += k_par) {                                \
            const uint _dd = dp3[(_kb >> 3) * 8u];                                                 \
            const ushort _scm = dp2[_kb * 8u + lane];                                              \
            const float _ds = u16_to_f32((ushort)(_dd & 0xFFFFu)) * (float)(_scm & 0xFFu);         \
            const float _nm = -(u16_to_f32((ushort)(_dd >> 16)) * (float)(_scm >> 8));             \
            const uint4 _w4 = intel_sub_group_block_read4(dp1 + _kb * 32u);                        \
            MTP_V18_MOE_U4_BLK32_GEN(_w4.x, _w4.y, _w4.z, _w4.w, _ds, _nm, _kb, inter_active,      \
                                     mid_in, cnt, a0, a1, a2, a3);                                 \
          }                                                                                        \
        }                                                                                          \
      }                                                                                            \
      MTP_V18_EU_DN_EPILOGUE((RED));                                                               \
    }                                                                                              \
  } while (0)

#endif  // ARCJET_XE_MTP_V18_MACROS_H_
