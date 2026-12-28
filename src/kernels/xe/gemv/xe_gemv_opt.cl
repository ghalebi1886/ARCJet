#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#if defined(__opencl_c_integer_dot_product_input_4x8bit_packed)
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#endif

#include "xe_quant_dequant.h"

// T38 (#5B): `xe_gemv_aot` compiles with `-internal_options "-cl-store-cache-default=2
// -cl-load-cache-default=5"` (`LSC_L1S_L3UC`) so single-use decode weight streams bypass the
// 8 MiB GPU L3 cache while output stores keep `L1UC_L3WB`. Hot activation vectors (`x4`, `x`,
// `x_norm`, `partials`) and routing metadata (`expert_ids`, `expert_weights`) explicitly override
// the load policy back to `LSC_LDCC_L1C_L3C` (`4` = L1 cached + L3 cached) via IGC's
// `LSCFuncsResolution` builtins (`IGCBiF_Intrinsics_Lsc.h`).
#ifndef cl_intel_pvc_lsc_validation
enum LSC_LDCC {
  LSC_LDCC_L1C_L3C = 4
};
__attribute__((pure)) uint __builtin_IB_lsc_load_global_uint(const __global uint* base,
                                                             int immElemOff,
                                                             enum LSC_LDCC cacheOpt);
__attribute__((pure)) uint4 __builtin_IB_lsc_load_global_uint4(const __global uint4* base,
                                                               int immElemOff,
                                                               enum LSC_LDCC cacheOpt);
#endif

#define OPT_LOAD_X4(X4_BASE, IMM_OFF) \
  as_float4(__builtin_IB_lsc_load_global_uint4( \
      (const __global uint4*)(X4_BASE), (int)(IMM_OFF), LSC_LDCC_L1C_L3C))

#define OPT_LOAD_F32(F_PTR) \
  as_float(__builtin_IB_lsc_load_global_uint( \
      (const __global uint*)(F_PTR), 0, LSC_LDCC_L1C_L3C))

#define OPT_LOAD_U32(U_PTR) \
  __builtin_IB_lsc_load_global_uint((const __global uint*)(U_PTR), 0, LSC_LDCC_L1C_L3C)

inline float sg8_ordered_sum8(float d) {
  return ((((((intel_sub_group_shuffle(d, 0u) + intel_sub_group_shuffle(d, 1u)) +
              intel_sub_group_shuffle(d, 2u)) +
             intel_sub_group_shuffle(d, 3u)) +
            intel_sub_group_shuffle(d, 4u)) +
           intel_sub_group_shuffle(d, 5u)) +
          intel_sub_group_shuffle(d, 6u)) +
         intel_sub_group_shuffle(d, 7u);
}

// ============================================================================
// ARCJet T07b v4: Empirically Tuned Arc 140T Decode GEMV Suite
// Combines every A/B-proven winner on Arrow Lake Arc 140T (8086:7d51):
//   1. Dense GEMV (all 7 Xe dtypes + FP32): 100% ZERO-SLM, ZERO WG barriers,
//      native SG=8 (SG=16 for FP32) Multi-WG Split-K with (X=nb_group, Y=k_slice)
//      so concurrent WGs share L1-broadcast x4[k4] with 32-bit uint loop math!
//   2. Low-GRF inner loops (<= 8 live x floats, 0 register spills):
//      - W8_XE/Q8_0_XE/FP16_XE: 256B `intel_sub_group_block_read8`
//      - W4_XE/IQ4_XS_XE/Q5_K_XE: low-GRF single-kb `block_read4`
//      - Q4_K_XE/Q6_K_XE: low-GRF 256B double-kb `block_read8` (4 cachelines/load)
//   3. 2-Launch Fused MoE SwiGLU Decode (independent gate/up vs down dtypes,
//      arbitrary inter, zero global scratch on down):
//      - Stage 1: Interleaved Gate+Up SG=8 with intra-WG k_par=2 (1024 threads)
//      - Stage 2: Single-launch Expert-Parallel SG=8 (e_par=min(top_k,8) -> 2048
//        threads, 256B SLM reduction, 0 global barrier, 0 reduction launch!)
// ============================================================================

inline float iq4_lookup_reg(uint q) {
  const uint lo = (q & 4u) ? 0xF6EADDCFu : 0xBFAD9881u;
  const uint hi = (q & 4u) ? 0x71594535u : 0x26190D01u;
  const uint word = (q & 8u) ? hi : lo;
  return (float)(char)((word >> ((q & 3u) << 3)) & 0xFFu);
}

inline __global const uchar* opt_select_weight_ptr(__global const uchar* W_base,
                                                   __global const uint* expert_ids,
                                                   uint slot_idx,
                                                   ulong expert_stride_bytes) {
  if (expert_ids == 0) return W_base;
  const uint eid = OPT_LOAD_U32(expert_ids + slot_idx);
  return (eid == 0xFFFFFFFFu) ? (__global const uchar*)0 : (W_base + (ulong)eid * expert_stride_bytes);
}

inline void opt_write_y(__global float* y, uint n, float val, float alpha, float beta) {
  if (beta == 0.0f) {
    y[n] = alpha * val;
  } else {
    y[n] = fma(alpha, val, beta * OPT_LOAD_F32(y + n));
  }
}

inline float opt_silu(float v) {
  return v / (1.0f + exp(-v));
}

inline float sum_f4(float4 v) {
  return (v.x + v.y) + (v.z + v.w);
}

inline float dot_nib8_u4(uint wu, float4 xa, float4 xb) {
  const float4 q_even = convert_float4(as_uchar4(wu & 0x0F0F0F0Fu));
  const float4 q_odd  = convert_float4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
  const float4 x_even = (float4)(xa.x, xa.z, xb.x, xb.z);
  const float4 x_odd  = (float4)(xa.y, xa.w, xb.y, xb.w);
  return dot(q_even, x_even) + dot(q_odd, x_odd);
}

inline float dot_q5_8(uint wu, uint hb, float4 xa, float4 xb) {
  const uint lo_u = wu & 0x0F0F0F0Fu;
  const uint hi_u = (wu >> 4) & 0x0F0F0F0Fu;
  const uint he = ((hb & 0x01u) << 4) | ((hb & 0x04u) << 10) |
                  ((hb & 0x10u) << 16) | ((hb & 0x40u) << 22);
  const uint hb1 = hb >> 1;
  const uint ho = ((hb1 & 0x01u) << 4) | ((hb1 & 0x04u) << 10) |
                  ((hb1 & 0x10u) << 16) | ((hb1 & 0x40u) << 22);
  const float4 q_even = convert_float4(as_uchar4(lo_u | he));
  const float4 q_odd  = convert_float4(as_uchar4(hi_u | ho));
  const float4 x_even = (float4)(xa.x, xa.z, xb.x, xb.z);
  const float4 x_odd  = (float4)(xa.y, xa.w, xb.y, xb.w);
  return dot(q_even, x_even) + dot(q_odd, x_odd);
}

inline float dot_q6_8(uint wu, uint c16, float4 xa, float4 xb) {
  const uint lo_u = wu & 0x0F0F0F0Fu;
  const uint hi_u = (wu >> 4) & 0x0F0F0F0Fu;
  const uint ce = ((c16 & 0x0003u) << 4) | ((c16 & 0x0030u) << 8) |
                  ((c16 & 0x0300u) << 12) | ((c16 & 0x3000u) << 16);
  const uint c_odd = c16 >> 2;
  const uint co = ((c_odd & 0x0003u) << 4) | ((c_odd & 0x0030u) << 8) |
                  ((c_odd & 0x0300u) << 12) | ((c_odd & 0x3000u) << 16);
  const float4 q_even = convert_float4(as_uchar4(lo_u | ce));
  const float4 q_odd  = convert_float4(as_uchar4(hi_u | co));
  const float4 x_even = (float4)(xa.x, xa.z, xb.x, xb.z);
  const float4 x_odd  = (float4)(xa.y, xa.w, xb.y, xb.w);
  return dot(q_even, x_even) + dot(q_odd, x_odd);
}

inline float dot_iq4_8(uint wu, float4 xa, float4 xb) {
  const float4 q0 = (float4)(
      iq4_lookup_reg(wu & 15u), iq4_lookup_reg((wu >> 4) & 15u),
      iq4_lookup_reg((wu >> 8) & 15u), iq4_lookup_reg((wu >> 12) & 15u));
  const float4 q1 = (float4)(
      iq4_lookup_reg((wu >> 16) & 15u), iq4_lookup_reg((wu >> 20) & 15u),
      iq4_lookup_reg((wu >> 24) & 15u), iq4_lookup_reg(wu >> 28));
  return dot(q0, xa) + dot(q1, xb);
}

// ============================================================================
// 1. Low-GRF SG=8 Range Dot Helpers (32-bit uint loop + 128-bit float4 x4!)
// ============================================================================

inline float sg8_range_w8(__global const uchar* __restrict__ W,
                          __global const float* __restrict__ x,
                          uint nb_cnt, uint nb, uint lane,
                          uint K, uint gs_shift,
                          uint kb_lo, uint kb_hi) {
  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 64ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W + (ulong)nb_cnt * (ulong)kb32 * 256ul) +
      ((ulong)nb * (ulong)num_kg) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint kb_fast_end = min(kb_hi, full_kb32);
  float acc = 0.0f;

  #pragma unroll 2
  for (uint kb = kb_lo; kb < kb_fast_end; ++kb) {
    const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u]);
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 64u);
    const uint k4 = kb << 3;
    const float s = dot(convert_float4(as_char4(w.s0)), OPT_LOAD_X4(x4 + k4, 0)) +
                    dot(convert_float4(as_char4(w.s1)), OPT_LOAD_X4(x4 + k4, 1)) +
                    dot(convert_float4(as_char4(w.s2)), OPT_LOAD_X4(x4 + k4, 2)) +
                    dot(convert_float4(as_char4(w.s3)), OPT_LOAD_X4(x4 + k4, 3)) +
                    dot(convert_float4(as_char4(w.s4)), OPT_LOAD_X4(x4 + k4, 4)) +
                    dot(convert_float4(as_char4(w.s5)), OPT_LOAD_X4(x4 + k4, 5)) +
                    dot(convert_float4(as_char4(w.s6)), OPT_LOAD_X4(x4 + k4, 6)) +
                    dot(convert_float4(as_char4(w.s7)), OPT_LOAD_X4(x4 + k4, 7));
    acc = fma(sc, s, acc);
  }
  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) {
    const uint kb = full_kb32;
    const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u]);
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 64u);
    const uint wa[8] = {w.s0, w.s1, w.s2, w.s3, w.s4, w.s5, w.s6, w.s7};
    float s = 0.0f;
    for (uint u = 0u; u < 8u; ++u) {
      const uint k0 = kb * 32u + u * 4u;
      const uint wu = wa[u];
      for (uint b = 0u; b < 4u; ++b) {
        if (k0 + b < K) {
          s = fma((float)(char)((wu >> (b * 8u)) & 0xFFu), OPT_LOAD_F32(x + k0 + b), s);
        }
      }
    }
    acc = fma(sc, s, acc);
  }
  return acc;
}

// Ticket 14: paired 256-byte block_read8 W4 evaluation. Preserves the EXACT per-kb FP
// accumulation order of the two sequential single-kb steps in sg8_range_w4 (kb first, kb+1
// second), so 4-kb-pair conversions are bit-identical to the pre-T14 block_read4 loop.
inline float eval_w4_dual_pair(uint8 w, float sc0, float sc1,
                               __global const float4* x4, uint kb, float acc) {
  const uint k4a = kb << 3;
  float4 xsum = (float4)(0.0f);
  float qx = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 0), xb = OPT_LOAD_X4(x4 + k4a, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 2), xb = OPT_LOAD_X4(x4 + k4a, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 4), xb = OPT_LOAD_X4(x4 + k4a, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 6), xb = OPT_LOAD_X4(x4 + k4a, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
  acc = fma(sc0, fma(-8.0f, sum_f4(xsum), qx), acc);

  const uint k4b = k4a + 8u;
  xsum = (float4)(0.0f);
  qx = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 0), xb = OPT_LOAD_X4(x4 + k4b, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s4, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 2), xb = OPT_LOAD_X4(x4 + k4b, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s5, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 4), xb = OPT_LOAD_X4(x4 + k4b, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s6, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 6), xb = OPT_LOAD_X4(x4 + k4b, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s7, xa, xb); }
  return fma(sc1, fma(-8.0f, sum_f4(xsum), qx), acc);
}

inline float eval_w4_dual_pair_zp(uint8 w, float sc0, float sc1, float zp0, float zp1,
                                  __global const float4* x4, uint kb, float acc) {
  const uint k4a = kb << 3;
  float4 xsum = (float4)(0.0f);
  float qx = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 0), xb = OPT_LOAD_X4(x4 + k4a, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 2), xb = OPT_LOAD_X4(x4 + k4a, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 4), xb = OPT_LOAD_X4(x4 + k4a, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 6), xb = OPT_LOAD_X4(x4 + k4a, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
  acc = fma(sc0, qx, fma(-zp0, sum_f4(xsum), acc));

  const uint k4b = k4a + 8u;
  xsum = (float4)(0.0f);
  qx = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 0), xb = OPT_LOAD_X4(x4 + k4b, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s4, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 2), xb = OPT_LOAD_X4(x4 + k4b, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s5, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 4), xb = OPT_LOAD_X4(x4 + k4b, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s6, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 6), xb = OPT_LOAD_X4(x4 + k4b, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s7, xa, xb); }
  return fma(sc1, qx, fma(-zp1, sum_f4(xsum), acc));
}

inline float sg8_range_w4(__global const uchar* __restrict__ W,
                          __global const float* __restrict__ x,
                          uint nb_cnt, uint nb, uint lane,
                          uint K, uint gs_shift, uint has_zp,
                          uint kb_lo, uint kb_hi) {
  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const ushort* p2_row =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
  __global const ushort* p3_row =
      (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
  __global const ushort* p2_nb = p2_row + lane;
  __global const ushort* p3_nb = p3_row + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint kb_fast_end = min(kb_hi, full_kb32);
  float acc = 0.0f;

  uint kb = kb_lo;
  if (!has_zp) {
    if (gs_shift == 0u) {
      // 256B block_read8 pair + coalesced 128-bit ushort2 scale read (g32 production path).
      #pragma unroll 1
      for (; kb + 1u < kb_fast_end; kb += 2u) {
        const ushort2 sc2 = intel_sub_group_block_read_us2(p2_row + kb * 8u);
        const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
        acc = eval_w4_dual_pair(w, u16_to_f32(sc2.s0), u16_to_f32(sc2.s1), x4, kb, acc);
      }
    } else {
      // g64/g128: paired 256B block_read8 with per-kb group scales (shared when same group).
      #pragma unroll 1
      for (; kb + 1u < kb_fast_end; kb += 2u) {
        const float sc0 = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u]);
        const float sc1 = u16_to_f32(p2_nb[((kb + 1u) >> gs_shift) * 8u]);
        const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
        acc = eval_w4_dual_pair(w, sc0, sc1, x4, kb, acc);
      }
    }
    if (kb < kb_fast_end) {
      const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u]);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint k4 = kb << 3;
      float4 xsum = (float4)(0.0f);
      float qx = 0.0f;
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
      acc = fma(sc, fma(-8.0f, sum_f4(xsum), qx), acc);
    }
  } else if (has_zp == 2u) {
    if (gs_shift == 0u) {
      #pragma unroll 1
      for (; kb + 1u < kb_fast_end; kb += 2u) {
        const ushort2 sw2 = intel_sub_group_block_read_us2(p2_row + kb * 8u);
        const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
        const float sc0 = decode_w4_sw_scale(sw2.s0);
        const float sc1 = decode_w4_sw_scale(sw2.s1);
        acc = eval_w4_dual_pair_zp(w, sc0, sc1, sc0 * decode_w4_sw_zero(sw2.s0),
                                   sc1 * decode_w4_sw_zero(sw2.s1), x4, kb, acc);
      }
    } else {
      #pragma unroll 1
      for (; kb + 1u < kb_fast_end; kb += 2u) {
        const ushort sw0 = p2_nb[(kb >> gs_shift) * 8u];
        const ushort sw1 = p2_nb[((kb + 1u) >> gs_shift) * 8u];
        const float sc0 = decode_w4_sw_scale(sw0);
        const float sc1 = decode_w4_sw_scale(sw1);
        const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
        acc = eval_w4_dual_pair_zp(w, sc0, sc1, sc0 * decode_w4_sw_zero(sw0),
                                   sc1 * decode_w4_sw_zero(sw1), x4, kb, acc);
      }
    }
    if (kb < kb_fast_end) {
      const ushort sw = p2_nb[(kb >> gs_shift) * 8u];
      const float sc = decode_w4_sw_scale(sw);
      const float zp = sc * decode_w4_sw_zero(sw);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint k4 = kb << 3;
      float4 xsum = (float4)(0.0f);
      float qx = 0.0f;
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
      acc = fma(sc, qx, fma(-zp, sum_f4(xsum), acc));
    }
  } else {
    if (gs_shift == 0u) {
      // Paired scales + zero-points from coalesced ushort2 reads.
      #pragma unroll 1
      for (; kb + 1u < kb_fast_end; kb += 2u) {
        const ushort2 sc2 = intel_sub_group_block_read_us2(p2_row + kb * 8u);
        const ushort2 zp2 = intel_sub_group_block_read_us2(p3_row + kb * 8u);
        const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
        acc = eval_w4_dual_pair_zp(w, u16_to_f32(sc2.s0), u16_to_f32(sc2.s1),
                                   u16_to_f32(zp2.s0), u16_to_f32(zp2.s1), x4, kb, acc);
      }
    } else {
      #pragma unroll 1
      for (; kb + 1u < kb_fast_end; kb += 2u) {
        const uint kg0 = (kb >> gs_shift) * 8u;
        const uint kg1 = ((kb + 1u) >> gs_shift) * 8u;
        const float sc0 = u16_to_f32(p2_nb[kg0]);
        const float sc1 = u16_to_f32(p2_nb[kg1]);
        const float zp0 = u16_to_f32(p3_nb[kg0]);
        const float zp1 = u16_to_f32(p3_nb[kg1]);
        const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
        acc = eval_w4_dual_pair_zp(w, sc0, sc1, zp0, zp1, x4, kb, acc);
      }
    }
    if (kb < kb_fast_end) {
      const uint kg8 = (kb >> gs_shift) * 8u;
      const float sc = u16_to_f32(p2_nb[kg8]);
      const float zp = u16_to_f32(p3_nb[kg8]);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint k4 = kb << 3;
      float4 xsum = (float4)(0.0f);
      float qx = 0.0f;
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
      acc = fma(sc, qx, fma(-zp, sum_f4(xsum), acc));
    }
  }

  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) {
    const uint kb = full_kb32;
    const uint kg8 = (kb >> gs_shift) * 8u;
    const ushort sw = p2_nb[kg8];
    const float sc = (has_zp == 2u) ? decode_w4_sw_scale(sw) : u16_to_f32(sw);
    const float zp = (has_zp == 2u) ? (sc * decode_w4_sw_zero(sw))
                                    : (has_zp ? u16_to_f32(p3_nb[kg8]) : 0.0f);
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
    const uint wa[4] = {w.s0, w.s1, w.s2, w.s3};
    float qx = 0.0f;
    float sx = 0.0f;
    for (uint u = 0u; u < 4u; ++u) {
      const uint k0 = kb * 32u + u * 8u;
      const uint wu = wa[u];
      for (uint nib = 0u; nib < 8u; ++nib) {
        if (k0 + nib < K) {
          const float xv = OPT_LOAD_F32(x + k0 + nib);
          qx = fma((float)((wu >> (nib * 4u)) & 0xFu), xv, qx);
          sx += xv;
        }
      }
    }
    if (has_zp) {
      acc = fma(sc, qx, fma(-zp, sx, acc));
    } else {
      acc = fma(sc, fma(-8.0f, sx, qx), acc);
    }
  }
  return acc;
}

inline float sg8_range_iq4_xs(__global const uchar* __restrict__ W,
                              __global const float* __restrict__ x,
                              uint nb_cnt, uint nb, uint lane,
                              uint K, uint kb_lo, uint kb_hi) {
  const uint k_pad = (K + 255u) & ~255u;
  const uint kb32 = k_pad >> 5;
  const uint kb256 = k_pad >> 8;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 8ul;

  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const char* p2_nb =
      (__global const char*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul + lane;
  __global const ushort* p3_nb =
      (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint kb_fast_end = min(kb_hi, full_kb32);
  float acc = 0.0f;
  uint cur_sb = 0xFFFFFFFFu;
  float d = 0.0f;

  #pragma unroll 2
  for (uint kb = kb_lo; kb < kb_fast_end; ++kb) {
    const uint sb = kb >> 3;
    if (sb != cur_sb) { cur_sb = sb; d = u16_to_f32(p3_nb[sb * 8u]); }
    const float dl = d * (float)p2_nb[kb * 8u];
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
    const uint k4 = kb << 3;
    const float bacc = dot_iq4_8(w.s0, OPT_LOAD_X4(x4 + k4, 0), OPT_LOAD_X4(x4 + k4, 1)) +
                       dot_iq4_8(w.s1, OPT_LOAD_X4(x4 + k4, 2), OPT_LOAD_X4(x4 + k4, 3)) +
                       dot_iq4_8(w.s2, OPT_LOAD_X4(x4 + k4, 4), OPT_LOAD_X4(x4 + k4, 5)) +
                       dot_iq4_8(w.s3, OPT_LOAD_X4(x4 + k4, 6), OPT_LOAD_X4(x4 + k4, 7));
    acc = fma(dl, bacc, acc);
  }

  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) {
    const uint kbt = full_kb32;
    const float dl = u16_to_f32(p3_nb[(kbt >> 3) * 8u]) * (float)p2_nb[kbt * 8u];
    const uint4 w = intel_sub_group_block_read4(p1_nb + kbt * 32u);
    const uint wa[4] = {w.s0, w.s1, w.s2, w.s3};
    float bacc = 0.0f;
    for (uint u = 0u; u < 4u; ++u) {
      const uint k0 = kbt * 32u + u * 8u;
      const uint wu = wa[u];
      for (uint nib = 0u; nib < 8u; ++nib) {
        if (k0 + nib < K) {
          bacc = fma(iq4_lookup_reg((wu >> (nib * 4u)) & 0xFu), OPT_LOAD_F32(x + k0 + nib), bacc);
        }
      }
    }
    acc = fma(dl, bacc, acc);
  }
  return acc;
}

inline float sg8_range_q4_k(__global const uchar* __restrict__ W,
                            __global const float* __restrict__ x,
                            uint nb_cnt, uint nb, uint lane,
                            uint K, uint kb_lo, uint kb_hi) {
  const uint k_pad = (K + 255u) & ~255u;
  const uint kb32 = k_pad >> 5;
  const uint kb256 = k_pad >> 8;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 16ul;

  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul + lane;
  __global const uint* p3_nb =
      (__global const uint*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint kb_fast_end = min(kb_hi, full_kb32);
  float acc = 0.0f;
  uint cur_sb = 0xFFFFFFFFu;
  float d = 0.0f;
  float dmin = 0.0f;

  uint kb = kb_lo;
  #pragma unroll 2
  for (; kb + 1u < kb_fast_end; kb += 2u) {
    const uint sb0 = kb >> 3;
    if (sb0 != cur_sb) {
      cur_sb = sb0;
      const uint dd = p3_nb[sb0 * 8u];
      d = u16_to_f32((ushort)(dd & 0xFFFFu));
      dmin = u16_to_f32((ushort)(dd >> 16));
    }
    const ushort scm0 = p2_nb[kb * 8u];
    const float ds0 = d * (float)(scm0 & 0xFFu);
    const float dm0 = dmin * (float)(scm0 >> 8);
    const uint sb1 = (kb + 1u) >> 3;
    if (sb1 != cur_sb) {
      cur_sb = sb1;
      const uint dd = p3_nb[sb1 * 8u];
      d = u16_to_f32((ushort)(dd & 0xFFFFu));
      dmin = u16_to_f32((ushort)(dd >> 16));
    }
    const ushort scm1 = p2_nb[(kb + 1u) * 8u];
    const float ds1 = d * (float)(scm1 & 0xFFu);
    const float dm1 = dmin * (float)(scm1 >> 8);

    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
    const uint k4a = kb << 3;
    float4 xs = (float4)(0.0f);
    float qx = 0.0f;
    { const float4 xa = OPT_LOAD_X4(x4 + k4a, 0), xb = OPT_LOAD_X4(x4 + k4a, 1); xs += xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4a, 2), xb = OPT_LOAD_X4(x4 + k4a, 3); xs += xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4a, 4), xb = OPT_LOAD_X4(x4 + k4a, 5); xs += xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4a, 6), xb = OPT_LOAD_X4(x4 + k4a, 7); xs += xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
    acc = fma(ds0, qx, fma(-dm0, sum_f4(xs), acc));

    const uint k4b = k4a + 8u;
    xs = (float4)(0.0f);
    qx = 0.0f;
    { const float4 xa = OPT_LOAD_X4(x4 + k4b, 0), xb = OPT_LOAD_X4(x4 + k4b, 1); xs += xa + xb; qx += dot_nib8_u4(w.s4, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4b, 2), xb = OPT_LOAD_X4(x4 + k4b, 3); xs += xa + xb; qx += dot_nib8_u4(w.s5, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4b, 4), xb = OPT_LOAD_X4(x4 + k4b, 5); xs += xa + xb; qx += dot_nib8_u4(w.s6, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4b, 6), xb = OPT_LOAD_X4(x4 + k4b, 7); xs += xa + xb; qx += dot_nib8_u4(w.s7, xa, xb); }
    acc = fma(ds1, qx, fma(-dm1, sum_f4(xs), acc));
  }
  if (kb < kb_fast_end) {
    const uint sb = kb >> 3;
    if (sb != cur_sb) {
      cur_sb = sb;
      const uint dd = p3_nb[sb * 8u];
      d = u16_to_f32((ushort)(dd & 0xFFFFu));
      dmin = u16_to_f32((ushort)(dd >> 16));
    }
    const ushort scm = p2_nb[kb * 8u];
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
    const uint k4 = kb << 3;
    float4 xs = (float4)(0.0f);
    float qx = 0.0f;
    { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs += xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs += xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs += xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs += xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
    acc = fma(d * (float)(scm & 0xFFu), qx, fma(-(dmin * (float)(scm >> 8)), sum_f4(xs), acc));
  }

  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) {
    const uint kbt = full_kb32;
    const uint dd = p3_nb[(kbt >> 3) * 8u];
    const float d_t = u16_to_f32((ushort)(dd & 0xFFFFu));
    const float dmin_t = u16_to_f32((ushort)(dd >> 16));
    const ushort scm = p2_nb[kbt * 8u];
    const uint4 w = intel_sub_group_block_read4(p1_nb + kbt * 32u);
    const uint wa[4] = {w.s0, w.s1, w.s2, w.s3};
    float qx = 0.0f;
    float sx = 0.0f;
    for (uint u = 0u; u < 4u; ++u) {
      const uint k0 = kbt * 32u + u * 8u;
      const uint wu = wa[u];
      for (uint nib = 0u; nib < 8u; ++nib) {
        if (k0 + nib < K) {
          const float xv = OPT_LOAD_F32(x + k0 + nib);
          qx = fma((float)((wu >> (nib * 4u)) & 0xFu), xv, qx);
          sx += xv;
        }
      }
    }
    acc = fma(d_t * (float)(scm & 0xFFu), qx, fma(-(dmin_t * (float)(scm >> 8)), sx, acc));
  }
  return acc;
}

inline float sg8_range_q5_k(__global const uchar* __restrict__ W,
                            __global const float* __restrict__ x,
                            uint nb_cnt, uint nb, uint lane,
                            uint K, uint kb_lo, uint kb_hi) {
  const uint k_pad = (K + 255u) & ~255u;
  const uint kb32 = k_pad >> 5;
  const uint kb256 = k_pad >> 8;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 32ul;
  const ulong p3_bytes = (ulong)nb_cnt * (ulong)kb32 * 16ul;

  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const uint* p2_nb = (__global const uint*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul;
  __global const ushort* p3_nb =
      (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb32) * 8ul + lane;
  __global const uint* p4_nb =
      (__global const uint*)(W + p1_bytes + p2_bytes + p3_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint kb_fast_end = min(kb_hi, full_kb32);
  float acc = 0.0f;
  uint cur_sb = 0xFFFFFFFFu;
  float d = 0.0f;
  float dmin = 0.0f;

  #pragma unroll 2
  for (uint kb = kb_lo; kb < kb_fast_end; ++kb) {
    const uint sb = kb >> 3;
    if (sb != cur_sb) {
      cur_sb = sb;
      const uint dd = p4_nb[sb * 8u];
      d = u16_to_f32((ushort)(dd & 0xFFFFu));
      dmin = u16_to_f32((ushort)(dd >> 16));
    }
    const ushort scm = p3_nb[kb * 8u];
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
    const uint hi_w = intel_sub_group_block_read(p2_nb + kb * 8u);
    const uint k4 = kb << 3;
    float4 xsum = (float4)(0.0f);
    float qx = 0.0f;
    { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xsum += xa + xb; qx += dot_q5_8(w.s0, hi_w & 0xFFu, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xsum += xa + xb; qx += dot_q5_8(w.s1, (hi_w >> 8) & 0xFFu, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xsum += xa + xb; qx += dot_q5_8(w.s2, (hi_w >> 16) & 0xFFu, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xsum += xa + xb; qx += dot_q5_8(w.s3, hi_w >> 24, xa, xb); }
    acc = fma(d * (float)(scm & 0xFFu), qx, fma(-(dmin * (float)(scm >> 8)), sum_f4(xsum), acc));
  }

  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) {
    const uint kbt = full_kb32;
    const uint dd = p4_nb[(kbt >> 3) * 8u];
    const float d_t = u16_to_f32((ushort)(dd & 0xFFFFu));
    const float dmin_t = u16_to_f32((ushort)(dd >> 16));
    const ushort scm = p3_nb[kbt * 8u];
    const uint4 w = intel_sub_group_block_read4(p1_nb + kbt * 32u);
    const uint hi_w = intel_sub_group_block_read(p2_nb + kbt * 8u);
    const uint wa[4] = {w.s0, w.s1, w.s2, w.s3};
    float qx = 0.0f;
    float sx = 0.0f;
    for (uint u = 0u; u < 4u; ++u) {
      const uint k0 = kbt * 32u + u * 8u;
      const uint wu = wa[u];
      const uint hb = (hi_w >> (u * 8u)) & 0xFFu;
      for (uint nib = 0u; nib < 8u; ++nib) {
        if (k0 + nib < K) {
          const float xv = OPT_LOAD_F32(x + k0 + nib);
          const uint q = ((wu >> (nib * 4u)) & 0xFu) | (((hb >> nib) & 1u) << 4);
          qx = fma((float)q, xv, qx);
          sx += xv;
        }
      }
    }
    acc = fma(d_t * (float)(scm & 0xFFu), qx, fma(-(dmin_t * (float)(scm >> 8)), sx, acc));
  }
  return acc;
}

inline float sg8_range_q6_k(__global const uchar* __restrict__ W,
                            __global const float* __restrict__ x,
                            uint nb_cnt, uint nb, uint lane,
                            uint K, uint kb_lo, uint kb_hi) {
  const uint k_pad = (K + 255u) & ~255u;
  const uint kb32 = k_pad >> 5;
  const uint kb16 = k_pad >> 4;
  const uint kb256 = k_pad >> 8;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 64ul;
  const ulong p3_bytes = (ulong)nb_cnt * (ulong)kb16 * 8ul;

  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const uint* p2_nb = (__global const uint*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 16ul;
  __global const char* p3_nb =
      (__global const char*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb16) * 8ul + lane;
  __global const ushort* p4_nb =
      (__global const ushort*)(W + p1_bytes + p2_bytes + p3_bytes) +
      ((ulong)nb * (ulong)kb256) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint kb_fast_end = min(kb_hi, full_kb32);
  float acc = 0.0f;
  uint cur_sb = 0xFFFFFFFFu;
  float d = 0.0f;

  uint kb = kb_lo;
  #pragma unroll 2
  for (; kb + 1u < kb_fast_end; kb += 2u) {
    const uint sb0 = kb >> 3;
    if (sb0 != cur_sb) { cur_sb = sb0; d = u16_to_f32(p4_nb[sb0 * 8u]); }
    const float da0 = d * (float)p3_nb[(kb * 2u) * 8u];
    const float da1 = d * (float)p3_nb[(kb * 2u + 1u) * 8u];
    const uint sb1 = (kb + 1u) >> 3;
    if (sb1 != cur_sb) { cur_sb = sb1; d = u16_to_f32(p4_nb[sb1 * 8u]); }
    const float db0 = d * (float)p3_nb[((kb + 1u) * 2u) * 8u];
    const float db1 = d * (float)p3_nb[((kb + 1u) * 2u + 1u) * 8u];

    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
    const uint4 c = intel_sub_group_block_read4(p2_nb + kb * 16u);

    const uint k4a = kb << 3;
    float4 xs0 = (float4)(0.0f); float b0 = 0.0f;
    { const float4 xa = OPT_LOAD_X4(x4 + k4a, 0), xb = OPT_LOAD_X4(x4 + k4a, 1); xs0 += xa + xb; b0 += dot_q6_8(w.s0, c.s0 & 0xFFFFu, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4a, 2), xb = OPT_LOAD_X4(x4 + k4a, 3); xs0 += xa + xb; b0 += dot_q6_8(w.s1, c.s0 >> 16, xa, xb); }
    float4 xs1 = (float4)(0.0f); float b1 = 0.0f;
    { const float4 xa = OPT_LOAD_X4(x4 + k4a, 4), xb = OPT_LOAD_X4(x4 + k4a, 5); xs1 += xa + xb; b1 += dot_q6_8(w.s2, c.s1 & 0xFFFFu, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4a, 6), xb = OPT_LOAD_X4(x4 + k4a, 7); xs1 += xa + xb; b1 += dot_q6_8(w.s3, c.s1 >> 16, xa, xb); }
    acc = fma(da0, fma(-32.0f, sum_f4(xs0), b0), fma(da1, fma(-32.0f, sum_f4(xs1), b1), acc));

    const uint k4b = k4a + 8u;
    xs0 = (float4)(0.0f); b0 = 0.0f;
    { const float4 xa = OPT_LOAD_X4(x4 + k4b, 0), xb = OPT_LOAD_X4(x4 + k4b, 1); xs0 += xa + xb; b0 += dot_q6_8(w.s4, c.s2 & 0xFFFFu, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4b, 2), xb = OPT_LOAD_X4(x4 + k4b, 3); xs0 += xa + xb; b0 += dot_q6_8(w.s5, c.s2 >> 16, xa, xb); }
    xs1 = (float4)(0.0f); b1 = 0.0f;
    { const float4 xa = OPT_LOAD_X4(x4 + k4b, 4), xb = OPT_LOAD_X4(x4 + k4b, 5); xs1 += xa + xb; b1 += dot_q6_8(w.s6, c.s3 & 0xFFFFu, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4b, 6), xb = OPT_LOAD_X4(x4 + k4b, 7); xs1 += xa + xb; b1 += dot_q6_8(w.s7, c.s3 >> 16, xa, xb); }
    acc = fma(db0, fma(-32.0f, sum_f4(xs0), b0), fma(db1, fma(-32.0f, sum_f4(xs1), b1), acc));
  }
  if (kb < kb_fast_end) {
    const uint sb = kb >> 3;
    if (sb != cur_sb) { cur_sb = sb; d = u16_to_f32(p4_nb[sb * 8u]); }
    const float dsc0 = d * (float)p3_nb[(kb * 2u) * 8u];
    const float dsc1 = d * (float)p3_nb[(kb * 2u + 1u) * 8u];
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
    const uint2 c = intel_sub_group_block_read2(p2_nb + kb * 16u);
    const uint k4 = kb << 3;
    float4 xs0 = (float4)(0.0f); float b0 = 0.0f;
    { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs0 += xa + xb; b0 += dot_q6_8(w.s0, c.s0 & 0xFFFFu, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs0 += xa + xb; b0 += dot_q6_8(w.s1, c.s0 >> 16, xa, xb); }
    float4 xs1 = (float4)(0.0f); float b1 = 0.0f;
    { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs1 += xa + xb; b1 += dot_q6_8(w.s2, c.s1 & 0xFFFFu, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs1 += xa + xb; b1 += dot_q6_8(w.s3, c.s1 >> 16, xa, xb); }
    acc = fma(dsc0, fma(-32.0f, sum_f4(xs0), b0), fma(dsc1, fma(-32.0f, sum_f4(xs1), b1), acc));
  }

  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) {
    const uint kbt = full_kb32;
    const float d_t = u16_to_f32(p4_nb[(kbt >> 3) * 8u]);
    const float dsc0 = d_t * (float)p3_nb[(kbt * 2u) * 8u];
    const float dsc1 = d_t * (float)p3_nb[(kbt * 2u + 1u) * 8u];
    const uint4 w = intel_sub_group_block_read4(p1_nb + kbt * 32u);
    const uint2 c = intel_sub_group_block_read2(p2_nb + kbt * 16u);
    const uint wa[4] = {w.s0, w.s1, w.s2, w.s3};
    float b0 = 0.0f;
    float b1 = 0.0f;
    for (uint u = 0u; u < 4u; ++u) {
      const uint cw = (u < 2u) ? c.s0 : c.s1;
      const uint c_base = (u & 1u) * 8u;
      const uint k0 = kbt * 32u + u * 8u;
      const uint wu = wa[u];
      float tmp = 0.0f;
      for (uint nib = 0u; nib < 8u; ++nib) {
        if (k0 + nib < K) {
          const uint lo = (wu >> (nib * 4u)) & 0xFu;
          const uint hi = (cw >> ((c_base + nib) * 2u)) & 3u;
          tmp = fma((float)((int)(lo | (hi << 4)) - 32), OPT_LOAD_F32(x + k0 + nib), tmp);
        }
      }
      if (u < 2u) b0 += tmp;
      else b1 += tmp;
    }
    acc = fma(dsc0, b0, fma(dsc1, b1, acc));
  }
  return acc;
}

inline float sg8_range_fp16(__global const uchar* __restrict__ W,
                            __global const float* __restrict__ x,
                            uint nb, uint K,
                            uint kb16_lo, uint kb16_hi) {
  const uint kb16 = ((K + 15u) & ~15u) >> 4;
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb16) * 64ul;
  __global const float4* x4 = (__global const float4*)x;
  const uint full_kb16 = K >> 4;
  const uint kb_fast_end = min(kb16_hi, full_kb16);
  float acc = 0.0f;

  #pragma unroll 2
  for (uint kb = kb16_lo; kb < kb_fast_end; ++kb) {
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 64u);
    const uint k4 = kb << 2;
    const float4 f0 = (float4)(convert_float2(as_half2(w.s0)), convert_float2(as_half2(w.s1)));
    const float4 f1 = (float4)(convert_float2(as_half2(w.s2)), convert_float2(as_half2(w.s3)));
    const float4 f2 = (float4)(convert_float2(as_half2(w.s4)), convert_float2(as_half2(w.s5)));
    const float4 f3 = (float4)(convert_float2(as_half2(w.s6)), convert_float2(as_half2(w.s7)));
    acc += dot(f0, OPT_LOAD_X4(x4 + k4, 0)) + dot(f1, OPT_LOAD_X4(x4 + k4, 1)) +
           dot(f2, OPT_LOAD_X4(x4 + k4, 2)) + dot(f3, OPT_LOAD_X4(x4 + k4, 3));
  }
  if (kb16_hi > full_kb16 && full_kb16 >= kb16_lo) {
    const uint kb = full_kb16;
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 64u);
    const uint wa[8] = {w.s0, w.s1, w.s2, w.s3, w.s4, w.s5, w.s6, w.s7};
    for (uint u = 0u; u < 8u; ++u) {
      const uint k0 = kb * 16u + u * 2u;
      const uint wu = wa[u];
      if (k0 < K) acc = fma(u16_to_f32((ushort)(wu & 0xFFFFu)), OPT_LOAD_F32(x + k0), acc);
      if (k0 + 1u < K) acc = fma(u16_to_f32((ushort)(wu >> 16)), OPT_LOAD_F32(x + k0 + 1u), acc);
    }
  }
  return acc;
}

inline void opt_accum_i8x4_tail(__global const float* __restrict__ x, uint wu, uint k0, uint K,
                                float* qx_io, float* sx_io) {
  float qx = *qx_io;
  float sx = *sx_io;
  for (uint b = 0u; b < 4u; ++b) {
    const uint k = k0 + b;
    if (k < K) {
      const float xv = OPT_LOAD_F32(x + k);
      qx = fma((float)(char)((wu >> (b * 8u)) & 0xFFu), xv, qx);
      sx += xv;
    }
  }
  *qx_io = qx;
  *sx_io = sx;
}

inline float opt_dot_i8x32_sym(uint8 w, __global const float4* __restrict__ x4, uint k4) {
  return dot(convert_float4(as_char4(w.s0)), OPT_LOAD_X4(x4 + k4, 0)) +
         dot(convert_float4(as_char4(w.s1)), OPT_LOAD_X4(x4 + k4, 1)) +
         dot(convert_float4(as_char4(w.s2)), OPT_LOAD_X4(x4 + k4, 2)) +
         dot(convert_float4(as_char4(w.s3)), OPT_LOAD_X4(x4 + k4, 3)) +
         dot(convert_float4(as_char4(w.s4)), OPT_LOAD_X4(x4 + k4, 4)) +
         dot(convert_float4(as_char4(w.s5)), OPT_LOAD_X4(x4 + k4, 5)) +
         dot(convert_float4(as_char4(w.s6)), OPT_LOAD_X4(x4 + k4, 6)) +
         dot(convert_float4(as_char4(w.s7)), OPT_LOAD_X4(x4 + k4, 7));
}

inline float opt_eval_i8x32_zp(uint8 w, __global const float4* __restrict__ x4, uint k4,
                               float q_scale, float sc, float zs, float acc) {
  float4 sx_acc = (float4)(0.0f);
  float qx = 0.0f;
  { const float4 xv = OPT_LOAD_X4(x4 + k4, 0); sx_acc += xv; qx += dot(convert_float4(as_char4(w.s0)), xv); }
  { const float4 xv = OPT_LOAD_X4(x4 + k4, 1); sx_acc += xv; qx += dot(convert_float4(as_char4(w.s1)), xv); }
  { const float4 xv = OPT_LOAD_X4(x4 + k4, 2); sx_acc += xv; qx += dot(convert_float4(as_char4(w.s2)), xv); }
  { const float4 xv = OPT_LOAD_X4(x4 + k4, 3); sx_acc += xv; qx += dot(convert_float4(as_char4(w.s3)), xv); }
  { const float4 xv = OPT_LOAD_X4(x4 + k4, 4); sx_acc += xv; qx += dot(convert_float4(as_char4(w.s4)), xv); }
  { const float4 xv = OPT_LOAD_X4(x4 + k4, 5); sx_acc += xv; qx += dot(convert_float4(as_char4(w.s5)), xv); }
  { const float4 xv = OPT_LOAD_X4(x4 + k4, 6); sx_acc += xv; qx += dot(convert_float4(as_char4(w.s6)), xv); }
  { const float4 xv = OPT_LOAD_X4(x4 + k4, 7); sx_acc += xv; qx += dot(convert_float4(as_char4(w.s7)), xv); }
  return fma(sc, fma(-zs, sum_f4(sx_acc), q_scale * qx), acc);
}

inline float sg8_range_w6(__global const uchar* __restrict__ W,
                          __global const float* __restrict__ x,
                          uint nb_cnt, uint nb, uint lane,
                          uint K, uint gs_shift, uint has_zp,
                          uint kb_lo, uint kb_hi) {
  const uint eff_shift = (gs_shift != 0u) ? 1u : 0u;
  const uint gs = 32u << eff_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> eff_shift;
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 48ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W + (ulong)nb_cnt * (ulong)kb32 * 192ul) +
      ((ulong)nb * (ulong)num_kg) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint kb_fast_end = min(kb_hi, full_kb32);
  float acc = 0.0f;

  if (!has_zp) {
    __attribute__((opencl_unroll_hint(1)))
    for (uint kb = kb_lo; kb < kb_fast_end; ++kb) {
      const float sc = u16_to_f32(p2_nb[(kb >> eff_shift) * 8u]);
      const uint4 lo4 = intel_sub_group_block_read4(p1_nb + kb * 48u);
      const uint2 hi2 = intel_sub_group_block_read2(p1_nb + kb * 48u + 32u);
      const uint8 w = as_uint8(unpack_w6_xe_k32(lo4, hi2));
      acc = fma(sc, 0.25f * opt_dot_i8x32_sym(w, x4, kb << 3), acc);
    }
  } else {
    __attribute__((opencl_unroll_hint(1)))
    for (uint kb = kb_lo; kb < kb_fast_end; ++kb) {
      const ushort sw = p2_nb[(kb >> eff_shift) * 8u];
      const float sc = decode_w6_scale(sw, 1u);
      const float zs = (float)decode_w6_zs(sw, 1u);
      const uint4 lo4 = intel_sub_group_block_read4(p1_nb + kb * 48u);
      const uint2 hi2 = intel_sub_group_block_read2(p1_nb + kb * 48u + 32u);
      const uint8 w = as_uint8(unpack_w6_xe_k32(lo4, hi2));
      acc = opt_eval_i8x32_zp(w, x4, kb << 3, 0.25f, sc, zs, acc);
    }
  }

  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) {
    const uint kb = full_kb32;
    const ushort sw = p2_nb[(kb >> eff_shift) * 8u];
    const float sc = decode_w6_scale(sw, has_zp);
    const float zs = (float)decode_w6_zs(sw, has_zp);
    const uint4 lo4 = intel_sub_group_block_read4(p1_nb + kb * 48u);
    const uint2 hi2 = intel_sub_group_block_read2(p1_nb + kb * 48u + 32u);
    const uint8 w = as_uint8(unpack_w6_xe_k32(lo4, hi2));
    const uint kbase = kb * 32u;
    float qx = 0.0f;
    float sx = 0.0f;
    opt_accum_i8x4_tail(x, w.s0, kbase +  0u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s1, kbase +  4u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s2, kbase +  8u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s3, kbase + 12u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s4, kbase + 16u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s5, kbase + 20u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s6, kbase + 24u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s7, kbase + 28u, K, &qx, &sx);
    acc = fma(sc, fma(-zs, sx, 0.25f * qx), acc);
  }
  return acc;
}

inline float sg8_range_w5(__global const uchar* __restrict__ W,
                          __global const float* __restrict__ x,
                          uint nb_cnt, uint nb, uint lane,
                          uint K, uint gs_shift, uint has_zp,
                          uint kb_lo, uint kb_hi) {
  const uint eff_shift = (gs_shift != 0u) ? 1u : 0u;
  const uint k_pad = (K + 63u) & ~63u;
  const uint kb64 = k_pad >> 6;
  const uint num_kg = (k_pad >> 5) >> eff_shift;
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb64) * 80ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W + (ulong)nb_cnt * (ulong)kb64 * 320ul) +
      ((ulong)nb * (ulong)num_kg) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint kb_fast_end = min(kb_hi, full_kb32);
  float acc = 0.0f;
  uint kb = kb_lo;

  if (kb < kb_fast_end && (kb & 1u) != 0u) {
    __global const uint* sp = p1_nb + (kb >> 1) * 80u + 40u;
    const uint4 pv = intel_sub_group_block_read4(sp);
    const uint qv = intel_sub_group_block_read(sp + 32u);
    const uint8 w = as_uint8(unpack_w5_xe_k32(pv, qv));
    const ushort sw = p2_nb[(kb >> eff_shift) * 8u];
    const float sc = decode_w5_scale(sw, has_zp);
    if (!has_zp) {
      acc = fma(sc, 0.125f * opt_dot_i8x32_sym(w, x4, kb << 3), acc);
    } else {
      acc = opt_eval_i8x32_zp(w, x4, kb << 3, 0.125f, sc, (float)decode_w5_zs(sw, 1u), acc);
    }
    ++kb;
  }

  if (!has_zp) {
    __attribute__((opencl_unroll_hint(1)))
    for (; kb + 1u < kb_fast_end; kb += 2u) {
      const uint k64 = kb >> 1;
      const uint8 w8 = intel_sub_group_block_read8(p1_nb + k64 * 80u);
      const uint2 w2 = intel_sub_group_block_read2(p1_nb + k64 * 80u + 64u);
      const float sc0 = u16_to_f32(p2_nb[(kb >> eff_shift) * 8u]);
      const float sc1 = (eff_shift != 0u) ? sc0 : u16_to_f32(p2_nb[(kb + 1u) * 8u]);
      {
        const uint8 w = as_uint8(unpack_w5_xe_k32((uint4)(w8.s0, w8.s1, w8.s2, w8.s3), w8.s4));
        acc = fma(sc0, 0.125f * opt_dot_i8x32_sym(w, x4, kb << 3), acc);
      }
      {
        const uint8 w = as_uint8(unpack_w5_xe_k32((uint4)(w8.s5, w8.s6, w8.s7, w2.x), w2.y));
        acc = fma(sc1, 0.125f * opt_dot_i8x32_sym(w, x4, (kb + 1u) << 3), acc);
      }
    }
  } else {
    __attribute__((opencl_unroll_hint(1)))
    for (; kb + 1u < kb_fast_end; kb += 2u) {
      const uint k64 = kb >> 1;
      const uint8 w8 = intel_sub_group_block_read8(p1_nb + k64 * 80u);
      const uint2 w2 = intel_sub_group_block_read2(p1_nb + k64 * 80u + 64u);
      const ushort sw0 = p2_nb[(kb >> eff_shift) * 8u];
      const float sc0 = decode_w5_scale(sw0, 1u);
      const float zs0 = (float)decode_w5_zs(sw0, 1u);
      {
        const uint8 w = as_uint8(unpack_w5_xe_k32((uint4)(w8.s0, w8.s1, w8.s2, w8.s3), w8.s4));
        acc = opt_eval_i8x32_zp(w, x4, kb << 3, 0.125f, sc0, zs0, acc);
      }
      {
        const ushort sw1 = (eff_shift != 0u) ? sw0 : p2_nb[(kb + 1u) * 8u];
        const float sc1 = (eff_shift != 0u) ? sc0 : decode_w5_scale(sw1, 1u);
        const float zs1 = (eff_shift != 0u) ? zs0 : (float)decode_w5_zs(sw1, 1u);
        const uint8 w = as_uint8(unpack_w5_xe_k32((uint4)(w8.s5, w8.s6, w8.s7, w2.x), w2.y));
        acc = opt_eval_i8x32_zp(w, x4, (kb + 1u) << 3, 0.125f, sc1, zs1, acc);
      }
    }
  }

  if (kb < kb_fast_end) {
    __global const uint* sp = p1_nb + (kb >> 1) * 80u + (kb & 1u) * 40u;
    const uint4 pv = intel_sub_group_block_read4(sp);
    const uint qv = intel_sub_group_block_read(sp + 32u);
    const uint8 w = as_uint8(unpack_w5_xe_k32(pv, qv));
    const ushort sw = p2_nb[(kb >> eff_shift) * 8u];
    const float sc = decode_w5_scale(sw, has_zp);
    if (!has_zp) {
      acc = fma(sc, 0.125f * opt_dot_i8x32_sym(w, x4, kb << 3), acc);
    } else {
      acc = opt_eval_i8x32_zp(w, x4, kb << 3, 0.125f, sc, (float)decode_w5_zs(sw, 1u), acc);
    }
  }

  if (kb_hi > full_kb32 && full_kb32 >= kb_lo) {
    const uint kbt = full_kb32;
    __global const uint* sp = p1_nb + (kbt >> 1) * 80u + (kbt & 1u) * 40u;
    const uint4 pv = intel_sub_group_block_read4(sp);
    const uint qv = intel_sub_group_block_read(sp + 32u);
    const uint8 w = as_uint8(unpack_w5_xe_k32(pv, qv));
    const ushort sw = p2_nb[(kbt >> eff_shift) * 8u];
    const float sc = decode_w5_scale(sw, has_zp);
    const float zs = (float)decode_w5_zs(sw, has_zp);
    const uint kbase = kbt * 32u;
    float qx = 0.0f;
    float sx = 0.0f;
    opt_accum_i8x4_tail(x, w.s0, kbase +  0u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s1, kbase +  4u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s2, kbase +  8u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s3, kbase + 12u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s4, kbase + 16u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s5, kbase + 20u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s6, kbase + 24u, K, &qx, &sx);
    opt_accum_i8x4_tail(x, w.s7, kbase + 28u, K, &qx, &sx);
    acc = fma(sc, fma(-zs, sx, 0.125f * qx), acc);
  }
  return acc;
}

inline float sg8_range_any(__global const uchar* __restrict__ W,
                           __global const float* __restrict__ x,
                           uint dtype, uint nb_cnt, uint nb, uint lane,
                           uint K, uint gs_shift, uint has_zp,
                           uint kb_lo, uint kb_hi) {
  if (dtype == 2u) return sg8_range_w8(W, x, nb_cnt, nb, lane, K, gs_shift, kb_lo, kb_hi);
  if (dtype == 4u) return sg8_range_w4(W, x, nb_cnt, nb, lane, K, gs_shift, has_zp, kb_lo, kb_hi);
  if (dtype == 5u) return sg8_range_iq4_xs(W, x, nb_cnt, nb, lane, K, kb_lo, kb_hi);
  if (dtype == 6u) return sg8_range_q4_k(W, x, nb_cnt, nb, lane, K, kb_lo, kb_hi);
  if (dtype == 7u) return sg8_range_q5_k(W, x, nb_cnt, nb, lane, K, kb_lo, kb_hi);
  if (dtype == 8u) return sg8_range_q6_k(W, x, nb_cnt, nb, lane, K, kb_lo, kb_hi);
  if (dtype == 9u) return sg8_range_w6(W, x, nb_cnt, nb, lane, K, gs_shift, has_zp, kb_lo, kb_hi);
  if (dtype == 10u) return sg8_range_w5(W, x, nb_cnt, nb, lane, K, gs_shift, has_zp, kb_lo, kb_hi);
  if (dtype == 1u) return sg8_range_fp16(W, x, nb, K, kb_lo, kb_hi);
  return 0.0f;
}

// TLB-coalesced interleaved-kb helpers for intra-WG k_par:
// All k_par subgroups in a WG march through consecutive 256B blocks together so 16 SGs read
// the EXACT same 4KB page (16 * 256B = 4096B) simultaneously -> 10-18x lower 4KB TLB footprint!
inline float sg8_strided_w8(__global const uchar* __restrict__ W,
                            __global const float* __restrict__ x,
                            uint nb_cnt, uint nb, uint lane,
                            uint K, uint gs_shift,
                            uint k_slice, uint k_par) {
  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 64ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W + (ulong)nb_cnt * (ulong)kb32 * 256ul) +
      ((ulong)nb * (ulong)num_kg) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint active_kb = (K + 31u) >> 5;
  float acc = 0.0f;

  #pragma unroll 2
  for (uint kb = k_slice; kb < full_kb32; kb += k_par) {
    const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u]);
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 64u);
    const uint k4 = kb << 3;
    const float s = dot(convert_float4(as_char4(w.s0)), OPT_LOAD_X4(x4 + k4, 0)) +
                    dot(convert_float4(as_char4(w.s1)), OPT_LOAD_X4(x4 + k4, 1)) +
                    dot(convert_float4(as_char4(w.s2)), OPT_LOAD_X4(x4 + k4, 2)) +
                    dot(convert_float4(as_char4(w.s3)), OPT_LOAD_X4(x4 + k4, 3)) +
                    dot(convert_float4(as_char4(w.s4)), OPT_LOAD_X4(x4 + k4, 4)) +
                    dot(convert_float4(as_char4(w.s5)), OPT_LOAD_X4(x4 + k4, 5)) +
                    dot(convert_float4(as_char4(w.s6)), OPT_LOAD_X4(x4 + k4, 6)) +
                    dot(convert_float4(as_char4(w.s7)), OPT_LOAD_X4(x4 + k4, 7));
    acc = fma(sc, s, acc);
  }
  if (k_slice == 0u && active_kb > full_kb32) {
    acc += sg8_range_w8(W, x, nb_cnt, nb, lane, K, gs_shift, full_kb32, active_kb);
  }
  return acc;
}

inline float sg8_strided_w4(__global const uchar* __restrict__ W,
                            __global const float* __restrict__ x,
                            uint nb_cnt, uint nb, uint lane,
                            uint K, uint gs_shift, uint has_zp,
                            uint k_slice, uint k_par) {
  if (has_zp) {
    const uint active_kb = (K + 31u) >> 5;
    const uint chunk = (active_kb + k_par - 1u) / k_par;
    const uint kb_lo = k_slice * chunk;
    const uint kb_hi = min(kb_lo + chunk, active_kb);
    return (kb_lo < kb_hi)
               ? sg8_range_w4(W, x, nb_cnt, nb, lane, K, gs_shift, has_zp, kb_lo, kb_hi)
               : 0.0f;
  }
  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;

  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint active_kb = (K + 31u) >> 5;
  const uint pair_end = full_kb32 & ~1u;
  const uint kb_step = k_par << 1;
  float acc = 0.0f;

  #pragma unroll 2
  for (uint kb = k_slice << 1; kb < pair_end; kb += kb_step) {
    const float sc0 = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u]);
    const float sc1 = u16_to_f32(p2_nb[((kb + 1u) >> gs_shift) * 8u]);
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
    const uint k4a = kb << 3;
    float4 xsum = (float4)(0.0f);
    float qx = 0.0f;
    { const float4 xa = OPT_LOAD_X4(x4 + k4a, 0), xb = OPT_LOAD_X4(x4 + k4a, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4a, 2), xb = OPT_LOAD_X4(x4 + k4a, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4a, 4), xb = OPT_LOAD_X4(x4 + k4a, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4a, 6), xb = OPT_LOAD_X4(x4 + k4a, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
    acc = fma(sc0, fma(-8.0f, sum_f4(xsum), qx), acc);

    const uint k4b = k4a + 8u;
    xsum = (float4)(0.0f);
    qx = 0.0f;
    { const float4 xa = OPT_LOAD_X4(x4 + k4b, 0), xb = OPT_LOAD_X4(x4 + k4b, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s4, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4b, 2), xb = OPT_LOAD_X4(x4 + k4b, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s5, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4b, 4), xb = OPT_LOAD_X4(x4 + k4b, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s6, xa, xb); }
    { const float4 xa = OPT_LOAD_X4(x4 + k4b, 6), xb = OPT_LOAD_X4(x4 + k4b, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s7, xa, xb); }
    acc = fma(sc1, fma(-8.0f, sum_f4(xsum), qx), acc);
  }
  if (k_slice == 0u && active_kb > pair_end) {
    acc += sg8_range_w4(W, x, nb_cnt, nb, lane, K, gs_shift, 0u, pair_end, active_kb);
  }
  return acc;
}

inline float sg8_strided_w6(__global const uchar* __restrict__ W,
                            __global const float* __restrict__ x,
                            uint nb_cnt, uint nb, uint lane,
                            uint K, uint gs_shift, uint has_zp,
                            uint k_slice, uint k_par) {
  const uint eff_shift = (gs_shift != 0u) ? 1u : 0u;
  const uint gs = 32u << eff_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> eff_shift;
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 48ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W + (ulong)nb_cnt * (ulong)kb32 * 192ul) +
      ((ulong)nb * (ulong)num_kg) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint active_kb = (K + 31u) >> 5;
  float acc = 0.0f;

  if (!has_zp) {
    __attribute__((opencl_unroll_hint(1)))
    for (uint kb = k_slice; kb < full_kb32; kb += k_par) {
      const float sc = u16_to_f32(p2_nb[(kb >> eff_shift) * 8u]);
      const uint4 lo4 = intel_sub_group_block_read4(p1_nb + kb * 48u);
      const uint2 hi2 = intel_sub_group_block_read2(p1_nb + kb * 48u + 32u);
      const uint8 w = as_uint8(unpack_w6_xe_k32(lo4, hi2));
      acc = fma(sc, 0.25f * opt_dot_i8x32_sym(w, x4, kb << 3), acc);
    }
  } else {
    __attribute__((opencl_unroll_hint(1)))
    for (uint kb = k_slice; kb < full_kb32; kb += k_par) {
      const ushort sw = p2_nb[(kb >> eff_shift) * 8u];
      const float sc = decode_w6_scale(sw, 1u);
      const float zs = (float)decode_w6_zs(sw, 1u);
      const uint4 lo4 = intel_sub_group_block_read4(p1_nb + kb * 48u);
      const uint2 hi2 = intel_sub_group_block_read2(p1_nb + kb * 48u + 32u);
      const uint8 w = as_uint8(unpack_w6_xe_k32(lo4, hi2));
      acc = opt_eval_i8x32_zp(w, x4, kb << 3, 0.25f, sc, zs, acc);
    }
  }
  if (k_slice == 0u && active_kb > full_kb32) {
    acc += sg8_range_w6(W, x, nb_cnt, nb, lane, K, eff_shift, has_zp, full_kb32, active_kb);
  }
  return acc;
}

inline float sg8_strided_w5(__global const uchar* __restrict__ W,
                            __global const float* __restrict__ x,
                            uint nb_cnt, uint nb, uint lane,
                            uint K, uint gs_shift, uint has_zp,
                            uint k_slice, uint k_par) {
  const uint eff_shift = (gs_shift != 0u) ? 1u : 0u;
  const uint k_pad = (K + 63u) & ~63u;
  const uint kb64 = k_pad >> 6;
  const uint num_kg = (k_pad >> 5) >> eff_shift;
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb64) * 80ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W + (ulong)nb_cnt * (ulong)kb64 * 320ul) +
      ((ulong)nb * (ulong)num_kg) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb64 = K >> 6;
  const uint active_kb = (K + 31u) >> 5;
  float acc = 0.0f;

  if (!has_zp) {
    __attribute__((opencl_unroll_hint(1)))
    for (uint k64 = k_slice; k64 < full_kb64; k64 += k_par) {
      const uint8 w8 = intel_sub_group_block_read8(p1_nb + k64 * 80u);
      const uint2 w2 = intel_sub_group_block_read2(p1_nb + k64 * 80u + 64u);
      const uint kb0 = k64 << 1;
      const float sc0 = u16_to_f32(p2_nb[(kb0 >> eff_shift) * 8u]);
      const float sc1 = (eff_shift != 0u) ? sc0 : u16_to_f32(p2_nb[(kb0 + 1u) * 8u]);
      {
        const uint8 w = as_uint8(unpack_w5_xe_k32((uint4)(w8.s0, w8.s1, w8.s2, w8.s3), w8.s4));
        acc = fma(sc0, 0.125f * opt_dot_i8x32_sym(w, x4, kb0 << 3), acc);
      }
      {
        const uint8 w = as_uint8(unpack_w5_xe_k32((uint4)(w8.s5, w8.s6, w8.s7, w2.x), w2.y));
        acc = fma(sc1, 0.125f * opt_dot_i8x32_sym(w, x4, (kb0 + 1u) << 3), acc);
      }
    }
  } else {
    __attribute__((opencl_unroll_hint(1)))
    for (uint k64 = k_slice; k64 < full_kb64; k64 += k_par) {
      const uint8 w8 = intel_sub_group_block_read8(p1_nb + k64 * 80u);
      const uint2 w2 = intel_sub_group_block_read2(p1_nb + k64 * 80u + 64u);
      const uint kb0 = k64 << 1;
      const ushort sw0 = p2_nb[(kb0 >> eff_shift) * 8u];
      const float sc0 = decode_w5_scale(sw0, 1u);
      const float zs0 = (float)decode_w5_zs(sw0, 1u);
      {
        const uint8 w = as_uint8(unpack_w5_xe_k32((uint4)(w8.s0, w8.s1, w8.s2, w8.s3), w8.s4));
        acc = opt_eval_i8x32_zp(w, x4, kb0 << 3, 0.125f, sc0, zs0, acc);
      }
      {
        const ushort sw1 = (eff_shift != 0u) ? sw0 : p2_nb[(kb0 + 1u) * 8u];
        const float sc1 = (eff_shift != 0u) ? sc0 : decode_w5_scale(sw1, 1u);
        const float zs1 = (eff_shift != 0u) ? zs0 : (float)decode_w5_zs(sw1, 1u);
        const uint8 w = as_uint8(unpack_w5_xe_k32((uint4)(w8.s5, w8.s6, w8.s7, w2.x), w2.y));
        acc = opt_eval_i8x32_zp(w, x4, (kb0 + 1u) << 3, 0.125f, sc1, zs1, acc);
      }
    }
  }
  if (k_slice == 0u && active_kb > (full_kb64 << 1)) {
    acc += sg8_range_w5(W, x, nb_cnt, nb, lane, K, eff_shift, has_zp, full_kb64 << 1, active_kb);
  }
  return acc;
}

inline float sg8_strided_any(__global const uchar* __restrict__ W,
                             __global const float* __restrict__ x,
                             uint dtype, uint is_fp16, uint nb_cnt, uint nb, uint lane,
                             uint K, uint gs_shift, uint has_zp,
                             uint k_slice, uint k_par) {
  if (dtype == 2u) return sg8_strided_w8(W, x, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par);
  if (dtype == 4u) return sg8_strided_w4(W, x, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par);
  if (dtype == 9u) return sg8_strided_w6(W, x, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par);
  if (dtype == 10u) return sg8_strided_w5(W, x, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par);
  const uint active_kb = (is_fp16) ? ((K + 15u) >> 4) : ((K + 31u) >> 5);
  const uint chunk = (active_kb + k_par - 1u) / k_par;
  const uint kb_lo = k_slice * chunk;
  const uint kb_hi = min(kb_lo + chunk, active_kb);
  if (kb_lo < kb_hi) {
    return sg8_range_any(W, x, dtype, nb_cnt, nb, lane, K, gs_shift, has_zp, kb_lo, kb_hi);
  }
  return 0.0f;
}

// ============================================================================
// 2. Unified ZERO-SLM SG=8 Dense & Multi-WG Split-K GEMV (ALL 7 Xe Dtypes!)
//    Grid: (X = nb_groups, Y = split_k) -> concurrent WGs share L1 x4[k4]!
// ============================================================================

#define DEFINE_SG8_SPLITK_GEMV(NAME, DTYPE_CONST, IS_FP16)                                      \
__attribute__((intel_reqd_sub_group_size(8)))                                                   \
__kernel void NAME(__global const uchar* __restrict__ W_base,                                   \
                   __global const float* __restrict__ x,                                        \
                   __global float* __restrict__ y_or_partials,                                  \
                   __global const uint* __restrict__ expert_ids,                                \
                   uint slot_idx,                                                               \
                   ulong expert_stride_bytes,                                                   \
                   uint N, uint K, uint gs_shift, uint has_zp,                                  \
                   float alpha, float beta) {                                                   \
  const uint n = get_global_id(0);                                                              \
  const uint nb = n >> 3;                                                                       \
  const uint lane = get_sub_group_local_id();                                                   \
  const uint nb_cnt = (N + 7u) >> 3;                                                            \
  if (nb >= nb_cnt) return;                                                                     \
  const uint split_k = get_num_groups(1);                                                       \
  const uint k_slice = get_group_id(1);                                                         \
  const uint active_kb = (IS_FP16) ? ((K + 15u) >> 4) : ((K + 31u) >> 5);                       \
  const uint chunk = (active_kb + split_k - 1u) / split_k;                                      \
  const uint kb_lo = k_slice * chunk;                                                           \
  const uint kb_hi = min(kb_lo + chunk, active_kb);                                             \
  __global const uchar* W = opt_select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes); \
  float acc = 0.0f;                                                                             \
  if (W != 0 && kb_lo < kb_hi) {                                                                \
    acc = sg8_range_any(W, x, DTYPE_CONST, nb_cnt, nb, lane, K, gs_shift, has_zp,               \
                        kb_lo, kb_hi);                                                          \
  }                                                                                             \
  if (n < N) {                                                                                  \
    if (split_k == 1u) {                                                                        \
      opt_write_y(y_or_partials, n, acc, alpha, beta);                                          \
    } else {                                                                                    \
      y_or_partials[(ulong)k_slice * (ulong)N + (ulong)n] = acc;                                \
    }                                                                                           \
  }                                                                                             \
}

// ----------------------------------------------------------------------------
// Tall-matrix W4_XE GEMV: each SG=8 thread computes 4 consecutive row-blocks (32 rows) and loads
// each x[32] slice ONCE for all 4 (the 1-row-block kernel re-reads 128 B of x per 16 B of 4-bit
// weights per lane). Measured on [248320 x 2048] g32 (Ticket 13, verification/v11-perf/13_*):
// in-model draft head 6.58 -> 3.80 ms; isolated bench inconsistent (41.5 -> 72.3 GB/s on a busy
// NAS, but 91.6 default vs 84.5 tall GB/s in a later run). Zero SLM, zero barriers.
// Requires K % (32 << gs_shift) == 0 (checked by the host dispatcher).
// ----------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_sg8_w4_xe_rb4(__global const uchar* __restrict__ W,
                                 __global const float* __restrict__ x,
                                 __global float* __restrict__ y,
                                 uint N, uint K, uint gs_shift, uint has_zp,
                                 float alpha, float beta) {
  const uint lane = get_sub_group_local_id();
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = (uint)(get_global_id(0) >> 3) * 4u;
  if (nb0 >= nb_cnt) return;
  const uint nrb = min(4u, nb_cnt - nb0);
  const uint gs = 32u << gs_shift;
  const uint kb32 = ((K + gs - 1u) & ~(gs - 1u)) >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
  __global const uint* p1 = (__global const uint*)W + (ulong)nb0 * (ulong)kb32 * 32ul;
  __global const ushort* p2 =
      (__global const ushort*)(W + p1_bytes) + (ulong)nb0 * (ulong)num_kg * 8ul + lane;
  __global const ushort* p3 =
      (__global const ushort*)(W + p1_bytes + p2_bytes) + (ulong)nb0 * (ulong)num_kg * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;
  const ulong p1_rb = (ulong)kb32 * 32ul;   // uints per row-block
  const ulong p2_rb = (ulong)num_kg * 8ul;  // ushorts per row-block

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const uint kb_end = K >> 5;
  uint kb_start = 0u;
  if (!has_zp && gs_shift != 0u) {
    const uint nb1 = (nb0 + 1u < nb_cnt) ? (nb0 + 1u) : nb0;
    const uint nb2 = (nb0 + 2u < nb_cnt) ? (nb0 + 2u) : nb0;
    const uint nb3 = (nb0 + 3u < nb_cnt) ? (nb0 + 3u) : nb0;
    __global const uint* p1_1 = (__global const uint*)W + ((ulong)nb1 * (ulong)kb32) * 32ul;
    __global const uint* p1_2 = (__global const uint*)W + ((ulong)nb2 * (ulong)kb32) * 32ul;
    __global const uint* p1_3 = (__global const uint*)W + ((ulong)nb3 * (ulong)kb32) * 32ul;
    __global const ushort* p2_1 = (__global const ushort*)(W + p1_bytes) + ((ulong)nb1 * (ulong)num_kg) * 8ul + lane;
    __global const ushort* p2_2 = (__global const ushort*)(W + p1_bytes) + ((ulong)nb2 * (ulong)num_kg) * 8ul + lane;
    __global const ushort* p2_3 = (__global const ushort*)(W + p1_bytes) + ((ulong)nb3 * (ulong)num_kg) * 8ul + lane;
    const uint pair_end = kb_end & ~1u;
    for (uint kb = 0u; kb < pair_end; kb += 2u) {
      const uint kg8 = (kb >> gs_shift) * 8u;
      const uint8 w0 = intel_sub_group_block_read8(p1 + kb * 32u);
      const uint8 w1 = intel_sub_group_block_read8(p1_1 + kb * 32u);
      const uint8 w2 = intel_sub_group_block_read8(p1_2 + kb * 32u);
      const uint8 w3 = intel_sub_group_block_read8(p1_3 + kb * 32u);
      const float sc0 = u16_to_f32(p2[kg8]);
      const float sc1 = u16_to_f32(p2_1[kg8]);
      const float sc2 = u16_to_f32(p2_2[kg8]);
      const float sc3 = u16_to_f32(p2_3[kg8]);
      {
        const uint k4 = kb << 3;
        const float4 y0 = OPT_LOAD_X4(x4 + k4, 0), y1 = OPT_LOAD_X4(x4 + k4, 1), y2 = OPT_LOAD_X4(x4 + k4, 2), y3 = OPT_LOAD_X4(x4 + k4, 3);
        const float4 y4 = OPT_LOAD_X4(x4 + k4, 4), y5 = OPT_LOAD_X4(x4 + k4, 5), y6 = OPT_LOAD_X4(x4 + k4, 6), y7 = OPT_LOAD_X4(x4 + k4, 7);
        const float xsum = sum_f4(y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7);
        if (nrb > 0u) { const float qx = dot_nib8_u4(w0.s0, y0, y1) + dot_nib8_u4(w0.s1, y2, y3) + dot_nib8_u4(w0.s2, y4, y5) + dot_nib8_u4(w0.s3, y6, y7); acc0 = fma(sc0, fma(-8.0f, xsum, qx), acc0); }
        if (nrb > 1u) { const float qx = dot_nib8_u4(w1.s0, y0, y1) + dot_nib8_u4(w1.s1, y2, y3) + dot_nib8_u4(w1.s2, y4, y5) + dot_nib8_u4(w1.s3, y6, y7); acc1 = fma(sc1, fma(-8.0f, xsum, qx), acc1); }
        if (nrb > 2u) { const float qx = dot_nib8_u4(w2.s0, y0, y1) + dot_nib8_u4(w2.s1, y2, y3) + dot_nib8_u4(w2.s2, y4, y5) + dot_nib8_u4(w2.s3, y6, y7); acc2 = fma(sc2, fma(-8.0f, xsum, qx), acc2); }
        if (nrb > 3u) { const float qx = dot_nib8_u4(w3.s0, y0, y1) + dot_nib8_u4(w3.s1, y2, y3) + dot_nib8_u4(w3.s2, y4, y5) + dot_nib8_u4(w3.s3, y6, y7); acc3 = fma(sc3, fma(-8.0f, xsum, qx), acc3); }
      }
      {
        const uint k4 = (kb + 1u) << 3;
        const float4 y0 = OPT_LOAD_X4(x4 + k4, 0), y1 = OPT_LOAD_X4(x4 + k4, 1), y2 = OPT_LOAD_X4(x4 + k4, 2), y3 = OPT_LOAD_X4(x4 + k4, 3);
        const float4 y4 = OPT_LOAD_X4(x4 + k4, 4), y5 = OPT_LOAD_X4(x4 + k4, 5), y6 = OPT_LOAD_X4(x4 + k4, 6), y7 = OPT_LOAD_X4(x4 + k4, 7);
        const float xsum = sum_f4(y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7);
        if (nrb > 0u) { const float qx = dot_nib8_u4(w0.s4, y0, y1) + dot_nib8_u4(w0.s5, y2, y3) + dot_nib8_u4(w0.s6, y4, y5) + dot_nib8_u4(w0.s7, y6, y7); acc0 = fma(sc0, fma(-8.0f, xsum, qx), acc0); }
        if (nrb > 1u) { const float qx = dot_nib8_u4(w1.s4, y0, y1) + dot_nib8_u4(w1.s5, y2, y3) + dot_nib8_u4(w1.s6, y4, y5) + dot_nib8_u4(w1.s7, y6, y7); acc1 = fma(sc1, fma(-8.0f, xsum, qx), acc1); }
        if (nrb > 2u) { const float qx = dot_nib8_u4(w2.s4, y0, y1) + dot_nib8_u4(w2.s5, y2, y3) + dot_nib8_u4(w2.s6, y4, y5) + dot_nib8_u4(w2.s7, y6, y7); acc2 = fma(sc2, fma(-8.0f, xsum, qx), acc2); }
        if (nrb > 3u) { const float qx = dot_nib8_u4(w3.s4, y0, y1) + dot_nib8_u4(w3.s5, y2, y3) + dot_nib8_u4(w3.s6, y4, y5) + dot_nib8_u4(w3.s7, y6, y7); acc3 = fma(sc3, fma(-8.0f, xsum, qx), acc3); }
      }
    }
    kb_start = pair_end;
  }
  for (uint kb = kb_start; kb < kb_end; ++kb) {
    const uint k4 = kb << 3;
    const float4 x0 = OPT_LOAD_X4(x4 + k4, 0), x1 = OPT_LOAD_X4(x4 + k4, 1), x2 = OPT_LOAD_X4(x4 + k4, 2), x3 = OPT_LOAD_X4(x4 + k4, 3);
    const float4 x5 = OPT_LOAD_X4(x4 + k4, 4), x6 = OPT_LOAD_X4(x4 + k4, 5), x7 = OPT_LOAD_X4(x4 + k4, 6), x8 = OPT_LOAD_X4(x4 + k4, 7);
    const float xsum = sum_f4(x0 + x1 + x2 + x3 + x5 + x6 + x7 + x8);
    const uint kg8 = (kb >> gs_shift) * 8u;
#define RB4_STEP(R, ACC)                                                                      \
    if ((R) < nrb) {                                                                          \
      const uint4 w = intel_sub_group_block_read4(p1 + (ulong)(R) * p1_rb + kb * 32u);        \
      const float qx = dot_nib8_u4(w.s0, x0, x1) + dot_nib8_u4(w.s1, x2, x3) +                \
                       dot_nib8_u4(w.s2, x5, x6) + dot_nib8_u4(w.s3, x7, x8);                 \
      const ulong s_off = (ulong)(R) * p2_rb + kg8;                                           \
      float sc = 0.0f, zp = 0.0f;                                                             \
      decode_w4_scale_and_zp(p2[s_off], p3, s_off, has_zp, &sc, &zp);                         \
      if (has_zp) {                                                                           \
        ACC = fma(sc, qx, fma(-zp, xsum, ACC));                                               \
      } else {                                                                                \
        ACC = fma(sc, fma(-8.0f, xsum, qx), ACC);                                             \
      }                                                                                       \
    }
    RB4_STEP(0u, acc0)
    RB4_STEP(1u, acc1)
    RB4_STEP(2u, acc2)
    RB4_STEP(3u, acc3)
#undef RB4_STEP
  }
  const uint n0 = nb0 * 8u + lane;
  if (n0 < N) opt_write_y(y, n0, acc0, alpha, beta);
  if (nrb > 1u && n0 + 8u < N) opt_write_y(y, n0 + 8u, acc1, alpha, beta);
  if (nrb > 2u && n0 + 16u < N) opt_write_y(y, n0 + 16u, acc2, alpha, beta);
  if (nrb > 3u && n0 + 24u < N) opt_write_y(y, n0 + 24u, acc3, alpha, beta);
}

DEFINE_SG8_SPLITK_GEMV(gemv_sg8_fp16_xe,   1u, 1)
DEFINE_SG8_SPLITK_GEMV(gemv_sg8_w8_xe,     2u, 0)
DEFINE_SG8_SPLITK_GEMV(gemv_sg8_w4_xe,     4u, 0)
DEFINE_SG8_SPLITK_GEMV(gemv_sg8_iq4_xs_xe, 5u, 0)
DEFINE_SG8_SPLITK_GEMV(gemv_sg8_q4_k_xe,   6u, 0)
DEFINE_SG8_SPLITK_GEMV(gemv_sg8_q5_k_xe,   7u, 0)
DEFINE_SG8_SPLITK_GEMV(gemv_sg8_q6_k_xe,   8u, 0)
DEFINE_SG8_SPLITK_GEMV(gemv_sg8_w6_xe,     9u, 0)
DEFINE_SG8_SPLITK_GEMV(gemv_sg8_w5_xe,    10u, 0)

// ============================================================================
// 2b. Single-Launch Intra-WG Split-K SG=8 Dense GEMV (ALL 7 Xe Dtypes!)
//     Zero global Split-K scratch, zero internal barrier, zero reduce launch!
//     Supports multiple nb per WG (`nb_per_wg = (local_x >> 3) / k_par`) so
//     WGs keep >= 8 SGs/WG (100% EU occupancy) while eliminating wave tails.
// ============================================================================

#define DEFINE_SG8_KPAR_GEMV(NAME, DTYPE_CONST, IS_FP16)                                        \
__attribute__((intel_reqd_sub_group_size(8)))                                                   \
__kernel void NAME(__global const uchar* __restrict__ W_base,                                   \
                   __global const float* __restrict__ x,                                        \
                   __global float* __restrict__ y,                                              \
                   __global const uint* __restrict__ expert_ids,                                \
                   uint slot_idx,                                                               \
                   ulong expert_stride_bytes,                                                   \
                   uint N, uint K, uint gs_shift, uint has_zp,                                  \
                   uint k_par, float alpha, float beta) {                                       \
  __local float red[32 * 8];                                                                    \
  const uint sg_id = get_sub_group_id();                                                        \
  const uint lane = get_sub_group_local_id();                                                   \
  const uint total_sgs = get_local_size(0) >> 3;                                                \
  const uint nb_per_wg = total_sgs / k_par;                                                     \
  const uint local_nb = sg_id / k_par;                                                          \
  const uint k_slice = sg_id - local_nb * k_par;                                                \
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                       \
  const uint nb_cnt = (N + 7u) >> 3;                                                            \
  float acc = 0.0f;                                                                             \
  if (nb < nb_cnt) {                                                                            \
    __global const uchar* W =                                                                   \
        opt_select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes);               \
    if (W != 0) {                                                                               \
      acc = sg8_strided_any(W, x, DTYPE_CONST, IS_FP16, nb_cnt, nb, lane, K, gs_shift, has_zp,  \
                            k_slice, k_par);                                                    \
    }                                                                                           \
  }                                                                                             \
  red[sg_id * 8u + lane] = acc;                                                                 \
  barrier(CLK_LOCAL_MEM_FENCE);                                                                 \
  if (nb < nb_cnt && k_slice == 0u) {                                                           \
    const uint base = local_nb * k_par;                                                         \
    float sum = red[base * 8u + lane];                                                          \
    for (uint s = 1u; s < k_par; ++s) {                                                         \
      sum += red[(base + s) * 8u + lane];                                                       \
    }                                                                                           \
    const uint n = nb * 8u + lane;                                                              \
    if (n < N) {                                                                                \
      opt_write_y(y, n, sum, alpha, beta);                                                      \
    }                                                                                           \
  }                                                                                             \
  barrier(CLK_LOCAL_MEM_FENCE);                                                                 \
}

DEFINE_SG8_KPAR_GEMV(gemv_sg8_kpar_fp16_xe,   1u, 1)
DEFINE_SG8_KPAR_GEMV(gemv_sg8_kpar_w8_xe,     2u, 0)
DEFINE_SG8_KPAR_GEMV(gemv_sg8_kpar_w4_xe,     4u, 0)
DEFINE_SG8_KPAR_GEMV(gemv_sg8_kpar_iq4_xs_xe, 5u, 0)
DEFINE_SG8_KPAR_GEMV(gemv_sg8_kpar_q4_k_xe,   6u, 0)
DEFINE_SG8_KPAR_GEMV(gemv_sg8_kpar_q5_k_xe,   7u, 0)
DEFINE_SG8_KPAR_GEMV(gemv_sg8_kpar_q6_k_xe,   8u, 0)
DEFINE_SG8_KPAR_GEMV(gemv_sg8_kpar_w6_xe,     9u, 0)
DEFINE_SG8_KPAR_GEMV(gemv_sg8_kpar_w5_xe,    10u, 0)

// ============================================================================
// 2c. Fused Single-Launch Hyper-Connection Kernels (ALL 7 Xe Dtypes!)
//     - hc_down_silu_split_*: W_down_inject @ x_norm -> /hc_count -> silu(lo) + inject
//     - hc_up_mix_collapse_*: W_up @ lo -> sigmoid(gate) -> 4-stream collapse -> mixed_out
//     Exact FP32 accumulation, exact FP32 SiLU/sigmoid, zero intermediate DRAM writes!
// ============================================================================

// Dedicated 8-kb W8_XE helper for HC down (k_par=32, 8 kb/SG) & HC up (k_par=1, 8 kb/SG):
// Loads all 8 fp16 scales in ONE single 128-byte LSC block read (intel_sub_group_block_read_us8),
// leaving sg8_range_w8 untouched for long-K LMHead W8_XE (101%+ STREAM).
inline float sg8_w8_step(__global const uint* p1_nb, __global const float4* x4, uint kb) {
  const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 64u);
  const uint k4 = kb << 3;
  return dot(convert_float4(as_char4(w.s0)), OPT_LOAD_X4(x4 + k4, 0)) +
         dot(convert_float4(as_char4(w.s1)), OPT_LOAD_X4(x4 + k4, 1)) +
         dot(convert_float4(as_char4(w.s2)), OPT_LOAD_X4(x4 + k4, 2)) +
         dot(convert_float4(as_char4(w.s3)), OPT_LOAD_X4(x4 + k4, 3)) +
         dot(convert_float4(as_char4(w.s4)), OPT_LOAD_X4(x4 + k4, 4)) +
         dot(convert_float4(as_char4(w.s5)), OPT_LOAD_X4(x4 + k4, 5)) +
         dot(convert_float4(as_char4(w.s6)), OPT_LOAD_X4(x4 + k4, 6)) +
         dot(convert_float4(as_char4(w.s7)), OPT_LOAD_X4(x4 + k4, 7));
}

inline float sg8_hc_range_any(__global const uchar* __restrict__ W,
                              __global const float* __restrict__ x,
                              uint dtype, uint nb_cnt, uint nb, uint lane,
                              uint K, uint gs_shift, uint has_zp,
                              uint kb_lo, uint kb_hi) {
  if (dtype == 4u && gs_shift == 0u && !has_zp && (kb_hi - kb_lo) == 8u && kb_hi <= (K >> 5)) {
    const uint kb32 = ((K + 31u) & ~31u) >> 5;
    __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
    __global const ushort* p2_row =
        (__global const ushort*)(W + (ulong)nb_cnt * (ulong)kb32 * 128ul) +
        ((ulong)nb * (ulong)kb32) * 8ul;
    __global const float4* x4 = (__global const float4*)x;
    const ushort8 sc8 = intel_sub_group_block_read_us8(p2_row + kb_lo * 8u);
    float acc = 0.0f;
    acc = eval_w4_dual_pair(intel_sub_group_block_read8(p1_nb + (kb_lo + 0u) * 32u),
                            u16_to_f32(sc8.s0), u16_to_f32(sc8.s1), x4, kb_lo + 0u, acc);
    acc = eval_w4_dual_pair(intel_sub_group_block_read8(p1_nb + (kb_lo + 2u) * 32u),
                            u16_to_f32(sc8.s2), u16_to_f32(sc8.s3), x4, kb_lo + 2u, acc);
    acc = eval_w4_dual_pair(intel_sub_group_block_read8(p1_nb + (kb_lo + 4u) * 32u),
                            u16_to_f32(sc8.s4), u16_to_f32(sc8.s5), x4, kb_lo + 4u, acc);
    acc = eval_w4_dual_pair(intel_sub_group_block_read8(p1_nb + (kb_lo + 6u) * 32u),
                            u16_to_f32(sc8.s6), u16_to_f32(sc8.s7), x4, kb_lo + 6u, acc);
    return acc;
  }
  if (dtype == 2u && gs_shift == 0u && (kb_hi - kb_lo) == 8u && kb_hi <= (K >> 5)) {
    const uint kb32 = ((K + 31u) & ~31u) >> 5;
    __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 64ul;
    __global const ushort* p2_row =
        (__global const ushort*)(W + (ulong)nb_cnt * (ulong)kb32 * 256ul) +
        ((ulong)nb * (ulong)kb32) * 8ul;
    __global const float4* x4 = (__global const float4*)x;
    const ushort8 sc8 = intel_sub_group_block_read_us8(p2_row + kb_lo * 8u);
    float acc = 0.0f;
    acc = fma(u16_to_f32(sc8.s0), sg8_w8_step(p1_nb, x4, kb_lo + 0u), acc);
    acc = fma(u16_to_f32(sc8.s1), sg8_w8_step(p1_nb, x4, kb_lo + 1u), acc);
    acc = fma(u16_to_f32(sc8.s2), sg8_w8_step(p1_nb, x4, kb_lo + 2u), acc);
    acc = fma(u16_to_f32(sc8.s3), sg8_w8_step(p1_nb, x4, kb_lo + 3u), acc);
    acc = fma(u16_to_f32(sc8.s4), sg8_w8_step(p1_nb, x4, kb_lo + 4u), acc);
    acc = fma(u16_to_f32(sc8.s5), sg8_w8_step(p1_nb, x4, kb_lo + 5u), acc);
    acc = fma(u16_to_f32(sc8.s6), sg8_w8_step(p1_nb, x4, kb_lo + 6u), acc);
    acc = fma(u16_to_f32(sc8.s7), sg8_w8_step(p1_nb, x4, kb_lo + 7u), acc);
    return acc;
  }
  return sg8_range_any(W, x, dtype, nb_cnt, nb, lane, K, gs_shift, has_zp, kb_lo, kb_hi);
}

#define DEFINE_SG8_HC_DOWN_SILU_SPLIT(NAME, DTYPE_CONST, IS_FP16)                               \
__attribute__((intel_reqd_sub_group_size(8)))                                                   \
__kernel void NAME(__global const uchar* __restrict__ W,                                        \
                   __global const float* __restrict__ x_norm,                                   \
                   __global float* __restrict__ lo_out,                                         \
                   __global float* __restrict__ inject_out,                                     \
                   uint N, uint K, uint gs_shift, uint has_zp,                                  \
                   uint hc_lowrank, uint hc_count, uint nb_offset) {                            \
  __local float red[32 * 8];                                                                    \
  const uint nb = nb_offset + get_group_id(0);                                                  \
  const uint nb_cnt = (N + 7u) >> 3;                                                            \
  const uint sg_id = get_sub_group_id();                                                        \
  const uint lane = get_sub_group_local_id();                                                   \
  const uint k_par = get_local_size(0) >> 3;                                                    \
  const uint active_kb = (IS_FP16) ? ((K + 15u) >> 4) : ((K + 31u) >> 5);                       \
  const uint chunk = (active_kb + k_par - 1u) / k_par;                                          \
  const uint kb_lo = sg_id * chunk;                                                             \
  const uint kb_hi = min(kb_lo + chunk, active_kb);                                             \
  float acc = 0.0f;                                                                             \
  if (nb < nb_cnt && kb_lo < kb_hi) {                                                           \
    acc = sg8_hc_range_any(W, x_norm, DTYPE_CONST, nb_cnt, nb, lane, K, gs_shift, has_zp,       \
                           kb_lo, kb_hi);                                                       \
  }                                                                                             \
  red[sg_id * 8u + lane] = acc;                                                                 \
  barrier(CLK_LOCAL_MEM_FENCE);                                                                 \
  if (nb < nb_cnt && sg_id == 0u) {                                                             \
    float sum = red[lane];                                                                      \
    for (uint s = 1u; s < k_par; ++s) {                                                         \
      sum += red[s * 8u + lane];                                                                \
    }                                                                                           \
    const uint n = nb * 8u + lane;                                                              \
    const float inv_hc = 1.0f / (float)hc_count;                                                \
    if (n < hc_lowrank) {                                                                       \
      lo_out[n] = opt_silu(sum * inv_hc);                                                       \
    } else if (inject_out != 0 && n < hc_lowrank + hc_count) {                                  \
      inject_out[n - hc_lowrank] = sum * inv_hc;                                                \
    }                                                                                           \
  }                                                                                             \
  barrier(CLK_LOCAL_MEM_FENCE);                                                                 \
}

DEFINE_SG8_HC_DOWN_SILU_SPLIT(hc_down_silu_split_fp16_xe,   1u, 1)
DEFINE_SG8_HC_DOWN_SILU_SPLIT(hc_down_silu_split_w8_xe,     2u, 0)
DEFINE_SG8_HC_DOWN_SILU_SPLIT(hc_down_silu_split_w4_xe,     4u, 0)
DEFINE_SG8_HC_DOWN_SILU_SPLIT(hc_down_silu_split_iq4_xs_xe, 5u, 0)
DEFINE_SG8_HC_DOWN_SILU_SPLIT(hc_down_silu_split_q4_k_xe,   6u, 0)
DEFINE_SG8_HC_DOWN_SILU_SPLIT(hc_down_silu_split_q5_k_xe,   7u, 0)
DEFINE_SG8_HC_DOWN_SILU_SPLIT(hc_down_silu_split_q6_k_xe,   8u, 0)

#define DEFINE_SG8_HC_UP_MIX_COLLAPSE(NAME, DTYPE_CONST, IS_FP16)                               \
__attribute__((intel_reqd_sub_group_size(8)))                                                   \
__kernel void NAME(__global const uchar* __restrict__ W_up,                                     \
                   __global const float* __restrict__ lo,                                       \
                   __global const float* __restrict__ x_norm,                                   \
                   __global float* __restrict__ mixed_out,                                      \
                   uint D, uint K, uint gs_shift, uint has_zp,                                  \
                   uint hc_count, uint k_par) {                                                 \
  __local float red[32 * 8];                                                                    \
  const uint sg_id = get_sub_group_id();                                                        \
  const uint lane = get_sub_group_local_id();                                                   \
  const uint total_sgs = get_local_size(0) >> 3;                                                \
  const uint sgs_per_nbd = hc_count * k_par;                                                    \
  const uint nb_per_wg = total_sgs / sgs_per_nbd;                                               \
  const uint local_nbd = sg_id / sgs_per_nbd;                                                   \
  const uint rem = sg_id - local_nbd * sgs_per_nbd;                                             \
  const uint s = rem / k_par;                                                                   \
  const uint k_slice = rem - s * k_par;                                                         \
  const uint nb_d_cnt = D >> 3;                                                                 \
  const uint nb_d = get_group_id(0) * nb_per_wg + local_nbd;                                    \
  const uint nb_cnt = hc_count * nb_d_cnt;                                                      \
  const uint nb = s * nb_d_cnt + nb_d;                                                          \
  float acc = 0.0f;                                                                             \
  if (nb_d < nb_d_cnt) {                                                                        \
    if (k_par == 1u) {                                                                          \
      const uint active_kb = (IS_FP16) ? ((K + 15u) >> 4) : ((K + 31u) >> 5);                   \
      acc = sg8_hc_range_any(W_up, lo, DTYPE_CONST, nb_cnt, nb, lane, K, gs_shift, has_zp, 0u,  \
                             active_kb);                                                        \
    } else {                                                                                    \
      acc = sg8_strided_any(W_up, lo, DTYPE_CONST, IS_FP16, nb_cnt, nb, lane, K, gs_shift,      \
                            has_zp, k_slice, k_par);                                            \
    }                                                                                           \
  }                                                                                             \
  if (k_par == 1u) {                                                                            \
    float contrib = 0.0f;                                                                       \
    if (nb_d < nb_d_cnt) {                                                                      \
      const float g = 1.0f / (1.0f + exp(-acc));                                                \
      contrib = OPT_LOAD_F32(x_norm + (ulong)nb * 8ul + (ulong)lane) * g;                                      \
    }                                                                                           \
    red[sg_id * 8u + lane] = contrib;                                                           \
    barrier(CLK_LOCAL_MEM_FENCE);                                                               \
    if (nb_d < nb_d_cnt && rem == 0u) {                                                         \
      const uint base = local_nbd * hc_count;                                                   \
      float sum = red[base * 8u + lane];                                                        \
      for (uint st = 1u; st < hc_count; ++st) {                                                 \
        sum += red[(base + st) * 8u + lane];                                                    \
      }                                                                                         \
      mixed_out[(ulong)nb_d * 8ul + (ulong)lane] = sum * (1.0f / (float)hc_count);              \
    }                                                                                           \
    barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  } else {                                                                                      \
    red[sg_id * 8u + lane] = acc;                                                               \
    barrier(CLK_LOCAL_MEM_FENCE);                                                               \
    if (nb_d < nb_d_cnt && rem == 0u) {                                                         \
      const uint base = local_nbd * sgs_per_nbd;                                                \
      float mix = 0.0f;                                                                         \
      for (uint st = 0u; st < hc_count; ++st) {                                                 \
        const uint sbase = base + st * k_par;                                                   \
        float gate = red[sbase * 8u + lane];                                                    \
        for (uint ks = 1u; ks < k_par; ++ks) {                                                  \
          gate += red[(sbase + ks) * 8u + lane];                                                \
        }                                                                                       \
        const float g = 1.0f / (1.0f + exp(-gate));                                             \
        const uint nb_st = st * nb_d_cnt + nb_d;                                                \
        mix = fma(OPT_LOAD_F32(x_norm + (ulong)nb_st * 8ul + (ulong)lane), g, mix);                            \
      }                                                                                         \
      mixed_out[(ulong)nb_d * 8ul + (ulong)lane] = mix * (1.0f / (float)hc_count);              \
    }                                                                                           \
    barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  }                                                                                             \
}

DEFINE_SG8_HC_UP_MIX_COLLAPSE(hc_up_mix_collapse_fp16_xe,   1u, 1)
DEFINE_SG8_HC_UP_MIX_COLLAPSE(hc_up_mix_collapse_w8_xe,     2u, 0)
DEFINE_SG8_HC_UP_MIX_COLLAPSE(hc_up_mix_collapse_w4_xe,     4u, 0)
DEFINE_SG8_HC_UP_MIX_COLLAPSE(hc_up_mix_collapse_iq4_xs_xe, 5u, 0)
DEFINE_SG8_HC_UP_MIX_COLLAPSE(hc_up_mix_collapse_q4_k_xe,   6u, 0)
DEFINE_SG8_HC_UP_MIX_COLLAPSE(hc_up_mix_collapse_q5_k_xe,   7u, 0)
DEFINE_SG8_HC_UP_MIX_COLLAPSE(hc_up_mix_collapse_q6_k_xe,   8u, 0)

// ============================================================================
// 3. ZERO-SLM SG=16 Multi-WG Split-K FP32 GEMV (Router [256x2048])
//    Grid: (X = row_groups, Y = split_k) -> proven 52.4+ GB/s even under PL1!
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_sg16_fp32(__global const uchar* __restrict__ W_base,
                             __global const float* __restrict__ x,
                             __global float* __restrict__ y_or_partials,
                             __global const uint* __restrict__ expert_ids,
                             uint slot_idx,
                             ulong expert_stride_bytes,
                             uint N, uint K, uint gs_shift, uint has_zp,
                             float alpha, float beta) {
  (void)gs_shift; (void)has_zp;
  const uint sg_id = get_sub_group_id();
  const uint sg_lane = get_sub_group_local_id();
  const uint row = get_group_id(0) * (get_local_size(0) >> 4) + sg_id;
  if (row >= N) return;

  const uint split_k = get_num_groups(1);
  const uint k_slice = get_group_id(1);
  const uint total_k4 = K >> 2;
  const uint chunk4 = (total_k4 + split_k - 1u) / split_k;
  const uint k4_lo = k_slice * chunk4;
  const uint k4_hi = min(k4_lo + chunk4, total_k4);

  __global const float* W =
      (__global const float*)opt_select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes);
  float acc = 0.0f;
  if (W != 0) {
    __global const float* rptr = W + (ulong)row * (ulong)K;
    __global const float4* x4 = (__global const float4*)x;
    #pragma unroll 4
    for (uint k4 = k4_lo + sg_lane; k4 < k4_hi; k4 += 16u) {
      acc += dot(vload4(k4, rptr), OPT_LOAD_X4(x4 + k4, 0));
    }
    if (k_slice == split_k - 1u && sg_lane == 0u) {
      for (uint k = total_k4 << 2; k < K; ++k) {
        acc = fma(rptr[k], OPT_LOAD_F32(x + k), acc);
      }
    }
  }
  acc = sub_group_reduce_add(acc);
  if (sg_lane == 0u) {
    if (split_k == 1u) {
      opt_write_y(y_or_partials, row, acc, alpha, beta);
    } else {
      y_or_partials[(ulong)k_slice * (ulong)N + (ulong)row] = acc;
    }
  }
}

// ============================================================================
// 4. Deterministic Split-K Reduction Kernel (reads L2-resident partials)
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_splitk_reduce_f32(__global const float* __restrict__ partials,
                                     __global float* __restrict__ y,
                                     uint N, uint split_k,
                                     float alpha, float beta) {
  const uint n = get_global_id(0);
  if (n >= N) return;
  float acc = 0.0f;
  #pragma unroll 4
  for (uint s = 0u; s < split_k; ++s) {
    acc += OPT_LOAD_F32(partials + (ulong)s * (ulong)N + (ulong)n);
  }
  opt_write_y(y, n, acc, alpha, beta);
}

// ============================================================================
// 5. Double-Buffered Wide-Load (256B block_read8) MoE Strided Dot Helpers
//    Software-pipelined 2x outstanding 256B block_read8 + coalesced scale reads
//    with k_par=2 4 KiB page & 64B cacheline co-reading across all 7 Xe dtypes.
//    Verified 0 GRF spills on Intel Arrow Lake Arc 140T (arl-h).
// ============================================================================

inline float eval_w4_pair(uint8 w, ushort2 sc2, __global const float4* x4, uint kb, float acc) {
  const float sc0 = u16_to_f32(sc2.s0);
  const float sc1 = u16_to_f32(sc2.s1);
  const uint k4a = kb << 3;
  float4 xsum = (float4)(0.0f);
  float qx = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 0), xb = OPT_LOAD_X4(x4 + k4a, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 2), xb = OPT_LOAD_X4(x4 + k4a, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 4), xb = OPT_LOAD_X4(x4 + k4a, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 6), xb = OPT_LOAD_X4(x4 + k4a, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
  acc = fma(sc0, fma(-8.0f, sum_f4(xsum), qx), acc);

  const uint k4b = k4a + 8u;
  xsum = (float4)(0.0f);
  qx = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 0), xb = OPT_LOAD_X4(x4 + k4b, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s4, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 2), xb = OPT_LOAD_X4(x4 + k4b, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s5, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 4), xb = OPT_LOAD_X4(x4 + k4b, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s6, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 6), xb = OPT_LOAD_X4(x4 + k4b, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s7, xa, xb); }
  return fma(sc1, fma(-8.0f, sum_f4(xsum), qx), acc);
}

// GEMM_T05: shared-scale pair helper for gs_shift != 0 (g64/g128): one FP16 group scale for both
// 32-element blocks of a 256B block_read8 pair.
inline float eval_w4_shared_pair(uint8 w, float sc, __global const float4* x4, uint kb, float acc) {
  const uint k4a = kb << 3;
  float4 xsum = (float4)(0.0f);
  float qx = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 0), xb = OPT_LOAD_X4(x4 + k4a, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 2), xb = OPT_LOAD_X4(x4 + k4a, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 4), xb = OPT_LOAD_X4(x4 + k4a, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 6), xb = OPT_LOAD_X4(x4 + k4a, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }

  const uint k4b = k4a + 8u;
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 0), xb = OPT_LOAD_X4(x4 + k4b, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s4, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 2), xb = OPT_LOAD_X4(x4 + k4b, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s5, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 4), xb = OPT_LOAD_X4(x4 + k4b, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s6, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 6), xb = OPT_LOAD_X4(x4 + k4b, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s7, xa, xb); }
  return fma(sc, fma(-8.0f, sum_f4(xsum), qx), acc);
}

inline float sg8_moe_strided_w8(__global const uchar* __restrict__ W,
                                __global const float* __restrict__ x,
                                uint nb_cnt, uint nb, uint lane,
                                uint K, uint gs_shift,
                                uint k_slice, uint k_par) {
  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 64ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W + (ulong)nb_cnt * (ulong)kb32 * 256ul) +
      ((ulong)nb * (ulong)num_kg) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint active_kb = (K + 31u) >> 5;
  float acc = 0.0f;

  uint kb = k_slice;
  if (kb < full_kb32) {
    float sc_cur = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u]);
    uint8 w_cur = intel_sub_group_block_read8(p1_nb + kb * 64u);
    for (; kb + k_par < full_kb32; kb += k_par) {
      const uint kb_next = kb + k_par;
      const float sc_next = u16_to_f32(p2_nb[(kb_next >> gs_shift) * 8u]);
      const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 64u);
      const uint k4 = kb << 3;
      const float s = dot(convert_float4(as_char4(w_cur.s0)), OPT_LOAD_X4(x4 + k4, 0)) +
                      dot(convert_float4(as_char4(w_cur.s1)), OPT_LOAD_X4(x4 + k4, 1)) +
                      dot(convert_float4(as_char4(w_cur.s2)), OPT_LOAD_X4(x4 + k4, 2)) +
                      dot(convert_float4(as_char4(w_cur.s3)), OPT_LOAD_X4(x4 + k4, 3)) +
                      dot(convert_float4(as_char4(w_cur.s4)), OPT_LOAD_X4(x4 + k4, 4)) +
                      dot(convert_float4(as_char4(w_cur.s5)), OPT_LOAD_X4(x4 + k4, 5)) +
                      dot(convert_float4(as_char4(w_cur.s6)), OPT_LOAD_X4(x4 + k4, 6)) +
                      dot(convert_float4(as_char4(w_cur.s7)), OPT_LOAD_X4(x4 + k4, 7));
      acc = fma(sc_cur, s, acc);
      sc_cur = sc_next;
      w_cur = w_next;
    }
    const uint k4 = kb << 3;
    const float s = dot(convert_float4(as_char4(w_cur.s0)), OPT_LOAD_X4(x4 + k4, 0)) +
                    dot(convert_float4(as_char4(w_cur.s1)), OPT_LOAD_X4(x4 + k4, 1)) +
                    dot(convert_float4(as_char4(w_cur.s2)), OPT_LOAD_X4(x4 + k4, 2)) +
                    dot(convert_float4(as_char4(w_cur.s3)), OPT_LOAD_X4(x4 + k4, 3)) +
                    dot(convert_float4(as_char4(w_cur.s4)), OPT_LOAD_X4(x4 + k4, 4)) +
                    dot(convert_float4(as_char4(w_cur.s5)), OPT_LOAD_X4(x4 + k4, 5)) +
                    dot(convert_float4(as_char4(w_cur.s6)), OPT_LOAD_X4(x4 + k4, 6)) +
                    dot(convert_float4(as_char4(w_cur.s7)), OPT_LOAD_X4(x4 + k4, 7));
    acc = fma(sc_cur, s, acc);
  }
  if (k_slice == 0u && active_kb > full_kb32) {
    acc += sg8_range_w8(W, x, nb_cnt, nb, lane, K, gs_shift, full_kb32, active_kb);
  }
  return acc;
}

inline float sg8_moe_strided_w4(__global const uchar* __restrict__ W,
                                __global const float* __restrict__ x,
                                uint nb_cnt, uint nb, uint lane,
                                uint K, uint gs_shift, uint has_zp,
                                uint k_slice, uint k_par) {
  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const ushort* p2_row =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
  __global const ushort* p3_row =
      (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint active_kb = (K + 31u) >> 5;
  const uint pair_end = full_kb32 & ~1u;
  const uint kb_step = k_par << 1;
  float acc = 0.0f;

  if (!has_zp) {
    if (gs_shift == 0u) {
      uint kb = k_slice << 1;
      if (kb < pair_end) {
        ushort2 sc_cur = intel_sub_group_block_read_us2(p2_row + kb * 8u);
        uint8 w_cur = intel_sub_group_block_read8(p1_nb + kb * 32u);
        for (; kb + kb_step < pair_end; kb += kb_step) {
          const uint kb_next = kb + kb_step;
          const ushort2 sc_next = intel_sub_group_block_read_us2(p2_row + kb_next * 8u);
          const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
          acc = eval_w4_pair(w_cur, sc_cur, x4, kb, acc);
          sc_cur = sc_next;
          w_cur = w_next;
        }
        acc = eval_w4_pair(w_cur, sc_cur, x4, kb, acc);
      }
    } else {
      uint kb = k_slice << 1;
      if (kb < pair_end) {
        float sc_cur = u16_to_f32(p2_row[(kb >> gs_shift) * 8u + lane]);
        uint8 w_cur = intel_sub_group_block_read8(p1_nb + kb * 32u);
        for (; kb + kb_step < pair_end; kb += kb_step) {
          const uint kb_next = kb + kb_step;
          const float sc_next = u16_to_f32(p2_row[(kb_next >> gs_shift) * 8u + lane]);
          const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
          acc = eval_w4_shared_pair(w_cur, sc_cur, x4, kb, acc);
          sc_cur = sc_next;
          w_cur = w_next;
        }
        acc = eval_w4_shared_pair(w_cur, sc_cur, x4, kb, acc);
      }
    }
  } else {
    #pragma unroll 2
    for (uint kb = k_slice << 1; kb < pair_end; kb += kb_step) {
      float sc0, sc1, zp0, zp1;
      if (gs_shift == 0u) {
        const ushort2 sc2 = intel_sub_group_block_read_us2(p2_row + kb * 8u);
        if (has_zp == 2u) {
          sc0 = decode_w4_sw_scale(sc2.s0); sc1 = decode_w4_sw_scale(sc2.s1);
          zp0 = sc0 * decode_w4_sw_zero(sc2.s0); zp1 = sc1 * decode_w4_sw_zero(sc2.s1);
        } else {
          const ushort2 zp2 = intel_sub_group_block_read_us2(p3_row + kb * 8u);
          sc0 = u16_to_f32(sc2.s0); sc1 = u16_to_f32(sc2.s1);
          zp0 = u16_to_f32(zp2.s0); zp1 = u16_to_f32(zp2.s1);
        }
      } else {
        const uint idx = (kb >> gs_shift) * 8u + lane;
        const ushort sw = p2_row[idx];
        sc0 = (has_zp == 2u) ? decode_w4_sw_scale(sw) : u16_to_f32(sw);
        sc1 = sc0;
        zp0 = (has_zp == 2u) ? (sc0 * decode_w4_sw_zero(sw)) : u16_to_f32(p3_row[idx]);
        zp1 = zp0;
      }
      const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
      const uint k4a = kb << 3;
      float4 xsum = (float4)(0.0f);
      float qx = 0.0f;
      { const float4 xa = OPT_LOAD_X4(x4 + k4a, 0), xb = OPT_LOAD_X4(x4 + k4a, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4a, 2), xb = OPT_LOAD_X4(x4 + k4a, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4a, 4), xb = OPT_LOAD_X4(x4 + k4a, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4a, 6), xb = OPT_LOAD_X4(x4 + k4a, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
      acc = fma(sc0, qx, fma(-zp0, sum_f4(xsum), acc));

      const uint k4b = k4a + 8u;
      xsum = (float4)(0.0f);
      qx = 0.0f;
      { const float4 xa = OPT_LOAD_X4(x4 + k4b, 0), xb = OPT_LOAD_X4(x4 + k4b, 1); xsum += xa + xb; qx += dot_nib8_u4(w.s4, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4b, 2), xb = OPT_LOAD_X4(x4 + k4b, 3); xsum += xa + xb; qx += dot_nib8_u4(w.s5, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4b, 4), xb = OPT_LOAD_X4(x4 + k4b, 5); xsum += xa + xb; qx += dot_nib8_u4(w.s6, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4b, 6), xb = OPT_LOAD_X4(x4 + k4b, 7); xsum += xa + xb; qx += dot_nib8_u4(w.s7, xa, xb); }
      acc = fma(sc1, qx, fma(-zp1, sum_f4(xsum), acc));
    }
  }

  if (k_slice == 0u && active_kb > pair_end) {
    acc += sg8_range_w4(W, x, nb_cnt, nb, lane, K, gs_shift, has_zp, pair_end, active_kb);
  }
  return acc;
}

inline float eval_iq4_xs_pair(uint8 w, float dl0, float dl1, __global const float4* x4, uint kb, float acc) {
  const uint k4a = kb << 3;
  const float b0 = dot_iq4_8(w.s0, OPT_LOAD_X4(x4 + k4a, 0), OPT_LOAD_X4(x4 + k4a, 1)) +
                   dot_iq4_8(w.s1, OPT_LOAD_X4(x4 + k4a, 2), OPT_LOAD_X4(x4 + k4a, 3)) +
                   dot_iq4_8(w.s2, OPT_LOAD_X4(x4 + k4a, 4), OPT_LOAD_X4(x4 + k4a, 5)) +
                   dot_iq4_8(w.s3, OPT_LOAD_X4(x4 + k4a, 6), OPT_LOAD_X4(x4 + k4a, 7));
  acc = fma(dl0, b0, acc);
  const uint k4b = k4a + 8u;
  const float b1 = dot_iq4_8(w.s4, OPT_LOAD_X4(x4 + k4b, 0), OPT_LOAD_X4(x4 + k4b, 1)) +
                   dot_iq4_8(w.s5, OPT_LOAD_X4(x4 + k4b, 2), OPT_LOAD_X4(x4 + k4b, 3)) +
                   dot_iq4_8(w.s6, OPT_LOAD_X4(x4 + k4b, 4), OPT_LOAD_X4(x4 + k4b, 5)) +
                   dot_iq4_8(w.s7, OPT_LOAD_X4(x4 + k4b, 6), OPT_LOAD_X4(x4 + k4b, 7));
  return fma(dl1, b1, acc);
}

inline float sg8_moe_strided_iq4_xs(__global const uchar* __restrict__ W,
                                    __global const float* __restrict__ x,
                                    uint nb_cnt, uint nb, uint lane,
                                    uint K, uint k_slice, uint k_par) {
  const uint k_pad = (K + 255u) & ~255u;
  const uint kb32 = k_pad >> 5;
  const uint kb256 = k_pad >> 8;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 8ul;

  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const char* p2_nb =
      (__global const char*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul + lane;
  __global const ushort* p3_nb =
      (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint active_kb = (K + 31u) >> 5;
  const uint pair_end = full_kb32 & ~1u;
  const uint kb_step = k_par << 1;
  float acc = 0.0f;

  uint kb = k_slice << 1;
  if (kb < pair_end) {
    uint cur_sb = kb >> 3;
    float d = u16_to_f32(p3_nb[cur_sb * 8u]);
    float dl0_cur = d * (float)p2_nb[kb * 8u];
    float dl1_cur = d * (float)p2_nb[(kb + 1u) * 8u];
    uint8 w_cur = intel_sub_group_block_read8(p1_nb + kb * 32u);
    for (; kb + kb_step < pair_end; kb += kb_step) {
      const uint kb_next = kb + kb_step;
      const uint sb_next = kb_next >> 3;
      if (sb_next != cur_sb) { cur_sb = sb_next; d = u16_to_f32(p3_nb[sb_next * 8u]); }
      const float dl0_next = d * (float)p2_nb[kb_next * 8u];
      const float dl1_next = d * (float)p2_nb[(kb_next + 1u) * 8u];
      const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
      acc = eval_iq4_xs_pair(w_cur, dl0_cur, dl1_cur, x4, kb, acc);
      dl0_cur = dl0_next;
      dl1_cur = dl1_next;
      w_cur = w_next;
    }
    acc = eval_iq4_xs_pair(w_cur, dl0_cur, dl1_cur, x4, kb, acc);
  }
  if (k_slice == 0u && active_kb > pair_end) {
    acc += sg8_range_iq4_xs(W, x, nb_cnt, nb, lane, K, pair_end, active_kb);
  }
  return acc;
}

inline float eval_q4_k_pair(uint8 w, float ds0, float dm0, float ds1, float dm1,
                            __global const float4* x4, uint kb, float acc) {
  const uint k4a = kb << 3;
  float4 xs = (float4)(0.0f);
  float qx = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 0), xb = OPT_LOAD_X4(x4 + k4a, 1); xs += xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 2), xb = OPT_LOAD_X4(x4 + k4a, 3); xs += xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 4), xb = OPT_LOAD_X4(x4 + k4a, 5); xs += xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 6), xb = OPT_LOAD_X4(x4 + k4a, 7); xs += xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
  acc = fma(ds0, qx, fma(-dm0, sum_f4(xs), acc));

  const uint k4b = k4a + 8u;
  xs = (float4)(0.0f);
  qx = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 0), xb = OPT_LOAD_X4(x4 + k4b, 1); xs += xa + xb; qx += dot_nib8_u4(w.s4, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 2), xb = OPT_LOAD_X4(x4 + k4b, 3); xs += xa + xb; qx += dot_nib8_u4(w.s5, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 4), xb = OPT_LOAD_X4(x4 + k4b, 5); xs += xa + xb; qx += dot_nib8_u4(w.s6, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 6), xb = OPT_LOAD_X4(x4 + k4b, 7); xs += xa + xb; qx += dot_nib8_u4(w.s7, xa, xb); }
  return fma(ds1, qx, fma(-dm1, sum_f4(xs), acc));
}

inline float sg8_moe_strided_q4_k(__global const uchar* __restrict__ W,
                                  __global const float* __restrict__ x,
                                  uint nb_cnt, uint nb, uint lane,
                                  uint K, uint k_slice, uint k_par) {
  const uint k_pad = (K + 255u) & ~255u;
  const uint kb32 = k_pad >> 5;
  const uint kb256 = k_pad >> 8;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 16ul;

  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const ushort* p2_row =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul;
  __global const uint* p3_nb =
      (__global const uint*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint active_kb = (K + 31u) >> 5;
  const uint pair_end = full_kb32 & ~1u;
  const uint kb_step = k_par << 1;
  float acc = 0.0f;

  uint kb = k_slice << 1;
  if (kb < pair_end) {
    uint cur_sb = kb >> 3;
    uint dd = p3_nb[cur_sb * 8u];
    float d = u16_to_f32((ushort)(dd & 0xFFFFu));
    float dmin = u16_to_f32((ushort)(dd >> 16));
    ushort2 scm_cur = intel_sub_group_block_read_us2(p2_row + kb * 8u);
    uint8 w_cur = intel_sub_group_block_read8(p1_nb + kb * 32u);
    float ds0_cur = d * (float)(scm_cur.s0 & 0xFFu);
    float dm0_cur = dmin * (float)(scm_cur.s0 >> 8);
    float ds1_cur = d * (float)(scm_cur.s1 & 0xFFu);
    float dm1_cur = dmin * (float)(scm_cur.s1 >> 8);
    for (; kb + kb_step < pair_end; kb += kb_step) {
      const uint kb_next = kb + kb_step;
      const uint sb_next = kb_next >> 3;
      if (sb_next != cur_sb) {
        cur_sb = sb_next;
        dd = p3_nb[sb_next * 8u];
        d = u16_to_f32((ushort)(dd & 0xFFFFu));
        dmin = u16_to_f32((ushort)(dd >> 16));
      }
      const ushort2 scm_next = intel_sub_group_block_read_us2(p2_row + kb_next * 8u);
      const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
      acc = eval_q4_k_pair(w_cur, ds0_cur, dm0_cur, ds1_cur, dm1_cur, x4, kb, acc);
      ds0_cur = d * (float)(scm_next.s0 & 0xFFu);
      dm0_cur = dmin * (float)(scm_next.s0 >> 8);
      ds1_cur = d * (float)(scm_next.s1 & 0xFFu);
      dm1_cur = dmin * (float)(scm_next.s1 >> 8);
      w_cur = w_next;
    }
    acc = eval_q4_k_pair(w_cur, ds0_cur, dm0_cur, ds1_cur, dm1_cur, x4, kb, acc);
  }
  if (k_slice == 0u && active_kb > pair_end) {
    acc += sg8_range_q4_k(W, x, nb_cnt, nb, lane, K, pair_end, active_kb);
  }
  return acc;
}

inline float eval_q5_k_pair(uint8 w, uint2 hi2, float ds0, float dm0, float ds1, float dm1,
                            __global const float4* x4, uint kb, float acc) {
  const uint k4a = kb << 3;
  float4 xs = (float4)(0.0f);
  float qx = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 0), xb = OPT_LOAD_X4(x4 + k4a, 1); xs += xa + xb; qx += dot_q5_8(w.s0, hi2.s0 & 0xFFu, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 2), xb = OPT_LOAD_X4(x4 + k4a, 3); xs += xa + xb; qx += dot_q5_8(w.s1, (hi2.s0 >> 8) & 0xFFu, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 4), xb = OPT_LOAD_X4(x4 + k4a, 5); xs += xa + xb; qx += dot_q5_8(w.s2, (hi2.s0 >> 16) & 0xFFu, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 6), xb = OPT_LOAD_X4(x4 + k4a, 7); xs += xa + xb; qx += dot_q5_8(w.s3, hi2.s0 >> 24, xa, xb); }
  acc = fma(ds0, qx, fma(-dm0, sum_f4(xs), acc));

  const uint k4b = k4a + 8u;
  xs = (float4)(0.0f);
  qx = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 0), xb = OPT_LOAD_X4(x4 + k4b, 1); xs += xa + xb; qx += dot_q5_8(w.s4, hi2.s1 & 0xFFu, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 2), xb = OPT_LOAD_X4(x4 + k4b, 3); xs += xa + xb; qx += dot_q5_8(w.s5, (hi2.s1 >> 8) & 0xFFu, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 4), xb = OPT_LOAD_X4(x4 + k4b, 5); xs += xa + xb; qx += dot_q5_8(w.s6, (hi2.s1 >> 16) & 0xFFu, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 6), xb = OPT_LOAD_X4(x4 + k4b, 7); xs += xa + xb; qx += dot_q5_8(w.s7, hi2.s1 >> 24, xa, xb); }
  return fma(ds1, qx, fma(-dm1, sum_f4(xs), acc));
}

inline float sg8_moe_strided_q5_k(__global const uchar* __restrict__ W,
                                  __global const float* __restrict__ x,
                                  uint nb_cnt, uint nb, uint lane,
                                  uint K, uint k_slice, uint k_par) {
  const uint k_pad = (K + 255u) & ~255u;
  const uint kb32 = k_pad >> 5;
  const uint kb256 = k_pad >> 8;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 32ul;
  const ulong p3_bytes = (ulong)nb_cnt * (ulong)kb32 * 16ul;

  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const uint* p2_nb = (__global const uint*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 8ul;
  __global const ushort* p3_row =
      (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb32) * 8ul;
  __global const uint* p4_nb =
      (__global const uint*)(W + p1_bytes + p2_bytes + p3_bytes) + ((ulong)nb * (ulong)kb256) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint active_kb = (K + 31u) >> 5;
  const uint pair_end = full_kb32 & ~1u;
  const uint kb_step = k_par << 1;
  float acc = 0.0f;

  uint kb = k_slice << 1;
  if (kb < pair_end) {
    uint cur_sb = kb >> 3;
    uint dd = p4_nb[cur_sb * 8u];
    float d = u16_to_f32((ushort)(dd & 0xFFFFu));
    float dmin = u16_to_f32((ushort)(dd >> 16));
    ushort2 scm_cur = intel_sub_group_block_read_us2(p3_row + kb * 8u);
    uint8 w_cur = intel_sub_group_block_read8(p1_nb + kb * 32u);
    uint2 hi_cur = intel_sub_group_block_read2(p2_nb + kb * 8u);
    float ds0_cur = d * (float)(scm_cur.s0 & 0xFFu);
    float dm0_cur = dmin * (float)(scm_cur.s0 >> 8);
    float ds1_cur = d * (float)(scm_cur.s1 & 0xFFu);
    float dm1_cur = dmin * (float)(scm_cur.s1 >> 8);
    for (; kb + kb_step < pair_end; kb += kb_step) {
      const uint kb_next = kb + kb_step;
      const uint sb_next = kb_next >> 3;
      if (sb_next != cur_sb) {
        cur_sb = sb_next;
        dd = p4_nb[sb_next * 8u];
        d = u16_to_f32((ushort)(dd & 0xFFFFu));
        dmin = u16_to_f32((ushort)(dd >> 16));
      }
      const ushort2 scm_next = intel_sub_group_block_read_us2(p3_row + kb_next * 8u);
      const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
      const uint2 hi_next = intel_sub_group_block_read2(p2_nb + kb_next * 8u);
      acc = eval_q5_k_pair(w_cur, hi_cur, ds0_cur, dm0_cur, ds1_cur, dm1_cur, x4, kb, acc);
      ds0_cur = d * (float)(scm_next.s0 & 0xFFu);
      dm0_cur = dmin * (float)(scm_next.s0 >> 8);
      ds1_cur = d * (float)(scm_next.s1 & 0xFFu);
      dm1_cur = dmin * (float)(scm_next.s1 >> 8);
      w_cur = w_next;
      hi_cur = hi_next;
    }
    acc = eval_q5_k_pair(w_cur, hi_cur, ds0_cur, dm0_cur, ds1_cur, dm1_cur, x4, kb, acc);
  }
  if (k_slice == 0u && active_kb > pair_end) {
    acc += sg8_range_q5_k(W, x, nb_cnt, nb, lane, K, pair_end, active_kb);
  }
  return acc;
}

inline float eval_q6_k_pair(uint8 w, uint4 c, float da0, float da1, float db0, float db1,
                            __global const float4* x4, uint kb, float acc) {
  const uint k4a = kb << 3;
  float4 xs0 = (float4)(0.0f); float b0 = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 0), xb = OPT_LOAD_X4(x4 + k4a, 1); xs0 += xa + xb; b0 += dot_q6_8(w.s0, c.s0 & 0xFFFFu, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 2), xb = OPT_LOAD_X4(x4 + k4a, 3); xs0 += xa + xb; b0 += dot_q6_8(w.s1, c.s0 >> 16, xa, xb); }
  float4 xs1 = (float4)(0.0f); float b1 = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 4), xb = OPT_LOAD_X4(x4 + k4a, 5); xs1 += xa + xb; b1 += dot_q6_8(w.s2, c.s1 & 0xFFFFu, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4a, 6), xb = OPT_LOAD_X4(x4 + k4a, 7); xs1 += xa + xb; b1 += dot_q6_8(w.s3, c.s1 >> 16, xa, xb); }
  acc = fma(da0, fma(-32.0f, sum_f4(xs0), b0), fma(da1, fma(-32.0f, sum_f4(xs1), b1), acc));

  const uint k4b = k4a + 8u;
  xs0 = (float4)(0.0f); b0 = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 0), xb = OPT_LOAD_X4(x4 + k4b, 1); xs0 += xa + xb; b0 += dot_q6_8(w.s4, c.s2 & 0xFFFFu, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 2), xb = OPT_LOAD_X4(x4 + k4b, 3); xs0 += xa + xb; b0 += dot_q6_8(w.s5, c.s2 >> 16, xa, xb); }
  xs1 = (float4)(0.0f); b1 = 0.0f;
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 4), xb = OPT_LOAD_X4(x4 + k4b, 5); xs1 += xa + xb; b1 += dot_q6_8(w.s6, c.s3 & 0xFFFFu, xa, xb); }
  { const float4 xa = OPT_LOAD_X4(x4 + k4b, 6), xb = OPT_LOAD_X4(x4 + k4b, 7); xs1 += xa + xb; b1 += dot_q6_8(w.s7, c.s3 >> 16, xa, xb); }
  return fma(db0, fma(-32.0f, sum_f4(xs0), b0), fma(db1, fma(-32.0f, sum_f4(xs1), b1), acc));
}

inline float sg8_moe_strided_q6_k(__global const uchar* __restrict__ W,
                                  __global const float* __restrict__ x,
                                  uint nb_cnt, uint nb, uint lane,
                                  uint K, uint k_slice, uint k_par) {
  const uint k_pad = (K + 255u) & ~255u;
  const uint kb32 = k_pad >> 5;
  const uint kb16 = k_pad >> 4;
  const uint kb256 = k_pad >> 8;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 64ul;
  const ulong p3_bytes = (ulong)nb_cnt * (ulong)kb16 * 8ul;

  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const uint* p2_nb = (__global const uint*)(W + p1_bytes) + ((ulong)nb * (ulong)kb32) * 16ul;
  __global const char* p3_nb =
      (__global const char*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)kb16) * 8ul + lane;
  __global const ushort* p4_nb =
      (__global const ushort*)(W + p1_bytes + p2_bytes + p3_bytes) +
      ((ulong)nb * (ulong)kb256) * 8ul + lane;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  const uint active_kb = (K + 31u) >> 5;
  const uint pair_end = full_kb32 & ~1u;
  const uint kb_step = k_par << 1;
  float acc = 0.0f;

  uint kb = k_slice << 1;
  if (kb < pair_end) {
    uint cur_sb = kb >> 3;
    float d = u16_to_f32(p4_nb[cur_sb * 8u]);
    float da0_cur = d * (float)p3_nb[(kb * 2u) * 8u];
    float da1_cur = d * (float)p3_nb[(kb * 2u + 1u) * 8u];
    float db0_cur = d * (float)p3_nb[(kb * 2u + 2u) * 8u];
    float db1_cur = d * (float)p3_nb[(kb * 2u + 3u) * 8u];
    uint8 w_cur = intel_sub_group_block_read8(p1_nb + kb * 32u);
    uint4 c_cur = intel_sub_group_block_read4(p2_nb + kb * 16u);
    for (; kb + kb_step < pair_end; kb += kb_step) {
      const uint kb_next = kb + kb_step;
      const uint sb_next = kb_next >> 3;
      if (sb_next != cur_sb) { cur_sb = sb_next; d = u16_to_f32(p4_nb[sb_next * 8u]); }
      const float da0_next = d * (float)p3_nb[(kb_next * 2u) * 8u];
      const float da1_next = d * (float)p3_nb[(kb_next * 2u + 1u) * 8u];
      const float db0_next = d * (float)p3_nb[(kb_next * 2u + 2u) * 8u];
      const float db1_next = d * (float)p3_nb[(kb_next * 2u + 3u) * 8u];
      const uint8 w_next = intel_sub_group_block_read8(p1_nb + kb_next * 32u);
      const uint4 c_next = intel_sub_group_block_read4(p2_nb + kb_next * 16u);
      acc = eval_q6_k_pair(w_cur, c_cur, da0_cur, da1_cur, db0_cur, db1_cur, x4, kb, acc);
      da0_cur = da0_next; da1_cur = da1_next; db0_cur = db0_next; db1_cur = db1_next;
      w_cur = w_next; c_cur = c_next;
    }
    acc = eval_q6_k_pair(w_cur, c_cur, da0_cur, da1_cur, db0_cur, db1_cur, x4, kb, acc);
  }
  if (k_slice == 0u && active_kb > pair_end) {
    acc += sg8_range_q6_k(W, x, nb_cnt, nb, lane, K, pair_end, active_kb);
  }
  return acc;
}

inline float sg8_moe_strided_fp16(__global const uchar* __restrict__ W,
                                  __global const float* __restrict__ x,
                                  uint nb, uint K, uint k_slice, uint k_par) {
  const uint kb16 = ((K + 15u) & ~15u) >> 4;
  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb16) * 64ul;
  __global const float4* x4 = (__global const float4*)x;
  const uint full_kb16 = K >> 4;
  const uint active_kb16 = (K + 15u) >> 4;
  float acc = 0.0f;

  #pragma unroll 2
  for (uint kb = k_slice; kb < full_kb16; kb += k_par) {
    const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 64u);
    const uint k4 = kb << 2;
    const float4 f0 = (float4)(convert_float2(as_half2(w.s0)), convert_float2(as_half2(w.s1)));
    const float4 f1 = (float4)(convert_float2(as_half2(w.s2)), convert_float2(as_half2(w.s3)));
    const float4 f2 = (float4)(convert_float2(as_half2(w.s4)), convert_float2(as_half2(w.s5)));
    const float4 f3 = (float4)(convert_float2(as_half2(w.s6)), convert_float2(as_half2(w.s7)));
    acc += dot(f0, OPT_LOAD_X4(x4 + k4, 0)) + dot(f1, OPT_LOAD_X4(x4 + k4, 1)) +
           dot(f2, OPT_LOAD_X4(x4 + k4, 2)) + dot(f3, OPT_LOAD_X4(x4 + k4, 3));
  }
  if (k_slice == 0u && active_kb16 > full_kb16) {
    acc += sg8_range_fp16(W, x, nb, K, full_kb16, active_kb16);
  }
  return acc;
}

inline float sg8_moe_strided_any(__global const uchar* __restrict__ W,
                                 __global const float* __restrict__ x,
                                 uint dtype, uint nb_cnt, uint nb, uint lane,
                                 uint K, uint gs_shift, uint has_zp,
                                 uint k_slice, uint k_par) {
  if (dtype == 2u) return sg8_moe_strided_w8(W, x, nb_cnt, nb, lane, K, gs_shift, k_slice, k_par);
  if (dtype == 4u) return sg8_moe_strided_w4(W, x, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par);
  if (dtype == 5u) return sg8_moe_strided_iq4_xs(W, x, nb_cnt, nb, lane, K, k_slice, k_par);
  if (dtype == 6u) return sg8_moe_strided_q4_k(W, x, nb_cnt, nb, lane, K, k_slice, k_par);
  if (dtype == 7u) return sg8_moe_strided_q5_k(W, x, nb_cnt, nb, lane, K, k_slice, k_par);
  if (dtype == 8u) return sg8_moe_strided_q6_k(W, x, nb_cnt, nb, lane, K, k_slice, k_par);
  if (dtype == 1u) return sg8_moe_strided_fp16(W, x, nb, K, k_slice, k_par);
  return 0.0f;
}

// ============================================================================
// 5b. Fused MoE Stage 1: TLB-Coalesced High-k_par SG=8 Gate+Up+SiLU
//     Sequential W_gate -> W_up per WG halves live 4 KiB pages & GRF pressure
//     while keeping x[D] 100% L1-resident; 16/32 SGs/WG give 100% EU occupancy.
// ============================================================================

#define DEFINE_SG8_MOE_GATE_UP(NAME, DTYPE_CONST, IS_FP16)                                      \
__attribute__((intel_reqd_sub_group_size(8)))                                                   \
__kernel void NAME(__global const uchar* __restrict__ W_gate_base,                              \
                   __global const uchar* __restrict__ W_up_base,                                \
                   __global const uint* __restrict__ expert_ids,                                \
                   __global const float* __restrict__ x,                                        \
                   __global float* __restrict__ h_out,                                          \
                   ulong gate_stride_bytes,                                                     \
                   ulong up_stride_bytes,                                                       \
                   uint inter, uint h_stride, uint D, uint gs_shift, uint has_zp,               \
                   uint k_par) {                                                                \
  __local float2 red[32 * 8];                                                                   \
  const uint sg_id = get_sub_group_id();                                                        \
  const uint lane = get_sub_group_local_id();                                                   \
  const uint total_sgs = get_local_size(0) >> 3;                                                \
  const uint nb_per_wg = total_sgs / k_par;                                                     \
  const uint local_nb = sg_id / k_par;                                                          \
  const uint k_slice = sg_id - local_nb * k_par;                                                \
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                       \
  const uint nb_cnt = (inter + 7u) >> 3;                                                        \
  const uint slot = get_group_id(1);                                                            \
  float g_acc = 0.0f;                                                                           \
  float u_acc = 0.0f;                                                                           \
  if (nb < nb_cnt) {                                                                            \
    const uint raw_eid = OPT_LOAD_U32(expert_ids + slot);                                       \
    if (raw_eid != 0xFFFFFFFFu) {                                                               \
      const ulong eid = (ulong)raw_eid;                                                         \
      __global const uchar* Wg = W_gate_base + eid * gate_stride_bytes;                         \
      __global const uchar* Wu = W_up_base + eid * up_stride_bytes;                             \
      g_acc = sg8_moe_strided_any(Wg, x, DTYPE_CONST, nb_cnt, nb, lane, D, gs_shift, has_zp,    \
                                  k_slice, k_par);                                              \
      u_acc = sg8_moe_strided_any(Wu, x, DTYPE_CONST, nb_cnt, nb, lane, D, gs_shift, has_zp,    \
                                  k_slice, k_par);                                              \
    }                                                                                           \
  }                                                                                             \
  if (k_par == 1u) {                                                                            \
    if (nb < nb_cnt) {                                                                          \
      const uint n = nb * 8u + lane;                                                            \
      if (n < inter) {                                                                          \
        h_out[(ulong)slot * (ulong)h_stride + (ulong)n] = opt_silu(g_acc) * u_acc;              \
      }                                                                                         \
    }                                                                                           \
  } else {                                                                                      \
    red[sg_id * 8u + lane] = (float2)(g_acc, u_acc);                                            \
    barrier(CLK_LOCAL_MEM_FENCE);                                                               \
    if (nb < nb_cnt && k_slice == 0u) {                                                         \
      const uint base = local_nb * k_par;                                                       \
      float2 s = red[base * 8u + lane];                                                         \
      for (uint k = 1u; k < k_par; ++k) s += red[(base + k) * 8u + lane];                       \
      const uint n = nb * 8u + lane;                                                            \
      if (n < inter) {                                                                          \
        h_out[(ulong)slot * (ulong)h_stride + (ulong)n] = opt_silu(s.x) * s.y;                  \
      }                                                                                         \
    }                                                                                           \
    barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  }                                                                                             \
}

DEFINE_SG8_MOE_GATE_UP(moe_gate_up_fp16_xe,   1u, 1)
DEFINE_SG8_MOE_GATE_UP(moe_gate_up_w8_xe,     2u, 0)
DEFINE_SG8_MOE_GATE_UP(moe_gate_up_w4_xe,     4u, 0)
DEFINE_SG8_MOE_GATE_UP(moe_gate_up_iq4_xs_xe, 5u, 0)
DEFINE_SG8_MOE_GATE_UP(moe_gate_up_q4_k_xe,   6u, 0)
DEFINE_SG8_MOE_GATE_UP(moe_gate_up_q5_k_xe,   7u, 0)
DEFINE_SG8_MOE_GATE_UP(moe_gate_up_q6_k_xe,   8u, 0)

// ============================================================================
// 6. Fused MoE Stage 2: SINGLE-LAUNCH (k_par, e_par)-Parallel SG=8 Down!
//    Pairs k_par SGs on consecutive 256B blocks (same 4 KiB page & 64B Plane-2
//    cacheline) across e_par active experts with software-pipelined 2x 256B
//    block loads, ZERO inter-expert barriers, and ONE final SLM reduction!
// ============================================================================

#define DEFINE_SG8_MOE_DOWN(NAME, DTYPE_CONST, IS_FP16)                                         \
__attribute__((intel_reqd_sub_group_size(8)))                                                   \
__kernel void NAME(__global const uchar* __restrict__ W_down_base,                              \
                   __global const uint* __restrict__ expert_ids,                                \
                   __global const float* __restrict__ expert_weights,                           \
                   __global const float* __restrict__ h_in,                                     \
                   __global float* __restrict__ y_out,                                          \
                   ulong down_stride_bytes,                                                     \
                   uint D, uint inter, uint h_stride, uint top_k, uint gs_shift, uint has_zp,   \
                   uint k_par, uint e_par) {                                                    \
  __local float red[32 * 8];                                                                    \
  const uint sg_id = get_sub_group_id();                                                        \
  const uint lane = get_sub_group_local_id();                                                   \
  const uint total_sgs = get_local_size(0) >> 3;                                                \
  const uint sgs_per_nb = k_par * e_par;                                                        \
  const uint nb_per_wg = total_sgs / sgs_per_nb;                                                \
  const uint local_nb = sg_id / sgs_per_nb;                                                     \
  const uint rem = sg_id - local_nb * sgs_per_nb;                                               \
  const uint e_slice = rem / k_par;                                                             \
  const uint k_slice = rem - e_slice * k_par;                                                   \
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;                                       \
  const uint nb_cnt = (D + 7u) >> 3;                                                            \
  float acc = 0.0f;                                                                             \
  if (nb < nb_cnt) {                                                                            \
    for (uint slot = e_slice; slot < top_k; slot += e_par) {                                    \
      const uint raw_eid = OPT_LOAD_U32(expert_ids + slot);                                     \
      if (raw_eid == 0xFFFFFFFFu) continue;                                                     \
      __global const uchar* Wd = W_down_base + (ulong)raw_eid * down_stride_bytes;              \
      __global const float* h_slot = h_in + (ulong)slot * (ulong)h_stride;                      \
      const float e_acc = sg8_moe_strided_any(Wd, h_slot, DTYPE_CONST, nb_cnt, nb, lane,        \
                                              inter, gs_shift, has_zp, k_slice, k_par);         \
      acc = fma(OPT_LOAD_F32(expert_weights + slot), e_acc, acc);                               \
    }                                                                                           \
  }                                                                                             \
  if (sgs_per_nb == 1u) {                                                                       \
    if (nb < nb_cnt) {                                                                          \
      const uint n = nb * 8u + lane;                                                            \
      if (n < D) y_out[n] = acc;                                                                \
    }                                                                                           \
  } else {                                                                                      \
    red[sg_id * 8u + lane] = acc;                                                               \
    barrier(CLK_LOCAL_MEM_FENCE);                                                               \
    if (nb < nb_cnt && rem == 0u) {                                                             \
      const uint base = local_nb * sgs_per_nb;                                                  \
      float sum = red[base * 8u + lane];                                                        \
      for (uint s = 1u; s < sgs_per_nb; ++s) sum += red[(base + s) * 8u + lane];                \
      const uint n = nb * 8u + lane;                                                            \
      if (n < D) y_out[n] = sum;                                                                \
    }                                                                                           \
    barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  }                                                                                             \
}

DEFINE_SG8_MOE_DOWN(moe_down_fp16_xe,   1u, 1)
DEFINE_SG8_MOE_DOWN(moe_down_w8_xe,     2u, 0)
DEFINE_SG8_MOE_DOWN(moe_down_w4_xe,     4u, 0)
DEFINE_SG8_MOE_DOWN(moe_down_iq4_xs_xe, 5u, 0)
DEFINE_SG8_MOE_DOWN(moe_down_q4_k_xe,   6u, 0)
DEFINE_SG8_MOE_DOWN(moe_down_q5_k_xe,   7u, 0)
DEFINE_SG8_MOE_DOWN(moe_down_q6_k_xe,   8u, 0)


// BEGIN_T48_GEMV_V14
// ============================================================================
// Ticket 48: Dense W4_XE V2 (block_read8 + FP16 dot + precomputed x_sum),
// Opt-In dp4a Q8_1-Activation W4_XE GEMV, and Certified Bit-Exact Progressive
// HI4/LO4 Split-Bitplane LM Head Kernels
// ============================================================================

#ifdef __OPENCL_C_VERSION__
inline float dot_h4_f32(half4 a, float4 b) {
  return dot(convert_float4(a), b);
}

inline int dp4a_ss_i32(uint a, uint b, int acc) {
#if defined(__opencl_c_integer_dot_product_input_4x8bit_packed)
  return dot_acc_sat_4x8packed_ss_int(a, b, acc);
#else
  const char4 sa = as_char4(a);
  const char4 sb = as_char4(b);
  return acc + (((int)sa.x * (int)sb.x + (int)sa.y * (int)sb.y) +
                ((int)sa.z * (int)sb.z + (int)sa.w * (int)sb.w));
#endif
}

inline uint sub_u4_to_s8_packed(uint nib4_u8) {
  return as_uint(as_char4(nib4_u8) - (char4)(8));
}
#else
inline uint sub_u4_to_s8_packed(uint nib4_u8) noexcept {
  uint out = 0u;
  for (uint i = 0u; i < 4u; ++i) {
    const int8_t v = static_cast<int8_t>(static_cast<int>((nib4_u8 >> (i * 8u)) & 0xFFu) - 8);
    out |= (static_cast<uint>(static_cast<uint8_t>(v)) << (i * 8u));
  }
  return out;
}
#endif

// Pack 4-bit nibbles in exact FP16 half4 registers while accumulating dot products in FP32
// so large activations (|x| >= 1092) can never overflow FP16 range (65504).
inline float dot_nib8_u4_f16(uint wu, float4 xa, float4 xb) {
  const half4 q_even = convert_half4(as_uchar4(wu & 0x0F0F0F0Fu));
  const half4 q_odd  = convert_half4(as_uchar4((wu >> 4) & 0x0F0F0F0Fu));
  const float4 x_even = (float4)(xa.x, xa.z, xb.x, xb.z);
  const float4 x_odd  = (float4)(xa.y, xa.w, xb.y, xb.w);
  return dot_h4_f32(q_even, x_even) + dot_h4_f32(q_odd, x_odd);
}

// 1. Precompute per-32-element activation block sums x_sum_g32[ceil(K/32)]
__kernel void precompute_x_sum_g32_kernel(__global const float* __restrict__ x,
                                          __global float* __restrict__ x_sum_g32,
                                          uint K) {
  const uint kb = get_global_id(0);
  const uint kb_cnt = (K + 31u) >> 5;
  if (kb >= kb_cnt) return;
  const uint k0 = kb << 5;
  if (k0 + 32u <= K) {
    __global const float4* x4 = (__global const float4*)x;
    const uint k4 = kb << 3;
    float4 acc = OPT_LOAD_X4(x4 + k4, 0) + OPT_LOAD_X4(x4 + k4, 1);
    acc = acc + OPT_LOAD_X4(x4 + k4, 2) + OPT_LOAD_X4(x4 + k4, 3);
    acc = acc + OPT_LOAD_X4(x4 + k4, 4) + OPT_LOAD_X4(x4 + k4, 5);
    acc = acc + OPT_LOAD_X4(x4 + k4, 6) + OPT_LOAD_X4(x4 + k4, 7);
    x_sum_g32[kb] = sum_f4(acc);
  } else {
    float s = 0.0f;
    for (uint k = k0; k < K; ++k) {
      s += OPT_LOAD_F32(x + k);
    }
    x_sum_g32[kb] = s;
  }
}

// 2. Dense W4_XE V2 GEMV: 256B block_read8 + block_read_us2 + FP16 dot + precomputed x_sum
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_sg8_w4_xe_v2(__global const uchar* __restrict__ W,
                                __global const float* __restrict__ x,
                                __global const float* __restrict__ x_sum_g32,
                                __global float* __restrict__ y,
                                uint N,
                                uint K,
                                uint gs_shift,
                                uint has_zp,
                                float alpha,
                                float beta) {
  const uint nb = get_global_id(0) >> 3;
  const uint lane = get_sub_group_local_id();
  const uint nb_cnt = (N + 7u) >> 3;
  if (nb >= nb_cnt) return;
  const uint n = nb * 8u + lane;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
  __global const ushort* p3_nb =
      (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  float acc = 0.0f;

  if (!has_zp && gs_shift == 0u) {
    const uint pair_end = full_kb32 & ~1u;
    for (uint kb = 0u; kb < pair_end; kb += 2u) {
      const ushort2 sc2 = intel_sub_group_block_read_us2(p2_nb + kb * 8u);
      const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
      {
        const uint k4 = kb << 3;
        float qx = 0.0f;
        float xs = (x_sum_g32 != 0) ? OPT_LOAD_F32(x_sum_g32 + kb) : 0.0f;
        float4 xsum4 = (float4)(0.0f);
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
        if (x_sum_g32 == 0) xs = sum_f4(xsum4);
        acc = fma(u16_to_f32(sc2.s0), fma(-8.0f, xs, qx), acc);
      }
      {
        const uint k4 = (kb + 1u) << 3;
        float qx = 0.0f;
        float xs = (x_sum_g32 != 0) ? OPT_LOAD_F32(x_sum_g32 + kb + 1u) : 0.0f;
        float4 xsum4 = (float4)(0.0f);
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s4, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s5, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s6, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s7, xa, xb); }
        if (x_sum_g32 == 0) xs = sum_f4(xsum4);
        acc = fma(u16_to_f32(sc2.s1), fma(-8.0f, xs, qx), acc);
      }
    }
    for (uint kb = pair_end; kb < full_kb32; ++kb) {
      const float sc = u16_to_f32(p2_nb[kb * 8u + lane]);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint k4 = kb << 3;
      float qx = 0.0f;
      float xs = (x_sum_g32 != 0) ? OPT_LOAD_F32(x_sum_g32 + kb) : 0.0f;
      float4 xsum4 = (float4)(0.0f);
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
      if (x_sum_g32 == 0) xs = sum_f4(xsum4);
      acc = fma(sc, fma(-8.0f, xs, qx), acc);
    }
  } else if (!has_zp) {
    const uint pair_end = full_kb32 & ~1u;
    for (uint kb = 0u; kb < pair_end; kb += 2u) {
      const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
      const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
      {
        const uint k4 = kb << 3;
        float qx = 0.0f;
        float xs = (x_sum_g32 != 0) ? OPT_LOAD_F32(x_sum_g32 + kb) : 0.0f;
        float4 xsum4 = (float4)(0.0f);
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
        if (x_sum_g32 == 0) xs = sum_f4(xsum4);
        acc = fma(sc, fma(-8.0f, xs, qx), acc);
      }
      {
        const uint k4 = (kb + 1u) << 3;
        float qx = 0.0f;
        float xs = (x_sum_g32 != 0) ? OPT_LOAD_F32(x_sum_g32 + kb + 1u) : 0.0f;
        float4 xsum4 = (float4)(0.0f);
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s4, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s5, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s6, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s7, xa, xb); }
        if (x_sum_g32 == 0) xs = sum_f4(xsum4);
        acc = fma(sc, fma(-8.0f, xs, qx), acc);
      }
    }
    for (uint kb = pair_end; kb < full_kb32; ++kb) {
      const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint k4 = kb << 3;
      float qx = 0.0f;
      float xs = (x_sum_g32 != 0) ? OPT_LOAD_F32(x_sum_g32 + kb) : 0.0f;
      float4 xsum4 = (float4)(0.0f);
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
      if (x_sum_g32 == 0) xs = sum_f4(xsum4);
      acc = fma(sc, fma(-8.0f, xs, qx), acc);
    }
  } else {
    for (uint kb = 0u; kb < full_kb32; ++kb) {
      const uint kg8 = (kb >> gs_shift) * 8u + lane;
      const ushort sw = p2_nb[kg8];
      const float sc = (has_zp == 2u) ? decode_w4_sw_scale(sw) : u16_to_f32(sw);
      const float zp = (has_zp == 2u) ? (sc * decode_w4_sw_zero(sw))
                                      : (has_zp ? u16_to_f32(p3_nb[kg8]) : 0.0f);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint k4 = kb << 3;
      float qx = 0.0f;
      float xs = (x_sum_g32 != 0) ? OPT_LOAD_F32(x_sum_g32 + kb) : 0.0f;
      float4 xsum4 = (float4)(0.0f);
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); if (x_sum_g32 == 0) xsum4 = xsum4 + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
      if (x_sum_g32 == 0) xs = sum_f4(xsum4);
      if (has_zp) {
        acc = fma(sc, qx, fma(-zp, xs, acc));
      } else {
        acc = fma(sc, fma(-8.0f, xs, qx), acc);
      }
    }
  }

  if ((K & 31u) != 0u) {
    const uint kb = full_kb32;
    const uint kg8 = (kb >> gs_shift) * 8u + lane;
    const ushort sw = p2_nb[kg8];
    const float sc = (has_zp == 2u) ? decode_w4_sw_scale(sw) : u16_to_f32(sw);
    const float zp = (has_zp == 2u) ? (sc * decode_w4_sw_zero(sw))
                                    : (has_zp ? u16_to_f32(p3_nb[kg8]) : 0.0f);
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
    const uint wa[4] = {w.s0, w.s1, w.s2, w.s3};
    float qx = 0.0f;
    float sx = 0.0f;
    for (uint u = 0u; u < 4u; ++u) {
      const uint k0 = kb * 32u + u * 8u;
      const uint wu = wa[u];
      for (uint nib = 0u; nib < 8u; ++nib) {
        if (k0 + nib < K) {
          const float xv = OPT_LOAD_F32(x + k0 + nib);
          qx = fma((float)((wu >> (nib * 4u)) & 0xFu), xv, qx);
          sx += xv;
        }
      }
    }
    acc = has_zp ? fma(sc, qx, fma(-zp, sx, acc)) : fma(sc, fma(-8.0f, sx, qx), acc);
  }

  if (n < N) {
    opt_write_y(y, n, acc, alpha, beta);
  }
}

// 3. Opt-In Q8_1 Activation Quantizer (SG=16 cooperative, zero private stack array, isfinite guard!)
//    1 SG16 handles 1 32-element block (2 elements per lane: even + odd), packing 4 lanes -> uint.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void quantize_x_q8_1_g32_kernel(__global const float* __restrict__ x,
                                         __global uint* __restrict__ x_q8_words,
                                         __global float* __restrict__ x_q8_scale,
                                         uint K) {
  const uint kb = get_global_id(0) >> 4;
  const uint lane = get_sub_group_local_id();  // 0..15
  const uint kb_cnt = (K + 31u) >> 5;
  if (kb >= kb_cnt) return;

  const uint k_e = (kb << 5) + (lane << 1);
  float ve = (k_e < K) ? OPT_LOAD_F32(x + k_e) : 0.0f;
  float vo = (k_e + 1u < K) ? OPT_LOAD_F32(x + k_e + 1u) : 0.0f;
  ve = isfinite(ve) ? ve : 0.0f;
  vo = isfinite(vo) ? vo : 0.0f;

  const float amax = sub_group_reduce_max(fmax(fabs(ve), fabs(vo)));
  const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
  const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) {
    x_q8_scale[kb] = scale;
  }

  const float fe = ve * inv_s;
  const float fo = vo * inv_s;
  int ie = (int)((fe >= 0.0f) ? (fe + 0.5f) : (fe - 0.5f));
  int io = (int)((fo >= 0.0f) ? (fo + 0.5f) : (fo - 0.5f));
  ie = (ie > 127) ? 127 : ((ie < -127) ? -127 : ie);
  io = (io > 127) ? 127 : ((io < -127) ? -127 : io);

  const uint be0 = (uint)(uchar)(char)ie;
  const uint bo0 = (uint)(uchar)(char)io;
  const uint be1 = intel_sub_group_shuffle_down(be0, be0, 1u);
  const uint be2 = intel_sub_group_shuffle_down(be0, be0, 2u);
  const uint be3 = intel_sub_group_shuffle_down(be0, be0, 3u);
  const uint bo1 = intel_sub_group_shuffle_down(bo0, bo0, 1u);
  const uint bo2 = intel_sub_group_shuffle_down(bo0, bo0, 2u);
  const uint bo3 = intel_sub_group_shuffle_down(bo0, bo0, 3u);

  if ((lane & 3u) == 0u) {
    const uint u = lane >> 2;
    x_q8_words[kb * 8u + u * 2u + 0u] = be0 | (be1 << 8) | (be2 << 16) | (be3 << 24);
    x_q8_words[kb * 8u + u * 2u + 1u] = bo0 | (bo1 << 8) | (bo2 << 16) | (bo3 << 24);
  }
}

// 3b. Intra-WG k_par Dense W4_XE V2 GEMV (256B block_read8 + block_read_us2 + overflow-safe FP16 dot)
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_sg8_kpar_w4_xe_v2(__global const uchar* __restrict__ W,
                                     __global const float* __restrict__ x,
                                     __global float* __restrict__ y,
                                     uint N,
                                     uint K,
                                     uint gs_shift,
                                     uint has_zp,
                                     uint k_par,
                                     float alpha,
                                     float beta) {
  __local float red[32 * 8];  // 1.0 KiB SLM
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;

  float acc = 0.0f;
  if (nb < nb_cnt) {
    const uint gs = 32u << gs_shift;
    const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
    const uint kb32 = k_pad >> 5;
    const uint num_kg = kb32 >> gs_shift;
    const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
    const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

    __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
    __global const ushort* p2_nb =
        (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
    __global const ushort* p3_nb =
        (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
    __global const float4* x4 = (__global const float4*)x;
    const uint full_kb32 = K >> 5;

    if (!has_zp && gs_shift == 0u) {
      const uint pair_end = full_kb32 & ~1u;
      const uint step = k_par << 1;
      for (uint kb = k_slice << 1; kb < pair_end; kb += step) {
        const ushort2 sc2 = intel_sub_group_block_read_us2(p2_nb + kb * 8u);
        const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
        {
          const uint k4 = kb << 3;
          float4 xs = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
          acc = fma(u16_to_f32(sc2.s0), fma(-8.0f, sum_f4(xs), qx), acc);
        }
        {
          const uint k4 = (kb + 1u) << 3;
          float4 xs = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s4, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s5, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s6, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s7, xa, xb); }
          acc = fma(u16_to_f32(sc2.s1), fma(-8.0f, sum_f4(xs), qx), acc);
        }
      }
      if (k_slice == 0u) {
        for (uint kb = pair_end; kb < full_kb32; ++kb) {
          const float sc = u16_to_f32(p2_nb[kb * 8u + lane]);
          const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
          const uint k4 = kb << 3;
          float4 xs = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
          acc = fma(sc, fma(-8.0f, sum_f4(xs), qx), acc);
        }
      }
    } else if (!has_zp) {
      const uint pair_end = full_kb32 & ~1u;
      const uint step = k_par << 1;
      for (uint kb = k_slice << 1; kb < pair_end; kb += step) {
        const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
        const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
        {
          const uint k4 = kb << 3;
          float4 xs = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
          acc = fma(sc, fma(-8.0f, sum_f4(xs), qx), acc);
        }
        {
          const uint k4 = (kb + 1u) << 3;
          float4 xs = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s4, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s5, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s6, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s7, xa, xb); }
          acc = fma(sc, fma(-8.0f, sum_f4(xs), qx), acc);
        }
      }
      if (k_slice == 0u) {
        for (uint kb = pair_end; kb < full_kb32; ++kb) {
          const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
          const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
          const uint k4 = kb << 3;
          float4 xs = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
          acc = fma(sc, fma(-8.0f, sum_f4(xs), qx), acc);
        }
      }
    } else {
      for (uint kb = k_slice; kb < full_kb32; kb += k_par) {
        const uint kg8 = (kb >> gs_shift) * 8u + lane;
        const ushort sw = p2_nb[kg8];
        const float sc = (has_zp == 2u) ? decode_w4_sw_scale(sw) : u16_to_f32(sw);
        const float zp = (has_zp == 2u) ? (sc * decode_w4_sw_zero(sw))
                                        : (has_zp ? u16_to_f32(p3_nb[kg8]) : 0.0f);
        const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
        const uint k4 = kb << 3;
        float4 xs = (float4)(0.0f);
        float qx = 0.0f;
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
        acc = has_zp ? fma(sc, qx, fma(-zp, sum_f4(xs), acc))
                     : fma(sc, fma(-8.0f, sum_f4(xs), qx), acc);
      }
    }
    if (k_slice == 0u && (K & 31u) != 0u) {
      const uint kb = full_kb32;
      const uint kg8 = (kb >> gs_shift) * 8u + lane;
      float sc = 0.0f, zp = 0.0f;
      decode_w4_scale_and_zp(p2_nb[kg8], p3_nb, (ulong)kg8, has_zp, &sc, &zp);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint wa[4] = {w.s0, w.s1, w.s2, w.s3};
      float qx = 0.0f, sx = 0.0f;
      for (uint u = 0u; u < 4u; ++u) {
        const uint k0 = kb * 32u + u * 8u;
        const uint wu = wa[u];
        for (uint nib = 0u; nib < 8u; ++nib) {
          if (k0 + nib < K) {
            const float xv = OPT_LOAD_F32(x + k0 + nib);
            qx = fma((float)((wu >> (nib * 4u)) & 0xFu), xv, qx);
            sx += xv;
          }
        }
      }
      acc = has_zp ? fma(sc, qx, fma(-zp, sx, acc)) : fma(sc, fma(-8.0f, sx, qx), acc);
    }
  }

  red[sg_id * 8u + lane] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (nb < nb_cnt && k_slice == 0u && n < N) {
    float tot = red[local_nb * k_par * 8u + lane];
    for (uint k = 1u; k < k_par; ++k) {
      tot += red[(local_nb * k_par + k) * 8u + lane];
    }
    opt_write_y(y, n, tot, alpha, beta);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// 3c. rb4 Tall W4_XE V2 GEMV (4 row-blocks share loaded x & x_sum, 256B block_read8!)
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_sg8_w4_xe_rb4_v2(__global const uchar* __restrict__ W,
                                    __global const float* __restrict__ x,
                                    __global float* __restrict__ y,
                                    uint N,
                                    uint K,
                                    uint gs_shift,
                                    uint has_zp,
                                    float alpha,
                                    float beta) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb0 = (get_global_id(0) >> 3) * 4u;
  const uint lane = get_sub_group_local_id();
  if (nb0 >= nb_cnt) return;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const uint nb1 = (nb0 + 1u < nb_cnt) ? (nb0 + 1u) : nb0;
  const uint nb2 = (nb0 + 2u < nb_cnt) ? (nb0 + 2u) : nb0;
  const uint nb3 = (nb0 + 3u < nb_cnt) ? (nb0 + 3u) : nb0;

  __global const uint* p1_0 = (__global const uint*)W + ((ulong)nb0 * (ulong)kb32) * 32ul;
  __global const uint* p1_1 = (__global const uint*)W + ((ulong)nb1 * (ulong)kb32) * 32ul;
  __global const uint* p1_2 = (__global const uint*)W + ((ulong)nb2 * (ulong)kb32) * 32ul;
  __global const uint* p1_3 = (__global const uint*)W + ((ulong)nb3 * (ulong)kb32) * 32ul;
  __global const ushort* p2_0 = (__global const ushort*)(W + p1_bytes) + ((ulong)nb0 * (ulong)num_kg) * 8ul;
  __global const ushort* p2_1 = (__global const ushort*)(W + p1_bytes) + ((ulong)nb1 * (ulong)num_kg) * 8ul;
  __global const ushort* p2_2 = (__global const ushort*)(W + p1_bytes) + ((ulong)nb2 * (ulong)num_kg) * 8ul;
  __global const ushort* p2_3 = (__global const ushort*)(W + p1_bytes) + ((ulong)nb3 * (ulong)num_kg) * 8ul;
  __global const float4* x4 = (__global const float4*)x;
  const uint full_kb32 = K >> 5;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if (!has_zp && gs_shift == 0u) {
    const uint pair_end = full_kb32 & ~1u;
    for (uint kb = 0u; kb < pair_end; kb += 2u) {
      const ushort2 sc0 = intel_sub_group_block_read_us2(p2_0 + kb * 8u);
      const ushort2 sc1 = intel_sub_group_block_read_us2(p2_1 + kb * 8u);
      const ushort2 sc2 = intel_sub_group_block_read_us2(p2_2 + kb * 8u);
      const ushort2 sc3 = intel_sub_group_block_read_us2(p2_3 + kb * 8u);
      const uint8 w0 = intel_sub_group_block_read8(p1_0 + kb * 32u);
      const uint8 w1 = intel_sub_group_block_read8(p1_1 + kb * 32u);
      const uint8 w2 = intel_sub_group_block_read8(p1_2 + kb * 32u);
      const uint8 w3 = intel_sub_group_block_read8(p1_3 + kb * 32u);
      {
        const uint k4 = kb << 3;
        float4 xs = (float4)(0.0f);
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s0, xa, xb); q1 += dot_nib8_u4_f16(w1.s0, xa, xb); q2 += dot_nib8_u4_f16(w2.s0, xa, xb); q3 += dot_nib8_u4_f16(w3.s0, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s1, xa, xb); q1 += dot_nib8_u4_f16(w1.s1, xa, xb); q2 += dot_nib8_u4_f16(w2.s1, xa, xb); q3 += dot_nib8_u4_f16(w3.s1, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s2, xa, xb); q1 += dot_nib8_u4_f16(w1.s2, xa, xb); q2 += dot_nib8_u4_f16(w2.s2, xa, xb); q3 += dot_nib8_u4_f16(w3.s2, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s3, xa, xb); q1 += dot_nib8_u4_f16(w1.s3, xa, xb); q2 += dot_nib8_u4_f16(w2.s3, xa, xb); q3 += dot_nib8_u4_f16(w3.s3, xa, xb); }
        const float xsum = sum_f4(xs);
        a0 = fma(u16_to_f32(sc0.s0), fma(-8.0f, xsum, q0), a0);
        a1 = fma(u16_to_f32(sc1.s0), fma(-8.0f, xsum, q1), a1);
        a2 = fma(u16_to_f32(sc2.s0), fma(-8.0f, xsum, q2), a2);
        a3 = fma(u16_to_f32(sc3.s0), fma(-8.0f, xsum, q3), a3);
      }
      {
        const uint k4 = (kb + 1u) << 3;
        float4 xs = (float4)(0.0f);
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s4, xa, xb); q1 += dot_nib8_u4_f16(w1.s4, xa, xb); q2 += dot_nib8_u4_f16(w2.s4, xa, xb); q3 += dot_nib8_u4_f16(w3.s4, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s5, xa, xb); q1 += dot_nib8_u4_f16(w1.s5, xa, xb); q2 += dot_nib8_u4_f16(w2.s5, xa, xb); q3 += dot_nib8_u4_f16(w3.s5, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s6, xa, xb); q1 += dot_nib8_u4_f16(w1.s6, xa, xb); q2 += dot_nib8_u4_f16(w2.s6, xa, xb); q3 += dot_nib8_u4_f16(w3.s6, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s7, xa, xb); q1 += dot_nib8_u4_f16(w1.s7, xa, xb); q2 += dot_nib8_u4_f16(w2.s7, xa, xb); q3 += dot_nib8_u4_f16(w3.s7, xa, xb); }
        const float xsum = sum_f4(xs);
        a0 = fma(u16_to_f32(sc0.s1), fma(-8.0f, xsum, q0), a0);
        a1 = fma(u16_to_f32(sc1.s1), fma(-8.0f, xsum, q1), a1);
        a2 = fma(u16_to_f32(sc2.s1), fma(-8.0f, xsum, q2), a2);
        a3 = fma(u16_to_f32(sc3.s1), fma(-8.0f, xsum, q3), a3);
      }
    }
  } else if (!has_zp) {
    const uint pair_end = full_kb32 & ~1u;
    for (uint kb = 0u; kb < pair_end; kb += 2u) {
      const uint kg8 = (kb >> gs_shift) * 8u + lane;
      const float s0 = u16_to_f32(p2_0[kg8]);
      const float s1 = u16_to_f32(p2_1[kg8]);
      const float s2 = u16_to_f32(p2_2[kg8]);
      const float s3 = u16_to_f32(p2_3[kg8]);
      const uint8 w0 = intel_sub_group_block_read8(p1_0 + kb * 32u);
      const uint8 w1 = intel_sub_group_block_read8(p1_1 + kb * 32u);
      const uint8 w2 = intel_sub_group_block_read8(p1_2 + kb * 32u);
      const uint8 w3 = intel_sub_group_block_read8(p1_3 + kb * 32u);
      {
        const uint k4 = kb << 3;
        float4 xs = (float4)(0.0f);
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s0, xa, xb); q1 += dot_nib8_u4_f16(w1.s0, xa, xb); q2 += dot_nib8_u4_f16(w2.s0, xa, xb); q3 += dot_nib8_u4_f16(w3.s0, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s1, xa, xb); q1 += dot_nib8_u4_f16(w1.s1, xa, xb); q2 += dot_nib8_u4_f16(w2.s1, xa, xb); q3 += dot_nib8_u4_f16(w3.s1, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s2, xa, xb); q1 += dot_nib8_u4_f16(w1.s2, xa, xb); q2 += dot_nib8_u4_f16(w2.s2, xa, xb); q3 += dot_nib8_u4_f16(w3.s2, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s3, xa, xb); q1 += dot_nib8_u4_f16(w1.s3, xa, xb); q2 += dot_nib8_u4_f16(w2.s3, xa, xb); q3 += dot_nib8_u4_f16(w3.s3, xa, xb); }
        const float xsum = sum_f4(xs);
        a0 = fma(s0, fma(-8.0f, xsum, q0), a0);
        a1 = fma(s1, fma(-8.0f, xsum, q1), a1);
        a2 = fma(s2, fma(-8.0f, xsum, q2), a2);
        a3 = fma(s3, fma(-8.0f, xsum, q3), a3);
      }
      {
        const uint k4 = (kb + 1u) << 3;
        float4 xs = (float4)(0.0f);
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s4, xa, xb); q1 += dot_nib8_u4_f16(w1.s4, xa, xb); q2 += dot_nib8_u4_f16(w2.s4, xa, xb); q3 += dot_nib8_u4_f16(w3.s4, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s5, xa, xb); q1 += dot_nib8_u4_f16(w1.s5, xa, xb); q2 += dot_nib8_u4_f16(w2.s5, xa, xb); q3 += dot_nib8_u4_f16(w3.s5, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s6, xa, xb); q1 += dot_nib8_u4_f16(w1.s6, xa, xb); q2 += dot_nib8_u4_f16(w2.s6, xa, xb); q3 += dot_nib8_u4_f16(w3.s6, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s7, xa, xb); q1 += dot_nib8_u4_f16(w1.s7, xa, xb); q2 += dot_nib8_u4_f16(w2.s7, xa, xb); q3 += dot_nib8_u4_f16(w3.s7, xa, xb); }
        const float xsum = sum_f4(xs);
        a0 = fma(s0, fma(-8.0f, xsum, q0), a0);
        a1 = fma(s1, fma(-8.0f, xsum, q1), a1);
        a2 = fma(s2, fma(-8.0f, xsum, q2), a2);
        a3 = fma(s3, fma(-8.0f, xsum, q3), a3);
      }
    }
    for (uint kb = pair_end; kb < full_kb32; ++kb) {
      const uint kg8 = (kb >> gs_shift) * 8u + lane;
      const float s0 = u16_to_f32(p2_0[kg8]);
      const float s1 = u16_to_f32(p2_1[kg8]);
      const float s2 = u16_to_f32(p2_2[kg8]);
      const float s3 = u16_to_f32(p2_3[kg8]);
      const uint4 w0 = intel_sub_group_block_read4(p1_0 + kb * 32u);
      const uint4 w1 = intel_sub_group_block_read4(p1_1 + kb * 32u);
      const uint4 w2 = intel_sub_group_block_read4(p1_2 + kb * 32u);
      const uint4 w3 = intel_sub_group_block_read4(p1_3 + kb * 32u);
      const uint k4 = kb << 3;
      float4 xs = (float4)(0.0f);
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s0, xa, xb); q1 += dot_nib8_u4_f16(w1.s0, xa, xb); q2 += dot_nib8_u4_f16(w2.s0, xa, xb); q3 += dot_nib8_u4_f16(w3.s0, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s1, xa, xb); q1 += dot_nib8_u4_f16(w1.s1, xa, xb); q2 += dot_nib8_u4_f16(w2.s1, xa, xb); q3 += dot_nib8_u4_f16(w3.s1, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s2, xa, xb); q1 += dot_nib8_u4_f16(w1.s2, xa, xb); q2 += dot_nib8_u4_f16(w2.s2, xa, xb); q3 += dot_nib8_u4_f16(w3.s2, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; q0 += dot_nib8_u4_f16(w0.s3, xa, xb); q1 += dot_nib8_u4_f16(w1.s3, xa, xb); q2 += dot_nib8_u4_f16(w2.s3, xa, xb); q3 += dot_nib8_u4_f16(w3.s3, xa, xb); }
      const float xsum = sum_f4(xs);
      a0 = fma(s0, fma(-8.0f, xsum, q0), a0);
      a1 = fma(s1, fma(-8.0f, xsum, q1), a1);
      a2 = fma(s2, fma(-8.0f, xsum, q2), a2);
      a3 = fma(s3, fma(-8.0f, xsum, q3), a3);
    }
  }
  if (nb0 * 8u + lane < N) opt_write_y(y, nb0 * 8u + lane, a0, alpha, beta);
  if (nb0 + 1u < nb_cnt && (nb0 + 1u) * 8u + lane < N) opt_write_y(y, (nb0 + 1u) * 8u + lane, a1, alpha, beta);
  if (nb0 + 2u < nb_cnt && (nb0 + 2u) * 8u + lane < N) opt_write_y(y, (nb0 + 2u) * 8u + lane, a2, alpha, beta);
  if (nb0 + 3u < nb_cnt && (nb0 + 3u) * 8u + lane < N) opt_write_y(y, (nb0 + 3u) * 8u + lane, a3, alpha, beta);
}

// 4. Opt-In dp4a Q8_1-Activation W4_XE GEMV (zero x_sum overhead, 256B block_read8!)
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_sg8_w4_xe_dp4a(__global const uchar* __restrict__ W,
                                  __global const uint* __restrict__ x_q8_words,
                                  __global const float* __restrict__ x_q8_scale,
                                  __global float* __restrict__ y,
                                  uint N,
                                  uint K,
                                  uint gs_shift,
                                  float alpha,
                                  float beta) {
  const uint nb = get_global_id(0) >> 3;
  const uint lane = get_sub_group_local_id();
  const uint nb_cnt = (N + 7u) >> 3;
  if (nb >= nb_cnt) return;
  const uint n = nb * 8u + lane;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;

  __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const ushort* p2_nb =
      (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;

  const uint active_kb = (K + 31u) >> 5;
  float acc = 0.0f;

  if (gs_shift == 0u) {
    const uint pair_end = active_kb & ~1u;
    for (uint kb = 0u; kb < pair_end; kb += 2u) {
      const ushort2 sc2 = intel_sub_group_block_read_us2(p2_nb + kb * 8u);
      const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
      {
        const uint xb = kb * 8u;
        int d = 0;
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s0 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 0u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s0 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 1u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s1 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 2u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s1 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 3u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s2 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 4u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s2 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 5u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s3 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 6u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s3 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 7u), d);
        acc = fma(u16_to_f32(sc2.s0) * OPT_LOAD_F32(x_q8_scale + kb), (float)d, acc);
      }
      {
        const uint xb = (kb + 1u) * 8u;
        int d = 0;
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s4 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 0u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s4 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 1u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s5 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 2u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s5 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 3u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s6 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 4u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s6 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 5u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s7 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 6u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s7 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 7u), d);
        acc = fma(u16_to_f32(sc2.s1) * OPT_LOAD_F32(x_q8_scale + kb + 1u), (float)d, acc);
      }
    }
    for (uint kb = pair_end; kb < active_kb; ++kb) {
      const float sc = u16_to_f32(p2_nb[kb * 8u + lane]);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint xb = kb * 8u;
      int d = 0;
      d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s0 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 0u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s0 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 1u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s1 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 2u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s1 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 3u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s2 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 4u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s2 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 5u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s3 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 6u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s3 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 7u), d);
      acc = fma(sc * OPT_LOAD_F32(x_q8_scale + kb), (float)d, acc);
    }
  } else {
    const uint pair_end = active_kb & ~1u;
    for (uint kb = 0u; kb < pair_end; kb += 2u) {
      const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
      const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
      {
        const uint xb = kb * 8u;
        int d = 0;
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s0 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 0u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s0 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 1u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s1 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 2u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s1 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 3u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s2 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 4u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s2 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 5u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s3 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 6u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s3 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 7u), d);
        acc = fma(sc * OPT_LOAD_F32(x_q8_scale + kb), (float)d, acc);
      }
      {
        const uint xb = (kb + 1u) * 8u;
        int d = 0;
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s4 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 0u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s4 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 1u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s5 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 2u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s5 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 3u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s6 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 4u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s6 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 5u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s7 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 6u), d);
        d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s7 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 7u), d);
        acc = fma(sc * OPT_LOAD_F32(x_q8_scale + kb + 1u), (float)d, acc);
      }
    }
    for (uint kb = pair_end; kb < active_kb; ++kb) {
      const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint xb = kb * 8u;
      int d = 0;
      d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s0 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 0u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s0 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 1u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s1 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 2u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s1 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 3u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s2 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 4u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s2 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 5u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed(w.s3 & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 6u), d);
      d = dp4a_ss_i32(sub_u4_to_s8_packed((w.s3 >> 4) & 0x0F0F0F0Fu), OPT_LOAD_U32(x_q8_words + xb + 7u), d);
      acc = fma(sc * OPT_LOAD_F32(x_q8_scale + kb), (float)d, acc);
    }
  }

  if (n < N) {
    opt_write_y(y, n, acc, alpha, beta);
  }
}

// 5. Progressive HI4/LO4 LM Head — Pass 1: Upper 4-bit Plane + Certified Cauchy-Schwarz Bounds
//    Exact identity: q_int8 = 16 * (u_hi - 7.5) + (u_lo - 8)
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void lm_head_hi4_bound_kernel(__global const uint* __restrict__ hi4_p1,
                                       __global const ushort* __restrict__ p2_scales,
                                       __global const float* __restrict__ row_res_l2,
                                       __global const float* __restrict__ x,
                                       float x_norm,
                                       __global float* __restrict__ z_hi_out,
                                       __global float* __restrict__ z_lb_out,
                                       __global float* __restrict__ z_ub_out,
                                       uint V,
                                       uint K,
                                       uint gs_shift) {
  const uint nb = get_global_id(0) >> 3;
  const uint lane = get_sub_group_local_id();
  const uint nb_cnt = (V + 7u) >> 3;
  if (nb >= nb_cnt) return;
  const uint v = nb * 8u + lane;

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;

  __global const uint* p1_nb = hi4_p1 + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const ushort* p2_nb = p2_scales + ((ulong)nb * (ulong)num_kg) * 8ul;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  float z_hi = 0.0f;

  if (gs_shift == 0u) {
    const uint pair_end = full_kb32 & ~1u;
    for (uint kb = 0u; kb < pair_end; kb += 2u) {
      const ushort2 sc2 = intel_sub_group_block_read_us2(p2_nb + kb * 8u);
      const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
      {
        const uint k4 = kb << 3;
        float4 xs = (float4)(0.0f);
        float qx = 0.0f;
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
        z_hi = fma(u16_to_f32(sc2.s0), fma(16.0f, qx, -120.0f * sum_f4(xs)), z_hi);
      }
      {
        const uint k4 = (kb + 1u) << 3;
        float4 xs = (float4)(0.0f);
        float qx = 0.0f;
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4(w.s4, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4(w.s5, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4(w.s6, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4(w.s7, xa, xb); }
        z_hi = fma(u16_to_f32(sc2.s1), fma(16.0f, qx, -120.0f * sum_f4(xs)), z_hi);
      }
    }
    for (uint kb = pair_end; kb < full_kb32; ++kb) {
      const float sc = u16_to_f32(p2_nb[kb * 8u + lane]);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint k4 = kb << 3;
      float4 xs = (float4)(0.0f);
      float qx = 0.0f;
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
      z_hi = fma(sc, fma(16.0f, qx, -120.0f * sum_f4(xs)), z_hi);
    }
  } else {
    for (uint kb = 0u; kb < full_kb32; ++kb) {
      const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint k4 = kb << 3;
      float4 xs = (float4)(0.0f);
      float qx = 0.0f;
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
      z_hi = fma(sc, fma(16.0f, qx, -120.0f * sum_f4(xs)), z_hi);
    }
  }

  if ((K & 31u) != 0u) {
    const uint kb = full_kb32;
    const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
    const uint wa[4] = {w.s0, w.s1, w.s2, w.s3};
    float qx = 0.0f;
    float sx = 0.0f;
    for (uint u = 0u; u < 4u; ++u) {
      const uint k0 = kb * 32u + u * 8u;
      const uint wu = wa[u];
      for (uint nib = 0u; nib < 8u; ++nib) {
        if (k0 + nib < K) {
          const float xv = OPT_LOAD_F32(x + k0 + nib);
          qx = fma((float)((wu >> (nib * 4u)) & 0xFu), xv, qx);
          sx += xv;
        }
      }
    }
    z_hi = fma(sc, fma(16.0f, qx, -120.0f * sx), z_hi);
  }

  if (v < V) {
    const float bound = row_res_l2[v] * x_norm + 1e-4f * (fabs(z_hi) + 1.0f);
    z_hi_out[v] = z_hi;
    z_lb_out[v] = z_hi - bound;
    z_ub_out[v] = z_hi + bound;
  }
}

// 5b. GPU 2-stage Max-Lower-Bound Cutoff Reduction for top-1 HI4/LO4 pruning
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_hi4_max_lb_stage1(__global const float* __restrict__ z_lb,
                                        uint V,
                                        __global float* __restrict__ part_max) {
  const uint lid = get_local_id(0);
  const uint wg = get_group_id(0);
  const uint ng = get_num_groups(0);
  const uint gid = wg * 256u + lid;
  const uint stride = ng * 256u;

  float best = -INFINITY;
  for (uint i = gid; i < V; i += stride) {
    const float v = z_lb[i];
    if (isfinite(v) && v > best) best = v;
  }
  best = sub_group_reduce_max(best);

  __local float sm[16];
  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  if (sglid == 0u) sm[sgid] = best;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    const float wg_max = sub_group_reduce_max(sm[sglid]);
    if (sglid == 0u) part_max[wg] = wg_max;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lm_head_hi4_max_lb_stage2(__global const float* __restrict__ part_max,
                                        uint num_groups,
                                        __global float* __restrict__ z_cutoff_out) {
  const uint lid = get_local_id(0);
  const float val = (lid < num_groups) ? part_max[lid] : -INFINITY;
  const float sg_max = sub_group_reduce_max(val);

  __local float sm[8];
  const uint sgid = get_sub_group_id();
  const uint sglid = get_sub_group_local_id();
  if (sglid == 0u) sm[sgid] = sg_max;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    const float tot = sub_group_reduce_max((sglid < 8u) ? sm[sglid] : -INFINITY);
    if (sglid == 0u) z_cutoff_out[0] = tot;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// 6. Progressive HI4/LO4 LM Head — Pass 2: Lower 4-bit Plane Exact Refinement on Survivors Only
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void lm_head_lo4_refine_kernel(__global const uint* __restrict__ lo4_p1,
                                        __global const ushort* __restrict__ p2_scales,
                                        __global const float* __restrict__ x,
                                        __global const float* __restrict__ z_hi_in,
                                        __global const float* __restrict__ z_ub_in,
                                        float z_cutoff,
                                        __global float* __restrict__ logits_out,
                                        uint V,
                                        uint K,
                                        uint gs_shift) {
  const uint nb = get_global_id(0) >> 3;
  const uint lane = get_sub_group_local_id();
  const uint nb_cnt = (V + 7u) >> 3;
  if (nb >= nb_cnt) return;
  const uint v = nb * 8u + lane;

  const int alive = (v < V && z_ub_in[v] >= z_cutoff) ? 1 : 0;
#ifdef __OPENCL_C_VERSION__
  if (!sub_group_any(alive)) {
    if (v < V) logits_out[v] = -INFINITY;
    return;
  }
#else
  if (!alive) {
    if (v < V) logits_out[v] = -INFINITY;
    return;
  }
#endif

  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;

  __global const uint* p1_nb = lo4_p1 + ((ulong)nb * (ulong)kb32) * 32ul;
  __global const ushort* p2_nb = p2_scales + ((ulong)nb * (ulong)num_kg) * 8ul;
  __global const float4* x4 = (__global const float4*)x;

  const uint full_kb32 = K >> 5;
  float z_lo = 0.0f;

  if (gs_shift == 0u) {
    const uint pair_end = full_kb32 & ~1u;
    for (uint kb = 0u; kb < pair_end; kb += 2u) {
      const ushort2 sc2 = intel_sub_group_block_read_us2(p2_nb + kb * 8u);
      const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
      {
        const uint k4 = kb << 3;
        float4 xs = (float4)(0.0f);
        float qx = 0.0f;
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
        z_lo = fma(u16_to_f32(sc2.s0), fma(-8.0f, sum_f4(xs), qx), z_lo);
      }
      {
        const uint k4 = (kb + 1u) << 3;
        float4 xs = (float4)(0.0f);
        float qx = 0.0f;
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4(w.s4, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4(w.s5, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4(w.s6, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4(w.s7, xa, xb); }
        z_lo = fma(u16_to_f32(sc2.s1), fma(-8.0f, sum_f4(xs), qx), z_lo);
      }
    }
    for (uint kb = pair_end; kb < full_kb32; ++kb) {
      const float sc = u16_to_f32(p2_nb[kb * 8u + lane]);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint k4 = kb << 3;
      float4 xs = (float4)(0.0f);
      float qx = 0.0f;
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
      z_lo = fma(sc, fma(-8.0f, sum_f4(xs), qx), z_lo);
    }
  } else {
    for (uint kb = 0u; kb < full_kb32; ++kb) {
      const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint k4 = kb << 3;
      float4 xs = (float4)(0.0f);
      float qx = 0.0f;
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4(w.s0, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4(w.s1, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4(w.s2, xa, xb); }
      { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4(w.s3, xa, xb); }
      z_lo = fma(sc, fma(-8.0f, sum_f4(xs), qx), z_lo);
    }
  }

  if ((K & 31u) != 0u) {
    const uint kb = full_kb32;
    const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
    const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
    const uint wa[4] = {w.s0, w.s1, w.s2, w.s3};
    float qx = 0.0f;
    float sx = 0.0f;
    for (uint u = 0u; u < 4u; ++u) {
      const uint k0 = kb * 32u + u * 8u;
      const uint wu = wa[u];
      for (uint nib = 0u; nib < 8u; ++nib) {
        if (k0 + nib < K) {
          const float xv = OPT_LOAD_F32(x + k0 + nib);
          qx = fma((float)((wu >> (nib * 4u)) & 0xFu), xv, qx);
          sx += xv;
        }
      }
    }
    z_lo = fma(sc, fma(-8.0f, sx, qx), z_lo);
  }

  if (v < V) {
    logits_out[v] = alive ? (z_hi_in[v] + z_lo) : -INFINITY;
  }
}
// END_T48_GEMV_V14

// BEGIN_T20_DECODE_MOE
// ============================================================================
// Ticket 20 (v15): Decode MoE Shared/Router Fusion Kernels
//   1. gemv_sg8_kpar_w4_xe_gate_up_swiglu_v2:
//      Single-launch dense W4_XE shared-expert gate+up+SwiGLU. Reproduces
//      gemv_sg8_kpar_w4_xe_v2(W_gate) + gemv_sg8_kpar_w4_xe_v2(W_up) followed
//      by swiglu_mul_f4_kernel (silu_f(g)*u) bit-for-bit: same k-slice
//      partition, same per-block FMA order, same SLM split-K reduction order,
//      same FP32 silu expression (g * (1/(1+exp(-g))) * u).
//      Uses the same intra-WG k_par geometry as gemv_sg8_kpar_w4_xe_v2.
//   2. gemv_sg16_fp32_kpar:
//      Single-launch intra-WG Split-K FP32 GEMV for the router [256x2048]
//      replacing the 2-launch gemv_sg16_fp32 (grid Y=split_k) + internal
//      barrier + gemv_splitk_reduce_f32 path with zero global scratch.
//      Same per-SG k-slice partition, same sub_group_reduce_add per slice,
//      same ordered partial sum (0.0f + p[0] + ... + p[k_par-1]) and
//      opt_write_y alpha/beta semantics -> bit-identical output.
// ============================================================================

inline float sg8_w4_kpar_acc(__global const uchar* __restrict__ W,
                             __global const float* __restrict__ x,
                             uint nb_cnt, uint nb, uint lane,
                             uint K, uint gs_shift, uint has_zp,
                             uint k_slice, uint k_par) {
  float acc = 0.0f;
  if (nb < nb_cnt) {
    const uint gs = 32u << gs_shift;
    const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
    const uint kb32 = k_pad >> 5;
    const uint num_kg = kb32 >> gs_shift;
    const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
    const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

    __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
    __global const ushort* p2_nb =
        (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
    __global const ushort* p3_nb =
        (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
    __global const float4* x4 = (__global const float4*)x;
    const uint full_kb32 = K >> 5;

    if (!has_zp && gs_shift == 0u) {
      const uint pair_end = full_kb32 & ~1u;
      const uint step = k_par << 1;
      for (uint kb = k_slice << 1; kb < pair_end; kb += step) {
        const ushort2 sc2 = intel_sub_group_block_read_us2(p2_nb + kb * 8u);
        const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
        {
          const uint k4 = kb << 3;
          float4 xs = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
          acc = fma(u16_to_f32(sc2.s0), fma(-8.0f, sum_f4(xs), qx), acc);
        }
        {
          const uint k4 = (kb + 1u) << 3;
          float4 xs = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s4, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s5, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s6, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s7, xa, xb); }
          acc = fma(u16_to_f32(sc2.s1), fma(-8.0f, sum_f4(xs), qx), acc);
        }
      }
      if (k_slice == 0u) {
        for (uint kb = pair_end; kb < full_kb32; ++kb) {
          const float sc = u16_to_f32(p2_nb[kb * 8u + lane]);
          const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
          const uint k4 = kb << 3;
          float4 xs = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
          acc = fma(sc, fma(-8.0f, sum_f4(xs), qx), acc);
        }
      }
    } else if (!has_zp) {
      const uint pair_end = full_kb32 & ~1u;
      const uint step = k_par << 1;
      for (uint kb = k_slice << 1; kb < pair_end; kb += step) {
        const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
        const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
        {
          const uint k4 = kb << 3;
          float4 xs = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
          acc = fma(sc, fma(-8.0f, sum_f4(xs), qx), acc);
        }
        {
          const uint k4 = (kb + 1u) << 3;
          float4 xs = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s4, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s5, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s6, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s7, xa, xb); }
          acc = fma(sc, fma(-8.0f, sum_f4(xs), qx), acc);
        }
      }
      if (k_slice == 0u) {
        for (uint kb = pair_end; kb < full_kb32; ++kb) {
          const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
          const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
          const uint k4 = kb << 3;
          float4 xs = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
          acc = fma(sc, fma(-8.0f, sum_f4(xs), qx), acc);
        }
      }
    } else {
      for (uint kb = k_slice; kb < full_kb32; kb += k_par) {
        const uint kg8 = (kb >> gs_shift) * 8u + lane;
        const ushort sw = p2_nb[kg8];
        const float sc = (has_zp == 2u) ? decode_w4_sw_scale(sw) : u16_to_f32(sw);
        const float zp = (has_zp == 2u) ? (sc * decode_w4_sw_zero(sw))
                                        : (has_zp ? u16_to_f32(p3_nb[kg8]) : 0.0f);
        const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
        const uint k4 = kb << 3;
        float4 xs = (float4)(0.0f);
        float qx = 0.0f;
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs = xs + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
        acc = has_zp ? fma(sc, qx, fma(-zp, sum_f4(xs), acc))
                     : fma(sc, fma(-8.0f, sum_f4(xs), qx), acc);
      }
    }
    if (k_slice == 0u && (K & 31u) != 0u) {
      const uint kb = full_kb32;
      const uint kg8 = (kb >> gs_shift) * 8u + lane;
      float sc = 0.0f, zp = 0.0f;
      decode_w4_scale_and_zp(p2_nb[kg8], p3_nb, (ulong)kg8, has_zp, &sc, &zp);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint wa[4] = {w.s0, w.s1, w.s2, w.s3};
      float qx = 0.0f, sx = 0.0f;
      for (uint u = 0u; u < 4u; ++u) {
        const uint k0 = kb * 32u + u * 8u;
        const uint wu = wa[u];
        for (uint nib = 0u; nib < 8u; ++nib) {
          if (k0 + nib < K) {
            const float xv = OPT_LOAD_F32(x + k0 + nib);
            qx = fma((float)((wu >> (nib * 4u)) & 0xFu), xv, qx);
            sx += xv;
          }
        }
      }
      acc = has_zp ? fma(sc, qx, fma(-zp, sx, acc)) : fma(sc, fma(-8.0f, sx, qx), acc);
    }
  }
  return acc;
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_sg8_kpar_w4_xe_gate_up_swiglu_v2(
    __global const uchar* __restrict__ W_gate,
    __global const uchar* __restrict__ W_up,
    __global const float* __restrict__ x,
    __global float* __restrict__ act_out,
    uint N,
    uint K,
    uint gs_shift,
    uint has_zp,
    uint k_par) {
  __local float red_g[32 * 8];  // 1.0 KiB SLM (<= 32 SGs/WG, same as kpar v2)
  __local float red_u[32 * 8];  // 1.0 KiB SLM
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 3;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint nb = get_group_id(0) * nb_per_wg + local_nb;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint n = nb * 8u + lane;

  const float g_acc =
      (nb < nb_cnt) ? sg8_w4_kpar_acc(W_gate, x, nb_cnt, nb, lane, K, gs_shift, has_zp,
                                       k_slice, k_par)
                    : 0.0f;
  const float u_acc =
      (nb < nb_cnt) ? sg8_w4_kpar_acc(W_up, x, nb_cnt, nb, lane, K, gs_shift, has_zp,
                                       k_slice, k_par)
                    : 0.0f;

  red_g[sg_id * 8u + lane] = g_acc;
  red_u[sg_id * 8u + lane] = u_acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (nb < nb_cnt && k_slice == 0u && n < N) {
    const uint base = local_nb * k_par;
    float g_tot = red_g[base * 8u + lane];
    float u_tot = red_u[base * 8u + lane];
    for (uint k = 1u; k < k_par; ++k) {
      g_tot += red_g[(base + k) * 8u + lane];
      u_tot += red_u[(base + k) * 8u + lane];
    }
    // Bit-identical to swiglu_mul_f4_kernel: silu_f(g) * u, silu_f(x) = x * (1/(1+exp(-x))).
    const float g_sig = 1.0f / (1.0f + exp(-g_tot));
    act_out[n] = (g_tot * g_sig) * u_tot;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_sg16_fp32_kpar(__global const uchar* __restrict__ W_base,
                                  __global const float* __restrict__ x,
                                  __global float* __restrict__ y,
                                  __global const uint* __restrict__ expert_ids,
                                  uint slot_idx,
                                  ulong expert_stride_bytes,
                                  uint N,
                                  uint K,
                                  uint gs_shift,
                                  uint has_zp,
                                  uint k_par,
                                  float alpha,
                                  float beta) {
  (void)gs_shift;
  (void)has_zp;
  __local float red[32];  // <= 16 SGs per WG (<= 1 row/k-slice pair per SG)
  const uint sg_id = get_sub_group_id();
  const uint sg_lane = get_sub_group_local_id();
  const uint total_sgs = get_local_size(0) >> 4;
  const uint nb_per_wg = total_sgs / k_par;
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id - local_nb * k_par;
  const uint row = get_group_id(0) * nb_per_wg + local_nb;

  if (row < N) {
    const uint total_k4 = K >> 2;
    const uint chunk4 = (total_k4 + k_par - 1u) / k_par;
    const uint k4_lo = k_slice * chunk4;
    const uint k4_hi = min(k4_lo + chunk4, total_k4);
    __global const float* W = (__global const float*)
        opt_select_weight_ptr(W_base, expert_ids, slot_idx, expert_stride_bytes);
    float acc = 0.0f;
    if (W != 0) {
      __global const float* rptr = W + (ulong)row * (ulong)K;
      __global const float4* x4 = (__global const float4*)x;
      #pragma unroll 4
      for (uint k4 = k4_lo + sg_lane; k4 < k4_hi; k4 += 16u) {
        acc += dot(vload4(k4, rptr), OPT_LOAD_X4(x4 + k4, 0));
      }
      if (k_slice == k_par - 1u && sg_lane == 0u) {
        for (uint k = total_k4 << 2; k < K; ++k) {
          acc = fma(rptr[k], OPT_LOAD_F32(x + k), acc);
        }
      }
    }
    acc = sub_group_reduce_add(acc);
    if (sg_lane == 0u) red[sg_id] = acc;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (row < N && k_slice == 0u && sg_lane == 0u) {
    const uint base = local_nb * k_par;
    float tot = 0.0f;
    for (uint s = 0u; s < k_par; ++s) tot += red[base + s];
    opt_write_y(y, row, tot, alpha, beta);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}
// END_T20_DECODE_MOE

// BEGIN_V16_T03_DRAFT_FAST
// ============================================================================
// ARCJet v1.6 — High-Bandwidth Pruned W4_XE Draft Vocabulary Head + Dynamic
// <= 512 Bonus Prompt-Row W8_XE Gather Kernel
//
// Why `rb4_v2` stalled at ~19 GB/s on 47.8 MB pruned W4_XE draft lm_head:
//   - 4x uint8 weight tiles live simultaneously (32 GRFs + 8 pointers) hurt EU
//     occupancy and opened 64+ strided 4KB pages per WG (TLB thrash), while
//     recomputing `x_sum` inside every kb32 block.
// Fix (`gemv_sg8_w4_xe_draft_fast`):
//   - Cooperatively caches `x[K]` + precomputed `x_sum_g32[kb]` once per WG in
//     SLM (16 KiB + 512 B), eliminating global L1/LSC contention and x_sum ALU.
//   - Runs TLB-coalesced intra-WG Split-K (`k_par=4, nb_per_wg=4 -> 16 SGs/WG`):
//     4 SGs on the same `nb` stream 4 * 256B = 1024B contiguous inside 1 page
//     (only 4 concurrent 4KB pages/WG, 1 uint8 live; target: 0 GRF spills on
//     arl-h, pending Wave-2 ocloc).
// ============================================================================

inline float4 draft_load_slm_f4(__local const float* p, uint k0) {
  return (float4)(p[k0 + 0u], p[k0 + 1u], p[k0 + 2u], p[k0 + 3u]);
}

__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_sg8_w4_xe_draft_fast(__global const uchar* __restrict__ W,
                                        __global const float* __restrict__ x,
                                        __global float* __restrict__ y,
                                        uint N,
                                        uint K,
                                        uint gs_shift,
                                        uint has_zp,
                                        uint k_par,
                                        uint nb_per_wg,
                                        uint use_slm_x,
                                        float alpha,
                                        float beta) {
  const uint lid = get_local_id(0);
  const uint lsize = get_local_size(0);
  const uint sg_id = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint wg = get_group_id(0);

  const uint nb_cnt = (N + 7u) >> 3;
  const uint gs = 32u << gs_shift;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const uint full_kb32 = K >> 5;
  const uint active_kb = (K + 31u) >> 5;

  __local float x_slm[4096];
  __local float xsum_slm[128];
  __local float red_slm[128];

  // Phase 1: Cooperatively cache `x` and per-32-element `x_sum` in SLM once per WG
  if (use_slm_x != 0u) {
    const uint k4_cnt = K >> 2;
    __global const float4* x4_g = (__global const float4*)x;
    for (uint i = lid; i < k4_cnt; i += lsize) {
      const float4 v = OPT_LOAD_X4(x4_g + i, 0);
      const uint base = i << 2;
      x_slm[base + 0u] = v.x;
      x_slm[base + 1u] = v.y;
      x_slm[base + 2u] = v.z;
      x_slm[base + 3u] = v.w;
    }
    for (uint k = (k4_cnt << 2) + lid; k < K; k += lsize) {
      x_slm[k] = OPT_LOAD_F32(x + k);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint kb = lid; kb < active_kb; kb += lsize) {
      const uint k0 = kb << 5;
      float s = 0.0f;
      if (k0 + 32u <= K) {
        float4 acc4 = draft_load_slm_f4(x_slm, k0 + 0u) + draft_load_slm_f4(x_slm, k0 + 4u);
        acc4 = acc4 + draft_load_slm_f4(x_slm, k0 + 8u) + draft_load_slm_f4(x_slm, k0 + 12u);
        acc4 = acc4 + draft_load_slm_f4(x_slm, k0 + 16u) + draft_load_slm_f4(x_slm, k0 + 20u);
        acc4 = acc4 + draft_load_slm_f4(x_slm, k0 + 24u) + draft_load_slm_f4(x_slm, k0 + 28u);
        s = sum_f4(acc4);
      } else {
        for (uint k = k0; k < K; ++k) s += x_slm[k];
      }
      xsum_slm[kb] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Phase 2: TLB-coalesced SG=8 block_read8 intra-WG Split-K streaming
  const uint local_nb = sg_id / k_par;
  const uint k_slice = sg_id % k_par;
  const uint nb = wg * nb_per_wg + local_nb;

  float acc = 0.0f;
  if (local_nb < nb_per_wg && nb < nb_cnt) {
    const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
    const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;
    __global const uint* p1_nb = (__global const uint*)W + ((ulong)nb * (ulong)kb32) * 32ul;
    __global const ushort* p2_nb =
        (__global const ushort*)(W + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
    __global const ushort* p3_nb =
        (__global const ushort*)(W + p1_bytes + p2_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul;
    __global const float4* x4 = (__global const float4*)x;

    const uint pair_end = full_kb32 & ~1u;
    const uint kb_step = k_par << 1;

    if (!has_zp && use_slm_x != 0u) {
      if (gs_shift == 0u) {
        for (uint kb = k_slice << 1; kb < pair_end; kb += kb_step) {
          const ushort2 sc2 = intel_sub_group_block_read_us2(p2_nb + kb * 8u);
          const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
          {
            const uint k0 = kb << 5;
            float qx = 0.0f;
            qx += dot_nib8_u4_f16(w.s0, draft_load_slm_f4(x_slm, k0 + 0u), draft_load_slm_f4(x_slm, k0 + 4u));
            qx += dot_nib8_u4_f16(w.s1, draft_load_slm_f4(x_slm, k0 + 8u), draft_load_slm_f4(x_slm, k0 + 12u));
            qx += dot_nib8_u4_f16(w.s2, draft_load_slm_f4(x_slm, k0 + 16u), draft_load_slm_f4(x_slm, k0 + 20u));
            qx += dot_nib8_u4_f16(w.s3, draft_load_slm_f4(x_slm, k0 + 24u), draft_load_slm_f4(x_slm, k0 + 28u));
            acc = fma(u16_to_f32(sc2.s0), fma(-8.0f, xsum_slm[kb], qx), acc);
          }
          {
            const uint k0 = (kb + 1u) << 5;
            float qx = 0.0f;
            qx += dot_nib8_u4_f16(w.s4, draft_load_slm_f4(x_slm, k0 + 0u), draft_load_slm_f4(x_slm, k0 + 4u));
            qx += dot_nib8_u4_f16(w.s5, draft_load_slm_f4(x_slm, k0 + 8u), draft_load_slm_f4(x_slm, k0 + 12u));
            qx += dot_nib8_u4_f16(w.s6, draft_load_slm_f4(x_slm, k0 + 16u), draft_load_slm_f4(x_slm, k0 + 20u));
            qx += dot_nib8_u4_f16(w.s7, draft_load_slm_f4(x_slm, k0 + 24u), draft_load_slm_f4(x_slm, k0 + 28u));
            acc = fma(u16_to_f32(sc2.s1), fma(-8.0f, xsum_slm[kb + 1u], qx), acc);
          }
        }
      } else {
        for (uint kb = k_slice << 1; kb < pair_end; kb += kb_step) {
          const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
          const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
          {
            const uint k0 = kb << 5;
            float qx = 0.0f;
            qx += dot_nib8_u4_f16(w.s0, draft_load_slm_f4(x_slm, k0 + 0u), draft_load_slm_f4(x_slm, k0 + 4u));
            qx += dot_nib8_u4_f16(w.s1, draft_load_slm_f4(x_slm, k0 + 8u), draft_load_slm_f4(x_slm, k0 + 12u));
            qx += dot_nib8_u4_f16(w.s2, draft_load_slm_f4(x_slm, k0 + 16u), draft_load_slm_f4(x_slm, k0 + 20u));
            qx += dot_nib8_u4_f16(w.s3, draft_load_slm_f4(x_slm, k0 + 24u), draft_load_slm_f4(x_slm, k0 + 28u));
            acc = fma(sc, fma(-8.0f, xsum_slm[kb], qx), acc);
          }
          {
            const uint k0 = (kb + 1u) << 5;
            float qx = 0.0f;
            qx += dot_nib8_u4_f16(w.s4, draft_load_slm_f4(x_slm, k0 + 0u), draft_load_slm_f4(x_slm, k0 + 4u));
            qx += dot_nib8_u4_f16(w.s5, draft_load_slm_f4(x_slm, k0 + 8u), draft_load_slm_f4(x_slm, k0 + 12u));
            qx += dot_nib8_u4_f16(w.s6, draft_load_slm_f4(x_slm, k0 + 16u), draft_load_slm_f4(x_slm, k0 + 20u));
            qx += dot_nib8_u4_f16(w.s7, draft_load_slm_f4(x_slm, k0 + 24u), draft_load_slm_f4(x_slm, k0 + 28u));
            acc = fma(sc, fma(-8.0f, xsum_slm[kb + 1u], qx), acc);
          }
        }
      }
      if (k_slice == 0u && pair_end < full_kb32) {
        const uint kb = pair_end;
        const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
        const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
        const uint k0 = kb << 5;
        float qx = 0.0f;
        qx += dot_nib8_u4_f16(w.s0, draft_load_slm_f4(x_slm, k0 + 0u), draft_load_slm_f4(x_slm, k0 + 4u));
        qx += dot_nib8_u4_f16(w.s1, draft_load_slm_f4(x_slm, k0 + 8u), draft_load_slm_f4(x_slm, k0 + 12u));
        qx += dot_nib8_u4_f16(w.s2, draft_load_slm_f4(x_slm, k0 + 16u), draft_load_slm_f4(x_slm, k0 + 20u));
        qx += dot_nib8_u4_f16(w.s3, draft_load_slm_f4(x_slm, k0 + 24u), draft_load_slm_f4(x_slm, k0 + 28u));
        acc = fma(sc, fma(-8.0f, xsum_slm[kb], qx), acc);
      }
    } else if (!has_zp) {
      // K > 4096 fallback: global L1/L3-cached x loads with TLB-coalesced block_read8 weights
      for (uint kb = k_slice << 1; kb < pair_end; kb += kb_step) {
        const float sc0 = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
        const float sc1 = u16_to_f32(p2_nb[((kb + 1u) >> gs_shift) * 8u + lane]);
        const uint8 w = intel_sub_group_block_read8(p1_nb + kb * 32u);
        {
          const uint k4 = kb << 3;
          float4 xs4 = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
          acc = fma(sc0, fma(-8.0f, sum_f4(xs4), qx), acc);
        }
        {
          const uint k4 = (kb + 1u) << 3;
          float4 xs4 = (float4)(0.0f);
          float qx = 0.0f;
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s4, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s5, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s6, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s7, xa, xb); }
          acc = fma(sc1, fma(-8.0f, sum_f4(xs4), qx), acc);
        }
      }
      if (k_slice == 0u && pair_end < full_kb32) {
        const uint kb = pair_end;
        const float sc = u16_to_f32(p2_nb[(kb >> gs_shift) * 8u + lane]);
        const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
        const uint k4 = kb << 3;
        float4 xs4 = (float4)(0.0f);
        float qx = 0.0f;
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
        { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
        acc = fma(sc, fma(-8.0f, sum_f4(xs4), qx), acc);
      }
    } else {
      for (uint kb = k_slice; kb < full_kb32; kb += k_par) {
        const uint kg8 = (kb >> gs_shift) * 8u + lane;
        float sc = 0.0f, zp = 0.0f;
        decode_w4_scale_and_zp(p2_nb[kg8], p3_nb, (ulong)kg8, has_zp, &sc, &zp);
        const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
        float qx = 0.0f;
        float xs = 0.0f;
        if (use_slm_x != 0u) {
          const uint k0 = kb << 5;
          qx += dot_nib8_u4_f16(w.s0, draft_load_slm_f4(x_slm, k0 + 0u), draft_load_slm_f4(x_slm, k0 + 4u));
          qx += dot_nib8_u4_f16(w.s1, draft_load_slm_f4(x_slm, k0 + 8u), draft_load_slm_f4(x_slm, k0 + 12u));
          qx += dot_nib8_u4_f16(w.s2, draft_load_slm_f4(x_slm, k0 + 16u), draft_load_slm_f4(x_slm, k0 + 20u));
          qx += dot_nib8_u4_f16(w.s3, draft_load_slm_f4(x_slm, k0 + 24u), draft_load_slm_f4(x_slm, k0 + 28u));
          xs = xsum_slm[kb];
        } else {
          const uint k4 = kb << 3;
          float4 xs4 = (float4)(0.0f);
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 0), xb = OPT_LOAD_X4(x4 + k4, 1); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s0, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 2), xb = OPT_LOAD_X4(x4 + k4, 3); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s1, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 4), xb = OPT_LOAD_X4(x4 + k4, 5); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s2, xa, xb); }
          { const float4 xa = OPT_LOAD_X4(x4 + k4, 6), xb = OPT_LOAD_X4(x4 + k4, 7); xs4 = xs4 + xa + xb; qx += dot_nib8_u4_f16(w.s3, xa, xb); }
          xs = sum_f4(xs4);
        }
        acc = fma(sc, qx, fma(-zp, xs, acc));
      }
    }

    // Partial < 32 tail handled by k_slice == 0
    if (k_slice == 0u && (K & 31u) != 0u) {
      const uint kb = full_kb32;
      const uint kg8 = (kb >> gs_shift) * 8u + lane;
      float sc = 0.0f, zp = 0.0f;
      decode_w4_scale_and_zp(p2_nb[kg8], p3_nb, (ulong)kg8, has_zp, &sc, &zp);
      const uint4 w = intel_sub_group_block_read4(p1_nb + kb * 32u);
      const uint wa[4] = {w.s0, w.s1, w.s2, w.s3};
      float qx = 0.0f;
      float sx = 0.0f;
      for (uint u = 0u; u < 4u; ++u) {
        const uint k0 = kb * 32u + u * 8u;
        const uint wu = wa[u];
        for (uint nib = 0u; nib < 8u; ++nib) {
          const uint k = k0 + nib;
          if (k < K) {
            const float xv = (use_slm_x != 0u) ? x_slm[k] : OPT_LOAD_F32(x + k);
            qx = fma((float)((wu >> (nib * 4u)) & 0xFu), xv, qx);
            sx += xv;
          }
        }
      }
      acc = has_zp ? fma(sc, qx, fma(-zp, sx, acc)) : fma(sc, fma(-8.0f, sx, qx), acc);
    }
  }

  // Phase 3: Intra-WG Split-K SLM reduction + mandatory trailing barrier (CODING_STANDARDS §3.4)
  if (k_par > 1u) {
    red_slm[sg_id * 8u + lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (local_nb < nb_per_wg && k_slice == 0u && nb < nb_cnt) {
      float tot = 0.0f;
      const uint base = local_nb * k_par * 8u + lane;
      for (uint s = 0u; s < k_par; ++s) {
        tot += red_slm[base + s * 8u];
      }
      const uint n = nb * 8u + lane;
      if (n < N) {
        opt_write_y(y, n, tot, alpha, beta);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  } else {
    if (local_nb < nb_per_wg && nb < nb_cnt) {
      const uint n = nb * 8u + lane;
      if (n < N) {
        opt_write_y(y, n, acc, alpha, beta);
      }
    }
    if (use_slm_x != 0u) {
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

// Dynamic <= 512 Bonus Prompt-Row W8_XE Gather-Dot Kernel
// 1 SG=8 per bonus token ID -> exact 0-ULP match to `gemv_sg8_w8_xe` (`sg8_range_w8`).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void gemv_w8_xe_gather_bonus_rows(__global const uchar* __restrict__ W8,
                                           __global const float* __restrict__ x,
                                           __global const uint* __restrict__ bonus_token_ids,
                                           __global float* __restrict__ y_bonus,
                                           uint V,
                                           uint K,
                                           uint gs_shift,
                                           uint num_bonus,
                                           float alpha,
                                           float beta) {
  const uint b_idx = get_group_id(0) * (get_local_size(0) >> 3) + get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  if (b_idx >= num_bonus) return;

  const uint v = OPT_LOAD_U32(bonus_token_ids + b_idx);
  if (v >= V) {
    if (lane == 0u) y_bonus[b_idx] = -INFINITY;
    return;
  }

  const uint gs = 32u << gs_shift;
  const uint nb_cnt = (V + 7u) >> 3;
  const uint k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = kb32 >> gs_shift;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;

  const uint nb = v >> 3;
  const uint row_lane = v & 7u;
  __global const uint* p1_nb = (__global const uint*)W8 + ((ulong)nb * (ulong)kb32) * 64ul;
  __global const ushort* p2_row =
      (__global const ushort*)(W8 + p1_bytes) + ((ulong)nb * (ulong)num_kg) * 8ul + row_lane;
  __global const float4* x4 = (__global const float4*)x;
  const uint full_kb32 = K >> 5;

  float acc = 0.0f;
  for (uint kb = 0u; kb < full_kb32; ++kb) {
    const float sc = u16_to_f32(p2_row[(kb >> gs_shift) * 8u]);
    const uint wu = p1_nb[(ulong)kb * 64ul + (ulong)lane * 8ul + row_lane];
    const float4 xv = OPT_LOAD_X4(x4 + (kb << 3) + lane, 0);
    const float d = dot(convert_float4(as_char4(wu)), xv);
    const float s = sg8_ordered_sum8(d);
    if (lane == 0u) {
      acc = fma(sc, s, acc);
    }
  }

  if ((K & 31u) != 0u && lane == 0u) {
    const uint kb = full_kb32;
    const float sc = u16_to_f32(p2_row[(kb >> gs_shift) * 8u]);
    float s = 0.0f;
    for (uint u = 0u; u < 8u; ++u) {
      const uint wu = p1_nb[(ulong)kb * 64ul + (ulong)u * 8ul + row_lane];
      const uint k0 = kb * 32u + u * 4u;
      for (uint b = 0u; b < 4u; ++b) {
        if (k0 + b < K) {
          s = fma((float)(char)((wu >> (b * 8u)) & 0xFFu), OPT_LOAD_F32(x + k0 + b), s);
        }
      }
    }
    acc = fma(sc, s, acc);
  }

  if (lane == 0u) {
    opt_write_y(y_bonus, b_idx, acc, alpha, beta);
  }
}
// END_V16_T03_DRAFT_FAST
