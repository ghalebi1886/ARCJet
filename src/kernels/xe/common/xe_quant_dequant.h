#ifndef ARCJET_XE_QUANT_DEQUANT_H
#define ARCJET_XE_QUANT_DEQUANT_H

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Canonical non-linear 4-bit LUT shared by GGUF IQ4_NL and IQ4_XS (ADR-0002).
__constant char kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

inline float u16_to_f32(ushort h) {
  return (float)as_half(h);
}

inline ushort f32_to_u16(float f) {
  return as_ushort((half)f);
}

inline uint align_up_u32(uint v, uint a) {
  return ((v + a - 1u) / a) * a;
}

inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) {
  return ((ulong)nb * (ulong)num_kg + (ulong)kg) * 8ul + (ulong)lane;
}

inline float decode_w4_sw_scale(ushort sw) {
  return u16_to_f32((ushort)((sw & 0x0FFFu) << 3));
}

inline float decode_w4_sw_zero(ushort sw) {
  return (float)(sw >> 12);
}

inline void decode_w4_scale_and_zp(ushort sw,
                                   __global const ushort* p3_ptr,
                                   ulong p3_idx,
                                   uint has_zp,
                                   float* sc_out,
                                   float* zp_out) {
  if (has_zp == 2u) {
    const float sc = decode_w4_sw_scale(sw);
    *sc_out = sc;
    *zp_out = sc * decode_w4_sw_zero(sw);
  } else {
    const float sc = u16_to_f32(sw);
    *sc_out = sc;
    *zp_out = (has_zp != 0u) ? u16_to_f32(p3_ptr[p3_idx]) : 0.0f;
  }
}

// ============================================================================
// Row-dot helpers for all 9 canonical matrix dtypes (matching dequant.cpp)
// Computes dot(dequant(W[n, 0..K-1]), x[0..K-1]) in FP32.
// When called by SG=8 lanes where n = nb * 8 + lane, every plane load across
// lanes 0..7 is 100% coalesced.
// ============================================================================

inline float dot_row_fp32(__global const float* W, __global const float* x,
                          uint n, uint K) {
  __global const float* row = W + (ulong)n * (ulong)K;
  float acc = 0.0f;
  for (uint k = 0; k < K; ++k) {
    acc = fma(row[k], x[k], acc);
  }
  return acc;
}

inline float dot_row_fp16_xe(__global const uchar* W, __global const float* x,
                             uint n, uint K) {
  const uint nb = n >> 3;
  const uint lane = n & 7u;
  const uint k_pad = (K + 15u) & ~15u;
  const uint k_blocks_16 = k_pad >> 4;
  __global const uint* p1 = (__global const uint*)W;

  float acc = 0.0f;
  for (uint kb = 0; kb < k_blocks_16; ++kb) {
    const ulong base = ((ulong)nb * (ulong)k_blocks_16 + (ulong)kb) * 64ul + (ulong)lane;
    for (uint u = 0; u < 8u; ++u) {
      const uint w = p1[base + (ulong)u * 8ul];
      const uint k0 = kb * 16u + u * 2u;
      if (k0 < K) {
        acc = fma(u16_to_f32((ushort)(w & 0xFFFFu)), x[k0], acc);
      }
      if (k0 + 1u < K) {
        acc = fma(u16_to_f32((ushort)(w >> 16)), x[k0 + 1u], acc);
      }
    }
  }
  return acc;
}

inline float dot_row_w8_xe(__global const uchar* W, __global const float* x,
                           uint n, uint N, uint K, uint gs) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = n >> 3;
  const uint lane = n & 7u;
  const uint k_pad = align_up_u32(K, gs);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = k_pad / gs;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 256ul;

  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  float acc = 0.0f;
  for (uint kb = 0; kb < kb32; ++kb) {
    const uint kg = (kb * 32u) / gs;
    const float sc = u16_to_f32(p2[soa_sg8_idx(nb, kg, num_kg, lane)]);
    const ulong base = ((ulong)nb * (ulong)kb32 + (ulong)kb) * 64ul + (ulong)lane;
    float bacc = 0.0f;
    for (uint u = 0; u < 8u; ++u) {
      const uint w = p1[base + (ulong)u * 8ul];
      const uint k0 = kb * 32u + u * 4u;
      if (k0 + 3u < K) {
        bacc = fma((float)(char)(w & 0xFFu), x[k0], bacc);
        bacc = fma((float)(char)((w >> 8) & 0xFFu), x[k0 + 1u], bacc);
        bacc = fma((float)(char)((w >> 16) & 0xFFu), x[k0 + 2u], bacc);
        bacc = fma((float)(char)(w >> 24), x[k0 + 3u], bacc);
      } else {
        for (uint b = 0; b < 4u; ++b) {
          if (k0 + b < K) {
            bacc = fma((float)(char)((w >> (b * 8u)) & 0xFFu), x[k0 + b], bacc);
          }
        }
      }
    }
    acc = fma(sc, bacc, acc);
  }
  return acc;
}

inline float dot_row_w4_xe(__global const uchar* W, __global const float* x,
                           uint n, uint N, uint K, uint gs, uint has_zp) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = n >> 3;
  const uint lane = n & 7u;
  const uint k_pad = align_up_u32(K, gs);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = k_pad / gs;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)num_kg * 16ul;

  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);

  float acc = 0.0f;
  for (uint kb = 0; kb < kb32; ++kb) {
    const uint kg = (kb * 32u) / gs;
    const ulong sidx = soa_sg8_idx(nb, kg, num_kg, lane);
    const ushort sw = p2[sidx];
    const float sc = (has_zp == 2u) ? decode_w4_sw_scale(sw) : u16_to_f32(sw);
    const float zp = (has_zp == 1u) ? u16_to_f32(p3[sidx]) : 0.0f;
    const ulong base = ((ulong)nb * (ulong)kb32 + (ulong)kb) * 32ul + (ulong)lane;
    float qx = 0.0f;
    float sx = 0.0f;
    for (uint u = 0; u < 4u; ++u) {
      const uint w = p1[base + (ulong)u * 8ul];
      const uint k0 = kb * 32u + u * 8u;
      for (uint nib = 0; nib < 8u; ++nib) {
        const uint k = k0 + nib;
        if (k < K) {
          const float xv = x[k];
          const uint q = (w >> (nib * 4u)) & 0xFu;
          qx = fma((float)q, xv, qx);
          sx += xv;
        }
      }
    }
    if (has_zp == 2u) {
      acc = fma(sc, fma(-decode_w4_sw_zero(sw), sx, qx), acc);
    } else if (has_zp) {
      acc = fma(sc, qx, fma(-zp, sx, acc));
    } else {
      acc = fma(sc, qx - 8.0f * sx, acc);
    }
  }
  return acc;
}

inline float dot_row_iq4_xs_xe(__global const uchar* W, __global const float* x,
                               uint n, uint N, uint K) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = n >> 3;
  const uint lane = n & 7u;
  const uint k_pad = (K + 255u) & ~255u;
  const uint kb32 = k_pad >> 5;
  const uint kb256 = k_pad >> 8;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 8ul;

  __global const uint* p1 = (__global const uint*)W;
  __global const char* p2 = (__global const char*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);

  float acc = 0.0f;
  for (uint kb = 0; kb < kb32; ++kb) {
    const float d = u16_to_f32(p3[soa_sg8_idx(nb, kb >> 3, kb256, lane)]);
    const float dl = d * (float)p2[soa_sg8_idx(nb, kb, kb32, lane)];
    const ulong base = ((ulong)nb * (ulong)kb32 + (ulong)kb) * 32ul + (ulong)lane;
    float bacc = 0.0f;
    for (uint u = 0; u < 4u; ++u) {
      const uint w = p1[base + (ulong)u * 8ul];
      const uint k0 = kb * 32u + u * 8u;
      for (uint nib = 0; nib < 8u; ++nib) {
        const uint k = k0 + nib;
        if (k < K) {
          bacc = fma((float)kValuesIQ4NL[(w >> (nib * 4u)) & 0xFu], x[k], bacc);
        }
      }
    }
    acc = fma(dl, bacc, acc);
  }
  return acc;
}

inline float dot_row_q4_k_xe(__global const uchar* W, __global const float* x,
                             uint n, uint N, uint K) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = n >> 3;
  const uint lane = n & 7u;
  const uint k_pad = (K + 255u) & ~255u;
  const uint kb32 = k_pad >> 5;
  const uint kb256 = k_pad >> 8;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 16ul;

  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);
  __global const uint* p3 = (__global const uint*)(W + p1_bytes + p2_bytes);

  float acc = 0.0f;
  for (uint kb = 0; kb < kb32; ++kb) {
    const uint dd = p3[soa_sg8_idx(nb, kb >> 3, kb256, lane)];
    const float d = u16_to_f32((ushort)(dd & 0xFFFFu));
    const float dmin = u16_to_f32((ushort)(dd >> 16));
    const ushort scm = p2[soa_sg8_idx(nb, kb, kb32, lane)];
    const float d_sc = d * (float)(scm & 0xFFu);
    const float dm_m = dmin * (float)(scm >> 8);
    const ulong base = ((ulong)nb * (ulong)kb32 + (ulong)kb) * 32ul + (ulong)lane;
    float qx = 0.0f;
    float sx = 0.0f;
    for (uint u = 0; u < 4u; ++u) {
      const uint w = p1[base + (ulong)u * 8ul];
      const uint k0 = kb * 32u + u * 8u;
      for (uint nib = 0; nib < 8u; ++nib) {
        const uint k = k0 + nib;
        if (k < K) {
          const float xv = x[k];
          qx = fma((float)((w >> (nib * 4u)) & 0xFu), xv, qx);
          sx += xv;
        }
      }
    }
    acc = fma(d_sc, qx, fma(-dm_m, sx, acc));
  }
  return acc;
}

inline float dot_row_q5_k_xe(__global const uchar* W, __global const float* x,
                             uint n, uint N, uint K) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = n >> 3;
  const uint lane = n & 7u;
  const uint k_pad = (K + 255u) & ~255u;
  const uint kb32 = k_pad >> 5;
  const uint kb256 = k_pad >> 8;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 32ul;
  const ulong p3_bytes = (ulong)nb_cnt * (ulong)kb32 * 16ul;

  __global const uint* p1 = (__global const uint*)W;
  __global const uint* p2 = (__global const uint*)(W + p1_bytes);
  __global const ushort* p3 = (__global const ushort*)(W + p1_bytes + p2_bytes);
  __global const uint* p4 = (__global const uint*)(W + p1_bytes + p2_bytes + p3_bytes);

  float acc = 0.0f;
  for (uint kb = 0; kb < kb32; ++kb) {
    const uint dd = p4[soa_sg8_idx(nb, kb >> 3, kb256, lane)];
    const float d = u16_to_f32((ushort)(dd & 0xFFFFu));
    const float dmin = u16_to_f32((ushort)(dd >> 16));
    const ushort scm = p3[soa_sg8_idx(nb, kb, kb32, lane)];
    const float d_sc = d * (float)(scm & 0xFFu);
    const float dm_m = dmin * (float)(scm >> 8);
    const uint hi_w = p2[soa_sg8_idx(nb, kb, kb32, lane)];
    const ulong base = ((ulong)nb * (ulong)kb32 + (ulong)kb) * 32ul + (ulong)lane;
    float qx = 0.0f;
    float sx = 0.0f;
    for (uint u = 0; u < 4u; ++u) {
      const uint w = p1[base + (ulong)u * 8ul];
      const uint k0 = kb * 32u + u * 8u;
      for (uint nib = 0; nib < 8u; ++nib) {
        const uint rem = u * 8u + nib;
        const uint k = k0 + nib;
        if (k < K) {
          const float xv = x[k];
          const uint q = ((w >> (nib * 4u)) & 0xFu) | (((hi_w >> rem) & 1u) << 4);
          qx = fma((float)q, xv, qx);
          sx += xv;
        }
      }
    }
    acc = fma(d_sc, qx, fma(-dm_m, sx, acc));
  }
  return acc;
}

inline float dot_row_q6_k_xe(__global const uchar* W, __global const float* x,
                             uint n, uint N, uint K) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = n >> 3;
  const uint lane = n & 7u;
  const uint k_pad = (K + 255u) & ~255u;
  const uint kb32 = k_pad >> 5;
  const uint kb16 = k_pad >> 4;
  const uint kb256 = k_pad >> 8;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 128ul;
  const ulong p2_bytes = (ulong)nb_cnt * (ulong)kb32 * 64ul;
  const ulong p3_bytes = (ulong)nb_cnt * (ulong)kb16 * 8ul;

  __global const uint* p1 = (__global const uint*)W;
  __global const uint* p2 = (__global const uint*)(W + p1_bytes);
  __global const char* p3 = (__global const char*)(W + p1_bytes + p2_bytes);
  __global const ushort* p4 = (__global const ushort*)(W + p1_bytes + p2_bytes + p3_bytes);

  float acc = 0.0f;
  for (uint kb = 0; kb < kb32; ++kb) {
    const float d = u16_to_f32(p4[soa_sg8_idx(nb, kb >> 3, kb256, lane)]);
    const float dsc0 = d * (float)p3[soa_sg8_idx(nb, kb * 2u, kb16, lane)];
    const float dsc1 = d * (float)p3[soa_sg8_idx(nb, kb * 2u + 1u, kb16, lane)];
    const ulong base_p2 = ((ulong)nb * (ulong)kb32 + (ulong)kb) * 16ul + (ulong)lane;
    const uint c0 = p2[base_p2];
    const uint c1 = p2[base_p2 + 8ul];
    const ulong base_p1 = ((ulong)nb * (ulong)kb32 + (ulong)kb) * 32ul + (ulong)lane;

    float b0 = 0.0f;
    float b1 = 0.0f;
    for (uint u = 0; u < 4u; ++u) {
      const uint w = p1[base_p1 + (ulong)u * 8ul];
      const uint cw = (u < 2u) ? c0 : c1;
      const uint c_base = (u & 1u) * 8u;
      const uint k0 = kb * 32u + u * 8u;
      float tmp = 0.0f;
      for (uint nib = 0; nib < 8u; ++nib) {
        const uint k = k0 + nib;
        if (k < K) {
          const uint lo = (w >> (nib * 4u)) & 0xFu;
          const uint hi = (cw >> ((c_base + nib) * 2u)) & 3u;
          const int q = (int)(lo | (hi << 4)) - 32;
          tmp = fma((float)q, x[k], tmp);
        }
      }
      if (u < 2u) {
        b0 += tmp;
      } else {
        b1 += tmp;
      }
    }
    acc = fma(dsc0, b0, fma(dsc1, b1, acc));
  }
  return acc;
}

// ============================================================================
// ARCJet v2.1 Native Dual-Plane MSB-Aligned VNNI4 Formats: W6_XE (9) & W5_XE (10)
//   - W6_XE: 2 planes ONLY (no Plane 3!).
//       Plane 1: [nb_cnt][K_pad/32][6][8] uint32 (192 B = 3x64 B/tile, 3-into-4).
//                Stores q_s = q - 32 in [-32, +31] left-shifted by 2 -> 4*q_s in int8!
//       Plane 2: [nb_cnt][num_kg][8] ushort (gs in {32, 64}).
//                has_zp == 0: raw FP16 scale, z_s = 0.
//                has_zp == 1: scale-word ZP -> sc = (sw & 0x03FFu) << 5, z_s = (int)(sw >> 10) - 32.
//   - W5_XE: 2 planes ONLY (no Plane 3!).
//       Plane 1: [nb_cnt][K_pad/64][10][8] uint32 (320 B = 5x64 B/K64 super-tile, 2x (4+1) sub-tiles).
//                Stores q_s = q - 16 in [-16, +15] left-shifted by 3 -> 8*q_s in int8!
//       Plane 2: [nb_cnt][num_kg][8] ushort (gs in {32, 64}, K_pad = align_up(K, 64)).
//                has_zp == 0: raw FP16 scale, z_s = 0.
//                has_zp == 1: scale-word ZP -> sc = (sw & 0x07FFu) << 4, z_s = (int)(sw >> 11) - 16.
// ============================================================================

inline int8 unpack_w6_xe_k32(uint4 lo4, uint2 hi2) {
  const uint b0  = lo4.s0 & 0xFCFCFCFCu;
  const uint b1  = lo4.s1 & 0xFCFCFCFCu;
  const uint b2  = lo4.s2 & 0xFCFCFCFCu;
  const uint t01 = ((lo4.s0 << 2) & 0x0C0C0C0Cu) | ((lo4.s1 << 4) & 0x30303030u);
  const uint b3  = bitselect(lo4.s2 << 6, t01, 0x3F3F3F3Fu);

  const uint b4  = lo4.s3 & 0xFCFCFCFCu;
  const uint b5  = hi2.s0 & 0xFCFCFCFCu;
  const uint b6  = hi2.s1 & 0xFCFCFCFCu;
  const uint t45 = ((lo4.s3 << 2) & 0x0C0C0C0Cu) | ((hi2.s0 << 4) & 0x30303030u);
  const uint b7  = bitselect(hi2.s1 << 6, t45, 0x3F3F3F3Fu);
  return as_int8((uint8)(b0, b1, b2, b3, b4, b5, b6, b7));
}

inline int8 unpack_w5_xe_k32(uint4 p, uint q) {
  const uint b0 = p.s0 & 0xF8F8F8F8u;
  const uint b1 = p.s1 & 0xF8F8F8F8u;
  const uint b2 = p.s2 & 0xF8F8F8F8u;
  const uint b3 = p.s3 & 0xF8F8F8F8u;
  const uint b4 = bitselect(p.s0 << 5, (q << 3) & 0x18181818u, 0x1F1F1F1Fu);
  const uint b5 = bitselect(p.s1 << 5, (q << 1) & 0x18181818u, 0x1F1F1F1Fu);
  const uint b6 = bitselect(p.s2 << 5, (q >> 1) & 0x18181818u, 0x1F1F1F1Fu);
  const uint b7 = bitselect(p.s3 << 5, (q >> 3) & 0x18181818u, 0x1F1F1F1Fu);
  return as_int8((uint8)(b0, b1, b2, b3, b4, b5, b6, b7));
}

inline float decode_w6_scale(ushort sw, uint has_zp) {
  return u16_to_f32(has_zp ? (ushort)((sw & 0x03FFu) << 5) : sw);
}

inline int decode_w6_zs(ushort sw, uint has_zp) {
  return has_zp ? ((int)(sw >> 10) - 32) : 0;
}

inline float decode_w5_scale(ushort sw, uint has_zp) {
  return u16_to_f32(has_zp ? (ushort)((sw & 0x07FFu) << 4) : sw);
}

inline int decode_w5_zs(ushort sw, uint has_zp) {
  return has_zp ? ((int)(sw >> 11) - 16) : 0;
}

inline void accum_i8x4_tail(__global const float* x, uint wu, uint k0, uint K,
                            float* qx_io, float* sx_io) {
  float qx = *qx_io;
  float sx = *sx_io;
  if (k0 + 3u < K) {
    const float x0 = x[k0 + 0u];
    const float x1 = x[k0 + 1u];
    const float x2 = x[k0 + 2u];
    const float x3 = x[k0 + 3u];
    qx = fma((float)(char)(wu & 0xFFu), x0, qx);
    qx = fma((float)(char)((wu >> 8) & 0xFFu), x1, qx);
    qx = fma((float)(char)((wu >> 16) & 0xFFu), x2, qx);
    qx = fma((float)(char)(wu >> 24), x3, qx);
    sx += (x0 + x1) + (x2 + x3);
  } else {
    for (uint b = 0u; b < 4u; ++b) {
      const uint k = k0 + b;
      if (k < K) {
        const float xv = x[k];
        qx = fma((float)(char)((wu >> (b * 8u)) & 0xFFu), xv, qx);
        sx += xv;
      }
    }
  }
  *qx_io = qx;
  *sx_io = sx;
}

inline float dot_row_w6_xe(__global const uchar* W, __global const float* x,
                           uint n, uint N, uint K, uint gs, uint has_zp) {
  const uint eff_gs = (gs == 32u || gs == 64u) ? gs : 64u;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = n >> 3;
  const uint lane = n & 7u;
  const uint k_pad = align_up_u32(K, eff_gs);
  const uint kb32 = k_pad >> 5;
  const uint num_kg = k_pad / eff_gs;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb32 * 192ul;

  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  float acc = 0.0f;
  for (uint kb = 0u; kb < kb32; ++kb) {
    const uint kg = (kb * 32u) / eff_gs;
    const ushort sw = p2[soa_sg8_idx(nb, kg, num_kg, lane)];
    const float sc = decode_w6_scale(sw, has_zp);
    const float zs = (float)decode_w6_zs(sw, has_zp);

    const ulong base = ((ulong)nb * (ulong)kb32 + (ulong)kb) * 48ul + (ulong)lane;
    const uint4 lo4 = (uint4)(p1[base + 0ul], p1[base + 8ul], p1[base + 16ul], p1[base + 24ul]);
    const uint2 hi2 = (uint2)(p1[base + 32ul], p1[base + 40ul]);
    const uint8 w = as_uint8(unpack_w6_xe_k32(lo4, hi2));
    const uint kbase = kb * 32u;

    float qx = 0.0f;
    float sx = 0.0f;
    accum_i8x4_tail(x, w.s0, kbase +  0u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s1, kbase +  4u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s2, kbase +  8u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s3, kbase + 12u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s4, kbase + 16u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s5, kbase + 20u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s6, kbase + 24u, K, &qx, &sx);
    accum_i8x4_tail(x, w.s7, kbase + 28u, K, &qx, &sx);
    acc = fma(sc, fma(-zs, sx, 0.25f * qx), acc);
  }
  return acc;
}

inline float dot_row_w5_xe(__global const uchar* W, __global const float* x,
                           uint n, uint N, uint K, uint gs, uint has_zp) {
  const uint eff_gs = (gs == 32u || gs == 64u) ? gs : 64u;
  const uint nb_cnt = (N + 7u) >> 3;
  const uint nb = n >> 3;
  const uint lane = n & 7u;
  const uint k_pad = align_up_u32(K, 64u);
  const uint kb64 = k_pad >> 6;
  const uint num_kg = k_pad / eff_gs;
  const ulong p1_bytes = (ulong)nb_cnt * (ulong)kb64 * 320ul;

  __global const uint* p1 = (__global const uint*)W;
  __global const ushort* p2 = (__global const ushort*)(W + p1_bytes);

  float acc = 0.0f;
  for (uint k64 = 0u; k64 < kb64; ++k64) {
    const ulong base = ((ulong)nb * (ulong)kb64 + (ulong)k64) * 80ul + (ulong)lane;
    for (uint sub = 0u; sub < 2u; ++sub) {
      const uint kb = k64 * 2u + sub;
      const uint kg = (kb * 32u) / eff_gs;
      const ushort sw = p2[soa_sg8_idx(nb, kg, num_kg, lane)];
      const float sc = decode_w5_scale(sw, has_zp);
      const float zs = (float)decode_w5_zs(sw, has_zp);

      const ulong sb = base + (ulong)(sub * 40u);
      const uint4 pv = (uint4)(p1[sb + 0ul], p1[sb + 8ul], p1[sb + 16ul], p1[sb + 24ul]);
      const uint qv = p1[sb + 32ul];
      const uint8 w = as_uint8(unpack_w5_xe_k32(pv, qv));
      const uint kbase = kb * 32u;

      float qx = 0.0f;
      float sx = 0.0f;
      accum_i8x4_tail(x, w.s0, kbase +  0u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s1, kbase +  4u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s2, kbase +  8u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s3, kbase + 12u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s4, kbase + 16u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s5, kbase + 20u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s6, kbase + 24u, K, &qx, &sx);
      accum_i8x4_tail(x, w.s7, kbase + 28u, K, &qx, &sx);
      acc = fma(sc, fma(-zs, sx, 0.125f * qx), acc);
    }
  }
  return acc;
}

#endif  // ARCJET_XE_QUANT_DEQUANT_H
