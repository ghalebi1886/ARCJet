#pragma once

// Single-source algebraic trellis codec definitions for SG=8 Xe-LPG+ / XMX (`arl-h`).
// Shared between C++20 host encoder/dispatcher (`include/arcjet/xt_tables.h`) and OpenCL C 3.0
// GPU kernels (`xe_xt_ops.cl`, `xe_xt_viterbi_enc.cl`) so polynomial definitions, ring geometry,
// and unit-variance scale multipliers (`u / sd`) never drift (fixing audit_p1.md Bug C3).

#define XT_RATE_XT25 0u
#define XT_RATE_XT30 1u
#define XT_RATE_XT40 2u
#define XT_RATE_XT50 3u
#define XT_RATE_COUNT 4u

#define XT_BAND_ROWS 8u
#define XT_TILE_COLS 32u
#define XT_BAND_ALIGN_BYTES 64u

// Optimal Gaussian scale multipliers `u` on N(0, 1).
#define XT25_OPT_U 1.150f
#define XT30_OPT_U 1.180f
#define XT40_OPT_U 1.330f
#define XT50_OPT_U 1.500f

// Exact trellis output variances E[(level - zp)^2] over all uniform payload bit assignments:
//   XT2.5: 21/2  = 10.5   -> sd = sqrt(10.5)  = 3.2403703492039302
//   XT3.0: 21/2  = 10.5   -> sd = sqrt(10.5)  = 3.2403703492039302
//   XT4.0: 85/2  = 42.5   -> sd = sqrt(42.5)  = 6.5192024052026492
//   XT5.0: 343/2 = 171.5  -> sd = sqrt(171.5) = 13.095800853708795
// Unit-variance code scales `c_unit = u / sd` (audit_p1.md C3: XT5.0 is 0.114540532, NOT 0.1149!).
#define XT25_C_UNIT 0.354897705f
#define XT30_C_UNIT 0.364155906f
#define XT40_C_UNIT 0.204012687f
#define XT50_C_UNIT 0.114540532f

#ifdef __cplusplus

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

#include "arcjet/types.h"

namespace arcjet::xt {

inline constexpr uint32_t kXtBandRows = XT_BAND_ROWS;
inline constexpr uint32_t kXtTileCols = XT_TILE_COLS;
inline constexpr uint64_t kXtBandAlignBytes = XT_BAND_ALIGN_BYTES;
inline constexpr uint32_t kXtMaxRows = 0xFFFFFFF0u;
inline constexpr uint32_t kXtMaxCols = (1u << 24);

inline uint16_t xt_f32_to_f16_rne(float f) noexcept {
  uint32_t x = 0u;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t abs_x = x & 0x7FFFFFFFu;
  if (abs_x >= 0x7F800000u) {
    return static_cast<uint16_t>(sign | ((abs_x > 0x7F800000u) ? 0x7E00u : 0x7C00u));
  }
  if (abs_x < 0x33000000u) return static_cast<uint16_t>(sign);
  const int exp = static_cast<int>((abs_x >> 23) & 0xFFu) - 127 + 15;
  if (exp > 30) return static_cast<uint16_t>(sign | 0x7C00u);
  const uint32_t mant = (abs_x & 0x007FFFFFu) | 0x00800000u;
  if (exp <= 0) {
    const int shift = 14 - exp;
    if (shift > 24) return static_cast<uint16_t>(sign);
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t q = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    const uint32_t round_up = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(sign | (q + round_up));
  }
  const uint32_t q = (mant >> 13) & 0x3FFu;
  const uint32_t rem = mant & 0x1FFFu;
  const uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) ? 1u : 0u;
  uint32_t h = (static_cast<uint32_t>(exp) << 10) + q + round_up;
  if (h >= 0x7C00u) h = 0x7C00u;
  return static_cast<uint16_t>(sign | h);
}

inline float xt_f16_to_f32_exact(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      int e = -14;
      uint32_t m = mant;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

enum class XtRate : uint8_t {
  XT25 = XT_RATE_XT25,
  XT30 = XT_RATE_XT30,
  XT40 = XT_RATE_XT40,
  XT50 = XT_RATE_XT50,
};

/// One `(payload_dword, signed_bit_rotation)` term inside a masked XOR field of an XT code.
/// Note: `rot` keeps the exact signed shift in `[-7, +8]` so unwrapped cylinder trellis
/// construction (`divmod(q - rot, lane_bits)`) matches `xt_probe.py` bit-for-bit, while 32-bit
/// SWAR `rotl32` wraps `rot` modulo 32 (`static_cast<uint32_t>(rot) & 31u`).
struct XtXorTerm {
  uint8_t dword = 0;
  int8_t rot = 0;
};

/// Masked XOR field: `(XOR_{i < num_terms} rotl32(X[terms[i].dword], terms[i].rot)) & rep(mask)`.
struct XtFieldSpec {
  uint8_t mask = 0;
  uint8_t num_terms = 0;
  std::array<XtXorTerm, 4> terms{};
};

/// Complete single-source algebraic specification for one `XtRate`.
struct XtRateSpec {
  XtRate rate = XtRate::XT30;
  const char* name = "";
  uint8_t q_dwords = 0;          // Payload uint32 dwords per lane per ring (Q in {3, 4, 5})
  uint8_t p_dwords = 0;          // Decoded output uint32 dwords per lane per ring (P in {4, 8})
  uint8_t lane_bits = 0;         // Bits per decoded lane in output dword (4 for s4, 8 for s8)
  uint8_t lanes_per_dword = 0;   // 32 / lane_bits (8 for s4, 4 for s8)
  uint16_t ring_cols = 0;        // Columns per ring T = P * (32 / lane_bits) (64 for XT25, 32 else)
  uint8_t tiles_per_ring = 0;    // 32-column DPAS tiles per ring (2 for XT25, 1 else)
  uint8_t pass_tiles = 0;        // 64 B-aligned 2-ring pass width in 32-col tiles (4 for XT25, 2 else)
  uint16_t ring_bytes = 0;       // Bytes per 8-row ring = Q * 8 * 4 (160, 96, 128, 160)
  int8_t zero_point = 0;         // Unsigned sum(mask)/2 subtracted by zero-centered s4/s8 unpacker
  double bits_per_weight = 0.0;  // Payload bits per weight = 32 * Q / T
  double opt_u = 0.0;            // Optimal scale multiplier on unit Gaussian N(0, 1)
  double exact_var = 0.0;        // Exact variance E[(level - zp)^2] across uniform trellis edges
  double sd = 0.0;               // sqrt(exact_var)
  double c_unit = 0.0;           // Exact unit-variance scale factor opt_u / sd
  std::array<std::array<XtFieldSpec, 2>, 8> phases{};
};

inline constexpr std::array<XtRateSpec, XT_RATE_COUNT> kXtRateSpecs = {{
    // XT2.5: Q=5 -> P=8, 4-bit lanes, ring 8x64 = 160 B, var = 21/2 = 10.5
    XtRateSpec{
        XtRate::XT25,
        "XT2.5",
        5,
        8,
        4,
        8,
        64,
        2,
        4,
        160,
        7,
        2.5,
        1.150,
        10.5,
        3.2403703492039302,
        1.150 / 3.2403703492039302,
        {{
            {{XtFieldSpec{7, 2, {{{0, -1}, {1, 0}}}}, XtFieldSpec{7, 2, {{{0, 0}, {0, 1}}}}}},
            {{XtFieldSpec{7, 2, {{{1, 0}, {4, 2}}}}, XtFieldSpec{7, 2, {{{0, 1}, {1, -1}}}}}},
            {{XtFieldSpec{7, 2, {{{1, 0}, {3, 0}}}},
              XtFieldSpec{7, 3, {{{1, -1}, {1, 0}, {4, 2}}}}}},
            {{XtFieldSpec{7, 2, {{{1, -2}, {2, -1}}}}, XtFieldSpec{7, 2, {{{2, -1}, {4, 2}}}}}},
            {{XtFieldSpec{7, 1, {{{2, -1}}}}, XtFieldSpec{7, 2, {{{2, -2}, {3, 0}}}}}},
            {{XtFieldSpec{7, 2, {{{3, 0}, {4, 0}}}}, XtFieldSpec{7, 2, {{{2, -1}, {3, -1}}}}}},
            {{XtFieldSpec{7, 3, {{{3, -1}, {3, 0}, {4, 0}}}},
              XtFieldSpec{7, 2, {{{3, -2}, {3, 0}}}}}},
            {{XtFieldSpec{7, 3, {{{0, -5}, {3, -1}, {4, 0}}}},
              XtFieldSpec{7, 2, {{{0, -3}, {4, 0}}}}}},
        }},
    },
    // XT3.0: Q=3 -> P=4, 4-bit lanes, ring 8x32 = 96 B, var = 21/2 = 10.5
    XtRateSpec{
        XtRate::XT30,
        "XT3.0",
        3,
        4,
        4,
        8,
        32,
        1,
        2,
        96,
        7,
        3.0,
        1.180,
        10.5,
        3.2403703492039302,
        1.180 / 3.2403703492039302,
        {{
            {{XtFieldSpec{7, 2, {{{0, 4}, {1, 1}}}}, XtFieldSpec{7, 2, {{{0, 3}, {1, 2}}}}}},
            {{XtFieldSpec{7, 4, {{{0, 1}, {1, 0}, {1, 3}, {2, 1}}}},
              XtFieldSpec{7, 1, {{{1, 2}}}}}},
            {{XtFieldSpec{7, 1, {{{2, -1}}}}, XtFieldSpec{7, 2, {{{1, 0}, {1, 3}}}}}},
            {{XtFieldSpec{7, 2, {{{0, -3}, {1, 3}}}}, XtFieldSpec{7, 2, {{{0, 0}, {1, 2}}}}}},
        }},
    },
    // XT4.0: Q=4 -> P=8, 8-bit lanes, ring 8x32 = 128 B, var = 85/2 = 42.5
    XtRateSpec{
        XtRate::XT40,
        "XT4.0",
        4,
        8,
        8,
        4,
        32,
        1,
        2,
        128,
        15,
        4.0,
        1.330,
        42.5,
        6.5192024052026492,
        1.330 / 6.5192024052026492,
        {{
            {{XtFieldSpec{15, 1, {{{0, -3}}}}, XtFieldSpec{15, 2, {{{3, 4}, {3, 8}}}}}},
            {{XtFieldSpec{15, 2, {{{0, 0}, {3, 4}}}}, XtFieldSpec{15, 2, {{{0, -4}, {0, -3}}}}}},
            {{XtFieldSpec{15, 1, {{{0, 0}}}}, XtFieldSpec{15, 2, {{{0, -4}, {1, 0}}}}}},
            {{XtFieldSpec{15, 3, {{{0, -4}, {1, -1}, {1, 0}}}},
              XtFieldSpec{15, 2, {{{1, -4}, {1, 0}}}}}},
            {{XtFieldSpec{15, 1, {{{1, 0}}}}, XtFieldSpec{15, 2, {{{1, -3}, {2, -4}}}}}},
            {{XtFieldSpec{15, 2, {{{2, -2}, {2, -1}}}}, XtFieldSpec{15, 1, {{{2, -5}}}}}},
            {{XtFieldSpec{15, 1, {{{2, -1}}}}, XtFieldSpec{15, 2, {{{1, -1}, {3, 0}}}}}},
            {{XtFieldSpec{15, 2, {{{2, -1}, {3, -5}}}}, XtFieldSpec{15, 1, {{{3, -2}}}}}},
        }},
    },
    // XT5.0: Q=5 -> P=8, 8-bit lanes, ring 8x32 = 160 B, var = 343/2 = 171.5
    XtRateSpec{
        XtRate::XT50,
        "XT5.0",
        5,
        8,
        8,
        4,
        32,
        1,
        2,
        160,
        31,
        5.0,
        1.500,
        171.5,
        13.095800853708795,
        1.500 / 13.095800853708795,
        {{
            {{XtFieldSpec{31, 2, {{{0, -1}, {4, 7}}}}, XtFieldSpec{31, 1, {{{0, -2}}}}}},
            {{XtFieldSpec{31, 2, {{{4, 4}, {4, 5}}}}, XtFieldSpec{31, 2, {{{0, 1}, {4, 5}}}}}},
            {{XtFieldSpec{31, 1, {{{1, 1}}}}, XtFieldSpec{31, 1, {{{0, 1}}}}}},
            {{XtFieldSpec{31, 1, {{{2, -3}}}}, XtFieldSpec{31, 2, {{{1, 0}, {1, 1}}}}}},
            {{XtFieldSpec{31, 2, {{{1, -3}, {2, -3}}}}, XtFieldSpec{31, 2, {{{2, -4}, {2, -3}}}}}},
            {{XtFieldSpec{31, 1, {{{3, -5}}}}, XtFieldSpec{31, 1, {{{2, -1}}}}}},
            {{XtFieldSpec{31, 1, {{{3, -7}}}}, XtFieldSpec{31, 1, {{{3, -3}}}}}},
            {{XtFieldSpec{31, 2, {{{3, -5}, {4, -1}}}}, XtFieldSpec{31, 1, {{{4, 0}}}}}},
        }},
    },
}};

constexpr const XtRateSpec& xt_rate_spec(XtRate r) noexcept {
  const uint32_t idx = static_cast<uint32_t>(r);
  return kXtRateSpecs[idx < XT_RATE_COUNT ? idx : XT_RATE_XT30];
}

constexpr uint64_t xt_align_up(uint64_t v, uint64_t align) noexcept {
  return (v + align - 1ULL) & ~(align - 1ULL);
}

constexpr uint32_t xt_rotl32(uint32_t x, int8_t r) noexcept {
  const uint32_t s = static_cast<uint32_t>(static_cast<int32_t>(r)) & 31u;
  return (s == 0u) ? x : ((x << s) | (x >> (32u - s)));
}

/// Parses `"XT2.5"` / `"XT25"`, `"XT3.0"` / `"XT30"`, `"XT4.0"` / `"XT40"`, `"XT5.0"` / `"XT50"`.
inline Result<XtRate> parse_xt_rate(std::string_view sv) {
  if (sv == "XT2.5" || sv == "XT25" || sv == "xt2.5" || sv == "xt25") {
    return Result<XtRate>::Ok(XtRate::XT25);
  }
  if (sv == "XT3.0" || sv == "XT30" || sv == "xt3.0" || sv == "xt30") {
    return Result<XtRate>::Ok(XtRate::XT30);
  }
  if (sv == "XT4.0" || sv == "XT40" || sv == "xt4.0" || sv == "xt40") {
    return Result<XtRate>::Ok(XtRate::XT40);
  }
  if (sv == "XT5.0" || sv == "XT50" || sv == "xt5.0" || sv == "xt50") {
    return Result<XtRate>::Ok(XtRate::XT50);
  }
  return Result<XtRate>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Unknown XT rate '" + std::string(sv) + "'");
}

/// Column rate plan for an `[N, K]` matrix: either uniform (`cols_b == 0`) or a 2-segment split
/// (`[0, k_split)` encoded at `rate_a` and `[k_split, cols)` encoded at `rate_b`, e.g.,
/// `XT4.5 = XT4.0 + XT5.0` or `XT2.75 = XT2.5 + XT3.0`).
///
/// Binary layout for `[rows, cols]` (`num_bands = (rows + 7) / 8`, `rows_padded = num_bands * 8`):
///   1. Payload plane (`0 .. scales_offset_bytes(rows)`):
///      `num_bands` consecutive 64 B-aligned bands, each `band_stride_bytes()` bytes:
///        - `rings_a()` rings of `rate_a` (`rings_a * Q_a * 8` little-endian `uint32_t` words)
///        - `rings_b()` rings of `rate_b` (`rings_b * Q_b * 8` little-endian `uint32_t` words)
///        - zero-padded to `64` bytes (`band_stride_u32()` `uint32_t` words, multiple of 16).
///   2. Row scale plane (`scales_offset_bytes(rows) .. total_packed_bytes(rows)`):
///      `rows_padded` IEEE-754 FP16 unit-variance row scales `S[0 .. rows_padded - 1]`
///      (`w_hat[r, k] = f16_to_f32(S[r]) * c_unit(rate_of(k)) * signed_level[r, k]`),
///      zero-padded to `64` bytes so multi-expert arrays remain 64 B-aligned.
struct XtColumnPlan {
  uint32_t cols = 0;
  uint32_t k_split = 0;  // Segment A covers [0, k_split); Segment B covers [k_split, cols)
  XtRate rate_a = XtRate::XT30;
  XtRate rate_b = XtRate::XT30;

  constexpr bool is_split() const noexcept { return k_split < cols && rate_a != rate_b; }
  constexpr uint32_t cols_a() const noexcept { return k_split; }
  constexpr uint32_t cols_b() const noexcept { return cols - k_split; }
  constexpr uint32_t tiles_a() const noexcept { return k_split / kXtTileCols; }
  constexpr uint32_t tiles_b() const noexcept { return (cols - k_split) / kXtTileCols; }
  constexpr uint32_t total_tiles() const noexcept { return cols / kXtTileCols; }

  constexpr uint32_t rings_a() const noexcept {
    return k_split / xt_rate_spec(rate_a).ring_cols;
  }
  constexpr uint32_t rings_b() const noexcept {
    return (cols - k_split) / xt_rate_spec(rate_b).ring_cols;
  }

  constexpr uint64_t seg_b_offset_u32_64() const noexcept {
    return static_cast<uint64_t>(rings_a()) *
           static_cast<uint64_t>(xt_rate_spec(rate_a).q_dwords) * kXtBandRows;
  }

  constexpr uint64_t raw_band_u32_64() const noexcept {
    return seg_b_offset_u32_64() +
           static_cast<uint64_t>(rings_b()) *
               static_cast<uint64_t>(xt_rate_spec(rate_b).q_dwords) * kXtBandRows;
  }

  constexpr uint64_t band_stride_u32_64() const noexcept {
    return xt_align_up(raw_band_u32_64(), 16ULL);
  }

  constexpr uint32_t seg_b_offset_u32() const noexcept {
    return static_cast<uint32_t>(seg_b_offset_u32_64());
  }

  constexpr uint32_t raw_band_u32() const noexcept {
    return static_cast<uint32_t>(raw_band_u32_64());
  }

  constexpr uint32_t band_stride_u32() const noexcept {
    return static_cast<uint32_t>(band_stride_u32_64());
  }

  constexpr uint64_t band_stride_bytes() const noexcept {
    return band_stride_u32_64() * sizeof(uint32_t);
  }

  static constexpr uint32_t num_bands(uint32_t rows) noexcept {
    return static_cast<uint32_t>((static_cast<uint64_t>(rows) + kXtBandRows - 1ULL) / kXtBandRows);
  }

  static constexpr uint64_t padded_rows(uint32_t rows) noexcept {
    return static_cast<uint64_t>(num_bands(rows)) * kXtBandRows;
  }

  constexpr uint64_t scales_offset_bytes(uint32_t rows) const noexcept {
    return static_cast<uint64_t>(num_bands(rows)) * band_stride_bytes();
  }

  constexpr uint64_t total_packed_bytes(uint32_t rows) const noexcept {
    const uint64_t sc_bytes = padded_rows(rows) * sizeof(uint16_t);
    return xt_align_up(scales_offset_bytes(rows) + sc_bytes, kXtBandAlignBytes);
  }

  /// True effective bits per weight (including the 16-bit per-row scale across `cols` weights).
  constexpr double effective_bpw() const noexcept {
    if (cols == 0u) return 0.0;
    const double payload_bits =
        static_cast<double>(cols_a()) * xt_rate_spec(rate_a).bits_per_weight +
        static_cast<double>(cols_b()) * xt_rate_spec(rate_b).bits_per_weight;
    return (payload_bits + 16.0) / static_cast<double>(cols);
  }

  constexpr bool valid() const noexcept {
    if (cols == 0u || cols > kXtMaxCols || k_split == 0u || k_split > cols) return false;
    const auto& sa = xt_rate_spec(rate_a);
    const auto& sb = xt_rate_spec(rate_b);
    if ((k_split % sa.ring_cols) != 0u) return false;
    if (((cols - k_split) % sb.ring_cols) != 0u) return false;
    return band_stride_u32_64() <= (static_cast<uint64_t>(UINT32_MAX) / sizeof(uint32_t));
  }

  constexpr bool matrix_dims_valid(uint32_t rows) const noexcept {
    if (rows == 0u || rows > kXtMaxRows || !valid()) return false;
    const uint64_t max_elems =
        static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / (2ULL * sizeof(float));
    const uint64_t elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    if (elems == 0ULL || elems > max_elems) return false;
    const uint64_t nb = num_bands(rows);
    const uint64_t bstride = band_stride_bytes();
    if (bstride == 0ULL || nb > (UINT64_MAX / 2ULL) / bstride) return false;
    const uint64_t sc_off = nb * bstride;
    const uint64_t sc_bytes = padded_rows(rows) * sizeof(uint16_t);
    if (sc_off > UINT64_MAX - sc_bytes - kXtBandAlignBytes) return false;
    const uint64_t tot = xt_align_up(sc_off + sc_bytes, kXtBandAlignBytes);
    return tot <= static_cast<uint64_t>(std::numeric_limits<size_t>::max());
  }

  static Result<XtColumnPlan> make_single(uint32_t cols, XtRate rate) {
    const auto& sp = xt_rate_spec(rate);
    if (cols == 0u || (cols % sp.ring_cols) != 0u) {
      return Result<XtColumnPlan>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "XtColumnPlan::make_single: cols must be a positive multiple of ring_cols");
    }
    return Result<XtColumnPlan>::Ok(XtColumnPlan{cols, cols, rate, rate});
  }

  /// Matches `xt_probe.py::make_plan(K, "A+B:frac_b")`: first `(1 - frac_b)` columns use `rate_a`,
  /// last `frac_b` columns use `rate_b`, snapped to `g = max(ring_cols(a), ring_cols(b))`.
  static Result<XtColumnPlan> make_split(uint32_t cols,
                                         XtRate rate_a,
                                         XtRate rate_b,
                                         double frac_b) {
    if (cols == 0u || !(frac_b >= 0.0 && frac_b <= 1.0)) {
      return Result<XtColumnPlan>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "XtColumnPlan::make_split: invalid cols or frac_b");
    }
    if (frac_b == 0.0 || rate_a == rate_b) return make_single(cols, rate_a);
    if (frac_b == 1.0) return make_single(cols, rate_b);

    const uint32_t ta = xt_rate_spec(rate_a).ring_cols;
    const uint32_t tb = xt_rate_spec(rate_b).ring_cols;
    const uint32_t g = (ta > tb) ? ta : tb;
    if ((cols % g) != 0u) {
      return Result<XtColumnPlan>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "XtColumnPlan::make_split: cols must be divisible by max(ring_cols_a, ring_cols_b)");
    }
    const uint32_t hi =
        static_cast<uint32_t>(std::llround(static_cast<double>(cols) * frac_b / g)) * g;
    if (hi == 0u) return make_single(cols, rate_a);
    if (hi >= cols) return make_single(cols, rate_b);
    XtColumnPlan plan{cols, cols - hi, rate_a, rate_b};
    if (!plan.valid()) {
      return Result<XtColumnPlan>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "XtColumnPlan::make_split: unaligned split");
    }
    return Result<XtColumnPlan>::Ok(plan);
  }

  /// Parses `"XT3.0"`, `"XT4.5"` (`XT4.0+XT5.0:0.5`), `"XT2.75"` (`XT2.5+XT3.0:0.5`), or
  /// general `"<rateA>+<rateB>:<fracB>"` (e.g. `"XT4.0+XT5.0:0.25"`).
  static Result<XtColumnPlan> parse(uint32_t cols, std::string_view spec) {
    if (spec == "XT4.5" || spec == "XT45" || spec == "xt4.5" || spec == "xt45") {
      return make_split(cols, XtRate::XT40, XtRate::XT50, 0.5);
    }
    if (spec == "XT2.75" || spec == "XT275" || spec == "xt2.75" || spec == "xt275") {
      return make_split(cols, XtRate::XT25, XtRate::XT30, 0.5);
    }
    if (spec == "XT3.5" || spec == "XT35" || spec == "xt3.5" || spec == "xt35") {
      return make_split(cols, XtRate::XT30, XtRate::XT40, 0.5);
    }
    const size_t plus_pos = spec.find('+');
    if (plus_pos == std::string_view::npos) {
      auto r = parse_xt_rate(spec);
      if (!r.ok()) return Result<XtColumnPlan>::Err(r.error(), r.message());
      return make_single(cols, r.value());
    }
    const size_t colon_pos = spec.find(':', plus_pos + 1u);
    if (colon_pos == std::string_view::npos) {
      return Result<XtColumnPlan>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "XtColumnPlan::parse: split spec missing ':<frac>'");
    }
    auto ra = parse_xt_rate(spec.substr(0u, plus_pos));
    if (!ra.ok()) return Result<XtColumnPlan>::Err(ra.error(), ra.message());
    auto rb = parse_xt_rate(spec.substr(plus_pos + 1u, colon_pos - plus_pos - 1u));
    if (!rb.ok()) return Result<XtColumnPlan>::Err(rb.error(), rb.message());

    const std::string frac_str(spec.substr(colon_pos + 1u));
    char* end = nullptr;
    const double frac = std::strtod(frac_str.c_str(), &end);
    if (end == frac_str.c_str() || *end != '\0') {
      return Result<XtColumnPlan>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "XtColumnPlan::parse: invalid split fraction");
    }
    return make_split(cols, ra.value(), rb.value(), frac);
  }
};

}  // namespace arcjet::xt

#endif  // __cplusplus
