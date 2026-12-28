#include "arcjet/repack_xe.h"
#include "arcjet/format_io.h"
#include "arcjet/kquant_xe.h"
#include "arcjet/ldlq.h"
#include "arcjet/safetensors_reader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace arcjet::pack {

namespace {

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
  out = a * b;
  return true;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a > std::numeric_limits<uint64_t>::max() - b) return false;
  out = a + b;
  return true;
}

bool checked_align_up_u64(uint64_t val, uint64_t align, uint64_t& out) noexcept {
  if (align == 0 || (align & (align - 1ULL)) != 0) return false;
  if (val > std::numeric_limits<uint64_t>::max() - (align - 1ULL)) return false;
  out = (val + align - 1ULL) & ~(align - 1ULL);
  return true;
}

constexpr int8_t kValuesIq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

void decode_q4k_scales(const uint8_t scales[12], uint8_t out_sc[8], uint8_t out_m[8]) noexcept {
  for (int j = 0; j < 4; ++j) {
    out_sc[j] = scales[j] & 63u;
    out_m[j] = scales[j + 4] & 63u;
  }
  for (int j = 4; j < 8; ++j) {
    out_sc[j] = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
    out_m[j] = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
  }
}

uint16_t read_u16_le(const uint8_t* p) noexcept {
  uint16_t v = 0;
  std::memcpy(&v, p, 2);
  return v;
}

uint32_t read_u32_le(const uint8_t* p) noexcept {
  uint32_t v = 0;
  std::memcpy(&v, p, 4);
  return v;
}

/// Writes a 4-bit nibble `val` (0..15) at `(n, k)` into SG=8 interleaved Plane 1:
/// `[N_pad/8, K_pad/32, 4, 8]` uint32_t.
inline void write_sg8_nibble(uint32_t* plane1,
                             uint64_t k_blocks_32,
                             uint64_t n,
                             uint64_t k,
                             uint8_t val) noexcept {
  const uint64_t nb = n >> 3;
  const uint64_t lane = n & 7ULL;
  const uint64_t kb = k >> 5;
  const uint64_t rem = k & 31ULL;
  const uint64_t u = rem >> 3;      // 0..3
  const uint64_t nib = rem & 7ULL;  // 0..7
  const size_t widx = static_cast<size_t>((nb * k_blocks_32 + kb) * 32ULL + u * 8ULL + lane);
  plane1[widx] |= (static_cast<uint32_t>(val & 0x0Fu) << (nib * 4ULL));
}

/// Reads a 4-bit nibble (0..15) from SG=8 interleaved Plane 1 at `(n, k)` (alignment-safe).
inline uint8_t read_sg8_nibble(const uint8_t* plane1,
                               uint64_t k_blocks_32,
                               uint64_t n,
                               uint64_t k) noexcept {
  const uint64_t nb = n >> 3;
  const uint64_t lane = n & 7ULL;
  const uint64_t kb = k >> 5;
  const uint64_t rem = k & 31ULL;
  const uint64_t u = rem >> 3;
  const uint64_t nib = rem & 7ULL;
  const size_t widx = static_cast<size_t>((nb * k_blocks_32 + kb) * 32ULL + u * 8ULL + lane);
  return static_cast<uint8_t>((read_u32_le(plane1 + widx * 4) >> (nib * 4ULL)) & 0x0Fu);
}

inline size_t soa_sg8_idx(uint64_t nb, uint64_t kg, uint64_t num_kg, uint64_t lane) noexcept {
  return static_cast<size_t>((nb * num_kg + kg) * 8ULL + lane);
}

inline size_t vnni4_word_idx(uint64_t nb,
                             uint64_t kb,
                             uint64_t k_blocks_32,
                             uint64_t u,
                             uint64_t lane) noexcept {
  return static_cast<size_t>((nb * k_blocks_32 + kb) * 64ULL + u * 8ULL + lane);
}

inline size_t vnni2_word_idx(uint64_t nb,
                             uint64_t kb,
                             uint64_t k_blocks_16,
                             uint64_t u,
                             uint64_t lane) noexcept {
  return static_cast<size_t>((nb * k_blocks_16 + kb) * 64ULL + u * 8ULL + lane);
}

constexpr uint16_t kFp16MaxFiniteBits = 0x7BFFu;
constexpr uint16_t kFp16MinNormalBits = 0x0400u;  // 2^-14 = 6.103515625e-5
constexpr float kFp16MinNormalF32 = 6.103515625e-5f;

inline int32_t rint_clamp_i32(float v, int32_t lo, int32_t hi) noexcept {
  if (!(v > static_cast<float>(lo))) return lo;
  if (!(v < static_cast<float>(hi))) return hi;
  return std::clamp(static_cast<int32_t>(std::nearbyintf(v)), lo, hi);
}

inline bool decode_w8_container_mode(W8ContainerMode mode,
                                     bool& is_zp,
                                     int& bits,
                                     uint16_t& group_size) noexcept {
  switch (mode) {
    case W8ContainerMode::W4_ZP_G32:  is_zp = true;  bits = 4; group_size = 32; return true;
    case W8ContainerMode::W4_ZP_G64:  is_zp = true;  bits = 4; group_size = 64; return true;
    case W8ContainerMode::W5_ZP_G32:  is_zp = true;  bits = 5; group_size = 32; return true;
    case W8ContainerMode::W5_ZP_G64:  is_zp = true;  bits = 5; group_size = 64; return true;
    case W8ContainerMode::W6_ZP_G32:  is_zp = true;  bits = 6; group_size = 32; return true;
    case W8ContainerMode::W6_ZP_G64:  is_zp = true;  bits = 6; group_size = 64; return true;
    case W8ContainerMode::W4_SYM_G32: is_zp = false; bits = 4; group_size = 32; return true;
    case W8ContainerMode::W4_SYM_G64: is_zp = false; bits = 4; group_size = 64; return true;
    case W8ContainerMode::W5_SYM_G32: is_zp = false; bits = 5; group_size = 32; return true;
    case W8ContainerMode::W5_SYM_G64: is_zp = false; bits = 5; group_size = 64; return true;
    case W8ContainerMode::W6_SYM_G32: is_zp = false; bits = 6; group_size = 32; return true;
    case W8ContainerMode::W6_SYM_G64: is_zp = false; bits = 6; group_size = 64; return true;
    case W8ContainerMode::NONE:
    default:
      return false;
  }
}

/// Shared 72-point scale-word ZP search (guarantees 0.0f bit-exact parity between
/// `W8_XE`-container probe modes and native 2-plane `W6_XE` / `W5_XE`).
void search_scale_word_zp_group(int bits,
                                uint16_t group_size,
                                uint32_t valid_len,
                                const float* x,
                                const double* grp_wt,
                                bool use_grp_wt,
                                const float* alphas,
                                int num_trials,
                                bool no_subnormal,
                                uint16_t& best_word_out,
                                uint16_t& final_s16_out,
                                int32_t& final_z_out,
                                int32_t* q_final_out) noexcept {
  const int32_t top = (1 << bits) - 1;
  float mn = 0.0f;
  float mx = 0.0f;
  for (uint32_t i = 0; i < valid_len; ++i) {
    mn = std::min(mn, x[i]);
    mx = std::max(mx, x[i]);
  }

  int32_t xi[128];
  uint16_t best_word = 0;
  if (valid_len > 0u && (mx > 0.0f || mn < 0.0f)) {
    const float base = std::max((mx - mn) / static_cast<float>(top), 1e-7f);
    double best_err = std::numeric_limits<double>::infinity();
    uint16_t prev_s16 = 0xFFFFu;

    for (int t = 0; t < num_trials; ++t) {
      uint16_t dummy_w = 0;
      uint16_t s16 = 0;
      (void)scale_word_encode(alphas[t] * base, 0, bits, no_subnormal, dummy_w, s16);
      if (s16 == prev_s16) continue;
      prev_s16 = s16;

      const float s = fp16_to_f32(s16);
      const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
      for (uint32_t i = 0; i < valid_len; ++i) {
        xi[i] = rint_clamp_i32(x[i] * inv, -top, top);
      }
      const int32_t z0 = rint_clamp_i32(-mn * inv, 0, top);
      for (int32_t dt = -1; dt <= 1; ++dt) {
        const int32_t z = std::clamp(z0 + dt, 0, top);
        const int32_t q_lo = -z;
        const int32_t q_hi = top - z;
        double err = 0.0;
        if (use_grp_wt) {
          for (uint32_t i = 0; i < valid_len; ++i) {
            const int32_t q = std::clamp(xi[i], q_lo, q_hi);
            const double diff =
                static_cast<double>(x[i]) - static_cast<double>(q) * static_cast<double>(s);
            err += grp_wt[i] * diff * diff;
          }
        } else {
          for (uint32_t i = 0; i < valid_len; ++i) {
            const int32_t q = std::clamp(xi[i], q_lo, q_hi);
            const double diff =
                static_cast<double>(x[i]) - static_cast<double>(q) * static_cast<double>(s);
            err += diff * diff;
          }
        }
        if (err < best_err) {
          best_err = err;
          uint16_t cand_w = 0;
          uint16_t cand_s16 = 0;
          (void)scale_word_encode(s, z, bits, no_subnormal, cand_w, cand_s16);
          best_word = cand_w;
        }
      }
    }
  }

  uint16_t final_s16 = 0;
  int32_t final_z = 0;
  (void)scale_word_decode(best_word, bits, final_s16, final_z);
  best_word_out = best_word;
  final_s16_out = final_s16;
  final_z_out = final_z;

  const float final_s = fp16_to_f32(final_s16);
  const int32_t q_lo = -final_z;
  const int32_t q_hi = top - final_z;
  if (final_s > 0.0f && valid_len > 0u) {
    const float inv = 1.0f / final_s;
    for (uint32_t i = 0; i < valid_len; ++i) {
      q_final_out[i] = rint_clamp_i32(x[i] * inv, q_lo, q_hi);
    }
    for (uint32_t i = valid_len; i < group_size; ++i) q_final_out[i] = 0;
  } else {
    for (uint32_t i = 0; i < group_size; ++i) q_final_out[i] = 0;
  }
}

/// Shared 121-point signed-FP16 symmetric search (guarantees 0.0f bit-exact parity between
/// `W8_XE`-container sym probe modes and native 2-plane `W6_XE` / `W5_XE` sym).
void search_sym_group(int bits,
                      uint16_t group_size,
                      uint32_t valid_len,
                      const float* x,
                      const double* grp_wt,
                      bool use_grp_wt,
                      const float* alphas,
                      int num_trials,
                      bool no_subnormal,
                      uint16_t& best_s16_out,
                      int32_t* q_final_out) noexcept {
  const int32_t half_lvl = 1 << (bits - 1);
  float max_signed = 0.0f;
  float max_abs = 0.0f;
  for (uint32_t i = 0; i < valid_len; ++i) {
    const float a = std::fabs(x[i]);
    if (a > max_abs) {
      max_abs = a;
      max_signed = x[i];
    }
  }

  uint16_t best_s16 = 0;
  if (valid_len > 0u && max_abs > 0.0f) {
    double best_err = std::numeric_limits<double>::infinity();
    uint16_t prev_s16_pos = 0xFFFFu;
    uint16_t prev_s16_neg = 0xFFFFu;
    for (int t = 0; t < num_trials; ++t) {
      for (int sg = 0; sg < 2; ++sg) {
        const float sign = (sg == 0) ? -1.0f : 1.0f;
        const float raw_s = sign * alphas[t] * max_signed / static_cast<float>(half_lvl);
        float mag = std::min(std::fabs(raw_s), 65504.0f);
        if (no_subnormal) mag = std::max(mag, kFp16MinNormalF32);
        const float clamped_s = std::copysign(mag, raw_s);
        const uint16_t s16 = f32_to_fp16(clamped_s);
        uint16_t& prev_ref = (sg == 0) ? prev_s16_pos : prev_s16_neg;
        if (s16 == prev_ref) continue;
        prev_ref = s16;

        const float s = fp16_to_f32(s16);
        if (s == 0.0f) continue;
        const float inv = 1.0f / s;
        double err = 0.0;
        if (use_grp_wt) {
          for (uint32_t i = 0; i < valid_len; ++i) {
            const int32_t q = rint_clamp_i32(x[i] * inv, -half_lvl, half_lvl - 1);
            const double diff =
                static_cast<double>(x[i]) - static_cast<double>(q) * static_cast<double>(s);
            err += grp_wt[i] * diff * diff;
          }
        } else {
          for (uint32_t i = 0; i < valid_len; ++i) {
            const int32_t q = rint_clamp_i32(x[i] * inv, -half_lvl, half_lvl - 1);
            const double diff =
                static_cast<double>(x[i]) - static_cast<double>(q) * static_cast<double>(s);
            err += diff * diff;
          }
        }
        if (err < best_err) {
          best_err = err;
          best_s16 = s16;
        }
      }
    }
  }

  best_s16_out = best_s16;
  const float final_s = fp16_to_f32(best_s16);
  if (final_s != 0.0f && valid_len > 0u) {
    const float inv = 1.0f / final_s;
    for (uint32_t i = 0; i < valid_len; ++i) {
      q_final_out[i] = rint_clamp_i32(x[i] * inv, -half_lvl, half_lvl - 1);
    }
    for (uint32_t i = valid_len; i < group_size; ++i) q_final_out[i] = 0;
  } else {
    for (uint32_t i = 0; i < group_size; ++i) q_final_out[i] = 0;
  }
}

/// Packs 32 signed 6-bit values `q_s[0..31]` (`[-32, +31]`) into 6 uint32 words of `W6_XE` Plane 1:
/// `[nb_cnt][K32][6][8]` uint32_t (`192 B` = `3x64 B`/tile, 3-into-4 MSB-aligned VNNI4).
inline void pack_w6_xe_k32_tile(uint32_t* p1,
                                uint64_t nb,
                                uint64_t kb,
                                uint64_t k_blocks_32,
                                uint64_t lane,
                                const int32_t* q_s32) noexcept {
  uint8_t u[32];
  for (int i = 0; i < 32; ++i) {
    u[i] = static_cast<uint8_t>(static_cast<int8_t>(q_s32[i])) & 0x3Fu;
  }
  const uint64_t base = (nb * k_blocks_32 + kb) * 48ULL + lane;
  for (int half = 0; half < 2; ++half) {
    const int o = half * 16;
    uint32_t d0 = 0, d1 = 0, d2 = 0;
    for (int v = 0; v < 4; ++v) {
      const uint32_t b0 = (static_cast<uint32_t>(u[o + 0 + v]) << 2) |
                          ((static_cast<uint32_t>(u[o + 12 + v]) >> 0) & 3u);
      const uint32_t b1 = (static_cast<uint32_t>(u[o + 4 + v]) << 2) |
                          ((static_cast<uint32_t>(u[o + 12 + v]) >> 2) & 3u);
      const uint32_t b2 = (static_cast<uint32_t>(u[o + 8 + v]) << 2) |
                          ((static_cast<uint32_t>(u[o + 12 + v]) >> 4) & 3u);
      d0 |= (b0 << (v * 8));
      d1 |= (b1 << (v * 8));
      d2 |= (b2 << (v * 8));
    }
    p1[static_cast<size_t>(base + static_cast<uint64_t>(half * 3 + 0) * 8ULL)] = d0;
    p1[static_cast<size_t>(base + static_cast<uint64_t>(half * 3 + 1) * 8ULL)] = d1;
    p1[static_cast<size_t>(base + static_cast<uint64_t>(half * 3 + 2) * 8ULL)] = d2;
  }
}

/// Packs 32 signed 5-bit values `q_s[0..31]` (`[-16, +15]`) into 5 uint32 words of one sub-tile
/// (`sub in {0, 1}`) of `W5_XE` Plane 1: `[nb_cnt][K64][10][8]` uint32_t (`320 B` = `5x64 B`/K64).
inline void pack_w5_xe_k32_subtile(uint32_t* p1,
                                   uint64_t nb,
                                   uint64_t k64,
                                   uint64_t sub,
                                   uint64_t k_blocks_64,
                                   uint64_t lane,
                                   const int32_t* q_s32) noexcept {
  uint8_t u[32];
  for (int i = 0; i < 32; ++i) {
    u[i] = static_cast<uint8_t>(static_cast<int8_t>(q_s32[i])) & 0x1Fu;
  }
  const uint64_t sb = ((nb * k_blocks_64 + k64) * 10ULL + sub * 5ULL) * 8ULL + lane;
  for (int m = 0; m < 4; ++m) {
    uint32_t pm = 0;
    for (int v = 0; v < 4; ++v) {
      const uint32_t b = (static_cast<uint32_t>(u[4 * m + v]) << 3) |
                         ((static_cast<uint32_t>(u[16 + 4 * m + v]) >> 2) & 7u);
      pm |= (b << (v * 8));
    }
    p1[static_cast<size_t>(sb + static_cast<uint64_t>(m) * 8ULL)] = pm;
  }
  uint32_t qw = 0;
  for (int v = 0; v < 4; ++v) {
    const uint32_t b = ((static_cast<uint32_t>(u[16 + v]) & 3u) << 0) |
                       ((static_cast<uint32_t>(u[20 + v]) & 3u) << 2) |
                       ((static_cast<uint32_t>(u[24 + v]) & 3u) << 4) |
                       ((static_cast<uint32_t>(u[28 + v]) & 3u) << 6);
    qw |= (b << (v * 8));
  }
  p1[static_cast<size_t>(sb + 4ULL * 8ULL)] = qw;
}

}  // namespace

Result<void> scale_word_encode(float s,
                               int32_t z,
                               int bits,
                               bool no_subnormal,
                               uint16_t& word_out,
                               uint16_t& stored_scale_fp16_out) noexcept {
  if (bits != 4 && bits != 5 && bits != 6) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "scale_word_encode requires bits in {4, 5, 6}");
  }
  const int32_t top = (1 << bits) - 1;
  if (!std::isfinite(s) || s < 0.0f) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "scale_word_encode requires finite non-negative scale");
  }
  if (z < 0 || z > top) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "scale_word_encode zero-point out of range");
  }
  const int k = bits - 1;
  uint32_t u = 0;
  if (s > 0.0f) {
    const float s_clamped = std::min(s, 65504.0f);
    uint16_t raw = static_cast<uint16_t>(f32_to_fp16(s_clamped) & 0x7FFFu);
    if (raw > kFp16MaxFiniteBits) raw = kFp16MaxFiniteBits;
    u = (static_cast<uint32_t>(raw) + (1u << (k - 1))) >> k;
    const uint32_t u_max = static_cast<uint32_t>(kFp16MaxFiniteBits) >> k;
    if (u > u_max) u = u_max;
    if (no_subnormal) {
      const uint32_t u_min = static_cast<uint32_t>(kFp16MinNormalBits) >> k;
      if (u < u_min) u = u_min;
    }
  }
  word_out = static_cast<uint16_t>((static_cast<uint32_t>(z) << (16 - bits)) | u);
  stored_scale_fp16_out = static_cast<uint16_t>(u << k);
  return Result<void>::Ok();
}

Result<void> scale_word_decode(uint16_t word,
                               int bits,
                               uint16_t& scale_fp16_out,
                               int32_t& z_out) noexcept {
  if (bits != 4 && bits != 5 && bits != 6) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "scale_word_decode requires bits in {4, 5, 6}");
  }
  const uint32_t mask = (1u << (16 - bits)) - 1u;
  scale_fp16_out = static_cast<uint16_t>((static_cast<uint32_t>(word) & mask) << (bits - 1));
  z_out = static_cast<int32_t>(static_cast<uint32_t>(word) >> (16 - bits));
  return Result<void>::Ok();
}

Result<void> quantize_f32_to_w8_container_zp(int bits,
                                             uint16_t group_size,
                                             uint64_t n,
                                             uint64_t k,
                                             const float* src,
                                             std::vector<uint8_t>& dst,
                                             const QuantizeOptions& qopts,
                                             std::vector<uint16_t>* words_out) {
  if (!src || n == 0 || k == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "invalid args to quantize_f32_to_w8_container_zp");
  }
  if (bits != 4 && bits != 5 && bits != 6) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "ZP bits must be 4, 5, or 6");
  }
  if (group_size != 32 && group_size != 64) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "ZP group_size must be 32 or 64");
  }
  if (k % group_size != 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "K must be divisible by ZP group_size");
  }
  const uint64_t expected_bytes = xe_packed_matrix_bytes(ArcjetDType::W8_XE, n, k, 32, 1, false);
  uint64_t nk = 0;
  if (!checked_mul_u64(n, k, nk) || expected_bytes == 0 ||
      expected_bytes > std::numeric_limits<size_t>::max()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "matrix dimensions overflow in quantize_f32_to_w8_container_zp");
  }

  const uint64_t n_pad = align_up(n, 8);
  const uint64_t nb_cnt = n_pad / 8;
  const uint64_t k_blocks_32 = k / 32;
  const uint64_t num_g = k / group_size;
  const uint64_t halves = group_size / 32;  // 1 for g32, 2 for g64
  const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 256ULL);
  const size_t p2_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 16ULL);
  dst.assign(p1_bytes + p2_bytes, 0);
  if (words_out != nullptr) {
    words_out->assign(static_cast<size_t>(n * num_g), 0u);
  }
  auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
  auto* p2 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes);

  // Precompute 72-point geometric scale grid matching dense_quant_probe.py: geomspace(0.5, 1.12, 72)
  constexpr int kTrials = 72;
  float alphas[kTrials];
  const double ratio = 1.12 / 0.5;
  for (int t = 0; t < kTrials; ++t) {
    alphas[t] = static_cast<float>(0.5 * std::pow(ratio, static_cast<double>(t) / (kTrials - 1)));
  }

  // Optional per-column normalized imatrix weights.
  std::vector<double> col_wt;
  const bool has_imat = (qopts.imatrix != nullptr && qopts.imatrix_len >= k);
  if (has_imat) {
    col_wt.resize(static_cast<size_t>(k), 1.0);
    double sum = 0.0;
    for (uint64_t c = 0; c < k; ++c) {
      const float v = qopts.imatrix[c];
      const double w = (std::isfinite(v) && v > 0.0f) ? static_cast<double>(v) : 0.0;
      col_wt[static_cast<size_t>(c)] = w;
      sum += w;
    }
    const double mean = (sum > 0.0) ? (sum / static_cast<double>(k)) : 1.0;
    for (double& w : col_wt) w /= mean;
  }

  const int32_t top = (1 << bits) - 1;
  const bool no_subnormal = qopts.zp_no_subnormal;

  // Parallelize over 8-row nb blocks so Plane 1 and Plane 2 writes are strictly race-free.
  parallel_chunks(qopts.threads, nb_cnt, 2, [&](uint64_t nb_begin, uint64_t nb_end) {
    int32_t xi[64];
    int32_t q_final[64];
    double grp_wt[64];
    for (uint64_t nb = nb_begin; nb < nb_end; ++nb) {
      const uint64_t r_end = std::min<uint64_t>(n, (nb + 1) * 8);
      for (uint64_t r = nb * 8; r < r_end; ++r) {
        const uint64_t lane = r & 7ULL;
        const float* row_ptr = src + r * k;
        for (uint64_t g = 0; g < num_g; ++g) {
          const uint64_t k_start = g * group_size;
          const float* x = row_ptr + k_start;

          bool use_grp_wt = false;
          if (has_imat) {
            double gw_sum = 0.0;
            for (uint16_t i = 0; i < group_size; ++i) {
              grp_wt[i] = col_wt[static_cast<size_t>(k_start + i)];
              gw_sum += grp_wt[i];
            }
            use_grp_wt = (gw_sum > 0.0);
          }

          float mn = 0.0f;
          float mx = 0.0f;
          for (uint16_t i = 0; i < group_size; ++i) {
            mn = std::min(mn, x[i]);
            mx = std::max(mx, x[i]);
          }

          uint16_t best_word = 0;
          if (mx > 0.0f || mn < 0.0f) {
            const float base = std::max((mx - mn) / static_cast<float>(top), 1e-7f);
            double best_err = std::numeric_limits<double>::infinity();
            uint16_t prev_s16 = 0xFFFFu;

            for (int t = 0; t < kTrials; ++t) {
              uint16_t dummy_w = 0;
              uint16_t s16 = 0;
              (void)scale_word_encode(alphas[t] * base, 0, bits, no_subnormal, dummy_w, s16);
              if (s16 == prev_s16) continue;
              prev_s16 = s16;

              const float s = fp16_to_f32(s16);
              const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
              for (uint16_t i = 0; i < group_size; ++i) {
                xi[i] = rint_clamp_i32(x[i] * inv, -top, top);
              }
              const int32_t z0 = rint_clamp_i32(-mn * inv, 0, top);
              for (int32_t dt = -1; dt <= 1; ++dt) {
                const int32_t z = std::clamp(z0 + dt, 0, top);
                const int32_t q_lo = -z;
                const int32_t q_hi = top - z;
                double err = 0.0;
                if (use_grp_wt) {
                  for (uint16_t i = 0; i < group_size; ++i) {
                    const int32_t q = std::clamp(xi[i], q_lo, q_hi);
                    const double diff =
                        static_cast<double>(x[i]) - static_cast<double>(q) * static_cast<double>(s);
                    err += grp_wt[i] * diff * diff;
                  }
                } else {
                  for (uint16_t i = 0; i < group_size; ++i) {
                    const int32_t q = std::clamp(xi[i], q_lo, q_hi);
                    const double diff =
                        static_cast<double>(x[i]) - static_cast<double>(q) * static_cast<double>(s);
                    err += diff * diff;
                  }
                }
                if (err < best_err) {
                  best_err = err;
                  uint16_t cand_w = 0;
                  uint16_t cand_s16 = 0;
                  (void)scale_word_encode(s, z, bits, no_subnormal, cand_w, cand_s16);
                  best_word = cand_w;
                }
              }
            }
          }

          uint16_t final_s16 = 0;
          int32_t final_z = 0;
          (void)scale_word_decode(best_word, bits, final_s16, final_z);
          if (words_out != nullptr) {
            (*words_out)[static_cast<size_t>(r * num_g + g)] = best_word;
          }
          const float final_s = fp16_to_f32(final_s16);
          const int32_t q_lo = -final_z;
          const int32_t q_hi = top - final_z;
          if (final_s > 0.0f) {
            const float inv = 1.0f / final_s;
            for (uint16_t i = 0; i < group_size; ++i) {
              q_final[i] = rint_clamp_i32(x[i] * inv, q_lo, q_hi);
            }
          } else {
            for (uint16_t i = 0; i < group_size; ++i) q_final[i] = 0;
          }

          // Store exact q = u - z in W8_XE Plane 1 and final_s16 in Plane 2 (duplicated for g64).
          for (uint64_t h = 0; h < halves; ++h) {
            const uint64_t kb = g * halves + h;
            p2[soa_sg8_idx(nb, kb, k_blocks_32, lane)] = final_s16;
            for (uint64_t u = 0; u < 8; ++u) {
              uint32_t packed = 0;
              for (uint64_t b_idx = 0; b_idx < 4; ++b_idx) {
                const int32_t q = q_final[h * 32 + u * 4 + b_idx];
                packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)))
                           << (b_idx * 8));
              }
              p1[vnni4_word_idx(nb, kb, k_blocks_32, u, lane)] = packed;
            }
          }
        }
      }
    }
  });
  return Result<void>::Ok();
}

Result<void> quantize_f32_to_w8_container_sym(int bits,
                                              uint16_t group_size,
                                              uint64_t n,
                                              uint64_t k,
                                              const float* src,
                                              std::vector<uint8_t>& dst,
                                              const QuantizeOptions& qopts) {
  if (!src || n == 0 || k == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "invalid args to quantize_f32_to_w8_container_sym");
  }
  if (bits != 4 && bits != 5 && bits != 6) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "sym bits must be 4, 5, or 6");
  }
  if (group_size != 32 && group_size != 64) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "sym group_size must be 32 or 64");
  }
  if (k % group_size != 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "K must be divisible by sym group_size");
  }
  const uint64_t expected_bytes = xe_packed_matrix_bytes(ArcjetDType::W8_XE, n, k, 32, 1, false);
  uint64_t nk = 0;
  if (!checked_mul_u64(n, k, nk) || expected_bytes == 0 ||
      expected_bytes > std::numeric_limits<size_t>::max()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "matrix dimensions overflow in quantize_f32_to_w8_container_sym");
  }

  const uint64_t n_pad = align_up(n, 8);
  const uint64_t nb_cnt = n_pad / 8;
  const uint64_t k_blocks_32 = k / 32;
  const uint64_t num_g = k / group_size;
  const uint64_t halves = group_size / 32;
  const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 256ULL);
  const size_t p2_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 16ULL);
  dst.assign(p1_bytes + p2_bytes, 0);
  auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
  auto* p2 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes);

  constexpr int kTrials = 121;
  float alphas[kTrials];
  for (int t = 0; t < kTrials; ++t) {
    alphas[t] = static_cast<float>(0.5 + (0.6 * static_cast<double>(t)) / (kTrials - 1));
  }

  std::vector<double> col_wt;
  const bool has_imat = (qopts.imatrix != nullptr && qopts.imatrix_len >= k);
  if (has_imat) {
    col_wt.resize(static_cast<size_t>(k), 1.0);
    double sum = 0.0;
    for (uint64_t c = 0; c < k; ++c) {
      const float v = qopts.imatrix[c];
      const double w = (std::isfinite(v) && v > 0.0f) ? static_cast<double>(v) : 0.0;
      col_wt[static_cast<size_t>(c)] = w;
      sum += w;
    }
    const double mean = (sum > 0.0) ? (sum / static_cast<double>(k)) : 1.0;
    for (double& w : col_wt) w /= mean;
  }

  const int32_t half_lvl = 1 << (bits - 1);
  const bool no_subnormal = qopts.zp_no_subnormal;

  parallel_chunks(qopts.threads, nb_cnt, 2, [&](uint64_t nb_begin, uint64_t nb_end) {
    int32_t q_final[64];
    double grp_wt[64];
    for (uint64_t nb = nb_begin; nb < nb_end; ++nb) {
      const uint64_t r_end = std::min<uint64_t>(n, (nb + 1) * 8);
      for (uint64_t r = nb * 8; r < r_end; ++r) {
        const uint64_t lane = r & 7ULL;
        const float* row_ptr = src + r * k;
        for (uint64_t g = 0; g < num_g; ++g) {
          const uint64_t k_start = g * group_size;
          const float* x = row_ptr + k_start;

          bool use_grp_wt = false;
          if (has_imat) {
            double gw_sum = 0.0;
            for (uint16_t i = 0; i < group_size; ++i) {
              grp_wt[i] = col_wt[static_cast<size_t>(k_start + i)];
              gw_sum += grp_wt[i];
            }
            use_grp_wt = (gw_sum > 0.0);
          }

          float max_signed = 0.0f;
          float max_abs = 0.0f;
          for (uint16_t i = 0; i < group_size; ++i) {
            const float a = std::fabs(x[i]);
            if (a > max_abs) {
              max_abs = a;
              max_signed = x[i];
            }
          }

          uint16_t best_s16 = 0;
          if (max_abs > 0.0f) {
            double best_err = std::numeric_limits<double>::infinity();
            uint16_t prev_s16_pos = 0xFFFFu;
            uint16_t prev_s16_neg = 0xFFFFu;
            for (int t = 0; t < kTrials; ++t) {
              for (int sg = 0; sg < 2; ++sg) {
                const float sign = (sg == 0) ? -1.0f : 1.0f;
                const float raw_s = sign * alphas[t] * max_signed / static_cast<float>(half_lvl);
                float mag = std::min(std::fabs(raw_s), 65504.0f);
                if (no_subnormal) mag = std::max(mag, kFp16MinNormalF32);
                const float clamped_s = std::copysign(mag, raw_s);
                const uint16_t s16 = f32_to_fp16(clamped_s);
                uint16_t& prev_ref = (sg == 0) ? prev_s16_pos : prev_s16_neg;
                if (s16 == prev_ref) continue;
                prev_ref = s16;

                const float s = fp16_to_f32(s16);
                if (s == 0.0f) continue;
                const float inv = 1.0f / s;
                double err = 0.0;
                if (use_grp_wt) {
                  for (uint16_t i = 0; i < group_size; ++i) {
                    const int32_t q = rint_clamp_i32(x[i] * inv, -half_lvl, half_lvl - 1);
                    const double diff =
                        static_cast<double>(x[i]) - static_cast<double>(q) * static_cast<double>(s);
                    err += grp_wt[i] * diff * diff;
                  }
                } else {
                  for (uint16_t i = 0; i < group_size; ++i) {
                    const int32_t q = rint_clamp_i32(x[i] * inv, -half_lvl, half_lvl - 1);
                    const double diff =
                        static_cast<double>(x[i]) - static_cast<double>(q) * static_cast<double>(s);
                    err += diff * diff;
                  }
                }
                if (err < best_err) {
                  best_err = err;
                  best_s16 = s16;
                }
              }
            }
          }

          const float final_s = fp16_to_f32(best_s16);
          if (final_s != 0.0f) {
            const float inv = 1.0f / final_s;
            for (uint16_t i = 0; i < group_size; ++i) {
              q_final[i] = rint_clamp_i32(x[i] * inv, -half_lvl, half_lvl - 1);
            }
          } else {
            for (uint16_t i = 0; i < group_size; ++i) q_final[i] = 0;
          }

          for (uint64_t h = 0; h < halves; ++h) {
            const uint64_t kb = g * halves + h;
            p2[soa_sg8_idx(nb, kb, k_blocks_32, lane)] = best_s16;
            for (uint64_t u = 0; u < 8; ++u) {
              uint32_t packed = 0;
              for (uint64_t b_idx = 0; b_idx < 4; ++b_idx) {
                const int32_t q = q_final[h * 32 + u * 4 + b_idx];
                packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)))
                           << (b_idx * 8));
              }
              p1[vnni4_word_idx(nb, kb, k_blocks_32, u, lane)] = packed;
            }
          }
        }
      }
    }
  });
  return Result<void>::Ok();
}

uint64_t xe_packed_matrix_bytes(ArcjetDType dtype,
                                uint64_t n,
                                uint64_t k,
                                uint16_t group_size,
                                uint64_t num_matrices,
                                bool has_zero_point) noexcept {
  uint64_t n_pad = 0;
  if (!checked_align_up_u64(n, 8, n_pad)) return 0;
  const uint64_t nb_cnt = n_pad / 8;
  uint64_t per_mat = 0;

  auto plane_bytes = [](uint64_t a, uint64_t b, uint64_t c, uint64_t& out) noexcept -> bool {
    uint64_t t = 0;
    return checked_mul_u64(a, b, t) && checked_mul_u64(t, c, out);
  };

  switch (dtype) {
    case ArcjetDType::FP32: {
      if (!plane_bytes(n, k, 4ULL, per_mat)) return 0;
      break;
    }
    case ArcjetDType::FP16_XE: {
      uint64_t k_pad = 0;
      if (!checked_align_up_u64(k, 16, k_pad)) return 0;
      if (!plane_bytes(nb_cnt, k_pad / 16, 256ULL, per_mat)) return 0;
      break;
    }
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE: {
      const uint16_t gs = (dtype == ArcjetDType::Q8_0_XE || group_size == 0) ? 32 : group_size;
      if ((gs % 32) != 0) return 0;
      uint64_t k_pad = 0, p1 = 0, p2 = 0;
      if (!checked_align_up_u64(k, gs, k_pad) ||
          !plane_bytes(nb_cnt, k_pad / 32, 256ULL, p1) ||
          !plane_bytes(nb_cnt, k_pad / gs, 16ULL, p2) ||
          !checked_add_u64(p1, p2, per_mat)) {
        return 0;
      }
      break;
    }
    case ArcjetDType::W4_XE: {
      const uint16_t gs = group_size == 0 ? 32 : group_size;
      if ((gs % 32) != 0) return 0;
      uint64_t k_pad = 0, p1 = 0, p2 = 0, p2_tot = 0;
      if (!checked_align_up_u64(k, gs, k_pad) ||
          !plane_bytes(nb_cnt, k_pad / 32, 128ULL, p1) ||
          !plane_bytes(nb_cnt, k_pad / gs, 16ULL, p2) ||
          !checked_mul_u64(p2, has_zero_point ? 2ULL : 1ULL, p2_tot) ||
          !checked_add_u64(p1, p2_tot, per_mat)) {
        return 0;
      }
      break;
    }
    case ArcjetDType::IQ4_XS_XE: {
      uint64_t k_pad = 0, p1 = 0, p2 = 0, p3 = 0, s12 = 0;
      if (!checked_align_up_u64(k, 256, k_pad) ||
          !plane_bytes(nb_cnt, k_pad / 32, 128ULL, p1) ||
          !plane_bytes(nb_cnt, k_pad / 32, 8ULL, p2) ||
          !plane_bytes(nb_cnt, k_pad / 256, 16ULL, p3) ||
          !checked_add_u64(p1, p2, s12) || !checked_add_u64(s12, p3, per_mat)) {
        return 0;
      }
      break;
    }
    case ArcjetDType::Q4_K_XE: {
      uint64_t k_pad = 0, p1 = 0, p2 = 0, p3 = 0, s12 = 0;
      if (!checked_align_up_u64(k, 256, k_pad) ||
          !plane_bytes(nb_cnt, k_pad / 32, 128ULL, p1) ||
          !plane_bytes(nb_cnt, k_pad / 32, 16ULL, p2) ||
          !plane_bytes(nb_cnt, k_pad / 256, 32ULL, p3) ||
          !checked_add_u64(p1, p2, s12) || !checked_add_u64(s12, p3, per_mat)) {
        return 0;
      }
      break;
    }
    case ArcjetDType::Q5_K_XE: {
      uint64_t k_pad = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, s12 = 0, s123 = 0;
      if (!checked_align_up_u64(k, 256, k_pad) ||
          !plane_bytes(nb_cnt, k_pad / 32, 128ULL, p1) ||
          !plane_bytes(nb_cnt, k_pad / 32, 32ULL, p2) ||
          !plane_bytes(nb_cnt, k_pad / 32, 16ULL, p3) ||
          !plane_bytes(nb_cnt, k_pad / 256, 32ULL, p4) ||
          !checked_add_u64(p1, p2, s12) || !checked_add_u64(s12, p3, s123) ||
          !checked_add_u64(s123, p4, per_mat)) {
        return 0;
      }
      break;
    }
    case ArcjetDType::Q6_K_XE: {
      uint64_t k_pad = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, s12 = 0, s123 = 0;
      if (!checked_align_up_u64(k, 256, k_pad) ||
          !plane_bytes(nb_cnt, k_pad / 32, 128ULL, p1) ||
          !plane_bytes(nb_cnt, k_pad / 32, 64ULL, p2) ||
          !plane_bytes(nb_cnt, k_pad / 16, 8ULL, p3) ||
          !plane_bytes(nb_cnt, k_pad / 256, 16ULL, p4) ||
          !checked_add_u64(p1, p2, s12) || !checked_add_u64(s12, p3, s123) ||
          !checked_add_u64(s123, p4, per_mat)) {
        return 0;
      }
      break;
    }
    case ArcjetDType::W6_XE: {
      const uint16_t gs = (group_size == 0) ? 64 : group_size;
      if (gs != 32 && gs != 64) return 0;
      uint64_t k_pad = 0, p1 = 0, p2 = 0;
      if (!checked_align_up_u64(k, gs, k_pad) ||
          !plane_bytes(nb_cnt, k_pad / 32, 192ULL, p1) ||
          !plane_bytes(nb_cnt, k_pad / gs, 16ULL, p2) ||
          !checked_add_u64(p1, p2, per_mat)) {
        return 0;
      }
      break;
    }
    case ArcjetDType::W5_XE: {
      const uint16_t gs = (group_size == 0) ? 64 : group_size;
      if (gs != 32 && gs != 64) return 0;
      uint64_t k_pad = 0, p1 = 0, p2 = 0;
      if (!checked_align_up_u64(k, 64, k_pad) ||
          !plane_bytes(nb_cnt, k_pad / 64, 320ULL, p1) ||
          !plane_bytes(nb_cnt, k_pad / gs, 16ULL, p2) ||
          !checked_add_u64(p1, p2, per_mat)) {
        return 0;
      }
      break;
    }
    default:
      return 0;
  }
  uint64_t total = 0;
  if (!checked_mul_u64(per_mat, num_matrices, total)) return 0;
  return total;
}

uint32_t engram_row_byte_stride(ArcjetDType row_dtype) noexcept {
  switch (row_dtype) {
    case ArcjetDType::IQ4_NL:
    case ArcjetDType::W4_ROW128:
      return 72;
    case ArcjetDType::Q5_1:
      return 96;
    case ArcjetDType::Q8_0:
      return 136;
    default:
      return 0;
  }
}

void dequant_ggml_row_f32(GgmlType type, const void* src, uint64_t n_elems, float* dst) {
  const auto* p = static_cast<const uint8_t*>(src);
  switch (type) {
    case GgmlType::F32:
      std::memcpy(dst, p, static_cast<size_t>(n_elems) * 4);
      break;
    case GgmlType::F16:
      for (uint64_t i = 0; i < n_elems; ++i) {
        dst[i] = fp16_to_f32(read_u16_le(p + i * 2));
      }
      break;
    case GgmlType::BF16:
      for (uint64_t i = 0; i < n_elems; ++i) {
        dst[i] = bf16_to_f32(read_u16_le(p + i * 2));
      }
      break;
    case GgmlType::Q8_0: {
      const uint64_t nb = n_elems / 32;
      for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * 34;
        const float d = fp16_to_f32(read_u16_le(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (int i = 0; i < 32; ++i) {
          dst[b * 32 + i] = d * static_cast<float>(qs[i]);
        }
      }
      break;
    }
    case GgmlType::IQ4_NL: {
      const uint64_t nb = n_elems / 32;
      for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * 18;
        const float d = fp16_to_f32(read_u16_le(blk));
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
          dst[b * 32 + j] = d * static_cast<float>(kValuesIq4nl[qs[j] & 0x0Fu]);
          dst[b * 32 + j + 16] = d * static_cast<float>(kValuesIq4nl[qs[j] >> 4]);
        }
      }
      break;
    }
    case GgmlType::Q5_1: {
      const uint64_t nb = n_elems / 32;
      for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * 24;
        const float d = fp16_to_f32(read_u16_le(blk));
        const float m = fp16_to_f32(read_u16_le(blk + 2));
        const uint32_t qh = read_u32_le(blk + 4);
        const uint8_t* qs = blk + 8;
        for (int j = 0; j < 16; ++j) {
          const int xh0 = static_cast<int>((qh >> j) & 1u) << 4;
          const int xh1 = static_cast<int>((qh >> (j + 16)) & 1u) << 4;
          dst[b * 32 + j] = d * static_cast<float>((qs[j] & 0x0Fu) | xh0) + m;
          dst[b * 32 + j + 16] = d * static_cast<float>((qs[j] >> 4) | xh1) + m;
        }
      }
      break;
    }
    case GgmlType::Q4_K: {
      const uint64_t nb = n_elems / 256;
      for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * 144;
        const float d = fp16_to_f32(read_u16_le(blk));
        const float dmin = fp16_to_f32(read_u16_le(blk + 2));
        uint8_t sc[8], m[8];
        decode_q4k_scales(blk + 4, sc, m);
        const uint8_t* qs = blk + 16;
        for (int c = 0; c < 4; ++c) {
          const float d1 = d * static_cast<float>(sc[2 * c]);
          const float m1 = dmin * static_cast<float>(m[2 * c]);
          const float d2 = d * static_cast<float>(sc[2 * c + 1]);
          const float m2 = dmin * static_cast<float>(m[2 * c + 1]);
          for (int l = 0; l < 32; ++l) {
            const uint8_t q = qs[c * 32 + l];
            dst[b * 256 + c * 64 + l] = d1 * static_cast<float>(q & 0x0Fu) - m1;
            dst[b * 256 + c * 64 + 32 + l] = d2 * static_cast<float>(q >> 4) - m2;
          }
        }
      }
      break;
    }
    case GgmlType::Q5_K: {
      const uint64_t nb = n_elems / 256;
      for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * 176;
        const float d = fp16_to_f32(read_u16_le(blk));
        const float dmin = fp16_to_f32(read_u16_le(blk + 2));
        uint8_t sc[8], m[8];
        decode_q4k_scales(blk + 4, sc, m);
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        for (int c = 0; c < 4; ++c) {
          const float d1 = d * static_cast<float>(sc[2 * c]);
          const float m1 = dmin * static_cast<float>(m[2 * c]);
          const float d2 = d * static_cast<float>(sc[2 * c + 1]);
          const float m2 = dmin * static_cast<float>(m[2 * c + 1]);
          const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
          const uint8_t u2 = static_cast<uint8_t>(2u << (2 * c));
          for (int l = 0; l < 32; ++l) {
            const uint8_t q = qs[c * 32 + l];
            const int h1 = (qh[l] & u1) ? 16 : 0;
            const int h2 = (qh[l] & u2) ? 16 : 0;
            dst[b * 256 + c * 64 + l] = d1 * static_cast<float>((q & 0x0Fu) + h1) - m1;
            dst[b * 256 + c * 64 + 32 + l] = d2 * static_cast<float>((q >> 4) + h2) - m2;
          }
        }
      }
      break;
    }
    case GgmlType::Q6_K: {
      const uint64_t nb = n_elems / 256;
      for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = fp16_to_f32(read_u16_le(blk + 208));
        for (int half = 0; half < 2; ++half) {
          const uint8_t* qlp = ql + half * 64;
          const uint8_t* qhp = qh + half * 32;
          const int8_t* scp = sc + half * 8;
          float* yp = dst + b * 256 + half * 128;
          for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((qlp[l + 0] & 0x0Fu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((qlp[l + 32] & 0x0Fu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((qlp[l + 0] >> 4) | (((qhp[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3u) << 4)) - 32;
            yp[l + 0] = d * static_cast<float>(scp[is + 0]) * static_cast<float>(q1);
            yp[l + 32] = d * static_cast<float>(scp[is + 2]) * static_cast<float>(q2);
            yp[l + 64] = d * static_cast<float>(scp[is + 4]) * static_cast<float>(q3);
            yp[l + 96] = d * static_cast<float>(scp[is + 6]) * static_cast<float>(q4);
          }
        }
      }
      break;
    }
    case GgmlType::IQ4_XS: {
      const uint64_t nb = n_elems / 256;
      for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * 136;
        const float d = fp16_to_f32(read_u16_le(blk));
        const uint16_t scales_h = read_u16_le(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        for (int ib = 0; ib < 8; ++ib) {
          const int ls =
              ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
              (((scales_h >> (2 * ib)) & 3u) << 4);
          const float dl = d * static_cast<float>(ls - 32);
          for (int j = 0; j < 16; ++j) {
            const uint8_t q = qs[ib * 16 + j];
            dst[b * 256 + ib * 32 + j] = dl * static_cast<float>(kValuesIq4nl[q & 0x0Fu]);
            dst[b * 256 + ib * 32 + j + 16] = dl * static_cast<float>(kValuesIq4nl[q >> 4]);
          }
        }
      }
      break;
    }
    default:
      std::fill(dst, dst + n_elems, 0.0f);
      break;
  }
}

void fwht32_inplace(float* x) noexcept {
  for (int len = 1; len < 32; len <<= 1) {
    for (int i = 0; i < 32; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const float u = x[i + j];
        const float v = x[i + j + len];
        x[i + j] = u + v;
        x[i + j + len] = u - v;
      }
    }
  }
  constexpr float kInvSqrt32 = 0.17677669529663688f;  // 1 / sqrt(32)
  for (int i = 0; i < 32; ++i) {
    x[i] *= kInvSqrt32;
  }
}

void apply_block32_hadamard(float* data, uint64_t n, uint64_t k) noexcept {
  if (!data || n == 0 || k < 32) return;
  const uint64_t full_blocks = k / 32;
  for (uint64_t r = 0; r < n; ++r) {
    float* row = data + r * k;
    for (uint64_t b = 0; b < full_blocks; ++b) {
      fwht32_inplace(row + b * 32);
    }
  }
}

Result<void> repack_ggml_to_xe(GgmlType src_type,
                               ArcjetDType dst_dtype,
                               uint64_t n,
                               uint64_t k,
                               const void* src,
                               std::vector<uint8_t>& dst,
                               uint16_t group_size,
                               const QuantizeOptions& qopts) {
  if (!src || n == 0 || k == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid dims/src for repack");
  }
  uint64_t nk = 0;
  const bool want_zp =
      (dst_dtype == ArcjetDType::W4_XE && qopts.asymmetric_w4) ||
      ((dst_dtype == ArcjetDType::W6_XE || dst_dtype == ArcjetDType::W5_XE) &&
       qopts.scale_word_zp);
  const uint64_t expected_bytes =
      xe_packed_matrix_bytes(dst_dtype, n, k, group_size, 1, want_zp);
  if (!checked_mul_u64(n, k, nk) || nk > std::numeric_limits<size_t>::max() / sizeof(float) ||
      expected_bytes == 0 || expected_bytes > std::numeric_limits<size_t>::max()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "matrix dimensions overflow in repack_ggml_to_xe");
  }
  const uint8_t* sp = static_cast<const uint8_t*>(src);
  const uint64_t n_pad = align_up(n, 8);
  const uint64_t nb_cnt = n_pad / 8;

  if (src_type == GgmlType::Q8_0 &&
      (dst_dtype == ArcjetDType::Q8_0_XE ||
       (dst_dtype == ArcjetDType::W8_XE && (group_size == 0 || group_size == 32)))) {
    if (k % 32 != 0) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Q8_0 K must be multiple of 32");
    }
    const uint64_t k_blocks_32 = k / 32;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 256ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 16ULL);
    dst.assign(p1_bytes + p2_bytes, 0);
    auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
    auto* p2 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes);

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      const uint8_t* row_ptr = sp + r * k_blocks_32 * 34ULL;
      for (uint64_t kb = 0; kb < k_blocks_32; ++kb) {
        const uint8_t* blk = row_ptr + kb * 34ULL;
        p2[soa_sg8_idx(nb, kb, k_blocks_32, lane)] = read_u16_le(blk);
        const uint8_t* qs = blk + 2;
        for (uint64_t u = 0; u < 8; ++u) {
          uint32_t w = 0;
          std::memcpy(&w, qs + u * 4, 4);
          p1[vnni4_word_idx(nb, kb, k_blocks_32, u, lane)] = w;
        }
      }
    }
    return Result<void>::Ok();
  }

  if (src_type == GgmlType::IQ4_XS && dst_dtype == ArcjetDType::IQ4_XS_XE) {
    if (k % 256 != 0) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "IQ4_XS K must be multiple of 256");
    }
    const uint64_t k_blocks_32 = k / 32;
    const uint64_t k_blocks_256 = k / 256;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 8ULL);
    const size_t p3_bytes = static_cast<size_t>(nb_cnt * k_blocks_256 * 16ULL);
    dst.assign(p1_bytes + p2_bytes + p3_bytes, 0);
    auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
    auto* p2 = reinterpret_cast<int8_t*>(dst.data() + p1_bytes);
    auto* p3 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes + p2_bytes);

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      const uint8_t* row_ptr = sp + r * k_blocks_256 * 136ULL;
      for (uint64_t sb = 0; sb < k_blocks_256; ++sb) {
        const uint8_t* blk = row_ptr + sb * 136ULL;
        p3[soa_sg8_idx(nb, sb, k_blocks_256, lane)] = read_u16_le(blk);
        const uint16_t scales_h = read_u16_le(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        for (uint64_t ib = 0; ib < 8; ++ib) {
          const int ls =
              ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
              (((scales_h >> (2 * ib)) & 3u) << 4);
          const uint64_t kb = sb * 8 + ib;
          p2[soa_sg8_idx(nb, kb, k_blocks_32, lane)] = static_cast<int8_t>(ls - 32);
          for (uint64_t j = 0; j < 16; ++j) {
            const uint8_t q = qs[ib * 16 + j];
            write_sg8_nibble(p1, k_blocks_32, r, kb * 32 + j, q & 0x0Fu);
            write_sg8_nibble(p1, k_blocks_32, r, kb * 32 + j + 16, q >> 4);
          }
        }
      }
    }
    return Result<void>::Ok();
  }

  if (src_type == GgmlType::Q4_K && dst_dtype == ArcjetDType::Q4_K_XE) {
    if (k % 256 != 0) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Q4_K K must be multiple of 256");
    }
    const uint64_t k_blocks_32 = k / 32;
    const uint64_t k_blocks_256 = k / 256;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 16ULL);
    const size_t p3_bytes = static_cast<size_t>(nb_cnt * k_blocks_256 * 32ULL);
    dst.assign(p1_bytes + p2_bytes + p3_bytes, 0);
    auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
    auto* p2 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes);
    auto* p3 = reinterpret_cast<uint32_t*>(dst.data() + p1_bytes + p2_bytes);

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      const uint8_t* row_ptr = sp + r * k_blocks_256 * 144ULL;
      for (uint64_t sb = 0; sb < k_blocks_256; ++sb) {
        const uint8_t* blk = row_ptr + sb * 144ULL;
        const uint16_t d = read_u16_le(blk);
        const uint16_t dmin = read_u16_le(blk + 2);
        p3[soa_sg8_idx(nb, sb, k_blocks_256, lane)] =
            static_cast<uint32_t>(d) | (static_cast<uint32_t>(dmin) << 16);
        uint8_t sc[8], m[8];
        decode_q4k_scales(blk + 4, sc, m);
        for (uint64_t ib = 0; ib < 8; ++ib) {
          p2[soa_sg8_idx(nb, sb * 8 + ib, k_blocks_32, lane)] =
              static_cast<uint16_t>(sc[ib]) | (static_cast<uint16_t>(m[ib]) << 8);
        }
        const uint8_t* qs = blk + 16;
        for (uint64_t c = 0; c < 4; ++c) {
          for (uint64_t l = 0; l < 32; ++l) {
            const uint8_t q = qs[c * 32 + l];
            write_sg8_nibble(p1, k_blocks_32, r, sb * 256 + c * 64 + l, q & 0x0Fu);
            write_sg8_nibble(p1, k_blocks_32, r, sb * 256 + c * 64 + 32 + l, q >> 4);
          }
        }
      }
    }
    return Result<void>::Ok();
  }

  if (src_type == GgmlType::Q5_K && dst_dtype == ArcjetDType::Q5_K_XE) {
    if (k % 256 != 0) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Q5_K K must be multiple of 256");
    }
    const uint64_t k_blocks_32 = k / 32;
    const uint64_t k_blocks_256 = k / 256;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 32ULL);
    const size_t p3_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 16ULL);
    const size_t p4_bytes = static_cast<size_t>(nb_cnt * k_blocks_256 * 32ULL);
    dst.assign(p1_bytes + p2_bytes + p3_bytes + p4_bytes, 0);
    auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
    auto* p2 = reinterpret_cast<uint32_t*>(dst.data() + p1_bytes);
    auto* p3 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes + p2_bytes);
    auto* p4 = reinterpret_cast<uint32_t*>(dst.data() + p1_bytes + p2_bytes + p3_bytes);

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      const uint8_t* row_ptr = sp + r * k_blocks_256 * 176ULL;
      for (uint64_t sb = 0; sb < k_blocks_256; ++sb) {
        const uint8_t* blk = row_ptr + sb * 176ULL;
        const uint16_t d = read_u16_le(blk);
        const uint16_t dmin = read_u16_le(blk + 2);
        p4[soa_sg8_idx(nb, sb, k_blocks_256, lane)] =
            static_cast<uint32_t>(d) | (static_cast<uint32_t>(dmin) << 16);
        uint8_t sc[8], m[8];
        decode_q4k_scales(blk + 4, sc, m);
        for (uint64_t ib = 0; ib < 8; ++ib) {
          p3[soa_sg8_idx(nb, sb * 8 + ib, k_blocks_32, lane)] =
              static_cast<uint16_t>(sc[ib]) | (static_cast<uint16_t>(m[ib]) << 8);
        }
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        for (uint64_t c = 0; c < 4; ++c) {
          const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
          const uint8_t u2 = static_cast<uint8_t>(2u << (2 * c));
          uint32_t hi_word1 = 0;
          uint32_t hi_word2 = 0;
          for (uint64_t l = 0; l < 32; ++l) {
            const uint8_t q = qs[c * 32 + l];
            write_sg8_nibble(p1, k_blocks_32, r, sb * 256 + c * 64 + l, q & 0x0Fu);
            write_sg8_nibble(p1, k_blocks_32, r, sb * 256 + c * 64 + 32 + l, q >> 4);
            if (qh[l] & u1) hi_word1 |= (1u << l);
            if (qh[l] & u2) hi_word2 |= (1u << l);
          }
          p2[soa_sg8_idx(nb, sb * 8 + c * 2, k_blocks_32, lane)] = hi_word1;
          p2[soa_sg8_idx(nb, sb * 8 + c * 2 + 1, k_blocks_32, lane)] = hi_word2;
        }
      }
    }
    return Result<void>::Ok();
  }

  if (src_type == GgmlType::Q6_K && dst_dtype == ArcjetDType::Q6_K_XE) {
    if (k % 256 != 0) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Q6_K K must be multiple of 256");
    }
    const uint64_t k_blocks_32 = k / 32;
    const uint64_t k_blocks_16 = k / 16;
    const uint64_t k_blocks_256 = k / 256;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 64ULL);
    const size_t p3_bytes = static_cast<size_t>(nb_cnt * k_blocks_16 * 8ULL);
    const size_t p4_bytes = static_cast<size_t>(nb_cnt * k_blocks_256 * 16ULL);
    dst.assign(p1_bytes + p2_bytes + p3_bytes + p4_bytes, 0);
    auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
    auto* p2 = reinterpret_cast<uint32_t*>(dst.data() + p1_bytes);
    auto* p3 = reinterpret_cast<int8_t*>(dst.data() + p1_bytes + p2_bytes);
    auto* p4 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes + p2_bytes + p3_bytes);

    auto write_qh2 = [&](uint64_t r, uint64_t k_idx, uint8_t crumb) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      const uint64_t kb = k_idx >> 5;
      const uint64_t rem = k_idx & 31ULL;
      const uint64_t u = rem >> 4;        // 0 or 1
      const uint64_t pos = rem & 15ULL;   // 0..15
      const size_t widx = static_cast<size_t>((nb * k_blocks_32 + kb) * 16ULL + u * 8ULL + lane);
      p2[widx] |= (static_cast<uint32_t>(crumb & 3u) << (pos * 2ULL));
    };

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      const uint8_t* row_ptr = sp + r * k_blocks_256 * 210ULL;
      for (uint64_t sb = 0; sb < k_blocks_256; ++sb) {
        const uint8_t* blk = row_ptr + sb * 210ULL;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        p4[soa_sg8_idx(nb, sb, k_blocks_256, lane)] = read_u16_le(blk + 208);
        for (uint64_t is16 = 0; is16 < 16; ++is16) {
          p3[soa_sg8_idx(nb, sb * 16 + is16, k_blocks_16, lane)] = sc[is16];
        }
        for (uint64_t half = 0; half < 2; ++half) {
          const uint8_t* qlp = ql + half * 64;
          const uint8_t* qhp = qh + half * 32;
          const uint64_t base_k = sb * 256 + half * 128;
          for (uint64_t l = 0; l < 32; ++l) {
            write_sg8_nibble(p1, k_blocks_32, r, base_k + l + 0, qlp[l + 0] & 0x0Fu);
            write_qh2(r, base_k + l + 0, (qhp[l] >> 0) & 3u);

            write_sg8_nibble(p1, k_blocks_32, r, base_k + l + 32, qlp[l + 32] & 0x0Fu);
            write_qh2(r, base_k + l + 32, (qhp[l] >> 2) & 3u);

            write_sg8_nibble(p1, k_blocks_32, r, base_k + l + 64, qlp[l + 0] >> 4);
            write_qh2(r, base_k + l + 64, (qhp[l] >> 4) & 3u);

            write_sg8_nibble(p1, k_blocks_32, r, base_k + l + 96, qlp[l + 32] >> 4);
            write_qh2(r, base_k + l + 96, (qhp[l] >> 6) & 3u);
          }
        }
      }
    }
    return Result<void>::Ok();
  }

  // Generic path: dequantize GGML row-by-row to FP32 and pack/quantize into target Xe layout.
  std::vector<float> tmp(static_cast<size_t>(n * k));
  const uint64_t bs = ggml_block_size(src_type);
  const uint64_t ts = ggml_type_size(src_type);
  if (bs == 0 || ts == 0) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "unsupported GGML source type");
  }
  const uint64_t row_bytes = (k / bs) * ts;
  for (uint64_t r = 0; r < n; ++r) {
    dequant_ggml_row_f32(src_type, sp + r * row_bytes, k, tmp.data() + r * k);
  }
  return quantize_f32_to_xe(dst_dtype, group_size, n, k, tmp.data(), dst, qopts);
}

Result<void> quantize_f32_to_xe(ArcjetDType dst_dtype,
                                uint16_t group_size,
                                uint64_t n,
                                uint64_t k,
                                const float* src,
                                std::vector<uint8_t>& dst,
                                const QuantizeOptions& qopts) {
  if (!src || n == 0 || k == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid args to quantize_f32_to_xe");
  }
  if (qopts.ldlq_factor != nullptr) {
    return quantize_f32_to_xe_ldlq(dst_dtype, group_size, n, k, src, *qopts.ldlq_factor, dst,
                                   qopts);
  }
  // Scale-word ZP / sym fake-quant inside existing W8_XE(g32) container (V21-D03).
  if (dst_dtype == ArcjetDType::W8_XE && qopts.w8_fake_quant != W8ContainerMode::NONE) {
    bool is_zp = false;
    int bits = 0;
    uint16_t fq_gs = 32;
    if (!decode_w8_container_mode(qopts.w8_fake_quant, is_zp, bits, fq_gs)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid W8ContainerMode");
    }
    if (group_size != 0 && group_size != 32) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "W8_XE fake-quant modes require W8 container group_size=32");
    }
    return is_zp ? quantize_f32_to_w8_container_zp(bits, fq_gs, n, k, src, dst, qopts, nullptr)
                 : quantize_f32_to_w8_container_sym(bits, fq_gs, n, k, src, dst, qopts);
  }
  // Q6_K_XE without the search keeps the original absmax path below (`mixed-w8-q6` packs use it).
  if (dst_dtype == ArcjetDType::Q5_K_XE ||
      (dst_dtype == ArcjetDType::Q6_K_XE && qopts.kquant_search)) {
    return quantize_f32_to_kquant_xe(dst_dtype, n, k, src, dst, qopts);
  }
  const bool supported_quant_dt =
      (dst_dtype == ArcjetDType::FP32 || dst_dtype == ArcjetDType::FP16_XE ||
       dst_dtype == ArcjetDType::W8_XE || dst_dtype == ArcjetDType::Q8_0_XE ||
       dst_dtype == ArcjetDType::W4_XE || dst_dtype == ArcjetDType::IQ4_XS_XE ||
       dst_dtype == ArcjetDType::Q6_K_XE || dst_dtype == ArcjetDType::W6_XE ||
       dst_dtype == ArcjetDType::W5_XE);
  if (!supported_quant_dt) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "unsupported target Xe dtype");
  }
  if ((dst_dtype == ArcjetDType::W8_XE || dst_dtype == ArcjetDType::W4_XE) && group_size != 0 &&
      (group_size % 32) != 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "group_size must be multiple of 32");
  }
  if ((dst_dtype == ArcjetDType::W6_XE || dst_dtype == ArcjetDType::W5_XE) && group_size != 0 &&
      group_size != 32 && group_size != 64) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "W6_XE/W5_XE group_size must be 32 or 64");
  }
  uint64_t nk = 0;
  const bool want_zp =
      (dst_dtype == ArcjetDType::W4_XE && qopts.asymmetric_w4) ||
      ((dst_dtype == ArcjetDType::W6_XE || dst_dtype == ArcjetDType::W5_XE) &&
       qopts.scale_word_zp);
  const uint64_t expected_bytes =
      xe_packed_matrix_bytes(dst_dtype, n, k, group_size, 1, want_zp);
  if (!checked_mul_u64(n, k, nk) || nk > std::numeric_limits<size_t>::max() / sizeof(float) ||
      expected_bytes == 0 || expected_bytes > std::numeric_limits<size_t>::max()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "matrix dimensions overflow in quantize_f32_to_xe");
  }
  const uint64_t n_pad = align_up(n, 8);
  const uint64_t nb_cnt = n_pad / 8;

  if (dst_dtype == ArcjetDType::FP32) {
    dst.resize(static_cast<size_t>(n * k * 4ULL));
    std::memcpy(dst.data(), src, dst.size());
    return Result<void>::Ok();
  }

  if (dst_dtype == ArcjetDType::FP16_XE) {
    const uint64_t k_pad = align_up(k, 16);
    const uint64_t k_blocks_16 = k_pad / 16;
    dst.assign(static_cast<size_t>(nb_cnt * k_blocks_16 * 256ULL), 0);
    auto* words = reinterpret_cast<uint32_t*>(dst.data());
    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      for (uint64_t kb = 0; kb < k_blocks_16; ++kb) {
        for (uint64_t u = 0; u < 8; ++u) {
          const uint64_t k0 = kb * 16 + u * 2;
          const uint16_t h0 = k0 < k ? f32_to_fp16(src[r * k + k0]) : 0;
          const uint16_t h1 = (k0 + 1) < k ? f32_to_fp16(src[r * k + k0 + 1]) : 0;
          words[vnni2_word_idx(nb, kb, k_blocks_16, u, lane)] =
              static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        }
      }
    }
    return Result<void>::Ok();
  }

  if (dst_dtype == ArcjetDType::W8_XE || dst_dtype == ArcjetDType::Q8_0_XE) {
    const uint16_t gs = (dst_dtype == ArcjetDType::Q8_0_XE || group_size == 0) ? 32 : group_size;
    if (gs % 32 != 0) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "W8_XE group_size must be multiple of 32");
    }
    const uint64_t k_pad = align_up(k, gs);
    const uint64_t k_blocks_32 = k_pad / 32;
    const uint64_t num_kg = k_pad / gs;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 256ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * num_kg * 16ULL);
    dst.assign(p1_bytes + p2_bytes, 0);
    auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
    auto* p2 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes);

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      for (uint64_t kg = 0; kg < num_kg; ++kg) {
        const uint64_t k_start = kg * gs;
        float amax = 0.0f;
        for (uint64_t i = 0; i < gs && (k_start + i) < k; ++i) {
          amax = std::max(amax, std::fabs(src[r * k + k_start + i]));
        }
        const uint16_t d_h = f32_to_fp16(amax / 127.0f);
        const float d = fp16_to_f32(d_h);
        p2[soa_sg8_idx(nb, kg, num_kg, lane)] = d_h;
        const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;

        for (uint64_t sub = 0; sub < gs / 32; ++sub) {
          const uint64_t kb = kg * (gs / 32) + sub;
          for (uint64_t u = 0; u < 8; ++u) {
            uint32_t packed = 0;
            for (uint64_t b = 0; b < 4; ++b) {
              const uint64_t kc = kb * 32 + u * 4 + b;
              int32_t q = 0;
              if (kc < k && d != 0.0f) {
                q = static_cast<int32_t>(std::lrintf(src[r * k + kc] * inv_d));
                q = std::clamp(q, -127, 127);
              }
              packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (b * 8));
            }
            p1[vnni4_word_idx(nb, kb, k_blocks_32, u, lane)] = packed;
          }
        }
      }
    }
    return Result<void>::Ok();
  }

  if (dst_dtype == ArcjetDType::W4_XE) {
    if (qopts.asymmetric_w4 && qopts.scale_word_zp) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "W4_XE asymmetric_w4 and scale_word_zp are mutually exclusive");
    }
    const uint16_t gs = group_size == 0 ? 32 : group_size;
    if (gs % 32 != 0) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "W4_XE group_size must be multiple of 32");
    }
    if (qopts.scale_word_zp && gs > 128) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "W4_XE scale_word_zp requires group_size <= 128");
    }
    const uint64_t k_pad = align_up(k, gs);
    const uint64_t k_blocks_32 = k_pad / 32;
    const uint64_t num_kg = k_pad / gs;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * num_kg * 16ULL);
    const bool has_zp = qopts.asymmetric_w4;
    const bool sw_zp = qopts.scale_word_zp;
    dst.assign(p1_bytes + p2_bytes * (has_zp ? 2ULL : 1ULL), 0);
    auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
    auto* p2 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes);
    auto* p3 = has_zp ? reinterpret_cast<uint16_t*>(dst.data() + p1_bytes + p2_bytes) : nullptr;

    constexpr int kSwTrials = 72;
    float sw_alphas[kSwTrials]{};
    if (sw_zp) {
      const double ratio = 1.12 / 0.5;
      for (int t = 0; t < kSwTrials; ++t) {
        sw_alphas[t] =
            static_cast<float>(0.5 * std::pow(ratio, static_cast<double>(t) / (kSwTrials - 1)));
      }
    }

    std::vector<float> row_buf;
    if (qopts.hadamard_w4) {
      row_buf.resize(static_cast<size_t>(k_pad), 0.0f);
    }
    std::vector<double> grp_w;
    if ((qopts.awq_mse || sw_zp) && qopts.imatrix != nullptr && !qopts.hadamard_w4) {
      grp_w.resize(static_cast<size_t>(gs), 1.0);
    }

    auto step_pos_fp16 = [](uint16_t h, int delta) noexcept -> uint16_t {
      if (h == 0u || (h & 0x8000u) != 0u) return 0u;
      const int32_t v = std::clamp(static_cast<int32_t>(h & 0x7FFFu) + delta, 1, 0x7BFF);
      return static_cast<uint16_t>(v);
    };
    auto step_signed_fp16 = [](uint16_t h, int delta) noexcept -> uint16_t {
      const int32_t mag = static_cast<int32_t>(std::min<uint16_t>(h & 0x7FFFu, 0x7BFFu));
      const int32_t ord = ((h & 0x8000u) != 0u) ? -mag : mag;
      const int32_t next = std::clamp(ord + delta, -0x7BFF, 0x7BFF);
      if (next < 0) return static_cast<uint16_t>(0x8000u | static_cast<uint16_t>(-next));
      return static_cast<uint16_t>(next);
    };

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      const float* row_src = src + r * k;
      uint64_t eff_k = k;
      if (qopts.hadamard_w4) {
        std::fill(row_buf.begin(), row_buf.end(), 0.0f);
        std::memcpy(row_buf.data(), row_src, static_cast<size_t>(k) * sizeof(float));
        for (uint64_t kb = 0; kb < k_blocks_32; ++kb) {
          fwht32_inplace(row_buf.data() + kb * 32);
        }
        row_src = row_buf.data();
        eff_k = k_pad;
      }

      for (uint64_t kg = 0; kg < num_kg; ++kg) {
        const uint64_t k_start = kg * gs;
        const size_t sidx = soa_sg8_idx(nb, kg, num_kg, lane);
        const uint32_t len = (k_start < eff_k)
                                 ? static_cast<uint32_t>(std::min<uint64_t>(gs, eff_k - k_start))
                                 : 0u;
        const float* gsrc = row_src + k_start;

        const bool use_imat =
            ((qopts.awq_mse || sw_zp) && !grp_w.empty() && k_start < qopts.imatrix_len && len > 0u);
        double grp_sw = static_cast<double>(len);
        if (use_imat) {
          grp_sw = 0.0;
          for (uint32_t i = 0; i < len; ++i) {
            const uint64_t kc = k_start + i;
            const double w =
                (kc < qopts.imatrix_len && qopts.imatrix[kc] > 0.0f)
                    ? static_cast<double>(qopts.imatrix[kc])
                    : 1.0;
            grp_w[i] = w;
            grp_sw += w;
          }
        }

        if (sw_zp) {
          uint16_t best_word = 0u;
          uint16_t final_s16 = 0u;
          int32_t final_z = 0;
          int32_t q_sw[128];
          search_scale_word_zp_group(4, gs, len, gsrc, grp_w.data(), use_imat, sw_alphas,
                                     kSwTrials, qopts.zp_no_subnormal, best_word, final_s16,
                                     final_z, q_sw);
          p2[sidx] = best_word;
          for (uint16_t i = 0; i < gs; ++i) {
            const uint8_t u_nib =
                (i < len) ? static_cast<uint8_t>(std::clamp(q_sw[i] + final_z, 0, 15))
                          : static_cast<uint8_t>(final_z);
            write_sg8_nibble(p1, k_blocks_32, r, k_start + i, u_nib);
          }
          continue;
        }

        if (has_zp) {
          bool any_valid = false;
          float w_min = 0.0f;
          float w_max = 0.0f;
          for (uint32_t i = 0; i < len; ++i) {
            const float x = gsrc[i];
            if (!any_valid) {
              w_min = w_max = x;
              any_valid = true;
            } else {
              w_min = std::min(w_min, x);
              w_max = std::max(w_max, x);
            }
          }
          const float span = w_max - w_min;
          uint16_t best_dh = (span > 0.0f) ? f32_to_fp16(span / 15.0f) : 0u;
          uint16_t best_zh = any_valid ? f32_to_fp16(-w_min) : 0u;

          if (qopts.awq_mse && span > 0.0f && len > 0u) {
            double best_err = 1e300;
            auto eval_dz_bits = [&](uint16_t cand_dh, uint16_t cand_zh) -> bool {
              if (cand_dh == 0u || (cand_dh & 0x8000u) != 0u || (cand_dh & 0x7C00u) == 0x7C00u ||
                  (cand_zh & 0x7C00u) == 0x7C00u) {
                return false;
              }
              const float cand_d = fp16_to_f32(cand_dh);
              const float cand_z = fp16_to_f32(cand_zh);
              if (cand_d <= 0.0f) return false;
              const float inv_cd = 1.0f / cand_d;
              double err = 0.0;
              if (!use_imat) {
                for (uint32_t i = 0; i < len; ++i) {
                  const float x = gsrc[i];
                  int32_t q = static_cast<int32_t>(std::lrintf((x + cand_z) * inv_cd));
                  q = std::clamp(q, 0, 15);
                  const double diff =
                      static_cast<double>(x - (static_cast<float>(q) * cand_d - cand_z));
                  err += diff * diff;
                }
              } else {
                for (uint32_t i = 0; i < len; ++i) {
                  const float x = gsrc[i];
                  int32_t q = static_cast<int32_t>(std::lrintf((x + cand_z) * inv_cd));
                  q = std::clamp(q, 0, 15);
                  const double diff =
                      static_cast<double>(x - (static_cast<float>(q) * cand_d - cand_z));
                  err += grp_w[i] * diff * diff;
                }
              }
              if (err < best_err) {
                best_err = err;
                best_dh = cand_dh;
                best_zh = cand_zh;
                return true;
              }
              return false;
            };

            auto refine_2x2_ls = [&](float d_init, float z_init, int iters,
                                     uint16_t& out_dh, uint16_t& out_zh) {
              float cur_d = d_init;
              float cur_z = z_init;
              for (int it = 0; it < iters; ++it) {
                if (cur_d <= 0.0f || !std::isfinite(cur_d) || !std::isfinite(cur_z)) break;
                const float inv_cd = 1.0f / cur_d;
                double sq = 0.0, sq2 = 0.0, sx = 0.0, sqx = 0.0;
                if (!use_imat) {
                  for (uint32_t i = 0; i < len; ++i) {
                    const float x = gsrc[i];
                    int32_t q = static_cast<int32_t>(std::lrintf((x + cur_z) * inv_cd));
                    q = std::clamp(q, 0, 15);
                    const double qd = static_cast<double>(q);
                    const double xd = static_cast<double>(x);
                    sq += qd;
                    sq2 += qd * qd;
                    sx += xd;
                    sqx += qd * xd;
                  }
                } else {
                  for (uint32_t i = 0; i < len; ++i) {
                    const float x = gsrc[i];
                    const double w = grp_w[i];
                    int32_t q = static_cast<int32_t>(std::lrintf((x + cur_z) * inv_cd));
                    q = std::clamp(q, 0, 15);
                    const double qd = static_cast<double>(q);
                    const double xd = static_cast<double>(x);
                    sq += w * qd;
                    sq2 += w * qd * qd;
                    sx += w * xd;
                    sqx += w * qd * xd;
                  }
                }
                const double det = grp_sw * sq2 - sq * sq;
                if (det <= 1e-12 * grp_sw * grp_sw) break;
                const double dn = (grp_sw * sqx - sq * sx) / det;
                const double zn = (dn * sq - sx) / grp_sw;
                if (!(dn > 0.0) || !std::isfinite(dn) || !std::isfinite(zn)) break;
                cur_d = static_cast<float>(dn);
                cur_z = static_cast<float>(zn);
              }
              out_dh = (cur_d > 0.0f && std::isfinite(cur_d)) ? f32_to_fp16(cur_d) : 0u;
              out_zh = std::isfinite(cur_z) ? f32_to_fp16(cur_z) : 0u;
              eval_dz_bits(out_dh, out_zh);
            };

            auto eval_span_cand = [&](float lo, float hi, bool do_ls) {
              const float cspan = hi - lo;
              if (cspan <= 0.0f) return;
              const float d0 = cspan / 15.0f;
              const float z0 = -lo;
              eval_dz_bits(f32_to_fp16(d0), f32_to_fp16(z0));
              if (do_ls) {
                uint16_t ldh = 0u, lzh = 0u;
                refine_2x2_ls(d0, z0, 2, ldh, lzh);
              }
            };

            eval_dz_bits(best_dh, best_zh);
            const float mid = 0.5f * (w_min + w_max);
            const float half = 0.5f * span;
            // Heavy-tail outlier clipping range alpha in [0.51, 0.73] step 0.02
            for (int step = 0; step < 12; ++step) {
              const float alpha = 0.51f + 0.02f * static_cast<float>(step);
              const bool do_ls = ((step & 1) == 0);
              eval_span_cand(mid - alpha * half, mid + alpha * half, do_ls);
              eval_span_cand(w_min, w_min + alpha * span, do_ls);
              eval_span_cand(w_max - alpha * span, w_max, do_ls);
            }
            // Full high-resolution range alpha in [0.75, 1.00] step 0.01 (superset of legacy grid)
            for (int step = 0; step < 26; ++step) {
              const float alpha = 0.75f + 0.01f * static_cast<float>(step);
              const bool do_ls = ((step % 3) == 0) || (step == 25);
              eval_span_cand(mid - alpha * half, mid + alpha * half, do_ls);
              eval_span_cand(w_min, w_min + alpha * span, do_ls);
              eval_span_cand(w_max - alpha * span, w_max, do_ls);
            }

            // 3-step 2x2 Lloyd-Max polish + 3x3 FP16 +-1 ULP discrete neighborhood search
            const uint16_t grid_dh = best_dh;
            const uint16_t grid_zh = best_zh;
            uint16_t ls_dh = 0u, ls_zh = 0u;
            refine_2x2_ls(fp16_to_f32(grid_dh), fp16_to_f32(grid_zh), 3, ls_dh, ls_zh);
            const uint16_t seeds_d[2] = {grid_dh, ls_dh};
            const uint16_t seeds_z[2] = {grid_zh, ls_zh};
            for (int s = 0; s < 2; ++s) {
              if (seeds_d[s] == 0u) continue;
              for (int dd = -1; dd <= 1; ++dd) {
                const uint16_t cdh = step_pos_fp16(seeds_d[s], dd);
                for (int dz = -1; dz <= 1; ++dz) {
                  eval_dz_bits(cdh, step_signed_fp16(seeds_z[s], dz));
                }
              }
            }
          }

          const float d = fp16_to_f32(best_dh);
          const float zp = fp16_to_f32(best_zh);
          p2[sidx] = best_dh;
          p3[sidx] = best_zh;
          const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;

          for (uint64_t i = 0; i < gs; ++i) {
            const uint64_t kc = k_start + i;
            int32_t q = 0;
            if (kc < eff_k && d > 0.0f) {
              q = static_cast<int32_t>(std::lrintf((row_src[kc] + zp) * inv_d));
              q = std::clamp(q, 0, 15);
            }
            write_sg8_nibble(p1, k_blocks_32, r, kc, static_cast<uint8_t>(q));
          }
          continue;
        }

        float amax = 0.0f;
        float w_min = 0.0f;
        float w_max = 0.0f;
        for (uint32_t i = 0; i < len; ++i) {
          const float x = gsrc[i];
          if (i == 0u) {
            w_min = w_max = x;
          } else {
            w_min = std::min(w_min, x);
            w_max = std::max(w_max, x);
          }
          amax = std::max(amax, std::fabs(x));
        }

        uint16_t best_dh = f32_to_fp16(amax / 7.0f);
        if (qopts.awq_mse && amax > 0.0f && len > 0u) {
          double best_err = 1e300;
          auto eval_d_bits = [&](uint16_t cand_dh) {
            if (cand_dh == 0u || (cand_dh & 0x8000u) != 0u || (cand_dh & 0x7C00u) == 0x7C00u) {
              return;
            }
            const float cand_d = fp16_to_f32(cand_dh);
            if (cand_d <= 0.0f) return;
            const float inv_cd = 1.0f / cand_d;
            double err = 0.0;
            if (!use_imat) {
              for (uint32_t i = 0; i < len; ++i) {
                const float x = gsrc[i];
                int32_t q = static_cast<int32_t>(std::lrintf(x * inv_cd));
                q = std::clamp(q, -8, 7);
                const double diff = static_cast<double>(x - cand_d * static_cast<float>(q));
                err += diff * diff;
              }
            } else {
              for (uint32_t i = 0; i < len; ++i) {
                const float x = gsrc[i];
                int32_t q = static_cast<int32_t>(std::lrintf(x * inv_cd));
                q = std::clamp(q, -8, 7);
                const double diff = static_cast<double>(x - cand_d * static_cast<float>(q));
                err += grp_w[i] * diff * diff;
              }
            }
            if (err < best_err) {
              best_err = err;
              best_dh = cand_dh;
            }
          };

          const float d_full = std::max(-w_min / 8.0f, w_max / 7.0f);
          eval_d_bits(best_dh);
          eval_d_bits(f32_to_fp16(d_full));
          for (int step = 0; step < 26; ++step) {
            const float alpha = 0.75f + 0.01f * static_cast<float>(step);
            eval_d_bits(f32_to_fp16((amax * alpha) / 7.0f));
          }
          for (int step = 0; step < 27; ++step) {
            const float alpha = 0.52f + 0.02f * static_cast<float>(step);
            eval_d_bits(f32_to_fp16(d_full * alpha));
          }

          // 3-step 1D weighted Lloyd-Max scale refinement + FP16 +-1 ULP polish
          const uint16_t grid_dh = best_dh;
          float cur_d = fp16_to_f32(grid_dh);
          for (int it = 0; it < 3; ++it) {
            if (cur_d <= 0.0f) break;
            const float inv_cd = 1.0f / cur_d;
            double num = 0.0, den = 0.0;
            if (!use_imat) {
              for (uint32_t i = 0; i < len; ++i) {
                const float x = gsrc[i];
                int32_t q = static_cast<int32_t>(std::lrintf(x * inv_cd));
                q = std::clamp(q, -8, 7);
                const double qd = static_cast<double>(q);
                num += static_cast<double>(x) * qd;
                den += qd * qd;
              }
            } else {
              for (uint32_t i = 0; i < len; ++i) {
                const float x = gsrc[i];
                const double w = grp_w[i];
                int32_t q = static_cast<int32_t>(std::lrintf(x * inv_cd));
                q = std::clamp(q, -8, 7);
                const double qd = static_cast<double>(q);
                num += w * static_cast<double>(x) * qd;
                den += w * qd * qd;
              }
            }
            if (den > 0.0 && num > 0.0) {
              cur_d = static_cast<float>(num / den);
            } else {
              break;
            }
          }
          const uint16_t ls_dh = (cur_d > 0.0f && std::isfinite(cur_d)) ? f32_to_fp16(cur_d) : 0u;
          for (uint16_t sdh : {grid_dh, ls_dh}) {
            if (sdh == 0u) continue;
            for (int dd = -1; dd <= 1; ++dd) {
              eval_d_bits(step_pos_fp16(sdh, dd));
            }
          }
        }

        const float d = fp16_to_f32(best_dh);
        p2[sidx] = best_dh;
        const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;

        for (uint64_t i = 0; i < gs; ++i) {
          const uint64_t kc = k_start + i;
          int32_t q = 0;
          if (kc < eff_k && d != 0.0f) {
            q = static_cast<int32_t>(std::lrintf(row_src[kc] * inv_d));
            q = std::clamp(q, -8, 7);
          }
          write_sg8_nibble(p1, k_blocks_32, r, kc, static_cast<uint8_t>(q + 8));
        }
      }
    }
    return Result<void>::Ok();
  }

  if (dst_dtype == ArcjetDType::IQ4_XS_XE) {
    const uint64_t k_pad = align_up(k, 256);
    const uint64_t k_blocks_32 = k_pad / 32;
    const uint64_t k_blocks_256 = k_pad / 256;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 8ULL);
    const size_t p3_bytes = static_cast<size_t>(nb_cnt * k_blocks_256 * 16ULL);
    dst.assign(p1_bytes + p2_bytes + p3_bytes, 0);
    auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
    auto* p2 = reinterpret_cast<int8_t*>(dst.data() + p1_bytes);
    auto* p3 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes + p2_bytes);

    auto nearest_iq4nl = [](float val, float eff_d) noexcept -> uint8_t {
      uint8_t best = 8;
      float best_err = 1e30f;
      for (uint8_t idx = 0; idx < 16; ++idx) {
        const float err = std::fabs(val - eff_d * static_cast<float>(kValuesIq4nl[idx]));
        if (err < best_err) {
          best_err = err;
          best = idx;
        }
      }
      return best;
    };

    constexpr float kFp16MinNormal = 6.103515625e-5f;  // 2^-14 (0x0400)
    constexpr uint16_t kFp16MinNormalBits = 0x0400u;
    // Clamp any FP16 subnormal up to kFp16MinNormal so GPU -cl-fast-relaxed-math FTZ can
    // never flush super-block scales to zero on Arc 140T.
    auto clamp_fp16_non_subnormal = [](uint16_t h) noexcept -> uint16_t {
      const uint16_t mag = static_cast<uint16_t>(h & 0x7FFFu);
      if (mag == 0u) return 0u;
      if ((mag & 0x7C00u) == 0u) {
        return static_cast<uint16_t>((h & 0x8000u) | kFp16MinNormalBits);
      }
      return h;
    };

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      const float* row_src = src + r * k;
      for (uint64_t sb = 0; sb < k_blocks_256; ++sb) {
        float sub_d[8]{};
        float sub_amax[8]{};
        float max_abs_sub_d = 0.0f;
        float sum_abs_sub_d = 0.0f;
        int nonzero_subs = 0;
        for (uint64_t ib = 0; ib < 8; ++ib) {
          const uint64_t k_start = sb * 256 + ib * 32;
          float amax = 0.0f;
          for (uint64_t i = 0; i < 32 && (k_start + i) < k; ++i) {
            amax = std::max(amax, std::fabs(row_src[k_start + i]));
          }
          sub_amax[ib] = amax;
          if (amax == 0.0f) {
            sub_d[ib] = 0.0f;
            continue;
          }
          double best_err = 1e300;
          float best_d = amax / 127.0f;
          const float ratios_mse[3] = {0.80f, 0.90f, 1.00f};
          const int n_ratios = qopts.awq_mse ? 3 : 1;
          for (int ri = 0; ri < n_ratios; ++ri) {
            const float ratio = qopts.awq_mse ? ratios_mse[ri] : 1.0f;
            for (int sg = 0; sg < 2; ++sg) {
              float cur_d = (sg == 0 ? 1.0f : -1.0f) * (amax * ratio) / 127.0f;
              for (int iter = 0; iter < 3; ++iter) {
                double num = 0.0;
                double den = 0.0;
                for (uint64_t i = 0; i < 32 && (k_start + i) < k; ++i) {
                  const uint64_t kc = k_start + i;
                  const float x = row_src[kc];
                  const uint8_t idx = nearest_iq4nl(x, cur_d);
                  const double qv = static_cast<double>(kValuesIq4nl[idx]);
                  double w = 1.0;
                  if (qopts.imatrix != nullptr && kc < qopts.imatrix_len &&
                      qopts.imatrix[kc] > 0.0f) {
                    w = static_cast<double>(qopts.imatrix[kc]);
                  }
                  num += w * static_cast<double>(x) * qv;
                  den += w * qv * qv;
                }
                if (den > 0.0) {
                  cur_d = static_cast<float>(num / den);
                }
              }
              double err = 0.0;
              for (uint64_t i = 0; i < 32 && (k_start + i) < k; ++i) {
                const uint64_t kc = k_start + i;
                const float x = row_src[kc];
                const uint8_t idx = nearest_iq4nl(x, cur_d);
                const double diff =
                    static_cast<double>(x - cur_d * static_cast<float>(kValuesIq4nl[idx]));
                double w = 1.0;
                if (qopts.imatrix != nullptr && kc < qopts.imatrix_len &&
                    qopts.imatrix[kc] > 0.0f) {
                  w = static_cast<double>(qopts.imatrix[kc]);
                }
                err += w * diff * diff;
              }
              if (err < best_err) {
                best_err = err;
                best_d = cur_d;
              }
            }
          }
          sub_d[ib] = best_d;
          const float abs_bd = std::fabs(best_d);
          max_abs_sub_d = std::max(max_abs_sub_d, abs_bd);
          if (abs_bd > 0.0f) {
            sum_abs_sub_d += abs_bd;
            ++nonzero_subs;
          }
        }

        uint16_t best_dh = 0u;
        int best_ls[8]{};
        if (max_abs_sub_d > 0.0f) {
          uint16_t dh_cands[3]{};
          int n_cands = 0;
          auto push_cand = [&](uint16_t h) {
            h = clamp_fp16_non_subnormal(h);
            if (h == 0u) return;
            for (int i = 0; i < n_cands; ++i) {
              if (dh_cands[i] == h) return;
            }
            if (n_cands < 3) dh_cands[n_cands++] = h;
          };

          if (max_abs_sub_d >= 127.0f * kFp16MinNormal) {
            push_cand(f32_to_fp16(max_abs_sub_d / 127.0f));
          } else if (max_abs_sub_d >= kFp16MinNormal) {
            const int ls_max = std::clamp(
                static_cast<int>(std::floor(max_abs_sub_d / kFp16MinNormal)), 1, 127);
            push_cand(f32_to_fp16(max_abs_sub_d / static_cast<float>(ls_max)));
            push_cand(kFp16MinNormalBits);
            if (nonzero_subs > 0) {
              const float mean_abs = sum_abs_sub_d / static_cast<float>(nonzero_subs);
              if (mean_abs >= kFp16MinNormal) {
                const int ls_mean = std::clamp(
                    static_cast<int>(std::floor(mean_abs / kFp16MinNormal)), 1, 127);
                push_cand(f32_to_fp16(mean_abs / static_cast<float>(ls_mean)));
              }
            }
          } else {
            push_cand(kFp16MinNormalBits);
          }

          double best_sb_err = 1e300;
          for (int ci = 0; ci < n_cands; ++ci) {
            const uint16_t cand_dh = dh_cands[ci];
            const float cand_d = fp16_to_f32(cand_dh);
            double sb_err = 0.0;
            int cand_ls[8]{};
            for (uint64_t ib = 0; ib < 8; ++ib) {
              const uint64_t k_start = sb * 256 + ib * 32;
              if (sub_amax[ib] == 0.0f) {
                cand_ls[ib] = 0;
                continue;
              }
              int ls_try[4]{};
              int n_ls = 0;
              auto push_ls = [&](int v) {
                v = std::clamp(v, -127, 127);
                for (int j = 0; j < n_ls; ++j) {
                  if (ls_try[j] == v) return;
                }
                if (n_ls < 4) ls_try[n_ls++] = v;
              };
              if (max_abs_sub_d < kFp16MinNormal) {
                push_ls(0);
                push_ls(1);
                push_ls(-1);
              } else {
                const int base_ls =
                    std::clamp(static_cast<int>(std::lrintf(sub_d[ib] / cand_d)), -127, 127);
                push_ls(base_ls);
                push_ls(base_ls - 1);
                push_ls(base_ls + 1);
                push_ls(0);
              }

              double ib_best_err = 1e300;
              int ib_best_ls = 0;
              for (int li = 0; li < n_ls; ++li) {
                const int ls_v = ls_try[li];
                const float eff_d = cand_d * static_cast<float>(ls_v);
                double err = 0.0;
                for (uint64_t i = 0; i < 32 && (k_start + i) < k; ++i) {
                  const uint64_t kc = k_start + i;
                  const float x = row_src[kc];
                  const float qval =
                      (eff_d != 0.0f)
                          ? eff_d * static_cast<float>(kValuesIq4nl[nearest_iq4nl(x, eff_d)])
                          : 0.0f;
                  const double diff = static_cast<double>(x - qval);
                  double w = 1.0;
                  if (qopts.imatrix != nullptr && kc < qopts.imatrix_len &&
                      qopts.imatrix[kc] > 0.0f) {
                    w = static_cast<double>(qopts.imatrix[kc]);
                  }
                  err += w * diff * diff;
                }
                if (err < ib_best_err) {
                  ib_best_err = err;
                  ib_best_ls = ls_v;
                }
              }
              cand_ls[ib] = ib_best_ls;
              sb_err += ib_best_err;
            }
            if (sb_err < best_sb_err) {
              best_sb_err = sb_err;
              best_dh = cand_dh;
              for (int ib = 0; ib < 8; ++ib) best_ls[ib] = cand_ls[ib];
            }
          }

          bool any_nonzero_ls = false;
          for (int ib = 0; ib < 8; ++ib) {
            if (best_ls[ib] != 0) any_nonzero_ls = true;
          }
          if (!any_nonzero_ls) best_dh = 0u;
        }

        const float d = fp16_to_f32(best_dh);
        p3[soa_sg8_idx(nb, sb, k_blocks_256, lane)] = best_dh;

        for (uint64_t ib = 0; ib < 8; ++ib) {
          const int ls = best_ls[ib];
          const uint64_t kb = sb * 8 + ib;
          p2[soa_sg8_idx(nb, kb, k_blocks_32, lane)] = static_cast<int8_t>(ls);
          const float eff_d = d * static_cast<float>(ls);
          for (uint64_t i = 0; i < 32; ++i) {
            const uint64_t kc = kb * 32 + i;
            const uint8_t idx =
                (kc < k && eff_d != 0.0f) ? nearest_iq4nl(row_src[kc], eff_d) : 8u;
            write_sg8_nibble(p1, k_blocks_32, r, kc, idx);
          }
        }
      }
    }
    return Result<void>::Ok();
  }

  if (dst_dtype == ArcjetDType::Q6_K_XE) {
    const uint64_t k_pad = align_up(k, 256);
    const uint64_t k_blocks_32 = k_pad / 32;
    const uint64_t k_blocks_16 = k_pad / 16;
    const uint64_t k_blocks_256 = k_pad / 256;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 64ULL);
    const size_t p3_bytes = static_cast<size_t>(nb_cnt * k_blocks_16 * 8ULL);
    const size_t p4_bytes = static_cast<size_t>(nb_cnt * k_blocks_256 * 16ULL);
    dst.assign(p1_bytes + p2_bytes + p3_bytes + p4_bytes, 0);
    auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
    auto* p2 = reinterpret_cast<uint32_t*>(dst.data() + p1_bytes);
    auto* p3 = reinterpret_cast<int8_t*>(dst.data() + p1_bytes + p2_bytes);
    auto* p4 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes + p2_bytes + p3_bytes);

    auto write_qh2 = [&](uint64_t r, uint64_t k_idx, uint8_t crumb) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      const uint64_t kb = k_idx >> 5;
      const uint64_t rem = k_idx & 31ULL;
      const uint64_t u = rem >> 4;
      const uint64_t pos = rem & 15ULL;
      const size_t widx = static_cast<size_t>((nb * k_blocks_32 + kb) * 16ULL + u * 8ULL + lane);
      p2[widx] |= (static_cast<uint32_t>(crumb & 3u) << (pos * 2ULL));
    };

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      for (uint64_t sb = 0; sb < k_blocks_256; ++sb) {
        float sub_scales[16]{};
        float max_sub_scale = 0.0f;
        for (uint64_t is16 = 0; is16 < 16; ++is16) {
          float amax = 0.0f;
          for (uint64_t i = 0; i < 16; ++i) {
            const uint64_t kc = sb * 256 + is16 * 16 + i;
            if (kc < k) amax = std::max(amax, std::fabs(src[r * k + kc]));
          }
          sub_scales[is16] = amax / 31.0f;
          max_sub_scale = std::max(max_sub_scale, sub_scales[is16]);
        }
        const uint16_t d_h = f32_to_fp16(max_sub_scale / 127.0f);
        const float d = fp16_to_f32(d_h);
        p4[soa_sg8_idx(nb, sb, k_blocks_256, lane)] = d_h;

        for (uint64_t is16 = 0; is16 < 16; ++is16) {
          int sc = 0;
          if (d != 0.0f) {
            sc = static_cast<int>(std::lrintf(sub_scales[is16] / d));
            sc = std::clamp(sc, -128, 127);
          }
          p3[soa_sg8_idx(nb, sb * 16 + is16, k_blocks_16, lane)] = static_cast<int8_t>(sc);
          const float eff_d = d * static_cast<float>(sc);
          const float inv_d = eff_d != 0.0f ? (1.0f / eff_d) : 0.0f;
          for (uint64_t i = 0; i < 16; ++i) {
            const uint64_t kc = sb * 256 + is16 * 16 + i;
            int q = 0;
            if (kc < k && eff_d != 0.0f) {
              q = static_cast<int>(std::lrintf(src[r * k + kc] * inv_d));
              q = std::clamp(q, -32, 31);
            }
            const uint8_t u6 = static_cast<uint8_t>(q + 32);
            write_sg8_nibble(p1, k_blocks_32, r, kc, u6 & 0x0Fu);
            write_qh2(r, kc, static_cast<uint8_t>((u6 >> 4) & 3u));
          }
        }
      }
    }
    return Result<void>::Ok();
  }

  if (dst_dtype == ArcjetDType::W6_XE || dst_dtype == ArcjetDType::W5_XE) {
    const bool is_w6 = (dst_dtype == ArcjetDType::W6_XE);
    const int bits = is_w6 ? 6 : 5;
    const int32_t half_lvl = is_w6 ? 32 : 16;
    const uint16_t gs = (group_size == 0) ? 64 : group_size;
    const uint64_t k_pad = is_w6 ? align_up(k, gs) : align_up(k, 64);
    const uint64_t k_blocks_32 = k_pad / 32;
    const uint64_t k_blocks_64 = k_pad / 64;
    const uint64_t num_kg = k_pad / gs;
    const uint64_t halves = gs / 32;  // 1 for g32, 2 for g64
    const size_t p1_bytes = is_w6 ? static_cast<size_t>(nb_cnt * k_blocks_32 * 192ULL)
                                  : static_cast<size_t>(nb_cnt * k_blocks_64 * 320ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * num_kg * 16ULL);
    dst.assign(p1_bytes + p2_bytes, 0);
    auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
    auto* p2 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes);

    constexpr int kZpTrials = 72;
    float zp_alphas[kZpTrials];
    const double zp_ratio = 1.12 / 0.5;
    for (int t = 0; t < kZpTrials; ++t) {
      zp_alphas[t] =
          static_cast<float>(0.5 * std::pow(zp_ratio, static_cast<double>(t) / (kZpTrials - 1)));
    }

    constexpr int kSymTrials = 121;
    float sym_alphas[kSymTrials];
    for (int t = 0; t < kSymTrials; ++t) {
      sym_alphas[t] = static_cast<float>(0.5 + (0.6 * static_cast<double>(t)) / (kSymTrials - 1));
    }

    std::vector<double> col_wt;
    const bool has_imat = (qopts.imatrix != nullptr && qopts.imatrix_len >= k);
    if (has_imat) {
      col_wt.resize(static_cast<size_t>(k), 1.0);
      double sum = 0.0;
      for (uint64_t c = 0; c < k; ++c) {
        const float v = qopts.imatrix[c];
        const double w = (std::isfinite(v) && v > 0.0f) ? static_cast<double>(v) : 0.0;
        col_wt[static_cast<size_t>(c)] = w;
        sum += w;
      }
      const double mean = (sum > 0.0) ? (sum / static_cast<double>(k)) : 1.0;
      for (double& w : col_wt) w /= mean;
    }

    const bool use_zp = qopts.scale_word_zp;
    const bool no_subnormal = qopts.zp_no_subnormal;

    parallel_chunks(qopts.threads, nb_cnt, 2, [&](uint64_t nb_begin, uint64_t nb_end) {
      int32_t q_final[64];
      int32_t q_s[64];
      double grp_wt[64];
      for (uint64_t nb = nb_begin; nb < nb_end; ++nb) {
        const uint64_t r_end = std::min<uint64_t>(n, (nb + 1) * 8);
        for (uint64_t r = nb * 8; r < r_end; ++r) {
          const uint64_t lane = r & 7ULL;
          const float* row_ptr = src + r * k;
          for (uint64_t g = 0; g < num_kg; ++g) {
            const uint64_t k_start = g * gs;
            const uint32_t valid_len =
                (k_start < k) ? static_cast<uint32_t>(std::min<uint64_t>(gs, k - k_start)) : 0u;
            const float* x = (valid_len > 0u) ? (row_ptr + k_start) : nullptr;

            bool use_grp_wt = false;
            if (has_imat && valid_len > 0u) {
              double gw_sum = 0.0;
              for (uint32_t i = 0; i < valid_len; ++i) {
                grp_wt[i] = col_wt[static_cast<size_t>(k_start + i)];
                gw_sum += grp_wt[i];
              }
              use_grp_wt = (gw_sum > 0.0);
            }

            uint16_t p2_word = 0;
            if (use_zp) {
              uint16_t final_s16 = 0;
              int32_t final_z = 0;
              search_scale_word_zp_group(bits, gs, valid_len, x, grp_wt, use_grp_wt, zp_alphas,
                                         kZpTrials, no_subnormal, p2_word, final_s16, final_z,
                                         q_final);
              for (uint16_t i = 0; i < gs; ++i) {
                q_s[i] = (q_final[i] + final_z) - half_lvl;
              }
            } else {
              search_sym_group(bits, gs, valid_len, x, grp_wt, use_grp_wt, sym_alphas, kSymTrials,
                               no_subnormal, p2_word, q_final);
              for (uint16_t i = 0; i < gs; ++i) {
                q_s[i] = q_final[i];
              }
            }

            p2[soa_sg8_idx(nb, g, num_kg, lane)] = p2_word;
            for (uint64_t h = 0; h < halves; ++h) {
              const uint64_t kb = g * halves + h;
              if (is_w6) {
                pack_w6_xe_k32_tile(p1, nb, kb, k_blocks_32, lane, q_s + h * 32);
              } else {
                pack_w5_xe_k32_subtile(p1, nb, kb >> 1, kb & 1ULL, k_blocks_64, lane,
                                       q_s + h * 32);
              }
            }
          }
        }
      }
    });
    return Result<void>::Ok();
  }

  return Result<void>::Err(ErrorCode::UNSUPPORTED, "unsupported target Xe dtype");
}

Result<void> pack_w4_xe_quantized(uint64_t n,
                                  uint64_t k,
                                  uint16_t group_size,
                                  const uint8_t* q_nk,
                                  const uint16_t* scales_fp16_ng,
                                  const uint16_t* zp_bias_fp16_ng,
                                  std::vector<uint8_t>& dst) {
  if (!q_nk || !scales_fp16_ng || n == 0 || k == 0 || group_size == 0 ||
      (group_size % 32) != 0 || (k % group_size) != 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "invalid args to pack_w4_xe_quantized (need k % group_size == 0)");
  }
  const bool has_zp = (zp_bias_fp16_ng != nullptr);
  uint64_t nk = 0;
  const uint64_t expected_bytes =
      xe_packed_matrix_bytes(ArcjetDType::W4_XE, n, k, group_size, 1, has_zp);
  if (!checked_mul_u64(n, k, nk) || expected_bytes == 0 ||
      expected_bytes > std::numeric_limits<size_t>::max()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "matrix dimensions overflow in pack_w4_xe_quantized");
  }
  const uint64_t n_pad = align_up(n, 8);
  const uint64_t nb_cnt = n_pad / 8;
  const uint64_t k_blocks_32 = k / 32;
  const uint64_t num_kg = k / group_size;
  const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
  const size_t p2_bytes = static_cast<size_t>(nb_cnt * num_kg * 16ULL);
  dst.assign(p1_bytes + p2_bytes * (has_zp ? 2ULL : 1ULL), 0);
  auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
  auto* p2 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes);
  auto* p3 = has_zp ? reinterpret_cast<uint16_t*>(dst.data() + p1_bytes + p2_bytes) : nullptr;
  for (uint64_t r = 0; r < n; ++r) {
    const uint64_t nb = r >> 3;
    const uint64_t lane = r & 7ULL;
    for (uint64_t c = 0; c < k; ++c) {
      write_sg8_nibble(p1, k_blocks_32, r, c, q_nk[r * k + c]);
    }
    for (uint64_t kg = 0; kg < num_kg; ++kg) {
      const size_t sidx = soa_sg8_idx(nb, kg, num_kg, lane);
      p2[sidx] = scales_fp16_ng[r * num_kg + kg];
      if (has_zp) p3[sidx] = zp_bias_fp16_ng[r * num_kg + kg];
    }
  }
  return Result<void>::Ok();
}

Result<void> dequant_xe_to_f32(ArcjetDType dtype,
                               uint16_t group_size,
                               uint64_t n,
                               uint64_t k,
                               const void* src,
                               std::vector<float>& dst,
                               bool has_zero_point,
                               bool scale_word_zp) {
  if (!src || n == 0 || k == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid args to dequant_xe_to_f32");
  }
  if (dtype == ArcjetDType::W4_XE && has_zero_point && scale_word_zp) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "W4_XE has_zero_point and scale_word_zp are mutually exclusive");
  }
  const bool supported_deq_dt =
      (dtype == ArcjetDType::FP32 || dtype == ArcjetDType::FP16_XE ||
       dtype == ArcjetDType::W8_XE || dtype == ArcjetDType::Q8_0_XE ||
       dtype == ArcjetDType::W4_XE || dtype == ArcjetDType::IQ4_XS_XE ||
       dtype == ArcjetDType::Q4_K_XE || dtype == ArcjetDType::Q5_K_XE ||
       dtype == ArcjetDType::Q6_K_XE || dtype == ArcjetDType::W6_XE ||
       dtype == ArcjetDType::W5_XE);
  if (!supported_deq_dt) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "unsupported Xe dtype in dequant");
  }
  uint64_t nk = 0;
  const uint64_t expected_bytes =
      xe_packed_matrix_bytes(dtype, n, k, group_size, 1, has_zero_point);
  if (!checked_mul_u64(n, k, nk) || nk > std::numeric_limits<size_t>::max() / sizeof(float) ||
      expected_bytes == 0 || expected_bytes > std::numeric_limits<size_t>::max()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "matrix dimensions overflow in dequant_xe_to_f32");
  }
  const uint8_t* sp = static_cast<const uint8_t*>(src);
  const uint64_t n_pad = align_up(n, 8);
  const uint64_t nb_cnt = n_pad / 8;
  dst.assign(static_cast<size_t>(nk), 0.0f);

  if (dtype == ArcjetDType::FP32) {
    std::memcpy(dst.data(), sp, static_cast<size_t>(n * k * 4ULL));
    return Result<void>::Ok();
  }

  if (dtype == ArcjetDType::FP16_XE) {
    const uint64_t k_pad = align_up(k, 16);
    const uint64_t k_blocks_16 = k_pad / 16;
    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      for (uint64_t c = 0; c < k; ++c) {
        const uint64_t kb = c >> 4;
        const uint64_t u = (c & 15ULL) >> 1;
        const uint32_t w = read_u32_le(sp + vnni2_word_idx(nb, kb, k_blocks_16, u, lane) * 4);
        const uint16_t h = static_cast<uint16_t>((c & 1ULL) ? (w >> 16) : (w & 0xFFFFu));
        dst[r * k + c] = fp16_to_f32(h);
      }
    }
    return Result<void>::Ok();
  }

  if (dtype == ArcjetDType::W8_XE || dtype == ArcjetDType::Q8_0_XE) {
    const uint16_t gs = (dtype == ArcjetDType::Q8_0_XE || group_size == 0) ? 32 : group_size;
    const uint64_t k_pad = align_up(k, gs);
    const uint64_t k_blocks_32 = k_pad / 32;
    const uint64_t num_kg = k_pad / gs;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 256ULL);
    const uint8_t* p1 = sp;
    const uint8_t* p2 = sp + p1_bytes;

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      for (uint64_t c = 0; c < k; ++c) {
        const uint64_t kb = c >> 5;
        const uint64_t u = (c & 31ULL) >> 2;
        const uint32_t w = read_u32_le(p1 + vnni4_word_idx(nb, kb, k_blocks_32, u, lane) * 4);
        const int8_t q = static_cast<int8_t>((w >> ((c & 3ULL) * 8ULL)) & 0xFFu);
        const float d = fp16_to_f32(read_u16_le(p2 + soa_sg8_idx(nb, c / gs, num_kg, lane) * 2));
        dst[r * k + c] = d * static_cast<float>(q);
      }
    }
    return Result<void>::Ok();
  }

  if (dtype == ArcjetDType::W4_XE) {
    const uint16_t gs = group_size == 0 ? 32 : group_size;
    const uint64_t k_pad = align_up(k, gs);
    const uint64_t k_blocks_32 = k_pad / 32;
    const uint64_t num_kg = k_pad / gs;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
    const uint8_t* p1 = sp;
    const uint8_t* p2 = sp + p1_bytes;
    const uint8_t* p3 = p2 + static_cast<size_t>(nb_cnt * num_kg * 16ULL);

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      for (uint64_t c = 0; c < k; ++c) {
        const uint32_t q = static_cast<uint32_t>(read_sg8_nibble(p1, k_blocks_32, r, c));
        const size_t sidx = soa_sg8_idx(nb, c / gs, num_kg, lane);
        if (scale_word_zp) {
          const uint16_t sw = read_u16_le(p2 + sidx * 2);
          const float d = fp16_to_f32(static_cast<uint16_t>((sw & 0x0FFFu) << 3));
          const int32_t z = static_cast<int32_t>(sw >> 12);
          dst[r * k + c] = d * static_cast<float>(static_cast<int32_t>(q) - z);
        } else {
          const float d = fp16_to_f32(read_u16_le(p2 + sidx * 2));
          if (has_zero_point) {
            const float zp = fp16_to_f32(read_u16_le(p3 + sidx * 2));
            dst[r * k + c] = static_cast<float>(q) * d - zp;
          } else {
            dst[r * k + c] = d * static_cast<float>(static_cast<int32_t>(q) - 8);
          }
        }
      }
    }
    return Result<void>::Ok();
  }

  if (dtype == ArcjetDType::IQ4_XS_XE) {
    const uint64_t k_pad = align_up(k, 256);
    const uint64_t k_blocks_32 = k_pad / 32;
    const uint64_t k_blocks_256 = k_pad / 256;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 8ULL);
    const uint8_t* p1 = sp;
    const uint8_t* p2 = sp + p1_bytes;
    const uint8_t* p3 = sp + p1_bytes + p2_bytes;

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      for (uint64_t c = 0; c < k; ++c) {
        const uint8_t idx = read_sg8_nibble(p1, k_blocks_32, r, c);
        const int8_t ls_off = static_cast<int8_t>(p2[soa_sg8_idx(nb, c / 32, k_blocks_32, lane)]);
        const float d = fp16_to_f32(read_u16_le(p3 + soa_sg8_idx(nb, c / 256, k_blocks_256, lane) * 2));
        dst[r * k + c] = d * static_cast<float>(ls_off) * static_cast<float>(kValuesIq4nl[idx]);
      }
    }
    return Result<void>::Ok();
  }

  if (dtype == ArcjetDType::Q4_K_XE) {
    const uint64_t k_pad = align_up(k, 256);
    const uint64_t k_blocks_32 = k_pad / 32;
    const uint64_t k_blocks_256 = k_pad / 256;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 16ULL);
    const uint8_t* p1 = sp;
    const uint8_t* p2 = sp + p1_bytes;
    const uint8_t* p3 = sp + p1_bytes + p2_bytes;

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      for (uint64_t c = 0; c < k; ++c) {
        const uint8_t q = read_sg8_nibble(p1, k_blocks_32, r, c);
        const uint16_t scm = read_u16_le(p2 + soa_sg8_idx(nb, c / 32, k_blocks_32, lane) * 2);
        const uint8_t sc = static_cast<uint8_t>(scm & 0xFFu);
        const uint8_t m = static_cast<uint8_t>(scm >> 8);
        const uint32_t dd = read_u32_le(p3 + soa_sg8_idx(nb, c / 256, k_blocks_256, lane) * 4);
        const float d = fp16_to_f32(static_cast<uint16_t>(dd & 0xFFFFu));
        const float dmin = fp16_to_f32(static_cast<uint16_t>(dd >> 16));
        dst[r * k + c] = d * static_cast<float>(sc) * static_cast<float>(q) -
                         dmin * static_cast<float>(m);
      }
    }
    return Result<void>::Ok();
  }

  if (dtype == ArcjetDType::Q5_K_XE) {
    const uint64_t k_pad = align_up(k, 256);
    const uint64_t k_blocks_32 = k_pad / 32;
    const uint64_t k_blocks_256 = k_pad / 256;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 32ULL);
    const size_t p3_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 16ULL);
    const uint8_t* p1 = sp;
    const uint8_t* p2 = sp + p1_bytes;
    const uint8_t* p3 = sp + p1_bytes + p2_bytes;
    const uint8_t* p4 = sp + p1_bytes + p2_bytes + p3_bytes;

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      for (uint64_t c = 0; c < k; ++c) {
        const uint8_t lo = read_sg8_nibble(p1, k_blocks_32, r, c);
        const uint32_t hi_w = read_u32_le(p2 + soa_sg8_idx(nb, c / 32, k_blocks_32, lane) * 4);
        const uint8_t hi = static_cast<uint8_t>(((hi_w >> (c & 31ULL)) & 1u) << 4);
        const uint16_t scm = read_u16_le(p3 + soa_sg8_idx(nb, c / 32, k_blocks_32, lane) * 2);
        const uint8_t sc = static_cast<uint8_t>(scm & 0xFFu);
        const uint8_t m = static_cast<uint8_t>(scm >> 8);
        const uint32_t dd = read_u32_le(p4 + soa_sg8_idx(nb, c / 256, k_blocks_256, lane) * 4);
        const float d = fp16_to_f32(static_cast<uint16_t>(dd & 0xFFFFu));
        const float dmin = fp16_to_f32(static_cast<uint16_t>(dd >> 16));
        dst[r * k + c] = d * static_cast<float>(sc) * static_cast<float>(lo | hi) -
                         dmin * static_cast<float>(m);
      }
    }
    return Result<void>::Ok();
  }

  if (dtype == ArcjetDType::Q6_K_XE) {
    const uint64_t k_pad = align_up(k, 256);
    const uint64_t k_blocks_32 = k_pad / 32;
    const uint64_t k_blocks_16 = k_pad / 16;
    const uint64_t k_blocks_256 = k_pad / 256;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 64ULL);
    const size_t p3_bytes = static_cast<size_t>(nb_cnt * k_blocks_16 * 8ULL);
    const uint8_t* p1 = sp;
    const uint8_t* p2 = sp + p1_bytes;
    const uint8_t* p3 = sp + p1_bytes + p2_bytes;
    const uint8_t* p4 = sp + p1_bytes + p2_bytes + p3_bytes;

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      for (uint64_t c = 0; c < k; ++c) {
        const uint8_t lo = read_sg8_nibble(p1, k_blocks_32, r, c);
        const uint64_t kb = c >> 5;
        const uint64_t rem = c & 31ULL;
        const uint64_t u = rem >> 4;
        const uint64_t pos = rem & 15ULL;
        const size_t widx = static_cast<size_t>((nb * k_blocks_32 + kb) * 16ULL + u * 8ULL + lane);
        const uint32_t hi_w = read_u32_le(p2 + widx * 4);
        const uint8_t hi = static_cast<uint8_t>((hi_w >> (pos * 2ULL)) & 3u);
        const int q = static_cast<int>(lo | (hi << 4)) - 32;
        const int8_t sc = static_cast<int8_t>(p3[soa_sg8_idx(nb, c / 16, k_blocks_16, lane)]);
        const float d = fp16_to_f32(read_u16_le(p4 + soa_sg8_idx(nb, c / 256, k_blocks_256, lane) * 2));
        dst[r * k + c] = d * static_cast<float>(sc) * static_cast<float>(q);
      }
    }
    return Result<void>::Ok();
  }

  if (dtype == ArcjetDType::W6_XE) {
    const uint16_t gs = (group_size == 0) ? 64 : group_size;
    const uint64_t k_pad = align_up(k, gs);
    const uint64_t k_blocks_32 = k_pad / 32;
    const uint64_t num_kg = k_pad / gs;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 192ULL);
    const uint8_t* p1 = sp;
    const uint8_t* p2 = sp + p1_bytes;

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      for (uint64_t kb = 0; kb < k_blocks_32; ++kb) {
        const uint64_t kg = (kb * 32ULL) / gs;
        const uint16_t sw = read_u16_le(p2 + soa_sg8_idx(nb, kg, num_kg, lane) * 2);
        const float sc = fp16_to_f32(
            has_zero_point ? static_cast<uint16_t>((sw & 0x03FFu) << 5) : sw);
        const int32_t zs = has_zero_point ? (static_cast<int32_t>(sw >> 10) - 32) : 0;

        const uint64_t base = (nb * k_blocks_32 + kb) * 48ULL + lane;
        const uint32_t d0 = read_u32_le(p1 + (base + 0ULL) * 4);
        const uint32_t d1 = read_u32_le(p1 + (base + 8ULL) * 4);
        const uint32_t d2 = read_u32_le(p1 + (base + 16ULL) * 4);
        const uint32_t d3 = read_u32_le(p1 + (base + 24ULL) * 4);
        const uint32_t d4 = read_u32_le(p1 + (base + 32ULL) * 4);
        const uint32_t d5 = read_u32_le(p1 + (base + 40ULL) * 4);

        const uint32_t b[8] = {
            d0 & 0xFCFCFCFCu,
            d1 & 0xFCFCFCFCu,
            d2 & 0xFCFCFCFCu,
            ((d2 << 6) & 0xC0C0C0C0u) | ((d0 << 2) & 0x0C0C0C0Cu) | ((d1 << 4) & 0x30303030u),
            d3 & 0xFCFCFCFCu,
            d4 & 0xFCFCFCFCu,
            d5 & 0xFCFCFCFCu,
            ((d5 << 6) & 0xC0C0C0C0u) | ((d3 << 2) & 0x0C0C0C0Cu) | ((d4 << 4) & 0x30303030u),
        };
        for (uint64_t u = 0; u < 8; ++u) {
          for (uint64_t v = 0; v < 4; ++v) {
            const uint64_t c = kb * 32ULL + u * 4ULL + v;
            if (c < k) {
              const int8_t q4 = static_cast<int8_t>((b[u] >> (v * 8)) & 0xFFu);
              const int32_t q_s = static_cast<int32_t>(q4) / 4;
              dst[static_cast<size_t>(r * k + c)] = sc * static_cast<float>(q_s - zs);
            }
          }
        }
      }
    }
    return Result<void>::Ok();
  }

  if (dtype == ArcjetDType::W5_XE) {
    const uint16_t gs = (group_size == 0) ? 64 : group_size;
    const uint64_t k_pad = align_up(k, 64);
    const uint64_t k_blocks_64 = k_pad / 64;
    const uint64_t num_kg = k_pad / gs;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_64 * 320ULL);
    const uint8_t* p1 = sp;
    const uint8_t* p2 = sp + p1_bytes;

    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      for (uint64_t k64 = 0; k64 < k_blocks_64; ++k64) {
        const uint64_t base = (nb * k_blocks_64 + k64) * 80ULL + lane;
        for (uint64_t sub = 0; sub < 2; ++sub) {
          const uint64_t kb = k64 * 2ULL + sub;
          const uint64_t kg = (kb * 32ULL) / gs;
          const uint16_t sw = read_u16_le(p2 + soa_sg8_idx(nb, kg, num_kg, lane) * 2);
          const float sc = fp16_to_f32(
              has_zero_point ? static_cast<uint16_t>((sw & 0x07FFu) << 4) : sw);
          const int32_t zs = has_zero_point ? (static_cast<int32_t>(sw >> 11) - 16) : 0;

          const uint64_t sb = base + sub * 40ULL;
          const uint32_t p0 = read_u32_le(p1 + (sb + 0ULL) * 4);
          const uint32_t pw1 = read_u32_le(p1 + (sb + 8ULL) * 4);
          const uint32_t pw2 = read_u32_le(p1 + (sb + 16ULL) * 4);
          const uint32_t pw3 = read_u32_le(p1 + (sb + 24ULL) * 4);
          const uint32_t qv = read_u32_le(p1 + (sb + 32ULL) * 4);

          const uint32_t b[8] = {
              p0 & 0xF8F8F8F8u,
              pw1 & 0xF8F8F8F8u,
              pw2 & 0xF8F8F8F8u,
              pw3 & 0xF8F8F8F8u,
              ((p0 << 5) & 0xE0E0E0E0u) | ((qv << 3) & 0x18181818u),
              ((pw1 << 5) & 0xE0E0E0E0u) | ((qv << 1) & 0x18181818u),
              ((pw2 << 5) & 0xE0E0E0E0u) | ((qv >> 1) & 0x18181818u),
              ((pw3 << 5) & 0xE0E0E0E0u) | ((qv >> 3) & 0x18181818u),
          };
          for (uint64_t u = 0; u < 8; ++u) {
            for (uint64_t v = 0; v < 4; ++v) {
              const uint64_t c = kb * 32ULL + u * 4ULL + v;
              if (c < k) {
                const int8_t q8 = static_cast<int8_t>((b[u] >> (v * 8)) & 0xFFu);
                const int32_t q_s = static_cast<int32_t>(q8) / 8;
                dst[static_cast<size_t>(r * k + c)] = sc * static_cast<float>(q_s - zs);
              }
            }
          }
        }
      }
    }
    return Result<void>::Ok();
  }

  return Result<void>::Err(ErrorCode::UNSUPPORTED, "unsupported Xe dtype in dequant");
}

Result<void> quantize_engram_rows_f32(ArcjetDType row_dtype,
                                      uint64_t num_rows,
                                      const float* src,
                                      std::vector<uint8_t>& dst) {
  if (!src) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "null src in quantize_engram_rows_f32");
  }
  const uint32_t stride = engram_row_byte_stride(row_dtype);
  if (stride == 0) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "unsupported Engram row_dtype");
  }
  dst.assign(static_cast<size_t>(num_rows * stride), 0);

  if (row_dtype == ArcjetDType::W4_ROW128) {
    // 4 blocks of 32 elements: [fp16 d (2B), 16B nibbles (low=j, high=j+16), q in [-8..7] + 8]
    for (uint64_t r = 0; r < num_rows; ++r) {
      const float* row = src + r * 128;
      uint8_t* out = dst.data() + r * 72;
      for (int b = 0; b < 4; ++b) {
        const float* blk_f = row + b * 32;
        uint8_t* blk_o = out + b * 18;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(blk_f[i]));
        const uint16_t d_h = f32_to_fp16(amax / 7.0f);
        const float d = fp16_to_f32(d_h);
        const float inv_d = d != 0.0f ? (1.0f / d) : 0.0f;
        std::memcpy(blk_o, &d_h, 2);
        for (int j = 0; j < 16; ++j) {
          int q0 = d != 0.0f ? static_cast<int>(std::lrintf(blk_f[j] * inv_d)) : 0;
          int q1 = d != 0.0f ? static_cast<int>(std::lrintf(blk_f[j + 16] * inv_d)) : 0;
          q0 = std::clamp(q0, -8, 7) + 8;
          q1 = std::clamp(q1, -8, 7) + 8;
          blk_o[2 + j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
        }
      }
    }
    return Result<void>::Ok();
  }

  if (row_dtype == ArcjetDType::Q8_0) {
    for (uint64_t r = 0; r < num_rows; ++r) {
      const float* row = src + r * 128;
      uint8_t* out = dst.data() + r * 136;
      for (int b = 0; b < 4; ++b) {
        const float* blk_f = row + b * 32;
        uint8_t* blk_o = out + b * 34;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(blk_f[i]));
        const uint16_t d_h = f32_to_fp16(amax / 127.0f);
        const float d = fp16_to_f32(d_h);
        const float inv_d = d != 0.0f ? (1.0f / d) : 0.0f;
        std::memcpy(blk_o, &d_h, 2);
        for (int i = 0; i < 32; ++i) {
          int q = d != 0.0f ? static_cast<int>(std::lrintf(blk_f[i] * inv_d)) : 0;
          blk_o[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(q, -127, 127)));
        }
      }
    }
    return Result<void>::Ok();
  }

  if (row_dtype == ArcjetDType::Q5_1) {
    for (uint64_t r = 0; r < num_rows; ++r) {
      const float* row = src + r * 128;
      uint8_t* out = dst.data() + r * 96;
      for (int b = 0; b < 4; ++b) {
        const float* blk_f = row + b * 32;
        uint8_t* blk_o = out + b * 24;
        float vmin = blk_f[0], vmax = blk_f[0];
        for (int i = 1; i < 32; ++i) {
          vmin = std::min(vmin, blk_f[i]);
          vmax = std::max(vmax, blk_f[i]);
        }
        const uint16_t d_h = f32_to_fp16((vmax - vmin) / 31.0f);
        const uint16_t m_h = f32_to_fp16(vmin);
        const float d = fp16_to_f32(d_h);
        const float m = fp16_to_f32(m_h);
        const float inv_d = d != 0.0f ? (1.0f / d) : 0.0f;
        std::memcpy(blk_o, &d_h, 2);
        std::memcpy(blk_o + 2, &m_h, 2);
        uint32_t qh = 0;
        for (int j = 0; j < 16; ++j) {
          int q0 = d != 0.0f ? static_cast<int>(std::lrintf((blk_f[j] - m) * inv_d)) : 0;
          int q1 = d != 0.0f ? static_cast<int>(std::lrintf((blk_f[j + 16] - m) * inv_d)) : 0;
          q0 = std::clamp(q0, 0, 31);
          q1 = std::clamp(q1, 0, 31);
          if (q0 & 16) qh |= (1u << j);
          if (q1 & 16) qh |= (1u << (j + 16));
          blk_o[8 + j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
        std::memcpy(blk_o + 4, &qh, 4);
      }
    }
    return Result<void>::Ok();
  }

  if (row_dtype == ArcjetDType::IQ4_NL) {
    for (uint64_t r = 0; r < num_rows; ++r) {
      const float* row = src + r * 128;
      uint8_t* out = dst.data() + r * 72;
      for (int b = 0; b < 4; ++b) {
        const float* blk_f = row + b * 32;
        uint8_t* blk_o = out + b * 18;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(blk_f[i]));
        const uint16_t d_h = f32_to_fp16(amax / 127.0f);
        const float d = fp16_to_f32(d_h);
        std::memcpy(blk_o, &d_h, 2);
        auto best_idx = [&](float val) -> uint8_t {
          if (d == 0.0f) return 8;
          uint8_t best = 0;
          float best_err = 1e30f;
          for (uint8_t k = 0; k < 16; ++k) {
            const float err = std::fabs(val - d * static_cast<float>(kValuesIq4nl[k]));
            if (err < best_err) {
              best_err = err;
              best = k;
            }
          }
          return best;
        };
        for (int j = 0; j < 16; ++j) {
          const uint8_t i0 = best_idx(blk_f[j]);
          const uint8_t i1 = best_idx(blk_f[j + 16]);
          blk_o[2 + j] = static_cast<uint8_t>(i0 | (i1 << 4));
        }
      }
    }
    return Result<void>::Ok();
  }

  return Result<void>::Err(ErrorCode::UNSUPPORTED, "unsupported Engram row_dtype");
}

Result<void> dequant_engram_rows_f32(ArcjetDType row_dtype,
                                     uint64_t num_rows,
                                     const void* src,
                                     std::vector<float>& dst) {
  if (!src) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "null src in dequant_engram_rows_f32");
  }
  dst.resize(static_cast<size_t>(num_rows * 128ULL));
  const auto* sp = static_cast<const uint8_t*>(src);

  if (row_dtype == ArcjetDType::IQ4_NL) {
    dequant_ggml_row_f32(GgmlType::IQ4_NL, sp, num_rows * 128ULL, dst.data());
    return Result<void>::Ok();
  }
  if (row_dtype == ArcjetDType::Q5_1) {
    dequant_ggml_row_f32(GgmlType::Q5_1, sp, num_rows * 128ULL, dst.data());
    return Result<void>::Ok();
  }
  if (row_dtype == ArcjetDType::Q8_0) {
    dequant_ggml_row_f32(GgmlType::Q8_0, sp, num_rows * 128ULL, dst.data());
    return Result<void>::Ok();
  }
  if (row_dtype == ArcjetDType::W4_ROW128) {
    for (uint64_t r = 0; r < num_rows; ++r) {
      const uint8_t* row_p = sp + r * 72;
      float* out = dst.data() + r * 128;
      for (int b = 0; b < 4; ++b) {
        const uint8_t* blk = row_p + b * 18;
        const float d = fp16_to_f32(read_u16_le(blk));
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
          out[b * 32 + j] = d * static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8);
          out[b * 32 + j + 16] = d * static_cast<float>(static_cast<int>(qs[j] >> 4) - 8);
        }
      }
    }
    return Result<void>::Ok();
  }
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "unsupported Engram row_dtype");
}

}  // namespace arcjet::pack
