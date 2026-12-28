#pragma once

#include <cmath>
#include <cstdint>

namespace arcjet {

/// Per-tensor online orthogonal FWHT rotation block size stored in `ArcjetTensorDesc::reserved`
/// and carried at runtime inside `QuantMatrixView`.
/// Replaces the legacy global `header_flags::kHadamardW4` boolean so individual tensors and layers
/// can independently enable or exempt FWHT rotations (protecting exempt heads, PLE, and MTP).
enum class RotationKind : uint8_t {
  NONE = 0,
  FWHT_256 = 1,
  FWHT_512 = 2,
  FWHT_2048 = 3,
  FWHT_4096 = 4,
};

/// Returns the block length (in elements) of a `RotationKind`, or `0` for `NONE` / invalid values.
constexpr uint32_t rotation_block_size(RotationKind kind) noexcept {
  switch (kind) {
    case RotationKind::FWHT_256:
      return 256u;
    case RotationKind::FWHT_512:
      return 512u;
    case RotationKind::FWHT_2048:
      return 2048u;
    case RotationKind::FWHT_4096:
      return 4096u;
    case RotationKind::NONE:
    default:
      return 0u;
  }
}

constexpr bool is_valid_rotation_kind(uint8_t raw) noexcept {
  return raw <= static_cast<uint8_t>(RotationKind::FWHT_4096);
}

constexpr const char* rotation_kind_name(RotationKind kind) noexcept {
  switch (kind) {
    case RotationKind::NONE:
      return "none";
    case RotationKind::FWHT_256:
      return "fwht256";
    case RotationKind::FWHT_512:
      return "fwht512";
    case RotationKind::FWHT_2048:
      return "fwht2048";
    case RotationKind::FWHT_4096:
      return "fwht4096";
  }
  return "invalid";
}

/// Runtime & offline descriptor for a matrix's input-space orthogonal rotation `Q = H_B D`.
/// - Offline weight transform: `W_rot = W * D * H_B` (per `B`-element block along `K`).
/// - Online activation transform:
///   * When `signs_online == false`: upstream weight/norm already folded `D` offline, so runtime
///     applies only `H_B` (`x_rot = H_B * (D * x)`).
///   * When `signs_online == true`: runtime applies deterministic `D(seed_id)` sign flips then
///     `H_B` (`x_rot = H_B * (D * x)`).
/// `seed_id` is ALWAYS derived deterministically via `rotation_derive_seed(site_tag, layer, sub)`
/// by both offline packer and runtime loader so online & offline signs can never diverge.
struct TensorRotationMeta {
  RotationKind kind = RotationKind::NONE;
  uint32_t seed_id = 0u;
  bool signs_online = false;

  constexpr bool enabled() const noexcept { return kind != RotationKind::NONE; }
  constexpr uint32_t block_size() const noexcept { return rotation_block_size(kind); }
  constexpr bool operator==(const TensorRotationMeta&) const noexcept = default;
};

// ----------------------------------------------------------------------------
// Bit-packing into unused bits [3..6] of `ArcjetTensorDesc::reserved` (`uint8_t`).
// Bits [0..2] (bit 0 = kTensorFlagHasZeroPoint, bit 1 = scale-word ZP, bit 2 = spare)
// and bit [7] (spare) are strictly preserved untouched.
// ----------------------------------------------------------------------------
inline constexpr uint8_t kTensorRotKindShift = 3u;
inline constexpr uint8_t kTensorRotKindMask = static_cast<uint8_t>(0x7u << kTensorRotKindShift);
inline constexpr uint8_t kTensorRotSignsOnlineBit = static_cast<uint8_t>(1u << 6);
inline constexpr uint8_t kTensorRotFlagsMask =
    static_cast<uint8_t>(kTensorRotKindMask | kTensorRotSignsOnlineBit);

/// Encodes `meta` into bits [3..6] of `existing_reserved`, preserving all other bits untouched.
constexpr uint8_t pack_tensor_rotation_flags(uint8_t existing_reserved,
                                             const TensorRotationMeta& meta) noexcept {
  const uint8_t base = static_cast<uint8_t>(existing_reserved & ~kTensorRotFlagsMask);
  if (!meta.enabled()) return base;
  const uint8_t kbits =
      static_cast<uint8_t>((static_cast<uint8_t>(meta.kind) & 0x7u) << kTensorRotKindShift);
  const uint8_t sbit = meta.signs_online ? kTensorRotSignsOnlineBit : 0u;
  return static_cast<uint8_t>(base | kbits | sbit);
}

/// Decodes rotation metadata from `reserved`. Returns `false` if bits [3..5] hold an unknown
/// `RotationKind` (fail-closed against corrupt or future incompatible containers).
constexpr bool try_unpack_tensor_rotation_flags(uint8_t reserved,
                                                uint32_t seed_id,
                                                TensorRotationMeta& out) noexcept {
  const uint8_t raw_kind =
      static_cast<uint8_t>((reserved & kTensorRotKindMask) >> kTensorRotKindShift);
  if (!is_valid_rotation_kind(raw_kind)) {
    out = TensorRotationMeta{};
    return false;
  }
  out.kind = static_cast<RotationKind>(raw_kind);
  if (out.kind == RotationKind::NONE) {
    out.seed_id = 0u;
    out.signs_online = false;
  } else {
    out.seed_id = seed_id;
    out.signs_online = (reserved & kTensorRotSignsOnlineBit) != 0u;
  }
  return true;
}

// ----------------------------------------------------------------------------
// Model-agnostic numeric site tags for deterministic seed derivation between
// offline packer and runtime loader (zero model-specific symbols in headers).
// ----------------------------------------------------------------------------
namespace rotation_site_tag {
inline constexpr uint32_t kSiteA = 1u;        // Recurrent output projection (4096)
inline constexpr uint32_t kSiteBMoe = 2u;     // Routed expert down projection (512)
inline constexpr uint32_t kSiteBShared = 3u;  // Shared expert down projection (512)
inline constexpr uint32_t kSiteC1 = 4u;       // Attention trunk input (2048, shared D)
inline constexpr uint32_t kSiteC2 = 5u;       // FFN trunk input (2048, shared D)
inline constexpr uint32_t kSiteDAttn = 6u;    // Attention mixer up projection (256, online D)
inline constexpr uint32_t kSiteDFfn = 7u;     // FFN mixer up projection (256, online D)
inline constexpr uint32_t kSiteE = 8u;        // Full-attention output projection (4096, online D)
}  // namespace rotation_site_tag

// ----------------------------------------------------------------------------
// Deterministic SplitMix64 seed derivation + 7-round Philox-2x32 sign generator.
// Bit-exact with `philox2x32_hash` in `src/kernels/xe/seq/xe_fwht_ops.cl`.
// ----------------------------------------------------------------------------
constexpr uint64_t splitmix64_mix(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

/// Derives a deterministic non-zero 32-bit `seed_id` for `(site_tag, layer_idx, sub_idx)`.
constexpr uint32_t rotation_derive_seed(uint32_t site_tag,
                                        uint32_t layer_idx,
                                        uint32_t sub_idx = 0u) noexcept {
  uint64_t h = splitmix64_mix(0x4152434A524F5431ULL ^ static_cast<uint64_t>(site_tag));
  h = splitmix64_mix(h ^ (static_cast<uint64_t>(layer_idx) << 32) ^ static_cast<uint64_t>(sub_idx));
  const uint32_t s = static_cast<uint32_t>(h ^ (h >> 32));
  return (s == 0u) ? 0x9E3779B9u : s;
}

/// 7-round Philox-2x32 mixer (32-bit native ALU on Intel Xe, zero 64-bit GPU multiplies).
/// Produces bit-identical hashes in C++20 and OpenCL C (`mul_hi`).
constexpr uint32_t philox2x32_hash(uint32_t seed_id, uint32_t idx) noexcept {
  constexpr uint32_t kPhiloxM = 0xD256D193u;
  constexpr uint32_t kPhiloxW = 0x9E3779B9u;
  uint32_t lo = idx;
  uint32_t hi = seed_id ^ 0xA5A55A5Au;
  uint32_t key = seed_id;
  for (int r = 0; r < 7; ++r) {
    const uint64_t prod = static_cast<uint64_t>(kPhiloxM) * static_cast<uint64_t>(lo);
    const uint32_t p_lo = static_cast<uint32_t>(prod);
    const uint32_t p_hi = static_cast<uint32_t>(prod >> 32);
    lo = p_hi ^ key ^ hi;
    hi = p_lo;
    key += kPhiloxW;
  }
  return lo ^ hi;
}

/// Deterministic sign bit (`0` -> `+1`, `1` -> `-1`) for `(seed_id, idx)`.
constexpr uint32_t rotation_sign_bit(uint32_t seed_id, uint32_t idx) noexcept {
  return philox2x32_hash(seed_id, idx) & 1u;
}

constexpr float rotation_sign_f32(uint32_t seed_id, uint32_t idx) noexcept {
  return rotation_sign_bit(seed_id, idx) != 0u ? -1.0f : 1.0f;
}

constexpr double rotation_sign_f64(uint32_t seed_id, uint32_t idx) noexcept {
  return rotation_sign_bit(seed_id, idx) != 0u ? -1.0 : 1.0;
}

// ----------------------------------------------------------------------------
// Orthonormal Sylvester Walsh-Hadamard Transform `H_n = (1/sqrt(n)) H_2^{\otimes m}`
// (symmetric orthogonal: `H_n^T = H_n = H_n^{-1}`).
// ----------------------------------------------------------------------------
template <typename Float>
inline bool fwht_inplace(Float* x, uint32_t n) noexcept {
  if (!x || n < 2u || (n & (n - 1u)) != 0u) return false;
  for (uint32_t h = 1u; h < n; h <<= 1u) {
    const uint32_t step = h << 1u;
    for (uint32_t i = 0u; i < n; i += step) {
      for (uint32_t j = 0u; j < h; ++j) {
        const Float a = x[i + j];
        const Float b = x[i + j + h];
        x[i + j] = a + b;
        x[i + j + h] = a - b;
      }
    }
  }
  const Float inv_sqrt_n = static_cast<Float>(1.0 / std::sqrt(static_cast<double>(n)));
  for (uint32_t i = 0u; i < n; ++i) x[i] *= inv_sqrt_n;
  return true;
}

inline bool fwht_inplace_f64(double* x, uint32_t n) noexcept { return fwht_inplace<double>(x, n); }
inline bool fwht_inplace_f32(float* x, uint32_t n) noexcept { return fwht_inplace<float>(x, n); }

}  // namespace arcjet
