#include "qwen4_kv_quant.h"

#include "prefix_disk_cache.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <string_view>

namespace arcjet::models::qwen4 {

Result<KvQuantMode> parse_kv_quant_mode(const char* env_value) {
  if (env_value == nullptr || env_value[0] == '\0') {
    return Result<KvQuantMode>::Ok(KvQuantMode::Fp16);
  }
  const std::string_view v(env_value);
  if (v == "fp16" || v == "FP16" || v == "f16" || v == "0") {
    return Result<KvQuantMode>::Ok(KvQuantMode::Fp16);
  }
  if (v == "q8g32" || v == "Q8G32" || v == "q8" || v == "1") {
    return Result<KvQuantMode>::Ok(KvQuantMode::Q8G32);
  }
  if (v == "nvfp4" || v == "NVFP4" || v == "fp4" || v == "FP4" || v == "2") {
    return Result<KvQuantMode>::Ok(KvQuantMode::NvFp4);
  }
  return Result<KvQuantMode>::Err(
      ErrorCode::INVALID_ARGUMENT,
      "Invalid ARCJET_KV_QUANT value '" + std::string(v) + "' (expected fp16, q8g32, or nvfp4)");
}

Result<uint32_t> parse_kv_pool_rows(const char* env_value, uint32_t max_seq_len) {
  if (max_seq_len == 0u) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "parse_kv_pool_rows: max_seq_len == 0");
  }
  if (env_value == nullptr || env_value[0] == '\0') {
    return Result<uint32_t>::Ok(max_seq_len);
  }
  // Reject leading/trailing whitespace, signs (+/-), or non-digit characters strictly.
  for (const char* p = env_value; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') {
      return Result<uint32_t>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "Invalid ARCJET_KV_POOL_ROWS value '" + std::string(env_value) + "'");
    }
  }
  errno = 0;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(env_value, &end, 10);
  if (errno == ERANGE || end == env_value || *end != '\0' || parsed == 0ULL ||
      parsed > static_cast<unsigned long long>(std::numeric_limits<uint32_t>::max())) {
    return Result<uint32_t>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "Invalid ARCJET_KV_POOL_ROWS value '" + std::string(env_value) + "'");
  }
  const uint32_t rows = static_cast<uint32_t>(parsed);
  if (rows < max_seq_len) {
    return Result<uint32_t>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "ARCJET_KV_POOL_ROWS (" + std::to_string(rows) +
            ") must be >= context_length (" + std::to_string(max_seq_len) + ")");
  }
  if ((rows % 64u) != 0u) {
    return Result<uint32_t>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "ARCJET_KV_POOL_ROWS (" + std::to_string(rows) + ") must be a multiple of 64");
  }
  return Result<uint32_t>::Ok(rows);
}

const char* kv_quant_mode_name(KvQuantMode mode) noexcept {
  if (mode == KvQuantMode::Q8G32) return "q8g32";
  if (mode == KvQuantMode::NvFp4) return "nvfp4";
  return "fp16";
}

uint64_t kv_head_bytes(uint32_t head_dim, KvQuantMode mode) noexcept {
  if (mode == KvQuantMode::Q8G32) {
    const uint64_t groups = static_cast<uint64_t>(head_dim) / kKvQ8GroupSize;
    return groups * kKvQ8GroupTotalBytes;
  }
  if (mode == KvQuantMode::NvFp4) {
    const uint64_t groups = static_cast<uint64_t>(head_dim) / kKvNvFp4GroupSize;
    return groups * kKvNvFp4GroupTotalBytes;
  }
  return static_cast<uint64_t>(head_dim) * 2ULL;
}

uint64_t kv_row_bytes(uint32_t num_kv_heads, uint32_t head_dim, KvQuantMode mode) noexcept {
  return static_cast<uint64_t>(num_kv_heads) * kv_head_bytes(head_dim, mode);
}

uint64_t qsa_layer_bytes_per_token(uint32_t num_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t indexer_head_dim,
                                   uint32_t kpool,
                                   KvQuantMode mode) noexcept {
  const uint64_t kv = kv_row_bytes(num_kv_heads, head_dim, mode);
  const uint64_t idx = static_cast<uint64_t>(indexer_head_dim) * 2ULL;
  const uint32_t kp = (kpool > 0u) ? kpool : 4u;
  return 2ULL * kv + idx + idx / kp;
}

std::string format_kv_ssd_key_tag(uint32_t num_kv_heads,
                                  uint32_t head_dim,
                                  KvQuantMode mode) {
  std::ostringstream oss;
  const char* suffix = "f16";
  if (mode == KvQuantMode::Q8G32) suffix = "q8g32";
  else if (mode == KvQuantMode::NvFp4) suffix = "nvfp4";
  oss << num_kv_heads << "x" << head_dim << suffix;
  return oss.str();
}

uint64_t QsaKvDiskGeometry::block_payload_bytes(uint32_t block_tokens,
                                                uint32_t num_qsa_layers,
                                                bool include_mtp) const noexcept {
  if (block_tokens == 0u || kpool == 0u) return 0ULL;
  const uint64_t layers =
      static_cast<uint64_t>(num_qsa_layers) + (include_mtp ? 1ULL : 0ULL);
  const uint64_t pool_rows = (static_cast<uint64_t>(block_tokens) + kpool - 1ULL) / kpool;
  const uint64_t per_layer = 2ULL * kv_row_bytes * static_cast<uint64_t>(block_tokens) +
                             idx_row_bytes * static_cast<uint64_t>(block_tokens) +
                             idx_row_bytes * pool_rows;
  return layers * per_layer;
}

QsaKvDiskGeometry qsa_kv_disk_geometry(uint32_t num_kv_heads,
                                       uint32_t head_dim,
                                       uint32_t indexer_head_dim,
                                       uint32_t compress_ratio,
                                       KvQuantMode mode) noexcept {
  QsaKvDiskGeometry g{};
  g.kv_row_bytes = kv_row_bytes(num_kv_heads, head_dim, mode);
  g.idx_row_bytes = static_cast<uint64_t>(indexer_head_dim) * 2ULL;
  g.kpool = (compress_ratio > 0u) ? compress_ratio : 4u;
  return g;
}

void build_qsa_kv_disk_sections(const QsaKvDiskGeometry& geom,
                                uint32_t tokens,
                                uint32_t num_qsa_layers,
                                bool include_mtp,
                                uint32_t mtp_slots,
                                uint32_t mtp_pool_rows,
                                std::vector<runtime::PrefixDiskSection>* sections_out,
                                bool mark_fp16_planes) {
  if (!sections_out) return;
  sections_out->clear();
  const uint32_t kp = (geom.kpool > 0u) ? geom.kpool : 4u;
  const uint64_t pool_rows = (static_cast<uint64_t>(tokens) + kp - 1ULL) / kp;
  sections_out->reserve(static_cast<size_t>(num_qsa_layers) * 4u + (include_mtp ? 4u : 0u));
  const runtime::PrefixDiskSection s_kv{geom.kv_row_bytes, tokens, 1u, false};
  const runtime::PrefixDiskSection s_idx{geom.idx_row_bytes, tokens, 1u, mark_fp16_planes};
  const runtime::PrefixDiskSection s_pool{geom.idx_row_bytes, pool_rows, kp, mark_fp16_planes};
  for (uint32_t l = 0; l < num_qsa_layers; ++l) {
    sections_out->push_back(s_kv);
    sections_out->push_back(s_kv);
    sections_out->push_back(s_idx);
    sections_out->push_back(s_pool);
  }
  if (include_mtp) {
    sections_out->push_back(runtime::PrefixDiskSection{geom.kv_row_bytes, mtp_slots, 1u, false});
    sections_out->push_back(runtime::PrefixDiskSection{geom.kv_row_bytes, mtp_slots, 1u, false});
    sections_out->push_back(
        runtime::PrefixDiskSection{geom.idx_row_bytes, mtp_slots, 1u, mark_fp16_planes});
    sections_out->push_back(
        runtime::PrefixDiskSection{geom.idx_row_bytes, mtp_pool_rows, kp, mark_fp16_planes});
  }
}

uint16_t f32_to_fp16_bits(float v) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  uint32_t mant = bits & 0x007FFFFFu;

  if (exp == 128) {
    // Inf or NaN
    if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
  }
  if (exp > 15) {
    // Overflow to Inf
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (exp >= -14) {
    // Normalized half (round-to-nearest-even)
    const uint32_t half_exp = static_cast<uint32_t>(exp + 15) << 10;
    const uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t res = sign | half_exp | half_mant;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u) != 0u)) {
      res += 1u;
    }
    return static_cast<uint16_t>(res);
  }
  if (exp >= -24) {
    // Subnormal half
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
    const uint32_t half_mant = mant >> shift;
    const uint32_t half_bit = 1u << (shift - 1u);
    const uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t res = sign | half_mant;
    if (rem > half_bit || (rem == half_bit && (half_mant & 1u) != 0u)) {
      res += 1u;
    }
    return static_cast<uint16_t>(res);
  }
  return static_cast<uint16_t>(sign);
}

float fp16_bits_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

void quantize_head_q8g32(const float* src, uint32_t head_dim, uint8_t* dst) noexcept {
  static constexpr float kFp16Max = 65504.0f;
  auto sanitize = [](float v) noexcept -> float {
    if (std::isnan(v)) return 0.0f;
    return std::clamp(v, -kFp16Max, kFp16Max);
  };

  const uint32_t num_groups = head_dim / kKvQ8GroupSize;
  uint8_t* codes = dst;
  uint8_t* meta = dst + head_dim;

  for (uint32_t g = 0u; g < num_groups; ++g) {
    const float* grp = src + g * kKvQ8GroupSize;
    float clean[kKvQ8GroupSize];
    clean[0] = sanitize(grp[0]);
    float vmin = clean[0];
    float vmax = clean[0];
    for (uint32_t i = 1u; i < kKvQ8GroupSize; ++i) {
      clean[i] = sanitize(grp[i]);
      vmin = std::min(vmin, clean[i]);
      vmax = std::max(vmax, clean[i]);
    }
    const float raw_scale = std::clamp((vmax - vmin) * (1.0f / 255.0f), 0.0f, kFp16Max);
    const uint16_t h_min = f32_to_fp16_bits(vmin);
    const uint16_t h_scale = f32_to_fp16_bits(raw_scale);
    const float f_min = fp16_bits_to_f32(h_min);
    const float f_scale = fp16_bits_to_f32(h_scale);
    const float inv_scale = (f_scale > 0.0f) ? (1.0f / f_scale) : 0.0f;

    uint8_t* c_dst = codes + g * kKvQ8GroupSize;
    for (uint32_t i = 0u; i < kKvQ8GroupSize; ++i) {
      const float scaled = (clean[i] - f_min) * inv_scale;
      const float rounded = std::nearbyint(scaled);
      const float clamped = std::clamp(rounded, 0.0f, 255.0f);
      c_dst[i] = static_cast<uint8_t>(clamped);
    }

    std::memcpy(meta + g * 4u + 0u, &h_scale, sizeof(uint16_t));
    std::memcpy(meta + g * 4u + 2u, &h_min, sizeof(uint16_t));
  }
}

void dequantize_head_q8g32(const uint8_t* src, uint32_t head_dim, float* dst) noexcept {
  const uint32_t num_groups = head_dim / kKvQ8GroupSize;
  const uint8_t* codes = src;
  const uint8_t* meta = src + head_dim;

  for (uint32_t g = 0u; g < num_groups; ++g) {
    uint16_t h_scale = 0u;
    uint16_t h_min = 0u;
    std::memcpy(&h_scale, meta + g * 4u + 0u, sizeof(uint16_t));
    std::memcpy(&h_min, meta + g * 4u + 2u, sizeof(uint16_t));
    const float f_scale = fp16_bits_to_f32(h_scale);
    const float f_min = fp16_bits_to_f32(h_min);

    const uint8_t* c_src = codes + g * kKvQ8GroupSize;
    float* out = dst + g * kKvQ8GroupSize;
    for (uint32_t i = 0u; i < kKvQ8GroupSize; ++i) {
      out[i] = std::fma(static_cast<float>(c_src[i]), f_scale, f_min);
    }
  }
}

float dot_q_k_q8g32(const float* q, const uint8_t* k_q8g32, uint32_t head_dim) noexcept {
  const uint32_t num_groups = head_dim / kKvQ8GroupSize;
  const uint8_t* codes = k_q8g32;
  const uint8_t* meta = k_q8g32 + head_dim;

  float total = 0.0f;
  for (uint32_t g = 0u; g < num_groups; ++g) {
    uint16_t h_scale = 0u;
    uint16_t h_min = 0u;
    std::memcpy(&h_scale, meta + g * 4u + 0u, sizeof(uint16_t));
    std::memcpy(&h_min, meta + g * 4u + 2u, sizeof(uint16_t));
    const float f_scale = fp16_bits_to_f32(h_scale);
    const float f_min = fp16_bits_to_f32(h_min);

    const float* qg = q + g * kKvQ8GroupSize;
    const uint8_t* cg = codes + g * kKvQ8GroupSize;
    float qk_acc = 0.0f;
    float q_sum = 0.0f;
    for (uint32_t i = 0u; i < kKvQ8GroupSize; ++i) {
      qk_acc = std::fma(qg[i], static_cast<float>(cg[i]), qk_acc);
      q_sum += qg[i];
    }
    total = std::fma(f_scale, qk_acc, std::fma(f_min, q_sum, total));
  }
  return total;
}

namespace {

inline float nvfp4_e2m1_decode_host(uint32_t nib) noexcept {
  const uint32_t m = nib & 7u;
  const uint32_t sgn = (nib & 8u) << 28;
  uint32_t bits = 0u;
  if (m == 1u) {
    bits = 0x3F000000u;
  } else if (m >= 2u) {
    bits = ((126u + (m >> 1)) << 23) | ((m & 1u) << 22);
  }
  const uint32_t out_bits = sgn | bits;
  float out = 0.0f;
  std::memcpy(&out, &out_bits, sizeof(out));
  return out;
}

inline uint32_t nvfp4_e2m1_encode_host(float v) noexcept {
  const uint32_t sgn = (v < 0.0f) ? 8u : 0u;
  const float a = std::fabs(v);
  uint32_t code = 7u;
  if (a <= 0.25f) code = 0u;
  else if (a < 0.75f) code = 1u;
  else if (a <= 1.25f) code = 2u;
  else if (a < 1.75f) code = 3u;
  else if (a <= 2.5f) code = 4u;
  else if (a < 3.5f) code = 5u;
  else if (a <= 5.0f) code = 6u;
  return sgn | code;
}

inline float fp8_e4m3_to_f32_host(uint8_t b) noexcept {
  const uint32_t exp_bits = (static_cast<uint32_t>(b) >> 3) & 0xFu;
  const uint32_t mant = static_cast<uint32_t>(b) & 0x7u;
  if (exp_bits == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
  if (exp_bits == 15u && mant == 7u) return 448.0f;
  const uint32_t f32_bits = ((exp_bits + 120u) << 23) | (mant << 20);
  float out = 0.0f;
  std::memcpy(&out, &f32_bits, sizeof(out));
  return out;
}

inline uint8_t f32_to_fp8_e4m3_pos_host(float x) noexcept {
  if (!(x > 0.0f)) return 0u;
  if (x >= 448.0f) return 0x7Eu;
  uint32_t bits = 0u;
  std::memcpy(&bits, &x, sizeof(bits));
  const int32_t e = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  const uint32_t mant = bits & 0x7FFFFFu;
  if (e < -9) return 0x01u;
  if (e <= -7) {
    const float sc = x * 512.0f;
    const uint32_t m = static_cast<uint32_t>(std::clamp(std::ceil(sc), 1.0f, 8.0f));
    if (m >= 8u) return 0x08u;
    return static_cast<uint8_t>(m);
  }
  uint32_t e4 = static_cast<uint32_t>(e + 7);
  uint32_t m3 = (mant + 0xFFFFFu) >> 20;
  if (m3 >= 8u) {
    m3 = 0u;
    e4 += 1u;
  }
  if (e4 > 15u || (e4 == 15u && m3 >= 7u)) return 0x7Eu;
  return static_cast<uint8_t>((e4 << 3) | m3);
}

}  // namespace

void quantize_head_nvfp4(const float* src, uint32_t head_dim, uint8_t* dst) noexcept {
  static constexpr float kFp16Max = 65504.0f;
  auto sanitize = [](float v) noexcept -> float {
    if (std::isnan(v)) return 0.0f;
    return std::clamp(v, -kFp16Max, kFp16Max);
  };

  const uint32_t num_groups = head_dim / kKvNvFp4GroupSize;
  uint8_t* codes = dst;
  uint8_t* scales = dst + (head_dim >> 1);

  for (uint32_t g = 0u; g < num_groups; ++g) {
    const uint32_t base = g * kKvNvFp4GroupSize;
    float clean[kKvNvFp4GroupSize];
    float amax = 0.0f;
    for (uint32_t i = 0u; i < kKvNvFp4GroupSize; ++i) {
      clean[i] = sanitize(src[base + i]);
      amax = std::max(amax, std::fabs(clean[i]));
    }
    const uint8_t e4m3 = f32_to_fp8_e4m3_pos_host(amax * (1.0f / 6.0f));
    const float sc = fp8_e4m3_to_f32_host(e4m3);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    uint8_t* c_dst = codes + (base >> 1);
    for (uint32_t i = 0u; i < kKvNvFp4GroupSize; i += 2u) {
      const uint32_t lo = nvfp4_e2m1_encode_host(clean[i] * inv);
      const uint32_t hi = nvfp4_e2m1_encode_host(clean[i + 1u] * inv);
      c_dst[i >> 1] = static_cast<uint8_t>(lo | (hi << 4));
    }
    scales[g] = e4m3;
  }
}

void dequantize_head_nvfp4(const uint8_t* src, uint32_t head_dim, float* dst) noexcept {
  const uint32_t num_groups = head_dim / kKvNvFp4GroupSize;
  const uint8_t* codes = src;
  const uint8_t* scales = src + (head_dim >> 1);

  for (uint32_t g = 0u; g < num_groups; ++g) {
    const uint32_t base = g * kKvNvFp4GroupSize;
    const float sc = fp8_e4m3_to_f32_host(scales[g]);
    const uint8_t* c_src = codes + (base >> 1);
    float* out = dst + base;
    for (uint32_t i = 0u; i < kKvNvFp4GroupSize; i += 2u) {
      const uint8_t byte = c_src[i >> 1];
      out[i] = nvfp4_e2m1_decode_host(byte & 0x0Fu) * sc;
      out[i + 1u] = nvfp4_e2m1_decode_host((byte >> 4) & 0x0Fu) * sc;
    }
  }
}

float dot_q_k_nvfp4(const float* q, const uint8_t* k_nvfp4, uint32_t head_dim) noexcept {
  const uint32_t num_groups = head_dim / kKvNvFp4GroupSize;
  const uint8_t* codes = k_nvfp4;
  const uint8_t* scales = k_nvfp4 + (head_dim >> 1);

  float total = 0.0f;
  for (uint32_t g = 0u; g < num_groups; ++g) {
    const uint32_t base = g * kKvNvFp4GroupSize;
    const float sc = fp8_e4m3_to_f32_host(scales[g]);
    const uint8_t* c_src = codes + (base >> 1);
    const float* qg = q + base;
    float acc = 0.0f;
    for (uint32_t i = 0u; i < kKvNvFp4GroupSize; i += 2u) {
      const uint8_t byte = c_src[i >> 1];
      const float k0 = nvfp4_e2m1_decode_host(byte & 0x0Fu);
      const float k1 = nvfp4_e2m1_decode_host((byte >> 4) & 0x0Fu);
      acc = std::fma(qg[i], k0, std::fma(qg[i + 1u], k1, acc));
    }
    total = std::fma(sc, acc, total);
  }
  return total;
}

}  // namespace arcjet::models::qwen4
