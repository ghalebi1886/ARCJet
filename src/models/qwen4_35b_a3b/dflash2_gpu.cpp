#include "dflash2_gpu.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "arcjet/checksum.h"
#include "arcjet/format.h"
#include "arcjet/format_io.h"
#include "dflash2_weights.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

namespace arcjet::models::qwen4 {

namespace {

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
  return (v + a - 1ULL) & ~(a - 1ULL);
}

inline uint16_t f32_to_fp16(float f) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u));
  }
  const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
  if (new_exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (new_exp <= 0) {
    if (new_exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
    uint32_t half_m = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t mid = 1u << (shift - 1u);
    if (rem > mid || (rem == mid && (half_m & 1u))) {
      ++half_m;
    }
    return static_cast<uint16_t>(sign | half_m);
  }
  uint32_t h_exp = static_cast<uint32_t>(new_exp);
  uint32_t h_mant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
    ++h_mant;
    if (h_mant == 0x0400u) {
      h_mant = 0u;
      ++h_exp;
      if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (h_exp << 10) | (h_mant & 0x03FFu));
}

inline float fp16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp_bits = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0u;
  if (exp_bits == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 15u + 1u;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp_bits == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp_bits + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline float bf16_to_f32(uint16_t b) noexcept {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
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

inline void write_sg8_nibble(uint32_t* plane1,
                             uint64_t k_blocks_32,
                             uint64_t n,
                             uint64_t k,
                             uint8_t val) noexcept {
  const uint64_t nb = n >> 3;
  const uint64_t lane = n & 7ULL;
  const uint64_t kb = k >> 5;
  const uint64_t rem = k & 31ULL;
  const uint64_t u = rem >> 3;
  const uint64_t nib = rem & 7ULL;
  const size_t widx = static_cast<size_t>((nb * k_blocks_32 + kb) * 32ULL + u * 8ULL + lane);
  plane1[widx] |= (static_cast<uint32_t>(val & 0x0Fu) << (nib * 4ULL));
}

enum class Dflash2FileKind : uint8_t {
  kSafetensors = 0,
  kArcjetDflash2 = 1,  // Ticket 01 "ARCD2\0\0\1"
  kArcjetLegacy = 2,   // Legacy v1 "ARCJ\0\0\0\1"
};

Dflash2FileKind detect_weights_file_kind(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return Dflash2FileKind::kSafetensors;
  char magic[8] = {};
  const size_t got = std::fread(magic, 1u, 8u, f);
  std::fclose(f);
  if (got != 8u) return Dflash2FileKind::kSafetensors;
  static constexpr char kMagicD2[8] = {'A', 'R', 'C', 'D', '2', '\0', '\0', '\1'};
  static constexpr char kMagicV1[8] = {'A', 'R', 'C', 'J', '\0', '\0', '\0', '\1'};
  if (std::memcmp(magic, kMagicD2, 8u) == 0) return Dflash2FileKind::kArcjetDflash2;
  if (std::memcmp(magic, kMagicV1, 8u) == 0) return Dflash2FileKind::kArcjetLegacy;
  return Dflash2FileKind::kSafetensors;
}

bool seek_u64(std::FILE* fp, uint64_t offset) noexcept {
  if (offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) return false;
  return ::fseeko(fp, static_cast<off_t>(offset), SEEK_SET) == 0;
}

bool tensor_name_nul_terminated(const ArcjetTensorDesc& td) noexcept {
  return std::memchr(td.name, '\0', sizeof(td.name)) != nullptr;
}

bool is_norm_or_conv_base_tensor(const std::string& name) {
  if (name == "hidden_norm.weight" || name == "norm.weight") return true;
  auto ends = [&name](const char* sfx) {
    const size_t n = std::strlen(sfx);
    return name.size() >= n && name.compare(name.size() - n, n, sfx) == 0;
  };
  return ends("layernorm.weight") || ends("_norm.weight") || ends(".base_kernel");
}

bool is_codebook_tensor(const std::string& name) {
  return name == "candidate_selector.predecessor_codebook" ||
         name == "candidate_selector.successor_codebook";
}

Result<xe::dflash2::CodebookDType> resolve_container_codebook_dtype(const ArcjetTensorDesc& td) {
  const auto dt = static_cast<ArcjetDType>(td.dtype);
  const auto lay = static_cast<ArcjetLayout>(td.layout);
  if (dt == ArcjetDType::FP32) return Result<xe::dflash2::CodebookDType>::Ok(xe::dflash2::CodebookDType::kFP32);
  if (dt == ArcjetDType::FP16_XE) return Result<xe::dflash2::CodebookDType>::Ok(xe::dflash2::CodebookDType::kFP16);
  if (dt == ArcjetDType::W8_XE || dt == ArcjetDType::Q8_0_XE) {
    if (td.quant_group_size != 0u && td.quant_group_size != 32u) {
      return Result<xe::dflash2::CodebookDType>::Err(
          ErrorCode::UNSUPPORTED, "W8_XE codebook only supports group_size=32");
    }
    return Result<xe::dflash2::CodebookDType>::Ok(xe::dflash2::CodebookDType::kW8XE);
  }
  if (dt == ArcjetDType::W4_XE) {
    if (td.quant_group_size != 0u && td.quant_group_size != 32u) {
      return Result<xe::dflash2::CodebookDType>::Err(
          ErrorCode::UNSUPPORTED, "W4_XE codebook only supports group_size=32");
    }
    if (lay == ArcjetLayout::ROW_MAJOR) {
      return Result<xe::dflash2::CodebookDType>::Ok(xe::dflash2::CodebookDType::kW4G32);
    }
    return Result<xe::dflash2::CodebookDType>::Ok(xe::dflash2::CodebookDType::kW4XE);
  }
  return Result<xe::dflash2::CodebookDType>::Err(ErrorCode::UNSUPPORTED,
                                                 "unsupported container codebook dtype");
}

Result<void> validate_container_tensor_desc(const ArcjetTensorDesc& td,
                                            const Dflash2ExpectedTensor& exp) {
  if (!tensor_name_nul_terminated(td)) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "container tensor name is not NUL-terminated");
  }
  if (td.ndim != exp.shape.size()) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "container tensor ndim mismatch: " + exp.name);
  }
  uint64_t numel = 1ULL;
  for (size_t d = 0; d < exp.shape.size(); ++d) {
    if (td.shape[d] != static_cast<uint64_t>(exp.shape[d])) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "container tensor shape mismatch: " + exp.name);
    }
    if (exp.shape[d] != 0u && numel > (1ULL << 40) / exp.shape[d]) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "container tensor numel overflow: " + exp.name);
    }
    numel *= exp.shape[d];
  }
  const auto dt = static_cast<ArcjetDType>(td.dtype);
  if (is_norm_or_conv_base_tensor(exp.name)) {
    if (dt != ArcjetDType::FP32 || td.byte_size != numel * sizeof(float)) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "container norm/conv_base must be FP32 with exact byte size: " +
                                   exp.name);
    }
    return Result<void>::Ok();
  }
  if (is_codebook_tensor(exp.name)) {
    auto cdt = resolve_container_codebook_dtype(td);
    if (!cdt.ok()) return Result<void>::Err(cdt.error(), cdt.message());
    const uint64_t expected_bytes =
        dflash2_packed_codebook_bytes(cdt.value(), exp.shape[0], exp.shape[1]);
    if (td.byte_size != expected_bytes) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "container codebook byte_size mismatch: " + exp.name);
    }
    return Result<void>::Ok();
  }
  // 2D linear projection matrix.
  if (exp.shape.size() != 2u) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "unexpected rank for linear tensor: " + exp.name);
  }
  const uint16_t gs = (td.quant_group_size == 0u) ? 32u : td.quant_group_size;
  const uint64_t expected_bytes = dflash2_packed_matrix_bytes(dt, exp.shape[0], exp.shape[1], gs);
  if (expected_bytes == 0ULL || td.byte_size != expected_bytes) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "container linear byte_size mismatch: " + exp.name);
  }
  return Result<void>::Ok();
}

Result<std::vector<float>> read_safetensors_bf16_as_f32(std::FILE* fp,
                                                        uint64_t data_base,
                                                        const Dflash2TensorInfo& info) {
  const uint64_t numel = info.numel();
  if (numel > (1ULL << 32) || info.nbytes() != numel * 2ULL) {
    return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                           "invalid BF16 tensor byte size: " + info.name);
  }
  if (data_base > std::numeric_limits<uint64_t>::max() - info.data_begin) {
    return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                           "safetensors offset overflow: " + info.name);
  }
  const uint64_t file_off = data_base + info.data_begin;
  if (!seek_u64(fp, file_off)) {
    return Result<std::vector<float>>::Err(ErrorCode::IO_ERROR,
                                           "failed seeking to tensor: " + info.name);
  }
  std::vector<uint16_t> raw(static_cast<size_t>(numel));
  if (std::fread(raw.data(), sizeof(uint16_t), raw.size(), fp) != raw.size()) {
    return Result<std::vector<float>>::Err(ErrorCode::IO_ERROR,
                                           "failed reading tensor payload: " + info.name);
  }
  std::vector<float> out(static_cast<size_t>(numel));
  for (size_t i = 0; i < raw.size(); ++i) {
    out[i] = bf16_to_f32(raw[i]);
  }
  return Result<std::vector<float>>::Ok(std::move(out));
}

Result<std::vector<uint8_t>> read_safetensors_raw_bytes(std::FILE* fp,
                                                        uint64_t data_base,
                                                        const Dflash2TensorInfo& info) {
  if (data_base > std::numeric_limits<uint64_t>::max() - info.data_begin) {
    return Result<std::vector<uint8_t>>::Err(ErrorCode::CORRUPT_FORMAT,
                                             "safetensors offset overflow: " + info.name);
  }
  const uint64_t file_off = data_base + info.data_begin;
  if (!seek_u64(fp, file_off)) {
    return Result<std::vector<uint8_t>>::Err(ErrorCode::IO_ERROR,
                                             "failed seeking to tensor: " + info.name);
  }
  std::vector<uint8_t> raw(static_cast<size_t>(info.nbytes()));
  if (std::fread(raw.data(), 1u, raw.size(), fp) != raw.size()) {
    return Result<std::vector<uint8_t>>::Err(ErrorCode::IO_ERROR,
                                             "failed reading raw tensor: " + info.name);
  }
  return Result<std::vector<uint8_t>>::Ok(std::move(raw));
}

std::string layer_tensor_name(uint32_t l, const char* suffix) {
  return "layers." + std::to_string(l) + "." + suffix;
}

Result<void> check_linear_dtype_supported(ArcjetDType dtype, uint16_t gs) {
  switch (dtype) {
    case ArcjetDType::FP32:
    case ArcjetDType::FP16_XE:
      return Result<void>::Ok();
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE:
    case ArcjetDType::W4_XE: {
      const uint16_t eff = (dtype == ArcjetDType::Q8_0_XE || gs == 0u) ? 32u : gs;
      if (eff % 32u != 0u) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "DFlash2 linear group_size must be multiple of 32");
      }
      return Result<void>::Ok();
    }
    default:
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "unsupported DFlash2 linear quantization dtype");
  }
}

uint64_t bump_align(uint64_t& cursor, uint64_t bytes, uint64_t align = 256ULL) noexcept {
  cursor = align_up_u64(cursor, align);
  const uint64_t off = cursor;
  cursor += bytes;
  return off;
}

}  // namespace

// ============================================================================
// Self-contained Xe-Tile Packing Helpers
// ============================================================================

uint64_t dflash2_packed_matrix_bytes(ArcjetDType dtype,
                                     uint32_t rows,
                                     uint32_t cols,
                                     uint16_t group_size) noexcept {
  const uint64_t n = rows;
  const uint64_t k = cols;
  const uint64_t n_pad = align_up_u64(n, 8ULL);
  const uint64_t nb_cnt = n_pad / 8ULL;
  switch (dtype) {
    case ArcjetDType::FP32:
      return n * k * 4ULL;
    case ArcjetDType::FP16_XE: {
      const uint64_t k_pad = align_up_u64(k, 16ULL);
      return nb_cnt * (k_pad / 16ULL) * 256ULL;
    }
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE: {
      const uint64_t gs = (dtype == ArcjetDType::Q8_0_XE || group_size == 0u) ? 32ULL : group_size;
      const uint64_t k_pad = align_up_u64(k, gs);
      const uint64_t p1 = nb_cnt * (k_pad / 32ULL) * 256ULL;
      const uint64_t p2 = nb_cnt * (k_pad / gs) * 16ULL;
      return p1 + p2;
    }
    case ArcjetDType::W4_XE: {
      const uint64_t gs = (group_size == 0u) ? 32ULL : group_size;
      const uint64_t k_pad = align_up_u64(k, gs);
      const uint64_t p1 = nb_cnt * (k_pad / 32ULL) * 128ULL;
      const uint64_t p2 = nb_cnt * (k_pad / gs) * 16ULL;
      return p1 + p2;
    }
    default:
      return 0ULL;
  }
}

Result<void> dflash2_pack_matrix_f32(ArcjetDType dtype,
                                     uint16_t group_size,
                                     uint32_t rows,
                                     uint32_t cols,
                                     const float* src,
                                     std::vector<uint8_t>& dst) {
  if (!src || rows == 0u || cols == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dflash2_pack_matrix_f32: invalid args");
  }
  auto chk = check_linear_dtype_supported(dtype, group_size);
  if (!chk.ok()) return chk;

  const uint64_t n = rows;
  const uint64_t k = cols;
  const uint64_t n_pad = align_up_u64(n, 8ULL);
  const uint64_t nb_cnt = n_pad / 8ULL;

  if (dtype == ArcjetDType::FP32) {
    dst.resize(static_cast<size_t>(n * k * 4ULL));
    std::memcpy(dst.data(), src, dst.size());
    return Result<void>::Ok();
  }

  if (dtype == ArcjetDType::FP16_XE) {
    const uint64_t k_pad = align_up_u64(k, 16ULL);
    const uint64_t k_blocks_16 = k_pad / 16ULL;
    dst.assign(static_cast<size_t>(nb_cnt * k_blocks_16 * 256ULL), 0u);
    auto* words = reinterpret_cast<uint32_t*>(dst.data());
    for (uint64_t r = 0; r < n; ++r) {
      const uint64_t nb = r >> 3;
      const uint64_t lane = r & 7ULL;
      for (uint64_t kb = 0; kb < k_blocks_16; ++kb) {
        for (uint64_t u = 0; u < 8ULL; ++u) {
          const uint64_t k0 = kb * 16ULL + u * 2ULL;
          const uint16_t h0 = (k0 < k) ? f32_to_fp16(src[r * k + k0]) : 0u;
          const uint16_t h1 = (k0 + 1ULL < k) ? f32_to_fp16(src[r * k + k0 + 1ULL]) : 0u;
          words[vnni2_word_idx(nb, kb, k_blocks_16, u, lane)] =
              static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        }
      }
    }
    return Result<void>::Ok();
  }

  if (dtype == ArcjetDType::W8_XE || dtype == ArcjetDType::Q8_0_XE) {
    const uint64_t gs = (dtype == ArcjetDType::Q8_0_XE || group_size == 0u) ? 32ULL : group_size;
    const uint64_t k_pad = align_up_u64(k, gs);
    const uint64_t k_blocks_32 = k_pad / 32ULL;
    const uint64_t num_kg = k_pad / gs;
    const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 256ULL);
    const size_t p2_bytes = static_cast<size_t>(nb_cnt * num_kg * 16ULL);
    dst.assign(p1_bytes + p2_bytes, 0u);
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
        for (uint64_t sub = 0; sub < gs / 32ULL; ++sub) {
          const uint64_t kb = kg * (gs / 32ULL) + sub;
          for (uint64_t u = 0; u < 8ULL; ++u) {
            uint32_t packed = 0u;
            for (uint64_t b = 0; b < 4ULL; ++b) {
              const uint64_t kc = kb * 32ULL + u * 4ULL + b;
              int32_t q = 0;
              if (kc < k && d != 0.0f) {
                q = static_cast<int32_t>(std::lrintf(src[r * k + kc] * inv_d));
                q = std::clamp(q, -127, 127);
              }
              packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)))
                         << (b * 8ULL));
            }
            p1[vnni4_word_idx(nb, kb, k_blocks_32, u, lane)] = packed;
          }
        }
      }
    }
    return Result<void>::Ok();
  }

  // W4_XE symmetric (matches repack_xe.cpp & xe_quant_dequant.h).
  const uint64_t gs = (group_size == 0u) ? 32ULL : group_size;
  const uint64_t k_pad = align_up_u64(k, gs);
  const uint64_t k_blocks_32 = k_pad / 32ULL;
  const uint64_t num_kg = k_pad / gs;
  const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
  const size_t p2_bytes = static_cast<size_t>(nb_cnt * num_kg * 16ULL);
  dst.assign(p1_bytes + p2_bytes, 0u);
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
      const uint16_t d_h = f32_to_fp16(amax / 7.0f);
      const float d = fp16_to_f32(d_h);
      p2[soa_sg8_idx(nb, kg, num_kg, lane)] = d_h;
      const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
      for (uint64_t i = 0; i < gs; ++i) {
        const uint64_t kc = k_start + i;
        int32_t q = 0;
        if (kc < k && d != 0.0f) {
          q = static_cast<int32_t>(std::lrintf(src[r * k + kc] * inv_d));
          q = std::clamp(q, -8, 7);
        }
        write_sg8_nibble(p1, k_blocks_32, r, kc, static_cast<uint8_t>(q + 8));
      }
    }
  }
  return Result<void>::Ok();
}

uint64_t dflash2_packed_codebook_bytes(xe::dflash2::CodebookDType dtype,
                                       uint32_t vocab_size,
                                       uint32_t rank) noexcept {
  const uint64_t v = vocab_size;
  const uint64_t r = rank;
  switch (dtype) {
    case xe::dflash2::CodebookDType::kFP32:
      return v * r * 4ULL;
    case xe::dflash2::CodebookDType::kFP16:
    case xe::dflash2::CodebookDType::kBF16:
      return v * r * 2ULL;
    case xe::dflash2::CodebookDType::kW4G32: {
      const uint64_t num_groups = (r + 31ULL) >> 5;
      return v * num_groups * 18ULL;
    }
    case xe::dflash2::CodebookDType::kW8XE:
      return dflash2_packed_matrix_bytes(ArcjetDType::W8_XE, vocab_size, rank, 32u);
    case xe::dflash2::CodebookDType::kW4XE:
      return dflash2_packed_matrix_bytes(ArcjetDType::W4_XE, vocab_size, rank, 32u);
  }
  return 0ULL;
}

Result<void> dflash2_pack_codebook_f32(xe::dflash2::CodebookDType dtype,
                                       uint32_t vocab_size,
                                       uint32_t rank,
                                       const float* src,
                                       std::vector<uint8_t>& dst) {
  if (!src || vocab_size == 0u || rank == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dflash2_pack_codebook_f32: invalid args");
  }
  if (dtype == xe::dflash2::CodebookDType::kW8XE) {
    return dflash2_pack_matrix_f32(ArcjetDType::W8_XE, 32u, vocab_size, rank, src, dst);
  }
  if (dtype == xe::dflash2::CodebookDType::kW4XE) {
    return dflash2_pack_matrix_f32(ArcjetDType::W4_XE, 32u, vocab_size, rank, src, dst);
  }
  const uint64_t bytes = dflash2_packed_codebook_bytes(dtype, vocab_size, rank);
  dst.assign(static_cast<size_t>(bytes), 0u);
  const size_t total = static_cast<size_t>(vocab_size) * static_cast<size_t>(rank);

  if (dtype == xe::dflash2::CodebookDType::kFP32) {
    std::memcpy(dst.data(), src, dst.size());
    return Result<void>::Ok();
  }
  if (dtype == xe::dflash2::CodebookDType::kFP16) {
    auto* p = reinterpret_cast<uint16_t*>(dst.data());
    for (size_t i = 0; i < total; ++i) p[i] = f32_to_fp16(src[i]);
    return Result<void>::Ok();
  }
  if (dtype == xe::dflash2::CodebookDType::kBF16) {
    auto* p = reinterpret_cast<uint16_t*>(dst.data());
    for (size_t i = 0; i < total; ++i) p[i] = f32_to_bf16(src[i]);
    return Result<void>::Ok();
  }

  // kW4G32: Plane 1 = [V, num_groups, 4] u32 nibbles; Plane 2 = [V, num_groups] fp16 scales.
  const uint64_t num_groups = (static_cast<uint64_t>(rank) + 31ULL) >> 5;
  const size_t p1_bytes = static_cast<size_t>(static_cast<uint64_t>(vocab_size) * num_groups * 16ULL);
  auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
  auto* p2 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes);
  for (uint64_t v = 0; v < vocab_size; ++v) {
    const float* row = src + v * rank;
    for (uint64_t g = 0; g < num_groups; ++g) {
      const uint64_t r0 = g * 32ULL;
      float amax = 0.0f;
      for (uint64_t i = 0; i < 32ULL && (r0 + i) < rank; ++i) {
        amax = std::max(amax, std::fabs(row[r0 + i]));
      }
      const uint16_t dh = f32_to_fp16(amax / 7.0f);
      const float d = fp16_to_f32(dh);
      p2[v * num_groups + g] = dh;
      const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
      uint32_t words[4] = {0u, 0u, 0u, 0u};
      for (uint64_t i = 0; i < 32ULL; ++i) {
        int32_t q = 0;
        if ((r0 + i) < rank && d != 0.0f) {
          q = static_cast<int32_t>(std::lrintf(row[r0 + i] * inv_d));
          q = std::clamp(q, -8, 7);
        }
        const uint32_t nib = static_cast<uint32_t>(q + 8) & 0xFu;
        words[i >> 3] |= (nib << ((i & 7ULL) * 4ULL));
      }
      for (uint64_t u = 0; u < 4ULL; ++u) {
        p1[(v * num_groups + g) * 4ULL + u] = words[u];
      }
    }
  }
  return Result<void>::Ok();
}

// ============================================================================
// Dflash2GpuDrafter Implementation
// ============================================================================

Dflash2GpuDrafter::~Dflash2GpuDrafter() {
  shutdown();
}

void Dflash2GpuDrafter::shutdown() noexcept {
  if (gpu_mode_ && ze_arena_ != nullptr) {
    if (weight_arena_ptr_) ze_arena_->free_device_arena(weight_arena_ptr_);
    if (kv_arena_ptr_) ze_arena_->free_device_arena(kv_arena_ptr_);
    if (scratch_arena_ptr_) ze_arena_->free_device_arena(scratch_arena_ptr_);
    if (host_staging_ptr_) ze_arena_->free_host_handoff(host_staging_ptr_);
  }
  weight_arena_ptr_ = nullptr;
  kv_arena_ptr_ = nullptr;
  scratch_arena_ptr_ = nullptr;
  host_staging_ptr_ = nullptr;
  host_weight_buf_.clear();
  host_kv_buf_.clear();
  host_scratch_buf_.clear();
  host_staging_buf_.clear();
  layers_.clear();
  slots_.clear();
  lazy_ = LazyTapSlotState{};
  lazy_pos_.clear();
  lazy_taps_ring_dev_ = nullptr;
  slot_kv_.clear();
  scratch_ = ScratchViews{};
  staging_ = HostStaging{};
  mem_stats_ = Dflash2GpuMemoryStats{};
  ze_ctx_ = nullptr;
  ze_modules_ = nullptr;
  ze_arena_ = nullptr;
  gpu_mode_ = false;
  ready_ = false;
  active_slot_ = 0u;
  max_slots_ = 1u;
  ring_capacity_ = 0u;
  lazy_tap_capacity_ = 0u;
  total_lazy_flushes_ = 0ULL;
}

xe::XeExecContext Dflash2GpuDrafter::make_exec(bool auto_barrier) const noexcept {
  xe::XeExecContext exec{};
  exec.ctx = gpu_mode_ ? ze_ctx_ : nullptr;
  exec.modules = gpu_mode_ ? ze_modules_ : nullptr;
  exec.cmd_list = nullptr;
  exec.auto_barrier = auto_barrier;
  return exec;
}

Result<void> Dflash2GpuDrafter::alloc_device_or_host_buf(uint64_t bytes,
                                                         void** out_ptr,
                                                         std::vector<uint8_t>& host_backing) {
  auto chk = runtime::validate_arena_request_bytes(bytes);
  if (!chk.ok()) return chk;
  if (gpu_mode_) {
    auto r = ze_arena_->alloc_device_arena(bytes, /*zero_fill=*/true);
    if (!r.ok()) return Result<void>::Err(r.error(), r.message());
    *out_ptr = r.value();
    return Result<void>::Ok();
  }
  host_backing.assign(static_cast<size_t>(bytes), 0u);
  *out_ptr = host_backing.data();
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::upload_bytes(void* dst_dev, const void* src_host, size_t bytes) {
  if (bytes == 0u) return Result<void>::Ok();
  if (gpu_mode_) {
    return ze_arena_->upload_to_device(dst_dev, src_host, bytes);
  }
  std::memcpy(dst_dev, src_host, bytes);
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::download_bytes(void* dst_host, const void* src_dev, size_t bytes) {
  if (bytes == 0u) return Result<void>::Ok();
  if (gpu_mode_) {
    return ze_arena_->download_from_device(dst_host, src_dev, bytes);
  }
  std::memcpy(dst_host, src_dev, bytes);
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::allocate_kv_and_scratch(const Dflash2GpuInitConfig& init_cfg,
                                                        uint64_t weight_bytes) {
  if (init_cfg.max_slots == 0u || init_cfg.max_slots > kDflash2MaxConversationSlots) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "DFlash2 max_slots must be in 1..8");
  }
  max_slots_ = init_cfg.max_slots;
  ring_capacity_ = cfg_.sliding_window + cfg_.block_size;
  if (ring_capacity_ == 0u) ring_capacity_ = cfg_.block_size;
  max_context_chunk_ = std::min<uint32_t>(
      ring_capacity_, std::max<uint32_t>(cfg_.block_size, init_cfg.max_context_chunk));
  const uint32_t req_lazy_cap =
      (init_cfg.lazy_tap_ring_capacity == 0u) ? kDflash2MaxTapRows : init_cfg.lazy_tap_ring_capacity;
  lazy_tap_capacity_ = std::min<uint32_t>(ring_capacity_, std::max<uint32_t>(1u, req_lazy_cap));

  const uint32_t B = cfg_.block_size;
  const uint32_t K_prop = B - 1u;
  const uint32_t H = cfg_.hidden_size;
  const uint32_t FF = cfg_.intermediate_size;
  const uint32_t q_dim = cfg_.num_attention_heads * cfg_.head_dim;
  const uint32_t kv_dim = static_cast<uint32_t>(cfg_.kv_dim());
  const uint32_t delta_stride = cfg_.conv_projection_rows();
  const uint32_t R = cfg_.selector_rank;
  const uint32_t top_k = cfg_.selector_top_k;

  if (target_hooks_.max_scorer_vocab > 0u) {
    max_scorer_vocab_ = target_hooks_.max_scorer_vocab;
  } else if (target_hooks_.target_lm_head_view.rows > 0u) {
    max_scorer_vocab_ = target_hooks_.target_lm_head_view.rows;
  } else {
    max_scorer_vocab_ = cfg_.vocab_size;
  }

  // ---- Plan KV ring + shared active-slot lazy tap staging ring arena layout ----
  const uint64_t layer_kv_bytes =
      static_cast<uint64_t>(ring_capacity_) * static_cast<uint64_t>(kv_dim) * sizeof(uint16_t);
  const uint64_t pos_bytes = static_cast<uint64_t>(ring_capacity_) * sizeof(uint32_t);
  const uint64_t lazy_ring_bytes =
      static_cast<uint64_t>(lazy_tap_capacity_) * 5ULL * static_cast<uint64_t>(H) * sizeof(float);
  uint64_t kv_cursor = 0ULL;
  std::vector<std::vector<uint64_t>> k_offs(max_slots_, std::vector<uint64_t>(cfg_.num_hidden_layers));
  std::vector<std::vector<uint64_t>> v_offs(max_slots_, std::vector<uint64_t>(cfg_.num_hidden_layers));
  std::vector<uint64_t> pos_offs(max_slots_, 0ULL);
  for (uint32_t s = 0u; s < max_slots_; ++s) {
    for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
      k_offs[s][l] = bump_align(kv_cursor, layer_kv_bytes);
      v_offs[s][l] = bump_align(kv_cursor, layer_kv_bytes);
    }
    pos_offs[s] = bump_align(kv_cursor, pos_bytes);
  }
  const uint64_t lazy_off = bump_align(kv_cursor, lazy_ring_bytes);
  const uint64_t kv_arena_bytes = align_up_u64(std::max<uint64_t>(kv_cursor, 256ULL), 256ULL);
  const uint64_t total_lazy_ring_bytes = lazy_ring_bytes;

  // ---- Plan pre-sized scratch arena (0 steady-state allocations in propose_block_v2) ----
  const uint32_t max_k = std::max<uint32_t>(5u * H, std::max<uint32_t>(H, std::max<uint32_t>(q_dim, FF)));
  const uint32_t max_k_pad = static_cast<uint32_t>(align_up_u64(max_k, 128ULL));
  const uint32_t max_m = std::max<uint32_t>(B, max_context_chunk_);
  const uint32_t max_out_n = std::max<uint32_t>(std::max<uint32_t>(H, q_dim),
                                                std::max<uint32_t>(FF, delta_stride));
  const uint32_t max_splitk_floats = 8u * max_m * max_out_n;

  uint64_t sc = 0ULL;
  const uint64_t off_taps_concat = bump_align(sc, static_cast<uint64_t>(max_context_chunk_) * 5u * H * sizeof(float));
  const uint64_t off_ctx_hidden = bump_align(sc, static_cast<uint64_t>(max_context_chunk_) * H * sizeof(float));
  const uint64_t off_ctx_norm = bump_align(sc, static_cast<uint64_t>(max_context_chunk_) * H * sizeof(float));
  const uint64_t off_ctx_k = bump_align(sc, static_cast<uint64_t>(max_context_chunk_) * kv_dim * sizeof(float));
  const uint64_t off_ctx_v = bump_align(sc, static_cast<uint64_t>(max_context_chunk_) * kv_dim * sizeof(float));
  const uint64_t off_ctx_pos = bump_align(sc, static_cast<uint64_t>(max_context_chunk_) * sizeof(uint32_t));
  const uint64_t off_hidden = bump_align(sc, static_cast<uint64_t>(B) * H * sizeof(float));
  const uint64_t off_x_norm = bump_align(sc, static_cast<uint64_t>(B) * H * sizeof(float));
  const uint64_t off_deltas = bump_align(sc, static_cast<uint64_t>(B) * delta_stride * sizeof(float));
  const uint64_t off_prepared = bump_align(sc, static_cast<uint64_t>(B) * H * sizeof(float));
  const uint64_t off_tmp = bump_align(sc, static_cast<uint64_t>(B) * H * sizeof(float));
  const uint64_t off_q = bump_align(sc, static_cast<uint64_t>(B) * q_dim * sizeof(float));
  const uint64_t off_q_rope = bump_align(sc, static_cast<uint64_t>(B) * q_dim * sizeof(float));
  const uint64_t off_k_blk = bump_align(sc, static_cast<uint64_t>(B) * kv_dim * sizeof(float));
  const uint64_t off_k_blk_rope = bump_align(sc, static_cast<uint64_t>(B) * kv_dim * sizeof(float));
  const uint64_t off_v_blk = bump_align(sc, static_cast<uint64_t>(B) * kv_dim * sizeof(float));
  const uint64_t off_attn_out = bump_align(sc, static_cast<uint64_t>(B) * q_dim * sizeof(float));
  const uint64_t off_gate = bump_align(sc, static_cast<uint64_t>(B) * FF * sizeof(float));
  const uint64_t off_up = bump_align(sc, static_cast<uint64_t>(B) * FF * sizeof(float));
  const uint64_t off_mlp_mid = bump_align(sc, static_cast<uint64_t>(B) * FF * sizeof(float));
  const uint64_t off_final_norm = bump_align(sc, static_cast<uint64_t>(K_prop) * H * sizeof(float));
  const uint64_t off_hidden_proj = bump_align(sc, static_cast<uint64_t>(K_prop) * R * sizeof(float));
  const uint64_t off_a_f16 = bump_align(sc, static_cast<uint64_t>(max_m) * (max_k_pad >> 1) * sizeof(uint32_t));
  const uint64_t off_splitk = bump_align(sc, static_cast<uint64_t>(max_splitk_floats) * sizeof(float));
  const uint64_t off_logits = bump_align(sc, static_cast<uint64_t>(K_prop) * max_scorer_vocab_ * sizeof(float));
  const uint64_t topk_part_count =
      static_cast<uint64_t>(K_prop) * xe::dflash2::kMaxTopKGroups * xe::dflash2::kMaxSelectorTopK;
  const uint64_t off_topk_p_ids = bump_align(sc, topk_part_count * sizeof(uint32_t));
  const uint64_t off_topk_p_vals = bump_align(sc, topk_part_count * sizeof(float));
  const uint64_t off_cand_ids = bump_align(sc, static_cast<uint64_t>(K_prop) * top_k * sizeof(uint32_t));
  const uint64_t off_cand_logits = bump_align(sc, static_cast<uint64_t>(K_prop) * top_k * sizeof(float));
  const uint64_t off_out_tokens = bump_align(sc, static_cast<uint64_t>(K_prop) * sizeof(uint32_t));
  const uint64_t off_out_probs = bump_align(sc, static_cast<uint64_t>(K_prop) * top_k * sizeof(float));
  const uint64_t off_inv_freq = bump_align(sc, static_cast<uint64_t>(cfg_.head_dim >> 1) * sizeof(float));
  const uint64_t scratch_arena_bytes = align_up_u64(std::max<uint64_t>(sc, 256ULL), 256ULL);

  // ---- Plan tiny USM_Host staging buffer (<< 16 MiB cap) ----
  const uint32_t ctx_pos_stage_cap = std::max<uint32_t>(max_context_chunk_, lazy_tap_capacity_);
  uint64_t st = 0ULL;
  const uint64_t st_out_tokens = bump_align(st, static_cast<uint64_t>(K_prop) * sizeof(uint32_t), 64ULL);
  const uint64_t st_cand_ids = bump_align(st, static_cast<uint64_t>(K_prop) * top_k * sizeof(uint32_t), 64ULL);
  const uint64_t st_cand_logits = bump_align(st, static_cast<uint64_t>(K_prop) * top_k * sizeof(float), 64ULL);
  const uint64_t st_out_probs = bump_align(st, static_cast<uint64_t>(K_prop) * top_k * sizeof(float), 64ULL);
  const uint64_t st_ctx_pos = bump_align(st, static_cast<uint64_t>(ctx_pos_stage_cap) * sizeof(uint32_t), 64ULL);
  const uint64_t host_staging_bytes = align_up_u64(std::max<uint64_t>(st, 64ULL), 64ULL);

  // ---- Enforce CODING_STANDARDS.md §1.2 (<= 2 GiB/arena) & §1.3 (>= 6 GiB MemAvailable) ----
  auto r = runtime::validate_arena_request_bytes(weight_bytes);
  if (!r.ok()) return r;
  r = runtime::validate_arena_request_bytes(kv_arena_bytes);
  if (!r.ok()) return r;
  r = runtime::validate_arena_request_bytes(scratch_arena_bytes);
  if (!r.ok()) return r;
  r = runtime::validate_host_handoff_bytes(0ULL, host_staging_bytes);
  if (!r.ok()) return r;

  const uint64_t total_request =
      weight_bytes + kv_arena_bytes + scratch_arena_bytes + host_staging_bytes;
  const uint64_t avail = (init_cfg.mem_available_override_bytes > 0ULL)
                             ? init_cfg.mem_available_override_bytes
                             : runtime::query_host_mem_available_bytes();
  if (avail > 0ULL) {
    r = runtime::validate_mem_headroom(avail, total_request, init_cfg.min_host_headroom_bytes);
    if (!r.ok()) return r;
  }

  // ---- Allocate KV ring, scratch, and staging arenas ----
  r = alloc_device_or_host_buf(kv_arena_bytes, &kv_arena_ptr_, host_kv_buf_);
  if (!r.ok()) return r;
  r = alloc_device_or_host_buf(scratch_arena_bytes, &scratch_arena_ptr_, host_scratch_buf_);
  if (!r.ok()) return r;

  if (gpu_mode_) {
    auto hr = ze_arena_->alloc_host_handoff(host_staging_bytes);
    if (!hr.ok()) return Result<void>::Err(hr.error(), hr.message());
    host_staging_ptr_ = hr.value();
  } else {
    host_staging_buf_.assign(static_cast<size_t>(host_staging_bytes), 0u);
    host_staging_ptr_ = host_staging_buf_.data();
  }

  // Bind KV ring + shared active-slot lazy tap staging views.
  auto* kv_base = static_cast<uint8_t*>(kv_arena_ptr_);
  slots_.assign(max_slots_, SlotState{});
  lazy_ = LazyTapSlotState{};
  lazy_pos_.assign(lazy_tap_capacity_, 0u);
  lazy_taps_ring_dev_ = reinterpret_cast<float*>(kv_base + lazy_off);
  total_lazy_flushes_ = 0ULL;
  slot_kv_.resize(max_slots_);
  for (uint32_t s = 0u; s < max_slots_; ++s) {
    slot_kv_[s].k_ring.resize(cfg_.num_hidden_layers);
    slot_kv_[s].v_ring.resize(cfg_.num_hidden_layers);
    for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
      slot_kv_[s].k_ring[l] = reinterpret_cast<uint16_t*>(kv_base + k_offs[s][l]);
      slot_kv_[s].v_ring[l] = reinterpret_cast<uint16_t*>(kv_base + v_offs[s][l]);
    }
    slot_kv_[s].ring_pos = reinterpret_cast<uint32_t*>(kv_base + pos_offs[s]);
  }

  // Bind scratch views.
  auto* sc_base = static_cast<uint8_t*>(scratch_arena_ptr_);
  scratch_.taps_concat = reinterpret_cast<float*>(sc_base + off_taps_concat);
  scratch_.ctx_hidden = reinterpret_cast<float*>(sc_base + off_ctx_hidden);
  scratch_.ctx_norm = reinterpret_cast<float*>(sc_base + off_ctx_norm);
  scratch_.ctx_k = reinterpret_cast<float*>(sc_base + off_ctx_k);
  scratch_.ctx_v = reinterpret_cast<float*>(sc_base + off_ctx_v);
  scratch_.ctx_pos = reinterpret_cast<uint32_t*>(sc_base + off_ctx_pos);
  scratch_.hidden = reinterpret_cast<float*>(sc_base + off_hidden);
  scratch_.x_norm = reinterpret_cast<float*>(sc_base + off_x_norm);
  scratch_.deltas = reinterpret_cast<float*>(sc_base + off_deltas);
  scratch_.prepared = reinterpret_cast<float*>(sc_base + off_prepared);
  scratch_.tmp = reinterpret_cast<float*>(sc_base + off_tmp);
  scratch_.q = reinterpret_cast<float*>(sc_base + off_q);
  scratch_.q_rope = reinterpret_cast<float*>(sc_base + off_q_rope);
  scratch_.k_blk = reinterpret_cast<float*>(sc_base + off_k_blk);
  scratch_.k_blk_rope = reinterpret_cast<float*>(sc_base + off_k_blk_rope);
  scratch_.v_blk = reinterpret_cast<float*>(sc_base + off_v_blk);
  scratch_.attn_out = reinterpret_cast<float*>(sc_base + off_attn_out);
  scratch_.gate = reinterpret_cast<float*>(sc_base + off_gate);
  scratch_.up = reinterpret_cast<float*>(sc_base + off_up);
  scratch_.mlp_mid = reinterpret_cast<float*>(sc_base + off_mlp_mid);
  scratch_.final_norm = reinterpret_cast<float*>(sc_base + off_final_norm);
  scratch_.hidden_proj = reinterpret_cast<float*>(sc_base + off_hidden_proj);
  scratch_.a_f16 = reinterpret_cast<uint32_t*>(sc_base + off_a_f16);
  scratch_.splitk_partial = reinterpret_cast<float*>(sc_base + off_splitk);
  scratch_.logits = reinterpret_cast<float*>(sc_base + off_logits);
  scratch_.topk_part_ids = reinterpret_cast<uint32_t*>(sc_base + off_topk_p_ids);
  scratch_.topk_part_vals = reinterpret_cast<float*>(sc_base + off_topk_p_vals);
  scratch_.cand_ids = reinterpret_cast<uint32_t*>(sc_base + off_cand_ids);
  scratch_.cand_logits = reinterpret_cast<float*>(sc_base + off_cand_logits);
  scratch_.out_tokens = reinterpret_cast<uint32_t*>(sc_base + off_out_tokens);
  scratch_.out_probs = reinterpret_cast<float*>(sc_base + off_out_probs);
  scratch_.inv_freq = reinterpret_cast<float*>(sc_base + off_inv_freq);
  scratch_.max_splitk_floats = max_splitk_floats;
  scratch_.max_k_pad = max_k_pad;

  auto* st_base = static_cast<uint8_t*>(host_staging_ptr_);
  staging_.out_tokens = reinterpret_cast<uint32_t*>(st_base + st_out_tokens);
  staging_.cand_ids = reinterpret_cast<uint32_t*>(st_base + st_cand_ids);
  staging_.cand_logits = reinterpret_cast<float*>(st_base + st_cand_logits);
  staging_.out_probs = reinterpret_cast<float*>(st_base + st_out_probs);
  staging_.ctx_pos = reinterpret_cast<uint32_t*>(st_base + st_ctx_pos);

  mem_stats_.weight_arena_bytes = weight_bytes;
  mem_stats_.kv_ring_arena_bytes = kv_arena_bytes;
  mem_stats_.lazy_tap_ring_bytes = total_lazy_ring_bytes;
  mem_stats_.scratch_arena_bytes = scratch_arena_bytes;
  mem_stats_.host_staging_bytes = host_staging_bytes;
  mem_stats_.total_device_bytes = weight_bytes + kv_arena_bytes + scratch_arena_bytes;
  mem_stats_.max_slots = max_slots_;
  mem_stats_.ring_capacity = ring_capacity_;

  return upload_inv_freq();
}

Result<void> Dflash2GpuDrafter::upload_inv_freq() {
  const uint32_t half = cfg_.head_dim >> 1;
  std::vector<float> inv_freq(half);
  for (uint32_t i = 0u; i < half; ++i) {
    const double freq =
        1.0 / std::pow(cfg_.rope_theta,
                       (2.0 * static_cast<double>(i)) / static_cast<double>(cfg_.head_dim));
    inv_freq[i] = static_cast<float>(freq);
  }
  return upload_bytes(scratch_.inv_freq, inv_freq.data(), inv_freq.size() * sizeof(float));
}

Result<void> Dflash2GpuDrafter::init(const Dflash2GpuInitConfig& init_cfg) {
  shutdown();

  auto chk = check_linear_dtype_supported(init_cfg.linear_dtype, init_cfg.linear_group_size);
  if (!chk.ok()) return chk;

  // Load config.json if provided, otherwise use verified Qwen4 DFlash2 defaults.
  // For ARCD2 containers without config_json_path, load_from_dflash2_container populates cfg_
  // from the embedded 128-byte Dflash2ContainerConfig before validation.
  cfg_ = Dflash2Config{};
  if (!init_cfg.config_json_path.empty()) {
    std::ifstream ifs(init_cfg.config_json_path, std::ios::binary);
    if (!ifs) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "failed to open DFlash2 config.json: " + init_cfg.config_json_path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string text = oss.str();
    auto parsed = parse_dflash2_config_json(text.data(), text.size());
    if (!parsed.ok()) return Result<void>::Err(parsed.error(), parsed.message());
    cfg_ = parsed.value();
  }

  if (init_cfg.weights_path.empty()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Dflash2GpuDrafter::init: weights_path is empty");
  }

  const Dflash2FileKind file_kind = detect_weights_file_kind(init_cfg.weights_path);
  if (file_kind != Dflash2FileKind::kArcjetDflash2 && !init_cfg.allow_synthetic_dims_for_test) {
    auto vcfg = validate_dflash2_config(cfg_);
    if (!vcfg.ok()) return vcfg;
  }

  ze_ctx_ = init_cfg.ze_ctx;
  ze_modules_ = init_cfg.ze_modules;
  ze_arena_ = init_cfg.ze_arena;
  gpu_mode_ = (ze_ctx_ != nullptr);
  if (gpu_mode_ && (!ze_modules_ || !ze_arena_)) {
    shutdown();
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Dflash2GpuDrafter::init: GPU mode requires ze_modules and ze_arena");
  }
  target_hooks_ = init_cfg.target_hooks;
  codebook_dtype_ = init_cfg.codebook_dtype;
  sample_seed_ = init_cfg.sample_seed;

  auto kr = xe::dflash2::init(make_exec());
  if (!kr.ok()) {
    shutdown();
    return kr;
  }

  Result<void> lr = Result<void>::Ok();
  if (file_kind == Dflash2FileKind::kArcjetDflash2) {
    lr = load_from_dflash2_container(init_cfg);
  } else if (file_kind == Dflash2FileKind::kArcjetLegacy) {
    lr = load_from_arcjet_container(init_cfg);
  } else {
    lr = load_from_safetensors(init_cfg);
  }
  if (!lr.ok()) {
    shutdown();
    return lr;
  }
  ready_ = true;
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::load_from_safetensors(const Dflash2GpuInitConfig& init_cfg) {
  uint64_t file_size = 0ULL;
  auto hr = read_dflash2_safetensors_header(init_cfg.weights_path, &file_size);
  if (!hr.ok()) return Result<void>::Err(hr.error(), hr.message());
  const Dflash2SafetensorsHeader& header = hr.value();

  auto mr = validate_dflash2_manifest(header, cfg_);
  if (!mr.ok()) return Result<void>::Err(mr.error(), mr.message());

  const uint32_t H = cfg_.hidden_size;
  const uint32_t FF = cfg_.intermediate_size;
  const uint32_t q_dim = cfg_.num_attention_heads * cfg_.head_dim;
  const uint32_t kv_dim = static_cast<uint32_t>(cfg_.kv_dim());
  const uint32_t conv_rows = cfg_.conv_projection_rows();
  const uint32_t conv_base_numel = 2u * cfg_.conv_kernel_size * H;
  const uint32_t R = cfg_.selector_rank;
  const uint32_t V = cfg_.vocab_size;
  const ArcjetDType ldt = init_cfg.linear_dtype;
  const uint16_t lgs = init_cfg.linear_group_size;

  // Plan exact byte offsets inside a single <= 2 GiB weight arena.
  uint64_t wc = 0ULL;
  const uint64_t off_fc = bump_align(wc, dflash2_packed_matrix_bytes(ldt, H, 5u * H, lgs));
  const uint64_t off_hnorm = bump_align(wc, static_cast<uint64_t>(H) * sizeof(float));
  const uint64_t off_fnorm = bump_align(wc, static_cast<uint64_t>(H) * sizeof(float));
  const uint64_t off_sproj = bump_align(wc, dflash2_packed_matrix_bytes(ldt, R, H, lgs));
  const uint64_t off_pcb = bump_align(wc, dflash2_packed_codebook_bytes(codebook_dtype_, V, R));
  const uint64_t off_scb = bump_align(wc, dflash2_packed_codebook_bytes(codebook_dtype_, V, R));

  struct LayerOffs {
    uint64_t in_ln, post_ln, q_norm, k_norm, attn_cb, mlp_cb;
    uint64_t q_proj, k_proj, v_proj, o_proj, gate, up, down, attn_cp, mlp_cp;
  };
  std::vector<LayerOffs> loffs(cfg_.num_hidden_layers);
  for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
    auto& o = loffs[l];
    o.in_ln = bump_align(wc, static_cast<uint64_t>(H) * sizeof(float));
    o.post_ln = bump_align(wc, static_cast<uint64_t>(H) * sizeof(float));
    o.q_norm = bump_align(wc, static_cast<uint64_t>(cfg_.head_dim) * sizeof(float));
    o.k_norm = bump_align(wc, static_cast<uint64_t>(cfg_.head_dim) * sizeof(float));
    o.attn_cb = bump_align(wc, static_cast<uint64_t>(conv_base_numel) * sizeof(float));
    o.mlp_cb = bump_align(wc, static_cast<uint64_t>(conv_base_numel) * sizeof(float));
    o.q_proj = bump_align(wc, dflash2_packed_matrix_bytes(ldt, q_dim, H, lgs));
    o.k_proj = bump_align(wc, dflash2_packed_matrix_bytes(ldt, kv_dim, H, lgs));
    o.v_proj = bump_align(wc, dflash2_packed_matrix_bytes(ldt, kv_dim, H, lgs));
    o.o_proj = bump_align(wc, dflash2_packed_matrix_bytes(ldt, H, q_dim, lgs));
    o.gate = bump_align(wc, dflash2_packed_matrix_bytes(ldt, FF, H, lgs));
    o.up = bump_align(wc, dflash2_packed_matrix_bytes(ldt, FF, H, lgs));
    o.down = bump_align(wc, dflash2_packed_matrix_bytes(ldt, H, FF, lgs));
    o.attn_cp = bump_align(wc, dflash2_packed_matrix_bytes(ldt, conv_rows, H, lgs));
    o.mlp_cp = bump_align(wc, dflash2_packed_matrix_bytes(ldt, conv_rows, H, lgs));
  }
  const uint64_t weight_bytes = align_up_u64(wc, 256ULL);

  // Enforce headroom + allocate KV/scratch first, then weight arena.
  auto ar = allocate_kv_and_scratch(init_cfg, weight_bytes);
  if (!ar.ok()) return ar;
  ar = alloc_device_or_host_buf(weight_bytes, &weight_arena_ptr_, host_weight_buf_);
  if (!ar.ok()) return ar;
  mem_stats_.loaded_from_arcjet_container = false;

  std::FILE* fp = std::fopen(init_cfg.weights_path.c_str(), "rb");
  if (!fp) {
    return Result<void>::Err(ErrorCode::IO_ERROR,
                             "failed reopening safetensors: " + init_cfg.weights_path);
  }
  auto* wbase = static_cast<uint8_t*>(weight_arena_ptr_);
  std::vector<uint8_t> packed_tmp;

  auto upload_f32_tensor = [&](const std::string& name, uint64_t off) -> Result<void> {
    const Dflash2TensorInfo* ti = header.find(name.c_str());
    if (!ti) return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "missing tensor: " + name);
    auto v = read_safetensors_bf16_as_f32(fp, header.data_base, *ti);
    if (!v.ok()) return Result<void>::Err(v.error(), v.message());
    return upload_bytes(wbase + off, v.value().data(), v.value().size() * sizeof(float));
  };

  auto upload_mat_tensor = [&](const std::string& name, uint32_t rows, uint32_t cols, uint64_t off,
                               xe::QuantMatrixView& view) -> Result<void> {
    const Dflash2TensorInfo* ti = header.find(name.c_str());
    if (!ti) return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "missing tensor: " + name);
    auto v = read_safetensors_bf16_as_f32(fp, header.data_base, *ti);
    if (!v.ok()) return Result<void>::Err(v.error(), v.message());
    auto pr = dflash2_pack_matrix_f32(ldt, lgs, rows, cols, v.value().data(), packed_tmp);
    if (!pr.ok()) return pr;
    auto ur = upload_bytes(wbase + off, packed_tmp.data(), packed_tmp.size());
    if (!ur.ok()) return ur;
    view.data = wbase + off;
    view.dtype = ldt;
    view.rows = rows;
    view.cols = cols;
    view.group_size = (ldt == ArcjetDType::Q8_0_XE || lgs == 0u) ? 32u : lgs;
    view.has_zero_point = false;
    view.expert_stride_bytes = 0ULL;
    return Result<void>::Ok();
  };

  auto upload_cb_tensor = [&](const std::string& name, uint64_t off,
                              const void*& out_ptr) -> Result<void> {
    const Dflash2TensorInfo* ti = header.find(name.c_str());
    if (!ti) return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "missing tensor: " + name);
    if (codebook_dtype_ == xe::dflash2::CodebookDType::kBF16) {
      auto raw = read_safetensors_raw_bytes(fp, header.data_base, *ti);
      if (!raw.ok()) return Result<void>::Err(raw.error(), raw.message());
      auto ur = upload_bytes(wbase + off, raw.value().data(), raw.value().size());
      if (!ur.ok()) return ur;
    } else {
      auto v = read_safetensors_bf16_as_f32(fp, header.data_base, *ti);
      if (!v.ok()) return Result<void>::Err(v.error(), v.message());
      auto pr = dflash2_pack_codebook_f32(codebook_dtype_, V, R, v.value().data(), packed_tmp);
      if (!pr.ok()) return pr;
      auto ur = upload_bytes(wbase + off, packed_tmp.data(), packed_tmp.size());
      if (!ur.ok()) return ur;
    }
    out_ptr = wbase + off;
    return Result<void>::Ok();
  };

  Result<void> res = upload_mat_tensor("fc.weight", H, 5u * H, off_fc, fc_);
  if (res.ok()) res = upload_f32_tensor("hidden_norm.weight", off_hnorm);
  if (res.ok()) res = upload_f32_tensor("norm.weight", off_fnorm);
  if (res.ok()) {
    res = upload_mat_tensor("candidate_selector.hidden_projection.weight", R, H, off_sproj,
                            selector_proj_);
  }
  if (res.ok()) res = upload_cb_tensor("candidate_selector.predecessor_codebook", off_pcb, pred_codebook_);
  if (res.ok()) res = upload_cb_tensor("candidate_selector.successor_codebook", off_scb, succ_codebook_);
  hidden_norm_ = reinterpret_cast<const float*>(wbase + off_hnorm);
  final_norm_ = reinterpret_cast<const float*>(wbase + off_fnorm);

  layers_.resize(cfg_.num_hidden_layers);
  for (uint32_t l = 0u; l < cfg_.num_hidden_layers && res.ok(); ++l) {
    const auto& o = loffs[l];
    auto& lv = layers_[l];
    lv.input_layernorm = reinterpret_cast<const float*>(wbase + o.in_ln);
    lv.post_attention_layernorm = reinterpret_cast<const float*>(wbase + o.post_ln);
    lv.q_norm = reinterpret_cast<const float*>(wbase + o.q_norm);
    lv.k_norm = reinterpret_cast<const float*>(wbase + o.k_norm);
    lv.attention_conv_base = reinterpret_cast<const float*>(wbase + o.attn_cb);
    lv.mlp_conv_base = reinterpret_cast<const float*>(wbase + o.mlp_cb);

    res = upload_f32_tensor(layer_tensor_name(l, "input_layernorm.weight"), o.in_ln);
    if (res.ok()) res = upload_f32_tensor(layer_tensor_name(l, "post_attention_layernorm.weight"), o.post_ln);
    if (res.ok()) res = upload_f32_tensor(layer_tensor_name(l, "self_attn.q_norm.weight"), o.q_norm);
    if (res.ok()) res = upload_f32_tensor(layer_tensor_name(l, "self_attn.k_norm.weight"), o.k_norm);
    if (res.ok()) res = upload_f32_tensor(layer_tensor_name(l, "attention_conv.base_kernel"), o.attn_cb);
    if (res.ok()) res = upload_f32_tensor(layer_tensor_name(l, "mlp_conv.base_kernel"), o.mlp_cb);
    if (res.ok()) res = upload_mat_tensor(layer_tensor_name(l, "self_attn.q_proj.weight"), q_dim, H, o.q_proj, lv.q_proj);
    if (res.ok()) res = upload_mat_tensor(layer_tensor_name(l, "self_attn.k_proj.weight"), kv_dim, H, o.k_proj, lv.k_proj);
    if (res.ok()) res = upload_mat_tensor(layer_tensor_name(l, "self_attn.v_proj.weight"), kv_dim, H, o.v_proj, lv.v_proj);
    if (res.ok()) res = upload_mat_tensor(layer_tensor_name(l, "self_attn.o_proj.weight"), H, q_dim, o.o_proj, lv.o_proj);
    if (res.ok()) res = upload_mat_tensor(layer_tensor_name(l, "mlp.gate_proj.weight"), FF, H, o.gate, lv.gate_proj);
    if (res.ok()) res = upload_mat_tensor(layer_tensor_name(l, "mlp.up_proj.weight"), FF, H, o.up, lv.up_proj);
    if (res.ok()) res = upload_mat_tensor(layer_tensor_name(l, "mlp.down_proj.weight"), H, FF, o.down, lv.down_proj);
    if (res.ok()) res = upload_mat_tensor(layer_tensor_name(l, "attention_conv.kernel_projection.weight"), conv_rows, H, o.attn_cp, lv.attention_conv_proj);
    if (res.ok()) res = upload_mat_tensor(layer_tensor_name(l, "mlp_conv.kernel_projection.weight"), conv_rows, H, o.mlp_cp, lv.mlp_conv_proj);
  }
  std::fclose(fp);
  if (res.ok() && gpu_mode_) {
    ze_arena_->record_arena_upload_complete(weight_arena_ptr_);
  }
  return res;
}

Result<void> Dflash2GpuDrafter::load_from_dflash2_container(const Dflash2GpuInitConfig& init_cfg) {
  std::FILE* fp = std::fopen(init_cfg.weights_path.c_str(), "rb");
  if (!fp) {
    return Result<void>::Err(ErrorCode::IO_ERROR,
                             "failed to open .arcjet-dflash2: " + init_cfg.weights_path);
  }
  struct FileCloser {
    std::FILE* f = nullptr;
    ~FileCloser() {
      if (f) std::fclose(f);
    }
  } closer{fp};

  if (::fseeko(fp, 0, SEEK_END) != 0) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko(SEEK_END) failed on .arcjet-dflash2");
  }
  const off_t fsz_off = ::ftello(fp);
  if (fsz_off < static_cast<off_t>(sizeof(Dflash2ContainerHeader))) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             ".arcjet-dflash2 truncated before 256-byte header");
  }
  const uint64_t file_size = static_cast<uint64_t>(fsz_off);

  Dflash2ContainerHeader hdr{};
  if (!seek_u64(fp, 0ULL) || std::fread(&hdr, 1u, sizeof(hdr), fp) != sizeof(hdr)) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed reading .arcjet-dflash2 header");
  }
  static constexpr char kMagicD2[8] = {'A', 'R', 'C', 'D', '2', '\0', '\0', '\1'};
  if (std::memcmp(hdr.magic, kMagicD2, 8u) != 0 || hdr.header_size != sizeof(hdr) ||
      hdr.format_version != 1u || hdr.config_size != sizeof(Dflash2ContainerConfig) ||
      hdr.arena_count == 0u || hdr.tensor_count == 0u || hdr.arena_count > 64u ||
      hdr.tensor_count > 4096u) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "invalid .arcjet-dflash2 header fields");
  }
  const uint32_t expected_hcrc =
      pack::crc32c(&hdr, offsetof(Dflash2ContainerHeader, header_crc32c), 0u);
  if (hdr.header_crc32c != expected_hcrc) {
    return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH,
                             ".arcjet-dflash2 header CRC32C mismatch");
  }

  // Overflow-safe directory table range checks.
  const uint64_t arenas_bytes = static_cast<uint64_t>(hdr.arena_count) * sizeof(ArcjetArenaDesc);
  const uint64_t tensors_bytes = static_cast<uint64_t>(hdr.tensor_count) * sizeof(ArcjetTensorDesc);
  if (hdr.config_offset > file_size || hdr.config_size > file_size - hdr.config_offset ||
      hdr.arena_table_offset > file_size || arenas_bytes > file_size - hdr.arena_table_offset ||
      hdr.tensor_table_offset > file_size || tensors_bytes > file_size - hdr.tensor_table_offset) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             ".arcjet-dflash2 directory tables exceed file size");
  }

  Dflash2ContainerConfig ccfg{};
  if (!seek_u64(fp, hdr.config_offset) || std::fread(&ccfg, 1u, sizeof(ccfg), fp) != sizeof(ccfg)) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed reading .arcjet-dflash2 config");
  }
  std::vector<ArcjetArenaDesc> arenas(hdr.arena_count);
  if (!seek_u64(fp, hdr.arena_table_offset) ||
      std::fread(arenas.data(), 1u, static_cast<size_t>(arenas_bytes), fp) != arenas_bytes) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed reading .arcjet-dflash2 arena table");
  }
  std::vector<ArcjetTensorDesc> tdescs(hdr.tensor_count);
  if (!seek_u64(fp, hdr.tensor_table_offset) ||
      std::fread(tdescs.data(), 1u, static_cast<size_t>(tensors_bytes), fp) != tensors_bytes) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed reading .arcjet-dflash2 tensor table");
  }

  uint32_t dir_crc = pack::crc32c(&ccfg, sizeof(ccfg), 0u);
  dir_crc = pack::crc32c(arenas.data(), static_cast<size_t>(arenas_bytes), dir_crc);
  dir_crc = pack::crc32c(tdescs.data(), static_cast<size_t>(tensors_bytes), dir_crc);
  if (hdr.directory_crc32c != dir_crc) {
    return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH,
                             ".arcjet-dflash2 directory CRC32C mismatch");
  }

  // Validate arena bounds in file.
  for (const auto& a : arenas) {
    if (a.byte_size == 0ULL || a.byte_size > kArcjetMaxArenaBytes ||
        a.file_offset > file_size || a.byte_size > file_size - a.file_offset) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               ".arcjet-dflash2 arena bounds exceed file size or 2 GiB cap");
    }
  }

  // Populate Dflash2Config from embedded 128-byte config block and validate.
  cfg_ = Dflash2Config{};
  cfg_.num_hidden_layers = ccfg.num_hidden_layers;
  cfg_.hidden_size = ccfg.hidden_size;
  cfg_.intermediate_size = ccfg.intermediate_size;
  cfg_.vocab_size = ccfg.vocab_size;
  cfg_.num_attention_heads = ccfg.num_attention_heads;
  cfg_.num_key_value_heads = ccfg.num_key_value_heads;
  cfg_.head_dim = ccfg.head_dim;
  cfg_.sliding_window = ccfg.sliding_window;
  cfg_.block_size = ccfg.block_size;
  cfg_.mask_token_id = ccfg.mask_token_id;
  cfg_.conv_kernel_size = ccfg.conv_kernel_size;
  cfg_.conv_group_size = ccfg.conv_group_size;
  cfg_.selector_rank = ccfg.selector_rank;
  cfg_.selector_top_k = ccfg.selector_top_k;
  cfg_.rms_norm_eps = ccfg.rms_norm_eps;
  cfg_.rope_theta = ccfg.rope_theta;
  for (uint32_t i = 0u; i < Dflash2Config::kNumTargetLayers; ++i) {
    cfg_.target_layer_ids[i] = ccfg.target_layer_ids[i];
  }
  if (!init_cfg.allow_synthetic_dims_for_test) {
    auto vcfg = validate_dflash2_config(cfg_);
    if (!vcfg.ok()) return vcfg;
  }

  // Optional full payload SHA-256 + arena CRC32C verification.
  if (init_cfg.verify_crc) {
    pack::Sha256 payload_sha;
    std::vector<uint8_t> chunk(1u << 20);
    for (const auto& a : arenas) {
      if (!seek_u64(fp, a.file_offset)) {
        return Result<void>::Err(ErrorCode::IO_ERROR, "failed seeking to .arcjet-dflash2 arena");
      }
      uint32_t acrc = 0u;
      uint64_t rem = a.byte_size;
      while (rem > 0ULL) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, chunk.size()));
        if (std::fread(chunk.data(), 1u, take, fp) != take) {
          return Result<void>::Err(ErrorCode::IO_ERROR, "failed reading .arcjet-dflash2 arena");
        }
        acrc = pack::crc32c(chunk.data(), take, acrc);
        payload_sha.update(chunk.data(), take);
        rem -= take;
      }
      if (acrc != a.crc32c) {
        return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH,
                                 ".arcjet-dflash2 arena CRC32C mismatch");
      }
    }
    const auto digest = payload_sha.finish();
    if (std::memcmp(digest.data(), hdr.payload_sha256, 32u) != 0) {
      return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH,
                               ".arcjet-dflash2 payload SHA-256 mismatch");
    }
  }

  auto find_td = [&](const std::string& name) -> const ArcjetTensorDesc* {
    for (const auto& td : tdescs) {
      if (tensor_name_nul_terminated(td) && name == td.name) return &td;
    }
    return nullptr;
  };

  const std::vector<Dflash2ExpectedTensor> expected = dflash2_expected_tensors(cfg_);
  uint64_t wc = 0ULL;
  std::vector<uint64_t> offsets(expected.size(), 0ULL);
  std::vector<const ArcjetTensorDesc*> descs(expected.size(), nullptr);
  for (size_t i = 0; i < expected.size(); ++i) {
    const ArcjetTensorDesc* td = find_td(expected[i].name);
    if (!td) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               ".arcjet-dflash2 missing tensor: " + expected[i].name);
    }
    auto vr = validate_container_tensor_desc(*td, expected[i]);
    if (!vr.ok()) return vr;
    if (td->arena_id >= arenas.size()) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               ".arcjet-dflash2 tensor arena_id out of range: " + expected[i].name);
    }
    const auto& a = arenas[td->arena_id];
    if (td->arena_offset > a.byte_size || td->byte_size > a.byte_size - td->arena_offset) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               ".arcjet-dflash2 tensor range exceeds arena: " + expected[i].name);
    }
    descs[i] = td;
    offsets[i] = bump_align(wc, td->byte_size, 256ULL);
  }
  const uint64_t weight_bytes = align_up_u64(std::max<uint64_t>(wc, 256ULL), 256ULL);

  auto r = allocate_kv_and_scratch(init_cfg, weight_bytes);
  if (!r.ok()) return r;
  r = alloc_device_or_host_buf(weight_bytes, &weight_arena_ptr_, host_weight_buf_);
  if (!r.ok()) return r;
  mem_stats_.loaded_from_arcjet_container = true;

  auto* wbase = static_cast<uint8_t*>(weight_arena_ptr_);
  std::vector<uint8_t> tmp;
  for (size_t i = 0; i < expected.size(); ++i) {
    const ArcjetTensorDesc* td = descs[i];
    const uint64_t file_off = arenas[td->arena_id].file_offset + td->arena_offset;
    tmp.resize(static_cast<size_t>(td->byte_size));
    if (!seek_u64(fp, file_off) || std::fread(tmp.data(), 1u, tmp.size(), fp) != tmp.size()) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "failed reading .arcjet-dflash2 tensor: " + expected[i].name);
    }
    if (init_cfg.verify_crc && pack::crc32c(tmp.data(), tmp.size(), 0u) != td->crc32c) {
      return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH,
                               ".arcjet-dflash2 tensor CRC32C mismatch: " + expected[i].name);
    }
    r = upload_bytes(wbase + offsets[i], tmp.data(), tmp.size());
    if (!r.ok()) return r;
  }

  auto find_offset = [&](const std::string& name, const ArcjetTensorDesc** out_td) -> uint64_t {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i].name == name) {
        if (out_td) *out_td = descs[i];
        return offsets[i];
      }
    }
    return 0ULL;
  };
  auto bind_mat = [&](const std::string& name, uint32_t rows, uint32_t cols,
                      xe::QuantMatrixView& view) -> Result<void> {
    const ArcjetTensorDesc* td = nullptr;
    const uint64_t off = find_offset(name, &td);
    if (!td) return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "missing tensor: " + name);
    const auto dt = static_cast<ArcjetDType>(td->dtype);
    auto chk = check_linear_dtype_supported(dt, td->quant_group_size);
    if (!chk.ok()) return chk;
    view.data = wbase + off;
    view.dtype = dt;
    view.rows = rows;
    view.cols = cols;
    view.group_size = (td->quant_group_size == 0u) ? 32u : td->quant_group_size;
    view.has_zero_point = false;
    view.expert_stride_bytes = 0ULL;
    return Result<void>::Ok();
  };

  const uint32_t H = cfg_.hidden_size;
  const uint32_t FF = cfg_.intermediate_size;
  const uint32_t q_dim = cfg_.num_attention_heads * cfg_.head_dim;
  const uint32_t kv_dim = static_cast<uint32_t>(cfg_.kv_dim());
  const uint32_t conv_rows = cfg_.conv_projection_rows();
  const uint32_t R = cfg_.selector_rank;

  r = bind_mat("fc.weight", H, 5u * H, fc_);
  if (!r.ok()) return r;
  hidden_norm_ = reinterpret_cast<const float*>(wbase + find_offset("hidden_norm.weight", nullptr));
  final_norm_ = reinterpret_cast<const float*>(wbase + find_offset("norm.weight", nullptr));
  r = bind_mat("candidate_selector.hidden_projection.weight", R, H, selector_proj_);
  if (!r.ok()) return r;

  const ArcjetTensorDesc* pcb_td = nullptr;
  const ArcjetTensorDesc* scb_td = nullptr;
  const uint64_t pcb_off = find_offset("candidate_selector.predecessor_codebook", &pcb_td);
  const uint64_t scb_off = find_offset("candidate_selector.successor_codebook", &scb_td);
  if (!pcb_td || !scb_td) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, ".arcjet-dflash2 missing codebooks");
  }
  auto p_dt = resolve_container_codebook_dtype(*pcb_td);
  auto s_dt = resolve_container_codebook_dtype(*scb_td);
  if (!p_dt.ok()) return Result<void>::Err(p_dt.error(), p_dt.message());
  if (!s_dt.ok()) return Result<void>::Err(s_dt.error(), s_dt.message());
  if (p_dt.value() != s_dt.value()) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             ".arcjet-dflash2 predecessor/successor codebook dtype mismatch");
  }
  codebook_dtype_ = p_dt.value();
  pred_codebook_ = wbase + pcb_off;
  succ_codebook_ = wbase + scb_off;

  layers_.resize(cfg_.num_hidden_layers);
  for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
    auto& lv = layers_[l];
    lv.input_layernorm =
        reinterpret_cast<const float*>(wbase + find_offset(layer_tensor_name(l, "input_layernorm.weight"), nullptr));
    lv.post_attention_layernorm = reinterpret_cast<const float*>(
        wbase + find_offset(layer_tensor_name(l, "post_attention_layernorm.weight"), nullptr));
    lv.q_norm =
        reinterpret_cast<const float*>(wbase + find_offset(layer_tensor_name(l, "self_attn.q_norm.weight"), nullptr));
    lv.k_norm =
        reinterpret_cast<const float*>(wbase + find_offset(layer_tensor_name(l, "self_attn.k_norm.weight"), nullptr));
    lv.attention_conv_base = reinterpret_cast<const float*>(
        wbase + find_offset(layer_tensor_name(l, "attention_conv.base_kernel"), nullptr));
    lv.mlp_conv_base = reinterpret_cast<const float*>(
        wbase + find_offset(layer_tensor_name(l, "mlp_conv.base_kernel"), nullptr));

    r = bind_mat(layer_tensor_name(l, "self_attn.q_proj.weight"), q_dim, H, lv.q_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "self_attn.k_proj.weight"), kv_dim, H, lv.k_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "self_attn.v_proj.weight"), kv_dim, H, lv.v_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "self_attn.o_proj.weight"), H, q_dim, lv.o_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "mlp.gate_proj.weight"), FF, H, lv.gate_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "mlp.up_proj.weight"), FF, H, lv.up_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "mlp.down_proj.weight"), H, FF, lv.down_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "attention_conv.kernel_projection.weight"), conv_rows, H,
                 lv.attention_conv_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "mlp_conv.kernel_projection.weight"), conv_rows, H,
                 lv.mlp_conv_proj);
    if (!r.ok()) return r;
  }

  if (gpu_mode_) {
    ze_arena_->record_arena_upload_complete(weight_arena_ptr_);
  }
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::load_from_arcjet_container(const Dflash2GpuInitConfig& init_cfg) {
  pack::ArcjetReader reader;
  auto r = reader.open(init_cfg.weights_path);
  if (!r.ok()) return r;
  if (init_cfg.verify_crc) {
    r = reader.verify_payloads(/*verify_tensor_crcs=*/true);
    if (!r.ok()) return r;
  }

  const std::vector<Dflash2ExpectedTensor> expected = dflash2_expected_tensors(cfg_);
  for (const auto& e : expected) {
    const ArcjetTensorDesc* td = reader.find_tensor(e.name);
    if (td == nullptr) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               ".arcjet-dflash2 missing required tensor: " + e.name);
    }
    auto vr = validate_container_tensor_desc(*td, e);
    if (!vr.ok()) return vr;
  }

  // Compute packed weight arena size across all 81 expected tensors (256 B aligned per tensor).
  uint64_t wc = 0ULL;
  std::vector<uint64_t> offsets(expected.size(), 0ULL);
  std::vector<const ArcjetTensorDesc*> descs(expected.size(), nullptr);
  for (size_t i = 0; i < expected.size(); ++i) {
    const ArcjetTensorDesc* td = reader.find_tensor(expected[i].name);
    descs[i] = td;
    offsets[i] = bump_align(wc, td->byte_size, 256ULL);
  }
  const uint64_t weight_bytes = align_up_u64(std::max<uint64_t>(wc, 256ULL), 256ULL);

  r = allocate_kv_and_scratch(init_cfg, weight_bytes);
  if (!r.ok()) return r;
  r = alloc_device_or_host_buf(weight_bytes, &weight_arena_ptr_, host_weight_buf_);
  if (!r.ok()) return r;
  mem_stats_.loaded_from_arcjet_container = true;

  auto* wbase = static_cast<uint8_t*>(weight_arena_ptr_);
  std::vector<uint8_t> tmp;
  for (size_t i = 0; i < expected.size(); ++i) {
    const ArcjetTensorDesc* td = descs[i];
    tmp.resize(static_cast<size_t>(td->byte_size));
    r = reader.read_tensor(expected[i].name, tmp.data(), tmp.size());
    if (!r.ok()) return r;
    r = upload_bytes(wbase + offsets[i], tmp.data(), tmp.size());
    if (!r.ok()) return r;
  }

  auto find_offset = [&](const std::string& name, const ArcjetTensorDesc** out_td) -> uint64_t {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i].name == name) {
        if (out_td) *out_td = descs[i];
        return offsets[i];
      }
    }
    return 0ULL;
  };

  auto bind_mat = [&](const std::string& name, uint32_t rows, uint32_t cols,
                      xe::QuantMatrixView& view) -> Result<void> {
    const ArcjetTensorDesc* td = nullptr;
    const uint64_t off = find_offset(name, &td);
    if (!td) return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "missing tensor: " + name);
    const auto dt = static_cast<ArcjetDType>(td->dtype);
    auto chk = check_linear_dtype_supported(dt, td->quant_group_size);
    if (!chk.ok()) return chk;
    view.data = wbase + off;
    view.dtype = dt;
    view.rows = rows;
    view.cols = cols;
    view.group_size = (td->quant_group_size == 0u) ? 32u : td->quant_group_size;
    view.has_zero_point = false;
    view.expert_stride_bytes = 0ULL;
    return Result<void>::Ok();
  };

  const uint32_t H = cfg_.hidden_size;
  const uint32_t FF = cfg_.intermediate_size;
  const uint32_t q_dim = cfg_.num_attention_heads * cfg_.head_dim;
  const uint32_t kv_dim = static_cast<uint32_t>(cfg_.kv_dim());
  const uint32_t conv_rows = cfg_.conv_projection_rows();
  const uint32_t R = cfg_.selector_rank;

  r = bind_mat("fc.weight", H, 5u * H, fc_);
  if (!r.ok()) return r;
  hidden_norm_ = reinterpret_cast<const float*>(wbase + find_offset("hidden_norm.weight", nullptr));
  final_norm_ = reinterpret_cast<const float*>(wbase + find_offset("norm.weight", nullptr));
  r = bind_mat("candidate_selector.hidden_projection.weight", R, H, selector_proj_);
  if (!r.ok()) return r;

  const ArcjetTensorDesc* pcb_td = nullptr;
  const ArcjetTensorDesc* scb_td = nullptr;
  const uint64_t pcb_off = find_offset("candidate_selector.predecessor_codebook", &pcb_td);
  const uint64_t scb_off = find_offset("candidate_selector.successor_codebook", &scb_td);
  if (!pcb_td || !scb_td) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "missing codebooks in container");
  }
  auto p_dt = resolve_container_codebook_dtype(*pcb_td);
  auto s_dt = resolve_container_codebook_dtype(*scb_td);
  if (!p_dt.ok()) return Result<void>::Err(p_dt.error(), p_dt.message());
  if (!s_dt.ok()) return Result<void>::Err(s_dt.error(), s_dt.message());
  if (p_dt.value() != s_dt.value()) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "codebook dtype mismatch in container");
  }
  codebook_dtype_ = p_dt.value();
  pred_codebook_ = wbase + pcb_off;
  succ_codebook_ = wbase + scb_off;

  layers_.resize(cfg_.num_hidden_layers);
  for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
    auto& lv = layers_[l];
    lv.input_layernorm =
        reinterpret_cast<const float*>(wbase + find_offset(layer_tensor_name(l, "input_layernorm.weight"), nullptr));
    lv.post_attention_layernorm = reinterpret_cast<const float*>(
        wbase + find_offset(layer_tensor_name(l, "post_attention_layernorm.weight"), nullptr));
    lv.q_norm =
        reinterpret_cast<const float*>(wbase + find_offset(layer_tensor_name(l, "self_attn.q_norm.weight"), nullptr));
    lv.k_norm =
        reinterpret_cast<const float*>(wbase + find_offset(layer_tensor_name(l, "self_attn.k_norm.weight"), nullptr));
    lv.attention_conv_base = reinterpret_cast<const float*>(
        wbase + find_offset(layer_tensor_name(l, "attention_conv.base_kernel"), nullptr));
    lv.mlp_conv_base = reinterpret_cast<const float*>(
        wbase + find_offset(layer_tensor_name(l, "mlp_conv.base_kernel"), nullptr));

    r = bind_mat(layer_tensor_name(l, "self_attn.q_proj.weight"), q_dim, H, lv.q_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "self_attn.k_proj.weight"), kv_dim, H, lv.k_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "self_attn.v_proj.weight"), kv_dim, H, lv.v_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "self_attn.o_proj.weight"), H, q_dim, lv.o_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "mlp.gate_proj.weight"), FF, H, lv.gate_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "mlp.up_proj.weight"), FF, H, lv.up_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "mlp.down_proj.weight"), H, FF, lv.down_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "attention_conv.kernel_projection.weight"), conv_rows, H,
                 lv.attention_conv_proj);
    if (!r.ok()) return r;
    r = bind_mat(layer_tensor_name(l, "mlp_conv.kernel_projection.weight"), conv_rows, H,
                 lv.mlp_conv_proj);
    if (!r.ok()) return r;
  }

  if (gpu_mode_) {
    ze_arena_->record_arena_upload_complete(weight_arena_ptr_);
  }
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::init_from_ref_weights(const Dflash2RefDims& dims,
                                                      const Dflash2RefWeights& weights,
                                                      const Dflash2GpuInitConfig& opts) {
  shutdown();
  auto chk = check_linear_dtype_supported(opts.linear_dtype, opts.linear_group_size);
  if (!chk.ok()) return chk;

  cfg_ = Dflash2Config{};
  cfg_.num_hidden_layers = dims.num_hidden_layers;
  cfg_.hidden_size = dims.hidden_size;
  cfg_.intermediate_size = dims.intermediate_size;
  cfg_.vocab_size = dims.vocab_size;
  cfg_.max_position_embeddings = dims.max_position_embeddings;
  cfg_.num_attention_heads = dims.num_attention_heads;
  cfg_.num_key_value_heads = dims.num_key_value_heads;
  cfg_.head_dim = dims.head_dim;
  cfg_.sliding_window = dims.sliding_window;
  cfg_.block_size = dims.block_size;
  cfg_.mask_token_id = dims.mask_token_id;
  cfg_.conv_kernel_size = dims.conv_kernel_size;
  cfg_.conv_group_size = dims.conv_group_size;
  cfg_.selector_rank = dims.selector_rank;
  cfg_.selector_top_k = dims.selector_top_k;
  cfg_.rms_norm_eps = dims.rms_norm_eps;
  cfg_.rope_theta = dims.rope_theta;

  ze_ctx_ = opts.ze_ctx;
  ze_modules_ = opts.ze_modules;
  ze_arena_ = opts.ze_arena;
  gpu_mode_ = (ze_ctx_ != nullptr);
  if (gpu_mode_ && (!ze_modules_ || !ze_arena_)) {
    shutdown();
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "init_from_ref_weights: GPU mode requires ze_modules and ze_arena");
  }
  target_hooks_ = opts.target_hooks;
  if (target_hooks_.embed_fn == nullptr && target_hooks_.target_embed_f32_dev == nullptr &&
      !weights.target_embed.empty()) {
    target_hooks_.target_embed_f32_dev = weights.target_embed.data();
  }
  if (target_hooks_.lm_head_fn == nullptr && target_hooks_.target_lm_head_view.data == nullptr &&
      !weights.target_lm_head.empty()) {
    target_hooks_.target_lm_head_view.data = weights.target_lm_head.data();
    target_hooks_.target_lm_head_view.dtype = ArcjetDType::FP32;
    target_hooks_.target_lm_head_view.rows = dims.vocab_size;
    target_hooks_.target_lm_head_view.cols = dims.hidden_size;
  }
  codebook_dtype_ = opts.codebook_dtype;
  sample_seed_ = opts.sample_seed;

  auto kr = xe::dflash2::init(make_exec());
  if (!kr.ok()) {
    shutdown();
    return kr;
  }

  const uint32_t H = dims.hidden_size;
  const uint32_t FF = dims.intermediate_size;
  const uint32_t q_dim = dims.q_dim();
  const uint32_t kv_dim = dims.kv_dim();
  const uint32_t conv_rows = dims.conv_projection_rows();
  const uint32_t conv_base_numel = 2u * dims.conv_kernel_size * H;
  const uint32_t R = dims.selector_rank;
  const uint32_t V = dims.vocab_size;
  const ArcjetDType ldt = opts.linear_dtype;
  const uint16_t lgs = opts.linear_group_size;

  uint64_t wc = 0ULL;
  const uint64_t off_fc = bump_align(wc, dflash2_packed_matrix_bytes(ldt, H, 5u * H, lgs));
  const uint64_t off_hnorm = bump_align(wc, static_cast<uint64_t>(H) * sizeof(float));
  const uint64_t off_fnorm = bump_align(wc, static_cast<uint64_t>(H) * sizeof(float));
  const uint64_t off_sproj = bump_align(wc, dflash2_packed_matrix_bytes(ldt, R, H, lgs));
  const uint64_t off_pcb = bump_align(wc, dflash2_packed_codebook_bytes(codebook_dtype_, V, R));
  const uint64_t off_scb = bump_align(wc, dflash2_packed_codebook_bytes(codebook_dtype_, V, R));

  struct LayerOffs {
    uint64_t in_ln, post_ln, q_norm, k_norm, attn_cb, mlp_cb;
    uint64_t q_proj, k_proj, v_proj, o_proj, gate, up, down, attn_cp, mlp_cp;
  };
  std::vector<LayerOffs> loffs(dims.num_hidden_layers);
  for (uint32_t l = 0u; l < dims.num_hidden_layers; ++l) {
    auto& o = loffs[l];
    o.in_ln = bump_align(wc, static_cast<uint64_t>(H) * sizeof(float));
    o.post_ln = bump_align(wc, static_cast<uint64_t>(H) * sizeof(float));
    o.q_norm = bump_align(wc, static_cast<uint64_t>(dims.head_dim) * sizeof(float));
    o.k_norm = bump_align(wc, static_cast<uint64_t>(dims.head_dim) * sizeof(float));
    o.attn_cb = bump_align(wc, static_cast<uint64_t>(conv_base_numel) * sizeof(float));
    o.mlp_cb = bump_align(wc, static_cast<uint64_t>(conv_base_numel) * sizeof(float));
    o.q_proj = bump_align(wc, dflash2_packed_matrix_bytes(ldt, q_dim, H, lgs));
    o.k_proj = bump_align(wc, dflash2_packed_matrix_bytes(ldt, kv_dim, H, lgs));
    o.v_proj = bump_align(wc, dflash2_packed_matrix_bytes(ldt, kv_dim, H, lgs));
    o.o_proj = bump_align(wc, dflash2_packed_matrix_bytes(ldt, H, q_dim, lgs));
    o.gate = bump_align(wc, dflash2_packed_matrix_bytes(ldt, FF, H, lgs));
    o.up = bump_align(wc, dflash2_packed_matrix_bytes(ldt, FF, H, lgs));
    o.down = bump_align(wc, dflash2_packed_matrix_bytes(ldt, H, FF, lgs));
    o.attn_cp = bump_align(wc, dflash2_packed_matrix_bytes(ldt, conv_rows, H, lgs));
    o.mlp_cp = bump_align(wc, dflash2_packed_matrix_bytes(ldt, conv_rows, H, lgs));
  }
  const uint64_t weight_bytes = align_up_u64(wc, 256ULL);

  auto ar = allocate_kv_and_scratch(opts, weight_bytes);
  if (!ar.ok()) {
    shutdown();
    return ar;
  }
  ar = alloc_device_or_host_buf(weight_bytes, &weight_arena_ptr_, host_weight_buf_);
  if (!ar.ok()) {
    shutdown();
    return ar;
  }

  auto* wbase = static_cast<uint8_t*>(weight_arena_ptr_);
  std::vector<uint8_t> packed_tmp;

  auto pack_upload_mat = [&](const std::vector<float>& src, uint32_t rows, uint32_t cols,
                             uint64_t off, xe::QuantMatrixView& view) -> Result<void> {
    auto pr = dflash2_pack_matrix_f32(ldt, lgs, rows, cols, src.data(), packed_tmp);
    if (!pr.ok()) return pr;
    auto ur = upload_bytes(wbase + off, packed_tmp.data(), packed_tmp.size());
    if (!ur.ok()) return ur;
    view.data = wbase + off;
    view.dtype = ldt;
    view.rows = rows;
    view.cols = cols;
    view.group_size = (ldt == ArcjetDType::Q8_0_XE || lgs == 0u) ? 32u : lgs;
    view.has_zero_point = false;
    view.expert_stride_bytes = 0ULL;
    return Result<void>::Ok();
  };

  Result<void> res = pack_upload_mat(weights.fc, H, 5u * H, off_fc, fc_);
  if (res.ok()) res = upload_bytes(wbase + off_hnorm, weights.hidden_norm.data(), weights.hidden_norm.size() * sizeof(float));
  if (res.ok()) res = upload_bytes(wbase + off_fnorm, weights.norm.data(), weights.norm.size() * sizeof(float));
  if (res.ok()) res = pack_upload_mat(weights.selector_proj, R, H, off_sproj, selector_proj_);
  if (res.ok()) {
    res = dflash2_pack_codebook_f32(codebook_dtype_, V, R, weights.predecessor_codebook.data(), packed_tmp);
    if (res.ok()) res = upload_bytes(wbase + off_pcb, packed_tmp.data(), packed_tmp.size());
  }
  if (res.ok()) {
    res = dflash2_pack_codebook_f32(codebook_dtype_, V, R, weights.successor_codebook.data(), packed_tmp);
    if (res.ok()) res = upload_bytes(wbase + off_scb, packed_tmp.data(), packed_tmp.size());
  }
  hidden_norm_ = reinterpret_cast<const float*>(wbase + off_hnorm);
  final_norm_ = reinterpret_cast<const float*>(wbase + off_fnorm);
  pred_codebook_ = wbase + off_pcb;
  succ_codebook_ = wbase + off_scb;

  layers_.resize(dims.num_hidden_layers);
  for (uint32_t l = 0u; l < dims.num_hidden_layers && res.ok(); ++l) {
    const auto& rw = weights.layers[l];
    const auto& o = loffs[l];
    auto& lv = layers_[l];
    lv.input_layernorm = reinterpret_cast<const float*>(wbase + o.in_ln);
    lv.post_attention_layernorm = reinterpret_cast<const float*>(wbase + o.post_ln);
    lv.q_norm = reinterpret_cast<const float*>(wbase + o.q_norm);
    lv.k_norm = reinterpret_cast<const float*>(wbase + o.k_norm);
    lv.attention_conv_base = reinterpret_cast<const float*>(wbase + o.attn_cb);
    lv.mlp_conv_base = reinterpret_cast<const float*>(wbase + o.mlp_cb);

    res = upload_bytes(wbase + o.in_ln, rw.input_layernorm.data(), rw.input_layernorm.size() * sizeof(float));
    if (res.ok()) res = upload_bytes(wbase + o.post_ln, rw.post_attention_layernorm.data(), rw.post_attention_layernorm.size() * sizeof(float));
    if (res.ok()) res = upload_bytes(wbase + o.q_norm, rw.q_norm.data(), rw.q_norm.size() * sizeof(float));
    if (res.ok()) res = upload_bytes(wbase + o.k_norm, rw.k_norm.data(), rw.k_norm.size() * sizeof(float));
    if (res.ok()) res = upload_bytes(wbase + o.attn_cb, rw.attention_conv_base.data(), rw.attention_conv_base.size() * sizeof(float));
    if (res.ok()) res = upload_bytes(wbase + o.mlp_cb, rw.mlp_conv_base.data(), rw.mlp_conv_base.size() * sizeof(float));
    if (res.ok()) res = pack_upload_mat(rw.q_proj, q_dim, H, o.q_proj, lv.q_proj);
    if (res.ok()) res = pack_upload_mat(rw.k_proj, kv_dim, H, o.k_proj, lv.k_proj);
    if (res.ok()) res = pack_upload_mat(rw.v_proj, kv_dim, H, o.v_proj, lv.v_proj);
    if (res.ok()) res = pack_upload_mat(rw.o_proj, H, q_dim, o.o_proj, lv.o_proj);
    if (res.ok()) res = pack_upload_mat(rw.gate_proj, FF, H, o.gate, lv.gate_proj);
    if (res.ok()) res = pack_upload_mat(rw.up_proj, FF, H, o.up, lv.up_proj);
    if (res.ok()) res = pack_upload_mat(rw.down_proj, H, FF, o.down, lv.down_proj);
    if (res.ok()) res = pack_upload_mat(rw.attention_conv_proj, conv_rows, H, o.attn_cp, lv.attention_conv_proj);
    if (res.ok()) res = pack_upload_mat(rw.mlp_conv_proj, conv_rows, H, o.mlp_cp, lv.mlp_conv_proj);
  }
  if (!res.ok()) {
    shutdown();
    return res;
  }
  ready_ = true;
  return Result<void>::Ok();
}

// ============================================================================
// Multi-Slot Sliding-Window KV Ring Management (O(1), 0 allocations)
// ============================================================================

Result<void> Dflash2GpuDrafter::select_slot(uint32_t slot_id) noexcept {
  if (!ready_ || slot_id >= max_slots_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "DFlash2 select_slot out of range");
  }
  if (slot_id == active_slot_) {
    return Result<void>::Ok();
  }
  // Shared active-slot lazy tap ring: flush current active slot cleanly before switching so zero
  // buffered `<think>` taps are lost across multi-agent slot switches.
  if (lazy_.pending_rows > 0u || lazy_.dropped_rows > 0u) {
    try {
      auto fr = flush_pending_taps();
      if (!fr.ok()) return fr;
    } catch (...) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                               "DFlash2 select_slot: flush_pending_taps failed");
    }
  }
  active_slot_ = slot_id;
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::rollback_slot(uint32_t slot_id, uint32_t drop_rows) noexcept {
  if (!ready_ || slot_id >= max_slots_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "DFlash2 rollback_slot out of range");
  }
  SlotState& s = slots_[slot_id];
  if (drop_rows == 0u) return Result<void>::Ok();

  if (slot_id == active_slot_ && (lazy_.pending_rows > 0u || lazy_.dropped_rows > 0u)) {
    const uint64_t total_avail = static_cast<uint64_t>(lazy_.pending_rows) +
                                 static_cast<uint64_t>(lazy_.dropped_rows) +
                                 static_cast<uint64_t>(s.ring_rows);
    if (static_cast<uint64_t>(drop_rows) > total_avail) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "DFlash2 rollback_slot drop_rows exceeds live ring_rows");
    }
    // Stage 1: consume buffered pending lazy rows from newest tail backward (O(1), zero GPU work).
    const uint32_t drop_pending = std::min<uint32_t>(drop_rows, lazy_.pending_rows);
    if (drop_pending > 0u) {
      lazy_.write_pos = (lazy_.write_pos + lazy_tap_capacity_ - (drop_pending % lazy_tap_capacity_)) %
                        lazy_tap_capacity_;
      lazy_.pending_rows -= drop_pending;
    }
    // Stage 2: absorb wrapped-out dropped lazy rows BEFORE touching committed pre-<think> KV!
    const uint32_t rem_after_pending = drop_rows - drop_pending;
    const uint32_t drop_dropped = std::min<uint32_t>(rem_after_pending, lazy_.dropped_rows);
    lazy_.dropped_rows -= drop_dropped;

    // Stage 3: only rewind committed KV ring after exhausting both pending and dropped lazy rows.
    const uint32_t drop_kv = rem_after_pending - drop_dropped;
    if (drop_kv > 0u) {
      s.ring_next = (s.ring_next + ring_capacity_ - (drop_kv % ring_capacity_)) % ring_capacity_;
      s.ring_rows -= drop_kv;
      s.context_len = (drop_kv <= s.context_len) ? (s.context_len - drop_kv) : 0u;
    }

    // Maintain exact logical `next_pos` so subsequent lazy appends never snap backward by
    // `lazy_.dropped_rows`.
    if (lazy_.pending_rows > 0u) {
      const uint32_t last_idx = (lazy_.write_pos + lazy_tap_capacity_ - 1u) % lazy_tap_capacity_;
      lazy_.next_pos = lazy_pos_[last_idx] + 1u;
      lazy_.has_next_pos = true;
    } else if (lazy_.dropped_rows > 0u) {
      lazy_.write_pos = 0u;
      const uint32_t dropped_from_lazy = drop_pending + drop_dropped;
      const uint32_t min_logical = s.context_len + lazy_.dropped_rows;
      if (lazy_.has_next_pos && lazy_.next_pos >= dropped_from_lazy) {
        lazy_.next_pos = std::max<uint32_t>(min_logical, lazy_.next_pos - dropped_from_lazy);
      } else {
        lazy_.next_pos = min_logical;
      }
      lazy_.has_next_pos = true;
    } else {
      lazy_ = LazyTapSlotState{};
    }
    return Result<void>::Ok();
  }

  if (drop_rows > s.ring_rows) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "DFlash2 rollback_slot drop_rows exceeds live ring_rows");
  }
  s.ring_next = (s.ring_next + ring_capacity_ - (drop_rows % ring_capacity_)) % ring_capacity_;
  s.ring_rows -= drop_rows;
  s.context_len = (drop_rows <= s.context_len) ? (s.context_len - drop_rows) : 0u;
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::reset_slot(uint32_t slot_id) noexcept {
  if (!ready_ || slot_id >= max_slots_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "DFlash2 reset_slot out of range");
  }
  slots_[slot_id] = SlotState{};
  if (slot_id == active_slot_) {
    lazy_ = LazyTapSlotState{};
  }
  return Result<void>::Ok();
}

void Dflash2GpuDrafter::reset_all_slots() noexcept {
  for (auto& s : slots_) s = SlotState{};
  lazy_ = LazyTapSlotState{};
}

uint32_t Dflash2GpuDrafter::pending_tap_rows(uint32_t slot_id) const noexcept {
  return (slot_id < slots_.size() && slot_id == active_slot_) ? lazy_.pending_rows : 0u;
}

uint32_t Dflash2GpuDrafter::dropped_lazy_tap_rows(uint32_t slot_id) const noexcept {
  return (slot_id < slots_.size() && slot_id == active_slot_) ? lazy_.dropped_rows : 0u;
}

void Dflash2GpuDrafter::discard_pending_taps(uint32_t slot_id) noexcept {
  if (slot_id < slots_.size() && slot_id == active_slot_) {
    lazy_ = LazyTapSlotState{};
  }
}

uint32_t Dflash2GpuDrafter::slot_committed_context_len(uint32_t slot_id) const noexcept {
  return (slot_id < slots_.size()) ? slots_[slot_id].context_len : 0u;
}

uint32_t Dflash2GpuDrafter::slot_context_len(uint32_t slot_id) const noexcept {
  if (slot_id >= slots_.size()) return 0u;
  const uint32_t committed = slots_[slot_id].context_len;
  if (slot_id == active_slot_ && (lazy_.pending_rows > 0u || lazy_.dropped_rows > 0u)) {
    const uint32_t logical = committed + lazy_.dropped_rows + lazy_.pending_rows;
    return lazy_.has_next_pos ? std::max<uint32_t>(committed, lazy_.next_pos) : logical;
  }
  return committed;
}

uint32_t Dflash2GpuDrafter::slot_ring_rows(uint32_t slot_id) const noexcept {
  return (slot_id < slots_.size()) ? slots_[slot_id].ring_rows : 0u;
}

uint32_t Dflash2GpuDrafter::slot_ring_next(uint32_t slot_id) const noexcept {
  return (slot_id < slots_.size()) ? slots_[slot_id].ring_next : 0u;
}

// ============================================================================
// Context Tap Ingestion & Single-CL Recording (0 steady-state allocations,
// RAII SlotStateGuard per CODING_STANDARDS.md §2.5, zero cross-WG aliasing §3.6)
// ============================================================================

namespace {
// RAII guard restoring SlotState on any early error return (CODING_STANDARDS.md §2.5).
template <typename StateT>
class SlotStateGuard {
 public:
  explicit SlotStateGuard(StateT& target) noexcept : target_(target), saved_(target) {}
  ~SlotStateGuard() {
    if (!committed_) target_ = saved_;
  }
  SlotStateGuard(const SlotStateGuard&) = delete;
  SlotStateGuard& operator=(const SlotStateGuard&) = delete;
  void commit() noexcept { committed_ = true; }

 private:
  StateT& target_;
  StateT saved_;
  bool committed_ = false;
};
}  // namespace

Result<void> Dflash2GpuDrafter::record_append_context_chunk_concat(
    const xe::XeExecContext& exec,
    const float* taps_concat_chunk,
    uint32_t chunk_rows,
    const uint32_t* positions_chunk,
    bool positions_already_staged) {
  if (chunk_rows == 0u) return Result<void>::Ok();
  if (chunk_rows > max_context_chunk_ || chunk_rows > ring_capacity_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "record_append_context_chunk_concat: chunk_rows exceeds capacity");
  }
  SlotState& slot = slots_[active_slot_];
  SlotKvViews& kv = slot_kv_[active_slot_];

  const uint32_t* pos_dev = nullptr;
  if (positions_chunk != nullptr) {
    const size_t pbytes = static_cast<size_t>(chunk_rows) * sizeof(uint32_t);
    const uint32_t* staged_src = positions_chunk;
    if (!positions_already_staged) {
      std::memcpy(staging_.ctx_pos, positions_chunk, pbytes);
      staged_src = staging_.ctx_pos;
    }
    auto cr = xe::dflash2::append_copy(exec, scratch_.ctx_pos, staged_src, pbytes);
    if (!cr.ok()) return cr;
    pos_dev = scratch_.ctx_pos;
  }

  auto r = xe::dflash2::gemm_f32(exec, fc_, taps_concat_chunk, scratch_.ctx_hidden, chunk_rows,
                                 scratch_.a_f16, scratch_.splitk_partial,
                                 scratch_.max_splitk_floats);
  if (!r.ok()) return r;

  r = xe::dflash2::rmsnorm_f32(exec, scratch_.ctx_hidden, hidden_norm_, scratch_.ctx_norm,
                               chunk_rows, cfg_.hidden_size, cfg_.rms_norm_eps);
  if (!r.ok()) return r;

  // Prepare A_f16 once for ctx_norm across all layers' k_proj / v_proj when quantized.
  const bool quant_kv = (layers_[0].k_proj.dtype != ArcjetDType::FP32);
  const uint32_t kv_k_pad =
      xe::dflash2::gemm_k_pad(layers_[0].k_proj.dtype, cfg_.hidden_size, layers_[0].k_proj.group_size);
  if (quant_kv) {
    r = xe::dflash2::prep_a_f32_to_f16(exec, scratch_.ctx_norm, scratch_.a_f16, chunk_rows,
                                       cfg_.hidden_size, kv_k_pad);
    if (!r.ok()) return r;
  }

  for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
    const auto& lv = layers_[l];
    const bool same_pad =
        (lv.k_proj.dtype == layers_[0].k_proj.dtype && lv.k_proj.group_size == layers_[0].k_proj.group_size &&
         lv.v_proj.dtype == layers_[0].k_proj.dtype && lv.v_proj.group_size == layers_[0].k_proj.group_size);
    if (quant_kv && same_pad) {
      r = xe::dflash2::gemm_f16_in(exec, lv.k_proj, scratch_.ctx_norm, scratch_.a_f16, kv_k_pad,
                                   scratch_.ctx_k, chunk_rows, scratch_.splitk_partial,
                                   scratch_.max_splitk_floats);
      if (!r.ok()) return r;
      r = xe::dflash2::gemm_f16_in(exec, lv.v_proj, scratch_.ctx_norm, scratch_.a_f16, kv_k_pad,
                                   scratch_.ctx_v, chunk_rows, scratch_.splitk_partial,
                                   scratch_.max_splitk_floats);
      if (!r.ok()) return r;
    } else {
      r = xe::dflash2::gemm_f32(exec, lv.k_proj, scratch_.ctx_norm, scratch_.ctx_k, chunk_rows,
                                scratch_.a_f16, scratch_.splitk_partial, scratch_.max_splitk_floats);
      if (!r.ok()) return r;
      r = xe::dflash2::gemm_f32(exec, lv.v_proj, scratch_.ctx_norm, scratch_.ctx_v, chunk_rows,
                                scratch_.a_f16, scratch_.splitk_partial, scratch_.max_splitk_floats);
      if (!r.ok()) return r;
    }

    r = xe::dflash2::kv_ring_append_f16(
        exec, scratch_.ctx_k, scratch_.ctx_v, lv.k_norm, scratch_.inv_freq, pos_dev, kv.k_ring[l],
        kv.v_ring[l], kv.ring_pos, chunk_rows, cfg_.num_key_value_heads, cfg_.head_dim,
        slot.ring_next, ring_capacity_, slot.context_len, /*write_ring_pos=*/(l == 0u),
        cfg_.rms_norm_eps);
    if (!r.ok()) return r;
  }

  slot.ring_next = (slot.ring_next + chunk_rows) % ring_capacity_;
  slot.ring_rows = std::min<uint32_t>(slot.ring_rows + chunk_rows, ring_capacity_);
  if (positions_chunk != nullptr) {
    uint32_t max_pos = positions_chunk[0];
    for (uint32_t i = 1u; i < chunk_rows; ++i) {
      if (positions_chunk[i] > max_pos) max_pos = positions_chunk[i];
    }
    if (max_pos + 1u > slot.context_len) slot.context_len = max_pos + 1u;
  } else {
    slot.context_len += chunk_rows;
  }
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::record_append_context_concat(const xe::XeExecContext& exec,
                                                             const float* taps_concat,
                                                             uint32_t rows,
                                                             const uint32_t* positions) {
  if (rows == 0u) return Result<void>::Ok();
  SlotState& slot = slots_[active_slot_];
  // CODING_STANDARDS.md §3.6: when rows > sliding_window, skip the out-of-window prefix
  // logically so at most sliding_window <= ring_capacity rows are projected and no WGs alias.
  uint32_t skip = 0u;
  if (cfg_.sliding_window > 0u && rows > cfg_.sliding_window) {
    skip = rows - cfg_.sliding_window;
    slot.ring_next = (slot.ring_next + (skip % ring_capacity_)) % ring_capacity_;
    slot.ring_rows = 0u;
    if (positions == nullptr) {
      slot.context_len += skip;
    } else {
      uint32_t max_skip = positions[0];
      for (uint32_t i = 1u; i < skip; ++i) {
        if (positions[i] > max_skip) max_skip = positions[i];
      }
      if (max_skip + 1u > slot.context_len) slot.context_len = max_skip + 1u;
    }
  }
  const uint32_t taps_dim = 5u * cfg_.hidden_size;
  for (uint32_t off = skip; off < rows; off += max_context_chunk_) {
    const uint32_t chunk = std::min<uint32_t>(rows - off, max_context_chunk_);
    const float* src = taps_concat + static_cast<size_t>(off) * taps_dim;
    const uint32_t* pos_ptr = (positions != nullptr) ? (positions + off) : nullptr;
    auto r = record_append_context_chunk_concat(exec, src, chunk, pos_ptr);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::record_append_context_taps(
    const xe::XeExecContext& exec,
    const float* const taps[kDflash2MaxTaps],
    uint32_t rows,
    const uint32_t* positions) {
  if (rows == 0u) return Result<void>::Ok();
  SlotState& slot = slots_[active_slot_];
  uint32_t skip = 0u;
  if (cfg_.sliding_window > 0u && rows > cfg_.sliding_window) {
    skip = rows - cfg_.sliding_window;
    slot.ring_next = (slot.ring_next + (skip % ring_capacity_)) % ring_capacity_;
    slot.ring_rows = 0u;
    if (positions == nullptr) {
      slot.context_len += skip;
    } else {
      uint32_t max_skip = positions[0];
      for (uint32_t i = 1u; i < skip; ++i) {
        if (positions[i] > max_skip) max_skip = positions[i];
      }
      if (max_skip + 1u > slot.context_len) slot.context_len = max_skip + 1u;
    }
  }
  const uint32_t H = cfg_.hidden_size;
  for (uint32_t off = skip; off < rows; off += max_context_chunk_) {
    const uint32_t chunk = std::min<uint32_t>(rows - off, max_context_chunk_);
    const float* chunk_taps[kDflash2MaxTaps];
    for (uint32_t s = 0u; s < kDflash2MaxTaps; ++s) {
      chunk_taps[s] = taps[s] + static_cast<size_t>(off) * H;
    }
    auto cr = xe::dflash2::concat_taps_f32(exec, chunk_taps, scratch_.taps_concat, chunk, H);
    if (!cr.ok()) return cr;
    const uint32_t* pos_ptr = (positions != nullptr) ? (positions + off) : nullptr;
    auto ar = record_append_context_chunk_concat(exec, scratch_.taps_concat, chunk, pos_ptr);
    if (!ar.ok()) return ar;
  }
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::buffer_context_taps_lazy(
    const float* const taps[kDflash2MaxTaps],
    uint32_t rows,
    const uint32_t* positions,
    const xe::XeExecContext* external_exec) {
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Dflash2GpuDrafter not initialized");
  }
  if (rows == 0u) return Result<void>::Ok();
  if (!taps) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "buffer_context_taps_lazy: null taps array");
  }
  for (uint32_t s = 0u; s < kDflash2MaxTaps; ++s) {
    if (taps[s] == nullptr) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "buffer_context_taps_lazy: null tap slot");
    }
  }
  if (lazy_tap_capacity_ == 0u || lazy_taps_ring_dev_ == nullptr) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                             "buffer_context_taps_lazy: lazy tap ring unallocated");
  }
  // CODING_STANDARDS.md §2.3 & cold-review Finding 2: validate caller-provided `external_exec`
  // GPU-mode parity and explicit command list handle (never allowing open primary CL aliasing),
  // and ALWAYS bind `exec.modules = ze_modules_` to prevent null-deref in kernel lookup.
  if (external_exec != nullptr) {
    if ((external_exec->ctx != nullptr) != gpu_mode_) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "buffer_context_taps_lazy: external_exec GPU mode mismatch");
    }
    if (gpu_mode_ && external_exec->cmd_list == nullptr) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "buffer_context_taps_lazy: GPU external_exec requires an explicit cmd_list");
    }
  }

  SlotStateGuard<LazyTapSlotState> lazy_guard(lazy_);
  if (!lazy_.has_next_pos) {
    lazy_.next_pos = slots_[active_slot_].context_len;
    lazy_.has_next_pos = true;
  }

  uint32_t skip = 0u;
  if (rows > lazy_tap_capacity_) {
    skip = rows - lazy_tap_capacity_;
    lazy_.dropped_rows += lazy_.pending_rows + skip;
    lazy_.pending_rows = 0u;
    lazy_.write_pos = 0u;
    if (positions == nullptr) {
      lazy_.next_pos += skip;
    } else {
      uint32_t max_skip = positions[0];
      for (uint32_t i = 1u; i < skip; ++i) {
        if (positions[i] > max_skip) max_skip = positions[i];
      }
      if (max_skip + 1u > lazy_.next_pos) lazy_.next_pos = max_skip + 1u;
    }
  }

  const uint32_t take = rows - skip;
  const uint32_t seg1 = std::min<uint32_t>(take, lazy_tap_capacity_ - lazy_.write_pos);
  const uint32_t seg2 = take - seg1;
  const uint32_t H = cfg_.hidden_size;
  const size_t row_stride = static_cast<size_t>(5u) * static_cast<size_t>(H);

  const bool own_cl = (external_exec == nullptr && gpu_mode_);
  xe::XeExecContext exec =
      (external_exec != nullptr) ? *external_exec : make_exec(/*auto_barrier=*/true);
  exec.modules = gpu_mode_ ? ze_modules_ : nullptr;

  if (own_cl) {
    auto rr = ze_ctx_->reset_cmd_list();
    if (!rr.ok()) return rr;
  }

  auto record_seg = [&](const xe::XeExecContext& seg_exec, uint32_t src_row_off,
                        uint32_t dst_ring_row, uint32_t seg_rows) -> Result<void> {
    if (seg_rows == 0u) return Result<void>::Ok();
    const float* seg_taps[kDflash2MaxTaps];
    for (uint32_t s = 0u; s < kDflash2MaxTaps; ++s) {
      seg_taps[s] = taps[s] + static_cast<size_t>(src_row_off) * H;
    }
    return xe::dflash2::concat_taps_f32(
        seg_exec, seg_taps, lazy_taps_ring_dev_ + static_cast<size_t>(dst_ring_row) * row_stride,
        seg_rows, H);
  };

  // On ring wrap (`seg2 > 0`), `seg1` and `seg2` write strictly disjoint memory ranges; suppress
  // redundant intermediate barrier on `seg1` and honor caller's `exec.auto_barrier` ONLY on `seg2`.
  if (seg2 > 0u) {
    xe::XeExecContext seg1_exec = exec;
    seg1_exec.auto_barrier = false;
    auto r = record_seg(seg1_exec, skip, lazy_.write_pos, seg1);
    if (!r.ok()) return r;
    r = record_seg(exec, skip + seg1, 0u, seg2);
    if (!r.ok()) return r;
  } else {
    auto r = record_seg(exec, skip, lazy_.write_pos, seg1);
    if (!r.ok()) return r;
  }

  if (own_cl) {
    auto r = ze_ctx_->submit_and_sync();
    if (!r.ok()) return r;
  }

  for (uint32_t i = 0u; i < take; ++i) {
    const uint32_t ring_idx = (lazy_.write_pos + i) % lazy_tap_capacity_;
    const uint32_t p = (positions != nullptr) ? positions[skip + i] : lazy_.next_pos;
    lazy_pos_[ring_idx] = p;
    if (positions != nullptr) {
      if (p + 1u > lazy_.next_pos) lazy_.next_pos = p + 1u;
    } else {
      ++lazy_.next_pos;
    }
  }

  if (lazy_.pending_rows + take > lazy_tap_capacity_) {
    lazy_.dropped_rows += (lazy_.pending_rows + take) - lazy_tap_capacity_;
    lazy_.pending_rows = lazy_tap_capacity_;
  } else {
    lazy_.pending_rows += take;
  }
  lazy_.write_pos = (lazy_.write_pos + take) % lazy_tap_capacity_;
  lazy_guard.commit();
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::flush_pending_taps() {
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Dflash2GpuDrafter not initialized");
  }
  if (lazy_.pending_rows == 0u) {
    if (lazy_.dropped_rows > 0u) {
      SlotState& slot = slots_[active_slot_];
      const uint32_t target_len =
          lazy_.has_next_pos ? lazy_.next_pos : (slot.context_len + lazy_.dropped_rows);
      if (target_len > slot.context_len) slot.context_len = target_len;
      lazy_ = LazyTapSlotState{};
    }
    return Result<void>::Ok();
  }

  SlotStateGuard<SlotState> slot_guard(slots_[active_slot_]);
  SlotStateGuard<LazyTapSlotState> lazy_guard(lazy_);

  const uint32_t total = lazy_.pending_rows;
  const uint32_t read_start =
      (lazy_.write_pos + lazy_tap_capacity_ - (total % lazy_tap_capacity_)) % lazy_tap_capacity_;
  const uint32_t seg1 = std::min<uint32_t>(total, lazy_tap_capacity_ - read_start);
  const uint32_t seg2 = total - seg1;

  // Stage all chronological positions once into pre-allocated USM_Host staging so the entire flush
  // executes in ONE single command-list submission with zero heap allocations.
  for (uint32_t i = 0u; i < seg1; ++i) {
    staging_.ctx_pos[i] = lazy_pos_[read_start + i];
  }
  for (uint32_t i = 0u; i < seg2; ++i) {
    staging_.ctx_pos[seg1 + i] = lazy_pos_[i];
  }

  const xe::XeExecContext exec = make_exec(/*auto_barrier=*/true);
  if (gpu_mode_) {
    auto rr = ze_ctx_->reset_cmd_list();
    if (!rr.ok()) return rr;
  }

  const size_t row_stride = static_cast<size_t>(5u) * static_cast<size_t>(cfg_.hidden_size);
  auto flush_segment = [&](uint32_t ring_row_off, uint32_t seg_rows,
                           uint32_t staged_pos_off) -> Result<void> {
    for (uint32_t off = 0u; off < seg_rows; off += max_context_chunk_) {
      const uint32_t chunk = std::min<uint32_t>(seg_rows - off, max_context_chunk_);
      const float* src = lazy_taps_ring_dev_ + static_cast<size_t>(ring_row_off + off) * row_stride;
      auto r = record_append_context_chunk_concat(
          exec, src, chunk, staging_.ctx_pos + staged_pos_off + off,
          /*positions_already_staged=*/true);
      if (!r.ok()) return r;
    }
    return Result<void>::Ok();
  };

  auto r = flush_segment(read_start, seg1, 0u);
  if (!r.ok()) return r;
  if (seg2 > 0u) {
    r = flush_segment(0u, seg2, seg1);
    if (!r.ok()) return r;
  }

  if (gpu_mode_) {
    r = ze_ctx_->submit_and_sync();
    if (!r.ok()) return r;
  }

  lazy_ = LazyTapSlotState{};
  ++total_lazy_flushes_;
  lazy_guard.commit();
  slot_guard.commit();
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::append_context_concat(const float* taps_concat,
                                                      uint32_t rows,
                                                      const uint32_t* positions) {
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Dflash2GpuDrafter not initialized");
  }
  if (rows == 0u) return Result<void>::Ok();
  if (!taps_concat) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "append_context_concat: null taps");
  }
  if (lazy_.pending_rows > 0u || lazy_.dropped_rows > 0u) {
    auto fr = flush_pending_taps();
    if (!fr.ok()) return fr;
  }
  SlotStateGuard<SlotState> state_guard(slots_[active_slot_]);
  const xe::XeExecContext exec = make_exec(/*auto_barrier=*/true);

  // If explicit host positions span multiple chunks, submit per chunk so staging_.ctx_pos is
  // never overwritten before GPU reads it; otherwise record all chunks in ONE CL submission.
  if (gpu_mode_ && positions != nullptr &&
      (rows > max_context_chunk_ && (cfg_.sliding_window == 0u || cfg_.sliding_window > max_context_chunk_))) {
    const uint32_t keep_start =
        (cfg_.sliding_window > 0u && rows > cfg_.sliding_window) ? (rows - cfg_.sliding_window) : 0u;
    if (keep_start > 0u) {
      SlotState& slot = slots_[active_slot_];
      slot.ring_next = (slot.ring_next + (keep_start % ring_capacity_)) % ring_capacity_;
      slot.ring_rows = 0u;
      uint32_t max_skip = positions[0];
      for (uint32_t i = 1u; i < keep_start; ++i) {
        if (positions[i] > max_skip) max_skip = positions[i];
      }
      if (max_skip + 1u > slot.context_len) slot.context_len = max_skip + 1u;
    }
    const uint32_t taps_dim = 5u * cfg_.hidden_size;
    for (uint32_t off = keep_start; off < rows; off += max_context_chunk_) {
      const uint32_t chunk = std::min<uint32_t>(rows - off, max_context_chunk_);
      auto rr = ze_ctx_->reset_cmd_list();
      if (!rr.ok()) return rr;
      auto r = record_append_context_chunk_concat(
          exec, taps_concat + static_cast<size_t>(off) * taps_dim, chunk, positions + off);
      if (!r.ok()) return r;
      r = ze_ctx_->submit_and_sync();
      if (!r.ok()) return r;
    }
    state_guard.commit();
    return Result<void>::Ok();
  }

  if (gpu_mode_) {
    auto rr = ze_ctx_->reset_cmd_list();
    if (!rr.ok()) return rr;
  }
  auto r = record_append_context_concat(exec, taps_concat, rows, positions);
  if (!r.ok()) return r;
  if (gpu_mode_) {
    r = ze_ctx_->submit_and_sync();
    if (!r.ok()) return r;
  }
  state_guard.commit();
  return Result<void>::Ok();
}

Result<void> Dflash2GpuDrafter::append_context_taps(const float* const taps[kDflash2MaxTaps],
                                                    uint32_t rows,
                                                    const uint32_t* positions) {
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Dflash2GpuDrafter not initialized");
  }
  if (rows == 0u) return Result<void>::Ok();
  if (!taps) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "append_context_taps: null taps array");
  }
  for (uint32_t s = 0u; s < kDflash2MaxTaps; ++s) {
    if (taps[s] == nullptr) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "append_context_taps: null tap slot");
    }
  }
  if (lazy_.pending_rows > 0u || lazy_.dropped_rows > 0u) {
    auto fr = flush_pending_taps();
    if (!fr.ok()) return fr;
  }
  SlotStateGuard<SlotState> state_guard(slots_[active_slot_]);
  const xe::XeExecContext exec = make_exec(/*auto_barrier=*/true);

  if (gpu_mode_ && positions != nullptr &&
      (rows > max_context_chunk_ && (cfg_.sliding_window == 0u || cfg_.sliding_window > max_context_chunk_))) {
    const uint32_t keep_start =
        (cfg_.sliding_window > 0u && rows > cfg_.sliding_window) ? (rows - cfg_.sliding_window) : 0u;
    if (keep_start > 0u) {
      SlotState& slot = slots_[active_slot_];
      slot.ring_next = (slot.ring_next + (keep_start % ring_capacity_)) % ring_capacity_;
      slot.ring_rows = 0u;
      uint32_t max_skip = positions[0];
      for (uint32_t i = 1u; i < keep_start; ++i) {
        if (positions[i] > max_skip) max_skip = positions[i];
      }
      if (max_skip + 1u > slot.context_len) slot.context_len = max_skip + 1u;
    }
    const uint32_t H = cfg_.hidden_size;
    for (uint32_t off = keep_start; off < rows; off += max_context_chunk_) {
      const uint32_t chunk = std::min<uint32_t>(rows - off, max_context_chunk_);
      const float* chunk_taps[kDflash2MaxTaps];
      for (uint32_t s = 0u; s < kDflash2MaxTaps; ++s) {
        chunk_taps[s] = taps[s] + static_cast<size_t>(off) * H;
      }
      auto rr = ze_ctx_->reset_cmd_list();
      if (!rr.ok()) return rr;
      auto r = xe::dflash2::concat_taps_f32(exec, chunk_taps, scratch_.taps_concat, chunk, H);
      if (!r.ok()) return r;
      r = record_append_context_chunk_concat(exec, scratch_.taps_concat, chunk, positions + off);
      if (!r.ok()) return r;
      r = ze_ctx_->submit_and_sync();
      if (!r.ok()) return r;
    }
    state_guard.commit();
    return Result<void>::Ok();
  }

  if (gpu_mode_) {
    auto rr = ze_ctx_->reset_cmd_list();
    if (!rr.ok()) return rr;
  }
  auto r = record_append_context_taps(exec, taps, rows, positions);
  if (!r.ok()) return r;
  if (gpu_mode_) {
    r = ze_ctx_->submit_and_sync();
    if (!r.ok()) return r;
  }
  state_guard.commit();
  return Result<void>::Ok();
}

// ============================================================================
// Block Proposal (DFlash2DraftProvider v2 — single coalesced CL submission,
// 0 steady-state allocations, RAII SlotStateGuard rollback on failure)
// ============================================================================

uint32_t Dflash2GpuDrafter::propose_block(const float* h_backbone,
                                          uint32_t cur_tok,
                                          uint32_t k,
                                          uint32_t* out_drafts) {
  (void)h_backbone;
  (void)cur_tok;
  (void)k;
  (void)out_drafts;
  // Legacy v1 seam lacks the 5 target taps and anchor position; callers use propose_block_v2.
  return 0u;
}

uint32_t Dflash2GpuDrafter::propose_block_v2(const Dflash2BlockRequest& req,
                                             Dflash2BlockResult& out) {
  out = Dflash2BlockResult{};
  if (!ready_ || req.max_drafts == 0u || req.anchor_token >= cfg_.vocab_size) return 0u;

  const uint32_t B = cfg_.block_size;
  if (B < 2u || B > 8u) return 0u;
  const uint32_t K_prop = B - 1u;
  const uint32_t want = dflash2_clamp_drafts(req.max_drafts, K_prop);
  if (want == 0u) return 0u;

  if (req.tap_rows > 0u) {
    if (req.tap_count != kDflash2MaxTaps) return 0u;
    for (uint32_t s = 0u; s < kDflash2MaxTaps; ++s) {
      if (req.taps[s] == nullptr) return 0u;
    }
  }

  // Ensure any lazily buffered <think> taps are materialized into the KV ring before drafting.
  if (lazy_.pending_rows > 0u || lazy_.dropped_rows > 0u) {
    if (!flush_pending_taps().ok()) return 0u;
  }

  // RAII guard ensures failed mid-call dispatches/syncs never leave slot cursors half-mutated.
  SlotStateGuard<SlotState> state_guard(slots_[active_slot_]);

  // Opt-in stage profiling (ARCJET_DFLASH2_PROFILE=1). Splits the normally-single command list
  // into synced phases; zero effect when the env var is unset.
  const bool df_profile = gpu_mode_ && std::getenv("ARCJET_DFLASH2_PROFILE") != nullptr;
  auto df_t0 = std::chrono::steady_clock::now();
  double df_prof_ms[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  auto df_lap = [&](int idx) {
    if (!df_profile) return;
    (void)ze_ctx_->submit_and_sync();
    (void)ze_ctx_->reset_cmd_list();
    const auto t1 = std::chrono::steady_clock::now();
    df_prof_ms[idx] = std::chrono::duration<double, std::milli>(t1 - df_t0).count();
    df_t0 = t1;
  };

  const uint32_t H = cfg_.hidden_size;
  const uint32_t top_k = std::min<uint32_t>(cfg_.selector_top_k, cfg_.vocab_size);
  const xe::XeExecContext exec = make_exec(/*auto_barrier=*/true);

  // For multi-chunk explicit-position prefill taps (rare), flush those chunks first so
  // staging_.ctx_pos is not overwritten mid-CL; steady-state decode/verify (tap_rows <= chunk)
  // records EVERYTHING onto ONE single Level Zero command list with ONE submit_and_sync().
  const bool needs_pre_flush =
      (gpu_mode_ && req.tap_rows > max_context_chunk_ && req.tap_positions != nullptr);
  if (needs_pre_flush) {
    if (!append_context_taps(req.taps, req.tap_rows, req.tap_positions).ok()) return 0u;
  }

  if (gpu_mode_) {
    if (!ze_ctx_->reset_cmd_list().ok()) return 0u;
  }

  if (req.tap_rows > 0u && !needs_pre_flush) {
    if (!record_append_context_taps(exec, req.taps, req.tap_rows, req.tap_positions).ok()) {
      return 0u;
    }
  }

  const SlotState& slot = slots_[active_slot_];
  const SlotKvViews& kv = slot_kv_[active_slot_];
  const uint32_t ring_start =
      (slot.ring_next + ring_capacity_ - (slot.ring_rows % ring_capacity_)) % ring_capacity_;

  uint32_t block_tokens[8] = {};
  block_tokens[0] = req.anchor_token;
  for (uint32_t p = 1u; p < B; ++p) {
    block_tokens[p] = cfg_.mask_token_id;
  }

  // 1. Gather initial block embeddings [anchor_token, MASK x (B-1)] asynchronously on cmd_list.
  if (target_hooks_.embed_fn != nullptr) {
    if (!target_hooks_.embed_fn(exec, block_tokens, B, scratch_.hidden, target_hooks_.user).ok()) {
      return 0u;
    }
  } else if (target_hooks_.target_embed_f32_dev != nullptr) {
    if (!xe::dflash2::gather_block_embed_f32(exec, target_hooks_.target_embed_f32_dev,
                                             scratch_.hidden, req.anchor_token, cfg_.mask_token_id,
                                             B, H)
             .ok()) {
      return 0u;
    }
  } else {
    return 0u;
  }

  df_lap(0);  // embed gather

  // 2. Run all 5 DFlash2 layers (attention + dynamic conv + non-causal block GQA + MLP + dynamic conv).
  for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
    const auto& lv = layers_[l];

    // ---- Attention sublayer ----
    if (!xe::dflash2::rmsnorm_f32(exec, scratch_.hidden, lv.input_layernorm, scratch_.x_norm, B, H,
                                  cfg_.rms_norm_eps)
             .ok()) {
      return 0u;
    }
    if (!xe::dflash2::gemm_f32(exec, lv.attention_conv_proj, scratch_.x_norm, scratch_.deltas, B,
                               scratch_.a_f16, scratch_.splitk_partial, scratch_.max_splitk_floats)
             .ok()) {
      return 0u;
    }
    if (!xe::dflash2::grouped_conv_f32(exec, scratch_.x_norm, lv.attention_conv_base,
                                       scratch_.deltas, nullptr, scratch_.prepared, B, H,
                                       cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/0u)
             .ok()) {
      return 0u;
    }

    // Prepare A_f16 once for `prepared` across Q, K, V projections when quantized.
    const bool qkv_quant = (lv.q_proj.dtype != ArcjetDType::FP32 &&
                            lv.k_proj.dtype == lv.q_proj.dtype &&
                            lv.v_proj.dtype == lv.q_proj.dtype &&
                            lv.k_proj.group_size == lv.q_proj.group_size &&
                            lv.v_proj.group_size == lv.q_proj.group_size);
    if (qkv_quant) {
      const uint32_t k_pad = xe::dflash2::gemm_k_pad(lv.q_proj.dtype, H, lv.q_proj.group_size);
      if (!xe::dflash2::prep_a_f32_to_f16(exec, scratch_.prepared, scratch_.a_f16, B, H, k_pad).ok()) {
        return 0u;
      }
      if (!xe::dflash2::gemm_f16_in(exec, lv.q_proj, scratch_.prepared, scratch_.a_f16, k_pad,
                                    scratch_.q, B, scratch_.splitk_partial,
                                    scratch_.max_splitk_floats)
               .ok() ||
          !xe::dflash2::gemm_f16_in(exec, lv.k_proj, scratch_.prepared, scratch_.a_f16, k_pad,
                                    scratch_.k_blk, B, scratch_.splitk_partial,
                                    scratch_.max_splitk_floats)
               .ok() ||
          !xe::dflash2::gemm_f16_in(exec, lv.v_proj, scratch_.prepared, scratch_.a_f16, k_pad,
                                    scratch_.v_blk, B, scratch_.splitk_partial,
                                    scratch_.max_splitk_floats)
               .ok()) {
        return 0u;
      }
    } else {
      if (!xe::dflash2::gemm_f32(exec, lv.q_proj, scratch_.prepared, scratch_.q, B, scratch_.a_f16,
                                 scratch_.splitk_partial, scratch_.max_splitk_floats)
               .ok() ||
          !xe::dflash2::gemm_f32(exec, lv.k_proj, scratch_.prepared, scratch_.k_blk, B,
                                 scratch_.a_f16, scratch_.splitk_partial,
                                 scratch_.max_splitk_floats)
               .ok() ||
          !xe::dflash2::gemm_f32(exec, lv.v_proj, scratch_.prepared, scratch_.v_blk, B,
                                 scratch_.a_f16, scratch_.splitk_partial,
                                 scratch_.max_splitk_floats)
               .ok()) {
        return 0u;
      }
    }

    if (!xe::dflash2::qk_norm_rope_neox_f32(exec, scratch_.q, lv.q_norm, scratch_.inv_freq, nullptr,
                                            scratch_.q_rope, B, cfg_.num_attention_heads,
                                            cfg_.head_dim, req.anchor_position, cfg_.rms_norm_eps)
             .ok() ||
        !xe::dflash2::qk_norm_rope_neox_f32(exec, scratch_.k_blk, lv.k_norm, scratch_.inv_freq,
                                            nullptr, scratch_.k_blk_rope, B,
                                            cfg_.num_key_value_heads, cfg_.head_dim,
                                            req.anchor_position, cfg_.rms_norm_eps)
             .ok()) {
      return 0u;
    }

    if (!xe::dflash2::block_gqa_f32(exec, scratch_.q_rope, kv.k_ring[l], kv.v_ring[l], kv.ring_pos,
                                    scratch_.k_blk_rope, scratch_.v_blk, scratch_.attn_out, B,
                                    cfg_.num_attention_heads, cfg_.num_key_value_heads,
                                    cfg_.head_dim, req.anchor_position, cfg_.sliding_window,
                                    ring_start, slot.ring_rows, ring_capacity_)
             .ok()) {
      return 0u;
    }

    if (!xe::dflash2::gemm_f32(exec, lv.o_proj, scratch_.attn_out, scratch_.tmp, B, scratch_.a_f16,
                               scratch_.splitk_partial, scratch_.max_splitk_floats)
             .ok()) {
      return 0u;
    }
    // Fused finish conv + residual add (`hidden += conv_finish(tmp)`).
    if (!xe::dflash2::grouped_conv_f32(exec, scratch_.tmp, lv.attention_conv_base, scratch_.deltas,
                                       scratch_.hidden, scratch_.hidden, B, H,
                                       cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/1u)
             .ok()) {
      return 0u;
    }

    // ---- MLP sublayer ----
    if (!xe::dflash2::rmsnorm_f32(exec, scratch_.hidden, lv.post_attention_layernorm,
                                  scratch_.x_norm, B, H, cfg_.rms_norm_eps)
             .ok()) {
      return 0u;
    }
    if (!xe::dflash2::gemm_f32(exec, lv.mlp_conv_proj, scratch_.x_norm, scratch_.deltas, B,
                               scratch_.a_f16, scratch_.splitk_partial, scratch_.max_splitk_floats)
             .ok()) {
      return 0u;
    }
    if (!xe::dflash2::grouped_conv_f32(exec, scratch_.x_norm, lv.mlp_conv_base, scratch_.deltas,
                                       nullptr, scratch_.prepared, B, H, cfg_.conv_kernel_size,
                                       cfg_.conv_group_size, /*side=*/0u)
             .ok()) {
      return 0u;
    }
    if (!xe::dflash2::gemm_swiglu_f32(exec, lv.gate_proj, lv.up_proj, scratch_.prepared,
                                      scratch_.a_f16, /*a_f16_ready=*/false, 0u, scratch_.gate,
                                      scratch_.up, scratch_.splitk_partial,
                                      scratch_.max_splitk_floats, scratch_.mlp_mid, B)
             .ok()) {
      return 0u;
    }
    if (!xe::dflash2::gemm_f32(exec, lv.down_proj, scratch_.mlp_mid, scratch_.tmp, B,
                               scratch_.a_f16, scratch_.splitk_partial, scratch_.max_splitk_floats)
             .ok()) {
      return 0u;
    }
    // Fused finish conv + residual add (`hidden += conv_finish(tmp)`).
    if (!xe::dflash2::grouped_conv_f32(exec, scratch_.tmp, lv.mlp_conv_base, scratch_.deltas,
                                       scratch_.hidden, scratch_.hidden, B, H,
                                       cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/1u)
             .ok()) {
      return 0u;
    }
  }

  df_lap(1);  // 5 DFlash2 layers

  // 3. Final RMSNorm on proposal rows 1..B-1 + selector hidden_projection.
  if (!xe::dflash2::rmsnorm_f32(exec, scratch_.hidden + H, final_norm_, scratch_.final_norm, K_prop,
                                H, cfg_.rms_norm_eps)
           .ok()) {
    return 0u;
  }
  if (!xe::dflash2::gemm_f32(exec, selector_proj_, scratch_.final_norm, scratch_.hidden_proj,
                             K_prop, scratch_.a_f16, scratch_.splitk_partial,
                             scratch_.max_splitk_floats)
           .ok()) {
    return 0u;
  }

  df_lap(2);  // final norm + selector projection

  // 4. Target LM Head scoring (external callback or QuantMatrixView) + top-k extraction.
  uint32_t scorer_vocab = 0u;
  const uint32_t* vocab_id_map = nullptr;
  if (target_hooks_.lm_head_fn != nullptr) {
    if (!target_hooks_.lm_head_fn(exec, scratch_.final_norm, K_prop, scratch_.logits, &scorer_vocab,
                                  &vocab_id_map, target_hooks_.user)
             .ok()) {
      return 0u;
    }
  } else if (target_hooks_.target_lm_head_view.data != nullptr) {
    scorer_vocab = target_hooks_.target_lm_head_view.rows;
    vocab_id_map = target_hooks_.vocab_id_map_dev;
    if (scorer_vocab > max_scorer_vocab_) return 0u;
    if (!xe::dflash2::gemm_f32(exec, target_hooks_.target_lm_head_view, scratch_.final_norm,
                               scratch_.logits, K_prop, scratch_.a_f16, scratch_.splitk_partial,
                               scratch_.max_splitk_floats)
             .ok()) {
      return 0u;
    }
  } else {
    return 0u;
  }
  if (scorer_vocab == 0u || scorer_vocab > max_scorer_vocab_) return 0u;

  const uint32_t eff_top_k = std::min<uint32_t>(top_k, scorer_vocab);
  if (!xe::dflash2::topk_candidates_f32(exec, scratch_.logits, vocab_id_map, scratch_.topk_part_ids,
                                        scratch_.topk_part_vals, scratch_.cand_ids,
                                        scratch_.cand_logits, K_prop, scorer_vocab, eff_top_k)
           .ok()) {
    return 0u;
  }

  df_lap(3);  // lm_head + top-k

  // 5. Rank-256 codebook selector walk on GPU (greedy or unbiased categorical sampling).
  const bool compute_probs = !req.greedy;
  const uint32_t base_seed = (req.sample_seed != 0u) ? req.sample_seed : sample_seed_;
  const uint32_t step_seed = base_seed ^ (req.anchor_position * 0x9E3779B9u);
  if (!xe::dflash2::selector_walk_f32(
           exec, scratch_.hidden_proj, scratch_.cand_ids, scratch_.cand_logits, pred_codebook_,
           succ_codebook_, scratch_.out_tokens, scratch_.out_probs, req.anchor_token, K_prop,
           eff_top_k, cfg_.vocab_size, cfg_.selector_rank, codebook_dtype_, compute_probs,
           req.temperature, step_seed)
           .ok()) {
    return 0u;
  }

  df_lap(4);  // selector walk

  // 6. Append async D2H copies into USM_Host staging on the SAME command list -> ONE fence sync!
  const size_t tok_bytes = static_cast<size_t>(K_prop) * sizeof(uint32_t);
  if (!xe::dflash2::append_copy(exec, staging_.out_tokens, scratch_.out_tokens, tok_bytes).ok()) {
    return 0u;
  }
  if (compute_probs) {
    const size_t c_bytes = static_cast<size_t>(K_prop) * eff_top_k * sizeof(uint32_t);
    const size_t p_bytes = static_cast<size_t>(K_prop) * eff_top_k * sizeof(float);
    xe::XeExecContext tail_exec = exec;
    tail_exec.auto_barrier = false;
    if (!xe::dflash2::append_copy(tail_exec, staging_.cand_ids, scratch_.cand_ids, c_bytes).ok() ||
        !xe::dflash2::append_copy(tail_exec, staging_.out_probs, scratch_.out_probs, p_bytes).ok()) {
      return 0u;
    }
  } else {
    // v1.9 T03: Piggyback tiny (<= 448 B each) async D2H copies of top-k candidate IDs and
    // post-head logits onto the exact same command list (zero extra GPU pass/sync) to compute the
    // exact top-K relative softmax confidence of the actual chosen token `out.tokens[i]`.
    const size_t c_bytes = static_cast<size_t>(K_prop) * eff_top_k * sizeof(uint32_t);
    const size_t cl_bytes = static_cast<size_t>(K_prop) * eff_top_k * sizeof(float);
    xe::XeExecContext tail_exec = exec;
    tail_exec.auto_barrier = false;
    if (!xe::dflash2::append_copy(tail_exec, staging_.cand_ids, scratch_.cand_ids, c_bytes).ok() ||
        !xe::dflash2::append_copy(tail_exec, staging_.cand_logits, scratch_.cand_logits, cl_bytes)
             .ok()) {
      return 0u;
    }
  }

  if (gpu_mode_) {
    if (!ze_ctx_->submit_and_sync().ok()) return 0u;
  }
  if (df_profile) {
    const auto t1 = std::chrono::steady_clock::now();
    df_prof_ms[5] = std::chrono::duration<double, std::milli>(t1 - df_t0).count();
    double total = 0.0;
    for (double v : df_prof_ms) total += v;
    std::fprintf(stderr,
                 "[DFLASH2-PROFILE] embed=%.2f layers=%.2f norm=%.2f score=%.2f walk=%.2f "
                 "copy=%.2f total=%.2f ms\n",
                 df_prof_ms[0], df_prof_ms[1], df_prof_ms[2], df_prof_ms[3], df_prof_ms[4],
                 df_prof_ms[5], total);
  }
  // GPU work succeeded: commit slot cursor mutations.
  state_guard.commit();

  for (uint32_t i = 0u; i < want; ++i) {
    if (staging_.out_tokens[i] >= cfg_.vocab_size) {
      out = Dflash2BlockResult{};
      return 0u;
    }
    out.tokens[i] = staging_.out_tokens[i];
  }
  out.count = want;

  if (compute_probs) {
    // v3.0 P0 TV == 0.0 fix: export the pre-sample distribution maximum `max_c probs[i][c]`
    // into `out.top1_probs[i]` (NEVER `q_i(out.tokens[i])` of the realized sampled token,
    // which leaks up to TV = 0.1343 under pre-verify confidence truncation with a bonus row!).
    out.candidate_count = eff_top_k;
    for (uint32_t i = 0u; i < want; ++i) {
      float max_p = 0.0f;
      for (uint32_t c = 0u; c < eff_top_k; ++c) {
        const uint32_t cid = staging_.cand_ids[i * eff_top_k + c];
        const float p = staging_.out_probs[i * eff_top_k + c];
        out.candidates[i][c] = cid;
        out.probs[i][c] = p;
        if (std::isfinite(p) && p > max_p) {
          max_p = p;
        }
      }
      out.top1_probs[i] = std::clamp(max_p, 0.0f, 1.0f);
    }
    out.has_top1_probs = true;
  } else {
    // Deterministic greedy mode: candidate_count == 0 per dflash2_seam.h contract,
    // while probs[i][0] = 1.0f records the degenerate mass for any downstream reader,
    // and top1_probs[i] exports the post-head top-K relative softmax probability of the actual
    // drafted token `out.tokens[i]` (matching `staging_.cand_ids[i, c] == out.tokens[i]`).
    for (uint32_t i = 0u; i < want; ++i) {
      out.candidates[i][0] = out.tokens[i];
      out.probs[i][0] = 1.0f;
      const uint32_t* row_ids = staging_.cand_ids + static_cast<size_t>(i) * eff_top_k;
      const float* row_logits = staging_.cand_logits + static_cast<size_t>(i) * eff_top_k;
      float max_l = -std::numeric_limits<float>::infinity();
      float chosen_l = -std::numeric_limits<float>::infinity();
      bool found_chosen = false;
      for (uint32_t c = 0u; c < eff_top_k; ++c) {
        if (std::isfinite(row_logits[c]) && row_logits[c] > max_l) {
          max_l = row_logits[c];
        }
        if (!found_chosen && row_ids[c] == out.tokens[i]) {
          chosen_l = row_logits[c];
          found_chosen = true;
        }
      }
      if (std::isfinite(max_l)) {
        double denom = 0.0;
        for (uint32_t c = 0u; c < eff_top_k; ++c) {
          if (std::isfinite(row_logits[c])) {
            denom += std::exp(static_cast<double>(row_logits[c] - max_l));
          }
        }
        const double num =
            (found_chosen && std::isfinite(chosen_l))
                ? std::exp(static_cast<double>(chosen_l - max_l))
                : 1.0;
        const double p_chosen = (denom > 0.0) ? (num / denom) : 0.0;
        out.top1_probs[i] = static_cast<float>(std::clamp(p_chosen, 0.0, 1.0));
      } else {
        out.top1_probs[i] = 0.0f;
      }
    }
    out.has_top1_probs = true;
  }
  return want;
}

}  // namespace arcjet::models::qwen4
