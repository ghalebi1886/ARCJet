#include "xe_screened_lm_head.h"
#include "xe_launch_util.h"
#include "ze_arena.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace arcjet::xe::gemv {

namespace {

#ifdef ARCJET_ENABLE_GPU
constexpr const char* kScreenedModuleName = "xe_screened_lm_head";
#endif

bool iequals_ascii(const char* a, const char* b) noexcept {
  while (*a != '\0' && *b != '\0') {
    if (std::tolower(static_cast<unsigned char>(*a)) !=
        std::tolower(static_cast<unsigned char>(*b))) {
      return false;
    }
    ++a;
    ++b;
  }
  return *a == '\0' && *b == '\0';
}

bool parse_bool_env(const char* name, bool default_val, std::atomic<bool>& warned) noexcept {
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') return default_val;
  if (iequals_ascii(v, "1") || iequals_ascii(v, "true") || iequals_ascii(v, "on")) return true;
  if (iequals_ascii(v, "0") || iequals_ascii(v, "false") || iequals_ascii(v, "off")) return false;
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized %s='%s' "
                 "(expected 1/true/on or 0/false/off); defaulting to %s\n",
                 name, v, default_val ? "enabled" : "disabled");
  }
  return default_val;
}

inline float fp16_bits_to_f32(uint16_t h) noexcept {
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

inline uint16_t f32_to_fp16_bits(float f) noexcept {
  uint32_t x = 0u;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp_raw = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp_raw == 255u) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  const int32_t exp = static_cast<int32_t>(exp_raw) - 127 + 15;
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp finite overflow to max FP16
  }
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t full_m = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    const uint32_t round_bit = 1u << (shift - 1u);
    const uint32_t sub = (full_m + round_bit) >> shift;
    return static_cast<uint16_t>(sign | (sub & 0x03FFu));
  }
  const uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
  if (rounded & 0x00800000u) {
    const int32_t e2 = exp + 1;
    if (e2 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e2) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((rounded >> 13) & 0x03FFu));
}

inline bool checked_align(uint64_t& cur, uint64_t bytes, uint64_t align) noexcept {
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  if (bytes > kMax - (align - 1ULL)) return false;
  const uint64_t aligned = (bytes + (align - 1ULL)) & ~(align - 1ULL);
  if (aligned > kMax - cur) return false;
  cur += aligned;
  return true;
}

inline bool checked_align64(uint64_t& cur, uint64_t bytes) noexcept {
  return checked_align(cur, bytes, 64ULL);
}

inline bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) return false;
  out = a * b;
  return true;
}

/// Restrict `W8_XE` / `Q8_0_XE` group sizes strictly to `{32u, 128u}` (`0u` maps to `32u`).
inline bool validate_gs(uint16_t group_size, uint32_t& gs_out, uint32_t& gs_shift_out) noexcept {
  const uint32_t gs = (group_size == 0u) ? 32u : static_cast<uint32_t>(group_size);
  if (gs == 32u) {
    gs_out = 32u;
    gs_shift_out = 0u;
    return true;
  }
  if (gs == 128u) {
    gs_out = 128u;
    gs_shift_out = 2u;
    return true;
  }
  return false;
}

/// Effective `W8_XE` / `Q8_0_XE` group size: `Q8_0_XE` is always `g32` per ADR-0002.
inline bool effective_w8_gs(const QuantMatrixView& w8,
                            uint32_t& gs_out,
                            uint32_t& gs_shift_out) noexcept {
  if (w8.dtype == ArcjetDType::Q8_0_XE) {
    gs_out = 32u;
    gs_shift_out = 0u;
    return true;
  }
  if (w8.dtype != ArcjetDType::W8_XE) return false;
  return validate_gs(w8.group_size, gs_out, gs_shift_out);
}

struct Hi6DeviceLayout {
  uint64_t off_hi6_p1 = 0ULL;
  uint64_t bytes_hi6_p1 = 0ULL;
  uint64_t off_p2_scales = 0ULL;
  uint64_t bytes_p2_scales = 0ULL;
  uint64_t off_chunk_bound = 0ULL;
  uint64_t bytes_chunk_bound = 0ULL;
  uint64_t total_bytes = 0ULL;
};

bool compute_hi6_device_layout(const Hi6PackedHost& packed, Hi6DeviceLayout& lay) noexcept {
  uint32_t gs = 0u, gs_shift = 0u;
  if (packed.rows == 0u || packed.cols == 0u || !validate_gs(packed.group_size, gs, gs_shift)) {
    return false;
  }
  if (packed.hi6_p1.empty() || packed.p2_scales.empty() || packed.chunk_bound_f32.empty()) {
    return false;
  }
  if (!checked_mul(packed.hi6_p1.size(), sizeof(uint32_t), lay.bytes_hi6_p1) ||
      !checked_mul(packed.p2_scales.size(), sizeof(uint16_t), lay.bytes_p2_scales) ||
      !checked_mul(packed.chunk_bound_f32.size(), sizeof(float), lay.bytes_chunk_bound)) {
    return false;
  }
  uint64_t cur = 0ULL;
  lay.off_hi6_p1 = cur;
  if (!checked_align(cur, lay.bytes_hi6_p1, 256ULL)) return false;
  lay.off_p2_scales = cur;
  if (!checked_align(cur, lay.bytes_p2_scales, 256ULL)) return false;
  lay.off_chunk_bound = cur;
  if (!checked_align(cur, lay.bytes_chunk_bound, 256ULL)) return false;
  if (cur > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
  if (!runtime::validate_arena_request_bytes(cur).ok()) return false;
  lay.total_bytes = cur;
  return true;
}

struct Proxy3DeviceLayout {
  uint64_t off_q3_p1 = 0ULL;
  uint64_t bytes_q3_p1 = 0ULL;
  uint64_t off_p2_scale_zp = 0ULL;
  uint64_t bytes_p2_scale_zp = 0ULL;
  uint64_t total_bytes = 0ULL;
};

bool compute_proxy3_device_layout(const Proxy3PackedHost& packed,
                                  Proxy3DeviceLayout& lay) noexcept {
  if (packed.rows == 0u || packed.cols == 0u || packed.group_size != kProxy3GroupSize) {
    return false;
  }
  if (packed.q3_p1.empty() || packed.p2_scale_zp.empty()) return false;
  if (!checked_mul(packed.q3_p1.size(), sizeof(uint32_t), lay.bytes_q3_p1) ||
      !checked_mul(packed.p2_scale_zp.size(), sizeof(uint16_t), lay.bytes_p2_scale_zp)) {
    return false;
  }
  uint64_t cur = 0ULL;
  lay.off_q3_p1 = cur;
  if (!checked_align(cur, lay.bytes_q3_p1, 256ULL)) return false;
  lay.off_p2_scale_zp = cur;
  if (!checked_align(cur, lay.bytes_p2_scale_zp, 256ULL)) return false;
  if (cur > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
  if (!runtime::validate_arena_request_bytes(cur).ok()) return false;
  lay.total_bytes = cur;
  return true;
}

struct Hi6ScratchLayout {
  uint64_t off_x_sum = 0ULL;
  uint64_t off_x_norm = 0ULL;
  uint64_t off_z_lb = 0ULL;
  uint64_t off_z_ub = 0ULL;
  uint64_t off_part_val = 0ULL;
  uint64_t off_part_id = 0ULL;
  uint64_t off_cutoff = 0ULL;
  uint64_t off_surv_ids = 0ULL;
  uint64_t off_surv_cnt = 0ULL;
  uint64_t off_surv_ovf = 0ULL;
  uint64_t total_bytes = 0ULL;
};

bool compute_hi6_scratch_layout(uint32_t V,
                                uint32_t K,
                                uint32_t max_m,
                                uint32_t max_survivors,
                                Hi6ScratchLayout& lay) noexcept {
  if (V == 0u || K == 0u || max_m == 0u || max_m > kScreenedMaxM || max_survivors == 0u) {
    return false;
  }
  // Reserve kb32 padded up to g128 so both g32 and g128 fit without reallocation.
  const uint64_t k_pad128 = (static_cast<uint64_t>(K) + 127ULL) & ~127ULL;
  const uint64_t kb32 = k_pad128 >> 5;
  const uint64_t num_chunks = (static_cast<uint64_t>(K) + 255ULL) >> 8;

  uint64_t b_x_sum = 0ULL, b_x_norm = 0ULL, b_z = 0ULL, b_part = 0ULL, b_cut = 0ULL;
  uint64_t b_surv_ids = 0ULL, b_m_u32 = 0ULL;
  if (!checked_mul(max_m, kb32, b_x_sum) || !checked_mul(b_x_sum, sizeof(float), b_x_sum)) {
    return false;
  }
  if (!checked_mul(max_m, num_chunks, b_x_norm) || !checked_mul(b_x_norm, sizeof(float), b_x_norm)) {
    return false;
  }
  if (!checked_mul(max_m, V, b_z) || !checked_mul(b_z, sizeof(float), b_z)) {
    return false;
  }
  if (!checked_mul(max_m, static_cast<uint64_t>(kScreenedTopKGroups) * kScreenedMaxTopK, b_part) ||
      !checked_mul(b_part, sizeof(float), b_part)) {
    return false;
  }
  if (!checked_mul(max_m, sizeof(float), b_cut)) return false;
  if (!checked_mul(max_m, max_survivors, b_surv_ids) ||
      !checked_mul(b_surv_ids, sizeof(uint32_t), b_surv_ids)) {
    return false;
  }
  if (!checked_mul(max_m, sizeof(uint32_t), b_m_u32)) return false;

  uint64_t cur = 0ULL;
  lay.off_x_sum = cur;
  if (!checked_align64(cur, b_x_sum)) return false;
  lay.off_x_norm = cur;
  if (!checked_align64(cur, b_x_norm)) return false;
  lay.off_z_lb = cur;
  if (!checked_align64(cur, b_z)) return false;
  lay.off_z_ub = cur;
  if (!checked_align64(cur, b_z)) return false;
  lay.off_part_val = cur;
  if (!checked_align64(cur, b_part)) return false;
  lay.off_part_id = cur;
  if (!checked_align64(cur, b_part)) return false;
  lay.off_cutoff = cur;
  if (!checked_align64(cur, b_cut)) return false;
  lay.off_surv_ids = cur;
  if (!checked_align64(cur, b_surv_ids)) return false;
  lay.off_surv_cnt = cur;
  if (!checked_align64(cur, b_m_u32)) return false;
  lay.off_surv_ovf = cur;
  if (!checked_align64(cur, b_m_u32)) return false;
  if (cur > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
  if (!runtime::validate_arena_request_bytes(cur).ok()) return false;
  lay.total_bytes = cur;
  return true;
}

struct Proxy3ScratchLayout {
  uint64_t off_x_sum = 0ULL;
  uint64_t off_scores = 0ULL;
  uint64_t off_part_val = 0ULL;
  uint64_t off_part_id = 0ULL;
  uint64_t total_bytes = 0ULL;
};

bool compute_proxy3_scratch_layout(uint32_t V,
                                   uint32_t K,
                                   uint32_t max_m,
                                   Proxy3ScratchLayout& lay) noexcept {
  if (V == 0u || K == 0u || max_m == 0u || max_m > kScreenedMaxM) return false;
  const uint64_t num_kg128 = (static_cast<uint64_t>(K) + 127ULL) >> 7;
  uint64_t b_x_sum = 0ULL, b_scores = 0ULL, b_part = 0ULL;
  if (!checked_mul(max_m, num_kg128, b_x_sum) || !checked_mul(b_x_sum, sizeof(float), b_x_sum)) {
    return false;
  }
  if (!checked_mul(max_m, V, b_scores) || !checked_mul(b_scores, sizeof(float), b_scores)) {
    return false;
  }
  if (!checked_mul(max_m, static_cast<uint64_t>(kScreenedTopKGroups) * kScreenedMaxTopK, b_part) ||
      !checked_mul(b_part, sizeof(float), b_part)) {
    return false;
  }
  uint64_t cur = 0ULL;
  lay.off_x_sum = cur;
  if (!checked_align64(cur, b_x_sum)) return false;
  lay.off_scores = cur;
  if (!checked_align64(cur, b_scores)) return false;
  lay.off_part_val = cur;
  if (!checked_align64(cur, b_part)) return false;
  lay.off_part_id = cur;
  if (!checked_align64(cur, b_part)) return false;
  if (cur > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
  if (!runtime::validate_arena_request_bytes(cur).ok()) return false;
  lay.total_bytes = cur;
  return true;
}

}  // namespace

Result<void> screened_lm_head_init(const XeExecContext& exec) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "screened_lm_head_init: null module cache");
  }
  return exec.modules->load_module(kScreenedModuleName);
#endif
}

bool lm_head_hi6_enabled() noexcept {
  static std::atomic<bool> warned{false};
  // v1.6 Ticket 07 default ON: exact 6-bit upper-bound screen measured ~1.4% faster short-context
  // decode on Arc Pro 140T (DRIVER=xe) with 128/128 greedy parity and KLD unchanged.
  return parse_bool_env("ARCJET_LM_HEAD_HI6", true, warned);
}

bool lm_head_proxy3_enabled() noexcept {
  static std::atomic<bool> warned_p3{false};
  const char* v3 = std::getenv("ARCJET_LM_HEAD_PROXY3");
  if (v3 != nullptr && v3[0] != '\0') {
    return parse_bool_env("ARCJET_LM_HEAD_PROXY3", false, warned_p3);
  }
  static std::atomic<bool> warned_p{false};
  return parse_bool_env("ARCJET_LM_HEAD_PROXY", false, warned_p);
}

bool w4_draft_fast_enabled() noexcept {
  static std::atomic<bool> warned{false};
  return parse_bool_env("ARCJET_W4_DRAFT_FAST", false, warned);
}

bool pack_w8_to_hi6(const uint8_t* w8_xe_data,
                    uint32_t rows,
                    uint32_t cols,
                    uint16_t group_size,
                    Hi6PackedHost& out) {
  if (w8_xe_data == nullptr || rows == 0u || cols == 0u) return false;
  uint32_t gs = 0u;
  uint32_t gs_shift = 0u;
  if (!validate_gs(group_size, gs, gs_shift)) return false;

  const uint64_t nb_cnt = (static_cast<uint64_t>(rows) + 7ULL) >> 3;
  const uint64_t k_pad =
      (static_cast<uint64_t>(cols) + gs - 1ULL) & ~(static_cast<uint64_t>(gs) - 1ULL);
  const uint64_t kb32 = k_pad >> 5;
  const uint64_t num_kg = kb32 >> gs_shift;
  const uint64_t num_chunks = (static_cast<uint64_t>(cols) + kHi6BoundChunkCols - 1ULL) /
                              kHi6BoundChunkCols;

  uint64_t nb_kb = 0ULL, p1_src_bytes = 0ULL, hi6_words = 0ULL, p2_elems = 0ULL, cb_elems = 0ULL;
  if (kb32 == 0ULL || num_kg == 0ULL || num_chunks == 0ULL) return false;
  if (!checked_mul(nb_cnt, kb32, nb_kb) || !checked_mul(nb_kb, 256ULL, p1_src_bytes) ||
      !checked_mul(nb_kb, 48ULL, hi6_words)) {
    return false;
  }
  if (!checked_mul(nb_cnt, num_kg, p2_elems) || !checked_mul(p2_elems, 8ULL, p2_elems)) {
    return false;
  }
  if (!checked_mul(nb_cnt, num_chunks, cb_elems) || !checked_mul(cb_elems, 8ULL, cb_elems)) {
    return false;
  }
  constexpr uint64_t kMaxSize = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
  if (hi6_words > kMaxSize || p2_elems > kMaxSize || cb_elems > kMaxSize) return false;

  const auto* src_p1 = reinterpret_cast<const uint32_t*>(w8_xe_data);
  const auto* src_p2 = reinterpret_cast<const uint16_t*>(w8_xe_data + p1_src_bytes);

  out.rows = rows;
  out.cols = cols;
  out.group_size = static_cast<uint16_t>(gs);
  out.bound_chunk_cols = kHi6BoundChunkCols;
  out.num_bound_chunks = static_cast<uint32_t>(num_chunks);
  out.hi6_p1.assign(static_cast<size_t>(hi6_words), 0u);
  out.p2_scales.assign(src_p2, src_p2 + static_cast<size_t>(p2_elems));
  out.chunk_bound_f32.assign(static_cast<size_t>(cb_elems), 0.0f);

  std::vector<double> res_sq(static_cast<size_t>(rows) * static_cast<size_t>(num_chunks), 0.0);
  std::vector<double> w_sq(static_cast<size_t>(rows) * static_cast<size_t>(num_chunks), 0.0);

  for (uint64_t nb = 0ULL; nb < nb_cnt; ++nb) {
    for (uint64_t kb = 0ULL; kb < kb32; ++kb) {
      const uint64_t kg = kb >> gs_shift;
      const uint64_t src_blk = (nb * kb32 + kb) * 64ULL;
      const uint64_t dst_blk = (nb * kb32 + kb) * 48ULL;
      const uint64_t sc_blk = (nb * num_kg + kg) * 8ULL;

      for (uint32_t lane = 0u; lane < 8u; ++lane) {
        const uint32_t row = static_cast<uint32_t>(nb * 8ULL + lane);
        const double sc = static_cast<double>(fp16_bits_to_f32(out.p2_scales[sc_blk + lane]));
        uint32_t qh_words[2] = {0u, 0u};

        for (uint32_t u = 0u; u < 4u; ++u) {
          const uint32_t w8_a = src_p1[src_blk + (u * 2u + 0u) * 8ULL + lane];
          const uint32_t w8_b = src_p1[src_blk + (u * 2u + 1u) * 8ULL + lane];
          uint32_t ql_word = 0u;

          for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t raw_word = (j < 4u) ? w8_a : w8_b;
            const int8_t q = static_cast<int8_t>((raw_word >> ((j & 3u) * 8u)) & 0xFFu);
            const int q_hi = (q >= 0) ? (q / 4) : -((-q + 3) / 4);
            const uint32_t u_hi = static_cast<uint32_t>(q_hi + 32);
            const uint32_t u_lo = static_cast<uint32_t>(q - 4 * q_hi);

            ql_word |= ((u_hi & 0x0Fu) << (j * 4u));
            const uint32_t hi2 = (u_hi >> 4) & 0x03u;
            const uint32_t byte_idx = j >> 1;
            const uint32_t bit_in_byte = ((u & 1u) * 4u) + ((j & 1u) * 2u);
            qh_words[u >> 1] |= (hi2 << (byte_idx * 8u + bit_in_byte));

            const uint32_t k = static_cast<uint32_t>(kb * 32ULL + u * 8u + j);
            if (row < rows && k < cols) {
              const uint32_t c = k / kHi6BoundChunkCols;
              const size_t rc = static_cast<size_t>(row) * static_cast<size_t>(num_chunks) + c;
              const double r = sc * (static_cast<double>(u_lo) - 1.5);
              const double wv = sc * static_cast<double>(q);
              res_sq[rc] += r * r;
              w_sq[rc] += wv * wv;
            }
          }
          out.hi6_p1[dst_blk + u * 8ULL + lane] = ql_word;
        }
        out.hi6_p1[dst_blk + 4ULL * 8ULL + lane] = qh_words[0];
        out.hi6_p1[dst_blk + 5ULL * 8ULL + lane] = qh_words[1];
      }
    }
  }

  for (uint64_t nb = 0ULL; nb < nb_cnt; ++nb) {
    for (uint64_t c = 0ULL; c < num_chunks; ++c) {
      const uint64_t dst_blk = (nb * num_chunks + c) * 8ULL;
      for (uint32_t lane = 0u; lane < 8u; ++lane) {
        const uint32_t row = static_cast<uint32_t>(nb * 8ULL + lane);
        if (row < rows) {
          const size_t rc = static_cast<size_t>(row) * static_cast<size_t>(num_chunks) + c;
          const double b = (std::sqrt(res_sq[rc]) + 2.5e-4 * std::sqrt(w_sq[rc])) * (1.0 + 1e-4);
          // Round strictly UP to nextafter float so FP32 storage never underestimates!
          const float bf = static_cast<float>(b);
          out.chunk_bound_f32[dst_blk + lane] =
              (static_cast<double>(bf) < b) ? std::nextafter(bf, std::numeric_limits<float>::infinity())
                                            : bf;
        }
      }
    }
  }
  return true;
}

size_t hi6_packed_device_bytes(const Hi6PackedHost& packed) noexcept {
  Hi6DeviceLayout lay{};
  if (!compute_hi6_device_layout(packed, lay)) return 0u;
  return static_cast<size_t>(lay.total_bytes);
}

Result<void> upload_hi6_to_device(runtime::ZeArenaAllocator* alloc,
                                  const Hi6PackedHost& packed,
                                  const QuantMatrixView& w8_full,
                                  Hi6DeviceBuffer& out) {
  out = Hi6DeviceBuffer{};
  Hi6DeviceLayout lay{};
  if (!compute_hi6_device_layout(packed, lay)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "upload_hi6_to_device: invalid or oversized Hi6PackedHost");
  }
  uint32_t w8_gs = 0u, w8_gs_shift = 0u;
  if (!effective_w8_gs(w8_full, w8_gs, w8_gs_shift) || w8_full.rows != packed.rows ||
      w8_full.cols != packed.cols || w8_gs != packed.group_size) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "upload_hi6_to_device: w8_full shape/group_size mismatch");
  }
  if (alloc == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "upload_hi6_to_device: null ZeArenaAllocator");
  }
  auto ares = alloc->alloc_device_arena(lay.total_bytes, /*zero_fill=*/false);
  if (!ares.ok()) return Result<void>::Err(ares.error(), ares.message());
  void* arena = ares.value();
  auto* base = static_cast<uint8_t*>(arena);

  auto cleanup = [&]() noexcept { alloc->free_device_arena(arena); };
  auto r = alloc->upload_to_device(base + lay.off_hi6_p1, packed.hi6_p1.data(),
                                   static_cast<size_t>(lay.bytes_hi6_p1));
  if (!r.ok()) {
    cleanup();
    return r;
  }
  r = alloc->upload_to_device(base + lay.off_p2_scales, packed.p2_scales.data(),
                              static_cast<size_t>(lay.bytes_p2_scales));
  if (!r.ok()) {
    cleanup();
    return r;
  }
  r = alloc->upload_to_device(base + lay.off_chunk_bound, packed.chunk_bound_f32.data(),
                              static_cast<size_t>(lay.bytes_chunk_bound));
  if (!r.ok()) {
    cleanup();
    return r;
  }
  alloc->record_arena_upload_complete(arena);

  out.arena_buf = arena;
  out.arena_bytes = static_cast<size_t>(lay.total_bytes);
  out.view.hi6_p1_dev = reinterpret_cast<const uint32_t*>(base + lay.off_hi6_p1);
  out.view.p2_scales_dev = reinterpret_cast<const uint16_t*>(base + lay.off_p2_scales);
  out.view.chunk_bound_f32_dev = reinterpret_cast<const float*>(base + lay.off_chunk_bound);
  out.view.w8_full = w8_full;
  out.view.rows = packed.rows;
  out.view.cols = packed.cols;
  out.view.group_size = packed.group_size;
  out.view.bound_chunk_cols = packed.bound_chunk_cols;
  return Result<void>::Ok();
}

void free_hi6_device_buffer(runtime::ZeArenaAllocator* alloc, Hi6DeviceBuffer& buf) noexcept {
  if (alloc != nullptr && buf.arena_buf != nullptr) {
    alloc->free_device_arena(buf.arena_buf);
  }
  buf = Hi6DeviceBuffer{};
}

size_t hi6_screen_scratch_bytes(uint32_t V,
                                uint32_t K,
                                uint32_t max_m,
                                uint32_t max_survivors) noexcept {
  Hi6ScratchLayout lay{};
  if (!compute_hi6_scratch_layout(V, K, max_m, max_survivors, lay)) return 0u;
  return static_cast<size_t>(lay.total_bytes);
}

Result<void> alloc_hi6_screen_scratch(runtime::ZeArenaAllocator* alloc,
                                      uint32_t V,
                                      uint32_t K,
                                      uint32_t max_m,
                                      uint32_t max_survivors,
                                      Hi6ScreenScratch& scratch) {
  scratch = Hi6ScreenScratch{};
  Hi6ScratchLayout lay{};
  if (!compute_hi6_scratch_layout(V, K, max_m, max_survivors, lay)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "alloc_hi6_screen_scratch: invalid dimensions");
  }
  if (alloc == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "alloc_hi6_screen_scratch: null ZeArenaAllocator");
  }
  auto ares = alloc->alloc_device_arena(lay.total_bytes, /*zero_fill=*/true);
  if (!ares.ok()) return Result<void>::Err(ares.error(), ares.message());
  void* ptr = ares.value();

  auto* base = static_cast<uint8_t*>(ptr);
  scratch.device_buf = ptr;
  scratch.device_bytes = static_cast<size_t>(lay.total_bytes);
  scratch.max_rows = V;
  scratch.max_cols = K;
  scratch.max_m = max_m;
  scratch.max_survivors = max_survivors;
  scratch.x_sum_g32_dev = reinterpret_cast<float*>(base + lay.off_x_sum);
  scratch.x_chunk_norm_dev = reinterpret_cast<float*>(base + lay.off_x_norm);
  scratch.z_lb_dev = reinterpret_cast<float*>(base + lay.off_z_lb);
  scratch.z_ub_dev = reinterpret_cast<float*>(base + lay.off_z_ub);
  scratch.topk_part_val_dev = reinterpret_cast<float*>(base + lay.off_part_val);
  scratch.topk_part_id_dev = reinterpret_cast<uint32_t*>(base + lay.off_part_id);
  scratch.cutoff_dev = reinterpret_cast<float*>(base + lay.off_cutoff);
  scratch.surv_ids_dev = reinterpret_cast<uint32_t*>(base + lay.off_surv_ids);
  scratch.surv_count_dev = reinterpret_cast<uint32_t*>(base + lay.off_surv_cnt);
  scratch.surv_overflow_dev = reinterpret_cast<uint32_t*>(base + lay.off_surv_ovf);
  return Result<void>::Ok();
}

void free_hi6_screen_scratch(runtime::ZeArenaAllocator* alloc, Hi6ScreenScratch& scratch) noexcept {
  if (alloc != nullptr && scratch.device_buf != nullptr) {
    alloc->free_device_arena(scratch.device_buf);
  }
  scratch = Hi6ScreenScratch{};
}

Result<void> lm_head_hi6_screen_f32(const XeExecContext& exec,
                                    const Hi6MatrixView& view,
                                    const float* X_dev,
                                    uint32_t M,
                                    uint32_t top_k,
                                    const Hi6ScreenScratch& scratch,
                                    float* logits_out_dev,
                                    const uint32_t* forced_row_ids_dev) {
  if (M == 0u || M > kScreenedMaxM || top_k == 0u || top_k > kScreenedMaxTopK) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "lm_head_hi6_screen_f32: M must be in 1..8 and top_k in 1..64");
  }
  uint32_t gs = 0u, gs_shift = 0u;
  if (!validate_gs(view.group_size, gs, gs_shift)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "lm_head_hi6_screen_f32: group_size must be 32 or 128");
  }
  uint32_t w8_gs = 0u, w8_gs_shift = 0u;
  if (!effective_w8_gs(view.w8_full, w8_gs, w8_gs_shift) || w8_gs != gs) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "lm_head_hi6_screen_f32: view.group_size must match effective w8_full group_size");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  (void)view;
  (void)X_dev;
  (void)scratch;
  (void)logits_out_dev;
  (void)forced_row_ids_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !view.hi6_p1_dev || !view.p2_scales_dev || !view.chunk_bound_f32_dev ||
      !view.w8_full.data || !X_dev || !logits_out_dev || view.rows == 0u || view.cols == 0u ||
      view.w8_full.rows != view.rows || view.w8_full.cols != view.cols ||
      scratch.device_buf == nullptr || scratch.max_rows < view.rows ||
      scratch.max_cols < view.cols || scratch.max_m < M || scratch.max_survivors == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "lm_head_hi6_screen_f32: invalid arguments or scratch too small");
  }

  // CODING_STANDARDS §2.3: force auto_barrier = true on all intermediate stages,
  // honoring caller's exec.auto_barrier ONLY on the final launch.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  const uint32_t V = view.rows;
  const uint32_t K = view.cols;
  const uint32_t k_pad = (K + gs - 1u) & ~(gs - 1u);
  const uint32_t kb32 = k_pad >> 5;
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t gx_hi6 = (nb_cnt + 7u) >> 3;
  const uint32_t topk_groups =
      std::min<uint32_t>(kScreenedTopKGroups, std::max<uint32_t>(1u, (V + 63u) / 64u));

  // Stage 0: prep X + zero surv_count/surv_overflow
  {
    auto kr = exec.modules->get_kernel(kScreenedModuleName, "lm_head_hi6_prep_x_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, X_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.x_sum_g32_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.x_chunk_norm_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.surv_count_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.surv_overflow_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, K);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kb32);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, 1u, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Stage 1: HI6 screen across M = 1..8 (exact BM specialization; target: 0 GRF spills on arl-h)
  {
    // Ticket 02: exact BM for every M in 1..8 so M=5 no longer pays the 8-row slack.
    const char* hi6_kname = "lm_head_hi6_screen_bm8_kernel";
    switch (M) {
      case 1u: hi6_kname = "lm_head_hi6_screen_bm1_kernel"; break;
      case 2u: hi6_kname = "lm_head_hi6_screen_bm2_kernel"; break;
      case 3u: hi6_kname = "lm_head_hi6_screen_bm3_kernel"; break;
      case 4u: hi6_kname = "lm_head_hi6_screen_bm4_kernel"; break;
      case 5u: hi6_kname = "lm_head_hi6_screen_bm5_kernel"; break;
      case 6u: hi6_kname = "lm_head_hi6_screen_bm6_kernel"; break;
      case 7u: hi6_kname = "lm_head_hi6_screen_bm7_kernel"; break;
      default: hi6_kname = "lm_head_hi6_screen_bm8_kernel"; break;
    }
    auto kr = exec.modules->get_kernel(kScreenedModuleName, hi6_kname);
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, view.hi6_p1_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, view.p2_scales_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, view.chunk_bound_f32_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, X_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.x_sum_g32_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.x_chunk_norm_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.z_lb_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.z_ub_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, V);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, K);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gs_shift);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, gx_hi6, 64u, 1u, 1u);
    if (!r.ok()) return r;
  }

  // Stage 2: Exact batched GPU top-k cutoff over z_lb
  {
    auto kr = exec.modules->get_kernel(kScreenedModuleName, "lm_head_topk_stage1_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, scratch.z_lb_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, V);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, top_k);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.topk_part_val_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.topk_part_id_dev);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, topk_groups, 64u, M, 1u);
    if (!r.ok()) return r;
  }
  {
    auto kr = exec.modules->get_kernel(kScreenedModuleName, "lm_head_topk_stage2_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    const uint32_t* null_cu = nullptr;
    float* null_f = nullptr;
    uint32_t* null_u = nullptr;
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, scratch.topk_part_val_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.topk_part_id_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, topk_groups);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, top_k);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, V);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, null_cu);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, null_f);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, null_u);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.cutoff_dev);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, 1u, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Stage 3: Collect surviving row IDs (including NaN bounds & forced_row_ids_dev) & fill -INF
  {
    auto kr = exec.modules->get_kernel(kScreenedModuleName, "lm_head_hi6_collect_survivors_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, scratch.z_ub_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.cutoff_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, forced_row_ids_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, logits_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.surv_ids_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.surv_count_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.surv_overflow_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, V);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.max_survivors);
    if (!r.ok()) return r;
    const uint32_t gx_col = std::min<uint32_t>(128u, std::max<uint32_t>(1u, (V + 255u) / 256u));
    r = detail::launch_1d(internal_exec, k, gx_col, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Stage 4: Exact 0-ULP W8_XE gather-dot on compacted survivors (skips overflowed rows)
  {
    auto kr = exec.modules->get_kernel(kScreenedModuleName, "lm_head_w8_gather_dot_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    const uint32_t scatter = 1u;
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, view.w8_full.data);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, X_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.surv_ids_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.surv_count_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.surv_overflow_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, logits_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, V);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, K);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w8_gs_shift);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.max_survivors);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scatter);
    if (!r.ok()) return r;
    const uint32_t gx_gather =
        std::min<uint32_t>(128u, std::max<uint32_t>(1u, (scratch.max_survivors + 7u) / 8u));
    r = detail::launch_1d(internal_exec, k, gx_gather, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Stage 5 (final launch): Overflow exact W8_XE refine fallback (no-op when surv_overflow[m] == 0)
  {
    auto kr = exec.modules->get_kernel(kScreenedModuleName, "lm_head_hi6_overflow_refine_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, view.w8_full.data);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, X_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.z_ub_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.cutoff_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, forced_row_ids_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.surv_overflow_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, logits_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, V);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, K);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w8_gs_shift);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, gx_hi6, 64u, M, 1u);
  }
#endif
}

uint64_t proxy3_packed_bytes(uint32_t rows, uint32_t cols) noexcept {
  if (rows == 0u || cols == 0u) return 0ULL;
  const uint64_t nb_cnt = (static_cast<uint64_t>(rows) + 7ULL) >> 3;
  const uint64_t num_kg128 = (static_cast<uint64_t>(cols) + 127ULL) >> 7;
  uint64_t nb_kg = 0ULL, p1_bytes = 0ULL, p2_bytes = 0ULL;
  if (!checked_mul(nb_cnt, num_kg128, nb_kg)) return 0ULL;
  // 128 weights * 8 lanes * 3 bits = 384 B/tile; 2 FP16 params * 8 lanes = 32 B/tile
  if (!checked_mul(nb_kg, 384ULL, p1_bytes) || !checked_mul(nb_kg, 32ULL, p2_bytes)) return 0ULL;
  if (p1_bytes > std::numeric_limits<uint64_t>::max() - p2_bytes) return 0ULL;
  return p1_bytes + p2_bytes;
}

bool pack_w8_to_proxy3(const uint8_t* w8_xe_data,
                       uint32_t rows,
                       uint32_t cols,
                       uint16_t src_group_size,
                       Proxy3PackedHost& out) {
  if (w8_xe_data == nullptr || rows == 0u || cols == 0u) return false;
  uint32_t src_gs = 0u, src_gs_shift = 0u;
  if (!validate_gs(src_group_size, src_gs, src_gs_shift)) return false;

  const uint64_t nb_cnt = (static_cast<uint64_t>(rows) + 7ULL) >> 3;
  const uint64_t src_k_pad =
      (static_cast<uint64_t>(cols) + src_gs - 1ULL) & ~(static_cast<uint64_t>(src_gs) - 1ULL);
  const uint64_t src_kb32 = src_k_pad >> 5;
  const uint64_t src_num_kg = src_kb32 >> src_gs_shift;

  const uint64_t dst_num_kg128 = (static_cast<uint64_t>(cols) + 127ULL) >> 7;
  uint64_t src_nb_kb = 0ULL, src_p1_bytes = 0ULL, dst_nb_kg = 0ULL, q3_words = 0ULL, p2_elems = 0ULL;
  if (!checked_mul(nb_cnt, src_kb32, src_nb_kb) ||
      !checked_mul(src_nb_kb, 256ULL, src_p1_bytes) ||
      !checked_mul(nb_cnt, dst_num_kg128, dst_nb_kg) ||
      !checked_mul(dst_nb_kg, 96ULL, q3_words) ||
      !checked_mul(dst_nb_kg, 16ULL, p2_elems)) {
    return false;
  }
  constexpr uint64_t kMaxSize = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
  if (q3_words > kMaxSize || p2_elems > kMaxSize) return false;

  const auto* src_p1 = reinterpret_cast<const uint32_t*>(w8_xe_data);
  const auto* src_p2 = reinterpret_cast<const uint16_t*>(w8_xe_data + src_p1_bytes);

  out.rows = rows;
  out.cols = cols;
  out.group_size = kProxy3GroupSize;
  out.q3_p1.assign(static_cast<size_t>(q3_words), 0u);
  out.p2_scale_zp.assign(static_cast<size_t>(p2_elems), 0u);

  constexpr float kClipAlphas[7] = {1.00f, 0.92f, 0.84f, 0.76f, 0.68f, 0.60f, 0.52f};
  float w_buf[128];
  uint8_t q_buf[128];

  for (uint64_t nb = 0ULL; nb < nb_cnt; ++nb) {
    for (uint64_t kg = 0ULL; kg < dst_num_kg128; ++kg) {
      const uint64_t p1_tile = (nb * dst_num_kg128 + kg) * 96ULL;
      const uint64_t p2_tile = (nb * dst_num_kg128 + kg) * 16ULL;

      for (uint32_t lane = 0u; lane < 8u; ++lane) {
        const uint32_t row = static_cast<uint32_t>(nb * 8ULL + lane);
        const uint32_t k_start = static_cast<uint32_t>(kg * 128ULL);
        const uint32_t k_len = (k_start < cols) ? std::min<uint32_t>(128u, cols - k_start) : 0u;

        if (row >= rows || k_len == 0u) {
          out.p2_scale_zp[p2_tile + lane] = 0u;
          out.p2_scale_zp[p2_tile + 8ULL + lane] = 0u;
          continue;
        }

        // Dequantize the 128-element group from source W8_XE
        float w_min = std::numeric_limits<float>::infinity();
        float w_max = -std::numeric_limits<float>::infinity();
        double w_sum = 0.0;
        for (uint32_t i = 0u; i < 128u; ++i) {
          const uint32_t k = k_start + i;
          if (k < cols) {
            const uint32_t skb = k >> 5;
            const uint32_t skg = skb >> src_gs_shift;
            const float sc = fp16_bits_to_f32(
                src_p2[(nb * src_num_kg + skg) * 8ULL + lane]);
            const uint32_t u = (k & 31u) >> 2;
            const uint32_t b = k & 3u;
            const uint32_t sw = src_p1[(nb * src_kb32 + skb) * 64ULL + u * 8ULL + lane];
            const int8_t qi = static_cast<int8_t>((sw >> (b * 8u)) & 0xFFu);
            const float wf = sc * static_cast<float>(qi);
            w_buf[i] = wf;
            w_min = std::min(w_min, wf);
            w_max = std::max(w_max, wf);
            w_sum += static_cast<double>(wf);
          } else {
            w_buf[i] = 0.0f;
          }
        }

        const float mean = static_cast<float>(w_sum / static_cast<double>(k_len));
        float best_sc = 0.0f;
        float best_zp = w_min;
        if (w_max > w_min + 1e-12f) {
          double best_mse = std::numeric_limits<double>::infinity();
          for (float alpha : kClipAlphas) {
            const float lo = mean + alpha * (w_min - mean);
            const float hi = mean + alpha * (w_max - mean);
            const float sc = (hi - lo) / 7.0f;
            if (sc <= 1e-12f) continue;
            const float inv_sc = 1.0f / sc;
            double mse = 0.0;
            for (uint32_t i = 0u; i < k_len; ++i) {
              const float qf = std::clamp(std::nearbyint((w_buf[i] - lo) * inv_sc), 0.0f, 7.0f);
              const double err = static_cast<double>(w_buf[i]) - (static_cast<double>(lo) +
                                 static_cast<double>(sc) * static_cast<double>(qf));
              mse += err * err;
            }
            if (mse < best_mse) {
              best_mse = mse;
              best_sc = sc;
              best_zp = lo;
            }
          }
        }

        const uint16_t sc_h = f32_to_fp16_bits(best_sc);
        const uint16_t zp_h = f32_to_fp16_bits(best_zp);
        out.p2_scale_zp[p2_tile + lane] = sc_h;
        out.p2_scale_zp[p2_tile + 8ULL + lane] = zp_h;

        const float sc_q = fp16_bits_to_f32(sc_h);
        const float zp_q = fp16_bits_to_f32(zp_h);
        const float inv_sc_q = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
        for (uint32_t i = 0u; i < 128u; ++i) {
          if (i < k_len && inv_sc_q > 0.0f) {
            const float qf = std::clamp(std::nearbyint((w_buf[i] - zp_q) * inv_sc_q), 0.0f, 7.0f);
            q_buf[i] = static_cast<uint8_t>(qf);
          } else {
            q_buf[i] = 0u;
          }
        }

        for (uint32_t sub = 0u; sub < 4u; ++sub) {
          uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
          for (uint32_t g = 0u; g < 8u; ++g) {
            for (uint32_t b = 0u; b < 4u; ++b) {
              const uint32_t q = q_buf[sub * 32u + g * 4u + b] & 7u;
              const uint32_t lo2 = q & 3u;
              const uint32_t hi1 = (q >> 2) & 1u;
              if (g < 4u) {
                w0 |= (lo2 << (b * 8u + g * 2u));
              } else {
                w1 |= (lo2 << (b * 8u + (g - 4u) * 2u));
              }
              w2 |= (hi1 << (b * 8u + g));
            }
          }
          const uint64_t sub_off = p1_tile + static_cast<uint64_t>(sub) * 24ULL;
          out.q3_p1[sub_off + 0ULL * 8ULL + lane] = w0;
          out.q3_p1[sub_off + 1ULL * 8ULL + lane] = w1;
          out.q3_p1[sub_off + 2ULL * 8ULL + lane] = w2;
        }
      }
    }
  }
  return true;
}

size_t proxy3_packed_device_bytes(const Proxy3PackedHost& packed) noexcept {
  Proxy3DeviceLayout lay{};
  if (!compute_proxy3_device_layout(packed, lay)) return 0u;
  return static_cast<size_t>(lay.total_bytes);
}

Result<void> upload_proxy3_to_device(runtime::ZeArenaAllocator* alloc,
                                     const Proxy3PackedHost& packed,
                                     const QuantMatrixView& w8_full,
                                     Proxy3DeviceBuffer& out) {
  out = Proxy3DeviceBuffer{};
  Proxy3DeviceLayout lay{};
  if (!compute_proxy3_device_layout(packed, lay)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "upload_proxy3_to_device: invalid or oversized Proxy3PackedHost");
  }
  uint32_t w8_gs = 0u, w8_gs_shift = 0u;
  if (!effective_w8_gs(w8_full, w8_gs, w8_gs_shift) || w8_full.rows != packed.rows ||
      w8_full.cols != packed.cols) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "upload_proxy3_to_device: w8_full shape/dtype mismatch");
  }
  if (alloc == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "upload_proxy3_to_device: null ZeArenaAllocator");
  }
  auto ares = alloc->alloc_device_arena(lay.total_bytes, /*zero_fill=*/false);
  if (!ares.ok()) return Result<void>::Err(ares.error(), ares.message());
  void* arena = ares.value();
  auto* base = static_cast<uint8_t*>(arena);

  auto cleanup = [&]() noexcept { alloc->free_device_arena(arena); };
  auto r = alloc->upload_to_device(base + lay.off_q3_p1, packed.q3_p1.data(),
                                   static_cast<size_t>(lay.bytes_q3_p1));
  if (!r.ok()) {
    cleanup();
    return r;
  }
  r = alloc->upload_to_device(base + lay.off_p2_scale_zp, packed.p2_scale_zp.data(),
                              static_cast<size_t>(lay.bytes_p2_scale_zp));
  if (!r.ok()) {
    cleanup();
    return r;
  }
  alloc->record_arena_upload_complete(arena);

  out.arena_buf = arena;
  out.arena_bytes = static_cast<size_t>(lay.total_bytes);
  out.view.q3_p1_dev = reinterpret_cast<const uint32_t*>(base + lay.off_q3_p1);
  out.view.p2_scale_zp_dev = reinterpret_cast<const uint16_t*>(base + lay.off_p2_scale_zp);
  out.view.w8_full = w8_full;
  out.view.rows = packed.rows;
  out.view.cols = packed.cols;
  out.view.group_size = packed.group_size;
  return Result<void>::Ok();
}

void free_proxy3_device_buffer(runtime::ZeArenaAllocator* alloc, Proxy3DeviceBuffer& buf) noexcept {
  if (alloc != nullptr && buf.arena_buf != nullptr) {
    alloc->free_device_arena(buf.arena_buf);
  }
  buf = Proxy3DeviceBuffer{};
}

size_t proxy3_scratch_bytes(uint32_t V, uint32_t K, uint32_t max_m) noexcept {
  Proxy3ScratchLayout lay{};
  if (!compute_proxy3_scratch_layout(V, K, max_m, lay)) return 0u;
  return static_cast<size_t>(lay.total_bytes);
}

Result<void> alloc_proxy3_scratch(runtime::ZeArenaAllocator* alloc,
                                  uint32_t V,
                                  uint32_t K,
                                  uint32_t max_m,
                                  Proxy3Scratch& scratch) {
  scratch = Proxy3Scratch{};
  Proxy3ScratchLayout lay{};
  if (!compute_proxy3_scratch_layout(V, K, max_m, lay)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "alloc_proxy3_scratch: invalid dimensions");
  }
  if (alloc == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "alloc_proxy3_scratch: null ZeArenaAllocator");
  }
  auto ares = alloc->alloc_device_arena(lay.total_bytes, /*zero_fill=*/true);
  if (!ares.ok()) return Result<void>::Err(ares.error(), ares.message());
  void* ptr = ares.value();

  auto* base = static_cast<uint8_t*>(ptr);
  scratch.device_buf = ptr;
  scratch.device_bytes = static_cast<size_t>(lay.total_bytes);
  scratch.max_rows = V;
  scratch.max_cols = K;
  scratch.max_m = max_m;
  scratch.x_sum_g128_dev = reinterpret_cast<float*>(base + lay.off_x_sum);
  scratch.proxy_scores_dev = reinterpret_cast<float*>(base + lay.off_scores);
  scratch.topk_part_val_dev = reinterpret_cast<float*>(base + lay.off_part_val);
  scratch.topk_part_id_dev = reinterpret_cast<uint32_t*>(base + lay.off_part_id);
  return Result<void>::Ok();
}

void free_proxy3_scratch(runtime::ZeArenaAllocator* alloc, Proxy3Scratch& scratch) noexcept {
  if (alloc != nullptr && scratch.device_buf != nullptr) {
    alloc->free_device_arena(scratch.device_buf);
  }
  scratch = Proxy3Scratch{};
}

Result<void> lm_head_proxy3_topk_rescore_f32(const XeExecContext& exec,
                                             const Proxy3MatrixView& view,
                                             const float* X_dev,
                                             uint32_t M,
                                             uint32_t top_k,
                                             const Proxy3Scratch& scratch,
                                             uint32_t* cand_ids_out_dev,
                                             float* cand_logits_out_dev,
                                             const uint32_t* forced_row_ids_dev,
                                             float* scatter_logits_out_dev) {
  if (M == 0u || M > kScreenedMaxM || top_k == 0u || top_k > kScreenedMaxTopK) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "lm_head_proxy3_topk_rescore_f32: M in 1..8, top_k in 1..64");
  }
  uint32_t w8_gs = 0u, w8_gs_shift = 0u;
  if (!effective_w8_gs(view.w8_full, w8_gs, w8_gs_shift)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "lm_head_proxy3_topk_rescore_f32: invalid w8_full dtype/group_size");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  (void)view;
  (void)X_dev;
  (void)scratch;
  (void)cand_ids_out_dev;
  (void)cand_logits_out_dev;
  (void)forced_row_ids_dev;
  (void)scatter_logits_out_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || !view.q3_p1_dev || !view.p2_scale_zp_dev || !view.w8_full.data || !X_dev ||
      !cand_ids_out_dev || !cand_logits_out_dev || view.rows == 0u || view.cols == 0u ||
      view.w8_full.rows != view.rows || view.w8_full.cols != view.cols ||
      scratch.device_buf == nullptr || scratch.max_rows < view.rows ||
      scratch.max_cols < view.cols || scratch.max_m < M) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "lm_head_proxy3_topk_rescore_f32: invalid arguments or scratch");
  }

  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  const uint32_t V = view.rows;
  const uint32_t K = view.cols;
  const uint32_t num_kg128 = (K + 127u) >> 7;
  const uint32_t nb_cnt = (V + 7u) >> 3;
  const uint32_t gx_p3 = (nb_cnt + 7u) >> 3;
  const uint32_t topk_groups =
      std::min<uint32_t>(kScreenedTopKGroups, std::max<uint32_t>(1u, (V + 63u) / 64u));

  // Stage 0: prep X per-128-col sums
  {
    auto kr = exec.modules->get_kernel(kScreenedModuleName, "lm_head_proxy3_prep_x_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, X_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.x_sum_g128_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, K);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_kg128);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, 1u, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Stage 1: coarse 3-bit proxy scoring across M = 1..8 (specialized BM=1/4/8; target: 0 spills)
  {
    const char* p3_kname = (M == 1u) ? "lm_head_proxy3_score_bm1_kernel"
                                     : ((M <= 4u) ? "lm_head_proxy3_score_bm4_kernel"
                                                  : "lm_head_proxy3_score_bm8_kernel");
    auto kr = exec.modules->get_kernel(kScreenedModuleName, p3_kname);
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, view.q3_p1_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, view.p2_scale_zp_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, X_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.x_sum_g128_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.proxy_scores_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, V);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, K);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, gx_p3, 64u, 1u, 1u);
    if (!r.ok()) return r;
  }

  // Stage 2: per-row GPU top-K candidate selection (injecting optional `forced_row_ids_dev`)
  {
    auto kr = exec.modules->get_kernel(kScreenedModuleName, "lm_head_topk_stage1_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, scratch.proxy_scores_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, V);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, top_k);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.topk_part_val_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.topk_part_id_dev);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, topk_groups, 64u, M, 1u);
    if (!r.ok()) return r;
  }
  {
    auto kr = exec.modules->get_kernel(kScreenedModuleName, "lm_head_topk_stage2_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    float* null_f = nullptr;
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, scratch.topk_part_val_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scratch.topk_part_id_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, topk_groups);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, top_k);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, V);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, forced_row_ids_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, null_f);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, cand_ids_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, null_f);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, 1u, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Stage 3: Exact 0-ULP W8_XE rescore on the selected top-K (+ forced) candidate rows
  {
    auto kr = exec.modules->get_kernel(kScreenedModuleName, "lm_head_w8_gather_dot_kernel");
    if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
    ze_kernel_handle_t k = kr.value();
    const uint32_t* null_u = nullptr;
    const uint32_t scatter = 0u;
    uint32_t a = 0u;
    auto r = detail::set_arg(k, a++, view.w8_full.data);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, X_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, cand_ids_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, null_u);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, null_u);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, cand_logits_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, V);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, K);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w8_gs_shift);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, top_k);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, scatter);
    if (!r.ok()) return r;
    const uint32_t gx_gather = std::max<uint32_t>(1u, (top_k + 7u) / 8u);
    const XeExecContext& stage3_exec = (scatter_logits_out_dev != nullptr) ? internal_exec : exec;
    r = detail::launch_1d(stage3_exec, k, gx_gather, 64u, M, 1u);
    if (!r.ok()) return r;
  }

  // Optional Stage 4: Scatter exact candidate logits into full `[M, V]` buffer (-INF elsewhere)
  if (scatter_logits_out_dev != nullptr) {
    {
      auto kr = exec.modules->get_kernel(kScreenedModuleName, "lm_head_proxy3_scatter_init_kernel");
      if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
      ze_kernel_handle_t k = kr.value();
      uint32_t a = 0u;
      auto r = detail::set_arg(k, a++, scatter_logits_out_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, V);
      if (!r.ok()) return r;
      const uint32_t gx_init =
          std::min<uint32_t>(128u, std::max<uint32_t>(1u, (V + 255u) / 256u));
      r = detail::launch_1d(internal_exec, k, gx_init, 64u, M, 1u);
      if (!r.ok()) return r;
    }
    {
      auto kr = exec.modules->get_kernel(kScreenedModuleName, "lm_head_proxy3_scatter_write_kernel");
      if (!kr.ok()) return Result<void>::Err(kr.error(), kr.message());
      ze_kernel_handle_t k = kr.value();
      uint32_t a = 0u;
      auto r = detail::set_arg(k, a++, cand_ids_out_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, cand_logits_out_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, scatter_logits_out_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, V);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, top_k);
      if (!r.ok()) return r;
      return detail::launch_1d(exec, k, 1u, 64u, M, 1u);
    }
  }
  return Result<void>::Ok();
#endif
}

}  // namespace arcjet::xe::gemv
