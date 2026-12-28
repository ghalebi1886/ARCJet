#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/format_io.h"
#include "arcjet/types.h"
#include "imatrix_capture.h"

namespace arcjet::models::qwen4 {

static_assert(std::endian::native == std::endian::little,
              "ARCJet .ajhs/.ajmr/.npy binary payloads assume little-endian host");

/// Binary file magic headers consumed by `arcjet-pack --hessian <dir> --ldlq`.
inline constexpr char kAjhsMagic[8] = {'A', 'J', 'H', 'S', '\x01', '\x00', '\x00', '\x00'};
inline constexpr char kAjmrMagic[8] = {'A', 'J', 'M', 'R', '\x01', '\x00', '\x00', '\x00'};

/// Default RAM budget for `HessianCapture` (`1.5 GiB`, strictly `<= 2 GiB`).
inline constexpr uint64_t kDefaultMaxHessianRamBytes = 1536ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kHardLimitHessianRamBytes = 2048ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDefaultMaxRoutedTokensPerLayer = 16384ULL;
inline constexpr uint64_t kDefaultMaxActsDumpTokens = 16384ULL;

namespace detail {

inline uint16_t hc_f32_to_fp16(float f) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp32 = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFu;

  if (((bits >> 23) & 0xFFu) == 0xFFu) {
    if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u);
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (exp32 >= 31) {
    return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp finite overflow to max finite FP16
  }
  if (exp32 <= 0) {
    if (exp32 < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    const int32_t shift = 14 - exp32;
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t rem_mask = half_bit - 1u;
    uint32_t sub = mant >> shift;
    if ((mant & half_bit) != 0u && ((mant & rem_mask) != 0u || (sub & 1u) != 0u)) {
      ++sub;
    }
    return static_cast<uint16_t>(sign | sub);
  }
  const uint32_t half_bit = 0x00001000u;
  const uint32_t rem_mask = 0x00000FFFu;
  uint32_t h_exp = static_cast<uint32_t>(exp32) << 10;
  uint32_t h_mant = mant >> 13;
  if ((mant & half_bit) != 0u && ((mant & rem_mask) != 0u || (h_mant & 1u) != 0u)) {
    ++h_mant;
    if (h_mant == 0x0400u) {
      h_mant = 0u;
      h_exp += 0x0400u;
      if (h_exp >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
  }
  return static_cast<uint16_t>(sign | h_exp | h_mant);
}

inline void write_le32(uint8_t* dst, uint32_t v) noexcept {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void write_le64(uint8_t* dst, uint64_t v) noexcept {
  for (int b = 0; b < 8; ++b) {
    dst[b] = static_cast<uint8_t>((v >> (b * 8)) & 0xFFu);
  }
}

inline void hc_fwht32_inplace(float* x) noexcept {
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
  constexpr float kInvSqrt32 = 0.17677669529663688f;
  for (int i = 0; i < 32; ++i) x[i] *= kInvSqrt32;
}

inline uint64_t upper_tri_count(uint32_t cols) noexcept {
  return (static_cast<uint64_t>(cols) * (static_cast<uint64_t>(cols) + 1ULL)) / 2ULL;
}

inline size_t upper_tri_row_offset(uint32_t i, uint32_t cols) noexcept {
  return static_cast<size_t>(
      static_cast<uint64_t>(i) * cols -
      (static_cast<uint64_t>(i) * (static_cast<uint64_t>(i) - 1ULL)) / 2ULL);
}

/// Cache-blocked + multithreaded FP64 upper-triangular rank-k accumulation `S_upper += X^T X`.
inline void accumulate_upper_tri_syrk_f64(const float* valid_rows_data,
                                          uint32_t num_rows,
                                          uint32_t cols,
                                          double* upper_tri) {
  if (num_rows == 0u || cols == 0u) return;

  constexpr uint32_t kRowBlock = 64u;
  const uint32_t num_blocks = (cols + kRowBlock - 1u) / kRowBlock;
  const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
  const uint32_t n_threads =
      (cols >= 512u && num_rows >= 16u && num_blocks >= 2u)
          ? std::min<uint32_t>({hw, 8u, num_blocks})
          : 1u;

  auto process_block_range = [&](uint32_t b_begin, uint32_t b_end) {
    for (uint32_t b = b_begin; b < b_end; ++b) {
      const uint32_t i0 = b * kRowBlock;
      const uint32_t i1 = std::min<uint32_t>(cols, i0 + kRowBlock);
      for (uint32_t r = 0u; r < num_rows; ++r) {
        const float* xr = valid_rows_data + static_cast<size_t>(r) * cols;
        uint32_t i = i0;
        for (; i + 4u <= i1; i += 4u) {
          const double x0 = static_cast<double>(xr[i + 0u]);
          const double x1 = static_cast<double>(xr[i + 1u]);
          const double x2 = static_cast<double>(xr[i + 2u]);
          const double x3 = static_cast<double>(xr[i + 3u]);
          double* u0 = upper_tri + upper_tri_row_offset(i + 0u, cols) - (i + 0u);
          double* u1 = upper_tri + upper_tri_row_offset(i + 1u, cols) - (i + 1u);
          double* u2 = upper_tri + upper_tri_row_offset(i + 2u, cols) - (i + 2u);
          double* u3 = upper_tri + upper_tri_row_offset(i + 3u, cols) - (i + 3u);

          u0[i + 0u] += x0 * x0;
          u0[i + 1u] += x0 * x1;
          u0[i + 2u] += x0 * x2;
          u1[i + 1u] += x1 * x1;
          u1[i + 2u] += x1 * x2;
          u2[i + 2u] += x2 * x2;
          for (uint32_t j = i + 3u; j < cols; ++j) {
            const double xj = static_cast<double>(xr[j]);
            u0[j] += x0 * xj;
            u1[j] += x1 * xj;
            u2[j] += x2 * xj;
            u3[j] += x3 * xj;
          }
        }
        for (; i < i1; ++i) {
          const double xi = static_cast<double>(xr[i]);
          double* ui = upper_tri + upper_tri_row_offset(i, cols) - i;
          for (uint32_t j = i; j < cols; ++j) {
            ui[j] += xi * static_cast<double>(xr[j]);
          }
        }
      }
    }
  };

  if (n_threads <= 1u) {
    process_block_range(0u, num_blocks);
    return;
  }

  // Balance triangular row-block work across threads so every thread gets ~equal flops.
  std::vector<uint64_t> prefix_work(num_blocks + 1u, 0ULL);
  for (uint32_t b = 0u; b < num_blocks; ++b) {
    const uint32_t i0 = b * kRowBlock;
    const uint32_t i1 = std::min<uint32_t>(cols, i0 + kRowBlock);
    uint64_t w = 0ULL;
    for (uint32_t i = i0; i < i1; ++i) w += (cols - i);
    prefix_work[b + 1u] = prefix_work[b] + w;
  }
  const uint64_t total_work = prefix_work[num_blocks];
  std::vector<std::thread> workers;
  workers.reserve(n_threads - 1u);
  uint32_t cur_b = 0u;
  for (uint32_t t = 0u; t < n_threads; ++t) {
    const uint64_t target = (total_work * (t + 1u)) / n_threads;
    uint32_t next_b = cur_b;
    if (t + 1u == n_threads) {
      next_b = num_blocks;
    } else {
      while (next_b < num_blocks && prefix_work[next_b] < target) ++next_b;
    }
    if (t + 1u < n_threads) {
      workers.emplace_back(process_block_range, cur_b, next_b);
    } else {
      process_block_range(cur_b, next_b);
    }
    cur_b = next_b;
  }
  for (auto& th : workers) th.join();
}

/// Formats a fixed 128-byte NumPy `.npy` v1.0 header for a 2D C-contiguous `<f4` array `[rows, cols]`.
inline std::array<uint8_t, 128> make_npy_f32_2d_header(uint64_t rows, uint32_t cols) noexcept {
  std::array<uint8_t, 128> hdr{};
  std::fill(hdr.begin(), hdr.end(), static_cast<uint8_t>(' '));
  const uint8_t magic[8] = {0x93u, 'N', 'U', 'M', 'P', 'Y', 0x01u, 0x00u};
  std::memcpy(hdr.data(), magic, 8);
  const uint16_t header_len = 118u;  // 10 + 118 == 128 (64-byte aligned!)
  hdr[8] = static_cast<uint8_t>(header_len & 0xFFu);
  hdr[9] = static_cast<uint8_t>((header_len >> 8) & 0xFFu);
  char dict_buf[116];
  const int n = std::snprintf(
      dict_buf, sizeof(dict_buf),
      "{'descr': '<f4', 'fortran_order': False, 'shape': (%llu, %u), }",
      static_cast<unsigned long long>(rows), cols);
  if (n > 0) {
    std::memcpy(hdr.data() + 10, dict_buf,
                static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(dict_buf) - 1))));
  }
  hdr[127] = static_cast<uint8_t>('\n');
  return hdr;
}

}  // namespace detail

/// Parses comma-separated layer indices (e.g. `"10,11"`) against `[0, num_layers)`.
inline Result<std::vector<uint32_t>> parse_acts_layers_csv(const std::string& csv,
                                                           uint32_t num_layers) {
  if (csv.empty()) {
    return Result<std::vector<uint32_t>>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "--acts-layers requires at least one layer index");
  }
  std::vector<uint32_t> out;
  size_t pos = 0;
  while (pos <= csv.size()) {
    const size_t comma = csv.find(',', pos);
    const std::string tok =
        (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
    if (tok.empty()) {
      return Result<std::vector<uint32_t>>::Err(ErrorCode::INVALID_ARGUMENT,
                                                "empty layer index in --acts-layers: " + csv);
    }
    for (char c : tok) {
      if (!std::isdigit(static_cast<unsigned char>(c))) {
        return Result<std::vector<uint32_t>>::Err(ErrorCode::INVALID_ARGUMENT,
                                                  "invalid layer index in --acts-layers: " + tok);
      }
    }
    errno = 0;
    char* endp = nullptr;
    const unsigned long v = std::strtoul(tok.c_str(), &endp, 10);
    if (errno == ERANGE || endp != tok.c_str() + tok.size() || v > 65535UL) {
      return Result<std::vector<uint32_t>>::Err(
          ErrorCode::INVALID_ARGUMENT, "out-of-range layer index in --acts-layers: " + tok);
    }
    if (num_layers > 0u && v >= num_layers) {
      return Result<std::vector<uint32_t>>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "layer index " + tok + " >= num_layers (" + std::to_string(num_layers) + ")");
    }
    out.push_back(static_cast<uint32_t>(v));
    if (comma == std::string::npos) break;
    pos = comma + 1u;
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return Result<std::vector<uint32_t>>::Ok(std::move(out));
}

/// Exact streaming FP64 covariance accumulator (`S += X^T X`) for all dense input sites +
/// disk-streamed routed MoE activation records (`blk.<l>.mlp_routed.ajmr`) with hard-bounded
/// `<= 2 GiB` host RAM via automatic layer windowing.
class HessianCapture {
 public:
  HessianCapture() = default;
  ~HessianCapture() { close_routed_files(); }

  HessianCapture(const HessianCapture&) = delete;
  HessianCapture& operator=(const HessianCapture&) = delete;

  /// Exact FP64 upper-triangular accumulator bytes for one layer.
  static uint64_t layer_ram_bytes(uint32_t hidden_size,
                                  uint32_t dn_vdim,
                                  uint32_t qsa_qdim,
                                  uint32_t sh_inter,
                                  uint32_t hc_lowrank,
                                  bool is_qsa) noexcept {
    uint64_t elems = 2ULL * detail::upper_tri_count(hidden_size) +  // attn_in + mlp_in
                     detail::upper_tri_count(is_qsa ? qsa_qdim : dn_vdim) +
                     detail::upper_tri_count(sh_inter);
    if (hc_lowrank > 0u) {
      elems += 2ULL * detail::upper_tri_count(hc_lowrank);  // hc_attn_up + hc_ffn_up
    }
    return elems * sizeof(double);
  }

  /// Plans consecutive `[l_begin, l_end)` layer windows so every window's FP64 accumulator
  /// footprint stays strictly `<= max_ram_bytes` (default `1.5 GiB`, hard ceiling `2.0 GiB`).
  static Result<std::vector<std::pair<uint32_t, uint32_t>>> plan_layer_windows(
      uint32_t num_layers,
      uint32_t hidden_size,
      uint32_t dn_vdim,
      uint32_t qsa_qdim,
      uint32_t sh_inter,
      uint32_t hc_lowrank,
      const std::vector<bool>& layer_is_qsa,
      uint64_t max_ram_bytes = kDefaultMaxHessianRamBytes) {
    if (num_layers == 0u || hidden_size == 0u || dn_vdim == 0u || qsa_qdim == 0u ||
        sh_inter == 0u) {
      return Result<std::vector<std::pair<uint32_t, uint32_t>>>::Err(
          ErrorCode::INVALID_ARGUMENT, "HessianCapture::plan_layer_windows: dimensions must be > 0");
    }
    if (layer_is_qsa.size() != static_cast<size_t>(num_layers)) {
      return Result<std::vector<std::pair<uint32_t, uint32_t>>>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "HessianCapture::plan_layer_windows: layer_is_qsa size mismatch");
    }
    if (max_ram_bytes == 0ULL || max_ram_bytes > kHardLimitHessianRamBytes) {
      return Result<std::vector<std::pair<uint32_t, uint32_t>>>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "HessianCapture::plan_layer_windows: max_ram_bytes must be in (0, 2 GiB]");
    }

    std::vector<std::pair<uint32_t, uint32_t>> windows;
    uint32_t w_start = 0u;
    uint64_t w_bytes = 0ULL;
    for (uint32_t l = 0u; l < num_layers; ++l) {
      const uint64_t lb = layer_ram_bytes(hidden_size, dn_vdim, qsa_qdim, sh_inter, hc_lowrank,
                                          layer_is_qsa[l]);
      if (lb > max_ram_bytes) {
        return Result<std::vector<std::pair<uint32_t, uint32_t>>>::Err(
            ErrorCode::OUT_OF_MEMORY,
            "HessianCapture::plan_layer_windows: single layer exceeds max_ram_bytes");
      }
      if (l > w_start && w_bytes + lb > max_ram_bytes) {
        windows.emplace_back(w_start, l);
        w_start = l;
        w_bytes = lb;
      } else {
        w_bytes += lb;
      }
    }
    if (w_start < num_layers) {
      windows.emplace_back(w_start, num_layers);
    }
    return Result<std::vector<std::pair<uint32_t, uint32_t>>>::Ok(std::move(windows));
  }

  /// Initializes capture for layer window `[l_begin, l_end)` writing routed MoE streams into `out_dir`.
  Result<void> init_window(const std::string& out_dir,
                           uint32_t num_layers,
                           uint32_t l_begin,
                           uint32_t l_end,
                           uint32_t hidden_size,
                           uint32_t dn_vdim,
                           uint32_t qsa_qdim,
                           uint32_t sh_inter,
                           uint32_t hc_lowrank,
                           uint32_t num_experts,
                           uint32_t top_k,
                           const std::vector<bool>& layer_is_qsa,
                           uint64_t max_ram_bytes = kDefaultMaxHessianRamBytes,
                           uint64_t max_routed_tokens = kDefaultMaxRoutedTokensPerLayer) {
    close_routed_files();
    initialized_ = false;
    if (out_dir.empty() || num_layers == 0u || l_begin >= l_end || l_end > num_layers ||
        hidden_size == 0u || dn_vdim == 0u || qsa_qdim == 0u || sh_inter == 0u ||
        layer_is_qsa.size() != static_cast<size_t>(num_layers)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "HessianCapture::init_window: invalid arguments");
    }
    if (max_ram_bytes == 0ULL || max_ram_bytes > kHardLimitHessianRamBytes) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "HessianCapture::init_window: max_ram_bytes exceeds 2 GiB cap");
    }

    uint64_t total_ram = 0ULL;
    for (uint32_t l = l_begin; l < l_end; ++l) {
      total_ram += layer_ram_bytes(hidden_size, dn_vdim, qsa_qdim, sh_inter, hc_lowrank,
                                   layer_is_qsa[l]);
    }
    if (total_ram > max_ram_bytes) {
      return Result<void>::Err(
          ErrorCode::OUT_OF_MEMORY,
          "HessianCapture::init_window: requested layer window exceeds <= 2 GiB RAM budget");
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(out_dir, ec);
    if (ec) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "HessianCapture::init_window: create_directories failed: " +
                                   ec.message());
    }

    out_dir_ = out_dir;
    num_layers_ = num_layers;
    l_begin_ = l_begin;
    l_end_ = l_end;
    hidden_size_ = hidden_size;
    dn_vdim_ = dn_vdim;
    qsa_qdim_ = qsa_qdim;
    sh_inter_ = sh_inter;
    hc_lowrank_ = hc_lowrank;
    num_experts_ = num_experts;
    top_k_ = top_k;
    max_routed_tokens_ = max_routed_tokens;
    allocated_ram_bytes_ = total_ram;

    window_layers_.clear();
    window_layers_.resize(l_end - l_begin);
    for (uint32_t l = l_begin; l < l_end; ++l) {
      auto& wl = window_layers_[l - l_begin];
      wl.layer_idx = l;
      wl.is_qsa = layer_is_qsa[l];
      wl.attn_in.init(hidden_size);
      if (wl.is_qsa) {
        wl.qsa_attn_out_in.init(qsa_qdim);
      } else {
        wl.dn_ssm_out_in.init(dn_vdim);
      }
      wl.mlp_in.init(hidden_size);
      wl.shexp_down_in.init(sh_inter);
      if (hc_lowrank > 0u) {
        wl.hc_attn_up_in.init(hc_lowrank);
        wl.hc_ffn_up_in.init(hc_lowrank);
      }
    }
    initialized_ = true;
    return Result<void>::Ok();
  }

  /// Convenience single-window initializer when all `num_layers` fit within `max_ram_bytes`.
  Result<void> init(const std::string& out_dir,
                    uint32_t num_layers,
                    uint32_t hidden_size,
                    uint32_t dn_vdim,
                    uint32_t qsa_qdim,
                    uint32_t sh_inter,
                    const std::vector<bool>& layer_is_qsa,
                    uint32_t hc_lowrank = 0u,
                    uint32_t num_experts = 0u,
                    uint32_t top_k = 0u,
                    uint64_t max_ram_bytes = kDefaultMaxHessianRamBytes) {
    return init_window(out_dir, num_layers, 0u, num_layers, hidden_size, dn_vdim, qsa_qdim,
                       sh_inter, hc_lowrank, num_experts, top_k, layer_is_qsa, max_ram_bytes);
  }

  bool is_initialized() const noexcept { return initialized_; }
  bool wants_layer(uint32_t l) const noexcept {
    return initialized_ && l >= l_begin_ && l < l_end_;
  }
  uint32_t window_begin() const noexcept { return l_begin_; }
  uint32_t window_end() const noexcept { return l_end_; }
  uint64_t allocated_ram_bytes() const noexcept { return allocated_ram_bytes_; }
  uint64_t total_skipped_nonfinite() const noexcept { return skipped_nonfinite_; }

  Result<void> accumulate_dense(ImatrixSite site,
                                uint32_t layer_idx,
                                const float* data,
                                uint32_t rows,
                                uint32_t cols) {
    if (!initialized_) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "HessianCapture::accumulate_dense: not initialized");
    }
    if (!wants_layer(layer_idx)) return Result<void>::Ok();
    CovAccumulator* acc = dense_site_acc(site, layer_idx - l_begin_);
    if (acc == nullptr || acc->cols == 0u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "HessianCapture::accumulate_dense: site inactive for layer type");
    }
    if (acc->cols != cols) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "HessianCapture::accumulate_dense: column count mismatch");
    }
    if (rows == 0u) return Result<void>::Ok();
    if (data == nullptr) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "HessianCapture::accumulate_dense: null data pointer");
    }
    accumulate_into(*acc, data, rows, cols);
    return Result<void>::Ok();
  }

  Result<void> accumulate_hc_up(bool is_ffn,
                                uint32_t layer_idx,
                                const float* lo_data,
                                uint32_t rows,
                                uint32_t cols) {
    if (!initialized_ || hc_lowrank_ == 0u || !wants_layer(layer_idx)) {
      return Result<void>::Ok();
    }
    auto& wl = window_layers_[layer_idx - l_begin_];
    CovAccumulator& acc = is_ffn ? wl.hc_ffn_up_in : wl.hc_attn_up_in;
    if (acc.cols != cols) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "HessianCapture::accumulate_hc_up: column count mismatch");
    }
    if (rows == 0u) return Result<void>::Ok();
    if (lo_data == nullptr) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "HessianCapture::accumulate_hc_up: null data pointer");
    }
    accumulate_into(acc, lo_data, rows, cols);
    return Result<void>::Ok();
  }

  /// Streams `(x_fp16[hidden_size], expert_ids_u16[top_k])` records for routed MoE experts
  /// straight to `<out_dir>/blk.<l>.mlp_routed.ajmr.tmp` with O(1) (`< 2 MiB`) host RAM.
  Result<void> accumulate_routed_moe(uint32_t layer_idx,
                                     const float* mlp_in,
                                     const uint32_t* expert_ids,
                                     uint32_t rows,
                                     uint32_t cols,
                                     uint32_t top_k) {
    if (!initialized_ || num_experts_ == 0u || top_k_ == 0u || !wants_layer(layer_idx)) {
      return Result<void>::Ok();
    }
    if (cols != hidden_size_ || top_k != top_k_) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "HessianCapture::accumulate_routed_moe: geometry mismatch");
    }
    if (rows == 0u) return Result<void>::Ok();
    if (mlp_in == nullptr || expert_ids == nullptr) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "HessianCapture::accumulate_routed_moe: null buffer");
    }

    auto& wl = window_layers_[layer_idx - l_begin_];
    if (wl.routed_tokens_written >= max_routed_tokens_) return Result<void>::Ok();

    if (wl.routed_fp == nullptr) {
      wl.routed_tmp_path =
          (std::filesystem::path(out_dir_) /
           ("blk." + std::to_string(layer_idx) + ".mlp_routed.ajmr.tmp"))
              .string();
      wl.routed_fp = std::fopen(wl.routed_tmp_path.c_str(), "wb");
      if (wl.routed_fp == nullptr) {
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "HessianCapture: failed to open " + wl.routed_tmp_path);
      }
      const auto hdr = make_ajmr_header(layer_idx, 0ULL);
      if (std::fwrite(hdr.data(), 1, hdr.size(), wl.routed_fp) != hdr.size()) {
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "HessianCapture: failed writing AJMR header");
      }
    }

    const size_t rec_u16 = static_cast<size_t>(cols) + top_k;
    if (routed_rec_scratch_.size() < rec_u16) routed_rec_scratch_.resize(rec_u16);

    for (uint32_t r = 0u; r < rows && wl.routed_tokens_written < max_routed_tokens_; ++r) {
      const float* xr = mlp_in + static_cast<size_t>(r) * cols;
      bool finite = true;
      for (uint32_t c = 0u; c < cols; ++c) {
        if (!std::isfinite(xr[c])) {
          finite = false;
          break;
        }
      }
      if (!finite) {
        skipped_nonfinite_ += cols;
        continue;
      }
      for (uint32_t c = 0u; c < cols; ++c) {
        routed_rec_scratch_[c] = detail::hc_f32_to_fp16(xr[c]);
      }
      const uint32_t* eids = expert_ids + static_cast<size_t>(r) * top_k;
      for (uint32_t s = 0u; s < top_k; ++s) {
        const uint32_t eid = eids[s];
        routed_rec_scratch_[cols + s] =
            (eid < num_experts_ && eid < 0xFFFFu) ? static_cast<uint16_t>(eid) : 0xFFFFu;
      }
      if (std::fwrite(routed_rec_scratch_.data(), sizeof(uint16_t), rec_u16, wl.routed_fp) !=
          rec_u16) {
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "HessianCapture: failed writing AJMR record");
      }
      ++wl.routed_tokens_written;
    }
    return Result<void>::Ok();
  }

  /// Atomically saves `<out_dir>/blk.<l>.dense.ajhs` and finalizes `<out_dir>/blk.<l>.mlp_routed.ajmr`
  /// for all layers in the active window `[l_begin, l_end)`, then releases the window's FP64 RAM.
  Result<void> finalize_window() {
    if (!initialized_) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "HessianCapture::finalize_window: not initialized");
    }
    namespace fs = std::filesystem;
    bool any_written = false;
    for (auto& wl : window_layers_) {
      // 1. Finalize routed MoE stream if opened.
      if (wl.routed_fp != nullptr) {
        if (std::fseek(wl.routed_fp, 0L, SEEK_SET) != 0) {
          close_routed_files();
          return Result<void>::Err(ErrorCode::IO_ERROR, "HessianCapture: fseek failed on AJMR");
        }
        const auto hdr = make_ajmr_header(wl.layer_idx, wl.routed_tokens_written);
        if (std::fwrite(hdr.data(), 1, hdr.size(), wl.routed_fp) != hdr.size() ||
            std::fflush(wl.routed_fp) != 0) {
          close_routed_files();
          return Result<void>::Err(ErrorCode::IO_ERROR, "HessianCapture: flush failed on AJMR");
        }
        std::fclose(wl.routed_fp);
        wl.routed_fp = nullptr;
        const fs::path final_p =
            fs::path(out_dir_) / ("blk." + std::to_string(wl.layer_idx) + ".mlp_routed.ajmr");
        std::error_code ec;
        fs::rename(wl.routed_tmp_path, final_p, ec);
        if (ec) {
          std::error_code rm_ec;
          fs::remove(wl.routed_tmp_path, rm_ec);
          return Result<void>::Err(ErrorCode::IO_ERROR,
                                   "HessianCapture: rename failed for AJMR: " + ec.message());
        }
        any_written = true;
      }

      // 2. Write `blk.<l>.dense.ajhs` atomically.
      struct NamedAcc {
        std::string name;
        const CovAccumulator* acc = nullptr;
      };
      const std::string pfx = "blk." + std::to_string(wl.layer_idx) + ".";
      std::vector<NamedAcc> entries;
      if (wl.attn_in.row_count > 0ULL) entries.push_back({pfx + "attn_in", &wl.attn_in});
      if (!wl.is_qsa && wl.dn_ssm_out_in.row_count > 0ULL) {
        entries.push_back({pfx + "ssm_out.weight", &wl.dn_ssm_out_in});
      }
      if (wl.is_qsa && wl.qsa_attn_out_in.row_count > 0ULL) {
        entries.push_back({pfx + "attn_output.weight", &wl.qsa_attn_out_in});
      }
      if (wl.mlp_in.row_count > 0ULL) entries.push_back({pfx + "mlp_in", &wl.mlp_in});
      if (wl.shexp_down_in.row_count > 0ULL) {
        entries.push_back({pfx + "ffn_down_shexp.weight", &wl.shexp_down_in});
      }
      if (wl.hc_attn_up_in.row_count > 0ULL) {
        entries.push_back({pfx + "hc_attn_up.weight", &wl.hc_attn_up_in});
      }
      if (wl.hc_ffn_up_in.row_count > 0ULL) {
        entries.push_back({pfx + "hc_ffn_up.weight", &wl.hc_ffn_up_in});
      }
      if (entries.empty()) continue;

      const fs::path final_ajhs =
          fs::path(out_dir_) / ("blk." + std::to_string(wl.layer_idx) + ".dense.ajhs");
      const fs::path tmp_ajhs = fs::path(final_ajhs.string() + ".tmp");
      std::FILE* fp = std::fopen(tmp_ajhs.string().c_str(), "wb");
      if (fp == nullptr) {
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "HessianCapture: failed to open " + tmp_ajhs.string());
      }
      uint8_t file_hdr[16]{};
      std::memcpy(file_hdr, kAjhsMagic, 8);
      detail::write_le32(file_hdr + 8, static_cast<uint32_t>(entries.size()));
      detail::write_le32(file_hdr + 12, 0u);
      bool ok_io = (std::fwrite(file_hdr, 1, sizeof(file_hdr), fp) == sizeof(file_hdr));

      for (const auto& en : entries) {
        if (!ok_io) break;
        const uint32_t nlen = static_cast<uint32_t>(en.name.size());
        uint8_t ehdr[20]{};
        detail::write_le32(ehdr + 0, nlen);
        ok_io = ok_io && (std::fwrite(ehdr, 1, 4, fp) == 4);
        ok_io = ok_io && (std::fwrite(en.name.data(), 1, nlen, fp) == nlen);
        detail::write_le32(ehdr + 0, en.acc->cols);
        detail::write_le32(ehdr + 4, 1u);  // flags bit 0: packed upper-tri FP64 sum
        detail::write_le64(ehdr + 8, en.acc->row_count);
        ok_io = ok_io && (std::fwrite(ehdr, 1, 16, fp) == 16);
        const size_t n_doubles = en.acc->upper_tri.size();
        ok_io = ok_io &&
                (std::fwrite(en.acc->upper_tri.data(), sizeof(double), n_doubles, fp) == n_doubles);
      }
      ok_io = ok_io && (std::fflush(fp) == 0);
      std::fclose(fp);
      if (!ok_io) {
        std::error_code rm_ec;
        fs::remove(tmp_ajhs, rm_ec);
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "HessianCapture: write failed on " + tmp_ajhs.string());
      }
      std::error_code ec;
      fs::rename(tmp_ajhs, final_ajhs, ec);
      if (ec) {
        std::error_code rm_ec;
        fs::remove(tmp_ajhs, rm_ec);
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "HessianCapture: rename failed for " + final_ajhs.string());
      }
      any_written = true;
    }

    // Release FP64 accumulator vectors immediately so the next window never overlaps in RAM!
    window_layers_.clear();
    window_layers_.shrink_to_fit();
    allocated_ram_bytes_ = 0ULL;
    initialized_ = false;

    if (!any_written) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "HessianCapture::finalize_window: zero activation rows captured");
    }
    return Result<void>::Ok();
  }

  /// Extracts a full `[cols, cols]` mean covariance `H = S / row_count` before `finalize_window()`.
  Result<std::vector<double>> mean_covariance(ImatrixSite site, uint32_t layer_idx) const {
    if (!initialized_ || !wants_layer(layer_idx)) {
      return Result<std::vector<double>>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "HessianCapture::mean_covariance: layer not active");
    }
    const CovAccumulator* acc = dense_site_acc_const(site, layer_idx - l_begin_);
    if (acc == nullptr || acc->cols == 0u || acc->row_count == 0ULL) {
      return Result<std::vector<double>>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "HessianCapture::mean_covariance: empty site");
    }
    const uint32_t K = acc->cols;
    std::vector<double> h(static_cast<size_t>(K) * K, 0.0);
    const double inv_n = 1.0 / static_cast<double>(acc->row_count);
    for (uint32_t i = 0u; i < K; ++i) {
      const double* ui = acc->upper_tri.data() + detail::upper_tri_row_offset(i, K) - i;
      for (uint32_t j = i; j < K; ++j) {
        const double v = ui[j] * inv_n;
        h[static_cast<size_t>(i) * K + j] = v;
        h[static_cast<size_t>(j) * K + i] = v;
      }
    }
    return Result<std::vector<double>>::Ok(std::move(h));
  }

 private:
  struct CovAccumulator {
    uint32_t cols = 0u;
    uint64_t row_count = 0ULL;
    std::vector<double> upper_tri;

    void init(uint32_t c) {
      cols = c;
      row_count = 0ULL;
      upper_tri.assign(static_cast<size_t>(detail::upper_tri_count(c)), 0.0);
    }
  };

  struct WindowLayer {
    uint32_t layer_idx = 0u;
    bool is_qsa = false;
    CovAccumulator attn_in;
    CovAccumulator dn_ssm_out_in;
    CovAccumulator qsa_attn_out_in;
    CovAccumulator mlp_in;
    CovAccumulator shexp_down_in;
    CovAccumulator hc_attn_up_in;
    CovAccumulator hc_ffn_up_in;
    std::FILE* routed_fp = nullptr;
    std::string routed_tmp_path;
    uint64_t routed_tokens_written = 0ULL;
  };

  std::array<uint8_t, 32> make_ajmr_header(uint32_t layer_idx, uint64_t num_tokens) const noexcept {
    std::array<uint8_t, 32> hdr{};
    std::memcpy(hdr.data(), kAjmrMagic, 8);
    detail::write_le32(hdr.data() + 8, layer_idx);
    detail::write_le32(hdr.data() + 12, hidden_size_);
    detail::write_le32(hdr.data() + 16, num_experts_);
    detail::write_le32(hdr.data() + 20, top_k_);
    detail::write_le64(hdr.data() + 24, num_tokens);
    return hdr;
  }

  void close_routed_files() noexcept {
    for (auto& wl : window_layers_) {
      if (wl.routed_fp != nullptr) {
        std::fclose(wl.routed_fp);
        wl.routed_fp = nullptr;
        std::error_code ec;
        std::filesystem::remove(wl.routed_tmp_path, ec);
      }
    }
  }

  CovAccumulator* dense_site_acc(ImatrixSite site, uint32_t rel_idx) noexcept {
    auto& wl = window_layers_[rel_idx];
    switch (site) {
      case ImatrixSite::kAttnIn:
        return &wl.attn_in;
      case ImatrixSite::kDnSsmOutIn:
        return wl.is_qsa ? nullptr : &wl.dn_ssm_out_in;
      case ImatrixSite::kQsaAttnOutIn:
        return wl.is_qsa ? &wl.qsa_attn_out_in : nullptr;
      case ImatrixSite::kMlpIn:
        return &wl.mlp_in;
      case ImatrixSite::kShexpDownIn:
        return &wl.shexp_down_in;
    }
    return nullptr;
  }

  const CovAccumulator* dense_site_acc_const(ImatrixSite site, uint32_t rel_idx) const noexcept {
    const auto& wl = window_layers_[rel_idx];
    switch (site) {
      case ImatrixSite::kAttnIn:
        return &wl.attn_in;
      case ImatrixSite::kDnSsmOutIn:
        return wl.is_qsa ? nullptr : &wl.dn_ssm_out_in;
      case ImatrixSite::kQsaAttnOutIn:
        return wl.is_qsa ? &wl.qsa_attn_out_in : nullptr;
      case ImatrixSite::kMlpIn:
        return &wl.mlp_in;
      case ImatrixSite::kShexpDownIn:
        return &wl.shexp_down_in;
    }
    return nullptr;
  }

  void accumulate_into(CovAccumulator& acc, const float* data, uint32_t rows, uint32_t cols) {
    const size_t max_elems = static_cast<size_t>(rows) * cols;
    if (finite_row_scratch_.size() < max_elems) finite_row_scratch_.resize(max_elems);
    uint32_t valid_rows = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
      const float* src_row = data + static_cast<size_t>(r) * cols;
      bool ok = true;
      for (uint32_t c = 0u; c < cols; ++c) {
        if (!std::isfinite(src_row[c])) {
          ok = false;
          break;
        }
      }
      if (!ok) {
        skipped_nonfinite_ += cols;
        continue;
      }
      std::memcpy(finite_row_scratch_.data() + static_cast<size_t>(valid_rows) * cols, src_row,
                  cols * sizeof(float));
      ++valid_rows;
    }
    if (valid_rows == 0u) return;
    detail::accumulate_upper_tri_syrk_f64(finite_row_scratch_.data(), valid_rows, cols,
                                          acc.upper_tri.data());
    acc.row_count += valid_rows;
  }

  bool initialized_ = false;
  std::string out_dir_;
  uint32_t num_layers_ = 0u;
  uint32_t l_begin_ = 0u;
  uint32_t l_end_ = 0u;
  uint32_t hidden_size_ = 0u;
  uint32_t dn_vdim_ = 0u;
  uint32_t qsa_qdim_ = 0u;
  uint32_t sh_inter_ = 0u;
  uint32_t hc_lowrank_ = 0u;
  uint32_t num_experts_ = 0u;
  uint32_t top_k_ = 0u;
  uint64_t max_routed_tokens_ = kDefaultMaxRoutedTokensPerLayer;
  uint64_t allocated_ram_bytes_ = 0ULL;
  uint64_t skipped_nonfinite_ = 0ULL;
  std::vector<WindowLayer> window_layers_;
  std::vector<float> finite_row_scratch_;
  std::vector<uint16_t> routed_rec_scratch_;
};

/// Disk-streaming raw `.npy` activation writer for `xt_probe.py --acts <dir>`
/// (`--dump-acts <dir> --acts-layers 10,11`).
/// Streams standard NumPy v1.0 `<f4` `[tokens, K]` arrays straight to disk (`< 32 MiB` host RAM)
/// and automatically un-permutes DeltaNet `ssm_out` inputs from ARCJet runtime V-head order back
/// to HuggingFace safetensors `[num_k_heads, reps, head_v_dim]` order!
class ActsDumpCapture {
 public:
  ActsDumpCapture() = default;
  ~ActsDumpCapture() { abort_streams(); }

  ActsDumpCapture(const ActsDumpCapture&) = delete;
  ActsDumpCapture& operator=(const ActsDumpCapture&) = delete;

  Result<void> init(const std::string& out_dir,
                    const std::vector<uint32_t>& active_layers,
                    uint32_t num_layers,
                    uint32_t hidden_size,
                    uint32_t dn_num_k_heads,
                    uint32_t dn_num_v_heads,
                    uint32_t dn_head_v_dim,
                    uint32_t qsa_qdim,
                    uint32_t sh_inter,
                    uint32_t moe_inter,
                    uint32_t hc_count,
                    uint32_t hc_lowrank,
                    const std::vector<bool>& layer_is_qsa,
                    uint64_t max_tokens = kDefaultMaxActsDumpTokens) {
    abort_streams();
    initialized_ = false;
    if (out_dir.empty() || active_layers.empty() || num_layers == 0u || hidden_size == 0u ||
        layer_is_qsa.size() != static_cast<size_t>(num_layers)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ActsDumpCapture::init: invalid arguments");
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(out_dir, ec);
    if (ec) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "ActsDumpCapture::init: create_directories failed: " + ec.message());
    }

    out_dir_ = out_dir;
    num_layers_ = num_layers;
    hidden_size_ = hidden_size;
    dn_num_k_heads_ = dn_num_k_heads;
    dn_num_v_heads_ = dn_num_v_heads;
    dn_head_v_dim_ = dn_head_v_dim;
    qsa_qdim_ = qsa_qdim;
    sh_inter_ = sh_inter;
    moe_inter_ = moe_inter;
    hc_count_ = hc_count;
    hc_lowrank_ = hc_lowrank;
    layer_is_qsa_ = layer_is_qsa;
    max_tokens_ = std::max<uint64_t>(1ULL, max_tokens);
    layer_mask_.assign(num_layers, false);
    exp0_weights_.assign(num_layers, {});
    for (uint32_t l : active_layers) {
      if (l >= num_layers) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "ActsDumpCapture::init: layer index out of range");
      }
      layer_mask_[l] = true;
    }
    initialized_ = true;
    return Result<void>::Ok();
  }

  /// Registers dequantized expert-0 `(w_gate0, w_up0)` (`[moe_inter, hidden_size]`) for layer `l`
  /// so `accumulate_routed_expert0` automatically emits `L<l>_exp0_down.npy` and
  /// `L<l>_exp0_down.pool.npy` (`SiLU(w_gate0 * x) * (w_up0 * x)`) when `exp0_down_rows == nullptr`.
  Result<void> set_layer_expert0_gate_up(uint32_t l,
                                         std::vector<float> w_gate0,
                                         std::vector<float> w_up0) {
    if (!initialized_ || l >= num_layers_ || moe_inter_ == 0u || hidden_size_ == 0u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ActsDumpCapture::set_layer_expert0_gate_up: invalid layer/geometry");
    }
    const size_t want = static_cast<size_t>(moe_inter_) * hidden_size_;
    if (w_gate0.size() != want || w_up0.size() != want) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ActsDumpCapture::set_layer_expert0_gate_up: weight size mismatch");
    }
    exp0_weights_[l].gate = std::move(w_gate0);
    exp0_weights_[l].up = std::move(w_up0);
    return Result<void>::Ok();
  }

  /// Preloads & dequantizes expert-0 `(gate, up)` weights in natural input basis for all
  /// `active_layers` from an `.arcjet` container (inverting `header_flags::kHadamardW4` when
  /// present on `W4_XE` weights). Returns an explicit error if open or dequant fails.
  Result<void> preload_expert0_from_arcjet(const std::string& model_path,
                                           const std::vector<uint32_t>& active_layers,
                                           uint32_t moe_intermediate_size) {
    if (!initialized_) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ActsDumpCapture::preload_expert0_from_arcjet: not initialized");
    }
    if (moe_intermediate_size == 0u || active_layers.empty()) return Result<void>::Ok();

    arcjet::pack::ArcjetReader rd_exp0;
    auto open_r = rd_exp0.open(model_path);
    if (!open_r.ok()) {
      return Result<void>::Err(
          open_r.error(),
          "failed opening '" + model_path + "' for expert-0 gate/up preload: " + open_r.message());
    }
    const bool hadamard_w4 =
        (rd_exp0.header().flags & arcjet::header_flags::kHadamardW4) != 0u;

    auto load_exp0_slice = [&](const std::string& tname,
                               std::vector<float>& out) -> Result<void> {
      const auto* td = rd_exp0.find_tensor(tname);
      if (td == nullptr || td->ndim != 3 || td->shape[0] == 0ULL ||
          (td->byte_size % td->shape[0]) != 0ULL) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "missing or invalid 3D expert tensor '" + tname + "' in " +
                                     model_path);
      }
      const uint64_t R = td->shape[1];
      const uint64_t C = td->shape[2];
      if (R != moe_intermediate_size || C != hidden_size_) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "expert-0 shape mismatch on '" + tname + "' in " + model_path);
      }
      const uint32_t tidx = static_cast<uint32_t>(td - rd_exp0.tensors().data());
      const uint64_t exp_bytes = td->byte_size / td->shape[0];
      const auto dt = static_cast<arcjet::ArcjetDType>(td->dtype);
      std::vector<uint8_t> raw(static_cast<size_t>(exp_bytes));
      auto rr = rd_exp0.read_tensor_slice(tidx, 0ULL, raw.data(), raw.size());
      if (!rr.ok()) return rr;

      bool has_zp = false;
      const uint64_t gs = (td->quant_group_size == 0u) ? 32ULL : td->quant_group_size;
      if (dt == arcjet::ArcjetDType::W4_XE) {
        const uint64_t nb_cnt = (R + 7ULL) / 8ULL;
        const uint64_t kp = ((C + gs - 1ULL) / gs) * gs;
        const uint64_t sym_bytes = nb_cnt * ((kp / 32ULL) * 128ULL + (kp / gs) * 16ULL);
        has_zp = (exp_bytes > sym_bytes);
      } else if (dt == arcjet::ArcjetDType::W6_XE || dt == arcjet::ArcjetDType::W5_XE) {
        has_zp = (td->reserved & arcjet::pack::kTensorFlagHasZeroPoint) != 0u;
      }

      const bool undo_had = (hadamard_w4 && dt == arcjet::ArcjetDType::W4_XE);
      const uint64_t deq_C = undo_had ? arcjet::pack::align_up(C, gs) : C;
      out.resize(static_cast<size_t>(R * deq_C));
      if (!arcjet::cpu::dequant_matrix(dt, raw.data(), out.data(), R, deq_C,
                                       td->quant_group_size, has_zp)) {
        return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                                 "failed dequantizing expert-0 slice of '" + tname + "'");
      }
      if (undo_had) {
        for (uint64_t row = 0; row < R; ++row) {
          float* rp = out.data() + static_cast<size_t>(row * deq_C);
          for (uint64_t b = 0; b + 32ULL <= deq_C; b += 32ULL) {
            detail::hc_fwht32_inplace(rp + b);
          }
        }
        if (deq_C != C) {
          std::vector<float> trimmed(static_cast<size_t>(R * C));
          for (uint64_t row = 0; row < R; ++row) {
            std::memcpy(trimmed.data() + static_cast<size_t>(row * C),
                        out.data() + static_cast<size_t>(row * deq_C),
                        static_cast<size_t>(C) * sizeof(float));
          }
          out.swap(trimmed);
        }
      }
      return Result<void>::Ok();
    };

    for (uint32_t l : active_layers) {
      const std::string pfx = "blk." + std::to_string(l) + ".";
      std::vector<float> wg0, wu0;
      auto gr = load_exp0_slice(pfx + "ffn_gate_exps.weight", wg0);
      if (!gr.ok()) return gr;
      auto ur = load_exp0_slice(pfx + "ffn_up_exps.weight", wu0);
      if (!ur.ok()) return ur;
      auto sr = set_layer_expert0_gate_up(l, std::move(wg0), std::move(wu0));
      if (!sr.ok()) return sr;
    }
    return Result<void>::Ok();
  }

  bool is_initialized() const noexcept { return initialized_; }
  bool wants_layer(uint32_t l) const noexcept {
    return initialized_ && l < layer_mask_.size() && layer_mask_[l];
  }
  size_t files_written() const noexcept { return finalized_files_; }

  /// Un-permutes one `[rows, dn_vdim]` DeltaNet activation slice from ARCJet runtime V-head order
  /// (`new_head = rep * num_k_heads + kh`) back to HF safetensors order (`old_head = kh * reps + rep`).
  static void unpermute_dn_vheads_to_hf(const float* runtime_in,
                                        float* hf_out,
                                        uint32_t rows,
                                        uint32_t num_k_heads,
                                        uint32_t num_v_heads,
                                        uint32_t head_v_dim) noexcept {
    const uint32_t vdim = num_v_heads * head_v_dim;
    if (num_k_heads == 0u || num_v_heads == 0u || head_v_dim == 0u ||
        (num_v_heads % num_k_heads) != 0u) {
      std::memcpy(hf_out, runtime_in, static_cast<size_t>(rows) * vdim * sizeof(float));
      return;
    }
    const uint32_t reps = num_v_heads / num_k_heads;
    for (uint32_t r = 0u; r < rows; ++r) {
      const float* src = runtime_in + static_cast<size_t>(r) * vdim;
      float* dst = hf_out + static_cast<size_t>(r) * vdim;
      for (uint32_t kh = 0u; kh < num_k_heads; ++kh) {
        for (uint32_t rep = 0u; rep < reps; ++rep) {
          const uint32_t hf_head = kh * reps + rep;
          const uint32_t rt_head = rep * num_k_heads + kh;
          std::memcpy(dst + static_cast<size_t>(hf_head) * head_v_dim,
                      src + static_cast<size_t>(rt_head) * head_v_dim,
                      head_v_dim * sizeof(float));
        }
      }
    }
  }

  Result<void> accumulate_dense(ImatrixSite site,
                                uint32_t l,
                                const float* data,
                                uint32_t rows,
                                uint32_t cols) {
    if (!wants_layer(l) || rows == 0u) return Result<void>::Ok();
    if (data == nullptr) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ActsDumpCapture::accumulate_dense: null data");
    }
    const std::string pfx = "L" + std::to_string(l) + "_";
    const bool is_qsa = layer_is_qsa_[l];

    if (site == ImatrixSite::kAttnIn) {
      if (!is_qsa) {
        auto r = append_npy_rows(pfx + "attn_qkv", data, rows, cols, max_tokens_);
        if (!r.ok()) return r;
        return append_npy_rows(pfx + "attn_gate", data, rows, cols, max_tokens_);
      }
      auto r = append_npy_rows(pfx + "attn_q", data, rows, cols, max_tokens_);
      if (!r.ok()) return r;
      r = append_npy_rows(pfx + "attn_k", data, rows, cols, max_tokens_);
      if (!r.ok()) return r;
      return append_npy_rows(pfx + "attn_v", data, rows, cols, max_tokens_);
    }
    if (site == ImatrixSite::kDnSsmOutIn && !is_qsa) {
      const uint32_t vdim = dn_num_v_heads_ * dn_head_v_dim_;
      if (cols == vdim && dn_num_k_heads_ > 0u) {
        unperm_scratch_.resize(static_cast<size_t>(rows) * cols);
        unpermute_dn_vheads_to_hf(data, unperm_scratch_.data(), rows, dn_num_k_heads_,
                                  dn_num_v_heads_, dn_head_v_dim_);
        return append_npy_rows(pfx + "ssm_out", unperm_scratch_.data(), rows, cols, max_tokens_);
      }
      return append_npy_rows(pfx + "ssm_out", data, rows, cols, max_tokens_);
    }
    if (site == ImatrixSite::kQsaAttnOutIn && is_qsa) {
      return append_npy_rows(pfx + "attn_o", data, rows, cols, max_tokens_);
    }
    if (site == ImatrixSite::kMlpIn) {
      auto r = append_npy_rows(pfx + "sh_gate", data, rows, cols, max_tokens_);
      if (!r.ok()) return r;
      r = append_npy_rows(pfx + "sh_up", data, rows, cols, max_tokens_);
      if (!r.ok()) return r;
      r = append_npy_rows(pfx + "exp0_gate.pool", data, rows, cols, max_tokens_);
      if (!r.ok()) return r;
      return append_npy_rows(pfx + "exp0_up.pool", data, rows, cols, max_tokens_);
    }
    if (site == ImatrixSite::kShexpDownIn) {
      return append_npy_rows(pfx + "sh_down", data, rows, cols, max_tokens_);
    }
    return Result<void>::Ok();
  }

  Result<void> accumulate_hc(bool is_ffn,
                             uint32_t l,
                             const float* x_norm,
                             uint32_t flat_cols,
                             const float* lo,
                             uint32_t lo_cols,
                             uint32_t rows) {
    if (!wants_layer(l) || rows == 0u) return Result<void>::Ok();
    const std::string pfx = "L" + std::to_string(l) + (is_ffn ? "_mhc_" : "_hc_");
    if (x_norm != nullptr && flat_cols > 0u) {
      // Bound 8192-wide hc_down dumps to <= 8192 tokens so xt_probe.py stays <= 2.5 GiB RSS on NAS.
      const uint64_t cap = std::min<uint64_t>(max_tokens_, 8192ULL);
      auto r = append_npy_rows(pfx + "down", x_norm, rows, flat_cols, cap);
      if (!r.ok()) return r;
    }
    if (lo != nullptr && lo_cols > 0u) {
      auto r = append_npy_rows(pfx + "up", lo, rows, lo_cols, max_tokens_);
      if (!r.ok()) return r;
    }
    return Result<void>::Ok();
  }

  /// Appends routed expert-0 `gate`/`up` inputs (`[N_e0, hidden_size]`) and optional precomputed
  /// `down` inputs (`[N_e0, moe_inter]` + `[N_pool, moe_inter]` `.pool`).
  Result<void> accumulate_routed_expert0(uint32_t l,
                                         const float* mlp_in,
                                         const uint32_t* expert_ids,
                                         uint32_t rows,
                                         uint32_t hidden_cols,
                                         uint32_t top_k,
                                         const float* exp0_down_rows = nullptr,
                                         uint32_t exp0_down_count = 0u,
                                         const float* pool_down_rows = nullptr,
                                         uint32_t pool_down_count = 0u,
                                         uint32_t moe_inter_cols = 0u) {
    if (!wants_layer(l) || rows == 0u) return Result<void>::Ok();
    const std::string pfx = "L" + std::to_string(l) + "_";
    if (mlp_in != nullptr && expert_ids != nullptr && hidden_cols > 0u && top_k > 0u) {
      const bool auto_down =
          (exp0_down_rows == nullptr && pool_down_rows == nullptr && l < exp0_weights_.size() &&
           !exp0_weights_[l].gate.empty() && hidden_cols == hidden_size_ && moe_inter_ > 0u);
      if (auto_down && exp0_down_scratch_.size() < moe_inter_) {
        exp0_down_scratch_.resize(moe_inter_);
      }
      auto eval_exp0_swiglu = [&](const float* xr) {
        const float* wg = exp0_weights_[l].gate.data();
        const float* wu = exp0_weights_[l].up.data();
        for (uint32_t i = 0u; i < moe_inter_; ++i) {
          const float* gi = wg + static_cast<size_t>(i) * hidden_cols;
          const float* ui = wu + static_cast<size_t>(i) * hidden_cols;
          double gv = 0.0;
          double uv = 0.0;
          for (uint32_t c = 0u; c < hidden_cols; ++c) {
            const double xc = static_cast<double>(xr[c]);
            gv += static_cast<double>(gi[c]) * xc;
            uv += static_cast<double>(ui[c]) * xc;
          }
          exp0_down_scratch_[i] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
        }
      };

      for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t* eids = expert_ids + static_cast<size_t>(r) * top_k;
        const float* xr = mlp_in + static_cast<size_t>(r) * hidden_cols;
        bool routed_to_0 = false;
        for (uint32_t s = 0u; s < top_k; ++s) {
          if (eids[s] == 0u) {
            routed_to_0 = true;
            break;
          }
        }
        if (routed_to_0) {
          auto ar = append_npy_rows(pfx + "exp0_gate", xr, 1u, hidden_cols, max_tokens_);
          if (!ar.ok()) return ar;
          ar = append_npy_rows(pfx + "exp0_up", xr, 1u, hidden_cols, max_tokens_);
          if (!ar.ok()) return ar;
          if (auto_down) {
            eval_exp0_swiglu(xr);
            ar = append_npy_rows(pfx + "exp0_down", exp0_down_scratch_.data(), 1u, moe_inter_,
                                 max_tokens_);
            if (!ar.ok()) return ar;
          }
        }
        if (auto_down) {
          // Sample 1-in-4 layer tokens for `exp0_down.pool.npy` (up to 4096 rows) so CPU SwiGLU
          // stays fast (< 0.5 s total) while providing an unbiased layer-wide shrinkage pool!
          auto& seen = exp0_weights_[l].pool_seen;
          if (((seen++) & 3ULL) == 0ULL) {
            const NpyStream* pst = find_stream(pfx + "exp0_down.pool");
            if (pst == nullptr || pst->rows_written < std::min<uint64_t>(max_tokens_, 4096ULL)) {
              eval_exp0_swiglu(xr);
              auto ar = append_npy_rows(pfx + "exp0_down.pool", exp0_down_scratch_.data(), 1u,
                                        moe_inter_, std::min<uint64_t>(max_tokens_, 4096ULL));
              if (!ar.ok()) return ar;
            }
          }
        }
      }
    }
    if (exp0_down_rows != nullptr && exp0_down_count > 0u && moe_inter_cols > 0u) {
      auto ar = append_npy_rows(pfx + "exp0_down", exp0_down_rows, exp0_down_count, moe_inter_cols,
                                max_tokens_);
      if (!ar.ok()) return ar;
    }
    if (pool_down_rows != nullptr && pool_down_count > 0u && moe_inter_cols > 0u) {
      auto ar = append_npy_rows(pfx + "exp0_down.pool", pool_down_rows, pool_down_count,
                                moe_inter_cols, max_tokens_);
      if (!ar.ok()) return ar;
    }
    return Result<void>::Ok();
  }

  Result<void> finalize() {
    if (!initialized_) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ActsDumpCapture::finalize: not initialized");
    }
    namespace fs = std::filesystem;
    finalized_files_ = 0u;
    for (auto& st : streams_) {
      if (st.fp == nullptr) continue;
      if (st.rows_written == 0ULL) {
        std::fclose(st.fp);
        st.fp = nullptr;
        std::error_code rm_ec;
        fs::remove(st.tmp_path, rm_ec);
        continue;
      }
      const auto hdr = detail::make_npy_f32_2d_header(st.rows_written, st.cols);
      if (std::fseek(st.fp, 0L, SEEK_SET) != 0 ||
          std::fwrite(hdr.data(), 1, hdr.size(), st.fp) != hdr.size() ||
          std::fflush(st.fp) != 0) {
        abort_streams();
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "ActsDumpCapture: failed patching .npy header for " + st.stem);
      }
      std::fclose(st.fp);
      st.fp = nullptr;
      std::error_code ec;
      fs::rename(st.tmp_path, st.final_path, ec);
      if (ec) {
        abort_streams();
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "ActsDumpCapture: rename failed for " + st.final_path);
      }
      ++finalized_files_;
    }
    streams_.clear();
    initialized_ = false;
    if (finalized_files_ == 0u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ActsDumpCapture::finalize: zero activation rows captured");
    }
    return Result<void>::Ok();
  }

 private:
  struct NpyStream {
    std::string stem;
    std::string tmp_path;
    std::string final_path;
    std::FILE* fp = nullptr;
    uint32_t cols = 0u;
    uint64_t rows_written = 0ULL;
  };

  void abort_streams() noexcept {
    for (auto& st : streams_) {
      if (st.fp != nullptr) {
        std::fclose(st.fp);
        st.fp = nullptr;
      }
      if (!st.tmp_path.empty()) {
        std::error_code ec;
        std::filesystem::remove(st.tmp_path, ec);
      }
    }
    streams_.clear();
  }

  const NpyStream* find_stream(const std::string& stem) const noexcept {
    for (const auto& st : streams_) {
      if (st.stem == stem) return &st;
    }
    return nullptr;
  }

  NpyStream* get_or_open_stream(const std::string& stem, uint32_t cols) {
    for (auto& st : streams_) {
      if (st.stem == stem) return &st;
    }
    namespace fs = std::filesystem;
    NpyStream ns;
    ns.stem = stem;
    ns.final_path = (fs::path(out_dir_) / (stem + ".npy")).string();
    ns.tmp_path = ns.final_path + ".tmp";
    ns.cols = cols;
    ns.fp = std::fopen(ns.tmp_path.c_str(), "wb");
    if (ns.fp == nullptr) return nullptr;
    const auto hdr = detail::make_npy_f32_2d_header(0ULL, cols);
    if (std::fwrite(hdr.data(), 1, hdr.size(), ns.fp) != hdr.size()) {
      std::fclose(ns.fp);
      std::error_code ec;
      fs::remove(ns.tmp_path, ec);
      return nullptr;
    }
    streams_.push_back(std::move(ns));
    return &streams_.back();
  }

  Result<void> append_npy_rows(const std::string& stem,
                               const float* data,
                               uint32_t rows,
                               uint32_t cols,
                               uint64_t cap_rows) {
    NpyStream* st = get_or_open_stream(stem, cols);
    if (st == nullptr) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "ActsDumpCapture: failed opening stream for " + stem);
    }
    if (st->cols != cols) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ActsDumpCapture: column mismatch on stream " + stem);
    }
    for (uint32_t r = 0u; r < rows && st->rows_written < cap_rows; ++r) {
      const float* row = data + static_cast<size_t>(r) * cols;
      bool finite = true;
      for (uint32_t c = 0u; c < cols; ++c) {
        if (!std::isfinite(row[c])) {
          finite = false;
          break;
        }
      }
      if (!finite) continue;
      if (std::fwrite(row, sizeof(float), cols, st->fp) != cols) {
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "ActsDumpCapture: write failed on " + st->tmp_path);
      }
      ++st->rows_written;
    }
    return Result<void>::Ok();
  }

  struct Expert0Weights {
    std::vector<float> gate;
    std::vector<float> up;
    uint64_t pool_seen = 0ULL;
  };

  bool initialized_ = false;
  std::string out_dir_;
  uint32_t num_layers_ = 0u;
  uint32_t hidden_size_ = 0u;
  uint32_t dn_num_k_heads_ = 0u;
  uint32_t dn_num_v_heads_ = 0u;
  uint32_t dn_head_v_dim_ = 0u;
  uint32_t qsa_qdim_ = 0u;
  uint32_t sh_inter_ = 0u;
  uint32_t moe_inter_ = 0u;
  uint32_t hc_count_ = 0u;
  uint32_t hc_lowrank_ = 0u;
  uint64_t max_tokens_ = kDefaultMaxActsDumpTokens;
  std::vector<bool> layer_is_qsa_;
  std::vector<bool> layer_mask_;
  std::vector<Expert0Weights> exp0_weights_;
  std::vector<NpyStream> streams_;
  std::vector<float> unperm_scratch_;
  std::vector<float> exp0_down_scratch_;
  size_t finalized_files_ = 0u;
};

}  // namespace arcjet::models::qwen4
