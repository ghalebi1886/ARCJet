#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "arcjet/types.h"

namespace arcjet::models::qwen4 {

/// The 5 dense linear projection input sites captured per Qwen4 backbone layer.
enum class ImatrixSite : uint8_t {
  kAttnIn = 0,        // Site 1: Attention block input ([T, hidden_size] after hc_attn mix)
  kDnSsmOutIn = 1,    // Site 2: DeltaNet ssm_out input ([T, dn_vdim] after deltanet_norm_gated)
  kQsaAttnOutIn = 2,  // Site 3: QSA attn_output input ([T, qsa_qdim] after qsa_attn * sigmoid(gate))
  kMlpIn = 3,         // Site 4: MLP block input ([T, hidden_size] after hc_ffn mix)
  kShexpDownIn = 4,   // Site 5: Shared expert ffn_down_shexp input ([T, sh_inter] after SiLU(gate)*up)
};

/// Exact FP64 per-channel activation second-moment accumulator:
///   `E[x_c^2] = (1 / N_c) * sum_{t} x_{t,c}^2`
/// across all 5 dense input sites per backbone layer, emitting the exact canonical JSON schema
/// consumed by `arcjet-pack --imatrix <path>` (`src/pack/packer.cpp`) and
/// `scripts/dense_quant_probe.py --imatrix <path>`.
class ImatrixCapture {
 public:
  ImatrixCapture() = default;

  Result<void> init(uint32_t num_layers,
                    uint32_t hidden_size,
                    uint32_t dn_vdim,
                    uint32_t qsa_qdim,
                    uint32_t sh_inter,
                    const std::vector<bool>& layer_is_qsa) {
    if (num_layers == 0u || hidden_size == 0u || dn_vdim == 0u || qsa_qdim == 0u ||
        sh_inter == 0u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ImatrixCapture::init: dimensions must be > 0");
    }
    if (layer_is_qsa.size() != static_cast<size_t>(num_layers)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ImatrixCapture::init: layer_is_qsa size != num_layers");
    }
    num_layers_ = num_layers;
    hidden_size_ = hidden_size;
    dn_vdim_ = dn_vdim;
    qsa_qdim_ = qsa_qdim;
    sh_inter_ = sh_inter;
    layers_.clear();
    layers_.resize(num_layers);
    for (uint32_t l = 0u; l < num_layers; ++l) {
      auto& layer = layers_[l];
      layer.is_qsa = layer_is_qsa[l];
      layer.attn_in.init(hidden_size);
      if (layer.is_qsa) {
        layer.qsa_attn_out_in.init(qsa_qdim);
      } else {
        layer.dn_ssm_out_in.init(dn_vdim);
      }
      layer.mlp_in.init(hidden_size);
      layer.shexp_down_in.init(sh_inter);
    }
    initialized_ = true;
    return Result<void>::Ok();
  }

  void reset() noexcept {
    for (auto& layer : layers_) {
      layer.attn_in.clear_counts();
      layer.dn_ssm_out_in.clear_counts();
      layer.qsa_attn_out_in.clear_counts();
      layer.mlp_in.clear_counts();
      layer.shexp_down_in.clear_counts();
    }
  }

  bool is_initialized() const noexcept { return initialized_; }
  uint32_t num_layers() const noexcept { return num_layers_; }
  uint32_t hidden_size() const noexcept { return hidden_size_; }
  uint32_t dn_vdim() const noexcept { return dn_vdim_; }
  uint32_t qsa_qdim() const noexcept { return qsa_qdim_; }
  uint32_t sh_inter() const noexcept { return sh_inter_; }
  bool layer_is_qsa(uint32_t layer_idx) const noexcept {
    return layer_idx < layers_.size() && layers_[layer_idx].is_qsa;
  }

  Result<void> accumulate(ImatrixSite site,
                          uint32_t layer_idx,
                          const float* data,
                          uint32_t rows,
                          uint32_t cols) {
    if (!initialized_) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ImatrixCapture::accumulate: not initialized");
    }
    if (layer_idx >= num_layers_) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ImatrixCapture::accumulate: layer_idx out of range");
    }
    SiteAccumulator* acc = site_acc_mut(site, layer_idx);
    if (acc == nullptr || acc->sum_sq.empty()) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ImatrixCapture::accumulate: site inactive for layer type");
    }
    if (static_cast<size_t>(cols) != acc->sum_sq.size()) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ImatrixCapture::accumulate: column count mismatch");
    }
    if (rows == 0u) {
      return Result<void>::Ok();
    }
    if (data == nullptr) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ImatrixCapture::accumulate: null activation pointer");
    }

    double* sum_sq = acc->sum_sq.data();
    uint64_t* valid_count = acc->valid_count.data();
    uint64_t skipped = 0ULL;
    for (uint32_t r = 0u; r < rows; ++r) {
      const float* row = data + static_cast<size_t>(r) * cols;
      for (uint32_t c = 0u; c < cols; ++c) {
        const double v = static_cast<double>(row[c]);
        if (!std::isfinite(v)) {
          ++skipped;
          continue;
        }
        const double sq = v * v;
        if (!std::isfinite(sq)) {
          ++skipped;
          continue;
        }
        const double next = sum_sq[c] + sq;
        if (!std::isfinite(next)) {
          ++skipped;
          continue;
        }
        sum_sq[c] = next;
        ++valid_count[c];
      }
    }
    acc->rows_seen += rows;
    acc->skipped_nonfinite += skipped;
    return Result<void>::Ok();
  }

  Result<std::vector<double>> mean_second_moments(ImatrixSite site, uint32_t layer_idx) const {
    if (!initialized_) {
      return Result<std::vector<double>>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "ImatrixCapture: not initialized");
    }
    if (layer_idx >= num_layers_) {
      return Result<std::vector<double>>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "ImatrixCapture: layer_idx out of range");
    }
    const SiteAccumulator* acc = site_acc(site, layer_idx);
    if (acc == nullptr || acc->sum_sq.empty()) {
      return Result<std::vector<double>>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "ImatrixCapture: site inactive for layer type");
    }
    if (acc->rows_seen == 0ULL) {
      return Result<std::vector<double>>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "ImatrixCapture: site has zero captured rows");
    }
    const size_t cols = acc->sum_sq.size();
    std::vector<double> out(cols, 0.0);
    for (size_t c = 0u; c < cols; ++c) {
      out[c] = (acc->valid_count[c] > 0ULL)
                   ? (acc->sum_sq[c] / static_cast<double>(acc->valid_count[c]))
                   : 0.0;
    }
    return Result<std::vector<double>>::Ok(std::move(out));
  }

  uint64_t site_rows_seen(ImatrixSite site, uint32_t layer_idx) const noexcept {
    if (!initialized_ || layer_idx >= num_layers_) return 0ULL;
    const SiteAccumulator* acc = site_acc(site, layer_idx);
    return acc != nullptr ? acc->rows_seen : 0ULL;
  }

  uint64_t total_skipped_nonfinite() const noexcept {
    uint64_t total = 0ULL;
    for (const auto& layer : layers_) {
      total += layer.attn_in.skipped_nonfinite;
      total += layer.dn_ssm_out_in.skipped_nonfinite;
      total += layer.qsa_attn_out_in.skipped_nonfinite;
      total += layer.mlp_in.skipped_nonfinite;
      total += layer.shexp_down_in.skipped_nonfinite;
    }
    return total;
  }

  bool has_any_data() const noexcept {
    return emitted_key_count() > 0u;
  }

  size_t emitted_key_count() const noexcept {
    size_t count = 0u;
    for (const auto& layer : layers_) {
      if (layer.attn_in.rows_seen > 0ULL) count += 3u;
      if (!layer.is_qsa && layer.dn_ssm_out_in.rows_seen > 0ULL) count += 1u;
      if (layer.is_qsa && layer.qsa_attn_out_in.rows_seen > 0ULL) count += 1u;
      if (layer.mlp_in.rows_seen > 0ULL) count += 2u;
      if (layer.shexp_down_in.rows_seen > 0ULL) count += 1u;
    }
    return count;
  }

  /// Sanitize an FP64 second moment so strict `std::strtof` parsers checking `errno == ERANGE`
  /// (such as `arcjet-pack`'s JSON imatrix loader) never reject tiny subnormals or overflows.
  static double sanitize_json_f32_moment(double val) noexcept {
    constexpr double kMinSafeNormal = 1.0e-37;  // > 8x FLT_MIN (1.17549435e-38)
    constexpr double kMaxSafeFinite = 3.4e38;   // < FLT_MAX (3.40282347e+38)
    if (!std::isfinite(val) || val < kMinSafeNormal) return 0.0;
    if (val > kMaxSafeFinite) return kMaxSafeFinite;
    return val;
  }

  Result<void> format_json(std::string& out) const {
    std::ostringstream oss;
    auto r = write_json_stream(oss);
    if (!r.ok()) return r;
    out = oss.str();
    return Result<void>::Ok();
  }

  /// Atomically writes `{ "blk.0.attn_qkv.weight": [...], ... }` to `path` via `path + ".tmp"`.
  Result<void> write_json(const std::string& path) const {
    if (!initialized_) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ImatrixCapture::write_json: not initialized");
    }
    if (path.empty()) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ImatrixCapture::write_json: empty output path");
    }
    if (!has_any_data()) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ImatrixCapture::write_json: no activation rows captured");
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::is_directory(path, ec) && !ec) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ImatrixCapture::write_json: output path is a directory: " + path);
    }

    const std::string tmp_path = path + ".tmp";
    {
      std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
      if (!ofs.is_open()) {
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "ImatrixCapture::write_json: failed to open " + tmp_path);
      }
      auto wr = write_json_stream(ofs);
      if (!wr.ok()) {
        ofs.close();
        fs::remove(tmp_path, ec);
        return wr;
      }
      ofs.flush();
      if (!ofs.good()) {
        ofs.close();
        fs::remove(tmp_path, ec);
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "ImatrixCapture::write_json: write error on " + tmp_path);
      }
    }

    fs::rename(tmp_path, path, ec);
    if (ec) {
      std::error_code rm_ec;
      fs::remove(tmp_path, rm_ec);
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "ImatrixCapture::write_json: rename failed for " + path + ": " +
                                   ec.message());
    }
    return Result<void>::Ok();
  }

 private:
  struct SiteAccumulator {
    std::vector<double> sum_sq;
    std::vector<uint64_t> valid_count;
    uint64_t rows_seen = 0ULL;
    uint64_t skipped_nonfinite = 0ULL;

    void init(uint32_t cols) {
      sum_sq.assign(cols, 0.0);
      valid_count.assign(cols, 0ULL);
      rows_seen = 0ULL;
      skipped_nonfinite = 0ULL;
    }

    void clear_counts() noexcept {
      std::fill(sum_sq.begin(), sum_sq.end(), 0.0);
      std::fill(valid_count.begin(), valid_count.end(), 0ULL);
      rows_seen = 0ULL;
      skipped_nonfinite = 0ULL;
    }
  };

  struct LayerAccumulators {
    bool is_qsa = false;
    SiteAccumulator attn_in;
    SiteAccumulator dn_ssm_out_in;
    SiteAccumulator qsa_attn_out_in;
    SiteAccumulator mlp_in;
    SiteAccumulator shexp_down_in;
  };

  SiteAccumulator* site_acc_mut(ImatrixSite site, uint32_t layer_idx) noexcept {
    auto& layer = layers_[layer_idx];
    switch (site) {
      case ImatrixSite::kAttnIn:
        return &layer.attn_in;
      case ImatrixSite::kDnSsmOutIn:
        return layer.is_qsa ? nullptr : &layer.dn_ssm_out_in;
      case ImatrixSite::kQsaAttnOutIn:
        return layer.is_qsa ? &layer.qsa_attn_out_in : nullptr;
      case ImatrixSite::kMlpIn:
        return &layer.mlp_in;
      case ImatrixSite::kShexpDownIn:
        return &layer.shexp_down_in;
    }
    return nullptr;
  }

  const SiteAccumulator* site_acc(ImatrixSite site, uint32_t layer_idx) const noexcept {
    const auto& layer = layers_[layer_idx];
    switch (site) {
      case ImatrixSite::kAttnIn:
        return &layer.attn_in;
      case ImatrixSite::kDnSsmOutIn:
        return layer.is_qsa ? nullptr : &layer.dn_ssm_out_in;
      case ImatrixSite::kQsaAttnOutIn:
        return layer.is_qsa ? &layer.qsa_attn_out_in : nullptr;
      case ImatrixSite::kMlpIn:
        return &layer.mlp_in;
      case ImatrixSite::kShexpDownIn:
        return &layer.shexp_down_in;
    }
    return nullptr;
  }

  static std::string format_array_json(const SiteAccumulator& acc) {
    const size_t cols = acc.sum_sq.size();
    std::string arr;
    arr.reserve(cols * 12u + 4u);
    arr.push_back('[');
    char buf[32];
    for (size_t c = 0u; c < cols; ++c) {
      if (c > 0u) arr.push_back(',');
      const double mean = (acc.valid_count[c] > 0ULL)
                              ? (acc.sum_sq[c] / static_cast<double>(acc.valid_count[c]))
                              : 0.0;
      const double safe = sanitize_json_f32_moment(mean);
      if (safe == 0.0) {
        arr.push_back('0');
      } else {
        const int n = std::snprintf(buf, sizeof(buf), "%.9g", safe);
        if (n > 0) {
          arr.append(buf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1))));
        } else {
          arr.push_back('0');
        }
      }
    }
    arr.push_back(']');
    return arr;
  }

  Result<void> write_json_stream(std::ostream& os) const {
    if (!initialized_) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ImatrixCapture: not initialized");
    }
    if (!has_any_data()) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ImatrixCapture: no activation rows captured");
    }
    os << "{\n";
    bool first = true;
    auto emit_key = [&](const std::string& key, const std::string& arr_json) {
      if (!first) os << ",\n";
      first = false;
      os << "  \"" << key << "\": " << arr_json;
    };

    for (uint32_t l = 0u; l < num_layers_; ++l) {
      const auto& layer = layers_[l];
      const std::string pfx = "blk." + std::to_string(l) + ".";

      // Site 1: Attention block input ([hidden_size])
      if (layer.attn_in.rows_seen > 0ULL) {
        const std::string arr = format_array_json(layer.attn_in);
        if (!layer.is_qsa) {
          emit_key(pfx + "attn_qkv.weight", arr);
          emit_key(pfx + "attn_gate.weight", arr);
          emit_key(pfx + "attn_qkv_gate.weight", arr);
        } else {
          emit_key(pfx + "attn_q.weight", arr);
          emit_key(pfx + "attn_k.weight", arr);
          emit_key(pfx + "attn_v.weight", arr);
        }
      }

      // Site 2: DeltaNet ssm_out input ([dn_vdim])
      if (!layer.is_qsa && layer.dn_ssm_out_in.rows_seen > 0ULL) {
        emit_key(pfx + "ssm_out.weight", format_array_json(layer.dn_ssm_out_in));
      }

      // Site 3: QSA attn_output input ([qsa_qdim])
      if (layer.is_qsa && layer.qsa_attn_out_in.rows_seen > 0ULL) {
        emit_key(pfx + "attn_output.weight", format_array_json(layer.qsa_attn_out_in));
      }

      // Site 4: MLP block input ([hidden_size])
      if (layer.mlp_in.rows_seen > 0ULL) {
        const std::string arr = format_array_json(layer.mlp_in);
        emit_key(pfx + "ffn_gate_shexp.weight", arr);
        emit_key(pfx + "ffn_up_shexp.weight", arr);
      }

      // Site 5: Shared expert ffn_down_shexp input ([sh_inter])
      if (layer.shexp_down_in.rows_seen > 0ULL) {
        emit_key(pfx + "ffn_down_shexp.weight", format_array_json(layer.shexp_down_in));
      }
    }

    os << "\n}\n";
    if (!os.good()) {
      return Result<void>::Err(ErrorCode::IO_ERROR, "ImatrixCapture: stream write failed");
    }
    return Result<void>::Ok();
  }

  bool initialized_ = false;
  uint32_t num_layers_ = 0u;
  uint32_t hidden_size_ = 0u;
  uint32_t dn_vdim_ = 0u;
  uint32_t qsa_qdim_ = 0u;
  uint32_t sh_inter_ = 0u;
  std::vector<LayerAccumulators> layers_;
};

}  // namespace arcjet::models::qwen4
