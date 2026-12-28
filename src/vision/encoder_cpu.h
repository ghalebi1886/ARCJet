#pragma once

// Plain FP32 CPU implementation of the vision tower: the working fallback and the yardstick the
// GPU kernels are checked against.

#include <string>
#include <vector>

#include "encoder.h"
#include "encoder_trace.h"
#include "encoder_weights.h"

namespace arcjet::vision {

// Taps written by CpuEncoder::encode_taps; every pointer may be null.
struct Taps {
  std::vector<float>* patch_embed = nullptr;         // tokens x 1152
  std::vector<float>* pos_embed = nullptr;           // tokens x 1152
  std::vector<std::vector<float>>* layers = nullptr;  // 27 x tokens x 1152
  std::vector<float>* pre_merger = nullptr;          // tokens x 1152
};

class CpuEncoder final : public Encoder {
 public:
  explicit CpuEncoder(Weights weights) : weights_(std::move(weights)) {}

  bool encode(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, float* out,
              std::string* error, const std::function<bool()>& yield = {}) override;

  bool encode_taps(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                   const Taps& taps, float* out, std::string* error,
                   BlockTrace* trace = nullptr, uint32_t trace_layer = 0,
                   const std::function<bool()>& yield = {});

  // Merger only: hidden (tokens x 1152, FP32, already in merge order) -> tokens/4 x 2048.
  bool merge(const float* hidden, size_t tokens, float* out, std::string* error);

  const char* backend() const override { return "cpu"; }
  const Weights& weights() const { return weights_; }

 private:
  Weights weights_;
};

}  // namespace arcjet::vision
