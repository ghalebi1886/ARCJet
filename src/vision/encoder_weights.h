#pragma once

// Minimal JSON reader (safetensors header + golden manifest) and the BF16 weight store for the
// vision tower. No third-party dependency.

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "encoder.h"

namespace arcjet::vision {

struct JsonValue {
  enum class Kind { kNull, kBool, kNumber, kString, kArray, kObject };
  Kind kind = Kind::kNull;
  bool boolean = false;
  double number = 0.0;
  std::string str;
  std::vector<JsonValue> array;
  std::vector<std::pair<std::string, JsonValue>> object;

  const JsonValue* find(const std::string& key) const;
  bool as_uint64(uint64_t* out) const;
};

// Returns false and fills *error on malformed input.
bool json_parse(const std::string& text, JsonValue* out, std::string* error);

struct LayerWeights {
  const float* norm1_w = nullptr;
  const float* norm1_b = nullptr;
  const float* norm2_w = nullptr;
  const float* norm2_b = nullptr;
  const float* qkv_w = nullptr;   // [3456, 1152]
  const float* qkv_b = nullptr;   // [3456]
  const float* proj_w = nullptr;  // [1152, 1152]
  const float* proj_b = nullptr;  // [1152]
  const float* fc1_w = nullptr;   // [4304, 1152]
  const float* fc1_b = nullptr;   // [4304]
  const float* fc2_w = nullptr;   // [1152, 4304]
  const float* fc2_b = nullptr;   // [1152]
};

// visual.safetensors, checked (names, shapes, sizes) and mapped, not read. The 333 tensors in the
// fixed order of the enum: whoever needs the weights once converts one tensor at a time and drops
// its pages, so opening never holds a second copy of the file.
class WeightFile {
 public:
  enum : size_t { kPatchW, kPatchB, kPosEmbed, kLayer0 };
  enum : size_t {  // of one block, from kLayer0 + block * kPerLayer
    kNorm1W, kNorm1B, kNorm2W, kNorm2B, kQkvW, kQkvB, kProjW, kProjB, kFc1W, kFc1B, kFc2W, kFc2B,
    kPerLayer
  };
  enum : size_t {
    kMergerNormW = kLayer0 + Geometry::kDepth * kPerLayer,
    kMergerNormB, kMergerFc1W, kMergerFc1B, kMergerFc2W, kMergerFc2B, kCount
  };

  WeightFile() = default;
  ~WeightFile();
  WeightFile(const WeightFile&) = delete;
  WeightFile& operator=(const WeightFile&) = delete;

  bool open(const std::string& path, std::string* error);
  size_t elements(size_t tensor) const { return refs_[tensor].elements; }
  // BF16, little endian, not necessarily aligned.
  const unsigned char* bf16(size_t tensor) const { return map_ + refs_[tensor].begin; }
  // The pages of this tensor are not needed any more.
  void drop(size_t tensor) const;

 private:
  struct Ref {
    size_t begin = 0;
    size_t elements = 0;
    bool present = false;
  };
  unsigned char* map_ = nullptr;
  size_t size_ = 0;
  std::vector<Ref> refs_;
};

// All weights of visual.safetensors, converted to FP32 in one contiguous arena (the CPU tower).
class Weights {
 public:
  bool load(const std::string& path, std::string* error);
  void load(const WeightFile& file);
  // By WeightFile index.
  const float* tensor(size_t i) const { return tensors_[i]; }

  const float* patch_w = nullptr;  // [1152, 3, 2, 16, 16]
  const float* patch_b = nullptr;  // [1152]
  const float* pos_embed = nullptr;  // [2304, 1152]
  std::vector<LayerWeights> layers;
  const float* merger_norm_w = nullptr;  // [1152]
  const float* merger_norm_b = nullptr;  // [1152]
  const float* merger_fc1_w = nullptr;  // [4608, 4608]
  const float* merger_fc1_b = nullptr;  // [4608]
  const float* merger_fc2_w = nullptr;  // [2048, 4608]
  const float* merger_fc2_b = nullptr;  // [2048]

  uint32_t tensor_count() const { return tensor_count_; }
  const std::vector<float>& arena() const { return arena_; }

 private:
  std::vector<float> arena_;
  std::vector<const float*> tensors_;
  uint32_t tensor_count_ = 0;
};

uint16_t f32_to_f16_rne(float f);
float f16_to_f32(uint16_t h);
float bf16_to_f32(uint16_t b);

}  // namespace arcjet::vision
