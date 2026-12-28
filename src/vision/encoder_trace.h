#pragma once

// Stage-by-stage taps inside one transformer block, for comparing the GPU kernels with the CPU
// tower. Every vector is flat FP32, tokens x width.

#include <cstdint>
#include <vector>

namespace arcjet::vision {

struct BlockTrace {
  uint32_t layer = 0;
  std::vector<float> x_in;     // tokens x 1152: residual stream entering the block
  std::vector<float> norm1;    // tokens x 1152
  std::vector<float> qkv;      // tokens x 3456, before rotary
  std::vector<float> qkv_rot;  // tokens x 3456, after rotary on Q and K
  std::vector<float> attn;     // tokens x 1152
  std::vector<float> proj;     // tokens x 1152: attention projection, without the residual
  std::vector<float> x_mid;    // tokens x 1152: after the attention residual
  std::vector<float> norm2;    // tokens x 1152
  std::vector<float> fc1;      // tokens x 4304, before the activation
  std::vector<float> gelu;     // tokens x 4304
  std::vector<float> fc2;      // tokens x 1152: MLP output, without the residual
  std::vector<float> x_out;    // tokens x 1152
};

}  // namespace arcjet::vision
