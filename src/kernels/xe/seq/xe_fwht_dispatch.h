#pragma once

#include <cstdint>

#include "arcjet/rotation.h"
#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"

namespace arcjet::xe::seq {

/// Preload the zero-spill `xe_fwht_ops` AOT module into `exec.modules`.
Result<void> fwht_init(const XeExecContext& exec);

/// Site (d): 256-point orthonormal FP32 FWHT with optional online Philox sign flips.
/// Supports both out-of-place (`dst_dev != src_dev`) and in-place (`dst_dev == src_dev`).
Result<void> fwht256_signs_f32(const XeExecContext& exec,
                               const float* src_dev,
                               float* dst_dev,
                               uint32_t num_rows,
                               uint32_t seed_id = 0u,
                               bool apply_signs = false);

/// Site (b): 512-point orthonormal FP32 FWHT (pure FP32, avoiding C5 FP16 overflow).
Result<void> fwht512_f32(const XeExecContext& exec,
                         const float* src_dev,
                         float* dst_dev,
                         uint32_t num_rows,
                         uint32_t seed_id = 0u,
                         bool apply_signs = false);

/// Site (b) batched MoE prefill: 512-point FP16-I/O orthonormal FWHT computed strictly in FP32 SLM
/// across `num_rows = T * top_k` rows in 1 launch (eliminating per-token launch explosion).
Result<void> fwht512_f16_in_f32(const XeExecContext& exec,
                                const uint16_t* src_f16_dev,
                                uint16_t* dst_f16_dev,
                                uint32_t num_rows,
                                uint32_t seed_id = 0u,
                                bool apply_signs = false);

/// Sites (c1)/(c2) and dual-output (c3): 2048-point orthonormal FP32 FWHT per contiguous block.
/// For Site (c3) 4-stream HC (`[T, 4, 2048]`), pass `num_blocks = T * 4` with a separate
/// `dst_dev = x_norm_rot_dev` (`dst_dev != src_dev`) so `x_norm_dev` is never overwritten.
Result<void> fwht2048_f32(const XeExecContext& exec,
                          const float* src_dev,
                          float* dst_dev,
                          uint32_t num_blocks,
                          uint32_t seed_id = 0u,
                          bool apply_signs = false);

/// Sites (a) & (e): 4096-point orthonormal FP32 FWHT (16 KiB SLM, 1 WG per token).
Result<void> fwht4096_signs_f32(const XeExecContext& exec,
                                const float* src_dev,
                                float* dst_dev,
                                uint32_t num_rows,
                                uint32_t seed_id = 0u,
                                bool apply_signs = false);

/// Deep-module dispatcher driven directly by per-tensor `TensorRotationMeta`:
/// - Zero-cost no-op (`Result<void>::Ok()`, 0 launches) when `!meta.enabled()`.
/// - Validates `(row_dim % meta.block_size()) == 0` and dispatches the exact matching kernel
///   over `num_rows * (row_dim / meta.block_size())` contiguous blocks.
Result<void> fwht_transform_f32(const XeExecContext& exec,
                                const float* src_dev,
                                float* dst_dev,
                                uint32_t num_rows,
                                uint32_t row_dim,
                                const TensorRotationMeta& meta);

}  // namespace arcjet::xe::seq
