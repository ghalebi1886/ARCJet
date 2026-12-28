#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "arcjet/safetensors_reader.h"

namespace arcjet::pack {

/// Packed word orientation for AutoRound/GPTQ int32 4-bit matrices.
enum class AutoroundLayout {
  ROW_MAJOR_NK8,    // compressed-tensors weight_packed [N, K/8], scales [N, G]
  COL_MAJOR_KN8,    // GPTQ qweight [K, N/8], scales [G, N], qzeros [G, N/8]
  TRANSPOSED_K8N,   // AutoGPTQ auto_round:auto_gptq qweight [K/8, N], scales [G, N],
                    // qzeros [G, N/8]
};

/// Resolved layout of one AutoRound / GPTQ packed 4-bit matrix (W4A16, int32 words, 8 nibbles).
struct AutoroundMatrixSpec {
  uint64_t rows = 0;       // logical N (output features)
  uint64_t cols = 0;       // logical K (input features)
  uint16_t group_size = 0; // multiple of 32 (typically 128)
  uint64_t num_groups = 0; // cols / group_size
  AutoroundLayout layout = AutoroundLayout::ROW_MAJOR_NK8;
  bool qzeros_plus_one = false;  // GPTQ/AutoGPTQ qzeros store zp - 1
  const SafetensorsTensorInfo* packed = nullptr;
  const SafetensorsTensorInfo* scales = nullptr;
  const SafetensorsTensorInfo* zero_points = nullptr;
};

/// Returns true if `name` is a packed AutoRound/GPTQ weight tensor (`.weight_packed` / `.qweight`).
bool is_autoround_packed_suffix(const std::string& name) noexcept;

/// Returns true for any AutoRound/GPTQ sidecar tensor suffix that must not be treated as a dense
/// weight during safetensors ingestion.
bool is_autoround_sidecar_suffix(const std::string& name) noexcept;

/// Strips a packed/sidecar suffix to obtain the logical projection base name, or returns empty.
std::string autoround_strip_suffix(const std::string& name);

/// Resolves and validates the packed layout for a projection base (e.g.
/// `model.layers.0.mlp.experts.0.gate_proj`), using `weight_shape` when present and otherwise
/// shape ratios to detect row-major compressed-tensors vs column-major GPTQ layout.
Result<AutoroundMatrixSpec> resolve_autoround_matrix(const SafetensorsReader& sr,
                                                     const std::string& tensor_base,
                                                     uint32_t default_group_size);

/// Returns true when the matrix carries explicit zero points and at least one differs from the
/// symmetric center 8 (so the W4_XE Plane-3 zero-point plane is required).
Result<bool> autoround_matrix_needs_zp_plane(const SafetensorsReader& sr,
                                             const AutoroundMatrixSpec& spec);

/// Unpacks one packed AutoRound/GPTQ matrix and writes it directly into `W4_XE`
/// Xe-Tile Layout. When `force_zp_plane` is true or any zero point differs from 8, a Plane-3
/// zero-point bias plane (`fp16(zp * scale)`) is emitted so dequant is `q * scale - bias`.
Result<void> unpack_autoround_matrix_to_w4_xe(const SafetensorsReader& sr,
                                              const AutoroundMatrixSpec& spec,
                                              bool force_zp_plane,
                                              std::vector<uint8_t>& dst,
                                              bool* wrote_zp_plane = nullptr);

}  // namespace arcjet::pack
