#pragma once

#include <cstdint>
#include <vector>

#include "arcjet/format.h"
#include "arcjet/gguf_reader.h"
#include "arcjet/types.h"

namespace arcjet::pack {

struct LdlqFactor;

/// Exact byte size of a packed 2D matrix `[N, K]` (or `[E, N, K]` when outer > 1).
uint64_t xe_packed_matrix_bytes(ArcjetDType dtype,
                                uint64_t n,
                                uint64_t k,
                                uint16_t group_size = 32,
                                uint64_t num_matrices = 1,
                                bool has_zero_point = false) noexcept;

/// Exact byte size of a single 128-element Engram row.
uint32_t engram_row_byte_stride(ArcjetDType row_dtype) noexcept;

/// Reference GGML block dequantizers (matching `llama.cpp` bit-for-bit).
void dequant_ggml_row_f32(GgmlType type, const void* src, uint64_t n_elems, float* dst);

/// Fake-quant modes stored inside the existing `W8_XE` (`g32`) container so 4/5/6-bit
/// quantizers can be scored bit-identically on GPU with zero kernel changes.
enum class W8ContainerMode : uint8_t {
  NONE = 0,
  W4_ZP_G32,
  W4_ZP_G64,
  W5_ZP_G32,
  W5_ZP_G64,
  W6_ZP_G32,
  W6_ZP_G64,
  W4_SYM_G32,
  W4_SYM_G64,
  W5_SYM_G32,
  W5_SYM_G64,
  W6_SYM_G32,
  W6_SYM_G64,
};

/// Optional quantization controls for `W4_XE` / `W5_XE` / `W6_XE` / `IQ4_XS_XE` / `Q5_K_XE` / `Q6_K_XE` / `W8_XE`.
struct QuantizeOptions {
  bool awq_mse = false;            // Per-group MSE-optimal clipping alpha in [0.75, 1.00]
  bool asymmetric_w4 = false;      // Emit W4_XE Plane 3 FP16 zero-point bias (`q * d - zp`)
  bool hadamard_w4 = false;        // Orthonormal 32-point Walsh-Hadamard transform along K-blocks
  const float* imatrix = nullptr;  // Optional diagonal importance vector of length K
  uint64_t imatrix_len = 0;
  bool kquant_search = false;      // Q5_K_XE / Q6_K_XE: error-minimising scale search
  uint32_t threads = 1;            // Worker threads (output does not depend on thread count)
  W8ContainerMode w8_fake_quant = W8ContainerMode::NONE;  // Scale-word ZP/sym inside W8_XE(g32)
  bool zp_no_subnormal = true;     // Clamp positive scale-word scales >= 0x0400 (FP16 min normal)
  bool scale_word_zp = false;      // Native W4_XE / W6_XE / W5_XE: 0-extra-byte scale-word ZP in Plane 2
  const LdlqFactor* ldlq_factor = nullptr;  // Optional Block-LDLQ factor for W4_XE/W5_XE/W6_XE/W8_XE
};

/// Packs a positive finite scale `s` and zero-point `z in [0, 2^bits - 1]` into a 16-bit
/// scale-word (`bits in {4, 5, 6}`) with FP16 overflow clamp (`<= 0x7BFF`) and optional
/// subnormal clamp (`>= 0x0400` when `no_subnormal == true`).
Result<void> scale_word_encode(float s,
                               int32_t z,
                               int bits,
                               bool no_subnormal,
                               uint16_t& word_out,
                               uint16_t& stored_scale_fp16_out) noexcept;

/// Decodes a 16-bit scale-word (`bits in {4, 5, 6}`), matching the 2-op OpenCL shift/mask decode.
Result<void> scale_word_decode(uint16_t word,
                               int bits,
                               uint16_t& scale_fp16_out,
                               int32_t& z_out) noexcept;

/// Quantizes FP32 `[n, k]` using scale-word zero-point search (`bits in {4, 5, 6}`,
/// `group_size in {32, 64}`) directly into the existing `W8_XE` (`g32`) container
/// (`q = u - z in [-63, 63]`; for `g64`, the shared group scale is duplicated across both `g32`
/// halves). Optionally writes `[n, ceil(k/group_size)]` row-major 16-bit scale words to `words_out`.
Result<void> quantize_f32_to_w8_container_zp(int bits,
                                             uint16_t group_size,
                                             uint64_t n,
                                             uint64_t k,
                                             const float* src,
                                             std::vector<uint8_t>& dst,
                                             const QuantizeOptions& qopts = {},
                                             std::vector<uint16_t>* words_out = nullptr);

/// Quantizes FP32 `[n, k]` using signed-FP16-scale symmetric search (`bits in {4, 5, 6}`,
/// `group_size in {32, 64}`) directly into the existing `W8_XE` (`g32`) container.
Result<void> quantize_f32_to_w8_container_sym(int bits,
                                              uint16_t group_size,
                                              uint64_t n,
                                              uint64_t k,
                                              const float* src,
                                              std::vector<uint8_t>& dst,
                                              const QuantizeOptions& qopts = {});

/// Orthonormal 32-point Walsh-Hadamard transform (`H * H^T = I`, self-inverse) in place.
void fwht32_inplace(float* x) noexcept;

/// Applies `fwht32_inplace` to every 32-element K-block of an `[N, K]` row-major FP32 matrix.
void apply_block32_hadamard(float* data, uint64_t n, uint64_t k) noexcept;

/// Repackers from GGUF quantized rows `[N, K]` (row-major, `N` rows of `K` elements)
/// into Arc 140T Xe-Tile Layout buffers.
Result<void> repack_ggml_to_xe(GgmlType src_type,
                               ArcjetDType dst_dtype,
                               uint64_t n,
                               uint64_t k,
                               const void* src,
                               std::vector<uint8_t>& dst,
                               uint16_t group_size = 32,
                               const QuantizeOptions& qopts = {});

/// Quantizers / packers from FP32 row-major `[N, K]` into `FP32`, `FP16_XE`,
/// `W8_XE` (`group_size` = 32 or 128, or fake-quant inside `g32`), `W6_XE` / `W5_XE`
/// (`group_size` = 32 or 64, symmetric or 0-extra-byte `scale_word_zp`), `W4_XE` (`group_size` =
/// 32 or 128), `IQ4_XS_XE`, `Q5_K_XE`, or `Q6_K_XE`.
Result<void> quantize_f32_to_xe(ArcjetDType dst_dtype,
                                uint16_t group_size,
                                uint64_t n,
                                uint64_t k,
                                const float* src,
                                std::vector<uint8_t>& dst,
                                const QuantizeOptions& qopts = {});

/// Packs pre-quantized AutoRound/GPTQ nibbles `q_nk` (row-major `[n, k]`, values 0..15),
/// per-group FP16 scales `scales_fp16_ng` (`[n, k/group_size]`), and optional per-group
/// FP16 zero-point bias plane `zp_bias_fp16_ng` (`zp * scale`, same layout) directly into
/// `W4_XE` Xe-Tile Layout. With a null bias pointer, symmetric zp=8 decoding applies
/// `(q - 8) * scale`; with a bias plane, `q * scale - zp_bias` applies.
Result<void> pack_w4_xe_quantized(uint64_t n,
                                  uint64_t k,
                                  uint16_t group_size,
                                  const uint8_t* q_nk,
                                  const uint16_t* scales_fp16_ng,
                                  const uint16_t* zp_bias_fp16_ng,
                                  std::vector<uint8_t>& dst);

/// Reference CPU dequantizers for every `*_XE` matrix format (`[N, K]`, logical rows).
Result<void> dequant_xe_to_f32(ArcjetDType dtype,
                               uint16_t group_size,
                               uint64_t n,
                               uint64_t k,
                               const void* src,
                               std::vector<float>& dst,
                               bool has_zero_point = false,
                               bool scale_word_zp = false);

/// Packs FP32 rows `[num_rows, 128]` into `W4_ROW128`, `Q8_0`, `Q5_1`, or `IQ4_NL`,
/// and dequantizes back for verification.
Result<void> quantize_engram_rows_f32(ArcjetDType row_dtype,
                                      uint64_t num_rows,
                                      const float* src,
                                      std::vector<uint8_t>& dst);

Result<void> dequant_engram_rows_f32(ArcjetDType row_dtype,
                                     uint64_t num_rows,
                                     const void* src,
                                     std::vector<float>& dst);

}  // namespace arcjet::pack
