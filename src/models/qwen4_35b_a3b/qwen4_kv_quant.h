#pragma once

// Track D (T36): Group-wise Asymmetric Q8g32 KV cache format & pure-host helpers.
//
// Why T18 failed (post-mortem from ticket/18-opt-in-int8-kv-cache):
//   T18 used symmetric int8 with group size 64 (4 groups per 256-dim head, scale = amax / 127,
//   255 levels centered at 0). On real NAS teacher-forced prompts (512 tokens), T18 dropped to
//   93.95% top-1 agreement on 1K prose and 95.70% on 32K mixed text (max logit diff up to 7.4).
//   Root cause: Qwen4 QSA post-RoPE K and V activations contain both skewed/non-zero-mean groups
//   (wasting up to half of symmetric [-amax, +amax] bins) and localized outlier channels (inflating
//   amax across 63 neighboring channels).
//
// Why Q8g32 fixes it:
//   - Group size 32 (8 groups per 256-dim head) halves outlier blast radius.
//   - Asymmetric uint8 [0..255] with per-group FP16 (scale, min) uses all 256 levels over
//     [min, max], cutting step size by 2x-4x (4x-16x lower quantization MSE) on skewed/outlier
//     groups while keeping idx_k_raw and idx_k_pool in exact FP16 (zero top-k indexer mask drift!).
//   - Head-local planar layout: 256 uint8 codes [0..255] + 8 half2(scale, min) [256..287] = 288 B
//     per 256-dim KV head (32-byte aligned for intel_sub_group_block_read4!).
//   - Per token across 11 QSA layers (10 backbone + 1 MTP): 1,472 B x 11 = 16,192 B/tok (-37.8%).
//   - 819,200 rows (4 x 204,800) = 12.354 GiB KV (1.123 GiB/layer, well under 2 GiB ADR-0002 cap).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "arcjet/types.h"

namespace arcjet::runtime {
struct PrefixDiskSection;
}

namespace arcjet::models::qwen4 {

enum class KvQuantMode : uint8_t {
  Fp16 = 0,
  Q8G32 = 1,
  NvFp4 = 2,
};

inline constexpr uint32_t kKvQ8GroupSize = 32u;
inline constexpr uint32_t kKvQ8GroupMetaBytes = 4u;  // half2(scale, min) = 2B + 2B
inline constexpr uint32_t kKvQ8GroupTotalBytes = kKvQ8GroupSize + kKvQ8GroupMetaBytes;  // 36 B

inline constexpr uint32_t kKvNvFp4GroupSize = 16u;
inline constexpr uint32_t kKvNvFp4GroupDataBytes = 8u;   // 16 x 4-bit E2M1 codes
inline constexpr uint32_t kKvNvFp4GroupMetaBytes = 1u;   // 1 x OCP FP8 E4M3 scale
inline constexpr uint32_t kKvNvFp4GroupTotalBytes =
    kKvNvFp4GroupDataBytes + kKvNvFp4GroupMetaBytes;  // 9 B (144 B per 256-dim head)

/// Parse `ARCJET_KV_QUANT`: unset/empty/`fp16`/`FP16`/`f16`/`0` -> Fp16;
/// `q8g32`/`Q8G32`/`q8`/`1` -> Q8G32; `nvfp4`/`NVFP4`/`fp4`/`FP4`/`2` -> NvFp4;
/// anything else -> INVALID_ARGUMENT.
Result<KvQuantMode> parse_kv_quant_mode(const char* env_value);

/// Parse `ARCJET_KV_POOL_ROWS`: unset/empty -> `max_seq_len`; otherwise positive integer
/// `>= max_seq_len` and a multiple of 64.
Result<uint32_t> parse_kv_pool_rows(const char* env_value, uint32_t max_seq_len);

const char* kv_quant_mode_name(KvQuantMode mode) noexcept;

/// Bytes per single KV head row (head_dim elements).
/// FP16: `head_dim * 2` (512 B for head_dim=256).
/// Q8G32: `head_dim + (head_dim / 32) * 4` (288 B for head_dim=256; requires head_dim % 32 == 0).
uint64_t kv_head_bytes(uint32_t head_dim, KvQuantMode mode) noexcept;

/// Bytes per token for K (or V) across all `num_kv_heads` in one QSA layer.
/// FP16: `num_kv_heads * head_dim * 2` (1024 B for 2x256).
/// Q8G32: `num_kv_heads * kv_head_bytes(head_dim, Q8G32)` (576 B for 2x256).
uint64_t kv_row_bytes(uint32_t num_kv_heads, uint32_t head_dim, KvQuantMode mode) noexcept;

/// Total KV + Indexer bytes per token for one QSA layer (K + V + idx_k_raw + idx_k_pool/kpool).
uint64_t qsa_layer_bytes_per_token(uint32_t num_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t indexer_head_dim,
                                   uint32_t kpool,
                                   KvQuantMode mode) noexcept;

/// Format the `;kv=...` tag used in the SSD prefix cache identity key.
/// FP16 returns e.g. "2x256f16" (100% identical to deploy #8); Q8G32 returns "2x256q8g32".
std::string format_kv_ssd_key_tag(uint32_t num_kv_heads,
                                  uint32_t head_dim,
                                  KvQuantMode mode);

/// Ticket 43: `KvQuantMode`-aware QSA SSD cold-tier section geometry (10 Backbone QSA layers +
/// optional 1 MTP QSA layer = 44 sections per `.ajkv` block).
struct QsaKvDiskGeometry {
  uint64_t kv_row_bytes = 0;   // 1024 B (Fp16) or 576 B (Q8G32) for 2x256
  uint64_t idx_row_bytes = 0;  // 256 B (Fp16) for 128-dim Indexer
  uint32_t kpool = 4u;         // tokens per pooled Indexer-K row

  uint64_t layer_bytes_per_token() const noexcept {
    return (kpool > 0u) ? (2ULL * kv_row_bytes + idx_row_bytes + idx_row_bytes / kpool) : 0ULL;
  }

  uint64_t block_payload_bytes(uint32_t block_tokens,
                               uint32_t num_qsa_layers = 10u,
                               bool include_mtp = true) const noexcept;
};

QsaKvDiskGeometry qsa_kv_disk_geometry(uint32_t num_kv_heads,
                                       uint32_t head_dim,
                                       uint32_t indexer_head_dim,
                                       uint32_t compress_ratio,
                                       KvQuantMode mode) noexcept;

void build_qsa_kv_disk_sections(const QsaKvDiskGeometry& geom,
                                uint32_t tokens,
                                uint32_t num_qsa_layers,
                                bool include_mtp,
                                uint32_t mtp_slots,
                                uint32_t mtp_pool_rows,
                                std::vector<runtime::PrefixDiskSection>* sections_out,
                                bool mark_fp16_planes = false);

/// IEEE-754 binary16 <-> float32 conversion (round-to-nearest-even).
uint16_t f32_to_fp16_bits(float v) noexcept;
float fp16_bits_to_f32(uint16_t h) noexcept;

/// Quantize one KV head (`head_dim` floats, `head_dim % 32 == 0`) into head-local planar Q8g32:
///   dst[0 .. head_dim-1]                = uint8_t codes
///   dst[head_dim .. head_dim + 4*G - 1] = G pairs of uint16_t (fp16_scale, fp16_min)
/// Matches `qsa_prepare_qkv_q8g32_kernel` bit-for-bit.
void quantize_head_q8g32(const float* src, uint32_t head_dim, uint8_t* dst) noexcept;

/// Dequantize one head-local planar Q8g32 head back to `head_dim` floats.
void dequantize_head_q8g32(const uint8_t* src, uint32_t head_dim, float* dst) noexcept;

/// Compute dot product `sum_d q[d] * dequant(k_q8g32[d])` using the same group-factored formula
/// as `qsa_flash_decode_gqa8_split_q8g32_kernel`.
float dot_q_k_q8g32(const float* q, const uint8_t* k_q8g32, uint32_t head_dim) noexcept;

/// Ticket 52 (v1.4): Pure host reference for Native QAT NVFP4 (IEEE E2M1 + OCP FP8 E4M3 g16,
/// 144 B per 256-dim head) matching T49's `qsa_prepare_qkv_nvfp4_kernel` bit-for-bit:
///   dst[0 .. head_dim/2 - 1]                  = packed 4-bit E2M1 nibbles (lo = even, hi = odd)
///   dst[head_dim/2 .. head_dim/2 + G - 1]     = G bytes of OCP FP8 E4M3 ceil scales (G = head_dim/16)
void quantize_head_nvfp4(const float* src, uint32_t head_dim, uint8_t* dst) noexcept;
void dequantize_head_nvfp4(const uint8_t* src, uint32_t head_dim, float* dst) noexcept;
float dot_q_k_nvfp4(const float* q, const uint8_t* k_nvfp4, uint32_t head_dim) noexcept;

/// Output slot permutation mapping head_dim element `e` (0..255) to the `split_acc` float index
/// read by `qsa_flash_decode_gqa8_reduce_kernel`.
inline constexpr uint32_t q8g32_split_acc_slot(uint32_t e) noexcept {
  const uint32_t k = e >> 5;
  const uint32_t r = e & 31u;
  return 32u * k + 16u * (r & 1u) + (r >> 1);
}

}  // namespace arcjet::models::qwen4
