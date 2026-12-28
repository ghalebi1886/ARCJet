#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "arcjet/packer.h"
#include "arcjet/safetensors_reader.h"

namespace arcjet::pack {

/// One backbone tensor of an overridable dense group (see `parse_dtype_override`).
struct DenseSource {
  std::string name;   // Canonical ARCJet name, e.g. `blk.3.attn_q.weight`
  std::string group;  // e.g. `attn_q`, `attn_qkv`, `attn_gate`, `attn_qkv_gate`
  const SafetensorsTensorInfo* src = nullptr;
  const SafetensorsTensorInfo* below = nullptr;  // Rows appended below `src` (`in_proj_z`), or null
};

/// Lists every dense-group tensor of the backbone. The MTP draft layer is not included.
/// When `split_qkvz == true`, `linear_attn.in_proj_qkv` (`attn_qkv`) and `in_proj_z` (`attn_gate`)
/// are returned separately instead of fused into `attn_qkv_gate`.
std::vector<DenseSource> list_dense_sources(const SafetensorsReader& sr,
                                            uint32_t num_layers,
                                            bool split_qkvz = false);

/// The last override that applies to `canonical_name`, or null. Never matches the MTP draft layer.
const DtypeOverride* find_dtype_override(const std::vector<DtypeOverride>& overrides,
                                         const std::string& canonical_name,
                                         uint32_t num_layers) noexcept;

/// Fails on duplicate overrides, overrides that match no tensor, and shapes the target format
/// cannot hold (e.g. K-quants require K % 256 == 0; g32/g64 fake-quant requires K % gs == 0).
Result<void> check_dtype_overrides(const std::vector<DtypeOverride>& overrides,
                                   const SafetensorsReader& sr,
                                   uint32_t num_layers,
                                   bool split_qkvz = false);

/// HF -> runtime Gated DeltaNet V-head reordering, exactly as `pack` applies it (no-op elsewhere).
void permute_deltanet_vheads(const std::string& canonical_name,
                             const ArcjetModelConfig& cfg,
                             std::vector<float>& f32,
                             uint64_t rows,
                             uint64_t cols);

/// Exact offline shared-expert diagonal smoothing (`up -> down`, $S \in \mathbb{R}_{>0}^{I}$)
/// followed by variance-sorting permutation $P_I$ across `w_gate` (`[I, H]`), `w_up` (`[I, H]`),
/// and `w_down` (`[H, I]`), computed in FP64 so
/// `(SiLU(x W_g^T) * (x W_u^T)) W_d^T` is mathematically invariant with zero runtime overhead.
/// If `down_imatrix` (length `I`) is non-null, updates it consistently as $h''_p = s_{\pi(p)}^2 h_{\pi(p)}$.
Result<void> compute_and_apply_shexp_smooth(uint64_t hidden_size,
                                            uint64_t inter_size,
                                            std::vector<float>& w_gate,
                                            std::vector<float>& w_up,
                                            std::vector<float>& w_down,
                                            std::vector<float>* down_imatrix = nullptr,
                                            std::vector<float>* out_col_scales = nullptr,
                                            std::vector<uint32_t>* out_col_perm = nullptr);

/// Exact offline shared-head DeltaNet diagonal fold (`ssm_norm[head_v_dim] -> ssm_out[H, V]`)
/// computed in FP64 across all `num_v_heads` heads (zero kernel changes required!).
/// Expects `w_ssm_out` to already be in runtime V-head order (`col = hv * head_v_dim + d`).
/// If `out_imatrix` (length `num_v_heads * head_v_dim`) is non-null, scales it by $s_d^2$.
Result<void> compute_and_apply_ssm_norm_smooth_shared(uint64_t hidden_size,
                                                      uint64_t num_v_heads,
                                                      uint64_t head_v_dim,
                                                      std::vector<float>& ssm_norm,
                                                      std::vector<float>& w_ssm_out,
                                                      std::vector<float>* out_imatrix = nullptr,
                                                      std::vector<float>* out_col_scales = nullptr);

/// Broadcasts `ssm_norm_shared[head_v_dim]` -> `ssm_norm_untied[num_v_heads * head_v_dim]`
/// and folds an exact per-channel FP64 diagonal smoother into `w_ssm_out[H, V]` columns.
/// Expects `w_ssm_out` to already be in runtime V-head order.
/// If `out_imatrix` (length `V`) is non-null, scales it by $s_j^2$.
Result<void> compute_and_apply_ssm_norm_untie_smooth(uint64_t hidden_size,
                                                     uint64_t num_v_heads,
                                                     uint64_t head_v_dim,
                                                     const std::vector<float>& ssm_norm_shared,
                                                     std::vector<float>& ssm_norm_untied_out,
                                                     std::vector<float>& w_ssm_out,
                                                     std::vector<float>* out_imatrix = nullptr,
                                                     std::vector<float>* out_col_scales = nullptr);

}  // namespace arcjet::pack
