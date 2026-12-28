#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "arcjet/rotation.h"
#include "arcjet/types.h"

namespace arcjet::pack {

/// Returns `true` when `tensor_name` is strictly EXEMPT from FWHT rotation in Qwen4-35B-A3B:
///   - `output_hc_*` / `hc_head_*` (`hc_head` after the final backbone layer),
///   - `output.weight` (`lm_head`) and `token_embd.weight`,
///   - Layer-2 PLE (`ple_*` — `res_hc_dev` stays strictly natural-basis!),
///   - MTP Head (`blk.<L>.*` for `L >= num_backbone_layers`, `nextn.*`).
bool is_qwen4_rotation_exempt(const std::string& tensor_name,
                              uint32_t num_backbone_layers = Qwen4Config::num_hidden_layers) noexcept;

/// Validates that a 4-stream Hyper-Connection sign array `[hc_count, hidden_size]` uses the
/// **exact same** `±1` sign vector across every stream (`D_0 == D_1 == D_2 == D_3`).
/// Rejecting `D_0 != D_1` enforces Trap 6 so `u = (1/4) sum_s (D n_s) * sigmoid(g_s) = D u`.
Result<void> validate_hc_shared_signs(const float* stream_signs,
                                      uint32_t hc_count,
                                      uint32_t hidden_size);

/// Fills `out_signs[0..dim-1]` with deterministic `±1.0f` signs from `philox2x32_hash(seed_id, i)`.
void fill_rotation_signs_f32(uint32_t seed_id, uint32_t dim, float* out_signs) noexcept;

/// Offline right-rotation of row-major `[rows, cols]` matrix `w_nk`:
///   `W_rot = W * D * H_B` (applied independently to each contiguous `B`-element block along `cols`),
/// computed internally in FP64.
/// - `signs_len` must equal either `cols` (distinct signs per column) or `B` (same `B` signs tiled
///   identically across every `B`-block, e.g. 4 HC streams sharing `D_2048`).
Result<void> right_rotate_matrix_inplace(float* w_nk,
                                         uint32_t rows,
                                         uint32_t cols,
                                         RotationKind kind,
                                         const float* signs,
                                         uint32_t signs_len);

/// Offline row-wise sign fold `W[r, :] *= row_signs[r]` (e.g. folding `D_512` into `W_up`).
Result<void> left_fold_rows_inplace(float* w_nk,
                                    uint32_t rows,
                                    uint32_t cols,
                                    const float* row_signs);

/// Elementwise vector sign fold `v[i] *= signs[i]`.
Result<void> fold_vector_signs_inplace(float* v, uint32_t len, const float* signs);

// ============================================================================
// Topology-Enforced Qwen4-35B-A3B Site Folders (Sites (a) through (e))
// All seeds are derived deterministically via `rotation_derive_seed(site_tag, layer_idx, sub)`
// matching `weights.cpp` so offline packing and runtime online signs can never diverge.
// ============================================================================

/// Coupled Site (c3) `hc_{attn,ffn}_{down_inject,down,inject}` target views sharing the
/// exact `D_2048` sign vector folded into `hc_{attn,ffn}.w_norm[4, 2048]`.
/// Because `hc_down`/`hc_inject` ALWAYS reads `x_norm' = diag(D,D,D,D) * x_norm`, these target
/// pointers are mandatory whenever folding Site (c1) or Site (c2):
///   - `apply_fwht == true`: right-rotates `hc_down`/`hc_inject` by `D * H_2048` and emits
///     `hc_down_meta = {FWHT_2048, seed, false}` (runtime applies dual-output `H_2048`).
///   - `apply_fwht == false`: folds `diag(D,D,D,D)` column signs only (zero runtime FWHT,
///     `hc_down_meta = NONE`) so `hc_down`/`hc_inject` cancels the `D` folded into `hc.w_norm`.
struct HcDownInjectTargets {
  bool apply_fwht = false;
  float* w_down_inject = nullptr;  // [down_inject_rows, hc_count * hidden_size]
  uint32_t down_inject_rows = 0u;
  float* w_down = nullptr;         // [down_rows, hc_count * hidden_size]
  uint32_t down_rows = 0u;
  float* w_inject = nullptr;       // [inject_rows, hc_count * hidden_size]
  uint32_t inject_rows = 0u;
};

/// Site (a): DeltaNet `ssm_out` (`FWHT_4096`, `D_4096` folded offline into untied `[4096]` `ssm_norm`).
struct SiteASsmOutSpec {
  uint32_t layer_idx = 0u;
  uint32_t num_backbone_layers = Qwen4Config::num_hidden_layers;
  uint32_t hidden_size = Qwen4Config::hidden_size;             // 2048
  uint32_t num_v_heads = Qwen4Config::deltanet_num_v_heads;    // 32
  uint32_t head_v_dim = Qwen4Config::deltanet_head_v_dim;      // 128
  const float* ssm_norm_in = nullptr;                          // [head_v_dim] or [num_v_heads*head_v_dim]
  uint32_t ssm_norm_in_len = 0u;                               // head_v_dim (tied) or v_dim (already untied)
  std::vector<float>* ssm_norm_untied_out = nullptr;           // Output [num_v_heads * head_v_dim] with D folded
  float* w_out = nullptr;                                      // [hidden_size, num_v_heads * head_v_dim]
};

Result<void> fold_site_a_ssm_out(const SiteASsmOutSpec& spec, TensorRotationMeta& w_out_meta_out);

/// Site (b): MoE routed & shared `down_proj` (`FWHT_512`, per-expert `D_512` folded into `W_up` rows).
struct SiteBSwigluDownSpec {
  uint32_t layer_idx = 0u;
  uint32_t num_backbone_layers = Qwen4Config::num_hidden_layers;
  uint32_t hidden_size = Qwen4Config::hidden_size;             // 2048
  uint32_t inter_size = Qwen4Config::moe_intermediate_size;    // 512
  uint32_t num_experts = 1u;                                   // 256 for routed MoE, 1 for shared expert
  bool is_shared_expert = false;
  // Row-major `[num_experts, inter_size, hidden_size]` (`W_up` rows folded with per-expert D_512).
  float* w_up_exps = nullptr;
  // Row-major `[num_experts, hidden_size, inter_size]` (`W_down` right-rotated by D_512 * H_512).
  float* w_down_exps = nullptr;
};

Result<void> fold_site_b_swiglu_down(const SiteBSwigluDownSpec& spec,
                                     TensorRotationMeta& w_down_meta_out);

/// Site (c1) Attention trunk + optional coupled Site (c3) `hc_attn_down`/`hc_attn_inject`.
/// Enforces shared `D_0 == D_1 == D_2 == D_3 == D` across all 4 HC streams AND mandatory
/// co-rotation of `ssm_beta_alpha` (Trap 4) on DeltaNet layers or all 5 QSA projections on QSA layers.
struct SiteC1AttnTrunkSpec {
  uint32_t layer_idx = 0u;
  uint32_t num_backbone_layers = Qwen4Config::num_hidden_layers;
  bool is_qsa = false;
  uint32_t hc_count = Qwen4Config::hc_count;                   // 4
  uint32_t hidden_size = Qwen4Config::hidden_size;             // 2048

  // Required: [hc_count, hidden_size] FP32
  float* hc_attn_w_norm = nullptr;

  // Optional explicit per-stream signs [hc_count, hidden_size] validated for `D_0=D_1=D_2=D_3`
  // (offline-only site `signs_online=false`; when nullptr, derived via `rotation_derive_seed`).
  const float* explicit_stream_signs = nullptr;

  // DeltaNet consumers (required when !is_qsa):
  // Either w_qkvz != nullptr OR (w_qkv != nullptr && w_z != nullptr),
  // AND MUST provide w_beta_alpha != nullptr OR (w_beta != nullptr && w_alpha != nullptr) (Trap 4!).
  float* w_qkvz = nullptr;
  uint32_t qkvz_rows = 0u;
  float* w_qkv = nullptr;
  uint32_t qkv_rows = 0u;
  float* w_z = nullptr;
  uint32_t z_rows = 0u;
  float* w_beta_alpha = nullptr;
  uint32_t beta_alpha_rows = 0u;
  float* w_beta = nullptr;
  uint32_t beta_rows = 0u;
  float* w_alpha = nullptr;
  uint32_t alpha_rows = 0u;

  // QSA consumers (ALL 5 required when is_qsa):
  float* wq = nullptr;
  uint32_t wq_rows = 0u;
  float* wk = nullptr;
  uint32_t wk_rows = 0u;
  float* wv = nullptr;
  uint32_t wv_rows = 0u;
  float* idx_q_proj = nullptr;
  uint32_t idx_q_rows = 0u;
  float* idx_k_proj = nullptr;
  uint32_t idx_k_rows = 0u;

  // Mandatory coupled `hc_attn_down`/`hc_attn_inject` (absorbs shared D_2048, + H_2048 if apply_fwht).
  HcDownInjectTargets hc_down{};
};

struct SiteC1RotationMetas {
  TensorRotationMeta trunk_meta{};    // Applies to all rotated attn input projections
  TensorRotationMeta hc_down_meta{};  // Applies to hc_attn_{down_inject,down,inject} when hc_down.apply_fwht
};

Result<void> fold_site_c1_attn_trunk(const SiteC1AttnTrunkSpec& spec,
                                     SiteC1RotationMetas& metas_out);

/// Site (c2) FFN trunk + optional coupled Site (c3) `hc_ffn_down`/`hc_ffn_inject`.
/// Enforces shared `D_0 == D_1 == D_2 == D_3 == D` across all 4 HC streams AND mandatory
/// co-rotation of `ffn_{gate,up}_exps`, `ffn_{gate,up}_shexp`, `w_router`, AND `w_sh_gate_scalar` (Trap 5!).
struct SiteC2FfnTrunkSpec {
  uint32_t layer_idx = 0u;
  uint32_t num_backbone_layers = Qwen4Config::num_hidden_layers;
  uint32_t hc_count = Qwen4Config::hc_count;                   // 4
  uint32_t hidden_size = Qwen4Config::hidden_size;             // 2048
  uint32_t num_experts = Qwen4Config::num_experts;             // 256
  uint32_t moe_inter_size = Qwen4Config::moe_intermediate_size;
  uint32_t shared_inter_size = Qwen4Config::shared_expert_intermediate_size;

  // Required: [hc_count, hidden_size] FP32
  float* hc_ffn_w_norm = nullptr;

  // Optional explicit per-stream signs [hc_count, hidden_size] validated for `D_0=D_1=D_2=D_3`.
  const float* explicit_stream_signs = nullptr;

  // ALL 6 FFN trunk consumers are MANDATORY (Trap 5!):
  float* w_exp_gate = nullptr;        // [num_experts, moe_inter_size, hidden_size]
  float* w_exp_up = nullptr;          // [num_experts, moe_inter_size, hidden_size]
  float* w_sh_gate = nullptr;         // [shared_inter_size, hidden_size]
  float* w_sh_up = nullptr;           // [shared_inter_size, hidden_size]
  float* w_router = nullptr;          // [num_experts, hidden_size]
  float* w_sh_gate_scalar = nullptr;  // [hidden_size] FP32 (Trap 5: rotated to H_2048 D w!)

  // Mandatory coupled `hc_ffn_down`/`hc_ffn_inject` (absorbs shared D_2048, + H_2048 if apply_fwht).
  HcDownInjectTargets hc_down{};
};

struct SiteC2RotationMetas {
  TensorRotationMeta trunk_meta{};    // Applies to w_exp_{gate,up}, w_sh_{gate,up}, w_router
  TensorRotationMeta hc_down_meta{};  // Applies to hc_ffn_{down_inject,down,inject} when hc_down.apply_fwht
};

Result<void> fold_site_c2_ffn_trunk(const SiteC2FfnTrunkSpec& spec,
                                    SiteC2RotationMetas& metas_out);

/// Site (d): `hc_{attn,ffn}_up` (`FWHT_256`, online `D_256 + H_256`, strictly exempts `hc_head` and `blk.40`).
struct SiteDHcUpSpec {
  uint32_t layer_idx = 0u;
  uint32_t num_backbone_layers = Qwen4Config::num_hidden_layers;
  bool is_ffn = false;
  bool is_hc_head = false;                                     // Must be false (hc_head strictly exempt!)
  uint32_t rows = Qwen4Config::hc_count * Qwen4Config::hidden_size;  // 8192
  uint32_t hc_lowrank = Qwen4Config::hc_lowrank;               // 256
  float* w_up = nullptr;                                       // [rows, hc_lowrank]
};

Result<void> fold_site_d_hc_up(const SiteDHcUpSpec& spec, TensorRotationMeta& w_up_meta_out);

/// Site (e): QSA `o_proj` (`attn_output.weight`, `FWHT_4096`, online `D_4096 + H_4096`, exempts `blk.40`).
struct SiteEQsaOutSpec {
  uint32_t layer_idx = 0u;
  uint32_t num_backbone_layers = Qwen4Config::num_hidden_layers;
  uint32_t hidden_size = Qwen4Config::hidden_size;             // 2048
  uint32_t qsa_q_dim = Qwen4Config::qsa_num_attention_heads * Qwen4Config::qsa_head_dim;  // 4096
  float* wo = nullptr;                                         // [hidden_size, qsa_q_dim]
};

Result<void> fold_site_e_qsa_out(const SiteEQsaOutSpec& spec, TensorRotationMeta& wo_meta_out);

}  // namespace arcjet::pack
