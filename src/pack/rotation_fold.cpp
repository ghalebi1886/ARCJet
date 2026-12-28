#include "arcjet/rotation_fold.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>

namespace arcjet::pack {

namespace {

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

bool contains(std::string_view s, std::string_view needle) noexcept {
  return s.find(needle) != std::string_view::npos;
}

bool parse_blk_layer_idx(std::string_view name, uint32_t& out_layer) noexcept {
  if (!starts_with(name, "blk.")) return false;
  size_t pos = 4u;
  if (pos >= name.size() || name[pos] < '0' || name[pos] > '9') return false;
  uint64_t val = 0ULL;
  while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
    val = val * 10ULL + static_cast<uint64_t>(name[pos] - '0');
    if (val > 1000000ULL) return false;
    ++pos;
  }
  if (pos >= name.size() || name[pos] != '.') return false;
  out_layer = static_cast<uint32_t>(val);
  return true;
}

bool mul_u32_checked(uint32_t a, uint32_t b, uint32_t& out) noexcept {
  const uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
  if (prod > std::numeric_limits<uint32_t>::max()) return false;
  out = static_cast<uint32_t>(prod);
  return true;
}

Result<void> validate_sign_vector(const float* signs, uint64_t len, const char* ctx) {
  if (!signs || len == 0ULL) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             std::string(ctx) + ": null or empty sign vector");
  }
  for (uint64_t i = 0ULL; i < len; ++i) {
    if (signs[i] != 1.0f && signs[i] != -1.0f) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               std::string(ctx) + ": sign entry must be exact +1.0f or -1.0f");
    }
  }
  return Result<void>::Ok();
}

Result<void> resolve_hc_shared_signs(const float* explicit_stream_signs,
                                     uint32_t hc_count,
                                     uint32_t hidden_size,
                                     uint32_t seed_id,
                                     std::vector<float>& shared_signs_out) {
  if (hc_count == 0u || hidden_size == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "resolve_hc_shared_signs: zero hc_count or hidden_size");
  }
  shared_signs_out.resize(hidden_size);
  if (explicit_stream_signs != nullptr) {
    auto vr = validate_hc_shared_signs(explicit_stream_signs, hc_count, hidden_size);
    if (!vr.ok()) return vr;
    std::memcpy(shared_signs_out.data(), explicit_stream_signs,
                static_cast<size_t>(hidden_size) * sizeof(float));
  } else {
    fill_rotation_signs_f32(seed_id, hidden_size, shared_signs_out.data());
  }
  return Result<void>::Ok();
}

Result<void> validate_hc_down_targets(const HcDownInjectTargets& t, const char* ctx) {
  const bool has_fused = (t.w_down_inject != nullptr && t.down_inject_rows > 0u);
  const bool has_split =
      (t.w_down != nullptr && t.down_rows > 0u && t.w_inject != nullptr && t.inject_rows > 0u);
  if (!has_fused && !has_split) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        std::string(ctx) +
            ": MUST provide w_down_inject or (w_down, w_inject) to absorb hc.w_norm D_2048 signs");
  }
  return Result<void>::Ok();
}

void right_fold_tiled_col_signs_inplace(float* w_nk,
                                        uint32_t rows,
                                        uint32_t cols,
                                        const float* block_signs,
                                        uint32_t block_len) noexcept {
  for (uint32_t r = 0u; r < rows; ++r) {
    float* row = w_nk + static_cast<size_t>(r) * cols;
    for (uint32_t c = 0u; c < cols; ++c) {
      if (block_signs[c % block_len] < 0.0f) {
        row[c] = -row[c];
      }
    }
  }
}

Result<void> fold_hc_down_inject_coupled(const HcDownInjectTargets& t,
                                         uint32_t hc_count,
                                         uint32_t hidden_size,
                                         const std::vector<float>& shared_signs,
                                         uint32_t seed_id,
                                         TensorRotationMeta& hc_down_meta_out) {
  hc_down_meta_out = TensorRotationMeta{};

  uint32_t flat = 0u;
  if (!mul_u32_checked(hc_count, hidden_size, flat)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Site (c3): hc_count*hidden overflow");
  }
  if (!t.apply_fwht) {
    // Trunk-only (c1)/(c2): absorb diag(D,D,D,D) column signs into hc_down/hc_inject so they
    // cancel the D_2048 folded into hc.w_norm[4, 2048] with zero runtime FWHT cost!
    if (t.w_down_inject != nullptr) {
      right_fold_tiled_col_signs_inplace(t.w_down_inject, t.down_inject_rows, flat,
                                         shared_signs.data(), hidden_size);
    } else {
      right_fold_tiled_col_signs_inplace(t.w_down, t.down_rows, flat, shared_signs.data(),
                                         hidden_size);
      right_fold_tiled_col_signs_inplace(t.w_inject, t.inject_rows, flat, shared_signs.data(),
                                         hidden_size);
    }
    return Result<void>::Ok();
  }
  if (t.w_down_inject != nullptr) {
    auto r = right_rotate_matrix_inplace(t.w_down_inject, t.down_inject_rows, flat,
                                         RotationKind::FWHT_2048, shared_signs.data(),
                                         hidden_size);
    if (!r.ok()) return r;
  } else {
    auto r = right_rotate_matrix_inplace(t.w_down, t.down_rows, flat, RotationKind::FWHT_2048,
                                         shared_signs.data(), hidden_size);
    if (!r.ok()) return r;
    r = right_rotate_matrix_inplace(t.w_inject, t.inject_rows, flat, RotationKind::FWHT_2048,
                                    shared_signs.data(), hidden_size);
    if (!r.ok()) return r;
  }
  hc_down_meta_out = TensorRotationMeta{RotationKind::FWHT_2048, seed_id, /*signs_online=*/false};
  return Result<void>::Ok();
}

}  // namespace

bool is_qwen4_rotation_exempt(const std::string& tensor_name,
                              uint32_t num_backbone_layers) noexcept {
  const std::string_view sv(tensor_name);
  if (sv == "output.weight" || sv == "token_embd.weight") return true;
  if (starts_with(sv, "output_hc_") || starts_with(sv, "hc_head_")) return true;
  if (contains(sv, "hc_head")) return true;
  if (contains(sv, "ple_")) return true;
  if (contains(sv, "nextn.")) return true;

  uint32_t layer_idx = 0u;
  if (parse_blk_layer_idx(sv, layer_idx) && layer_idx >= num_backbone_layers) {
    return true;
  }
  return false;
}

Result<void> validate_hc_shared_signs(const float* stream_signs,
                                      uint32_t hc_count,
                                      uint32_t hidden_size) {
  if (!stream_signs || hc_count == 0u || hidden_size == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "validate_hc_shared_signs: null pointer or zero dimension");
  }
  const uint64_t total_len = static_cast<uint64_t>(hc_count) * static_cast<uint64_t>(hidden_size);
  auto vr = validate_sign_vector(stream_signs, total_len, "validate_hc_shared_signs");
  if (!vr.ok()) return vr;

  for (uint32_t s = 1u; s < hc_count; ++s) {
    const float* row = stream_signs + static_cast<size_t>(s) * hidden_size;
    for (uint32_t d = 0u; d < hidden_size; ++d) {
      if (row[d] != stream_signs[d]) {
        return Result<void>::Err(
            ErrorCode::INVALID_ARGUMENT,
            "HC stream sign mismatch: stream " + std::to_string(s) + " differs from stream 0 at "
            "channel " + std::to_string(d) + " (must satisfy D_0 = D_1 = D_2 = D_3)");
      }
    }
  }
  return Result<void>::Ok();
}

void fill_rotation_signs_f32(uint32_t seed_id, uint32_t dim, float* out_signs) noexcept {
  if (!out_signs) return;
  for (uint32_t i = 0u; i < dim; ++i) {
    out_signs[i] = rotation_sign_f32(seed_id, i);
  }
}

Result<void> right_rotate_matrix_inplace(float* w_nk,
                                         uint32_t rows,
                                         uint32_t cols,
                                         RotationKind kind,
                                         const float* signs,
                                         uint32_t signs_len) {
  if (kind == RotationKind::NONE) return Result<void>::Ok();
  const uint32_t B = rotation_block_size(kind);
  if (!w_nk || rows == 0u || cols == 0u || B == 0u || (cols % B) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "right_rotate_matrix_inplace: invalid matrix shape or rotation kind");
  }
  if (signs != nullptr) {
    if (signs_len != cols && signs_len != B) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "right_rotate_matrix_inplace: signs_len must equal cols or block");
    }
    auto vr = validate_sign_vector(signs, signs_len, "right_rotate_matrix_inplace");
    if (!vr.ok()) return vr;
  }

  std::vector<double> buf(B);
  const uint32_t num_blocks = cols / B;
  for (uint32_t r = 0u; r < rows; ++r) {
    float* row = w_nk + static_cast<size_t>(r) * cols;
    for (uint32_t b = 0u; b < num_blocks; ++b) {
      const uint32_t off = b * B;
      for (uint32_t i = 0u; i < B; ++i) {
        double v = static_cast<double>(row[off + i]);
        if (signs != nullptr) {
          const uint32_t si = (signs_len == B) ? i : (off + i);
          v *= static_cast<double>(signs[si]);
        }
        buf[i] = v;
      }
      if (!fwht_inplace_f64(buf.data(), B)) {
        return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "fwht_inplace_f64 failed");
      }
      for (uint32_t i = 0u; i < B; ++i) {
        row[off + i] = static_cast<float>(buf[i]);
      }
    }
  }
  return Result<void>::Ok();
}

Result<void> left_fold_rows_inplace(float* w_nk,
                                    uint32_t rows,
                                    uint32_t cols,
                                    const float* row_signs) {
  if (!w_nk || rows == 0u || cols == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "left_fold_rows_inplace: null matrix or zero shape");
  }
  auto vr = validate_sign_vector(row_signs, rows, "left_fold_rows_inplace");
  if (!vr.ok()) return vr;
  for (uint32_t r = 0u; r < rows; ++r) {
    if (row_signs[r] == 1.0f) continue;
    float* row = w_nk + static_cast<size_t>(r) * cols;
    for (uint32_t c = 0u; c < cols; ++c) {
      row[c] = -row[c];
    }
  }
  return Result<void>::Ok();
}

Result<void> fold_vector_signs_inplace(float* v, uint32_t len, const float* signs) {
  if (!v || len == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "fold_vector_signs_inplace: null vector or zero length");
  }
  auto vr = validate_sign_vector(signs, len, "fold_vector_signs_inplace");
  if (!vr.ok()) return vr;
  for (uint32_t i = 0u; i < len; ++i) {
    if (signs[i] < 0.0f) v[i] = -v[i];
  }
  return Result<void>::Ok();
}

Result<void> fold_site_a_ssm_out(const SiteASsmOutSpec& spec, TensorRotationMeta& w_out_meta_out) {
  w_out_meta_out = TensorRotationMeta{};
  if (spec.layer_idx >= spec.num_backbone_layers) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (a): MTP / non-backbone layer is exempt from rotation");
  }
  if (spec.hidden_size == 0u || spec.num_v_heads == 0u || spec.head_v_dim == 0u ||
      !spec.ssm_norm_in || !spec.ssm_norm_untied_out || !spec.w_out) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (a): null pointer or zero dimension");
  }
  uint32_t v_dim = 0u;
  if (!mul_u32_checked(spec.num_v_heads, spec.head_v_dim, v_dim) || v_dim != 4096u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (a): expected num_v_heads * head_v_dim == 4096 for FWHT_4096");
  }
  if (spec.ssm_norm_in_len != spec.head_v_dim && spec.ssm_norm_in_len != v_dim) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "Site (a): ssm_norm_in_len must equal head_v_dim (tied) or v_dim (untied)");
  }

  const uint32_t seed = rotation_derive_seed(rotation_site_tag::kSiteA, spec.layer_idx);
  std::vector<float> signs(v_dim);
  fill_rotation_signs_f32(seed, v_dim, signs.data());

  // Untie [head_v_dim] -> [4096] (or copy already-untied [4096]) and fold D_4096 offline.
  spec.ssm_norm_untied_out->resize(v_dim);
  for (uint32_t hv = 0u; hv < spec.num_v_heads; ++hv) {
    for (uint32_t d = 0u; d < spec.head_v_dim; ++d) {
      const uint32_t j = hv * spec.head_v_dim + d;
      const float base =
          (spec.ssm_norm_in_len == v_dim) ? spec.ssm_norm_in[j] : spec.ssm_norm_in[d];
      (*spec.ssm_norm_untied_out)[j] = base * signs[j];
    }
  }

  // Right-rotate ssm_out [hidden_size, 4096] by D_4096 * H_4096.
  auto r = right_rotate_matrix_inplace(spec.w_out, spec.hidden_size, v_dim, RotationKind::FWHT_4096,
                                       signs.data(), v_dim);
  if (!r.ok()) return r;

  w_out_meta_out = TensorRotationMeta{RotationKind::FWHT_4096, seed, /*signs_online=*/false};
  return Result<void>::Ok();
}

Result<void> fold_site_b_swiglu_down(const SiteBSwigluDownSpec& spec,
                                     TensorRotationMeta& w_down_meta_out) {
  w_down_meta_out = TensorRotationMeta{};
  if (spec.layer_idx >= spec.num_backbone_layers) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (b): MTP / non-backbone layer is exempt from rotation");
  }
  if (spec.hidden_size == 0u || spec.inter_size != 512u || spec.num_experts == 0u ||
      !spec.w_up_exps || !spec.w_down_exps) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (b): invalid dimensions or null weight pointers (inter must be 512)");
  }
  if (spec.is_shared_expert && spec.num_experts != 1u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (b): shared expert must have num_experts == 1");
  }

  const uint32_t tag =
      spec.is_shared_expert ? rotation_site_tag::kSiteBShared : rotation_site_tag::kSiteBMoe;
  const size_t up_stride = static_cast<size_t>(spec.inter_size) * spec.hidden_size;
  const size_t down_stride = static_cast<size_t>(spec.hidden_size) * spec.inter_size;
  std::vector<float> signs(spec.inter_size);

  const uint32_t tensor_seed = rotation_derive_seed(tag, spec.layer_idx, 0u);
  for (uint32_t e = 0u; e < spec.num_experts; ++e) {
    const uint32_t eseed = rotation_derive_seed(tag, spec.layer_idx, e);
    fill_rotation_signs_f32(eseed, spec.inter_size, signs.data());

    // Fold per-expert D_512 into rows of W_up[e]: SiLU(W_gate u) * ((D W_up) u) == D * SwiGLU(u).
    auto r = left_fold_rows_inplace(spec.w_up_exps + static_cast<size_t>(e) * up_stride,
                                    spec.inter_size, spec.hidden_size, signs.data());
    if (!r.ok()) return r;

    // Right-rotate W_down[e] by D_512 * H_512.
    r = right_rotate_matrix_inplace(spec.w_down_exps + static_cast<size_t>(e) * down_stride,
                                    spec.hidden_size, spec.inter_size, RotationKind::FWHT_512,
                                    signs.data(), spec.inter_size);
    if (!r.ok()) return r;
  }

  // Runtime applies sign-free H_512 (per-expert signs are already folded offline into W_up).
  w_down_meta_out = TensorRotationMeta{RotationKind::FWHT_512, tensor_seed, /*signs_online=*/false};
  return Result<void>::Ok();
}

Result<void> fold_site_c1_attn_trunk(const SiteC1AttnTrunkSpec& spec,
                                     SiteC1RotationMetas& metas_out) {
  metas_out = SiteC1RotationMetas{};
  if (spec.layer_idx >= spec.num_backbone_layers) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (c1): MTP / non-backbone layer is exempt from rotation");
  }
  if (spec.hc_count != 4u || spec.hidden_size != 2048u || !spec.hc_attn_w_norm) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (c1): requires hc_count==4, hidden_size==2048, non-null w_norm");
  }

  // Validate ALL mandatory attention trunk consumers BEFORE mutating any tensor!
  if (!spec.is_qsa) {
    const bool has_qkvz = (spec.w_qkvz != nullptr && spec.qkvz_rows > 0u);
    const bool has_qkv_z =
        (spec.w_qkv != nullptr && spec.qkv_rows > 0u && spec.w_z != nullptr && spec.z_rows > 0u);
    if (!has_qkvz && !has_qkv_z) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "Site (c1) DeltaNet: requires w_qkvz or both (w_qkv, w_z) with non-zero rows");
    }
    const bool has_ba = (spec.w_beta_alpha != nullptr && spec.beta_alpha_rows > 0u);
    const bool has_b_a = (spec.w_beta != nullptr && spec.beta_rows > 0u &&
                          spec.w_alpha != nullptr && spec.alpha_rows > 0u);
    if (!has_ba && !has_b_a) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "Site (c1) DeltaNet (Trap 4): MUST co-rotate w_beta_alpha (or w_beta + w_alpha)");
    }
  } else {
    if (!spec.wq || spec.wq_rows == 0u || !spec.wk || spec.wk_rows == 0u || !spec.wv ||
        spec.wv_rows == 0u || !spec.idx_q_proj || spec.idx_q_rows == 0u || !spec.idx_k_proj ||
        spec.idx_k_rows == 0u) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "Site (c1) QSA: MUST co-rotate all 5 consumers (wq, wk, wv, idx_q_proj, idx_k_proj)");
    }
  }
  auto vr_c3 = validate_hc_down_targets(spec.hc_down, "Site (c3) attn");
  if (!vr_c3.ok()) return vr_c3;

  const uint32_t seed = rotation_derive_seed(rotation_site_tag::kSiteC1, spec.layer_idx);
  std::vector<float> shared_signs;
  auto sr = resolve_hc_shared_signs(spec.explicit_stream_signs, spec.hc_count, spec.hidden_size,
                                    seed, shared_signs);
  if (!sr.ok()) return sr;

  // Fold IDENTICAL D_2048 into all 4 streams of hc_attn.w_norm[4, 2048].
  for (uint32_t s = 0u; s < spec.hc_count; ++s) {
    auto r = fold_vector_signs_inplace(
        spec.hc_attn_w_norm + static_cast<size_t>(s) * spec.hidden_size, spec.hidden_size,
        shared_signs.data());
    if (!r.ok()) return r;
  }

  // Right-rotate ALL attention trunk consumers by D_2048 * H_2048.
  if (!spec.is_qsa) {
    if (spec.w_qkvz != nullptr) {
      auto r = right_rotate_matrix_inplace(spec.w_qkvz, spec.qkvz_rows, spec.hidden_size,
                                           RotationKind::FWHT_2048, shared_signs.data(),
                                           spec.hidden_size);
      if (!r.ok()) return r;
    } else {
      auto r = right_rotate_matrix_inplace(spec.w_qkv, spec.qkv_rows, spec.hidden_size,
                                           RotationKind::FWHT_2048, shared_signs.data(),
                                           spec.hidden_size);
      if (!r.ok()) return r;
      r = right_rotate_matrix_inplace(spec.w_z, spec.z_rows, spec.hidden_size,
                                      RotationKind::FWHT_2048, shared_signs.data(),
                                      spec.hidden_size);
      if (!r.ok()) return r;
    }
    if (spec.w_beta_alpha != nullptr) {
      auto r = right_rotate_matrix_inplace(spec.w_beta_alpha, spec.beta_alpha_rows,
                                           spec.hidden_size, RotationKind::FWHT_2048,
                                           shared_signs.data(), spec.hidden_size);
      if (!r.ok()) return r;
    } else {
      auto r = right_rotate_matrix_inplace(spec.w_beta, spec.beta_rows, spec.hidden_size,
                                           RotationKind::FWHT_2048, shared_signs.data(),
                                           spec.hidden_size);
      if (!r.ok()) return r;
      r = right_rotate_matrix_inplace(spec.w_alpha, spec.alpha_rows, spec.hidden_size,
                                      RotationKind::FWHT_2048, shared_signs.data(),
                                      spec.hidden_size);
      if (!r.ok()) return r;
    }
  } else {
    auto rot_qsa = [&](float* w, uint32_t rows) -> Result<void> {
      return right_rotate_matrix_inplace(w, rows, spec.hidden_size, RotationKind::FWHT_2048,
                                         shared_signs.data(), spec.hidden_size);
    };
    auto r = rot_qsa(spec.wq, spec.wq_rows);
    if (!r.ok()) return r;
    r = rot_qsa(spec.wk, spec.wk_rows);
    if (!r.ok()) return r;
    r = rot_qsa(spec.wv, spec.wv_rows);
    if (!r.ok()) return r;
    r = rot_qsa(spec.idx_q_proj, spec.idx_q_rows);
    if (!r.ok()) return r;
    r = rot_qsa(spec.idx_k_proj, spec.idx_k_rows);
    if (!r.ok()) return r;
  }

  // Optional coupled Site (c3): hc_attn_down + hc_attn_inject share exact same D_2048!
  auto c3r = fold_hc_down_inject_coupled(spec.hc_down, spec.hc_count, spec.hidden_size,
                                         shared_signs, seed, metas_out.hc_down_meta);
  if (!c3r.ok()) return c3r;

  metas_out.trunk_meta = TensorRotationMeta{RotationKind::FWHT_2048, seed, /*signs_online=*/false};
  return Result<void>::Ok();
}

Result<void> fold_site_c2_ffn_trunk(const SiteC2FfnTrunkSpec& spec,
                                    SiteC2RotationMetas& metas_out) {
  metas_out = SiteC2RotationMetas{};
  if (spec.layer_idx >= spec.num_backbone_layers) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (c2): MTP / non-backbone layer is exempt from rotation");
  }
  if (spec.hc_count != 4u || spec.hidden_size != 2048u || spec.num_experts == 0u ||
      spec.moe_inter_size == 0u || spec.shared_inter_size == 0u || !spec.hc_ffn_w_norm) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (c2): invalid dimensions or null hc_ffn_w_norm");
  }
  uint32_t total_exp_rows = 0u;
  if (!mul_u32_checked(spec.num_experts, spec.moe_inter_size, total_exp_rows)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (c2): num_experts * moe_inter_size overflow");
  }

  // Validate ALL 6 mandatory FFN trunk consumers BEFORE mutating any tensor (Trap 5!).
  if (!spec.w_exp_gate || !spec.w_exp_up || !spec.w_sh_gate || !spec.w_sh_up || !spec.w_router ||
      !spec.w_sh_gate_scalar) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "Site (c2) (Trap 5): MUST co-rotate all 6 FFN trunk consumers "
        "(w_exp_gate, w_exp_up, w_sh_gate, w_sh_up, w_router, AND w_sh_gate_scalar)");
  }
  auto vr_c3 = validate_hc_down_targets(spec.hc_down, "Site (c3) ffn");
  if (!vr_c3.ok()) return vr_c3;

  const uint32_t seed = rotation_derive_seed(rotation_site_tag::kSiteC2, spec.layer_idx);
  std::vector<float> shared_signs;
  auto sr = resolve_hc_shared_signs(spec.explicit_stream_signs, spec.hc_count, spec.hidden_size,
                                    seed, shared_signs);
  if (!sr.ok()) return sr;

  // Fold IDENTICAL D_2048 into all 4 streams of hc_ffn.w_norm[4, 2048].
  for (uint32_t s = 0u; s < spec.hc_count; ++s) {
    auto r = fold_vector_signs_inplace(
        spec.hc_ffn_w_norm + static_cast<size_t>(s) * spec.hidden_size, spec.hidden_size,
        shared_signs.data());
    if (!r.ok()) return r;
  }

  // Right-rotate routed MoE gate & up across all experts.
  auto r = right_rotate_matrix_inplace(spec.w_exp_gate, total_exp_rows, spec.hidden_size,
                                       RotationKind::FWHT_2048, shared_signs.data(),
                                       spec.hidden_size);
  if (!r.ok()) return r;
  r = right_rotate_matrix_inplace(spec.w_exp_up, total_exp_rows, spec.hidden_size,
                                  RotationKind::FWHT_2048, shared_signs.data(), spec.hidden_size);
  if (!r.ok()) return r;

  // Right-rotate shared expert gate & up, router, AND w_sh_gate_scalar (Trap 5!).
  r = right_rotate_matrix_inplace(spec.w_sh_gate, spec.shared_inter_size, spec.hidden_size,
                                  RotationKind::FWHT_2048, shared_signs.data(), spec.hidden_size);
  if (!r.ok()) return r;
  r = right_rotate_matrix_inplace(spec.w_sh_up, spec.shared_inter_size, spec.hidden_size,
                                  RotationKind::FWHT_2048, shared_signs.data(), spec.hidden_size);
  if (!r.ok()) return r;
  r = right_rotate_matrix_inplace(spec.w_router, spec.num_experts, spec.hidden_size,
                                  RotationKind::FWHT_2048, shared_signs.data(), spec.hidden_size);
  if (!r.ok()) return r;
  r = right_rotate_matrix_inplace(spec.w_sh_gate_scalar, 1u, spec.hidden_size,
                                  RotationKind::FWHT_2048, shared_signs.data(), spec.hidden_size);
  if (!r.ok()) return r;

  // Optional coupled Site (c3): hc_ffn_down + hc_ffn_inject share exact same D_2048!
  auto c3r = fold_hc_down_inject_coupled(spec.hc_down, spec.hc_count, spec.hidden_size,
                                         shared_signs, seed, metas_out.hc_down_meta);
  if (!c3r.ok()) return c3r;

  metas_out.trunk_meta = TensorRotationMeta{RotationKind::FWHT_2048, seed, /*signs_online=*/false};
  return Result<void>::Ok();
}

Result<void> fold_site_d_hc_up(const SiteDHcUpSpec& spec, TensorRotationMeta& w_up_meta_out) {
  w_up_meta_out = TensorRotationMeta{};
  if (spec.is_hc_head) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (d): hc_head is strictly exempt from rotation");
  }
  if (spec.layer_idx >= spec.num_backbone_layers) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (d): MTP / non-backbone layer is exempt from rotation");
  }
  if (spec.rows == 0u || spec.hc_lowrank != 256u || !spec.w_up) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (d): requires rows>0, hc_lowrank==256, non-null w_up");
  }

  const uint32_t tag = spec.is_ffn ? rotation_site_tag::kSiteDFfn : rotation_site_tag::kSiteDAttn;
  const uint32_t seed = rotation_derive_seed(tag, spec.layer_idx);
  std::vector<float> signs(spec.hc_lowrank);
  fill_rotation_signs_f32(seed, spec.hc_lowrank, signs.data());

  auto r = right_rotate_matrix_inplace(spec.w_up, spec.rows, spec.hc_lowrank,
                                       RotationKind::FWHT_256, signs.data(), spec.hc_lowrank);
  if (!r.ok()) return r;

  // SiLU is not odd -> D_256 cannot fold into W_down, so runtime applies D_256 + H_256 online!
  w_up_meta_out = TensorRotationMeta{RotationKind::FWHT_256, seed, /*signs_online=*/true};
  return Result<void>::Ok();
}

Result<void> fold_site_e_qsa_out(const SiteEQsaOutSpec& spec, TensorRotationMeta& wo_meta_out) {
  wo_meta_out = TensorRotationMeta{};
  if (spec.layer_idx >= spec.num_backbone_layers) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (e): MTP / non-backbone layer is exempt from rotation");
  }
  if (spec.hidden_size == 0u || spec.qsa_q_dim != 4096u || !spec.wo) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Site (e): requires hidden_size>0, qsa_q_dim==4096, non-null wo");
  }

  const uint32_t seed = rotation_derive_seed(rotation_site_tag::kSiteE, spec.layer_idx);
  std::vector<float> signs(spec.qsa_q_dim);
  fill_rotation_signs_f32(seed, spec.qsa_q_dim, signs.data());

  auto r = right_rotate_matrix_inplace(spec.wo, spec.hidden_size, spec.qsa_q_dim,
                                       RotationKind::FWHT_4096, signs.data(), spec.qsa_q_dim);
  if (!r.ok()) return r;

  // QSA output gate is non-linear -> runtime applies D_4096 + H_4096 online!
  wo_meta_out = TensorRotationMeta{RotationKind::FWHT_4096, seed, /*signs_online=*/true};
  return Result<void>::Ok();
}

}  // namespace arcjet::pack
