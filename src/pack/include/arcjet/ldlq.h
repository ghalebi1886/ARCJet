#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "arcjet/format.h"
#include "arcjet/repack_xe.h"
#include "arcjet/types.h"

namespace arcjet::pack {

/// Exact reversed-Cholesky factorization of a regularized symmetric positive-definite Hessian:
///   `H[order, order] = Lam * diag(D) * Lam^T`
/// where `Lam` is unit upper-triangular (`Lam[t, t] = 1`, `Lam[i, j] = 0` for `i > j`) and
/// `D[t] > 0` are the one-sided prediction error variances in elimination order `0..cols-1`.
///
/// For any weight quantization error row `e = w_hat - w` (permuted as `e_p[t] = e[order[t]]`):
///   `e * H * e^T = sum_{t=0}^{cols-1} D[t] * (e_p[t] + sum_{j < t} e_p[j] * Lam[j, t])^2`
/// so quantizing column `order[t]` aims at `w[order[t]] - sum_{j < t} e_p[j] * Lam[j, t]`
/// weighted by `D[t]`.
struct LdlqFactor {
  uint32_t cols = 0;
  std::vector<uint32_t> order;      // Elimination order -> natural column index [cols]
  std::vector<uint32_t> inv_order;  // Natural column index -> elimination position [cols]
  std::vector<double> lam;          // Row-major [cols, cols] unit upper-triangular factor
  std::vector<double> d;            // Positive diagonal pivots [cols]
  double applied_ridge_rel = 0.0;   // Effective relative ridge lambda applied to mean(diag(H))
};

/// Builds a hardware-group-preserving descending activation-energy elimination order:
///   1. Partitions `[0, cols)` into contiguous scale groups `[g * group_size, min(cols, (g+1)*group_size))`.
///   2. Orders groups by descending group trace `sum_{c in group} H[c, c]`.
///   3. Orders columns within each group by descending `H[c, c]`.
/// Every contiguous hardware group remains contiguous in elimination order so group scale/zero-point
/// optimization sees 100% of inter-group error feedback with zero runtime column permutation.
std::vector<uint32_t> build_group_act_order(const double* h_kk,
                                            uint32_t cols,
                                            uint16_t group_size);

/// Factors symmetric `[cols, cols]` Hessian `h_kk` into `H[order, order] = Lam * diag(D) * Lam^T`
/// via reversed FP64 Cholesky (never inverting `H`).
/// - When `order == nullptr`, uses natural column order `0, 1, ..., cols - 1`.
/// - Adds `ridge_rel * (tr(H) / cols) * I` before factoring (`ridge_rel == 0.0` performs exact
///   undamped factorization when `H` is already SPD, escalating minimally only if a pivot <= 0).
Result<LdlqFactor> factor_hessian_ldlq(const double* h_kk,
                                       uint32_t cols,
                                       double ridge_rel = 0.0,
                                       const uint32_t* order = nullptr);

/// Result of shrinkage + ridge regularization of a layer or routed-expert Hessian.
struct RegularizedHessian {
  std::vector<double> h;    // Regularized symmetric positive-definite [cols, cols] matrix
  double rho = 0.0;         // Shrinkage weight on trace-matched pooled covariance T_pool in [0, 1]
  double lambda_rel = 0.0;  // Relative identity ridge added: lambda_rel * (tr / cols) * I
};

/// Exact out-of-sample one-sided prediction error variance `J(H_hat; H_eval) = tr(Lam^-1 H_eval Lam^-T)`
/// per unit quantization cell noise, evaluated against a `[cols, cols]` test covariance `h_eval_kk`.
Result<double> ldlq_innovation_loss(const LdlqFactor& factor,
                                    const double* h_eval_kk,
                                    uint32_t cols);

/// Same out-of-sample innovation loss evaluated directly on `[n_rows, cols]` held-out activation rows.
Result<double> ldlq_innovation_loss_rows(const LdlqFactor& factor,
                                         const float* x_eval_tk,
                                         uint64_t n_rows,
                                         uint32_t cols);

/// Analytic inverse-Wishart posterior shrinkage for sparse MoE experts (or dense layers when
/// `t_pool_kk == nullptr`):
///   `H_hat = (1 - rho*) S_own + rho* T_0 + lambda * mu * I`,  `rho* = nu / (nu + n_own)`
/// where `T_0 = T_pool * (tr(S_own) / tr(T_pool))` and default `nu = 0.7 * cols`.
/// Handles `n_own == 0` (unrouted expert) cleanly by setting `rho* = 1.0` on `T_pool`.
Result<RegularizedHessian> regularize_hessian(const double* s_own_kk,
                                              uint64_t n_own,
                                              const double* t_pool_kk,
                                              uint32_t cols,
                                              double prior_nu = -1.0,
                                              double fixed_lambda_rel = -1.0);

/// Data-driven 2-fold held-out innovation regularizer (matching `xt_probe.py::regularise`):
/// splits `x_tk` (`[n_tokens, cols]`) into calibration and validation halves, picks `(rho, lambda)`
/// minimizing `ldlq_innovation_loss_rows`, rescales `(nu, lambda)` to full `n_tokens`, and returns `H_hat`.
Result<RegularizedHessian> regularize_hessian_heldout(const float* x_tk,
                                                      uint64_t n_tokens,
                                                      uint32_t cols,
                                                      const double* t_pool_kk = nullptr,
                                                      const uint32_t* order = nullptr);

/// Result of Qronos least-squares upstream-error target correction (`W* = W + W E[(x - xq)^T xq] H^-1`).
struct QronosTargetResult {
  std::vector<float> w_star;     // Corrected target weights [rows, cols] (equals input W if !applied)
  bool applied = false;          // True iff correction lowered held-out activation error (e1 < e0)
  double sqnr_before_db = 0.0;   // Held-out activation-only SQNR before correction (dB)
  double sqnr_after_db = 0.0;    // Held-out activation-only SQNR with 1st-half correction (dB)
};

/// Solves `x * H = b` for row vector(s) `b_rk` (`[rows, cols]`) using an existing `LdlqFactor`
/// (`H[ord, ord] = Lam * D * Lam^T`) without inverting `H`.
Result<void> solve_hessian_rows_ldlq(const LdlqFactor& factor,
                                     const double* b_rk,
                                     uint64_t rows,
                                     double* x_out_rk);

/// Computes Qronos corrected weight target `W* = W + W E[(x - xq)^T xq] H^-1`, gated on held-out
/// second-half tokens `[n/2, n)` so sparse experts never overfit (`xt_probe.py::corrected_target`).
Result<QronosTargetResult> compute_qronos_target(const float* w_nk,
                                                 uint64_t rows,
                                                 uint32_t cols,
                                                 const float* x_float_tk,
                                                 const float* x_quant_tk,
                                                 uint64_t num_tokens,
                                                 const double* h_reg_kk);

/// Fixed-grid scalar LDLQ row quantizer (`q = clamp(rint(y / step), q_min, q_max) * step`)
/// following `factor` (`y_t = w[ord[t]] - sum_{j < t} (w_hat[ord[j]] - w[ord[j]]) * Lam[j, t]`).
Result<void> ldlq_quantize_row_fixed_step(const double* w_k,
                                          const LdlqFactor& factor,
                                          double step,
                                          int32_t q_min,
                                          int32_t q_max,
                                          double* w_hat_out_k);

/// Prepares a group-aligned `LdlqFactor` for `quantize_f32_to_xe_ldlq` (`group_size` in
/// `{32, 64, 128}`), optionally transforming `H` into the block-32 FWHT domain when
/// `hadamard_w4 == true` and using group+intra-group descending `diag(H)` pivot order when
/// `act_order == true`.
Result<LdlqFactor> prepare_ldlq_factor_for_group(const double* h_reg_kk,
                                                 uint32_t cols,
                                                 uint16_t group_size,
                                                 double extra_ridge_rel = 0.0,
                                                 bool act_order = true,
                                                 bool hadamard_w4 = false);

/// Block-LDLQ error-feedback quantizer packing directly into existing zero-spill Xe-Tile formats:
///   - `W4_XE` (`group_size` = 32 or 128, symmetric or Plane-3 `asymmetric_w4`)
///   - `W6_XE` & `W5_XE` (`group_size` = 32 or 64, symmetric or 0-extra-byte `scale_word_zp`)
///   - `W8_XE` (`group_size` = 32 or 128, native or `w8_fake_quant` scale-word ZP/sym probe modes)
/// Decodes bit-identically through `dequant_xe_to_f32`, `cpu::dequant_matrix`, and all live Xe kernels
/// with zero runtime GPU kernel changes. Output is 100% deterministic across `qopts.threads`.
Result<void> quantize_f32_to_xe_ldlq(ArcjetDType dst_dtype,
                                     uint16_t group_size,
                                     uint64_t n,
                                     uint64_t k,
                                     const float* src,
                                     const LdlqFactor& factor,
                                     std::vector<uint8_t>& dst,
                                     const QuantizeOptions& qopts = {});

/// True iff Block-LDLQ can pack `dtype` (`W4_XE`, `W5_XE`, `W6_XE`, native `W8_XE`, or a
/// `W8_XE` fake-quant mode). `factor_group_size_out` receives the scale-group size the
/// `LdlqFactor` must be prepared with (the fake-quant group for `w8_fake_quant` modes).
bool ldlq_target_group_size(ArcjetDType dtype,
                            uint16_t group_size,
                            W8ContainerMode w8_fake_quant,
                            uint16_t& factor_group_size_out) noexcept;

/// Streaming loader & bounded-RAM layer cache for `--dump-hessian <dir>` directories
/// (`blk.<l>.dense.ajhs`, `blk.<l>.mlp_routed.ajmr`, and standalone `<tensor>.ajhs` files).
/// Keeps at most ONE layer's dense covariances & routed token stream resident in RAM (`<< 2 GiB`).
///
/// Basis convention: Hessians are captured on a pack WITHOUT offline smoothing folds
/// (`--shexp-smooth`, `--ssm-norm-smooth-shared`, `--untie-ssm-norm`) and in runtime DeltaNet
/// V-head order. When the target pack folds a diagonal scale `s` and permutation `pi` into a
/// tensor's input (`x'_p = s[pi[p]] * x[pi[p]]`), pass `col_scales = s` and `col_perm = pi`.
class LdlqHessianStore {
 public:
  LdlqHessianStore();
  ~LdlqHessianStore();

  LdlqHessianStore(const LdlqHessianStore&) = delete;
  LdlqHessianStore& operator=(const LdlqHessianStore&) = delete;

  /// Opens and validates a `--hessian <dir>` directory.
  Result<void> open(const std::string& dir, uint32_t num_hidden_layers);
  bool is_open() const noexcept;

  /// Loads raw `[cols, cols]` mean covariance `S / row_count` + `row_count` for a dense tensor
  /// (resolving shared site aliases like `blk.<l>.attn_in` and `blk.<l>.mlp_in`).
  /// Returns `Ok(false)` cleanly when no Hessian exists for `canonical_name`.
  Result<bool> load_dense_covariance(const std::string& canonical_name,
                                     uint32_t expected_cols,
                                     std::vector<double>& cov_out,
                                     uint64_t& row_count_out);

  /// Prepares (or fetches from the 1-layer cache) the regularized `LdlqFactor` for a 2D dense
  /// tensor (`col_scales` and `col_perm` optionally transform `H` when offline D-folds/perms ran).
  /// Returns `Ok(nullptr)` when `canonical_name` has no Hessian in `dir`.
  /// `factor_group_size` comes from `ldlq_target_group_size`. The returned pointer stays valid
  /// until a factor of another layer is requested.
  Result<const LdlqFactor*> get_dense_factor(const std::string& canonical_name,
                                             uint32_t cols,
                                             uint16_t factor_group_size,
                                             const float* col_scales = nullptr,
                                             const uint32_t* col_perm = nullptr,
                                             bool hadamard_w4 = false);

  /// Returns true if layer `layer_idx` has a routed MoE token stream (`blk.<l>.mlp_routed.ajmr`).
  /// When `canonical_name` is non-empty, also checks that it names a routed `_exps.weight` tensor of `layer_idx`.
  bool has_layer_routed_moe(uint32_t layer_idx,
                            const std::string& canonical_name = {}) const noexcept;

  /// Builds the pooled-shrinkage `LdlqFactor` (`rho* = nu / (nu + N_e)`) for expert `expert_idx`
  /// of `blk.<l>.ffn_{gate,up}_exps.weight`. Thread-safe across concurrent expert workers once
  /// `prepare_layer_moe(layer_idx, ...)` has been called.
  Result<void> prepare_layer_moe(uint32_t layer_idx, uint32_t hidden_cols, uint32_t num_experts);

  Result<LdlqFactor> build_moe_gate_up_factor(uint32_t layer_idx,
                                              uint32_t expert_idx,
                                              uint32_t hidden_cols,
                                              uint16_t factor_group_size,
                                              bool hadamard_w4 = false) const;

  /// Returns the number of calibration tokens routed to `expert_idx` on prepared `layer_idx`.
  uint64_t routed_expert_token_count(uint32_t layer_idx, uint32_t expert_idx) const noexcept;

  /// Quantizes one routed expert `e` of `blk.<l>.ffn_down_exps.weight` (`[hidden_rows, inter_cols]`)
  /// using pooled-shrinkage LDLQ (shrinking `S_e` toward expert `e`'s own all-token SwiGLU prior
  /// `T_down(e)` in expert `e`'s private intermediate basis) + optional held-out-gated Qronos
  /// upstream-error target correction `W*` computed from `w_gate_f32` vs `w_gate_deq_f32` and
  /// `w_up_f32` vs `w_up_deq_f32` (both in natural input basis).
  /// Thread-safe across concurrent expert workers once `prepare_layer_moe(layer_idx, ...)` ran.
  Result<void> quantize_moe_down_expert(uint32_t layer_idx,
                                        uint32_t expert_idx,
                                        ArcjetDType dst_dtype,
                                        uint16_t group_size,
                                        uint64_t hidden_rows,
                                        uint64_t inter_cols,
                                        uint64_t hidden_cols,
                                        const float* w_down_f32,
                                        const float* w_gate_f32,
                                        const float* w_up_f32,
                                        const float* w_gate_deq_f32,
                                        const float* w_up_deq_f32,
                                        std::vector<uint8_t>& dst,
                                        const QuantizeOptions& qopts,
                                        bool enable_qronos = true) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Writes a standalone single-tensor `.ajhs` covariance file (`<path>`) for unit tests or tools.
Result<void> write_single_ajhs_file(const std::string& path,
                                    const std::string& tensor_key,
                                    uint32_t cols,
                                    uint64_t row_count,
                                    const double* mean_or_sum_cov_kk,
                                    bool input_is_mean = true);

}  // namespace arcjet::pack
