#include "arcjet/ldlq.h"

#include "arcjet/format_io.h"
#include "arcjet/kquant_xe.h"
#include "arcjet/safetensors_reader.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>

namespace arcjet::pack {

std::vector<uint32_t> build_group_act_order(const double* h_kk,
                                            uint32_t cols,
                                            uint16_t group_size) {
  std::vector<uint32_t> ord(cols);
  std::iota(ord.begin(), ord.end(), 0u);
  if (h_kk == nullptr || cols <= 1u) return ord;

  const uint32_t gs = (group_size == 0u) ? cols : static_cast<uint32_t>(group_size);
  const uint32_t num_full_groups = cols / gs;
  const bool has_tail = (cols % gs) != 0u;
  const uint32_t total_groups = num_full_groups + (has_tail ? 1u : 0u);

  std::vector<double> grp_trace(total_groups, 0.0);
  for (uint32_t g = 0; g < total_groups; ++g) {
    const uint32_t c0 = g * gs;
    const uint32_t c1 = std::min<uint32_t>(cols, c0 + gs);
    double sum = 0.0;
    for (uint32_t c = c0; c < c1; ++c) {
      const double v = h_kk[static_cast<size_t>(c) * cols + c];
      if (std::isfinite(v) && v > 0.0) sum += v;
    }
    grp_trace[g] = sum;
  }

  // Sort full groups by descending activation trace; keep any partial tail group at the end so
  // every preceding block of `gs` indices aligns 1:1 with a full hardware scale group.
  std::vector<uint32_t> grp_ord(total_groups);
  std::iota(grp_ord.begin(), grp_ord.end(), 0u);
  std::stable_sort(grp_ord.begin(), grp_ord.begin() + num_full_groups,
                   [&](uint32_t a, uint32_t b) { return grp_trace[a] > grp_trace[b]; });

  ord.clear();
  ord.reserve(cols);
  std::vector<uint32_t> local_cols;
  local_cols.reserve(gs);
  for (uint32_t g : grp_ord) {
    const uint32_t c0 = g * gs;
    const uint32_t c1 = std::min<uint32_t>(cols, c0 + gs);
    local_cols.resize(c1 - c0);
    std::iota(local_cols.begin(), local_cols.end(), c0);
    std::stable_sort(local_cols.begin(), local_cols.end(), [&](uint32_t a, uint32_t b) {
      const double da = h_kk[static_cast<size_t>(a) * cols + a];
      const double db = h_kk[static_cast<size_t>(b) * cols + b];
      const double sa = std::isfinite(da) ? da : -1.0;
      const double sb = std::isfinite(db) ? db : -1.0;
      return sa > sb;
    });
    ord.insert(ord.end(), local_cols.begin(), local_cols.end());
  }
  return ord;
}

Result<LdlqFactor> factor_hessian_ldlq(const double* h_kk,
                                       uint32_t cols,
                                       double ridge_rel,
                                       const uint32_t* order) {
  if (h_kk == nullptr || cols == 0u) {
    return Result<LdlqFactor>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "factor_hessian_ldlq: null h_kk or cols == 0");
  }
  if (!std::isfinite(ridge_rel) || ridge_rel < 0.0) {
    return Result<LdlqFactor>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "factor_hessian_ldlq: ridge_rel must be finite and >= 0");
  }

  LdlqFactor out;
  out.cols = cols;
  out.order.resize(cols);
  out.inv_order.assign(cols, UINT32_MAX);
  if (order == nullptr) {
    for (uint32_t i = 0; i < cols; ++i) {
      out.order[i] = i;
      out.inv_order[i] = i;
    }
  } else {
    for (uint32_t i = 0; i < cols; ++i) {
      const uint32_t c = order[i];
      if (c >= cols || out.inv_order[c] != UINT32_MAX) {
        return Result<LdlqFactor>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "factor_hessian_ldlq: order is not a valid permutation");
      }
      out.order[i] = c;
      out.inv_order[c] = i;
    }
  }

  const size_t kk = static_cast<size_t>(cols) * cols;
  // Build reversed symmetric matrix H_rev[u, v] = 0.5 * (H[ord[K-1-u], ord[K-1-v]] + sym).
  std::vector<double> h_rev(kk, 0.0);
  double trace = 0.0;
  for (uint32_t u = 0; u < cols; ++u) {
    const uint32_t cu = out.order[cols - 1u - u];
    for (uint32_t v = 0; v <= u; ++v) {
      const uint32_t cv = out.order[cols - 1u - v];
      const double a = h_kk[static_cast<size_t>(cu) * cols + cv];
      const double b = h_kk[static_cast<size_t>(cv) * cols + cu];
      if (!std::isfinite(a) || !std::isfinite(b)) {
        return Result<LdlqFactor>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "factor_hessian_ldlq: non-finite entry in Hessian");
      }
      const double sym = 0.5 * (a + b);
      h_rev[static_cast<size_t>(u) * cols + v] = sym;
      h_rev[static_cast<size_t>(v) * cols + u] = sym;
      if (u == v) trace += sym;
    }
  }

  out.lam.assign(kk, 0.0);
  out.d.assign(cols, 1.0);

  // Degenerate zero-energy Hessian (e.g. dead expert without pooled prior) -> identity fallback.
  if (!(trace > 0.0)) {
    for (uint32_t t = 0; t < cols; ++t) {
      out.lam[static_cast<size_t>(t) * cols + t] = 1.0;
    }
    out.applied_ridge_rel = ridge_rel;
    return Result<LdlqFactor>::Ok(std::move(out));
  }

  const double mu = trace / static_cast<double>(cols);
  std::vector<double> chol(kk, 0.0);
  std::vector<double> inv_diag(cols, 0.0);

  double cur_ridge = ridge_rel;
  bool factored = false;
  for (int attempt = 0; attempt < 16; ++attempt) {
    const double ridge_abs = cur_ridge * mu;
    const double min_pivot = (cur_ridge == 0.0) ? (1e-30 * mu) : (1e-13 * mu);
    bool ok = true;

    for (uint32_t i = 0; i < cols; ++i) {
      double* ci = chol.data() + static_cast<size_t>(i) * cols;
      const double* hi = h_rev.data() + static_cast<size_t>(i) * cols;
      double row_sq = 0.0;
      for (uint32_t j = 0; j < i; ++j) {
        const double* cj = chol.data() + static_cast<size_t>(j) * cols;
        double dot = 0.0;
        for (uint32_t m = 0; m < j; ++m) {
          dot += ci[m] * cj[m];
        }
        const double val = (hi[j] - dot) * inv_diag[j];
        ci[j] = val;
        row_sq += val * val;
      }
      const double diag_sq = (hi[i] + ridge_abs) - row_sq;
      if (!std::isfinite(diag_sq) || !(diag_sq > min_pivot)) {
        ok = false;
        break;
      }
      const double c_ii = std::sqrt(diag_sq);
      ci[i] = c_ii;
      inv_diag[i] = 1.0 / c_ii;
    }

    if (ok) {
      factored = true;
      break;
    }
    cur_ridge = (cur_ridge <= 0.0) ? 1e-6 : std::max(cur_ridge * 4.0, 1e-5);
  }

  if (!factored) {
    return Result<LdlqFactor>::Err(ErrorCode::INTERNAL_ERROR,
                                   "factor_hessian_ldlq: Cholesky failed to stabilize");
  }

  out.applied_ridge_rel = cur_ridge;
  for (uint32_t u = 0; u < cols; ++u) {
    const uint32_t t = cols - 1u - u;
    const double c_uu = chol[static_cast<size_t>(u) * cols + u];
    const double inv_cuu = inv_diag[u];
    out.d[t] = c_uu * c_uu;
    out.lam[static_cast<size_t>(t) * cols + t] = 1.0;
    for (uint32_t i = u + 1u; i < cols; ++i) {
      const uint32_t j = cols - 1u - i;
      out.lam[static_cast<size_t>(j) * cols + t] =
          chol[static_cast<size_t>(i) * cols + u] * inv_cuu;
    }
  }
  return Result<LdlqFactor>::Ok(std::move(out));
}

namespace {

void compute_sample_cov_f64(const float* x_tk,
                            uint64_t n_rows,
                            uint32_t cols,
                            std::vector<double>& out_kk,
                            double& trace_out) {
  const size_t kk = static_cast<size_t>(cols) * cols;
  out_kk.assign(kk, 0.0);
  trace_out = 0.0;
  if (x_tk == nullptr || n_rows == 0ULL || cols == 0u) return;

  uint64_t valid_rows = 0ULL;
  for (uint64_t r = 0; r < n_rows; ++r) {
    const float* xr = x_tk + static_cast<size_t>(r) * cols;
    bool finite_row = true;
    for (uint32_t c = 0; c < cols; ++c) {
      if (!std::isfinite(xr[c])) {
        finite_row = false;
        break;
      }
    }
    if (!finite_row) continue;
    ++valid_rows;
    for (uint32_t i = 0; i < cols; ++i) {
      const double xi = static_cast<double>(xr[i]);
      double* row_i = out_kk.data() + static_cast<size_t>(i) * cols;
      for (uint32_t j = i; j < cols; ++j) {
        row_i[j] += xi * static_cast<double>(xr[j]);
      }
    }
  }
  if (valid_rows == 0ULL) return;
  const double inv_n = 1.0 / static_cast<double>(valid_rows);
  for (uint32_t i = 0; i < cols; ++i) {
    for (uint32_t j = i; j < cols; ++j) {
      const double v = out_kk[static_cast<size_t>(i) * cols + j] * inv_n;
      out_kk[static_cast<size_t>(i) * cols + j] = v;
      out_kk[static_cast<size_t>(j) * cols + i] = v;
    }
    trace_out += out_kk[static_cast<size_t>(i) * cols + i];
  }
}

bool sym_trace_and_validate(const double* mat_kk, uint32_t cols, double& trace_out) noexcept {
  trace_out = 0.0;
  if (mat_kk == nullptr || cols == 0u) return false;
  for (uint32_t i = 0; i < cols; ++i) {
    const double d = mat_kk[static_cast<size_t>(i) * cols + i];
    if (!std::isfinite(d)) return false;
    trace_out += d;
  }
  return std::isfinite(trace_out);
}

}  // namespace

Result<double> ldlq_innovation_loss(const LdlqFactor& factor,
                                    const double* h_eval_kk,
                                    uint32_t cols) {
  if (h_eval_kk == nullptr || cols == 0u || factor.cols != cols ||
      factor.lam.size() != static_cast<size_t>(cols) * cols ||
      factor.order.size() != cols) {
    return Result<double>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ldlq_innovation_loss: invalid factor or h_eval_kk");
  }

  const size_t kk = static_cast<size_t>(cols) * cols;
  std::vector<double> y(kk, 0.0);
  std::vector<double> phi(kk, 0.0);
  for (uint32_t i = 0; i < cols; ++i) {
    phi[static_cast<size_t>(i) * cols + i] = 1.0;
    const uint32_t ci = factor.order[i];
    for (uint32_t j = 0; j <= i; ++j) {
      const uint32_t cj = factor.order[j];
      const double a = h_eval_kk[static_cast<size_t>(ci) * cols + cj];
      const double b = h_eval_kk[static_cast<size_t>(cj) * cols + ci];
      if (!std::isfinite(a) || !std::isfinite(b)) {
        return Result<double>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "ldlq_innovation_loss: non-finite entry in h_eval_kk");
      }
      const double sym = 0.5 * (a + b);
      y[static_cast<size_t>(i) * cols + j] = sym;
      y[static_cast<size_t>(j) * cols + i] = sym;
    }
  }

  // Solve unit upper-triangular Lam * Y = M and Lam * Phi = I simultaneously via stride-1 SAXPY.
  for (uint32_t ii = cols; ii > 0u; --ii) {
    const uint32_t i = ii - 1u;
    const double* lam_i = factor.lam.data() + static_cast<size_t>(i) * cols;
    double* y_i = y.data() + static_cast<size_t>(i) * cols;
    double* phi_i = phi.data() + static_cast<size_t>(i) * cols;
    for (uint32_t t = i + 1u; t < cols; ++t) {
      const double l_it = lam_i[t];
      if (l_it == 0.0) continue;
      const double* y_t = y.data() + static_cast<size_t>(t) * cols;
      for (uint32_t j = 0; j < cols; ++j) {
        y_i[j] -= l_it * y_t[j];
      }
      const double* phi_t = phi.data() + static_cast<size_t>(t) * cols;
      for (uint32_t j = t; j < cols; ++j) {
        phi_i[j] -= l_it * phi_t[j];
      }
    }
  }

  double loss = 0.0;
  for (uint32_t i = 0; i < cols; ++i) {
    const double* y_i = y.data() + static_cast<size_t>(i) * cols;
    const double* phi_i = phi.data() + static_cast<size_t>(i) * cols;
    for (uint32_t j = i; j < cols; ++j) {
      loss += y_i[j] * phi_i[j];
    }
  }
  return Result<double>::Ok(loss);
}

Result<double> ldlq_innovation_loss_rows(const LdlqFactor& factor,
                                         const float* x_eval_tk,
                                         uint64_t n_rows,
                                         uint32_t cols) {
  if (x_eval_tk == nullptr || n_rows == 0ULL || cols == 0u || factor.cols != cols ||
      factor.lam.size() != static_cast<size_t>(cols) * cols ||
      factor.order.size() != cols) {
    return Result<double>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ldlq_innovation_loss_rows: invalid arguments");
  }

  std::vector<double> z(cols, 0.0);
  double total_sq = 0.0;
  uint64_t valid_rows = 0ULL;
  for (uint64_t r = 0; r < n_rows; ++r) {
    const float* xr = x_eval_tk + static_cast<size_t>(r) * cols;
    bool ok_row = true;
    for (uint32_t i = 0; i < cols; ++i) {
      const float v = xr[factor.order[i]];
      if (!std::isfinite(v)) {
        ok_row = false;
        break;
      }
      z[i] = static_cast<double>(v);
    }
    if (!ok_row) continue;
    ++valid_rows;

    for (uint32_t ii = cols; ii > 0u; --ii) {
      const uint32_t i = ii - 1u;
      const double* lam_i = factor.lam.data() + static_cast<size_t>(i) * cols;
      double acc = z[i];
      for (uint32_t t = i + 1u; t < cols; ++t) {
        acc -= lam_i[t] * z[t];
      }
      z[i] = acc;
      total_sq += acc * acc;
    }
  }
  if (valid_rows == 0ULL) {
    return Result<double>::Err(ErrorCode::INVALID_ARGUMENT,
                               "ldlq_innovation_loss_rows: zero finite rows");
  }
  return Result<double>::Ok(total_sq / static_cast<double>(valid_rows));
}

Result<RegularizedHessian> regularize_hessian(const double* s_own_kk,
                                              uint64_t n_own,
                                              const double* t_pool_kk,
                                              uint32_t cols,
                                              double prior_nu,
                                              double fixed_lambda_rel) {
  if (cols == 0u) {
    return Result<RegularizedHessian>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "regularize_hessian: cols == 0");
  }
  double tr_own = 0.0;
  const bool valid_own_ptr = (s_own_kk != nullptr) && sym_trace_and_validate(s_own_kk, cols, tr_own);
  if (s_own_kk != nullptr && !valid_own_ptr) {
    return Result<RegularizedHessian>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "regularize_hessian: non-finite s_own_kk");
  }
  double tr_pool = 0.0;
  const bool valid_pool_ptr =
      (t_pool_kk != nullptr) && sym_trace_and_validate(t_pool_kk, cols, tr_pool);
  if (t_pool_kk != nullptr && !valid_pool_ptr) {
    return Result<RegularizedHessian>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "regularize_hessian: non-finite t_pool_kk");
  }

  const bool has_own = valid_own_ptr && (n_own > 0ULL) && (tr_own > 0.0);
  const bool has_pool = valid_pool_ptr && (tr_pool > 0.0);
  const size_t kk = static_cast<size_t>(cols) * cols;

  RegularizedHessian out;
  out.h.assign(kk, 0.0);
  if (!has_own && !has_pool) {
    for (uint32_t i = 0; i < cols; ++i) out.h[static_cast<size_t>(i) * cols + i] = 1.0;
    out.rho = 0.0;
    out.lambda_rel = 0.0;
    return Result<RegularizedHessian>::Ok(std::move(out));
  }

  const double nu = (prior_nu >= 0.0) ? prior_nu : (0.7 * static_cast<double>(cols));
  double rho = 0.0;
  double pool_scale = 1.0;
  if (!has_own && has_pool) {
    rho = 1.0;
    pool_scale = 1.0;
  } else if (has_own && !has_pool) {
    rho = 0.0;
  } else {
    rho = (nu > 0.0) ? (nu / (nu + static_cast<double>(n_own))) : 0.0;
    pool_scale = tr_own / tr_pool;
  }

  double tr_blend = 0.0;
  for (uint32_t i = 0; i < cols; ++i) {
    for (uint32_t j = 0; j <= i; ++j) {
      double v = 0.0;
      if (has_own && rho < 1.0) {
        const double so = 0.5 * (s_own_kk[static_cast<size_t>(i) * cols + j] +
                                 s_own_kk[static_cast<size_t>(j) * cols + i]);
        if (!std::isfinite(so)) {
          return Result<RegularizedHessian>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "regularize_hessian: non-finite s_own_kk entry");
        }
        v += (1.0 - rho) * so;
      }
      if (has_pool && rho > 0.0) {
        const double tp = 0.5 * (t_pool_kk[static_cast<size_t>(i) * cols + j] +
                                 t_pool_kk[static_cast<size_t>(j) * cols + i]);
        if (!std::isfinite(tp)) {
          return Result<RegularizedHessian>::Err(ErrorCode::INVALID_ARGUMENT,
                                                 "regularize_hessian: non-finite t_pool_kk entry");
        }
        v += rho * pool_scale * tp;
      }
      out.h[static_cast<size_t>(i) * cols + j] = v;
      out.h[static_cast<size_t>(j) * cols + i] = v;
      if (i == j) tr_blend += v;
    }
  }

  double lam = 0.01;
  if (fixed_lambda_rel >= 0.0) {
    if (!std::isfinite(fixed_lambda_rel)) {
      return Result<RegularizedHessian>::Err(ErrorCode::INVALID_ARGUMENT,
                                             "regularize_hessian: non-finite fixed_lambda_rel");
    }
    lam = fixed_lambda_rel;
  } else if (has_pool) {
    const double n_eff = static_cast<double>(n_own) + std::max(nu, 1.0);
    lam = std::clamp(0.02 * std::sqrt(static_cast<double>(cols) / n_eff), 0.005, 0.15);
  } else {
    const double ratio = static_cast<double>(cols) / std::max<double>(1.0, static_cast<double>(n_own));
    lam = std::clamp(0.03 * ratio, 0.01, 1.0);
  }

  const double mu = std::max(tr_blend / static_cast<double>(cols), 1e-30);
  for (uint32_t i = 0; i < cols; ++i) {
    out.h[static_cast<size_t>(i) * cols + i] += lam * mu;
  }
  out.rho = rho;
  out.lambda_rel = lam;
  return Result<RegularizedHessian>::Ok(std::move(out));
}

Result<RegularizedHessian> regularize_hessian_heldout(const float* x_tk,
                                                      uint64_t n_tokens,
                                                      uint32_t cols,
                                                      const double* t_pool_kk,
                                                      const uint32_t* order) {
  if (cols == 0u) {
    return Result<RegularizedHessian>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "regularize_hessian_heldout: cols == 0");
  }
  if (x_tk == nullptr || n_tokens < 8ULL) {
    std::vector<double> s_small;
    double tr_small = 0.0;
    if (x_tk != nullptr && n_tokens > 0ULL) {
      compute_sample_cov_f64(x_tk, n_tokens, cols, s_small, tr_small);
    }
    return regularize_hessian(s_small.empty() ? nullptr : s_small.data(), n_tokens, t_pool_kk, cols);
  }

  double tr_pool = 0.0;
  const bool has_pool =
      (t_pool_kk != nullptr) && sym_trace_and_validate(t_pool_kk, cols, tr_pool) && (tr_pool > 0.0);
  if (t_pool_kk != nullptr && !sym_trace_and_validate(t_pool_kk, cols, tr_pool)) {
    return Result<RegularizedHessian>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "regularize_hessian_heldout: non-finite t_pool_kk");
  }

  const uint64_t n_val_half = n_tokens / 2ULL;
  const uint64_t n_a = n_tokens - n_val_half;
  const uint64_t n_b = std::min<uint64_t>(n_val_half, 1500ULL);
  const float* x_a = x_tk;
  const float* x_b = x_tk + static_cast<size_t>(n_a) * cols;

  std::vector<double> s_a;
  double tr_a = 0.0;
  compute_sample_cov_f64(x_a, n_a, cols, s_a, tr_a);
  if (!(tr_a > 0.0)) {
    return regularize_hessian(nullptr, 0ULL, t_pool_kk, cols);
  }

  static constexpr double kRhosPool[] = {0.0, 0.2, 0.4, 0.6, 0.8};
  static constexpr double kRhosNoPool[] = {0.0};
  static constexpr double kLams[] = {0.003, 0.01, 0.03, 0.1, 0.3};
  const double* rhos = has_pool ? kRhosPool : kRhosNoPool;
  const size_t num_rhos = has_pool ? 5u : 1u;

  const size_t kk = static_cast<size_t>(cols) * cols;
  const double mu_a = std::max(tr_a / static_cast<double>(cols), 1e-30);
  const double pool_scale_a = has_pool ? (tr_a / tr_pool) : 0.0;
  std::vector<double> h_cand(kk, 0.0);

  double best_loss = std::numeric_limits<double>::infinity();
  double best_rho = has_pool ? 0.4 : 0.0;
  double best_lam = 0.03;

  for (size_t ri = 0; ri < num_rhos; ++ri) {
    const double rho = rhos[ri];
    for (double lam : kLams) {
      for (size_t idx = 0; idx < kk; ++idx) {
        h_cand[idx] = (1.0 - rho) * s_a[idx] + (rho > 0.0 ? (rho * pool_scale_a * t_pool_kk[idx]) : 0.0);
      }
      for (uint32_t i = 0; i < cols; ++i) {
        h_cand[static_cast<size_t>(i) * cols + i] += lam * mu_a;
      }
      auto f_res = factor_hessian_ldlq(h_cand.data(), cols, 0.0, order);
      if (!f_res.ok()) continue;
      auto j_res = ldlq_innovation_loss_rows(f_res.value(), x_b, n_b, cols);
      if (!j_res.ok()) continue;
      if (j_res.value() < best_loss) {
        best_loss = j_res.value();
        best_rho = rho;
        best_lam = lam;
      }
    }
  }

  // Rescale equivalent prior sample size `nu` and ridge `lam` to full token count `n_tokens`.
  const double nu =
      (best_rho > 0.0) ? (best_rho * static_cast<double>(n_a) / std::max(1.0 - best_rho, 1e-9))
                       : 0.0;
  const double rho_full =
      (best_rho > 0.0) ? (nu / (nu + static_cast<double>(n_tokens))) : 0.0;
  const double lam_full =
      best_lam * std::sqrt(static_cast<double>(n_a) / static_cast<double>(n_tokens));

  std::vector<double> s_full;
  double tr_full = 0.0;
  compute_sample_cov_f64(x_tk, n_tokens, cols, s_full, tr_full);
  if (!(tr_full > 0.0)) {
    return regularize_hessian(nullptr, 0ULL, t_pool_kk, cols);
  }

  RegularizedHessian out;
  out.h.resize(kk, 0.0);
  const double pool_scale_full = has_pool ? (tr_full / tr_pool) : 0.0;
  const double mu_full = std::max(tr_full / static_cast<double>(cols), 1e-30);
  for (size_t idx = 0; idx < kk; ++idx) {
    out.h[idx] = (1.0 - rho_full) * s_full[idx] +
                 (rho_full > 0.0 ? (rho_full * pool_scale_full * t_pool_kk[idx]) : 0.0);
  }
  for (uint32_t i = 0; i < cols; ++i) {
    out.h[static_cast<size_t>(i) * cols + i] += lam_full * mu_full;
  }
  out.rho = rho_full;
  out.lambda_rel = lam_full;
  return Result<RegularizedHessian>::Ok(std::move(out));
}

Result<void> solve_hessian_rows_ldlq(const LdlqFactor& factor,
                                     const double* b_rk,
                                     uint64_t rows,
                                     double* x_out_rk) {
  const uint32_t cols = factor.cols;
  if (cols == 0u || factor.lam.size() != static_cast<size_t>(cols) * cols ||
      factor.d.size() != cols || factor.order.size() != cols) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "solve_hessian_rows_ldlq: invalid LdlqFactor");
  }
  if (rows == 0ULL) return Result<void>::Ok();
  if (b_rk == nullptr || x_out_rk == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "solve_hessian_rows_ldlq: null buffer pointer");
  }

  std::vector<double> u(cols, 0.0);
  for (uint64_t r = 0; r < rows; ++r) {
    const double* b_row = b_rk + static_cast<size_t>(r) * cols;
    double* x_row = x_out_rk + static_cast<size_t>(r) * cols;

    for (uint32_t t = 0; t < cols; ++t) {
      const double bv = b_row[factor.order[t]];
      if (!std::isfinite(bv)) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "solve_hessian_rows_ldlq: non-finite RHS entry");
      }
      u[t] = bv;
    }

    // 1. Solve u * Lam^T = b_ord (back-substitution from cols-1 down to 0).
    for (uint32_t tt = cols; tt > 0u; --tt) {
      const uint32_t t = tt - 1u;
      const double* lam_t = factor.lam.data() + static_cast<size_t>(t) * cols;
      double acc = u[t];
      for (uint32_t s = t + 1u; s < cols; ++s) {
        acc -= lam_t[s] * u[s];
      }
      u[t] = acc;
    }

    // 2. Divide by positive pivots D[t].
    for (uint32_t t = 0; t < cols; ++t) {
      const double dt = factor.d[t];
      u[t] = (dt > 0.0) ? (u[t] / dt) : 0.0;
    }

    // 3. Solve x_ord * Lam = v via stride-1 forward SAXPY.
    for (uint32_t j = 0; j < cols; ++j) {
      const double xj = u[j];
      if (xj == 0.0) continue;
      const double* lam_j = factor.lam.data() + static_cast<size_t>(j) * cols;
      for (uint32_t t = j + 1u; t < cols; ++t) {
        u[t] -= xj * lam_j[t];
      }
    }

    for (uint32_t t = 0; t < cols; ++t) {
      x_row[factor.order[t]] = u[t];
    }
  }
  return Result<void>::Ok();
}

Result<QronosTargetResult> compute_qronos_target(const float* w_nk,
                                                 uint64_t rows,
                                                 uint32_t cols,
                                                 const float* x_float_tk,
                                                 const float* x_quant_tk,
                                                 uint64_t num_tokens,
                                                 const double* h_reg_kk) {
  if (w_nk == nullptr || h_reg_kk == nullptr || rows == 0ULL || cols == 0u) {
    return Result<QronosTargetResult>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "compute_qronos_target: invalid arguments");
  }

  const size_t nk = static_cast<size_t>(rows) * cols;
  for (size_t i = 0; i < nk; ++i) {
    if (!std::isfinite(w_nk[i])) {
      return Result<QronosTargetResult>::Err(ErrorCode::INVALID_ARGUMENT,
                                             "compute_qronos_target: non-finite weight");
    }
  }
  QronosTargetResult out;
  out.w_star.assign(w_nk, w_nk + nk);
  if (x_float_tk == nullptr || x_quant_tk == nullptr || num_tokens < 4ULL) {
    return Result<QronosTargetResult>::Ok(std::move(out));
  }

  auto fac_res = factor_hessian_ldlq(h_reg_kk, cols, 0.0, nullptr);
  if (!fac_res.ok()) {
    return Result<QronosTargetResult>::Err(fac_res.error(), fac_res.message());
  }
  const LdlqFactor& fac = fac_res.value();

  const uint64_t n_half = num_tokens / 2ULL;
  const size_t kk = static_cast<size_t>(cols) * cols;

  auto fit_delta_w = [&](uint64_t t0, uint64_t t1, std::vector<double>& dw_out) -> Result<bool> {
    std::vector<double> delta_xx(kk, 0.0);
    uint64_t valid = 0ULL;
    for (uint64_t t = t0; t < t1; ++t) {
      const float* xf = x_float_tk + static_cast<size_t>(t) * cols;
      const float* xq = x_quant_tk + static_cast<size_t>(t) * cols;
      bool ok_t = true;
      for (uint32_t c = 0; c < cols; ++c) {
        if (!std::isfinite(xf[c]) || !std::isfinite(xq[c])) {
          ok_t = false;
          break;
        }
      }
      if (!ok_t) continue;
      ++valid;
      for (uint32_t i = 0; i < cols; ++i) {
        const double diff_i = static_cast<double>(xf[i]) - static_cast<double>(xq[i]);
        if (diff_i == 0.0) continue;
        double* drow = delta_xx.data() + static_cast<size_t>(i) * cols;
        for (uint32_t j = 0; j < cols; ++j) {
          drow[j] += diff_i * static_cast<double>(xq[j]);
        }
      }
    }
    if (valid == 0ULL) return Result<bool>::Ok(false);
    const double inv_v = 1.0 / static_cast<double>(valid);
    for (double& v : delta_xx) v *= inv_v;

    // B[r, j] = sum_k W[r, k] * delta_xx[k, j]
    std::vector<double> rhs(nk, 0.0);
    for (uint64_t r = 0; r < rows; ++r) {
      const float* wr = w_nk + static_cast<size_t>(r) * cols;
      double* br = rhs.data() + static_cast<size_t>(r) * cols;
      for (uint32_t k = 0; k < cols; ++k) {
        const double wk = static_cast<double>(wr[k]);
        if (wk == 0.0) continue;
        const double* dk = delta_xx.data() + static_cast<size_t>(k) * cols;
        for (uint32_t j = 0; j < cols; ++j) {
          br[j] += wk * dk[j];
        }
      }
    }
    dw_out.assign(nk, 0.0);
    auto sr = solve_hessian_rows_ldlq(fac, rhs.data(), rows, dw_out.data());
    if (!sr.ok()) return Result<bool>::Err(sr.error(), sr.message());
    return Result<bool>::Ok(true);
  };

  std::vector<double> dw_half;
  auto fit_half = fit_delta_w(0ULL, n_half, dw_half);
  if (!fit_half.ok()) return Result<QronosTargetResult>::Err(fit_half.error(), fit_half.message());
  if (!fit_half.value()) return Result<QronosTargetResult>::Ok(std::move(out));

  // Score candidate W + dw_half on held-out tokens [n_half, min(num_tokens, n_half + 2048)).
  const uint64_t val_end = std::min<uint64_t>(num_tokens, n_half + 2048ULL);
  constexpr double kMaxF32AsF64 = static_cast<double>(std::numeric_limits<float>::max());
  std::vector<float> w_cand(nk);
  for (size_t i = 0; i < nk; ++i) {
    const double cand_v = static_cast<double>(w_nk[i]) + dw_half[i];
    if (!std::isfinite(cand_v) || std::fabs(cand_v) > kMaxF32AsF64) {
      return Result<QronosTargetResult>::Ok(std::move(out));
    }
    w_cand[i] = static_cast<float>(cand_v);
  }

  double y_sq = 0.0;
  double e0 = 0.0;
  double e1 = 0.0;
  for (uint64_t t = n_half; t < val_end; ++t) {
    const float* xf = x_float_tk + static_cast<size_t>(t) * cols;
    const float* xq = x_quant_tk + static_cast<size_t>(t) * cols;
    bool ok_t = true;
    for (uint32_t c = 0; c < cols; ++c) {
      if (!std::isfinite(xf[c]) || !std::isfinite(xq[c])) {
        ok_t = false;
        break;
      }
    }
    if (!ok_t) continue;
    for (uint64_t r = 0; r < rows; ++r) {
      const float* wr = w_nk + static_cast<size_t>(r) * cols;
      const float* vcr = w_cand.data() + static_cast<size_t>(r) * cols;
      double y_ref = 0.0;
      double y_q0 = 0.0;
      double y_q1 = 0.0;
      for (uint32_t c = 0; c < cols; ++c) {
        const double xfc = static_cast<double>(xf[c]);
        const double xqc = static_cast<double>(xq[c]);
        y_ref += static_cast<double>(wr[c]) * xfc;
        y_q0 += static_cast<double>(wr[c]) * xqc;
        y_q1 += static_cast<double>(vcr[c]) * xqc;
      }
      y_sq += y_ref * y_ref;
      const double d0 = y_ref - y_q0;
      const double d1 = y_ref - y_q1;
      e0 += d0 * d0;
      e1 += d1 * d1;
    }
  }

  auto to_db = [](double ratio) noexcept -> double {
    return -10.0 * std::log10(std::max(ratio, 1e-30));
  };
  if (y_sq > 0.0) {
    out.sqnr_before_db = to_db(e0 / y_sq);
    out.sqnr_after_db = to_db(e1 / y_sq);
  }

  if (y_sq > 0.0 && e1 < e0) {
    std::vector<double> dw_full;
    auto fit_full = fit_delta_w(0ULL, num_tokens, dw_full);
    if (!fit_full.ok()) {
      return Result<QronosTargetResult>::Err(fit_full.error(), fit_full.message());
    }
    if (fit_full.value()) {
      std::vector<float> w_full(nk);
      bool all_finite = true;
      for (size_t i = 0; i < nk; ++i) {
        const double full_v = static_cast<double>(w_nk[i]) + dw_full[i];
        if (!std::isfinite(full_v) || std::fabs(full_v) > kMaxF32AsF64) {
          all_finite = false;
          break;
        }
        w_full[i] = static_cast<float>(full_v);
      }
      if (all_finite) {
        out.w_star = std::move(w_full);
        out.applied = true;
      }
    }
  }
  return Result<QronosTargetResult>::Ok(std::move(out));
}

Result<void> ldlq_quantize_row_fixed_step(const double* w_k,
                                          const LdlqFactor& factor,
                                          double step,
                                          int32_t q_min,
                                          int32_t q_max,
                                          double* w_hat_out_k) {
  const uint32_t cols = factor.cols;
  if (w_k == nullptr || w_hat_out_k == nullptr || cols == 0u ||
      factor.lam.size() != static_cast<size_t>(cols) * cols ||
      factor.order.size() != cols || !(step > 0.0) || !std::isfinite(step) || q_min > q_max) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "ldlq_quantize_row_fixed_step: invalid arguments");
  }

  std::vector<double> y(cols, 0.0);
  for (uint32_t t = 0; t < cols; ++t) {
    y[t] = w_k[factor.order[t]];
  }
  const double inv_step = 1.0 / step;
  const double lo = static_cast<double>(q_min);
  const double hi = static_cast<double>(q_max);

  for (uint32_t t = 0; t < cols; ++t) {
    const double q_idx = std::clamp(std::nearbyint(y[t] * inv_step), lo, hi);
    const double q_val = q_idx * step;
    const uint32_t c = factor.order[t];
    w_hat_out_k[c] = q_val;
    const double err = q_val - w_k[c];
    if (err == 0.0) continue;
    const double* lam_t = factor.lam.data() + static_cast<size_t>(t) * cols;
    for (uint32_t s = t + 1u; s < cols; ++s) {
      y[s] -= err * lam_t[s];
    }
  }
  return Result<void>::Ok();
}

namespace {

constexpr uint16_t kLdlqFp16MaxFiniteBits = 0x7BFFu;
constexpr float kLdlqFp16MinNormalF32 = 6.103515625e-5f;

inline bool ldlq_checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) return false;
  out = a * b;
  return true;
}

inline int32_t ldlq_rint_clamp_i32(double v, int32_t lo, int32_t hi) noexcept {
  if (std::isnan(v)) return std::clamp<int32_t>(0, lo, hi);
  if (!(v > static_cast<double>(lo))) return lo;
  if (!(v < static_cast<double>(hi))) return hi;
  return std::clamp(static_cast<int32_t>(std::nearbyint(v)), lo, hi);
}

inline float ldlq_clamp_f64_to_f32(double v) noexcept {
  if (!std::isfinite(v)) return 0.0f;
  constexpr double kMaxF32 = static_cast<double>(std::numeric_limits<float>::max());
  if (v > kMaxF32) return std::numeric_limits<float>::max();
  if (v < -kMaxF32) return -std::numeric_limits<float>::max();
  return static_cast<float>(v);
}

inline uint16_t ldlq_f32_to_finite_fp16(float v) noexcept {
  if (!std::isfinite(v)) return 0u;
  return f32_to_fp16(std::clamp(v, -65504.0f, 65504.0f));
}

inline uint16_t ldlq_f32_to_pos_finite_fp16(float v) noexcept {
  if (!std::isfinite(v) || !(v > 0.0f)) return 0u;
  return f32_to_fp16(std::min(v, 65504.0f));
}

inline bool ldlq_decode_w8_fake_mode(W8ContainerMode mode,
                                     bool& is_zp,
                                     int& bits,
                                     uint16_t& group_size) noexcept {
  switch (mode) {
    case W8ContainerMode::W4_ZP_G32:  is_zp = true;  bits = 4; group_size = 32; return true;
    case W8ContainerMode::W4_ZP_G64:  is_zp = true;  bits = 4; group_size = 64; return true;
    case W8ContainerMode::W5_ZP_G32:  is_zp = true;  bits = 5; group_size = 32; return true;
    case W8ContainerMode::W5_ZP_G64:  is_zp = true;  bits = 5; group_size = 64; return true;
    case W8ContainerMode::W6_ZP_G32:  is_zp = true;  bits = 6; group_size = 32; return true;
    case W8ContainerMode::W6_ZP_G64:  is_zp = true;  bits = 6; group_size = 64; return true;
    case W8ContainerMode::W4_SYM_G32: is_zp = false; bits = 4; group_size = 32; return true;
    case W8ContainerMode::W4_SYM_G64: is_zp = false; bits = 4; group_size = 64; return true;
    case W8ContainerMode::W5_SYM_G32: is_zp = false; bits = 5; group_size = 32; return true;
    case W8ContainerMode::W5_SYM_G64: is_zp = false; bits = 5; group_size = 64; return true;
    case W8ContainerMode::W6_SYM_G32: is_zp = false; bits = 6; group_size = 32; return true;
    case W8ContainerMode::W6_SYM_G64: is_zp = false; bits = 6; group_size = 64; return true;
    case W8ContainerMode::NONE:
    default:
      return false;
  }
}

inline size_t ldlq_soa_sg8_idx(uint64_t nb, uint64_t kg, uint64_t num_kg, uint64_t lane) noexcept {
  return static_cast<size_t>((nb * num_kg + kg) * 8ULL + lane);
}

inline size_t ldlq_vnni4_word_idx(uint64_t nb,
                                  uint64_t kb,
                                  uint64_t k_blocks_32,
                                  uint64_t u,
                                  uint64_t lane) noexcept {
  return static_cast<size_t>((nb * k_blocks_32 + kb) * 64ULL + u * 8ULL + lane);
}

inline void ldlq_write_sg8_nibble(uint32_t* plane1,
                                  uint64_t k_blocks_32,
                                  uint64_t n,
                                  uint64_t k,
                                  uint8_t val) noexcept {
  const uint64_t nb = n >> 3;
  const uint64_t lane = n & 7ULL;
  const uint64_t kb = k >> 5;
  const uint64_t rem = k & 31ULL;
  const uint64_t u = rem >> 3;
  const uint64_t nib = rem & 7ULL;
  const size_t widx = static_cast<size_t>((nb * k_blocks_32 + kb) * 32ULL + u * 8ULL + lane);
  plane1[widx] |= (static_cast<uint32_t>(val & 0x0Fu) << (nib * 4ULL));
}

inline void ldlq_pack_w6_xe_k32_tile(uint32_t* p1,
                                     uint64_t nb,
                                     uint64_t kb,
                                     uint64_t k_blocks_32,
                                     uint64_t lane,
                                     const int32_t* q_s32) noexcept {
  uint8_t u[32];
  for (int i = 0; i < 32; ++i) {
    u[i] = static_cast<uint8_t>(static_cast<int8_t>(q_s32[i])) & 0x3Fu;
  }
  const uint64_t base = (nb * k_blocks_32 + kb) * 48ULL + lane;
  for (int half = 0; half < 2; ++half) {
    const int o = half * 16;
    uint32_t d0 = 0, d1 = 0, d2 = 0;
    for (int v = 0; v < 4; ++v) {
      const uint32_t b0 = (static_cast<uint32_t>(u[o + 0 + v]) << 2) |
                          ((static_cast<uint32_t>(u[o + 12 + v]) >> 0) & 3u);
      const uint32_t b1 = (static_cast<uint32_t>(u[o + 4 + v]) << 2) |
                          ((static_cast<uint32_t>(u[o + 12 + v]) >> 2) & 3u);
      const uint32_t b2 = (static_cast<uint32_t>(u[o + 8 + v]) << 2) |
                          ((static_cast<uint32_t>(u[o + 12 + v]) >> 4) & 3u);
      d0 |= (b0 << (v * 8));
      d1 |= (b1 << (v * 8));
      d2 |= (b2 << (v * 8));
    }
    p1[static_cast<size_t>(base + static_cast<uint64_t>(half * 3 + 0) * 8ULL)] = d0;
    p1[static_cast<size_t>(base + static_cast<uint64_t>(half * 3 + 1) * 8ULL)] = d1;
    p1[static_cast<size_t>(base + static_cast<uint64_t>(half * 3 + 2) * 8ULL)] = d2;
  }
}

inline void ldlq_pack_w5_xe_k32_subtile(uint32_t* p1,
                                        uint64_t nb,
                                        uint64_t k64,
                                        uint64_t sub,
                                        uint64_t k_blocks_64,
                                        uint64_t lane,
                                        const int32_t* q_s32) noexcept {
  uint8_t u[32];
  for (int i = 0; i < 32; ++i) {
    u[i] = static_cast<uint8_t>(static_cast<int8_t>(q_s32[i])) & 0x1Fu;
  }
  const uint64_t sb = ((nb * k_blocks_64 + k64) * 10ULL + sub * 5ULL) * 8ULL + lane;
  for (int m = 0; m < 4; ++m) {
    uint32_t pm = 0;
    for (int v = 0; v < 4; ++v) {
      const uint32_t b = (static_cast<uint32_t>(u[4 * m + v]) << 3) |
                         ((static_cast<uint32_t>(u[16 + 4 * m + v]) >> 2) & 7u);
      pm |= (b << (v * 8));
    }
    p1[static_cast<size_t>(sb + static_cast<uint64_t>(m) * 8ULL)] = pm;
  }
  uint32_t qw = 0;
  for (int v = 0; v < 4; ++v) {
    const uint32_t b = ((static_cast<uint32_t>(u[16 + v]) & 3u) << 0) |
                       ((static_cast<uint32_t>(u[20 + v]) & 3u) << 2) |
                       ((static_cast<uint32_t>(u[24 + v]) & 3u) << 4) |
                       ((static_cast<uint32_t>(u[28 + v]) & 3u) << 6);
    qw |= (b << (v * 8));
  }
  p1[static_cast<size_t>(sb + 4ULL * 8ULL)] = qw;
}

inline uint16_t step_pos_fp16_bits(uint16_t h, int delta) noexcept {
  if (h == 0u || (h & 0x8000u) != 0u) return 0u;
  const int32_t v = std::clamp(static_cast<int32_t>(h & 0x7FFFu) + delta, 1, 0x7BFF);
  return static_cast<uint16_t>(v);
}

inline uint16_t step_signed_fp16_bits(uint16_t h, int delta) noexcept {
  const int32_t mag = static_cast<int32_t>(std::min<uint16_t>(h & 0x7FFFu, 0x7BFFu));
  const int32_t ord = ((h & 0x8000u) != 0u) ? -mag : mag;
  const int32_t next = std::clamp(ord + delta, -0x7BFF, 0x7BFF);
  if (next < 0) return static_cast<uint16_t>(0x8000u | static_cast<uint16_t>(-next));
  return static_cast<uint16_t>(next);
}

inline bool is_pos_finite_fp16(uint16_t h) noexcept {
  return h != 0u && (h & 0x8000u) == 0u && (h & 0x7C00u) != 0x7C00u;
}

inline bool is_finite_fp16(uint16_t h) noexcept {
  return (h & 0x7C00u) != 0x7C00u;
}

void fwht32_f64_inplace(double* x) noexcept {
  for (int len = 1; len < 32; len <<= 1) {
    for (int i = 0; i < 32; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const double u = x[i + j];
        const double v = x[i + j + len];
        x[i + j] = u + v;
        x[i + j + len] = u - v;
      }
    }
  }
  constexpr double kInvSqrt32 = 0.1767766952966368811;  // 1 / sqrt(32)
  for (int i = 0; i < 32; ++i) x[i] *= kInvSqrt32;
}

struct ElimGroupSchedule {
  uint64_t nat_g = 0;
  uint32_t t0 = 0;
  uint32_t len = 0;
  std::vector<double> s_wt;  // Pre-feedback diagonal weights sum_{m >= i} Lam[i, m]^2 * D[m]
};

Result<std::vector<ElimGroupSchedule>> build_elim_schedule(const LdlqFactor& factor,
                                                           uint64_t eff_k,
                                                           uint16_t gs) {
  if (factor.cols != eff_k || factor.order.size() != eff_k || factor.d.size() != eff_k ||
      factor.lam.size() != static_cast<size_t>(eff_k) * eff_k) {
    return Result<std::vector<ElimGroupSchedule>>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "quantize_f32_to_xe_ldlq: LdlqFactor dimensions do not match matrix K");
  }
  const uint64_t num_nat_groups = (eff_k + gs - 1ULL) / gs;
  std::vector<bool> seen_group(static_cast<size_t>(num_nat_groups), false);
  std::vector<ElimGroupSchedule> sched;
  sched.reserve(static_cast<size_t>(num_nat_groups));

  uint32_t t = 0;
  while (t < eff_k) {
    const uint64_t nat_g = factor.order[t] / gs;
    if (nat_g >= num_nat_groups || seen_group[static_cast<size_t>(nat_g)]) {
      return Result<std::vector<ElimGroupSchedule>>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "quantize_f32_to_xe_ldlq: factor.order splits a hardware scale group across blocks");
    }
    seen_group[static_cast<size_t>(nat_g)] = true;
    const uint64_t g_start = nat_g * gs;
    const uint32_t expected_len =
        static_cast<uint32_t>(std::min<uint64_t>(gs, eff_k - g_start));
    if (t + expected_len > eff_k) {
      return Result<std::vector<ElimGroupSchedule>>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "quantize_f32_to_xe_ldlq: truncated hardware group in factor.order");
    }
    for (uint32_t i = 0; i < expected_len; ++i) {
      if ((factor.order[t + i] / gs) != nat_g) {
        return Result<std::vector<ElimGroupSchedule>>::Err(
            ErrorCode::INVALID_ARGUMENT,
            "quantize_f32_to_xe_ldlq: factor.order mixes columns from different scale groups");
      }
    }

    ElimGroupSchedule eg;
    eg.nat_g = nat_g;
    eg.t0 = t;
    eg.len = expected_len;
    eg.s_wt.assign(expected_len, 1.0);
    double sw_sum = 0.0;
    for (uint32_t i = 0; i < expected_len; ++i) {
      const double* lam_i = factor.lam.data() + static_cast<size_t>(t + i) * eff_k;
      double si = 0.0;
      for (uint32_t m = i; m < expected_len; ++m) {
        const double l_im = lam_i[t + m];
        si += l_im * l_im * factor.d[t + m];
      }
      eg.s_wt[i] = (si > 0.0 && std::isfinite(si)) ? si : 1.0;
      sw_sum += eg.s_wt[i];
    }
    if (sw_sum > 0.0) {
      const double inv_mean = static_cast<double>(expected_len) / sw_sum;
      for (double& v : eg.s_wt) v *= inv_mean;
    }
    sched.push_back(std::move(eg));
    t += expected_len;
  }
  return Result<std::vector<ElimGroupSchedule>>::Ok(std::move(sched));
}

// ---- Exact intra-group LDLQ optimisers per quantization mode ----------------

void solve_group_w4_sym_ldlq(uint32_t len,
                             uint32_t t0,
                             uint32_t eff_k,
                             const double* u_blk,
                             const float* w_blk,
                             const LdlqFactor& factor,
                             const double* s_wt,
                             uint16_t& best_dh_out,
                             int32_t* q_s_out,
                             float* w_hat_out) noexcept {
  best_dh_out = 0u;
  for (uint32_t i = 0; i < len; ++i) {
    q_s_out[i] = 0;
    w_hat_out[i] = 0.0f;
  }
  if (len == 0u) return;

  std::vector<double> u_clean(len, 0.0);
  std::vector<float> w_clean(len, 0.0f);
  float u_min = 0.0f;
  float u_max = 0.0f;
  float amax = 0.0f;
  for (uint32_t i = 0; i < len; ++i) {
    const double ud = std::isfinite(u_blk[i]) ? u_blk[i] : 0.0;
    const float uf = ldlq_clamp_f64_to_f32(ud);
    u_clean[i] = static_cast<double>(uf);
    w_clean[i] = std::isfinite(w_blk[i]) ? w_blk[i] : 0.0f;
    if (i == 0u) {
      u_min = u_max = uf;
    } else {
      u_min = std::min(u_min, uf);
      u_max = std::max(u_max, uf);
    }
    amax = std::max(amax, std::fabs(uf));
  }
  if (!(amax > 0.0f)) return;

  const float d_full = std::min(std::max(-u_min / 8.0f, u_max / 7.0f), 65504.0f);

  // Stage 1: Fast pre-feedback S_wt-weighted MSE screen on u_clean to locate optimal MSE scale.
  uint16_t mse_dh = ldlq_f32_to_pos_finite_fp16(d_full);
  double best_screen_err = std::numeric_limits<double>::infinity();
  auto screen_dh = [&](uint16_t cdh) {
    if (!is_pos_finite_fp16(cdh)) return;
    const float cd = fp16_to_f32(cdh);
    if (!(cd > 0.0f)) return;
    const double inv_cd = 1.0 / static_cast<double>(cd);
    double err = 0.0;
    for (uint32_t i = 0; i < len; ++i) {
      const int32_t q = ldlq_rint_clamp_i32(u_clean[i] * inv_cd, -8, 7);
      const double diff = u_clean[i] - static_cast<double>(cd) * static_cast<double>(q);
      err += s_wt[i] * diff * diff;
    }
    if (std::isfinite(err) && err < best_screen_err) {
      best_screen_err = err;
      mse_dh = cdh;
    }
  };
  screen_dh(ldlq_f32_to_pos_finite_fp16(amax / 7.0f));
  screen_dh(ldlq_f32_to_pos_finite_fp16(d_full));
  for (int s = 0; s <= 13; ++s) {
    const float alpha = 0.52f + 0.04f * static_cast<float>(s);
    screen_dh(ldlq_f32_to_pos_finite_fp16(d_full * alpha));
  }
  {
    float cur_d = fp16_to_f32(mse_dh);
    for (int it = 0; it < 2; ++it) {
      if (!(cur_d > 0.0f) || !std::isfinite(cur_d)) break;
      const double inv_cd = 1.0 / static_cast<double>(cur_d);
      double num = 0.0, den = 0.0;
      for (uint32_t i = 0; i < len; ++i) {
        const int32_t q = ldlq_rint_clamp_i32(u_clean[i] * inv_cd, -8, 7);
        num += s_wt[i] * u_clean[i] * static_cast<double>(q);
        den += s_wt[i] * static_cast<double>(q * q);
      }
      if (den > 0.0 && num > 0.0 && std::isfinite(num / den)) {
        cur_d = std::min(static_cast<float>(num / den), 65504.0f);
      }
    }
    if (cur_d > 0.0f && std::isfinite(cur_d)) screen_dh(ldlq_f32_to_pos_finite_fp16(cur_d));
  }

  // Stage 2: Exact intra-group LDLQ feedback evaluation over deduplicated FP16 scale candidates.
  uint16_t cands[24];
  int n_cands = 0;
  auto push_cand = [&](uint16_t cdh) {
    if (!is_pos_finite_fp16(cdh)) return;
    for (int i = 0; i < n_cands; ++i) {
      if (cands[i] == cdh) return;
    }
    if (n_cands < 24) cands[n_cands++] = cdh;
  };
  static constexpr float kFullMults[] = {0.80f, 0.88f, 0.94f, 0.98f, 1.00f, 1.03f, 1.06f, 1.10f, 1.16f, 1.24f};
  for (float m : kFullMults) push_cand(ldlq_f32_to_pos_finite_fp16(d_full * m));
  const float mse_d = fp16_to_f32(mse_dh);
  static constexpr float kMseMults[] = {0.94f, 0.97f, 1.00f, 1.03f, 1.06f, 1.10f, 1.16f};
  for (float m : kMseMults) push_cand(ldlq_f32_to_pos_finite_fp16(mse_d * m));
  if (n_cands == 0) push_cand(0x0001u);  // min positive FP16 subnormal candidate

  std::vector<double> y_loc(len);
  std::vector<double> best_y_loc(len);
  std::vector<int32_t> q_tmp(len);
  std::vector<float> wh_tmp(len);

  // Baseline zero-scale (`dh = 0u -> wh = 0.0f`) loss so tiny `< 1e-10f` subnormal groups
  // cleanly choose `dh = 0u, q = 0` when `0.0f` beats `0x0001u` (`5.96e-8f`).
  uint16_t best_dh = 0u;
  double best_loss = 0.0;
  for (uint32_t i = 0; i < len; ++i) y_loc[i] = u_clean[i];
  for (uint32_t i = 0; i < len; ++i) {
    best_y_loc[i] = y_loc[i];
    best_loss += factor.d[t0 + i] * y_loc[i] * y_loc[i];
    const double ew = -static_cast<double>(w_clean[i]);
    if (ew != 0.0 && i + 1u < len) {
      const double* lam_row = factor.lam.data() + static_cast<size_t>(t0 + i) * eff_k + t0;
      for (uint32_t s = i + 1u; s < len; ++s) {
        y_loc[s] -= ew * lam_row[s];
      }
    }
  }
  if (!std::isfinite(best_loss)) best_loss = std::numeric_limits<double>::infinity();

  auto eval_ldlq_dh = [&](uint16_t cdh) {
    if (!is_pos_finite_fp16(cdh)) return;
    const float cd = fp16_to_f32(cdh);
    if (!(cd > 0.0f)) return;
    const double inv_cd = 1.0 / static_cast<double>(cd);
    for (uint32_t i = 0; i < len; ++i) y_loc[i] = u_clean[i];
    double loss = 0.0;
    for (uint32_t i = 0; i < len; ++i) {
      const int32_t q = ldlq_rint_clamp_i32(y_loc[i] * inv_cd, -8, 7);
      const float wh = cd * static_cast<float>(q);
      q_tmp[i] = q;
      wh_tmp[i] = wh;
      const double dy = static_cast<double>(wh) - y_loc[i];
      loss += factor.d[t0 + i] * dy * dy;
      const double ew = static_cast<double>(wh) - static_cast<double>(w_clean[i]);
      if (ew != 0.0 && i + 1u < len) {
        const double* lam_row = factor.lam.data() + static_cast<size_t>(t0 + i) * eff_k + t0;
        for (uint32_t s = i + 1u; s < len; ++s) {
          y_loc[s] -= ew * lam_row[s];
        }
      }
    }
    if (std::isfinite(loss) && loss < best_loss) {
      best_loss = loss;
      best_dh = cdh;
      for (uint32_t i = 0; i < len; ++i) {
        q_s_out[i] = q_tmp[i];
        w_hat_out[i] = wh_tmp[i];
        best_y_loc[i] = y_loc[i];
      }
    }
  };

  for (int c = 0; c < n_cands; ++c) eval_ldlq_dh(cands[c]);

  // Post-LDLQ D-weighted least-squares scale refit + +-1/+-2 FP16 ULP polish.
  {
    double num = 0.0, den = 0.0;
    for (uint32_t i = 0; i < len; ++i) {
      const double w_d = factor.d[t0 + i];
      const double qd = static_cast<double>(q_s_out[i]);
      num += w_d * best_y_loc[i] * qd;
      den += w_d * qd * qd;
    }
    const uint16_t seed0 = best_dh;
    const uint16_t seed1 =
        (den > 0.0 && num > 0.0 && std::isfinite(num / den))
            ? ldlq_f32_to_pos_finite_fp16(static_cast<float>(num / den))
            : 0u;
    if (is_pos_finite_fp16(seed1)) eval_ldlq_dh(seed1);
    for (uint16_t sdh : {seed0, seed1}) {
      if (!is_pos_finite_fp16(sdh)) continue;
      for (int dd = -2; dd <= 2; ++dd) {
        if (dd != 0) eval_ldlq_dh(step_pos_fp16_bits(sdh, dd));
      }
    }
  }
  best_dh_out = best_dh;
}

void solve_group_w4_asym_ldlq(uint32_t len,
                              uint32_t t0,
                              uint32_t eff_k,
                              const double* u_blk,
                              const float* w_blk,
                              const LdlqFactor& factor,
                              const double* s_wt,
                              uint16_t& best_dh_out,
                              uint16_t& best_zh_out,
                              uint8_t* q_u4_out,
                              float* w_hat_out) noexcept {
  best_dh_out = 0u;
  best_zh_out = 0u;
  for (uint32_t i = 0; i < len; ++i) {
    q_u4_out[i] = 0u;
    w_hat_out[i] = 0.0f;
  }
  if (len == 0u) return;

  std::vector<double> u_clean(len, 0.0);
  std::vector<float> w_clean(len, 0.0f);
  float u_min = 0.0f;
  float u_max = 0.0f;
  for (uint32_t i = 0; i < len; ++i) {
    const double ud = std::isfinite(u_blk[i]) ? u_blk[i] : 0.0;
    const float uf = ldlq_clamp_f64_to_f32(ud);
    u_clean[i] = static_cast<double>(uf);
    w_clean[i] = std::isfinite(w_blk[i]) ? w_blk[i] : 0.0f;
    if (i == 0u) {
      u_min = u_max = uf;
    } else {
      u_min = std::min(u_min, uf);
      u_max = std::max(u_max, uf);
    }
  }
  const double span_d = static_cast<double>(u_max) - static_cast<double>(u_min);
  if (!(span_d > 0.0)) {
    best_dh_out = 0u;
    best_zh_out = ldlq_f32_to_finite_fp16(-u_min);
    const float zp = fp16_to_f32(best_zh_out);
    for (uint32_t i = 0; i < len; ++i) {
      q_u4_out[i] = 0u;
      w_hat_out[i] = -zp;
    }
    return;
  }

  const double mid_d = 0.5 * (static_cast<double>(u_min) + static_cast<double>(u_max));
  const double half_d = 0.5 * span_d;

  // Stage 1: S_wt-weighted MSE screen + 2-step 2x2 LS on u_clean.
  uint16_t mse_dh = ldlq_f32_to_pos_finite_fp16(ldlq_clamp_f64_to_f32(span_d / 15.0));
  uint16_t mse_zh = ldlq_f32_to_finite_fp16(-u_min);
  double best_screen_err = std::numeric_limits<double>::infinity();
  auto screen_dz = [&](uint16_t cdh, uint16_t czh) {
    if (!is_pos_finite_fp16(cdh) || !is_finite_fp16(czh)) return;
    const float cd = fp16_to_f32(cdh);
    const float cz = fp16_to_f32(czh);
    if (!(cd > 0.0f)) return;
    const double inv_cd = 1.0 / static_cast<double>(cd);
    const double cz_d = static_cast<double>(cz);
    double err = 0.0;
    for (uint32_t i = 0; i < len; ++i) {
      const int32_t q = ldlq_rint_clamp_i32((u_clean[i] + cz_d) * inv_cd, 0, 15);
      const double diff = u_clean[i] - (static_cast<double>(q) * cd - cz_d);
      err += s_wt[i] * diff * diff;
    }
    if (std::isfinite(err) && err < best_screen_err) {
      best_screen_err = err;
      mse_dh = cdh;
      mse_zh = czh;
    }
  };

  screen_dz(mse_dh, mse_zh);
  for (int s = 0; s <= 9; ++s) {
    const double alpha = 0.55 + 0.05 * static_cast<double>(s);
    const float d_sym = ldlq_clamp_f64_to_f32((2.0 * alpha * half_d) / 15.0);
    screen_dz(ldlq_f32_to_pos_finite_fp16(d_sym),
              ldlq_f32_to_finite_fp16(ldlq_clamp_f64_to_f32(-(mid_d - alpha * half_d))));
    const float d_side = ldlq_clamp_f64_to_f32((alpha * span_d) / 15.0);
    screen_dz(ldlq_f32_to_pos_finite_fp16(d_side), ldlq_f32_to_finite_fp16(-u_min));
    screen_dz(ldlq_f32_to_pos_finite_fp16(d_side),
              ldlq_f32_to_finite_fp16(ldlq_clamp_f64_to_f32(-(static_cast<double>(u_max) - alpha * span_d))));
  }
  {
    float cur_d = fp16_to_f32(mse_dh);
    float cur_z = fp16_to_f32(mse_zh);
    double sw_tot = 0.0;
    for (uint32_t i = 0; i < len; ++i) sw_tot += s_wt[i];
    for (int it = 0; it < 2; ++it) {
      if (!(cur_d > 0.0f) || !std::isfinite(cur_d) || !std::isfinite(cur_z)) break;
      const double inv_cd = 1.0 / static_cast<double>(cur_d);
      const double cur_z_d = static_cast<double>(cur_z);
      double sq = 0.0, sq2 = 0.0, sx = 0.0, sqx = 0.0;
      for (uint32_t i = 0; i < len; ++i) {
        const double w = s_wt[i];
        const int32_t q = ldlq_rint_clamp_i32((u_clean[i] + cur_z_d) * inv_cd, 0, 15);
        const double qd = static_cast<double>(q);
        sq += w * qd;
        sq2 += w * qd * qd;
        sx += w * u_clean[i];
        sqx += w * qd * u_clean[i];
      }
      const double det = sw_tot * sq2 - sq * sq;
      if (det <= 1e-12 * sw_tot * sw_tot) break;
      const double dn = (sw_tot * sqx - sq * sx) / det;
      const double zn = (dn * sq - sx) / sw_tot;
      if (!(dn > 0.0) || !std::isfinite(dn) || !std::isfinite(zn)) break;
      cur_d = std::min(ldlq_clamp_f64_to_f32(dn), 65504.0f);
      cur_z = std::clamp(ldlq_clamp_f64_to_f32(zn), -65504.0f, 65504.0f);
    }
    if (cur_d > 0.0f && std::isfinite(cur_d) && std::isfinite(cur_z)) {
      screen_dz(ldlq_f32_to_pos_finite_fp16(cur_d), ldlq_f32_to_finite_fp16(cur_z));
    }
  }

  // Stage 2: Exact intra-group LDLQ evaluation over (d_h, z_h) candidate pairs.
  struct DzPair {
    uint16_t dh;
    uint16_t zh;
  };
  DzPair cands[28];
  int n_cands = 0;
  auto push_dz = [&](double d_val, double z_val) {
    if (!(d_val > 0.0) || !std::isfinite(d_val) || !std::isfinite(z_val)) return;
    const uint16_t dh = ldlq_f32_to_pos_finite_fp16(ldlq_clamp_f64_to_f32(d_val));
    const uint16_t zh = ldlq_f32_to_finite_fp16(ldlq_clamp_f64_to_f32(z_val));
    if (!is_pos_finite_fp16(dh) || !is_finite_fp16(zh)) return;
    for (int i = 0; i < n_cands; ++i) {
      if (cands[i].dh == dh && cands[i].zh == zh) return;
    }
    if (n_cands < 28) cands[n_cands++] = {dh, zh};
  };

  static constexpr double kSpanMults[] = {0.84, 0.92, 0.96, 1.00, 1.04, 1.08, 1.14, 1.22};
  for (double m : kSpanMults) {
    push_dz((2.0 * m * half_d) / 15.0, -(mid_d - m * half_d));
  }
  for (double m : {0.92, 1.04, 1.12}) {
    push_dz((m * span_d) / 15.0, -static_cast<double>(u_min));
    push_dz((m * span_d) / 15.0, -(static_cast<double>(u_max) - m * span_d));
  }
  if (span_d > 15.0 * 65504.0) {
    push_dz(65504.0, 7.5 * 65504.0 - mid_d);
    push_dz(65504.0, 65504.0);
    push_dz(65504.0, -65504.0);
    push_dz(65504.0, 0.0);
  }
  const double mse_d = static_cast<double>(fp16_to_f32(mse_dh));
  const double mse_z = static_cast<double>(fp16_to_f32(mse_zh));
  if (mse_d > 0.0 && std::isfinite(mse_d) && std::isfinite(mse_z)) {
    const double mse_center = 7.5 * mse_d - mse_z;
    for (double m : {0.95, 1.00, 1.04, 1.08, 1.14}) {
      const double dm = std::min(mse_d * m, 65504.0);
      push_dz(dm, 7.5 * dm - mse_center);
    }
  }
  if (n_cands == 0) {
    cands[n_cands++] = {0x0001u, ldlq_f32_to_finite_fp16(ldlq_clamp_f64_to_f32(-mid_d))};
  }

  std::vector<double> y_loc(len);
  std::vector<double> best_y_loc(len);
  std::vector<uint8_t> q_tmp(len);
  std::vector<float> wh_tmp(len);

  uint16_t best_dh = 0u;
  uint16_t best_zh = ldlq_f32_to_finite_fp16(ldlq_clamp_f64_to_f32(-mid_d));
  const float zp0 = fp16_to_f32(best_zh);
  double best_loss = 0.0;
  for (uint32_t i = 0; i < len; ++i) {
    y_loc[i] = u_clean[i];
    w_hat_out[i] = -zp0;
  }
  for (uint32_t i = 0; i < len; ++i) {
    best_y_loc[i] = y_loc[i];
    const double dy = static_cast<double>(-zp0) - y_loc[i];
    best_loss += factor.d[t0 + i] * dy * dy;
    const double ew = static_cast<double>(-zp0) - static_cast<double>(w_clean[i]);
    if (ew != 0.0 && i + 1u < len) {
      const double* lam_row = factor.lam.data() + static_cast<size_t>(t0 + i) * eff_k + t0;
      for (uint32_t s = i + 1u; s < len; ++s) {
        y_loc[s] -= ew * lam_row[s];
      }
    }
  }
  if (!std::isfinite(best_loss)) best_loss = std::numeric_limits<double>::infinity();

  auto eval_ldlq_dz = [&](uint16_t cdh, uint16_t czh) {
    if (!is_pos_finite_fp16(cdh) || !is_finite_fp16(czh)) return;
    const float cd = fp16_to_f32(cdh);
    const float cz = fp16_to_f32(czh);
    if (!(cd > 0.0f)) return;
    const double inv_cd = 1.0 / static_cast<double>(cd);
    const double cz_d = static_cast<double>(cz);
    for (uint32_t i = 0; i < len; ++i) y_loc[i] = u_clean[i];
    double loss = 0.0;
    for (uint32_t i = 0; i < len; ++i) {
      const int32_t q = ldlq_rint_clamp_i32((y_loc[i] + cz_d) * inv_cd, 0, 15);
      const float wh = static_cast<float>(q) * cd - cz;
      q_tmp[i] = static_cast<uint8_t>(q);
      wh_tmp[i] = wh;
      const double dy = static_cast<double>(wh) - y_loc[i];
      loss += factor.d[t0 + i] * dy * dy;
      const double ew = static_cast<double>(wh) - static_cast<double>(w_clean[i]);
      if (ew != 0.0 && i + 1u < len) {
        const double* lam_row = factor.lam.data() + static_cast<size_t>(t0 + i) * eff_k + t0;
        for (uint32_t s = i + 1u; s < len; ++s) {
          y_loc[s] -= ew * lam_row[s];
        }
      }
    }
    if (std::isfinite(loss) && loss < best_loss) {
      best_loss = loss;
      best_dh = cdh;
      best_zh = czh;
      for (uint32_t i = 0; i < len; ++i) {
        q_u4_out[i] = q_tmp[i];
        w_hat_out[i] = wh_tmp[i];
        best_y_loc[i] = y_loc[i];
      }
    }
  };

  for (int c = 0; c < n_cands; ++c) eval_ldlq_dz(cands[c].dh, cands[c].zh);

  // Post-LDLQ 2x2 D-weighted least-squares polish + 3x3 +-1 FP16 ULP neighborhood search.
  {
    double sw = 0.0, sq = 0.0, sq2 = 0.0, sy = 0.0, sqy = 0.0;
    for (uint32_t i = 0; i < len; ++i) {
      const double wd = factor.d[t0 + i];
      const double qd = static_cast<double>(q_u4_out[i]);
      sw += wd;
      sq += wd * qd;
      sq2 += wd * qd * qd;
      sy += wd * best_y_loc[i];
      sqy += wd * qd * best_y_loc[i];
    }
    uint16_t ls_dh = 0u, ls_zh = 0u;
    const double det = sw * sq2 - sq * sq;
    if (det > 1e-12 * sw * sw) {
      const double dn = (sw * sqy - sq * sy) / det;
      const double zn = (dn * sq - sy) / sw;
      if (dn > 0.0 && std::isfinite(dn) && std::isfinite(zn)) {
        ls_dh = ldlq_f32_to_pos_finite_fp16(ldlq_clamp_f64_to_f32(dn));
        ls_zh = ldlq_f32_to_finite_fp16(ldlq_clamp_f64_to_f32(zn));
        eval_ldlq_dz(ls_dh, ls_zh);
      }
    }
    const uint16_t s_d[2] = {best_dh, ls_dh};
    const uint16_t s_z[2] = {best_zh, ls_zh};
    for (int s = 0; s < 2; ++s) {
      if (!is_pos_finite_fp16(s_d[s])) continue;
      for (int dd = -1; dd <= 1; ++dd) {
        const uint16_t cdh = step_pos_fp16_bits(s_d[s], dd);
        for (int dz = -1; dz <= 1; ++dz) {
          eval_ldlq_dz(cdh, step_signed_fp16_bits(s_z[s], dz));
        }
      }
    }
  }

  best_dh_out = best_dh;
  best_zh_out = best_zh;
}

void solve_group_scale_word_zp_ldlq(int bits,
                                    bool no_subnormal,
                                    uint32_t len,
                                    uint32_t t0,
                                    uint32_t eff_k,
                                    const double* u_blk,
                                    const float* w_blk,
                                    const LdlqFactor& factor,
                                    const double* s_wt,
                                    uint16_t& best_word_out,
                                    uint16_t& final_s16_out,
                                    int32_t& final_z_out,
                                    int32_t* q_val_out,
                                    float* w_hat_out) noexcept {
  best_word_out = 0u;
  final_s16_out = 0u;
  final_z_out = 0;
  for (uint32_t i = 0; i < len; ++i) {
    q_val_out[i] = 0;
    w_hat_out[i] = 0.0f;
  }
  if (len == 0u) return;

  const int32_t top = (1 << bits) - 1;
  std::vector<double> u_clean(len, 0.0);
  std::vector<float> w_clean(len, 0.0f);
  float mn = 0.0f;
  float mx = 0.0f;
  for (uint32_t i = 0; i < len; ++i) {
    const float uf = ldlq_clamp_f64_to_f32(std::isfinite(u_blk[i]) ? u_blk[i] : 0.0);
    u_clean[i] = static_cast<double>(uf);
    w_clean[i] = std::isfinite(w_blk[i]) ? w_blk[i] : 0.0f;
    mn = std::min(mn, uf);
    mx = std::max(mx, uf);
  }
  if (!(mx > 0.0f || mn < 0.0f)) return;

  const float base =
      std::max(ldlq_clamp_f64_to_f32((static_cast<double>(mx) - static_cast<double>(mn)) /
                                     static_cast<double>(top)),
               1e-7f);

  // Stage 1: S_wt-weighted 36-point geomspace [0.50, 1.12] screen on u_clean.
  uint16_t mse_word = 0u;
  double best_screen_err = std::numeric_limits<double>::infinity();
  uint16_t prev_s16 = 0xFFFFu;
  const double ratio = 1.12 / 0.50;
  for (int t = 0; t < 36; ++t) {
    const float alpha = static_cast<float>(0.50 * std::pow(ratio, static_cast<double>(t) / 35.0));
    uint16_t dummy_w = 0u, s16 = 0u;
    (void)scale_word_encode(alpha * base, 0, bits, no_subnormal, dummy_w, s16);
    if (s16 == prev_s16) continue;
    prev_s16 = s16;
    const float s = fp16_to_f32(s16);
    if (!(s > 0.0f)) continue;
    const double inv = 1.0 / static_cast<double>(s);
    const int32_t z0 = ldlq_rint_clamp_i32(-static_cast<double>(mn) * inv, 0, top);
    for (int32_t dz = -1; dz <= 1; ++dz) {
      const int32_t z = std::clamp(z0 + dz, 0, top);
      const int32_t q_lo = -z;
      const int32_t q_hi = top - z;
      double err = 0.0;
      for (uint32_t i = 0; i < len; ++i) {
        const int32_t q = ldlq_rint_clamp_i32(u_clean[i] * inv, q_lo, q_hi);
        const double diff = u_clean[i] - static_cast<double>(q) * static_cast<double>(s);
        err += s_wt[i] * diff * diff;
      }
      if (std::isfinite(err) && err < best_screen_err) {
        best_screen_err = err;
        uint16_t cw = 0u, cs16 = 0u;
        (void)scale_word_encode(s, z, bits, no_subnormal, cw, cs16);
        mse_word = cw;
      }
    }
  }

  // Stage 2: Exact intra-group LDLQ evaluation across candidate 16-bit scale words.
  uint16_t cands[64];
  int n_cands = 0;
  auto push_word = [&](uint16_t w) {
    for (int i = 0; i < n_cands; ++i) {
      if (cands[i] == w) return;
    }
    if (n_cands < 64) cands[n_cands++] = w;
  };
  auto push_sz_family = [&](float s_raw, double lo_ref) {
    if (!(s_raw > 0.0f) || !std::isfinite(s_raw)) return;
    uint16_t dw = 0u, s16 = 0u;
    (void)scale_word_encode(s_raw, 0, bits, no_subnormal, dw, s16);
    const float sc = fp16_to_f32(s16);
    if (!(sc > 0.0f)) return;
    const int32_t z0 = ldlq_rint_clamp_i32(-lo_ref / static_cast<double>(sc), 0, top);
    for (int32_t dz = -1; dz <= 1; ++dz) {
      uint16_t cw = 0u, cs16 = 0u;
      (void)scale_word_encode(sc, std::clamp(z0 + dz, 0, top), bits, no_subnormal, cw, cs16);
      push_word(cw);
    }
  };

  push_word(mse_word);
  const double mid_d = 0.5 * (static_cast<double>(mn) + static_cast<double>(mx));
  const double span_d = static_cast<double>(mx) - static_cast<double>(mn);
  static constexpr float kBaseMults[] = {0.82f, 0.90f, 0.95f, 0.98f, 1.00f, 1.03f, 1.06f, 1.10f, 1.16f, 1.24f};
  for (float m : kBaseMults) {
    push_sz_family(ldlq_clamp_f64_to_f32(static_cast<double>(base) * m),
                   mid_d - 0.5 * static_cast<double>(m) * span_d);
  }
  uint16_t mse_s16 = 0u;
  int32_t mse_z = 0;
  (void)scale_word_decode(mse_word, bits, mse_s16, mse_z);
  const float mse_sc = fp16_to_f32(mse_s16);
  if (mse_sc > 0.0f) {
    const double c_mid =
        (0.5 * static_cast<double>(top) - static_cast<double>(mse_z)) * static_cast<double>(mse_sc);
    for (float m : {0.95f, 0.98f, 1.00f, 1.03f, 1.06f, 1.10f, 1.16f}) {
      const float sm = ldlq_clamp_f64_to_f32(static_cast<double>(mse_sc) * m);
      push_sz_family(sm, c_mid - 0.5 * static_cast<double>(top) * static_cast<double>(sm));
    }
  }

  std::vector<double> y_loc(len);
  std::vector<int32_t> q_tmp(len);
  std::vector<float> wh_tmp(len);

  uint16_t best_word = mse_word;
  double best_loss = std::numeric_limits<double>::infinity();

  auto eval_ldlq_word = [&](uint16_t word) {
    uint16_t s16 = 0u;
    int32_t z = 0;
    (void)scale_word_decode(word, bits, s16, z);
    const float sc = fp16_to_f32(s16);
    if (!(sc > 0.0f)) return;
    const double inv = 1.0 / static_cast<double>(sc);
    const int32_t q_lo = -z;
    const int32_t q_hi = top - z;
    for (uint32_t i = 0; i < len; ++i) y_loc[i] = u_clean[i];
    double loss = 0.0;
    for (uint32_t i = 0; i < len; ++i) {
      const int32_t q = ldlq_rint_clamp_i32(y_loc[i] * inv, q_lo, q_hi);
      const float wh = sc * static_cast<float>(q);
      q_tmp[i] = q;
      wh_tmp[i] = wh;
      const double dy = static_cast<double>(wh) - y_loc[i];
      loss += factor.d[t0 + i] * dy * dy;
      const double ew = static_cast<double>(wh) - static_cast<double>(w_clean[i]);
      if (ew != 0.0 && i + 1u < len) {
        const double* lam_row = factor.lam.data() + static_cast<size_t>(t0 + i) * eff_k + t0;
        for (uint32_t s = i + 1u; s < len; ++s) {
          y_loc[s] -= ew * lam_row[s];
        }
      }
    }
    if (std::isfinite(loss) && loss < best_loss) {
      best_loss = loss;
      best_word = word;
      for (uint32_t i = 0; i < len; ++i) {
        q_val_out[i] = q_tmp[i];
        w_hat_out[i] = wh_tmp[i];
      }
    }
  };

  for (int c = 0; c < n_cands; ++c) eval_ldlq_word(cands[c]);

  // +-1 scale-word mantissa & zero-point polish around winner.
  {
    const uint32_t u_mask = (1u << (16 - bits)) - 1u;
    const uint32_t win_u = static_cast<uint32_t>(best_word) & u_mask;
    const int32_t win_z = static_cast<int32_t>(static_cast<uint32_t>(best_word) >> (16 - bits));
    const uint32_t u_min_allowed =
        no_subnormal ? (static_cast<uint32_t>(0x0400u) >> (bits - 1)) : 1u;
    const uint32_t u_max_allowed = static_cast<uint32_t>(kLdlqFp16MaxFiniteBits) >> (bits - 1);
    for (int du = -1; du <= 1; ++du) {
      const int32_t cand_u = static_cast<int32_t>(win_u) + du;
      if (cand_u < static_cast<int32_t>(u_min_allowed) ||
          cand_u > static_cast<int32_t>(u_max_allowed)) {
        continue;
      }
      for (int dz = -1; dz <= 1; ++dz) {
        if (du == 0 && dz == 0) continue;
        const int32_t cand_z = std::clamp(win_z + dz, 0, top);
        const uint16_t cw =
            static_cast<uint16_t>((static_cast<uint32_t>(cand_z) << (16 - bits)) |
                                  static_cast<uint32_t>(cand_u));
        eval_ldlq_word(cw);
      }
    }
  }

  best_word_out = best_word;
  (void)scale_word_decode(best_word, bits, final_s16_out, final_z_out);
}

void solve_group_sym_signed_ldlq(int bits,
                                 bool allow_negative_scale,
                                 bool no_subnormal,
                                 uint32_t len,
                                 uint32_t t0,
                                 uint32_t eff_k,
                                 const double* u_blk,
                                 const float* w_blk,
                                 const LdlqFactor& factor,
                                 const double* s_wt,
                                 uint16_t& best_s16_out,
                                 int32_t* q_s_out,
                                 float* w_hat_out) noexcept {
  best_s16_out = 0u;
  for (uint32_t i = 0; i < len; ++i) {
    q_s_out[i] = 0;
    w_hat_out[i] = 0.0f;
  }
  if (len == 0u) return;

  const int32_t q_lo = (bits == 8) ? -127 : -(1 << (bits - 1));
  const int32_t q_hi = (bits == 8) ? 127 : ((1 << (bits - 1)) - 1);
  const float denom = (bits == 8) ? 127.0f : static_cast<float>(1 << (bits - 1));

  std::vector<double> u_clean(len, 0.0);
  std::vector<float> w_clean(len, 0.0f);
  float max_signed = 0.0f;
  float max_abs = 0.0f;
  for (uint32_t i = 0; i < len; ++i) {
    const float uf = ldlq_clamp_f64_to_f32(std::isfinite(u_blk[i]) ? u_blk[i] : 0.0);
    u_clean[i] = static_cast<double>(uf);
    w_clean[i] = std::isfinite(w_blk[i]) ? w_blk[i] : 0.0f;
    const float a = std::fabs(uf);
    if (a > max_abs) {
      max_abs = a;
      max_signed = uf;
    }
  }
  if (!(max_abs > 0.0f)) return;

  auto make_s16 = [&](float raw_s) noexcept -> uint16_t {
    if (!std::isfinite(raw_s)) raw_s = std::copysign(65504.0f, raw_s);
    float mag = std::min(std::fabs(raw_s), 65504.0f);
    if (no_subnormal) mag = std::max(mag, kLdlqFp16MinNormalF32);
    const float clamped = allow_negative_scale ? std::copysign(mag, raw_s) : mag;
    return f32_to_fp16(clamped);
  };

  // Stage 1: S_wt-weighted screen on u_clean.
  uint16_t mse_s16 = make_s16(max_abs / denom);
  double best_screen_err = std::numeric_limits<double>::infinity();
  for (int t = 0; t <= 20; ++t) {
    const float alpha = 0.50f + 0.03f * static_cast<float>(t);
    for (int sg = 0; sg < (allow_negative_scale ? 2 : 1); ++sg) {
      const float sign = (sg == 0 && allow_negative_scale) ? -1.0f : 1.0f;
      const float ref = allow_negative_scale ? max_signed : max_abs;
      const uint16_t s16 = make_s16(sign * alpha * (ref / denom));
      if (!is_finite_fp16(s16)) continue;
      const float sc = fp16_to_f32(s16);
      if (sc == 0.0f) continue;
      const double inv = 1.0 / static_cast<double>(sc);
      double err = 0.0;
      for (uint32_t i = 0; i < len; ++i) {
        const int32_t q = ldlq_rint_clamp_i32(u_clean[i] * inv, q_lo, q_hi);
        const double diff = u_clean[i] - static_cast<double>(q) * static_cast<double>(sc);
        err += s_wt[i] * diff * diff;
      }
      if (std::isfinite(err) && err < best_screen_err) {
        best_screen_err = err;
        mse_s16 = s16;
      }
    }
  }

  // Stage 2: Exact intra-group LDLQ evaluation.
  uint16_t cands[40];
  int n_cands = 0;
  auto push_s16 = [&](uint16_t s16) {
    if (!is_finite_fp16(s16) || fp16_to_f32(s16) == 0.0f) return;
    if (!allow_negative_scale && (s16 & 0x8000u) != 0u) return;
    for (int i = 0; i < n_cands; ++i) {
      if (cands[i] == s16) return;
    }
    if (n_cands < 40) cands[n_cands++] = s16;
  };
  push_s16(mse_s16);
  static constexpr float kMults[] = {0.82f, 0.90f, 0.96f, 1.00f, 1.04f, 1.08f, 1.14f, 1.22f};
  for (float m : kMults) {
    push_s16(make_s16((max_abs / denom) * m));
    if (allow_negative_scale) push_s16(make_s16(-(max_abs / denom) * m));
  }
  const float mse_sc = fp16_to_f32(mse_s16);
  for (float m : {0.96f, 1.00f, 1.03f, 1.06f, 1.10f, 1.16f}) {
    push_s16(make_s16(mse_sc * m));
  }

  std::vector<double> y_loc(len);
  std::vector<int32_t> q_tmp(len);
  std::vector<float> wh_tmp(len);

  uint16_t best_s16 = (n_cands > 0) ? mse_s16 : 0u;
  double best_loss = std::numeric_limits<double>::infinity();

  auto eval_ldlq_s16 = [&](uint16_t s16) {
    if (!is_finite_fp16(s16)) return;
    if (!allow_negative_scale && (s16 & 0x8000u) != 0u) return;
    if (no_subnormal && (s16 & 0x7FFFu) != 0u && (s16 & 0x7FFFu) < 0x0400u) return;
    const float sc = fp16_to_f32(s16);
    if (sc == 0.0f) return;
    const double inv = 1.0 / static_cast<double>(sc);
    for (uint32_t i = 0; i < len; ++i) y_loc[i] = u_clean[i];
    double loss = 0.0;
    for (uint32_t i = 0; i < len; ++i) {
      const int32_t q = ldlq_rint_clamp_i32(y_loc[i] * inv, q_lo, q_hi);
      const float wh = sc * static_cast<float>(q);
      q_tmp[i] = q;
      wh_tmp[i] = wh;
      const double dy = static_cast<double>(wh) - y_loc[i];
      loss += factor.d[t0 + i] * dy * dy;
      const double ew = static_cast<double>(wh) - static_cast<double>(w_clean[i]);
      if (ew != 0.0 && i + 1u < len) {
        const double* lam_row = factor.lam.data() + static_cast<size_t>(t0 + i) * eff_k + t0;
        for (uint32_t s = i + 1u; s < len; ++s) {
          y_loc[s] -= ew * lam_row[s];
        }
      }
    }
    if (std::isfinite(loss) && loss < best_loss) {
      best_loss = loss;
      best_s16 = s16;
      for (uint32_t i = 0; i < len; ++i) {
        q_s_out[i] = q_tmp[i];
        w_hat_out[i] = wh_tmp[i];
      }
    }
  };

  for (int c = 0; c < n_cands; ++c) eval_ldlq_s16(cands[c]);
  const uint16_t win = best_s16;
  for (int dd = -2; dd <= 2; ++dd) {
    if (dd == 0) continue;
    eval_ldlq_s16(allow_negative_scale ? step_signed_fp16_bits(win, dd)
                                       : step_pos_fp16_bits(win, dd));
  }
  best_s16_out = best_s16;
}

}  // namespace

Result<LdlqFactor> prepare_ldlq_factor_for_group(const double* h_reg_kk,
                                                 uint32_t cols,
                                                 uint16_t group_size,
                                                 double extra_ridge_rel,
                                                 bool act_order,
                                                 bool hadamard_w4) {
  if (h_reg_kk == nullptr || cols == 0u) {
    return Result<LdlqFactor>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "prepare_ldlq_factor_for_group: null h_reg_kk or cols == 0");
  }
  const uint16_t eff_gs = (group_size == 0u) ? 32u : group_size;
  if ((eff_gs % 32u) != 0u) {
    return Result<LdlqFactor>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "prepare_ldlq_factor_for_group: group_size must be a multiple of 32");
  }

  std::vector<double> h_rot;
  const double* h_ptr = h_reg_kk;
  uint32_t eff_cols = cols;

  if (hadamard_w4) {
    eff_cols = static_cast<uint32_t>(align_up(cols, eff_gs));
    h_rot.assign(static_cast<size_t>(eff_cols) * eff_cols, 0.0);
    for (uint32_t i = 0; i < cols; ++i) {
      std::memcpy(h_rot.data() + static_cast<size_t>(i) * eff_cols,
                  h_reg_kk + static_cast<size_t>(i) * cols, cols * sizeof(double));
    }
    // Transform H -> F_32 * H * F_32 along rows then columns (F_32 is symmetric orthonormal).
    for (uint32_t i = 0; i < eff_cols; ++i) {
      double* row = h_rot.data() + static_cast<size_t>(i) * eff_cols;
      for (uint32_t b = 0; b < eff_cols; b += 32u) fwht32_f64_inplace(row + b);
    }
    std::vector<double> col_buf(eff_cols);
    for (uint32_t j = 0; j < eff_cols; ++j) {
      for (uint32_t i = 0; i < eff_cols; ++i) {
        col_buf[i] = h_rot[static_cast<size_t>(i) * eff_cols + j];
      }
      for (uint32_t b = 0; b < eff_cols; b += 32u) fwht32_f64_inplace(col_buf.data() + b);
      for (uint32_t i = 0; i < eff_cols; ++i) {
        h_rot[static_cast<size_t>(i) * eff_cols + j] = col_buf[i];
      }
    }
    // Ensure padded diagonal entries > 0 if cols < eff_cols.
    if (cols < eff_cols) {
      double tr = 0.0;
      for (uint32_t i = 0; i < eff_cols; ++i) tr += h_rot[static_cast<size_t>(i) * eff_cols + i];
      const double pad_eps = std::max(1e-6 * (tr / eff_cols), 1e-12);
      for (uint32_t i = 0; i < eff_cols; ++i) {
        h_rot[static_cast<size_t>(i) * eff_cols + i] += pad_eps;
      }
    }
    h_ptr = h_rot.data();
  }

  std::vector<uint32_t> ord;
  if (act_order) {
    ord = build_group_act_order(h_ptr, eff_cols, eff_gs);
  }
  return factor_hessian_ldlq(h_ptr, eff_cols, extra_ridge_rel, act_order ? ord.data() : nullptr);
}

Result<void> quantize_f32_to_xe_ldlq(ArcjetDType dst_dtype,
                                     uint16_t group_size,
                                     uint64_t n,
                                     uint64_t k,
                                     const float* src,
                                     const LdlqFactor& factor,
                                     std::vector<uint8_t>& dst,
                                     const QuantizeOptions& qopts) {
  if (src == nullptr || n == 0ULL || k == 0ULL) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "quantize_f32_to_xe_ldlq: invalid matrix dimensions or null src");
  }

  enum class LdlqFormatKind {
    W4_NATIVE,
    W5_W6_NATIVE,
    W8_FAKE_QUANT,
    W8_NATIVE,
  };

  LdlqFormatKind kind = LdlqFormatKind::W4_NATIVE;
  uint16_t eff_gs = 32u;
  int bits = 4;
  bool use_zp = false;

  if (dst_dtype == ArcjetDType::W8_XE && qopts.w8_fake_quant != W8ContainerMode::NONE) {
    if (!ldlq_decode_w8_fake_mode(qopts.w8_fake_quant, use_zp, bits, eff_gs)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "quantize_f32_to_xe_ldlq: invalid W8ContainerMode");
    }
    if (group_size != 0u && group_size != 32u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "quantize_f32_to_xe_ldlq: W8 fake-quant requires container gs=32");
    }
    if ((k % eff_gs) != 0ULL) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "quantize_f32_to_xe_ldlq: K must be divisible by fake-quant gs");
    }
    kind = LdlqFormatKind::W8_FAKE_QUANT;
  } else if (dst_dtype == ArcjetDType::W4_XE) {
    if (qopts.asymmetric_w4 && qopts.scale_word_zp) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "quantize_f32_to_xe_ldlq: W4_XE asymmetric_w4 and scale_word_zp are mutually exclusive");
    }
    eff_gs = (group_size == 0u) ? 32u : group_size;
    if ((eff_gs % 32u) != 0u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "quantize_f32_to_xe_ldlq: W4_XE group_size must be multiple of 32");
    }
    bits = 4;
    use_zp = qopts.asymmetric_w4;
    kind = LdlqFormatKind::W4_NATIVE;
  } else if (dst_dtype == ArcjetDType::W6_XE || dst_dtype == ArcjetDType::W5_XE) {
    eff_gs = (group_size == 0u) ? 64u : group_size;
    if (eff_gs != 32u && eff_gs != 64u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "quantize_f32_to_xe_ldlq: W6_XE/W5_XE group_size must be 32 or 64");
    }
    bits = (dst_dtype == ArcjetDType::W6_XE) ? 6 : 5;
    use_zp = qopts.scale_word_zp;
    kind = LdlqFormatKind::W5_W6_NATIVE;
  } else if (dst_dtype == ArcjetDType::W8_XE || dst_dtype == ArcjetDType::Q8_0_XE) {
    eff_gs = (dst_dtype == ArcjetDType::Q8_0_XE || group_size == 0u) ? 32u : group_size;
    if ((eff_gs % 32u) != 0u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "quantize_f32_to_xe_ldlq: W8_XE group_size must be multiple of 32");
    }
    bits = 8;
    use_zp = false;
    kind = LdlqFormatKind::W8_NATIVE;
  } else {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "quantize_f32_to_xe_ldlq: unsupported target dtype");
  }

  const uint16_t container_gs =
      (kind == LdlqFormatKind::W8_FAKE_QUANT) ? uint16_t{32} : eff_gs;
  const bool container_zp =
      (kind == LdlqFormatKind::W4_NATIVE && use_zp) ||
      (kind == LdlqFormatKind::W5_W6_NATIVE && use_zp);
  uint64_t nk = 0ULL;
  const uint64_t expected_bytes =
      xe_packed_matrix_bytes(dst_dtype, n, k, container_gs, 1, container_zp);
  if (!ldlq_checked_mul_u64(n, k, nk) || nk > std::numeric_limits<size_t>::max() / sizeof(float) ||
      expected_bytes == 0ULL || expected_bytes > std::numeric_limits<size_t>::max()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "quantize_f32_to_xe_ldlq: matrix dimensions overflow");
  }

  const bool do_hadamard_w4 = (kind == LdlqFormatKind::W4_NATIVE && qopts.hadamard_w4);
  const uint64_t eff_k = do_hadamard_w4 ? align_up(k, eff_gs) : k;
  auto sched_res = build_elim_schedule(factor, eff_k, eff_gs);
  if (!sched_res.ok()) return Result<void>::Err(sched_res.error(), sched_res.message());
  const std::vector<ElimGroupSchedule>& sched = sched_res.value();

  const uint64_t n_pad = align_up(n, 8);
  const uint64_t nb_cnt = n_pad / 8;
  dst.assign(static_cast<size_t>(expected_bytes), 0u);

  const uint64_t k_pad_w4_w8 = align_up(k, eff_gs);
  const uint64_t k_pad_w56 =
      (dst_dtype == ArcjetDType::W5_XE) ? align_up(k, 64) : align_up(k, eff_gs);

  // Parallelize over 8-row `nb` blocks: each `nb` executes an identical FP64 instruction sequence
  // independent of thread chunking so `threads=1` and `threads=N` are 100% byte-identical!
  parallel_chunks(qopts.threads, nb_cnt, 1, [&](uint64_t nb_begin, uint64_t nb_end) {
    // Per-worker scratch buffers for up to 8 rows in one `nb` block.
    std::vector<float> w_rows(static_cast<size_t>(8ULL * eff_k), 0.0f);
    std::vector<double> e_ord(static_cast<size_t>(8ULL * eff_k), 0.0);
    std::vector<double> u_blk(static_cast<size_t>(8ULL * eff_gs), 0.0);
    std::vector<float> w_blk(eff_gs, 0.0f);
    std::vector<float> wh_blk(eff_gs, 0.0f);
    std::vector<int32_t> q_i32(eff_gs, 0);
    std::vector<uint8_t> q_u8(eff_gs, 0u);
    std::vector<int32_t> q_nat(eff_gs, 0);

    for (uint64_t nb = nb_begin; nb < nb_end; ++nb) {
      const uint64_t r0 = nb * 8ULL;
      const uint64_t r_end = std::min<uint64_t>(n, r0 + 8ULL);
      const uint32_t r_cnt = static_cast<uint32_t>(r_end - r0);
      if (r_cnt == 0u) continue;

      for (uint32_t ri = 0; ri < r_cnt; ++ri) {
        float* dst_row = w_rows.data() + static_cast<size_t>(ri) * eff_k;
        std::fill(dst_row, dst_row + eff_k, 0.0f);
        std::memcpy(dst_row, src + (r0 + ri) * k, static_cast<size_t>(k) * sizeof(float));
        if (do_hadamard_w4) {
          for (uint64_t kb = 0; kb < eff_k / 32ULL; ++kb) {
            fwht32_inplace(dst_row + kb * 32ULL);
          }
        }
      }
      std::fill(e_ord.begin(), e_ord.begin() + static_cast<size_t>(r_cnt) * eff_k, 0.0);

      for (const ElimGroupSchedule& eg : sched) {
        const uint32_t t0 = eg.t0;
        const uint32_t len = eg.len;
        const uint64_t nat_g = eg.nat_g;
        const uint64_t g_col0 = nat_g * eff_gs;

        // 1. Initialize u_blk[ri, 0..len-1] = W[r, ord[t0 + i]] and subtract inter-group feedback
        //    E[0..r_cnt-1, 0..t0-1] * Lam[0..t0-1, t0..t0+len-1] reusing Lam across all 8 rows!
        for (uint32_t ri = 0; ri < r_cnt; ++ri) {
          const float* wr = w_rows.data() + static_cast<size_t>(ri) * eff_k;
          double* ur = u_blk.data() + static_cast<size_t>(ri) * eff_gs;
          for (uint32_t i = 0; i < len; ++i) {
            ur[i] = static_cast<double>(wr[factor.order[t0 + i]]);
          }
        }
        for (uint32_t j = 0; j < t0; ++j) {
          const double* lam_j = factor.lam.data() + static_cast<size_t>(j) * eff_k + t0;
          for (uint32_t ri = 0; ri < r_cnt; ++ri) {
            const double ej = e_ord[static_cast<size_t>(ri) * eff_k + j];
            if (ej == 0.0) continue;
            double* ur = u_blk.data() + static_cast<size_t>(ri) * eff_gs;
            for (uint32_t i = 0; i < len; ++i) {
              ur[i] -= ej * lam_j[i];
            }
          }
        }

        // 2. Optimize group scale/zero-point + intra-group LDLQ and write directly to Xe planes.
        for (uint32_t ri = 0; ri < r_cnt; ++ri) {
          const uint64_t r = r0 + ri;
          const uint64_t lane = r & 7ULL;
          const float* wr = w_rows.data() + static_cast<size_t>(ri) * eff_k;
          const double* ur = u_blk.data() + static_cast<size_t>(ri) * eff_gs;
          double* er = e_ord.data() + static_cast<size_t>(ri) * eff_k;

          for (uint32_t i = 0; i < len; ++i) {
            w_blk[i] = wr[factor.order[t0 + i]];
          }

          if (kind == LdlqFormatKind::W4_NATIVE) {
            const uint64_t k_blocks_32 = k_pad_w4_w8 / 32ULL;
            const uint64_t num_kg = k_pad_w4_w8 / eff_gs;
            const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 128ULL);
            const size_t p2_bytes = static_cast<size_t>(nb_cnt * num_kg * 16ULL);
            auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
            auto* p2 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes);
            auto* p3 = use_zp ? reinterpret_cast<uint16_t*>(dst.data() + p1_bytes + p2_bytes)
                              : nullptr;

            if (use_zp) {
              uint16_t best_dh = 0u, best_zh = 0u;
              solve_group_w4_asym_ldlq(len, t0, static_cast<uint32_t>(eff_k), ur, w_blk.data(),
                                       factor, eg.s_wt.data(), best_dh, best_zh, q_u8.data(),
                                       wh_blk.data());
              std::fill(q_nat.begin(), q_nat.end(), 0);
              for (uint32_t i = 0; i < len; ++i) {
                er[t0 + i] = static_cast<double>(wh_blk[i]) - static_cast<double>(w_blk[i]);
                const uint32_t local_c =
                    static_cast<uint32_t>(factor.order[t0 + i] - g_col0);
                q_nat[local_c] = static_cast<int32_t>(q_u8[i]);
              }
              const size_t sidx = ldlq_soa_sg8_idx(nb, nat_g, num_kg, lane);
              p2[sidx] = best_dh;
              p3[sidx] = best_zh;
              for (uint16_t i = 0; i < eff_gs; ++i) {
                ldlq_write_sg8_nibble(p1, k_blocks_32, r, g_col0 + i,
                                      static_cast<uint8_t>(q_nat[i]));
              }
            } else if (qopts.scale_word_zp) {
              uint16_t best_word = 0u;
              uint16_t final_s16 = 0u;
              int32_t final_z = 0;
              solve_group_scale_word_zp_ldlq(4, qopts.zp_no_subnormal, len, t0,
                                             static_cast<uint32_t>(eff_k), ur, w_blk.data(),
                                             factor, eg.s_wt.data(), best_word, final_s16,
                                             final_z, q_i32.data(), wh_blk.data());
              std::fill(q_nat.begin(), q_nat.end(), final_z);
              for (uint32_t i = 0; i < len; ++i) {
                er[t0 + i] = static_cast<double>(wh_blk[i]) - static_cast<double>(w_blk[i]);
                const uint32_t local_c =
                    static_cast<uint32_t>(factor.order[t0 + i] - g_col0);
                q_nat[local_c] = std::clamp(q_i32[i] + final_z, 0, 15);
              }
              p2[ldlq_soa_sg8_idx(nb, nat_g, num_kg, lane)] = best_word;
              for (uint16_t i = 0; i < eff_gs; ++i) {
                ldlq_write_sg8_nibble(p1, k_blocks_32, r, g_col0 + i,
                                      static_cast<uint8_t>(q_nat[i]));
              }
            } else {
              uint16_t best_dh = 0u;
              solve_group_w4_sym_ldlq(len, t0, static_cast<uint32_t>(eff_k), ur, w_blk.data(),
                                      factor, eg.s_wt.data(), best_dh, q_i32.data(),
                                      wh_blk.data());
              std::fill(q_nat.begin(), q_nat.end(), 0);
              for (uint32_t i = 0; i < len; ++i) {
                er[t0 + i] = static_cast<double>(wh_blk[i]) - static_cast<double>(w_blk[i]);
                const uint32_t local_c =
                    static_cast<uint32_t>(factor.order[t0 + i] - g_col0);
                q_nat[local_c] = q_i32[i];
              }
              p2[ldlq_soa_sg8_idx(nb, nat_g, num_kg, lane)] = best_dh;
              for (uint16_t i = 0; i < eff_gs; ++i) {
                ldlq_write_sg8_nibble(p1, k_blocks_32, r, g_col0 + i,
                                      static_cast<uint8_t>(q_nat[i] + 8));
              }
            }
          } else if (kind == LdlqFormatKind::W5_W6_NATIVE) {
            const bool is_w6 = (dst_dtype == ArcjetDType::W6_XE);
            const int32_t half_lvl = is_w6 ? 32 : 16;
            const uint64_t k_blocks_32 = k_pad_w56 / 32ULL;
            const uint64_t k_blocks_64 = k_pad_w56 / 64ULL;
            const uint64_t num_kg = k_pad_w56 / eff_gs;
            const uint64_t halves = eff_gs / 32ULL;
            const size_t p1_bytes = is_w6 ? static_cast<size_t>(nb_cnt * k_blocks_32 * 192ULL)
                                          : static_cast<size_t>(nb_cnt * k_blocks_64 * 320ULL);
            auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
            auto* p2 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes);

            uint16_t p2_word = 0u;
            std::fill(q_nat.begin(), q_nat.end(), 0);
            if (use_zp) {
              uint16_t final_s16 = 0u;
              int32_t final_z = 0;
              solve_group_scale_word_zp_ldlq(
                  bits, qopts.zp_no_subnormal, len, t0, static_cast<uint32_t>(eff_k), ur,
                  w_blk.data(), factor, eg.s_wt.data(), p2_word, final_s16, final_z, q_i32.data(),
                  wh_blk.data());
              // Zero-padded tail columns carry q_val = 0 -> q_s = final_z - half_lvl -> exact 0.0f.
              std::fill(q_nat.begin(), q_nat.end(), final_z - half_lvl);
              for (uint32_t i = 0; i < len; ++i) {
                er[t0 + i] = static_cast<double>(wh_blk[i]) - static_cast<double>(w_blk[i]);
                const uint32_t local_c =
                    static_cast<uint32_t>(factor.order[t0 + i] - g_col0);
                q_nat[local_c] = (q_i32[i] + final_z) - half_lvl;
              }
            } else {
              solve_group_sym_signed_ldlq(
                  bits, /*allow_negative_scale=*/true, qopts.zp_no_subnormal, len, t0,
                  static_cast<uint32_t>(eff_k), ur, w_blk.data(), factor, eg.s_wt.data(), p2_word,
                  q_i32.data(), wh_blk.data());
              for (uint32_t i = 0; i < len; ++i) {
                er[t0 + i] = static_cast<double>(wh_blk[i]) - static_cast<double>(w_blk[i]);
                const uint32_t local_c =
                    static_cast<uint32_t>(factor.order[t0 + i] - g_col0);
                q_nat[local_c] = q_i32[i];
              }
            }

            p2[ldlq_soa_sg8_idx(nb, nat_g, num_kg, lane)] = p2_word;
            for (uint64_t h = 0; h < halves; ++h) {
              const uint64_t kb = nat_g * halves + h;
              if (is_w6) {
                ldlq_pack_w6_xe_k32_tile(p1, nb, kb, k_blocks_32, lane, q_nat.data() + h * 32ULL);
              } else {
                ldlq_pack_w5_xe_k32_subtile(p1, nb, kb >> 1, kb & 1ULL, k_blocks_64, lane,
                                            q_nat.data() + h * 32ULL);
              }
            }
          } else if (kind == LdlqFormatKind::W8_FAKE_QUANT) {
            const uint64_t k_blocks_32 = k / 32ULL;
            const uint64_t halves = eff_gs / 32ULL;
            const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 256ULL);
            auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
            auto* p2 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes);

            uint16_t final_s16 = 0u;
            std::fill(q_nat.begin(), q_nat.end(), 0);
            if (use_zp) {
              uint16_t best_word = 0u;
              int32_t final_z = 0;
              solve_group_scale_word_zp_ldlq(
                  bits, qopts.zp_no_subnormal, len, t0, static_cast<uint32_t>(eff_k), ur,
                  w_blk.data(), factor, eg.s_wt.data(), best_word, final_s16, final_z,
                  q_i32.data(), wh_blk.data());
              for (uint32_t i = 0; i < len; ++i) {
                er[t0 + i] = static_cast<double>(wh_blk[i]) - static_cast<double>(w_blk[i]);
                const uint32_t local_c =
                    static_cast<uint32_t>(factor.order[t0 + i] - g_col0);
                q_nat[local_c] = q_i32[i];
              }
            } else {
              solve_group_sym_signed_ldlq(
                  bits, /*allow_negative_scale=*/true, qopts.zp_no_subnormal, len, t0,
                  static_cast<uint32_t>(eff_k), ur, w_blk.data(), factor, eg.s_wt.data(),
                  final_s16, q_i32.data(), wh_blk.data());
              for (uint32_t i = 0; i < len; ++i) {
                er[t0 + i] = static_cast<double>(wh_blk[i]) - static_cast<double>(w_blk[i]);
                const uint32_t local_c =
                    static_cast<uint32_t>(factor.order[t0 + i] - g_col0);
                q_nat[local_c] = q_i32[i];
              }
            }

            for (uint64_t h = 0; h < halves; ++h) {
              const uint64_t kb = nat_g * halves + h;
              p2[ldlq_soa_sg8_idx(nb, kb, k_blocks_32, lane)] = final_s16;
              for (uint64_t u = 0; u < 8; ++u) {
                uint32_t packed = 0u;
                for (uint64_t b_idx = 0; b_idx < 4; ++b_idx) {
                  const int32_t q = q_nat[h * 32ULL + u * 4ULL + b_idx];
                  packed |=
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)))
                       << (b_idx * 8));
                }
                p1[ldlq_vnni4_word_idx(nb, kb, k_blocks_32, u, lane)] = packed;
              }
            }
          } else {
            // Native W8_XE / Q8_0_XE
            const uint64_t k_blocks_32 = k_pad_w4_w8 / 32ULL;
            const uint64_t num_kg = k_pad_w4_w8 / eff_gs;
            const uint64_t halves = eff_gs / 32ULL;
            const size_t p1_bytes = static_cast<size_t>(nb_cnt * k_blocks_32 * 256ULL);
            auto* p1 = reinterpret_cast<uint32_t*>(dst.data());
            auto* p2 = reinterpret_cast<uint16_t*>(dst.data() + p1_bytes);

            uint16_t best_s16 = 0u;
            solve_group_sym_signed_ldlq(
                8, /*allow_negative_scale=*/false, /*no_subnormal=*/false, len, t0,
                static_cast<uint32_t>(eff_k), ur, w_blk.data(), factor, eg.s_wt.data(), best_s16,
                q_i32.data(), wh_blk.data());
            std::fill(q_nat.begin(), q_nat.end(), 0);
            for (uint32_t i = 0; i < len; ++i) {
              er[t0 + i] = static_cast<double>(wh_blk[i]) - static_cast<double>(w_blk[i]);
              const uint32_t local_c =
                  static_cast<uint32_t>(factor.order[t0 + i] - g_col0);
              q_nat[local_c] = q_i32[i];
            }

            p2[ldlq_soa_sg8_idx(nb, nat_g, num_kg, lane)] = best_s16;
            for (uint64_t h = 0; h < halves; ++h) {
              const uint64_t kb = nat_g * halves + h;
              for (uint64_t u = 0; u < 8; ++u) {
                uint32_t packed = 0u;
                for (uint64_t b_idx = 0; b_idx < 4; ++b_idx) {
                  const int32_t q = q_nat[h * 32ULL + u * 4ULL + b_idx];
                  packed |=
                      (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)))
                       << (b_idx * 8));
                }
                p1[ldlq_vnni4_word_idx(nb, kb, k_blocks_32, u, lane)] = packed;
              }
            }
          }
        }
      }

      // Preserve exact-0.0f zero-padded column invariant on trailing padded groups (when k < k_pad_w56)
      // for W5_XE(g32) with K % 64 == 32 where num_kg = k_pad_w56 / 32 has an unused odd sub-tile.
      // (`dst` was zero-initialized, so unused sub-tiles have p2_word == 0 -> sc == 0.0f -> 0.0f!)
    }
  });

  return Result<void>::Ok();
}

bool ldlq_target_group_size(ArcjetDType dtype,
                            uint16_t group_size,
                            W8ContainerMode w8_fake_quant,
                            uint16_t& factor_group_size_out) noexcept {
  factor_group_size_out = 0u;
  if (dtype == ArcjetDType::W8_XE && w8_fake_quant != W8ContainerMode::NONE) {
    bool zp = false;
    int bits = 0;
    uint16_t gs = 0u;
    if (!ldlq_decode_w8_fake_mode(w8_fake_quant, zp, bits, gs)) return false;
    factor_group_size_out = gs;
    return true;
  }
  const uint16_t gs = group_size;
  switch (dtype) {
    case ArcjetDType::W4_XE:
    case ArcjetDType::W8_XE:
      if (gs == 0u || (gs % 32u) != 0u) return false;
      factor_group_size_out = gs;
      return true;
    case ArcjetDType::W6_XE:
    case ArcjetDType::W5_XE:
      if (gs != 32u && gs != 64u) return false;
      factor_group_size_out = gs;
      return true;
    default:
      return false;
  }
}

namespace {

static_assert(std::endian::native == std::endian::little,
              "ARCJet .ajhs/.ajmr binary payloads assume little-endian host");

constexpr char kStoreAjhsMagic[8] = {'A', 'J', 'H', 'S', '\x01', '\x00', '\x00', '\x00'};
constexpr char kStoreAjmrMagic[8] = {'A', 'J', 'M', 'R', '\x01', '\x00', '\x00', '\x00'};
constexpr uint32_t kAjhsFlagPackedUpper = 1u;  // payload = packed upper triangle, else full [K, K]
constexpr uint32_t kAjhsFlagMean = 2u;         // payload already divided by row_count
constexpr uint64_t kDownPoolMaxTokens = 2048ULL;
constexpr uint32_t kMaxConcurrentLargeMoeFactors = 4u;

uint32_t store_rd_le32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t store_rd_le64(const uint8_t* p) noexcept {
  uint64_t v = 0ULL;
  for (int b = 7; b >= 0; --b) v = (v << 8) | static_cast<uint64_t>(p[b]);
  return v;
}

void store_wr_le32(uint8_t* p, uint32_t v) noexcept {
  for (int b = 0; b < 4; ++b) p[b] = static_cast<uint8_t>((v >> (8 * b)) & 0xFFu);
}

void store_wr_le64(uint8_t* p, uint64_t v) noexcept {
  for (int b = 0; b < 8; ++b) p[b] = static_cast<uint8_t>((v >> (8 * b)) & 0xFFu);
}

uint64_t store_upper_count(uint32_t cols) noexcept {
  return (static_cast<uint64_t>(cols) * (static_cast<uint64_t>(cols) + 1ULL)) / 2ULL;
}

bool store_parse_blk(const std::string& name, uint32_t& layer, std::string& sub) {
  if (name.compare(0, 4, "blk.") != 0) return false;
  const size_t dot = name.find('.', 4);
  if (dot == std::string::npos || dot == 4) return false;
  uint64_t v = 0;
  for (size_t i = 4; i < dot; ++i) {
    if (name[i] < '0' || name[i] > '9') return false;
    v = v * 10ULL + static_cast<uint64_t>(name[i] - '0');
    if (v > UINT32_MAX) return false;
  }
  layer = static_cast<uint32_t>(v);
  sub = name.substr(dot + 1);
  return true;
}

/// Projections of a layer that read the shared pre-attention (`attn_in`) or pre-FFN (`mlp_in`) input.
const char* shared_site_for(const std::string& sub) {
  static const char* kAttnIn[] = {"attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight",
                                  "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight",
                                  "attn_q.weight", "attn_k.weight", "attn_v.weight",
                                  "indexer.q_proj.weight", "indexer.k_proj.weight"};
  static const char* kMlpIn[] = {"ffn_gate_shexp.weight", "ffn_up_shexp.weight"};
  for (const char* s : kAttnIn) {
    if (sub == s) return "attn_in";
  }
  for (const char* s : kMlpIn) {
    if (sub == s) return "mlp_in";
  }
  return nullptr;
}

uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t n) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

/// `out[t, i] = SiLU(gate[i, :] . x_t) * (up[i, :] . x_t)` for `n` rows of `x` (`[n, hidden]`).
void swiglu_rows(const float* x, uint64_t n, uint32_t hidden, const float* gate, const float* up,
                 uint32_t inter, float* out) {
  const uint32_t h4 = hidden & ~3u;
  for (uint64_t t = 0; t < n; ++t) {
    const float* xt = x + static_cast<size_t>(t) * hidden;
    float* ot = out + static_cast<size_t>(t) * inter;
    for (uint32_t i = 0; i < inter; ++i) {
      const float* g = gate + static_cast<size_t>(i) * hidden;
      const float* u = up + static_cast<size_t>(i) * hidden;
      float gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f, gv3 = 0.0f;
      float uv0 = 0.0f, uv1 = 0.0f, uv2 = 0.0f, uv3 = 0.0f;
      for (uint32_t k = 0; k < h4; k += 4u) {
        const float x0 = xt[k + 0u], x1 = xt[k + 1u], x2 = xt[k + 2u], x3 = xt[k + 3u];
        gv0 += g[k + 0u] * x0;
        gv1 += g[k + 1u] * x1;
        gv2 += g[k + 2u] * x2;
        gv3 += g[k + 3u] * x3;
        uv0 += u[k + 0u] * x0;
        uv1 += u[k + 1u] * x1;
        uv2 += u[k + 2u] * x2;
        uv3 += u[k + 3u] * x3;
      }
      double gv = static_cast<double>((gv0 + gv1) + (gv2 + gv3));
      double uv = static_cast<double>((uv0 + uv1) + (uv2 + uv3));
      for (uint32_t k = h4; k < hidden; ++k) {
        gv += static_cast<double>(g[k]) * xt[k];
        uv += static_cast<double>(u[k]) * xt[k];
      }
      ot[i] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
    }
  }
}

}  // namespace

struct LdlqHessianStore::Impl {
  struct DenseEntry {
    std::string path;
    uint64_t data_offset = 0;
    uint32_t cols = 0;
    uint32_t flags = 0;
    uint64_t row_count = 0;
  };

  bool is_open = false;
  std::string dir;
  uint32_t num_layers = 0;
  std::map<std::string, DenseEntry> dense;
  std::map<uint32_t, std::string> routed_paths;

  // One-layer dense factor cache.
  int64_t cache_layer = -1;
  std::map<std::string, std::unique_ptr<LdlqFactor>> cache;

  // One-layer routed MoE state.
  int64_t moe_layer = -1;
  uint32_t moe_hidden = 0;
  uint32_t moe_experts = 0;
  uint64_t moe_pool_tokens = 0;
  std::vector<float> moe_x;                             // [tokens, hidden]
  std::vector<float> moe_pool_x;                        // [moe_pool_tokens, hidden] strided layer tokens
  std::vector<std::vector<uint32_t>> tokens_by_expert;  // [experts] -> token rows
  std::vector<double> t_pool;                           // [hidden, hidden] mean covariance

  // Concurrency cap (`<= 4` simultaneous `K >= 1024` FP64 Cholesky factorizations) so peak RAM
  // stays strictly `<= 2.0 GiB` even at `--threads 16`.
  mutable std::mutex factor_sem_mu;
  mutable std::condition_variable factor_sem_cv;
  mutable uint32_t active_large_factors = 0;

  void reset_state() {
    is_open = false;
    dir.clear();
    num_layers = 0;
    dense.clear();
    routed_paths.clear();
    cache_layer = -1;
    cache.clear();
    moe_layer = -1;
    moe_hidden = 0;
    moe_experts = 0;
    moe_pool_tokens = 0;
    moe_x.clear();
    moe_x.shrink_to_fit();
    moe_pool_x.clear();
    moe_pool_x.shrink_to_fit();
    tokens_by_expert.clear();
    t_pool.clear();
  }

  Result<void> index_ajhs(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) return Result<void>::Err(ErrorCode::IO_ERROR, "cannot open " + path);
    is.seekg(0, std::ios::end);
    const auto end_pos = is.tellg();
    if (!is || end_pos < 0) {
      return Result<void>::Err(ErrorCode::IO_ERROR, "cannot determine file size for " + path);
    }
    const uint64_t fsize = static_cast<uint64_t>(end_pos);
    is.seekg(0, std::ios::beg);
    uint8_t hdr[16];
    if (!is.read(reinterpret_cast<char*>(hdr), 16) || std::memcmp(hdr, kStoreAjhsMagic, 8) != 0) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "bad .ajhs header: " + path);
    }
    const uint32_t n_entries = store_rd_le32(hdr + 8);
    for (uint32_t i = 0; i < n_entries; ++i) {
      uint8_t b4[4];
      if (!is.read(reinterpret_cast<char*>(b4), 4)) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "truncated .ajhs entry: " + path);
      }
      const uint32_t nlen = store_rd_le32(b4);
      if (nlen == 0u || nlen > 4096u) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "bad .ajhs entry name: " + path);
      }
      std::string name(nlen, '\0');
      uint8_t eh[16];
      if (!is.read(name.data(), nlen) || !is.read(reinterpret_cast<char*>(eh), 16)) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "truncated .ajhs entry: " + path);
      }
      const auto data_pos = is.tellg();
      if (!is || data_pos < 0) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "bad stream offset in " + path);
      }
      DenseEntry en;
      en.path = path;
      en.cols = store_rd_le32(eh + 0);
      en.flags = store_rd_le32(eh + 4);
      en.row_count = store_rd_le64(eh + 8);
      en.data_offset = static_cast<uint64_t>(data_pos);
      if (en.cols == 0u || en.cols > 65536u) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "bad .ajhs cols for " + name);
      }
      const uint64_t n_doubles = (en.flags & kAjhsFlagPackedUpper)
                                     ? store_upper_count(en.cols)
                                     : static_cast<uint64_t>(en.cols) * en.cols;
      uint64_t bytes = 0ULL;
      if (!ldlq_checked_mul_u64(n_doubles, sizeof(double), bytes) ||
          en.data_offset > fsize || bytes > fsize - en.data_offset) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "truncated .ajhs payload for " + name);
      }
      is.seekg(static_cast<std::streamoff>(en.data_offset + bytes), std::ios::beg);
      if (!is) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "seek failed in " + path);
      }
      dense[name] = std::move(en);
    }
    return Result<void>::Ok();
  }

  Result<void> read_entry(const DenseEntry& en, std::vector<double>& cov) const {
    std::ifstream is(en.path, std::ios::binary);
    if (!is) return Result<void>::Err(ErrorCode::IO_ERROR, "cannot open " + en.path);
    is.seekg(static_cast<std::streamoff>(en.data_offset), std::ios::beg);
    const uint32_t K = en.cols;
    cov.assign(static_cast<size_t>(K) * K, 0.0);
    if (en.flags & kAjhsFlagPackedUpper) {
      std::vector<double> up(static_cast<size_t>(store_upper_count(K)));
      if (!is.read(reinterpret_cast<char*>(up.data()),
                   static_cast<std::streamsize>(up.size() * sizeof(double)))) {
        return Result<void>::Err(ErrorCode::IO_ERROR, "short read on " + en.path);
      }
      size_t idx = 0;
      for (uint32_t i = 0; i < K; ++i) {
        for (uint32_t j = i; j < K; ++j) {
          const double v = up[idx++];
          cov[static_cast<size_t>(i) * K + j] = v;
          cov[static_cast<size_t>(j) * K + i] = v;
        }
      }
    } else if (!is.read(reinterpret_cast<char*>(cov.data()),
                        static_cast<std::streamsize>(cov.size() * sizeof(double)))) {
      return Result<void>::Err(ErrorCode::IO_ERROR, "short read on " + en.path);
    }
    if (!(en.flags & kAjhsFlagMean)) {
      if (en.row_count == 0ULL) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "zero row_count in " + en.path);
      }
      const double inv_n = 1.0 / static_cast<double>(en.row_count);
      for (double& v : cov) v *= inv_n;
    }
    for (double v : cov) {
      if (!std::isfinite(v)) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "non-finite covariance in " + en.path);
      }
    }
    return Result<void>::Ok();
  }

  const DenseEntry* resolve(const std::string& canonical_name) const {
    auto it = dense.find(canonical_name);
    if (it != dense.end()) return &it->second;
    uint32_t l = 0;
    std::string sub;
    if (!store_parse_blk(canonical_name, l, sub)) return nullptr;
    const char* site = shared_site_for(sub);
    if (site == nullptr) return nullptr;
    it = dense.find("blk." + std::to_string(l) + "." + site);
    return (it != dense.end()) ? &it->second : nullptr;
  }

  void gather_expert_rows(uint32_t e, std::vector<float>& out) const {
    const auto& toks = tokens_by_expert[e];
    out.resize(toks.size() * static_cast<size_t>(moe_hidden));
    for (size_t i = 0; i < toks.size(); ++i) {
      std::memcpy(out.data() + i * moe_hidden,
                  moe_x.data() + static_cast<size_t>(toks[i]) * moe_hidden,
                  moe_hidden * sizeof(float));
    }
  }
};

LdlqHessianStore::LdlqHessianStore() : impl_(std::make_unique<Impl>()) {}
LdlqHessianStore::~LdlqHessianStore() = default;

Result<void> LdlqHessianStore::open(const std::string& dir, uint32_t num_hidden_layers) {
  namespace fs = std::filesystem;
  impl_->reset_state();
  std::error_code ec;
  if (dir.empty() || !fs::is_directory(dir, ec) || ec) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "--hessian directory does not exist: " + dir);
  }
  std::vector<std::string> ajhs_files;
  for (const auto& de : fs::directory_iterator(dir, ec)) {
    if (!de.is_regular_file()) continue;
    const std::string fname = de.path().filename().string();
    const auto ends = [&](const char* suf) {
      const size_t n = std::strlen(suf);
      return fname.size() > n && fname.compare(fname.size() - n, n, suf) == 0;
    };
    if (ends(".ajhs")) {
      ajhs_files.push_back(de.path().string());
    } else if (ends(".mlp_routed.ajmr")) {
      uint32_t l = 0;
      std::string sub;
      if (!store_parse_blk(fname, l, sub) || sub != "mlp_routed.ajmr") continue;
      std::ifstream is(de.path(), std::ios::binary);
      uint8_t hdr[32];
      if (!is.read(reinterpret_cast<char*>(hdr), 32) ||
          std::memcmp(hdr, kStoreAjmrMagic, 8) != 0 || store_rd_le32(hdr + 8) != l) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "bad .ajmr header: " + fname);
      }
      impl_->routed_paths[l] = de.path().string();
    }
  }
  if (ec) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "cannot list --hessian dir: " + ec.message());
  }
  std::sort(ajhs_files.begin(), ajhs_files.end());  // deterministic precedence
  for (const auto& p : ajhs_files) {
    auto r = impl_->index_ajhs(p);
    if (!r.ok()) return r;
  }
  if (impl_->dense.empty() && impl_->routed_paths.empty()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "--hessian directory holds no .ajhs/.ajmr files: " + dir);
  }
  impl_->dir = dir;
  impl_->num_layers = num_hidden_layers;
  impl_->is_open = true;
  return Result<void>::Ok();
}

bool LdlqHessianStore::is_open() const noexcept { return impl_->is_open; }

Result<bool> LdlqHessianStore::load_dense_covariance(const std::string& canonical_name,
                                                     uint32_t expected_cols,
                                                     std::vector<double>& cov_out,
                                                     uint64_t& row_count_out) {
  row_count_out = 0;
  const Impl::DenseEntry* en = impl_->resolve(canonical_name);
  if (en == nullptr) return Result<bool>::Ok(false);
  if (en->cols != expected_cols) {
    return Result<bool>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Hessian for " + canonical_name + " has " + std::to_string(en->cols) +
                                 " columns, tensor has " + std::to_string(expected_cols));
  }
  auto r = impl_->read_entry(*en, cov_out);
  if (!r.ok()) return Result<bool>::Err(r.error(), r.message());
  row_count_out = en->row_count;
  return Result<bool>::Ok(true);
}

Result<const LdlqFactor*> LdlqHessianStore::get_dense_factor(const std::string& canonical_name,
                                                             uint32_t cols,
                                                             uint16_t factor_group_size,
                                                             const float* col_scales,
                                                             const uint32_t* col_perm,
                                                             bool hadamard_w4) {
  using R = Result<const LdlqFactor*>;
  const Impl::DenseEntry* en = impl_->resolve(canonical_name);
  if (en == nullptr) return R::Ok(nullptr);

  uint32_t layer = 0;
  std::string sub;
  const int64_t layer_key = store_parse_blk(canonical_name, layer, sub) ? layer : -2;
  if (layer_key != impl_->cache_layer) {
    impl_->cache.clear();
    impl_->cache_layer = layer_key;
  }
  uint64_t th = 1469598103934665603ULL;
  if (col_scales != nullptr) th = fnv1a_bytes(th, col_scales, cols * sizeof(float));
  if (col_perm != nullptr) th = fnv1a_bytes(fnv1a_bytes(th, "p", 1), col_perm, cols * sizeof(uint32_t));
  if (hadamard_w4) th = fnv1a_bytes(th, "H", 1);
  const std::string key = en->path + "@" + std::to_string(en->data_offset) + "|" +
                          std::to_string(cols) + "|" + std::to_string(factor_group_size) + "|" +
                          std::to_string(th);
  auto it = impl_->cache.find(key);
  if (it != impl_->cache.end()) return R::Ok(it->second.get());

  std::vector<double> cov;
  uint64_t n_rows = 0;
  auto lr = load_dense_covariance(canonical_name, cols, cov, n_rows);
  if (!lr.ok()) return R::Err(lr.error(), lr.message());

  if (col_scales != nullptr || col_perm != nullptr) {
    // H'[p, q] = s[pi p] s[pi q] H[pi p, pi q]  for  x'_p = s[pi p] x[pi p].
    std::vector<double> h2(cov.size());
    for (uint32_t p = 0; p < cols; ++p) {
      const uint32_t op = col_perm ? col_perm[p] : p;
      if (op >= cols) return R::Err(ErrorCode::INVALID_ARGUMENT, "col_perm out of range");
      const double sp = col_scales ? static_cast<double>(col_scales[op]) : 1.0;
      for (uint32_t q = 0; q < cols; ++q) {
        const uint32_t oq = col_perm ? col_perm[q] : q;
        if (oq >= cols) return R::Err(ErrorCode::INVALID_ARGUMENT, "col_perm out of range");
        const double sq = col_scales ? static_cast<double>(col_scales[oq]) : 1.0;
        h2[static_cast<size_t>(p) * cols + q] = sp * sq * cov[static_cast<size_t>(op) * cols + oq];
      }
    }
    cov.swap(h2);
  }

  auto reg = regularize_hessian(cov.data(), n_rows, nullptr, cols);
  if (!reg.ok()) return R::Err(reg.error(), reg.message());
  auto fac = prepare_ldlq_factor_for_group(reg.value().h.data(), cols, factor_group_size, 0.0, true,
                                           hadamard_w4);
  if (!fac.ok()) return R::Err(fac.error(), fac.message());
  auto ins = impl_->cache.emplace(key, std::make_unique<LdlqFactor>(std::move(fac.value())));
  return R::Ok(ins.first->second.get());
}

bool LdlqHessianStore::has_layer_routed_moe(uint32_t layer_idx,
                                            const std::string& canonical_name) const noexcept {
  if (impl_->routed_paths.count(layer_idx) == 0u) return false;
  if (canonical_name.empty()) return true;
  uint32_t parsed_l = 0;
  std::string sub;
  if (!store_parse_blk(canonical_name, parsed_l, sub) || parsed_l != layer_idx) return false;
  return sub == "ffn_gate_exps.weight" || sub == "ffn_up_exps.weight" ||
         sub == "ffn_down_exps.weight";
}

Result<void> LdlqHessianStore::prepare_layer_moe(uint32_t layer_idx,
                                                 uint32_t hidden_cols,
                                                 uint32_t num_experts) {
  Impl& im = *impl_;
  if (im.moe_layer == static_cast<int64_t>(layer_idx) && im.moe_hidden == hidden_cols &&
      im.moe_experts == num_experts) {
    return Result<void>::Ok();
  }
  im.cache.clear();
  im.cache_layer = -1;
  im.moe_layer = -1;
  im.moe_pool_tokens = 0;
  im.moe_x.clear();
  im.moe_x.shrink_to_fit();
  im.moe_pool_x.clear();
  im.moe_pool_x.shrink_to_fit();
  im.tokens_by_expert.clear();
  im.t_pool.clear();
  auto it = im.routed_paths.find(layer_idx);
  if (it == im.routed_paths.end()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "no routed MoE stream for blk." + std::to_string(layer_idx));
  }
  std::ifstream is(it->second, std::ios::binary);
  if (!is) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "cannot open " + it->second);
  }
  is.seekg(0, std::ios::end);
  const auto end_pos = is.tellg();
  if (!is || end_pos < 32) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "truncated .ajmr header: " + it->second);
  }
  const uint64_t file_size = static_cast<uint64_t>(end_pos);
  is.seekg(0, std::ios::beg);
  uint8_t hdr[32];
  if (!is.read(reinterpret_cast<char*>(hdr), 32) ||
      std::memcmp(hdr, kStoreAjmrMagic, 8) != 0 || store_rd_le32(hdr + 8) != layer_idx) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "bad .ajmr header: " + it->second);
  }
  const uint32_t f_hidden = store_rd_le32(hdr + 12);
  const uint32_t f_experts = store_rd_le32(hdr + 16);
  const uint32_t f_topk = store_rd_le32(hdr + 20);
  const uint64_t f_tokens = store_rd_le64(hdr + 24);
  if (f_hidden == 0u || f_hidden != hidden_cols || f_experts == 0u || f_experts != num_experts ||
      f_topk == 0u || f_topk > 64u || f_tokens > (1ULL << 24)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "routed MoE stream geometry mismatch for blk." +
                                 std::to_string(layer_idx));
  }
  const uint64_t rec_u16_u64 = static_cast<uint64_t>(f_hidden) + static_cast<uint64_t>(f_topk);
  uint64_t rec_bytes = 0ULL;
  uint64_t payload_bytes = 0ULL;
  uint64_t total_floats = 0ULL;
  if (!ldlq_checked_mul_u64(rec_u16_u64, sizeof(uint16_t), rec_bytes) ||
      !ldlq_checked_mul_u64(f_tokens, rec_bytes, payload_bytes) ||
      payload_bytes > file_size - 32ULL) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "truncated " + it->second);
  }
  if (!ldlq_checked_mul_u64(f_tokens, f_hidden, total_floats) ||
      total_floats > std::numeric_limits<size_t>::max() / sizeof(float)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "routed MoE buffer overflow for blk." + std::to_string(layer_idx));
  }
  const size_t rec_u16 = static_cast<size_t>(rec_u16_u64);
  std::vector<uint16_t> rec(rec_u16);
  im.moe_x.resize(static_cast<size_t>(total_floats));
  im.tokens_by_expert.assign(num_experts, {});
  for (uint64_t t = 0; t < f_tokens; ++t) {
    if (!is.read(reinterpret_cast<char*>(rec.data()),
                 static_cast<std::streamsize>(rec_u16 * sizeof(uint16_t)))) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "truncated " + it->second);
    }
    float* xt = im.moe_x.data() + static_cast<size_t>(t) * f_hidden;
    for (uint32_t c = 0; c < f_hidden; ++c) xt[c] = fp16_to_f32(rec[c]);
    for (uint32_t s = 0; s < f_topk; ++s) {
      const uint32_t e = rec[f_hidden + s];
      if (e >= num_experts) continue;
      auto& v = im.tokens_by_expert[e];
      if (v.empty() || v.back() != static_cast<uint32_t>(t)) v.push_back(static_cast<uint32_t>(t));
    }
  }

  // Pre-gather evenly strided layer tokens (`<= 2048` rows) once per layer so each expert `e`
  // builds its own `T_down(e)` in expert `e`'s private intermediate basis!
  im.moe_pool_tokens = std::min<uint64_t>(f_tokens, kDownPoolMaxTokens);
  if (im.moe_pool_tokens > 0ULL && im.moe_pool_tokens < f_tokens) {
    im.moe_pool_x.resize(static_cast<size_t>(im.moe_pool_tokens) * f_hidden);
    for (uint64_t r = 0; r < im.moe_pool_tokens; ++r) {
      const uint64_t src_t = (r * f_tokens) / im.moe_pool_tokens;
      std::memcpy(im.moe_pool_x.data() + static_cast<size_t>(r) * f_hidden,
                  im.moe_x.data() + static_cast<size_t>(src_t) * f_hidden,
                  static_cast<size_t>(f_hidden) * sizeof(float));
    }
  }

  // Pooled layer prior T_pool: every token of the layer (dense `mlp_in`), else the routed stream.
  std::vector<double> cov;
  uint64_t n_rows = 0;
  auto lr = load_dense_covariance("blk." + std::to_string(layer_idx) + ".mlp_in", hidden_cols, cov,
                                  n_rows);
  if (!lr.ok()) return Result<void>::Err(lr.error(), lr.message());
  if (lr.value() && n_rows > 0ULL) {
    im.t_pool = std::move(cov);
  } else if (f_tokens > 0ULL) {
    double tr = 0.0;
    compute_sample_cov_f64(im.moe_x.data(), f_tokens, hidden_cols, im.t_pool, tr);
  }
  im.moe_hidden = hidden_cols;
  im.moe_experts = num_experts;
  im.moe_layer = layer_idx;
  return Result<void>::Ok();
}

uint64_t LdlqHessianStore::routed_expert_token_count(uint32_t layer_idx,
                                                     uint32_t expert_idx) const noexcept {
  const Impl& im = *impl_;
  if (im.moe_layer != static_cast<int64_t>(layer_idx) || expert_idx >= im.tokens_by_expert.size()) {
    return 0ULL;
  }
  return static_cast<uint64_t>(im.tokens_by_expert[expert_idx].size());
}

Result<LdlqFactor> LdlqHessianStore::build_moe_gate_up_factor(uint32_t layer_idx,
                                                              uint32_t expert_idx,
                                                              uint32_t hidden_cols,
                                                              uint16_t factor_group_size,
                                                              bool hadamard_w4) const {
  const Impl& im = *impl_;
  if (im.moe_layer != static_cast<int64_t>(layer_idx) || im.moe_hidden != hidden_cols ||
      expert_idx >= im.moe_experts) {
    return Result<LdlqFactor>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "build_moe_gate_up_factor: prepare_layer_moe not called");
  }

  // Cap concurrent `K >= 1024` FP64 Cholesky workers to `<= 4` so peak RAM stays `<= 2.0 GiB`
  // even when called from 16+ worker threads simultaneously.
  struct LargeFactorPermit {
    const Impl* im_ptr = nullptr;
    explicit LargeFactorPermit(const Impl* p) : im_ptr(p) {
      if (im_ptr == nullptr) return;
      std::unique_lock<std::mutex> lk(im_ptr->factor_sem_mu);
      im_ptr->factor_sem_cv.wait(
          lk, [&] { return im_ptr->active_large_factors < kMaxConcurrentLargeMoeFactors; });
      ++im_ptr->active_large_factors;
    }
    ~LargeFactorPermit() {
      if (im_ptr == nullptr) return;
      {
        std::lock_guard<std::mutex> lk(im_ptr->factor_sem_mu);
        --im_ptr->active_large_factors;
      }
      im_ptr->factor_sem_cv.notify_one();
    }
  } permit((hidden_cols >= 1024u) ? &im : nullptr);

  const uint64_t n_e = im.tokens_by_expert[expert_idx].size();
  std::vector<double> s_e;
  if (n_e > 0ULL) {
    std::vector<float> xe;
    im.gather_expert_rows(expert_idx, xe);
    double tr = 0.0;
    compute_sample_cov_f64(xe.data(), n_e, hidden_cols, s_e, tr);
  }
  auto reg = regularize_hessian(n_e > 0ULL ? s_e.data() : nullptr, n_e,
                                im.t_pool.empty() ? nullptr : im.t_pool.data(), hidden_cols);
  std::vector<double>().swap(s_e);  // Free KxK FP64 covariance before Cholesky allocation!
  if (!reg.ok()) return Result<LdlqFactor>::Err(reg.error(), reg.message());
  return prepare_ldlq_factor_for_group(reg.value().h.data(), hidden_cols, factor_group_size, 0.0,
                                       true, hadamard_w4);
}

Result<void> LdlqHessianStore::quantize_moe_down_expert(uint32_t layer_idx,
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
                                                        bool enable_qronos) const {
  const Impl& im = *impl_;
  if (im.moe_layer != static_cast<int64_t>(layer_idx) || im.moe_hidden != hidden_cols ||
      expert_idx >= im.moe_experts || inter_cols == 0ULL) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "quantize_moe_down_expert: layer MoE state not prepared");
  }
  if (w_down_f32 == nullptr || w_gate_f32 == nullptr || w_up_f32 == nullptr ||
      w_gate_deq_f32 == nullptr || w_up_deq_f32 == nullptr || hidden_rows == 0ULL) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "quantize_moe_down_expert: null input");
  }
  uint16_t fgs = 0;
  if (!ldlq_target_group_size(dst_dtype, group_size, qopts.w8_fake_quant, fgs)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "quantize_moe_down_expert: unsupported target dtype");
  }
  const uint32_t inter = static_cast<uint32_t>(inter_cols);
  const uint32_t hidden = static_cast<uint32_t>(hidden_cols);

  // Build expert `e`'s OWN pooled target covariance `T_down(e)` by pushing the layer's strided
  // all-token stream through expert `e`'s OWN `(w_gate_deq_f32, w_up_deq_f32)` so shrinkage stays
  // strictly inside expert `e`'s private intermediate neuron basis!
  std::vector<double> t_down_e;
  if (im.moe_pool_tokens > 0ULL) {
    const float* pool_x = im.moe_pool_x.empty() ? im.moe_x.data() : im.moe_pool_x.data();
    std::vector<float> h_pool(static_cast<size_t>(im.moe_pool_tokens) * inter);
    swiglu_rows(pool_x, im.moe_pool_tokens, hidden, w_gate_deq_f32, w_up_deq_f32, inter,
                h_pool.data());
    double tr_pool = 0.0;
    compute_sample_cov_f64(h_pool.data(), im.moe_pool_tokens, inter, t_down_e, tr_pool);
    if (!(tr_pool > 0.0)) t_down_e.clear();
  }

  const uint64_t n_e = im.tokens_by_expert[expert_idx].size();
  std::vector<float> xe, h_f, h_q;
  std::vector<double> s_e;
  if (n_e > 0ULL) {
    im.gather_expert_rows(expert_idx, xe);
    h_f.resize(static_cast<size_t>(n_e) * inter);
    h_q.resize(static_cast<size_t>(n_e) * inter);
    swiglu_rows(xe.data(), n_e, hidden, w_gate_f32, w_up_f32, inter, h_f.data());
    swiglu_rows(xe.data(), n_e, hidden, w_gate_deq_f32, w_up_deq_f32, inter, h_q.data());
    std::vector<float>().swap(xe);
    double tr = 0.0;
    compute_sample_cov_f64(h_q.data(), n_e, inter, s_e, tr);
  }
  auto reg = regularize_hessian(n_e > 0ULL ? s_e.data() : nullptr, n_e,
                                t_down_e.empty() ? nullptr : t_down_e.data(), inter);
  std::vector<double>().swap(s_e);
  std::vector<double>().swap(t_down_e);
  if (!reg.ok()) return Result<void>::Err(reg.error(), reg.message());

  std::vector<float> w_star(w_down_f32, w_down_f32 + static_cast<size_t>(hidden_rows) * inter);
  if (enable_qronos && n_e >= 8ULL) {
    auto qr = compute_qronos_target(w_down_f32, hidden_rows, inter, h_f.data(), h_q.data(), n_e,
                                    reg.value().h.data());
    if (!qr.ok()) return Result<void>::Err(qr.error(), qr.message());
    if (qr.value().applied) w_star = std::move(qr.value().w_star);
  }
  std::vector<float>().swap(h_f);
  std::vector<float>().swap(h_q);

  const bool do_had = (dst_dtype == ArcjetDType::W4_XE && qopts.hadamard_w4);
  auto fac = prepare_ldlq_factor_for_group(reg.value().h.data(), inter, fgs, 0.0, true, do_had);
  if (!fac.ok()) return Result<void>::Err(fac.error(), fac.message());
  QuantizeOptions qo = qopts;
  qo.ldlq_factor = &fac.value();
  return quantize_f32_to_xe(dst_dtype, group_size, hidden_rows, inter_cols, w_star.data(), dst, qo);
}

Result<void> write_single_ajhs_file(const std::string& path,
                                    const std::string& tensor_key,
                                    uint32_t cols,
                                    uint64_t row_count,
                                    const double* mean_or_sum_cov_kk,
                                    bool input_is_mean) {
  if (path.empty() || tensor_key.empty() || tensor_key.size() > 4096u || cols == 0u ||
      row_count == 0ULL || mean_or_sum_cov_kk == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "write_single_ajhs_file: bad arguments");
  }
  const double mul = input_is_mean ? static_cast<double>(row_count) : 1.0;
  std::vector<double> up;
  up.reserve(static_cast<size_t>(store_upper_count(cols)));
  for (uint32_t i = 0; i < cols; ++i) {
    for (uint32_t j = i; j < cols; ++j) {
      up.push_back(mul * 0.5 *
                   (mean_or_sum_cov_kk[static_cast<size_t>(i) * cols + j] +
                    mean_or_sum_cov_kk[static_cast<size_t>(j) * cols + i]));
    }
  }
  const std::string tmp = path + ".tmp";
  auto cleanup_tmp = [&]() noexcept {
    std::error_code rm_ec;
    std::filesystem::remove(tmp, rm_ec);
  };
  {
    std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
    if (!os) return Result<void>::Err(ErrorCode::IO_ERROR, "cannot create " + tmp);
    uint8_t hdr[16]{};
    std::memcpy(hdr, kStoreAjhsMagic, 8);
    store_wr_le32(hdr + 8, 1u);
    os.write(reinterpret_cast<const char*>(hdr), 16);
    uint8_t b4[4];
    store_wr_le32(b4, static_cast<uint32_t>(tensor_key.size()));
    os.write(reinterpret_cast<const char*>(b4), 4);
    os.write(tensor_key.data(), static_cast<std::streamsize>(tensor_key.size()));
    uint8_t eh[16];
    store_wr_le32(eh + 0, cols);
    store_wr_le32(eh + 4, kAjhsFlagPackedUpper);
    store_wr_le64(eh + 8, row_count);
    os.write(reinterpret_cast<const char*>(eh), 16);
    os.write(reinterpret_cast<const char*>(up.data()),
             static_cast<std::streamsize>(up.size() * sizeof(double)));
    if (!os.flush()) {
      os.close();
      cleanup_tmp();
      return Result<void>::Err(ErrorCode::IO_ERROR, "write failed on " + tmp);
    }
  }
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    cleanup_tmp();
    return Result<void>::Err(ErrorCode::IO_ERROR, "rename failed: " + ec.message());
  }
  return Result<void>::Ok();
}

}  // namespace arcjet::pack
