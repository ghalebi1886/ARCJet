#include "arcjet/parity.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <utility>
#include <variant>

namespace arcjet::parity {

namespace {

struct NeumaierSum {
  double sum = 0.0;
  double c = 0.0;

  void add(double x) noexcept {
    const double t = sum + x;
    if (std::fabs(sum) >= std::fabs(x)) {
      c += (sum - t) + x;
    } else {
      c += (x - t) + sum;
    }
    sum = t;
  }

  double result() const noexcept { return sum + c; }
};

struct ShiftedLseStats {
  double max_logit = -std::numeric_limits<double>::infinity();
  double second_logit = -std::numeric_limits<double>::infinity();
  double ln_z_shifted = 0.0;
  uint32_t top1_id = 0;
  bool has_non_finite = false;

  double log_prob(float logit) const noexcept {
    return (static_cast<double>(logit) - max_logit) - ln_z_shifted;
  }

  double log_tail_from(double max_tail, double z_tail) const noexcept {
    return (max_tail - max_logit) + (std::log(z_tail) - ln_z_shifted);
  }
};

ShiftedLseStats compute_shifted_lse_f32(const float* logits, size_t n) noexcept {
  ShiftedLseStats st{};
  for (size_t i = 0; i < n; ++i) {
    const float fv = logits[i];
    if (!std::isfinite(fv)) {
      st.has_non_finite = true;
      return st;
    }
    const double dv = static_cast<double>(fv);
    if (dv > st.max_logit) {
      st.second_logit = st.max_logit;
      st.max_logit = dv;
      st.top1_id = static_cast<uint32_t>(i);
    } else if (dv > st.second_logit) {
      st.second_logit = dv;
    }
  }

  NeumaierSum z;
  for (size_t i = 0; i < n; ++i) {
    z.add(std::exp(static_cast<double>(logits[i]) - st.max_logit));
  }
  st.ln_z_shifted = std::log(z.result());
  return st;
}

double quantile_sorted(const std::vector<double>& sorted, double q) noexcept {
  if (sorted.empty()) return 0.0;
  if (sorted.size() == 1) return sorted[0];
  const double clamped = std::clamp(q, 0.0, 1.0);
  const double pos = clamped * static_cast<double>(sorted.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = static_cast<size_t>(std::ceil(pos));
  const double frac = pos - static_cast<double>(lo);
  return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

std::vector<size_t> top_k_indices(const float* data, size_t n, size_t k) {
  k = std::min(k, n);
  std::vector<size_t> top;
  top.reserve(k);
  for (size_t i = 0; i < n; ++i) {
    if (top.size() < k) {
      top.push_back(i);
      std::sort(top.begin(), top.end(),
                [data](size_t a, size_t b) { return data[a] > data[b]; });
    } else if (data[i] > data[top.back()]) {
      top.back() = i;
      std::sort(top.begin(), top.end(),
                [data](size_t a, size_t b) { return data[a] > data[b]; });
    }
  }
  return top;
}

}  // namespace

Result<TensorMetrics> compute_tensor_metrics(const float* ref, const float* cand, size_t n) {
  if (n == 0) {
    return Result<TensorMetrics>::Err(ErrorCode::INVALID_ARGUMENT,
                                      "tensor must have at least 1 element");
  }
  if (ref == nullptr || cand == nullptr) {
    return Result<TensorMetrics>::Err(ErrorCode::INVALID_ARGUMENT,
                                      "null tensor data pointer");
  }

  TensorMetrics m;
  m.num_elements = n;

  double dot = 0.0;
  double norm_ref_sq = 0.0;
  double norm_cand_sq = 0.0;
  double diff_sq_sum = 0.0;
  double max_abs = 0.0;

  for (size_t i = 0; i < n; ++i) {
    const float rf = ref[i];
    const float cf = cand[i];

    if (std::isnan(rf)) ++m.ref_nan_count;
    if (std::isinf(rf)) ++m.ref_inf_count;
    if (std::isnan(cf)) ++m.cand_nan_count;
    if (std::isinf(cf)) ++m.cand_inf_count;

    const double r = static_cast<double>(rf);
    const double c = static_cast<double>(cf);
    const double d = r - c;
    const double abs_d = std::fabs(d);

    dot += r * c;
    norm_ref_sq += r * r;
    norm_cand_sq += c * c;
    diff_sq_sum += d * d;
    if (abs_d > max_abs) {
      max_abs = abs_d;
    }
  }

  m.max_abs_err = max_abs;
  m.rmse = std::sqrt(diff_sq_sum / static_cast<double>(n));

  if (m.has_nan_or_inf()) {
    m.cosine_similarity = 0.0;
    m.l2_rel_err = std::numeric_limits<double>::infinity();
    m.top1_agree = false;
    m.top5_overlap = 0.0;
    return Result<TensorMetrics>::Ok(m);
  }

  m.zero_norm_ref = (norm_ref_sq == 0.0);
  m.zero_norm_cand = (norm_cand_sq == 0.0);

  if (m.has_zero_norm()) {
    m.cosine_similarity = 0.0;
  } else {
    const double denom = std::sqrt(norm_ref_sq) * std::sqrt(norm_cand_sq);
    m.cosine_similarity = (denom > 0.0) ? (dot / denom) : 0.0;
  }

  if (norm_ref_sq > 0.0) {
    m.l2_rel_err = std::sqrt(diff_sq_sum) / std::sqrt(norm_ref_sq);
  } else {
    m.l2_rel_err = (diff_sq_sum == 0.0) ? 0.0 : std::numeric_limits<double>::infinity();
  }

  const auto ref_top5 = top_k_indices(ref, n, 5);
  const auto cand_top5 = top_k_indices(cand, n, 5);
  m.top1_agree = (!ref_top5.empty() && !cand_top5.empty() && ref_top5[0] == cand_top5[0]);

  size_t overlap = 0;
  for (size_t idx : ref_top5) {
    if (std::find(cand_top5.begin(), cand_top5.end(), idx) != cand_top5.end()) {
      ++overlap;
    }
  }
  m.top5_overlap = static_cast<double>(overlap) / static_cast<double>(ref_top5.size());

  return Result<TensorMetrics>::Ok(m);
}

TokenSeqComparison compare_token_sequences(const std::vector<int32_t>& ref_tokens,
                                           const std::vector<int32_t>& cand_tokens,
                                           double min_top1_rate) {
  TokenSeqComparison res;
  res.ref_count = ref_tokens.size();
  res.cand_count = cand_tokens.size();
  res.compared_count = std::min(res.ref_count, res.cand_count);

  if (res.ref_count == 0 && res.cand_count == 0) {
    res.match_rate = 1.0;
    res.passed = true;
    return res;
  }

  for (size_t i = 0; i < res.compared_count; ++i) {
    if (ref_tokens[i] == cand_tokens[i]) {
      ++res.exact_matches;
    } else if (res.first_divergence_index < 0) {
      res.first_divergence_index = static_cast<int64_t>(i);
      res.ref_token_at_divergence = ref_tokens[i];
      res.cand_token_at_divergence = cand_tokens[i];
    }
  }

  if (res.first_divergence_index < 0 && res.ref_count != res.cand_count) {
    res.first_divergence_index = static_cast<int64_t>(res.compared_count);
    res.ref_token_at_divergence =
        (res.compared_count < res.ref_count) ? ref_tokens[res.compared_count] : -1;
    res.cand_token_at_divergence =
        (res.compared_count < res.cand_count) ? cand_tokens[res.compared_count] : -1;
  }

  const size_t denom = std::max(res.ref_count, res.cand_count);
  res.match_rate = static_cast<double>(res.exact_matches) / static_cast<double>(denom);
  res.passed = (res.match_rate >= min_top1_rate);
  if (!res.passed) {
    std::ostringstream oss;
    oss << "top-1 match rate " << (res.match_rate * 100.0) << "% < "
        << (min_top1_rate * 100.0) << "% (first divergence at token "
        << res.first_divergence_index << ")";
    res.fail_reason = oss.str();
  }
  return res;
}

ParityReport evaluate_parity(const ParityDump& ref,
                             const ParityDump& cand,
                             const ParityThresholds& thresholds) {
  ParityReport report;
  report.thresholds = thresholds;

  std::map<std::pair<int32_t, std::string>, const ParityTensor*> cand_map;
  for (const auto& t : cand.tensors) {
    cand_map[{t.step, t.name}] = &t;
  }

  bool all_tensors_passed = true;
  bool any_tensor_compared = false;
  double min_cos = 1.0;
  double max_abs = 0.0;
  uint64_t total_nan_inf = 0;

  for (const auto& rt : ref.tensors) {
    any_tensor_compared = true;
    TensorComparison tc;
    tc.step = rt.step;
    tc.name = rt.name;
    tc.shape = rt.shape;

    auto it = cand_map.find({rt.step, rt.name});
    if (it == cand_map.end()) {
      tc.passed = false;
      tc.fail_reason = "missing in candidate dump";
      all_tensors_passed = false;
      report.tensors.push_back(std::move(tc));
      continue;
    }

    const ParityTensor& ct = *it->second;
    if (rt.shape != ct.shape) {
      tc.metrics.size_mismatch = true;
      tc.metrics.num_elements = rt.data.size();
      tc.passed = false;
      std::ostringstream oss;
      oss << "shape mismatch: ref=[" << rt.shape[0] << "," << rt.shape[1] << "," << rt.shape[2]
          << "," << rt.shape[3] << "] cand=[" << ct.shape[0] << "," << ct.shape[1] << ","
          << ct.shape[2] << "," << ct.shape[3] << "]";
      tc.fail_reason = oss.str();
      all_tensors_passed = false;
      report.tensors.push_back(std::move(tc));
      continue;
    }
    if (rt.data.size() != ct.data.size()) {
      tc.metrics.size_mismatch = true;
      tc.metrics.num_elements = rt.data.size();
      tc.passed = false;
      std::ostringstream oss;
      oss << "size mismatch: ref=" << rt.data.size() << " cand=" << ct.data.size();
      tc.fail_reason = oss.str();
      all_tensors_passed = false;
      report.tensors.push_back(std::move(tc));
      continue;
    }

    auto mres = compute_tensor_metrics(rt.data.data(), ct.data.data(), rt.data.size());
    if (!mres.ok()) {
      tc.passed = false;
      tc.fail_reason = mres.message();
      all_tensors_passed = false;
      report.tensors.push_back(std::move(tc));
      continue;
    }

    tc.metrics = mres.value();
    total_nan_inf += tc.metrics.ref_nan_count + tc.metrics.ref_inf_count +
                     tc.metrics.cand_nan_count + tc.metrics.cand_inf_count;

    if (tc.metrics.cosine_similarity < min_cos) {
      min_cos = tc.metrics.cosine_similarity;
    }
    if (tc.metrics.max_abs_err > max_abs) {
      max_abs = tc.metrics.max_abs_err;
    }

    if (tc.metrics.has_nan_or_inf()) {
      tc.passed = false;
      tc.fail_reason = "NaN or Inf detected";
    } else if (thresholds.reject_zero_norm && tc.metrics.has_zero_norm()) {
      tc.passed = false;
      tc.fail_reason = "zero-norm tensor rejected";
    } else if (tc.metrics.cosine_similarity < thresholds.min_cosine) {
      tc.passed = false;
      std::ostringstream oss;
      oss << "cosine " << tc.metrics.cosine_similarity << " < " << thresholds.min_cosine;
      tc.fail_reason = oss.str();
    } else {
      tc.passed = true;
    }

    if (!tc.passed) {
      all_tensors_passed = false;
    }
    report.tensors.push_back(std::move(tc));
  }

  report.min_observed_cosine = any_tensor_compared ? min_cos : 0.0;
  report.max_observed_abs_err = max_abs;
  report.total_nan_inf = total_nan_inf;

  if (!ref.generated_tokens.empty() || !cand.generated_tokens.empty()) {
    report.has_tokens = true;
    report.tokens = compare_token_sequences(ref.generated_tokens, cand.generated_tokens,
                                            thresholds.min_top1_rate);
  }

  const bool tokens_ok = !report.has_tokens || report.tokens.passed;
  const bool non_empty = any_tensor_compared || report.has_tokens;

  report.passed = non_empty && all_tensors_passed && (total_nan_inf == 0) && tokens_ok;
  if (!non_empty) {
    report.summary_reason = "no tensors or generated tokens found to compare";
  } else if (!all_tensors_passed) {
    report.summary_reason = "one or more tensors failed parity gate";
  } else if (total_nan_inf > 0) {
    report.summary_reason = "NaN or Inf detected";
  } else if (!tokens_ok) {
    report.summary_reason = report.tokens.fail_reason;
  } else {
    report.summary_reason = "all parity gates passed";
  }

  return report;
}

ScoreAccumulator::ScoreAccumulator(double confident_margin) noexcept
    : confident_margin_(confident_margin) {}

void ScoreAccumulator::add_token(const TokenScoreMetrics& m) {
  if (!std::isfinite(m.kld_nats) || !std::isfinite(m.cand_nll) || !std::isfinite(m.ref_nll)) {
    ++nan_inf_count_;
    return;
  }
  klds_nats_.push_back(m.kld_nats);

  // Neumaier compensated accumulation for NLL sums
  {
    const double t = nll_sum_ + m.cand_nll;
    nll_comp_ += (std::fabs(nll_sum_) >= std::fabs(m.cand_nll))
                     ? ((nll_sum_ - t) + m.cand_nll)
                     : ((m.cand_nll - t) + nll_sum_);
    nll_sum_ = t;
  }
  {
    const double t = ref_nll_sum_ + m.ref_nll;
    ref_nll_comp_ += (std::fabs(ref_nll_sum_) >= std::fabs(m.ref_nll))
                         ? ((ref_nll_sum_ - t) + m.ref_nll)
                         : ((m.ref_nll - t) + ref_nll_sum_);
    ref_nll_sum_ = t;
  }

  if (m.top1_agree) {
    ++top1_agree_count_;
  }
  const bool conf = (m.ref_top1_top2_margin >= confident_margin_);
  if (conf) {
    ++confident_count_;
    if (m.top1_agree) {
      ++confident_agree_count_;
    }
  } else {
    ++near_tie_count_;
    if (!m.top1_agree) {
      ++near_tie_disagree_count_;
    }
  }
}

ScoreSummary ScoreAccumulator::finalize() const {
  ScoreSummary s{};
  s.confident_margin_threshold = confident_margin_;
  s.num_sequences = num_sequences_;
  s.num_tokens = klds_nats_.size();
  s.nan_inf_count = nan_inf_count_;
  s.top1_agree_count = top1_agree_count_;
  s.confident_count = confident_count_;
  s.confident_agree_count = confident_agree_count_;
  s.near_tie_count = near_tie_count_;
  s.near_tie_disagree_count = near_tie_disagree_count_;

  if (s.num_tokens == 0) {
    return s;
  }

  const double inv_n = 1.0 / static_cast<double>(s.num_tokens);
  const double inv_ln2 = 1.0 / std::log(2.0);

  NeumaierSum kld_sum;
  for (double v : klds_nats_) {
    kld_sum.add(v);
  }
  std::vector<double> sorted_kld = klds_nats_;
  std::sort(sorted_kld.begin(), sorted_kld.end());

  s.mean_kld_nats = kld_sum.result() * inv_n;
  s.median_kld_nats = quantile_sorted(sorted_kld, 0.50);
  s.p95_kld_nats = quantile_sorted(sorted_kld, 0.95);
  s.p99_kld_nats = quantile_sorted(sorted_kld, 0.99);
  s.max_kld_nats = sorted_kld.back();

  s.mean_kld_bits = s.mean_kld_nats * inv_ln2;
  s.p95_kld_bits = s.p95_kld_nats * inv_ln2;
  s.p99_kld_bits = s.p99_kld_nats * inv_ln2;
  s.max_kld_bits = s.max_kld_nats * inv_ln2;

  s.mean_nll = (nll_sum_ + nll_comp_) * inv_n;
  s.ppl = std::exp(s.mean_nll);
  s.ref_mean_nll = (ref_nll_sum_ + ref_nll_comp_) * inv_n;
  s.ref_ppl = std::exp(s.ref_mean_nll);
  if (std::isfinite(s.ppl) && std::isfinite(s.ref_ppl)) {
    s.delta_ppl = s.ppl - s.ref_ppl;
  } else if (s.mean_nll == s.ref_mean_nll) {
    s.delta_ppl = 0.0;
  } else {
    s.delta_ppl = (s.mean_nll > s.ref_mean_nll)
                      ? std::numeric_limits<double>::infinity()
                      : -std::numeric_limits<double>::infinity();
  }

  s.top1_agreement = static_cast<double>(s.top1_agree_count) * inv_n;
  s.top1_agree_pct = 100.0 * s.top1_agreement;

  s.confident_top1_agreement =
      (s.confident_count > 0)
          ? (static_cast<double>(s.confident_agree_count) /
             static_cast<double>(s.confident_count))
          : 1.0;
  s.confident_top1_agree_pct = 100.0 * s.confident_top1_agreement;

  s.near_tie_disagreement =
      (s.near_tie_count > 0)
          ? (static_cast<double>(s.near_tie_disagree_count) /
             static_cast<double>(s.near_tie_count))
          : 0.0;
  s.near_tie_disagreement_pct = 100.0 * s.near_tie_disagreement;
  s.near_tie_disagree_of_total = static_cast<double>(s.near_tie_disagree_count) * inv_n;

  return s;
}

Result<ScoreRefPosition> build_ref_position_from_logits(const float* ref_logits,
                                                        size_t vocab_size,
                                                        uint32_t target_token,
                                                        uint32_t top_k) {
  if (ref_logits == nullptr || vocab_size == 0 || vocab_size > (1u << 24)) {
    return Result<ScoreRefPosition>::Err(ErrorCode::INVALID_ARGUMENT,
                                         "reference logits must be non-null and 1 <= vocab <= 16M");
  }
  if (static_cast<size_t>(target_token) >= vocab_size) {
    return Result<ScoreRefPosition>::Err(ErrorCode::INVALID_ARGUMENT,
                                         "target_token out of vocabulary range");
  }

  const ShiftedLseStats lse = compute_shifted_lse_f32(ref_logits, vocab_size);
  if (lse.has_non_finite) {
    return Result<ScoreRefPosition>::Err(ErrorCode::INVALID_ARGUMENT,
                                         "non-finite NaN/Inf in reference logits");
  }

  ScoreRefPosition pos;
  pos.target_token = target_token;
  pos.ref_top1_token = lse.top1_id;
  pos.target_logprob = lse.log_prob(ref_logits[target_token]);
  pos.top1_top2_margin =
      (vocab_size >= 2) ? (lse.max_logit - lse.second_logit)
                        : std::numeric_limits<double>::infinity();

  if (top_k == 0 || static_cast<size_t>(top_k) >= vocab_size) {
    pos.encoding = ScoreRefEncoding::DenseLogits;
    pos.log_tail_prob = -std::numeric_limits<double>::infinity();
    pos.dense_logits.assign(ref_logits, ref_logits + vocab_size);
    return Result<ScoreRefPosition>::Ok(std::move(pos));
  }

  pos.encoding = ScoreRefEncoding::SparseTopKLogProbs;

  struct HeapItem {
    float logit;
    uint32_t id;
  };
  // Min-heap comparator: worst candidate (smallest logit, or highest ID on tie) sits at heap[0].
  auto worse_first = [](const HeapItem& a, const HeapItem& b) noexcept {
    return (a.logit > b.logit) || (a.logit == b.logit && a.id < b.id);
  };

  std::vector<HeapItem> heap;
  heap.reserve(top_k);
  for (size_t i = 0; i < vocab_size; ++i) {
    const HeapItem cur{ref_logits[i], static_cast<uint32_t>(i)};
    if (heap.size() < static_cast<size_t>(top_k)) {
      heap.push_back(cur);
      if (heap.size() == static_cast<size_t>(top_k)) {
        std::make_heap(heap.begin(), heap.end(), worse_first);
      }
    } else if (worse_first(cur, heap.front())) {
      std::pop_heap(heap.begin(), heap.end(), worse_first);
      heap.back() = cur;
      std::push_heap(heap.begin(), heap.end(), worse_first);
    }
  }
  std::sort(heap.begin(), heap.end(), worse_first);

  std::vector<uint8_t> in_topk(vocab_size, 0u);
  pos.top_k.reserve(heap.size());
  for (const auto& item : heap) {
    in_topk[item.id] = 1u;
    pos.top_k.push_back(ScoreTopKEntry{item.id, lse.log_prob(item.logit)});
  }

  double max_tail = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < vocab_size; ++i) {
    if (!in_topk[i]) {
      const double dv = static_cast<double>(ref_logits[i]);
      if (dv > max_tail) max_tail = dv;
    }
  }
  NeumaierSum z_tail;
  for (size_t i = 0; i < vocab_size; ++i) {
    if (!in_topk[i]) {
      z_tail.add(std::exp(static_cast<double>(ref_logits[i]) - max_tail));
    }
  }
  pos.log_tail_prob = lse.log_tail_from(max_tail, z_tail.result());
  return Result<ScoreRefPosition>::Ok(std::move(pos));
}

namespace {

Result<ScoreRefPosition> build_ref_position_from_sparse_impl(
    const std::vector<std::pair<uint32_t, double>>& pairs,
    size_t vocab_size,
    uint32_t target_token,
    bool values_are_logits,
    double explicit_tail_prob,
    double full_log_z,
    bool has_explicit_log_tail,
    double explicit_log_tail) {
  if (pairs.empty() || vocab_size == 0 || vocab_size > (1u << 24) || pairs.size() > vocab_size) {
    return Result<ScoreRefPosition>::Err(ErrorCode::INVALID_ARGUMENT,
                                         "invalid sparse top-K count or vocab_size");
  }
  if (static_cast<size_t>(target_token) >= vocab_size) {
    return Result<ScoreRefPosition>::Err(ErrorCode::INVALID_ARGUMENT,
                                         "target_token out of vocabulary range");
  }

  std::vector<ScoreTopKEntry> entries;
  entries.reserve(pairs.size());
  for (const auto& kv : pairs) {
    if (static_cast<size_t>(kv.first) >= vocab_size || !std::isfinite(kv.second)) {
      return Result<ScoreRefPosition>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "invalid token_id or non-finite value in sparse pairs");
    }
    entries.push_back(ScoreTopKEntry{kv.first, kv.second});
  }

  std::sort(entries.begin(), entries.end(),
            [](const ScoreTopKEntry& a, const ScoreTopKEntry& b) noexcept {
              return (a.logprob > b.logprob) ||
                     (a.logprob == b.logprob && a.token_id < b.token_id);
            });

  {
    std::vector<uint32_t> ids;
    ids.reserve(entries.size());
    for (const auto& e : entries) ids.push_back(e.token_id);
    std::sort(ids.begin(), ids.end());
    if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
      return Result<ScoreRefPosition>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "duplicate token_id in sparse reference pairs");
    }
  }

  if (values_are_logits) {
    if (std::isfinite(full_log_z)) {
      for (auto& e : entries) {
        e.logprob -= full_log_z;
      }
    } else {
      const double max_v = entries.front().logprob;
      NeumaierSum zk;
      for (const auto& e : entries) zk.add(std::exp(e.logprob - max_v));
      const double ln_zk = std::log(zk.result());
      double log_scale = 0.0;
      if (has_explicit_log_tail) {
        const double tp = std::exp(explicit_log_tail);
        if (tp > 0.0 && tp < 1.0) log_scale = std::log(1.0 - tp);
      } else if (explicit_tail_prob > 0.0 && explicit_tail_prob < 1.0) {
        log_scale = std::log(1.0 - explicit_tail_prob);
      }
      for (auto& e : entries) {
        e.logprob = ((e.logprob - max_v) - ln_zk) + log_scale;
      }
    }
  } else {
    for (auto& e : entries) {
      if (e.logprob > 1e-5) {
        return Result<ScoreRefPosition>::Err(ErrorCode::INVALID_ARGUMENT,
                                             "sparse logprob > 0 (did you pass raw logits?)");
      }
      if (e.logprob > 0.0) e.logprob = 0.0;
    }
  }

  NeumaierSum top_mass_acc;
  for (const auto& e : entries) {
    top_mass_acc.add(std::exp(e.logprob));
  }
  const double top_mass = top_mass_acc.result();
  if (top_mass > 1.0 + 1e-3) {
    return Result<ScoreRefPosition>::Err(ErrorCode::INVALID_ARGUMENT,
                                         "sparse top-K probability mass exceeds 1.0");
  }

  ScoreRefPosition pos;
  pos.encoding = ScoreRefEncoding::SparseTopKLogProbs;
  pos.target_token = target_token;
  pos.ref_top1_token = entries.front().token_id;

  if (entries.size() == vocab_size) {
    pos.log_tail_prob = -std::numeric_limits<double>::infinity();
  } else if (has_explicit_log_tail) {
    if (std::isnan(explicit_log_tail) || explicit_log_tail > 1e-5) {
      return Result<ScoreRefPosition>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "invalid explicit_log_tail");
    }
    const double clamped_lt = std::min(0.0, explicit_log_tail);
    if (top_mass + std::exp(clamped_lt) > 1.0 + 1e-3) {
      return Result<ScoreRefPosition>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "sparse top-K + tail probability mass exceeds 1.0");
    }
    pos.log_tail_prob = clamped_lt;
  } else if (explicit_tail_prob >= 0.0) {
    if (!std::isfinite(explicit_tail_prob) || explicit_tail_prob > 1.0 + 1e-5 ||
        top_mass + explicit_tail_prob > 1.0 + 1e-3) {
      return Result<ScoreRefPosition>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "invalid explicit_tail_prob or sum > 1.0");
    }
    const double clamped_tail = std::min(1.0, explicit_tail_prob);
    pos.log_tail_prob = (clamped_tail > 0.0)
                            ? std::log(clamped_tail)
                            : -std::numeric_limits<double>::infinity();
  } else {
    const double rem = 1.0 - top_mass;
    pos.log_tail_prob =
        (rem > 0.0) ? std::log(rem) : -std::numeric_limits<double>::infinity();
  }

  if (entries.size() >= 2) {
    pos.top1_top2_margin = std::max(0.0, entries[0].logprob - entries[1].logprob);
  } else if (std::isfinite(pos.log_tail_prob) && vocab_size > 1) {
    const double avg_tail_lp =
        pos.log_tail_prob - std::log(static_cast<double>(vocab_size - 1));
    pos.top1_top2_margin = std::max(0.0, entries[0].logprob - avg_tail_lp);
  } else {
    pos.top1_top2_margin = std::numeric_limits<double>::infinity();
  }

  bool found_target = false;
  for (const auto& e : entries) {
    if (e.token_id == target_token) {
      pos.target_logprob = e.logprob;
      found_target = true;
      break;
    }
  }
  if (!found_target) {
    if (std::isfinite(pos.log_tail_prob) && vocab_size > entries.size()) {
      pos.target_logprob =
          pos.log_tail_prob - std::log(static_cast<double>(vocab_size - entries.size()));
    } else {
      pos.target_logprob = -745.0;
    }
  }

  pos.top_k = std::move(entries);
  return Result<ScoreRefPosition>::Ok(std::move(pos));
}

}  // namespace

Result<ScoreRefPosition> build_ref_position_from_sparse(
    const std::vector<std::pair<uint32_t, double>>& pairs,
    size_t vocab_size,
    uint32_t target_token,
    bool values_are_logits,
    double explicit_tail_prob,
    double full_log_z) {
  return build_ref_position_from_sparse_impl(pairs, vocab_size, target_token, values_are_logits,
                                             explicit_tail_prob, full_log_z, false,
                                             -std::numeric_limits<double>::infinity());
}

Result<TokenScoreMetrics> score_token_distribution(const ScoreRefPosition& ref_pos,
                                                   const float* cand_logits,
                                                   size_t vocab_size,
                                                   double confident_margin) {
  if (cand_logits == nullptr || vocab_size == 0 || vocab_size > (1u << 24)) {
    return Result<TokenScoreMetrics>::Err(ErrorCode::INVALID_ARGUMENT,
                                          "candidate logits must be non-null and 1 <= vocab <= 16M");
  }
  if (static_cast<size_t>(ref_pos.target_token) >= vocab_size) {
    return Result<TokenScoreMetrics>::Err(ErrorCode::INVALID_ARGUMENT,
                                          "ref_pos.target_token exceeds vocab_size");
  }

  const ShiftedLseStats q_lse = compute_shifted_lse_f32(cand_logits, vocab_size);
  if (q_lse.has_non_finite) {
    return Result<TokenScoreMetrics>::Err(ErrorCode::INVALID_ARGUMENT,
                                          "non-finite NaN/Inf in candidate logits");
  }

  TokenScoreMetrics out{};
  out.target_token = ref_pos.target_token;
  out.cand_top1_token = q_lse.top1_id;
  out.cand_nll = -q_lse.log_prob(cand_logits[ref_pos.target_token]);

  if (ref_pos.encoding == ScoreRefEncoding::DenseLogits) {
    if (ref_pos.dense_logits.size() != vocab_size) {
      return Result<TokenScoreMetrics>::Err(ErrorCode::INVALID_ARGUMENT,
                                            "dense reference logit size mismatch vs vocab_size");
    }
    const ShiftedLseStats p_lse =
        compute_shifted_lse_f32(ref_pos.dense_logits.data(), vocab_size);
    if (p_lse.has_non_finite) {
      return Result<TokenScoreMetrics>::Err(ErrorCode::INVALID_ARGUMENT,
                                            "non-finite NaN/Inf in dense reference logits");
    }

    out.ref_top1_token = p_lse.top1_id;
    out.ref_top1_top2_margin =
        (vocab_size >= 2) ? (p_lse.max_logit - p_lse.second_logit)
                          : std::numeric_limits<double>::infinity();
    out.ref_nll = -p_lse.log_prob(ref_pos.dense_logits[ref_pos.target_token]);

    NeumaierSum kl;
    for (size_t v = 0; v < vocab_size; ++v) {
      const double log_p = p_lse.log_prob(ref_pos.dense_logits[v]);
      const double p = std::exp(log_p);
      if (p > 0.0) {
        const double log_q = q_lse.log_prob(cand_logits[v]);
        kl.add(p * (log_p - log_q));
      }
    }
    out.kld_nats = kl.result();
  } else {
    if (ref_pos.top_k.empty() || ref_pos.top_k.size() > vocab_size) {
      return Result<TokenScoreMetrics>::Err(ErrorCode::INVALID_ARGUMENT,
                                            "invalid sparse top-K size in ScoreRefPosition");
    }
    if (static_cast<size_t>(ref_pos.ref_top1_token) >= vocab_size ||
        !std::isfinite(ref_pos.target_logprob)) {
      return Result<TokenScoreMetrics>::Err(ErrorCode::INVALID_ARGUMENT,
                                            "invalid metadata in sparse ScoreRefPosition");
    }

    out.ref_top1_token = ref_pos.ref_top1_token;
    out.ref_top1_top2_margin = ref_pos.top1_top2_margin;
    out.ref_nll = -ref_pos.target_logprob;

    std::vector<uint8_t> in_topk(vocab_size, 0u);
    NeumaierSum kl;
    for (const auto& entry : ref_pos.top_k) {
      if (static_cast<size_t>(entry.token_id) >= vocab_size || !std::isfinite(entry.logprob)) {
        return Result<TokenScoreMetrics>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "corrupt entry in sparse ScoreRefPosition");
      }
      if (in_topk[entry.token_id] != 0u) {
        return Result<TokenScoreMetrics>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "duplicate token_id in sparse ScoreRefPosition");
      }
      in_topk[entry.token_id] = 1u;
      const double p = std::exp(entry.logprob);
      if (p > 0.0) {
        const double log_q = q_lse.log_prob(cand_logits[entry.token_id]);
        kl.add(p * (entry.logprob - log_q));
      }
    }

    if (ref_pos.top_k.size() < vocab_size && std::isfinite(ref_pos.log_tail_prob)) {
      double max_q_tail = -std::numeric_limits<double>::infinity();
      for (size_t v = 0; v < vocab_size; ++v) {
        if (!in_topk[v]) {
          const double dv = static_cast<double>(cand_logits[v]);
          if (dv > max_q_tail) max_q_tail = dv;
        }
      }
      NeumaierSum z_q_tail;
      for (size_t v = 0; v < vocab_size; ++v) {
        if (!in_topk[v]) {
          z_q_tail.add(std::exp(static_cast<double>(cand_logits[v]) - max_q_tail));
        }
      }
      const double log_q_tail = q_lse.log_tail_from(max_q_tail, z_q_tail.result());
      const double p_tail = std::exp(ref_pos.log_tail_prob);
      if (p_tail > 0.0) {
        kl.add(p_tail * (ref_pos.log_tail_prob - log_q_tail));
      }
    }
    out.kld_nats = kl.result();
  }

  if (out.kld_nats < 0.0 && out.kld_nats > -1e-11) {
    out.kld_nats = 0.0;
  }
  out.kld_bits = out.kld_nats / std::log(2.0);
  out.top1_agree = (out.ref_top1_token == out.cand_top1_token);
  out.is_confident = (out.ref_top1_top2_margin >= confident_margin);
  out.near_tie_disagree = (!out.is_confident && !out.top1_agree);
  out.confident_disagree = (out.is_confident && !out.top1_agree);
  return Result<TokenScoreMetrics>::Ok(out);
}

Result<void> write_ajref(const std::string& path, const ScoreReferenceSet& ref) {
  if (ref.vocab_size == 0 || ref.vocab_size > (1u << 24)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid vocab_size in ScoreReferenceSet");
  }
  if (ref.sequences.empty() ||
      ref.sequences.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "ScoreReferenceSet must have >= 1 sequence for .ajref");
  }

  std::vector<uint8_t> buf;
  auto append_pod = [&buf](const auto& v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + sizeof(v));
  };
  auto append_bytes = [&buf](const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    buf.insert(buf.end(), p, p + len);
  };
  auto append_fixed_str = [&](const std::string& s) {
    char tmp[64] = {};
    const size_t n = std::min<size_t>(s.size(), sizeof(tmp) - 1);
    std::memcpy(tmp, s.data(), n);
    append_bytes(tmp, sizeof(tmp));
  };

  append_bytes(kAjrefMagic, sizeof(kAjrefMagic));
  append_pod(kAjrefVersion);
  append_pod(ref.vocab_size);
  append_pod(ref.top_k_hint);
  const auto num_seq = static_cast<uint32_t>(ref.sequences.size());
  append_pod(num_seq);
  append_fixed_str(ref.model_label);

  for (const auto& seq : ref.sequences) {
    if (seq.prompt_tokens.empty() || seq.target_tokens.empty() ||
        seq.positions.size() != seq.target_tokens.size()) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "invalid prompt/target/positions lengths in ScoreRefSequence");
    }
    if (seq.prompt_tokens.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
        seq.target_tokens.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "sequence length overflow");
    }
    for (uint32_t tok : seq.prompt_tokens) {
      if (tok >= ref.vocab_size) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "prompt token >= vocab_size");
      }
    }
    for (uint32_t tok : seq.target_tokens) {
      if (tok >= ref.vocab_size) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "target token >= vocab_size");
      }
    }

    append_fixed_str(seq.id);
    const auto plen = static_cast<uint32_t>(seq.prompt_tokens.size());
    const auto tlen = static_cast<uint32_t>(seq.target_tokens.size());
    append_pod(plen);
    append_pod(tlen);
    append_bytes(seq.prompt_tokens.data(), seq.prompt_tokens.size() * sizeof(uint32_t));
    append_bytes(seq.target_tokens.data(), seq.target_tokens.size() * sizeof(uint32_t));

    for (size_t t = 0; t < seq.positions.size(); ++t) {
      const ScoreRefPosition& pos = seq.positions[t];
      if (pos.ref_top1_token >= ref.vocab_size || !std::isfinite(pos.target_logprob) ||
          pos.target_logprob > 1e-5 || std::isnan(pos.top1_top2_margin) ||
          pos.top1_top2_margin < 0.0) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid position metadata");
      }
      const auto enc = static_cast<uint8_t>(pos.encoding);
      append_pod(enc);
      append_pod(pos.target_logprob);
      append_pod(pos.top1_top2_margin);
      append_pod(pos.ref_top1_token);

      if (pos.encoding == ScoreRefEncoding::SparseTopKLogProbs) {
        if (pos.top_k.empty() || pos.top_k.size() > static_cast<size_t>(ref.vocab_size) ||
            std::isnan(pos.log_tail_prob) || pos.log_tail_prob > 1e-5) {
          return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid sparse top_k metadata");
        }
        std::vector<uint32_t> seen_ids;
        seen_ids.reserve(pos.top_k.size());
        const auto k_cnt = static_cast<uint32_t>(pos.top_k.size());
        append_pod(k_cnt);
        append_pod(pos.log_tail_prob);
        for (const auto& e : pos.top_k) {
          if (e.token_id >= ref.vocab_size || !std::isfinite(e.logprob) || e.logprob > 1e-5) {
            return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid sparse top_k entry");
          }
          seen_ids.push_back(e.token_id);
          append_pod(e.token_id);
          append_pod(e.logprob);
        }
        std::sort(seen_ids.begin(), seen_ids.end());
        if (std::adjacent_find(seen_ids.begin(), seen_ids.end()) != seen_ids.end()) {
          return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "duplicate token_id in sparse top_k");
        }
      } else if (pos.encoding == ScoreRefEncoding::DenseLogits) {
        if (pos.dense_logits.size() != static_cast<size_t>(ref.vocab_size)) {
          return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "dense_logits size != vocab_size");
        }
        for (float f : pos.dense_logits) {
          if (!std::isfinite(f)) {
            return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "non-finite value in dense_logits");
          }
        }
        const auto n_logits = static_cast<uint32_t>(pos.dense_logits.size());
        append_pod(n_logits);
        append_bytes(pos.dense_logits.data(), pos.dense_logits.size() * sizeof(float));
      } else {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "unknown ScoreRefEncoding");
      }
    }
  }

  const uint32_t crc = crc32c(buf.data(), buf.size());
  append_pod(crc);

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed to open .ajref for writing: " + path);
  }
  ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  if (!ofs.good()) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed writing .ajref: " + path);
  }
  return Result<void>::Ok();
}

Result<ScoreReferenceSet> read_ajref(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    return Result<ScoreReferenceSet>::Err(ErrorCode::IO_ERROR, "failed to open .ajref: " + path);
  }
  const std::streamsize fsz = ifs.tellg();
  constexpr size_t kMinFileBytes = sizeof(kAjrefMagic) + 16u + 64u + sizeof(uint32_t);
  if (fsz < static_cast<std::streamsize>(kMinFileBytes)) {
    return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                          ".ajref file too small: " + path);
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(static_cast<size_t>(fsz));
  if (!ifs.read(reinterpret_cast<char*>(buf.data()), fsz)) {
    return Result<ScoreReferenceSet>::Err(ErrorCode::IO_ERROR, "failed reading .ajref: " + path);
  }

  if (std::memcmp(buf.data(), kAjrefMagic, sizeof(kAjrefMagic)) != 0) {
    return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT, "invalid .ajref magic");
  }

  const size_t payload_size = buf.size() - sizeof(uint32_t);
  uint32_t expected_crc = 0;
  std::memcpy(&expected_crc, buf.data() + payload_size, sizeof(uint32_t));
  const uint32_t actual_crc = crc32c(buf.data(), payload_size);
  if (actual_crc != expected_crc) {
    return Result<ScoreReferenceSet>::Err(ErrorCode::CHECKSUM_MISMATCH,
                                          ".ajref CRC32C checksum mismatch");
  }

  size_t off = sizeof(kAjrefMagic);
  auto read_pod = [&](auto& out) -> bool {
    if (off > payload_size || sizeof(out) > payload_size - off) return false;
    std::memcpy(&out, buf.data() + off, sizeof(out));
    off += sizeof(out);
    return true;
  };
  auto read_bytes = [&](void* dst, size_t len) -> bool {
    if (off > payload_size || len > payload_size - off) return false;
    if (len > 0) std::memcpy(dst, buf.data() + off, len);
    off += len;
    return true;
  };

  uint32_t version = 0;
  uint32_t vocab_size = 0;
  uint32_t top_k_hint = 0;
  uint32_t num_seq = 0;
  char label_buf[64] = {};
  if (!read_pod(version) || !read_pod(vocab_size) || !read_pod(top_k_hint) || !read_pod(num_seq) ||
      !read_bytes(label_buf, sizeof(label_buf))) {
    return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT, "truncated .ajref header");
  }
  if (version != kAjrefVersion) {
    return Result<ScoreReferenceSet>::Err(ErrorCode::UNSUPPORTED, "unsupported .ajref version");
  }
  if (vocab_size == 0 || vocab_size > (1u << 24) || num_seq == 0) {
    return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                          "invalid .ajref vocab_size or empty num_sequences");
  }
  label_buf[sizeof(label_buf) - 1] = '\0';

  constexpr size_t kMinPosBytes = 1u + sizeof(double) * 2u + sizeof(uint32_t) * 2u;
  constexpr size_t kMinSeqBytes = 64u + sizeof(uint32_t) * 4u + kMinPosBytes;
  if (static_cast<size_t>(num_seq) > (payload_size - off) / kMinSeqBytes) {
    return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                          "num_sequences exceeds .ajref payload");
  }

  ScoreReferenceSet out;
  out.vocab_size = vocab_size;
  out.top_k_hint = top_k_hint;
  out.model_label = std::string(label_buf);
  out.sequences.reserve(num_seq);

  for (uint32_t s = 0; s < num_seq; ++s) {
    char id_buf[64] = {};
    uint32_t plen = 0;
    uint32_t tlen = 0;
    if (!read_bytes(id_buf, sizeof(id_buf)) || !read_pod(plen) || !read_pod(tlen)) {
      return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                            "truncated sequence header in .ajref");
    }
    id_buf[sizeof(id_buf) - 1] = '\0';
    if (plen == 0 || tlen == 0) {
      return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                            "empty prompt or target in .ajref");
    }
    const size_t rem = payload_size - off;
    if (static_cast<size_t>(plen) > rem / sizeof(uint32_t)) {
      return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT, "prompt_len overflow");
    }
    const size_t pbytes = static_cast<size_t>(plen) * sizeof(uint32_t);
    if (static_cast<size_t>(tlen) > (rem - pbytes) / (sizeof(uint32_t) + kMinPosBytes)) {
      return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT, "target_len overflow");
    }
    const size_t tbytes = static_cast<size_t>(tlen) * sizeof(uint32_t);

    ScoreRefSequence seq;
    seq.id = std::string(id_buf);
    seq.prompt_tokens.resize(plen);
    seq.target_tokens.resize(tlen);
    if (!read_bytes(seq.prompt_tokens.data(), pbytes) ||
        !read_bytes(seq.target_tokens.data(), tbytes)) {
      return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT, "truncated token arrays");
    }
    for (uint32_t tok : seq.prompt_tokens) {
      if (tok >= vocab_size) {
        return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "prompt token >= vocab_size in .ajref");
      }
    }
    for (uint32_t tok : seq.target_tokens) {
      if (tok >= vocab_size) {
        return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "target token >= vocab_size in .ajref");
      }
    }

    seq.positions.reserve(tlen);
    for (uint32_t t = 0; t < tlen; ++t) {
      uint8_t enc = 0;
      ScoreRefPosition pos;
      pos.target_token = seq.target_tokens[t];
      if (!read_pod(enc) || !read_pod(pos.target_logprob) || !read_pod(pos.top1_top2_margin) ||
          !read_pod(pos.ref_top1_token)) {
        return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "truncated position header in .ajref");
      }
      if (pos.ref_top1_token >= vocab_size || !std::isfinite(pos.target_logprob) ||
          pos.target_logprob > 1e-5 || std::isnan(pos.top1_top2_margin) ||
          pos.top1_top2_margin < 0.0) {
        return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "corrupt position metadata in .ajref");
      }

      if (enc == static_cast<uint8_t>(ScoreRefEncoding::SparseTopKLogProbs)) {
        pos.encoding = ScoreRefEncoding::SparseTopKLogProbs;
        uint32_t k_cnt = 0;
        if (!read_pod(k_cnt) || !read_pod(pos.log_tail_prob)) {
          return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "truncated sparse top_k header");
        }
        if (k_cnt == 0 || k_cnt > vocab_size || std::isnan(pos.log_tail_prob) ||
            pos.log_tail_prob > 1e-5) {
          return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "invalid sparse top_k metadata");
        }
        constexpr size_t kEntryBytes = sizeof(uint32_t) + sizeof(double);
        if (static_cast<size_t>(k_cnt) > (payload_size - off) / kEntryBytes) {
          return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "sparse k_cnt exceeds .ajref payload");
        }
        pos.top_k.resize(k_cnt);
        std::vector<uint32_t> seen_ids;
        seen_ids.reserve(k_cnt);
        for (uint32_t k = 0; k < k_cnt; ++k) {
          if (!read_pod(pos.top_k[k].token_id) || !read_pod(pos.top_k[k].logprob)) {
            return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                  "truncated sparse top_k entry");
          }
          if (pos.top_k[k].token_id >= vocab_size || !std::isfinite(pos.top_k[k].logprob) ||
              pos.top_k[k].logprob > 1e-5) {
            return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                  "corrupt sparse top_k entry");
          }
          seen_ids.push_back(pos.top_k[k].token_id);
        }
        std::sort(seen_ids.begin(), seen_ids.end());
        if (std::adjacent_find(seen_ids.begin(), seen_ids.end()) != seen_ids.end()) {
          return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "duplicate token_id in .ajref sparse top_k");
        }
      } else if (enc == static_cast<uint8_t>(ScoreRefEncoding::DenseLogits)) {
        pos.encoding = ScoreRefEncoding::DenseLogits;
        pos.log_tail_prob = -std::numeric_limits<double>::infinity();
        uint32_t n_logits = 0;
        if (!read_pod(n_logits) || n_logits != vocab_size) {
          return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "invalid dense n_logits in .ajref");
        }
        if (static_cast<size_t>(n_logits) > (payload_size - off) / sizeof(float)) {
          return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "truncated dense logits in .ajref");
        }
        pos.dense_logits.resize(n_logits);
        if (!read_bytes(pos.dense_logits.data(),
                        static_cast<size_t>(n_logits) * sizeof(float))) {
          return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "failed reading dense logits");
        }
        for (float f : pos.dense_logits) {
          if (!std::isfinite(f)) {
            return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                  "non-finite value in .ajref dense logits");
          }
        }
      } else {
        return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "unknown position encoding in .ajref");
      }
      seq.positions.push_back(std::move(pos));
    }
    out.sequences.push_back(std::move(seq));
  }

  if (off != payload_size) {
    return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                          "unexpected trailing bytes in .ajref");
  }
  return Result<ScoreReferenceSet>::Ok(std::move(out));
}

namespace {

struct MiniJson;
using MiniArray = std::vector<MiniJson>;
using MiniObject = std::map<std::string, MiniJson>;

struct MiniJson {
  std::variant<std::nullptr_t, bool, double, std::string, MiniArray, MiniObject> v;

  bool is_obj() const { return std::holds_alternative<MiniObject>(v); }
  bool is_arr() const { return std::holds_alternative<MiniArray>(v); }
  bool is_str() const { return std::holds_alternative<std::string>(v); }
  bool is_num() const { return std::holds_alternative<double>(v); }
  bool is_bool() const { return std::holds_alternative<bool>(v); }

  const MiniObject& as_obj() const { return std::get<MiniObject>(v); }
  const MiniArray& as_arr() const { return std::get<MiniArray>(v); }
  const std::string& as_str() const { return std::get<std::string>(v); }
  double as_num() const { return std::get<double>(v); }
  bool as_bool() const { return std::get<bool>(v); }

  const MiniJson* find(const std::string& key) const {
    if (!is_obj()) return nullptr;
    const auto& m = as_obj();
    auto it = m.find(key);
    return (it == m.end()) ? nullptr : &it->second;
  }
};

class MiniJsonParser {
 public:
  static constexpr int kMaxJsonDepth = 256;

  explicit MiniJsonParser(const std::string& s) : s_(s) {}

  Result<MiniJson> parse() {
    skip_ws();
    auto r = parse_val(0);
    if (!r.ok()) return r;
    skip_ws();
    if (p_ != s_.size()) {
      return Result<MiniJson>::Err(ErrorCode::CORRUPT_FORMAT, "trailing characters in JSON line");
    }
    return r;
  }

 private:
  void skip_ws() {
    while (p_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[p_]))) ++p_;
  }

  Result<MiniJson> parse_val(int depth = 0) {
    if (depth > kMaxJsonDepth) {
      return Result<MiniJson>::Err(ErrorCode::CORRUPT_FORMAT,
                                    "JSON nesting depth exceeds maximum (256)");
    }
    skip_ws();
    if (p_ >= s_.size()) {
      return Result<MiniJson>::Err(ErrorCode::CORRUPT_FORMAT, "unexpected EOF in JSON");
    }
    const char c = s_[p_];
    if (c == '{') return parse_obj(depth + 1);
    if (c == '[') return parse_arr(depth + 1);
    if (c == '"') {
      auto sr = parse_str();
      if (!sr.ok()) return Result<MiniJson>::Err(sr.error(), sr.message());
      return Result<MiniJson>::Ok(MiniJson{std::move(sr.value())});
    }
    if (c == 't' && s_.compare(p_, 4, "true") == 0) {
      p_ += 4;
      return Result<MiniJson>::Ok(MiniJson{true});
    }
    if (c == 'f' && s_.compare(p_, 5, "false") == 0) {
      p_ += 5;
      return Result<MiniJson>::Ok(MiniJson{false});
    }
    if (c == 'n' && s_.compare(p_, 4, "null") == 0) {
      p_ += 4;
      return Result<MiniJson>::Ok(MiniJson{nullptr});
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return parse_num();
    }
    return Result<MiniJson>::Err(ErrorCode::CORRUPT_FORMAT, "invalid JSON token");
  }

  Result<std::string> parse_str() {
    if (s_[p_] != '"') {
      return Result<std::string>::Err(ErrorCode::CORRUPT_FORMAT, "expected '\"'");
    }
    ++p_;
    std::string out;
    while (p_ < s_.size()) {
      const char c = s_[p_++];
      if (c == '"') return Result<std::string>::Ok(std::move(out));
      if (c == '\\') {
        if (p_ >= s_.size()) {
          return Result<std::string>::Err(ErrorCode::CORRUPT_FORMAT, "unterminated JSON escape");
        }
        const char e = s_[p_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (p_ + 4 > s_.size()) {
              return Result<std::string>::Err(ErrorCode::CORRUPT_FORMAT, "short \\u escape");
            }
            p_ += 4;
            out.push_back('?');
            break;
          }
          default:
            return Result<std::string>::Err(ErrorCode::CORRUPT_FORMAT, "bad JSON escape");
        }
      } else {
        out.push_back(c);
      }
    }
    return Result<std::string>::Err(ErrorCode::CORRUPT_FORMAT, "unterminated JSON string");
  }

  Result<MiniJson> parse_num() {
    const char* start = s_.c_str() + p_;
    char* end = nullptr;
    const double val = std::strtod(start, &end);
    if (end == start || !std::isfinite(val)) {
      return Result<MiniJson>::Err(ErrorCode::CORRUPT_FORMAT, "invalid JSON number");
    }
    p_ = static_cast<size_t>(end - s_.c_str());
    return Result<MiniJson>::Ok(MiniJson{val});
  }

  Result<MiniJson> parse_arr(int depth) {
    ++p_;  // '['
    MiniArray arr;
    skip_ws();
    if (p_ < s_.size() && s_[p_] == ']') {
      ++p_;
      return Result<MiniJson>::Ok(MiniJson{std::move(arr)});
    }
    while (p_ < s_.size()) {
      auto elem = parse_val(depth);
      if (!elem.ok()) return elem;
      arr.push_back(std::move(elem.value()));
      skip_ws();
      if (p_ < s_.size() && s_[p_] == ',') {
        ++p_;
        continue;
      }
      if (p_ < s_.size() && s_[p_] == ']') {
        ++p_;
        return Result<MiniJson>::Ok(MiniJson{std::move(arr)});
      }
      break;
    }
    return Result<MiniJson>::Err(ErrorCode::CORRUPT_FORMAT, "unterminated JSON array");
  }

  Result<MiniJson> parse_obj(int depth) {
    ++p_;  // '{'
    MiniObject obj;
    skip_ws();
    if (p_ < s_.size() && s_[p_] == '}') {
      ++p_;
      return Result<MiniJson>::Ok(MiniJson{std::move(obj)});
    }
    while (p_ < s_.size()) {
      skip_ws();
      if (p_ >= s_.size() || s_[p_] != '"') {
        return Result<MiniJson>::Err(ErrorCode::CORRUPT_FORMAT, "expected JSON key string");
      }
      auto k = parse_str();
      if (!k.ok()) return Result<MiniJson>::Err(k.error(), k.message());
      skip_ws();
      if (p_ >= s_.size() || s_[p_] != ':') {
        return Result<MiniJson>::Err(ErrorCode::CORRUPT_FORMAT, "expected ':' in JSON object");
      }
      ++p_;
      auto val = parse_val(depth);
      if (!val.ok()) return val;
      obj[std::move(k.value())] = std::move(val.value());
      skip_ws();
      if (p_ < s_.size() && s_[p_] == ',') {
        ++p_;
        continue;
      }
      if (p_ < s_.size() && s_[p_] == '}') {
        ++p_;
        return Result<MiniJson>::Ok(MiniJson{std::move(obj)});
      }
      break;
    }
    return Result<MiniJson>::Err(ErrorCode::CORRUPT_FORMAT, "unterminated JSON object");
  }

  const std::string& s_;
  size_t p_ = 0;
};

std::string trim_ascii_ws(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

bool parse_u32_array(const MiniJson* node, std::vector<uint32_t>& out) {
  if (node == nullptr || !node->is_arr()) return false;
  out.clear();
  out.reserve(node->as_arr().size());
  for (const auto& el : node->as_arr()) {
    if (!el.is_num()) return false;
    const double d = el.as_num();
    if (d < 0.0 || d > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
        std::floor(d) != d) {
      return false;
    }
    out.push_back(static_cast<uint32_t>(d));
  }
  return true;
}

Result<ScorePromptSpec> parse_prompt_spec_json_obj(const MiniJson& root, size_t line_idx) {
  if (!root.is_obj()) {
    return Result<ScorePromptSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                        "JSONL line must be a JSON object");
  }
  ScorePromptSpec spec;
  if (const auto* id_node = root.find("id"); id_node && id_node->is_str()) {
    spec.id = id_node->as_str();
  } else {
    spec.id = "seq_" + std::to_string(line_idx);
  }

  const bool has_split =
      parse_u32_array(root.find("prompt_tokens"), spec.prompt_tokens) &&
      parse_u32_array(root.find("target_tokens"), spec.target_tokens);
  if (!has_split) {
    std::vector<uint32_t> all;
    if (!parse_u32_array(root.find("tokens"), all) || all.size() < 2) {
      return Result<ScorePromptSpec>::Err(
          ErrorCode::CORRUPT_FORMAT,
          "JSONL sequence requires prompt_tokens+target_tokens or tokens (>= 2)");
    }
    size_t plen = all.size() / 2;
    if (const auto* pl = root.find("prompt_len"); pl && pl->is_num()) {
      const double d = pl->as_num();
      if (d < 1.0 || d >= static_cast<double>(all.size()) || std::floor(d) != d) {
        return Result<ScorePromptSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                            "invalid prompt_len in JSONL");
      }
      plen = static_cast<size_t>(d);
    }
    spec.prompt_tokens.assign(all.begin(), all.begin() + static_cast<ptrdiff_t>(plen));
    spec.target_tokens.assign(all.begin() + static_cast<ptrdiff_t>(plen), all.end());
  }

  if (spec.prompt_tokens.empty() || spec.target_tokens.empty()) {
    return Result<ScorePromptSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                        "prompt_tokens and target_tokens must be non-empty");
  }
  return Result<ScorePromptSpec>::Ok(std::move(spec));
}

std::string escape_json_str(const std::string& s) {
  std::ostringstream oss;
  for (unsigned char c : s) {
    switch (c) {
      case '"': oss << "\\\""; break;
      case '\\': oss << "\\\\"; break;
      case '\b': oss << "\\b"; break;
      case '\f': oss << "\\f"; break;
      case '\n': oss << "\\n"; break;
      case '\r': oss << "\\r"; break;
      case '\t': oss << "\\t"; break;
      default:
        if (c < 0x20) {
          oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
        } else {
          oss << static_cast<char>(c);
        }
    }
  }
  return oss.str();
}

std::string fmt_json_num(double v, int prec = 10) {
  if (!std::isfinite(v)) return "null";
  std::ostringstream oss;
  oss << std::setprecision(prec) << v;
  return oss.str();
}

}  // namespace

Result<ScoreReferenceSet> load_score_reference(const std::string& path) {
  std::ifstream probe(path, std::ios::binary);
  if (!probe.is_open()) {
    return Result<ScoreReferenceSet>::Err(ErrorCode::IO_ERROR,
                                          "failed to open score reference: " + path);
  }
  char head[8] = {};
  probe.read(head, sizeof(head));
  const std::streamsize got = probe.gcount();
  probe.close();

  if (got == static_cast<std::streamsize>(sizeof(kAjrefMagic)) &&
      std::memcmp(head, kAjrefMagic, sizeof(kAjrefMagic)) == 0) {
    return read_ajref(path);
  }
  // Also delegate binary files with `.ajref` suffix directly to read_ajref so magic errors report cleanly
  if (path.size() >= 6 && path.compare(path.size() - 6, 6, ".ajref") == 0) {
    return read_ajref(path);
  }

  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    return Result<ScoreReferenceSet>::Err(ErrorCode::IO_ERROR,
                                          "failed to open JSONL score reference: " + path);
  }

  ScoreReferenceSet ref;
  ref.vocab_size = Qwen4Config::vocab_size;
  bool vocab_locked = false;
  std::string line;
  size_t seq_idx = 0;

  while (std::getline(ifs, line)) {
    const std::string trimmed = trim_ascii_ws(line);
    if (trimmed.empty() || trimmed[0] == '#') continue;

    auto jr = MiniJsonParser(trimmed).parse();
    if (!jr.ok()) {
      return Result<ScoreReferenceSet>::Err(jr.error(), jr.message());
    }
    const MiniJson& root = jr.value();
    auto pr = parse_prompt_spec_json_obj(root, seq_idx);
    if (!pr.ok()) {
      return Result<ScoreReferenceSet>::Err(pr.error(), pr.message());
    }

    if (const auto* vn = root.find("vocab_size"); vn && vn->is_num()) {
      const double vd = vn->as_num();
      if (vd < 1.0 || vd > static_cast<double>(1u << 24) || std::floor(vd) != vd) {
        return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "invalid vocab_size in JSONL reference");
      }
      const auto v_u32 = static_cast<uint32_t>(vd);
      if (vocab_locked && v_u32 != ref.vocab_size) {
        return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "inconsistent vocab_size across JSONL lines");
      }
      ref.vocab_size = v_u32;
    } else if (vocab_locked) {
      // Keep locked vocab_size from earlier sequence
    }
    vocab_locked = true;
    if (const auto* ml = root.find("model"); ml && ml->is_str() && ref.model_label.empty()) {
      ref.model_label = ml->as_str();
    }

    for (uint32_t tok : pr.value().prompt_tokens) {
      if (tok >= ref.vocab_size) {
        return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "JSONL prompt token >= vocab_size");
      }
    }
    for (uint32_t tok : pr.value().target_tokens) {
      if (tok >= ref.vocab_size) {
        return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "JSONL target token >= vocab_size");
      }
    }

    const MiniJson* pos_arr = root.find("positions");
    if (!pos_arr) pos_arr = root.find("steps");
    if (!pos_arr) pos_arr = root.find("reference");
    if (!pos_arr || !pos_arr->is_arr() ||
        pos_arr->as_arr().size() != pr.value().target_tokens.size()) {
      return Result<ScoreReferenceSet>::Err(
          ErrorCode::CORRUPT_FORMAT,
          "JSONL positions array missing or length != target_tokens.size()");
    }

    ScoreRefSequence seq;
    seq.id = std::move(pr.value().id);
    seq.prompt_tokens = std::move(pr.value().prompt_tokens);
    seq.target_tokens = std::move(pr.value().target_tokens);
    seq.positions.reserve(seq.target_tokens.size());

    for (size_t t = 0; t < seq.target_tokens.size(); ++t) {
      const MiniJson& pnode = pos_arr->as_arr()[t];
      if (!pnode.is_obj()) {
        return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "position element must be a JSON object");
      }
      const MiniJson* tk_node = pnode.find("top_k");
      if (!tk_node) tk_node = pnode.find("topk");
      if (!tk_node || !tk_node->is_arr() || tk_node->as_arr().empty()) {
        return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "position object requires non-empty top_k array");
      }

      bool is_logits = false;
      if (const auto* il = pnode.find("is_logits"); il && il->is_bool()) {
        is_logits = il->as_bool();
      }
      double explicit_tail = -1.0;
      bool has_explicit_log_tail = false;
      double explicit_log_tail = -std::numeric_limits<double>::infinity();
      if (const auto* tp = pnode.find("tail_prob"); tp && tp->is_num()) {
        explicit_tail = tp->as_num();
      } else if (const auto* ltp = pnode.find("log_tail_prob"); ltp && ltp->is_num()) {
        if (ltp->as_num() > 1e-5) {
          return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "log_tail_prob > 0 in JSONL reference");
        }
        has_explicit_log_tail = true;
        explicit_log_tail = std::min(0.0, ltp->as_num());
      }
      double log_z = std::numeric_limits<double>::quiet_NaN();
      if (const auto* lz = pnode.find("log_z"); lz && lz->is_num()) {
        log_z = lz->as_num();
      }

      std::vector<std::pair<uint32_t, double>> pairs;
      pairs.reserve(tk_node->as_arr().size());
      for (const auto& item : tk_node->as_arr()) {
        if (item.is_arr() && item.as_arr().size() == 2 && item.as_arr()[0].is_num() &&
            item.as_arr()[1].is_num()) {
          const double id_d = item.as_arr()[0].as_num();
          if (!std::isfinite(id_d) || id_d < 0.0 ||
              id_d >= static_cast<double>(ref.vocab_size) ||
              id_d > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
              std::floor(id_d) != id_d) {
            return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                  "invalid token_id in top_k pair");
          }
          pairs.emplace_back(static_cast<uint32_t>(id_d), item.as_arr()[1].as_num());
        } else if (item.is_obj()) {
          const MiniJson* id_f = item.find("id");
          if (!id_f) id_f = item.find("token_id");
          const MiniJson* val_f = item.find("logprob");
          if (!val_f) {
            val_f = item.find("logit");
            if (val_f && pnode.find("is_logits") == nullptr) {
              is_logits = true;
            }
          }
          if (!id_f || !id_f->is_num() || !val_f || !val_f->is_num()) {
            return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                  "invalid top_k entry object");
          }
          const double id_d = id_f->as_num();
          if (!std::isfinite(id_d) || id_d < 0.0 ||
              id_d >= static_cast<double>(ref.vocab_size) ||
              id_d > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
              std::floor(id_d) != id_d) {
            return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                  "invalid token_id in top_k entry");
          }
          pairs.emplace_back(static_cast<uint32_t>(id_d), val_f->as_num());
        } else {
          return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "unsupported top_k element format");
        }
      }

      auto bres = build_ref_position_from_sparse_impl(
          pairs, ref.vocab_size, seq.target_tokens[t], is_logits, explicit_tail, log_z,
          has_explicit_log_tail, explicit_log_tail);
      if (!bres.ok()) {
        return Result<ScoreReferenceSet>::Err(bres.error(), bres.message());
      }
      if (const auto* tlp = pnode.find("target_logprob"); tlp && tlp->is_num()) {
        if (!std::isfinite(tlp->as_num()) || tlp->as_num() > 1e-5) {
          return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "invalid target_logprob in JSONL reference");
        }
        bres.value().target_logprob = std::min(0.0, tlp->as_num());
      }
      if (const auto* mg = pnode.find("top1_top2_margin"); mg && mg->is_num() && mg->as_num() >= 0.0) {
        bres.value().top1_top2_margin = mg->as_num();
      }
      ref.top_k_hint = static_cast<uint32_t>(bres.value().top_k.size());
      seq.positions.push_back(std::move(bres.value()));
    }

    ref.sequences.push_back(std::move(seq));
    ++seq_idx;
  }

  if (ref.sequences.empty()) {
    return Result<ScoreReferenceSet>::Err(ErrorCode::CORRUPT_FORMAT,
                                          "no valid sequences found in score reference: " + path);
  }
  return Result<ScoreReferenceSet>::Ok(std::move(ref));
}

Result<std::vector<ScorePromptSpec>> load_score_prompts(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    return Result<std::vector<ScorePromptSpec>>::Err(ErrorCode::IO_ERROR,
                                                     "failed to open score prompts: " + path);
  }

  auto parse_token_list_txt = [](const std::string& s, std::vector<uint32_t>& out) -> bool {
    out.clear();
    size_t i = 0;
    while (i < s.size()) {
      while (i < s.size() &&
             (std::isspace(static_cast<unsigned char>(s[i])) || s[i] == ',')) {
        ++i;
      }
      if (i >= s.size()) break;
      if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
      char* end = nullptr;
      const unsigned long v = std::strtoul(s.c_str() + i, &end, 10);
      if (end == s.c_str() + i || v > std::numeric_limits<uint32_t>::max()) return false;
      out.push_back(static_cast<uint32_t>(v));
      i = static_cast<size_t>(end - s.c_str());
    }
    return !out.empty();
  };

  std::vector<ScorePromptSpec> specs;
  std::string line;
  size_t idx = 0;
  while (std::getline(ifs, line)) {
    const std::string trimmed = trim_ascii_ws(line);
    if (trimmed.empty() || trimmed[0] == '#') continue;

    if (trimmed[0] == '{') {
      auto jr = MiniJsonParser(trimmed).parse();
      if (!jr.ok()) {
        return Result<std::vector<ScorePromptSpec>>::Err(jr.error(), jr.message());
      }
      auto pr = parse_prompt_spec_json_obj(jr.value(), idx);
      if (!pr.ok()) {
        return Result<std::vector<ScorePromptSpec>>::Err(pr.error(), pr.message());
      }
      specs.push_back(std::move(pr.value()));
      ++idx;
      continue;
    }

    ScorePromptSpec spec;
    std::string body = trimmed;
    const size_t colon = body.find(':');
    if (colon != std::string::npos) {
      spec.id = trim_ascii_ws(body.substr(0, colon));
      body = trim_ascii_ws(body.substr(colon + 1));
    } else {
      spec.id = "seq_" + std::to_string(idx);
    }

    const size_t pipe = body.find('|');
    if (pipe != std::string::npos) {
      const std::string p_part = body.substr(0, pipe);
      const std::string t_part = body.substr(pipe + 1);
      if (!parse_token_list_txt(p_part, spec.prompt_tokens) ||
          !parse_token_list_txt(t_part, spec.target_tokens)) {
        return Result<std::vector<ScorePromptSpec>>::Err(
            ErrorCode::CORRUPT_FORMAT, "invalid token list in prompt line: " + trimmed);
      }
    } else {
      std::vector<uint32_t> all;
      if (!parse_token_list_txt(body, all) || all.size() < 2) {
        return Result<std::vector<ScorePromptSpec>>::Err(
            ErrorCode::CORRUPT_FORMAT, "prompt line must contain >= 2 token IDs: " + trimmed);
      }
      const size_t plen = all.size() / 2;
      spec.prompt_tokens.assign(all.begin(), all.begin() + static_cast<ptrdiff_t>(plen));
      spec.target_tokens.assign(all.begin() + static_cast<ptrdiff_t>(plen), all.end());
    }
    specs.push_back(std::move(spec));
    ++idx;
  }

  if (specs.empty()) {
    return Result<std::vector<ScorePromptSpec>>::Err(ErrorCode::CORRUPT_FORMAT,
                                                     "no prompts found in: " + path);
  }
  return Result<std::vector<ScorePromptSpec>>::Ok(std::move(specs));
}

std::string format_score_json(const ScoreSummary& s) {
  std::ostringstream oss;
  oss << "{\n"
      << "  \"ref_source\": \"" << escape_json_str(s.ref_source) << "\",\n"
      << "  \"cand_model\": \"" << escape_json_str(s.cand_model) << "\",\n"
      << "  \"vocab_size\": " << s.vocab_size << ",\n"
      << "  \"confident_margin_threshold\": " << fmt_json_num(s.confident_margin_threshold, 6)
      << ",\n"
      << "  \"num_sequences\": " << s.num_sequences << ",\n"
      << "  \"num_tokens\": " << s.num_tokens << ",\n"
      << "  \"mean_kld_nats\": " << fmt_json_num(s.mean_kld_nats) << ",\n"
      << "  \"median_kld_nats\": " << fmt_json_num(s.median_kld_nats) << ",\n"
      << "  \"p95_kld_nats\": " << fmt_json_num(s.p95_kld_nats) << ",\n"
      << "  \"p99_kld_nats\": " << fmt_json_num(s.p99_kld_nats) << ",\n"
      << "  \"max_kld_nats\": " << fmt_json_num(s.max_kld_nats) << ",\n"
      << "  \"mean_kld_bits\": " << fmt_json_num(s.mean_kld_bits) << ",\n"
      << "  \"p95_kld_bits\": " << fmt_json_num(s.p95_kld_bits) << ",\n"
      << "  \"p99_kld_bits\": " << fmt_json_num(s.p99_kld_bits) << ",\n"
      << "  \"max_kld_bits\": " << fmt_json_num(s.max_kld_bits) << ",\n"
      << "  \"mean_nll\": " << fmt_json_num(s.mean_nll) << ",\n"
      << "  \"ppl\": " << fmt_json_num(s.ppl) << ",\n"
      << "  \"ref_mean_nll\": " << fmt_json_num(s.ref_mean_nll) << ",\n"
      << "  \"ref_ppl\": " << fmt_json_num(s.ref_ppl) << ",\n"
      << "  \"delta_ppl\": " << fmt_json_num(s.delta_ppl) << ",\n"
      << "  \"top1_agree_count\": " << s.top1_agree_count << ",\n"
      << "  \"top1_agreement\": " << fmt_json_num(s.top1_agreement) << ",\n"
      << "  \"top1_agree_pct\": " << fmt_json_num(s.top1_agree_pct, 6) << ",\n"
      << "  \"confident_count\": " << s.confident_count << ",\n"
      << "  \"confident_agree_count\": " << s.confident_agree_count << ",\n"
      << "  \"confident_top1_agreement\": " << fmt_json_num(s.confident_top1_agreement) << ",\n"
      << "  \"confident_top1_agree_pct\": " << fmt_json_num(s.confident_top1_agree_pct, 6) << ",\n"
      << "  \"near_tie_count\": " << s.near_tie_count << ",\n"
      << "  \"near_tie_disagree_count\": " << s.near_tie_disagree_count << ",\n"
      << "  \"near_tie_disagreement\": " << fmt_json_num(s.near_tie_disagreement) << ",\n"
      << "  \"near_tie_disagreement_pct\": " << fmt_json_num(s.near_tie_disagreement_pct, 6)
      << ",\n"
      << "  \"near_tie_disagree_of_total\": " << fmt_json_num(s.near_tie_disagree_of_total)
      << ",\n"
      << "  \"nan_inf_count\": " << s.nan_inf_count << ",\n"
      << "  \"prefill_tokens\": " << s.prefill_tokens << ",\n"
      << "  \"cached_prefix_tokens\": " << s.cached_prefix_tokens << ",\n"
      << "  \"prefill_seconds\": " << fmt_json_num(s.prefill_seconds, 6) << ",\n"
      << "  \"decode_seconds\": " << fmt_json_num(s.decode_seconds, 6) << ",\n"
      << "  \"total_seconds\": " << fmt_json_num(s.total_seconds, 6) << ",\n"
      << "  \"tok_per_s\": " << fmt_json_num(s.tok_per_s, 6) << "\n"
      << "}\n";
  return oss.str();
}

std::string format_score_table(const ScoreSummary& s) {
  std::ostringstream oss;
  oss << "=== ARCJet Teacher-Forced Quality Score Summary ===\n"
      << "Reference : " << (s.ref_source.empty() ? "<in-memory>" : s.ref_source) << "\n"
      << "Candidate : " << (s.cand_model.empty() ? "<unknown>" : s.cand_model) << "\n"
      << "Evaluated : " << s.num_sequences << " sequences, " << s.num_tokens
      << " scored tokens (vocab=" << s.vocab_size
      << ", prefill=" << s.prefill_tokens << " tok, cached=" << s.cached_prefix_tokens << " tok)\n"
      << "+---------------------------+--------------------+--------------------+\n"
      << "| Metric                    | Value              | Secondary / Notes  |\n"
      << "+---------------------------+--------------------+--------------------+\n";

  auto row = [&](const std::string& name, const std::string& val, const std::string& note) {
    oss << "| " << std::left << std::setw(25) << name << " | " << std::right << std::setw(18) << val
        << " | " << std::left << std::setw(18) << note << " |\n";
  };

  auto f6 = [](double v) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(6) << v;
    return o.str();
  };
  auto f4 = [](double v) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4) << v;
    return o.str();
  };
  auto f2 = [](double v) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(2) << v;
    return o.str();
  };

  row("mean_kld_nats", f6(s.mean_kld_nats), f6(s.mean_kld_bits) + " bits");
  row("p95_kld_nats", f6(s.p95_kld_nats), f6(s.p95_kld_bits) + " bits");
  row("p99_kld_nats", f6(s.p99_kld_nats), f6(s.p99_kld_bits) + " bits");
  row("max_kld_nats", f6(s.max_kld_nats), f6(s.max_kld_bits) + " bits");
  row("ppl (teacher-forced)", f4(s.ppl),
      "ref=" + f4(s.ref_ppl) + " d=" + f4(s.delta_ppl));
  row("mean_nll", f6(s.mean_nll), "ref=" + f6(s.ref_mean_nll));
  row("top1_agree_pct", f2(s.top1_agree_pct) + "%",
      std::to_string(s.top1_agree_count) + "/" + std::to_string(s.num_tokens));
  row("confident_top1_agree_pct", f2(s.confident_top1_agree_pct) + "%",
      std::to_string(s.confident_agree_count) + "/" + std::to_string(s.confident_count) +
          " (m>=" + f2(s.confident_margin_threshold) + ")");
  row("near_tie_disagreement", f2(s.near_tie_disagreement_pct) + "%",
      std::to_string(s.near_tie_disagree_count) + "/" + std::to_string(s.near_tie_count) +
          " (m<" + f2(s.confident_margin_threshold) + ")");
  row("tok_per_s", f2(s.tok_per_s) + " tok/s", "nan_inf=" + std::to_string(s.nan_inf_count));
  oss << "+---------------------------+--------------------+--------------------+\n";
  return oss.str();
}

std::string format_score_per_token_tsv(const std::vector<TokenScoreRow>& rows) {
  std::string out;
  out.reserve(64 + rows.size() * 80);
  out += "seq_id\tpos\tteacher_top1\tteacher_margin\tcand_top1\tcand_kld\n";
  char num_buf[128];
  for (const auto& r : rows) {
    for (char c : r.seq_id) {
      if (c == '\t' || c == '\r' || c == '\n') {
        out.push_back('_');
      } else {
        out.push_back(c);
      }
    }
    const int n = std::snprintf(num_buf, sizeof(num_buf), "\t%u\t%u\t%.17g\t%u\t%.17g\n",
                                r.pos, r.teacher_top1, r.teacher_margin, r.cand_top1, r.cand_kld);
    if (n > 0) {
      out.append(num_buf, static_cast<size_t>(n));
    }
  }
  return out;
}

Result<std::vector<TokenScoreRow>> parse_score_per_token_tsv(const std::string& tsv_text) {
  std::istringstream iss(tsv_text);
  std::string header;
  if (!std::getline(iss, header)) {
    return Result<std::vector<TokenScoreRow>>::Err(ErrorCode::CORRUPT_FORMAT,
                                                   "empty per-token score TSV");
  }
  if (!header.empty() && header.back() == '\r') header.pop_back();
  if (header != "seq_id\tpos\tteacher_top1\tteacher_margin\tcand_top1\tcand_kld") {
    return Result<std::vector<TokenScoreRow>>::Err(
        ErrorCode::CORRUPT_FORMAT, "unexpected per-token score TSV header: " + header);
  }

  auto parse_u32 = [](const std::string& tok, uint32_t& out) -> bool {
    if (tok.empty() || tok[0] == '-' || tok[0] == '+') return false;
    char* endp = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(tok.c_str(), &endp, 10);
    if (endp != tok.c_str() + tok.size() || errno == ERANGE ||
        v > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
  };
  auto parse_f64 = [](const std::string& tok, double& out) -> bool {
    if (tok.empty()) return false;
    char* endp = nullptr;
    errno = 0;
    const double v = std::strtod(tok.c_str(), &endp);
    if (endp != tok.c_str() + tok.size() || errno == ERANGE || !std::isfinite(v)) {
      return false;
    }
    out = v;
    return true;
  };

  std::vector<TokenScoreRow> rows;
  std::string line;
  size_t line_no = 1;
  while (std::getline(iss, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;

    std::string cols[6];
    size_t col_idx = 0;
    size_t start = 0;
    for (size_t i = 0; i <= line.size(); ++i) {
      if (i == line.size() || line[i] == '\t') {
        if (col_idx >= 6) {
          return Result<std::vector<TokenScoreRow>>::Err(
              ErrorCode::CORRUPT_FORMAT,
              "too many columns in per-token score TSV at line " + std::to_string(line_no));
        }
        cols[col_idx++] = line.substr(start, i - start);
        start = i + 1;
      }
    }
    if (col_idx != 6) {
      return Result<std::vector<TokenScoreRow>>::Err(
          ErrorCode::CORRUPT_FORMAT,
          "expected 6 columns in per-token score TSV at line " + std::to_string(line_no));
    }

    TokenScoreRow row;
    row.seq_id = std::move(cols[0]);
    if (!parse_u32(cols[1], row.pos) || !parse_u32(cols[2], row.teacher_top1) ||
        !parse_f64(cols[3], row.teacher_margin) || !parse_u32(cols[4], row.cand_top1) ||
        !parse_f64(cols[5], row.cand_kld)) {
      return Result<std::vector<TokenScoreRow>>::Err(
          ErrorCode::CORRUPT_FORMAT,
          "malformed numeric field in per-token score TSV at line " + std::to_string(line_no));
    }
    rows.push_back(std::move(row));
  }
  return Result<std::vector<TokenScoreRow>>::Ok(std::move(rows));
}

}  // namespace arcjet::parity
