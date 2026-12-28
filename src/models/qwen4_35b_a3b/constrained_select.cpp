#include "constrained_select.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "xe_token_select.h"

namespace arcjet::models::qwen4 {

void collect_allowed_desc(const float* logits,
                          uint32_t vocab_size,
                          const TokenConstraint& constraint,
                          uint32_t limit,
                          float floor,
                          std::vector<RankedLogit>& out) {
  out.clear();
  if (!logits || vocab_size == 0u) return;
  thread_local std::vector<RankedLogit> heap;
  heap.clear();
  for (uint32_t i = 0; i < vocab_size; ++i) {
    const float v = logits[i];
    if (std::isfinite(v) && v >= floor) heap.push_back({v, i});
  }
  if (limit == 0u) {
    for (const auto& c : heap) {
      if (constraint.allows(c.id)) out.push_back(c);
    }
    std::sort(out.begin(), out.end(), ranked_better);
    return;
  }
  // Max-heap on "better": pop best-first and keep the first `limit` allowed ones.
  auto worse = [](const RankedLogit& a, const RankedLogit& b) { return ranked_better(b, a); };
  std::make_heap(heap.begin(), heap.end(), worse);
  while (!heap.empty() && out.size() < limit) {
    std::pop_heap(heap.begin(), heap.end(), worse);
    const RankedLogit c = heap.back();
    heap.pop_back();
    if (constraint.allows(c.id)) out.push_back(c);
  }
}

uint32_t masked_argmax(const float* logits, uint32_t vocab_size, const TokenConstraint& constraint) {
  thread_local std::vector<RankedLogit> best;
  collect_allowed_desc(logits, vocab_size, constraint, 1u,
                       -std::numeric_limits<float>::infinity(), best);
  return best.empty() ? constraint.fallback_token() : best[0].id;
}

uint32_t sample_logits_host_masked(const float* logits,
                                   uint32_t vocab_size,
                                   float temperature,
                                   float top_p,
                                   uint32_t top_k,
                                   float min_p,
                                   uint64_t seed64,
                                   uint32_t seq_pos,
                                   const TokenConstraint& constraint,
                                   uint32_t subseq) {
  if (!logits || vocab_size == 0u) return constraint.fallback_token();
  if (temperature <= 0.0f || top_k == 1u) {
    return masked_argmax(logits, vocab_size, constraint);
  }

  thread_local std::vector<RankedLogit> allowed;
  collect_allowed_desc(logits, vocab_size, constraint, top_k,
                       -std::numeric_limits<float>::infinity(), allowed);
  if (allowed.empty()) return constraint.fallback_token();

  const double inv_t = 1.0 / static_cast<double>(temperature);
  const double max_l = static_cast<double>(allowed[0].val);
  const bool use_min_p = (min_p > 0.0f && min_p <= 1.0f);
  const double log_min_p = use_min_p ? std::log(static_cast<double>(min_p)) : -1e30;

  thread_local std::vector<double> probs;
  probs.clear();
  probs.reserve(allowed.size());
  double sum_p = 0.0;
  for (size_t i = 0u; i < allowed.size(); ++i) {
    const double scaled = (static_cast<double>(allowed[i].val) - max_l) * inv_t;
    if (use_min_p && i > 0u && scaled < log_min_p) break;
    const double p = std::exp(scaled);
    probs.push_back(p);
    sum_p += p;
  }
  if (probs.empty() || !(sum_p > 0.0) || !std::isfinite(sum_p)) {
    return allowed[0].id;
  }

  // Apply nucleus top_p truncation (always keep at least 1 token).
  const double eff_top_p = (top_p > 0.0f && top_p < 1.0f) ? static_cast<double>(top_p) : 1.0;
  double kept_sum = 0.0;
  size_t keep_n = 0u;
  const double target_mass = eff_top_p * sum_p;
  for (size_t i = 0u; i < probs.size(); ++i) {
    kept_sum += probs[i];
    ++keep_n;
    if (eff_top_p < 1.0 && kept_sum >= target_mass) break;
  }

  const uint32_t seed_lo = static_cast<uint32_t>(seed64 & 0xFFFFFFFFULL);
  const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);
  const auto ph = xe::gemv::philox4x32_10(seed_lo, seed_hi, seq_pos, subseq, 0u, 0u);
  const double u = static_cast<double>(xe::gemv::philox_uniform_01(ph.v[0])) * kept_sum;
  double acc = 0.0;
  for (size_t i = 0u; i < keep_n; ++i) {
    acc += probs[i];
    if (u <= acc) return allowed[i].id;
  }
  return allowed[keep_n - 1u].id;
}

GrammarBurst extract_grammar_forced_burst(const TokenConstraint& constraint,
                                          uint32_t vocab_size,
                                          uint32_t* out,
                                          uint32_t max_k) {
  GrammarBurst burst{};
  if (out == nullptr || max_k == 0u) return burst;
  if (!constraint.active() || !constraint.drafts_are_forced()) return burst;

  constexpr uint32_t kMaxBurst = 64u;
  const uint32_t cap = std::min(max_k, kMaxBurst);
  uint32_t tmp[kMaxBurst]{};
  const uint32_t got = constraint.propose_drafts(tmp, cap);
  if (got == 0u || got > cap) return burst;
  for (uint32_t j = 0u; j < got; ++j) {
    if (tmp[j] >= vocab_size) return GrammarBurst{};
  }
  // Non-mutating legality check of the whole chain: a span the live grammar would refuse midway
  // is not a certain burst, it is a truncated guess.
  if (constraint.allowed_prefix(tmp, got) != got) return GrammarBurst{};

  for (uint32_t j = 0u; j < got; ++j) out[j] = tmp[j];
  burst.len = got;
  burst.certain = true;
  return burst;
}

uint32_t commit_grammar_burst(TokenConstraint& constraint,
                              const uint32_t* tokens,
                              uint32_t n) noexcept {
  if (tokens == nullptr || n == 0u) return 0u;
  uint32_t committed = 0u;
  for (uint32_t j = 0u; j < n; ++j) {
    if (!constraint.allows(tokens[j])) break;
    constraint.accept(tokens[j]);
    ++committed;
  }
  return committed;
}

}  // namespace arcjet::models::qwen4
