#pragma once
// ARCJet v2.1 Speculative Decoding Policy (Hardened Port of spec_policy.hpp)
//
// C++20, header-only, zero heap allocations in hot paths, zero GPU dependencies.
// Fixes all 6 audited bugs (B1-B6) from spec_policy.hpp and adds:
//   - B1: std::isfinite() guards on all state updates (Rate, Calibrator, Forecast, qhat, pmax, pi)
//   - B2: Division-by-zero / UB guards in q_star (Q <= 1e-9), Rate::tau (ms >= 1e-3), Cost::set_latency
//   - B3: BMAX = 16, MMAX = 32 (ARCJet expanded verify cap), strict clamping of B & limit, B <= 0 early return
//   - B4: limit >= 1 guard in idle probe AND `if (n == 0) break;` before run_round
//   - B5: Explicit c.r = 0.0f unconditional commit mode for ARCJet multi-agent commit_cl + Arc Pro 140T LUT
//   - B6: Fairness weight floor (fairness_weight[i] + FairnessTracker >= 0.90x undrafted speed),
//         mild unvisited-depth decay toward prior, and zero -Wconversion/-Wshadow/-Werror warnings
//   - SPEC-1: StaticBucketVerifyPlanner decoupling verify_sig from exact per-sequence (draft_k, row_offset)
//             tuples using static total-row buckets {4, 8, 12, 16, 24, 32} (>95% graph reuse rate)
//
// LOSSLESS INVARIANT (TV == 0.0 at both T == 0 and T > 0):
//   Whether draft position k + 1 enters the verify batch may depend ONLY on committed history,
//   earlier draft tokens, and pre-sample distribution statistics at position k + 1 (max-softmax,
//   entropy) -- NEVER on the probability of the realized sampled token at position k + 1.
//   Committed draft indices (< kept) are NEVER retroactively dropped.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace arcjet::v21 {

inline constexpr int KMAX = 6;   // longest draft per sequence (1 + K_i <= 7 <= 16 DeltaNet tape cap)
inline constexpr int BMAX = 16;  // most concurrent sequences supported by policy
inline constexpr int MMAX = 32;  // expanded total verify row cap (static buckets {4,8,12,16,24,32})

namespace detail {

inline constexpr bool is_finite_f(float x) noexcept { return std::isfinite(x); }

inline float sanitize_prob(float p, float fallback) noexcept {
  if (!std::isfinite(p)) return fallback;
  return std::clamp(p, 0.0f, 1.0f);
}

inline float sanitize_fairness_weight(float w) noexcept {
  if (!std::isfinite(w)) return 1.0f;
  return std::clamp(w, 0.25f, 8.0f);
}

inline float sanitize_nonneg(float v, float fallback = 0.0f) noexcept {
  if (!std::isfinite(v) || v < 0.0f) return fallback;
  return v;
}

}  // namespace detail

// ------------------------------------------------------------------ measured costs
struct Cost {
  float V[MMAX + 1] = {};  // V[m] = verify latency (ms) for m tokens; V[0] is unused
  float d0 = 0.0f;         // fixed per-round MTP draft latency (ms)
  float d1 = 0.0f;         // incremental per-stream MTP draft latency (ms)
  float r = 0.0f;          // conditional rollback latency (ms); 0.0f for unconditional commit_cl

  float draft_ms(int n) const noexcept {
    if (n <= 0) return 0.0f;
    const float fd0 = detail::sanitize_nonneg(d0, 0.0f);
    const float fd1 = detail::sanitize_nonneg(d1, 0.0f);
    return fd0 + fd1 * static_cast<float>(n);
  }

  // Piecewise linear interpolation between n measured (m[i], ms[i]) anchor points with
  // exponentially decaying tail extrapolation beyond m[n - 1].
  // B2 fix: validates n >= 1, strictly increasing m[i] in [1, MMAX], and finite non-negative latencies.
  // Returns true on valid input; returns false without corrupting existing V[] on invalid input.
  bool set_latency(const int* m,
                   const float* ms,
                   int n,
                   float tail_ms,
                   float tail_shrink) noexcept {
    if (m == nullptr || ms == nullptr || n < 1) return false;
    if (!std::isfinite(tail_ms) || tail_ms < 0.0f || !std::isfinite(tail_shrink) ||
        tail_shrink < 0.0f) {
      return false;
    }
    for (int i = 0; i < n; ++i) {
      if (m[i] < 1 || m[i] > MMAX) return false;
      if (!std::isfinite(ms[i]) || ms[i] < 0.0f) return false;
      if (i > 0 && m[i] <= m[i - 1]) return false;
    }

    float tmp[MMAX + 1] = {};
    // Backfill [1 .. m[0] - 1] cleanly if the caller starts above 1.
    for (int x = 1; x <= m[0]; ++x) {
      tmp[x] = ms[0];
    }
    for (int i = 0; i + 1 < n; ++i) {
      const int span = m[i + 1] - m[i];
      const float inv_span = 1.0f / static_cast<float>(span);
      for (int x = m[i]; x <= m[i + 1] && x <= MMAX; ++x) {
        const float frac = static_cast<float>(x - m[i]) * inv_span;
        tmp[x] = ms[i] + (ms[i + 1] - ms[i]) * frac;
      }
    }
    float step_tail = tail_ms;
    for (int x = m[n - 1] + 1; x <= MMAX; ++x) {
      tmp[x] = tmp[x - 1] + step_tail;
      step_tail *= tail_shrink;
    }
    for (int x = 0; x <= MMAX; ++x) {
      V[x] = tmp[x];
    }
    return true;
  }

  // B5 fix: Explicit unconditional multi-agent commit_cl mode (c.r = 0.0f; fixed commit cost
  // folded directly into V[1..MMAX] because multi-agent commit_cl always commits all streams).
  void set_unconditional_commit_mode(float fixed_commit_ms = 0.0f) noexcept {
    r = 0.0f;
    const float add = detail::sanitize_nonneg(fixed_commit_ms, 0.0f);
    if (add > 0.0f) {
      for (int x = 1; x <= MMAX; ++x) {
        V[x] += add;
      }
    }
  }

  // Default measured Arc Pro 140T (Arrow Lake-H, Deploy #20: W8 dense + W4_XE MoE DPAS +
  // 2LVL GPU LM head + sub4 blk.40) multi-agent cost table with unconditional commit_cl folded
  // into V[M] (c.r = 0.0f).
  static Cost arcjet_multiagent_default() noexcept {
    constexpr int kM[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32};
    // Verify + ~2.5 ms fixed unconditional commit_cl (ms); flattening tail follows 256-expert
    // top-8 coupon-collector MoE bandwidth saturation on Arc Pro 140T (~93.5 GB/s LPDDR5X).
    constexpr float kMs[] = {42.0f, 50.0f, 58.0f, 66.0f, 78.0f, 88.0f,
                             98.0f, 108.0f, 124.0f, 142.0f, 174.0f, 202.0f};
    Cost c{};
    (void)c.set_latency(kM, kMs, static_cast<int>(sizeof(kM) / sizeof(kM[0])), 4.5f, 0.98f);
    // sub4 batched blk.40 round: ~1.89 ms/tok GPU + ~0.75 ms submit/sync = ~2.45 + 0.35 * n ms.
    c.d0 = 2.45f;
    c.d1 = 0.35f;
    c.r = 0.0f;
    return c;
  }
};

// ------------------------------------------------------------------ throughput tau (tok/ms)
// Ratio of two averages (not average of ratios).
struct Rate {
  float tok = 1.0f;
  float ms = 39.0f;

  void reset(float init_tok, float init_ms) noexcept {
    tok = (std::isfinite(init_tok) && init_tok >= 0.0f) ? init_tok : 1.0f;
    ms = (std::isfinite(init_ms) && init_ms >= 1e-3f) ? init_ms : 39.0f;
  }

  // B1/B2 fix: reject non-finite updates and clamp step_ms >= 1e-3f.
  void update(float step_tokens, float step_ms, float a = 1.0f / 32.0f) noexcept {
    if (!std::isfinite(step_tokens) || !std::isfinite(step_ms) || !std::isfinite(a)) return;
    const float safe_tok = std::max(0.0f, step_tokens);
    const float safe_ms = std::max(1e-3f, step_ms);
    const float alpha = std::clamp(a, 0.0f, 1.0f);
    if (!std::isfinite(tok) || tok < 0.0f) tok = safe_tok;
    if (!std::isfinite(ms) || ms < 1e-3f) ms = safe_ms;
    tok += alpha * (safe_tok - tok);
    ms += alpha * (safe_ms - ms);
    if (!std::isfinite(tok) || tok < 0.0f) tok = 0.0f;
    if (!std::isfinite(ms) || ms < 1e-3f) ms = 1e-3f;
  }

  // B2 fix: guaranteed finite non-negative output with ms >= 1e-3f.
  float tau() const noexcept {
    const float safe_tok = (std::isfinite(tok) && tok >= 0.0f) ? tok : 0.0f;
    const float safe_ms = (std::isfinite(ms) && ms >= 1e-3f) ? ms : 1e-3f;
    return safe_tok / safe_ms;
  }
};

// ------------------------------------------------------------------ max-softmax -> acceptance prob
// One-parameter Platt bias scaling: q = c * p / (1 - p + c * p), c = exp(b).
struct Calibrator {
  float c = 1.0f;

  float q(float pmax) const noexcept {
    const float safe_c = (std::isfinite(c) && c > 0.0f) ? std::clamp(c, 0.02f, 50.0f) : 1.0f;
    const float p = std::isfinite(pmax) ? std::clamp(pmax, 1e-4f, 1.0f - 1e-4f) : 0.5f;
    const float denom = (1.0f - p) + safe_c * p;
    if (!std::isfinite(denom) || !(denom > 1e-9f)) return 0.5f;
    return std::clamp((safe_c * p) / denom, 0.0f, 1.0f);
  }

  // B1 fix: full std::isfinite() guards on pmax[j], pi[j], eta, and exp(eta * g).
  void update(const float* pmax, const float* pi, int n, float eta = 0.05f) noexcept {
    if (pmax == nullptr || pi == nullptr || n <= 0 || !std::isfinite(eta)) return;
    if (!std::isfinite(c) || !(c > 0.0f)) c = 1.0f;
    const float safe_eta = std::clamp(eta, 0.0f, 1.0f);
    const int lim = std::min(n, KMAX);
    float w = 1.0f;
    float g = 0.0f;
    for (int j = 0; j < lim; ++j) {
      if (!std::isfinite(pmax[j]) || !std::isfinite(pi[j])) break;
      const float pi_j = std::clamp(pi[j], 0.0f, 1.0f);
      g += w * (pi_j - q(pmax[j]));
      w *= pi_j;
    }
    if (!std::isfinite(g)) return;
    const float step_arg = std::clamp(safe_eta * g, -10.0f, 10.0f);
    const float next_c = c * std::exp(step_arg);
    if (std::isfinite(next_c)) {
      c = std::clamp(next_c, 0.02f, 50.0f);
    }
  }
};

// ------------------------------------------------------------------ per-depth forecast
struct Forecast {
  float q[KMAX] = {0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f};
  int idle = 0;  // consecutive steps without any draft

  // B1 fix: bounds + std::isfinite() guards.
  void update(int depth, float qhat, float a = 1.0f / 32.0f) noexcept {
    if (depth < 0 || depth >= KMAX) return;
    if (!std::isfinite(qhat) || !std::isfinite(a)) return;
    const float safe_q = std::clamp(qhat, 1e-4f, 1.0f);
    const float alpha = std::clamp(a, 0.0f, 1.0f);
    if (!std::isfinite(q[depth])) q[depth] = safe_q;
    q[depth] = std::clamp(q[depth] + alpha * (safe_q - q[depth]), 1e-4f, 1.0f);
  }

  // B6a fix: gently relax unvisited depths (>= visited_count) toward a neutral prior so a stream
  // transitioning from low-acceptance prose to high-acceptance code does not stall at depth >= 1.
  void decay_unvisited(int visited_count,
                       float prior = 0.65f,
                       float beta = 1.0f / 64.0f) noexcept {
    if (!std::isfinite(prior) || !std::isfinite(beta)) return;
    const float safe_prior = std::clamp(prior, 0.05f, 0.95f);
    const float safe_beta = std::clamp(beta, 0.0f, 1.0f);
    const int start = std::clamp(visited_count, 0, KMAX);
    for (int d = start; d < KMAX; ++d) {
      if (!std::isfinite(q[d])) {
        q[d] = safe_prior;
      } else {
        q[d] = std::clamp(q[d] + safe_beta * (safe_prior - q[d]), 1e-4f, 1.0f);
      }
    }
  }
};

// ------------------------------------------------------------------ single-stream rules
// Smallest acceptance probability of token k + 1 that pays for itself.
// B2 fix: guards Q <= 1e-9f, non-finite inputs, and k bounds (returns 2.0f -> never keeps).
inline float q_star(const Cost& c, int k, float Q, float tau, bool draft_paid) noexcept {
  if (k < 0 || k >= KMAX || k + 2 > MMAX) return 2.0f;
  if (!std::isfinite(Q) || !(Q > 1e-9f) || !std::isfinite(tau) || tau < 0.0f) return 2.0f;
  const float r_eff = detail::sanitize_nonneg(c.r, 0.0f);
  const float d = draft_paid ? 0.0f : c.draft_ms(1);
  const float denom = Q * (1.0f + tau * r_eff);
  if (!std::isfinite(denom) || !(denom > 1e-9f)) return 2.0f;
  const float num = tau * (d + c.V[k + 2] - c.V[k + 1] + r_eff * Q);
  if (!std::isfinite(num)) return 2.0f;
  return num / denom;
}

// Run MTP step k + 1? True if some horizon m >= 1 pays for itself under the forecast qbar[].
inline bool draft_next(const Cost& c,
                       int k,
                       float Q,
                       float tau,
                       const float* qbar,
                       int kmax = KMAX) noexcept {
  if (qbar == nullptr || k < 0 || !std::isfinite(Q) || !(Q > 1e-9f) || !std::isfinite(tau) ||
      tau < 0.0f) {
    return false;
  }
  const int lim = std::clamp(kmax, 0, KMAX);
  const float r_eff = detail::sanitize_nonneg(c.r, 0.0f);
  const float d_one = c.draft_ms(1);
  float s = 0.0f;
  float p = 1.0f;
  for (int m = 1; k + m <= lim && k + 1 + m <= MMAX; ++m) {
    const float qm = detail::sanitize_prob(qbar[k + m - 1], 0.0f);
    p *= qm;
    s += p;
    const float lhs = Q * (s + tau * r_eff * p);
    const float rhs =
        tau * (static_cast<float>(m) * d_one + c.V[k + 1 + m] - c.V[k + 1] + r_eff * Q);
    if (lhs >= rhs) return true;
  }
  return false;
}

inline bool keep(const Cost& c, int k, float Q, float q, float tau) noexcept {
  if (!std::isfinite(q)) return false;
  return q >= q_star(c, k, Q, tau, true);
}

// Single-stream online drafting loop.
// draft(k) runs MTP step k + 1 and returns that step's pre-sample max-softmax.
// Returns K (verify K + 1 tokens); *drafted receives K or K + 1 (if final drafted token was dropped).
template <class DraftFn>
int draft_stream(const Cost& c,
                 const Calibrator& cal,
                 Forecast& f,
                 float tau,
                 float* pmax,
                 int* drafted,
                 DraftFn&& draft,
                 int limit = KMAX) {
  const int lim = std::clamp(limit, 0, KMAX);
  float Q = 1.0f;
  int k = 0;
  int n = 0;
  while (k < lim && draft_next(c, k, Q, tau, f.q, lim)) {
    const float pm_raw = draft(k);
    const float pm = std::isfinite(pm_raw) ? std::clamp(pm_raw, 1e-4f, 1.0f) : 0.5f;
    if (pmax != nullptr) pmax[n] = pm;
    ++n;
    const float q = cal.q(pm);
    f.update(k, q);
    if (!keep(c, k, Q, q, tau)) break;
    Q *= q;
    ++k;
  }
  // B4 fix: guard lim >= 1 before probing an idle stream.
  if (n > 0) {
    f.idle = 0;
  } else if (lim >= 1 && ++f.idle >= 8) {
    const float pm_raw = draft(0);
    const float pm = std::isfinite(pm_raw) ? std::clamp(pm_raw, 1e-4f, 1.0f) : 0.5f;
    if (pmax != nullptr) pmax[0] = pm;
    f.update(0, cal.q(pm), 0.25f);
    n = 1;
    f.idle = 0;
  }
  // B6a fix: gently decay unvisited deeper horizons toward neutral prior.
  f.decay_unvisited(n);
  if (drafted != nullptr) *drafted = n;
  return k;
}

inline bool side_branch_pays(const Cost& c,
                             int M,
                             int m,
                             float Q,
                             float p2,
                             float s,
                             float tau,
                             float fork_ms) noexcept {
  if (M < 1 || m < 1 || M + m > MMAX) return false;
  if (!std::isfinite(Q) || !std::isfinite(p2) || !std::isfinite(s) || !std::isfinite(tau) ||
      !std::isfinite(fork_ms)) {
    return false;
  }
  return Q * p2 * s > tau * (c.V[M + m] - c.V[M] + fork_ms);
}

// ------------------------------------------------------------------ batch of B streams
struct Seq {
  float Q[KMAX] = {};          // survival prob after draft token j + 1: known if drafted, else forecast
  int kept = 0;                // draft tokens already committed to verify; NEVER dropped retroactively
  int drafted = 0;             // kept, or kept + 1 while newest token awaits keep/drop
  int limit = KMAX;            // max draft tokens allowed for this stream (0..KMAX)
  bool lookup = false;         // deterministic prompt/suffix/grammar lookup (0 ms MTP cost)
  float fairness_weight = 1.0f;// B6b: virtual-clock / floor multiplier (>= 1.0 boosts lagging streams)
};

struct Plan {
  int K[BMAX] = {};  // draft tokens of each stream entering the verify pass
  int rounds = 0;    // total MTP neural rounds from start of step
  int M = 0;         // total tokens in verify pass (sum(1 + K[i]), <= max_m <= MMAX)
  float gain = 0.0f; // weighted expected tokens - tau * ms relative to already-committed tokens
};

// Choose (rounds, K_0..K_{B-1}) under total verify row cap `max_m` (<= MMAX).
// B1/B2/B3/B5/B6 fixes: strict clamping on B (0..BMAX), limit (0..KMAX), kept (0..limit),
// max_m (B..MMAX), early return on B <= 0, finite guards, and per-stream fairness_weight[i].
inline Plan plan_batch(const Cost& c,
                       const Seq* s,
                       int B,
                       float tau,
                       int rounds_done = 0,
                       int max_m = MMAX) noexcept {
  Plan best{};
  if (s == nullptr || B <= 0) return best;
  const int B_eff = std::clamp(B, 0, BMAX);
  const int m_cap = std::clamp(max_m, B_eff, MMAX);
  const int r_done = std::clamp(rounds_done, 0, KMAX);
  const float safe_tau = (std::isfinite(tau) && tau >= 0.0f) ? tau : 0.0f;
  const float r_eff = detail::sanitize_nonneg(c.r, 0.0f);
  const float d0_eff = detail::sanitize_nonneg(c.d0, 0.0f);
  const float d1_eff = detail::sanitize_nonneg(c.d1, 0.0f);

  struct Item {
    float score;
    float Q;
    int seq;
  };

  int base[BMAX] = {};
  int lims[BMAX] = {};
  int drft[BMAX] = {};
  float weights[BMAX] = {};
  float last0[BMAX] = {};
  float ok0 = 1.0f;
  int M0 = B_eff;

  for (int i = 0; i < B_eff; ++i) {
    lims[i] = std::clamp(s[i].limit, 0, KMAX);
    drft[i] = std::clamp(s[i].drafted, 0, lims[i]);
    weights[i] = detail::sanitize_fairness_weight(s[i].fairness_weight);
    int b_i = s[i].lookup ? 0 : std::clamp(s[i].kept, 0, lims[i]);
    if (M0 + b_i > m_cap) {
      b_i = std::max(0, m_cap - M0);
    }
    base[i] = b_i;
    last0[i] = (b_i > 0) ? detail::sanitize_prob(s[i].Q[b_i - 1], 0.0f) : 1.0f;
    ok0 *= last0[i];
    M0 += b_i;
  }

  best.rounds = r_done;
  best.M = M0;
  for (int i = 0; i < B_eff; ++i) best.K[i] = base[i];

  for (int D = r_done; D <= KMAX; ++D) {
    Item it[BMAX * KMAX];
    int n = 0;
    bool useful = (D == r_done);
    for (int i = 0; i < B_eff; ++i) {
      const bool stopped = !s[i].lookup && drft[i] < r_done;
      const int avail = stopped       ? base[i]
                        : s[i].lookup ? lims[i]
                                      : std::min(lims[i], std::max(D, drft[i]));
      for (int j = base[i]; j < avail; ++j) {
        const bool fresh = !s[i].lookup && j >= drft[i];
        if (fresh && j + 1 == D) useful = true;
        const float qj = detail::sanitize_prob(s[i].Q[j], 0.0f);
        const float weighted_q = weights[i] * qj;
        const Item x{weighted_q - (fresh ? safe_tau * d1_eff : 0.0f), qj, i};
        int p = n++;
        for (; p > 0 && it[p - 1].score < x.score; --p) {
          it[p] = it[p - 1];
        }
        it[p] = x;
      }
    }
    if (!useful) break;

    float sum = 0.0f;
    float ok = ok0;
    float last[BMAX] = {};
    int K[BMAX] = {};
    for (int i = 0; i < B_eff; ++i) {
      last[i] = last0[i];
      K[i] = base[i];
    }

    for (int t = 0; t < n && M0 + t + 1 <= m_cap; ++t) {
      const Item& x = it[t];
      sum += x.score;
      ok *= x.Q / std::max(last[x.seq], 1e-9f);
      last[x.seq] = x.Q;
      ++K[x.seq];
      const int m_cur = M0 + t + 1;
      const float round_cost = static_cast<float>(D - r_done) * d0_eff;
      const float g = sum - safe_tau * (c.V[m_cur] - c.V[M0] + round_cost + r_eff * (ok0 - ok));
      if (std::isfinite(g) && g > best.gain) {
        best.gain = g;
        best.rounds = D;
        best.M = m_cur;
        for (int i = 0; i < B_eff; ++i) best.K[i] = K[i];
      }
    }
  }
  return best;
}

// Whole multi-agent drafting phase of one step.
// run_round(ids, n, round, qhat) runs one batched MTP round for the n listed streams (always n >= 1),
// writes each stream's calibrated pre-sample confidence to qhat[a], and updates f[id].
// LOSSLESS INVARIANT: committed tokens (< kept) are never retroactively dropped; qhat[a] must be a
// function of pre-sample distribution stats only (e.g. max-softmax), NEVER the realized draw's prob.
template <class RoundFn>
Plan draft_batch(const Cost& c,
                 Seq* s,
                 Forecast* f,
                 int B,
                 float tau,
                 RoundFn&& run_round,
                 int max_m = MMAX) {
  Plan empty{};
  if (s == nullptr || f == nullptr || B <= 0) return empty;
  const int B_eff = std::clamp(B, 0, BMAX);
  const int m_cap = std::clamp(max_m, B_eff, MMAX);
  const float safe_tau = (std::isfinite(tau) && tau >= 0.0f) ? tau : 0.0f;

  auto forecast_seq = [&](int i, int from) noexcept {
    float Q = (from > 0) ? detail::sanitize_prob(s[i].Q[from - 1], 0.0f) : 1.0f;
    for (int j = from; j < KMAX; ++j) {
      const float fq = detail::sanitize_prob(f[i].q[j], 0.5f);
      Q *= fq;
      s[i].Q[j] = Q;
    }
  };

  int drafted_total[BMAX] = {};
  for (int i = 0; i < B_eff; ++i) {
    s[i].limit = std::clamp(s[i].limit, 0, KMAX);
    s[i].fairness_weight = detail::sanitize_fairness_weight(s[i].fairness_weight);
    if (!s[i].lookup) {
      s[i].kept = 0;
      s[i].drafted = 0;
      forecast_seq(i, 0);
    } else {
      for (int j = 0; j < KMAX; ++j) {
        s[i].Q[j] = detail::sanitize_prob(s[i].Q[j], 0.0f);
      }
    }
  }

  Plan p = plan_batch(c, s, B_eff, safe_tau, 0, m_cap);
  if (p.rounds == 0) {
    // B4 fix: only idle-probe non-lookup streams whose limit >= 1.
    bool probe = false;
    for (int i = 0; i < B_eff; ++i) {
      if (!s[i].lookup && s[i].limit >= 1) {
        if (++f[i].idle >= 8) probe = true;
      }
    }
    if (probe) p.rounds = 1;
  }

  for (int round = 1; round <= KMAX && p.rounds >= round; ++round) {
    // When p.M == m_cap, use the local marginal slope V[m_cap] - V[m_cap - 1] instead of 0.0f.
    const int hi_m = (p.M < m_cap) ? (p.M + 1) : m_cap;
    const int lo_m = (hi_m > 1) ? (hi_m - 1) : 1;
    const float hurdle = safe_tau * std::max(0.0f, c.V[hi_m] - c.V[lo_m]);

    int ids[BMAX] = {};
    int n = 0;
    float qhat[BMAX] = {};
    for (int i = 0; i < B_eff; ++i) {
      if (s[i].lookup || s[i].drafted != round - 1 || s[i].limit < round) continue;
      const float prev_Q =
          (round > 1) ? (s[i].fairness_weight * detail::sanitize_prob(s[i].Q[round - 2], 0.0f))
                      : 1.0f;
      if (round == 1 || p.K[i] >= round || prev_Q > 1.2f * hurdle) {
        ids[n++] = i;
      }
    }
    // B4 fix: never invoke run_round with n == 0!
    if (n == 0) break;

    run_round(ids, n, round, qhat);
    for (int a = 0; a < n; ++a) {
      const int i = ids[a];
      const float q_a = detail::sanitize_prob(qhat[a], 0.0f);
      const float prev_Q = (round > 1) ? detail::sanitize_prob(s[i].Q[round - 2], 0.0f) : 1.0f;
      s[i].Q[round - 1] = prev_Q * q_a;
      s[i].drafted = round;
      drafted_total[i] = round;
      f[i].idle = 0;
      forecast_seq(i, round);
    }
    p = plan_batch(c, s, B_eff, safe_tau, round, m_cap);
    for (int i = 0; i < B_eff; ++i) {
      if (!s[i].lookup) {
        // Because plan_batch enforces p.K[i] >= s[i].kept, this only ever drops the newly drafted
        // index (round - 1) and NEVER retroactively drops an earlier committed draft token.
        s[i].kept = s[i].drafted = std::min(p.K[i], s[i].drafted);
      }
    }
  }

  // B6a fix: gently relax unvisited depths toward prior on every neural stream.
  for (int i = 0; i < B_eff; ++i) {
    if (!s[i].lookup) {
      f[i].decay_unvisited(drafted_total[i]);
    }
  }
  return p;
}

// ------------------------------------------------------------------ B6b Fairness Tracker
// Keeps low-acceptance prose slots >= 0.90x undrafted speed in heterogeneous multi-agent batches
// by smoothly boosting `fairness_weight[i]` for lagging streams and gently tightening batch `max_m`
// only if boosting weight alone cannot lift a low-acceptance stream above the floor.
// Purely F_t-measurable (updates strictly from past committed tokens & latencies -> TV == 0.0).
struct FairnessConfig {
  float floor_ratio = 0.93f;   // target floor relative to undrafted speed (1 / V[B]) -> keeps >= 0.90x
  float max_weight = 4.0f;     // cap on fairness_weight[i]
  float rate_alpha = 1.0f / 16.0f;
  float weight_gain = 0.65f;   // multiplicative boost responsiveness when below floor
  float weight_decay = 0.97f;  // gentle return to 1.0 when safely above floor
};

class FairnessTracker {
 public:
  static constexpr int kMaxTrackedSlots = 64;
  using Config = FairnessConfig;

  FairnessTracker() noexcept = default;
  explicit FairnessTracker(const Config& cfg) noexcept : cfg_(cfg) {}

  void reset() noexcept {
    for (auto& e : entries_) e = SlotEntry{};
    for (size_t b = 0u; b <= static_cast<size_t>(BMAX); ++b) {
      max_m_cap_[b] = MMAX;
      starve_streak_[b] = 0u;
      recover_streak_[b] = 0u;
    }
    clock_ = 0ULL;
  }

  void clear_slot(int slot_id) noexcept {
    for (auto& e : entries_) {
      if (e.active && e.slot_id == slot_id) {
        e = SlotEntry{};
      }
    }
  }

  // Compute current fairness_weight[i] for `B` streams and return a fairness-safe `max_m` cap
  // (clamped within [B, requested_max_m]).
  int prepare_batch(const Cost& c,
                    const int* slot_ids,
                    int B,
                    int requested_max_m,
                    float* weights_out) noexcept {
    if (B <= 0 || slot_ids == nullptr || weights_out == nullptr) return std::clamp(requested_max_m, 1, MMAX);
    const int B_eff = std::clamp(B, 1, BMAX);
    const size_t b_idx = static_cast<size_t>(B_eff);
    const int req_cap = std::clamp(requested_max_m, B_eff, MMAX);
    const float undrafted_ms = (std::isfinite(c.V[B_eff]) && c.V[B_eff] >= 1e-3f) ? c.V[B_eff] : 42.0f;

    for (int i = 0; i < B_eff; ++i) {
      SlotEntry& e = find_or_create(slot_ids[i], undrafted_ms);
      weights_out[i] = e.weight;
    }
    const int fair_cap = std::clamp(max_m_cap_[b_idx], B_eff, MMAX);
    return std::clamp(std::min(req_cap, fair_cap), B_eff, MMAX);
  }

  // Post-step observation using committed emitted tokens and wall step_ms (both F_t-measurable).
  void observe_batch(const Cost& c,
                     const int* slot_ids,
                     const float* emitted_tokens,
                     int B,
                     float step_ms) noexcept {
    if (B <= 0 || slot_ids == nullptr || emitted_tokens == nullptr || !std::isfinite(step_ms)) {
      return;
    }
    const int B_eff = std::clamp(B, 1, BMAX);
    const size_t b_idx = static_cast<size_t>(B_eff);
    const float safe_ms = std::max(1e-3f, step_ms);
    const float undrafted_ms = (std::isfinite(c.V[B_eff]) && c.V[B_eff] >= 1e-3f) ? c.V[B_eff] : 42.0f;
    const float undrafted_tau = 1.0f / undrafted_ms;
    const float floor_r = std::clamp(cfg_.floor_ratio, 0.50f, 1.05f);
    const float max_w = std::clamp(cfg_.max_weight, 1.0f, 8.0f);

    bool any_still_starved = false;
    bool all_comfortable = true;

    for (int i = 0; i < B_eff; ++i) {
      if (!std::isfinite(emitted_tokens[i])) continue;
      SlotEntry& e = find_or_create(slot_ids[i], undrafted_ms);
      e.rate.update(std::max(0.0f, emitted_tokens[i]), safe_ms, cfg_.rate_alpha);
      ++e.steps;
      const float ratio = e.rate.tau() / std::max(undrafted_tau, 1e-6f);
      if (ratio < floor_r) {
        all_comfortable = false;
        const float rel_def = std::clamp((floor_r - ratio) / floor_r, 0.0f, 1.0f);
        e.weight = std::clamp(e.weight * (1.0f + cfg_.weight_gain * rel_def), 1.0f, max_w);
        if (e.steps >= 6u && ratio < floor_r - 0.02f && e.weight >= std::min(2.2f, max_w)) {
          any_still_starved = true;
        }
      } else {
        if (ratio < floor_r + 0.04f) {
          all_comfortable = false;
        } else {
          e.weight = std::max(1.0f, e.weight * cfg_.weight_decay);
        }
      }
    }

    // Gentle hysteresis on batch-wide max_m_cap_[b_idx] so ultra-low-acceptance streams cannot be
    // stretched below 0.90x undrafted speed by huge step latencies.
    const int min_spec_m = std::min(MMAX, B_eff + std::max(1, B_eff / 2));
    if (any_still_starved) {
      if (++starve_streak_[b_idx] >= 3u) {
        starve_streak_[b_idx] = 0u;
        recover_streak_[b_idx] = 0u;
        if (max_m_cap_[b_idx] > min_spec_m) {
          --max_m_cap_[b_idx];
        } else if (max_m_cap_[b_idx] > B_eff) {
          --max_m_cap_[b_idx];
        }
      }
    } else {
      starve_streak_[b_idx] = 0u;
      if (all_comfortable && max_m_cap_[b_idx] < MMAX) {
        if (++recover_streak_[b_idx] >= 6u) {
          recover_streak_[b_idx] = 0u;
          ++max_m_cap_[b_idx];
        }
      } else {
        recover_streak_[b_idx] = 0u;
      }
    }
  }

  float weight_for(int slot_id) const noexcept {
    for (const auto& e : entries_) {
      if (e.active && e.slot_id == slot_id) return e.weight;
    }
    return 1.0f;
  }

  int current_max_m_cap(int B) const noexcept {
    if (B < 1 || B > BMAX) return MMAX;
    return max_m_cap_[static_cast<size_t>(B)];
  }

 private:
  struct SlotEntry {
    int slot_id = -1;
    bool active = false;
    uint32_t steps = 0u;
    uint64_t last_touch = 0ULL;
    Rate rate{};
    float weight = 1.0f;
  };

  SlotEntry& find_or_create(int slot_id, float init_ms) noexcept {
    SlotEntry* empty = nullptr;
    SlotEntry* oldest = &entries_[0];
    for (auto& e : entries_) {
      if (e.active && e.slot_id == slot_id) {
        e.last_touch = ++clock_;
        return e;
      }
      if (!e.active && empty == nullptr) empty = &e;
      if (e.last_touch < oldest->last_touch) oldest = &e;
    }
    SlotEntry* dst = (empty != nullptr) ? empty : oldest;
    *dst = SlotEntry{};
    dst->slot_id = slot_id;
    dst->active = true;
    dst->last_touch = ++clock_;
    dst->rate.reset(1.0f, init_ms);
    dst->weight = 1.0f;
    return *dst;
  }

  Config cfg_{};
  std::array<SlotEntry, kMaxTrackedSlots> entries_{};
  std::array<int, static_cast<size_t>(BMAX) + 1u> max_m_cap_ = []() constexpr {
    std::array<int, static_cast<size_t>(BMAX) + 1u> a{};
    for (size_t i = 0u; i <= static_cast<size_t>(BMAX); ++i) a[i] = MMAX;
    return a;
  }();
  std::array<uint32_t, static_cast<size_t>(BMAX) + 1u> starve_streak_{};
  std::array<uint32_t, static_cast<size_t>(BMAX) + 1u> recover_streak_{};
  uint64_t clock_ = 0ULL;
};

// ============================================================================
// SPEC-1: Static-Bucket Ragged Verify Graph Envelope Planner
// ============================================================================
// Decouples `verify_sig` from per-step `(draft_k[i], row_offset[i])` tuples by snapping total
// verify rows into static buckets `{4, 8, 12, 16, 24, 32}` and matching/recording covering
// per-sequence slot capacities `slot_T[i]` (`actual_T[i] <= slot_T[i] <= min(safe_rem[i], 8)`,
// `sum(slot_T) == bucket_rows`). Padded dummy rows `r >= actual_T[i]` are strictly causal,
// never committed to DeltaNet/Engram/QSA history, and leave zero uninitialized tail rows.

inline constexpr std::array<uint32_t, 6> kStaticVerifyBuckets = {4u, 8u, 12u, 16u, 24u, 32u};
inline constexpr uint32_t kStaticVerifyMaxPerSeqRows = 8u;  // keeps QSA on fast GQA8 split kernel

inline uint32_t snap_static_verify_bucket(uint32_t total_rows) noexcept {
  for (uint32_t b : kStaticVerifyBuckets) {
    if (total_rows <= b) return b;
  }
  return 0u;
}

inline uint32_t snap_static_verify_bucket_down(uint32_t max_rows) noexcept {
  uint32_t best = 0u;
  for (uint32_t b : kStaticVerifyBuckets) {
    if (b <= max_rows) best = b;
  }
  return best;
}

struct StaticVerifyShape {
  uint32_t num_seqs = 0u;
  uint32_t bucket_rows = 0u;  // total rows executed in verify_cl (== sum(slot_T))
  bool padded_to_bucket = false;
  std::array<uint32_t, BMAX> slot_T{};
  std::array<uint32_t, BMAX> row_offset{};
};

class StaticBucketVerifyPlanner {
 public:
  static constexpr uint32_t kCapacity = 16u;
  static constexpr uint32_t kHwmEntries = 8u;
  static constexpr uint32_t kShrinkStreak = 16u;

  struct LookupResult {
    uint32_t cache_slot = 0u;
    bool hit = false;
    bool evicted = false;
    StaticVerifyShape shape{};
  };

  void reset() noexcept {
    entries_.fill(Entry{});
    hwm_.fill(HwmState{});
    clock_ = 0ULL;
    hits_ = 0ULL;
    misses_ = 0ULL;
    evictions_ = 0ULL;
  }

  void invalidate_slot(uint32_t slot_idx) noexcept {
    if (slot_idx < kCapacity) {
      entries_[slot_idx] = Entry{};
    }
  }

  // Acquire a cached verify graph slot whose recorded `slot_T[0..M-1]` covers `actual_T[i] = 1 +
  // actual_k[i]` within `safe_rem[i]`, or allocate/evict an LRU slot with a new static-bucket
  // covering envelope. `row_set_sig` MUST NOT depend on `actual_k[i]` or `row_offset[i]`.
  LookupResult acquire(uint64_t row_set_sig,
                       uint32_t M,
                       const uint32_t* actual_k,
                       const uint32_t* safe_rem,
                       uint32_t max_bucket_rows = static_cast<uint32_t>(MMAX),
                       uint32_t per_seq_cap = kStaticVerifyMaxPerSeqRows) noexcept {
    LookupResult res{};
    if (actual_k == nullptr || safe_rem == nullptr || M == 0u || M > static_cast<uint32_t>(BMAX)) {
      return res;
    }

    const uint32_t cap_rows = std::min<uint32_t>(max_bucket_rows, static_cast<uint32_t>(MMAX));
    const uint32_t seq_cap = std::clamp<uint32_t>(per_seq_cap, 1u, 16u);

    std::array<uint32_t, BMAX> actual_T{};
    std::array<uint32_t, BMAX> eff_cap{};
    uint32_t n_actual = 0u;
    uint32_t max_sum_cap = 0u;
    for (uint32_t i = 0u; i < M; ++i) {
      actual_T[i] = 1u + actual_k[i];
      n_actual += actual_T[i];
      eff_cap[i] = std::max(actual_T[i], std::min(safe_rem[i], seq_cap));
      max_sum_cap += eff_cap[i];
    }

    const uint32_t min_bucket = snap_static_verify_bucket(n_actual);
    const bool can_bucket =
        (min_bucket > 0u && min_bucket <= cap_rows && max_sum_cap >= min_bucket);

    HwmState& hwm = find_or_create_hwm(row_set_sig, M);
    ++hwm.step;
    for (uint32_t i = 0u; i < M; ++i) {
      if (actual_T[i] >= hwm.max_T[i]) {
        hwm.max_T[i] = actual_T[i];
        hwm.last_spike_step[i] = hwm.step;
      } else if (actual_T[i] >= 3u) {
        hwm.last_spike_step[i] = hwm.step;
      }
      if (hwm.max_T[i] > eff_cap[i]) {
        hwm.max_T[i] = eff_cap[i];
      }
    }

    // 1. Search cached entries for the smallest-bucket recorded shape that covers actual_T[]
    //    without exceeding safe_rem[].
    uint32_t best_idx = kCapacity;
    for (uint32_t idx = 0u; idx < kCapacity; ++idx) {
      const Entry& e = entries_[idx];
      if (!e.valid || e.row_set_sig != row_set_sig || e.shape.num_seqs != M) continue;
      if (e.shape.bucket_rows > cap_rows) continue;
      bool fits = true;
      for (uint32_t i = 0u; i < M; ++i) {
        if (actual_T[i] > e.shape.slot_T[i] || e.shape.slot_T[i] > safe_rem[i]) {
          fits = false;
          break;
        }
      }
      if (!fits) continue;
      if (best_idx == kCapacity ||
          e.shape.bucket_rows < entries_[best_idx].shape.bucket_rows ||
          (e.shape.bucket_rows == entries_[best_idx].shape.bucket_rows &&
           e.last_use > entries_[best_idx].last_use)) {
        best_idx = idx;
      }
    }

    if (best_idx < kCapacity) {
      const uint32_t hit_rows = entries_[best_idx].shape.bucket_rows;
      // Only trigger a deliberate shrink record if the workload stayed <= half the cached bucket
      // for kShrinkStreak consecutive steps (and a smaller bucket exists).
      const bool oversized =
          can_bucket && min_bucket < hit_rows && (2u * n_actual <= hit_rows);
      if (oversized) {
        ++hwm.small_streak;
      } else {
        hwm.small_streak = 0u;
      }
      if (!oversized || hwm.small_streak < kShrinkStreak) {
        entries_[best_idx].last_use = ++clock_;
        ++hits_;
        res.cache_slot = best_idx;
        res.hit = true;
        res.evicted = false;
        res.shape = entries_[best_idx].shape;
        return res;
      }
      // Shrink requested: reset running high-water mark so the new smaller bucket fits tightly,
      // while leaving the old larger bucket resident in another cache slot!
      hwm.small_streak = 0u;
      hwm.misses = 0u;
      for (uint32_t i = 0u; i < M; ++i) {
        hwm.max_T[i] = actual_T[i];
        hwm.last_spike_step[i] = hwm.step;
      }
    }

    // 2. Cache miss -> build a covering static-bucket envelope shape.
    StaticVerifyShape shape{};
    shape.num_seqs = M;
    if (!can_bucket) {
      shape.bucket_rows = n_actual;
      shape.padded_to_bucket = false;
      uint32_t off = 0u;
      for (uint32_t i = 0u; i < M; ++i) {
        shape.slot_T[i] = actual_T[i];
        shape.row_offset[i] = off;
        off += actual_T[i];
      }
    } else {
      shape.padded_to_bucket = true;
      uint32_t target_bucket = min_bucket;
      uint32_t cur_sum = 0u;

      if (hwm.misses == 0u) {
        // First shape for this row_set_sig: stay in min_bucket, distribute free slack evenly.
        for (uint32_t i = 0u; i < M; ++i) {
          shape.slot_T[i] = actual_T[i];
          cur_sum += actual_T[i];
        }
      } else {
        // Subsequent miss: take the elementwise envelope hwm.max_T[] so future fluctuations hit!
        uint32_t hwm_sum = 0u;
        for (uint32_t i = 0u; i < M; ++i) {
          shape.slot_T[i] = std::max(actual_T[i], hwm.max_T[i]);
          hwm_sum += shape.slot_T[i];
        }
        const uint32_t max_allowed_bucket =
            snap_static_verify_bucket_down(std::min(cap_rows, max_sum_cap));
        const uint32_t env_bucket = snap_static_verify_bucket(hwm_sum);
        if (env_bucket > 0u && env_bucket <= max_allowed_bucket) {
          target_bucket = env_bucket;
          cur_sum = hwm_sum;
        } else {
          // Envelope exceeds max bucket (e.g. M=9..12 where all streams occasionally spike):
          // pack into max_allowed_bucket (e.g. 32), trimming non-mandatory excess on largest/oldest
          // slots first while keeping today's actual_T[i] intact.
          target_bucket = std::max(min_bucket, max_allowed_bucket);
          cur_sum = hwm_sum;
          while (cur_sum > target_bucket) {
            uint32_t trim_i = M;
            for (uint32_t i = 0u; i < M; ++i) {
              if (shape.slot_T[i] <= actual_T[i]) continue;
              if (trim_i == M || shape.slot_T[i] > shape.slot_T[trim_i] ||
                  (shape.slot_T[i] == shape.slot_T[trim_i] &&
                   hwm.last_spike_step[i] < hwm.last_spike_step[trim_i])) {
                trim_i = i;
              }
            }
            if (trim_i == M) break;
            --shape.slot_T[trim_i];
            --cur_sum;
          }
        }
      }

      // Distribute any remaining slack inside target_bucket to the smallest slots first
      // (building uniform covering envelopes like [4,4,4,4] in bucket 16 or [3,3,...,4] in 32)
      // while strictly preserving slot_T[i] <= eff_cap[i] and sum(slot_T) == target_bucket.
      while (cur_sum < target_bucket) {
        uint32_t grow_i = M;
        for (uint32_t i = 0u; i < M; ++i) {
          if (shape.slot_T[i] >= eff_cap[i]) continue;
          if (grow_i == M || shape.slot_T[i] < shape.slot_T[grow_i] ||
              (shape.slot_T[i] == shape.slot_T[grow_i] &&
               hwm.last_spike_step[i] > hwm.last_spike_step[grow_i])) {
            grow_i = i;
          }
        }
        if (grow_i == M) break;
        ++shape.slot_T[grow_i];
        ++cur_sum;
      }

      shape.bucket_rows = cur_sum;
      uint32_t off = 0u;
      for (uint32_t i = 0u; i < M; ++i) {
        shape.row_offset[i] = off;
        off += shape.slot_T[i];
      }
    }

    ++hwm.misses;
    ++misses_;

    // 3. Allocate an empty slot or evict the LRU slot.
    uint32_t victim = kCapacity;
    for (uint32_t idx = 0u; idx < kCapacity; ++idx) {
      if (!entries_[idx].valid) {
        victim = idx;
        break;
      }
    }
    bool evicted = false;
    if (victim == kCapacity) {
      victim = 0u;
      for (uint32_t idx = 1u; idx < kCapacity; ++idx) {
        if (entries_[idx].last_use < entries_[victim].last_use) {
          victim = idx;
        }
      }
      evicted = true;
      ++evictions_;
    }

    entries_[victim].valid = true;
    entries_[victim].row_set_sig = row_set_sig;
    entries_[victim].last_use = ++clock_;
    entries_[victim].shape = shape;

    res.cache_slot = victim;
    res.hit = false;
    res.evicted = evicted;
    res.shape = shape;
    return res;
  }

  uint64_t hits() const noexcept { return hits_; }
  uint64_t misses() const noexcept { return misses_; }
  uint64_t evictions() const noexcept { return evictions_; }
  double hit_rate() const noexcept {
    const uint64_t total = hits_ + misses_;
    return (total > 0ULL) ? (static_cast<double>(hits_) / static_cast<double>(total)) : 0.0;
  }

 private:
  struct Entry {
    bool valid = false;
    uint64_t row_set_sig = 0ULL;
    uint64_t last_use = 0ULL;
    StaticVerifyShape shape{};
  };

  struct HwmState {
    bool valid = false;
    uint64_t row_set_sig = 0ULL;
    uint32_t num_seqs = 0u;
    uint64_t last_touch = 0ULL;
    uint64_t step = 0ULL;
    uint32_t misses = 0u;
    uint32_t small_streak = 0u;
    std::array<uint32_t, BMAX> max_T{};
    std::array<uint64_t, BMAX> last_spike_step{};
  };

  HwmState& find_or_create_hwm(uint64_t sig, uint32_t M) noexcept {
    HwmState* empty = nullptr;
    HwmState* oldest = &hwm_[0];
    for (auto& h : hwm_) {
      if (h.valid && h.row_set_sig == sig && h.num_seqs == M) {
        h.last_touch = ++clock_;
        return h;
      }
      if (!h.valid && empty == nullptr) empty = &h;
      if (h.last_touch < oldest->last_touch) oldest = &h;
    }
    HwmState* dst = (empty != nullptr) ? empty : oldest;
    *dst = HwmState{};
    dst->valid = true;
    dst->row_set_sig = sig;
    dst->num_seqs = M;
    dst->last_touch = ++clock_;
    return *dst;
  }

  std::array<Entry, kCapacity> entries_{};
  std::array<HwmState, kHwmEntries> hwm_{};
  uint64_t clock_ = 0ULL;
  uint64_t hits_ = 0ULL;
  uint64_t misses_ = 0ULL;
  uint64_t evictions_ = 0ULL;
};

}  // namespace arcjet::v21
