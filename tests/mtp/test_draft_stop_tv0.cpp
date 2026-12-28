#include "test_harness.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "arcjet/draft_stop_policy.h"
#include "arcjet/token_constraint.h"
#include "mtp_runner.h"
#include "v19_batch_policy.h"

namespace {
std::atomic<bool> g_tv0_count_allocs{false};
std::atomic<uint64_t> g_tv0_allocs{0};
}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_TV0_TEST_NOINLINE __attribute__((noinline))
#else
#define ARCJET_TV0_TEST_NOINLINE
#endif
ARCJET_TV0_TEST_NOINLINE void* operator new(std::size_t n) {
  if (g_tv0_count_allocs.load(std::memory_order_relaxed)) {
    g_tv0_allocs.fetch_add(1u, std::memory_order_relaxed);
  }
  if (void* p = std::malloc(n == 0u ? 1u : n)) return p;
  throw std::bad_alloc();
}
ARCJET_TV0_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_TV0_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    const char* cur = std::getenv(name);
    if (cur != nullptr) {
      had_old_ = true;
      old_val_ = cur;
    }
    if (value != nullptr) {
      ::setenv(name, value, 1);
    } else {
      ::unsetenv(name);
    }
  }
  ~ScopedEnvVar() {
    if (had_old_) {
      ::setenv(name_.c_str(), old_val_.c_str(), 1);
    } else {
      ::unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  bool had_old_ = false;
  std::string old_val_;
};

using arcjet::models::qwen4::v19::Dflash2PhaseConfig;
using arcjet::models::qwen4::v19::Dflash2PhasePolicy;

// Exact probability-table enumerator mirroring `tv0_exact_check.py` (V = 3, K = 3, FP64).
// Every trajectory x in V^K and every emitted prefix y in V^(1..K+1) is enumerated analytically
// (zero Monte Carlo noise -> exact TV == 0.0 verifies < 1e-12!).
constexpr uint32_t kEnumV = 3u;
constexpr uint32_t kEnumK = 3u;
constexpr uint32_t kNumPrefixes = 1u + 3u + 9u + 27u;  // len 0, 1, 2, 3

uint32_t prefix_idx(const uint32_t* toks, uint32_t len) noexcept {
  uint32_t off = 0u;
  uint32_t stride = 1u;
  for (uint32_t l = 0u; l < len; ++l) {
    off += stride;
    stride *= kEnumV;
  }
  uint32_t code = 0u;
  for (uint32_t l = 0u; l < len; ++l) {
    code = code * kEnumV + toks[l];
  }
  return off + code;
}

struct DistTable {
  std::array<std::array<double, kEnumV>, kNumPrefixes> rows{};
};

DistTable make_random_table(std::mt19937_64& rng, bool parallel_only = false) {
  DistTable tbl{};
  std::uniform_int_distribution<uint32_t> dist_w(1u, 12u);
  if (parallel_only) {
    std::array<std::array<double, kEnumV>, kEnumK + 1u> by_depth{};
    for (uint32_t d = 0u; d <= kEnumK; ++d) {
      double s = 0.0;
      for (uint32_t v = 0u; v < kEnumV; ++v) {
        by_depth[d][v] = static_cast<double>(dist_w(rng));
        s += by_depth[d][v];
      }
      for (uint32_t v = 0u; v < kEnumV; ++v) by_depth[d][v] /= s;
    }
    uint32_t idx = 0u;
    for (uint32_t d = 0u; d <= kEnumK; ++d) {
      uint32_t count = 1u;
      for (uint32_t i = 0u; i < d; ++i) count *= kEnumV;
      for (uint32_t c = 0u; c < count; ++c) tbl.rows[idx++] = by_depth[d];
    }
    return tbl;
  }
  for (uint32_t r = 0u; r < kNumPrefixes; ++r) {
    double s = 0.0;
    for (uint32_t v = 0u; v < kEnumV; ++v) {
      tbl.rows[r][v] = static_cast<double>(dist_w(rng));
      s += tbl.rows[r][v];
    }
    for (uint32_t v = 0u; v < kEnumV; ++v) tbl.rows[r][v] /= s;
  }
  return tbl;
}

DistTable make_point_table(std::mt19937_64& rng) {
  DistTable tbl{};
  std::uniform_int_distribution<uint32_t> pick(0u, kEnumV - 1u);
  for (uint32_t r = 0u; r < kNumPrefixes; ++r) {
    const uint32_t z = pick(rng);
    for (uint32_t v = 0u; v < kEnumV; ++v) tbl.rows[r][v] = (v == z) ? 1.0 : 0.0;
  }
  return tbl;
}

double seq_prob(const DistTable& tbl, const uint32_t* x, uint32_t len) noexcept {
  double r = 1.0;
  for (uint32_t i = 0u; i < len; ++i) {
    r *= tbl.rows[prefix_idx(x, i)][x[i]];
  }
  return r;
}

struct EmittedEvent {
  double weight = 0.0;
  uint32_t len = 0u;
  std::array<uint32_t, kEnumK + 1u> tokens{};
};

// Exact ICLR-2025 Block Verification scan (Sun et al., Alg. 2) with optional row-less leaf
// (`emit_bonus_at_leaf == false` omits the final bonus draw when tau == L).
void enumerate_block_verify(const uint32_t* chain,
                            uint32_t L,
                            const DistTable& q,
                            const DistTable& p,
                            bool emit_bonus_at_leaf,
                            std::vector<EmittedEvent>& out) {
  std::array<double, kEnumK + 1u> a{};
  a[0] = 1.0;
  for (uint32_t i = 0u; i < L; ++i) {
    const uint32_t pre = prefix_idx(chain, i);
    const double den = q.rows[pre][chain[i]];
    const double num = a[i] * p.rows[pre][chain[i]];
    a[i + 1u] = (den > 0.0) ? std::min(1.0, num / den) : 0.0;
  }

  double alive = 1.0;
  for (int i_signed = static_cast<int>(L); i_signed >= 0; --i_signed) {
    const uint32_t i = static_cast<uint32_t>(i_signed);
    const uint32_t pre = prefix_idx(chain, i);
    double h = 0.0;
    std::array<double, kEnumV> y_dist{};
    bool has_y = false;
    if (i == L) {
      h = a[L];
      if (emit_bonus_at_leaf || L == 0u) {
        y_dist = p.rows[pre];
        has_y = true;
      }
    } else {
      double s_sum = 0.0;
      for (uint32_t z = 0u; z < kEnumV; ++z) {
        const double diff = std::max(0.0, a[i] * p.rows[pre][z] - q.rows[pre][z]);
        y_dist[z] = diff;
        s_sum += diff;
      }
      const double denom = s_sum + (1.0 - a[i]);
      h = (denom > 0.0) ? (s_sum / denom) : 0.0;
      if (s_sum > 0.0) {
        for (uint32_t z = 0u; z < kEnumV; ++z) y_dist[z] /= s_sum;
        has_y = true;
      }
    }

    const double w = alive * h;
    if (w > 0.0) {
      if (i == L && !emit_bonus_at_leaf && L > 0u) {
        EmittedEvent ev{};
        ev.weight = w;
        ev.len = L;
        for (uint32_t t = 0u; t < L; ++t) ev.tokens[t] = chain[t];
        out.push_back(ev);
      } else if (has_y) {
        for (uint32_t z = 0u; z < kEnumV; ++z) {
          if (y_dist[z] > 0.0) {
            EmittedEvent ev{};
            ev.weight = w * y_dist[z];
            ev.len = i + 1u;
            for (uint32_t t = 0u; t < i; ++t) ev.tokens[t] = chain[t];
            ev.tokens[i] = z;
            out.push_back(ev);
          }
        }
      }
    }
    alive *= (1.0 - h);
  }
}

// Exact token-by-token Leviathan-Chen verification with optional row-less leaf
// (`emit_bonus_at_leaf == false` omits the final bonus draw when all L drafts accept).
void enumerate_leviathan_chen(const uint32_t* chain,
                              uint32_t L,
                              const DistTable& q,
                              const DistTable& p,
                              bool emit_bonus_at_leaf,
                              std::vector<EmittedEvent>& out) {
  double alive = 1.0;
  for (uint32_t i = 0u; i < L; ++i) {
    const uint32_t pre = prefix_idx(chain, i);
    const double qx = q.rows[pre][chain[i]];
    const double px = p.rows[pre][chain[i]];
    const double alpha = (qx > 0.0) ? std::min(1.0, px / qx) : ((px > 0.0) ? 1.0 : 0.0);
    const double rej_w = alive * (1.0 - alpha);
    if (rej_w > 0.0) {
      std::array<double, kEnumV> res{};
      double rsum = 0.0;
      for (uint32_t z = 0u; z < kEnumV; ++z) {
        res[z] = std::max(0.0, p.rows[pre][z] - q.rows[pre][z]);
        rsum += res[z];
      }
      for (uint32_t z = 0u; z < kEnumV; ++z) {
        const double prob = (rsum > 0.0) ? (res[z] / rsum) : p.rows[pre][z];
        if (prob > 0.0) {
          EmittedEvent ev{};
          ev.weight = rej_w * prob;
          ev.len = i + 1u;
          for (uint32_t t = 0u; t < i; ++t) ev.tokens[t] = chain[t];
          ev.tokens[i] = z;
          out.push_back(ev);
        }
      }
    }
    alive *= alpha;
  }
  if (alive > 0.0) {
    if (!emit_bonus_at_leaf && L > 0u) {
      EmittedEvent ev{};
      ev.weight = alive;
      ev.len = L;
      for (uint32_t t = 0u; t < L; ++t) ev.tokens[t] = chain[t];
      out.push_back(ev);
    } else {
      const uint32_t pre = prefix_idx(chain, L);
      for (uint32_t z = 0u; z < kEnumV; ++z) {
        if (p.rows[pre][z] > 0.0) {
          EmittedEvent ev{};
          ev.weight = alive * p.rows[pre][z];
          ev.len = L + 1u;
          for (uint32_t t = 0u; t < L; ++t) ev.tokens[t] = chain[t];
          ev.tokens[L] = z;
          out.push_back(ev);
        }
      }
    }
  }
}

// Compute exact Total Variation distance over V^(K+1) by extending every emitted prefix with p.
template <typename AlgFn>
double exact_tv_distance(const DistTable& p, const DistTable& q, AlgFn&& alg) {
  constexpr uint32_t kFullCount = 81u;  // 3^4
  std::array<double, kFullCount> full{};
  std::vector<EmittedEvent> events;
  events.reserve(64u);

  for (uint32_t x0 = 0u; x0 < kEnumV; ++x0) {
    for (uint32_t x1 = 0u; x1 < kEnumV; ++x1) {
      for (uint32_t x2 = 0u; x2 < kEnumV; ++x2) {
        const uint32_t x[kEnumK] = {x0, x1, x2};
        const double px = seq_prob(q, x, kEnumK);
        if (px <= 0.0) continue;
        events.clear();
        alg(x, events);
        for (const auto& ev : events) {
          const double w = px * ev.weight;
          if (w <= 0.0) continue;
          // Extend ev.tokens[0..ev.len-1] to length K+1 using true target p.
          for (uint32_t zcode = 0u; zcode < kFullCount; ++zcode) {
            uint32_t z[kEnumK + 1u]{};
            uint32_t tmp = zcode;
            for (int t = static_cast<int>(kEnumK); t >= 0; --t) {
              z[static_cast<uint32_t>(t)] = tmp % kEnumV;
              tmp /= kEnumV;
            }
            bool match = true;
            for (uint32_t t = 0u; t < ev.len; ++t) {
              if (z[t] != ev.tokens[t]) {
                match = false;
                break;
              }
            }
            if (!match) continue;
            double m = w;
            for (uint32_t t = ev.len; t < kEnumK + 1u; ++t) {
              m *= p.rows[prefix_idx(z, t)][z[t]];
            }
            full[zcode] += m;
          }
        }
      }
    }
  }

  double tv = 0.0;
  for (uint32_t zcode = 0u; zcode < kFullCount; ++zcode) {
    uint32_t z[kEnumK + 1u]{};
    uint32_t tmp = zcode;
    for (int t = static_cast<int>(kEnumK); t >= 0; --t) {
      z[static_cast<uint32_t>(t)] = tmp % kEnumV;
      tmp /= kEnumV;
    }
    tv += std::fabs(full[zcode] - seq_prob(p, z, kEnumK + 1u));
  }
  return 0.5 * tv;
}

}  // namespace

// Slice 1: Proof that old DFlash2 `chosen_p` (`q_i(drawn_token)`) + `plan_truncation` leaks
// `TV > 0.1` at `T > 0`, whereas fixed pre-sample `max_c probs[i][c]` restores exact `TV == 0.0`!
ARCJET_TEST(slice1_dflash2_presample_max_tv0_vs_chosen_leak) {
  Dflash2PhaseConfig cfg{};
  cfg.draft_ms = 6.5;
  // Use live arl-h verify_ms from v19_batch_policy.h (M=2:52, M=3:61, M=4:70).

  std::mt19937_64 rng(0xD2F1A542ULL);
  double max_tv_old_bug = 0.0;
  double max_tv_fixed_parallel = 0.0;
  double max_tv_t0_old = 0.0;
  double max_tv_t0_fixed = 0.0;

  constexpr uint32_t kInstances = 45u;
  for (uint32_t it = 0u; it < kInstances; ++it) {
    const DistTable p = make_random_table(rng, /*parallel_only=*/false);
    const DistTable q_par = make_random_table(rng, /*parallel_only=*/true);

    // 1. Old buggy DFlash2 sampled mode: top1_probs[i] = q_i(drawn_token) + plan_truncation
    const double tv_bug = exact_tv_distance(
        p, q_par, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float chosen_probs[kEnumK]{};
          for (uint32_t i = 0u; i < kEnumK; ++i) {
            chosen_probs[i] = static_cast<float>(q_par.rows[prefix_idx(x, i)][x[i]]);
          }
          const auto plan = Dflash2PhasePolicy::plan_truncation(cfg, chosen_probs, kEnumK);
          enumerate_block_verify(x, plan.k, q_par, p, /*emit_bonus_at_leaf=*/true, out);
        });
    max_tv_old_bug = std::max(max_tv_old_bug, tv_bug);

    // 2. Fixed DFlash2 sampled mode: top1_probs[i] = max_c q_i(c) (pre-sample!) + plan_truncation
    const double tv_fix = exact_tv_distance(
        p, q_par, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_probs[kEnumK]{};
          for (uint32_t i = 0u; i < kEnumK; ++i) {
            const auto& row = q_par.rows[prefix_idx(x, i)];
            max_probs[i] = static_cast<float>(*std::max_element(row.begin(), row.end()));
          }
          const auto plan = Dflash2PhasePolicy::plan_truncation(cfg, max_probs, kEnumK);
          enumerate_block_verify(x, plan.k, q_par, p, /*emit_bonus_at_leaf=*/true, out);
        });
    max_tv_fixed_parallel = std::max(max_tv_fixed_parallel, tv_fix);

    // 3. T = 0 (one-hot greedy target): both rules must be exact TV == 0.0
    const DistTable p0 = make_point_table(rng);
    const double tv0_old = exact_tv_distance(
        p0, q_par, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float chosen_probs[kEnumK]{};
          for (uint32_t i = 0u; i < kEnumK; ++i) {
            chosen_probs[i] = static_cast<float>(q_par.rows[prefix_idx(x, i)][x[i]]);
          }
          const auto plan = Dflash2PhasePolicy::plan_truncation(cfg, chosen_probs, kEnumK);
          enumerate_block_verify(x, plan.k, q_par, p0, /*emit_bonus_at_leaf=*/true, out);
        });
    const double tv0_fix = exact_tv_distance(
        p0, q_par, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_probs[kEnumK]{};
          for (uint32_t i = 0u; i < kEnumK; ++i) {
            const auto& row = q_par.rows[prefix_idx(x, i)];
            max_probs[i] = static_cast<float>(*std::max_element(row.begin(), row.end()));
          }
          const auto plan = Dflash2PhasePolicy::plan_truncation(cfg, max_probs, kEnumK);
          enumerate_block_verify(x, plan.k, q_par, p0, /*emit_bonus_at_leaf=*/true, out);
        });
    max_tv_t0_old = std::max(max_tv_t0_old, tv0_old);
    max_tv_t0_fixed = std::max(max_tv_t0_fixed, tv0_fix);
  }

  ASSERT_TRUE(max_tv_old_bug > 0.10);
  ASSERT_TRUE(max_tv_fixed_parallel < 1e-12);
  ASSERT_TRUE(max_tv_t0_old < 1e-12);
  ASSERT_TRUE(max_tv_t0_fixed < 1e-12);
}

// Slice 2a: Exact probability-table enumeration across 45 random Markov (p, q) chains at T > 0
// and T = 0 proving BOTH DraftStopPolicy modes (pre-sample max_q AND post-sample drawn_qx +
// row-less leaf) achieve literal TV == 0.0 (< 1e-12), while naive post-sample drop leaks TV > 0.10.
ARCJET_TEST(slice2_draft_stop_policy_exact_tv0_both_modes_and_naive_leak) {
  using arcjet::DraftStopConfig;
  using arcjet::DraftStopDecision;
  using arcjet::evaluate_draft_stop;

  DraftStopConfig cfg_presample = DraftStopConfig::blk40_default();
  cfg_presample.use_drawn_qx = false;
  cfg_presample.theta = {0.45f, 0.25f, 0.14f, 0.58f, 0.48f, 0.48f,
                         0.41f, 0.19f, 0.19f, 0.19f, 0.19f, 0.19f};

  DraftStopConfig cfg_rowless_default = DraftStopConfig::blk40_default();
  cfg_rowless_default.use_drawn_qx = true;
  cfg_rowless_default.theta = {0.38f, 0.20f, 0.10f, 0.58f, 0.48f, 0.48f,
                               0.41f, 0.19f, 0.19f, 0.19f, 0.19f, 0.19f};

  // Calibrated logistic model matching `arcjet_exit_diag.py::stop_rule`:
  // z(d) = 0.65 * logit(max_q) + 0.85 * ln(drawn_qx) + b[d]
  DraftStopConfig cfg_rowless_calibrated = cfg_rowless_default;
  cfg_rowless_calibrated.slope_logit_maxq = 0.65f;
  cfg_rowless_calibrated.slope_log_qx = 0.85f;
  cfg_rowless_calibrated.bias = {0.30f, 0.10f, -0.10f, 0.0f, 0.0f, 0.0f,
                                 0.0f,  0.0f,  0.0f,   0.0f, 0.0f, 0.0f};
  cfg_rowless_calibrated.theta = {0.35f, 0.18f, 0.10f, 0.58f, 0.48f, 0.48f,
                                  0.41f, 0.19f, 0.19f, 0.19f, 0.19f, 0.19f};

  std::mt19937_64 rng(0x30A1B2C3ULL);
  double max_tv_presample = 0.0;
  double max_tv_rowless_def = 0.0;
  double max_tv_rowless_cal = 0.0;
  double max_tv_naive_drop = 0.0;
  double max_tv_t0_rowless = 0.0;
  double max_tv_t0_presample = 0.0;
  double max_tv_t0_naive = 0.0;

  std::array<uint32_t, 4> stop_depth_counts{};  // 0 = full, 1..3 = stopped at depth J

  constexpr uint32_t kInstances = 45u;
  for (uint32_t it = 0u; it < kInstances; ++it) {
    const DistTable p = make_random_table(rng, /*parallel_only=*/false);
    const DistTable q = make_random_table(rng, /*parallel_only=*/false);

    auto extract_features = [&](const uint32_t* x, float* max_q, float* drawn_qx) {
      for (uint32_t j = 0u; j < kEnumK; ++j) {
        const auto& row = q.rows[prefix_idx(x, j)];
        max_q[j] = static_cast<float>(*std::max_element(row.begin(), row.end()));
        drawn_qx[j] = static_cast<float>(row[x[j]]);
      }
    };

    // 1. Pre-sample stop (use_drawn_qx = false): bonus row kept, TV == 0.0
    max_tv_presample = std::max(
        max_tv_presample,
        exact_tv_distance(p, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_q[kEnumK]{}, drawn_qx[kEnumK]{};
          extract_features(x, max_q, drawn_qx);
          const DraftStopDecision d =
              evaluate_draft_stop(cfg_presample, max_q, drawn_qx, kEnumK, /*sampled=*/true);
          ASSERT_TRUE(d.emit_bonus_at_leaf);
          ASSERT_EQ(d.verify_rows, d.verify_tokens + 1u);
          enumerate_block_verify(x, d.verify_tokens, q, p, d.emit_bonus_at_leaf, out);
        }));

    // 2. Post-sample row-less leaf (default uncalibrated): TV == 0.0
    max_tv_rowless_def = std::max(
        max_tv_rowless_def,
        exact_tv_distance(p, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_q[kEnumK]{}, drawn_qx[kEnumK]{};
          extract_features(x, max_q, drawn_qx);
          const DraftStopDecision d =
              evaluate_draft_stop(cfg_rowless_default, max_q, drawn_qx, kEnumK, /*sampled=*/true);
          stop_depth_counts[d.stop_depth <= 3u ? d.stop_depth : 0u]++;
          if (d.truncated) {
            ASSERT_TRUE(!d.emit_bonus_at_leaf);
            ASSERT_EQ(d.verify_tokens, d.stop_depth);
            ASSERT_EQ(d.verify_rows, d.stop_depth);
          } else {
            ASSERT_TRUE(d.emit_bonus_at_leaf);
            ASSERT_EQ(d.verify_tokens, kEnumK);
            ASSERT_EQ(d.verify_rows, kEnumK + 1u);
          }
          enumerate_block_verify(x, d.verify_tokens, q, p, d.emit_bonus_at_leaf, out);
        }));

    // 3. Post-sample row-less leaf (calibrated logistic model): TV == 0.0
    max_tv_rowless_cal = std::max(
        max_tv_rowless_cal,
        exact_tv_distance(p, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_q[kEnumK]{}, drawn_qx[kEnumK]{};
          extract_features(x, max_q, drawn_qx);
          const DraftStopDecision d = evaluate_draft_stop(cfg_rowless_calibrated, max_q, drawn_qx,
                                                          kEnumK, /*sampled=*/true);
          enumerate_block_verify(x, d.verify_tokens, q, p, d.emit_bonus_at_leaf, out);
        }));

    // 4. Negative control: naive drop of failing sampled token (drops token J, emits bonus) -> LEAKS!
    max_tv_naive_drop = std::max(
        max_tv_naive_drop,
        exact_tv_distance(p, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_q[kEnumK]{}, drawn_qx[kEnumK]{};
          extract_features(x, max_q, drawn_qx);
          const DraftStopDecision d =
              evaluate_draft_stop(cfg_rowless_default, max_q, drawn_qx, kEnumK, /*sampled=*/true);
          const uint32_t naive_k = d.truncated ? (d.stop_depth - 1u) : kEnumK;
          enumerate_block_verify(x, naive_k, q, p, /*emit_bonus_at_leaf=*/true, out);
        }));

    // 5. T = 0 (one-hot greedy target): ALL rules (including greedy drop & naive) are exact TV == 0.0
    const DistTable p0 = make_point_table(rng);
    max_tv_t0_rowless = std::max(
        max_tv_t0_rowless,
        exact_tv_distance(p0, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_q[kEnumK]{}, drawn_qx[kEnumK]{};
          extract_features(x, max_q, drawn_qx);
          const DraftStopDecision d =
              evaluate_draft_stop(cfg_rowless_default, max_q, drawn_qx, kEnumK, /*sampled=*/false);
          ASSERT_TRUE(d.emit_bonus_at_leaf);
          ASSERT_EQ(d.verify_rows, d.verify_tokens + 1u);
          enumerate_block_verify(x, d.verify_tokens, q, p0, d.emit_bonus_at_leaf, out);
        }));
    max_tv_t0_presample = std::max(
        max_tv_t0_presample,
        exact_tv_distance(p0, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_q[kEnumK]{}, drawn_qx[kEnumK]{};
          extract_features(x, max_q, drawn_qx);
          const DraftStopDecision d =
              evaluate_draft_stop(cfg_presample, max_q, drawn_qx, kEnumK, /*sampled=*/false);
          enumerate_block_verify(x, d.verify_tokens, q, p0, d.emit_bonus_at_leaf, out);
        }));
    max_tv_t0_naive = std::max(
        max_tv_t0_naive,
        exact_tv_distance(p0, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_q[kEnumK]{}, drawn_qx[kEnumK]{};
          extract_features(x, max_q, drawn_qx);
          const DraftStopDecision d =
              evaluate_draft_stop(cfg_rowless_default, max_q, drawn_qx, kEnumK, /*sampled=*/true);
          const uint32_t naive_k = d.truncated ? (d.stop_depth - 1u) : kEnumK;
          enumerate_block_verify(x, naive_k, q, p0, /*emit_bonus_at_leaf=*/true, out);
        }));
  }

  // Ensure our test exercised ALL four branches (no-stop, stop@1, stop@2, stop@3) non-vacuously!
  for (uint32_t b = 0u; b < 4u; ++b) {
    ASSERT_TRUE(stop_depth_counts[b] > 0u);
  }
  ASSERT_TRUE(max_tv_presample < 1e-12);
  ASSERT_TRUE(max_tv_rowless_def < 1e-12);
  ASSERT_TRUE(max_tv_rowless_cal < 1e-12);
  ASSERT_TRUE(max_tv_naive_drop > 0.10);
  ASSERT_TRUE(max_tv_t0_rowless < 1e-12);
  ASSERT_TRUE(max_tv_t0_presample < 1e-12);
  ASSERT_TRUE(max_tv_t0_naive < 1e-12);
}

// Slice 2b: Causal rate truncation for Markov selector walks (like DFlash2's codebook walk)
// remains exact TV == 0.0 even when verify_ms is non-convex (where global argmax leaks!).
ARCJET_TEST(slice2_causal_rate_truncation_markov_nonconvex_tv0) {
  using arcjet::choose_causal_rate_truncated_k;

  // Non-convex verify cost table (M=2: 61, M=3: 75 (+14), M=4: 78 (+3)):
  // global argmax lets max_c q_2(.|x_1) retroactively decide whether to keep x_1 -> leaks!
  Dflash2PhaseConfig nc_cfg{};
  nc_cfg.draft_ms = 0.0;
  nc_cfg.verify_ms = {0.0, 43.0, 61.0, 75.0, 78.0, 88.0, 98.0, 108.0, 118.0};

  std::mt19937_64 rng(0x987654321ULL);
  double max_tv_global_nc = 0.0;
  double max_tv_causal_nc = 0.0;
  for (uint32_t it = 0u; it < 45u; ++it) {
    const DistTable p = make_random_table(rng, /*parallel_only=*/false);
    const DistTable q = make_random_table(rng, /*parallel_only=*/false);

    max_tv_global_nc = std::max(
        max_tv_global_nc,
        exact_tv_distance(p, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_q[kEnumK]{};
          for (uint32_t i = 0u; i < kEnumK; ++i) {
            const auto& row = q.rows[prefix_idx(x, i)];
            max_q[i] = static_cast<float>(*std::max_element(row.begin(), row.end()));
          }
          const auto plan = Dflash2PhasePolicy::plan_truncation(nc_cfg, max_q, kEnumK);
          enumerate_block_verify(x, plan.k, q, p, /*emit_bonus_at_leaf=*/true, out);
        }));

    max_tv_causal_nc = std::max(
        max_tv_causal_nc,
        exact_tv_distance(p, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_q[kEnumK]{};
          for (uint32_t i = 0u; i < kEnumK; ++i) {
            const auto& row = q.rows[prefix_idx(x, i)];
            max_q[i] = static_cast<float>(*std::max_element(row.begin(), row.end()));
          }
          const uint32_t k_eff = choose_causal_rate_truncated_k(
              max_q, kEnumK, nc_cfg.draft_ms, nc_cfg.verify_ms.data(),
              static_cast<uint32_t>(nc_cfg.verify_ms.size()), nc_cfg.confidence_scale);
          enumerate_block_verify(x, k_eff, q, p, /*emit_bonus_at_leaf=*/true, out);
        }));
  }

  ASSERT_TRUE(max_tv_global_nc > 0.05);
  ASSERT_TRUE(max_tv_causal_nc < 1e-12);

  // Live arl-h verify_ms sanity check: sharp drop truncates to 2, high confidence keeps 7.
  const Dflash2PhaseConfig live_cfg{};
  const float drop_probs[7] = {0.96f, 0.94f, 0.08f, 0.05f, 0.04f, 0.03f, 0.02f};
  const float hi_probs[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
  ASSERT_EQ(choose_causal_rate_truncated_k(drop_probs, 7u, live_cfg.draft_ms,
                                           live_cfg.verify_ms.data(),
                                           static_cast<uint32_t>(live_cfg.verify_ms.size()), 1.0),
            2u);
  ASSERT_EQ(choose_causal_rate_truncated_k(hi_probs, 7u, live_cfg.draft_ms,
                                           live_cfg.verify_ms.data(),
                                           static_cast<uint32_t>(live_cfg.verify_ms.size()), 1.0),
            7u);
}

// Slice 2c: Deep-module invariants, env parsing, logistic calibration, and NaN/Inf sanitization.
ARCJET_TEST(slice2_draft_stop_policy_invariants_sanitization_and_env) {
  using arcjet::apply_draft_stop_env;
  using arcjet::draft_stop_step_confidence;
  using arcjet::DraftStopConfig;
  using arcjet::DraftStopDecision;
  using arcjet::evaluate_draft_stop;
  using arcjet::parse_draft_conf_stop_env;

  // 1. Env parsing: default ON, explicit 0/false/off/no disables, invalid warns/keeps default.
  bool valid = false;
  ASSERT_TRUE(parse_draft_conf_stop_env(nullptr, true, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(parse_draft_conf_stop_env("", true, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(parse_draft_conf_stop_env("1", false, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(parse_draft_conf_stop_env("TRUE", false, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(parse_draft_conf_stop_env("On", false, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(!parse_draft_conf_stop_env("0", true, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(!parse_draft_conf_stop_env("false", true, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(!parse_draft_conf_stop_env("OFF", true, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(parse_draft_conf_stop_env("bogus", true, &valid));
  ASSERT_TRUE(!valid);

  // 2. apply_draft_stop_env overrides
  DraftStopConfig cfg = DraftStopConfig::blk40_default();
  apply_draft_stop_env(cfg, "0", "presample", "0.25,0.30,0.40,0.60");
  ASSERT_TRUE(!cfg.enabled);
  ASSERT_TRUE(!cfg.use_drawn_qx);
  ASSERT_TRUE(std::fabs(cfg.theta[0] - 0.25f) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.theta[1] - 0.30f) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.theta[2] - 0.40f) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.theta[3] - 0.60f) < 1e-6f);

  // Disabled config NEVER truncates
  const float low[3] = {0.01f, 0.01f, 0.01f};
  const DraftStopDecision d_off = evaluate_draft_stop(cfg, low, low, 3u, /*sampled=*/true);
  ASSERT_TRUE(!d_off.truncated);
  ASSERT_EQ(d_off.verify_tokens, 3u);
  ASSERT_EQ(d_off.verify_rows, 4u);
  ASSERT_TRUE(d_off.emit_bonus_at_leaf);

  // 3. K = 0 and nullptr fail-open safely
  const DraftStopConfig def = DraftStopConfig::blk40_default();
  const DraftStopDecision d_k0 = evaluate_draft_stop(def, low, low, 0u, true);
  ASSERT_EQ(d_k0.verify_tokens, 0u);
  ASSERT_EQ(d_k0.verify_rows, 1u);
  ASSERT_TRUE(d_k0.emit_bonus_at_leaf);
  ASSERT_TRUE(!d_k0.truncated);

  const DraftStopDecision d_null = evaluate_draft_stop(def, nullptr, nullptr, 3u, true);
  ASSERT_EQ(d_null.verify_tokens, 3u);
  ASSERT_EQ(d_null.verify_rows, 4u);
  ASSERT_TRUE(d_null.emit_bonus_at_leaf);
  ASSERT_TRUE(!d_null.truncated);

  // 4. NaN / Inf / out-of-range inputs are sanitized without UB
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();
  const float bad_q[4] = {0.95f, nan_f, inf_f, -5.0f};
  const DraftStopDecision d_nan_s = evaluate_draft_stop(def, bad_q, bad_q, 4u, /*sampled=*/true);
  ASSERT_TRUE(d_nan_s.truncated);
  ASSERT_EQ(d_nan_s.verify_tokens, 2u);  // depth 2 (idx 1) NaN -> safe stop with row-less leaf
  ASSERT_EQ(d_nan_s.verify_rows, 2u);
  ASSERT_TRUE(!d_nan_s.emit_bonus_at_leaf);

  const DraftStopDecision d_nan_g = evaluate_draft_stop(def, bad_q, bad_q, 4u, /*sampled=*/false);
  ASSERT_TRUE(d_nan_g.truncated);
  ASSERT_EQ(d_nan_g.verify_tokens, 1u);  // greedy drops NaN depth 2, verifies depth 1 + bonus
  ASSERT_EQ(d_nan_g.verify_rows, 2u);
  ASSERT_TRUE(d_nan_g.emit_bonus_at_leaf);

  // 5. Logistic calibration matches exact mathematical formula `sigmoid(a*logit(m) + c*ln(qx) + b[d])`
  DraftStopConfig cal = DraftStopConfig::blk40_default();
  cal.slope_logit_maxq = 0.72f;
  cal.slope_log_qx = 0.45f;
  cal.bias[2] = -0.35f;
  const float m_val = 0.80f;
  const float qx_val = 0.25f;
  const float got_c = draft_stop_step_confidence(cal, 2u, m_val, qx_val, /*sampled=*/true);
  const double z_ref = 0.72 * std::log(0.80 / 0.20) + 0.45 * std::log(0.25) - 0.35;
  const double c_ref = 1.0 / (1.0 + std::exp(-z_ref));
  ASSERT_TRUE(std::fabs(static_cast<double>(got_c) - c_ref) < 1e-5);
}

// Slice 3: Real `verify_draft_stochastic_sparse_topk` AND `verify_draft_stochastic_auto_topk_or_full`
// (full-logits path) with `emit_bonus_at_leaf = false`:
//   - Passes STRICTLY M = J target rows (ASan catches any OOB read of row J!)
//   - Verifies exact return counts (`accepted == J`, `emitted.size() == J`, no bonus) across
//     J = 1..4 and BOTH `ARCJET_BLOCK_VERIFY=1` and `ARCJET_BLOCK_VERIFY=0`
//   - End-to-end Philox empirical TV check through the real C++ verifiers + `evaluate_draft_stop`
//     proves row-less leaf stays unbiased while naive drop leaks badly!
ARCJET_TEST(slice3_rowless_leaf_sparse_and_full_verifiers_no_oob_and_exact_accept) {
  using arcjet::DraftStopConfig;
  using arcjet::DraftStopDecision;
  using arcjet::evaluate_draft_stop;
  using arcjet::models::qwen4::verify_draft_stochastic_auto_topk_or_full;
  using arcjet::models::qwen4::verify_draft_stochastic_sparse_topk;
  using arcjet::models::qwen4::VerifyDecision;
  using arcjet::xe::gemv::TokenSelectTopKOutput;

  auto make_prob_topk = [](const double* probs, uint32_t V) {
    TokenSelectTopKOutput tk{};
    tk.header.count = V;
    tk.header.total_valid = V;
    for (uint32_t v = 0u; v < V; ++v) {
      tk.candidates[v].id = v;
      tk.candidates[v].logit = static_cast<float>(probs[v]);
    }
    return tk;
  };
  auto make_logit_topk = [](const float* logits, uint32_t V) {
    TokenSelectTopKOutput tk{};
    tk.header.count = V;
    tk.header.total_valid = V;
    std::vector<std::pair<float, uint32_t>> pairs(V);
    float max_l = -1e30f;
    for (uint32_t v = 0u; v < V; ++v) {
      pairs[v] = {logits[v], v};
      if (logits[v] > max_l) max_l = logits[v];
    }
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    });
    double z = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
      tk.candidates[v].logit = pairs[v].first;
      tk.candidates[v].id = pairs[v].second;
      z += std::exp(static_cast<double>(pairs[v].first - max_l));
    }
    tk.header.z_all_hi = static_cast<float>(z);
    tk.header.z_all_lo = static_cast<float>(z - static_cast<double>(tk.header.z_all_hi));
    return tk;
  };

  // 1. Exact accept (p == q) & forced reject (p(d_r) == 0) with ONLY M = J rows allocated!
  constexpr uint32_t V = 4u;
  for (int bv = 0; bv <= 1; ++bv) {
    ScopedEnvVar env_bv("ARCJET_BLOCK_VERIFY", bv ? "1" : "0");
    for (uint32_t J = 1u; J <= 4u; ++J) {
      // Case A: p == q (identical distributions -> r_arr[J] == 1.0 -> guaranteed accept all J)
      const double dist_eq[V] = {0.40, 0.30, 0.20, 0.10};
      float logits_eq[V]{};
      for (uint32_t v = 0u; v < V; ++v) logits_eq[v] = static_cast<float>(std::log(dist_eq[v]));
      std::vector<uint32_t> drafts(J);
      std::vector<TokenSelectTopKOutput> q_rows(J);
      std::vector<TokenSelectTopKOutput> t_topk(J);  // STRICTLY J rows (no row J!)
      std::vector<float> t_full(static_cast<size_t>(J) * V);
      for (uint32_t j = 0u; j < J; ++j) {
        drafts[j] = j % V;
        q_rows[j] = make_prob_topk(dist_eq, V);
        t_topk[j] = make_logit_topk(logits_eq, V);
        for (uint32_t v = 0u; v < V; ++v) t_full[j * V + v] = logits_eq[v];
      }

      const VerifyDecision dec_sp = verify_draft_stochastic_sparse_topk(
          drafts.data(), q_rows.data(), J, t_topk.data(), /*temperature=*/1.0f, /*top_p=*/1.0f,
          /*top_k=*/V, /*seed64=*/0x12345678ULL + J, /*pos0=*/100u, /*min_p=*/0.0f,
          /*emit_bonus_at_leaf=*/false);
      ASSERT_EQ(dec_sp.accepted_count, J);
      ASSERT_EQ(static_cast<uint32_t>(dec_sp.emitted_tokens.size()), J);
      for (uint32_t j = 0u; j < J; ++j) ASSERT_EQ(dec_sp.emitted_tokens[j], drafts[j]);
      // Commit invariant: commit_n = min(accepted, M - 1) + 1 == M == emitted.size()
      const uint32_t commit_acc_sp = std::min(dec_sp.accepted_count, J - 1u);
      ASSERT_EQ(commit_acc_sp + 1u, J);

      bool used_full = false;
      const VerifyDecision dec_fl = verify_draft_stochastic_auto_topk_or_full(
          drafts.data(), q_rows.data(), J, /*target_topk_rows=*/nullptr, t_full.data(), V,
          /*temperature=*/1.0f, /*top_p=*/1.0f, /*top_k=*/0u, /*min_p=*/0.0f,
          /*seed64=*/0x12345678ULL + J, /*pos0=*/100u, &used_full,
          /*emit_bonus_at_leaf=*/false);
      ASSERT_TRUE(used_full);
      ASSERT_EQ(dec_fl.accepted_count, J);
      ASSERT_EQ(static_cast<uint32_t>(dec_fl.emitted_tokens.size()), J);
      for (uint32_t j = 0u; j < J; ++j) ASSERT_EQ(dec_fl.emitted_tokens[j], drafts[j]);

      // Auto-topk fast path (target_topk_rows != nullptr, ONLY J rows allocated -> no OOB on row J!)
      bool used_full_auto = true;
      const VerifyDecision dec_auto = verify_draft_stochastic_auto_topk_or_full(
          drafts.data(), q_rows.data(), J, t_topk.data(), t_full.data(), V,
          /*temperature=*/1.0f, /*top_p=*/1.0f, /*top_k=*/V, /*min_p=*/0.0f,
          /*seed64=*/0x12345678ULL + J, /*pos0=*/100u, &used_full_auto,
          /*emit_bonus_at_leaf=*/false);
      ASSERT_TRUE(!used_full_auto);
      ASSERT_EQ(dec_auto.accepted_count, J);
      ASSERT_EQ(static_cast<uint32_t>(dec_auto.emitted_tokens.size()), J);

      // Case B: Force rejection at row `rej = J - 1` (target puts 0 mass on drafts[rej])
      const uint32_t rej = J - 1u;
      const uint32_t forced_tok = (drafts[rej] + 1u) % V;
      float logits_rej[V]{-100.0f, -100.0f, -100.0f, -100.0f};
      logits_rej[forced_tok] = 10.0f;
      t_topk[rej] = make_logit_topk(logits_rej, V);
      for (uint32_t v = 0u; v < V; ++v) t_full[rej * V + v] = logits_rej[v];

      const VerifyDecision rej_sp = verify_draft_stochastic_sparse_topk(
          drafts.data(), q_rows.data(), J, t_topk.data(), 1.0f, 1.0f, V, 0xCAFEBABEULL + J, 200u,
          0.0f, /*emit_bonus_at_leaf=*/false);
      ASSERT_EQ(rej_sp.accepted_count, rej);
      ASSERT_EQ(static_cast<uint32_t>(rej_sp.emitted_tokens.size()), rej + 1u);
      ASSERT_EQ(rej_sp.emitted_tokens[rej], forced_tok);

      bool used_full_rej = false;
      const VerifyDecision rej_fl = verify_draft_stochastic_auto_topk_or_full(
          drafts.data(), q_rows.data(), J, nullptr, t_full.data(), V, 1.0f, 1.0f, 0u, 0.0f,
          0xCAFEBABEULL + J, 200u, &used_full_rej, /*emit_bonus_at_leaf=*/false);
      ASSERT_TRUE(used_full_rej);
      ASSERT_EQ(rej_fl.accepted_count, rej);
      ASSERT_EQ(static_cast<uint32_t>(rej_fl.emitted_tokens.size()), rej + 1u);
      ASSERT_EQ(rej_fl.emitted_tokens[rej], forced_tok);
    }
  }

  // 2. End-to-end Philox Monte Carlo check through BOTH real verifiers + `evaluate_draft_stop`:
  //    Construct the smallest exact-by-hand leak scenario (2-token symmetric p = q = (0.5, 0.5)
  //    at depth 0, asymmetric q_0 vs threshold so token 1 fails screen while token 0 passes!).
  //    Specifically: V = 3, K = 2, p = q everywhere with q_0 = (0.55, 0.30, 0.15) and theta[0] = 0.40!
  //    Token 0 passes (0.55 >= 0.40), tokens 1 & 2 fail (0.30 < 0.40, 0.15 < 0.40) ->
  //      - Naive drop drops tokens 1 & 2 and redraws from p -> HUGE TV leak (> 0.15)!
  //      - Row-less leaf keeps failing token as verify_tokens=1, verify_rows=1, emit_bonus=false
  //        -> LITERAL TV == 0.0 (empirical TV < 0.015 over 40,000 Philox trials)!
  constexpr uint32_t kMcV = 3u;
  constexpr uint32_t kMcK = 2u;
  const double p_row0[kMcV] = {0.55, 0.30, 0.15};
  const double p_row1[kMcV][kMcV] = {
      {0.25, 0.50, 0.25},
      {0.60, 0.20, 0.20},
      {0.20, 0.30, 0.50},
  };
  float l_row0[kMcV]{};
  float l_row1[kMcV][kMcV]{};
  for (uint32_t a = 0u; a < kMcV; ++a) {
    l_row0[a] = static_cast<float>(std::log(p_row0[a]));
    for (uint32_t b = 0u; b < kMcV; ++b) {
      l_row1[a][b] = static_cast<float>(std::log(p_row1[a][b]));
    }
  }

  DraftStopConfig cfg = DraftStopConfig::blk40_default();
  cfg.use_drawn_qx = true;
  cfg.theta = {0.40f, 0.35f, 0.35f, 0.58f, 0.48f, 0.48f,
               0.41f, 0.19f, 0.19f, 0.19f, 0.19f, 0.19f};

  constexpr uint32_t kTrials = 40000u;
  std::mt19937_64 draw_rng(0x51C30003ULL);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  auto draw_cat = [&](const double* dist) -> uint32_t {
    const double u = u01(draw_rng);
    double acc = 0.0;
    for (uint32_t v = 0u; v < kMcV; ++v) {
      acc += dist[v];
      if (u <= acc) return v;
    }
    return kMcV - 1u;
  };

  ScopedEnvVar env_bv("ARCJET_BLOCK_VERIFY", "1");
  std::array<double, kMcV> emp_rowless_sp{};
  std::array<double, kMcV> emp_rowless_fl{};
  std::array<double, kMcV> emp_naive_sp{};

  const TokenSelectTopKOutput q_tk0 = make_prob_topk(p_row0, kMcV);
  const TokenSelectTopKOutput t_tk0 = make_logit_topk(l_row0, kMcV);
  TokenSelectTopKOutput q_tk1[kMcV]{};
  TokenSelectTopKOutput t_tk1[kMcV]{};
  for (uint32_t a = 0u; a < kMcV; ++a) {
    q_tk1[a] = make_prob_topk(p_row1[a], kMcV);
    t_tk1[a] = make_logit_topk(l_row1[a], kMcV);
  }

  for (uint32_t tr = 0u; tr < kTrials; ++tr) {
    const uint32_t d0 = draw_cat(p_row0);
    const uint32_t d1 = draw_cat(p_row1[d0]);
    const uint32_t drafts[kMcK] = {d0, d1};
    const TokenSelectTopKOutput q_rows[kMcK] = {q_tk0, q_tk1[d0]};
    const float max_q[kMcK] = {0.55f, static_cast<float>(*std::max_element(
                                          p_row1[d0], p_row1[d0] + kMcV))};
    const float drawn_qx[kMcK] = {static_cast<float>(p_row0[d0]),
                                  static_cast<float>(p_row1[d0][d1])};

    const DraftStopDecision sd = evaluate_draft_stop(cfg, max_q, drawn_qx, kMcK, /*sampled=*/true);

    // Prepare strictly `sd.verify_rows` target rows (1..3)!
    std::vector<TokenSelectTopKOutput> t_topk_rows(sd.verify_rows);
    std::vector<float> t_full_rows(static_cast<size_t>(sd.verify_rows) * kMcV);
    t_topk_rows[0] = t_tk0;
    for (uint32_t v = 0u; v < kMcV; ++v) t_full_rows[v] = l_row0[v];
    if (sd.verify_rows >= 2u) {
      t_topk_rows[1] = t_tk1[d0];
      for (uint32_t v = 0u; v < kMcV; ++v) t_full_rows[kMcV + v] = l_row1[d0][v];
    }
    if (sd.verify_rows >= 3u) {
      t_topk_rows[2] = t_tk0;  // bonus row after d1 (doesn't affect token 0 marginal)
      for (uint32_t v = 0u; v < kMcV; ++v) t_full_rows[2u * kMcV + v] = l_row0[v];
    }

    const uint64_t seed = 0xDEADBEEF12345678ULL;
    const uint32_t pos0 = tr * 4u;
    const VerifyDecision d_sp = verify_draft_stochastic_sparse_topk(
        drafts, q_rows, sd.verify_tokens, t_topk_rows.data(), 1.0f, 1.0f, kMcV, seed, pos0, 0.0f,
        sd.emit_bonus_at_leaf);
    bool used_fl = false;
    const VerifyDecision d_fl = verify_draft_stochastic_auto_topk_or_full(
        drafts, q_rows, sd.verify_tokens, nullptr, t_full_rows.data(), kMcV, 1.0f, 1.0f, 0u, 0.0f,
        seed, pos0, &used_fl, sd.emit_bonus_at_leaf);
    ASSERT_TRUE(used_fl);
    ASSERT_TRUE(!d_sp.emitted_tokens.empty());
    ASSERT_TRUE(!d_fl.emitted_tokens.empty());
    emp_rowless_sp[d_sp.emitted_tokens[0]] += 1.0 / static_cast<double>(kTrials);
    emp_rowless_fl[d_fl.emitted_tokens[0]] += 1.0 / static_cast<double>(kTrials);

    // Naive drop control: if truncated at depth 1 (d0 failed), drop d0 -> K=0, sample bonus row 0
    const uint32_t naive_k = sd.truncated ? (sd.stop_depth - 1u) : kMcK;
    std::vector<TokenSelectTopKOutput> t_naive(naive_k + 1u);
    t_naive[0] = t_tk0;
    if (naive_k >= 1u) t_naive[1] = t_tk1[d0];
    if (naive_k >= 2u) t_naive[2] = t_tk0;
    const VerifyDecision d_naive = verify_draft_stochastic_sparse_topk(
        drafts, q_rows, naive_k, t_naive.data(), 1.0f, 1.0f, kMcV, seed, pos0, 0.0f,
        /*emit_bonus_at_leaf=*/true);
    emp_naive_sp[d_naive.emitted_tokens[0]] += 1.0 / static_cast<double>(kTrials);
  }

  double tv_sp = 0.0, tv_fl = 0.0, tv_naive = 0.0;
  for (uint32_t v = 0u; v < kMcV; ++v) {
    tv_sp += std::fabs(emp_rowless_sp[v] - p_row0[v]);
    tv_fl += std::fabs(emp_rowless_fl[v] - p_row0[v]);
    tv_naive += std::fabs(emp_naive_sp[v] - p_row0[v]);
  }
  tv_sp *= 0.5;
  tv_fl *= 0.5;
  tv_naive *= 0.5;

  // Theoretical naive TV here is 0.45 * 0.55 = 0.2475; row-less leaf TV is 0.0 (MC SE ~ 0.0025).
  ASSERT_TRUE(tv_sp < 0.015);
  ASSERT_TRUE(tv_fl < 0.015);
  ASSERT_TRUE(tv_naive > 0.20);
}

// Slice 4a: Pure host confidence extraction from `TokenSelectTopKOutput` (sampled active-probs
// and greedy `z_all = z_all_hi + z_all_lo`) + fail-open on degenerate inputs.
ARCJET_TEST(slice4_extract_draft_topk_confidence_sampled_and_greedy) {
  using arcjet::models::qwen4::extract_draft_topk_confidence;
  using arcjet::xe::gemv::TokenSelectTopKOutput;

  // Sampled active probs (unnormalized weights 3, 1, 1 -> probs 0.6, 0.2, 0.2), drawn = non-argmax id 42
  TokenSelectTopKOutput sp{};
  sp.header.count = 3u;
  sp.header.total_valid = 3u;
  sp.candidates[0] = {3.0f, 10u};
  sp.candidates[1] = {1.0f, 42u};
  sp.candidates[2] = {1.0f, 99u};
  float max_q = 0.0f, drawn_qx = 0.0f;
  ASSERT_TRUE(extract_draft_topk_confidence(sp, 42u, /*is_sampled_probs=*/true, &max_q, &drawn_qx));
  ASSERT_TRUE(std::fabs(max_q - 0.6f) < 1e-6f);
  ASSERT_TRUE(std::fabs(drawn_qx - 0.2f) < 1e-6f);

  // Degenerate zero/NaN sampled row -> returns false, fail-open 1.0f
  TokenSelectTopKOutput bad_sp{};
  bad_sp.header.count = 1u;
  bad_sp.candidates[0] = {std::numeric_limits<float>::quiet_NaN(), 7u};
  ASSERT_TRUE(
      !extract_draft_topk_confidence(bad_sp, 7u, /*is_sampled_probs=*/true, &max_q, &drawn_qx));
  ASSERT_TRUE(std::fabs(max_q - 1.0f) < 1e-6f);
  ASSERT_TRUE(std::fabs(drawn_qx - 1.0f) < 1e-6f);

  // Greedy z_all row: z_all = 1.25 -> max_q = drawn_qx = 0.80
  TokenSelectTopKOutput gr{};
  gr.header.count = 1u;
  gr.header.total_valid = 100u;
  gr.header.z_all_hi = 1.25f;
  gr.header.z_all_lo = 0.0f;
  gr.candidates[0] = {9.5f, 123u};
  ASSERT_TRUE(
      extract_draft_topk_confidence(gr, 123u, /*is_sampled_probs=*/false, &max_q, &drawn_qx));
  ASSERT_TRUE(std::fabs(max_q - 0.8f) < 1e-6f);
  ASSERT_TRUE(std::fabs(drawn_qx - 0.8f) < 1e-6f);

  // Greedy invalid z_all (< 1.0 or count == 0) -> returns false, fail-open 1.0f
  TokenSelectTopKOutput bad_gr{};
  bad_gr.header.count = 1u;
  bad_gr.header.z_all_hi = 0.5f;
  ASSERT_TRUE(
      !extract_draft_topk_confidence(bad_gr, 0u, /*is_sampled_probs=*/false, &max_q, &drawn_qx));
  ASSERT_TRUE(std::fabs(max_q - 1.0f) < 1e-6f);
}

// Slice 4b: Allocation-free `ARCJET_DUMP_DRAFT_LOG` JSONL formatting & dormant-by-default hook.
ARCJET_TEST(slice4_draft_log_jsonl_formatting_and_dormant_env) {
  using arcjet::models::qwen4::format_draft_log_jsonl_line;
  using arcjet::models::qwen4::Qwen4MtpRunner;

  const float pmax[3] = {0.92f, 0.31f, std::numeric_limits<float>::quiet_NaN()};
  const float qx[3] = {0.92f, 0.18f, 1.5f};
  char buf[512]{};
  const size_t n = format_draft_log_jsonl_line(
      buf, sizeof(buf), /*pos0=*/64u, /*sampled=*/true, /*drafted_k=*/3u, /*verified_k=*/2u,
      /*verify_rows=*/2u, /*emit_bonus=*/false, /*accepted_len=*/2u, /*emitted_len=*/2u, pmax, qx);
  ASSERT_TRUE(n > 0u && n < sizeof(buf));
  ASSERT_EQ(buf[n - 1u], '\n');
  const std::string line(buf, n);
  ASSERT_TRUE(line.find("\"pos\":64") != std::string::npos);
  ASSERT_TRUE(line.find("\"depth\":[1,2,3]") != std::string::npos);
  ASSERT_TRUE(line.find("\"draft_pmax\":[0.920000,0.310000,0.000000]") != std::string::npos);
  ASSERT_TRUE(line.find("\"draft_qx\":[0.920000,0.180000,1.000000]") != std::string::npos);
  ASSERT_TRUE(line.find("\"accepted_len\":2") != std::string::npos);
  ASSERT_TRUE(line.find("\"emit_bonus\":0") != std::string::npos);

  // Tiny buffer truncation safety (no buffer overflow, always NUL-terminated)
  char tiny[16]{};
  const size_t tn = format_draft_log_jsonl_line(tiny, sizeof(tiny), 1u, false, 3u, 3u, 4u, true,
                                                1u, 2u, pmax, qx);
  ASSERT_TRUE(tn < sizeof(tiny));
  ASSERT_EQ(tiny[sizeof(tiny) - 1u], '\0');

  // Qwen4MtpRunner dormant when env unset; writes valid JSONL when opened explicitly.
  Qwen4MtpRunner runner;
  ASSERT_TRUE(!runner.draft_log_enabled());
  const std::string tmp_path = "/tmp/arcjet_test_draft_stop_log_slice4_" +
                               std::to_string(static_cast<long>(::getpid())) + ".jsonl";
  std::remove(tmp_path.c_str());
  ASSERT_TRUE(runner.open_draft_log(tmp_path.c_str()));
  ASSERT_TRUE(runner.draft_log_enabled());
  runner.record_draft_log_step(64u, true, 3u, 2u, 2u, false, 2u, 2u, pmax, qx);
  runner.close_draft_log();
  ASSERT_TRUE(!runner.draft_log_enabled());

  std::FILE* fp = std::fopen(tmp_path.c_str(), "r");
  ASSERT_TRUE(fp != nullptr);
  char read_buf[512]{};
  const size_t got_bytes = std::fread(read_buf, 1u, sizeof(read_buf) - 1u, fp);
  std::fclose(fp);
  std::remove(tmp_path.c_str());
  ASSERT_EQ(got_bytes, n);
  ASSERT_EQ(std::string(read_buf, got_bytes), line);
}

// Slice 4c: Runner wiring for causal sampled DFlash2 truncation and DraftStopConfig defaults.
ARCJET_TEST(slice4_runner_dflash2_sampled_causal_truncation_and_config) {
  using arcjet::DraftStopConfig;
  using arcjet::models::qwen4::Dflash2BlockResult;
  using arcjet::models::qwen4::Qwen4MtpRunner;

  Qwen4MtpRunner runner;
  // Default DraftStopPolicy is ON (`ARCJET_DRAFT_CONF_STOP=1` default) with row-less leaf active.
  ASSERT_TRUE(runner.draft_stop_config().enabled);
  ASSERT_TRUE(runner.draft_stop_config().use_drawn_qx);
  ASSERT_TRUE(std::fabs(runner.draft_stop_config().theta[0] - 0.38f) < 1e-6f);
  ASSERT_TRUE(std::fabs(runner.draft_stop_config().theta[3] - 0.58f) < 1e-6f);

  // Opt-out disables cleanly
  runner.set_draft_stop_config(DraftStopConfig::disabled());
  ASSERT_TRUE(!runner.draft_stop_config().enabled);

  // Sampled DFlash2 truncation uses strictly causal stopping and increments truncation counter.
  Dflash2BlockResult block{};
  block.count = 7u;
  block.has_top1_probs = true;
  const float drop_probs[7] = {0.96f, 0.94f, 0.08f, 0.05f, 0.04f, 0.03f, 0.02f};
  for (uint32_t i = 0u; i < 7u; ++i) {
    block.tokens[i] = 100u + i;
    block.top1_probs[i] = drop_probs[i];
  }
  const uint32_t k_eff = runner.apply_dflash2_confidence_truncation(block, /*sampled=*/true);
  ASSERT_EQ(k_eff, 2u);
  ASSERT_EQ(block.count, 2u);
  ASSERT_EQ(runner.stats().dflash2_truncations, uint64_t(1));

  Dflash2BlockResult hi{};
  hi.count = 7u;
  hi.has_top1_probs = true;
  for (uint32_t i = 0u; i < 7u; ++i) {
    hi.tokens[i] = 200u + i;
    hi.top1_probs[i] = 0.99f;
  }
  const uint32_t k_hi = runner.apply_dflash2_confidence_truncation(hi, /*sampled=*/true);
  ASSERT_EQ(k_hi, 7u);
  ASSERT_EQ(hi.count, 7u);
  ASSERT_EQ(runner.stats().dflash2_truncations, uint64_t(1));
}

// Review fix #1 (CRIT #56): Exact enumeration proving branching BV (truncated) vs LC (non-truncated)
// on post-sample `drawn_qx` leaks `TV ~ 0.080` under default `theta={0.38,0.38,0.38}`, whereas
// unified BV (or unified LC) on BOTH branches achieves literal `TV == 0.0` (`< 1e-12`), plus
// direct production tests of `v18_cascade_is_linear_blk40_neural` and
// `verify_v18_cascade_linear_sample_decision`!
ARCJET_TEST(fix1_cascade_bv_lc_mismatch_leak_vs_unified_tv0) {
  using arcjet::DraftStopConfig;
  using arcjet::DraftStopDecision;
  using arcjet::evaluate_draft_stop;
  using arcjet::models::qwen4::DraftNodeSource;
  using arcjet::models::qwen4::HybridCandidateTree;
  using arcjet::models::qwen4::NgramStage;
  using arcjet::models::qwen4::TreeNodeSource;
  using arcjet::models::qwen4::TreeVerifyDecision;
  using arcjet::models::qwen4::V18CascadeResult;
  using arcjet::models::qwen4::v18_cascade_is_linear_blk40_neural;
  using arcjet::models::qwen4::verify_v18_cascade_linear_sample_decision;
  using arcjet::xe::gemv::TokenSelectTopKOutput;

  // Peaked Markov table generator so realistic high-confidence chains reach full K=3 survival
  // (`>= 0.38`) while low-confidence draws truncate at depths 1..3 under default `blk40_default()`.
  auto make_peaked_table = [](std::mt19937_64& rng) {
    DistTable tbl{};
    std::uniform_int_distribution<uint32_t> dom_pick(0u, kEnumV - 1u);
    std::uniform_int_distribution<uint32_t> dom_w(6u, 36u);
    std::uniform_int_distribution<uint32_t> oth_w(1u, 6u);
    for (uint32_t r = 0u; r < kNumPrefixes; ++r) {
      const uint32_t dom = dom_pick(rng);
      double s = 0.0;
      for (uint32_t v = 0u; v < kEnumV; ++v) {
        tbl.rows[r][v] = static_cast<double>((v == dom) ? dom_w(rng) : oth_w(rng));
        s += tbl.rows[r][v];
      }
      for (uint32_t v = 0u; v < kEnumV; ++v) tbl.rows[r][v] /= s;
    }
    return tbl;
  };

  const DraftStopConfig cfg = DraftStopConfig::blk40_default();  // theta={0.38, 0.38, 0.38, ...}
  std::mt19937_64 rng(0xB1C2D3E4ULL);
  double max_tv_mismatch = 0.0;
  double max_tv_unified_bv = 0.0;
  double max_tv_unified_lc = 0.0;
  uint32_t trunc_hits = 0u;
  uint32_t full_hits = 0u;

  constexpr uint32_t kInstances = 60u;
  for (uint32_t it = 0u; it < kInstances; ++it) {
    const DistTable p = make_random_table(rng, /*parallel_only=*/false);
    const DistTable q = make_peaked_table(rng);

    auto extract_features = [&](const uint32_t* x, float* max_q, float* drawn_qx) {
      for (uint32_t j = 0u; j < kEnumK; ++j) {
        const auto& row = q.rows[prefix_idx(x, j)];
        max_q[j] = static_cast<float>(*std::max_element(row.begin(), row.end()));
        drawn_qx[j] = static_cast<float>(row[x[j]]);
      }
    };

    // Buggy split: BV on truncated, LC on non-truncated -> leaks TV (~0.080)!
    max_tv_mismatch = std::max(
        max_tv_mismatch,
        exact_tv_distance(p, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_q[kEnumK]{}, drawn_qx[kEnumK]{};
          extract_features(x, max_q, drawn_qx);
          const DraftStopDecision d =
              evaluate_draft_stop(cfg, max_q, drawn_qx, kEnumK, /*sampled=*/true);
          if (d.truncated) {
            ++trunc_hits;
            enumerate_block_verify(x, d.verify_tokens, q, p, d.emit_bonus_at_leaf, out);
          } else {
            ++full_hits;
            enumerate_leviathan_chen(x, d.verify_tokens, q, p, d.emit_bonus_at_leaf, out);
          }
        }));

    // Fixed unified BV: BV on BOTH truncated and non-truncated -> literal TV == 0.0!
    max_tv_unified_bv = std::max(
        max_tv_unified_bv,
        exact_tv_distance(p, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_q[kEnumK]{}, drawn_qx[kEnumK]{};
          extract_features(x, max_q, drawn_qx);
          const DraftStopDecision d =
              evaluate_draft_stop(cfg, max_q, drawn_qx, kEnumK, /*sampled=*/true);
          enumerate_block_verify(x, d.verify_tokens, q, p, d.emit_bonus_at_leaf, out);
        }));

    // Fixed unified LC (ARCJET_BLOCK_VERIFY=0): LC on BOTH branches -> literal TV == 0.0!
    max_tv_unified_lc = std::max(
        max_tv_unified_lc,
        exact_tv_distance(p, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
          float max_q[kEnumK]{}, drawn_qx[kEnumK]{};
          extract_features(x, max_q, drawn_qx);
          const DraftStopDecision d =
              evaluate_draft_stop(cfg, max_q, drawn_qx, kEnumK, /*sampled=*/true);
          enumerate_leviathan_chen(x, d.verify_tokens, q, p, d.emit_bonus_at_leaf, out);
        }));
  }

  ASSERT_TRUE(trunc_hits > 0u);
  ASSERT_TRUE(full_hits > 0u);
  ASSERT_TRUE(max_tv_mismatch > 0.05);
  ASSERT_TRUE(max_tv_unified_bv < 1e-12);
  ASSERT_TRUE(max_tv_unified_lc < 1e-12);

  // Predicate checks for `v18_cascade_is_linear_blk40_neural`:
  V18CascadeResult cres{};
  cres.used_blk40_fallback = true;
  cres.tree.is_tree = false;
  cres.stage = NgramStage::kNone;
  cres.mtp_kv_written = 3u;
  cres.proposal.node_has_neural_draft[0] = true;
  cres.proposal.node_has_neural_draft[1] = true;
  cres.proposal.node_has_neural_draft[2] = true;
  ASSERT_TRUE(v18_cascade_is_linear_blk40_neural(cres, 3u));
  // Missing neural draft prob at depth 2 -> false
  cres.proposal.node_has_neural_draft[2] = false;
  ASSERT_TRUE(!v18_cascade_is_linear_blk40_neural(cres, 3u));
  cres.proposal.node_has_neural_draft[2] = true;
  // Stage 3 N-gram graft -> false
  cres.stage = NgramStage::kStage3LeafGraft;
  ASSERT_TRUE(!v18_cascade_is_linear_blk40_neural(cres, 3u));
  cres.stage = NgramStage::kNone;
  // Branched tree -> false
  cres.tree.is_tree = true;
  ASSERT_TRUE(!v18_cascade_is_linear_blk40_neural(cres, 3u));

  // Direct end-to-end Philox check on production `verify_v18_cascade_linear_sample_decision`
  // exercising BOTH `stop_dec.truncated == true` and `false` under BOTH BV=1 and BV=0!
  auto make_prob_topk = [](const double* probs, uint32_t V) {
    TokenSelectTopKOutput tk{};
    tk.header.count = V;
    tk.header.total_valid = V;
    for (uint32_t v = 0u; v < V; ++v) {
      tk.candidates[v].id = v;
      tk.candidates[v].logit = static_cast<float>(probs[v]);
    }
    return tk;
  };
  auto make_logit_topk = [](const double* probs, uint32_t V) {
    TokenSelectTopKOutput tk{};
    tk.header.count = V;
    tk.header.total_valid = V;
    std::vector<std::pair<float, uint32_t>> pairs(V);
    float max_l = -1e30f;
    for (uint32_t v = 0u; v < V; ++v) {
      const float l = static_cast<float>(std::log(probs[v]));
      pairs[v] = {l, v};
      if (l > max_l) max_l = l;
    }
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    });
    double z = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
      tk.candidates[v].logit = pairs[v].first;
      tk.candidates[v].id = pairs[v].second;
      z += std::exp(static_cast<double>(pairs[v].first - max_l));
    }
    tk.header.z_all_hi = static_cast<float>(z);
    tk.header.z_all_lo = static_cast<float>(z - static_cast<double>(tk.header.z_all_hi));
    return tk;
  };

  // Deliberately skewed (p != q) 2-step Markov pair where d0=0 passes (0.80), d1=0 passes
  // (0.80*0.80=0.64 >= 0.38 -> non-truncated), while d1=1 fails (0.80*0.10=0.08 < 0.38 -> truncated
  // at depth 2)! If truncated ran BV while non-truncated ran LC, token-0 marginal would drift!
  const double q0[kEnumV] = {0.80, 0.15, 0.05};
  const double q1[kEnumV][kEnumV] = {
      {0.80, 0.10, 0.10},
      {0.70, 0.20, 0.10},
      {0.60, 0.30, 0.10},
  };
  const double p0[kEnumV] = {0.25, 0.50, 0.25};
  const double p1[kEnumV][kEnumV] = {
      {0.15, 0.70, 0.15},
      {0.50, 0.25, 0.25},
      {0.20, 0.20, 0.60},
  };
  const TokenSelectTopKOutput q_tk0 = make_prob_topk(q0, kEnumV);
  const TokenSelectTopKOutput t_tk0 = make_logit_topk(p0, kEnumV);
  TokenSelectTopKOutput q_tk1[kEnumV]{};
  TokenSelectTopKOutput t_tk1[kEnumV]{};
  for (uint32_t a = 0u; a < kEnumV; ++a) {
    q_tk1[a] = make_prob_topk(q1[a], kEnumV);
    t_tk1[a] = make_logit_topk(p1[a], kEnumV);
  }

  for (int bv = 0; bv <= 1; ++bv) {
    ScopedEnvVar env_bv("ARCJET_BLOCK_VERIFY", bv ? "1" : "0");
    std::mt19937_64 mc_rng(0x5A11CED1ULL + static_cast<uint64_t>(bv));
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    auto draw_cat = [&](const double* dist) -> uint32_t {
      const double u = u01(mc_rng);
      double acc = 0.0;
      for (uint32_t v = 0u; v < kEnumV; ++v) {
        acc += dist[v];
        if (u <= acc) return v;
      }
      return kEnumV - 1u;
    };
    constexpr uint32_t kTrials = 40000u;
    std::array<double, kEnumV> emp{};
    std::vector<uint32_t> scratch;
    scratch.reserve(4u);
    uint32_t seen_trunc = 0u, seen_full = 0u;
    for (uint32_t tr = 0u; tr < kTrials; ++tr) {
      const uint32_t d0 = draw_cat(q0);
      const uint32_t d1 = draw_cat(q1[d0]);
      const float max_q[2] = {0.80f, static_cast<float>(*std::max_element(q1[d0], q1[d0] + kEnumV))};
      const float drawn_qx[2] = {static_cast<float>(q0[d0]), static_cast<float>(q1[d0][d1])};
      const DraftStopDecision sd = evaluate_draft_stop(cfg, max_q, drawn_qx, 2u, /*sampled=*/true);
      if (sd.truncated) ++seen_trunc;
      else ++seen_full;

      HybridCandidateTree tree{};
      tree.active_b = 3u;
      tree.tokens[0] = 0u;
      tree.tokens[1] = d0;
      tree.tokens[2] = d1;
      tree.source[0] = TreeNodeSource::kRoot;
      tree.source[1] = TreeNodeSource::kMtpPrimary;
      tree.source[2] = TreeNodeSource::kMtpPrimary;

      const TokenSelectTopKOutput d_probs[2] = {q_tk0, q_tk1[d0]};
      std::vector<TokenSelectTopKOutput> t_rows(sd.verify_rows);
      t_rows[0] = t_tk0;
      if (sd.verify_rows >= 2u) t_rows[1] = t_tk1[d0];
      if (sd.verify_rows >= 3u) t_rows[2] = t_tk0;

      const TreeVerifyDecision dec = verify_v18_cascade_linear_sample_decision(
          tree, d_probs, sd.verify_tokens, sd.verify_rows, sd.emit_bonus_at_leaf, t_rows.data(),
          /*temperature=*/1.0f, /*top_p=*/1.0f, /*top_k=*/kEnumV, /*seed64=*/0x1122334455ULL,
          /*pos0=*/tr * 4u, /*min_p=*/0.0f, /*constraint=*/nullptr, scratch);
      ASSERT_EQ(dec.commit_n, static_cast<uint32_t>(dec.emitted_tokens.size()));
      emp[dec.emitted_tokens[0]] += 1.0 / static_cast<double>(kTrials);
    }
    ASSERT_TRUE(seen_trunc > 0u);
    ASSERT_TRUE(seen_full > 0u);
    double tv = 0.0;
    for (uint32_t v = 0u; v < kEnumV; ++v) tv += std::fabs(emp[v] - p0[v]);
    tv *= 0.5;
    ASSERT_TRUE(tv < 0.015);
  }
}

// Review fix #2 (MAJ #56/#62): Dormant TokenConstraint activating mid-burst (ToolCallGuard /
// ForceCloseThinkConstraint) MUST truncate tail tokens on BOTH greedy AND sampled truncated
// cascade bursts (including row-less leaf full accept!).
ARCJET_TEST(fix2_dormant_constraint_truncates_cascade_bursts_greedy_and_sampled) {
  using arcjet::TokenConstraint;
  using arcjet::models::qwen4::HybridCandidateTree;
  using arcjet::models::qwen4::TreeNodeSource;
  using arcjet::models::qwen4::TreeVerifyDecision;
  using arcjet::models::qwen4::verify_v18_cascade_linear_greedy_decision;
  using arcjet::models::qwen4::verify_v18_cascade_linear_sample_decision;
  using arcjet::xe::gemv::TokenSelectTopKOutput;

  class DormantTriggerConstraint final : public TokenConstraint {
   public:
    explicit DormantTriggerConstraint(uint32_t trigger_tok, uint32_t only_allowed_after)
        : trigger_(trigger_tok), allowed_after_(only_allowed_after) {}
    bool active() const noexcept override { return active_; }
    bool allows(uint32_t token) const noexcept override {
      return !active_ || token == allowed_after_;
    }
    void accept(uint32_t token) noexcept override {
      accepted.push_back(token);
      if (token == trigger_) active_ = true;
    }
    uint32_t allowed_prefix(const uint32_t* tokens, uint32_t n) const noexcept override {
      bool act = active_;
      for (uint32_t i = 0u; i < n; ++i) {
        if (act && tokens[i] != allowed_after_) return i;
        if (tokens[i] == trigger_) act = true;
      }
      return n;
    }
    uint32_t propose_drafts(uint32_t*, uint32_t) const override { return 0u; }
    uint32_t fallback_token() const noexcept override { return allowed_after_; }

    std::vector<uint32_t> accepted;

   private:
    uint32_t trigger_ = 0u;
    uint32_t allowed_after_ = 0u;
    bool active_ = false;
  };

  constexpr uint32_t kTrig = 248058u;  // <tool_call>
  constexpr uint32_t kLegalAfter = 77u;

  // Build linear 4-node tree: root=10 -> d0=11 -> d1=kTrig -> d2=99 (illegal once active!)
  HybridCandidateTree tree{};
  tree.active_b = 4u;
  tree.tokens[0] = 10u;
  tree.tokens[1] = 11u;
  tree.tokens[2] = kTrig;
  tree.tokens[3] = 99u;
  tree.source[0] = TreeNodeSource::kRoot;
  tree.source[1] = TreeNodeSource::kMtpPrimary;
  tree.source[2] = TreeNodeSource::kMtpPrimary;
  tree.source[3] = TreeNodeSource::kMtpPrimary;

  // 1. Greedy truncated burst (verify_tokens = 2 -> verify_rows = 3, full accept emits [11, kTrig, 99]):
  //    kTrig at index 1 activates constraint -> MUST drop bonus token 99!
  {
    DormantTriggerConstraint c(kTrig, kLegalAfter);
    const uint32_t argmax[3] = {11u, kTrig, 99u};
    const TreeVerifyDecision dec =
        verify_v18_cascade_linear_greedy_decision(tree, /*verify_tokens=*/2u, argmax, &c);
    ASSERT_EQ(static_cast<uint32_t>(dec.emitted_tokens.size()), 2u);
    ASSERT_EQ(dec.emitted_tokens[0], 11u);
    ASSERT_EQ(dec.emitted_tokens[1], kTrig);
    ASSERT_EQ(dec.commit_n, 2u);
    ASSERT_EQ(dec.accepted_count, 1u);
    ASSERT_EQ(dec.terminal_node, 1u);
    ASSERT_EQ(dec.path_nodes[0], uint8_t(0u));
    ASSERT_EQ(dec.path_nodes[1], uint8_t(1u));
    ASSERT_EQ(dec.path_nodes[2], uint8_t(0xFu));
    ASSERT_TRUE(c.active());
    ASSERT_EQ(c.accepted.size(), size_t(2u));
    ASSERT_EQ(c.accepted[0], 11u);
    ASSERT_EQ(c.accepted[1], kTrig);
  }

  // 2. Sampled truncated row-less leaf burst (`emit_bonus_at_leaf = false`, verify_tokens = 3,
  //    verify_rows = 3): full accept on p == q == point-mass at [11, kTrig, 99] ->
  //    MUST truncate after kTrig (dropping 99 from emitted_tokens, commit_n, AND constraint)!
  auto make_onehot_prob = [](uint32_t tok) {
    TokenSelectTopKOutput tk{};
    tk.header.count = 1u;
    tk.header.total_valid = 1u;
    tk.candidates[0] = {1.0f, tok};
    return tk;
  };
  auto make_onehot_logit = [](uint32_t tok) {
    TokenSelectTopKOutput tk{};
    tk.header.count = 1u;
    tk.header.total_valid = 1u;
    tk.header.z_all_hi = 1.0f;
    tk.candidates[0] = {10.0f, tok};
    return tk;
  };
  const TokenSelectTopKOutput d_probs[3] = {make_onehot_prob(11u), make_onehot_prob(kTrig),
                                            make_onehot_prob(99u)};
  const TokenSelectTopKOutput t_rows[3] = {make_onehot_logit(11u), make_onehot_logit(kTrig),
                                           make_onehot_logit(99u)};
  std::vector<uint32_t> scratch;
  scratch.reserve(4u);

  {
    ScopedEnvVar env_bv("ARCJET_BLOCK_VERIFY", "1");
    DormantTriggerConstraint c(kTrig, kLegalAfter);
    const TreeVerifyDecision dec = verify_v18_cascade_linear_sample_decision(
        tree, d_probs, /*verify_tokens=*/3u, /*verify_rows=*/3u, /*emit_bonus_at_leaf=*/false,
        t_rows, 1.0f, 1.0f, 10u, 0x1234ULL, 50u, 0.0f, &c, scratch);
    ASSERT_EQ(static_cast<uint32_t>(dec.emitted_tokens.size()), 2u);
    ASSERT_EQ(dec.emitted_tokens[0], 11u);
    ASSERT_EQ(dec.emitted_tokens[1], kTrig);
    ASSERT_EQ(dec.commit_n, 2u);
    ASSERT_EQ(dec.accepted_count, 1u);
    ASSERT_EQ(dec.terminal_node, 1u);
    ASSERT_EQ(dec.path_nodes[2], uint8_t(0xFu));
    ASSERT_TRUE(c.active());
    ASSERT_EQ(c.accepted.size(), size_t(2u));
    ASSERT_EQ(c.accepted[1], kTrig);
  }

  // 3. Same row-less leaf full accept when trigger does NOT occur -> keeps all 3 tokens,
  //    commit_n == 3, accepted_count == 3 (no bonus!).
  {
    ScopedEnvVar env_bv("ARCJET_BLOCK_VERIFY", "1");
    DormantTriggerConstraint c(/*trigger_tok=*/999999u, kLegalAfter);
    const TreeVerifyDecision dec = verify_v18_cascade_linear_sample_decision(
        tree, d_probs, /*verify_tokens=*/3u, /*verify_rows=*/3u, /*emit_bonus_at_leaf=*/false,
        t_rows, 1.0f, 1.0f, 10u, 0x1234ULL, 50u, 0.0f, &c, scratch);
    ASSERT_EQ(static_cast<uint32_t>(dec.emitted_tokens.size()), 3u);
    ASSERT_EQ(dec.commit_n, 3u);
    ASSERT_EQ(dec.accepted_count, 3u);
    ASSERT_EQ(dec.terminal_node, 2u);
    ASSERT_TRUE(!c.active());
    ASSERT_EQ(c.accepted.size(), size_t(3u));
  }
}

// Review fix #3 (MAJ #62): Compact 24-byte `DraftGreedyConfRow`, `0xFFFFFFFFu` sentinel for
// `actual_k == 0` (all-`-Inf`/NaN), and confidence extraction parity.
ARCJET_TEST(fix3_compact_greedy_conf_row_sentinel_and_extraction) {
  using arcjet::models::qwen4::DraftGreedyConfRow;
  using arcjet::models::qwen4::extract_draft_greedy_confidence;
  using arcjet::models::qwen4::make_draft_greedy_conf_sentinel;
  using arcjet::xe::gemv::kTokenSelectInvalidId;
  using arcjet::xe::gemv::token_select_topk_copy_bytes;

  ASSERT_EQ(sizeof(DraftGreedyConfRow), size_t(24u));
  ASSERT_EQ(sizeof(DraftGreedyConfRow), token_select_topk_copy_bytes(1u));

  // Sentinel pre-seed guarantees actual_k == 0 produces 0xFFFFFFFFu (never stale scratch ID)
  // and fail-open confidence 1.0f.
  const DraftGreedyConfRow sentinel = make_draft_greedy_conf_sentinel();
  ASSERT_EQ(sentinel.header.count, 0u);
  ASSERT_EQ(sentinel.top0.id, kTokenSelectInvalidId);
  float pmax = 0.0f, qx = 0.0f;
  ASSERT_TRUE(!extract_draft_greedy_confidence(sentinel, &pmax, &qx));
  ASSERT_TRUE(std::fabs(pmax - 1.0f) < 1e-6f);
  ASSERT_TRUE(std::fabs(qx - 1.0f) < 1e-6f);

  // Valid compact row: z_all = 1.60 + 0.40 = 2.00 -> pmax = qx = 0.50
  DraftGreedyConfRow valid{};
  valid.header.count = 1u;
  valid.header.total_valid = 500u;
  valid.header.z_all_hi = 1.60f;
  valid.header.z_all_lo = 0.40f;
  valid.top0 = {8.25f, 42u};
  ASSERT_TRUE(extract_draft_greedy_confidence(valid, &pmax, &qx));
  ASSERT_TRUE(std::fabs(pmax - 0.5f) < 1e-6f);
  ASSERT_TRUE(std::fabs(qx - 0.5f) < 1e-6f);

  // Degenerate NaN z_all fails open cleanly
  DraftGreedyConfRow bad = valid;
  bad.header.z_all_hi = std::numeric_limits<float>::quiet_NaN();
  ASSERT_TRUE(!extract_draft_greedy_confidence(bad, &pmax, &qx));
  ASSERT_TRUE(std::fabs(pmax - 1.0f) < 1e-6f);
}

// Review fix #4 (MIN #56/#62): Strict env parsing + `ARCJET_DRAFT_CONF_STOP_LOGIT` calibration,
// `open_draft_log`/`close_draft_log` graph invalidation, `dflash2_truncations` counter preservation,
// truncated non-cascade MTP KV upkeep elimination, and zero-alloc `*_into` stochastic verifier.
ARCJET_TEST(fix4_strict_env_parsing_and_runner_invalidation_and_dflash2_trunc_counter) {
  using arcjet::apply_draft_stop_env;
  using arcjet::DraftStopConfig;
  using arcjet::DraftStopEnvStatus;
  using arcjet::models::qwen4::Dflash2BlockResult;
  using arcjet::models::qwen4::MtpDecodeKvUpkeepPlan;
  using arcjet::models::qwen4::plan_mtp_decode_kv_upkeep;
  using arcjet::models::qwen4::plan_tree_mtp_kv_upkeep;
  using arcjet::models::qwen4::Qwen4MtpRunner;
  using arcjet::models::qwen4::SparseProb;
  using arcjet::models::qwen4::verify_draft_stochastic_auto_topk_or_full_into;
  using arcjet::xe::gemv::TokenSelectTopKOutput;

  // 1. Consecutive commas, leading/trailing commas, trailing junk, negative theta, invalid mode/
  //    enabled/logit MUST be rejected atomically with explicit status flags!
  DraftStopConfig cfg = DraftStopConfig::blk40_default();
  const auto orig_theta = cfg.theta;
  DraftStopEnvStatus st = apply_draft_stop_env(cfg, nullptr, nullptr, "0.3,,0.5");
  ASSERT_TRUE(!st.theta_valid && !st.all_valid());
  ASSERT_TRUE(std::fabs(cfg.theta[0] - orig_theta[0]) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.theta[1] - orig_theta[1]) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.theta[2] - orig_theta[2]) < 1e-6f);

  st = apply_draft_stop_env(cfg, nullptr, nullptr, "0.38x");
  ASSERT_TRUE(!st.theta_valid);
  ASSERT_TRUE(std::fabs(cfg.theta[0] - orig_theta[0]) < 1e-6f);

  st = apply_draft_stop_env(cfg, nullptr, nullptr, ",0.2");
  ASSERT_TRUE(!st.theta_valid);
  ASSERT_TRUE(std::fabs(cfg.theta[0] - orig_theta[0]) < 1e-6f);

  st = apply_draft_stop_env(cfg, nullptr, nullptr, "0.2,");
  ASSERT_TRUE(!st.theta_valid);
  ASSERT_TRUE(std::fabs(cfg.theta[0] - orig_theta[0]) < 1e-6f);

  st = apply_draft_stop_env(cfg, nullptr, nullptr, "-0.1,0.2");
  ASSERT_TRUE(!st.theta_valid);
  ASSERT_TRUE(std::fabs(cfg.theta[0] - orig_theta[0]) < 1e-6f);

  st = apply_draft_stop_env(cfg, "bogus", "badmode", nullptr, "0.5");
  ASSERT_TRUE(!st.enabled_valid);
  ASSERT_TRUE(!st.mode_valid);
  ASSERT_TRUE(!st.logit_valid);
  ASSERT_TRUE(cfg.enabled);
  ASSERT_TRUE(cfg.use_drawn_qx);

  // Valid `ARCJET_DRAFT_CONF_STOP_LOGIT` formats:
  //   a) 2 values ("slope,bias") -> broadcasts bias across all depths, slope_log_qx = 0
  st = apply_draft_stop_env(cfg, "1", "rowless", "0.35, 0.42", "0.85,-0.25");
  ASSERT_TRUE(st.all_valid());
  ASSERT_TRUE(std::fabs(cfg.theta[0] - 0.35f) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.theta[1] - 0.42f) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.slope_logit_maxq - 0.85f) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.slope_log_qx - 0.0f) < 1e-6f);
  for (uint32_t d = 0u; d < arcjet::kDraftStopMaxDepth; ++d) {
    ASSERT_TRUE(std::fabs(cfg.bias[d] - (-0.25f)) < 1e-6f);
  }
  //   b) 3 values ("slope_maxq,slope_qx,bias") -> sets both slopes, broadcasts bias
  st = apply_draft_stop_env(cfg, nullptr, nullptr, nullptr, "0.65,0.85,0.15");
  ASSERT_TRUE(st.all_valid());
  ASSERT_TRUE(std::fabs(cfg.slope_logit_maxq - 0.65f) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.slope_log_qx - 0.85f) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.bias[5] - 0.15f) < 1e-6f);
  //   c) 5 values ("slope_maxq,slope_qx,b0,b1,b2") -> per-depth biases
  st = apply_draft_stop_env(cfg, nullptr, nullptr, nullptr, "0.70,0.50,0.30,0.10,-0.20");
  ASSERT_TRUE(st.all_valid());
  ASSERT_TRUE(std::fabs(cfg.slope_logit_maxq - 0.70f) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.slope_log_qx - 0.50f) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.bias[0] - 0.30f) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.bias[1] - 0.10f) < 1e-6f);
  ASSERT_TRUE(std::fabs(cfg.bias[2] - (-0.20f)) < 1e-6f);
  //   d) Malformed logit leaves calibrated config untouched
  st = apply_draft_stop_env(cfg, nullptr, nullptr, nullptr, "0.9,0.2x");
  ASSERT_TRUE(!st.logit_valid);
  ASSERT_TRUE(std::fabs(cfg.slope_logit_maxq - 0.70f) < 1e-6f);

  // 2. open_draft_log() / close_draft_log() MUST invalidate graphs when draft_stop_cfg_.enabled == false!
  Qwen4MtpRunner runner;
  runner.set_draft_stop_config(DraftStopConfig::disabled());
  const uint64_t inv0 = runner.graph_invalidations();
  const std::string log_path = "/tmp/arcjet_test_draft_log_inv_" +
                               std::to_string(static_cast<long>(::getpid())) + ".jsonl";
  std::remove(log_path.c_str());
  ASSERT_TRUE(runner.open_draft_log(log_path.c_str()));
  ASSERT_TRUE(runner.graph_invalidations() > inv0);
  const uint64_t inv1 = runner.graph_invalidations();
  runner.close_draft_log();
  ASSERT_TRUE(runner.graph_invalidations() > inv1);
  std::remove(log_path.c_str());

  // 3. stats_.dflash2_truncations MUST NOT be clobbered when greedy runs after sampled truncation!
  Dflash2BlockResult b_samp{};
  b_samp.count = 7u;
  b_samp.has_top1_probs = true;
  const float drop_probs[7] = {0.96f, 0.94f, 0.08f, 0.05f, 0.04f, 0.03f, 0.02f};
  for (uint32_t i = 0u; i < 7u; ++i) {
    b_samp.tokens[i] = 10u + i;
    b_samp.top1_probs[i] = drop_probs[i];
  }
  ASSERT_EQ(runner.apply_dflash2_confidence_truncation(b_samp, /*sampled=*/true), 2u);
  ASSERT_EQ(runner.stats().dflash2_truncations, uint64_t(1));

  Dflash2BlockResult b_gr_hi{};
  b_gr_hi.count = 7u;
  b_gr_hi.has_top1_probs = true;
  for (uint32_t i = 0u; i < 7u; ++i) {
    b_gr_hi.tokens[i] = 20u + i;
    b_gr_hi.top1_probs[i] = 0.99f;
  }
  ASSERT_EQ(runner.apply_dflash2_confidence_truncation(b_gr_hi, /*sampled=*/false), 7u);
  ASSERT_EQ(runner.stats().dflash2_truncations, uint64_t(1));

  Dflash2BlockResult b_gr_drop{};
  b_gr_drop.count = 7u;
  b_gr_drop.has_top1_probs = true;
  for (uint32_t i = 0u; i < 7u; ++i) {
    b_gr_drop.tokens[i] = 30u + i;
    b_gr_drop.top1_probs[i] = drop_probs[i];
  }
  ASSERT_TRUE(runner.apply_dflash2_confidence_truncation(b_gr_drop, /*sampled=*/false) < 7u);
  ASSERT_EQ(runner.stats().dflash2_truncations, uint64_t(2));

  runner.reset_stats();
  ASSERT_EQ(runner.stats().dflash2_truncations, uint64_t(2));

  // 4. Truncated non-cascade full accept with `mtp_kv_written_override = drafted_k`:
  //    Without override, `plan_mtp_decode_kv_upkeep` falsely flags slot `pos0 + M - 2` as an
  //    unwritten bonus slot; WITH override = drafted_k (3), `plan_tree_mtp_kv_upkeep` sees all
  //    committed slots are already populated -> zero extra GPU submits & zero spurious zeroing!
  {
    const uint32_t pos0 = 20u;
    const uint32_t old_mtp_seq = 19u;
    const uint32_t drafted_k = 3u;
    // Greedy truncated (K=1, M=2, full accept -> commit_n=2) OR row-less leaf (J=2, M=2 -> commit_n=2):
    const MtpDecodeKvUpkeepPlan buggy_no_override =
        plan_mtp_decode_kv_upkeep(true, true, /*skipped=*/false, pos0, /*M=*/2u, /*acc=*/1u,
                                  old_mtp_seq, 1024u);
    ASSERT_TRUE(buggy_no_override.run);
    uint32_t valid_end = 0u;
    const MtpDecodeKvUpkeepPlan fixed_j2 = plan_tree_mtp_kv_upkeep(
        true, pos0, /*commit_n=*/2u, old_mtp_seq, drafted_k, false, 1024u, &valid_end);
    ASSERT_TRUE(!fixed_j2.run);
    ASSERT_EQ(valid_end, pos0 + 1u);

    // Row-less leaf at last depth (J=3, M=3, full accept -> commit_n=3, new_mtp_seq=22 == 19 + 3):
    const MtpDecodeKvUpkeepPlan fixed_j3 = plan_tree_mtp_kv_upkeep(
        true, pos0, /*commit_n=*/3u, old_mtp_seq, drafted_k, false, 1024u, &valid_end);
    ASSERT_TRUE(!fixed_j3.run);
    ASSERT_EQ(valid_end, pos0 + 2u);

    // Non-truncated full accept (K=3, M=4 -> commit_n=4, new_mtp_seq=23 > 19 + 3): STILL runs 1-row upkeep!
    const MtpDecodeKvUpkeepPlan full_k3 = plan_tree_mtp_kv_upkeep(
        true, pos0, /*commit_n=*/4u, old_mtp_seq, drafted_k, false, 1024u, &valid_end);
    ASSERT_TRUE(full_k3.run);
    ASSERT_EQ(full_k3.rows, 1u);
    ASSERT_EQ(full_k3.slot_lo, pos0 + 2u);
  }

  // 5. Zero steady-state heap allocations in `verify_draft_stochastic_auto_topk_or_full_into`
  //    on BOTH sparse top-K and full-logits paths (CODING_STANDARDS.md §1.5)!
  {
    constexpr uint32_t V = 4u;
    constexpr uint32_t K = 3u;
    const uint32_t drafts[K] = {0u, 1u, 2u};
    TokenSelectTopKOutput q_rows[K]{};
    TokenSelectTopKOutput t_topk[K]{};
    float t_full[K * V]{};
    for (uint32_t j = 0u; j < K; ++j) {
      q_rows[j].header.count = V;
      q_rows[j].header.total_valid = V;
      t_topk[j].header.count = V;
      t_topk[j].header.total_valid = V;
      t_topk[j].header.z_all_hi = 4.0f;
      for (uint32_t v = 0u; v < V; ++v) {
        q_rows[j].candidates[v] = {0.25f, v};
        t_topk[j].candidates[v] = {0.0f, v};
        t_full[j * V + v] = 0.0f;
      }
    }
    std::vector<uint32_t> emitted;
    emitted.reserve(8u);
    std::vector<std::pair<uint32_t, float>> cands_sc;
    std::vector<SparseProb> tprobs_sc;
    std::vector<SparseProb> resid_sc;
    cands_sc.reserve(64u);
    tprobs_sc.reserve(64u);
    resid_sc.reserve(64u);

    ScopedEnvVar env_bv("ARCJET_BLOCK_VERIFY", "1");
    g_tv0_allocs.store(0u, std::memory_order_relaxed);
    g_tv0_count_allocs.store(true, std::memory_order_relaxed);
    bool used_full = true;
    const uint32_t acc_sp = verify_draft_stochastic_auto_topk_or_full_into(
        drafts, q_rows, K, t_topk, t_full, V, 1.0f, 1.0f, V, 0.0f, 0xABCDULL, 10u, emitted,
        &used_full, /*emit_bonus_at_leaf=*/false, &cands_sc, &tprobs_sc, &resid_sc);
    const uint32_t acc_fl = verify_draft_stochastic_auto_topk_or_full_into(
        drafts, q_rows, K, nullptr, t_full, V, 1.0f, 1.0f, 0u, 0.0f, 0xABCDULL, 10u, emitted,
        &used_full, /*emit_bonus_at_leaf=*/false, &cands_sc, &tprobs_sc, &resid_sc);
    g_tv0_count_allocs.store(false, std::memory_order_relaxed);
    ASSERT_EQ(g_tv0_allocs.load(std::memory_order_relaxed), uint64_t(0));
    ASSERT_EQ(acc_sp, K);
    ASSERT_EQ(acc_fl, K);
    ASSERT_TRUE(used_full);
    ASSERT_EQ(static_cast<uint32_t>(emitted.size()), K);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
