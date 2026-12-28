#include "test_harness.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <vector>

#include "arcjet/block_verify.h"
#include "arcjet/draft_stop_policy.h"
#include "mtp_runner.h"

namespace {
std::atomic<bool> g_bv_count_allocs{false};
std::atomic<uint64_t> g_bv_allocs{0};
}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_BV_TEST_NOINLINE __attribute__((noinline))
#else
#define ARCJET_BV_TEST_NOINLINE
#endif
ARCJET_BV_TEST_NOINLINE void* operator new(std::size_t n) {
  if (g_bv_count_allocs.load(std::memory_order_relaxed)) {
    g_bv_allocs.fetch_add(1u, std::memory_order_relaxed);
  }
  if (void* p = std::malloc(n == 0u ? 1u : n)) return p;
  throw std::bad_alloc();
}
ARCJET_BV_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_BV_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    if (const char* cur = std::getenv(name); cur != nullptr) {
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

// Generic exact autoregressive probability table for small V-token, depth-K models.
// Enumerates all V^K draft trajectories and all V^(K+1) target continuations analytically -> exact
// Total Variation distance without Monte Carlo noise (`TV == 0.000` verified to `< 1e-12`).
struct SmallModel {
  uint32_t V = 2u;
  uint32_t K = 2u;
  std::vector<double> rows;  // [num_prefixes * V]

  static uint32_t pow_u32(uint32_t base, uint32_t exp) noexcept {
    uint32_t r = 1u;
    for (uint32_t i = 0u; i < exp; ++i) r *= base;
    return r;
  }

  static uint32_t total_prefixes(uint32_t V, uint32_t K) noexcept {
    uint32_t sum = 0u;
    uint32_t stride = 1u;
    for (uint32_t l = 0u; l <= K; ++l) {
      sum += stride;
      stride *= V;
    }
    return sum;
  }

  uint32_t prefix_index(const uint32_t* toks, uint32_t len) const noexcept {
    uint32_t off = 0u;
    uint32_t stride = 1u;
    for (uint32_t l = 0u; l < len; ++l) {
      off += stride;
      stride *= V;
    }
    uint32_t code = 0u;
    for (uint32_t l = 0u; l < len; ++l) {
      code = code * V + toks[l];
    }
    return off + code;
  }

  const double* dist_at(const uint32_t* toks, uint32_t len) const noexcept {
    return rows.data() + static_cast<size_t>(prefix_index(toks, len)) * V;
  }

  double seq_prob(const uint32_t* toks, uint32_t len) const noexcept {
    double pr = 1.0;
    for (uint32_t i = 0u; i < len; ++i) {
      pr *= dist_at(toks, i)[toks[i]];
    }
    return pr;
  }
};

SmallModel make_random_model(uint32_t V, uint32_t K, std::mt19937_64& rng,
                             bool allow_zeros = false) {
  SmallModel m{};
  m.V = V;
  m.K = K;
  const uint32_t np = SmallModel::total_prefixes(V, K);
  m.rows.resize(static_cast<size_t>(np) * V, 0.0);
  std::uniform_int_distribution<uint32_t> dist_w(allow_zeros ? 0u : 1u, 15u);
  for (uint32_t r = 0u; r < np; ++r) {
    double s = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
      m.rows[static_cast<size_t>(r) * V + v] = static_cast<double>(dist_w(rng));
      s += m.rows[static_cast<size_t>(r) * V + v];
    }
    if (s <= 0.0) {
      m.rows[static_cast<size_t>(r) * V] = 1.0;
      s = 1.0;
    }
    for (uint32_t v = 0u; v < V; ++v) {
      m.rows[static_cast<size_t>(r) * V + v] /= s;
    }
  }
  return m;
}

struct EmittedEvent {
  double weight = 0.0;
  uint32_t len = 0u;
  uint32_t accepted = 0u;
  std::array<uint32_t, 8> tokens{};
};

// Enumerate exact conditional output law using the PRODUCTION `arcjet/block_verify.h` schedule +
// residual builder!
void enumerate_production_block_verify(const SmallModel& p,
                                       const SmallModel& q,
                                       const uint32_t* chain,
                                       uint32_t L,
                                       bool emit_bonus,
                                       std::vector<EmittedEvent>& out) {
  arcjet::BlockVerifySchedule sched{};
  sched.r[0] = 1.0;
  for (uint32_t j = 0u; j < L; ++j) {
    const double* pj = p.dist_at(chain, j);
    const double* qj = q.dist_at(chain, j);
    arcjet::block_verify_observe_position(
        sched, j, chain[j],
        [&](auto&& emit) noexcept {
          for (uint32_t y = 0u; y < p.V; ++y) emit(y, pj[y]);
        },
        [&](uint32_t y) noexcept { return (y < q.V) ? qj[y] : 0.0; });
  }
  arcjet::block_verify_finalize(sched, L, emit_bonus);

  double alive = 1.0;
  // Backward induction tau = L .. 1
  for (uint32_t step = 0u; step < L; ++step) {
    const uint32_t tau = L - step;
    const double h = sched.h[tau];
    const double w = alive * h;
    if (w > 0.0) {
      if (tau == L) {
        if (!emit_bonus) {
          EmittedEvent ev{};
          ev.weight = w;
          ev.len = L;
          ev.accepted = L;
          for (uint32_t i = 0u; i < L; ++i) ev.tokens[i] = chain[i];
          out.push_back(ev);
        } else {
          const double* pL = p.dist_at(chain, L);
          for (uint32_t y = 0u; y < p.V; ++y) {
            if (pL[y] > 0.0) {
              EmittedEvent ev{};
              ev.weight = w * pL[y];
              ev.len = L + 1u;
              ev.accepted = L;
              for (uint32_t i = 0u; i < L; ++i) ev.tokens[i] = chain[i];
              ev.tokens[L] = y;
              out.push_back(ev);
            }
          }
        }
      } else {
        const double* ptau = p.dist_at(chain, tau);
        const double* qtau = q.dist_at(chain, tau);
        std::array<double, 8> res{};
        const double rsum = arcjet::block_verify_build_residual(
            sched.r[tau],
            [&](auto&& emit) noexcept {
              for (uint32_t y = 0u; y < p.V; ++y) emit(y, ptau[y]);
            },
            [&](uint32_t y) noexcept { return (y < q.V) ? qtau[y] : 0.0; },
            [&](uint32_t y, double val) noexcept { res[y] = val; });
        for (uint32_t y = 0u; y < p.V; ++y) {
          const double py = (rsum > 0.0) ? (res[y] / rsum) : ptau[y];
          if (py > 0.0) {
            EmittedEvent ev{};
            ev.weight = w * py;
            ev.len = tau + 1u;
            ev.accepted = tau;
            for (uint32_t i = 0u; i < tau; ++i) ev.tokens[i] = chain[i];
            ev.tokens[tau] = y;
            out.push_back(ev);
          }
        }
      }
    }
    alive *= (1.0 - h);
  }

  // Remaining probability `alive` lands at tau = 0.
  if (alive > 0.0) {
    const double* p0 = p.dist_at(chain, 0u);
    if (L == 0u) {
      for (uint32_t y = 0u; y < p.V; ++y) {
        if (p0[y] > 0.0) {
          EmittedEvent ev{};
          ev.weight = alive * p0[y];
          ev.len = 1u;
          ev.accepted = 0u;
          ev.tokens[0] = y;
          out.push_back(ev);
        }
      }
    } else {
      const double* q0 = q.dist_at(chain, 0u);
      std::array<double, 8> res{};
      const double rsum = arcjet::block_verify_build_residual(
          sched.r[0],
          [&](auto&& emit) noexcept {
            for (uint32_t y = 0u; y < p.V; ++y) emit(y, p0[y]);
          },
          [&](uint32_t y) noexcept { return (y < q.V) ? q0[y] : 0.0; },
          [&](uint32_t y, double val) noexcept { res[y] = val; });
      for (uint32_t y = 0u; y < p.V; ++y) {
        const double py = (rsum > 0.0) ? (res[y] / rsum) : p0[y];
        if (py > 0.0) {
          EmittedEvent ev{};
          ev.weight = alive * py;
          ev.len = 1u;
          ev.accepted = 0u;
          ev.tokens[0] = y;
          out.push_back(ev);
        }
      }
    }
  }
}

void enumerate_token_by_token_lc(const SmallModel& p,
                                 const SmallModel& q,
                                 const uint32_t* chain,
                                 uint32_t L,
                                 bool emit_bonus,
                                 std::vector<EmittedEvent>& out) {
  double alive = 1.0;
  for (uint32_t j = 0u; j < L; ++j) {
    const double* pj = p.dist_at(chain, j);
    const double* qj = q.dist_at(chain, j);
    const double px = pj[chain[j]];
    const double qx = qj[chain[j]];
    const double alpha = (qx > 0.0) ? std::min(1.0, px / qx) : ((px > 0.0) ? 1.0 : 0.0);
    const double rej = alive * (1.0 - alpha);
    if (rej > 0.0) {
      std::array<double, 8> res{};
      double rsum = 0.0;
      for (uint32_t y = 0u; y < p.V; ++y) {
        res[y] = std::max(0.0, pj[y] - qj[y]);
        rsum += res[y];
      }
      for (uint32_t y = 0u; y < p.V; ++y) {
        const double py = (rsum > 0.0) ? (res[y] / rsum) : pj[y];
        if (py > 0.0) {
          EmittedEvent ev{};
          ev.weight = rej * py;
          ev.len = j + 1u;
          ev.accepted = j;
          for (uint32_t i = 0u; i < j; ++i) ev.tokens[i] = chain[i];
          ev.tokens[j] = y;
          out.push_back(ev);
        }
      }
    }
    alive *= alpha;
  }
  if (alive > 0.0) {
    if (!emit_bonus && L > 0u) {
      EmittedEvent ev{};
      ev.weight = alive;
      ev.len = L;
      ev.accepted = L;
      for (uint32_t i = 0u; i < L; ++i) ev.tokens[i] = chain[i];
      out.push_back(ev);
    } else {
      const double* pL = p.dist_at(chain, L);
      for (uint32_t y = 0u; y < p.V; ++y) {
        if (pL[y] > 0.0) {
          EmittedEvent ev{};
          ev.weight = alive * pL[y];
          ev.len = L + 1u;
          ev.accepted = L;
          for (uint32_t i = 0u; i < L; ++i) ev.tokens[i] = chain[i];
          ev.tokens[L] = y;
          out.push_back(ev);
        }
      }
    }
  }
}

template <typename AlgFn>
double exact_tv_and_accept(const SmallModel& p,
                           const SmallModel& q,
                           AlgFn&& alg,
                           double* out_expected_accepted = nullptr) {
  const uint32_t V = p.V;
  const uint32_t K = p.K;
  const uint32_t n_drafts = SmallModel::pow_u32(V, K);
  const uint32_t n_full = SmallModel::pow_u32(V, K + 1u);
  std::vector<double> induced(n_full, 0.0);
  std::vector<EmittedEvent> events;
  events.reserve(64u);

  double exp_acc = 0.0;
  std::array<uint32_t, 8> x{};
  std::array<uint32_t, 8> z{};

  for (uint32_t dcode = 0u; dcode < n_drafts; ++dcode) {
    uint32_t tmp = dcode;
    for (int t = static_cast<int>(K) - 1; t >= 0; --t) {
      x[static_cast<uint32_t>(t)] = tmp % V;
      tmp /= V;
    }
    const double qx = q.seq_prob(x.data(), K);
    if (qx <= 0.0) continue;
    events.clear();
    alg(x.data(), events);
    double w_check = 0.0;
    for (const auto& ev : events) {
      w_check += ev.weight;
      exp_acc += qx * ev.weight * static_cast<double>(ev.accepted);
      const double w = qx * ev.weight;
      if (w <= 0.0) continue;
      for (uint32_t zcode = 0u; zcode < n_full; ++zcode) {
        uint32_t ztmp = zcode;
        for (int t = static_cast<int>(K); t >= 0; --t) {
          z[static_cast<uint32_t>(t)] = ztmp % V;
          ztmp /= V;
        }
        bool match = true;
        for (uint32_t t = 0u; t < ev.len; ++t) {
          if (z[t] != ev.tokens[t]) {
            match = false;
            break;
          }
        }
        if (!match) continue;
        double cont = 1.0;
        for (uint32_t t = ev.len; t <= K; ++t) {
          cont *= p.dist_at(z.data(), t)[z[t]];
        }
        induced[zcode] += w * cont;
      }
    }
    ASSERT_TRUE(std::fabs(w_check - 1.0) < 1e-11);
  }

  double l1 = 0.0;
  for (uint32_t zcode = 0u; zcode < n_full; ++zcode) {
    uint32_t ztmp = zcode;
    for (int t = static_cast<int>(K); t >= 0; --t) {
      z[static_cast<uint32_t>(t)] = ztmp % V;
      ztmp /= V;
    }
    const double target = p.seq_prob(z.data(), K + 1u);
    l1 += std::fabs(induced[zcode] - target);
  }
  if (out_expected_accepted != nullptr) *out_expected_accepted = exp_acc;
  return 0.5 * l1;
}

ARCJET_TEST(bv_env_parser_and_worked_sun_et_al_formulas) {
  // 1. Strict env parser for ARCJET_BLOCK_VERIFY (default ON = true)
  bool valid = false;
  ASSERT_TRUE(arcjet::parse_block_verify_flag(nullptr, true, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(arcjet::parse_block_verify_flag("", true, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(arcjet::parse_block_verify_flag("1", false, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(arcjet::parse_block_verify_flag("TRUE", false, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(arcjet::parse_block_verify_flag("On", false, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(!arcjet::parse_block_verify_flag("0", true, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(!arcjet::parse_block_verify_flag("false", true, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(!arcjet::parse_block_verify_flag("OFF", true, &valid));
  ASSERT_TRUE(valid);
  ASSERT_TRUE(arcjet::parse_block_verify_flag("bogus", true, &valid));
  ASSERT_TRUE(!valid);

  // 2. Hand-derived worked example (V = 2, K = 2):
  //    pos 0: p0 = {0.6, 0.4}, q0 = {0.8, 0.2}, x0 = 0
  //      -> r0 = 1.0, r1 = min(1, 0.6/0.8) = 0.75, S0 = max(0, 0.4 - 0.2) = 0.2
  //    pos 1: p1 = {0.2, 0.8}, q1 = {0.5, 0.5}, x1 = 1
  //      -> r2 = min(1, 0.75 * 0.8 / 0.5) = min(1, 1.2) = 1.0
  //      -> S1 = max(0, 0.75*0.2 - 0.5) + max(0, 0.75*0.8 - 0.5) = 0.1
  //      -> h2 = r2 = 1.0; h1 = S1 / (S1 + 1 - r1) = 0.1 / (0.1 + 0.25) = 2/7
  const double p_rows[2][2] = {{0.6, 0.4}, {0.2, 0.8}};
  const double q_rows[2][2] = {{0.8, 0.2}, {0.5, 0.5}};
  const uint32_t x[2] = {0u, 1u};

  arcjet::BlockVerifySchedule sched{};
  const arcjet::BlockVerifyOutcome out = arcjet::block_verify_run(
      2u, x, /*emit_bonus=*/true,
      [&](uint32_t j, auto&& emit) noexcept {
        emit(0u, p_rows[j][0]);
        emit(1u, p_rows[j][1]);
      },
      [&](uint32_t j, uint32_t y) noexcept { return q_rows[j][y]; },
      [&](uint32_t) noexcept { return 0.99; },  // accepts h2 = 1.0!
      &sched);

  ASSERT_TRUE(std::fabs(sched.r[0] - 1.0) < 1e-12);
  ASSERT_TRUE(std::fabs(sched.r[1] - 0.75) < 1e-12);
  ASSERT_TRUE(std::fabs(sched.r[2] - 1.0) < 1e-12);
  ASSERT_TRUE(std::fabs(sched.s[0] - 0.2) < 1e-12);
  ASSERT_TRUE(std::fabs(sched.s[1] - 0.1) < 1e-12);
  ASSERT_TRUE(std::fabs(sched.h[2] - 1.0) < 1e-12);
  ASSERT_TRUE(std::fabs(sched.h[1] - (2.0 / 7.0)) < 1e-12);
  // Reference lemma identity: (r1 - S1) + (1 - r1 + S1) * h1 == r1
  const double lemma_lhs =
      (sched.r[1] - sched.s[1]) + (1.0 - sched.r[1] + sched.s[1]) * sched.h[1];
  ASSERT_TRUE(std::fabs(lemma_lhs - sched.r[1]) < 1e-12);

  ASSERT_EQ(out.accepted_count, 2u);
  ASSERT_TRUE(out.sample_bonus);
  ASSERT_TRUE(!out.sample_residual);

  // Verify exact residual distribution at level 1: max(0, 0.75 * p1 - q1) = {0.0, 0.1}
  double res_vals[2] = {0.0, 0.0};
  const double rsum = arcjet::block_verify_build_residual(
      sched.r[1],
      [&](auto&& emit) noexcept {
        emit(0u, p_rows[1][0]);
        emit(1u, p_rows[1][1]);
      },
      [&](uint32_t y) noexcept { return q_rows[1][y]; },
      [&](uint32_t y, double w) noexcept { res_vals[y] = w; });
  ASSERT_TRUE(std::fabs(rsum - 0.1) < 1e-12);
  ASSERT_TRUE(std::fabs(res_vals[0]) < 1e-12);
  ASSERT_TRUE(std::fabs(res_vals[1] - 0.1) < 1e-12);
}

ARCJET_TEST(bv_exact_tv0_fixed_k_across_2_3_4_token_models) {
  std::mt19937_64 rng(0xB10C4E2026ULL);
  struct Shape {
    uint32_t V;
    uint32_t K;
    uint32_t trials;
  };
  const Shape shapes[] = {
      {2u, 1u, 15u},
      {2u, 4u, 20u},
      {3u, 3u, 20u},
      {4u, 2u, 20u},
  };

  uint32_t strict_gain_models = 0u;
  for (const Shape& sh : shapes) {
    double worst_tv_bonus = 0.0;
    double worst_tv_nobonus = 0.0;
    for (uint32_t it = 0u; it < sh.trials; ++it) {
      const SmallModel p = make_random_model(sh.V, sh.K, rng, /*allow_zeros=*/(it % 3u == 0u));
      const SmallModel q = make_random_model(sh.V, sh.K, rng, /*allow_zeros=*/false);

      double acc_bv = 0.0;
      double acc_lc = 0.0;
      const double tv_bv = exact_tv_and_accept(
          p, q,
          [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
            enumerate_production_block_verify(p, q, x, sh.K, /*emit_bonus=*/true, out);
          },
          &acc_bv);
      const double tv_lc = exact_tv_and_accept(
          p, q,
          [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
            enumerate_token_by_token_lc(p, q, x, sh.K, /*emit_bonus=*/true, out);
          },
          &acc_lc);
      const double tv_nb = exact_tv_and_accept(
          p, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
            enumerate_production_block_verify(p, q, x, sh.K, /*emit_bonus=*/false, out);
          });

      worst_tv_bonus = std::max(worst_tv_bonus, tv_bv);
      worst_tv_nobonus = std::max(worst_tv_nobonus, tv_nb);
      ASSERT_TRUE(tv_lc < 1e-12);
      // Block Verification dominates Leviathan-Chen in expected accepted length on every model!
      ASSERT_TRUE(acc_bv + 1e-12 >= acc_lc);
      if (sh.K >= 2u && acc_bv > acc_lc + 1e-5) ++strict_gain_models;
    }
    ASSERT_TRUE(worst_tv_bonus < 1e-12);
    ASSERT_TRUE(worst_tv_nobonus < 1e-12);
  }
  ASSERT_TRUE(strict_gain_models >= 40u);
}

ARCJET_TEST(bv_exact_tv0_adaptive_draft_stop_and_rowless_leaf) {
  std::mt19937_64 rng(0xAD49717E2026ULL);

  arcjet::DraftStopConfig cfg_presample = arcjet::DraftStopConfig::blk40_default();
  cfg_presample.use_drawn_qx = false;
  cfg_presample.theta = {0.42f, 0.35f, 0.30f, 0.25f, 0.20f, 0.20f,
                         0.20f, 0.20f, 0.20f, 0.20f, 0.20f, 0.20f};

  arcjet::DraftStopConfig cfg_rowless = cfg_presample;
  cfg_rowless.use_drawn_qx = true;

  struct Shape {
    uint32_t V;
    uint32_t K;
    uint32_t trials;
  };
  const Shape shapes[] = {
      {2u, 4u, 15u},
      {3u, 3u, 15u},
      {4u, 2u, 15u},
  };

  double worst_tv_presample = 0.0;
  double worst_tv_rowless = 0.0;
  double worst_tv_naive_leaky = 0.0;
  uint32_t truncated_trajectories = 0u;

  for (const Shape& sh : shapes) {
    for (uint32_t it = 0u; it < sh.trials; ++it) {
      const SmallModel p = make_random_model(sh.V, sh.K, rng);
      const SmallModel q = make_random_model(sh.V, sh.K, rng);

      auto compute_conf = [&](const uint32_t* x, float* max_q, float* drawn_qx) {
        for (uint32_t j = 0u; j < sh.K; ++j) {
          const double* qj = q.dist_at(x, j);
          double mx = 0.0;
          for (uint32_t v = 0u; v < sh.V; ++v) mx = std::max(mx, qj[v]);
          max_q[j] = static_cast<float>(mx);
          drawn_qx[j] = static_cast<float>(qj[x[j]]);
        }
      };

      // 1. Pre-sample adaptive stop (`emit_bonus = true`, L in 0..K) -> TV == 0.000!
      worst_tv_presample = std::max(
          worst_tv_presample,
          exact_tv_and_accept(p, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
            float mq[8]{}, qx[8]{};
            compute_conf(x, mq, qx);
            const auto dec =
                arcjet::evaluate_draft_stop(cfg_presample, mq, qx, sh.K, /*sampled=*/true);
            if (dec.truncated) ++truncated_trajectories;
            enumerate_production_block_verify(p, q, x, dec.verify_tokens, dec.emit_bonus_at_leaf,
                                              out);
          }));

      // 2. Post-sample adaptive stop (`use_drawn_qx = true`, `emit_bonus = false` row-less leaf!)
      //    -> literal TV == 0.000!
      worst_tv_rowless = std::max(
          worst_tv_rowless,
          exact_tv_and_accept(p, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
            float mq[8]{}, qx[8]{};
            compute_conf(x, mq, qx);
            const auto dec =
                arcjet::evaluate_draft_stop(cfg_rowless, mq, qx, sh.K, /*sampled=*/true);
            if (dec.truncated) ++truncated_trajectories;
            enumerate_production_block_verify(p, q, x, dec.verify_tokens, dec.emit_bonus_at_leaf,
                                              out);
          }));

      // 3. Negative control: dropping the low-qx token instead of keeping row-less leaf MUST leak!
      worst_tv_naive_leaky = std::max(
          worst_tv_naive_leaky,
          exact_tv_and_accept(p, q, [&](const uint32_t* x, std::vector<EmittedEvent>& out) {
            float mq[8]{}, qx[8]{};
            compute_conf(x, mq, qx);
            const auto dec =
                arcjet::evaluate_draft_stop(cfg_rowless, mq, qx, sh.K, /*sampled=*/true);
            const uint32_t leaky_k = dec.truncated ? (dec.verify_tokens - 1u) : sh.K;
            enumerate_production_block_verify(p, q, x, leaky_k, /*emit_bonus=*/true, out);
          }));
    }
  }

  ASSERT_TRUE(truncated_trajectories > 50u);
  ASSERT_TRUE(worst_tv_presample < 1e-12);
  ASSERT_TRUE(worst_tv_rowless < 1e-12);
  ASSERT_TRUE(worst_tv_naive_leaky > 0.03);
}

ARCJET_TEST(bv_edge_cases_q0_rk1_sk0_nan_guards_and_zero_alloc) {
  const double nan_d = std::numeric_limits<double>::quiet_NaN();
  const double inf_d = std::numeric_limits<double>::infinity();

  // 1. q == 0 edge cases: a token its own draft law cannot produce is never accepted
  ASSERT_TRUE(std::fabs(arcjet::block_verify_next_ratio(1.0, 0.5, 0.0)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_next_ratio(0.6, 0.5, 0.0)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_next_ratio(1.0, 0.0, 0.0)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_next_ratio(0.0, 0.5, 0.0)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_next_ratio(1.0, 0.0, 0.8)) < 1e-12);

  // 2. Level coin S_k / (S_k + 1 - r_k) including S_k + 1 - r_k == 0 and S_k == 0, r_k < 1
  ASSERT_TRUE(std::fabs(arcjet::block_verify_level_coin(1.0, 0.0)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_level_coin(0.4, 0.0)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_level_coin(1.0, 0.3) - 1.0) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_level_coin(0.5, 0.5) - 0.5) < 1e-12);

  // 3. NaN / Inf / negative input guards: never return NaN or out-of-[0, 1]
  ASSERT_TRUE(std::isfinite(arcjet::block_verify_next_ratio(nan_d, 0.5, 0.5)));
  ASSERT_TRUE(std::fabs(arcjet::block_verify_next_ratio(nan_d, 0.5, 0.5)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_next_ratio(1.0, nan_d, 0.5)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_next_ratio(1.0, 0.5, nan_d)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_next_ratio(1.0, inf_d, 0.5)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_next_ratio(1.0, -0.2, 0.5)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_level_coin(nan_d, 0.2)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_level_coin(0.5, nan_d)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_level_coin(0.5, inf_d)) < 1e-12);
  ASSERT_TRUE(std::fabs(arcjet::block_verify_level_coin(0.5, -0.3)) < 1e-12);

  // 4. Identical distributions (r_k == 1, S_k == 0 everywhere) across K = 1..8 -> always accepts K!
  for (uint32_t K = 1u; K <= 8u; ++K) {
    uint32_t x[8]{};
    for (uint32_t j = 0u; j < K; ++j) x[j] = j % 3u;
    const double dist[3] = {0.5, 0.3, 0.2};
    arcjet::BlockVerifySchedule sched{};
    const auto out = arcjet::block_verify_run(
        K, x, /*emit_bonus=*/false,
        [&](uint32_t, auto&& emit) noexcept {
          for (uint32_t y = 0u; y < 3u; ++y) emit(y, dist[y]);
        },
        [&](uint32_t, uint32_t y) noexcept { return dist[y]; },
        [&](uint32_t) noexcept { return 0.999999; }, &sched);
    ASSERT_EQ(out.accepted_count, K);
    ASSERT_TRUE(!out.sample_bonus);
    ASSERT_TRUE(!out.sample_residual);
    ASSERT_TRUE(std::fabs(sched.r[K] - 1.0) < 1e-12);
    ASSERT_TRUE(std::fabs(sched.h[K] - 1.0) < 1e-12);
    for (uint32_t j = 0u; j < K; ++j) {
      ASSERT_TRUE(std::fabs(sched.s[j]) < 1e-12);
    }
  }

  // 5. K = 0 always requests a target draw even if emit_bonus == false
  {
    const auto out0 = arcjet::block_verify_run(
        0u, nullptr, /*emit_bonus=*/false,
        [](uint32_t, auto&&) noexcept {},
        [](uint32_t, uint32_t) noexcept { return 0.0; },
        [](uint32_t) noexcept { return 0.5; });
    ASSERT_EQ(out0.accepted_count, 0u);
    ASSERT_TRUE(out0.sample_bonus);
    ASSERT_TRUE(!out0.sample_residual);
  }

  // 6. Strict zero heap allocations across the entire block_verify hot path
  {
    const uint32_t x[4] = {0u, 1u, 2u, 0u};
    const double p[3] = {0.5, 0.3, 0.2};
    const double q[3] = {0.3, 0.4, 0.3};
    double res[3]{};

    g_bv_allocs.store(0u, std::memory_order_relaxed);
    g_bv_count_allocs.store(true, std::memory_order_relaxed);

    arcjet::BlockVerifySchedule sched{};
    const auto out = arcjet::block_verify_run(
        4u, x, /*emit_bonus=*/true,
        [&](uint32_t, auto&& emit) noexcept {
          for (uint32_t y = 0u; y < 3u; ++y) emit(y, p[y]);
        },
        [&](uint32_t, uint32_t y) noexcept { return q[y]; },
        [&](uint32_t) noexcept { return 0.99; }, &sched);
    const double rsum = arcjet::block_verify_build_residual(
        out.residual_scale_r,
        [&](auto&& emit) noexcept {
          for (uint32_t y = 0u; y < 3u; ++y) emit(y, p[y]);
        },
        [&](uint32_t y) noexcept { return q[y]; },
        [&](uint32_t y, double w) noexcept { res[y] = w; });

    g_bv_count_allocs.store(false, std::memory_order_relaxed);
    ASSERT_EQ(g_bv_allocs.load(std::memory_order_relaxed), 0ULL);
    ASSERT_TRUE(std::isfinite(rsum) && rsum >= 0.0);
  }
}

ARCJET_TEST(bv_zero_q_draft_is_rejected_and_counted) {
  const double p[3] = {0.5, 0.3, 0.2};
  const uint32_t x[2] = {0u, 2u};
  auto run = [&](const double (&q)[2][3], double u, arcjet::BlockVerifySchedule& sched) {
    return arcjet::block_verify_run(
        2u, x, /*emit_bonus=*/true,
        [&](uint32_t, auto&& emit) noexcept {
          for (uint32_t y = 0u; y < 3u; ++y) emit(y, p[y]);
        },
        [&](uint32_t j, uint32_t y) noexcept { return q[j][y]; },
        [&](uint32_t) noexcept { return u; }, &sched);
  };

  // Token 2 at position 1 has q == 0: the full chain can never be accepted, and it is counted.
  const double q_bad[2][3] = {{0.5, 0.3, 0.2}, {0.6, 0.4, 0.0}};
  arcjet::BlockVerifySchedule sched{};
  const auto bad = run(q_bad, 0.0, sched);
  ASSERT_EQ(sched.zero_q_drafts, 1u);
  ASSERT_TRUE(std::fabs(sched.h[2]) < 1e-12);
  ASSERT_TRUE(bad.accepted_count < 2u);

  // An honest chain counts nothing.
  const double q_ok[2][3] = {{0.5, 0.3, 0.2}, {0.5, 0.3, 0.2}};
  arcjet::BlockVerifySchedule sched_ok{};
  ASSERT_EQ(run(q_ok, 0.0, sched_ok).accepted_count, 2u);
  ASSERT_EQ(sched_ok.zero_q_drafts, 0u);

  // An empty draft row (no usable probabilities) resamples from the target law itself.
  double res[3]{};
  const double rsum = arcjet::block_verify_build_residual(
      1.0,
      [&](auto&& emit) noexcept {
        for (uint32_t y = 0u; y < 3u; ++y) emit(y, p[y]);
      },
      [](uint32_t) noexcept { return 0.0; },
      [&](uint32_t y, double w) noexcept { res[y] = w; });
  ASSERT_TRUE(std::fabs(rsum - 1.0) < 1e-12);
  for (uint32_t y = 0u; y < 3u; ++y) ASSERT_TRUE(std::fabs(res[y] - p[y]) < 1e-12);
}

ARCJET_TEST(bv_runner_null_draft_probs_is_exact_point_mass) {
  using namespace arcjet::models::qwen4;
  using arcjet::xe::gemv::TokenSelectTopKOutput;

  // Null draft_probs means "every draft token was proposed with q(d) = 1". It must decide exactly
  // like explicit one-hot rows, and must accept a p(d) = 0.2 token about 20% of the time.
  constexpr uint32_t V = 3u;
  constexpr uint32_t K = 2u;
  constexpr uint32_t kTrials = 4000u;
  const float full[(K + 1u) * V] = {std::log(0.5f), std::log(0.3f), std::log(0.2f),
                                    std::log(0.5f), std::log(0.3f), std::log(0.2f),
                                    std::log(0.5f), std::log(0.3f), std::log(0.2f)};
  TokenSelectTopKOutput tk_t[K + 1u]{};
  for (uint32_t j = 0u; j <= K; ++j) {
    tk_t[j].header.count = V;
    tk_t[j].header.total_valid = V;
    tk_t[j].header.z_all_hi = 2.0f;  // sum exp(logit - max) = 1 / 0.5
    for (uint32_t v = 0u; v < V; ++v) tk_t[j].candidates[v] = {full[j * V + v], v};
  }
  const uint32_t drafts[K] = {2u, 1u};
  TokenSelectTopKOutput onehot[K]{};
  for (uint32_t j = 0u; j < K; ++j) {
    onehot[j].header.count = 1u;
    onehot[j].header.total_valid = 1u;
    onehot[j].candidates[0] = {1.0f, drafts[j]};
  }

  for (const char* bv : {"1", "0"}) {
    ScopedEnvVar env_bv("ARCJET_BLOCK_VERIFY", bv);
    for (bool use_full : {false, true}) {
      uint32_t first_is_draft = 0u;
      for (uint32_t t = 0u; t < kTrials; ++t) {
        auto verify = [&](const TokenSelectTopKOutput* q) {
          return verify_draft_stochastic_auto_topk_or_full(drafts, q, K, use_full ? nullptr : tk_t,
                                                           full, V, 1.0f, 1.0f, 0u, 0.0f,
                                                           0xFEEDULL + t, t * 8u);
        };
        const auto d_null = verify(nullptr);
        const auto d_hot = verify(onehot);
        ASSERT_EQ(d_null.accepted_count, d_hot.accepted_count);
        ASSERT_EQ(d_null.emitted_tokens, d_hot.emitted_tokens);
        if (d_null.emitted_tokens[0] == drafts[0]) ++first_is_draft;
      }
      const double freq = static_cast<double>(first_is_draft) / kTrials;
      ASSERT_TRUE(std::fabs(freq - 0.2) < 0.03);
    }
  }
}

ARCJET_TEST(bv_runner_integration_toggle_and_rowless_leaf) {
  using namespace arcjet::models::qwen4;

  // Verify mtp_runner's parse_block_verify_env + verify_draft_stochastic_sparse_topk honor
  // ARCJET_BLOCK_VERIFY=1 vs 0 and emit_bonus_at_leaf=false cleanly.
  ASSERT_TRUE(parse_block_verify_env(nullptr));
  ASSERT_TRUE(parse_block_verify_env("1"));
  ASSERT_TRUE(!parse_block_verify_env("0"));

  constexpr uint32_t V = 4u;
  constexpr uint32_t K = 3u;
  arcjet::xe::gemv::TokenSelectTopKOutput tk_t[K + 1u]{};
  arcjet::xe::gemv::TokenSelectTopKOutput tk_q[K]{};
  const float logits[V] = {2.0f, 1.5f, 0.8f, 0.1f};
  double z_sum = 0.0;
  for (uint32_t v = 0u; v < V; ++v) z_sum += std::exp(logits[v] - logits[0]);

  for (uint32_t j = 0u; j <= K; ++j) {
    tk_t[j].header.count = V;
    tk_t[j].header.total_valid = V;
    tk_t[j].header.z_all_hi = static_cast<float>(z_sum);
    tk_t[j].header.z_all_lo = 0.0f;
    for (uint32_t v = 0u; v < V; ++v) {
      tk_t[j].candidates[v] = {logits[v], v};
    }
    if (j < K) {
      tk_q[j].header.count = V;
      for (uint32_t v = 0u; v < V; ++v) {
        tk_q[j].candidates[v] = {static_cast<float>(std::exp(logits[v] - logits[0]) / z_sum), v};
      }
    }
  }
  const uint32_t drafts[K] = {0u, 1u, 2u};

  for (bool bv : {true, false}) {
    ScopedEnvVar env_bv("ARCJET_BLOCK_VERIFY", bv ? "1" : "0");
    const auto d_bonus = verify_draft_stochastic_sparse_topk(
        drafts, tk_q, K, tk_t, 1.0f, 1.0f, V, 0x123456ULL, 0u, 0.0f, /*emit_bonus=*/true);
    ASSERT_EQ(d_bonus.accepted_count, K);
    ASSERT_EQ(d_bonus.emitted_tokens.size(), static_cast<size_t>(K + 1u));

    const auto d_leaf = verify_draft_stochastic_sparse_topk(
        drafts, tk_q, K, tk_t, 1.0f, 1.0f, V, 0x123456ULL, 0u, 0.0f, /*emit_bonus=*/false);
    ASSERT_EQ(d_leaf.accepted_count, K);
    ASSERT_EQ(d_leaf.emitted_tokens.size(), static_cast<size_t>(K));
  }
}

}  // namespace

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
