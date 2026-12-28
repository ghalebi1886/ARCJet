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
#include <span>
#include <string>
#include <vector>

#include "arcjet/depth_allocator.h"
#include "runner.h"
#ifdef ARCJET_HAS_SERVER_LIB
#include "server/engine_scheduler.h"
#endif

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define ARCJET_DA_UNDER_ASAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) && !defined(ARCJET_DA_UNDER_ASAN)
#define ARCJET_DA_UNDER_ASAN 1
#endif

namespace {
std::atomic<bool> g_da_count_allocs{false};
std::atomic<uint64_t> g_da_allocs{0};
}  // namespace

#ifndef ARCJET_DA_UNDER_ASAN
#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_DA_TEST_NOINLINE __attribute__((noinline))
#else
#define ARCJET_DA_TEST_NOINLINE
#endif
ARCJET_DA_TEST_NOINLINE void* operator new(std::size_t n) {
  if (g_da_count_allocs.load(std::memory_order_relaxed)) {
    g_da_allocs.fetch_add(1u, std::memory_order_relaxed);
  }
  if (void* p = std::malloc(n == 0u ? 1u : n)) return p;
  throw std::bad_alloc();
}
ARCJET_DA_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_DA_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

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

// Brute-force oracle over all 2^n subsets of `active_ids` for one round of DepthAllocator::grant.
// Maximises sum_{i in sub} (chain_before[i] * accept_a) - lambda * (V(B, S + |sub|) - V(B, S))
// subject to |sub| <= max_add and current_rows[i] < max_depth.
double brute_force_best_round_value(const arcjet::CostTable& cost,
                                    int B,
                                    int S,
                                    float lambda,
                                    int max_draft_rows,
                                    int max_depth,
                                    const std::vector<uint8_t>& active_ids,
                                    const std::vector<float>& chain_before,
                                    const std::vector<int>& rows_before,
                                    const std::vector<float>& accept) {
  const int n = static_cast<int>(active_ids.size());
  const int rem_cap = std::max(0, std::min(arcjet::kMaxDraftRows, max_draft_rows) - S);
  const double v0 = static_cast<double>(cost.verify_ms[static_cast<size_t>(B)][static_cast<size_t>(S)]);
  double best = 0.0;  // empty subset is always feasible with value 0.0

  const uint32_t total_masks = 1u << static_cast<uint32_t>(n);
  for (uint32_t mask = 1u; mask < total_masks; ++mask) {
    int cnt = 0;
    double sum_c = 0.0;
    bool feasible = true;
    for (int a = 0; a < n; ++a) {
      if ((mask >> static_cast<uint32_t>(a)) & 1u) {
        const uint8_t sid = active_ids[static_cast<size_t>(a)];
        if (rows_before[sid] + 1 > max_depth) {
          feasible = false;
          break;
        }
        const float a_san =
            std::isfinite(accept[static_cast<size_t>(a)])
                ? std::clamp(accept[static_cast<size_t>(a)], 0.0f, 1.0f)
                : 0.0f;
        sum_c += static_cast<double>(chain_before[sid] * a_san);
        ++cnt;
      }
    }
    if (!feasible || cnt > rem_cap) continue;
    const double v_new =
        static_cast<double>(cost.verify_ms[static_cast<size_t>(B)][static_cast<size_t>(S + cnt)]);
    const double val = sum_c - static_cast<double>(lambda) * (v_new - v0);
    if (val > best) best = val;
  }
  return best;
}

}  // namespace

// Slice 1: Calibrated Arc 140T V(B, S) cost table + grid overrides + brute-force 2^B subset
// optimality across B = 1..9 on both concave and non-concave cost tables.
ARCJET_TEST(slice1_cost_table_and_brute_force_optimality_b1_to_b9) {
  // 1. Arc 140T U(B, S) calibrated cost table anchors matching Claude Science report Table 1:
  //    V(1, 0) = 39.0 ms; V(2, 0) ~ 53.7 ms; V(4, 0) ~ 80.0 ms; V(6, 0) ~ 103.0 ms; V(8, 0) ~ 125.3 ms.
  const arcjet::CostTable def = arcjet::CostTable::arc140t_default();
  ASSERT_NEAR(def.verify_ms[1][0], 39.0, 0.05);
  ASSERT_NEAR(def.verify_ms[1][1], 49.5, 0.05);
  ASSERT_NEAR(def.verify_ms[1][3], 68.0, 0.05);
  ASSERT_NEAR(def.verify_ms[1][7], 100.0, 0.05);
  ASSERT_NEAR(def.verify_ms[1][15], 151.0, 0.05);
  ASSERT_NEAR(def.verify_ms[2][0], 53.7, 0.25);
  ASSERT_NEAR(def.verify_ms[4][0], 80.0, 0.25);
  ASSERT_NEAR(def.verify_ms[6][0], 103.0, 0.25);
  ASSERT_NEAR(def.verify_ms[8][0], 125.3, 0.25);

  for (int B = 1; B <= 12; ++B) {
    for (int S = 1; S <= 32; ++S) {
      ASSERT_TRUE(def.verify_ms[static_cast<size_t>(B)][static_cast<size_t>(S)] >
                  def.verify_ms[static_cast<size_t>(B)][static_cast<size_t>(S - 1)]);
    }
    if (B >= 2) {
      ASSERT_TRUE(def.verify_ms[static_cast<size_t>(B)][0] >
                  def.verify_ms[static_cast<size_t>(B - 1)][0]);
    }
  }

  // 2. Grid overrides: supports BOTH `--verify-grid` JSON and compact `B:S=ms,S=ms;...` format,
  //    interpolating linearly and rejecting malformed specs atomically.
  arcjet::CostTable custom = def;
  ASSERT_TRUE(custom.apply_grid_override(R"({"4": {"0": 80.0, "4": 112.0, "8": 136.0}})"));
  ASSERT_NEAR(custom.verify_ms[4][0], 80.0, 1e-4);
  ASSERT_NEAR(custom.verify_ms[4][2], 96.0, 1e-4);   // linear midpoint between 80 and 112
  ASSERT_NEAR(custom.verify_ms[4][4], 112.0, 1e-4);
  ASSERT_NEAR(custom.verify_ms[4][6], 124.0, 1e-4);  // linear midpoint between 112 and 136
  ASSERT_NEAR(custom.verify_ms[4][8], 136.0, 1e-4);
  ASSERT_NEAR(custom.verify_ms[4][10], 148.0, 1e-4); // continues final slope (6.0 ms/row)
  ASSERT_NEAR(custom.verify_ms[2][0], def.verify_ms[2][0], 1e-5);  // B=2 untouched

  ASSERT_TRUE(custom.apply_grid_override("2:0=50.0,4=70.0; 8:0=120.0,8=168.0"));
  ASSERT_NEAR(custom.verify_ms[2][0], 50.0, 1e-4);
  ASSERT_NEAR(custom.verify_ms[2][2], 60.0, 1e-4);
  ASSERT_NEAR(custom.verify_ms[8][4], 144.0, 1e-4);

  const float saved_b4_s2 = custom.verify_ms[4][2];
  ASSERT_TRUE(!custom.apply_grid_override("4:0=80.0,bad"));
  ASSERT_TRUE(!custom.apply_grid_override("4:2=90.0,4=100.0"));  // missing S=0 anchor
  ASSERT_NEAR(custom.verify_ms[4][2], saved_b4_s2, 1e-5);        // atomic: unchanged on error

  // 3. Brute-force 2^B subset optimality check across B = 1..9 over 4,000 random multi-round
  //    allocations (half concave, half non-concave with dips, plateaus, and XMX step jumps).
  std::mt19937 rng(0x35DA110Cu);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  std::uniform_real_distribution<float> u_lam(0.015f, 0.140f);

  for (int trial = 0; trial < 4000; ++trial) {
    const int B = 1 + (trial % 9);  // B = 1..9
    const bool non_concave = (trial % 2 == 1);
    arcjet::CostTable tbl{};
    float v = 38.0f + 8.0f * static_cast<float>(B);
    float slope = 4.0f + 7.0f * u01(rng);
    for (int s = 0; s <= 40; ++s) {
      tbl.verify_ms[static_cast<size_t>(B)][static_cast<size_t>(s)] = v;
      if (!non_concave) {
        v += slope;
        slope *= (0.88f + 0.12f * u01(rng));  // strictly concave (non-increasing marginal cost)
      } else {
        // Non-concave: plateaus (0 ms extra row inside tile), XMX jumps (+18 ms), and dips!
        const float r = u01(rng);
        if (r < 0.30f) {
          v += 0.1f * u01(rng);  // flat tile plateau where scanning past non-paying row wins!
        } else if (r < 0.60f) {
          v += 14.0f + 8.0f * u01(rng);  // sharp tile-boundary jump
        } else {
          v += 2.5f + 6.0f * u01(rng);
        }
      }
    }

    const float lambda = u_lam(rng);
    const int max_draft_rows = 4 + (trial % 28);
    const int max_depth = 1 + (trial % 6);

    arcjet::DepthAllocator alloc(tbl);
    alloc.begin(B, lambda, max_draft_rows, max_depth);

    std::vector<uint8_t> active(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) active[static_cast<size_t>(i)] = static_cast<uint8_t>(i);
    std::vector<float> chain_ref(static_cast<size_t>(B), 1.0f);
    std::vector<int> rows_ref(static_cast<size_t>(B), 0);
    int S_ref = 0;

    for (int round = 0; round < max_depth && !active.empty(); ++round) {
      const size_t n = active.size();
      std::vector<float> acc(n);
      for (size_t a = 0; a < n; ++a) {
        acc[a] = std::sqrt(u01(rng));  // realistic [0, 1] skewed toward 0.5..0.95
      }

      const double best_oracle = brute_force_best_round_value(
          tbl, B, S_ref, lambda, max_draft_rows, max_depth, active, chain_ref, rows_ref, acc);

      std::vector<uint8_t> ids_buf = active;
      const int granted = alloc.grant(
          std::span<uint8_t>(ids_buf.data(), ids_buf.size()),
          std::span<const float>(acc.data(), acc.size()));

      ASSERT_TRUE(granted >= 0 && granted <= static_cast<int>(n));
      ASSERT_TRUE(S_ref + granted <= max_draft_rows);

      // Compute value of the subset chosen by DepthAllocator::grant and verify it matches oracle!
      double chosen_sum_c = 0.0;
      std::array<bool, arcjet::kMaxStreams> seen{};
      for (int a = 0; a < static_cast<int>(n); ++a) {
        const uint8_t orig_id = active[static_cast<size_t>(a)];
        chain_ref[orig_id] *= acc[static_cast<size_t>(a)];
      }
      for (int g = 0; g < granted; ++g) {
        const uint8_t gid = ids_buf[static_cast<size_t>(g)];
        ASSERT_TRUE(gid < static_cast<uint8_t>(B));
        ASSERT_TRUE(!seen[gid]);  // no duplicate stream IDs!
        seen[gid] = true;
        chosen_sum_c += static_cast<double>(chain_ref[gid]);
        rows_ref[gid] += 1;
        ASSERT_TRUE(rows_ref[gid] <= max_depth);
      }
      const double v0 =
          static_cast<double>(tbl.verify_ms[static_cast<size_t>(B)][static_cast<size_t>(S_ref)]);
      const double v1 = static_cast<double>(
          tbl.verify_ms[static_cast<size_t>(B)][static_cast<size_t>(S_ref + granted)]);
      const double chosen_val = chosen_sum_c - static_cast<double>(lambda) * (v1 - v0);

      ASSERT_NEAR(chosen_val, best_oracle, 1e-4);
      S_ref += granted;
      ASSERT_EQ(alloc.draft_rows(), S_ref);
      ids_buf.resize(static_cast<size_t>(granted));
      active = ids_buf;
    }

    for (int i = 0; i < B; ++i) {
      ASSERT_EQ(alloc.rows(i), rows_ref[static_cast<size_t>(i)]);
    }
    ASSERT_NEAR(alloc.verify_ms(),
                tbl.verify_ms[static_cast<size_t>(B)][static_cast<size_t>(S_ref)], 1e-5);
  }
}

namespace {

// Small autoregressive model over vocab V = 2 up to prefix length L = 3 (1 + 2 + 4 = 7 prefixes).
struct BinaryAutoregModel {
  static constexpr int kV = 2;
  // Prefix index: (1 << len) - 1 + binary_code(prefix[0..len-1]) -> 0..6.
  std::array<std::array<double, kV>, 7> law{};

  static int prefix_index(const int* toks, int len) noexcept {
    int code = 0;
    for (int i = 0; i < len; ++i) code = (code << 1) | (toks[i] & 1);
    return ((1 << len) - 1) + code;
  }

  const std::array<double, kV>& at(const int* toks, int len) const noexcept {
    return law[static_cast<size_t>(prefix_index(toks, len))];
  }

  static BinaryAutoregModel random_model(std::mt19937& rng, bool greedy) {
    BinaryAutoregModel m{};
    std::uniform_int_distribution<int> w_dist(1, 7);
    std::uniform_int_distribution<int> bit_dist(0, 1);
    for (size_t idx = 0u; idx < m.law.size(); ++idx) {
      if (greedy) {
        const int b = bit_dist(rng);
        m.law[idx][0] = (b == 0) ? 1.0 : 0.0;
        m.law[idx][1] = (b == 1) ? 1.0 : 0.0;
      } else {
        const double a = static_cast<double>(w_dist(rng));
        const double b = static_cast<double>(w_dist(rng));
        m.law[idx][0] = a / (a + b);
        m.law[idx][1] = b / (a + b);
      }
    }
    return m;
  }
};

struct BlockOutcome {
  int len = 0;
  std::array<int, 4> toks{};
  double prob = 0.0;
};

// Enumerate single-step emitted block law under Leviathan-Chen token verification (`block_mode=false`)
// or Sun et al. ICLR-2025 block verification (`block_mode=true`), honoring `emit_bonus`.
void enumerate_verify_outcomes(const int* draft_x,
                               int draft_len,
                               const BinaryAutoregModel& q,
                               const BinaryAutoregModel& p,
                               bool emit_bonus,
                               bool block_mode,
                               std::vector<BlockOutcome>& out) {
  out.clear();
  if (!block_mode) {
    double alive = 1.0;
    for (int j = 0; j < draft_len; ++j) {
      if (alive <= 0.0) break;
      const auto& P = p.at(draft_x, j);
      const auto& Q = q.at(draft_x, j);
      const int tok = draft_x[j];
      const double a = (Q[tok] > 0.0) ? std::min(1.0, P[tok] / Q[tok]) : 1.0;
      if (a < 1.0) {
        const double r0 = std::max(0.0, P[0] - Q[0]);
        const double r1 = std::max(0.0, P[1] - Q[1]);
        const double rsum = r0 + r1;
        for (int v = 0; v < 2; ++v) {
          const double rv = (v == 0) ? r0 : r1;
          const double pv = (rsum > 0.0) ? (rv / rsum) : P[v];
          if (pv > 0.0) {
            BlockOutcome bo{};
            bo.len = j + 1;
            for (int t = 0; t < j; ++t) bo.toks[static_cast<size_t>(t)] = draft_x[t];
            bo.toks[static_cast<size_t>(j)] = v;
            bo.prob = alive * (1.0 - a) * pv;
            out.push_back(bo);
          }
        }
      }
      alive *= a;
    }
    if (alive > 0.0) {
      if (emit_bonus || draft_len == 0) {
        const auto& P = p.at(draft_x, draft_len);
        for (int v = 0; v < 2; ++v) {
          if (P[v] > 0.0) {
            BlockOutcome bo{};
            bo.len = draft_len + 1;
            for (int t = 0; t < draft_len; ++t) bo.toks[static_cast<size_t>(t)] = draft_x[t];
            bo.toks[static_cast<size_t>(draft_len)] = v;
            bo.prob = alive * P[v];
            out.push_back(bo);
          }
        }
      } else {
        // Exact TV == 0.0 row-less leaf: keep all `draft_len` accepted tokens, sample no bonus!
        BlockOutcome bo{};
        bo.len = draft_len;
        for (int t = 0; t < draft_len; ++t) bo.toks[static_cast<size_t>(t)] = draft_x[t];
        bo.prob = alive;
        out.push_back(bo);
      }
    }
    return;
  }

  // Block verification (Sun et al., ICLR 2025, Alg. 2) extended with adaptive row-less leaf.
  std::array<double, 4> r{};
  r[0] = 1.0;
  for (int j = 0; j < draft_len; ++j) {
    const auto& P = p.at(draft_x, j);
    const auto& Q = q.at(draft_x, j);
    const int tok = draft_x[j];
    r[static_cast<size_t>(j + 1)] =
        (Q[tok] > 0.0) ? std::min(1.0, r[static_cast<size_t>(j)] * P[tok] / Q[tok]) : 1.0;
  }
  double left = 1.0;
  for (int i = draft_len; i >= 0; --i) {
    if (left <= 0.0) break;
    if (i == draft_len) {
      const double h = r[static_cast<size_t>(draft_len)];
      if (left * h > 0.0) {
        if (emit_bonus || draft_len == 0) {
          const auto& P = p.at(draft_x, draft_len);
          for (int v = 0; v < 2; ++v) {
            if (P[v] > 0.0) {
              BlockOutcome bo{};
              bo.len = draft_len + 1;
              for (int t = 0; t < draft_len; ++t) bo.toks[static_cast<size_t>(t)] = draft_x[t];
              bo.toks[static_cast<size_t>(draft_len)] = v;
              bo.prob = left * h * P[v];
              out.push_back(bo);
            }
          }
        } else {
          BlockOutcome bo{};
          bo.len = draft_len;
          for (int t = 0; t < draft_len; ++t) bo.toks[static_cast<size_t>(t)] = draft_x[t];
          bo.prob = left * h;
          out.push_back(bo);
        }
      }
      left *= (1.0 - h);
    } else {
      const auto& P = p.at(draft_x, i);
      const auto& Q = q.at(draft_x, i);
      const double ri = r[static_cast<size_t>(i)];
      const double res0 = std::max(0.0, ri * P[0] - Q[0]);
      const double res1 = std::max(0.0, ri * P[1] - Q[1]);
      const double S = res0 + res1;
      const double denom = S + 1.0 - ri;
      const double h = (denom > 0.0) ? (S / denom) : 1.0;
      if (left * h > 0.0) {
        for (int v = 0; v < 2; ++v) {
          const double rv = (v == 0) ? res0 : res1;
          const double pv = (S > 0.0) ? (rv / S) : P[v];
          if (pv > 0.0) {
            BlockOutcome bo{};
            bo.len = i + 1;
            for (int t = 0; t < i; ++t) bo.toks[static_cast<size_t>(t)] = draft_x[t];
            bo.toks[static_cast<size_t>(i)] = v;
            bo.prob = left * h * pv;
            out.push_back(bo);
          }
        }
      }
      left *= (1.0 - h);
    }
  }
}

// Extend a verified prefix block to exact transcript length L = 3 under target law `p`.
std::array<double, 8> extend_to_len3(const std::vector<BlockOutcome>& blocks,
                                     const BinaryAutoregModel& p) {
  std::array<double, 8> dist{};
  auto rec = [&](auto&& self, int cur_toks[3], int cur_len, double mass) -> void {
    if (mass <= 0.0) return;
    if (cur_len == 3) {
      const int code = (cur_toks[0] << 2) | (cur_toks[1] << 1) | cur_toks[2];
      dist[static_cast<size_t>(code)] += mass;
      return;
    }
    const auto& P = p.at(cur_toks, cur_len);
    for (int v = 0; v < 2; ++v) {
      if (P[v] > 0.0) {
        cur_toks[cur_len] = v;
        self(self, cur_toks, cur_len + 1, mass * P[v]);
      }
    }
  };
  for (const auto& bo : blocks) {
    int toks[3] = {};
    const int take = std::min(bo.len, 3);
    for (int t = 0; t < take; ++t) toks[t] = bo.toks[static_cast<size_t>(t)];
    rec(rec, toks, take, bo.prob);
  }
  return dist;
}

// Compute exact Total Variation distance between the joint B-stream output distribution under
// `DepthAllocator` (with K_max = 2, transcript length L = 3 per stream -> 8^B joint outcomes)
// and the independent product target distribution \prod_{i=0}^{B-1} P_i.
// When `leaky_drop_leaf == true` (control test), ignores row-less leaf tracking and tests only
// `alloc.rows(i)` drafts with `emit_bonus = true`.
double compute_joint_tv_depth_allocator(int B,
                                        const BinaryAutoregModel* qs,
                                        const BinaryAutoregModel* ps,
                                        const arcjet::CostTable& cost,
                                        float lambda,
                                        int max_draft_rows,
                                        bool block_mode,
                                        bool leaky_drop_leaf,
                                        uint64_t* out_rowless_leaves) {
  constexpr int kKMax = 2;
  size_t joint_size = 1u;
  for (int i = 0; i < B; ++i) joint_size *= 8u;
  std::vector<double> got_joint(joint_size, 0.0);

  struct DraftState {
    std::array<std::array<int, kKMax>, 3> toks{};
    std::array<int, 3> len{};
  };

  auto run_rounds = [&](auto&& self,
                        int round,
                        arcjet::DepthAllocator alloc,
                        std::array<uint8_t, 3> active,
                        int n_active,
                        DraftState ds,
                        double mass) -> void {
    if (mass <= 0.0) return;
    if (n_active == 0 || round == kKMax) {
      std::array<std::array<double, 8>, 3> stream_laws{};
      std::vector<BlockOutcome> outcomes;
      for (int i = 0; i < B; ++i) {
        const int tested_len = leaky_drop_leaf ? alloc.rows(i) : alloc.drawn(i);
        const bool bonus = leaky_drop_leaf ? true : alloc.emit_bonus(i);
        if (!bonus && out_rowless_leaves != nullptr) {
          ++(*out_rowless_leaves);
        }
        enumerate_verify_outcomes(ds.toks[static_cast<size_t>(i)].data(), tested_len, qs[i], ps[i],
                                  bonus, block_mode, outcomes);
        stream_laws[static_cast<size_t>(i)] = extend_to_len3(outcomes, ps[i]);
      }
      // Combine independent verification outcomes of this draft tree branch into joint table:
      auto combine = [&](auto&& cself, int s_idx, size_t code, double m) -> void {
        if (s_idx == B) {
          got_joint[code] += m;
          return;
        }
        for (size_t y = 0u; y < 8u; ++y) {
          const double py = stream_laws[static_cast<size_t>(s_idx)][y];
          if (py > 0.0) cself(cself, s_idx + 1, (code << 3u) | y, m * py);
        }
      };
      combine(combine, 0, 0u, mass);
      return;
    }

    // Enumerate all 2^n_active joint draws in this round:
    const uint32_t combos = 1u << static_cast<uint32_t>(n_active);
    for (uint32_t mask = 0u; mask < combos; ++mask) {
      DraftState next_ds = ds;
      std::array<float, 3> accept{};
      double draw_prob = 1.0;
      for (int a = 0; a < n_active; ++a) {
        const int sid = active[static_cast<size_t>(a)];
        const int cur_len = next_ds.len[static_cast<size_t>(sid)];
        const int v = static_cast<int>((mask >> static_cast<uint32_t>(a)) & 1u);
        const double qv =
            qs[sid].at(next_ds.toks[static_cast<size_t>(sid)].data(), cur_len)[static_cast<size_t>(v)];
        draw_prob *= qv;
        next_ds.toks[static_cast<size_t>(sid)][static_cast<size_t>(cur_len)] = v;
        next_ds.len[static_cast<size_t>(sid)] = cur_len + 1;
        // Feed the REALIZED drawn token probability q_i(v | prefix) into grant()!
        accept[static_cast<size_t>(a)] = static_cast<float>(qv);
      }
      if (draw_prob <= 0.0) continue;

      arcjet::DepthAllocator next_alloc = alloc;
      std::array<uint8_t, 3> next_ids = active;
      const int granted = next_alloc.grant(
          std::span<uint8_t>(next_ids.data(), static_cast<size_t>(n_active)),
          std::span<const float>(accept.data(), static_cast<size_t>(n_active)));
      self(self, round + 1, next_alloc, next_ids, granted, next_ds, mass * draw_prob);
    }
  };

  arcjet::DepthAllocator init_alloc(cost);
  init_alloc.begin(B, lambda, max_draft_rows, kKMax);
  std::array<uint8_t, 3> init_active = {0u, 1u, 2u};
  run_rounds(run_rounds, 0, init_alloc, init_active, B, DraftState{}, 1.0);

  // Compute exact independent product target distribution \prod_{i=0}^{B-1} P_i:
  std::array<std::array<double, 8>, 3> target_marginals{};
  for (int i = 0; i < B; ++i) {
    std::vector<BlockOutcome> empty_prefix = {BlockOutcome{0, {}, 1.0}};
    target_marginals[static_cast<size_t>(i)] = extend_to_len3(empty_prefix, ps[i]);
  }
  std::vector<double> want_joint(joint_size, 0.0);
  auto build_want = [&](auto&& wself, int s_idx, size_t code, double m) -> void {
    if (s_idx == B) {
      want_joint[code] = m;
      return;
    }
    for (size_t y = 0u; y < 8u; ++y) {
      wself(wself, s_idx + 1, (code << 3u) | y, m * target_marginals[static_cast<size_t>(s_idx)][y]);
    }
  };
  build_want(build_want, 0, 0u, 1.0);

  double sum_got = 0.0;
  double l1 = 0.0;
  for (size_t k = 0u; k < joint_size; ++k) {
    sum_got += got_joint[k];
    l1 += std::fabs(got_joint[k] - want_joint[k]);
  }
  if (std::fabs(sum_got - 1.0) > 1e-9) return 1.0;  // probability mass conservation failure
  return 0.5 * l1;
}

}  // namespace

// Slice 2: Exact TV == 0.000 joint-distribution check on random 2-stream & 3-stream models at
// T > 0 (and T == 0), proving zero cross-stream coupling and zero bias when non-granted streams
// keep their newest drawn token as a row-less leaf (`emit_bonus = false`), plus leaky controls!
ARCJET_TEST(slice2_exact_tv_zero_joint_distribution_2stream_and_3stream_t_pos_and_t0) {
  arcjet::CostTable cost{};
  // Concave + stepped cost table where marginal row cost ~ 6..10 ms so lambda in {0.05, 0.08}
  // actively splits [0.15, 0.85] probabilities across granted vs row-less leaf streams!
  for (int B = 2; B <= 3; ++B) {
    cost.verify_ms[static_cast<size_t>(B)][0] = 60.0f;
    cost.verify_ms[static_cast<size_t>(B)][1] = 69.0f;
    cost.verify_ms[static_cast<size_t>(B)][2] = 76.0f;
    cost.verify_ms[static_cast<size_t>(B)][3] = 82.0f;
    cost.verify_ms[static_cast<size_t>(B)][4] = 89.0f;
    cost.verify_ms[static_cast<size_t>(B)][5] = 95.0f;
    cost.verify_ms[static_cast<size_t>(B)][6] = 101.0f;
  }

  std::mt19937 rng(0x77002350u);
  double max_tv_b2_token = 0.0;
  double max_tv_b2_block = 0.0;
  double max_tv_b2_leaky = 0.0;
  uint64_t b2_leaves = 0ULL;

  for (int inst = 0; inst < 16; ++inst) {
    BinaryAutoregModel qs[2] = {BinaryAutoregModel::random_model(rng, false),
                                BinaryAutoregModel::random_model(rng, false)};
    BinaryAutoregModel ps[2] = {BinaryAutoregModel::random_model(rng, false),
                                BinaryAutoregModel::random_model(rng, false)};
    for (float lam : {0.045f, 0.075f}) {
      max_tv_b2_token = std::max(
          max_tv_b2_token,
          compute_joint_tv_depth_allocator(2, qs, ps, cost, lam, /*max_draft_rows=*/3,
                                           /*block_mode=*/false, /*leaky_drop_leaf=*/false,
                                           &b2_leaves));
      max_tv_b2_block = std::max(
          max_tv_b2_block,
          compute_joint_tv_depth_allocator(2, qs, ps, cost, lam, /*max_draft_rows=*/3,
                                           /*block_mode=*/true, /*leaky_drop_leaf=*/false,
                                           nullptr));
      max_tv_b2_leaky = std::max(
          max_tv_b2_leaky,
          compute_joint_tv_depth_allocator(2, qs, ps, cost, lam, /*max_draft_rows=*/3,
                                           /*block_mode=*/false, /*leaky_drop_leaf=*/true,
                                           nullptr));
    }
  }
  ASSERT_TRUE(b2_leaves > 0ULL);          // non-vacuous: row-less leaves actively occurred!
  ASSERT_TRUE(max_tv_b2_token < 1e-12);   // exact TV == 0.000 on 2-stream token verify!
  ASSERT_TRUE(max_tv_b2_block < 1e-12);   // exact TV == 0.000 on 2-stream block verify!
  ASSERT_TRUE(max_tv_b2_leaky > 0.02);    // control: dropping non-granted drawn token leaks TV > 0!

  double max_tv_b3_token = 0.0;
  double max_tv_b3_block = 0.0;
  double max_tv_b3_greedy = 0.0;
  double max_tv_b3_leaky = 0.0;
  uint64_t b3_leaves = 0ULL;

  for (int inst = 0; inst < 10; ++inst) {
    BinaryAutoregModel qs[3] = {BinaryAutoregModel::random_model(rng, false),
                                BinaryAutoregModel::random_model(rng, false),
                                BinaryAutoregModel::random_model(rng, false)};
    BinaryAutoregModel ps[3] = {BinaryAutoregModel::random_model(rng, false),
                                BinaryAutoregModel::random_model(rng, false),
                                BinaryAutoregModel::random_model(rng, false)};
    // Tight max_draft_rows = 2 for B = 3 forces at least 1 stream into row-less leaf in Round 0!
    max_tv_b3_token = std::max(
        max_tv_b3_token,
        compute_joint_tv_depth_allocator(3, qs, ps, cost, 0.065f, /*max_draft_rows=*/2,
                                         /*block_mode=*/false, /*leaky_drop_leaf=*/false,
                                         &b3_leaves));
    max_tv_b3_block = std::max(
        max_tv_b3_block,
        compute_joint_tv_depth_allocator(3, qs, ps, cost, 0.065f, /*max_draft_rows=*/2,
                                         /*block_mode=*/true, /*leaky_drop_leaf=*/false,
                                         nullptr));
    max_tv_b3_leaky = std::max(
        max_tv_b3_leaky,
        compute_joint_tv_depth_allocator(3, qs, ps, cost, 0.065f, /*max_draft_rows=*/2,
                                         /*block_mode=*/false, /*leaky_drop_leaf=*/true,
                                         nullptr));

    BinaryAutoregModel ps_greedy[3] = {BinaryAutoregModel::random_model(rng, true),
                                       BinaryAutoregModel::random_model(rng, true),
                                       BinaryAutoregModel::random_model(rng, true)};
    max_tv_b3_greedy = std::max(
        max_tv_b3_greedy,
        compute_joint_tv_depth_allocator(3, qs, ps_greedy, cost, 0.065f, /*max_draft_rows=*/2,
                                         /*block_mode=*/false, /*leaky_drop_leaf=*/false,
                                         nullptr));
  }
  ASSERT_TRUE(b3_leaves > 0ULL);
  ASSERT_TRUE(max_tv_b3_token < 1e-12);   // exact TV == 0.000 on 3-stream token verify!
  ASSERT_TRUE(max_tv_b3_block < 1e-12);   // exact TV == 0.000 on 3-stream block verify!
  ASSERT_TRUE(max_tv_b3_greedy < 1e-12);  // exact TV == 0.000 on 3-stream T == 0 greedy!
  ASSERT_TRUE(max_tv_b3_leaky > 0.02);    // control: dropping non-granted drawn token leaks TV > 0!
}

// Slice 3: Lookup/forced token priority (accept = 1.0), per-B Dinkelbach Price / PriceBook
// convergence, boundary/invalid-input guards (B=0, B>MaxB, NaN/Inf/OOB accept, K_max clamp),
// ARCJET_BATCH_SPEC_ALLOCATOR env toggle, and zero-heap-allocation verification.
ARCJET_TEST(slice3_lookup_priority_dinkelbach_convergence_guards_and_zero_alloc) {
  const arcjet::CostTable cost = arcjet::CostTable::arc140t_default();

  // 1. Per-B PriceBook seeded at B / V(B, 0) + Dinkelbach fixed-point convergence:
  arcjet::PriceBook book(cost, /*weight=*/0.05f);
  for (int B = 1; B <= 9; ++B) {
    const float expected_seed =
        static_cast<float>(B) / cost.verify_ms[static_cast<size_t>(B)][0];
    ASSERT_NEAR(book.lambda(B), expected_seed, 1e-5);
  }
  ASSERT_EQ(book.lambda(0), 0.0f);
  ASSERT_EQ(book.lambda(-3), 0.0f);
  ASSERT_NEAR(book.lambda(99), book.lambda(arcjet::kMaxStreams), 1e-6);

  // Closed-loop Dinkelbach convergence at B = 4:
  // Simulate 4 heterogeneous streams (accept rates 0.30, 0.65, 0.80, 0.96 -> lookup-like) for
  // 400 steps; verify B=4 lambda converges to the stationary E[tokens]/E[ms] root of
  // E[tokens - lambda * ms] = 0 without touching B=2 or B=8!
  const float b2_before = book.lambda(2);
  const float b8_before = book.lambda(8);
  const std::array<float, 4> true_rates = {0.30f, 0.65f, 0.80f, 0.96f};
  double total_tok = 0.0;
  double total_ms = 0.0;
  for (int step = 0; step < 400; ++step) {
    arcjet::DepthAllocator step_alloc(cost);
    step_alloc.begin(4, book.lambda(4), /*max_draft_rows=*/12, /*max_depth_per_stream=*/4);
    std::array<uint8_t, 4> ids = {0u, 1u, 2u, 3u};
    int n_act = 4;
    float draft_ms = 0.0f;
    for (int r = 0; r < 4 && n_act > 0; ++r) {
      std::array<float, 4> acc{};
      int neural_cnt = 0;
      for (int a = 0; a < n_act; ++a) {
        acc[static_cast<size_t>(a)] = true_rates[ids[static_cast<size_t>(a)]];
        if (ids[static_cast<size_t>(a)] != 3u) ++neural_cnt;
      }
      if (neural_cnt > 0) draft_ms += 0.9f + 0.3f * static_cast<float>(neural_cnt);
      n_act = step_alloc.grant(std::span<uint8_t>(ids.data(), static_cast<size_t>(n_act)),
                               std::span<const float>(acc.data(), static_cast<size_t>(n_act)));
    }
    // Expected tokens emitted for each stream i: 1 + sum_{j=1..rows(i)} p_i^j
    // (remember row-less leaf tests drawn(i) = rows(i)+1 without bonus, whose expected length is
    //  IDENTICAL to 1 + sum_{j=1..rows(i)} p_i^j by the TV == 0 lemma!).
    float exp_tok = 0.0f;
    for (int i = 0; i < 4; ++i) {
      float surv = 1.0f;
      float e_i = 1.0f;
      for (int j = 0; j < step_alloc.rows(i); ++j) {
        surv *= true_rates[static_cast<size_t>(i)];
        e_i += surv;
      }
      exp_tok += e_i;
    }
    const float step_ms = draft_ms + step_alloc.verify_ms();
    book.update(4, exp_tok, step_ms);
    if (step >= 200) {
      total_tok += static_cast<double>(exp_tok);
      total_ms += static_cast<double>(step_ms);
    }
  }
  const double stationary_rate = total_tok / total_ms;
  ASSERT_NEAR(book.lambda(4), stationary_rate, 2e-3);
  ASSERT_TRUE(book.lambda(4) > (4.0f / cost.verify_ms[4][0]) * 1.20f);  // > +20% over no-draft!
  ASSERT_EQ(book.lambda(2), b2_before);
  ASSERT_EQ(book.lambda(8), b8_before);

  // 2. Lookup / forced token priority (`accept = 1.0f`):
  //    Under a tight budget of 2 draft rows across 4 streams where streams 1 and 3 have lookup/forced
  //    tokens (`accept = 1.0f`) and streams 0 and 2 have neural drafts (`0.72f`, `0.81f`), streams 1
  //    and 3 MUST win the 2 verify rows across multiple rounds, while non-granted neural streams get
  //    `emit_bonus = false`!
  {
    arcjet::DepthAllocator alloc(cost);
    alloc.begin(/*streams=*/4, /*lambda=*/0.066f, /*max_draft_rows=*/3, /*max_depth=*/3);
    std::array<uint8_t, 4> ids = {0u, 1u, 2u, 3u};
    // Round 0: max_draft_rows=3, say 2 lookup (1.0), 1 strong neural (0.85), 1 weak neural (0.25):
    const std::array<float, 4> acc0 = {0.25f, 1.0f, 0.85f, 1.0f};
    const int g0 = alloc.grant(ids, acc0);
    ASSERT_EQ(g0, 3);  // 1, 3 (lookup 1.0) and 2 (0.85) pay; 0 (0.25) rejected -> row-less leaf!
    ASSERT_EQ(alloc.rows(0), 0);
    ASSERT_EQ(alloc.drawn(0), 1);
    ASSERT_TRUE(!alloc.emit_bonus(0));
    ASSERT_EQ(alloc.rows(1), 1);
    ASSERT_EQ(alloc.rows(2), 1);
    ASSERT_EQ(alloc.rows(3), 1);
    ASSERT_TRUE(alloc.emit_bonus(1) && alloc.emit_bonus(2) && alloc.emit_bonus(3));

    // Tighter cap test: only 2 draft rows total (`max_draft_rows = 2`), 2 lookup (`1.0f`) vs 2 high
    // neural (`0.91f`, `0.88f` — all 4 clear `hi`, testing the `sure > n` top-C_ij tiebreak!):
    alloc.begin(/*streams=*/4, /*lambda=*/0.050f, /*max_draft_rows=*/2, /*max_depth=*/3);
    std::array<uint8_t, 4> ids2 = {0u, 1u, 2u, 3u};
    const std::array<float, 4> acc_tight = {0.91f, 1.0f, 0.88f, 1.0f};
    const int g_tight = alloc.grant(ids2, acc_tight);
    ASSERT_EQ(g_tight, 2);
    ASSERT_EQ(alloc.rows(1), 1);
    ASSERT_EQ(alloc.rows(3), 1);
    ASSERT_EQ(alloc.rows(0), 0);
    ASSERT_EQ(alloc.rows(2), 0);
    ASSERT_TRUE(!alloc.emit_bonus(0) && !alloc.emit_bonus(2));
    ASSERT_TRUE(alloc.emit_bonus(1) && alloc.emit_bonus(3));
  }

  // 3. Boundary & invalid-input guards: B=0, B<0, B>kMaxStreams, NaN/Inf/OOB accept, K_max clamp,
  //    duplicate/OOB stream IDs, short accept span, and Price NaN/Inf/zero guards!
  {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    arcjet::DepthAllocator alloc(cost);
    // B = 0 and B < 0:
    alloc.begin(0, 0.05f);
    std::array<uint8_t, 2> ids0 = {0u, 1u};
    const std::array<float, 2> acc0 = {1.0f, 1.0f};
    ASSERT_EQ(alloc.grant(ids0, acc0), 0);
    ASSERT_EQ(alloc.draft_rows(), 0);
    ASSERT_EQ(alloc.verify_ms(), 0.0f);
    ASSERT_EQ(alloc.rows(0), 0);
    ASSERT_EQ(alloc.verify_rows(0), 0);

    alloc.begin(-5, qnan);
    ASSERT_EQ(alloc.grant(ids0, acc0), 0);

    // B > kMaxStreams clamped to kMaxStreams, K_max = 2 clamp, NaN / Inf / negative / >1 accept:
    alloc.begin(arcjet::kMaxStreams + 10, 0.05f, /*max_draft_rows=*/999, /*max_depth=*/2);
    ASSERT_EQ(alloc.streams(), arcjet::kMaxStreams);
    std::array<uint8_t, 6> bad_ids = {0u, 1u, 2u, 3u, 99u, 1u};  // OOB 99u + duplicate 1u
    const std::array<float, 5> bad_acc = {qnan, pinf, ninf, -0.5f, 1.0f};  // shorter than bad_ids!
    const int g_bad = alloc.grant(bad_ids, bad_acc);
    // Only stream 1 (`pinf -> clamped to 1.0f`) pays; NaN/ninf/-0.5 -> 0.0f rejected!
    ASSERT_EQ(g_bad, 1);
    ASSERT_EQ(bad_ids[0], 1u);
    ASSERT_EQ(alloc.rows(1), 1);
    ASSERT_EQ(alloc.rows(0), 0);
    ASSERT_TRUE(!alloc.emit_bonus(0));  // stream 0 drew with NaN -> kept as row-less leaf!
    ASSERT_EQ(alloc.rows(99), 0);
    ASSERT_EQ(alloc.rows(-1), 0);

    // K_max = 2 clamp prevents granting a 3rd verify row even with accept = 1.0f and lambda = 0:
    alloc.begin(2, /*lambda=*/0.0f, /*max_draft_rows=*/10, /*max_depth=*/2);
    for (int r = 0; r < 4; ++r) {
      std::array<uint8_t, 2> step_ids = {0u, 1u};
      const std::array<float, 2> ones = {1.0f, 1.0f};
      const int g = alloc.grant(step_ids, ones);
      if (r < 2) {
        ASSERT_EQ(g, 2);
      } else {
        ASSERT_EQ(g, 0);
      }
    }
    ASSERT_EQ(alloc.rows(0), 2);
    ASSERT_EQ(alloc.rows(1), 2);
    ASSERT_EQ(alloc.draft_rows(), 4);

    // Price NaN/Inf/zero/negative update guards:
    arcjet::Price pr(0.06f, 0.05f);
    const float lam0 = pr.lambda();
    ASSERT_NEAR(lam0, 0.06f, 1e-6);
    pr.update(qnan, 50.0f);
    pr.update(4.0f, qnan);
    pr.update(pinf, 50.0f);
    pr.update(4.0f, 0.0f);
    pr.update(4.0f, -10.0f);
    pr.update(-3.0f, 50.0f);
    ASSERT_TRUE(std::isfinite(pr.lambda()) && pr.lambda() > 0.0f);
  }

  // 4. ARCJET_BATCH_SPEC_ALLOCATOR env toggle + BatchedSpecReadyPublisher RAII tracking:
  {
    bool valid = false;
    ASSERT_TRUE(arcjet::parse_batch_spec_allocator_env(nullptr, true, &valid) && valid);
    ASSERT_TRUE(arcjet::parse_batch_spec_allocator_env("", true, &valid) && valid);
    ASSERT_TRUE(arcjet::parse_batch_spec_allocator_env("1", false, &valid) && valid);
    ASSERT_TRUE(arcjet::parse_batch_spec_allocator_env("TrUe", false, &valid) && valid);
    ASSERT_TRUE(arcjet::parse_batch_spec_allocator_env("ON", false, &valid) && valid);
    ASSERT_TRUE(!arcjet::parse_batch_spec_allocator_env("0", true, &valid) && valid);
    ASSERT_TRUE(!arcjet::parse_batch_spec_allocator_env("FaLsE", true, &valid) && valid);
    ASSERT_TRUE(!arcjet::parse_batch_spec_allocator_env("off", true, &valid) && valid);
    ASSERT_TRUE(arcjet::parse_batch_spec_allocator_env("bogus", true, &valid) && !valid);

    {
      // Unset, empty or unreadable = OFF: live runs were slower with the allocator on.
      ScopedEnvVar unset_env("ARCJET_BATCH_SPEC_ALLOCATOR", nullptr);
      ASSERT_TRUE(!arcjet::batch_spec_allocator_enabled());
    }
    {
      ScopedEnvVar empty_env("ARCJET_BATCH_SPEC_ALLOCATOR", "");
      ASSERT_TRUE(!arcjet::batch_spec_allocator_enabled());
    }
    {
      ScopedEnvVar bogus_env("ARCJET_BATCH_SPEC_ALLOCATOR", "bogus");
      ASSERT_TRUE(!arcjet::batch_spec_allocator_enabled());
    }
    {
      ScopedEnvVar off_env("ARCJET_BATCH_SPEC_ALLOCATOR", "0");
      ASSERT_TRUE(!arcjet::batch_spec_allocator_enabled());
    }
    {
      ScopedEnvVar on_env("ARCJET_BATCH_SPEC_ALLOCATOR", "1");
      ASSERT_TRUE(arcjet::batch_spec_allocator_enabled());
    }

    ASSERT_TRUE(!arcjet::any_batched_spec_runner_ready());
    {
      arcjet::BatchedSpecReadyPublisher pub1;
      arcjet::BatchedSpecReadyPublisher pub2;
      pub1.set_ready(true);
      pub1.set_ready(true);  // idempotent
      ASSERT_TRUE(arcjet::any_batched_spec_runner_ready());
      pub2.set_ready(true);
      pub1.set_ready(false);
      ASSERT_TRUE(arcjet::any_batched_spec_runner_ready());  // pub2 still live!
    }
    ASSERT_TRUE(!arcjet::any_batched_spec_runner_ready());  // pub2 RAII destructor cleared!
  }

  // 5. Zero heap allocations across 1,000 full steps at B = 9:
  {
    arcjet::DepthAllocator alloc(cost);
    arcjet::PriceBook pb(cost);
    std::array<float, 9> acc = {0.82f, 0.75f, 1.0f, 0.64f, 0.91f, 0.45f, 0.70f, 1.0f, 0.55f};
    g_da_allocs.store(0u, std::memory_order_relaxed);
    g_da_count_allocs.store(true, std::memory_order_relaxed);
    for (int step = 0; step < 1000; ++step) {
      alloc.begin(9, pb.lambda(9), 23, 4);
      std::array<uint8_t, 9> ids = {0, 1, 2, 3, 4, 5, 6, 7, 8};
      int n = 9;
      for (int r = 0; r < 4 && n > 0; ++r) {
        n = alloc.grant(std::span<uint8_t>(ids.data(), static_cast<size_t>(n)),
                        std::span<const float>(acc.data(), static_cast<size_t>(n)));
      }
      pb.update(9, 9.0f + 0.5f * static_cast<float>(alloc.draft_rows()), alloc.verify_ms());
    }
    g_da_count_allocs.store(false, std::memory_order_relaxed);
    ASSERT_EQ(g_da_allocs.load(std::memory_order_relaxed), uint64_t(0));
  }
}

#ifdef ARCJET_HAS_SERVER_LIB
// Slice 4: BatchDecodePolicy & EngineScheduler enable BatchedSpec across B = 2..8 when
// ARCJET_BATCH_SPEC_ALLOCATOR=1 and batched_spec_decode_ready() is true, while restoring legacy
// B >= 3 BatchedNoDraft when ARCJET_BATCH_SPEC_ALLOCATOR=0 or batched_spec_decode_ready() is false,
// and preserving online EMA slowdown fallback.
ARCJET_TEST(slice4_scheduler_enables_batched_spec_b2_to_b8_with_env_and_ready_gates) {
  using Policy = arcjet::server::BatchDecodePolicy;
  using Mode = Policy::MultiAgentMode;
  using Sched = arcjet::server::EngineScheduler;

  // 1. Default unloaded state (`any_batched_spec_runner_ready() == false`):
  //    Legacy Gate A2 / v1.9 priors apply: M=1 -> SoloMtp, M=2 -> BatchedSpec, M=3..12 -> BatchedNoDraft.
  {
    ScopedEnvVar env_on("ARCJET_BATCH_SPEC_ALLOCATOR", "1");
    ASSERT_TRUE(!arcjet::any_batched_spec_runner_ready());
    Policy p;
    ASSERT_EQ(static_cast<int>(p.choose_multiagent(1u)), static_cast<int>(Mode::SoloMtp));
    ASSERT_EQ(static_cast<int>(p.choose_multiagent(2u)), static_cast<int>(Mode::BatchedSpec));
    for (uint32_t m = 3u; m <= 12u; ++m) {
      ASSERT_EQ(static_cast<int>(p.choose_multiagent(m)), static_cast<int>(Mode::BatchedNoDraft));
    }
  }

  // 2. Loaded GPU runner state (`batched_spec_decode_ready() == true` via BatchedSpecReadyPublisher)
  //    with `ARCJET_BATCH_SPEC_ALLOCATOR=1` (opt-in):
  //    M = 2..8 ALL choose BatchedSpec! M = 1 -> SoloMtp, M = 9..12 -> BatchedNoDraft.
  {
    ScopedEnvVar env_on("ARCJET_BATCH_SPEC_ALLOCATOR", "1");
    arcjet::BatchedSpecReadyPublisher ready_pub;
    ready_pub.set_ready(true);

    Policy p;
    ASSERT_EQ(static_cast<int>(p.choose_multiagent(1u)), static_cast<int>(Mode::SoloMtp));
    for (uint32_t b = 2u; b <= 8u; ++b) {
      ASSERT_EQ(static_cast<int>(p.choose_multiagent(b)), static_cast<int>(Mode::BatchedSpec));
    }
    for (uint32_t b = 9u; b <= 12u; ++b) {
      ASSERT_EQ(static_cast<int>(p.choose_multiagent(b)), static_cast<int>(Mode::BatchedNoDraft));
    }

    // EngineScheduler stats().mode_by_m[2..8] also reports BatchedSpec, and grants allow_speculation=true
    // to a 4-stream concurrent batch rendezvous!
    Sched::Config scfg;
    scfg.max_active = 12u;
    scfg.max_batch = 12u;
    scfg.batch_enabled = true;
    scfg.batch_coalesce_ms = 20u;
    Sched sched(scfg);
    const auto st0 = sched.stats();
    for (uint32_t b = 2u; b <= 8u; ++b) {
      ASSERT_EQ(static_cast<int>(st0.mode_by_m[b]), static_cast<int>(Mode::BatchedSpec));
    }
    for (uint32_t b = 9u; b <= 12u; ++b) {
      ASSERT_EQ(static_cast<int>(st0.mode_by_m[b]), static_cast<int>(Mode::BatchedNoDraft));
    }

    // Online EMA safety gate: if BatchedSpec empirically underperforms BatchedNoDraft at B=4 or B=8,
    // policy demotes cleanly to BatchedNoDraft!
    p.observe_batch_mode(Mode::BatchedNoDraft, 4u, /*wall_ms=*/70.0, /*emitted=*/4u);  // 57.1 tok/s
    for (int i = 0; i < 4; ++i) {
      p.observe_batch_mode(Mode::BatchedSpec, 4u, /*wall_ms=*/120.0, /*emitted=*/5u);  // 41.7 tok/s
    }
    ASSERT_EQ(static_cast<int>(p.choose_multiagent(4u)), static_cast<int>(Mode::BatchedNoDraft));

    p.observe_batch_mode(Mode::BatchedNoDraft, 8u, /*wall_ms=*/100.0, /*emitted=*/8u);  // 80.0 tok/s
    for (int i = 0; i < 4; ++i) {
      p.observe_batch_mode(Mode::BatchedSpec, 8u, /*wall_ms=*/160.0, /*emitted=*/9u);   // 56.25 tok/s
    }
    ASSERT_EQ(static_cast<int>(p.choose_multiagent(8u)), static_cast<int>(Mode::BatchedNoDraft));

    // 3. `ARCJET_BATCH_SPEC_ALLOCATOR=0` kill switch: even with `ready_pub` active, immediately
    //    restores legacy B=2 -> BatchedSpec, B=3..12 -> BatchedNoDraft!
    ScopedEnvVar env_off("ARCJET_BATCH_SPEC_ALLOCATOR", "0");
    Policy p_off;
    ASSERT_EQ(static_cast<int>(p_off.choose_multiagent(2u)), static_cast<int>(Mode::BatchedSpec));
    for (uint32_t b = 3u; b <= 12u; ++b) {
      ASSERT_EQ(static_cast<int>(p_off.choose_multiagent(b)),
                static_cast<int>(Mode::BatchedNoDraft));
    }
  }
}
#endif

// Slice 5: Qwen4Runner batched_speculative_decode_step wiring, env helper, unloaded
// BatchedSpecReadyPublisher safety invariant, and argument/readiness safety gates across B = 2..8.
ARCJET_TEST(slice5_runner_wiring_env_ready_publisher_and_safety_gates) {
  namespace q4 = arcjet::models::qwen4;

  // 1. Runner env parser parity (`ARCJET_BATCH_SPEC_ALLOCATOR`, default ON = true):
  ASSERT_TRUE(q4::resolve_batch_spec_allocator_env(nullptr, true));
  ASSERT_TRUE(q4::resolve_batch_spec_allocator_env("", true));
  ASSERT_TRUE(q4::resolve_batch_spec_allocator_env("1", false));
  ASSERT_TRUE(q4::resolve_batch_spec_allocator_env("true", false));
  ASSERT_TRUE(q4::resolve_batch_spec_allocator_env("ON", false));
  ASSERT_TRUE(!q4::resolve_batch_spec_allocator_env("0", true));
  ASSERT_TRUE(!q4::resolve_batch_spec_allocator_env("false", true));
  ASSERT_TRUE(!q4::resolve_batch_spec_allocator_env("OFF", true));

  // 2. Unloaded Qwen4Runner MUST never falsely publish `any_batched_spec_runner_ready() == true`,
  //    even when `enable_conversation_slots(8)` and `set_batched_spec_decode(true)` are called:
  ASSERT_TRUE(!arcjet::any_batched_spec_runner_ready());
  {
    q4::Qwen4Runner runner;
    ASSERT_TRUE(!runner.is_loaded());
    ASSERT_TRUE(!runner.batched_spec_decode_ready());
    ASSERT_TRUE(!arcjet::any_batched_spec_runner_ready());

    runner.enable_conversation_slots(8u);
    runner.set_batched_spec_decode(true);
    ASSERT_TRUE(!runner.batched_spec_decode_ready());
    ASSERT_TRUE(!arcjet::any_batched_spec_runner_ready());

    runner.set_batched_spec_decode(false);
    ASSERT_TRUE(!runner.batched_spec_decode_enabled());
    ASSERT_TRUE(!arcjet::any_batched_spec_runner_ready());
    runner.set_batched_spec_decode(true);

    // 3. Safety gates on `batched_speculative_decode_step`:
    std::array<q4::Qwen4Runner::BatchedSpecRequest, 13> reqs{};
    std::array<q4::Qwen4Runner::BatchedSpecOutput, 13> outs{};
    ASSERT_EQ(static_cast<int>(runner.batched_speculative_decode_step(nullptr, 4u, outs.data()).error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
    ASSERT_EQ(static_cast<int>(runner.batched_speculative_decode_step(reqs.data(), 4u, nullptr).error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
    ASSERT_EQ(static_cast<int>(runner.batched_speculative_decode_step(reqs.data(), 1u, outs.data()).error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
    ASSERT_EQ(static_cast<int>(runner.batched_speculative_decode_step(reqs.data(), 13u, outs.data()).error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
    for (uint32_t b = 2u; b <= 9u; ++b) {
      const auto res = runner.batched_speculative_decode_step(reqs.data(), b, outs.data());
      ASSERT_TRUE(!res.ok());
      ASSERT_EQ(static_cast<int>(res.error()), static_cast<int>(arcjet::ErrorCode::INTERNAL_ERROR));
    }
  }
  ASSERT_TRUE(!arcjet::any_batched_spec_runner_ready());
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
