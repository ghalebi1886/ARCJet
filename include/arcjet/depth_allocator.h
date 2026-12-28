#pragma once
// ARCJet v3.5 Multi-Stream Heterogeneous Draft Depth Allocator (TV == 0.000)
//
// Pure header-only C++20 deep module: zero GPU headers, zero heap allocations, `noexcept`
// everywhere, `-Wall -Wextra -Wpedantic -Werror` clean.
//
// Maximises once per step:
//     E[tokens] - lambda * E[time],    lambda = long-run tokens / ms (Dinkelbach root).
//   * A verify row for draft j of stream i is worth C_ij = P(drafts 1..j of stream i all accept),
//     whether the next token is a tested draft or a bonus sample.
//   * One verify pass with B streams (B base rows) and S draft rows costs V(B, S), independent
//     of which streams own the S draft rows.
//
// Exactness invariant (Theorem 1, TV == 0.000 at all T >= 0):
//   A TOKEN THAT HAS BEEN DRAWN IS ALWAYS TESTED.
//   Round-by-round grant() only decides which streams receive a verify row and draw AGAIN in the
//   NEXT round. Any stream not granted keeps its newest drawn token as a row-less leaf tested on
//   the row it already owns (`emit_bonus = false`).

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <span>

namespace arcjet {

inline constexpr int kMaxStreams = 16;
inline constexpr int kMaxDraftRows = 128;  // total S across all B streams

namespace detail {

inline double arc140t_v_today_one_stream(int m) noexcept {
  struct Pt {
    int m;
    double ms;
  };
  static constexpr std::array<Pt, 8> kPts = {{
      {1, 39.0},
      {2, 49.5},
      {3, 59.0},
      {4, 68.0},
      {5, 76.0},
      {6, 84.0},
      {8, 100.0},
      {16, 151.0},
  }};
  if (m <= kPts.front().m) return kPts.front().ms;
  if (m >= kPts.back().m) {
    const auto& p0 = kPts[kPts.size() - 2u];
    const auto& p1 = kPts[kPts.size() - 1u];
    const double slope = (p1.ms - p0.ms) / static_cast<double>(p1.m - p0.m);
    return p1.ms + slope * static_cast<double>(m - p1.m);
  }
  for (size_t i = 1u; i < kPts.size(); ++i) {
    if (m <= kPts[i].m) {
      const double frac =
          static_cast<double>(m - kPts[i - 1u].m) / static_cast<double>(kPts[i].m - kPts[i - 1u].m);
      return kPts[i - 1u].ms + (kPts[i].ms - kPts[i - 1u].ms) * frac;
    }
  }
  return kPts.back().ms;
}

// Expected unique experts per layer out of 256 (top-8 uniform popularity pi = 8/256 = 1/32,
// lag-1 intra-stream routing correlation rho ~ 0.375346 calibrated against U(2,3,4,8)).
inline double arc140t_unique_experts_uniform(int B, int S, double rho) noexcept {
  constexpr double kNumExperts = 256.0;
  constexpr double kPi = 8.0 / 256.0;
  const double r_clamped = std::clamp(rho, 0.0, 1.0);
  const double miss_base = std::pow(1.0 - kPi, static_cast<double>(std::max(0, B)));
  const double miss_draft =
      std::pow(1.0 - (1.0 - r_clamped) * kPi, static_cast<double>(std::max(0, S)));
  return kNumExperts * (1.0 - miss_base * miss_draft);
}

inline void skip_ws(const char*& p) noexcept {
  while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) ++p;
}

inline bool parse_nonneg_int_token(const char*& p, bool allow_quotes, int hi, int* out) noexcept {
  skip_ws(p);
  const bool quoted = allow_quotes && (*p == '"');
  if (quoted) ++p;
  if (*p < '0' || *p > '9') return false;
  long acc = 0;
  while (*p >= '0' && *p <= '9') {
    acc = acc * 10L + (*p - '0');
    if (acc > static_cast<long>(hi)) return false;
    ++p;
  }
  if (quoted) {
    if (*p != '"') return false;
    ++p;
  }
  *out = static_cast<int>(acc);
  return true;
}

inline bool parse_nonneg_float_token(const char*& p, float* out) noexcept {
  skip_ws(p);
  if (*p == '\0') return false;
  char* end = nullptr;
  const float val = std::strtof(p, &end);
  if (end == p || !std::isfinite(val) || val < 0.0f) return false;
  p = end;
  *out = val;
  return true;
}

struct GridAnchor {
  int s = 0;
  float ms = 0.0f;
};

inline bool interpolate_stream_anchors(GridAnchor* anchors,
                                       int count,
                                       std::array<float, kMaxDraftRows + 1>& dst) noexcept {
  if (anchors == nullptr || count < 2) return false;
  for (int i = 1; i < count; ++i) {
    const GridAnchor key = anchors[i];
    int j = i - 1;
    while (j >= 0 && anchors[j].s > key.s) {
      anchors[j + 1] = anchors[j];
      --j;
    }
    anchors[j + 1] = key;
  }
  if (anchors[0].s != 0) return false;
  for (int i = 1; i < count; ++i) {
    if (anchors[i].s <= anchors[i - 1].s) return false;  // duplicate S
  }
  for (int s = 0; s <= kMaxDraftRows; ++s) {
    int seg = count - 1;
    for (int i = 1; i < count; ++i) {
      if (s <= anchors[i].s) {
        seg = i;
        break;
      }
    }
    const GridAnchor a0 = anchors[seg - 1];
    const GridAnchor a1 = anchors[seg];
    const double slope =
        (static_cast<double>(a1.ms) - static_cast<double>(a0.ms)) / static_cast<double>(a1.s - a0.s);
    const double val = static_cast<double>(a0.ms) + slope * static_cast<double>(s - a0.s);
    dst[static_cast<size_t>(s)] = static_cast<float>(std::max(0.0, val));
  }
  return true;
}

}  // namespace detail

// verify_ms[B][S], measured/calibrated with B base rows from B streams + S total draft rows.
// Entries need not be concave.
struct CostTable {
  std::array<std::array<float, kMaxDraftRows + 1>, kMaxStreams + 1> verify_ms{};

  // Calibrated Arc Pro 140T multi-stream verify table matching `moe_spec_frontier.py` ("today"
  // curve: one-stream V(M) + 1.45 ms per extra unique expert from multi-stream U(B, S)).
  static CostTable arc140t_default(float rho = 0.375346f, float beta = 1.45f) noexcept {
    CostTable tbl{};
    const double r = std::isfinite(rho) ? std::clamp(static_cast<double>(rho), 0.0, 1.0) : 0.375346;
    const double b_ms =
        (std::isfinite(beta) && beta >= 0.0f) ? static_cast<double>(beta) : 1.45;
    for (int B = 1; B <= kMaxStreams; ++B) {
      for (int S = 0; S <= kMaxDraftRows; ++S) {
        const int tot_m = B + S;
        const double v_base = detail::arc140t_v_today_one_stream(tot_m);
        double extra_experts = 0.0;
        if (B > 1) {
          const double u_multi = detail::arc140t_unique_experts_uniform(B, S, r);
          const double u_solo = detail::arc140t_unique_experts_uniform(1, tot_m - 1, r);
          extra_experts = std::max(0.0, u_multi - u_solo);
        }
        tbl.verify_ms[static_cast<size_t>(B)][static_cast<size_t>(S)] =
            static_cast<float>(v_base + b_ms * extra_experts);
      }
    }
    return tbl;
  }

  // Zero-heap grid override supporting BOTH `--verify-grid` JSON (`{"4":{"0":80,"4":111}}`)
  // and compact env strings (`4:0=80,4=111; 8:0=125.3,8=176`). Rejects malformed specs
  // atomically without mutating `verify_ms`.
  bool apply_grid_override(const char* spec) noexcept {
    if (spec == nullptr) return false;
    const char* p = spec;
    detail::skip_ws(p);
    if (*p == '\0') return false;

    std::array<std::array<float, kMaxDraftRows + 1>, kMaxStreams + 1> staged = verify_ms;
    bool any_stream = false;

    if (*p == '{') {
      ++p;
      for (;;) {
        detail::skip_ws(p);
        if (*p == '}' && any_stream) {
          ++p;
          break;
        }
        int B = 0;
        if (!detail::parse_nonneg_int_token(p, /*allow_quotes=*/true, kMaxStreams, &B) || B < 1) {
          return false;
        }
        detail::skip_ws(p);
        if (*p != ':') return false;
        ++p;
        detail::skip_ws(p);
        if (*p != '{') return false;
        ++p;

        std::array<detail::GridAnchor, kMaxDraftRows + 1> anchors{};
        int count = 0;
        for (;;) {
          if (count > kMaxDraftRows) return false;
          int S = 0;
          if (!detail::parse_nonneg_int_token(p, /*allow_quotes=*/true, kMaxDraftRows, &S)) {
            return false;
          }
          detail::skip_ws(p);
          if (*p != ':') return false;
          ++p;
          float ms = 0.0f;
          if (!detail::parse_nonneg_float_token(p, &ms)) return false;
          anchors[static_cast<size_t>(count++)] = detail::GridAnchor{S, ms};
          detail::skip_ws(p);
          if (*p == ',') {
            ++p;
            continue;
          }
          if (*p == '}') {
            ++p;
            break;
          }
          return false;
        }
        if (!detail::interpolate_stream_anchors(anchors.data(), count,
                                                staged[static_cast<size_t>(B)])) {
          return false;
        }
        any_stream = true;
        detail::skip_ws(p);
        if (*p == ',') {
          ++p;
          continue;
        }
        if (*p == '}') {
          ++p;
          break;
        }
        return false;
      }
      detail::skip_ws(p);
      if (*p != '\0' || !any_stream) return false;
      verify_ms = staged;
      return true;
    }

    // Compact format: "B:S=ms,S=ms; B:S=ms,S=ms"
    for (;;) {
      detail::skip_ws(p);
      if (*p == '\0') break;
      int B = 0;
      if (!detail::parse_nonneg_int_token(p, /*allow_quotes=*/false, kMaxStreams, &B) || B < 1) {
        return false;
      }
      detail::skip_ws(p);
      if (*p != ':') return false;
      ++p;

      std::array<detail::GridAnchor, kMaxDraftRows + 1> anchors{};
      int count = 0;
      for (;;) {
        if (count > kMaxDraftRows) return false;
        int S = 0;
        if (!detail::parse_nonneg_int_token(p, /*allow_quotes=*/false, kMaxDraftRows, &S)) {
          return false;
        }
        detail::skip_ws(p);
        if (*p != '=') return false;
        ++p;
        float ms = 0.0f;
        if (!detail::parse_nonneg_float_token(p, &ms)) return false;
        anchors[static_cast<size_t>(count++)] = detail::GridAnchor{S, ms};
        detail::skip_ws(p);
        if (*p == ',') {
          ++p;
          continue;
        }
        break;
      }
      if (!detail::interpolate_stream_anchors(anchors.data(), count,
                                              staged[static_cast<size_t>(B)])) {
        return false;
      }
      any_stream = true;
      detail::skip_ws(p);
      if (*p == ';') {
        ++p;
        continue;
      }
      if (*p == '\0') break;
      return false;
    }

    if (!any_stream) return false;
    verify_ms = staged;
    return true;
  }

  static CostTable from_env(const char* grid_env = std::getenv("ARCJET_DEPTH_ALLOC_VERIFY_GRID")) noexcept {
    CostTable tbl = arc140t_default();
    if (grid_env != nullptr && grid_env[0] != '\0') {
      if (!tbl.apply_grid_override(grid_env)) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed)) {
          std::fprintf(stderr,
                       "[arcjet-depth-alloc] WARNING: invalid ARCJET_DEPTH_ALLOC_VERIFY_GRID='%s'; "
                       "using calibrated Arc 140T defaults\n",
                       grid_env);
        }
      }
    }
    return tbl;
  }
};

class DepthAllocator {
 public:
  explicit DepthAllocator(const CostTable& cost) noexcept : cost_(&cost) {}

  void begin(int streams,
             float lambda_tokens_per_ms,
             int max_draft_rows = kMaxDraftRows,
             int max_depth_per_stream = kMaxDraftRows) noexcept {
    B_ = std::clamp(streams, 0, kMaxStreams);
    S_ = 0;
    lambda_ = (std::isfinite(lambda_tokens_per_ms) && lambda_tokens_per_ms > 0.0f)
                  ? lambda_tokens_per_ms
                  : 0.0f;
    max_draft_rows_ = std::clamp(max_draft_rows, 0, kMaxDraftRows);
    max_depth_ = std::clamp(max_depth_per_stream, 0, kMaxDraftRows);
    chain_.fill(1.0f);
    rows_.fill(0);
    drawn_.fill(0);
    emit_bonus_.fill(true);
  }

  // ids[a] drew a token whose acceptance probability is accept[a].
  // Moves the streams that receive a verify row for it to the front of `ids` and returns how many
  // there are. O(n), plus an insertion sort of only the streams inside the narrow [lo, hi] band.
  int grant(std::span<std::uint8_t> ids, std::span<const float> accept) noexcept {
    if (B_ <= 0 || ids.empty()) return 0;
    const int rem_rows = max_draft_rows_ - S_;
    const int n = std::min(static_cast<int>(ids.size()), rem_rows);

    const float* v =
        (n > 0) ? (cost_->verify_ms[static_cast<std::size_t>(B_)].data() + S_) : nullptr;
    double lo = 0.0;
    double hi = 0.0;
    if (n > 0) {
      lo = static_cast<double>(v[1]) - static_cast<double>(v[0]);
      hi = lo;
      for (int a = 2; a <= n; ++a) {
        const double dv = static_cast<double>(v[a]) - static_cast<double>(v[a - 1]);
        lo = std::min(lo, dv);
        hi = std::max(hi, dv);
      }
      const double lam = static_cast<double>(lambda_);
      lo = lo * lam - 1e-6;
      hi = hi * lam + 1e-6;
    }

    std::array<std::uint8_t, kMaxStreams> band{};
    std::array<bool, kMaxStreams> seen_id{};
    int sure = 0;
    int m = 0;

    for (std::size_t a = 0; a < ids.size(); ++a) {
      const std::uint8_t i = ids[a];
      if (i >= static_cast<std::uint8_t>(B_) || seen_id[i] || !emit_bonus_[i]) continue;
      seen_id[i] = true;
      ++drawn_[i];
      emit_bonus_[i] = false;  // row-less leaf unless granted a new verify row below

      const float raw_acc = (a < accept.size()) ? accept[a] : 0.0f;
      const float san_acc =
          !(raw_acc > 0.0f) ? 0.0f : ((raw_acc >= 1.0f) ? 1.0f : raw_acc);
      const float c = (chain_[i] *= san_acc);
      if (n <= 0 || rows_[i] >= max_depth_) continue;

      const double cd = static_cast<double>(c);
      if (cd >= hi) {  // pays at every row count: sure
        ids[static_cast<std::size_t>(sure++)] = i;
      } else if (cd > lo) {  // depends on row count: keep sorted descending in band
        int p = m++;
        for (; p > 0 && chain_[band[static_cast<std::size_t>(p - 1)]] < c; --p) {
          band[static_cast<std::size_t>(p)] = band[static_cast<std::size_t>(p - 1)];
        }
        band[static_cast<std::size_t>(p)] = i;
      }
    }

    if (n <= 0) return 0;

    // If more streams cleared `hi` than remaining row budget `n`, pick the `n` largest C_ij.
    if (sure > n) {
      for (int k = 1; k < sure; ++k) {
        const std::uint8_t key = ids[static_cast<std::size_t>(k)];
        const float ck = chain_[key];
        int p = k;
        for (; p > 0 && chain_[ids[static_cast<std::size_t>(p - 1)]] < ck; --p) {
          ids[static_cast<std::size_t>(p)] = ids[static_cast<std::size_t>(p - 1)];
        }
        ids[static_cast<std::size_t>(p)] = key;
      }
      sure = n;
    }

    // V(B, S) need not be concave: scan every prefix length t in [1..m] rather than stopping early.
    int take = 0;
    double gain = 0.0;
    double best = 0.0;
    const double lam = static_cast<double>(lambda_);
    const double v_sure = static_cast<double>(v[sure]);
    for (int t = 1; t <= m && sure + t <= n; ++t) {
      gain += static_cast<double>(chain_[band[static_cast<std::size_t>(t - 1)]]);
      const double value = gain - lam * (static_cast<double>(v[sure + t]) - v_sure);
      if (value > best) {
        best = value;
        take = t;
      }
    }
    for (int t = 0; t < take; ++t) {
      ids[static_cast<std::size_t>(sure + t)] = band[static_cast<std::size_t>(t)];
    }

    const int granted = sure + take;
    for (int a = 0; a < granted; ++a) {
      const std::uint8_t gi = ids[static_cast<std::size_t>(a)];
      ++rows_[gi];
      emit_bonus_[gi] = true;
    }
    S_ += granted;
    return granted;
  }

  int rows(int stream) const noexcept {
    if (stream < 0 || stream >= B_) return 0;
    return rows_[static_cast<std::size_t>(stream)];
  }
  int verify_rows(int stream) const noexcept {
    if (stream < 0 || stream >= B_) return 0;
    return 1 + rows_[static_cast<size_t>(stream)];
  }
  int drawn(int stream) const noexcept {
    if (stream < 0 || stream >= B_) return 0;
    return drawn_[static_cast<std::size_t>(stream)];
  }
  bool emit_bonus(int stream) const noexcept {
    if (stream < 0 || stream >= B_) return true;
    return emit_bonus_[static_cast<std::size_t>(stream)];
  }
  int draft_rows() const noexcept { return S_; }
  int streams() const noexcept { return B_; }
  float verify_ms() const noexcept {
    if (B_ <= 0) return 0.0f;
    return cost_->verify_ms[static_cast<std::size_t>(B_)][static_cast<std::size_t>(S_)];
  }

 private:
  const CostTable* cost_;
  int B_ = 0;
  int S_ = 0;
  int max_draft_rows_ = kMaxDraftRows;
  int max_depth_ = kMaxDraftRows;
  float lambda_ = 0.0f;
  std::array<float, kMaxStreams> chain_{};
  std::array<int, kMaxStreams> rows_{};
  std::array<int, kMaxStreams> drawn_{};
  std::array<bool, kMaxStreams> emit_bonus_{};
};

// Dinkelbach throughput price tracker: lambda = E[tokens] / E[ms] over recent steps.
class Price {
 public:
  Price() noexcept : tok_(2.5f), ms_(50.0f), w_(0.005f) {}
  explicit Price(float tokens_per_ms, float weight = 0.005f) noexcept {
    const float safe_rate =
        (std::isfinite(tokens_per_ms) && tokens_per_ms >= 0.0f) ? tokens_per_ms : 0.05f;
    const float safe_w =
        (std::isfinite(weight) && weight > 0.0f) ? std::clamp(weight, 1e-5f, 1.0f) : 0.005f;
    tok_ = safe_rate * 50.0f;
    ms_ = 50.0f;
    w_ = safe_w;
  }

  float lambda() const noexcept {
    const float safe_tok = (std::isfinite(tok_) && tok_ >= 0.0f) ? tok_ : 0.0f;
    const float safe_ms = (std::isfinite(ms_) && ms_ >= 1e-3f) ? ms_ : 1e-3f;
    return safe_tok / safe_ms;
  }

  void update(float tokens, float ms) noexcept {
    if (!std::isfinite(tokens) || !std::isfinite(ms) || tokens < 0.0f || ms <= 0.0f) return;
    const float safe_ms = std::max(1e-3f, ms);
    if (!std::isfinite(tok_) || tok_ < 0.0f) tok_ = tokens;
    if (!std::isfinite(ms_) || ms_ < 1e-3f) ms_ = safe_ms;
    tok_ += w_ * (tokens - tok_);
    ms_ += w_ * (safe_ms - ms_);
    if (!std::isfinite(tok_) || tok_ < 0.0f) tok_ = 0.0f;
    if (!std::isfinite(ms_) || ms_ < 1e-3f) ms_ = 1e-3f;
  }

 private:
  float tok_ = 2.5f;
  float ms_ = 50.0f;
  float w_ = 0.005f;
};

// Per-B Dinkelbach lambda book: one Price per stream count B in [1..kMaxStreams], seeded at B / V(B, 0).
class PriceBook {
 public:
  PriceBook() noexcept { reset(CostTable::arc140t_default()); }
  explicit PriceBook(const CostTable& cost, float weight = 0.005f) noexcept {
    reset(cost, weight);
  }

  void reset(const CostTable& cost, float weight = 0.005f) noexcept {
    prices_[0] = Price(0.0f, weight);
    for (int B = 1; B <= kMaxStreams; ++B) {
      const float v0 = cost.verify_ms[static_cast<size_t>(B)][0];
      const float seed = (std::isfinite(v0) && v0 > 1e-3f) ? (static_cast<float>(B) / v0) : 0.05f;
      prices_[static_cast<size_t>(B)] = Price(seed, weight);
    }
  }

  float lambda(int streams) const noexcept {
    if (streams <= 0) return 0.0f;
    const int idx = std::min(streams, kMaxStreams);
    return prices_[static_cast<size_t>(idx)].lambda();
  }

  void update(int streams, float tokens, float ms) noexcept {
    if (streams <= 0) return;
    const int idx = std::min(streams, kMaxStreams);
    prices_[static_cast<size_t>(idx)].update(tokens, ms);
  }

 private:
  std::array<Price, kMaxStreams + 1> prices_{};
};

inline constexpr uint32_t kBatchSpecAllocatorMaxSchedulerB = 8u;

namespace detail {

inline bool ascii_ieq(const char* a, const char* b) noexcept {
  if (a == nullptr || b == nullptr) return false;
  while (*a != '\0' && *b != '\0') {
    const unsigned char ca = static_cast<unsigned char>(*a++);
    const unsigned char cb = static_cast<unsigned char>(*b++);
    if (std::tolower(ca) != std::tolower(cb)) return false;
  }
  return *a == '\0' && *b == '\0';
}

inline std::atomic<uint32_t>& batched_spec_ready_runner_count() noexcept {
  static std::atomic<uint32_t> count{0u};
  return count;
}

}  // namespace detail

inline bool parse_batch_spec_allocator_env(const char* raw,
                                           bool default_val = false,
                                           bool* out_valid = nullptr) noexcept {
  if (out_valid != nullptr) *out_valid = true;
  if (raw == nullptr) return default_val;
  const char* p = raw;
  detail::skip_ws(p);
  if (*p == '\0') return default_val;

  // Copy trimmed token into small stack buffer (zero heap allocation).
  std::array<char, 16> buf{};
  size_t len = 0u;
  while (*p != '\0' && !std::isspace(static_cast<unsigned char>(*p))) {
    if (len + 1u >= buf.size()) {
      if (out_valid != nullptr) *out_valid = false;
      return default_val;
    }
    buf[len++] = *p++;
  }
  detail::skip_ws(p);
  if (*p != '\0') {
    if (out_valid != nullptr) *out_valid = false;
    return default_val;
  }
  buf[len] = '\0';

  if (detail::ascii_ieq(buf.data(), "1") || detail::ascii_ieq(buf.data(), "true") ||
      detail::ascii_ieq(buf.data(), "yes") || detail::ascii_ieq(buf.data(), "on")) {
    return true;
  }
  if (detail::ascii_ieq(buf.data(), "0") || detail::ascii_ieq(buf.data(), "false") ||
      detail::ascii_ieq(buf.data(), "no") || detail::ascii_ieq(buf.data(), "off")) {
    return false;
  }
  if (out_valid != nullptr) *out_valid = false;
  return default_val;
}

// Opt-in (default OFF): see docs/adr/0012 Decision 4 and verification/v35 for the live comparison.
inline bool batch_spec_allocator_enabled() noexcept {
  const char* raw = std::getenv("ARCJET_BATCH_SPEC_ALLOCATOR");
  bool valid = true;
  const bool enabled = parse_batch_spec_allocator_env(raw, /*default_val=*/false, &valid);
  if (!valid) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(stderr,
                   "[arcjet-depth-alloc] WARNING: invalid ARCJET_BATCH_SPEC_ALLOCATOR='%s' "
                   "(expected 1/true/on or 0/false/off); using default 0\n",
                   raw ? raw : "");
    }
  }
  return enabled;
}

inline bool any_batched_spec_runner_ready() noexcept {
  return detail::batched_spec_ready_runner_count().load(std::memory_order_acquire) > 0u;
}

class BatchedSpecReadyPublisher {
 public:
  BatchedSpecReadyPublisher() noexcept = default;
  ~BatchedSpecReadyPublisher() noexcept { set_ready(false); }
  BatchedSpecReadyPublisher(const BatchedSpecReadyPublisher&) = delete;
  BatchedSpecReadyPublisher& operator=(const BatchedSpecReadyPublisher&) = delete;

  void set_ready(bool ready) noexcept {
    if (ready == published_) return;
    published_ = ready;
    if (ready) {
      detail::batched_spec_ready_runner_count().fetch_add(1u, std::memory_order_acq_rel);
    } else {
      detail::batched_spec_ready_runner_count().fetch_sub(1u, std::memory_order_acq_rel);
    }
  }
  bool is_published() const noexcept { return published_; }

 private:
  bool published_ = false;
};

}  // namespace arcjet
