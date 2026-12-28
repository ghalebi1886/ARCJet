#include "copy_block.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace arcjet::models::qwen4 {

namespace {

bool eq_icase_ascii(const char* a, const char* lower_b) noexcept {
  for (; *a != '\0' && *lower_b != '\0'; ++a, ++lower_b) {
    if (std::tolower(static_cast<unsigned char>(*a)) != static_cast<unsigned char>(*lower_b)) {
      return false;
    }
  }
  return *a == '\0' && *lower_b == '\0';
}

// Strict decimal parse of a whole string (no sign, no spaces, no trailing text). false = invalid.
bool parse_u32_strict(const char* s, uint32_t* out) noexcept {
  if (!s || *s == '\0') return false;
  uint64_t v = 0;
  for (const char* p = s; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') return false;
    v = v * 10u + static_cast<uint64_t>(*p - '0');
    if (v > 1000000u) return false;
  }
  *out = static_cast<uint32_t>(v);
  return true;
}

bool parse_flag01(const char* s, bool* out) noexcept {
  if (!s) return false;
  if (std::strcmp(s, "0") == 0) {
    *out = false;
    return true;
  }
  if (std::strcmp(s, "1") == 0) {
    *out = true;
    return true;
  }
  return false;
}

// Strict non-negative decimal: digits+ optionally '.' digits+ (at most 6 fractional digits), no
// sign, no exponent, no spaces, no trailing text. false = invalid.
bool parse_decimal_strict(const char* s, double* out) noexcept {
  if (!s || *s == '\0') return false;
  uint64_t int_part = 0;
  uint64_t frac_part = 0;
  uint64_t frac_scale = 1;
  bool have_int = false;
  bool saw_dot = false;
  bool have_frac_digit = false;
  for (const char* p = s; *p != '\0'; ++p) {
    const char c = *p;
    if (c == '.') {
      if (saw_dot) return false;
      saw_dot = true;
      continue;
    }
    if (c < '0' || c > '9') return false;
    if (!saw_dot) {
      if (int_part > 100000000ULL) return false;
      int_part = int_part * 10u + static_cast<uint64_t>(c - '0');
      have_int = true;
    } else {
      if (frac_scale >= 1000000ULL) return false;  // > 6 fractional digits
      frac_part = frac_part * 10u + static_cast<uint64_t>(c - '0');
      frac_scale *= 10u;
      have_frac_digit = true;
    }
  }
  if (!have_int) return false;
  if (saw_dot && !have_frac_digit) return false;
  *out = static_cast<double>(int_part) + static_cast<double>(frac_part) / static_cast<double>(frac_scale);
  return true;
}

}  // namespace

bool parse_sampled_copy_block_env(const char* env_value, bool default_val) noexcept {
  if (env_value == nullptr || env_value[0] == '\0') return default_val;
  if (eq_icase_ascii(env_value, "1") || eq_icase_ascii(env_value, "true") ||
      eq_icase_ascii(env_value, "on")) {
    return true;
  }
  if (eq_icase_ascii(env_value, "0") || eq_icase_ascii(env_value, "false") ||
      eq_icase_ascii(env_value, "off")) {
    return false;
  }
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet-copy-block] warning: unrecognized ARCJET_SAMPLED_COPY_BLOCK='%s' "
                 "(expected 1/true/on or 0/false/off); defaulting to %d\n",
                 env_value, default_val ? 1 : 0);
  }
  return default_val;
}

uint32_t copy_ladder_index(uint32_t len) noexcept {
  for (uint32_t i = 0u; i < kCopyLadderRungs; ++i) {
    if (kCopyLadderLen[i] == len) return i;
  }
  return kCopyLadderRungs;
}

uint32_t copy_min_extension(uint32_t len) noexcept { return (3u * len + 3u) / 4u; }

uint32_t copy_pick_rung(uint32_t extension, uint32_t avail, uint32_t cap_len) noexcept {
  for (uint32_t i = kCopyLadderRungs; i-- > 0u;) {
    const uint32_t len = kCopyLadderLen[i];
    if (len <= cap_len && len <= avail && extension >= copy_min_extension(len)) return len;
  }
  return 0u;
}

Result<CopyBlockConfig> parse_copy_block_config(const char* enable,
                                                const char* max_len,
                                                const char* gate,
                                                const char* probation_len,
                                                const char* gate_margin) {
  CopyBlockConfig cfg{};
  if (enable != nullptr) {
    if (!parse_flag01(enable, &cfg.enabled)) {
      return Result<CopyBlockConfig>::Err(
          ErrorCode::INVALID_ARGUMENT,
          std::string("ARCJET_COPY_BLOCK must be 0 or 1, got '") + enable + "'");
    }
  }
  if (max_len != nullptr) {
    uint32_t v = 0;
    if (!parse_u32_strict(max_len, &v) || copy_ladder_index(v) == kCopyLadderRungs) {
      return Result<CopyBlockConfig>::Err(
          ErrorCode::INVALID_ARGUMENT,
          std::string("ARCJET_COPY_BLOCK_MAX_LEN must be one of 4, 5, 6, 7, 8, 12, 16, 24, 32, "
                      "got '") +
              max_len + "'");
    }
    cfg.max_len = v;
  }
  if (gate != nullptr) {
    if (!parse_flag01(gate, &cfg.gate_enabled)) {
      return Result<CopyBlockConfig>::Err(
          ErrorCode::INVALID_ARGUMENT,
          std::string("ARCJET_COPY_BLOCK_GATE must be 0 or 1, got '") + gate + "'");
    }
  }
  if (probation_len != nullptr) {
    uint32_t v = 0;
    if (!parse_u32_strict(probation_len, &v) || copy_ladder_index(v) == kCopyLadderRungs) {
      return Result<CopyBlockConfig>::Err(
          ErrorCode::INVALID_ARGUMENT,
          std::string("ARCJET_COPY_BLOCK_PROBATION_LEN must be one of 4, 5, 6, 7, 8, 12, 16, 24, "
                      "32, got '") +
              probation_len + "'");
    }
    if (v > cfg.max_len) {
      // probation is the initial cap; it cannot exceed the request cap. Hard error, not silent clamp.
      return Result<CopyBlockConfig>::Err(
          ErrorCode::INVALID_ARGUMENT,
          std::string("ARCJET_COPY_BLOCK_PROBATION_LEN (") + probation_len +
              ") must be <= ARCJET_COPY_BLOCK_MAX_LEN (" + std::to_string(cfg.max_len) + ")");
    }
    cfg.probation_len = v;
  } else if (cfg.probation_len > cfg.max_len) {
    // Even with the default probation (8) a smaller MAX_LEN (e.g. 4..7) must round probation down to
    // the largest rung <= max_len; probation_rung_len() already does this, so clamp the field too.
    cfg.probation_len = cfg.max_len;
  }
  if (gate_margin != nullptr) {
    double v = 0.0;
    if (!parse_decimal_strict(gate_margin, &v) || v > 10.0) {
      return Result<CopyBlockConfig>::Err(
          ErrorCode::INVALID_ARGUMENT,
          std::string("ARCJET_COPY_BLOCK_GATE_MARGIN must be a decimal in [0, 10], got '") +
              gate_margin + "'");
    }
    cfg.gate_margin = v;
  }
  return Result<CopyBlockConfig>::Ok(cfg);
}

double CopyBlockCostModel::unique_experts(uint32_t rows) noexcept {
  // 8 of 256 experts per token, independent uniform routing.
  return 256.0 * (1.0 - std::pow(1.0 - 1.0 / 256.0, 8.0 * static_cast<double>(rows)));
}

double CopyBlockCostModel::predict_verify_ms(uint32_t rows) const noexcept {
  const double r = static_cast<double>(rows);
  const double passes = dense_single_pass ? 1.0 : std::ceil(r / 5.0);
  const double dense_mem = dense_mem_ms * passes;
  const double dense_comp = r * dense_gflop_per_row / dense_tflops;  // GFLOP / TFLOPS = ms
  const double dense = std::max(dense_mem, dense_comp);
  const double moe = expert_ms * unique_experts(rows) * expert_reuse;
  return fixed_ms + per_row_ms * r + dense + moe;
}

double CopyBlockCostModel::predict_rollback_ms(uint32_t commit_n) const noexcept {
  return rollback_fixed_ms + rollback_per_row_ms * static_cast<double>(commit_n);
}

uint32_t CopyBlockPolicy::probation_rung_len() const noexcept {
  // Largest rung <= probation_len and <= max_len; the smallest rung (4) at worst.
  // Default probation_len=8 still starts the cap at rung 8; weaker extensions can still pick a
  // shorter rung 4..6 inside that cap.
  uint32_t best = kCopyLadderLen[0];
  const uint32_t lim = std::min(cfg_.probation_len, cfg_.max_len);
  for (uint32_t i = 0u; i < kCopyLadderRungs; ++i) {
    if (kCopyLadderLen[i] <= lim) best = kCopyLadderLen[i];
  }
  return best;
}

void CopyBlockPolicy::reset_request() noexcept {
  cap_len_ = probation_rung_len();
  cooldown_ = 0u;
  consecutive_failures_ = 0u;
  narrow_ms_per_tok_ = 0.0;
  narrow_samples_ = 0u;
  ema_accepts_ = 0.0;
  ema_trials_ = 0.0;
  for (uint32_t i = 0u; i < kCopyLadderRungs; ++i) {
    rung_ms_[i] = 0.0;
    rung_samples_[i] = 0u;
    rung_steps_[i] = 0u;
  }
  calib_ = 1.0;
  calib_valid_ = false;
  wide_steps_ = 0u;
  wide_failures_ = 0u;
  phase_ = CopyPhase::kProse;
  phase_tail_len_ = 0u;
}

double CopyBlockPolicy::expected_emitted(uint32_t len) const noexcept {
  const double q = std::clamp(per_token_accept(), 0.0, 0.999);
  // 1 committed row (the correction or bonus) + sum_{i=1..len} q^i accepted drafts.
  return 1.0 + q * (1.0 - std::pow(q, static_cast<double>(len))) / (1.0 - q);
}

double CopyBlockPolicy::rung_cost_ms(uint32_t len) const noexcept {
  const uint32_t idx = copy_ladder_index(len);
  if (idx < kCopyLadderRungs && rung_samples_[idx] > 0u) return rung_ms_[idx];
  const double q = std::clamp(per_token_accept(), 0.0, 0.999);
  const double p_reject = 1.0 - std::pow(q, static_cast<double>(len));
  const double e = expected_emitted(len);
  const double rollback = prior_.predict_rollback_ms(static_cast<uint32_t>(std::lround(e)));
  const double predicted = prior_.predict_verify_ms(copy_rows_for_len(len)) + p_reject * rollback;
  return predicted * (calib_valid_ ? calib_ : 1.0);
}

CopyBlockPolicy::Decision CopyBlockPolicy::decide(uint32_t extension, uint32_t avail) const noexcept {
  Decision d{};
  if (!cfg_.enabled) {
    d.why = "disabled";
    return d;
  }
  if (cooldown_ > 0u) {
    d.why = "cooldown";
    return d;
  }
  const uint32_t cap = std::min(cap_len_, phase_draft_cap(phase_));
  const uint32_t len = copy_pick_rung(extension, avail, cap);
  if (len == 0u) {
    d.why = "no-rung";
    return d;
  }
  if (!cfg_.gate_enabled) {
    d.len = len;
    d.rows = copy_rows_for_len(len);
    d.why = "wide";
    return d;
  }
  if (narrow_samples_ < 2u || narrow_ms_per_tok_ <= 0.0) {
    // No baseline to compare against yet: the probation trial is allowed.
    d.len = len;
    d.rows = copy_rows_for_len(len);
    d.why = "trial";
    return d;
  }
  // Pick the eligible rung with the best expected tokens per ms, then require it to beat the
  // narrow baseline by the margin. Rungs whose score is within 1% of the best are near-ties
  // (cost-model noise, rollback-rounding): prefer the longer rung because it amortizes fixed cost
  // and finishes the copy in fewer steps.
  double scores[kCopyLadderRungs] = {};
  double max_score = -1.0;
  for (uint32_t i = 0u; i < kCopyLadderRungs; ++i) {
    const uint32_t cand = kCopyLadderLen[i];
    if (cand > len) break;
    const double cost = rung_cost_ms(cand);
    if (cost <= 0.0) continue;
    scores[i] = expected_emitted(cand) / cost;
    if (scores[i] > max_score) max_score = scores[i];
  }
  uint32_t best_len = 0u;
  double best_score = -1.0;
  if (max_score > 0.0) {
    const double tie_floor = max_score * 0.99;
    for (uint32_t i = 0u; i < kCopyLadderRungs; ++i) {
      const uint32_t cand = kCopyLadderLen[i];
      if (cand > len) break;
      if (scores[i] >= tie_floor) {
        best_len = cand;
        best_score = scores[i];
      }
    }
  }
  const double threshold = (1.0 + cfg_.gate_margin) / narrow_ms_per_tok_;
  if (best_len == 0u || best_score < threshold) {
    d.why = "gate";
    return d;
  }
  d.len = best_len;
  d.rows = copy_rows_for_len(best_len);
  d.why = "wide";
  return d;
}

void CopyBlockPolicy::observe_wide(uint32_t len,
                                   uint32_t accepted,
                                   uint32_t emitted,
                                   double step_ms) noexcept {
  (void)emitted;
  if (accepted > len) accepted = len;
  ++wide_steps_;

  // Pooled per-token acceptance (K-invariant): `accepted` successes in `accepted + 1` Bernoulli
  // trials when the block was cut short by a rejection, `len` trials when fully accepted.
  const double trials = static_cast<double>(accepted < len ? accepted + 1u : accepted);
  ema_accepts_ = kAcceptDecay * ema_accepts_ + static_cast<double>(accepted);
  ema_trials_ = kAcceptDecay * ema_trials_ + trials;

  const uint32_t idx = copy_ladder_index(len);
  if (idx < kCopyLadderRungs && step_ms > 0.0) {
    const bool first = rung_samples_[idx] == 0u;
    rung_ms_[idx] = ema(rung_ms_[idx], step_ms, 0.35, first);
    ++rung_samples_[idx];
    ++rung_steps_[idx];
    // Calibrate unmeasured rungs on the measured/predicted ratio. The recalibrated prior is within
    // ~5% of NAS measurements, so a 2x clamp rejects wild outliers (load spike / one-time graph
    // record) while a 0.25 EMA keeps single-sample noise from flipping the next gate decision.
    const double predicted =
        prior_.predict_verify_ms(copy_rows_for_len(len)) +
        prior_.predict_rollback_ms(accepted + 1u) * (accepted < len ? 1.0 : 0.0);
    if (predicted > 0.0) {
      const double ratio = std::clamp(step_ms / predicted, 0.5, 2.0);
      // Smooth from the prior belief (1.0): the first sample nudges by 25%, not all the way to the
      // ratio, so one slow/fast step cannot flip the next gate decision.
      calib_ = 0.75 * calib_ + 0.25 * ratio;
      calib_valid_ = true;
    }
  } else if (idx < kCopyLadderRungs) {
    ++rung_steps_[idx];
  }

  const uint32_t proven = (3u * len + 3u) / 4u;  // ceil(0.75 * len)
  if (accepted >= proven) {
    consecutive_failures_ = 0u;
    const uint32_t max_allowed = std::max(cfg_.max_len, phase_draft_cap(phase_));
    // Widen one rung above the block that just succeeded, or two rungs when the success is strong
    // (perfect block, or already at/above the probation length) so a high-accept loop climbs the
    // ladder in a couple of steps instead of re-proving every rung.
    const uint32_t jump = (accepted == len || len >= cfg_.probation_len) ? 2u : 1u;
    if (idx < kCopyLadderRungs) {
      for (uint32_t step = 1u; step <= jump; ++step) {
        const uint32_t ni = idx + step;
        if (ni >= kCopyLadderRungs) break;
        const uint32_t next = kCopyLadderLen[ni];
        if (next <= max_allowed) cap_len_ = std::max(cap_len_, next);
      }
    }
  } else if (accepted * 2u < len) {
    ++wide_failures_;
    ++consecutive_failures_;
    // A single rejection drops the cap one rung below the failed block (floor = probation), not
    // straight to probation; only a second consecutive failure resets the cap to probation.
    if (consecutive_failures_ <= 1u) {
      uint32_t below = kCopyLadderLen[0];
      for (uint32_t i = 0u; i < kCopyLadderRungs; ++i) {
        if (kCopyLadderLen[i] < len) below = kCopyLadderLen[i];
      }
      cap_len_ = std::max(probation_rung_len(), below);
    } else {
      cap_len_ = probation_rung_len();
    }
    const uint32_t shift = std::min(consecutive_failures_ - 1u, 3u);
    cooldown_ = std::min<uint32_t>(32u, cfg_.cooldown_base << shift);
  } else {
    consecutive_failures_ = 0u;
  }
}

void CopyBlockPolicy::observe_narrow(uint32_t emitted, double step_ms) noexcept {
  if (emitted > 0u && step_ms > 0.0) {
    const double per_tok = step_ms / static_cast<double>(emitted);
    narrow_ms_per_tok_ = ema(narrow_ms_per_tok_, per_tok, 0.2, narrow_samples_ == 0u);
    ++narrow_samples_;
  }
  if (cooldown_ > 0u) --cooldown_;
}

uint32_t CopyBlockPolicy::phase_draft_cap(CopyPhase p) const noexcept {
  switch (p) {
    case CopyPhase::kThink:
      // Default 6 maps to ladder rungs 4/5/6; copy_pick_rung rounds any non-rung cap down.
      return std::min<uint32_t>(cfg_.think_max_draft_len, kCopyMaxLen);
    case CopyPhase::kCodeOrTool: {
      const uint32_t target = std::max(cfg_.code_max_draft_len, cfg_.max_len);
      return std::clamp<uint32_t>(target, kCopyLadderLen[0], kCopyMaxLen);
    }
    case CopyPhase::kProse:
    default:
      return std::min(cap_len_, cfg_.max_len);
  }
}

void CopyBlockPolicy::observe_emitted_text(std::string_view chunk) noexcept {
  if (chunk.empty()) return;
  constexpr size_t kHoldUnmatchedBytes = 11u;  // max partial suffix of `</tool_call>` (12B) - 1
  size_t in_pos = 0u;
  while (in_pos < chunk.size()) {
    const size_t space = kPhaseTailCap - phase_tail_len_;
    const size_t take = std::min(chunk.size() - in_pos, space);
    std::memcpy(phase_tail_.data() + phase_tail_len_, chunk.data() + in_pos, take);
    phase_tail_len_ += take;
    in_pos += take;

    const std::string_view win(phase_tail_.data(), phase_tail_len_);
    size_t pos = 0u;
    while (pos < win.size()) {
      const size_t p_think_open = win.find("<think>", pos);
      const size_t p_think_close = win.find("</think>", pos);
      const size_t p_tool_open = win.find("<tool_call>", pos);
      const size_t p_tool_close = win.find("</tool_call>", pos);
      const size_t p_fence = win.find("```", pos);
      const size_t earliest =
          std::min({p_think_open, p_think_close, p_tool_open, p_tool_close, p_fence});
      if (earliest == std::string_view::npos) break;
      if (earliest == p_think_open) {
        phase_ = CopyPhase::kThink;
        pos = earliest + 7u;
      } else if (earliest == p_think_close) {
        phase_ = CopyPhase::kProse;
        pos = earliest + 8u;
      } else if (earliest == p_tool_open) {
        phase_ = CopyPhase::kCodeOrTool;
        pos = earliest + 11u;
      } else if (earliest == p_tool_close) {
        phase_ = CopyPhase::kProse;
        pos = earliest + 12u;
      } else {
        phase_ = (phase_ == CopyPhase::kCodeOrTool) ? CopyPhase::kProse : CopyPhase::kCodeOrTool;
        pos = earliest + 3u;
      }
    }

    // Drop every already-consumed marker so the next chunk never re-toggles on stale markers.
    const size_t unconsumed = phase_tail_len_ - pos;
    const size_t keep = std::min(unconsumed, kHoldUnmatchedBytes);
    if (keep > 0u) {
      std::memmove(phase_tail_.data(), phase_tail_.data() + (phase_tail_len_ - keep), keep);
    }
    phase_tail_len_ = keep;
  }
}

CopyBlockPolicy::StepPlan CopyBlockPolicy::plan_step(const uint32_t* lookup_drafts,
                                                     uint32_t avail_len,
                                                     uint32_t match_len) const noexcept {
  StepPlan sp{};
  sp.phase = phase_;
  if (!cfg_.enabled || lookup_drafts == nullptr || avail_len == 0u || match_len == 0u) {
    return sp;
  }
  const uint32_t cap = phase_draft_cap(phase_);
  sp.draft_len = std::min(avail_len, cap);
  return sp;
}

uint32_t verify_copy_block_greedy(const uint32_t* draft_tokens,
                                  uint32_t K,
                                  const uint32_t* target_argmax,
                                  uint32_t* emitted_out,
                                  uint32_t* emitted_count,
                                  TokenConstraint* constraint) noexcept {
  uint32_t accepted = 0u;
  uint32_t n = 0u;
  for (uint32_t i = 0u; i <= K; ++i) {
    const uint32_t t = target_argmax[i];
    emitted_out[n++] = t;
    if (constraint) constraint->accept(t);
    if (i == K || t != draft_tokens[i]) break;  // bonus slot, or the first mismatch (correction)
    if (constraint && constraint->active()) break;  // grammar opened: rows after `i` are unmasked
    ++accepted;
  }
  if (emitted_count) *emitted_count = n;
  return accepted;
}

uint32_t extract_verified_tail(const uint32_t* draft_tokens,
                               uint32_t K,
                               const uint32_t* target_argmax,
                               uint32_t accepted,
                               uint32_t* tail_out,
                               uint32_t tail_cap) noexcept {
  if (!draft_tokens || !target_argmax || !tail_out || tail_cap < 2u || accepted >= K) {
    return 0u;
  }
  const uint32_t j = accepted;
  uint32_t r = j + 1u;
  while (r < K && target_argmax[r] == draft_tokens[r]) {
    ++r;
  }
  if (r == j + 1u) {
    return 0u;  // No post-rejection draft row matched target verification
  }
  // `target_argmax[j]` is the emitted correction token (`cur_token` of the next step);
  // `target_argmax[j+1 .. r-1]` matched `draft_tokens[j+1 .. r-1]`, and `target_argmax[r]`
  // is the target prediction immediately following that verified run.
  const uint32_t total = std::min<uint32_t>((r - j) + 1u, tail_cap);
  for (uint32_t i = 0u; i < total; ++i) {
    tail_out[i] = target_argmax[j + i];
  }
  return (total >= 2u) ? total : 0u;
}

}  // namespace arcjet::models::qwen4
