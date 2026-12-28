#include "engine_scheduler.h"

#include "arcjet/depth_allocator.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

namespace arcjet::server {

// ---- Ticket 32d: BatchDecodePolicy ----

double BatchDecodePolicy::effective_solo_rate_() const noexcept {
  return (solo_ema_samples_ > 0u) ? solo_tok_per_ms_ : cfg_.solo_mtp_prior_tok_per_ms;
}

double BatchDecodePolicy::effective_solo_rate_for_m_(uint32_t idx) const noexcept {
  if (idx >= 5u) {
    return (contended_solo_ema_samples_ > 0u) ? contended_solo_tok_per_ms_
                                              : cfg_.solo_mtp_prior_tok_per_ms;
  }
  return effective_solo_rate_();
}

bool BatchDecodePolicy::allocator_spec_active_() const noexcept {
  if (!arcjet::batch_spec_allocator_enabled()) return false;
  const bool ready = has_batched_spec_ready_override_ ? batched_spec_ready_override_
                                                      : arcjet::any_batched_spec_runner_ready();
  return ready;
}

double BatchDecodePolicy::effective_nodraft_rate_(uint32_t idx) const noexcept {
  return (nodraft_ema_samples_[idx] > 0u) ? nodraft_tok_per_ms_[idx]
                                          : cfg_.nodraft_prior_tok_per_ms[idx];
}

double BatchDecodePolicy::effective_spec_rate_(uint32_t idx) const noexcept {
  if (spec_ema_samples_[idx] > 0u) return spec_tok_per_ms_[idx];
  if (allocator_spec_active_() && idx >= 2u && idx <= arcjet::kBatchSpecAllocatorMaxSchedulerB) {
    return cfg_.allocator_spec_prior_tok_per_ms[idx];
  }
  return cfg_.spec_prior_tok_per_ms[idx];
}

double BatchDecodePolicy::rate_of_mode_(uint32_t idx, MultiAgentMode m) const noexcept {
  switch (m) {
    case MultiAgentMode::BatchedNoDraft:
      return effective_nodraft_rate_(idx);
    case MultiAgentMode::BatchedSpec:
      return effective_spec_rate_(idx);
    case MultiAgentMode::SoloMtp:
    case MultiAgentMode::SoloCopy:
    default:
      return effective_solo_rate_for_m_(idx);
  }
}

void BatchDecodePolicy::maybe_promote_incumbent_(uint32_t idx, MultiAgentMode mode) noexcept {
  const MultiAgentMode canonical =
      (mode == MultiAgentMode::SoloCopy) ? MultiAgentMode::SoloMtp : mode;
  const double hyst = (cfg_.multiagent_hysteresis >= 1.0) ? cfg_.multiagent_hysteresis : 1.0;
  if (idx >= 5u) {
    // v1.9: At M >= 5, strongly favor BatchedNoDraft over SoloMtp; never let uncontended M=1 solo
    // or an unmeasured BatchedNoDraft bucket demote 5..12 concurrent agents to time-sliced solo.
    if (!incumbent_set_[idx]) {
      if (canonical == MultiAgentMode::BatchedSpec &&
          effective_spec_rate_(idx) > effective_nodraft_rate_(idx) * hyst) {
        incumbent_mode_[idx] = MultiAgentMode::BatchedSpec;
        incumbent_set_[idx] = true;
      } else if (canonical == MultiAgentMode::BatchedNoDraft) {
        incumbent_mode_[idx] = MultiAgentMode::BatchedNoDraft;
        incumbent_set_[idx] = true;
      } else if (canonical == MultiAgentMode::SoloMtp && contended_solo_ema_samples_ > 0u &&
                 nodraft_ema_samples_[idx] > 0u &&
                 contended_solo_tok_per_ms_ > effective_nodraft_rate_(idx) * hyst) {
        incumbent_mode_[idx] = MultiAgentMode::SoloMtp;
        incumbent_set_[idx] = true;
      }
      return;
    }
    if (incumbent_mode_[idx] == canonical) return;
    if (canonical == MultiAgentMode::SoloMtp &&
        (contended_solo_ema_samples_ == 0u || nodraft_ema_samples_[idx] == 0u)) {
      return;
    }
    if (rate_of_mode_(idx, canonical) > rate_of_mode_(idx, incumbent_mode_[idx]) * hyst) {
      incumbent_mode_[idx] = canonical;
    }
    return;
  }
  if (!incumbent_set_[idx]) {
    // Initialize incumbent from Stage A priors/EMAs if needed, then accept the observed mode if
    // it matches or beats the prior winner.
    const double r_solo = effective_solo_rate_();
    const double r_nodraft = effective_nodraft_rate_(idx);
    const double r_spec = effective_spec_rate_(idx);
    MultiAgentMode prior_best = MultiAgentMode::SoloMtp;
    double r_prior = r_solo;
    if (r_nodraft >= r_prior) {
      prior_best = MultiAgentMode::BatchedNoDraft;
      r_prior = r_nodraft;
    }
    if (r_spec > r_prior) {
      prior_best = MultiAgentMode::BatchedSpec;
    }
    incumbent_mode_[idx] = (canonical == prior_best || rate_of_mode_(idx, canonical) >= rate_of_mode_(idx, prior_best))
                               ? canonical
                               : prior_best;
    incumbent_set_[idx] = true;
    return;
  }
  if (incumbent_mode_[idx] == canonical) return;
  if (rate_of_mode_(idx, canonical) > rate_of_mode_(idx, incumbent_mode_[idx]) * hyst) {
    incumbent_mode_[idx] = canonical;
  }
}

BatchDecodePolicy::Mode BatchDecodePolicy::choose(uint32_t M,
                                                  double best_copy_hot_rate) const noexcept {
  if (!cfg_.enabled || M < 2u) return Mode::Solo;
  const uint32_t idx = std::min(M, kMaxM);
  const double hyst = (cfg_.hysteresis >= 1.0) ? cfg_.hysteresis : 1.0;
  const double batch_rate =
      (batch_ema_samples_[idx] > 0u) ? batch_tok_per_ms_[idx] : (static_cast<double>(idx) * cfg_.batch_prior_tok_per_ms);
  if (best_copy_hot_rate > 0.0 && consecutive_copy_ < cfg_.max_consecutive_copy &&
      best_copy_hot_rate > batch_rate * hyst) {
    return Mode::SoloCopy;
  }
  if (batch_ema_samples_[idx] == 0u || steps_since_probe_[idx] >= cfg_.probe_interval) {
    return Mode::Batched;
  }
  const double solo_rate = (solo_ema_samples_ > 0u) ? solo_tok_per_ms_ : cfg_.solo_prior_tok_per_ms;
  return (batch_tok_per_ms_[idx] >= solo_rate * hyst) ? Mode::Batched : Mode::Solo;
}

BatchDecodePolicy::MultiAgentMode BatchDecodePolicy::choose_multiagent(
    uint32_t M, double best_copy_hot_rate, bool has_strong_lookup) const noexcept {
  if (!cfg_.enabled || M < 2u) return MultiAgentMode::SoloMtp;
  const uint32_t idx = std::min(M, kMaxM);
  const double hyst = (cfg_.multiagent_hysteresis >= 1.0) ? cfg_.multiagent_hysteresis : 1.0;
  const double r_solo = effective_solo_rate_();
  const double r_nodraft = effective_nodraft_rate_(idx);
  const double r_spec = effective_spec_rate_(idx);
  const double best_batch_rate = std::max(r_nodraft, r_spec);
  const bool alloc_on =
      allocator_spec_active_() && (idx >= 2u && idx <= arcjet::kBatchSpecAllocatorMaxSchedulerB);
  const MultiAgentMode best_batch_mode =
      (idx >= 5u && !alloc_on)
          ? ((spec_ema_samples_[idx] > 0u && r_spec > r_nodraft) ? MultiAgentMode::BatchedSpec
                                                                 : MultiAgentMode::BatchedNoDraft)
          : ((r_spec > r_nodraft) ? MultiAgentMode::BatchedSpec : MultiAgentMode::BatchedNoDraft);

  if (best_copy_hot_rate > 0.0 && consecutive_copy_ < cfg_.max_consecutive_copy &&
      best_copy_hot_rate > best_batch_rate * hyst) {
    return MultiAgentMode::SoloCopy;
  }

  // Initial incumbent before any observation at this M:
  // For M >= 5, strongly favor BatchedNoDraft (or BatchedSpec for M = 5..8 when v3.5
  // DepthAllocator is active) so high prior solo bursts never force 5..12 agents into time-sliced
  // solo before batching has been empirically measured at M.
  MultiAgentMode cur = MultiAgentMode::SoloMtp;
  if (incumbent_set_[idx]) {
    cur = incumbent_mode_[idx];
  } else if (idx >= 5u) {
    cur = ((alloc_on || spec_ema_samples_[idx] > 0u) && r_spec > r_nodraft * hyst)
              ? MultiAgentMode::BatchedSpec
              : MultiAgentMode::BatchedNoDraft;
  } else if (best_batch_rate >= r_solo) {
    cur = best_batch_mode;
  }

  if (cur == MultiAgentMode::SoloMtp && steps_since_probe_[idx] >= cfg_.probe_interval) {
    return best_batch_mode;
  }
  if (cur == MultiAgentMode::BatchedNoDraft &&
      ((has_strong_lookup && spec_ema_samples_[idx] == 0u) ||
       steps_since_spec_probe_[idx] >= cfg_.probe_interval)) {
    return MultiAgentMode::BatchedSpec;
  }
  if (cur == MultiAgentMode::BatchedSpec &&
      steps_since_nodraft_probe_[idx] >= cfg_.probe_interval) {
    return MultiAgentMode::BatchedNoDraft;
  }

  const double r_cur = rate_of_mode_(idx, cur);
  MultiAgentMode best_other = cur;
  double r_best_other = r_cur;
  const MultiAgentMode cands[3] = {MultiAgentMode::SoloMtp, MultiAgentMode::BatchedNoDraft,
                                   MultiAgentMode::BatchedSpec};
  for (MultiAgentMode cand : cands) {
    if (cand == cur) continue;
    if (idx >= 5u && cand == MultiAgentMode::SoloMtp &&
        (contended_solo_ema_samples_ == 0u || nodraft_ema_samples_[idx] == 0u)) {
      continue;
    }
    if (idx >= 5u && !alloc_on && cand == MultiAgentMode::BatchedSpec &&
        spec_ema_samples_[idx] == 0u) {
      continue;
    }
    const double rc = rate_of_mode_(idx, cand);
    if (rc > r_cur * hyst && rc > r_best_other) {
      best_other = cand;
      r_best_other = rc;
    }
  }
  return best_other;
}

void BatchDecodePolicy::finalize_solo_window_() noexcept {
  if (solo_win_tokens_ == 0u || solo_win_ms_ <= 0.0) {
    solo_win_tokens_ = 0u;
    solo_win_ms_ = 0.0;
    solo_win_contended_M_ = 1u;
    return;
  }
  const double rate = static_cast<double>(solo_win_tokens_) / solo_win_ms_;
  solo_tok_per_ms_ = (solo_ema_samples_ == 0u)
                         ? rate
                         : (1.0 - cfg_.ema_alpha) * solo_tok_per_ms_ + cfg_.ema_alpha * rate;
  ++solo_ema_samples_;
  if (solo_win_contended_M_ >= 2u) {
    contended_solo_tok_per_ms_ =
        (contended_solo_ema_samples_ == 0u)
            ? rate
            : (1.0 - cfg_.ema_alpha) * contended_solo_tok_per_ms_ + cfg_.ema_alpha * rate;
    ++contended_solo_ema_samples_;
  }
  solo_win_tokens_ = 0u;
  solo_win_ms_ = 0.0;
  solo_win_contended_M_ = 1u;
}

void BatchDecodePolicy::flush_solo_window() noexcept { finalize_solo_window_(); }

void BatchDecodePolicy::observe_solo(uint32_t emitted_tokens,
                                     double wall_ms,
                                     uint32_t contended_M,
                                     bool burst_complete) noexcept {
  ++solo_steps_;
  last_active_mode_ = MultiAgentMode::SoloMtp;
  // Ticket 02 (v1.6): a solo MTP burst is one GPU verify step (~70-220 ms, emits its first token)
  // followed by cheap (< 2 ms) host drains of the remaining verified tokens. Flushing inside the
  // GPU step (the old 120 ms threshold) measured only 1 token / step and ignored the drains;
  // instead, a new GPU step closes the previous complete burst window, cheap drains accumulate
  // into the open window, and `burst_complete` finalizes immediately (batched fallback path).
  // Orphan cheap drains with no open GPU window are ignored (no double counting).
  if (emitted_tokens > 0u && wall_ms >= 2.0) {
    finalize_solo_window_();  // previous burst, including all its drains, is complete
    solo_win_tokens_ = emitted_tokens;
    solo_win_ms_ = wall_ms;
    solo_win_contended_M_ = contended_M;
    if (burst_complete) finalize_solo_window_();
  } else if (emitted_tokens > 0u && wall_ms >= 0.0 && solo_win_ms_ >= 2.0) {
    solo_win_tokens_ += emitted_tokens;
    solo_win_ms_ += wall_ms;
    solo_win_contended_M_ = std::max(solo_win_contended_M_, contended_M);
    if (burst_complete) finalize_solo_window_();
  }
  if (contended_M >= 2u) {
    const uint32_t idx = std::min(contended_M, kMaxM);
    ++steps_since_probe_[idx];
    maybe_promote_incumbent_(idx, MultiAgentMode::SoloMtp);
  }
}

void BatchDecodePolicy::observe_solo_copy(uint32_t emitted_tokens, double wall_ms) noexcept {
  ++solo_copy_steps_;
  ++consecutive_copy_;
  last_active_mode_ = MultiAgentMode::SoloCopy;
  solo_win_tokens_ = 0u;
  solo_win_ms_ = 0.0;
  solo_win_contended_M_ = 1u;
  (void)emitted_tokens;
  (void)wall_ms;
}

void BatchDecodePolicy::observe_batch(uint32_t M,
                                      double wall_ms,
                                      uint32_t total_emitted_tokens) noexcept {
  if (M < 2u) return;
  const uint32_t emitted = (total_emitted_tokens > 0u) ? total_emitted_tokens : M;
  const MultiAgentMode inferred =
      (emitted > M) ? MultiAgentMode::BatchedSpec : MultiAgentMode::BatchedNoDraft;
  observe_batch_mode(inferred, M, wall_ms, emitted, /*verify_replayed=*/false,
                     /*verify_rebuilt=*/false);
}

void BatchDecodePolicy::observe_batch_mode(MultiAgentMode mode,
                                           uint32_t M,
                                           double wall_ms,
                                           uint32_t total_emitted_tokens,
                                           bool verify_replayed,
                                           bool verify_rebuilt) noexcept {
  if (M < 2u) return;
  const uint32_t idx = std::min(M, kMaxM);
  const uint32_t emitted = (total_emitted_tokens > 0u) ? total_emitted_tokens : M;
  const bool is_spec = (mode == MultiAgentMode::BatchedSpec);
  const MultiAgentMode canonical =
      is_spec ? MultiAgentMode::BatchedSpec : MultiAgentMode::BatchedNoDraft;

  ++batched_steps_;
  batched_rows_ += M;
  batched_tokens_ += emitted;
  if (is_spec) {
    ++batched_spec_steps_;
    batched_spec_tokens_ += emitted;
    steps_since_spec_probe_[idx] = 0u;
    ++steps_since_nodraft_probe_[idx];
  } else {
    ++batched_nodraft_steps_;
    batched_nodraft_tokens_ += emitted;
    steps_since_nodraft_probe_[idx] = 0u;
    ++steps_since_spec_probe_[idx];
  }
  if (verify_rebuilt) {
    ++verify_rebuilds_;
  } else if (verify_replayed) {
    ++verify_replays_;
  }

  last_active_mode_ = canonical;
  consecutive_copy_ = 0u;
  steps_since_probe_[idx] = 0u;
  solo_win_tokens_ = 0u;
  solo_win_ms_ = 0.0;
  solo_win_contended_M_ = 1u;

  if (wall_ms > 0.0) {
    const double rate = static_cast<double>(emitted) / wall_ms;
    batch_tok_per_ms_[idx] =
        (batch_ema_samples_[idx] == 0u)
            ? rate
            : (1.0 - cfg_.ema_alpha) * batch_tok_per_ms_[idx] + cfg_.ema_alpha * rate;
    ++batch_ema_samples_[idx];

    auto& mode_rate = is_spec ? spec_tok_per_ms_[idx] : nodraft_tok_per_ms_[idx];
    auto& mode_samples = is_spec ? spec_ema_samples_[idx] : nodraft_ema_samples_[idx];
    mode_rate = (mode_samples == 0u) ? rate : (1.0 - cfg_.ema_alpha) * mode_rate + cfg_.ema_alpha * rate;
    ++mode_samples;
  }
  maybe_promote_incumbent_(idx, canonical);
}

void BatchDecodePolicy::reset_solo_ema() noexcept {
  solo_tok_per_ms_ = 0.0;
  solo_ema_samples_ = 0;
  contended_solo_tok_per_ms_ = 0.0;
  contended_solo_ema_samples_ = 0;
  solo_win_tokens_ = 0;
  solo_win_ms_ = 0.0;
  solo_win_contended_M_ = 1u;
  consecutive_copy_ = 0;
  for (uint32_t m = 2u; m <= kMaxM; ++m) {
    steps_since_probe_[m] = 0u;
    if (incumbent_mode_[m] == MultiAgentMode::SoloMtp) {
      incumbent_set_[m] = false;
    }
  }
}

void BatchDecodePolicy::reset_ema() noexcept {
  reset_solo_ema();
  batch_tok_per_ms_.fill(0.0);
  batch_ema_samples_.fill(0);
  nodraft_tok_per_ms_.fill(0.0);
  nodraft_ema_samples_.fill(0);
  spec_tok_per_ms_.fill(0.0);
  spec_ema_samples_.fill(0);
  steps_since_probe_.fill(0);
  steps_since_spec_probe_.fill(0);
  steps_since_nodraft_probe_.fill(0);
  incumbent_mode_.fill(MultiAgentMode::SoloMtp);
  incumbent_set_.fill(false);
  last_active_mode_ = MultiAgentMode::SoloMtp;
}

BatchDecodePolicy::Stats BatchDecodePolicy::stats() const noexcept {
  Stats s{};
  s.batched_steps = batched_steps_;
  s.batched_tokens = batched_tokens_;
  s.solo_steps = solo_steps_;
  s.solo_copy_steps = solo_copy_steps_;
  s.avg_batch_size =
      (batched_steps_ > 0u) ? static_cast<double>(batched_rows_) / static_cast<double>(batched_steps_) : 0.0;
  s.solo_tok_s = solo_tok_per_ms_ * 1000.0;
  s.active_mode = last_active_mode_;
  s.batched_nodraft_steps = batched_nodraft_steps_;
  s.batched_spec_steps = batched_spec_steps_;
  s.batched_nodraft_tokens = batched_nodraft_tokens_;
  s.batched_spec_tokens = batched_spec_tokens_;
  s.verify_replays = verify_replays_;
  s.verify_rebuilds = verify_rebuilds_;
  for (uint32_t m = 2u; m <= kMaxM; ++m) {
    s.batch_tok_s[m] = batch_tok_per_ms_[m] * 1000.0;
    s.nodraft_tok_s[m] = nodraft_tok_per_ms_[m] * 1000.0;
    s.spec_tok_s[m] = spec_tok_per_ms_[m] * 1000.0;
    s.mode_by_m[m] = choose_multiagent(m);
  }
  return s;
}

namespace {
constexpr uint64_t kExclusiveHolder = std::numeric_limits<uint64_t>::max();

double ms_between(EngineScheduler::Clock::time_point a, EngineScheduler::Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

std::string trim_env_ws(std::string_view sv) {
  size_t b = 0;
  while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
  size_t e = sv.size();
  while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1u]))) --e;
  return std::string(sv.substr(b, e - b));
}

void apply_bool_env_override(const char* name, bool* out) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return;
  std::string s = trim_env_ws(raw);
  if (s.empty()) return;
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (s == "1" || s == "true" || s == "yes" || s == "on") {
    *out = true;
    return;
  }
  if (s == "0" || s == "false" || s == "no" || s == "off") {
    *out = false;
    return;
  }
  std::fprintf(stderr, "[arcjet-sched] WARNING: invalid %s='%s' (expected 0/1/true/false); using %d\n",
               name, raw, *out ? 1 : 0);
}

void apply_u32_env_override(const char* name, uint32_t lo, uint32_t hi, uint32_t* out) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return;
  const std::string trimmed = trim_env_ws(raw);
  if (trimmed.empty()) return;
  uint64_t parsed = 0;
  const char* begin = trimmed.data();
  const char* end = begin + trimmed.size();
  auto [ptr, ec] = std::from_chars(begin, end, parsed);
  if (ec == std::errc::result_out_of_range && ptr == end && trimmed.front() != '-') {
    std::fprintf(stderr, "[arcjet-sched] WARNING: %s='%s' exceeds ceiling %u; clamping to %u\n",
                 name, raw, hi, hi);
    *out = hi;
    return;
  }
  if (ec != std::errc() || ptr != end) {
    std::fprintf(stderr,
                 "[arcjet-sched] WARNING: invalid %s='%s' (expected integer in %u..%u); using %u\n",
                 name, raw, lo, hi, *out);
    return;
  }
  if (parsed < lo || parsed > hi) {
    const uint32_t clamped = static_cast<uint32_t>(
        std::clamp<uint64_t>(parsed, static_cast<uint64_t>(lo), static_cast<uint64_t>(hi)));
    std::fprintf(stderr, "[arcjet-sched] WARNING: %s='%s' outside %u..%u; clamping to %u\n",
                 name, raw, lo, hi, clamped);
    *out = clamped;
    return;
  }
  *out = static_cast<uint32_t>(parsed);
}
}  // namespace

EngineScheduler::EngineScheduler(Config cfg) : cfg_(cfg) {
  cfg_.aging_skips = std::max<uint32_t>(1u, cfg_.aging_skips);
  cfg_.vision_aging_skips = std::max<uint32_t>(1u, cfg_.vision_aging_skips);
  apply_bool_env_override("ARCJET_SCHED_CHUNK_STICKY", &cfg_.chunk_sticky);
  apply_bool_env_override("ARCJET_SCHED_TTFT_BOOST", &cfg_.ttft_first_token_boost);
  apply_u32_env_override("ARCJET_SCHED_AGING_SKIPS", 1u, 1000000u, &cfg_.aging_skips);
  policy_.set_enabled(cfg_.batch_enabled);
}

void EngineScheduler::set_max_active(uint32_t n) {
  std::lock_guard<std::mutex> lk(mu_);
  cfg_.max_active = std::max<uint32_t>(1u, n);
  cv_.notify_all();
}

void EngineScheduler::set_max_batch(uint32_t m) {
  std::lock_guard<std::mutex> lk(mu_);
  cfg_.max_batch = std::max<uint32_t>(1u, std::min(m, BatchDecodePolicy::kMaxM));
  cv_.notify_all();
}

void EngineScheduler::set_batch_enabled(bool enabled) {
  std::lock_guard<std::mutex> lk(mu_);
  cfg_.batch_enabled = enabled;
  policy_.set_enabled(enabled);
  cv_.notify_all();
}

void EngineScheduler::set_batched_spec_ready(bool ready) {
  std::lock_guard<std::mutex> lk(mu_);
  policy_.set_batched_spec_ready(ready);
  cv_.notify_all();
}

void EngineScheduler::reset_policy() {
  std::lock_guard<std::mutex> lk(mu_);
  policy_.reset_ema();
  cv_.notify_all();
}

void EngineScheduler::reset_policy_preserving_batch() {
  std::lock_guard<std::mutex> lk(mu_);
  policy_.reset_solo_ema();
  cv_.notify_all();
}

uint32_t EngineScheduler::active_count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return static_cast<uint32_t>(seqs_.size());
}

uint32_t EngineScheduler::recommended_prefill_chunk(uint32_t default_chunk) const noexcept {
  if (default_chunk == 0u) return 0u;
  std::lock_guard<std::mutex> lk(mu_);
  if (cfg_.contended_prefill_chunk_tokens == 0u || seqs_.size() <= 1u) {
    return default_chunk;
  }
  const auto holder = seqs_.find(holder_);
  const uint32_t decoders = (holder != seqs_.end() && holder->second.pictures) ? 1u : 2u;
  if (count_other_decoders_locked(holder_) >= decoders) {
    return std::min(default_chunk, cfg_.contended_prefill_chunk_tokens);
  }
  return default_chunk;
}

void EngineScheduler::mark_picture_prompt(uint64_t id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (const auto it = seqs_.find(id); it != seqs_.end()) it->second.pictures = true;
}

bool EngineScheduler::short_prefill_boost(uint32_t remaining) const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  if (!is_short_remaining(remaining)) return false;
  return !short_prefill_capped_locked(count_decoders_locked() > 0u);
}

// ---- Exclusive access ----

void EngineScheduler::lock() {
  gate_.lock();
  drain_locked();
}

void EngineScheduler::unlock() {
  end_drain();
  gate_.unlock();
}

bool EngineScheduler::try_lock() {
  if (!gate_.try_lock()) return false;
  std::unique_lock<std::mutex> lk(mu_);
  if (!seqs_.empty() || holder_ != 0u || exclusive_ || gate_waiters_ > 0u) {
    lk.unlock();
    gate_.unlock();
    return false;
  }
  exclusive_ = true;
  holder_ = kExclusiveHolder;
  ++st_.exclusive;
  return true;
}

void EngineScheduler::drain_locked() {
  std::unique_lock<std::mutex> lk(mu_);
  cv_.wait(lk, [&] { return seqs_.empty() && holder_ == 0u; });
  exclusive_ = true;
  holder_ = kExclusiveHolder;
  ++st_.exclusive;
}

void EngineScheduler::end_drain() {
  std::lock_guard<std::mutex> lk(mu_);
  exclusive_ = false;
  if (holder_ == kExclusiveHolder) {
    holder_ = 0u;
    turn_did_decode_ = false;
    turn_ttft_boost_ = false;
  }
  wake_locked();
}

// ---- Requests ----

bool EngineScheduler::wait_for_capacity(const Tick& tick, std::chrono::milliseconds every) {
  std::unique_lock<std::mutex> lk(mu_);
  ++gate_waiters_;
  auto next_tick = Clock::now() + every;
  while (seqs_.size() >= cfg_.max_active) {
    cv_.wait_until(lk, next_tick);
    if (seqs_.size() < cfg_.max_active) break;
    if (Clock::now() >= next_tick) {
      lk.unlock();
      bool keep = true;
      try {
        keep = !tick || tick();
      } catch (...) {
        lk.lock();
        --gate_waiters_;
        throw;
      }
      lk.lock();
      next_tick = Clock::now() + every;
      if (!keep) {
        --gate_waiters_;
        return false;
      }
    }
  }
  --gate_waiters_;
  return true;
}

uint64_t EngineScheduler::enter() {
  uint64_t id = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    id = next_id_++;
    Seq s;
    s.arrival = id;
    seqs_.emplace(id, s);
    if (seqs_.size() <= 1u) {
      prefill_ms_ = 0.0;
      decode_ms_ = 0.0;
      consecutive_short_prefills_ = 0u;
      consecutive_ttft_boosts_ = 0u;
    }
  }
  gate_.unlock();
  return id;
}

void EngineScheduler::leave(uint64_t id) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto now = Clock::now();
  if (holder_ == id) {
    account_locked(now);
    turn_did_decode_ = false;
    turn_ttft_boost_ = false;
    holder_ = 0u;
    last_batch_members_.clear();
  }
  seqs_.erase(id);
  ++leaves_;
  if (seqs_.empty()) policy_.flush_solo_window();  // count the last request's final burst
  if (seqs_.size() <= 1u) {
    // No contention any more: the share accounting starts fresh with the next overlap.
    prefill_ms_ = 0.0;
    decode_ms_ = 0.0;
    consecutive_short_prefills_ = 0u;
    consecutive_ttft_boosts_ = 0u;
  } else if (count_decoders_locked() == 0u) {
    consecutive_short_prefills_ = 0u;
    consecutive_ttft_boosts_ = 0u;
  }
  update_fairness_locked(now);
  wake_locked();
}

bool EngineScheduler::acquire(uint64_t id, Work w, uint32_t remaining, const Tick& tick,
                              std::chrono::milliseconds every) {
  std::unique_lock<std::mutex> lk(mu_);
  auto it = seqs_.find(id);
  if (it == seqs_.end()) return false;
  if (holder_ == id) {  // already holding (e.g. continuing after a step): just update what it does
    lk.unlock();
    note(id, w, remaining);
    return true;
  }
  on_work_transition_locked(it->second, w, remaining, /*from_note=*/false);
  if (w == Work::Decode && !it->second.decode_started) {
    start_decode_locked(id, Clock::now());
  }
  it->second.waiting = true;
  it->second.wait_since = next_wait_++;
  if (w != Work::Decode) {
    it->second.batch_ready = false;
    cv_.notify_all();
  }
  auto next_tick = Clock::now() + every;
  for (;;) {
    const auto now = Clock::now();
    if (holder_ == 0u && !exclusive_) {
      const uint64_t p = pick_locked(/*with_holder=*/false, now);
      if (p == id) {
        it = seqs_.find(id);
        it->second.waiting = false;
        grant_locked(id, now);
        return true;
      }
      cv_.notify_all();  // the chosen one may be asleep
    }
    cv_.wait_until(lk, next_tick);
    if (Clock::now() >= next_tick) {
      lk.unlock();
      const bool keep = !tick || tick();
      lk.lock();
      next_tick = Clock::now() + every;
      if (!keep) {
        it = seqs_.find(id);
        if (it != seqs_.end()) it->second.waiting = false;
        wake_locked();
        return false;
      }
    }
    it = seqs_.find(id);
    if (it == seqs_.end()) return false;
  }
}

void EngineScheduler::note(uint64_t id, Work w, uint32_t remaining) {
  std::lock_guard<std::mutex> lk(mu_);
  if (holder_ != id) return;
  const auto now = Clock::now();
  account_locked(now);
  auto it = seqs_.find(id);
  if (it == seqs_.end()) return;
  const bool to_decode = (w == Work::Decode && turn_work_ != Work::Decode);
  on_work_transition_locked(it->second, w, remaining, /*from_note=*/true);
  if (w != Work::Prefill) {
    it->second.counted_short_prefill = false;
  }
  if (w == Work::Decode && !it->second.decode_started) {
    start_decode_locked(id, now);
  }
  turn_work_ = w;
  turn_short_ = (w == Work::Admit || w == Work::Finish || is_short(it->second));
  if (to_decode || w != Work::Decode) {
    turn_did_decode_ = false;
    turn_ttft_boost_ = (w == Work::Decode && it->second.ttft_pending);
  }
  if (to_decode) slice_start_ = now;
  if (w == Work::Prefill) {
    maybe_count_short_prefill_locked(it->second);
  }
}

bool EngineScheduler::should_yield(uint64_t id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (holder_ != id) return false;
  auto self_it = seqs_.find(id);
  bool anyone = false;
  for (const auto& kv : seqs_) {
    if (kv.second.waiting) {
      anyone = true;
      break;
    }
  }
  if (!anyone) {
    if (turn_work_ == Work::Prefill && self_it != seqs_.end()) {
      ++self_it->second.slices_in_chunk;
    }
    return false;
  }
  const auto now = Clock::now();
  account_locked(now);
  if (turn_work_ == Work::Decode) {
    expire_ttft_pending_if_sliced_locked(id, now);
  }
  if (turn_did_decode_) {
    consecutive_short_prefills_ = 0u;
    consecutive_ttft_boosts_ = 0u;
  }
  if (pick_locked(/*with_holder=*/true, now) == id) {
    // The holder keeps the turn for another prefill slice/chunk: advance waiting non-short peers'
    // aging counter once per chunk boundary (or per slice when chunk_sticky is disabled).
    if (turn_work_ == Work::Prefill && self_it != seqs_.end()) {
      if (!is_short(self_it->second)) {
        age_waiting_long_work_locked(id, self_it->second);
      } else {
        maybe_count_short_prefill_locked(self_it->second);
      }
      ++self_it->second.slices_in_chunk;
    }
    return false;
  }
  ++st_.yields;
  return true;
}

void EngineScheduler::release(uint64_t id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (holder_ != id) return;
  account_locked(Clock::now());
  turn_did_decode_ = false;
  turn_ttft_boost_ = false;
  holder_ = 0u;
  last_batch_members_.clear();
  wake_locked();
}

EngineScheduler::Config EngineScheduler::config() const {
  std::lock_guard<std::mutex> lk(mu_);
  return cfg_;
}

uint64_t EngineScheduler::holder() const {
  std::lock_guard<std::mutex> lk(mu_);
  return holder_ == kExclusiveHolder ? 0u : holder_;
}

uint64_t EngineScheduler::leave_count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return leaves_;
}

bool EngineScheduler::wait_for_leave(uint64_t since, const Tick& tick, std::chrono::milliseconds every) {
  std::unique_lock<std::mutex> lk(mu_);
  const uint64_t l0 = since;
  auto next_tick = Clock::now() + every;
  while (leaves_ == l0) {
    cv_.wait_until(lk, next_tick);
    if (leaves_ != l0) break;
    if (Clock::now() >= next_tick) {
      lk.unlock();
      const bool keep = !tick || tick();
      lk.lock();
      next_tick = Clock::now() + every;
      if (!keep) return false;
    }
  }
  return true;
}

EngineScheduler::Stats EngineScheduler::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  Stats s = st_;
  s.active = static_cast<uint32_t>(seqs_.size());
  s.queued = gate_waiters_ + static_cast<uint32_t>(gate_.waiting());
  for (const auto& kv : seqs_) s.waiting_turn += kv.second.waiting ? 1u : 0u;
  const double tot = s.prefill_ms + s.decode_ms;
  s.prefill_share = tot > 0.0 ? s.prefill_ms / tot : 0.0;
  const auto ps = policy_.stats();
  s.batched_steps = ps.batched_steps;
  s.batched_tokens = ps.batched_tokens;
  s.solo_steps = ps.solo_steps;
  s.solo_copy_steps = ps.solo_copy_steps;
  s.avg_batch_size = ps.avg_batch_size;
  s.policy_solo_tok_s = ps.solo_tok_s;
  s.policy_batch_tok_s = ps.batch_tok_s;
  s.policy_mode = ps.active_mode;
  s.mode_by_m = ps.mode_by_m;
  s.batched_nodraft_steps = ps.batched_nodraft_steps;
  s.batched_spec_steps = ps.batched_spec_steps;
  s.batched_nodraft_tokens = ps.batched_nodraft_tokens;
  s.batched_spec_tokens = ps.batched_spec_tokens;
  s.policy_nodraft_tok_s = ps.nodraft_tok_s;
  s.policy_spec_tok_s = ps.spec_tok_s;
  s.batch_verify_replays = ps.verify_replays;
  s.batch_verify_rebuilds = ps.verify_rebuilds;
  update_fairness_locked(Clock::now());
  s.fairness_ratio = last_fairness_ratio_;
  return s;
}

// ---- Ticket 32c/32d: batched decode rendezvous ----

uint32_t EngineScheduler::count_decoders_locked() const noexcept {
  uint32_t n = 0u;
  for (const auto& kv : seqs_) {
    if (kv.second.work == Work::Decode) ++n;
  }
  return n;
}

uint32_t EngineScheduler::count_other_decoders_locked(uint64_t exclude_id) const noexcept {
  uint32_t n = 0u;
  for (const auto& kv : seqs_) {
    if (kv.first != exclude_id && kv.second.work == Work::Decode) ++n;
  }
  return n;
}

bool EngineScheduler::has_other_regular_decoder_locked(uint64_t exclude_id) const noexcept {
  for (const auto& kv : seqs_) {
    if (kv.first != exclude_id && kv.second.work == Work::Decode && !kv.second.ttft_pending) {
      return true;
    }
  }
  return false;
}

void EngineScheduler::expire_ttft_pending_if_sliced_locked(uint64_t id,
                                                           Clock::time_point now) noexcept {
  auto it = seqs_.find(id);
  if (it == seqs_.end() || !it->second.ttft_pending) return;
  bool any_waiting_long = false;
  for (const auto& kv : seqs_) {
    if (kv.first != id && kv.second.waiting && is_long_work(kv.second.work)) {
      any_waiting_long = true;
      break;
    }
  }
  const uint32_t eff_slice =
      (any_waiting_long && cfg_.contended_decode_slice_ms > 0u)
          ? std::min(cfg_.decode_slice_ms, cfg_.contended_decode_slice_ms)
          : cfg_.decode_slice_ms;
  if (ms_between(slice_start_, now) >= static_cast<double>(eff_slice)) {
    it->second.ttft_pending = false;
    if (holder_ == id) turn_ttft_boost_ = false;
  }
}

void EngineScheduler::maybe_count_short_prefill_locked(Seq& s) noexcept {
  if (s.counted_short_prefill || !is_short(s)) return;
  if (count_other_decoders_locked(holder_) == 0u) return;
  if (short_prefill_capped_locked(true)) return;
  s.counted_short_prefill = true;
  ++consecutive_short_prefills_;
}

void EngineScheduler::reset_prefill_chunk_locked(Seq& s) noexcept {
  s.chunk_anchor_rem = 0u;
  s.slices_in_chunk = 0u;
  s.in_prefill_chunk = false;
  s.mid_chunk = false;
  s.chunk_aged = false;
}

void EngineScheduler::on_work_transition_locked(Seq& s,
                                                Work new_work,
                                                uint32_t remaining,
                                                bool from_note) noexcept {
  switch (new_work) {
    case Work::Admit:
      reset_prefill_chunk_locked(s);
      s.ran_prompt = true;
      s.ttft_pending = false;
      s.decode_started = false;
      s.decode_tokens_served = 0u;
      break;
    case Work::Vision:
      reset_prefill_chunk_locked(s);
      s.ran_prompt = true;
      s.ttft_pending = false;
      break;
    case Work::Finish:
      reset_prefill_chunk_locked(s);
      s.ttft_pending = false;
      break;
    case Work::Prefill:
      s.ran_prompt = true;
      s.ttft_pending = false;
      if (!cfg_.chunk_sticky || remaining == 0u) {
        reset_prefill_chunk_locked(s);
      } else if (from_note) {
        if (!s.in_prefill_chunk || remaining != s.chunk_anchor_rem) {
          s.chunk_anchor_rem = remaining;
          s.slices_in_chunk = 0u;
          s.in_prefill_chunk = true;
          s.mid_chunk = false;
          s.chunk_aged = false;
        } else if (s.slices_in_chunk == 0u) {
          s.mid_chunk = false;
        } else if (cfg_.max_chunk_slices > 0u && s.slices_in_chunk >= cfg_.max_chunk_slices) {
          s.slices_in_chunk = 0u;
          s.mid_chunk = false;
          s.chunk_aged = false;
        } else {
          s.mid_chunk = true;
        }
      } else {
        if (s.chunk_anchor_rem != remaining) {
          s.chunk_anchor_rem = remaining;
          s.slices_in_chunk = 0u;
          s.in_prefill_chunk = false;
          s.mid_chunk = false;
          s.chunk_aged = false;
        } else if (cfg_.max_chunk_slices > 0u && s.slices_in_chunk >= cfg_.max_chunk_slices) {
          s.slices_in_chunk = 0u;
          s.mid_chunk = false;
          s.chunk_aged = false;
        }
      }
      break;
    case Work::Decode: {
      const bool entering_decode = (s.work != Work::Decode);
      reset_prefill_chunk_locked(s);
      if (entering_decode && cfg_.ttft_first_token_boost && s.ran_prompt &&
          s.decode_tokens_served == 0u) {
        s.ttft_pending = true;
      }
      break;
    }
  }
  s.work = new_work;
  s.remaining = remaining;
}

void EngineScheduler::age_waiting_long_work_locked(uint64_t holder_id, Seq& holder_seq) noexcept {
  if (turn_work_ == Work::Prefill && cfg_.chunk_sticky) {
    if (cfg_.max_chunk_slices > 0u && holder_seq.slices_in_chunk >= cfg_.max_chunk_slices) {
      holder_seq.slices_in_chunk = 0u;
      holder_seq.mid_chunk = false;
      holder_seq.chunk_aged = false;
    }
    if (holder_seq.chunk_aged) return;
  }
  bool aged_any = false;
  for (auto& kv : seqs_) {
    if (kv.first != holder_id && kv.second.waiting && is_long_work(kv.second.work) &&
        !is_short(kv.second)) {
      ++kv.second.skips;
      aged_any = true;
    }
  }
  if (turn_work_ == Work::Prefill && cfg_.chunk_sticky && aged_any) {
    holder_seq.chunk_aged = true;
  }
}

void EngineScheduler::start_decode_locked(uint64_t id, Clock::time_point now) noexcept {
  double min_vtime = std::numeric_limits<double>::max();
  bool has_active_decoder = false;
  for (auto& kv : seqs_) {
    if (kv.first != id && kv.second.work == Work::Decode && kv.second.decode_started) {
      has_active_decoder = true;
      min_vtime = std::min(min_vtime, kv.second.fair_vtime_tokens);
      // New concurrent decoder starts a fresh overlap fairness epoch for active peers.
      kv.second.overlap_tokens = 0u;
      kv.second.overlap_steps = 0u;
      kv.second.overlap_start = now;
    }
  }
  auto it = seqs_.find(id);
  if (it == seqs_.end()) return;
  it->second.decode_started = true;
  it->second.decode_start = now;
  it->second.decode_tokens_served = 0u;
  it->second.fair_vtime_tokens = has_active_decoder ? min_vtime : 0.0;
  it->second.overlap_tokens = 0u;
  it->second.overlap_steps = 0u;
  it->second.overlap_start = now;
  last_fairness_ratio_ = 1.0;
}

void EngineScheduler::record_seq_decode_step_locked(Seq& s,
                                                    Clock::time_point now,
                                                    uint32_t emitted,
                                                    bool count_step,
                                                    const double* next_copy_rate) noexcept {
  s.last_served = now;
  s.decode_tokens_served += emitted;
  if (emitted > 0u) s.ttft_pending = false;
  s.fair_vtime_tokens += static_cast<double>(emitted);
  s.overlap_tokens += emitted;
  if (count_step) ++s.overlap_steps;
  if (next_copy_rate != nullptr) s.copy_hot_rate = *next_copy_rate;
}

double EngineScheduler::find_best_copy_locked(uint64_t self_id,
                                              bool include_self,
                                              uint64_t lagging_id,
                                              uint64_t* out_id) const noexcept {
  double best_copy = 0.0;
  uint64_t best_copy_id = 0u;
  for (const auto& kv : seqs_) {
    if (kv.second.work == Work::Decode &&
        ((include_self && kv.first == self_id) || kv.second.waiting) &&
        kv.second.copy_hot_rate > best_copy) {
      best_copy = kv.second.copy_hot_rate;
      best_copy_id = kv.first;
    }
  }
  if (last_fairness_ratio_ < cfg_.fairness_copy_suppress_ratio &&
      best_copy_id != 0u && best_copy_id != lagging_id) {
    best_copy = 0.0;
    best_copy_id = 0u;
  }
  if (out_id) *out_id = best_copy_id;
  return best_copy;
}

void EngineScheduler::update_fairness_locked(Clock::time_point now,
                                             uint64_t* out_lagging_id,
                                             double* out_min_vtime) const noexcept {
  double min_rate = std::numeric_limits<double>::max();
  double max_rate = 0.0;
  uint64_t lagging_id = 0u;
  double min_vtime = std::numeric_limits<double>::max();
  uint32_t active_decoders = 0u;
  uint32_t eligible_decoders = 0u;
  for (const auto& kv : seqs_) {
    if (kv.second.work != Work::Decode) continue;
    ++active_decoders;
    if (kv.second.fair_vtime_tokens < min_vtime) {
      min_vtime = kv.second.fair_vtime_tokens;
      lagging_id = kv.first;
    }
    if (kv.second.decode_started) {
      const double overlap_ms = ms_between(kv.second.overlap_start, now);
      if (kv.second.overlap_steps >= cfg_.fairness_min_steps ||
          overlap_ms >= cfg_.fairness_min_window_ms) {
        const double ms = std::max(1.0, overlap_ms);
        const double rate = static_cast<double>(kv.second.overlap_tokens) / ms;
        min_rate = std::min(min_rate, rate);
        max_rate = std::max(max_rate, rate);
        ++eligible_decoders;
      }
    }
  }
  if (active_decoders < 2u) {
    last_fairness_ratio_ = 1.0;
  } else if (eligible_decoders >= 2u && max_rate > 0.0) {
    last_fairness_ratio_ = std::clamp(min_rate / max_rate, 0.0, 1.0);
  }
  if (out_lagging_id) *out_lagging_id = lagging_id;
  if (out_min_vtime) *out_min_vtime = (min_vtime == std::numeric_limits<double>::max()) ? 0.0 : min_vtime;
}

uint32_t EngineScheduler::count_batch_ready_locked(uint64_t exclude_id) const noexcept {
  uint32_t n = 0u;
  for (const auto& kv : seqs_) {
    if (kv.first != exclude_id && kv.second.batch_ready && !kv.second.batch_claimed && !kv.second.batch_done) {
      ++n;
    }
  }
  return n;
}

bool EngineScheduler::higher_priority_waiting_locked(uint64_t self_id, Clock::time_point now) const {
  bool any_non_decode = false;
  for (const auto& kv : seqs_) {
    if (kv.first != self_id && kv.second.waiting && kv.second.work != Work::Decode) {
      any_non_decode = true;
      break;
    }
  }
  if (!any_non_decode) return false;
  const uint64_t p = pick_locked(/*with_holder=*/true, now);
  if (p == 0u || p == self_id) return false;
  auto it = seqs_.find(p);
  return it != seqs_.end() && it->second.work != Work::Decode;
}

EngineScheduler::DecodeGrant EngineScheduler::decode_step_acquire(uint64_t id,
                                                                  const GenerationRequest* req,
                                                                  double copy_hot_rate,
                                                                  const Tick& tick,
                                                                  std::chrono::milliseconds every) {
  DecodeGrant grant{};
  std::unique_lock<std::mutex> lk(mu_);
  auto it = seqs_.find(id);
  if (it == seqs_.end()) return grant;

  // Fast path: sole active request already holding the turn (zero rendezvous overhead).
  if (seqs_.size() <= 1u && holder_ == id) {
    const auto now = Clock::now();
    on_work_transition_locked(it->second, Work::Decode, 0u, /*from_note=*/false);
    if (turn_work_ != Work::Decode) {
      account_locked(now);
      turn_work_ = Work::Decode;
      turn_short_ = false;
      turn_ttft_boost_ = it->second.ttft_pending;
      slice_start_ = now;
    }
    it->second.batch_req = nullptr;
    if (!it->second.decode_started) start_decode_locked(id, now);
    grant.role = DecodeRole::Solo;
    grant.policy_mode = BatchDecodePolicy::MultiAgentMode::SoloMtp;
    grant.allow_speculation = true;
    grant.holding_turn = true;
    grant.contended_decoders = 1u;
    return grant;
  }

  on_work_transition_locked(it->second, Work::Decode, 0u, /*from_note=*/false);
  if (!it->second.decode_started) {
    start_decode_locked(id, Clock::now());
  }
  it->second.batch_req = req;
  it->second.copy_hot_rate = copy_hot_rate;

  auto next_tick = Clock::now() + every;
  for (;;) {
    it = seqs_.find(id);
    if (it == seqs_.end()) return grant;
    const auto now = Clock::now();

    if (holder_ == id) {
      if (turn_work_ != Work::Decode) {
        account_locked(now);
        turn_work_ = Work::Decode;
        turn_short_ = false;
        turn_ttft_boost_ = it->second.ttft_pending;
        slice_start_ = now;
      }
      expire_ttft_pending_if_sliced_locked(id, now);
      // Yield immediately if an Admit / Finish / Prefill turn is due.
      if (higher_priority_waiting_locked(id, now)) {
        account_locked(now);
        turn_did_decode_ = false;
        turn_ttft_boost_ = false;
        holder_ = 0u;
        ++st_.yields;
        wake_locked();
        continue;
      }
      uint64_t lagging_id = 0u;
      double min_vtime = 0.0;
      update_fairness_locked(now, &lagging_id, &min_vtime);
      const uint32_t decoders = count_decoders_locked();
      const uint32_t max_b = std::min(cfg_.max_batch, BatchDecodePolicy::kMaxM);
      const bool can_batch = cfg_.batch_enabled && policy_.enabled() && max_b >= 2u && decoders >= 2u;
      if (can_batch) {
        uint64_t best_copy_id = 0u;
        const double best_copy =
            find_best_copy_locked(id, /*include_self=*/true, lagging_id, &best_copy_id);
        const uint32_t target_M = std::min(decoders, max_b);
        const auto mode = policy_.choose_multiagent(target_M, best_copy);
        if (mode == BatchDecodePolicy::MultiAgentMode::SoloCopy) {
          if (best_copy_id == id) {
            it->second.batch_req = nullptr;
            grant.role = DecodeRole::SoloCopy;
            grant.policy_mode = mode;
            grant.allow_speculation = false;
            grant.holding_turn = true;
            grant.contended_decoders = decoders;
            return grant;
          }
          // Hand off to the copy-hot decoder.
          account_locked(now);
          turn_did_decode_ = false;
          turn_ttft_boost_ = false;
          holder_ = 0u;
          ++st_.yields;
          wake_locked();
          continue;
        }
        if (mode == BatchDecodePolicy::MultiAgentMode::BatchedNoDraft ||
            mode == BatchDecodePolicy::MultiAgentMode::BatchedSpec) {
          const bool allow_spec = (mode == BatchDecodePolicy::MultiAgentMode::BatchedSpec);
          // Brief coalesce wait (capped at batch_coalesce_ms, typically < 0.1 ms in practice) so
          // sibling decoders that just streamed their SSE chunk can join this batch.
          if (1u + count_batch_ready_locked(id) < target_M && cfg_.batch_coalesce_ms > 0u) {
            const auto deadline = now + std::chrono::milliseconds(cfg_.batch_coalesce_ms);
            while (Clock::now() < deadline) {
              const uint32_t cur_max_b = std::min(cfg_.max_batch, BatchDecodePolicy::kMaxM);
              if (!cfg_.batch_enabled || !policy_.enabled() || cur_max_b < 2u) break;
              const uint32_t cur_target = std::min(count_decoders_locked(), cur_max_b);
              if (1u + count_batch_ready_locked(id) >= cur_target) break;
              const auto cur_now = Clock::now();
              expire_ttft_pending_if_sliced_locked(id, cur_now);
              if (higher_priority_waiting_locked(id, cur_now)) break;
              cv_.wait_until(lk, deadline);
            }
          }
          const auto post_wait_now = Clock::now();
          expire_ttft_pending_if_sliced_locked(id, post_wait_now);
          if (higher_priority_waiting_locked(id, post_wait_now)) {
            account_locked(post_wait_now);
            turn_did_decode_ = false;
            turn_ttft_boost_ = false;
            holder_ = 0u;
            ++st_.yields;
            wake_locked();
            continue;
          }
          // Re-read config after cv_.wait_until() unlocked mu_ in case max_batch/batch_enabled changed.
          const uint32_t cur_max_b = std::min(cfg_.max_batch, BatchDecodePolicy::kMaxM);
          if (cfg_.batch_enabled && policy_.enabled() && cur_max_b >= 2u) {
            // Collect up to cur_max_b - 1 ready followers, lowest virtual clock then least recently served.
            struct Cand {
              uint64_t cid;
              bool ttft_pending;
              double vtime;
              Clock::time_point served;
            };
            std::vector<Cand> followers;
            for (const auto& kv : seqs_) {
              if (kv.first != id && kv.second.batch_ready && !kv.second.batch_claimed &&
                  !kv.second.batch_done) {
                followers.push_back(Cand{kv.first, kv.second.ttft_pending,
                                         kv.second.fair_vtime_tokens, kv.second.last_served});
              }
            }
            std::sort(followers.begin(), followers.end(), [](const Cand& a, const Cand& b) {
              if (a.ttft_pending != b.ttft_pending) return a.ttft_pending > b.ttft_pending;
              if (std::abs(a.vtime - b.vtime) > 1e-6) return a.vtime < b.vtime;
              return a.served < b.served;
            });
            if (!followers.empty()) {
              grant.batch_items.clear();
              grant.batch_items.push_back(InferenceEngine::BatchDecodeItem{id, req, allow_spec});
              const size_t take_n = std::min<size_t>(followers.size(), static_cast<size_t>(cur_max_b - 1u));
              for (size_t i = 0; i < take_n; ++i) {
                auto fit = seqs_.find(followers[i].cid);
                if (fit != seqs_.end() && fit->second.batch_ready && !fit->second.batch_claimed &&
                    !fit->second.batch_done) {
                  fit->second.batch_claimed = true;
                  grant.batch_items.push_back(
                      InferenceEngine::BatchDecodeItem{fit->first, fit->second.batch_req, allow_spec});
                }
              }
              if (grant.batch_items.size() >= 2u) {
                it->second.batch_req = nullptr;
                active_batch_mode_ = mode;
                grant.role = DecodeRole::BatchLeader;
                grant.policy_mode = mode;
                grant.allow_speculation = allow_spec;
                grant.holding_turn = true;
                grant.contended_decoders = count_decoders_locked();
                return grant;
              }
            }
          }
          // No follower arrived: fall back to solo MTP for this step.
          it->second.batch_req = nullptr;
          grant.role = DecodeRole::Solo;
          grant.policy_mode = BatchDecodePolicy::MultiAgentMode::SoloMtp;
          grant.allow_speculation = true;
          grant.holding_turn = true;
          grant.contended_decoders = count_decoders_locked();
          return grant;
        }
      }

      // Solo mode (single decoder or policy chose SoloMtp): honour 32b slice / yield rules plus
      // virtual-clock fairness rotation so one high-burst decoder cannot starve concurrent peers.
      bool anyone = false;
      bool waiting_decoder_behind = false;
      for (const auto& kv : seqs_) {
        if (kv.first != id && kv.second.waiting) {
          anyone = true;
          if (kv.second.work == Work::Decode &&
              kv.second.fair_vtime_tokens + 1e-6 < it->second.fair_vtime_tokens) {
            waiting_decoder_behind = true;
          }
        }
      }
      if (anyone) {
        account_locked(now);
        const bool fairness_yield =
            decoders >= 2u && waiting_decoder_behind &&
            (it->second.fair_vtime_tokens > min_vtime + 1.0 + 1e-6 ||
             last_fairness_ratio_ < cfg_.fairness_yield_ratio);
        if (fairness_yield || pick_locked(/*with_holder=*/true, now) != id) {
          if (fairness_yield) ++st_.fairness_interventions;
          turn_did_decode_ = false;
          turn_ttft_boost_ = false;
          holder_ = 0u;
          ++st_.yields;
          wake_locked();
          continue;
        }
      }
      it->second.batch_req = nullptr;
      grant.role = DecodeRole::Solo;
      grant.policy_mode = BatchDecodePolicy::MultiAgentMode::SoloMtp;
      grant.allow_speculation = true;
      grant.holding_turn = true;
      grant.contended_decoders = count_decoders_locked();
      return grant;
    }

    // Check if a BatchLeader already completed our row before re-arming waiting state.
    if (it->second.batch_done) {
      grant.role = DecodeRole::BatchFollower;
      grant.holding_turn = false;
      grant.follower_result = std::move(it->second.batch_result);
      grant.follower_burst_tokens = std::move(it->second.batch_burst_tokens);
      grant.follower_next_copy_rate = it->second.copy_hot_rate;
      it->second.batch_req = nullptr;
      it->second.batch_burst_tokens.clear();
      it->second.waiting = false;
      it->second.batch_ready = false;
      it->second.batch_claimed = false;
      it->second.batch_done = false;
      return grant;
    }

    // We do not hold the turn: park as a ready decoder (eligible to be claimed by a BatchLeader).
    if (!it->second.waiting) {
      it->second.waiting = true;
      it->second.wait_since = next_wait_++;
      it->second.batch_ready = true;
      it->second.batch_claimed = false;
      it->second.batch_done = false;
      cv_.notify_all();  // wake any BatchLeader waiting in its coalesce window
    }

    if (!it->second.batch_claimed && holder_ == 0u && !exclusive_) {
      uint64_t lagging_id = 0u;
      update_fairness_locked(now, &lagging_id);
      uint64_t p = pick_locked(/*with_holder=*/false, now);
      // If policy wants SoloCopy for a waiting decoder, prioritise it when the turn is free
      // (subject to the same fairness guard as holder_ == id).
      const uint32_t decoders = count_decoders_locked();
      const uint32_t max_b = std::min(cfg_.max_batch, BatchDecodePolicy::kMaxM);
      if (cfg_.batch_enabled && policy_.enabled() && max_b >= 2u && decoders >= 2u && p != 0u) {
        auto pit = seqs_.find(p);
        if (pit != seqs_.end() && pit->second.work == Work::Decode) {
          uint64_t best_copy_id = 0u;
          const double best_copy =
              find_best_copy_locked(0u, /*include_self=*/false, lagging_id, &best_copy_id);
          if (best_copy_id != 0u &&
              policy_.choose_multiagent(std::min(decoders, max_b), best_copy) ==
                  BatchDecodePolicy::MultiAgentMode::SoloCopy) {
            p = best_copy_id;
          }
        }
      }
      if (p == id) {
        it->second.waiting = false;
        it->second.batch_ready = false;
        grant_locked(id, now);
        continue;  // re-enter loop as holder_ == id
      }
      cv_.notify_all();
    }

    cv_.wait_until(lk, next_tick);
    if (Clock::now() >= next_tick) {
      it = seqs_.find(id);
      if (it == seqs_.end()) return grant;
      if (!it->second.batch_claimed && !it->second.batch_done) {
        lk.unlock();
        const bool keep = !tick || tick();
        lk.lock();
        next_tick = Clock::now() + every;
        it = seqs_.find(id);
        if (it == seqs_.end()) return grant;
        if (!keep && !it->second.batch_claimed && !it->second.batch_done) {
          it->second.waiting = false;
          it->second.batch_ready = false;
          it->second.batch_req = nullptr;
          wake_locked();
          grant.role = DecodeRole::Cancelled;
          return grant;
        }
      } else {
        next_tick = Clock::now() + every;
      }
    }
  }
}

bool EngineScheduler::finish_batch(uint64_t leader_id,
                                   const InferenceEngine::BatchDecodeItem* items,
                                   const InferenceEngine::BatchDecodeResult* results,
                                   const double* next_copy_rates,
                                   uint32_t count,
                                   double wall_ms) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto now = Clock::now();
  uint32_t gpu_rows = 0u;
  uint32_t gpu_emitted = 0u;
  uint32_t solo_emitted = 0u;
  uint32_t ok_tokens = 0u;
  bool any_replayed = false;
  bool any_rebuilt = false;
  bool any_regular_decoder_stepped = false;
  bool all_ok = (count >= 2u && items != nullptr && results != nullptr);
  std::vector<uint64_t> cur_members;
  cur_members.reserve(count);
  for (uint32_t i = 0u; i < count; ++i) {
    cur_members.push_back(items[i].seq_id);
    if (!results[i].token.ok()) {
      all_ok = false;
    } else {
      ++ok_tokens;
    }
    if (results[i].verify_rebuilt) any_rebuilt = true;
    if (results[i].verify_replayed) any_replayed = true;
    if (results[i].ran_gpu_batch) {
      ++gpu_rows;
      gpu_emitted += std::max<uint32_t>(1u, results[i].emitted_tokens);
    } else {
      solo_emitted += results[i].emitted_tokens;
    }
    const uint32_t seq_emitted =
        results[i].token.ok() ? results[i].emitted_tokens : 0u;
    const double* next_rate = (next_copy_rates != nullptr) ? &next_copy_rates[i] : nullptr;
    auto it = seqs_.find(items[i].seq_id);
    if (it != seqs_.end()) {
      if (seq_emitted > 0u && !it->second.ttft_pending) {
        any_regular_decoder_stepped = true;
      }
      it->second.batch_req = nullptr;
      if (items[i].seq_id != leader_id) {
        it->second.batch_result = results[i].token;
        if (!results[i].burst_tokens.empty()) {
          it->second.batch_burst_tokens = results[i].burst_tokens;
        } else if (results[i].token.ok()) {
          it->second.batch_burst_tokens = {results[i].token.value()};
        } else {
          it->second.batch_burst_tokens.clear();
        }
        it->second.batch_done = true;
        it->second.batch_claimed = false;
        it->second.batch_ready = false;
        it->second.waiting = false;
      }
      record_seq_decode_step_locked(it->second, now, seq_emitted, seq_emitted > 0u, next_rate);
    }
  }
  if (gpu_rows >= 2u) {
    policy_.observe_batch_mode(active_batch_mode_, gpu_rows, wall_ms, gpu_emitted, any_replayed,
                               any_rebuilt);
  } else if (solo_emitted > 0u && wall_ms >= 2.0) {
    policy_.observe_solo(solo_emitted, wall_ms, count, /*burst_complete=*/true);
  }
  if (gpu_rows >= 2u || solo_emitted > 0u || ok_tokens > 0u) {
    std::sort(cur_members.begin(), cur_members.end());
    bool other_regular_waiting = false;
    for (const auto& kv : seqs_) {
      if (kv.second.work == Work::Decode && !kv.second.ttft_pending &&
          !std::binary_search(cur_members.begin(), cur_members.end(), kv.first)) {
        other_regular_waiting = true;
        break;
      }
    }
    turn_ttft_boost_ = false;
    if (any_regular_decoder_stepped || !other_regular_waiting) {
      turn_did_decode_ = true;
      consecutive_short_prefills_ = 0u;
      consecutive_ttft_boosts_ = 0u;
    } else {
      ++consecutive_ttft_boosts_;
    }
  }
  update_fairness_locked(now);

  bool kept_holder = false;
  if (holder_ == leader_id) {
    account_locked(now);
    if (!std::is_sorted(cur_members.begin(), cur_members.end())) {
      std::sort(cur_members.begin(), cur_members.end());
    }
    bool unbatched_decoder_waiting = false;
    uint64_t lagging_id = 0u;
    update_fairness_locked(now, &lagging_id);
    for (const auto& kv : seqs_) {
      if (kv.second.work == Work::Decode && kv.first != leader_id && kv.second.waiting) {
        unbatched_decoder_waiting = true;
        break;
      }
    }
    const double best_copy =
        find_best_copy_locked(leader_id, /*include_self=*/true, lagging_id);
    const uint32_t decoders = count_decoders_locked();
    const uint32_t max_b = std::min(cfg_.max_batch, BatchDecodePolicy::kMaxM);
    const auto next_mode =
        (cfg_.batch_enabled && policy_.enabled() && max_b >= 2u && decoders >= 2u)
            ? policy_.choose_multiagent(std::min(decoders, max_b), best_copy)
            : BatchDecodePolicy::MultiAgentMode::SoloMtp;
    const bool mode_batched = (next_mode == active_batch_mode_) &&
                              (next_mode == BatchDecodePolicy::MultiAgentMode::BatchedNoDraft ||
                               next_mode == BatchDecodePolicy::MultiAgentMode::BatchedSpec);
    const bool membership_changed =
        !last_batch_members_.empty() && (last_batch_members_ != cur_members);

    if (all_ok && mode_batched && !unbatched_decoder_waiting && !membership_changed &&
        !higher_priority_waiting_locked(leader_id, now)) {
      last_batch_members_ = std::move(cur_members);
      kept_holder = true;
    } else {
      turn_did_decode_ = false;
      turn_ttft_boost_ = false;
      holder_ = 0u;
      last_batch_members_.clear();
    }
  }
  cv_.notify_all();
  return kept_holder;
}

void EngineScheduler::observe_solo_decode(uint32_t emitted_tokens,
                                          double wall_ms,
                                          bool is_copy,
                                          uint32_t contended_decoders) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto now = Clock::now();
  bool was_regular_decoder = !turn_ttft_boost_;
  if (holder_ != 0u && holder_ != kExclusiveHolder) {
    auto it = seqs_.find(holder_);
    if (it != seqs_.end()) {
      if (it->second.ttft_pending) was_regular_decoder = false;
      if (!it->second.decode_started) start_decode_locked(holder_, now);
      record_seq_decode_step_locked(it->second, now, emitted_tokens, emitted_tokens > 0u, nullptr);
    }
  }
  if (emitted_tokens > 0u) {
    // Do not let one-shot solo ttft_pending token-0 boosts clear the short-prefill burst cap or
    // run unboundedly while other already-decoding peers are waiting for a regular decode turn.
    const bool other_regular = has_other_regular_decoder_locked(holder_);
    turn_ttft_boost_ = false;
    if (was_regular_decoder || !other_regular) {
      turn_did_decode_ = true;
      consecutive_short_prefills_ = 0u;
      consecutive_ttft_boosts_ = 0u;
    } else {
      ++consecutive_ttft_boosts_;
    }
  }
  update_fairness_locked(now);
  if (is_copy) {
    policy_.observe_solo_copy(emitted_tokens, wall_ms);
  } else {
    policy_.observe_solo(emitted_tokens, wall_ms, contended_decoders);
  }
}

// ---- Policy ----

uint64_t EngineScheduler::pick_locked(bool with_holder, Clock::time_point now) const {
  struct Cand {
    uint64_t id;
    const Seq* s;
    Work work;
    bool is_holder;
  };
  std::vector<Cand> c;
  c.reserve(seqs_.size());
  for (const auto& kv : seqs_) {
    const bool h = with_holder && kv.first == holder_;
    if (kv.second.waiting || h) c.push_back(Cand{kv.first, &kv.second, h ? turn_work_ : kv.second.work, h});
  }
  if (c.empty()) return 0u;
  // 0. V07: picture encoding keeps the turn for one slice, then anybody who waits goes first
  //    (whatever time credit it still has: a writer never waits for two slices in a row).
  if (with_holder && turn_work_ == Work::Vision && holder_ != 0u) {
    const auto held = std::find_if(c.begin(), c.end(), [](const Cand& x) { return x.is_holder; });
    if (held != c.end()) {
      if (c.size() == 1u ||
          ms_between(slice_start_, now) < static_cast<double>(cfg_.vision_slice_ms)) {
        return held->id;
      }
      c.erase(held);
    }
  }
  auto earliest = [&](auto pred) -> uint64_t {
    uint64_t best = 0u, best_w = std::numeric_limits<uint64_t>::max();
    for (const auto& x : c) {
      if (!pred(x)) continue;
      const uint64_t w = x.is_holder ? 0u : x.s->wait_since;  // the holder is already running
      if (w < best_w) {
        best_w = w;
        best = x.id;
      }
    }
    return best;
  };
  // 1. Admission and finishing turns: short, and they unblock everything else.
  if (uint64_t p = earliest([](const Cand& x) { return x.work == Work::Admit || x.work == Work::Finish; })) return p;
  bool any_p = false, any_d = false, any_regular_d_waiting = false;
  for (const auto& x : c) {
    any_p = any_p || is_long_work(x.work);
    any_d = any_d || x.work == Work::Decode;
    if (x.work == Work::Decode && !x.s->ttft_pending) any_regular_d_waiting = true;
  }
  const uint32_t eff_decode_slice_ms =
      (any_p && cfg_.contended_decode_slice_ms > 0u)
          ? std::min(cfg_.decode_slice_ms, cfg_.contended_decode_slice_ms)
          : cfg_.decode_slice_ms;
  const bool ttft_boost_capped =
      any_regular_d_waiting && consecutive_ttft_boosts_ >= cfg_.max_consecutive_short_prefills;
  // 1.5. v2.0 S2: First-token TTFT convoy breaker. A request that finished prompt processing and
  //      has not yet emitted token 0 gets one fast decode turn ahead of waiting prefills, capped
  //      at `max_consecutive_short_prefills` while already-decoding peers wait.
  if (cfg_.ttft_first_token_boost && !ttft_boost_capped) {
    if (uint64_t p = earliest([&](const Cand& x) {
          if (x.work != Work::Decode || !x.s->ttft_pending) return false;
          if (x.is_holder &&
              ms_between(slice_start_, now) >= static_cast<double>(eff_decode_slice_ms)) {
            return false;
          }
          return true;
        })) {
      return p;
    }
  }
  const bool any_decoder_active = any_d || count_decoders_locked() > 0u;
  const bool short_capped = short_prefill_capped_locked(any_decoder_active);
  // 2. Short-prompt & tiny piggyback boost (<= piggyback_prefill_max_tokens prioritized first),
  //    strictly capped at `max_consecutive_short_prefills` while decoders are active.
  //    An already-counted in-flight short prefill finishes its remaining chunks/slices without
  //    double-counting or mid-prefill self-preemption (even after momentarily yielding to Admit/Finish/TTFT).
  const bool resume_waiting_short = (cfg_.chunk_sticky || cfg_.ttft_first_token_boost);
  if (uint64_t p = earliest([&](const Cand& x) {
        if (x.work != Work::Prefill || !is_short(*x.s)) return false;
        if (!x.is_holder && !resume_waiting_short) return false;
        if (x.is_holder && !short_capped) return true;
        return x.s->counted_short_prefill && cfg_.max_consecutive_short_prefills > 0u &&
               consecutive_short_prefills_ <= cfg_.max_consecutive_short_prefills;
      })) {
    return p;
  }
  if (!short_capped) {
    if (cfg_.piggyback_prefill_max_tokens > 0u) {
      if (uint64_t p = earliest([&](const Cand& x) {
            return x.work == Work::Prefill &&
                   x.s->remaining <= cfg_.piggyback_prefill_max_tokens;
          })) {
        return p;
      }
    }
    if (uint64_t p = earliest([&](const Cand& x) {
          return x.work == Work::Prefill && x.s->remaining <= cfg_.short_prompt_tokens && is_short(*x.s);
        })) {
      return p;
    }
  }
  // 3. Prefill vs decode: wall-time share while both wait.
  //    v1.9 / v2.0 S2: tighten decode slice to `contended_decode_slice_ms` when a prefill waits,
  //    and force a decoder step immediately whenever the consecutive short-prefill or TTFT-boost
  //    burst cap fired.
  bool prefill_turn = any_p && !((short_capped || ttft_boost_capped) && any_d);
  if (prefill_turn && any_d) {
    const double share = std::min(0.95, std::max(0.05, cfg_.prefill_share));
    const double r = share / (1.0 - share);
    // Decoding goes first by one slice (hysteresis): a request that just finished its prompt gets a
    // few words out before the long read takes its next chunk.
    prefill_turn = prefill_ms_ + static_cast<double>(eff_decode_slice_ms) <= decode_ms_ * r;
  }
  if (prefill_turn) {
    // 4. Shortest remaining first, with aging. A picture has no token count: it goes last here, and
    //    `vision_aging_skips` (default 1 completed chunk) gives it its turns without waiting for
    //    full long-prefill `aging_skips`.
    //    v2.0 S2: when `chunk_sticky` is enabled, finish an in-progress partial prefill chunk
    //    (`mid_chunk`) before switching to another non-short prefiller so 8-layer slicing never
    //    forces mid-chunk `partial_res_hc_dev` GPU parks between competing prefillers.
    const auto left = [](const Cand& x) {
      return x.work == Work::Vision ? std::numeric_limits<uint32_t>::max() : x.s->remaining;
    };
    if (cfg_.chunk_sticky) {
      const Cand* sticky = nullptr;
      for (const auto& x : c) {
        if (x.work != Work::Prefill || !x.s->mid_chunk) continue;
        if (sticky == nullptr || (x.is_holder && !sticky->is_holder) ||
            (x.is_holder == sticky->is_holder && left(x) < left(*sticky))) {
          sticky = &x;
        }
      }
      if (sticky != nullptr) return sticky->id;
    }
    const auto aging_limit = [&](const Cand& x) -> uint32_t {
      if (x.work == Work::Vision && cfg_.chunk_sticky) {
        return std::min<uint32_t>(cfg_.aging_skips,
                                  std::max<uint32_t>(1u, cfg_.vision_aging_skips));
      }
      return cfg_.aging_skips;
    };
    const Cand* best = nullptr;
    for (const auto& x : c) {
      if (!is_long_work(x.work)) continue;
      const uint32_t x_lim = aging_limit(x);
      const bool x_aged = (x.s->skips >= x_lim);
      const uint32_t b_lim = (best != nullptr) ? aging_limit(*best) : 0u;
      const bool b_aged = (best != nullptr && best->s->skips >= b_lim);
      if (x_aged) {
        if (!b_aged) {
          best = &x;
        } else {
          const uint32_t x_excess = x.s->skips - x_lim;
          const uint32_t b_excess = best->s->skips - b_lim;
          if (x_excess > b_excess ||
              (x_excess == b_excess && x.work == Work::Vision && best->work != Work::Vision)) {
            best = &x;
          }
        }
        continue;
      }
      if (b_aged) continue;
      if (best == nullptr || left(x) < left(*best) || (left(x) == left(*best) && x.is_holder)) {
        best = &x;
      }
    }
    return best ? best->id : 0u;
  }
  // 5. Decoders: the holder keeps its slice (unless ttft_boost_capped is forcing a waiting regular
  //    decoder ahead of a ttft_pending newcomer); otherwise prioritize lagging / regular decoders.
  const Cand* best = nullptr;
  for (const auto& x : c) {
    if (x.work != Work::Decode) continue;
    if (x.is_holder && !(ttft_boost_capped && x.s->ttft_pending) &&
        ms_between(slice_start_, now) < static_cast<double>(eff_decode_slice_ms)) {
      return x.id;
    }
    if (best == nullptr) {
      best = &x;
      continue;
    }
    if (ttft_boost_capped && x.s->ttft_pending != best->s->ttft_pending) {
      if (!x.s->ttft_pending) best = &x;
      continue;
    }
    if (!x.is_holder && !best->is_holder) {
      const double xv = x.s->fair_vtime_tokens;
      const double bv = best->s->fair_vtime_tokens;
      if (std::abs(xv - bv) > 1.0 + 1e-6 ||
          (last_fairness_ratio_ < cfg_.fairness_yield_ratio && std::abs(xv - bv) > 1e-6)) {
        if (xv < bv) best = &x;
        continue;
      }
    }
    const auto served = x.is_holder ? now : x.s->last_served;
    const auto best_served = best->is_holder ? now : best->s->last_served;
    if (served < best_served) best = &x;
  }
  return best ? best->id : 0u;
}

void EngineScheduler::account_locked(Clock::time_point now) {
  if (holder_ == 0u || holder_ == kExclusiveHolder) {
    turn_start_ = now;
    return;
  }
  const double e = ms_between(turn_start_, now);
  turn_start_ = now;
  if (e <= 0.0 || turn_short_) return;
  // Count only while the other kind of work is in flight (contention).
  bool other_decode = false, other_prefill = false;
  for (const auto& kv : seqs_) {
    if (kv.first == holder_) continue;
    other_decode = other_decode || kv.second.work == Work::Decode;
    // A picture counts only while it waits for the turn: opening the encoder or queueing for it
    // must not build up time credit.
    other_prefill = other_prefill || (kv.second.work == Work::Prefill && !is_short(kv.second)) ||
                    (kv.second.work == Work::Vision && kv.second.waiting);
  }
  const double share = std::min(0.95, std::max(0.05, cfg_.prefill_share));
  const double r = share / (1.0 - share);
  const double cap = static_cast<double>(cfg_.max_debt_ms);
  if (is_long_work(turn_work_) && other_decode) {
    prefill_ms_ += e;
    st_.prefill_ms += e;
    if (prefill_ms_ > decode_ms_ * r + cap) prefill_ms_ = decode_ms_ * r + cap;
  } else if (turn_work_ == Work::Decode && other_prefill) {
    decode_ms_ += e;
    st_.decode_ms += e;
    if (decode_ms_ * r > prefill_ms_ + cap) decode_ms_ = (prefill_ms_ + cap) / r;
  }
}

void EngineScheduler::grant_locked(uint64_t id, Clock::time_point now) {
  auto it = seqs_.find(id);
  holder_ = id;
  turn_start_ = now;
  slice_start_ = now;
  turn_work_ = it->second.work;
  turn_short_ = (turn_work_ == Work::Admit || turn_work_ == Work::Finish || is_short(it->second));
  turn_did_decode_ = false;
  turn_ttft_boost_ = (turn_work_ == Work::Decode && it->second.ttft_pending);
  if (turn_work_ != Work::Prefill) {
    it->second.counted_short_prefill = false;
  }
  ++st_.turns;
  // A switch = the turn goes to another request while the previous holder is still in flight (an interleave).
  // Requests that simply follow one another are not switches.
  if (last_holder_ != 0u && last_holder_ != id && seqs_.count(last_holder_) != 0u) ++st_.switches;
  last_holder_ = id;
  it->second.last_served = now;
  if (is_long_work(turn_work_)) {
    if (is_short(it->second)) {
      maybe_count_short_prefill_locked(it->second);
    } else {
      age_waiting_long_work_locked(id, it->second);
    }
    if (turn_work_ == Work::Prefill && it->second.in_prefill_chunk) {
      ++it->second.slices_in_chunk;
    }
    it->second.skips = 0u;
  }
}

void EngineScheduler::wake_locked() { cv_.notify_all(); }

}  // namespace arcjet::server
