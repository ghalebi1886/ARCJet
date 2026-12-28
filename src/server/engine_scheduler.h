#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <vector>

#include "arcjet/engine_iface.h"
#include "fifo_mutex.h"

namespace arcjet::server {

using TwigBatchPlanner = arcjet::TwigBatchPlanner;

/// Ticket 32b: decides which request uses the engine next, so several requests can be in flight at
/// once without anyone waiting behind another's long read or long answer.
///
/// The engine is used by one thread at a time: the request holding the *turn*. A request's work runs on
/// its own handler thread while it holds the turn; between prefill chunks and between decode steps it
/// asks `should_yield()` and, if another request should run now, releases the turn and waits for it
/// again. With one request in flight nobody else waits, so it never yields: the single-request path is
/// the pre-32b path plus a few uncontended lock operations per step.
///
/// Admission is FIFO (as the pre-32b `engine_mutex_`): a request enters through the admission gate,
/// waits there while `max_active` requests are in flight, and becomes in flight. Exclusive work (model
/// swap, admin, warm-up, idle SSD capture) takes the gate and waits until nothing is in flight, so new
/// requests queue behind it in arrival order (ticket 31 swap drain).
///
/// Policy when several requests want the turn (spec 32, section 3.1 + v1.9/v2.0 S2):
///  1. Admission and finishing turns first (short: placement / cached-prefix restore; response end).
///  2. First-token TTFT boost (`ttft_first_token_boost`): a request that finished prompt processing
///     and has not yet emitted token 0 gets one decode step before waiting prefills (capped at
///     `max_consecutive_short_prefills` while already-decoding peers wait).
///  3. Short-prompt / piggyback boost: a prefill with at most `short_prompt_tokens` left runs ahead
///     of long prefills (capped at `max_consecutive_short_prefills` while decoders are active).
///  4. Otherwise prefill/vision and decoding share wall time (`prefill_share`, default 50 %),
///     measured only while both kinds of work are waiting.
///  5. Long prefills & vision: finish any in-progress partial prefill chunk (`chunk_sticky`) before
///     switching among non-short prefillers, then shortest remaining first with chunk-granular aging
///     (`aging_skips` chunks for prefills; `vision_aging_skips` chunks for `Work::Vision`).
///  6. Decoders: dynamic batched decode when faster, else virtual-clock fair round-robin keeping the
///     turn for `decode_slice_ms` (`contended_decode_slice_ms` while a prefill waits).
/// Ticket 32d: measured per-step dynamic batching policy (pure host, deterministic, unit-tested).
/// Compares measured solo tokens/ms (and any greedy copy-block hot rate) against measured batched
/// tokens/ms `M / t_batch(M)` for M = 2..12. Never batches M = 1. Periodically re-probes so workload
/// shifts (a 120K row arriving/leaving, coding vs prose) automatically adapt.
class BatchDecodePolicy {
 public:
  static constexpr uint32_t kMaxM = 12u;
  enum class Mode : uint8_t { Solo = 0, Batched = 1, SoloCopy = 2 };
  /// Ticket 04 (v1.7): 3-way wall-clock multi-agent mode (plus transient SoloCopy preemption).
  enum class MultiAgentMode : uint8_t {
    SoloMtp = 0,
    BatchedNoDraft = 1,
    BatchedSpec = 2,
    SoloCopy = 3
  };

  struct Config {
    bool enabled = true;
    double ema_alpha = 0.25;
    double hysteresis = 1.03;               // batch must beat solo * hysteresis (and copy must beat batch * hysteresis)
    double multiagent_hysteresis = 1.05;    // 3-way anti-flap margin across SoloMtp / BatchedNoDraft / BatchedSpec
    double solo_prior_tok_per_ms = 0.028;   // 28 tok/s legacy 2-way prior before first solo measurement
    double batch_prior_tok_per_ms = 0.015;  // legacy 2-way per-row prior before first batch measurement
    // Gate A2 measured priors (verification/v17/A2_multiagent_short.log) for M=2..4, extended
    // with bandwidth-grounded Arrow Lake MoE diminishing-returns priors for M=5..12 (v1.9).
    // Solo MTP K=3: 40.7 tok/s; K=0 M=2/3/4: 40.44 / 49.82 / 55.42 tok/s -> ~125 tok/s at M=12;
    // BatchedSpec M=2/3/4: 43.41 (uniform K=2) / 44.19 / 49.28 tok/s, conservative for M=5..12.
    double solo_mtp_prior_tok_per_ms = 0.0407;
    std::array<double, kMaxM + 1u> nodraft_prior_tok_per_ms = {
        0.0,     0.0,     0.04044, 0.04982, 0.05542, 0.06700, 0.07750,
        0.08720, 0.09610, 0.10430, 0.11180, 0.11870, 0.12500};
    std::array<double, kMaxM + 1u> spec_prior_tok_per_ms = {
        0.0,     0.0,     0.04341, 0.04419, 0.04928, 0.05850, 0.06750,
        0.07580, 0.08350, 0.09060, 0.09710, 0.10300, 0.10850};
    // v3.5 DepthAllocator priors for M = 2..8 (+30%..+37% over BatchedNoDraft when
    // ARCJET_BATCH_SPEC_ALLOCATOR=1 and batched_spec_decode_ready() is active).
    std::array<double, kMaxM + 1u> allocator_spec_prior_tok_per_ms = {
        0.0,     0.0,     0.05540, 0.06676, 0.07315, 0.08777, 0.10075,
        0.11336, 0.12493, 0.09060, 0.09710, 0.10300, 0.10850};
    uint32_t probe_interval = 48u;          // steps while M>=2 before re-probing alternative mode
    uint32_t max_consecutive_copy = 1u;     // fairness bound: at most 1 solo-copy step per batched step
  };

  struct Stats {
    uint64_t batched_steps = 0;
    uint64_t batched_tokens = 0;
    uint64_t solo_steps = 0;
    uint64_t solo_copy_steps = 0;
    double avg_batch_size = 0.0;
    double solo_tok_s = 0.0;
    std::array<double, kMaxM + 1u> batch_tok_s{};  // indexed by M in 2..12
    // Ticket 04 (v1.7): 3-way wall-clock mode EMAs and verify graph replay/rebuild counters.
    MultiAgentMode active_mode = MultiAgentMode::SoloMtp;
    std::array<MultiAgentMode, kMaxM + 1u> mode_by_m{};
    uint64_t batched_nodraft_steps = 0;
    uint64_t batched_spec_steps = 0;
    uint64_t batched_nodraft_tokens = 0;
    uint64_t batched_spec_tokens = 0;
    uint64_t verify_replays = 0;
    uint64_t verify_rebuilds = 0;
    std::array<double, kMaxM + 1u> nodraft_tok_s{};
    std::array<double, kMaxM + 1u> spec_tok_s{};
  };

  BatchDecodePolicy() = default;
  explicit BatchDecodePolicy(Config cfg) noexcept : cfg_(cfg) {}

  void set_enabled(bool e) noexcept { cfg_.enabled = e; }
  bool enabled() const noexcept { return cfg_.enabled; }
  void set_batched_spec_ready(bool ready) noexcept {
    has_batched_spec_ready_override_ = true;
    batched_spec_ready_override_ = ready;
  }
  void clear_batched_spec_ready_override() noexcept { has_batched_spec_ready_override_ = false; }

  /// Decide mode for `M` ready decoders. `best_copy_hot_rate` is the highest expected solo
  /// copy-block throughput (tokens/ms) among greedy ready decoders (0.0 if none).
  Mode choose(uint32_t M, double best_copy_hot_rate = 0.0) const noexcept;

  /// Ticket 04 (v1.7): 3-way wall-clock policy among {SoloMtp, BatchedNoDraft, BatchedSpec}
  /// (plus transient SoloCopy preemption) using Gate A2 priors until measured online via EMA,
  /// with hysteresis to eliminate oscillation.
  MultiAgentMode choose_multiagent(uint32_t M,
                                   double best_copy_hot_rate = 0.0,
                                   bool has_strong_lookup = false) const noexcept;

  /// Record a completed solo step (only updates the EMA when `wall_ms >= 2.0` so 0ms host drains
  /// of buffered MTP tokens do not distort throughput). When `burst_complete == true`,
  /// `emitted_tokens` already accounts for the full speculative burst (`1 + bonus`) upfront, so the
  /// window flushes and closes immediately without double-counting subsequent `< 2 ms` drains.
  void observe_solo(uint32_t emitted_tokens,
                    double wall_ms,
                    uint32_t contended_M = 1u,
                    bool burst_complete = false) noexcept;
  void observe_solo_copy(uint32_t emitted_tokens, double wall_ms) noexcept;
  void observe_batch(uint32_t M, double wall_ms, uint32_t total_emitted_tokens = 0u) noexcept;
  /// Ticket 04 (v1.7): record a completed GPU batch step for an explicit mode (`BatchedNoDraft`
  /// or `BatchedSpec`) plus optional verify-graph replay/rebuild telemetry.
  void observe_batch_mode(MultiAgentMode mode,
                          uint32_t M,
                          double wall_ms,
                          uint32_t total_emitted_tokens = 0u,
                          bool verify_replayed = false,
                          bool verify_rebuilt = false) noexcept;
  /// Reset measured EMAs and probe state (e.g. after a model swap), preserving Config and
  /// cumulative step counters.
  void reset_ema() noexcept;
  /// Reset only the solo EMA/window (model swap): measured batch EMAs stay valid.
  void reset_solo_ema() noexcept;
  /// Finalize an open solo burst window (e.g. when the last request leaves).
  void flush_solo_window() noexcept;

  Stats stats() const noexcept;

 private:
  bool allocator_spec_active_() const noexcept;
  void finalize_solo_window_() noexcept;
  double effective_solo_rate_() const noexcept;
  double effective_solo_rate_for_m_(uint32_t idx) const noexcept;
  double effective_nodraft_rate_(uint32_t idx) const noexcept;
  double effective_spec_rate_(uint32_t idx) const noexcept;
  double rate_of_mode_(uint32_t idx, MultiAgentMode m) const noexcept;
  void maybe_promote_incumbent_(uint32_t idx, MultiAgentMode mode) noexcept;
  Config cfg_{};
  bool has_batched_spec_ready_override_ = false;
  bool batched_spec_ready_override_ = false;
  double solo_tok_per_ms_ = 0.0;
  uint64_t solo_ema_samples_ = 0;
  double contended_solo_tok_per_ms_ = 0.0;
  uint64_t contended_solo_ema_samples_ = 0;
  uint32_t solo_win_tokens_ = 0;
  double solo_win_ms_ = 0.0;
  uint32_t solo_win_contended_M_ = 1u;
  std::array<double, kMaxM + 1u> batch_tok_per_ms_{};
  std::array<uint64_t, kMaxM + 1u> batch_ema_samples_{};
  std::array<double, kMaxM + 1u> nodraft_tok_per_ms_{};
  std::array<uint64_t, kMaxM + 1u> nodraft_ema_samples_{};
  std::array<double, kMaxM + 1u> spec_tok_per_ms_{};
  std::array<uint64_t, kMaxM + 1u> spec_ema_samples_{};
  std::array<uint32_t, kMaxM + 1u> steps_since_probe_{};
  std::array<uint32_t, kMaxM + 1u> steps_since_spec_probe_{};
  std::array<uint32_t, kMaxM + 1u> steps_since_nodraft_probe_{};
  std::array<MultiAgentMode, kMaxM + 1u> incumbent_mode_{};
  std::array<bool, kMaxM + 1u> incumbent_set_{};
  MultiAgentMode last_active_mode_ = MultiAgentMode::SoloMtp;
  uint32_t consecutive_copy_ = 0;
  uint64_t batched_steps_ = 0;
  uint64_t batched_nodraft_steps_ = 0;
  uint64_t batched_spec_steps_ = 0;
  uint64_t batched_rows_ = 0;
  uint64_t batched_tokens_ = 0;
  uint64_t batched_nodraft_tokens_ = 0;
  uint64_t batched_spec_tokens_ = 0;
  uint64_t verify_replays_ = 0;
  uint64_t verify_rebuilds_ = 0;
  uint64_t solo_steps_ = 0;
  uint64_t solo_copy_steps_ = 0;
};

class EngineScheduler {
 public:
  struct Config {
    uint32_t max_active = 12u;
    uint32_t max_batch = 12u;
    bool batch_enabled = true;
    uint32_t batch_coalesce_ms = 2u;  // max wait for sibling decoders to arrive at the rendezvous
    double prefill_share = 0.5;
    uint32_t short_prompt_tokens = 2048u;
    uint32_t decode_slice_ms = 400u;
    uint32_t contended_decode_slice_ms = 80u;       // v1.9: tighter decode slice when a prefill waits
    uint32_t contended_prefill_chunk_tokens = 512u; // v1.9: micro-chunk cap when >= 2 decoders wait
    uint32_t piggyback_prefill_max_tokens = 64u;    // v1.9: immediate zero-debt boost for tiny warm-cache turns
    uint32_t max_consecutive_short_prefills = 2u;   // v1.9: burst cap before waiting decoders step
    uint32_t aging_skips = 8u;                      // v2.0 S2: chunk-granular aging threshold (ARCJET_SCHED_AGING_SKIPS)
    bool chunk_sticky = true;                       // v2.0 S2: finish partial prefill chunk before switching non-short prefillers (ARCJET_SCHED_CHUNK_STICKY)
    bool ttft_first_token_boost = true;             // v2.0 S2: emit token 0 after prefill before yielding to next prefill (ARCJET_SCHED_TTFT_BOOST)
    uint32_t max_chunk_slices = 8u;                 // v2.0 S2: max same-remaining slices treated as one chunk
    /// V07: how long one turn of picture encoding lasts while anybody else waits for the engine.
    /// Asked after every launch (50 to 80 ms each). A writer gives the turn away after every burst, so
    /// anything longer than one launch would take more than half of the engine from it.
    uint32_t vision_slice_ms = 40u;
    uint32_t vision_aging_skips = 1u;  ///< v2.0 S2: completed prefill chunks before waiting Vision ages in
    uint32_t picture_short_tokens = 256u;  ///< see `mark_picture_prompt`
    /// Cap of the prefill/decode time debt (a long stretch of one kind does not buy the other a burst).
    uint32_t max_debt_ms = 10000u;
    // Ticket 04 (v1.7): multi-agent fairness guard thresholds.
    double fairness_copy_suppress_ratio = 0.75;  // suppress SoloCopy when slowest/fastest < ratio
    double fairness_yield_ratio = 0.78;          // proactive solo fairness yield / lag threshold
    uint32_t fairness_min_steps = 2u;            // overlap decode steps before measuring fairness
    double fairness_min_window_ms = 100.0;       // overlap ms floor if a peer receives 0 steps
  };
  /// `Vision` (V07) is picture encoding: it takes turns like a long prompt read, in slices of
  /// `vision_slice_ms`, and never gets two slices in a row while somebody else waits.
  enum class Work : uint8_t { Admit = 0, Prefill = 1, Decode = 2, Finish = 3, Vision = 4 };

  struct Stats {
    uint32_t active = 0;       // requests in flight
    uint32_t queued = 0;       // requests waiting for admission (incl. waiting for room)
    uint32_t waiting_turn = 0; // requests in flight waiting for the turn
    uint64_t turns = 0;        // turns granted
    uint64_t switches = 0;     // turns handed to another request while the previous holder was still in flight
    uint64_t yields = 0;       // turns given up because another request should run
    double prefill_ms = 0.0;   // long-prefill and picture time while decoders were waiting (share accounting)
    double decode_ms = 0.0;    // decode time while a long prefill was waiting
    double prefill_share = 0.0;
    uint64_t exclusive = 0;    // exclusive sections run (swap, admin, idle work)
    // Ticket 32d / Ticket 04 (v1.7): dynamic 3-way batching & fairness counters
    uint64_t batched_steps = 0;
    uint64_t batched_tokens = 0;
    uint64_t solo_steps = 0;
    uint64_t solo_copy_steps = 0;
    double avg_batch_size = 0.0;
    double policy_solo_tok_s = 0.0;
    std::array<double, BatchDecodePolicy::kMaxM + 1u> policy_batch_tok_s{};
    BatchDecodePolicy::MultiAgentMode policy_mode = BatchDecodePolicy::MultiAgentMode::SoloMtp;
    std::array<BatchDecodePolicy::MultiAgentMode, BatchDecodePolicy::kMaxM + 1u> mode_by_m{};
    uint64_t batched_nodraft_steps = 0;
    uint64_t batched_spec_steps = 0;
    uint64_t batched_nodraft_tokens = 0;
    uint64_t batched_spec_tokens = 0;
    std::array<double, BatchDecodePolicy::kMaxM + 1u> policy_nodraft_tok_s{};
    std::array<double, BatchDecodePolicy::kMaxM + 1u> policy_spec_tok_s{};
    uint64_t batch_verify_replays = 0;
    uint64_t batch_verify_rebuilds = 0;
    double fairness_ratio = 1.0;
    uint64_t fairness_interventions = 0;
  };

  using Clock = std::chrono::steady_clock;
  /// Called every tick while a request waits (admission, the turn, room). Return false to give up
  /// (the client disconnected); keepalive frames may be sent from here.
  using Tick = std::function<bool()>;

  explicit EngineScheduler(Config cfg);
  EngineScheduler(const EngineScheduler&) = delete;
  EngineScheduler& operator=(const EngineScheduler&) = delete;

  /// V07: this request's prompt has pictures. Reading them takes several times longer per token (no
  /// "short" remainder of 2,048 tokens then runs in one go: that was a pause of 4.7 s for a chat next
  /// to it), so only up to `picture_short_tokens` count as short, and its chunks are the contended
  /// size as soon as one other request writes.
  void mark_picture_prompt(uint64_t id);
  void set_max_active(uint32_t n);
  void set_max_batch(uint32_t m);
  void set_batch_enabled(bool enabled);
  void set_batched_spec_ready(bool ready);
  /// Reset the batching policy's measured EMAs (called after a model swap).
  void reset_policy();
  /// Model-swap variant: reset the solo EMA/probe state but preserve measured batch EMAs.
  void reset_policy_preserving_batch();
  /// A copy taken under the lock (`set_max_active` may change it from another thread).
  Config config() const;
  uint32_t active_count() const;
  /// v1.9: dynamic prefill chunk cap — returns `min(default_chunk, contended_prefill_chunk_tokens)`
  /// when >= 2 decoders are waiting, and `default_chunk` when solo or uncontended.
  uint32_t recommended_prefill_chunk(uint32_t default_chunk) const noexcept;
  /// v1.9: returns true iff a prefill with `remaining` tokens qualifies for immediate
  /// short-prompt/piggyback boost and has not hit `max_consecutive_short_prefills` while decoders wait.
  bool short_prefill_boost(uint32_t remaining) const noexcept;

  // ---- Exclusive access (BasicLockable: usable with std::lock_guard) ----
  /// Takes the admission gate (FIFO), waits until no request is in flight, then holds the turn.
  void lock();
  void unlock();
  /// Only when nothing is in flight, nobody queues at the gate and the turn is free (idle work).
  bool try_lock();

  // ---- Requests ----
  /// Admission gate (FIFO). Blocks; afterwards the caller holds the gate and must call either `enter`
  /// (become in flight) or `leave_gate` (give up). While holding the gate it may drain the engine
  /// (`drain_locked`) and run exclusive work, e.g. a model swap the request needs.
  void enter_gate() { gate_.lock(); }
  void leave_gate() { gate_.unlock(); }
  /// Gate held: wait until fewer than `max_active` requests are in flight. False = gave up.
  bool wait_for_capacity(const Tick& tick, std::chrono::milliseconds every);
  /// Gate held: wait until nothing is in flight, then hold the turn exclusively (call `end_drain`).
  void drain_locked();
  void end_drain();
  /// Gate held: become in flight (releases the gate). Returns the request id (never 0).
  uint64_t enter();
  /// The request is over (after its last turn was released or never taken).
  void leave(uint64_t id);

  /// Wait for the turn. `remaining` = prefill tokens still to read (Prefill only). False = gave up.
  bool acquire(uint64_t id, Work w, uint32_t remaining, const Tick& tick, std::chrono::milliseconds every);
  /// Holder: what it is about to do next (e.g. its prefill ended: Decode).
  void note(uint64_t id, Work w, uint32_t remaining);
  /// Holder: should it give the turn to another request now? (Call between chunks / steps.)
  bool should_yield(uint64_t id);
  void release(uint64_t id);
  /// Holder of `id` (0 = nobody). Diagnostics / tests.
  uint64_t holder() const;

  // ---- Ticket 32c/32d: batched decode rendezvous & dynamic policy ----
  enum class DecodeRole : uint8_t {
    Cancelled = 0,
    Solo = 1,          // caller holds the turn and runs engine->decode_step()
    SoloCopy = 2,      // caller holds the turn for a greedy copy-block step
    BatchLeader = 3,   // caller holds the turn and runs engine->decode_batch() for `batch_items`
    BatchFollower = 4  // another thread already ran this row; `follower_result` holds the token
  };
  struct DecodeGrant {
    DecodeRole role = DecodeRole::Cancelled;
    BatchDecodePolicy::MultiAgentMode policy_mode = BatchDecodePolicy::MultiAgentMode::SoloMtp;
    bool allow_speculation = true;
    bool holding_turn = false;  // true for Solo / SoloCopy / BatchLeader
    uint32_t contended_decoders = 1u;
    std::vector<InferenceEngine::BatchDecodeItem> batch_items;
    Result<uint32_t> follower_result = Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "unset");
    std::vector<uint32_t> follower_burst_tokens;
    double follower_next_copy_rate = 0.0;
  };
  /// Enter or continue a decode step. For a single active request, returns `Solo` immediately with
  /// zero rendezvous wait. When >= 2 decoders are active and the measured policy prefers batching,
  /// one decoder becomes `BatchLeader` (claiming up to `max_batch` decoders) and the rest wait as
  /// `BatchFollower`s and receive their token from `finish_batch()`.
  DecodeGrant decode_step_acquire(uint64_t id,
                                  const GenerationRequest* req,
                                  double copy_hot_rate,
                                  const Tick& tick,
                                  std::chrono::milliseconds every);
  /// Called by `BatchLeader` after `engine->decode_batch()` finishes: delivers results to all
  /// followers and updates the measured policy EMA. Retains `holder_` across consecutive batched
  /// decode steps until higher-priority work / yield / batch membership change occurs.
  /// Returns `true` iff `leader_id` still holds the turn after returning.
  bool finish_batch(uint64_t leader_id,
                    const InferenceEngine::BatchDecodeItem* items,
                    const InferenceEngine::BatchDecodeResult* results,
                    const double* next_copy_rates,
                    uint32_t count,
                    double wall_ms);
  /// Record a solo decode step's timing into the dynamic policy.
  void observe_solo_decode(uint32_t emitted_tokens,
                           double wall_ms,
                           bool is_copy,
                           uint32_t contended_decoders);

  /// Requests that have left so far (read before releasing the turn, then `wait_for_leave(since)`).
  uint64_t leave_count() const;
  /// UNAVAILABLE from the engine (no rows while others run): wait until a request leaves after `since`.
  /// False = gave up.
  bool wait_for_leave(uint64_t since, const Tick& tick, std::chrono::milliseconds every);

  Stats stats() const;

 private:
  struct Seq {
    Work work = Work::Admit;
    uint32_t remaining = 0;
    bool pictures = false;      // V07: see `mark_picture_prompt`
    bool waiting = false;
    uint64_t arrival = 0;       // order of entry
    uint64_t wait_since = 0;    // order in which it started waiting for the turn
    uint32_t skips = 0;         // prefill turns given to other prefills while it waited
    Clock::time_point last_served{};
    // Ticket 32d / Ticket 04: decode rendezvous & fairness state
    const GenerationRequest* batch_req = nullptr;
    double copy_hot_rate = 0.0;
    uint64_t decode_tokens_served = 0;
    double fair_vtime_tokens = 0.0;
    uint64_t overlap_tokens = 0;
    uint32_t overlap_steps = 0;
    Clock::time_point decode_start{};
    Clock::time_point overlap_start{};
    bool decode_started = false;
    bool batch_ready = false;    // waiting in decode_step_acquire and eligible to be claimed
    bool batch_claimed = false;  // claimed by a BatchLeader currently executing on GPU
    bool batch_done = false;     // BatchLeader wrote `batch_result`
    bool counted_short_prefill = false;  // v1.9: counted once per short-prefill request against burst cap
    // v2.0 S2: chunk-boundary prefill tracking & first-token TTFT convoy breaker
    uint32_t chunk_anchor_rem = 0;
    uint32_t slices_in_chunk = 0;
    bool in_prefill_chunk = false;
    bool mid_chunk = false;
    bool chunk_aged = false;
    bool ran_prompt = false;
    bool ttft_pending = false;
    Result<uint32_t> batch_result = Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "unset");
    std::vector<uint32_t> batch_burst_tokens;
  };
  uint32_t count_decoders_locked() const noexcept;
  uint32_t count_other_decoders_locked(uint64_t exclude_id) const noexcept;
  bool has_other_regular_decoder_locked(uint64_t exclude_id) const noexcept;
  void expire_ttft_pending_if_sliced_locked(uint64_t id, Clock::time_point now) noexcept;
  uint32_t count_batch_ready_locked(uint64_t exclude_id) const noexcept;
  bool higher_priority_waiting_locked(uint64_t self_id, Clock::time_point now) const;
  void maybe_count_short_prefill_locked(Seq& s) noexcept;
  void reset_prefill_chunk_locked(Seq& s) noexcept;
  void on_work_transition_locked(Seq& s, Work new_work, uint32_t remaining, bool from_note) noexcept;
  void age_waiting_long_work_locked(uint64_t holder_id, Seq& holder_seq) noexcept;
  void start_decode_locked(uint64_t id, Clock::time_point now) noexcept;
  void record_seq_decode_step_locked(Seq& s,
                                     Clock::time_point now,
                                     uint32_t emitted,
                                     bool count_step,
                                     const double* next_copy_rate) noexcept;
  double find_best_copy_locked(uint64_t self_id,
                               bool include_self,
                               uint64_t lagging_id,
                               uint64_t* out_id = nullptr) const noexcept;
  void update_fairness_locked(Clock::time_point now,
                              uint64_t* out_lagging_id = nullptr,
                              double* out_min_vtime = nullptr) const noexcept;
  bool is_short_remaining(uint32_t remaining) const noexcept {
    return remaining <= cfg_.short_prompt_tokens ||
           (cfg_.piggyback_prefill_max_tokens > 0u &&
            remaining <= cfg_.piggyback_prefill_max_tokens);
  }
  /// Work that shares wall time with writing: reading a prompt or encoding a picture.
  static constexpr bool is_long_work(Work w) noexcept {
    return w == Work::Prefill || w == Work::Vision;
  }
  bool is_short(const Seq& s) const noexcept {
    return s.work == Work::Prefill && is_short_remaining(s.remaining) &&
           (!s.pictures || s.remaining <= cfg_.picture_short_tokens);
  }
  bool short_prefill_capped_locked(bool any_decoder_present) const noexcept {
    return any_decoder_present &&
           consecutive_short_prefills_ >= cfg_.max_consecutive_short_prefills;
  }
  /// The request that should run now among the waiting ones plus (if `with_holder`) the holder.
  uint64_t pick_locked(bool with_holder, Clock::time_point now) const;
  void account_locked(Clock::time_point now);
  void grant_locked(uint64_t id, Clock::time_point now);
  void wake_locked();

  Config cfg_;
  FifoMutex gate_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::map<uint64_t, Seq> seqs_;  // requests in flight
  uint64_t next_id_ = 1;
  uint64_t next_wait_ = 1;
  uint64_t holder_ = 0;           // 0 = free
  uint64_t last_holder_ = 0;
  bool exclusive_ = false;        // turn held by exclusive work
  uint32_t gate_waiters_ = 0;     // requests at the gate waiting for capacity
  Clock::time_point turn_start_{};
  Clock::time_point slice_start_{};  // when the holder started decoding in this turn
  Work turn_work_ = Work::Admit;
  bool turn_short_ = false;
  bool turn_did_decode_ = false;  // v1.9: true only once real decode progress occurred on this turn
  bool turn_ttft_boost_ = false;  // v2.0 S2: true when this decode turn started under ttft_pending boost
  uint64_t leaves_ = 0;
  double prefill_ms_ = 0.0;
  double decode_ms_ = 0.0;
  uint32_t consecutive_short_prefills_ = 0u;
  uint32_t consecutive_ttft_boosts_ = 0u;
  BatchDecodePolicy policy_{};
  BatchDecodePolicy::MultiAgentMode active_batch_mode_ =
      BatchDecodePolicy::MultiAgentMode::BatchedNoDraft;
  std::vector<uint64_t> last_batch_members_;
  mutable double last_fairness_ratio_ = 1.0;
  Stats st_{};
};

}  // namespace arcjet::server
