#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "arcjet/engine_iface.h"
#include "vision_rows.h"

namespace arcjet::server {

/// Deterministic `InferenceEngine` implementation for standalone tests and `--mock` mode.
class MockInferenceEngine : public InferenceEngine {
 public:
  MockInferenceEngine();

  void set_scripted_tokens(std::vector<uint32_t> tokens);
  /// Ticket 24: one scripted answer per request (the n-th prefill replays turn n; the last turn
  /// repeats). Lets a real client run a multi-turn tool loop against `arcjet-server --mock-script`.
  void set_scripted_turns(std::vector<std::vector<uint32_t>> turns);
  void set_step_delay_ms(uint32_t delay_ms) { step_delay_ms_.store(delay_ms); }
  /// Ticket 24 test hook: `decode_step` returns an error once this request has produced `n` tokens
  /// (0 = never fail). Models an engine that runs out of room mid-generation.
  void set_fail_decode_after(uint32_t n) { fail_decode_after_.store(n); }
  /// Ticket 24 test hook: `prefill` / `prefill_cached` sleep this long (models a long prefill).
  void set_prefill_delay_ms(uint32_t delay_ms) { prefill_delay_ms_.store(delay_ms); }
  /// Ticket 24 test hooks: `hold_prefill()` makes every later `prefill` / `prefill_cached` block until
  /// `release_prefill()` (bounded at 60 s so a broken test cannot hang the suite). Lets a test read the
  /// bytes a client receives WHILE the engine is busy, without guessing how fast the machine is.
  void hold_prefill();
  void release_prefill();
  /// Ticket 24 test hook: `prefill` / `prefill_cached` return an error (after any hold / delay).
  void set_fail_prefill(bool fail) { fail_prefill_.store(fail); }
  void set_mock_lookup_stats(bool enabled,
                             uint64_t proposals,
                             uint64_t accepted,
                             uint64_t steps,
                             uint64_t total_steps,
                             uint64_t index_bytes,
                             double work_ms);

  Result<void> load(const LoadOptions& opts) override;
  Result<void> validate_model(const LoadOptions& opts) override;
  Result<void> unload() override;
  Result<void> prefill(const std::vector<uint32_t>& tokens) override;
  Result<void> prefill_cached(const std::vector<uint32_t>& tokens,
                              const std::vector<uint32_t>& checkpoint_hints) override;
  /// V07: takes pictures and checks them against the prompt the way the real engine does.
  std::string picture_refusal() const override;
  Result<void> set_next_request_vision(const vision::VisionInput& pictures) override;
  Result<uint32_t> decode_step(const GenerationRequest& req) override;
  void on_request_complete() override;
  void reset() override;
  EngineStats stats() const override;

  // --- Ticket 31: model switching, test knobs and observations -------------------------------
  /// What the engine answers while `model_path` is loaded (instead of the default script).
  void set_scripted_tokens_for_model(const std::string& model_path, std::vector<uint32_t> tokens);
  /// `load()` / `validate_model()` of this path fail (a missing, truncated or out-of-memory model).
  void fail_load_for_path(const std::string& model_path) {
    std::lock_guard<std::mutex> lk(mu_);
    fail_load_paths_.insert(model_path);
  }
  void fail_validate_for_path(const std::string& model_path) {
    std::lock_guard<std::mutex> lk(mu_);
    fail_validate_paths_.insert(model_path);
  }
  void clear_failures() {
    std::lock_guard<std::mutex> lk(mu_);
    fail_load_paths_.clear();
    fail_validate_paths_.clear();
  }
  /// Wall time `load()` / `unload()` take (a real swap takes tens of seconds).
  void set_load_delay_ms(uint32_t ms) { load_delay_ms_.store(ms); }
  void set_unload_delay_ms(uint32_t ms) { unload_delay_ms_.store(ms); }
  /// Fake device footprint reported while a model is loaded (0 after `unload()`).
  void set_mock_resident_bytes(uint64_t bytes) { resident_bytes_.store(bytes); }

  std::string loaded_model_path() const;
  bool is_loaded() const;
  uint64_t load_calls() const noexcept { return load_calls_.load(); }
  uint64_t unload_calls() const noexcept { return unload_calls_.load(); }
  /// `load()` called while a model was still loaded (the server must unload first).
  uint64_t load_while_loaded_violations() const noexcept { return load_while_loaded_.load(); }
  /// `unload()` / `load()` / a second prefill while a request was still in flight (before
  /// `on_request_complete()` or `reset()`): the server must drain the request first.
  uint64_t overlap_violations() const noexcept { return overlap_violations_.load(); }
  /// prefill/decode asked of an engine with no model loaded.
  uint64_t served_while_unloaded() const noexcept { return served_while_unloaded_.load(); }
  /// Ordered log: "validate:<path>", "unload", "load:<path>", "reset", "prefill", "complete".
  std::vector<std::string> events() const;
  void clear_events();
  /// Mock SSD tier (off by default): after a request completes, its prompt is remembered under the
  /// loaded model's path (its identity) and survives `unload()`/`load()`, like the real tier. A later
  /// prompt only ever reuses entries of the SAME model path, never another model's.
  void set_mock_ssd_tier(bool enabled) {
    std::lock_guard<std::mutex> lk(mu_);
    ssd_tier_enabled_ = enabled;
  }
  /// Length of the prompt the mock SSD tier remembers for `model_path` (0 = none).
  uint64_t ssd_prompt_tokens_for_model(const std::string& model_path) const;

  /// V07: make `picture_refusal()` answer `why` (empty = pictures are fine again).
  void set_picture_refusal(std::string why);
  /// The pictures the last prefill used (empty after a text request).
  vision::VisionInput last_vision() const;
  /// The checkpoint hints of the last prefill.
  std::vector<uint32_t> last_checkpoint_hints() const;
  /// `set_next_request_vision` calls so far; a text request must never add one.
  uint64_t vision_calls() const noexcept { return vision_calls_.load(); }

  uint64_t decode_calls() const noexcept { return decode_calls_.load(); }
  uint64_t prefill_calls() const noexcept { return prefill_calls_.load(); }
  uint64_t grammar_redraws() const noexcept { return grammar_redraws_; }
  float last_min_p() const noexcept { return last_min_p_.load(); }
  std::vector<uint32_t> last_prompt_tokens() const;

 private:
  mutable std::mutex mu_;
  std::vector<uint32_t> scripted_tokens_;
  std::vector<std::vector<uint32_t>> scripted_turns_;
  size_t prefills_seen_ = 0;
  void select_scripted_turn_locked();
  std::vector<uint32_t> last_prompt_;
  std::vector<uint32_t> last_hints_;
  vision::VisionInput next_vision_;
  vision::VisionInput last_vision_;
  std::string picture_refusal_;
  std::atomic<uint64_t> vision_calls_{0};
  /// Consumes `next_vision_`; an error when the pictures do not fit `tokens`.
  Result<void> take_vision(const std::vector<uint32_t>& tokens);
  size_t cursor_ = 0;
  uint64_t prompt_tokens_ = 0;
  uint64_t cached_prompt_tokens_ = 0;
  uint64_t completion_tokens_ = 0;
  uint64_t grammar_redraws_ = 0;  // ticket 19: tokens refused by the guard and redrawn
  std::atomic<uint64_t> decode_calls_{0};
  std::atomic<uint64_t> prefill_calls_{0};
  std::atomic<float> last_min_p_{0.0f};
  std::atomic<uint32_t> step_delay_ms_{0};
  std::atomic<uint32_t> fail_decode_after_{0};
  std::atomic<uint32_t> prefill_delay_ms_{0};
  std::atomic<bool> fail_prefill_{false};
  std::mutex gate_mu_;
  std::condition_variable gate_cv_;
  bool prefill_held_ = false;  // guarded by gate_mu_
  /// Blocks while a hold is active, sleeps the configured delay, then reports a forced failure.
  Result<void> prefill_gate();
  bool loaded_ = true;
  bool preloaded_ = true;  // constructed "already loaded" (tests never call load()); first load() is allowed
  bool request_active_ = false;
  std::string loaded_path_;
  std::map<std::string, std::vector<uint32_t>> model_scripts_;
  bool ssd_tier_enabled_ = false;
  std::set<std::string> fail_load_paths_;
  std::set<std::string> fail_validate_paths_;
  // Mock SSD tier: last prompt completed under each model (keyed by model path = its identity).
  std::map<std::string, std::vector<uint32_t>> ssd_store_;
  std::vector<std::string> events_;
  std::atomic<uint32_t> load_delay_ms_{0};
  std::atomic<uint32_t> unload_delay_ms_{0};
  std::atomic<uint64_t> resident_bytes_{1024ULL * 1024ULL * 1024ULL};
  std::atomic<uint64_t> load_calls_{0};
  std::atomic<uint64_t> unload_calls_{0};
  std::atomic<uint64_t> load_while_loaded_{0};
  std::atomic<uint64_t> overlap_violations_{0};
  std::atomic<uint64_t> served_while_unloaded_{0};
  bool mock_lookup_enabled_ = false;
  uint64_t mock_lookup_proposals_ = 0;
  uint64_t mock_lookup_accepted_ = 0;
  uint64_t mock_lookup_steps_ = 0;
  uint64_t mock_lookup_total_steps_ = 0;
  uint64_t mock_lookup_index_bytes_ = 0;
  double mock_lookup_work_ms_ = 0.0;
};

}  // namespace arcjet::server
