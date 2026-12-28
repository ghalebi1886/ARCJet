#include "mock_engine.h"

#include <algorithm>
#include <chrono>
#include <thread>
#include <utility>

#include "tokenizer.h"

namespace arcjet::server {

MockInferenceEngine::MockInferenceEngine() {
  // Default canned response when started with `arcjet-server --mock`
  auto tok = BpeTokenizer::create_qwen4_byte_fallback();
  scripted_tokens_ = tok.encode(
      "Mock reasoning step.</think>Hello from ARCJet mock engine!",
      /*parse_special=*/true);
  scripted_tokens_.push_back(Qwen4Config::im_end_token_id);
}

void MockInferenceEngine::set_scripted_tokens(std::vector<uint32_t> tokens) {
  std::lock_guard<std::mutex> lk(mu_);
  scripted_tokens_ = std::move(tokens);
  cursor_ = 0;
}

void MockInferenceEngine::set_scripted_turns(std::vector<std::vector<uint32_t>> turns) {
  std::lock_guard<std::mutex> lk(mu_);
  scripted_turns_ = std::move(turns);
  prefills_seen_ = 0;
  if (!scripted_turns_.empty()) scripted_tokens_ = scripted_turns_.front();
  cursor_ = 0;
}

void MockInferenceEngine::set_mock_lookup_stats(bool enabled,
                                                uint64_t proposals,
                                                uint64_t accepted,
                                                uint64_t steps,
                                                uint64_t total_steps,
                                                uint64_t index_bytes,
                                                double work_ms) {
  std::lock_guard<std::mutex> lk(mu_);
  mock_lookup_enabled_ = enabled;
  mock_lookup_proposals_ = proposals;
  mock_lookup_accepted_ = accepted;
  mock_lookup_steps_ = steps;
  mock_lookup_total_steps_ = total_steps;
  mock_lookup_index_bytes_ = index_bytes;
  mock_lookup_work_ms_ = work_ms;
}

namespace {
constexpr size_t kMaxMockEvents = 100000;
}  // namespace

void MockInferenceEngine::set_scripted_tokens_for_model(const std::string& model_path,
                                                        std::vector<uint32_t> tokens) {
  std::lock_guard<std::mutex> lk(mu_);
  model_scripts_[model_path] = std::move(tokens);
}

Result<void> MockInferenceEngine::validate_model(const LoadOptions& opts) {
  std::lock_guard<std::mutex> lk(mu_);
  if (events_.size() < kMaxMockEvents) events_.push_back("validate:" + opts.model_path);
  if (fail_validate_paths_.count(opts.model_path) != 0) {
    return Result<void>::Err(ErrorCode::IO_ERROR,
                             "mock: cannot read model file " + opts.model_path);
  }
  return Result<void>::Ok();
}

Result<void> MockInferenceEngine::load(const LoadOptions& opts) {
  const uint32_t delay = load_delay_ms_.load();
  if (delay > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay));
  std::lock_guard<std::mutex> lk(mu_);
  if (loaded_ && !preloaded_) {
    // A real engine would double its footprint here (and the NAS has no room for that).
    load_while_loaded_.fetch_add(1);
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "mock: load() while a model is loaded; unload() first");
  }
  if (request_active_) overlap_violations_.fetch_add(1);
  if (events_.size() < kMaxMockEvents) events_.push_back("load:" + opts.model_path);
  if (fail_load_paths_.count(opts.model_path) != 0) {
    loaded_ = false;
    preloaded_ = false;
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                             "mock: cannot load model " + opts.model_path);
  }
  loaded_ = true;
  preloaded_ = false;
  request_active_ = false;
  loaded_path_ = opts.model_path;
  last_prompt_.clear();
  cached_prompt_tokens_ = 0;
  cursor_ = 0;
  load_calls_.fetch_add(1);
  return Result<void>::Ok();
}

Result<void> MockInferenceEngine::unload() {
  const uint32_t delay = unload_delay_ms_.load();
  if (delay > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay));
  std::lock_guard<std::mutex> lk(mu_);
  if (request_active_) overlap_violations_.fetch_add(1);
  if (events_.size() < kMaxMockEvents) events_.push_back("unload");
  loaded_ = false;
  preloaded_ = false;
  request_active_ = false;
  loaded_path_.clear();
  // Everything that lived in RAM goes with the model; only the mock "SSD tier" survives.
  last_prompt_.clear();
  prompt_tokens_ = 0;
  cached_prompt_tokens_ = 0;
  completion_tokens_ = 0;
  grammar_redraws_ = 0;
  cursor_ = 0;
  unload_calls_.fetch_add(1);
  return Result<void>::Ok();
}

std::string MockInferenceEngine::loaded_model_path() const {
  std::lock_guard<std::mutex> lk(mu_);
  return loaded_path_;
}

bool MockInferenceEngine::is_loaded() const {
  std::lock_guard<std::mutex> lk(mu_);
  return loaded_;
}

std::vector<std::string> MockInferenceEngine::events() const {
  std::lock_guard<std::mutex> lk(mu_);
  return events_;
}

void MockInferenceEngine::clear_events() {
  std::lock_guard<std::mutex> lk(mu_);
  events_.clear();
}

uint64_t MockInferenceEngine::ssd_prompt_tokens_for_model(const std::string& model_path) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = ssd_store_.find(model_path);
  return it == ssd_store_.end() ? 0u : static_cast<uint64_t>(it->second.size());
}

void MockInferenceEngine::on_request_complete() {
  std::lock_guard<std::mutex> lk(mu_);
  if (events_.size() < kMaxMockEvents) events_.push_back("complete");
  request_active_ = false;
  if (ssd_tier_enabled_ && loaded_) ssd_store_[loaded_path_] = last_prompt_;
}

void MockInferenceEngine::hold_prefill() {
  std::lock_guard<std::mutex> lk(gate_mu_);
  prefill_held_ = true;
}

void MockInferenceEngine::release_prefill() {
  {
    std::lock_guard<std::mutex> lk(gate_mu_);
    prefill_held_ = false;
  }
  gate_cv_.notify_all();
}

Result<void> MockInferenceEngine::prefill_gate() {
  {
    std::unique_lock<std::mutex> lk(gate_mu_);
    gate_cv_.wait_for(lk, std::chrono::seconds(60), [this] { return !prefill_held_; });
  }
  if (const uint32_t d = prefill_delay_ms_.load(); d > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(d));
  }
  if (fail_prefill_.load()) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Mock prefill failure");
  }
  return Result<void>::Ok();
}

Result<void> MockInferenceEngine::prefill(const std::vector<uint32_t>& tokens) {
  prefill_calls_.fetch_add(1);
  const Result<void> fits = take_vision(tokens);  // consumed whatever happens next
  if (auto gate = prefill_gate(); !gate.ok()) return gate;
  std::lock_guard<std::mutex> lk(mu_);
  if (!loaded_) {
    served_while_unloaded_.fetch_add(1);
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Engine not loaded");
  }
  if (!fits.ok()) return fits;
  if (request_active_) overlap_violations_.fetch_add(1);
  request_active_ = true;
  if (events_.size() < kMaxMockEvents) events_.push_back("prefill");
  last_prompt_ = tokens;
  prompt_tokens_ = tokens.size();
  cached_prompt_tokens_ = 0;
  completion_tokens_ = 0;
  grammar_redraws_ = 0;
  cursor_ = 0;
  select_scripted_turn_locked();
  return Result<void>::Ok();
}

Result<void> MockInferenceEngine::prefill_cached(
    const std::vector<uint32_t>& tokens,
    const std::vector<uint32_t>& checkpoint_hints) {
  prefill_calls_.fetch_add(1);
  const Result<void> fits = take_vision(tokens);  // consumed whatever happens next
  if (auto gate = prefill_gate(); !gate.ok()) return gate;
  std::lock_guard<std::mutex> lk(mu_);
  if (!loaded_) {
    served_while_unloaded_.fetch_add(1);
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Engine not loaded");
  }
  if (!fits.ok()) return fits;
  last_hints_ = checkpoint_hints;
  if (request_active_) overlap_violations_.fetch_add(1);
  request_active_ = true;
  if (events_.size() < kMaxMockEvents) events_.push_back("prefill");
  auto common_prefix = [&tokens](const std::vector<uint32_t>& have) {
    uint64_t n = 0;
    if (tokens.size() > 1 && !have.empty()) {
      const size_t lim = std::min(tokens.size() - 1, have.size());
      while (n < lim && have[n] == tokens[n]) ++n;
    }
    return n;
  };
  uint64_t lcp = common_prefix(last_prompt_);
  if (ssd_tier_enabled_) {
    // Only this model's own entry can be restored (the real key carries the model identity).
    auto it = ssd_store_.find(loaded_path_);
    if (it != ssd_store_.end()) lcp = std::max(lcp, common_prefix(it->second));
  }
  last_prompt_ = tokens;
  prompt_tokens_ = tokens.size();
  cached_prompt_tokens_ = lcp;
  completion_tokens_ = 0;
  grammar_redraws_ = 0;
  cursor_ = 0;
  select_scripted_turn_locked();
  return Result<void>::Ok();
}

std::vector<uint32_t> MockInferenceEngine::last_checkpoint_hints() const {
  std::lock_guard<std::mutex> lk(mu_);
  return last_hints_;
}

std::string MockInferenceEngine::picture_refusal() const {
  std::lock_guard<std::mutex> lk(mu_);
  return picture_refusal_;
}

void MockInferenceEngine::set_picture_refusal(std::string why) {
  std::lock_guard<std::mutex> lk(mu_);
  picture_refusal_ = std::move(why);
}

vision::VisionInput MockInferenceEngine::last_vision() const {
  std::lock_guard<std::mutex> lk(mu_);
  return last_vision_;
}

Result<void> MockInferenceEngine::set_next_request_vision(const vision::VisionInput& pictures) {
  std::lock_guard<std::mutex> lk(mu_);
  vision_calls_.fetch_add(1);
  next_vision_ = pictures;
  return Result<void>::Ok();
}

Result<void> MockInferenceEngine::take_vision(const std::vector<uint32_t>& tokens) {
  std::lock_guard<std::mutex> lk(mu_);
  last_vision_ = std::exchange(next_vision_, vision::VisionInput{});
  // The real runner plans the whole prompt the same way before it changes any state.
  auto plan = vision::plan_chunk(last_vision_, tokens, 0u, static_cast<uint32_t>(tokens.size()), 4u);
  if (!plan.ok()) return Result<void>::Err(plan.error(), plan.message());
  return Result<void>::Ok();
}

void MockInferenceEngine::select_scripted_turn_locked() {
  if (scripted_turns_.empty()) return;
  const size_t idx = std::min(prefills_seen_, scripted_turns_.size() - 1);
  scripted_tokens_ = scripted_turns_[idx];
  ++prefills_seen_;
}

Result<uint32_t> MockInferenceEngine::decode_step(const GenerationRequest& req) {
  uint32_t delay = step_delay_ms_.load();
  if (delay > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(delay));
  }
  std::lock_guard<std::mutex> lk(mu_);
  decode_calls_.fetch_add(1);
  last_min_p_.store(req.min_p);
  if (!loaded_) {
    served_while_unloaded_.fetch_add(1);
    return Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "Engine not loaded");
  }
  if (const uint32_t limit = fail_decode_after_.load(); limit > 0 && completion_tokens_ >= limit) {
    return Result<uint32_t>::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds allocated context");
  }
  const auto script_it = model_scripts_.find(loaded_path_);
  const std::vector<uint32_t>& script =
      (script_it != model_scripts_.end()) ? script_it->second : scripted_tokens_;
  if (script.empty()) {
    return Result<uint32_t>::Ok(Qwen4Config::im_end_token_id);
  }
  uint32_t token = Qwen4Config::im_end_token_id;
  if (cursor_ < script.size()) {
    token = script[cursor_++];
  }
  // Ticket 19: check-after-sampling, mirroring the engine. The mock has no logits, so a refused
  // token is redrawn from the guard's grammar-forced continuation (else its closing fallback)
  // instead of a masked argmax. `constraint == nullptr` leaves behaviour byte-identical.
  if (arcjet::TokenConstraint* c = req.constraint) {
    if (!c->allows(token)) {
      uint32_t forced[4] = {0u, 0u, 0u, 0u};
      const uint32_t n = c->propose_drafts(forced, 4);
      const uint32_t redraw = (n > 0 && c->allows(forced[0])) ? forced[0] : c->fallback_token();
      if (c->allows(redraw)) {
        token = redraw;
        ++grammar_redraws_;
      }
    }
    c->accept(token);
  }
  ++completion_tokens_;
  return Result<uint32_t>::Ok(token);
}

void MockInferenceEngine::reset() {
  std::lock_guard<std::mutex> lk(mu_);
  if (events_.size() < kMaxMockEvents) events_.push_back("reset");
  request_active_ = false;
  prefills_seen_ = 0;  // the startup warmup prefill must not consume scripted turn 1
  if (!scripted_turns_.empty()) scripted_tokens_ = scripted_turns_.front();
  last_prompt_.clear();
  cached_prompt_tokens_ = 0;
  cursor_ = 0;
  completion_tokens_ = 0;
  grammar_redraws_ = 0;
}

EngineStats MockInferenceEngine::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  EngineStats st;
  st.resident_device_bytes = loaded_ ? resident_bytes_.load() : 0u;
  st.prompt_tokens = prompt_tokens_;
  st.cached_prompt_tokens = cached_prompt_tokens_;
  st.completion_tokens = completion_tokens_;
  st.grammar_redraws = grammar_redraws_;
  st.prompt_lookup_enabled = mock_lookup_enabled_;
  st.lookup_proposals = mock_lookup_proposals_;
  st.lookup_accepted = mock_lookup_accepted_;
  st.lookup_steps = mock_lookup_steps_;
  st.lookup_total_steps = mock_lookup_total_steps_;
  st.lookup_hit_rate =
      (mock_lookup_total_steps_ > 0)
          ? (static_cast<double>(mock_lookup_steps_) / static_cast<double>(mock_lookup_total_steps_))
          : 0.0;
  st.lookup_index_bytes = mock_lookup_index_bytes_;
  st.lookup_work_ms = mock_lookup_work_ms_;
  return st;
}

std::vector<uint32_t> MockInferenceEngine::last_prompt_tokens() const {
  std::lock_guard<std::mutex> lk(mu_);
  return last_prompt_;
}

}  // namespace arcjet::server
