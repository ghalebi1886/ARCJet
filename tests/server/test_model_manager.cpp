// Ticket 31: ModelManager, the swap procedure (validate -> unload -> load -> warm-up, restore on failure).
#include "arcjet/engine_iface.h"
#include "mock_engine.h"
#include "model_manager.h"
#include "model_registry.h"
#include "test_harness.h"

#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifndef ASSERT_FALSE
#define ASSERT_FALSE(cond) ASSERT_TRUE(!(cond))
#endif

using arcjet::ErrorCode;
using arcjet::LoadOptions;
using arcjet::server::MockInferenceEngine;
using arcjet::server::ModelEntry;
using arcjet::server::ModelManager;
using arcjet::server::ModelRegistry;
using arcjet::server::SwapOutcome;

namespace {

const char* kBase = "/models/base.arcjet";
const char* kAbl = "/models/abl.arcjet";
const char* kThird = "/models/third.arcjet";

struct Rig {
  std::shared_ptr<MockInferenceEngine> engine = std::make_shared<MockInferenceEngine>();
  std::unique_ptr<ModelManager> mgr;
  std::atomic<int> warmups{0};
  bool warmup_fails = false;
  uint64_t fake_avail_mib = 20000;

  Rig() {
    LoadOptions boot;
    boot.model_path = kBase;
    boot.engram_path = "/models/engram.bin";
    boot.kv_cache_dir = "/kvcache";
    boot.context_length = 4096;
    // Start-up does what main() does: the engine loads the default model.
    if (!engine->load(boot).ok()) std::abort();
    ModelManager::Config cfg;
    cfg.engine = engine;
    auto reg = ModelRegistry::build("base", kBase, {std::string("abl=") + kAbl},
                                    std::string("third=") + kThird);
    if (!reg.ok()) std::abort();
    cfg.registry = reg.value();
    cfg.base_options = boot;
    cfg.initial_active = "base";
    cfg.warmup = [this]() -> arcjet::Result<void> {
      warmups.fetch_add(1);
      if (warmup_fails) return arcjet::Result<void>::Err(ErrorCode::INTERNAL_ERROR, "warmup boom");
      // Same shape as HttpServer's warm-up: prefill, a decode step, reset.
      auto r = engine->prefill({1, 2, 3});
      if (!r.ok()) return r;
      arcjet::GenerationRequest g;
      auto d = engine->decode_step(g);
      if (!d.ok()) return arcjet::Result<void>::Err(d.error(), d.message());
      engine->reset();
      return arcjet::Result<void>::Ok();
    };
    cfg.mem_available_mib = [this] { return fake_avail_mib; };
    cfg.process_rss_mib = [] { return uint64_t(777); };
    mgr = std::make_unique<ModelManager>(std::move(cfg));
  }

  const ModelEntry& entry(const char* name) { return *mgr->registry().find(name); }
};

}  // namespace

ARCJET_TEST(manager_activating_the_active_model_touches_nothing) {
  Rig rig;
  rig.engine->clear_events();
  SwapOutcome o = rig.mgr->activate(rig.entry("base"));
  ASSERT_TRUE(o.ok);
  ASSERT_FALSE(o.swapped);
  ASSERT_TRUE(rig.engine->events().empty());
  ASSERT_EQ(rig.mgr->status().swap_count, uint64_t(0));
}

ARCJET_TEST(manager_swap_runs_validate_unload_load_warmup_in_that_order) {
  Rig rig;
  rig.engine->clear_events();
  SwapOutcome o = rig.mgr->activate(rig.entry("abl"));
  ASSERT_TRUE(o.ok);
  ASSERT_TRUE(o.swapped);
  ASSERT_EQ(o.from, std::string("base"));
  ASSERT_EQ(o.to, std::string("abl"));
  const auto ev = rig.engine->events();
  ASSERT_TRUE(ev.size() >= 4);
  ASSERT_EQ(ev[0], std::string("validate:") + kAbl);
  ASSERT_EQ(ev[1], std::string("unload"));
  ASSERT_EQ(ev[2], std::string("load:") + kAbl);
  ASSERT_EQ(ev[3], std::string("prefill"));  // the warm-up pass
  ASSERT_EQ(rig.warmups.load(), 1);
  ASSERT_EQ(rig.engine->load_while_loaded_violations(), uint64_t(0));
  ASSERT_EQ(rig.engine->served_while_unloaded(), uint64_t(0));
  ASSERT_EQ(rig.engine->loaded_model_path(), std::string(kAbl));
  const auto st = rig.mgr->status();
  ASSERT_EQ(st.active, std::string("abl"));
  ASSERT_TRUE(st.loaded);
  ASSERT_FALSE(st.swapping);
  ASSERT_EQ(st.swap_count, uint64_t(1));
  ASSERT_TRUE(st.has_last_swap);
  ASSERT_TRUE(st.last_swap.total_ms >= 0.0);
}

ARCJET_TEST(manager_reloads_with_the_engine_options_of_the_default_model_only_path_changes) {
  Rig rig;
  ASSERT_TRUE(rig.mgr->activate(rig.entry("abl")).ok);
  const LoadOptions& used = rig.mgr->last_load_options();
  ASSERT_EQ(used.model_path, std::string(kAbl));
  ASSERT_EQ(used.engram_path, std::string("/models/engram.bin"));
  ASSERT_EQ(used.kv_cache_dir, std::string("/kvcache"));
  ASSERT_EQ(used.context_length, uint32_t(4096));
}

ARCJET_TEST(manager_reports_memory_before_after_unload_and_after_load) {
  Rig rig;
  rig.engine->set_mock_resident_bytes(5ULL * 1024 * 1024 * 1024);
  SwapOutcome o = rig.mgr->activate(rig.entry("abl"));
  ASSERT_TRUE(o.ok);
  ASSERT_EQ(o.before.device_resident_bytes, uint64_t(5ULL * 1024 * 1024 * 1024));
  ASSERT_EQ(o.after_unload.device_resident_bytes, uint64_t(0));
  ASSERT_EQ(o.after_load.device_resident_bytes, uint64_t(5ULL * 1024 * 1024 * 1024));
  ASSERT_EQ(o.before.mem_available_mib, uint64_t(20000));
  ASSERT_EQ(o.after_load.process_rss_mib, uint64_t(777));
}

ARCJET_TEST(manager_bad_target_is_rejected_before_the_running_model_is_touched) {
  Rig rig;
  rig.engine->fail_validate_for_path(kAbl);
  rig.engine->clear_events();
  SwapOutcome o = rig.mgr->activate(rig.entry("abl"));
  ASSERT_FALSE(o.ok);
  ASSERT_FALSE(o.swapped);
  ASSERT_FALSE(o.restored_previous);
  ASSERT_EQ(rig.engine->unload_calls(), uint64_t(0));
  ASSERT_EQ(rig.engine->loaded_model_path(), std::string(kBase));
  const auto st = rig.mgr->status();
  ASSERT_EQ(st.active, std::string("base"));
  ASSERT_TRUE(st.loaded);
  ASSERT_EQ(st.swap_failures, uint64_t(1));
  ASSERT_EQ(st.swap_count, uint64_t(0));
  ASSERT_TRUE(st.last_error.find("abl") != std::string::npos);
  // The failed attempt did not damage anything: the model still serves.
  ASSERT_TRUE(rig.engine->prefill({9, 9}).ok());
  rig.engine->reset();
}

ARCJET_TEST(manager_failed_load_restores_the_previous_model) {
  Rig rig;
  rig.engine->fail_load_for_path(kAbl);
  rig.engine->clear_events();
  SwapOutcome o = rig.mgr->activate(rig.entry("abl"));
  ASSERT_FALSE(o.ok);
  ASSERT_TRUE(o.restored_previous);
  ASSERT_TRUE(o.error.find("abl") != std::string::npos);
  const auto ev = rig.engine->events();
  // validate, unload, load(abl) fails, unload (frees whatever the failed load left), load(base), warm-up
  ASSERT_EQ(ev[0], std::string("validate:") + kAbl);
  ASSERT_EQ(ev[1], std::string("unload"));
  ASSERT_EQ(ev[2], std::string("load:") + kAbl);
  ASSERT_EQ(ev[3], std::string("unload"));
  ASSERT_EQ(ev[4], std::string("load:") + kBase);
  ASSERT_EQ(rig.engine->load_while_loaded_violations(), uint64_t(0));
  const auto st = rig.mgr->status();
  ASSERT_EQ(st.active, std::string("base"));
  ASSERT_TRUE(st.loaded);
  ASSERT_EQ(st.swap_failures, uint64_t(1));
  ASSERT_EQ(rig.engine->loaded_model_path(), std::string(kBase));
}

ARCJET_TEST(manager_warmup_failure_after_load_counts_as_a_failed_swap_and_restores) {
  Rig rig;
  rig.warmup_fails = true;
  // warm-up fails for abl and for the restore of base too: nothing can be served
  SwapOutcome o = rig.mgr->activate(rig.entry("abl"));
  ASSERT_FALSE(o.ok);
  ASSERT_TRUE(o.error.find("warmup boom") != std::string::npos);
  ASSERT_FALSE(rig.mgr->status().loaded);
  // A later attempt with a healthy warm-up recovers.
  rig.warmup_fails = false;
  SwapOutcome again = rig.mgr->activate(rig.entry("abl"));
  ASSERT_TRUE(again.ok);
  ASSERT_EQ(rig.mgr->status().active, std::string("abl"));
}

ARCJET_TEST(manager_when_the_restore_fails_too_nothing_is_loaded_and_the_next_request_retries) {
  Rig rig;
  rig.engine->fail_load_for_path(kAbl);
  rig.engine->fail_load_for_path(kBase);
  SwapOutcome o = rig.mgr->activate(rig.entry("abl"));
  ASSERT_FALSE(o.ok);
  ASSERT_FALSE(o.restored_previous);
  auto st = rig.mgr->status();
  ASSERT_FALSE(st.loaded);
  ASSERT_EQ(st.active, std::string(""));
  // Any request now needs the manager to bring a model back: unknown names go to the default entry.
  const ModelEntry* t = rig.mgr->pending_target("whatever");
  ASSERT_TRUE(t != nullptr);
  ASSERT_EQ(t->name, std::string("base"));
  rig.engine->clear_failures();
  rig.engine->clear_events();
  SwapOutcome back = rig.mgr->activate(*t);
  ASSERT_TRUE(back.ok);
  // Nothing was loaded, so there is nothing to unload first.
  const auto ev = rig.engine->events();
  ASSERT_EQ(ev[0], std::string("validate:") + kBase);
  ASSERT_EQ(ev[1], std::string("load:") + kBase);
  ASSERT_EQ(rig.mgr->status().active, std::string("base"));
}

ARCJET_TEST(manager_alias_for_the_same_file_renames_without_reloading) {
  auto engine = std::make_shared<MockInferenceEngine>();
  LoadOptions boot;
  boot.model_path = kBase;
  ASSERT_TRUE(engine->load(boot).ok());
  ModelManager::Config cfg;
  cfg.engine = engine;
  cfg.registry = ModelRegistry::build("base", kBase, {std::string("synonym=") + kBase}, "").value();
  cfg.base_options = boot;
  cfg.initial_active = "base";
  cfg.warmup = [] { return arcjet::Result<void>::Ok(); };
  ModelManager mgr(std::move(cfg));
  engine->clear_events();
  SwapOutcome o = mgr.activate(*mgr.registry().find("synonym"));
  ASSERT_TRUE(o.ok);
  ASSERT_FALSE(o.swapped);
  ASSERT_TRUE(engine->events().empty());
  ASSERT_EQ(mgr.status().active, std::string("synonym"));
}

namespace {
class NoUnloadEngine final : public MockInferenceEngine {
 public:
  arcjet::Result<void> unload() override {
    return arcjet::Result<void>::Err(ErrorCode::UNSUPPORTED, "cannot unload");
  }
};
}  // namespace

ARCJET_TEST(manager_refuses_to_swap_when_the_engine_cannot_unload) {
  auto engine = std::make_shared<NoUnloadEngine>();
  LoadOptions boot;
  boot.model_path = kBase;
  ASSERT_TRUE(engine->load(boot).ok());
  ModelManager::Config cfg;
  cfg.engine = engine;
  cfg.registry = ModelRegistry::build("base", kBase, {std::string("abl=") + kAbl}, "").value();
  cfg.base_options = boot;
  cfg.initial_active = "base";
  cfg.warmup = [] { return arcjet::Result<void>::Ok(); };
  ModelManager mgr(std::move(cfg));
  SwapOutcome o = mgr.activate(*mgr.registry().find("abl"));
  ASSERT_FALSE(o.ok);
  ASSERT_EQ(o.error_code, ErrorCode::UNSUPPORTED);
  // Nothing changed: still loaded, still the old model.
  ASSERT_TRUE(engine->is_loaded());
  ASSERT_EQ(engine->loaded_model_path(), std::string(kBase));
  ASSERT_EQ(mgr.status().active, std::string("base"));
}

namespace {
// An engine whose unload() fails a set number of times (a device call that does not take).
class FlakyUnloadEngine final : public MockInferenceEngine {
 public:
  std::atomic<int> failures_left{0};
  std::atomic<int> fail_after_attempts{-1};  // >= 0: every unload after that many attempts fails
  std::atomic<int> unload_attempts{0};
  arcjet::Result<void> unload() override {
    const int attempt = unload_attempts.fetch_add(1) + 1;
    if (fail_after_attempts.load() >= 0 && attempt > fail_after_attempts.load()) {
      return arcjet::Result<void>::Err(ErrorCode::INTERNAL_ERROR, "command list reset failed");
    }
    if (failures_left.load() > 0) {
      failures_left.fetch_sub(1);
      return arcjet::Result<void>::Err(ErrorCode::INTERNAL_ERROR, "command list reset failed");
    }
    return MockInferenceEngine::unload();
  }
};

struct FlakyRig {
  std::shared_ptr<FlakyUnloadEngine> engine = std::make_shared<FlakyUnloadEngine>();
  std::unique_ptr<ModelManager> mgr;
  FlakyRig() {
    LoadOptions boot;
    boot.model_path = kBase;
    if (!engine->load(boot).ok()) std::abort();
    ModelManager::Config cfg;
    cfg.engine = engine;
    cfg.registry = ModelRegistry::build("base", kBase, {std::string("abl=") + kAbl}, "").value();
    cfg.base_options = boot;
    cfg.initial_active = "base";
    cfg.warmup = [] { return arcjet::Result<void>::Ok(); };
    mgr = std::make_unique<ModelManager>(std::move(cfg));
  }
};
}  // namespace

// Standards review S1: a failed unload (device command list not reset) must be reported, never
// ignored: loading the next model on top of it could replay commands that point at freed memory.
ARCJET_TEST(manager_one_transient_unload_failure_is_retried_and_the_swap_succeeds) {
  FlakyRig rig;
  rig.engine->failures_left = 1;
  SwapOutcome o = rig.mgr->activate(*rig.mgr->registry().find("abl"));
  ASSERT_TRUE(o.ok);
  ASSERT_EQ(rig.engine->unload_attempts.load(), 2);
  ASSERT_EQ(rig.engine->loaded_model_path(), std::string(kAbl));
}

ARCJET_TEST(manager_a_failed_unload_loads_nothing_and_is_finished_before_the_next_load) {
  FlakyRig rig;
  rig.engine->failures_left = 100;
  const uint64_t loads = rig.engine->load_calls();
  SwapOutcome o = rig.mgr->activate(*rig.mgr->registry().find("abl"));
  ASSERT_FALSE(o.ok);
  ASSERT_TRUE(o.error.find("unloading the previous model 'base'") != std::string::npos);
  ASSERT_EQ(rig.engine->load_calls(), loads);  // nothing was loaded on top of the unclean engine
  auto st = rig.mgr->status();
  ASSERT_FALSE(st.loaded);
  ASSERT_EQ(st.active, std::string(""));
  // The next request (any name) must bring a model back; the engine recovers; the unload is finished
  // first, then the load.
  const ModelEntry* t = rig.mgr->pending_target("whatever");
  ASSERT_TRUE(t != nullptr);
  rig.engine->failures_left = 0;
  rig.engine->clear_events();
  SwapOutcome back = rig.mgr->activate(*t);
  ASSERT_TRUE(back.ok);
  const auto ev = rig.engine->events();
  size_t i_unload = ev.size(), i_load = ev.size();
  for (size_t i = 0; i < ev.size(); ++i) {
    if (ev[i] == "unload" && i_unload == ev.size()) i_unload = i;
    if (ev[i] == std::string("load:") + t->path) i_load = i;
  }
  ASSERT_TRUE(i_unload < i_load);
  ASSERT_EQ(rig.mgr->status().active, t->name);
}

ARCJET_TEST(manager_a_failed_cleanup_after_a_failed_load_does_not_reload_the_previous_model) {
  FlakyRig rig;
  rig.engine->fail_load_for_path(kAbl);
  rig.engine->fail_after_attempts = 1;  // the swap's own unload works; the cleanup after the failed load does not
  const uint64_t loads_before = rig.engine->load_calls();
  SwapOutcome o = rig.mgr->activate(*rig.mgr->registry().find("abl"));
  ASSERT_FALSE(o.ok);
  ASSERT_FALSE(o.restored_previous);
  ASSERT_TRUE(o.error.find("cleaning up after the failed load failed too") != std::string::npos);
  ASSERT_EQ(rig.engine->load_calls(), loads_before);  // abl failed at load, base was NOT loaded on top
  ASSERT_FALSE(rig.mgr->status().loaded);
}

ARCJET_TEST(manager_pending_target_rules) {
  Rig rig;
  ASSERT_TRUE(rig.mgr->pending_target("base") == nullptr);       // already active
  ASSERT_TRUE(rig.mgr->pending_target("") == nullptr);           // no model named
  ASSERT_TRUE(rig.mgr->pending_target("gpt-4") == nullptr);      // unknown names never swap
  ASSERT_TRUE(rig.mgr->pending_target("claude-haiku-4") == nullptr);
  ASSERT_TRUE(rig.mgr->pending_target("BASE") == nullptr);       // exact match only
  const ModelEntry* t = rig.mgr->pending_target("abl");
  ASSERT_TRUE(t != nullptr);
  ASSERT_EQ(t->path, std::string(kAbl));
  ASSERT_TRUE(rig.mgr->activate(*t).ok);
  ASSERT_TRUE(rig.mgr->pending_target("abl") == nullptr);
  ASSERT_TRUE(rig.mgr->pending_target("gpt-4") == nullptr);      // still served by abl, no swap back
  ASSERT_TRUE(rig.mgr->pending_target("base") != nullptr);
}

ARCJET_TEST(manager_status_is_readable_while_a_swap_is_running) {
  Rig rig;
  rig.engine->set_load_delay_ms(300);
  std::atomic<bool> saw_swapping{false};
  std::atomic<bool> stop{false};
  std::string seen_target;
  std::thread poller([&] {
    while (!stop.load()) {
      const auto st = rig.mgr->status();  // must never block on the swap
      if (st.swapping) {
        saw_swapping.store(true);
        seen_target = st.swapping_to;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  });
  SwapOutcome o = rig.mgr->activate(rig.entry("abl"));
  stop.store(true);
  poller.join();
  ASSERT_TRUE(o.ok);
  ASSERT_TRUE(saw_swapping.load());
  ASSERT_EQ(seen_target, std::string("abl"));
  ASSERT_FALSE(rig.mgr->status().swapping);
  ASSERT_TRUE(o.load_ms >= 250.0);
}

ARCJET_TEST(manager_three_round_trips_leave_the_engine_in_the_same_state) {
  Rig rig;
  for (int i = 0; i < 3; ++i) {
    ASSERT_TRUE(rig.mgr->activate(rig.entry("abl")).ok);
    ASSERT_TRUE(rig.mgr->activate(rig.entry("base")).ok);
  }
  ASSERT_EQ(rig.engine->loaded_model_path(), std::string(kBase));
  ASSERT_EQ(rig.engine->load_while_loaded_violations(), uint64_t(0));
  ASSERT_EQ(rig.engine->overlap_violations(), uint64_t(0));
  ASSERT_EQ(rig.mgr->status().swap_count, uint64_t(6));
  ASSERT_EQ(rig.engine->unload_calls(), uint64_t(6));
  // Every swap loads exactly once (the initial load in Rig is call number 1).
  ASSERT_EQ(rig.engine->load_calls(), uint64_t(7));
  ASSERT_TRUE(rig.mgr->status().device_resident_bytes > 0);
}

namespace {

class InPlaceSwapEngine final : public MockInferenceEngine {
 public:
  std::atomic<uint64_t> swap_calls{0};
  std::atomic<uint64_t> incoming_notifies{0};
  std::string unsupported_path;
  std::string io_fail_path;
  std::vector<std::string> swap_events;

  arcjet::Result<void> swap_model(const LoadOptions& opts) override {
    swap_calls.fetch_add(1);
    swap_events.push_back(std::string("swap:") + opts.model_path);
    if (opts.model_path == unsupported_path) {
      return arcjet::Result<void>::Err(ErrorCode::UNSUPPORTED, "shape mismatch -> full reload");
    }
    if (opts.model_path == io_fail_path) {
      // Simulate mid-stream I/O error after partial overwrite (T41 unloads partial weights).
      (void)MockInferenceEngine::unload();
      return arcjet::Result<void>::Err(ErrorCode::IO_ERROR, "simulated mid-stream I/O error");
    }
    // Fast in-place reload: overwrite weights in place without unloading resident arenas.
    active_inplace_path_ = opts.model_path;
    reset();
    return arcjet::Result<void>::Ok();
  }

  void notify_incoming_request() noexcept override {
    incoming_notifies.fetch_add(1, std::memory_order_relaxed);
  }

  std::string effective_path() const {
    return active_inplace_path_.empty() ? loaded_model_path() : active_inplace_path_;
  }

  arcjet::Result<void> load(const LoadOptions& opts) override {
    active_inplace_path_.clear();
    return MockInferenceEngine::load(opts);
  }

  arcjet::Result<void> unload() override {
    active_inplace_path_.clear();
    return MockInferenceEngine::unload();
  }

 private:
  std::string active_inplace_path_;
};

struct InPlaceRig {
  std::shared_ptr<InPlaceSwapEngine> engine = std::make_shared<InPlaceSwapEngine>();
  std::unique_ptr<ModelManager> mgr;
  std::atomic<int> warmups{0};

  InPlaceRig() {
    LoadOptions boot;
    boot.model_path = kBase;
    boot.engram_path = "/models/engram.bin";
    boot.kv_cache_dir = "/kvcache";
    boot.context_length = 524288;
    engine->set_mock_resident_bytes(33ULL << 30);
    if (!engine->load(boot).ok()) std::abort();
    ModelManager::Config cfg;
    cfg.engine = engine;
    cfg.registry = ModelRegistry::build("base", kBase, {std::string("abl=") + kAbl},
                                        std::string("third=") + kThird)
                       .value();
    cfg.base_options = boot;
    cfg.initial_active = "base";
    cfg.warmup = [this]() -> arcjet::Result<void> {
      warmups.fetch_add(1);
      return arcjet::Result<void>::Ok();
    };
    cfg.mem_available_mib = [] { return uint64_t(12000); };
    cfg.process_rss_mib = [] { return uint64_t(900); };
    mgr = std::make_unique<ModelManager>(std::move(cfg));
  }

  const ModelEntry& entry(const char* name) { return *mgr->registry().find(name); }
};

}  // namespace

ARCJET_TEST(t43_manager_fast_in_place_swap_skips_unload_and_warmup) {
  InPlaceRig rig;
  rig.engine->clear_events();
  SwapOutcome o = rig.mgr->activate(rig.entry("abl"));
  ASSERT_TRUE(o.ok);
  ASSERT_TRUE(o.swapped);
  ASSERT_TRUE(o.in_place);
  ASSERT_EQ(o.from, std::string("base"));
  ASSERT_EQ(o.to, std::string("abl"));
  ASSERT_EQ(o.unload_ms, 0.0);
  ASSERT_EQ(o.warmup_ms, 0.0);
  ASSERT_EQ(rig.engine->swap_calls.load(), uint64_t(1));
  ASSERT_EQ(rig.engine->unload_calls(), uint64_t(0));
  ASSERT_EQ(rig.engine->load_calls(), uint64_t(1));  // only initial boot load
  ASSERT_EQ(rig.warmups.load(), 0);                  // 512-tok warmup skipped!
  ASSERT_EQ(o.before.device_resident_bytes, uint64_t(33ULL << 30));
  ASSERT_EQ(o.after_unload.device_resident_bytes, uint64_t(33ULL << 30));
  ASSERT_EQ(o.after_load.device_resident_bytes, uint64_t(33ULL << 30));
  ASSERT_EQ(rig.engine->effective_path(), std::string(kAbl));
  ASSERT_EQ(rig.mgr->status().active, std::string("abl"));
  ASSERT_EQ(rig.mgr->status().swap_count, uint64_t(1));

  // Verify active_name() notifies engine for idle SSD capture preemption, while status() does not.
  const uint64_t n0 = rig.engine->incoming_notifies.load();
  (void)rig.mgr->status();
  ASSERT_EQ(rig.engine->incoming_notifies.load(), n0);
  ASSERT_EQ(rig.mgr->active_name(), std::string("abl"));
  ASSERT_EQ(rig.engine->incoming_notifies.load(), n0 + 1u);
}

ARCJET_TEST(t43_manager_unsupported_in_place_swap_falls_back_to_unload_load_warmup) {
  InPlaceRig rig;
  rig.engine->unsupported_path = kThird;
  rig.engine->clear_events();
  SwapOutcome o = rig.mgr->activate(rig.entry("third"));
  ASSERT_TRUE(o.ok);
  ASSERT_TRUE(o.swapped);
  ASSERT_FALSE(o.in_place);
  ASSERT_EQ(rig.engine->swap_calls.load(), uint64_t(1));
  ASSERT_EQ(rig.engine->unload_calls(), uint64_t(1));
  ASSERT_EQ(rig.engine->load_calls(), uint64_t(2));
  ASSERT_EQ(rig.warmups.load(), 1);
  ASSERT_EQ(rig.mgr->status().active, std::string("third"));
}

ARCJET_TEST(t43_manager_failed_in_place_swap_cleans_up_and_restores_previous_model) {
  InPlaceRig rig;
  rig.engine->io_fail_path = kAbl;
  rig.engine->clear_events();
  SwapOutcome o = rig.mgr->activate(rig.entry("abl"));
  ASSERT_FALSE(o.ok);
  ASSERT_FALSE(o.in_place);
  ASSERT_TRUE(o.restored_previous);
  ASSERT_EQ(rig.engine->swap_calls.load(), uint64_t(1));
  ASSERT_EQ(rig.mgr->status().active, std::string("base"));
  ASSERT_TRUE(rig.mgr->status().loaded);
  ASSERT_EQ(rig.engine->effective_path(), std::string(kBase));
}

ARCJET_TEST(t43_manager_bad_target_validation_rejects_before_swap_model_is_called) {
  InPlaceRig rig;
  rig.engine->fail_validate_for_path(kAbl);
  SwapOutcome o = rig.mgr->activate(rig.entry("abl"));
  ASSERT_FALSE(o.ok);
  ASSERT_FALSE(o.swapped);
  ASSERT_FALSE(o.in_place);
  ASSERT_EQ(rig.engine->swap_calls.load(), uint64_t(0));
  ASSERT_EQ(rig.mgr->status().active, std::string("base"));
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
