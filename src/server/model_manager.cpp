#include "model_manager.h"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <sstream>
#include <utility>

#include "http_server.h"

#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace arcjet::server {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int64_t unix_now() {
  return static_cast<int64_t>(std::chrono::duration_cast<std::chrono::seconds>(
                                  std::chrono::system_clock::now().time_since_epoch())
                                  .count());
}

}  // namespace

uint64_t query_process_rss_mib() {
#ifdef __APPLE__
  mach_task_basic_info_data_t info{};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info),
                &count) == KERN_SUCCESS) {
    return static_cast<uint64_t>(info.resident_size) / (1024ULL * 1024ULL);
  }
  return 0;
#else
  std::ifstream ifs("/proc/self/status");
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind("VmRSS:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      uint64_t kib = 0;
      if (iss >> kib) return kib / 1024ULL;
    }
  }
  return 0;
#endif
}

ModelManager::ModelManager(Config cfg) : cfg_(std::move(cfg)) {
  if (!cfg_.mem_available_mib) cfg_.mem_available_mib = [] { return query_mem_available_mib(); };
  if (!cfg_.process_rss_mib) cfg_.process_rss_mib = [] { return query_process_rss_mib(); };
  if (cfg_.registry.size() == 0) cfg_.registry = ModelRegistry::single("model", {});
  const ModelEntry* init = cfg_.registry.find(cfg_.initial_active);
  if (init == nullptr) init = &cfg_.registry.default_entry();
  active_ = init->name;
  active_path_ = cfg_.base_options.model_path.empty() ? init->path : cfg_.base_options.model_path;
  loaded_ = true;  // main() loads the default model before serving; a failed load ends the process
  last_load_opts_ = cfg_.base_options;
  if (cfg_.engine) device_resident_bytes_ = cfg_.engine->stats().resident_device_bytes;
}

MemorySample ModelManager::sample() const {
  MemorySample s;
  s.mem_available_mib = cfg_.mem_available_mib();
  s.process_rss_mib = cfg_.process_rss_mib();
  if (cfg_.engine) s.device_resident_bytes = cfg_.engine->stats().resident_device_bytes;
  return s;
}

const ModelEntry* ModelManager::pending_target(std::string_view requested) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (const ModelEntry* e = cfg_.registry.find(requested)) {
    if (loaded_ && e->name == active_) return nullptr;
    return e;
  }
  if (!loaded_) return &cfg_.registry.default_entry();
  return nullptr;
}

void ModelManager::note_resident_bytes(uint64_t bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  device_resident_bytes_ = bytes;
}

std::vector<AliasProblem> ModelManager::check_aliases() {
  std::vector<AliasProblem> problems;
  for (const ModelEntry& e : cfg_.registry.entries()) {
    if (&e == &cfg_.registry.default_entry()) continue;  // the default model is loaded by main()
    LoadOptions opts = cfg_.base_options;
    opts.model_path = e.path;
    auto v = cfg_.engine->validate_model(opts);
    if (!v.ok()) problems.push_back(AliasProblem{e.name, e.path, v.message()});
  }
  std::lock_guard<std::mutex> lk(mu_);
  alias_problems_ = problems;
  return problems;
}

ModelStatus ModelManager::status() const {
  std::lock_guard<std::mutex> lk(mu_);
  ModelStatus st;
  st.active = active_;
  st.loaded = loaded_;
  st.swapping = swapping_;
  st.swapping_to = swapping_to_;
  st.swap_count = swap_count_;
  st.swap_failures = swap_failures_;
  st.alias_problems = alias_problems_;
  st.device_resident_bytes = device_resident_bytes_;
  st.has_last_swap = has_last_swap_;
  st.last_swap = last_swap_;
  st.last_error = last_error_;
  for (const ModelEntry& e : cfg_.registry.entries()) st.available.push_back(e.name);
  return st;
}

std::string ModelManager::active_name() const {
  if (cfg_.engine) cfg_.engine->notify_incoming_request();
  std::lock_guard<std::mutex> lk(mu_);
  return active_;
}

LoadOptions ModelManager::last_load_options() const {
  std::lock_guard<std::mutex> lk(mu_);
  return last_load_opts_;
}

void ModelManager::log_outcome(const SwapOutcome& o) const {
  std::fprintf(stderr,
               "[arcjet-swap] %s from=%s to=%s swapped=%d in_place=%d restored_previous=%d validate_ms=%.1f "
               "unload_ms=%.1f load_ms=%.1f warmup_ms=%.1f total_ms=%.1f "
               "mem_available_mib(before/after_unload/after_load)=%llu/%llu/%llu "
               "device_bytes(before/after_unload/after_load)=%llu/%llu/%llu "
               "rss_mib(before/after_unload/after_load)=%llu/%llu/%llu%s%s\n",
               o.ok ? "ok" : "FAILED", o.from.c_str(), o.to.c_str(), o.swapped ? 1 : 0,
               o.in_place ? 1 : 0,
               o.restored_previous ? 1 : 0, o.validate_ms, o.unload_ms, o.load_ms, o.warmup_ms,
               o.total_ms, static_cast<unsigned long long>(o.before.mem_available_mib),
               static_cast<unsigned long long>(o.after_unload.mem_available_mib),
               static_cast<unsigned long long>(o.after_load.mem_available_mib),
               static_cast<unsigned long long>(o.before.device_resident_bytes),
               static_cast<unsigned long long>(o.after_unload.device_resident_bytes),
               static_cast<unsigned long long>(o.after_load.device_resident_bytes),
               static_cast<unsigned long long>(o.before.process_rss_mib),
               static_cast<unsigned long long>(o.after_unload.process_rss_mib),
               static_cast<unsigned long long>(o.after_load.process_rss_mib),
               o.ok ? "" : " error=", o.ok ? "" : o.error.c_str());
  std::fflush(stderr);
}

Result<void> ModelManager::unload_engine() {
  auto u = cfg_.engine->unload();
  // unload() is idempotent: a transient failure (a device call that did not take) gets one more try
  // before the swap is given up.
  if (!u.ok() && u.error() != ErrorCode::UNSUPPORTED) u = cfg_.engine->unload();
  return u;
}

SwapOutcome ModelManager::activate(const ModelEntry& target) {
  const auto t_total = Clock::now();
  SwapOutcome out;
  out.to = target.name;

  std::string prev_name;
  std::string prev_path;
  bool had_prev = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    prev_name = active_;
    prev_path = active_path_;
    had_prev = loaded_;
    out.from = active_;
    if (loaded_ && target.name == active_) {
      out.ok = true;
      return out;
    }
    if (loaded_ && target.path == active_path_) {
      // A second name for the file that is already loaded: nothing to reload.
      active_ = target.name;
      out.ok = true;
      return out;
    }
    swapping_ = true;
    swapping_to_ = target.name;
  }

  auto finish = [&](bool ok) {
    out.ok = ok;
    out.total_ms = ms_since(t_total);
    out.finished_unix = unix_now();
    std::lock_guard<std::mutex> lk(mu_);
    swapping_ = false;
    swapping_to_.clear();
    has_last_swap_ = true;
    last_swap_ = out;
    if (ok) {
      ++swap_count_;
      last_error_.clear();
    } else {
      ++swap_failures_;
      last_error_ = out.error;
    }
    if (cfg_.engine) device_resident_bytes_ = cfg_.engine->stats().resident_device_bytes;
  };
  auto fail = [&](ErrorCode code, std::string msg) -> SwapOutcome {
    out.error_code = code;
    out.error = std::move(msg);
    finish(false);
    log_outcome(out);
    return out;
  };

  LoadOptions opts = cfg_.base_options;
  opts.model_path = target.path;
  {
    std::lock_guard<std::mutex> lk(mu_);
    last_load_opts_ = opts;
  }
  out.before = sample();

  // 1. Is the target loadable at all? Nothing has been touched yet.
  auto t0 = Clock::now();
  auto v = cfg_.engine->validate_model(opts);
  out.validate_ms = ms_since(t0);
  if (!v.ok()) {
    return fail(v.error(), "cannot load model '" + target.name + "' (" + target.path +
                               "): " + v.message() + "; the running model was not touched");
  }

  auto load_and_warm = [&](const LoadOptions& o, double* load_ms, double* warm_ms) -> Result<void> {
    auto t = Clock::now();
    auto l = cfg_.engine->load(o);
    *load_ms = ms_since(t);
    if (!l.ok()) return l;
    t = Clock::now();
    Result<void> w = cfg_.warmup ? cfg_.warmup() : Result<void>::Ok();
    *warm_ms = ms_since(t);
    return w;
  };

  Result<void> lw = Result<void>::Ok();
  bool need_full_reload = true;

  // 2a. Ticket 43: Try fast in-place weight swap first when a healthy model is loaded.
  //     Preserves resident Engram + KV/scratch/MTP arenas and skips the 512-token warmup (< 4 s).
  //     On ErrorCode::UNSUPPORTED (different shape/quant/options or engine without in-place reload),
  //     nothing was mutated and we fall through seamlessly to unload -> load -> warmup.
  if (had_prev && !unload_pending_) {
    t0 = Clock::now();
    auto sr = cfg_.engine->swap_model(opts);
    const double swap_ms = ms_since(t0);
    if (sr.ok()) {
      out.in_place = true;
      out.swapped = true;
      out.unload_ms = 0.0;
      out.load_ms = swap_ms;
      out.warmup_ms = 0.0;
      out.after_unload = out.before;
      out.after_load = sample();
      {
        std::lock_guard<std::mutex> lk(mu_);
        active_ = target.name;
        active_path_ = target.path;
        loaded_ = true;
      }
      finish(true);
      log_outcome(out);
      return out;
    }
    if (sr.error() != ErrorCode::UNSUPPORTED) {
      out.load_ms = swap_ms;
      out.swapped = true;
      out.after_unload = sample();
      lw = sr;
      need_full_reload = false;
    }
  }

  if (need_full_reload) {
    // 2b. Free the old model completely before the new one is allocated (the NAS has no room for both).
    //     An earlier failed unload (`unload_pending_`) is finished first, even when nothing is loaded.
    if (had_prev || unload_pending_) {
      t0 = Clock::now();
      auto u = unload_engine();
      out.unload_ms = ms_since(t0);
      if (!u.ok() && u.error() == ErrorCode::UNSUPPORTED) {
        return fail(u.error(), "this engine cannot switch models: " + u.message());
      }
      if (!u.ok()) {
        // The old model is partly torn down and the engine could not say it is clean (for example the
        // device command list could not be reset): loading another model on top would be unsafe. Report
        // it, leave NOTHING loaded, and finish the unload before the next load attempt.
        unload_pending_ = true;
        {
          std::lock_guard<std::mutex> lk(mu_);
          active_.clear();
          active_path_.clear();
          loaded_ = false;
        }
        out.swapped = had_prev;
        out.after_unload = sample();
        return fail(u.error(), std::string(had_prev ? "unloading the previous model '" + prev_name + "'"
                                                    : std::string("cleaning up after the earlier failure")) +
                                   " failed: " + u.message() +
                                   "; no model is loaded, the next request tries again");
      }
      unload_pending_ = false;
    }
    out.after_unload = sample();
    out.swapped = true;

    // 3. Load + warm-up, the same sequence as at start-up.
    lw = load_and_warm(opts, &out.load_ms, &out.warmup_ms);
    if (lw.ok()) {
      out.after_load = sample();
      {
        std::lock_guard<std::mutex> lk(mu_);
        active_ = target.name;
        active_path_ = target.path;
        loaded_ = true;
      }
      finish(true);
      log_outcome(out);
      return out;
    }
  }

  // 4. The target did not come up. Free whatever the failed attempt left behind, then bring the
  //    previous model back so the server keeps working.
  const std::string why = "loading model '" + target.name + "' (" + target.path +
                          ") failed: " + lw.message();
  const bool clean = unload_engine().ok();
  if (!clean) unload_pending_ = true;
  bool restored = false;
  std::string restore_note;
  if (had_prev && !clean) {
    restore_note = "; cleaning up after the failed load failed too, so the previous model '" + prev_name +
                   "' was not loaded again";
  } else if (had_prev) {
    LoadOptions prev_opts = cfg_.base_options;
    prev_opts.model_path = prev_path;
    {
      std::lock_guard<std::mutex> lk(mu_);
      last_load_opts_ = prev_opts;
    }
    double rl = 0.0;
    double rw = 0.0;
    auto rr = load_and_warm(prev_opts, &rl, &rw);
    if (rr.ok()) {
      restored = true;
    } else {
      if (!unload_engine().ok()) unload_pending_ = true;
      restore_note = "; loading the previous model '" + prev_name + "' failed too: " + rr.message();
    }
  }
  out.restored_previous = restored;
  out.after_load = sample();
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (restored) {
      active_ = prev_name;
      active_path_ = prev_path;
      loaded_ = true;
    } else {
      active_.clear();
      active_path_.clear();
      loaded_ = false;
    }
  }
  std::string msg = why;
  if (restored) {
    msg += "; the previous model '" + prev_name + "' is loaded again";
  } else if (had_prev) {
    msg += restore_note + "; no model is loaded, the next request tries again";
  }
  return fail(lw.error(), std::move(msg));
}

}  // namespace arcjet::server
