#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "arcjet/engine_iface.h"
#include "arcjet/types.h"
#include "model_registry.h"

namespace arcjet::server {

/// Resident process memory in MiB (`VmRSS`; Mach resident size on macOS). 0 when unknown.
uint64_t query_process_rss_mib();

/// A reading of the numbers that show whether a swap leaks: host memory the kernel still calls
/// available, this process's resident size, and the engine's own count of device bytes.
struct MemorySample {
  uint64_t mem_available_mib = 0;
  uint64_t process_rss_mib = 0;
  uint64_t device_resident_bytes = 0;
};

/// Everything one `activate()` call did.
struct SwapOutcome {
  bool ok = false;
  bool swapped = false;             // the engine really unloaded and loaded (false: no-op / rename)
  bool in_place = false;            // Ticket 43: weights reloaded in place without unload/warmup
  bool restored_previous = false;   // the target failed; the previous model is loaded again
  ErrorCode error_code = ErrorCode::OK;
  std::string error;
  std::string from;
  std::string to;
  double validate_ms = 0.0;
  double unload_ms = 0.0;
  double load_ms = 0.0;
  double warmup_ms = 0.0;
  double total_ms = 0.0;
  MemorySample before;
  MemorySample after_unload;
  MemorySample after_load;
  int64_t finished_unix = 0;
};

/// Snapshot served by `/health` and `/admin/model`.
/// An alias whose file failed `validate_model()` at start-up (missing, truncated, wrong architecture).
struct AliasProblem {
  std::string name;
  std::string path;
  std::string error;
};

struct ModelStatus {
  std::string active;               // empty when no model is loaded
  bool loaded = false;
  bool swapping = false;
  std::string swapping_to;
  uint64_t swap_count = 0;          // successful swaps
  uint64_t swap_failures = 0;
  uint64_t device_resident_bytes = 0;
  bool has_last_swap = false;
  SwapOutcome last_swap;
  std::string last_error;
  std::vector<std::string> available;
  /// Aliases that failed the start-up check (see `check_aliases()`); empty = all fine or not checked.
  std::vector<AliasProblem> alias_problems;
};

/// Ticket 31: owns "which model is loaded" and the procedure that changes it.
///
/// Locking contract: `activate()` must be called with the server's engine lock held (it drives the
/// engine for tens of seconds and no request may be using it meanwhile). `status()`, `pending_target()`
/// and `active_name()` are safe from any thread and never wait for a swap, so `/health` stays
/// responsive while the model is changing.
class ModelManager {
 public:
  struct Config {
    std::shared_ptr<InferenceEngine> engine;
    ModelRegistry registry;
    LoadOptions base_options;      // everything but `model_path` is reused for every model
    std::string initial_active;    // registry name of the model main() loaded
    /// Runs after every load, with the engine lock held: the same warm-up pass as at start-up.
    std::function<Result<void>()> warmup;
    std::function<uint64_t()> mem_available_mib;  // default: query_mem_available_mib
    std::function<uint64_t()> process_rss_mib;    // default: query_process_rss_mib
  };

  explicit ModelManager(Config cfg);

  const ModelRegistry& registry() const noexcept { return cfg_.registry; }

  /// The model a request that names `requested` must be served by, when that is not the loaded one:
  /// a registered name other than the active model, or (after a failed swap left nothing loaded)
  /// the default model for any name. nullptr = serve with what is loaded. Unknown and empty names
  /// never swap: clients like Claude Code send other names (a "haiku" model for side requests) and
  /// each of those must not cost a 20 GB reload.
  const ModelEntry* pending_target(std::string_view requested) const;

  /// Makes `target` the loaded model (validate -> unload -> load -> warm-up). On failure the
  /// previous model is loaded again when possible. Engine lock held by the caller.
  SwapOutcome activate(const ModelEntry& target);

  ModelStatus status() const;

  /// Start-up check of every alias (not the default model, which `main()` loads): runs the engine's
  /// cheap `validate_model()` for each file, stores and returns the ones that fail. A dead alias is
  /// listed in clients' model drop-downs, so it is better to hear about it in the log and on /health
  /// at start-up than as a 503 when somebody picks it. Never touches the loaded model.
  std::vector<AliasProblem> check_aliases();

  /// The engine's current device-byte counter, for `/health`. `main()` builds the server (and this
  /// manager) before it loads the first model, so the value read at construction is stale; whoever
  /// reads the engine's stats under the engine lock hands the number over here.
  void note_resident_bytes(uint64_t bytes);
  std::string active_name() const;
  /// Options of the most recent load attempt (tests).
  LoadOptions last_load_options() const;

 private:
  MemorySample sample() const;
  void log_outcome(const SwapOutcome& o) const;
  /// `engine->unload()`, once more when it fails for a reason other than "unsupported".
  Result<void> unload_engine();

  Config cfg_;
  mutable std::mutex mu_;
  std::string active_;        // committed model name ("" = none)
  std::string active_path_;
  bool loaded_ = false;
  bool swapping_ = false;
  std::string swapping_to_;
  uint64_t swap_count_ = 0;
  uint64_t swap_failures_ = 0;
  uint64_t device_resident_bytes_ = 0;
  bool has_last_swap_ = false;
  SwapOutcome last_swap_;
  std::string last_error_;
  LoadOptions last_load_opts_;
  /// An unload failed (the engine could not confirm it is clean): the next swap attempt finishes the
  /// unload before it loads anything. Only touched inside `activate()`, i.e. under the engine lock.
  bool unload_pending_ = false;
  std::vector<AliasProblem> alias_problems_;  // guarded by mu_
};

}  // namespace arcjet::server
