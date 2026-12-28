#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "runner.h"

namespace arcjet::models::qwen4 {

/// One item of `arcjet-run --prefill-bench <len>:<chunk cap>:<repeats>[@NAME=VALUE[;...]],...` (cap 0 = engine
/// default). The switches are set in the environment for this item only, so that two settings can be
/// compared in one process.
struct PrefillBenchItem {
  uint32_t len = 0;
  uint32_t cap = 0;
  uint32_t reps = 1;
  std::vector<std::pair<std::string, std::string>> env;
};

/// Sets environment variables and puts the old values back when it goes out of scope.
class ScopedEnv {
 public:
  ScopedEnv() = default;
  ~ScopedEnv();
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;
  void set(const std::string& name, const std::string& value);

 private:
  std::vector<std::pair<std::string, std::optional<std::string>>> saved_;
};

/// Rejects malformed items, zero lengths and zero repeats.
Result<std::vector<PrefillBenchItem>> parse_prefill_bench(const std::string& spec);

/// Cold prompts read through the server's own path (`prefill_begin` / `prefill_continue`), each after
/// a reset. Pass p of a length always reads the same prompt; its last logits are compared with those of
/// the first item that read it. After the repeats of an item, one more
/// pass is timed launch by launch. `text_tokens` is repeated when it is shorter than a prompt.
Result<void> run_prefill_bench(Qwen4Runner& runner,
                               const std::vector<PrefillBenchItem>& items,
                               const std::vector<uint32_t>& text_tokens,
                               bool profile);

}  // namespace arcjet::models::qwen4
