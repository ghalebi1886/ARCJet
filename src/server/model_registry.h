#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "arcjet/types.h"

namespace arcjet::server {

/// One model the server can serve: the name clients put in `model`, and the `.arcjet` file behind it.
struct ModelEntry {
  std::string name;
  std::string path;  // empty only for the mock engine's default entry
};

/// Ticket 31: the set of models one `arcjet-server` knows by name. Entry 0 is the default model (the
/// one `--model` / `--model-name` describe and the one loaded at start-up); the others come from
/// repeated `--model-alias NAME=PATH` flags and the `ARCJET_MODEL_ALIASES` environment variable
/// (`NAME=PATH;NAME=PATH`, spaces and newlines around entries are ignored).
///
/// Pure data + validation: no engine, no I/O, so every rule is unit-testable on any host.
class ModelRegistry {
 public:
  /// A one-entry registry: exactly the behaviour before ticket 31 (no switching).
  static ModelRegistry single(std::string name, std::string path = {});

  /// Builds the registry. `cli_specs` are `NAME=PATH` strings, `env_list` is the raw value of
  /// `ARCJET_MODEL_ALIASES`. Order: default, CLI aliases, env aliases. Fails on a malformed entry or on
  /// a duplicate name (also when two names differ only by case: clients may lower-case ids). The same
  /// name AND the same path listed twice is the same model and is kept once, so a default model that
  /// ARCJET_MODEL_ALIASES also names does not stop the server from starting.
  static Result<ModelRegistry> build(const std::string& default_name,
                                     const std::string& default_path,
                                     const std::vector<std::string>& cli_specs,
                                     std::string_view env_list);

  /// Splits `NAME=PATH` on the first `=` (paths may contain `=`), trims surrounding whitespace.
  static Result<ModelEntry> parse_spec(std::string_view spec);

  const std::vector<ModelEntry>& entries() const noexcept { return entries_; }
  const ModelEntry& default_entry() const noexcept { return entries_.front(); }
  size_t size() const noexcept { return entries_.size(); }
  bool switchable() const noexcept { return entries_.size() > 1; }

  /// Lookup by name; nullptr when `name` is not a registered model. An exact match wins, otherwise the
  /// name is compared without regard to ASCII case (apps and gateways that lower-case model ids still
  /// reach the model). `build()` refuses two names that differ only by case, so this is unambiguous.
  const ModelEntry* find(std::string_view name) const noexcept;

 private:
  std::vector<ModelEntry> entries_;
};

}  // namespace arcjet::server
