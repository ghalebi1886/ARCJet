#include "model_registry.h"

#include <algorithm>
#include <cctype>
#include <utility>

namespace arcjet::server {

namespace {

constexpr size_t kMaxNameBytes = 128;
constexpr size_t kMaxPathBytes = 4096;

std::string_view trim(std::string_view s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b])) != 0) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])) != 0) --e;
  return s.substr(b, e - b);
}

// Characters that appear in real model ids ("org/name", "name:tag", "a.b_c-d", "x@1+2"). Everything
// else is refused: `=` and `;` are the spec separators, whitespace/quotes/control bytes would need
// escaping in JSON, shells and logs, and non-ASCII bytes invite look-alike names.
bool name_char_ok(unsigned char c) {
  return std::isalnum(c) != 0 || c == '.' || c == '_' || c == '-' || c == ':' || c == '/' ||
         c == '@' || c == '+';
}

std::string lower_ascii(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

bool equals_ignore_ascii_case(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) !=
        std::tolower(static_cast<unsigned char>(b[i]))) {
      return false;
    }
  }
  return true;
}

Result<std::string> validate_name(std::string_view name) {
  if (name.empty()) {
    return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT, "model name is empty");
  }
  if (name.size() > kMaxNameBytes) {
    return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT,
                                    "model name is longer than 128 bytes");
  }
  for (const char ch : name) {
    if (!name_char_ok(static_cast<unsigned char>(ch))) {
      return Result<std::string>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "model name '" + std::string(name) +
              "' has a character outside letters, digits and . _ - : / @ +");
    }
  }
  return Result<std::string>::Ok(std::string(name));
}

Result<std::string> validate_path(std::string_view path) {
  if (path.empty()) {
    return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT, "model path is empty");
  }
  if (path.size() > kMaxPathBytes) {
    return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT, "model path is too long");
  }
  for (const char ch : path) {
    const auto c = static_cast<unsigned char>(ch);
    if (c < 0x20 || c == 0x7f) {
      return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT,
                                      "model path contains a control character");
    }
  }
  return Result<std::string>::Ok(std::string(path));
}

}  // namespace

ModelRegistry ModelRegistry::single(std::string name, std::string path) {
  ModelRegistry r;
  r.entries_.push_back(ModelEntry{std::move(name), std::move(path)});
  return r;
}

Result<ModelEntry> ModelRegistry::parse_spec(std::string_view spec) {
  const std::string_view s = trim(spec);
  const size_t eq = s.find('=');
  if (eq == std::string_view::npos) {
    return Result<ModelEntry>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "model alias '" + std::string(s) + "' is not NAME=PATH");
  }
  const std::string_view raw_name = trim(s.substr(0, eq));
  const std::string_view raw_path = trim(s.substr(eq + 1));
  auto name = validate_name(raw_name);
  if (!name.ok()) {
    return Result<ModelEntry>::Err(name.error(), "model alias '" + std::string(s) + "': " +
                                                     name.message());
  }
  auto path = validate_path(raw_path);
  if (!path.ok()) {
    return Result<ModelEntry>::Err(path.error(), "model alias '" + std::string(raw_name) +
                                                     "': " + path.message());
  }
  return Result<ModelEntry>::Ok(ModelEntry{std::move(name.value()), std::move(path.value())});
}

Result<ModelRegistry> ModelRegistry::build(const std::string& default_name,
                                           const std::string& default_path,
                                           const std::vector<std::string>& cli_specs,
                                           std::string_view env_list) {
  ModelRegistry reg;

  auto dname = validate_name(default_name);
  if (!dname.ok()) {
    return Result<ModelRegistry>::Err(dname.error(),
                                      "default model: " + dname.message());
  }
  if (!default_path.empty()) {
    auto dpath = validate_path(default_path);
    if (!dpath.ok()) {
      return Result<ModelRegistry>::Err(dpath.error(), "default model: " + dpath.message());
    }
  }
  reg.entries_.push_back(ModelEntry{default_name, default_path});

  std::vector<std::string> specs = cli_specs;
  // Env list: entries separated by ';' or newlines; blank entries are ignored.
  std::string cur;
  auto flush = [&]() {
    const std::string_view t = trim(cur);
    if (!t.empty()) specs.emplace_back(t);
    cur.clear();
  };
  for (const char ch : env_list) {
    if (ch == ';' || ch == '\n' || ch == '\r') {
      flush();
    } else {
      cur.push_back(ch);
    }
  }
  flush();

  for (const std::string& spec : specs) {
    auto e = parse_spec(spec);
    if (!e.ok()) return Result<ModelRegistry>::Err(e.error(), e.message());
    const std::string lowered = lower_ascii(e.value().name);
    bool same_model_listed_twice = false;
    for (const ModelEntry& have : reg.entries_) {
      if (lower_ascii(have.name) == lowered) {
        // The same name for the same file is the same model listed twice (typically the default model
        // that `--model-name` already names, repeated in ARCJET_MODEL_ALIASES): harmless, kept once.
        // The same name for another file is a real conflict.
        if (have.name == e.value().name && have.path == e.value().path) {
          same_model_listed_twice = true;
          break;
        }
        return Result<ModelRegistry>::Err(
            ErrorCode::INVALID_ARGUMENT,
            "model name '" + e.value().name + "' is used twice (names are compared without "
            "regard to case; '" + have.name + "' is already registered)");
      }
    }
    if (same_model_listed_twice) continue;
    reg.entries_.push_back(std::move(e.value()));
  }
  return Result<ModelRegistry>::Ok(std::move(reg));
}

const ModelEntry* ModelRegistry::find(std::string_view name) const noexcept {
  for (const ModelEntry& e : entries_) {
    if (e.name == name) return &e;
  }
  for (const ModelEntry& e : entries_) {
    if (equals_ignore_ascii_case(e.name, name)) return &e;
  }
  return nullptr;
}

}  // namespace arcjet::server
