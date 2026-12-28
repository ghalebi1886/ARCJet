#include "arcjet/parity.h"

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

namespace fs = std::filesystem;

namespace arcjet::parity {

namespace {

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue>;

struct JsonValue {
  std::variant<std::nullptr_t, bool, double, std::string, JsonArray, JsonObject> data;

  bool is_object() const { return std::holds_alternative<JsonObject>(data); }
  bool is_array() const { return std::holds_alternative<JsonArray>(data); }
  bool is_string() const { return std::holds_alternative<std::string>(data); }
  bool is_number() const { return std::holds_alternative<double>(data); }

  const JsonObject& as_object() const { return std::get<JsonObject>(data); }
  const JsonArray& as_array() const { return std::get<JsonArray>(data); }
  const std::string& as_string() const { return std::get<std::string>(data); }
  double as_number() const { return std::get<double>(data); }

  const JsonValue* find(const std::string& key) const {
    if (!is_object()) return nullptr;
    const auto& obj = as_object();
    auto it = obj.find(key);
    return (it == obj.end()) ? nullptr : &it->second;
  }
};

class JsonParser {
 public:
  explicit JsonParser(std::string src) : src_(std::move(src)) {}

  Result<JsonValue> parse() {
    skip_ws();
    auto val = parse_value();
    if (!val.ok()) return val;
    skip_ws();
    if (pos_ != src_.size()) {
      return Result<JsonValue>::Err(ErrorCode::CORRUPT_FORMAT,
                                    "unexpected trailing characters in JSON");
    }
    return val;
  }

 private:
  void skip_ws() {
    while (pos_ < src_.size() &&
           std::isspace(static_cast<unsigned char>(src_[pos_]))) {
      ++pos_;
    }
  }

  Result<JsonValue> parse_value() {
    skip_ws();
    if (pos_ >= src_.size()) {
      return Result<JsonValue>::Err(ErrorCode::CORRUPT_FORMAT, "unexpected EOF in JSON");
    }
    const char c = src_[pos_];
    if (c == '{') return parse_object();
    if (c == '[') return parse_array();
    if (c == '"') {
      auto s = parse_string();
      if (!s.ok()) return Result<JsonValue>::Err(s.error(), s.message());
      return Result<JsonValue>::Ok(JsonValue{std::move(s.value())});
    }
    if (c == 't' && src_.compare(pos_, 4, "true") == 0) {
      pos_ += 4;
      return Result<JsonValue>::Ok(JsonValue{true});
    }
    if (c == 'f' && src_.compare(pos_, 5, "false") == 0) {
      pos_ += 5;
      return Result<JsonValue>::Ok(JsonValue{false});
    }
    if (c == 'n' && src_.compare(pos_, 4, "null") == 0) {
      pos_ += 4;
      return Result<JsonValue>::Ok(JsonValue{nullptr});
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return parse_number();
    }
    return Result<JsonValue>::Err(ErrorCode::CORRUPT_FORMAT,
                                  std::string("unexpected JSON token: ") + c);
  }

  Result<std::string> parse_string() {
    if (src_[pos_] != '"') {
      return Result<std::string>::Err(ErrorCode::CORRUPT_FORMAT, "expected '\"'");
    }
    ++pos_;
    std::string out;
    while (pos_ < src_.size()) {
      const char c = src_[pos_++];
      if (c == '"') {
        return Result<std::string>::Ok(std::move(out));
      }
      if (c == '\\') {
        if (pos_ >= src_.size()) {
          return Result<std::string>::Err(ErrorCode::CORRUPT_FORMAT,
                                          "unterminated escape in JSON string");
        }
        const char esc = src_[pos_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (pos_ + 4 > src_.size()) {
              return Result<std::string>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "truncated \\u escape");
            }
            unsigned int cp = 0;
            for (int i = 0; i < 4; ++i) {
              const char h = src_[pos_++];
              cp <<= 4;
              if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
              else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(h - 'A' + 10);
              else {
                return Result<std::string>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "invalid hex in \\u escape");
              }
            }
            if (cp <= 0x7Fu) {
              out.push_back(static_cast<char>(cp));
            } else if (cp <= 0x7FFu) {
              out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
              out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            } else {
              out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
              out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
              out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
            break;
          }
          default:
            return Result<std::string>::Err(ErrorCode::CORRUPT_FORMAT,
                                            "unknown JSON escape");
        }
      } else {
        out.push_back(c);
      }
    }
    return Result<std::string>::Err(ErrorCode::CORRUPT_FORMAT, "unterminated JSON string");
  }

  Result<JsonValue> parse_number() {
    const size_t start = pos_;
    if (src_[pos_] == '-') ++pos_;
    while (pos_ < src_.size() &&
           (std::isdigit(static_cast<unsigned char>(src_[pos_])) || src_[pos_] == '.' ||
            src_[pos_] == 'e' || src_[pos_] == 'E' || src_[pos_] == '+' || src_[pos_] == '-')) {
      ++pos_;
    }
    try {
      const double v = std::stod(src_.substr(start, pos_ - start));
      return Result<JsonValue>::Ok(JsonValue{v});
    } catch (...) {
      return Result<JsonValue>::Err(ErrorCode::CORRUPT_FORMAT, "invalid JSON number");
    }
  }

  Result<JsonValue> parse_array() {
    ++pos_;  // '['
    JsonArray arr;
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == ']') {
      ++pos_;
      return Result<JsonValue>::Ok(JsonValue{std::move(arr)});
    }
    while (true) {
      auto elem = parse_value();
      if (!elem.ok()) return elem;
      arr.push_back(std::move(elem.value()));
      skip_ws();
      if (pos_ >= src_.size()) {
        return Result<JsonValue>::Err(ErrorCode::CORRUPT_FORMAT, "unterminated JSON array");
      }
      if (src_[pos_] == ']') {
        ++pos_;
        return Result<JsonValue>::Ok(JsonValue{std::move(arr)});
      }
      if (src_[pos_] != ',') {
        return Result<JsonValue>::Err(ErrorCode::CORRUPT_FORMAT, "expected ',' in JSON array");
      }
      ++pos_;
    }
  }

  Result<JsonValue> parse_object() {
    ++pos_;  // '{'
    JsonObject obj;
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == '}') {
      ++pos_;
      return Result<JsonValue>::Ok(JsonValue{std::move(obj)});
    }
    while (true) {
      skip_ws();
      if (pos_ >= src_.size() || src_[pos_] != '"') {
        return Result<JsonValue>::Err(ErrorCode::CORRUPT_FORMAT,
                                      "expected string key in JSON object");
      }
      auto key = parse_string();
      if (!key.ok()) return Result<JsonValue>::Err(key.error(), key.message());
      skip_ws();
      if (pos_ >= src_.size() || src_[pos_] != ':') {
        return Result<JsonValue>::Err(ErrorCode::CORRUPT_FORMAT, "expected ':' in JSON object");
      }
      ++pos_;
      auto val = parse_value();
      if (!val.ok()) return val;
      obj[std::move(key.value())] = std::move(val.value());
      skip_ws();
      if (pos_ >= src_.size()) {
        return Result<JsonValue>::Err(ErrorCode::CORRUPT_FORMAT, "unterminated JSON object");
      }
      if (src_[pos_] == '}') {
        ++pos_;
        return Result<JsonValue>::Ok(JsonValue{std::move(obj)});
      }
      if (src_[pos_] != ',') {
        return Result<JsonValue>::Err(ErrorCode::CORRUPT_FORMAT, "expected ',' in JSON object");
      }
      ++pos_;
    }
  }

  std::string src_;
  size_t pos_ = 0;
};

Result<std::vector<float>> read_f32_bin(const fs::path& path, size_t expected_elems) {
  if (expected_elems > std::numeric_limits<size_t>::max() / sizeof(float)) {
    return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                           "n_elems overflows size_t in " + path.string());
  }
  const size_t expected_bytes = expected_elems * sizeof(float);
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    return Result<std::vector<float>>::Err(ErrorCode::IO_ERROR,
                                           "failed to open tensor bin: " + path.string());
  }
  const std::streamsize bytes = ifs.tellg();
  if (bytes < 0 || static_cast<size_t>(bytes) != expected_bytes) {
    std::ostringstream oss;
    oss << "tensor bin byte size mismatch for " << path.string() << ": got " << bytes
        << ", expected " << expected_bytes;
    return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT, oss.str());
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<float> out(expected_elems);
  if (bytes > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), bytes)) {
    return Result<std::vector<float>>::Err(ErrorCode::IO_ERROR,
                                           "failed to read tensor bin: " + path.string());
  }
  return Result<std::vector<float>>::Ok(std::move(out));
}

Result<ParityDump> load_manifest_dump(const fs::path& manifest_path) {
  std::ifstream ifs(manifest_path);
  if (!ifs.is_open()) {
    return Result<ParityDump>::Err(ErrorCode::IO_ERROR,
                                   "failed to open manifest: " + manifest_path.string());
  }
  std::ostringstream buf;
  buf << ifs.rdbuf();

  JsonParser parser(buf.str());
  auto root_res = parser.parse();
  if (!root_res.ok()) {
    return Result<ParityDump>::Err(root_res.error(), root_res.message());
  }
  const JsonValue& root = root_res.value();
  if (!root.is_object()) {
    return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "manifest.json root must be an object");
  }

  ParityDump dump;
  if (const auto* pt = root.find("prompt_tokens"); pt != nullptr && pt->is_array()) {
    for (const auto& elem : pt->as_array()) {
      if (elem.is_number()) dump.prompt_tokens.push_back(static_cast<int32_t>(elem.as_number()));
    }
  }
  if (const auto* gt = root.find("generated_tokens"); gt != nullptr && gt->is_array()) {
    for (const auto& elem : gt->as_array()) {
      if (elem.is_number()) {
        dump.generated_tokens.push_back(static_cast<int32_t>(elem.as_number()));
      }
    }
  }

  const fs::path base_dir = manifest_path.parent_path();
  if (const auto* tensors = root.find("tensors"); tensors != nullptr && tensors->is_array()) {
    for (const auto& item : tensors->as_array()) {
      if (!item.is_object()) continue;
      const auto* dtype_v = item.find("dtype");
      if (dtype_v != nullptr && dtype_v->is_string() && dtype_v->as_string() != "f32") {
        continue;
      }
      const auto* name_v = item.find("name");
      const auto* file_v = item.find("file");
      const auto* step_v = item.find("step");
      const auto* n_elems_v = item.find("n_elems");
      if (!name_v || !name_v->is_string() || !file_v || !file_v->is_string() ||
          !n_elems_v || !n_elems_v->is_number()) {
        return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "manifest tensor entry missing required fields");
      }

      ParityTensor t;
      t.step = (step_v && step_v->is_number()) ? static_cast<int32_t>(step_v->as_number()) : 0;
      t.name = name_v->as_string();
      if (const auto* ne_v = item.find("ne"); ne_v && ne_v->is_array()) {
        const auto& arr = ne_v->as_array();
        for (size_t i = 0; i < std::min<size_t>(4, arr.size()); ++i) {
          if (arr[i].is_number()) {
            const double d = arr[i].as_number();
            if (!std::isfinite(d) || d < 0.0 ||
                d > static_cast<double>(std::numeric_limits<uint64_t>::max())) {
              return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT,
                                             "invalid negative or non-finite ne dimension");
            }
            t.shape[i] = static_cast<uint64_t>(d);
          }
        }
      }

      const double n_elems_d = n_elems_v->as_number();
      if (!std::isfinite(n_elems_d) || n_elems_d < 0.0 ||
          n_elems_d > static_cast<double>(std::numeric_limits<size_t>::max() / sizeof(float))) {
        return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "invalid negative or overflowing n_elems in manifest");
      }
      const size_t n_elems = static_cast<size_t>(n_elems_d);
      auto bin_res = read_f32_bin(base_dir / file_v->as_string(), n_elems);
      if (!bin_res.ok()) {
        return Result<ParityDump>::Err(bin_res.error(), bin_res.message());
      }
      t.data = std::move(bin_res.value());
      dump.tensors.push_back(std::move(t));
    }
  }

  return Result<ParityDump>::Ok(std::move(dump));
}

}  // namespace

Result<ParityDump> load_dump(const std::string& path) {
  std::error_code ec;
  const fs::path p(path);
  if (!fs::exists(p, ec)) {
    return Result<ParityDump>::Err(ErrorCode::IO_ERROR, "path does not exist: " + path);
  }
  if (fs::is_directory(p, ec)) {
    return load_manifest_dump(p / "manifest.json");
  }
  if (p.filename() == "manifest.json") {
    return load_manifest_dump(p);
  }
  return read_ajdump(path);
}

}  // namespace arcjet::parity
