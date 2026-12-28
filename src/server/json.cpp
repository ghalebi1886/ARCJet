#include "json.h"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace arcjet::server {
namespace {

constexpr int kMaxJsonDepth = 256;

void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

void dump_string(std::string& out, std::string_view s) {
  out.push_back('"');
  for (unsigned char ch : s) {
    switch (ch) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (ch < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(ch));
          out += buf;
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  out.push_back('"');
}

void dump_value(std::string& out, const JsonValue& v) {
  switch (v.type()) {
    case JsonValue::Type::Null:
      out += "null";
      break;
    case JsonValue::Type::Bool:
      out += (v.as_bool() ? "true" : "false");
      break;
    case JsonValue::Type::Int:
      out += std::to_string(v.as_int());
      break;
    case JsonValue::Type::Double: {
      double d = v.as_double();
      if (!std::isfinite(d)) {
        out += "null";
      } else {
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        oss << std::setprecision(15) << d;
        out += oss.str();
      }
      break;
    }
    case JsonValue::Type::String:
      dump_string(out, v.as_string());
      break;
    case JsonValue::Type::Array: {
      out.push_back('[');
      const auto& arr = v.as_array();
      for (size_t i = 0; i < arr.size(); ++i) {
        if (i > 0) out.push_back(',');
        dump_value(out, arr[i]);
      }
      out.push_back(']');
      break;
    }
    case JsonValue::Type::Object: {
      out.push_back('{');
      const auto& obj = v.as_object();
      for (size_t i = 0; i < obj.size(); ++i) {
        if (i > 0) out.push_back(',');
        dump_string(out, obj[i].first);
        out.push_back(':');
        dump_value(out, obj[i].second);
      }
      out.push_back('}');
      break;
    }
  }
}

class JsonParser {
 public:
  JsonParser(std::string_view input, size_t max_values) : s_(input), pos_(0), values_left_(max_values) {}

  Result<JsonValue> parse_root() {
    skip_ws();
    auto val = parse_value(0);
    if (!val.ok()) return val;
    skip_ws();
    if (pos_ != s_.size()) {
      return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT,
                                    "Unexpected trailing characters in JSON");
    }
    return val;
  }

 private:
  void skip_ws() noexcept {
    while (pos_ < s_.size()) {
      char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool parse_hex4(uint32_t& out) noexcept {
    if (pos_ + 4 > s_.size()) return false;
    uint32_t val = 0;
    for (int i = 0; i < 4; ++i) {
      char c = s_[pos_++];
      val <<= 4;
      if (c >= '0' && c <= '9') {
        val |= static_cast<uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        val |= static_cast<uint32_t>(10 + (c - 'a'));
      } else if (c >= 'A' && c <= 'F') {
        val |= static_cast<uint32_t>(10 + (c - 'A'));
      } else {
        return false;
      }
    }
    out = val;
    return true;
  }

  Result<std::string> parse_string() {
    if (pos_ >= s_.size() || s_[pos_] != '"') {
      return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT, "Expected '\"'");
    }
    ++pos_;
    std::string out;
    while (pos_ < s_.size()) {
      // Fast-path: bulk scan contiguous unescaped ASCII/UTF-8 bytes >= 0x20.
      const size_t span_start = pos_;
      while (pos_ < s_.size()) {
        unsigned char c = static_cast<unsigned char>(s_[pos_]);
        if (c == '"' || c == '\\' || c < 0x20u) break;
        ++pos_;
      }
      if (pos_ > span_start) {
        out.append(s_.data() + span_start, pos_ - span_start);
      }
      if (pos_ >= s_.size()) break;
      unsigned char c = static_cast<unsigned char>(s_[pos_++]);
      if (c == '"') {
        return Result<std::string>::Ok(std::move(out));
      }
      if (c < 0x20u) {
        return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT,
                                        "Unescaped control character in JSON string");
      }
      if (pos_ >= s_.size()) {
        return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT,
                                        "Unterminated escape in JSON string");
      }
      char esc = s_[pos_++];
      switch (esc) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          uint32_t cp = 0;
          if (!parse_hex4(cp)) {
            return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT,
                                            "Invalid \\uXXXX escape in JSON string");
          }
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
              return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "Lone high surrogate in JSON string");
            }
            pos_ += 2;
            uint32_t low = 0;
            if (!parse_hex4(low) || low < 0xDC00u || low > 0xDFFFu) {
              return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "Invalid low surrogate in JSON string");
            }
            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT,
                                            "Unexpected low surrogate in JSON string");
          }
          append_utf8(out, cp);
          break;
        }
        default:
          return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT,
                                          "Invalid escape sequence in JSON string");
      }
    }
    return Result<std::string>::Err(ErrorCode::INVALID_ARGUMENT, "Unterminated JSON string");
  }

  Result<JsonValue> parse_number() {
    const size_t start = pos_;
    if (pos_ < s_.size() && s_[pos_] == '-') {
      ++pos_;
    }
    if (pos_ >= s_.size()) {
      return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT, "Invalid JSON number");
    }
    if (s_[pos_] == '0') {
      ++pos_;
      if (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
        return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT,
                                        "Leading zero in JSON number");
      }
    } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
        ++pos_;
      }
    } else {
      return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT, "Invalid JSON number");
    }

    bool is_float = false;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
        return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT,
                                        "Missing fraction digits in JSON number");
      }
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
        ++pos_;
      }
    }

    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) {
        ++pos_;
      }
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
        return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT,
                                        "Missing exponent digits in JSON number");
      }
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
        ++pos_;
      }
    }

    std::string_view num_sv = s_.substr(start, pos_ - start);
    if (!is_float) {
      int64_t ival = 0;
      auto [ptr, ec] = std::from_chars(num_sv.data(), num_sv.data() + num_sv.size(), ival);
      if (ec == std::errc() && ptr == num_sv.data() + num_sv.size()) {
        return Result<JsonValue>::Ok(JsonValue(ival));
      }
    }

    std::string tmp(num_sv);
    char* end_ptr = nullptr;
    double dval = std::strtod(tmp.c_str(), &end_ptr);
    if (end_ptr != tmp.c_str() + tmp.size() || !std::isfinite(dval)) {
      return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT,
                                    "Out-of-range JSON number");
    }
    return Result<JsonValue>::Ok(JsonValue(dval));
  }

  Result<JsonValue> parse_value(int depth) {
    if (depth > kMaxJsonDepth) {
      return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT,
                                    "JSON nesting depth exceeds limit");
    }
    if (values_left_ == 0u) {
      return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT, "JSON holds too many values");
    }
    --values_left_;
    skip_ws();
    if (pos_ >= s_.size()) {
      return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT, "Unexpected end of JSON");
    }

    char c = s_[pos_];
    if (c == 'n') {
      if (s_.substr(pos_, 4) == "null") {
        pos_ += 4;
        return Result<JsonValue>::Ok(JsonValue(nullptr));
      }
      return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT, "Invalid JSON literal");
    }
    if (c == 't') {
      if (s_.substr(pos_, 4) == "true") {
        pos_ += 4;
        return Result<JsonValue>::Ok(JsonValue(true));
      }
      return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT, "Invalid JSON literal");
    }
    if (c == 'f') {
      if (s_.substr(pos_, 5) == "false") {
        pos_ += 5;
        return Result<JsonValue>::Ok(JsonValue(false));
      }
      return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT, "Invalid JSON literal");
    }
    if (c == '"') {
      auto str = parse_string();
      if (!str.ok()) return Result<JsonValue>::Err(str.error(), str.message());
      return Result<JsonValue>::Ok(JsonValue(std::move(str.value())));
    }
    if (c == '[') {
      ++pos_;
      skip_ws();
      JsonValue::Array arr;
      if (pos_ < s_.size() && s_[pos_] == ']') {
        ++pos_;
        return Result<JsonValue>::Ok(JsonValue(std::move(arr)));
      }
      while (true) {
        auto elem = parse_value(depth + 1);
        if (!elem.ok()) return elem;
        arr.push_back(std::move(elem.value()));
        skip_ws();
        if (pos_ >= s_.size()) {
          return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT, "Unterminated JSON array");
        }
        if (s_[pos_] == ']') {
          ++pos_;
          return Result<JsonValue>::Ok(JsonValue(std::move(arr)));
        }
        if (s_[pos_] != ',') {
          return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT,
                                        "Expected ',' or ']' in JSON array");
        }
        ++pos_;
      }
    }
    if (c == '{') {
      ++pos_;
      skip_ws();
      JsonValue::Object obj;
      if (pos_ < s_.size() && s_[pos_] == '}') {
        ++pos_;
        return Result<JsonValue>::Ok(JsonValue(std::move(obj)));
      }
      while (true) {
        skip_ws();
        auto key = parse_string();
        if (!key.ok()) return Result<JsonValue>::Err(key.error(), key.message());
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != ':') {
          return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT,
                                        "Expected ':' after JSON object key");
        }
        ++pos_;
        auto val = parse_value(depth + 1);
        if (!val.ok()) return val;
        obj.emplace_back(std::move(key.value()), std::move(val.value()));
        skip_ws();
        if (pos_ >= s_.size()) {
          return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT, "Unterminated JSON object");
        }
        if (s_[pos_] == '}') {
          ++pos_;
          return Result<JsonValue>::Ok(JsonValue(std::move(obj)));
        }
        if (s_[pos_] != ',') {
          return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT,
                                        "Expected ',' or '}' in JSON object");
        }
        ++pos_;
      }
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      return parse_number();
    }
    return Result<JsonValue>::Err(ErrorCode::INVALID_ARGUMENT, "Unexpected character in JSON");
  }

  std::string_view s_;
  size_t pos_;
  size_t values_left_;
};

}  // namespace

JsonValue::JsonValue(uint64_t v) {
  if (v <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    data_ = static_cast<int64_t>(v);
  } else {
    data_ = static_cast<double>(v);
  }
}

JsonValue::Type JsonValue::type() const noexcept {
  return static_cast<Type>(data_.index());
}

bool JsonValue::as_bool() const {
  return std::get<bool>(data_);
}

int64_t JsonValue::as_int() const {
  if (is_int()) return std::get<int64_t>(data_);
  return static_cast<int64_t>(std::get<double>(data_));
}

double JsonValue::as_double() const {
  if (is_int()) return static_cast<double>(std::get<int64_t>(data_));
  return std::get<double>(data_);
}

const std::string& JsonValue::as_string() const {
  return std::get<std::string>(data_);
}

const JsonValue::Array& JsonValue::as_array() const {
  return std::get<Array>(data_);
}

JsonValue::Array& JsonValue::as_array() {
  return std::get<Array>(data_);
}

const JsonValue::Object& JsonValue::as_object() const {
  return std::get<Object>(data_);
}

JsonValue::Object& JsonValue::as_object() {
  return std::get<Object>(data_);
}

const JsonValue* JsonValue::find(std::string_view key) const noexcept {
  if (!is_object()) return nullptr;
  const auto& obj = std::get<Object>(data_);
  for (auto it = obj.rbegin(); it != obj.rend(); ++it) {
    if (it->first == key) return &it->second;
  }
  return nullptr;
}

JsonValue* JsonValue::find_mut(std::string_view key) noexcept {
  if (!is_object()) return nullptr;
  auto& obj = std::get<Object>(data_);
  for (auto it = obj.rbegin(); it != obj.rend(); ++it) {
    if (it->first == key) return &it->second;
  }
  return nullptr;
}

void JsonValue::set(std::string key, JsonValue val) {
  if (!is_object()) {
    data_ = Object{};
  }
  auto& obj = std::get<Object>(data_);
  for (auto& [k, v] : obj) {
    if (k == key) {
      v = std::move(val);
      return;
    }
  }
  obj.emplace_back(std::move(key), std::move(val));
}

std::string JsonValue::dump() const {
  std::string out;
  dump_value(out, *this);
  return out;
}

Result<JsonValue> JsonValue::parse(std::string_view input) {
  return parse(input, std::numeric_limits<size_t>::max());
}

Result<JsonValue> JsonValue::parse(std::string_view input, size_t max_values) {
  JsonParser parser(input, max_values);
  return parser.parse_root();
}

}  // namespace arcjet::server
