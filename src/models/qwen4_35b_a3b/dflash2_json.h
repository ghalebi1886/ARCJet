#pragma once

// Ticket 07 (v15): minimal in-repo JSON reader for DFlash2 config.json and safetensors headers.
// Host-only, no third-party dependency. Strict enough to reject malformed/truncated inputs; not a
// general-purpose validator (unknown keys are ignored by callers).

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace arcjet::models::qwen4::dflash2_detail {

struct JsonValue {
  enum class Type : uint8_t { kNull, kBool, kNumber, kString, kArray, kObject };

  Type type = Type::kNull;
  bool bool_value = false;
  double number_value = 0.0;
  bool number_is_int = false;
  int64_t int_value = 0;
  std::string string_value;
  std::vector<JsonValue> array_value;
  std::vector<std::pair<std::string, JsonValue>> object_value;

  const JsonValue* find(const char* key) const noexcept {
    if (type != Type::kObject) return nullptr;
    for (const auto& kv : object_value) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }

  bool as_int64(int64_t* out) const noexcept {
    if (type != Type::kNumber || !number_is_int) return false;
    *out = int_value;
    return true;
  }

  bool as_double(double* out) const noexcept {
    if (type != Type::kNumber || number_is_int) return false;
    *out = number_value;
    return true;
  }

  bool as_number(double* out) const noexcept {
    if (type != Type::kNumber) return false;
    *out = number_is_int ? static_cast<double>(int_value) : number_value;
    return true;
  }

  bool as_bool(bool* out) const noexcept {
    if (type != Type::kBool) return false;
    *out = bool_value;
    return true;
  }
};

class JsonParser {
 public:
  JsonParser(const char* data, size_t size) : data_(data), size_(size) {}

  bool parse(JsonValue* out, std::string* error) {
    if (data_ == nullptr || out == nullptr) {
      if (error) *error = "null input";
      return false;
    }
    pos_ = 0;
    error_.clear();
    skip_ws();
    if (!parse_value(out, 0)) {
      if (error) *error = error_.empty() ? "invalid JSON" : error_;
      return false;
    }
    skip_ws();
    if (pos_ != size_) {
      if (error) *error = "trailing characters after JSON value";
      return false;
    }
    return true;
  }

 private:
  void skip_ws() noexcept {
    while (pos_ < size_) {
      const unsigned char c = static_cast<unsigned char>(data_[pos_]);
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool fail(const char* msg) {
    if (error_.empty()) error_ = msg;
    return false;
  }

  bool consume_literal(const char* lit) noexcept {
    size_t n = 0;
    while (lit[n] != '\0') ++n;
    if (size_ - pos_ < n) return false;
    for (size_t i = 0; i < n; ++i) {
      if (data_[pos_ + i] != lit[i]) return false;
    }
    pos_ += n;
    return true;
  }

  bool parse_value(JsonValue* out, uint32_t depth) {
    if (depth > 64u) return fail("JSON nesting too deep");
    skip_ws();
    if (pos_ >= size_) return fail("unexpected end of JSON");
    const char c = data_[pos_];
    if (c == 'n') {
      if (!consume_literal("null")) return fail("bad null literal");
      out->type = JsonValue::Type::kNull;
      return true;
    }
    if (c == 't') {
      if (!consume_literal("true")) return fail("bad true literal");
      out->type = JsonValue::Type::kBool;
      out->bool_value = true;
      return true;
    }
    if (c == 'f') {
      if (!consume_literal("false")) return fail("bad false literal");
      out->type = JsonValue::Type::kBool;
      out->bool_value = false;
      return true;
    }
    if (c == '"') {
      out->type = JsonValue::Type::kString;
      return parse_string(&out->string_value);
    }
    if (c == '[') {
      out->type = JsonValue::Type::kArray;
      return parse_array(out, depth);
    }
    if (c == '{') {
      out->type = JsonValue::Type::kObject;
      return parse_object(out, depth);
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      return parse_number(out);
    }
    return fail("unexpected character in JSON");
  }

  bool parse_string(std::string* out) {
    if (pos_ >= size_ || data_[pos_] != '"') return fail("expected string");
    ++pos_;
    out->clear();
    while (pos_ < size_) {
      const char c = data_[pos_++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20u) return fail("control character in string");
      if (c == '\\') {
        if (pos_ >= size_) return fail("unterminated escape");
        const char e = data_[pos_++];
        switch (e) {
          case '"': out->push_back('"'); break;
          case '\\': out->push_back('\\'); break;
          case '/': out->push_back('/'); break;
          case 'b': out->push_back('\b'); break;
          case 'f': out->push_back('\f'); break;
          case 'n': out->push_back('\n'); break;
          case 'r': out->push_back('\r'); break;
          case 't': out->push_back('\t'); break;
          case 'u': {
            if (size_ - pos_ < 4u) return fail("short \\u escape");
            uint32_t cp = 0u;
            for (int i = 0; i < 4; ++i) {
              const char h = data_[pos_++];
              cp <<= 4u;
              if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
              else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
              else return fail("bad \\u escape");
            }
            // Minimal UTF-8 encoding (BMP only; enough for config/tensor names).
            if (cp < 0x80u) {
              out->push_back(static_cast<char>(cp));
            } else if (cp < 0x800u) {
              out->push_back(static_cast<char>(0xC0u | (cp >> 6u)));
              out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            } else {
              out->push_back(static_cast<char>(0xE0u | (cp >> 12u)));
              out->push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
              out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
            break;
          }
          default: return fail("unsupported escape");
        }
      } else {
        out->push_back(c);
      }
    }
    return fail("unterminated string");
  }

  bool parse_number(JsonValue* out) {
    const size_t start = pos_;
    if (pos_ < size_ && data_[pos_] == '-') ++pos_;
    if (pos_ >= size_) return fail("truncated number");
    if (data_[pos_] == '0') {
      ++pos_;
    } else if (data_[pos_] >= '1' && data_[pos_] <= '9') {
      while (pos_ < size_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
    } else {
      return fail("invalid number");
    }
    bool is_float = false;
    if (pos_ < size_ && data_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= size_ || data_[pos_] < '0' || data_[pos_] > '9') return fail("bad fraction");
      while (pos_ < size_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
    }
    if (pos_ < size_ && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < size_ && (data_[pos_] == '+' || data_[pos_] == '-')) ++pos_;
      if (pos_ >= size_ || data_[pos_] < '0' || data_[pos_] > '9') return fail("bad exponent");
      while (pos_ < size_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
    }
    const std::string token(data_ + start, pos_ - start);
    out->type = JsonValue::Type::kNumber;
    out->number_is_int = !is_float;
    if (!is_float) {
      errno = 0;
      char* end = nullptr;
      const long long v = std::strtoll(token.c_str(), &end, 10);
      if (errno != 0 || end == nullptr || *end != '\0') return fail("integer out of range");
      out->int_value = static_cast<int64_t>(v);
      out->number_value = static_cast<double>(v);
    } else {
      errno = 0;
      char* end = nullptr;
      const double v = std::strtod(token.c_str(), &end);
      if (errno != 0 || end == nullptr || *end != '\0') return fail("bad floating number");
      out->number_value = v;
      out->int_value = 0;
    }
    return true;
  }

  bool parse_array(JsonValue* out, uint32_t depth) {
    if (pos_ >= size_ || data_[pos_] != '[') return fail("expected '['");
    ++pos_;
    out->type = JsonValue::Type::kArray;
    out->array_value.clear();
    skip_ws();
    if (pos_ < size_ && data_[pos_] == ']') {
      ++pos_;
      return true;
    }
    while (true) {
      JsonValue elem;
      if (!parse_value(&elem, depth + 1u)) return false;
      out->array_value.push_back(std::move(elem));
      skip_ws();
      if (pos_ >= size_) return fail("unterminated array");
      if (data_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (data_[pos_] == ']') {
        ++pos_;
        return true;
      }
      return fail("expected ',' or ']' in array");
    }
  }

  bool parse_object(JsonValue* out, uint32_t depth) {
    if (pos_ >= size_ || data_[pos_] != '{') return fail("expected '{'");
    ++pos_;
    out->type = JsonValue::Type::kObject;
    out->object_value.clear();
    skip_ws();
    if (pos_ < size_ && data_[pos_] == '}') {
      ++pos_;
      return true;
    }
    while (true) {
      skip_ws();
      if (pos_ >= size_ || data_[pos_] != '"') return fail("expected object key");
      std::string key;
      if (!parse_string(&key)) return false;
      skip_ws();
      if (pos_ >= size_ || data_[pos_] != ':') return fail("expected ':' after object key");
      ++pos_;
      JsonValue val;
      if (!parse_value(&val, depth + 1u)) return false;
      out->object_value.emplace_back(std::move(key), std::move(val));
      skip_ws();
      if (pos_ >= size_) return fail("unterminated object");
      if (data_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (data_[pos_] == '}') {
        ++pos_;
        return true;
      }
      return fail("expected ',' or '}' in object");
    }
  }

  const char* data_ = nullptr;
  size_t size_ = 0;
  size_t pos_ = 0;
  std::string error_;
};

}  // namespace arcjet::models::qwen4::dflash2_detail
