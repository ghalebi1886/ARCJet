#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "arcjet/types.h"

namespace arcjet::server {

/// Minimal RFC 8259 JSON value representation with deterministic object key ordering.
class JsonValue {
 public:
  enum class Type {
    Null,
    Bool,
    Int,
    Double,
    String,
    Array,
    Object,
  };

  using Array = std::vector<JsonValue>;
  using Object = std::vector<std::pair<std::string, JsonValue>>;

  JsonValue() : data_(std::nullptr_t{}) {}
  JsonValue(std::nullptr_t) : data_(std::nullptr_t{}) {}
  explicit JsonValue(bool v) : data_(v) {}
  explicit JsonValue(int v) : data_(static_cast<int64_t>(v)) {}
  explicit JsonValue(int64_t v) : data_(v) {}
  explicit JsonValue(uint32_t v) : data_(static_cast<int64_t>(v)) {}
  explicit JsonValue(uint64_t v);
  explicit JsonValue(double v) : data_(v) {}
  explicit JsonValue(std::string v) : data_(std::move(v)) {}
  explicit JsonValue(const char* v) : data_(std::string(v ? v : "")) {}
  explicit JsonValue(std::string_view v) : data_(std::string(v)) {}
  explicit JsonValue(Array v) : data_(std::move(v)) {}
  explicit JsonValue(Object v) : data_(std::move(v)) {}

  Type type() const noexcept;
  bool is_null() const noexcept { return type() == Type::Null; }
  bool is_bool() const noexcept { return type() == Type::Bool; }
  bool is_int() const noexcept { return type() == Type::Int; }
  bool is_number() const noexcept { return type() == Type::Int || type() == Type::Double; }
  bool is_string() const noexcept { return type() == Type::String; }
  bool is_array() const noexcept { return type() == Type::Array; }
  bool is_object() const noexcept { return type() == Type::Object; }

  bool as_bool() const;
  int64_t as_int() const;
  double as_double() const;
  const std::string& as_string() const;
  const Array& as_array() const;
  Array& as_array();
  const Object& as_object() const;
  Object& as_object();

  /// Looks up a key in an Object; returns nullptr if not an Object or key is absent.
  const JsonValue* find(std::string_view key) const noexcept;
  JsonValue* find_mut(std::string_view key) noexcept;

  /// Inserts or replaces a key in an Object.
  void set(std::string key, JsonValue val);

  /// Serializes this value as compact RFC 8259 JSON.
  std::string dump() const;

  /// Parses an RFC 8259 JSON document. Rejects trailing characters and nesting > 256.
  static Result<JsonValue> parse(std::string_view input);
  /// The same, refusing documents with more than `max_values` values: a body of `0,0,0,...` takes
  /// many times its own size in memory.
  static Result<JsonValue> parse(std::string_view input, size_t max_values);

 private:
  std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> data_;
};

}  // namespace arcjet::server
