#include "encoder_weights.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>

namespace arcjet::vision {

// ---------------------------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------------------------

const JsonValue* JsonValue::find(const std::string& key) const {
  for (const auto& kv : object) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

bool JsonValue::as_uint64(uint64_t* out) const {
  if (kind != Kind::kNumber || number < 0.0 || number > 1.8e19) return false;
  *out = static_cast<uint64_t>(number);
  return true;
}

namespace {

class Parser {
 public:
  explicit Parser(const std::string& text) : s_(text) {}

  bool parse(JsonValue* out) {
    if (!value(out)) return false;
    ws();
    if (i_ != s_.size()) return fail("trailing characters");
    return true;
  }
  const std::string& error() const { return err_; }

 private:
  bool fail(const std::string& msg) {
    if (err_.empty()) err_ = msg + " at offset " + std::to_string(i_);
    return false;
  }
  void ws() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) {
      ++i_;
    }
  }
  bool lit(const char* text) {
    const size_t n = std::strlen(text);
    if (s_.compare(i_, n, text) != 0) return fail("bad literal");
    i_ += n;
    return true;
  }
  bool hex4(uint32_t* out) {
    if (i_ + 4 > s_.size()) return fail("short \\u escape");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = s_[i_ + static_cast<size_t>(k)];
      v <<= 4;
      if (c >= '0' && c <= '9') {
        v |= static_cast<uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        v |= static_cast<uint32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        v |= static_cast<uint32_t>(c - 'A' + 10);
      } else {
        return fail("bad \\u escape");
      }
    }
    i_ += 4;
    *out = v;
    return true;
  }
  static void utf8(uint32_t cp, std::string* out) {
    if (cp < 0x80) {
      out->push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }
  bool string_lit(std::string* out) {
    if (i_ >= s_.size() || s_[i_] != '"') return fail("expected string");
    ++i_;
    out->clear();
    while (true) {
      if (i_ >= s_.size()) return fail("unterminated string");
      const unsigned char c = static_cast<unsigned char>(s_[i_++]);
      if (c == '"') return true;
      if (c < 0x20) return fail("control character in string");
      if (c != '\\') {
        out->push_back(static_cast<char>(c));
        continue;
      }
      if (i_ >= s_.size()) return fail("unterminated escape");
      const char e = s_[i_++];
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
          uint32_t cp = 0;
          if (!hex4(&cp)) return false;
          if (cp >= 0xD800 && cp <= 0xDBFF && i_ + 1 < s_.size() && s_[i_] == '\\' &&
              s_[i_ + 1] == 'u') {
            i_ += 2;
            uint32_t lo = 0;
            if (!hex4(&lo)) return false;
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          utf8(cp, out);
          break;
        }
        default:
          return fail("bad escape");
      }
    }
  }
  // Recursion limit: a safetensors header needs 3 levels, the golden manifest a few more.
  static constexpr int kMaxDepth = 32;

  bool value(JsonValue* out) {
    if (depth_ == kMaxDepth) return fail("nested too deeply");
    ++depth_;
    const bool ok = any_value(out);
    --depth_;
    return ok;
  }
  bool any_value(JsonValue* out) {
    ws();
    if (i_ >= s_.size()) return fail("unexpected end");
    const char c = s_[i_];
    if (c == '{') {
      ++i_;
      out->kind = JsonValue::Kind::kObject;
      ws();
      if (i_ < s_.size() && s_[i_] == '}') {
        ++i_;
        return true;
      }
      while (true) {
        ws();
        std::string key;
        if (!string_lit(&key)) return false;
        ws();
        if (i_ >= s_.size() || s_[i_] != ':') return fail("expected ':'");
        ++i_;
        JsonValue v;
        if (!value(&v)) return false;
        out->object.emplace_back(std::move(key), std::move(v));
        ws();
        if (i_ >= s_.size()) return fail("unterminated object");
        if (s_[i_] == ',') {
          ++i_;
          continue;
        }
        if (s_[i_] == '}') {
          ++i_;
          return true;
        }
        return fail("expected ',' or '}'");
      }
    }
    if (c == '[') {
      ++i_;
      out->kind = JsonValue::Kind::kArray;
      ws();
      if (i_ < s_.size() && s_[i_] == ']') {
        ++i_;
        return true;
      }
      while (true) {
        JsonValue v;
        if (!value(&v)) return false;
        out->array.push_back(std::move(v));
        ws();
        if (i_ >= s_.size()) return fail("unterminated array");
        if (s_[i_] == ',') {
          ++i_;
          continue;
        }
        if (s_[i_] == ']') {
          ++i_;
          return true;
        }
        return fail("expected ',' or ']'");
      }
    }
    if (c == '"') {
      out->kind = JsonValue::Kind::kString;
      return string_lit(&out->str);
    }
    if (c == 't') {
      out->kind = JsonValue::Kind::kBool;
      out->boolean = true;
      return lit("true");
    }
    if (c == 'f') {
      out->kind = JsonValue::Kind::kBool;
      out->boolean = false;
      return lit("false");
    }
    if (c == 'n') {
      out->kind = JsonValue::Kind::kNull;
      return lit("null");
    }
    const size_t start = i_;
    if (c == '-' || c == '+') ++i_;
    while (i_ < s_.size() && (std::strchr("0123456789.eE+-", s_[i_]) != nullptr)) ++i_;
    if (i_ == start) return fail("unexpected character");
    const std::string num = s_.substr(start, i_ - start);
    char* end = nullptr;
    out->number = std::strtod(num.c_str(), &end);
    if (end == nullptr || *end != '\0') return fail("bad number");
    out->kind = JsonValue::Kind::kNumber;
    return true;
  }

  const std::string& s_;
  size_t i_ = 0;
  int depth_ = 0;
  std::string err_;
};

}  // namespace

bool json_parse(const std::string& text, JsonValue* out, std::string* error) {
  Parser p(text);
  if (!p.parse(out)) {
    if (error != nullptr) *error = p.error();
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------------------------

float bf16_to_f32(uint16_t b) {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

float f16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      int e = -14;
      uint32_t m = mant;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | ((m & 0x03FFu) << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

uint16_t f32_to_f16_rne(float f) {
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t abs_x = x & 0x7FFFFFFFu;
  if (abs_x >= 0x7F800000u) return static_cast<uint16_t>(sign | ((abs_x > 0x7F800000u) ? 0x7E00u : 0x7C00u));
  if (abs_x < 0x33000000u) return static_cast<uint16_t>(sign);  // below half of the smallest subnormal
  int exp = static_cast<int>((abs_x >> 23) & 0xFFu) - 127 + 15;
  const uint32_t mant = (abs_x & 0x007FFFFFu) | 0x00800000u;
  if (exp <= 0) {
    const int shift = 14 - exp;
    if (shift > 24) return static_cast<uint16_t>(sign);
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t q = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    const uint32_t up = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(sign | (q + up));
  }
  const uint32_t q = (mant >> 13) & 0x3FFu;
  const uint32_t rem = mant & 0x1FFFu;
  const uint32_t up = (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) ? 1u : 0u;
  uint32_t h = (static_cast<uint32_t>(exp) << 10) + q + up;
  if (h >= 0x7C00u) h = 0x7C00u;  // rounds up to infinity
  return static_cast<uint16_t>(sign | h);
}

WeightFile::~WeightFile() {
  if (map_ != nullptr) ::munmap(map_, size_);
}

void WeightFile::drop(size_t tensor) const {
  // Whole pages, rounded outwards: a neighbour's page is simply read again.
  const auto page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
  const size_t begin = refs_[tensor].begin / page * page;
  (void)::madvise(map_ + begin, refs_[tensor].begin + refs_[tensor].elements * 2 - begin, MADV_DONTNEED);
}

bool WeightFile::open(const std::string& path, std::string* error) {
  auto fail = [error](const std::string& msg) {
    if (error != nullptr) *error = msg;
    return false;
  };

  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return fail("cannot open " + path + ": " + std::strerror(errno));
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < 8) {
    ::close(fd);
    return fail("not a safetensors file (too short): " + path);
  }
  const auto size = static_cast<size_t>(st.st_size);
  void* map = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (map == MAP_FAILED) return fail("mmap failed for " + path + ": " + std::strerror(errno));
  if (map_ != nullptr) ::munmap(map_, size_);
  map_ = static_cast<unsigned char*>(map);
  size_ = size;

  uint64_t header_len = 0;
  for (int k = 7; k >= 0; --k) {
    header_len = (header_len << 8) | map_[static_cast<size_t>(k)];
  }
  if (header_len == 0 || header_len > size_ - 8) return fail("bad safetensors header length");
  const std::string header(reinterpret_cast<const char*>(map_ + 8), header_len);
  JsonValue root;
  std::string jerr;
  if (!json_parse(header, &root, &jerr)) return fail("bad safetensors header: " + jerr);
  if (root.kind != JsonValue::Kind::kObject) return fail("safetensors header is not an object");
  const size_t data_base = 8 + static_cast<size_t>(header_len);

  // Expected tensor table: every tensor of this checkpoint, with its shape.
  struct Expect {
    std::string name;
    std::vector<uint32_t> shape;
  };
  std::vector<Expect> expect;
  const auto add = [&expect](std::string name, std::vector<uint32_t> shape) {
    expect.push_back({std::move(name), std::move(shape)});
  };
  const uint32_t C = Geometry::kWidth;
  const uint32_t M = Geometry::kMlp;
  add("patch_embed.proj.weight", {C, Geometry::kInChannels, Geometry::kTemporalPatch, Geometry::kPatch, Geometry::kPatch});
  add("patch_embed.proj.bias", {C});
  add("pos_embed.weight", {Geometry::kPosRows, C});
  for (uint32_t l = 0; l < Geometry::kDepth; ++l) {
    const std::string p = "blocks." + std::to_string(l) + ".";
    add(p + "norm1.weight", {C});
    add(p + "norm1.bias", {C});
    add(p + "norm2.weight", {C});
    add(p + "norm2.bias", {C});
    add(p + "attn.qkv.weight", {3 * C, C});
    add(p + "attn.qkv.bias", {3 * C});
    add(p + "attn.proj.weight", {C, C});
    add(p + "attn.proj.bias", {C});
    add(p + "mlp.linear_fc1.weight", {M, C});
    add(p + "mlp.linear_fc1.bias", {M});
    add(p + "mlp.linear_fc2.weight", {C, M});
    add(p + "mlp.linear_fc2.bias", {C});
  }
  add("merger.norm.weight", {C});
  add("merger.norm.bias", {C});
  add("merger.linear_fc1.weight", {Geometry::kMergerIn, Geometry::kMergerIn});
  add("merger.linear_fc1.bias", {Geometry::kMergerIn});
  add("merger.linear_fc2.weight", {Geometry::kOutWidth, Geometry::kMergerIn});
  add("merger.linear_fc2.bias", {Geometry::kOutWidth});
  if (expect.size() != Geometry::kTensors || expect.size() != kCount) return fail("internal: expected tensor table size");

  std::map<std::string, size_t> index;
  for (size_t i = 0; i < expect.size(); ++i) index.emplace(expect[i].name, i);
  std::vector<Ref> refs(expect.size());
  std::vector<std::string> unexpected;
  uint32_t seen = 0;
  for (const auto& kv : root.object) {
    if (kv.first == "__metadata__") continue;
    ++seen;
    const JsonValue& tv = kv.second;
    const JsonValue* dtype = tv.find("dtype");
    const JsonValue* shape = tv.find("shape");
    const JsonValue* offs = tv.find("data_offsets");
    if (dtype == nullptr || shape == nullptr || offs == nullptr || dtype->str != "BF16" ||
        shape->kind != JsonValue::Kind::kArray || offs->array.size() != 2) {
      return fail("unsupported tensor entry: " + kv.first);
    }
    // Checkpoint names carry the "model.visual." prefix; the table below uses the module's own
    // names (as load_state_dict sees them).
    const std::string prefix = "model.visual.";
    const std::string name =
        kv.first.compare(0, prefix.size(), prefix) == 0 ? kv.first.substr(prefix.size()) : kv.first;
    const auto it = index.find(name);
    if (it == index.end()) {
      unexpected.push_back(kv.first);
      continue;
    }
    const Expect& e = expect[it->second];
    if (shape->array.size() != e.shape.size()) return fail("rank mismatch for " + kv.first);
    uint64_t numel = 1;
    for (size_t d = 0; d < e.shape.size(); ++d) {
      const double v = shape->array[d].number;
      if (v != static_cast<double>(e.shape[d])) return fail("shape mismatch for " + kv.first);
      numel *= e.shape[d];
    }
    uint64_t begin = 0, end = 0;
    if (!offs->array[0].as_uint64(&begin) || !offs->array[1].as_uint64(&end) || end < begin ||
        end - begin != numel * 2 || data_base + end > size_) {
      return fail("bad data_offsets for " + kv.first);
    }
    refs[it->second] = {data_base + static_cast<size_t>(begin), static_cast<size_t>(numel), true};
  }
  if (!unexpected.empty()) return fail("unexpected tensors: " + unexpected.front());
  for (size_t i = 0; i < refs.size(); ++i) {
    if (!refs[i].present) return fail("missing tensor: " + expect[i].name);
  }
  if (seen != Geometry::kTensors) {
    return fail("expected " + std::to_string(Geometry::kTensors) + " tensors, found " +
                std::to_string(seen));
  }

  refs_ = std::move(refs);
  return true;
}

bool Weights::load(const std::string& path, std::string* error) {
  WeightFile file;
  if (!file.open(path, error)) return false;
  load(file);
  return true;
}

void Weights::load(const WeightFile& file) {
  size_t total = 0;
  for (size_t i = 0; i < WeightFile::kCount; ++i) total += file.elements(i);
  arena_.assign(total, 0.0f);
  std::vector<const float*> ptr(WeightFile::kCount, nullptr);
  size_t cursor = 0;
  for (size_t i = 0; i < WeightFile::kCount; ++i) {
    const size_t n = file.elements(i);
    float* dst = arena_.data() + cursor;
    const unsigned char* src = file.bf16(i);
    for (size_t k = 0; k < n; ++k) {
      uint16_t b;
      std::memcpy(&b, src + k * 2, sizeof(b));
      dst[k] = bf16_to_f32(b);
    }
    file.drop(i);
    ptr[i] = dst;
    cursor += n;
  }

  tensor_count_ = Geometry::kTensors;
  patch_w = ptr[0];
  patch_b = ptr[1];
  pos_embed = ptr[2];
  layers.assign(Geometry::kDepth, LayerWeights{});
  for (uint32_t l = 0; l < Geometry::kDepth; ++l) {
    const size_t base = 3 + static_cast<size_t>(l) * 12;
    LayerWeights& lw = layers[l];
    lw.norm1_w = ptr[base + 0];
    lw.norm1_b = ptr[base + 1];
    lw.norm2_w = ptr[base + 2];
    lw.norm2_b = ptr[base + 3];
    lw.qkv_w = ptr[base + 4];
    lw.qkv_b = ptr[base + 5];
    lw.proj_w = ptr[base + 6];
    lw.proj_b = ptr[base + 7];
    lw.fc1_w = ptr[base + 8];
    lw.fc1_b = ptr[base + 9];
    lw.fc2_w = ptr[base + 10];
    lw.fc2_b = ptr[base + 11];
  }
  const size_t mb = 3 + static_cast<size_t>(Geometry::kDepth) * 12;
  merger_norm_w = ptr[mb + 0];
  merger_norm_b = ptr[mb + 1];
  merger_fc1_w = ptr[mb + 2];
  merger_fc1_b = ptr[mb + 3];
  merger_fc2_w = ptr[mb + 4];
  merger_fc2_b = ptr[mb + 5];
  tensors_ = std::move(ptr);
}

}  // namespace arcjet::vision
