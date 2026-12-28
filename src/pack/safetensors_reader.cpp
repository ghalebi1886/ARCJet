#include "arcjet/safetensors_reader.h"
#include "arcjet/checksum.h"

#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>

namespace arcjet::pack {

namespace {

// -----------------------------------------------------------------------------
// Minimal Zero-Dependency JSON Parser
// -----------------------------------------------------------------------------

struct JsonVal {
  enum Kind { J_NULL, J_BOOL, J_INT, J_DOUBLE, J_STRING, J_ARRAY, J_OBJECT };
  Kind kind = J_NULL;
  bool bval = false;
  int64_t ival = 0;
  uint64_t uval = 0;
  double dval = 0.0;
  std::string sval;
  std::vector<JsonVal> arr;
  std::vector<std::pair<std::string, JsonVal>> obj;

  const JsonVal* get(const std::string& k) const {
    if (kind != J_OBJECT) return nullptr;
    for (const auto& kv : obj) {
      if (kv.first == k) return &kv.second;
    }
    return nullptr;
  }
};

struct JsonParser {
  const char* p = nullptr;
  const char* end = nullptr;

  void skip_ws() {
    while (p < end && std::isspace(static_cast<unsigned char>(*p))) ++p;
  }

  bool parse_str(std::string& out) {
    skip_ws();
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end) {
      char c = *p++;
      if (c == '"') return true;
      if (c == '\\') {
        if (p >= end) return false;
        char e = *p++;
        switch (e) {
          case '"':
          case '\\':
          case '/':
            out.push_back(e);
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
            if (p + 4 > end) return false;
            unsigned cp = 0;
            for (int i = 0; i < 4; ++i) {
              char h = p[i];
              cp <<= 4;
              if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
              else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
              else return false;
            }
            p += 4;
            if (cp < 0x80) {
              out.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            break;
          }
          default:
            out.push_back(e);
            break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool parse_val(JsonVal& v, int depth = 0) {
    if (depth > 256) return false;
    skip_ws();
    if (p >= end) return false;
    char c = *p;
    if (c == '"') {
      v.kind = JsonVal::J_STRING;
      return parse_str(v.sval);
    }
    if (c == '{') {
      v.kind = JsonVal::J_OBJECT;
      ++p;
      skip_ws();
      if (p < end && *p == '}') {
        ++p;
        return true;
      }
      while (p < end) {
        std::string key;
        if (!parse_str(key)) return false;
        skip_ws();
        if (p >= end || *p != ':') return false;
        ++p;
        JsonVal child;
        if (!parse_val(child, depth + 1)) return false;
        v.obj.emplace_back(std::move(key), std::move(child));
        skip_ws();
        if (p < end && *p == ',') {
          ++p;
          continue;
        }
        if (p < end && *p == '}') {
          ++p;
          return true;
        }
        return false;
      }
      return false;
    }
    if (c == '[') {
      v.kind = JsonVal::J_ARRAY;
      ++p;
      skip_ws();
      if (p < end && *p == ']') {
        ++p;
        return true;
      }
      while (p < end) {
        JsonVal child;
        if (!parse_val(child, depth + 1)) return false;
        v.arr.push_back(std::move(child));
        skip_ws();
        if (p < end && *p == ',') {
          ++p;
          continue;
        }
        if (p < end && *p == ']') {
          ++p;
          return true;
        }
        return false;
      }
      return false;
    }
    if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
      p += 4;
      v.kind = JsonVal::J_BOOL;
      v.bval = true;
      return true;
    }
    if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
      p += 5;
      v.kind = JsonVal::J_BOOL;
      v.bval = false;
      return true;
    }
    if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
      p += 4;
      v.kind = JsonVal::J_NULL;
      return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      const char* start = p;
      bool is_float = false;
      if (*p == '-') ++p;
      while (p < end && std::isdigit(static_cast<unsigned char>(*p))) ++p;
      if (p < end && *p == '.') {
        is_float = true;
        ++p;
        while (p < end && std::isdigit(static_cast<unsigned char>(*p))) ++p;
      }
      if (p < end && (*p == 'e' || *p == 'E')) {
        is_float = true;
        ++p;
        if (p < end && (*p == '+' || *p == '-')) ++p;
        while (p < end && std::isdigit(static_cast<unsigned char>(*p))) ++p;
      }
      std::string num(start, static_cast<size_t>(p - start));
      if (is_float) {
        v.kind = JsonVal::J_DOUBLE;
        v.dval = std::strtod(num.c_str(), nullptr);
      } else {
        v.kind = JsonVal::J_INT;
        if (num[0] == '-') {
          v.ival = std::strtoll(num.c_str(), nullptr, 10);
          v.uval = static_cast<uint64_t>(v.ival);
        } else {
          v.uval = std::strtoull(num.c_str(), nullptr, 10);
          v.ival = static_cast<int64_t>(v.uval);
        }
        v.dval = static_cast<double>(v.uval);
      }
      return true;
    }
    return false;
  }
};

bool parse_json(const std::string& text, JsonVal& root) {
  JsonParser jp{text.data(), text.data() + text.size()};
  return jp.parse_val(root);
}

SafetensorsDType parse_st_dtype(const std::string& s) {
  if (s == "F32") return SafetensorsDType::F32;
  if (s == "F16") return SafetensorsDType::F16;
  if (s == "BF16") return SafetensorsDType::BF16;
  if (s == "F8_E4M3") return SafetensorsDType::F8_E4M3;
  if (s == "I64") return SafetensorsDType::I64;
  if (s == "U64") return SafetensorsDType::U64;
  if (s == "I32") return SafetensorsDType::I32;
  if (s == "U32") return SafetensorsDType::U32;
  if (s == "I16") return SafetensorsDType::I16;
  if (s == "U16") return SafetensorsDType::U16;
  if (s == "I8") return SafetensorsDType::I8;
  if (s == "U8") return SafetensorsDType::U8;
  return SafetensorsDType::UNKNOWN;
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
  out = a * b;
  return true;
}

const SafetensorsTensorInfo* find_scale_tensor_for_weight(
    const SafetensorsReader& sr, const std::string& weight_name) {
  if (ends_with(weight_name, ".weight")) {
    const std::string base = weight_name.substr(0, weight_name.size() - 7);
    for (const char* suf : {".weight_scale_inv", ".weight_scale", ".scale_inv", ".scale"}) {
      if (const auto* sc = sr.find_tensor(base + suf)) return sc;
    }
    for (const char* suf : {"_scale_inv", "_scale"}) {
      if (const auto* sc = sr.find_tensor(weight_name + suf)) return sc;
    }
    return nullptr;
  }
  for (const char* suf :
       {"_scale_inv", ".weight_scale_inv", ".scale_inv", "_scale", ".weight_scale", ".scale"}) {
    if (const auto* sc = sr.find_tensor(weight_name + suf)) return sc;
  }
  return nullptr;
}

/// Returns true if a candidate .safetensors file header contains recognizable LLM/MTP tensors.
/// Used only when scanning a directory without model.safetensors.index.json so stray sidecars
/// such as abliteration-direction.safetensors (tensors B/scale) are ignored.
bool safetensors_header_looks_like_model(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  uint64_t hlen = 0;
  bool ok = std::fread(&hlen, 8, 1, f) == 1 && hlen > 0 && hlen <= 64ULL * 1024 * 1024;
  if (!ok) {
    std::fclose(f);
    return false;
  }
  std::string hdr(static_cast<size_t>(hlen), '\0');
  if (std::fread(hdr.data(), 1, hdr.size(), f) != hdr.size()) {
    std::fclose(f);
    return false;
  }
  std::fclose(f);
  static const char* kMarkers[] = {"\"model.", "\"mtp.", "\"lm_head", "\"embed_tokens",
                                   "\"layers.", "\"blk.", "\"transformer."};
  for (const char* m : kMarkers) {
    if (hdr.find(m) != std::string::npos) return true;
  }
  return false;
}

}  // namespace

const char* safetensors_dtype_name(SafetensorsDType dt) noexcept {
  switch (dt) {
    case SafetensorsDType::F32:
      return "F32";
    case SafetensorsDType::F16:
      return "F16";
    case SafetensorsDType::BF16:
      return "BF16";
    case SafetensorsDType::F8_E4M3:
      return "F8_E4M3";
    case SafetensorsDType::I64:
      return "I64";
    case SafetensorsDType::U64:
      return "U64";
    case SafetensorsDType::I32:
      return "I32";
    case SafetensorsDType::U32:
      return "U32";
    case SafetensorsDType::I16:
      return "I16";
    case SafetensorsDType::U16:
      return "U16";
    case SafetensorsDType::I8:
      return "I8";
    case SafetensorsDType::U8:
      return "U8";
    default:
      return "UNKNOWN";
  }
}

size_t safetensors_dtype_bytes(SafetensorsDType dt) noexcept {
  switch (dt) {
    case SafetensorsDType::F32:
    case SafetensorsDType::I32:
    case SafetensorsDType::U32:
      return 4;
    case SafetensorsDType::F16:
    case SafetensorsDType::BF16:
    case SafetensorsDType::I16:
    case SafetensorsDType::U16:
      return 2;
    case SafetensorsDType::F8_E4M3:
    case SafetensorsDType::I8:
    case SafetensorsDType::U8:
      return 1;
    case SafetensorsDType::I64:
    case SafetensorsDType::U64:
      return 8;
    default:
      return 0;
  }
}

float fp8_e4m3fn_to_f32(uint8_t v) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(v) >> 7) << 31;
  const uint32_t exp = (v >> 3) & 0x0Fu;
  const uint32_t mant = v & 0x07u;

  if (exp == 0x0Fu && mant == 0x07u) {
    uint32_t nan_bits = sign | 0x7FC00000u;
    float out = 0.0f;
    std::memcpy(&out, &nan_bits, 4);
    return out;
  }
  if (exp == 0) {
    if (mant == 0) {
      float out = 0.0f;
      std::memcpy(&out, &sign, 4);
      return out;
    }
    const float mag = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
    return (sign != 0) ? -mag : mag;
  }
  const uint32_t f_exp = exp + (127u - 7u);
  const uint32_t f_bits = sign | (f_exp << 23) | (mant << 20);
  float out = 0.0f;
  std::memcpy(&out, &f_bits, 4);
  return out;
}

float fp16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out_bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      out_bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 15u + 1u;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out_bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp == 0x1Fu) {
    out_bits = sign | 0x7F800000u | (mant << 13);
  } else {
    out_bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &out_bits, 4);
  return out;
}

uint16_t f32_to_fp16(float f) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, 4);
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;

  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0 ? 0x0200u : 0u));
  }
  const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
  if (new_exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (new_exp <= 0) {
    if (new_exp < -10) {
      return static_cast<uint16_t>(sign);
    }
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - new_exp;
    uint32_t half_m = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half_m & 1u))) {
      ++half_m;
    }
    return static_cast<uint16_t>(sign | half_m);
  }
  uint32_t h_exp = static_cast<uint32_t>(new_exp);
  uint32_t h_mant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
    ++h_mant;
    if (h_mant == 0x0400u) {
      h_mant = 0;
      ++h_exp;
      if (h_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
      }
    }
  }
  return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

float bf16_to_f32(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, 4);
  return out;
}

SafetensorsReader::~SafetensorsReader() {
  close_all();
}

void SafetensorsReader::close_all() noexcept {
  for (std::FILE* fp : shard_fps_) {
    if (fp) std::fclose(fp);
  }
  shard_fps_.clear();
  shard_paths_.clear();
  shard_sizes_.clear();
  tensors_.clear();
  model_config_ = ArcjetModelConfig{};
  ple_ = PleMetadata{};
}

Result<void> SafetensorsReader::open(const std::string& path) {
  close_all();
  namespace fs = std::filesystem;

  std::error_code ec;
  if (!fs::exists(path, ec)) {
    if (ec) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "failed to stat safetensors path: " + ec.message());
    }
    return Result<void>::Err(ErrorCode::IO_ERROR, "safetensors path not found: " + path);
  }

  std::vector<std::string> shards;
  fs::path p(path);
  ec.clear();
  if (fs::is_directory(p, ec)) {
    if (ec) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "failed to inspect safetensors directory: " + ec.message());
    }
    base_dir_ = p.string();
    const auto idx_path = p / "model.safetensors.index.json";
    const auto single_path = p / "model.safetensors";
    ec.clear();
    if (fs::exists(idx_path, ec) && !ec) {
      p = idx_path;
    } else {
      ec.clear();
      if (fs::exists(single_path, ec) && !ec) {
        shards.push_back(single_path.string());
      } else {
        ec.clear();
        for (const auto& entry : fs::directory_iterator(p, ec)) {
          if (ec) break;
          if (!entry.is_regular_file(ec) || ec) continue;
          const std::string fname = entry.path().filename().string();
          if (!ends_with(fname, ".safetensors")) continue;
          if (fname.find("abliteration") != std::string::npos) continue;
          if (!safetensors_header_looks_like_model(entry.path().string())) continue;
          shards.push_back(entry.path().string());
        }
        if (ec) {
          return Result<void>::Err(ErrorCode::IO_ERROR,
                                   "failed scanning safetensors directory: " + ec.message());
        }
        std::sort(shards.begin(), shards.end());
      }
    }
  } else {
    if (ec) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "failed to inspect safetensors path: " + ec.message());
    }
    base_dir_ = p.has_parent_path() ? p.parent_path().string() : ".";
  }

  if (shards.empty() && ends_with(p.filename().string(), ".json")) {
    std::ifstream ifs(p);
    if (!ifs) {
      return Result<void>::Err(ErrorCode::IO_ERROR, "failed to open index json: " + p.string());
    }
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root;
    if (!parse_json(text, root)) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid index json");
    }
    const JsonVal* wm = root.get("weight_map");
    if (!wm || wm->kind != JsonVal::J_OBJECT) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "missing weight_map in index json");
    }
    std::set<std::string> unique_files;
    for (const auto& kv : wm->obj) {
      if (kv.second.kind == JsonVal::J_STRING) {
        unique_files.insert((fs::path(base_dir_) / kv.second.sval).string());
      }
    }
    shards.assign(unique_files.begin(), unique_files.end());
  } else if (shards.empty()) {
    shards.push_back(p.string());
  }

  if (shards.empty()) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "no .safetensors shards found");
  }

  const fs::path cfg_path = fs::path(base_dir_) / "config.json";
  if (fs::exists(cfg_path, ec)) {
    parse_config_json(cfg_path.string());
  }

  for (size_t i = 0; i < shards.size(); ++i) {
    auto r = parse_shard(static_cast<uint32_t>(i), shards[i]);
    if (!r.ok()) {
      close_all();
      return r;
    }
  }

  populate_ple_metadata();
  return Result<void>::Ok();
}

void SafetensorsReader::parse_config_json(const std::string& config_path) {
  std::ifstream ifs(config_path);
  if (!ifs) return;
  std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  JsonVal root;
  if (!parse_json(text, root)) return;

  const JsonVal* tc = root.get("text_config");
  if (!tc || tc->kind != JsonVal::J_OBJECT) tc = &root;

  auto get_u32 = [&](const char* k, uint32_t& dst) {
    if (const auto* v = tc->get(k)) {
      if (v->kind == JsonVal::J_INT) dst = static_cast<uint32_t>(v->uval);
    }
  };
  get_u32("num_hidden_layers", model_config_.num_hidden_layers);
  get_u32("hidden_size", model_config_.hidden_size);
  get_u32("vocab_size", model_config_.vocab_size);
  get_u32("max_position_embeddings", model_config_.max_position_embeddings);
  get_u32("full_attention_interval", model_config_.full_attention_interval);
  get_u32("hc_count", model_config_.hc_count);
  get_u32("hc_lowrank", model_config_.hc_lowrank);
  get_u32("linear_num_key_heads", model_config_.deltanet_num_k_heads);
  get_u32("linear_key_head_dim", model_config_.deltanet_head_k_dim);
  get_u32("linear_num_value_heads", model_config_.deltanet_num_v_heads);
  get_u32("linear_value_head_dim", model_config_.deltanet_head_v_dim);
  get_u32("num_attention_heads", model_config_.qsa_num_attention_heads);
  get_u32("num_key_value_heads", model_config_.qsa_num_kv_heads);
  get_u32("head_dim", model_config_.qsa_head_dim);
  get_u32("indexer_budget", model_config_.indexer_budget);
  get_u32("indexer_compress_ratio", model_config_.indexer_compress_ratio);
  get_u32("num_experts", model_config_.num_experts);
  get_u32("num_experts_per_tok", model_config_.num_experts_per_tok);
  get_u32("moe_intermediate_size", model_config_.moe_intermediate_size);
  get_u32("shared_expert_intermediate_size", model_config_.shared_expert_intermediate_size);
  get_u32("mtp_num_hidden_layers", model_config_.mtp_num_hidden_layers);

  if (const auto* ple_ids = tc->get("ple_layer_ids")) {
    if (ple_ids->kind == JsonVal::J_ARRAY && !ple_ids->arr.empty()) {
      model_config_.ple_layer_id = static_cast<uint32_t>(ple_ids->arr[0].uval);
      ple_.layer_id = model_config_.ple_layer_id;
      ple_.present = true;
    }
  }
  if (const auto* v = tc->get("ngram_size")) {
    if (v->kind == JsonVal::J_INT) ple_.ngram_size = static_cast<uint32_t>(v->uval);
  }
  if (const auto* v = tc->get("heads_per_ngram")) {
    if (v->kind == JsonVal::J_INT) ple_.heads_per_ngram = static_cast<uint32_t>(v->uval);
  }
  if (const auto* v = tc->get("eos_token_id")) {
    if (v->kind == JsonVal::J_INT) ple_.eos_token_id = static_cast<uint32_t>(v->uval);
  }
  if (const auto* v = root.get("image_token_id")) {
    if (v->kind == JsonVal::J_INT) ple_.image_token_id = static_cast<uint32_t>(v->uval);
  }
}

Result<void> SafetensorsReader::parse_shard(uint32_t shard_idx, const std::string& path) {
  std::FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed to open safetensors: " + path);
  }
  if (::fseeko(fp, 0, SEEK_END) != 0) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko(SEEK_END) failed");
  }
  const uint64_t file_size = static_cast<uint64_t>(::ftello(fp));
  if (file_size < 8) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "safetensors file < 8 bytes");
  }
  if (::fseeko(fp, 0, SEEK_SET) != 0) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko(0) failed");
  }

  uint64_t header_len = 0;
  if (std::fread(&header_len, 8, 1, fp) != 1 || header_len > 256ULL * 1024 * 1024 ||
      8ULL + header_len > file_size) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid safetensors header length");
  }

  std::string hdr_json(static_cast<size_t>(header_len), '\0');
  if (header_len > 0 &&
      std::fread(hdr_json.data(), 1, static_cast<size_t>(header_len), fp) != header_len) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed reading safetensors header JSON");
  }

  JsonVal root;
  if (!parse_json(hdr_json, root) || root.kind != JsonVal::J_OBJECT) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "corrupt safetensors header JSON");
  }

  const uint64_t data_base = 8ULL + header_len;
  for (const auto& kv : root.obj) {
    if (kv.first == "__metadata__") continue;
    if (kv.second.kind != JsonVal::J_OBJECT) {
      std::fclose(fp);
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid tensor JSON entry");
    }
    const JsonVal* dt_v = kv.second.get("dtype");
    const JsonVal* sh_v = kv.second.get("shape");
    const JsonVal* off_v = kv.second.get("data_offsets");
    if (!dt_v || dt_v->kind != JsonVal::J_STRING ||
        !sh_v || sh_v->kind != JsonVal::J_ARRAY ||
        !off_v || off_v->kind != JsonVal::J_ARRAY || off_v->arr.size() != 2) {
      std::fclose(fp);
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "malformed tensor fields for " + kv.first);
    }

    SafetensorsTensorInfo info;
    info.name = kv.first;
    info.shard_idx = shard_idx;
    info.dtype = parse_st_dtype(dt_v->sval);
    uint64_t shape_elems = 1;
    for (const auto& dim : sh_v->arr) {
      if (dim.kind != JsonVal::J_INT || dim.ival < 0) {
        std::fclose(fp);
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "negative or non-integer shape dim for " + kv.first);
      }
      if (!checked_mul_u64(shape_elems, dim.uval, shape_elems)) {
        std::fclose(fp);
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "tensor shape product overflow for " + kv.first);
      }
      info.shape.push_back(dim.uval);
    }
    const size_t elem_bytes = safetensors_dtype_bytes(info.dtype);
    uint64_t shape_bytes = 0;
    if (elem_bytes > 0) {
      if (!checked_mul_u64(shape_elems, static_cast<uint64_t>(elem_bytes), shape_bytes)) {
        std::fclose(fp);
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "tensor shape byte size overflow for " + kv.first);
      }
    }
    if (off_v->arr[0].kind != JsonVal::J_INT || off_v->arr[0].ival < 0 ||
        off_v->arr[1].kind != JsonVal::J_INT || off_v->arr[1].ival < 0) {
      std::fclose(fp);
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "negative or non-integer data_offsets for " + kv.first);
    }
    const uint64_t begin_off = off_v->arr[0].uval;
    const uint64_t end_off = off_v->arr[1].uval;
    if (end_off < begin_off || end_off > file_size - data_base) {
      std::fclose(fp);
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "tensor data_offsets out of bounds: " + kv.first);
    }
    const uint64_t span_bytes = end_off - begin_off;
    if (elem_bytes > 0 && shape_bytes != span_bytes) {
      std::fclose(fp);
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "tensor data_offsets span mismatch for " + kv.first);
    }
    info.file_offset = data_base + begin_off;
    info.byte_size = span_bytes;
    tensors_.push_back(std::move(info));
  }

  shard_paths_.push_back(path);
  shard_fps_.push_back(fp);
  shard_sizes_.push_back(file_size);
  return Result<void>::Ok();
}

void SafetensorsReader::populate_ple_metadata() {
  for (const auto& t : tensors_) {
    if (ends_with(t.name, ".ple.ple_embedding.layer_multipliers")) {
      auto r = read_tensor_as_u64(t.name);
      if (r.ok()) {
        ple_.layer_multipliers = std::move(r.value());
        ple_.present = true;
      }
    } else if (ends_with(t.name, ".ple.ple_embedding.ngram_heads_offsets")) {
      auto r = read_tensor_as_u64(t.name);
      if (r.ok()) {
        ple_.head_offsets = std::move(r.value());
        ple_.present = true;
      }
    } else if (ends_with(t.name, ".ple.ple_embedding.ngram_heads_vocab_sizes")) {
      auto r = read_tensor_as_u64(t.name);
      if (r.ok()) {
        ple_.head_vocab_sizes = std::move(r.value());
        ple_.present = true;
      }
    }
  }
}

const SafetensorsTensorInfo* SafetensorsReader::find_tensor(const std::string& name) const noexcept {
  for (const auto& t : tensors_) {
    if (t.name == name) return &t;
  }
  return nullptr;
}

Result<void> SafetensorsReader::read_tensor_bytes(const SafetensorsTensorInfo& info,
                                                 uint64_t offset,
                                                 void* dst,
                                                 size_t bytes) const {
  if (info.shard_idx >= shard_fps_.size()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid shard_idx");
  }
  const uint64_t shard_sz = shard_sizes_[info.shard_idx];
  if (info.file_offset > shard_sz || info.byte_size > shard_sz - info.file_offset) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "safetensors tensor exceeds shard bounds: " + info.name);
  }
  if (offset > info.byte_size || bytes > info.byte_size - offset) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "safetensors read out of bounds: " + info.name);
  }
  if (bytes == 0) return Result<void>::Ok();
  const int fd = ::fileno(shard_fps_[info.shard_idx]);
  const uint64_t abs_off = info.file_offset + offset;
  auto* out = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < bytes) {
    const ssize_t n =
        ::pread(fd, out + done, bytes - done, static_cast<off_t>(abs_off + done));
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return Result<void>::Err(ErrorCode::IO_ERROR, "pread failed on safetensors");
    }
    done += static_cast<size_t>(n);
  }
  return Result<void>::Ok();
}

Result<std::vector<uint64_t>> SafetensorsReader::read_tensor_as_u64(const std::string& name) const {
  const auto* info = find_tensor(name);
  if (!info) {
    return Result<std::vector<uint64_t>>::Err(ErrorCode::INVALID_ARGUMENT,
                                              "tensor not found: " + name);
  }
  const size_t elem_bytes = safetensors_dtype_bytes(info->dtype);
  if (elem_bytes == 0) {
    return Result<std::vector<uint64_t>>::Err(ErrorCode::UNSUPPORTED, "unsupported dtype");
  }
  const size_t count = static_cast<size_t>(info->byte_size / elem_bytes);
  std::vector<uint8_t> raw(static_cast<size_t>(info->byte_size));
  auto r = read_tensor_bytes(*info, 0, raw.data(), raw.size());
  if (!r.ok()) return Result<std::vector<uint64_t>>::Err(r.error(), r.message());

  std::vector<uint64_t> out(count);
  if (info->dtype == SafetensorsDType::U64 || info->dtype == SafetensorsDType::I64) {
    std::memcpy(out.data(), raw.data(), raw.size());
  } else if (info->dtype == SafetensorsDType::U32) {
    for (size_t i = 0; i < count; ++i) {
      uint32_t v = 0;
      std::memcpy(&v, raw.data() + i * 4, 4);
      out[i] = v;
    }
  } else if (info->dtype == SafetensorsDType::I32) {
    for (size_t i = 0; i < count; ++i) {
      int32_t v = 0;
      std::memcpy(&v, raw.data() + i * 4, 4);
      out[i] = static_cast<uint64_t>(v);
    }
  } else {
    return Result<std::vector<uint64_t>>::Err(ErrorCode::UNSUPPORTED,
                                              "non-integer dtype for u64 read: " + name);
  }
  return Result<std::vector<uint64_t>>::Ok(std::move(out));
}

Result<std::vector<float>> SafetensorsReader::read_tensor_outer_slice_as_f32(
    const SafetensorsTensorInfo& info,
    const SafetensorsTensorInfo* scale_info,
    uint64_t start_outer,
    uint64_t count_outer) const {
  const uint64_t outer_dim = info.shape.empty() ? 1 : info.shape[0];
  if (start_outer > outer_dim || count_outer > outer_dim - start_outer) {
    return Result<std::vector<float>>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "outer slice out of bounds: " + info.name);
  }
  uint64_t inner_elems = 1;
  for (size_t d = 1; d < info.shape.size(); ++d) {
    if (!checked_mul_u64(inner_elems, info.shape[d], inner_elems)) {
      return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                             "tensor inner dimension overflow: " + info.name);
    }
  }
  const size_t elem_bytes = safetensors_dtype_bytes(info.dtype);
  if (elem_bytes == 0) {
    return Result<std::vector<float>>::Err(ErrorCode::UNSUPPORTED,
                                           "unsupported safetensors dtype: " + info.name);
  }
  uint64_t slice_elems = 0;
  uint64_t start_elems = 0;
  uint64_t byte_off = 0;
  uint64_t slice_bytes = 0;
  if (!checked_mul_u64(count_outer, inner_elems, slice_elems) ||
      !checked_mul_u64(start_outer, inner_elems, start_elems) ||
      !checked_mul_u64(start_elems, static_cast<uint64_t>(elem_bytes), byte_off) ||
      !checked_mul_u64(slice_elems, static_cast<uint64_t>(elem_bytes), slice_bytes) ||
      slice_bytes > std::numeric_limits<size_t>::max() ||
      slice_elems > std::numeric_limits<size_t>::max() / sizeof(float)) {
    return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                           "tensor outer slice size overflow: " + info.name);
  }

  std::vector<uint8_t> raw(static_cast<size_t>(slice_bytes));
  auto r = read_tensor_bytes(info, byte_off, raw.data(), raw.size());
  if (!r.ok()) return Result<std::vector<float>>::Err(r.error(), r.message());

  std::vector<float> out(static_cast<size_t>(slice_elems));
  if (info.dtype == SafetensorsDType::F32) {
    std::memcpy(out.data(), raw.data(), raw.size());
    return Result<std::vector<float>>::Ok(std::move(out));
  }
  if (info.dtype == SafetensorsDType::F16) {
    for (size_t i = 0; i < out.size(); ++i) {
      uint16_t h = 0;
      std::memcpy(&h, raw.data() + i * 2, 2);
      out[i] = fp16_to_f32(h);
    }
    return Result<std::vector<float>>::Ok(std::move(out));
  }
  if (info.dtype == SafetensorsDType::BF16) {
    for (size_t i = 0; i < out.size(); ++i) {
      uint16_t b = 0;
      std::memcpy(&b, raw.data() + i * 2, 2);
      out[i] = bf16_to_f32(b);
    }
    return Result<std::vector<float>>::Ok(std::move(out));
  }
  if (info.dtype == SafetensorsDType::F8_E4M3) {
    std::vector<float> scales;
    bool sliced_3d_scales = false;
    if (scale_info != nullptr) {
      if (info.shape.size() == 3 && !scale_info->shape.empty() &&
          scale_info->shape[0] == info.shape[0] &&
          (scale_info->shape.size() == 3 || scale_info->shape.size() == 1 ||
           (scale_info->shape.size() == 2 && scale_info->shape[1] == 1))) {
        auto sres =
            read_tensor_outer_slice_as_f32(*scale_info, nullptr, start_outer, count_outer);
        if (!sres.ok()) return sres;
        scales = std::move(sres.value());
        sliced_3d_scales = true;
      } else {
        auto sres = read_tensor_as_f32(scale_info->name);
        if (!sres.ok()) return sres;
        scales = std::move(sres.value());
      }
    }
    if (scales.empty()) {
      for (size_t i = 0; i < out.size(); ++i) {
        out[i] = fp8_e4m3fn_to_f32(raw[i]);
      }
      return Result<std::vector<float>>::Ok(std::move(out));
    }
    if (scales.size() == 1 &&
        !(info.shape.size() == 3 && scale_info != nullptr && !scale_info->shape.empty() &&
          scale_info->shape[0] == info.shape[0])) {
      const float sc = scales[0];
      for (size_t i = 0; i < out.size(); ++i) {
        out[i] = fp8_e4m3fn_to_f32(raw[i]) * sc;
      }
      return Result<std::vector<float>>::Ok(std::move(out));
    }

    // Apply [128, 128] blockwise (or per-row) weight_scale_inv on 2D [M, K] or 3D [E, M, K].
    if (info.shape.size() == 2) {
      const uint64_t rows = info.shape[0];
      const uint64_t cols = info.shape[1];
      const bool per_row =
          scale_info != nullptr &&
          ((scale_info->shape.size() == 1 && scale_info->shape[0] == rows) ||
           (scale_info->shape.size() == 2 && scale_info->shape[0] == rows &&
            scale_info->shape[1] == 1));
      if (per_row) {
        for (uint64_t dr = 0; dr < count_outer; ++dr) {
          const uint64_t r_idx = start_outer + dr;
          const float sc = r_idx < scales.size() ? scales[static_cast<size_t>(r_idx)] : 1.0f;
          for (uint64_t c = 0; c < cols; ++c) {
            const size_t idx = static_cast<size_t>(dr * cols + c);
            out[idx] = fp8_e4m3fn_to_f32(raw[idx]) * sc;
          }
        }
      } else {
        const uint64_t sb_cols =
            (scale_info != nullptr && scale_info->shape.size() == 2 && scale_info->shape[1] > 0)
                ? scale_info->shape[1]
                : (cols + 127ULL) / 128ULL;
        const uint64_t sb_rows =
            (scale_info != nullptr && scale_info->shape.size() == 2 && scale_info->shape[0] > 0)
                ? scale_info->shape[0]
                : (rows + 127ULL) / 128ULL;
        for (uint64_t dr = 0; dr < count_outer; ++dr) {
          const uint64_t sb_r = std::min<uint64_t>((start_outer + dr) / 128ULL,
                                                   sb_rows > 0 ? sb_rows - 1 : 0);
          for (uint64_t c = 0; c < cols; ++c) {
            const uint64_t sb_c =
                std::min<uint64_t>(c / 128ULL, sb_cols > 0 ? sb_cols - 1 : 0);
            const size_t sidx = static_cast<size_t>(sb_r * sb_cols + sb_c);
            const float sc = sidx < scales.size() ? scales[sidx] : 1.0f;
            const size_t idx = static_cast<size_t>(dr * cols + c);
            out[idx] = fp8_e4m3fn_to_f32(raw[idx]) * sc;
          }
        }
      }
    } else if (info.shape.size() == 3) {
      const uint64_t rows = info.shape[1];
      const uint64_t cols = info.shape[2];
      const bool per_expert_scalar =
          scale_info != nullptr && !scale_info->shape.empty() &&
          scale_info->shape[0] == info.shape[0] &&
          (scale_info->shape.size() == 1 ||
           (scale_info->shape.size() == 2 && scale_info->shape[1] == 1));
      const uint64_t sb_rows =
          per_expert_scalar
              ? 1ULL
              : ((scale_info != nullptr && scale_info->shape.size() == 3 && scale_info->shape[1] > 0)
                     ? scale_info->shape[1]
                     : (rows + 127ULL) / 128ULL);
      const uint64_t sb_cols =
          per_expert_scalar
              ? 1ULL
              : ((scale_info != nullptr && scale_info->shape.size() == 3 && scale_info->shape[2] > 0)
                     ? scale_info->shape[2]
                     : (cols + 127ULL) / 128ULL);
      const bool per_row = (!per_expert_scalar && sb_rows == rows && sb_cols == 1);
      for (uint64_t de = 0; de < count_outer; ++de) {
        const uint64_t e_s = sliced_3d_scales ? de : (start_outer + de);
        for (uint64_t row = 0; row < rows; ++row) {
          const uint64_t sb_r =
              per_expert_scalar
                  ? 0ULL
                  : (per_row ? row
                             : std::min<uint64_t>(row / 128ULL, sb_rows > 0 ? sb_rows - 1 : 0));
          for (uint64_t col = 0; col < cols; ++col) {
            const uint64_t sb_c =
                (per_expert_scalar || per_row)
                    ? 0ULL
                    : std::min<uint64_t>(col / 128ULL, sb_cols > 0 ? sb_cols - 1 : 0);
            const size_t sidx = static_cast<size_t>((e_s * sb_rows + sb_r) * sb_cols + sb_c);
            const float sc = sidx < scales.size() ? scales[sidx] : 1.0f;
            const size_t idx = static_cast<size_t>((de * rows + row) * cols + col);
            out[idx] = fp8_e4m3fn_to_f32(raw[idx]) * sc;
          }
        }
      }
    } else {
      for (size_t i = 0; i < out.size(); ++i) {
        out[i] = fp8_e4m3fn_to_f32(raw[i]) * scales[0];
      }
    }
    return Result<std::vector<float>>::Ok(std::move(out));
  }

  return Result<std::vector<float>>::Err(ErrorCode::UNSUPPORTED,
                                         "unsupported dtype for float conversion: " + info.name);
}

Result<std::vector<float>> SafetensorsReader::read_tensor_as_f32(const std::string& name) const {
  const auto* info = find_tensor(name);
  if (!info) {
    return Result<std::vector<float>>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "tensor not found: " + name);
  }
  const SafetensorsTensorInfo* scale_info = nullptr;
  if (info->dtype == SafetensorsDType::F8_E4M3) {
    scale_info = find_scale_tensor_for_weight(*this, name);
  }
  const uint64_t outer_dim = info->shape.empty() ? 1 : info->shape[0];
  return read_tensor_outer_slice_as_f32(*info, scale_info, 0, outer_dim);
}

std::array<uint8_t, 32> SafetensorsReader::source_fingerprint() const {
  Sha256 sha;
  std::vector<uint8_t> buf(1024 * 1024);
  for (size_t i = 0; i < shard_fps_.size(); ++i) {
    const uint64_t sz = shard_sizes_[i];
    sha.update(&sz, sizeof(sz));
    const size_t prefix = static_cast<size_t>(std::min<uint64_t>(sz, buf.size()));
    if (prefix > 0) {
      const ssize_t n = ::pread(::fileno(shard_fps_[i]), buf.data(), prefix, 0);
      if (n > 0) sha.update(buf.data(), static_cast<size_t>(n));
    }
  }
  return sha.finish();
}

std::vector<uint8_t> SafetensorsReader::build_metadata_kv_json() const {
  std::ostringstream oss;
  oss << "{";
  oss << "\"source_format\":\"safetensors\",";
  oss << "\"ple_layer_id\":" << ple_.layer_id << ",";
  oss << "\"ple_eos_token_id\":" << ple_.eos_token_id << ",";
  oss << "\"ple_image_token_id\":" << ple_.image_token_id << ",";
  oss << "\"ple_layer_multipliers\":[";
  for (size_t i = 0; i < ple_.layer_multipliers.size(); ++i) {
    if (i) oss << ",";
    oss << ple_.layer_multipliers[i];
  }
  oss << "],\"ple_head_offsets\":[";
  for (size_t i = 0; i < ple_.head_offsets.size(); ++i) {
    if (i) oss << ",";
    oss << ple_.head_offsets[i];
  }
  oss << "],\"ple_head_vocab_sizes\":[";
  for (size_t i = 0; i < ple_.head_vocab_sizes.size(); ++i) {
    if (i) oss << ",";
    oss << ple_.head_vocab_sizes[i];
  }
  oss << "]}";
  const std::string s = oss.str();
  return std::vector<uint8_t>(s.begin(), s.end());
}

}  // namespace arcjet::pack
