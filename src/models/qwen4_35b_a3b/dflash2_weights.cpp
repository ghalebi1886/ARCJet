#include "dflash2_weights.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "dflash2_json.h"

namespace arcjet::models::qwen4 {

namespace {

using dflash2_detail::JsonParser;
using dflash2_detail::JsonValue;

constexpr uint64_t kMaxHeaderBytes = 64ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMaxTensorBytes = 1ULL << 54;

std::string tensor_name_layers(uint32_t l, const char* suffix) {
  return "layers." + std::to_string(l) + "." + suffix;
}

Dflash2ExpectedTensor make_expected(std::string name, std::vector<uint32_t> shape) {
  Dflash2ExpectedTensor e;
  e.name = std::move(name);
  e.dtype = Dflash2TensorDtype::kBF16;
  e.shape = std::move(shape);
  return e;
}

Dflash2TensorDtype dtype_from_name(const std::string& s) {
  if (s == "BF16") return Dflash2TensorDtype::kBF16;
  if (s == "F16") return Dflash2TensorDtype::kF16;
  if (s == "F32") return Dflash2TensorDtype::kF32;
  return Dflash2TensorDtype::kUnknown;
}

Result<Dflash2SafetensorsHeader> parse_header_json(const char* json, size_t len, uint64_t header_size) {
  JsonValue root;
  std::string err;
  JsonParser parser(json, len);
  if (!parser.parse(&root, &err)) {
    return Result<Dflash2SafetensorsHeader>::Err(
        ErrorCode::CORRUPT_FORMAT, "safetensors header JSON parse error: " + err);
  }
  if (root.type != JsonValue::Type::kObject) {
    return Result<Dflash2SafetensorsHeader>::Err(ErrorCode::CORRUPT_FORMAT,
                                                 "safetensors header root must be a JSON object");
  }
  Dflash2SafetensorsHeader header;
  header.header_size = header_size;
  header.data_base = 8ULL + header_size;
  for (const auto& kv : root.object_value) {
    if (kv.first == "__metadata__") {
      if (kv.second.type != JsonValue::Type::kObject) {
        return Result<Dflash2SafetensorsHeader>::Err(
            ErrorCode::CORRUPT_FORMAT, "safetensors __metadata__ must be an object");
      }
      continue;
    }
    const JsonValue& tv = kv.second;
    if (tv.type != JsonValue::Type::kObject) {
      return Result<Dflash2SafetensorsHeader>::Err(
          ErrorCode::CORRUPT_FORMAT, "safetensors tensor entry '" + kv.first + "' must be an object");
    }
    Dflash2TensorInfo info;
    info.name = kv.first;
    const JsonValue* dtype = tv.find("dtype");
    if (dtype == nullptr || dtype->type != JsonValue::Type::kString || dtype->string_value.empty()) {
      return Result<Dflash2SafetensorsHeader>::Err(
          ErrorCode::CORRUPT_FORMAT, "tensor '" + info.name + "' missing string dtype");
    }
    info.dtype_name = dtype->string_value;
    info.dtype = dtype_from_name(info.dtype_name);
    const JsonValue* shape = tv.find("shape");
    if (shape == nullptr || shape->type != JsonValue::Type::kArray) {
      return Result<Dflash2SafetensorsHeader>::Err(
          ErrorCode::CORRUPT_FORMAT, "tensor '" + info.name + "' missing array shape");
    }
    uint64_t numel = 1;
    for (const JsonValue& dv : shape->array_value) {
      int64_t n = 0;
      if (!dv.as_int64(&n) || n < 0 || n > 0xFFFFFFFFLL) {
        return Result<Dflash2SafetensorsHeader>::Err(
            ErrorCode::CORRUPT_FORMAT, "tensor '" + info.name + "' has invalid shape entry");
      }
      const uint64_t un = static_cast<uint64_t>(n);
      if (un != 0 && numel > kMaxTensorBytes / un) {
        return Result<Dflash2SafetensorsHeader>::Err(
            ErrorCode::CORRUPT_FORMAT, "tensor '" + info.name + "' shape overflows");
      }
      numel *= un;
      info.shape.push_back(static_cast<uint32_t>(un));
    }
    const JsonValue* offs = tv.find("data_offsets");
    if (offs == nullptr || offs->type != JsonValue::Type::kArray ||
        offs->array_value.size() != 2) {
      return Result<Dflash2SafetensorsHeader>::Err(
          ErrorCode::CORRUPT_FORMAT, "tensor '" + info.name + "' missing 2-element data_offsets");
    }
    int64_t begin = 0, end = 0;
    if (!offs->array_value[0].as_int64(&begin) || !offs->array_value[1].as_int64(&end) ||
        begin < 0 || end < 0 || end < begin) {
      return Result<Dflash2SafetensorsHeader>::Err(
          ErrorCode::CORRUPT_FORMAT, "tensor '" + info.name + "' has invalid data_offsets");
    }
    info.data_begin = static_cast<uint64_t>(begin);
    info.data_end = static_cast<uint64_t>(end);
    for (const auto& existing : header.tensors) {
      if (existing.name == info.name) {
        return Result<Dflash2SafetensorsHeader>::Err(
            ErrorCode::CORRUPT_FORMAT, "duplicate safetensors tensor '" + info.name + "'");
      }
    }
    header.tensors.push_back(std::move(info));
  }
  return Result<Dflash2SafetensorsHeader>::Ok(std::move(header));
}

}  // namespace

const char* dflash2_tensor_dtype_name(Dflash2TensorDtype dtype) noexcept {
  switch (dtype) {
    case Dflash2TensorDtype::kBF16:
      return "BF16";
    case Dflash2TensorDtype::kF16:
      return "F16";
    case Dflash2TensorDtype::kF32:
      return "F32";
    case Dflash2TensorDtype::kUnknown:
      break;
  }
  return "UNKNOWN";
}

std::vector<Dflash2ExpectedTensor> dflash2_expected_tensors(const Dflash2Config& cfg) {
  std::vector<Dflash2ExpectedTensor> out;
  const uint32_t h = cfg.hidden_size;
  const uint32_t ff = cfg.intermediate_size;
  const uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
  const uint32_t kv_dim = static_cast<uint32_t>(cfg.kv_dim());
  const uint32_t groups = cfg.conv_num_groups();
  const uint32_t conv_rows = 2u * cfg.conv_kernel_size * groups;
  const uint32_t taps = Dflash2Config::kNumTargetLayers;
  out.reserve(3u + static_cast<size_t>(cfg.num_hidden_layers) * 15u + 3u);
  out.push_back(make_expected("candidate_selector.hidden_projection.weight",
                              {cfg.selector_rank, h}));
  out.push_back(make_expected("candidate_selector.predecessor_codebook",
                              {cfg.vocab_size, cfg.selector_rank}));
  out.push_back(make_expected("candidate_selector.successor_codebook",
                              {cfg.vocab_size, cfg.selector_rank}));
  out.push_back(make_expected("fc.weight", {h, taps * h}));
  out.push_back(make_expected("hidden_norm.weight", {h}));
  for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
    out.push_back(make_expected(tensor_name_layers(l, "attention_conv.base_kernel"),
                                {2u, cfg.conv_kernel_size, h}));
    out.push_back(make_expected(tensor_name_layers(l, "attention_conv.kernel_projection.weight"),
                                {conv_rows, h}));
    out.push_back(make_expected(tensor_name_layers(l, "input_layernorm.weight"), {h}));
    out.push_back(make_expected(tensor_name_layers(l, "mlp.down_proj.weight"), {h, ff}));
    out.push_back(make_expected(tensor_name_layers(l, "mlp.gate_proj.weight"), {ff, h}));
    out.push_back(make_expected(tensor_name_layers(l, "mlp.up_proj.weight"), {ff, h}));
    out.push_back(make_expected(tensor_name_layers(l, "mlp_conv.base_kernel"),
                                {2u, cfg.conv_kernel_size, h}));
    out.push_back(make_expected(tensor_name_layers(l, "mlp_conv.kernel_projection.weight"),
                                {conv_rows, h}));
    out.push_back(make_expected(tensor_name_layers(l, "post_attention_layernorm.weight"), {h}));
    out.push_back(make_expected(tensor_name_layers(l, "self_attn.k_norm.weight"), {cfg.head_dim}));
    out.push_back(make_expected(tensor_name_layers(l, "self_attn.k_proj.weight"), {kv_dim, h}));
    out.push_back(make_expected(tensor_name_layers(l, "self_attn.o_proj.weight"), {h, q_dim}));
    out.push_back(make_expected(tensor_name_layers(l, "self_attn.q_norm.weight"), {cfg.head_dim}));
    out.push_back(make_expected(tensor_name_layers(l, "self_attn.q_proj.weight"), {q_dim, h}));
    out.push_back(make_expected(tensor_name_layers(l, "self_attn.v_proj.weight"), {kv_dim, h}));
  }
  out.push_back(make_expected("norm.weight", {h}));
  return out;
}

Result<Dflash2SafetensorsHeader> parse_dflash2_safetensors_header(const uint8_t* bytes,
                                                                  size_t size) {
  if (bytes == nullptr || size < 8u) {
    return Result<Dflash2SafetensorsHeader>::Err(
        ErrorCode::CORRUPT_FORMAT, "safetensors data truncated before 8-byte header length");
  }
  uint64_t header_size = 0ULL;
  for (uint32_t i = 0u; i < 8u; ++i) {
    header_size |= static_cast<uint64_t>(bytes[i]) << (8u * i);
  }
  if (header_size == 0ULL) {
    return Result<Dflash2SafetensorsHeader>::Err(
        ErrorCode::CORRUPT_FORMAT, "safetensors header length is zero");
  }
  if (header_size > kMaxHeaderBytes) {
    return Result<Dflash2SafetensorsHeader>::Err(
        ErrorCode::CORRUPT_FORMAT, "safetensors header length exceeds 64 MiB sanity limit");
  }
  if (header_size > static_cast<uint64_t>(size) - 8ULL) {
    return Result<Dflash2SafetensorsHeader>::Err(
        ErrorCode::CORRUPT_FORMAT, "safetensors header length exceeds available bytes");
  }
  return parse_header_json(reinterpret_cast<const char*>(bytes + 8),
                           static_cast<size_t>(header_size), header_size);
}

Result<Dflash2SafetensorsHeader> read_dflash2_safetensors_header(const std::string& path,
                                                                 uint64_t* file_size_out) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    return Result<Dflash2SafetensorsHeader>::Err(
        ErrorCode::IO_ERROR, "failed to open safetensors file: " + path);
  }
  uint8_t len_bytes[8] = {};
  const size_t got_len = std::fread(len_bytes, 1u, 8u, f);
  if (got_len != 8u) {
    std::fclose(f);
    return Result<Dflash2SafetensorsHeader>::Err(
        ErrorCode::CORRUPT_FORMAT, "safetensors file shorter than 8 bytes: " + path);
  }
  uint64_t header_size = 0ULL;
  for (uint32_t i = 0u; i < 8u; ++i) {
    header_size |= static_cast<uint64_t>(len_bytes[i]) << (8u * i);
  }
  if (header_size == 0ULL || header_size > kMaxHeaderBytes) {
    std::fclose(f);
    return Result<Dflash2SafetensorsHeader>::Err(
        ErrorCode::CORRUPT_FORMAT, "safetensors header length out of range: " + path);
  }
  std::vector<uint8_t> buf(static_cast<size_t>(8ULL + header_size));
  for (uint32_t i = 0u; i < 8u; ++i) buf[i] = len_bytes[i];
  const size_t got_hdr = std::fread(buf.data() + 8, 1u, static_cast<size_t>(header_size), f);
  std::fclose(f);
  if (got_hdr != static_cast<size_t>(header_size)) {
    return Result<Dflash2SafetensorsHeader>::Err(
        ErrorCode::CORRUPT_FORMAT, "safetensors header truncated: " + path);
  }
  auto parsed = parse_dflash2_safetensors_header(buf.data(), buf.size());
  if (!parsed.ok()) return parsed;
  Dflash2SafetensorsHeader& header = parsed.value();
  uint64_t total_data = 0ULL;
  for (const auto& t : header.tensors) {
    if (t.data_end > total_data) total_data = t.data_end;
  }
  uint64_t file_size = 0ULL;
  std::error_code ec;
  const auto fs_size = std::filesystem::file_size(path, ec);
  if (ec) {
    return Result<Dflash2SafetensorsHeader>::Err(
        ErrorCode::IO_ERROR, "failed to stat safetensors file: " + path);
  }
  file_size = static_cast<uint64_t>(fs_size);
  const uint64_t needed = header.data_base + total_data;
  if (file_size < needed) {
    return Result<Dflash2SafetensorsHeader>::Err(
        ErrorCode::CORRUPT_FORMAT, "safetensors file truncated: missing tensor data bytes");
  }
  if (file_size_out != nullptr) *file_size_out = file_size;
  return parsed;
}

Result<Dflash2ManifestStats> validate_dflash2_manifest(const Dflash2SafetensorsHeader& header,
                                                       const Dflash2Config& cfg) {
  auto bad = [](const std::string& msg) {
    return Result<Dflash2ManifestStats>::Err(
        ErrorCode::CORRUPT_FORMAT, "invalid DFlash2 manifest: " + msg);
  };
  const std::vector<Dflash2ExpectedTensor> expected = dflash2_expected_tensors(cfg);
  if (header.tensors.size() != expected.size()) {
    return bad("tensor count " + std::to_string(header.tensors.size()) + " != expected " +
               std::to_string(expected.size()));
  }
  for (const auto& e : expected) {
    const Dflash2TensorInfo* t = header.find(e.name.c_str());
    if (t == nullptr) return bad("missing tensor " + e.name);
    if (t->dtype != Dflash2TensorDtype::kBF16) {
      return bad("tensor " + e.name + " dtype " + t->dtype_name + " is not BF16");
    }
    if (t->shape != e.shape) {
      return bad("tensor " + e.name + " shape mismatch");
    }
  }
  Dflash2ManifestStats stats{};
  stats.tensor_count = static_cast<uint32_t>(header.tensors.size());
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  ranges.reserve(header.tensors.size());
  for (const auto& t : header.tensors) {
    if (t.data_end <= t.data_begin) return bad("tensor " + t.name + " has empty byte range");
    const uint64_t numel = t.numel();
    if (numel > kMaxTensorBytes / 2ULL) return bad("tensor " + t.name + " numel overflow");
    if (t.nbytes() != numel * 2ULL) {
      return bad("tensor " + t.name + " byte size != numel * 2 (BF16)");
    }
    ranges.emplace_back(t.data_begin, t.data_end);
    stats.total_params += numel;
    stats.total_data_bytes += t.nbytes();
    if (t.name.rfind("layers.", 0) == 0) {
      stats.layer_params += numel;
    } else if (t.name == "fc.weight") {
      stats.fc_params += numel;
    } else if (t.name == "hidden_norm.weight" || t.name == "norm.weight") {
      stats.norm_params += numel;
    } else if (t.name == "candidate_selector.hidden_projection.weight") {
      stats.selector_proj_params += numel;
    } else if (t.name == "candidate_selector.predecessor_codebook" ||
               t.name == "candidate_selector.successor_codebook") {
      stats.codebook_params += numel;
    } else {
      return bad("unexpected tensor " + t.name);
    }
  }
  std::sort(ranges.begin(), ranges.end());
  uint64_t cursor = 0ULL;
  for (const auto& r : ranges) {
    if (r.first != cursor) {
      return bad(r.first > cursor ? "gap in tensor data offsets" : "overlapping tensor data offsets");
    }
    cursor = r.second;
  }
  if (cursor != stats.total_data_bytes) {
    return bad("tensor data offsets do not cover total bytes");
  }
  const Dflash2ParamCounts pc = dflash2_param_counts(cfg);
  if (stats.total_params != pc.total_params() || stats.layer_params != pc.layer_params ||
      stats.fc_params != pc.fc_params || stats.norm_params != pc.norm_params ||
      stats.selector_proj_params != pc.selector_proj_params ||
      stats.codebook_params != pc.codebook_params) {
    return bad("parameter breakdown does not match Dflash2Config");
  }
  return Result<Dflash2ManifestStats>::Ok(stats);
}

}  // namespace arcjet::models::qwen4
