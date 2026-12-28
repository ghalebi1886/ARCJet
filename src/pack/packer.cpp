#include "arcjet/packer.h"
#include "arcjet/autoround.h"
#include "arcjet/dense_groups.h"
#include "arcjet/expert_reuse.h"
#include "arcjet/format_io.h"
#include "arcjet/gguf_reader.h"
#include "arcjet/kquant_xe.h"
#include "arcjet/ldlq.h"
#include "arcjet/repack_xe.h"
#include "arcjet/safetensors_reader.h"
#include "arcjet/talus_mtp.h"

#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <unordered_map>

namespace arcjet::pack {

namespace {

bool starts_with(const std::string& s, const std::string& prefix) {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a != 0 && b > UINT64_MAX / a) return false;
  out = a * b;
  return true;
}

Result<uint64_t> checked_file_size(const std::filesystem::path& p) {
  std::error_code ec;
  const uint64_t sz = std::filesystem::file_size(p, ec);
  if (ec) {
    return Result<uint64_t>::Err(ErrorCode::IO_ERROR,
                                 "file_size failed for " + p.string() + ": " + ec.message());
  }
  return Result<uint64_t>::Ok(sz);
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool contains(const std::string& s, const std::string& sub) {
  return s.find(sub) != std::string::npos;
}

const char* dtype_str(ArcjetDType dt) noexcept {
  switch (dt) {
    case ArcjetDType::FP32:
      return "FP32";
    case ArcjetDType::FP16_XE:
      return "FP16_XE";
    case ArcjetDType::W8_XE:
      return "W8_XE";
    case ArcjetDType::Q8_0_XE:
      return "Q8_0_XE";
    case ArcjetDType::W4_XE:
      return "W4_XE";
    case ArcjetDType::IQ4_XS_XE:
      return "IQ4_XS_XE";
    case ArcjetDType::Q4_K_XE:
      return "Q4_K_XE";
    case ArcjetDType::Q5_K_XE:
      return "Q5_K_XE";
    case ArcjetDType::Q6_K_XE:
      return "Q6_K_XE";
    case ArcjetDType::W6_XE:
      return "W6_XE";
    case ArcjetDType::W5_XE:
      return "W5_XE";
    case ArcjetDType::IQ4_NL:
      return "IQ4_NL";
    case ArcjetDType::Q5_1:
      return "Q5_1";
    case ArcjetDType::Q8_0:
      return "Q8_0";
    case ArcjetDType::W4_ROW128:
      return "W4_ROW128";
    default:
      return "UNKNOWN";
  }
}

bool is_conv1d_or_scalar_weight(const std::string& name, uint8_t ndim) noexcept {
  return ndim <= 1 || contains(name, "conv1d") || ends_with(name, ".bias") ||
         ends_with(name, "ssm_a");
}

uint16_t classify_layer_exec_order(const std::string& sub) noexcept {
  // MTP prefix norms/projection
  if (sub == "nextn.enorm.weight") return 1;
  if (sub == "nextn.hnorm.weight") return 2;
  if (sub == "nextn.eh_proj.weight") return 3;

  // Stage 1: Attention Hyper-Connection
  if (sub == "hc_attn_norm.weight") return 10;
  if (sub == "hc_attn_down_inject.weight") return 11;
  if (sub == "hc_attn_down.weight") return 11;
  if (sub == "hc_attn_inject.weight") return 12;
  if (sub == "hc_attn_up.weight") return 13;

  // Stage 2: PLE / Engram (injected at ple_layer_id)
  if (sub == "ple_norm_key.weight") return 20;
  if (sub == "ple_norm_query.weight") return 21;
  if (sub == "ple_norm_conv.weight") return 22;
  if (sub == "ple_conv1d.weight") return 23;
  if (sub == "ple_key.weight") return 24;
  if (sub == "ple_value.weight") return 25;

  // Stage 3a: DeltaNet projections & sequence parameters
  if (sub == "attn_qkv_gate.weight") return 30;
  if (sub == "attn_qkv.weight") return 30;
  if (sub == "attn_gate.weight") return 31;
  if (sub == "ssm_beta_alpha.weight") return 32;
  if (sub == "ssm_beta.weight") return 32;
  if (sub == "ssm_alpha.weight") return 33;
  if (sub == "ssm_dt.bias") return 34;
  if (sub == "ssm_a") return 35;
  if (sub == "ssm_conv1d.weight") return 36;
  if (sub == "ssm_norm.weight") return 37;
  if (sub == "ssm_out.weight") return 38;

  // Stage 3b: QSA projections & indexer
  if (sub == "attn_q.weight") return 40;
  if (sub == "attn_k.weight") return 41;
  if (sub == "attn_v.weight") return 42;
  if (sub == "attn_q_norm.weight") return 43;
  if (sub == "attn_k_norm.weight") return 44;
  if (sub == "indexer.q_proj.weight") return 45;
  if (sub == "indexer.k_proj.weight") return 46;
  if (sub == "indexer.q_norm.weight") return 47;
  if (sub == "indexer.k_norm.weight") return 48;
  if (sub == "attn_output.weight") return 49;

  // Stage 4: FFN Hyper-Connection
  if (sub == "hc_ffn_norm.weight") return 50;
  if (sub == "hc_ffn_down_inject.weight") return 51;
  if (sub == "hc_ffn_down.weight") return 51;
  if (sub == "hc_ffn_inject.weight") return 52;
  if (sub == "hc_ffn_up.weight") return 53;

  // Stage 5: MoE always-active router + shared expert
  if (sub == "ffn_gate_inp.weight") return 60;
  if (sub == "ffn_gate_inp_shexp.weight") return 61;
  if (sub == "ffn_gate_shexp.weight") return 62;
  if (sub == "ffn_up_shexp.weight") return 63;
  if (sub == "ffn_down_shexp.weight") return 64;

  // MTP HC head
  if (sub == "nextn.hc_head_norm.weight") return 70;
  if (sub == "nextn.hc_head_down.weight") return 71;
  if (sub == "nextn.hc_head_up.weight") return 72;

  // Routed MoE experts (gate, up, down in kernel read order)
  if (sub == "ffn_gate_exps.weight") return 100;
  if (sub == "ffn_up_exps.weight") return 101;
  if (sub == "ffn_down_exps.weight") return 102;
  return 90;
}

void classify_tensor_group(const std::string& name,
                           uint32_t num_hidden_layers,
                           uint8_t& group_kind,
                           uint16_t& layer_idx,
                           uint16_t& exec_order,
                           uint32_t& interleave_group) noexcept {
  interleave_group = 0;
  exec_order = 0;
  if (starts_with(name, "blk.")) {
    size_t dot2 = name.find('.', 4);
    if (dot2 != std::string::npos) {
      const uint32_t lid =
          static_cast<uint32_t>(std::strtoul(name.substr(4, dot2 - 4).c_str(), nullptr, 10));
      const std::string sub = name.substr(dot2 + 1);
      layer_idx = static_cast<uint16_t>(lid);
      exec_order = classify_layer_exec_order(sub);
      const bool is_routed_exp = (sub == "ffn_gate_exps.weight" || sub == "ffn_up_exps.weight" ||
                                  sub == "ffn_down_exps.weight");
      if (is_routed_exp) {
        interleave_group = lid + 1u;
      }
      if (contains(name, ".nextn.") || lid >= num_hidden_layers) {
        group_kind = 3;  // Dedicated final MTP arena (dense-hot + interleaved MTP experts)
      } else if (is_routed_exp) {
        group_kind = 2;  // Per-layer contiguous routed MoE expert arenas
      } else {
        group_kind = 1;  // Execution-ordered dense-hot backbone arena(s)
      }
      return;
    }
  }
  layer_idx = 0;
  group_kind = 0;  // Arena 0: token_embd, output_hc_*, output.weight
  if (name == "token_embd.weight") exec_order = 0;
  else if (contains(name, "hc_norm") || contains(name, "hc_head_norm")) exec_order = 10;
  else if (contains(name, "hc_down") || contains(name, "hc_head_down")) exec_order = 11;
  else if (contains(name, "hc_up") || contains(name, "hc_head_up")) exec_order = 12;
  else if (name == "output.weight") exec_order = 20;
  else exec_order = 30;
}

struct TargetEncoding {
  ArcjetDType dtype = ArcjetDType::FP32;
  ArcjetLayout layout = ArcjetLayout::ROW_MAJOR;
  uint16_t group_size = 0;
  bool has_zero_point = false;
  bool kquant_search = false;
  W8ContainerMode w8_fake_quant = W8ContainerMode::NONE;
  bool scale_word_zp = false;
};

uint8_t encode_tensor_flags(const TargetEncoding& enc) noexcept {
  uint8_t flags = 0u;
  if ((enc.dtype == ArcjetDType::W6_XE || enc.dtype == ArcjetDType::W5_XE) && enc.has_zero_point) {
    flags |= kTensorFlagHasZeroPoint;
  }
  if (enc.dtype == ArcjetDType::W4_XE && enc.scale_word_zp) {
    flags |= kTensorFlagScaleWordZp;
  }
  return flags;
}

TargetEncoding override_target(const DtypeOverride& ov, uint16_t w8_group_size) noexcept {
  if (ov.w8_fake_quant != W8ContainerMode::NONE) {
    return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, 32, false, false, ov.w8_fake_quant};
  }
  if (ov.dtype == ArcjetDType::W6_XE || ov.dtype == ArcjetDType::W5_XE) {
    const uint16_t gs = (ov.group_size == 32u || ov.group_size == 64u) ? ov.group_size : 64u;
    return {ov.dtype, ArcjetLayout::XE_VNNI4, gs, ov.has_zero_point, false,
            W8ContainerMode::NONE};
  }
  if (ov.dtype == ArcjetDType::W8_XE) {
    return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_group_size, false, false,
            W8ContainerMode::NONE};
  }
  return {ov.dtype, ArcjetLayout::XE_SG8_NIBBLE, 256, false, true, W8ContainerMode::NONE};
}

bool is_v18_profile(PackProfile p) noexcept {
  return p == PackProfile::V18_W4_XE || p == PackProfile::V18_IQ4_XS ||
         p == PackProfile::V18_HYBRID_W4 || p == PackProfile::V18_MIXED_W8_W4_ASYM;
}

bool effective_routed_exp_asym(const std::string& name, const PackOptions& opts) noexcept {
  if (opts.asymmetric_w4) return true;
  if (opts.asymmetric_moe_down) return ends_with(name, "ffn_down_exps.weight");
  return opts.profile == PackProfile::V18_MIXED_W8_W4_ASYM;
}

TargetEncoding make_routed_w4_target(const std::string& name,
                                     uint16_t gs,
                                     const PackOptions& opts) noexcept {
  if (opts.moe_scale_word_zp) {
    return {ArcjetDType::W4_XE, ArcjetLayout::XE_SG8_NIBBLE, gs, /*has_zero_point=*/false,
            /*kquant_search=*/false, W8ContainerMode::NONE, /*scale_word_zp=*/true};
  }
  return {ArcjetDType::W4_XE, ArcjetLayout::XE_SG8_NIBBLE, gs,
          effective_routed_exp_asym(name, opts)};
}

bool parse_backbone_blk_name(const std::string& name,
                             uint32_t& layer_idx_out,
                             std::string& sub_out) noexcept {
  if (!starts_with(name, "blk.")) return false;
  const size_t dot2 = name.find('.', 4);
  if (dot2 == std::string::npos || dot2 == 4) return false;
  uint64_t lid = 0;
  for (size_t i = 4; i < dot2; ++i) {
    const char c = name[i];
    if (c < '0' || c > '9') return false;
    lid = lid * 10ULL + static_cast<uint64_t>(c - '0');
    if (lid > UINT32_MAX) return false;
  }
  layer_idx_out = static_cast<uint32_t>(lid);
  sub_out = name.substr(dot2 + 1);
  return true;
}

bool is_v18_hybrid_mid_dense_w4_tensor(const std::string& canonical_name,
                                       uint32_t num_hidden_layers) noexcept {
  if (num_hidden_layers <= 4u) return false;
  uint32_t lid = 0;
  std::string sub;
  if (!parse_backbone_blk_name(canonical_name, lid, sub)) return false;
  if (contains(sub, "nextn.")) return false;
  // Keep boundary backbone layers {0, 1} and {L-2, L-1}, plus MTP blk.L+, in W8_XE.
  if (lid < 2u || (lid + 2u) >= num_hidden_layers) return false;
  // Bulk middle-layer Gated DeltaNet & shared-expert projections -> W4_XE(g32) MSE.
  // QSA/attention projections (attn_{q,k,v,output}, indexer.{q,k}_proj), PLE (ple_{key,value}),
  // DeltaNet recurrence gate (ssm_beta_alpha / ssm_{beta,alpha}), and HC stay W8_XE.
  return sub == "attn_qkv_gate.weight" ||
         sub == "attn_qkv.weight" ||
         sub == "attn_gate.weight" ||
         sub == "ssm_out.weight" ||
         sub == "ffn_gate_shexp.weight" ||
         sub == "ffn_up_shexp.weight" ||
         sub == "ffn_down_shexp.weight";
}

bool effective_fp16_router(const PackOptions& opts) noexcept {
  if (opts.fp16_router_hc) return true;
  if (opts.fp16_router_explicit) return opts.fp16_router;
  return opts.fp16_router || is_v18_profile(opts.profile);
}

bool is_hc_weight(const std::string& name) noexcept {
  return contains(name, "hc_attn_") || contains(name, "hc_ffn_") ||
         contains(name, "output_hc_") || contains(name, "hc_head_");
}

bool is_hc_inject_weight(const std::string& name) noexcept {
  return ends_with(name, "hc_attn_inject.weight") || ends_with(name, "hc_ffn_inject.weight");
}

bool is_hc_down_inject_weight(const std::string& name) noexcept {
  return ends_with(name, "hc_attn_down_inject.weight") ||
         ends_with(name, "hc_ffn_down_inject.weight");
}

bool is_hc_down_or_up_weight(const std::string& name, uint8_t ndim) noexcept {
  return ndim == 2 && is_hc_weight(name) && !contains(name, "_norm") &&
         !is_hc_inject_weight(name) && !is_hc_down_inject_weight(name);
}

bool split_hc_down_inject_names(const std::string& fused_name,
                                std::string& down_name,
                                std::string& inject_name) {
  constexpr const char* kSuffix = "_down_inject.weight";
  const size_t slen = std::strlen(kSuffix);
  if (!ends_with(fused_name, kSuffix)) return false;
  const std::string pfx = fused_name.substr(0, fused_name.size() - slen);
  down_name = pfx + "_down.weight";
  inject_name = pfx + "_inject.weight";
  return true;
}

bool is_router_matrix(const std::string& name, uint8_t ndim) noexcept {
  return ndim == 2 && ends_with(name, "ffn_gate_inp.weight");
}

bool is_fp16_router_or_hc_matrix(const std::string& name, uint8_t ndim) noexcept {
  if (ndim != 2) return false;
  if (ends_with(name, "ffn_gate_inp.weight")) return true;
  if (is_hc_weight(name) && !contains(name, "_norm")) return true;
  return false;
}

bool is_st_scale_tensor_name(const std::string& name) noexcept {
  return ends_with(name, "_scale_inv") || ends_with(name, ".scale_inv") ||
         ends_with(name, ".weight_scale") || ends_with(name, ".input_scale") ||
         ends_with(name, ".activation_scale") || ends_with(name, ".scale") ||
         ends_with(name, "_scale");
}

const SafetensorsTensorInfo* find_st_scale_tensor(const SafetensorsReader& sr,
                                                  const std::string& weight_name) noexcept {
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

const SafetensorsTensorInfo* find_engram_shard_scale_tensor(
    const SafetensorsReader& sr, const std::string& shard_name) noexcept {
  if (const auto* sc = find_st_scale_tensor(sr, shard_name)) {
    return sc;
  }
  constexpr const char* kAnchor = "ngram_embedding.";
  const size_t pos = shard_name.find(kAnchor);
  if (pos != std::string::npos) {
    const std::string base = shard_name.substr(0, pos + std::strlen(kAnchor));
    for (const char* suf : {"weight_scale_inv", "weight_scale", "scale_inv", "scale"}) {
      if (const auto* sc = sr.find_tensor(base + suf)) {
        return sc;
      }
    }
  }
  return nullptr;
}

uint16_t read_le_u16(const uint8_t* p) noexcept {
  uint16_t v = 0;
  std::memcpy(&v, p, 2);
  return v;
}

uint32_t read_le_u32(const uint8_t* p) noexcept {
  uint32_t v = 0;
  std::memcpy(&v, p, 4);
  return v;
}

Result<std::vector<float>> parse_npy_f32_array(const uint8_t* data, size_t size,
                                               const std::string& entry_name) {
  if (size < 10 || std::memcmp(data, "\x93NUMPY", 6) != 0) {
    return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                           "invalid .npy magic in npz entry: " + entry_name);
  }
  const uint8_t major = data[6];
  size_t hdr_len = 0;
  size_t hdr_off = 0;
  if (major == 1) {
    hdr_len = read_le_u16(data + 8);
    hdr_off = 10;
  } else if (major == 2 || major == 3) {
    if (size < 12) {
      return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                             "truncated .npy v2 header in: " + entry_name);
    }
    hdr_len = read_le_u32(data + 8);
    hdr_off = 12;
  } else {
    return Result<std::vector<float>>::Err(ErrorCode::UNSUPPORTED,
                                           "unsupported .npy version in: " + entry_name);
  }
  if (hdr_off > size || hdr_len > size - hdr_off) {
    return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                           "truncated .npy header body in: " + entry_name);
  }
  const std::string hdr(reinterpret_cast<const char*>(data + hdr_off), hdr_len);
  const size_t payload_off = hdr_off + hdr_len;
  const size_t payload_bytes = size - payload_off;
  const bool is_f32 = (hdr.find("'<f4'") != std::string::npos ||
                       hdr.find("\"<f4\"") != std::string::npos ||
                       hdr.find("'|f4'") != std::string::npos);
  const bool is_f64 = (hdr.find("'<f8'") != std::string::npos ||
                       hdr.find("\"<f8\"") != std::string::npos);
  if (!is_f32 && !is_f64) {
    return Result<std::vector<float>>::Err(ErrorCode::UNSUPPORTED,
                                           "npz imatrix entry must be float32/float64: " +
                                               entry_name);
  }
  const size_t elem_sz = is_f32 ? 4u : 8u;
  if (payload_bytes % elem_sz != 0) {
    return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                           "misaligned .npy payload in: " + entry_name);
  }
  const size_t n = payload_bytes / elem_sz;
  std::vector<float> vals(n);
  if (is_f32) {
    if (n > 0) std::memcpy(vals.data(), data + payload_off, payload_bytes);
  } else {
    for (size_t i = 0; i < n; ++i) {
      double d = 0.0;
      std::memcpy(&d, data + payload_off + i * 8, 8);
      vals[i] = static_cast<float>(d);
    }
  }
  for (float v : vals) {
    if (!std::isfinite(v)) {
      return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                             "non-finite float in npz imatrix entry: " +
                                                 entry_name);
    }
  }
  return Result<std::vector<float>>::Ok(std::move(vals));
}

Result<std::unordered_map<std::string, std::vector<float>>> load_calib_imatrix(
    const std::string& path,
    uint32_t num_hidden_layers = Qwen4Config::num_hidden_layers) {
  using ImatMap = std::unordered_map<std::string, std::vector<float>>;
  ImatMap out;
  if (path.empty()) return Result<ImatMap>::Ok(std::move(out));
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    return Result<ImatMap>::Err(ErrorCode::IO_ERROR, "failed to open calib imatrix file: " + path);
  }
  const std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)),
                                 std::istreambuf_iterator<char>());
  if (raw.empty()) return Result<ImatMap>::Ok(std::move(out));

  auto add_canonical_aliases = [&](ImatMap& map) {
    std::vector<std::pair<std::string, std::vector<float>>> extras;
    for (const auto& [k, v] : map) {
      const std::string cname = canonicalize_safetensors_name(k, num_hidden_layers);
      if (!cname.empty() && cname != k && map.find(cname) == map.end()) {
        extras.emplace_back(cname, v);
      }
    }
    for (auto& [k, v] : extras) map.emplace(std::move(k), std::move(v));
  };

  // 1. Uncompressed .npz (ZIP of .npy arrays, default `np.savez` output).
  if (raw.size() >= 4 && raw[0] == 'P' && raw[1] == 'K' && raw[2] == 3 && raw[3] == 4) {
    // Locate ZIP End-Of-Central-Directory (PK\x05\x06) to handle both regular and data-descriptor entries.
    size_t eocd = std::string::npos;
    const size_t min_pos = raw.size() > 65557 ? raw.size() - 65557 : 0;
    for (size_t i = raw.size() >= 22 ? raw.size() - 22 : 0;; --i) {
      if (raw[i] == 'P' && raw[i + 1] == 'K' && raw[i + 2] == 5 && raw[i + 3] == 6) {
        eocd = i;
        break;
      }
      if (i == min_pos) break;
    }
    if (eocd == std::string::npos) {
      return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                  "corrupt .npz archive (missing EOCD): " + path);
    }
    const uint16_t num_entries = read_le_u16(raw.data() + eocd + 10);
    const uint32_t cd_size = read_le_u32(raw.data() + eocd + 12);
    const uint32_t cd_off = read_le_u32(raw.data() + eocd + 16);
    if (static_cast<uint64_t>(cd_off) + static_cast<uint64_t>(cd_size) > raw.size()) {
      return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                  "corrupt .npz central directory bounds: " + path);
    }
    size_t pos = cd_off;
    for (uint16_t e = 0; e < num_entries; ++e) {
      if (pos + 46 > raw.size() || raw[pos] != 'P' || raw[pos + 1] != 'K' ||
          raw[pos + 2] != 1 || raw[pos + 3] != 2) {
        return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                    "corrupt .npz central directory entry: " + path);
      }
      const uint16_t method = read_le_u16(raw.data() + pos + 10);
      const uint32_t comp_sz = read_le_u32(raw.data() + pos + 20);
      const uint32_t uncomp_sz = read_le_u32(raw.data() + pos + 24);
      const uint16_t name_len = read_le_u16(raw.data() + pos + 28);
      const uint16_t extra_len = read_le_u16(raw.data() + pos + 30);
      const uint16_t comment_len = read_le_u16(raw.data() + pos + 32);
      const uint32_t lfh_off = read_le_u32(raw.data() + pos + 42);
      if (pos + 46 + name_len + extra_len + comment_len > raw.size()) {
        return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                    "truncated .npz central directory entry: " + path);
      }
      std::string fname(reinterpret_cast<const char*>(raw.data() + pos + 46), name_len);
      pos += 46 + name_len + extra_len + comment_len;
      if (method != 0 || comp_sz != uncomp_sz) {
        return Result<ImatMap>::Err(
            ErrorCode::UNSUPPORTED,
            "compressed .npz (savez_compressed) is not supported; save with uncompressed np.savez "
            "or .bin/.json: " +
                fname);
      }
      if (lfh_off + 30 > raw.size() || raw[lfh_off] != 'P' || raw[lfh_off + 1] != 'K' ||
          raw[lfh_off + 2] != 3 || raw[lfh_off + 3] != 4) {
        return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                    "corrupt .npz local header for " + fname);
      }
      const uint16_t l_name = read_le_u16(raw.data() + lfh_off + 26);
      const uint16_t l_extra = read_le_u16(raw.data() + lfh_off + 28);
      const uint64_t data_off = static_cast<uint64_t>(lfh_off) + 30 + l_name + l_extra;
      if (data_off + uncomp_sz > raw.size()) {
        return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                    "truncated .npz entry payload: " + fname);
      }
      if (!ends_with(fname, ".npy")) continue;
      auto arr_res = parse_npy_f32_array(raw.data() + data_off, uncomp_sz, fname);
      if (!arr_res.ok()) return Result<ImatMap>::Err(arr_res.error(), arr_res.message());
      const std::string key = fname.substr(0, fname.size() - 4);
      if (!arr_res.value().empty()) out[key] = std::move(arr_res.value());
    }
    add_canonical_aliases(out);
    return Result<ImatMap>::Ok(std::move(out));
  }

  // 2. ARCJet binary imatrix (`AJIM\x01\0\0\0`, u32 count, [u32 name_len, name, u32 nval, f32[]]).
  if (raw.size() >= 12 && std::memcmp(raw.data(), "AJIM\x01\0\0\0", 8) == 0) {
    const uint32_t count = read_le_u32(raw.data() + 8);
    size_t pos = 12;
    for (uint32_t i = 0; i < count; ++i) {
      if (pos + 4 > raw.size()) {
        return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT, "truncated AJIM imatrix: " + path);
      }
      const uint32_t nlen = read_le_u32(raw.data() + pos);
      pos += 4;
      if (nlen == 0 || nlen > 4096 || pos + nlen + 4 > raw.size()) {
        return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                    "corrupt AJIM entry name in: " + path);
      }
      std::string key(reinterpret_cast<const char*>(raw.data() + pos), nlen);
      pos += nlen;
      const uint32_t nval = read_le_u32(raw.data() + pos);
      pos += 4;
      const uint64_t bytes = static_cast<uint64_t>(nval) * 4ULL;
      if (bytes > raw.size() - pos) {
        return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                    "truncated AJIM values for: " + key);
      }
      std::vector<float> vals(nval);
      if (nval > 0) std::memcpy(vals.data(), raw.data() + pos, static_cast<size_t>(bytes));
      pos += static_cast<size_t>(bytes);
      for (float v : vals) {
        if (!std::isfinite(v)) {
          return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                      "non-finite value in AJIM imatrix for: " + key);
        }
      }
      if (!vals.empty()) out[std::move(key)] = std::move(vals);
    }
    add_canonical_aliases(out);
    return Result<ImatMap>::Ok(std::move(out));
  }

  // 3. llama.cpp / ggml binary imatrix (i32 n_entries, [i32 name_len, name, i32 ncall, i32 nval, f32[]]).
  if (raw.size() >= 16 && raw[0] != '{' && raw[0] != '#' &&
      !std::isspace(static_cast<unsigned char>(raw[0]))) {
    int32_t n_entries = 0;
    std::memcpy(&n_entries, raw.data(), 4);
    if (n_entries > 0 && n_entries < 1000000) {
      ImatMap bin_map;
      size_t pos = 4;
      bool ok_bin = true;
      for (int32_t e = 0; e < n_entries; ++e) {
        if (pos + 4 > raw.size()) {
          ok_bin = false;
          break;
        }
        int32_t nlen = 0;
        std::memcpy(&nlen, raw.data() + pos, 4);
        pos += 4;
        if (nlen <= 0 || nlen > 1024 || pos + static_cast<size_t>(nlen) + 8 > raw.size()) {
          ok_bin = false;
          break;
        }
        std::string key(reinterpret_cast<const char*>(raw.data() + pos),
                        static_cast<size_t>(nlen));
        pos += static_cast<size_t>(nlen);
        int32_t ncall = 0, nval = 0;
        std::memcpy(&ncall, raw.data() + pos, 4);
        std::memcpy(&nval, raw.data() + pos + 4, 4);
        pos += 8;
        if (nval <= 0 || static_cast<uint64_t>(nval) * 4ULL > raw.size() - pos) {
          ok_bin = false;
          break;
        }
        std::vector<float> vals(static_cast<size_t>(nval));
        std::memcpy(vals.data(), raw.data() + pos, static_cast<size_t>(nval) * 4u);
        pos += static_cast<size_t>(nval) * 4u;
        const float denom = (ncall > 0) ? static_cast<float>(ncall) : 1.0f;
        for (float& v : vals) {
          v /= denom;
          if (!std::isfinite(v)) ok_bin = false;
        }
        if (!ok_bin) break;
        bin_map[std::move(key)] = std::move(vals);
      }
      if (ok_bin && pos == raw.size()) {
        add_canonical_aliases(bin_map);
        return Result<ImatMap>::Ok(std::move(bin_map));
      }
    }
  }

  const std::string text(reinterpret_cast<const char*>(raw.data()), raw.size());
  size_t pos = 0;
  auto skip_ws = [&]() {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
  };
  skip_ws();
  if (pos >= text.size()) return Result<ImatMap>::Ok(std::move(out));

  if (text[pos] == '{') {
    // Strict JSON object parser: {"tensor_name": [v0, v1, ...], ...} across arbitrary newlines.
    ++pos;
    skip_ws();
    if (pos < text.size() && text[pos] == '}') {
      ++pos;
      skip_ws();
      if (pos != text.size()) {
        return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                    "trailing characters after JSON imatrix object");
      }
      return Result<ImatMap>::Ok(std::move(out));
    }
    auto parse_json_str = [&](std::string& s) -> bool {
      skip_ws();
      if (pos >= text.size() || text[pos] != '"') return false;
      ++pos;
      s.clear();
      while (pos < text.size()) {
        const char c = text[pos++];
        if (c == '"') return true;
        if (c == '\\') {
          if (pos >= text.size()) return false;
          s.push_back(text[pos++]);
        } else {
          s.push_back(c);
        }
      }
      return false;
    };
    while (pos < text.size()) {
      std::string key;
      if (!parse_json_str(key)) {
        return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT, "malformed key in JSON imatrix");
      }
      skip_ws();
      if (pos >= text.size() || text[pos] != ':') {
        return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT, "expected ':' in JSON imatrix");
      }
      ++pos;
      skip_ws();
      if (pos >= text.size() || text[pos] != '[') {
        return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                    "expected '[' array in JSON imatrix for " + key);
      }
      ++pos;
      skip_ws();
      std::vector<float> vals;
      if (pos < text.size() && text[pos] == ']') {
        ++pos;
      } else {
        while (pos < text.size()) {
          skip_ws();
          const char* start = text.c_str() + pos;
          char* endp = nullptr;
          errno = 0;
          const float v = std::strtof(start, &endp);
          if (endp == start || errno == ERANGE || !std::isfinite(v)) {
            return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                        "invalid float in JSON imatrix for " + key);
          }
          pos = static_cast<size_t>(endp - text.c_str());
          vals.push_back(v);
          skip_ws();
          if (pos < text.size() && text[pos] == ',') {
            ++pos;
            continue;
          }
          if (pos < text.size() && text[pos] == ']') {
            ++pos;
            break;
          }
          return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                      "expected ',' or ']' in JSON imatrix for " + key);
        }
      }
      if (!vals.empty()) out[key] = std::move(vals);
      skip_ws();
      if (pos < text.size() && text[pos] == ',') {
        ++pos;
        continue;
      }
      if (pos < text.size() && text[pos] == '}') {
        ++pos;
        skip_ws();
        if (pos != text.size()) {
          return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                      "trailing characters after JSON imatrix object");
        }
        add_canonical_aliases(out);
        return Result<ImatMap>::Ok(std::move(out));
      }
      return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT,
                                  "expected ',' or '}' in JSON imatrix");
    }
    return Result<ImatMap>::Err(ErrorCode::CORRUPT_FORMAT, "unterminated JSON imatrix object");
  }

  // Line-oriented text parser: `<tensor_name> <v0> <v1> ...` or `<tensor_name>: [v0, v1, ...]`.
  std::istringstream file_ss(text);
  std::string line;
  while (std::getline(file_ss, line)) {
    for (char& c : line) {
      if (c == '[' || c == ']' || c == ',' || c == '"' || c == ':') c = ' ';
    }
    std::istringstream iss(line);
    std::string name;
    if (!(iss >> name)) continue;
    if (name[0] == '#') continue;
    std::vector<float> vals;
    float v = 0.0f;
    while (iss >> v) {
      vals.push_back(v);
    }
    if (!vals.empty()) {
      out[name] = std::move(vals);
    }
  }
  add_canonical_aliases(out);
  return Result<ImatMap>::Ok(std::move(out));
}

Result<uint64_t> compute_packed_tensor_bytes(const TargetEncoding& enc,
                                             const std::array<uint64_t, 4>& shape,
                                             uint8_t ndim,
                                             const std::string& name) {
  if (enc.dtype == ArcjetDType::FP32) {
    uint64_t elems = 1;
    for (uint8_t d = 0; d < ndim && d < 4; ++d) {
      if (!checked_mul(elems, shape[d], elems)) {
        return Result<uint64_t>::Err(ErrorCode::CORRUPT_FORMAT,
                                     "FP32 element count overflow for " + name);
      }
    }
    uint64_t bytes = 0;
    if (!checked_mul(elems, 4ULL, bytes)) {
      return Result<uint64_t>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "FP32 byte size overflow for " + name);
    }
    return Result<uint64_t>::Ok(bytes);
  }
  if (ndim == 2) {
    const uint64_t bytes = xe_packed_matrix_bytes(enc.dtype, shape[0], shape[1], enc.group_size, 1,
                                                  enc.has_zero_point);
    if (bytes == 0 && shape[0] > 0 && shape[1] > 0) {
      return Result<uint64_t>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "packed byte size overflow for " + name);
    }
    return Result<uint64_t>::Ok(bytes);
  }
  if (ndim == 3) {
    const uint64_t bytes = xe_packed_matrix_bytes(enc.dtype, shape[1], shape[2], enc.group_size,
                                                  shape[0], enc.has_zero_point);
    if (bytes == 0 && shape[0] > 0 && shape[1] > 0 && shape[2] > 0) {
      return Result<uint64_t>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "packed byte size overflow for " + name);
    }
    return Result<uint64_t>::Ok(bytes);
  }
  return Result<uint64_t>::Err(ErrorCode::CORRUPT_FORMAT,
                               "unsupported quantized tensor ndim for " + name);
}

struct HcSplitPlanEntry {
  std::string canonical_name;
  TargetEncoding enc;
  uint32_t tid = 0;
  uint64_t row_start = 0;
  uint64_t row_count = 0;
};

template <typename ChooseEncFn>
Result<std::vector<HcSplitPlanEntry>> plan_split_hc_down_inject(
    ArcjetWriter& writer,
    const ArcjetModelConfig& cfg,
    const std::string& fused_name,
    uint64_t total_rows,
    uint64_t cols,
    ChooseEncFn&& choose_enc) {
  std::vector<HcSplitPlanEntry> out;
  if (!is_hc_down_inject_weight(fused_name) || cfg.hc_count == 0 || total_rows <= cfg.hc_count) {
    return Result<std::vector<HcSplitPlanEntry>>::Ok(std::move(out));
  }
  std::string dn_name, inj_name;
  if (!split_hc_down_inject_names(fused_name, dn_name, inj_name)) {
    return Result<std::vector<HcSplitPlanEntry>>::Ok(std::move(out));
  }
  const uint64_t down_rows = total_rows - cfg.hc_count;
  const uint64_t inj_rows = cfg.hc_count;
  out.reserve(2);
  for (int part = 0; part < 2; ++part) {
    const std::string& cname = (part == 0) ? dn_name : inj_name;
    const uint64_t r0 = (part == 0) ? 0 : down_rows;
    const uint64_t rc = (part == 0) ? down_rows : inj_rows;
    const TargetEncoding enc = choose_enc(cname);
    const std::array<uint64_t, 4> shape = {rc, cols, 0, 0};
    auto pbytes_res = compute_packed_tensor_bytes(enc, shape, 2, cname);
    if (!pbytes_res.ok()) {
      return Result<std::vector<HcSplitPlanEntry>>::Err(pbytes_res.error(), pbytes_res.message());
    }
    uint8_t gk = 1;
    uint16_t lid = 0, eord = 0;
    uint32_t igrp = 0;
    classify_tensor_group(cname, cfg.num_hidden_layers, gk, lid, eord, igrp);
    PlannedTensorInput plan{};
    plan.name = cname;
    plan.dtype = enc.dtype;
    plan.layout = enc.layout;
    plan.ndim = 2;
    plan.quant_group_size = enc.group_size;
    plan.shape = shape;
    plan.byte_size = pbytes_res.value();
    plan.layer_idx = lid;
    plan.group_kind = gk;
    plan.exec_order = eord;
    plan.tensor_flags = encode_tensor_flags(enc);
    auto tid_res = writer.add_tensor_plan(plan);
    if (!tid_res.ok()) {
      return Result<std::vector<HcSplitPlanEntry>>::Err(tid_res.error(), tid_res.message());
    }
    out.push_back({cname, enc, tid_res.value(), r0, rc});
  }
  return Result<std::vector<HcSplitPlanEntry>>::Ok(std::move(out));
}

const std::vector<float>* find_imatrix_for_tensor(
    const std::string& canonical_name,
    const std::unordered_map<std::string, std::vector<float>>& imatrix_map) noexcept {
  auto it = imatrix_map.find(canonical_name);
  if (it != imatrix_map.end() && !it->second.empty()) return &it->second;
  // Shared-input fallbacks between fused `attn_qkv_gate.weight` and split `attn_qkv`/`attn_gate`.
  uint32_t lid = 0;
  std::string sub;
  if (parse_backbone_blk_name(canonical_name, lid, sub)) {
    const std::string pfx = "blk." + std::to_string(lid) + ".";
    if (sub == "attn_qkv.weight" || sub == "attn_gate.weight") {
      it = imatrix_map.find(pfx + "attn_qkv_gate.weight");
      if (it != imatrix_map.end() && !it->second.empty()) return &it->second;
    } else if (sub == "attn_qkv_gate.weight") {
      it = imatrix_map.find(pfx + "attn_qkv.weight");
      if (it != imatrix_map.end() && !it->second.empty()) return &it->second;
      it = imatrix_map.find(pfx + "attn_gate.weight");
      if (it != imatrix_map.end() && !it->second.empty()) return &it->second;
    }
  }
  return nullptr;
}

QuantizeOptions make_quant_opts(
    const PackOptions& opts,
    const std::string& canonical_name,
    const TargetEncoding& enc,
    const std::unordered_map<std::string, std::vector<float>>& imatrix_map,
    const std::vector<float>* override_imat = nullptr) noexcept {
  QuantizeOptions qo{};
  const bool hc_w4 = (opts.hc_w4_mse || opts.hc_w4_sym) && is_hc_weight(canonical_name);
  qo.awq_mse = opts.awq_mse || is_v18_profile(opts.profile) || hc_w4;
  qo.asymmetric_w4 = (enc.dtype == ArcjetDType::W4_XE && enc.has_zero_point);
  qo.hadamard_w4 = opts.hadamard_w4;
  qo.kquant_search = enc.kquant_search;
  qo.threads = opts.threads;
  qo.w8_fake_quant = enc.w8_fake_quant;
  qo.zp_no_subnormal = opts.zp_no_subnormal;
  qo.scale_word_zp =
      (((enc.dtype == ArcjetDType::W6_XE || enc.dtype == ArcjetDType::W5_XE) &&
        enc.has_zero_point) ||
       (enc.dtype == ArcjetDType::W4_XE && enc.scale_word_zp));
  if (enc.dtype == ArcjetDType::W4_XE && enc.scale_word_zp) {
    qo.awq_mse = true;
    qo.zp_no_subnormal = true;
  }
  const std::vector<float>* im =
      (override_imat != nullptr && !override_imat->empty())
          ? override_imat
          : find_imatrix_for_tensor(canonical_name, imatrix_map);
  if (im != nullptr) {
    qo.imatrix = im->data();
    qo.imatrix_len = im->size();
  }
  return qo;
}

TargetEncoding choose_gguf_target(const std::string& name,
                                  GgmlType src_type,
                                  uint8_t ndim,
                                  const PackOptions& opts,
                                  bool fp16_router,
                                  bool hc_w4_mse,
                                  uint32_t num_hidden_layers) noexcept {
  const uint16_t w8_gs = (opts.w8_group_size != 0) ? opts.w8_group_size : opts.group_size;
  if (is_conv1d_or_scalar_weight(name, ndim)) {
    return {ArcjetDType::FP32, ArcjetLayout::ROW_MAJOR, 0, false};
  }
  if (hc_w4_mse && ndim == 2 && is_hc_inject_weight(name)) {
    return {ArcjetDType::FP16_XE, ArcjetLayout::XE_VNNI2, 0, false};
  }
  if (hc_w4_mse && is_hc_down_or_up_weight(name, ndim)) {
    return {ArcjetDType::W4_XE, ArcjetLayout::XE_SG8_NIBBLE, 32, !opts.hc_w4_sym};
  }
  if (opts.fp16_router_hc && is_fp16_router_or_hc_matrix(name, ndim)) {
    return {ArcjetDType::FP16_XE, ArcjetLayout::XE_VNNI2, 0, false};
  }
  if (fp16_router && is_router_matrix(name, ndim)) {
    return {ArcjetDType::FP16_XE, ArcjetLayout::XE_VNNI2, 0, false};
  }
  if (opts.profile == PackProfile::PRESERVE_GGUF) {
    switch (src_type) {
      case GgmlType::F32:
        return {ArcjetDType::FP32, ArcjetLayout::ROW_MAJOR, 0, false};
      case GgmlType::F16:
      case GgmlType::BF16:
        return {ArcjetDType::FP16_XE, ArcjetLayout::XE_VNNI2, 0, false};
      case GgmlType::Q8_0:
        return {ArcjetDType::Q8_0_XE, ArcjetLayout::XE_VNNI4, 32, false};
      case GgmlType::IQ4_XS:
        return {ArcjetDType::IQ4_XS_XE, ArcjetLayout::XE_SG8_NIBBLE, 256, false};
      case GgmlType::Q4_K:
        return {ArcjetDType::Q4_K_XE, ArcjetLayout::XE_SG8_NIBBLE, 256, false};
      case GgmlType::Q5_K:
        return {ArcjetDType::Q5_K_XE, ArcjetLayout::XE_SG8_NIBBLE, 256, false};
      case GgmlType::Q6_K:
        return {ArcjetDType::Q6_K_XE, ArcjetLayout::XE_SG8_NIBBLE, 256, false};
      default:
        return {ArcjetDType::FP16_XE, ArcjetLayout::XE_VNNI2, 0, false};
    }
  }
  if (src_type == GgmlType::F32 &&
      (ends_with(name, "ffn_gate_inp.weight") || ends_with(name, "ffn_gate_inp_shexp.weight"))) {
    return {ArcjetDType::FP32, ArcjetLayout::ROW_MAJOR, 0, false};
  }
  if (opts.profile == PackProfile::NATIVE_W8) {
    return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
  }
  if (opts.profile == PackProfile::NATIVE_W4 || opts.profile == PackProfile::V18_W4_XE) {
    if (name == "token_embd.weight" || name == "output.weight" || is_hc_weight(name)) {
      return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
    }
    const bool routed_exps = contains(name, "_exps.weight");
    if (routed_exps) {
      return make_routed_w4_target(name, opts.group_size, opts);
    }
    const uint16_t w4_gs =
        (opts.dense_w4_group_size != 0) ? opts.dense_w4_group_size : opts.group_size;
    return {ArcjetDType::W4_XE, ArcjetLayout::XE_SG8_NIBBLE, w4_gs, opts.asymmetric_w4};
  }
  if (opts.profile == PackProfile::V18_HYBRID_W4) {
    if (contains(name, "_exps.weight")) {
      return make_routed_w4_target(name, opts.group_size, opts);
    }
    if (!is_hc_weight(name) && is_v18_hybrid_mid_dense_w4_tensor(name, num_hidden_layers)) {
      const uint16_t w4_gs =
          (opts.dense_w4_group_size != 0) ? opts.dense_w4_group_size : opts.group_size;
      return {ArcjetDType::W4_XE, ArcjetLayout::XE_SG8_NIBBLE, w4_gs, opts.asymmetric_w4};
    }
    return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
  }
  if (opts.profile == PackProfile::NATIVE_IQ4_XS || opts.profile == PackProfile::V18_IQ4_XS) {
    if (name == "token_embd.weight" || name == "output.weight" || is_hc_weight(name)) {
      return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
    }
    return {ArcjetDType::IQ4_XS_XE, ArcjetLayout::XE_SG8_NIBBLE, 256, false};
  }
  if (opts.profile == PackProfile::MIXED_W8_IQ4_XS) {
    if (contains(name, "_exps.weight")) {
      return {ArcjetDType::IQ4_XS_XE, ArcjetLayout::XE_SG8_NIBBLE, 256, false};
    }
    return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
  }
  if (opts.profile == PackProfile::MIXED_W8_Q6) {
    if (contains(name, "_exps.weight")) {
      return {ArcjetDType::Q6_K_XE, ArcjetLayout::XE_SG8_NIBBLE, 256, false};
    }
    return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
  }
  // MIXED_W8_W4 / V18_MIXED_W8_W4_ASYM: routed MoE experts in W4_XE,
  // attention/DeltaNet/shared/HC/head/MTP in W8_XE.
  if (contains(name, "_exps.weight")) {
    return make_routed_w4_target(name, opts.group_size, opts);
  }
  return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
}

TargetEncoding choose_safetensors_target(const std::string& canonical_name,
                                         uint8_t ndim,
                                         const PackOptions& opts,
                                         bool fp16_router,
                                         bool hc_w4_mse,
                                         uint32_t num_hidden_layers) noexcept {
  const uint16_t w8_gs = (opts.w8_group_size != 0) ? opts.w8_group_size : opts.group_size;
  if (is_conv1d_or_scalar_weight(canonical_name, ndim)) {
    return {ArcjetDType::FP32, ArcjetLayout::ROW_MAJOR, 0, false};
  }
  if (const auto* ov = find_dtype_override(opts.dtype_overrides, canonical_name, num_hidden_layers)) {
    return override_target(*ov, w8_gs);
  }
  if (hc_w4_mse && ndim == 2 && is_hc_inject_weight(canonical_name)) {
    return {ArcjetDType::FP16_XE, ArcjetLayout::XE_VNNI2, 0, false};
  }
  if (hc_w4_mse && is_hc_down_or_up_weight(canonical_name, ndim)) {
    return {ArcjetDType::W4_XE, ArcjetLayout::XE_SG8_NIBBLE, 32, !opts.hc_w4_sym};
  }
  if (opts.fp16_router_hc && is_fp16_router_or_hc_matrix(canonical_name, ndim)) {
    return {ArcjetDType::FP16_XE, ArcjetLayout::XE_VNNI2, 0, false};
  }
  if (fp16_router && is_router_matrix(canonical_name, ndim)) {
    return {ArcjetDType::FP16_XE, ArcjetLayout::XE_VNNI2, 0, false};
  }
  if (ends_with(canonical_name, "ffn_gate_inp.weight") ||
      ends_with(canonical_name, "ffn_gate_inp_shexp.weight")) {
    return {ArcjetDType::FP32, ArcjetLayout::ROW_MAJOR, 0, false};
  }
  if (opts.profile == PackProfile::NATIVE_W8 || opts.profile == PackProfile::PRESERVE_GGUF) {
    return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
  }
  if (opts.profile == PackProfile::NATIVE_W4 || opts.profile == PackProfile::V18_W4_XE) {
    if (canonical_name == "token_embd.weight" || canonical_name == "output.weight" ||
        is_hc_weight(canonical_name)) {
      return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
    }
    const bool routed_exps = contains(canonical_name, "_exps.weight");
    if (routed_exps) {
      return make_routed_w4_target(canonical_name, opts.group_size, opts);
    }
    const uint16_t w4_gs =
        (opts.dense_w4_group_size != 0) ? opts.dense_w4_group_size : opts.group_size;
    return {ArcjetDType::W4_XE, ArcjetLayout::XE_SG8_NIBBLE, w4_gs, opts.asymmetric_w4};
  }
  if (opts.profile == PackProfile::V18_HYBRID_W4) {
    if (contains(canonical_name, "_exps.weight")) {
      return make_routed_w4_target(canonical_name, opts.group_size, opts);
    }
    if (!is_hc_weight(canonical_name) &&
        is_v18_hybrid_mid_dense_w4_tensor(canonical_name, num_hidden_layers)) {
      const uint16_t w4_gs =
          (opts.dense_w4_group_size != 0) ? opts.dense_w4_group_size : opts.group_size;
      return {ArcjetDType::W4_XE, ArcjetLayout::XE_SG8_NIBBLE, w4_gs, opts.asymmetric_w4};
    }
    return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
  }
  if (opts.profile == PackProfile::NATIVE_IQ4_XS || opts.profile == PackProfile::V18_IQ4_XS) {
    if (canonical_name == "token_embd.weight" || canonical_name == "output.weight" ||
        is_hc_weight(canonical_name)) {
      return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
    }
    return {ArcjetDType::IQ4_XS_XE, ArcjetLayout::XE_SG8_NIBBLE, 256, false};
  }
  if (opts.profile == PackProfile::MIXED_W8_IQ4_XS) {
    if (contains(canonical_name, "_exps.weight")) {
      return {ArcjetDType::IQ4_XS_XE, ArcjetLayout::XE_SG8_NIBBLE, 256, false};
    }
    return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
  }
  if (opts.profile == PackProfile::MIXED_W8_Q6) {
    if (contains(canonical_name, "_exps.weight")) {
      return {ArcjetDType::Q6_K_XE, ArcjetLayout::XE_SG8_NIBBLE, 256, false};
    }
    return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
  }
  // MIXED_W8_W4 / V18_MIXED_W8_W4_ASYM
  if (contains(canonical_name, "_exps.weight")) {
    return make_routed_w4_target(canonical_name, opts.group_size, opts);
  }
  return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, w8_gs, false};
}

bool is_safetensors_checkpoint(const std::string& path) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (fs::is_directory(path, ec)) {
    if (fs::exists(fs::path(path) / "model.safetensors.index.json", ec) ||
        fs::exists(fs::path(path) / "model.safetensors", ec)) {
      return true;
    }
    for (const auto& e : fs::directory_iterator(path, ec)) {
      if (e.is_regular_file() && ends_with(e.path().filename().string(), ".safetensors")) {
        return true;
      }
    }
    return false;
  }
  return ends_with(path, ".safetensors") || ends_with(path, ".safetensors.index.json");
}

void fill_engram_header_ple(ArcjetEngramHeader& ehdr, const PleMetadata& ple) noexcept {
  ehdr.ple_layer_id = ple.layer_id;
  ehdr.ple_ngram_size = ple.ngram_size;
  ehdr.ple_heads_per_ngram = ple.heads_per_ngram;
  ehdr.ple_eos_token_id = ple.eos_token_id;
  ehdr.ple_image_token_id = ple.image_token_id;
  for (size_t i = 0; i < std::min<size_t>(ple.layer_multipliers.size(), 8); ++i) {
    ehdr.ple_layer_multipliers[i] = ple.layer_multipliers[i];
  }
  for (size_t i = 0; i < std::min<size_t>(ple.head_offsets.size(), 32); ++i) {
    ehdr.ple_head_offsets[i] = ple.head_offsets[i];
  }
  for (size_t i = 0; i < std::min<size_t>(ple.head_vocab_sizes.size(), 32); ++i) {
    ehdr.ple_head_vocab_sizes[i] = ple.head_vocab_sizes[i];
  }
}

std::string map_subname_safetensors(const std::string& sub, bool is_mtp) {
  if (sub == "hc_attn.norm.weight" || sub == "hc_attn_norm.weight" ||
      sub == "attn_hyper_connection.hc_norm.weight") {
    return "hc_attn_norm.weight";
  }
  if (sub == "hc_attn.down_inject.weight" || sub == "hc_attn_down_inject.weight") return "hc_attn_down_inject.weight";
  if (sub == "hc_attn.down.weight" || sub == "hc_attn_down.weight" ||
      sub == "attn_hyper_connection.input_mix_weight_down.weight") {
    return "hc_attn_down.weight";
  }
  if (sub == "hc_attn.inject.weight" || sub == "hc_attn_inject.weight" ||
      sub == "attn_hyper_connection.block_inject_weight.weight") {
    return "hc_attn_inject.weight";
  }
  if (sub == "hc_attn.up.weight" || sub == "hc_attn_up.weight" ||
      sub == "attn_hyper_connection.input_mix_weight_up.weight") {
    return "hc_attn_up.weight";
  }
  if (sub == "hc_ffn.norm.weight" || sub == "hc_ffn_norm.weight" ||
      sub == "mlp_hyper_connection.hc_norm.weight") {
    return "hc_ffn_norm.weight";
  }
  if (sub == "hc_ffn.down_inject.weight" || sub == "hc_ffn_down_inject.weight") return "hc_ffn_down_inject.weight";
  if (sub == "hc_ffn.down.weight" || sub == "hc_ffn_down.weight" ||
      sub == "mlp_hyper_connection.input_mix_weight_down.weight") {
    return "hc_ffn_down.weight";
  }
  if (sub == "hc_ffn.inject.weight" || sub == "hc_ffn_inject.weight" ||
      sub == "mlp_hyper_connection.block_inject_weight.weight") {
    return "hc_ffn_inject.weight";
  }
  if (sub == "hc_ffn.up.weight" || sub == "hc_ffn_up.weight" ||
      sub == "mlp_hyper_connection.input_mix_weight_up.weight") {
    return "hc_ffn_up.weight";
  }
  if (sub == "self_attn.q_proj.weight") return "attn_q.weight";
  if (sub == "self_attn.k_proj.weight") return "attn_k.weight";
  if (sub == "self_attn.v_proj.weight") return "attn_v.weight";
  if (sub == "self_attn.o_proj.weight") return "attn_output.weight";
  if (sub == "self_attn.q_norm.weight") return "attn_q_norm.weight";
  if (sub == "self_attn.k_norm.weight") return "attn_k_norm.weight";
  if (sub == "self_attn.indexer.q_proj.weight") return "indexer.q_proj.weight";
  if (sub == "self_attn.indexer.k_proj.weight") return "indexer.k_proj.weight";
  if (sub == "self_attn.indexer.q_norm.weight" ||
      sub == "self_attn.indexer.q_layernorm.weight") {
    return "indexer.q_norm.weight";
  }
  if (sub == "self_attn.indexer.k_norm.weight" ||
      sub == "self_attn.indexer.k_layernorm.weight") {
    return "indexer.k_norm.weight";
  }
  if (sub == "self_attn.indexer.index_qk_proj.weight" || sub == "self_attn.indexer.index_qk_proj") {
    return "";  // Split into q_proj/k_proj by the caller.
  }
  if (sub == "fc_embedding.weight" || sub == "fc_hidden.weight" ||
      sub == "fc_embedding" || sub == "fc_hidden") {
    return "";  // Combined column-wise into nextn.eh_proj by the caller.
  }
  if (sub == "linear_attn.A_log") return "ssm_a";
  if (sub == "linear_attn.dt_bias") return "ssm_dt.bias";
  if (sub == "linear_attn.conv1d.weight") return "ssm_conv1d.weight";
  if (sub == "linear_attn.norm.weight") return "ssm_norm.weight";
  if (sub == "linear_attn.out_proj.weight") return "ssm_out.weight";
  if (sub == "linear_attn.in_proj_qkvz.weight") return "attn_qkv_gate.weight";
  if (sub == "linear_attn.in_proj_ba.weight") return "ssm_beta_alpha.weight";
  if (sub == "linear_attn.in_proj_qkv.weight") return "attn_qkv.weight";
  if (sub == "linear_attn.in_proj_z.weight") return "attn_gate.weight";
  if (sub == "linear_attn.in_proj_a.weight") return "ssm_alpha.weight";
  if (sub == "linear_attn.in_proj_b.weight") return "ssm_beta.weight";
  if (sub == "ple.key.weight" || sub == "ple.ple_key.weight" ||
      sub == "ple.key_proj.weight") {
    return "ple_key.weight";
  }
  if (sub == "ple.value.weight" || sub == "ple.ple_value.weight" ||
      sub == "ple.value_proj.weight") {
    return "ple_value.weight";
  }
  if (sub == "ple.conv1d.weight" || sub == "ple.ple_conv1d.weight") return "ple_conv1d.weight";
  if (sub == "ple.norm_key.weight") return "ple_norm_key.weight";
  if (sub == "ple.norm_query.weight") return "ple_norm_query.weight";
  if (sub == "ple.norm_conv.weight") return "ple_norm_conv.weight";
  if (sub == "mlp.gate.weight") return "ffn_gate_inp.weight";
  if (sub == "mlp.shared_expert_gate.weight") return "ffn_gate_inp_shexp.weight";
  if (sub == "mlp.shared_expert.gate_proj.weight") return "ffn_gate_shexp.weight";
  if (sub == "mlp.shared_expert.up_proj.weight") return "ffn_up_shexp.weight";
  if (sub == "mlp.shared_expert.down_proj.weight") return "ffn_down_shexp.weight";
  if (sub == "mlp.experts.down_proj" || sub == "mlp.experts.down_proj.weight") return "ffn_down_exps.weight";
  if (sub == "mlp.experts.gate_proj" || sub == "mlp.experts.gate_proj.weight") return "ffn_gate_exps.weight";
  if (sub == "mlp.experts.up_proj" || sub == "mlp.experts.up_proj.weight") return "ffn_up_exps.weight";
  if (is_mtp) {
    if (sub == "eh_proj.weight" || sub == "fc.weight") return "nextn.eh_proj.weight";
    if (sub == "enorm.weight" || sub == "pre_fc_norm_embedding.weight") return "nextn.enorm.weight";
    if (sub == "hnorm.weight" || sub == "pre_fc_norm_hidden.weight") return "nextn.hnorm.weight";
    if (sub == "hyper_connection_mixer.hc_norm.weight" || sub == "hc_head.norm.weight" ||
        sub == "norm.weight" || sub == "shared_head.norm.weight") {
      return "nextn.hc_head_norm.weight";
    }
    if (sub == "hyper_connection_mixer.input_mix_weight_down.weight" ||
        sub == "hc_head.down.weight") {
      return "nextn.hc_head_down.weight";
    }
    if (sub == "hyper_connection_mixer.input_mix_weight_up.weight" ||
        sub == "hc_head.up.weight") {
      return "nextn.hc_head_up.weight";
    }
  }
  return sub;
}

/// Parses per-expert 2D HF safetensors names like:
///   `model.layers.0.mlp.experts.7.gate_proj.weight`
///   `mtp.layers.0.mlp.experts.3.down_proj.weight`
bool parse_per_expert_st_name(const std::string& hf_name,
                              uint32_t num_hidden_layers,
                              uint32_t& layer_idx,
                              uint32_t& expert_idx,
                              std::string& canonical_exps_sub) {
  if (is_st_scale_tensor_name(hf_name)) {
    return false;
  }
  std::string s = hf_name;
  if (starts_with(s, "model.language_model.")) {
    s = s.substr(std::strlen("model.language_model."));
  } else if (starts_with(s, "model.")) {
    s = s.substr(std::strlen("model."));
  }

  std::string rest;
  if (starts_with(s, "layers.")) {
    const size_t dot = s.find('.', 7);
    if (dot == std::string::npos || dot == 7) return false;
    const std::string lid_str = s.substr(7, dot - 7);
    char* endp = nullptr;
    const unsigned long lid = std::strtoul(lid_str.c_str(), &endp, 10);
    if (!endp || *endp != '\0') return false;
    layer_idx = static_cast<uint32_t>(lid);
    rest = s.substr(dot + 1);
  } else if (starts_with(s, "mtp.")) {
    layer_idx = num_hidden_layers;
    rest = s.substr(4);
    if (starts_with(rest, "layers.0.")) rest = rest.substr(9);
  } else {
    return false;
  }

  const std::string exp_pfx = "mlp.experts.";
  if (!starts_with(rest, exp_pfx)) return false;
  const std::string after_exp = rest.substr(exp_pfx.size());
  const size_t dot = after_exp.find('.');
  if (dot == std::string::npos || dot == 0) return false;
  for (size_t i = 0; i < dot; ++i) {
    if (!std::isdigit(static_cast<unsigned char>(after_exp[i]))) return false;
  }
  expert_idx = static_cast<uint32_t>(std::strtoul(after_exp.substr(0, dot).c_str(), nullptr, 10));
  const std::string proj = after_exp.substr(dot + 1);
  if (proj == "gate_proj.weight" || proj == "gate_proj") {
    canonical_exps_sub = "ffn_gate_exps.weight";
    return true;
  }
  if (proj == "up_proj.weight" || proj == "up_proj") {
    canonical_exps_sub = "ffn_up_exps.weight";
    return true;
  }
  if (proj == "down_proj.weight" || proj == "down_proj") {
    canonical_exps_sub = "ffn_down_exps.weight";
    return true;
  }
  return false;
}

/// Parses a packed AutoRound/GPTQ expert projection base name (suffix already stripped), e.g.
///   `model.language_model.layers.0.mlp.experts.7.gate_proj`
///   `model.layers.0.mlp.experts.3.down_proj`
///   `mtp.layers.0.mlp.experts.0.up_proj`
bool parse_autoround_expert_base(const std::string& base,
                                 uint32_t num_hidden_layers,
                                 uint32_t& layer_idx,
                                 uint32_t& expert_idx,
                                 std::string& canonical_exps_sub) {
  std::string s = base;
  if (starts_with(s, "model.language_model.")) {
    s = s.substr(std::strlen("model.language_model."));
  } else if (starts_with(s, "model.")) {
    s = s.substr(std::strlen("model."));
  }
  std::string rest;
  if (starts_with(s, "layers.")) {
    const size_t dot = s.find('.', 7);
    if (dot == std::string::npos || dot == 7) return false;
    const std::string lid_str = s.substr(7, dot - 7);
    char* endp = nullptr;
    const unsigned long lid = std::strtoul(lid_str.c_str(), &endp, 10);
    if (!endp || *endp != '\0') return false;
    layer_idx = static_cast<uint32_t>(lid);
    rest = s.substr(dot + 1);
  } else if (starts_with(s, "mtp.")) {
    layer_idx = num_hidden_layers;
    rest = s.substr(4);
    if (starts_with(rest, "layers.0.")) rest = rest.substr(9);
  } else {
    return false;
  }
  const std::string exp_pfx = "mlp.experts.";
  if (!starts_with(rest, exp_pfx)) return false;
  const std::string after = rest.substr(exp_pfx.size());
  const size_t dot = after.find('.');
  if (dot == std::string::npos || dot == 0) return false;
  for (size_t i = 0; i < dot; ++i) {
    if (!std::isdigit(static_cast<unsigned char>(after[i]))) return false;
  }
  expert_idx = static_cast<uint32_t>(std::strtoul(after.substr(0, dot).c_str(), nullptr, 10));
  const std::string proj = after.substr(dot + 1);
  if (proj == "gate_proj") {
    canonical_exps_sub = "ffn_gate_exps.weight";
    return true;
  }
  if (proj == "up_proj") {
    canonical_exps_sub = "ffn_up_exps.weight";
    return true;
  }
  if (proj == "down_proj") {
    canonical_exps_sub = "ffn_down_exps.weight";
    return true;
  }
  return false;
}

/// Detects HF fused indexer q+k projection (`self_attn.indexer.index_qk_proj[.weight]`) and
/// returns canonical separate q_proj/k_proj names for the layer/MTP prefix.
bool parse_fused_index_qk_name(const std::string& hf_name,
                               uint32_t num_hidden_layers,
                               std::string& q_canonical,
                               std::string& k_canonical) {
  std::string s = hf_name;
  if (starts_with(s, "model.language_model.")) {
    s = s.substr(std::strlen("model.language_model."));
  } else if (starts_with(s, "model.")) {
    s = s.substr(std::strlen("model."));
  }
  std::string lid;
  std::string rest;
  if (starts_with(s, "layers.")) {
    const size_t dot = s.find('.', 7);
    if (dot == std::string::npos) return false;
    lid = s.substr(7, dot - 7);
    rest = s.substr(dot + 1);
  } else if (starts_with(s, "mtp.")) {
    lid = std::to_string(num_hidden_layers);
    rest = s.substr(4);
    if (starts_with(rest, "layers.0.")) rest = rest.substr(9);
  } else {
    return false;
  }
  if (rest != "self_attn.indexer.index_qk_proj.weight" &&
      rest != "self_attn.indexer.index_qk_proj") {
    return false;
  }
  q_canonical = "blk." + lid + ".indexer.q_proj.weight";
  k_canonical = "blk." + lid + ".indexer.k_proj.weight";
  return true;
}

}  // namespace

uint64_t current_peak_rss_bytes() noexcept {
  struct rusage ru{};
  if (::getrusage(RUSAGE_SELF, &ru) != 0) {
    return 0;
  }
#if defined(__APPLE__)
  return static_cast<uint64_t>(ru.ru_maxrss);  // macOS reports bytes
#else
  return static_cast<uint64_t>(ru.ru_maxrss) * 1024ULL;  // Linux reports KiB
#endif
}

Result<PackProfile> parse_pack_profile(const std::string& name) {
  if (name == "preserve-gguf") return Result<PackProfile>::Ok(PackProfile::PRESERVE_GGUF);
  if (name == "native-w4" || name == "w4-xe") return Result<PackProfile>::Ok(PackProfile::NATIVE_W4);
  if (name == "native-w8" || name == "w8-xe") return Result<PackProfile>::Ok(PackProfile::NATIVE_W8);
  if (name == "mixed-w8-w4") return Result<PackProfile>::Ok(PackProfile::MIXED_W8_W4);
  if (name == "mixed-w8-q6") return Result<PackProfile>::Ok(PackProfile::MIXED_W8_Q6);
  if (name == "native-iq4-xs" || name == "iq4-xs" || name == "iq4-nl-xe") {
    return Result<PackProfile>::Ok(PackProfile::NATIVE_IQ4_XS);
  }
  if (name == "mixed-w8-iq4-xs") return Result<PackProfile>::Ok(PackProfile::MIXED_W8_IQ4_XS);
  if (name == "v18-w4-xe") return Result<PackProfile>::Ok(PackProfile::V18_W4_XE);
  if (name == "v18-iq4-xs") return Result<PackProfile>::Ok(PackProfile::V18_IQ4_XS);
  if (name == "v18-hybrid-w4") return Result<PackProfile>::Ok(PackProfile::V18_HYBRID_W4);
  if (name == "v18-mixed-w8-w4-asym") {
    return Result<PackProfile>::Ok(PackProfile::V18_MIXED_W8_W4_ASYM);
  }
  return Result<PackProfile>::Err(ErrorCode::INVALID_ARGUMENT, "unknown pack profile: " + name);
}

const char* pack_profile_name(PackProfile p) noexcept {
  switch (p) {
    case PackProfile::PRESERVE_GGUF:
      return "preserve-gguf";
    case PackProfile::NATIVE_W4:
      return "native-w4";
    case PackProfile::NATIVE_W8:
      return "native-w8";
    case PackProfile::MIXED_W8_W4:
      return "mixed-w8-w4";
    case PackProfile::MIXED_W8_Q6:
      return "mixed-w8-q6";
    case PackProfile::NATIVE_IQ4_XS:
      return "native-iq4-xs";
    case PackProfile::MIXED_W8_IQ4_XS:
      return "mixed-w8-iq4-xs";
    case PackProfile::V18_W4_XE:
      return "v18-w4-xe";
    case PackProfile::V18_IQ4_XS:
      return "v18-iq4-xs";
    case PackProfile::V18_HYBRID_W4:
      return "v18-hybrid-w4";
    case PackProfile::V18_MIXED_W8_W4_ASYM:
      return "v18-mixed-w8-w4-asym";
    default:
      return "unknown";
  }
}

std::string canonicalize_safetensors_name(const std::string& hf_name, uint32_t num_hidden_layers) {
  if (starts_with(hf_name, "model.visual.") || starts_with(hf_name, "visual.") ||
      starts_with(hf_name, "vision_tower.")) {
    return {};
  }
  if (is_st_scale_tensor_name(hf_name)) {
    return {};
  }
  if (contains(hf_name, "ple_embedding.")) {
    return {};
  }

  std::string s = hf_name;
  if (starts_with(s, "model.language_model.")) {
    s = s.substr(std::strlen("model.language_model."));
  } else if (starts_with(s, "model.")) {
    s = s.substr(std::strlen("model."));
  }

  if (s == "embed_tokens.weight") return "token_embd.weight";
  if (s == "lm_head.weight") return "output.weight";
  if (s == "norm.weight" || s == "hc_head.norm.weight" ||
      s == "hyper_connection_mixer.hc_norm.weight") {
    return "output_hc_norm.weight";
  }
  if (s == "hc_head.down.weight" ||
      s == "hyper_connection_mixer.input_mix_weight_down.weight") {
    return "output_hc_down.weight";
  }
  if (s == "hc_head.up.weight" ||
      s == "hyper_connection_mixer.input_mix_weight_up.weight") {
    return "output_hc_up.weight";
  }

  if (starts_with(s, "layers.")) {
    const size_t dot = s.find('.', 7);
    if (dot != std::string::npos) {
      const std::string lid = s.substr(7, dot - 7);
      const std::string sub = s.substr(dot + 1);
      const std::string mapped = map_subname_safetensors(sub, false);
      if (mapped.empty()) return {};
      return "blk." + lid + "." + mapped;
    }
  }
  if (starts_with(s, "mtp.")) {
    std::string sub = s.substr(4);
    if (starts_with(sub, "layers.0.")) {
      sub = sub.substr(9);
    }
    const std::string mapped = map_subname_safetensors(sub, true);
    if (mapped.empty()) return {};
    return "blk." + std::to_string(num_hidden_layers) + "." + mapped;
  }
  return s;
}

bool needs_one_plus_w_fold(const std::string& canonical_name) noexcept {
  return contains(canonical_name, "hc_attn_norm") ||
         contains(canonical_name, "hc_ffn_norm") ||
         contains(canonical_name, "output_hc_norm") ||
         contains(canonical_name, "hc_head_norm") ||
         ends_with(canonical_name, "attn_q_norm.weight") ||
         ends_with(canonical_name, "attn_k_norm.weight") ||
         ends_with(canonical_name, "nextn.enorm.weight") ||
         ends_with(canonical_name, "nextn.hnorm.weight") ||
         ends_with(canonical_name, "indexer.q_norm.weight") ||
         ends_with(canonical_name, "indexer.k_norm.weight") ||
         contains(canonical_name, "ple_norm_");
}

Result<void> inspect_checkpoint(const std::string& input_path, std::ostream& out) {
  if (is_safetensors_checkpoint(input_path)) {
    SafetensorsReader sr;
    auto r = sr.open(input_path);
    if (!r.ok()) return r;

    uint64_t total_bytes = 0;
    std::map<std::string, uint64_t> dtype_counts;
    std::map<std::string, uint64_t> dtype_bytes;
    for (const auto& t : sr.tensors()) {
      total_bytes += t.byte_size;
      const std::string dn = safetensors_dtype_name(t.dtype);
      dtype_counts[dn]++;
      dtype_bytes[dn] += t.byte_size;
    }

    out << "Format: Safetensors (" << sr.shard_paths().size() << " shard(s))\n";
    out << "Tensors: " << sr.tensors().size() << ", Total bytes: " << total_bytes << "\n";
    for (const auto& kv : dtype_counts) {
      out << "  dtype " << kv.first << ": " << kv.second << " tensor(s), "
          << dtype_bytes[kv.first] << " bytes\n";
    }
    const auto& ple = sr.ple_metadata();
    out << "PLE metadata: present=" << (ple.present ? "true" : "false")
        << ", layer_id=" << ple.layer_id << ", row_dim=" << ple.row_dim
        << ", multipliers=" << ple.layer_multipliers.size()
        << ", head_offsets=" << ple.head_offsets.size()
        << ", head_vocab_sizes=" << ple.head_vocab_sizes.size() << "\n";
    out << "Tensor inventory:\n";
    for (const auto& t : sr.tensors()) {
      out << "  " << t.name << "  dtype=" << safetensors_dtype_name(t.dtype) << "  shape=[";
      for (size_t i = 0; i < t.shape.size(); ++i) {
        if (i) out << ",";
        out << t.shape[i];
      }
      out << "]  bytes=" << t.byte_size << "\n";
    }
    return Result<void>::Ok();
  }

  GgufReader gr;
  auto r = gr.open(input_path);
  if (!r.ok()) return r;

  const auto& sum = gr.summary();
  uint64_t total_bytes = 0;
  std::map<std::string, uint64_t> dtype_counts;
  std::map<std::string, uint64_t> dtype_bytes;
  for (const auto& t : gr.tensors()) {
    total_bytes += t.byte_size;
    const std::string dn = ggml_type_name(t.type);
    dtype_counts[dn]++;
    dtype_bytes[dn] += t.byte_size;
  }

  out << "Format: GGUF v" << sum.version << " (" << gr.shard_paths().size() << " shard(s))\n";
  out << "Architecture: " << sum.architecture << ", Name: " << sum.model_name << "\n";
  out << "Blocks: " << sum.block_count << " (MTP nextn=" << sum.nextn_predict_layers
      << "), Hidden: " << sum.embedding_length << ", Vocab: " << sum.vocab_size << "\n";
  out << "Tensors: " << gr.tensors().size() << ", Total bytes: " << total_bytes << "\n";
  for (const auto& kv : dtype_counts) {
    out << "  dtype " << kv.first << ": " << kv.second << " tensor(s), "
        << dtype_bytes[kv.first] << " bytes\n";
  }

  const auto& ple = sum.ple;
  out << "PLE metadata: present=" << (ple.present ? "true" : "false")
      << ", layer_id=" << ple.layer_id << ", ngram_size=" << ple.ngram_size
      << ", heads_per_ngram=" << ple.heads_per_ngram
      << ", eos=" << ple.eos_token_id << ", image=" << ple.image_token_id
      << ", row_dim=" << ple.row_dim << "\n";
  if (!ple.layer_multipliers.empty()) {
    out << "  ple_layer_multipliers: [";
    for (size_t i = 0; i < ple.layer_multipliers.size(); ++i) {
      if (i) out << ", ";
      out << ple.layer_multipliers[i];
    }
    out << "]\n";
  }
  if (!ple.head_offsets.empty()) {
    out << "  ple_head_offsets (" << ple.head_offsets.size() << "): [";
    for (size_t i = 0; i < ple.head_offsets.size(); ++i) {
      if (i) out << ", ";
      out << ple.head_offsets[i];
    }
    out << "]\n";
  }
  if (!ple.head_vocab_sizes.empty()) {
    out << "  ple_head_vocab_sizes (" << ple.head_vocab_sizes.size() << "): [";
    for (size_t i = 0; i < ple.head_vocab_sizes.size(); ++i) {
      if (i) out << ", ";
      out << ple.head_vocab_sizes[i];
    }
    out << "]\n";
  }

  out << "Tensor inventory:\n";
  for (const auto& t : gr.tensors()) {
    out << "  " << t.name << "  dtype=" << ggml_type_name(t.type) << "  shape=[";
    for (uint8_t d = 0; d < t.ndim; ++d) {
      if (d) out << ",";
      out << t.row_major_shape[d];
    }
    out << "]  bytes=" << t.byte_size << "  shard=" << t.shard_idx << "\n";
  }
  return Result<void>::Ok();
}

namespace {

Result<PackReport> pack_from_gguf(const PackOptions& opts, std::ostream& log_out) {
  GgufReader gr;
  auto r = gr.open(opts.input_path);
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

  namespace fs = std::filesystem;
  {
    std::error_code dir_ec;
    fs::create_directories(opts.output_dir, dir_ec);
    if (dir_ec) {
      return Result<PackReport>::Err(ErrorCode::IO_ERROR,
                                     "failed to create output directory: " + dir_ec.message());
    }
  }

  const std::string stem = opts.output_stem.empty()
                               ? ("qwen4-35b-a3b-" + std::string(pack_profile_name(opts.profile)))
                               : opts.output_stem;
  const fs::path arcjet_path = fs::path(opts.output_dir) / (stem + ".arcjet");
  const fs::path engram_path = fs::path(opts.output_dir) / (stem + ".arcjet-engram");

  auto imat_res = load_calib_imatrix(opts.calib_imatrix_path);
  if (!imat_res.ok()) return Result<PackReport>::Err(imat_res.error(), imat_res.message());
  const auto& imatrix_map = imat_res.value();

  const bool use_fp16_router = effective_fp16_router(opts);
  const bool use_hc_w4 = opts.hc_w4_mse || opts.hc_w4_sym;
  ArcjetModelConfig cfg = gr.to_model_config();
  uint32_t flags = header_flags::kLocalityOrdered | header_flags::kMoeExpertInterleaved;
  if (cfg.mtp_num_hidden_layers > 0) flags |= header_flags::kHasMtp;
  if (opts.profile == PackProfile::MIXED_W8_W4 ||
      opts.profile == PackProfile::MIXED_W8_Q6 ||
      opts.profile == PackProfile::MIXED_W8_IQ4_XS ||
      opts.profile == PackProfile::NATIVE_IQ4_XS ||
      is_v18_profile(opts.profile) ||
      opts.profile == PackProfile::PRESERVE_GGUF ||
      use_fp16_router || use_hc_w4) {
    flags |= header_flags::kMixedPrec;
  }
  if (gr.summary().has_tokenizer) flags |= header_flags::kHasEmbeddedTokenizer;
  if (opts.hadamard_w4) flags |= header_flags::kHadamardW4;

  const auto kv_json = gr.build_metadata_kv_json();
  const auto src_fp = gr.source_fingerprint();

  ArcjetWriter writer(opts.max_arena_bytes);
  r = writer.open(arcjet_path.string(), cfg, flags, src_fp, kv_json);
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

  struct GgufPlanMap {
    const GgufTensorInfo* src = nullptr;
    std::string canonical_name;
    TargetEncoding enc;
    uint32_t tid = 0;
    uint64_t row_start = 0;
    uint64_t row_count = 0;
  };
  std::vector<GgufPlanMap> backbone_plans;
  const GgufTensorInfo* engram_tensor = nullptr;

  for (const auto& t : gr.tensors()) {
    if (t.name == "per_layer_token_embd.weight") {
      engram_tensor = &t;
      continue;
    }
    if (t.name.size() >= sizeof(ArcjetTensorDesc::name)) {
      return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "GGUF tensor name exceeds 63 chars: " + t.name);
    }

    // Under --hc-w4-mse, split fused hc_{attn,ffn}_down_inject.weight [LR+HC, HC*D] into
    // separate hc_*_down.weight (W4_XE g32 MSE) and hc_*_inject.weight (FP16_XE).
    if (use_hc_w4 && t.ndim == 2 && is_hc_down_inject_weight(t.name)) {
      auto split_res = plan_split_hc_down_inject(
          writer, cfg, t.name, t.row_major_shape[0], t.row_major_shape[1],
          [&](const std::string& cname) {
            return choose_gguf_target(cname, t.type, 2, opts, use_fp16_router, use_hc_w4,
                                      cfg.num_hidden_layers);
          });
      if (!split_res.ok()) {
        return Result<PackReport>::Err(split_res.error(), split_res.message());
      }
      if (!split_res.value().empty()) {
        for (auto& se : split_res.value()) {
          backbone_plans.push_back(
              {&t, std::move(se.canonical_name), se.enc, se.tid, se.row_start, se.row_count});
        }
        continue;
      }
    }

    const TargetEncoding enc = choose_gguf_target(t.name, t.type, t.ndim, opts, use_fp16_router,
                                                  use_hc_w4, cfg.num_hidden_layers);

    auto pbytes_res = compute_packed_tensor_bytes(enc, t.row_major_shape, t.ndim, t.name);
    if (!pbytes_res.ok()) {
      return Result<PackReport>::Err(pbytes_res.error(), pbytes_res.message());
    }
    const uint64_t packed_bytes = pbytes_res.value();

    uint8_t gk = 1;
    uint16_t lid = 0;
    uint16_t eord = 0;
    uint32_t igrp = 0;
    classify_tensor_group(t.name, cfg.num_hidden_layers, gk, lid, eord, igrp);

    PlannedTensorInput plan{};
    plan.name = t.name;
    plan.dtype = enc.dtype;
    plan.layout = enc.layout;
    plan.ndim = t.ndim;
    plan.quant_group_size = enc.group_size;
    plan.shape = t.row_major_shape;
    plan.byte_size = packed_bytes;
    plan.layer_idx = lid;
    plan.group_kind = gk;
    plan.exec_order = eord;
    plan.interleave_group = (t.ndim == 3) ? igrp : 0u;
    plan.tensor_flags = encode_tensor_flags(enc);

    auto tid_res = writer.add_tensor_plan(plan);
    if (!tid_res.ok()) return Result<PackReport>::Err(tid_res.error(), tid_res.message());
    backbone_plans.push_back({&t, t.name, enc, tid_res.value(), 0, 0});
  }

  r = writer.begin_arenas();
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

  // Stream tensor-by-tensor (and expert-by-expert for 3D MoE tensors) to keep RSS << 4 GiB.
  for (const auto& item : backbone_plans) {
    const auto& src = *item.src;
    if (item.row_count > 0) {
      const uint64_t cols = src.row_major_shape[1];
      const uint64_t bs = ggml_block_size(src.type);
      const uint64_t ts = ggml_type_size(src.type);
      if (bs == 0 || ts == 0 || (cols % bs) != 0) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "unsupported GGML type for row-split: " + src.name);
      }
      const uint64_t row_bytes = (cols / bs) * ts;
      uint64_t slice_bytes = 0, byte_off = 0, slice_elems = 0;
      if (!checked_mul(item.row_count, row_bytes, slice_bytes) ||
          !checked_mul(item.row_start, row_bytes, byte_off) ||
          !checked_mul(item.row_count, cols, slice_elems)) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "GGUF row-split size overflow: " + item.canonical_name);
      }
      std::vector<uint8_t> raw(static_cast<size_t>(slice_bytes));
      r = gr.read_tensor_bytes(src, byte_off, raw.data(), raw.size());
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      std::vector<float> f32(static_cast<size_t>(slice_elems));
      for (uint64_t rr = 0; rr < item.row_count; ++rr) {
        dequant_ggml_row_f32(src.type, raw.data() + rr * row_bytes, cols, f32.data() + rr * cols);
      }
      std::vector<uint8_t> packed;
      const QuantizeOptions qopts = make_quant_opts(opts, item.canonical_name, item.enc, imatrix_map);
      r = quantize_f32_to_xe(item.enc.dtype, item.enc.group_size, item.row_count, cols, f32.data(),
                             packed, qopts);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      r = writer.write_tensor(item.tid, packed.data(), packed.size());
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    } else if (item.enc.dtype == ArcjetDType::FP32) {
      uint64_t elems = 1;
      for (uint8_t d = 0; d < src.ndim; ++d) elems *= src.row_major_shape[d];
      std::vector<uint8_t> raw(static_cast<size_t>(src.byte_size));
      r = gr.read_tensor_bytes(src, 0, raw.data(), raw.size());
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      std::vector<float> f32(static_cast<size_t>(elems));
      dequant_ggml_row_f32(src.type, raw.data(), elems, f32.data());
      r = writer.write_tensor(item.tid, f32.data(), f32.size() * 4);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    } else if (src.ndim == 2) {
      std::vector<uint8_t> raw(static_cast<size_t>(src.byte_size));
      r = gr.read_tensor_bytes(src, 0, raw.data(), raw.size());
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      std::vector<uint8_t> packed;
      const QuantizeOptions qopts = make_quant_opts(opts, item.canonical_name, item.enc, imatrix_map);
      r = repack_ggml_to_xe(src.type, item.enc.dtype, src.row_major_shape[0],
                            src.row_major_shape[1], raw.data(), packed, item.enc.group_size, qopts);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      r = writer.write_tensor(item.tid, packed.data(), packed.size());
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    } else if (src.ndim == 3) {
      const uint64_t num_experts = src.row_major_shape[0];
      const uint64_t rows = src.row_major_shape[1];
      const uint64_t cols = src.row_major_shape[2];
      const uint64_t exp_raw_bytes = src.byte_size / num_experts;
      std::vector<uint8_t> raw_exp(static_cast<size_t>(exp_raw_bytes));
      std::vector<uint8_t> packed_exp;
      const QuantizeOptions qopts = make_quant_opts(opts, item.canonical_name, item.enc, imatrix_map);
      for (uint64_t e = 0; e < num_experts; ++e) {
        r = gr.read_tensor_bytes(src, e * exp_raw_bytes, raw_exp.data(), raw_exp.size());
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        r = repack_ggml_to_xe(src.type, item.enc.dtype, rows, cols, raw_exp.data(),
                              packed_exp, item.enc.group_size, qopts);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        r = writer.write_tensor_chunk(item.tid, packed_exp.data(), packed_exp.size());
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      }
      r = writer.finish_tensor(item.tid);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    }
  }

  r = writer.finalize();
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

  PackReport rep;
  rep.arcjet_path = arcjet_path.string();
  rep.arena_count = static_cast<uint32_t>(writer.arenas().size());
  rep.tensor_count = static_cast<uint32_t>(writer.tensors().size());
  {
    auto sz = checked_file_size(arcjet_path);
    if (!sz.ok()) return Result<PackReport>::Err(sz.error(), sz.message());
    rep.arcjet_bytes = sz.value();
  }

  log_out << "[arcjet-pack] Wrote " << rep.arcjet_path << " (" << rep.arena_count
          << " arena(s), " << rep.tensor_count << " tensor(s), " << rep.arcjet_bytes
          << " bytes)\n";

  if (opts.verify_after_pack) {
    ArcjetReader rd;
    r = rd.open(rep.arcjet_path);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    r = rd.verify_payloads(true);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    log_out << "[arcjet-pack] Verified .arcjet CRC32C & SHA-256 PASS\n";
  }

  if (opts.pack_engram && engram_tensor != nullptr) {
    const uint64_t num_rows = engram_tensor->row_major_shape[0];
    const uint64_t row_dim = engram_tensor->row_major_shape[1];
    if (row_dim != Qwen4Config::ple_row_dim) {
      return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                     "unexpected Engram row_dim != 128");
    }

    ArcjetDType target_edtype = opts.engram_dtype;
    if (!opts.engram_dtype_explicit) {
      if (engram_tensor->type == GgmlType::IQ4_NL) target_edtype = ArcjetDType::IQ4_NL;
      else if (engram_tensor->type == GgmlType::Q5_1) target_edtype = ArcjetDType::Q5_1;
      else if (engram_tensor->type == GgmlType::Q8_0) target_edtype = ArcjetDType::Q8_0;
      else target_edtype = ArcjetDType::W4_ROW128;
    }

    ArcjetEngramHeader ehdr{};
    ehdr.row_dtype = static_cast<uint32_t>(target_edtype);
    ehdr.num_rows = num_rows;
    ehdr.row_dim = Qwen4Config::ple_row_dim;
    ehdr.row_byte_stride = engram_row_byte_stride(target_edtype);
    fill_engram_header_ple(ehdr, gr.summary().ple);

    EngramWriter ew;
    r = ew.open(engram_path.string(), ehdr);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

    const uint64_t src_row_bytes = engram_tensor->byte_size / num_rows;
    const bool direct_copy =
        (engram_tensor->type == GgmlType::IQ4_NL && target_edtype == ArcjetDType::IQ4_NL) ||
        (engram_tensor->type == GgmlType::Q5_1 && target_edtype == ArcjetDType::Q5_1) ||
        (engram_tensor->type == GgmlType::Q8_0 && target_edtype == ArcjetDType::Q8_0);

    constexpr uint64_t kChunkRows = 65536;
    std::vector<uint8_t> raw_chunk;
    std::vector<float> f32_chunk;
    std::vector<uint8_t> out_chunk;

    for (uint64_t row = 0; row < num_rows; row += kChunkRows) {
      const uint64_t take = std::min<uint64_t>(kChunkRows, num_rows - row);
      raw_chunk.resize(static_cast<size_t>(take * src_row_bytes));
      r = gr.read_tensor_bytes(*engram_tensor, row * src_row_bytes, raw_chunk.data(), raw_chunk.size());
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

      if (direct_copy) {
        r = ew.write_rows(raw_chunk.data(), take);
      } else {
        f32_chunk.resize(static_cast<size_t>(take * 128ULL));
        dequant_ggml_row_f32(engram_tensor->type, raw_chunk.data(), take * 128ULL, f32_chunk.data());
        r = quantize_engram_rows_f32(target_edtype, take, f32_chunk.data(), out_chunk);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        r = ew.write_rows(out_chunk.data(), take);
      }
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    }

    r = ew.finalize();
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

    rep.engram_path = engram_path.string();
    {
      auto sz = checked_file_size(engram_path);
      if (!sz.ok()) return Result<PackReport>::Err(sz.error(), sz.message());
      rep.engram_bytes = sz.value();
    }
    log_out << "[arcjet-pack] Wrote " << rep.engram_path << " (" << num_rows << " rows, "
            << dtype_str(target_edtype) << ", " << rep.engram_bytes << " bytes)\n";

    if (opts.verify_after_pack) {
      EngramReader er;
      r = er.open(rep.engram_path);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      r = er.verify_data_sha256();
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      log_out << "[arcjet-pack] Verified .arcjet-engram SHA-256 PASS\n";
    }
  }

  rep.peak_rss_bytes = current_peak_rss_bytes();
  return Result<PackReport>::Ok(std::move(rep));
}

bool permute_v_head_rows_segment(std::vector<float>& data,
                                 uint64_t total_rows,
                                 uint64_t seg_start,
                                 uint64_t cols,
                                 uint64_t num_k_heads,
                                 uint64_t num_v_heads,
                                 uint64_t head_dim) {
  if (num_k_heads == 0 || num_v_heads == 0 || head_dim == 0 ||
      (num_v_heads % num_k_heads) != 0 || cols == 0) {
    return false;
  }
  uint64_t seg_rows = 0, total_elems = 0;
  if (!checked_mul(num_v_heads, head_dim, seg_rows) ||
      !checked_mul(total_rows, cols, total_elems)) {
    return false;
  }
  if (seg_start > total_rows || seg_rows > total_rows - seg_start ||
      data.size() != static_cast<size_t>(total_elems)) {
    return false;
  }
  const uint64_t reps = num_v_heads / num_k_heads;
  std::vector<float> tmp = data;
  for (uint64_t kh = 0; kh < num_k_heads; ++kh) {
    for (uint64_t rep = 0; rep < reps; ++rep) {
      const uint64_t old_head = kh * reps + rep;
      const uint64_t new_head = rep * num_k_heads + kh;
      for (uint64_t d = 0; d < head_dim; ++d) {
        const uint64_t src_row = seg_start + old_head * head_dim + d;
        const uint64_t dst_row = seg_start + new_head * head_dim + d;
        std::memcpy(data.data() + dst_row * cols, tmp.data() + src_row * cols,
                    static_cast<size_t>(cols) * sizeof(float));
      }
    }
  }
  return true;
}

bool permute_v_head_cols(std::vector<float>& data,
                         uint64_t rows,
                         uint64_t cols,
                         uint64_t num_k_heads,
                         uint64_t num_v_heads,
                         uint64_t head_dim) {
  uint64_t expected_cols = 0, total_elems = 0;
  if (num_k_heads == 0 || num_v_heads == 0 || head_dim == 0 ||
      (num_v_heads % num_k_heads) != 0 ||
      !checked_mul(num_v_heads, head_dim, expected_cols) || expected_cols != cols ||
      !checked_mul(rows, cols, total_elems) ||
      data.size() != static_cast<size_t>(total_elems)) {
    return false;
  }
  const uint64_t reps = num_v_heads / num_k_heads;
  std::vector<float> tmp = data;
  for (uint64_t r = 0; r < rows; ++r) {
    for (uint64_t kh = 0; kh < num_k_heads; ++kh) {
      for (uint64_t rep = 0; rep < reps; ++rep) {
        const uint64_t old_head = kh * reps + rep;
        const uint64_t new_head = rep * num_k_heads + kh;
        for (uint64_t d = 0; d < head_dim; ++d) {
          const uint64_t src_c = old_head * head_dim + d;
          const uint64_t dst_c = new_head * head_dim + d;
          data[r * cols + dst_c] = tmp[r * cols + src_c];
        }
      }
    }
  }
  return true;
}

/// Applies Qwen4 HF -> runtime Gated DeltaNet v-head permutation ([num_k, reps, ...] ->
/// [reps, num_k, ...]) so runtime hk = hv % num_k_heads matches GGUF/ARCJet order.
void apply_hf_deltanet_vhead_permutation(const std::string& cname,
                                         const ArcjetModelConfig& cfg,
                                         std::vector<float>& f32,
                                         uint64_t rows,
                                         uint64_t cols) {
  const uint64_t nk = cfg.deltanet_num_k_heads;
  const uint64_t nv = cfg.deltanet_num_v_heads;
  const uint64_t hd = cfg.deltanet_head_v_dim;
  uint64_t kdim_heads = 0, vdim = 0, kch = 0;
  if (nk == 0 || nv == 0 || hd == 0 || nk > nv || (nv % nk) != 0) return;
  if (!checked_mul(nk, cfg.deltanet_head_k_dim, kdim_heads) ||
      !checked_mul(nv, hd, vdim) || !checked_mul(2ULL, kdim_heads, kch)) {
    return;
  }
  auto ends = [&](const char* suf) { return ends_with(cname, suf); };
  if (ends("attn_qkv.weight")) {
    if (rows == kch + vdim) {
      (void)permute_v_head_rows_segment(f32, rows, kch, cols, nk, nv, hd);
    }
  } else if (ends("attn_gate.weight")) {
    if (rows == vdim) {
      (void)permute_v_head_rows_segment(f32, rows, 0, cols, nk, nv, hd);
    }
  } else if (ends("attn_qkv_gate.weight")) {
    if (rows == kch + 2ULL * vdim) {
      (void)permute_v_head_rows_segment(f32, rows, kch, cols, nk, nv, hd);
      (void)permute_v_head_rows_segment(f32, rows, kch + vdim, cols, nk, nv, hd);
    }
  } else if (ends("ssm_conv1d.weight")) {
    if (rows == kch + vdim) {
      (void)permute_v_head_rows_segment(f32, rows, kch, cols, nk, nv, hd);
    }
  } else if (ends("ssm_out.weight")) {
    if (cols == vdim) {
      (void)permute_v_head_cols(f32, rows, cols, nk, nv, hd);
    }
  } else if (ends("ssm_alpha.weight") || ends("ssm_beta.weight")) {
    if (rows == nv) {
      (void)permute_v_head_rows_segment(f32, rows, 0, cols, nk, nv, 1);
    }
  } else if (ends("ssm_beta_alpha.weight")) {
    if (rows == 2ULL * nv) {
      (void)permute_v_head_rows_segment(f32, rows, 0, cols, nk, nv, 1);
      (void)permute_v_head_rows_segment(f32, rows, nv, cols, nk, nv, 1);
    }
  } else if (ends("ssm_a") || ends("ssm_dt.bias")) {
    if (rows == nv && cols == 1) {
      (void)permute_v_head_rows_segment(f32, rows, 0, 1, nk, nv, 1);
    }
  }
}

/// One expert's FP32 rows inside a caller-owned buffer.
struct ExpertRows {
  std::vector<float> storage;
  size_t offset = 0;
};

/// Quantizes one routed expert `e` from its FP32 rows into packed bytes. Plain packs wrap
/// `quantize_f32_to_xe`; `--ldlq` packs add per-expert Block-LDLQ (and Qronos for `down`).
/// Must be safe to call concurrently for different experts.
using ExpertQuantFn =
    std::function<Result<void>(uint64_t e, const float* src, std::vector<uint8_t>& packed)>;

ExpertQuantFn plain_expert_quant(const TargetEncoding& enc, uint64_t rows, uint64_t cols,
                                 const QuantizeOptions& qopts) {
  QuantizeOptions q1 = qopts;
  q1.threads = 1;  // Never spawn nested inner threads inside per-expert worker pools!
  return [enc, rows, cols, q1](uint64_t, const float* src, std::vector<uint8_t>& packed) {
    return quantize_f32_to_xe(enc.dtype, enc.group_size, rows, cols, src, packed, q1);
  };
}

/// Quantizes and writes experts `[0, experts)` of 3D tensor `tid`, up to `threads` at a time.
/// `load(e)` runs on the calling thread; bytes are written in expert order.
template <typename LoadFn>
Result<void> write_experts(ArcjetWriter& writer, uint32_t tid, uint64_t experts, uint32_t threads,
                           const LoadFn& load, const ExpertQuantFn& quant) {
  if (experts == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "expert tensor has 0 experts");
  }
  struct Slot {
    ExpertRows src;
    std::vector<uint8_t> packed;
    Result<void> status = Result<void>::Ok();
  };
  std::vector<Slot> slots(static_cast<size_t>(
      std::min<uint64_t>(std::max<uint32_t>(threads, 1), experts)));
  for (uint64_t e0 = 0; e0 < experts; e0 += slots.size()) {
    const uint64_t take = std::min<uint64_t>(slots.size(), experts - e0);
    for (uint64_t i = 0; i < take; ++i) {
      auto rows_res = load(e0 + i);
      if (!rows_res.ok()) return Result<void>::Err(rows_res.error(), rows_res.message());
      slots[i].src = std::move(rows_res.value());
    }
    parallel_chunks(threads, take, 1, [&](uint64_t begin, uint64_t end) {
      for (uint64_t i = begin; i < end; ++i) {
        Slot& s = slots[i];
        s.status = quant(e0 + i, s.src.storage.data() + s.src.offset, s.packed);
      }
    });
    for (uint64_t i = 0; i < take; ++i) {
      auto r = slots[i].status;
      if (r.ok()) r = writer.write_tensor_chunk(tid, slots[i].packed.data(), slots[i].packed.size());
      if (!r.ok()) return r;
    }
  }
  return writer.finish_tensor(tid);
}

/// Re-quantizes sampled experts (`{0, E/2, E-1}` plus any caller-supplied active routed experts)
/// of a tensor and requires `reuse` to hold identical bytes.
template <typename LoadFn>
Result<void> check_reused_experts(const ExpertReuse& reuse, const ArcjetTensorDesc& planned,
                                  uint64_t experts, const LoadFn& load,
                                  const ExpertQuantFn& quant,
                                  const std::vector<uint64_t>& extra_sample_ids = {}) {
  if (experts == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "--reuse-pack refused: expert tensor has 0 experts");
  }
  std::vector<uint64_t> sample_ids = {0ULL};
  if (experts > 1) sample_ids.push_back(experts / 2);
  if (experts > 2) sample_ids.push_back(experts - 1);
  for (uint64_t eid : extra_sample_ids) {
    if (eid < experts) sample_ids.push_back(eid);
  }
  std::sort(sample_ids.begin(), sample_ids.end());
  sample_ids.erase(std::unique(sample_ids.begin(), sample_ids.end()), sample_ids.end());

  std::vector<uint8_t> fresh;
  for (uint64_t e : sample_ids) {
    auto src = load(e);
    if (!src.ok()) return Result<void>::Err(src.error(), src.message());
    auto r = quant(e, src.value().storage.data() + src.value().offset, fresh);
    if (r.ok()) r = reuse.check_expert(planned, e, fresh);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
}

struct TempFileGuard {
  std::filesystem::path path;
  bool active = true;
  explicit TempFileGuard(std::filesystem::path p) : path(std::move(p)) {}
  ~TempFileGuard() {
    if (active && !path.empty()) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  }
  void release() noexcept { active = false; }
};

Result<PackReport> pack_from_safetensors(const PackOptions& opts, std::ostream& log_out) {
  SafetensorsReader sr;
  auto r = sr.open(opts.input_path);
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
  r = check_dtype_overrides(opts.dtype_overrides, sr, sr.model_config().num_hidden_layers,
                            opts.split_qkvz);
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

  namespace fs = std::filesystem;
  {
    std::error_code dir_ec;
    fs::create_directories(opts.output_dir, dir_ec);
    if (dir_ec) {
      return Result<PackReport>::Err(ErrorCode::IO_ERROR,
                                     "failed to create output directory: " + dir_ec.message());
    }
  }

  const std::string stem = opts.output_stem.empty()
                               ? ("qwen4-35b-a3b-" + std::string(pack_profile_name(opts.profile)))
                               : opts.output_stem;
  const fs::path arcjet_path = fs::path(opts.output_dir) / (stem + ".arcjet");
  const fs::path engram_path = fs::path(opts.output_dir) / (stem + ".arcjet-engram");

  ExpertReuse reuse;
  const bool use_reuse = !opts.reuse_pack_path.empty();
  if (use_reuse) {
    r = reuse.open(opts.reuse_pack_path, arcjet_path.string());
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
  }

  auto imat_res = load_calib_imatrix(opts.calib_imatrix_path, sr.model_config().num_hidden_layers);
  if (!imat_res.ok()) return Result<PackReport>::Err(imat_res.error(), imat_res.message());
  const auto& imatrix_map = imat_res.value();

  // `--hessian <dir> --ldlq`: Block-LDLQ / Qronos calibration, one layer resident at a time.
  std::unique_ptr<LdlqHessianStore> ldlq_store;
  uint32_t ldlq_dense_tensors = 0;
  uint32_t ldlq_expert_tensors = 0;
  if (opts.ldlq) {
    ldlq_store = std::make_unique<LdlqHessianStore>();
    r = ldlq_store->open(opts.hessian_dir, sr.model_config().num_hidden_layers);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
  }
  // Dense 2D quantization: LDLQ when a Hessian exists for the tensor and the format supports it.
  // `col_scales` / `col_perm` describe an offline input fold (see `LdlqHessianStore`).
  auto quantize_dense = [&](const std::string& cname, const TargetEncoding& enc, uint64_t rows,
                            uint64_t cols, const float* f32, const QuantizeOptions& qo_base,
                            std::vector<uint8_t>& packed, const float* col_scales = nullptr,
                            const uint32_t* col_perm = nullptr) -> Result<void> {
    QuantizeOptions qo = qo_base;
    uint16_t fgs = 0;
    if (ldlq_store && !enc.kquant_search &&
        ldlq_target_group_size(enc.dtype, enc.group_size, enc.w8_fake_quant, fgs)) {
      const bool do_had = (enc.dtype == ArcjetDType::W4_XE && qo.hadamard_w4);
      auto fr = ldlq_store->get_dense_factor(cname, static_cast<uint32_t>(cols), fgs, col_scales,
                                             col_perm, do_had);
      if (!fr.ok()) return Result<void>::Err(fr.error(), fr.message());
      if (fr.value() != nullptr) {
        qo.ldlq_factor = fr.value();
        ++ldlq_dense_tensors;
      }
    }
    return quantize_f32_to_xe(enc.dtype, enc.group_size, rows, cols, f32, packed, qo);
  };

  ArcjetModelConfig cfg = sr.model_config();
  // Map PLE (Engram) weights to their actual source layer index (e.g. HF config says
  // ple_layer_ids [2] while tensors live at layers.1 -> runtime expects ple_layer_id=1).
  int32_t actual_ple_layer = -1;
  for (const auto& t : sr.tensors()) {
    const std::string& nm = t.name;
    size_t digits_start = std::string::npos;
    const size_t lpos = nm.find(".layers.");
    if (lpos != std::string::npos) {
      digits_start = lpos + 8;
    } else if (starts_with(nm, "layers.")) {
      digits_start = 7;
    } else {
      continue;
    }
    size_t q = digits_start;
    while (q < nm.size() && std::isdigit(static_cast<unsigned char>(nm[q]))) ++q;
    if (q == digits_start || q >= nm.size() || nm[q] != '.') continue;
    if (nm.compare(q + 1, 4, "ple.") != 0) continue;
    const unsigned long lid = std::strtoul(nm.substr(digits_start, q - digits_start).c_str(),
                                           nullptr, 10);
    if (actual_ple_layer < 0) actual_ple_layer = static_cast<int32_t>(lid);
  }
  if (actual_ple_layer >= 0) {
    cfg.ple_layer_id = static_cast<uint32_t>(actual_ple_layer);
  }
  std::vector<uint8_t> meta_kv = sr.build_metadata_kv_json();
  if (actual_ple_layer >= 0) {
    std::string meta_str(meta_kv.begin(), meta_kv.end());
    const std::string key = "\"ple_layer_id\":";
    const size_t kp = meta_str.find(key);
    if (kp != std::string::npos) {
      size_t vp = kp + key.size();
      size_t ve = vp;
      if (ve < meta_str.size() && meta_str[ve] == '-') ++ve;
      while (ve < meta_str.size() && std::isdigit(static_cast<unsigned char>(meta_str[ve]))) ++ve;
      const std::string val = std::to_string(cfg.ple_layer_id);
      meta_str.replace(vp, ve - vp, val);
      meta_kv.assign(meta_str.begin(), meta_str.end());
    }
  }
  if (opts.ldlq && !meta_kv.empty() && meta_kv.back() == '}') {
    std::string meta_str(meta_kv.begin(), meta_kv.end() - 1);
    meta_str += ",\"ldlq\":true,\"qronos\":";
    meta_str += (opts.qronos ? "true}" : "false}");
    meta_kv.assign(meta_str.begin(), meta_str.end());
  }
  uint32_t flags = header_flags::kLocalityOrdered | header_flags::kMoeExpertInterleaved;
  if (cfg.mtp_num_hidden_layers > 0) flags |= header_flags::kHasMtp;
  const bool use_fp16_router = effective_fp16_router(opts);
  const bool use_hc_w4 = opts.hc_w4_mse || opts.hc_w4_sym;
  if (opts.profile == PackProfile::MIXED_W8_W4 ||
      opts.profile == PackProfile::MIXED_W8_Q6 ||
      opts.profile == PackProfile::MIXED_W8_IQ4_XS ||
      opts.profile == PackProfile::NATIVE_IQ4_XS ||
      is_v18_profile(opts.profile) ||
      use_fp16_router || use_hc_w4 || !opts.dtype_overrides.empty()) {
    flags |= header_flags::kMixedPrec;
  }
  if (opts.hadamard_w4) flags |= header_flags::kHadamardW4;

  const std::array<uint8_t, 32> source_fp = sr.source_fingerprint();
  if (use_reuse) {
    r = reuse.check_header(cfg, flags, source_fp, opts.ldlq, opts.qronos);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
  }

  // Write to a sibling temp path and atomically rename ONLY after finalize + reuse CRC + verify
  // pass. Declaring TempFileGuard BEFORE writer guarantees writer closes its fd before unlink!
  const fs::path tmp_arcjet_path =
      fs::path(arcjet_path.string() + ".tmp." + std::to_string(static_cast<long>(::getpid())));
  TempFileGuard tmp_guard(tmp_arcjet_path);
  auto writer_ptr = std::make_unique<ArcjetWriter>(opts.max_arena_bytes);
  ArcjetWriter& writer = *writer_ptr;
  r = writer.open(tmp_arcjet_path.string(), cfg, flags, source_fp, meta_kv);
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

  struct StPlanItem {
    const SafetensorsTensorInfo* src = nullptr;
    const SafetensorsTensorInfo* scale = nullptr;
    std::string canonical_name;
    TargetEncoding enc;
    uint32_t tid = 0;
    int split_half = -1;  // -1 = full tensor, 0 = gate half of gate_up_proj, 1 = up half
    uint64_t row_start = 0;  // >0 rows slice (row_count > 0) from source outer dim
    uint64_t row_count = 0;
    const SafetensorsTensorInfo* aux_src = nullptr;  // concat aux (cols or rows)
    const SafetensorsTensorInfo* aux_scale = nullptr;
    bool concat_cols = false;
    bool concat_rows = false;
  };
  struct StackedExpertItem {
    std::string canonical_name;
    TargetEncoding enc;
    uint32_t tid = 0;
    uint64_t rows = 0;
    uint64_t cols = 0;
    std::vector<const SafetensorsTensorInfo*> expert_srcs;
    std::vector<const SafetensorsTensorInfo*> expert_scales;
    std::vector<AutoroundMatrixSpec> ar_specs;
    bool ar_zp_plane = false;
  };
  std::vector<StPlanItem> items;
  std::vector<StackedExpertItem> stacked_experts;
  std::map<std::string, std::map<uint32_t, const SafetensorsTensorInfo*>> per_expert_groups;
  std::vector<const SafetensorsTensorInfo*> engram_shards;

  // AutoRound / GPTQ packed expert discovery (2D per-expert `weight_packed` / `qweight`).
  std::map<std::string, std::map<uint32_t, std::string>> autoround_bases;
  std::set<std::string> autoround_sidecars;
  for (const auto& t : sr.tensors()) {
    if (!is_autoround_packed_suffix(t.name)) continue;
    const std::string base = autoround_strip_suffix(t.name);
    uint32_t lid = 0, eid = 0;
    std::string exps_sub;
    if (!parse_autoround_expert_base(base, cfg.num_hidden_layers, lid, eid, exps_sub)) {
      return Result<PackReport>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "unsupported AutoRound packed tensor (only routed MoE experts are supported): " + t.name);
    }
    const std::string cname = "blk." + std::to_string(lid) + "." + exps_sub;
    autoround_bases[cname][eid] = base;
    for (const char* suf : {".weight_packed", ".weight_scale", ".weight_zero_point",
                            ".weight_shape", ".qweight", ".qzeros", ".scales"}) {
      if (sr.find_tensor(base + suf) != nullptr) autoround_sidecars.insert(base + suf);
    }
  }
  const bool autoround_detected = !autoround_bases.empty();
  if (autoround_detected) {
    log_out << "[arcjet-pack] AutoRound/GPTQ packed experts detected: " << autoround_bases.size()
            << " expert tensor group(s) -> direct W4_XE repack\n";
  }

  for (const auto& t : sr.tensors()) {
    if (contains(t.name, "ple_embedding.ngram_embedding.")) {
      if (!is_st_scale_tensor_name(t.name) && t.shape.size() == 2 &&
          t.shape[1] == Qwen4Config::ple_row_dim) {
        engram_shards.push_back(&t);
      }
      continue;
    }
    if (autoround_sidecars.count(t.name) != 0) continue;
    if (autoround_detected && is_autoround_sidecar_suffix(t.name) &&
        contains(t.name, "mlp.experts.")) {
      continue;
    }
    // Fused indexer q+k projection -> split into q_proj and k_proj rows.
    {
      std::string q_cname, k_cname;
      if (parse_fused_index_qk_name(t.name, cfg.num_hidden_layers, q_cname, k_cname)) {
        if (t.shape.size() != 2 || t.shape[0] < 2) {
          return Result<PackReport>::Err(
              ErrorCode::CORRUPT_FORMAT, "unexpected index_qk_proj shape: " + t.name);
        }
        const uint64_t total_qk = t.shape[0];
        const uint64_t pref_q = Qwen4Config::indexer_head_dim * Qwen4Config::indexer_n_heads;
        uint64_t q_rows = 0;
        if (total_qk > pref_q) {
          q_rows = pref_q;
        } else if ((total_qk % 5ULL) == 0) {
          q_rows = (total_qk / 5ULL) * 4ULL;
        } else {
          q_rows = total_qk / 2ULL;
        }
        const uint64_t k_rows = total_qk - q_rows;
        if (q_rows == 0 || k_rows == 0) {
          return Result<PackReport>::Err(
              ErrorCode::CORRUPT_FORMAT, "unexpected index_qk_proj split rows: " + t.name);
        }
        for (int half = 0; half < 2; ++half) {
          const std::string& cname = half == 0 ? q_cname : k_cname;
          const uint64_t r0 = half == 0 ? 0 : q_rows;
          const uint64_t rc = half == 0 ? q_rows : k_rows;
          const TargetEncoding enc = choose_safetensors_target(
              cname, 2, opts, use_fp16_router, use_hc_w4, cfg.num_hidden_layers);
          uint8_t gk = 1;
          uint16_t tlid = 0, eo = 0;
          uint32_t igrp = 0;
          classify_tensor_group(cname, cfg.num_hidden_layers, gk, tlid, eo, igrp);
          const std::array<uint64_t, 4> shape = {rc, t.shape[1], 0, 0};
          auto pbytes_res = compute_packed_tensor_bytes(enc, shape, 2, cname);
          if (!pbytes_res.ok()) {
            return Result<PackReport>::Err(pbytes_res.error(), pbytes_res.message());
          }
          PlannedTensorInput plan{};
          plan.name = cname;
          plan.dtype = enc.dtype;
          plan.layout = enc.layout;
          plan.ndim = 2;
          plan.quant_group_size = enc.group_size;
          plan.shape = shape;
          plan.byte_size = pbytes_res.value();
          plan.layer_idx = tlid;
          plan.group_kind = gk;
          plan.exec_order = eo;
          plan.tensor_flags = encode_tensor_flags(enc);
          auto tid = writer.add_tensor_plan(plan);
          if (!tid.ok()) return Result<PackReport>::Err(tid.error(), tid.message());
          StPlanItem item{};
          item.src = &t;
          item.scale = (t.dtype == SafetensorsDType::F8_E4M3) ? find_st_scale_tensor(sr, t.name)
                                                              : nullptr;
          item.canonical_name = cname;
          item.enc = enc;
          item.tid = tid.value();
          item.row_start = r0;
          item.row_count = rc;
          items.push_back(std::move(item));
        }
        continue;
      }
    }
    // HF MTP `fc_embedding.weight` + `fc_hidden.weight` -> `nextn.eh_proj.weight` [H, 2H].
    if (ends_with(t.name, "fc_embedding.weight")) {
      const std::string aux_name =
          t.name.substr(0, t.name.size() - std::strlen("fc_embedding.weight")) +
          "fc_hidden.weight";
      const auto* aux = sr.find_tensor(aux_name);
      if (aux == nullptr) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "missing paired fc_hidden.weight for " + t.name);
      }
      if (t.shape.size() != 2 || aux->shape.size() != 2 || t.shape[0] != aux->shape[0]) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "invalid fc_embedding/fc_hidden shapes");
      }
      const std::string cname = "blk." + std::to_string(cfg.num_hidden_layers) +
                                ".nextn.eh_proj.weight";
      const TargetEncoding enc = choose_safetensors_target(
          cname, 2, opts, use_fp16_router, use_hc_w4, cfg.num_hidden_layers);
      uint8_t gk = 3;
      uint16_t tlid = 0, eo = 0;
      uint32_t igrp = 0;
      classify_tensor_group(cname, cfg.num_hidden_layers, gk, tlid, eo, igrp);
      if (aux->shape[1] > std::numeric_limits<uint64_t>::max() - t.shape[1]) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "fc_embedding/fc_hidden column count overflow");
      }
      const uint64_t total_cols = t.shape[1] + aux->shape[1];
      const std::array<uint64_t, 4> shape = {t.shape[0], total_cols, 0, 0};
      auto pbytes_res = compute_packed_tensor_bytes(enc, shape, 2, cname);
      if (!pbytes_res.ok()) {
        return Result<PackReport>::Err(pbytes_res.error(), pbytes_res.message());
      }
      PlannedTensorInput plan{};
      plan.name = cname;
      plan.dtype = enc.dtype;
      plan.layout = enc.layout;
      plan.ndim = 2;
      plan.quant_group_size = enc.group_size;
      plan.shape = shape;
      plan.byte_size = pbytes_res.value();
      plan.layer_idx = tlid;
      plan.group_kind = gk;
      plan.exec_order = eo;
      plan.tensor_flags = encode_tensor_flags(enc);
      auto tid = writer.add_tensor_plan(plan);
      if (!tid.ok()) return Result<PackReport>::Err(tid.error(), tid.message());
      StPlanItem item{};
      item.src = &t;
      item.scale = (t.dtype == SafetensorsDType::F8_E4M3) ? find_st_scale_tensor(sr, t.name)
                                                          : nullptr;
      item.aux_src = aux;
      item.aux_scale = (aux->dtype == SafetensorsDType::F8_E4M3)
                           ? find_st_scale_tensor(sr, aux->name)
                           : nullptr;
      item.concat_cols = true;
      item.canonical_name = cname;
      item.enc = enc;
      item.tid = tid.value();
      items.push_back(std::move(item));
      continue;
    }
    if (ends_with(t.name, "fc_hidden.weight") &&
        sr.find_tensor(t.name.substr(0, t.name.size() - std::strlen("fc_hidden.weight")) +
                       "fc_embedding.weight") != nullptr) {
      continue;
    }
    // Fuse paired HF 2D projections along rows into runtime-fused ARCJet tensors:
    //   1. linear_attn.in_proj_b.weight + linear_attn.in_proj_a.weight -> ssm_beta_alpha.weight
    //   2. linear_attn.in_proj_qkv.weight + linear_attn.in_proj_z.weight -> attn_qkv_gate.weight
    //   3. attn_hyper_connection.input_mix_weight_down.weight + block_inject_weight.weight -> hc_attn_down_inject.weight
    //   4. mlp_hyper_connection.input_mix_weight_down.weight + block_inject_weight.weight -> hc_ffn_down_inject.weight
    {
      struct RowFuseSpec {
        const char* first_suf;
        const char* second_suf;
        const char* fused_sub;
      };
      static const RowFuseSpec kRowFuseSpecs[] = {
          {"linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight", "ssm_beta_alpha.weight"},
          {"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "attn_qkv_gate.weight"},
          {"attn_hyper_connection.input_mix_weight_down.weight",
           "attn_hyper_connection.block_inject_weight.weight", "hc_attn_down_inject.weight"},
          {"mlp_hyper_connection.input_mix_weight_down.weight",
           "mlp_hyper_connection.block_inject_weight.weight", "hc_ffn_down_inject.weight"},
      };
      bool handled_fuse = false;
      for (const auto& fs : kRowFuseSpecs) {
        if (use_hc_w4 && is_hc_down_inject_weight(fs.fused_sub)) {
          // Under --hc-w4-mse, keep hc_*_down (W4_XE MSE) and hc_*_inject (FP16_XE) separate!
          continue;
        }
        if (opts.split_qkvz && std::strcmp(fs.fused_sub, "attn_qkv_gate.weight") == 0) {
          // Under --split-qkvz, emit blk.{l}.attn_qkv and blk.{l}.attn_gate separately!
          continue;
        }
        const size_t flen = std::strlen(fs.first_suf);
        const size_t slen = std::strlen(fs.second_suf);
        if (ends_with(t.name, fs.first_suf)) {
          const std::string pfx_raw = t.name.substr(0, t.name.size() - flen);
          const auto* aux = sr.find_tensor(pfx_raw + fs.second_suf);
          if (aux != nullptr) {
            if (t.shape.size() != 2 || aux->shape.size() != 2 || t.shape[1] != aux->shape[1]) {
              return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                             "invalid paired row-fuse shapes for " + t.name);
            }
            const std::string base_c = canonicalize_safetensors_name(t.name, cfg.num_hidden_layers);
            const size_t dot2 = base_c.find('.', 4);
            if (dot2 == std::string::npos) {
              return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                             "cannot canonicalize fused layer prefix for " + t.name);
            }
            const std::string cname = base_c.substr(0, dot2 + 1) + fs.fused_sub;
            const TargetEncoding enc = choose_safetensors_target(
                cname, 2, opts, use_fp16_router, use_hc_w4, cfg.num_hidden_layers);
            uint8_t gk = 1;
            uint16_t tlid = 0, eo = 0;
            uint32_t igrp = 0;
            classify_tensor_group(cname, cfg.num_hidden_layers, gk, tlid, eo, igrp);
            if (aux->shape[0] > std::numeric_limits<uint64_t>::max() - t.shape[0]) {
              return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                             "row-fuse row count overflow for " + cname);
            }
            const uint64_t total_rows = t.shape[0] + aux->shape[0];
            const uint64_t cols = t.shape[1];
            const std::array<uint64_t, 4> shape = {total_rows, cols, 0, 0};
            auto pbytes_res = compute_packed_tensor_bytes(enc, shape, 2, cname);
            if (!pbytes_res.ok()) {
              return Result<PackReport>::Err(pbytes_res.error(), pbytes_res.message());
            }
            PlannedTensorInput plan{};
            plan.name = cname;
            plan.dtype = enc.dtype;
            plan.layout = enc.layout;
            plan.ndim = 2;
            plan.quant_group_size = enc.group_size;
            plan.shape = shape;
            plan.byte_size = pbytes_res.value();
            plan.layer_idx = tlid;
            plan.group_kind = gk;
            plan.exec_order = eo;
            plan.tensor_flags = encode_tensor_flags(enc);
            auto tid = writer.add_tensor_plan(plan);
            if (!tid.ok()) return Result<PackReport>::Err(tid.error(), tid.message());
            StPlanItem item{};
            item.src = &t;
            item.scale = (t.dtype == SafetensorsDType::F8_E4M3) ? find_st_scale_tensor(sr, t.name)
                                                                : nullptr;
            item.aux_src = aux;
            item.aux_scale = (aux->dtype == SafetensorsDType::F8_E4M3)
                                 ? find_st_scale_tensor(sr, aux->name)
                                 : nullptr;
            item.concat_rows = true;
            item.canonical_name = cname;
            item.enc = enc;
            item.tid = tid.value();
            items.push_back(std::move(item));
            handled_fuse = true;
            break;
          }
        } else if (ends_with(t.name, fs.second_suf)) {
          const std::string pfx_raw = t.name.substr(0, t.name.size() - slen);
          if (sr.find_tensor(pfx_raw + fs.first_suf) != nullptr) {
            handled_fuse = true;
            break;
          }
        }
      }
      if (handled_fuse) continue;
    }
    // Group per-expert 2D tensors (`mlp.experts.<e>.{gate,up,down}_proj.weight`) for 3D stacking.
    {
      uint32_t lid = 0, eid = 0;
      std::string exps_sub;
      if (parse_per_expert_st_name(t.name, cfg.num_hidden_layers, lid, eid, exps_sub)) {
        const std::string cname = "blk." + std::to_string(lid) + "." + exps_sub;
        per_expert_groups[cname][eid] = &t;
        continue;
      }
    }
    // Handle fused MoE gate_up_proj [E, 2*I, K] -> split into ffn_gate_exps & ffn_up_exps.
    if (ends_with(t.name, "mlp.experts.gate_up_proj") ||
        ends_with(t.name, "mlp.experts.gate_up_proj.weight")) {
      const std::string base = canonicalize_safetensors_name(t.name, cfg.num_hidden_layers);
      const size_t dot2 = base.find('.', 4);
      const std::string prefix = (dot2 != std::string::npos) ? base.substr(0, dot2 + 1) : "blk.0.";
      const auto* scale_info =
          (t.dtype == SafetensorsDType::F8_E4M3) ? find_st_scale_tensor(sr, t.name) : nullptr;
      if (t.shape.size() != 3 || (t.shape[1] % 2) != 0) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "unexpected gate_up_proj shape: " + t.name);
      }
      const uint64_t E = t.shape[0];
      const uint64_t N = t.shape[1] / 2;
      const uint64_t K = t.shape[2];
      for (int half = 0; half < 2; ++half) {
        const std::string cname = prefix + (half == 0 ? "ffn_gate_exps.weight" : "ffn_up_exps.weight");
        const TargetEncoding enc = choose_safetensors_target(
            cname, 3, opts, use_fp16_router, use_hc_w4, cfg.num_hidden_layers);
        uint8_t gk = 1;
        uint16_t lid = 0;
        uint16_t eord = 0;
        uint32_t igrp = 0;
        classify_tensor_group(cname, cfg.num_hidden_layers, gk, lid, eord, igrp);
        const std::array<uint64_t, 4> shape = {E, N, K, 0};
        auto pbytes_res = compute_packed_tensor_bytes(enc, shape, 3, cname);
        if (!pbytes_res.ok()) {
          return Result<PackReport>::Err(pbytes_res.error(), pbytes_res.message());
        }
        PlannedTensorInput plan{};
        plan.name = cname;
        plan.dtype = enc.dtype;
        plan.layout = enc.layout;
        plan.ndim = 3;
        plan.quant_group_size = enc.group_size;
        plan.shape = shape;
        plan.byte_size = pbytes_res.value();
        plan.layer_idx = lid;
        plan.group_kind = gk;
        plan.exec_order = eord;
        plan.interleave_group = igrp;
        plan.tensor_flags = encode_tensor_flags(enc);
        auto tid = writer.add_tensor_plan(plan);
        if (!tid.ok()) return Result<PackReport>::Err(tid.error(), tid.message());
        items.push_back({&t, scale_info, cname, enc, tid.value(), half});
      }
      continue;
    }

    const std::string cname = canonicalize_safetensors_name(t.name, cfg.num_hidden_layers);
    if (cname.empty()) continue;
    if (cname.size() >= sizeof(ArcjetTensorDesc::name)) {
      return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "canonical name too long: " + cname);
    }

    // Under --hc-w4-mse, split already-fused hc_*_down_inject.weight into W4_XE down + FP16_XE inject.
    if (use_hc_w4 && t.shape.size() == 2 && is_hc_down_inject_weight(cname)) {
      const auto* sc =
          (t.dtype == SafetensorsDType::F8_E4M3) ? find_st_scale_tensor(sr, t.name) : nullptr;
      auto split_res = plan_split_hc_down_inject(
          writer, cfg, cname, t.shape[0], t.shape[1], [&](const std::string& pname) {
            return choose_safetensors_target(pname, 2, opts, use_fp16_router, use_hc_w4,
                                             cfg.num_hidden_layers);
          });
      if (!split_res.ok()) {
        return Result<PackReport>::Err(split_res.error(), split_res.message());
      }
      if (!split_res.value().empty()) {
        for (auto& se : split_res.value()) {
          StPlanItem item{};
          item.src = &t;
          item.scale = sc;
          item.canonical_name = std::move(se.canonical_name);
          item.enc = se.enc;
          item.tid = se.tid;
          item.row_start = se.row_start;
          item.row_count = se.row_count;
          items.push_back(std::move(item));
        }
        continue;
      }
    }

    // Under --split-qkvz, also split already-fused `attn_qkv_gate.weight` into `attn_qkv` + `attn_gate`.
    if (opts.split_qkvz && t.shape.size() == 2 && ends_with(cname, "attn_qkv_gate.weight")) {
      const uint64_t kch =
          2ULL * static_cast<uint64_t>(cfg.deltanet_num_k_heads) * cfg.deltanet_head_k_dim;
      const uint64_t vdim =
          static_cast<uint64_t>(cfg.deltanet_num_v_heads) * cfg.deltanet_head_v_dim;
      if (t.shape[0] == kch + 2ULL * vdim) {
        const size_t dot2 = cname.find('.', 4);
        const std::string pfx = (dot2 != std::string::npos) ? cname.substr(0, dot2 + 1) : "blk.0.";
        const auto* sc =
            (t.dtype == SafetensorsDType::F8_E4M3) ? find_st_scale_tensor(sr, t.name) : nullptr;
        const std::pair<std::string, std::pair<uint64_t, uint64_t>> parts[2] = {
            {pfx + "attn_qkv.weight", {0ULL, kch + vdim}},
            {pfx + "attn_gate.weight", {kch + vdim, vdim}},
        };
        for (const auto& [pname, rr] : parts) {
          const TargetEncoding enc = choose_safetensors_target(
              pname, 2, opts, use_fp16_router, use_hc_w4, cfg.num_hidden_layers);
          const std::array<uint64_t, 4> shape = {rr.second, t.shape[1], 0, 0};
          auto pbytes_res = compute_packed_tensor_bytes(enc, shape, 2, pname);
          if (!pbytes_res.ok()) {
            return Result<PackReport>::Err(pbytes_res.error(), pbytes_res.message());
          }
          uint8_t gk = 1;
          uint16_t plid = 0, peord = 0;
          uint32_t pigrp = 0;
          classify_tensor_group(pname, cfg.num_hidden_layers, gk, plid, peord, pigrp);
          PlannedTensorInput plan{};
          plan.name = pname;
          plan.dtype = enc.dtype;
          plan.layout = enc.layout;
          plan.ndim = 2;
          plan.quant_group_size = enc.group_size;
          plan.shape = shape;
          plan.byte_size = pbytes_res.value();
          plan.layer_idx = plid;
          plan.group_kind = gk;
          plan.exec_order = peord;
          plan.tensor_flags = encode_tensor_flags(enc);
          auto tid = writer.add_tensor_plan(plan);
          if (!tid.ok()) return Result<PackReport>::Err(tid.error(), tid.message());
          StPlanItem item{};
          item.src = &t;
          item.scale = sc;
          item.canonical_name = pname;
          item.enc = enc;
          item.tid = tid.value();
          item.row_start = rr.first;
          item.row_count = rr.second;
          items.push_back(std::move(item));
        }
        continue;
      }
    }

    const bool squeeze_conv3d =
        is_conv1d_or_scalar_weight(cname, static_cast<uint8_t>(t.shape.size())) &&
        t.shape.size() == 3 && t.shape[1] == 1;
    const bool squeeze_shexp_gate =
        ends_with(cname, "ffn_gate_inp_shexp.weight") && t.shape.size() == 2 && t.shape[0] == 1;
    const uint8_t ndim =
        squeeze_conv3d ? 2 : (squeeze_shexp_gate ? 1 : static_cast<uint8_t>(t.shape.size()));
    const TargetEncoding enc = choose_safetensors_target(
        cname, ndim, opts, use_fp16_router, use_hc_w4, cfg.num_hidden_layers);

    uint8_t gk = 1;
    uint16_t lid = 0;
    uint16_t eord = 0;
    uint32_t igrp = 0;
    classify_tensor_group(cname, cfg.num_hidden_layers, gk, lid, eord, igrp);

    const bool untie_this_ssm_norm =
        opts.untie_ssm_norm && ndim == 1 && ends_with(cname, "ssm_norm.weight") &&
        lid < cfg.num_hidden_layers && t.shape.size() == 1 &&
        t.shape[0] == cfg.deltanet_head_v_dim;

    std::array<uint64_t, 4> plan_shape{};
    if (squeeze_conv3d) {
      plan_shape = {t.shape[0], t.shape[2], 0, 0};
    } else if (squeeze_shexp_gate) {
      plan_shape = {t.shape[1], 0, 0, 0};
    } else if (untie_this_ssm_norm) {
      plan_shape = {static_cast<uint64_t>(cfg.deltanet_num_v_heads) * cfg.deltanet_head_v_dim,
                    0, 0, 0};
    } else {
      for (uint8_t d = 0; d < ndim && d < 4; ++d) plan_shape[d] = t.shape[d];
    }
    auto pbytes_res = compute_packed_tensor_bytes(enc, plan_shape, ndim, cname);
    if (!pbytes_res.ok()) {
      return Result<PackReport>::Err(pbytes_res.error(), pbytes_res.message());
    }

    PlannedTensorInput plan{};
    plan.name = cname;
    plan.dtype = enc.dtype;
    plan.layout = enc.layout;
    plan.ndim = ndim;
    plan.quant_group_size = enc.group_size;
    plan.shape = plan_shape;
    plan.byte_size = pbytes_res.value();
    plan.layer_idx = lid;
    plan.group_kind = gk;
    plan.exec_order = eord;
    plan.interleave_group = (ndim == 3) ? igrp : 0u;
    plan.tensor_flags = encode_tensor_flags(enc);

    auto tid = writer.add_tensor_plan(plan);
    if (!tid.ok()) return Result<PackReport>::Err(tid.error(), tid.message());

    const auto* scale_info =
        (t.dtype == SafetensorsDType::F8_E4M3) ? find_st_scale_tensor(sr, t.name) : nullptr;
    items.push_back({&t, scale_info, cname, enc, tid.value(), -1});
  }

  // Finalize plans for per-expert 2D tensors stacked into 3D MoE expert tensors.
  for (const auto& [cname, emap] : per_expert_groups) {
    if (emap.empty()) continue;
    const uint64_t E = emap.size();
    const auto* first_t = emap.begin()->second;
    if (first_t->shape.size() != 2) {
      return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                     "expected 2D per-expert tensor for " + cname);
    }
    const uint64_t rows = first_t->shape[0];
    const uint64_t cols = first_t->shape[1];
    StackedExpertItem si{};
    si.canonical_name = cname;
    si.enc = choose_safetensors_target(cname, 3, opts, use_fp16_router, use_hc_w4,
                                       cfg.num_hidden_layers);
    si.rows = rows;
    si.cols = cols;
    si.expert_srcs.resize(static_cast<size_t>(E), nullptr);
    si.expert_scales.resize(static_cast<size_t>(E), nullptr);
    for (uint64_t e = 0; e < E; ++e) {
      auto it = emap.find(static_cast<uint32_t>(e));
      if (it == emap.end()) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "missing expert index " + std::to_string(e) + " for " +
                                           cname);
      }
      const auto* et = it->second;
      if (et->shape.size() != 2 || et->shape[0] != rows || et->shape[1] != cols) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "mismatched per-expert shape for " + et->name);
      }
      si.expert_srcs[static_cast<size_t>(e)] = et;
      if (et->dtype == SafetensorsDType::F8_E4M3) {
        si.expert_scales[static_cast<size_t>(e)] = find_st_scale_tensor(sr, et->name);
      }
    }

    uint8_t gk = 1;
    uint16_t lid = 0;
    uint16_t eord = 0;
    uint32_t igrp = 0;
    classify_tensor_group(cname, cfg.num_hidden_layers, gk, lid, eord, igrp);
    const std::array<uint64_t, 4> shape = {E, rows, cols, 0};
    auto pbytes_res = compute_packed_tensor_bytes(si.enc, shape, 3, cname);
    if (!pbytes_res.ok()) {
      return Result<PackReport>::Err(pbytes_res.error(), pbytes_res.message());
    }
    PlannedTensorInput plan{};
    plan.name = cname;
    plan.dtype = si.enc.dtype;
    plan.layout = si.enc.layout;
    plan.ndim = 3;
    plan.quant_group_size = si.enc.group_size;
    plan.shape = shape;
    plan.byte_size = pbytes_res.value();
    plan.layer_idx = lid;
    plan.group_kind = gk;
    plan.exec_order = eord;
    plan.interleave_group = igrp;
    plan.tensor_flags = encode_tensor_flags(si.enc);
    auto tid = writer.add_tensor_plan(plan);
    if (!tid.ok()) return Result<PackReport>::Err(tid.error(), tid.message());
    si.tid = tid.value();
    stacked_experts.push_back(std::move(si));
  }

  // Finalize plans for AutoRound/GPTQ packed per-expert routed projections (W4_XE(g128) direct).
  for (const auto& [cname, emap] : autoround_bases) {
    if (emap.empty()) continue;
    const uint64_t E = emap.size();
    for (uint64_t e = 0; e < E; ++e) {
      if (emap.find(static_cast<uint32_t>(e)) == emap.end()) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "missing expert index " + std::to_string(e) + " for " +
                                           cname);
      }
    }
    StackedExpertItem si{};
    si.canonical_name = cname;
    si.expert_srcs.resize(static_cast<size_t>(E), nullptr);
    si.expert_scales.resize(static_cast<size_t>(E), nullptr);
    bool any_zp = false;
    for (uint64_t e = 0; e < E; ++e) {
      auto rr = resolve_autoround_matrix(sr, emap.at(static_cast<uint32_t>(e)), 128);
      if (!rr.ok()) {
        return Result<PackReport>::Err(rr.error(), rr.message());
      }
      if (e == 0) {
        si.rows = rr.value().rows;
        si.cols = rr.value().cols;
        si.enc = {ArcjetDType::W4_XE, ArcjetLayout::XE_SG8_NIBBLE, rr.value().group_size, false};
      } else if (rr.value().rows != si.rows || rr.value().cols != si.cols ||
                 rr.value().group_size != si.enc.group_size) {
        return Result<PackReport>::Err(
            ErrorCode::CORRUPT_FORMAT,
            "inconsistent AutoRound packed expert geometry for " + cname);
      }
      auto nz = autoround_matrix_needs_zp_plane(sr, rr.value());
      if (!nz.ok()) return Result<PackReport>::Err(nz.error(), nz.message());
      any_zp = any_zp || nz.value();
      si.ar_specs.push_back(rr.value());
    }
    si.ar_zp_plane = any_zp;
    si.enc.has_zero_point = any_zp;
    uint8_t gk = 1;
    uint16_t lid = 0, eord = 0;
    uint32_t igrp = 0;
    classify_tensor_group(cname, cfg.num_hidden_layers, gk, lid, eord, igrp);
    const std::array<uint64_t, 4> shape = {E, si.rows, si.cols, 0};
    auto pbytes_res = compute_packed_tensor_bytes(si.enc, shape, 3, cname);
    if (!pbytes_res.ok()) {
      return Result<PackReport>::Err(pbytes_res.error(), pbytes_res.message());
    }
    PlannedTensorInput plan{};
    plan.name = cname;
    plan.dtype = si.enc.dtype;
    plan.layout = si.enc.layout;
    plan.ndim = 3;
    plan.quant_group_size = si.enc.group_size;
    plan.shape = shape;
    plan.byte_size = pbytes_res.value();
    plan.layer_idx = lid;
    plan.group_kind = gk;
    plan.exec_order = eord;
    plan.interleave_group = igrp;
    plan.tensor_flags = encode_tensor_flags(si.enc);
    auto tid = writer.add_tensor_plan(plan);
    if (!tid.ok()) return Result<PackReport>::Err(tid.error(), tid.message());
    si.tid = tid.value();
    stacked_experts.push_back(std::move(si));
  }

  r = writer.begin_arenas();
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

  // Loaders for one routed expert, shared by the quantize and the reuse-check paths.
  const auto item_expert_loader = [&sr](const StPlanItem& item) {
    return [&sr, &item](uint64_t e) -> Result<ExpertRows> {
      const auto& t = *item.src;
      if (item.split_half >= 0 && (t.shape[1] % 2) != 0) {
        return Result<ExpertRows>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "odd split_half expert rows for " + item.canonical_name);
      }
      auto f32 = sr.read_tensor_outer_slice_as_f32(t, item.scale, e, 1);
      if (!f32.ok()) return Result<ExpertRows>::Err(f32.error(), f32.message());
      uint64_t up_half_u64 = 0;
      if (!checked_mul(t.shape[1] / 2, t.shape[2], up_half_u64) ||
          up_half_u64 > std::numeric_limits<size_t>::max()) {
        return Result<ExpertRows>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "expert slice offset overflow for " + item.canonical_name);
      }
      return Result<ExpertRows>::Ok(
          {std::move(f32.value()),
           item.split_half == 1 ? static_cast<size_t>(up_half_u64) : size_t{0}});
    };
  };
  const auto stacked_expert_loader = [&sr](const StackedExpertItem& si) {
    return [&sr, &si](uint64_t e) -> Result<ExpertRows> {
      const size_t i = static_cast<size_t>(e);
      auto f32 = sr.read_tensor_outer_slice_as_f32(*si.expert_srcs[i], si.expert_scales[i], 0,
                                                   si.rows);
      if (!f32.ok()) return Result<ExpertRows>::Err(f32.error(), f32.message());
      return Result<ExpertRows>::Ok({std::move(f32.value()), 0});
    };
  };
  const auto is_expert_item = [](const StPlanItem& item) {
    return item.src->shape.size() == 3 && item.enc.dtype != ArcjetDType::FP32 &&
           contains(item.canonical_name, "_exps.weight");
  };
  const auto item_expert_rows = [](const StPlanItem& item) {
    return item.split_half >= 0 ? item.src->shape[1] / 2 : item.src->shape[1];
  };

  // Every quantized routed expert tensor, so `down_exps` can re-derive its expert's gate/up inputs.
  struct ExpertSrc {
    std::function<Result<ExpertRows>(uint64_t)> load;
    TargetEncoding enc;
    uint64_t experts = 0;
    uint64_t rows = 0;
    uint64_t cols = 0;
  };
  std::map<std::string, ExpertSrc> expert_srcs;
  for (const auto& item : items) {
    if (!is_expert_item(item)) continue;
    expert_srcs[item.canonical_name] = {item_expert_loader(item), item.enc, item.src->shape[0],
                                        item_expert_rows(item), item.src->shape[2]};
  }
  for (const auto& si : stacked_experts) {
    if (!si.ar_specs.empty()) continue;
    expert_srcs[si.canonical_name] = {stacked_expert_loader(si), si.enc, si.expert_srcs.size(),
                                      si.rows, si.cols};
  }

  // Builds the quantizer for one routed expert tensor. Under `--ldlq` with a routed stream for the
  // layer: gate/up get pooled-shrinkage LDLQ; down gets LDLQ + Qronos against the expert's own
  // quantized gate/up (so a single expert re-quantizes to the same bytes as a full pack).
  // Prepares the layer's MoE state on the calling thread before any worker uses it.
  const auto make_expert_quant = [&](const std::string& cname) -> Result<ExpertQuantFn> {
    using R = Result<ExpertQuantFn>;
    const ExpertSrc& src = expert_srcs.at(cname);
    QuantizeOptions qo = make_quant_opts(opts, cname, src.enc, imatrix_map);
    qo.threads = 1;  // Force single-threaded inner quantizer inside outer expert worker pool!
    ExpertQuantFn plain = plain_expert_quant(src.enc, src.rows, src.cols, qo);
    uint32_t lid = 0;
    std::string sub;
    uint16_t fgs = 0;
    if (!ldlq_store || src.enc.kquant_search || !parse_backbone_blk_name(cname, lid, sub) ||
        !ldlq_store->has_layer_routed_moe(lid) ||
        !ldlq_target_group_size(src.enc.dtype, src.enc.group_size, src.enc.w8_fake_quant, fgs)) {
      return R::Ok(std::move(plain));
    }
    LdlqHessianStore* store = ldlq_store.get();
    const TargetEncoding enc = src.enc;
    const uint64_t rows = src.rows;
    const uint64_t cols = src.cols;
    if (sub == "ffn_gate_exps.weight" || sub == "ffn_up_exps.weight") {
      auto pr = store->prepare_layer_moe(lid, static_cast<uint32_t>(cols),
                                         static_cast<uint32_t>(src.experts));
      if (!pr.ok()) return R::Err(pr.error(), pr.message());
      ++ldlq_expert_tensors;
      const bool do_had = (enc.dtype == ArcjetDType::W4_XE && qo.hadamard_w4);
      return R::Ok([store, lid, enc, rows, cols, qo, fgs, do_had](uint64_t e, const float* f,
                                                                  std::vector<uint8_t>& packed) {
        auto fac = store->build_moe_gate_up_factor(lid, static_cast<uint32_t>(e),
                                                   static_cast<uint32_t>(cols), fgs, do_had);
        if (!fac.ok()) return Result<void>::Err(fac.error(), fac.message());
        QuantizeOptions q = qo;
        q.threads = 1;
        q.ldlq_factor = &fac.value();
        return quantize_f32_to_xe(enc.dtype, enc.group_size, rows, cols, f, packed, q);
      });
    }
    if (sub != "ffn_down_exps.weight") return R::Ok(std::move(plain));
    const std::string pfx = "blk." + std::to_string(lid) + ".";
    auto git = expert_srcs.find(pfx + "ffn_gate_exps.weight");
    auto uit = expert_srcs.find(pfx + "ffn_up_exps.weight");
    if (git == expert_srcs.end() || uit == expert_srcs.end()) return R::Ok(std::move(plain));
    const ExpertSrc gsrc = git->second;
    const ExpertSrc usrc = uit->second;
    uint16_t gfgs = 0, ufgs = 0;
    const uint64_t hidden = gsrc.cols;
    const uint64_t inter = gsrc.rows;
    if (gsrc.enc.kquant_search || usrc.enc.kquant_search ||
        !ldlq_target_group_size(gsrc.enc.dtype, gsrc.enc.group_size, gsrc.enc.w8_fake_quant,
                                gfgs) ||
        !ldlq_target_group_size(usrc.enc.dtype, usrc.enc.group_size, usrc.enc.w8_fake_quant,
                                ufgs) ||
        usrc.rows != inter || usrc.cols != hidden || rows != hidden || cols != inter ||
        gsrc.experts != src.experts || usrc.experts != src.experts) {
      return R::Ok(std::move(plain));
    }
    const auto load_f32 = [](const ExpertSrc& s, uint64_t e, std::vector<float>& out) {
      auto er = s.load(e);
      if (!er.ok()) return Result<void>::Err(er.error(), er.message());
      const float* p = er.value().storage.data() + er.value().offset;
      out.assign(p, p + static_cast<size_t>(s.rows * s.cols));
      return Result<void>::Ok();
    };
    auto pr = store->prepare_layer_moe(lid, static_cast<uint32_t>(hidden),
                                       static_cast<uint32_t>(src.experts));
    if (!pr.ok()) return R::Err(pr.error(), pr.message());
    QuantizeOptions gqo = make_quant_opts(opts, pfx + "ffn_gate_exps.weight", gsrc.enc,
                                          imatrix_map);
    gqo.threads = 1;
    QuantizeOptions uqo = make_quant_opts(opts, pfx + "ffn_up_exps.weight", usrc.enc,
                                          imatrix_map);
    uqo.threads = 1;
    const bool enable_qronos = opts.qronos;
    ++ldlq_expert_tensors;
    return R::Ok([store, lid, enc, rows, cols, qo, gsrc, usrc, gqo, uqo, gfgs, ufgs, hidden,
                  inter, load_f32, enable_qronos](uint64_t e, const float* f,
                                                  std::vector<uint8_t>& packed) {
      // Re-derive this expert's runtime gate/up in natural input basis (`apply_block32_hadamard`
      // inverts self-adjoint orthonormal FWHT32 whenever `had[i]` rotated weights at pack time!).
      std::vector<float> w[2], deq[2];
      const ExpertSrc* srcs[2] = {&gsrc, &usrc};
      const QuantizeOptions* qos[2] = {&gqo, &uqo};
      const uint16_t fg[2] = {gfgs, ufgs};
      const bool had[2] = {gsrc.enc.dtype == ArcjetDType::W4_XE && gqo.hadamard_w4,
                           usrc.enc.dtype == ArcjetDType::W4_XE && uqo.hadamard_w4};
      Result<LdlqFactor> fac = Result<LdlqFactor>::Err(ErrorCode::INTERNAL_ERROR, "unset");
      for (int i = 0; i < 2; ++i) {
        auto r = load_f32(*srcs[i], e, w[i]);
        if (!r.ok()) return r;
        if (i == 0 || fg[1] != fg[0] || had[1] != had[0]) {
          fac = store->build_moe_gate_up_factor(lid, static_cast<uint32_t>(e),
                                                static_cast<uint32_t>(hidden), fg[i], had[i]);
          if (!fac.ok()) return Result<void>::Err(fac.error(), fac.message());
        }
        QuantizeOptions q = *qos[i];
        q.threads = 1;
        q.ldlq_factor = &fac.value();
        std::vector<uint8_t> pk;
        r = quantize_f32_to_xe(srcs[i]->enc.dtype, srcs[i]->enc.group_size, inter, hidden,
                               w[i].data(), pk, q);
        if (!r.ok()) return r;
        const bool zp = srcs[i]->enc.dtype != ArcjetDType::W8_XE && srcs[i]->enc.has_zero_point;
        const bool swzp =
            srcs[i]->enc.dtype == ArcjetDType::W4_XE && srcs[i]->enc.scale_word_zp;
        const uint16_t gs_i = (srcs[i]->enc.group_size == 0u) ? 32u : srcs[i]->enc.group_size;
        const uint64_t deq_cols = had[i] ? align_up(hidden, gs_i) : hidden;
        r = dequant_xe_to_f32(srcs[i]->enc.dtype, srcs[i]->enc.group_size, inter, deq_cols,
                              pk.data(), deq[i], zp, swzp);
        if (!r.ok()) return r;
        if (had[i]) {
          apply_block32_hadamard(deq[i].data(), inter, deq_cols);
          if (deq_cols != hidden) {
            std::vector<float> trimmed(static_cast<size_t>(inter * hidden));
            for (uint64_t row = 0; row < inter; ++row) {
              std::memcpy(trimmed.data() + static_cast<size_t>(row * hidden),
                          deq[i].data() + static_cast<size_t>(row * deq_cols),
                          static_cast<size_t>(hidden) * sizeof(float));
            }
            deq[i].swap(trimmed);
          }
        }
      }
      return store->quantize_moe_down_expert(lid, static_cast<uint32_t>(e), enc.dtype,
                                             enc.group_size, rows, cols, hidden, f, w[0].data(),
                                             w[1].data(), deq[0].data(), deq[1].data(), packed,
                                             qo, enable_qronos);
    });
  };

  const auto active_routed_sample_experts = [&](const std::string& cname,
                                                uint64_t num_experts) -> std::vector<uint64_t> {
    std::vector<uint64_t> extra;
    uint32_t lid = 0;
    std::string sub;
    if (!ldlq_store || !parse_backbone_blk_name(cname, lid, sub) ||
        !ldlq_store->has_layer_routed_moe(lid)) {
      return extra;
    }
    uint64_t best_cnt = 0;
    uint64_t best_e = 0;
    for (uint64_t e = 0; e < num_experts; ++e) {
      const uint64_t cnt =
          ldlq_store->routed_expert_token_count(lid, static_cast<uint32_t>(e));
      if (cnt > best_cnt) {
        best_cnt = cnt;
        best_e = e;
      }
    }
    if (best_cnt > 0) extra.push_back(best_e);
    return extra;
  };

  if (use_reuse) {
    // Prove the old pack's experts before writing any payload. On refusal, writer closes and
    // TempFileGuard removes the temp file without ever touching `arcjet_path`.
    for (const auto& item : items) {
      if (!is_expert_item(item)) continue;
      auto qf = make_expert_quant(item.canonical_name);
      if (!qf.ok()) return Result<PackReport>::Err(qf.error(), qf.message());
      const auto extra = active_routed_sample_experts(item.canonical_name, item.src->shape[0]);
      r = check_reused_experts(reuse, writer.tensors()[item.tid], item.src->shape[0],
                               item_expert_loader(item), qf.value(), extra);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    }
    for (const auto& si : stacked_experts) {
      if (!si.ar_specs.empty()) {
        return Result<PackReport>::Err(ErrorCode::UNSUPPORTED,
                                       "--reuse-pack does not support AutoRound experts");
      }
      auto qf = make_expert_quant(si.canonical_name);
      if (!qf.ok()) return Result<PackReport>::Err(qf.error(), qf.message());
      const auto extra = active_routed_sample_experts(si.canonical_name, si.expert_srcs.size());
      r = check_reused_experts(reuse, writer.tensors()[si.tid], si.expert_srcs.size(),
                               stacked_expert_loader(si), qf.value(), extra);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    }
  }

  // Exact offline D-folds (coupled per-layer tensors processed one layer at a time so RSS stays low).
  std::vector<bool> item_handled(items.size(), false);
  auto write_2d_item_f32 = [&](const StPlanItem& item, uint64_t rows, uint64_t cols,
                               const std::vector<float>& f32,
                               const std::vector<float>* override_imat,
                               const float* col_scales = nullptr,
                               const uint32_t* col_perm = nullptr) -> Result<void> {
    if (item.enc.dtype == ArcjetDType::FP32) {
      return writer.write_tensor(item.tid, f32.data(), f32.size() * 4);
    }
    const QuantizeOptions qo =
        make_quant_opts(opts, item.canonical_name, item.enc, imatrix_map, override_imat);
    std::vector<uint8_t> packed;
    auto qr = quantize_dense(item.canonical_name, item.enc, rows, cols, f32.data(), qo, packed,
                             col_scales, col_perm);
    if (!qr.ok()) return qr;
    return writer.write_tensor(item.tid, packed.data(), packed.size());
  };

  if (opts.shexp_smooth) {
    struct ShexpTriple {
      size_t gate_idx = std::string::npos;
      size_t up_idx = std::string::npos;
      size_t down_idx = std::string::npos;
    };
    std::map<uint32_t, ShexpTriple> shexp_by_layer;
    for (size_t idx = 0; idx < items.size(); ++idx) {
      uint32_t lid = 0;
      std::string sub;
      if (!parse_backbone_blk_name(items[idx].canonical_name, lid, sub) ||
          lid >= cfg.num_hidden_layers) {
        continue;
      }
      if (sub == "ffn_gate_shexp.weight") shexp_by_layer[lid].gate_idx = idx;
      else if (sub == "ffn_up_shexp.weight") shexp_by_layer[lid].up_idx = idx;
      else if (sub == "ffn_down_shexp.weight") shexp_by_layer[lid].down_idx = idx;
    }
    uint32_t smoothed_layers = 0;
    for (const auto& [lid, tr] : shexp_by_layer) {
      if (tr.gate_idx == std::string::npos || tr.up_idx == std::string::npos ||
          tr.down_idx == std::string::npos) {
        continue;
      }
      const auto& ig = items[tr.gate_idx];
      const auto& iu = items[tr.up_idx];
      const auto& id = items[tr.down_idx];
      if (ig.src->shape.size() != 2 || iu.src->shape.size() != 2 || id.src->shape.size() != 2) {
        continue;
      }
      const uint64_t inter_sz = ig.src->shape[0];
      const uint64_t hidden_sz = ig.src->shape[1];
      if (iu.src->shape[0] != inter_sz || iu.src->shape[1] != hidden_sz ||
          id.src->shape[0] != hidden_sz || id.src->shape[1] != inter_sz) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "--shexp-smooth shape mismatch on blk." +
                                           std::to_string(lid));
      }
      auto fg = sr.read_tensor_outer_slice_as_f32(*ig.src, ig.scale, 0, inter_sz);
      if (!fg.ok()) return Result<PackReport>::Err(fg.error(), fg.message());
      auto fu = sr.read_tensor_outer_slice_as_f32(*iu.src, iu.scale, 0, inter_sz);
      if (!fu.ok()) return Result<PackReport>::Err(fu.error(), fu.message());
      auto fd = sr.read_tensor_outer_slice_as_f32(*id.src, id.scale, 0, hidden_sz);
      if (!fd.ok()) return Result<PackReport>::Err(fd.error(), fd.message());

      std::vector<float> down_imat;
      const std::vector<float>* base_down_imat =
          find_imatrix_for_tensor(id.canonical_name, imatrix_map);
      if (base_down_imat != nullptr && base_down_imat->size() == static_cast<size_t>(inter_sz)) {
        down_imat = *base_down_imat;
      }
      std::vector<float> down_col_scales;
      std::vector<uint32_t> down_col_perm;
      r = compute_and_apply_shexp_smooth(hidden_sz, inter_sz, fg.value(), fu.value(), fd.value(),
                                         down_imat.empty() ? nullptr : &down_imat,
                                         &down_col_scales, &down_col_perm);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

      r = write_2d_item_f32(ig, inter_sz, hidden_sz, fg.value(), nullptr);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      r = write_2d_item_f32(iu, inter_sz, hidden_sz, fu.value(), nullptr);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      r = write_2d_item_f32(id, hidden_sz, inter_sz, fd.value(),
                            down_imat.empty() ? nullptr : &down_imat,
                            down_col_scales.empty() ? nullptr : down_col_scales.data(),
                            down_col_perm.empty() ? nullptr : down_col_perm.data());
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

      item_handled[tr.gate_idx] = true;
      item_handled[tr.up_idx] = true;
      item_handled[tr.down_idx] = true;
      ++smoothed_layers;
    }
    log_out << "[arcjet-pack] --shexp-smooth applied exact up->down diagonal S + P_"
            << cfg.shared_expert_intermediate_size << " across " << smoothed_layers
            << " backbone layer(s)\n";
  }

  if (opts.ssm_norm_smooth_shared || opts.untie_ssm_norm) {
    struct SsmPair {
      size_t norm_idx = std::string::npos;
      size_t out_idx = std::string::npos;
    };
    std::map<uint32_t, SsmPair> ssm_by_layer;
    for (size_t idx = 0; idx < items.size(); ++idx) {
      uint32_t lid = 0;
      std::string sub;
      if (!parse_backbone_blk_name(items[idx].canonical_name, lid, sub) ||
          lid >= cfg.num_hidden_layers) {
        continue;
      }
      if (sub == "ssm_norm.weight") ssm_by_layer[lid].norm_idx = idx;
      else if (sub == "ssm_out.weight") ssm_by_layer[lid].out_idx = idx;
    }
    const uint64_t nv = cfg.deltanet_num_v_heads;
    const uint64_t dv = cfg.deltanet_head_v_dim;
    const uint64_t vdim = nv * dv;
    uint32_t smoothed_dn = 0;
    for (const auto& [lid, sp] : ssm_by_layer) {
      if (sp.norm_idx == std::string::npos || sp.out_idx == std::string::npos) continue;
      const auto& inorm = items[sp.norm_idx];
      const auto& iout = items[sp.out_idx];
      if (inorm.src->shape.size() != 1 || inorm.src->shape[0] != dv ||
          iout.src->shape.size() != 2 || iout.src->shape[1] != vdim) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "ssm_norm/ssm_out shape mismatch on blk." +
                                           std::to_string(lid));
      }
      const uint64_t hidden_sz = iout.src->shape[0];
      auto fn = sr.read_tensor_outer_slice_as_f32(*inorm.src, inorm.scale, 0, dv);
      if (!fn.ok()) return Result<PackReport>::Err(fn.error(), fn.message());
      auto fo = sr.read_tensor_outer_slice_as_f32(*iout.src, iout.scale, 0, hidden_sz);
      if (!fo.ok()) return Result<PackReport>::Err(fo.error(), fo.message());

      // Permute ssm_out columns to runtime V-head order BEFORE computing the diagonal fold!
      apply_hf_deltanet_vhead_permutation(iout.canonical_name, cfg, fo.value(), hidden_sz, vdim);

      std::vector<float> out_imat;
      const std::vector<float>* base_out_imat =
          find_imatrix_for_tensor(iout.canonical_name, imatrix_map);
      if (base_out_imat != nullptr && base_out_imat->size() == static_cast<size_t>(vdim)) {
        out_imat = *base_out_imat;
      }

      std::vector<float> out_col_scales;
      if (opts.untie_ssm_norm) {
        std::vector<float> untied_norm;
        r = compute_and_apply_ssm_norm_untie_smooth(hidden_sz, nv, dv, fn.value(), untied_norm,
                                                    fo.value(),
                                                    out_imat.empty() ? nullptr : &out_imat,
                                                    &out_col_scales);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        r = writer.write_tensor(inorm.tid, untied_norm.data(), untied_norm.size() * 4);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      } else {
        r = compute_and_apply_ssm_norm_smooth_shared(hidden_sz, nv, dv, fn.value(), fo.value(),
                                                     out_imat.empty() ? nullptr : &out_imat,
                                                     &out_col_scales);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        r = writer.write_tensor(inorm.tid, fn.value().data(), fn.value().size() * 4);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      }
      r = write_2d_item_f32(iout, hidden_sz, vdim, fo.value(),
                            out_imat.empty() ? nullptr : &out_imat,
                            out_col_scales.empty() ? nullptr : out_col_scales.data(), nullptr);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

      item_handled[sp.norm_idx] = true;
      item_handled[sp.out_idx] = true;
      ++smoothed_dn;
    }
    log_out << "[arcjet-pack] "
            << (opts.untie_ssm_norm ? "--untie-ssm-norm (broadcast [" + std::to_string(vdim) +
                                          "] + diagonal fold)"
                                    : "--ssm-norm-smooth-shared ([" + std::to_string(dv) +
                                          "] shared-head diagonal fold)")
            << " applied across " << smoothed_dn << " DeltaNet layer(s)\n";
  }

  for (size_t item_idx = 0; item_idx < items.size(); ++item_idx) {
    if (item_handled[item_idx]) continue;
    const auto& item = items[item_idx];
    const auto& t = *item.src;
    const QuantizeOptions qopts = make_quant_opts(opts, item.canonical_name, item.enc, imatrix_map);
    if (item.concat_cols) {
      auto a_res = sr.read_tensor_outer_slice_as_f32(t, item.scale, 0, t.shape[0]);
      if (!a_res.ok()) return Result<PackReport>::Err(a_res.error(), a_res.message());
      const auto& aux = *item.aux_src;
      auto b_res = sr.read_tensor_outer_slice_as_f32(aux, item.aux_scale, 0, aux.shape[0]);
      if (!b_res.ok()) return Result<PackReport>::Err(b_res.error(), b_res.message());
      const uint64_t rows = t.shape[0];
      const uint64_t ca = t.shape[1], cb = aux.shape[1];
      std::vector<float> cat(static_cast<size_t>(rows * (ca + cb)));
      for (uint64_t r = 0; r < rows; ++r) {
        std::memcpy(cat.data() + r * (ca + cb), a_res.value().data() + r * ca,
                    static_cast<size_t>(ca) * sizeof(float));
        std::memcpy(cat.data() + r * (ca + cb) + ca, b_res.value().data() + r * cb,
                    static_cast<size_t>(cb) * sizeof(float));
      }
      if (item.enc.dtype == ArcjetDType::FP32) {
        r = writer.write_tensor(item.tid, cat.data(), cat.size() * 4);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      } else {
        std::vector<uint8_t> packed;
        r = quantize_dense(item.canonical_name, item.enc, rows, ca + cb, cat.data(), qopts, packed);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        r = writer.write_tensor(item.tid, packed.data(), packed.size());
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      }
      continue;
    }
    if (item.concat_rows) {
      auto a_res = sr.read_tensor_outer_slice_as_f32(t, item.scale, 0, t.shape[0]);
      if (!a_res.ok()) return Result<PackReport>::Err(a_res.error(), a_res.message());
      const auto& aux = *item.aux_src;
      auto b_res = sr.read_tensor_outer_slice_as_f32(aux, item.aux_scale, 0, aux.shape[0]);
      if (!b_res.ok()) return Result<PackReport>::Err(b_res.error(), b_res.message());
      const uint64_t total_rows = t.shape[0] + aux.shape[0];
      const uint64_t cols = t.shape[1];
      std::vector<float> cat;
      cat.reserve(a_res.value().size() + b_res.value().size());
      cat.insert(cat.end(), a_res.value().begin(), a_res.value().end());
      cat.insert(cat.end(), b_res.value().begin(), b_res.value().end());
      apply_hf_deltanet_vhead_permutation(item.canonical_name, cfg, cat, total_rows, cols);
      if (item.enc.dtype == ArcjetDType::FP32) {
        r = writer.write_tensor(item.tid, cat.data(), cat.size() * 4);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      } else {
        std::vector<uint8_t> packed;
        r = quantize_dense(item.canonical_name, item.enc, total_rows, cols, cat.data(), qopts,
                           packed);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        r = writer.write_tensor(item.tid, packed.data(), packed.size());
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      }
      continue;
    }
    if (item.row_count > 0) {
      auto f32_res = sr.read_tensor_outer_slice_as_f32(t, item.scale, item.row_start,
                                                       item.row_count);
      if (!f32_res.ok()) return Result<PackReport>::Err(f32_res.error(), f32_res.message());
      auto& f32 = f32_res.value();
      apply_hf_deltanet_vhead_permutation(item.canonical_name, cfg, f32, item.row_count,
                                          t.shape[1]);
      if (item.enc.dtype == ArcjetDType::FP32) {
        r = writer.write_tensor(item.tid, f32.data(), f32.size() * 4);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      } else {
        std::vector<uint8_t> packed;
        r = quantize_dense(item.canonical_name, item.enc, item.row_count, t.shape[1], f32.data(),
                           qopts, packed);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        r = writer.write_tensor(item.tid, packed.data(), packed.size());
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      }
      continue;
    }
    if (is_expert_item(item)) {
      if (use_reuse) {
        r = reuse.copy(writer, item.tid);
      } else {
        auto qf = make_expert_quant(item.canonical_name);
        if (!qf.ok()) return Result<PackReport>::Err(qf.error(), qf.message());
        const uint32_t exp_threads = ldlq_store ? std::min<uint32_t>(qopts.threads, 4u)
                                                : qopts.threads;
        r = write_experts(writer, item.tid, t.shape[0], exp_threads, item_expert_loader(item),
                          qf.value());
      }
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      continue;
    }
    if (t.shape.size() == 3 && item.enc.dtype != ArcjetDType::FP32) {
      const uint64_t E = t.shape[0];
      const uint64_t rows = item.split_half >= 0 ? (t.shape[1] / 2) : t.shape[1];
      const uint64_t cols = t.shape[2];
      r = write_experts(writer, item.tid, E, qopts.threads, item_expert_loader(item),
                        plain_expert_quant(item.enc, rows, cols, qopts));
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      continue;
    }

    auto f32_res = sr.read_tensor_outer_slice_as_f32(
        t, item.scale, 0, t.shape.empty() ? 1 : t.shape[0]);
    if (!f32_res.ok()) return Result<PackReport>::Err(f32_res.error(), f32_res.message());
    auto& f32 = f32_res.value();

    // Apply safetensors-only folding rules (ADR-0002):
    // 1. 1.0f + w on hc_norm, QSA q_norm/k_norm, and ple.norm_*
    if (needs_one_plus_w_fold(item.canonical_name)) {
      for (float& v : f32) v += 1.0f;
    }
    // 2. ssm_a = -exp(A_log)
    if (ends_with(item.canonical_name, "ssm_a")) {
      for (float& v : f32) v = -std::exp(v);
    }
    // 3. HF -> runtime Gated DeltaNet v-head permutation across linear_attn.* / ssm_*.
    {
      const uint64_t rows = t.shape.empty() ? 0 : t.shape[0];
      const uint64_t cols = (t.shape.size() == 3) ? t.shape[2]
                                                  : (t.shape.size() >= 2 ? t.shape[1] : 1);
      apply_hf_deltanet_vhead_permutation(item.canonical_name, cfg, f32, rows, cols);
    }

    if (item.enc.dtype == ArcjetDType::FP32) {
      r = writer.write_tensor(item.tid, f32.data(), f32.size() * 4);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    } else {
      std::vector<uint8_t> packed;
      r = quantize_dense(item.canonical_name, item.enc, t.shape[0], t.shape[1], f32.data(), qopts,
                         packed);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      r = writer.write_tensor(item.tid, packed.data(), packed.size());
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    }
  }

  for (const auto& si : stacked_experts) {
    const QuantizeOptions qopts = make_quant_opts(opts, si.canonical_name, si.enc, imatrix_map);
    std::vector<uint8_t> packed_exp;
    if (!si.ar_specs.empty()) {
      for (size_t e = 0; e < si.ar_specs.size(); ++e) {
        r = unpack_autoround_matrix_to_w4_xe(sr, si.ar_specs[e], si.ar_zp_plane, packed_exp,
                                             nullptr);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        r = writer.write_tensor_chunk(si.tid, packed_exp.data(), packed_exp.size());
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      }
      r = writer.finish_tensor(si.tid);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      continue;
    }
    if (use_reuse) {
      r = reuse.copy(writer, si.tid);
    } else {
      auto qf = make_expert_quant(si.canonical_name);
      if (!qf.ok()) return Result<PackReport>::Err(qf.error(), qf.message());
      const uint32_t exp_threads = ldlq_store ? std::min<uint32_t>(qopts.threads, 4u)
                                              : qopts.threads;
      r = write_experts(writer, si.tid, si.expert_srcs.size(), exp_threads,
                        stacked_expert_loader(si), qf.value());
    }
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
  }

  if (ldlq_store) {
    log_out << "[arcjet-pack] Block-LDLQ applied to " << ldlq_dense_tensors
            << " dense tensor(s) and " << ldlq_expert_tensors
            << " routed expert tensor(s) (qronos=" << (opts.qronos ? "on" : "off")
            << ") from " << opts.hessian_dir << "\n";
  }

  r = writer.finalize();
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
  if (use_reuse) {
    r = reuse.check_copies(writer);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    log_out << "[arcjet-pack] reused " << reuse.copied() << " routed expert tensors from "
            << opts.reuse_pack_path << " (sampled experts re-quantized and matched)\n";
  }

  PackReport rep;
  rep.arcjet_path = arcjet_path.string();
  rep.arena_count = static_cast<uint32_t>(writer.arenas().size());
  rep.tensor_count = static_cast<uint32_t>(writer.tensors().size());
  // Close writer fd cleanly BEFORE post-pack verify and atomic rename.
  writer_ptr.reset();

  {
    auto sz = checked_file_size(tmp_arcjet_path);
    if (!sz.ok()) return Result<PackReport>::Err(sz.error(), sz.message());
    rep.arcjet_bytes = sz.value();
  }

  if (opts.verify_after_pack) {
    ArcjetReader rd;
    r = rd.open(tmp_arcjet_path.string());
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    r = rd.verify_payloads(true);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
  }

  {
    std::error_code ren_ec;
    fs::rename(tmp_arcjet_path, arcjet_path, ren_ec);
    if (ren_ec) {
      return Result<PackReport>::Err(ErrorCode::IO_ERROR,
                                     "failed to commit output .arcjet file: " + ren_ec.message());
    }
    tmp_guard.release();
  }

  if (opts.pack_engram && !engram_shards.empty()) {
    // Sort shard_0..shard_N by numeric shard suffix.
    auto extract_shard_num = [](const std::string& nm) -> uint64_t {
      const size_t pos = nm.rfind("shard_");
      if (pos == std::string::npos) return 0;
      return std::strtoull(nm.c_str() + pos + 6, nullptr, 10);
    };
    std::sort(engram_shards.begin(), engram_shards.end(),
              [&](const SafetensorsTensorInfo* a, const SafetensorsTensorInfo* b) {
                return extract_shard_num(a->name) < extract_shard_num(b->name);
              });
    uint64_t total_rows = 0;
    for (const auto* s : engram_shards) {
      if (s->shape.size() == 2 && s->shape[1] == Qwen4Config::ple_row_dim) {
        if (s->shape[0] > std::numeric_limits<uint64_t>::max() - total_rows) {
          return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                         "Engram shard total_rows overflow");
        }
        total_rows += s->shape[0];
      }
    }
    const ArcjetDType target_edtype =
        opts.engram_dtype_explicit ? opts.engram_dtype : ArcjetDType::W4_ROW128;
    ArcjetEngramHeader ehdr{};
    ehdr.row_dtype = static_cast<uint32_t>(target_edtype);
    ehdr.num_rows = total_rows;
    ehdr.row_dim = Qwen4Config::ple_row_dim;
    ehdr.row_byte_stride = engram_row_byte_stride(target_edtype);
    PleMetadata ple_meta = sr.ple_metadata();
    ple_meta.layer_id = cfg.ple_layer_id;
    fill_engram_header_ple(ehdr, ple_meta);

    EngramWriter ew;
    r = ew.open(engram_path.string(), ehdr);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

    constexpr uint64_t kChunkRows = 65536;
    std::vector<uint8_t> out_chunk;
    for (const auto* s : engram_shards) {
      if (s->shape.size() != 2 || s->shape[1] != Qwen4Config::ple_row_dim) continue;
      const uint64_t rows = s->shape[0];
      const SafetensorsTensorInfo* s_scale =
          (s->dtype == SafetensorsDType::F8_E4M3) ? find_engram_shard_scale_tensor(sr, s->name)
                                                  : nullptr;
      for (uint64_t off = 0; off < rows; off += kChunkRows) {
        const uint64_t take = std::min<uint64_t>(kChunkRows, rows - off);
        auto f32 = sr.read_tensor_outer_slice_as_f32(*s, s_scale, off, take);
        if (!f32.ok()) return Result<PackReport>::Err(f32.error(), f32.message());
        r = quantize_engram_rows_f32(target_edtype, take, f32.value().data(), out_chunk);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        r = ew.write_rows(out_chunk.data(), take);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      }
    }
    r = ew.finalize();
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    rep.engram_path = engram_path.string();
    {
      auto sz = checked_file_size(engram_path);
      if (!sz.ok()) return Result<PackReport>::Err(sz.error(), sz.message());
      rep.engram_bytes = sz.value();
    }
    if (opts.verify_after_pack) {
      EngramReader er;
      r = er.open(rep.engram_path);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      r = er.verify_data_sha256();
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    }
  }

  log_out << "[arcjet-pack] Packed safetensors -> " << rep.arcjet_path << "\n";
  rep.peak_rss_bytes = current_peak_rss_bytes();
  return Result<PackReport>::Ok(std::move(rep));
}

Result<PackReport> pack_from_arcjet(const PackOptions& opts, std::ostream& log_out) {
  ArcjetReader rd;
  auto r = rd.open(opts.input_path);
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

  namespace fs = std::filesystem;
  {
    std::error_code dir_ec;
    fs::create_directories(opts.output_dir, dir_ec);
    if (dir_ec) {
      return Result<PackReport>::Err(ErrorCode::IO_ERROR,
                                     "failed to create output directory: " + dir_ec.message());
    }
  }

  const std::string stem =
      opts.output_stem.empty()
          ? (fs::path(opts.input_path).stem().string() + "-locality")
          : opts.output_stem;
  const fs::path out_path = fs::path(opts.output_dir) / (stem + ".arcjet");
  {
    std::error_code ec1, ec2;
    const fs::path oc = fs::weakly_canonical(out_path, ec1);
    const fs::path ic = fs::weakly_canonical(fs::path(opts.input_path), ec2);
    if (ec1 || ec2) {
      return Result<PackReport>::Err(
          ErrorCode::IO_ERROR, "failed to canonicalize .arcjet paths: " + (ec1 ? ec1 : ec2).message());
    }
    if (oc == ic) {
      return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "refusing to overwrite input .arcjet in-place: " +
                                         out_path.string());
    }
  }

  const ArcjetModelConfig cfg = rd.config();
  const uint32_t flags = rd.header().flags | header_flags::kLocalityOrdered |
                         header_flags::kMoeExpertInterleaved;
  std::array<uint8_t, 32> src_fp{};
  std::memcpy(src_fp.data(), rd.header().source_sha256, 32);

  ArcjetWriter writer(opts.max_arena_bytes);
  r = writer.open(out_path.string(), cfg, flags, src_fp, rd.metadata_kv());
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

  const auto& src_tensors = rd.tensors();
  struct RepackItem {
    uint32_t src_tid = 0;
    uint32_t dst_tid = 0;
    PlannedTensorInput plan{};
  };
  std::vector<RepackItem> items;
  items.reserve(src_tensors.size());

  for (size_t i = 0; i < src_tensors.size(); ++i) {
    const auto& t = src_tensors[i];
    const std::string name(t.name, ::strnlen(t.name, sizeof(t.name)));
    uint8_t gk = 1;
    uint16_t lid = 0;
    uint16_t eord = 0;
    uint32_t igrp = 0;
    classify_tensor_group(name, cfg.num_hidden_layers, gk, lid, eord, igrp);

    PlannedTensorInput plan{};
    plan.name = name;
    plan.dtype = static_cast<ArcjetDType>(t.dtype);
    plan.layout = static_cast<ArcjetLayout>(t.layout);
    plan.ndim = t.ndim;
    plan.quant_group_size = t.quant_group_size;
    plan.shape = {t.shape[0], t.shape[1], t.shape[2], (t.ndim == 3) ? 0u : t.shape[3]};
    plan.byte_size = t.byte_size;
    plan.layer_idx = lid;
    plan.group_kind = gk;
    plan.exec_order = eord;
    plan.interleave_group = (t.ndim == 3) ? igrp : 0u;
    plan.tensor_flags = t.reserved;

    items.push_back({static_cast<uint32_t>(i), 0u, std::move(plan)});
  }

  // Canonical deterministic order matching ArcjetWriter::begin_arenas() so output directory order
  // and output file writes proceed strictly sequentially from Arena 0 through MTP Arena.
  std::stable_sort(items.begin(), items.end(), [](const RepackItem& a, const RepackItem& b) {
    const auto& pa = a.plan;
    const auto& pb = b.plan;
    if (pa.group_kind != pb.group_kind) return pa.group_kind < pb.group_kind;
    if (pa.layer_idx != pb.layer_idx) return pa.layer_idx < pb.layer_idx;
    if (pa.interleave_group != pb.interleave_group) {
      return pa.interleave_group < pb.interleave_group;
    }
    if (pa.exec_order != pb.exec_order) return pa.exec_order < pb.exec_order;
    return pa.name < pb.name;
  });

  for (auto& it : items) {
    auto tid_res = writer.add_tensor_plan(it.plan);
    if (!tid_res.ok()) return Result<PackReport>::Err(tid_res.error(), tid_res.message());
    it.dst_tid = tid_res.value();
  }

  r = writer.begin_arenas();
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

  constexpr size_t kChunkBytes = 16ULL * 1024 * 1024;
  constexpr uint64_t kExpertBatch = 32;  // ~54 MiB across [gate, up, down] for Qwen4 W4_XE
  std::vector<uint8_t> buf;
  std::vector<std::vector<uint8_t>> batch_bufs;

  for (size_t i = 0; i < items.size();) {
    const auto& it0 = items[i];
    if (it0.plan.interleave_group > 0) {
      size_t j = i;
      while (j < items.size() && items[j].plan.group_kind == it0.plan.group_kind &&
             items[j].plan.layer_idx == it0.plan.layer_idx &&
             items[j].plan.interleave_group == it0.plan.interleave_group) {
        ++j;
      }
      const uint64_t E = it0.plan.shape[0];
      bool valid_group = (j - i >= 2) && (it0.plan.ndim == 3) && (E > 0);
      if (valid_group) {
        for (size_t k = i; k < j; ++k) {
          if (items[k].plan.ndim != 3 || items[k].plan.shape[0] != E ||
              (items[k].plan.byte_size % E) != 0) {
            valid_group = false;
            break;
          }
        }
      }
      if (valid_group) {
        const size_t n_sub = j - i;
        batch_bufs.resize(n_sub);
        for (uint64_t e0 = 0; e0 < E; e0 += kExpertBatch) {
          const uint64_t take = std::min<uint64_t>(kExpertBatch, E - e0);
          for (size_t m = 0; m < n_sub; ++m) {
            const uint64_t eb = items[i + m].plan.byte_size / E;
            batch_bufs[m].resize(static_cast<size_t>(take * eb));
            r = rd.read_tensor_slice(items[i + m].src_tid, e0 * eb, batch_bufs[m].data(),
                                     batch_bufs[m].size());
            if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
          }
          for (uint64_t b = 0; b < take; ++b) {
            for (size_t m = 0; m < n_sub; ++m) {
              const uint64_t eb = items[i + m].plan.byte_size / E;
              r = writer.write_tensor_chunk(items[i + m].dst_tid, batch_bufs[m].data() + b * eb,
                                            static_cast<size_t>(eb));
              if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
            }
          }
        }
        for (size_t m = 0; m < n_sub; ++m) {
          r = writer.finish_tensor(items[i + m].dst_tid);
          if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        }
        i = j;
        continue;
      }
    }

    const auto& st = src_tensors[it0.src_tid];
    if (st.ndim == 3 && st.shape[0] > 0 && (st.byte_size % st.shape[0]) == 0) {
      const uint64_t E = st.shape[0];
      const uint64_t exp_bytes = st.byte_size / E;
      buf.resize(static_cast<size_t>(exp_bytes));
      for (uint64_t e = 0; e < E; ++e) {
        r = rd.read_tensor_slice(it0.src_tid, e * exp_bytes, buf.data(), buf.size());
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        r = writer.write_tensor_chunk(it0.dst_tid, buf.data(), buf.size());
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      }
      r = writer.finish_tensor(it0.dst_tid);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    } else {
      uint64_t off = 0;
      while (off < st.byte_size) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(st.byte_size - off, kChunkBytes));
        buf.resize(take);
        r = rd.read_tensor_slice(it0.src_tid, off, buf.data(), take);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        r = writer.write_tensor_chunk(it0.dst_tid, buf.data(), take);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        off += take;
      }
      r = writer.finish_tensor(it0.dst_tid);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    }
    ++i;
  }

  r = writer.finalize();
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

  PackReport rep;
  rep.arcjet_path = out_path.string();
  rep.arena_count = static_cast<uint32_t>(writer.arenas().size());
  rep.tensor_count = static_cast<uint32_t>(writer.tensors().size());
  {
    auto sz = checked_file_size(out_path);
    if (!sz.ok()) return Result<PackReport>::Err(sz.error(), sz.message());
    rep.arcjet_bytes = sz.value();
  }

  log_out << "[arcjet-pack] Losslessly repacked locality container -> " << rep.arcjet_path << " ("
          << rep.arena_count << " arena(s), " << rep.tensor_count << " tensor(s), "
          << rep.arcjet_bytes << " bytes)\n";

  if (opts.verify_after_pack) {
    ArcjetReader verify_rd;
    r = verify_rd.open(rep.arcjet_path);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    r = verify_rd.verify_payloads(true);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    log_out << "[arcjet-pack] Verified repacked .arcjet CRC32C & SHA-256 PASS\n";
  }

  rep.peak_rss_bytes = current_peak_rss_bytes();
  return Result<PackReport>::Ok(std::move(rep));
}

}  // namespace

void permute_deltanet_vheads(const std::string& canonical_name, const ArcjetModelConfig& cfg,
                             std::vector<float>& f32, uint64_t rows, uint64_t cols) {
  apply_hf_deltanet_vhead_permutation(canonical_name, cfg, f32, rows, cols);
}

Result<PackReport> pack_checkpoint(const PackOptions& opts, std::ostream& log_out) {
  if ((opts.hc_w4_mse || opts.hc_w4_sym) && opts.fp16_router_hc) {
    return Result<PackReport>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "--hc-w4-mse cannot be combined with --fp16-router-hc (use --fp16-router --hc-w4-mse)");
  }
  if (opts.ssm_norm_smooth_shared && opts.untie_ssm_norm) {
    return Result<PackReport>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "--ssm-norm-smooth-shared and --untie-ssm-norm are mutually exclusive");
  }
  if (opts.ldlq && opts.hessian_dir.empty()) {
    return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "--ldlq / --qronos requires --hessian <dir>");
  }
  if (!opts.ldlq && !opts.hessian_dir.empty()) {
    return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "--hessian <dir> requires --ldlq (or --qronos)");
  }
  const bool safetensors =
      !ends_with(opts.input_path, ".arcjet") && is_safetensors_checkpoint(opts.input_path);
  if (!safetensors && (!opts.dtype_overrides.empty() || !opts.reuse_pack_path.empty() ||
                       opts.split_qkvz || opts.shexp_smooth || opts.ssm_norm_smooth_shared ||
                       opts.untie_ssm_norm || opts.ldlq || !opts.hessian_dir.empty())) {
    return Result<PackReport>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "--dtype-override / --reuse-pack / --split-qkvz / --shexp-smooth / --ssm-norm-* / --ldlq "
        "require the original safetensors checkpoint as input "
        "(quantizing an already quantized file would stack two losses)");
  }
  if (ends_with(opts.input_path, ".arcjet")) {
    return pack_from_arcjet(opts, log_out);
  }
  if (safetensors) {
    return pack_from_safetensors(opts, log_out);
  }
  return pack_from_gguf(opts, log_out);
}

namespace {

bool is_mtp_arena(const ArcjetArenaDesc& a, uint32_t num_hidden_layers) noexcept {
  return a.arena_id > 0 && a.layer_start >= num_hidden_layers;
}

bool is_mtp_tensor_name(const std::string& name, uint32_t num_hidden_layers) noexcept {
  const std::string mpfx = "blk." + std::to_string(num_hidden_layers) + ".";
  return starts_with(name, mpfx) || contains(name, ".nextn.");
}

Result<void> write_all_fp(std::FILE* fp, const void* data, size_t bytes) {
  if (bytes == 0) return Result<void>::Ok();
  if (std::fwrite(data, 1, bytes, fp) != bytes) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "fwrite failed while writing patched .arcjet");
  }
  return Result<void>::Ok();
}

Result<void> write_zeros_fp(std::FILE* fp, uint64_t bytes) {
  if (bytes == 0) return Result<void>::Ok();
  std::vector<uint8_t> z(static_cast<size_t>(std::min<uint64_t>(bytes, 4ULL * 1024 * 1024)), 0);
  uint64_t rem = bytes;
  while (rem > 0) {
    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, z.size()));
    auto r = write_all_fp(fp, z.data(), chunk);
    if (!r.ok()) return r;
    rem -= chunk;
  }
  return Result<void>::Ok();
}

}  // namespace

namespace {

struct MtpSourceTensorDesc {
  std::string name;
  uint8_t ndim = 0;
  std::array<uint64_t, 4> shape{};
  bool is_experts_3d = false;
};

class MtpHeadSource {
 public:
  MtpHeadSource() = default;
  MtpHeadSource(const MtpHeadSource&) = delete;
  MtpHeadSource& operator=(const MtpHeadSource&) = delete;

  Result<void> open(const std::string& path,
                    const std::string& manifest_path,
                    uint32_t L,
                    const ArcjetModelConfig& base_cfg,
                    const std::unordered_map<std::string, ArcjetTensorDesc>& existing_mtp_desc) {
    namespace fs = std::filesystem;
    path_ = path;
    L_ = L;
    if (is_safetensors_checkpoint(path)) {
      kind_ = Kind::SAFETENSORS;
      return open_safetensors(path, base_cfg);
    }
    bool gguf_like = ends_with(path, ".gguf") || ends_with(path, ".GGUF");
    std::error_code ec;
    if (!gguf_like) {
      const bool is_dir = fs::is_directory(path, ec);
      if (ec) {
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "failed to inspect MTP source path: " + ec.message());
      }
      if (is_dir) {
        for (const auto& e : fs::directory_iterator(path, ec)) {
          if (ec) break;
          std::error_code file_ec;
          if (e.is_regular_file(file_ec) && !file_ec &&
              ends_with(e.path().filename().string(), ".gguf")) {
            gguf_like = true;
            break;
          }
        }
        if (ec) {
          return Result<void>::Err(ErrorCode::IO_ERROR,
                                   "failed scanning MTP source directory: " + ec.message());
        }
      }
    }
    if (gguf_like) {
      kind_ = Kind::GGUF;
      return open_gguf(path);
    }
    kind_ = Kind::TALUS;
    return open_talus(path, manifest_path, existing_mtp_desc);
  }

  const std::vector<MtpSourceTensorDesc>& descriptors() const noexcept { return descs_; }

  Result<std::vector<float>> read_dense_f32(const std::string& name) {
    auto it = entries_.find(name);
    if (it == entries_.end()) {
      return Result<std::vector<float>>::Err(ErrorCode::INVALID_ARGUMENT,
                                             "MTP source tensor not found: " + name);
    }
    const Entry& e = it->second;
    switch (e.kind) {
      case EntryKind::ST_SIMPLE:
      case EntryKind::ST_GATE_UP:
      case EntryKind::ST_PER_EXPERT:
      case EntryKind::ST_3D_EXPERT:
      case EntryKind::ST_CONCAT_FC:
      case EntryKind::ST_ROW_SLICE:
        return read_safetensors_dense(name, e);
      case EntryKind::GGUF_SIMPLE:
      case EntryKind::GGUF_EXPERT:
        return read_gguf_dense(name, e);
      case EntryKind::TALUS_SIMPLE:
      case EntryKind::TALUS_CONCAT:
      case EntryKind::TALUS_ROW_SLICE:
        return read_talus_dense(name, e);
    }
    return Result<std::vector<float>>::Err(ErrorCode::INTERNAL_ERROR, "bad MTP source entry");
  }

  Result<std::vector<float>> read_expert_f32(const std::string& name, uint64_t e) {
    auto it = entries_.find(name);
    if (it == entries_.end()) {
      return Result<std::vector<float>>::Err(ErrorCode::INVALID_ARGUMENT,
                                             "MTP source expert tensor not found: " + name);
    }
    const Entry& en = it->second;
    if (en.kind == EntryKind::ST_PER_EXPERT) {
      if (e >= en.exp_srcs.size() || en.exp_srcs[static_cast<size_t>(e)] == nullptr) {
        return Result<std::vector<float>>::Err(ErrorCode::INVALID_ARGUMENT,
                                               "expert index out of range for " + name);
      }
      const auto* info = en.exp_srcs[static_cast<size_t>(e)];
      const auto* sc = en.exp_scales[static_cast<size_t>(e)];
      return sr_.read_tensor_outer_slice_as_f32(*info, sc, 0, info->shape.empty() ? 1 : info->shape[0]);
    }
    if (en.kind == EntryKind::ST_3D_EXPERT) {
      auto res = sr_.read_tensor_outer_slice_as_f32(*en.info, en.scale, e, 1);
      if (!res.ok()) return res;
      if (res.value().size() != en.rows * en.cols) {
        return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                               "3D expert slice size mismatch for " + name);
      }
      return res;
    }
    if (en.kind == EntryKind::ST_GATE_UP) {
      auto res = sr_.read_tensor_outer_slice_as_f32(*en.info, en.scale, e, 1);
      if (!res.ok()) return Result<std::vector<float>>::Err(res.error(), res.message());
      const uint64_t slice = en.rows * en.cols;
      std::vector<float> out(static_cast<size_t>(slice));
      const size_t off = static_cast<size_t>(en.split_half < 0 ? 0 : en.split_half) *
                         static_cast<size_t>(slice);
      if (res.value().size() < off + slice) {
        return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                               "gate_up_proj expert slice too small");
      }
      std::memcpy(out.data(), res.value().data() + off, out.size() * sizeof(float));
      return Result<std::vector<float>>::Ok(std::move(out));
    }
    if (en.kind == EntryKind::GGUF_EXPERT) {
      const auto* gt = en.ginfo;
      const uint64_t E = gt->row_major_shape[0];
      if (E == 0 || (gt->byte_size % E) != 0) {
        return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                               "bad GGUF expert tensor size for " + name);
      }
      const uint64_t rows = gt->row_major_shape[1];
      const uint64_t cols = gt->row_major_shape[2];
      const uint64_t exp_raw = gt->byte_size / E;
      std::vector<uint8_t> raw(static_cast<size_t>(exp_raw));
      auto rr = gr_.read_tensor_bytes(*gt, e * exp_raw, raw.data(), raw.size());
      if (!rr.ok()) return Result<std::vector<float>>::Err(rr.error(), rr.message());
      std::vector<float> out(static_cast<size_t>(rows * cols));
      if (!out.empty()) dequant_ggml_row_f32(gt->type, raw.data(), rows * cols, out.data());
      return Result<std::vector<float>>::Ok(std::move(out));
    }
    return Result<std::vector<float>>::Err(ErrorCode::UNSUPPORTED,
                                           "source has no 3D routed experts for " + name);
  }

 private:
  enum class Kind { SAFETENSORS, GGUF, TALUS };
  enum class EntryKind {
    ST_SIMPLE,
    ST_CONCAT_FC,
    ST_ROW_SLICE,
    ST_PER_EXPERT,
    ST_3D_EXPERT,
    ST_GATE_UP,
    GGUF_SIMPLE,
    GGUF_EXPERT,
    TALUS_SIMPLE,
    TALUS_CONCAT,
    TALUS_ROW_SLICE,
  };
  struct Entry {
    EntryKind kind = EntryKind::ST_SIMPLE;
    const SafetensorsTensorInfo* info = nullptr;
    const SafetensorsTensorInfo* scale = nullptr;
    const SafetensorsTensorInfo* aux = nullptr;
    const SafetensorsTensorInfo* aux_scale = nullptr;
    const GgufTensorInfo* ginfo = nullptr;
    const TalusDenseTensorLayout* talus = nullptr;
    const TalusDenseTensorLayout* talus_aux = nullptr;
    uint64_t rows = 0;
    uint64_t cols = 0;
    uint64_t row_start = 0;
    uint64_t row_count = 0;
    bool fold = false;
    int split_half = -1;
    std::vector<const SafetensorsTensorInfo*> exp_srcs;
    std::vector<const SafetensorsTensorInfo*> exp_scales;
  };

  void add_desc(const MtpSourceTensorDesc& d, const Entry& e) {
    descs_.push_back(d);
    entries_[d.name] = e;
  }

  Result<void> open_safetensors(const std::string& path, const ArcjetModelConfig& base_cfg) {
    auto r = sr_.open(path);
    if (!r.ok()) return r;
    namespace fs = std::filesystem;
    const fs::path src_p(path);
    std::error_code ec;
    const bool src_is_dir = fs::is_directory(src_p, ec);
    if (ec) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "failed to inspect MTP safetensors path: " + ec.message());
    }
    const fs::path cfg_dir = src_is_dir ? src_p : src_p.parent_path();
    const fs::path cfg_path = cfg_dir / "config.json";
    ec.clear();
    const bool has_cfg = fs::exists(cfg_path, ec);
    if (ec) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "failed to stat MTP config.json: " + ec.message());
    }
    if (has_cfg) {
      std::ifstream cfs(cfg_path);
      const std::string cfg_txt((std::istreambuf_iterator<char>(cfs)),
                                std::istreambuf_iterator<char>());
      auto has_key = [&](const char* k) -> bool {
        return cfg_txt.find(std::string("\"") + k + "\"") != std::string::npos;
      };
      const auto& scfg = sr_.model_config();
      if ((has_key("num_hidden_layers") && scfg.num_hidden_layers != base_cfg.num_hidden_layers) ||
          (has_key("hidden_size") && scfg.hidden_size != base_cfg.hidden_size) ||
          (has_key("vocab_size") && scfg.vocab_size != base_cfg.vocab_size) ||
          (has_key("num_experts") && scfg.num_experts != base_cfg.num_experts) ||
          (has_key("moe_intermediate_size") &&
           scfg.moe_intermediate_size != base_cfg.moe_intermediate_size) ||
          (has_key("shared_expert_intermediate_size") &&
           scfg.shared_expert_intermediate_size != base_cfg.shared_expert_intermediate_size) ||
          (has_key("num_attention_heads") &&
           scfg.qsa_num_attention_heads != base_cfg.qsa_num_attention_heads) ||
          (has_key("num_key_value_heads") &&
           scfg.qsa_num_kv_heads != base_cfg.qsa_num_kv_heads) ||
          (has_key("head_dim") && scfg.qsa_head_dim != base_cfg.qsa_head_dim) ||
          (has_key("hc_count") && scfg.hc_count != base_cfg.hc_count) ||
          (has_key("hc_lowrank") && scfg.hc_lowrank != base_cfg.hc_lowrank)) {
        return Result<void>::Err(
            ErrorCode::INVALID_ARGUMENT,
            "MTP safetensors config.json dimensions do not match existing .arcjet");
      }
    }

    std::map<std::string, std::map<uint32_t, const SafetensorsTensorInfo*>> per_expert_groups;
    for (const auto& t : sr_.tensors()) {
      if (contains(t.name, "ple_embedding.")) continue;
      if (is_st_scale_tensor_name(t.name)) continue;
      if (is_autoround_sidecar_suffix(t.name)) continue;
      {
        uint32_t lid = 0, eid = 0;
        std::string exps_sub;
        if (parse_per_expert_st_name(t.name, L_, lid, eid, exps_sub)) {
          if (lid == L_) {
            per_expert_groups["blk." + std::to_string(L_) + "." + exps_sub][eid] = &t;
          }
          continue;
        }
      }
      if (starts_with(t.name, "mtp.") && t.shape.size() == 3) {
        std::string rest = t.name.substr(4);
        if (starts_with(rest, "layers.0.")) rest = rest.substr(9);
        const std::string exp_pfx = "mlp.experts.";
        if (starts_with(rest, exp_pfx)) {
          const std::string proj = rest.substr(exp_pfx.size());
          std::string csub;
          if (proj == "gate_proj" || proj == "gate_proj.weight") {
            csub = "ffn_gate_exps.weight";
          } else if (proj == "up_proj" || proj == "up_proj.weight") {
            csub = "ffn_up_exps.weight";
          } else if (proj == "down_proj" || proj == "down_proj.weight") {
            csub = "ffn_down_exps.weight";
          }
          if (!csub.empty()) {
            const std::string cname = "blk." + std::to_string(L_) + "." + csub;
            MtpSourceTensorDesc d;
            d.name = cname;
            d.ndim = 3;
            d.shape = {t.shape[0], t.shape[1], t.shape[2], 0};
            d.is_experts_3d = true;
            Entry e;
            e.kind = EntryKind::ST_3D_EXPERT;
            e.info = &t;
            e.scale = (t.dtype == SafetensorsDType::F8_E4M3)
                          ? find_st_scale_tensor(sr_, t.name)
                          : nullptr;
            e.rows = t.shape[1];
            e.cols = t.shape[2];
            add_desc(d, e);
            continue;
          }
        }
      }
      if ((ends_with(t.name, "mlp.experts.gate_up_proj") ||
           ends_with(t.name, "mlp.experts.gate_up_proj.weight")) &&
          starts_with(t.name, "mtp.")) {
        if (t.shape.size() != 3 || (t.shape[1] % 2) != 0) {
          return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "invalid MTP gate_up_proj shape: " + t.name);
        }
        const uint64_t E = t.shape[0];
        const uint64_t N = t.shape[1] / 2;
        const uint64_t K = t.shape[2];
        const auto* sc = (t.dtype == SafetensorsDType::F8_E4M3) ? find_st_scale_tensor(sr_, t.name)
                                                                 : nullptr;
        for (int half = 0; half < 2; ++half) {
          const std::string cname =
              "blk." + std::to_string(L_) + "." +
              (half == 0 ? "ffn_gate_exps.weight" : "ffn_up_exps.weight");
          MtpSourceTensorDesc d;
          d.name = cname;
          d.ndim = 3;
          d.shape = {E, N, K, 0};
          d.is_experts_3d = true;
          Entry e;
          e.kind = EntryKind::ST_GATE_UP;
          e.info = &t;
          e.scale = sc;
          e.rows = N;
          e.cols = K;
          e.split_half = half;
          add_desc(d, e);
        }
        continue;
      }
      {
        std::string qc, kc;
        if (parse_fused_index_qk_name(t.name, L_, qc, kc)) {
          if (t.shape.size() != 2) {
            return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                     "unexpected index_qk_proj shape: " + t.name);
          }
          const uint64_t total = t.shape[0];
          const uint64_t pref = Qwen4Config::indexer_n_heads * Qwen4Config::indexer_head_dim;
          uint64_t q_rows = 0;
          if (total > Qwen4Config::indexer_head_dim) {
            q_rows = std::min<uint64_t>(pref, total - Qwen4Config::indexer_head_dim);
          } else {
            q_rows = total / 2;
          }
          if (q_rows == 0 || q_rows >= total) {
            return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                     "cannot split index_qk_proj rows: " + t.name);
          }
          const uint64_t k_rows = total - q_rows;
          const auto* sc = (t.dtype == SafetensorsDType::F8_E4M3) ? find_st_scale_tensor(sr_, t.name)
                                                                   : nullptr;
          for (int half = 0; half < 2; ++half) {
            const std::string& cname = half == 0 ? qc : kc;
            const uint64_t rc = half == 0 ? q_rows : k_rows;
            MtpSourceTensorDesc d;
            d.name = cname;
            d.ndim = 2;
            d.shape = {rc, t.shape[1], 0, 0};
            Entry e;
            e.kind = EntryKind::ST_ROW_SLICE;
            e.info = &t;
            e.scale = sc;
            e.rows = rc;
            e.cols = t.shape[1];
            e.row_start = half == 0 ? 0 : q_rows;
            e.row_count = rc;
            add_desc(d, e);
          }
          continue;
        }
      }
      if (ends_with(t.name, "fc_embedding.weight") || ends_with(t.name, "fc_hidden.weight")) {
        if (contains(t.name, "mtp.")) {
          const std::string base = ends_with(t.name, "fc_embedding.weight")
                                       ? t.name.substr(0, t.name.size() - std::strlen("fc_embedding.weight"))
                                       : t.name.substr(0, t.name.size() - std::strlen("fc_hidden.weight"));
          const auto* emb = sr_.find_tensor(base + "fc_embedding.weight");
          const auto* hid = sr_.find_tensor(base + "fc_hidden.weight");
          if (emb == nullptr || hid == nullptr) {
            return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                     "missing paired fc_embedding/fc_hidden tensors");
          }
          const std::string cname = "blk." + std::to_string(L_) + ".nextn.eh_proj.weight";
          if (entries_.find(cname) == entries_.end()) {
            if (emb->shape.size() != 2 || hid->shape.size() != 2 ||
                emb->shape[0] != hid->shape[0]) {
              return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "invalid fc_embedding/fc_hidden shapes");
            }
            MtpSourceTensorDesc d;
            d.name = cname;
            d.ndim = 2;
            d.shape = {emb->shape[0], emb->shape[1] + hid->shape[1], 0, 0};
            Entry e;
            e.kind = EntryKind::ST_CONCAT_FC;
            e.info = emb;
            e.aux = hid;
            e.scale = (emb->dtype == SafetensorsDType::F8_E4M3) ? find_st_scale_tensor(sr_, emb->name)
                                                                 : nullptr;
            e.aux_scale = (hid->dtype == SafetensorsDType::F8_E4M3)
                              ? find_st_scale_tensor(sr_, hid->name)
                              : nullptr;
            e.rows = emb->shape[0];
            e.cols = emb->shape[1] + hid->shape[1];
            add_desc(d, e);
          }
          continue;
        }
      }
      const std::string cname = canonicalize_safetensors_name(t.name, L_);
      if (cname.empty() || !is_mtp_tensor_name(cname, L_)) continue;
      if (cname.size() >= sizeof(ArcjetTensorDesc::name)) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "MTP tensor name too long: " + cname);
      }
      const bool squeeze_shexp =
          ends_with(cname, "ffn_gate_inp_shexp.weight") && t.shape.size() == 2 && t.shape[0] == 1;
      const uint8_t ndim = squeeze_shexp ? 1u : static_cast<uint8_t>(t.shape.size());
      MtpSourceTensorDesc d;
      d.name = cname;
      d.ndim = ndim;
      if (squeeze_shexp) {
        d.shape[0] = t.shape[1];
      } else {
        for (uint8_t k = 0; k < ndim && k < 4; ++k) d.shape[k] = t.shape[k];
      }
      Entry e;
      e.kind = EntryKind::ST_SIMPLE;
      e.info = &t;
      e.scale = (t.dtype == SafetensorsDType::F8_E4M3) ? find_st_scale_tensor(sr_, t.name) : nullptr;
      e.fold = needs_one_plus_w_fold(cname);
      e.rows = d.shape[0];
      e.cols = ndim >= 2 ? d.shape[1] : d.shape[0];
      add_desc(d, e);
    }

    for (const auto& [cname, emap] : per_expert_groups) {
      if (emap.empty()) continue;
      const uint64_t E = emap.size();
      const auto* first_t = emap.begin()->second;
      if (first_t->shape.size() != 2) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "expected 2D per-expert MTP tensor for " + cname);
      }
      const uint64_t rows = first_t->shape[0];
      const uint64_t cols = first_t->shape[1];
      MtpSourceTensorDesc d;
      d.name = cname;
      d.ndim = 3;
      d.shape = {E, rows, cols, 0};
      d.is_experts_3d = true;
      Entry e;
      e.kind = EntryKind::ST_PER_EXPERT;
      e.rows = rows;
      e.cols = cols;
      e.exp_srcs.resize(static_cast<size_t>(E), nullptr);
      e.exp_scales.resize(static_cast<size_t>(E), nullptr);
      for (uint64_t ei = 0; ei < E; ++ei) {
        auto it = emap.find(static_cast<uint32_t>(ei));
        if (it == emap.end()) {
          return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "missing expert index " + std::to_string(ei) + " for " + cname);
        }
        const auto* et = it->second;
        if (et->shape.size() != 2 || et->shape[0] != rows || et->shape[1] != cols) {
          return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "mismatched per-expert MTP shape for " + et->name);
        }
        e.exp_srcs[static_cast<size_t>(ei)] = et;
        if (et->dtype == SafetensorsDType::F8_E4M3) {
          e.exp_scales[static_cast<size_t>(ei)] = find_st_scale_tensor(sr_, et->name);
        }
      }
      add_desc(d, e);
    }
    return Result<void>::Ok();
  }

  Result<std::vector<float>> read_safetensors_dense(const std::string& name, const Entry& e) {
    if (e.kind == EntryKind::ST_CONCAT_FC) {
      auto a = sr_.read_tensor_outer_slice_as_f32(*e.info, e.scale, 0, e.info->shape[0]);
      if (!a.ok()) return a;
      auto b = sr_.read_tensor_outer_slice_as_f32(*e.aux, e.aux_scale, 0, e.aux->shape[0]);
      if (!b.ok()) return b;
      const uint64_t rows = e.rows;
      const uint64_t ca = e.info->shape[1];
      const uint64_t cb = e.aux->shape[1];
      std::vector<float> out(static_cast<size_t>(rows * (ca + cb)));
      for (uint64_t r = 0; r < rows; ++r) {
        std::memcpy(out.data() + r * (ca + cb), a.value().data() + r * ca,
                    static_cast<size_t>(ca) * sizeof(float));
        std::memcpy(out.data() + r * (ca + cb) + ca, b.value().data() + r * cb,
                    static_cast<size_t>(cb) * sizeof(float));
      }
      return Result<std::vector<float>>::Ok(std::move(out));
    }
    if (e.kind == EntryKind::ST_ROW_SLICE) {
      return sr_.read_tensor_outer_slice_as_f32(*e.info, e.scale, e.row_start, e.row_count);
    }
    if (e.kind == EntryKind::ST_PER_EXPERT || e.kind == EntryKind::ST_3D_EXPERT ||
        e.kind == EntryKind::ST_GATE_UP) {
      return Result<std::vector<float>>::Err(ErrorCode::INVALID_ARGUMENT,
                                             "expected 3D expert read for " + name);
    }
    const uint64_t outer = e.info->shape.empty() ? 1 : e.info->shape[0];
    auto res = sr_.read_tensor_outer_slice_as_f32(*e.info, e.scale, 0, outer);
    if (!res.ok()) return res;
    if (e.fold) {
      for (float& v : res.value()) v += 1.0f;
    }
    return res;
  }

  Result<void> open_gguf(const std::string& path) {
    auto r = gr_.open(path);
    if (!r.ok()) return r;
    for (const auto& t : gr_.tensors()) {
      if (!is_mtp_tensor_name(t.name, L_)) continue;
      MtpSourceTensorDesc d;
      d.name = t.name;
      d.ndim = t.ndim;
      d.shape = t.row_major_shape;
      d.is_experts_3d = (t.ndim == 3);
      Entry e;
      e.kind = d.is_experts_3d ? EntryKind::GGUF_EXPERT : EntryKind::GGUF_SIMPLE;
      e.ginfo = &t;
      e.rows = d.shape[0];
      e.cols = t.ndim >= 2 ? d.shape[1] : d.shape[0];
      add_desc(d, e);
    }
    return Result<void>::Ok();
  }

  Result<std::vector<float>> read_gguf_dense(const std::string& name, const Entry& e) {
    if (e.kind == EntryKind::GGUF_EXPERT) {
      return Result<std::vector<float>>::Err(ErrorCode::INVALID_ARGUMENT,
                                             "expected expert read for " + name);
    }
    const auto* t = e.ginfo;
    uint64_t elems = 1;
    for (uint8_t k = 0; k < t->ndim && k < 4; ++k) elems *= t->row_major_shape[k];
    std::vector<uint8_t> raw(static_cast<size_t>(t->byte_size));
    auto r = gr_.read_tensor_bytes(*t, 0, raw.data(), raw.size());
    if (!r.ok()) return Result<std::vector<float>>::Err(r.error(), r.message());
    std::vector<float> out(static_cast<size_t>(elems));
    if (elems > 0) dequant_ggml_row_f32(t->type, raw.data(), elems, out.data());
    return Result<std::vector<float>>::Ok(std::move(out));
  }

  Result<void> open_talus(
      const std::string& path,
      const std::string& manifest_path,
      const std::unordered_map<std::string, ArcjetTensorDesc>& existing_mtp_desc) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string bin_path;
    std::string manifest_file;
    bool use_builtin = false;
    const fs::path p(path);
    ec.clear();
    const bool path_is_dir = fs::is_directory(p, ec);
    if (ec) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "failed to inspect Talus source path: " + ec.message());
    }
    if (path_is_dir) {
      bin_path = (p / "dense.bin").string();
      if (!manifest_path.empty()) {
        manifest_file = manifest_path;
      } else {
        ec.clear();
        const bool has_dense_txt = fs::exists(p / "dense.txt", ec);
        if (ec) {
          return Result<void>::Err(ErrorCode::IO_ERROR,
                                   "failed to stat Talus dense.txt: " + ec.message());
        }
        if (has_dense_txt) manifest_file = (p / "dense.txt").string();
      }
    } else {
      bin_path = path;
      if (!manifest_path.empty()) {
        manifest_file = manifest_path;
      } else {
        const fs::path sib =
            (p.filename() == "dense.bin") ? (p.parent_path() / "dense.txt")
                                          : (p.parent_path() / (p.stem().string() + ".txt"));
        ec.clear();
        const bool has_sib = fs::exists(sib, ec);
        if (ec) {
          return Result<void>::Err(ErrorCode::IO_ERROR,
                                   "failed to stat Talus manifest sibling: " + ec.message());
        }
        if (has_sib) manifest_file = sib.string();
      }
    }
    ec.clear();
    const bool bin_exists = fs::exists(bin_path, ec);
    if (ec) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "failed to stat Talus dense.bin: " + ec.message());
    }
    if (!bin_exists) {
      return Result<void>::Err(ErrorCode::IO_ERROR, "Talus dense.bin not found: " + bin_path);
    }
    const uint64_t bin_size = fs::file_size(bin_path, ec);
    if (ec) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "failed to size Talus dense.bin: " + ec.message());
    }
    if (manifest_file.empty()) {
      if (bin_size == talus_qwen4_draft_head_bytes()) {
        use_builtin = true;
      } else {
        return Result<void>::Err(
            ErrorCode::INVALID_ARGUMENT,
            "Talus dense.bin requires dense.txt manifest (or exact 69,106,688-byte draft head): " +
                bin_path);
      }
    }
    if (use_builtin) {
      talus_entries_ = talus_qwen4_draft_head_layout();
    } else {
      std::ifstream mf(manifest_file);
      if (!mf) {
        return Result<void>::Err(ErrorCode::IO_ERROR,
                                 "failed to open Talus manifest: " + manifest_file);
      }
      const std::string text((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
      auto pr = parse_talus_dense_manifest(text, bin_size);
      if (!pr.ok()) return Result<void>::Err(pr.error(), pr.message());
      talus_entries_ = std::move(pr.value());
    }
    talus_bin_ = bin_path;

    const TalusDenseTensorLayout* emb = nullptr;
    const TalusDenseTensorLayout* hid = nullptr;
    const TalusDenseTensorLayout* qk = nullptr;
    for (const auto& e : talus_entries_) {
      if (e.name == "fc_embedding.weight") emb = &e;
      else if (e.name == "fc_hidden.weight") hid = &e;
      else if (e.name == "self_attn.indexer.index_qk_proj.weight") qk = &e;
    }
    auto talus_add = [&](const std::string& cname,
                         const TalusDenseTensorLayout* main,
                         const TalusDenseTensorLayout* aux_entry,
                         EntryKind ek) -> Result<void> {
      if (cname.size() >= sizeof(ArcjetTensorDesc::name)) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "Talus tensor name too long: " + cname);
      }
      MtpSourceTensorDesc d;
      d.name = cname;
      Entry en;
      en.kind = ek;
      en.talus = main;
      en.talus_aux = aux_entry;
      if (ek == EntryKind::TALUS_CONCAT) {
        d.ndim = 2;
        d.shape = {main->rows, main->cols + aux_entry->cols, 0, 0};
        en.rows = main->rows;
        en.cols = main->cols + aux_entry->cols;
      } else {
        if (main->rows == 1) {
          d.ndim = 1;
          d.shape = {main->cols, 0, 0, 0};
        } else {
          d.ndim = 2;
          d.shape = {main->rows, main->cols, 0, 0};
        }
        en.rows = main->rows;
        en.cols = main->cols;
      }
      add_desc(d, en);
      return Result<void>::Ok();
    };

    auto map_runtime = [&](const std::string& name, std::string& cname) -> bool {
      const std::string pfx = "blk." + std::to_string(L_) + ".";
      if (name == "hyper_connection_mixer.hc_norm.weight") { cname = pfx + "nextn.hc_head_norm.weight"; return true; }
      if (name == "hyper_connection_mixer.input_mix_weight_down.weight") { cname = pfx + "nextn.hc_head_down.weight"; return true; }
      if (name == "hyper_connection_mixer.input_mix_weight_up.weight") { cname = pfx + "nextn.hc_head_up.weight"; return true; }
      if (name == "attn_hyper_connection.block_inject_weight.weight") { cname = pfx + "hc_attn_inject.weight"; return true; }
      if (name == "attn_hyper_connection.hc_norm.weight") { cname = pfx + "hc_attn_norm.weight"; return true; }
      if (name == "attn_hyper_connection.input_mix_weight_down.weight") { cname = pfx + "hc_attn_down.weight"; return true; }
      if (name == "attn_hyper_connection.input_mix_weight_up.weight") { cname = pfx + "hc_attn_up.weight"; return true; }
      if (name == "mlp_hyper_connection.block_inject_weight.weight") { cname = pfx + "hc_ffn_inject.weight"; return true; }
      if (name == "mlp_hyper_connection.hc_norm.weight") { cname = pfx + "hc_ffn_norm.weight"; return true; }
      if (name == "mlp_hyper_connection.input_mix_weight_down.weight") { cname = pfx + "hc_ffn_down.weight"; return true; }
      if (name == "mlp_hyper_connection.input_mix_weight_up.weight") { cname = pfx + "hc_ffn_up.weight"; return true; }
      if (name == "mlp.gate.weight") { cname = pfx + "ffn_gate_inp.weight"; return true; }
      if (name == "mlp.shared_expert.down_proj.weight") { cname = pfx + "ffn_down_shexp.weight"; return true; }
      if (name == "mlp.shared_expert.gate_proj.weight") { cname = pfx + "ffn_gate_shexp.weight"; return true; }
      if (name == "mlp.shared_expert.up_proj.weight") { cname = pfx + "ffn_up_shexp.weight"; return true; }
      if (name == "mlp.shared_expert_gate.weight") { cname = pfx + "ffn_gate_inp_shexp.weight"; return true; }
      if (name == "self_attn.indexer.k_layernorm.weight" || name == "self_attn.indexer.k_norm.weight") { cname = pfx + "indexer.k_norm.weight"; return true; }
      if (name == "self_attn.indexer.q_layernorm.weight" || name == "self_attn.indexer.q_norm.weight") { cname = pfx + "indexer.q_norm.weight"; return true; }
      if (name == "self_attn.k_norm.weight") { cname = pfx + "attn_k_norm.weight"; return true; }
      if (name == "self_attn.q_norm.weight") { cname = pfx + "attn_q_norm.weight"; return true; }
      if (name == "self_attn.k_proj.weight") { cname = pfx + "attn_k.weight"; return true; }
      if (name == "self_attn.v_proj.weight") { cname = pfx + "attn_v.weight"; return true; }
      if (name == "self_attn.q_proj.weight") { cname = pfx + "attn_q.weight"; return true; }
      if (name == "self_attn.o_proj.weight") { cname = pfx + "attn_output.weight"; return true; }
      if (name == "pre_fc_norm_embedding.weight") { cname = pfx + "nextn.enorm.weight"; return true; }
      if (name == "pre_fc_norm_hidden.weight") { cname = pfx + "nextn.hnorm.weight"; return true; }
      return false;
    };

    if (emb != nullptr || hid != nullptr) {
      if (emb == nullptr || hid == nullptr) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "Talus manifest must contain both fc_embedding and fc_hidden");
      }
      if (emb->rows != hid->rows || emb->rows == 0) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "Talus fc_embedding/fc_hidden row mismatch");
      }
      auto rr = talus_add("blk." + std::to_string(L_) + ".nextn.eh_proj.weight", emb, hid,
                          EntryKind::TALUS_CONCAT);
      if (!rr.ok()) return rr;
    }
    if (qk != nullptr) {
      uint64_t q_rows = 0, k_rows = 0;
      const std::string qn = "blk." + std::to_string(L_) + ".indexer.q_proj.weight";
      const std::string kn = "blk." + std::to_string(L_) + ".indexer.k_proj.weight";
      auto iq = existing_mtp_desc.find(qn);
      auto ik = existing_mtp_desc.find(kn);
      if (iq != existing_mtp_desc.end() && ik != existing_mtp_desc.end() &&
          iq->second.ndim == 2 && ik->second.ndim == 2 &&
          iq->second.shape[0] + ik->second.shape[0] == qk->rows &&
          iq->second.shape[1] == qk->cols) {
        q_rows = iq->second.shape[0];
        k_rows = ik->second.shape[0];
      } else {
        const uint64_t pref = Qwen4Config::indexer_n_heads * Qwen4Config::indexer_head_dim;
        if (qk->rows > Qwen4Config::indexer_head_dim && pref < qk->rows) {
          q_rows = std::min<uint64_t>(pref, qk->rows - Qwen4Config::indexer_head_dim);
        } else {
          q_rows = qk->rows / 2;
        }
        if (q_rows == 0 || q_rows >= qk->rows) {
          return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "cannot split Talus index_qk_proj rows");
        }
        k_rows = qk->rows - q_rows;
      }
      Entry eq;
      eq.kind = EntryKind::TALUS_ROW_SLICE;
      eq.talus = qk;
      eq.row_start = 0;
      eq.row_count = q_rows;
      eq.rows = q_rows;
      eq.cols = qk->cols;
      MtpSourceTensorDesc dq;
      dq.name = qn;
      dq.ndim = 2;
      dq.shape = {q_rows, qk->cols, 0, 0};
      add_desc(dq, eq);
      Entry ek = eq;
      ek.row_start = q_rows;
      ek.row_count = k_rows;
      ek.rows = k_rows;
      MtpSourceTensorDesc dk;
      dk.name = kn;
      dk.ndim = 2;
      dk.shape = {k_rows, qk->cols, 0, 0};
      add_desc(dk, ek);
    }
    for (const auto& e : talus_entries_) {
      if (&e == emb || &e == hid || &e == qk) continue;
      if (starts_with(e.name, "blk.")) {
        auto rr = talus_add(e.name, &e, nullptr, EntryKind::TALUS_SIMPLE);
        if (!rr.ok()) return rr;
        continue;
      }
      std::string cname;
      if (!map_runtime(e.name, cname)) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "unsupported Talus dense tensor name: " + e.name);
      }
      auto rr = talus_add(cname, &e, nullptr, EntryKind::TALUS_SIMPLE);
      if (!rr.ok()) return rr;
    }
    return Result<void>::Ok();
  }

  Result<std::vector<float>> read_talus_dense(const std::string& name, const Entry& e) {
    if (e.kind == EntryKind::TALUS_CONCAT) {
      auto a = read_talus_dense_f32(talus_bin_, *e.talus);
      if (!a.ok()) return a;
      auto b = read_talus_dense_f32(talus_bin_, *e.talus_aux);
      if (!b.ok()) return b;
      const uint64_t rows = e.talus->rows;
      const uint64_t ca = e.talus->cols;
      const uint64_t cb = e.talus_aux->cols;
      std::vector<float> out(static_cast<size_t>(rows * (ca + cb)));
      for (uint64_t r = 0; r < rows; ++r) {
        std::memcpy(out.data() + r * (ca + cb), a.value().data() + r * ca,
                    static_cast<size_t>(ca) * sizeof(float));
        std::memcpy(out.data() + r * (ca + cb) + ca, b.value().data() + r * cb,
                    static_cast<size_t>(cb) * sizeof(float));
      }
      return Result<std::vector<float>>::Ok(std::move(out));
    }
    if (e.kind == EntryKind::TALUS_ROW_SLICE) {
      auto full = read_talus_dense_f32(talus_bin_, *e.talus);
      if (!full.ok()) return full;
      const uint64_t cols = e.talus->cols;
      if ((e.row_start + e.row_count) > e.talus->rows) {
        return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                               "Talus row slice out of range for " + name);
      }
      std::vector<float> out(static_cast<size_t>(e.row_count * cols));
      std::memcpy(out.data(), full.value().data() + e.row_start * cols,
                  out.size() * sizeof(float));
      return Result<std::vector<float>>::Ok(std::move(out));
    }
    return read_talus_dense_f32(talus_bin_, *e.talus);
  }

  Kind kind_ = Kind::SAFETENSORS;
  std::string path_;
  uint32_t L_ = 0;
  SafetensorsReader sr_;
  GgufReader gr_;
  std::string talus_bin_;
  std::vector<TalusDenseTensorLayout> talus_entries_;
  std::vector<MtpSourceTensorDesc> descs_;
  std::map<std::string, Entry> entries_;
};

bool shapes_equal(const MtpSourceTensorDesc& a, const MtpSourceTensorDesc& b) {
  if (a.ndim != b.ndim) return false;
  for (uint8_t d = 0; d < a.ndim && d < 4; ++d) {
    if (a.shape[d] != b.shape[d]) return false;
  }
  return true;
}

}  // namespace

Result<PackReport> patch_mtp_checkpoint(const PatchMtpOptions& opts, std::ostream& log_out) {
  namespace fs = std::filesystem;
  if (opts.existing_arcjet_path.empty() || opts.mtp_source_path.empty() ||
      opts.output_arcjet_path.empty()) {
    return Result<PackReport>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "patch_mtp_checkpoint requires existing_arcjet_path, mtp_source_path, and output_arcjet_path");
  }
  if (opts.max_arena_bytes == 0 || opts.max_arena_bytes > kArcjetMaxArenaBytes) {
    return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "max_arena_bytes must be in (0, 2 GiB]");
  }
  if (opts.mtp_blend_alpha_explicit && opts.mtp_source_b_path.empty()) {
    return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "--mtp-blend-alpha requires --mtp-source-b");
  }
  if (!std::isfinite(opts.mtp_blend_alpha) || opts.mtp_blend_alpha < 0.0 ||
      opts.mtp_blend_alpha > 1.0) {
    return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "mtp_blend_alpha must be finite and within [0, 1]");
  }
  {
    std::error_code ec1, ec2;
    const fs::path oc = fs::weakly_canonical(fs::path(opts.output_arcjet_path), ec1);
    const fs::path ic = fs::weakly_canonical(fs::path(opts.existing_arcjet_path), ec2);
    if (ec1 || ec2) {
      return Result<PackReport>::Err(
          ErrorCode::IO_ERROR, "failed to canonicalize .arcjet paths: " + (ec1 ? ec1 : ec2).message());
    }
    if (oc == ic) {
      return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "refusing to overwrite input .arcjet in-place");
    }
  }

  ArcjetReader existing_rd;
  auto r = existing_rd.open(opts.existing_arcjet_path);
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

  const ArcjetModelConfig base_cfg = existing_rd.config();
  const uint32_t L = base_cfg.num_hidden_layers;
  const uint32_t base_flags = existing_rd.header().flags;
  const bool use_interleave = (base_flags & header_flags::kMoeExpertInterleaved) != 0;
  const bool use_hadamard = (base_flags & header_flags::kHadamardW4) != 0;

  std::unordered_map<std::string, TargetEncoding> existing_mtp_enc;
  std::unordered_map<std::string, ArcjetTensorDesc> existing_mtp_desc;
  std::unordered_map<std::string, uint32_t> existing_mtp_index;
  TargetEncoding fallback_dense{ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, 32};
  TargetEncoding fallback_moe{ArcjetDType::W4_XE, ArcjetLayout::XE_SG8_NIBBLE, 32};
  TargetEncoding fallback_hc{ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, 32};
  TargetEncoding fallback_hc_inject{ArcjetDType::FP16_XE, ArcjetLayout::XE_VNNI2, 0};
  bool has_fallback_hc_inject = false;
  TargetEncoding fallback_router{ArcjetDType::FP32, ArcjetLayout::ROW_MAJOR, 0};

  for (size_t ti = 0; ti < existing_rd.tensors().size(); ++ti) {
    const auto& t = existing_rd.tensors()[ti];
    const std::string nm(t.name, ::strnlen(t.name, sizeof(t.name)));
    const ArcjetDType dt = static_cast<ArcjetDType>(t.dtype);
    bool has_zp = false;
    if (dt == ArcjetDType::W4_XE && (t.ndim == 2 || t.ndim == 3)) {
      const uint64_t rows = (t.ndim == 3) ? t.shape[1] : t.shape[0];
      const uint64_t cols = (t.ndim == 3) ? t.shape[2] : t.shape[1];
      const uint64_t nmat = (t.ndim == 3) ? t.shape[0] : 1ULL;
      const uint64_t zp_sz =
          xe_packed_matrix_bytes(dt, rows, cols, t.quant_group_size, nmat, true);
      const uint64_t nozp_sz =
          xe_packed_matrix_bytes(dt, rows, cols, t.quant_group_size, nmat, false);
      has_zp = (zp_sz > 0 && t.byte_size == zp_sz && zp_sz != nozp_sz);
    } else if (dt == ArcjetDType::W6_XE || dt == ArcjetDType::W5_XE) {
      has_zp = (t.reserved & kTensorFlagHasZeroPoint) != 0u;
    }
    const bool swzp =
        (dt == ArcjetDType::W4_XE) && ((t.reserved & kTensorFlagScaleWordZp) != 0u);
    if (swzp && (has_zp || (t.reserved & kTensorFlagHasZeroPoint) != 0u)) {
      return Result<PackReport>::Err(
          ErrorCode::CORRUPT_FORMAT,
          "Corrupt tensor '" + nm +
              "': simultaneous Plane-3 zero-point and scale-word zero-point flags");
    }
    const TargetEncoding enc{dt, static_cast<ArcjetLayout>(t.layout), t.quant_group_size, has_zp,
                             false, W8ContainerMode::NONE, swzp};
    if (is_mtp_tensor_name(nm, L)) {
      existing_mtp_enc[nm] = enc;
      existing_mtp_desc[nm] = t;
      existing_mtp_index[nm] = static_cast<uint32_t>(ti);
    } else {
      if (ends_with(nm, "attn_q.weight")) fallback_dense = enc;
      if (ends_with(nm, "ffn_gate_exps.weight")) fallback_moe = enc;
      if (ends_with(nm, "hc_attn_down_inject.weight") || ends_with(nm, "hc_attn_down.weight")) {
        fallback_hc = enc;
      }
      if (is_hc_inject_weight(nm)) {
        fallback_hc_inject = enc;
        has_fallback_hc_inject = true;
      }
      if (ends_with(nm, "ffn_gate_inp.weight")) fallback_router = enc;
    }
  }

  auto choose_mtp_target = [&](const std::string& cname, uint8_t ndim) -> TargetEncoding {
    auto it = existing_mtp_enc.find(cname);
    if (it != existing_mtp_enc.end()) return it->second;
    if (is_conv1d_or_scalar_weight(cname, ndim) ||
        ends_with(cname, "ffn_gate_inp_shexp.weight")) {
      return {ArcjetDType::FP32, ArcjetLayout::ROW_MAJOR, 0, false};
    }
    if (ends_with(cname, "ffn_gate_inp.weight")) return fallback_router;
    if (contains(cname, "_exps.weight")) return fallback_moe;
    if (has_fallback_hc_inject && is_hc_inject_weight(cname)) return fallback_hc_inject;
    if (is_hc_weight(cname)) return fallback_hc;
    return fallback_dense;
  };

  struct PackedMtpTensor {
    std::string name;
    TargetEncoding enc;
    uint8_t ndim = 1;
    std::array<uint64_t, 4> shape{};
    uint16_t exec_order = 0;
    uint32_t interleave_group = 0;
    std::vector<uint8_t> bytes;
    uint32_t crc32c = 0;
  };
  std::vector<PackedMtpTensor> new_mtp_tensors;

  auto validate_mtp_tensor_shape = [&](const std::string& cname, uint8_t ndim,
                                       const std::array<uint64_t, 4>& shape) -> Result<void> {
    auto it = existing_mtp_desc.find(cname);
    if (it != existing_mtp_desc.end()) {
      const auto& ex = it->second;
      const bool is_shexp_gate = ends_with(cname, "ffn_gate_inp_shexp.weight");
      if (is_shexp_gate) {
        const uint64_t ex_h = (ex.ndim == 2 && ex.shape[0] == 1) ? ex.shape[1] : ex.shape[0];
        const uint64_t new_h = (ndim == 2 && shape[0] == 1) ? shape[1] : shape[0];
        if ((ex.ndim == 1 || (ex.ndim == 2 && ex.shape[0] == 1)) &&
            (ndim == 1 || (ndim == 2 && shape[0] == 1)) && ex_h == new_h) {
          return Result<void>::Ok();
        }
      }
      if (ex.ndim != ndim) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "MTP tensor ndim mismatch for " + cname);
      }
      for (uint8_t d = 0; d < ndim && d < 3; ++d) {
        if (ex.shape[d] != shape[d]) {
          return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "MTP tensor shape mismatch for " + cname);
        }
      }
    } else if (ends_with(cname, "nextn.enorm.weight") && shape[0] != base_cfg.hidden_size) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "MTP enorm hidden_size mismatch for " + cname);
    } else if (ends_with(cname, "nextn.eh_proj.weight") &&
               (shape[0] != base_cfg.hidden_size || shape[1] != 2ULL * base_cfg.hidden_size)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "MTP eh_proj shape mismatch for " + cname);
    }
    return Result<void>::Ok();
  };

  MtpHeadSource src_a;
  r = src_a.open(opts.mtp_source_path, opts.mtp_manifest_path, L, base_cfg, existing_mtp_desc);
  if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
  if (src_a.descriptors().empty()) {
    return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "no MTP (blk." + std::to_string(L) + ".* / mtp.*) tensors found in " +
                                       opts.mtp_source_path);
  }
  MtpHeadSource src_b;
  const bool do_blend = !opts.mtp_source_b_path.empty();
  if (do_blend) {
    r = src_b.open(opts.mtp_source_b_path, {}, L, base_cfg, existing_mtp_desc);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    if (src_b.descriptors().empty()) {
      return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "no MTP tensors found in blend source B: " +
                                         opts.mtp_source_b_path);
    }
  }

  std::map<std::string, MtpSourceTensorDesc> map_a, map_b;
  for (const auto& d : src_a.descriptors()) map_a[d.name] = d;
  if (do_blend) {
    for (const auto& d : src_b.descriptors()) map_b[d.name] = d;
    // Tensors present in both sources must have identical shapes; differing dense-only vs
    // full routed-expert sets are allowed and handled per tensor below.
    for (const auto& [nm, da] : map_a) {
      auto itb = map_b.find(nm);
      if (itb == map_b.end()) continue;
      if (!shapes_equal(da, itb->second)) {
        return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "blend sources tensor mismatch for " + nm);
      }
    }
  }

  auto has_any_source = [&](const std::string& n) {
    return map_a.count(n) != 0 || map_b.count(n) != 0;
  };
  struct HcFusePair {
    std::string down_name;
    std::string inject_name;
  };
  std::map<std::string, HcFusePair> hc_fuse_pairs;
  std::set<std::string> drop_existing;
  std::set<std::string> drop_source_unfused;
  const std::string mpfx = "blk." + std::to_string(L) + ".";
  for (const char* sub : {"hc_attn", "hc_ffn"}) {
    const std::string p = mpfx + sub;
    const std::string dn = p + "_down.weight";
    const std::string inj = p + "_inject.weight";
    const std::string fused = p + "_down_inject.weight";
    const bool has_dn = has_any_source(dn);
    const bool has_inj = has_any_source(inj);
    const bool has_fused = has_any_source(fused);
    const bool existing_unfused_hc =
        (existing_mtp_desc.count(dn) != 0 && existing_mtp_desc.count(inj) != 0 &&
         existing_mtp_desc.count(fused) == 0) ||
        (existing_mtp_desc.empty() && has_fallback_hc_inject &&
         fallback_hc.dtype == ArcjetDType::W4_XE);
    if (!has_fused && has_dn && has_inj && !existing_unfused_hc) {
      // Fuse paired [down; inject] -> down_inject so runtime fused HC draft kernels stay enabled.
      hc_fuse_pairs[fused] = {dn, inj};
      drop_existing.insert(dn);
      drop_existing.insert(inj);
      drop_source_unfused.insert(dn);
      drop_source_unfused.insert(inj);
    } else if (has_dn || has_inj) {
      drop_existing.insert(fused);
    } else if (has_fused) {
      drop_existing.insert(dn);
      drop_existing.insert(inj);
    }
  }

  std::set<std::string> final_names;
  for (const auto& [nm, desc] : existing_mtp_desc) {
    (void)desc;
    if (drop_existing.count(nm) == 0) final_names.insert(nm);
  }
  for (const auto& [nm, desc] : map_a) {
    (void)desc;
    if (drop_source_unfused.count(nm) == 0) final_names.insert(nm);
  }
  for (const auto& [nm, desc] : map_b) {
    (void)desc;
    if (drop_source_unfused.count(nm) == 0) final_names.insert(nm);
  }
  for (const auto& [fused_nm, pair] : hc_fuse_pairs) {
    (void)pair;
    final_names.insert(fused_nm);
  }

  QuantizeOptions qopts{};
  qopts.hadamard_w4 = use_hadamard;
  auto make_mtp_qopts = [&](const TargetEncoding& enc) noexcept -> QuantizeOptions {
    QuantizeOptions qo = qopts;
    if (enc.dtype == ArcjetDType::W4_XE && enc.scale_word_zp) {
      qo.scale_word_zp = true;
      qo.awq_mse = true;
      qo.zp_no_subnormal = true;
    } else if (enc.dtype == ArcjetDType::W4_XE && enc.has_zero_point) {
      qo.asymmetric_w4 = true;
      qo.awq_mse = true;
    } else if ((enc.dtype == ArcjetDType::W6_XE || enc.dtype == ArcjetDType::W5_XE) &&
               enc.has_zero_point) {
      qo.scale_word_zp = true;
    }
    return qo;
  };
  const double alpha = opts.mtp_blend_alpha;

  auto build_preserved = [&](const std::string& cname,
                             const ArcjetTensorDesc& td,
                             PackedMtpTensor& pt) -> Result<void> {
    const auto& enc_it = existing_mtp_enc.at(cname);
    uint8_t gk = 3;
    uint16_t tlid = 0, eo = 0;
    uint32_t ig = 0;
    classify_tensor_group(cname, L, gk, tlid, eo, ig);
    pt.name = cname;
    pt.enc = enc_it;
    pt.ndim = td.ndim;
    for (int d = 0; d < 4; ++d) pt.shape[d] = td.shape[d];
    if (td.ndim == 3) pt.shape[3] = 0;
    pt.exec_order = eo;
    pt.interleave_group = (td.ndim == 3 && use_interleave) ? ig : 0u;
    pt.bytes.resize(static_cast<size_t>(td.byte_size));
    auto rr = existing_rd.read_tensor_slice(existing_mtp_index.at(cname), 0, pt.bytes.data(),
                                            pt.bytes.size());
    if (!rr.ok()) return Result<void>::Err(rr.error(), rr.message());
    pt.crc32c = crc32c(pt.bytes.data(), pt.bytes.size(), 0);
    return Result<void>::Ok();
  };

  auto dequant_base_expert_f32 = [&](const std::string& cname,
                                     const ArcjetTensorDesc& td,
                                     uint64_t e,
                                     uint64_t rows,
                                     uint64_t cols,
                                     std::vector<float>& out) -> Result<void> {
    const uint64_t E = td.shape[0];
    if (E == 0 || (td.byte_size % E) != 0) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "invalid base MTP expert tensor size for " + cname);
    }
    const uint64_t exp_bytes = td.byte_size / E;
    std::vector<uint8_t> raw(static_cast<size_t>(exp_bytes));
    auto rr = existing_rd.read_tensor_slice(existing_mtp_index.at(cname), e * exp_bytes,
                                            raw.data(), raw.size());
    if (!rr.ok()) return Result<void>::Err(rr.error(), rr.message());
    const ArcjetDType dtype = static_cast<ArcjetDType>(td.dtype);
    bool has_zp = false;
    if (dtype == ArcjetDType::W4_XE) {
      const uint64_t nozp =
          xe_packed_matrix_bytes(dtype, rows, cols, td.quant_group_size, 1, false);
      const uint64_t withzp =
          xe_packed_matrix_bytes(dtype, rows, cols, td.quant_group_size, 1, true);
      if (exp_bytes == withzp && withzp != nozp) {
        has_zp = true;
      } else if (exp_bytes != nozp && exp_bytes != withzp) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "unexpected base MTP W4_XE expert size for " + cname);
      }
    } else if (dtype == ArcjetDType::W6_XE || dtype == ArcjetDType::W5_XE) {
      has_zp = (td.reserved & kTensorFlagHasZeroPoint) != 0u;
    }
    const bool swzp =
        (dtype == ArcjetDType::W4_XE) && ((td.reserved & kTensorFlagScaleWordZp) != 0u);
    auto dr = dequant_xe_to_f32(dtype, td.quant_group_size, rows, cols, raw.data(), out,
                                has_zp, swzp);
    if (!dr.ok()) return Result<void>::Err(dr.error(), dr.message());
    if (out.size() != static_cast<size_t>(rows * cols)) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "base MTP expert dequant size mismatch for " + cname);
    }
    return Result<void>::Ok();
  };

  for (const std::string& cname : final_names) {
    if (cname.size() >= sizeof(ArcjetTensorDesc::name)) {
      return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "MTP tensor name too long: " + cname);
    }
    auto ita = map_a.find(cname);
    auto itb = map_b.find(cname);
    const bool has_a = ita != map_a.end();
    const bool has_b = itb != map_b.end();
    auto it_existing = existing_mtp_desc.find(cname);
    auto it_fuse = hc_fuse_pairs.find(cname);
    if (it_fuse != hc_fuse_pairs.end()) {
      auto read_blended_dense = [&](const std::string& part_name,
                                    MtpSourceTensorDesc& out_desc,
                                    std::vector<float>& out_f32) -> Result<void> {
        auto pa = map_a.find(part_name);
        auto pb = map_b.find(part_name);
        const bool pha = pa != map_a.end();
        const bool phb = pb != map_b.end();
        if (!pha && !phb) {
          return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "missing HC fusion component: " + part_name);
        }
        out_desc = pha ? pa->second : pb->second;
        if (pha) {
          auto fa = src_a.read_dense_f32(part_name);
          if (!fa.ok()) return Result<void>::Err(fa.error(), fa.message());
          out_f32 = std::move(fa.value());
        }
        if (phb) {
          auto fb = src_b.read_dense_f32(part_name);
          if (!fb.ok()) return Result<void>::Err(fb.error(), fb.message());
          if (pha) {
            if (fb.value().size() != out_f32.size()) {
              return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "blend dense tensor size mismatch for " + part_name);
            }
            for (size_t i = 0; i < out_f32.size(); ++i) {
              out_f32[i] = static_cast<float>(alpha * static_cast<double>(out_f32[i]) +
                                              (1.0 - alpha) * static_cast<double>(fb.value()[i]));
            }
          } else {
            out_f32 = std::move(fb.value());
          }
        }
        return Result<void>::Ok();
      };
      MtpSourceTensorDesc dn_desc, inj_desc;
      std::vector<float> dn_f32, inj_f32;
      r = read_blended_dense(it_fuse->second.down_name, dn_desc, dn_f32);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      r = read_blended_dense(it_fuse->second.inject_name, inj_desc, inj_f32);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      if (dn_desc.ndim != 2 || inj_desc.ndim != 2 || dn_desc.shape[1] != inj_desc.shape[1]) {
        return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "incompatible HC down/inject shapes for " + cname);
      }
      if (inj_desc.shape[0] > std::numeric_limits<uint64_t>::max() - dn_desc.shape[0]) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "HC down_inject row count overflow for " + cname);
      }
      const uint64_t total_rows = dn_desc.shape[0] + inj_desc.shape[0];
      const uint64_t cols = dn_desc.shape[1];
      uint64_t total_elems = 0, fp32_bytes = 0;
      if (!checked_mul(total_rows, cols, total_elems) ||
          !checked_mul(total_elems, 4ULL, fp32_bytes)) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "HC down_inject byte size overflow for " + cname);
      }
      MtpSourceTensorDesc fused_desc{};
      fused_desc.name = cname;
      fused_desc.ndim = 2;
      fused_desc.shape = {total_rows, cols, 0, 0};
      r = validate_mtp_tensor_shape(cname, fused_desc.ndim, fused_desc.shape);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      std::vector<float> fused_f32;
      fused_f32.reserve(dn_f32.size() + inj_f32.size());
      fused_f32.insert(fused_f32.end(), dn_f32.begin(), dn_f32.end());
      fused_f32.insert(fused_f32.end(), inj_f32.begin(), inj_f32.end());
      if (fused_f32.size() != total_elems) {
        return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "fused HC element count mismatch for " + cname);
      }
      const TargetEncoding enc = choose_mtp_target(cname, 2);
      uint8_t gk = 3;
      uint16_t tlid = 0, eo = 0;
      uint32_t ig = 0;
      classify_tensor_group(cname, L, gk, tlid, eo, ig);
      PackedMtpTensor pt{};
      pt.name = cname;
      pt.enc = enc;
      pt.ndim = 2;
      pt.shape = fused_desc.shape;
      pt.exec_order = eo;
      pt.interleave_group = 0u;
      if (enc.dtype == ArcjetDType::FP32) {
        pt.bytes.resize(static_cast<size_t>(fp32_bytes));
        if (!fused_f32.empty()) std::memcpy(pt.bytes.data(), fused_f32.data(), pt.bytes.size());
      } else {
        const QuantizeOptions mtp_qo = make_mtp_qopts(enc);
        r = quantize_f32_to_xe(enc.dtype, enc.group_size, total_rows, cols, fused_f32.data(),
                               pt.bytes, mtp_qo);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      }
      pt.crc32c = crc32c(pt.bytes.data(), pt.bytes.size(), 0);
      new_mtp_tensors.push_back(std::move(pt));
      continue;
    }
    if (!has_a && !has_b) {
      if (it_existing == existing_mtp_desc.end()) continue;
      PackedMtpTensor pt;
      r = build_preserved(cname, it_existing->second, pt);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      new_mtp_tensors.push_back(std::move(pt));
      continue;
    }
    const MtpSourceTensorDesc& sd = has_a ? ita->second : itb->second;
    r = validate_mtp_tensor_shape(cname, sd.ndim, sd.shape);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());

    auto push_source_tensor = [&](const MtpSourceTensorDesc& desc,
                                  std::vector<float>& f32,
                                  const TargetEncoding& enc) -> Result<void> {
      uint64_t elems = 1;
      for (uint8_t d = 0; d < desc.ndim && d < 4; ++d) {
        if (!checked_mul(elems, desc.shape[d], elems)) {
          return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "MTP source tensor element count overflow for " + cname);
        }
      }
      if (f32.size() != elems) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "source tensor element count mismatch for " + cname + " (got " +
                                     std::to_string(f32.size()) + ", expected " +
                                     std::to_string(elems) + ")");
      }
      (void)enc;
      return Result<void>::Ok();
    };

    if (sd.ndim == 3) {
      const bool has_base = (it_existing != existing_mtp_desc.end() &&
                             it_existing->second.ndim == 3);
      double wa = 0.0, wb = 0.0, wbase = 0.0;
      if (has_a && has_b) {
        wa = alpha;
        wb = 1.0 - alpha;
      } else if (has_a) {
        if (has_base) {
          wa = alpha;
          wbase = 1.0 - alpha;
        } else {
          wa = 1.0;
        }
      } else {
        if (has_base) {
          wb = 1.0 - alpha;
          wbase = alpha;
        } else {
          wb = 1.0;
        }
      }
      // alpha selects a dense-only source for routed experts -> keep base experts verbatim.
      if (!(has_a && has_b) && has_base && wbase == 1.0) {
        PackedMtpTensor pt;
        r = build_preserved(cname, it_existing->second, pt);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
        new_mtp_tensors.push_back(std::move(pt));
        continue;
      }
      const TargetEncoding enc = choose_mtp_target(cname, sd.ndim);
      uint8_t gk = 3;
      uint16_t tlid = 0, eo = 0;
      uint32_t ig = 0;
      classify_tensor_group(cname, L, gk, tlid, eo, ig);
      PackedMtpTensor pt{};
      pt.name = cname;
      pt.enc = enc;
      pt.ndim = sd.ndim;
      pt.shape = sd.shape;
      pt.exec_order = eo;
      pt.interleave_group = use_interleave ? ig : 0u;
      const uint64_t E = sd.shape[0];
      const uint64_t rows = sd.shape[1];
      const uint64_t cols = sd.shape[2];
      std::vector<uint8_t> packed_exp;
      for (uint64_t e = 0; e < E; ++e) {
        std::vector<double> acc;
        auto accumulate = [&](const std::vector<float>& vals, double w) -> Result<void> {
          if (w == 0.0) return Result<void>::Ok();
          if (acc.empty()) acc.assign(vals.size(), 0.0);
          if (vals.size() != acc.size()) {
            return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "blend expert slice size mismatch for " + cname);
          }
          for (size_t i = 0; i < vals.size(); ++i) acc[i] += w * static_cast<double>(vals[i]);
          return Result<void>::Ok();
        };
        if (wa != 0.0) {
          auto fa = src_a.read_expert_f32(cname, e);
          if (!fa.ok()) return Result<PackReport>::Err(fa.error(), fa.message());
          auto ar = accumulate(fa.value(), wa);
          if (!ar.ok()) return Result<PackReport>::Err(ar.error(), ar.message());
        }
        if (wb != 0.0) {
          auto fb = src_b.read_expert_f32(cname, e);
          if (!fb.ok()) return Result<PackReport>::Err(fb.error(), fb.message());
          auto ar = accumulate(fb.value(), wb);
          if (!ar.ok()) return Result<PackReport>::Err(ar.error(), ar.message());
        }
        if (wbase != 0.0) {
          std::vector<float> base;
          auto br = dequant_base_expert_f32(cname, it_existing->second, e, rows, cols, base);
          if (!br.ok()) return Result<PackReport>::Err(br.error(), br.message());
          auto ar = accumulate(base, wbase);
          if (!ar.ok()) return Result<PackReport>::Err(ar.error(), ar.message());
        }
        if (acc.empty()) {
          return Result<PackReport>::Err(ErrorCode::CORRUPT_FORMAT,
                                         "no data for blended MTP expert tensor " + cname);
        }
        std::vector<float> blended(acc.size());
        for (size_t i = 0; i < acc.size(); ++i) blended[i] = static_cast<float>(acc[i]);
        if (enc.dtype == ArcjetDType::FP32) {
          const size_t old = pt.bytes.size();
          pt.bytes.resize(old + blended.size() * 4);
          std::memcpy(pt.bytes.data() + old, blended.data(), blended.size() * 4);
        } else {
          const QuantizeOptions mtp_qo = make_mtp_qopts(enc);
          r = quantize_f32_to_xe(enc.dtype, enc.group_size, rows, cols, blended.data(),
                                 packed_exp, mtp_qo);
          if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
          pt.bytes.insert(pt.bytes.end(), packed_exp.begin(), packed_exp.end());
        }
      }
      pt.crc32c = crc32c(pt.bytes.data(), pt.bytes.size(), 0);
      new_mtp_tensors.push_back(std::move(pt));
    } else {
      std::vector<float> f32;
      if (has_a) {
        auto fa = src_a.read_dense_f32(cname);
        if (!fa.ok()) return Result<PackReport>::Err(fa.error(), fa.message());
        f32 = std::move(fa.value());
      }
      if (has_b) {
        auto fb = src_b.read_dense_f32(cname);
        if (!fb.ok()) return Result<PackReport>::Err(fb.error(), fb.message());
        if (has_a) {
          if (fb.value().size() != f32.size()) {
            return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                           "blend dense tensor size mismatch for " + cname);
          }
          for (size_t i = 0; i < f32.size(); ++i) {
            f32[i] = static_cast<float>(alpha * static_cast<double>(f32[i]) +
                                        (1.0 - alpha) * static_cast<double>(fb.value()[i]));
          }
        } else {
          f32 = std::move(fb.value());
        }
      }
      const TargetEncoding enc = choose_mtp_target(cname, sd.ndim);
      r = push_source_tensor(sd, f32, enc);
      if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      uint8_t gk = 3;
      uint16_t tlid = 0, eo = 0;
      uint32_t ig = 0;
      classify_tensor_group(cname, L, gk, tlid, eo, ig);
      PackedMtpTensor pt{};
      pt.name = cname;
      pt.enc = enc;
      pt.ndim = sd.ndim;
      pt.shape = sd.shape;
      pt.exec_order = eo;
      pt.interleave_group = 0u;
      if (enc.dtype == ArcjetDType::FP32) {
        pt.bytes.resize(f32.size() * 4);
        if (!f32.empty()) std::memcpy(pt.bytes.data(), f32.data(), pt.bytes.size());
      } else {
        if (sd.ndim != 2) {
          return Result<PackReport>::Err(ErrorCode::UNSUPPORTED,
                                         "cannot quantize non-2D MTP tensor: " + cname);
        }
        const QuantizeOptions mtp_qo = make_mtp_qopts(enc);
        r = quantize_f32_to_xe(enc.dtype, enc.group_size, sd.shape[0], sd.shape[1], f32.data(),
                               pt.bytes, mtp_qo);
        if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
      }
      pt.crc32c = crc32c(pt.bytes.data(), pt.bytes.size(), 0);
      new_mtp_tensors.push_back(std::move(pt));
    }
  }

  if (new_mtp_tensors.empty()) {
    return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "no MTP (blk." + std::to_string(L) + ".* / mtp.*) tensors found in " +
                                       opts.mtp_source_path);
  }

  std::stable_sort(new_mtp_tensors.begin(), new_mtp_tensors.end(),
                   [](const PackedMtpTensor& a, const PackedMtpTensor& b) {
                     if (a.interleave_group != b.interleave_group) {
                       return a.interleave_group < b.interleave_group;
                     }
                     if (a.exec_order != b.exec_order) return a.exec_order < b.exec_order;
                     return a.name < b.name;
                   });

  // Collect preserved arenas & tensors from existing .arcjet verbatim.
  std::vector<ArcjetArenaDesc> out_arenas;
  std::vector<uint64_t> preserved_src_offsets;
  std::vector<int32_t> old_to_new_arena(existing_rd.arenas().size(), -1);
  for (size_t i = 0; i < existing_rd.arenas().size(); ++i) {
    const auto& a = existing_rd.arenas()[i];
    if (is_mtp_arena(a, L)) continue;
    old_to_new_arena[i] = static_cast<int32_t>(out_arenas.size());
    ArcjetArenaDesc na = a;
    na.arena_id = static_cast<uint32_t>(out_arenas.size());
    out_arenas.push_back(na);
    preserved_src_offsets.push_back(a.file_offset);
  }
  const size_t num_preserved_arenas = out_arenas.size();

  std::vector<ArcjetTensorDesc> out_tensors;
  for (const auto& t : existing_rd.tensors()) {
    const std::string nm(t.name, ::strnlen(t.name, sizeof(t.name)));
    if (is_mtp_tensor_name(nm, L)) continue;
    if (t.arena_id >= old_to_new_arena.size() || old_to_new_arena[t.arena_id] < 0) continue;
    ArcjetTensorDesc nt = t;
    nt.arena_id = static_cast<uint32_t>(old_to_new_arena[t.arena_id]);
    out_tensors.push_back(nt);
  }

  // Pack new MTP tensors into contiguous in-memory MTP arena buffer(s) (each <= max_arena_bytes).
  std::vector<std::vector<uint8_t>> mtp_arena_bufs;
  auto start_mtp_arena = [&]() -> uint32_t {
    const uint32_t aid = static_cast<uint32_t>(out_arenas.size());
    ArcjetArenaDesc a{};
    a.arena_id = aid;
    a.memory_domain = static_cast<uint32_t>(MemoryDomain::USM_DEVICE);
    a.layer_start = static_cast<uint16_t>(L);
    a.layer_end = static_cast<uint16_t>(L);
    out_arenas.push_back(a);
    mtp_arena_bufs.emplace_back();
    return aid;
  };

  uint32_t cur_mtp_aid = start_mtp_arena();
  for (size_t i = 0; i < new_mtp_tensors.size();) {
    const auto& t0 = new_mtp_tensors[i];
    if (t0.interleave_group > 0) {
      size_t j = i;
      while (j < new_mtp_tensors.size() &&
             new_mtp_tensors[j].interleave_group == t0.interleave_group) {
        ++j;
      }
      const uint64_t E = t0.shape[0];
      if (t0.ndim != 3 || E == 0) {
        return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "invalid interleaved MTP expert count for " + t0.name);
      }
      uint64_t cursor = 0;
      std::vector<uint64_t> sub_offs;
      std::vector<uint64_t> ebs;
      for (size_t k = i; k < j; ++k) {
        const auto& tk = new_mtp_tensors[k];
        if (tk.ndim != 3 || tk.shape[0] != E || (tk.bytes.size() % E) != 0) {
          return Result<PackReport>::Err(
              ErrorCode::INVALID_ARGUMENT,
              "interleaved MTP tensors must have matching 3D expert count and divisible size: " +
                  tk.name);
        }
        const uint64_t eb = tk.bytes.size() / E;
        const uint64_t so = align_up(cursor, kArcjetXmxTensorAlignment);
        sub_offs.push_back(so);
        ebs.push_back(eb);
        cursor = so + eb;
      }
      const uint64_t jstride = align_up(cursor, kArcjetXmxTensorAlignment);
      if (jstride == 0 || E > opts.max_arena_bytes / jstride) {
        return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "interleaved MTP expert block exceeds max_arena_bytes");
      }
      const uint64_t blk_bytes = E * jstride;
      if (align_up(blk_bytes, kArcjetTensorAlignment) > opts.max_arena_bytes) {
        return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "interleaved MTP expert block exceeds max_arena_bytes");
      }
      uint64_t blk_off = align_up(mtp_arena_bufs.back().size(), kArcjetXmxTensorAlignment);
      if (align_up(blk_off + blk_bytes, kArcjetTensorAlignment) > opts.max_arena_bytes &&
          !mtp_arena_bufs.back().empty()) {
        const size_t pad_end = static_cast<size_t>(
            align_up(mtp_arena_bufs.back().size(), kArcjetTensorAlignment));
        mtp_arena_bufs.back().resize(pad_end, 0);
        out_arenas[cur_mtp_aid].byte_size = pad_end;
        cur_mtp_aid = start_mtp_arena();
        blk_off = 0;
      }
      mtp_arena_bufs.back().resize(static_cast<size_t>(blk_off + blk_bytes), 0);
      for (size_t k = i; k < j; ++k) {
        const auto& tk = new_mtp_tensors[k];
        const uint64_t eb = ebs[k - i];
        const uint64_t so = sub_offs[k - i];
        for (uint64_t e = 0; e < E; ++e) {
          std::memcpy(mtp_arena_bufs.back().data() + blk_off + e * jstride + so,
                      tk.bytes.data() + e * eb, static_cast<size_t>(eb));
        }
        ArcjetTensorDesc td{};
        std::memcpy(td.name, tk.name.data(), tk.name.size());
        td.arena_id = cur_mtp_aid;
        td.dtype = static_cast<uint16_t>(tk.enc.dtype);
        td.layout = static_cast<uint16_t>(tk.enc.layout);
        td.ndim = tk.ndim;
        td.quant_group_size = tk.enc.group_size;
        td.reserved = encode_tensor_flags(tk.enc);
        td.shape[0] = tk.shape[0];
        td.shape[1] = tk.shape[1];
        td.shape[2] = tk.shape[2];
        td.shape[3] = jstride;
        td.arena_offset = blk_off + so;
        td.byte_size = tk.bytes.size();
        td.crc32c = tk.crc32c;
        out_tensors.push_back(td);
      }
      i = j;
      continue;
    }

    if (align_up(t0.bytes.size(), kArcjetTensorAlignment) > opts.max_arena_bytes) {
      return Result<PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "MTP tensor exceeds max_arena_bytes: " + t0.name);
    }

    const uint64_t align = (t0.enc.layout == ArcjetLayout::ROW_MAJOR) ? kArcjetTensorAlignment
                                                                      : kArcjetXmxTensorAlignment;
    uint64_t off = align_up(mtp_arena_bufs.back().size(), align);
    if (align_up(off + t0.bytes.size(), kArcjetTensorAlignment) > opts.max_arena_bytes &&
        !mtp_arena_bufs.back().empty()) {
      const size_t pad_end =
          static_cast<size_t>(align_up(mtp_arena_bufs.back().size(), kArcjetTensorAlignment));
      mtp_arena_bufs.back().resize(pad_end, 0);
      out_arenas[cur_mtp_aid].byte_size = pad_end;
      cur_mtp_aid = start_mtp_arena();
      off = 0;
    }
    mtp_arena_bufs.back().resize(static_cast<size_t>(off + t0.bytes.size()), 0);
    if (!t0.bytes.empty()) {
      std::memcpy(mtp_arena_bufs.back().data() + off, t0.bytes.data(), t0.bytes.size());
    }
    ArcjetTensorDesc td{};
    std::memcpy(td.name, t0.name.data(), t0.name.size());
    td.arena_id = cur_mtp_aid;
    td.dtype = static_cast<uint16_t>(t0.enc.dtype);
    td.layout = static_cast<uint16_t>(t0.enc.layout);
    td.ndim = t0.ndim;
    td.quant_group_size = t0.enc.group_size;
    td.reserved = encode_tensor_flags(t0.enc);
    for (int d = 0; d < 4; ++d) td.shape[d] = t0.shape[d];
    td.arena_offset = off;
    td.byte_size = t0.bytes.size();
    td.crc32c = t0.crc32c;
    out_tensors.push_back(td);
    ++i;
  }
  {
    const size_t pad_end =
        static_cast<size_t>(align_up(mtp_arena_bufs.back().size(), kArcjetTensorAlignment));
    mtp_arena_bufs.back().resize(pad_end, 0);
    out_arenas[cur_mtp_aid].byte_size = pad_end;
  }

  // Build final header + config + file offsets.
  ArcjetModelConfig out_cfg = base_cfg;
  out_cfg.mtp_num_hidden_layers = std::max<uint32_t>(out_cfg.mtp_num_hidden_layers, 1u);
  const auto& meta_kv = existing_rd.metadata_kv();

  ArcjetHeader out_hdr = existing_rd.header();
  out_hdr.flags |= header_flags::kHasMtp;
  out_hdr.model_config_offset = sizeof(ArcjetHeader);
  out_hdr.model_config_size = sizeof(ArcjetModelConfig);
  out_hdr.arena_table_offset = out_hdr.model_config_offset + sizeof(ArcjetModelConfig);
  out_hdr.arena_count = static_cast<uint32_t>(out_arenas.size());
  out_hdr.tensor_table_offset =
      out_hdr.arena_table_offset + static_cast<uint64_t>(out_arenas.size()) * sizeof(ArcjetArenaDesc);
  out_hdr.tensor_count = static_cast<uint32_t>(out_tensors.size());
  const uint64_t kv_off = out_hdr.tensor_table_offset +
                          static_cast<uint64_t>(out_tensors.size()) * sizeof(ArcjetTensorDesc);
  out_hdr.metadata_kv_offset = meta_kv.empty() ? 0 : kv_off;
  out_hdr.metadata_kv_size = meta_kv.size();
  const uint64_t meta_end = kv_off + meta_kv.size();

  uint64_t fcur = align_up(meta_end, kArcjetArenaAlignment);
  for (auto& a : out_arenas) {
    a.file_offset = fcur;
    fcur = align_up(a.file_offset + a.byte_size, kArcjetArenaAlignment);
  }

  // Write atomically to temporary file, then rename.
  const fs::path out_p(opts.output_arcjet_path);
  if (out_p.has_parent_path()) {
    std::error_code dir_ec;
    fs::create_directories(out_p.parent_path(), dir_ec);
    if (dir_ec) {
      return Result<PackReport>::Err(ErrorCode::IO_ERROR,
                                     "failed to create output directory: " + dir_ec.message());
    }
  }
  const fs::path tmp_p =
      out_p.string() + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
  std::FILE* out_fp = std::fopen(tmp_p.c_str(), "w+b");
  if (!out_fp) {
    return Result<PackReport>::Err(ErrorCode::IO_ERROR,
                                   "failed to create temp patched .arcjet: " + tmp_p.string());
  }
  std::FILE* src_fp = std::fopen(opts.existing_arcjet_path.c_str(), "rb");
  if (!src_fp) {
    std::fclose(out_fp);
    std::error_code rm_ec;
    fs::remove(tmp_p, rm_ec);
    return Result<PackReport>::Err(ErrorCode::IO_ERROR,
                                   "failed to reopen existing .arcjet: " + opts.existing_arcjet_path);
  }

  auto fail_cleanup = [&](ErrorCode ec, const std::string& msg) -> Result<PackReport> {
    std::fclose(src_fp);
    std::fclose(out_fp);
    std::error_code rm_ec;
    fs::remove(tmp_p, rm_ec);
    return Result<PackReport>::Err(ec, msg);
  };

  if (!(r = write_all_fp(out_fp, &out_hdr, sizeof(out_hdr))).ok() ||
      !(r = write_all_fp(out_fp, &out_cfg, sizeof(out_cfg))).ok() ||
      !(r = write_all_fp(out_fp, out_arenas.data(), out_arenas.size() * sizeof(ArcjetArenaDesc)))
           .ok() ||
      !(r = write_all_fp(out_fp, out_tensors.data(), out_tensors.size() * sizeof(ArcjetTensorDesc)))
           .ok() ||
      !(r = write_all_fp(out_fp, meta_kv.data(), meta_kv.size())).ok()) {
    return fail_cleanup(r.error(), r.message());
  }

  Sha256 payload_sha;
  std::vector<uint8_t> copy_buf(4ULL * 1024 * 1024);
  uint64_t prev_end = meta_end;

  for (size_t i = 0; i < out_arenas.size(); ++i) {
    auto& a = out_arenas[i];
    if (a.file_offset > prev_end) {
      r = write_zeros_fp(out_fp, a.file_offset - prev_end);
      if (!r.ok()) return fail_cleanup(r.error(), r.message());
    }
    if (i < num_preserved_arenas) {
      if (::fseeko(src_fp, static_cast<off_t>(preserved_src_offsets[i]), SEEK_SET) != 0) {
        return fail_cleanup(ErrorCode::IO_ERROR, "fseeko failed on source arena");
      }
      uint64_t rem = a.byte_size;
      while (rem > 0) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, copy_buf.size()));
        if (std::fread(copy_buf.data(), 1, take, src_fp) != take) {
          return fail_cleanup(ErrorCode::IO_ERROR, "fread failed copying preserved arena");
        }
        r = write_all_fp(out_fp, copy_buf.data(), take);
        if (!r.ok()) return fail_cleanup(r.error(), r.message());
        payload_sha.update(copy_buf.data(), take);
        rem -= take;
      }
    } else {
      const auto& mbuf = mtp_arena_bufs[i - num_preserved_arenas];
      r = write_all_fp(out_fp, mbuf.data(), mbuf.size());
      if (!r.ok()) return fail_cleanup(r.error(), r.message());
      a.crc32c = crc32c(mbuf.data(), mbuf.size(), 0);
      payload_sha.update(mbuf.data(), mbuf.size());
    }
    prev_end = a.file_offset + a.byte_size;
  }

  const auto psha = payload_sha.finish();
  std::memcpy(out_hdr.payload_sha256, psha.data(), 32);
  uint32_t dir_crc = crc32c(&out_cfg, sizeof(out_cfg), 0);
  if (!out_arenas.empty()) {
    dir_crc = crc32c(out_arenas.data(), out_arenas.size() * sizeof(ArcjetArenaDesc), dir_crc);
  }
  if (!out_tensors.empty()) {
    dir_crc = crc32c(out_tensors.data(), out_tensors.size() * sizeof(ArcjetTensorDesc), dir_crc);
  }
  out_hdr.directory_crc32c = dir_crc;
  out_hdr.header_crc32c = crc32c(&out_hdr, offsetof(ArcjetHeader, header_crc32c), 0);

  if (::fseeko(out_fp, 0, SEEK_SET) != 0) {
    return fail_cleanup(ErrorCode::IO_ERROR, "fseeko(0) failed finalizing patched .arcjet");
  }
  if (!(r = write_all_fp(out_fp, &out_hdr, sizeof(out_hdr))).ok() ||
      !(r = write_all_fp(out_fp, &out_cfg, sizeof(out_cfg))).ok() ||
      !(r = write_all_fp(out_fp, out_arenas.data(), out_arenas.size() * sizeof(ArcjetArenaDesc)))
           .ok() ||
      !(r = write_all_fp(out_fp, out_tensors.data(), out_tensors.size() * sizeof(ArcjetTensorDesc)))
           .ok()) {
    return fail_cleanup(r.error(), r.message());
  }
  if (std::fflush(out_fp) != 0) {
    return fail_cleanup(ErrorCode::IO_ERROR, "fflush failed finalizing patched .arcjet");
  }
  std::fclose(src_fp);
  std::fclose(out_fp);

  std::error_code ren_ec;
  fs::rename(tmp_p, out_p, ren_ec);
  if (ren_ec) {
    std::error_code rm_ec;
    fs::remove(tmp_p, rm_ec);
    return Result<PackReport>::Err(ErrorCode::IO_ERROR,
                                   "atomic rename failed for patched .arcjet: " + ren_ec.message());
  }

  if (opts.verify_after_pack) {
    ArcjetReader vrd;
    r = vrd.open(opts.output_arcjet_path);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
    r = vrd.verify_payloads(true);
    if (!r.ok()) return Result<PackReport>::Err(r.error(), r.message());
  }

  PackReport rep{};
  rep.arcjet_path = opts.output_arcjet_path;
  rep.arena_count = static_cast<uint32_t>(out_arenas.size());
  rep.tensor_count = static_cast<uint32_t>(out_tensors.size());
  {
    auto sz = checked_file_size(out_p);
    if (!sz.ok()) return Result<PackReport>::Err(sz.error(), sz.message());
    rep.arcjet_bytes = sz.value();
  }
  rep.peak_rss_bytes = current_peak_rss_bytes();
  log_out << "[arcjet-pack] Surgically patched MTP -> " << rep.arcjet_path << " ("
          << num_preserved_arenas << " backbone/global arena(s) preserved verbatim, "
          << mtp_arena_bufs.size() << " MTP arena(s) updated, " << rep.arcjet_bytes << " bytes)\n";
  return Result<PackReport>::Ok(std::move(rep));
}

}  // namespace arcjet::pack
