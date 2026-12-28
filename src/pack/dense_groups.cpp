#include "arcjet/dense_groups.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>

#include "arcjet/kquant_xe.h"
#include "arcjet/repack_xe.h"

namespace arcjet::pack {

namespace {

constexpr const char* kGroups[] = {
    "attn_qkv_gate",  "attn_qkv",     "attn_gate",    "ssm_out",
    "attn_q",         "attn_k",       "attn_v",       "attn_output",
    "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
};

bool is_group(const std::string& s) noexcept {
  return std::any_of(std::begin(kGroups), std::end(kGroups), [&](const char* g) { return s == g; });
}

bool has(const std::string& s, const char* needle) noexcept {
  return s.find(needle) != std::string::npos;
}

void strip_weight(std::string& s) {
  constexpr size_t n = 7;  // ".weight"
  if (s.size() > n && s.compare(s.size() - n, n, ".weight") == 0) s.resize(s.size() - n);
}

/// Splits `blk.<N>.<group>` (no `.weight`). `group_pos` is where the group starts.
bool split_block_name(const std::string& s, uint32_t& layer, size_t& group_pos) noexcept {
  if (s.compare(0, 4, "blk.") != 0) return false;
  size_t i = 4;
  uint32_t v = 0;
  for (; i < s.size() && s[i] >= '0' && s[i] <= '9'; ++i) {
    if (i >= 4 + 6) return false;
    v = v * 10u + static_cast<uint32_t>(s[i] - '0');
  }
  if (i == 4 || i >= s.size() || s[i] != '.') return false;
  layer = v;
  group_pos = i + 1;
  return true;
}

Result<DtypeOverride> bad_override(const std::string& msg) {
  return Result<DtypeOverride>::Err(ErrorCode::INVALID_ARGUMENT, "--dtype-override " + msg);
}

uint16_t required_col_divisor(const DtypeOverride& o) noexcept {
  if (o.w8_fake_quant != W8ContainerMode::NONE) {
    switch (o.w8_fake_quant) {
      case W8ContainerMode::W4_ZP_G64:
      case W8ContainerMode::W5_ZP_G64:
      case W8ContainerMode::W6_ZP_G64:
      case W8ContainerMode::W4_SYM_G64:
      case W8ContainerMode::W5_SYM_G64:
      case W8ContainerMode::W6_SYM_G64:
        return 64;
      default:
        return 32;
    }
  }
  if (o.dtype == ArcjetDType::W5_XE) return 64;
  if (o.dtype == ArcjetDType::W6_XE) return (o.group_size == 32u) ? 32 : 64;
  if (o.dtype == ArcjetDType::Q5_K_XE || o.dtype == ArcjetDType::Q6_K_XE) return 256;
  return 1;
}

struct ErrorSum {
  double err = 0.0;
  void add(const float* ref, const std::vector<float>& got) noexcept {
    for (size_t i = 0; i < got.size(); ++i) {
      const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
      err += d * d;
    }
  }
};

struct ProbeFormat {
  const char* label;
  ArcjetDType dtype;
  bool search;
  W8ContainerMode w8_mode;
};

constexpr ProbeFormat kFormats[] = {
    {"W8", ArcjetDType::W8_XE, false, W8ContainerMode::NONE},
    {"Q6 absmax", ArcjetDType::Q6_K_XE, false, W8ContainerMode::NONE},
    {"Q6 search", ArcjetDType::Q6_K_XE, true, W8ContainerMode::NONE},
    {"Q5 absmax", ArcjetDType::Q5_K_XE, false, W8ContainerMode::NONE},
    {"Q5 search", ArcjetDType::Q5_K_XE, true, W8ContainerMode::NONE},
    {"W6_ZP32", ArcjetDType::W8_XE, false, W8ContainerMode::W6_ZP_G32},
    {"W5_ZP32", ArcjetDType::W8_XE, false, W8ContainerMode::W5_ZP_G32},
    {"W4 mse", ArcjetDType::W4_XE, true, W8ContainerMode::NONE},
};
constexpr size_t kNumFormats = std::size(kFormats);
constexpr size_t kQ6Search = 2, kQ5Search = 4;

struct ProbeStats {
  uint64_t tensors = 0;
  uint64_t weights = 0;
  uint64_t bytes_w8 = 0, bytes_q6 = 0, bytes_q5 = 0;
  uint64_t superblocks = 0;
  uint64_t subnormal_q6 = 0, subnormal_q5 = 0;
  double power = 0.0;
  double err[kNumFormats]{};
  double sum_rel2[kNumFormats]{};  // Sum over tensors of relative squared error
  double worst[kNumFormats]{};

  double rel(size_t f) const noexcept { return power > 0.0 ? std::sqrt(err[f] / power) : 0.0; }

  void merge(const ProbeStats& o) noexcept {
    tensors += o.tensors;
    weights += o.weights;
    bytes_w8 += o.bytes_w8;
    bytes_q6 += o.bytes_q6;
    bytes_q5 += o.bytes_q5;
    superblocks += o.superblocks;
    subnormal_q6 += o.subnormal_q6;
    subnormal_q5 += o.subnormal_q5;
    power += o.power;
    for (size_t f = 0; f < kNumFormats; ++f) {
      err[f] += o.err[f];
      sum_rel2[f] += o.sum_rel2[f];
      worst[f] = std::max(worst[f], o.worst[f]);
    }
  }
};

/// Counts superblocks whose FP16 `d` is a nonzero subnormal in the last plane.
uint64_t count_subnormal_d(ArcjetDType dt, const std::vector<uint8_t>& packed, uint64_t rows,
                           uint64_t cols) noexcept {
  const uint64_t n = (rows + 7) / 8 * 8 * ((cols + 255) / 256);
  const uint64_t stride = dt == ArcjetDType::Q5_K_XE ? 4 : 2;
  const uint8_t* p = packed.data() + packed.size() - n * stride;
  uint64_t count = 0;
  for (uint64_t i = 0; i < n; ++i) {
    uint16_t d = 0;
    std::memcpy(&d, p + i * stride, 2);
    count += (d != 0 && (d & 0x7C00u) == 0) ? 1 : 0;
  }
  return count;
}

Result<ProbeStats> probe_tensor(const std::vector<float>& w, uint64_t rows, uint64_t cols,
                                const DenseProbeOptions& opts) {
  constexpr uint64_t kChunk = 64;
  const uint64_t chunks = (rows + kChunk - 1) / kChunk;
  std::vector<ProbeStats> part(chunks);
  std::vector<Result<void>> status(chunks, Result<void>::Ok());
  parallel_chunks(opts.threads, chunks, 1, [&](uint64_t begin, uint64_t end) {
    std::vector<uint8_t> packed;
    std::vector<float> got;
    for (uint64_t c = begin; c < end; ++c) {
      const uint64_t r0 = c * kChunk, n = std::min(kChunk, rows - r0);
      const float* src = w.data() + r0 * cols;
      ProbeStats& st = part[c];
      for (uint64_t i = 0; i < n * cols; ++i) {
        st.power += static_cast<double>(src[i]) * static_cast<double>(src[i]);
      }
      for (size_t f = 0; f < kNumFormats; ++f) {
        const auto& fmt = kFormats[f];
        QuantizeOptions qo{};
        qo.kquant_search = fmt.search;
        qo.awq_mse = fmt.search;
        qo.w8_fake_quant = fmt.w8_mode;
        qo.zp_no_subnormal = true;
        const uint16_t gs = (fmt.dtype == ArcjetDType::W8_XE && fmt.w8_mode == W8ContainerMode::NONE)
                                ? opts.w8_group_size
                                : 32;
        auto r = quantize_f32_to_xe(fmt.dtype, gs, n, cols, src, packed, qo);
        if (r.ok()) r = dequant_xe_to_f32(fmt.dtype, gs, n, cols, packed.data(), got);
        if (!r.ok()) {
          status[c] = r;
          return;
        }
        ErrorSum e;
        e.add(src, got);
        st.err[f] = e.err;
        if (f == kQ6Search) st.subnormal_q6 = count_subnormal_d(fmt.dtype, packed, n, cols);
        if (f == kQ5Search) st.subnormal_q5 = count_subnormal_d(fmt.dtype, packed, n, cols);
      }
    }
  });
  ProbeStats out;
  for (uint64_t c = 0; c < chunks; ++c) {
    if (!status[c].ok()) return Result<ProbeStats>::Err(status[c].error(), status[c].message());
    out.merge(part[c]);
  }
  out.tensors = 1;
  out.weights = rows * cols;
  out.superblocks = rows * ((cols + 255) / 256);
  out.bytes_w8 = xe_packed_matrix_bytes(ArcjetDType::W8_XE, rows, cols, opts.w8_group_size);
  out.bytes_q6 = xe_packed_matrix_bytes(ArcjetDType::Q6_K_XE, rows, cols, 256);
  out.bytes_q5 = xe_packed_matrix_bytes(ArcjetDType::Q5_K_XE, rows, cols, 256);
  for (size_t f = 0; f < kNumFormats; ++f) {
    out.worst[f] = out.rel(f);
    out.sum_rel2[f] = out.worst[f] * out.worst[f];
  }
  return Result<ProbeStats>::Ok(out);
}

void print_errors(std::ostream& out, const std::string& name, const ProbeStats& s) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), "%-28s %4llu", name.c_str(),
                static_cast<unsigned long long>(s.tensors));
  out << buf;
  for (size_t f = 0; f < kNumFormats; ++f) {
    std::snprintf(buf, sizeof(buf), " %9.4f", 100.0 * s.rel(f));
    out << buf;
  }
}

}  // namespace

Result<DtypeOverride> parse_dtype_override(const std::string& spec) {
  const size_t eq = spec.find('=');
  if (eq == std::string::npos) {
    return bad_override(
        "needs <tensor>=<w8|q5_k|q6_k|w4_zp_g32|w5_zp_g32|w5_zp_g64|w6_zp_g32|w6_zp_g64|"
        "w5_sym_g64|w6_sym_g64>: '" +
        spec + "'");
  }
  DtypeOverride o;
  o.target = spec.substr(0, eq);
  strip_weight(o.target);
  const std::string dt = spec.substr(eq + 1);
  if (dt == "q5_k") {
    o.dtype = ArcjetDType::Q5_K_XE;
  } else if (dt == "q6_k") {
    o.dtype = ArcjetDType::Q6_K_XE;
  } else if (dt == "w8") {
    o.dtype = ArcjetDType::W8_XE;
  } else if (dt == "w4_zp_g32") {
    o.dtype = ArcjetDType::W8_XE;
    o.w8_fake_quant = W8ContainerMode::W4_ZP_G32;
  } else if (dt == "w4_zp_g64") {
    o.dtype = ArcjetDType::W8_XE;
    o.w8_fake_quant = W8ContainerMode::W4_ZP_G64;
  } else if (dt == "w5_zp_g32") {
    o.dtype = ArcjetDType::W8_XE;
    o.w8_fake_quant = W8ContainerMode::W5_ZP_G32;
  } else if (dt == "w5_zp_g64") {
    o.dtype = ArcjetDType::W8_XE;
    o.w8_fake_quant = W8ContainerMode::W5_ZP_G64;
  } else if (dt == "w6_zp_g32") {
    o.dtype = ArcjetDType::W8_XE;
    o.w8_fake_quant = W8ContainerMode::W6_ZP_G32;
  } else if (dt == "w6_zp_g64") {
    o.dtype = ArcjetDType::W8_XE;
    o.w8_fake_quant = W8ContainerMode::W6_ZP_G64;
  } else if (dt == "w4_sym_g32") {
    o.dtype = ArcjetDType::W8_XE;
    o.w8_fake_quant = W8ContainerMode::W4_SYM_G32;
  } else if (dt == "w4_sym_g64") {
    o.dtype = ArcjetDType::W8_XE;
    o.w8_fake_quant = W8ContainerMode::W4_SYM_G64;
  } else if (dt == "w5_sym_g32") {
    o.dtype = ArcjetDType::W8_XE;
    o.w8_fake_quant = W8ContainerMode::W5_SYM_G32;
  } else if (dt == "w5_sym_g64") {
    o.dtype = ArcjetDType::W8_XE;
    o.w8_fake_quant = W8ContainerMode::W5_SYM_G64;
  } else if (dt == "w6_sym_g32") {
    o.dtype = ArcjetDType::W8_XE;
    o.w8_fake_quant = W8ContainerMode::W6_SYM_G32;
  } else if (dt == "w6_sym_g64") {
    o.dtype = ArcjetDType::W8_XE;
    o.w8_fake_quant = W8ContainerMode::W6_SYM_G64;
  } else if (dt == "w6_xe_zp_g32") {
    o.dtype = ArcjetDType::W6_XE;
    o.group_size = 32;
    o.has_zero_point = true;
  } else if (dt == "w6_xe_zp_g64") {
    o.dtype = ArcjetDType::W6_XE;
    o.group_size = 64;
    o.has_zero_point = true;
  } else if (dt == "w6_xe_sym_g32") {
    o.dtype = ArcjetDType::W6_XE;
    o.group_size = 32;
    o.has_zero_point = false;
  } else if (dt == "w6_xe_sym_g64") {
    o.dtype = ArcjetDType::W6_XE;
    o.group_size = 64;
    o.has_zero_point = false;
  } else if (dt == "w5_xe_zp_g32") {
    o.dtype = ArcjetDType::W5_XE;
    o.group_size = 32;
    o.has_zero_point = true;
  } else if (dt == "w5_xe_zp_g64") {
    o.dtype = ArcjetDType::W5_XE;
    o.group_size = 64;
    o.has_zero_point = true;
  } else if (dt == "w5_xe_sym_g32") {
    o.dtype = ArcjetDType::W5_XE;
    o.group_size = 32;
    o.has_zero_point = false;
  } else if (dt == "w5_xe_sym_g64") {
    o.dtype = ArcjetDType::W5_XE;
    o.group_size = 64;
    o.has_zero_point = false;
  } else {
    return bad_override(
        "dtype must be w8, q5_k, q6_k, w{5,6}_xe_{zp,sym}_g{32,64}, w{4,5,6}_zp_g{32,64}, or "
        "w{4,5,6}_sym_g{32,64}, got '" +
        dt + "'");
  }

  uint32_t layer = 0;
  size_t pos = 0;
  (void)split_block_name(o.target, layer, pos);
  const std::string group = o.target.substr(pos);
  if (is_group(group)) return Result<DtypeOverride>::Ok(std::move(o));
  if (has(group, "hc_")) return bad_override("refuses Hyper-Connection tensor '" + o.target + "'");
  if (group == "output" || group == "token_embd") {
    return bad_override("refuses the LM head / embedding '" + o.target + "'");
  }
  if (has(group, "ffn_gate_inp")) return bad_override("refuses MoE router '" + o.target + "'");
  if (has(group, "_exps")) return bad_override("refuses routed expert tensor '" + o.target + "'");
  std::string known;
  for (const char* g : kGroups) known += std::string(known.empty() ? "" : ", ") + g;
  return bad_override("does not know tensor '" + o.target + "' (known: " + known + ")");
}

const DtypeOverride* find_dtype_override(const std::vector<DtypeOverride>& overrides,
                                         const std::string& name, uint32_t num_layers) noexcept {
  constexpr size_t kSuffix = 7;  // ".weight"
  uint32_t layer = 0;
  size_t pos = 0;
  if (overrides.empty() || !split_block_name(name, layer, pos) || layer >= num_layers ||
      name.size() < pos + kSuffix || name.compare(name.size() - kSuffix, kSuffix, ".weight") != 0) {
    return nullptr;
  }
  const size_t end = name.size() - kSuffix;
  for (auto it = overrides.rbegin(); it != overrides.rend(); ++it) {
    if (name.compare(pos, end - pos, it->target) == 0 || name.compare(0, end, it->target) == 0) {
      return &*it;
    }
  }
  return nullptr;
}

std::vector<DenseSource> list_dense_sources(const SafetensorsReader& sr,
                                            uint32_t num_layers,
                                            bool split_qkvz) {
  std::vector<DenseSource> out;
  for (const auto& t : sr.tensors()) {
    if (t.shape.size() != 2) continue;
    DenseSource d;
    d.src = &t;
    d.name = canonicalize_safetensors_name(t.name, num_layers);
    // Unless `--split-qkvz` is set, HF's `in_proj_qkv` + `in_proj_z` fuse into `attn_qkv_gate`.
    constexpr const char* kQkv = "linear_attn.in_proj_qkv.weight";
    constexpr const char* kZ = "linear_attn.in_proj_z.weight";
    if (!split_qkvz) {
      const size_t at = t.name.rfind(kQkv);
      if (at != std::string::npos && at + std::strlen(kQkv) == t.name.size()) {
        d.below = sr.find_tensor(t.name.substr(0, at) + kZ);
        if (d.below) d.name = d.name.substr(0, d.name.rfind("attn_qkv")) + "attn_qkv_gate.weight";
      } else {
        const size_t atz = t.name.rfind(kZ);
        if (atz != std::string::npos && atz + std::strlen(kZ) == t.name.size() &&
            sr.find_tensor(t.name.substr(0, atz) + kQkv) != nullptr) {
          continue;  // Fused into attn_qkv_gate above
        }
      }
    }
    uint32_t layer = 0;
    size_t pos = 0;
    d.group = d.name;
    strip_weight(d.group);
    if (!split_block_name(d.group, layer, pos) || layer >= num_layers) continue;
    d.group.erase(0, pos);
    if (is_group(d.group)) out.push_back(std::move(d));
  }
  return out;
}

Result<void> check_dtype_overrides(const std::vector<DtypeOverride>& overrides,
                                   const SafetensorsReader& sr,
                                   uint32_t num_layers,
                                   bool split_qkvz) {
  if (overrides.empty()) return Result<void>::Ok();
  const auto sources = list_dense_sources(sr, num_layers, split_qkvz);
  for (size_t i = 0; i < overrides.size(); ++i) {
    const auto& o = overrides[i];
    for (size_t j = 0; j < i; ++j) {
      if (overrides[j].target == o.target) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "--dtype-override given twice for '" + o.target + "'");
      }
    }
    bool matched = false;
    const uint16_t div = required_col_divisor(o);
    for (const auto& s : sources) {
      if (!find_dtype_override({o}, s.name, num_layers)) continue;
      matched = true;
      if (div > 1 && (s.src->shape[1] % div) != 0) {
        return Result<void>::Err(
            ErrorCode::INVALID_ARGUMENT,
            "target override requires column count divisible by " + std::to_string(div) + ": " +
                s.name);
      }
    }
    if (!matched) {
      std::string hint;
      if (!split_qkvz && (has(o.target, "attn_qkv") || has(o.target, "attn_gate")) &&
          !has(o.target, "attn_qkv_gate")) {
        hint = " (pass --split-qkvz to target attn_qkv / attn_gate independently)";
      } else if (split_qkvz && has(o.target, "attn_qkv_gate")) {
        hint = " (--split-qkvz splits attn_qkv_gate into attn_qkv and attn_gate)";
      }
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "--dtype-override matches no backbone tensor: '" + o.target + "'" +
                                   hint);
    }
  }
  return Result<void>::Ok();
}

Result<void> probe_dense_groups(const DenseProbeOptions& opts, std::ostream& out) {
  SafetensorsReader sr;
  auto r = sr.open(opts.input_path);
  if (!r.ok()) return r;
  const ArcjetModelConfig cfg = sr.model_config();
  const auto sources = list_dense_sources(sr, cfg.num_hidden_layers, opts.split_qkvz);
  if (sources.empty()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "no dense-group tensors in " + opts.input_path);
  }
  out << "[probe-dense] " << sources.size() << " tensors, " << opts.threads
      << " thread(s). Relative reconstruction error in percent; no pack is written.\n";
  out << "tensor / group                  n";
  char buf[256];
  for (const auto& f : kFormats) {
    std::snprintf(buf, sizeof(buf), " %9s", f.label);
    out << buf;
  }
  out << "\n";

  std::map<std::string, ProbeStats> groups;
  for (const auto& s : sources) {
    auto a = sr.read_tensor_as_f32(s.src->name);
    if (!a.ok()) return Result<void>::Err(a.error(), a.message());
    std::vector<float> w = std::move(a.value());
    uint64_t rows = s.src->shape[0];
    const uint64_t cols = s.src->shape[1];
    if (s.below) {
      auto b = sr.read_tensor_as_f32(s.below->name);
      if (!b.ok()) return Result<void>::Err(b.error(), b.message());
      if (s.below->shape.size() != 2 || s.below->shape[1] != cols) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "mismatched columns in " + s.below->name);
      }
      w.insert(w.end(), b.value().begin(), b.value().end());
      rows += s.below->shape[0];
    }
    permute_deltanet_vheads(s.name, cfg, w, rows, cols);
    auto st = probe_tensor(w, rows, cols, opts);
    if (!st.ok()) return Result<void>::Err(st.error(), st.message());
    if (opts.per_tensor) {
      print_errors(out, s.name, st.value());
      out << "\n";
      out.flush();
    }
    groups[s.group].merge(st.value());
  }

  if (opts.per_tensor) out << "-- groups --\n";
  for (const char* g : kGroups) {
    if (groups.count(g) == 0) continue;
    print_errors(out, g, groups[g]);
    out << "\n";
  }
  std::snprintf(buf, sizeof(buf), "\n%-15s %12s %12s %12s %10s %10s %10s %8s %8s\n", "group",
                "W8 bytes", "Q6 saves", "Q5 saves", "sum e^2 Q6", "sum e^2 Q5", "sum e^2 W4",
                "subn Q6", "subn Q5");
  out << buf;
  for (const char* g : kGroups) {
    if (groups.count(g) == 0) continue;
    const ProbeStats& s = groups[g];
    const double sb = static_cast<double>(std::max<uint64_t>(s.superblocks, 1));
    std::snprintf(buf, sizeof(buf),
                  "%-15s %12llu %12lld %12lld %10.3e %10.3e %10.3e %7.1f%% %7.1f%%\n",
                  g, static_cast<unsigned long long>(s.bytes_w8),
                  static_cast<long long>(s.bytes_w8) - static_cast<long long>(s.bytes_q6),
                  static_cast<long long>(s.bytes_w8) - static_cast<long long>(s.bytes_q5),
                  s.sum_rel2[kQ6Search], s.sum_rel2[kQ5Search], s.sum_rel2[kNumFormats - 1],
                  100.0 * static_cast<double>(s.subnormal_q6) / sb,
                  100.0 * static_cast<double>(s.subnormal_q5) / sb);
    out << buf;
  }
  return Result<void>::Ok();
}

Result<void> compute_and_apply_shexp_smooth(uint64_t hidden_size,
                                            uint64_t inter_size,
                                            std::vector<float>& w_gate,
                                            std::vector<float>& w_up,
                                            std::vector<float>& w_down,
                                            std::vector<float>* down_imatrix,
                                            std::vector<float>* out_col_scales,
                                            std::vector<uint32_t>* out_col_perm) {
  if (hidden_size == 0 || inter_size == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "shexp_smooth requires non-zero dimensions");
  }
  const size_t expected_gu = static_cast<size_t>(inter_size * hidden_size);
  const size_t expected_dn = static_cast<size_t>(hidden_size * inter_size);
  if (w_gate.size() != expected_gu || w_up.size() != expected_gu || w_down.size() != expected_dn) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "shexp_smooth tensor size mismatch");
  }
  if (down_imatrix != nullptr && !down_imatrix->empty() &&
      down_imatrix->size() != static_cast<size_t>(inter_size)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "shexp_smooth down_imatrix size mismatch");
  }
  const size_t I = static_cast<size_t>(inter_size);
  const size_t H = static_cast<size_t>(hidden_size);

  // 1. Compute per-column RMS of w_down[:, j] and row max-abs of w_up[j, :] in FP64.
  std::vector<double> d_rms(I, 0.0);
  std::vector<double> u_amax(I, 0.0);
  for (size_t j = 0; j < I; ++j) {
    double sum_sq = 0.0;
    for (size_t m = 0; m < H; ++m) {
      const double v = static_cast<double>(w_down[m * I + j]);
      sum_sq += v * v;
    }
    d_rms[j] = std::sqrt(sum_sq / static_cast<double>(H));

    double am = 0.0;
    const float* urow = w_up.data() + j * H;
    for (size_t k = 0; k < H; ++k) {
      am = std::max(am, std::fabs(static_cast<double>(urow[k])));
    }
    u_amax[j] = am;
  }

  double log_sum = 0.0;
  size_t nz_cnt = 0;
  for (size_t j = 0; j < I; ++j) {
    if (d_rms[j] > 1e-8) {
      log_sum += std::log(d_rms[j]);
      ++nz_cnt;
    }
  }
  const double d_geo = (nz_cnt > 0) ? std::exp(log_sum / static_cast<double>(nz_cnt)) : 1.0;

  // Equalize w_down columns via diagonal S: up[j,:] *= s_j, down[:,j] /= s_j.
  // Guard s_j in [1/16, 16] and keep w_up rows well inside finite/normal FP16 range.
  std::vector<double> scale(I, 1.0);
  for (size_t j = 0; j < I; ++j) {
    if (d_rms[j] <= 1e-8 || u_amax[j] <= 1e-8) {
      scale[j] = 1.0;
      continue;
    }
    double s = std::clamp(d_rms[j] / d_geo, 1.0 / 16.0, 16.0);
    if (u_amax[j] * s > 64.0) s = std::max(1.0 / 16.0, 64.0 / u_amax[j]);
    if (u_amax[j] * s < 1e-3) s = std::min(16.0, 1e-3 / u_amax[j]);
    scale[j] = s;
  }

  // Apply diagonal scaling S in FP64 and compute post-scaling column peak energy for permutation P.
  std::vector<double> w_up_scaled(expected_gu);
  std::vector<double> w_dn_scaled(expected_dn);
  for (size_t j = 0; j < I; ++j) {
    const double s = scale[j];
    const float* urow = w_up.data() + j * H;
    double* dst_u = w_up_scaled.data() + j * H;
    for (size_t k = 0; k < H; ++k) {
      dst_u[k] = static_cast<double>(urow[k]) * s;
    }
  }
  std::vector<double> sort_key(I, 0.0);
  const bool has_imat = (down_imatrix != nullptr && down_imatrix->size() == I);
  for (size_t j = 0; j < I; ++j) {
    const double inv_s = 1.0 / scale[j];
    double peak = 0.0;
    for (size_t m = 0; m < H; ++m) {
      const double v = static_cast<double>(w_down[m * I + j]) * inv_s;
      w_dn_scaled[m * I + j] = v;
      peak = std::max(peak, std::fabs(v));
    }
    const double h_eff = has_imat
                             ? (scale[j] * scale[j] *
                                std::max(0.0, static_cast<double>((*down_imatrix)[j])))
                             : 1.0;
    sort_key[j] = peak * peak * std::max(h_eff, 1e-12);
  }

  // 2. Sort channels descending by sort_key so adjacent g32/g64 columns in w_down have matching
  //    dynamic range / importance. Apply identical permutation P to gate rows, up rows, down cols.
  std::vector<size_t> perm(I);
  std::iota(perm.begin(), perm.end(), 0u);
  std::stable_sort(perm.begin(), perm.end(),
                   [&](size_t a, size_t b) { return sort_key[a] > sort_key[b]; });

  std::vector<float> new_gate(expected_gu);
  std::vector<float> new_up(expected_gu);
  std::vector<float> new_down(expected_dn);
  for (size_t p = 0; p < I; ++p) {
    const size_t old_j = perm[p];
    std::memcpy(new_gate.data() + p * H, w_gate.data() + old_j * H, H * sizeof(float));
    const double* src_u = w_up_scaled.data() + old_j * H;
    float* dst_u = new_up.data() + p * H;
    for (size_t k = 0; k < H; ++k) {
      dst_u[k] = static_cast<float>(src_u[k]);
    }
  }
  for (size_t m = 0; m < H; ++m) {
    const double* src_row = w_dn_scaled.data() + m * I;
    float* dst_row = new_down.data() + m * I;
    for (size_t p = 0; p < I; ++p) {
      dst_row[p] = static_cast<float>(src_row[perm[p]]);
    }
  }

  w_gate = std::move(new_gate);
  w_up = std::move(new_up);
  w_down = std::move(new_down);

  if (has_imat) {
    std::vector<float> new_imat(I);
    for (size_t p = 0; p < I; ++p) {
      const size_t old_j = perm[p];
      const double s = scale[old_j];
      new_imat[p] = static_cast<float>(static_cast<double>((*down_imatrix)[old_j]) * s * s);
    }
    *down_imatrix = std::move(new_imat);
  }
  if (out_col_scales != nullptr) {
    out_col_scales->resize(I);
    for (size_t j = 0; j < I; ++j) (*out_col_scales)[j] = static_cast<float>(scale[j]);
  }
  if (out_col_perm != nullptr) {
    out_col_perm->resize(I);
    for (size_t p = 0; p < I; ++p) (*out_col_perm)[p] = static_cast<uint32_t>(perm[p]);
  }
  return Result<void>::Ok();
}

Result<void> compute_and_apply_ssm_norm_smooth_shared(uint64_t hidden_size,
                                                      uint64_t num_v_heads,
                                                      uint64_t head_v_dim,
                                                      std::vector<float>& ssm_norm,
                                                      std::vector<float>& w_ssm_out,
                                                      std::vector<float>* out_imatrix,
                                                      std::vector<float>* out_col_scales) {
  const uint64_t v_dim = num_v_heads * head_v_dim;
  if (hidden_size == 0 || num_v_heads == 0 || head_v_dim == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "ssm_norm_smooth_shared requires non-zero dimensions");
  }
  if (ssm_norm.size() != static_cast<size_t>(head_v_dim) ||
      w_ssm_out.size() != static_cast<size_t>(hidden_size * v_dim)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "ssm_norm_smooth_shared tensor size mismatch");
  }
  if (out_imatrix != nullptr && !out_imatrix->empty() &&
      out_imatrix->size() != static_cast<size_t>(v_dim)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "ssm_norm_smooth_shared out_imatrix size mismatch");
  }

  const size_t H = static_cast<size_t>(hidden_size);
  const size_t NV = static_cast<size_t>(num_v_heads);
  const size_t DV = static_cast<size_t>(head_v_dim);
  const size_t V = static_cast<size_t>(v_dim);

  // Per-offset RMS aggregated across all rows and all V-heads in FP64.
  std::vector<double> col_rms(DV, 0.0);
  for (size_t d = 0; d < DV; ++d) {
    double sum_sq = 0.0;
    for (size_t m = 0; m < H; ++m) {
      const float* row = w_ssm_out.data() + m * V;
      for (size_t hv = 0; hv < NV; ++hv) {
        const double val = static_cast<double>(row[hv * DV + d]);
        sum_sq += val * val;
      }
    }
    col_rms[d] = std::sqrt(sum_sq / static_cast<double>(H * NV));
  }

  double log_sum = 0.0;
  size_t nz_cnt = 0;
  for (size_t d = 0; d < DV; ++d) {
    if (col_rms[d] > 1e-8 && std::fabs(static_cast<double>(ssm_norm[d])) > 1e-8) {
      log_sum += std::log(col_rms[d]);
      ++nz_cnt;
    }
  }
  const double geo = (nz_cnt > 0) ? std::exp(log_sum / static_cast<double>(nz_cnt)) : 1.0;

  std::vector<double> scale(DV, 1.0);
  for (size_t d = 0; d < DV; ++d) {
    if (col_rms[d] > 1e-8 && std::fabs(static_cast<double>(ssm_norm[d])) > 1e-8) {
      scale[d] = std::clamp(col_rms[d] / geo, 1.0 / 16.0, 16.0);
    }
  }

  for (size_t d = 0; d < DV; ++d) {
    ssm_norm[d] = static_cast<float>(static_cast<double>(ssm_norm[d]) * scale[d]);
  }
  for (size_t m = 0; m < H; ++m) {
    float* row = w_ssm_out.data() + m * V;
    for (size_t hv = 0; hv < NV; ++hv) {
      for (size_t d = 0; d < DV; ++d) {
        row[hv * DV + d] =
            static_cast<float>(static_cast<double>(row[hv * DV + d]) / scale[d]);
      }
    }
  }
  if (out_imatrix != nullptr && out_imatrix->size() == V) {
    for (size_t hv = 0; hv < NV; ++hv) {
      for (size_t d = 0; d < DV; ++d) {
        const size_t col = hv * DV + d;
        (*out_imatrix)[col] =
            static_cast<float>(static_cast<double>((*out_imatrix)[col]) * scale[d] * scale[d]);
      }
    }
  }
  if (out_col_scales != nullptr) {
    out_col_scales->resize(V);
    for (size_t hv = 0; hv < NV; ++hv) {
      for (size_t d = 0; d < DV; ++d) {
        (*out_col_scales)[hv * DV + d] = static_cast<float>(scale[d]);
      }
    }
  }
  return Result<void>::Ok();
}

Result<void> compute_and_apply_ssm_norm_untie_smooth(uint64_t hidden_size,
                                                     uint64_t num_v_heads,
                                                     uint64_t head_v_dim,
                                                     const std::vector<float>& ssm_norm_shared,
                                                     std::vector<float>& ssm_norm_untied_out,
                                                     std::vector<float>& w_ssm_out,
                                                     std::vector<float>* out_imatrix,
                                                     std::vector<float>* out_col_scales) {
  const uint64_t v_dim = num_v_heads * head_v_dim;
  if (hidden_size == 0 || num_v_heads == 0 || head_v_dim == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "ssm_norm_untie_smooth requires non-zero dimensions");
  }
  if (ssm_norm_shared.size() != static_cast<size_t>(head_v_dim) ||
      w_ssm_out.size() != static_cast<size_t>(hidden_size * v_dim)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "ssm_norm_untie_smooth tensor size mismatch");
  }
  if (out_imatrix != nullptr && !out_imatrix->empty() &&
      out_imatrix->size() != static_cast<size_t>(v_dim)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "ssm_norm_untie_smooth out_imatrix size mismatch");
  }

  const size_t H = static_cast<size_t>(hidden_size);
  const size_t DV = static_cast<size_t>(head_v_dim);
  const size_t V = static_cast<size_t>(v_dim);

  // Per-channel RMS across all 4096 columns of w_ssm_out in FP64.
  std::vector<double> col_rms(V, 0.0);
  for (size_t j = 0; j < V; ++j) {
    double sum_sq = 0.0;
    for (size_t m = 0; m < H; ++m) {
      const double val = static_cast<double>(w_ssm_out[m * V + j]);
      sum_sq += val * val;
    }
    col_rms[j] = std::sqrt(sum_sq / static_cast<double>(H));
  }

  double log_sum = 0.0;
  size_t nz_cnt = 0;
  for (size_t j = 0; j < V; ++j) {
    if (col_rms[j] > 1e-8 && std::fabs(static_cast<double>(ssm_norm_shared[j % DV])) > 1e-8) {
      log_sum += std::log(col_rms[j]);
      ++nz_cnt;
    }
  }
  const double geo = (nz_cnt > 0) ? std::exp(log_sum / static_cast<double>(nz_cnt)) : 1.0;

  std::vector<double> scale(V, 1.0);
  ssm_norm_untied_out.resize(V);
  for (size_t j = 0; j < V; ++j) {
    const double base_norm = static_cast<double>(ssm_norm_shared[j % DV]);
    if (col_rms[j] > 1e-8 && std::fabs(base_norm) > 1e-8) {
      scale[j] = std::clamp(col_rms[j] / geo, 1.0 / 16.0, 16.0);
    }
    ssm_norm_untied_out[j] = static_cast<float>(base_norm * scale[j]);
  }

  for (size_t m = 0; m < H; ++m) {
    float* row = w_ssm_out.data() + m * V;
    for (size_t j = 0; j < V; ++j) {
      row[j] = static_cast<float>(static_cast<double>(row[j]) / scale[j]);
    }
  }
  if (out_imatrix != nullptr && out_imatrix->size() == V) {
    for (size_t j = 0; j < V; ++j) {
      (*out_imatrix)[j] =
          static_cast<float>(static_cast<double>((*out_imatrix)[j]) * scale[j] * scale[j]);
    }
  }
  if (out_col_scales != nullptr) {
    out_col_scales->resize(V);
    for (size_t j = 0; j < V; ++j) (*out_col_scales)[j] = static_cast<float>(scale[j]);
  }
  return Result<void>::Ok();
}

}  // namespace arcjet::pack
