#include "arcjet/autoround.h"

#include "arcjet/repack_xe.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace arcjet::pack {

namespace {

bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
  out = a * b;
  return true;
}

uint64_t ceil_div_8(uint64_t v) noexcept { return v / 8ULL + ((v % 8ULL) != 0 ? 1ULL : 0ULL); }

bool parse_int_tensor(const SafetensorsReader& sr,
                      const SafetensorsTensorInfo& info,
                      std::vector<int64_t>& out) {
  if (info.dtype != SafetensorsDType::I32 && info.dtype != SafetensorsDType::U32 &&
      info.dtype != SafetensorsDType::I16 && info.dtype != SafetensorsDType::U16 &&
      info.dtype != SafetensorsDType::I8 && info.dtype != SafetensorsDType::U8) {
    return false;
  }
  const size_t eb = safetensors_dtype_bytes(info.dtype);
  if (eb == 0 || (info.byte_size % eb) != 0) return false;
  std::vector<uint8_t> raw(static_cast<size_t>(info.byte_size));
  if (!sr.read_tensor_bytes(info, 0, raw.data(), raw.size()).ok()) return false;
  const size_t n = raw.size() / eb;
  out.resize(n);
  for (size_t i = 0; i < n; ++i) {
    int64_t v = 0;
    if (info.dtype == SafetensorsDType::I32) {
      int32_t t = 0;
      std::memcpy(&t, raw.data() + i * 4, 4);
      v = t;
    } else if (info.dtype == SafetensorsDType::U32) {
      uint32_t t = 0;
      std::memcpy(&t, raw.data() + i * 4, 4);
      v = static_cast<int64_t>(t);
    } else if (info.dtype == SafetensorsDType::I16) {
      int16_t t = 0;
      std::memcpy(&t, raw.data() + i * 2, 2);
      v = t;
    } else if (info.dtype == SafetensorsDType::U16) {
      uint16_t t = 0;
      std::memcpy(&t, raw.data() + i * 2, 2);
      v = t;
    } else if (info.dtype == SafetensorsDType::I8) {
      int8_t t = 0;
      std::memcpy(&t, raw.data() + i, 1);
      v = t;
    } else {
      uint8_t t = 0;
      std::memcpy(&t, raw.data() + i, 1);
      v = t;
    }
    out[i] = v;
  }
  return true;
}

Result<std::vector<float>> read_float_tensor(const SafetensorsReader& sr,
                                             const SafetensorsTensorInfo& info) {
  if (info.dtype != SafetensorsDType::F32 && info.dtype != SafetensorsDType::F16 &&
      info.dtype != SafetensorsDType::BF16) {
    return Result<std::vector<float>>::Err(ErrorCode::UNSUPPORTED,
                                           "unsupported scale dtype for " + info.name);
  }
  const size_t eb = safetensors_dtype_bytes(info.dtype);
  if (eb == 0 || (info.byte_size % eb) != 0) {
    return Result<std::vector<float>>::Err(ErrorCode::CORRUPT_FORMAT,
                                           "bad byte size for float tensor " + info.name);
  }
  std::vector<uint8_t> raw(static_cast<size_t>(info.byte_size));
  auto r = sr.read_tensor_bytes(info, 0, raw.data(), raw.size());
  if (!r.ok()) return Result<std::vector<float>>::Err(r.error(), r.message());
  const size_t n = raw.size() / eb;
  std::vector<float> out(n);
  if (info.dtype == SafetensorsDType::F32) {
    std::memcpy(out.data(), raw.data(), raw.size());
  } else if (info.dtype == SafetensorsDType::F16) {
    for (size_t i = 0; i < n; ++i) {
      uint16_t h = 0;
      std::memcpy(&h, raw.data() + i * 2, 2);
      out[i] = fp16_to_f32(h);
    }
  } else {
    for (size_t i = 0; i < n; ++i) {
      uint16_t b = 0;
      std::memcpy(&b, raw.data() + i * 2, 2);
      out[i] = bf16_to_f32(b);
    }
  }
  return Result<std::vector<float>>::Ok(std::move(out));
}

std::string find_suffix_among(const SafetensorsReader& sr,
                              const std::string& base,
                              const std::vector<std::string>& suffixes) {
  for (const auto& suf : suffixes) {
    const std::string full = base + suf;
    if (sr.find_tensor(full) != nullptr) return full;
  }
  return {};
}

struct ZpGrid {
  std::vector<uint8_t> values;  // row-major [N, G] logical
  bool any_non_8 = false;
};

Result<ZpGrid> read_zp_grid(const SafetensorsReader& sr,
                            const AutoroundMatrixSpec& spec,
                            std::vector<int64_t>& raw_cache) {
  const uint64_t N = spec.rows;
  const uint64_t G = spec.num_groups;
  uint64_t ng = 0;
  if (!checked_mul_u64(N, G, ng)) {
    return Result<ZpGrid>::Err(ErrorCode::CORRUPT_FORMAT, "zero-point grid size overflows");
  }
  ZpGrid out;
  out.values.assign(static_cast<size_t>(ng), 8);
  if (spec.zero_points == nullptr) return Result<ZpGrid>::Ok(std::move(out));
  const auto& zi = *spec.zero_points;
  if (!parse_int_tensor(sr, zi, raw_cache)) {
    return Result<ZpGrid>::Err(ErrorCode::UNSUPPORTED,
                               "unsupported zero-point tensor dtype: " + zi.name);
  }
  const uint64_t elem_count = raw_cache.size();
  const int64_t zp_add = spec.qzeros_plus_one ? 1 : 0;
  auto decode_value = [&](int64_t raw, uint8_t& dst) -> Result<void> {
    const int64_t v = raw + zp_add;
    if (v < 0 || v > 15) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "zero point out of 4-bit range in " + zi.name);
    }
    dst = static_cast<uint8_t>(v);
    return Result<void>::Ok();
  };
  if (spec.layout == AutoroundLayout::ROW_MAJOR_NK8) {
    if (elem_count == ng) {
      for (uint64_t r = 0; r < N; ++r) {
        for (uint64_t g = 0; g < G; ++g) {
          const size_t idx = static_cast<size_t>(r * G + g);
          auto dr = decode_value(raw_cache[idx], out.values[idx]);
          if (!dr.ok()) return Result<ZpGrid>::Err(dr.error(), dr.message());
        }
      }
    } else {
      const uint64_t words_per_row = (G + 7ULL) / 8ULL;
      uint64_t packed_count = 0;
      if (!checked_mul_u64(N, words_per_row, packed_count) || elem_count != packed_count ||
          (zi.dtype != SafetensorsDType::I32 && zi.dtype != SafetensorsDType::U32)) {
        return Result<ZpGrid>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "unrecognized packed zero-point shape for " + zi.name);
      }
      for (uint64_t r = 0; r < N; ++r) {
        for (uint64_t g = 0; g < G; ++g) {
          const uint32_t w = static_cast<uint32_t>(
              raw_cache[static_cast<size_t>(r * words_per_row + g / 8)]);
          const int64_t raw_v = static_cast<int64_t>((w >> (4u * static_cast<unsigned>(g % 8))) & 0x0Fu);
          auto dr = decode_value(raw_v, out.values[static_cast<size_t>(r * G + g)]);
          if (!dr.ok()) return Result<ZpGrid>::Err(dr.error(), dr.message());
        }
      }
    }
  } else {
    // COL_MAJOR_KN8 and TRANSPOSED_K8N both store scales/zero-points as [G, N] with
    // output-head zero points packed along N as [G, ceil(N/8)] int32 words.
    if (elem_count == ng) {
      for (uint64_t g = 0; g < G; ++g) {
        for (uint64_t r = 0; r < N; ++r) {
          const size_t dst_idx = static_cast<size_t>(r * G + g);
          const int64_t raw_v = raw_cache[static_cast<size_t>(g * N + r)];
          auto dr = decode_value(raw_v, out.values[dst_idx]);
          if (!dr.ok()) return Result<ZpGrid>::Err(dr.error(), dr.message());
        }
      }
    } else {
      const uint64_t words_per_group = (N + 7ULL) / 8ULL;
      uint64_t packed_count = 0;
      if (!checked_mul_u64(G, words_per_group, packed_count) || elem_count != packed_count ||
          (zi.dtype != SafetensorsDType::I32 && zi.dtype != SafetensorsDType::U32)) {
        return Result<ZpGrid>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "unrecognized packed zero-point shape for " + zi.name);
      }
      for (uint64_t g = 0; g < G; ++g) {
        for (uint64_t r = 0; r < N; ++r) {
          const uint32_t w = static_cast<uint32_t>(
              raw_cache[static_cast<size_t>(g * words_per_group + r / 8)]);
          const int64_t raw_v = static_cast<int64_t>((w >> (4u * static_cast<unsigned>(r % 8))) & 0x0Fu);
          auto dr = decode_value(raw_v, out.values[static_cast<size_t>(r * G + g)]);
          if (!dr.ok()) return Result<ZpGrid>::Err(dr.error(), dr.message());
        }
      }
    }
  }
  for (uint8_t v : out.values) {
    if (v != 8) {
      out.any_non_8 = true;
      break;
    }
  }
  return Result<ZpGrid>::Ok(std::move(out));
}

}  // namespace

bool is_autoround_packed_suffix(const std::string& name) noexcept {
  return ends_with(name, ".weight_packed") || ends_with(name, ".qweight");
}

bool is_autoround_sidecar_suffix(const std::string& name) noexcept {
  return ends_with(name, ".weight_packed") || ends_with(name, ".weight_scale") ||
         ends_with(name, ".weight_zero_point") || ends_with(name, ".weight_shape") ||
         ends_with(name, ".qweight") || ends_with(name, ".qzeros") || ends_with(name, ".scales");
}

std::string autoround_strip_suffix(const std::string& name) {
  static const char* kSuffixes[] = {".weight_packed", ".weight_scale", ".weight_zero_point",
                                    ".weight_shape", ".qweight", ".qzeros", ".scales"};
  for (const char* suf : kSuffixes) {
    const std::string s(suf);
    if (ends_with(name, s)) return name.substr(0, name.size() - s.size());
  }
  return {};
}

Result<AutoroundMatrixSpec> resolve_autoround_matrix(const SafetensorsReader& sr,
                                                     const std::string& tensor_base,
                                                     uint32_t default_group_size) {
  AutoroundMatrixSpec spec;
  const std::string packed_name = find_suffix_among(sr, tensor_base, {".weight_packed", ".qweight"});
  if (packed_name.empty()) {
    return Result<AutoroundMatrixSpec>::Err(ErrorCode::INVALID_ARGUMENT,
                                            "missing packed weight for " + tensor_base);
  }
  const std::string scales_name = find_suffix_among(sr, tensor_base, {".weight_scale", ".scales"});
  if (scales_name.empty()) {
    return Result<AutoroundMatrixSpec>::Err(ErrorCode::INVALID_ARGUMENT,
                                            "missing packed scales for " + tensor_base);
  }
  spec.packed = sr.find_tensor(packed_name);
  spec.scales = sr.find_tensor(scales_name);
  if (spec.packed == nullptr || spec.scales == nullptr) {
    return Result<AutoroundMatrixSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                            "unreadable AutoRound tensor metadata for " + tensor_base);
  }
  const std::string zp_name =
      find_suffix_among(sr, tensor_base, {".weight_zero_point", ".qzeros"});
  if (!zp_name.empty()) {
    spec.zero_points = sr.find_tensor(zp_name);
    spec.qzeros_plus_one = ends_with(zp_name, ".qzeros");
  }

  if (spec.packed->dtype != SafetensorsDType::I32 && spec.packed->dtype != SafetensorsDType::U32) {
    return Result<AutoroundMatrixSpec>::Err(ErrorCode::UNSUPPORTED,
                                            "packed weight must be int32: " + packed_name);
  }
  if (spec.packed->shape.size() != 2 || spec.scales->shape.size() != 2) {
    return Result<AutoroundMatrixSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                            "expected 2D packed weight and scales for " + tensor_base);
  }

  const auto* shape_meta = sr.find_tensor(tensor_base + ".weight_shape");
  uint64_t orig_n = 0, orig_k = 0;
  bool have_orig = false;
  if (shape_meta != nullptr) {
    auto r = sr.read_tensor_as_u64(shape_meta->name);
    if (r.ok() && r.value().size() == 2 && r.value()[0] != 0 && r.value()[1] != 0) {
      orig_n = r.value()[0];
      orig_k = r.value()[1];
      have_orig = true;
    } else {
      return Result<AutoroundMatrixSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "invalid weight_shape metadata for " + tensor_base);
    }
  }

  const uint64_t pr = spec.packed->shape[0];
  const uint64_t pc = spec.packed->shape[1];
  const uint64_t sr0 = spec.scales->shape[0];
  const uint64_t sc1 = spec.scales->shape[1];

  if (have_orig) {
    const uint64_t need_k_words = ceil_div_8(orig_k);
    const uint64_t need_n_words = ceil_div_8(orig_n);
    const bool can_row = (pr == orig_n && pc >= need_k_words && sr0 == orig_n);
    const bool can_col = (pr == orig_k && pc >= need_n_words && sc1 == orig_n);
    const bool can_k8n = (pc == orig_n && pr >= need_k_words && sc1 == orig_n);
    if (can_row && !can_col && !can_k8n) {
      spec.layout = AutoroundLayout::ROW_MAJOR_NK8;
      spec.rows = orig_n;
      spec.cols = orig_k;
      spec.num_groups = sc1;
    } else if (can_col && !can_row && !can_k8n) {
      spec.layout = AutoroundLayout::COL_MAJOR_KN8;
      spec.rows = orig_n;
      spec.cols = orig_k;
      spec.num_groups = sr0;
    } else if (can_k8n && !can_row && !can_col) {
      spec.layout = AutoroundLayout::TRANSPOSED_K8N;
      spec.rows = orig_n;
      spec.cols = orig_k;
      spec.num_groups = sr0;
    } else {
      return Result<AutoroundMatrixSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "cannot infer AutoRound packed layout for " +
                                                  tensor_base);
    }
  } else {
    const bool row_like = (pr == sr0);
    const bool col_like = (pc <= std::numeric_limits<uint64_t>::max() / 8ULL && pc * 8ULL == sc1);
    const bool k8n_like = (pc == sc1);
    if (row_like && !col_like && !k8n_like) {
      uint64_t cols = 0;
      if (!checked_mul_u64(pc, 8ULL, cols)) {
        return Result<AutoroundMatrixSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "packed shape overflow for " + tensor_base);
      }
      spec.layout = AutoroundLayout::ROW_MAJOR_NK8;
      spec.rows = pr;
      spec.cols = cols;
      spec.num_groups = sc1;
    } else if (col_like && !row_like && !k8n_like) {
      uint64_t rows = 0;
      if (!checked_mul_u64(pc, 8ULL, rows)) {
        return Result<AutoroundMatrixSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "packed shape overflow for " + tensor_base);
      }
      spec.layout = AutoroundLayout::COL_MAJOR_KN8;
      spec.rows = rows;
      spec.cols = pr;
      spec.num_groups = sr0;
    } else if (k8n_like && !row_like && !col_like) {
      uint64_t cols = 0;
      if (!checked_mul_u64(pr, 8ULL, cols)) {
        return Result<AutoroundMatrixSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                                "packed shape overflow for " + tensor_base);
      }
      spec.layout = AutoroundLayout::TRANSPOSED_K8N;
      spec.rows = pc;
      spec.cols = cols;
      spec.num_groups = sr0;
    } else {
      return Result<AutoroundMatrixSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "cannot infer AutoRound packed layout for " +
                                                  tensor_base);
    }
  }
  if (spec.num_groups == 0 || spec.rows == 0 || spec.cols == 0) {
    return Result<AutoroundMatrixSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                            "zero dimensions for " + tensor_base);
  }
  // Validate the packed shape for the chosen layout without overflowing.
  if (spec.layout == AutoroundLayout::ROW_MAJOR_NK8) {
    if (sr0 != spec.rows || pc < ceil_div_8(spec.cols)) {
      return Result<AutoroundMatrixSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "packed/scale shape mismatch for " + tensor_base);
    }
  } else if (spec.layout == AutoroundLayout::COL_MAJOR_KN8) {
    if (sc1 != spec.rows || pc < ceil_div_8(spec.rows) || pr != spec.cols) {
      return Result<AutoroundMatrixSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "colmajor packed/scale shape mismatch for " +
                                                  tensor_base);
    }
  } else {
    if (sc1 != spec.rows || pc != spec.rows || pr < ceil_div_8(spec.cols)) {
      return Result<AutoroundMatrixSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                              "K8N packed/scale shape mismatch for " + tensor_base);
    }
  }
  uint64_t gs = default_group_size;
  if ((spec.cols % spec.num_groups) == 0) {
    const uint64_t derived = spec.cols / spec.num_groups;
    if (derived != 0 && (derived % 32) == 0) gs = derived;
  }
  if (gs == 0 || gs > 65535 || (gs % 32) != 0 || (spec.cols % gs) != 0 ||
      (spec.cols / gs) != spec.num_groups) {
    return Result<AutoroundMatrixSpec>::Err(ErrorCode::CORRUPT_FORMAT,
                                            "unsupported AutoRound group geometry for " + tensor_base);
  }
  spec.group_size = static_cast<uint16_t>(gs);
  return Result<AutoroundMatrixSpec>::Ok(std::move(spec));
}

Result<bool> autoround_matrix_needs_zp_plane(const SafetensorsReader& sr,
                                             const AutoroundMatrixSpec& spec) {
  std::vector<int64_t> cache;
  auto grid = read_zp_grid(sr, spec, cache);
  if (!grid.ok()) return Result<bool>::Err(grid.error(), grid.message());
  return Result<bool>::Ok(grid.value().any_non_8);
}

Result<void> unpack_autoround_matrix_to_w4_xe(const SafetensorsReader& sr,
                                              const AutoroundMatrixSpec& spec,
                                              bool force_zp_plane,
                                              std::vector<uint8_t>& dst,
                                              bool* wrote_zp_plane) {
  if (spec.packed == nullptr || spec.scales == nullptr || spec.rows == 0 || spec.cols == 0 ||
      spec.group_size == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "incomplete AutoRound matrix spec");
  }
  const uint64_t N = spec.rows;
  const uint64_t K = spec.cols;
  const uint64_t G = spec.num_groups;
  uint64_t NK = 0, NG = 0;
  if (!checked_mul_u64(N, K, NK) || !checked_mul_u64(N, G, NG)) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "AutoRound matrix size overflow");
  }
  const uint64_t pcols = spec.packed->shape[1];
  if (spec.packed->byte_size % 4 != 0) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "packed int32 byte size not divisible by 4");
  }
  const size_t word_count = static_cast<size_t>(spec.packed->byte_size / 4);
  std::vector<uint32_t> words(word_count);
  {
    std::vector<uint8_t> raw(static_cast<size_t>(spec.packed->byte_size));
    auto r = sr.read_tensor_bytes(*spec.packed, 0, raw.data(), raw.size());
    if (!r.ok()) return r;
    std::memcpy(words.data(), raw.data(), raw.size());
  }
  std::vector<uint8_t> q_nk(static_cast<size_t>(NK));
  if (spec.layout == AutoroundLayout::ROW_MAJOR_NK8) {
    uint64_t need = 0;
    if (!checked_mul_u64(N, pcols, need) || need > word_count ||
        pcols < ceil_div_8(K)) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "packed word buffer too small");
    }
    for (uint64_t r = 0; r < N; ++r) {
      for (uint64_t c = 0; c < K; ++c) {
        const uint32_t w = words[static_cast<size_t>(r * pcols + c / 8)];
        q_nk[static_cast<size_t>(r * K + c)] =
            static_cast<uint8_t>((w >> (4u * static_cast<unsigned>(c % 8))) & 0x0Fu);
      }
    }
  } else if (spec.layout == AutoroundLayout::COL_MAJOR_KN8) {
    uint64_t need = 0;
    if (!checked_mul_u64(K, pcols, need) || need > word_count ||
        pcols < ceil_div_8(N)) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "packed word buffer too small");
    }
    for (uint64_t c = 0; c < K; ++c) {
      for (uint64_t r = 0; r < N; ++r) {
        const uint32_t w = words[static_cast<size_t>(c * pcols + r / 8)];
        q_nk[static_cast<size_t>(r * K + c)] =
            static_cast<uint8_t>((w >> (4u * static_cast<unsigned>(r % 8))) & 0x0Fu);
      }
    }
  } else {
    // TRANSPOSED_K8N: words are [ceil(K/8), N], nibbles along K.
    const uint64_t k_words = ceil_div_8(K);
    uint64_t need = 0;
    if (!checked_mul_u64(k_words, pcols, need) || need > word_count || pcols < N) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "packed word buffer too small");
    }
    for (uint64_t r = 0; r < N; ++r) {
      for (uint64_t c = 0; c < K; ++c) {
        const uint32_t w = words[static_cast<size_t>((c / 8) * pcols + r)];
        q_nk[static_cast<size_t>(r * K + c)] =
            static_cast<uint8_t>((w >> (4u * static_cast<unsigned>(c % 8))) & 0x0Fu);
      }
    }
  }

  auto scales_f = read_float_tensor(sr, *spec.scales);
  if (!scales_f.ok()) return Result<void>::Err(scales_f.error(), scales_f.message());
  if (scales_f.value().size() != static_cast<size_t>(NG)) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "scale element count mismatch");
  }
  std::vector<uint16_t> scales_h(static_cast<size_t>(NG));
  const bool scale_gn = (spec.layout != AutoroundLayout::ROW_MAJOR_NK8);
  for (uint64_t r = 0; r < N; ++r) {
    for (uint64_t g = 0; g < G; ++g) {
      const size_t src_idx = scale_gn ? static_cast<size_t>(g * N + r)
                                      : static_cast<size_t>(r * G + g);
      scales_h[static_cast<size_t>(r * G + g)] = f32_to_fp16(scales_f.value()[src_idx]);
    }
  }

  std::vector<int64_t> cache;
  auto grid_res = read_zp_grid(sr, spec, cache);
  if (!grid_res.ok()) return Result<void>::Err(grid_res.error(), grid_res.message());
  const ZpGrid& grid = grid_res.value();
  const bool use_zp_plane = force_zp_plane || grid.any_non_8;
  std::vector<uint16_t> zp_bias_h;
  if (use_zp_plane) {
    zp_bias_h.resize(static_cast<size_t>(NG));
    for (uint64_t r = 0; r < N; ++r) {
      for (uint64_t g = 0; g < G; ++g) {
        const size_t li = static_cast<size_t>(r * G + g);
        const float sc = fp16_to_f32(scales_h[li]);
        const float zp = static_cast<float>(grid.values[li]);
        zp_bias_h[li] = f32_to_fp16(zp * sc);
      }
    }
  }
  auto r = pack_w4_xe_quantized(N, K, spec.group_size, q_nk.data(), scales_h.data(),
                                use_zp_plane ? zp_bias_h.data() : nullptr, dst);
  if (!r.ok()) return r;
  if (wrote_zp_plane) *wrote_zp_plane = use_zp_plane;
  return Result<void>::Ok();
}

}  // namespace arcjet::pack
