#include "arcjet/expert_reuse.h"

#include <cstring>
#include <filesystem>

#include "arcjet/checksum.h"

namespace arcjet::pack {

namespace {

Result<void> refuse(const std::string& why) {
  return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "--reuse-pack refused: " + why);
}

std::string desc_name_str(const ArcjetTensorDesc& d) {
  const size_t len = ::strnlen(d.name, sizeof(d.name));
  return std::string(d.name, len);
}

// Header flags that alter routed MoE expert encoding or presence. Dense-only flags (such as
// `kMixedPrec`) are allowed to change when overriding dense groups, and `kMoeExpertInterleaved`
// is transparently de-interleaved by `ArcjetReader::read_tensor_slice`.
constexpr uint32_t kExpertRelevantFlags =
    header_flags::kHasMtp | header_flags::kHadamardW4;

bool parse_meta_json_bool(const std::vector<uint8_t>& kv, const char* key, bool fallback) noexcept {
  if (kv.empty()) return fallback;
  const std::string s(reinterpret_cast<const char*>(kv.data()), kv.size());
  const std::string needle = "\"" + std::string(key) + "\":";
  const size_t pos = s.find(needle);
  if (pos == std::string::npos) return fallback;
  size_t p = pos + needle.size();
  while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
  if (s.compare(p, 4, "true") == 0) return true;
  if (s.compare(p, 5, "false") == 0) return false;
  return fallback;
}

}  // namespace

Result<void> ExpertReuse::open(const std::string& path, const std::string& output_path) {
  namespace fs = std::filesystem;
  std::error_code ec1, ec2;
  const bool in_exists = fs::exists(path, ec1);
  if (in_exists && !ec1) {
    const bool out_exists = fs::exists(output_path, ec2);
    if (out_exists && !ec2) {
      std::error_code ec3;
      if (fs::equivalent(path, output_path, ec3) && !ec3) {
        return refuse("the output would overwrite " + path);
      }
    }
    std::error_code ec_in, ec_out;
    const fs::path can_in = fs::weakly_canonical(path, ec_in);
    const fs::path can_out = fs::weakly_canonical(output_path, ec_out);
    if (!ec_in && !ec_out && can_in == can_out) {
      return refuse("the output would overwrite " + path);
    }
  }
  path_ = path;
  copied_.clear();
  return rd_.open(path);
}

Result<void> ExpertReuse::check_header(const ArcjetModelConfig& cfg,
                                       uint32_t flags,
                                       const std::array<uint8_t, 32>& source,
                                       bool want_ldlq,
                                       bool want_qronos) const {
  if (std::memcmp(rd_.header().source_sha256, source.data(), source.size()) != 0) {
    return refuse(path_ + " was packed from a different checkpoint");
  }
  const ArcjetModelConfig stored = rd_.config();
  if (std::memcmp(&stored, &cfg, sizeof(cfg)) != 0) return refuse("model config differs");
  if ((rd_.header().flags & kExpertRelevantFlags) != (flags & kExpertRelevantFlags)) {
    return refuse("expert-relevant header flags differ (MTP or Hadamard-W4 mismatch)");
  }
  const bool src_ldlq = parse_meta_json_bool(rd_.metadata_kv(), "ldlq", false);
  const bool src_qronos = src_ldlq && parse_meta_json_bool(rd_.metadata_kv(), "qronos", false);
  const bool dst_qronos = want_ldlq && want_qronos;
  if (src_ldlq != want_ldlq || src_qronos != dst_qronos) {
    return refuse("expert calibration mode differs (LDLQ/Qronos mismatch)");
  }
  return Result<void>::Ok();
}

Result<uint32_t> ExpertReuse::find_meta(const PlannedExpertMeta& p) const {
  if (p.shape[0] == 0 || p.byte_size == 0 || (p.byte_size % p.shape[0]) != 0) {
    const auto r = refuse(p.name + " has invalid planned expert dimensions");
    return Result<uint32_t>::Err(r.error(), r.message());
  }
  const auto& ts = rd_.tensors();
  for (size_t i = 0; i < ts.size(); ++i) {
    const auto& t = ts[i];
    if (desc_name_str(t) != p.name) continue;
    if (t.arena_id >= rd_.arenas().size()) {
      const auto r = refuse(p.name + " has invalid arena_id in source pack");
      return Result<uint32_t>::Err(r.error(), r.message());
    }
    // `shape[3]` is the interleave stride of the arena, which `read_tensor_slice` handles.
    constexpr uint8_t kZpFlagMask = kTensorFlagHasZeroPoint | kTensorFlagScaleWordZp;
    if ((t.reserved & kZpFlagMask) == kZpFlagMask ||
        (p.tensor_flags & kZpFlagMask) == kZpFlagMask) {
      const auto r = refuse(p.name + " has simultaneous Plane-3 and scale-word zero-point flags");
      return Result<uint32_t>::Err(r.error(), r.message());
    }
    if (t.dtype != static_cast<uint16_t>(p.dtype) ||
        t.layout != static_cast<uint16_t>(p.layout) || t.ndim != 3 ||
        t.quant_group_size != p.quant_group_size || t.byte_size != p.byte_size ||
        (t.reserved & kZpFlagMask) != (p.tensor_flags & kZpFlagMask) ||
        t.shape[0] != p.shape[0] || t.shape[1] != p.shape[1] || t.shape[2] != p.shape[2] ||
        t.shape[0] == 0 || (t.byte_size % t.shape[0]) != 0) {
      const auto r = refuse(p.name + " has a different encoding");
      return Result<uint32_t>::Err(r.error(), r.message());
    }
    return Result<uint32_t>::Ok(static_cast<uint32_t>(i));
  }
  const auto r = refuse(p.name + " is missing");
  return Result<uint32_t>::Err(r.error(), r.message());
}

Result<uint32_t> ExpertReuse::find(const ArcjetTensorDesc& p) const {
  if (p.ndim != 3) {
    const auto r = refuse(desc_name_str(p) + " is not a 3D expert tensor");
    return Result<uint32_t>::Err(r.error(), r.message());
  }
  PlannedExpertMeta meta;
  meta.name = desc_name_str(p);
  meta.dtype = static_cast<ArcjetDType>(p.dtype);
  meta.layout = static_cast<ArcjetLayout>(p.layout);
  meta.quant_group_size = p.quant_group_size;
  meta.shape = {p.shape[0], p.shape[1], p.shape[2]};
  meta.byte_size = p.byte_size;
  meta.tensor_flags = p.reserved;
  return find_meta(meta);
}

Result<void> ExpertReuse::check_planned_expert(const PlannedExpertMeta& planned,
                                               uint64_t expert,
                                               const std::vector<uint8_t>& fresh) const {
  auto idx = find_meta(planned);
  if (!idx.ok()) return Result<void>::Err(idx.error(), idx.message());
  if (expert >= planned.shape[0]) {
    return refuse("expert index out of range for " + planned.name);
  }
  const uint64_t bytes = planned.byte_size / planned.shape[0];
  if (fresh.size() != static_cast<size_t>(bytes)) {
    return refuse("fresh quantized expert size mismatch for " + planned.name);
  }
  std::vector<uint8_t> stored(static_cast<size_t>(bytes));
  auto r = rd_.read_tensor_slice(idx.value(), expert * bytes, stored.data(), stored.size());
  if (!r.ok()) return r;
  if (stored != fresh) {
    return refuse("expert " + std::to_string(expert) + " of " + planned.name +
                  " does not match a fresh quantization of the checkpoint");
  }
  return Result<void>::Ok();
}

Result<void> ExpertReuse::check_expert(const ArcjetTensorDesc& planned,
                                       uint64_t expert,
                                       const std::vector<uint8_t>& fresh) const {
  if (planned.ndim != 3) {
    return refuse(desc_name_str(planned) + " is not a 3D expert tensor");
  }
  PlannedExpertMeta meta;
  meta.name = desc_name_str(planned);
  meta.dtype = static_cast<ArcjetDType>(planned.dtype);
  meta.layout = static_cast<ArcjetLayout>(planned.layout);
  meta.quant_group_size = planned.quant_group_size;
  meta.shape = {planned.shape[0], planned.shape[1], planned.shape[2]};
  meta.byte_size = planned.byte_size;
  meta.tensor_flags = planned.reserved;
  return check_planned_expert(meta, expert, fresh);
}

Result<void> ExpertReuse::copy(ArcjetWriter& writer, uint32_t tid) {
  const ArcjetTensorDesc planned = writer.tensors()[tid];
  auto idx = find(planned);
  if (!idx.ok()) return Result<void>::Err(idx.error(), idx.message());
  const uint64_t exp_bytes = planned.byte_size / planned.shape[0];
  std::vector<uint8_t> buf(static_cast<size_t>(exp_bytes));
  uint32_t running_crc = 0;
  for (uint64_t e = 0; e < planned.shape[0]; ++e) {
    auto r = rd_.read_tensor_slice(idx.value(), e * exp_bytes, buf.data(), buf.size());
    if (!r.ok()) return r;
    running_crc = crc32c(buf.data(), buf.size(), running_crc);
    r = writer.write_tensor_chunk(tid, buf.data(), buf.size());
    if (!r.ok()) return r;
  }
  if (running_crc != rd_.tensors()[idx.value()].crc32c) {
    return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH,
                             "source pack CRC32C mismatch while copying " +
                                 desc_name_str(rd_.tensors()[idx.value()]));
  }
  copied_.emplace_back(idx.value(), tid);
  return writer.finish_tensor(tid);
}

Result<void> ExpertReuse::check_copies(const ArcjetWriter& writer) const {
  for (const auto& [src, dst] : copied_) {
    if (rd_.tensors()[src].crc32c != writer.tensors()[dst].crc32c) {
      return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH,
                               "reused tensor CRC mismatch: " + desc_name_str(rd_.tensors()[src]));
    }
  }
  return Result<void>::Ok();
}

}  // namespace arcjet::pack
