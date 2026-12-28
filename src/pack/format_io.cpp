#include "arcjet/format_io.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>

namespace arcjet::pack {

namespace {

static_assert(sizeof(off_t) == 8, "64-bit off_t is required for >2 GiB files");

constexpr size_t kStreamChunkBytes = 4ULL * 1024 * 1024;  // 4 MiB bounded I/O buffer

bool seek_abs(std::FILE* fp, uint64_t offset) noexcept {
  return ::fseeko(fp, static_cast<off_t>(offset), SEEK_SET) == 0;
}

Result<void> write_all(std::FILE* fp, const void* data, size_t bytes) {
  if (bytes == 0) {
    return Result<void>::Ok();
  }
  const size_t written = std::fwrite(data, 1, bytes, fp);
  if (written != bytes) {
    return Result<void>::Err(ErrorCode::IO_ERROR,
                             std::string("fwrite failed: ") + std::strerror(errno));
  }
  return Result<void>::Ok();
}

Result<void> write_zeros(std::FILE* fp, uint64_t bytes) {
  if (bytes == 0) {
    return Result<void>::Ok();
  }
  std::vector<uint8_t> zeros(std::min<uint64_t>(bytes, kStreamChunkBytes), 0);
  uint64_t rem = bytes;
  while (rem > 0) {
    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, zeros.size()));
    auto res = write_all(fp, zeros.data(), chunk);
    if (!res.ok()) {
      return res;
    }
    rem -= chunk;
  }
  return Result<void>::Ok();
}

Result<void> read_all(std::FILE* fp, void* dst, size_t bytes) {
  if (bytes == 0) {
    return Result<void>::Ok();
  }
  const size_t got = std::fread(dst, 1, bytes, fp);
  if (got != bytes) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "unexpected EOF or fread error");
  }
  return Result<void>::Ok();
}

uint32_t compute_directory_crc(const ArcjetModelConfig& cfg,
                               const std::vector<ArcjetArenaDesc>& arenas,
                               const std::vector<ArcjetTensorDesc>& tensors) noexcept {
  uint32_t crc = crc32c(&cfg, sizeof(cfg), 0);
  if (!arenas.empty()) {
    crc = crc32c(arenas.data(), arenas.size() * sizeof(ArcjetArenaDesc), crc);
  }
  if (!tensors.empty()) {
    crc = crc32c(tensors.data(), tensors.size() * sizeof(ArcjetTensorDesc), crc);
  }
  return crc;
}

uint64_t tensor_alignment_for(ArcjetLayout layout) noexcept {
  return layout == ArcjetLayout::ROW_MAJOR ? kArcjetTensorAlignment : kArcjetXmxTensorAlignment;
}

bool is_routed_moe_expert_tensor_name(const char* name) noexcept {
  const size_t len = ::strnlen(name, sizeof(ArcjetTensorDesc::name));
  auto ends_with_sv = [&](const char* suf) -> bool {
    const size_t slen = std::strlen(suf);
    return len >= slen && std::memcmp(name + len - slen, suf, slen) == 0;
  };
  return ends_with_sv("ffn_gate_exps.weight") || ends_with_sv("ffn_up_exps.weight") ||
         ends_with_sv("ffn_down_exps.weight");
}

bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > UINT64_MAX / b) return false;
  out = a * b;
  return true;
}

bool add_u64_checked(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a > UINT64_MAX - b) return false;
  out = a + b;
  return true;
}

}  // namespace

// -----------------------------------------------------------------------------
// ArcjetWriter
// -----------------------------------------------------------------------------

ArcjetWriter::ArcjetWriter(uint64_t max_arena_bytes)
    : max_arena_bytes_(max_arena_bytes) {}

ArcjetWriter::~ArcjetWriter() {
  close_file();
}

void ArcjetWriter::close_file() noexcept {
  if (fp_) {
    std::fclose(fp_);
    fp_ = nullptr;
  }
  cur_file_pos_ = 0;
  cur_file_pos_valid_ = false;
}

bool ArcjetWriter::seek_to(uint64_t offset) noexcept {
  if (cur_file_pos_valid_ && cur_file_pos_ == offset) {
    return true;
  }
  if (!seek_abs(fp_, offset)) {
    cur_file_pos_valid_ = false;
    return false;
  }
  cur_file_pos_ = offset;
  cur_file_pos_valid_ = true;
  return true;
}

Result<void> ArcjetWriter::write_bytes(const void* data, size_t bytes) {
  auto r = write_all(fp_, data, bytes);
  if (!r.ok()) {
    cur_file_pos_valid_ = false;
    return r;
  }
  if (cur_file_pos_valid_) {
    cur_file_pos_ += bytes;
  }
  return Result<void>::Ok();
}

Result<void> ArcjetWriter::open(const std::string& path,
                                const ArcjetModelConfig& config,
                                uint32_t flags,
                                const std::array<uint8_t, 32>& source_sha256,
                                const std::vector<uint8_t>& metadata_kv) {
  if (opened_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "ArcjetWriter already opened");
  }
  if (max_arena_bytes_ == 0 || max_arena_bytes_ > kArcjetMaxArenaBytes) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "max_arena_bytes must be in (0, 2 GiB]");
  }

  fp_ = std::fopen(path.c_str(), "w+b");
  if (!fp_) {
    return Result<void>::Err(ErrorCode::IO_ERROR,
                             "failed to open output .arcjet file: " + path);
  }
  stdio_buf_.assign(1ULL * 1024 * 1024, '\0');
  (void)std::setvbuf(fp_, stdio_buf_.data(), _IOFBF, stdio_buf_.size());
  cur_file_pos_ = 0;
  cur_file_pos_valid_ = true;

  path_ = path;
  config_ = config;
  metadata_kv_ = metadata_kv;
  header_ = ArcjetHeader{};
  header_.flags = flags;
  header_.arch_id = config.arch_id;
  std::memcpy(header_.source_sha256, source_sha256.data(), 32);

  plans_.clear();
  arenas_.clear();
  tensors_.clear();
  bytes_written_.clear();
  tensor_crcs_.clear();
  tensor_finished_.clear();
  opened_ = true;
  layout_frozen_ = false;
  finalized_ = false;
  return Result<void>::Ok();
}

Result<uint32_t> ArcjetWriter::add_tensor_plan(const PlannedTensorInput& spec) {
  if (!opened_ || layout_frozen_) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "cannot add tensor plan in current writer state");
  }
  if (spec.name.empty() || spec.name.size() >= sizeof(ArcjetTensorDesc::name)) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "invalid tensor name length: " + spec.name);
  }
  if (spec.ndim == 0 || spec.ndim > 4) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "tensor ndim must be 1..4: " + spec.name);
  }
  if (spec.byte_size > max_arena_bytes_) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "tensor exceeds max_arena_bytes: " + spec.name);
  }
  for (const auto& existing : plans_) {
    if (existing.name == spec.name) {
      return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "duplicate tensor name: " + spec.name);
    }
  }

  const uint32_t idx = static_cast<uint32_t>(plans_.size());
  plans_.push_back(spec);
  return Result<uint32_t>::Ok(idx);
}

Result<void> ArcjetWriter::begin_arenas() {
  if (!opened_ || layout_frozen_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "cannot begin_arenas in current writer state");
  }

  const bool allow_interleave = (header_.flags & header_flags::kMoeExpertInterleaved) != 0;
  const bool locality_ordered = (header_.flags & header_flags::kLocalityOrdered) != 0;

  const size_t n = plans_.size();
  std::vector<uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    const auto& pa = plans_[a];
    const auto& pb = plans_[b];
    if (pa.group_kind != pb.group_kind) {
      return pa.group_kind < pb.group_kind;
    }
    if (pa.layer_idx != pb.layer_idx) {
      return pa.layer_idx < pb.layer_idx;
    }
    if (pa.interleave_group != pb.interleave_group) {
      return pa.interleave_group < pb.interleave_group;
    }
    if (pa.exec_order != pb.exec_order) {
      return pa.exec_order < pb.exec_order;
    }
    return pa.name < pb.name;
  });

  // Group into atomic placement units: either a single tensor or an interleaved 3D expert group.
  struct PlacementUnit {
    uint8_t group_kind = 0;
    uint16_t layer_idx = 0;
    uint64_t alignment = kArcjetTensorAlignment;
    uint64_t block_bytes = 0;
    uint64_t joint_stride = 0;  // > 0 iff interleaved group
    uint64_t num_experts = 0;
    std::vector<uint32_t> tids;
    std::vector<uint64_t> sub_offsets;
    std::vector<uint64_t> exp_bytes;
  };
  std::vector<PlacementUnit> units;
  units.reserve(n);

  for (size_t i = 0; i < n;) {
    const uint32_t tid0 = order[i];
    const auto& p0 = plans_[tid0];
    if (p0.interleave_group > 0) {
      if (!allow_interleave) {
        return Result<void>::Err(
            ErrorCode::INVALID_ARGUMENT,
            "interleave_group requires header_flags::kMoeExpertInterleaved: " + p0.name);
      }
      size_t j = i;
      while (j < n && plans_[order[j]].group_kind == p0.group_kind &&
             plans_[order[j]].layer_idx == p0.layer_idx &&
             plans_[order[j]].interleave_group == p0.interleave_group) {
        ++j;
      }
      const size_t cnt = j - i;
      if (cnt >= 1) {
        const uint64_t E = p0.shape[0];
        if (p0.ndim != 3 || E == 0) {
          return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "interleaved tensor must be 3D with shape[0] > 0: " + p0.name);
        }
        PlacementUnit u{};
        u.group_kind = p0.group_kind;
        u.layer_idx = p0.layer_idx;
        u.alignment = kArcjetXmxTensorAlignment;
        u.num_experts = E;
        uint64_t cursor = 0;
        for (size_t k = i; k < j; ++k) {
          const uint32_t tid = order[k];
          const auto& sp = plans_[tid];
          if (sp.ndim != 3 || sp.shape[0] != E || (sp.byte_size % E) != 0) {
            return Result<void>::Err(
                ErrorCode::INVALID_ARGUMENT,
                "interleaved tensors must have matching 3D expert count and divisible size: " +
                    sp.name);
          }
          const uint64_t eb = sp.byte_size / E;
          const uint64_t sub_off = align_up(cursor, kArcjetXmxTensorAlignment);
          if (sub_off < cursor) {
            return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "interleaved offset overflow");
          }
          uint64_t next_c = 0;
          if (!add_u64_checked(sub_off, eb, next_c)) {
            return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "interleaved size overflow");
          }
          u.tids.push_back(tid);
          u.sub_offsets.push_back(sub_off);
          u.exp_bytes.push_back(eb);
          cursor = next_c;
        }
        const uint64_t jstride = align_up(cursor, kArcjetXmxTensorAlignment);
        uint64_t tot = 0;
        if (jstride < cursor || !mul_u64_checked(E, jstride, tot)) {
          return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "interleaved block size overflow");
        }
        if (tot > max_arena_bytes_) {
          return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                   "interleaved expert block exceeds max_arena_bytes");
        }
        u.joint_stride = jstride;
        u.block_bytes = tot;
        units.push_back(std::move(u));
        i = j;
        continue;
      }
    }

    PlacementUnit u{};
    u.group_kind = p0.group_kind;
    u.layer_idx = p0.layer_idx;
    u.alignment = tensor_alignment_for(p0.layout);
    u.block_bytes = p0.byte_size;
    u.tids.push_back(tid0);
    u.sub_offsets.push_back(0);
    units.push_back(std::move(u));
    ++i;
  }

  arenas_.clear();
  tensors_.assign(n, ArcjetTensorDesc{});
  bytes_written_.assign(n, 0);
  tensor_crcs_.assign(n, 0);
  tensor_finished_.assign(n, false);

  auto start_arena = [&](uint16_t layer_start, uint16_t layer_end) -> uint32_t {
    ArcjetArenaDesc a{};
    a.arena_id = static_cast<uint32_t>(arenas_.size());
    a.memory_domain = static_cast<uint32_t>(MemoryDomain::USM_DEVICE);
    a.layer_start = layer_start;
    a.layer_end = layer_end;
    arenas_.push_back(a);
    return a.arena_id;
  };

  struct ArenaSpan {
    uint64_t offset = 0;
    uint64_t size = 0;
    const PlacementUnit* unit = nullptr;
  };
  std::vector<std::vector<ArenaSpan>> arena_spans;

  auto is_layer_grouped_kind = [&](uint8_t gk) -> bool {
    return (gk == 1) || (locality_ordered && gk == 2);
  };

  size_t pos = 0;
  while (pos < units.size()) {
    const uint8_t gk = units[pos].group_kind;
    uint64_t arena_cursor = 0;
    uint32_t cur_arena_id = start_arena(units[pos].layer_idx, units[pos].layer_idx);
    arena_spans.emplace_back();

    while (pos < units.size() && units[pos].group_kind == gk) {
      if (is_layer_grouped_kind(gk)) {
        const uint16_t layer = units[pos].layer_idx;
        size_t layer_end_pos = pos;
        uint64_t sim_cursor = arena_cursor;
        while (layer_end_pos < units.size() &&
               units[layer_end_pos].group_kind == gk &&
               units[layer_end_pos].layer_idx == layer) {
          const auto& su = units[layer_end_pos];
          sim_cursor = align_up(sim_cursor, su.alignment) + su.block_bytes;
          ++layer_end_pos;
        }
        const uint64_t sim_end = align_up(sim_cursor, kArcjetTensorAlignment);
        if (arena_cursor > 0 && sim_end > max_arena_bytes_) {
          cur_arena_id = start_arena(layer, layer);
          arena_spans.emplace_back();
          arena_cursor = 0;
        }
      }

      const uint16_t cur_layer = units[pos].layer_idx;
      while (pos < units.size() && units[pos].group_kind == gk &&
             (!is_layer_grouped_kind(gk) || units[pos].layer_idx == cur_layer)) {
        const auto& u = units[pos];
        uint64_t blk_off = align_up(arena_cursor, u.alignment);
        uint64_t next_end = align_up(blk_off + u.block_bytes, kArcjetTensorAlignment);

        if (next_end > max_arena_bytes_) {
          if (arena_cursor == 0) {
            return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "aligned placement unit exceeds max_arena_bytes");
          }
          arenas_[cur_arena_id].byte_size = align_up(arena_cursor, kArcjetTensorAlignment);
          cur_arena_id = start_arena(u.layer_idx, u.layer_idx);
          arena_spans.emplace_back();
          arena_cursor = 0;
          blk_off = 0;
          next_end = align_up(u.block_bytes, kArcjetTensorAlignment);
          if (next_end > max_arena_bytes_) {
            return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                     "aligned placement unit exceeds max_arena_bytes");
          }
        }

        for (size_t ti = 0; ti < u.tids.size(); ++ti) {
          const uint32_t tid = u.tids[ti];
          const auto& sp = plans_[tid];
          ArcjetTensorDesc desc{};
          std::memcpy(desc.name, sp.name.data(), sp.name.size());
          desc.arena_id = cur_arena_id;
          desc.dtype = static_cast<uint16_t>(sp.dtype);
          desc.layout = static_cast<uint16_t>(sp.layout);
          desc.ndim = sp.ndim;
          desc.quant_group_size = sp.quant_group_size;
          desc.reserved = sp.tensor_flags;
          for (int d = 0; d < 4; ++d) {
            desc.shape[d] = sp.shape[d];
          }
          if (u.joint_stride > 0) {
            desc.shape[3] = u.joint_stride;
          }
          desc.arena_offset = blk_off + u.sub_offsets[ti];
          desc.byte_size = sp.byte_size;
          tensors_[tid] = desc;
        }

        arena_spans[cur_arena_id].push_back({blk_off, u.block_bytes, &units[pos]});
        arenas_[cur_arena_id].layer_end =
            std::max(arenas_[cur_arena_id].layer_end, u.layer_idx);
        arena_cursor = blk_off + u.block_bytes;
        arenas_[cur_arena_id].byte_size = align_up(arena_cursor, kArcjetTensorAlignment);
        ++pos;
      }
    }
  }

  const uint64_t cfg_off = sizeof(ArcjetHeader);
  const uint64_t arena_tbl_off = cfg_off + sizeof(ArcjetModelConfig);
  const uint64_t tensor_tbl_off =
      arena_tbl_off + static_cast<uint64_t>(arenas_.size()) * sizeof(ArcjetArenaDesc);
  const uint64_t kv_off =
      tensor_tbl_off + static_cast<uint64_t>(tensors_.size()) * sizeof(ArcjetTensorDesc);
  const uint64_t meta_end = kv_off + metadata_kv_.size();

  header_.model_config_offset = cfg_off;
  header_.model_config_size = sizeof(ArcjetModelConfig);
  header_.arena_table_offset = arena_tbl_off;
  header_.arena_count = static_cast<uint32_t>(arenas_.size());
  header_.tensor_count = static_cast<uint32_t>(tensors_.size());
  header_.tensor_table_offset = tensor_tbl_off;
  header_.metadata_kv_offset = metadata_kv_.empty() ? 0 : kv_off;
  header_.metadata_kv_size = metadata_kv_.size();

  uint64_t file_cursor = align_up(meta_end, kArcjetArenaAlignment);
  for (auto& arena : arenas_) {
    arena.file_offset = file_cursor;
    file_cursor = align_up(arena.file_offset + arena.byte_size, kArcjetArenaAlignment);
  }

  if (!seek_abs(fp_, 0)) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko(0) failed");
  }
  auto r = write_all(fp_, &header_, sizeof(header_));
  if (!r.ok()) return r;
  r = write_all(fp_, &config_, sizeof(config_));
  if (!r.ok()) return r;
  if (!arenas_.empty()) {
    r = write_all(fp_, arenas_.data(), arenas_.size() * sizeof(ArcjetArenaDesc));
    if (!r.ok()) return r;
  }
  if (!tensors_.empty()) {
    r = write_all(fp_, tensors_.data(), tensors_.size() * sizeof(ArcjetTensorDesc));
    if (!r.ok()) return r;
  }
  if (!metadata_kv_.empty()) {
    r = write_all(fp_, metadata_kv_.data(), metadata_kv_.size());
    if (!r.ok()) return r;
  }

  // Zero-fill only alignment padding gaps (metadata->arena0, inter-arena, intra-arena gaps,
  // and any sub-slice padding inside interleaved expert slots) so payloads are never written twice.
  uint64_t prev_end = meta_end;
  for (size_t a_idx = 0; a_idx < arenas_.size(); ++a_idx) {
    const auto& arena = arenas_[a_idx];
    if (arena.file_offset > prev_end) {
      if (!seek_abs(fp_, prev_end)) {
        return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed for arena gap");
      }
      r = write_zeros(fp_, arena.file_offset - prev_end);
      if (!r.ok()) return r;
    }
    uint64_t t_prev_end = 0;
    for (const auto& sp : arena_spans[a_idx]) {
      if (sp.offset > t_prev_end) {
        if (!seek_abs(fp_, arena.file_offset + t_prev_end)) {
          return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed for tensor gap");
        }
        r = write_zeros(fp_, sp.offset - t_prev_end);
        if (!r.ok()) return r;
      }
      if (sp.unit && sp.unit->joint_stride > 0) {
        const auto& u = *sp.unit;
        bool has_sub_pad = false;
        for (size_t ti = 0; ti < u.tids.size(); ++ti) {
          const uint64_t end_sub = u.sub_offsets[ti] + u.exp_bytes[ti];
          const uint64_t next_sub =
              (ti + 1 < u.tids.size()) ? u.sub_offsets[ti + 1] : u.joint_stride;
          if (next_sub > end_sub) has_sub_pad = true;
        }
        if (has_sub_pad) {
          for (uint64_t e = 0; e < u.num_experts; ++e) {
            const uint64_t exp_base = arena.file_offset + sp.offset + e * u.joint_stride;
            for (size_t ti = 0; ti < u.tids.size(); ++ti) {
              const uint64_t end_sub = u.sub_offsets[ti] + u.exp_bytes[ti];
              const uint64_t next_sub =
                  (ti + 1 < u.tids.size()) ? u.sub_offsets[ti + 1] : u.joint_stride;
              if (next_sub > end_sub) {
                if (!seek_abs(fp_, exp_base + end_sub)) {
                  return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed for interleave pad");
                }
                r = write_zeros(fp_, next_sub - end_sub);
                if (!r.ok()) return r;
              }
            }
          }
        }
      }
      t_prev_end = sp.offset + sp.size;
    }
    if (arena.byte_size > t_prev_end) {
      if (!seek_abs(fp_, arena.file_offset + t_prev_end)) {
        return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed for arena tail");
      }
      r = write_zeros(fp_, arena.byte_size - t_prev_end);
      if (!r.ok()) return r;
    }
    prev_end = arena.file_offset + arena.byte_size;
  }

  layout_frozen_ = true;
  cur_file_pos_valid_ = false;
  return Result<void>::Ok();
}

Result<void> ArcjetWriter::write_tensor_chunk(uint32_t tensor_idx,
                                              const void* data,
                                              size_t size) {
  if (!opened_ || !layout_frozen_ || finalized_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "writer not ready for tensor writes");
  }
  if (tensor_idx >= tensors_.size()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "tensor_idx out of range");
  }
  const auto& desc = tensors_[tensor_idx];
  const uint64_t written = bytes_written_[tensor_idx];
  if (size > desc.byte_size - written) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "tensor write exceeds planned byte_size: " + std::string(desc.name));
  }
  if (size == 0) {
    return Result<void>::Ok();
  }

  if (desc.ndim == 3 && desc.shape[3] > 1) {
    const uint64_t E = desc.shape[0];
    const uint64_t exp_bytes = desc.byte_size / E;
    const uint64_t stride = desc.shape[3];
    const auto* src = static_cast<const uint8_t*>(data);
    uint64_t logical_off = written;
    size_t rem = size;
    while (rem > 0) {
      const uint64_t e = logical_off / exp_bytes;
      const uint64_t in_exp = logical_off % exp_bytes;
      const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, exp_bytes - in_exp));
      const uint64_t file_off =
          arenas_[desc.arena_id].file_offset + desc.arena_offset + e * stride + in_exp;
      if (!seek_to(file_off)) {
        return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko failed for interleaved chunk");
      }
      auto r = write_bytes(src, take);
      if (!r.ok()) return r;
      tensor_crcs_[tensor_idx] = crc32c(src, take, tensor_crcs_[tensor_idx]);
      src += take;
      logical_off += take;
      rem -= take;
    }
    bytes_written_[tensor_idx] += size;
    return Result<void>::Ok();
  }

  const uint64_t file_off = arenas_[desc.arena_id].file_offset + desc.arena_offset + written;
  if (!seek_to(file_off)) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko failed for tensor chunk");
  }
  auto r = write_bytes(data, size);
  if (!r.ok()) {
    return r;
  }
  tensor_crcs_[tensor_idx] = crc32c(data, size, tensor_crcs_[tensor_idx]);
  bytes_written_[tensor_idx] += size;
  return Result<void>::Ok();
}

Result<void> ArcjetWriter::finish_tensor(uint32_t tensor_idx) {
  if (!opened_ || !layout_frozen_ || finalized_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "writer not ready to finish tensor");
  }
  if (tensor_idx >= tensors_.size()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "tensor_idx out of range");
  }
  if (bytes_written_[tensor_idx] != tensors_[tensor_idx].byte_size) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "incomplete tensor write for " +
                                 std::string(tensors_[tensor_idx].name));
  }
  tensors_[tensor_idx].crc32c = tensor_crcs_[tensor_idx];
  tensor_finished_[tensor_idx] = true;
  return Result<void>::Ok();
}

Result<void> ArcjetWriter::write_tensor(uint32_t tensor_idx, const void* data, size_t size) {
  auto r = write_tensor_chunk(tensor_idx, data, size);
  if (!r.ok()) {
    return r;
  }
  return finish_tensor(tensor_idx);
}

Result<void> ArcjetWriter::finalize() {
  if (!opened_ || !layout_frozen_ || finalized_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "ArcjetWriter::finalize invalid state");
  }
  for (size_t i = 0; i < tensors_.size(); ++i) {
    if (!tensor_finished_[i]) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "tensor not finished: " + std::string(tensors_[i].name));
    }
  }
  if (std::fflush(fp_) != 0) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "fflush failed before final hashing");
  }
  cur_file_pos_valid_ = false;

  // Stream each arena's on-disk bytes in 4 MiB chunks to compute arena CRC32C and payload SHA-256.
  std::vector<uint8_t> buf(kStreamChunkBytes);
  Sha256 payload_sha;
  for (auto& arena : arenas_) {
    if (!seek_abs(fp_, arena.file_offset)) {
      return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed for arena hashing");
    }
    uint32_t acrc = 0;
    uint64_t rem = arena.byte_size;
    while (rem > 0) {
      const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
      auto rr = read_all(fp_, buf.data(), chunk);
      if (!rr.ok()) return rr;
      acrc = crc32c(buf.data(), chunk, acrc);
      payload_sha.update(buf.data(), chunk);
      rem -= chunk;
    }
    arena.crc32c = acrc;
  }

  const auto psha = payload_sha.finish();
  std::memcpy(header_.payload_sha256, psha.data(), 32);
  header_.directory_crc32c = compute_directory_crc(config_, arenas_, tensors_);
  header_.header_crc32c =
      crc32c(&header_, offsetof(ArcjetHeader, header_crc32c), 0);

  if (!seek_abs(fp_, 0)) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "seek(0) failed in finalize");
  }
  auto r = write_all(fp_, &header_, sizeof(header_));
  if (!r.ok()) return r;
  r = write_all(fp_, &config_, sizeof(config_));
  if (!r.ok()) return r;
  if (!arenas_.empty()) {
    r = write_all(fp_, arenas_.data(), arenas_.size() * sizeof(ArcjetArenaDesc));
    if (!r.ok()) return r;
  }
  if (!tensors_.empty()) {
    r = write_all(fp_, tensors_.data(), tensors_.size() * sizeof(ArcjetTensorDesc));
    if (!r.ok()) return r;
  }
  if (std::fflush(fp_) != 0) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "fflush failed in finalize");
  }

  finalized_ = true;
  close_file();
  return Result<void>::Ok();
}

// -----------------------------------------------------------------------------
// ArcjetReader
// -----------------------------------------------------------------------------

ArcjetReader::~ArcjetReader() {
  close_file();
}

void ArcjetReader::close_file() noexcept {
  if (fp_) {
    std::fclose(fp_);
    fp_ = nullptr;
  }
}

Result<void> ArcjetReader::open(const std::string& path) {
  close_file();
  arenas_.clear();
  tensors_.clear();
  metadata_kv_.clear();

  fp_ = std::fopen(path.c_str(), "rb");
  if (!fp_) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed to open .arcjet file: " + path);
  }
  if (::fseeko(fp_, 0, SEEK_END) != 0) {
    close_file();
    return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko(SEEK_END) failed");
  }
  const off_t end_pos = ::ftello(fp_);
  if (end_pos < static_cast<off_t>(sizeof(ArcjetHeader))) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "file smaller than ArcjetHeader");
  }
  file_size_ = static_cast<uint64_t>(end_pos);

  if (!seek_abs(fp_, 0)) {
    close_file();
    return Result<void>::Err(ErrorCode::IO_ERROR, "seek(0) failed");
  }
  auto r = read_all(fp_, &header_, sizeof(header_));
  if (!r.ok()) {
    close_file();
    return r;
  }

  constexpr char kExpectedMagic[8] = {'A', 'R', 'C', 'J', '\0', '\0', '\0', '\1'};
  if (std::memcmp(header_.magic, kExpectedMagic, 8) != 0) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid .arcjet magic");
  }
  if (header_.header_size != sizeof(ArcjetHeader) ||
      header_.format_version != kArcjetFormatVersion) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "unsupported .arcjet header_size or format_version");
  }

  const uint32_t expected_hcrc =
      crc32c(&header_, offsetof(ArcjetHeader, header_crc32c), 0);
  if (header_.header_crc32c != expected_hcrc) {
    close_file();
    return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH, "header_crc32c mismatch");
  }

  if (header_.model_config_size != sizeof(ArcjetModelConfig) ||
      header_.model_config_offset > file_size_ ||
      header_.model_config_size > file_size_ - header_.model_config_offset) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid model_config bounds");
  }

  const uint64_t arenas_bytes =
      static_cast<uint64_t>(header_.arena_count) * sizeof(ArcjetArenaDesc);
  const uint64_t tensors_bytes =
      static_cast<uint64_t>(header_.tensor_count) * sizeof(ArcjetTensorDesc);
  if (header_.arena_table_offset > file_size_ ||
      arenas_bytes > file_size_ - header_.arena_table_offset ||
      header_.tensor_table_offset > file_size_ ||
      tensors_bytes > file_size_ - header_.tensor_table_offset) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid arena/tensor table bounds");
  }
  if (header_.metadata_kv_size > 0 &&
      (header_.metadata_kv_offset > file_size_ ||
       header_.metadata_kv_size > file_size_ - header_.metadata_kv_offset)) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid metadata_kv bounds");
  }

  if (!seek_abs(fp_, header_.model_config_offset)) {
    close_file();
    return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed for model_config");
  }
  r = read_all(fp_, &config_, sizeof(config_));
  if (!r.ok()) {
    close_file();
    return r;
  }

  arenas_.resize(header_.arena_count);
  if (!arenas_.empty()) {
    if (!seek_abs(fp_, header_.arena_table_offset)) {
      close_file();
      return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed for arena table");
    }
    r = read_all(fp_, arenas_.data(), arenas_bytes);
    if (!r.ok()) {
      close_file();
      return r;
    }
  }

  tensors_.resize(header_.tensor_count);
  if (!tensors_.empty()) {
    if (!seek_abs(fp_, header_.tensor_table_offset)) {
      close_file();
      return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed for tensor table");
    }
    r = read_all(fp_, tensors_.data(), tensors_bytes);
    if (!r.ok()) {
      close_file();
      return r;
    }
  }

  const uint32_t dir_crc = compute_directory_crc(config_, arenas_, tensors_);
  if (dir_crc != header_.directory_crc32c) {
    close_file();
    return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH, "directory_crc32c mismatch");
  }

  if (header_.metadata_kv_size > 0) {
    metadata_kv_.resize(header_.metadata_kv_size);
    if (!seek_abs(fp_, header_.metadata_kv_offset)) {
      close_file();
      return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed for metadata_kv");
    }
    r = read_all(fp_, metadata_kv_.data(), header_.metadata_kv_size);
    if (!r.ok()) {
      close_file();
      return r;
    }
  }

  for (size_t i = 0; i < arenas_.size(); ++i) {
    const auto& a = arenas_[i];
    if (a.arena_id != i) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "non-sequential arena_id");
    }
    if ((a.file_offset % kArcjetArenaAlignment) != 0) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "arena file_offset is not 2 MiB aligned");
    }
    if (a.memory_domain == static_cast<uint32_t>(MemoryDomain::USM_DEVICE) &&
        a.byte_size > kArcjetMaxArenaBytes) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "USM_Device arena exceeds 2 GiB");
    }
    if (a.file_offset > file_size_ || a.byte_size > file_size_ - a.file_offset) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "arena exceeds file bounds");
    }
  }

  const bool has_interleaved_flag = (header_.flags & header_flags::kMoeExpertInterleaved) != 0;
  for (const auto& t : tensors_) {
    if (std::memchr(t.name, '\0', sizeof(t.name)) == nullptr) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "unterminated tensor name");
    }
    if (t.arena_id >= arenas_.size()) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "tensor arena_id out of bounds");
    }
    if ((t.arena_offset % kArcjetTensorAlignment) != 0) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "tensor not 64B aligned");
    }
    if (t.layout != static_cast<uint16_t>(ArcjetLayout::ROW_MAJOR) &&
        (t.arena_offset % kArcjetXmxTensorAlignment) != 0) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "XE tensor not 256B aligned");
    }
    const auto& a = arenas_[t.arena_id];
    if (t.ndim == 3 && t.shape[3] > 1) {
      if (!has_interleaved_flag) {
        close_file();
        return Result<void>::Err(
            ErrorCode::CORRUPT_FORMAT,
            "mismatched metadata: interleaved expert stride set without kMoeExpertInterleaved flag "
            "(repack required): " +
                std::string(t.name));
      }
      const uint64_t E = t.shape[0];
      const uint64_t stride = t.shape[3];
      if (E == 0 || (t.byte_size % E) != 0) {
        close_file();
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "invalid interleaved expert count/size: " + std::string(t.name));
      }
      const uint64_t exp_bytes = t.byte_size / E;
      if (stride < exp_bytes || (stride % kArcjetXmxTensorAlignment) != 0) {
        close_file();
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "invalid interleaved expert stride: " + std::string(t.name));
      }
      uint64_t span_prev = 0;
      uint64_t span_total = 0;
      if (!mul_u64_checked(E - 1ULL, stride, span_prev) ||
          !add_u64_checked(span_prev, exp_bytes, span_total) || t.arena_offset > a.byte_size ||
          span_total > a.byte_size - t.arena_offset) {
        close_file();
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "interleaved tensor exceeds arena bounds: " + std::string(t.name));
      }
    } else {
      if (has_interleaved_flag && t.ndim == 3 && is_routed_moe_expert_tensor_name(t.name)) {
        close_file();
        return Result<void>::Err(
            ErrorCode::CORRUPT_FORMAT,
            "mismatched metadata: kMoeExpertInterleaved flag set but MoE tensor lacks interleaved "
            "stride (repack required): " +
                std::string(t.name));
      }
      if (t.arena_offset > a.byte_size || t.byte_size > a.byte_size - t.arena_offset) {
        close_file();
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "tensor exceeds arena bounds");
      }
    }
  }

  return Result<void>::Ok();
}

Result<void> ArcjetReader::verify_payloads(bool verify_tensor_crcs) const {
  if (!fp_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "ArcjetReader not opened");
  }
  std::vector<uint8_t> buf(kStreamChunkBytes);
  Sha256 payload_sha;

  struct ArenaCrcSegment {
    uint64_t begin = 0;
    uint64_t end = 0;
    uint32_t tid = 0;
  };
  std::vector<std::vector<ArenaCrcSegment>> arena_segs;
  std::vector<bool> arena_disjoint;
  std::vector<uint32_t> computed_tcrcs;

  if (verify_tensor_crcs) {
    arena_segs.resize(arenas_.size());
    arena_disjoint.assign(arenas_.size(), true);
    computed_tcrcs.assign(tensors_.size(), 0u);

    for (size_t ti = 0; ti < tensors_.size(); ++ti) {
      const auto& t = tensors_[ti];
      if (t.byte_size == 0) continue;
      auto& segs = arena_segs[t.arena_id];
      if (t.ndim == 3 && t.shape[3] > 1) {
        const uint64_t E = t.shape[0];
        const uint64_t exp_bytes = t.byte_size / E;
        const uint64_t stride = t.shape[3];
        for (uint64_t e = 0; e < E; ++e) {
          const uint64_t off = t.arena_offset + e * stride;
          segs.push_back({off, off + exp_bytes, static_cast<uint32_t>(ti)});
        }
      } else {
        segs.push_back(
            {t.arena_offset, t.arena_offset + t.byte_size, static_cast<uint32_t>(ti)});
      }
    }

    for (size_t ai = 0; ai < arenas_.size(); ++ai) {
      auto& segs = arena_segs[ai];
      std::sort(segs.begin(), segs.end(),
                [](const ArenaCrcSegment& a, const ArenaCrcSegment& b) {
                  if (a.begin != b.begin) return a.begin < b.begin;
                  if (a.end != b.end) return a.end < b.end;
                  return a.tid < b.tid;
                });
      for (size_t s = 1; s < segs.size(); ++s) {
        if (segs[s].begin < segs[s - 1].end) {
          arena_disjoint[ai] = false;
          break;
        }
      }
    }
  }

  for (size_t ai = 0; ai < arenas_.size(); ++ai) {
    const auto& arena = arenas_[ai];
    if (!seek_abs(fp_, arena.file_offset)) {
      return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed verifying arena");
    }
    uint32_t acrc = 0;
    uint64_t arena_off = 0;
    size_t seg_idx = 0;
    while (arena_off < arena.byte_size) {
      const size_t chunk =
          static_cast<size_t>(std::min<uint64_t>(arena.byte_size - arena_off, buf.size()));
      auto r = read_all(fp_, buf.data(), chunk);
      if (!r.ok()) return r;
      acrc = crc32c(buf.data(), chunk, acrc);
      payload_sha.update(buf.data(), chunk);

      if (verify_tensor_crcs && arena_disjoint[ai]) {
        const uint64_t chunk_lo = arena_off;
        const uint64_t chunk_hi = arena_off + chunk;
        const auto& segs = arena_segs[ai];
        while (seg_idx < segs.size() && segs[seg_idx].begin < chunk_hi) {
          const auto& seg = segs[seg_idx];
          const uint64_t lo = std::max(seg.begin, chunk_lo);
          const uint64_t hi = std::min(seg.end, chunk_hi);
          if (hi > lo) {
            computed_tcrcs[seg.tid] = crc32c(buf.data() + static_cast<size_t>(lo - chunk_lo),
                                             static_cast<size_t>(hi - lo), computed_tcrcs[seg.tid]);
          }
          if (seg.end <= chunk_hi) {
            ++seg_idx;
          } else {
            break;
          }
        }
      }

      arena_off += chunk;
    }
    if (acrc != arena.crc32c) {
      return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH,
                               "arena CRC32C mismatch at arena " + std::to_string(arena.arena_id));
    }
  }

  const auto psha = payload_sha.finish();
  if (std::memcmp(psha.data(), header_.payload_sha256, 32) != 0) {
    return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH, "payload_sha256 mismatch");
  }

  if (verify_tensor_crcs) {
    for (size_t ti = 0; ti < tensors_.size(); ++ti) {
      const auto& t = tensors_[ti];
      uint32_t tcrc = computed_tcrcs[ti];
      if (!arena_disjoint[t.arena_id]) {
        tcrc = 0;
        if (t.ndim == 3 && t.shape[3] > 1) {
          const uint64_t E = t.shape[0];
          const uint64_t exp_bytes = t.byte_size / E;
          const uint64_t stride = t.shape[3];
          for (uint64_t e = 0; e < E; ++e) {
            const uint64_t file_off =
                arenas_[t.arena_id].file_offset + t.arena_offset + e * stride;
            if (!seek_abs(fp_, file_off)) {
              return Result<void>::Err(ErrorCode::IO_ERROR,
                                       "seek failed verifying interleaved tensor");
            }
            uint64_t rem = exp_bytes;
            while (rem > 0) {
              const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
              auto r = read_all(fp_, buf.data(), chunk);
              if (!r.ok()) return r;
              tcrc = crc32c(buf.data(), chunk, tcrc);
              rem -= chunk;
            }
          }
        } else {
          const uint64_t file_off = arenas_[t.arena_id].file_offset + t.arena_offset;
          if (!seek_abs(fp_, file_off)) {
            return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed verifying tensor");
          }
          uint64_t rem = t.byte_size;
          while (rem > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
            auto r = read_all(fp_, buf.data(), chunk);
            if (!r.ok()) return r;
            tcrc = crc32c(buf.data(), chunk, tcrc);
            rem -= chunk;
          }
        }
      }
      if (tcrc != t.crc32c) {
        return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH,
                                 "tensor CRC32C mismatch: " + std::string(t.name));
      }
    }
  }

  return Result<void>::Ok();
}

const ArcjetTensorDesc* ArcjetReader::find_tensor(const std::string& name) const noexcept {
  for (const auto& t : tensors_) {
    if (name == t.name) {
      return &t;
    }
  }
  return nullptr;
}

Result<void> ArcjetReader::read_tensor(const std::string& name,
                                       void* dst,
                                       size_t dst_bytes) const {
  for (size_t i = 0; i < tensors_.size(); ++i) {
    if (name == tensors_[i].name) {
      if (dst_bytes != tensors_[i].byte_size) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "buffer size mismatch for tensor " + name);
      }
      return read_tensor_slice(static_cast<uint32_t>(i), 0, dst, dst_bytes);
    }
  }
  return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "tensor not found: " + name);
}

Result<void> ArcjetReader::read_tensor_slice(uint32_t tensor_idx,
                                             uint64_t offset,
                                             void* dst,
                                             size_t bytes) const {
  if (!fp_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "ArcjetReader not opened");
  }
  if (tensor_idx >= tensors_.size()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "tensor_idx out of range");
  }
  const auto& t = tensors_[tensor_idx];
  if (offset > t.byte_size || bytes > t.byte_size - offset) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "tensor slice out of bounds");
  }
  if (bytes == 0) {
    return Result<void>::Ok();
  }
  if (t.ndim == 3 && t.shape[3] > 1) {
    const uint64_t E = t.shape[0];
    const uint64_t exp_bytes = t.byte_size / E;
    const uint64_t stride = t.shape[3];
    auto* out = static_cast<uint8_t*>(dst);
    uint64_t logical_off = offset;
    size_t rem = bytes;
    while (rem > 0) {
      const uint64_t e = logical_off / exp_bytes;
      const uint64_t in_exp = logical_off % exp_bytes;
      const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, exp_bytes - in_exp));
      const uint64_t file_off =
          arenas_[t.arena_id].file_offset + t.arena_offset + e * stride + in_exp;
      if (!seek_abs(fp_, file_off)) {
        return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed reading interleaved slice");
      }
      auto r = read_all(fp_, out, take);
      if (!r.ok()) return r;
      out += take;
      logical_off += take;
      rem -= take;
    }
    return Result<void>::Ok();
  }
  const uint64_t file_off = arenas_[t.arena_id].file_offset + t.arena_offset + offset;
  if (!seek_abs(fp_, file_off)) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed reading tensor slice");
  }
  return read_all(fp_, dst, bytes);
}

// -----------------------------------------------------------------------------
// EngramWriter
// -----------------------------------------------------------------------------

EngramWriter::~EngramWriter() {
  close_file();
}

void EngramWriter::close_file() noexcept {
  if (fp_) {
    std::fclose(fp_);
    fp_ = nullptr;
  }
}

Result<void> EngramWriter::open(const std::string& path, const ArcjetEngramHeader& hdr) {
  if (opened_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "EngramWriter already opened");
  }
  constexpr char kMagic[8] = {'A', 'R', 'C', 'E', '\0', '\0', '\0', '\1'};
  if (std::memcmp(hdr.magic, kMagic, 8) != 0 || hdr.format_version != kArcjetFormatVersion) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid EngramHeader magic/version");
  }
  if (hdr.row_dim != Qwen4Config::ple_row_dim || hdr.row_byte_stride == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Engram row_dim must be 128 and stride > 0");
  }
  if (hdr.data_offset < sizeof(ArcjetEngramHeader) ||
      (hdr.data_offset % kArcjetArenaAlignment) != 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Engram data_offset must be 2 MiB aligned");
  }

  fp_ = std::fopen(path.c_str(), "w+b");
  if (!fp_) {
    return Result<void>::Err(ErrorCode::IO_ERROR,
                             "failed to open output .arcjet-engram: " + path);
  }

  header_ = hdr;
  header_.header_crc32c = 0;
  std::memset(header_.data_sha256, 0, sizeof(header_.data_sha256));
  sha_ = Sha256{};
  rows_written_ = 0;
  finalized_ = false;

  auto r = write_all(fp_, &header_, sizeof(header_));
  if (!r.ok()) {
    close_file();
    return r;
  }
  if (header_.data_offset > sizeof(header_)) {
    r = write_zeros(fp_, header_.data_offset - sizeof(header_));
    if (!r.ok()) {
      close_file();
      return r;
    }
  }

  opened_ = true;
  return Result<void>::Ok();
}

Result<void> EngramWriter::write_rows(const void* data, uint64_t num_rows_chunk) {
  if (!opened_ || finalized_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "EngramWriter not writable");
  }
  if (num_rows_chunk > header_.num_rows - rows_written_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "write exceeds header.num_rows");
  }
  if (num_rows_chunk == 0) {
    return Result<void>::Ok();
  }
  uint64_t bytes = 0;
  if (!mul_u64_checked(num_rows_chunk, static_cast<uint64_t>(header_.row_byte_stride), bytes) ||
      bytes > std::numeric_limits<size_t>::max()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "engram write byte size overflow");
  }
  auto r = write_all(fp_, data, static_cast<size_t>(bytes));
  if (!r.ok()) return r;
  sha_.update(data, static_cast<size_t>(bytes));
  rows_written_ += num_rows_chunk;
  return Result<void>::Ok();
}

Result<void> EngramWriter::finalize() {
  if (!opened_ || finalized_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "EngramWriter invalid state");
  }
  if (rows_written_ != header_.num_rows) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "incomplete Engram rows written");
  }
  const auto digest = sha_.finish();
  std::memcpy(header_.data_sha256, digest.data(), 32);
  header_.header_crc32c =
      crc32c(&header_, offsetof(ArcjetEngramHeader, header_crc32c), 0);

  if (!seek_abs(fp_, 0)) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "seek(0) failed in Engram finalize");
  }
  auto r = write_all(fp_, &header_, sizeof(header_));
  if (!r.ok()) return r;
  if (std::fflush(fp_) != 0) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "fflush failed in Engram finalize");
  }
  finalized_ = true;
  close_file();
  return Result<void>::Ok();
}

// -----------------------------------------------------------------------------
// EngramReader
// -----------------------------------------------------------------------------

EngramReader::~EngramReader() {
  close_file();
}

void EngramReader::close_file() noexcept {
  if (fp_) {
    std::fclose(fp_);
    fp_ = nullptr;
  }
}

Result<void> EngramReader::open(const std::string& path) {
  close_file();
  fp_ = std::fopen(path.c_str(), "rb");
  if (!fp_) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed to open .arcjet-engram: " + path);
  }
  if (::fseeko(fp_, 0, SEEK_END) != 0) {
    close_file();
    return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko(SEEK_END) failed");
  }
  const off_t end_pos = ::ftello(fp_);
  if (end_pos < static_cast<off_t>(sizeof(ArcjetEngramHeader))) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "file smaller than ArcjetEngramHeader");
  }
  file_size_ = static_cast<uint64_t>(end_pos);

  if (!seek_abs(fp_, 0)) {
    close_file();
    return Result<void>::Err(ErrorCode::IO_ERROR, "seek(0) failed");
  }
  auto r = read_all(fp_, &header_, sizeof(header_));
  if (!r.ok()) {
    close_file();
    return r;
  }
  constexpr char kMagic[8] = {'A', 'R', 'C', 'E', '\0', '\0', '\0', '\1'};
  if (std::memcmp(header_.magic, kMagic, 8) != 0 ||
      header_.format_version != kArcjetFormatVersion) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid .arcjet-engram magic/version");
  }
  const uint32_t expected_hcrc =
      crc32c(&header_, offsetof(ArcjetEngramHeader, header_crc32c), 0);
  if (header_.header_crc32c != expected_hcrc) {
    close_file();
    return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH, "engram header_crc32c mismatch");
  }
  if ((header_.data_offset % kArcjetArenaAlignment) != 0 ||
      header_.row_dim != Qwen4Config::ple_row_dim || header_.row_byte_stride == 0) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid engram geometry/alignment");
  }
  if (header_.data_offset > file_size_ ||
      header_.num_rows > (file_size_ - header_.data_offset) / header_.row_byte_stride) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "engram data exceeds file bounds");
  }
  return Result<void>::Ok();
}

Result<void> EngramReader::verify_data_sha256() const {
  if (!fp_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "EngramReader not opened");
  }
  if (!seek_abs(fp_, header_.data_offset)) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed verifying engram data");
  }
  std::vector<uint8_t> buf(kStreamChunkBytes);
  Sha256 sha;
  uint64_t rem = 0;
  if (!mul_u64_checked(header_.num_rows, static_cast<uint64_t>(header_.row_byte_stride), rem)) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "engram payload byte size overflow");
  }
  while (rem > 0) {
    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
    auto r = read_all(fp_, buf.data(), chunk);
    if (!r.ok()) return r;
    sha.update(buf.data(), chunk);
    rem -= chunk;
  }
  const auto digest = sha.finish();
  if (std::memcmp(digest.data(), header_.data_sha256, 32) != 0) {
    return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH, "engram data_sha256 mismatch");
  }
  return Result<void>::Ok();
}

Result<void> EngramReader::read_rows(uint64_t start_row,
                                     uint64_t count,
                                     void* dst,
                                     size_t dst_bytes) const {
  if (!fp_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "EngramReader not opened");
  }
  if (start_row > header_.num_rows || count > header_.num_rows - start_row) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "engram row range out of bounds");
  }
  uint64_t needed = 0;
  uint64_t start_bytes = 0;
  uint64_t file_off = 0;
  if (!mul_u64_checked(count, static_cast<uint64_t>(header_.row_byte_stride), needed) ||
      !mul_u64_checked(start_row, static_cast<uint64_t>(header_.row_byte_stride), start_bytes) ||
      !add_u64_checked(header_.data_offset, start_bytes, file_off)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "engram read offset/size overflow");
  }
  if (dst_bytes != needed) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "dst_bytes mismatch");
  }
  if (!seek_abs(fp_, file_off)) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "seek failed reading engram rows");
  }
  return read_all(fp_, dst, static_cast<size_t>(needed));
}

}  // namespace arcjet::pack
