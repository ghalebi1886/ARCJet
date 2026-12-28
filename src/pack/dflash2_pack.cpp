#include "arcjet/dflash2_pack.h"

#include "arcjet/checksum.h"
#include "arcjet/packer.h"
#include "arcjet/repack_xe.h"
#include "arcjet/safetensors_reader.h"

#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace arcjet::pack {

namespace {

namespace fs = std::filesystem;

bool ends_with(const std::string& s, const char* suffix) {
  const size_t n = std::strlen(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

struct Dflash2Expected {
  std::string name;
  std::vector<uint64_t> shape;
};

std::vector<Dflash2Expected> expected_dflash2_tensors() {
  const ArcjetDflash2Config cfg{};
  const uint64_t H = cfg.hidden_size;
  const uint64_t FF = cfg.intermediate_size;
  const uint64_t V = cfg.vocab_size;
  const uint64_t R = cfg.selector_rank;
  const uint64_t q_dim = static_cast<uint64_t>(cfg.num_attention_heads) * cfg.head_dim;
  const uint64_t kv_dim = static_cast<uint64_t>(cfg.num_key_value_heads) * cfg.head_dim;
  const uint64_t groups = cfg.hidden_size / cfg.conv_group_size;
  const uint64_t conv_rows = 2ULL * cfg.conv_kernel_size * groups;
  const uint64_t taps = 5ULL;
  std::vector<Dflash2Expected> out;
  out.reserve(81);
  out.push_back({"candidate_selector.hidden_projection.weight", {R, H}});
  out.push_back({"candidate_selector.predecessor_codebook", {V, R}});
  out.push_back({"candidate_selector.successor_codebook", {V, R}});
  out.push_back({"fc.weight", {H, taps * H}});
  out.push_back({"hidden_norm.weight", {H}});
  for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    out.push_back({p + "attention_conv.base_kernel", {2, cfg.conv_kernel_size, H}});
    out.push_back({p + "attention_conv.kernel_projection.weight", {conv_rows, H}});
    out.push_back({p + "input_layernorm.weight", {H}});
    out.push_back({p + "mlp.down_proj.weight", {H, FF}});
    out.push_back({p + "mlp.gate_proj.weight", {FF, H}});
    out.push_back({p + "mlp.up_proj.weight", {FF, H}});
    out.push_back({p + "mlp_conv.base_kernel", {2, cfg.conv_kernel_size, H}});
    out.push_back({p + "mlp_conv.kernel_projection.weight", {conv_rows, H}});
    out.push_back({p + "post_attention_layernorm.weight", {H}});
    out.push_back({p + "self_attn.k_norm.weight", {cfg.head_dim}});
    out.push_back({p + "self_attn.k_proj.weight", {kv_dim, H}});
    out.push_back({p + "self_attn.o_proj.weight", {H, q_dim}});
    out.push_back({p + "self_attn.q_norm.weight", {cfg.head_dim}});
    out.push_back({p + "self_attn.q_proj.weight", {q_dim, H}});
    out.push_back({p + "self_attn.v_proj.weight", {kv_dim, H}});
  }
  out.push_back({"norm.weight", {H}});
  return out;
}

struct Target {
  ArcjetDType dtype = ArcjetDType::FP32;
  ArcjetLayout layout = ArcjetLayout::ROW_MAJOR;
  uint16_t group_size = 0;
};

Target choose_dflash2_target(const std::string& name, Dflash2CodebookQuant cbq) {
  if (name == "fc.weight" || ends_with(name, "_proj.weight") ||
      ends_with(name, "attention_conv.kernel_projection.weight") ||
      ends_with(name, "mlp_conv.kernel_projection.weight")) {
    return {ArcjetDType::W4_XE, ArcjetLayout::XE_SG8_NIBBLE, 32};
  }
  if (name == "candidate_selector.predecessor_codebook" ||
      name == "candidate_selector.successor_codebook") {
    if (cbq == Dflash2CodebookQuant::W4_XE) {
      return {ArcjetDType::W4_XE, ArcjetLayout::XE_SG8_NIBBLE, 32};
    }
    return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, 32};
  }
  if (name == "candidate_selector.hidden_projection.weight") {
    return {ArcjetDType::W8_XE, ArcjetLayout::XE_VNNI4, 32};
  }
  return {ArcjetDType::FP32, ArcjetLayout::ROW_MAJOR, 0};
}

bool is_xe_dtype(uint16_t dt) noexcept {
  switch (static_cast<ArcjetDType>(dt)) {
    case ArcjetDType::FP16_XE:
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE:
    case ArcjetDType::W4_XE:
    case ArcjetDType::IQ4_XS_XE:
    case ArcjetDType::Q4_K_XE:
    case ArcjetDType::Q5_K_XE:
    case ArcjetDType::Q6_K_XE:
    case ArcjetDType::W6_XE:
    case ArcjetDType::W5_XE:
      return true;
    default:
      return false;
  }
}

bool write_all(std::FILE* fp, const void* data, size_t bytes) {
  return bytes == 0 || std::fwrite(data, 1, bytes, fp) == bytes;
}

bool write_zeros(std::FILE* fp, uint64_t bytes) {
  static const std::vector<uint8_t> kZeros(1ULL << 20, 0);
  while (bytes > 0) {
    const size_t take = static_cast<size_t>(std::min<uint64_t>(bytes, kZeros.size()));
    if (std::fwrite(kZeros.data(), 1, take, fp) != take) return false;
    bytes -= take;
  }
  return true;
}

uint64_t align_up_u64(uint64_t v, uint64_t a) { return (v + a - 1ULL) & ~(a - 1ULL); }

struct PlannedDflash2Tensor {
  const SafetensorsTensorInfo* src = nullptr;
  std::string name;
  Target enc;
  uint8_t ndim = 0;
  std::array<uint64_t, 4> shape = {};
  uint64_t byte_size = 0;
  uint32_t arena_id = 0;
  uint64_t arena_offset = 0;
  uint32_t crc32c = 0;
};

}  // namespace

Result<Dflash2PackReport> pack_dflash2_checkpoint(const Dflash2PackOptions& opts,
                                                  std::ostream& log_out) {
  if (opts.input_path.empty() || opts.output_path.empty()) {
    return Result<Dflash2PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                          "pack_dflash2 requires input_path and output_path");
  }
  if (opts.max_arena_bytes == 0 || opts.max_arena_bytes > kArcjetMaxArenaBytes) {
    return Result<Dflash2PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                          "max_arena_bytes must be in (0, 2 GiB]");
  }
  SafetensorsReader sr;
  auto r = sr.open(opts.input_path);
  if (!r.ok()) return Result<Dflash2PackReport>::Err(r.error(), r.message());

  const auto expected = expected_dflash2_tensors();
  if (expected.size() != 81) {
    return Result<Dflash2PackReport>::Err(ErrorCode::INTERNAL_ERROR,
                                          "internal DFlash2 manifest count != 81");
  }
  if (sr.tensors().size() != expected.size()) {
    return Result<Dflash2PackReport>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "DFlash2 checkpoint must contain exactly 81 tensors; found " +
            std::to_string(sr.tensors().size()));
  }

  std::vector<PlannedDflash2Tensor> plans;
  plans.reserve(expected.size());
  for (const auto& e : expected) {
    const auto* info = sr.find_tensor(e.name);
    if (info == nullptr) {
      return Result<Dflash2PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                            "DFlash2 checkpoint missing tensor: " + e.name);
    }
    if (info->dtype != SafetensorsDType::BF16) {
      return Result<Dflash2PackReport>::Err(
          ErrorCode::INVALID_ARGUMENT, "DFlash2 tensor must be BF16: " + e.name);
    }
    if (info->shape.size() != e.shape.size()) {
      return Result<Dflash2PackReport>::Err(
          ErrorCode::INVALID_ARGUMENT, "DFlash2 tensor rank mismatch: " + e.name);
    }
    for (size_t d = 0; d < e.shape.size(); ++d) {
      if (info->shape[d] != e.shape[d]) {
        return Result<Dflash2PackReport>::Err(
            ErrorCode::INVALID_ARGUMENT, "DFlash2 tensor shape mismatch: " + e.name);
      }
    }
    PlannedDflash2Tensor pt;
    pt.src = info;
    pt.name = e.name;
    pt.enc = choose_dflash2_target(e.name, opts.codebook_quant);
    pt.ndim = static_cast<uint8_t>(e.shape.size());
    for (size_t d = 0; d < e.shape.size() && d < 4; ++d) pt.shape[d] = e.shape[d];
    if (pt.enc.dtype == ArcjetDType::FP32) {
      uint64_t n = 1;
      for (uint64_t d : e.shape) n *= d;
      pt.byte_size = n * 4ULL;
    } else {
      if (pt.ndim != 2) {
        return Result<Dflash2PackReport>::Err(
            ErrorCode::INVALID_ARGUMENT, "DFlash2 quantized tensor must be 2D: " + e.name);
      }
      pt.byte_size = xe_packed_matrix_bytes(pt.enc.dtype, pt.shape[0], pt.shape[1],
                                            pt.enc.group_size, 1);
    }
    if (pt.byte_size > opts.max_arena_bytes) {
      return Result<Dflash2PackReport>::Err(ErrorCode::INVALID_ARGUMENT,
                                            "DFlash2 tensor exceeds max_arena_bytes: " + e.name);
    }
    plans.push_back(std::move(pt));
  }

  // Layout: place tensors sequentially into <= max_arena_bytes arenas.
  std::vector<ArcjetArenaDesc> arenas;
  uint64_t cursor = 0;
  uint32_t cur_aid = 0;
  auto start_arena = [&]() {
    ArcjetArenaDesc a{};
    a.arena_id = static_cast<uint32_t>(arenas.size());
    a.memory_domain = static_cast<uint32_t>(MemoryDomain::USM_DEVICE);
    arenas.push_back(a);
    cursor = 0;
    cur_aid = a.arena_id;
  };
  start_arena();
  for (auto& pt : plans) {
    const uint64_t align = (pt.enc.layout == ArcjetLayout::ROW_MAJOR) ? kArcjetTensorAlignment
                                                                      : kArcjetXmxTensorAlignment;
    const uint64_t off = align_up_u64(cursor, align);
    const uint64_t end = align_up_u64(off + pt.byte_size, kArcjetTensorAlignment);
    if (cursor > 0 && end > opts.max_arena_bytes) {
      arenas[cur_aid].byte_size = align_up_u64(cursor, kArcjetTensorAlignment);
      start_arena();
    }
    const uint64_t new_off = align_up_u64(cursor, align);
    pt.arena_id = cur_aid;
    pt.arena_offset = new_off;
    cursor = new_off + pt.byte_size;
  }
  arenas[cur_aid].byte_size = align_up_u64(cursor, kArcjetTensorAlignment);

  ArcjetDflash2Config cfg{};
  ArcjetDflash2Header header{};
  const auto source_fp = sr.source_fingerprint();
  std::memcpy(header.source_sha256, source_fp.data(), 32);
  header.config_offset = sizeof(ArcjetDflash2Header);
  header.config_size = sizeof(ArcjetDflash2Config);
  header.arena_table_offset = header.config_offset + header.config_size;
  header.arena_count = static_cast<uint32_t>(arenas.size());
  header.tensor_count = static_cast<uint32_t>(plans.size());
  header.tensor_table_offset =
      header.arena_table_offset + static_cast<uint64_t>(arenas.size()) * sizeof(ArcjetArenaDesc);
  const uint64_t dir_end =
      header.tensor_table_offset + static_cast<uint64_t>(plans.size()) * sizeof(ArcjetTensorDesc);
  header.metadata_kv_offset = 0;
  header.metadata_kv_size = 0;

  uint64_t file_cur = align_up_u64(dir_end, kArcjetArenaAlignment);
  for (auto& a : arenas) {
    a.file_offset = file_cur;
    file_cur = align_up_u64(a.file_offset + a.byte_size, kArcjetArenaAlignment);
  }

  std::vector<ArcjetTensorDesc> tdescs(plans.size());
  for (size_t i = 0; i < plans.size(); ++i) {
    auto& td = tdescs[i];
    std::memcpy(td.name, plans[i].name.data(),
                std::min<size_t>(plans[i].name.size(), sizeof(td.name) - 1));
    td.arena_id = plans[i].arena_id;
    td.dtype = static_cast<uint16_t>(plans[i].enc.dtype);
    td.layout = static_cast<uint16_t>(plans[i].enc.layout);
    td.ndim = plans[i].ndim;
    td.quant_group_size = plans[i].enc.group_size;
    for (int d = 0; d < 4; ++d) td.shape[d] = plans[i].shape[d];
    td.arena_offset = plans[i].arena_offset;
    td.byte_size = plans[i].byte_size;
  }

  const fs::path out_p(opts.output_path);
  if (out_p.has_parent_path()) {
    std::error_code dir_ec;
    fs::create_directories(out_p.parent_path(), dir_ec);
    if (dir_ec) {
      return Result<Dflash2PackReport>::Err(
          ErrorCode::IO_ERROR, "failed to create output directory: " + dir_ec.message());
    }
  }
  const fs::path tmp_p =
      out_p.string() + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
  std::FILE* fp = std::fopen(tmp_p.c_str(), "w+b");
  if (!fp) {
    return Result<Dflash2PackReport>::Err(ErrorCode::IO_ERROR,
                                          "failed to create temp .arcjet-dflash2: " + tmp_p.string());
  }
  auto fail = [&](const std::string& msg) -> Result<Dflash2PackReport> {
    std::fclose(fp);
    std::error_code ec;
    fs::remove(tmp_p, ec);
    return Result<Dflash2PackReport>::Err(ErrorCode::IO_ERROR, msg);
  };

  if (!write_all(fp, &header, sizeof(header)) || !write_all(fp, &cfg, sizeof(cfg)) ||
      !write_all(fp, arenas.data(), arenas.size() * sizeof(ArcjetArenaDesc)) ||
      !write_all(fp, tdescs.data(), tdescs.size() * sizeof(ArcjetTensorDesc))) {
    return fail("failed writing .arcjet-dflash2 directory");
  }

  Sha256 payload_sha;
  uint64_t fpos = dir_end;
  for (size_t ai = 0; ai < arenas.size(); ++ai) {
    auto& a = arenas[ai];
    if (a.file_offset > fpos) {
      if (!write_zeros(fp, a.file_offset - fpos)) return fail("failed writing arena gap");
    }
    uint32_t arena_crc = 0;
    uint64_t arena_pos = 0;
    for (size_t i = 0; i < plans.size(); ++i) {
      if (plans[i].arena_id != ai) continue;
      auto& pt = plans[i];
      if (pt.arena_offset > arena_pos) {
        const uint64_t pad = pt.arena_offset - arena_pos;
        if (!write_zeros(fp, pad)) return fail("failed writing tensor padding");
        // Hash zero padding in chunks.
        static const std::vector<uint8_t> zeros(1ULL << 20, 0);
        uint64_t rem = pad;
        while (rem > 0) {
          const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, zeros.size()));
          arena_crc = crc32c(zeros.data(), take, arena_crc);
          payload_sha.update(zeros.data(), take);
          rem -= take;
        }
        arena_pos += pad;
      }
      auto f32_res = sr.read_tensor_as_f32(pt.name);
      if (!f32_res.ok()) return fail(f32_res.message());
      auto& f32 = f32_res.value();
      std::vector<uint8_t> bytes;
      if (pt.enc.dtype == ArcjetDType::FP32) {
        bytes.resize(f32.size() * 4);
        if (!f32.empty()) std::memcpy(bytes.data(), f32.data(), bytes.size());
      } else {
        auto qr = quantize_f32_to_xe(pt.enc.dtype, pt.enc.group_size, pt.shape[0], pt.shape[1],
                                     f32.data(), bytes, QuantizeOptions{});
        if (!qr.ok()) return fail(qr.message());
      }
      if (bytes.size() != pt.byte_size) {
        return fail("internal byte size mismatch for " + pt.name);
      }
      if (!write_all(fp, bytes.data(), bytes.size())) return fail("failed writing tensor bytes");
      tdescs[i].crc32c = crc32c(bytes.data(), bytes.size(), 0);
      arena_crc = crc32c(bytes.data(), bytes.size(), arena_crc);
      payload_sha.update(bytes.data(), bytes.size());
      arena_pos += bytes.size();
    }
    if (arena_pos < a.byte_size) {
      const uint64_t pad = a.byte_size - arena_pos;
      if (!write_zeros(fp, pad)) return fail("failed writing arena tail padding");
      static const std::vector<uint8_t> zeros(1ULL << 20, 0);
      uint64_t rem = pad;
      while (rem > 0) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, zeros.size()));
        arena_crc = crc32c(zeros.data(), take, arena_crc);
        payload_sha.update(zeros.data(), take);
        rem -= take;
      }
    }
    a.crc32c = arena_crc;
    fpos = a.file_offset + a.byte_size;
  }

  const auto psha = payload_sha.finish();
  std::memcpy(header.payload_sha256, psha.data(), 32);
  uint32_t dir_crc = crc32c(&cfg, sizeof(cfg), 0);
  dir_crc = crc32c(arenas.data(), arenas.size() * sizeof(ArcjetArenaDesc), dir_crc);
  dir_crc = crc32c(tdescs.data(), tdescs.size() * sizeof(ArcjetTensorDesc), dir_crc);
  header.directory_crc32c = dir_crc;
  header.header_crc32c = crc32c(&header, offsetof(ArcjetDflash2Header, header_crc32c), 0);

  if (::fseeko(fp, 0, SEEK_SET) != 0 ||
      !write_all(fp, &header, sizeof(header)) || !write_all(fp, &cfg, sizeof(cfg)) ||
      !write_all(fp, arenas.data(), arenas.size() * sizeof(ArcjetArenaDesc)) ||
      !write_all(fp, tdescs.data(), tdescs.size() * sizeof(ArcjetTensorDesc)) ||
      std::fflush(fp) != 0) {
    return fail("failed finalizing .arcjet-dflash2 header");
  }
  std::fclose(fp);
  fp = nullptr;

  std::error_code ren_ec;
  fs::rename(tmp_p, out_p, ren_ec);
  if (ren_ec) {
    std::error_code ec;
    fs::remove(tmp_p, ec);
    return Result<Dflash2PackReport>::Err(ErrorCode::IO_ERROR,
                                          "atomic rename failed for .arcjet-dflash2: " +
                                              ren_ec.message());
  }

  if (opts.verify_after_pack) {
    ArcjetDflash2Reader vrd;
    auto vr = vrd.open(opts.output_path);
    if (!vr.ok()) return Result<Dflash2PackReport>::Err(vr.error(), vr.message());
    vr = vrd.verify_payloads(true);
    if (!vr.ok()) return Result<Dflash2PackReport>::Err(vr.error(), vr.message());
  }

  Dflash2PackReport rep;
  rep.container_path = opts.output_path;
  rep.arena_count = static_cast<uint32_t>(arenas.size());
  rep.tensor_count = static_cast<uint32_t>(plans.size());
  {
    std::error_code size_ec;
    const uint64_t out_bytes = fs::file_size(out_p, size_ec);
    if (size_ec) {
      return Result<Dflash2PackReport>::Err(
          ErrorCode::IO_ERROR, "failed to size .arcjet-dflash2 output: " + size_ec.message());
    }
    rep.container_bytes = out_bytes;
  }
  rep.peak_rss_bytes = current_peak_rss_bytes();
  log_out << "[arcjet-pack] Packed DFlash2 sidecar -> " << rep.container_path << " ("
          << rep.arena_count << " arena(s), " << rep.tensor_count << " tensor(s), "
          << rep.container_bytes << " bytes, CRC32C + SHA-256 verified)\n";
  return Result<Dflash2PackReport>::Ok(std::move(rep));
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

ArcjetDflash2Reader::~ArcjetDflash2Reader() { close_file(); }

void ArcjetDflash2Reader::close_file() noexcept {
  if (fp_) std::fclose(fp_);
  fp_ = nullptr;
  file_size_ = 0;
  arenas_.clear();
  tensors_.clear();
}

Result<void> ArcjetDflash2Reader::open(const std::string& path) {
  close_file();
  fp_ = std::fopen(path.c_str(), "rb");
  if (!fp_) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed to open .arcjet-dflash2: " + path);
  }
  if (::fseeko(fp_, 0, SEEK_END) != 0) {
    close_file();
    return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko(SEEK_END) failed");
  }
  const off_t fsz = ::ftello(fp_);
  if (fsz < static_cast<off_t>(sizeof(ArcjetDflash2Header))) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, ".arcjet-dflash2 shorter than header");
  }
  file_size_ = static_cast<uint64_t>(fsz);
  if (::fseeko(fp_, 0, SEEK_SET) != 0 || std::fread(&header_, 1, sizeof(header_), fp_) != sizeof(header_)) {
    close_file();
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed reading .arcjet-dflash2 header");
  }
  const char magic[8] = {'A', 'R', 'C', 'D', '2', '\0', '\0', '\1'};
  if (std::memcmp(header_.magic, magic, 8) != 0) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "bad .arcjet-dflash2 magic");
  }
  if (header_.header_size != sizeof(ArcjetDflash2Header) || header_.format_version != 1) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "unsupported .arcjet-dflash2 version/header");
  }
  const uint32_t hcrc = crc32c(&header_, offsetof(ArcjetDflash2Header, header_crc32c), 0);
  if (hcrc != header_.header_crc32c) {
    close_file();
    return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH, ".arcjet-dflash2 header CRC32C mismatch");
  }
  if (header_.config_offset != sizeof(ArcjetDflash2Header) ||
      header_.config_size != sizeof(ArcjetDflash2Config) ||
      header_.arena_table_offset < header_.config_offset + header_.config_size ||
      header_.tensor_table_offset < header_.arena_table_offset ||
      header_.arena_count == 0 || header_.arena_count > 4096 || header_.tensor_count > 100000) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid .arcjet-dflash2 directory offsets");
  }
  const uint64_t arena_bytes = static_cast<uint64_t>(header_.arena_count) * sizeof(ArcjetArenaDesc);
  const uint64_t tensor_bytes = static_cast<uint64_t>(header_.tensor_count) * sizeof(ArcjetTensorDesc);
  if (header_.arena_table_offset > file_size_ ||
      arena_bytes > file_size_ - header_.arena_table_offset ||
      header_.tensor_table_offset > file_size_ ||
      tensor_bytes > file_size_ - header_.tensor_table_offset) {
    close_file();
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, ".arcjet-dflash2 directory out of bounds");
  }
  if (std::fread(&config_, 1, sizeof(config_), fp_) != sizeof(config_)) {
    close_file();
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed reading .arcjet-dflash2 config");
  }
  arenas_.resize(header_.arena_count);
  tensors_.resize(header_.tensor_count);
  if (::fseeko(fp_, static_cast<off_t>(header_.arena_table_offset), SEEK_SET) != 0 ||
      std::fread(arenas_.data(), sizeof(ArcjetArenaDesc), arenas_.size(), fp_) != arenas_.size()) {
    close_file();
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed reading .arcjet-dflash2 arenas");
  }
  if (::fseeko(fp_, static_cast<off_t>(header_.tensor_table_offset), SEEK_SET) != 0 ||
      std::fread(tensors_.data(), sizeof(ArcjetTensorDesc), tensors_.size(), fp_) != tensors_.size()) {
    close_file();
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed reading .arcjet-dflash2 tensors");
  }
  uint32_t dircrc = crc32c(&config_, sizeof(config_), 0);
  dircrc = crc32c(arenas_.data(), arenas_.size() * sizeof(ArcjetArenaDesc), dircrc);
  dircrc = crc32c(tensors_.data(), tensors_.size() * sizeof(ArcjetTensorDesc), dircrc);
  if (dircrc != header_.directory_crc32c) {
    close_file();
    return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH, ".arcjet-dflash2 directory CRC32C mismatch");
  }
  for (size_t i = 0; i < arenas_.size(); ++i) {
    const auto& a = arenas_[i];
    if (a.arena_id != i || (a.file_offset % kArcjetArenaAlignment) != 0 ||
        a.byte_size > kArcjetMaxArenaBytes || a.file_offset > file_size_ ||
        a.byte_size > file_size_ - a.file_offset) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, ".arcjet-dflash2 arena descriptor invalid");
    }
  }
  for (const auto& t : tensors_) {
    if (std::memchr(t.name, '\0', sizeof(t.name)) == nullptr) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               ".arcjet-dflash2 tensor name is not NUL-terminated");
    }
    if (t.arena_id >= arenas_.size()) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, ".arcjet-dflash2 tensor arena out of range");
    }
    const auto& a = arenas_[t.arena_id];
    if (t.arena_offset > a.byte_size || t.byte_size > a.byte_size - t.arena_offset) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, ".arcjet-dflash2 tensor out of bounds");
    }
    if ((t.arena_offset % kArcjetTensorAlignment) != 0) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               ".arcjet-dflash2 tensor offset not 64B aligned");
    }
    if (is_xe_dtype(t.dtype) && (t.arena_offset % kArcjetXmxTensorAlignment) != 0) {
      close_file();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               ".arcjet-dflash2 XE tensor offset not 256B aligned");
    }
  }
  return Result<void>::Ok();
}

Result<void> ArcjetDflash2Reader::verify_payloads(bool verify_tensor_crcs) const {
  if (!fp_) return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "ArcjetDflash2Reader not opened");
  std::vector<uint8_t> buf(1ULL << 20);
  Sha256 sha;
  for (const auto& a : arenas_) {
    if (::fseeko(fp_, static_cast<off_t>(a.file_offset), SEEK_SET) != 0) {
      return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko failed verifying .arcjet-dflash2 arena");
    }
    uint32_t crc = 0;
    uint64_t rem = a.byte_size;
    while (rem > 0) {
      const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
      if (std::fread(buf.data(), 1, take, fp_) != take) {
        return Result<void>::Err(ErrorCode::IO_ERROR, "fread failed verifying .arcjet-dflash2 arena");
      }
      crc = crc32c(buf.data(), take, crc);
      sha.update(buf.data(), take);
      rem -= take;
    }
    if (crc != a.crc32c) {
      return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH,
                               "arena CRC32C mismatch at arena " + std::to_string(a.arena_id));
    }
  }
  const auto digest = sha.finish();
  if (std::memcmp(digest.data(), header_.payload_sha256, 32) != 0) {
    return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH, "payload_sha256 mismatch");
  }
  if (verify_tensor_crcs) {
    for (const auto& t : tensors_) {
      if (t.byte_size == 0) continue;
      const auto& a = arenas_[t.arena_id];
      if (::fseeko(fp_, static_cast<off_t>(a.file_offset + t.arena_offset), SEEK_SET) != 0) {
        return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko failed verifying tensor");
      }
      uint32_t crc = 0;
      uint64_t rem = t.byte_size;
      while (rem > 0) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
        if (std::fread(buf.data(), 1, take, fp_) != take) {
          return Result<void>::Err(ErrorCode::IO_ERROR, "fread failed verifying tensor");
        }
        crc = crc32c(buf.data(), take, crc);
        rem -= take;
      }
      if (crc != t.crc32c) {
        return Result<void>::Err(ErrorCode::CHECKSUM_MISMATCH,
                                 "tensor CRC32C mismatch: " + std::string(t.name));
      }
    }
  }
  return Result<void>::Ok();
}

const ArcjetTensorDesc* ArcjetDflash2Reader::find_tensor(const std::string& name) const noexcept {
  for (const auto& t : tensors_) {
    if (name == t.name) return &t;
  }
  return nullptr;
}

Result<void> ArcjetDflash2Reader::read_tensor(const std::string& name,
                                              void* dst,
                                              size_t dst_bytes) const {
  if (!fp_) return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "ArcjetDflash2Reader not opened");
  for (const auto& t : tensors_) {
    if (name != t.name) continue;
    if (dst_bytes != t.byte_size) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "buffer size mismatch for " + name);
    }
    const auto& a = arenas_[t.arena_id];
    if (::fseeko(fp_, static_cast<off_t>(a.file_offset + t.arena_offset), SEEK_SET) != 0) {
      return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko failed reading tensor " + name);
    }
    if (dst_bytes > 0 && std::fread(dst, 1, dst_bytes, fp_) != dst_bytes) {
      return Result<void>::Err(ErrorCode::IO_ERROR, "fread failed reading tensor " + name);
    }
    return Result<void>::Ok();
  }
  return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "tensor not found: " + name);
}

}  // namespace arcjet::pack
