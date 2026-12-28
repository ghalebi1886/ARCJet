#include "arcjet/talus_mtp.h"

#include "arcjet/gguf_reader.h"
#include "arcjet/repack_xe.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <vector>

namespace arcjet::pack {

namespace {

bool parse_u64_strict(const std::string& s, uint64_t& out) {
  if (s.empty()) return false;
  char* endp = nullptr;
  errno = 0;
  const unsigned long long v = std::strtoull(s.c_str(), &endp, 10);
  if (errno != 0 || endp == s.c_str() || *endp != '\0') return false;
  out = static_cast<uint64_t>(v);
  return true;
}

bool expected_talus_kind_size(const std::string& kind,
                              uint64_t rows,
                              uint64_t cols,
                              uint64_t& size_out) {
  uint64_t elems = 0;
  if (rows != 0 && cols > UINT64_MAX / rows) return false;
  elems = rows * cols;
  if (kind == "f32") {
    if (elems > UINT64_MAX / 4ULL) return false;
    size_out = elems * 4ULL;
    return true;
  }
  if (kind == "bf16" || kind == "f16") {
    if (elems > UINT64_MAX / 2ULL) return false;
    size_out = elems * 2ULL;
    return true;
  }
  if (kind == "q8_0") {
    if ((cols % 32) != 0) return false;
    const uint64_t nblocks = cols / 32;
    if (nblocks > UINT64_MAX / 34ULL) return false;
    const uint64_t per_row = nblocks * 34ULL;
    if (rows != 0 && per_row > UINT64_MAX / rows) return false;
    size_out = rows * per_row;
    return true;
  }
  return false;
}

}  // namespace

const std::vector<TalusDenseTensorLayout>& talus_qwen4_draft_head_layout() {
  static const std::vector<TalusDenseTensorLayout> kLayout = {
    {"fc_embedding.weight", "q8_0", 2048, 2048, 0ULL, 4456448ULL},
    {"fc_hidden.weight", "q8_0", 2048, 2048, 4456448ULL, 4456448ULL},
    {"hyper_connection_mixer.hc_norm.weight", "f32", 1, 8192, 8912896ULL, 32768ULL},
    {"hyper_connection_mixer.input_mix_weight_down.weight", "bf16", 256, 8192, 8945664ULL, 4194304ULL},
    {"hyper_connection_mixer.input_mix_weight_up.weight", "bf16", 8192, 256, 13139968ULL, 4194304ULL},
    {"attn_hyper_connection.block_inject_weight.weight", "bf16", 4, 8192, 17334272ULL, 65536ULL},
    {"attn_hyper_connection.hc_norm.weight", "f32", 1, 8192, 17399808ULL, 32768ULL},
    {"attn_hyper_connection.input_mix_weight_down.weight", "bf16", 256, 8192, 17432576ULL, 4194304ULL},
    {"attn_hyper_connection.input_mix_weight_up.weight", "bf16", 8192, 256, 21626880ULL, 4194304ULL},
    {"mlp_hyper_connection.block_inject_weight.weight", "bf16", 4, 8192, 25821184ULL, 65536ULL},
    {"mlp_hyper_connection.hc_norm.weight", "f32", 1, 8192, 25886720ULL, 32768ULL},
    {"mlp_hyper_connection.input_mix_weight_down.weight", "bf16", 256, 8192, 25919488ULL, 4194304ULL},
    {"mlp_hyper_connection.input_mix_weight_up.weight", "bf16", 8192, 256, 30113792ULL, 4194304ULL},
    {"mlp.gate.weight", "bf16", 256, 2048, 34308096ULL, 1048576ULL},
    {"mlp.shared_expert.down_proj.weight", "q8_0", 2048, 512, 35356672ULL, 1114112ULL},
    {"mlp.shared_expert.gate_proj.weight", "q8_0", 512, 2048, 36470784ULL, 1114112ULL},
    {"mlp.shared_expert.up_proj.weight", "q8_0", 512, 2048, 37584896ULL, 1114112ULL},
    {"mlp.shared_expert_gate.weight", "bf16", 1, 2048, 38699008ULL, 4096ULL},
    {"self_attn.indexer.index_qk_proj.weight", "q8_0", 640, 2048, 38703104ULL, 1392640ULL},
    {"self_attn.indexer.k_layernorm.weight", "f32", 1, 128, 40095744ULL, 512ULL},
    {"self_attn.indexer.q_layernorm.weight", "f32", 1, 128, 40096256ULL, 512ULL},
    {"self_attn.k_norm.weight", "f32", 1, 256, 40096768ULL, 1024ULL},
    {"self_attn.k_proj.weight", "q8_0", 512, 2048, 40097792ULL, 1114112ULL},
    {"self_attn.o_proj.weight", "q8_0", 2048, 4096, 41211904ULL, 8912896ULL},
    {"self_attn.q_norm.weight", "f32", 1, 256, 50124800ULL, 1024ULL},
    {"self_attn.q_proj.weight", "q8_0", 8192, 2048, 50125824ULL, 17825792ULL},
    {"self_attn.v_proj.weight", "q8_0", 512, 2048, 67951616ULL, 1114112ULL},
    {"pre_fc_norm_embedding.weight", "f32", 1, 2048, 69065728ULL, 8192ULL},
    {"pre_fc_norm_hidden.weight", "f32", 1, 8192, 69073920ULL, 32768ULL},
  };
  return kLayout;
}

uint64_t talus_qwen4_draft_head_bytes() noexcept {
  uint64_t end = 0;
  for (const auto& e : talus_qwen4_draft_head_layout()) {
    end = std::max(end, e.offset + e.size);
  }
  return end;
}

Result<std::vector<TalusDenseTensorLayout>> parse_talus_dense_manifest(const std::string& text,
                                                                       uint64_t bin_size) {
  std::vector<TalusDenseTensorLayout> out;
  std::istringstream iss(text);
  std::string line;
  size_t lineno = 0;
  while (std::getline(iss, line)) {
    ++lineno;
    size_t first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) continue;
    if (line[first] == '#') continue;
    std::istringstream ls(line);
    TalusDenseTensorLayout e;
    std::string rows_s, cols_s, off_s, size_s, extra;
    if (!(ls >> e.name >> e.kind >> rows_s >> cols_s >> off_s >> size_s) || (ls >> extra)) {
      return Result<std::vector<TalusDenseTensorLayout>>::Err(
          ErrorCode::CORRUPT_FORMAT,
          "malformed Talus dense manifest line " + std::to_string(lineno));
    }
    if (!parse_u64_strict(rows_s, e.rows) || !parse_u64_strict(cols_s, e.cols) ||
        !parse_u64_strict(off_s, e.offset) || !parse_u64_strict(size_s, e.size)) {
      return Result<std::vector<TalusDenseTensorLayout>>::Err(
          ErrorCode::CORRUPT_FORMAT,
          "non-integer Talus dense manifest field on line " + std::to_string(lineno));
    }
    uint64_t expected = 0;
    if (!expected_talus_kind_size(e.kind, e.rows, e.cols, expected)) {
      return Result<std::vector<TalusDenseTensorLayout>>::Err(
          ErrorCode::CORRUPT_FORMAT,
          "unsupported Talus dense kind/shape on line " + std::to_string(lineno));
    }
    if (e.size != expected) {
      return Result<std::vector<TalusDenseTensorLayout>>::Err(
          ErrorCode::CORRUPT_FORMAT,
          "Talus dense byte size mismatch on line " + std::to_string(lineno));
    }
    if (e.offset > bin_size || e.size > bin_size - e.offset) {
      return Result<std::vector<TalusDenseTensorLayout>>::Err(
          ErrorCode::CORRUPT_FORMAT,
          "Talus dense tensor exceeds dense.bin size on line " + std::to_string(lineno));
    }
    for (const auto& existing : out) {
      if (existing.name == e.name) {
        return Result<std::vector<TalusDenseTensorLayout>>::Err(
            ErrorCode::CORRUPT_FORMAT, "duplicate Talus dense tensor: " + e.name);
      }
      const uint64_t a_end = existing.offset + existing.size;
      const uint64_t b_end = e.offset + e.size;
      if (e.offset < a_end && existing.offset < b_end) {
        return Result<std::vector<TalusDenseTensorLayout>>::Err(
            ErrorCode::CORRUPT_FORMAT, "overlapping Talus dense tensors: " + e.name);
      }
    }
    out.push_back(std::move(e));
  }
  if (out.empty()) {
    return Result<std::vector<TalusDenseTensorLayout>>::Err(ErrorCode::CORRUPT_FORMAT,
                                                            "empty Talus dense manifest");
  }
  return Result<std::vector<TalusDenseTensorLayout>>::Ok(std::move(out));
}

Result<std::vector<float>> read_talus_dense_f32(const std::string& bin_path,
                                                const TalusDenseTensorLayout& entry) {
  std::FILE* f = std::fopen(bin_path.c_str(), "rb");
  if (!f) {
    return Result<std::vector<float>>::Err(ErrorCode::IO_ERROR,
                                           "failed to open Talus dense.bin: " + bin_path);
  }
  struct CloseGuard {
    std::FILE* f;
    ~CloseGuard() { if (f) std::fclose(f); }
  } guard{f};
  if (::fseeko(f, static_cast<off_t>(entry.offset), SEEK_SET) != 0) {
    return Result<std::vector<float>>::Err(ErrorCode::IO_ERROR, "fseeko failed on Talus dense.bin");
  }
  std::vector<uint8_t> raw(static_cast<size_t>(entry.size));
  if (entry.size > 0 && std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
    return Result<std::vector<float>>::Err(ErrorCode::IO_ERROR, "fread failed on Talus dense.bin");
  }
  GgmlType type = GgmlType::F32;
  if (entry.kind == "f32") type = GgmlType::F32;
  else if (entry.kind == "bf16") type = GgmlType::BF16;
  else if (entry.kind == "f16") type = GgmlType::F16;
  else if (entry.kind == "q8_0") type = GgmlType::Q8_0;
  else {
    return Result<std::vector<float>>::Err(ErrorCode::UNSUPPORTED,
                                           "unsupported Talus dense kind: " + entry.kind);
  }
  std::vector<float> out(static_cast<size_t>(entry.rows * entry.cols));
  if (!out.empty()) {
    dequant_ggml_row_f32(type, raw.data(), entry.rows * entry.cols, out.data());
  }
  return Result<std::vector<float>>::Ok(std::move(out));
}

}  // namespace arcjet::pack
