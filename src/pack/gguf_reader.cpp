#include "arcjet/gguf_reader.h"
#include "arcjet/checksum.h"
#include "arcjet/format_io.h"

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <limits>
#include <regex>
#include <sstream>

namespace arcjet::pack {

namespace {

enum class GgufValType : uint32_t {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
};

struct BufReader {
  std::FILE* fp = nullptr;
  bool ok = true;

  template <typename T>
  T read_pod() {
    T v{};
    if (!ok || std::fread(&v, sizeof(T), 1, fp) != 1) {
      ok = false;
      return T{};
    }
    return v;
  }

  std::string read_str() {
    const uint64_t len = read_pod<uint64_t>();
    if (!ok || len > (64ULL * 1024 * 1024)) {
      ok = false;
      return {};
    }
    std::string s(static_cast<size_t>(len), '\0');
    if (len > 0 && std::fread(s.data(), 1, static_cast<size_t>(len), fp) != len) {
      ok = false;
      return {};
    }
    return s;
  }

  void skip_bytes(uint64_t n) {
    if (!ok || n == 0) return;
    if (n > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
        ::fseeko(fp, static_cast<off_t>(n), SEEK_CUR) != 0) {
      ok = false;
    }
  }

  void skip_val(uint32_t vt) {
    if (!ok) return;
    switch (static_cast<GgufValType>(vt)) {
      case GgufValType::UINT8:
      case GgufValType::INT8:
      case GgufValType::BOOL:
        skip_bytes(1);
        break;
      case GgufValType::UINT16:
      case GgufValType::INT16:
        skip_bytes(2);
        break;
      case GgufValType::UINT32:
      case GgufValType::INT32:
      case GgufValType::FLOAT32:
        skip_bytes(4);
        break;
      case GgufValType::UINT64:
      case GgufValType::INT64:
      case GgufValType::FLOAT64:
        skip_bytes(8);
        break;
      case GgufValType::STRING: {
        const uint64_t len = read_pod<uint64_t>();
        if (ok) skip_bytes(len);
        break;
      }
      case GgufValType::ARRAY: {
        const uint32_t et = read_pod<uint32_t>();
        const uint64_t cnt = read_pod<uint64_t>();
        if (!ok) break;
        switch (static_cast<GgufValType>(et)) {
          case GgufValType::UINT8:
          case GgufValType::INT8:
          case GgufValType::BOOL:
            skip_bytes(cnt);
            break;
          case GgufValType::UINT16:
          case GgufValType::INT16:
            if (cnt > UINT64_MAX / 2ULL) { ok = false; break; }
            skip_bytes(cnt * 2ULL);
            break;
          case GgufValType::UINT32:
          case GgufValType::INT32:
          case GgufValType::FLOAT32:
            if (cnt > UINT64_MAX / 4ULL) { ok = false; break; }
            skip_bytes(cnt * 4ULL);
            break;
          case GgufValType::UINT64:
          case GgufValType::INT64:
          case GgufValType::FLOAT64:
            if (cnt > UINT64_MAX / 8ULL) { ok = false; break; }
            skip_bytes(cnt * 8ULL);
            break;
          default:
            for (uint64_t i = 0; i < cnt && ok; ++i) {
              skip_val(et);
            }
            break;
        }
        break;
      }
      default:
        ok = false;
        break;
    }
  }

  uint64_t read_u64_scalar(uint32_t vt) {
    switch (static_cast<GgufValType>(vt)) {
      case GgufValType::UINT8:
        return read_pod<uint8_t>();
      case GgufValType::INT8:
        return static_cast<uint64_t>(read_pod<int8_t>());
      case GgufValType::UINT16:
        return read_pod<uint16_t>();
      case GgufValType::INT16:
        return static_cast<uint64_t>(read_pod<int16_t>());
      case GgufValType::UINT32:
        return read_pod<uint32_t>();
      case GgufValType::INT32:
        return static_cast<uint64_t>(read_pod<int32_t>());
      case GgufValType::UINT64:
        return read_pod<uint64_t>();
      case GgufValType::INT64:
        return static_cast<uint64_t>(read_pod<int64_t>());
      default:
        skip_val(vt);
        return 0;
    }
  }

  double read_f64_scalar(uint32_t vt) {
    switch (static_cast<GgufValType>(vt)) {
      case GgufValType::FLOAT32:
        return static_cast<double>(read_pod<float>());
      case GgufValType::FLOAT64:
        return read_pod<double>();
      default:
        return static_cast<double>(read_u64_scalar(vt));
    }
  }
};

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

const char* ggml_type_name(GgmlType t) noexcept {
  switch (t) {
    case GgmlType::F32:
      return "F32";
    case GgmlType::F16:
      return "F16";
    case GgmlType::Q4_0:
      return "Q4_0";
    case GgmlType::Q4_1:
      return "Q4_1";
    case GgmlType::Q5_0:
      return "Q5_0";
    case GgmlType::Q5_1:
      return "Q5_1";
    case GgmlType::Q8_0:
      return "Q8_0";
    case GgmlType::Q8_1:
      return "Q8_1";
    case GgmlType::Q2_K:
      return "Q2_K";
    case GgmlType::Q3_K:
      return "Q3_K";
    case GgmlType::Q4_K:
      return "Q4_K";
    case GgmlType::Q5_K:
      return "Q5_K";
    case GgmlType::Q6_K:
      return "Q6_K";
    case GgmlType::Q8_K:
      return "Q8_K";
    case GgmlType::IQ2_XXS:
      return "IQ2_XXS";
    case GgmlType::IQ2_XS:
      return "IQ2_XS";
    case GgmlType::IQ3_XXS:
      return "IQ3_XXS";
    case GgmlType::IQ1_S:
      return "IQ1_S";
    case GgmlType::IQ4_NL:
      return "IQ4_NL";
    case GgmlType::IQ3_S:
      return "IQ3_S";
    case GgmlType::IQ2_S:
      return "IQ2_S";
    case GgmlType::IQ4_XS:
      return "IQ4_XS";
    case GgmlType::I8:
      return "I8";
    case GgmlType::I16:
      return "I16";
    case GgmlType::I32:
      return "I32";
    case GgmlType::I64:
      return "I64";
    case GgmlType::F64:
      return "F64";
    case GgmlType::IQ1_M:
      return "IQ1_M";
    case GgmlType::BF16:
      return "BF16";
    default:
      return "UNKNOWN";
  }
}

uint32_t ggml_block_size(GgmlType t) noexcept {
  switch (t) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16:
    case GgmlType::I8:
    case GgmlType::I16:
    case GgmlType::I32:
    case GgmlType::I64:
    case GgmlType::F64:
      return 1;
    case GgmlType::Q4_0:
    case GgmlType::Q4_1:
    case GgmlType::Q5_0:
    case GgmlType::Q5_1:
    case GgmlType::Q8_0:
    case GgmlType::Q8_1:
    case GgmlType::IQ4_NL:
      return 32;
    case GgmlType::Q2_K:
    case GgmlType::Q3_K:
    case GgmlType::Q4_K:
    case GgmlType::Q5_K:
    case GgmlType::Q6_K:
    case GgmlType::Q8_K:
    case GgmlType::IQ2_XXS:
    case GgmlType::IQ2_XS:
    case GgmlType::IQ3_XXS:
    case GgmlType::IQ1_S:
    case GgmlType::IQ3_S:
    case GgmlType::IQ2_S:
    case GgmlType::IQ4_XS:
    case GgmlType::IQ1_M:
      return 256;
    default:
      return 1;
  }
}

uint32_t ggml_type_size(GgmlType t) noexcept {
  switch (t) {
    case GgmlType::F32:
    case GgmlType::I32:
      return 4;
    case GgmlType::F16:
    case GgmlType::BF16:
    case GgmlType::I16:
      return 2;
    case GgmlType::I8:
      return 1;
    case GgmlType::I64:
    case GgmlType::F64:
      return 8;
    case GgmlType::Q4_0:
      return 18;
    case GgmlType::Q4_1:
      return 20;
    case GgmlType::Q5_0:
      return 22;
    case GgmlType::Q5_1:
      return 24;
    case GgmlType::Q8_0:
      return 34;
    case GgmlType::Q8_1:
      return 36;
    case GgmlType::Q2_K:
      return 84;
    case GgmlType::Q3_K:
      return 110;
    case GgmlType::Q4_K:
      return 144;
    case GgmlType::Q5_K:
      return 176;
    case GgmlType::Q6_K:
      return 210;
    case GgmlType::Q8_K:
      return 292;
    case GgmlType::IQ2_XXS:
      return 66;
    case GgmlType::IQ2_XS:
      return 74;
    case GgmlType::IQ3_XXS:
      return 98;
    case GgmlType::IQ1_S:
      return 50;
    case GgmlType::IQ4_NL:
      return 18;
    case GgmlType::IQ3_S:
      return 110;
    case GgmlType::IQ2_S:
      return 82;
    case GgmlType::IQ4_XS:
      return 136;
    case GgmlType::IQ1_M:
      return 56;
    default:
      return 0;
  }
}

uint64_t ggml_tensor_byte_size(GgmlType t,
                               const std::array<uint64_t, 4>& gguf_dims,
                               uint8_t ndim) noexcept {
  const uint32_t bs = ggml_block_size(t);
  const uint32_t ts = ggml_type_size(t);
  if (bs == 0 || ts == 0 || ndim == 0) {
    return 0;
  }
  const uint64_t ne0 = gguf_dims[0];
  if ((ne0 % bs) != 0) {
    return 0;
  }
  const uint64_t row_blocks = ne0 / bs;
  if (row_blocks > UINT64_MAX / ts) {
    return 0;
  }
  uint64_t total = row_blocks * static_cast<uint64_t>(ts);
  for (uint8_t d = 1; d < ndim; ++d) {
    if (gguf_dims[d] > 0 && total > UINT64_MAX / gguf_dims[d]) {
      return 0;
    }
    total *= gguf_dims[d];
  }
  return total;
}

GgufReader::~GgufReader() {
  close_all();
}

void GgufReader::close_all() noexcept {
  for (std::FILE* fp : shard_fps_) {
    if (fp) std::fclose(fp);
  }
  shard_fps_.clear();
  shard_paths_.clear();
  shard_sizes_.clear();
  tensors_.clear();
  summary_ = GgufSummary{};
}

Result<void> GgufReader::open(const std::string& path) {
  close_all();
  namespace fs = std::filesystem;

  std::error_code ec;
  if (!fs::exists(path, ec)) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "GGUF path does not exist: " + path);
  }

  std::vector<std::string> candidates;
  if (fs::is_directory(path, ec)) {
    for (const auto& entry : fs::directory_iterator(path, ec)) {
      if (!entry.is_regular_file()) continue;
      const std::string fname = entry.path().filename().string();
      if (ends_with(fname, ".gguf") && fname.find("imatrix") == std::string::npos &&
          fname.find("mmproj") == std::string::npos) {
        candidates.push_back(entry.path().string());
      }
    }
    std::sort(candidates.begin(), candidates.end());
  } else {
    const fs::path p(path);
    const std::string fname = p.filename().string();
    static const std::regex split_re(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)");
    std::smatch m;
    if (std::regex_match(fname, m, split_re)) {
      const std::string prefix = m[1].str();
      const std::string total = m[3].str();
      const fs::path parent = p.has_parent_path() ? p.parent_path() : fs::path(".");
      for (const auto& entry : fs::directory_iterator(parent, ec)) {
        if (!entry.is_regular_file()) continue;
        const std::string ef = entry.path().filename().string();
        std::smatch em;
        if (std::regex_match(ef, em, split_re) && em[1].str() == prefix &&
            em[3].str() == total) {
          candidates.push_back(entry.path().string());
        }
      }
      std::sort(candidates.begin(), candidates.end());
    } else {
      candidates.push_back(path);
    }
  }

  if (candidates.empty()) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "no .gguf files found at: " + path);
  }

  for (size_t i = 0; i < candidates.size(); ++i) {
    auto res = parse_shard(static_cast<uint32_t>(i), candidates[i]);
    if (!res.ok()) {
      close_all();
      return res;
    }
  }

  return Result<void>::Ok();
}

Result<void> GgufReader::parse_shard(uint32_t shard_idx, const std::string& path) {
  std::FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed to open GGUF shard: " + path);
  }
  if (::fseeko(fp, 0, SEEK_END) != 0) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko(SEEK_END) failed on GGUF");
  }
  const uint64_t file_size = static_cast<uint64_t>(::ftello(fp));
  if (::fseeko(fp, 0, SEEK_SET) != 0) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::IO_ERROR, "fseeko(0) failed on GGUF");
  }

  char magic[4]{};
  if (std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "invalid GGUF magic in " + path);
  }

  BufReader br{fp, true};
  const uint32_t version = br.read_pod<uint32_t>();
  if (!br.ok || (version != 2 && version != 3)) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "unsupported GGUF version");
  }
  if (shard_idx == 0) {
    summary_.version = version;
  }

  const uint64_t n_tensors = br.read_pod<uint64_t>();
  const uint64_t n_kv = br.read_pod<uint64_t>();
  if (!br.ok) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "truncated GGUF header");
  }

  uint32_t shard_alignment = 32;
  for (uint64_t i = 0; i < n_kv && br.ok; ++i) {
    const std::string key = br.read_str();
    const uint32_t vt = br.read_pod<uint32_t>();
    if (!br.ok) break;

    if (key == "general.alignment") {
      shard_alignment = static_cast<uint32_t>(br.read_u64_scalar(vt));
      if (shard_idx == 0) summary_.alignment = shard_alignment;
      continue;
    }

    if (shard_idx != 0) {
      br.skip_val(vt);
      continue;
    }

    if (key == "general.architecture" && vt == static_cast<uint32_t>(GgufValType::STRING)) {
      summary_.architecture = br.read_str();
    } else if (key == "general.name" && vt == static_cast<uint32_t>(GgufValType::STRING)) {
      summary_.model_name = br.read_str();
    } else if (ends_with(key, ".block_count")) {
      summary_.block_count = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".embedding_length")) {
      summary_.embedding_length = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".context_length")) {
      summary_.context_length = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".attention.layer_norm_rms_epsilon")) {
      summary_.rms_norm_eps = static_cast<float>(br.read_f64_scalar(vt));
    } else if (ends_with(key, ".rope.freq_base")) {
      summary_.rope_theta = static_cast<float>(br.read_f64_scalar(vt));
    } else if (ends_with(key, ".full_attention_interval")) {
      summary_.full_attention_interval = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".attention.head_count")) {
      summary_.head_count = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".attention.head_count_kv")) {
      summary_.head_count_kv = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".attention.key_length")) {
      summary_.head_dim = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".rope.dimension_count")) {
      summary_.rotary_dim = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".hyper_connection.count")) {
      summary_.hc_count = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".hyper_connection.low_rank")) {
      summary_.hc_lowrank = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".ssm.group_count")) {
      summary_.ssm_group_count = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".ssm.state_size")) {
      summary_.ssm_state_size = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".ssm.time_step_rank")) {
      summary_.ssm_time_step_rank = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".expert_count")) {
      summary_.expert_count = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".expert_used_count")) {
      summary_.expert_used_count = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".expert_feed_forward_length")) {
      summary_.expert_ffn_length = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".expert_shared_feed_forward_length")) {
      summary_.shared_expert_ffn_length = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".nextn_predict_layers")) {
      summary_.nextn_predict_layers = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".attention.indexer.top_k")) {
      summary_.indexer_budget = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".embedding_length_per_layer_input")) {
      summary_.ple.row_dim = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".ple.ngram_size")) {
      summary_.ple.present = true;
      summary_.ple.ngram_size = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".ple.heads_per_ngram")) {
      summary_.ple.present = true;
      summary_.ple.heads_per_ngram = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".ple.eos_token_id")) {
      summary_.ple.eos_token_id = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".ple.image_token_id")) {
      summary_.ple.image_token_id = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (ends_with(key, ".ple.layers") && vt == static_cast<uint32_t>(GgufValType::ARRAY)) {
      const uint32_t et = br.read_pod<uint32_t>();
      const uint64_t cnt = br.read_pod<uint64_t>();
      for (uint64_t j = 0; j < cnt && br.ok; ++j) {
        const uint64_t v = br.read_u64_scalar(et);
        if (j == 0) summary_.ple.layer_id = static_cast<uint32_t>(v);
      }
      summary_.ple.present = true;
    } else if (ends_with(key, ".ple.layer_multipliers") &&
               vt == static_cast<uint32_t>(GgufValType::ARRAY)) {
      const uint32_t et = br.read_pod<uint32_t>();
      const uint64_t cnt = br.read_pod<uint64_t>();
      if (cnt > 256) {
        br.ok = false;
        break;
      }
      summary_.ple.layer_multipliers.clear();
      for (uint64_t j = 0; j < cnt && br.ok; ++j) {
        summary_.ple.layer_multipliers.push_back(br.read_u64_scalar(et));
      }
      summary_.ple.present = true;
    } else if (ends_with(key, ".ple.head_offsets") &&
               vt == static_cast<uint32_t>(GgufValType::ARRAY)) {
      const uint32_t et = br.read_pod<uint32_t>();
      const uint64_t cnt = br.read_pod<uint64_t>();
      if (cnt > 256) {
        br.ok = false;
        break;
      }
      summary_.ple.head_offsets.clear();
      for (uint64_t j = 0; j < cnt && br.ok; ++j) {
        summary_.ple.head_offsets.push_back(br.read_u64_scalar(et));
      }
      summary_.ple.present = true;
    } else if (ends_with(key, ".ple.head_vocab_sizes") &&
               vt == static_cast<uint32_t>(GgufValType::ARRAY)) {
      const uint32_t et = br.read_pod<uint32_t>();
      const uint64_t cnt = br.read_pod<uint64_t>();
      if (cnt > 256) {
        br.ok = false;
        break;
      }
      summary_.ple.head_vocab_sizes.clear();
      for (uint64_t j = 0; j < cnt && br.ok; ++j) {
        summary_.ple.head_vocab_sizes.push_back(br.read_u64_scalar(et));
      }
      summary_.ple.present = true;
    } else if (key == "tokenizer.ggml.eos_token_id") {
      summary_.eos_token_id = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (key == "tokenizer.ggml.padding_token_id") {
      summary_.pad_token_id = static_cast<uint32_t>(br.read_u64_scalar(vt));
    } else if (key == "tokenizer.chat_template" &&
               vt == static_cast<uint32_t>(GgufValType::STRING)) {
      summary_.chat_template = br.read_str();
    } else if (key == "tokenizer.ggml.tokens" &&
               vt == static_cast<uint32_t>(GgufValType::ARRAY)) {
      const uint32_t et = br.read_pod<uint32_t>();
      const uint64_t cnt = br.read_pod<uint64_t>();
      if (et == static_cast<uint32_t>(GgufValType::STRING) && cnt <= 1048576) {
        summary_.tokens.reserve(static_cast<size_t>(cnt));
        for (uint64_t j = 0; j < cnt && br.ok; ++j) {
          summary_.tokens.push_back(br.read_str());
        }
        summary_.has_tokenizer = true;
        summary_.vocab_size = static_cast<uint32_t>(cnt);
      } else {
        for (uint64_t j = 0; j < cnt && br.ok; ++j) br.skip_val(et);
      }
    } else if (key == "tokenizer.ggml.token_type" &&
               vt == static_cast<uint32_t>(GgufValType::ARRAY)) {
      const uint32_t et = br.read_pod<uint32_t>();
      const uint64_t cnt = br.read_pod<uint64_t>();
      if (cnt <= 1048576) {
        summary_.token_types.reserve(static_cast<size_t>(cnt));
        for (uint64_t j = 0; j < cnt && br.ok; ++j) {
          summary_.token_types.push_back(static_cast<int32_t>(br.read_u64_scalar(et)));
        }
      } else {
        for (uint64_t j = 0; j < cnt && br.ok; ++j) br.skip_val(et);
      }
    } else if (key == "tokenizer.ggml.merges" &&
               vt == static_cast<uint32_t>(GgufValType::ARRAY)) {
      const uint32_t et = br.read_pod<uint32_t>();
      const uint64_t cnt = br.read_pod<uint64_t>();
      if (et == static_cast<uint32_t>(GgufValType::STRING) && cnt <= 2097152) {
        summary_.merges.reserve(static_cast<size_t>(cnt));
        for (uint64_t j = 0; j < cnt && br.ok; ++j) {
          summary_.merges.push_back(br.read_str());
        }
      } else {
        for (uint64_t j = 0; j < cnt && br.ok; ++j) br.skip_val(et);
      }
    } else {
      br.skip_val(vt);
    }
  }

  if (!br.ok) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "corrupt GGUF KV metadata in " + path);
  }

  if (n_tensors > file_size / 24ULL) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "GGUF n_tensors exceeds file bounds in " + path);
  }
  struct RawTensorEntry {
    GgufTensorInfo info;
    uint64_t rel_offset = 0;
  };
  std::vector<RawTensorEntry> shard_entries;
  shard_entries.reserve(static_cast<size_t>(n_tensors));

  for (uint64_t i = 0; i < n_tensors && br.ok; ++i) {
    RawTensorEntry ent;
    ent.info.name = br.read_str();
    const uint32_t ndim = br.read_pod<uint32_t>();
    if (!br.ok || ndim == 0 || ndim > 4) {
      br.ok = false;
      break;
    }
    ent.info.ndim = static_cast<uint8_t>(ndim);
    ent.info.shard_idx = shard_idx;
    for (uint32_t d = 0; d < ndim; ++d) {
      ent.info.gguf_dims[d] = br.read_pod<uint64_t>();
    }
    for (uint32_t d = 0; d < ndim; ++d) {
      ent.info.row_major_shape[d] = ent.info.gguf_dims[ndim - 1 - d];
    }
    ent.info.type = static_cast<GgmlType>(br.read_pod<uint32_t>());
    ent.rel_offset = br.read_pod<uint64_t>();
    ent.info.byte_size =
        ggml_tensor_byte_size(ent.info.type, ent.info.gguf_dims, ent.info.ndim);
    shard_entries.push_back(std::move(ent));
  }

  if (!br.ok) {
    std::fclose(fp);
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "corrupt GGUF tensor table in " + path);
  }

  const uint64_t cur_pos = static_cast<uint64_t>(::ftello(fp));
  const uint64_t align = std::max<uint32_t>(1, shard_alignment);
  const uint64_t data_base = align_up(cur_pos, align);

  for (auto& ent : shard_entries) {
    if (data_base > file_size || ent.rel_offset > file_size - data_base) {
      std::fclose(fp);
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "GGUF tensor offset exceeds shard size: " + ent.info.name);
    }
    ent.info.data_offset_in_shard = data_base + ent.rel_offset;
    if (ent.info.byte_size > file_size - ent.info.data_offset_in_shard) {
      std::fclose(fp);
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                               "GGUF tensor exceeds shard size: " + ent.info.name);
    }
    tensors_.push_back(std::move(ent.info));
  }

  shard_paths_.push_back(path);
  shard_fps_.push_back(fp);
  shard_sizes_.push_back(file_size);
  return Result<void>::Ok();
}

const GgufTensorInfo* GgufReader::find_tensor(const std::string& name) const noexcept {
  for (const auto& t : tensors_) {
    if (t.name == name) {
      return &t;
    }
  }
  return nullptr;
}

Result<void> GgufReader::read_tensor_bytes(const GgufTensorInfo& info,
                                           uint64_t offset,
                                           void* dst,
                                           size_t bytes) const {
  if (info.shard_idx >= shard_fps_.size()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid shard_idx");
  }
  if (offset > info.byte_size || bytes > info.byte_size - offset) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "GGUF read_tensor_bytes out of bounds: " + info.name);
  }
  if (bytes == 0) {
    return Result<void>::Ok();
  }
  const int fd = ::fileno(shard_fps_[info.shard_idx]);
  const uint64_t abs_off = info.data_offset_in_shard + offset;
  auto* out = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < bytes) {
    const ssize_t n =
        ::pread(fd, out + done, bytes - done, static_cast<off_t>(abs_off + done));
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "pread failed on GGUF tensor: " + info.name);
    }
    done += static_cast<size_t>(n);
  }
  return Result<void>::Ok();
}

ArcjetModelConfig GgufReader::to_model_config() const noexcept {
  ArcjetModelConfig cfg{};
  // Note: Qwen4 GGUF stores block_count = 40 + nextn_predict_layers (41).
  if (summary_.block_count >= summary_.nextn_predict_layers &&
      summary_.block_count > 0) {
    cfg.num_hidden_layers = summary_.block_count - summary_.nextn_predict_layers;
  }
  if (summary_.embedding_length > 0) cfg.hidden_size = summary_.embedding_length;
  if (summary_.vocab_size > 0) cfg.vocab_size = summary_.vocab_size;
  if (summary_.rms_norm_eps > 0.0f) cfg.rms_norm_eps = summary_.rms_norm_eps;
  if (summary_.context_length > 0) cfg.max_position_embeddings = summary_.context_length;
  if (summary_.full_attention_interval > 0) {
    cfg.full_attention_interval = summary_.full_attention_interval;
  }
  cfg.hc_count = summary_.hc_count;
  cfg.hc_lowrank = summary_.hc_lowrank;
  cfg.ple_layer_id = summary_.ple.layer_id;
  cfg.deltanet_num_k_heads = summary_.ssm_group_count;
  cfg.deltanet_head_k_dim = summary_.ssm_state_size;
  cfg.deltanet_num_v_heads = summary_.ssm_time_step_rank;
  cfg.qsa_num_attention_heads = summary_.head_count;
  cfg.qsa_num_kv_heads = summary_.head_count_kv;
  cfg.qsa_head_dim = summary_.head_dim;
  cfg.qsa_rotary_dim = summary_.rotary_dim;
  cfg.qsa_rope_theta = summary_.rope_theta;
  cfg.indexer_budget = summary_.indexer_budget;
  cfg.num_experts = summary_.expert_count;
  cfg.num_experts_per_tok = summary_.expert_used_count;
  cfg.moe_intermediate_size = summary_.expert_ffn_length;
  cfg.shared_expert_intermediate_size = summary_.shared_expert_ffn_length;
  cfg.mtp_num_hidden_layers = summary_.nextn_predict_layers;
  return cfg;
}

std::array<uint8_t, 32> GgufReader::source_fingerprint() const {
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

std::vector<uint8_t> GgufReader::build_metadata_kv_json() const {
  std::ostringstream oss;
  oss << "{";
  oss << "\"source_format\":\"gguf\",";
  oss << "\"architecture\":\"" << json_escape(summary_.architecture) << "\",";
  oss << "\"model_name\":\"" << json_escape(summary_.model_name) << "\",";
  oss << "\"ple_layer_id\":" << summary_.ple.layer_id << ",";
  oss << "\"ple_eos_token_id\":" << summary_.ple.eos_token_id << ",";
  oss << "\"ple_image_token_id\":" << summary_.ple.image_token_id << ",";
  oss << "\"eos_token_id\":" << summary_.eos_token_id << ",";
  oss << "\"pad_token_id\":" << summary_.pad_token_id << ",";
  oss << "\"ple_layer_multipliers\":[";
  for (size_t i = 0; i < summary_.ple.layer_multipliers.size(); ++i) {
    if (i) oss << ",";
    oss << summary_.ple.layer_multipliers[i];
  }
  oss << "],\"ple_head_offsets\":[";
  for (size_t i = 0; i < summary_.ple.head_offsets.size(); ++i) {
    if (i) oss << ",";
    oss << summary_.ple.head_offsets[i];
  }
  oss << "],\"ple_head_vocab_sizes\":[";
  for (size_t i = 0; i < summary_.ple.head_vocab_sizes.size(); ++i) {
    if (i) oss << ",";
    oss << summary_.ple.head_vocab_sizes[i];
  }
  oss << "]";
  if (!summary_.chat_template.empty()) {
    oss << ",\"chat_template\":\"" << json_escape(summary_.chat_template) << "\"";
  }
  if (!summary_.tokens.empty()) {
    oss << ",\"tokenizer_tokens\":[";
    for (size_t i = 0; i < summary_.tokens.size(); ++i) {
      if (i) oss << ",";
      oss << "\"" << json_escape(summary_.tokens[i]) << "\"";
    }
    oss << "]";
  }
  if (!summary_.token_types.empty()) {
    oss << ",\"tokenizer_token_types\":[";
    for (size_t i = 0; i < summary_.token_types.size(); ++i) {
      if (i) oss << ",";
      oss << summary_.token_types[i];
    }
    oss << "]";
  }
  if (!summary_.merges.empty()) {
    oss << ",\"tokenizer_merges\":[";
    for (size_t i = 0; i < summary_.merges.size(); ++i) {
      if (i) oss << ",";
      oss << "\"" << json_escape(summary_.merges[i]) << "\"";
    }
    oss << "]";
  }
  oss << "}";
  const std::string str = oss.str();
  return std::vector<uint8_t>(str.begin(), str.end());
}

}  // namespace arcjet::pack
