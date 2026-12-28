#include "arcjet/checksum.h"
#include "arcjet/dense_groups.h"
#include "arcjet/format_io.h"
#include "arcjet/packer.h"
#include "arcjet/repack_xe.h"
#include "arcjet/safetensors_reader.h"
#include "test_harness.h"
#include "../../src/models/qwen4_35b_a3b/imatrix_capture.h"

#include <sys/wait.h>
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
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using arcjet::ArcjetDType;
using arcjet::pack::ArcjetReader;
using arcjet::pack::QuantizeOptions;
using arcjet::pack::W8ContainerMode;

namespace {

namespace fs = std::filesystem;

struct TempDir {
  fs::path root =
      fs::temp_directory_path() /
      ("arcjet_v21_dense_probe_" + std::to_string(static_cast<long>(::getpid())));
  TempDir() {
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
};

const fs::path& temp_root() {
  static const TempDir td;
  return td.root;
}

struct CmdResult {
  int code = -1;
  std::string out;
};

CmdResult run_pack_cli(const std::string& args) {
  const std::string cmd = std::string("\"") + ARCJET_PACK_BIN + "\" " + args + " 2>&1";
  std::FILE* p = ::popen(cmd.c_str(), "r");
  if (!p) return {-1, "popen failed"};
  std::string out;
  char buf[512];
  while (const size_t n = std::fread(buf, 1, sizeof(buf), p)) out.append(buf, n);
  const int st = ::pclose(p);
  return {WIFEXITED(st) ? WEXITSTATUS(st) : -1, std::move(out)};
}

std::vector<uint8_t> read_file_bytes(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)),
                              std::istreambuf_iterator<char>());
}

struct StTensor {
  std::string name;
  std::vector<uint64_t> shape;
  std::vector<uint8_t> data;
};

void write_bf16_safetensors(const fs::path& path, const std::vector<StTensor>& tensors) {
  std::ostringstream hdr;
  hdr << "{";
  uint64_t off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    hdr << (i ? "," : "") << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (size_t d = 0; d < t.shape.size(); ++d) hdr << (d ? "," : "") << t.shape[d];
    hdr << "],\"data_offsets\":[" << off << "," << off + t.data.size() << "]}";
    off += t.data.size();
  }
  hdr << "}";
  std::string h = hdr.str();
  while (h.size() % 8 != 0) h.push_back(' ');
  std::ofstream os(path, std::ios::binary);
  const uint64_t n = h.size();
  os.write(reinterpret_cast<const char*>(&n), 8);
  os.write(h.data(), static_cast<std::streamsize>(h.size()));
  for (const auto& t : tensors) {
    os.write(reinterpret_cast<const char*>(t.data.data()),
             static_cast<std::streamsize>(t.data.size()));
  }
}

void write_mini_qwen4_checkpoint(const fs::path& dir, uint32_t expert_seed) {
  fs::create_directories(dir);
  std::ofstream(dir / "config.json") << R"({"text_config": {
    "vocab_size": 64, "hidden_size": 256, "num_hidden_layers": 4, "hc_count": 4, "hc_dim": 32,
    "linear_num_key_heads": 2, "linear_key_head_dim": 128, "linear_num_value_heads": 4,
    "linear_value_head_dim": 128, "num_attention_heads": 8, "num_key_value_heads": 1,
    "head_dim": 64, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 256, "mtp_num_hidden_layers": 1}})";
  std::vector<StTensor> ts;
  std::mt19937 dense_rng(42u), exp_rng(expert_seed);
  auto add = [&](const std::string& name, std::vector<uint64_t> shape, float sigma,
                 std::mt19937& g) {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    std::vector<uint8_t> data(static_cast<size_t>(n * 2));
    for (uint64_t i = 0; i < n; ++i) {
      float s = -3.0f;
      for (int k = 0; k < 6; ++k) s += static_cast<float>(g() >> 8) / 16777216.0f;
      s *= sigma;
      uint32_t u = 0;
      std::memcpy(&u, &s, 4);
      const uint16_t b = static_cast<uint16_t>(u >> 16);
      std::memcpy(data.data() + i * 2, &b, 2);
    }
    ts.push_back({name, std::move(shape), std::move(data)});
  };
  auto rnd = [&](const std::string& name, std::vector<uint64_t> shape, float sigma = 0.02f) {
    add(name, std::move(shape), sigma, dense_rng);
  };
  auto layer = [&](const std::string& p, bool qsa) {
    for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
      rnd(p + hc + "hc_norm.weight", {1024}, 0.1f);
      rnd(p + hc + "input_mix_weight_down.weight", {32, 1024});
      rnd(p + hc + "block_inject_weight.weight", {4, 1024});
      rnd(p + hc + "input_mix_weight_up.weight", {1024, 32});
    }
    if (qsa) {
      rnd(p + "self_attn.q_proj.weight", {1024, 256});
      rnd(p + "self_attn.k_proj.weight", {64, 256});
      rnd(p + "self_attn.v_proj.weight", {64, 256});
      rnd(p + "self_attn.o_proj.weight", {256, 512});
      rnd(p + "self_attn.q_norm.weight", {64}, 0.1f);
      rnd(p + "self_attn.k_norm.weight", {64}, 0.1f);
      rnd(p + "self_attn.indexer.index_qk_proj.weight", {80, 256});
      rnd(p + "self_attn.indexer.q_layernorm.weight", {16}, 0.1f);
      rnd(p + "self_attn.indexer.k_layernorm.weight", {16}, 0.1f);
    } else {
      rnd(p + "linear_attn.in_proj_qkv.weight", {1024, 256});
      rnd(p + "linear_attn.in_proj_z.weight", {512, 256});
      rnd(p + "linear_attn.in_proj_b.weight", {4, 256});
      rnd(p + "linear_attn.in_proj_a.weight", {4, 256});
      rnd(p + "linear_attn.conv1d.weight", {1024, 1, 4});
      rnd(p + "linear_attn.norm.weight", {128}, 0.5f);
      rnd(p + "linear_attn.A_log", {4}, 0.1f);
      rnd(p + "linear_attn.dt_bias", {4}, 0.1f);
      rnd(p + "linear_attn.out_proj.weight", {256, 512});
    }
    rnd(p + "mlp.gate.weight", {4, 256});
    rnd(p + "mlp.shared_expert_gate.weight", {1, 256});
    rnd(p + "mlp.shared_expert.gate_proj.weight", {256, 256});
    rnd(p + "mlp.shared_expert.up_proj.weight", {256, 256});
    rnd(p + "mlp.shared_expert.down_proj.weight", {256, 256});
    add(p + "mlp.experts.gate_up_proj", {4, 128, 256}, 0.02f, exp_rng);
    add(p + "mlp.experts.down_proj", {4, 256, 64}, 0.02f, exp_rng);
  };
  rnd("model.language_model.embed_tokens.weight", {64, 256});
  rnd("lm_head.weight", {64, 256});
  rnd("model.language_model.norm.hc_norm.weight", {1024}, 0.1f);
  rnd("model.language_model.norm.input_mix_weight_down.weight", {32, 1024});
  rnd("model.language_model.norm.input_mix_weight_up.weight", {1024, 32});
  for (int l = 0; l < 4; ++l) {
    layer("model.language_model.layers." + std::to_string(l) + ".", l == 3);
  }
  layer("mtp.layers.0.", true);
  rnd("mtp.layers.0.enorm.weight", {256}, 0.1f);
  rnd("mtp.layers.0.hnorm.weight", {256}, 0.1f);
  rnd("mtp.layers.0.eh_proj.weight", {256, 512});
  write_bf16_safetensors(dir / "model.safetensors", ts);
}

void write_ajim_bin(const fs::path& p,
                    const std::vector<std::pair<std::string, std::vector<float>>>& entries) {
  std::ofstream os(p, std::ios::binary);
  const char magic[8] = {'A', 'J', 'I', 'M', '\x01', '\0', '\0', '\0'};
  os.write(magic, 8);
  const uint32_t cnt = static_cast<uint32_t>(entries.size());
  os.write(reinterpret_cast<const char*>(&cnt), 4);
  for (const auto& [k, v] : entries) {
    const uint32_t nlen = static_cast<uint32_t>(k.size());
    const uint32_t nval = static_cast<uint32_t>(v.size());
    os.write(reinterpret_cast<const char*>(&nlen), 4);
    os.write(k.data(), static_cast<std::streamsize>(k.size()));
    os.write(reinterpret_cast<const char*>(&nval), 4);
    os.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
  }
}

void write_uncompressed_npz(const fs::path& p,
                            const std::vector<std::pair<std::string, std::vector<float>>>& entries) {
  auto u16 = [](std::vector<uint8_t>& b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  };
  auto u32 = [](std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
  };
  std::vector<uint8_t> zip;
  std::vector<uint8_t> cd;
  for (const auto& [k, v] : entries) {
    const std::string fname = k + ".npy";
    std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                       std::to_string(v.size()) + ",), }";
    while ((10 + dict.size() + 1) % 16 != 0) dict.push_back(' ');
    dict.push_back('\n');
    std::vector<uint8_t> npy;
    const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
    npy.insert(npy.end(), magic, magic + 6);
    npy.push_back(1);
    npy.push_back(0);
    u16(npy, static_cast<uint16_t>(dict.size()));
    npy.insert(npy.end(), dict.begin(), dict.end());
    const size_t base = npy.size();
    npy.resize(base + v.size() * 4);
    std::memcpy(npy.data() + base, v.data(), v.size() * 4);

    const uint32_t lfh_off = static_cast<uint32_t>(zip.size());
    const uint32_t sz = static_cast<uint32_t>(npy.size());
    // Local file header
    zip.insert(zip.end(), {'P', 'K', 3, 4});
    u16(zip, 20);
    u16(zip, 0);
    u16(zip, 0);  // method = STORED
    u16(zip, 0);
    u16(zip, 0);
    u32(zip, 0);  // crc unused by reader
    u32(zip, sz);
    u32(zip, sz);
    u16(zip, static_cast<uint16_t>(fname.size()));
    u16(zip, 0);
    zip.insert(zip.end(), fname.begin(), fname.end());
    zip.insert(zip.end(), npy.begin(), npy.end());

    // Central directory entry
    cd.insert(cd.end(), {'P', 'K', 1, 2});
    u16(cd, 20);
    u16(cd, 20);
    u16(cd, 0);
    u16(cd, 0);
    u16(cd, 0);
    u16(cd, 0);
    u32(cd, 0);
    u32(cd, sz);
    u32(cd, sz);
    u16(cd, static_cast<uint16_t>(fname.size()));
    u16(cd, 0);
    u16(cd, 0);
    u16(cd, 0);
    u16(cd, 0);
    u32(cd, 0);
    u32(cd, lfh_off);
    cd.insert(cd.end(), fname.begin(), fname.end());
  }
  const uint32_t cd_off = static_cast<uint32_t>(zip.size());
  const uint32_t cd_sz = static_cast<uint32_t>(cd.size());
  zip.insert(zip.end(), cd.begin(), cd.end());
  // EOCD
  zip.insert(zip.end(), {'P', 'K', 5, 6});
  u16(zip, 0);
  u16(zip, 0);
  u16(zip, static_cast<uint16_t>(entries.size()));
  u16(zip, static_cast<uint16_t>(entries.size()));
  u32(zip, cd_sz);
  u32(zip, cd_off);
  u16(zip, 0);
  std::ofstream os(p, std::ios::binary);
  os.write(reinterpret_cast<const char*>(zip.data()), static_cast<std::streamsize>(zip.size()));
}

inline float silu_f(float x) noexcept { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_f(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace

ARCJET_TEST(scale_word_encode_decode_guards_and_bit_identity) {
  for (int b : {4, 5, 6}) {
    const int32_t top = (1 << b) - 1;
    // Overflow guard: 65504.0 and 1e6 must clamp finite and never corrupt z!
    uint16_t w = 0, s_fp16 = 0;
    ASSERT_TRUE(arcjet::pack::scale_word_encode(65504.0f, top, b, true, w, s_fp16).ok());
    uint16_t dec_s = 0;
    int32_t dec_z = -1;
    ASSERT_TRUE(arcjet::pack::scale_word_decode(w, b, dec_s, dec_z).ok());
    ASSERT_EQ(dec_s, s_fp16);
    ASSERT_EQ(dec_z, top);
    ASSERT_TRUE((dec_s & 0x7C00u) != 0x7C00u);  // Never +Inf or NaN!
    ASSERT_TRUE(std::isfinite(arcjet::pack::fp16_to_f32(dec_s)));

    ASSERT_TRUE(arcjet::pack::scale_word_encode(1.0e6f, top - 1, b, true, w, s_fp16).ok());
    ASSERT_TRUE(arcjet::pack::scale_word_decode(w, b, dec_s, dec_z).ok());
    ASSERT_EQ(dec_z, top - 1);
    ASSERT_TRUE((dec_s & 0x7C00u) != 0x7C00u);

    // Subnormal guard: positive scale 3e-5 clamps to 0x0400 (6.103515625e-5f).
    ASSERT_TRUE(arcjet::pack::scale_word_encode(3.0e-5f, 5, b, true, w, s_fp16).ok());
    ASSERT_TRUE(arcjet::pack::scale_word_decode(w, b, dec_s, dec_z).ok());
    ASSERT_EQ(dec_z, 5);
    ASSERT_EQ(dec_s, uint16_t{0x0400u});

    // Exact zero stays 0x0000 (not promoted to min normal).
    ASSERT_TRUE(arcjet::pack::scale_word_encode(0.0f, 0, b, true, w, s_fp16).ok());
    ASSERT_EQ(w, uint16_t{0});
    ASSERT_EQ(s_fp16, uint16_t{0});

    // Reject negative / NaN / Inf scales and out-of-range zero points.
    ASSERT_TRUE(!arcjet::pack::scale_word_encode(-1e-3f, 0, b, true, w, s_fp16).ok());
    ASSERT_TRUE(!arcjet::pack::scale_word_encode(std::numeric_limits<float>::quiet_NaN(), 0, b,
                                                 true, w, s_fp16)
                     .ok());
    ASSERT_TRUE(!arcjet::pack::scale_word_encode(std::numeric_limits<float>::infinity(), 0, b, true,
                                                 w, s_fp16)
                     .ok());
    ASSERT_TRUE(!arcjet::pack::scale_word_encode(0.01f, -1, b, true, w, s_fp16).ok());
    ASSERT_TRUE(!arcjet::pack::scale_word_encode(0.01f, top + 1, b, true, w, s_fp16).ok());
  }
}

ARCJET_TEST(w8_container_zp_and_sym_roundtrip_bit_identity_and_edge_cases) {
  constexpr uint64_t N = 24;
  constexpr uint64_t K = 256;
  std::mt19937 rng(12345u);
  std::uniform_real_distribution<double> uni(0.0, 1.0);

  // Heavy-tail Laplace weights + edge-case rows:
  // row 0 = all zeros, row 1 = tiny subnormal-triggering (1e-5), row 2 = huge (5e4)
  std::vector<float> W(static_cast<size_t>(N * K), 0.0f);
  for (uint64_t r = 3; r < N; ++r) {
    for (uint64_t c = 0; c < K; ++c) {
      const double u = std::clamp(uni(rng) - 0.5, -0.499999, 0.499999);
      const double lap = -std::copysign(1.0, u) * std::log(1.0 - 2.0 * std::fabs(u)) / std::sqrt(2.0);
      W[static_cast<size_t>(r * K + c)] = static_cast<float>(0.02 * lap);
    }
  }
  for (uint64_t c = 0; c < K; ++c) {
    W[static_cast<size_t>(1 * K + c)] = (c % 2 == 0 ? 2.5e-5f : -1.5e-5f);
    W[static_cast<size_t>(2 * K + c)] = (c % 2 == 0 ? 50000.0f : -40000.0f);
  }

  for (uint16_t gs : {uint16_t{32}, uint16_t{64}}) {
    for (int b : {4, 5, 6}) {
      QuantizeOptions qo{};
      qo.threads = 1;
      qo.zp_no_subnormal = true;
      std::vector<uint8_t> packed_zp, packed_zp_t4, packed_sym;
      std::vector<uint16_t> words;
      ASSERT_TRUE(arcjet::pack::quantize_f32_to_w8_container_zp(b, gs, N, K, W.data(), packed_zp,
                                                                qo, &words)
                      .ok());
      qo.threads = 4;
      ASSERT_TRUE(arcjet::pack::quantize_f32_to_w8_container_zp(b, gs, N, K, W.data(), packed_zp_t4,
                                                                qo, nullptr)
                      .ok());
      ASSERT_TRUE(packed_zp == packed_zp_t4);  // Thread-count independent!

      ASSERT_TRUE(
          arcjet::pack::quantize_f32_to_w8_container_sym(b, gs, N, K, W.data(), packed_sym, qo)
              .ok());

      std::vector<float> deq_zp, deq_sym;
      ASSERT_TRUE(
          arcjet::pack::dequant_xe_to_f32(ArcjetDType::W8_XE, 32, N, K, packed_zp.data(), deq_zp)
              .ok());
      ASSERT_TRUE(
          arcjet::pack::dequant_xe_to_f32(ArcjetDType::W8_XE, 32, N, K, packed_sym.data(), deq_sym)
              .ok());

      // Verify all-zero row decodes to exact 0.0f, and NO NaN/Inf/subnormal scales exist!
      for (uint64_t c = 0; c < K; ++c) {
        ASSERT_EQ(deq_zp[static_cast<size_t>(c)], 0.0f);
        ASSERT_TRUE(std::isfinite(deq_zp[static_cast<size_t>(2 * K + c)]));
      }

      // Verify exact bit-identity between W8_XE Plane-2 scales / deq_zp and scale_word_decode(words)!
      const uint64_t nb_cnt = ((N + 7) / 8);
      const uint64_t kb32 = K / 32;
      const uint64_t num_g = K / gs;
      const uint64_t halves = gs / 32;
      const size_t p1_bytes = static_cast<size_t>(nb_cnt * kb32 * 256ULL);
      const uint8_t* p2 = packed_zp.data() + p1_bytes;
      const int32_t top = (1 << b) - 1;

      for (uint64_t r = 0; r < N; ++r) {
        const uint64_t nb = r >> 3;
        const uint64_t lane = r & 7ULL;
        for (uint64_t g = 0; g < num_g; ++g) {
          uint16_t dec_s16 = 0;
          int32_t dec_z = 0;
          ASSERT_TRUE(
              arcjet::pack::scale_word_decode(words[static_cast<size_t>(r * num_g + g)], b,
                                              dec_s16, dec_z)
                  .ok());
          // Must never be subnormal or Inf/NaN!
          ASSERT_TRUE(dec_s16 == 0 || ((dec_s16 & 0x7C00u) != 0 && (dec_s16 & 0x7C00u) != 0x7C00u));
          for (uint64_t h = 0; h < halves; ++h) {
            const uint64_t kb = g * halves + h;
            uint16_t p2_s16 = 0;
            std::memcpy(&p2_s16, p2 + static_cast<size_t>((nb * kb32 + kb) * 8ULL + lane) * 2, 2);
            ASSERT_EQ(p2_s16, dec_s16);  // Exact Plane-2 match (duplicated for g64)!
          }
          const float s = arcjet::pack::fp16_to_f32(dec_s16);
          for (uint64_t i = 0; i < gs; ++i) {
            const float x = W[static_cast<size_t>(r * K + g * gs + i)];
            int32_t q = 0;
            if (s > 0.0f) {
              const float v = x / s;
              const int32_t q_lo = -dec_z;
              const int32_t q_hi = top - dec_z;
              if (!(v > static_cast<float>(q_lo))) q = q_lo;
              else if (!(v < static_cast<float>(q_hi))) q = q_hi;
              else q = std::clamp(static_cast<int32_t>(std::nearbyintf(v)), q_lo, q_hi);
            }
            const int32_t u_code = q + dec_z;
            ASSERT_TRUE(u_code >= 0 && u_code <= top);
            const float native_val = static_cast<float>(u_code - dec_z) * s;
            ASSERT_EQ(deq_zp[static_cast<size_t>(r * K + g * gs + i)], native_val);
          }
        }
      }

      // On heavy-tail Laplace rows (r >= 3), scale-word ZP must strictly beat symmetric!
      double err_zp = 0.0, err_sym = 0.0;
      for (uint64_t r = 3; r < N; ++r) {
        for (uint64_t c = 0; c < K; ++c) {
          const size_t idx = static_cast<size_t>(r * K + c);
          const double dz = static_cast<double>(W[idx]) - static_cast<double>(deq_zp[idx]);
          const double ds = static_cast<double>(W[idx]) - static_cast<double>(deq_sym[idx]);
          err_zp += dz * dz;
          err_sym += ds * ds;
        }
      }
      ASSERT_TRUE(err_zp < err_sym);
    }
  }
}

ARCJET_TEST(shexp_smooth_exact_invariance_and_quant_gain) {
  constexpr uint64_t H = 128;
  constexpr uint64_t I = 64;
  std::mt19937 rng(777u);
  std::normal_distribution<float> nd(0.0f, 0.03f);

  std::vector<float> wg(I * H), wu(I * H), wd(H * I);
  for (float& v : wg) v = nd(rng);
  for (float& v : wu) v = nd(rng);
  for (float& v : wd) v = nd(rng);
  // Inject strong 12x column outliers in wd (scattered across groups!)
  for (uint64_t j : {3ULL, 19ULL, 37ULL, 58ULL}) {
    for (uint64_t m = 0; m < H; ++m) {
      wd[static_cast<size_t>(m * I + j)] *= 12.0f;
    }
  }
  std::vector<float> imat(I);
  for (uint64_t j = 0; j < I; ++j) imat[j] = 0.5f + 0.05f * static_cast<float>(j);

  auto eval_shexp = [&](const std::vector<float>& x, const std::vector<float>& g,
                        const std::vector<float>& u, const std::vector<float>& d) {
    std::vector<float> hid(I, 0.0f);
    for (uint64_t j = 0; j < I; ++j) {
      double sg = 0.0, su = 0.0;
      for (uint64_t k = 0; k < H; ++k) {
        sg += static_cast<double>(x[k]) * static_cast<double>(g[j * H + k]);
        su += static_cast<double>(x[k]) * static_cast<double>(u[j * H + k]);
      }
      hid[j] = silu_f(static_cast<float>(sg)) * static_cast<float>(su);
    }
    std::vector<float> y(H, 0.0f);
    for (uint64_t m = 0; m < H; ++m) {
      double acc = 0.0;
      for (uint64_t j = 0; j < I; ++j) {
        acc += static_cast<double>(hid[j]) * static_cast<double>(d[m * I + j]);
      }
      y[m] = static_cast<float>(acc);
    }
    return y;
  };

  std::vector<float> x(H);
  for (float& v : x) v = nd(rng) * 20.0f;
  const auto y_before = eval_shexp(x, wg, wu, wd);

  // Measure W5_ZP_G32 quant error on wd BEFORE smoothing.
  QuantizeOptions qo{};
  qo.imatrix = imat.data();
  qo.imatrix_len = imat.size();
  std::vector<uint8_t> packed_before, packed_after;
  std::vector<float> wd_deq_before, wd_deq_after;
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_w8_container_zp(5, 32, H, I, wd.data(), packed_before, qo)
          .ok());
  ASSERT_TRUE(
      arcjet::pack::dequant_xe_to_f32(ArcjetDType::W8_XE, 32, H, I, packed_before.data(),
                                      wd_deq_before)
          .ok());
  const auto y_quant_before = eval_shexp(x, wg, wu, wd_deq_before);

  // Apply exact offline --shexp-smooth in FP64.
  std::vector<float> wg_s = wg, wu_s = wu, wd_s = wd, imat_s = imat;
  ASSERT_TRUE(
      arcjet::pack::compute_and_apply_shexp_smooth(H, I, wg_s, wu_s, wd_s, &imat_s).ok());
  const auto y_after = eval_shexp(x, wg_s, wu_s, wd_s);

  double max_abs_err = 0.0;
  for (uint64_t m = 0; m < H; ++m) {
    max_abs_err =
        std::max(max_abs_err, std::fabs(static_cast<double>(y_before[m]) - y_after[m]));
  }
  ASSERT_TRUE(max_abs_err < 1e-5);

  // Quantize smoothed wd with transformed imat_s and verify lower output distortion!
  qo.imatrix = imat_s.data();
  qo.imatrix_len = imat_s.size();
  ASSERT_TRUE(
      arcjet::pack::quantize_f32_to_w8_container_zp(5, 32, H, I, wd_s.data(), packed_after, qo)
          .ok());
  ASSERT_TRUE(
      arcjet::pack::dequant_xe_to_f32(ArcjetDType::W8_XE, 32, H, I, packed_after.data(),
                                      wd_deq_after)
          .ok());
  const auto y_quant_after = eval_shexp(x, wg_s, wu_s, wd_deq_after);

  double dist_before = 0.0, dist_after = 0.0;
  for (uint64_t m = 0; m < H; ++m) {
    const double db = static_cast<double>(y_before[m]) - y_quant_before[m];
    const double da = static_cast<double>(y_before[m]) - y_quant_after[m];
    dist_before += db * db;
    dist_after += da * da;
  }
  ASSERT_TRUE(dist_after < dist_before);
}

ARCJET_TEST(ssm_norm_smooth_shared_and_untie_exact_invariance) {
  constexpr uint64_t H = 64;
  constexpr uint64_t NV = 4;
  constexpr uint64_t DV = 64;
  constexpr uint64_t V = NV * DV;
  std::mt19937 rng(999u);
  std::normal_distribution<float> nd(0.0f, 0.05f);

  std::vector<float> o(V), z(V), ssm_norm(DV), w_out(H * V);
  for (float& v : o) v = nd(rng) * 5.0f;
  for (float& v : z) v = nd(rng) * 3.0f;
  for (float& v : ssm_norm) v = 0.8f + nd(rng);
  for (float& v : w_out) v = nd(rng);
  // Inject strong shared-offset AND head-specific column outliers in w_out!
  for (uint64_t hv = 0; hv < NV; ++hv) {
    for (uint64_t m = 0; m < H; ++m) {
      w_out[static_cast<size_t>(m * V + hv * DV + 7)] *= 10.0f;
      w_out[static_cast<size_t>(m * V + hv * DV + 21)] *= (hv == 2 ? 12.0f : 1.0f);
    }
  }

  auto eval_dn_out = [&](const std::vector<float>& norm_vec, bool untied,
                         const std::vector<float>& w) {
    std::vector<float> gated(V, 0.0f);
    for (uint64_t hv = 0; hv < NV; ++hv) {
      double sq = 0.0;
      for (uint64_t d = 0; d < DV; ++d) {
        const double ov = static_cast<double>(o[hv * DV + d]);
        sq += ov * ov;
      }
      const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(DV) + 1e-6);
      for (uint64_t d = 0; d < DV; ++d) {
        const size_t idx = static_cast<size_t>(hv * DV + d);
        const float nw = untied ? norm_vec[idx] : norm_vec[d];
        gated[idx] = static_cast<float>(static_cast<double>(o[idx]) * inv_rms * nw *
                                        sigmoid_f(z[idx]));
      }
    }
    std::vector<float> y(H, 0.0f);
    for (uint64_t m = 0; m < H; ++m) {
      double acc = 0.0;
      for (uint64_t j = 0; j < V; ++j) {
        acc += static_cast<double>(gated[j]) * static_cast<double>(w[m * V + j]);
      }
      y[m] = static_cast<float>(acc);
    }
    return y;
  };

  const auto y_ref = eval_dn_out(ssm_norm, false, w_out);

  // 1. Shared [DV] smooth (zero kernel changes today)
  std::vector<float> norm_sh = ssm_norm;
  std::vector<float> w_sh = w_out;
  std::vector<float> imat_sh(V, 1.0f);
  ASSERT_TRUE(
      arcjet::pack::compute_and_apply_ssm_norm_smooth_shared(H, NV, DV, norm_sh, w_sh, &imat_sh)
          .ok());
  const auto y_sh = eval_dn_out(norm_sh, false, w_sh);
  double err_sh = 0.0;
  for (uint64_t m = 0; m < H; ++m) {
    err_sh = std::max(err_sh, std::fabs(static_cast<double>(y_ref[m]) - y_sh[m]));
  }
  ASSERT_TRUE(err_sh < 1e-5);

  // 2. Untied [NV*DV] smooth (broadcast + full per-channel diagonal fold)
  std::vector<float> norm_un;
  std::vector<float> w_un = w_out;
  std::vector<float> imat_un(V, 1.0f);
  ASSERT_TRUE(arcjet::pack::compute_and_apply_ssm_norm_untie_smooth(H, NV, DV, ssm_norm, norm_un,
                                                                    w_un, &imat_un)
                  .ok());
  ASSERT_EQ(norm_un.size(), static_cast<size_t>(V));
  const auto y_un = eval_dn_out(norm_un, true, w_un);
  double err_un = 0.0;
  for (uint64_t m = 0; m < H; ++m) {
    err_un = std::max(err_un, std::fabs(static_cast<double>(y_ref[m]) - y_un[m]));
  }
  ASSERT_TRUE(err_un < 1e-5);
}

ARCJET_TEST(cli_split_qkvz_zp_modes_dfolds_imatrix_and_reuse_safety) {
  const fs::path src = temp_root() / "ckpt_a";
  const fs::path src_b = temp_root() / "ckpt_b";
  const fs::path out_dir = temp_root() / "out";
  fs::create_directories(out_dir);
  write_mini_qwen4_checkpoint(src, 101u);
  write_mini_qwen4_checkpoint(src_b, 202u);

  // Write both uncompressed .npz and AJIM .bin imatrix files.
  const fs::path npz_path = temp_root() / "imat.npz";
  const fs::path bin_path = temp_root() / "imat.bin";
  std::vector<float> h256(256, 1.0f), h512(512, 1.0f);
  h256[0] = 8.0f;
  h512[7] = 10.0f;
  write_uncompressed_npz(npz_path, {
      {"blk.0.attn_qkv_gate.weight", h256},
      {"blk.0.ssm_out.weight", h512},
      {"blk.0.ffn_down_shexp.weight", h256},
  });
  write_ajim_bin(bin_path, {
      {"model.language_model.layers.0.linear_attn.in_proj_z.weight", h256},
  });

  const std::string recipe =
      " --profile v18-mixed-w8-w4-asym --group-size 32 --w8-group-size 32 --mse-clip "
      "--fp16-router --asymmetric-moe-down --no-engram";

  // 1. Build baseline pack (default fused qkvz).
  const auto r_base = run_pack_cli("pack \"" + src.string() + "\" -o \"" + out_dir.string() +
                                   "\" --stem base" + recipe);
  ASSERT_EQ(r_base.code, 0);
  const fs::path base_path = out_dir / "base.arcjet";

  // 2. Targeting attn_gate WITHOUT --split-qkvz must fail with helpful hint!
  const auto r_nosplit = run_pack_cli("pack \"" + src.string() + "\" -o \"" + out_dir.string() +
                                      "\" --stem nosplit" + recipe +
                                      " --dtype-override attn_gate=w5_zp_g32");
  ASSERT_TRUE(r_nosplit.code != 0);
  ASSERT_TRUE(r_nosplit.out.find("--split-qkvz") != std::string::npos);
  ASSERT_TRUE(!fs::exists(out_dir / "nosplit.arcjet"));

  // 3. Full V21-D03 combo pack: --split-qkvz + W5/W6 ZP/sym g32/g64 overrides + --shexp-smooth +
  //    --ssm-norm-smooth-shared + --imatrix .npz + --threads 3 (both full and --reuse-pack!).
  const std::string v21_flags =
      " --split-qkvz --shexp-smooth --ssm-norm-smooth-shared --imatrix \"" + npz_path.string() +
      "\" --dtype-override attn_qkv=w6_zp_g32 --dtype-override attn_gate=w5_zp_g32"
      " --dtype-override attn_q=w5_zp_g64 --dtype-override ssm_out=w6_sym_g64"
      " --dtype-override ffn_down_shexp=w6_zp_g32 --dtype-override ffn_up_shexp=w4_zp_g32"
      " --dtype-override attn_k=w5_sym_g64 --threads 3";
  const auto r_full = run_pack_cli("pack \"" + src.string() + "\" -o \"" + out_dir.string() +
                                   "\" --stem v21_full" + recipe + v21_flags);
  ASSERT_EQ(r_full.code, 0);
  const auto r_reuse = run_pack_cli("pack \"" + src.string() + "\" -o \"" + out_dir.string() +
                                    "\" --stem v21_reuse" + recipe + v21_flags +
                                    " --reuse-pack \"" + base_path.string() + "\"");
  ASSERT_EQ(r_reuse.code, 0);
  ASSERT_TRUE(read_file_bytes(out_dir / "v21_full.arcjet") ==
              read_file_bytes(out_dir / "v21_reuse.arcjet"));

  // Inspect split tensor names & W8_XE(g32) containers.
  ArcjetReader rd;
  ASSERT_TRUE(rd.open((out_dir / "v21_reuse.arcjet").string()).ok());
  ASSERT_TRUE(rd.verify_payloads(true).ok());
  ASSERT_TRUE(rd.find_tensor("blk.0.attn_qkv_gate.weight") == nullptr);
  const auto* t_qkv = rd.find_tensor("blk.0.attn_qkv.weight");
  const auto* t_gate = rd.find_tensor("blk.0.attn_gate.weight");
  const auto* t_sn = rd.find_tensor("blk.0.ssm_norm.weight");
  ASSERT_TRUE(t_qkv != nullptr && t_gate != nullptr && t_sn != nullptr);
  ASSERT_EQ(t_qkv->shape[0], uint64_t{1024});
  ASSERT_EQ(t_gate->shape[0], uint64_t{512});
  ASSERT_EQ(t_qkv->dtype, static_cast<uint16_t>(ArcjetDType::W8_XE));
  ASSERT_EQ(t_qkv->quant_group_size, uint16_t{32});
  ASSERT_EQ(t_gate->dtype, static_cast<uint16_t>(ArcjetDType::W8_XE));
  ASSERT_EQ(t_gate->quant_group_size, uint16_t{32});
  ASSERT_EQ(t_sn->shape[0], uint64_t{128});  // shared smooth keeps [128]

  // 4. --untie-ssm-norm broadcasts ssm_norm [128] -> [512] (4 * 128), and AJIM .bin imatrix works!
  const auto r_untie = run_pack_cli("pack \"" + src.string() + "\" -o \"" + out_dir.string() +
                                    "\" --stem v21_untie" + recipe +
                                    " --untie-ssm-norm --imatrix \"" + bin_path.string() +
                                    "\" --split-qkvz --dtype-override attn_gate=w5_zp_g64");
  ASSERT_EQ(r_untie.code, 0);
  ArcjetReader rd_un;
  ASSERT_TRUE(rd_un.open((out_dir / "v21_untie.arcjet").string()).ok());
  ASSERT_TRUE(rd_un.verify_payloads(true).ok());
  const auto* t_sn_un = rd_un.find_tensor("blk.0.ssm_norm.weight");
  ASSERT_TRUE(t_sn_un != nullptr);
  ASSERT_EQ(t_sn_un->shape[0], uint64_t{512});  // 4 v-heads * 128!

  // Mutually exclusive --ssm-norm-smooth-shared + --untie-ssm-norm must fail cleanly.
  ASSERT_TRUE(run_pack_cli("pack \"" + src.string() + "\" -o \"" + out_dir.string() +
                           "\" --stem clash" + recipe +
                           " --ssm-norm-smooth-shared --untie-ssm-norm")
                  .code != 0);

  // 5. MAJ FIX CHECK #1: Refused --reuse-pack MUST NOT overwrite or delete a pre-existing target file!
  const fs::path sentinel_path = out_dir / "sentinel.arcjet";
  {
    std::ofstream os(sentinel_path, std::ios::binary);
    os << "DO_NOT_TRUNCATE_ME";
  }
  const auto r_other = run_pack_cli("pack \"" + src_b.string() + "\" -o \"" + out_dir.string() +
                                    "\" --stem other" + recipe);
  ASSERT_EQ(r_other.code, 0);
  const auto r_refuse = run_pack_cli("pack \"" + src.string() + "\" -o \"" + out_dir.string() +
                                     "\" --stem sentinel" + recipe + " --reuse-pack \"" +
                                     (out_dir / "other.arcjet").string() + "\"");
  ASSERT_TRUE(r_refuse.code != 0);
  const auto sentinel_bytes = read_file_bytes(sentinel_path);
  ASSERT_EQ(std::string(sentinel_bytes.begin(), sentinel_bytes.end()),
            std::string("DO_NOT_TRUNCATE_ME"));

  // 6. MAJ FIX CHECK #2: Bit-rot in an expert inside --reuse-pack (e.g. expert #1, not sampled
  //    in {0, 2, 3}) MUST be caught by streaming CRC32C during copy(), leaving no output file!
  const fs::path corrupt_base = out_dir / "corrupt_base.arcjet";
  fs::copy_file(base_path, corrupt_base, fs::copy_options::overwrite_existing);
  {
    ArcjetReader crd;
    ASSERT_TRUE(crd.open(corrupt_base.string()).ok());
    const auto* exp_t = crd.find_tensor("blk.0.ffn_gate_exps.weight");
    ASSERT_TRUE(exp_t != nullptr && exp_t->ndim == 3 && exp_t->shape[0] == 4);
    const uint64_t exp_bytes = exp_t->byte_size / exp_t->shape[0];
    const uint64_t stride = (exp_t->shape[3] > 1) ? exp_t->shape[3] : exp_bytes;
    // Flip a byte in expert index 1 (unsampled by {0, 2, 3} -> caught by streaming CRC32C!)
    const uint64_t flip_off =
        crd.arenas()[exp_t->arena_id].file_offset + exp_t->arena_offset + 1ULL * stride + 16ULL;
    std::fstream fs_corrupt(corrupt_base, std::ios::in | std::ios::out | std::ios::binary);
    fs_corrupt.seekg(static_cast<std::streamoff>(flip_off));
    char b = 0;
    fs_corrupt.read(&b, 1);
    b ^= 0x5A;
    fs_corrupt.seekp(static_cast<std::streamoff>(flip_off));
    fs_corrupt.write(&b, 1);
  }
  const auto r_corrupt = run_pack_cli("pack \"" + src.string() + "\" -o \"" + out_dir.string() +
                                      "\" --stem from_corrupt" + recipe + " --reuse-pack \"" +
                                      corrupt_base.string() + "\"");
  ASSERT_TRUE(r_corrupt.code != 0);
  ASSERT_TRUE(r_corrupt.out.find("CRC32C") != std::string::npos);
  ASSERT_TRUE(!fs::exists(out_dir / "from_corrupt.arcjet"));
}

ARCJET_TEST(imatrix_capture_exact_moments_guards_and_packer_roundtrip) {
  using arcjet::models::qwen4::ImatrixCapture;
  using arcjet::models::qwen4::ImatrixSite;

  constexpr uint32_t kLayers = 4u;
  constexpr uint32_t kHidden = 256u;
  constexpr uint32_t kDnVdim = 512u;
  constexpr uint32_t kQsaQdim = 512u;
  constexpr uint32_t kShexpInter = 256u;
  const std::vector<bool> is_qsa = {false, false, false, true};

  ImatrixCapture cap;
  ASSERT_TRUE(!cap.write_json((temp_root() / "uninit.json").string()).ok());
  ASSERT_TRUE(!cap.init(0u, kHidden, kDnVdim, kQsaQdim, kShexpInter, is_qsa).ok());
  ASSERT_TRUE(!cap.init(kLayers, kHidden, kDnVdim, kQsaQdim, kShexpInter, {false}).ok());
  ASSERT_TRUE(cap.init(kLayers, kHidden, kDnVdim, kQsaQdim, kShexpInter, is_qsa).ok());

  // Empty capture must refuse serialization rather than emitting empty/zero JSON.
  const fs::path empty_json = temp_root() / "empty_imat.json";
  ASSERT_TRUE(!cap.write_json(empty_json.string()).ok());
  ASSERT_TRUE(!fs::exists(empty_json));

  // Invalid site/layer/dimension guards.
  std::vector<float> dummy(kDnVdim, 1.0f);
  ASSERT_TRUE(!cap.accumulate(ImatrixSite::kQsaAttnOutIn, 0u, dummy.data(), 1u, kQsaQdim).ok());
  ASSERT_TRUE(!cap.accumulate(ImatrixSite::kDnSsmOutIn, 3u, dummy.data(), 1u, kDnVdim).ok());
  ASSERT_TRUE(!cap.accumulate(ImatrixSite::kAttnIn, 0u, dummy.data(), 1u, kHidden + 1u).ok());
  ASSERT_TRUE(!cap.accumulate(ImatrixSite::kAttnIn, kLayers, dummy.data(), 1u, kHidden).ok());
  ASSERT_TRUE(!cap.accumulate(ImatrixSite::kAttnIn, 0u, nullptr, 1u, kHidden).ok());
  ASSERT_TRUE(cap.accumulate(ImatrixSite::kAttnIn, 0u, nullptr, 0u, kHidden).ok());

  // Multi-chunk deterministic activations with known exact E[x_c^2], plus injected NaN/Inf and
  // subnormal-square values (1e-22f -> 1e-44, clamped to 0 so strict strtof ERANGE never fires).
  auto fill_and_feed = [&](ImatrixSite site, uint32_t l, uint32_t cols, double scale,
                           bool inject_edge_cases) {
    // Chunk 1: 3 rows; Chunk 2: 2 rows (total 5 rows).
    std::vector<float> c1(static_cast<size_t>(3u * cols));
    std::vector<float> c2(static_cast<size_t>(2u * cols));
    for (uint32_t r = 0u; r < 5u; ++r) {
      float* dst = (r < 3u) ? (c1.data() + static_cast<size_t>(r) * cols)
                            : (c2.data() + static_cast<size_t>(r - 3u) * cols);
      for (uint32_t c = 0u; c < cols; ++c) {
        // Strong channel salience contrast (first 32 channels 10x larger) so packer output shifts!
        const double ch_boost = (c < 32u) ? 10.0 : 1.0;
        const double sign = ((r + c) & 1u) ? -1.0 : 1.0;
        dst[c] = static_cast<float>(sign * scale * ch_boost *
                                    (1.0 + 0.125 * static_cast<double>(r) +
                                     0.002 * static_cast<double>(c)));
      }
    }
    if (inject_edge_cases) {
      // Channel 0: 1 NaN in row 0 -> mean over remaining 4 finite rows!
      c1[0] = std::numeric_limits<float>::quiet_NaN();
      // Channel 1: +Inf in row 1, -Inf in row 3 -> mean over remaining 3 finite rows!
      c1[cols + 1u] = std::numeric_limits<float>::infinity();
      c2[1u] = -std::numeric_limits<float>::infinity();
      // Channel 2: all NaN across all 5 rows -> count==0 -> safely emits 0!
      for (uint32_t r = 0u; r < 3u; ++r) {
        c1[static_cast<size_t>(r) * cols + 2u] = std::numeric_limits<float>::quiet_NaN();
      }
      for (uint32_t r = 0u; r < 2u; ++r) {
        c2[static_cast<size_t>(r) * cols + 2u] = std::numeric_limits<float>::quiet_NaN();
      }
      // Channel 3: tiny value 1e-22f -> square = 1e-44 (subnormal underflow -> clamped to 0 in JSON)
      for (uint32_t r = 0u; r < 3u; ++r) c1[static_cast<size_t>(r) * cols + 3u] = 1.0e-22f;
      for (uint32_t r = 0u; r < 2u; ++r) c2[static_cast<size_t>(r) * cols + 3u] = -1.0e-22f;
    }

    ASSERT_TRUE(cap.accumulate(site, l, c1.data(), 3u, cols).ok());
    ASSERT_TRUE(cap.accumulate(site, l, c2.data(), 2u, cols).ok());

    // Analytical FP64 reference directly from exact float32 chunk samples.
    std::vector<double> ref_sum(cols, 0.0);
    std::vector<uint64_t> ref_cnt(cols, 0ULL);
    for (uint32_t r = 0u; r < 5u; ++r) {
      const float* src = (r < 3u) ? (c1.data() + static_cast<size_t>(r) * cols)
                                  : (c2.data() + static_cast<size_t>(r - 3u) * cols);
      for (uint32_t c = 0u; c < cols; ++c) {
        const double v = static_cast<double>(src[c]);
        if (std::isfinite(v)) {
          ref_sum[c] += v * v;
          ++ref_cnt[c];
        }
      }
    }
    auto got = cap.mean_second_moments(site, l);
    ASSERT_TRUE(got.ok());
    ASSERT_EQ(got.value().size(), static_cast<size_t>(cols));
    for (uint32_t c = 0u; c < cols; ++c) {
      const double expected = (ref_cnt[c] > 0ULL) ? (ref_sum[c] / static_cast<double>(ref_cnt[c]))
                                                  : 0.0;
      ASSERT_TRUE(std::fabs(got.value()[c] - expected) <= 1e-12 * std::max(1.0, expected));
    }
    if (inject_edge_cases) {
      ASSERT_EQ(got.value()[2], 0.0);
    }
  };

  for (uint32_t l = 0u; l < kLayers; ++l) {
    const double base = 0.5 + 0.1 * static_cast<double>(l);
    fill_and_feed(ImatrixSite::kAttnIn, l, kHidden, base, l == 0u);
    if (!is_qsa[l]) {
      fill_and_feed(ImatrixSite::kDnSsmOutIn, l, kDnVdim, base + 0.25, l == 1u);
    } else {
      fill_and_feed(ImatrixSite::kQsaAttnOutIn, l, kQsaQdim, base + 0.35, true);
    }
    fill_and_feed(ImatrixSite::kMlpIn, l, kHidden, base + 0.5, false);
    fill_and_feed(ImatrixSite::kShexpDownIn, l, kShexpInter, base + 0.75, l == 2u);
  }
  // 4 sites had edge cases injected: each injected 1 + 2 + 5 = 8 non-finite entries -> 32 total.
  ASSERT_EQ(cap.total_skipped_nonfinite(), uint64_t{32});
  // 3 DeltaNet layers * 7 keys + 1 QSA layer * 7 keys = 28 keys covering all 11 dense groups.
  ASSERT_EQ(cap.emitted_key_count(), size_t{28});

  const fs::path imat_json = temp_root() / "captured_imatrix.json";
  ASSERT_TRUE(cap.write_json(imat_json.string()).ok());
  ASSERT_TRUE(fs::exists(imat_json));
  ASSERT_TRUE(!fs::exists(fs::path(imat_json.string() + ".tmp")));

  // Parse the emitted JSON with strict strtof ERANGE checks matching packer.cpp's loader.
  std::ifstream ifs(imat_json, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  std::map<std::string, std::vector<float>> parsed;
  {
    size_t pos = 0;
    auto skip_ws = [&]() {
      while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
    };
    skip_ws();
    ASSERT_TRUE(pos < text.size() && text[pos] == '{');
    ++pos;
    while (pos < text.size()) {
      skip_ws();
      ASSERT_TRUE(pos < text.size() && text[pos] == '"');
      ++pos;
      const size_t k0 = pos;
      while (pos < text.size() && text[pos] != '"') ++pos;
      ASSERT_TRUE(pos < text.size());
      std::string key = text.substr(k0, pos - k0);
      ++pos;
      skip_ws();
      ASSERT_TRUE(pos < text.size() && text[pos] == ':');
      ++pos;
      skip_ws();
      ASSERT_TRUE(pos < text.size() && text[pos] == '[');
      ++pos;
      std::vector<float> vals;
      while (pos < text.size()) {
        skip_ws();
        char* endp = nullptr;
        errno = 0;
        const float v = std::strtof(text.c_str() + pos, &endp);
        ASSERT_TRUE(endp != text.c_str() + pos && errno == 0 && std::isfinite(v));
        vals.push_back(v);
        pos = static_cast<size_t>(endp - text.c_str());
        skip_ws();
        if (pos < text.size() && text[pos] == ',') {
          ++pos;
          continue;
        }
        ASSERT_TRUE(pos < text.size() && text[pos] == ']');
        ++pos;
        break;
      }
      parsed.emplace(std::move(key), std::move(vals));
      skip_ws();
      if (pos < text.size() && text[pos] == ',') {
        ++pos;
        continue;
      }
      ASSERT_TRUE(pos < text.size() && text[pos] == '}');
      ++pos;
      break;
    }
    skip_ws();
    ASSERT_EQ(pos, text.size());
  }

  ASSERT_EQ(parsed.size(), size_t{28});
  // Verify all 11 dense tensor groups appear with exact column widths & shared-site equality.
  for (uint32_t l = 0u; l < kLayers; ++l) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    if (!is_qsa[l]) {
      ASSERT_TRUE(parsed.count(pfx + "attn_qkv.weight") == 1u);
      ASSERT_TRUE(parsed.count(pfx + "attn_gate.weight") == 1u);
      ASSERT_TRUE(parsed.count(pfx + "attn_qkv_gate.weight") == 1u);
      ASSERT_TRUE(parsed.count(pfx + "ssm_out.weight") == 1u);
      ASSERT_TRUE(parsed.count(pfx + "attn_q.weight") == 0u);
      ASSERT_TRUE(parsed.count(pfx + "attn_output.weight") == 0u);
      ASSERT_EQ(parsed[pfx + "attn_qkv.weight"].size(), static_cast<size_t>(kHidden));
      ASSERT_TRUE(parsed[pfx + "attn_qkv.weight"] == parsed[pfx + "attn_gate.weight"]);
      ASSERT_TRUE(parsed[pfx + "attn_qkv.weight"] == parsed[pfx + "attn_qkv_gate.weight"]);
      ASSERT_EQ(parsed[pfx + "ssm_out.weight"].size(), static_cast<size_t>(kDnVdim));
    } else {
      ASSERT_TRUE(parsed.count(pfx + "attn_q.weight") == 1u);
      ASSERT_TRUE(parsed.count(pfx + "attn_k.weight") == 1u);
      ASSERT_TRUE(parsed.count(pfx + "attn_v.weight") == 1u);
      ASSERT_TRUE(parsed.count(pfx + "attn_output.weight") == 1u);
      ASSERT_TRUE(parsed.count(pfx + "attn_qkv.weight") == 0u);
      ASSERT_TRUE(parsed.count(pfx + "ssm_out.weight") == 0u);
      ASSERT_EQ(parsed[pfx + "attn_q.weight"].size(), static_cast<size_t>(kHidden));
      ASSERT_TRUE(parsed[pfx + "attn_q.weight"] == parsed[pfx + "attn_k.weight"]);
      ASSERT_TRUE(parsed[pfx + "attn_q.weight"] == parsed[pfx + "attn_v.weight"]);
      ASSERT_EQ(parsed[pfx + "attn_output.weight"].size(), static_cast<size_t>(kQsaQdim));
    }
    ASSERT_TRUE(parsed.count(pfx + "ffn_gate_shexp.weight") == 1u);
    ASSERT_TRUE(parsed.count(pfx + "ffn_up_shexp.weight") == 1u);
    ASSERT_TRUE(parsed.count(pfx + "ffn_down_shexp.weight") == 1u);
    ASSERT_EQ(parsed[pfx + "ffn_gate_shexp.weight"].size(), static_cast<size_t>(kHidden));
    ASSERT_TRUE(parsed[pfx + "ffn_gate_shexp.weight"] == parsed[pfx + "ffn_up_shexp.weight"]);
    ASSERT_EQ(parsed[pfx + "ffn_down_shexp.weight"].size(), static_cast<size_t>(kShexpInter));
  }

  // Verify JSON float values match exact FP64 E[x^2] within float32 round-trip precision,
  // and subnormal-clamped channel 3 emitted exact 0.0f.
  {
    const auto m0 = cap.mean_second_moments(ImatrixSite::kAttnIn, 0u).value();
    const auto& j0 = parsed["blk.0.attn_qkv.weight"];
    ASSERT_EQ(j0[2], 0.0f);  // all-NaN channel
    ASSERT_EQ(j0[3], 0.0f);  // subnormal 1e-44 clamped to 0
    for (uint32_t c = 0u; c < kHidden; ++c) {
      if (c == 3u) continue;
      const double expected = m0[c];
      const double rel = std::fabs(static_cast<double>(j0[c]) - expected) /
                         std::max(1.0e-12, expected);
      ASSERT_TRUE(rel <= 1.0e-6);
    }
  }

  // End-to-end verification through arcjet::pack's real imatrix loader (`pack_checkpoint`):
  // pack the mini checkpoint both without and with the captured JSON imatrix, proving:
  // (1) `load_calib_imatrix` parses the JSON cleanly without error,
  // (2) packed `.arcjet` verifies CRC32C/SHA-256 cleanly, and
  // (3) `--imatrix` actually weights dense quantization (output bytes differ from unweighted).
  const fs::path src = temp_root() / "imat_ckpt";
  const fs::path out_dir = temp_root() / "imat_pack_out";
  fs::create_directories(out_dir);
  write_mini_qwen4_checkpoint(src, 303u);

  auto make_opts = [&](const std::string& stem, const std::string& imat_path) {
    arcjet::pack::PackOptions po{};
    po.input_path = src.string();
    po.output_dir = out_dir.string();
    po.output_stem = stem;
    po.profile = arcjet::pack::PackProfile::V18_MIXED_W8_W4_ASYM;
    po.group_size = 32;
    po.w8_group_size = 32;
    po.awq_mse = true;
    po.fp16_router = true;
    po.asymmetric_moe_down = true;
    po.pack_engram = false;
    po.split_qkvz = true;
    po.shexp_smooth = true;
    po.ssm_norm_smooth_shared = true;
    po.calib_imatrix_path = imat_path;
    po.threads = 2;
    for (const char* ov : {"attn_qkv=w5_zp_g32", "attn_gate=w5_zp_g32", "ssm_out=w5_zp_g32",
                           "attn_q=w5_zp_g32", "attn_output=w5_zp_g32",
                           "ffn_gate_shexp=w5_zp_g32", "ffn_down_shexp=w5_zp_g32"}) {
      auto o = arcjet::pack::parse_dtype_override(ov);
      ASSERT_TRUE(o.ok());
      po.dtype_overrides.push_back(o.value());
    }
    return po;
  };

  std::ostringstream log_no, log_yes;
  auto r_no = arcjet::pack::pack_checkpoint(make_opts("no_imat", ""), log_no);
  ASSERT_TRUE(r_no.ok());
  auto r_yes =
      arcjet::pack::pack_checkpoint(make_opts("with_imat", imat_json.string()), log_yes);
  ASSERT_TRUE(r_yes.ok());

  ArcjetReader rd_yes;
  ASSERT_TRUE(rd_yes.open((out_dir / "with_imat.arcjet").string()).ok());
  ASSERT_TRUE(rd_yes.verify_payloads(true).ok());
  ASSERT_TRUE(read_file_bytes(out_dir / "no_imat.arcjet") !=
              read_file_bytes(out_dir / "with_imat.arcjet"));

  // Also verify `--reuse-pack` remains 100% compatible with our dense-only imatrix JSON!
  auto po_base = make_opts("reuse_base", "");
  po_base.dtype_overrides.clear();
  po_base.split_qkvz = false;
  po_base.shexp_smooth = false;
  po_base.ssm_norm_smooth_shared = false;
  std::ostringstream log_base, log_reuse;
  ASSERT_TRUE(arcjet::pack::pack_checkpoint(po_base, log_base).ok());

  auto po_reuse = make_opts("reuse_with_imat", imat_json.string());
  po_reuse.reuse_pack_path = (out_dir / "reuse_base.arcjet").string();
  ASSERT_TRUE(arcjet::pack::pack_checkpoint(po_reuse, log_reuse).ok());
  ASSERT_TRUE(read_file_bytes(out_dir / "with_imat.arcjet") ==
              read_file_bytes(out_dir / "reuse_with_imat.arcjet"));
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
