// v2.0 T02: `--dtype-override`, `--threads`, `--reuse-pack` and `probe-dense`.
#include "arcjet/checksum.h"
#include "arcjet/format_io.h"
#include "arcjet/packer.h"
#include "arcjet/repack_xe.h"
#include "arcjet/safetensors_reader.h"
#include "test_harness.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using arcjet::ArcjetDType;
using arcjet::pack::ArcjetReader;

namespace {

namespace fs = std::filesystem;

constexpr uint32_t kLayers = 6;  // 2 and 5 are QSA, the rest DeltaNet; `mtp.` becomes blk.6
constexpr const char* kLiveRecipe =
    " --profile v18-mixed-w8-w4-asym --group-size 32 --w8-group-size 32 --mse-clip --fp16-router"
    " --asymmetric-moe-down --no-engram";

constexpr const char* kGoldenLive = "a036f700beb36a4c6eec3ac09889bfaf77fee08e97bbc77f2c159730132c39e5";
constexpr const char* kGoldenMixedQ6 = "e46d75437075a05f9c18a40b6e2ff4c1c0824be77abaac453527519d51c0b25c";

struct TempRoot {
  fs::path root =
      fs::temp_directory_path() / ("arcjet_v20_t02_" + std::to_string(static_cast<long>(::getpid())));
  TempRoot() { fs::create_directories(root); }
  ~TempRoot() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
};

const fs::path& temp_root() {
  static const TempRoot t;
  return t.root;
}

struct StTensor {
  std::string name;
  std::vector<uint64_t> shape;
  std::vector<uint8_t> data;
};

void write_safetensors(const fs::path& path, const std::vector<StTensor>& tensors) {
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
    os.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
  }
}

/// Deterministic checkpoint with random dense and expert weights. `expert_seed` varies the experts
/// only, which keeps file sizes and the packer's source fingerprint header fields comparable.
void write_checkpoint(const fs::path& dir, uint32_t expert_seed) {
  fs::create_directories(dir);
  std::ofstream(dir / "config.json") << R"({"text_config": {
    "vocab_size": 64, "hidden_size": 256, "num_hidden_layers": 6, "hc_count": 4, "hc_dim": 32,
    "linear_num_key_heads": 2, "linear_key_head_dim": 128, "linear_num_value_heads": 4,
    "linear_value_head_dim": 128, "num_attention_heads": 8, "num_key_value_heads": 1,
    "head_dim": 64, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 256, "mtp_num_hidden_layers": 1}})";
  std::vector<StTensor> ts;
  std::mt19937 dense(7u), experts(expert_seed);
  auto add = [&](const std::string& name, std::vector<uint64_t> shape, float sigma,
                 std::mt19937& g) {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    std::vector<uint8_t> data(n * 2);
    for (uint64_t i = 0; i < n; ++i) {
      float s = -3.0f;
      for (int k = 0; k < 6; ++k) s += static_cast<float>(g() >> 8) / 16777216.0f;
      s *= sigma;
      uint32_t u;
      std::memcpy(&u, &s, 4);
      const uint16_t b = static_cast<uint16_t>(u >> 16);
      std::memcpy(data.data() + i * 2, &b, 2);
    }
    ts.push_back({name, std::move(shape), std::move(data)});
  };
  auto rnd = [&](const std::string& name, std::vector<uint64_t> shape) {
    add(name, std::move(shape), 0.02f, dense);
  };
  auto layer = [&](const std::string& p, bool qsa) {
    for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
      rnd(p + hc + "hc_norm.weight", {1024});
      rnd(p + hc + "input_mix_weight_down.weight", {32, 1024});
      rnd(p + hc + "block_inject_weight.weight", {4, 1024});
      rnd(p + hc + "input_mix_weight_up.weight", {1024, 32});
    }
    if (qsa) {
      rnd(p + "self_attn.q_proj.weight", {1024, 256});
      rnd(p + "self_attn.k_proj.weight", {64, 256});
      rnd(p + "self_attn.v_proj.weight", {64, 256});
      rnd(p + "self_attn.o_proj.weight", {256, 512});
      rnd(p + "self_attn.q_norm.weight", {64});
      rnd(p + "self_attn.k_norm.weight", {64});
      rnd(p + "self_attn.indexer.index_qk_proj.weight", {80, 256});
      rnd(p + "self_attn.indexer.q_layernorm.weight", {16});
      rnd(p + "self_attn.indexer.k_layernorm.weight", {16});
    } else {
      // Unfused qkv + z, as in the real FP8 checkpoint.
      rnd(p + "linear_attn.in_proj_qkv.weight", {1024, 256});
      rnd(p + "linear_attn.in_proj_z.weight", {512, 256});
      rnd(p + "linear_attn.in_proj_b.weight", {4, 256});
      rnd(p + "linear_attn.in_proj_a.weight", {4, 256});
      rnd(p + "linear_attn.A_log", {4});
      rnd(p + "linear_attn.dt_bias", {4});
      rnd(p + "linear_attn.conv1d.weight", {1024, 1, 4});
      rnd(p + "linear_attn.norm.weight", {128});
      rnd(p + "linear_attn.out_proj.weight", {256, 512});
    }
    rnd(p + "mlp.gate.weight", {4, 256});
    rnd(p + "mlp.shared_expert_gate.weight", {1, 256});
    rnd(p + "mlp.shared_expert.gate_proj.weight", {256, 256});
    rnd(p + "mlp.shared_expert.up_proj.weight", {256, 256});
    rnd(p + "mlp.shared_expert.down_proj.weight", {256, 256});
    for (int e = 0; e < 4; ++e) {
      const std::string x = p + "mlp.experts." + std::to_string(e) + ".";
      add(x + "gate_proj.weight", {64, 256}, 0.02f, experts);
      add(x + "up_proj.weight", {64, 256}, 0.02f, experts);
      add(x + "down_proj.weight", {256, 64}, 0.02f, experts);
    }
  };
  rnd("model.language_model.embed_tokens.weight", {64, 256});
  rnd("model.language_model.hyper_connection_mixer.hc_norm.weight", {1024});
  rnd("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", {32, 1024});
  rnd("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", {1024, 32});
  rnd("lm_head.weight", {64, 256});
  for (uint32_t l = 0; l < kLayers; ++l) {
    layer("model.language_model.layers." + std::to_string(l) + ".", l % 3 == 2);
  }
  rnd("mtp.pre_fc_norm_embedding.weight", {256});
  rnd("mtp.pre_fc_norm_hidden.weight", {1024});
  rnd("mtp.fc_embedding.weight", {256, 256});
  rnd("mtp.fc_hidden.weight", {256, 256});
  layer("mtp.layers.0.", true);
  rnd("mtp.hyper_connection_mixer.hc_norm.weight", {1024});
  rnd("mtp.hyper_connection_mixer.input_mix_weight_down.weight", {32, 1024});
  rnd("mtp.hyper_connection_mixer.input_mix_weight_up.weight", {1024, 32});
  write_safetensors(dir / "model.safetensors", ts);
}

const fs::path& checkpoint() {
  static const fs::path dir = [] {
    const fs::path d = temp_root() / "src";
    write_checkpoint(d, 1u);
    return d;
  }();
  return dir;
}

struct Run {
  int code = -1;
  std::string out;
};

Run run_bin(const std::string& bin, const std::string& args) {
  const std::string cmd = "\"" + bin + "\" " + args + " 2>&1";
  Run r;
  std::FILE* p = ::popen(cmd.c_str(), "r");
  if (!p) return r;
  char buf[4096];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), p)) > 0) r.out.append(buf, n);
  const int st = ::pclose(p);
  r.code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
  return r;
}

Run pack(const std::string& stem, const std::string& extra, const fs::path& src = checkpoint(),
         const std::string& bin = ARCJET_PACK_BIN) {
  return run_bin(bin, "pack \"" + src.string() + "\" -o \"" + (temp_root() / "out").string() +
                          "\" --stem " + stem + kLiveRecipe + extra);
}

fs::path packed(const std::string& stem) { return temp_root() / "out" / (stem + ".arcjet"); }

std::vector<uint8_t> file_bytes(const fs::path& p) {
  std::ifstream is(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>()};
}

std::vector<uint8_t> tensor_bytes(const ArcjetReader& rd, const std::string& name) {
  const auto* t = rd.find_tensor(name);
  if (!t) return {};
  std::vector<uint8_t> b(t->byte_size);
  if (!rd.read_tensor(name, b.data(), b.size()).ok()) b.clear();
  return b;
}

std::string file_sha256(const fs::path& p) {
  const auto b = file_bytes(p);
  arcjet::pack::Sha256 sha;
  sha.update(b.data(), b.size());
  std::string hex;
  char x[3];
  for (uint8_t v : sha.finish()) {
    std::snprintf(x, sizeof(x), "%02x", v);
    hex += x;
  }
  return hex;
}

const fs::path& baseline() {
  static const fs::path p = [] {
    (void)pack("baseline", "");
    return packed("baseline");
  }();
  return p;
}

bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

}  // namespace

ARCJET_TEST(override_specs_parse_and_refuse_protected_tensors) {
  using arcjet::pack::parse_dtype_override;
  for (const char* ok : {"attn_qkv_gate=q6_k", "attn_qkv=w6_zp_g32", "attn_gate=w5_zp_g32",
                         "ssm_out=q5_k", "attn_q.weight=q6_k", "attn_k=w6_zp_g32",
                         "attn_v=w6_zp_g32", "attn_output=q5_k", "ffn_gate_shexp=q5_k",
                         "ffn_up_shexp.weight=q6_k", "ffn_down_shexp=w8",
                         "blk.3.attn_qkv_gate.weight=w8"}) {
    ASSERT_TRUE(parse_dtype_override(ok).ok());
  }
  ASSERT_EQ(parse_dtype_override("ssm_out=q5_k").value().dtype, ArcjetDType::Q5_K_XE);
  ASSERT_EQ(parse_dtype_override("ssm_out=q6_k").value().dtype, ArcjetDType::Q6_K_XE);
  ASSERT_EQ(parse_dtype_override("ssm_out=w8").value().dtype, ArcjetDType::W8_XE);
  for (const char* bad :
       {"", "=q6_k", "attn_q", "attn_q=", "attn_q=q4_k", "attn_q=Q6_K", "indexer.q_proj=q6_k",
        "q=q6_k", "ttn_q=q6_k", "blk..attn_q=q6_k", "blk.x.attn_q=q6_k", "xblk.3.attn_q=q6_k",
        "blk.3.4.attn_q=q6_k", "ffn_down_exps=q6_k", "ssm_beta_alpha=q6_k", "token_embd=q6_k"}) {
    ASSERT_TRUE(!parse_dtype_override(bad).ok());
  }
  // Protected tensors name the reason instead of "unknown".
  const std::map<const char*, const char*> refused = {
      {"hc_attn_up=q6_k", "Hyper-Connection"},       {"blk.3.hc_ffn_down_inject.weight=q5_k", "Hyper-Connection"},
      {"output_hc_down=q6_k", "Hyper-Connection"},   {"output.weight=q6_k", "LM head"},
      {"output=q5_k", "LM head"},                    {"ffn_gate_inp=q6_k", "router"},
      {"blk.1.ffn_gate_inp.weight=q6_k", "router"},  {"ffn_gate_inp_shexp=q6_k", "router"},
      {"ffn_gate_exps=q6_k", "routed expert"}};
  for (const auto& [spec, why] : refused) {
    const auto r = parse_dtype_override(spec);
    ASSERT_TRUE(!r.ok());
    ASSERT_TRUE(contains(r.message(), why));
  }
}

ARCJET_TEST(no_overrides_is_byte_identical_to_the_previous_packer) {
  ASSERT_TRUE(fs::exists(baseline()));
  // Set ARCJET_PACK_BASE_BIN to a packer built before this ticket to compare binaries directly.
  if (const char* base = std::getenv("ARCJET_PACK_BASE_BIN")) {
    ASSERT_EQ(pack("prev", "", checkpoint(), base).code, 0);
    ASSERT_TRUE(file_bytes(packed("prev")) == file_bytes(baseline()));
    ASSERT_EQ(pack("prev_q6", " --profile mixed-w8-q6", checkpoint(), base).code, 0);
    std::printf("[golden] previous packer: live=%s mixed-w8-q6=%s\n",
                file_sha256(packed("prev")).c_str(), file_sha256(packed("prev_q6")).c_str());
  }
  // SHA-256 of the packs the pre-ticket packer (commit a8376d4) writes for this fixture.
  ASSERT_EQ(pack("q6", " --profile mixed-w8-q6").code, 0);
  ASSERT_EQ(file_sha256(baseline()), std::string(kGoldenLive));
  ASSERT_EQ(file_sha256(packed("q6")), std::string(kGoldenMixedQ6));
}

ARCJET_TEST(override_changes_only_its_group_and_matches_direct_quantization) {
  ASSERT_EQ(pack("mix", " --dtype-override attn_qkv_gate=q6_k --dtype-override ssm_out.weight=q5_k "
                        "--dtype-override attn_q=q5_k --dtype-override blk.5.attn_q=w8")
                .code,
            0);
  ArcjetReader base, got;
  ASSERT_TRUE(base.open(baseline().string()).ok());
  ASSERT_TRUE(got.open(packed("mix").string()).ok());
  ASSERT_TRUE(got.verify_payloads(true).ok());
  ASSERT_EQ(base.tensors().size(), got.tensors().size());
  int changed = 0;
  for (const auto& t : base.tensors()) {
    const std::string n = t.name;
    const auto* g = got.find_tensor(n);
    ASSERT_TRUE(g != nullptr);
    const bool mtp = n.rfind("blk.6.", 0) == 0;
    ArcjetDType want = static_cast<ArcjetDType>(t.dtype);
    if (!mtp && contains(n, ".attn_qkv_gate.")) want = ArcjetDType::Q6_K_XE;
    if (!mtp && contains(n, ".ssm_out.")) want = ArcjetDType::Q5_K_XE;
    if (n == "blk.2.attn_q.weight") want = ArcjetDType::Q5_K_XE;  // blk.5 is exempted back to W8
    ASSERT_EQ(static_cast<int>(g->dtype), static_cast<int>(want));
    if (want == static_cast<ArcjetDType>(t.dtype)) {
      ASSERT_TRUE(tensor_bytes(base, n) == tensor_bytes(got, n));
      continue;
    }
    ++changed;
    ASSERT_EQ(g->quant_group_size, 256);
    ASSERT_EQ(g->layout, static_cast<uint16_t>(arcjet::ArcjetLayout::XE_SG8_NIBBLE));
    ASSERT_EQ(g->byte_size, arcjet::pack::xe_packed_matrix_bytes(want, g->shape[0], g->shape[1], 256));
    // The W8 baseline decodes the same source (after head reordering), so both must agree closely.
    std::vector<float> a, b;
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(ArcjetDType::W8_XE, 32, t.shape[0], t.shape[1],
                                                tensor_bytes(base, n).data(), a)
                    .ok());
    ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(want, 256, t.shape[0], t.shape[1],
                                                tensor_bytes(got, n).data(), b)
                    .ok());
    double e = 0, r = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      e += static_cast<double>(a[i] - b[i]) * static_cast<double>(a[i] - b[i]);
      r += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    ASSERT_TRUE(std::sqrt(e / r) < (want == ArcjetDType::Q6_K_XE ? 0.022 : 0.042));
  }
  ASSERT_EQ(changed, 4 + 4 + 1);
}

ARCJET_TEST(bad_overrides_fail_and_write_nothing) {
  for (const char* bad :
       {" --dtype-override attn_q=q4_k", " --dtype-override nope=q6_k", " --dtype-override hc_attn_up=q6_k",
        " --dtype-override output.weight=q6_k", " --dtype-override ffn_gate_inp=q6_k",
        " --dtype-override",
        " --dtype-override blk.99.attn_q=q6_k",  // well-formed, but no such layer
        " --dtype-override blk.0.attn_q=q6_k",   // blk.0 is a DeltaNet layer
        " --dtype-override blk.6.attn_q=q6_k",   // MTP draft layer stays W8
        " --dtype-override attn_q=q6_k --dtype-override attn_q.weight=q5_k"}) {
    const Run r = pack("bad", bad);
    ASSERT_TRUE(r.code != 0);
    ASSERT_TRUE(!fs::exists(packed("bad")));
  }
  // Re-quantizing an already packed (lossy) file is refused.
  const Run r = run_bin(ARCJET_PACK_BIN, "pack \"" + baseline().string() + "\" -o \"" +
                                             (temp_root() / "out").string() +
                                             "\" --stem bad --dtype-override attn_q=q6_k");
  ASSERT_TRUE(r.code != 0);
  ASSERT_TRUE(!fs::exists(packed("bad")));
}

ARCJET_TEST(thread_count_does_not_change_the_pack) {
  ASSERT_EQ(pack("t4", " --threads 4").code, 0);
  ASSERT_TRUE(file_bytes(packed("t4")) == file_bytes(baseline()));
  const std::string ov = " --dtype-override attn_qkv_gate=q5_k";
  ASSERT_EQ(pack("q1", ov).code, 0);
  ASSERT_EQ(pack("q4", ov + " --threads 4").code, 0);
  ASSERT_TRUE(file_bytes(packed("q1")) == file_bytes(packed("q4")));
  ASSERT_TRUE(pack("t0", " --threads 0").code != 0);
}

ARCJET_TEST(reuse_pack_equals_a_full_pack) {
  const std::string reuse = " --reuse-pack \"" + baseline().string() + "\"";
  const std::string ov = " --dtype-override attn_qkv_gate=q6_k --dtype-override ffn_down_shexp=q5_k";
  ASSERT_EQ(pack("full", ov).code, 0);
  const Run r = pack("reused", ov + reuse + " --threads 3");
  ASSERT_EQ(r.code, 0);
  ASSERT_TRUE(contains(r.out, "reused 21 routed expert tensors"));  // 3 per layer, 6 layers + MTP
  ASSERT_TRUE(file_bytes(packed("full")) == file_bytes(packed("reused")));
  ASSERT_EQ(pack("same", reuse).code, 0);
  ASSERT_TRUE(file_bytes(packed("same")) == file_bytes(baseline()));
}

ARCJET_TEST(reuse_pack_refuses_anything_it_cannot_prove) {
  const std::string reuse = " --reuse-pack \"" + baseline().string() + "\"";
  const auto before = file_bytes(baseline());
  // Never overwrite the pack being read.
  ASSERT_TRUE(pack("baseline", reuse).code != 0);
  ASSERT_TRUE(file_bytes(baseline()) == before);
  // Different expert recipe: the encoding differs (symmetric vs asymmetric down).
  Run r = run_bin(ARCJET_PACK_BIN, "pack \"" + checkpoint().string() + "\" -o \"" +
                                       (temp_root() / "out").string() +
                                       "\" --stem refused --profile mixed-w8-w4 --mse-clip --fp16-router"
                                       " --no-engram" + reuse);
  ASSERT_TRUE(r.code != 0);
  ASSERT_TRUE(!fs::exists(packed("refused")));
  // Same shapes and header, different expert weights: caught by re-quantizing sampled experts.
  const fs::path other = temp_root() / "src2";
  write_checkpoint(other, 2u);
  ASSERT_EQ(pack("other", "", other).code, 0);
  r = pack("refused", " --reuse-pack \"" + packed("other").string() + "\"");
  ASSERT_TRUE(r.code != 0);
  ASSERT_TRUE(!fs::exists(packed("refused")));
  ASSERT_TRUE(pack("refused", " --reuse-pack /nonexistent.arcjet").code != 0);
}

ARCJET_TEST(probe_dense_reports_every_group_and_writes_no_file) {
  const fs::path cwd = temp_root() / "probe_src";
  fs::create_directories(cwd);
  for (const char* f : {"config.json", "model.safetensors"}) fs::copy_file(checkpoint() / f, cwd / f);
  const Run r = run_bin(ARCJET_PACK_BIN, "probe-dense \"" + cwd.string() + "\" --threads 3 --per-tensor");
  ASSERT_EQ(r.code, 0);
  std::printf("%s", r.out.c_str());
  for (const char* g : {"attn_qkv_gate", "ssm_out", "attn_q", "attn_output", "ffn_gate_shexp",
                        "ffn_up_shexp", "ffn_down_shexp"}) {
    ASSERT_TRUE(contains(r.out, (std::string("\n") + g + " ").c_str()));
  }
  ASSERT_TRUE(contains(r.out, "blk.5.attn_q.weight"));
  ASSERT_TRUE(!contains(r.out, "blk.6."));  // the MTP draft layer is out of scope
  int files = 0;
  for (const auto& e : fs::directory_iterator(cwd)) files += e.is_regular_file() ? 1 : 0;
  ASSERT_EQ(files, 2);
  ASSERT_TRUE(run_bin(ARCJET_PACK_BIN, "probe-dense /nonexistent").code != 0);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
