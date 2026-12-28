#include "arcjet/checksum.h"
#include "arcjet/format_io.h"
#include "arcjet/packer.h"
#include "roofline.h"
#include "test_harness.h"
#include "weights.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

namespace fs = std::filesystem;

fs::path test_temp_dir(const char* sub) {
  auto dir = fs::temp_directory_path() / "arcjet_t41_tests" / sub;
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

uint64_t align_up_u64(uint64_t v, uint64_t a) {
  return ((v + a - 1ULL) / a) * a;
}

uint64_t w8_bytes(uint64_t N, uint64_t K, uint64_t gs = 32) {
  const uint64_t nb = align_up_u64(N, 8) / 8;
  const uint64_t kp = align_up_u64(K, gs);
  return nb * (kp / 32) * 256 + nb * (kp / gs) * 16;
}

uint64_t w4_bytes(uint64_t N, uint64_t K, uint64_t gs = 32) {
  const uint64_t nb = align_up_u64(N, 8) / 8;
  const uint64_t kp = align_up_u64(K, gs);
  return nb * (kp / 32) * 128 + nb * (kp / gs) * 16;
}

struct SyntheticQwen4Spec {
  arcjet::ArcjetModelConfig cfg{};
  bool include_mtp = true;
  bool locality_flags = false;
  bool reverse_order = false;
  bool include_extra_tie_tensors = false;
  uint8_t payload_seed = 0x11;
  uint8_t lm_head_seed = 0x11;
  uint64_t max_arena_bytes = 64ULL * 1024 * 1024;
  uint64_t ple_dim_override = 64;
  uint64_t idx_heads_override = 4;
};

arcjet::ArcjetModelConfig make_mini_qwen4_config(uint32_t num_layers = 4,
                                                 uint32_t num_experts = 70) {
  arcjet::ArcjetModelConfig cfg{};
  cfg.arch_id = arcjet::Qwen4Config::arch_id;
  cfg.num_hidden_layers = num_layers;
  cfg.hidden_size = 64;
  cfg.vocab_size = 128;
  cfg.rms_norm_eps = 1e-6f;
  cfg.max_position_embeddings = 4096;
  cfg.full_attention_interval = 4;
  cfg.hc_count = 4;
  cfg.hc_lowrank = 32;
  cfg.ple_layer_id = 1;
  cfg.deltanet_num_k_heads = 2;
  cfg.deltanet_head_k_dim = 32;
  cfg.deltanet_num_v_heads = 4;
  cfg.deltanet_head_v_dim = 32;
  cfg.qsa_num_attention_heads = 4;
  cfg.qsa_num_kv_heads = 2;
  cfg.qsa_head_dim = 32;
  cfg.qsa_rotary_dim = 16;
  cfg.qsa_rope_theta = 10000.0f;
  cfg.indexer_budget = 64;
  cfg.indexer_compress_ratio = 4;
  cfg.num_experts = num_experts;
  cfg.num_experts_per_tok = 4;
  cfg.moe_intermediate_size = 32;
  cfg.shared_expert_intermediate_size = 32;
  cfg.mtp_num_hidden_layers = 1;
  return cfg;
}

std::vector<uint8_t> make_payload_bytes(const std::string& name,
                                        uint64_t byte_size,
                                        uint8_t base_seed,
                                        uint8_t lm_head_seed) {
  const uint8_t seed = (name == "output.weight") ? lm_head_seed : base_seed;
  uint32_t h = arcjet::pack::crc32c(name.data(), name.size(), seed);
  std::vector<uint8_t> out(static_cast<size_t>(byte_size));
  for (size_t i = 0; i < out.size(); ++i) {
    h = h * 1664525u + 1013904223u;
    out[i] = static_cast<uint8_t>((h >> 16) ^ (i & 0xFFu) ^ seed);
  }
  return out;
}

void build_synthetic_qwen4_arcjet(const fs::path& out_path, const SyntheticQwen4Spec& spec) {
  const auto& cfg = spec.cfg;
  const uint64_t H = cfg.hidden_size;
  const uint64_t FLAT = static_cast<uint64_t>(cfg.hc_count) * H;
  const uint64_t LR = cfg.hc_lowrank;
  const uint64_t V = cfg.vocab_size;
  const uint64_t E = cfg.num_experts;
  const uint64_t MI = cfg.moe_intermediate_size;
  const uint64_t SI = cfg.shared_expert_intermediate_size;
  const uint64_t PLE_DIM = spec.ple_dim_override;
  const uint64_t IDX_H = spec.idx_heads_override;
  const uint64_t IDX_D = 32;
  const uint64_t CONV_CH =
      2ULL * cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim +
      static_cast<uint64_t>(cfg.deltanet_num_v_heads) * cfg.deltanet_head_v_dim;
  const uint64_t V_DIM =
      static_cast<uint64_t>(cfg.deltanet_num_v_heads) * cfg.deltanet_head_v_dim;

  std::vector<arcjet::pack::PlannedTensorInput> plans;

  auto add_f32_1d = [&](const std::string& nm, uint64_t d0, uint16_t lid, uint8_t gk,
                        uint16_t eo = 0) {
    arcjet::pack::PlannedTensorInput p{};
    p.name = nm;
    p.dtype = arcjet::ArcjetDType::FP32;
    p.layout = arcjet::ArcjetLayout::ROW_MAJOR;
    p.ndim = 1;
    p.shape = {d0, 0, 0, 0};
    p.byte_size = d0 * 4ULL;
    p.layer_idx = lid;
    p.group_kind = gk;
    p.exec_order = eo;
    plans.push_back(p);
  };

  auto add_f32_2d = [&](const std::string& nm, uint64_t r, uint64_t c, uint16_t lid, uint8_t gk,
                        uint16_t eo = 0) {
    arcjet::pack::PlannedTensorInput p{};
    p.name = nm;
    p.dtype = arcjet::ArcjetDType::FP32;
    p.layout = arcjet::ArcjetLayout::ROW_MAJOR;
    p.ndim = 2;
    p.shape = {r, c, 0, 0};
    p.byte_size = r * c * 4ULL;
    p.layer_idx = lid;
    p.group_kind = gk;
    p.exec_order = eo;
    plans.push_back(p);
  };

  auto add_w8_2d = [&](const std::string& nm, uint64_t r, uint64_t c, uint16_t lid, uint8_t gk,
                       uint16_t eo = 0) {
    arcjet::pack::PlannedTensorInput p{};
    p.name = nm;
    p.dtype = arcjet::ArcjetDType::W8_XE;
    p.layout = arcjet::ArcjetLayout::XE_VNNI4;
    p.ndim = 2;
    p.quant_group_size = 32;
    p.shape = {r, c, 0, 0};
    p.byte_size = w8_bytes(r, c, 32);
    p.layer_idx = lid;
    p.group_kind = gk;
    p.exec_order = eo;
    plans.push_back(p);
  };

  auto add_w4_3d = [&](const std::string& nm, uint64_t e, uint64_t r, uint64_t c, uint16_t lid,
                       uint8_t gk, uint16_t eo, uint32_t ig) {
    arcjet::pack::PlannedTensorInput p{};
    p.name = nm;
    p.dtype = arcjet::ArcjetDType::W4_XE;
    p.layout = arcjet::ArcjetLayout::XE_SG8_NIBBLE;
    p.ndim = 3;
    p.quant_group_size = 32;
    p.shape = {e, r, c, 0};
    p.byte_size = e * w4_bytes(r, c, 32);
    p.layer_idx = lid;
    p.group_kind = gk;
    p.exec_order = eo;
    p.interleave_group = spec.locality_flags ? ig : 0u;
    plans.push_back(p);
  };

  // Globals (Arena 0)
  add_w8_2d("token_embd.weight", V, H, 0, 0, 0);
  add_f32_1d("output_hc_norm.weight", FLAT, 0, 0, 10);
  add_w8_2d("output_hc_down.weight", LR, FLAT, 0, 0, 11);
  add_w8_2d("output_hc_up.weight", FLAT, LR, 0, 0, 12);
  add_w8_2d("output.weight", V, H, 0, 0, 20);

  if (spec.include_extra_tie_tensors) {
    // Two global auxiliary tensors sharing (group_kind=0, layer_idx=0, exec_order=30) with
    // distinct byte sizes so registration order changes arena offsets without name tie-breaking!
    add_w8_2d("global_extra_a.weight", 8, 32, 0, 0, 30);
    add_w8_2d("global_extra_b.weight", 16, 32, 0, 0, 30);
  }

  auto add_hc = [&](const std::string& pfx, uint16_t lid, uint8_t gk, uint16_t base_eo) {
    add_f32_1d(pfx + "_norm.weight", FLAT, lid, gk, base_eo);
    add_w8_2d(pfx + "_down_inject.weight", LR + cfg.hc_count, FLAT, lid, gk, base_eo + 1);
    add_w8_2d(pfx + "_up.weight", FLAT, LR, lid, gk, base_eo + 3);
  };

  auto add_qsa = [&](const std::string& pfx, uint16_t lid, uint8_t gk) {
    add_w8_2d(pfx + "attn_q.weight", cfg.qsa_num_attention_heads * cfg.qsa_head_dim * 2ULL, H, lid,
              gk, 40);
    add_w8_2d(pfx + "attn_k.weight", cfg.qsa_num_kv_heads * cfg.qsa_head_dim, H, lid, gk, 41);
    add_w8_2d(pfx + "attn_v.weight", cfg.qsa_num_kv_heads * cfg.qsa_head_dim, H, lid, gk, 42);
    add_f32_1d(pfx + "attn_q_norm.weight", cfg.qsa_head_dim, lid, gk, 43);
    add_f32_1d(pfx + "attn_k_norm.weight", cfg.qsa_head_dim, lid, gk, 44);
    add_w8_2d(pfx + "indexer.q_proj.weight", IDX_H * IDX_D, H, lid, gk, 45);
    add_w8_2d(pfx + "indexer.k_proj.weight", IDX_D, H, lid, gk, 46);
    add_f32_1d(pfx + "indexer.q_norm.weight", IDX_D, lid, gk, 47);
    add_f32_1d(pfx + "indexer.k_norm.weight", IDX_D, lid, gk, 48);
    add_w8_2d(pfx + "attn_output.weight", H, cfg.qsa_num_attention_heads * cfg.qsa_head_dim, lid,
              gk, 49);
  };

  auto add_moe = [&](const std::string& pfx, uint16_t lid, uint8_t dense_gk, uint8_t moe_gk) {
    add_w8_2d(pfx + "ffn_gate_inp.weight", E, H, lid, dense_gk, 60);
    add_f32_1d(pfx + "ffn_gate_inp_shexp.weight", H, lid, dense_gk, 61);
    add_w8_2d(pfx + "ffn_gate_shexp.weight", SI, H, lid, dense_gk, 62);
    add_w8_2d(pfx + "ffn_up_shexp.weight", SI, H, lid, dense_gk, 63);
    add_w8_2d(pfx + "ffn_down_shexp.weight", H, SI, lid, dense_gk, 64);

    const uint8_t egk = spec.locality_flags ? moe_gk : dense_gk;
    const uint32_t ig = lid + 1u;
    add_w4_3d(pfx + "ffn_gate_exps.weight", E, MI, H, lid, egk, 100, ig);
    add_w4_3d(pfx + "ffn_up_exps.weight", E, MI, H, lid, egk, 101, ig);
    // Intentionally use W8_XE on down_exps in mixed-size check? Keep W4_XE with [H, MI] (distinct dims!)
    add_w4_3d(pfx + "ffn_down_exps.weight", E, H, MI, lid, egk, 102, ig);
  };

  for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const uint16_t lid = static_cast<uint16_t>(l);
    const std::string pfx = "blk." + std::to_string(l) + ".";
    add_hc(pfx + "hc_attn", lid, 1, 10);

    if (l == cfg.ple_layer_id) {
      add_f32_1d(pfx + "ple_norm_key.weight", FLAT, lid, 1, 20);
      add_f32_1d(pfx + "ple_norm_query.weight", FLAT, lid, 1, 21);
      add_f32_1d(pfx + "ple_norm_conv.weight", FLAT, lid, 1, 22);
      add_f32_2d(pfx + "ple_conv1d.weight", FLAT, 4, lid, 1, 23);
      add_w8_2d(pfx + "ple_key.weight", FLAT, PLE_DIM, lid, 1, 24);
      add_w8_2d(pfx + "ple_value.weight", H, PLE_DIM, lid, 1, 25);
    }

    const bool is_qsa =
        ((l % cfg.full_attention_interval) == (cfg.full_attention_interval - 1u));
    if (is_qsa) {
      add_qsa(pfx, lid, 1);
    } else {
      add_w8_2d(pfx + "attn_qkv_gate.weight", CONV_CH + V_DIM, H, lid, 1, 30);
      add_w8_2d(pfx + "ssm_beta_alpha.weight", 2ULL * cfg.deltanet_num_v_heads, H, lid, 1, 32);
      add_f32_1d(pfx + "ssm_dt.bias", cfg.deltanet_num_v_heads, lid, 1, 34);
      add_f32_1d(pfx + "ssm_a", cfg.deltanet_num_v_heads, lid, 1, 35);
      add_f32_2d(pfx + "ssm_conv1d.weight", CONV_CH, 4, lid, 1, 36);
      add_f32_1d(pfx + "ssm_norm.weight", cfg.deltanet_head_v_dim, lid, 1, 37);
      add_w8_2d(pfx + "ssm_out.weight", H, V_DIM, lid, 1, 38);
    }

    add_hc(pfx + "hc_ffn", lid, 1, 50);
    add_moe(pfx, lid, 1, 2);
  }

  if (spec.include_mtp) {
    const uint16_t mlid = static_cast<uint16_t>(cfg.num_hidden_layers);
    const std::string mpfx = "blk." + std::to_string(mlid) + ".";
    const uint8_t mgk = spec.locality_flags ? 3 : 2;
    add_f32_1d(mpfx + "nextn.enorm.weight", H, mlid, mgk, 1);
    add_f32_1d(mpfx + "nextn.hnorm.weight", FLAT, mlid, mgk, 2);
    add_w8_2d(mpfx + "nextn.eh_proj.weight", H, 2ULL * H, mlid, mgk, 3);
    add_hc(mpfx + "hc_attn", mlid, mgk, 10);
    add_qsa(mpfx, mlid, mgk);
    add_hc(mpfx + "hc_ffn", mlid, mgk, 50);
    add_moe(mpfx, mlid, mgk, mgk);
    add_f32_1d(mpfx + "nextn.hc_head_norm.weight", FLAT, mlid, mgk, 70);
    add_w8_2d(mpfx + "nextn.hc_head_down.weight", LR, FLAT, mlid, mgk, 71);
    add_w8_2d(mpfx + "nextn.hc_head_up.weight", FLAT, LR, mlid, mgk, 72);
  }

  if (spec.reverse_order) {
    std::reverse(plans.begin(), plans.end());
  }

  uint32_t flags = spec.include_mtp ? arcjet::header_flags::kHasMtp : 0u;
  if (spec.locality_flags) {
    flags |= arcjet::header_flags::kLocalityOrdered | arcjet::header_flags::kMoeExpertInterleaved;
  }

  std::array<uint8_t, 32> src_sha{};
  src_sha[0] = spec.payload_seed;

  arcjet::pack::ArcjetWriter writer(spec.max_arena_bytes);
  ASSERT_TRUE(writer.open(out_path.string(), cfg, flags, src_sha).ok());

  std::vector<uint32_t> tids;
  tids.reserve(plans.size());
  for (const auto& p : plans) {
    auto tr = writer.add_tensor_plan(p);
    ASSERT_TRUE(tr.ok());
    tids.push_back(tr.value());
  }
  ASSERT_TRUE(writer.begin_arenas().ok());

  for (size_t i = 0; i < plans.size(); ++i) {
    const auto data = make_payload_bytes(plans[i].name, plans[i].byte_size, spec.payload_seed,
                                         spec.lm_head_seed);
    ASSERT_TRUE(writer.write_tensor(tids[i], data.data(), data.size()).ok());
  }
  ASSERT_TRUE(writer.finalize().ok());
}

}  // namespace

ARCJET_TEST(pack_from_arcjet_deterministic_layout_and_sequential_batch_repack) {
  const auto dir = test_temp_dir("repack_deterministic");
  const auto src_a = dir / "legacy_a.arcjet";
  const auto src_b = dir / "legacy_b.arcjet";

  SyntheticQwen4Spec spec_a{};
  spec_a.cfg = make_mini_qwen4_config(4, 70);  // E=70 exercises B=32 + 32 + 6 expert batches!
  spec_a.include_mtp = true;
  spec_a.locality_flags = false;
  spec_a.reverse_order = false;
  spec_a.include_extra_tie_tensors = true;
  spec_a.payload_seed = 0x11;
  spec_a.lm_head_seed = 0x11;
  spec_a.max_arena_bytes = 2ULL * 1024 * 1024;  // Force multi-arena splitting across layers

  SyntheticQwen4Spec spec_b = spec_a;
  spec_b.reverse_order = true;  // Shuffled source registration order!
  spec_b.payload_seed = 0x77;   // Distinct model weights (e.g. abliterated variant)
  spec_b.lm_head_seed = 0x88;

  build_synthetic_qwen4_arcjet(src_a, spec_a);
  build_synthetic_qwen4_arcjet(src_b, spec_b);

  arcjet::pack::PackOptions opts_a{};
  opts_a.input_path = src_a.string();
  opts_a.output_dir = (dir / "out").string();
  opts_a.output_stem = "repacked_a";
  opts_a.max_arena_bytes = spec_a.max_arena_bytes;
  opts_a.pack_engram = false;
  opts_a.verify_after_pack = true;

  arcjet::pack::PackOptions opts_b = opts_a;
  opts_b.input_path = src_b.string();
  opts_b.output_stem = "repacked_b";

  std::ostringstream log_a, log_b;
  const auto rep_a = arcjet::pack::pack_checkpoint(opts_a, log_a);
  const auto rep_b = arcjet::pack::pack_checkpoint(opts_b, log_b);
  ASSERT_TRUE(rep_a.ok());
  ASSERT_TRUE(rep_b.ok());

  arcjet::pack::ArcjetReader ra, rb, orig_a, orig_b;
  ASSERT_TRUE(ra.open(rep_a.value().arcjet_path).ok());
  ASSERT_TRUE(rb.open(rep_b.value().arcjet_path).ok());
  ASSERT_TRUE(orig_a.open(src_a.string()).ok());
  ASSERT_TRUE(orig_b.open(src_b.string()).ok());
  ASSERT_TRUE(ra.verify_payloads(true).ok());
  ASSERT_TRUE(rb.verify_payloads(true).ok());

  // Arena counts, file_offsets, byte_sizes, and layer spans must match 100% deterministically.
  ASSERT_EQ(ra.arenas().size(), rb.arenas().size());
  for (size_t i = 0; i < ra.arenas().size(); ++i) {
    ASSERT_EQ(ra.arenas()[i].file_offset, rb.arenas()[i].file_offset);
    ASSERT_EQ(ra.arenas()[i].byte_size, rb.arenas()[i].byte_size);
    ASSERT_EQ(ra.arenas()[i].layer_start, rb.arenas()[i].layer_start);
    ASSERT_EQ(ra.arenas()[i].layer_end, rb.arenas()[i].layer_end);
  }

  // Every tensor in directory order AND by name must have identical arena_id, arena_offset, shape!
  ASSERT_EQ(ra.tensors().size(), rb.tensors().size());
  for (size_t i = 0; i < ra.tensors().size(); ++i) {
    const auto& ta = ra.tensors()[i];
    const auto& tb = rb.tensors()[i];
    ASSERT_EQ(std::string(ta.name), std::string(tb.name));
    ASSERT_EQ(ta.arena_id, tb.arena_id);
    ASSERT_EQ(ta.arena_offset, tb.arena_offset);
    ASSERT_EQ(ta.byte_size, tb.byte_size);
    ASSERT_EQ(ta.dtype, tb.dtype);
    ASSERT_EQ(ta.layout, tb.layout);
    for (int d = 0; d < 4; ++d) {
      ASSERT_EQ(ta.shape[d], tb.shape[d]);
    }

    // Verify lossless logical payload preservation for every tensor (including all 70 experts!)
    std::vector<uint8_t> got_a(static_cast<size_t>(ta.byte_size));
    std::vector<uint8_t> exp_a(static_cast<size_t>(ta.byte_size));
    ASSERT_TRUE(ra.read_tensor(ta.name, got_a.data(), got_a.size()).ok());
    ASSERT_TRUE(orig_a.read_tensor(ta.name, exp_a.data(), exp_a.size()).ok());
    ASSERT_TRUE(got_a == exp_a);

    std::vector<uint8_t> got_b(static_cast<size_t>(tb.byte_size));
    std::vector<uint8_t> exp_b(static_cast<size_t>(tb.byte_size));
    ASSERT_TRUE(rb.read_tensor(tb.name, got_b.data(), got_b.size()).ok());
    ASSERT_TRUE(orig_b.read_tensor(tb.name, exp_b.data(), exp_b.size()).ok());
    ASSERT_TRUE(got_b == exp_b);
  }
}

namespace {

struct EnvGuard {
  std::string key;
  bool had_old = false;
  std::string old_val;

  EnvGuard(const char* k, const char* v) : key(k) {
    if (const char* cur = std::getenv(k)) {
      had_old = true;
      old_val = cur;
    }
    if (v) {
      ::setenv(k, v, 1);
    } else {
      ::unsetenv(k);
    }
  }

  ~EnvGuard() {
    if (had_old) {
      ::setenv(key.c_str(), old_val.c_str(), 1);
    } else {
      ::unsetenv(key.c_str());
    }
  }
};

class MockWeightArenaBackend : public arcjet::models::qwen4::WeightArenaBackend {
 public:
  struct AllocRecord {
    void* base = nullptr;
    uint64_t size = 0;
    arcjet::runtime::ArenaPageInfo info{};
  };

  ~MockWeightArenaBackend() override {
    for (auto& kv : allocs_) {
      std::free(kv.first);
    }
    allocs_.clear();
  }

  arcjet::Result<void> check_host_headroom(uint64_t total_additional_bytes) const override {
    ++headroom_calls;
    last_headroom_bytes = total_additional_bytes;
    if (headroom_fail_exact != 0ULL && total_additional_bytes == headroom_fail_exact) {
      return arcjet::Result<void>::Err(arcjet::ErrorCode::OUT_OF_MEMORY,
                                       "injected host-RAM headroom refusal");
    }
    return arcjet::Result<void>::Ok();
  }

  uint64_t query_largest_device_page_size(uint64_t byte_size) const noexcept override {
    return (byte_size >= arcjet::runtime::kGpuPageSize2M) ? arcjet::runtime::kGpuPageSize2M
                                                          : arcjet::runtime::kGpuPageSize64K;
  }

  arcjet::Result<void*> alloc_device_arena(uint64_t byte_size, bool zero_fill) override {
    if (byte_size == 0 || byte_size > arcjet::kArcjetMaxArenaBytes) {
      return arcjet::Result<void*>::Err(arcjet::ErrorCode::INVALID_ARGUMENT, "invalid arena size");
    }
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, 4096, static_cast<size_t>(byte_size)) != 0 || !ptr) {
      return arcjet::Result<void*>::Err(arcjet::ErrorCode::OUT_OF_MEMORY, "posix_memalign failed");
    }
    // Poison with 0xCD when zero_fill == false so any unpopulated byte or tail is immediately caught!
    std::memset(ptr, zero_fill ? 0x00 : 0xCD, static_cast<size_t>(byte_size));

    std::lock_guard<std::mutex> lk(mu_);
    ++alloc_calls;
    if (zero_fill) {
      ++zero_fill_true_calls;
    } else {
      ++zero_fill_false_calls;
    }
    AllocRecord rec{};
    rec.base = ptr;
    rec.size = byte_size;
    rec.info.base_ptr = ptr;
    rec.info.requested_bytes = byte_size;
    rec.info.mapped_bytes = byte_size;
    rec.info.page_size_bytes = query_largest_device_page_size(byte_size);
    rec.info.resident = true;
    rec.info.prefaulted = zero_fill;
    allocs_[ptr] = rec;
    ordered_arenas.push_back(ptr);
    return arcjet::Result<void*>::Ok(ptr);
  }

  void free_device_arena(void* ptr) noexcept override {
    if (!ptr) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = allocs_.find(ptr);
    if (it != allocs_.end()) {
      ++free_calls;
      std::free(it->first);
      allocs_.erase(it);
      ordered_arenas.erase(std::remove(ordered_arenas.begin(), ordered_arenas.end(), ptr),
                           ordered_arenas.end());
    }
  }

  arcjet::Result<void> upload_to_device(void* dst_dev,
                                        const void* src_host,
                                        size_t bytes) override {
    const int prev = active_uploads_.fetch_add(1, std::memory_order_acq_rel);
    if (prev != 0) {
      saw_concurrent_upload.store(true, std::memory_order_release);
    }
    struct Guard {
      std::atomic<int>& c;
      ~Guard() { c.fetch_sub(1, std::memory_order_acq_rel); }
    } guard{active_uploads_};

    if ((reinterpret_cast<uintptr_t>(src_host) % 4096u) != 0u) {
      saw_unaligned_src_host.store(true, std::memory_order_release);
    }

    uint64_t call_no = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      call_no = ++upload_calls;
      if (fail_on_upload_call > 0 && call_no == fail_on_upload_call) {
        return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR,
                                         "injected DMA upload error");
      }
      if (!range_valid_locked(dst_dev, bytes)) {
        saw_oob_write.store(true, std::memory_order_release);
        return arcjet::Result<void>::Err(arcjet::ErrorCode::INTERNAL_ERROR,
                                         "upload_to_device out of arena bounds");
      }
    }

    if (simulate_dma_delay_us > 0 && call_no <= 6) {
      std::this_thread::sleep_for(std::chrono::microseconds(simulate_dma_delay_us));
    }
    if (bytes > 0) {
      std::memcpy(dst_dev, src_host, bytes);
    }
    return arcjet::Result<void>::Ok();
  }

  arcjet::Result<void> zero_device(void* dst_dev, size_t bytes) override {
    std::lock_guard<std::mutex> lk(mu_);
    ++zero_calls;
    if (!range_valid_locked(dst_dev, bytes)) {
      saw_oob_write.store(true, std::memory_order_release);
      return arcjet::Result<void>::Err(arcjet::ErrorCode::INTERNAL_ERROR,
                                       "zero_device out of arena bounds");
    }
    if (bytes > 0) {
      std::memset(dst_dev, 0, bytes);
    }
    return arcjet::Result<void>::Ok();
  }

  void record_arena_upload_complete(void* ptr) noexcept override {
    std::lock_guard<std::mutex> lk(mu_);
    if (allocs_.find(ptr) != allocs_.end()) {
      ++upload_complete_calls;
    }
  }

  const arcjet::runtime::ArenaPageInfo* get_arena_info(const void* ptr) const noexcept override {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = allocs_.find(const_cast<void*>(ptr));
    if (it == allocs_.end()) return nullptr;
    return &it->second.info;
  }

  size_t live_arena_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return allocs_.size();
  }

  uint64_t arena_size(const void* ptr) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = allocs_.find(const_cast<void*>(ptr));
    return (it != allocs_.end()) ? it->second.size : 0ULL;
  }

  mutable uint64_t headroom_calls = 0;
  mutable uint64_t last_headroom_bytes = 0;
  mutable uint64_t headroom_fail_exact = 0;  // v1.6 T07: refuse one exact headroom request
  uint64_t alloc_calls = 0;
  uint64_t free_calls = 0;
  uint64_t zero_fill_true_calls = 0;
  uint64_t zero_fill_false_calls = 0;
  uint64_t upload_calls = 0;
  uint64_t zero_calls = 0;
  uint64_t upload_complete_calls = 0;
  uint64_t fail_on_upload_call = 0;
  uint32_t simulate_dma_delay_us = 0;
  std::atomic<bool> saw_concurrent_upload{false};
  std::atomic<bool> saw_unaligned_src_host{false};
  std::atomic<bool> saw_oob_write{false};
  std::vector<void*> ordered_arenas;

 private:
  bool range_valid_locked(const void* dst, size_t bytes) const noexcept {
    const auto addr = reinterpret_cast<uintptr_t>(dst);
    for (const auto& kv : allocs_) {
      const auto base = reinterpret_cast<uintptr_t>(kv.first);
      const auto end = base + static_cast<uintptr_t>(kv.second.size);
      if (addr >= base && bytes <= static_cast<size_t>(end - addr)) {
        return true;
      }
    }
    return false;
  }

  mutable std::mutex mu_;
  std::unordered_map<void*, AllocRecord> allocs_;
  std::atomic<int> active_uploads_{0};
};

}  // namespace

ARCJET_TEST(qwen4_weights_parallel_ring_wraparound_64b_tail_and_zero_host_handoff) {
  EnvGuard g_threads("ARCJET_WEIGHT_IO_THREADS", "4");
  EnvGuard g_direct("ARCJET_WEIGHTS_DIRECT_IO", "1");
  // v1.6 T07: HI6 Screened LM Head arena is default ON; disable it here so this test isolates the
  // pack-file arena layout and its strict arena-count/zero-fill invariants.
  EnvGuard g_hi6("ARCJET_LM_HEAD_HI6", "0");

  const auto dir = test_temp_dir("parallel_ring_tail");
  const auto pack_path = dir / "path_a_ring.arcjet";

  // Dimension the model so Arena 0 is > 34 MiB (9+ x 4 MiB chunks -> full 8-slot ring wraparound!)
  // AND ends with a non-4096-aligned 64B tail (`byte_size % 4096 != 0 && byte_size % 64 == 0`)!
  SyntheticQwen4Spec spec{};
  spec.cfg = make_mini_qwen4_config(4, 16);
  spec.cfg.hidden_size = 256;
  spec.cfg.vocab_size = 66568;  // token_embd + output ~ 36.2 MiB + output_hc_norm (1024*4 = 4096) + down/up!
  spec.locality_flags = true;
  spec.include_mtp = true;
  spec.payload_seed = 0x3A;
  spec.lm_head_seed = 0x5C;
  spec.max_arena_bytes = 64ULL * 1024 * 1024;
  build_synthetic_qwen4_arcjet(pack_path, spec);

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(pack_path.string()).ok());

  // Confirm at least one arena exceeds 32 MiB (8 x 4 MiB ring wraparound) AND at least one arena
  // has a non-4096-aligned 64B tail (`(byte_size % 4096) != 0`).
  bool saw_ring_wrap_arena = false;
  bool saw_non_4k_tail_arena = false;
  for (const auto& ad : rd.arenas()) {
    ASSERT_EQ(ad.byte_size % 64ULL, 0ULL);
    if (ad.byte_size > 33ULL * 1024 * 1024) saw_ring_wrap_arena = true;
    if ((ad.byte_size % 4096ULL) != 0ULL) saw_non_4k_tail_arena = true;
  }
  ASSERT_TRUE(saw_ring_wrap_arena);
  ASSERT_TRUE(saw_non_4k_tail_arena);

  MockWeightArenaBackend backend;
  backend.simulate_dma_delay_us = 150;  // Force 4 producer threads to race ahead of consumer!

  arcjet::models::qwen4::Qwen4Weights w;
  ASSERT_TRUE(!w.is_loaded());
  auto lr = w.load(pack_path.string(), &backend, /*load_mtp=*/true);
  ASSERT_TRUE(lr.ok());
  ASSERT_TRUE(w.is_loaded());

  // Strict invariants:
  ASSERT_TRUE(!backend.saw_concurrent_upload.load());
  ASSERT_TRUE(!backend.saw_unaligned_src_host.load());
  ASSERT_TRUE(!backend.saw_oob_write.load());
  ASSERT_EQ(backend.zero_fill_true_calls, 0ULL);
  ASSERT_EQ(backend.zero_fill_false_calls, static_cast<uint64_t>(rd.arenas().size()));
  ASSERT_EQ(backend.alloc_calls, static_cast<uint64_t>(rd.arenas().size()));
  ASSERT_EQ(backend.free_calls, 0ULL);
  ASSERT_EQ(w.arena_telemetry().io_worker_threads, 4u);
  ASSERT_TRUE(!w.arena_telemetry().loaded_in_place);
  ASSERT_TRUE(w.arena_telemetry().load_wall_ms >= 0.0);

  // Every single byte [0, ad.byte_size) across all arenas (including 64B tails!) must match file
  // bit-for-bit with zero 0xCD poison bytes remaining!
  std::ifstream ifs(pack_path, std::ios::binary);
  ASSERT_TRUE(ifs.is_open());
  ASSERT_EQ(backend.ordered_arenas.size(), rd.arenas().size());
  for (size_t i = 0; i < rd.arenas().size(); ++i) {
    const auto& ad = rd.arenas()[i];
    std::vector<uint8_t> expected(static_cast<size_t>(ad.byte_size));
    ifs.seekg(static_cast<std::streamoff>(ad.file_offset));
    ifs.read(reinterpret_cast<char*>(expected.data()),
             static_cast<std::streamsize>(expected.size()));
    ASSERT_TRUE(ifs.good());

    const auto* got = static_cast<const uint8_t*>(backend.ordered_arenas[i]);
    ASSERT_EQ(std::memcmp(got, expected.data(), expected.size()), 0);
  }
}

ARCJET_TEST(qwen4_weights_path_b_gap_zeroing_and_inplace_reload_matrix) {
  EnvGuard g_threads("ARCJET_WEIGHT_IO_THREADS", "4");
  EnvGuard g_loc("ARCJET_ARENA_LOCALITY", "1");
  // v1.6 T07: keep the HI6 sidecar arena out of the legacy pack-arena byte-for-byte comparison.
  EnvGuard g_hi6("ARCJET_LM_HEAD_HI6", "0");

  const auto dir = test_temp_dir("inplace_reload_matrix");
  const auto legacy_a = dir / "legacy_a.arcjet";
  const auto legacy_b = dir / "legacy_b.arcjet";
  const auto legacy_c = dir / "legacy_c.arcjet";

  // Model A: legacy container (triggers Path B load-time locality repack + gap zeroing)
  SyntheticQwen4Spec spec_a{};
  spec_a.cfg = make_mini_qwen4_config(4, 36);
  // vocab_size=35 + hidden_size=64 + FP32 norms creates non-256B-multiple FP32 norms before 256B W8_XE
  // matrices AND non-4096B arena sizes so both intra-arena gaps and 64B arena tails exist!
  spec_a.cfg.vocab_size = 136;
  spec_a.include_mtp = true;
  spec_a.locality_flags = false;
  spec_a.reverse_order = false;
  spec_a.include_extra_tie_tensors = true;
  spec_a.payload_seed = 0x21;
  spec_a.lm_head_seed = 0x21;
  spec_a.max_arena_bytes = 2ULL * 1024 * 1024;
  build_synthetic_qwen4_arcjet(legacy_a, spec_a);

  // Model B: different backbone + DIFFERENT lm_head, reversed source tensor order
  SyntheticQwen4Spec spec_b = spec_a;
  spec_b.reverse_order = true;
  spec_b.payload_seed = 0x62;
  spec_b.lm_head_seed = 0x99;
  build_synthetic_qwen4_arcjet(legacy_b, spec_b);

  // Model C: different backbone + SAME lm_head as Model B (legacy Path B container)
  SyntheticQwen4Spec spec_c = spec_a;
  spec_c.reverse_order = true;
  spec_c.payload_seed = 0xB4;
  spec_c.lm_head_seed = 0x99;
  build_synthetic_qwen4_arcjet(legacy_c, spec_c);

  // Repack A and B offline into Path A locality containers
  std::ostringstream log_ss;
  arcjet::pack::PackOptions popts{};
  popts.input_path = legacy_a.string();
  popts.output_dir = (dir / "repacked").string();
  popts.output_stem = "repacked_a";
  popts.max_arena_bytes = spec_a.max_arena_bytes;
  popts.pack_engram = false;
  auto pr_a = arcjet::pack::pack_checkpoint(popts, log_ss);
  ASSERT_TRUE(pr_a.ok());

  popts.input_path = legacy_b.string();
  popts.output_stem = "repacked_b";
  auto pr_b = arcjet::pack::pack_checkpoint(popts, log_ss);
  ASSERT_TRUE(pr_b.ok());

  MockWeightArenaBackend backend;
  arcjet::models::qwen4::Qwen4Weights w;

  // 1. Initial load from legacy_a (Path B):
  ASSERT_TRUE(w.load(legacy_a.string(), &backend, /*load_mtp=*/true).ok());
  ASSERT_TRUE(w.is_loaded());
  ASSERT_EQ(backend.zero_fill_true_calls, 0ULL);
  ASSERT_TRUE(backend.zero_fill_false_calls > 0ULL);
  ASSERT_TRUE(!backend.saw_oob_write.load());

  // Because Path B must produce the EXACT same byte layout in memory as offline repack (`repacked_a`),
  // every byte [0, ad.byte_size) of every arena in `backend` must equal `repacked_a` (proving zero
  // uninitialized 0xCD poison bytes in alignment gaps or tails!).
  {
    arcjet::pack::ArcjetReader rd_rep_a;
    ASSERT_TRUE(rd_rep_a.open(pr_a.value().arcjet_path).ok());
    ASSERT_EQ(backend.ordered_arenas.size(), rd_rep_a.arenas().size());
    std::ifstream ifs(pr_a.value().arcjet_path, std::ios::binary);
    for (size_t i = 0; i < rd_rep_a.arenas().size(); ++i) {
      const auto& ad = rd_rep_a.arenas()[i];
      ASSERT_EQ(backend.arena_size(backend.ordered_arenas[i]), ad.byte_size);
      std::vector<uint8_t> expected(static_cast<size_t>(ad.byte_size));
      ifs.seekg(static_cast<std::streamoff>(ad.file_offset));
      ifs.read(reinterpret_cast<char*>(expected.data()),
               static_cast<std::streamsize>(expected.size()));
      ASSERT_EQ(std::memcmp(backend.ordered_arenas[i], expected.data(), expected.size()), 0);
    }
  }

  const void* orig_tok_ptr = w.tok_embd().data;
  const void* orig_lm_ptr = w.lm_head().data;
  const void* orig_l0_gate_ptr = w.layers()[0].moe.w_exp_gate.data;
  const void* orig_mtp_q_ptr = w.mtp().qsa.wq.data;
  const uint64_t allocs_after_load = backend.alloc_calls;
  const uint64_t headroom_after_load = backend.headroom_calls;

  // 2. Reload in-place: Path B (legacy_a) -> Path A (repacked_a, identical weights & lm_head)
  ASSERT_TRUE(w.can_reload_in_place(pr_a.value().arcjet_path, /*load_mtp=*/true).ok());
  auto rep1 = w.reload_in_place(pr_a.value().arcjet_path, /*load_mtp=*/true);
  ASSERT_TRUE(rep1.ok());
  ASSERT_EQ(backend.alloc_calls, allocs_after_load);
  ASSERT_EQ(backend.free_calls, 0ULL);
  ASSERT_EQ(backend.headroom_calls, headroom_after_load);
  ASSERT_TRUE(rep1.value().tensor_views_identical);
  ASSERT_TRUE(!rep1.value().lm_head_changed);
  ASSERT_EQ(rep1.value().bytes_streamed, w.total_weight_bytes());
  ASSERT_TRUE(w.arena_telemetry().loaded_in_place);
  ASSERT_TRUE(arcjet::models::qwen4::Qwen4Weights::last_loaded_arena_telemetry().loaded_in_place);

  // 3. Reload in-place: Path A (repacked_a) -> Path A (repacked_b, changed backbone + changed lm_head)
  ASSERT_TRUE(w.can_reload_in_place(pr_b.value().arcjet_path, /*load_mtp=*/true).ok());
  auto rep2 = w.reload_in_place(pr_b.value().arcjet_path, /*load_mtp=*/true);
  ASSERT_TRUE(rep2.ok());
  ASSERT_EQ(backend.alloc_calls, allocs_after_load);
  ASSERT_EQ(backend.free_calls, 0ULL);
  ASSERT_EQ(backend.headroom_calls, headroom_after_load);
  ASSERT_TRUE(rep2.value().tensor_views_identical);
  ASSERT_TRUE(rep2.value().lm_head_changed);
  ASSERT_EQ(w.tok_embd().data, orig_tok_ptr);
  ASSERT_EQ(w.lm_head().data, orig_lm_ptr);
  ASSERT_EQ(w.layers()[0].moe.w_exp_gate.data, orig_l0_gate_ptr);
  ASSERT_EQ(w.mtp().qsa.wq.data, orig_mtp_q_ptr);

  // Verify live device memory now matches repacked_b bit-for-bit!
  {
    arcjet::pack::ArcjetReader rd_rep_b;
    ASSERT_TRUE(rd_rep_b.open(pr_b.value().arcjet_path).ok());
    std::ifstream ifs(pr_b.value().arcjet_path, std::ios::binary);
    for (size_t i = 0; i < rd_rep_b.arenas().size(); ++i) {
      const auto& ad = rd_rep_b.arenas()[i];
      std::vector<uint8_t> expected(static_cast<size_t>(ad.byte_size));
      ifs.seekg(static_cast<std::streamoff>(ad.file_offset));
      ifs.read(reinterpret_cast<char*>(expected.data()),
               static_cast<std::streamsize>(expected.size()));
      ASSERT_EQ(std::memcmp(backend.ordered_arenas[i], expected.data(), expected.size()), 0);
    }
  }

  // 4. Reload in-place: Path A (repacked_b) -> Path B (legacy_c, changed backbone, SAME lm_head)
  ASSERT_TRUE(w.can_reload_in_place(legacy_c.string(), /*load_mtp=*/true).ok());
  auto rep3 = w.reload_in_place(legacy_c.string(), /*load_mtp=*/true);
  ASSERT_TRUE(rep3.ok());
  ASSERT_EQ(backend.alloc_calls, allocs_after_load);
  ASSERT_EQ(backend.free_calls, 0ULL);
  ASSERT_EQ(backend.headroom_calls, headroom_after_load);
  ASSERT_TRUE(rep3.value().tensor_views_identical);
  ASSERT_TRUE(!rep3.value().lm_head_changed);

  const auto exp_c_tok =
      make_payload_bytes("token_embd.weight", w8_bytes(spec_c.cfg.vocab_size, spec_c.cfg.hidden_size),
                         spec_c.payload_seed, spec_c.lm_head_seed);
  ASSERT_EQ(std::memcmp(w.tok_embd().data, exp_c_tok.data(), exp_c_tok.size()), 0);
}

ARCJET_TEST(qwen4_weights_can_reload_in_place_rejects_mismatches_and_handles_midstream_error) {
  const auto dir = test_temp_dir("reload_reject_and_error");
  const auto base_pack = dir / "base.arcjet";
  const auto bad_layers = dir / "bad_layers.arcjet";
  const auto bad_hidden = dir / "bad_hidden.arcjet";
  const auto bad_arenas = dir / "bad_arenas.arcjet";
  const auto bigger_arena = dir / "bigger_arena.arcjet";

  SyntheticQwen4Spec base_spec{};
  base_spec.cfg = make_mini_qwen4_config(4, 16);
  base_spec.locality_flags = true;
  base_spec.include_mtp = true;
  base_spec.payload_seed = 0x44;
  base_spec.lm_head_seed = 0x44;
  base_spec.max_arena_bytes = 4ULL * 1024 * 1024;
  build_synthetic_qwen4_arcjet(base_pack, base_spec);

  SyntheticQwen4Spec s_layers = base_spec;
  s_layers.cfg = make_mini_qwen4_config(8, 16);
  build_synthetic_qwen4_arcjet(bad_layers, s_layers);

  SyntheticQwen4Spec s_hidden = base_spec;
  s_hidden.cfg.hidden_size = 128;
  build_synthetic_qwen4_arcjet(bad_hidden, s_hidden);

  SyntheticQwen4Spec s_arenas = base_spec;
  s_arenas.max_arena_bytes = 64ULL * 1024;  // Forces more arenas than base_pack
  build_synthetic_qwen4_arcjet(bad_arenas, s_arenas);

  SyntheticQwen4Spec s_bigger = base_spec;
  s_bigger.include_extra_tie_tensors = true;  // Same config & arena count, larger Arena 0 byte_size!
  build_synthetic_qwen4_arcjet(bigger_arena, s_bigger);

  MockWeightArenaBackend backend;
  arcjet::models::qwen4::Qwen4Weights w;

  // Unloaded weights -> UNSUPPORTED
  auto r_unloaded = w.can_reload_in_place(base_pack.string(), true);
  ASSERT_TRUE(!r_unloaded.ok());
  ASSERT_EQ(static_cast<int>(r_unloaded.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));

  ASSERT_TRUE(w.load(base_pack.string(), &backend, /*load_mtp=*/true).ok());
  const void* saved_lm_ptr = w.lm_head().data;
  const auto saved_lm_bytes =
      make_payload_bytes("output.weight", w8_bytes(base_spec.cfg.vocab_size, base_spec.cfg.hidden_size),
                         base_spec.payload_seed, base_spec.lm_head_seed);

  // Mismatched load_mtp -> UNSUPPORTED, zero mutation
  auto r_mtp = w.can_reload_in_place(base_pack.string(), /*load_mtp=*/false);
  ASSERT_TRUE(!r_mtp.ok());
  ASSERT_EQ(static_cast<int>(r_mtp.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));

  for (const auto& bad_p : {bad_layers, bad_hidden, bad_arenas, bigger_arena}) {
    auto rc = w.can_reload_in_place(bad_p.string(), /*load_mtp=*/true);
    ASSERT_TRUE(!rc.ok());
    ASSERT_EQ(static_cast<int>(rc.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));

    auto rr = w.reload_in_place(bad_p.string(), /*load_mtp=*/true);
    ASSERT_TRUE(!rr.ok());
    ASSERT_EQ(static_cast<int>(rr.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  }

  // Existing loaded weights must remain 100% intact after all rejected reloads!
  ASSERT_TRUE(w.is_loaded());
  ASSERT_EQ(w.lm_head().data, saved_lm_ptr);
  ASSERT_EQ(std::memcmp(w.lm_head().data, saved_lm_bytes.data(), saved_lm_bytes.size()), 0);
  ASSERT_EQ(backend.free_calls, 0ULL);

  // Inject mid-stream DMA upload error on 2nd upload during reload_in_place -> must call unload()
  // so partial weights are never left live! Disable delta-skip so identical base_pack uploads.
  ::setenv("ARCJET_WEIGHT_DELTA_SKIP", "0", 1);
  backend.fail_on_upload_call = backend.upload_calls + 2;
  auto r_fail = w.reload_in_place(base_pack.string(), /*load_mtp=*/true);
  ::unsetenv("ARCJET_WEIGHT_DELTA_SKIP");
  ASSERT_TRUE(!r_fail.ok());
  ASSERT_EQ(static_cast<int>(r_fail.error()), static_cast<int>(arcjet::ErrorCode::GPU_ERROR));
  ASSERT_TRUE(!w.is_loaded());
  ASSERT_EQ(backend.live_arena_count(), 0u);
}

ARCJET_TEST(qwen4_weights_env_clamping_no_mtp_and_ze_allocator_zero_host_handoff) {
  const auto dir = test_temp_dir("env_and_nomtp");
  const auto pack_path = dir / "model_mtp.arcjet";

  SyntheticQwen4Spec spec{};
  spec.cfg = make_mini_qwen4_config(4, 16);
  spec.locality_flags = true;
  spec.include_mtp = true;
  spec.payload_seed = 0x51;
  spec.lm_head_seed = 0x52;
  spec.max_arena_bytes = 2ULL * 1024 * 1024;
  build_synthetic_qwen4_arcjet(pack_path, spec);

  // 1. Test ARCJET_WEIGHT_IO_THREADS clamping (0 -> 1, 99 -> 8) & load_mtp = false skipping MTP
  {
    EnvGuard g_t0("ARCJET_WEIGHT_IO_THREADS", "0");
    EnvGuard g_dio("ARCJET_WEIGHTS_DIRECT_IO", "off");
    MockWeightArenaBackend backend;
    arcjet::models::qwen4::Qwen4Weights w;
    ASSERT_TRUE(w.load(pack_path.string(), &backend, /*load_mtp=*/false).ok());
    ASSERT_TRUE(w.is_loaded());
    ASSERT_TRUE(!w.has_mtp());
    ASSERT_EQ(w.arena_telemetry().io_worker_threads, 1u);
    ASSERT_TRUE(!w.arena_telemetry().used_direct_io);

    EnvGuard g_t99("ARCJET_WEIGHT_IO_THREADS", "99");
    auto rr = w.reload_in_place(pack_path.string(), /*load_mtp=*/false);
    ASSERT_TRUE(rr.ok());
    ASSERT_TRUE(rr.value().tensor_views_identical);
    ASSERT_TRUE(!rr.value().lm_head_changed);
    ASSERT_EQ(w.arena_telemetry().io_worker_threads, 8u);
  }

  // 2. Verify production ZeArenaAllocator wrapper never touches USM_Host handoff pool (0 bytes)
  {
    arcjet::runtime::ZeContext ctx;
    arcjet::runtime::ZeArenaAllocator alloc;
    ASSERT_TRUE(alloc.init(&ctx, 0).ok());
    arcjet::models::qwen4::Qwen4Weights w;
    // On CPU-only macOS build, alloc_device_arena returns UNSUPPORTED after headroom check,
    // and total_host_handoff_bytes() MUST remain strictly 0.
    (void)w.load(pack_path.string(), &alloc, /*load_mtp=*/false);
    ASSERT_EQ(alloc.total_host_handoff_bytes(), 0ULL);
  }
}

ARCJET_TEST(qwen4_weights_cold_review_regressions) {
  const auto dir = test_temp_dir("cold_review_regressions");
  const auto legacy_with_mtp = dir / "legacy_with_mtp.arcjet";
  const auto path_a_with_mtp_extra = dir / "path_a_with_mtp_extra.arcjet";
  const auto path_a_no_mtp_smaller = dir / "path_a_no_mtp_smaller.arcjet";
  const auto path_a_bad_ple_dim = dir / "path_a_bad_ple_dim.arcjet";
  const auto path_a_bad_idx_heads = dir / "path_a_bad_idx_heads.arcjet";

  SyntheticQwen4Spec s_leg{};
  s_leg.cfg = make_mini_qwen4_config(4, 16);
  s_leg.include_mtp = true;
  s_leg.locality_flags = false;
  s_leg.include_extra_tie_tensors = true;
  s_leg.payload_seed = 0x12;
  s_leg.lm_head_seed = 0x12;
  s_leg.max_arena_bytes = 2ULL * 1024 * 1024;
  build_synthetic_qwen4_arcjet(legacy_with_mtp, s_leg);

  SyntheticQwen4Spec s_pa_extra = s_leg;
  s_pa_extra.locality_flags = true;
  s_pa_extra.payload_seed = 0x34;
  s_pa_extra.lm_head_seed = 0x34;
  build_synthetic_qwen4_arcjet(path_a_with_mtp_extra, s_pa_extra);

  SyntheticQwen4Spec s_pa_smaller = s_pa_extra;
  s_pa_smaller.include_mtp = false;               // Abliterated pack without blk.40 on disk!
  s_pa_smaller.include_extra_tie_tensors = false; // Smaller Arena 0 than resident capacity!
  s_pa_smaller.payload_seed = 0x56;
  s_pa_smaller.lm_head_seed = 0x34;
  build_synthetic_qwen4_arcjet(path_a_no_mtp_smaller, s_pa_smaller);

  SyntheticQwen4Spec s_bad_ple = s_pa_extra;
  s_bad_ple.ple_dim_override = 32;  // Shrunk PLE dim fits arena capacity but breaks State/Engram!
  build_synthetic_qwen4_arcjet(path_a_bad_ple_dim, s_bad_ple);

  SyntheticQwen4Spec s_bad_idx = s_pa_extra;
  s_bad_idx.idx_heads_override = 2;  // Shrunk Indexer heads fits capacity but breaks State!
  build_synthetic_qwen4_arcjet(path_a_bad_idx_heads, s_bad_idx);

  MockWeightArenaBackend backend;
  arcjet::models::qwen4::Qwen4Weights w;

  // Finding 1: Load Path B with load_mtp=false, then reload Path A (with blk.4 on disk) AND
  // Path A (without blk.4 on disk) in-place with load_mtp=false!
  ASSERT_TRUE(w.load(legacy_with_mtp.string(), &backend, /*load_mtp=*/false).ok());
  const uint64_t init_allocs = backend.alloc_calls;
  const uint64_t initial_arena0_req = w.arena_telemetry().arenas[0].requested_bytes;

  ASSERT_TRUE(w.can_reload_in_place(path_a_with_mtp_extra.string(), /*load_mtp=*/false).ok());
  auto r1 = w.reload_in_place(path_a_with_mtp_extra.string(), /*load_mtp=*/false);
  ASSERT_TRUE(r1.ok());
  ASSERT_TRUE(r1.value().tensor_views_identical);
  ASSERT_EQ(backend.alloc_calls, init_allocs);
  ASSERT_EQ(backend.free_calls, 0ULL);

  // Finding 2: Mismatched ple_embed_dim or indexer_n_heads MUST return ErrorCode::UNSUPPORTED!
  for (const auto& bad_dim_p : {path_a_bad_ple_dim, path_a_bad_idx_heads}) {
    auto rc = w.can_reload_in_place(bad_dim_p.string(), /*load_mtp=*/false);
    ASSERT_TRUE(!rc.ok());
    ASSERT_EQ(static_cast<int>(rc.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  }

  // Finding 1b & Finding 5: Reload smaller Arena-0 pack without MTP on disk -> requested_bytes
  // in telemetry must reflect new smaller Arena-0 byte_size!
  ASSERT_TRUE(w.can_reload_in_place(path_a_no_mtp_smaller.string(), /*load_mtp=*/false).ok());
  auto r2 = w.reload_in_place(path_a_no_mtp_smaller.string(), /*load_mtp=*/false);
  ASSERT_TRUE(r2.ok());
  ASSERT_TRUE(!r2.value().lm_head_changed);
  ASSERT_TRUE(w.arena_telemetry().arenas[0].requested_bytes < initial_arena0_req);

  // Round-2 cold review: reload_in_place single-open validate_reload_plan path rejects a
  // non-regular path (directory) before touching live device arenas!
  const void* live_lm_before_bad_open = w.lm_head().data;
  auto r_dir = w.reload_in_place(dir.string(), /*load_mtp=*/false);
  ASSERT_TRUE(!r_dir.ok());
  ASSERT_TRUE(w.is_loaded());
  ASSERT_EQ(w.lm_head().data, live_lm_before_bad_open);

  // Finding 3: unload() MUST clear tok_embd_, hc_head_, lm_head_, dtype_summary_ (no dangling ptrs!)
  w.unload();
  ASSERT_TRUE(!w.is_loaded());
  ASSERT_TRUE(w.tok_embd().data == nullptr);
  ASSERT_TRUE(w.lm_head().data == nullptr);
  ASSERT_TRUE(w.hc_head().w_norm == nullptr);
  ASSERT_TRUE(w.hc_head().w_down.data == nullptr);
  ASSERT_TRUE(w.hc_head().w_up.data == nullptr);
  ASSERT_TRUE(w.dtype_summary().empty());
}

ARCJET_TEST(v14_crc32c_delta_skip_and_partial_mtp_swap) {
  const auto dir = test_temp_dir("v14_delta_skip");
  const auto model_a = dir / "model_a.arcjet";
  const auto model_b = dir / "model_b_mtp_patched.arcjet";

  SyntheticQwen4Spec spec_a{};
  spec_a.cfg = make_mini_qwen4_config(4, 16);
  spec_a.include_mtp = true;
  spec_a.locality_flags = true;
  spec_a.payload_seed = 0x21;
  spec_a.lm_head_seed = 0x21;
  spec_a.max_arena_bytes = 2ULL * 1024 * 1024;
  build_synthetic_qwen4_arcjet(model_a, spec_a);

  // Create model_b by surgically patching ONLY blk.4 (MTP) via GGUF so all backbone/global
  // arenas are 100% byte-identical!
  const auto mtp_st_dir = dir / "mtp_src";
  fs::create_directories(mtp_st_dir);
  {
    arcjet::pack::ArcjetReader rd;
    ASSERT_TRUE(rd.open(model_a.string()).ok());
    // Write a tiny safetensors MTP source matching blk.4.nextn.enorm.weight (F32 [64])
    // and all other blk.4 tensors from model_a with updated enorm values.
    // Simpler: use PatchMtpOptions? Here we just need identical backbone arenas + modified MTP
    // arena, so copy model_a and flip one MTP tensor via ArcjetWriter or patch_mtp_checkpoint.
    // Use patch_mtp_checkpoint with a safetensors file containing all blk.4 tensors? Even cleaner:
    // build a synthetic container with identical seed for non-MTP and different seed for MTP!
    // Wait: let's patch model_a's MTP arena directly in model_b with recomputed CRCs & SHA256!
    std::ifstream ifs(model_a, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
    arcjet::ArcjetHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(hdr));
    std::vector<arcjet::ArcjetArenaDesc> arenas(hdr.arena_count);
    std::memcpy(arenas.data(), raw.data() + hdr.arena_table_offset,
                arenas.size() * sizeof(arcjet::ArcjetArenaDesc));
    std::vector<arcjet::ArcjetTensorDesc> tensors(hdr.tensor_count);
    std::memcpy(tensors.data(), raw.data() + hdr.tensor_table_offset,
                tensors.size() * sizeof(arcjet::ArcjetTensorDesc));
    arcjet::ArcjetModelConfig cfg{};
    std::memcpy(&cfg, raw.data() + hdr.model_config_offset, sizeof(cfg));

    // Mutate only the last arena (MTP arena: layer_start == 4)
    const size_t mtp_aid = arenas.size() - 1;
    ASSERT_EQ(arenas[mtp_aid].layer_start, 4u);
    raw[static_cast<size_t>(arenas[mtp_aid].file_offset)] ^= 0x5Au;
    arenas[mtp_aid].crc32c = arcjet::pack::crc32c(
        raw.data() + arenas[mtp_aid].file_offset, static_cast<size_t>(arenas[mtp_aid].byte_size), 0);

    // Recompute payload SHA256, directory CRC32C, header CRC32C
    arcjet::pack::Sha256 sha;
    for (const auto& a : arenas) {
      sha.update(raw.data() + a.file_offset, static_cast<size_t>(a.byte_size));
    }
    const auto digest = sha.finish();
    std::memcpy(hdr.payload_sha256, digest.data(), 32);
    uint32_t dcrc = arcjet::pack::crc32c(&cfg, sizeof(cfg), 0);
    dcrc = arcjet::pack::crc32c(arenas.data(), arenas.size() * sizeof(arcjet::ArcjetArenaDesc), dcrc);
    dcrc =
        arcjet::pack::crc32c(tensors.data(), tensors.size() * sizeof(arcjet::ArcjetTensorDesc), dcrc);
    hdr.directory_crc32c = dcrc;
    hdr.header_crc32c = arcjet::pack::crc32c(&hdr, offsetof(arcjet::ArcjetHeader, header_crc32c), 0);
    std::memcpy(raw.data(), &hdr, sizeof(hdr));
    std::memcpy(raw.data() + hdr.arena_table_offset, arenas.data(),
                arenas.size() * sizeof(arcjet::ArcjetArenaDesc));
    std::ofstream ofs(model_b, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
  }

  ::unsetenv("ARCJET_WEIGHT_DELTA_SKIP");
  MockWeightArenaBackend backend;
  arcjet::models::qwen4::Qwen4Weights w;
  ASSERT_TRUE(w.load(model_a.string(), &backend, /*load_mtp=*/true).ok());
  const uint64_t total_bytes = w.total_weight_bytes();
  const size_t total_arenas = w.arena_telemetry().arenas.size();
  ASSERT_TRUE(total_arenas >= 3u);

  // 1. Identical reload -> 100% arenas skipped, 0 bytes streamed!
  auto rep_same = w.reload_in_place(model_a.string(), /*load_mtp=*/true);
  ASSERT_TRUE(rep_same.ok());
  ASSERT_EQ(rep_same.value().arenas_skipped, static_cast<uint32_t>(total_arenas));
  ASSERT_EQ(rep_same.value().bytes_skipped, total_bytes);
  ASSERT_EQ(rep_same.value().bytes_streamed, 0ULL);

  // 2. Partial MTP-only swap -> ALL backbone/global arenas skipped, ONLY MTP arena streamed!
  auto rep_mtp = w.reload_in_place(model_b.string(), /*load_mtp=*/true);
  ASSERT_TRUE(rep_mtp.ok());
  ASSERT_EQ(rep_mtp.value().arenas_skipped, static_cast<uint32_t>(total_arenas - 1));
  ASSERT_TRUE(rep_mtp.value().bytes_skipped > 0ULL);
  ASSERT_TRUE(rep_mtp.value().bytes_streamed > 0ULL);
  ASSERT_EQ(rep_mtp.value().bytes_skipped + rep_mtp.value().bytes_streamed, total_bytes);

  // 3. Kill-switch ARCJET_WEIGHT_DELTA_SKIP=0 forces full upload
  ::setenv("ARCJET_WEIGHT_DELTA_SKIP", "0", 1);
  auto rep_noskip = w.reload_in_place(model_b.string(), /*load_mtp=*/true);
  ::unsetenv("ARCJET_WEIGHT_DELTA_SKIP");
  ASSERT_TRUE(rep_noskip.ok());
  ASSERT_EQ(rep_noskip.value().arenas_skipped, 0u);
  ASSERT_EQ(rep_noskip.value().bytes_skipped, 0ULL);
  ASSERT_EQ(rep_noskip.value().bytes_streamed, total_bytes);
}

ARCJET_TEST(v14_staging_ring_teardown_order) {
  const auto dir = test_temp_dir("v14_teardown_order");
  const auto model_path = dir / "model.arcjet";
  SyntheticQwen4Spec spec{};
  spec.cfg = make_mini_qwen4_config(4, 16);
  spec.include_mtp = false;
  spec.locality_flags = true;
  spec.max_arena_bytes = 2ULL * 1024 * 1024;
  build_synthetic_qwen4_arcjet(model_path, spec);

  class TracingBackend final : public MockWeightArenaBackend {
   public:
    std::vector<std::string> events;
    uint32_t import_count = 0;
    uint32_t release_count = 0;
    uint32_t async_submits = 0;
    uint32_t wait_all_count = 0;

    bool import_staging_buffer(void* ptr, size_t /*bytes*/) noexcept override {
      if (!ptr) return false;
      ++import_count;
      events.push_back("import");
      return true;
    }
    void release_staging_buffer(void* /*ptr*/) noexcept override {
      ++release_count;
      events.push_back("release");
    }
    bool supports_async_copy() const noexcept override { return true; }
    arcjet::Result<void> submit_async_copy(uint32_t /*slot*/,
                                           void* dst_dev,
                                           const void* src_host,
                                           size_t bytes) override {
      ++async_submits;
      return upload_to_device(dst_dev, src_host, bytes);
    }
    arcjet::Result<void> wait_async_slot(uint32_t /*slot*/) override {
      return arcjet::Result<void>::Ok();
    }
    arcjet::Result<void> wait_async_all() override {
      ++wait_all_count;
      events.push_back("wait_all");
      return arcjet::Result<void>::Ok();
    }
  };

  TracingBackend backend;
  arcjet::models::qwen4::Qwen4Weights w;
  ASSERT_TRUE(w.load(model_path.string(), &backend, /*load_mtp=*/false).ok());
  ASSERT_EQ(backend.import_count, 2u);
  ASSERT_EQ(backend.release_count, 2u);
  ASSERT_TRUE(backend.async_submits > 0u);
  ASSERT_TRUE(backend.wait_all_count >= 1u);

  // Verify strict teardown invariant: last wait_all MUST precede first release!
  int first_release = -1;
  int last_wait_all = -1;
  for (int i = 0; i < static_cast<int>(backend.events.size()); ++i) {
    if (backend.events[static_cast<size_t>(i)] == "release" && first_release < 0) {
      first_release = i;
    }
    if (backend.events[static_cast<size_t>(i)] == "wait_all") {
      last_wait_all = i;
    }
  }
  ASSERT_TRUE(last_wait_all >= 0);
  ASSERT_TRUE(first_release > last_wait_all);
}

ARCJET_TEST(v14_qk_smooth_fold_exact_rope_invariance_and_opt_in) {
  constexpr uint32_t head_dim = 64;
  constexpr uint32_t rotary_dim = 32;
  constexpr uint32_t half_rot = rotary_dim / 2;

  std::vector<float> q_norm(head_dim), k_norm(head_dim), s(head_dim, 0.0f);
  std::vector<float> q(head_dim), k(head_dim);
  for (uint32_t j = 0; j < head_dim; ++j) {
    q_norm[j] = 0.05f + 0.1f * static_cast<float>((j * 7) % 13);
    k_norm[j] = 0.20f + 1.5f * static_cast<float>((j * 11) % 17);
    q[j] = std::sin(static_cast<float>(j + 1) * 0.31f);
    k[j] = std::cos(static_cast<float>(j + 2) * 0.27f);
  }

  arcjet::models::qwen4::compute_qk_smooth_factors(q_norm.data(), k_norm.data(), head_dim, s.data(),
                                                   rotary_dim);

  // 1. Pair symmetry across NeoX RoPE pairs (j, j + rotary_dim/2)
  for (uint32_t j = 0; j < half_rot; ++j) {
    ASSERT_NEAR(s[j], s[j + half_rot], 1e-7f);
    ASSERT_TRUE(s[j] >= 0.25f && s[j] <= 4.0f);
  }

  // 2. Exact NeoX RoPE dot-product invariance across positions
  auto apply_neox_rope = [&](const std::vector<float>& x, uint32_t pos) {
    std::vector<float> out = x;
    for (uint32_t j = 0; j < half_rot; ++j) {
      const float freq =
          1.0f / std::pow(10000.0f, static_cast<float>(2 * j) / static_cast<float>(rotary_dim));
      const float ang = static_cast<float>(pos) * freq;
      const float c = std::cos(ang);
      const float sn = std::sin(ang);
      const float x0 = x[j];
      const float x1 = x[j + half_rot];
      out[j] = x0 * c - x1 * sn;
      out[j + half_rot] = x1 * c + x0 * sn;
    }
    return out;
  };

  float max_err = 0.0f;
  for (uint32_t pos : {0u, 17u, 1023u}) {
    std::vector<float> q0(head_dim), k0(head_dim), q1(head_dim), k1(head_dim);
    for (uint32_t j = 0; j < head_dim; ++j) {
      q0[j] = q[j] * q_norm[j];
      k0[j] = k[j] * k_norm[j];
      q1[j] = q[j] * (q_norm[j] * s[j]);
      k1[j] = k[j] * (k_norm[j] / s[j]);
    }
    const auto rq0 = apply_neox_rope(q0, pos);
    const auto rk0 = apply_neox_rope(k0, pos);
    const auto rq1 = apply_neox_rope(q1, pos);
    const auto rk1 = apply_neox_rope(k1, pos);
    float dot0 = 0.0f, dot1 = 0.0f;
    for (uint32_t j = 0; j < head_dim; ++j) {
      dot0 += rq0[j] * rk0[j];
      dot1 += rq1[j] * rk1[j];
    }
    max_err = std::max(max_err, std::fabs(dot0 - dot1));
  }
  ASSERT_TRUE(max_err < 1e-5f);

  // 3. Default OFF / opt-in ON via ARCJET_KV_SMOOTH_FOLD in Qwen4Weights::load
  const auto dir = test_temp_dir("v14_smooth_optin");
  const auto model_path = dir / "model.arcjet";
  SyntheticQwen4Spec spec{};
  spec.cfg = make_mini_qwen4_config(4, 16);
  spec.include_mtp = false;
  spec.locality_flags = true;
  spec.max_arena_bytes = 2ULL * 1024 * 1024;
  build_synthetic_qwen4_arcjet(model_path, spec);

  ::unsetenv("ARCJET_KV_SMOOTH_FOLD");
  MockWeightArenaBackend b_off, b_on;
  arcjet::models::qwen4::Qwen4Weights w_off, w_on;
  ASSERT_TRUE(w_off.load(model_path.string(), &b_off, /*load_mtp=*/false).ok());
  ASSERT_TRUE(!w_off.has_qk_smooth_fold());

  // Capture raw (unfolded) QSA q_norm / k_norm from layer 3 (the QSA layer in 4-layer mini config)
  ASSERT_TRUE(w_off.layers()[3].is_qsa);
  const uint32_t hd = w_off.config().qsa_head_dim;
  const uint32_t rd = w_off.config().qsa_rotary_dim;
  std::vector<float> orig_qn(hd), orig_kn(hd);
  std::memcpy(orig_qn.data(), w_off.layers()[3].qsa.q_norm, hd * sizeof(float));
  std::memcpy(orig_kn.data(), w_off.layers()[3].qsa.k_norm, hd * sizeof(float));
  std::vector<float> expected_s(hd, 1.0f);
  arcjet::models::qwen4::compute_qk_smooth_factors(orig_qn.data(), orig_kn.data(), hd,
                                                   expected_s.data(), rd);

  ::setenv("ARCJET_KV_SMOOTH_FOLD", "1", 1);
  ASSERT_TRUE(w_on.load(model_path.string(), &b_on, /*load_mtp=*/false).ok());
  ASSERT_TRUE(w_on.has_qk_smooth_fold());
  // Verify actual uploaded device buffer contains q_norm * s and k_norm / s!
  for (uint32_t j = 0; j < hd; ++j) {
    ASSERT_NEAR(w_on.layers()[3].qsa.q_norm[j], orig_qn[j] * expected_s[j], 1e-5f);
    ASSERT_NEAR(w_on.layers()[3].qsa.k_norm[j], orig_kn[j] / expected_s[j], 1e-5f);
  }

  // Toggle ARCJET_KV_SMOOTH_FOLD 1 -> 0 on reload_in_place() -> MUST re-upload QSA norm arena!
  ::setenv("ARCJET_KV_SMOOTH_FOLD", "0", 1);
  auto r_toggle = w_on.reload_in_place(model_path.string(), /*load_mtp=*/false);
  ::unsetenv("ARCJET_KV_SMOOTH_FOLD");
  ASSERT_TRUE(r_toggle.ok());
  ASSERT_TRUE(!w_on.has_qk_smooth_fold());
  ASSERT_TRUE(r_toggle.value().bytes_streamed > 0ULL);
  for (uint32_t j = 0; j < hd; ++j) {
    ASSERT_NEAR(w_on.layers()[3].qsa.q_norm[j], orig_qn[j], 1e-5f);
    ASSERT_NEAR(w_on.layers()[3].qsa.k_norm[j], orig_kn[j], 1e-5f);
  }
}

ARCJET_TEST(v14_hi4_lo4_lm_head_and_hadamard_flag) {
  const auto dir = test_temp_dir("v14_hi4_lo4");
  const auto model_path = dir / "model.arcjet";
  SyntheticQwen4Spec spec{};
  spec.cfg = make_mini_qwen4_config(4, 16);
  spec.include_mtp = false;
  spec.locality_flags = true;
  spec.max_arena_bytes = 2ULL * 1024 * 1024;
  build_synthetic_qwen4_arcjet(model_path, spec);

  // Default: HI4/LO4 disabled, kHadamardW4 false
  ::unsetenv("ARCJET_LM_HEAD_HI4");
  MockWeightArenaBackend b1;
  arcjet::models::qwen4::Qwen4Weights w1;
  ASSERT_TRUE(w1.load(model_path.string(), &b1, /*load_mtp=*/false).ok());
  ASSERT_TRUE(!w1.has_hi4_lo4_lm_head());
  ASSERT_TRUE(!w1.has_hadamard_w4());

  // Enable ARCJET_LM_HEAD_HI4=1 -> builds progressive HI4/LO4 device arena view
  ::setenv("ARCJET_LM_HEAD_HI4", "1", 1);
  MockWeightArenaBackend b2;
  arcjet::models::qwen4::Qwen4Weights w2;
  ASSERT_TRUE(w2.load(model_path.string(), &b2, /*load_mtp=*/false).ok());
  ::unsetenv("ARCJET_LM_HEAD_HI4");
  ASSERT_TRUE(w2.has_hi4_lo4_lm_head());
  const auto& hv = w2.hi4_lo4_lm_head();
  ASSERT_TRUE(hv.hi4_p1_dev != nullptr);
  ASSERT_TRUE(hv.lo4_p1_dev != nullptr);
  ASSERT_TRUE(hv.p2_scales_dev != nullptr);
  ASSERT_TRUE(hv.row_res_l2_dev != nullptr);
  ASSERT_EQ(hv.rows, w2.lm_head().rows);
  ASSERT_EQ(hv.cols, w2.lm_head().cols);

  // Toggle ARCJET_LM_HEAD_HI4 1 -> 0 on reload_in_place() -> releases HI4/LO4 arena cleanly!
  const uint64_t frees_before = b2.free_calls;
  ::setenv("ARCJET_LM_HEAD_HI4", "0", 1);
  auto r_hi4_off = w2.reload_in_place(model_path.string(), /*load_mtp=*/false);
  ::unsetenv("ARCJET_LM_HEAD_HI4");
  ASSERT_TRUE(r_hi4_off.ok());
  ASSERT_TRUE(!w2.has_hi4_lo4_lm_head());
  ASSERT_TRUE(w2.hi4_lo4_lm_head().hi4_p1_dev == nullptr);
  ASSERT_EQ(b2.free_calls, frees_before + 1u);
}

ARCJET_TEST(v16_hi6_headroom_checked_before_temp_alloc_and_fallback) {
  // v1.6 T07 cold-review fix: >= 6 GiB host-RAM headroom is checked with host_temp_peak +
  // new_gpu_arena bytes BEFORE allocating the ~1 GiB temporary host buffers. Default-on HI6
  // falls back cleanly to unscreened W8_XE when headroom is insufficient; an explicit
  // ARCJET_LM_HEAD_HI6=1 surfaces the error.
  EnvGuard g_hi6("ARCJET_LM_HEAD_HI6", nullptr);
  const auto dir = test_temp_dir("v16_hi6_headroom");
  const auto model_path = dir / "model.arcjet";
  SyntheticQwen4Spec spec{};
  spec.cfg = make_mini_qwen4_config(4, 8);
  spec.include_mtp = true;
  spec.max_arena_bytes = 2ULL * 1024 * 1024;
  build_synthetic_qwen4_arcjet(model_path, spec);

  arcjet::pack::ArcjetReader rd;
  ASSERT_TRUE(rd.open(model_path.string()).ok());
  const uint64_t main_arenas = static_cast<uint64_t>(rd.arenas().size());
  const uint32_t V = spec.cfg.vocab_size;
  const uint32_t H = spec.cfg.hidden_size;
  const uint64_t raw_bytes = w8_bytes(V, H, 32);
  const uint64_t expected_need =
      arcjet::models::qwen4::qwen4_screened_lm_head_host_peak_bytes(V, H, 32u, raw_bytes,
                                                                    /*want_hi6=*/true, false) +
      arcjet::models::qwen4::qwen4_hi6_sidecar_device_bytes(V, H, 32u);
  ASSERT_TRUE(expected_need > raw_bytes);

  uint64_t ref_alloc_calls = 0;
  {
    MockWeightArenaBackend ref;
    arcjet::models::qwen4::Qwen4Weights w_ref;
    ASSERT_TRUE(w_ref.load(model_path.string(), &ref, /*load_mtp=*/true).ok());
    ASSERT_TRUE(w_ref.has_hi6_lm_head());
    ref_alloc_calls = ref.alloc_calls;
    ASSERT_TRUE(ref_alloc_calls > main_arenas);  // the HI6 sidecar arena is one extra allocation
  }
  {
    MockWeightArenaBackend backend;
    backend.headroom_fail_exact = expected_need;
    arcjet::models::qwen4::Qwen4Weights w;
    auto lr = w.load(model_path.string(), &backend, /*load_mtp=*/true);
    ASSERT_TRUE(lr.ok());  // clean unscreened W8_XE fallback
    ASSERT_TRUE(!w.has_hi6_lm_head());
    ASSERT_EQ(backend.last_headroom_bytes, expected_need);
    ASSERT_EQ(backend.alloc_calls, ref_alloc_calls - 1u);  // no HI6 sidecar arena allocated
  }
  {
    EnvGuard g_explicit("ARCJET_LM_HEAD_HI6", "1");
    MockWeightArenaBackend backend;
    backend.headroom_fail_exact = expected_need;
    arcjet::models::qwen4::Qwen4Weights w;
    auto lr = w.load(model_path.string(), &backend, /*load_mtp=*/true);
    ASSERT_TRUE(!lr.ok());  // explicit opt-in reports the host-RAM headroom error
    ASSERT_TRUE(!w.has_hi6_lm_head());
    ASSERT_EQ(backend.alloc_calls, ref_alloc_calls - 1u);
  }
}

ARCJET_TEST(v18_hybrid_w4_packed_container_loads_into_qwen4_weights_and_cuts_roofline_bytes) {
  const auto st_dir = test_temp_dir("v18_hybrid_w4_load_st");
  const auto out_dir = test_temp_dir("v18_hybrid_w4_load_out");

  {
    std::ofstream cfg(st_dir / "config.json");
    cfg << R"({
      "text_config": {
        "num_hidden_layers": 8,
        "hidden_size": 64,
        "vocab_size": 128,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 32,
        "ple_layer_ids": [2],
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 32,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "mtp_num_hidden_layers": 1
      }
    })";

    std::ostringstream hdr;
    std::vector<std::pair<std::string, std::vector<float>>> tensors;
    auto push_f32 = [&](const std::string& nm, uint64_t r, uint64_t c, float v = 0.05f) {
      tensors.push_back(
          {nm, std::vector<float>(static_cast<size_t>(r * std::max<uint64_t>(c, 1ULL)), v)});
    };
    std::vector<std::vector<uint64_t>> shapes;
    auto add_1d = [&](const std::string& nm, uint64_t d0, float v = 0.0f) {
      push_f32(nm, d0, 1, v);
      shapes.push_back({d0});
    };
    auto add_2d = [&](const std::string& nm, uint64_t r, uint64_t c, float v = 0.05f) {
      push_f32(nm, r, c, v);
      shapes.push_back({r, c});
    };
    auto add_3d = [&](const std::string& nm, uint64_t d0, uint64_t d1, uint64_t d2,
                      float v = 0.05f) {
      tensors.push_back({nm, std::vector<float>(static_cast<size_t>(d0 * d1 * d2), v)});
      shapes.push_back({d0, d1, d2});
    };

    add_2d("model.language_model.embed_tokens.weight", 128, 64);
    add_1d("model.language_model.hyper_connection_mixer.hc_norm.weight", 256);
    add_2d("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", 32, 256);
    add_2d("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", 256, 32);
    add_2d("lm_head.weight", 128, 64);

    auto emit_layer = [&](const std::string& pfx, bool is_qsa) {
      for (const char* hcp : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
        add_1d(pfx + hcp + "hc_norm.weight", 256);
        add_2d(pfx + hcp + "input_mix_weight_down.weight", 32, 256);
        add_2d(pfx + hcp + "block_inject_weight.weight", 4, 256);
        add_2d(pfx + hcp + "input_mix_weight_up.weight", 256, 32);
      }
      if (is_qsa) {
        add_2d(pfx + "self_attn.q_proj.weight", 256, 64);
        add_2d(pfx + "self_attn.k_proj.weight", 64, 64);
        add_2d(pfx + "self_attn.v_proj.weight", 64, 64);
        add_2d(pfx + "self_attn.o_proj.weight", 64, 128);
        add_1d(pfx + "self_attn.q_norm.weight", 32);
        add_1d(pfx + "self_attn.k_norm.weight", 32);
        add_2d(pfx + "self_attn.indexer.q_proj.weight", 128, 64);
        add_2d(pfx + "self_attn.indexer.k_proj.weight", 32, 64);
        add_1d(pfx + "self_attn.indexer.q_norm.weight", 32);
        add_1d(pfx + "self_attn.indexer.k_norm.weight", 32);
      } else {
        add_2d(pfx + "linear_attn.in_proj_qkvz.weight", 384, 64);
        add_2d(pfx + "linear_attn.in_proj_ba.weight", 8, 64);
        add_1d(pfx + "linear_attn.A_log", 4, 0.1f);
        add_1d(pfx + "linear_attn.dt_bias", 4, 0.0f);
        add_3d(pfx + "linear_attn.conv1d.weight", 256, 1, 4);
        add_1d(pfx + "linear_attn.norm.weight", 32, 1.0f);
        add_2d(pfx + "linear_attn.out_proj.weight", 64, 128);
      }
      add_2d(pfx + "mlp.gate.weight", 8, 64);
      add_2d(pfx + "mlp.shared_expert_gate.weight", 1, 64);
      add_2d(pfx + "mlp.shared_expert.gate_proj.weight", 32, 64);
      add_2d(pfx + "mlp.shared_expert.up_proj.weight", 32, 64);
      add_2d(pfx + "mlp.shared_expert.down_proj.weight", 64, 32);
      add_3d(pfx + "mlp.experts.gate_up_proj.weight", 8, 64, 64);
      add_3d(pfx + "mlp.experts.down_proj.weight", 8, 64, 32);
    };

    for (uint32_t l = 0; l < 8; ++l) {
      const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
      emit_layer(pfx, (l % 4u) == 3u);
      if (l == 1u) {
        add_2d(pfx + "ple.key_proj.weight", 256, 64);
        add_2d(pfx + "ple.value_proj.weight", 64, 64);
        add_1d(pfx + "ple.norm_key.weight", 256);
        add_1d(pfx + "ple.norm_query.weight", 256);
        add_1d(pfx + "ple.norm_conv.weight", 256);
        add_3d(pfx + "ple.conv1d.weight", 256, 1, 4);
      }
    }
    add_1d("mtp.pre_fc_norm_embedding.weight", 64);
    add_1d("mtp.pre_fc_norm_hidden.weight", 256);
    add_2d("mtp.fc_embedding.weight", 64, 64);
    add_2d("mtp.fc_hidden.weight", 64, 64);
    emit_layer("mtp.layers.0.", true);
    add_1d("mtp.hyper_connection_mixer.hc_norm.weight", 256);
    add_2d("mtp.hyper_connection_mixer.input_mix_weight_down.weight", 32, 256);
    add_2d("mtp.hyper_connection_mixer.input_mix_weight_up.weight", 256, 32);

    hdr << "{";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
      if (i) hdr << ",";
      const uint64_t bsz = tensors[i].second.size() * sizeof(float);
      hdr << "\"" << tensors[i].first << "\":{\"dtype\":\"F32\",\"shape\":[";
      for (size_t d = 0; d < shapes[i].size(); ++d) {
        if (d) hdr << ",";
        hdr << shapes[i][d];
      }
      hdr << "],\"data_offsets\":[" << off << "," << (off + bsz) << "]}";
      off += bsz;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() % 8) != 0) hstr.push_back(' ');
    std::ofstream ofs(st_dir / "model.safetensors", std::ios::binary);
    const uint64_t hlen = hstr.size();
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& kv : tensors) {
      ofs.write(reinterpret_cast<const char*>(kv.second.data()),
                static_cast<std::streamsize>(kv.second.size() * sizeof(float)));
    }
  }

  arcjet::pack::PackOptions hyb_opts;
  hyb_opts.input_path = st_dir.string();
  hyb_opts.output_dir = out_dir.string();
  hyb_opts.output_stem = "hybrid-load";
  hyb_opts.profile = arcjet::pack::PackProfile::V18_HYBRID_W4;
  hyb_opts.pack_engram = false;
  std::ostringstream log1;
  auto hyb_rep = arcjet::pack::pack_checkpoint(hyb_opts, log1);
  ASSERT_TRUE(hyb_rep.ok());

  arcjet::pack::PackOptions mix_opts = hyb_opts;
  mix_opts.output_stem = "mixed-load";
  mix_opts.profile = arcjet::pack::PackProfile::MIXED_W8_W4;
  mix_opts.fp16_router = true;
  mix_opts.fp16_router_explicit = true;
  std::ostringstream log2;
  auto mix_rep = arcjet::pack::pack_checkpoint(mix_opts, log2);
  ASSERT_TRUE(mix_rep.ok());

  MockWeightArenaBackend backend;
  arcjet::models::qwen4::Qwen4Weights w;
  ASSERT_TRUE(w.load(hyb_rep.value().arcjet_path, &backend, /*load_mtp=*/true).ok());
  ASSERT_TRUE(w.is_loaded());
  ASSERT_TRUE(w.has_mtp());
  ASSERT_EQ(w.layers().size(), 8u);

  // Boundary layers {0, 1, 6, 7} & MTP keep W8_XE dense; middle {2, 3, 4, 5} use W4_XE bulk dense.
  ASSERT_EQ(static_cast<int>(w.layers()[0].deltanet.w_qkvz.dtype),
            static_cast<int>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(static_cast<int>(w.layers()[1].deltanet.w_out.dtype),
            static_cast<int>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(static_cast<int>(w.ple().w_key.dtype), static_cast<int>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(static_cast<int>(w.layers()[2].deltanet.w_qkvz.dtype),
            static_cast<int>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(static_cast<int>(w.layers()[2].deltanet.w_out.dtype),
            static_cast<int>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(static_cast<int>(w.layers()[2].deltanet.w_beta_alpha.dtype),
            static_cast<int>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(static_cast<int>(w.layers()[2].moe.w_sh_gate.dtype),
            static_cast<int>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(static_cast<int>(w.layers()[3].qsa.wq.dtype),
            static_cast<int>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(static_cast<int>(w.layers()[3].moe.w_sh_down.dtype),
            static_cast<int>(arcjet::ArcjetDType::W4_XE));
  ASSERT_EQ(static_cast<int>(w.layers()[6].deltanet.w_qkvz.dtype),
            static_cast<int>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(static_cast<int>(w.layers()[7].moe.w_sh_gate.dtype),
            static_cast<int>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(static_cast<int>(w.mtp().w_eh_proj.dtype),
            static_cast<int>(arcjet::ArcjetDType::W8_XE));
  ASSERT_EQ(static_cast<int>(w.mtp().moe.w_router.dtype),
            static_cast<int>(arcjet::ArcjetDType::FP16_XE));
  ASSERT_EQ(static_cast<int>(w.mtp().moe.w_exp_gate.dtype),
            static_cast<int>(arcjet::ArcjetDType::W4_XE));

  // Verify roofline StageByteBudget confirms lower deltanet_proj and moe_gemv active bytes!
  const auto hyb_budget =
      arcjet::models::qwen4::derive_decode_stage_bytes_from_file(hyb_rep.value().arcjet_path, 128);
  const auto mix_budget =
      arcjet::models::qwen4::derive_decode_stage_bytes_from_file(mix_rep.value().arcjet_path, 128);
  ASSERT_TRUE(hyb_budget.ok() && mix_budget.ok());
  ASSERT_TRUE(hyb_budget.value().deltanet_proj < mix_budget.value().deltanet_proj);
  ASSERT_TRUE(hyb_budget.value().moe_gemv < mix_budget.value().moe_gemv);
  ASSERT_EQ(hyb_budget.value().qsa_proj, mix_budget.value().qsa_proj);
  ASSERT_EQ(hyb_budget.value().hc_norm_and_proj, mix_budget.value().hc_norm_and_proj);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
