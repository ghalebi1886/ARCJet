#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

thread_local bool g_v18_count_allocs = false;
thread_local uint64_t g_v18_alloc_count = 0ULL;

struct ScopedV18AllocCounter {
  ScopedV18AllocCounter() {
    g_v18_alloc_count = 0ULL;
    g_v18_count_allocs = true;
  }
  ~ScopedV18AllocCounter() { g_v18_count_allocs = false; }
  uint64_t count() const noexcept { return g_v18_alloc_count; }
};

}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_V18_WIRE_NOINLINE __attribute__((noinline))
#else
#define ARCJET_V18_WIRE_NOINLINE
#endif

ARCJET_V18_WIRE_NOINLINE void* operator new(std::size_t sz) {
  if (g_v18_count_allocs) {
    ++g_v18_alloc_count;
  }
  if (sz == 0u) sz = 1u;
  void* p = std::malloc(sz);
  if (!p) throw std::bad_alloc();
  return p;
}

ARCJET_V18_WIRE_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_V18_WIRE_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }

#include "arcjet/checksum.h"
#include "arcjet/cpu_ops.h"
#include "arcjet/format_io.h"
#include "arcjet/packer.h"
#include "arcjet/types.h"
#include "cpu_moe_worker.h"
#include "decode_graph.h"
#include "eagle3_cpu_drafter.h"
#include "hetero_sync.h"
#include "mtp_runner.h"
#include "ngram_cascade.h"
#include "runner.h"
#include "slot_pool.h"
#include "test_harness.h"
#include "weights.h"
#include "xe_mtp_dispatch.h"
#include "xe_seq_v16.h"
#include "xe_two_level_head.h"

namespace {

using namespace arcjet;
using namespace arcjet::models::qwen4;
namespace fs = std::filesystem;

struct ScopedEnv {
  std::string name;
  bool had_old = false;
  std::string old_val;

  explicit ScopedEnv(const char* n, const char* v) : name(n) {
    if (const char* cur = std::getenv(n); cur != nullptr) {
      had_old = true;
      old_val = cur;
    }
    if (v != nullptr) {
      setenv(n, v, 1);
    } else {
      unsetenv(n);
    }
  }
  ~ScopedEnv() {
    if (had_old) {
      setenv(name.c_str(), old_val.c_str(), 1);
    } else {
      unsetenv(name.c_str());
    }
  }
};

uint64_t align_up_u64(uint64_t v, uint64_t a) {
  return ((v + a - 1ULL) / a) * a;
}

uint64_t fp16_xe_bytes(uint64_t N, uint64_t K) {
  const uint64_t nb = align_up_u64(N, 8) / 8;
  const uint64_t kp = align_up_u64(K, 16);
  return nb * (kp / 16) * 256ULL;
}

uint64_t w8_xe_bytes(uint64_t N, uint64_t K, uint64_t gs = 32) {
  const uint64_t nb = align_up_u64(N, 8) / 8;
  const uint64_t kp = align_up_u64(K, gs);
  return nb * (kp / 32) * 256ULL + nb * (kp / gs) * 16ULL;
}

uint64_t w4_xe_bytes(uint64_t N, uint64_t K, uint64_t gs = 32, bool has_zp = false) {
  const uint64_t nb = align_up_u64(N, 8) / 8;
  const uint64_t kp = align_up_u64(K, gs);
  const uint64_t p1 = nb * (kp / 32) * 128ULL;
  const uint64_t p2 = nb * (kp / gs) * 16ULL;
  const uint64_t p3 = has_zp ? p2 : 0ULL;
  return p1 + p2 + p3;
}

uint64_t iq4_xs_xe_bytes(uint64_t N, uint64_t K) {
  const uint64_t nb = align_up_u64(N, 8) / 8;
  const uint64_t nsb = align_up_u64(K, 256) / 256;
  return nb * nsb * (1024ULL + 16ULL + 64ULL);
}

class HostMemoryWeightBackend final : public WeightArenaBackend {
 public:
  explicit HostMemoryWeightBackend(bool headroom_ok = true) : headroom_ok_(headroom_ok) {}

  Result<void> check_host_headroom(uint64_t total_additional_bytes) const override {
    if (!headroom_ok_) {
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Simulated ADR-0003 headroom failure");
    }
    (void)total_additional_bytes;
    return Result<void>::Ok();
  }

  uint64_t query_largest_device_page_size(uint64_t byte_size) const noexcept override {
    return (byte_size >= runtime::kGpuPageSize2M) ? runtime::kGpuPageSize2M : 4096ULL;
  }

  Result<void*> alloc_device_arena(uint64_t byte_size, bool zero_fill) override {
    auto buf = std::make_unique<uint8_t[]>(static_cast<size_t>(byte_size));
    if (zero_fill) std::memset(buf.get(), 0, static_cast<size_t>(byte_size));
    void* raw = buf.get();
    runtime::ArenaPageInfo info{};
    info.requested_bytes = byte_size;
    info.mapped_bytes = byte_size;
    info.page_size_bytes = query_largest_device_page_size(byte_size);
    info.resident = true;
    total_allocated_bytes_ += byte_size;
    arenas_[raw] = std::move(buf);
    infos_[raw] = info;
    return Result<void*>::Ok(raw);
  }

  void free_device_arena(void* ptr) noexcept override {
    auto it = infos_.find(ptr);
    if (it != infos_.end()) {
      total_freed_bytes_ += it->second.requested_bytes;
      infos_.erase(it);
    }
    arenas_.erase(ptr);
  }

  Result<void> upload_to_device(void* dst_dev, const void* src_host, size_t bytes) override {
    std::memcpy(dst_dev, src_host, bytes);
    return Result<void>::Ok();
  }

  Result<void> zero_device(void* dst_dev, size_t bytes) override {
    std::memset(dst_dev, 0, bytes);
    return Result<void>::Ok();
  }

  void record_arena_upload_complete(void* /*ptr*/) noexcept override {}

  const runtime::ArenaPageInfo* get_arena_info(const void* ptr) const noexcept override {
    auto it = infos_.find(const_cast<void*>(ptr));
    return (it != infos_.end()) ? &it->second : nullptr;
  }

  uint64_t live_allocated_bytes() const noexcept {
    uint64_t sum = 0;
    for (const auto& kv : infos_) sum += kv.second.requested_bytes;
    return sum;
  }

 private:
  bool headroom_ok_ = true;
  uint64_t total_allocated_bytes_ = 0;
  uint64_t total_freed_bytes_ = 0;
  std::unordered_map<void*, std::unique_ptr<uint8_t[]>> arenas_;
  std::unordered_map<void*, runtime::ArenaPageInfo> infos_;
};

struct SyntheticV18Spec {
  ArcjetModelConfig cfg{};
  ArcjetDType router_dtype = ArcjetDType::FP16_XE;
  ArcjetDType hc_dtype = ArcjetDType::W4_XE;
  bool hc_has_zp = false;
  bool hc_split_fp16_inject = true;
  ArcjetDType moe_dtype = ArcjetDType::W4_XE;
  bool include_mtp = true;
  ArcjetDType tok_embd_dtype = ArcjetDType::W8_XE;
  uint16_t tok_embd_group_size = 32u;
  bool tok_embd_has_zp = false;
  const std::vector<uint8_t>* tok_embd_override = nullptr;
};

ArcjetModelConfig make_v18_mini_cfg(uint32_t num_layers = 4u,
                                    uint32_t moe_inter = 512u,
                                    uint32_t num_experts = 16u,
                                    uint32_t vocab_size = 128u) {
  ArcjetModelConfig cfg{};
  cfg.arch_id = Qwen4Config::arch_id;
  cfg.num_hidden_layers = num_layers;
  cfg.hidden_size = 256;
  cfg.vocab_size = vocab_size;
  cfg.rms_norm_eps = 1e-6f;
  cfg.max_position_embeddings = 4096;
  cfg.full_attention_interval = 4;
  cfg.hc_count = 4;
  cfg.hc_lowrank = 64;
  cfg.ple_layer_id = 1;
  cfg.deltanet_num_k_heads = 2;
  cfg.deltanet_head_k_dim = 64;
  cfg.deltanet_num_v_heads = 4;
  cfg.deltanet_head_v_dim = 64;
  cfg.qsa_num_attention_heads = 4;
  cfg.qsa_num_kv_heads = 2;
  cfg.qsa_head_dim = 64;
  cfg.qsa_rotary_dim = 32;
  cfg.qsa_rope_theta = 10000.0f;
  cfg.indexer_budget = 64;
  cfg.indexer_compress_ratio = 4;
  cfg.num_experts = num_experts;
  cfg.num_experts_per_tok = 4;
  cfg.moe_intermediate_size = moe_inter;
  cfg.shared_expert_intermediate_size = 64;
  cfg.mtp_num_hidden_layers = 1;
  return cfg;
}

fs::path build_synthetic_v18_arcjet(const char* tag, const SyntheticV18Spec& spec) {
  auto dir = fs::temp_directory_path() / "arcjet_v18_t08_tests" / tag;
  fs::remove_all(dir);
  fs::create_directories(dir);
  fs::path out_path = dir / "model.arcjet";

  const auto& cfg = spec.cfg;
  const uint64_t H = cfg.hidden_size;
  const uint64_t FLAT = static_cast<uint64_t>(cfg.hc_count) * H;
  const uint64_t LR = cfg.hc_lowrank;
  const uint64_t V = cfg.vocab_size;
  const uint64_t E = cfg.num_experts;
  const uint64_t MI = cfg.moe_intermediate_size;
  const uint64_t SI = cfg.shared_expert_intermediate_size;
  const uint64_t PLE_DIM = 64;
  const uint64_t IDX_H = 4;
  const uint64_t IDX_D = 32;
  const uint64_t CONV_CH = 2ULL * cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim +
                           static_cast<uint64_t>(cfg.deltanet_num_v_heads) * cfg.deltanet_head_v_dim;
  const uint64_t V_DIM = static_cast<uint64_t>(cfg.deltanet_num_v_heads) * cfg.deltanet_head_v_dim;

  std::vector<pack::PlannedTensorInput> plans;
  auto add_f32_1d = [&](const std::string& nm, uint64_t d0, uint16_t lid, uint8_t gk) {
    pack::PlannedTensorInput p{};
    p.name = nm;
    p.dtype = ArcjetDType::FP32;
    p.layout = ArcjetLayout::ROW_MAJOR;
    p.ndim = 1;
    p.shape = {d0, 0, 0, 0};
    p.byte_size = d0 * 4ULL;
    p.layer_idx = lid;
    p.group_kind = gk;
    plans.push_back(p);
  };
  auto add_f32_2d = [&](const std::string& nm, uint64_t r, uint64_t c, uint16_t lid, uint8_t gk) {
    pack::PlannedTensorInput p{};
    p.name = nm;
    p.dtype = ArcjetDType::FP32;
    p.layout = ArcjetLayout::ROW_MAJOR;
    p.ndim = 2;
    p.shape = {r, c, 0, 0};
    p.byte_size = r * c * 4ULL;
    p.layer_idx = lid;
    p.group_kind = gk;
    plans.push_back(p);
  };
  auto add_mat_2d = [&](const std::string& nm, uint64_t r, uint64_t c, ArcjetDType dt,
                        bool has_zp, uint16_t lid, uint8_t gk) {
    pack::PlannedTensorInput p{};
    p.name = nm;
    p.dtype = dt;
    p.layout = (dt == ArcjetDType::FP32) ? ArcjetLayout::ROW_MAJOR : ArcjetLayout::XE_VNNI4;
    p.ndim = 2;
    p.quant_group_size = (dt == ArcjetDType::W4_XE || dt == ArcjetDType::W8_XE) ? 32 : 0;
    p.shape = {r, c, 0, 0};
    if (dt == ArcjetDType::FP32) {
      p.byte_size = r * c * 4ULL;
    } else if (dt == ArcjetDType::FP16_XE) {
      p.byte_size = fp16_xe_bytes(r, c);
    } else if (dt == ArcjetDType::W8_XE) {
      p.byte_size = w8_xe_bytes(r, c, 32);
    } else if (dt == ArcjetDType::W4_XE) {
      p.byte_size = w4_xe_bytes(r, c, 32, has_zp);
    } else {
      p.byte_size = iq4_xs_xe_bytes(r, c);
    }
    p.layer_idx = lid;
    p.group_kind = gk;
    plans.push_back(p);
  };
  auto add_exp_3d = [&](const std::string& nm, uint64_t e, uint64_t r, uint64_t c, ArcjetDType dt,
                        uint16_t lid, uint8_t gk) {
    pack::PlannedTensorInput p{};
    p.name = nm;
    p.dtype = dt;
    p.layout = ArcjetLayout::XE_VNNI4;
    p.ndim = 3;
    p.quant_group_size = (dt == ArcjetDType::W4_XE) ? 32 : 0;
    p.shape = {e, r, c, 0};
    p.byte_size = e * ((dt == ArcjetDType::IQ4_XS_XE) ? iq4_xs_xe_bytes(r, c)
                                                       : w4_xe_bytes(r, c, 32, false));
    p.layer_idx = lid;
    p.group_kind = gk;
    plans.push_back(p);
  };

  auto add_hc = [&](const std::string& pfx, uint16_t lid, uint8_t gk) {
    add_f32_1d(pfx + "_norm.weight", FLAT, lid, gk);
    if (spec.hc_split_fp16_inject) {
      add_mat_2d(pfx + "_down.weight", LR, FLAT, spec.hc_dtype, spec.hc_has_zp, lid, gk);
      add_mat_2d(pfx + "_inject.weight", cfg.hc_count, FLAT, ArcjetDType::FP16_XE, false, lid, gk);
    } else {
      add_mat_2d(pfx + "_down_inject.weight", LR + cfg.hc_count, FLAT, spec.hc_dtype,
                 spec.hc_has_zp, lid, gk);
    }
    add_mat_2d(pfx + "_up.weight", FLAT, LR, spec.hc_dtype, spec.hc_has_zp, lid, gk);
  };

  if (spec.tok_embd_override != nullptr) {
    pack::PlannedTensorInput p{};
    p.name = "token_embd.weight";
    p.dtype = spec.tok_embd_dtype;
    p.layout = (spec.tok_embd_dtype == ArcjetDType::FP32) ? ArcjetLayout::ROW_MAJOR
                                                          : ArcjetLayout::XE_VNNI4;
    p.ndim = 2;
    p.quant_group_size = spec.tok_embd_group_size;
    p.shape = {V, H, 0, 0};
    p.byte_size = spec.tok_embd_override->size();
    p.layer_idx = 0xFFFF;
    p.group_kind = 0;
    plans.push_back(p);
  } else {
    add_mat_2d("token_embd.weight", V, H, ArcjetDType::W8_XE, false, 0xFFFF, 0);
  }
  add_mat_2d("output.weight", V, H, ArcjetDType::W8_XE, false, 0xFFFF, 0);
  add_f32_1d("output_hc_norm.weight", FLAT, 0xFFFF, 0);
  add_mat_2d("output_hc_down.weight", LR, FLAT, spec.hc_dtype, spec.hc_has_zp, 0xFFFF, 0);
  add_mat_2d("output_hc_up.weight", FLAT, LR, spec.hc_dtype, spec.hc_has_zp, 0xFFFF, 0);

  for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    const bool is_qsa = ((l % cfg.full_attention_interval) == (cfg.full_attention_interval - 1u));
    add_hc(pfx + "hc_attn", static_cast<uint16_t>(l), 1);
    add_hc(pfx + "hc_ffn", static_cast<uint16_t>(l), 1);

    if (l == cfg.ple_layer_id) {
      add_mat_2d(pfx + "ple_key.weight", FLAT, PLE_DIM, ArcjetDType::W4_XE, false, l, 1);
      add_mat_2d(pfx + "ple_value.weight", H, PLE_DIM, ArcjetDType::W4_XE, false, l, 1);
      add_f32_1d(pfx + "ple_norm_key.weight", FLAT, l, 1);
      add_f32_1d(pfx + "ple_norm_query.weight", FLAT, l, 1);
      add_f32_1d(pfx + "ple_norm_conv.weight", FLAT, l, 1);
      add_f32_2d(pfx + "ple_conv1d.weight", FLAT, 4, l, 1);
    }

    if (is_qsa) {
      add_mat_2d(pfx + "attn_q.weight", cfg.qsa_num_attention_heads * cfg.qsa_head_dim * 2ULL, H,
                 ArcjetDType::W4_XE, false, l, 1);
      add_mat_2d(pfx + "attn_k.weight", cfg.qsa_num_kv_heads * cfg.qsa_head_dim, H,
                 ArcjetDType::W4_XE, false, l, 1);
      add_mat_2d(pfx + "attn_v.weight", cfg.qsa_num_kv_heads * cfg.qsa_head_dim, H,
                 ArcjetDType::W4_XE, false, l, 1);
      add_mat_2d(pfx + "attn_output.weight", H, cfg.qsa_num_attention_heads * cfg.qsa_head_dim,
                 ArcjetDType::W4_XE, false, l, 1);
      add_f32_1d(pfx + "attn_q_norm.weight", cfg.qsa_head_dim, l, 1);
      add_f32_1d(pfx + "attn_k_norm.weight", cfg.qsa_head_dim, l, 1);
      add_mat_2d(pfx + "indexer.q_proj.weight", IDX_H * IDX_D, H, ArcjetDType::W4_XE, false, l, 1);
      add_mat_2d(pfx + "indexer.k_proj.weight", IDX_D, H, ArcjetDType::W4_XE, false, l, 1);
      add_f32_1d(pfx + "indexer.q_norm.weight", IDX_D, l, 1);
      add_f32_1d(pfx + "indexer.k_norm.weight", IDX_D, l, 1);
    } else {
      add_mat_2d(pfx + "attn_qkv_gate.weight", CONV_CH + V_DIM, H, ArcjetDType::W4_XE, false, l, 1);
      add_mat_2d(pfx + "ssm_beta_alpha.weight", 2ULL * cfg.deltanet_num_v_heads, H,
                 ArcjetDType::W4_XE, false, l, 1);
      add_f32_1d(pfx + "ssm_dt.bias", cfg.deltanet_num_v_heads, l, 1);
      add_f32_1d(pfx + "ssm_a", cfg.deltanet_num_v_heads, l, 1);
      add_f32_2d(pfx + "ssm_conv1d.weight", CONV_CH, 4, l, 1);
      add_f32_1d(pfx + "ssm_norm.weight", cfg.deltanet_head_v_dim, l, 1);
      add_mat_2d(pfx + "ssm_out.weight", H, V_DIM, ArcjetDType::W4_XE, false, l, 1);
    }

    add_mat_2d(pfx + "ffn_gate_inp.weight", E, H, spec.router_dtype, false, l, 1);
    add_exp_3d(pfx + "ffn_gate_exps.weight", E, MI, H, spec.moe_dtype, l, 2);
    add_exp_3d(pfx + "ffn_up_exps.weight", E, MI, H, spec.moe_dtype, l, 2);
    add_exp_3d(pfx + "ffn_down_exps.weight", E, H, MI, spec.moe_dtype, l, 2);
    add_f32_1d(pfx + "ffn_gate_inp_shexp.weight", H, l, 1);
    add_mat_2d(pfx + "ffn_gate_shexp.weight", SI, H, ArcjetDType::W4_XE, false, l, 1);
    add_mat_2d(pfx + "ffn_up_shexp.weight", SI, H, ArcjetDType::W4_XE, false, l, 1);
    add_mat_2d(pfx + "ffn_down_shexp.weight", H, SI, ArcjetDType::W4_XE, false, l, 1);
  }

  if (spec.include_mtp) {
    const uint16_t ml = static_cast<uint16_t>(cfg.num_hidden_layers);
    const std::string mpfx = "blk." + std::to_string(ml) + ".";
    add_f32_1d(mpfx + "nextn.enorm.weight", H, ml, 3);
    add_f32_1d(mpfx + "nextn.hnorm.weight", FLAT, ml, 3);
    add_mat_2d(mpfx + "nextn.eh_proj.weight", H, 2ULL * H, ArcjetDType::W4_XE, false, ml, 3);
    add_hc(mpfx + "hc_attn", ml, 3);
    add_hc(mpfx + "hc_ffn", ml, 3);
    add_mat_2d(mpfx + "attn_q.weight", cfg.qsa_num_attention_heads * cfg.qsa_head_dim * 2ULL, H,
               ArcjetDType::W4_XE, false, ml, 3);
    add_mat_2d(mpfx + "attn_k.weight", cfg.qsa_num_kv_heads * cfg.qsa_head_dim, H,
               ArcjetDType::W4_XE, false, ml, 3);
    add_mat_2d(mpfx + "attn_v.weight", cfg.qsa_num_kv_heads * cfg.qsa_head_dim, H,
               ArcjetDType::W4_XE, false, ml, 3);
    add_mat_2d(mpfx + "attn_output.weight", H, cfg.qsa_num_attention_heads * cfg.qsa_head_dim,
               ArcjetDType::W4_XE, false, ml, 3);
    add_f32_1d(mpfx + "attn_q_norm.weight", cfg.qsa_head_dim, ml, 3);
    add_f32_1d(mpfx + "attn_k_norm.weight", cfg.qsa_head_dim, ml, 3);
    add_mat_2d(mpfx + "indexer.q_proj.weight", IDX_H * IDX_D, H, ArcjetDType::W4_XE, false, ml, 3);
    add_mat_2d(mpfx + "indexer.k_proj.weight", IDX_D, H, ArcjetDType::W4_XE, false, ml, 3);
    add_f32_1d(mpfx + "indexer.q_norm.weight", IDX_D, ml, 3);
    add_f32_1d(mpfx + "indexer.k_norm.weight", IDX_D, ml, 3);
    add_mat_2d(mpfx + "ffn_gate_inp.weight", E, H, spec.router_dtype, false, ml, 3);
    add_exp_3d(mpfx + "ffn_gate_exps.weight", E, MI, H, spec.moe_dtype, ml, 3);
    add_exp_3d(mpfx + "ffn_up_exps.weight", E, MI, H, spec.moe_dtype, ml, 3);
    add_exp_3d(mpfx + "ffn_down_exps.weight", E, H, MI, spec.moe_dtype, ml, 3);
    add_f32_1d(mpfx + "ffn_gate_inp_shexp.weight", H, ml, 3);
    add_mat_2d(mpfx + "ffn_gate_shexp.weight", SI, H, ArcjetDType::W4_XE, false, ml, 3);
    add_mat_2d(mpfx + "ffn_up_shexp.weight", SI, H, ArcjetDType::W4_XE, false, ml, 3);
    add_mat_2d(mpfx + "ffn_down_shexp.weight", H, SI, ArcjetDType::W4_XE, false, ml, 3);
    add_f32_1d(mpfx + "nextn.hc_head_norm.weight", FLAT, ml, 3);
    add_mat_2d(mpfx + "nextn.hc_head_down.weight", LR, FLAT, spec.hc_dtype, spec.hc_has_zp, ml, 3);
    add_mat_2d(mpfx + "nextn.hc_head_up.weight", FLAT, LR, spec.hc_dtype, spec.hc_has_zp, ml, 3);
  }

  pack::ArcjetWriter writer(64ULL * 1024 * 1024);
  const std::array<uint8_t, 32> zero_sha{};
  auto r = writer.open(out_path.string(), cfg, /*flags=*/0, zero_sha);
  if (!r.ok()) {
    throw std::runtime_error("ArcjetWriter::open failed: " + r.message());
  }
  std::vector<uint32_t> idxs;
  idxs.reserve(plans.size());
  for (const auto& p : plans) {
    auto ir = writer.add_tensor_plan(p);
    if (!ir.ok()) {
      throw std::runtime_error("ArcjetWriter::add_tensor_plan failed: " + ir.message());
    }
    idxs.push_back(ir.value());
  }
  auto br = writer.begin_arenas();
  if (!br.ok()) {
    throw std::runtime_error("ArcjetWriter::begin_arenas failed: " + br.message());
  }
  for (size_t i = 0; i < plans.size(); ++i) {
    if (plans[i].name == "token_embd.weight" && spec.tok_embd_override != nullptr) {
      auto wr = writer.write_tensor(idxs[i], spec.tok_embd_override->data(),
                                    spec.tok_embd_override->size());
      if (!wr.ok()) {
        throw std::runtime_error("ArcjetWriter::write_tensor failed: " + wr.message());
      }
      continue;
    }
    std::vector<uint8_t> data(static_cast<size_t>(plans[i].byte_size), 0x3Cu);
    auto wr = writer.write_tensor(idxs[i], data.data(), data.size());
    if (!wr.ok()) {
      throw std::runtime_error("ArcjetWriter::write_tensor failed: " + wr.message());
    }
  }
  auto fr = writer.finalize();
  if (!fr.ok()) {
    throw std::runtime_error("ArcjetWriter::finalize failed: " + fr.message());
  }
  return out_path;
}

// ============================================================================
// Slice 1: Req 1 (M=8 router fix, VerifyDispatchPlan, tape cap 16, W4 HC+FP16inj)
//          + T07 SlotPool 809,088/819,200 guard + FP16_XE/W4 HC weight loading
// ============================================================================

ARCJET_TEST(v18_slice1_verify_dispatch_m8_fix_and_xmx_default_off) {
  ScopedEnv env_xmx("ARCJET_MTP_XMX_VERIFY", nullptr);
  ScopedEnv env_simt("ARCJET_WIDE_VERIFY_SIMT", nullptr);
  ScopedEnv env_dense_xmx("ARCJET_WIDE_VERIFY_DENSE_XMX", nullptr);

  const xe::mtp::VerifyDispatchOptions default_opts = xe::mtp::verify_dispatch_options_from_env();
  ASSERT_TRUE(!default_opts.xmx_verify_enabled);  // Zero-quality-reduction locked default!
  ASSERT_EQ(default_opts.prefill_moe_min_m, 8u);

  xe::QuantMatrixView w_router_fp32{};
  w_router_fp32.dtype = ArcjetDType::FP32;
  w_router_fp32.rows = 256u;
  w_router_fp32.cols = 2048u;

  xe::QuantMatrixView w_router_fp16{};
  w_router_fp16.dtype = ArcjetDType::FP16_XE;
  w_router_fp16.rows = 256u;
  w_router_fp16.cols = 2048u;

  xe::QuantMatrixView w_dense_w4{};
  w_dense_w4.dtype = ArcjetDType::W4_XE;
  w_dense_w4.rows = 2048u;
  w_dense_w4.cols = 2048u;
  w_dense_w4.group_size = 32u;

  xe::QuantMatrixView w_moe_gate{};
  w_moe_gate.dtype = ArcjetDType::W4_XE;
  w_moe_gate.rows = 512u;
  w_moe_gate.cols = 2048u;
  w_moe_gate.group_size = 32u;

  xe::QuantMatrixView w_moe_down = w_moe_gate;
  w_moe_down.rows = 2048u;
  w_moe_down.cols = 512u;

  // M=8 FP32 and FP16_XE routers MUST NEVER route to kGemmPrefill or kXmxVerify!
  for (uint32_t m = 2u; m <= 16u; ++m) {
    const auto r_fp32 = resolve_verify_linear_route(w_router_fp32, m, /*is_router=*/true, default_opts);
    const auto r_fp16 = resolve_verify_linear_route(w_router_fp16, m, /*is_router=*/true, default_opts);
    ASSERT_TRUE(r_fp32 != xe::mtp::VerifyLinearRoute::kGemmPrefill);
    ASSERT_TRUE(r_fp32 != xe::mtp::VerifyLinearRoute::kXmxVerify);
    ASSERT_TRUE(r_fp16 != xe::mtp::VerifyLinearRoute::kGemmPrefill);
    ASSERT_TRUE(r_fp16 != xe::mtp::VerifyLinearRoute::kXmxVerify);
  }

  // Specifically M=8 dense + router plan (fixes +33 ms M=8 regression).
  const auto plan_m8 = xe::mtp::plan_verify_dispatch(
      8u, w_router_fp32, w_dense_w4, w_moe_gate, w_moe_gate, w_moe_down, default_opts);
  ASSERT_TRUE(plan_m8.router_route == xe::mtp::VerifyLinearRoute::kSmallM);
  ASSERT_TRUE(plan_m8.dense_route == xe::mtp::VerifyLinearRoute::kSmallM);
  ASSERT_TRUE(plan_m8.moe_route == xe::mtp::VerifyMoeRoute::kGemmPrefill);
  ASSERT_TRUE(!plan_m8.xmx_verify_active);

  // M=5..7 route MoE to 2100 MHz SIMT ExpertUnionV4; M=8 switches to GemmPrefill.
  const auto plan_m5 = xe::mtp::plan_verify_dispatch(
      5u, w_router_fp16, w_dense_w4, w_moe_gate, w_moe_gate, w_moe_down, default_opts);
  ASSERT_TRUE(plan_m5.moe_route == xe::mtp::VerifyMoeRoute::kExpertUnionV4);
  ASSERT_TRUE(plan_m5.router_route == xe::mtp::VerifyLinearRoute::kSmallM);
  for (uint32_t m : {6u, 7u}) {
    const auto pm = xe::mtp::plan_verify_dispatch(
        m, w_router_fp16, w_dense_w4, w_moe_gate, w_moe_gate, w_moe_down, default_opts);
    ASSERT_TRUE(pm.moe_route == xe::mtp::VerifyMoeRoute::kExpertUnionV4);
  }

  // Tape rows cap raised from 5 -> 16 (xe::seq::kDeltaNetTapeMaxRows).
  ASSERT_TRUE(!verify_tape_supports_rows(MtpRollbackMode::kPingPongTape, 0u));
  for (uint32_t m = 1u; m <= 16u; ++m) {
    ASSERT_TRUE(verify_tape_supports_rows(MtpRollbackMode::kPingPongTape, m));
  }
  ASSERT_TRUE(!verify_tape_supports_rows(MtpRollbackMode::kPingPongTape, 17u));
  ASSERT_TRUE(!verify_tape_supports_rows(MtpRollbackMode::kReplaySnapshot, 8u));
}

ARCJET_TEST(v18_slice1_hc_fused_small_m_and_weights_profiles) {
  // 1. v1.8 profile: FP16_XE router + W4_XE(g32) asym HC + separate FP16_XE hc_inject + W4 MoE.
  ScopedEnv env_2lvl("ARCJET_LM_HEAD_2LVL", "0");
  ScopedEnv env_hetero("ARCJET_HETERO_MOE", "0");
  {
    SyntheticV18Spec spec{};
    spec.cfg = make_v18_mini_cfg(/*num_layers=*/4u, /*moe_inter=*/64u, /*num_experts=*/8u);
    spec.router_dtype = ArcjetDType::FP16_XE;
    spec.hc_dtype = ArcjetDType::W4_XE;
    spec.hc_has_zp = true;
    spec.hc_split_fp16_inject = true;
    spec.moe_dtype = ArcjetDType::W4_XE;
    const fs::path path = build_synthetic_v18_arcjet("profile_v18_fp16r_w4asym_hc", spec);

    HostMemoryWeightBackend backend;
    Qwen4Weights weights;
    auto r = weights.load(path.string(), &backend, /*load_mtp=*/true);
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(weights.layers().size(), 4u);
    ASSERT_TRUE(weights.layers()[0].moe.w_router.dtype == ArcjetDType::FP16_XE);
    ASSERT_TRUE(!weights.layers()[0].hc_attn.fused_down_inject);
    ASSERT_TRUE(weights.layers()[0].hc_attn.w_down.dtype == ArcjetDType::W4_XE);
    ASSERT_TRUE(weights.layers()[0].hc_attn.w_down.has_zero_point);
    ASSERT_TRUE(weights.layers()[0].hc_attn.w_inject.dtype == ArcjetDType::FP16_XE);
    ASSERT_TRUE(weights.layers()[0].hc_attn.w_up.dtype == ArcjetDType::W4_XE);
    ASSERT_TRUE(weights.layers()[0].hc_attn.w_up.has_zero_point);
    ASSERT_TRUE(weights.has_mtp());
    ASSERT_TRUE(weights.mtp().moe.w_router.dtype == ArcjetDType::FP16_XE);

    // T04 fused HC mode MUST engage across M = 1..16 for split W4_XE(g32) asym + FP16_XE inject!
    for (uint32_t m = 1u; m <= 16u; ++m) {
      ASSERT_TRUE(hc_fused_small_m_mode(weights.layers()[0].hc_attn, m, /*with_inject=*/true) ==
                  HcFusedSmallMMode::kW4G32Fp16Inj);
    }
    ASSERT_TRUE(hc_fused_small_m_mode(weights.layers()[0].hc_attn, 17u, /*with_inject=*/true) ==
                HcFusedSmallMMode::kUnfused);
  }

  // 2. Existing legacy profile: FP32 router + W8_XE fused hc_down_inject + IQ4_XS_XE MoE.
  {
    SyntheticV18Spec spec{};
    spec.cfg = make_v18_mini_cfg(/*num_layers=*/4u, /*moe_inter=*/256u, /*num_experts=*/8u);
    spec.router_dtype = ArcjetDType::FP32;
    spec.hc_dtype = ArcjetDType::W8_XE;
    spec.hc_has_zp = false;
    spec.hc_split_fp16_inject = false;
    spec.moe_dtype = ArcjetDType::IQ4_XS_XE;
    const fs::path path = build_synthetic_v18_arcjet("profile_legacy_fp32r_w8hc_iq4", spec);

    HostMemoryWeightBackend backend;
    Qwen4Weights weights;
    auto r = weights.load(path.string(), &backend, /*load_mtp=*/true);
    ASSERT_TRUE(r.ok());
    ASSERT_TRUE(weights.layers()[0].moe.w_router.dtype == ArcjetDType::FP32);
    ASSERT_TRUE(weights.layers()[0].hc_attn.fused_down_inject);
    ASSERT_TRUE(weights.layers()[0].hc_attn.w_down_inject.dtype == ArcjetDType::W8_XE);
    ASSERT_TRUE(weights.layers()[0].moe.w_exp_gate.dtype == ArcjetDType::IQ4_XS_XE);
    for (uint32_t m = 1u; m <= 16u; ++m) {
      ASSERT_TRUE(hc_fused_small_m_mode(weights.layers()[0].hc_attn, m, /*with_inject=*/true) ==
                  HcFusedSmallMMode::kW8G32Fp16Inj);
    }
  }
}

ARCJET_TEST(v18_slice1_t07_slot_pool_809088_819200_speculative_clamp) {
  // Reproduces the exact 809,088 / 819,200 near-capacity pool boundary crash fixed by T07!
  constexpr uint32_t kPoolRows = 819200u;
  constexpr uint32_t kSlotBase = 809088u;
  constexpr uint32_t kSlotRows = kPoolRows - kSlotBase;  // 10,112 rows left in pool

  // 8 rows remaining before hitting 819,200 -> requesting B=16 MUST clamp strictly to 8!
  ASSERT_EQ(safe_speculative_verify_budget(kSlotBase, kSlotRows, kSlotRows - 8u, kPoolRows, 16u),
            8u);
  // Corrupted/oversized slot (`slot_base + slot_rows > pool_rows`) MUST fail closed (0)!
  ASSERT_EQ(safe_speculative_verify_budget(kSlotBase, 32768u, kSlotRows - 8u, kPoolRows, 16u), 0u);
  // Wide copy block M=33 near boundary clamps cleanly to 3.
  ASSERT_EQ(safe_speculative_verify_budget(kSlotBase, kSlotRows, kSlotRows - 3u, kPoolRows, 33u),
            3u);
  // Exact boundary (seq_len == slot_rows or slot_base + seq_len == pool_rows) -> 0!
  ASSERT_EQ(safe_speculative_verify_budget(kSlotBase, kSlotRows, kSlotRows, kPoolRows, 16u), 0u);
  ASSERT_EQ(safe_speculative_verify_budget(kPoolRows, 4096u, 0u, kPoolRows, 16u), 0u);
  // Normal roomy slot keeps requested M unchanged.
  ASSERT_EQ(safe_speculative_verify_budget(0u, 200000u, 1024u, kPoolRows, 16u), 16u);
}

// ============================================================================
// Slice 2: Req 2 (TreeWY + HCW_LAZY double-buffered tape + mandatory flush +
//          Compact Split-S 200K Tree QSA + lossless QSA_SKIP boundary)
// ============================================================================

ARCJET_TEST(v18_slice2_treewy_hcw_lazy_state_machine_and_idempotent_flush) {
  // Env parsers: default ON = true; explicit false spellings disable.
  ASSERT_TRUE(parse_treewy_env(nullptr));
  ASSERT_TRUE(parse_treewy_env("1", false));
  ASSERT_TRUE(!parse_treewy_env("0", true));
  ASSERT_TRUE(!parse_treewy_env("false", true));

  ASSERT_TRUE(parse_hcw_lazy_env(nullptr));
  ASSERT_TRUE(parse_hcw_lazy_env("on", false));
  ASSERT_TRUE(!parse_hcw_lazy_env("off", true));

  ASSERT_TRUE(parse_qsa_skip_env(nullptr));
  ASSERT_TRUE(parse_qsa_skip_env("true", false));
  ASSERT_TRUE(!parse_qsa_skip_env("0", true));

  // Double-buffered LazyDeltaNetState: non-aliasing tape slots across consecutive steps.
  LazyDeltaNetState st{};
  ASSERT_TRUE(!st.has_pending());
  ASSERT_EQ(st.active_slot, 0u);
  ASSERT_EQ(st.flush_count, 0u);

  // Idempotent flush when nothing pending -> false, no-op.
  ASSERT_TRUE(!st.mark_flushed());
  ASSERT_EQ(st.flush_count, 0u);

  // Step 1 writes tape slot 0 and defers commit (commit_n=4, path=0->1->3->7).
  const uint32_t slot1 = st.active_slot;
  st.defer_commit(4u, 0x00007310u, 0xFFFFFFFFu);
  ASSERT_TRUE(st.has_pending());
  ASSERT_EQ(st.pending_slot, slot1);
  ASSERT_EQ(st.pending_commit_n, 4u);
  ASSERT_EQ(st.pending_path_lo, 0x00007310u);
  // Active slot MUST have flipped so Step 2 writes slot 1 without aliasing pending slot 0!
  ASSERT_TRUE(st.active_slot != st.pending_slot);
  ASSERT_EQ(st.active_slot, 1u);

  // Step 2 fuses pending slot 0 inside deltanet_tree_wy_lazy, then defers Step 2's slot 1.
  st.consume_in_fused_verify();
  ASSERT_TRUE(!st.has_pending());
  const uint32_t slot2 = st.active_slot;
  ASSERT_EQ(slot2, 1u);
  st.defer_commit(2u, 0xFFFFFF20u, 0xFFFFFFFFu);
  ASSERT_TRUE(st.has_pending());
  ASSERT_EQ(st.pending_slot, 1u);
  ASSERT_EQ(st.active_slot, 0u);

  // Mandatory flush at turn boundary / slot park / checkpoint capture / rewind.
  ASSERT_TRUE(st.mark_flushed());
  ASSERT_TRUE(!st.has_pending());
  ASSERT_EQ(st.flush_count, 1u);
  // Repeated flush is strictly idempotent.
  ASSERT_TRUE(!st.mark_flushed());
  ASSERT_EQ(st.flush_count, 1u);
}

ARCJET_TEST(v18_slice2_qsa_skip_lossless_boundary_and_long_ctx_idx_k_guard) {
  // 1. Short-context conversation (`max_seq_len <= 2048`): both idx_q/scoring AND idx_k can skip!
  {
    const auto d = plan_qsa_skip(/*pos0=*/2040u, /*B=*/8u, /*budget=*/2048u,
                                 /*max_seq_len=*/2048u, /*env_enabled=*/true,
                                 /*include_tree_pools=*/true);
    ASSERT_TRUE(d.skip_idx_q_and_score);
    ASSERT_TRUE(d.skip_idx_k_proj);
    ASSERT_EQ(d.use_compact_arg, 0u);
  }
  // 2. Long-context conversation (`max_seq_len = 200000 > 2048`) currently at pos0=2040, B=8:
  //    idx_q + scoring skip (100% lossless), while idx_k MUST still populate pools [0..511]
  //    so crossing pos=2048 never sees uninitialized indexer pools!
  {
    const auto d = plan_qsa_skip(/*pos0=*/2040u, /*B=*/8u, /*budget=*/2048u,
                                 /*max_seq_len=*/200000u, /*env_enabled=*/true,
                                 /*include_tree_pools=*/true);
    ASSERT_TRUE(d.skip_idx_q_and_score);
    ASSERT_TRUE(!d.skip_idx_k_proj);
    ASSERT_EQ(d.use_compact_arg, 0u);
  }
  // 3. Exact boundary crossing (`pos0 + B = 2049 > 2048`): QSA_SKIP turns OFF, compact tree ON!
  {
    const auto d = plan_qsa_skip(/*pos0=*/2041u, /*B=*/8u, /*budget=*/2048u,
                                 /*max_seq_len=*/200000u, /*env_enabled=*/true,
                                 /*include_tree_pools=*/true);
    ASSERT_TRUE(!d.skip_idx_q_and_score);
    ASSERT_TRUE(!d.skip_idx_k_proj);
    ASSERT_EQ(d.use_compact_arg, 2u);
  }
  // 4. Env kill-switch (`ARCJET_QSA_SKIP=0`): forces indexer path even below 2048.
  {
    const auto d = plan_qsa_skip(/*pos0=*/64u, /*B=*/4u, /*budget=*/2048u,
                                 /*max_seq_len=*/2048u, /*env_enabled=*/false,
                                 /*include_tree_pools=*/false);
    ASSERT_TRUE(!d.skip_idx_q_and_score);
    ASSERT_TRUE(!d.skip_idx_k_proj);
    ASSERT_EQ(d.use_compact_arg, 1u);
  }
}

// ============================================================================
// Slice 3: Req 3 (TwoLevelScreenedHead for Backbone 248K & blk.40 16384 draft,
//          ARCJET_LM_HEAD_2LVL=1 default & 0 fallback, K2=64/128, top-32 outliers)
// ============================================================================

ARCJET_TEST(v18_slice3_two_level_head_weights_load_fallback_and_recalibration) {
  ScopedEnv env_hetero("ARCJET_HETERO_MOE", "0");
  SyntheticV18Spec spec{};
  spec.cfg = make_v18_mini_cfg(/*num_layers=*/4u, /*moe_inter=*/64u, /*num_experts=*/8u,
                               /*vocab_size=*/256u);
  const fs::path path = build_synthetic_v18_arcjet("two_level_head_weights", spec);

  // 1. Default (`ARCJET_LM_HEAD_2LVL` unset -> Auto!) resolves to CpuTmac on AVX2/CPU-only hosts
  //    and skips allocating/uploading the ~240 MiB GPU TwoLevelHead device buffers!
  uint64_t auto_vram_bytes = 0ULL;
  {
    ScopedEnv env_2lvl("ARCJET_LM_HEAD_2LVL", nullptr);
    HostMemoryWeightBackend backend;
    Qwen4Weights weights;
    auto r = weights.load(path.string(), &backend, /*load_mtp=*/true);
    ASSERT_TRUE(r.ok());
    ASSERT_TRUE(weights.has_two_level_lm_head());
#ifdef ARCJET_ENABLE_GPU
    constexpr bool kGpuBuild = true;
#else
    constexpr bool kGpuBuild = false;
#endif
    const auto planned = xe::gemv::plan_two_level_load_backend(
        xe::gemv::TwoLevelHeadBackend::Auto, xe::gemv::two_level_head_host_has_avx2(), kGpuBuild);
    ASSERT_EQ(static_cast<int>(planned),
              static_cast<int>(xe::gemv::TwoLevelHeadBackend::CpuTmac));
    ASSERT_TRUE(weights.has_two_level_lm_head_cpu());
    ASSERT_TRUE(!weights.has_two_level_lm_head_gpu());
    ASSERT_TRUE(weights.two_level_lm_head() != nullptr);
    ASSERT_EQ(weights.two_level_lm_head()->packed_host().h1_gpu_bits.size(), 0u);
    auto_vram_bytes = backend.live_allocated_bytes();
    ASSERT_EQ(weights.two_level_lm_head()->config().V, 256u);
    ASSERT_EQ(weights.two_level_lm_head()->config().H, 256u);
    ASSERT_EQ(weights.two_level_lm_head()->config().K2, xe::gemv::kTwoLevelDefaultK2Greedy);
    ASSERT_EQ(weights.two_level_lm_head()->config().max_k2, xe::gemv::kTwoLevelDefaultK2Sampled);

    // Empirical top-32 outlier channel calibration updates outlier_cols to exact top-32 RMS dims.
    std::vector<float> calib(4u * 256u, 0.01f);
    for (uint32_t s = 0u; s < 4u; ++s) {
      for (uint32_t j = 0u; j < 32u; ++j) {
        calib[s * 256u + (j * 7u + 3u)] = 50.0f;  // 32 deterministic outlier channels
      }
    }
    auto cr = weights.recalibrate_two_level_lm_head_outliers(calib.data(), 4u);
    ASSERT_TRUE(cr.ok());
    const auto& out_cols = weights.two_level_lm_head()->packed_host().outlier_cols;
    ASSERT_EQ(out_cols.size(), 32u);
    for (uint32_t j = 0u; j < 32u; ++j) {
      ASSERT_EQ(out_cols[j], j * 7u + 3u);
    }

    // Score M=4 verify rows via score_verify_rows_two_level_cpu (greedy K2=64 & sampled K2=128).
    std::vector<float> X(4u * 256u, 0.1f);
    for (uint32_t m = 0u; m < 4u; ++m) X[m * 256u + m] = 2.0f;
    uint32_t argmax_ids[4] = {};
    const uint32_t forced_ids[4] = {17u, 42u, 99u, 200u};
    xe::gemv::TokenSelectTopKOutput topk_rows[4]{};

    ASSERT_EQ(two_level_head_k2_for_mode(/*is_greedy=*/true, 0u), 64u);
    ASSERT_EQ(two_level_head_k2_for_mode(/*is_greedy=*/false, 64u), 128u);

    auto sr_g = score_verify_rows_two_level_cpu(*weights.two_level_lm_head(), X.data(), 4u,
                                                /*is_greedy=*/true, nullptr, argmax_ids, nullptr);
    ASSERT_TRUE(sr_g.ok());
    for (uint32_t m = 0u; m < 4u; ++m) ASSERT_TRUE(argmax_ids[m] < 256u);

    auto sr_s = score_verify_rows_two_level_cpu(*weights.two_level_lm_head(), X.data(), 4u,
                                                /*is_greedy=*/false, forced_ids, argmax_ids,
                                                topk_rows);
    ASSERT_TRUE(sr_s.ok());
    for (uint32_t m = 0u; m < 4u; ++m) {
      ASSERT_EQ(topk_rows[m].header.count, 128u);
      bool found_forced = false;
      for (uint32_t k = 0u; k < topk_rows[m].header.count; ++k) {
        if (topk_rows[m].candidates[k].id == forced_ids[m]) {
          found_forced = true;
          break;
        }
      }
      ASSERT_TRUE(found_forced);
    }
  }

  // 1b. Explicit `ARCJET_LM_HEAD_2LVL=cpu` matches Auto VRAM exactly, while explicit `gpu`
  //     uploads GPU sidecar buffers and skips CPU tables!
  {
    ScopedEnv env_2lvl("ARCJET_LM_HEAD_2LVL", "cpu");
    HostMemoryWeightBackend backend;
    Qwen4Weights weights;
    ASSERT_TRUE(weights.load(path.string(), &backend, /*load_mtp=*/true).ok());
    ASSERT_TRUE(weights.has_two_level_lm_head_cpu());
    ASSERT_TRUE(!weights.has_two_level_lm_head_gpu());
    ASSERT_EQ(backend.live_allocated_bytes(), auto_vram_bytes);
  }
  {
    ScopedEnv env_2lvl("ARCJET_LM_HEAD_2LVL", "gpu");
    HostMemoryWeightBackend backend;
    Qwen4Weights weights;
    ASSERT_TRUE(weights.load(path.string(), &backend, /*load_mtp=*/true).ok());
    ASSERT_TRUE(!weights.has_two_level_lm_head_cpu());
    ASSERT_TRUE(weights.has_two_level_lm_head_gpu());
    ASSERT_TRUE(backend.live_allocated_bytes() > auto_vram_bytes);
    ASSERT_EQ(static_cast<int>(xe::gemv::resolve_two_level_backend(
                  weights.two_level_lm_head_backend(), weights.has_two_level_lm_head_cpu(),
                  weights.has_two_level_lm_head_gpu())),
              static_cast<int>(xe::gemv::TwoLevelHeadBackend::GpuXe));
  }

  // 2. Clean `ARCJET_LM_HEAD_2LVL=0` fallback disables TwoLevelScreenedHead cleanly.
  {
    ScopedEnv env_2lvl("ARCJET_LM_HEAD_2LVL", "0");
    HostMemoryWeightBackend backend;
    Qwen4Weights weights;
    auto r = weights.load(path.string(), &backend, /*load_mtp=*/false);
    ASSERT_TRUE(r.ok());
    ASSERT_TRUE(!weights.has_two_level_lm_head());
    ASSERT_TRUE(!weights.has_two_level_lm_head_cpu());
    ASSERT_TRUE(!weights.has_two_level_lm_head_gpu());
    ASSERT_TRUE(weights.two_level_lm_head() == nullptr);
  }

  // 3. `blk.40` draft head configuration (`MTP_SCREEN_V=16384`, `K1=512`, `K2=32`).
  {
    const auto dcfg = two_level_draft_head_config(/*vocab_rows=*/40288u, /*hidden_size=*/2048u);
    ASSERT_EQ(dcfg.V, 16384u);
    ASSERT_EQ(dcfg.H, 2048u);
    ASSERT_EQ(dcfg.K1, 512u);
    ASSERT_EQ(dcfg.K2, 32u);
    ASSERT_EQ(dcfg.top_outl, 32u);

    const auto small_dcfg = two_level_draft_head_config(/*vocab_rows=*/256u, /*hidden_size=*/256u);
    ASSERT_EQ(small_dcfg.V, 256u);
    ASSERT_EQ(small_dcfg.K1, 256u);
    ASSERT_EQ(small_dcfg.K2, 32u);
  }
}

// ============================================================================
// Slice 4: Req 4 (`{1, 19, 37}` 4-Stream Mean Tap + `Eagle3CpuDrafter` async fc
//          overlap + 3-stage `ARCJET_NGRAM_CASCADE` + `blk.40` fallback +
//          `AJTRAC01` `--dump-eagle3-traces`)
// ============================================================================

struct SynthE3WireSpec {
  uint32_t H = 128u;
  uint32_t d = 128u;
  uint32_t nl = 2u;
  uint32_t NH = 4u;
  uint32_t NKV = 2u;
  uint32_t HD = 32u;
  uint32_t I = 256u;
  uint32_t V = 128u;
  std::array<uint32_t, 3> aux_1based = {2u, 20u, 38u};
  uint32_t seed = 2026u;
};

struct E3RawEnt {
  std::string name;
  uint32_t type = 0u;
  uint32_t rows = 0u;
  uint32_t cols = 0u;
  std::vector<uint8_t> bytes;
};

inline float e3_det_w(uint32_t seed, size_t idx, float scale) {
  uint64_t x = static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL +
               static_cast<uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 30u;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27u;
  x *= 0x94D049BB133111EBULL;
  x ^= x >> 31u;
  const double u = static_cast<double>(x & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL);
  return static_cast<float>((u * 2.0 - 1.0) * static_cast<double>(scale));
}

void e3_add_q8(std::vector<E3RawEnt>& ents,
               const std::string& base,
               uint32_t rows,
               uint32_t cols,
               uint32_t seed) {
  const uint32_t rpad = ((rows + 63u) / 64u) * 64u;
  const uint32_t nt = cols / 128u;
  std::vector<uint8_t> q(static_cast<size_t>(rpad) * cols, 0u);
  std::vector<float> gs(static_cast<size_t>(rpad) * nt, 1.0f);
  for (uint32_t r = 0u; r < rows; ++r) {
    for (uint32_t t = 0u; t < nt; ++t) {
      float amax = 0.0f;
      float tile[128];
      for (uint32_t c = 0u; c < 128u; ++c) {
        tile[c] = e3_det_w(seed, static_cast<size_t>(r) * cols + t * 128u + c, 0.3f);
        amax = std::max(amax, std::fabs(tile[c]));
      }
      const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      gs[static_cast<size_t>(r) * nt + t] = sc;
      for (uint32_t c = 0u; c < 128u; ++c) {
        const float v = std::clamp(std::nearbyint(tile[c] * inv), -127.0f, 127.0f);
        q[static_cast<size_t>(r) * cols + t * 128u + c] =
            static_cast<uint8_t>(static_cast<int8_t>(v));
      }
    }
  }
  ents.push_back({base + ".q8", 4u, rows, cols, std::move(q)});
  std::vector<uint8_t> gsb(gs.size() * sizeof(float));
  std::memcpy(gsb.data(), gs.data(), gsb.size());
  ents.push_back({base + ".gs", 1u, rows, cols, std::move(gsb)});
}

void e3_add_n4(std::vector<E3RawEnt>& ents,
               const std::string& base,
               uint32_t rows,
               uint32_t cols,
               uint32_t seed) {
  const uint32_t rpad = ((rows + 63u) / 64u) * 64u;
  const uint32_t nt = cols / 128u;
  const uint32_t nrb = rpad / 64u;
  std::vector<uint8_t> n4(static_cast<size_t>(nrb) * nt * 4096u, 0u);
  std::vector<float> gs(static_cast<size_t>(nrb) * nt * 64u, 0.0f);
  for (uint32_t r = 0u; r < rows; ++r) {
    const uint32_t rb = r / 64u;
    const uint32_t rl = r % 64u;
    for (uint32_t t = 0u; t < nt; ++t) {
      float amax = 0.0f;
      float tile[128];
      for (uint32_t c = 0u; c < 128u; ++c) {
        tile[c] = e3_det_w(seed, static_cast<size_t>(r) * cols + t * 128u + c, 0.3f);
        amax = std::max(amax, std::fabs(tile[c]));
      }
      const float sc = (amax > 0.0f) ? (amax / 7.5f) : 1.0f;
      gs[(static_cast<size_t>(rb) * nt + t) * 64u + rl] = 0.5f * sc;
      uint8_t j[128];
      for (uint32_t c = 0u; c < 128u; ++c) {
        j[c] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::floor(tile[c] / sc + 8.0f)), 0, 15));
      }
      uint8_t* dst =
          n4.data() + (static_cast<size_t>(rb) * nt + t) * 4096u + static_cast<size_t>(rl) * 64u;
      for (uint32_t i = 0u; i < 64u; ++i) {
        dst[i] = static_cast<uint8_t>((j[i] & 0xFu) | ((j[64u + i] & 0xFu) << 4u));
      }
    }
  }
  ents.push_back({base + ".n4", 0u, rows, cols, std::move(n4)});
  std::vector<uint8_t> gsb(gs.size() * sizeof(float));
  std::memcpy(gsb.data(), gs.data(), gsb.size());
  ents.push_back({base + ".gs", 1u, rows, cols, std::move(gsb)});
}

void e3_add_f32(std::vector<E3RawEnt>& ents, const std::string& name, uint32_t len, float base) {
  std::vector<float> v(len, base);
  std::vector<uint8_t> b(v.size() * sizeof(float));
  std::memcpy(b.data(), v.data(), b.size());
  ents.push_back({name, 1u, len, 1u, std::move(b)});
}

std::vector<uint8_t> build_mini_e3l4_v2(const SynthE3WireSpec& sp) {
  std::vector<E3RawEnt> ents;
  uint32_t s = sp.seed;
  e3_add_q8(ents, "fc", sp.d, 3u * sp.H, s += 73u);
  const uint32_t QD = sp.NH * sp.HD;
  const uint32_t KVD = sp.NKV * sp.HD;
  for (uint32_t l = 0u; l < sp.nl; ++l) {
    const std::string pfx = "L" + std::to_string(l) + ".";
    const uint32_t cin = (l == 0u) ? (sp.H + sp.d) : sp.d;
    e3_add_n4(ents, pfx + "q", QD, cin, s += 73u);
    e3_add_n4(ents, pfx + "k", KVD, cin, s += 73u);
    e3_add_n4(ents, pfx + "v", KVD, cin, s += 73u);
    e3_add_n4(ents, pfx + "o", sp.d, QD, s += 73u);
    e3_add_n4(ents, pfx + "gate", sp.I, sp.d, s += 73u);
    e3_add_n4(ents, pfx + "up", sp.I, sp.d, s += 73u);
    e3_add_n4(ents, pfx + "down", sp.d, sp.I, s += 73u);
  }
  e3_add_n4(ents, "lm_head", sp.V, sp.d, s += 73u);
  e3_add_f32(ents, "L0.input_layernorm", sp.H, 0.9f);
  e3_add_f32(ents, "L0.hidden_norm", sp.d, 0.9f);
  e3_add_f32(ents, "L0.post_attention_layernorm", sp.d, 0.9f);
  for (uint32_t l = 1u; l < sp.nl; ++l) {
    const std::string pfx = "L" + std::to_string(l) + ".";
    e3_add_f32(ents, pfx + "input_layernorm", sp.d, 0.9f);
    e3_add_f32(ents, pfx + "post_attention_layernorm", sp.d, 0.9f);
  }
  e3_add_f32(ents, "norm", sp.d, 0.95f);

  std::vector<uint32_t> d2t(sp.V);
  for (uint32_t i = 0u; i < sp.V; ++i) d2t[i] = i;
  std::vector<uint8_t> d2tb(d2t.size() * sizeof(uint32_t));
  std::memcpy(d2tb.data(), d2t.data(), d2tb.size());
  ents.push_back({"d2t", 2u, sp.V, 1u, std::move(d2tb)});

  uint32_t h[32]{};
  h[0] = 2u;
  h[1] = 32u;
  h[2] = sp.H;
  h[3] = sp.d;
  h[4] = sp.nl;
  h[5] = sp.aux_1based[0];
  h[6] = sp.aux_1based[1];
  h[7] = sp.aux_1based[2];
  h[8] = sp.V;
  h[11] = 1u | 4u;
  const float theta = 1e6f, eps = 1e-6f;
  std::memcpy(&h[14], &theta, 4u);
  std::memcpy(&h[15], &eps, 4u);
  for (uint32_t l = 0u; l < sp.nl; ++l) {
    h[16u + 4u * l + 0u] = sp.NH;
    h[16u + 4u * l + 1u] = sp.NKV;
    h[16u + 4u * l + 2u] = sp.HD;
    h[16u + 4u * l + 3u] = sp.I;
  }

  const uint32_t n_ent = static_cast<uint32_t>(ents.size());
  uint64_t off = 8ULL + 128ULL + static_cast<uint64_t>(n_ent) * 96ULL;
  std::vector<uint64_t> offsets(n_ent);
  for (uint32_t i = 0u; i < n_ent; ++i) {
    off = (off + 63ULL) & ~63ULL;
    offsets[i] = off;
    off += ents[i].bytes.size();
  }
  std::vector<uint8_t> bin(static_cast<size_t>(off), 0u);
  std::memcpy(bin.data(), "E3L4", 4u);
  std::memcpy(bin.data() + 4u, &n_ent, 4u);
  std::memcpy(bin.data() + 8u, h, sizeof(h));
  struct DiskEnt {
    char name[64];
    uint32_t type, rows, cols, pad;
    uint64_t off, bytes;
  };
  for (uint32_t i = 0u; i < n_ent; ++i) {
    DiskEnt de{};
    std::strncpy(de.name, ents[i].name.c_str(), sizeof(de.name) - 1u);
    de.type = ents[i].type;
    de.rows = ents[i].rows;
    de.cols = ents[i].cols;
    de.off = offsets[i];
    de.bytes = ents[i].bytes.size();
    std::memcpy(bin.data() + 136u + static_cast<size_t>(i) * 96u, &de, sizeof(de));
    std::memcpy(bin.data() + offsets[i], ents[i].bytes.data(), ents[i].bytes.size());
  }
  return bin;
}

ARCJET_TEST(v18_slice4_eagle3_tap_layers_async_fc_and_tok_embd_host_read) {
  // 1. Dynamic tap resolution: Qwen4 40-layer default is {1, 19, 37} independent of ple_layer_id!
  {
    const auto taps_default = resolve_eagle3_tap_layers(/*num_hidden_layers=*/40u, nullptr);
    ASSERT_EQ(taps_default[0], 1u);
    ASSERT_EQ(taps_default[1], 19u);
    ASSERT_EQ(taps_default[2], 37u);

    Eagle3HeaderInfo custom_hdr{};
    custom_hdr.aux_layers_1based = {3u, 15u, 36u};
    const auto taps_hdr = resolve_eagle3_tap_layers(40u, &custom_hdr);
    ASSERT_EQ(taps_hdr[0], 2u);
    ASSERT_EQ(taps_hdr[1], 14u);
    ASSERT_EQ(taps_hdr[2], 35u);

    const auto taps_mini = resolve_eagle3_tap_layers(4u, nullptr);
    ASSERT_TRUE(taps_mini[0] < 4u && taps_mini[1] < 4u && taps_mini[2] < 4u);
    ASSERT_TRUE(taps_mini[0] <= taps_mini[1] && taps_mini[1] <= taps_mini[2]);
  }

  // 2. 4-stream mean tap + Eagle3CpuDrafter async submit_fc_async (FcWaitGuard) + HybridCandidateTree
  SynthE3WireSpec sp{};
  const auto e3_bin = build_mini_e3l4_v2(sp);
  Eagle3HostCallbacks host{};
  host.expected_hidden_size = sp.H;
  host.embed_cb = [&](uint32_t tok, float* out) {
    for (uint32_t i = 0u; i < sp.H; ++i) {
      out[i] = 0.2f * std::sin(static_cast<float>(tok * 13u + i * 7u) * 0.05f);
    }
  };
  Eagle3Config ecfg{};
  ecfg.isa = Eagle3Isa::kScalar;
  ecfg.pin_policy = Eagle3PinPolicy::kUnpinned;
  ecfg.num_threads = 2u;
  ecfg.screen_top_n = 0u;
  ecfg.tree.kmax = 4u;

  Eagle3CpuDrafter drafter;
  auto lr = drafter.load_from_memory(e3_bin.data(), e3_bin.size(), host, ecfg);
  ASSERT_TRUE(lr.ok());

  std::vector<float> hc1(4u * sp.H, 1.0f);
  std::vector<float> hc19(4u * sp.H, 2.0f);
  std::vector<float> hc37(4u * sp.H, 3.0f);
  std::vector<float> aux_3h(3u * sp.H, 0.0f);
  compute_backbone_aux_tap(hc1.data(), hc19.data(), hc37.data(), sp.H, aux_3h.data());
  ASSERT_NEAR(aux_3h[0], 1.0f, 1e-5f);
  ASSERT_NEAR(aux_3h[sp.H], 2.0f, 1e-5f);
  ASSERT_NEAR(aux_3h[2u * sp.H], 3.0f, 1e-5f);

  {
    auto sr = drafter.submit_fc_async(aux_3h.data(), 1u, /*base_pos=*/0u);
    ASSERT_TRUE(sr.ok());
    FcWaitGuard guard(drafter);
    ASSERT_TRUE(guard.wait_now().ok());
  }
  ASSERT_TRUE(drafter.push_aux(aux_3h.data(), 1u).ok());
  ASSERT_TRUE(drafter.push_aux(aux_3h.data(), 1u).ok());

  const uint32_t hist[3] = {5u, 11u, 17u};
  DraftTreeProposal prop{};
  MtpRootCandidates root{};
  root.valid = true;
  root.count = 2u;
  root.ids = {23u, 29u, 0u};
  root.probs = {0.55f, 0.25f, 0.0f};
  ASSERT_TRUE(drafter.propose_tree(hist, 3u, &root, /*max_draft=*/6u, prop).ok());
  ASSERT_TRUE(prop.active_b >= 2u && prop.active_b <= kDraftTreeMaxNodes);

  const HybridCandidateTree htree = draft_tree_proposal_to_hybrid(prop, /*max_rem=*/16u);
  ASSERT_EQ(htree.active_b, prop.active_b);
  ASSERT_EQ(htree.tokens[0], 17u);
  ASSERT_EQ(htree.parent[0], -1);
  ASSERT_EQ(htree.ancestor_mask[0], 1u);
  for (uint32_t i = 1u; i < htree.active_b; ++i) {
    ASSERT_TRUE(htree.parent[i] >= 0 && static_cast<uint32_t>(htree.parent[i]) < i);
    ASSERT_EQ(htree.depth[i], htree.depth[htree.parent[i]] + 1u);
  }

  // 3. Host on-demand `Qwen4Weights::read_tok_embd_row` reads W8_XE rows without full RAM copy.
  ScopedEnv env_2lvl("ARCJET_LM_HEAD_2LVL", "0");
  ScopedEnv env_hi6("ARCJET_LM_HEAD_HI6", "0");
  ScopedEnv env_hetero("ARCJET_HETERO_MOE", "0");
  SyntheticV18Spec wspec{};
  wspec.cfg = make_v18_mini_cfg(/*num_layers=*/4u, /*moe_inter=*/64u, /*num_experts=*/8u,
                                /*vocab_size=*/128u);
  const fs::path wpath = build_synthetic_v18_arcjet("tok_embd_host_read", wspec);
  HostMemoryWeightBackend backend;
  Qwen4Weights weights;
  ASSERT_TRUE(weights.load(wpath.string(), &backend, /*load_mtp=*/false).ok());
  std::vector<float> row_a(wspec.cfg.hidden_size, 0.0f);
  std::vector<float> row_b(wspec.cfg.hidden_size, 0.0f);
  ASSERT_TRUE(weights.read_tok_embd_row(7u, row_a.data()).ok());
  ASSERT_TRUE(weights.read_tok_embd_row(7u, row_b.data()).ok());
  for (uint32_t i = 0u; i < wspec.cfg.hidden_size; ++i) {
    ASSERT_EQ(row_a[i], row_b[i]);
  }
}

ARCJET_TEST(v18_slice4_ngram_cascade_3stage_and_blk40_fallback_tv0) {
  ASSERT_TRUE(parse_ngram_cascade_env(nullptr, true));
  ASSERT_TRUE(parse_ngram_cascade_env("1", false));
  ASSERT_TRUE(!parse_ngram_cascade_env("0", true));
  ASSERT_TRUE(!parse_ngram_cascade_env("off", true));

  SynthE3WireSpec sp{};
  const auto e3_bin = build_mini_e3l4_v2(sp);
  Eagle3HostCallbacks host{};
  host.expected_hidden_size = sp.H;
  host.embed_cb = [&](uint32_t tok, float* out) {
    for (uint32_t i = 0u; i < sp.H; ++i) {
      out[i] = 0.15f * std::cos(static_cast<float>(tok * 11u + i * 5u) * 0.03f);
    }
  };
  Eagle3Config ecfg{};
  ecfg.isa = Eagle3Isa::kScalar;
  ecfg.pin_policy = Eagle3PinPolicy::kUnpinned;
  ecfg.num_threads = 2u;
  ecfg.screen_top_n = 0u;
  ecfg.tree.kmax = 4u;
  Eagle3CpuDrafter drafter;
  ASSERT_TRUE(drafter.load_from_memory(e3_bin.data(), e3_bin.size(), host, ecfg).ok());

  std::vector<float> aux_3h(3u * sp.H, 0.25f);
  for (int i = 0; i < 40; ++i) ASSERT_TRUE(drafter.push_aux(aux_3h.data(), 1u).ok());

  // Stage 0: high EMA (>= 0.70) + >= 8-token suffix match -> bypasses BOTH blk.40 and Eagle3!
  {
    NgramCascade cascade;
    cascade.set_ema(0.85);
    std::vector<uint32_t> hist = {
        10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 99u,
        10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u};
    V18CascadeContext cctx{};
    cctx.cur_token = hist.back();
    cctx.history = hist.data();
    cctx.history_len = hist.size();
    cctx.max_rem = 16u;
    cctx.ngram_cascade_enabled = true;

    auto res = propose_v18_cascade_tree(
        cctx, cascade, &drafter,
        [](MtpRootCandidates&, xe::gemv::TokenSelectTopKOutput*) {
          return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "blk.40 must not run in Stage 0");
        },
        [](uint32_t, uint32_t*, uint32_t*) {
          return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "fallback must not run in Stage 0");
        });
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res.value().stage, NgramStage::kStage0PreMtp);
    ASSERT_EQ(res.value().blk40_calls, 0u);
    ASSERT_TRUE(!res.value().used_eagle3);
    ASSERT_TRUE(res.value().skipped_mtp_draft);
    ASSERT_EQ(res.value().tree.active_b, 15u);  // root(17) + 14 verbatim Stage-0 continuation tokens
    ASSERT_EQ(res.value().tree.tokens[1], 18u);
    ASSERT_EQ(res.value().tree.tokens[6], 23u);
  }

  // Stage 1.5: EMA=0.55 (< 0.70 so Stage 0 skips), 1-step blk.40 predicts tok=26 (p1=0.65 >= 0.45),
  // matching 6-token suffix [21,22,23,24,25,26] -> continuation [27,28,29,30] without Eagle3!
  {
    NgramCascade cascade;
    cascade.set_ema(0.55);
    std::vector<uint32_t> hist = {
        21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u, 30u, 31u, 98u,
        21u, 22u, 23u, 24u, 25u};
    V18CascadeContext cctx{};
    cctx.cur_token = hist.back();
    cctx.history = hist.data();
    cctx.history_len = hist.size();
    cctx.max_rem = 16u;
    cctx.ngram_cascade_enabled = true;

    auto res = propose_v18_cascade_tree(
        cctx, cascade, &drafter,
        [](MtpRootCandidates& root, xe::gemv::TokenSelectTopKOutput*) {
          root.valid = true;
          root.count = 1u;
          root.ids[0] = 26u;
          root.probs[0] = 0.65f;
          return Result<void>::Ok();
        },
        [](uint32_t, uint32_t*, uint32_t*) {
          return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "fallback must not run in Stage 1.5");
        });
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res.value().stage, NgramStage::kStage15PostMtp);
    ASSERT_EQ(res.value().blk40_calls, 1u);
    ASSERT_TRUE(!res.value().used_eagle3);
    ASSERT_TRUE(res.value().tree.active_b >= 6u);
    ASSERT_EQ(res.value().tree.tokens[1], 26u);
    ASSERT_EQ(res.value().tree.tokens[2], 27u);
  }

  // Stage 2 (Eagle3CpuDrafter) + Stage 3 (Leaf N-gram Graft) + exact TV==0.0 sampled verification!
  {
    drafter.reset();
    NgramCascade cascade;
    cascade.set_ema(0.48);
    std::vector<uint32_t> seed_hist = {41u, 42u, 43u, 44u};
    for (size_t i = 0u; i + 1u < seed_hist.size(); ++i) {
      ASSERT_TRUE(drafter.push_aux(aux_3h.data(), 1u).ok());
    }
    DraftTreeProposal probe{};
    MtpRootCandidates root{};
    root.valid = true;
    root.count = 2u;
    root.ids = {45u, 46u, 0u};
    root.probs = {0.72f, 0.15f, 0.0f};
    ASSERT_TRUE(drafter.propose_tree(seed_hist.data(), seed_hist.size(), &root, 4u, probe).ok());
    uint32_t deepest = 0u;
    for (uint32_t i = 1u; i < probe.active_b; ++i) {
      if (probe.depth[i] > probe.depth[deepest]) deepest = i;
    }
    std::vector<uint32_t> leaf_path;
    for (int cur = static_cast<int>(deepest); cur >= 0; cur = probe.parent[cur]) {
      leaf_path.push_back(probe.tokens[cur]);
    }
    std::reverse(leaf_path.begin(), leaf_path.end());
    std::vector<uint32_t> full_hist = {41u, 42u, 43u};
    for (uint32_t t : leaf_path) full_hist.push_back(t);
    full_hist.push_back(70u);
    full_hist.push_back(71u);
    full_hist.push_back(72u);
    full_hist.push_back(97u);
    full_hist.push_back(41u);
    full_hist.push_back(42u);
    full_hist.push_back(43u);
    full_hist.push_back(44u);

    drafter.reset();
    for (size_t i = 0u; i + 1u < full_hist.size(); ++i) {
      ASSERT_TRUE(drafter.push_aux(aux_3h.data(), 1u).ok());
    }
    V18CascadeContext cctx{};
    cctx.cur_token = full_hist.back();
    cctx.history = full_hist.data();
    cctx.history_len = full_hist.size();
    cctx.max_rem = 16u;
    cctx.ngram_cascade_enabled = true;
    cctx.sampled_mode = true;
    cctx.sample_seed = 0xCAFEBABE12345678ULL;
    cctx.sample_pos0 = static_cast<uint32_t>(full_hist.size() - 1u);

    auto res = propose_v18_cascade_tree(
        cctx, cascade, &drafter,
        [&](MtpRootCandidates& out_root, xe::gemv::TokenSelectTopKOutput*) {
          out_root = root;
          return Result<void>::Ok();
        },
        [](uint32_t, uint32_t*, uint32_t*) {
          return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "fallback must not run when Eagle3 loaded");
        });
    ASSERT_TRUE(res.ok());
    ASSERT_TRUE(res.value().used_eagle3);
    ASSERT_TRUE(!res.value().used_blk40_fallback);
    ASSERT_TRUE(res.value().tree.active_b >= 2u && res.value().tree.active_b <= 16u);

    std::array<uint32_t, kMaxTreeNodes> argmax_rows{};
    std::array<xe::gemv::TokenSelectTopKOutput, kMaxTreeNodes> tgt_topk{};
    for (uint32_t i = 0u; i < res.value().tree.active_b; ++i) {
      const uint32_t next_tok =
          (res.value().tree.num_children[i] > 0u)
              ? res.value().tree.tokens[res.value().tree.children[i][0]]
              : 88u;
      argmax_rows[i] = next_tok;
      tgt_topk[i].header.count = 2u;
      tgt_topk[i].candidates[0].id = next_tok;
      tgt_topk[i].candidates[0].logit = 12.0f;
      tgt_topk[i].candidates[1].id = 89u;
      tgt_topk[i].candidates[1].logit = -4.0f;
    }
    const auto gdec = verify_tree_greedy(res.value().tree, argmax_rows.data());
    ASSERT_TRUE(gdec.commit_n >= 2u);
    const auto sdec = verify_tree_stochastic_multicandidate(
        res.value().tree, res.value().proposal.node_draft_probs.data(),
        res.value().proposal.node_has_neural_draft.data(), tgt_topk.data(),
        /*temperature=*/0.7f, /*top_p=*/0.95f, /*top_k=*/64u, cctx.sample_seed, cctx.sample_pos0);
    ASSERT_TRUE(sdec.commit_n >= 1u && !sdec.emitted_tokens.empty());
  }

  // Graceful fallback when `eagle3 == nullptr` (no `.e3` path configured): falls back cleanly to
  // screened `blk.40` K=3 (+ Stage 3 leaf graft when eligible)!
  {
    NgramCascade cascade;
    cascade.set_ema(0.45);
    std::vector<uint32_t> hist = {50u, 51u, 52u, 53u, 54u, 55u, 96u, 50u};
    V18CascadeContext cctx{};
    cctx.cur_token = 50u;
    cctx.history = hist.data();
    cctx.history_len = hist.size();
    cctx.max_rem = 16u;
    cctx.ngram_cascade_enabled = true;

    auto res = propose_v18_cascade_tree(
        cctx, cascade, /*eagle3=*/nullptr,
        [](MtpRootCandidates& out_root, xe::gemv::TokenSelectTopKOutput*) {
          out_root.valid = true;
          out_root.count = 1u;
          out_root.ids[0] = 51u;
          out_root.probs[0] = 0.30f;
          return Result<void>::Ok();
        },
        [](uint32_t k, uint32_t* out_toks, uint32_t* out_n) {
          const uint32_t n = std::min<uint32_t>(k, 3u);
          for (uint32_t i = 0u; i < n; ++i) out_toks[i] = 51u + i;
          *out_n = n;
          return Result<void>::Ok();
        });
    ASSERT_TRUE(res.ok());
    ASSERT_TRUE(!res.value().used_eagle3);
    ASSERT_TRUE(res.value().used_blk40_fallback);
    ASSERT_EQ(res.value().stage, NgramStage::kStage3LeafGraft);
    ASSERT_TRUE(res.value().tree.active_b >= 6u && res.value().tree.active_b <= 10u);
    ASSERT_EQ(res.value().tree.tokens[1], 51u);
    ASSERT_EQ(res.value().tree.tokens[3], 53u);
    ASSERT_EQ(res.value().tree.tokens[4], 54u);
    ASSERT_EQ(res.value().tree.tokens[5], 55u);
  }
}

ARCJET_TEST(v18_slice4_ajtrac01_trace_writer_roundtrip_and_schema) {
  const fs::path dir = fs::temp_directory_path() / "arcjet_v18_wiring_tests" / "ajtrac01";
  std::error_code ec;
  fs::create_directories(dir, ec);
  const fs::path trace_path = dir / "sample.ajtrac";

  AjTraceData tr{};
  tr.prompt_len = 6u;
  tr.gen_len = 4u;
  tr.hidden_size = 128u;
  tr.aux_dim = 3u * tr.hidden_size;
  tr.has_mtp = true;
  const uint32_t n_tok = tr.prompt_len + tr.gen_len;
  tr.tokens.resize(n_tok);
  for (uint32_t i = 0u; i < n_tok; ++i) tr.tokens[i] = 100u + i;
  tr.emb_f16.resize(static_cast<size_t>(n_tok) * tr.hidden_size, eagle3_f32_to_f16(0.5f));
  tr.aux_f16.resize(static_cast<size_t>(n_tok) * tr.aux_dim, eagle3_f32_to_f16(-0.25f));
  tr.gen_hidden_f16.resize(static_cast<size_t>(tr.gen_len) * tr.hidden_size,
                           eagle3_f32_to_f16(1.25f));
  tr.mtp_top3.resize(tr.gen_len);
  for (uint32_t g = 0u; g < tr.gen_len; ++g) {
    tr.mtp_top3[g].ids = {200u + g, 300u + g, 400u + g};
    tr.mtp_top3[g].probs = {0.6f, 0.25f, 0.1f};
  }

  auto wr = write_ajtrac01(trace_path.string(), tr);
  ASSERT_TRUE(wr.ok());

  const uint64_t expected_bytes =
      32ULL + static_cast<uint64_t>(n_tok) * 4ULL +
      static_cast<uint64_t>(n_tok) * tr.hidden_size * 2ULL +
      static_cast<uint64_t>(n_tok) * tr.aux_dim * 2ULL +
      static_cast<uint64_t>(tr.gen_len) * tr.hidden_size * 2ULL +
      static_cast<uint64_t>(tr.gen_len) * 24ULL;
  ASSERT_EQ(fs::file_size(trace_path), expected_bytes);

  std::ifstream ifs(trace_path, std::ios::binary);
  ASSERT_TRUE(ifs.is_open());
  char magic[8] = {};
  uint32_t hdr[6] = {};
  ifs.read(magic, 8);
  ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  ASSERT_TRUE(ifs.good());
  ASSERT_EQ(std::memcmp(magic, "AJTRAC01", 8), 0);
  ASSERT_EQ(hdr[0], tr.prompt_len);
  ASSERT_EQ(hdr[1], tr.gen_len);
  ASSERT_EQ(hdr[2], tr.hidden_size);
  ASSERT_EQ(hdr[3], tr.aux_dim);
  ASSERT_EQ(hdr[4], 1u);
  ASSERT_EQ(hdr[5], 0u);

  std::vector<uint32_t> read_toks(n_tok);
  ifs.read(reinterpret_cast<char*>(read_toks.data()), static_cast<std::streamsize>(n_tok * 4u));
  for (uint32_t i = 0u; i < n_tok; ++i) ASSERT_EQ(read_toks[i], 100u + i);

  AjTraceData bad = tr;
  bad.aux_f16.pop_back();
  ASSERT_TRUE(!write_ajtrac01((dir / "bad.ajtrac").string(), bad).ok());
}

// ============================================================================
// Slice 5: Req 5 (`ARCJET_HETERO_MOE` `320/192` W4_XE & `256/256` IQ4_XS_XE
//          zero-duplication load split, AVX-VNNI/headroom fallback, &
//          concurrent `HeteroSyncMailbox` + `CpuMoeWorker` partial-sum fusion)
// ============================================================================

ARCJET_TEST(v18_slice5_hetero_moe_plan_split_and_fallback) {
  ASSERT_TRUE(!parse_hetero_moe_env(nullptr, false));
  ASSERT_TRUE(!parse_hetero_moe_env("0", true));
  ASSERT_TRUE(parse_hetero_moe_env("1", false));
  ASSERT_TRUE(parse_hetero_moe_env("on", false));

  // Default OFF (`ARCJET_HETERO_MOE=0`) -> 100% GPU
  {
    const auto p = resolve_hetero_moe_plan("0", ArcjetDType::W4_XE, ArcjetDType::W4_XE, 32u, 512u,
                                           /*host_has_avx_vnni=*/true, /*headroom_ok=*/true);
    ASSERT_TRUE(!p.enabled);
    ASSERT_EQ(p.gpu_inter, 512u);
    ASSERT_EQ(p.cpu_inter, 0u);
  }
  // W4_XE(g32) with AVX-VNNI + headroom OK -> 320/192 split!
  {
    const auto p = resolve_hetero_moe_plan("1", ArcjetDType::W4_XE, ArcjetDType::W4_XE, 32u, 512u,
                                           /*host_has_avx_vnni=*/true, /*headroom_ok=*/true);
    ASSERT_TRUE(p.enabled);
    ASSERT_EQ(p.gpu_inter, 320u);
    ASSERT_EQ(p.cpu_inter, 192u);
  }
  // IQ4_XS_XE with AVX-VNNI + headroom OK -> 256/256 split!
  {
    const auto p = resolve_hetero_moe_plan("1", ArcjetDType::IQ4_XS_XE, ArcjetDType::IQ4_XS_XE,
                                           256u, 512u, /*host_has_avx_vnni=*/true,
                                           /*headroom_ok=*/true);
    ASSERT_TRUE(p.enabled);
    ASSERT_EQ(p.gpu_inter, 256u);
    ASSERT_EQ(p.cpu_inter, 256u);
  }
  // Missing AVX-VNNI -> graceful fallback to 100% GPU!
  {
    const auto p = resolve_hetero_moe_plan("1", ArcjetDType::W4_XE, ArcjetDType::W4_XE, 32u, 512u,
                                           /*host_has_avx_vnni=*/false, /*headroom_ok=*/true);
    ASSERT_TRUE(!p.enabled);
    ASSERT_EQ(p.gpu_inter, 512u);
    ASSERT_EQ(p.cpu_inter, 0u);
  }
  // ADR-0003 headroom guard failure -> graceful fallback to 100% GPU!
  {
    const auto p = resolve_hetero_moe_plan("1", ArcjetDType::W4_XE, ArcjetDType::W4_XE, 32u, 512u,
                                           /*host_has_avx_vnni=*/true, /*headroom_ok=*/false);
    ASSERT_TRUE(!p.enabled);
    ASSERT_EQ(p.gpu_inter, 512u);
    ASSERT_EQ(p.cpu_inter, 0u);
  }
}

ARCJET_TEST(v18_slice5_weights_load_zero_duplication_split_w4_and_iq4xs) {
  ScopedEnv env_2lvl("ARCJET_LM_HEAD_2LVL", "0");
  ScopedEnv env_hi6("ARCJET_LM_HEAD_HI6", "0");

  // Profile A: W4_XE(g32) I=512 -> 320/192 zero-duplication split!
  {
    SyntheticV18Spec spec{};
    spec.cfg = make_v18_mini_cfg(/*num_layers=*/4u, /*moe_inter=*/512u, /*num_experts=*/4u,
                                 /*vocab_size=*/128u);
    spec.moe_dtype = ArcjetDType::W4_XE;
    const fs::path path = build_synthetic_v18_arcjet("hetero_w4_512", spec);

    uint64_t mono_vram = 0ULL;
    uint64_t mono_routed = 0ULL;
    {
      ScopedEnv env_h("ARCJET_HETERO_MOE", "0");
      HostMemoryWeightBackend b_mono;
      Qwen4Weights w_mono;
      ASSERT_TRUE(w_mono.load(path.string(), &b_mono, /*load_mtp=*/false).ok());
      ASSERT_TRUE(!w_mono.has_hetero_moe());
      ASSERT_EQ(w_mono.layers()[0].moe.w_exp_gate.rows, 512u);
      ASSERT_EQ(w_mono.layers()[0].moe.w_exp_down.cols, 512u);
      mono_vram = b_mono.live_allocated_bytes();
      const auto per_exp_g = w4_xe_bytes(512u, 256u, 32u, false);
      const auto per_exp_u = w4_xe_bytes(512u, 256u, 32u, false);
      const auto per_exp_d = w4_xe_bytes(256u, 512u, 32u, false);
      mono_routed = 4ULL * 4ULL * (per_exp_g + per_exp_u + per_exp_d);
    }

    {
      ScopedEnv env_h("ARCJET_HETERO_MOE", "1");
      HostMemoryWeightBackend b_split;
      Qwen4Weights w_split;
      w_split.set_hetero_moe_test_overrides(runtime::CpuMoeIsa::kScalar,
                                            /*simulated_mem_avail=*/32ULL << 30);
      ASSERT_TRUE(w_split.load(path.string(), &b_split, /*load_mtp=*/false).ok());
      ASSERT_TRUE(w_split.has_hetero_moe());
      ASSERT_EQ(w_split.hetero_gpu_intermediate_size(), 320u);
      ASSERT_EQ(w_split.hetero_cpu_intermediate_size(), 192u);
      ASSERT_TRUE(w_split.cpu_moe_worker() != nullptr);
      ASSERT_TRUE(w_split.cpu_moe_worker()->is_initialized());
      ASSERT_EQ(w_split.cpu_moe_worker()->cpu_intermediate_size(), 192u);
      ASSERT_TRUE(w_split.hetero_mailbox() != nullptr);
      for (uint32_t l = 0u; l < 4u; ++l) {
        ASSERT_EQ(w_split.layers()[l].moe.w_exp_gate.rows, 320u);
        ASSERT_EQ(w_split.layers()[l].moe.w_exp_up.rows, 320u);
        ASSERT_EQ(w_split.layers()[l].moe.w_exp_down.cols, 320u);
      }
      // Strict ZERO RAM duplication: GPU routed + CPU routed == monolithic routed bytes,
      // and GPU VRAM strictly dropped by the 37.5% offloaded slice!
      ASSERT_EQ(w_split.hetero_gpu_routed_bytes() + w_split.hetero_cpu_routed_bytes(), mono_routed);
      ASSERT_TRUE(b_split.live_allocated_bytes() < mono_vram);
    }
  }

  // Profile B: IQ4_XS_XE I=512 -> 256/256 zero-duplication split!
  {
    SyntheticV18Spec spec{};
    spec.cfg = make_v18_mini_cfg(/*num_layers=*/4u, /*moe_inter=*/512u, /*num_experts=*/4u,
                                 /*vocab_size=*/128u);
    spec.moe_dtype = ArcjetDType::IQ4_XS_XE;
    const fs::path path = build_synthetic_v18_arcjet("hetero_iq4xs_512", spec);

    const uint64_t per_exp_g = iq4_xs_xe_bytes(512u, 256u);
    const uint64_t per_exp_u = iq4_xs_xe_bytes(512u, 256u);
    const uint64_t per_exp_d = iq4_xs_xe_bytes(256u, 512u);
    const uint64_t mono_routed = 4ULL * 4ULL * (per_exp_g + per_exp_u + per_exp_d);

    ScopedEnv env_h("ARCJET_HETERO_MOE", "1");
    HostMemoryWeightBackend b_split;
    Qwen4Weights w_split;
    w_split.set_hetero_moe_test_overrides(runtime::CpuMoeIsa::kScalar,
                                          /*simulated_mem_avail=*/32ULL << 30);
    ASSERT_TRUE(w_split.load(path.string(), &b_split, /*load_mtp=*/false).ok());
    ASSERT_TRUE(w_split.has_hetero_moe());
    ASSERT_EQ(w_split.hetero_gpu_intermediate_size(), 256u);
    ASSERT_EQ(w_split.hetero_cpu_intermediate_size(), 256u);
    for (uint32_t l = 0u; l < 4u; ++l) {
      ASSERT_EQ(w_split.layers()[l].moe.w_exp_gate.rows, 256u);
      ASSERT_EQ(w_split.layers()[l].moe.w_exp_up.rows, 256u);
      ASSERT_EQ(w_split.layers()[l].moe.w_exp_down.cols, 256u);
    }
    ASSERT_EQ(w_split.hetero_gpu_routed_bytes() + w_split.hetero_cpu_routed_bytes(), mono_routed);
  }
}

ARCJET_TEST(v18_slice5_hetero_moe_mailbox_cpu_gpu_partial_sum_equivalence) {
  ScopedEnv env_2lvl("ARCJET_LM_HEAD_2LVL", "0");
  ScopedEnv env_hi6("ARCJET_LM_HEAD_HI6", "0");

  SyntheticV18Spec spec{};
  spec.cfg = make_v18_mini_cfg(/*num_layers=*/4u, /*moe_inter=*/512u, /*num_experts=*/4u,
                               /*vocab_size=*/128u);
  spec.moe_dtype = ArcjetDType::W4_XE;
  const fs::path path = build_synthetic_v18_arcjet("hetero_equiv_512", spec);

  // Load monolithic reference and 320/192 split side by side.
  HostMemoryWeightBackend b_mono, b_split;
  Qwen4Weights w_mono, w_split;
  {
    ScopedEnv env_h("ARCJET_HETERO_MOE", "0");
    ASSERT_TRUE(w_mono.load(path.string(), &b_mono, false).ok());
  }
  {
    ScopedEnv env_h("ARCJET_HETERO_MOE", "1");
    w_split.set_hetero_moe_test_overrides(runtime::CpuMoeIsa::kScalar,
                                          /*simulated_mem_avail=*/32ULL << 30);
    ASSERT_TRUE(w_split.load(path.string(), &b_split, false).ok());
  }

  // Dispatch M=4, top_k=2 on split CpuMoeWorker via HeteroSyncMailbox + HeteroLayerWaitGuard!
  const uint32_t M = 4u, D = 256u, K = 2u;
  auto* mb = w_split.hetero_mailbox();
  ASSERT_TRUE(mb != nullptr);
  const uint64_t epoch = mb->allocate_epoch();
  float* in_f32 = mb->slot_input_f32(epoch);
  for (uint32_t m = 0u; m < M; ++m) {
    for (uint32_t d = 0u; d < D; ++d) {
      in_f32[m * D + d] = 0.25f * std::sin(static_cast<float>(m * 37u + d * 11u) * 0.03f);
    }
  }
  std::vector<float> cpu_out_f32(M * D, 0.0f);
  runtime::HeteroLayerRequest req{};
  req.layer_idx = 0u;
  req.M = M;
  req.hidden_size = D;
  req.top_k = K;
  req.input_dtype = runtime::HeteroActDType::FP32;
  req.include_shared_expert = false;
  req.epoch = epoch;
  req.input_act_ptr = in_f32;
  req.cpu_out_fp16_ptr = mb->slot_output_fp16(epoch);
  req.cpu_out_f32_ptr = cpu_out_f32.data();
  for (uint32_t m = 0u; m < M; ++m) {
    req.active_expert_ids[m * K + 0u] = m % 4u;
    req.active_expert_ids[m * K + 1u] = (m + 1u) % 4u;
    req.expert_weights[m * K + 0u] = 0.6f;
    req.expert_weights[m * K + 1u] = 0.4f;
  }

  {
    auto pr = mb->publish_layer(req);
    ASSERT_TRUE(pr.ok());
    runtime::HeteroLayerWaitGuard guard(mb, pr.value());
    ASSERT_TRUE(guard.wait().ok());
  }

  // Direct exact FP32 W4_XE SwiGLU reference oracle (proves BOTH the GPU [0..320) USM_Device
  // slice AND the CPU [320..512) HeteroSyncMailbox output sum to exact monolithic I=512)!
  auto fp16_to_f32 = [](uint16_t h) -> float {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t e = (h >> 10u) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
      bits = s;
    } else if (e == 31u) {
      bits = s | 0x7F800000u | (m << 13u);
    } else {
      bits = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
  };
  auto w4_matvec = [&](const uint8_t* w_base, uint32_t N, uint32_t K_dim, const float* x,
                       float* y) {
    const uint32_t nb_cnt = (N + 7u) / 8u;
    const uint32_t kb32 = (K_dim + 31u) / 32u;
    const auto* p1 = reinterpret_cast<const uint32_t*>(w_base);
    const auto* p2 =
        reinterpret_cast<const uint16_t*>(w_base + static_cast<size_t>(nb_cnt) * kb32 * 128u);
    for (uint32_t n = 0u; n < N; ++n) {
      const uint32_t nb = n / 8u;
      const uint32_t lane = n % 8u;
      double acc = 0.0;
      for (uint32_t kb = 0u; kb < kb32; ++kb) {
        const float sc = fp16_to_f32(p2[(static_cast<size_t>(nb) * kb32 + kb) * 8u + lane]);
        double bsum = 0.0;
        for (uint32_t u = 0u; u < 4u; ++u) {
          const uint32_t word = p1[(static_cast<size_t>(nb) * kb32 + kb) * 32u + u * 8u + lane];
          for (uint32_t b = 0u; b < 8u; ++b) {
            const uint32_t col = kb * 32u + u * 8u + b;
            if (col < K_dim) {
              const int q = static_cast<int>((word >> (b * 4u)) & 0xFu) - 8;
              bsum += static_cast<double>(q) * static_cast<double>(x[col]);
            }
          }
        }
        acc += static_cast<double>(sc) * bsum;
      }
      y[n] = static_cast<float>(acc);
    }
  };
  auto eval_moe_ref = [&](const MoeLayerWeights& mw, uint32_t inter, std::vector<float>& out_f32) {
    out_f32.assign(M * D, 0.0f);
    std::vector<float> g(inter), u(inter), act(inter), dn(D);
    for (uint32_t m = 0u; m < M; ++m) {
      const float* xm = in_f32 + m * D;
      for (uint32_t ki = 0u; ki < K; ++ki) {
        const uint32_t e = req.active_expert_ids[m * K + ki];
        const float wt = req.expert_weights[m * K + ki];
        const auto* wg = static_cast<const uint8_t*>(mw.w_exp_gate.data) +
                         e * mw.w_exp_gate.expert_stride_bytes;
        const auto* wu = static_cast<const uint8_t*>(mw.w_exp_up.data) +
                         e * mw.w_exp_up.expert_stride_bytes;
        const auto* wd = static_cast<const uint8_t*>(mw.w_exp_down.data) +
                         e * mw.w_exp_down.expert_stride_bytes;
        w4_matvec(wg, inter, D, xm, g.data());
        w4_matvec(wu, inter, D, xm, u.data());
        for (uint32_t j = 0u; j < inter; ++j) {
          const float sig = 1.0f / (1.0f + std::exp(-g[j]));
          act[j] = (g[j] * sig) * u[j];
        }
        w4_matvec(wd, D, inter, act.data(), dn.data());
        for (uint32_t d = 0u; d < D; ++d) out_f32[m * D + d] += wt * dn[d];
      }
    }
  };

  std::vector<float> y_full_512, y_gpu_320;
  eval_moe_ref(w_mono.layers()[0].moe, 512u, y_full_512);
  eval_moe_ref(w_split.layers()[0].moe, 320u, y_gpu_320);

  float max_err = 0.0f;
  float max_rel = 0.0f;
  for (size_t i = 0u; i < y_full_512.size(); ++i) {
    const float sum = y_gpu_320[i] + cpu_out_f32[i];
    const float ref = y_full_512[i];
    const float err = std::fabs(sum - ref);
    max_err = std::max(max_err, err);
    max_rel = std::max(max_rel, err / std::max(1.0f, std::fabs(ref)));
  }
  ASSERT_TRUE(max_rel < 1e-5f);
}

// ============================================================================
// Cold Two-Axis Review 1 Regression Tests (All 16 Findings)
// ============================================================================

ARCJET_TEST(v18_r1_no_double_hc_combine_on_tap_or_hetero) {
  // Finding #2: `pre_attn_should_apply_deferred_combine` MUST ONLY defer-combine when
  // layer l-1 did NOT already execute explicit hc_combine (never double-combining after
  // EAGLE-3 tap layers {1, 19, 37}, ARCJET_HETERO_MOE=1 layers, or ple_layer_id - 1).
  ASSERT_TRUE(!pre_attn_should_apply_deferred_combine(/*l=*/0u, /*l_begin=*/0u, false));
  ASSERT_TRUE(!pre_attn_should_apply_deferred_combine(/*l=*/8u, /*l_begin=*/8u, false));
  ASSERT_TRUE(pre_attn_should_apply_deferred_combine(/*l=*/1u, /*l_begin=*/0u, false));
  ASSERT_TRUE(!pre_attn_should_apply_deferred_combine(/*l=*/2u, /*l_begin=*/0u, /*prev_explicit=*/true));
  ASSERT_TRUE(!pre_attn_should_apply_deferred_combine(/*l=*/20u, /*l_begin=*/0u, /*prev_explicit=*/true));
  ASSERT_TRUE(!pre_attn_should_apply_deferred_combine(/*l=*/38u, /*l_begin=*/0u, /*prev_explicit=*/true));

  // Simulate a 40-layer loop with taps at {1, 19, 37} and verify EVERY layer combines ONCE.
  uint32_t combines[40] = {};
  bool prev_explicit = false;
  for (uint32_t l = 0u; l < 40u; ++l) {
    if (pre_attn_should_apply_deferred_combine(l, 0u, prev_explicit)) {
      combines[l - 1u]++;
    }
    const bool is_tap = (l == 1u || l == 19u || l == 37u);
    const bool explicit_now = is_tap || (l == 39u) || (l == 1u);
    if (explicit_now) combines[l]++;
    prev_explicit = explicit_now;
  }
  for (uint32_t l = 0u; l < 40u; ++l) {
    ASSERT_EQ(combines[l], 1u);
  }
}

ARCJET_TEST(v18_r1_lazy_dn_non_aliasing_first_step_and_treewy_eligibility) {
  // Finding #4: `non_aliasing_prev_slot()` MUST NEVER equal `active_slot` on step 0,
  // after reset, after defer_commit, after consume_in_fused_verify, or after mark_flushed!
  LazyDeltaNetState st{};
  ASSERT_TRUE(st.non_aliasing_prev_slot() != st.active_slot);
  st.reset();
  ASSERT_TRUE(st.non_aliasing_prev_slot() != st.active_slot);
  st.defer_commit(3u, 0xFFFFF210u, 0xFFFFFFFFu);
  ASSERT_EQ(st.non_aliasing_prev_slot(), st.pending_slot);
  ASSERT_TRUE(st.non_aliasing_prev_slot() != st.active_slot);
  st.consume_in_fused_verify();
  ASSERT_TRUE(st.non_aliasing_prev_slot() != st.active_slot);
  st.defer_commit(2u, 0xFFFFFF10u, 0xFFFFFFFFu);
  ASSERT_TRUE(st.mark_flushed());
  ASSERT_TRUE(st.non_aliasing_prev_slot() != st.active_slot);

  // Findings #4 & #5: TreeWY MUST require tape rollback mode AND Q8G32 KV cache AND !bf16!
  ASSERT_TRUE(treewy_runtime_eligible(true, false, MtpRollbackMode::kPingPongTape,
                                      KvQuantMode::Q8G32, 128u, 128u));
  ASSERT_TRUE(!treewy_runtime_eligible(true, false, MtpRollbackMode::kReplaySnapshot,
                                       KvQuantMode::Q8G32, 128u, 128u));
  ASSERT_TRUE(!treewy_runtime_eligible(true, false, MtpRollbackMode::kPingPongTape,
                                       KvQuantMode::Fp16, 128u, 128u));
  ASSERT_TRUE(!treewy_runtime_eligible(true, true, MtpRollbackMode::kPingPongTape,
                                       KvQuantMode::Q8G32, 128u, 128u));
  ASSERT_TRUE(!treewy_runtime_eligible(false, false, MtpRollbackMode::kPingPongTape,
                                       KvQuantMode::Q8G32, 128u, 128u));
}

ARCJET_TEST(v18_r1_qsa_skip_immutable_ctx_and_decode_graph_2lvl_k2) {
  // Finding #6: Passing immutable max_context_rows=200000 prevents skipping idx_k even
  // when a short slot starts below 2048!
  const auto d_long = plan_qsa_skip(/*pos0=*/128u, /*B=*/4u, /*budget=*/2048u,
                                    /*max_context_rows=*/200000u, /*env_enabled=*/true, true);
  ASSERT_TRUE(d_long.skip_idx_q_and_score);
  ASSERT_TRUE(!d_long.skip_idx_k_proj);
  ASSERT_EQ(d_long.use_compact_arg, 0u);

  // Finding #10: DecodeGraph TwoLevelScreenedHead K2 policy covers Greedy, TopK, & DualPivotSample
  // (when min_p <= 0 and top_k <= 128), while keeping FullLogits / min_p > 0 / top_k > 128 exact.
  ASSERT_EQ(decode_graph_two_level_k2(DecodeSelectMode::Greedy, 0u, false, 0.0f), 64u);
  ASSERT_EQ(decode_graph_two_level_k2(DecodeSelectMode::TopK, 64u, false, 0.0f), 128u);
  ASSERT_EQ(decode_graph_two_level_k2(DecodeSelectMode::TopK, 128u, false, 0.0f), 128u);
  ASSERT_EQ(decode_graph_two_level_k2(DecodeSelectMode::TopK, 200u, false, 0.0f), 0u);
  ASSERT_EQ(decode_graph_two_level_k2(DecodeSelectMode::TopK, 64u, true, 0.0f), 0u);
  ASSERT_EQ(decode_graph_two_level_k2(DecodeSelectMode::DualPivotSample, 0u, false, 0.0f), 128u);
  ASSERT_EQ(decode_graph_two_level_k2(DecodeSelectMode::DualPivotSample, 64u, false, 0.0f), 128u);
  ASSERT_EQ(decode_graph_two_level_k2(DecodeSelectMode::DualPivotSample, 0u, false, 0.05f), 0u);
  ASSERT_EQ(decode_graph_two_level_k2(DecodeSelectMode::DualPivotSample, 200u, false, 0.0f), 0u);
  ASSERT_EQ(decode_graph_two_level_k2(DecodeSelectMode::FullLogits, 0u, false, 0.0f), 0u);
}

ARCJET_TEST(v18_r1_read_tok_embd_row_fp16_xe_w8g64_w4asym_q6k_bit_exact) {
  // Finding #13: Verify `Qwen4Weights::read_tok_embd_row` matches `cpu::dequant_matrix` bit-exact
  // for tiled FP16_XE, W8_XE(g64), W4_XE(g32, asym), and Q6_K_XE (all --preserve-gguf / XE formats)!
  ScopedEnv env_2lvl("ARCJET_LM_HEAD_2LVL", "0");
  ScopedEnv env_hi6("ARCJET_LM_HEAD_HI6", "0");
  ScopedEnv env_hetero("ARCJET_HETERO_MOE", "0");

  auto test_dtype = [&](const char* tag, ArcjetDType tok_dt, uint16_t gs, bool has_zp,
                        const std::vector<uint8_t>& packed_tok, uint32_t V, uint32_t H) {
    SyntheticV18Spec spec{};
    spec.cfg = make_v18_mini_cfg(/*num_layers=*/4u, /*moe_inter=*/64u, /*num_experts=*/4u, V);
    spec.cfg.hidden_size = H;
    spec.include_mtp = false;
    spec.tok_embd_dtype = tok_dt;
    spec.tok_embd_group_size = gs;
    spec.tok_embd_has_zp = has_zp;
    spec.tok_embd_override = &packed_tok;
    const fs::path out_path = build_synthetic_v18_arcjet(tag, spec);

    std::vector<float> ref_mat(static_cast<size_t>(V) * H, 0.0f);
    ASSERT_TRUE(cpu::dequant_matrix(tok_dt, packed_tok.data(), ref_mat.data(), V, H, gs, has_zp));

    HostMemoryWeightBackend backend;
    Qwen4Weights weights;
    ASSERT_TRUE(weights.load(out_path.string(), &backend, /*load_mtp=*/false).ok());
    ASSERT_TRUE(weights.tok_embd().dtype == tok_dt);

    std::vector<float> row(H, 0.0f);
    const uint32_t probe_ids[] = {0u, 1u, 7u, 8u, 13u, 31u, V - 1u};
    for (uint32_t tid : probe_ids) {
      ASSERT_TRUE(weights.read_tok_embd_row(tid, row.data()).ok());
      for (uint32_t c = 0u; c < H; ++c) {
        ASSERT_EQ(row[c], ref_mat[static_cast<size_t>(tid) * H + c]);
      }
    }
  };

  constexpr uint32_t V = 64u;
  constexpr uint32_t H = 256u;

  // 1. Tiled FP16_XE (XE_VNNI2 8x16 tiles — previously misread as row-major!)
  {
    std::vector<float> src(V * H);
    for (size_t i = 0u; i < src.size(); ++i) {
      src[i] = static_cast<float>(static_cast<int>((i * 37u) % 251u) - 125) * 0.03125f;
    }
    std::vector<uint8_t> packed(cpu::fp16_xe_bytes(V, H), 0u);
    cpu::pack_fp16_xe(src.data(), packed.data(), V, H);
    test_dtype("r1_tok_fp16_xe", ArcjetDType::FP16_XE, 0u, false, packed, V, H);
  }

  // 2. W8_XE(g64) (previously hardcoded gs_shift only for 32/128!)
  {
    std::vector<int8_t> q(V * H);
    std::vector<uint16_t> sc(V * (H / 64u));
    for (size_t i = 0u; i < q.size(); ++i) q[i] = static_cast<int8_t>((i * 19u) % 200u - 100);
    for (size_t i = 0u; i < sc.size(); ++i) {
      sc[i] = cpu::fp32_to_fp16(0.01f + static_cast<float>(i % 17u) * 0.005f);
    }
    std::vector<uint8_t> packed(cpu::w8_xe_bytes(V, H, 64u), 0u);
    cpu::pack_w8_xe(q.data(), sc.data(), packed.data(), V, H, 64u);
    test_dtype("r1_tok_w8_g64", ArcjetDType::W8_XE, 64u, false, packed, V, H);
  }

  // 3. W4_XE(g32, asymmetric)
  {
    std::vector<uint8_t> q4(V * H);
    std::vector<uint16_t> sc(V * (H / 32u));
    std::vector<uint16_t> zp(V * (H / 32u));
    for (size_t i = 0u; i < q4.size(); ++i) q4[i] = static_cast<uint8_t>((i * 7u) & 0xFu);
    for (size_t i = 0u; i < sc.size(); ++i) {
      sc[i] = cpu::fp32_to_fp16(0.02f + static_cast<float>(i % 9u) * 0.01f);
      zp[i] = cpu::fp32_to_fp16(0.15f + static_cast<float>(i % 5u) * 0.02f);
    }
    std::vector<uint8_t> packed(cpu::w4_xe_bytes(V, H, 32u, true), 0u);
    cpu::pack_w4_xe(q4.data(), sc.data(), zp.data(), packed.data(), V, H, 32u);
    test_dtype("r1_tok_w4_asym", ArcjetDType::W4_XE, 32u, true, packed, V, H);
  }

  // 4. Q6_K_XE (--preserve-gguf embedding format!)
  {
    std::vector<uint8_t> gguf_q6k(V * (H / 256u) * 210u, 0u);
    for (uint32_t r = 0u; r < V; ++r) {
      uint8_t* blk = gguf_q6k.data() + static_cast<size_t>(r) * 210u;
      for (size_t j = 0u; j < 192u; ++j) blk[j] = static_cast<uint8_t>((r * 29u + j * 13u) & 0xFFu);
      for (size_t j = 0u; j < 16u; ++j) blk[192u + j] = static_cast<uint8_t>(static_cast<int8_t>((r + j) % 25u - 12));
      const uint16_t d16 = cpu::fp32_to_fp16(0.015f + 0.002f * static_cast<float>(r % 7u));
      blk[208] = static_cast<uint8_t>(d16 & 0xFFu);
      blk[209] = static_cast<uint8_t>(d16 >> 8u);
    }
    std::vector<uint8_t> packed(cpu::q6_k_xe_bytes(V, H), 0u);
    cpu::pack_q6_k_xe_from_gguf(gguf_q6k.data(), packed.data(), V, H);
    test_dtype("r1_tok_q6_k_xe", ArcjetDType::Q6_K_XE, 0u, false, packed, V, H);
  }
}

ARCJET_TEST(v18_r1_eagle3_linear_prefix_branch_divergence_and_blk40_identity_rows) {
  // Finding #12: `eagle3_linear_prefix_len` stops before first branching node, and
  // `eagle3_decision_diverges_from_linear_prefix` flags any non-linear accepted path!
  DraftTreeProposal prop{};
  prop.reset_with_root(10u);
  const int n1 = prop.add_node(0u, 11u, 0.7f, 0.7f, DraftNodeSource::kMtpPrimary, false);
  const int n2 = prop.add_node(static_cast<uint32_t>(n1), 12u, 0.6f, 0.42f, DraftNodeSource::kEaglePrimary, false);
  const int n3 = prop.add_node(0u, 21u, 0.2f, 0.2f, DraftNodeSource::kEagleSecondary, false);
  const int n4 = prop.add_node(static_cast<uint32_t>(n3), 22u, 0.5f, 0.1f, DraftNodeSource::kEagleSecondary, false);
  ASSERT_EQ(n1, 1);
  ASSERT_EQ(n2, 2);
  ASSERT_EQ(n3, 3);
  ASSERT_EQ(n4, 4);
  prop.finalize_topology();
  const HybridCandidateTree tree = draft_tree_proposal_to_hybrid(prop, 16u);
  ASSERT_EQ(eagle3_linear_prefix_len(tree), 3u);  // Only [0, 1, 2] form linear prefix!

  TreeVerifyDecision dec_lin{};
  dec_lin.commit_n = 3u;
  dec_lin.path_nodes = {0u, 1u, 2u};
  ASSERT_TRUE(!eagle3_decision_diverges_from_linear_prefix(dec_lin, 3u));

  TreeVerifyDecision dec_branch{};
  dec_branch.commit_n = 3u;
  dec_branch.path_nodes = {0u, 3u, 4u};
  ASSERT_TRUE(eagle3_decision_diverges_from_linear_prefix(dec_branch, 3u));

  // Finding #11: blk.40 TwoLevelScreenedHead built with subset_ids=nullptr emits identity draft
  // row indices [0..V) so draft_row_to_token() maps once without out-of-bounds double-remap!
  constexpr uint32_t V = 64u, H = 256u;
  std::vector<uint8_t> q4(V * H, 8u);
  std::vector<uint16_t> sc(V * (H / 32u), cpu::fp32_to_fp16(0.1f));
  for (uint32_t c = 0u; c < H; ++c) q4[29u * H + c] = 15u;  // Row 29 clearly dominates
  std::vector<uint8_t> w4(cpu::w4_xe_bytes(V, H, 32u, false), 0u);
  cpu::pack_w4_xe(q4.data(), sc.data(), nullptr, w4.data(), V, H, 32u);

  xe::gemv::TwoLevelHeadConfig dcfg = two_level_draft_head_config(V, H);
  dcfg.min_host_headroom_bytes = 0ULL;
  xe::gemv::TwoLevelScreenedHead head;
  ASSERT_TRUE(head.build_from_w4_xe(w4.data(), 32u, false, dcfg, nullptr, 0u, nullptr,
                                    /*subset_ids=*/nullptr, /*num_subset_ids=*/0u)
                  .ok());
  ASSERT_TRUE(head.packed_host().subset_ids.empty());
  std::vector<float> x(H, 1.0f);
  uint32_t argmax_row = 0xFFFFFFFFu;
  ASSERT_TRUE(score_verify_rows_two_level_cpu(head, x.data(), 1u, true, nullptr, &argmax_row,
                                              nullptr)
                  .ok());
  ASSERT_EQ(argmax_row, 29u);  // Raw draft row index (NOT double-remapped!)
}

ARCJET_TEST(v18_r1_default_gpu_treewy_cascade_gate) {
  // Finding #10: Default GPU-only mode (no EAGLE-3, no hetero MoE) MUST enter the v1.8 TreeWY +
  // HCW_LAZY + QSA_SKIP + TwoLevelScreenedHead + NgramCascade path, while cleanly bypassing under
  // active ToolCallGuard constraints or when long-context > budget lacks INT8 indexer pools!
  ASSERT_TRUE(v18_cascade_step_eligible(/*treewy_enabled=*/true, /*max_rem=*/16u,
                                        /*constraint_active=*/false, /*pos0=*/128u,
                                        /*budget=*/2048u, /*qsa_i8_enabled=*/false,
                                        /*sampled=*/false, /*min_p=*/0.0f, /*top_k=*/0u));
  ASSERT_TRUE(!v18_cascade_step_eligible(/*treewy_enabled=*/true, /*max_rem=*/16u,
                                         /*constraint_active=*/true, /*pos0=*/128u,
                                         /*budget=*/2048u, /*qsa_i8_enabled=*/true,
                                         /*sampled=*/false, /*min_p=*/0.0f, /*top_k=*/0u));
  // Past indexer budget without INT8 indexer pools -> bypasses cleanly!
  ASSERT_TRUE(!v18_cascade_step_eligible(/*treewy_enabled=*/true, /*max_rem=*/16u,
                                         /*constraint_active=*/false, /*pos0=*/4096u,
                                         /*budget=*/2048u, /*qsa_i8_enabled=*/false,
                                         /*sampled=*/false, /*min_p=*/0.0f, /*top_k=*/0u));
  // Past indexer budget WITH INT8 indexer pools -> eligible!
  ASSERT_TRUE(v18_cascade_step_eligible(/*treewy_enabled=*/true, /*max_rem=*/16u,
                                        /*constraint_active=*/false, /*pos0=*/4096u,
                                        /*budget=*/2048u, /*qsa_i8_enabled=*/true,
                                        /*sampled=*/true, /*min_p=*/0.0f, /*top_k=*/64u));
  // Sampled with min_p > 0 or top_k > 128 -> bypasses to Dual-Pivot / full logits!
  ASSERT_TRUE(!v18_cascade_step_eligible(/*treewy_enabled=*/true, /*max_rem=*/16u,
                                         /*constraint_active=*/false, /*pos0=*/128u,
                                         /*budget=*/2048u, /*qsa_i8_enabled=*/true,
                                         /*sampled=*/true, /*min_p=*/0.05f, /*top_k=*/0u));
  ASSERT_TRUE(!v18_cascade_step_eligible(/*treewy_enabled=*/true, /*max_rem=*/16u,
                                         /*constraint_active=*/false, /*pos0=*/128u,
                                         /*budget=*/2048u, /*qsa_i8_enabled=*/true,
                                         /*sampled=*/true, /*min_p=*/0.0f, /*top_k=*/200u));
}

// ============================================================================
// Re-Review 2 Regression Tests (All 4 Surgical Findings)
// ============================================================================

ARCJET_TEST(v18_r2_outlier_calib_respects_gate_hc_rows_and_preserves_mixed) {
  // Finding #1: Under default hc_fuse_up=1, state_.gate_hc_rows() == 63, so capping at 64 would
  // overflow gate_hc_dev by 32 KiB into mixed_dev.
  ASSERT_EQ(two_level_calib_take_rows(/*T=*/128u, /*max_chunk=*/512u, /*gate_hc_rows=*/63u), 63u);
  ASSERT_EQ(two_level_calib_take_rows(/*T=*/128u, /*max_chunk=*/512u, /*gate_hc_rows=*/512u), 64u);
  ASSERT_EQ(two_level_calib_take_rows(/*T=*/40u, /*max_chunk=*/512u, /*gate_hc_rows=*/63u), 40u);
  ASSERT_EQ(two_level_calib_take_rows(/*T=*/64u, /*max_chunk=*/48u, /*gate_hc_rows=*/63u), 48u);
  ASSERT_EQ(two_level_calib_take_rows(/*T=*/10u, /*max_chunk=*/512u, /*gate_hc_rows=*/63u), 10u);
  ASSERT_EQ(two_level_calib_take_rows(/*T=*/64u, /*max_chunk=*/512u, /*gate_hc_rows=*/0u), 0u);
}

ARCJET_TEST(v18_r2_tree_mtp_kv_upkeep_zero_holes_and_skip_redundant_blk40_root) {
  // Finding #2a: `V18CascadeResult::mtp_kv_written` tracks exact contiguous slots written by
  // blk.40 across Stage 0 (0), Stage 1.5 (1), EAGLE-3 (1), and blk.40 K=3 fallback (fb_cnt),
  // AND skips redundant ungraphed blk40_root_fn when eagle3 == nullptr with no >=6-tok match!
  {
    NgramCascade cascade;
    cascade.set_ema(0.45);
    std::vector<uint32_t> hist = {50u, 51u, 52u, 53u, 54u, 55u, 96u, 50u};
    V18CascadeContext cctx{};
    cctx.cur_token = 50u;
    cctx.history = hist.data();
    cctx.history_len = hist.size();
    cctx.max_rem = 16u;
    cctx.ngram_cascade_enabled = true;

    uint32_t root_calls = 0u;
    auto res = propose_v18_cascade_tree(
        cctx, cascade, /*eagle3=*/nullptr,
        [&](MtpRootCandidates& out_root, xe::gemv::TokenSelectTopKOutput*) {
          ++root_calls;
          out_root.valid = true;
          out_root.count = 1u;
          out_root.ids[0] = 51u;
          out_root.probs[0] = 0.80f;
          return Result<void>::Ok();
        },
        [](uint32_t k, uint32_t* out_toks, uint32_t* out_n) {
          const uint32_t n = std::min<uint32_t>(k, 3u);
          for (uint32_t i = 0u; i < n; ++i) out_toks[i] = 51u + i;
          *out_n = n;
          return Result<void>::Ok();
        });
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(root_calls, 0u);  // Bonus perf win: skipped redundant ungraphed blk40_root_fn!
    ASSERT_EQ(res.value().blk40_calls, 0u);
    ASSERT_EQ(res.value().mtp_kv_written, 3u);
    ASSERT_EQ(res.value().stage, NgramStage::kStage3LeafGraft);
  }
  {
    // Stage 1.5 STILL fires cleanly even when eagle3 == nullptr when >=6-tok suffix matches!
    NgramCascade cascade;
    cascade.set_ema(0.55);
    std::vector<uint32_t> hist = {
        21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u, 30u, 31u, 98u,
        21u, 22u, 23u, 24u, 25u};
    V18CascadeContext cctx{};
    cctx.cur_token = hist.back();
    cctx.history = hist.data();
    cctx.history_len = hist.size();
    cctx.max_rem = 16u;
    cctx.ngram_cascade_enabled = true;

    auto res = propose_v18_cascade_tree(
        cctx, cascade, /*eagle3=*/nullptr,
        [](MtpRootCandidates& out_root, xe::gemv::TokenSelectTopKOutput*) {
          out_root.valid = true;
          out_root.count = 1u;
          out_root.ids[0] = 26u;
          out_root.probs[0] = 0.65f;
          return Result<void>::Ok();
        },
        [](uint32_t k, uint32_t* out_toks, uint32_t* out_n) {
          const uint32_t n = std::min<uint32_t>(k, 3u);
          out_toks[0] = 26u;
          for (uint32_t i = 1u; i < n; ++i) out_toks[i] = 90u + i;
          *out_n = n;
          return Result<void>::Ok();
        });
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res.value().stage, NgramStage::kStage15PostMtp);
    ASSERT_EQ(res.value().mtp_kv_written, 1u);  // Only slot old_mtp_seq valid for Stage 1.5 path!
    ASSERT_EQ(res.value().blk40_calls, 1u);
  }

  // Finding #2b: `plan_tree_mtp_kv_upkeep` leaves ZERO holes on Stage 0, Stage 1.5, EAGLE-3
  // branched trees, and blk.40 K=3 + Stage 3 Leaf Graft!
  {
    uint32_t valid_end = 0u;
    // Stage 0: pos0=10, old_mtp_seq=9, commit_n=4 (new_mtp_seq=13), written=0 -> fill [9..13)
    auto p0 = plan_tree_mtp_kv_upkeep(true, 10u, 4u, 9u, 0u, false, 1024u, &valid_end);
    ASSERT_TRUE(p0.run);
    ASSERT_EQ(valid_end, 9u);
    ASSERT_EQ(p0.slot_lo, 9u);
    ASSERT_EQ(p0.rows, 4u);
    ASSERT_TRUE(p0.prepend_prev_backbone_last);
    ASSERT_EQ(p0.res_hc_first_row, 0u);
    ASSERT_EQ(p0.res_hc_rows, 3u);
    ASSERT_EQ(p0.token_hist_first_pos, 10u);

    // Stage 1.5 or EAGLE-3 partial/branched commit_n=5 (new_mtp_seq=14), written=1 -> fill [10..14)
    auto p15 = plan_tree_mtp_kv_upkeep(true, 10u, 5u, 9u, 1u, true, 1024u, &valid_end);
    ASSERT_TRUE(p15.run);
    ASSERT_EQ(valid_end, 10u);
    ASSERT_EQ(p15.slot_lo, 10u);
    ASSERT_EQ(p15.rows, 4u);
    ASSERT_TRUE(!p15.prepend_prev_backbone_last);
    ASSERT_EQ(p15.res_hc_first_row, 0u);
    ASSERT_EQ(p15.res_hc_rows, 4u);
    ASSERT_EQ(p15.token_hist_first_pos, 11u);

    // blk.40 K=3 + Stage 3 Leaf Graft: commit_n=6 (new_mtp_seq=15), written=3 -> fill [12..15)
    auto p3 = plan_tree_mtp_kv_upkeep(true, 10u, 6u, 9u, 3u, false, 1024u, &valid_end);
    ASSERT_TRUE(p3.run);
    ASSERT_EQ(valid_end, 12u);
    ASSERT_EQ(p3.slot_lo, 12u);
    ASSERT_EQ(p3.rows, 3u);
    ASSERT_TRUE(!p3.prepend_prev_backbone_last);
    ASSERT_EQ(p3.res_hc_first_row, 2u);
    ASSERT_EQ(p3.res_hc_rows, 3u);
    ASSERT_EQ(p3.token_hist_first_pos, 13u);

    // blk.40 K=3 partial accept: commit_n=2 (new_mtp_seq=11), written=3 -> already filled!
    auto p_done = plan_tree_mtp_kv_upkeep(true, 10u, 2u, 9u, 3u, false, 1024u, &valid_end);
    ASSERT_TRUE(!p_done.run);
    ASSERT_EQ(valid_end, 11u);

    // pos0=0, old_mtp_seq=0, commit_n=4 (new_mtp_seq=3), written=0 -> fill [0..3) without prepend!
    auto p_zero = plan_tree_mtp_kv_upkeep(true, 0u, 4u, 0u, 0u, false, 1024u, &valid_end);
    ASSERT_TRUE(p_zero.run);
    ASSERT_EQ(valid_end, 0u);
    ASSERT_EQ(p_zero.slot_lo, 0u);
    ASSERT_EQ(p_zero.rows, 3u);
    ASSERT_TRUE(!p_zero.prepend_prev_backbone_last);
    ASSERT_EQ(p_zero.res_hc_first_row, 0u);
    ASSERT_EQ(p_zero.res_hc_rows, 3u);
    ASSERT_EQ(p_zero.token_hist_first_pos, 1u);

    // Upkeep disabled -> run=false, valid_end exact so fallback zeros [valid_end, new_mtp_seq)
    auto p_off = plan_tree_mtp_kv_upkeep(false, 10u, 6u, 9u, 1u, false, 1024u, &valid_end);
    ASSERT_TRUE(!p_off.run);
    ASSERT_EQ(valid_end, 10u);
  }
}

ARCJET_TEST(v18_r2_decode_graph_sample_cache_key_tracks_two_level_k2) {
  // Finding #3: Changing min_p (0 -> 0.05 with top_k=0) keeps wide_mode==true but changes
  // tl_k2 (128 -> 0); cache MUST invalidate so full exact W8_XE lm_head runs!
  const uint32_t k2_wide_no_minp =
      decode_graph_two_level_k2(DecodeSelectMode::DualPivotSample, 0u, false, 0.0f);
  const uint32_t k2_wide_minp =
      decode_graph_two_level_k2(DecodeSelectMode::DualPivotSample, 0u, false, 0.05f);
  const uint32_t k2_narrow_64 =
      decode_graph_two_level_k2(DecodeSelectMode::DualPivotSample, 64u, false, 0.0f);
  const uint32_t k2_narrow_200 =
      decode_graph_two_level_k2(DecodeSelectMode::DualPivotSample, 200u, false, 0.0f);
  ASSERT_EQ(k2_wide_no_minp, 128u);
  ASSERT_EQ(k2_wide_minp, 0u);
  ASSERT_EQ(k2_narrow_64, 128u);
  ASSERT_EQ(k2_narrow_200, 0u);

  ASSERT_TRUE(decode_graph_sample_cache_stale(true, k2_wide_no_minp, true, k2_wide_minp));
  ASSERT_TRUE(decode_graph_sample_cache_stale(false, k2_narrow_64, false, k2_narrow_200));
  ASSERT_TRUE(decode_graph_sample_cache_stale(false, k2_narrow_64, true, k2_wide_no_minp));
  ASSERT_TRUE(!decode_graph_sample_cache_stale(true, k2_wide_no_minp, true, k2_wide_no_minp));
  ASSERT_TRUE(!decode_graph_sample_cache_stale(true, k2_wide_minp, true, k2_wide_minp));
}

ARCJET_TEST(v18_r2_push_eagle3_aux_aligned_clears_stale_turn1_async_fc) {
  // Finding #4: Turn-2 prefill MUST clear stale Turn-1 rejected async_valid fc.q8 cache via
  // rewind(expected_pos0) before push_aux(), and skip/rewind misaligned aux_positions!
  SynthE3WireSpec sp{};
  const auto e3_bin = build_mini_e3l4_v2(sp);
  Eagle3HostCallbacks host{};
  host.expected_hidden_size = sp.H;
  host.embed_cb = [&](uint32_t tok, float* out) {
    for (uint32_t i = 0u; i < sp.H; ++i) {
      out[i] = 0.2f * std::sin(static_cast<float>(tok * 13u + i * 7u) * 0.05f);
    }
  };
  Eagle3Config ecfg{};
  ecfg.isa = Eagle3Isa::kScalar;
  ecfg.pin_policy = Eagle3PinPolicy::kUnpinned;
  ecfg.num_threads = 2u;
  ecfg.screen_top_n = 0u;
  ecfg.tree.kmax = 4u;

  Eagle3CpuDrafter d_turn, d_ref;
  ASSERT_TRUE(d_turn.load_from_memory(e3_bin.data(), e3_bin.size(), host, ecfg).ok());
  ASSERT_TRUE(d_ref.load_from_memory(e3_bin.data(), e3_bin.size(), host, ecfg).ok());

  const size_t row_floats = static_cast<size_t>(3u) * sp.H;
  std::vector<float> turn1_aux(4u * row_floats, 0.0f);
  for (size_t i = 0u; i < turn1_aux.size(); ++i) {
    turn1_aux[i] = 0.1f * std::sin(static_cast<float>(i + 1u) * 0.07f);
  }
  std::vector<float> stale_garbage(3u * row_floats, 0.0f);
  for (size_t i = 0u; i < stale_garbage.size(); ++i) {
    stale_garbage[i] = ((i & 1u) ? 95.0f : -95.0f);  // Poisoned Turn-1 rejected draft projections!
  }
  std::vector<float> turn2_real(2u * row_floats, 0.0f);
  for (size_t i = 0u; i < turn2_real.size(); ++i) {
    turn2_real[i] = 0.25f * std::cos(static_cast<float>(i + 11u) * 0.09f);
  }

  // Turn 1: push 4 real rows [0..4), then leave stale async_valid covering [3..6) on d_turn!
  ASSERT_TRUE(push_eagle3_aux_aligned(d_turn, turn1_aux.data(), 4u, /*expected_pos0=*/0u).ok());
  ASSERT_TRUE(d_turn.submit_fc_async(stale_garbage.data(), 3u, /*base_pos=*/3u).ok());
  ASSERT_TRUE(d_turn.wait_fc().ok());

  // Turn 2: prefill 2 new user prompt tokens at pos0 = 4!
  ASSERT_TRUE(push_eagle3_aux_aligned(d_turn, turn2_real.data(), 2u, /*expected_pos0=*/4u).ok());
  ASSERT_EQ(d_turn.aux_positions(), 6u);

  // Reference: clean Turn 1 [0..4) + clean Turn 2 [4..6), zero stale async_fc!
  ASSERT_TRUE(d_ref.push_aux(turn1_aux.data(), 4u).ok());
  ASSERT_TRUE(d_ref.push_aux(turn2_real.data(), 2u).ok());
  ASSERT_EQ(d_ref.aux_positions(), 6u);

  const uint32_t hist[7] = {1u, 2u, 3u, 4u, 5u, 6u, 7u};
  DraftTreeProposal p_turn{}, p_ref{};
  ASSERT_TRUE(d_turn.propose_tree(hist, 7u, nullptr, 4u, p_turn).ok());
  ASSERT_TRUE(d_ref.propose_tree(hist, 7u, nullptr, 4u, p_ref).ok());
  ASSERT_EQ(p_turn.active_b, p_ref.active_b);
  for (uint32_t i = 0u; i < p_ref.active_b; ++i) {
    ASSERT_EQ(p_turn.tokens[i], p_ref.tokens[i]);
    ASSERT_NEAR(p_turn.node_probs[i], p_ref.node_probs[i], 1e-5f);
  }

  // Misaligned push (drafter behind expected_pos0=10): cleanly skipped without corrupting state!
  ASSERT_TRUE(push_eagle3_aux_aligned(d_turn, turn2_real.data(), 2u, /*expected_pos0=*/10u).ok());
  ASSERT_EQ(d_turn.aux_positions(), 6u);

  // Ahead push (drafter at 6 > expected_pos0=4): rewinds to 4 and appends 2 -> 6!
  ASSERT_TRUE(push_eagle3_aux_aligned(d_turn, turn2_real.data(), 2u, /*expected_pos0=*/4u).ok());
  ASSERT_EQ(d_turn.aux_positions(), 6u);
}

ARCJET_TEST(v18_t08b_zero_alloc_rebind_refresh_and_cascade_parity) {
  // 1. `plan_mtp_rebind_graph_refresh`: arms `radix_regime` BEFORE recording so subsequent
  //    verify steps never wipe pre-recorded greedy wide graphs, and pre-records greedy wide
  //    graphs after slot rebind / Turn-1 two-level LM head calibration invalidation.
  {
    const auto p_short = plan_mtp_rebind_graph_refresh(
        /*copy_block_active=*/true, /*mutable_supported=*/true, /*qsa_radix_topk_enabled=*/true,
        /*seq_len=*/198u);
    ASSERT_TRUE(p_short.arm_radix_regime);
    ASSERT_TRUE(!p_short.radix_active);
    ASSERT_TRUE(p_short.record_greedy_wide);

    const auto p_long = plan_mtp_rebind_graph_refresh(
        /*copy_block_active=*/true, /*mutable_supported=*/true, /*qsa_radix_topk_enabled=*/true,
        /*seq_len=*/40000u);
    ASSERT_TRUE(p_long.arm_radix_regime);
    ASSERT_TRUE(p_long.radix_active);
    ASSERT_TRUE(p_long.record_greedy_wide);

    const auto p_long_no_radix = plan_mtp_rebind_graph_refresh(
        /*copy_block_active=*/true, /*mutable_supported=*/true, /*qsa_radix_topk_enabled=*/false,
        /*seq_len=*/40000u);
    ASSERT_TRUE(p_long_no_radix.arm_radix_regime);
    ASSERT_TRUE(!p_long_no_radix.radix_active);
    ASSERT_TRUE(p_long_no_radix.record_greedy_wide);

    const auto p_no_wide = plan_mtp_rebind_graph_refresh(
        /*copy_block_active=*/false, /*mutable_supported=*/true, /*qsa_radix_topk_enabled=*/true,
        /*seq_len=*/198u);
    ASSERT_TRUE(p_no_wide.arm_radix_regime);
    ASSERT_TRUE(!p_no_wide.record_greedy_wide);

    const auto p_no_mut = plan_mtp_rebind_graph_refresh(
        /*copy_block_active=*/true, /*mutable_supported=*/false, /*qsa_radix_topk_enabled=*/true,
        /*seq_len=*/198u);
    ASSERT_TRUE(!p_no_mut.arm_radix_regime);
    ASSERT_TRUE(!p_no_mut.record_greedy_wide);

    // Sampled multi-agent rebind (`for_greedy=false`) and `prompt_lookup=false` skip recording
    // unused greedy wide graphs while still arming `radix_regime`.
    const auto p_sampled = plan_mtp_rebind_graph_refresh(
        /*copy_block_active=*/true, /*mutable_supported=*/true, /*qsa_radix_topk_enabled=*/true,
        /*seq_len=*/40000u, /*for_greedy=*/false, /*prompt_lookup_enabled=*/true);
    ASSERT_TRUE(p_sampled.arm_radix_regime);
    ASSERT_TRUE(p_sampled.radix_active);
    ASSERT_TRUE(!p_sampled.record_greedy_wide);

    const auto p_lookup_off = plan_mtp_rebind_graph_refresh(
        /*copy_block_active=*/true, /*mutable_supported=*/true, /*qsa_radix_topk_enabled=*/true,
        /*seq_len=*/198u, /*for_greedy=*/true, /*prompt_lookup_enabled=*/false);
    ASSERT_TRUE(p_lookup_off.arm_radix_regime);
    ASSERT_TRUE(!p_lookup_off.record_greedy_wide);

    // `verify_uses_radix_partitioned`: caps partitioned radix top-K at M <= 16 (`kQsaRadixMaxPartitionedT`)
    // so wide rungs M = 17, 25, 33 at seq_len >= 32768 fall back to single-WG selection instead of
    // OOMing the pre-allocated 2.10 MiB radix scratch!
    ASSERT_TRUE(!verify_uses_radix_partitioned(/*radix_active=*/true, /*M=*/0u));
    ASSERT_TRUE(verify_uses_radix_partitioned(/*radix_active=*/true, /*M=*/1u));
    ASSERT_TRUE(verify_uses_radix_partitioned(/*radix_active=*/true, /*M=*/16u));
    ASSERT_TRUE(!verify_uses_radix_partitioned(/*radix_active=*/true, /*M=*/17u));
    ASSERT_TRUE(!verify_uses_radix_partitioned(/*radix_active=*/true, /*M=*/25u));
    ASSERT_TRUE(!verify_uses_radix_partitioned(/*radix_active=*/true, /*M=*/33u));
    ASSERT_TRUE(!verify_uses_radix_partitioned(/*radix_active=*/false, /*M=*/16u));
    ASSERT_TRUE(!verify_uses_radix_partitioned(/*radix_active=*/false, /*M=*/25u));
  }

  // 2. Bit-exact parity of `propose_v18_cascade_tree_into` (`has_tail_token=true`) vs
  //    `propose_v18_cascade_tree` (`has_tail_token=false`) across Stage 0, Stage 1.5, and Stage 3.
  auto check_stage_parity = [](const std::vector<uint32_t>& full_hist, double ema,
                               uint32_t root_cand, uint32_t fb0, uint32_t fb1, uint32_t fb2,
                               NgramStage expected_stage) {
    NgramCascade c_into, c_val;
    c_into.set_ema(ema);
    c_val.set_ema(ema);

    struct CbData {
      uint32_t rc, f0, f1, f2;
    } cbd{root_cand, fb0, fb1, fb2};
    V18CascadeCallbacks cbs{};
    cbs.user = &cbd;
    cbs.blk40_root_fn = [](void* u, MtpRootCandidates& out_root,
                           xe::gemv::TokenSelectTopKOutput*) -> Result<void> {
      const auto* d = static_cast<const CbData*>(u);
      out_root.valid = true;
      out_root.count = 1u;
      out_root.ids[0] = d->rc;
      out_root.probs[0] = 0.85f;
      return Result<void>::Ok();
    };
    cbs.blk40_fallback_fn = [](void* u, uint32_t k, uint32_t* toks, uint32_t* n) -> Result<void> {
      const auto* d = static_cast<const CbData*>(u);
      const uint32_t arr[3] = {d->f0, d->f1, d->f2};
      const uint32_t cnt = std::min<uint32_t>(k, 3u);
      for (uint32_t i = 0u; i < cnt; ++i) toks[i] = arr[i];
      *n = cnt;
      return Result<void>::Ok();
    };

    V18CascadeContext ctx_into{};
    ctx_into.cur_token = full_hist.back();
    ctx_into.history = full_hist.data();
    ctx_into.history_len = full_hist.size() - 1u;
    ctx_into.has_tail_token = true;
    ctx_into.max_rem = kMaxTreeNodes;
    ctx_into.ngram_cascade_enabled = true;

    V18CascadeContext ctx_val = ctx_into;
    ctx_val.history_len = full_hist.size();
    ctx_val.has_tail_token = false;

    V18CascadeResult out_into{};
    ASSERT_TRUE(propose_v18_cascade_tree_into(ctx_into, c_into, nullptr, cbs, out_into).ok());
    auto out_val_res = propose_v18_cascade_tree(
        ctx_val, c_val, nullptr,
        [&](MtpRootCandidates& r, xe::gemv::TokenSelectTopKOutput* s) {
          return cbs.blk40_root_fn(cbs.user, r, s);
        },
        [&](uint32_t k, uint32_t* t, uint32_t* n) {
          return cbs.blk40_fallback_fn(cbs.user, k, t, n);
        });
    ASSERT_TRUE(out_val_res.ok());
    const auto& out_val = out_val_res.value();

    ASSERT_EQ(static_cast<uint32_t>(out_into.stage), static_cast<uint32_t>(expected_stage));
    ASSERT_EQ(static_cast<uint32_t>(out_into.stage), static_cast<uint32_t>(out_val.stage));
    ASSERT_EQ(out_into.tree.active_b, out_val.tree.active_b);
    ASSERT_EQ(out_into.mtp_kv_written, out_val.mtp_kv_written);
    ASSERT_EQ(out_into.blk40_calls, out_val.blk40_calls);
    for (uint32_t i = 0u; i < out_val.tree.active_b; ++i) {
      ASSERT_EQ(out_into.tree.tokens[i], out_val.tree.tokens[i]);
      ASSERT_EQ(out_into.tree.parent[i], out_val.tree.parent[i]);
    }
    return out_into;
  };

  // Stage 0 (ema=0.80, 10-token suffix match) + FixedTokenList<16> full 15-token emit check.
  std::vector<uint32_t> h0;
  for (uint32_t i = 0u; i < 40u; ++i) h0.push_back(100u + (i % 20u));
  const auto r0 = check_stage_parity(h0, 0.80, 100u, 100u, 101u, 102u, NgramStage::kStage0PreMtp);
  ASSERT_EQ(r0.tree.active_b, 15u);
  std::array<uint32_t, kMaxTreeNodes> argmax{};
  std::vector<uint32_t> expected_emitted;
  for (uint32_t i = 0u; i < r0.tree.active_b; ++i) {
    argmax[i] = (i + 1u < r0.tree.active_b) ? r0.tree.tokens[i + 1u] : 999u;
    expected_emitted.push_back(argmax[i]);
  }
  const TreeVerifyDecision dec0 = verify_tree_greedy(r0.tree, argmax.data());
  ASSERT_EQ(dec0.commit_n, 15u);
  ASSERT_EQ(dec0.emitted_tokens.size(), 15u);
  ASSERT_TRUE(dec0.emitted_tokens == expected_emitted);

  // Stage 1.5 (ema=0.60 < 0.70 suppresses Stage 0; 6-token match at history + fb0 triggers Stage 1.5).
  std::vector<uint32_t> h15 = {10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u,
                               99u, 10u, 11u, 12u, 13u, 14u};
  (void)check_stage_parity(h15, 0.60, 15u, 15u, 888u, 889u, NgramStage::kStage15PostMtp);

  // Stage 3 Leaf Graft (ema=0.45 < 0.50 suppresses Stage 0 & 1.5; real >= 4-token leaf match
  // [29, 30, 31, 32] triggers Stage 3 leaf graft capped at B <= 8!).
  std::vector<uint32_t> h3 = {29u, 30u, 31u, 32u, 33u, 34u, 35u, 36u, 37u, 38u, 77u, 78u, 29u};
  const auto r3 = check_stage_parity(h3, 0.45, 30u, 30u, 31u, 32u, NgramStage::kStage3LeafGraft);
  ASSERT_TRUE(r3.tree.active_b >= 6u && r3.tree.active_b <= 8u);
}

ARCJET_TEST(v18_perf_boost_tree_verify_cache_32way_hit_rate_eviction_and_telemetry) {
  ASSERT_EQ(kTreeVerifyCacheSlots, 32u);

  TreeVerifyGraphLruPolicy cache;
  ASSERT_EQ(cache.capacity(), 32u);

  auto make_key = [](uint32_t b, uint32_t cur_slot, VerifyReadoutMode mode,
                     uint32_t slot_base = 0u) {
    TreeVerifyGraphKey k{};
    k.valid = true;
    k.B = b;
    k.qsa_skip = true;
    k.skip_idx_k = false;
    k.active_slot = cur_slot & 1u;
    k.prev_slot = (cur_slot & 1u) ^ 1u;
    k.readout_mode = mode;
    k.slot_base = slot_base;
    k.eagle3_overlap = false;
    return k;
  };

  // 1. Cycle 32 distinct active keys (B in {4..11} x 2 tape slots x greedy/sampled = 32 keys!)
  //    across 25 rounds (800 lookups): ZERO evictions, hit_rate == 768/800 == 96.0% >= 95%,
  //    and ZERO heap allocations!
  std::vector<TreeVerifyGraphKey> keys;
  keys.reserve(32u);
  for (uint32_t b = 4u; b <= 11u; ++b) {
    for (uint32_t s = 0u; s < 2u; ++s) {
      keys.push_back(make_key(b, s, VerifyReadoutMode::kGreedyArgmax));
      keys.push_back(make_key(b, s, VerifyReadoutMode::kSparseTopK));
    }
  }
  ASSERT_EQ(keys.size(), 32u);

  {
    ScopedV18AllocCounter allocs;
    for (uint32_t round = 0u; round < 25u; ++round) {
      for (const auto& k : keys) {
        const auto lr = cache.lookup_or_assign(k);
        if (round == 0u) {
          ASSERT_TRUE(!lr.hit);
          ASSERT_TRUE(!lr.evicted);
          cache.commit_valid(lr.entry_index, k);
        } else {
          ASSERT_TRUE(lr.hit);
          ASSERT_TRUE(!lr.evicted);
        }
      }
    }
    ASSERT_EQ(allocs.count(), 0ULL);
  }
  ASSERT_EQ(cache.misses(), 32ULL);
  ASSERT_EQ(cache.hits(), 768ULL);
  ASSERT_EQ(cache.evictions(), 0ULL);

  // 2. Uncommitted miss (simulated recording failure) must NOT corrupt cache occupancy.
  {
    const auto bad_key = make_key(15u, 0u, VerifyReadoutMode::kGreedyArgmax, 64u);
    const auto lr = cache.lookup_or_assign(bad_key);
    ASSERT_TRUE(!lr.hit);
    ASSERT_TRUE(lr.evicted);
    ASSERT_EQ(lr.entry_index, 0u);  // keys[0] was least recently used!
    ASSERT_EQ(cache.evictions(), 1ULL);
    // Do NOT call commit_valid(lr.entry_index, bad_key) -> next lookup of bad_key MUST still miss
    // and reuse that exact invalid slot with zero extra evictions!
    const auto lr2 = cache.lookup_or_assign(bad_key);
    ASSERT_TRUE(!lr2.hit);
    ASSERT_TRUE(!lr2.evicted);
    ASSERT_EQ(lr2.entry_index, 0u);
    cache.commit_valid(lr2.entry_index, bad_key);
    const auto lr3 = cache.lookup_or_assign(bad_key);
    ASSERT_TRUE(lr3.hit);
    ASSERT_EQ(lr3.entry_index, 0u);
    // Recently touched key keys[31] must STILL be resident!
    const auto lr_hot = cache.lookup_or_assign(keys[31]);
    ASSERT_TRUE(lr_hot.hit);
  }

  // 3. MtpStats tree_cache_hits/misses telemetry & allocation-free formatting.
  MtpStats st{};
  st.tree_steps = 800u;
  st.tree_cache_hits = 768u;
  st.tree_cache_misses = 32u;
  st.tree_cache_evictions = 0u;
  st.hetero_cache_hits = 190u;
  st.hetero_cache_misses = 10u;
  ASSERT_NEAR(st.tree_cache_hit_rate(), 0.96, 1e-9);
  char buf[256]{};
  {
    ScopedV18AllocCounter allocs;
    format_mtp_tree_cache_telemetry(st, buf, sizeof(buf));
    ASSERT_EQ(allocs.count(), 0ULL);
  }
  const std::string line(buf);
  ASSERT_TRUE(line.find("tree_cache_hits=768") != std::string::npos);
  ASSERT_TRUE(line.find("tree_cache_misses=32") != std::string::npos);
  ASSERT_TRUE(line.find("96.0%") != std::string::npos);
}

ARCJET_TEST(v18_perf_boost_stage3_leaf_graft_tight_b_no_eagle3) {
  struct FbData {
    std::array<uint32_t, 3> toks;
  };
  V18CascadeCallbacks cbs{};
  cbs.blk40_root_fn = [](void* u, MtpRootCandidates& out_root,
                         xe::gemv::TokenSelectTopKOutput*) -> Result<void> {
    const auto* d = static_cast<const FbData*>(u);
    out_root.valid = true;
    out_root.count = 1u;
    out_root.ids[0] = d->toks[0];
    out_root.probs[0] = 0.30f;
    return Result<void>::Ok();
  };
  cbs.blk40_fallback_fn = [](void* u, uint32_t k, uint32_t* out_toks,
                             uint32_t* out_n) -> Result<void> {
    const auto* d = static_cast<const FbData*>(u);
    const uint32_t cnt = std::min<uint32_t>(k, 3u);
    for (uint32_t i = 0u; i < cnt; ++i) out_toks[i] = d->toks[i];
    *out_n = cnt;
    return Result<void>::Ok();
  };

  // 1. Weak 3-token suffix match [30, 31, 32] with eagle3 == nullptr MUST NOT inflate B!
  {
    NgramCascade cascade;
    cascade.set_ema(0.45);
    const auto orig_cfg = cascade.config();
    std::vector<uint32_t> hist = {30u, 31u, 32u, 33u, 34u, 35u, 36u, 37u, 38u, 77u, 78u, 79u};
    FbData fbd{{30u, 31u, 32u}};
    cbs.user = &fbd;
    V18CascadeContext ctx{};
    ctx.cur_token = hist.back();
    ctx.history = hist.data();
    ctx.history_len = hist.size() - 1u;
    ctx.has_tail_token = true;
    ctx.max_rem = kMaxTreeNodes;
    ctx.ngram_cascade_enabled = true;
    ctx.is_code_or_tool = true;

    V18CascadeResult out{};
    {
      ScopedV18AllocCounter allocs;
      ASSERT_TRUE(propose_v18_cascade_tree_into(ctx, cascade, /*eagle3=*/nullptr, cbs, out).ok());
      ASSERT_EQ(allocs.count(), 0ULL);
    }
    ASSERT_EQ(static_cast<uint32_t>(out.stage), static_cast<uint32_t>(NgramStage::kNone));
    ASSERT_EQ(out.tree.active_b, 4u);
    ASSERT_EQ(cascade.config().stage3_min_match, orig_cfg.stage3_min_match);
  }

  // 2. Real 4-token suffix match [29, 30, 31, 32]:
  //    - Code/tool (`is_code_or_tool = true`): fires Stage 3 AND caps B <= 8 (even with 8 tail toks!).
  //    - Non-code prose (`is_code_or_tool = false`): requires >= 6-token match, so 4-tok is skipped!
  {
    std::vector<uint32_t> hist = {29u, 30u, 31u, 32u, 40u, 41u, 42u, 43u, 44u, 45u, 46u, 47u,
                                  99u, 98u, 29u};
    FbData fbd{{30u, 31u, 32u}};
    cbs.user = &fbd;

    NgramCascade c_code;
    c_code.set_ema(0.45);
    V18CascadeContext ctx_code{};
    ctx_code.cur_token = hist.back();
    ctx_code.history = hist.data();
    ctx_code.history_len = hist.size() - 1u;
    ctx_code.has_tail_token = true;
    ctx_code.max_rem = kMaxTreeNodes;
    ctx_code.ngram_cascade_enabled = true;
    ctx_code.is_code_or_tool = true;
    V18CascadeResult out_code{};
    ASSERT_TRUE(propose_v18_cascade_tree_into(ctx_code, c_code, nullptr, cbs, out_code).ok());
    ASSERT_EQ(static_cast<uint32_t>(out_code.stage),
              static_cast<uint32_t>(NgramStage::kStage3LeafGraft));
    ASSERT_EQ(out_code.tree.active_b, 8u);  // Strictly capped at B <= 8!

    NgramCascade c_prose;
    c_prose.set_ema(0.45);
    V18CascadeContext ctx_prose = ctx_code;
    ctx_prose.is_code_or_tool = false;
    V18CascadeResult out_prose{};
    ASSERT_TRUE(propose_v18_cascade_tree_into(ctx_prose, c_prose, nullptr, cbs, out_prose).ok());
    ASSERT_EQ(static_cast<uint32_t>(out_prose.stage), static_cast<uint32_t>(NgramStage::kNone));
    ASSERT_EQ(out_prose.tree.active_b, 4u);
  }

  // 3. Real 6-token suffix match on non-code prose (`is_code_or_tool = false`) fires Stage 3,
  //    strictly capped at B <= 8!
  {
    std::vector<uint32_t> hist = {27u, 28u, 29u, 30u, 31u, 32u, 50u, 51u, 52u, 53u, 54u, 55u,
                                  99u, 27u, 28u, 29u};
    FbData fbd{{30u, 31u, 32u}};
    cbs.user = &fbd;
    NgramCascade c_prose;
    c_prose.set_ema(0.45);
    V18CascadeContext ctx{};
    ctx.cur_token = hist.back();
    ctx.history = hist.data();
    ctx.history_len = hist.size() - 1u;
    ctx.has_tail_token = true;
    ctx.max_rem = kMaxTreeNodes;
    ctx.ngram_cascade_enabled = true;
    ctx.is_code_or_tool = false;
    V18CascadeResult out{};
    ASSERT_TRUE(propose_v18_cascade_tree_into(ctx, c_prose, nullptr, cbs, out).ok());
    ASSERT_EQ(static_cast<uint32_t>(out.stage),
              static_cast<uint32_t>(NgramStage::kStage3LeafGraft));
    ASSERT_EQ(out.tree.active_b, 8u);
  }
}

ARCJET_TEST(v18_perf_boost_hetero_moe_cached_plan_zero_rerecord_and_folded_combine_parity) {
  // 1. Verify USM_Host hetero staging budget stays strictly tiny (<< 16 MiB ADR-0003 cap).
  const uint64_t staging_bytes = hetero_staging_host_bytes(/*max_tokens=*/16u, /*hidden_size=*/2048u,
                                                           /*top_k=*/8u);
  ASSERT_TRUE(staging_bytes > 0ULL);
  ASSERT_TRUE(staging_bytes <= 300ULL * 1024ULL);  // ~257 KiB << 16 MiB ADR-0003 cap!
  ASSERT_EQ(hetero_staging_host_bytes(0u, 2048u, 8u), 0ULL);

  // 2. Verify cached Hetero MoE execution plan eliminates ALL 120 per-step CL re-records,
  //    ALL 120 separate download_from_device submits, ALL 40 upload_to_device submits, AND ALL 40
  //    tree_commit_cl_ submits!
  {
    const auto hit_plan = plan_hetero_verify_step(/*num_layers=*/40u, /*cache_hit=*/true,
                                                  /*mutable_supported=*/true);
    ASSERT_EQ(hit_plan.pre_moe_records, 0u);
    ASSERT_EQ(hit_plan.post_moe_records, 0u);
    ASSERT_EQ(hit_plan.head_records, 0u);
    ASSERT_EQ(hit_plan.total_re_records(), 0u);
    ASSERT_EQ(hit_plan.separate_d2h_submits, 0u);
    ASSERT_EQ(hit_plan.separate_h2d_submits, 0u);
    ASSERT_EQ(hit_plan.separate_commit_submits, 0u);
    ASSERT_EQ(hit_plan.total_submits, 81u);  // 40 pre_moe + 40 post_moe + 1 head (vs 281 before!)

    const auto miss_plan = plan_hetero_verify_step(/*num_layers=*/40u, /*cache_hit=*/false,
                                                   /*mutable_supported=*/true);
    ASSERT_EQ(miss_plan.pre_moe_records, 40u);
    ASSERT_EQ(miss_plan.post_moe_records, 40u);
    ASSERT_EQ(miss_plan.head_records, 1u);
    ASSERT_EQ(miss_plan.separate_d2h_submits, 0u);
    ASSERT_EQ(miss_plan.separate_h2d_submits, 0u);
    ASSERT_EQ(miss_plan.separate_commit_submits, 0u);
    ASSERT_EQ(miss_plan.total_submits, 81u);
  }

  // 3. Verify HeteroTreeGraphLruPolicy (16-way) hits >= 95% with ZERO heap allocs!
  {
    ASSERT_TRUE(kHeteroTreeCacheSlots >= 16u);
    HeteroTreeGraphLruPolicy hcache;
    std::vector<TreeVerifyGraphKey> hkeys;
    for (uint32_t b = 4u; b <= 15u; ++b) {
      TreeVerifyGraphKey k{};
      k.valid = true;
      k.B = b;
      k.qsa_skip = true;
      k.active_slot = 0u;
      k.prev_slot = 1u;
      k.readout_mode = VerifyReadoutMode::kGreedyArgmax;
      hkeys.push_back(k);
    }
    ScopedV18AllocCounter allocs;
    for (uint32_t round = 0u; round < 25u; ++round) {
      for (const auto& k : hkeys) {
        const auto lr = hcache.lookup_or_assign(k);
        if (!lr.hit) hcache.commit_valid(lr.entry_index, k);
      }
    }
    ASSERT_EQ(allocs.count(), 0ULL);
    ASSERT_EQ(hcache.evictions(), 0ULL);
    ASSERT_EQ(hcache.misses(), 12ULL);
    ASSERT_EQ(hcache.hits(), 288ULL);  // 96.0% hit rate!
  }

  // 4. Verify exact numerical parity of folded two-step hc_combine + fused RMSNorm
  //    (`post_moe_cl[l]` combines GPU routed + shared; start of `pre_moe_cl[l+1]` / `head_cl`
  //     combines CPU routed + next RMSNorm) vs monolithic routed + shared + RMSNorm!
  {
    ScopedEnv env_2lvl("ARCJET_LM_HEAD_2LVL", "0");
    ScopedEnv env_hi6("ARCJET_LM_HEAD_HI6", "0");
    SyntheticV18Spec spec{};
    spec.cfg = make_v18_mini_cfg(/*num_layers=*/2u, /*moe_inter=*/512u, /*num_experts=*/4u,
                                 /*vocab_size=*/128u);
    spec.moe_dtype = ArcjetDType::W4_XE;
    const fs::path path = build_synthetic_v18_arcjet("hetero_folded_combine_parity", spec);

    HostMemoryWeightBackend b_mono, b_split;
    Qwen4Weights w_mono, w_split;
    {
      ScopedEnv env_h("ARCJET_HETERO_MOE", "0");
      ASSERT_TRUE(w_mono.load(path.string(), &b_mono, false).ok());
    }
    {
      ScopedEnv env_h("ARCJET_HETERO_MOE", "1");
      w_split.set_hetero_moe_test_overrides(runtime::CpuMoeIsa::kScalar,
                                            /*simulated_mem_avail=*/32ULL << 30);
      ASSERT_TRUE(w_split.load(path.string(), &b_split, false).ok());
    }

    const uint32_t B = 4u, HC = 4u, D = 256u, K = 2u;
    const float eps = spec.cfg.rms_norm_eps;
    auto* mb = w_split.hetero_mailbox();
    ASSERT_TRUE(mb != nullptr);
    const uint64_t ep = mb->allocate_epoch();
    std::vector<float> x_in(B * D);
    for (uint32_t i = 0u; i < B * D; ++i) x_in[i] = 0.2f * std::cos(static_cast<float>(i) * 0.05f);

    std::vector<float> cpu_out_f32(B * D, 0.0f);
    runtime::HeteroLayerRequest req{};
    req.layer_idx = 0u;
    req.M = B;
    req.hidden_size = D;
    req.top_k = K;
    req.input_dtype = runtime::HeteroActDType::FP32;
    req.include_shared_expert = false;
    req.epoch = ep;
    req.input_act_ptr = x_in.data();
    req.cpu_out_fp16_ptr = nullptr;  // Verify CpuMoeWorker works with FP32-only output!
    req.cpu_out_f32_ptr = cpu_out_f32.data();
    for (uint32_t b = 0u; b < B; ++b) {
      req.active_expert_ids[b * K + 0u] = b % 4u;
      req.active_expert_ids[b * K + 1u] = (b + 1u) % 4u;
      req.expert_weights[b * K + 0u] = 0.65f;
      req.expert_weights[b * K + 1u] = 0.35f;
    }
    {
      auto pr = mb->publish_layer(req);
      ASSERT_TRUE(pr.ok());
      runtime::HeteroLayerWaitGuard guard(mb, pr.value());
      ASSERT_TRUE(guard.wait().ok());
    }

    auto fp16_to_f32 = [](uint16_t h) -> float {
      const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16u;
      const uint32_t e = (h >> 10u) & 0x1Fu;
      const uint32_t m = h & 0x03FFu;
      uint32_t bits = (e == 0u) ? s : ((e == 31u) ? (s | 0x7F800000u | (m << 13u))
                                                  : (s | ((e + 112u) << 23u) | (m << 13u)));
      float f = 0.0f;
      std::memcpy(&f, &bits, sizeof(float));
      return f;
    };
    auto eval_w4_routed = [&](const MoeLayerWeights& mw, uint32_t inter) {
      std::vector<float> out(B * D, 0.0f);
      auto mv = [&](const uint8_t* w_base, uint32_t N, uint32_t K_dim, const float* x, float* y) {
        const uint32_t nb_cnt = (N + 7u) / 8u;
        const uint32_t kb32 = (K_dim + 31u) / 32u;
        const auto* p1 = reinterpret_cast<const uint32_t*>(w_base);
        const auto* p2 =
            reinterpret_cast<const uint16_t*>(w_base + static_cast<size_t>(nb_cnt) * kb32 * 128u);
        for (uint32_t n = 0u; n < N; ++n) {
          const uint32_t nb = n / 8u, lane = n % 8u;
          double acc = 0.0;
          for (uint32_t kb = 0u; kb < kb32; ++kb) {
            const float sc = fp16_to_f32(p2[(static_cast<size_t>(nb) * kb32 + kb) * 8u + lane]);
            double bs = 0.0;
            for (uint32_t u = 0u; u < 4u; ++u) {
              const uint32_t word = p1[(static_cast<size_t>(nb) * kb32 + kb) * 32u + u * 8u + lane];
              for (uint32_t bi = 0u; bi < 8u; ++bi) {
                const uint32_t col = kb * 32u + u * 8u + bi;
                if (col < K_dim) {
                  bs += static_cast<double>(static_cast<int>((word >> (bi * 4u)) & 0xFu) - 8) *
                        static_cast<double>(x[col]);
                }
              }
            }
            acc += static_cast<double>(sc) * bs;
          }
          y[n] = static_cast<float>(acc);
        }
      };
      std::vector<float> g(inter), u(inter), act(inter), dn(D);
      for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t ki = 0u; ki < K; ++ki) {
          const uint32_t e = req.active_expert_ids[b * K + ki];
          const float wt = req.expert_weights[b * K + ki];
          mv(static_cast<const uint8_t*>(mw.w_exp_gate.data) + e * mw.w_exp_gate.expert_stride_bytes,
             inter, D, x_in.data() + b * D, g.data());
          mv(static_cast<const uint8_t*>(mw.w_exp_up.data) + e * mw.w_exp_up.expert_stride_bytes,
             inter, D, x_in.data() + b * D, u.data());
          for (uint32_t j = 0u; j < inter; ++j) act[j] = (g[j] / (1.0f + std::exp(-g[j]))) * u[j];
          mv(static_cast<const uint8_t*>(mw.w_exp_down.data) + e * mw.w_exp_down.expert_stride_bytes,
             D, inter, act.data(), dn.data());
          for (uint32_t d = 0u; d < D; ++d) out[b * D + d] += wt * dn[d];
        }
      }
      return out;
    };

    const std::vector<float> y_mono_routed = eval_w4_routed(w_mono.layers()[0].moe, 512u);
    const std::vector<float> y_gpu_routed = eval_w4_routed(w_split.layers()[0].moe, 320u);

    // Simulate shared expert output, initial res_hc, inject, and next-layer w_norm.
    std::vector<float> y_shared(B * D), inject(B * HC), w_norm_next(HC * D);
    std::vector<float> res_mono(B * HC * D), res_folded(B * HC * D);
    for (uint32_t i = 0u; i < B * D; ++i) y_shared[i] = 0.05f * std::sin(static_cast<float>(i));
    for (uint32_t i = 0u; i < B * HC; ++i) inject[i] = -0.3f + 0.1f * static_cast<float>(i % 7u);
    for (uint32_t i = 0u; i < HC * D; ++i) w_norm_next[i] = 1.0f + 0.02f * static_cast<float>(i % 11u);
    for (uint32_t i = 0u; i < B * HC * D; ++i) {
      res_mono[i] = res_folded[i] = 0.1f * std::sin(static_cast<float>(i) * 0.07f);
    }

    auto hc_combine_ref = [&](std::vector<float>& res, const std::vector<float>& y) {
      for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t s = 0u; s < HC; ++s) {
          const float sc = 2.0f / (1.0f + std::exp(-inject[b * HC + s]));
          for (uint32_t d = 0u; d < D; ++d) {
            res[(b * HC + s) * D + d] = std::fma(y[b * D + d], sc, res[(b * HC + s) * D + d]);
          }
        }
      }
    };
    auto rms_norm_ref = [&](const std::vector<float>& res) {
      std::vector<float> xn(B * HC * D);
      for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t s = 0u; s < HC; ++s) {
          float sq = 0.0f;
          for (uint32_t d = 0u; d < D; ++d) {
            const float v = res[(b * HC + s) * D + d];
            sq = std::fma(v, v, sq);
          }
          const float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(D) + eps);
          for (uint32_t d = 0u; d < D; ++d) {
            xn[(b * HC + s) * D + d] = res[(b * HC + s) * D + d] * (inv_rms * w_norm_next[s * D + d]);
          }
        }
      }
      return xn;
    };

    // Monolithic single-pass combine + RMSNorm:
    std::vector<float> y_mono_tot(B * D);
    for (uint32_t i = 0u; i < B * D; ++i) y_mono_tot[i] = y_mono_routed[i] + y_shared[i];
    hc_combine_ref(res_mono, y_mono_tot);
    const std::vector<float> xn_mono = rms_norm_ref(res_mono);

    // Folded two-step combine (`post_moe_cl[l]` combines GPU routed + shared; start of
    // `pre_moe_cl[l+1]` / `head_cl` fuses CPU routed combine + next RMSNorm!):
    std::vector<float> y_gpu_tot(B * D);
    for (uint32_t i = 0u; i < B * D; ++i) y_gpu_tot[i] = y_gpu_routed[i] + y_shared[i];
    hc_combine_ref(res_folded, y_gpu_tot);      // end of post_moe_cl[l]
    hc_combine_ref(res_folded, cpu_out_f32);    // start of pre_moe_cl[l+1] / head_cl
    const std::vector<float> xn_folded = rms_norm_ref(res_folded);

    float max_res_rel = 0.0f, max_xn_rel = 0.0f;
    for (size_t i = 0u; i < res_mono.size(); ++i) {
      ASSERT_TRUE(std::isfinite(res_folded[i]));
      ASSERT_TRUE(std::isfinite(xn_folded[i]));
      const float r_err = std::fabs(res_mono[i] - res_folded[i]);
      const float x_err = std::fabs(xn_mono[i] - xn_folded[i]);
      max_res_rel = std::max(max_res_rel, r_err / std::max(1.0f, std::fabs(res_mono[i])));
      max_xn_rel = std::max(max_xn_rel, x_err / std::max(1.0f, std::fabs(xn_mono[i])));
    }
    ASSERT_TRUE(max_res_rel < 5e-5f);
    ASSERT_TRUE(max_xn_rel < 1e-5f);
  }
}

ARCJET_TEST(v18_tree_spec_opt_ingest_prompt_seeds_ngram_and_slot_isolation) {
  // 1. `Qwen4MtpRunner::ingest_prompt` MUST seed `ngram_cascade_` directly (zero-copy cold start
  //    for Stage 0 copy blocks on code refactor prompts!).
  Qwen4MtpRunner runner;
  MtpConfig cfg{};
  cfg.prompt_lookup = true;
  runner.set_config(cfg);

  std::vector<uint32_t> code_prompt;
  code_prompt.reserve(256u);
  for (uint32_t i = 0u; i < 60u; ++i) code_prompt.push_back(100u + i);
  for (uint32_t t = 500u; t < 510u; ++t) code_prompt.push_back(t);  // 10-tok anchor
  for (uint32_t t = 600u; t < 614u; ++t) code_prompt.push_back(t);  // 14-tok continuation
  for (uint32_t i = 0u; i < 40u; ++i) code_prompt.push_back(800u + i);
  for (uint32_t t = 500u; t < 510u; ++t) code_prompt.push_back(t);  // matching suffix at tail

  (void)runner.ingest_prompt(code_prompt.data(), code_prompt.size(), /*is_code_or_tool=*/true);
  ASSERT_EQ(runner.ngram_cascade().total_tokens(), code_prompt.size());
  ASSERT_TRUE(runner.last_prompt_is_code_or_tool());
  const NgramProposal p0 = runner.ngram_cascade().propose_stage0(14u);
  ASSERT_EQ(p0.stage, NgramStage::kStage0PreMtp);
  ASSERT_EQ(p0.len, 14u);
  for (uint32_t i = 0u; i < 14u; ++i) ASSERT_EQ(p0.tokens[i], 600u + i);

  // 2. Cold Review minor item (a): `last_prompt_is_code_or_tool_` isolation across parked slots
  //    and reset! Slot A (code=true) vs Slot B (prose=false) MUST NEVER leak across park/unpark.
  MtpParkedState slot_a{};
  runner.park_host_state(&slot_a);
  ASSERT_TRUE(slot_a.last_prompt_is_code_or_tool);

  std::vector<uint32_t> prose_prompt = {10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u};
  (void)runner.ingest_prompt(prose_prompt.data(), prose_prompt.size(), /*is_code_or_tool=*/false);
  ASSERT_TRUE(!runner.last_prompt_is_code_or_tool());
  MtpParkedState slot_b{};
  runner.park_host_state(&slot_b);
  ASSERT_TRUE(!slot_b.last_prompt_is_code_or_tool);

  // Unpark Slot A -> restores code=true! Unpark Slot B -> restores prose=false!
  runner.unpark_host_state(slot_a);
  ASSERT_TRUE(runner.last_prompt_is_code_or_tool());
  runner.unpark_host_state(slot_b);
  ASSERT_TRUE(!runner.last_prompt_is_code_or_tool());

  // `reset()` MUST reset `last_prompt_is_code_or_tool_` back to default `true`.
  runner.reset();
  ASSERT_TRUE(runner.last_prompt_is_code_or_tool());

  // 3. Cold Review minor item (c): `mtp_should_log_tree_cache_stats` triggers when
  //    `hetero_cache_hits + hetero_cache_misses > 0` even when `tree_steps == 0`!
  MtpStats empty_stats{};
  ASSERT_TRUE(!mtp_should_log_tree_cache_stats(empty_stats));
  MtpStats hetero_only{};
  hetero_only.tree_steps = 0u;
  hetero_only.hetero_cache_hits = 42u;
  ASSERT_TRUE(mtp_should_log_tree_cache_stats(hetero_only));
  MtpStats hetero_miss_only{};
  hetero_miss_only.hetero_cache_misses = 1u;
  ASSERT_TRUE(mtp_should_log_tree_cache_stats(hetero_miss_only));
  MtpStats tree_only{};
  tree_only.tree_steps = 10u;
  ASSERT_TRUE(mtp_should_log_tree_cache_stats(tree_only));
}

ARCJET_TEST(v18_tree_spec_opt_linear_chain_fast_path_and_two_level_m16_parity) {
  // 1. Env parsers (`ARCJET_TREE_LINEAR_FAST` default ON, `ARCJET_MTP_PROFILE` default OFF).
  ASSERT_TRUE(parse_tree_linear_fast_env(nullptr, true));
  ASSERT_TRUE(parse_tree_linear_fast_env("1", false));
  ASSERT_TRUE(!parse_tree_linear_fast_env("0", true));
  ASSERT_TRUE(!parse_tree_linear_fast_env("off", true));
  ASSERT_TRUE(!parse_mtp_profile_env(nullptr, false));
  ASSERT_TRUE(parse_mtp_profile_env("1", false));
  ASSERT_TRUE(parse_mtp_profile_env("on", false));
  ASSERT_TRUE(!parse_mtp_profile_env("0", true));

  // 2. Linear chain detection & fast-path gate across B=2..16 and branching trees.
  for (uint32_t b = 2u; b <= 16u; ++b) {
    DraftTreeProposal prop{};
    prop.reset_with_root(100u);
    for (uint32_t i = 1u; i < b; ++i) {
      ASSERT_TRUE(prop.add_node(i - 1u, 100u + i, 0.9f, 0.9f, DraftNodeSource::kNgramGraft, true) >=
                  0);
    }
    prop.finalize_topology();
    const HybridCandidateTree h = draft_tree_proposal_to_hybrid(prop, 16u);
    ASSERT_TRUE(tree_is_linear_chain(h));
    ASSERT_TRUE(v18_cascade_should_use_linear_verify(h, /*eagle3_active=*/false, /*sampled=*/false,
                                                     /*verify_rows_cap=*/16u,
                                                     /*verify_topk_cap=*/16u, true));
    ASSERT_TRUE(v18_cascade_should_use_linear_verify(h, /*eagle3_active=*/false, /*sampled=*/true,
                                                     /*verify_rows_cap=*/16u,
                                                     /*verify_topk_cap=*/16u, true));
    // Must bypass when EAGLE-3 is active or env kill-switch is OFF!
    ASSERT_TRUE(!v18_cascade_should_use_linear_verify(h, /*eagle3_active=*/true, false, 16u, 16u,
                                                      true));
    ASSERT_TRUE(!v18_cascade_should_use_linear_verify(h, false, false, 16u, 16u, false));

    // Bit-exact greedy verification parity: `verify_tree_greedy` == `verify_draft_greedy`!
    std::vector<uint32_t> draft_toks(b - 1u);
    for (uint32_t i = 0u; i < b - 1u; ++i) draft_toks[i] = h.tokens[i + 1u];
    for (uint32_t acc = 0u; acc < b; ++acc) {
      std::vector<uint32_t> target_argmax(b);
      for (uint32_t i = 0u; i < b; ++i) {
        target_argmax[i] = (i < acc) ? draft_toks[i] : (9000u + i);
      }
      const VerifyDecision lin_dec = verify_draft_greedy(draft_toks, target_argmax);
      const TreeVerifyDecision tree_dec = verify_tree_greedy(h, target_argmax.data());
      ASSERT_EQ(tree_dec.accepted_count, lin_dec.accepted_count);
      ASSERT_EQ(tree_dec.commit_n, lin_dec.accepted_count + 1u);
      ASSERT_TRUE(tree_dec.emitted_tokens == lin_dec.emitted_tokens);
    }

    // Sampled B=16 full-accept regression: verify bonus token at leaf depth 15 is emitted!
    if (b == 16u) {
      std::array<xe::gemv::TokenSelectTopKOutput, kMaxTreeNodes> tgt_rows{};
      std::array<xe::gemv::TokenSelectTopKOutput, kMaxTreeNodes> draft_probs{};
      std::array<bool, kMaxTreeNodes> has_neural{};
      for (uint32_t i = 0u; i < b; ++i) {
        tgt_rows[i].header.count = 1u;
        tgt_rows[i].candidates[0].id = (i + 1u < b) ? h.tokens[i + 1u] : 9999u;
        tgt_rows[i].candidates[0].logit = 20.0f;
      }
      const TreeVerifyDecision sdec = verify_tree_stochastic_multicandidate(
          h, draft_probs.data(), has_neural.data(), tgt_rows.data(), 0.7f, 0.95f, 64u, 42ULL, 100u);
      ASSERT_EQ(sdec.accepted_count, 15u);
      ASSERT_EQ(sdec.commit_n, 16u);
      ASSERT_EQ(sdec.emitted_tokens.size(), 16u);
      ASSERT_EQ(sdec.emitted_tokens[15], 9999u);
    }
  }

  // Branching tree MUST NOT use linear fast path!
  {
    DraftTreeProposal bp{};
    bp.reset_with_root(10u);
    ASSERT_TRUE(bp.add_node(0u, 11u, 0.6f, 0.6f, DraftNodeSource::kEaglePrimary, false) > 0);
    ASSERT_TRUE(bp.add_node(0u, 12u, 0.3f, 0.3f, DraftNodeSource::kEagleSecondary, false) > 0);
    bp.finalize_topology();
    const HybridCandidateTree bh = draft_tree_proposal_to_hybrid(bp, 16u);
    ASSERT_TRUE(!tree_is_linear_chain(bh));
    ASSERT_TRUE(!v18_cascade_should_use_linear_verify(bh, false, false, 16u, 16u, true));
  }

  // 3. `verify_two_level_head_eligible` supports ALL M = 1..16 (greedy + sparse top_k <= 128).
  ASSERT_TRUE(verify_two_level_head_eligible(16u, VerifyReadoutMode::kGreedyArgmax, 0u, 0.0f, false));
  ASSERT_TRUE(verify_two_level_head_eligible(15u, VerifyReadoutMode::kSparseTopK, 64u, 0.0f, true));
  ASSERT_TRUE(verify_two_level_head_eligible(15u, VerifyReadoutMode::kSparseTopK, 128u, 0.0f, true));
  ASSERT_TRUE(!verify_two_level_head_eligible(17u, VerifyReadoutMode::kGreedyArgmax, 0u, 0.0f, true));
  ASSERT_TRUE(!verify_two_level_head_eligible(8u, VerifyReadoutMode::kSparseTopK, 200u, 0.0f, true));
  ASSERT_TRUE(!verify_two_level_head_eligible(8u, VerifyReadoutMode::kSparseTopK, 64u, 0.05f, true));
  ASSERT_TRUE(!verify_two_level_head_eligible(8u, VerifyReadoutMode::kSparseTopK, 64u, 0.0f, false));
  ASSERT_TRUE(!verify_two_level_head_eligible(4u, VerifyReadoutMode::kFullLogits, 0u, 0.0f, true));

  // 4. `TreeVerifyGraphKey` strict cache-key isolation:
  //    (a) `ARCJET_QSA_SKIP=0`: `use_qsa_mask=false` vs `true` MUST NOT alias even when `qsa_skip=false`.
  //    (b) `kSparseTopK`: `screened_head=true` (CpuTmac/GpuXe, min_p=0) vs `false` (min_p>0 full head)
  //        MUST NOT alias on `linear_chain=true`!
  {
    TreeVerifyGraphLruPolicy lru{};
    TreeVerifyGraphKey k_dense{};
    k_dense.valid = true;
    k_dense.B = 8u;
    k_dense.qsa_skip = false;
    k_dense.skip_idx_k = false;
    k_dense.readout_mode = VerifyReadoutMode::kGreedyArgmax;
    k_dense.linear_chain = true;
    k_dense.use_qsa_mask = false;
    k_dense.screened_head = true;

    TreeVerifyGraphKey k_pruned = k_dense;
    k_pruned.use_qsa_mask = true;
    ASSERT_TRUE(!(k_dense == k_pruned));

    const auto r1 = lru.lookup_or_assign(k_dense);
    ASSERT_TRUE(!r1.hit);
    lru.commit_valid(r1.entry_index, k_dense);
    const auto r2 = lru.lookup_or_assign(k_pruned);
    ASSERT_TRUE(!r2.hit);
    ASSERT_TRUE(r2.entry_index != r1.entry_index);
    lru.commit_valid(r2.entry_index, k_pruned);
    ASSERT_TRUE(lru.lookup_or_assign(k_dense).hit);
    ASSERT_EQ(lru.lookup_or_assign(k_dense).entry_index, r1.entry_index);
    ASSERT_TRUE(lru.lookup_or_assign(k_pruned).hit);
    ASSERT_EQ(lru.lookup_or_assign(k_pruned).entry_index, r2.entry_index);

    TreeVerifyGraphKey k_sparse_screened{};
    k_sparse_screened.valid = true;
    k_sparse_screened.B = 4u;
    k_sparse_screened.readout_mode = VerifyReadoutMode::kSparseTopK;
    k_sparse_screened.linear_chain = true;
    k_sparse_screened.use_qsa_mask = false;
    k_sparse_screened.screened_head = true;

    TreeVerifyGraphKey k_sparse_unscreened = k_sparse_screened;
    k_sparse_unscreened.screened_head = false;
    ASSERT_TRUE(!(k_sparse_screened == k_sparse_unscreened));

    const auto s1 = lru.lookup_or_assign(k_sparse_screened);
    ASSERT_TRUE(!s1.hit);
    lru.commit_valid(s1.entry_index, k_sparse_screened);
    const auto s2 = lru.lookup_or_assign(k_sparse_unscreened);
    ASSERT_TRUE(!s2.hit);
    ASSERT_TRUE(s2.entry_index != s1.entry_index);
    lru.commit_valid(s2.entry_index, k_sparse_unscreened);
    ASSERT_TRUE(lru.lookup_or_assign(k_sparse_screened).hit);
    ASSERT_EQ(lru.lookup_or_assign(k_sparse_screened).entry_index, s1.entry_index);
    ASSERT_TRUE(lru.lookup_or_assign(k_sparse_unscreened).hit);
    ASSERT_EQ(lru.lookup_or_assign(k_sparse_unscreened).entry_index, s2.entry_index);
  }

  // 4. `TreeVerifyGraphKey` distinguishes `linear_chain` vs tree graphs and caches with 0 allocs!
  {
    TreeVerifyGraphLruPolicy lru;
    TreeVerifyGraphKey k_tree{};
    k_tree.valid = true;
    k_tree.B = 10u;
    k_tree.linear_chain = false;
    TreeVerifyGraphKey k_lin = k_tree;
    k_lin.linear_chain = true;
    ASSERT_TRUE(!(k_tree == k_lin));
    ScopedV18AllocCounter allocs;
    const auto r1 = lru.lookup_or_assign(k_tree);
    lru.commit_valid(r1.entry_index, k_tree);
    const auto r2 = lru.lookup_or_assign(k_lin);
    ASSERT_TRUE(!r2.hit);
    lru.commit_valid(r2.entry_index, k_lin);
    ASSERT_TRUE(lru.lookup_or_assign(k_tree).hit);
    ASSERT_TRUE(lru.lookup_or_assign(k_lin).hit);
    ASSERT_EQ(allocs.count(), 0ULL);
  }

  // 5. Stage 1.5 fast-accept when `blk40_fallback_fn` already agrees on `fb_toks[0..1]`:
  //    skips redundant ungraphed `blk40_root_fn` call (`blk40_calls == 0`) AND preserves
  //    `mtp_kv_written >= 2` with ZERO heap allocs!
  {
    NgramCascade cascade;
    cascade.set_ema(0.60);  // Stage 0 suppressed, Stage 1.5 open
    std::vector<uint32_t> hist = {21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u, 30u, 31u, 98u,
                                  21u, 22u, 23u, 24u, 25u};
    V18CascadeContext ctx{};
    ctx.cur_token = hist.back();
    ctx.history = hist.data();
    ctx.history_len = hist.size() - 1u;
    ctx.has_tail_token = true;
    ctx.max_rem = 16u;
    ctx.ngram_cascade_enabled = true;

    uint32_t root_calls = 0u;
    V18CascadeCallbacks cbs{};
    cbs.user = &root_calls;
    cbs.blk40_root_fn = [](void* u, MtpRootCandidates& r,
                           xe::gemv::TokenSelectTopKOutput*) -> Result<void> {
      ++(*static_cast<uint32_t*>(u));
      r.valid = true;
      r.count = 1u;
      r.ids[0] = 26u;
      r.probs[0] = 0.80f;
      return Result<void>::Ok();
    };
    cbs.blk40_fallback_fn = [](void*, uint32_t k, uint32_t* toks, uint32_t* n) -> Result<void> {
      const uint32_t arr[3] = {26u, 27u, 28u};  // Matches Stage 1.5 continuation!
      const uint32_t cnt = std::min<uint32_t>(k, 3u);
      for (uint32_t i = 0u; i < cnt; ++i) toks[i] = arr[i];
      *n = cnt;
      return Result<void>::Ok();
    };
    V18CascadeResult out{};
    {
      ScopedV18AllocCounter allocs;
      ASSERT_TRUE(propose_v18_cascade_tree_into(ctx, cascade, nullptr, cbs, out).ok());
      ASSERT_EQ(allocs.count(), 0ULL);
    }
    ASSERT_EQ(static_cast<uint32_t>(out.stage), static_cast<uint32_t>(NgramStage::kStage15PostMtp));
    ASSERT_EQ(root_calls, 0u);
    ASSERT_EQ(out.blk40_calls, 0u);
    ASSERT_EQ(out.mtp_kv_written, 3u);
    ASSERT_TRUE(tree_is_linear_chain(out.tree));
  }
}

ARCJET_TEST(v18_tree_spec_opt_adaptive_k_no_k1_collapse_and_cascade_telemetry) {
  // 1. BUG #2: `v18_spec_cost_model(w8_dense=true, screened=true)` keeps K=3 on real-chat
  //    acceptance (p >= 0.65), avoids M=5 cliff (never K=4), and drops to K=0 on noise (p <= 0.12).
  {
    const auto cm = v18_spec_cost_model(/*w8_dense=*/true, /*screened_lm_head=*/true);
    ASSERT_EQ(v17::choose_draft_depth(cm, nullptr, 0u, 0.70, 4u, 2048.0, 1u, false).k, 3u);
    ASSERT_EQ(v17::choose_draft_depth(cm, nullptr, 0u, 1.00, 4u, 2048.0, 1u, false).k, 3u);
    ASSERT_EQ(v17::choose_draft_depth(cm, nullptr, 0u, 0.55, 4u, 2048.0, 1u, false).k, 2u);
    ASSERT_EQ(v17::choose_draft_depth(cm, nullptr, 0u, 0.10, 4u, 2048.0, 1u, false).k, 0u);
  }

  // 2. BUG #2: Simulate realistic C1b chat where an early miss streak drops K, followed by
  //    healthy ~67% acceptance (pattern: accept 2, accept 3, accept 1, accept 3, accept 2, accept 0...).
  //    Previously `AdaptiveKController` collapsed to K=1 on 87% of steps (trapped by stale
  //    `depth_observed_[2..3]` and `steps_since_up_probe_` resetting on every miss)!
  {
    AdaptiveKController ctrl(3u);
    ctrl.set_v17_spec_policy(true);
    ctrl.set_v17_cost_model(v18_spec_cost_model(/*w8_dense=*/true, /*screened_lm_head=*/true));

    // Initial 3-step bad patch pushes K down.
    for (int i = 0; i < 3; ++i) {
      const uint32_t k = std::max(1u, ctrl.current_k());
      (void)ctrl.observe(k, 0u, 2048u, AdaptiveKStepSource::kNeural);
    }
    // Then 80 steps of healthy real-chat acceptance (~70%: 2 full accepts, 1 partial, repeat).
    uint64_t k_sum = 0ULL;
    uint32_t k1_steps = 0u;
    for (uint32_t step = 0u; step < 80u; ++step) {
      const uint32_t k = std::max(1u, ctrl.current_k());
      k_sum += k;
      if (k == 1u) ++k1_steps;
      const uint32_t acc = ((step % 4u) == 3u) ? (k > 0u ? k - 1u : 0u) : k;
      (void)ctrl.observe(k, acc, 2048u, AdaptiveKStepSource::kNeural);
    }
    const double avg_k = static_cast<double>(k_sum) / 80.0;
    ASSERT_TRUE(avg_k >= 2.2);
    ASSERT_TRUE(k1_steps < 20u);  // Must recover rapidly instead of trapping at K=1!
  }

  // 3. BUG #1 telemetry: `record_v18_cascade_step_stats` populates `lookup_steps`,
  //    `lookup_proposals`, `lookup_accepted`, `tree_suffix_accepts`, `k_histogram`, and `depth`!
  {
    MtpStats st{};
    // Stage 0 step: 14 N-gram drafts, 12 accepted -> 13 emitted
    record_v18_cascade_step_stats(st, /*drafted_nodes=*/14u, /*accepted_tokens=*/12u,
                                  /*emitted_tokens=*/13u, /*ng_drafted=*/14u, /*ng_accepted=*/12u,
                                  /*is_tree=*/false, /*accepted_secondary=*/false,
                                  /*draft_ms=*/0.1, /*verify_ms=*/70.0, /*rollback_ms=*/0.8);
    ASSERT_EQ(st.total_steps, 1ULL);
    ASSERT_EQ(st.lookup_steps, 1ULL);
    ASSERT_EQ(st.lookup_proposals, 14ULL);
    ASSERT_EQ(st.lookup_accepted, 12ULL);
    ASSERT_EQ(st.tree_suffix_accepts, 12ULL);
    ASSERT_NEAR(st.lookup_hit_rate(), 1.0, 1e-9);
    ASSERT_NEAR(st.lookup_accept_rate(), 12.0 / 14.0, 1e-9);

    // Neural-only blk.40 K=3 linear step: 3 drafted, 2 accepted -> updates k_histogram[3] & depth!
    record_v18_cascade_step_stats(st, /*drafted_nodes=*/3u, /*accepted_tokens=*/2u,
                                  /*emitted_tokens=*/3u, /*ng_drafted=*/0u, /*ng_accepted=*/0u,
                                  /*is_tree=*/false, /*accepted_secondary=*/false,
                                  /*draft_ms=*/5.0, /*verify_ms=*/65.0, /*rollback_ms=*/0.8);
    ASSERT_EQ(st.total_steps, 2ULL);
    ASSERT_EQ(st.lookup_steps, 1ULL);
    ASSERT_EQ(st.k_histogram[3], 1ULL);
    ASSERT_EQ(st.depth_drafted[1], 1ULL);
    ASSERT_EQ(st.depth_drafted[3], 1ULL);
    ASSERT_EQ(st.depth_accepted[2], 1ULL);
    ASSERT_EQ(st.depth_accepted[3], 0ULL);
  }
}

ARCJET_TEST(v18_hunt_runner_q6k_and_fp16_draft_head_requant_and_2lvl_default_off) {
  // 1. `ARCJET_MTP_DRAFT_2LVL` defaults OFF (preserves full 41,312-row draft vocab including
  //    <tool_call> 248058 / <think> 248068 / dynamic ring), while respecting explicit opt-in.
  ASSERT_TRUE(!parse_mtp_draft_2lvl_env(nullptr));
  ASSERT_TRUE(!parse_mtp_draft_2lvl_env(""));
  ASSERT_TRUE(!parse_mtp_draft_2lvl_env("0", true));
  ASSERT_TRUE(!parse_mtp_draft_2lvl_env("off", true));
  ASSERT_TRUE(!parse_mtp_draft_2lvl_env("false", true));
  ASSERT_TRUE(parse_mtp_draft_2lvl_env("1", false));
  ASSERT_TRUE(parse_mtp_draft_2lvl_env("on", false));
  ASSERT_TRUE(parse_mtp_draft_2lvl_env("true", false));
  ASSERT_TRUE(!parse_mtp_draft_2lvl_env("garbage", false));

  // 2. `xe_matrix_plane_layout` matches exact *_XE byte formulas across all supported dtypes,
  //    including production Qwen4 Q6_K_XE `lm_head` (248,320 x 2,048 = 417,177,600 B).
  {
    XeMatrixPlaneLayout lay{};
    ASSERT_TRUE(xe_matrix_plane_layout(ArcjetDType::Q6_K_XE, 248320u, 2048u, 0u, false, lay));
    ASSERT_EQ(lay.n_planes, 4u);
    ASSERT_EQ(lay.total_bytes, static_cast<uint64_t>(cpu::q6_k_xe_bytes(248320u, 2048u)));
    ASSERT_EQ(lay.total_bytes, 417177600ULL);

    ASSERT_TRUE(xe_matrix_plane_layout(ArcjetDType::Q5_K_XE, 32u, 256u, 0u, false, lay));
    ASSERT_EQ(lay.total_bytes, static_cast<uint64_t>(cpu::q5_k_xe_bytes(32u, 256u)));
    ASSERT_TRUE(xe_matrix_plane_layout(ArcjetDType::Q4_K_XE, 32u, 256u, 0u, false, lay));
    ASSERT_EQ(lay.total_bytes, static_cast<uint64_t>(cpu::q4_k_xe_bytes(32u, 256u)));
    ASSERT_TRUE(xe_matrix_plane_layout(ArcjetDType::IQ4_XS_XE, 32u, 256u, 0u, false, lay));
    ASSERT_EQ(lay.total_bytes, static_cast<uint64_t>(cpu::iq4_xs_xe_bytes(32u, 256u)));
    ASSERT_TRUE(xe_matrix_plane_layout(ArcjetDType::FP16_XE, 24u, 256u, 0u, false, lay));
    ASSERT_EQ(lay.total_bytes, static_cast<uint64_t>(cpu::fp16_xe_bytes(24u, 256u)));
    ASSERT_TRUE(xe_matrix_plane_layout(ArcjetDType::W8_XE, 24u, 256u, 32u, false, lay));
    ASSERT_EQ(lay.total_bytes, static_cast<uint64_t>(cpu::w8_xe_bytes(24u, 256u, 32u)));
    ASSERT_TRUE(xe_matrix_plane_layout(ArcjetDType::W4_XE, 24u, 256u, 32u, true, lay));
    ASSERT_EQ(lay.n_planes, 3u);
    ASSERT_EQ(lay.total_bytes, static_cast<uint64_t>(cpu::w4_xe_bytes(24u, 256u, 32u, true)));
  }

  // 3. `requant_xe_chunk_rows_to_w4_xe_sym` on a real Q6_K_XE matrix (24 rows x 256 cols):
  //    verify cosine similarity >= 0.99 per selected row, padded tail == 0, and chunked == full!
  {
    constexpr size_t N = 24u;
    constexpr size_t K = 256u;
    constexpr size_t kQ6kBlkBytes = 210u;  // 128 ql + 64 qh + 16 scales + 2 fp16 d
    std::vector<uint8_t> gguf_q6k(N * kQ6kBlkBytes, 0u);
    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() {
      rng ^= rng << 13u;
      rng ^= rng >> 17u;
      rng ^= rng << 5u;
      return rng;
    };
    for (size_t r = 0u; r < N; ++r) {
      uint8_t* blk = gguf_q6k.data() + r * kQ6kBlkBytes;
      for (size_t i = 0u; i < 128u; ++i) blk[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
      for (size_t i = 0u; i < 64u; ++i) blk[128u + i] = static_cast<uint8_t>(next_u32() & 0xFFu);
      for (size_t i = 0u; i < 16u; ++i) {
        const int8_t sc = static_cast<int8_t>((next_u32() % 61u) - 30);
        blk[192u + i] = static_cast<uint8_t>(sc);
      }
      const uint16_t d16 = cpu::fp32_to_fp16(0.01f * static_cast<float>((r % 5u) + 1u));
      blk[208u] = static_cast<uint8_t>(d16 & 0xFFu);
      blk[209u] = static_cast<uint8_t>((d16 >> 8u) & 0xFFu);
    }
    std::vector<uint8_t> q6k_xe(cpu::q6_k_xe_bytes(N, K), 0u);
    cpu::pack_q6_k_xe_from_gguf(gguf_q6k.data(), q6k_xe.data(), N, K);

    std::vector<float> ref_f32(N * K, 0.0f);
    ASSERT_TRUE(cpu::dequant_matrix(ArcjetDType::Q6_K_XE, q6k_xe.data(), ref_f32.data(), N, K));

    XeMatrixPlaneLayout lay{};
    ASSERT_TRUE(xe_matrix_plane_layout(ArcjetDType::Q6_K_XE, N, K, 0u, false, lay));
    const std::array<uint32_t, 13> sel = {0u, 2u, 5u, 7u, 8u, 9u, 11u, 15u, 16u, 17u, 19u, 21u, 23u};
    const cpu::XeRowBlockPlanes d4 = cpu::w4_xe_row_block_planes(sel.size(), K, 32u, false);
    std::vector<uint8_t> w4_full(cpu::w4_xe_bytes(sel.size(), K, 32u, false), 0u);
    const uint8_t* full_planes[4] = {
        q6k_xe.data() + lay.plane_offset[0], q6k_xe.data() + lay.plane_offset[1],
        q6k_xe.data() + lay.plane_offset[2], q6k_xe.data() + lay.plane_offset[3]};
    ASSERT_TRUE(requant_xe_chunk_rows_to_w4_xe_sym(
        ArcjetDType::Q6_K_XE, full_planes, lay.n_planes, lay.plane_per_nb.data(),
        /*src_nb0=*/0u, /*src_nb_count=*/N / 8u, sel.data(), sel.size(), /*dst_row0=*/0u,
        w4_full.data(), w4_full.data() + d4.p2_offset, K));

    // Chunked streaming (1 row-block per chunk) MUST be bit-identical to single-chunk!
    std::vector<uint8_t> w4_chunked(w4_full.size(), 0u);
    size_t i0 = 0u;
    for (size_t nb = 0u; nb < N / 8u; ++nb) {
      size_t i1 = i0;
      while (i1 < sel.size() && sel[i1] < (nb + 1u) * 8u) ++i1;
      const uint8_t* cplanes[4] = {
          q6k_xe.data() + lay.plane_offset[0] + nb * lay.plane_per_nb[0],
          q6k_xe.data() + lay.plane_offset[1] + nb * lay.plane_per_nb[1],
          q6k_xe.data() + lay.plane_offset[2] + nb * lay.plane_per_nb[2],
          q6k_xe.data() + lay.plane_offset[3] + nb * lay.plane_per_nb[3]};
      ASSERT_TRUE(requant_xe_chunk_rows_to_w4_xe_sym(
          ArcjetDType::Q6_K_XE, cplanes, lay.n_planes, lay.plane_per_nb.data(), nb, 1u,
          sel.data() + i0, i1 - i0, i0, w4_chunked.data(), w4_chunked.data() + d4.p2_offset, K));
      i0 = i1;
    }
    ASSERT_TRUE(w4_chunked == w4_full);

    // Numerical fidelity check: dequantized W4_XE(g32) matches Q6_K_XE rows with cos >= 0.99.
    std::vector<float> got_f32(16u * K, 0.0f);
    cpu::dequant_w4_xe(w4_full.data(), got_f32.data(), 16u, K, 32u, false);
    for (size_t i = 0u; i < sel.size(); ++i) {
      const float* a = ref_f32.data() + sel[i] * K;
      const float* b = got_f32.data() + i * K;
      double dot = 0.0, na = 0.0, nb_norm = 0.0;
      for (size_t c = 0u; c < K; ++c) {
        dot += static_cast<double>(a[c]) * static_cast<double>(b[c]);
        na += static_cast<double>(a[c]) * static_cast<double>(a[c]);
        nb_norm += static_cast<double>(b[c]) * static_cast<double>(b[c]);
      }
      const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb_norm) + 1e-12);
      ASSERT_TRUE(cos_sim >= 0.99);
    }
    // Padded tail rows [13..15] MUST dequantize to exact 0.0f!
    for (size_t i = sel.size(); i < 16u; ++i) {
      for (size_t c = 0u; c < K; ++c) {
        ASSERT_EQ(got_f32[i * K + c], 0.0f);
      }
    }
  }

  // 4. Also verify FP16_XE source matrix requantization.
  {
    constexpr size_t N = 16u, K = 256u;
    std::vector<float> src_f32(N * K, 0.0f);
    for (size_t r = 0u; r < N; ++r) {
      for (size_t c = 0u; c < K; ++c) {
        src_f32[r * K + c] = std::sin(static_cast<float>(r * 13u + c) * 0.17f);
      }
    }
    std::vector<uint8_t> fp16_xe(cpu::fp16_xe_bytes(N, K), 0u);
    cpu::pack_fp16_xe(src_f32.data(), fp16_xe.data(), N, K);
    XeMatrixPlaneLayout lay{};
    ASSERT_TRUE(xe_matrix_plane_layout(ArcjetDType::FP16_XE, N, K, 0u, false, lay));
    const std::array<uint32_t, 5> sel = {1u, 3u, 8u, 12u, 15u};
    const cpu::XeRowBlockPlanes d4 = cpu::w4_xe_row_block_planes(sel.size(), K, 32u, false);
    std::vector<uint8_t> w4_out(cpu::w4_xe_bytes(sel.size(), K, 32u, false), 0u);
    const uint8_t* p0[1] = {fp16_xe.data()};
    ASSERT_TRUE(requant_xe_chunk_rows_to_w4_xe_sym(
        ArcjetDType::FP16_XE, p0, 1u, lay.plane_per_nb.data(), 0u, N / 8u, sel.data(), sel.size(),
        0u, w4_out.data(), w4_out.data() + d4.p2_offset, K));
    std::vector<float> got_f32(sel.size() * K, 0.0f);
    cpu::dequant_w4_xe(w4_out.data(), got_f32.data(), sel.size(), K, 32u, false);
    for (size_t i = 0u; i < sel.size(); ++i) {
      const float* a = src_f32.data() + sel[i] * K;
      const float* b = got_f32.data() + i * K;
      double dot = 0.0, na = 0.0, nb_norm = 0.0;
      for (size_t c = 0u; c < K; ++c) {
        dot += static_cast<double>(a[c]) * static_cast<double>(b[c]);
        na += static_cast<double>(a[c]) * static_cast<double>(a[c]);
        nb_norm += static_cast<double>(b[c]) * static_cast<double>(b[c]);
      }
      ASSERT_TRUE(dot / (std::sqrt(na) * std::sqrt(nb_norm) + 1e-12) >= 0.99);
    }
  }
}

ARCJET_TEST(v18_hunt_runner_decoupled_hc_fused_modes_m1_to_m16) {
  int dummy_buf = 0;
  // 1. UD-IQ4_XS mixed-dtype HC: Q8_0_XE fused w_down_inject + Q6_K_XE w_up -> BOTH fused M=1..16!
  HcLayerWeights hc_ud{};
  hc_ud.fused_down_inject = true;
  hc_ud.w_down_inject.data = &dummy_buf;
  hc_ud.w_down_inject.dtype = ArcjetDType::Q8_0_XE;
  hc_ud.w_down_inject.group_size = 32u;
  hc_ud.w_down_inject.rows = 260u;
  hc_ud.w_down_inject.cols = 8192u;
  hc_ud.w_up.data = &dummy_buf;
  hc_ud.w_up.dtype = ArcjetDType::Q6_K_XE;
  hc_ud.w_up.rows = 8192u;
  hc_ud.w_up.cols = 256u;
  for (uint32_t m = 1u; m <= 16u; ++m) {
    ASSERT_TRUE(hc_fused_down_mode(hc_ud, m, true, 256u, 4u) == HcFusedDownMode::kW8G32Fp16Inj);
    ASSERT_TRUE(hc_fused_up_mode(hc_ud, m, 2048u, 4u) == HcFusedUpMode::kQ6KXe);
  }
  ASSERT_TRUE(hc_fused_down_mode(hc_ud, 17u, true, 256u, 4u) == HcFusedDownMode::kUnfused);
  ASSERT_TRUE(hc_fused_up_mode(hc_ud, 17u, 2048u, 4u) == HcFusedUpMode::kUnfused);

  // 2. UD-IQ4_XS blk.40 HC: Q5_K_XE + Q5_K_XE -> BOTH fused across M = 1..16!
  HcLayerWeights hc_q5{};
  hc_q5.fused_down_inject = true;
  hc_q5.w_down_inject.data = &dummy_buf;
  hc_q5.w_down_inject.dtype = ArcjetDType::Q5_K_XE;
  hc_q5.w_down_inject.rows = 260u;
  hc_q5.w_down_inject.cols = 8192u;
  hc_q5.w_up.data = &dummy_buf;
  hc_q5.w_up.dtype = ArcjetDType::Q5_K_XE;
  hc_q5.w_up.rows = 8192u;
  hc_q5.w_up.cols = 256u;
  for (uint32_t m = 1u; m <= 16u; ++m) {
    ASSERT_TRUE(hc_fused_down_mode(hc_q5, m, true, 256u, 4u) == HcFusedDownMode::kQ5KXe);
    ASSERT_TRUE(hc_fused_up_mode(hc_q5, m, 2048u, 4u) == HcFusedUpMode::kQ5KXe);
  }

  // 3. Split W4_XE(g32) down + FP16_XE inject + W8_XE(g32) up -> BOTH fused M = 1..16!
  HcLayerWeights hc_split{};
  hc_split.fused_down_inject = false;
  hc_split.w_down.data = &dummy_buf;
  hc_split.w_down.dtype = ArcjetDType::W4_XE;
  hc_split.w_down.group_size = 32u;
  hc_split.w_down.rows = 256u;
  hc_split.w_down.cols = 8192u;
  hc_split.w_inject.data = &dummy_buf;
  hc_split.w_inject.dtype = ArcjetDType::FP16_XE;
  hc_split.w_inject.rows = 4u;
  hc_split.w_inject.cols = 8192u;
  hc_split.w_up.data = &dummy_buf;
  hc_split.w_up.dtype = ArcjetDType::W8_XE;
  hc_split.w_up.group_size = 32u;
  hc_split.w_up.rows = 8192u;
  hc_split.w_up.cols = 256u;
  for (uint32_t m = 1u; m <= 16u; ++m) {
    ASSERT_TRUE(hc_fused_down_mode(hc_split, m, true, 256u, 4u) == HcFusedDownMode::kW4G32Fp16Inj);
    ASSERT_TRUE(hc_fused_up_mode(hc_split, m, 2048u, 4u) == HcFusedUpMode::kW8G32);
  }

  // 4. Negative precondition guards matching GPU dispatcher checks (clean kUnfused fallback):
  //    - non-8-aligned hc_lowrank with split FP16_XE inject -> kUnfused!
  ASSERT_TRUE(hc_fused_down_mode(hc_split, 4u, true, 252u, 4u) == HcFusedDownMode::kUnfused);
  //    - mismatched w_inject.rows != hc_count -> kUnfused!
  ASSERT_TRUE(hc_fused_down_mode(hc_split, 4u, true, 256u, 8u) == HcFusedDownMode::kUnfused);
  //    - fused w_down_inject.rows < hc_lowrank + hc_count -> kUnfused!
  ASSERT_TRUE(hc_fused_down_mode(hc_ud, 4u, true, 256u, 8u) == HcFusedDownMode::kUnfused);
  //    - split w_down.rows < hc_lowrank -> kUnfused!
  ASSERT_TRUE(hc_fused_down_mode(hc_split, 4u, true, 264u, 4u) == HcFusedDownMode::kUnfused);
}

ARCJET_TEST(v18_hunt_runner_two_level_position_sampled_and_philox_parity) {
  // 1. `verify_two_level_head_eligible` supports `kPositionSampled` for M=1..16, top_k=1..128, min_p=0!
  ASSERT_TRUE(verify_two_level_head_eligible(1u, VerifyReadoutMode::kPositionSampled, 1u, 0.0f, false));
  ASSERT_TRUE(verify_two_level_head_eligible(4u, VerifyReadoutMode::kPositionSampled, 64u, 0.0f, false));
  ASSERT_TRUE(verify_two_level_head_eligible(16u, VerifyReadoutMode::kPositionSampled, 128u, 0.0f, false));
  ASSERT_TRUE(!verify_two_level_head_eligible(4u, VerifyReadoutMode::kPositionSampled, 0u, 0.0f, true));
  ASSERT_TRUE(!verify_two_level_head_eligible(4u, VerifyReadoutMode::kPositionSampled, 129u, 0.0f, true));
  ASSERT_TRUE(!verify_two_level_head_eligible(4u, VerifyReadoutMode::kPositionSampled, 64u, 0.05f, true));
  ASSERT_TRUE(!verify_two_level_head_eligible(17u, VerifyReadoutMode::kPositionSampled, 64u, 0.0f, true));

  // 2. `sample_sparse_topk_philox`: zero heap allocs & bit-exact Philox reference parity!
  xe::gemv::TokenSelectTopKOutput tk{};
  tk.header.count = 5u;
  auto set_cand = [](xe::gemv::TokenSelectCandidate& c, uint32_t id, float logit) noexcept {
    c.id = id;
    c.logit = logit;
  };
  set_cand(tk.candidates[0], 101u, 3.2f);
  set_cand(tk.candidates[1], 202u, 2.7f);
  set_cand(tk.candidates[2], 303u, 2.1f);
  set_cand(tk.candidates[3], 404u, 1.4f);
  set_cand(tk.candidates[4], 505u, 0.5f);

  for (uint32_t pos = 0u; pos < 16u; ++pos) {
    uint32_t got = 0u;
    {
      ScopedV18AllocCounter allocs;
      got = sample_sparse_topk_philox(tk, 0.7f, 0.90f, 4u, 0xCAFEBABE12345678ULL, pos, 0u);
      ASSERT_EQ(allocs.count(), 0ULL);
    }
    // Reference computation matching `DecodeGraph::execute_step_sample`:
    double probs[4]{};
    double z = 0.0;
    for (uint32_t i = 0u; i < 4u; ++i) {
      probs[i] = std::exp(static_cast<double>(tk.candidates[i].logit - tk.candidates[0].logit) / 0.7);
      z += probs[i];
    }
    double cum = 0.0;
    uint32_t kept = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
      cum += probs[i] / z;
      ++kept;
      if (cum >= 0.90) break;
    }
    double kz = 0.0;
    for (uint32_t i = 0u; i < kept; ++i) kz += probs[i];
    const auto ph = xe::gemv::philox4x32_10(0x12345678u, 0xCAFEBABEu, pos, 0u, 0u, 0u);
    const double u = static_cast<double>(xe::gemv::philox_uniform_01(ph.v[0])) * kz;
    double acc = 0.0;
    uint32_t exp_id = tk.candidates[kept - 1u].id;
    for (uint32_t i = 0u; i < kept; ++i) {
      acc += probs[i];
      if (u <= acc) {
        exp_id = tk.candidates[i].id;
        break;
      }
    }
    ASSERT_EQ(got, exp_id);
  }

  // 3. `TreeVerifyGraphKey` caches M=1 sampled graphs and isolates `min_p_active`, AND
  //    `resolve_verify_screen_plan` + `HeteroLegacyGraphKey` prevent `kSparseTopK` `top_k > 128`
  //    silent screened/unscreened mismatch between `run_verify_batch` and `record_verify_graph`!
  TreeVerifyGraphKey k1{};
  k1.valid = true;
  k1.B = 1u;
  k1.linear_chain = true;
  k1.readout_mode = VerifyReadoutMode::kPositionSampled;
  k1.min_p_active = false;
  TreeVerifyGraphKey k2 = k1;
  k2.min_p_active = true;
  ASSERT_TRUE(!(k1 == k2));

  ASSERT_TRUE(!verify_two_level_head_eligible(4u, VerifyReadoutMode::kSparseTopK, 150u, 0.0f, true));
  const auto sp_150 = resolve_verify_screen_plan(4u, VerifyReadoutMode::kSparseTopK, 150u, 0.0f,
                                                 /*tl_active=*/true, /*has_legacy=*/true, true);
  ASSERT_TRUE(!sp_150.two_level_ok);
  ASSERT_EQ(sp_150.legacy_screen_top_k, 0u);
  ASSERT_TRUE(!sp_150.any_screened());

  const auto sp_128 = resolve_verify_screen_plan(4u, VerifyReadoutMode::kSparseTopK, 128u, 0.0f,
                                                 /*tl_active=*/true, /*has_legacy=*/false, true);
  ASSERT_TRUE(sp_128.two_level_ok);
  ASSERT_TRUE(sp_128.any_screened());

  const auto sp_leg64 = resolve_verify_screen_plan(4u, VerifyReadoutMode::kSparseTopK, 64u, 0.0f,
                                                   /*tl_active=*/false, /*has_legacy=*/true, true);
  ASSERT_TRUE(!sp_leg64.two_level_ok);
  ASSERT_EQ(sp_leg64.legacy_screen_top_k, 0u);

  const auto sp_leg40 = resolve_verify_screen_plan(4u, VerifyReadoutMode::kSparseTopK, 40u, 0.0f,
                                                   /*tl_active=*/false, /*has_legacy=*/true, true);
  ASSERT_TRUE(!sp_leg40.two_level_ok);
  ASSERT_EQ(sp_leg40.legacy_screen_top_k, xe::gemv::kScreenedMaxTopK);

  HeteroLegacyGraphKey hk1{};
  hk1.valid = true;
  hk1.M = 4u;
  hk1.readout_mode = VerifyReadoutMode::kSparseTopK;
  hk1.screened_head = true;
  HeteroLegacyGraphKey hk2 = hk1;
  hk2.screened_head = false;
  ASSERT_TRUE(!(hk1 == hk2));
}

ARCJET_TEST(v18_hunt_runner_copy_block_priority_neural_k_and_sampled_leviathan_chen) {
  // 1. Wide copy-block priority before v1.8 cascade.
  ASSERT_TRUE(v18_prefer_wide_copy_block_before_cascade(true, true, false, false));
  ASSERT_TRUE(!v18_prefer_wide_copy_block_before_cascade(false, true, false, true));
  ASSERT_TRUE(!v18_prefer_wide_copy_block_before_cascade(true, false, false, true));
  ASSERT_TRUE(v18_prefer_wide_copy_block_before_cascade(true, true, true, true));
  ASSERT_TRUE(!v18_prefer_wide_copy_block_before_cascade(true, true, true, false));

  // 2. `V18CascadeContext::neural_k` honors K = 1, 2, 3, 4 cleanly!
  for (uint32_t nk = 1u; nk <= 4u; ++nk) {
    NgramCascade cascade;
    std::vector<uint32_t> hist = {1u, 2u, 3u, 4u};
    V18CascadeContext ctx{};
    ctx.cur_token = 5u;
    ctx.history = hist.data();
    ctx.history_len = hist.size();
    ctx.has_tail_token = true;
    ctx.max_rem = 16u;
    ctx.ngram_cascade_enabled = false;
    ctx.neural_k = nk;

    uint32_t seen_k = 0u;
    V18CascadeCallbacks cbs{};
    cbs.user = &seen_k;
    cbs.blk40_fallback_fn = [](void* u, uint32_t k, uint32_t* toks, uint32_t* n) -> Result<void> {
      *static_cast<uint32_t*>(u) = k;
      for (uint32_t i = 0u; i < k; ++i) toks[i] = 100u + i;
      *n = k;
      return Result<void>::Ok();
    };
    V18CascadeResult out{};
    ASSERT_TRUE(propose_v18_cascade_tree_into(ctx, cascade, nullptr, cbs, out).ok());
    ASSERT_EQ(seen_k, nk);
    ASSERT_EQ(out.tree.active_b, nk + 1u);
    ASSERT_EQ(out.mtp_kv_written, nk);
  }

  // 3. Sampled `blk40_fallback_sample_fn` populates `node_draft_probs[parent]` +
  //    `node_has_neural_draft[parent] = true` with ZERO allocs -> exact Leviathan-Chen (100% accept
  //    when q_d == p_t vs point-mass rejection)!
  {
    NgramCascade cascade;
    std::vector<uint32_t> hist = {10u, 11u, 12u};
    V18CascadeContext ctx{};
    ctx.cur_token = 13u;
    ctx.history = hist.data();
    ctx.history_len = hist.size();
    ctx.has_tail_token = true;
    ctx.max_rem = 16u;
    ctx.ngram_cascade_enabled = false;
    ctx.sampled_mode = true;
    ctx.neural_k = 3u;

    struct SampleCbState {
      uint32_t greedy_calls = 0u;
      uint32_t sample_calls = 0u;
    } st{};
    V18CascadeCallbacks cbs{};
    cbs.user = &st;
    cbs.blk40_fallback_fn = [](void* u, uint32_t, uint32_t*, uint32_t*) -> Result<void> {
      ++static_cast<SampleCbState*>(u)->greedy_calls;
      return Result<void>::Ok();
    };
    cbs.blk40_fallback_sample_fn = [](void* u, uint32_t k, uint32_t* toks,
                                      xe::gemv::TokenSelectTopKOutput* probs,
                                      uint32_t* n) -> Result<void> {
      ++static_cast<SampleCbState*>(u)->sample_calls;
      for (uint32_t i = 0u; i < k; ++i) {
        toks[i] = 500u + i * 10u + 1u;  // 2nd candidate (prob 0.30) — point-mass would reject 70%!
        probs[i] = xe::gemv::TokenSelectTopKOutput{};
        probs[i].header.count = 4u;
        probs[i].candidates[0].id = 500u + i * 10u + 0u;
        probs[i].candidates[0].logit = 0.40f;
        probs[i].candidates[1].id = 500u + i * 10u + 1u;
        probs[i].candidates[1].logit = 0.30f;
        probs[i].candidates[2].id = 500u + i * 10u + 2u;
        probs[i].candidates[2].logit = 0.20f;
        probs[i].candidates[3].id = 500u + i * 10u + 3u;
        probs[i].candidates[3].logit = 0.10f;
      }
      *n = k;
      return Result<void>::Ok();
    };

    V18CascadeResult out{};
    {
      ScopedV18AllocCounter allocs;
      ASSERT_TRUE(propose_v18_cascade_tree_into(ctx, cascade, nullptr, cbs, out).ok());
      ASSERT_EQ(allocs.count(), 0ULL);
    }
    ASSERT_EQ(st.greedy_calls, 0u);
    ASSERT_EQ(st.sample_calls, 1u);
    ASSERT_EQ(out.tree.active_b, 4u);
    for (uint32_t i = 0u; i < 3u; ++i) {
      ASSERT_TRUE(out.proposal.node_has_neural_draft[i]);
      ASSERT_EQ(out.proposal.node_draft_probs[i].header.count, 4u);
    }
    ASSERT_TRUE(!out.proposal.node_has_neural_draft[3]);

    // Build exact matching target logits (exp(l) proportional to {0.40, 0.30, 0.20, 0.10} at T=1.0).
    std::array<xe::gemv::TokenSelectTopKOutput, kMaxTreeNodes> tgt{};
    for (uint32_t i = 0u; i < 3u; ++i) {
      tgt[i].header.count = 4u;
      tgt[i].candidates[0].id = 500u + i * 10u + 0u;
      tgt[i].candidates[0].logit = std::log(0.40f);
      tgt[i].candidates[1].id = 500u + i * 10u + 1u;
      tgt[i].candidates[1].logit = std::log(0.30f);
      tgt[i].candidates[2].id = 500u + i * 10u + 2u;
      tgt[i].candidates[2].logit = std::log(0.20f);
      tgt[i].candidates[3].id = 500u + i * 10u + 3u;
      tgt[i].candidates[3].logit = std::log(0.10f);
    }
    tgt[3].header.count = 1u;
    tgt[3].candidates[0].id = 777u;
    tgt[3].candidates[0].logit = 10.0f;

    // Because q_d == p_t identically, Leviathan-Chen alpha = min(1, p_t/q_d) == 1.0 -> 3/3 accepted
    // on EVERY seed!
    for (uint64_t seed = 1ULL; seed <= 32ULL; ++seed) {
      const TreeVerifyDecision dec = verify_tree_stochastic_multicandidate(
          out.tree, out.proposal.node_draft_probs.data(),
          out.proposal.node_has_neural_draft.data(), tgt.data(), 1.0f, 1.0f, 64u, seed, 100u);
      ASSERT_EQ(dec.accepted_count, 3u);
      ASSERT_EQ(dec.commit_n, 4u);
      ASSERT_EQ(dec.emitted_tokens[3], 777u);
    }
  }
}

ARCJET_TEST(v18_hunt_runner_recalibrate_outliers_idempotent_noop) {
  ScopedEnv env_hetero("ARCJET_HETERO_MOE", "0");
  ScopedEnv env_2lvl("ARCJET_LM_HEAD_2LVL", "cpu");
  SyntheticV18Spec spec{};
  spec.cfg = make_v18_mini_cfg(/*num_layers=*/2u, /*moe_inter=*/64u, /*num_experts=*/8u,
                               /*vocab_size=*/128u);
  const fs::path path = build_synthetic_v18_arcjet("recalib_idempotent", spec);
  HostMemoryWeightBackend backend;
  Qwen4Weights weights;
  ASSERT_TRUE(weights.load(path.string(), &backend, /*load_mtp=*/false).ok());
  ASSERT_TRUE(weights.has_two_level_lm_head_cpu());

  std::vector<float> calib(4u * 256u, 0.01f);
  for (uint32_t s = 0u; s < 4u; ++s) {
    for (uint32_t j = 0u; j < 32u; ++j) calib[s * 256u + (j * 5u + 1u)] = 40.0f;
  }
  ASSERT_TRUE(weights.recalibrate_two_level_lm_head_outliers(calib.data(), 4u).ok());
  const auto cols_first = weights.two_level_lm_head()->packed_host().outlier_cols;
  ASSERT_EQ(cols_first.size(), 32u);
  // Second call with identical top-32 channels hits exact idempotent fast no-op!
  ASSERT_TRUE(weights.recalibrate_two_level_lm_head_outliers(calib.data(), 4u).ok());
  ASSERT_TRUE(weights.two_level_lm_head()->packed_host().outlier_cols == cols_first);
}

ARCJET_TEST(v18_wave4_dflash2_load_options_and_telemetry_defaults) {
  LoadOptions opts{};
  ASSERT_TRUE(opts.draft_provider.empty());
  ASSERT_TRUE(opts.dflash2_weights_path.empty());
  ASSERT_TRUE(opts.dflash2_k.empty());

  EngineStats es{};
  ASSERT_EQ(es.draft_provider.configured, std::string("mtp"));
  ASSERT_EQ(es.draft_provider.active_regime, std::string("mtp"));
  ASSERT_TRUE(!es.draft_provider.dflash2_ready);
  ASSERT_EQ(es.draft_provider.dflash2_steps, 0ULL);

  // Zero steady-state heap allocations on DFlash2 auto regime controller & block-to-probs helper!
  AutoDraftRegimeController ctrl;
  ctrl.reset();
  Dflash2BlockResult blk{};
  blk.count = 7u;
  blk.candidate_count = 4u;
  for (uint32_t j = 0u; j < 7u; ++j) {
    blk.tokens[j] = 10u + j;
    for (uint32_t c = 0u; c < 4u; ++c) {
      blk.candidates[j][c] = 10u + j + c;
      blk.probs[j][c] = 0.25f;
    }
  }
  std::array<xe::gemv::TokenSelectTopKOutput, kDflash2MaxBlockDrafts> probs{};
  {
    ScopedV18AllocCounter allocs;
    for (uint32_t step = 0u; step < 32u; ++step) {
      const bool use_df = ctrl.use_dflash2(true, (step % 2u) == 0u);
      if (use_df) {
        dflash2_block_to_draft_topk_probs(blk, 1000u, probs.data());
        ctrl.observe_dflash2(5u, 80.0, 4u, 7u);
      } else {
        ctrl.observe_mtp(3u, 70.0, 2u, 3u);
      }
    }
    ASSERT_EQ(allocs.count(), 0ULL);
  }
}

}  // namespace

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
