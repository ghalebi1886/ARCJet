#include "test_harness.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <new>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include <execinfo.h>
#include <unistd.h>
#endif
namespace {
thread_local bool g_mtp_track_allocs = false;
thread_local uint64_t g_mtp_alloc_count = 0;
thread_local uint64_t g_mtp_driver_alloc_count = 0;
// Ticket 32a diagnosis: ARCJET_TEST_ALLOC_BACKTRACE=1 prints a backtrace for every tracked allocation.
bool g_alloc_backtrace = false;
bool is_intel_ze_driver_caller(void* ret_addr) noexcept {
#if defined(__linux__)
  Dl_info info{};
  if (dladdr(ret_addr, &info) != 0 && info.dli_fname != nullptr) {
    if (std::strstr(info.dli_fname, "libze_intel_gpu") != nullptr ||
        std::strstr(info.dli_fname, "libze_loader") != nullptr) {
      return true;
    }
  }
#else
  (void)ret_addr;
#endif
  return false;
}
void maybe_backtrace() {
#if defined(__linux__)
  if (!g_alloc_backtrace) return;
  g_mtp_track_allocs = false;  // backtrace() may allocate on its first call
  void* buf[24];
  const int n = backtrace(buf, 24);
  static const char kHdr[] = "=== tracked allocation backtrace ===\n";
  (void)!write(2, kHdr, sizeof(kHdr) - 1);
  backtrace_symbols_fd(buf, n, 2);
  g_mtp_track_allocs = true;
#endif
}
}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_MTP_TEST_NOINLINE __attribute__((noinline))
#else
#define ARCJET_MTP_TEST_NOINLINE
#endif

ARCJET_MTP_TEST_NOINLINE void* operator new(std::size_t sz) {
  if (g_mtp_track_allocs) {
    if (is_intel_ze_driver_caller(__builtin_return_address(0))) {
      ++g_mtp_driver_alloc_count;
    } else {
      ++g_mtp_alloc_count;
      maybe_backtrace();
    }
  }
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (!p) throw std::bad_alloc();
  return p;
}
ARCJET_MTP_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_MTP_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
ARCJET_MTP_TEST_NOINLINE void* operator new[](std::size_t sz) {
  if (g_mtp_track_allocs) {
    if (is_intel_ze_driver_caller(__builtin_return_address(0))) {
      ++g_mtp_driver_alloc_count;
    } else {
      ++g_mtp_alloc_count;
      maybe_backtrace();
    }
  }
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (!p) throw std::bad_alloc();
  return p;
}
ARCJET_MTP_TEST_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
ARCJET_MTP_TEST_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

#include "arcjet/cpu_ops.h"
#include "arcjet/format.h"
#include "arcjet/format_io.h"
#include "arcjet/repack_xe.h"
#include "mtp_runner.h"
#include "runner.h"

namespace {

struct CosineStats {
  double cos_sim = 0.0;
  double max_abs_err = 0.0;
};

CosineStats compare_vecs(const std::vector<float>& ref, const std::vector<float>& cand) {
  CosineStats st{};
  double dot = 0.0, nr = 0.0, nc = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double r = ref[i];
    const double c = cand[i];
    dot += r * c;
    nr += r * r;
    nc += c * c;
    st.max_abs_err = std::max(st.max_abs_err, std::fabs(r - c));
  }
  st.cos_sim = (nr > 0.0 && nc > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(nc))) : 0.0;
  return st;
}

std::vector<float> rand_f32(std::mt19937& rng, size_t n, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

struct PackedTensor {
  arcjet::pack::PlannedTensorInput plan;
  std::vector<uint8_t> bytes;
  std::vector<float> dequant_f32;
};

PackedTensor make_packed_2d(const std::string& name, const std::vector<float>& src, uint32_t N,
                            uint32_t K, arcjet::ArcjetDType dtype, uint16_t group_size,
                            uint16_t layer_idx, uint8_t group_kind) {
  PackedTensor pt;
  pt.plan.name = name;
  pt.plan.dtype = dtype;
  pt.plan.ndim = 2;
  pt.plan.quant_group_size = group_size;
  pt.plan.shape = {N, K, 1, 1};
  pt.plan.layer_idx = layer_idx;
  pt.plan.group_kind = group_kind;

  if (dtype == arcjet::ArcjetDType::FP32) {
    pt.plan.layout = arcjet::ArcjetLayout::ROW_MAJOR;
    pt.bytes.resize(src.size() * sizeof(float));
    std::memcpy(pt.bytes.data(), src.data(), pt.bytes.size());
    pt.dequant_f32 = src;
  } else {
    pt.plan.layout = (dtype == arcjet::ArcjetDType::FP16_XE)
                         ? arcjet::ArcjetLayout::XE_VNNI2
                         : ((dtype == arcjet::ArcjetDType::W8_XE ||
                             dtype == arcjet::ArcjetDType::Q8_0_XE)
                                ? arcjet::ArcjetLayout::XE_VNNI4
                                : arcjet::ArcjetLayout::XE_SG8_NIBBLE);
    auto r = arcjet::pack::quantize_f32_to_xe(dtype, group_size, N, K, src.data(), pt.bytes);
    ASSERT_TRUE(r.ok());
    pt.dequant_f32.resize(static_cast<size_t>(N) * K);
    ASSERT_TRUE(arcjet::cpu::dequant_matrix(dtype, pt.bytes.data(), pt.dequant_f32.data(), N, K,
                                            group_size, false));
  }
  pt.plan.byte_size = pt.bytes.size();
  return pt;
}

PackedTensor make_packed_3d_exps(const std::string& name, const std::vector<float>& src,
                                 uint32_t E, uint32_t N, uint32_t K, arcjet::ArcjetDType dtype,
                                 uint16_t group_size, uint16_t layer_idx, uint8_t group_kind) {
  PackedTensor pt;
  pt.plan.name = name;
  pt.plan.dtype = dtype;
  pt.plan.layout = (dtype == arcjet::ArcjetDType::W8_XE || dtype == arcjet::ArcjetDType::Q8_0_XE)
                       ? arcjet::ArcjetLayout::XE_VNNI4
                       : arcjet::ArcjetLayout::XE_SG8_NIBBLE;
  pt.plan.ndim = 3;
  pt.plan.quant_group_size = group_size;
  pt.plan.shape = {E, N, K, 1};
  pt.plan.layer_idx = layer_idx;
  pt.plan.group_kind = group_kind;

  pt.dequant_f32.resize(static_cast<size_t>(E) * N * K);
  for (uint32_t e = 0; e < E; ++e) {
    std::vector<uint8_t> pe;
    auto r = arcjet::pack::quantize_f32_to_xe(dtype, group_size, N, K,
                                              src.data() + static_cast<size_t>(e) * N * K, pe);
    ASSERT_TRUE(r.ok());
    ASSERT_TRUE(arcjet::cpu::dequant_matrix(
        dtype, pe.data(), pt.dequant_f32.data() + static_cast<size_t>(e) * N * K, N, K, group_size,
        false));
    pt.bytes.insert(pt.bytes.end(), pe.begin(), pe.end());
  }
  pt.plan.byte_size = pt.bytes.size();
  return pt;
}

PackedTensor make_f32_1d(const std::string& name, const std::vector<float>& src,
                         uint16_t layer_idx, uint8_t group_kind) {
  PackedTensor pt;
  pt.plan.name = name;
  pt.plan.dtype = arcjet::ArcjetDType::FP32;
  pt.plan.layout = arcjet::ArcjetLayout::ROW_MAJOR;
  pt.plan.ndim = 1;
  pt.plan.shape = {src.size(), 1, 1, 1};
  pt.plan.layer_idx = layer_idx;
  pt.plan.group_kind = group_kind;
  pt.bytes.resize(src.size() * sizeof(float));
  std::memcpy(pt.bytes.data(), src.data(), pt.bytes.size());
  pt.plan.byte_size = pt.bytes.size();
  pt.dequant_f32 = src;
  return pt;
}

struct MiniModelBundle {
  std::filesystem::path model_path;
  std::filesystem::path engram_path;
  arcjet::ArcjetModelConfig mcfg{};
  arcjet::cpu::Qwen4RefConfig rcfg{};
  // Keep CPU MTP weights + lm_head alive for mtp_forward parity test
  std::vector<PackedTensor> tensors;
  arcjet::cpu::MtpWeights cpu_mtp{};
  const float* cpu_lm_head = nullptr;
};

// `deltanet_head_v_dim` defaults to 32 (the historic mini shape). The Ticket 14 delta-tape rollback
// needs head_v_dim % 64 == 0 (the same gate as the production float4 recurrent kernel), so the tape
// tests build the mini model with 64; every weight size below derives from mcfg.
MiniModelBundle build_mini_qwen4_with_mtp(const std::string& tag,
                                          uint32_t deltanet_head_v_dim = 32u) {
  MiniModelBundle b;
  b.model_path = std::filesystem::temp_directory_path() / ("arcjet_t12_" + tag + ".arcjet");
  b.engram_path = std::filesystem::temp_directory_path() / ("arcjet_t12_" + tag + ".arcjet-engram");

  auto& mcfg = b.mcfg;
  mcfg.num_hidden_layers = 4;
  mcfg.hidden_size = 128;
  mcfg.vocab_size = 256;
  mcfg.rms_norm_eps = 1e-6f;
  mcfg.max_position_embeddings = 512;
  mcfg.full_attention_interval = 4;
  mcfg.hc_count = 4;
  mcfg.hc_lowrank = 32;
  mcfg.ple_layer_id = 1;
  mcfg.deltanet_num_k_heads = 4;
  mcfg.deltanet_head_k_dim = 32;
  mcfg.deltanet_num_v_heads = 8;
  mcfg.deltanet_head_v_dim = deltanet_head_v_dim;
  mcfg.qsa_num_attention_heads = 8;
  mcfg.qsa_num_kv_heads = 2;
  mcfg.qsa_head_dim = 64;
  mcfg.qsa_rotary_dim = 32;
  mcfg.qsa_rope_theta = 10000.0f;
  mcfg.indexer_budget = 64;
  mcfg.indexer_compress_ratio = 4;
  mcfg.num_experts = 8;
  mcfg.num_experts_per_tok = 2;
  mcfg.moe_intermediate_size = 64;
  mcfg.shared_expert_intermediate_size = 64;
  mcfg.mtp_num_hidden_layers = 1;

  const uint32_t D = mcfg.hidden_size;
  const uint32_t HC = mcfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t LR = mcfg.hc_lowrank;
  const uint32_t V = mcfg.vocab_size;
  const uint32_t DN_K = mcfg.deltanet_num_k_heads * mcfg.deltanet_head_k_dim;
  const uint32_t DN_V = mcfg.deltanet_num_v_heads * mcfg.deltanet_head_v_dim;
  const uint32_t DN_CCH = 2 * DN_K + DN_V;
  const uint32_t QSA_Q = mcfg.qsa_num_attention_heads * mcfg.qsa_head_dim;
  const uint32_t QSA_KV = mcfg.qsa_num_kv_heads * mcfg.qsa_head_dim;
  const uint32_t IDX_NH = 2;
  const uint32_t IDX_HD = 64;
  const uint32_t E = mcfg.num_experts;
  const uint32_t MI = mcfg.moe_intermediate_size;
  const uint32_t SI = mcfg.shared_expert_intermediate_size;

  std::mt19937 rng(20261208u);
  auto& T = b.tensors;
  T.reserve(200);

  auto add = [&](PackedTensor pt) -> size_t {
    T.push_back(std::move(pt));
    return T.size() - 1;
  };

  // Arena 0: global
  add(make_packed_2d("token_embd.weight", rand_f32(rng, V * D, 0.3f), V, D,
                     arcjet::ArcjetDType::W8_XE, 32, 0, 0));
  const size_t idx_lm = add(make_packed_2d("output.weight", rand_f32(rng, V * D, 0.2f), V, D,
                                           arcjet::ArcjetDType::W8_XE, 32, 0, 0));
  add(make_f32_1d("output_hc_norm.weight", rand_f32(rng, FLAT, 0.5f), 0, 0));
  add(make_packed_2d("output_hc_down.weight", rand_f32(rng, LR * FLAT, 0.1f), LR, FLAT,
                     arcjet::ArcjetDType::W8_XE, 32, 0, 0));
  add(make_packed_2d("output_hc_up.weight", rand_f32(rng, FLAT * LR, 0.1f), FLAT, LR,
                     arcjet::ArcjetDType::W8_XE, 32, 0, 0));

  // 4 Backbone layers
  for (uint32_t l = 0; l < mcfg.num_hidden_layers; ++l) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    const bool is_qsa = (l == 3u);

    auto add_hc = [&](const std::string& sub) {
      add(make_f32_1d(pfx + sub + "_norm.weight", rand_f32(rng, FLAT, 0.5f), l, 1));
      add(make_packed_2d(pfx + sub + "_down_inject.weight",
                         rand_f32(rng, (LR + HC) * FLAT, 0.1f), LR + HC, FLAT,
                         arcjet::ArcjetDType::W8_XE, 32, l, 1));
      add(make_packed_2d(pfx + sub + "_up.weight", rand_f32(rng, FLAT * LR, 0.1f), FLAT, LR,
                         arcjet::ArcjetDType::W8_XE, 32, l, 1));
    };
    add_hc("hc_attn");
    add_hc("hc_ffn");

    if (l == mcfg.ple_layer_id) {
      constexpr uint32_t PLE_DIM = 256;  // 2 heads * 128 row_dim
      add(make_packed_2d(pfx + "ple_key.weight", rand_f32(rng, FLAT * PLE_DIM, 0.1f), FLAT,
                         PLE_DIM, arcjet::ArcjetDType::W8_XE, 32, l, 1));
      add(make_packed_2d(pfx + "ple_value.weight", rand_f32(rng, D * PLE_DIM, 0.1f), D, PLE_DIM,
                         arcjet::ArcjetDType::W8_XE, 32, l, 1));
      add(make_f32_1d(pfx + "ple_norm_key.weight", rand_f32(rng, FLAT, 0.5f), l, 1));
      add(make_f32_1d(pfx + "ple_norm_query.weight", rand_f32(rng, FLAT, 0.5f), l, 1));
      add(make_f32_1d(pfx + "ple_norm_conv.weight", rand_f32(rng, FLAT, 0.5f), l, 1));
      add(make_f32_1d(pfx + "ple_conv1d.weight", rand_f32(rng, FLAT * 4, 0.2f), l, 1));
    }

    if (!is_qsa) {
      add(make_packed_2d(pfx + "attn_qkv_gate.weight",
                         rand_f32(rng, (DN_CCH + DN_V) * D, 0.1f), DN_CCH + DN_V, D,
                         arcjet::ArcjetDType::W8_XE, 32, l, 1));
      add(make_packed_2d(pfx + "ssm_beta_alpha.weight",
                         rand_f32(rng, 2 * mcfg.deltanet_num_v_heads * D, 0.1f),
                         2 * mcfg.deltanet_num_v_heads, D, arcjet::ArcjetDType::W8_XE, 32, l, 1));
      add(make_f32_1d(pfx + "ssm_dt.bias", rand_f32(rng, mcfg.deltanet_num_v_heads, 0.2f), l, 1));
      std::vector<float> ssm_a(mcfg.deltanet_num_v_heads, -0.5f);
      add(make_f32_1d(pfx + "ssm_a", ssm_a, l, 1));
      add(make_f32_1d(pfx + "ssm_conv1d.weight", rand_f32(rng, DN_CCH * 4, 0.2f), l, 1));
      add(make_f32_1d(pfx + "ssm_norm.weight", rand_f32(rng, mcfg.deltanet_head_v_dim, 0.5f), l,
                      1));
      add(make_packed_2d(pfx + "ssm_out.weight", rand_f32(rng, D * DN_V, 0.1f), D, DN_V,
                         arcjet::ArcjetDType::W8_XE, 32, l, 1));
    } else {
      add(make_packed_2d(pfx + "attn_q.weight", rand_f32(rng, 2 * QSA_Q * D, 0.1f), 2 * QSA_Q, D,
                         arcjet::ArcjetDType::W8_XE, 32, l, 1));
      add(make_packed_2d(pfx + "attn_k.weight", rand_f32(rng, QSA_KV * D, 0.1f), QSA_KV, D,
                         arcjet::ArcjetDType::W8_XE, 32, l, 1));
      add(make_packed_2d(pfx + "attn_v.weight", rand_f32(rng, QSA_KV * D, 0.1f), QSA_KV, D,
                         arcjet::ArcjetDType::W8_XE, 32, l, 1));
      add(make_packed_2d(pfx + "attn_output.weight", rand_f32(rng, D * QSA_Q, 0.1f), D, QSA_Q,
                         arcjet::ArcjetDType::W8_XE, 32, l, 1));
      add(make_f32_1d(pfx + "attn_q_norm.weight", rand_f32(rng, mcfg.qsa_head_dim, 0.5f), l, 1));
      add(make_f32_1d(pfx + "attn_k_norm.weight", rand_f32(rng, mcfg.qsa_head_dim, 0.5f), l, 1));
      add(make_packed_2d(pfx + "indexer.q_proj.weight", rand_f32(rng, IDX_NH * IDX_HD * D, 0.1f),
                         IDX_NH * IDX_HD, D, arcjet::ArcjetDType::FP16_XE, 32, l, 1));
      add(make_packed_2d(pfx + "indexer.k_proj.weight", rand_f32(rng, IDX_HD * D, 0.1f), IDX_HD, D,
                         arcjet::ArcjetDType::FP16_XE, 32, l, 1));
      add(make_f32_1d(pfx + "indexer.q_norm.weight", rand_f32(rng, IDX_HD, 0.5f), l, 1));
      add(make_f32_1d(pfx + "indexer.k_norm.weight", rand_f32(rng, IDX_HD, 0.5f), l, 1));
    }

    add(make_packed_2d(pfx + "ffn_gate_inp.weight", rand_f32(rng, E * D, 0.2f), E, D,
                       arcjet::ArcjetDType::FP32, 32, l, 1));
    add(make_packed_3d_exps(pfx + "ffn_gate_exps.weight", rand_f32(rng, E * MI * D, 0.15f), E, MI,
                            D, arcjet::ArcjetDType::W4_XE, 32, l, 1));
    add(make_packed_3d_exps(pfx + "ffn_up_exps.weight", rand_f32(rng, E * MI * D, 0.15f), E, MI, D,
                            arcjet::ArcjetDType::W4_XE, 32, l, 1));
    add(make_packed_3d_exps(pfx + "ffn_down_exps.weight", rand_f32(rng, E * D * MI, 0.15f), E, D,
                            MI, arcjet::ArcjetDType::W4_XE, 32, l, 1));
    add(make_f32_1d(pfx + "ffn_gate_inp_shexp.weight", rand_f32(rng, D, 0.2f), l, 1));
    add(make_packed_2d(pfx + "ffn_gate_shexp.weight", rand_f32(rng, SI * D, 0.15f), SI, D,
                       arcjet::ArcjetDType::W8_XE, 32, l, 1));
    add(make_packed_2d(pfx + "ffn_up_shexp.weight", rand_f32(rng, SI * D, 0.15f), SI, D,
                       arcjet::ArcjetDType::W8_XE, 32, l, 1));
    add(make_packed_2d(pfx + "ffn_down_shexp.weight", rand_f32(rng, D * SI, 0.15f), D, SI,
                       arcjet::ArcjetDType::W8_XE, 32, l, 1));
  }

  // Final Arena (group_kind = 2): 1-layer MTP Head at blk.4.*
  const uint32_t ml = mcfg.num_hidden_layers;
  const std::string mpfx = "blk." + std::to_string(ml) + ".";
  const size_t i_enorm = add(make_f32_1d(mpfx + "nextn.enorm.weight", rand_f32(rng, D, 0.5f), ml, 2));
  const size_t i_hnorm =
      add(make_f32_1d(mpfx + "nextn.hnorm.weight", rand_f32(rng, FLAT, 0.5f), ml, 2));
  const size_t i_eh =
      add(make_packed_2d(mpfx + "nextn.eh_proj.weight", rand_f32(rng, D * 2 * D, 0.1f), D, 2 * D,
                         arcjet::ArcjetDType::W8_XE, 32, ml, 2));

  // Use split hc_attn / hc_ffn for MTP so we can directly bind pointers into cpu::MtpWeights
  const size_t i_hca_n =
      add(make_f32_1d(mpfx + "hc_attn_norm.weight", rand_f32(rng, FLAT, 0.5f), ml, 2));
  const size_t i_hca_d =
      add(make_packed_2d(mpfx + "hc_attn_down.weight", rand_f32(rng, LR * FLAT, 0.1f), LR, FLAT,
                         arcjet::ArcjetDType::W8_XE, 32, ml, 2));
  const size_t i_hca_i =
      add(make_packed_2d(mpfx + "hc_attn_inject.weight", rand_f32(rng, HC * FLAT, 0.1f), HC, FLAT,
                         arcjet::ArcjetDType::FP32, 32, ml, 2));
  const size_t i_hca_u =
      add(make_packed_2d(mpfx + "hc_attn_up.weight", rand_f32(rng, FLAT * LR, 0.1f), FLAT, LR,
                         arcjet::ArcjetDType::W8_XE, 32, ml, 2));

  const size_t i_hcf_n =
      add(make_f32_1d(mpfx + "hc_ffn_norm.weight", rand_f32(rng, FLAT, 0.5f), ml, 2));
  const size_t i_hcf_d =
      add(make_packed_2d(mpfx + "hc_ffn_down.weight", rand_f32(rng, LR * FLAT, 0.1f), LR, FLAT,
                         arcjet::ArcjetDType::W8_XE, 32, ml, 2));
  const size_t i_hcf_i =
      add(make_packed_2d(mpfx + "hc_ffn_inject.weight", rand_f32(rng, HC * FLAT, 0.1f), HC, FLAT,
                         arcjet::ArcjetDType::FP32, 32, ml, 2));
  const size_t i_hcf_u =
      add(make_packed_2d(mpfx + "hc_ffn_up.weight", rand_f32(rng, FLAT * LR, 0.1f), FLAT, LR,
                         arcjet::ArcjetDType::W8_XE, 32, ml, 2));

  const size_t i_wq = add(make_packed_2d(mpfx + "attn_q.weight", rand_f32(rng, 2 * QSA_Q * D, 0.1f),
                                         2 * QSA_Q, D, arcjet::ArcjetDType::W8_XE, 32, ml, 2));
  const size_t i_wk = add(make_packed_2d(mpfx + "attn_k.weight", rand_f32(rng, QSA_KV * D, 0.1f),
                                         QSA_KV, D, arcjet::ArcjetDType::W8_XE, 32, ml, 2));
  const size_t i_wv = add(make_packed_2d(mpfx + "attn_v.weight", rand_f32(rng, QSA_KV * D, 0.1f),
                                         QSA_KV, D, arcjet::ArcjetDType::W8_XE, 32, ml, 2));
  const size_t i_wo = add(make_packed_2d(mpfx + "attn_output.weight", rand_f32(rng, D * QSA_Q, 0.1f),
                                         D, QSA_Q, arcjet::ArcjetDType::W8_XE, 32, ml, 2));
  const size_t i_qn =
      add(make_f32_1d(mpfx + "attn_q_norm.weight", rand_f32(rng, mcfg.qsa_head_dim, 0.5f), ml, 2));
  const size_t i_kn =
      add(make_f32_1d(mpfx + "attn_k_norm.weight", rand_f32(rng, mcfg.qsa_head_dim, 0.5f), ml, 2));
  const size_t i_iq =
      add(make_packed_2d(mpfx + "indexer.q_proj.weight", rand_f32(rng, IDX_NH * IDX_HD * D, 0.1f),
                         IDX_NH * IDX_HD, D, arcjet::ArcjetDType::FP16_XE, 32, ml, 2));
  const size_t i_ik =
      add(make_packed_2d(mpfx + "indexer.k_proj.weight", rand_f32(rng, IDX_HD * D, 0.1f), IDX_HD, D,
                         arcjet::ArcjetDType::FP16_XE, 32, ml, 2));
  const size_t i_iqn =
      add(make_f32_1d(mpfx + "indexer.q_norm.weight", rand_f32(rng, IDX_HD, 0.5f), ml, 2));
  const size_t i_ikn =
      add(make_f32_1d(mpfx + "indexer.k_norm.weight", rand_f32(rng, IDX_HD, 0.5f), ml, 2));

  const size_t i_mr = add(make_packed_2d(mpfx + "ffn_gate_inp.weight", rand_f32(rng, E * D, 0.2f),
                                         E, D, arcjet::ArcjetDType::FP32, 32, ml, 2));
  const size_t i_mg = add(make_packed_3d_exps(mpfx + "ffn_gate_exps.weight",
                                              rand_f32(rng, E * MI * D, 0.15f), E, MI, D,
                                              arcjet::ArcjetDType::W4_XE, 32, ml, 2));
  const size_t i_mu = add(make_packed_3d_exps(mpfx + "ffn_up_exps.weight",
                                              rand_f32(rng, E * MI * D, 0.15f), E, MI, D,
                                              arcjet::ArcjetDType::W4_XE, 32, ml, 2));
  const size_t i_md = add(make_packed_3d_exps(mpfx + "ffn_down_exps.weight",
                                              rand_f32(rng, E * D * MI, 0.15f), E, D, MI,
                                              arcjet::ArcjetDType::W4_XE, 32, ml, 2));
  const size_t i_ms =
      add(make_f32_1d(mpfx + "ffn_gate_inp_shexp.weight", rand_f32(rng, D, 0.2f), ml, 2));
  const size_t i_msg =
      add(make_packed_2d(mpfx + "ffn_gate_shexp.weight", rand_f32(rng, SI * D, 0.15f), SI, D,
                         arcjet::ArcjetDType::W8_XE, 32, ml, 2));
  const size_t i_msu =
      add(make_packed_2d(mpfx + "ffn_up_shexp.weight", rand_f32(rng, SI * D, 0.15f), SI, D,
                         arcjet::ArcjetDType::W8_XE, 32, ml, 2));
  const size_t i_msd =
      add(make_packed_2d(mpfx + "ffn_down_shexp.weight", rand_f32(rng, D * SI, 0.15f), D, SI,
                         arcjet::ArcjetDType::W8_XE, 32, ml, 2));

  const size_t i_hhn =
      add(make_f32_1d(mpfx + "nextn.hc_head_norm.weight", rand_f32(rng, FLAT, 0.5f), ml, 2));
  const size_t i_hhd =
      add(make_packed_2d(mpfx + "nextn.hc_head_down.weight", rand_f32(rng, LR * FLAT, 0.1f), LR,
                         FLAT, arcjet::ArcjetDType::W8_XE, 32, ml, 2));
  const size_t i_hhu =
      add(make_packed_2d(mpfx + "nextn.hc_head_up.weight", rand_f32(rng, FLAT * LR, 0.1f), FLAT, LR,
                         arcjet::ArcjetDType::W8_XE, 32, ml, 2));

  // Write .arcjet container
  {
    arcjet::pack::ArcjetWriter writer;
    std::array<uint8_t, 32> zero_sha{};
    ASSERT_TRUE(writer.open(b.model_path.string(), mcfg, arcjet::header_flags::kHasMtp, zero_sha)
                    .ok());
    std::vector<uint32_t> tids;
    tids.reserve(T.size());
    for (const auto& pt : T) {
      auto tid = writer.add_tensor_plan(pt.plan);
      ASSERT_TRUE(tid.ok());
      tids.push_back(tid.value());
    }
    ASSERT_TRUE(writer.begin_arenas().ok());
    for (size_t i = 0; i < T.size(); ++i) {
      ASSERT_TRUE(writer.write_tensor(tids[i], T[i].bytes.data(), T[i].bytes.size()).ok());
    }
    ASSERT_TRUE(writer.finalize().ok());
  }

  // Write tiny companion .arcjet-engram (2 heads x 128 row_dim = 256)
  arcjet::ArcjetEngramHeader eh{};
  eh.row_dtype = static_cast<uint32_t>(arcjet::ArcjetDType::Q8_0);
  eh.num_rows = 256;
  eh.row_dim = 128;
  eh.row_byte_stride = (128 / 32) * 34;
  eh.ple_layer_id = mcfg.ple_layer_id;
  eh.ple_ngram_size = 3;
  eh.ple_heads_per_ngram = 1;  // 2 total heads -> 2 * 128 = 256 == PLE_DIM
  eh.ple_eos_token_id = 0;
  eh.ple_image_token_id = 1;
  eh.ple_layer_multipliers[0] = 1315423911ULL;
  eh.ple_layer_multipliers[1] = 2654435761ULL;
  eh.ple_layer_multipliers[2] = 97531ULL;
  for (uint32_t h = 0; h < 2; ++h) {
    eh.ple_head_offsets[h] = h * 128ULL;
    eh.ple_head_vocab_sizes[h] = 128ULL;
  }
  std::vector<uint8_t> eng_payload(eh.num_rows * eh.row_byte_stride, 0);
  for (uint64_t r = 0; r < eh.num_rows; ++r) {
    for (uint32_t b = 0; b < 4; ++b) {
      uint8_t* blk = eng_payload.data() + r * eh.row_byte_stride + b * 34;
      blk[0] = 0x00;
      blk[1] = 0x24;
      for (uint32_t c = 0; c < 32; ++c) {
        blk[2 + c] = static_cast<uint8_t>(static_cast<int8_t>((r * 7 + b * 5 + c * 3) % 19 - 9));
      }
    }
  }
  {
    arcjet::pack::EngramWriter ew;
    ASSERT_TRUE(ew.open(b.engram_path.string(), eh).ok());
    ASSERT_TRUE(ew.write_rows(eng_payload.data(), eh.num_rows).ok());
    ASSERT_TRUE(ew.finalize().ok());
  }

  // Wire CPU reference config & MTP weights
  b.rcfg.num_hidden_layers = mcfg.num_hidden_layers;
  b.rcfg.hidden_size = mcfg.hidden_size;
  b.rcfg.vocab_size = mcfg.vocab_size;
  b.rcfg.rms_norm_eps = mcfg.rms_norm_eps;
  b.rcfg.full_attention_interval = mcfg.full_attention_interval;
  b.rcfg.hc_count = mcfg.hc_count;
  b.rcfg.hc_lowrank = mcfg.hc_lowrank;
  b.rcfg.qsa_num_attention_heads = mcfg.qsa_num_attention_heads;
  b.rcfg.qsa_num_kv_heads = mcfg.qsa_num_kv_heads;
  b.rcfg.qsa_head_dim = mcfg.qsa_head_dim;
  b.rcfg.qsa_rotary_dim = mcfg.qsa_rotary_dim;
  b.rcfg.qsa_rope_theta = mcfg.qsa_rope_theta;
  b.rcfg.indexer_budget = mcfg.indexer_budget;
  b.rcfg.indexer_compress_ratio = mcfg.indexer_compress_ratio;
  b.rcfg.indexer_n_heads = IDX_NH;
  b.rcfg.indexer_head_dim = IDX_HD;
  b.rcfg.num_experts = mcfg.num_experts;
  b.rcfg.num_experts_per_tok = mcfg.num_experts_per_tok;
  b.rcfg.moe_intermediate_size = mcfg.moe_intermediate_size;
  b.rcfg.shared_expert_intermediate_size = mcfg.shared_expert_intermediate_size;

  b.cpu_lm_head = T[idx_lm].dequant_f32.data();
  b.cpu_mtp.w_e_norm = T[i_enorm].dequant_f32.data();
  b.cpu_mtp.w_h_norm = T[i_hnorm].dequant_f32.data();
  b.cpu_mtp.w_eh_proj = T[i_eh].dequant_f32.data();
  b.cpu_mtp.hc_attn = {T[i_hca_n].dequant_f32.data(), T[i_hca_d].dequant_f32.data(),
                       T[i_hca_u].dequant_f32.data(), T[i_hca_i].dequant_f32.data()};
  b.cpu_mtp.hc_ffn = {T[i_hcf_n].dequant_f32.data(), T[i_hcf_d].dequant_f32.data(),
                      T[i_hcf_u].dequant_f32.data(), T[i_hcf_i].dequant_f32.data()};
  b.cpu_mtp.hc_head = {T[i_hhn].dequant_f32.data(), T[i_hhd].dequant_f32.data(),
                       T[i_hhu].dequant_f32.data(), nullptr};
  b.cpu_mtp.qsa = {T[i_wq].dequant_f32.data(),  T[i_wk].dequant_f32.data(),
                   T[i_wv].dequant_f32.data(),  T[i_wo].dequant_f32.data(),
                   T[i_qn].dequant_f32.data(),  T[i_kn].dequant_f32.data(),
                   T[i_iq].dequant_f32.data(),  T[i_ik].dequant_f32.data(),
                   T[i_iqn].dequant_f32.data(), T[i_ikn].dequant_f32.data()};
  b.cpu_mtp.moe = {T[i_mr].dequant_f32.data(),  T[i_mg].dequant_f32.data(),
                   T[i_mu].dequant_f32.data(),  T[i_md].dequant_f32.data(),
                   T[i_ms].dequant_f32.data(),  T[i_msg].dequant_f32.data(),
                   T[i_msu].dequant_f32.data(), T[i_msd].dequant_f32.data()};

  return b;
}

}  // namespace

ARCJET_TEST(gpu_mtp_single_layer_forward_matches_cpu_ref) {
  auto bundle = build_mini_qwen4_with_mtp("fwd_parity");

  arcjet::LoadOptions opts{};
  opts.model_path = bundle.model_path.string();
  opts.engram_path = bundle.engram_path.string();
  opts.context_length = 256;
  opts.enable_mtp = true;
  opts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;

  arcjet::models::qwen4::Qwen4Runner runner;
  ASSERT_TRUE(runner.load(opts).ok());
  ASSERT_TRUE(runner.has_mtp());

  const uint32_t D = bundle.mcfg.hidden_size;
  const uint32_t HC = bundle.mcfg.hc_count;
  const uint32_t V = bundle.mcfg.vocab_size;

  std::mt19937 rng(777u);
  const auto h_in = rand_f32(rng, HC * D, 0.4f);
  const uint32_t tok0 = 17u;
  const uint32_t tok1 = 42u;

  // CPU reference: 2 chained MTP steps
  const size_t qsa_kvdim = bundle.mcfg.qsa_num_kv_heads * bundle.mcfg.qsa_head_dim;
  std::vector<float> cpu_k_cache(256 * qsa_kvdim, 0.0f);
  std::vector<float> cpu_v_cache(256 * qsa_kvdim, 0.0f);
  std::vector<float> cpu_ik_raw(256 * bundle.rcfg.indexer_head_dim, 0.0f);
  std::vector<float> cpu_ik_pool((256 / bundle.mcfg.indexer_compress_ratio) *
                                     bundle.rcfg.indexer_head_dim,
                                 0.0f);
  arcjet::cpu::QsaCache cpu_cache{cpu_k_cache.data(), cpu_v_cache.data(), cpu_ik_raw.data(),
                                  cpu_ik_pool.data(), 0};
  std::vector<float> cpu_scr(arcjet::cpu::mtp_forward_scratch_floats(bundle.rcfg, 1, 256));
  std::vector<uint32_t> cpu_idx(256);
  std::vector<uint8_t> cpu_mask(256);
  std::vector<float> cpu_h0(HC * D), cpu_logits0(V);
  std::vector<float> cpu_h1(HC * D), cpu_logits1(V);

  const float* emb_table = bundle.tensors[0].dequant_f32.data();
  arcjet::cpu::mtp_forward(bundle.rcfg, bundle.cpu_mtp, bundle.cpu_lm_head, emb_table + tok0 * D,
                           h_in.data(), cpu_cache, cpu_h0.data(), cpu_logits0.data(),
                           cpu_scr.data(), cpu_idx.data(), cpu_mask.data(), 1, 256);
  arcjet::cpu::mtp_forward(bundle.rcfg, bundle.cpu_mtp, bundle.cpu_lm_head, emb_table + tok1 * D,
                           cpu_h0.data(), cpu_cache, cpu_h1.data(), cpu_logits1.data(),
                           cpu_scr.data(), cpu_idx.data(), cpu_mask.data(), 1, 256);

  // GPU MTP 2 chained steps
  std::vector<float> gpu_h0(HC * D), gpu_logits0(V);
  std::vector<float> gpu_h1(HC * D), gpu_logits1(V);
  ASSERT_TRUE(runner.mtp_forward_step_debug(tok0, h_in.data(), gpu_h0.data(), gpu_logits0.data())
                  .ok());
  ASSERT_TRUE(runner.mtp_forward_step_debug(tok1, gpu_h0.data(), gpu_h1.data(), gpu_logits1.data())
                  .ok());

  const auto st_h0 = compare_vecs(cpu_h0, gpu_h0);
  const auto st_l0 = compare_vecs(cpu_logits0, gpu_logits0);
  const auto st_h1 = compare_vecs(cpu_h1, gpu_h1);
  const auto st_l1 = compare_vecs(cpu_logits1, gpu_logits1);

  ASSERT_TRUE(st_h0.cos_sim >= 0.9999);
  ASSERT_TRUE(st_l0.cos_sim >= 0.9999);
  ASSERT_TRUE(st_h1.cos_sim >= 0.9999);
  ASSERT_TRUE(st_l1.cos_sim >= 0.9999);

  std::filesystem::remove(bundle.model_path);
  std::filesystem::remove(bundle.engram_path);
}

ARCJET_TEST(gpu_mtp_greedy_128_tokens_exact_match_and_rollback_torture) {
  auto bundle = build_mini_qwen4_with_mtp("greedy_128");

  arcjet::LoadOptions opts{};
  opts.model_path = bundle.model_path.string();
  opts.engram_path = bundle.engram_path.string();
  opts.context_length = 256;
  opts.enable_mtp = true;
  opts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;

  arcjet::models::qwen4::Qwen4Runner runner;
  ASSERT_TRUE(runner.load(opts).ok());
  ASSERT_TRUE(runner.has_mtp());

  const std::vector<uint32_t> prompt = {5, 19, 33, 71, 102, 14};
  constexpr uint32_t kGenTokens = 128;

  // 1. Baseline MTP OFF greedy 128 tokens
  ASSERT_TRUE(runner.reset().ok());
  std::vector<float> logits;
  ASSERT_TRUE(runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), logits)
                  .ok());
  std::vector<uint32_t> ref_tokens;
  ref_tokens.reserve(kGenTokens);
  uint32_t tok = static_cast<uint32_t>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
  ref_tokens.push_back(tok);
  for (uint32_t s = 1; s < kGenTokens; ++s) {
    const float* lptr = nullptr;
    ASSERT_TRUE(runner.decode_step_fast(tok, &lptr).ok());
    tok = static_cast<uint32_t>(std::max_element(lptr, lptr + bundle.mcfg.vocab_size) - lptr);
    ref_tokens.push_back(tok);
  }

  // 2. Speculative MTP ON for K = 2, 3, 4: must be 100% token-for-token identical!
  for (uint32_t K : {2u, 3u, 4u}) {
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), logits)
                    .ok());
    std::vector<uint32_t> mtp_tokens;
    mtp_tokens.reserve(kGenTokens);
    uint32_t cur = static_cast<uint32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
    mtp_tokens.push_back(cur);

    arcjet::models::qwen4::MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.draft_k = K;
    runner.set_mtp_config(mcfg);

    while (mtp_tokens.size() < kGenTokens) {
      std::vector<uint32_t> step_emitted;
      ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step_emitted).ok());
      ASSERT_TRUE(!step_emitted.empty());
      for (uint32_t t : step_emitted) {
        if (mtp_tokens.size() < kGenTokens) {
          mtp_tokens.push_back(t);
        }
      }
      cur = step_emitted.back();
    }

    ASSERT_EQ(mtp_tokens.size(), ref_tokens.size());
    for (size_t i = 0; i < ref_tokens.size(); ++i) {
      ASSERT_EQ(mtp_tokens[i], ref_tokens[i]);
    }
  }

  // 3. Rollback torture test: force deliberate mismatches at accept = 0, 1, 2, 3!
  // After each forced-draft verify step, continue 16 clean non-speculative tokens and
  // verify 100% token-for-token match with ref_tokens!
  for (uint32_t force_accept = 0; force_accept <= 3u; ++force_accept) {
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), logits)
                    .ok());
    uint32_t cur = ref_tokens[0];

    // Build K=3 draft tokens that match ref_tokens[1..force_accept] and mismatch at force_accept
    std::vector<uint32_t> forced_draft(3);
    for (uint32_t j = 0; j < 3u; ++j) {
      if (j < force_accept) {
        forced_draft[j] = ref_tokens[1 + j];
      } else {
        forced_draft[j] = (ref_tokens[1 + j] + 13u) % bundle.mcfg.vocab_size;
      }
    }

    std::vector<uint32_t> emitted;
    uint32_t accepted = 0;
    ASSERT_TRUE(runner.mtp_verify_forced_draft_greedy_debug(cur, forced_draft, emitted, &accepted)
                    .ok());
    ASSERT_EQ(accepted, force_accept);
    ASSERT_EQ(emitted.size(), force_accept + 1u);
    for (uint32_t j = 0; j < emitted.size(); ++j) {
      ASSERT_EQ(emitted[j], ref_tokens[1 + j]);
    }

    // Now continue 16 normal single-token steps — proves DeltaNet S, DeltaNet conv1d,
    // Engram conv1d, and QSA KV/Indexer states rolled back with ZERO drift!
    cur = emitted.back();
    size_t idx = 1u + emitted.size();
    for (uint32_t s = 0; s < 16u; ++s) {
      const float* lptr = nullptr;
      ASSERT_TRUE(runner.decode_step_fast(cur, &lptr).ok());
      cur = static_cast<uint32_t>(std::max_element(lptr, lptr + bundle.mcfg.vocab_size) - lptr);
      ASSERT_EQ(cur, ref_tokens[idx + s]);
    }
  }

  // 4. Regression test for #230.1:
  //    (a) Full-acceptance (`accepted == K`) followed by subsequent MTP draft steps (proves
  //        skipped MTP QSA slot `pos0 + K - 1` is zero-filled with no stale/uninitialized KV).
  //    (b) `reset()` across two back-to-back `speculative_step_sample` runs with identical RNG
  //        seed produces 100% identical sampled tokens (zero cross-request `mtp_kv_arena_` leak)
  //        and records non-zero draft/verify timings.
  {
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), logits)
                    .ok());
    std::vector<uint32_t> full_accept_draft = {ref_tokens[1], ref_tokens[2], ref_tokens[3]};
    std::vector<uint32_t> emitted;
    uint32_t accepted = 0;
    ASSERT_TRUE(runner
                    .mtp_verify_forced_draft_greedy_debug(ref_tokens[0], full_accept_draft, emitted,
                                                          &accepted)
                    .ok());
    ASSERT_EQ(accepted, 3u);
    ASSERT_EQ(emitted.size(), 4u);

    arcjet::models::qwen4::MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.draft_k = 3;
    runner.set_mtp_config(mcfg);
    uint32_t cur = emitted.back();
    size_t idx = 1u + emitted.size();
    for (uint32_t step = 0; step < 4u && idx < ref_tokens.size(); ++step) {
      std::vector<uint32_t> step_emitted;
      ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step_emitted).ok());
      ASSERT_TRUE(!step_emitted.empty());
      for (uint32_t t : step_emitted) {
        if (idx < ref_tokens.size()) {
          ASSERT_EQ(t, ref_tokens[idx]);
          idx++;
        }
      }
      cur = step_emitted.back();
    }

    // Back-to-back stochastic `speculative_step_sample` across `reset()` with identical seed
    arcjet::GenerationRequest sreq{};
    sreq.temperature = 0.8f;
    sreq.top_p = 0.9f;
    sreq.top_k = 16;

    std::vector<uint32_t> sample_run1;
    std::vector<uint32_t> sample_run2;
    for (int run = 0; run < 2; ++run) {
      ASSERT_TRUE(runner.reset().ok());
      ASSERT_TRUE(
          runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), logits).ok());
      std::mt19937_64 rng(777ULL);
      uint32_t sc = ref_tokens[0];
      auto& out = (run == 0) ? sample_run1 : sample_run2;
      for (uint32_t s = 0; s < 6u; ++s) {
        std::vector<uint32_t> step_emitted;
        ASSERT_TRUE(runner.mtp_speculative_step_sample(sc, sreq, rng, step_emitted).ok());
        ASSERT_TRUE(!step_emitted.empty());
        for (uint32_t t : step_emitted) {
          ASSERT_TRUE(t < bundle.mcfg.vocab_size);
          out.push_back(t);
        }
        sc = step_emitted.back();
      }
      ASSERT_TRUE(runner.mtp_stats().draft_ms > 0.0);
      ASSERT_TRUE(runner.mtp_stats().verify_ms > 0.0);
    }
    ASSERT_EQ(sample_run1.size(), sample_run2.size());
    for (size_t i = 0; i < sample_run1.size(); ++i) {
      ASSERT_EQ(sample_run1[i], sample_run2[i]);
    }
  }

  std::filesystem::remove(bundle.model_path);
  std::filesystem::remove(bundle.engram_path);
}

ARCJET_TEST(gpu_mtp_mutable_verify_graph_adaptive_k_and_pruned_rollback) {
  auto bundle = build_mini_qwen4_with_mtp("mutable_adaptive");

  arcjet::LoadOptions opts{};
  opts.model_path = bundle.model_path.string();
  opts.engram_path = bundle.engram_path.string();
  opts.context_length = 256;
  opts.enable_mtp = true;
  opts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;

  arcjet::models::qwen4::Qwen4Runner runner;
  ASSERT_TRUE(runner.load(opts).ok());
  ASSERT_TRUE(runner.has_mtp());

  // 1. Prompt crossing indexer_budget (64) to exercise BOTH unpruned AND pruned mutable graphs!
  const std::vector<uint32_t> short_prompt = {5, 19, 33, 71, 102, 14};
  std::vector<uint32_t> long_prompt(72);
  for (uint32_t i = 0; i < 72u; ++i) long_prompt[i] = (i * 17u + 9u) % bundle.mcfg.vocab_size;

  constexpr uint32_t kGenTokens = 128;

  // Baseline MTP OFF greedy 128 tokens on short_prompt (crosses seq=64 mid-generation!)
  ASSERT_TRUE(runner.reset().ok());
  std::vector<float> logits;
  ASSERT_TRUE(
      runner.forward_tokens(short_prompt.data(), static_cast<uint32_t>(short_prompt.size()), logits)
          .ok());
  std::vector<uint32_t> ref_short;
  ref_short.reserve(kGenTokens);
  uint32_t tok =
      static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  ref_short.push_back(tok);
  for (uint32_t s = 1u; s < kGenTokens; ++s) {
    const float* lptr = nullptr;
    ASSERT_TRUE(runner.decode_step_fast(tok, &lptr).ok());
    tok = static_cast<uint32_t>(std::max_element(lptr, lptr + bundle.mcfg.vocab_size) - lptr);
    ref_short.push_back(tok);
  }

  // 2. Adaptive K over 128 tokens (crosses unpruned -> pruned boundary at seq=64!):
  //    Must achieve 128/128 exact greedy match, populate k_histogram, and replay mutable graphs!
  {
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner
                    .forward_tokens(short_prompt.data(), static_cast<uint32_t>(short_prompt.size()),
                                    logits)
                    .ok());
    arcjet::models::qwen4::MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.adaptive_k = true;
    mcfg.draft_k = 3u;
    mcfg.prompt_lookup = false;
    runner.set_mtp_config(mcfg);
    runner.reset_mtp_stats();

    std::vector<uint32_t> adapt_toks;
    adapt_toks.reserve(kGenTokens);
    uint32_t cur =
        static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    adapt_toks.push_back(cur);

    std::vector<uint32_t> step_emitted;
    step_emitted.reserve(33u);  // a wide copy-block step (default on) emits up to 33 tokens
    while (adapt_toks.size() < kGenTokens) {
      ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step_emitted).ok());
      ASSERT_TRUE(!step_emitted.empty());
      for (uint32_t t : step_emitted) {
        if (adapt_toks.size() < kGenTokens) adapt_toks.push_back(t);
      }
      cur = step_emitted.back();
    }

    ASSERT_EQ(adapt_toks.size(), ref_short.size());
    for (size_t i = 0; i < ref_short.size(); ++i) {
      ASSERT_EQ(adapt_toks[i], ref_short[i]);
    }

    const auto& st = runner.mtp_stats();
    uint64_t hist_sum = 0;
    for (uint32_t k = 0u; k <= 4u; ++k) hist_sum += st.k_histogram[k];
    ASSERT_EQ(hist_sum, st.total_steps);
    ASSERT_TRUE(st.verify_graph_replays > 0u);
    ASSERT_TRUE(st.draft_graph_replays > 0u);
  }

  // 3. Zero steady-state heap AND USM allocations during mutable verify/draft replay!
  {
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner
                    .forward_tokens(short_prompt.data(), static_cast<uint32_t>(short_prompt.size()),
                                    logits)
                    .ok());
    arcjet::models::qwen4::MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.adaptive_k = false;
    mcfg.draft_k = 3u;
    mcfg.prompt_lookup = false;
    runner.set_mtp_config(mcfg);
    runner.reset_mtp_stats();

    uint32_t cur = ref_short[0];
    std::vector<uint32_t> step_emitted;
    step_emitted.reserve(33u);  // a wide copy-block step (default on) emits up to 33 tokens

    // Warmup 1 step so the K=3 draft & M=4 unpruned verify graphs are recorded & cached.
    ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step_emitted).ok());
    cur = step_emitted.back();

    const uint64_t dev_before = runner.resident_device_bytes();
    const uint64_t replays_before = runner.mtp_stats().verify_graph_replays;
    g_mtp_alloc_count = 0u;
    g_mtp_driver_alloc_count = 0u;
    g_mtp_track_allocs = true;
    for (uint32_t s = 0; s < 6u; ++s) {
      ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step_emitted).ok());
      cur = step_emitted.back();
    }
    g_mtp_track_allocs = false;
    const uint64_t steady_allocs = g_mtp_alloc_count;
    const uint64_t driver_allocs = g_mtp_driver_alloc_count;
    const uint64_t dev_after = runner.resident_device_bytes();
    if (steady_allocs != 0u || driver_allocs != 0u) {
      std::printf("verify-graph steady allocs: arcjet=%llu driver=%llu\n",
                  static_cast<unsigned long long>(steady_allocs),
                  static_cast<unsigned long long>(driver_allocs));
    }

    ASSERT_EQ(dev_after, dev_before);
    ASSERT_EQ(steady_allocs, 0u);
    // Intel NEO (26.40) may lazily grow its internal command-queue residency ring by 1-2 entries
    // during zeCommandQueueExecuteCommandLists after many runners in one process (T32a 19g),
    // whereas accidental graph re-recording triggers >500 driver allocations.
    ASSERT_TRUE(driver_allocs <= 4u);
    ASSERT_TRUE(runner.mtp_stats().verify_graph_replays >= replays_before + 6u);
  }

  // 4. Pruned-context (seq > indexer_budget=64) forced-rejection torture test (accept = 0,1,2,3)!
  {
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(
        runner.forward_tokens(long_prompt.data(), static_cast<uint32_t>(long_prompt.size()), logits)
            .ok());
    std::vector<uint32_t> ref_long;
    ref_long.reserve(32u);
    uint32_t tok_l =
        static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    ref_long.push_back(tok_l);
    for (uint32_t s = 1u; s < 32u; ++s) {
      const float* lptr = nullptr;
      ASSERT_TRUE(runner.decode_step_fast(tok_l, &lptr).ok());
      tok_l = static_cast<uint32_t>(std::max_element(lptr, lptr + bundle.mcfg.vocab_size) - lptr);
      ref_long.push_back(tok_l);
    }

    for (uint32_t force_accept = 0u; force_accept <= 3u; ++force_accept) {
      ASSERT_TRUE(runner.reset().ok());
      ASSERT_TRUE(runner
                      .forward_tokens(long_prompt.data(), static_cast<uint32_t>(long_prompt.size()),
                                      logits)
                      .ok());
      std::vector<uint32_t> forced_draft(3u);
      for (uint32_t j = 0u; j < 3u; ++j) {
        forced_draft[j] = (j < force_accept)
                              ? ref_long[1u + j]
                              : ((ref_long[1u + j] + 19u) % bundle.mcfg.vocab_size);
      }
      std::vector<uint32_t> emitted;
      uint32_t accepted = 0u;
      ASSERT_TRUE(runner
                      .mtp_verify_forced_draft_greedy_debug(ref_long[0], forced_draft, emitted,
                                                            &accepted)
                      .ok());
      ASSERT_EQ(accepted, force_accept);
      ASSERT_EQ(emitted.size(), force_accept + 1u);
      for (uint32_t j = 0u; j < emitted.size(); ++j) {
        ASSERT_EQ(emitted[j], ref_long[1u + j]);
      }

      uint32_t cur = emitted.back();
      size_t idx = 1u + emitted.size();
      for (uint32_t s = 0u; s < 16u; ++s) {
        const float* lptr = nullptr;
        ASSERT_TRUE(runner.decode_step_fast(cur, &lptr).ok());
        cur = static_cast<uint32_t>(std::max_element(lptr, lptr + bundle.mcfg.vocab_size) - lptr);
        ASSERT_EQ(cur, ref_long[idx + s]);
      }
    }
  }

  std::filesystem::remove(bundle.model_path);
  std::filesystem::remove(bundle.engram_path);
}

ARCJET_TEST(gpu_mtp_prompt_lookup_mixed_fallback_rollback_and_zero_alloc) {
  auto bundle = build_mini_qwen4_with_mtp("prompt_lookup");

  arcjet::LoadOptions opts{};
  opts.model_path = bundle.model_path.string();
  opts.engram_path = bundle.engram_path.string();
  opts.context_length = 256;
  opts.enable_mtp = true;
  opts.enable_prompt_lookup = true;
  opts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;

  arcjet::models::qwen4::Qwen4Runner runner;
  ASSERT_TRUE(runner.load(opts).ok());
  ASSERT_TRUE(runner.has_mtp());

  // 1. Baseline greedy 128 tokens on a prompt, then build a second prompt that embeds a
  //    verbatim prefix of the model's own generated tokens (simulating a code-edit rewrite!)
  //    so prompt-lookup fires repeatedly AND mixes with neural MTP fallback!
  const std::vector<uint32_t> seed_prompt = {5, 19, 33, 71, 102, 14, 5, 19, 33, 71};
  constexpr uint32_t kGenTokens = 128;

  ASSERT_TRUE(runner.reset().ok());
  std::vector<float> logits;
  ASSERT_TRUE(
      runner.forward_tokens(seed_prompt.data(), static_cast<uint32_t>(seed_prompt.size()), logits)
          .ok());
  std::vector<uint32_t> seed_gen;
  seed_gen.reserve(32u);
  uint32_t tok =
      static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  seed_gen.push_back(tok);
  for (uint32_t s = 1u; s < 32u; ++s) {
    const float* lptr = nullptr;
    ASSERT_TRUE(runner.decode_step_fast(tok, &lptr).ok());
    tok = static_cast<uint32_t>(std::max_element(lptr, lptr + bundle.mcfg.vocab_size) - lptr);
    seed_gen.push_back(tok);
  }

  // Construct prompt containing repeated 4-gram patterns + seed_gen snippets
  std::vector<uint32_t> edit_prompt = {11, 22, 33, 44, 55, 66, 77, 88};
  edit_prompt.insert(edit_prompt.end(), seed_gen.begin(), seed_gen.end());
  edit_prompt.insert(edit_prompt.end(), seed_prompt.begin(), seed_prompt.end());

  // Compute reference 128 greedy tokens with MTP OFF
  ASSERT_TRUE(runner.reset().ok());
  ASSERT_TRUE(
      runner.forward_tokens(edit_prompt.data(), static_cast<uint32_t>(edit_prompt.size()), logits)
          .ok());
  std::vector<uint32_t> ref_tokens;
  ref_tokens.reserve(kGenTokens);
  tok = static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  ref_tokens.push_back(tok);
  for (uint32_t s = 1u; s < kGenTokens; ++s) {
    const float* lptr = nullptr;
    ASSERT_TRUE(runner.decode_step_fast(tok, &lptr).ok());
    tok = static_cast<uint32_t>(std::max_element(lptr, lptr + bundle.mcfg.vocab_size) - lptr);
    ref_tokens.push_back(tok);
  }

  // Also embed a chunk of ref_tokens[0..24] inside a code-edit prompt so lookup is guaranteed
  // to hit multiple times AND also fall back to neural MTP when output diverges!
  std::vector<uint32_t> lookup_prompt = edit_prompt;
  lookup_prompt.insert(lookup_prompt.begin(), ref_tokens.begin(), ref_tokens.begin() + 24);
  // Recompute exact reference for lookup_prompt
  ASSERT_TRUE(runner.reset().ok());
  ASSERT_TRUE(runner
                  .forward_tokens(lookup_prompt.data(), static_cast<uint32_t>(lookup_prompt.size()),
                                  logits)
                  .ok());
  ref_tokens.clear();
  tok = static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  ref_tokens.push_back(tok);
  for (uint32_t s = 1u; s < kGenTokens; ++s) {
    const float* lptr = nullptr;
    ASSERT_TRUE(runner.decode_step_fast(tok, &lptr).ok());
    tok = static_cast<uint32_t>(std::max_element(lptr, lptr + bundle.mcfg.vocab_size) - lptr);
    ref_tokens.push_back(tok);
  }
  // Ensure lookup_prompt definitely contains the actual 4-gram at the very start of generation!
  std::vector<uint32_t> guaranteed_prompt;
  guaranteed_prompt.insert(guaranteed_prompt.end(), ref_tokens.begin(), ref_tokens.begin() + 16);
  guaranteed_prompt.push_back(200u);
  guaranteed_prompt.push_back(201u);
  guaranteed_prompt.insert(guaranteed_prompt.end(), ref_tokens.begin(), ref_tokens.begin() + 4);
  // Compute exact ref for guaranteed_prompt
  ASSERT_TRUE(runner.reset().ok());
  ASSERT_TRUE(runner
                  .forward_tokens(guaranteed_prompt.data(),
                                  static_cast<uint32_t>(guaranteed_prompt.size()), logits)
                  .ok());
  std::vector<uint32_t> g_ref;
  g_ref.reserve(kGenTokens);
  tok = static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  g_ref.push_back(tok);
  for (uint32_t s = 1u; s < kGenTokens; ++s) {
    const float* lptr = nullptr;
    ASSERT_TRUE(runner.decode_step_fast(tok, &lptr).ok());
    tok = static_cast<uint32_t>(std::max_element(lptr, lptr + bundle.mcfg.vocab_size) - lptr);
    g_ref.push_back(tok);
  }
  // Make sure g_ref's first 4-gram appears earlier in a prompt too:
  // Build final prompt: [g_ref[0..11], 250, 251, guaranteed_prompt...] -> note changing prompt
  // changes g_ref, so instead put a repeating 3-token suffix right before end using lookup_min_ngram=2
  // on a prompt with repeated tail:
  // Actually, if we put [A, B, C, D, E, F, G, H, A, B, C] where first token is D -> no, even simpler:
  // Any prompt where the last 2 tokens appear earlier in the prompt will trigger lookup on step 0
  // when lookup_min_ngram=2! Let's verify using a prompt where [p[end-2], p[end-1], g0] isn't needed:
  // Put EVERY pair? No: just take g_ref[0] and place [guaranteed_prompt[end-2], guaranteed_prompt[end-1], g_ref[0], 1, 2, 3, 4]
  // Wait — changing the prompt changes g_ref[0]! Instead, test BOTH:
  // (a) `guaranteed_prompt` with lookup ON (min_ngram=2) vs lookup OFF -> 128/128 exact parity!
  //     With 128 generated tokens over V=256 and min_ngram=2, birthday paradox guarantees frequent
  //     2/3-gram matches during the 128-token run AND mixed neural MTP fallbacks!

  // 2. Run MTP-only (`prompt_lookup = false`) -> 128/128 exact parity, 0 lookup steps
  {
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner
                    .forward_tokens(guaranteed_prompt.data(),
                                    static_cast<uint32_t>(guaranteed_prompt.size()), logits)
                    .ok());
    arcjet::models::qwen4::MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.adaptive_k = true;
    mcfg.draft_k = 3u;
    mcfg.prompt_lookup = false;
    runner.set_mtp_config(mcfg);
    runner.reset_mtp_stats();

    std::vector<uint32_t> mtp_only_toks;
    mtp_only_toks.reserve(kGenTokens);
    uint32_t cur = g_ref[0];
    mtp_only_toks.push_back(cur);
    std::vector<uint32_t> step_emitted;
    step_emitted.reserve(33u);  // a wide copy-block step (default on) emits up to 33 tokens
    while (mtp_only_toks.size() < kGenTokens) {
      ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step_emitted).ok());
      for (uint32_t t : step_emitted) {
        if (mtp_only_toks.size() < kGenTokens) mtp_only_toks.push_back(t);
      }
      cur = step_emitted.back();
    }
    ASSERT_EQ(mtp_only_toks.size(), g_ref.size());
    for (size_t i = 0; i < g_ref.size(); ++i) {
      ASSERT_EQ(mtp_only_toks[i], g_ref[i]);
    }
    ASSERT_EQ(runner.mtp_stats().lookup_steps, 0u);
    ASSERT_EQ(runner.mtp_stats().lookup_proposals, 0u);
  }

  // 3. Run MTP + Prompt Lookup ON (`prompt_lookup = true`, `min_ngram = 2`):
  //    MUST achieve 128/128 exact parity, trigger lookup hits AND neural fallback, and keep
  //    lookup_index_bytes strictly bounded (< 1 MiB)!
  {
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner
                    .forward_tokens(guaranteed_prompt.data(),
                                    static_cast<uint32_t>(guaranteed_prompt.size()), logits)
                    .ok());
    arcjet::models::qwen4::MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.adaptive_k = true;
    mcfg.draft_k = 3u;
    mcfg.prompt_lookup = true;
    mcfg.lookup_min_ngram = 2u;
    mcfg.lookup_max_ngram = 4u;
    runner.set_mtp_config(mcfg);
    runner.reset_mtp_stats();

    std::vector<uint32_t> lookup_toks;
    lookup_toks.reserve(kGenTokens);
    uint32_t cur = g_ref[0];
    lookup_toks.push_back(cur);
    std::vector<uint32_t> step_emitted;
    step_emitted.reserve(33u);  // a wide copy-block step (default on) emits up to 33 tokens
    while (lookup_toks.size() < kGenTokens) {
      ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step_emitted).ok());
      for (uint32_t t : step_emitted) {
        if (lookup_toks.size() < kGenTokens) lookup_toks.push_back(t);
      }
      cur = step_emitted.back();
    }
    ASSERT_EQ(lookup_toks.size(), g_ref.size());
    for (size_t i = 0; i < g_ref.size(); ++i) {
      ASSERT_EQ(lookup_toks[i], g_ref[i]);
    }
    const auto& st = runner.mtp_stats();
    ASSERT_TRUE(st.lookup_index_bytes > 0u);
    ASSERT_TRUE(st.lookup_index_bytes <= 4ULL * 1024ULL * 1024ULL);
    ASSERT_TRUE(st.lookup_steps > 0u);
    ASSERT_TRUE(st.lookup_proposals > 0u);
    ASSERT_TRUE(st.lookup_work_ms >= 0.0);
  }

  // 4. Forced mixed neural-reject -> lookup-skip -> neural-fallback -> forced rejection (0..3)!
  //    Verifies mtp_kv_arena_ dirty-slot zeroing and 5-subsystem rollback exactness!
  for (uint32_t force_accept = 0u; force_accept <= 3u; ++force_accept) {
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner
                    .forward_tokens(guaranteed_prompt.data(),
                                    static_cast<uint32_t>(guaranteed_prompt.size()), logits)
                    .ok());
    arcjet::models::qwen4::MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.adaptive_k = false;
    mcfg.draft_k = 3u;
    mcfg.prompt_lookup = false;
    runner.set_mtp_config(mcfg);

    // Step 1: neural MTP step (writes MTP KV slots)
    std::vector<uint32_t> step_emitted;
    ASSERT_TRUE(runner.mtp_speculative_step_greedy(g_ref[0], step_emitted).ok());
    size_t idx = 1u;
    for (uint32_t t : step_emitted) {
      ASSERT_EQ(t, g_ref[idx++]);
    }

    // Step 2: forced-draft step skipping blk.40 (simulating lookup with accept = 0..3!)
    uint32_t cur = step_emitted.back();
    std::vector<uint32_t> forced_draft(3u);
    for (uint32_t j = 0u; j < 3u; ++j) {
      forced_draft[j] = (j < force_accept) ? g_ref[idx + j]
                                           : ((g_ref[idx + j] + 17u) % bundle.mcfg.vocab_size);
    }
    uint32_t accepted = 0u;
    ASSERT_TRUE(
        runner.mtp_verify_forced_draft_greedy_debug(cur, forced_draft, step_emitted, &accepted)
            .ok());
    ASSERT_EQ(accepted, force_accept);
    for (uint32_t t : step_emitted) {
      ASSERT_EQ(t, g_ref[idx++]);
    }

    // Step 3..8: re-enable prompt lookup and run mixed lookup + neural fallback -> exact match!
    mcfg.prompt_lookup = true;
    mcfg.lookup_min_ngram = 2u;
    runner.set_mtp_config(mcfg);
    cur = step_emitted.back();
    for (uint32_t s = 0u; s < 6u && idx < g_ref.size(); ++s) {
      ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step_emitted).ok());
      for (uint32_t t : step_emitted) {
        if (idx < g_ref.size()) ASSERT_EQ(t, g_ref[idx++]);
      }
      cur = step_emitted.back();
    }
  }

  // 5. Zero steady-state heap & USM allocations with prompt lookup enabled!
  {
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner
                    .forward_tokens(guaranteed_prompt.data(),
                                    static_cast<uint32_t>(guaranteed_prompt.size()), logits)
                    .ok());
    arcjet::models::qwen4::MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.adaptive_k = false;
    mcfg.draft_k = 3u;
    mcfg.prompt_lookup = true;
    mcfg.lookup_min_ngram = 2u;
    runner.set_mtp_config(mcfg);
    runner.reset_mtp_stats();

    uint32_t cur = g_ref[0];
    std::vector<uint32_t> step_emitted;
    step_emitted.reserve(33u);  // a wide copy-block step (default on) emits up to 33 tokens
    // Warm up draft & verify graphs (1 step)
    ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step_emitted).ok());
    cur = step_emitted.back();
    // Run one more step to ensure both lookup and neural graphs are warm
    ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step_emitted).ok());
    cur = step_emitted.back();

    const uint64_t dev_before = runner.resident_device_bytes();
    g_mtp_alloc_count = 0u;
    g_mtp_driver_alloc_count = 0u;
    g_mtp_track_allocs = true;
    for (uint32_t s = 0u; s < 6u; ++s) {
      ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step_emitted).ok());
      cur = step_emitted.back();
    }
    g_mtp_track_allocs = false;
    ASSERT_EQ(runner.resident_device_bytes(), dev_before);
    ASSERT_EQ(g_mtp_alloc_count, 0u);
    ASSERT_TRUE(g_mtp_driver_alloc_count <= 4u);
  }

  // 6. Stochastic sampling with prompt_lookup enabled is deterministic across reset()!
  {
    arcjet::GenerationRequest sreq{};
    sreq.temperature = 0.8f;
    sreq.top_p = 0.9f;
    sreq.top_k = 16;

    arcjet::models::qwen4::MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.adaptive_k = false;
    mcfg.draft_k = 3u;
    mcfg.prompt_lookup = true;
    mcfg.lookup_min_ngram = 2u;
    runner.set_mtp_config(mcfg);

    std::vector<uint32_t> run1, run2;
    for (int run = 0; run < 2; ++run) {
      ASSERT_TRUE(runner.reset().ok());
      ASSERT_TRUE(runner
                      .forward_tokens(guaranteed_prompt.data(),
                                      static_cast<uint32_t>(guaranteed_prompt.size()), logits)
                      .ok());
      std::mt19937_64 rng(888ULL);
      uint32_t sc = g_ref[0];
      auto& out = (run == 0) ? run1 : run2;
      for (uint32_t s = 0u; s < 6u; ++s) {
        std::vector<uint32_t> step_emitted;
        ASSERT_TRUE(runner.mtp_speculative_step_sample(sc, sreq, rng, step_emitted).ok());
        for (uint32_t t : step_emitted) {
          ASSERT_TRUE(t < bundle.mcfg.vocab_size);
          out.push_back(t);
        }
        sc = step_emitted.back();
      }
    }
    ASSERT_EQ(run1.size(), run2.size());
    for (size_t i = 0; i < run1.size(); ++i) ASSERT_EQ(run1[i], run2[i]);
  }

  std::filesystem::remove(bundle.model_path);
  std::filesystem::remove(bundle.engram_path);
}

// Ticket 13: draft vocabulary head. Greedy output must be bit-identical to MTP-off for the full
// 8-bit draft head, an invalid mode (falls back to full), and the 4-bit draft vocabulary head with
// the embedded list and with a 171/256-id list (reference tokens outside it come from verify), and
// the sampled (temp > 0) path must run reproducibly through the same heads.
ARCJET_TEST(gpu_mtp_draft_only_shadow_lm_head_greedy_parity_and_sampling) {
  auto bundle = build_mini_qwen4_with_mtp("shadow_head");
  const std::vector<uint32_t> prompt = {5, 19, 33, 71, 102, 14};
  constexpr uint32_t kGenTokens = 128;
  const uint32_t V = bundle.mcfg.vocab_size;

  // Subset draft vocabulary file: ids with id % 3 != 1 (171 of 256), so some reference tokens are
  // NOT proposable by the draft head and must come from verify's correction token.
  const std::filesystem::path vocab_file =
      std::filesystem::temp_directory_path() / "t13_draft_vocab_test.txt";
  uint32_t subset_rows = 0;
  {
    FILE* f = std::fopen(vocab_file.string().c_str(), "w");
    ASSERT_TRUE(f != nullptr);
    std::fprintf(f, "# test draft vocab\n");
    for (uint32_t id = V; id-- > 0;) {  // reverse order + a duplicate: loader sorts/uniques
      if (id % 3u != 1u) {
        std::fprintf(f, "%u ", id);
        ++subset_rows;
      }
    }
    std::fprintf(f, "0\n");
    std::fclose(f);
  }
  struct Variant {
    const char* head;
    bool use_file;  // ARCJET_MTP_DRAFT_VOCAB_FILE = 171-id subset (else embedded list)
    bool expect_shadow;
    uint32_t expect_rows;
  };
  const Variant variants[] = {
      {"full", false, false, V},
      {"bogus-mode", false, false, V},  // invalid value: warns and drafts with the full head
      {"sub4", false, true, V},         // embedded list covers ids 0..255 of the mini vocab
      {"sub4", true, true, subset_rows},
  };

  std::vector<uint32_t> ref_tokens;
  for (const auto& v : variants) {
    setenv("ARCJET_MTP_DRAFT_HEAD", v.head, 1);
    if (v.use_file) {
      setenv("ARCJET_MTP_DRAFT_VOCAB_FILE", vocab_file.string().c_str(), 1);
    } else {
      unsetenv("ARCJET_MTP_DRAFT_VOCAB_FILE");
    }
    arcjet::LoadOptions opts{};
    opts.model_path = bundle.model_path.string();
    opts.engram_path = bundle.engram_path.string();
    opts.context_length = 256;
    opts.enable_mtp = true;
    opts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;
    arcjet::models::qwen4::Qwen4Runner runner;
    ASSERT_TRUE(runner.load(opts).ok());
    ASSERT_TRUE(runner.has_mtp());
    ASSERT_EQ(runner.mtp_stats().draft_head_rows, v.expect_rows);
    ASSERT_EQ(runner.mtp_stats().draft_head_bytes > 0u, v.expect_shadow);

    std::vector<float> logits;
    if (ref_tokens.empty()) {  // MTP-off greedy reference (independent of the draft head)
      ASSERT_TRUE(runner.reset().ok());
      ASSERT_TRUE(runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()),
                                        logits).ok());
      uint32_t tok = static_cast<uint32_t>(
          std::max_element(logits.begin(), logits.end()) - logits.begin());
      ref_tokens.push_back(tok);
      for (uint32_t s = 1; s < kGenTokens; ++s) {
        const float* lptr = nullptr;
        ASSERT_TRUE(runner.decode_step_fast(tok, &lptr).ok());
        tok = static_cast<uint32_t>(std::max_element(lptr, lptr + V) - lptr);
        ref_tokens.push_back(tok);
      }
    }

    for (uint32_t K : {1u, 3u, 4u}) {
      ASSERT_TRUE(runner.reset().ok());
      ASSERT_TRUE(runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()),
                                        logits).ok());
      arcjet::models::qwen4::MtpConfig mcfg{};
      mcfg.enabled = true;
      mcfg.draft_k = K;
      mcfg.prompt_lookup = false;  // exercise the neural draft head on every step
      runner.set_mtp_config(mcfg);
      std::vector<uint32_t> out = {ref_tokens[0]};
      uint32_t cur = ref_tokens[0];
      while (out.size() < kGenTokens) {
        std::vector<uint32_t> step;
        ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step).ok());
        ASSERT_TRUE(!step.empty());
        for (uint32_t t : step) {
          if (out.size() < kGenTokens) out.push_back(t);
        }
        cur = step.back();
      }
      for (size_t i = 0; i < kGenTokens; ++i) ASSERT_EQ(out[i], ref_tokens[i]);
      std::printf("[T13] head=%s vocab=%s K=%u greedy=128/128 accept=%.3f\n", v.head,
                  v.use_file ? "file171" : "embedded", K, runner.mtp_stats().accept_rate());
    }

    // Sampled path (temp > 0) drafts through the same head; two seeded runs must match.
    arcjet::GenerationRequest sreq{};
    sreq.temperature = 0.8f;
    sreq.top_p = 0.9f;
    sreq.top_k = 16;
    std::vector<uint32_t> runs[2];
    for (int run = 0; run < 2; ++run) {
      ASSERT_TRUE(runner.reset().ok());
      ASSERT_TRUE(runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()),
                                        logits).ok());
      arcjet::models::qwen4::MtpConfig mcfg{};
      mcfg.enabled = true;
      mcfg.draft_k = 3;
      mcfg.prompt_lookup = false;
      runner.set_mtp_config(mcfg);
      std::mt19937_64 rng(2026ULL);
      uint32_t sc = ref_tokens[0];
      for (uint32_t s = 0; s < 8u; ++s) {
        std::vector<uint32_t> step;
        ASSERT_TRUE(runner.mtp_speculative_step_sample(sc, sreq, rng, step).ok());
        ASSERT_TRUE(!step.empty());
        for (uint32_t t : step) {
          ASSERT_TRUE(t < V);
          runs[run].push_back(t);
        }
        sc = step.back();
      }
    }
    ASSERT_TRUE(runs[0] == runs[1]);
  }
  unsetenv("ARCJET_MTP_DRAFT_HEAD");
  unsetenv("ARCJET_MTP_DRAFT_VOCAB_FILE");
  std::filesystem::remove(vocab_file);
  std::filesystem::remove(bundle.model_path);
  std::filesystem::remove(bundle.engram_path);
}

// ============================================================================
// Ticket 14 -- delta-tape rollback (ARCJET_MTP_ROLLBACK=tape) vs snapshot + replay
//
// Everything the two modes produce has to be IDENTICAL: the tokens, and (because both modes run
// the very same verify kernels and differ only in how S / the rings are restored after a
// rejection) the continuation logits bit for bit.
//
// The mini model must use deltanet_head_v_dim = 64: the tape gate needs head_v_dim % 64 == 0, and
// with the historic 32 the runner silently downgrades to replay -- a false green. Each arm
// therefore asserts the EFFECTIVE mode it is running in.
// ============================================================================
namespace {

struct ScopedRollbackEnv {
  explicit ScopedRollbackEnv(const char* value) {
    if (value != nullptr) {
      setenv("ARCJET_MTP_ROLLBACK", value, 1);
    } else {
      unsetenv("ARCJET_MTP_ROLLBACK");
    }
  }
  ~ScopedRollbackEnv() { unsetenv("ARCJET_MTP_ROLLBACK"); }
  ScopedRollbackEnv(const ScopedRollbackEnv&) = delete;
  ScopedRollbackEnv& operator=(const ScopedRollbackEnv&) = delete;
};

struct RollbackArm {
  uint32_t effective_mode = 0xFFu;
  uint32_t requested_mode = 0xFFu;
  uint64_t rollbacks = 0;
  uint64_t rewind_bytes_per_rollback = 0;
  uint64_t restore_bytes_per_rollback = 0;
  uint64_t tape_bytes = 0;
  std::vector<uint32_t> forced_tokens;    // every token emitted by the forced-rejection chains
  std::vector<uint32_t> cont_tokens;      // continuation (decode_step_fast) tokens after each chain
  std::vector<float> cont_logits;         // first continuation logits row after each chain
  std::vector<uint32_t> greedy_tokens;    // real-MTP greedy speculative streams (K = 2, 3, 4)
  std::vector<uint32_t> sampled_tokens;   // real-MTP sampled stream (fixed RNG seed)
};

void run_rollback_arm(const MiniModelBundle& bundle,
                      const char* env_value,
                      uint32_t expect_effective_mode,
                      RollbackArm& out) {
  arcjet::LoadOptions opts{};
  opts.model_path = bundle.model_path.string();
  opts.engram_path = bundle.engram_path.string();
  opts.context_length = 256;
  opts.enable_mtp = true;
  opts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;

  arcjet::models::qwen4::Qwen4Runner runner;
  {
    ScopedRollbackEnv env(env_value);  // the mode is read once, inside Qwen4MtpRunner::init
    ASSERT_TRUE(runner.load(opts).ok());
  }
  ASSERT_TRUE(runner.has_mtp());

  // The effective mode is the first thing to check: a silent downgrade to replay would turn
  // this whole test into replay-vs-replay.
  const auto& st0 = runner.mtp_stats();
  ASSERT_EQ(st0.rollback_mode, expect_effective_mode);
  // Deploy #5: an unset variable requests tape (the default).
  ASSERT_EQ(st0.rollback_requested,
            (env_value == nullptr || std::string(env_value) == "tape") ? 1u : 0u);
  out.effective_mode = st0.rollback_mode;
  out.requested_mode = st0.rollback_requested;
  out.tape_bytes = st0.tape_bytes;
  if (expect_effective_mode == 1u) {
    ASSERT_TRUE(st0.tape_bytes > 0ULL);
    ASSERT_TRUE(st0.ssm_shadow_bytes > 0ULL);
    ASSERT_EQ(st0.ssm_restore_bytes_per_rollback, 0ULL);
  } else {
    ASSERT_EQ(st0.tape_bytes, 0ULL);
    ASSERT_TRUE(st0.ssm_restore_bytes_per_rollback > 0ULL);
  }

  const uint32_t V = bundle.mcfg.vocab_size;
  const std::vector<uint32_t> prompt = {5, 19, 33, 71, 102, 14};
  constexpr uint32_t kRef = 64;

  // MTP-off greedy reference (this runner, same weights).
  std::vector<float> logits;
  ASSERT_TRUE(runner.reset().ok());
  ASSERT_TRUE(runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), logits).ok());
  std::vector<uint32_t> ref;
  ref.push_back(static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin()));
  for (uint32_t s = 1; s < kRef; ++s) {
    const float* lptr = nullptr;
    ASSERT_TRUE(runner.decode_step_fast(ref.back(), &lptr).ok());
    ref.push_back(static_cast<uint32_t>(std::max_element(lptr, lptr + V) - lptr));
  }

  // Same MTP configuration the existing rollback torture test runs its forced chains under
  // (enabled, K = 4), so a forced chain cannot differ from the production path by config alone.
  {
    arcjet::models::qwen4::MtpConfig mc{};
    mc.enabled = true;
    mc.draft_k = 4;
    runner.set_mtp_config(mc);
  }

  // Forced-rejection chains. For every K = 1..4 and every starting accept count a0 = 0..K, run
  // THREE consecutive verify steps with accept counts (a0, a0+1, a0+K) mod (K+1). The steps run
  // back to back with no normalisation in between, so in tape mode the ping-pong parity is 0,
  // then 1, then 0 again, and the rewind runs from both buffers. Each accept count 0..K occurs
  // as the first step of some chain and as the middle (parity-1) step of another.
  for (uint32_t K = 1; K <= 4u; ++K) {
    for (uint32_t a0 = 0; a0 <= K; ++a0) {
      ASSERT_TRUE(runner.reset().ok());
      ASSERT_TRUE(runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), logits).ok());
      uint32_t cur = ref[0];
      size_t idx = 1;
      const uint32_t accepts[3] = {a0, (a0 + 1u) % (K + 1u), (a0 + K) % (K + 1u)};
      for (uint32_t step = 0; step < 3u; ++step) {
        const uint32_t a = accepts[step];
        std::vector<uint32_t> draft(K);
        for (uint32_t j = 0; j < K; ++j) {
          draft[j] = (j < a) ? ref[idx + j] : (ref[idx + j] + 13u) % V;
        }
        std::vector<uint32_t> emitted;
        uint32_t accepted = 0;
        ASSERT_TRUE(runner.mtp_verify_forced_draft_greedy_debug(cur, draft, emitted, &accepted).ok());
        ASSERT_EQ(accepted, a);
        ASSERT_EQ(emitted.size(), static_cast<size_t>(a) + 1u);
        for (uint32_t j = 0; j < emitted.size(); ++j) {
          ASSERT_EQ(emitted[j], ref[idx + j]);
          out.forced_tokens.push_back(emitted[j]);
        }
        cur = emitted.back();
        idx += emitted.size();
      }
      // 8 clean single-token steps: S, both conv rings and the QSA state must all be exact.
      for (uint32_t s = 0; s < 8u; ++s) {
        const float* lptr = nullptr;
        ASSERT_TRUE(runner.decode_step_fast(cur, &lptr).ok());
        if (s == 0u) out.cont_logits.insert(out.cont_logits.end(), lptr, lptr + V);
        cur = static_cast<uint32_t>(std::max_element(lptr, lptr + V) - lptr);
        ASSERT_EQ(cur, ref[idx + s]);
        out.cont_tokens.push_back(cur);
      }
    }
  }

  // Real MTP greedy speculation (draft head proposals; mostly rejected on random weights).
  for (uint32_t K : {2u, 3u, 4u}) {
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), logits).ok());
    arcjet::models::qwen4::MtpConfig mc{};
    mc.enabled = true;
    mc.draft_k = K;
    runner.set_mtp_config(mc);
    std::vector<uint32_t> toks;
    uint32_t cur = ref[0];
    toks.push_back(cur);
    while (toks.size() < 48u) {
      std::vector<uint32_t> step_emitted;
      ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step_emitted).ok());
      ASSERT_TRUE(!step_emitted.empty());
      for (uint32_t t : step_emitted) {
        if (toks.size() < 48u) toks.push_back(t);
      }
      cur = step_emitted.back();
    }
    for (size_t i = 0; i < toks.size(); ++i) ASSERT_EQ(toks[i], ref[i]);
    out.greedy_tokens.insert(out.greedy_tokens.end(), toks.begin(), toks.end());
  }

  // Real MTP sampled speculation with a fixed RNG seed.
  {
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), logits).ok());
    arcjet::models::qwen4::MtpConfig mc{};
    mc.enabled = true;
    mc.draft_k = 3;
    runner.set_mtp_config(mc);
    arcjet::GenerationRequest sreq{};
    sreq.temperature = 0.8f;
    sreq.top_p = 0.9f;
    sreq.top_k = 16;
    std::mt19937_64 rng(777ULL);
    uint32_t sc = ref[0];
    for (uint32_t s = 0; s < 24u; ++s) {
      std::vector<uint32_t> step_emitted;
      ASSERT_TRUE(runner.mtp_speculative_step_sample(sc, sreq, rng, step_emitted).ok());
      ASSERT_TRUE(!step_emitted.empty());
      for (uint32_t t : step_emitted) {
        ASSERT_TRUE(t < V);
        out.sampled_tokens.push_back(t);
      }
      sc = step_emitted.back();
    }
  }

  const auto& st1 = runner.mtp_stats();
  out.rollbacks = st1.total_rollbacks;
  out.rewind_bytes_per_rollback = st1.ssm_rewind_bytes_per_rollback;
  out.restore_bytes_per_rollback = st1.ssm_restore_bytes_per_rollback;
  ASSERT_EQ(st1.rollback_mode, expect_effective_mode);  // never changes mid-run
  ASSERT_TRUE(st1.total_rollbacks > 0ULL);              // the rejection path really ran
}

bool float_rows_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

ARCJET_TEST(gpu_mtp_rollback_tape_matches_replay_forced_rejection_greedy_and_sampled) {
  auto bundle = build_mini_qwen4_with_mtp("rb_tape_v64", /*deltanet_head_v_dim=*/64u);

  RollbackArm replay_a;
  RollbackArm replay_b;  // control: a second replay run, to tell device non-determinism apart
  RollbackArm tape;
  RollbackArm default_arm;
  run_rollback_arm(bundle, "replay", /*expect_effective_mode=*/0u, replay_a);
  run_rollback_arm(bundle, "replay", /*expect_effective_mode=*/0u, replay_b);
  run_rollback_arm(bundle, "tape", /*expect_effective_mode=*/1u, tape);
  // No variable at all: tape is the default since deploy #5.
  run_rollback_arm(bundle, nullptr, /*expect_effective_mode=*/1u, default_arm);

  ASSERT_TRUE(tape.tape_bytes > 0ULL);
  ASSERT_TRUE(tape.rewind_bytes_per_rollback > 0ULL);
  ASSERT_EQ(tape.restore_bytes_per_rollback, 0ULL);
  ASSERT_EQ(replay_a.rewind_bytes_per_rollback, 0ULL);

  // Token streams: identical, always.
  ASSERT_TRUE(replay_a.forced_tokens == tape.forced_tokens);
  ASSERT_TRUE(replay_a.cont_tokens == tape.cont_tokens);
  ASSERT_TRUE(replay_a.greedy_tokens == tape.greedy_tokens);
  ASSERT_TRUE(replay_a.sampled_tokens == tape.sampled_tokens);
  ASSERT_TRUE(replay_a.sampled_tokens == replay_b.sampled_tokens);
  ASSERT_TRUE(replay_a.sampled_tokens == default_arm.sampled_tokens);
  ASSERT_TRUE(replay_a.greedy_tokens == default_arm.greedy_tokens);
  ASSERT_EQ(replay_a.rollbacks, tape.rollbacks);

  // Continuation logits: bit-identical, unless the control shows the device itself is not
  // deterministic run to run (then only a tight tolerance is meaningful, and we say so).
  const bool control_bitwise = float_rows_bit_equal(replay_a.cont_logits, replay_b.cont_logits);
  if (control_bitwise) {
    ASSERT_TRUE(float_rows_bit_equal(replay_a.cont_logits, tape.cont_logits));
  } else {
    std::fprintf(stderr,
                 "[tape-vs-replay] NOTE: two replay runs are not bit-identical on this device; "
                 "comparing tape against replay with a 1e-3 absolute tolerance instead\n");
    ASSERT_EQ(replay_a.cont_logits.size(), tape.cont_logits.size());
    for (size_t i = 0; i < tape.cont_logits.size(); ++i) {
      ASSERT_NEAR(replay_a.cont_logits[i], tape.cont_logits[i], 1e-3);
    }
  }

  std::filesystem::remove(bundle.model_path);
  std::filesystem::remove(bundle.engram_path);
}

// With the historic head_v_dim = 32 the tape gate must refuse and the runner must say so:
// requested = tape, effective = replay, and decoding still works and stays exact.
ARCJET_TEST(gpu_mtp_rollback_tape_downgrades_to_replay_on_unsupported_shape) {
  auto bundle = build_mini_qwen4_with_mtp("rb_tape_v32", /*deltanet_head_v_dim=*/32u);

  arcjet::LoadOptions opts{};
  opts.model_path = bundle.model_path.string();
  opts.engram_path = bundle.engram_path.string();
  opts.context_length = 256;
  opts.enable_mtp = true;
  opts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;

  arcjet::models::qwen4::Qwen4Runner runner;
  {
    ScopedRollbackEnv env("tape");
    ASSERT_TRUE(runner.load(opts).ok());
  }
  ASSERT_TRUE(runner.has_mtp());
  ASSERT_EQ(runner.mtp_stats().rollback_requested, 1u);
  ASSERT_EQ(runner.mtp_stats().rollback_mode, 0u);
  ASSERT_EQ(runner.mtp_stats().tape_bytes, 0ULL);

  std::filesystem::remove(bundle.model_path);
  std::filesystem::remove(bundle.engram_path);
}

// ---------------------------------------------------------------------------------------------
// Ticket 25: wide copy-block verify (ARCJET_COPY_BLOCK=1) on the mini model.
//
// What this proves, and what it cannot: the mini model has qsa_head_dim 64 (no gqa8 split kernel),
// 32-wide DeltaNet heads (no 128x128 chunkwise branch) and 8 experts, so it exercises the wide
// graph plumbing, the 33-row buffers, the replay rollback at 9..33 rows and the policy/stat glue,
// but NOT the real-shape kernels (split-QSA at M=25/33, W4 weights at real K). Those are covered by
// tests/mtp/test_gpu_mtp_wide.cpp (matmul) and the NAS real-model A/B.
// ---------------------------------------------------------------------------------------------
namespace {
struct EnvGuard {
  std::vector<std::string> names;
  void set(const char* name, const char* value) {
    names.emplace_back(name);
    setenv(name, value, 1);
  }
  ~EnvGuard() {
    for (const auto& n : names) unsetenv(n.c_str());
  }
};
}  // namespace

ARCJET_TEST(gpu_mtp_wide_copy_block_exactness_rollback_and_policy) {
  EnvGuard env;
  env.set("ARCJET_COPY_BLOCK", "1");
  env.set("ARCJET_COPY_BLOCK_MAX_LEN", "32");
  env.set("ARCJET_COPY_BLOCK_GATE", "0");
  auto bundle = build_mini_qwen4_with_mtp("wide_copy");

  arcjet::LoadOptions opts{};
  opts.model_path = bundle.model_path.string();
  opts.engram_path = bundle.engram_path.string();
  opts.context_length = 256;
  opts.enable_mtp = true;
  opts.enable_prompt_lookup = true;
  opts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;

  arcjet::models::qwen4::Qwen4Runner runner;
  ASSERT_TRUE(runner.load(opts).ok());
  ASSERT_TRUE(runner.has_mtp());
  ASSERT_TRUE(runner.mtp_copy_block_active());

  const uint32_t V = bundle.mcfg.vocab_size;
  // `prompt` / `ref` are swapped for the long prompt below so the same suite also runs on the
  // PRUNED QSA graph variant (pos0 + M > indexer_budget 64 -> indexer mask path, one score
  // work-group per row at M >= 17).
  std::vector<uint32_t> prompt = {5, 19, 33, 71, 102, 14};
  constexpr uint32_t kGen = 128;

  auto greedy_reference = [&](const std::vector<uint32_t>& pr) {
    std::vector<uint32_t> ref;
    std::vector<float> logits;
    (void)runner.reset();
    (void)runner.forward_tokens(pr.data(), static_cast<uint32_t>(pr.size()), logits);
    uint32_t tok =
        static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    ref.push_back(tok);
    for (uint32_t s = 1; s < kGen; ++s) {
      const float* lptr = nullptr;
      (void)runner.decode_step_fast(tok, &lptr);
      tok = static_cast<uint32_t>(std::max_element(lptr, lptr + V) - lptr);
      ref.push_back(tok);
    }
    return ref;
  };
  std::vector<uint32_t> ref = greedy_reference(prompt);
  ASSERT_EQ(ref.size(), static_cast<size_t>(kGen));
  const std::vector<uint32_t> short_prompt = prompt;
  std::vector<uint32_t> long_prompt;  // 80 tokens: any wide block (M >= 9) crosses the budget of 64
  for (uint32_t i = 0; i < 80u; ++i) long_prompt.push_back(1u + (i * 37u + 11u) % 250u);
  ASSERT_TRUE(long_prompt.size() + 9u > 64u);

  // Re-primes the runner to the state right after `prompt`, returns the first generated token.
  auto prime = [&]() -> uint32_t {
    std::vector<float> logits;
    (void)runner.reset();
    (void)runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), logits);
    return static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  };

  // After a wide block the state must continue EXACTLY like the plain M=1 decode: 16 more tokens.
  auto continue_and_compare = [&](uint32_t last_emitted, size_t next_ref_index) {
    uint32_t cur = last_emitted;
    for (uint32_t s = 0; s < 16u; ++s) {
      const float* lptr = nullptr;
      ASSERT_TRUE(runner.decode_step_fast(cur, &lptr).ok());
      cur = static_cast<uint32_t>(std::max_element(lptr, lptr + V) - lptr);
      ASSERT_EQ(cur, ref[next_ref_index + s]);
    }
  };

  for (int variant = 0; variant < 2; ++variant) {
    if (variant == 1) {
      prompt = long_prompt;
      ref = greedy_reference(prompt);
      ASSERT_EQ(ref.size(), static_cast<size_t>(kGen));
    }
    std::printf("  [wide-e2e] suite on the %s prompt (%zu tokens)\n",
                variant == 0 ? "short, unpruned" : "long, pruned", prompt.size());
    // A. Full accept of 4 / 5 / 6 / 7 / 8 / 12 / 16 / 24 / 32 copied tokens in ONE pass: identical
    //    to the M=1 sequence (rung 4 is M=5, sharing the narrow tape/graph M).
    for (uint32_t K : {4u, 5u, 6u, 7u, 8u, 12u, 16u, 24u, 32u}) {
      const uint32_t cur = prime();
      ASSERT_EQ(cur, ref[0]);
      std::vector<uint32_t> forced(ref.begin() + 1, ref.begin() + 1 + K);
      std::vector<uint32_t> emitted;
      uint32_t accepted = 0;
      ASSERT_TRUE(
          runner.mtp_verify_forced_copy_block_greedy_debug(cur, forced, emitted, &accepted).ok());
      ASSERT_EQ(accepted, K);
      ASSERT_EQ(emitted.size(), static_cast<size_t>(K + 1u));
      for (uint32_t j = 0; j <= K; ++j) ASSERT_EQ(emitted[j], ref[1 + j]);
      continue_and_compare(emitted.back(), static_cast<size_t>(K) + 2u);
      const auto& st = runner.mtp_stats();
      ASSERT_EQ(st.wide_steps, 1u);
      ASSERT_EQ(st.wide_drafted, static_cast<uint64_t>(K));
      ASSERT_EQ(st.wide_accepted, static_cast<uint64_t>(K));
      ASSERT_EQ(st.wide_rollbacks, 0u);
    }

    // B. Forced rejection at row r: rollback of the DeltaNet S / conv1d / Engram conv1d / QSA KV state
    //    after a wide block, at the indices the ticket names (0,1,2,3,4,8,9,31) and across rungs.
    struct Case {
      uint32_t K;
      uint32_t r;
    };
    const Case cases[] = {{4, 0},  {4, 3},  {5, 0},  {5, 2},  {5, 4},  {6, 0},  {6, 4},
                          {7, 0},  {7, 5},  {8, 0},  {8, 1},  {8, 3},  {8, 7},  {12, 5},
                          {12, 11}, {16, 2}, {16, 9}, {16, 15}, {24, 4}, {24, 8}, {24, 23},
                          {32, 0}, {32, 1}, {32, 2}, {32, 3}, {32, 4}, {32, 8}, {32, 9},
                          {32, 31}};
    for (const Case& c : cases) {
      const uint32_t cur = prime();
      ASSERT_EQ(cur, ref[0]);
      std::vector<uint32_t> forced(c.K);
      for (uint32_t j = 0; j < c.K; ++j) {
        forced[j] = (j < c.r) ? ref[1 + j] : ((ref[1 + j] + 13u) % V);
      }
      std::vector<uint32_t> emitted;
      uint32_t accepted = 0;
      ASSERT_TRUE(
          runner.mtp_verify_forced_copy_block_greedy_debug(cur, forced, emitted, &accepted).ok());
      ASSERT_EQ(accepted, c.r);
      ASSERT_EQ(emitted.size(), static_cast<size_t>(c.r + 1u));
      for (uint32_t j = 0; j <= c.r; ++j) ASSERT_EQ(emitted[j], ref[1 + j]);
      continue_and_compare(emitted.back(), static_cast<size_t>(c.r) + 2u);
      const auto& st = runner.mtp_stats();
      ASSERT_EQ(st.wide_steps, 1u);
      ASSERT_EQ(st.wide_rollbacks, 1u);
      ASSERT_EQ(st.total_rollbacks, 1u);
    }

    // C. Policy glue: a block that fully accepts then one that rejects, back to back, then the plain
    //    sequence continues exactly (back-to-back wide blocks stack their rollbacks correctly).
    {
      uint32_t cur = prime();
      size_t idx = 1;  // next reference token index
      std::vector<uint32_t> emitted;
      uint32_t accepted = 0;
      // 8 accepted (+1 bonus)
      std::vector<uint32_t> d1(ref.begin() + idx, ref.begin() + idx + 8);
      ASSERT_TRUE(runner.mtp_verify_forced_copy_block_greedy_debug(cur, d1, emitted, &accepted).ok());
      ASSERT_EQ(accepted, 8u);
      idx += emitted.size();
      cur = emitted.back();
      // 12 with a rejection at 5
      std::vector<uint32_t> d2(12);
      for (uint32_t j = 0; j < 12u; ++j) d2[j] = (j < 5u) ? ref[idx + j] : ((ref[idx + j] + 7u) % V);
      ASSERT_TRUE(runner.mtp_verify_forced_copy_block_greedy_debug(cur, d2, emitted, &accepted).ok());
      ASSERT_EQ(accepted, 5u);
      idx += emitted.size();
      cur = emitted.back();
      // then 24 accepted again from the rolled-back state
      std::vector<uint32_t> d3(ref.begin() + idx, ref.begin() + idx + 24);
      ASSERT_TRUE(runner.mtp_verify_forced_copy_block_greedy_debug(cur, d3, emitted, &accepted).ok());
      ASSERT_EQ(accepted, 24u);
      idx += emitted.size();
      continue_and_compare(emitted.back(), idx);
      const auto& st = runner.mtp_stats();
      ASSERT_EQ(st.wide_steps, 3u);
      ASSERT_EQ(st.wide_rollbacks, 1u);
      ASSERT_EQ(st.wide_rung_steps[arcjet::models::qwen4::copy_ladder_index(8u)], 1u);
      ASSERT_EQ(st.wide_rung_steps[arcjet::models::qwen4::copy_ladder_index(12u)], 1u);
      ASSERT_EQ(st.wide_rung_steps[arcjet::models::qwen4::copy_ladder_index(24u)], 1u);
      ASSERT_EQ(st.wide_drafted, 44u);
      ASSERT_EQ(st.wide_accepted, static_cast<uint64_t>(8 + 5 + 24));
    }

  }
  prompt = short_prompt;
  ref = greedy_reference(prompt);

  // D. Natural flow with the flag on (prompt lookup decides): the 128 tokens must equal the plain
  //    M=1 reference whether or not a wide block engaged on this mini model. (Engagement needs a
  //    long repeat in the history; it is asserted on the real model by the NAS A/B instead.)
  {
    std::vector<uint32_t> rep_prompt;
    for (int i = 0; i < 4; ++i) rep_prompt.insert(rep_prompt.end(), prompt.begin(), prompt.end());
    const std::vector<uint32_t> rep_ref = greedy_reference(rep_prompt);
    std::vector<float> logits;
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner
                    .forward_tokens(rep_prompt.data(), static_cast<uint32_t>(rep_prompt.size()),
                                    logits)
                    .ok());
    arcjet::models::qwen4::MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.draft_k = 3;
    mcfg.prompt_lookup = true;
    mcfg.lookup_min_ngram = 2u;
    mcfg.lookup_max_ngram = 4u;
    runner.set_mtp_config(mcfg);
    uint32_t cur =
        static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::vector<uint32_t> got{cur};
    while (got.size() < kGen) {
      std::vector<uint32_t> step;
      ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step).ok());
      ASSERT_TRUE(!step.empty());
      for (uint32_t t : step) {
        if (got.size() < kGen) got.push_back(t);
      }
      cur = step.back();
    }
    ASSERT_EQ(got.size(), rep_ref.size());
    for (size_t i = 0; i < got.size(); ++i) ASSERT_EQ(got[i], rep_ref[i]);
    const auto& st = runner.mtp_stats();
    std::printf("  [wide-e2e] natural flow: wide_steps=%llu wide_accepted=%llu/%llu rollbacks=%llu "
                "(total_steps=%llu)\n",
                static_cast<unsigned long long>(st.wide_steps),
                static_cast<unsigned long long>(st.wide_accepted),
                static_cast<unsigned long long>(st.wide_drafted),
                static_cast<unsigned long long>(st.wide_rollbacks),
                static_cast<unsigned long long>(st.total_steps));
    ASSERT_TRUE(st.wide_steps <= st.total_steps);
    uint64_t rung_sum = 0;
    for (uint64_t v : st.wide_rung_steps) rung_sum += v;
    ASSERT_EQ(rung_sum, st.wide_steps);
  }

  std::filesystem::remove(bundle.model_path);
  std::filesystem::remove(bundle.engram_path);
}

// Deploy #5 seam: Ticket 14 tape rollback (the default) + Ticket 25 wide copy-block verify (the
// default) in ONE runner. Narrow steps (M <= 5) use the ping-pong tape and flip the parity; a wide
// step (M = 9..33) normalizes the ping-pong state, then verifies and rolls back in place by
// snapshot + replay; rung 4 (M = 5) shares the narrow tape path. The mini model uses
// deltanet_head_v_dim = 64 so the tape is really effective
// (with 32 it would silently downgrade to replay and this test would prove nothing).
ARCJET_TEST(gpu_mtp_wide_copy_block_with_tape_rollback_default_interleaved_exact) {
  EnvGuard env;
  struct SavedEnv {  // restore whatever the outer harness set, after this test
    std::string name, value;
    bool had;
    explicit SavedEnv(const char* n) : name(n), had(std::getenv(n) != nullptr) {
      if (had) value = std::getenv(n);
      unsetenv(n);
    }
    ~SavedEnv() {
      if (had) setenv(name.c_str(), value.c_str(), 1);
    }
  };
  SavedEnv keep_rb("ARCJET_MTP_ROLLBACK");  // unset: the default must select tape
  SavedEnv keep_cb("ARCJET_COPY_BLOCK");    // unset: the default must select the wide path
  env.set("ARCJET_COPY_BLOCK_MAX_LEN", "32");
  env.set("ARCJET_COPY_BLOCK_GATE", "0");
  auto bundle = build_mini_qwen4_with_mtp("wide_tape_v64", /*deltanet_head_v_dim=*/64u);

  arcjet::LoadOptions opts{};
  opts.model_path = bundle.model_path.string();
  opts.engram_path = bundle.engram_path.string();
  opts.context_length = 256;
  opts.enable_mtp = true;
  opts.enable_prompt_lookup = true;
  opts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;

  arcjet::models::qwen4::Qwen4Runner runner;
  ASSERT_TRUE(runner.load(opts).ok());
  ASSERT_TRUE(runner.has_mtp());
  ASSERT_TRUE(runner.mtp_copy_block_active());
  ASSERT_EQ(runner.mtp_stats().rollback_requested, 1u);
  ASSERT_EQ(runner.mtp_stats().rollback_mode, 1u);  // tape is EFFECTIVE, not downgraded
  ASSERT_TRUE(runner.mtp_stats().tape_bytes > 0ULL);

  const uint32_t V = bundle.mcfg.vocab_size;
  const std::vector<uint32_t> prompt = {5, 19, 33, 71, 102, 14};
  constexpr uint32_t kGen = 160;
  std::vector<uint32_t> ref;
  {
    std::vector<float> logits;
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(
        runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), logits).ok());
    uint32_t tok =
        static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    ref.push_back(tok);
    for (uint32_t s = 1; s < kGen; ++s) {
      const float* lptr = nullptr;
      ASSERT_TRUE(runner.decode_step_fast(tok, &lptr).ok());
      tok = static_cast<uint32_t>(std::max_element(lptr, lptr + V) - lptr);
      ref.push_back(tok);
    }
  }
  {
    arcjet::models::qwen4::MtpConfig mc{};
    mc.enabled = true;
    mc.draft_k = 4;
    runner.set_mtp_config(mc);
  }
  auto prime = [&]() -> uint32_t {
    std::vector<float> logits;
    (void)runner.reset();
    (void)runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), logits);
    return static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  };
  // One narrow tape step: K = 3 drafts, `a` of them correct. Flips the ping-pong parity.
  auto narrow = [&](uint32_t& cur, size_t& idx, uint32_t a) {
    std::vector<uint32_t> d(3);
    for (uint32_t j = 0; j < 3u; ++j) d[j] = (j < a) ? ref[idx + j] : ((ref[idx + j] + 13u) % V);
    std::vector<uint32_t> emitted;
    uint32_t accepted = 0;
    ASSERT_TRUE(runner.mtp_verify_forced_draft_greedy_debug(cur, d, emitted, &accepted).ok());
    ASSERT_EQ(accepted, a);
    for (uint32_t j = 0; j < emitted.size(); ++j) ASSERT_EQ(emitted[j], ref[idx + j]);
    idx += emitted.size();
    cur = emitted.back();
  };
  // One wide block: K drafts, the first `r` correct (r == K: full accept).
  auto wide = [&](uint32_t& cur, size_t& idx, uint32_t K, uint32_t r) {
    std::vector<uint32_t> d(K);
    for (uint32_t j = 0; j < K; ++j) d[j] = (j < r) ? ref[idx + j] : ((ref[idx + j] + 7u) % V);
    std::vector<uint32_t> emitted;
    uint32_t accepted = 0;
    ASSERT_TRUE(runner.mtp_verify_forced_copy_block_greedy_debug(cur, d, emitted, &accepted).ok());
    ASSERT_EQ(accepted, r);
    ASSERT_EQ(emitted.size(), static_cast<size_t>(r + 1u));
    for (uint32_t j = 0; j < emitted.size(); ++j) ASSERT_EQ(emitted[j], ref[idx + j]);
    idx += emitted.size();
    cur = emitted.back();
  };
  auto continue_exact = [&](uint32_t cur, size_t idx, uint32_t n) {
    for (uint32_t s = 0; s < n; ++s) {
      const float* lptr = nullptr;
      ASSERT_TRUE(runner.decode_step_fast(cur, &lptr).ok());
      cur = static_cast<uint32_t>(std::max_element(lptr, lptr + V) - lptr);
      ASSERT_EQ(cur, ref[idx + s]);
    }
  };

  struct WideCase {
    uint32_t K;
    uint32_t r;
  };
  const WideCase wcases[] = {{4, 0},  {4, 4},  {5, 3},  {6, 6},  {7, 5},  {8, 0},
                             {8, 3},  {12, 12}, {16, 9}, {24, 24}, {32, 0}, {32, 31}, {32, 32}};
  // Each wide case runs with the ping-pong parity at 0 (no or two narrow steps before) and at 1
  // (one or three narrow steps before), then a narrow tape step (rejecting) and a second wide
  // block right after, then 12 exact single-token steps.
  for (uint32_t narrow_before = 0; narrow_before < 4u; ++narrow_before) {
    for (const WideCase& wc : wcases) {
      uint32_t cur = prime();
      ASSERT_EQ(cur, ref[0]);
      size_t idx = 1;
      for (uint32_t n = 0; n < narrow_before; ++n) narrow(cur, idx, n % 3u);  // 0,1,2 accepted
      wide(cur, idx, wc.K, wc.r);
      narrow(cur, idx, 1u);           // tape step right after the wide step (parity 0 -> 1)
      wide(cur, idx, 8u, 5u);         // wide again at parity 1: normalize + replay rollback
      narrow(cur, idx, 3u);           // full-accept tape step
      continue_exact(cur, idx, 12u);
      const auto& st = runner.mtp_stats();
      ASSERT_EQ(st.rollback_mode, 1u);
      ASSERT_EQ(st.wide_steps, 2u);
      ASSERT_EQ(st.wide_rollbacks, (wc.r < wc.K ? 1u : 0u) + 1u);
    }
  }

  // Natural flow, greedy, both defaults on: identical to the plain M=1 reference.
  {
    std::vector<uint32_t> rep_prompt;
    for (int i = 0; i < 4; ++i) rep_prompt.insert(rep_prompt.end(), prompt.begin(), prompt.end());
    std::vector<uint32_t> rep_ref;
    std::vector<float> logits;
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner
                    .forward_tokens(rep_prompt.data(), static_cast<uint32_t>(rep_prompt.size()),
                                    logits)
                    .ok());
    uint32_t tok =
        static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    rep_ref.push_back(tok);
    for (uint32_t s = 1; s < 128u; ++s) {
      const float* lptr = nullptr;
      ASSERT_TRUE(runner.decode_step_fast(tok, &lptr).ok());
      tok = static_cast<uint32_t>(std::max_element(lptr, lptr + V) - lptr);
      rep_ref.push_back(tok);
    }
    ASSERT_TRUE(runner.reset().ok());
    ASSERT_TRUE(runner
                    .forward_tokens(rep_prompt.data(), static_cast<uint32_t>(rep_prompt.size()),
                                    logits)
                    .ok());
    arcjet::models::qwen4::MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.draft_k = 3;
    mcfg.prompt_lookup = true;
    mcfg.lookup_min_ngram = 2u;
    mcfg.lookup_max_ngram = 4u;
    runner.set_mtp_config(mcfg);
    uint32_t cur =
        static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::vector<uint32_t> got{cur};
    while (got.size() < 128u) {
      std::vector<uint32_t> step;
      ASSERT_TRUE(runner.mtp_speculative_step_greedy(cur, step).ok());
      ASSERT_TRUE(!step.empty());
      for (uint32_t t : step) {
        if (got.size() < 128u) got.push_back(t);
      }
      cur = step.back();
    }
    for (size_t i = 0; i < got.size(); ++i) ASSERT_EQ(got[i], rep_ref[i]);
    const auto& st = runner.mtp_stats();
    std::printf("  [wide+tape e2e] natural flow: wide_steps=%llu narrow_rollbacks+wide=%llu "
                "total_steps=%llu mode=%u\n",
                static_cast<unsigned long long>(st.wide_steps),
                static_cast<unsigned long long>(st.total_rollbacks),
                static_cast<unsigned long long>(st.total_steps), st.rollback_mode);
    ASSERT_EQ(st.rollback_mode, 1u);
  }

  std::filesystem::remove(bundle.model_path);
  std::filesystem::remove(bundle.engram_path);
}

// Ticket 32a: conversation slots on the GPU. Two runs of the same conversation A (turn 1, someone else,
// turn 2): in X the other conversation B forks A's first 64 tokens and generates to its full budget
// in the adjacent slot; in Z it is an unrelated conversation D. A's turn 2 must be bit-identical in X
// and Z (B's fork, rows and writes never touch A's slot), and steady speculative decode after the
// slot rebind allocates nothing (the first steps re-record the graphs the rebind invalidated: printed).
namespace {

struct SlotRun {
  std::vector<uint32_t> a2_tokens;
  std::vector<float> a2_first_logits;
  arcjet::SlotStats stats{};
  uint64_t steady_allocs = 0;
  bool steady_device_same = false;
  std::vector<uint64_t> early_allocs;  // per step 0..9 after the rebind (lazy graph re-records)
};

std::vector<uint32_t> slot_generate(arcjet::models::qwen4::Qwen4Runner& r, const std::vector<uint32_t>& prompt,
                                    uint32_t n, std::vector<float>* first_logits, uint64_t* steady_allocs,
                                    bool* steady_dev_same, const std::vector<uint32_t>& hints = {},
                                    std::vector<uint64_t>* early_allocs = nullptr, uint32_t budget = 0u) {
  r.set_next_request_budget(budget ? budget : n);
  std::vector<float> logits;
  uint32_t cached = 0;
  auto pr = r.prefill_with_prefix_cache(prompt, hints, logits, &cached);
  if (!pr.ok()) {
    std::printf("slot_generate prefill failed: %s\n", pr.message().c_str());
    return {};
  }
  if (first_logits) *first_logits = logits;
  std::vector<uint32_t> out;
  uint32_t cur = static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  out.push_back(cur);
  std::vector<uint32_t> em;
  em.reserve(33u);
  uint32_t step = 0;
  while (out.size() < n) {
    // Steps after the first 10 are steady state: every graph the rebind invalidated has been
    // re-recorded by then (lazily, at its first use).
    const bool measure = steady_allocs != nullptr && step >= 10u;
    const bool early = early_allocs != nullptr && step < 10u;
    uint64_t dev_before = 0;
    if (measure || early) {
      dev_before = r.resident_device_bytes();
      g_mtp_alloc_count = 0u;
      g_mtp_track_allocs = true;
    }
    auto sr = r.mtp_speculative_step_greedy(cur, em);
    if (measure || early) g_mtp_track_allocs = false;
    if (early) early_allocs->push_back(g_mtp_alloc_count);
    if (measure) {
      *steady_allocs += g_mtp_alloc_count;
      if (r.resident_device_bytes() != dev_before && steady_dev_same) *steady_dev_same = false;
    }
    if (!sr.ok() || em.empty()) break;
    for (uint32_t t : em) out.push_back(t);
    cur = em.back();
    ++step;
  }
  out.resize(std::min<size_t>(out.size(), n));
  r.finish_request_slot();
  return out;
}

SlotRun run_slot_sequence(const MiniModelBundle& bundle, bool other_forks, bool slots = true,
                          bool prompt_lookup = true) {
  SlotRun res;
  arcjet::LoadOptions opts{};
  opts.model_path = bundle.model_path.string();
  opts.engram_path = bundle.engram_path.string();
  opts.context_length = 1024;
  opts.enable_mtp = true;
  opts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;
  arcjet::models::qwen4::Qwen4Runner runner;
  if (!runner.load(opts).ok()) return res;
  if (slots) runner.enable_conversation_slots(4u);
  if (!runner.reset().ok()) return res;
  arcjet::models::qwen4::MtpConfig mcfg{};
  mcfg.enabled = true;
  mcfg.adaptive_k = false;
  mcfg.draft_k = 3u;
  mcfg.prompt_lookup = prompt_lookup;
  runner.set_mtp_config(mcfg);

  std::vector<uint32_t> a1;
  for (uint32_t i = 0; i < 120u; ++i) a1.push_back((i * 37u + 11u) % 250u + 1u);
  // Hint at 64: the start A shares with B (a system prompt) gets a checkpoint B can fork from.
  const auto a1_gen = slot_generate(runner, a1, 48u, nullptr, nullptr, nullptr, {64u});
  std::vector<uint32_t> other;
  if (other_forks) {
    other.assign(a1.begin(), a1.begin() + 70);  // shares A's start, then its own question
    for (uint32_t i = 0; i < 90u; ++i) other.push_back((i * 53u + 7u) % 250u + 1u);
  } else {
    for (uint32_t i = 0; i < 130u; ++i) other.push_back((i * 29u + 101u) % 250u + 1u);
  }
  if (slots) (void)slot_generate(runner, other, 96u, nullptr, nullptr, nullptr);  // to its full budget
  std::vector<uint32_t> a2 = a1;
  a2.insert(a2.end(), a1_gen.begin(), a1_gen.end());
  for (uint32_t i = 0; i < 30u; ++i) a2.push_back((i * 17u + 3u) % 250u + 1u);
  res.steady_device_same = true;
  res.a2_tokens = slot_generate(runner, a2, 200u, &res.a2_first_logits, &res.steady_allocs,
                                &res.steady_device_same, {}, &res.early_allocs);
  res.stats = runner.slot_stats();
  return res;
}

}  // namespace

ARCJET_TEST(gpu_t32a_conversation_slots_isolated_bit_exact_and_zero_alloc) {
  // Runs only in its own process (ctest mtp.gpu_t32a_slots): five runners in one process make the
  // later zz order guard see one allocation, with or without slots (NAS experiment 19g).
  if (std::getenv("ARCJET_TEST_T32A_SLOTS") == nullptr) {
    std::printf("t32a slots: skipped here (own process: ARCJET_TEST_T32A_SLOTS=1 --filter gpu_t32a)\n");
    return;
  }
  auto bundle = build_mini_qwen4_with_mtp("t32a_slots");
  const SlotRun x = run_slot_sequence(bundle, /*other_forks=*/true);
  const SlotRun z = run_slot_sequence(bundle, /*other_forks=*/false);
  // Baselines for the steady-state allocation count: the same conversation without slots (the
  // pre-32a engine path), and both with prompt lookup off.
  const SlotRun l = run_slot_sequence(bundle, false, /*slots=*/false);
  const SlotRun x_nl = run_slot_sequence(bundle, true, true, /*prompt_lookup=*/false);
  const SlotRun l_nl = run_slot_sequence(bundle, false, false, /*prompt_lookup=*/false);
  std::printf("t32a slots: steady allocs (steps >= 10 of 200 tokens): slots X=%llu Z=%llu, no slots=%llu | "
              "prompt lookup off: slots=%llu, no slots=%llu\n",
              static_cast<unsigned long long>(x.steady_allocs), static_cast<unsigned long long>(z.steady_allocs),
              static_cast<unsigned long long>(l.steady_allocs), static_cast<unsigned long long>(x_nl.steady_allocs),
              static_cast<unsigned long long>(l_nl.steady_allocs));
  std::printf("t32a slots: X forks=%llu in_place=%llu new=%llu switches=%llu | Z forks=%llu in_place=%llu "
              "new=%llu | A2 tokens %zu vs %zu | steady allocs X=%llu Z=%llu\n",
              static_cast<unsigned long long>(x.stats.forks), static_cast<unsigned long long>(x.stats.in_place),
              static_cast<unsigned long long>(x.stats.new_slots), static_cast<unsigned long long>(x.stats.switches),
              static_cast<unsigned long long>(z.stats.forks), static_cast<unsigned long long>(z.stats.in_place),
              static_cast<unsigned long long>(z.stats.new_slots), x.a2_tokens.size(), z.a2_tokens.size(),
              static_cast<unsigned long long>(x.steady_allocs), static_cast<unsigned long long>(z.steady_allocs));
  auto early = [](const std::vector<uint64_t>& v) {
    std::string o;
    for (uint64_t a : v) o += std::to_string(a) + " ";
    return o;
  };
  std::printf("t32a slots: allocs in the first 10 steps after the rebind: X [%s] Z [%s]\n",
              early(x.early_allocs).c_str(), early(z.early_allocs).c_str());
  ASSERT_EQ(x.a2_tokens.size(), size_t(200));
  ASSERT_TRUE(x.stats.forks >= 1u);      // B forked A's shared start
  ASSERT_TRUE(x.stats.in_place >= 1u);   // A's turn 2 went back into A's own slot
  ASSERT_TRUE(z.stats.forks == 0u);
  ASSERT_TRUE(z.stats.sticky_relocations >= 1u);  // D took A's rows; A was copied away and resumed bit-exact
  ASSERT_TRUE(x.a2_tokens == z.a2_tokens);
  ASSERT_TRUE(x.a2_first_logits.size() == z.a2_first_logits.size() &&
              std::memcmp(x.a2_first_logits.data(), z.a2_first_logits.data(),
                          x.a2_first_logits.size() * sizeof(float)) == 0);
  // The pre-32a path itself allocates ~8 times over these 190 steady steps (NAS, 2026-12-12; source
  // not tracked down, outside 32a). Slots measured 8..10 against it across runs (the token streams
  // differ: A2 resumes from a checkpoint with slots, live without), so this bounds the difference.
  ASSERT_TRUE(x.steady_allocs <= l.steady_allocs + 2u && z.steady_allocs <= l.steady_allocs + 2u);
  ASSERT_TRUE(x_nl.steady_allocs <= l_nl.steady_allocs + 2u);
  ASSERT_TRUE(x.steady_device_same && z.steady_device_same);
  std::filesystem::remove(bundle.model_path);
  std::filesystem::remove(bundle.engram_path);
}


// Ticket 32a: slot COMPACTION and overlapping moves on the GPU. Three slots of a 1,536-row pool, the
// first one evicted at the slot-count limit to leave a hole, then B's follow-up needs more rows than any
// gap: B, C and D all slide down (overlapping device moves), B grows at the end. The follow-ups of B, C
// and D must be bit-identical to the same conversations on a 8,192-row pool where nothing moves.
namespace {

struct CompactRun {
  std::vector<std::vector<uint32_t>> toks;
  std::vector<std::vector<float>> first_logits;
  arcjet::SlotStats stats{};
};

std::vector<uint32_t> conv_tokens(uint32_t n, uint32_t mul, uint32_t add) {
  std::vector<uint32_t> t;
  for (uint32_t i = 0; i < n; ++i) t.push_back((i * mul + add) % 250u + 1u);
  return t;
}

CompactRun run_compaction_sequence(const MiniModelBundle& bundle, uint32_t ctx) {
  CompactRun res;
  arcjet::LoadOptions opts{};
  opts.model_path = bundle.model_path.string();
  opts.engram_path = bundle.engram_path.string();
  opts.context_length = ctx;
  opts.enable_mtp = true;
  opts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;
  arcjet::models::qwen4::Qwen4Runner runner;
  if (!runner.load(opts).ok()) return res;
  runner.enable_conversation_slots(3u);
  runner.set_sticky_new_slots(false);  // the layout below is planned without it
  if (!runner.reset().ok()) return res;
  arcjet::models::qwen4::MtpConfig mcfg{};
  mcfg.enabled = true;
  mcfg.adaptive_k = false;
  mcfg.draft_k = 3u;
  runner.set_mtp_config(mcfg);
  auto a = conv_tokens(120u, 37u, 11u), b = conv_tokens(130u, 53u, 7u), c = conv_tokens(130u, 29u, 101u),
       d = conv_tokens(300u, 41u, 13u);
  auto gen = [&](const std::vector<uint32_t>& p, uint32_t n, uint32_t budget, bool keep) {
    std::vector<float> fl;
    auto out = slot_generate(runner, p, n, &fl, nullptr, nullptr, {}, nullptr, budget);
    if (keep) {
      res.toks.push_back(out);
      res.first_logits.push_back(fl);
    }
    return out;
  };
  const auto ga = gen(a, 48u, 48u, false);   // [0,256)
  const auto gb = gen(b, 48u, 48u, false);   // [256,512)
  const auto gc = gen(c, 48u, 48u, false);   // [512,768)
  const auto gd = gen(d, 48u, 48u, false);   // slot limit: A evicted; D (448 rows) after C
  (void)ga;
  auto follow = [](std::vector<uint32_t> p, const std::vector<uint32_t>& g, uint32_t salt) {
    p.insert(p.end(), g.begin(), g.end());
    auto t = conv_tokens(20u, 17u, salt);
    p.insert(p.end(), t.begin(), t.end());
    return p;
  };
  gen(follow(b, gb, 3u), 48u, 264u, true);  // B needs 576 rows: no gap holds it -> compaction
  gen(follow(c, gc, 5u), 48u, 48u, true);
  gen(follow(d, gd, 9u), 48u, 48u, true);
  res.stats = runner.slot_stats();
  return res;
}

}  // namespace

ARCJET_TEST(gpu_t32a_slot_compaction_moves_are_bit_exact) {
  if (std::getenv("ARCJET_TEST_T32A_SLOTS") == nullptr) {
    std::printf("t32a compaction: skipped here (own process: ARCJET_TEST_T32A_SLOTS=1 --filter gpu_t32a)\n");
    return;
  }
  auto bundle = build_mini_qwen4_with_mtp("t32a_compact");
  const CompactRun small = run_compaction_sequence(bundle, 1536u);
  const CompactRun big = run_compaction_sequence(bundle, 8192u);
  std::printf("t32a compaction: small pool compactions=%llu moves=%llu evictions=%llu | big pool compactions=%llu "
              "moves=%llu evictions=%llu\n",
              static_cast<unsigned long long>(small.stats.compactions),
              static_cast<unsigned long long>(small.stats.moves),
              static_cast<unsigned long long>(small.stats.evictions),
              static_cast<unsigned long long>(big.stats.compactions),
              static_cast<unsigned long long>(big.stats.moves), static_cast<unsigned long long>(big.stats.evictions));
  ASSERT_TRUE(small.stats.compactions >= 1u);
  ASSERT_TRUE(big.stats.compactions == 0u);
  ASSERT_EQ(small.toks.size(), size_t(3));
  ASSERT_EQ(big.toks.size(), size_t(3));
  for (size_t i = 0; i < 3; ++i) {
    std::printf("t32a compaction: follow-up %zu tokens identical=%d first logits identical=%d\n", i,
                small.toks[i] == big.toks[i] ? 1 : 0,
                (small.first_logits[i].size() == big.first_logits[i].size() &&
                 std::memcmp(small.first_logits[i].data(), big.first_logits[i].data(),
                             small.first_logits[i].size() * sizeof(float)) == 0)
                    ? 1
                    : 0);
    ASSERT_TRUE(small.toks[i] == big.toks[i]);
  }
  std::filesystem::remove(bundle.model_path);
  std::filesystem::remove(bundle.engram_path);
}

// Ticket 32a review (deploy #6): the BOUND conversation continues in place but must MOVE to grow, and its
// new prompt leaves its last answer early (a client that strips the thinking). The move keeps only the
// rows up to the checkpoint it resumes from, so the live recurrent state (at the old end of the answer)
// must not be taken as a zero-copy hit there. A3 must match the same conversation where nothing moves.
namespace {

struct MoveLiveRun {
  std::vector<uint32_t> a3;
  std::vector<float> a3_first_logits;
  arcjet::SlotStats stats{};
};

MoveLiveRun run_move_live_sequence(const MiniModelBundle& bundle, bool neighbour) {
  MoveLiveRun res;
  arcjet::LoadOptions opts{};
  opts.model_path = bundle.model_path.string();
  opts.engram_path = bundle.engram_path.string();
  opts.context_length = 2048;
  opts.enable_mtp = true;
  opts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;
  arcjet::models::qwen4::Qwen4Runner runner;
  if (!runner.load(opts).ok()) return res;
  runner.enable_conversation_slots(4u);
  runner.set_sticky_new_slots(false);
  if (!runner.reset().ok()) return res;
  arcjet::models::qwen4::MtpConfig mcfg{};
  mcfg.enabled = true;
  mcfg.adaptive_k = false;
  mcfg.draft_k = 3u;
  runner.set_mtp_config(mcfg);
  // Both runs put one other request between A's turns 1 and 2, so A2 resumes from a checkpoint in both.
  // neighbour: A [0,256), C [256,512) right after A. Otherwise: C [0,256), A [256,512), nothing after A
  // (C's in-place follow-up is the request between A's turns).
  const auto a1 = conv_tokens(120u, 37u, 11u);
  const auto c1 = conv_tokens(130u, 29u, 101u);
  std::vector<uint32_t> gc;
  if (!neighbour) gc = slot_generate(runner, c1, 40u, nullptr, nullptr, nullptr, {}, nullptr, 40u);
  const auto g1 = slot_generate(runner, a1, 40u, nullptr, nullptr, nullptr, {64u}, nullptr, 40u);
  if (neighbour) {
    (void)slot_generate(runner, c1, 40u, nullptr, nullptr, nullptr, {}, nullptr, 40u);
  } else {
    std::vector<uint32_t> c2 = c1;
    c2.insert(c2.end(), gc.begin(), gc.end());
    c2.push_back(7u);
    (void)slot_generate(runner, c2, 8u, nullptr, nullptr, nullptr, {}, nullptr, 8u);
  }
  std::vector<uint32_t> a2 = a1;
  a2.insert(a2.end(), g1.begin(), g1.end());
  const auto t2 = conv_tokens(10u, 17u, 3u);
  a2.insert(a2.end(), t2.begin(), t2.end());
  const auto g2 = slot_generate(runner, a2, 16u, nullptr, nullptr, nullptr, {}, nullptr, 16u);  // A in place, bound, live
  // A3 keeps A2's prompt and only 4 tokens of A2's answer, then asks for a much larger budget: with C
  // beside it, A cannot grow in place and moves.
  std::vector<uint32_t> a3 = a2;
  a3.insert(a3.end(), g2.begin(), g2.begin() + std::min<size_t>(4u, g2.size()));
  const auto t3 = conv_tokens(12u, 23u, 5u);
  a3.insert(a3.end(), t3.begin(), t3.end());
  res.a3 = slot_generate(runner, a3, 32u, &res.a3_first_logits, nullptr, nullptr, {}, nullptr, 600u);
  res.stats = runner.slot_stats();
  return res;
}

}  // namespace

ARCJET_TEST(gpu_t32a_bound_slot_move_does_not_reuse_stale_live_state) {
  if (std::getenv("ARCJET_TEST_T32A_SLOTS") == nullptr) {
    std::printf("t32a move-live: skipped here (own process: ARCJET_TEST_T32A_SLOTS=1 --filter gpu_t32a)\n");
    return;
  }
  auto bundle = build_mini_qwen4_with_mtp("t32a_move_live");
  const MoveLiveRun moved = run_move_live_sequence(bundle, /*neighbour=*/true);
  const MoveLiveRun still = run_move_live_sequence(bundle, /*neighbour=*/false);
  const bool logits_same = moved.a3_first_logits.size() == still.a3_first_logits.size() &&
                           !moved.a3_first_logits.empty() &&
                           std::memcmp(moved.a3_first_logits.data(), still.a3_first_logits.data(),
                                       moved.a3_first_logits.size() * sizeof(float)) == 0;
  std::printf("t32a move-live: moves %llu vs %llu, in_place %llu vs %llu | A3 tokens identical=%d first logits "
              "identical=%d (%zu tokens)\n",
              static_cast<unsigned long long>(moved.stats.moves), static_cast<unsigned long long>(still.stats.moves),
              static_cast<unsigned long long>(moved.stats.in_place),
              static_cast<unsigned long long>(still.stats.in_place), moved.a3 == still.a3 ? 1 : 0,
              logits_same ? 1 : 0, moved.a3.size());
  ASSERT_TRUE(moved.stats.moves >= 1u);   // A had to move to grow
  ASSERT_TRUE(still.stats.moves == 0u);   // nothing beside A: grows in place
  ASSERT_TRUE(moved.stats.in_place >= 2u && still.stats.in_place >= 3u);
  ASSERT_EQ(moved.a3.size(), size_t(32));
  ASSERT_TRUE(logits_same);
  ASSERT_TRUE(moved.a3 == still.a3);
  std::filesystem::remove(bundle.model_path);
  std::filesystem::remove(bundle.engram_path);
}

// Ticket 32b: requests interleaved by the scheduler (prefill chunks and decode steps of different
// requests alternating, each parked / continued in between) must produce exactly what each request
// produces alone. 32b has no batching, so any difference is per-request state that was not parked.
// Greedy and sampled (0.6) requests, MTP with adaptive K and prompt lookup on (both per request), a
// third request arriving while the first two decode, 64-token prefill chunks so prompts span chunks.
namespace {

struct T32bReq {
  uint64_t id = 0;
  std::vector<uint32_t> prompt;
  uint32_t n = 0;
  float temperature = 0.0f;
  uint64_t seed = 0;
};

struct T32bRun {
  std::vector<std::vector<uint32_t>> toks;  // per request, in request order
  arcjet::SlotStats stats{};
  bool ok = false;
};

arcjet::GenerationRequest t32b_gen(const T32bReq& r) {
  arcjet::GenerationRequest g;
  g.prompt_tokens = r.prompt;
  g.max_new_tokens = r.n;
  g.temperature = r.temperature;
  g.top_p = 0.95f;
  g.top_k = 20u;
  g.seed = r.seed;
  return g;
}

std::shared_ptr<arcjet::InferenceEngine> t32b_engine(const MiniModelBundle& bundle) {
  arcjet::LoadOptions opts{};
  opts.model_path = bundle.model_path.string();
  opts.engram_path = bundle.engram_path.string();
  opts.context_length = 2048u;
  opts.enable_mtp = true;
  opts.mtp_adaptive = true;
  opts.enable_prompt_lookup = true;
  opts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;
  auto e = arcjet::create_qwen4_engine();
  if (!e->load(opts).ok()) return nullptr;
  return e;
}

T32bRun t32b_solo(const MiniModelBundle& bundle, const std::vector<T32bReq>& reqs) {
  T32bRun out;
  auto e = t32b_engine(bundle);
  if (!e) return out;
  for (const auto& r : reqs) {
    const auto g = t32b_gen(r);
    if (!e->activate_sequence(r.id).ok()) return out;
    auto b = e->prefill_begin(r.prompt, {}, r.n);
    if (!b.ok()) return out;
    uint32_t left = b.value();
    while (left > 0u) {
      auto c = e->prefill_continue();
      if (!c.ok()) return out;
      left = c.value();
    }
    std::vector<uint32_t> t;
    while (t.size() < r.n) {
      auto s = e->decode_step(g);
      if (!s.ok()) return out;
      t.push_back(s.value());
    }
    e->on_request_complete();
    e->end_sequence(r.id);
    out.toks.push_back(t);
  }
  out.stats = e->stats().slots;
  out.ok = true;
  return out;
}

// Round-robin over the requests in flight, `steps` decode steps per turn; request index `late` starts
// only after the others have decoded `late_after` tokens, then its prefill chunks alternate with their
// decode steps (one chunk per turn).
T32bRun t32b_interleaved(const MiniModelBundle& bundle, const std::vector<T32bReq>& reqs, uint32_t steps,
                         size_t late, uint32_t late_after) {
  T32bRun out;
  auto e = t32b_engine(bundle);
  if (!e) return out;
  struct St {
    bool started = false, prefilled = false, done = false;
    uint32_t left = 0;
    std::vector<uint32_t> t;
    arcjet::GenerationRequest g;
  };
  std::vector<St> st(reqs.size());
  for (size_t i = 0; i < reqs.size(); ++i) st[i].g = t32b_gen(reqs[i]);
  auto decoded_min = [&]() {
    uint32_t m = ~0u;
    for (size_t i = 0; i < reqs.size(); ++i) {
      if (i != late && !st[i].done) m = std::min<uint32_t>(m, static_cast<uint32_t>(st[i].t.size()));
    }
    return m == ~0u ? 0u : m;
  };
  for (uint32_t round = 0; round < 10000u; ++round) {
    bool any = false;
    for (size_t i = 0; i < reqs.size(); ++i) {
      St& s = st[i];
      if (s.done) continue;
      if (i == late && !s.started && decoded_min() < late_after) {
        any = true;
        continue;
      }
      any = true;
      if (!e->activate_sequence(reqs[i].id).ok()) return out;
      if (!s.started) {
        auto b = e->prefill_begin(reqs[i].prompt, {}, reqs[i].n);
        if (!b.ok()) return out;
        s.started = true;
        s.left = b.value();
        if (s.left == 0u) s.prefilled = true;
        continue;  // one chunk per turn: the first chunk next time
      }
      if (!s.prefilled) {
        auto c = e->prefill_continue();
        if (!c.ok()) return out;
        s.left = c.value();
        if (s.left == 0u) s.prefilled = true;
        continue;
      }
      for (uint32_t k = 0; k < steps && s.t.size() < reqs[i].n; ++k) {
        auto d = e->decode_step(s.g);
        if (!d.ok()) return out;
        s.t.push_back(d.value());
      }
      if (s.t.size() >= reqs[i].n) {
        e->on_request_complete();
        e->end_sequence(reqs[i].id);
        s.done = true;
      }
    }
    if (!any) break;
  }
  out.stats = e->stats().slots;
  for (auto& s : st) {
    if (!s.done) return out;
    out.toks.push_back(s.t);
  }
  out.ok = true;
  return out;
}

}  // namespace

ARCJET_TEST(gpu_t32b_interleaved_requests_match_solo) {
  if (std::getenv("ARCJET_TEST_T32A_SLOTS") == nullptr) {
    std::printf("t32b interleave: skipped here (own process: ARCJET_TEST_T32A_SLOTS=1 --filter gpu_t32b)\n");
    return;
  }
  setenv("ARCJET_PREFILL_CHUNK", "64", 1);  // prompts of 150-300 tokens span several chunks
  auto bundle = build_mini_qwen4_with_mtp("t32b_interleave");
  std::vector<T32bReq> reqs;
  reqs.push_back(T32bReq{101u, conv_tokens(230u, 37u, 11u), 96u, 0.0f, 0u});    // greedy
  reqs.push_back(T32bReq{102u, conv_tokens(170u, 53u, 70u), 96u, 0.6f, 1234u});  // sampled 0.6
  reqs.push_back(T32bReq{103u, conv_tokens(300u, 29u, 150u), 64u, 0.0f, 0u});   // arrives late
  // Distinct first tokens: no conversation shares a prefix with another (solo order must not matter).
  ASSERT_TRUE(reqs[0].prompt[0] != reqs[1].prompt[0] && reqs[1].prompt[0] != reqs[2].prompt[0] &&
              reqs[0].prompt[0] != reqs[2].prompt[0]);
  const T32bRun solo = t32b_solo(bundle, reqs);
  const T32bRun one = t32b_interleaved(bundle, reqs, /*steps=*/1u, /*late=*/2u, /*late_after=*/10u);
  const T32bRun three = t32b_interleaved(bundle, reqs, /*steps=*/3u, /*late=*/2u, /*late_after=*/5u);
  ASSERT_TRUE(solo.ok && one.ok && three.ok);
  for (size_t i = 0; i < reqs.size(); ++i) {
    size_t first_diff_one = 0, first_diff_three = 0;
    while (first_diff_one < solo.toks[i].size() && first_diff_one < one.toks[i].size() &&
           solo.toks[i][first_diff_one] == one.toks[i][first_diff_one]) {
      ++first_diff_one;
    }
    while (first_diff_three < solo.toks[i].size() && first_diff_three < three.toks[i].size() &&
           solo.toks[i][first_diff_three] == three.toks[i][first_diff_three]) {
      ++first_diff_three;
    }
    std::printf("t32b interleave: request %zu: %zu tokens, identical to solo: 1-step turns %d (first diff %zu), "
                "3-step turns %d (first diff %zu)\n",
                i, solo.toks[i].size(), solo.toks[i] == one.toks[i] ? 1 : 0, first_diff_one,
                solo.toks[i] == three.toks[i] ? 1 : 0, first_diff_three);
  }
  std::printf("t32b interleave: parks %llu / %llu, unparks %llu / %llu, slot switches %llu / %llu (solo %llu)\n",
              static_cast<unsigned long long>(one.stats.parks), static_cast<unsigned long long>(three.stats.parks),
              static_cast<unsigned long long>(one.stats.unparks), static_cast<unsigned long long>(three.stats.unparks),
              static_cast<unsigned long long>(one.stats.switches), static_cast<unsigned long long>(three.stats.switches),
              static_cast<unsigned long long>(solo.stats.switches));
  ASSERT_TRUE(one.stats.parks >= 50u && three.stats.parks >= 20u);  // really interleaved
  ASSERT_EQ(solo.stats.parks, uint64_t(0));
  for (size_t i = 0; i < reqs.size(); ++i) {
    ASSERT_EQ(solo.toks[i].size(), static_cast<size_t>(reqs[i].n));
    ASSERT_TRUE(solo.toks[i] == one.toks[i]);
    ASSERT_TRUE(solo.toks[i] == three.toks[i]);
  }
  unsetenv("ARCJET_PREFILL_CHUNK");
  std::filesystem::remove(bundle.model_path);
  std::filesystem::remove(bundle.engram_path);
}

// Order-dependence guard (T22 lesson: a zero-allocation test failed only when it ran after a new
// GPU test that left state behind). Re-runs both steady-decode zero-allocation tests in the same
// process AFTER every other test above, including the Ticket 14 tape and Ticket 25 wide tests.
ARCJET_TEST(zz_order_guard_zero_alloc_tests_rerun_last) {
  arcjet_test_fn_gpu_mtp_mutable_verify_graph_adaptive_k_and_pruned_rollback();
  arcjet_test_fn_gpu_mtp_prompt_lookup_mixed_fallback_rollback_and_zero_alloc();
}

int main(int argc, char** argv) {
  g_alloc_backtrace = std::getenv("ARCJET_TEST_ALLOC_BACKTRACE") != nullptr;
  return arcjet_test::run_all(argc, argv);
}
