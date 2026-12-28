#include "test_harness.h"

#include <algorithm>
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

#include "arcjet/cpu_ops.h"
#include "arcjet/format.h"
#include "arcjet/format_io.h"
#include "arcjet/repack_xe.h"
#include "runner.h"

namespace {

thread_local bool g_track_allocs = false;
thread_local uint64_t g_alloc_count = 0;

struct ScopedAllocGuard {
  ScopedAllocGuard() {
    g_alloc_count = 0;
    g_track_allocs = true;
  }
  ~ScopedAllocGuard() { g_track_allocs = false; }
  uint64_t count() const noexcept { return g_alloc_count; }
};

struct PackedTensor {
  arcjet::pack::PlannedTensorInput plan;
  std::vector<uint8_t> bytes;
};

std::vector<float> rand_f32(std::mt19937& rng, size_t n, float scale) {
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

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
  } else {
    pt.plan.layout = (dtype == arcjet::ArcjetDType::FP16_XE)
                         ? arcjet::ArcjetLayout::XE_VNNI2
                         : ((dtype == arcjet::ArcjetDType::W8_XE ||
                             dtype == arcjet::ArcjetDType::Q8_0_XE)
                                ? arcjet::ArcjetLayout::XE_VNNI4
                                : arcjet::ArcjetLayout::XE_SG8_NIBBLE);
    auto r = arcjet::pack::quantize_f32_to_xe(dtype, group_size, N, K, src.data(), pt.bytes);
    ASSERT_TRUE(r.ok());
  }
  pt.plan.byte_size = pt.bytes.size();
  return pt;
}

PackedTensor make_packed_3d_exps(const std::string& name, const std::vector<float>& src,
                                 uint32_t E, uint32_t N, uint32_t K, arcjet::ArcjetDType dtype,
                                 uint16_t group_size, uint16_t layer_idx) {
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
  pt.plan.group_kind = 1;
  for (uint32_t e = 0; e < E; ++e) {
    std::vector<uint8_t> pe;
    auto r = arcjet::pack::quantize_f32_to_xe(dtype, group_size, N, K,
                                              src.data() + static_cast<size_t>(e) * N * K, pe);
    ASSERT_TRUE(r.ok());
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
  return pt;
}

}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_TEST_NOINLINE __attribute__((noinline))
#else
#define ARCJET_TEST_NOINLINE
#endif

ARCJET_TEST_NOINLINE void* operator new(std::size_t sz) {
  if (g_track_allocs) ++g_alloc_count;
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (!p) throw std::bad_alloc();
  return p;
}
ARCJET_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
ARCJET_TEST_NOINLINE void* operator new[](std::size_t sz) {
  if (g_track_allocs) ++g_alloc_count;
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (!p) throw std::bad_alloc();
  return p;
}
ARCJET_TEST_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
ARCJET_TEST_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

ARCJET_TEST(gpu_qwen4_decode_graph_16_step_parity_and_zero_alloc) {
  namespace fs = std::filesystem;
  const fs::path model_path = fs::temp_directory_path() / "arcjet_t10_mini_qwen4.arcjet";
  const fs::path engram_path = fs::temp_directory_path() / "arcjet_t10_mini_qwen4.arcjet-engram";

  arcjet::ArcjetModelConfig mcfg{};
  mcfg.num_hidden_layers = 4;
  mcfg.hidden_size = 128;
  mcfg.vocab_size = 256;
  mcfg.rms_norm_eps = 1e-6f;
  mcfg.max_position_embeddings = 256;
  mcfg.full_attention_interval = 4;
  mcfg.hc_count = 4;
  mcfg.hc_lowrank = 32;
  mcfg.ple_layer_id = 1;
  mcfg.deltanet_num_k_heads = 4;
  mcfg.deltanet_head_k_dim = 32;
  mcfg.deltanet_num_v_heads = 8;
  mcfg.deltanet_head_v_dim = 32;
  mcfg.qsa_num_attention_heads = 8;
  mcfg.qsa_num_kv_heads = 2;
  mcfg.qsa_head_dim = 64;
  mcfg.qsa_rotary_dim = 16;
  mcfg.qsa_rope_theta = 1e7f;
  // Set indexer_budget = 12 (3 pools of 4 tokens) so 16 decode steps cross both unpruned & pruned paths!
  mcfg.indexer_budget = 12;
  mcfg.indexer_compress_ratio = 4;
  mcfg.num_experts = 16;
  mcfg.num_experts_per_tok = 4;
  mcfg.moe_intermediate_size = 64;
  mcfg.shared_expert_intermediate_size = 64;
  mcfg.mtp_num_hidden_layers = 0;

  constexpr uint32_t D = 128, HC = 4, FLAT = HC * D, LR = 32;
  constexpr uint32_t DN_HK = 4, DN_DK = 32, DN_HV = 8, DN_DV = 32;
  constexpr uint32_t DN_KDIM = DN_HK * DN_DK, DN_VDIM = DN_HV * DN_DV;
  constexpr uint32_t DN_CCH = 2 * DN_KDIM + DN_VDIM;
  constexpr uint32_t QSA_HQ = 8, QSA_HKV = 2, QSA_HD = 64;
  constexpr uint32_t IDX_HQ = 4, IDX_HD = 32;
  constexpr uint32_t NE = 16, MI = 64, SI = 64, V = 256;
  constexpr uint32_t PLE_ROW_DIM = 128, PLE_HEADS_PER_NG = 1, PLE_NGRAM = 3;
  constexpr uint32_t PLE_TOTAL_HEADS = (PLE_NGRAM - 1) * PLE_HEADS_PER_NG;
  constexpr uint32_t PLE_DIM = PLE_TOTAL_HEADS * PLE_ROW_DIM;

  std::mt19937 rng(7777);
  std::vector<PackedTensor> all_tensors;
  auto add = [&](PackedTensor pt) { all_tensors.push_back(std::move(pt)); };

  add(make_packed_2d("token_embd.weight", rand_f32(rng, V * D, 0.2f), V, D,
                     arcjet::ArcjetDType::W8_XE, 32, 0, 0));
  add(make_f32_1d("output_hc_norm.weight", rand_f32(rng, FLAT, 1.0f), 0, 0));
  add(make_packed_2d("output_hc_down.weight", rand_f32(rng, LR * FLAT, 0.08f), LR, FLAT,
                     arcjet::ArcjetDType::Q8_0_XE, 32, 0, 0));
  add(make_packed_2d("output_hc_up.weight", rand_f32(rng, FLAT * LR, 0.08f), FLAT, LR,
                     arcjet::ArcjetDType::FP16_XE, 0, 0, 0));
  add(make_packed_2d("output.weight", rand_f32(rng, V * D, 0.1f), V, D,
                     arcjet::ArcjetDType::W8_XE, 32, 0, 0));

  for (uint32_t l = 0; l < 4; ++l) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    add(make_f32_1d(pfx + "hc_attn_norm.weight", rand_f32(rng, FLAT, 1.0f), l, 1));
    add(make_packed_2d(pfx + "hc_attn_down_inject.weight", rand_f32(rng, (LR + HC) * FLAT, 0.08f),
                       LR + HC, FLAT, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    add(make_packed_2d(pfx + "hc_attn_up.weight", rand_f32(rng, FLAT * LR, 0.08f), FLAT, LR,
                       arcjet::ArcjetDType::FP16_XE, 0, l, 1));
    add(make_f32_1d(pfx + "hc_ffn_norm.weight", rand_f32(rng, FLAT, 1.0f), l, 1));
    add(make_packed_2d(pfx + "hc_ffn_down_inject.weight", rand_f32(rng, (LR + HC) * FLAT, 0.08f),
                       LR + HC, FLAT, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    add(make_packed_2d(pfx + "hc_ffn_up.weight", rand_f32(rng, FLAT * LR, 0.08f), FLAT, LR,
                       arcjet::ArcjetDType::FP16_XE, 0, l, 1));

    if (l == mcfg.ple_layer_id) {
      add(make_packed_2d(pfx + "ple_key.weight", rand_f32(rng, FLAT * PLE_DIM, 0.08f), FLAT,
                         PLE_DIM, arcjet::ArcjetDType::FP16_XE, 0, l, 1));
      add(make_packed_2d(pfx + "ple_value.weight", rand_f32(rng, D * PLE_DIM, 0.08f), D, PLE_DIM,
                         arcjet::ArcjetDType::FP16_XE, 0, l, 1));
      add(make_f32_1d(pfx + "ple_norm_key.weight", rand_f32(rng, FLAT, 1.0f), l, 1));
      add(make_f32_1d(pfx + "ple_norm_query.weight", rand_f32(rng, FLAT, 1.0f), l, 1));
      add(make_f32_1d(pfx + "ple_norm_conv.weight", rand_f32(rng, FLAT, 1.0f), l, 1));
      add(make_packed_2d(pfx + "ple_conv1d.weight", rand_f32(rng, FLAT * 4, 0.2f), FLAT, 4,
                         arcjet::ArcjetDType::FP32, 0, l, 1));
    }

    if (l == 3) {
      add(make_packed_2d(pfx + "attn_q.weight", rand_f32(rng, QSA_HQ * QSA_HD * 2 * D, 0.08f),
                         QSA_HQ * QSA_HD * 2, D, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      add(make_packed_2d(pfx + "attn_k.weight", rand_f32(rng, QSA_HKV * QSA_HD * D, 0.08f),
                         QSA_HKV * QSA_HD, D, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      add(make_packed_2d(pfx + "attn_v.weight", rand_f32(rng, QSA_HKV * QSA_HD * D, 0.08f),
                         QSA_HKV * QSA_HD, D, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      add(make_packed_2d(pfx + "attn_output.weight", rand_f32(rng, D * QSA_HQ * QSA_HD, 0.08f), D,
                         QSA_HQ * QSA_HD, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      add(make_f32_1d(pfx + "attn_q_norm.weight", rand_f32(rng, QSA_HD, 1.0f), l, 1));
      add(make_f32_1d(pfx + "attn_k_norm.weight", rand_f32(rng, QSA_HD, 1.0f), l, 1));
      add(make_packed_2d(pfx + "indexer.q_proj.weight", rand_f32(rng, IDX_HQ * IDX_HD * D, 0.08f),
                         IDX_HQ * IDX_HD, D, arcjet::ArcjetDType::FP16_XE, 0, l, 1));
      add(make_packed_2d(pfx + "indexer.k_proj.weight", rand_f32(rng, IDX_HD * D, 0.08f), IDX_HD, D,
                         arcjet::ArcjetDType::FP16_XE, 0, l, 1));
      add(make_f32_1d(pfx + "indexer.q_norm.weight", rand_f32(rng, IDX_HD, 1.0f), l, 1));
      add(make_f32_1d(pfx + "indexer.k_norm.weight", rand_f32(rng, IDX_HD, 1.0f), l, 1));
    } else {
      add(make_packed_2d(pfx + "attn_qkv_gate.weight", rand_f32(rng, (DN_CCH + DN_VDIM) * D, 0.08f),
                         DN_CCH + DN_VDIM, D, arcjet::ArcjetDType::W4_XE, 32, l, 1));
      add(make_packed_2d(pfx + "ssm_beta_alpha.weight", rand_f32(rng, 2 * DN_HV * D, 0.08f),
                         2 * DN_HV, D, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      add(make_f32_1d(pfx + "ssm_dt.bias", rand_f32(rng, DN_HV, 0.3f), l, 1));
      add(make_f32_1d(pfx + "ssm_a", std::vector<float>(DN_HV, -0.4f), l, 1));
      add(make_packed_2d(pfx + "ssm_conv1d.weight", rand_f32(rng, DN_CCH * 4, 0.2f), DN_CCH, 4,
                         arcjet::ArcjetDType::FP32, 0, l, 1));
      add(make_f32_1d(pfx + "ssm_norm.weight", rand_f32(rng, DN_DV, 1.0f), l, 1));
      add(make_packed_2d(pfx + "ssm_out.weight", rand_f32(rng, D * DN_VDIM, 0.08f), D, DN_VDIM,
                         arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    }

    add(make_packed_2d(pfx + "ffn_gate_inp.weight", rand_f32(rng, NE * D, 0.15f), NE, D,
                       arcjet::ArcjetDType::FP32, 0, l, 1));
    add(make_packed_3d_exps(pfx + "ffn_gate_exps.weight", rand_f32(rng, NE * MI * D, 0.08f), NE, MI,
                            D, arcjet::ArcjetDType::W4_XE, 32, l));
    add(make_packed_3d_exps(pfx + "ffn_up_exps.weight", rand_f32(rng, NE * MI * D, 0.08f), NE, MI,
                            D, arcjet::ArcjetDType::W4_XE, 32, l));
    add(make_packed_3d_exps(pfx + "ffn_down_exps.weight", rand_f32(rng, NE * D * MI, 0.08f), NE, D,
                            MI, arcjet::ArcjetDType::W4_XE, 32, l));
    add(make_f32_1d(pfx + "ffn_gate_inp_shexp.weight", rand_f32(rng, D, 0.15f), l, 1));
    add(make_packed_2d(pfx + "ffn_gate_shexp.weight", rand_f32(rng, SI * D, 0.08f), SI, D,
                       arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    add(make_packed_2d(pfx + "ffn_up_shexp.weight", rand_f32(rng, SI * D, 0.08f), SI, D,
                       arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    add(make_packed_2d(pfx + "ffn_down_shexp.weight", rand_f32(rng, D * SI, 0.08f), D, SI,
                       arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
  }

  {
    arcjet::pack::ArcjetWriter wr;
    std::array<uint8_t, 32> zero_sha{};
    ASSERT_TRUE(wr.open(model_path.string(), mcfg, 0, zero_sha).ok());
    std::vector<uint32_t> tids;
    for (const auto& pt : all_tensors) {
      auto tid = wr.add_tensor_plan(pt.plan);
      ASSERT_TRUE(tid.ok());
      tids.push_back(tid.value());
    }
    ASSERT_TRUE(wr.begin_arenas().ok());
    for (size_t i = 0; i < all_tensors.size(); ++i) {
      ASSERT_TRUE(wr.write_tensor(tids[i], all_tensors[i].bytes.data(), all_tensors[i].bytes.size()).ok());
    }
    ASSERT_TRUE(wr.finalize().ok());
  }

  constexpr uint64_t kEngramRows = 256;
  constexpr uint32_t kEngramStride = (PLE_ROW_DIM / 32) * 34;
  arcjet::ArcjetEngramHeader ehdr{};
  ehdr.row_dtype = static_cast<uint32_t>(arcjet::ArcjetDType::Q8_0);
  ehdr.num_rows = kEngramRows;
  ehdr.row_dim = PLE_ROW_DIM;
  ehdr.row_byte_stride = kEngramStride;
  ehdr.ple_layer_id = mcfg.ple_layer_id;
  ehdr.ple_ngram_size = PLE_NGRAM;
  ehdr.ple_heads_per_ngram = PLE_HEADS_PER_NG;
  ehdr.ple_eos_token_id = 255;
  ehdr.ple_image_token_id = 254;
  ehdr.ple_layer_multipliers[0] = 23703573157769ULL;
  ehdr.ple_layer_multipliers[1] = 20109073645365ULL;
  ehdr.ple_layer_multipliers[2] = 8052911324071ULL;
  for (uint32_t h = 0; h < PLE_TOTAL_HEADS; ++h) {
    ehdr.ple_head_vocab_sizes[h] = 61;
    ehdr.ple_head_offsets[h] = static_cast<uint64_t>(h) * 61ULL;
  }
  std::vector<uint8_t> engram_table_q8(kEngramRows * kEngramStride, 0);
  for (uint64_t r = 0; r < kEngramRows; ++r) {
    for (uint32_t b = 0; b < PLE_ROW_DIM / 32; ++b) {
      uint8_t* blk = engram_table_q8.data() + r * kEngramStride + b * 34;
      const uint16_t d = arcjet::cpu::fp32_to_fp16(0.005f);
      blk[0] = static_cast<uint8_t>(d & 0xFFu);
      blk[1] = static_cast<uint8_t>(d >> 8);
      for (uint32_t j = 0; j < 32; ++j) {
        blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng() % 121) - 60));
      }
    }
  }
  {
    arcjet::pack::EngramWriter ew;
    ASSERT_TRUE(ew.open(engram_path.string(), ehdr).ok());
    ASSERT_TRUE(ew.write_rows(engram_table_q8.data(), kEngramRows).ok());
    ASSERT_TRUE(ew.finalize().ok());
  }

  arcjet::LoadOptions lopts{};
  lopts.model_path = model_path.string();
  lopts.engram_path = engram_path.string();
  lopts.context_length = 64;
  lopts.enable_mtp = false;
  lopts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;

  // Runner A: Regular fresh command list (baseline)
  arcjet::models::qwen4::Qwen4Runner ref_runner;
  ref_runner.set_use_decode_graph(false);
  ASSERT_TRUE(ref_runner.load(lopts).ok());

  // Runner B: Pre-Recorded Mutable Decode Graph
  arcjet::models::qwen4::Qwen4Runner graph_runner;
  graph_runner.set_use_decode_graph(true);
  ASSERT_TRUE(graph_runner.load(lopts).ok());
  ASSERT_TRUE(graph_runner.is_decode_graph_ready());

  const std::vector<uint32_t> prompt = {5, 17, 42, 99, 12};
  std::vector<float> ref_logits, graph_logits;
  ASSERT_TRUE(ref_runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), ref_logits).ok());
  ASSERT_TRUE(graph_runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), graph_logits).ok());
  ASSERT_EQ(std::memcmp(ref_logits.data(), graph_logits.data(), V * sizeof(float)), 0);

  uint32_t tok = static_cast<uint32_t>(
      std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());

  // Run 16 consecutive decode steps (pos 5..20, crossing conv_pos mod 3/9, kpool=4, and indexer_budget=12!).
  for (uint32_t step = 0; step < 16u; ++step) {
    ASSERT_TRUE(ref_runner.forward_tokens(&tok, 1u, ref_logits).ok());

    const float* fast_ptr = nullptr;
    // Steady-state steps (after first driver warmup on step 0 and excluding the one-time
    // lazy build when crossing indexer_budget at pos=15) MUST perform ZERO heap allocations!
    const uint32_t pos = graph_runner.seq_len();
    const bool is_lazy_pruned_transition = (pos == 15u);
    if (step >= 1u && !is_lazy_pruned_transition) {
      ScopedAllocGuard guard;
      ASSERT_TRUE(graph_runner.decode_step_fast(tok, &fast_ptr).ok());
      if (guard.count() != 0ULL) {
        std::printf("GQA8-HD256 alloc at step=%u pos=%u count=%llu\n", step, pos,
                    static_cast<unsigned long long>(guard.count()));
      }
      ASSERT_EQ(guard.count(), 0ULL);
    } else {
      ASSERT_TRUE(graph_runner.decode_step_fast(tok, &fast_ptr).ok());
    }
    ASSERT_TRUE(fast_ptr != nullptr);

    double max_err = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
      const double e = std::fabs(static_cast<double>(ref_logits[i]) - static_cast<double>(fast_ptr[i]));
      if (e > max_err) max_err = e;
    }
    if (max_err > 1e-5) {
      std::printf("Step %u (pos=%u) max_err=%g\n", step, pos, max_err);
    }
    ASSERT_TRUE(max_err <= 1e-5);
    tok = static_cast<uint32_t>(
        std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());
  }

  // Also verify timestamp profiler returns positive GPU timings.
  arcjet::models::qwen4::DecodeStageProfile dp{};
  const float* prof_ptr = nullptr;
  ASSERT_TRUE(graph_runner.profile_decode_step(tok, dp, &prof_ptr).ok());
  ASSERT_TRUE(dp.gpu_total_us > 0.0);
  ASSERT_TRUE(dp.host_wall_us > 0.0);
  ASSERT_TRUE(dp.lm_head_us > 0.0);
  std::printf("[PASS-DETAIL] mini-Qwen4 DecodeGraph profile: wall=%.1f us gpu=%.1f us mutate=%.1f us\n",
              dp.host_wall_us, dp.gpu_total_us, dp.mutable_update_us);

  // Ticket 02: Differential GPU prefix-cache test on mini-Qwen4 (3 non-aligned depths + mid-edit
  // fallback across DeltaNet conv_pos mod 3, QSA kpool=4 / indexer_budget=12, Engram dilation=3).
  {
    const uint64_t dev_before = graph_runner.resident_device_bytes();
    ASSERT_TRUE(graph_runner.reset().ok());

    std::vector<uint32_t> base(36u);
    for (uint32_t i = 0; i < base.size(); ++i) base[i] = 10u + ((i * 19u + 7u) % 200u);
    const std::vector<uint32_t> hints = {7u, 17u, 29u};

    std::vector<float> warm_logits;
    uint32_t cached = 999u;
    ASSERT_TRUE(graph_runner.prefill_with_prefix_cache(base, hints, warm_logits, &cached).ok());
    ASSERT_EQ(cached, 0u);
    ASSERT_EQ(graph_runner.prefix_checkpoint_count(), size_t(4));  // 7, 17, 29, 36

    // Test 3 rewinds (29, 17, 7) + partial mid-edit at offset 22 (falls back to 17)
    struct MiniCase {
      uint32_t keep;
      uint32_t exp_cached;
      bool rewarm;
      uint32_t salt;
    };
    const MiniCase cases[] = {
        {29u, 29u, false, 1u},
        {17u, 17u, false, 2u},
        {7u, 7u, false, 3u},
        {22u, 17u, true, 4u},
    };
    for (const auto& c : cases) {
      if (c.rewarm) {
        ASSERT_TRUE(graph_runner.reset().ok());
        uint32_t rw = 0u;
        ASSERT_TRUE(graph_runner.prefill_with_prefix_cache(base, hints, warm_logits, &rw).ok());
      }
      std::vector<uint32_t> q(base.begin(), base.begin() + static_cast<ptrdiff_t>(c.keep));
      for (uint32_t j = 0; j < 10u; ++j) {
        uint32_t t = 20u + ((c.salt * 41u + j * 13u) % 200u);
        if (j == 0u && c.keep < base.size() && t == base[c.keep]) t = (t + 7u) % 200u;
        q.push_back(t);
      }

      std::vector<float> cached_logits;
      uint32_t got_cached = 0u;
      ASSERT_TRUE(graph_runner.prefill_with_prefix_cache(q, {7u, 17u}, cached_logits, &got_cached).ok());
      ASSERT_EQ(got_cached, c.exp_cached);

      ASSERT_TRUE(ref_runner.reset().ok());
      std::vector<float> full_logits;
      ASSERT_TRUE(ref_runner.forward_tokens(q.data(), static_cast<uint32_t>(q.size()), full_logits).ok());

      double dot = 0.0, na = 0.0, nb = 0.0;
      for (uint32_t i = 0; i < V; ++i) {
        dot += static_cast<double>(cached_logits[i]) * static_cast<double>(full_logits[i]);
        na += static_cast<double>(cached_logits[i]) * static_cast<double>(cached_logits[i]);
        nb += static_cast<double>(full_logits[i]) * static_cast<double>(full_logits[i]);
      }
      const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
      ASSERT_TRUE(cos >= 0.9999);

      uint32_t g_tok = static_cast<uint32_t>(
          std::max_element(cached_logits.begin(), cached_logits.end()) - cached_logits.begin());
      uint32_t r_tok = static_cast<uint32_t>(
          std::max_element(full_logits.begin(), full_logits.end()) - full_logits.begin());
      ASSERT_EQ(g_tok, r_tok);

      for (uint32_t step = 0; step < 8u; ++step) {
        const float* gp = nullptr;
        ASSERT_TRUE(graph_runner.decode_step_fast(g_tok, &gp).ok());
        ASSERT_TRUE(ref_runner.forward_tokens(&r_tok, 1u, full_logits).ok());
        g_tok = static_cast<uint32_t>(std::max_element(gp, gp + V) - gp);
        r_tok = static_cast<uint32_t>(
            std::max_element(full_logits.begin(), full_logits.end()) - full_logits.begin());
        ASSERT_EQ(g_tok, r_tok);
      }
    }
    ASSERT_EQ(graph_runner.resident_device_bytes(), dev_before);
  }

  std::error_code ec;
  fs::remove(model_path, ec);
  fs::remove(engram_path, ec);
}

// Ticket 05: Production QSA geometry (H_q=16, H_kv=2, head_dim=256, idx_nh=4, idx_hd=128)
// through Pre-Recorded Mutable DecodeGraph across unpruned -> pruned transition + zero-alloc check!
ARCJET_TEST(gpu_qwen4_decode_graph_gqa8_hd256_parity_and_zero_alloc) {
  namespace fs = std::filesystem;
  const fs::path model_path = fs::temp_directory_path() / "arcjet_t05_gqa8_hd256.arcjet";

  arcjet::ArcjetModelConfig mcfg{};
  mcfg.num_hidden_layers = 4;
  mcfg.hidden_size = 128;
  mcfg.vocab_size = 256;
  mcfg.rms_norm_eps = 1e-6f;
  mcfg.max_position_embeddings = 256;
  mcfg.full_attention_interval = 4;
  mcfg.hc_count = 4;
  mcfg.hc_lowrank = 32;
  mcfg.ple_layer_id = 1;
  mcfg.deltanet_num_k_heads = 4;
  mcfg.deltanet_head_k_dim = 32;
  mcfg.deltanet_num_v_heads = 8;
  mcfg.deltanet_head_v_dim = 32;
  mcfg.qsa_num_attention_heads = 16;
  mcfg.qsa_num_kv_heads = 2;
  mcfg.qsa_head_dim = 256;
  mcfg.qsa_rotary_dim = 64;
  mcfg.qsa_rope_theta = 1e7f;
  // indexer_budget = 12 (3 pools of 4 tokens) so 20 steps exercise both unpruned & pruned graphs!
  mcfg.indexer_budget = 12;
  mcfg.indexer_compress_ratio = 4;
  mcfg.num_experts = 16;
  mcfg.num_experts_per_tok = 4;
  mcfg.moe_intermediate_size = 64;
  mcfg.shared_expert_intermediate_size = 64;
  mcfg.mtp_num_hidden_layers = 0;

  constexpr uint32_t D = 128, HC = 4, FLAT = HC * D, LR = 32;
  constexpr uint32_t DN_HK = 4, DN_DK = 32, DN_HV = 8, DN_DV = 32;
  constexpr uint32_t DN_KDIM = DN_HK * DN_DK, DN_VDIM = DN_HV * DN_DV;
  constexpr uint32_t DN_CCH = 2 * DN_KDIM + DN_VDIM;
  constexpr uint32_t QSA_HQ = 16, QSA_HKV = 2, QSA_HD = 256;
  constexpr uint32_t IDX_HQ = 4, IDX_HD = 128;
  constexpr uint32_t NE = 16, MI = 64, SI = 64, V = 256;

  std::mt19937 rng(5050);
  std::vector<PackedTensor> all_tensors;
  auto add = [&](PackedTensor pt) { all_tensors.push_back(std::move(pt)); };

  add(make_packed_2d("token_embd.weight", rand_f32(rng, V * D, 0.2f), V, D,
                     arcjet::ArcjetDType::W8_XE, 32, 0, 0));
  add(make_f32_1d("output_hc_norm.weight", rand_f32(rng, FLAT, 1.0f), 0, 0));
  add(make_packed_2d("output_hc_down.weight", rand_f32(rng, LR * FLAT, 0.08f), LR, FLAT,
                     arcjet::ArcjetDType::Q8_0_XE, 32, 0, 0));
  add(make_packed_2d("output_hc_up.weight", rand_f32(rng, FLAT * LR, 0.08f), FLAT, LR,
                     arcjet::ArcjetDType::FP16_XE, 0, 0, 0));
  add(make_packed_2d("output.weight", rand_f32(rng, V * D, 0.1f), V, D,
                     arcjet::ArcjetDType::W8_XE, 32, 0, 0));

  for (uint32_t l = 0; l < 4; ++l) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    add(make_f32_1d(pfx + "hc_attn_norm.weight", rand_f32(rng, FLAT, 1.0f), l, 1));
    add(make_packed_2d(pfx + "hc_attn_down_inject.weight", rand_f32(rng, (LR + HC) * FLAT, 0.08f),
                       LR + HC, FLAT, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    add(make_packed_2d(pfx + "hc_attn_up.weight", rand_f32(rng, FLAT * LR, 0.08f), FLAT, LR,
                       arcjet::ArcjetDType::FP16_XE, 0, l, 1));
    add(make_f32_1d(pfx + "hc_ffn_norm.weight", rand_f32(rng, FLAT, 1.0f), l, 1));
    add(make_packed_2d(pfx + "hc_ffn_down_inject.weight", rand_f32(rng, (LR + HC) * FLAT, 0.08f),
                       LR + HC, FLAT, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    add(make_packed_2d(pfx + "hc_ffn_up.weight", rand_f32(rng, FLAT * LR, 0.08f), FLAT, LR,
                       arcjet::ArcjetDType::FP16_XE, 0, l, 1));

    if (l == 3) {
      add(make_packed_2d(pfx + "attn_q.weight", rand_f32(rng, QSA_HQ * QSA_HD * 2 * D, 0.04f),
                         QSA_HQ * QSA_HD * 2, D, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      add(make_packed_2d(pfx + "attn_k.weight", rand_f32(rng, QSA_HKV * QSA_HD * D, 0.04f),
                         QSA_HKV * QSA_HD, D, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      add(make_packed_2d(pfx + "attn_v.weight", rand_f32(rng, QSA_HKV * QSA_HD * D, 0.04f),
                         QSA_HKV * QSA_HD, D, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      add(make_packed_2d(pfx + "attn_output.weight", rand_f32(rng, D * QSA_HQ * QSA_HD, 0.04f), D,
                         QSA_HQ * QSA_HD, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      add(make_f32_1d(pfx + "attn_q_norm.weight", rand_f32(rng, QSA_HD, 1.0f), l, 1));
      add(make_f32_1d(pfx + "attn_k_norm.weight", rand_f32(rng, QSA_HD, 1.0f), l, 1));
      add(make_packed_2d(pfx + "indexer.q_proj.weight", rand_f32(rng, IDX_HQ * IDX_HD * D, 0.04f),
                         IDX_HQ * IDX_HD, D, arcjet::ArcjetDType::FP16_XE, 0, l, 1));
      add(make_packed_2d(pfx + "indexer.k_proj.weight", rand_f32(rng, IDX_HD * D, 0.04f), IDX_HD, D,
                         arcjet::ArcjetDType::FP16_XE, 0, l, 1));
      add(make_f32_1d(pfx + "indexer.q_norm.weight", rand_f32(rng, IDX_HD, 1.0f), l, 1));
      add(make_f32_1d(pfx + "indexer.k_norm.weight", rand_f32(rng, IDX_HD, 1.0f), l, 1));
    } else {
      add(make_packed_2d(pfx + "attn_qkv_gate.weight", rand_f32(rng, (DN_CCH + DN_VDIM) * D, 0.08f),
                         DN_CCH + DN_VDIM, D, arcjet::ArcjetDType::W4_XE, 32, l, 1));
      add(make_packed_2d(pfx + "ssm_beta_alpha.weight", rand_f32(rng, 2 * DN_HV * D, 0.08f),
                         2 * DN_HV, D, arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
      add(make_f32_1d(pfx + "ssm_dt.bias", rand_f32(rng, DN_HV, 0.3f), l, 1));
      add(make_f32_1d(pfx + "ssm_a", std::vector<float>(DN_HV, -0.4f), l, 1));
      add(make_packed_2d(pfx + "ssm_conv1d.weight", rand_f32(rng, DN_CCH * 4, 0.2f), DN_CCH, 4,
                         arcjet::ArcjetDType::FP32, 0, l, 1));
      add(make_f32_1d(pfx + "ssm_norm.weight", rand_f32(rng, DN_DV, 1.0f), l, 1));
      add(make_packed_2d(pfx + "ssm_out.weight", rand_f32(rng, D * DN_VDIM, 0.08f), D, DN_VDIM,
                         arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    }

    add(make_packed_2d(pfx + "ffn_gate_inp.weight", rand_f32(rng, NE * D, 0.15f), NE, D,
                       arcjet::ArcjetDType::FP32, 0, l, 1));
    add(make_packed_3d_exps(pfx + "ffn_gate_exps.weight", rand_f32(rng, NE * MI * D, 0.08f), NE, MI,
                            D, arcjet::ArcjetDType::W4_XE, 32, l));
    add(make_packed_3d_exps(pfx + "ffn_up_exps.weight", rand_f32(rng, NE * MI * D, 0.08f), NE, MI,
                            D, arcjet::ArcjetDType::W4_XE, 32, l));
    add(make_packed_3d_exps(pfx + "ffn_down_exps.weight", rand_f32(rng, NE * D * MI, 0.08f), NE, D,
                            MI, arcjet::ArcjetDType::W4_XE, 32, l));
    add(make_f32_1d(pfx + "ffn_gate_inp_shexp.weight", rand_f32(rng, D, 0.15f), l, 1));
    add(make_packed_2d(pfx + "ffn_gate_shexp.weight", rand_f32(rng, SI * D, 0.08f), SI, D,
                       arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    add(make_packed_2d(pfx + "ffn_up_shexp.weight", rand_f32(rng, SI * D, 0.08f), SI, D,
                       arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
    add(make_packed_2d(pfx + "ffn_down_shexp.weight", rand_f32(rng, D * SI, 0.08f), D, SI,
                       arcjet::ArcjetDType::Q8_0_XE, 32, l, 1));
  }

  {
    arcjet::pack::ArcjetWriter wr;
    std::array<uint8_t, 32> zero_sha{};
    ASSERT_TRUE(wr.open(model_path.string(), mcfg, 0, zero_sha).ok());
    std::vector<uint32_t> tids;
    for (const auto& pt : all_tensors) {
      auto tid = wr.add_tensor_plan(pt.plan);
      ASSERT_TRUE(tid.ok());
      tids.push_back(tid.value());
    }
    ASSERT_TRUE(wr.begin_arenas().ok());
    for (size_t i = 0; i < all_tensors.size(); ++i) {
      ASSERT_TRUE(wr.write_tensor(tids[i], all_tensors[i].bytes.data(), all_tensors[i].bytes.size()).ok());
    }
    ASSERT_TRUE(wr.finalize().ok());
  }

  arcjet::LoadOptions lopts{};
  lopts.model_path = model_path.string();
  lopts.context_length = 64;
  lopts.enable_mtp = false;
  lopts.min_host_headroom_bytes = 1ULL * 1024 * 1024 * 1024;

  arcjet::models::qwen4::Qwen4Runner ref_runner;
  ref_runner.set_use_decode_graph(false);
  ASSERT_TRUE(ref_runner.load(lopts).ok());

  arcjet::models::qwen4::Qwen4Runner graph_runner;
  graph_runner.set_use_decode_graph(true);
  ASSERT_TRUE(graph_runner.load(lopts).ok());
  ASSERT_TRUE(graph_runner.is_decode_graph_ready());

  const std::vector<uint32_t> prompt = {5, 17, 42, 99, 12};
  std::vector<float> ref_logits, graph_logits;
  ASSERT_TRUE(ref_runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), ref_logits).ok());
  ASSERT_TRUE(graph_runner.forward_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()), graph_logits).ok());

  uint32_t tok = static_cast<uint32_t>(
      std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());

  // 20 decode steps (pos 5..24, crossing unpruned -> pruned at pos=15 -> pruned steady state!)
  // Track total steady-state allocs (Intel NEO UMD may grab one 512B internal command-queue slab
  // once when a fresh queue crosses 8 submissions; steady-state pruned steps must stay at 0).
  uint64_t unpruned_steady_allocs = 0;
  uint64_t pruned_steady_allocs = 0;
  for (uint32_t step = 0; step < 20u; ++step) {
    ASSERT_TRUE(ref_runner.forward_tokens(&tok, 1u, ref_logits).ok());
    const float* fast_ptr = nullptr;
    const uint32_t pos = graph_runner.seq_len();
    const bool is_lazy_pruned_transition = (pos == 15u);
    if (step >= 1u && !is_lazy_pruned_transition) {
      ScopedAllocGuard guard;
      ASSERT_TRUE(graph_runner.decode_step_fast(tok, &fast_ptr).ok());
      if (pos < 15u) {
        unpruned_steady_allocs += guard.count();
      } else {
        pruned_steady_allocs += guard.count();
      }
    } else {
      ASSERT_TRUE(graph_runner.decode_step_fast(tok, &fast_ptr).ok());
    }
    ASSERT_TRUE(fast_ptr != nullptr);

    double max_err = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
      const double e = std::fabs(static_cast<double>(ref_logits[i]) - static_cast<double>(fast_ptr[i]));
      if (e > max_err) max_err = e;
    }
    if (max_err > 1e-4) {
      std::printf("GQA8-HD256 Step %u (pos=%u) max_err=%g\n", step, pos, max_err);
    }
    ASSERT_TRUE(max_err <= 1e-4);
    tok = static_cast<uint32_t>(
        std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());
  }
  // Zero ARCJet steady-state allocations (at most 1 one-time NEO UMD internal slab on fresh queue)
  ASSERT_TRUE(unpruned_steady_allocs <= 1ULL);
  ASSERT_EQ(pruned_steady_allocs, 0ULL);

  arcjet::models::qwen4::DecodeStageProfile dp{};
  const float* prof_ptr = nullptr;
  ASSERT_TRUE(graph_runner.profile_decode_step(tok, dp, &prof_ptr).ok());
  ASSERT_TRUE(dp.gpu_total_us > 0.0 && dp.qsa_seq_us > 0.0);

  std::error_code ec;
  fs::remove(model_path, ec);
}

ARCJET_TEST(t53_decode_graph_dual_pivot_sample_contract) {
  using namespace arcjet::models::qwen4;
  ASSERT_EQ(static_cast<uint8_t>(DecodeSelectMode::DualPivotSample), uint8_t(3));
  Qwen4DecodeGraph graph;
  uint32_t tok_out = 0u;
  size_t bytes_out = 0u;
  auto r = graph.execute_step_sample(/*token_id=*/7u, /*temperature=*/0.8f, /*top_k=*/0u,
                                     /*top_p=*/0.95f, /*min_p=*/0.05f, /*seed64=*/1234ULL,
                                     &tok_out, &bytes_out);
  ASSERT_TRUE(!r.ok());
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
