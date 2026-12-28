#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "decode_graph.h"
#include "mtp_runner.h"
#include "state.h"
#include "test_harness.h"
#include "weights.h"
#include "xe_screened_lm_head.h"
#include "xe_seq_v16.h"

namespace {

using namespace arcjet;
using namespace arcjet::models::qwen4;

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

ARCJET_TEST(dynamic_draft_bonus_tracker) {
  constexpr uint32_t kVocab = 2000u;
  constexpr uint32_t kStaticCount = 16u;
  std::vector<uint32_t> static_ids(kStaticCount);
  for (uint32_t i = 0u; i < kStaticCount; ++i) static_ids[i] = i * 2u;

  DynamicDraftBonusTracker tr;
  tr.init(kVocab, static_ids.data(), kStaticCount);
  ASSERT_EQ(tr.static_rows(), kStaticCount);
  ASSERT_EQ(tr.total_logit_rows(), kStaticCount + DynamicDraftBonusTracker::kCapacity);
  ASSERT_EQ(tr.active_bonus_count(), 0u);
  for (uint32_t j = 0u; j < DynamicDraftBonusTracker::kCapacity; ++j) {
    ASSERT_EQ(tr.bonus_ids()[j], xe::gemv::kScreenedInvalidTokenId);
    ASSERT_EQ(tr.vocab_map()[kStaticCount + j], xe::gemv::kScreenedInvalidTokenId);
  }
  for (uint32_t id : static_ids) {
    ASSERT_TRUE(tr.contains(id));
  }
  ASSERT_TRUE(!tr.contains(101u));

  // First sync adds only non-static unique tokens + extra_token (initial sync triggers full scan).
  std::vector<uint32_t> hist = {0u, 2u, 101u, 103u, 101u, 105u};
  bool rewound = false;
  ASSERT_TRUE(tr.sync_history(hist.data(), hist.size(), /*slot_base=*/0u, &rewound, 107u));
  ASSERT_TRUE(rewound);
  ASSERT_EQ(tr.active_bonus_count(), 4u);
  ASSERT_EQ(tr.bonus_ids()[0], 101u);
  ASSERT_EQ(tr.bonus_ids()[1], 103u);
  ASSERT_EQ(tr.bonus_ids()[2], 105u);
  ASSERT_EQ(tr.bonus_ids()[3], 107u);
  ASSERT_EQ(tr.bonus_ids()[4], xe::gemv::kScreenedInvalidTokenId);
  ASSERT_EQ(tr.vocab_map()[kStaticCount + 3u], 107u);
  ASSERT_TRUE(tr.contains(107u));

  // Re-syncing identical history + already-seen extra_token is a no-op (returns false).
  ASSERT_TRUE(!tr.sync_history(hist.data(), hist.size(), /*slot_base=*/0u, &rewound, 107u));
  ASSERT_TRUE(!rewound);

  // Fill beyond 512 capacity and verify FIFO eviction + contains() consistency.
  for (uint32_t t = 200u; t < 200u + 600u; ++t) {
    hist.push_back(t);
  }
  ASSERT_TRUE(tr.sync_history(hist.data(), hist.size(), /*slot_base=*/0u, &rewound));
  ASSERT_TRUE(!rewound);
  ASSERT_EQ(tr.active_bonus_count(), DynamicDraftBonusTracker::kCapacity);
  ASSERT_TRUE(!tr.contains(101u));  // Evicted by FIFO wrap
  ASSERT_TRUE(tr.contains(799u));   // Most recent retained

  // Switching slot_base triggers clean reset (out_rewound == true).
  std::vector<uint32_t> hist2 = {901u, 903u};
  ASSERT_TRUE(tr.sync_history(hist2.data(), hist2.size(), /*slot_base=*/1024u, &rewound));
  ASSERT_TRUE(rewound);
  ASSERT_EQ(tr.active_bonus_count(), 2u);
  ASSERT_TRUE(tr.contains(901u));
  ASSERT_TRUE(tr.contains(903u));
  ASSERT_TRUE(!tr.contains(799u));
  ASSERT_EQ(tr.bonus_ids()[2], xe::gemv::kScreenedInvalidTokenId);

  // v1.6 T07 cold-review fix: overflow-safe word count + contains() bounds guard.
  ASSERT_EQ(DynamicDraftBonusTracker::bitset_words_for(0u), 0u);
  ASSERT_EQ(DynamicDraftBonusTracker::bitset_words_for(1u), 1u);
  ASSERT_EQ(DynamicDraftBonusTracker::bitset_words_for(64u), 1u);
  ASSERT_EQ(DynamicDraftBonusTracker::bitset_words_for(65u), 2u);
  ASSERT_EQ(DynamicDraftBonusTracker::bitset_words_for(0xFFFFFFF5u), 67108864u);
  DynamicDraftBonusTracker empty;
  ASSERT_TRUE(!empty.contains(0u));
  empty.init(64u, nullptr, 0u);
  ASSERT_TRUE(!empty.contains(0u));
  ASSERT_TRUE(!empty.contains(63u));
  ASSERT_TRUE(!empty.contains(64u));
  ASSERT_TRUE(!empty.contains(0xFFFFFFFFu));
}

ARCJET_TEST(bf16_recurrent_arena_budget) {
  ArcjetModelConfig cfg{};
  cfg.num_hidden_layers = 40u;
  cfg.full_attention_interval = 4u;  // 30 DeltaNet + 10 QSA layers
  cfg.hidden_size = 2048u;
  cfg.hc_count = 4u;
  cfg.deltanet_num_k_heads = 16u;
  cfg.deltanet_head_k_dim = 128u;
  cfg.deltanet_num_v_heads = 32u;
  cfg.deltanet_head_v_dim = 128u;

  const uint64_t fp32_bytes = Qwen4State::compute_recurrent_arena_bytes(cfg, false);
  const uint64_t bf16_bytes = Qwen4State::compute_recurrent_arena_bytes(cfg, true);

  // 30 DeltaNet layers * 32 * 128 * 128 * 2 bytes saved == 30 MiB exact savings.
  constexpr uint64_t kExpectedSaving = 30ULL * 32ULL * 128ULL * 128ULL * 2ULL;
  ASSERT_EQ(fp32_bytes - bf16_bytes, kExpectedSaving);
  ASSERT_TRUE(bf16_bytes > 30ULL * 1024ULL * 1024ULL);
  ASSERT_TRUE(bf16_bytes < 36ULL * 1024ULL * 1024ULL);
}

ARCJET_TEST(screened_lm_head_gating) {
  // DecodeGraph gating: FullLogits (--score), DualPivotSample, HeadHiddenOnly, top_k=0/>64,
  // and compute_z_all MUST bypass screened LM head (return 0).
  ASSERT_EQ(decode_graph_screened_top_k(DecodeSelectMode::FullLogits, 1u, false), 0u);
  ASSERT_EQ(decode_graph_screened_top_k(DecodeSelectMode::DualPivotSample, 40u, false), 0u);
  ASSERT_EQ(decode_graph_screened_top_k(DecodeSelectMode::HeadHiddenOnly, 1u, false), 0u);
  ASSERT_EQ(decode_graph_screened_top_k(DecodeSelectMode::Greedy, 1u, true), 0u);
  ASSERT_EQ(decode_graph_screened_top_k(DecodeSelectMode::TopK, 0u, false), 0u);
  ASSERT_EQ(decode_graph_screened_top_k(DecodeSelectMode::TopK, 65u, false), 0u);
  ASSERT_EQ(decode_graph_screened_top_k(DecodeSelectMode::TopK, 40u, true), 0u);

  // Eligible decode modes: Greedy -> 1, TopK 1..64 -> top_k.
  ASSERT_EQ(decode_graph_screened_top_k(DecodeSelectMode::Greedy, 0u, false), 1u);
  ASSERT_EQ(decode_graph_screened_top_k(DecodeSelectMode::TopK, 1u, false), 1u);
  ASSERT_EQ(decode_graph_screened_top_k(DecodeSelectMode::TopK, 40u, false), 40u);
  ASSERT_EQ(decode_graph_screened_top_k(DecodeSelectMode::TopK, 64u, false), 64u);

  // MTP Verify gating (typed VerifyReadoutMode enum; cold-review fix):
  constexpr VerifyReadoutMode kFull = VerifyReadoutMode::kFullLogits;
  constexpr VerifyReadoutMode kGreedy = VerifyReadoutMode::kGreedyArgmax;
  constexpr VerifyReadoutMode kSampled = VerifyReadoutMode::kPositionSampled;
  constexpr VerifyReadoutMode kWide = VerifyReadoutMode::kPositionSampledWide;
  constexpr VerifyReadoutMode kSparse = VerifyReadoutMode::kSparseTopK;
  ASSERT_EQ(mtp_verify_screened_top_k(0u, kGreedy, 1u), 0u);
  ASSERT_EQ(mtp_verify_screened_top_k(9u, kGreedy, 1u), 0u);
  ASSERT_EQ(mtp_verify_screened_top_k(4u, kFull, 1u), 0u);
  ASSERT_EQ(mtp_verify_screened_top_k(4u, kWide, 40u), 0u);
  ASSERT_EQ(mtp_verify_screened_top_k(4u, kSampled, 0u), 0u);
  ASSERT_EQ(mtp_verify_screened_top_k(4u, kSampled, 64u), 0u);   // requested_top_k >= 64 bypass
  ASSERT_EQ(mtp_verify_screened_top_k(4u, kSampled, 65u), 0u);
  ASSERT_EQ(mtp_verify_screened_top_k(4u, kSparse, 64u), 0u);    // bypass at 64
  ASSERT_EQ(mtp_verify_screened_top_k(4u, kSparse, 65u), 0u);

  ASSERT_EQ(mtp_verify_screened_top_k(1u, kGreedy, 0u), 1u);
  ASSERT_EQ(mtp_verify_screened_top_k(5u, kGreedy, 0u), 1u);
  ASSERT_EQ(mtp_verify_screened_top_k(8u, kGreedy, 0u), 1u);
  // Sampled/sparse verify requests screen_k = requested_top_k + 1 (forced rescue uses slot
  // screen_k - 1 so true top-K is never evicted); 2 <= requested_top_k <= 63.
  ASSERT_EQ(mtp_verify_screened_top_k(5u, kSampled, 2u), 3u);
  ASSERT_EQ(mtp_verify_screened_top_k(5u, kSampled, 40u), 41u);
  ASSERT_EQ(mtp_verify_screened_top_k(5u, kSampled, 63u), xe::gemv::kScreenedMaxTopK);
  ASSERT_EQ(mtp_verify_screened_top_k(5u, kSparse, 40u), 41u);
  ASSERT_EQ(mtp_verify_screened_top_k(5u, kSampled, 1u), 1u);
  // min_p > 0 always bypasses the screened head.
  ASSERT_EQ(mtp_verify_screened_top_k(5u, kSampled, 40u, 0.05f), 0u);
  ASSERT_EQ(mtp_verify_screened_top_k(5u, kGreedy, 1u, 0.05f), 0u);
  // Missing forced-row-id buffers fall back to unscreened LM head whenever screen_k > 1.
  ASSERT_EQ(mtp_verify_screened_top_k(5u, kSampled, 40u, 0.0f, /*forced_rows_available=*/false), 0u);
  ASSERT_EQ(mtp_verify_screened_top_k(5u, kSparse, 2u, 0.0f, false), 0u);
  ASSERT_EQ(mtp_verify_screened_top_k(5u, kGreedy, 1u, 0.0f, false), 1u);
  ASSERT_EQ(mtp_verify_screened_top_k(5u, kSampled, 1u, 0.0f, false), 1u);
}

ARCJET_TEST(v16_adaptive_k_calibration) {
  // Legacy default constructors remain untouched.
  const AdaptiveKCostModel legacy_v1{};
  const AdaptiveKCostModelV2 legacy_v2{};
  ASSERT_TRUE(legacy_v1.m5_cliff_ms == 0.0);
  ASSERT_TRUE(std::abs(legacy_v2.verify_ms_ref[1] - 43.8) < 1e-6);
  ASSERT_TRUE(std::abs(legacy_v2.verify_ms_ref[5] - 90.0) < 1e-6);

  // v1.6 calibrated anchors (Arc Pro 140T DRIVER=xe, default-on HI6 + QSA I8/radix):
  // measured short-context verify wall M=1..5 = 37 / 55 / 58 / 68 / 92 ms.
  const AdaptiveKCostModelV2 v16_v2 = v16_adaptive_k_cost_model_v2(false, true, false, true);
  const double measured[6] = {0.0, 37.0, 55.0, 58.0, 68.0, 92.0};
  for (uint32_t m = 1u; m <= 5u; ++m) {
    ASSERT_TRUE(std::abs(adaptive_k_v2_verify_ms(m, 2048u, v16_v2) - measured[m]) < 1e-6);
  }
  // Opt-in MTP XMX verify measured slower at M=5 on this build -> never lowers M=5 cost.
  const AdaptiveKCostModelV2 v16_v2_xmx = v16_adaptive_k_cost_model_v2(true, true, false, true);
  ASSERT_TRUE(adaptive_k_v2_verify_ms(5u, 2048u, v16_v2_xmx) >
              adaptive_k_v2_verify_ms(5u, 2048u, v16_v2));
  // Union-aware V1 model captures the measured M=5 cliff (92 ms vs 68 ms at M=4) and predicts
  // M=2 (K=1) near the measured ~55 ms (not ~49.7 ms).
  const AdaptiveKCostModel v16_v1 = v16_adaptive_k_cost_model(false, true, true, true);
  ASSERT_TRUE(adaptive_k_verify_ms(5u, 2048u, v16_v1) - adaptive_k_verify_ms(4u, 2048u, v16_v1) >
              15.0);
  ASSERT_TRUE(std::abs(adaptive_k_verify_ms(2u, 2048u, v16_v1) - 55.0) < 0.5);

  // A freshly created parked slot starts with the calibrated v1.6 cost models.
  MtpParkedState parked{};
  ASSERT_TRUE(std::abs(adaptive_k_v2_verify_ms(1u, 2048u, parked.adaptive.cost_model_v2()) -
                       37.0) < 1e-6);
  ASSERT_TRUE(std::abs(adaptive_k_verify_ms(2u, 2048u, parked.adaptive.cost_model()) - 55.0) <
              0.5);

  // K=0 at very low acceptance; K=3 at high acceptance with the measured M=5 cliff; K=4 when
  // the M=5 cliff is absent; capped to K<=3 at long context.
  AdaptiveKPolicyCaps caps{};
  caps.max_k = 4u;
  caps.long_ctx_threshold = 65536u;
  caps.long_ctx_max_k = 3u;
  caps.allow_zero = true;

  ASSERT_EQ(adaptive_k_select(0.05, 2048u, v16_v1, caps), 0u);
  ASSERT_EQ(adaptive_k_select(0.90, 2048u, v16_v1, caps), 3u);
  AdaptiveKCostModel no_cliff = v16_v1;
  no_cliff.m5_cliff_ms = 0.0;
  ASSERT_EQ(adaptive_k_select(0.90, 2048u, no_cliff, caps), 4u);
  ASSERT_TRUE(adaptive_k_select(0.90, 65536u, v16_v1, caps) <= 3u);

  const std::array<double, 5> high_p = {0.0, 0.92, 0.85, 0.78, 0.72};
  const std::array<double, 5> low_p = {0.0, 0.10, 0.05, 0.02, 0.01};
  ASSERT_EQ(adaptive_k_v2_select(low_p, 2048u, v16_v2, caps), 0u);
  ASSERT_EQ(adaptive_k_v2_select(high_p, 2048u, v16_v2, caps), 3u);
  AdaptiveKCostModelV2 cheap_m5 = v16_v2;
  cheap_m5.verify_ms_ref[5] = 55.0;
  ASSERT_EQ(adaptive_k_v2_select(high_p, 2048u, cheap_m5, caps), 4u);
}

ARCJET_TEST(screened_lm_head_sizing_and_watermark_clamp) {
  // Exact Screened LM Head sizing for Qwen4-35B-A3B output.weight (248320 x 2048, g32):
  // raw W8_XE = 540,344,320 B; HI6 packed host peak = 452,935,680 B (packed 421,150,720 + temp
  // res_sq/w_sq 31,784,960); HI6 device arena = 421,150,720 B.
  constexpr uint32_t V = 248320u;
  constexpr uint32_t K = 2048u;
  constexpr uint64_t kRaw = 540344320ULL;
  ASSERT_EQ(qwen4_hi6_sidecar_device_bytes(V, K, 32u), 421150720ULL);
  ASSERT_EQ(qwen4_hi6_pack_peak_host_bytes(V, K, 32u), 452935680ULL);
  ASSERT_EQ(qwen4_screened_lm_head_host_peak_bytes(V, K, 32u, kRaw, true, false),
            kRaw + 452935680ULL);
  // Combined host temp peak + new GPU arena bytes ~= 1.32 GiB must be checked before raw alloc.
  const uint64_t need = qwen4_screened_lm_head_host_peak_bytes(V, K, 32u, kRaw, true, false) +
                        qwen4_hi6_sidecar_device_bytes(V, K, 32u);
  ASSERT_EQ(need, 1414430720ULL);
  ASSERT_TRUE(need > (1250ULL << 20));  // clearly over 1 GiB temp+arena
  ASSERT_EQ(qwen4_screened_lm_head_host_peak_bytes(0u, K, 32u, kRaw, true, false), 0ULL);
  ASSERT_EQ(qwen4_hi6_sidecar_device_bytes(V, K, 64u), 0ULL);
  ASSERT_TRUE(qwen4_proxy3_sidecar_device_bytes(V, K) > 0ULL);
  ASSERT_TRUE(qwen4_proxy3_pack_peak_host_bytes(V, K) > 0ULL);

  // Watermark clamp preserves valid prefix pools: min(built, new_pos / 4).
  ASSERT_EQ(Qwen4State::clamp_i8_watermark(12u, 40u, 4u), 10u);
  ASSERT_EQ(Qwen4State::clamp_i8_watermark(3u, 40u, 4u), 3u);
  ASSERT_EQ(Qwen4State::clamp_i8_watermark(12u, 39u, 4u), 9u);
  ASSERT_EQ(Qwen4State::clamp_i8_watermark(12u, 0u, 4u), 0u);

  MtpSlotState slot_state{};
  ASSERT_EQ(slot_state.i8_built_pools, 0u);
}

ARCJET_TEST(env_aliases_and_parsers) {
  // v1.6 T07: multi-WG radix top-k defaults ON; explicit false/value overrides still honored.
  ASSERT_TRUE(parse_qsa_radix_topk_env(nullptr));
  ASSERT_TRUE(!parse_qsa_radix_topk_env(nullptr, false));
  ASSERT_TRUE(parse_qsa_radix_topk_env("1", false));
  ASSERT_TRUE(parse_qsa_radix_topk_env("TRUE", false));
  ASSERT_TRUE(!parse_qsa_radix_topk_env("0", true));

  ASSERT_TRUE(!parse_draft_bonus_rows_env(nullptr, false));
  ASSERT_TRUE(parse_draft_bonus_rows_env("on", false));
  ASSERT_TRUE(!parse_draft_bonus_rows_env("false", true));

  {
    ScopedEnv e1("ARCJET_LM_HEAD_PROXY3", nullptr);
    ScopedEnv e2("ARCJET_LM_HEAD_PROXY", "1");
    ASSERT_TRUE(xe::gemv::lm_head_proxy3_enabled());
  }
  {
    ScopedEnv e1("ARCJET_LM_HEAD_PROXY3", "0");
    ScopedEnv e2("ARCJET_LM_HEAD_PROXY", "1");
    ASSERT_TRUE(!xe::gemv::lm_head_proxy3_enabled());
  }
  {
    ScopedEnv e1("ARCJET_HC_FUSE_MIX_NORM", nullptr);
    ScopedEnv e2("ARCJET_HC_FUSED_Q8", "1");
    ASSERT_TRUE(xe::seq::hc_mix_norm_fused_enabled());
  }
  {
    ScopedEnv e1("ARCJET_HC_FUSE_MIX_NORM", "0");
    ScopedEnv e2("ARCJET_HC_FUSED_Q8", "1");
    ASSERT_TRUE(!xe::seq::hc_mix_norm_fused_enabled());
  }
}

}  // namespace

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
