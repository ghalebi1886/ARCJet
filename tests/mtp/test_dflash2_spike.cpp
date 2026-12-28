// Ticket 07 (v15): DFlash2 drafter spike -- host tests (CPU only, no device, no NAS).
#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "copy_block.h"
#include "dflash2_config.h"
#include "dflash2_reference.h"
#include "dflash2_seam.h"
#include "dflash2_weights.h"
#include "mtp_runner.h"

namespace {

using namespace arcjet::models::qwen4;

const char kRealDflash2ConfigJson[] = R"DFCFG({
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "initializer_range": 0.02,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "attention_dropout": 0.0,
  "is_causal": true,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "max_window_layers": 5,
  "rope_theta": 10000000,
  "partial_rotary_factor": 1.0,
  "rope_scaling": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": false
  },
  "rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": false
  },
  "rope_is_neox_style": true,
  "is_neox_style": true,
  "attention_sink_bias": false,
  "pad_token_id": null,
  "bos_token_id": null,
  "eos_token_id": null,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [
      19,
      23,
      27,
      31,
      35
    ],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": [
    "DFlash2DraftModel"
  ],
  "torch_dtype": "bfloat16",
  "specforge_artifact": {
    "format": "sglang",
    "version": 1,
    "converter_version": 1,
    "sglang_commit": "c19e9c7d19a873498c4fee1d789596c1a2b6e6f0"
  },
  "dtype": "bfloat16"
})DFCFG";

bool replace_once(std::string* s, const std::string& from, const std::string& to) {
  const size_t pos = s->find(from);
  if (pos == std::string::npos) return false;
  s->replace(pos, from.size(), to);
  return true;
}

std::vector<uint8_t> wrap_header(const std::string& json) {
  std::vector<uint8_t> out(8u + json.size());
  const uint64_t n = static_cast<uint64_t>(json.size());
  for (uint32_t i = 0u; i < 8u; ++i) out[i] = static_cast<uint8_t>((n >> (8u * i)) & 0xFFu);
  if (!json.empty()) std::memcpy(out.data() + 8, json.data(), json.size());
  return out;
}

const Dflash2ExpectedTensor* find_expected(const std::vector<Dflash2ExpectedTensor>& v,
                                           const char* name) {
  for (const auto& e : v) {
    if (e.name == name) return &e;
  }
  return nullptr;
}

std::string build_manifest_json(const std::vector<Dflash2ExpectedTensor>& expected,
                                uint64_t* total_bytes_out) {
  std::ostringstream oss;
  oss << "{\"__metadata__\":{\"format\":\"pt\"}";
  uint64_t off = 0ULL;
  for (const auto& e : expected) {
    uint64_t numel = 1ULL;
    for (uint32_t d : e.shape) numel *= static_cast<uint64_t>(d);
    const uint64_t bytes = numel * 2ULL;
    oss << ",\"" << e.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (size_t i = 0u; i < e.shape.size(); ++i) {
      if (i != 0u) oss << ",";
      oss << e.shape[i];
    }
    oss << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
    off += bytes;
  }
  oss << "}";
  if (total_bytes_out != nullptr) *total_bytes_out = off;
  return oss.str();
}

class MockV1Provider final : public DFlash2DraftProvider {
 public:
  bool ready() const noexcept override { return ready_; }
  uint32_t propose_block(const float* h_backbone,
                         uint32_t cur_tok,
                         uint32_t k,
                         uint32_t* out_drafts) override {
    (void)h_backbone;
    last_cur_ = cur_tok;
    ++calls_;
    if (out_drafts == nullptr || k == 0u) return 0u;
    const uint32_t n = std::min<uint32_t>(3u, k);
    for (uint32_t i = 0u; i < n; ++i) out_drafts[i] = 11u + i;
    return n;
  }
  bool ready_ = true;
  uint32_t last_cur_ = 0u;
  uint32_t calls_ = 0u;
};

class MockV2Provider final : public DFlash2DraftProvider {
 public:
  bool ready() const noexcept override { return is_ready; }
  uint32_t propose_block(const float* h_backbone,
                         uint32_t cur_tok,
                         uint32_t k,
                         uint32_t* out_drafts) override {
    (void)h_backbone;
    (void)cur_tok;
    (void)k;
    (void)out_drafts;
    return 0u;
  }
  uint32_t max_block_drafts() const noexcept override { return cap; }
  bool wants_taps() const noexcept override { return want_taps; }
  uint32_t propose_block_v2(const Dflash2BlockRequest& req, Dflash2BlockResult& out) override {
    last_max_drafts = req.max_drafts;
    ++v2_calls;
    if (return_override != 0u) return return_override;
    const uint32_t n = std::min<uint32_t>(req.max_drafts, cap);
    for (uint32_t i = 0u; i < n; ++i) out.tokens[i] = inject_bad ? 999u : (100u + i);
    out.candidate_count = cand_count;
    return n;
  }
  bool is_ready = true;
  uint32_t cap = 7u;
  bool want_taps = true;
  uint32_t last_max_drafts = 0u;
  uint32_t v2_calls = 0u;
  uint32_t return_override = 0u;
  uint32_t cand_count = 0u;
  bool inject_bad = false;
};

const char* plan_reason(const Dflash2StepPlan& p) { return p.reason; }

std::vector<float> make_taps_rows(uint32_t rows, uint32_t H, uint32_t seed_offset, float scale) {
  std::vector<float> v(static_cast<size_t>(rows) * 5u * H);
  for (uint32_t r = 0u; r < rows; ++r) {
    for (uint32_t s = 0u; s < 5u; ++s) {
      for (uint32_t d = 0u; d < H; ++d) {
        const float base =
            static_cast<float>((r + 1u + seed_offset) * 7u + s * 3u + d + 1u) * 0.03125f;
        v[(static_cast<size_t>(r) * 5u + s) * H + d] = base * scale;
      }
    }
  }
  return v;
}

class RefBlockProvider final : public DFlash2DraftProvider {
 public:
  RefBlockProvider(const Dflash2RefDims& dims, const Dflash2RefWeights& weights)
      : hidden_(dims.hidden_size), drafter_(dims, weights) {}
  bool ready() const noexcept override { return drafter_.valid(); }
  uint32_t max_block_drafts() const noexcept override { return 7u; }
  bool wants_taps() const noexcept override { return true; }
  uint32_t propose_block(const float* h_backbone,
                         uint32_t cur_tok,
                         uint32_t k,
                         uint32_t* out_drafts) override {
    (void)h_backbone;
    (void)cur_tok;
    (void)k;
    (void)out_drafts;
    return 0u;
  }
  uint32_t propose_block_v2(const Dflash2BlockRequest& req, Dflash2BlockResult& out) override {
    if (req.tap_count != 5u || req.tap_rows == 0u) return 0u;
    std::vector<float> concat(static_cast<size_t>(req.tap_rows) * 5u * hidden_);
    for (uint32_t r = 0u; r < req.tap_rows; ++r) {
      for (uint32_t s = 0u; s < 5u; ++s) {
        const float* src = req.taps[s] + static_cast<size_t>(r) * hidden_;
        std::copy(src, src + hidden_,
                  concat.data() + (static_cast<size_t>(r) * 5u + s) * hidden_);
      }
    }
    if (!drafter_.append_context(concat.data(), req.tap_rows, req.tap_positions)) return 0u;
    return drafter_.propose_block(req.anchor_token, req.anchor_position, req.max_drafts,
                                  out.tokens);
  }

 private:
  uint32_t hidden_;
  Dflash2RefDrafter drafter_;
};

}  // namespace

// ============================================================================
// 1. Config parse + validation + tap mapping
// ============================================================================
ARCJET_TEST(dflash2_config_parse_real_and_validation) {
  const size_t len = sizeof(kRealDflash2ConfigJson) - 1u;
  auto parsed = parse_dflash2_config_json(kRealDflash2ConfigJson, len);
  ASSERT_TRUE(parsed.ok());
  const Dflash2Config cfg = parsed.value();
  ASSERT_EQ(cfg.num_hidden_layers, 5u);
  ASSERT_EQ(cfg.hidden_size, 2048u);
  ASSERT_EQ(cfg.intermediate_size, 6144u);
  ASSERT_EQ(cfg.vocab_size, 248320u);
  ASSERT_EQ(cfg.max_position_embeddings, 1048576u);
  ASSERT_EQ(cfg.num_attention_heads, 16u);
  ASSERT_EQ(cfg.num_key_value_heads, 2u);
  ASSERT_EQ(cfg.head_dim, 128u);
  ASSERT_EQ(cfg.sliding_window, 2048u);
  ASSERT_EQ(cfg.block_size, 8u);
  ASSERT_EQ(cfg.mask_token_id, 248077u);
  ASSERT_EQ(cfg.conv_kernel_size, 2u);
  ASSERT_EQ(cfg.conv_group_size, 16u);
  ASSERT_EQ(cfg.selector_rank, 256u);
  ASSERT_EQ(cfg.selector_top_k, 16u);
  ASSERT_NEAR(cfg.rms_norm_eps, 1e-6, 1e-12);
  ASSERT_NEAR(cfg.rope_theta, 10000000.0, 1.0);
  ASSERT_TRUE(cfg.rope_is_neox_style);
  ASSERT_TRUE(!cfg.tie_word_embeddings);
  ASSERT_TRUE(!cfg.has_embed_tokens);
  ASSERT_TRUE(!cfg.final_logit_softcapping_set);
  ASSERT_TRUE(!cfg.attention_sink_bias);
  ASSERT_TRUE(!cfg.attention_value_scale_set);
  ASSERT_TRUE(cfg.attention_mode == "gqa");
  ASSERT_EQ(cfg.target_layer_ids[0], 19u);
  ASSERT_EQ(cfg.target_layer_ids[1], 23u);
  ASSERT_EQ(cfg.target_layer_ids[2], 27u);
  ASSERT_EQ(cfg.target_layer_ids[3], 31u);
  ASSERT_EQ(cfg.target_layer_ids[4], 35u);
  ASSERT_EQ(cfg.max_block_drafts(), 7u);
  ASSERT_EQ(cfg.conv_num_groups(), 128u);
  ASSERT_EQ(cfg.conv_projection_rows(), 512u);
  ASSERT_EQ(cfg.kv_dim(), 256ULL);
  ASSERT_TRUE(validate_dflash2_config(cfg).ok());
  ASSERT_TRUE(validate_dflash2_config(Dflash2Config{}).ok());

  // Malformed JSON / missing dflash_config.
  ASSERT_TRUE(!parse_dflash2_config_json(nullptr, 0u).ok());
  ASSERT_TRUE(!parse_dflash2_config_json("{", 1u).ok());
  ASSERT_TRUE(!parse_dflash2_config_json("[1,2]", 5u).ok());
  {
    std::string s(kRealDflash2ConfigJson);
    ASSERT_TRUE(replace_once(&s, "\"dflash_config\"", "\"x_dflash_config\""));
    ASSERT_TRUE(!parse_dflash2_config_json(s.data(), s.size()).ok());
  }

  // Semantic mutations parse but fail validation.
  {
    std::string s(kRealDflash2ConfigJson);
    ASSERT_TRUE(replace_once(&s, "\"hidden_size\": 2048", "\"hidden_size\": 1024"));
    auto p = parse_dflash2_config_json(s.data(), s.size());
    ASSERT_TRUE(p.ok());
    ASSERT_TRUE(!validate_dflash2_config(p.value()).ok());
  }
  {
    std::string s(kRealDflash2ConfigJson);
    ASSERT_TRUE(replace_once(&s, "\n      19,", "\n      18,"));
    auto p = parse_dflash2_config_json(s.data(), s.size());
    ASSERT_TRUE(p.ok());
    ASSERT_TRUE(!validate_dflash2_config(p.value()).ok());
  }
  {
    std::string s(kRealDflash2ConfigJson);
    ASSERT_TRUE(replace_once(&s, "\"output_multiplier\": 1.0", "\"output_multiplier\": 2.0"));
    auto p = parse_dflash2_config_json(s.data(), s.size());
    ASSERT_TRUE(p.ok());
    ASSERT_TRUE(!validate_dflash2_config(p.value()).ok());
  }
  {
    std::string s(kRealDflash2ConfigJson);
    ASSERT_TRUE(replace_once(&s, "\"attention_mode\": \"gqa\"", "\"attention_mode\": \"mla\""));
    auto p = parse_dflash2_config_json(s.data(), s.size());
    ASSERT_TRUE(p.ok());
    ASSERT_TRUE(!validate_dflash2_config(p.value()).ok());
  }
  {
    std::string s(kRealDflash2ConfigJson);
    ASSERT_TRUE(replace_once(&s, "\"final_logit_softcapping\": null",
                             "\"final_logit_softcapping\": 30.0"));
    auto p = parse_dflash2_config_json(s.data(), s.size());
    ASSERT_TRUE(p.ok());
    ASSERT_TRUE(!validate_dflash2_config(p.value()).ok());
  }
  {
    std::string s(kRealDflash2ConfigJson);
    ASSERT_TRUE(replace_once(&s, "\"block_size\": 8,\n    \"target_layer_ids\"",
                             "\"block_size\": 4,\n    \"target_layer_ids\""));
    auto p = parse_dflash2_config_json(s.data(), s.size());
    ASSERT_TRUE(p.ok());
    ASSERT_TRUE(!validate_dflash2_config(p.value()).ok());
  }
  {
    std::string s(kRealDflash2ConfigJson);
    ASSERT_TRUE(replace_once(&s, "\"rope_is_neox_style\": true", "\"rope_is_neox_style\": false"));
    auto p = parse_dflash2_config_json(s.data(), s.size());
    ASSERT_TRUE(p.ok());
    ASSERT_TRUE(!validate_dflash2_config(p.value()).ok());
  }

  // Tap slot mapping: capture layer = target layer id + 1.
  uint32_t slot = 99u;
  ASSERT_TRUE(dflash2_tap_slot_for_attention_layer(20u, &slot));
  ASSERT_EQ(slot, 0u);
  ASSERT_TRUE(dflash2_tap_slot_for_attention_layer(24u, &slot));
  ASSERT_EQ(slot, 1u);
  ASSERT_TRUE(dflash2_tap_slot_for_attention_layer(28u, &slot));
  ASSERT_EQ(slot, 2u);
  ASSERT_TRUE(dflash2_tap_slot_for_attention_layer(32u, &slot));
  ASSERT_EQ(slot, 3u);
  ASSERT_TRUE(dflash2_tap_slot_for_attention_layer(36u, &slot));
  ASSERT_EQ(slot, 4u);
  slot = 77u;
  ASSERT_TRUE(!dflash2_tap_slot_for_attention_layer(19u, &slot));
  ASSERT_TRUE(!dflash2_tap_slot_for_attention_layer(21u, &slot));
  ASSERT_TRUE(!dflash2_tap_slot_for_attention_layer(35u, &slot));
  ASSERT_TRUE(!dflash2_tap_slot_for_attention_layer(37u, &slot));
  ASSERT_TRUE(!dflash2_tap_slot_for_attention_layer(0u, &slot));
  ASSERT_EQ(slot, 77u);
}

// ============================================================================
// 2. Draft provider env parser + seam v2 defaults/wrapper
// ============================================================================
ARCJET_TEST(dflash2_env_and_seam_v2) {
  {
    auto r = parse_draft_provider_env(nullptr);
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(r.value(), DraftProviderKind::kMtp);
  }
  ASSERT_TRUE(parse_draft_provider_env("").ok());
  ASSERT_EQ(parse_draft_provider_env("").value(), DraftProviderKind::kMtp);
  {
    auto r = parse_draft_provider_env("mtp");
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(r.value(), DraftProviderKind::kMtp);
  }
  ASSERT_EQ(parse_draft_provider_env("MTP").value(), DraftProviderKind::kMtp);
  {
    auto r = parse_draft_provider_env("dflash2");
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(r.value(), DraftProviderKind::kDflash2);
  }
  ASSERT_EQ(parse_draft_provider_env("DFLASH2").value(), DraftProviderKind::kDflash2);
  ASSERT_EQ(parse_draft_provider_env("Dflash2").value(), DraftProviderKind::kDflash2);
  for (const char* bad : {"dflash", "dflash3", " mtp", "mtp ", "gpu", "1"}) {
    auto r = parse_draft_provider_env(bad);
    ASSERT_TRUE(!r.ok());
    ASSERT_TRUE(r.error() == arcjet::ErrorCode::INVALID_ARGUMENT);
  }

  // v1 provider keeps working: new virtuals default to 4 / no taps / 0 v2 proposals.
  MockV1Provider v1;
  ASSERT_TRUE(v1.ready());
  ASSERT_EQ(v1.max_block_drafts(), 4u);
  ASSERT_TRUE(!v1.wants_taps());
  Dflash2BlockRequest req{};
  req.max_drafts = 7u;
  Dflash2BlockResult res{};
  ASSERT_EQ(v1.propose_block_v2(req, res), 0u);
  uint32_t v1_out[4] = {};
  ASSERT_EQ(try_dflash2_propose(&v1, nullptr, 55u, 4u, 200u, v1_out), 3u);
  ASSERT_EQ(v1_out[0], 11u);
  ASSERT_EQ(v1_out[2], 13u);
  ASSERT_EQ(v1.last_cur_, 55u);
  ASSERT_EQ(v1.calls_, 1u);
  res.count = 9u;
  ASSERT_EQ(try_dflash2_propose_v2(&v1, req, res, 200u), 0u);
  ASSERT_EQ(res.count, 0u);

  // v2 provider: default clamp/validation paths.
  std::vector<float> tap_store(5u * 2u * 8u, 0.25f);
  Dflash2BlockRequest v2req{};
  for (uint32_t s = 0u; s < 5u; ++s) v2req.taps[s] = tap_store.data() + s * 16u;
  v2req.tap_count = 5u;
  v2req.tap_rows = 2u;
  v2req.anchor_token = 3u;
  v2req.anchor_position = 10u;
  v2req.max_drafts = 7u;

  MockV2Provider v2;
  uint32_t got = try_dflash2_propose_v2(&v2, v2req, res, 200u);
  ASSERT_EQ(got, 7u);
  ASSERT_EQ(res.count, 7u);
  ASSERT_EQ(res.tokens[0], 100u);
  ASSERT_EQ(res.tokens[6], 106u);
  ASSERT_EQ(v2.last_max_drafts, 7u);
  ASSERT_EQ(v2.v2_calls, 1u);

  Dflash2BlockRequest req9 = v2req;
  req9.max_drafts = 9u;
  got = try_dflash2_propose_v2(&v2, req9, res, 200u);
  ASSERT_EQ(got, 7u);
  ASSERT_EQ(v2.last_max_drafts, 7u);

  Dflash2BlockRequest req3 = v2req;
  req3.max_drafts = 3u;
  got = try_dflash2_propose_v2(&v2, req3, res, 200u);
  ASSERT_EQ(got, 3u);
  ASSERT_EQ(res.count, 3u);
  ASSERT_EQ(v2.last_max_drafts, 3u);

  // Failure paths always clear out and never call the provider.
  const uint32_t calls_before = v2.v2_calls;
  res.count = 5u;
  Dflash2BlockRequest req0 = v2req;
  req0.max_drafts = 0u;
  ASSERT_EQ(try_dflash2_propose_v2(&v2, req0, res, 200u), 0u);
  ASSERT_EQ(res.count, 0u);
  ASSERT_EQ(v2.v2_calls, calls_before);

  res.count = 5u;
  ASSERT_EQ(try_dflash2_propose_v2(nullptr, v2req, res, 200u), 0u);
  ASSERT_EQ(res.count, 0u);

  v2.is_ready = false;
  res.count = 5u;
  ASSERT_EQ(try_dflash2_propose_v2(&v2, v2req, res, 200u), 0u);
  ASSERT_EQ(res.count, 0u);
  v2.is_ready = true;

  Dflash2BlockRequest bad_taps = v2req;
  bad_taps.tap_count = 4u;
  res.count = 5u;
  ASSERT_EQ(try_dflash2_propose_v2(&v2, bad_taps, res, 200u), 0u);
  ASSERT_EQ(res.count, 0u);
  ASSERT_EQ(v2.v2_calls, calls_before);

  bad_taps = v2req;
  bad_taps.taps[2] = nullptr;
  ASSERT_EQ(try_dflash2_propose_v2(&v2, bad_taps, res, 200u), 0u);
  ASSERT_EQ(res.count, 0u);
  ASSERT_EQ(v2.v2_calls, calls_before);

  Dflash2BlockRequest zero_rows = v2req;
  zero_rows.tap_rows = 0u;
  zero_rows.taps[0] = nullptr;
  zero_rows.taps[1] = nullptr;
  zero_rows.taps[2] = nullptr;
  zero_rows.taps[3] = nullptr;
  zero_rows.taps[4] = nullptr;
  ASSERT_EQ(try_dflash2_propose_v2(&v2, zero_rows, res, 200u), 7u);
  ASSERT_EQ(res.count, 7u);

  v2.return_override = 8u;
  res.count = 5u;
  ASSERT_EQ(try_dflash2_propose_v2(&v2, req3, res, 200u), 0u);
  ASSERT_EQ(res.count, 0u);
  v2.return_override = 0u;

  v2.inject_bad = true;
  res.count = 5u;
  ASSERT_EQ(try_dflash2_propose_v2(&v2, v2req, res, 200u), 0u);
  ASSERT_EQ(res.count, 0u);
  v2.inject_bad = false;

  v2.cand_count = 17u;
  res.count = 5u;
  ASSERT_EQ(try_dflash2_propose_v2(&v2, v2req, res, 200u), 0u);
  ASSERT_EQ(res.count, 0u);
  v2.cand_count = 16u;
  ASSERT_EQ(try_dflash2_propose_v2(&v2, v2req, res, 200u), 7u);
  ASSERT_EQ(res.candidate_count, 16u);
  v2.cand_count = 0u;

  // Provider capacity clamp (4) and no-taps provider.
  v2.cap = 4u;
  ASSERT_EQ(try_dflash2_propose_v2(&v2, v2req, res, 200u), 4u);
  ASSERT_EQ(v2.last_max_drafts, 4u);
  v2.cap = 7u;
  v2.want_taps = false;
  Dflash2BlockRequest no_taps_req{};
  no_taps_req.max_drafts = 5u;
  no_taps_req.anchor_token = 1u;
  no_taps_req.anchor_position = 4u;
  ASSERT_EQ(try_dflash2_propose_v2(&v2, no_taps_req, res, 200u), 5u);
  ASSERT_EQ(res.count, 5u);
}

// ============================================================================
// 3. Step plan gating
// ============================================================================
ARCJET_TEST(dflash2_step_plan_gating) {
  ASSERT_EQ(kDflash2MaxTaps, 5u);
  ASSERT_EQ(kDflash2MaxBlockDrafts, 7u);
  ASSERT_EQ(kDflash2MaxSelectorTopK, 16u);
  ASSERT_EQ(kDflash2NarrowMaxDrafts, 4u);
  ASSERT_EQ(dflash2_clamp_drafts(0u, 7u), 0u);
  ASSERT_EQ(dflash2_clamp_drafts(7u, 0u), 0u);
  ASSERT_EQ(dflash2_clamp_drafts(7u, 4u), 4u);
  ASSERT_EQ(dflash2_clamp_drafts(7u, 9u), 7u);
  ASSERT_EQ(dflash2_clamp_drafts(3u, 7u), 3u);
  ASSERT_EQ(dflash2_clamp_drafts(7u, 7u), 7u);
  ASSERT_EQ(dflash2_clamp_drafts(9u, 7u), 7u);

  Dflash2StepPlan p = plan_dflash2_step(false, true, false, false, true, 100u, 4u, 7u);
  ASSERT_TRUE(!p.use_v2);
  ASSERT_EQ(p.drafts, 0u);
  ASSERT_TRUE(std::strcmp(plan_reason(p), "provider_not_ready") == 0);

  p = plan_dflash2_step(true, true, false, true, true, 100u, 4u, 7u);
  ASSERT_TRUE(!p.use_v2);
  ASSERT_TRUE(std::strcmp(plan_reason(p), "constrained") == 0);

  p = plan_dflash2_step(true, true, true, false, true, 100u, 4u, 7u);
  ASSERT_TRUE(!p.use_v2);
  ASSERT_TRUE(std::strcmp(plan_reason(p), "lookup_hit") == 0);

  p = plan_dflash2_step(true, false, false, false, true, 100u, 4u, 7u);
  ASSERT_TRUE(!p.use_v2);
  ASSERT_TRUE(std::strcmp(plan_reason(p), "missing_taps") == 0);

  p = plan_dflash2_step(true, true, false, false, true, 1u, 4u, 7u);
  ASSERT_TRUE(!p.use_v2);
  ASSERT_EQ(p.drafts, 0u);
  ASSERT_TRUE(std::strcmp(plan_reason(p), "no_remaining_tokens") == 0);

  p = plan_dflash2_step(true, true, false, false, true, 0u, 4u, 7u);
  ASSERT_TRUE(!p.use_v2);
  ASSERT_TRUE(std::strcmp(plan_reason(p), "no_remaining_tokens") == 0);

  p = plan_dflash2_step(true, true, false, false, true, 100u, 4u, 0u);
  ASSERT_TRUE(!p.use_v2);
  ASSERT_TRUE(std::strcmp(plan_reason(p), "no_drafts") == 0);

  // Narrow verify caps M <= 5, i.e. 4 drafts.
  p = plan_dflash2_step(true, true, false, false, false, 100u, 7u, 7u);
  ASSERT_TRUE(p.use_v2);
  ASSERT_EQ(p.drafts, 4u);
  ASSERT_EQ(p.verify_rows(), 5u);
  ASSERT_TRUE(std::strcmp(plan_reason(p), "ok_narrow") == 0);

  // Wide verify supports M = 8 (len 7 rung).
  p = plan_dflash2_step(true, true, false, false, true, 100u, 7u, 7u);
  ASSERT_TRUE(p.use_v2);
  ASSERT_EQ(p.drafts, 7u);
  ASSERT_EQ(p.verify_rows(), 8u);
  ASSERT_TRUE(std::strcmp(plan_reason(p), "ok_wide") == 0);

  p = plan_dflash2_step(true, true, false, false, true, 100u, 2u, 7u);
  ASSERT_TRUE(p.use_v2);
  ASSERT_EQ(p.drafts, 2u);
  ASSERT_EQ(p.verify_rows(), 3u);

  p = plan_dflash2_step(true, true, false, false, true, 100u, 7u, 9u);
  ASSERT_TRUE(p.use_v2);
  ASSERT_EQ(p.drafts, 7u);

  p = plan_dflash2_step(true, true, false, false, true, 3u, 7u, 7u);
  ASSERT_TRUE(p.use_v2);
  ASSERT_EQ(p.drafts, 2u);
  ASSERT_EQ(p.verify_rows(), 3u);

  p = plan_dflash2_step(true, true, false, false, true, 2u, 7u, 7u);
  ASSERT_TRUE(p.use_v2);
  ASSERT_EQ(p.drafts, 1u);
  ASSERT_EQ(p.verify_rows(), 2u);
}

// ============================================================================
// 4. Safetensors manifest parse + validate
// ============================================================================
ARCJET_TEST(dflash2_manifest_parse_and_validate) {
  const Dflash2Config cfg{};
  const std::vector<Dflash2ExpectedTensor> expected = dflash2_expected_tensors(cfg);
  ASSERT_EQ(static_cast<uint32_t>(expected.size()), 81u);
  uint64_t sum_params = 0ULL;
  for (const auto& e : expected) {
    uint64_t n = 1ULL;
    for (uint32_t d : e.shape) n *= static_cast<uint64_t>(d);
    sum_params += n;
    ASSERT_TRUE(e.dtype == Dflash2TensorDtype::kBF16);
  }
  ASSERT_EQ(sum_params, 395158784ULL);

  const Dflash2ExpectedTensor* fc = find_expected(expected, "fc.weight");
  ASSERT_TRUE(fc != nullptr);
  ASSERT_TRUE(fc->shape == std::vector<uint32_t>({2048u, 10240u}));
  const Dflash2ExpectedTensor* pred =
      find_expected(expected, "candidate_selector.predecessor_codebook");
  ASSERT_TRUE(pred != nullptr);
  ASSERT_TRUE(pred->shape == std::vector<uint32_t>({248320u, 256u}));
  const Dflash2ExpectedTensor* vp = find_expected(expected, "layers.4.self_attn.v_proj.weight");
  ASSERT_TRUE(vp != nullptr);
  ASSERT_TRUE(vp->shape == std::vector<uint32_t>({256u, 2048u}));
  const Dflash2ExpectedTensor* convp =
      find_expected(expected, "layers.0.mlp_conv.kernel_projection.weight");
  ASSERT_TRUE(convp != nullptr);
  ASSERT_TRUE(convp->shape == std::vector<uint32_t>({512u, 2048u}));
  const Dflash2ExpectedTensor* base = find_expected(expected, "layers.3.mlp_conv.base_kernel");
  ASSERT_TRUE(base != nullptr);
  ASSERT_TRUE(base->shape == std::vector<uint32_t>({2u, 2u, 2048u}));
  ASSERT_TRUE(find_expected(expected, "norm.weight") != nullptr);
  ASSERT_TRUE(find_expected(expected, "hidden_norm.weight") != nullptr);

  uint64_t total_bytes = 0ULL;
  const std::string manifest_json = build_manifest_json(expected, &total_bytes);
  ASSERT_EQ(total_bytes, 790317568ULL);
  const std::vector<uint8_t> hdr_bytes = wrap_header(manifest_json);
  auto parsed = parse_dflash2_safetensors_header(hdr_bytes.data(), hdr_bytes.size());
  ASSERT_TRUE(parsed.ok());
  Dflash2SafetensorsHeader header = parsed.value();
  ASSERT_EQ(static_cast<uint32_t>(header.tensors.size()), 81u);
  ASSERT_EQ(header.header_size, static_cast<uint64_t>(manifest_json.size()));
  ASSERT_EQ(header.data_base, 8ULL + static_cast<uint64_t>(manifest_json.size()));
  const Dflash2TensorInfo* fc_info = header.find("fc.weight");
  ASSERT_TRUE(fc_info != nullptr);
  ASSERT_TRUE(fc_info->dtype == Dflash2TensorDtype::kBF16);
  ASSERT_EQ(fc_info->numel(), 2048ULL * 10240ULL);
  ASSERT_EQ(fc_info->nbytes(), 2048ULL * 10240ULL * 2ULL);
  ASSERT_TRUE(fc_info->shape == std::vector<uint32_t>({2048u, 10240u}));

  auto valid = validate_dflash2_manifest(header, cfg);
  ASSERT_TRUE(valid.ok());
  const Dflash2ManifestStats st = valid.value();
  ASSERT_EQ(st.tensor_count, 81u);
  ASSERT_EQ(st.total_params, 395158784ULL);
  ASSERT_EQ(st.total_data_bytes, 790317568ULL);
  ASSERT_EQ(st.layer_params, 246519040ULL);
  ASSERT_EQ(st.fc_params, 20971520ULL);
  ASSERT_EQ(st.norm_params, 4096ULL);
  ASSERT_EQ(st.selector_proj_params, 524288ULL);
  ASSERT_EQ(st.codebook_params, 127139840ULL);

  // Parse negatives.
  ASSERT_TRUE(!parse_dflash2_safetensors_header(nullptr, 0u).ok());
  {
    const uint8_t shortbuf[4] = {1, 2, 3, 4};
    ASSERT_TRUE(!parse_dflash2_safetensors_header(shortbuf, 4u).ok());
    uint8_t zero_len[8] = {};
    ASSERT_TRUE(!parse_dflash2_safetensors_header(zero_len, 8u).ok());
    uint8_t huge_len[8] = {0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00};
    ASSERT_TRUE(!parse_dflash2_safetensors_header(huge_len, 8u).ok());
    uint8_t over_len[16] = {100, 0, 0, 0, 0, 0, 0, 0};
    std::memset(over_len + 8, ' ', 8);
    ASSERT_TRUE(!parse_dflash2_safetensors_header(over_len, 16u).ok());
  }
  auto parse_json_bytes = [](const std::string& json) {
    const std::vector<uint8_t> b = wrap_header(json);
    return parse_dflash2_safetensors_header(b.data(), b.size());
  };
  ASSERT_TRUE(!parse_json_bytes("{bad").ok());
  ASSERT_TRUE(!parse_json_bytes("[1,2]").ok());
  ASSERT_TRUE(!parse_json_bytes("{\"t\":{\"shape\":[1],\"data_offsets\":[0,2]}}").ok());
  ASSERT_TRUE(!parse_json_bytes("{\"t\":{\"dtype\":\"BF16\",\"shape\":[1.5],\"data_offsets\":[0,2]}}").ok());
  ASSERT_TRUE(!parse_json_bytes("{\"t\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0]}}").ok());
  ASSERT_TRUE(!parse_json_bytes("{\"t\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[4,2]}}").ok());
  ASSERT_TRUE(!parse_json_bytes("{\"t\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]},\"t\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[2,4]}}").ok());
  ASSERT_TRUE(!parse_json_bytes("{\"__metadata__\":[1]}").ok());

  // Validate negatives via header mutation.
  {
    Dflash2SafetensorsHeader h = header;
    h.tensors.pop_back();
    ASSERT_TRUE(!validate_dflash2_manifest(h, cfg).ok());
  }
  {
    Dflash2SafetensorsHeader h = header;
    h.tensors[5].shape = {1u, 2u};
    ASSERT_TRUE(!validate_dflash2_manifest(h, cfg).ok());
  }
  {
    Dflash2SafetensorsHeader h = header;
    h.tensors[5].dtype = Dflash2TensorDtype::kF16;
    h.tensors[5].dtype_name = "F16";
    ASSERT_TRUE(!validate_dflash2_manifest(h, cfg).ok());
  }
  {
    Dflash2SafetensorsHeader h = header;
    Dflash2TensorInfo* p = nullptr;
    Dflash2TensorInfo* s = nullptr;
    for (auto& t : h.tensors) {
      if (t.name == "candidate_selector.predecessor_codebook") p = &t;
      if (t.name == "candidate_selector.successor_codebook") s = &t;
    }
    ASSERT_TRUE(p != nullptr && s != nullptr);
    p->data_begin = s->data_begin;
    p->data_end = s->data_end;
    ASSERT_TRUE(!validate_dflash2_manifest(h, cfg).ok());
  }
  {
    Dflash2SafetensorsHeader h = header;
    Dflash2TensorInfo* f = nullptr;
    for (auto& t : h.tensors) {
      if (t.name == "fc.weight") f = &t;
    }
    ASSERT_TRUE(f != nullptr);
    f->data_begin += 2ULL;
    f->data_end += 2ULL;
    ASSERT_TRUE(!validate_dflash2_manifest(h, cfg).ok());
  }
  {
    Dflash2SafetensorsHeader h = header;
    Dflash2TensorInfo bogus;
    bogus.name = "bogus.weight";
    bogus.dtype = Dflash2TensorDtype::kBF16;
    bogus.dtype_name = "BF16";
    bogus.shape = {1u};
    bogus.data_begin = 0ULL;
    bogus.data_end = 2ULL;
    h.tensors.push_back(bogus);
    ASSERT_TRUE(!validate_dflash2_manifest(h, cfg).ok());
  }

  // File read test with a tiny synthetic checkpoint.
  const std::string tiny_json =
      "{\"__metadata__\":{\"format\":\"pt\"},\"a\":{\"dtype\":\"BF16\",\"shape\":[2,2],"
      "\"data_offsets\":[0,8]},\"b\":{\"dtype\":\"F32\",\"shape\":[1],"
      "\"data_offsets\":[8,12]}}";
  const std::vector<uint8_t> tiny_hdr = wrap_header(tiny_json);
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "arcjet_dflash2_spike_manifest_test.safetensors";
  std::error_code ec;
  std::filesystem::remove(path, ec);
  {
    std::ofstream f(path, std::ios::binary);
    ASSERT_TRUE(f.good());
    f.write(reinterpret_cast<const char*>(tiny_hdr.data()),
            static_cast<std::streamsize>(tiny_hdr.size()));
    const char zeros[12] = {};
    f.write(zeros, 12);
  }
  uint64_t file_size = 0ULL;
  auto rd = read_dflash2_safetensors_header(path.string(), &file_size);
  ASSERT_TRUE(rd.ok());
  ASSERT_EQ(file_size, static_cast<uint64_t>(tiny_hdr.size()) + 12ULL);
  ASSERT_EQ(static_cast<uint32_t>(rd.value().tensors.size()), 2u);
  const Dflash2TensorInfo* ta = rd.value().find("a");
  ASSERT_TRUE(ta != nullptr);
  ASSERT_TRUE(ta->dtype == Dflash2TensorDtype::kBF16);
  ASSERT_TRUE(ta->shape == std::vector<uint32_t>({2u, 2u}));
  const Dflash2TensorInfo* tb = rd.value().find("b");
  ASSERT_TRUE(tb != nullptr);
  ASSERT_TRUE(tb->dtype == Dflash2TensorDtype::kF32);
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(tiny_hdr.data()),
            static_cast<std::streamsize>(tiny_hdr.size()));
    const char zeros[4] = {};
    f.write(zeros, 4);  // needs 12 bytes of tensor data
  }
  ASSERT_TRUE(!read_dflash2_safetensors_header(path.string()).ok());
  std::filesystem::remove(path, ec);
  ASSERT_TRUE(!read_dflash2_safetensors_header(path.string() + ".missing").ok());
}

// ============================================================================
// 5. Memory, window, and latency model
// ============================================================================
ARCJET_TEST(dflash2_memory_and_latency_plan) {
  const Dflash2Config cfg{};
  const Dflash2ParamCounts pc = dflash2_param_counts(cfg);
  ASSERT_EQ(pc.layer_params, 246519040ULL);
  ASSERT_EQ(pc.fc_params, 20971520ULL);
  ASSERT_EQ(pc.norm_params, 4096ULL);
  ASSERT_EQ(pc.selector_proj_params, 524288ULL);
  ASSERT_EQ(pc.codebook_params, 127139840ULL);
  ASSERT_EQ(pc.total_params(), 395158784ULL);

  ASSERT_NEAR(dflash2_bytes_per_param(Dflash2StorageDtype::kBF16), 2.0, 1e-12);
  ASSERT_NEAR(dflash2_bytes_per_param(Dflash2StorageDtype::kFP16), 2.0, 1e-12);
  ASSERT_NEAR(dflash2_bytes_per_param(Dflash2StorageDtype::kW8XE), 1.0625, 1e-12);
  ASSERT_NEAR(dflash2_bytes_per_param(Dflash2StorageDtype::kW4XE), 0.5625, 1e-12);

  const Dflash2MemoryPlan m = dflash2_memory_plan(cfg, Dflash2StorageDtype::kBF16, 2048u);
  ASSERT_EQ(m.total_bf16_bytes, 790317568ULL);
  ASSERT_EQ(m.layer_bf16_bytes, 493038080ULL);
  ASSERT_EQ(m.fc_bf16_bytes, 41943040ULL);
  ASSERT_EQ(m.codebook_bf16_bytes, 254279680ULL);
  ASSERT_EQ(m.backbone_fc_selector_bf16_bytes, 536037888ULL);
  ASSERT_EQ(m.storage_weight_bytes, 790317568ULL);
  ASSERT_EQ(m.draft_kv_row_bytes, 5120ULL);
  ASSERT_EQ(m.draft_kv_ring_bytes, 10526720ULL);
  ASSERT_EQ(m.draft_kv_full_context_bytes_32k, 167772160ULL);
  ASSERT_TRUE(m.draft_kv_ring_bytes < m.draft_kv_full_context_bytes_32k);
  ASSERT_EQ(m.tap_capture_bytes_prefill_chunk, 83886080ULL);
  ASSERT_EQ(m.tap_capture_bytes_verify_m8, 327680ULL);
  ASSERT_EQ(m.codebook_gather_bytes_per_step, 121856ULL);

  const Dflash2MemoryPlan m8 = dflash2_memory_plan(cfg, Dflash2StorageDtype::kW8XE, 2048u);
  ASSERT_EQ(m8.storage_weight_bytes, 419856208ULL);
  const Dflash2MemoryPlan m4 = dflash2_memory_plan(cfg, Dflash2StorageDtype::kW4XE, 2048u);
  ASSERT_EQ(m4.storage_weight_bytes, 222276816ULL);

  const Dflash2WindowPlan w0 = plan_dflash2_window(cfg, 100u, 8u);
  ASSERT_EQ(w0.ring_capacity, 2056u);
  ASSERT_EQ(w0.visible_context_keys, 100u);
  ASSERT_EQ(w0.append_rows, 8u);
  ASSERT_TRUE(!w0.wraps);
  const Dflash2WindowPlan w1 = plan_dflash2_window(cfg, 2048u, 8u);
  ASSERT_EQ(w1.visible_context_keys, 2048u);
  ASSERT_TRUE(w1.wraps);
  const Dflash2WindowPlan w2 = plan_dflash2_window(cfg, 3000u, 9000u);
  ASSERT_EQ(w2.visible_context_keys, 2048u);
  ASSERT_EQ(w2.append_rows, 2056u);
  ASSERT_TRUE(w2.wraps);
  const Dflash2WindowPlan w3 = plan_dflash2_window(cfg, 0u, 0u);
  ASSERT_EQ(w3.visible_context_keys, 0u);
  ASSERT_EQ(w3.append_rows, 0u);
  ASSERT_TRUE(!w3.wraps);

  const Dflash2CostModel cm{};
  const uint64_t bytes_bf16 = dflash2_draft_bytes_per_block(cfg, Dflash2StorageDtype::kBF16, cm);
  const uint64_t bytes_w8 = dflash2_draft_bytes_per_block(cfg, Dflash2StorageDtype::kW8XE, cm);
  const uint64_t bytes_w4 = dflash2_draft_bytes_per_block(cfg, Dflash2StorageDtype::kW4XE, cm);
  ASSERT_EQ(bytes_bf16, 594236928ULL);
  ASSERT_EQ(bytes_w8, 342969168ULL);
  ASSERT_EQ(bytes_w4, 208959696ULL);
  ASSERT_TRUE(bytes_w4 < bytes_w8);
  ASSERT_TRUE(bytes_w8 < bytes_bf16);

  const double ms_bf16 = dflash2_draft_latency_ms(cfg, Dflash2StorageDtype::kBF16, cm);
  const double ms_w8 = dflash2_draft_latency_ms(cfg, Dflash2StorageDtype::kW8XE, cm);
  const double ms_w4 = dflash2_draft_latency_ms(cfg, Dflash2StorageDtype::kW4XE, cm);
  ASSERT_NEAR(ms_bf16, static_cast<double>(bytes_bf16) / 93.51e6, 1e-6);
  ASSERT_NEAR(ms_w8, static_cast<double>(bytes_w8) / 93.51e6, 1e-6);
  ASSERT_NEAR(ms_w4, static_cast<double>(bytes_w4) / 93.51e6, 1e-6);
  ASSERT_NEAR(ms_bf16, 6.3548, 0.01);
  ASSERT_NEAR(ms_w8, 3.6677, 0.01);
  ASSERT_NEAR(ms_w4, 2.2346, 0.01);
  ASSERT_TRUE(ms_w4 < ms_w8);
  ASSERT_TRUE(ms_w8 < ms_bf16);
  ASSERT_TRUE(ms_w4 < 2.5);
  ASSERT_TRUE(ms_bf16 > 6.0);

  Dflash2CostModel half_eff{};
  half_eff.kernel_efficiency = 0.5;
  ASSERT_NEAR(dflash2_draft_latency_ms(cfg, Dflash2StorageDtype::kW4XE, half_eff), 2.0 * ms_w4, 1e-6);
  Dflash2CostModel zero_bw{};
  zero_bw.bandwidth_gbps = 0.0;
  ASSERT_EQ(dflash2_draft_latency_ms(cfg, Dflash2StorageDtype::kBF16, zero_bw), 0.0);

  // M = 8 verify row count exists only on the wide copy-block ladder (rung 7).
  ASSERT_EQ(copy_rows_for_len(7u), 8u);
  ASSERT_TRUE(copy_ladder_index(7u) < kCopyLadderRungs);
  ASSERT_TRUE(kCopyMaxRows >= 8u);
  ASSERT_EQ(copy_ladder_index(7u), 3u);
}

// ============================================================================
// 6. Reference helpers: rmsnorm, RoPE, grouped conv, selector pick
// ============================================================================
ARCJET_TEST(dflash2_reference_helpers_conv_rope_selector) {
  // RMSNorm.
  {
    const float x[8] = {3.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.0f, 4.0f};
    const float w1[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float out[8] = {};
    dflash2_ref_rmsnorm(x, w1, 2u, 4u, 0.0f, out);
    ASSERT_NEAR(out[0], 1.2, 1e-5);
    ASSERT_NEAR(out[1], 1.6, 1e-5);
    ASSERT_NEAR(out[2], 0.0, 1e-6);
    ASSERT_NEAR(out[3], 0.0, 1e-6);
    ASSERT_NEAR(out[6], 1.2, 1e-5);
    ASSERT_NEAR(out[7], 1.6, 1e-5);
    const float w2[4] = {2.0f, 1.0f, 1.0f, 1.0f};
    float out2[4] = {};
    dflash2_ref_rmsnorm(x, w2, 1u, 4u, 0.0f, out2);
    ASSERT_NEAR(out2[0], 2.4, 1e-5);
    ASSERT_NEAR(out2[1], 1.6, 1e-5);
    const float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float out3[4] = {};
    dflash2_ref_rmsnorm(ones, ones, 1u, 4u, 1e-6f, out3);
    ASSERT_NEAR(out3[0], 1.0 / std::sqrt(1.0 + 1e-6), 1e-5);
  }
  // RoPE neoX.
  {
    const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float out[4] = {};
    dflash2_ref_rope_neox_row(x, 1u, 4u, 0u, 10000.0, out);
    for (int i = 0; i < 4; ++i) ASSERT_NEAR(out[i], x[i], 1e-6);
    dflash2_ref_rope_neox_row(x, 1u, 4u, 1u, 10000.0, out);
    const double a0 = 1.0;
    const double a1 = 0.01;
    const double c0 = std::cos(a0);
    const double s0 = std::sin(a0);
    const double c1 = std::cos(a1);
    const double s1 = std::sin(a1);
    ASSERT_NEAR(out[0], 1.0 * c0 - 3.0 * s0, 1e-5);
    ASSERT_NEAR(out[2], 3.0 * c0 + 1.0 * s0, 1e-5);
    ASSERT_NEAR(out[1], 2.0 * c1 - 4.0 * s1, 1e-5);
    ASSERT_NEAR(out[3], 4.0 * c1 + 2.0 * s1, 1e-5);
    const float x2[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    float out2[8] = {};
    dflash2_ref_rope_neox_row(x2, 2u, 4u, 1u, 10000.0, out2);
    ASSERT_NEAR(out2[0], out[0], 1e-6);
    ASSERT_NEAR(out2[4], 5.0 * c0 - 7.0 * s0, 1e-5);
    ASSERT_NEAR(out2[6], 7.0 * c0 + 5.0 * s0, 1e-5);
  }
  // Conv projection layout: row r = side/tap/group flat index.
  {
    const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float w[8 * 4] = {};
    for (uint32_t r = 0u; r < 8u; ++r) w[r * 4u + (r % 4u)] = 1.0f;
    float deltas[8] = {};
    dflash2_ref_project_conv_deltas(x, 1u, 4u, w, 2u, 2u, deltas);
    for (uint32_t r = 0u; r < 8u; ++r) ASSERT_NEAR(deltas[r], x[r % 4u], 1e-6);
  }
  // Grouped dynamic causal conv.
  {
    const uint32_t H = 4u;
    const uint32_t K = 2u;
    const uint32_t G = 2u;
    const uint32_t rows = 3u;
    const float x[12] = {1.0f, 2.0f, 3.0f, 4.0f,
                         5.0f, 6.0f, 7.0f, 8.0f,
                         9.0f, 10.0f, 11.0f, 12.0f};
    float base[2 * 2 * 4] = {};
    for (uint32_t h = 0u; h < H; ++h) {
      base[h] = 1.0f;               // side 0, tap 0
      base[K * H + h] = 1.0f;       // side 1, tap 0
    }
    float deltas[3 * 2 * 2 * 2] = {};
    float out[12] = {};
    dflash2_ref_grouped_conv_side(x, rows, H, K, 2u, 0u, base, deltas, out);
    for (uint32_t i = 0u; i < 12u; ++i) ASSERT_NEAR(out[i], x[i], 1e-6);
    dflash2_ref_grouped_conv_side(x, rows, H, K, 2u, 1u, base, deltas, out);
    for (uint32_t i = 0u; i < 12u; ++i) ASSERT_NEAR(out[i], x[i], 1e-6);

    // Tap 1 only: row 0 has zero padding, rows p>=1 see x[p-1].
    float base_t1[2 * 2 * 4] = {};
    for (uint32_t h = 0u; h < H; ++h) base_t1[1u * H + h] = 1.0f;  // side 0, tap 1
    dflash2_ref_grouped_conv_side(x, rows, H, K, 2u, 0u, base_t1, deltas, out);
    for (uint32_t h = 0u; h < H; ++h) {
      ASSERT_NEAR(out[h], 0.0, 1e-6);
      ASSERT_NEAR(out[H + h], x[h], 1e-6);
      ASSERT_NEAR(out[2u * H + h], x[H + h], 1e-6);
    }

    // Group sharing + side separation + row0 zero pad for tap1.
    float base_zero[2 * 2 * 4] = {};
    float d2[3 * 2 * 2 * 2] = {};
    const uint32_t D = 2u * K * G;  // 8
    for (uint32_t p = 0u; p < rows; ++p) {
      d2[p * D + 0u] = static_cast<float>(p + 1u);  // side 0, tap 0, group 0
      d2[p * D + 1u] = 0.0f;                        // side 0, tap 0, group 1
      d2[p * D + 4u] = 5.0f;                        // side 1, tap 0, group 0
      d2[p * D + 2u] = 3.0f;                        // side 0, tap 1, group 0
      d2[p * D + 3u] = 0.0f;
    }
    dflash2_ref_grouped_conv_side(x, rows, H, K, 2u, 0u, base_zero, d2, out);
    // row 0: only t=0; group 0 (h=0,1) delta=1, group 1 (h=2,3) delta=0.
    ASSERT_NEAR(out[0], 1.0f * 1.0f, 1e-6);
    ASSERT_NEAR(out[1], 1.0f * 2.0f, 1e-6);
    ASSERT_NEAR(out[2], 0.0, 1e-6);
    ASSERT_NEAR(out[3], 0.0, 1e-6);
    // row 1: t=0 delta=2 on x[1], t=1 delta=3 on x[0]; group 0 only.
    ASSERT_NEAR(out[4], 2.0f * 5.0f + 3.0f * 1.0f, 1e-6);
    ASSERT_NEAR(out[5], 2.0f * 6.0f + 3.0f * 2.0f, 1e-6);
    ASSERT_NEAR(out[6], 0.0, 1e-6);
    ASSERT_NEAR(out[7], 0.0, 1e-6);
    // Side 1 uses its own deltas (t=0 delta=5) and no tap1 term.
    dflash2_ref_grouped_conv_side(x, rows, H, K, 2u, 1u, base_zero, d2, out);
    ASSERT_NEAR(out[0], 5.0f * 1.0f, 1e-6);
    ASSERT_NEAR(out[1], 5.0f * 2.0f, 1e-6);
    ASSERT_NEAR(out[2], 0.0, 1e-6);
    ASSERT_NEAR(out[4], 5.0f * 5.0f, 1e-6);
    ASSERT_NEAR(out[5], 5.0f * 6.0f, 1e-6);
  }
  // Selector pick: interaction flips the top-logit candidate; ties pick lower id.
  {
    const uint32_t V = 8u;
    const uint32_t R = 4u;
    std::vector<float> pred(V * R, 0.0f);
    std::vector<float> succ(V * R, 0.0f);
    pred[3u * R + 0u] = 1.0f;
    pred[3u * R + 1u] = 1.0f;
    pred[3u * R + 2u] = 1.0f;
    pred[3u * R + 3u] = 1.0f;
    succ[7u * R + 0u] = 10.0f;
    succ[7u * R + 2u] = 10.0f;
    const float hproj[R] = {1.0f, 0.0f, 1.0f, 0.0f};
    const uint32_t cands[3] = {5u, 2u, 7u};
    const float logits[3] = {10.0f, 9.0f, 8.0f};
    float score = 0.0f;
    const uint32_t pick = dflash2_ref_selector_pick(3u, hproj, cands, logits, 3u, pred.data(),
                                                    succ.data(), V, R, &score);
    ASSERT_EQ(pick, 7u);
    ASSERT_NEAR(score, 28.0, 1e-5);

    std::vector<float> zero_cb(V * R, 0.0f);
    float score2 = 0.0f;
    const uint32_t pick2 = dflash2_ref_selector_pick(3u, hproj, cands, logits, 3u, zero_cb.data(),
                                                     zero_cb.data(), V, R, &score2);
    ASSERT_EQ(pick2, 5u);
    ASSERT_NEAR(score2, 10.0, 1e-5);

    const uint32_t tie_cands[2] = {6u, 4u};
    const float tie_logits[2] = {5.0f, 5.0f};
    const uint32_t pick3 = dflash2_ref_selector_pick(0u, hproj, tie_cands, tie_logits, 2u,
                                                     zero_cb.data(), zero_cb.data(), V, R);
    ASSERT_EQ(pick3, 4u);
    ASSERT_EQ(dflash2_ref_selector_pick(8u, hproj, tie_cands, tie_logits, 2u, zero_cb.data(),
                                        zero_cb.data(), V, R),
              UINT32_MAX);
  }
}

// ============================================================================
// 7. Reference drafter end-to-end + seam v2 adapter
// ============================================================================
ARCJET_TEST(dflash2_reference_end_to_end_and_provider_adapter) {
  Dflash2RefDims dims{};
  const Dflash2RefWeights weights = make_dflash2_ref_weights(dims, 42u, false);
  Dflash2RefDrafter drafter(dims, weights);
  ASSERT_TRUE(drafter.valid());
  ASSERT_EQ(drafter.ring_capacity(), dims.sliding_window + dims.block_size);

  const uint32_t H = dims.hidden_size;
  const std::vector<float> ctx3 = make_taps_rows(3u, H, 0u, 1.0f);
  const uint32_t pos3[3] = {2u, 3u, 4u};
  ASSERT_TRUE(drafter.append_context(ctx3.data(), 3u, pos3));
  ASSERT_EQ(drafter.context_len(), 5u);
  ASSERT_EQ(drafter.ring_rows(), 3u);
  const std::vector<float> ctx1 = make_taps_rows(1u, H, 5u, 1.0f);
  ASSERT_TRUE(drafter.append_context(ctx1.data(), 1u, nullptr));
  ASSERT_EQ(drafter.context_len(), 6u);
  ASSERT_EQ(drafter.ring_rows(), 4u);

  uint32_t out7[kDflash2RefMaxProposals] = {};
  const uint32_t got = drafter.propose_block(5u, 6u, 7u, out7);
  ASSERT_EQ(got, 7u);
  for (uint32_t i = 0u; i < 7u; ++i) ASSERT_TRUE(out7[i] < dims.vocab_size);

  // Determinism.
  uint32_t out7b[kDflash2RefMaxProposals] = {};
  ASSERT_EQ(drafter.propose_block(5u, 6u, 7u, out7b), 7u);
  for (uint32_t i = 0u; i < 7u; ++i) ASSERT_EQ(out7b[i], out7[i]);

  // Prefix property: max_drafts=3 returns the first 3 of the full block.
  uint32_t out3[kDflash2RefMaxProposals] = {};
  ASSERT_EQ(drafter.propose_block(5u, 6u, 3u, out3), 3u);
  for (uint32_t i = 0u; i < 3u; ++i) ASSERT_EQ(out3[i], out7[i]);

  // Invalid args.
  ASSERT_EQ(drafter.propose_block(5u, 6u, 0u, out7b), 0u);
  ASSERT_EQ(drafter.propose_block(dims.vocab_size, 6u, 7u, out7b), 0u);
  ASSERT_EQ(drafter.propose_block(5u, 6u, 7u, nullptr), 0u);

  // Reset clears state; re-appending explicit positions yields identical proposals.
  drafter.reset();
  ASSERT_EQ(drafter.context_len(), 0u);
  ASSERT_EQ(drafter.ring_rows(), 0u);
  ASSERT_TRUE(drafter.append_context(ctx3.data(), 3u, pos3));
  ASSERT_TRUE(drafter.append_context(ctx1.data(), 1u, nullptr));
  uint32_t out7c[kDflash2RefMaxProposals] = {};
  ASSERT_EQ(drafter.propose_block(5u, 6u, 7u, out7c), 7u);
  for (uint32_t i = 0u; i < 7u; ++i) ASSERT_EQ(out7c[i], out7[i]);

  // Explicit positions {0,1} then nullptr == explicit {0,1,2}.
  {
    Dflash2RefDrafter da(dims, weights);
    Dflash2RefDrafter db(dims, weights);
    const std::vector<float> rows3 = make_taps_rows(3u, H, 0u, 1.0f);
    const uint32_t p01[2] = {0u, 1u};
    const uint32_t p012[3] = {0u, 1u, 2u};
    ASSERT_TRUE(da.append_context(rows3.data(), 2u, p01));
    ASSERT_TRUE(da.append_context(rows3.data() + 2u * 5u * H, 1u, nullptr));
    ASSERT_EQ(da.context_len(), 3u);
    ASSERT_TRUE(db.append_context(rows3.data(), 3u, p012));
    uint32_t oa[kDflash2RefMaxProposals] = {};
    uint32_t ob[kDflash2RefMaxProposals] = {};
    ASSERT_EQ(da.propose_block(2u, 3u, 7u, oa), 7u);
    ASSERT_EQ(db.propose_block(2u, 3u, 7u, ob), 7u);
    for (uint32_t i = 0u; i < 7u; ++i) ASSERT_EQ(oa[i], ob[i]);
  }

  // Context sensitivity (same seed, different context taps).
  {
    const std::vector<float> alt = make_taps_rows(4u, H, 9u, -1.5f);
    Dflash2RefDrafter dalt(dims, weights);
    const uint32_t alt_pos[4] = {2u, 3u, 4u, 5u};
    ASSERT_TRUE(dalt.append_context(alt.data(), 4u, alt_pos));
    uint32_t oalt[kDflash2RefMaxProposals] = {};
    ASSERT_EQ(dalt.propose_block(5u, 6u, 7u, oalt), 7u);
    bool differs = false;
    for (uint32_t i = 0u; i < 7u; ++i) {
      if (oalt[i] != out7[i]) differs = true;
    }
    ASSERT_TRUE(differs);
  }

  // Ring wrap + sliding-window visibility equivalence.
  {
    const uint32_t total_rows = 15u;
    const std::vector<float> big = make_taps_rows(total_rows, H, 0u, 1.0f);
    const size_t row_floats = static_cast<size_t>(5u * H);
    Dflash2RefDrafter wrap_drafter(dims, weights);
    const uint32_t p_first[10] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u};
    const uint32_t p_last[5] = {10u, 11u, 12u, 13u, 14u};
    ASSERT_TRUE(wrap_drafter.append_context(big.data(), 10u, p_first));
    ASSERT_TRUE(wrap_drafter.append_context(big.data() + 10u * row_floats, 5u, p_last));
    ASSERT_EQ(wrap_drafter.ring_rows(), 12u);
    ASSERT_EQ(wrap_drafter.context_len(), 15u);

    Dflash2RefDrafter fresh(dims, weights);
    const uint32_t p_visible[3] = {12u, 13u, 14u};
    ASSERT_TRUE(fresh.append_context(big.data() + 12u * row_floats, 3u, p_visible));
    uint32_t ow[kDflash2RefMaxProposals] = {};
    uint32_t of[kDflash2RefMaxProposals] = {};
    ASSERT_EQ(wrap_drafter.propose_block(3u, 15u, 7u, ow), 7u);
    ASSERT_EQ(fresh.propose_block(3u, 15u, 7u, of), 7u);
    for (uint32_t i = 0u; i < 7u; ++i) ASSERT_EQ(ow[i], of[i]);

    // Position 11 is exactly sliding_window (4) behind anchor_position 15 -> excluded.
    Dflash2RefDrafter boundary(dims, weights);
    const uint32_t p_b[4] = {11u, 12u, 13u, 14u};
    ASSERT_TRUE(boundary.append_context(big.data() + 11u * row_floats, 4u, p_b));
    uint32_t ob[kDflash2RefMaxProposals] = {};
    ASSERT_EQ(boundary.propose_block(3u, 15u, 7u, ob), 7u);
    for (uint32_t i = 0u; i < 7u; ++i) ASSERT_EQ(ob[i], of[i]);
  }

  // Identity-conv weight variant also runs deterministically.
  {
    const Dflash2RefWeights idw = make_dflash2_ref_weights(dims, 7u, true);
    Dflash2RefDrafter d(dims, idw);
    ASSERT_TRUE(d.append_context(ctx3.data(), 3u, pos3));
    uint32_t o1[kDflash2RefMaxProposals] = {};
    uint32_t o2[kDflash2RefMaxProposals] = {};
    ASSERT_EQ(d.propose_block(1u, 5u, 7u, o1), 7u);
    ASSERT_EQ(d.propose_block(1u, 5u, 7u, o2), 7u);
    for (uint32_t i = 0u; i < 7u; ++i) ASSERT_EQ(o1[i], o2[i]);
  }

  // Seam v2 adapter: try_dflash2_propose_v2 == direct reference proposals.
  {
    const uint32_t tap_rows = 2u;
    std::vector<std::vector<float>> taps(5u);
    for (uint32_t s = 0u; s < 5u; ++s) {
      taps[s].resize(static_cast<size_t>(tap_rows) * H);
      for (uint32_t r = 0u; r < tap_rows; ++r) {
        for (uint32_t d = 0u; d < H; ++d) {
          taps[s][r * H + d] =
              static_cast<float>((r + 1u) * 7u + s * 3u + d + 1u) * 0.03125f;
        }
      }
    }
    Dflash2BlockRequest req{};
    for (uint32_t s = 0u; s < 5u; ++s) req.taps[s] = taps[s].data();
    req.tap_count = 5u;
    req.tap_rows = tap_rows;
    req.tap_positions = nullptr;
    req.anchor_token = 3u;
    req.anchor_position = 2u;
    req.max_drafts = 7u;
    req.greedy = true;

    RefBlockProvider provider(dims, weights);
    Dflash2BlockResult res{};
    const uint32_t got_v2 = try_dflash2_propose_v2(&provider, req, res, dims.vocab_size);
    ASSERT_EQ(got_v2, 7u);
    ASSERT_EQ(res.count, 7u);

    Dflash2RefDrafter direct(dims, weights);
    std::vector<float> concat(static_cast<size_t>(tap_rows) * 5u * H);
    for (uint32_t r = 0u; r < tap_rows; ++r) {
      for (uint32_t s = 0u; s < 5u; ++s) {
        std::copy(taps[s].begin() + r * H, taps[s].begin() + (r + 1u) * H,
                  concat.begin() + (static_cast<size_t>(r) * 5u + s) * H);
      }
    }
    ASSERT_TRUE(direct.append_context(concat.data(), tap_rows, nullptr));
    uint32_t direct_out[kDflash2RefMaxProposals] = {};
    ASSERT_EQ(direct.propose_block(3u, 2u, 7u, direct_out), 7u);
    for (uint32_t i = 0u; i < 7u; ++i) ASSERT_EQ(res.tokens[i], direct_out[i]);

    // Clamp 9 -> 7 and max_drafts 3 prefix.
    Dflash2BlockRequest req9 = req;
    req9.max_drafts = 9u;
    RefBlockProvider provider9(dims, weights);
    Dflash2BlockResult res9{};
    ASSERT_EQ(try_dflash2_propose_v2(&provider9, req9, res9, dims.vocab_size), 7u);
    for (uint32_t i = 0u; i < 7u; ++i) ASSERT_EQ(res9.tokens[i], direct_out[i]);

    Dflash2BlockRequest req3 = req;
    req3.max_drafts = 3u;
    RefBlockProvider provider3(dims, weights);
    Dflash2BlockResult res3{};
    ASSERT_EQ(try_dflash2_propose_v2(&provider3, req3, res3, dims.vocab_size), 3u);
    ASSERT_EQ(res3.count, 3u);
    for (uint32_t i = 0u; i < 3u; ++i) ASSERT_EQ(res3.tokens[i], direct_out[i]);

    // Wrapper rejects bad tap contracts before invoking the provider.
    Dflash2BlockRequest bad = req;
    bad.tap_count = 4u;
    RefBlockProvider provider_bad(dims, weights);
    Dflash2BlockResult res_bad{};
    res_bad.count = 9u;
    ASSERT_EQ(try_dflash2_propose_v2(&provider_bad, bad, res_bad, dims.vocab_size), 0u);
    ASSERT_EQ(res_bad.count, 0u);
    bad = req;
    bad.taps[1] = nullptr;
    ASSERT_EQ(try_dflash2_propose_v2(&provider_bad, bad, res_bad, dims.vocab_size), 0u);
    ASSERT_EQ(res_bad.count, 0u);
  }
}

// Optional real-checkpoint check for the NAS runbook: when ARCJET_DFLASH2_TEST_WEIGHTS points at
// the downloaded model.safetensors, parse its header and validate the exact manifest.  No-op when
// the env var is unset (local runs).  Does not load tensor data.
ARCJET_TEST(dflash2_real_checkpoint_header_if_present) {
  const char* path = std::getenv("ARCJET_DFLASH2_TEST_WEIGHTS");
  if (path == nullptr || path[0] == '\0') return;
  uint64_t file_size = 0ULL;
  auto rd = read_dflash2_safetensors_header(path, &file_size);
  ASSERT_TRUE(rd.ok());
  ASSERT_TRUE(file_size >= 790317568ULL);
  auto parsed_cfg =
      parse_dflash2_config_json(kRealDflash2ConfigJson, sizeof(kRealDflash2ConfigJson) - 1u);
  ASSERT_TRUE(parsed_cfg.ok());
  auto st = validate_dflash2_manifest(rd.value(), parsed_cfg.value());
  ASSERT_TRUE(st.ok());
  ASSERT_EQ(st.value().tensor_count, 81u);
  ASSERT_EQ(st.value().total_params, 395158784ULL);
  ASSERT_EQ(st.value().total_data_bytes, 790317568ULL);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
