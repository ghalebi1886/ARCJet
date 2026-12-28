#include "dflash2_config.h"

#include <cmath>
#include <string>

#include "dflash2_json.h"

namespace arcjet::models::qwen4 {

namespace {

using dflash2_detail::JsonParser;
using dflash2_detail::JsonValue;

bool read_u32(const JsonValue& obj,
              const char* key,
              bool required,
              uint32_t* out,
              std::string* err) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr) {
    if (required) {
      *err = std::string("missing required config key '") + key + "'";
      return false;
    }
    return true;
  }
  int64_t n = 0;
  if (!v->as_int64(&n) || n < 0 || n > 0xFFFFFFFFLL) {
    *err = std::string("config key '") + key + "' must be an unsigned 32-bit integer";
    return false;
  }
  *out = static_cast<uint32_t>(n);
  return true;
}

bool read_bool(const JsonValue& obj,
               const char* key,
               bool required,
               bool* out,
               std::string* err) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr) {
    if (required) {
      *err = std::string("missing required config key '") + key + "'";
      return false;
    }
    return true;
  }
  if (!v->as_bool(out)) {
    *err = std::string("config key '") + key + "' must be a boolean";
    return false;
  }
  return true;
}

bool read_double(const JsonValue& obj,
                 const char* key,
                 bool required,
                 double* out,
                 std::string* err) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr) {
    if (required) {
      *err = std::string("missing required config key '") + key + "'";
      return false;
    }
    return true;
  }
  if (!v->as_number(out) || !std::isfinite(*out)) {
    *err = std::string("config key '") + key + "' must be a finite number";
    return false;
  }
  return true;
}

bool read_string(const JsonValue& obj,
                 const char* key,
                 bool required,
                 std::string* out,
                 std::string* err) {
  const JsonValue* v = obj.find(key);
  if (v == nullptr) {
    if (required) {
      *err = std::string("missing required config key '") + key + "'";
      return false;
    }
    return true;
  }
  if (v->type != JsonValue::Type::kString) {
    *err = std::string("config key '") + key + "' must be a string";
    return false;
  }
  *out = v->string_value;
  return true;
}

}  // namespace

Result<Dflash2Config> parse_dflash2_config_json(const char* text, size_t len) {
  JsonValue root;
  std::string err;
  JsonParser parser(text, len);
  if (!parser.parse(&root, &err)) {
    return Result<Dflash2Config>::Err(ErrorCode::INVALID_ARGUMENT,
                                      "DFlash2 config JSON parse error: " + err);
  }
  if (root.type != JsonValue::Type::kObject) {
    return Result<Dflash2Config>::Err(ErrorCode::INVALID_ARGUMENT,
                                      "DFlash2 config root must be a JSON object");
  }

  Dflash2Config cfg{};
  if (!read_u32(root, "hidden_size", false, &cfg.hidden_size, &err) ||
      !read_u32(root, "intermediate_size", false, &cfg.intermediate_size, &err) ||
      !read_u32(root, "num_hidden_layers", false, &cfg.num_hidden_layers, &err) ||
      !read_u32(root, "vocab_size", false, &cfg.vocab_size, &err) ||
      !read_u32(root, "max_position_embeddings", false, &cfg.max_position_embeddings, &err) ||
      !read_u32(root, "num_attention_heads", false, &cfg.num_attention_heads, &err) ||
      !read_u32(root, "num_key_value_heads", false, &cfg.num_key_value_heads, &err) ||
      !read_u32(root, "head_dim", false, &cfg.head_dim, &err) ||
      !read_u32(root, "sliding_window", false, &cfg.sliding_window, &err) ||
      !read_u32(root, "block_size", false, &cfg.block_size, &err) ||
      !read_bool(root, "rope_is_neox_style", false, &cfg.rope_is_neox_style, &err) ||
      !read_bool(root, "is_causal", false, &cfg.is_causal, &err) ||
      !read_bool(root, "tie_word_embeddings", false, &cfg.tie_word_embeddings, &err) ||
      !read_bool(root, "has_embed_tokens", false, &cfg.has_embed_tokens, &err)) {
    return Result<Dflash2Config>::Err(ErrorCode::INVALID_ARGUMENT, err);
  }
  // Some exports only carry is_neox_style; use it when rope_is_neox_style is absent.
  if (root.find("rope_is_neox_style") == nullptr) {
    if (!read_bool(root, "is_neox_style", false, &cfg.rope_is_neox_style, &err)) {
      return Result<Dflash2Config>::Err(ErrorCode::INVALID_ARGUMENT, err);
    }
  }
  {
    double eps = static_cast<double>(cfg.rms_norm_eps);
    if (!read_double(root, "rms_norm_eps", false, &eps, &err)) {
      return Result<Dflash2Config>::Err(ErrorCode::INVALID_ARGUMENT, err);
    }
    cfg.rms_norm_eps = static_cast<float>(eps);
  }
  if (root.find("rope_theta") == nullptr && root.find("rope_parameters") != nullptr) {
    const JsonValue* rp = root.find("rope_parameters");
    if (rp->type == JsonValue::Type::kObject) {
      if (!read_double(*rp, "rope_theta", false, &cfg.rope_theta, &err) ||
          !read_string(*rp, "rope_type", false, &cfg.rope_type, &err)) {
        return Result<Dflash2Config>::Err(ErrorCode::INVALID_ARGUMENT, err);
      }
    } else {
      return Result<Dflash2Config>::Err(ErrorCode::INVALID_ARGUMENT,
                                        "rope_parameters must be an object or null");
    }
  } else {
    if (!read_double(root, "rope_theta", false, &cfg.rope_theta, &err) ||
        !read_string(root, "rope_type", false, &cfg.rope_type, &err)) {
      return Result<Dflash2Config>::Err(ErrorCode::INVALID_ARGUMENT, err);
    }
  }

  const JsonValue* dc = root.find("dflash_config");
  if (dc == nullptr || dc->type != JsonValue::Type::kObject) {
    return Result<Dflash2Config>::Err(ErrorCode::INVALID_ARGUMENT,
                                      "DFlash2 config missing dflash_config object");
  }
  if (!read_u32(*dc, "block_size", true, &cfg.block_size, &err) ||
      !read_u32(*dc, "mask_token_id", true, &cfg.mask_token_id, &err) ||
      !read_u32(*dc, "conv_kernel_size", true, &cfg.conv_kernel_size, &err) ||
      !read_u32(*dc, "conv_group_size", true, &cfg.conv_group_size, &err) ||
      !read_u32(*dc, "selector_rank", true, &cfg.selector_rank, &err) ||
      !read_u32(*dc, "selector_top_k", true, &cfg.selector_top_k, &err) ||
      !read_string(*dc, "attention_mode", true, &cfg.attention_mode, &err) ||
      !read_double(*dc, "output_multiplier", false, &cfg.output_multiplier, &err) ||
      !read_bool(*dc, "attention_sink_bias", false, &cfg.attention_sink_bias, &err)) {
    return Result<Dflash2Config>::Err(ErrorCode::INVALID_ARGUMENT, err);
  }
  const JsonValue* cap = dc->find("final_logit_softcapping");
  cfg.final_logit_softcapping_set =
      (cap != nullptr && cap->type != JsonValue::Type::kNull);
  const JsonValue* avs = dc->find("attention_value_scale");
  cfg.attention_value_scale_set =
      (avs != nullptr && avs->type != JsonValue::Type::kNull);
  const JsonValue* tli = dc->find("target_layer_ids");
  if (tli == nullptr || tli->type != JsonValue::Type::kArray ||
      tli->array_value.size() != Dflash2Config::kNumTargetLayers) {
    return Result<Dflash2Config>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "dflash_config.target_layer_ids must be an array of 5 integers");
  }
  for (uint32_t i = 0u; i < Dflash2Config::kNumTargetLayers; ++i) {
    int64_t n = 0;
    if (!tli->array_value[i].as_int64(&n) || n < 0 || n > 0xFFFFFFFFLL) {
      return Result<Dflash2Config>::Err(ErrorCode::INVALID_ARGUMENT,
                                        "dflash_config.target_layer_ids entries must be ints");
    }
    cfg.target_layer_ids[i] = static_cast<uint32_t>(n);
  }
  return Result<Dflash2Config>::Ok(cfg);
}

Result<void> validate_dflash2_config(const Dflash2Config& cfg) {
  auto bad = [](const char* msg) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             std::string("invalid Qwen4 DFlash2 config: ") + msg);
  };
  if (cfg.num_hidden_layers != 5u) return bad("num_hidden_layers must be 5");
  if (cfg.hidden_size != 2048u) return bad("hidden_size must be 2048");
  if (cfg.intermediate_size != 6144u) return bad("intermediate_size must be 6144");
  if (cfg.vocab_size != 248320u) return bad("vocab_size must be 248320");
  if (cfg.max_position_embeddings != 1048576u) return bad("max_position_embeddings must be 1048576");
  if (cfg.num_attention_heads != 16u) return bad("num_attention_heads must be 16");
  if (cfg.num_key_value_heads != 2u) return bad("num_key_value_heads must be 2");
  if (cfg.head_dim != 128u) return bad("head_dim must be 128");
  if (cfg.num_attention_heads % cfg.num_key_value_heads != 0u) return bad("GQA heads must divide");
  if (cfg.sliding_window != 2048u) return bad("sliding_window must be 2048");
  if (cfg.block_size != 8u) return bad("block_size must be 8 (anchor + 7 proposals)");
  if (cfg.mask_token_id >= cfg.vocab_size) return bad("mask_token_id out of vocab");
  if (cfg.conv_kernel_size != 2u) return bad("conv_kernel_size must be 2");
  if (cfg.conv_group_size == 0u || cfg.hidden_size % cfg.conv_group_size != 0u) {
    return bad("conv_group_size must divide hidden_size");
  }
  if (cfg.conv_group_size != 16u) return bad("conv_group_size must be 16");
  if (cfg.selector_rank != 256u) return bad("selector_rank must be 256");
  if (cfg.selector_top_k != 16u) return bad("selector_top_k must be 16");
  if (cfg.selector_top_k > cfg.vocab_size) return bad("selector_top_k exceeds vocab");
  if (!(cfg.rms_norm_eps > 0.0f) || !std::isfinite(cfg.rms_norm_eps)) return bad("bad rms_norm_eps");
  if (!(cfg.rope_theta > 0.0) || !std::isfinite(cfg.rope_theta)) return bad("bad rope_theta");
  if (!cfg.rope_is_neox_style) return bad("only neox-style RoPE is supported");
  if (cfg.tie_word_embeddings) return bad("tie_word_embeddings must be false");
  if (cfg.has_embed_tokens) return bad("has_embed_tokens must be false (target embedding is used)");
  if (cfg.attention_mode != "gqa") return bad("attention_mode must be gqa");
  if (cfg.rope_type != "default") return bad("rope_type must be default");
  if (cfg.output_multiplier != 1.0) return bad("output_multiplier must be 1.0");
  if (cfg.final_logit_softcapping_set) return bad("final_logit_softcapping is not supported");
  if (cfg.attention_sink_bias) return bad("attention_sink_bias is not supported");
  if (cfg.attention_value_scale_set) return bad("attention_value_scale is not supported");
  const uint32_t expected[Dflash2Config::kNumTargetLayers] = {19u, 23u, 27u, 31u, 35u};
  for (uint32_t i = 0u; i < Dflash2Config::kNumTargetLayers; ++i) {
    if (cfg.target_layer_ids[i] != expected[i]) {
      return bad("target_layer_ids must be [19, 23, 27, 31, 35]");
    }
  }
  return Result<void>::Ok();
}

bool dflash2_tap_slot_for_attention_layer(uint32_t zero_based_layer, uint32_t* slot) noexcept {
  // Tap for target layer i = block input of layer i+1 = attention input of layer i+1.
  static constexpr uint32_t kCaptureLayers[Dflash2Config::kNumTargetLayers] = {20u, 24u, 28u, 32u,
                                                                               36u};
  for (uint32_t i = 0u; i < Dflash2Config::kNumTargetLayers; ++i) {
    if (kCaptureLayers[i] == zero_based_layer) {
      if (slot != nullptr) *slot = i;
      return true;
    }
  }
  return false;
}

double dflash2_bytes_per_param(Dflash2StorageDtype dtype) noexcept {
  switch (dtype) {
    case Dflash2StorageDtype::kBF16:
    case Dflash2StorageDtype::kFP16:
      return 2.0;
    case Dflash2StorageDtype::kW8XE:
      return 1.0625;
    case Dflash2StorageDtype::kW4XE:
      return 0.5625;
  }
  return 2.0;
}

Dflash2ParamCounts dflash2_param_counts(const Dflash2Config& cfg) noexcept {
  Dflash2ParamCounts c{};
  const uint64_t h = cfg.hidden_size;
  const uint64_t ff = cfg.intermediate_size;
  const uint64_t q_dim = static_cast<uint64_t>(cfg.num_attention_heads) * cfg.head_dim;
  const uint64_t kv_dim = cfg.kv_dim();
  const uint64_t groups = cfg.conv_num_groups();
  const uint64_t conv_proj = 2ULL * cfg.conv_kernel_size * groups * h;
  const uint64_t conv_base = 2ULL * cfg.conv_kernel_size * h;
  const uint64_t per_layer = q_dim * h + kv_dim * h + kv_dim * h + h * q_dim + 2ULL * cfg.head_dim +
                             2ULL * h + 3ULL * ff * h + 2ULL * (conv_proj + conv_base);
  c.layer_params = per_layer * cfg.num_hidden_layers;
  c.fc_params = h * (static_cast<uint64_t>(Dflash2Config::kNumTargetLayers) * h);
  c.norm_params = 2ULL * h;  // hidden_norm + final norm (q/k norms counted per layer)
  c.selector_proj_params = static_cast<uint64_t>(cfg.selector_rank) * h;
  c.codebook_params = 2ULL * cfg.vocab_size * cfg.selector_rank;
  return c;
}

Dflash2MemoryPlan dflash2_memory_plan(const Dflash2Config& cfg,
                                      Dflash2StorageDtype storage,
                                      uint32_t prefill_chunk_tokens) noexcept {
  const Dflash2ParamCounts c = dflash2_param_counts(cfg);
  Dflash2MemoryPlan m{};
  m.total_bf16_bytes = c.total_params() * 2ULL;
  m.layer_bf16_bytes = c.layer_params * 2ULL;
  m.fc_bf16_bytes = c.fc_params * 2ULL;
  m.codebook_bf16_bytes = c.codebook_params * 2ULL;
  m.backbone_fc_selector_bf16_bytes =
      (c.total_params() - c.codebook_params) * 2ULL;
  m.storage_weight_bytes =
      static_cast<uint64_t>(std::llround(static_cast<double>(c.total_params()) *
                                         dflash2_bytes_per_param(storage)));
  // Draft KV: one row per context token across all 5 layers, K+V in BF16.
  m.draft_kv_row_bytes =
      static_cast<uint64_t>(cfg.num_hidden_layers) * 2ULL * cfg.kv_dim() * 2ULL;
  m.draft_kv_ring_bytes =
      static_cast<uint64_t>(cfg.sliding_window + cfg.block_size) * m.draft_kv_row_bytes;
  m.draft_kv_full_context_bytes_32k = 32768ULL * m.draft_kv_row_bytes;
  m.tap_capture_bytes_prefill_chunk =
      static_cast<uint64_t>(Dflash2Config::kNumTargetLayers) * prefill_chunk_tokens *
      cfg.hidden_size * sizeof(float);
  m.tap_capture_bytes_verify_m8 =
      static_cast<uint64_t>(Dflash2Config::kNumTargetLayers) * cfg.block_size * cfg.hidden_size *
      sizeof(float);
  // Sparse selector gather: (block_size-1) positions * (top_k + 1 predecessor/candidate slots) *
  // rank * 2 bytes per codebook * 2 codebooks (approximate upper bound; candidate rows are shared
  // between predecessor/successor uses).
  m.codebook_gather_bytes_per_step =
      static_cast<uint64_t>(cfg.block_size - 1u) * (cfg.selector_top_k + 1ULL) * cfg.selector_rank *
      2ULL * 2ULL;
  return m;
}

Dflash2WindowPlan plan_dflash2_window(const Dflash2Config& cfg,
                                      uint32_t context_len,
                                      uint32_t append_rows) noexcept {
  Dflash2WindowPlan p{};
  p.ring_capacity = cfg.sliding_window + cfg.block_size;
  p.visible_context_keys =
      (context_len < cfg.sliding_window) ? context_len : cfg.sliding_window;
  p.append_rows = (append_rows < p.ring_capacity) ? append_rows : p.ring_capacity;
  p.wraps = (context_len > cfg.sliding_window) ||
            (static_cast<uint64_t>(context_len) + static_cast<uint64_t>(p.append_rows) >
             static_cast<uint64_t>(cfg.sliding_window));
  return p;
}

uint64_t dflash2_draft_bytes_per_block(const Dflash2Config& cfg,
                                       Dflash2StorageDtype storage,
                                       const Dflash2CostModel& model) noexcept {
  const Dflash2ParamCounts c = dflash2_param_counts(cfg);
  const double backbone_params =
      static_cast<double>(c.layer_params + c.fc_params + c.norm_params + c.selector_proj_params);
  const double bpp = dflash2_bytes_per_param(storage);
  double bytes = backbone_params * bpp;
  // Candidate head: W4 draft shadow head rows read once for all 7 proposal positions (GEMM/B=7).
  bytes += model.subset_head_rows * static_cast<double>(cfg.hidden_size) * model.head_bytes_per_param;
  // Context KV ring read for this block (visible window).
  bytes += static_cast<double>(cfg.sliding_window) *
           static_cast<double>(cfg.num_hidden_layers) * 2.0 * static_cast<double>(cfg.kv_dim()) * 2.0;
  // Sparse selector codebook rows (candidate + predecessor), BF16.
  const double gather_rows = static_cast<double>(cfg.block_size - 1u) *
                             static_cast<double>(cfg.selector_top_k + 1u) * 2.0;
  bytes += gather_rows * static_cast<double>(cfg.selector_rank) * 2.0;
  return static_cast<uint64_t>(bytes);
}

double dflash2_draft_latency_ms(const Dflash2Config& cfg,
                                Dflash2StorageDtype storage,
                                const Dflash2CostModel& model) noexcept {
  const uint64_t bytes = dflash2_draft_bytes_per_block(cfg, storage, model);
  const double bw = model.bandwidth_gbps * 1.0e9;
  if (!(bw > 0.0)) return 0.0;
  const double eff = (model.kernel_efficiency > 0.0) ? model.kernel_efficiency : 1.0;
  return (static_cast<double>(bytes) / bw) * 1.0e3 / eff;
}

}  // namespace arcjet::models::qwen4
