#include "state.h"

#include <algorithm>

#include "arcjet/xe_dispatch.h"
#include "xe_seq_v16.h"

namespace arcjet::models::qwen4 {

namespace {

inline uint64_t align_up_64(uint64_t v) noexcept {
  return (v + 63ULL) & ~63ULL;
}

class BumpCarver {
 public:
  explicit BumpCarver(uint64_t start = 0) noexcept : offset_(align_up_64(start)) {}

  uint64_t reserve(uint64_t bytes) noexcept {
    const uint64_t off = offset_;
    offset_ = align_up_64(offset_ + bytes);
    return off;
  }

  Qwen4ScratchRange reserve_range(uint64_t bytes) noexcept {
    const uint64_t off = offset_;
    offset_ = align_up_64(offset_ + bytes);
    return {off, bytes};
  }

  uint64_t total_bytes() const noexcept { return offset_; }

 private:
  uint64_t offset_ = 0;
};

}  // namespace

Qwen4State::~Qwen4State() {
  free_all();
}

void Qwen4State::free_all() noexcept {
  if (allocator_) {
    for (void* arena : kv_arenas_) {
      if (arena) allocator_->free_device_arena(arena);
    }
    if (recurrent_arena_) allocator_->free_device_arena(recurrent_arena_);
    if (scratch_arena_) allocator_->free_device_arena(scratch_arena_);
    if (token_ids_host_) allocator_->free_host_handoff(token_ids_host_);
    if (engram_emb_host_) allocator_->free_host_handoff(engram_emb_host_);
    if (logits_host_) allocator_->free_host_handoff(logits_host_);
    if (vision_pos3_) allocator_->free_host_handoff(vision_pos3_);
    if (vision_pool_pos3_) allocator_->free_host_handoff(vision_pool_pos3_);
    if (batch_vision_pos3_) allocator_->free_host_handoff(batch_vision_pos3_);
    for (uint32_t i = 0u; i + 1u < kMaxBatchVisionPoolSlots; ++i) {
      if (batch_vision_pool_pos3_[i]) allocator_->free_host_handoff(batch_vision_pool_pos3_[i]);
    }
  }
  vision_pos3_ = nullptr;
  vision_pool_pos3_ = nullptr;
  vision_pos3_rows_ = 0u;
  vision_pool_pos3_pools_ = 0u;
  batch_vision_pos3_ = nullptr;
  batch_vision_pos3_rows_ = 0u;
  for (uint32_t i = 0u; i + 1u < kMaxBatchVisionPoolSlots; ++i) {
    batch_vision_pool_pos3_[i] = nullptr;
    batch_vision_pool_pos3_pools_[i] = 0u;
  }
  rope_.clear();
  kv_arenas_.clear();
  kv_arena_bytes_ = 0;
  recurrent_arena_ = nullptr;
  scratch_arena_ = nullptr;
  token_ids_host_ = nullptr;
  engram_emb_host_ = nullptr;
  logits_host_ = nullptr;
  engram_conv_state_ = nullptr;
  dn_states_.clear();
  qsa_states_.clear();
  qsa_i8_built_pools_.clear();
  qsa_hisa_built_super_.clear();
  qsa_arena_views_.clear();
  token_history_.clear();
  dn_onorm_dev = nullptr;
  dn_ssm_f32_scratch_dev = nullptr;
  qsa_selected_blocks_dev = nullptr;
  qsa_selected_counts_dev = nullptr;
  mixed_f16_dev = nullptr;
  qsa_hisa_coarse_sel_dev = nullptr;
  qsa_hisa_coarse_cnt_dev = nullptr;
  seq_len_ = 0;
  max_seq_len_ = 0;
  kv_pool_rows_ = 0;
  kv_quant_mode_ = KvQuantMode::Fp16;
  max_chunk_ = 0;
  qsa_idx_score_tile_rows_ = 0;
  qsa_visible_mask_rows_ = 0;
  qsa_max_top_blocks_ = 512u;
  engram_host_rows_ = 0;
  gate_hc_rows_ = 0;
  qsa_compact_scratch_ = true;
  indexer_i8_enabled_ = false;
  dn_state_bf16_ = false;
  indexer_head_dim_ = 0;
  slot_base_ = 0;
  slot_rows_ = 0;
  engram_conv_pos_ = 0;
  allocator_ = nullptr;
}

Qwen4StateLayout Qwen4State::compute_layout(const ArcjetModelConfig& cfg,
                                            uint32_t indexer_n_heads,
                                            uint32_t indexer_head_dim,
                                            uint32_t ple_embed_dim,
                                            uint32_t max_seq_len,
                                            uint32_t max_chunk,
                                            uint32_t kv_pool_rows,
                                            KvQuantMode kv_quant,
                                            bool compact_qsa,
                                            bool hc_fuse_up) noexcept {
  (void)kv_quant;
  Qwen4StateLayout lay{};
  lay.max_seq_len = max_seq_len;
  lay.kv_pool_rows = (kv_pool_rows > 0u) ? kv_pool_rows : max_seq_len;
  lay.max_chunk = std::min(max_chunk, max_seq_len);
  lay.compact_qsa = compact_qsa;

  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t LR = cfg.hc_lowrank;
  const uint32_t T = lay.max_chunk;

  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;

  const uint32_t qsa_qdim = cfg.qsa_num_attention_heads * cfg.qsa_head_dim;
  const uint32_t qsa_kvdim = cfg.qsa_num_kv_heads * cfg.qsa_head_dim;
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t budget = (cfg.indexer_budget > 0u) ? cfg.indexer_budget : 2048u;
  const uint32_t max_top_blocks = std::max<uint32_t>(1u, (budget + kpool - 1u) / kpool);
  const uint32_t max_ctx_pools = (max_seq_len / kpool) + 1u;
  const uint32_t min_verify_rows = std::min<uint32_t>(max_seq_len, 33u);

  lay.kpool = kpool;
  lay.max_top_blocks = max_top_blocks;
  lay.qsa_idx_score_tile_rows =
      compact_qsa ? std::max<uint32_t>(std::min<uint32_t>(T, 512u), min_verify_rows) : T;
  lay.qsa_visible_mask_rows = compact_qsa ? min_verify_rows : T;
  lay.engram_host_rows = std::min<uint32_t>(T, 512u);
  lay.gate_hc_rows = (hc_fuse_up && T >= 64u) ? 63u : T;
  const uint32_t D_pad = (D + 127u) & ~127u;

  // 1. Persistent Core + HC + Logits region (live across sub-blocks and layers; never aliased)
  BumpCarver sc(0);
  lay.token_ids = sc.reserve_range(static_cast<uint64_t>(T) * 4ULL);
  lay.tok_emb = sc.reserve_range(static_cast<uint64_t>(T) * D * 4ULL);
  lay.res_hc = sc.reserve_range(static_cast<uint64_t>(T) * FLAT * 4ULL);
  lay.x_norm = sc.reserve_range(static_cast<uint64_t>(T) * FLAT * 4ULL);
  lay.down_inject = sc.reserve_range(static_cast<uint64_t>(T) * (LR + HC) * 4ULL);
  lay.lo = sc.reserve_range(static_cast<uint64_t>(T) * LR * 4ULL);
  lay.inject = sc.reserve_range(static_cast<uint64_t>(T) * HC * 4ULL);
  lay.gate_hc = sc.reserve_range(static_cast<uint64_t>(lay.gate_hc_rows) * FLAT * 4ULL);
  lay.mixed = sc.reserve_range(static_cast<uint64_t>(T) * D * 4ULL);
  lay.mixed_f16 = sc.reserve_range(static_cast<uint64_t>(T) * D_pad * sizeof(uint16_t));
  lay.y_sub = sc.reserve_range(static_cast<uint64_t>(T) * D * 4ULL);
  lay.logits = sc.reserve_range(static_cast<uint64_t>(cfg.vocab_size) * 4ULL);

  const uint64_t union_base = sc.total_bytes();
  lay.persistent_core_hc_bytes = union_base;

  // 2. Mutually-exclusive sub-block union {PLE | DeltaNet | QSA | MoE}
  //    Barrier-disjoint across forward_chunk, DecodeGraph, and MtpRunner.
  BumpCarver ple_sc(union_base);
  lay.ple_emb = ple_sc.reserve_range(static_cast<uint64_t>(T) * ple_embed_dim * 4ULL);
  lay.ple_key = ple_sc.reserve_range(static_cast<uint64_t>(T) * FLAT * 4ULL);
  lay.ple_val = ple_sc.reserve_range(static_cast<uint64_t>(T) * D * 4ULL);
  lay.ple_scratch = ple_sc.reserve_range(4ULL * T * FLAT * 4ULL);
  lay.ple_debug_gate = ple_sc.reserve_range(static_cast<uint64_t>(T) * HC * 4ULL);
  lay.ple_debug_gated = ple_sc.reserve_range(static_cast<uint64_t>(T) * FLAT * 4ULL);
  lay.ple_debug_conv = ple_sc.reserve_range(static_cast<uint64_t>(T) * FLAT * 4ULL);
  lay.ple_branch_bytes = ple_sc.total_bytes() - union_base;

  BumpCarver dn_sc(union_base);
  lay.dn_qkvz = dn_sc.reserve_range(static_cast<uint64_t>(T) * (dn_cch + dn_vdim) * 4ULL);
  lay.dn_ba =
      dn_sc.reserve_range(static_cast<uint64_t>(T) * 2ULL * cfg.deltanet_num_v_heads * 4ULL);
  lay.dn_gd = dn_sc.reserve_range(static_cast<uint64_t>(T) * cfg.deltanet_num_v_heads * 4ULL);
  lay.dn_beta = dn_sc.reserve_range(static_cast<uint64_t>(T) * cfg.deltanet_num_v_heads * 4ULL);
  lay.dn_softplus =
      dn_sc.reserve_range(static_cast<uint64_t>(T) * cfg.deltanet_num_v_heads * 4ULL);
  lay.dn_conv_raw = dn_sc.reserve_range(static_cast<uint64_t>(T) * dn_cch * 4ULL);
  lay.dn_conv_silu = dn_sc.reserve_range(static_cast<uint64_t>(T) * dn_cch * 4ULL);
  lay.dn_q = dn_sc.reserve_range(static_cast<uint64_t>(T) * dn_kdim * 4ULL);
  lay.dn_k = dn_sc.reserve_range(static_cast<uint64_t>(T) * dn_kdim * 4ULL);
  lay.dn_v = dn_sc.reserve_range(static_cast<uint64_t>(T) * dn_vdim * 4ULL);
  lay.dn_o = dn_sc.reserve_range(static_cast<uint64_t>(T) * dn_vdim * 4ULL);
  lay.dn_onorm = dn_sc.reserve_range(static_cast<uint64_t>(T) * dn_vdim * 4ULL);
  lay.dn_ssm_f32_scratch = dn_sc.reserve_range(static_cast<uint64_t>(cfg.deltanet_num_v_heads) *
                                               cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim *
                                               sizeof(float));
  lay.dn_branch_bytes = dn_sc.total_bytes() - union_base;

  BumpCarver qsa_sc(union_base);
  lay.qsa_qg_raw = qsa_sc.reserve_range(static_cast<uint64_t>(T) * 2ULL * qsa_qdim * 4ULL);
  lay.qsa_k_raw = qsa_sc.reserve_range(static_cast<uint64_t>(T) * qsa_kvdim * 4ULL);
  lay.qsa_v_raw = qsa_sc.reserve_range(static_cast<uint64_t>(T) * qsa_kvdim * 4ULL);
  lay.qsa_q = qsa_sc.reserve_range(static_cast<uint64_t>(T) * qsa_qdim * 4ULL);
  lay.qsa_gate = qsa_sc.reserve_range(static_cast<uint64_t>(T) * qsa_qdim * 4ULL);
  lay.qsa_q_normed = qsa_sc.reserve_range(static_cast<uint64_t>(T) * qsa_qdim * 4ULL);
  lay.qsa_k_normed = qsa_sc.reserve_range(static_cast<uint64_t>(T) * qsa_kvdim * 4ULL);
  lay.qsa_idx_q_raw = qsa_sc.reserve_range(
      static_cast<uint64_t>(T) * indexer_n_heads * indexer_head_dim * 4ULL);
  lay.qsa_idx_k_raw = qsa_sc.reserve_range(static_cast<uint64_t>(T) * indexer_head_dim * 4ULL);
  lay.qsa_idx_q = qsa_sc.reserve_range(
      static_cast<uint64_t>(T) * indexer_n_heads * indexer_head_dim * 4ULL);
  lay.qsa_selected_blocks =
      qsa_sc.reserve_range(static_cast<uint64_t>(T) * max_top_blocks * sizeof(uint32_t));
  lay.qsa_selected_counts = qsa_sc.reserve_range(static_cast<uint64_t>(T) * sizeof(uint32_t));
  lay.qsa_idx_scores = qsa_sc.reserve_range(
      static_cast<uint64_t>(lay.qsa_idx_score_tile_rows) * max_ctx_pools * 4ULL);
  lay.qsa_visible_mask =
      qsa_sc.reserve_range(static_cast<uint64_t>(lay.qsa_visible_mask_rows) * max_seq_len);
  lay.qsa_attn_pregate = qsa_sc.reserve_range(static_cast<uint64_t>(T) * qsa_qdim * 4ULL);
  lay.qsa_attn_gated = qsa_sc.reserve_range(static_cast<uint64_t>(T) * qsa_qdim * 4ULL);
  lay.qsa_hisa_coarse_sel = qsa_sc.reserve_range(static_cast<uint64_t>(T) * 64ULL * sizeof(uint32_t));
  lay.qsa_hisa_coarse_cnt = qsa_sc.reserve_range(static_cast<uint64_t>(T) * sizeof(uint32_t));
  lay.qsa_branch_bytes = qsa_sc.total_bytes() - union_base;

  const uint32_t max_inter =
      std::max(cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size);
  BumpCarver moe_sc(union_base);
  lay.moe_router_logits =
      moe_sc.reserve_range(static_cast<uint64_t>(T) * cfg.num_experts * 4ULL);
  lay.moe_expert_ids =
      moe_sc.reserve_range(static_cast<uint64_t>(T) * cfg.num_experts_per_tok * 4ULL);
  lay.moe_expert_weights =
      moe_sc.reserve_range(static_cast<uint64_t>(T) * cfg.num_experts_per_tok * 4ULL);
  lay.moe_gate = moe_sc.reserve_range(static_cast<uint64_t>(T) * max_inter * 4ULL);
  lay.moe_up = moe_sc.reserve_range(static_cast<uint64_t>(T) * max_inter * 4ULL);
  lay.moe_out = moe_sc.reserve_range(static_cast<uint64_t>(T) * D * 4ULL);
  lay.moe_branch_bytes = moe_sc.total_bytes() - union_base;

  const uint64_t max_end = std::max(
      {ple_sc.total_bytes(), dn_sc.total_bytes(), qsa_sc.total_bytes(), moe_sc.total_bytes()});
  lay.scratch_arena_bytes = std::max<uint64_t>(max_end, 4096ULL);

  // 3. USM_Host handoff sizes (strictly <= 16 MiB process-wide per ADR-0003)
  lay.token_ids_host_bytes = static_cast<uint64_t>(T) * sizeof(uint32_t);
  lay.engram_emb_host_bytes =
      static_cast<uint64_t>(lay.engram_host_rows) * ple_embed_dim * sizeof(float);
  lay.logits_host_bytes = static_cast<uint64_t>(cfg.vocab_size) * sizeof(float);
  return lay;
}

uint64_t Qwen4State::compute_recurrent_arena_bytes(const ArcjetModelConfig& cfg,
                                                   bool dn_state_bf16) noexcept {
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint64_t ssm_elem_bytes = dn_state_bf16 ? sizeof(uint16_t) : sizeof(float);

  BumpCarver rec_carver;
  for (uint32_t l = 0; l < L; ++l) {
    const bool is_qsa = ((l % cfg.full_attention_interval) == (cfg.full_attention_interval - 1u));
    if (!is_qsa) {
      (void)rec_carver.reserve(static_cast<uint64_t>(cfg.deltanet_num_v_heads) *
                               cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim * ssm_elem_bytes);
      (void)rec_carver.reserve(3ULL * dn_cch * sizeof(float));
    }
  }
  (void)rec_carver.reserve(9ULL * FLAT * sizeof(float));
  return std::max<uint64_t>(rec_carver.total_bytes(), 4096ULL);
}

Result<void> Qwen4State::allocate(const ArcjetModelConfig& cfg,
                                  uint32_t indexer_n_heads,
                                  uint32_t indexer_head_dim,
                                  uint32_t ple_embed_dim,
                                  uint32_t max_seq_len,
                                  uint32_t max_chunk,
                                  runtime::ZeArenaAllocator* allocator,
                                  uint32_t kv_pool_rows,
                                  KvQuantMode kv_quant,
                                  bool compact_qsa,
                                  bool enable_hisa,
                                  bool enable_indexer_i8,
                                  bool enable_dn_bf16) {
  free_all();
  if (!allocator || max_seq_len == 0 || max_chunk == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Qwen4State::allocate: invalid args");
  }
  const uint32_t pool_rows = (kv_pool_rows > 0u) ? kv_pool_rows : max_seq_len;
  if (pool_rows < max_seq_len) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Qwen4State::allocate: kv_pool_rows < max_seq_len");
  }
  if (kv_quant == KvQuantMode::Q8G32 &&
      (cfg.qsa_head_dim == 0u || (cfg.qsa_head_dim % kKvQ8GroupSize) != 0u ||
       cfg.qsa_head_dim > 256u)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Qwen4State::allocate: Q8G32 requires qsa_head_dim in {32..256} multiple of 32");
  }
  if (kv_quant == KvQuantMode::NvFp4 &&
      (cfg.qsa_head_dim == 0u || (cfg.qsa_head_dim % kKvNvFp4GroupSize) != 0u ||
       cfg.qsa_head_dim > 256u)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "Qwen4State::allocate: NvFp4 requires qsa_head_dim in {16..256} multiple of 16");
  }
  allocator_ = allocator;
  cfg_ = cfg;
  const bool hc_fuse_up = xe::hc::t39_hc_fuse_up_enabled();
  const Qwen4StateLayout lay = compute_layout(cfg, indexer_n_heads, indexer_head_dim, ple_embed_dim,
                                              max_seq_len, max_chunk, pool_rows, kv_quant,
                                              compact_qsa, hc_fuse_up);
  max_seq_len_ = lay.max_seq_len;
  kv_pool_rows_ = lay.kv_pool_rows;
  kv_quant_mode_ = kv_quant;
  max_chunk_ = lay.max_chunk;
  qsa_idx_score_tile_rows_ = lay.qsa_idx_score_tile_rows;
  qsa_visible_mask_rows_ = lay.qsa_visible_mask_rows;
  qsa_max_top_blocks_ = lay.max_top_blocks;
  engram_host_rows_ = lay.engram_host_rows;
  gate_hc_rows_ = lay.gate_hc_rows;
  qsa_compact_scratch_ = lay.compact_qsa;
  indexer_i8_enabled_ = enable_indexer_i8;
  dn_state_bf16_ = enable_dn_bf16 &&
                   xe::seq::deltanet_bf16_supported(1u, cfg.deltanet_head_k_dim,
                                                    cfg.deltanet_head_v_dim);
  indexer_head_dim_ = indexer_head_dim;

  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;

  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;

  const uint32_t kpool = lay.kpool;
  const uint32_t max_pool_pools = (kv_pool_rows_ / kpool) + 1u;
  const uint32_t max_super_pools = (max_pool_pools / 16u) + 1u;
  const uint64_t kv_row_b =
      ::arcjet::models::qwen4::kv_row_bytes(cfg.qsa_num_kv_heads, cfg.qsa_head_dim, kv_quant_mode_);
  const uint64_t idx_row_b = static_cast<uint64_t>(indexer_head_dim) * 2ULL;

  // 1. Plan per-QSA-layer KV + Indexer cache arenas (FP16, Q8G32, or NvFp4 K/V, exact FP16 Indexer).
  //    Sized by `kv_pool_rows_` (decoupled from per-request `max_seq_len_` scratch!).
  //    One arena per QSA layer keeps every single Level Zero allocation well below the 2 GiB
  //    single-allocation limit (ADR-0002): 1.123 GiB/layer at 819,200 rows Q8G32.
  dn_states_.resize(L);
  qsa_states_.resize(L);
  qsa_i8_built_pools_.assign(L, 0u);
  qsa_hisa_built_super_.assign(L, 0u);
  std::vector<uint64_t> qsa_k_off(L, 0), qsa_v_off(L, 0), qsa_ikr_off(L, 0), qsa_ikp_off(L, 0);
  std::vector<uint64_t> qsa_super_k_off(L, 0), qsa_super_r_off(L, 0);
  std::vector<uint64_t> qsa_ikp_i8_off(L, 0), qsa_ikp_sc_off(L, 0);
  std::vector<uint64_t> qsa_layer_bytes(L, 0);
  kv_arena_bytes_ = 0;
  for (uint32_t l = 0; l < L; ++l) {
    const bool is_qsa = ((l % cfg.full_attention_interval) == (cfg.full_attention_interval - 1u));
    if (is_qsa) {
      BumpCarver layer_carver;
      qsa_k_off[l] = layer_carver.reserve(static_cast<uint64_t>(kv_pool_rows_) * kv_row_b);
      qsa_v_off[l] = layer_carver.reserve(static_cast<uint64_t>(kv_pool_rows_) * kv_row_b);
      qsa_ikr_off[l] = layer_carver.reserve(static_cast<uint64_t>(kv_pool_rows_) * idx_row_b);
      qsa_ikp_off[l] = layer_carver.reserve(static_cast<uint64_t>(max_pool_pools) * idx_row_b);
      if (enable_hisa) {
        qsa_super_k_off[l] =
            layer_carver.reserve(static_cast<uint64_t>(max_super_pools) * idx_row_b);
        qsa_super_r_off[l] =
            layer_carver.reserve(static_cast<uint64_t>(max_super_pools) * sizeof(float));
      }
      if (enable_indexer_i8) {
        qsa_ikp_i8_off[l] =
            layer_carver.reserve(static_cast<uint64_t>(max_pool_pools) * indexer_head_dim);
        qsa_ikp_sc_off[l] =
            layer_carver.reserve(static_cast<uint64_t>(max_pool_pools) * sizeof(uint16_t));
      }
      qsa_layer_bytes[l] = std::max<uint64_t>(layer_carver.total_bytes(), 4096ULL);
      kv_arena_bytes_ += qsa_layer_bytes[l];
    }
  }

  // 2. Plan recurrent state arena (DeltaNet FP32 or BF16 states + conv1d + Engram dilated conv1d)
  const uint64_t ssm_elem_bytes = dn_state_bf16_ ? sizeof(uint16_t) : sizeof(float);
  BumpCarver rec_carver;
  std::vector<uint64_t> dn_ssm_off(L, 0), dn_conv_off(L, 0);
  for (uint32_t l = 0; l < L; ++l) {
    const bool is_qsa = ((l % cfg.full_attention_interval) == (cfg.full_attention_interval - 1u));
    if (!is_qsa) {
      dn_ssm_off[l] = rec_carver.reserve(static_cast<uint64_t>(cfg.deltanet_num_v_heads) *
                                         cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim *
                                         ssm_elem_bytes);
      dn_conv_off[l] = rec_carver.reserve(3ULL * dn_cch * 4ULL);
    }
  }
  const uint64_t eng_conv_off = rec_carver.reserve(9ULL * FLAT * 4ULL);
  recurrent_arena_bytes_ = std::max<uint64_t>(rec_carver.total_bytes(), 4096ULL);

  // 3. Aliased chunk scratchpad arena (<= 1.5 GiB at ctx=524K, max_chunk=4096)
  scratch_arena_bytes_ = lay.scratch_arena_bytes;

  // Allocate USM_Device arenas (one per QSA layer for KV, plus recurrent + scratch)
  std::vector<uint8_t*> qsa_layer_ptrs(L, nullptr);
  for (uint32_t l = 0; l < L; ++l) {
    if (qsa_layer_bytes[l] > 0ULL) {
      auto r_kv = allocator_->alloc_device_arena(qsa_layer_bytes[l]);
      if (!r_kv.ok()) {
        free_all();
        return Result<void>::Err(r_kv.error(), r_kv.message());
      }
      kv_arenas_.push_back(r_kv.value());
      qsa_layer_ptrs[l] = static_cast<uint8_t*>(r_kv.value());
    }
  }

  auto r_rec = allocator_->alloc_device_arena(recurrent_arena_bytes_);
  if (!r_rec.ok()) {
    free_all();
    return Result<void>::Err(r_rec.error(), r_rec.message());
  }
  recurrent_arena_ = r_rec.value();

  auto r_sc = allocator_->alloc_device_arena(scratch_arena_bytes_);
  if (!r_sc.ok()) {
    free_all();
    return Result<void>::Err(r_sc.error(), r_sc.message());
  }
  scratch_arena_ = r_sc.value();

  // Allocate tiny USM_Host handoff buffers (strictly < 16 MiB total per ADR-0003)
  auto r_htid = allocator_->alloc_host_handoff(lay.token_ids_host_bytes);
  if (!r_htid.ok()) {
    free_all();
    return Result<void>::Err(r_htid.error(), r_htid.message());
  }
  token_ids_host_ = static_cast<uint32_t*>(r_htid.value());

  auto r_heng = allocator_->alloc_host_handoff(lay.engram_emb_host_bytes);
  if (!r_heng.ok()) {
    free_all();
    return Result<void>::Err(r_heng.error(), r_heng.message());
  }
  engram_emb_host_ = static_cast<float*>(r_heng.value());

  auto r_hlog = allocator_->alloc_host_handoff(lay.logits_host_bytes);
  if (!r_hlog.ok()) {
    free_all();
    return Result<void>::Err(r_hlog.error(), r_hlog.message());
  }
  logits_host_ = static_cast<float*>(r_hlog.value());

  // Wire pointers inside arenas
  auto* rec_b = static_cast<uint8_t*>(recurrent_arena_);
  auto* sc_b = static_cast<uint8_t*>(scratch_arena_);

  for (uint32_t l = 0; l < L; ++l) {
    const bool is_qsa = ((l % cfg.full_attention_interval) == (cfg.full_attention_interval - 1u));
    if (is_qsa) {
      auto* kv_b = qsa_layer_ptrs[l];
      qsa_states_[l].k_cache = reinterpret_cast<uint16_t*>(kv_b + qsa_k_off[l]);
      qsa_states_[l].v_cache = reinterpret_cast<uint16_t*>(kv_b + qsa_v_off[l]);
      qsa_states_[l].idx_k_raw = reinterpret_cast<uint16_t*>(kv_b + qsa_ikr_off[l]);
      qsa_states_[l].idx_k_pool = reinterpret_cast<uint16_t*>(kv_b + qsa_ikp_off[l]);
      if (enable_hisa) {
        qsa_states_[l].super_k_fp16 = reinterpret_cast<uint16_t*>(kv_b + qsa_super_k_off[l]);
        qsa_states_[l].super_rmax = reinterpret_cast<float*>(kv_b + qsa_super_r_off[l]);
      }
      if (enable_indexer_i8) {
        qsa_states_[l].idx_k_pool_i8 = reinterpret_cast<int8_t*>(kv_b + qsa_ikp_i8_off[l]);
        qsa_states_[l].idx_k_pool_scale_fp16 =
            reinterpret_cast<uint16_t*>(kv_b + qsa_ikp_sc_off[l]);
      }
    } else {
      if (dn_state_bf16_) {
        dn_states_[l].ssm_state = nullptr;
        dn_states_[l].ssm_state_bf16 = reinterpret_cast<uint16_t*>(rec_b + dn_ssm_off[l]);
      } else {
        dn_states_[l].ssm_state = reinterpret_cast<float*>(rec_b + dn_ssm_off[l]);
        dn_states_[l].ssm_state_bf16 = nullptr;
      }
      dn_states_[l].conv_state = reinterpret_cast<float*>(rec_b + dn_conv_off[l]);
      dn_states_[l].conv_pos = 0;
    }
  }
  engram_conv_state_ = reinterpret_cast<float*>(rec_b + eng_conv_off);
  // Ticket 32a + T36: default bound slot covers [0, max_seq_len_) (never exceeding scratch bounds).
  qsa_arena_views_ = qsa_states_;
  slot_base_ = 0;
  slot_rows_ = max_seq_len_;
  kpool_ = kpool;
  kv_row_bytes_ = kv_row_b;
  idx_row_bytes_ = idx_row_b;
  {
    uint32_t n_qsa = 0;
    for (uint32_t l = 0; l < L; ++l) {
      if (qsa_layer_bytes[l] > 0ULL) ++n_qsa;
    }
    kv_bytes_per_row_ = n_qsa * (2ULL * kv_row_bytes_ + idx_row_bytes_ + idx_row_bytes_ / kpool);
  }

  token_ids_dev = reinterpret_cast<uint32_t*>(sc_b + lay.token_ids.offset);
  tok_emb_dev = reinterpret_cast<float*>(sc_b + lay.tok_emb.offset);
  res_hc_dev = reinterpret_cast<float*>(sc_b + lay.res_hc.offset);
  x_norm_dev = reinterpret_cast<float*>(sc_b + lay.x_norm.offset);
  down_inject_dev = reinterpret_cast<float*>(sc_b + lay.down_inject.offset);
  lo_dev = reinterpret_cast<float*>(sc_b + lay.lo.offset);
  inject_dev = reinterpret_cast<float*>(sc_b + lay.inject.offset);
  gate_hc_dev = reinterpret_cast<float*>(sc_b + lay.gate_hc.offset);
  mixed_dev = reinterpret_cast<float*>(sc_b + lay.mixed.offset);
  mixed_f16_dev = reinterpret_cast<uint16_t*>(sc_b + lay.mixed_f16.offset);
  y_sub_dev = reinterpret_cast<float*>(sc_b + lay.y_sub.offset);

  ple_emb_dev = reinterpret_cast<float*>(sc_b + lay.ple_emb.offset);
  ple_key_dev = reinterpret_cast<float*>(sc_b + lay.ple_key.offset);
  ple_val_dev = reinterpret_cast<float*>(sc_b + lay.ple_val.offset);
  ple_scratch_dev = reinterpret_cast<float*>(sc_b + lay.ple_scratch.offset);
  ple_debug_gate_dev = reinterpret_cast<float*>(sc_b + lay.ple_debug_gate.offset);
  ple_debug_gated_dev = reinterpret_cast<float*>(sc_b + lay.ple_debug_gated.offset);
  ple_debug_conv_dev = reinterpret_cast<float*>(sc_b + lay.ple_debug_conv.offset);

  dn_qkvz_dev = reinterpret_cast<float*>(sc_b + lay.dn_qkvz.offset);
  dn_ba_dev = reinterpret_cast<float*>(sc_b + lay.dn_ba.offset);
  dn_gd_dev = reinterpret_cast<float*>(sc_b + lay.dn_gd.offset);
  dn_beta_dev = reinterpret_cast<float*>(sc_b + lay.dn_beta.offset);
  dn_softplus_dev = reinterpret_cast<float*>(sc_b + lay.dn_softplus.offset);
  dn_conv_raw_dev = reinterpret_cast<float*>(sc_b + lay.dn_conv_raw.offset);
  dn_conv_silu_dev = reinterpret_cast<float*>(sc_b + lay.dn_conv_silu.offset);
  dn_q_dev = reinterpret_cast<float*>(sc_b + lay.dn_q.offset);
  dn_k_dev = reinterpret_cast<float*>(sc_b + lay.dn_k.offset);
  dn_v_dev = reinterpret_cast<float*>(sc_b + lay.dn_v.offset);
  dn_o_dev = reinterpret_cast<float*>(sc_b + lay.dn_o.offset);
  dn_onorm_dev = reinterpret_cast<float*>(sc_b + lay.dn_onorm.offset);
  dn_ssm_f32_scratch_dev = reinterpret_cast<float*>(sc_b + lay.dn_ssm_f32_scratch.offset);

  qsa_qg_raw_dev = reinterpret_cast<float*>(sc_b + lay.qsa_qg_raw.offset);
  qsa_k_raw_dev = reinterpret_cast<float*>(sc_b + lay.qsa_k_raw.offset);
  qsa_v_raw_dev = reinterpret_cast<float*>(sc_b + lay.qsa_v_raw.offset);
  qsa_q_dev = reinterpret_cast<float*>(sc_b + lay.qsa_q.offset);
  qsa_gate_dev = reinterpret_cast<float*>(sc_b + lay.qsa_gate.offset);
  qsa_q_normed_dev = reinterpret_cast<float*>(sc_b + lay.qsa_q_normed.offset);
  qsa_k_normed_dev = reinterpret_cast<float*>(sc_b + lay.qsa_k_normed.offset);
  qsa_idx_q_raw_dev = reinterpret_cast<float*>(sc_b + lay.qsa_idx_q_raw.offset);
  qsa_idx_k_raw_dev = reinterpret_cast<float*>(sc_b + lay.qsa_idx_k_raw.offset);
  qsa_idx_q_dev = reinterpret_cast<float*>(sc_b + lay.qsa_idx_q.offset);
  qsa_selected_blocks_dev = reinterpret_cast<uint32_t*>(sc_b + lay.qsa_selected_blocks.offset);
  qsa_selected_counts_dev = reinterpret_cast<uint32_t*>(sc_b + lay.qsa_selected_counts.offset);
  qsa_idx_scores_dev = reinterpret_cast<float*>(sc_b + lay.qsa_idx_scores.offset);
  qsa_visible_mask_dev = reinterpret_cast<uint8_t*>(sc_b + lay.qsa_visible_mask.offset);
  qsa_attn_pregate_dev = reinterpret_cast<float*>(sc_b + lay.qsa_attn_pregate.offset);
  qsa_attn_gated_dev = reinterpret_cast<float*>(sc_b + lay.qsa_attn_gated.offset);
  qsa_hisa_coarse_sel_dev = reinterpret_cast<uint32_t*>(sc_b + lay.qsa_hisa_coarse_sel.offset);
  qsa_hisa_coarse_cnt_dev = reinterpret_cast<uint32_t*>(sc_b + lay.qsa_hisa_coarse_cnt.offset);

  moe_router_logits_dev = reinterpret_cast<float*>(sc_b + lay.moe_router_logits.offset);
  moe_expert_ids_dev = reinterpret_cast<uint32_t*>(sc_b + lay.moe_expert_ids.offset);
  moe_expert_weights_dev = reinterpret_cast<float*>(sc_b + lay.moe_expert_weights.offset);
  moe_gate_dev = reinterpret_cast<float*>(sc_b + lay.moe_gate.offset);
  moe_up_dev = reinterpret_cast<float*>(sc_b + lay.moe_up.offset);
  moe_out_dev = reinterpret_cast<float*>(sc_b + lay.moe_out.offset);

  logits_dev = reinterpret_cast<float*>(sc_b + lay.logits.offset);
  token_history_.reserve(max_seq_len_);

  return reset();
}

Result<void> Qwen4State::bind_kv_rows(uint32_t base, uint32_t rows) {
  if (rows == 0u || rows > max_seq_len_ || static_cast<uint64_t>(base) + rows > kv_pool_rows_ ||
      (base % 64u) != 0u || (base % kpool_) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Qwen4State::bind_kv_rows: bad slot range");
  }
  const uint64_t base64 = static_cast<uint64_t>(base);
  for (size_t l = 0; l < qsa_states_.size(); ++l) {
    const QsaLayerState& a = qsa_arena_views_[l];
    if (a.k_cache == nullptr) continue;
    QsaLayerState& v = qsa_states_[l];
    v.k_cache = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(a.k_cache) + base64 * kv_row_bytes_);
    v.v_cache = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(a.v_cache) + base64 * kv_row_bytes_);
    v.idx_k_raw =
        reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(a.idx_k_raw) + base64 * idx_row_bytes_);
    v.idx_k_pool = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(a.idx_k_pool) +
                                               (base64 / kpool_) * idx_row_bytes_);
    if (a.super_k_fp16 != nullptr) {
      const uint64_t super_off = base64 / (static_cast<uint64_t>(kpool_) * 16ULL);
      v.super_k_fp16 = reinterpret_cast<uint16_t*>(
          reinterpret_cast<uint8_t*>(a.super_k_fp16) + super_off * idx_row_bytes_);
      v.super_rmax = a.super_rmax + super_off;
    }
    if (a.idx_k_pool_i8 != nullptr) {
      const uint64_t pool_off = base64 / kpool_;
      v.idx_k_pool_i8 = a.idx_k_pool_i8 + pool_off * indexer_head_dim_;
      v.idx_k_pool_scale_fp16 = a.idx_k_pool_scale_fp16 + pool_off;
    }
  }
  const bool same_base = (slot_base_ == base && slot_rows_ > 0u);
  slot_base_ = base;
  slot_rows_ = rows;
  if (same_base) {
    // v1.6 T07 cold-review fix: same-base trims/grows keep the already-built INT8/HISA prefix
    // (only clamp to rows/current position); never force full [0, pos/4) re-quantization.
    const uint32_t cap_pools = std::min<uint32_t>(seq_len_ / kpool_, rows / kpool_);
    for (auto& b : qsa_i8_built_pools_) b = std::min(b, cap_pools);
    const uint32_t cap_super = cap_pools / 16u;
    for (auto& s : qsa_hisa_built_super_) s = std::min(s, cap_super);
  } else {
    reset_qsa_indexer_aux_watermarks(0u, 0u);
  }
  return Result<void>::Ok();
}

void Qwen4State::restore_qsa_indexer_aux_watermarks(const std::vector<uint32_t>& i8_pools,
                                                    const std::vector<uint32_t>& hisa_super,
                                                    uint32_t max_pos) noexcept {
  const uint32_t cap_pools = max_pos / kpool_;
  const uint32_t cap_super = cap_pools / 16u;
  if (i8_pools.size() == qsa_i8_built_pools_.size()) {
    for (size_t l = 0; l < qsa_i8_built_pools_.size(); ++l) {
      qsa_i8_built_pools_[l] = std::min(i8_pools[l], cap_pools);
    }
  } else {
    std::fill(qsa_i8_built_pools_.begin(), qsa_i8_built_pools_.end(), 0u);
  }
  if (hisa_super.size() == qsa_hisa_built_super_.size()) {
    for (size_t l = 0; l < qsa_hisa_built_super_.size(); ++l) {
      qsa_hisa_built_super_[l] = std::min(hisa_super[l], cap_super);
    }
  } else {
    std::fill(qsa_hisa_built_super_.begin(), qsa_hisa_built_super_.end(), 0u);
  }
}

void Qwen4State::clamp_qsa_indexer_aux_watermarks(uint32_t max_pos) noexcept {
  const uint32_t cap_pools = max_pos / kpool_;
  const uint32_t cap_super = cap_pools / 16u;
  for (auto& b : qsa_i8_built_pools_) b = std::min(b, cap_pools);
  for (auto& s : qsa_hisa_built_super_) s = std::min(s, cap_super);
}

QsaLayerState Qwen4State::qsa_view_at(size_t l, uint32_t base) const noexcept {
  QsaLayerState v{};
  if (l >= qsa_arena_views_.size()) return v;
  const QsaLayerState& a = qsa_arena_views_[l];
  if (a.k_cache == nullptr) return v;
  const uint64_t base64 = static_cast<uint64_t>(base);
  v.k_cache = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(a.k_cache) + base64 * kv_row_bytes_);
  v.v_cache = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(a.v_cache) + base64 * kv_row_bytes_);
  v.idx_k_raw = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(a.idx_k_raw) + base64 * idx_row_bytes_);
  v.idx_k_pool = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(a.idx_k_pool) +
                                             (base64 / kpool_) * idx_row_bytes_);
  if (a.idx_k_pool_i8 != nullptr) {
    const uint64_t pool_off = base64 / kpool_;
    v.idx_k_pool_i8 = a.idx_k_pool_i8 + pool_off * indexer_head_dim_;
    v.idx_k_pool_scale_fp16 = a.idx_k_pool_scale_fp16 + pool_off;
  }
  return v;
}

// Copies `bytes` from `src` to `dst` inside one device arena; overlapping ranges go in pieces no larger
// than the distance between them, front-to-back when moving down and back-to-front when moving up.
Result<void> move_device_bytes(runtime::ZeArenaAllocator* alloc, uint8_t* dst, const uint8_t* src,
                               uint64_t bytes) {
  if (bytes == 0u || dst == src) return Result<void>::Ok();
  const uint64_t dist = (dst > src) ? static_cast<uint64_t>(dst - src) : static_cast<uint64_t>(src - dst);
  const uint64_t piece = std::min<uint64_t>(bytes, std::max<uint64_t>(dist, 1u));
  if (dst < src) {
    for (uint64_t off = 0; off < bytes; off += piece) {
      const uint64_t n = std::min<uint64_t>(piece, bytes - off);
      auto r = alloc->copy_device(dst + off, src + off, static_cast<size_t>(n));
      if (!r.ok()) return r;
    }
  } else {
    uint64_t end = bytes;
    while (end > 0u) {
      const uint64_t n = std::min<uint64_t>(piece, end);
      end -= n;
      auto r = alloc->copy_device(dst + end, src + end, static_cast<size_t>(n));
      if (!r.ok()) return r;
    }
  }
  return Result<void>::Ok();
}

Result<void> Qwen4State::copy_kv_rows(uint32_t src_base, uint32_t dst_base, uint32_t n) {
  if (!allocator_) return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4State not allocated");
  if (n == 0u || src_base == dst_base) return Result<void>::Ok();
  if (static_cast<uint64_t>(src_base) + n > kv_pool_rows_ ||
      static_cast<uint64_t>(dst_base) + n > kv_pool_rows_ ||
      (src_base % kpool_) != 0u || (dst_base % kpool_) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Qwen4State::copy_kv_rows: bad range");
  }
  const uint64_t pool_rows = (static_cast<uint64_t>(n) + kpool_ - 1u) / kpool_;
  for (const QsaLayerState& a : qsa_arena_views_) {
    if (a.k_cache == nullptr) continue;
    auto mv = [&](void* arena, uint64_t row_bytes, uint64_t src_row, uint64_t dst_row, uint64_t rows) {
      auto* b = static_cast<uint8_t*>(arena);
      return move_device_bytes(allocator_, b + dst_row * row_bytes, b + src_row * row_bytes, rows * row_bytes);
    };
    auto r = mv(a.k_cache, kv_row_bytes_, src_base, dst_base, n);
    if (r.ok()) r = mv(a.v_cache, kv_row_bytes_, src_base, dst_base, n);
    if (r.ok()) r = mv(a.idx_k_raw, idx_row_bytes_, src_base, dst_base, n);
    if (r.ok()) r = mv(a.idx_k_pool, idx_row_bytes_, src_base / kpool_, dst_base / kpool_, pool_rows);
    if (r.ok() && a.super_k_fp16 != nullptr) {
      const uint64_t s_step = static_cast<uint64_t>(kpool_) * 16ULL;
      const uint64_t s_rows = (static_cast<uint64_t>(n) + s_step - 1ULL) / s_step;
      r = mv(a.super_k_fp16, idx_row_bytes_, src_base / s_step, dst_base / s_step, s_rows);
      if (r.ok()) r = mv(a.super_rmax, sizeof(float), src_base / s_step, dst_base / s_step, s_rows);
    }
    if (r.ok() && a.idx_k_pool_i8 != nullptr) {
      r = mv(a.idx_k_pool_i8, indexer_head_dim_, src_base / kpool_, dst_base / kpool_, pool_rows);
      if (r.ok()) {
        r = mv(a.idx_k_pool_scale_fp16, sizeof(uint16_t), src_base / kpool_, dst_base / kpool_,
               pool_rows);
      }
    }
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
}

Result<void> Qwen4State::ensure_vision_rope_buffers(uint32_t rows, uint32_t pools) {
  if (allocator_ == nullptr) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "state not allocated");
  }
  const uint32_t kpool = (kpool_ > 0u) ? kpool_ : 4u;
  const uint32_t target_rows = std::max<uint32_t>(std::max<uint32_t>(max_chunk_, 64u), rows);
  const uint32_t target_pools = std::max<uint32_t>((max_seq_len_ / kpool) + 2u, pools);
  if (vision_pos3_ == nullptr || target_rows > vision_pos3_rows_) {
    auto r =
        allocator_->alloc_host_handoff(static_cast<uint64_t>(target_rows) * 3ULL * sizeof(uint32_t));
    if (!r.ok()) return Result<void>::Err(r.error(), r.message());
    if (vision_pos3_) allocator_->free_host_handoff(vision_pos3_);
    vision_pos3_ = static_cast<uint32_t*>(r.value());
    vision_pos3_rows_ = target_rows;
  }
  if (vision_pool_pos3_ == nullptr || target_pools > vision_pool_pos3_pools_) {
    auto r = allocator_->alloc_host_handoff(static_cast<uint64_t>(target_pools) * 3ULL *
                                            sizeof(uint32_t));
    if (!r.ok()) return Result<void>::Err(r.error(), r.message());
    if (vision_pool_pos3_) allocator_->free_host_handoff(vision_pool_pos3_);
    vision_pool_pos3_ = static_cast<uint32_t*>(r.value());
    vision_pool_pos3_pools_ = target_pools;
  }
  return Result<void>::Ok();
}

Result<void> Qwen4State::ensure_vision_rope_buffers_for_context() {
  const uint32_t kpool = (kpool_ > 0u) ? kpool_ : 4u;
  return ensure_vision_rope_buffers(std::max<uint32_t>(max_chunk_, 64u),
                                    (max_seq_len_ / kpool) + 2u);
}

Result<void> Qwen4State::ensure_batch_vision_rope_buffers(uint32_t vis_rows,
                                                          uint32_t pos3_rows,
                                                          uint32_t pools) {
  if (allocator_ == nullptr) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "state not allocated");
  }
  if (vis_rows == 0u) return Result<void>::Ok();
  if (vis_rows > kMaxBatchVisionPoolSlots) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "batched vision rows exceed pool buffer slot capacity");
  }
  const uint32_t kpool = (kpool_ > 0u) ? kpool_ : 4u;
  const uint32_t target_pools = std::max<uint32_t>((max_seq_len_ / kpool) + 2u, pools);
  // Slot 0 shares `vision_pool_pos3_` (0 extra bytes for 1 picture + N text chats).
  auto rb = ensure_vision_rope_buffers(std::max<uint32_t>(max_chunk_, 64u), target_pools);
  if (!rb.ok()) return rb;

  const uint32_t target_pos3 = std::max<uint32_t>(std::max<uint32_t>(max_chunk_, 64u), pos3_rows);
  if (batch_vision_pos3_ == nullptr || target_pos3 > batch_vision_pos3_rows_) {
    auto r = allocator_->alloc_host_handoff(static_cast<uint64_t>(target_pos3) * 3ULL *
                                            sizeof(uint32_t));
    if (!r.ok()) return Result<void>::Err(r.error(), r.message());
    if (batch_vision_pos3_) allocator_->free_host_handoff(batch_vision_pos3_);
    batch_vision_pos3_ = static_cast<uint32_t*>(r.value());
    batch_vision_pos3_rows_ = target_pos3;
  }

  for (uint32_t s = 1u; s < vis_rows; ++s) {
    const uint32_t idx = s - 1u;
    if (batch_vision_pool_pos3_[idx] == nullptr || target_pools > batch_vision_pool_pos3_pools_[idx]) {
      auto r = allocator_->alloc_host_handoff(static_cast<uint64_t>(target_pools) * 3ULL *
                                              sizeof(uint32_t));
      if (!r.ok()) return Result<void>::Err(r.error(), r.message());
      if (batch_vision_pool_pos3_[idx]) allocator_->free_host_handoff(batch_vision_pool_pos3_[idx]);
      batch_vision_pool_pos3_[idx] = static_cast<uint32_t*>(r.value());
      batch_vision_pool_pos3_pools_[idx] = target_pools;
    }
  }
  return Result<void>::Ok();
}

Result<void> Qwen4State::reset() {
  if (!allocator_) return Result<void>::Ok();
  auto r = allocator_->zero_device(recurrent_arena_, recurrent_arena_bytes_);
  if (!r.ok()) return r;
  for (auto& dn : dn_states_) dn.conv_pos = 0;
  engram_conv_pos_ = 0;
  seq_len_ = 0;
  token_history_.clear();
  rope_.clear();  // V05: a reset conversation has no picture, so no rope offset
  reset_qsa_indexer_aux_watermarks(0u, 0u);
  return Result<void>::Ok();
}

}  // namespace arcjet::models::qwen4
