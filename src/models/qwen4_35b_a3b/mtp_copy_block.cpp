// Ticket 25: wide copy-block verify for prompt lookup -- the `Qwen4MtpRunner` side.
//
// Everything here is behind `ARCJET_COPY_BLOCK` (default ON since deploy #5; `=0` turns it off) and
// greedy requests only. The
// policy (which block length, probation, cost gate) is pure host logic in `copy_block.{h,cpp}`;
// this file owns the wide-only device buffers, the graph-slot lookup and the wide step itself. The
// verify graph is the same `record_verify_graph` as the narrow path, recorded for M = 5, 6, 7, 8, 9,
// 13, 17, 25 or 33 rows, and the rollback is the snapshot + replay rollback, so a rejected wide
// block costs `snapshot restore + replay of the committed rows` (bounded by what was committed,
// not by M). Rung 4 verifies M = 5 rows, the same row count as the narrow K=4 tape path. In Ticket
// 14 tape mode (the default) narrow steps use the 5-row delta tape; a wide step with M > 5
// normalizes the ping-pong state first and then verifies / rolls back in place (`tape_rows`).

#include "mtp_runner.h"
#include "xe_seq_v16.h"

#include <algorithm>
#include <chrono>
#include <initializer_list>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace arcjet::models::qwen4 {

namespace {

inline uint64_t wide_align_up_64(uint64_t v) noexcept {
  return (v + 63ULL) & ~63ULL;
}

/// Same offset carving as the narrow buffers in `Qwen4MtpRunner::init` (64-byte aligned slots).
class WideCarver {
 public:
  uint64_t reserve(uint64_t bytes) noexcept {
    const uint64_t off = offset_;
    offset_ = wide_align_up_64(offset_ + bytes);
    return off;
  }
  uint64_t total_bytes() const noexcept { return offset_; }

 private:
  uint64_t offset_ = 0;
};

/// Largest `M * splits` over every verify width the wide path can record, mirroring
/// `choose_qsa_splits` (target 64 work-groups, 1..32 splits). M=1 is included so the wide rebind
/// also keeps enough scratch for draft steps' fixed max-32 split layout (32 slices). The recording
/// path re-checks the real value against the capacity and fails loudly, so a divergence here can
/// never become a silent out-of-bounds write.
uint64_t max_qsa_split_rows(uint32_t max_rows, uint32_t num_kv_heads, uint32_t gqa_group) noexcept {
  const uint32_t q_chunks = (gqa_group + 7u) >> 3;
  uint64_t best = 0;
  for (uint32_t m = 1u; m <= max_rows; ++m) {
    const uint32_t base_wgs = std::max(1u, m * num_kv_heads * q_chunks);
    uint32_t splits = (64u + base_wgs - 1u) / base_wgs;
    splits = std::max(1u, std::min(32u, splits));
    best = std::max<uint64_t>(best, static_cast<uint64_t>(m) * splits);
  }
  return best;
}

}  // namespace

Result<void> Qwen4MtpRunner::init_wide_resources() {
  copy_block_active_ = false;
  // v1.8 Review 1 (#7): preserve TreeWY 16-row capacity when ARCJET_COPY_BLOCK=0!
  verify_rows_cap_ = std::max<uint32_t>(verify_rows_cap_, kMaxVerifyM);
  const char* sampled_env = std::getenv("ARCJET_COPY_BLOCK_SAMPLED");
  if (sampled_env == nullptr || sampled_env[0] == '\0') {
    sampled_env = std::getenv("ARCJET_SAMPLED_COPY_BLOCK");
  }
  sampled_copy_block_enabled_ = parse_sampled_copy_block_env(sampled_env);

  auto parsed = parse_copy_block_config(std::getenv("ARCJET_COPY_BLOCK"),
                                        std::getenv("ARCJET_COPY_BLOCK_MAX_LEN"),
                                        std::getenv("ARCJET_COPY_BLOCK_GATE"),
                                        std::getenv("ARCJET_COPY_BLOCK_PROBATION_LEN"),
                                        std::getenv("ARCJET_COPY_BLOCK_GATE_MARGIN"));
  if (!parsed.ok()) return Result<void>::Err(parsed.error(), parsed.message());
  const CopyBlockConfig ccfg = parsed.value();
  copy_policy_.set_config(ccfg);
  // v1.8 Wave 4: DFlash2 (K = 5..7 -> M = 6..8) requires wide verify buffers even when the
  // Copy-Block policy itself is disabled; only the policy is skipped in that case.
  const bool dflash2_needs_wide = (draft_provider_kind_ != DraftProviderKind::kMtp);
  if (!ccfg.enabled && !dflash2_needs_wide) return Result<void>::Ok();  // flag off: no allocation
  // v1.8 Review 1 (#14): wide M=17..33 copy blocks exceed hetero CpuMoeWorker kHeteroMaxTokens=16
  // (TreeWY Stage 0/1.5 already verifies up to B=16 verbatim copy blocks natively under hetero!).
  if (weights_->has_hetero_moe()) return Result<void>::Ok();

  if (state_->max_chunk() < kCopyMaxRows) {
    std::fprintf(stderr,
                 "[arcjet-copy-block] disabled: engine scratch holds %u rows, wide verify needs %u "
                 "(raise ARCJET_PREFILL_CHUNK)\n",
                 state_->max_chunk(), kCopyMaxRows);
    return Result<void>::Ok();
  }

  const auto& cfg = weights_->config();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t V = cfg.vocab_size;
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t rows = kCopyMaxRows;
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;

  WideCarver carver;
  const uint64_t o_vl = carver.reserve(static_cast<uint64_t>(rows) * V * sizeof(float));
  const uint64_t o_va = carver.reserve(static_cast<uint64_t>(rows) * sizeof(uint32_t));
  const uint64_t eu_bytes = xe::mtp::expert_union_scratch_bytes(
      rows, cfg.num_experts_per_tok, cfg.num_experts, D, cfg.moe_intermediate_size);
  const uint64_t o_eu = carver.reserve(eu_bytes);

  uint64_t qsa_cap_slices = 0;
  uint64_t o_qs = 0;
  if (cfg.qsa_head_dim == 256u && cfg.qsa_num_kv_heads > 0u &&
      (cfg.qsa_num_attention_heads % cfg.qsa_num_kv_heads) == 0u) {
    const uint32_t gqa_group = cfg.qsa_num_attention_heads / cfg.qsa_num_kv_heads;
    qsa_cap_slices = static_cast<uint64_t>(cfg.qsa_num_attention_heads) *
                     max_qsa_split_rows(rows, cfg.qsa_num_kv_heads, gqa_group);
    o_qs = carver.reserve(qsa_cap_slices * (256ULL + 2ULL) * sizeof(float));
  }

  const uint64_t o_eng = carver.reserve(static_cast<uint64_t>(rows) * FLAT * sizeof(float));
  std::vector<uint64_t> o_qkv(L, 0), o_dk(L, 0), o_dv(L, 0), o_dgd(L, 0), o_db(L, 0);
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      const uint32_t stride = saved_dn_slices_[l].qkv_stride;  // already set by init()
      o_qkv[l] = carver.reserve(static_cast<uint64_t>(rows) * stride * sizeof(float));
      o_dk[l] = carver.reserve(static_cast<uint64_t>(rows) * dn_kdim * sizeof(float));
      o_dv[l] = carver.reserve(static_cast<uint64_t>(rows) * dn_vdim * sizeof(float));
      o_dgd[l] =
          carver.reserve(static_cast<uint64_t>(rows) * cfg.deltanet_num_v_heads * sizeof(float));
      o_db[l] =
          carver.reserve(static_cast<uint64_t>(rows) * cfg.deltanet_num_v_heads * sizeof(float));
    }
  }
  (void)dn_cch;

  // Ticket 14 tape mode keeps no full-state snapshot (narrow steps use the 5-row delta tape). Wide
  // steps verify in place and roll back by snapshot + replay (`tape_rows(M)` is false for
  // M > kMaxVerifyM), so they need the snapshot arena the replay mode allocates in init().
  // Deploy #5: the wide path is on by default, so an allocation failure here must not fail the
  // model load: free what this function allocated, say so, and keep the narrow path (nothing has
  // been rebound yet). An invalid ARCJET_COPY_BLOCK* value above still fails loudly.
  auto decline = [&](const char* what, const std::string& msg, void* snapshot_owned) {
    if (snapshot_owned != nullptr) {
      allocator_->free_device_arena(snapshot_owned);
      recurrent_snapshot_dev_ = nullptr;
    }
    std::fprintf(stderr,
                 "[arcjet-copy-block] disabled: could not allocate %s (%s); narrow verify only\n",
                 what, msg.c_str());
    return Result<void>::Ok();
  };
  void* snapshot_owned = nullptr;
  if (recurrent_snapshot_dev_ == nullptr) {
    auto snap = allocator_->alloc_device_arena(state_->recurrent_arena_bytes());
    if (!snap.ok()) return decline("the state snapshot for wide rollback", snap.message(), nullptr);
    recurrent_snapshot_dev_ = snap.value();  // freed in shutdown()
    snapshot_owned = recurrent_snapshot_dev_;
  }

  auto arena = allocator_->alloc_device_arena(std::max<uint64_t>(carver.total_bytes(), 4096ULL));
  if (!arena.ok()) return decline("the wide verify buffers", arena.message(), snapshot_owned);
  auto host_argmax =
      allocator_->alloc_host_handoff(static_cast<uint64_t>(rows) * sizeof(uint32_t));
  if (!host_argmax.ok()) {
    allocator_->free_device_arena(arena.value());
    return decline("the wide argmax handoff", host_argmax.message(), snapshot_owned);
  }

  // Commit: rebind the shared verify / rollback buffers to their 33-row versions. The narrow path
  // (M <= 5) keeps working unchanged on the first rows of the larger buffers.
  wide_arena_ = arena.value();
  wide_arena_bytes_ = std::max<uint64_t>(carver.total_bytes(), 4096ULL);
  auto* b = static_cast<uint8_t*>(wide_arena_);
  verify_logits_dev_ = reinterpret_cast<float*>(b + o_vl);
  verify_argmax_dev_ = reinterpret_cast<uint32_t*>(b + o_va);
  xe::mtp::bind_expert_union_scratch(b + o_eu, rows, cfg.num_experts_per_tok, cfg.num_experts, D,
                                     cfg.moe_intermediate_size, eu_scratch_);
  if (qsa_cap_slices > 0ULL) {
    qsa_split_scratch_dev_ = reinterpret_cast<float*>(b + o_qs);
    qsa_split_cap_slices_ = qsa_cap_slices;
  }
  saved_engram_normed_dev_ = reinterpret_cast<float*>(b + o_eng);
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      saved_dn_slices_[l].qkv_dev = reinterpret_cast<float*>(b + o_qkv[l]);
      saved_dn_slices_[l].k_dev = reinterpret_cast<float*>(b + o_dk[l]);
      saved_dn_slices_[l].v_dev = reinterpret_cast<float*>(b + o_dv[l]);
      saved_dn_slices_[l].gd_dev = reinterpret_cast<float*>(b + o_dgd[l]);
      saved_dn_slices_[l].beta_dev = reinterpret_cast<float*>(b + o_db[l]);
    }
  }
  narrow_argmax_host_ = verify_argmax_host_;  // freed in shutdown()
  verify_argmax_host_ = static_cast<uint32_t*>(host_argmax.value());
  verify_rows_cap_ = rows;
  return Result<void>::Ok();
}

bool verify_uses_radix_partitioned(bool radix_active, uint32_t M) noexcept {
  return radix_active && M > 0u && M <= xe::seq::kQsaRadixMaxPartitionedT;
}

MtpRebindGraphRefreshPlan plan_mtp_rebind_graph_refresh(bool copy_block_active,
                                                        bool mutable_supported,
                                                        bool qsa_radix_topk_enabled,
                                                        uint32_t seq_len,
                                                        bool for_greedy,
                                                        bool prompt_lookup_enabled) noexcept {
  MtpRebindGraphRefreshPlan plan{};
  plan.arm_radix_regime = mutable_supported;
  plan.radix_active = xe::seq::qsa_radix_long_context_active(qsa_radix_topk_enabled, seq_len);
  plan.record_greedy_wide =
      copy_block_active && mutable_supported && for_greedy && prompt_lookup_enabled;
  return plan;
}

Result<void> Qwen4MtpRunner::prerecord_greedy_wide_graphs(PerSlotMtpGraphs& sg,
                                                          uint32_t seq_len,
                                                          uint32_t* recorded_out,
                                                          uint32_t* failed_rows_out) {
  const CopyBlockConfig& c = copy_policy_.config();
  uint32_t recorded = 0u;
  const bool have_model = (weights_ != nullptr && state_ != nullptr);
  const uint32_t kpool =
      (have_model && weights_->config().indexer_compress_ratio > 0u)
          ? weights_->config().indexer_compress_ratio
          : 4u;
  const bool radix_active =
      xe::seq::qsa_radix_long_context_active(qsa_radix_topk_enabled_, seq_len);
  for (uint32_t ri = 0u; ri < kCopyLadderRungs; ++ri) {
    if (kCopyLadderLen[ri] > c.max_len) continue;
    const uint32_t M = copy_rows_for_len(kCopyLadderLen[ri]);
    for (uint32_t p = 0u; p < 2u; ++p) {
      const bool use_qsa_mask = (p == 1u);
      bool use_shared_verify = false;
      if (seq_len > 0u && have_model) {
        const auto& cfg = weights_->config();
        const bool use_compact_split = qsa_compact_split_verify_active(
            state_->qsa_compact_scratch() && state_->qsa_selected_blocks_dev != nullptr &&
                state_->qsa_selected_counts_dev != nullptr,
            state_->kv_quant_mode(), use_qsa_mask, radix_active, M, cfg.qsa_head_dim, kpool,
            cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, qsa_compact_split_enabled_);
        use_shared_verify = mtp_verify_should_use_shared_kv(use_compact_split, seq_len, M, cfg,
                                                            state_->kv_quant_mode());
      }
      const uint32_t s = use_shared_verify ? 1u : 0u;
      CachedGraph& slot = sg.wide_verify_graphs[ri][p][s][0];
      if (slot.recorded) continue;
      auto r = ensure_mutable_cl(slot);
      if (r.ok() && !slot.cl.is_mutable()) {
        r = Result<void>::Err(ErrorCode::UNSUPPORTED, "wide graph is not mutable");
      }
      if (r.ok()) {
        r = record_verify_graph(slot.cl, M, use_qsa_mask, use_shared_verify,
                                VerifyReadoutMode::kGreedyArgmax, nullptr, nullptr, nullptr);
      }
      if (!r.ok()) {
        if (failed_rows_out != nullptr) *failed_rows_out = M;
        if (recorded_out != nullptr) *recorded_out = recorded;
        return r;
      }
      slot.recorded = true;
      ++recorded;
    }
  }
  if (recorded_out != nullptr) *recorded_out = recorded;
  return Result<void>::Ok();
}

void Qwen4MtpRunner::finish_wide_init() noexcept {
  copy_block_active_ = false;
  const CopyBlockConfig& c = copy_policy_.config();
  if (wide_arena_ == nullptr) return;
  if (!c.enabled) {
    // v1.8 Wave 4: ARCJET_COPY_BLOCK=0 with DFlash2 active still needs the replay rollback graph
    // when tape mode is enabled so M=6..8 DFlash2 rejections roll back cleanly.
    if (draft_provider_kind_ != DraftProviderKind::kMtp && mutable_supported_ &&
        rollback_mode_ == MtpRollbackMode::kPingPongTape) {
      auto& sg = cur_slot_graphs();
      auto r = ensure_mutable_cl(sg.wide_rollback_graph);
      if (r.ok() && sg.wide_rollback_graph.cl.is_mutable()) {
        (void)record_rollback_graph(sg.wide_rollback_graph, /*tape=*/false);
      }
    }
    return;
  }
  if (!mutable_supported_) {
    std::fprintf(stderr,
                 "[arcjet-copy-block] disabled: mutable command lists are unavailable (wide verify "
                 "graphs cannot be replayed)\n");
    return;
  }
  // Pre-record the greedy wide graphs the ladder can reach (unpruned + pruned QSA variants per rung)
  // for the init-context shared-KV verdict ([0] = per-row at short context) so no greedy request
  // pays graph recording mid-stream and the cost gate never sees it. The other shared-KV variant
  // ([1] = shared-KV at long context) and the sampled wide graphs ([1] = top_k<=256, [2] = wide
  // Z_all/Gumbel) record lazily on first hit and subtract their recording time from the cost gate.
  auto& sg = cur_slot_graphs();
  const auto t_rec0 = std::chrono::steady_clock::now();
  uint32_t recorded = 0u;
  uint32_t failed_rows = 0u;
  auto r_wide = prerecord_greedy_wide_graphs(sg, /*seq_len=*/0u, &recorded, &failed_rows);
  if (!r_wide.ok()) {
    std::fprintf(stderr,
                 "[arcjet-copy-block] disabled: could not record the %u-row wide verify graph: "
                 "%s\n",
                 failed_rows, r_wide.message().c_str());
    return;
  }
  if (rollback_mode_ == MtpRollbackMode::kPingPongTape) {
    // rollback_graph holds the tape form; wide rejections need the snapshot + replay form.
    auto r = ensure_mutable_cl(sg.wide_rollback_graph);
    if (r.ok() && !sg.wide_rollback_graph.cl.is_mutable()) {
      r = Result<void>::Err(ErrorCode::UNSUPPORTED, "wide rollback graph is not mutable");
    }
    if (r.ok()) r = record_rollback_graph(sg.wide_rollback_graph, /*tape=*/false);
    if (!r.ok()) {
      std::fprintf(stderr,
                   "[arcjet-copy-block] disabled: could not record the replay rollback graph for "
                   "wide steps in tape mode: %s\n",
                   r.message().c_str());
      return;
    }
  }
  sg.eager_stale = false;
  graphs_stale_ = false;
  const double rec_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rec0).count();
  copy_block_active_ = true;
  // v1.7 Ticket 05: M=5..8 rungs (L=4..7) route through record_verify_graph(..., use_shared_verify=false),
  // so at long context (radix_active && Q8G32) they automatically dispatch qsa_flash_compact_gqa8_split_q8g32.
  std::fprintf(stderr,
               "[arcjet-copy-block] enabled: max_len=%u probation_len=%u gate=%s gate_margin=%.3f "
               "rows_cap=%u wide_buffers=%llu MiB prerecorded_graphs=%u in %.0f ms wide_rollback=%s "
               "sampled=%s compact_split=%s\n",
               c.max_len, c.probation_len, c.gate_enabled ? "on" : "off", c.gate_margin,
               verify_rows_cap_,
               static_cast<unsigned long long>(wide_arena_bytes_ >> 20), recorded, rec_ms,
               rollback_mode_ == MtpRollbackMode::kPingPongTape ? "replay (narrow steps: tape)"
                                                                : "replay",
               sampled_copy_block_enabled_ ? "on (position-keyed Philox)" : "off",
               qsa_compact_split_enabled_ ? "on" : "off");
}

Result<void> Qwen4MtpRunner::refresh_graphs_after_rebind(bool for_greedy) {
  // Ticket 32a + Ticket 42 + v1.8 T08b: on a 4-way per-slot_base cache miss (or after full
  // invalidation such as Turn-1 two-level LM head outlier calibration), arm `sg.radix_regime`
  // BEFORE recording and re-record both the eagerly needed commit/rollback/upkeep graphs AND the
  // reachable greedy wide verify graphs (for greedy requests with prompt lookup enabled), reusing
  // existing PreRecordedCmdList handles so steady-state decode (`steps >= 10`) never pays lazy
  // graph recording allocations.
  auto& sg = cur_slot_graphs();
  const bool mrope_active = (state_ != nullptr && state_->rope().active());
  arm_mrope_regime(mrope_active);
  if (!graphs_stale_ && !sg.eager_stale) return Result<void>::Ok();
  const auto t0 = std::chrono::steady_clock::now();
  if (mrope_active) {
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) return eb;
  }
  const uint32_t seq_len = (state_ != nullptr) ? state_->seq_len() : 0u;
  const MtpRebindGraphRefreshPlan plan = plan_mtp_rebind_graph_refresh(
      copy_block_active_, mutable_supported_, qsa_radix_topk_enabled_, seq_len, for_greedy,
      cfg_.prompt_lookup);
  if (plan.arm_radix_regime) {
    arm_radix_regime(plan.radix_active);
  }
  if (mutable_supported_) {
    auto r = ensure_mutable_cl(sg.full_accept_graph);
    if (!r.ok()) return r;
    r = record_full_accept_graph();
    if (!r.ok()) return r;
    sg.full_accept_graph.recorded = true;
    r = ensure_mutable_cl(sg.rollback_graph);
    if (!r.ok()) return r;
    if (sg.rollback_graph.cl.is_mutable()) {
      r = record_rollback_graph(sg.rollback_graph,
                                rollback_mode_ == MtpRollbackMode::kPingPongTape);
      if (!r.ok()) return r;
    }
  }
  if (plan.record_greedy_wide) {
    auto r = prerecord_greedy_wide_graphs(sg, seq_len);
    if (!r.ok()) return r;
  }
  if (copy_block_active_ ||
      (draft_provider_kind_ != DraftProviderKind::kMtp && wide_arena_ != nullptr)) {
    if (rollback_mode_ == MtpRollbackMode::kPingPongTape) {
      sg.wide_rollback_graph.recorded = false;
      auto r = ensure_mutable_cl(sg.wide_rollback_graph);
      if (!r.ok()) return r;
      r = record_rollback_graph(sg.wide_rollback_graph, /*tape=*/false);
      if (!r.ok()) return r;
    }
  }
  if (mutable_supported_ && prompt_kv_enabled_) {
    auto r = record_eager_upkeep_graphs();
    if (!r.ok()) return r;
  }
  if (mutable_supported_ && !dyn_vocab_update_graph_.recorded &&
      draft_vocab_tracker_.dynamic_capacity() > 0u && dyn_vocab_updates_dev_ != nullptr) {
    auto r = record_dyn_vocab_update_graph();
    if (!r.ok()) return r;
  }
  sg.eager_stale = false;
  graphs_stale_ = false;
  stats_.slot_rebind_record_ms +=
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return Result<void>::Ok();
}

Qwen4MtpRunner::CachedGraph* Qwen4MtpRunner::verify_graph_slot(
    uint32_t M,
    bool pruned,
    bool shared_verify,
    VerifyReadoutMode readout_mode) noexcept {
  auto& sg = cur_slot_graphs();
  const uint32_t p = pruned ? 1u : 0u;
  const uint32_t s = shared_verify ? 1u : 0u;
  const uint32_t mode_idx = static_cast<uint32_t>(readout_mode);
  // Wide ladder graphs cover M > kMaxVerifyM (rungs 5..32), plus rung 4 (M = 5), which shares the
  // narrow M = 5 row count and uses the pre-recorded wide slot when the wide path is active.
  if (M >= copy_rows_for_len(kCopyLadderLen[0]) && M <= verify_rows_cap_) {
    uint32_t wide_mode = 3u;
    if (readout_mode == VerifyReadoutMode::kGreedyArgmax) {
      wide_mode = 0u;
    } else if (readout_mode == VerifyReadoutMode::kPositionSampled) {
      wide_mode = 1u;
    } else if (readout_mode == VerifyReadoutMode::kPositionSampledWide) {
      wide_mode = 2u;
    }
    if (wide_mode < 3u && (M > kMaxVerifyM || copy_block_active_)) {
      for (uint32_t i = 0; i < kCopyLadderRungs; ++i) {
        if (M == copy_rows_for_len(kCopyLadderLen[i])) {
          return &sg.wide_verify_graphs[i][p][s][wide_mode];
        }
      }
    }
  }
  if (M >= 2u && M <= kMaxVerifyM && mode_idx < 5u) {
    return &sg.verify_graphs[M - 2u][p][s][mode_idx];
  }
  return nullptr;
}

Result<void> Qwen4MtpRunner::try_copy_block_step_greedy(uint32_t cur_token,
                                                        uint32_t pos0,
                                                        uint32_t max_rem,
                                                        TokenConstraint* constraint,
                                                        std::vector<uint32_t>& emitted_out,
                                                        bool* handled) {
  *handled = false;
  if (!copy_block_active_ || !cfg_.prompt_lookup) return Result<void>::Ok();
  // Ticket 53 (v1.4): Keep wide copy-block ENABLED when `constraint->active()`!
  // `run_copy_block` uses lazy 1-row constrained redraw (`download_verify_logits_row(j)` on first
  // refusal only, zero full-logit downloads when all verified tokens are allowed).
  if (copy_policy_.cooldown() > 0u) return Result<void>::Ok();
  max_rem = safe_speculative_verify_budget(state_->slot_base(), state_->max_seq_len(), pos0,
                                           state_->arena_rows(), max_rem);
  if (max_rem < copy_rows_for_len(kCopyLadderLen[0])) return Result<void>::Ok();

  const bool constraint_active = (constraint != nullptr && constraint->active());
  CopyPhase phase = infer_copy_phase(constraint_active, state_->token_history().data(),
                                     state_->token_history().size());
  if (phase == CopyPhase::kProse && copy_policy_.phase() == CopyPhase::kCodeOrTool) {
    phase = CopyPhase::kCodeOrTool;
  }
  copy_policy_.set_phase(phase);
  const uint32_t phase_cap = copy_policy_.phase_draft_cap(phase);

  const auto t_start = std::chrono::steady_clock::now();
  const uint32_t V = weights_->config().vocab_size;
  const uint32_t cap =
      std::min({copy_policy_.config().max_len, phase_cap, kCopyMaxLen, max_rem - 1u});
  if (cap < kCopyLadderLen[0]) return Result<void>::Ok();
  uint32_t drafts[kCopyMaxLen] = {};
  uint32_t extension = 0u;
  uint32_t matched_n = 0u;
  lookup_proposer_.sync_to_history(state_->token_history().data(), state_->token_history().size());
  uint32_t avail = lookup_proposer_.propose_long(cur_token, cap, drafts, &extension, &matched_n);
  if (constraint_active && avail > 0u) {
    avail = constraint->allowed_prefix(drafts, avail);
  }
  if (avail < kCopyLadderLen[0]) return Result<void>::Ok();
  for (uint32_t j = 0u; j < avail; ++j) {
    if (drafts[j] >= V) return Result<void>::Ok();
  }
  const CopyBlockPolicy::Decision dec = copy_policy_.decide(extension, avail);
  if (dec.len == 0u) return Result<void>::Ok();

  return run_copy_block(cur_token, pos0, drafts, dec.len, matched_n, constraint, emitted_out,
                        t_start, handled);
}

Result<void> Qwen4MtpRunner::run_copy_block(uint32_t cur_token,
                                            uint32_t pos0,
                                            const uint32_t* drafts,
                                            uint32_t len,
                                            uint32_t matched_n,
                                            TokenConstraint* constraint,
                                            std::vector<uint32_t>& emitted_out,
                                            std::chrono::steady_clock::time_point t_start,
                                            bool* handled) {
  const uint32_t M = copy_rows_for_len(len);
  uint32_t batch_tokens[kCopyMaxRows] = {};
  batch_tokens[0] = cur_token;
  for (uint32_t j = 0u; j < len; ++j) batch_tokens[1u + j] = drafts[j];
  uint32_t target_argmax[kCopyMaxRows] = {};

  const double record_ms_before = stats_.verify_record_ms;
  auto r = run_verify_batch(batch_tokens, M, VerifyReadoutMode::kGreedyArgmax, target_argmax);
  if (!r.ok()) return r;
  const auto t_v1 = std::chrono::steady_clock::now();

  uint32_t emitted_buf[kCopyMaxRows] = {};
  uint32_t emitted_n = 0u;
  uint32_t accepted = 0u;
  if (constraint != nullptr && constraint->active()) {
    const uint32_t V = weights_->config().vocab_size;
    const RowLogitsFn fetch_row = [this](uint32_t row) { return download_verify_logits_row(row); };
    accepted = verify_sequence_lazy_constrained_greedy(drafts, len, target_argmax, V, *constraint,
                                                       fetch_row, emitted_out,
                                                       &stats_.grammar_redraws);
    emitted_n = static_cast<uint32_t>(emitted_out.size());
  } else {
    accepted =
        verify_copy_block_greedy(drafts, len, target_argmax, emitted_buf, &emitted_n, constraint);
    emitted_out.assign(emitted_buf, emitted_buf + emitted_n);
  }
  r = commit_and_rollback(pos0, M, accepted, /*skipped_mtp_draft=*/true);
  if (!r.ok()) return r;
  const auto t_r1 = std::chrono::steady_clock::now();
  if (M <= kDflash2MaxVerifyTapRows && dflash2_attached_ && dflash2_provider_ != nullptr) {
    auto dt = dflash2_append_committed_taps(pos0, accepted + 1u);
    if (!dt.ok()) return dt;
  }

  // Ticket 40 + Ticket 42 (*Ouroboros*): sync committed history first so `origin_len == total_len_`,
  // then cache any target-verified post-rejection phrase (`[target_argmax[accepted], ...]`).
  if (cfg_.prompt_lookup && accepted < len && !(constraint != nullptr && constraint->active())) {
    lookup_proposer_.sync_to_history(state_->token_history().data(),
                                     state_->token_history().size());
    uint32_t tail_buf[PromptLookupProposer::kVerifiedTailCapacity] = {};
    const uint32_t tail_n =
        extract_verified_tail(drafts, len, target_argmax, accepted, tail_buf,
                              PromptLookupProposer::kVerifiedTailCapacity);
    if (tail_n >= 2u) {
      lookup_proposer_.record_verified_tail(tail_buf, tail_n);
    }
  }

  const double verify_ms = std::chrono::duration<double, std::milli>(t_v1 - t_start).count();
  const double rollback_ms = std::chrono::duration<double, std::milli>(t_r1 - t_v1).count();
  stats_.total_steps++;
  stats_.total_drafted += len;
  stats_.total_accepted += accepted;
  stats_.total_emitted += emitted_n;
  stats_.verify_ms += verify_ms;
  stats_.rollback_ms += rollback_ms;
  stats_.wide_steps++;
  stats_.wide_drafted += len;
  stats_.wide_accepted += accepted;
  stats_.wide_emitted += emitted_n;
  if (accepted + 1u < M) stats_.wide_rollbacks++;
  const uint32_t rung = copy_ladder_index(len);
  if (rung < kCopyLadderRungs) stats_.wide_rung_steps[rung]++;
  stats_.wide_verify_ms += verify_ms;
  stats_.wide_rollback_ms += rollback_ms;
  record_draft_source_stats(/*used_lookup=*/true, /*forced=*/false, matched_n, len, accepted);

  // One-time graph recording (first use of a rung / pruned variant, if not pre-recorded) is not
  // the steady-state cost of a wide block: keep it out of the cost gate's measurement.
  const double record_ms = stats_.verify_record_ms - record_ms_before;
  copy_policy_.observe_wide(len, accepted, emitted_n,
                            std::max(0.0, verify_ms + rollback_ms - record_ms));
  if (handled) *handled = true;
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::try_copy_block_step_sample(uint32_t cur_token,
                                                        uint32_t pos0,
                                                        uint32_t max_rem,
                                                        const GenerationRequest& req,
                                                        uint64_t seed64,
                                                        std::vector<uint32_t>& emitted_out,
                                                        bool* handled) {
  *handled = false;
  if (!copy_block_active_ || !sampled_copy_block_enabled_ || !cfg_.prompt_lookup) {
    return Result<void>::Ok();
  }
  if (copy_policy_.cooldown() > 0u) return Result<void>::Ok();
  max_rem = safe_speculative_verify_budget(state_->slot_base(), state_->max_seq_len(), pos0,
                                           state_->arena_rows(), max_rem);
  if (max_rem < copy_rows_for_len(kCopyLadderLen[0])) return Result<void>::Ok();

  const bool constraint_active = (req.constraint != nullptr && req.constraint->active());
  CopyPhase phase = infer_copy_phase(constraint_active, state_->token_history().data(),
                                     state_->token_history().size());
  if (phase == CopyPhase::kProse && copy_policy_.phase() == CopyPhase::kCodeOrTool) {
    phase = CopyPhase::kCodeOrTool;
  }
  copy_policy_.set_phase(phase);
  const uint32_t phase_cap = copy_policy_.phase_draft_cap(phase);

  const auto t_start = std::chrono::steady_clock::now();
  const uint32_t V = weights_->config().vocab_size;
  const uint32_t cap =
      std::min({copy_policy_.config().max_len, phase_cap, kCopyMaxLen, max_rem - 1u});
  if (cap < kCopyLadderLen[0]) return Result<void>::Ok();
  uint32_t drafts[kCopyMaxLen] = {};
  uint32_t extension = 0u;
  uint32_t matched_n = 0u;
  lookup_proposer_.sync_to_history(state_->token_history().data(), state_->token_history().size());
  uint32_t avail = lookup_proposer_.propose_long(cur_token, cap, drafts, &extension, &matched_n);
  if (constraint_active && avail > 0u) {
    avail = req.constraint->allowed_prefix(drafts, avail);
  }
  if (avail < kCopyLadderLen[0]) return Result<void>::Ok();
  for (uint32_t j = 0u; j < avail; ++j) {
    if (drafts[j] >= V) return Result<void>::Ok();
  }
  const CopyBlockPolicy::Decision dec = copy_policy_.decide(extension, avail);
  if (dec.len == 0u) return Result<void>::Ok();

  return run_copy_block_sample(cur_token, pos0, drafts, dec.len, matched_n, req, seed64,
                               emitted_out, t_start, handled);
}

Result<void> Qwen4MtpRunner::run_copy_block_sample(
    uint32_t cur_token,
    uint32_t pos0,
    const uint32_t* drafts,
    uint32_t len,
    uint32_t matched_n,
    const GenerationRequest& req,
    uint64_t seed64,
    std::vector<uint32_t>& emitted_out,
    std::chrono::steady_clock::time_point t_start,
    bool* handled) {
  const uint32_t M = copy_rows_for_len(len);
  uint32_t batch_tokens[kCopyMaxRows] = {};
  batch_tokens[0] = cur_token;
  for (uint32_t j = 0u; j < len; ++j) batch_tokens[1u + j] = drafts[j];
  uint32_t target_sampled[kCopyMaxRows] = {};

  const VerifyReadoutMode mode =
      (req.top_k > 0u && req.top_k <= xe::gemv::kTokenSelectMaxTopK)
          ? VerifyReadoutMode::kPositionSampled
          : VerifyReadoutMode::kPositionSampledWide;

  const double record_ms_before = stats_.verify_record_ms;
  auto r = run_verify_batch(batch_tokens, M, mode, target_sampled, req.temperature, req.top_k,
                            req.top_p, seed64, req.min_p);
  if (!r.ok()) return r;
  const auto t_v1 = std::chrono::steady_clock::now();

  uint32_t emitted_buf[kCopyMaxRows] = {};
  uint32_t emitted_n = 0u;
  uint32_t accepted = 0u;
  if (req.constraint != nullptr && req.constraint->active()) {
    const uint32_t V = weights_->config().vocab_size;
    const RowLogitsFn fetch_row = [this](uint32_t row) { return download_verify_logits_row(row); };
    accepted = verify_sequence_lazy_constrained_sampled(
        drafts, len, target_sampled, V, req.temperature, req.top_p, req.top_k, req.min_p, seed64,
        pos0, *req.constraint, fetch_row, emitted_out, &stats_.grammar_redraws);
    emitted_n = static_cast<uint32_t>(emitted_out.size());
  } else {
    accepted = verify_copy_block_sampled(drafts, len, target_sampled, emitted_buf, &emitted_n,
                                         req.constraint);
    emitted_out.assign(emitted_buf, emitted_buf + emitted_n);
  }
  r = commit_and_rollback(pos0, M, accepted, /*skipped_mtp_draft=*/true);
  if (!r.ok()) return r;
  const auto t_r1 = std::chrono::steady_clock::now();
  if (M <= kDflash2MaxVerifyTapRows && dflash2_attached_ && dflash2_provider_ != nullptr) {
    auto dt = dflash2_append_committed_taps(pos0, accepted + 1u);
    if (!dt.ok()) return dt;
  }

  if (cfg_.prompt_lookup) {
    // Ticket 42: at `temp > 0`, feed `lookup_proposer_` strictly from committed tokens
    // (`state_->token_history()`). Never record rejected `target_sampled[accepted + 1..]` into
    // Ouroboros, because conditioning future deterministic proposals on unconsumed
    // `Philox(seed64, pos0 + accepted + 1, subseq = 0)` would break analytical `TV == 0.0`.
    lookup_proposer_.sync_to_history(state_->token_history().data(),
                                     state_->token_history().size());
  }

  const double verify_ms = std::chrono::duration<double, std::milli>(t_v1 - t_start).count();
  const double rollback_ms = std::chrono::duration<double, std::milli>(t_r1 - t_v1).count();
  stats_.total_steps++;
  stats_.total_drafted += len;
  stats_.total_accepted += accepted;
  stats_.total_emitted += emitted_n;
  stats_.verify_ms += verify_ms;
  stats_.rollback_ms += rollback_ms;
  stats_.wide_steps++;
  stats_.wide_drafted += len;
  stats_.wide_accepted += accepted;
  stats_.wide_emitted += emitted_n;
  if (accepted + 1u < M) stats_.wide_rollbacks++;
  const uint32_t rung = copy_ladder_index(len);
  if (rung < kCopyLadderRungs) stats_.wide_rung_steps[rung]++;
  stats_.wide_verify_ms += verify_ms;
  stats_.wide_rollback_ms += rollback_ms;
  record_draft_source_stats(/*used_lookup=*/true, /*forced=*/false, matched_n, len, accepted);

  const double record_ms = stats_.verify_record_ms - record_ms_before;
  copy_policy_.observe_wide(len, accepted, emitted_n,
                            std::max(0.0, verify_ms + rollback_ms - record_ms));
  if (handled) *handled = true;
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::verify_forced_copy_block_greedy_debug(
    uint32_t cur_token,
    const std::vector<uint32_t>& forced_draft,
    std::vector<uint32_t>& emitted_out,
    uint32_t* accepted_out) {
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4MtpRunner not initialized");
  }
  if (graphs_stale_) {
    auto rr = refresh_graphs_after_rebind();
    if (!rr.ok()) return rr;
  }
  if (!copy_block_active_) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "wide copy-block path is not active (ARCJET_COPY_BLOCK=0, or it was declined at load)");
  }
  const uint32_t pos0 = state_->seq_len();
  const uint32_t K = static_cast<uint32_t>(forced_draft.size());
  if (copy_ladder_index(K) >= kCopyLadderRungs) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "forced_draft size must be a ladder length (4, 5, 6, 7, 8, 12, 16, 24 or 32)");
  }

  bool handled = false;
  auto r = run_copy_block(cur_token, pos0, forced_draft.data(), K, /*matched_n=*/4u,
                          /*constraint=*/nullptr, emitted_out, std::chrono::steady_clock::now(),
                          &handled);
  if (!r.ok()) return r;
  if (accepted_out) {
    // accepted = emitted - 1 (the last emitted token is the bonus / correction)
    *accepted_out = static_cast<uint32_t>(emitted_out.size()) - 1u;
  }
  return Result<void>::Ok();
}

}  // namespace arcjet::models::qwen4
