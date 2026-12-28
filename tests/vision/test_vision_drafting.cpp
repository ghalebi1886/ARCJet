// v2.0 vision drafting tests: host verification of every non-GPU policy and data-layout seam
// enabling full-speed speculative decoding, pre-recorded decode graphs, MTP prompt-KV, and
// mixed text+picture batching for picture conversations while keeping text-only paths untouched.

#include "test_harness.h"

#include "mtp_runner.h"
#include "prompt_lookup.h"
#include "runner.h"
#include "v19_batch_policy.h"
#include "vision_positions.h"
#include "vision_rows.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

using namespace arcjet::vision;
namespace q4 = arcjet::models::qwen4;

namespace {

constexpr uint32_t kKpool = 4u;
constexpr uint32_t kTextTok = 123u;

VisionSpan make_span(uint32_t tok_begin, uint32_t grid_h, uint32_t grid_w) {
  VisionSpan s{};
  s.tok_begin = tok_begin;
  s.grid_t = 1u;
  s.grid_h = grid_h;
  s.grid_w = grid_w;
  s.tok_len = placeholder_count(1u, grid_h, grid_w);
  return s;
}

VisionInput make_vision_input_tagged(const std::vector<VisionSpan>& spans) {
  VisionInput in;
  in.spans = spans;
  auto rows = std::make_shared<std::vector<float>>();
  for (size_t s = 0u; s < spans.size(); ++s) {
    for (uint32_t r = 0u; r < spans[s].tok_len; ++r) {
      rows->resize(rows->size() + kHiddenSize, 0.0f);
      (*rows)[rows->size() - kHiddenSize + 0u] = 1000.0f * static_cast<float>(s + 1u);
      (*rows)[rows->size() - kHiddenSize + 1u] = static_cast<float>(r);
    }
  }
  in.rows = std::move(rows);
  return in;
}

std::vector<uint32_t> build_prompt(const std::vector<VisionSpan>& spans, uint32_t len) {
  std::vector<uint32_t> toks(len, kTextTok);
  for (const auto& s : spans) {
    for (uint32_t i = 0u; i < s.tok_len; ++i) toks[s.tok_begin + i] = kImageTokenId;
  }
  return toks;
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. MTP prompt-KV vision pairing & chunk-split invariance
// ---------------------------------------------------------------------------

ARCJET_TEST(mtp_prompt_kv_vision_pairing_is_batch_size_invariant) {
  // Two images inside a 40-token prompt:
  //   span 0: tokens [4..10) (2x3 = 6 tokens)
  //   span 1: tokens [18..30) (3x4 = 12 tokens)
  // MTP slot s pairs hidden[s] with token[s + 1] and rotates at pos3_at(spans, s).
  const std::vector<VisionSpan> spans = {make_span(4u, 4u, 6u), make_span(18u, 6u, 8u)};
  const VisionInput vin = make_vision_input_tagged(spans);
  ASSERT_TRUE(vin.validate().ok());
  const std::vector<uint32_t> tokens = build_prompt(spans, 40u);
  const uint32_t prompt_len = static_cast<uint32_t>(tokens.size());
  const uint32_t total_slots = prompt_len - 1u;  // slots [0..38] pair with next token [1..39]

  auto ref_plan = plan_positions(tokens, spans, 0u, prompt_len);
  ASSERT_TRUE(ref_plan.ok());
  RopeState rope;
  rope.set(spans);
  ASSERT_TRUE(rope.active());

  // Reference single-pass embedding table for next-token positions [1..39] and pos3 for [0..38].
  std::vector<float> ref_next_emb(static_cast<size_t>(total_slots) * kHiddenSize, 0.0f);
  for (uint32_t s = 0u; s < total_slots; ++s) {
    ref_next_emb[static_cast<size_t>(s) * kHiddenSize] = static_cast<float>(tokens[s + 1u]);
  }
  std::vector<RowCopy> ref_copies;
  plan_row_copies(spans, 1u, total_slots, &ref_copies);
  ASSERT_EQ(ref_copies.size(), 2u);
  for (const RowCopy& c : ref_copies) {
    const float* src = copy_source(vin, c);
    ASSERT_TRUE(src != nullptr);
    std::memcpy(ref_next_emb.data() + static_cast<size_t>(c.dst_row) * kHiddenSize, src,
                static_cast<size_t>(c.rows) * kHiddenSize * sizeof(float));
  }
  // Slot 3 pairs with token 4 (span 0 row 0); slot 9 pairs with token 10 (text after span 0).
  ASSERT_TRUE(ref_next_emb[3u * kHiddenSize] == 1000.0f);
  ASSERT_TRUE(ref_next_emb[3u * kHiddenSize + 1u] == 0.0f);
  ASSERT_TRUE(ref_next_emb[8u * kHiddenSize] == 1000.0f);
  ASSERT_TRUE(ref_next_emb[8u * kHiddenSize + 1u] == 5.0f);
  ASSERT_TRUE(ref_next_emb[9u * kHiddenSize] == static_cast<float>(kTextTok));

  // Verify every sub-batch size (cutting before, inside, and across both spans) reproduces the
  // exact same next-token embeddings, per-slot pos3, and per-pool pool_pos3!
  const uint32_t batch_sizes[] = {1u, 3u, 5u, 7u, 11u, 16u, 39u};
  for (uint32_t bs : batch_sizes) {
    std::vector<float> emb(static_cast<size_t>(total_slots) * kHiddenSize, 0.0f);
    std::vector<uint32_t> pos3(static_cast<size_t>(total_slots) * 3u, 0u);
    std::vector<uint32_t> pool_pos3(static_cast<size_t>(total_slots / kKpool + 2u) * 3u, 0u);
    for (uint32_t slot = 0u; slot < total_slots; slot += bs) {
      const uint32_t n = std::min(bs, total_slots - slot);
      for (uint32_t i = 0u; i < n; ++i) {
        emb[static_cast<size_t>(slot + i) * kHiddenSize] =
            static_cast<float>(tokens[slot + 1u + i]);
      }
      std::vector<RowCopy> copies;
      plan_row_copies(spans, slot + 1u, n, &copies);
      for (const RowCopy& c : copies) {
        const float* src = copy_source(vin, c);
        ASSERT_TRUE(src != nullptr);
        std::memcpy(emb.data() + static_cast<size_t>(slot + c.dst_row) * kHiddenSize, src,
                    static_cast<size_t>(c.rows) * kHiddenSize * sizeof(float));
      }
      fill_rope_pos3(rope, slot, n, pos3.data() + static_cast<size_t>(slot) * 3u);
      write_pool_pos3(rope, slot / kKpool, (slot + n) / kKpool, kKpool, pool_pos3.data());
    }
    ASSERT_TRUE(emb == ref_next_emb);
    for (uint32_t s = 0u; s < total_slots; ++s) {
      ASSERT_EQ(pos3[3u * s + 0u], static_cast<uint32_t>(ref_plan.value().pos3[s].t));
      ASSERT_EQ(pos3[3u * s + 1u], static_cast<uint32_t>(ref_plan.value().pos3[s].h));
      ASSERT_EQ(pos3[3u * s + 2u], static_cast<uint32_t>(ref_plan.value().pos3[s].w));
    }
    for (uint32_t b = 0u; b < total_slots / kKpool; ++b) {
      const Pos3 exp = ref_plan.value().pos3[b * kKpool];
      ASSERT_EQ(pool_pos3[3u * b + 0u], static_cast<uint32_t>(exp.t));
      ASSERT_EQ(pool_pos3[3u * b + 1u], static_cast<uint32_t>(exp.h));
      ASSERT_EQ(pool_pos3[3u * b + 2u], static_cast<uint32_t>(exp.w));
    }
  }
}

ARCJET_TEST(fill_rope_pos3_handles_decode_draft_verify_upkeep_and_rollback) {
  // Single image [3..15) (3x4 = 12 tokens, delta = 4 - 12 = -8) ending at token 14 inside a
  // 15-token prompt so MTP slot `pos0 - 1 = 14` is STILL an image token while decode row `15`
  // is the first post-image text row!
  const std::vector<VisionSpan> spans = {make_span(3u, 6u, 8u)};
  RopeState rope;
  rope.set(spans);
  ASSERT_EQ(rope.delta, -8);

  // MTP upkeep covering [14..18) straddles the image end (row 14 = image (3,5,6), row 15 = text 7).
  uint32_t upkeep_pos3[4u * 3u] = {};
  fill_rope_pos3(rope, 14u, 4u, upkeep_pos3);
  const Pos3 p14 = pos3_at(spans, 14u);
  ASSERT_EQ(upkeep_pos3[0], static_cast<uint32_t>(p14.t));
  ASSERT_EQ(upkeep_pos3[1], static_cast<uint32_t>(p14.h));
  ASSERT_EQ(upkeep_pos3[2], static_cast<uint32_t>(p14.w));
  ASSERT_TRUE(p14.t != p14.h || p14.h != p14.w);  // genuinely 3-axis at the image boundary!
  for (uint32_t i = 1u; i < 4u; ++i) {
    const uint32_t expect = static_cast<uint32_t>(static_cast<int32_t>(14u + i) + rope.delta);
    ASSERT_EQ(upkeep_pos3[3u * i + 0u], expect);
    ASSERT_EQ(upkeep_pos3[3u * i + 1u], expect);
    ASSERT_EQ(upkeep_pos3[3u * i + 2u], expect);
  }

  // Verify M=5 at pos0=15 then rollback to pos0=17: re-filling from pos0=17 matches row 2 of M=5.
  uint32_t ver5[5u * 3u] = {};
  fill_rope_pos3(rope, 15u, 5u, ver5);
  uint32_t after_rb[2u * 3u] = {};
  fill_rope_pos3(rope, 17u, 2u, after_rb);
  for (uint32_t a = 0u; a < 3u; ++a) {
    ASSERT_EQ(after_rb[a], ver5[3u * 2u + a]);
    ASSERT_EQ(after_rb[3u + a], ver5[3u * 3u + a]);
  }
}

// ---------------------------------------------------------------------------
// 2. Batched vision pool-buffer budget & grouping policy
// ---------------------------------------------------------------------------

ARCJET_TEST(batched_vision_pool_cap_scales_within_usm_host_budget) {
  // 32K ctx: 96 KiB/row -> all 12 rows fit easily inside 4 MiB soft budget.
  ASSERT_EQ(compute_batched_vision_pool_cap(32768u, 4u, 12u), 12u);
  // 64K ctx: 192 KiB/row -> all 12 rows fit inside 4 MiB.
  ASSERT_EQ(compute_batched_vision_pool_cap(65536u, 4u, 12u), 12u);
  // 200K ctx: ~586 KiB/row -> slot 0 (free) + 6 extra = 7 simultaneous picture chats!
  const uint32_t cap200k = compute_batched_vision_pool_cap(200000u, 4u, 12u);
  ASSERT_TRUE(cap200k >= 6u && cap200k <= 8u);
  // 512K ctx: ~1.5 MiB/row -> slot 0 (free) + 2 extra = 3 simultaneous picture chats!
  const uint32_t cap512k = compute_batched_vision_pool_cap(524288u, 4u, 12u);
  ASSERT_TRUE(cap512k >= 2u && cap512k <= 4u);
  // Degenerate zero budget still admits slot 0 (reuses solo vision_pool_pos3_ at 0 extra bytes).
  ASSERT_EQ(compute_batched_vision_pool_cap(200000u, 4u, 12u, /*soft_budget_bytes=*/0ULL), 1u);
  ASSERT_EQ(compute_batched_vision_pool_cap(200000u, 4u, 0u), 0u);
}

ARCJET_TEST(plan_batch_vision_with_cap_batches_mixed_and_spills_overflow) {
  // 1 picture + 3 text with cap >= 1 -> ALL 4 batched!
  {
    const bool pic[4] = {false, true, false, false};
    const BatchVisionPlan p = plan_batch_vision_with_cap(pic, 6u);
    ASSERT_EQ(p.batched.size(), 4u);
    ASSERT_TRUE(p.single.empty());
    for (uint32_t i = 0u; i < 4u; ++i) ASSERT_EQ(p.batched[i], i);
  }
  // 4 pictures + 2 text with cap = 2 -> first 2 pictures + both texts batched, last 2 pics single.
  {
    const bool pic[6] = {true, false, true, true, false, true};
    const BatchVisionPlan p = plan_batch_vision_with_cap(pic, 2u);
    ASSERT_EQ(p.batched.size(), 4u);
    ASSERT_EQ(p.batched[0], 0u);
    ASSERT_EQ(p.batched[1], 1u);
    ASSERT_EQ(p.batched[2], 2u);
    ASSERT_EQ(p.batched[3], 4u);
    ASSERT_EQ(p.single.size(), 2u);
    ASSERT_EQ(p.single[0], 3u);
    ASSERT_EQ(p.single[1], 5u);
  }
  // cap = 0 reproduces legacy plan_batch_vision identically.
  {
    const bool pic[4] = {true, false, true, false};
    const BatchVisionPlan a = plan_batch_vision_with_cap(pic, 0u);
    const BatchVisionPlan b = plan_batch_vision(pic);
    ASSERT_TRUE(a.batched == b.batched);
    ASSERT_TRUE(a.single == b.single);
  }
}

// ---------------------------------------------------------------------------
// 3. Graph cache key isolation (text-only vs M-RoPE never alias)
// ---------------------------------------------------------------------------

ARCJET_TEST(graph_cache_keys_isolate_text_from_mrope_and_canonicalize_permutations) {
  // (a) TreeVerifyGraphKey
  q4::TreeVerifyGraphKey tk_text{};
  tk_text.valid = true;
  tk_text.B = 5u;
  tk_text.slot_base = 0u;
  tk_text.linear_chain = true;
  tk_text.mrope_active = false;
  q4::TreeVerifyGraphKey tk_pic = tk_text;
  tk_pic.mrope_active = true;
  ASSERT_TRUE(!(tk_text == tk_pic));
  ASSERT_TRUE(tk_pic == tk_pic);

  // (b) HeteroLegacyGraphKey
  q4::HeteroLegacyGraphKey hk_text{};
  hk_text.valid = true;
  hk_text.M = 4u;
  hk_text.mrope_active = false;
  q4::HeteroLegacyGraphKey hk_pic = hk_text;
  hk_pic.mrope_active = true;
  ASSERT_TRUE(!(hk_text == hk_pic));

  // (c) v19::CanonicalBatchedKey: mrope=0 vs mrope=1 at identical slot_base/rec/rec_gen never
  //     collide; permutations of a mixed (1 pic + 2 text) batch map to the EXACT SAME key!
  const int dummy_a = 1, dummy_b = 2, dummy_c = 3;
  q4::v19::BatchedRowKeyInput text_only[3] = {
      {0u, &dummy_a, 10ULL, &dummy_a, 0u, 1u, 0u},
      {1024u, &dummy_b, 11ULL, &dummy_b, 0u, 1u, 0u},
      {2048u, &dummy_c, 12ULL, &dummy_c, 0u, 1u, 0u},
  };
  q4::v19::BatchedRowKeyInput mixed_abc[3] = {
      {0u, &dummy_a, 10ULL, &dummy_a, 0u, 1u, 1u},
      {1024u, &dummy_b, 11ULL, &dummy_b, 0u, 1u, 0u},
      {2048u, &dummy_c, 12ULL, &dummy_c, 0u, 1u, 0u},
  };
  q4::v19::BatchedRowKeyInput mixed_cba[3] = {mixed_abc[2], mixed_abc[0], mixed_abc[1]};

  const auto c_text = q4::v19::canonicalize_batch_rows(text_only, 3u, 0u, 0u);
  const auto c_mix1 = q4::v19::canonicalize_batch_rows(mixed_abc, 3u, 0u, 0u);
  const auto c_mix2 = q4::v19::canonicalize_batch_rows(mixed_cba, 3u, 0u, 0u);
  ASSERT_TRUE(c_text.valid && c_mix1.valid && c_mix2.valid);
  ASSERT_TRUE(c_text.key != c_mix1.key);
  ASSERT_TRUE(c_mix1.key == c_mix2.key);
  ASSERT_EQ(c_mix1.key.mrope[0], 1u);
  ASSERT_EQ(c_mix1.key.mrope[1], 0u);
  ASSERT_EQ(c_mix1.key.mrope[2], 0u);

  // (d) Qwen4MtpRunner::prepare_batched_graph_slot uses BatchedRow::rope to isolate LRU entries.
  q4::Qwen4MtpRunner mtp;
  RopeState pic_rope;
  pic_rope.set({make_span(4u, 4u, 6u)});
  uint8_t rec_a = 0u, rec_b = 0u;
  float hb_a = 0.0f, hb_b = 0.0f;
  q4::Qwen4MtpRunner::BatchedRow rows_text[2]{};
  rows_text[0].slot_base = 0u;
  rows_text[0].recurrent = &rec_a;
  rows_text[0].rec_gen = 1ULL;
  rows_text[0].h_backbone = &hb_a;
  rows_text[0].update_mtp_kv = true;
  rows_text[1].slot_base = 512u;
  rows_text[1].recurrent = &rec_b;
  rows_text[1].rec_gen = 2ULL;
  rows_text[1].h_backbone = &hb_b;
  rows_text[1].update_mtp_kv = true;

  q4::Qwen4MtpRunner::BatchedRow rows_mix[2] = {rows_text[0], rows_text[1]};
  rows_mix[0].rope = &pic_rope;
  q4::Qwen4MtpRunner::BatchedRow rows_mix_swapped[2] = {rows_mix[1], rows_mix[0]};

  const uint8_t masks[2] = {0u, 0u};
  const q4::Qwen4MtpRunner::BatchedDispatchPlan plan{};
  const auto l_text = mtp.prepare_batched_graph_slot(rows_text, 2u, masks, plan);
  ASSERT_TRUE(l_text.valid && !l_text.hit);
  mtp.mark_batched_graph_slot_recorded_for_test(l_text.entry_idx);

  const auto l_mix = mtp.prepare_batched_graph_slot(rows_mix, 2u, masks, plan);
  ASSERT_TRUE(l_mix.valid && !l_mix.hit);
  ASSERT_TRUE(l_mix.entry_idx != l_text.entry_idx);
  mtp.mark_batched_graph_slot_recorded_for_test(l_mix.entry_idx);

  const auto l_mix_perm = mtp.prepare_batched_graph_slot(rows_mix_swapped, 2u, masks, plan);
  ASSERT_TRUE(l_mix_perm.valid && l_mix_perm.hit);
  ASSERT_EQ(l_mix_perm.entry_idx, l_mix.entry_idx);
}

// ---------------------------------------------------------------------------
// 4. v1.8 cascade linear-only guard for picture requests & GlobalSuffixCorpus direct fence
// ---------------------------------------------------------------------------

ARCJET_TEST(v18_cascade_vision_guard_forbids_non_linear_tree_verify) {
  ASSERT_TRUE(q4::Qwen4MtpRunner::v18_cascade_vision_allows_step(/*mrope_active=*/false, false));
  ASSERT_TRUE(q4::Qwen4MtpRunner::v18_cascade_vision_allows_step(/*mrope_active=*/false, true));
  ASSERT_TRUE(q4::Qwen4MtpRunner::v18_cascade_vision_allows_step(/*mrope_active=*/true, true));
  ASSERT_TRUE(!q4::Qwen4MtpRunner::v18_cascade_vision_allows_step(/*mrope_active=*/true, false));
}

ARCJET_TEST(global_suffix_corpus_direct_query_never_returns_placeholders) {
  q4::GlobalSuffixCorpus::instance().clear();
  std::vector<uint32_t> pic_prompt;
  for (uint32_t t = 901u; t <= 908u; ++t) pic_prompt.push_back(t);
  for (uint32_t i = 0u; i < 2040u; ++i) pic_prompt.push_back(kImageTokenId);
  for (uint32_t t = 951u; t <= 966u; ++t) pic_prompt.push_back(t);
  q4::GlobalSuffixCorpus::instance().publish(pic_prompt.data(), pic_prompt.size());

  q4::GlobalSuffixCorpus::MatchCandidate cands[q4::GlobalSuffixCorpus::kWays];
  // Direct query of [905..908] (immediately before image): 0 internal candidates returned!
  const uint32_t q_pre[4] = {905u, 906u, 907u, 908u};
  const uint32_t tail_pre[7] = {901u, 902u, 903u, 904u, 905u, 906u, 907u};
  ASSERT_EQ(q4::GlobalSuffixCorpus::instance().query(q_pre, tail_pre, 7u, 16u, 4u, 8u, cands), 0u);

  // Direct query of [kImageTokenId x 4]: 0 internal candidates returned (never indexed)!
  const uint32_t q_ph[4] = {kImageTokenId, kImageTokenId, kImageTokenId, kImageTokenId};
  const uint32_t tail_ph[4] = {kImageTokenId, kImageTokenId, kImageTokenId, kImageTokenId};
  ASSERT_EQ(q4::GlobalSuffixCorpus::instance().query(q_ph, tail_ph, 4u, 16u, 4u, 8u, cands), 0u);

  // Direct query of post-image text [955..958]: valid continuation [959..966] returned cleanly!
  const uint32_t q_txt[4] = {955u, 956u, 957u, 958u};
  const uint32_t tail_txt[7] = {951u, 952u, 953u, 954u, 955u, 956u, 957u};
  const uint32_t found =
      q4::GlobalSuffixCorpus::instance().query(q_txt, tail_txt, 7u, 16u, 4u, 8u, cands);
  ASSERT_TRUE(found >= 1u);
  ASSERT_EQ(cands[0].first_tok, 959u);
  q4::GlobalSuffixCorpus::instance().clear();
}

ARCJET_TEST(s4_fast_batch_spec_preserves_mrope_isolation_and_shadow_fencing) {
  // 1. Verify FastBatchSpecPlan enables 2LVL=gpu + dispatch_verify_linear + fused HC without
  //    restricting 3-axis M-RoPE rows (which live strictly inside run_qsa_slice).
  const auto fast_plan = q4::plan_fast_batch_spec(
      /*fast_enabled=*/true, /*N_tot=*/12u, /*hidden_size=*/2048u, /*all_greedy=*/true,
      /*all_screened_sampled_ok=*/true, /*use_stochastic_draft=*/false,
      arcjet::xe::gemv::TwoLevelHeadBackend::GpuXe);
  ASSERT_TRUE(fast_plan.use_fast_linear);
  ASSERT_TRUE(fast_plan.use_fused_hc_norm);
  ASSERT_EQ(fast_plan.head_mode, q4::Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelGreedy);

  // 2. Verify MtpParkedState / RopeState + PromptLookupProposer O(1) swap preserves picture
  //    classification and placeholder fencing across park/unpark cycles.
  q4::Qwen4MtpRunner mtp;
  q4::MtpConfig mcfg{};
  mcfg.prompt_lookup = true;
  mtp.set_config(mcfg);
  std::vector<uint32_t> pic_prompt = {10u, 11u, 12u, kImageTokenId, kImageTokenId, 13u, 14u};
  ASSERT_TRUE(!q4::classify_prompt_is_code_or_tool(pic_prompt.data(), pic_prompt.size(), nullptr));
  (void)mtp.ingest_prompt(pic_prompt.data(), pic_prompt.size(), false);
  const uint32_t* orig_ring = mtp.lookup_proposer().ring_data();
  q4::MtpParkedState parked{};
  mtp.park_host_state(&parked);
  ASSERT_EQ(parked.lookup.ring_data(), orig_ring);
  ASSERT_TRUE(!parked.last_prompt_is_code_or_tool);
  mtp.unpark_host_state(parked);
  ASSERT_EQ(mtp.lookup_proposer().ring_data(), orig_ring);
  ASSERT_TRUE(!mtp.last_prompt_is_code_or_tool());
}

int main(int argc, char** argv) { return ::arcjet_test::run_all(argc, argv); }
