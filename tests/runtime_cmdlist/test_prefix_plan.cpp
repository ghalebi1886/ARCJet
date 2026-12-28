#include "test_harness.h"

#include <cstdint>
#include <string>
#include <vector>

#include "prefix_plan.h"

using arcjet::models::qwen4::default_ssd_gen2_cases;
using arcjet::models::qwen4::evaluate_ssd_gen2;
using arcjet::models::qwen4::kInteriorCheckpointStride;
using arcjet::models::qwen4::parse_interior_checkpoint_stride_env;
using arcjet::models::qwen4::plan_prefill_checkpoint_targets;
using arcjet::models::qwen4::plan_ssd_gen2;
using arcjet::models::qwen4::prefix_end_checkpoint;
using arcjet::models::qwen4::ssd_stream_append;
using arcjet::models::qwen4::ssd_stream_base;
using arcjet::models::qwen4::SsdGen2Observed;
using arcjet::models::qwen4::SsdGen2Plan;
using arcjet::models::qwen4::SsdGen2Spec;
using arcjet::models::qwen4::evaluate_ssd_mtp;
using arcjet::models::qwen4::plan_ssd_mtp;
using arcjet::models::qwen4::ssd_mtp_stream;
using arcjet::models::qwen4::SsdMtpArm;
using arcjet::models::qwen4::SsdMtpObserved;
using arcjet::models::qwen4::SsdMtpPlan;
using arcjet::models::qwen4::SsdMtpSpec;

namespace {

constexpr uint32_t kChunk = 1024u;
constexpr uint32_t kBlock = 2048u;
constexpr uint32_t kCtx = 12288u;
constexpr uint32_t kGen = 128u;

SsdGen2Plan plan_of(const SsdGen2Spec& s, uint32_t ctx = kCtx) {
  return plan_ssd_gen2(s, kChunk, kBlock, ctx, kGen);
}

SsdGen2Observed good(const SsdGen2Plan& p) {
  SsdGen2Observed o;
  o.step2_from_ssd = p.restore_pos;
  o.step2_cached = p.restore_pos;
  o.step3_from_ssd = p.expect_gen2_pos;
  o.step3_cached = p.expect_gen2_pos;
  o.blocks_deduped_delta = p.min_blocks_deduped;
  o.checkpoints_written_delta = 1u;
  o.max_abs = 0.0;
  o.greedy_equal = kGen;
  o.greedy_total = kGen;
  return o;
}

}  // namespace

// The rule the runner uses to pick the prompt-end checkpoint, pinned by explicit values taken from
// the pre-refactor inline code in `prefill_with_prefix_cache`.
ARCJET_TEST(prefix_end_checkpoint_matches_the_runner_rule) {
  // 64-aligned prompt: the end itself.
  ASSERT_EQ(prefix_end_checkpoint(11200u, kChunk, true), 11200u);
  ASSERT_EQ(prefix_end_checkpoint(64u, kChunk, true), 64u);
  // Short final sliver (total % max_chunk in 1..63): checkpoint at the sliver's start.
  ASSERT_EQ(prefix_end_checkpoint(8192u + 37u, kChunk, true), 8192u);
  ASSERT_EQ(prefix_end_checkpoint(1u, kChunk, true), 0u);
  // Otherwise the deepest 64-aligned position leaving >= 64 tokens.
  ASSERT_EQ(prefix_end_checkpoint(11256u, kChunk, true), 11136u);
  ASSERT_EQ(prefix_end_checkpoint(130u, kChunk, true), 64u);
  ASSERT_EQ(prefix_end_checkpoint(127u, kChunk, true), 0u);
  ASSERT_EQ(prefix_end_checkpoint(100u, kChunk, true), 0u);
  // Non-aligned prefill: the end itself.
  ASSERT_EQ(prefix_end_checkpoint(1234u, kChunk, false), 1234u);
}

ARCJET_TEST(ssd_gen2_default_cases_are_valid_for_the_8192_base_and_off_both_chunk_grids) {
  const auto cases = default_ssd_gen2_cases(8192u);
  ASSERT_EQ(cases.size(), size_t{2});
  const auto a = plan_of(cases[0]);
  ASSERT_TRUE(a.ok);
  ASSERT_EQ(a.restore_pos, 8256u);
  ASSERT_EQ(a.len_b, 11200u);
  ASSERT_EQ(a.len_c, 11500u);
  ASSERT_EQ(a.expect_gen2_pos, 11200u);
  ASSERT_EQ(a.suffix_chunks, 3u);              // 8256 -> 9280 -> 10304 -> 11200
  ASSERT_EQ(a.min_blocks_deduped, 4u);         // blocks [0,2048) .. [6144,8192)
  ASSERT_TRUE(a.block_boundary_in_suffix);     // 10240 lies inside (8256, 11200)
  ASSERT_EQ(a.ctx_needed, 11628u);
  const auto b = plan_of(cases[1]);
  ASSERT_TRUE(b.ok);
  ASSERT_EQ(b.restore_pos, 7744u);             // the real-conversation position of run 7
  ASSERT_EQ(b.len_b, 11776u);
  ASSERT_EQ(b.expect_gen2_pos, 11776u);
  ASSERT_EQ(b.suffix_chunks, 4u);
  ASSERT_EQ(b.min_blocks_deduped, 3u);
  ASSERT_TRUE(b.block_boundary_in_suffix);
  // Neither the restore, nor |B|, nor any interior post-restore chunk start is a multiple of the
  // full-recompute chunk size: the two grids never coincide.
  for (const auto* p : {&a, &b}) {
    ASSERT_TRUE((p->restore_pos % kChunk) != 0u);
    ASSERT_TRUE((p->len_b % kChunk) != 0u);
    for (uint32_t pos = p->restore_pos + kChunk; pos < p->len_b; pos += kChunk) {
      ASSERT_TRUE((pos % kChunk) != 0u);
    }
  }
  // The two cases share no token stream (distinct salts => no accidental cross-case dedup).
  ASSERT_TRUE(ssd_stream_base(64u, cases[0].salt) != ssd_stream_base(64u, cases[1].salt));
  ASSERT_TRUE(ssd_stream_base(64u, cases[0].salt) != ssd_stream_base(64u, 0u));
  ASSERT_TRUE(ssd_stream_base(64u, cases[0].salt) != ssd_stream_base(64u, 1000u));
}

ARCJET_TEST(ssd_gen2_plan_rejects_setups_that_would_make_the_case_vacuous) {
  const auto base = default_ssd_gen2_cases(8192u)[0];  // R=8256, |B|=11200
  auto expect_error = [&](SsdGen2Spec s, const char* needle, uint32_t ctx = kCtx,
                          uint32_t block = kBlock) {
    const auto p = plan_ssd_gen2(s, kChunk, block, ctx, kGen);
    ASSERT_TRUE(!p.ok);
    if (p.error.find(needle) == std::string::npos) {
      arcjet_test::fail(__FILE__, __LINE__, "unexpected error '" + p.error + "', wanted '" +
                                                std::string(needle) + "'");
    }
  };
  { auto s = base; s.restore_pos = 8192u; expect_error(s, "chunk start"); }       // on the 1024 grid
  { auto s = base; s.restore_pos = 8256u + 31u; expect_error(s, "64-aligned"); }
  // A block boundary that is not a chunk start needs a block size that is not a multiple of the
  // chunk: 5 * 1536 = 7680 (7680 % 1024 == 512).
  { auto s = base; s.restore_pos = 7680u; expect_error(s, "block boundary", kCtx, 1536u); }
  { auto s = base; s.first_ext = 2943u; expect_error(s, "64-aligned"); }          // |B| not aligned
  { auto s = base; s.first_ext = 11264u - 8256u; expect_error(s, "full-recompute chunk grid"); }
  { auto s = base; s.first_ext = 1024u; expect_error(s, "post-restore chunk grid"); }
  { auto s = base; s.first_ext = 896u; expect_error(s, "one chunk"); }
  { auto s = base; s.first_ext = 0u; expect_error(s, "first_ext is zero"); }
  { auto s = base; s.second_ext = 64u; expect_error(s, "second_ext"); }
  expect_error(base, "context too small", 11500u + kGen - 1u);
  ASSERT_TRUE(plan_of(base, 11500u + kGen).ok);  // exactly enough context passes
}

ARCJET_TEST(ssd_gen2_verdict_names_the_stage_that_failed) {
  const auto plan = plan_of(default_ssd_gen2_cases(8192u)[0]);
  ASSERT_TRUE(evaluate_ssd_gen2(plan, good(plan)).pass);
  auto stage = [&](SsdGen2Observed o) { return std::string(evaluate_ssd_gen2(plan, o).stage); };
  { auto o = good(plan); o.step2_from_ssd = 8192u; ASSERT_EQ(stage(o), std::string("step2_restore")); }
  { auto o = good(plan); o.step2_from_ssd = 0u;    ASSERT_EQ(stage(o), std::string("step2_restore")); }
  { auto o = good(plan); o.step2_cached = 8192u;   ASSERT_EQ(stage(o), std::string("step2_restore")); }
  { auto o = good(plan); o.blocks_deduped_delta = 3u; ASSERT_EQ(stage(o), std::string("step2_write")); }
  { auto o = good(plan); o.checkpoints_written_delta = 0u; ASSERT_EQ(stage(o), std::string("step2_write")); }
  { auto o = good(plan); o.step3_from_ssd = plan.restore_pos; ASSERT_EQ(stage(o), std::string("step3_restore")); }
  { auto o = good(plan); o.step3_from_ssd = 0u;    ASSERT_EQ(stage(o), std::string("step3_restore")); }
  { auto o = good(plan); o.max_abs = 1e-7;         ASSERT_EQ(stage(o), std::string("step3_logits")); }
  { auto o = good(plan); o.greedy_equal = kGen - 1u; ASSERT_EQ(stage(o), std::string("step3_greedy")); }
  { auto o = good(plan); o.greedy_total = 0u; o.greedy_equal = 0u; ASSERT_EQ(stage(o), std::string("step3_greedy")); }
  // A fallback to the shallower first-generation checkpoint is a failure even when it is exact.
  { auto o = good(plan); o.step3_from_ssd = plan.restore_pos; o.step3_cached = plan.restore_pos;
    ASSERT_TRUE(!evaluate_ssd_gen2(plan, o).pass); }
  // An invalid plan never passes.
  SsdGen2Plan bad;
  ASSERT_TRUE(!evaluate_ssd_gen2(bad, SsdGen2Observed{}).pass);
}

ARCJET_TEST(ssd_streams_are_deterministic_and_extensions_keep_the_prefix) {
  auto a = ssd_stream_base(8256u, 2000u);
  ASSERT_EQ(a, ssd_stream_base(8256u, 2000u));
  auto b = a;
  ssd_stream_append(b, 2944u, 11u);
  ASSERT_EQ(b.size(), size_t{11200});
  for (size_t i = 0; i < a.size(); ++i) ASSERT_EQ(b[i], a[i]);
  auto c = b;
  ssd_stream_append(c, 300u, 12u);
  ASSERT_EQ(c.size(), size_t{11500});
  ASSERT_TRUE(c[11200] != b[0] || c[11201] != b[1]);  // different suffix tokens appended
  // Different suffix salts give different suffixes.
  auto d = a;
  ssd_stream_append(d, 2944u, 99u);
  ASSERT_TRUE(d != b);
}


namespace {

SsdMtpPlan mtp_plan_of(uint32_t ctx = 10240u) {
  SsdMtpSpec spec;
  spec.restore_pos = 8256u;
  spec.ext = 256u;
  return plan_ssd_mtp(spec, kChunk, kBlock, ctx, kGen);
}

SsdMtpArm mtp_arm(uint32_t cached, uint32_t from_ssd, uint32_t slots, uint64_t drafted,
                  uint64_t accepted) {
  SsdMtpArm a;
  a.ran = true;
  a.cached = cached;
  a.from_ssd = from_ssd;
  a.mtp_slots_restored = slots;
  a.drafted = drafted;
  a.accepted = accepted;
  a.greedy_equal = kGen;
  a.greedy_total = kGen;
  return a;
}

// Cold 97 %, RAM 96 %, SSD 97 %, control 2 %: a clear PASS.
SsdMtpObserved mtp_good(const SsdMtpPlan& p) {
  SsdMtpObserved o;
  o.cold = mtp_arm(0u, 0u, 0u, 100u, 97u);
  o.ram = mtp_arm(p.restore_pos, 0u, 0u, 100u, 96u);
  o.ssd = mtp_arm(p.restore_pos, p.restore_pos, p.expect_mtp_slots, 100u, 97u);
  o.ssd_nomtp = mtp_arm(p.restore_pos, p.restore_pos, 0u, 100u, 2u);
  // The entry each tiered arm would write after its generation: R1 deep, every slot below it for the
  // arms with a complete history, none for the rows-withheld arm.
  o.ram.capture_pos = o.ssd.capture_pos = o.ssd_nomtp.capture_pos = p.len_req;
  o.ram.capture_mtp_slots = o.ssd.capture_mtp_slots = p.len_req - 1u;
  o.ssd_nomtp.capture_mtp_slots = 0u;
  // Turn 2 on the RAM arm's conversation: RAM hit at |R1| (the checkpoint a decoded, non-64-aligned
  // live state rewinds to), then the entry is deeper than |R1| and carries every slot below it.
  o.turn2 = mtp_arm(p.len_req, 0u, 0u, 100u, 95u);
  o.turn2.greedy_equal = o.turn2.greedy_total = 0u;
  o.turn2.capture_pos = p.len_req + 192u;
  o.turn2.capture_mtp_slots = o.turn2.capture_pos - 1u;
  return o;
}

}  // namespace

ARCJET_TEST(ssd_mtp_plan_requires_an_off_grid_restore_position_and_room_to_reuse_it) {
  const auto p = mtp_plan_of();
  ASSERT_TRUE(p.ok);
  ASSERT_EQ(p.restore_pos, 8256u);
  ASSERT_EQ(p.len_req, 8512u);
  ASSERT_EQ(p.expect_mtp_slots, 8255u);   // slot R-1 pairs with a token the lookup never compared
  // |R1| + generated + turn-2 request (192) + generated, with 8 tokens of speculative overshoot each.
  ASSERT_EQ(p.ctx_needed, 8512u + kGen + 8u + 192u + kGen + 8u);
  auto err = [&](SsdMtpSpec s, uint32_t ctx = 10240u) {
    const auto q = plan_ssd_mtp(s, kChunk, kBlock, ctx, kGen);
    ASSERT_TRUE(!q.ok);
    return q.error;
  };
  SsdMtpSpec base{8256u, 256u};
  ASSERT_TRUE(err({8192u, 256u}).find("chunk start") != std::string::npos);     // on the chunk grid
  ASSERT_TRUE(err({8200u, 256u}).find("64-aligned") != std::string::npos);
  ASSERT_TRUE(err({64u, 256u}).find("at least 128") != std::string::npos);
  {  // a restore point on a KV block boundary (block size not a multiple of the chunk size)
    const auto q = plan_ssd_mtp(SsdMtpSpec{8256u, 256u}, kChunk, 8256u, 10240u, kGen);
    ASSERT_TRUE(!q.ok);
    ASSERT_TRUE(q.error.find("block boundary") != std::string::npos);
  }
  ASSERT_TRUE(err({8256u, 32u}).find("ext") != std::string::npos);
  ASSERT_TRUE(err({8256u, 100u}).find("ext") != std::string::npos);
  ASSERT_TRUE(err(base, p.ctx_needed - 1u).find("context") != std::string::npos);
  ASSERT_TRUE(plan_ssd_mtp(base, kChunk, kBlock, p.ctx_needed, kGen).ok);
}

ARCJET_TEST(ssd_mtp_stream_is_the_t21_acceptance_stream) {
  const auto a = ssd_mtp_stream(8512u);
  ASSERT_EQ(a.size(), size_t{8512});
  ASSERT_EQ(a[0], 760u);
  ASSERT_EQ(a[4095], 760u + 4095u);
  ASSERT_EQ(a[4096], 760u);           // the cycle repeats
  ASSERT_EQ(ssd_mtp_stream(8256u), std::vector<uint32_t>(a.begin(), a.begin() + 8256));
}

ARCJET_TEST(ssd_mtp_verdict_passes_only_when_the_control_separates) {
  const auto p = mtp_plan_of();
  const auto v = evaluate_ssd_mtp(p, mtp_good(p));
  ASSERT_TRUE(v.pass);
  ASSERT_TRUE(!v.inconclusive);
}

ARCJET_TEST(ssd_mtp_verdict_names_the_gate_that_failed) {
  const auto p = mtp_plan_of();
  auto stage = [&](const SsdMtpObserved& o) { return std::string(evaluate_ssd_mtp(p, o).stage); };
  auto failed = [&](const SsdMtpObserved& o) {
    const auto v = evaluate_ssd_mtp(p, o);
    return !v.pass && !v.inconclusive;
  };
  { auto o = mtp_good(p); o.ram.from_ssd = 8256u;          ASSERT_EQ(stage(o), std::string("ram_restore")); }
  { auto o = mtp_good(p); o.ram.cached = 0u;               ASSERT_EQ(stage(o), std::string("ram_restore")); }
  { auto o = mtp_good(p); o.ssd.from_ssd = 0u;             ASSERT_EQ(stage(o), std::string("ssd_restore")); }
  { auto o = mtp_good(p); o.ssd.cached = 8192u;            ASSERT_EQ(stage(o), std::string("ssd_restore")); }
  // The rows must really be restored: R-1 slots, not zero and not R.
  { auto o = mtp_good(p); o.ssd.mtp_slots_restored = 0u;   ASSERT_EQ(stage(o), std::string("ssd_mtp_rows")); }
  { auto o = mtp_good(p); o.ssd.mtp_slots_restored = 8256u; ASSERT_EQ(stage(o), std::string("ssd_mtp_rows")); }
  // The control must be an SSD restore WITHOUT rows.
  { auto o = mtp_good(p); o.ssd_nomtp.mtp_slots_restored = 8255u; ASSERT_EQ(stage(o), std::string("control_restore")); }
  { auto o = mtp_good(p); o.ssd_nomtp.from_ssd = 0u;       ASSERT_EQ(stage(o), std::string("control_restore")); }
  { auto o = mtp_good(p); o.cold.ran = false;              ASSERT_EQ(stage(o), std::string("setup")); }
  // The next entry written after restore + decode must keep carrying MTP rows (history flag), and the
  // rows-withheld arm must not persist fallback zeros as rows.
  { auto o = mtp_good(p); o.ram.capture_mtp_slots = 0u;    ASSERT_EQ(stage(o), std::string("capture_after_decode")); ASSERT_TRUE(failed(o)); }
  { auto o = mtp_good(p); o.ssd.capture_mtp_slots = 0u;    ASSERT_EQ(stage(o), std::string("capture_after_decode")); ASSERT_TRUE(failed(o)); }
  { auto o = mtp_good(p); o.ssd.capture_mtp_slots = o.ssd.capture_pos; ASSERT_EQ(stage(o), std::string("capture_after_decode")); }
  { auto o = mtp_good(p); o.ssd_nomtp.capture_mtp_slots = p.len_req - 1u; ASSERT_EQ(stage(o), std::string("capture_after_decode")); }
  { auto o = mtp_good(p); o.ssd.capture_pos = 0u; o.ssd.capture_mtp_slots = 0u; ASSERT_EQ(stage(o), std::string("capture_after_decode")); }
  // The entry must extend beyond the restore point, otherwise it only restates what was restored.
  { auto o = mtp_good(p); o.ram.capture_pos = p.restore_pos; o.ram.capture_mtp_slots = p.restore_pos - 1u; ASSERT_EQ(stage(o), std::string("capture_after_decode")); }
  { auto o = mtp_good(p); o.ssd.capture_pos = p.restore_pos + 64u; o.ssd.capture_mtp_slots = p.restore_pos + 63u; ASSERT_TRUE(evaluate_ssd_mtp(p, o).pass); }
  // Turn 2 (decode -> RAM restore -> prompt pass -> decode -> entry): rows must survive it.
  { auto o = mtp_good(p); o.turn2.capture_mtp_slots = 0u;  ASSERT_EQ(stage(o), std::string("turn2_capture")); ASSERT_TRUE(failed(o)); }
  { auto o = mtp_good(p); o.turn2.capture_mtp_slots = o.turn2.capture_pos; ASSERT_EQ(stage(o), std::string("turn2_capture")); }
  { auto o = mtp_good(p); o.turn2.capture_pos = p.len_req; o.turn2.capture_mtp_slots = p.len_req - 1u; ASSERT_EQ(stage(o), std::string("turn2_capture")); }
  { auto o = mtp_good(p); o.turn2.ran = false;             ASSERT_EQ(stage(o), std::string("setup")); }
  // A turn-2 request the RAM tier did not serve (cold recompute, or an SSD hit) proves nothing about
  // the sequence: INCONCLUSIVE, never PASS; its (trivially complete) entry cannot hard-fail either.
  {
    auto o = mtp_good(p); o.turn2.cached = 0u; o.turn2.capture_mtp_slots = 0u;
    const auto v = evaluate_ssd_mtp(p, o);
    ASSERT_TRUE(!v.pass && v.inconclusive);
    ASSERT_EQ(std::string(v.stage), std::string("turn2"));
  }
  { auto o = mtp_good(p); o.turn2.from_ssd = p.len_req;   const auto v = evaluate_ssd_mtp(p, o); ASSERT_TRUE(v.inconclusive); ASSERT_EQ(std::string(v.stage), std::string("turn2")); }
  { auto o = mtp_good(p); o.turn2.cached = p.len_req + 64u; ASSERT_TRUE(evaluate_ssd_mtp(p, o).pass); }  // a live hit past |R1| is fine too
  // Identity against the no-MTP greedy reference: every arm, every token.
  { auto o = mtp_good(p); o.ssd.greedy_equal = kGen - 1u;  ASSERT_EQ(stage(o), std::string("identity")); }
  { auto o = mtp_good(p); o.ram.greedy_equal = 0u;         ASSERT_EQ(stage(o), std::string("identity")); }
  { auto o = mtp_good(p); o.cold.greedy_total = 0u; o.cold.greedy_equal = 0u; ASSERT_EQ(stage(o), std::string("identity")); }
  { auto o = mtp_good(p); o.ssd_nomtp.greedy_equal = kGen - 5u; ASSERT_EQ(stage(o), std::string("identity")); }
  // Acceptance after a restore must stay close to the cold arm.
  { auto o = mtp_good(p); o.ssd.accepted = 80u;            ASSERT_EQ(stage(o), std::string("ssd_acceptance")); ASSERT_TRUE(failed(o)); }
  { auto o = mtp_good(p); o.ram.accepted = 80u;            ASSERT_EQ(stage(o), std::string("ram_acceptance")); ASSERT_TRUE(failed(o)); }
  { auto o = mtp_good(p); o.ssd.accepted = 90u;            ASSERT_TRUE(evaluate_ssd_mtp(p, o).pass); }  // 7 points below: within 8
  { auto o = mtp_good(p); o.ssd.accepted = 100u;           ASSERT_TRUE(evaluate_ssd_mtp(p, o).pass); }  // better than cold is fine
  { auto o = mtp_good(p); o.ssd.drafted = 10u; o.ssd.accepted = 10u; ASSERT_EQ(stage(o), std::string("drafts")); }
  // An invalid plan never passes.
  SsdMtpPlan bad;
  ASSERT_TRUE(!evaluate_ssd_mtp(bad, SsdMtpObserved{}).pass);
}

ARCJET_TEST(ssd_mtp_verdict_is_inconclusive_not_pass_when_the_control_does_not_collapse) {
  const auto p = mtp_plan_of();
  // Everything holds (restores, identity, closeness) but the withheld-rows arm accepts just as
  // much: the test cannot show that the restored rows matter. Must never read as a PASS.
  {
    auto o = mtp_good(p);
    o.ssd_nomtp.accepted = 90u;
    const auto v = evaluate_ssd_mtp(p, o);
    ASSERT_TRUE(!v.pass);
    ASSERT_TRUE(v.inconclusive);
    ASSERT_EQ(std::string(v.stage), std::string("control"));
  }
  // A gap of exactly 15 points passes, 14 does not.
  { auto o = mtp_good(p); o.ssd_nomtp.accepted = 82u; ASSERT_TRUE(evaluate_ssd_mtp(p, o).pass); }
  { auto o = mtp_good(p); o.ssd_nomtp.accepted = 83u; ASSERT_TRUE(evaluate_ssd_mtp(p, o).inconclusive); }
  // A cold arm that accepts little proves nothing either way.
  {
    auto o = mtp_good(p);
    o.cold.accepted = 40u;
    o.ram.accepted = 40u;
    o.ssd.accepted = 40u;
    o.ssd_nomtp.accepted = 1u;
    const auto v = evaluate_ssd_mtp(p, o);
    ASSERT_TRUE(v.inconclusive);
    ASSERT_EQ(std::string(v.stage), std::string("baseline"));
  }
  // A hard failure outranks an inconclusive control.
  {
    auto o = mtp_good(p);
    o.ssd_nomtp.accepted = 97u;
    o.ssd.greedy_equal = 3u;
    const auto v = evaluate_ssd_mtp(p, o);
    ASSERT_TRUE(!v.pass && !v.inconclusive);
    ASSERT_EQ(std::string(v.stage), std::string("identity"));
  }
}

ARCJET_TEST(prefill_checkpoint_targets_auto_8k_interior_grid_180k_dedup_and_opt_out) {
  ASSERT_EQ(kInteriorCheckpointStride, 8192u);

  bool valid = false;
  ASSERT_TRUE(parse_interior_checkpoint_stride_env(nullptr, &valid) == 8192u && valid);
  ASSERT_TRUE(parse_interior_checkpoint_stride_env("", &valid) == 8192u && valid);
  ASSERT_TRUE(parse_interior_checkpoint_stride_env("0", &valid) == 0u && valid);
  ASSERT_TRUE(parse_interior_checkpoint_stride_env("off", &valid) == 0u && valid);
  ASSERT_TRUE(parse_interior_checkpoint_stride_env("false", &valid) == 0u && valid);
  ASSERT_TRUE(parse_interior_checkpoint_stride_env("4096", &valid) == 4096u && valid);
  ASSERT_TRUE(parse_interior_checkpoint_stride_env("8200", &valid) == 8192u && valid);
  ASSERT_TRUE(parse_interior_checkpoint_stride_env("32", &valid) == 8192u && !valid);
  ASSERT_TRUE(parse_interior_checkpoint_stride_env("bad", &valid) == 8192u && !valid);

  // 1. Cold 180K single-message prompt (0 hints): must record 21 interior 8K checkpoints
  //    (8192, 16384, ..., 172032) plus prompt-end checkpoint 179904 (all non-pinned, 64-aligned).
  constexpr uint32_t kTotal180k = 180000u;
  constexpr uint32_t kMaxInterior180k = kTotal180k - 64u;
  const auto t180 = plan_prefill_checkpoint_targets(
      /*checkpoint_hints=*/{}, /*restored=*/0u, kTotal180k, kChunk, /*align64=*/true,
      kMaxInterior180k, 64u, 8192u);
  ASSERT_EQ(t180.size(), size_t(22));
  for (uint32_t i = 0; i < 21u; ++i) {
    ASSERT_EQ(t180[i].first, (i + 1u) * 8192u);
    ASSERT_EQ(t180[i].first % 64u, 0u);
    ASSERT_TRUE(!t180[i].second);  // interior grid checkpoints are never pinned
  }
  ASSERT_EQ(t180[21].first, 179904u);
  ASSERT_TRUE(!t180[21].second);
  ASSERT_EQ(t180[20].first, 172032u);
  ASSERT_TRUE(kTotal180k - t180[20].first < 8192u);

  // 2. 180K prompt with a 530-token system+tools boundary: only the system+tools root (512) is
  //    pinned, followed by the exact 21 non-pinned 8K interior checkpoints + 179904 end.
  const auto t180_sys = plan_prefill_checkpoint_targets(
      /*checkpoint_hints=*/{530u}, /*restored=*/0u, kTotal180k, kChunk, /*align64=*/true,
      kMaxInterior180k, 64u, 8192u);
  ASSERT_EQ(t180_sys.size(), size_t(23));
  ASSERT_EQ(t180_sys[0].first, 512u);
  ASSERT_TRUE(t180_sys[0].second);
  for (uint32_t i = 0; i < 21u; ++i) {
    ASSERT_EQ(t180_sys[i + 1u].first, (i + 1u) * 8192u);
    ASSERT_TRUE(!t180_sys[i + 1u].second);
  }
  ASSERT_EQ(t180_sys[22].first, 179904u);

  // 3. Deduplication on and near checkpoint_hints (and near restored):
  //    - hint=8192 exact match with pinned root -> stays pinned=true, emitted once.
  //    - hint=16320 (64 tokens before 16384) -> suppresses redundant 16384 grid target.
  //    - hint=24704 (128 tokens after 24576) -> suppresses redundant 24576 grid target.
  const auto dedup = plan_prefill_checkpoint_targets(
      /*checkpoint_hints=*/{8192u, 16320u, 24704u}, /*restored=*/0u, 40960u, kChunk,
      /*align64=*/true, 40960u - 64u, 64u, 8192u);
  const std::vector<std::pair<uint32_t, bool>> expect_dedup = {
      {8192u, true},
      {16320u, false},
      {24704u, false},
      {32768u, false},
      {40960u, false},
  };
  ASSERT_EQ(dedup, expect_dedup);

  // Restored just below an 8K boundary (restored=8128) skips the 64-token-away 8192 milestone.
  const auto from_restored = plan_prefill_checkpoint_targets(
      /*checkpoint_hints=*/{}, /*restored=*/8128u, 24576u, kChunk, /*align64=*/true,
      24576u - 64u, 64u, 8192u);
  const std::vector<std::pair<uint32_t, bool>> expect_restored = {
      {16384u, false},
      {24576u, false},
  };
  ASSERT_EQ(from_restored, expect_restored);

  // 4. stride=0 opt-out disables all automatic interior milestones while preserving hints & end_cp.
  const auto opt_out = plan_prefill_checkpoint_targets(
      /*checkpoint_hints=*/{530u}, /*restored=*/0u, kTotal180k, kChunk, /*align64=*/true,
      kMaxInterior180k, 64u, /*interior_stride=*/0u);
  const std::vector<std::pair<uint32_t, bool>> expect_opt_out = {
      {512u, true},
      {179904u, false},
  };
  ASSERT_EQ(opt_out, expect_opt_out);

  // 5. Short prompts (<= 8192 tokens) add zero extra interior checkpoints.
  const auto short_p = plan_prefill_checkpoint_targets(
      /*checkpoint_hints=*/{}, /*restored=*/0u, 8192u, kChunk, /*align64=*/true, 8192u - 64u, 64u,
      8192u);
  ASSERT_EQ(short_p.size(), size_t(1));
  ASSERT_EQ(short_p[0].first, 8192u);
}

ARCJET_TEST(t54_rolling_64_aligned_end_of_decode_checkpoint_pos) {
  using arcjet::models::qwen4::plan_end_of_decode_checkpoint_pos;

  // Long multi-turn answer (e.g. 1,614 generated tokens past a 512-token prompt checkpoint):
  // floor-aligns to 1,600 (64-aligned) since 1600 >= 512 + 64.
  ASSERT_EQ(plan_end_of_decode_checkpoint_pos(1614u, 512u), 1600u);
  // Exact 64-aligned end-of-decode saves at the exact end position.
  ASSERT_EQ(plan_end_of_decode_checkpoint_pos(1664u, 512u), 1664u);
  // Below min_delta (64): 575 floors to 512 -> 0 (no redundant checkpoint).
  ASSERT_EQ(plan_end_of_decode_checkpoint_pos(575u, 512u), 0u);
  // Exactly at min_delta (64): 576 floors to 576 >= 512 + 64 -> 576.
  ASSERT_EQ(plan_end_of_decode_checkpoint_pos(576u, 512u), 576u);
  // Short sequence below align: 48 floors to 0 -> 0.
  ASSERT_EQ(plan_end_of_decode_checkpoint_pos(48u, 0u), 0u);
  // Exactly 64 from 0 -> 64.
  ASSERT_EQ(plan_end_of_decode_checkpoint_pos(64u, 0u), 64u);
  // Already checkpointed at or beyond seq_len -> 0 (overflow-safe).
  ASSERT_EQ(plan_end_of_decode_checkpoint_pos(512u, 512u), 0u);
  ASSERT_EQ(plan_end_of_decode_checkpoint_pos(500u, 512u), 0u);
  // Custom align / min_delta and zero-align guard.
  ASSERT_EQ(plan_end_of_decode_checkpoint_pos(300u, 128u, 128u, 128u), 256u);
  ASSERT_EQ(plan_end_of_decode_checkpoint_pos(300u, 128u, 0u, 64u), 0u);
}

ARCJET_TEST(t54_live_hit_rescue_rules) {
  using arcjet::models::qwen4::plan_live_hit_rescue;

  // No checkpoint exists at all (best_ckpt_pos == 0), live state matches lcp == slot_seq_len.
  ASSERT_TRUE(plan_live_hit_rescue(/*lcp=*/1614u, /*slot_seq_len=*/1614u, /*best_ckpt_pos=*/0u,
                                   /*recurrent_live=*/true));
  // lcp exceeds deepest checkpoint by >= 64 tokens and matches live slot_seq_len -> rescue!
  ASSERT_TRUE(plan_live_hit_rescue(1614u, 1614u, 512u, true));
  ASSERT_TRUE(plan_live_hit_rescue(576u, 576u, 512u, true));
  // Delta < 64 tokens when a checkpoint already exists: rewind to aligned checkpoint instead.
  ASSERT_TRUE(!plan_live_hit_rescue(575u, 575u, 512u, true));
  ASSERT_TRUE(!plan_live_hit_rescue(512u, 512u, 512u, true));
  // Not live -> never rescue.
  ASSERT_TRUE(!plan_live_hit_rescue(1614u, 1614u, 0u, false));
  ASSERT_TRUE(!plan_live_hit_rescue(1614u, 1614u, 512u, false));
  // Prompt diverged before slot_seq_len -> live recurrent state is past lcp, cannot rescue.
  ASSERT_TRUE(!plan_live_hit_rescue(1500u, 1614u, 512u, true));
  // Empty lcp -> never rescue.
  ASSERT_TRUE(!plan_live_hit_rescue(0u, 0u, 0u, true));
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
