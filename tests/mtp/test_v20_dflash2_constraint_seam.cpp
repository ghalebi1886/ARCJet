// v2.0 T04: DFlash2 block drafting after a forced `</think>`.
//
// `ForceCloseThinkConstraint` stays `active()` after a forced close so a second `<think>` is refused,
// but that ban alone must not switch the block drafter off: every emitted token is still checked.

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "arcjet/token_constraint.h"
#include "mtp_runner.h"
#include "test_harness.h"
#include "tokenizer.h"
#include "tool_grammar.h"
#include "weights.h"

namespace {
std::atomic<bool> g_count_allocs{false};
std::atomic<uint64_t> g_allocs{0};
}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_V20_TEST_NOINLINE __attribute__((noinline))
#else
#define ARCJET_V20_TEST_NOINLINE
#endif
ARCJET_V20_TEST_NOINLINE void* operator new(std::size_t n) {
  if (g_count_allocs) ++g_allocs;
  if (void* p = std::malloc(n == 0 ? 1 : n)) return p;
  throw std::bad_alloc();
}
ARCJET_V20_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_V20_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace arcjet::models::qwen4 {
struct Dflash2StepTestPeer {
  Dflash2StepTestPeer(Qwen4MtpRunner& r, const Qwen4Weights& w, DFlash2DraftProvider& p)
      : runner(r) {
    runner.weights_ = &w;
    runner.set_dflash2_provider(&p);
    runner.dflash2_attached_ = true;
    runner.verify_topk_host_ = &topk;
    runner.verify_topk_cap_ = 8u;
  }
  ~Dflash2StepTestPeer() {
    runner.verify_topk_host_ = nullptr;
    runner.dflash2_attached_ = false;
    runner.set_dflash2_provider(nullptr);
    runner.weights_ = nullptr;
  }
  bool greedy(TokenConstraint* c) {
    return runner.try_dflash2_step_greedy(1u, 10u, 16u, c, emitted).value();
  }
  bool sample(TokenConstraint* c) {
    GenerationRequest req;
    req.temperature = 0.7f;
    req.top_k = 40u;
    req.constraint = c;
    return runner.try_dflash2_step_sample(1u, 10u, 16u, req, 7ULL, emitted).value();
  }
  Qwen4MtpRunner& runner;
  xe::gemv::TokenSelectTopKOutput topk{};
  std::vector<uint32_t> emitted;
};
}  // namespace arcjet::models::qwen4

namespace {

using namespace arcjet;
using namespace arcjet::models::qwen4;
using arcjet::server::ForceCloseThinkConstraint;
using arcjet::server::GuardVocab;

// Real Qwen4 structural ids for the runner-side routing tests.
constexpr uint32_t kQwenThinkOpen = 248068u;
constexpr uint32_t kQwenThinkClose = 248069u;
constexpr uint32_t kNewline = 198u;

// Small vocabulary for the verify tests: bytes 0..255, then the two think tags and "think".
constexpr uint32_t kOpen = 256u, kClose = 257u, kWordThink = 258u, kVocab = 259u;

std::shared_ptr<const GuardVocab> small_vocab() {
  std::vector<GuardVocab::Entry> e(kVocab);
  for (uint32_t b = 0u; b < 256u; ++b) e[b].bytes = std::string(1, static_cast<char>(b));
  e[kOpen] = {"<think>", true};
  e[kClose] = {"</think>", true};
  e[kWordThink].bytes = "think";
  GuardVocab::Tags tags;
  tags.think_open = kOpen;
  tags.think_close = kClose;
  return GuardVocab::from_entries(std::move(e), tags);
}

class CountingDrafter final : public DFlash2DraftProvider {
 public:
  uint32_t calls = 0u;
  bool ready() const noexcept override { return true; }
  uint32_t propose_block(const float*, uint32_t, uint32_t, uint32_t*) override { return 0u; }
  uint32_t max_block_drafts() const noexcept override { return kDflash2MaxBlockDrafts; }
  bool wants_taps() const noexcept override { return true; }
  uint32_t propose_block_v2(const Dflash2BlockRequest&, Dflash2BlockResult&) override {
    ++calls;
    return 0u;
  }
};

class ToggleConstraint final : public TokenConstraint {
 public:
  bool on = false;
  bool active() const noexcept override { return on; }
  bool allows(uint32_t) const noexcept override { return true; }
  void accept(uint32_t) noexcept override {}
  uint32_t allowed_prefix(const uint32_t*, uint32_t n) const noexcept override { return n; }
  uint32_t propose_drafts(uint32_t*, uint32_t) const override { return 0u; }
  uint32_t fallback_token() const noexcept override { return 0u; }
};

ForceCloseThinkConstraint qwen_force_close(TokenConstraint* inner) {
  return ForceCloseThinkConstraint(inner, kQwenThinkOpen, kQwenThinkClose, kNewline,
                                   /*starts_in_think=*/true, /*split_thinking=*/true,
                                   /*force_close_budget=*/4u);
}

ForceCloseThinkConstraint small_after_forced_close(const GuardVocab* vocab) {
  ForceCloseThinkConstraint fc(nullptr, kOpen, kClose, '\n', /*starts_in_think=*/true,
                               /*split_thinking=*/true, /*force_close_budget=*/3u, vocab);
  for (uint32_t t : {uint32_t('r'), kClose, uint32_t('\n')}) fc.accept(t);
  return fc;
}

// Row `i` strongly prefers want[i], then `second`.
std::vector<float> rows_preferring(const std::vector<uint32_t>& want, uint32_t second) {
  std::vector<float> rows(want.size() * kVocab, -20.0f);
  for (size_t i = 0u; i < want.size(); ++i) {
    rows[i * kVocab + second] = 10.0f;
    rows[i * kVocab + want[i]] = 40.0f;
  }
  return rows;
}

}  // namespace

ARCJET_TEST(v20_t04_force_close_blocks_block_drafter_only_while_forcing) {
  ToggleConstraint inner;
  auto fc = qwen_force_close(&inner);
  ASSERT_TRUE(!fc.blocks_speculative_block_drafter());

  // Thinking limit = 2 tokens: the tag is now forced, then the newline.
  fc.accept(1000u);
  fc.accept(1001u);
  ASSERT_TRUE(fc.active());
  ASSERT_TRUE(fc.blocks_speculative_block_drafter());
  fc.accept(kQwenThinkClose);
  ASSERT_TRUE(fc.blocks_speculative_block_drafter());
  fc.accept(kNewline);

  // Only the re-open ban is left: still active, but the drafter may run.
  ASSERT_TRUE(fc.active());
  ASSERT_TRUE(!fc.allows(kQwenThinkOpen));
  ASSERT_TRUE(!fc.blocks_speculative_block_drafter());
  ASSERT_TRUE(dflash2_constraint_permits(&fc));

  // A blocking inner constraint (an open tool call) still blocks, and by default blocks == active.
  inner.on = true;
  ASSERT_TRUE(inner.blocks_speculative_block_drafter());
  ASSERT_TRUE(fc.blocks_speculative_block_drafter());
  ASSERT_TRUE(!dflash2_constraint_permits(&fc));
  ASSERT_TRUE(!dflash2_constraint_permits(&inner));
  ASSERT_TRUE(dflash2_constraint_permits(nullptr));
}

ARCJET_TEST(v20_t04_route_step_sees_forced_close_and_snaps_to_dflash2) {
  // Plain-chat prompt: DFlash2 `auto` stays cold until a closed <think> has been recorded.
  auto fc = qwen_force_close(nullptr);
  fc.accept(1000u);
  fc.accept(1001u);
  fc.accept(kQwenThinkClose);

  // The tag is `cur_token` while the newline is still forced: blocked, but recorded.
  Qwen4MtpRunner mtp;
  mtp.set_draft_provider_kind(DraftProviderKind::kAuto);
  mtp.ingest_prompt(nullptr, 0u, /*is_code_or_tool=*/false);
  ASSERT_TRUE(!mtp.dflash2_route_step(kQwenThinkClose, &fc, /*dflash2_ready=*/true));
  ASSERT_TRUE(mtp.dflash2_saw_think_close());
  fc.accept(kNewline);
  ASSERT_TRUE(mtp.dflash2_route_step(kNewline, &fc, /*dflash2_ready=*/true));
}

ARCJET_TEST(v20_t04_greedy_block_with_banned_think_draft_is_rejected) {
  const auto vocab = small_vocab();
  struct Case {
    std::vector<uint32_t> draft;
    uint32_t banned_at;
  };
  // The tag token itself, and the same tag spelled "<" + "think" + ">".
  const std::vector<Case> cases = {{{'o', kOpen, 'x'}, 1u}, {{'<', kWordThink, '>'}, 2u}};
  for (const auto& c : cases) {
    auto fc = small_after_forced_close(vocab.get());
    ASSERT_TRUE(dflash2_constraint_permits(&fc));  // the block drafter really runs in this state
    const uint32_t K = static_cast<uint32_t>(c.draft.size());
    std::vector<uint32_t> target = c.draft;  // the target model agrees with every draft
    target.push_back('!');
    const auto rows = rows_preferring(target, 'z');
    std::vector<uint32_t> emitted;
    uint64_t redraws = 0u;
    const uint32_t accepted = verify_draft_greedy_constrained(
        c.draft.data(), K, target.data(), kVocab, fc,
        [&](uint32_t row) { return rows.data() + static_cast<size_t>(row) * kVocab; }, emitted,
        &redraws);
    ASSERT_EQ(accepted, c.banned_at);
    ASSERT_EQ(redraws, uint64_t{1});
    ASSERT_EQ(emitted.size(), static_cast<size_t>(c.banned_at) + 1u);
    ASSERT_EQ(emitted.back(), uint32_t('z'));
    ASSERT_TRUE(!fc.allows(kOpen));
  }
}

ARCJET_TEST(v20_t04_sampled_block_with_banned_think_draft_is_rejected) {
  const auto vocab = small_vocab();
  const std::vector<std::pair<std::vector<uint32_t>, uint32_t>> cases = {
      {{'o', kOpen, 'x', '!'}, 1u}, {{'<', kWordThink, '>', '!'}, 2u}};
  for (const auto& [burst, banned_at] : cases) {
    auto fc = small_after_forced_close(vocab.get());
    ASSERT_TRUE(dflash2_constraint_permits(&fc));
    const auto rows = rows_preferring(burst, 'z');
    std::vector<uint32_t> emitted = burst;  // 3 accepted drafts + bonus
    uint64_t redraws = 0u;
    uint32_t fetched = 99u;
    const uint32_t accepted = constrain_sampled_burst(
        emitted, 3u, kVocab, 0.7f, 0.95f, 40u, 0.0f, 0x1234ULL, 77u, fc,
        [&](uint32_t row) {
          fetched = row;
          return rows.data() + static_cast<size_t>(row) * kVocab;
        },
        &redraws);
    ASSERT_EQ(accepted, banned_at);
    ASSERT_EQ(fetched, banned_at);
    ASSERT_EQ(redraws, uint64_t{1});
    ASSERT_EQ(emitted.size(), static_cast<size_t>(banned_at) + 1u);
    ASSERT_EQ(emitted.back(), uint32_t('z'));
  }

  // Nothing banned: the burst and the accepted count are untouched.
  auto fc = small_after_forced_close(vocab.get());
  std::vector<uint32_t> emitted = {'a', '<', 'b', 'c'};
  uint64_t redraws = 0u;
  ASSERT_EQ(constrain_sampled_burst(emitted, 3u, kVocab, 0.7f, 0.95f, 40u, 0.0f, 1ULL, 0u, fc,
                                    [](uint32_t) -> const float* { return nullptr; }, &redraws),
            3u);
  ASSERT_EQ(emitted.size(), size_t{4});
  ASSERT_EQ(redraws, uint64_t{0});
}

ARCJET_TEST(v20_t04_constrain_sampled_burst_allocates_nothing) {
  auto fc = small_after_forced_close(nullptr);
  std::vector<uint32_t> emitted = {'a', 'b', 'c', 'd'};
  const void* p0 = &fc;
  const void* p1 = &emitted;
  uint64_t a = 1u, b = 2u, c = 3u;
  const auto row_logits = [p0, p1, a, b, c](uint32_t row) -> const float* {
    return (p0 == p1 && a + b + c == row) ? static_cast<const float*>(p0) : nullptr;
  };
  g_allocs = 0u;
  g_count_allocs = true;
  const uint32_t accepted = constrain_sampled_burst(emitted, 3u, kVocab, 0.7f, 0.95f, 40u, 0.0f,
                                                    1ULL, 0u, fc, row_logits);
  g_count_allocs = false;
  ASSERT_EQ(accepted, 3u);
  ASSERT_EQ(g_allocs.load(), uint64_t{0});
}

// The step bodies re-check the gate themselves. They run on the CPU up to the drafter call.
ARCJET_TEST(v20_t04_step_bodies_consult_the_block_drafter_gate) {
  Qwen4Weights weights;
  CountingDrafter drafter;
  Qwen4MtpRunner runner;
  Dflash2StepTestPeer peer(runner, weights, drafter);
  auto fc = qwen_force_close(nullptr);
  const auto calls = [&](bool sampled) {
    const uint32_t before = drafter.calls;
    ASSERT_TRUE(!(sampled ? peer.sample(&fc) : peer.greedy(&fc)));  // no draft: falls back
    return drafter.calls - before;
  };
  ASSERT_EQ(calls(false), 1u);
  ASSERT_EQ(calls(true), 1u);
  for (uint32_t t : {1000u, 1001u}) fc.accept(t);  // forcing the tag
  ASSERT_EQ(calls(false), 0u);
  ASSERT_EQ(calls(true), 0u);
  for (uint32_t t : {kQwenThinkClose, kNewline}) fc.accept(t);  // only the re-open ban is left
  ASSERT_TRUE(fc.active());
  ASSERT_EQ(calls(false), 1u);
  ASSERT_EQ(calls(true), 1u);
}

ARCJET_TEST(v21_spec4b_real_tool_call_guard_single_chain_fusion_and_greedy_parity) {
  using arcjet::server::BpeTokenizer;
  using arcjet::server::JsonKind;
  using arcjet::server::ToolCallGuard;
  using arcjet::server::ToolGrammarSpec;

  // Pair Qwen4 byte-fallback BpeTokenizer (maps ASCII bytes -> ids 0..255) with a compact 259-token
  // GuardVocab (bytes 0..255 + `<tool_call>`, `</tool_call>`, `<|im_end|>`) so `ToolCallGuard`'s
  // production `propose_drafts()` + `drafts_are_forced()` path executes directly!
  const BpeTokenizer bpe_tok = BpeTokenizer::create_qwen4_byte_fallback();
  constexpr uint32_t kTokToolOpen = 256u;
  constexpr uint32_t kTokToolClose = 257u;
  constexpr uint32_t kTokImEnd = 258u;
  constexpr uint32_t kToolVocab = 259u;

  std::vector<GuardVocab::Entry> entries(kToolVocab);
  for (uint32_t b = 0u; b < 256u; ++b) {
    entries[b].bytes = std::string(1u, static_cast<char>(b));
  }
  entries[kTokToolOpen] = {"<tool_call>", true};
  entries[kTokToolClose] = {"</tool_call>", true};
  entries[kTokImEnd] = {"<|im_end|>", true};
  GuardVocab::Tags tags{};
  tags.tool_open = kTokToolOpen;
  tags.tool_close = kTokToolClose;
  tags.im_end = kTokImEnd;
  const auto gvocab = GuardVocab::from_entries(std::move(entries), tags);

  // Two declared functions (`a_read`, `a_write`): after `<tool_call>` -> `\n<fun` (Step 1) and
  // `ction` (Step 2), the remaining 3-byte prefix `"=a_"` has `f = 3 < K = 4` uniquely forced
  // tokens before the `r`/`w` branch, so SPEC-4B fuses `'=', 'a', '_'` with `'r'` in one chain!
  auto spec = std::make_shared<ToolGrammarSpec>();
  {
    ToolGrammarSpec::Function f1;
    f1.name = "a_read";
    f1.params.push_back({"path", /*raw=*/true, JsonKind::String, /*required=*/true});
    f1.required_count = 1u;
    ToolGrammarSpec::Function f2;
    f2.name = "a_write";
    f2.params.push_back({"path", /*raw=*/true, JsonKind::String, /*required=*/true});
    f2.required_count = 1u;
    spec->functions = {f1, f2};
  }

  std::vector<uint32_t> prior_call;
  prior_call.push_back(kTokToolOpen);
  {
    const auto body = bpe_tok.encode("\n<function=a_read>\n<parameter=path>\na.c\n</parameter>\n</function>\n",
                                     /*parse_special=*/false);
    prior_call.insert(prior_call.end(), body.begin(), body.end());
  }
  prior_call.push_back(kTokToolClose);

  const std::vector<uint32_t> target_stream = prior_call;

  auto build_row_logits = [&](size_t step_idx, std::vector<float>& row_out) {
    row_out.assign(kToolVocab, -15.0f);
    // Inject higher-logit grammar-illegal control tokens (`<|im_end|>`, nested `<tool_call>`) inside
    // the open tool call so unmasked drafting wastes draft slots on illegal tokens while SPEC-4B
    // host candidate masking skips them cleanly!
    if (step_idx > 0u && step_idx < target_stream.size()) {
      row_out[kTokImEnd] = 50.0f;
      row_out[kTokToolOpen] = 45.0f;
    }
    if (step_idx < target_stream.size()) {
      row_out[target_stream[step_idx]] = 30.0f;
    } else {
      const uint32_t nl_tok = gvocab->byte_token(static_cast<uint8_t>('\n'));
      row_out[nl_tok] = 30.0f;
    }
  };

  // 1. Reference non-speculative constrained greedy decode (`K = 0`, 1 token per step):
  std::vector<uint32_t> ref_emitted;
  {
    ToolCallGuard guard(gvocab, spec, &bpe_tok, /*starts_in_think=*/false,
                        /*split_thinking=*/false);
    std::vector<float> row;
    for (size_t pos = 0u; pos < target_stream.size(); ++pos) {
      build_row_logits(pos, row);
      uint32_t raw_argmax = 0u;
      for (uint32_t v = 1u; v < kToolVocab; ++v) {
        if (row[v] > row[raw_argmax]) raw_argmax = v;
      }
      std::vector<uint32_t> step_out;
      (void)verify_draft_greedy_constrained(
          nullptr, 0u, &raw_argmax, kToolVocab, guard, [&](uint32_t) { return row.data(); },
          step_out);
      ASSERT_EQ(step_out.size(), 1u);
      ref_emitted.push_back(step_out[0]);
    }
  }
  ASSERT_EQ(ref_emitted, target_stream);

  // 2. Speculative constrained greedy decode with `fuse_enabled = false` vs `fuse_enabled = true`:
  auto run_speculative_sim = [&](bool fuse_enabled, uint32_t& out_steps,
                                 uint32_t& out_fused_chains) -> std::vector<uint32_t> {
    ToolCallGuard guard(gvocab, spec, &bpe_tok, false, false);
    PromptLookupProposer lookup;
    std::vector<uint32_t> history = prior_call;
    lookup.sync_to_history(history.data(), history.size());

    std::vector<uint32_t> stream_out;
    guard.accept(kTokToolOpen);
    stream_out.push_back(kTokToolOpen);
    uint32_t cur_tok = kTokToolOpen;

    out_steps = 0u;
    out_fused_chains = 0u;
    constexpr uint32_t K_max = 4u;

    while (stream_out.size() < target_stream.size()) {
      ++out_steps;
      uint32_t drafts[K_max]{};
      bool forced = false;
      uint32_t matched_n = 0u;
      uint32_t forced_only = 0u;
      uint32_t K = fuse_forced_and_lookup_drafts(
          cur_tok, history.data(), history.size(), K_max, /*min_k_req=*/K_max, kToolVocab, &guard,
          &lookup, /*prompt_lookup_enabled=*/true, fuse_enabled, drafts, &forced, &matched_n,
          &forced_only);
      if (forced && forced_only > 0u && K > forced_only) {
        ++out_fused_chains;
      }

      if (K == 0u || (fuse_enabled && K < K_max)) {
        if (forced && forced_only > 0u && fuse_enabled && K == forced_only) {
          ++out_fused_chains;
        }
        const uint32_t start_j = K;
        for (uint32_t j = start_j; j < K_max; ++j) {
          const uint32_t want_tok = (stream_out.size() + j < target_stream.size())
                                        ? target_stream[stream_out.size() + j]
                                        : gvocab->byte_token(static_cast<uint8_t>('\n'));
          xe::gemv::TokenSelectTopKOutput tk{};
          tk.header.count = 4u;
          tk.candidates[0] = {50.0f, kTokImEnd};     // illegal control token
          tk.candidates[1] = {45.0f, kTokToolOpen};  // illegal nested <tool_call>
          tk.candidates[2] = {30.0f, want_tok};      // true legal continuation
          tk.candidates[3] = {10.0f, gvocab->byte_token(static_cast<uint8_t>(' '))};
          if (fuse_enabled && guard.active()) {
            if (!select_masked_greedy_draft_from_topk(tk, kToolVocab, guard, drafts, j)) break;
            ASSERT_TRUE(drafts[j] != kTokImEnd);
            ASSERT_TRUE(drafts[j] != kTokToolOpen);
            K = j + 1u;
          } else {
            drafts[j] = tk.candidates[0].id;
            K = j + 1u;
          }
        }
      }

      std::vector<std::vector<float>> verify_rows(K + 1u);
      uint32_t target_argmax[K_max + 1u]{};
      for (uint32_t r = 0u; r <= K; ++r) {
        build_row_logits(stream_out.size() + r, verify_rows[r]);
        target_argmax[r] = (stream_out.size() + r < target_stream.size()) ? kTokImEnd
                                                                          : gvocab->byte_token('\n');
      }

      std::vector<uint32_t> emitted_step;
      (void)verify_draft_greedy_constrained(
          drafts, K, target_argmax, kToolVocab, guard,
          [&](uint32_t row) { return verify_rows[row].data(); }, emitted_step);
      ASSERT_TRUE(!emitted_step.empty());

      history.push_back(cur_tok);
      for (size_t i = 0u; i + 1u < emitted_step.size(); ++i) {
        stream_out.push_back(emitted_step[i]);
        history.push_back(emitted_step[i]);
      }
      cur_tok = emitted_step.back();
      stream_out.push_back(cur_tok);
      lookup.sync_to_history(history.data(), history.size());
    }
    stream_out.resize(target_stream.size());
    return stream_out;
  };

  uint32_t steps_unfused = 0u, fused_chains_unfused = 0u;
  const auto out_unfused = run_speculative_sim(/*fuse_enabled=*/false, steps_unfused,
                                               fused_chains_unfused);
  uint32_t steps_fused = 0u, fused_chains_fused = 0u;
  const auto out_fused = run_speculative_sim(/*fuse_enabled=*/true, steps_fused,
                                             fused_chains_fused);

  // 100% bit-exact greedy parity in BOTH modes, and SPEC-4B fusion + masking strictly reduces steps!
  ASSERT_EQ(out_unfused, ref_emitted);
  ASSERT_EQ(out_fused, ref_emitted);
  ASSERT_EQ(fused_chains_unfused, 0u);
  ASSERT_TRUE(fused_chains_fused >= 1u);
  ASSERT_TRUE(steps_fused < steps_unfused);
}

ARCJET_TEST(v21_spec4b_crit1_multibyte_bpe_sampled_tool_call_guard_tv_zero) {
  using arcjet::server::BpeTokenizer;
  using arcjet::server::JsonKind;
  using arcjet::server::ToolCallGuard;
  using arcjet::server::ToolGrammarSpec;

  // CRIT-1 + MIN-4a regression test:
  // `ToolCallGuard::drafts_are_forced()` only proves that the next *byte sequence* is unique, NOT
  // that the BPE token ID segmentation is unique (e.g. `"\n"` vs `"\n<"`, or single-byte `'f'` vs
  // multi-byte `"function="`!). Sampled SPEC-4B verification MUST verify the entire chain `0..K`
  // uniformly against the target distribution (`auto_f = 0`) + `constrain_sampled_burst`, emitting
  // competing legal BPE tokenizations (`"\n"` vs `"\n<"`, and `'f'` vs `"function="`) at their
  // EXACT constrained target rates (`TV == 0.0`)!
  const BpeTokenizer bpe_tok = BpeTokenizer::create_qwen4_byte_fallback();
  constexpr uint32_t kTokToolOpen = 256u;
  constexpr uint32_t kTokToolClose = 257u;
  constexpr uint32_t kTokImEnd = 258u;
  constexpr uint32_t kTokNlLt = 259u;      // "\n<" (competes with single-byte '\n'!)
  constexpr uint32_t kTokFuncEq = 260u;    // "function=" (competes with single-byte 'f'!)
  constexpr uint32_t kToolVocab = 261u;

  std::vector<GuardVocab::Entry> entries(kToolVocab);
  for (uint32_t b = 0u; b < 256u; ++b) {
    entries[b].bytes = std::string(1u, static_cast<char>(b));
  }
  entries[kTokToolOpen] = {"<tool_call>", true};
  entries[kTokToolClose] = {"</tool_call>", true};
  entries[kTokImEnd] = {"<|im_end|>", true};
  entries[kTokNlLt] = {"\n<", false};
  entries[kTokFuncEq] = {"function=", false};

  GuardVocab::Tags tags{};
  tags.tool_open = kTokToolOpen;
  tags.tool_close = kTokToolClose;
  tags.im_end = kTokImEnd;
  const auto gvocab = GuardVocab::from_entries(std::move(entries), tags);

  auto spec = std::make_shared<ToolGrammarSpec>();
  {
    ToolGrammarSpec::Function f1;
    f1.name = "a_read";
    f1.params.push_back({"path", /*raw=*/true, JsonKind::String, /*required=*/true});
    f1.required_count = 1u;
    ToolGrammarSpec::Function f2;
    f2.name = "a_write";
    f2.params.push_back({"path", /*raw=*/true, JsonKind::String, /*required=*/true});
    f2.required_count = 1u;
    spec->functions = {f1, f2};
  }

  // Helper computing exact constrained target probability p_c = p * 1[allowed] + p(refused) * q
  // at `temperature = 1.0, top_p = 1.0, top_k = 0`:
  auto exact_constrained_probs = [](const std::vector<float>& row,
                                    const ToolCallGuard& g) -> std::vector<double> {
    const uint32_t V = static_cast<uint32_t>(row.size());
    float max_all = -1e30f;
    float max_ok = -1e30f;
    for (uint32_t v = 0u; v < V; ++v) {
      if (row[v] > max_all) max_all = row[v];
      if (g.allows(v) && row[v] > max_ok) max_ok = row[v];
    }
    std::vector<double> p(V, 0.0), q(V, 0.0);
    double z_all = 0.0, z_ok = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
      if (row[v] >= max_all - 45.0f) {
        p[v] = std::exp(static_cast<double>(row[v] - max_all));
        z_all += p[v];
      }
      if (g.allows(v) && row[v] >= max_ok - 45.0f) {
        q[v] = std::exp(static_cast<double>(row[v] - max_ok));
        z_ok += q[v];
      }
    }
    double p_refused = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
      p[v] /= z_all;
      if (z_ok > 0.0) q[v] /= z_ok;
      if (!g.allows(v)) p_refused += p[v];
    }
    std::vector<double> pc(V, 0.0);
    for (uint32_t v = 0u; v < V; ++v) {
      if (g.allows(v)) pc[v] = p[v] + p_refused * q[v];
    }
    return pc;
  };

  // Sub-test 1: `"\n"` vs `"\n<"` right after `<tool_call>` (`Phase::BodyLead`, both legal!):
  {
    ToolCallGuard base_g(gvocab, spec, &bpe_tok, false, false);
    base_g.accept(kTokToolOpen);
    ASSERT_TRUE(base_g.active());
    ASSERT_TRUE(base_g.allows(uint32_t('\n')));
    ASSERT_TRUE(base_g.allows(kTokNlLt));
    ASSERT_TRUE(!base_g.allows(kTokImEnd));

    constexpr uint32_t K = 3u;
    std::vector<float> rows((K + 1u) * kToolVocab, -30.0f);
    // Row 0 gives substantial mass to "\n", "\n<", ' ', and illegal `<|im_end|>`:
    rows[0u * kToolVocab + uint32_t('\n')] = 1.6f;
    rows[0u * kToolVocab + kTokNlLt] = 1.3f;
    rows[0u * kToolVocab + uint32_t(' ')] = 0.2f;
    rows[0u * kToolVocab + kTokImEnd] = 1.1f;  // illegal -> triggers exact masked redraw!
    for (uint32_t r = 1u; r <= K; ++r) {
      rows[r * kToolVocab + uint32_t('f')] = 2.0f;
      rows[r * kToolVocab + kTokFuncEq] = 1.5f;
    }

    const auto exact_pc0 =
        exact_constrained_probs(std::vector<float>(rows.begin(), rows.begin() + kToolVocab), base_g);
    ASSERT_TRUE(exact_pc0[uint32_t('\n')] > 0.30);
    ASSERT_TRUE(exact_pc0[kTokNlLt] > 0.20);

    // Build masked stochastic draft chain (proposes "\n" or "\n<" + fused follow-ups):
    xe::gemv::TokenSelectTopKOutput raw0{};
    raw0.header.count = 4u;
    raw0.candidates[0] = {0.45f, kTokImEnd};
    raw0.candidates[1] = {0.30f, uint32_t('\n')};
    raw0.candidates[2] = {0.20f, kTokNlLt};
    raw0.candidates[3] = {0.05f, uint32_t(' ')};

    std::vector<double> emp0(kToolVocab, 0.0);
    constexpr uint32_t kTrials = 20000u;
    for (uint32_t tr = 0u; tr < kTrials; ++tr) {
      ToolCallGuard g = base_g;
      uint32_t drafts[K] = {0u, uint32_t('<'), uint32_t('f')};
      xe::gemv::TokenSelectTopKOutput dprobs[K]{};
      ASSERT_TRUE(select_masked_sampled_draft_from_topk(
          raw0, kToolVocab, g, 0x11223344ULL, tr * 8u, 0x50u, drafts, 0u, dprobs[0],
          /*keep_existing_if_allowed=*/false));
      // Slots 1..2 point-mass continuations:
      drafts[1] = (drafts[0] == kTokNlLt) ? uint32_t('f') : uint32_t('<');
      drafts[2] = (drafts[0] == kTokNlLt) ? uint32_t('u') : uint32_t('f');
      for (uint32_t j = 1u; j < K; ++j) {
        dprobs[j].header.count = 1u;
        dprobs[j].candidates[0] = {1.0f, drafts[j]};
      }

      auto dec = verify_draft_stochastic_auto_topk_or_full(
          drafts, dprobs, K, /*target_topk_rows=*/nullptr, rows.data(), kToolVocab, 1.0f, 1.0f, 0u,
          0.0f, 0x99887766ULL, tr * 8u);
      (void)constrain_sampled_burst(
          dec.emitted_tokens, dec.accepted_count, kToolVocab, 1.0f, 1.0f, 0u, 0.0f, 0x99887766ULL,
          tr * 8u, g, [&](uint32_t r) { return rows.data() + static_cast<size_t>(r) * kToolVocab; });
      const uint32_t y0 = dec.emitted_tokens[0];
      ASSERT_TRUE(base_g.allows(y0));
      emp0[y0] += 1.0 / static_cast<double>(kTrials);
    }

    double tv0 = 0.0;
    for (uint32_t v = 0u; v < kToolVocab; ++v) tv0 += 0.5 * std::abs(emp0[v] - exact_pc0[v]);
    ASSERT_NEAR(emp0[uint32_t('\n')], exact_pc0[uint32_t('\n')], 0.015);
    ASSERT_NEAR(emp0[kTokNlLt], exact_pc0[kTokNlLt], 0.015);
    ASSERT_EQ(emp0[kTokImEnd], 0.0);
    ASSERT_TRUE(tv0 < 0.015);
  }

  // Sub-test 2 (CRIT-1 core): `drafts_are_forced() == true` state (`<tool_call>\n<`, forcing bytes
  // `"function=a_"`!). `fuse_forced_and_lookup_drafts` proposes forced point-mass single-byte `'f'`
  // (`dprobs[0] = {1.0f, 'f'}`), while target logits assign positive mass to BOTH single-byte `'f'`
  // AND multi-byte `kTokFuncEq` (`"function="`), plus illegal `kTokImEnd`! Uniform `0..K` verify +
  // `constrain_sampled_burst` MUST emit BOTH `'f'` and `"function="` at their exact `p_c` rates!
  {
    ToolCallGuard forced_g(gvocab, spec, &bpe_tok, false, false);
    forced_g.accept(kTokToolOpen);
    forced_g.accept(kTokNlLt);
    ASSERT_TRUE(forced_g.active());
    ASSERT_TRUE(forced_g.drafts_are_forced());
    ASSERT_TRUE(forced_g.allows(uint32_t('f')));
    ASSERT_TRUE(forced_g.allows(kTokFuncEq));

    PromptLookupProposer lookup;
    const std::vector<uint32_t> hist = {kTokToolOpen, kTokNlLt, uint32_t('f'), uint32_t('u'),
                                        uint32_t('n'), uint32_t('c')};
    uint32_t drafts[3]{};
    bool forced = false;
    uint32_t matched_n = 0u;
    uint32_t forced_only = 0u;
    const uint32_t det_k = fuse_forced_and_lookup_drafts(
        kTokNlLt, hist.data(), hist.size(), 3u, 3u, kToolVocab, &forced_g, &lookup, true, true,
        drafts, &forced, &matched_n, &forced_only);
    ASSERT_TRUE(forced);
    ASSERT_EQ(det_k, 3u);
    ASSERT_EQ(drafts[0], uint32_t('f'));

    xe::gemv::TokenSelectTopKOutput dprobs[3]{};
    for (uint32_t j = 0u; j < 3u; ++j) {
      dprobs[j].header.count = 1u;
      dprobs[j].candidates[0] = {1.0f, drafts[j]};
    }

    std::vector<float> rows(4u * kToolVocab, -30.0f);
    rows[0u * kToolVocab + uint32_t('f')] = 1.2f;
    rows[0u * kToolVocab + kTokFuncEq] = 1.5f;   // Alternative multi-byte BPE token for same bytes!
    rows[0u * kToolVocab + kTokImEnd] = 0.9f;    // Illegal token!
    for (uint32_t r = 1u; r <= 3u; ++r) {
      rows[r * kToolVocab + uint32_t('u')] = 2.0f;
      rows[r * kToolVocab + uint32_t('a')] = 2.0f;
    }

    const auto exact_pc =
        exact_constrained_probs(std::vector<float>(rows.begin(), rows.begin() + kToolVocab),
                                forced_g);
    ASSERT_TRUE(exact_pc[uint32_t('f')] > 0.35);
    ASSERT_TRUE(exact_pc[kTokFuncEq] > 0.45);

    std::vector<double> emp(kToolVocab, 0.0);
    constexpr uint32_t kTrials = 20000u;
    for (uint32_t tr = 0u; tr < kTrials; ++tr) {
      ToolCallGuard g = forced_g;
      auto dec = verify_draft_stochastic_auto_topk_or_full(
          drafts, dprobs, 3u, nullptr, rows.data(), kToolVocab, 1.0f, 1.0f, 0u, 0.0f,
          0x55667788ULL, tr * 8u);
      (void)constrain_sampled_burst(
          dec.emitted_tokens, dec.accepted_count, kToolVocab, 1.0f, 1.0f, 0u, 0.0f, 0x55667788ULL,
          tr * 8u, g, [&](uint32_t r) { return rows.data() + static_cast<size_t>(r) * kToolVocab; });
      const uint32_t y0 = dec.emitted_tokens[0];
      ASSERT_TRUE(forced_g.allows(y0));
      emp[y0] += 1.0 / static_cast<double>(kTrials);
    }

    double tv = 0.0;
    for (uint32_t v = 0u; v < kToolVocab; ++v) tv += 0.5 * std::abs(emp[v] - exact_pc[v]);
    ASSERT_NEAR(emp[uint32_t('f')], exact_pc[uint32_t('f')], 0.015);
    ASSERT_NEAR(emp[kTokFuncEq], exact_pc[kTokFuncEq], 0.015);
    ASSERT_EQ(emp[kTokImEnd], 0.0);
    ASSERT_TRUE(tv < 0.015);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
