// V05 item 5 (ADR-0010 section 3): the prompt-lookup drafter must never propose a media
// placeholder id, whatever path produced the draft (n-gram, wide copy block, branch, verified
// tail, prefix query). A draft is a contiguous continuation, so it is cut at the first
// placeholder. The tests drive the production PromptLookupProposer; no GPU.

#include "test_harness.h"
#include "ngram_cascade.h"
#include "prompt_lookup.h"
#include "vision_spans.h"

#include <cstdint>
#include <vector>

using arcjet::models::qwen4::DraftTreeProposal;
using arcjet::models::qwen4::GlobalSuffixCorpus;
using arcjet::models::qwen4::NgramCascade;
using arcjet::models::qwen4::NgramCascadeConfig;
using arcjet::models::qwen4::NgramProposal;
using arcjet::models::qwen4::PromptLookupConfig;
using arcjet::models::qwen4::PromptLookupProposer;
using arcjet::models::qwen4::SuffixBranchProposal;
using arcjet::vision::is_media_placeholder_id;
using arcjet::vision::kImageTokenId;
using arcjet::vision::kVideoTokenId;

namespace {

PromptLookupConfig cfg4() {
  PromptLookupConfig c{};
  c.enabled = true;
  c.min_ngram = 4u;
  c.max_ngram = 4u;
  c.min_draft = 1u;
  c.agspec_shadow = false;  // primary ring only
  c.use_global_corpus = false;
  return c;
}

/// Region R1 = [5, 9, 9, 50, 51, 1, 2, 3, 4] + `continuation`, then the current tail
/// [8, 9, 9, 50, 51, 1, 2, 3]: a query at cur_token 4 anchors on R1 with extension 8.
std::vector<uint32_t> history_with(const std::vector<uint32_t>& continuation) {
  std::vector<uint32_t> h = {5u, 9u, 9u, 50u, 51u, 1u, 2u, 3u, 4u};
  for (uint32_t t : continuation) h.push_back(t);
  for (uint32_t t : {8u, 9u, 9u, 50u, 51u, 1u, 2u, 3u}) h.push_back(t);
  return h;
}

bool any_placeholder(const uint32_t* toks, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (is_media_placeholder_id(toks[i])) return true;
  }
  return false;
}

/// Length of the draft a correct proposer may return: cut at the first placeholder.
uint32_t clipped_len(const std::vector<uint32_t>& continuation) {
  for (size_t i = 0; i < continuation.size(); ++i) {
    if (is_media_placeholder_id(continuation[i])) return static_cast<uint32_t>(i);
  }
  return static_cast<uint32_t>(continuation.size());
}

}  // namespace

ARCJET_TEST(lookup_control_text_continuation_is_still_proposed) {
  // Guards the tests below against a vacuous pass: with no placeholder in the continuation the
  // same history yields a real draft.
  PromptLookupProposer p(cfg4());
  std::vector<uint32_t> cont;
  for (uint32_t i = 101u; i <= 140u; ++i) cont.push_back(i);
  const std::vector<uint32_t> h = history_with(cont);
  p.feed_tokens(h.data(), h.size());

  uint32_t out[32] = {};
  uint32_t n = 0u;
  const uint32_t got = p.propose(4u, 32u, out, &n);
  ASSERT_TRUE(got > 0u);
  ASSERT_EQ(out[0], 101u);
  ASSERT_TRUE(!any_placeholder(out, got));

  uint32_t ext = 0u;
  const uint32_t got_long = p.propose_long(4u, 32u, out, &ext, &n);
  ASSERT_TRUE(got_long > 0u);
  ASSERT_EQ(out[0], 101u);
}

ARCJET_TEST(lookup_never_proposes_a_placeholder_at_the_head_of_a_draft) {
  PromptLookupProposer p(cfg4());
  std::vector<uint32_t> cont = {kImageTokenId, kImageTokenId, kImageTokenId, kVideoTokenId};
  for (uint32_t i = 101u; i <= 140u; ++i) cont.push_back(i);
  const std::vector<uint32_t> h = history_with(cont);
  p.feed_tokens(h.data(), h.size());

  uint32_t out[32] = {};
  uint32_t n = 0u;
  uint32_t ext = 0u;
  ASSERT_EQ(p.propose(4u, 32u, out, &n), 0u);
  ASSERT_EQ(p.propose_long(4u, 32u, out, &ext, &n), 0u);
  const SuffixBranchProposal br = p.propose_branch(4u, 8u);
  ASSERT_EQ(br.len, 0u);
  ASSERT_TRUE(!any_placeholder(br.tokens.data(), br.tokens.size()));
}

ARCJET_TEST(lookup_cuts_a_draft_at_the_first_placeholder) {
  PromptLookupProposer p(cfg4());
  std::vector<uint32_t> cont = {101u, 102u, 103u, kImageTokenId, kImageTokenId, 104u, 105u, 106u};
  for (uint32_t i = 107u; i <= 140u; ++i) cont.push_back(i);
  const uint32_t expect = clipped_len(cont);
  ASSERT_EQ(expect, 3u);
  const std::vector<uint32_t> h = history_with(cont);
  p.feed_tokens(h.data(), h.size());

  uint32_t out[32] = {};
  uint32_t n = 0u;
  uint32_t ext = 0u;
  const uint32_t got = p.propose(4u, 32u, out, &n);
  ASSERT_EQ(got, expect);
  ASSERT_EQ(out[0], 101u);
  ASSERT_EQ(out[1], 102u);
  ASSERT_EQ(out[2], 103u);
  ASSERT_TRUE(!any_placeholder(out, got));

  const uint32_t got_long = p.propose_long(4u, 32u, out, &ext, &n);
  ASSERT_EQ(got_long, expect);
  ASSERT_TRUE(!any_placeholder(out, got_long));

  const SuffixBranchProposal br = p.propose_branch(4u, 8u);
  ASSERT_TRUE(br.len <= expect);
  ASSERT_TRUE(!any_placeholder(br.tokens.data(), br.len));
}

ARCJET_TEST(lookup_verified_tail_never_proposes_a_placeholder) {
  PromptLookupProposer p(cfg4());
  const std::vector<uint32_t> h = {5u, 9u, 9u, 50u, 51u, 1u, 2u, 3u, 4u};
  p.feed_tokens(h.data(), h.size());
  // [head, c0, c1, placeholder, c2, c3]: the verified phrase continues past a placeholder.
  const std::vector<uint32_t> tail = {4u, 101u, 102u, kVideoTokenId, 103u, 104u};
  p.record_verified_tail(tail.data(), static_cast<uint32_t>(tail.size()));

  uint32_t out[32] = {};
  uint32_t n = 0u;
  const uint32_t got = p.propose(4u, 8u, out, &n);
  ASSERT_EQ(got, 2u);
  ASSERT_EQ(out[0], 101u);
  ASSERT_EQ(out[1], 102u);
  ASSERT_TRUE(!any_placeholder(out, got));
}

ARCJET_TEST(lookup_prefix_query_never_proposes_a_placeholder) {
  PromptLookupProposer p(cfg4());
  std::vector<uint32_t> h = {7001u, 7002u, 7003u, 7004u, 7005u, 7006u, 7007u, 7008u};
  h.push_back(kImageTokenId);
  h.push_back(kImageTokenId);
  h.push_back(8001u);
  h.push_back(8002u);
  h.push_back(8003u);
  p.feed_tokens(h.data(), h.size());

  uint32_t out[32] = {};
  uint32_t match_len = 0u;
  const uint32_t got = p.propose(h.data(), 8u, out, &match_len, 24u);
  ASSERT_EQ(got, 0u);
}

ARCJET_TEST(lookup_placeholder_prefix_never_shadows_valid_text_match) {
  // Occurrence 1 (earlier): [50, 51, 1, 2, 3, 4] followed by valid text [201..216].
  // Occurrence 2 (more recent, larger raw trailing span): [50, 51, 1, 2, 3, 4] followed by 200
  // image placeholders. Occurrence 2 must never win candidate selection and hide occurrence 1.
  PromptLookupProposer p(cfg4());
  std::vector<uint32_t> h = {90u, 91u, 50u, 51u, 1u, 2u, 3u, 4u};
  for (uint32_t t = 201u; t <= 216u; ++t) h.push_back(t);
  for (uint32_t t : {92u, 93u, 50u, 51u, 1u, 2u, 3u, 4u}) h.push_back(t);
  for (uint32_t i = 0u; i < 200u; ++i) h.push_back(kImageTokenId);
  for (uint32_t t : {94u, 95u, 50u, 51u, 1u, 2u, 3u}) h.push_back(t);
  p.feed_tokens(h.data(), h.size());

  uint32_t out[32] = {};
  uint32_t matched_n = 0u;
  uint32_t ext = 0u;
  const uint32_t got = p.propose(4u, 8u, out, &matched_n);
  ASSERT_TRUE(got >= 4u);
  ASSERT_EQ(out[0], 201u);
  ASSERT_EQ(out[1], 202u);
  ASSERT_TRUE(!any_placeholder(out, got));

  const uint32_t got_long = p.propose_long(4u, 16u, out, &ext, &matched_n);
  ASSERT_TRUE(got_long >= 4u);
  ASSERT_EQ(out[0], 201u);
  ASSERT_EQ(out[1], 202u);
  ASSERT_TRUE(!any_placeholder(out, got_long));

  const SuffixBranchProposal br = p.propose_branch(4u, 8u);
  ASSERT_TRUE(br.len >= 4u);
  ASSERT_EQ(br.tokens[0], 201u);
  ASSERT_TRUE(!any_placeholder(br.tokens.data(), br.len));
}

ARCJET_TEST(lookup_global_corpus_fences_placeholders_and_keeps_text) {
  GlobalSuffixCorpus::instance().clear();
  std::vector<uint32_t> pic_prompt;
  for (uint32_t t = 701u; t <= 712u; ++t) pic_prompt.push_back(t);
  for (uint32_t i = 0u; i < 2040u; ++i) pic_prompt.push_back(kImageTokenId);
  for (uint32_t t = 801u; t <= 824u; ++t) pic_prompt.push_back(t);
  GlobalSuffixCorpus::instance().publish(pic_prompt.data(), pic_prompt.size());

  PromptLookupConfig c = cfg4();
  c.use_global_corpus = true;
  PromptLookupProposer p(c);
  // Query ending right before the published image: must not match across/into placeholders.
  const std::vector<uint32_t> q_before_img = {705u, 706u, 707u, 708u, 709u, 710u, 711u};
  p.feed_tokens(q_before_img.data(), q_before_img.size());
  uint32_t out[32] = {};
  uint32_t ext = 0u;
  uint32_t mn = 0u;
  ASSERT_EQ(p.propose_long(712u, 16u, out, &ext, &mn), 0u);

  // Query of repeated placeholders must never match in the global corpus either.
  PromptLookupProposer p2(c);
  const std::vector<uint32_t> q_ph(8u, kImageTokenId);
  p2.feed_tokens(q_ph.data(), q_ph.size());
  ASSERT_EQ(p2.propose_long(kImageTokenId, 16u, out, &ext, &mn), 0u);

  // Valid text after the image in the published prompt must still be shared cleanly.
  PromptLookupProposer p3(c);
  const std::vector<uint32_t> q_after_img = {801u, 802u, 803u, 804u, 805u, 806u, 807u};
  p3.feed_tokens(q_after_img.data(), q_after_img.size());
  const uint32_t got = p3.propose_long(808u, 12u, out, &ext, &mn);
  ASSERT_TRUE(got >= 4u);
  ASSERT_EQ(out[0], 809u);
  ASSERT_EQ(out[1], 810u);
  ASSERT_TRUE(!any_placeholder(out, got));
  GlobalSuffixCorpus::instance().clear();
}

ARCJET_TEST(ngram_cascade_never_proposes_placeholders_and_keeps_valid_text) {
  NgramCascadeConfig cfg{};
  cfg.enabled = true;
  cfg.stage0_min_match = 4u;
  cfg.stage0_min_draft = 2u;
  cfg.stage15_min_match = 4u;
  cfg.stage15_min_ng_len = 2u;
  cfg.stage3_min_match = 3u;
  cfg.stage3_min_graft = 2u;

  NgramCascade nc(cfg);
  std::vector<uint32_t> hist = {100u, 101u, 10u, 11u, 12u, 13u, 14u, 15u,
                                301u, 302u, 303u, 304u, 305u, 306u, 307u, 308u};
  for (uint32_t i = 0u; i < 2040u; ++i) hist.push_back(kImageTokenId);
  for (uint32_t i = 0u; i < 16u; ++i) hist.push_back(kVideoTokenId);
  // More recent occurrence of [10..15] immediately followed by image placeholders.
  for (uint32_t t : {200u, 201u, 10u, 11u, 12u, 13u, 14u, 15u}) hist.push_back(t);
  for (uint32_t i = 0u; i < 16u; ++i) hist.push_back(kImageTokenId);

  // 1. Tail of placeholders must NEVER trigger Stage 0.
  nc.sync_history(hist.data(), hist.size());
  const NgramProposal ph_prop = nc.propose_stage0(8u);
  ASSERT_EQ(ph_prop.len, 0u);
  ASSERT_TRUE(!any_placeholder(ph_prop.tokens.data(), ph_prop.len));

  // 2. Tail matching [10..15] must find valid continuation [301..308], never placeholders.
  std::vector<uint32_t> hist_text = hist;
  for (uint32_t t : {400u, 401u, 10u, 11u, 12u, 13u, 14u, 15u}) hist_text.push_back(t);
  nc.sync_history(hist_text.data(), hist_text.size());
  const NgramProposal txt_prop = nc.propose_stage0(8u);
  ASSERT_TRUE(txt_prop.len >= 4u);
  ASSERT_EQ(txt_prop.tokens[0], 301u);
  ASSERT_EQ(txt_prop.tokens[1], 302u);
  ASSERT_TRUE(!any_placeholder(txt_prop.tokens.data(), txt_prop.len));

  // 3. Stage 1.5 with placeholder mtp_token must refuse; with valid mtp_token=15 must propose.
  std::vector<uint32_t> hist_s15 = hist;
  for (uint32_t t : {400u, 401u, 10u, 11u, 12u, 13u, 14u}) hist_s15.push_back(t);
  nc.sync_history(hist_s15.data(), hist_s15.size());
  const NgramProposal bad_s15 = nc.propose_stage15(kImageTokenId, 0.99f, 8u);
  ASSERT_EQ(bad_s15.len, 0u);
  const NgramProposal ok_s15 = nc.propose_stage15(15u, 0.99f, 8u);
  ASSERT_TRUE(ok_s15.len >= 3u);
  ASSERT_EQ(ok_s15.tokens[0], 15u);
  ASSERT_EQ(ok_s15.tokens[1], 301u);
  ASSERT_TRUE(!any_placeholder(ok_s15.tokens.data(), ok_s15.len));

  // 4. Stage 3 leaf graft must never graft a placeholder, and must graft valid text [301..].
  {
    std::vector<uint32_t> hist_before_img = {500u, 501u, 502u, 503u, 504u,
                                             kImageTokenId, kImageTokenId, kImageTokenId,
                                             600u, 601u, 500u, 501u};
    nc.sync_history(hist_before_img.data(), hist_before_img.size());
    DraftTreeProposal tree{};
    tree.active_b = 4u;
    tree.tokens = {501u, 502u, 503u, 504u};
    tree.parent = {-1, 0, 1, 2};
    tree.depth = {0u, 1u, 2u, 3u};
    tree.num_children = {1u, 1u, 1u, 0u};
    tree.node_reach = {1.0f, 0.95f, 0.92f, 0.90f};
    const uint32_t grafted = nc.graft_tree_leaf(tree, 12u);
    ASSERT_EQ(grafted, 0u);
    ASSERT_TRUE(!any_placeholder(tree.tokens.data(), tree.active_b));
  }
  {
    nc.sync_history(hist_s15.data(), hist_s15.size());
    DraftTreeProposal tree{};
    tree.active_b = 2u;
    tree.tokens = {14u, 15u};
    tree.parent = {-1, 0};
    tree.depth = {0u, 1u};
    tree.num_children = {1u, 0u};
    tree.node_reach = {1.0f, 0.95f};
    const uint32_t grafted = nc.graft_tree_leaf(tree, 12u);
    ASSERT_TRUE(grafted >= 2u);
    ASSERT_EQ(tree.tokens[2], 301u);
    ASSERT_EQ(tree.tokens[3], 302u);
    ASSERT_TRUE(!any_placeholder(tree.tokens.data(), tree.active_b));
  }
}

int main(int argc, char** argv) { return ::arcjet_test::run_all(argc, argv); }
