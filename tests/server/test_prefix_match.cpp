// Ticket 24: unit tests for the next-turn prefix-match classifier (why a shared prefix ended).
#include "prefix_match.h"
#include "test_harness.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

using arcjet::server::MatchEnd;
using arcjet::server::match_end_name;
using arcjet::server::PrefixMatch;
using arcjet::server::PrefixMatchTotals;
using arcjet::server::PrefixMatchTracker;
using arcjet::server::PrefixMatchVocab;

namespace {

// Synthetic vocabulary: ids 10.. are lower-case letters; 50..54 are multi-letter tokens that let a
// test spell the same text with different ids.
constexpr uint32_t kStart = 1, kEnd = 2, kThinkClose = 3, kThinkOpen = 4, kUser = 5, kAssistant = 6,
                   kSystem = 7;
constexpr uint32_t kFoo = 51, kF = 54, kO = 53;

uint32_t L(char c) { return 10u + static_cast<uint32_t>(c - 'a'); }

PrefixMatchVocab make_vocab() {
  PrefixMatchVocab v;
  v.im_start = kStart;
  v.im_end = kEnd;
  v.think_close = kThinkClose;
  v.user_role = {kUser};
  v.token_bytes = [](uint32_t id) -> std::string {
    static const std::map<uint32_t, std::string> special = {
        {kStart, "<|im_start|>"}, {kEnd, "<|im_end|>"}, {kThinkClose, "</think>"},
        {kThinkOpen, "<think>"},  {kUser, "user"},      {kAssistant, "assistant"},
        {kSystem, "system"},      {kFoo, "foo"},        {kF, "f"},
        {kO, "o"},
    };
    auto it = special.find(id);
    if (it != special.end()) return it->second;
    if (id >= 10u && id < 36u) return std::string(1, static_cast<char>('a' + (id - 10u)));
    return "?";
  };
  return v;
}

std::vector<uint32_t> word(const std::string& s) {
  std::vector<uint32_t> out;
  for (char c : s) out.push_back(L(c));
  return out;
}

void append(std::vector<uint32_t>& dst, const std::vector<uint32_t>& src) {
  dst.insert(dst.end(), src.begin(), src.end());
}

// <|im_start|>system \n <sys> <|im_end|> <|im_start|>user <u> <|im_end|> <|im_start|>assistant <think>
std::vector<uint32_t> make_prompt(const std::string& sys, const std::string& user) {
  std::vector<uint32_t> p = {kStart, kSystem};
  append(p, word(sys));
  p.push_back(kEnd);
  p.push_back(kStart);
  p.push_back(kUser);
  append(p, word(user));
  p.push_back(kEnd);
  p.push_back(kStart);
  p.push_back(kAssistant);
  p.push_back(kThinkOpen);
  return p;
}

const std::string kSys = "youareanassistantwithtools";  // > kMinMatchTokens on its own

}  // namespace

ARCJET_TEST(first_request_has_no_history) {
  PrefixMatchTracker t(make_vocab());
  auto m = t.classify(make_prompt(kSys, "hello"));
  ASSERT_EQ(m.reason, MatchEnd::NoHistory);
  ASSERT_EQ(std::string(match_end_name(m.reason)), std::string("no_history"));
  ASSERT_EQ(m.matched_tokens, uint32_t(0));
}

ARCJET_TEST(next_turn_that_resends_everything_is_reused_all) {
  PrefixMatchTracker t(make_vocab());
  auto p1 = make_prompt(kSys, "hello");
  auto g1 = word("reasoning");
  g1.push_back(kThinkClose);
  append(g1, word("answer"));
  g1.push_back(kEnd);
  t.record(p1, g1);

  // Next turn: P1 + G1 + "\n" + new user turn.
  auto p2 = p1;
  append(p2, g1);
  append(p2, word("x"));
  append(p2, {kStart, kUser});
  append(p2, word("again"));
  auto m = t.classify(p2);
  ASSERT_EQ(m.reason, MatchEnd::ReusedAll);
  ASSERT_EQ(m.matched_tokens, uint32_t(p1.size() + g1.size()));
  ASSERT_EQ(m.previous_prompt_tokens, uint32_t(p1.size()));
  ASSERT_EQ(m.previous_generated_tokens, uint32_t(g1.size()));
  ASSERT_TRUE(!m.in_system_prefix);
}

// Ticket 31: after a model swap the engine's cached prefix is gone; the server clears the tracker so
// the telemetry never explains a cache miss with a match that cannot exist any more.
ARCJET_TEST(clear_forgets_every_lineage) {
  PrefixMatchTracker t(make_vocab());
  auto p1 = make_prompt(kSys, "hello");
  t.record(p1, word("abc"));
  ASSERT_EQ(t.lineage_count(), size_t(1));
  ASSERT_EQ(t.classify(p1).reason, MatchEnd::IdenticalPrompt);
  t.clear();
  ASSERT_EQ(t.lineage_count(), size_t(0));
  ASSERT_EQ(t.classify(p1).reason, MatchEnd::NoHistory);
  t.record(p1, word("abc"));  // usable again afterwards
  ASSERT_EQ(t.classify(p1).reason, MatchEnd::IdenticalPrompt);
}

ARCJET_TEST(identical_prompt_is_a_retry) {
  PrefixMatchTracker t(make_vocab());
  auto p1 = make_prompt(kSys, "hello");
  t.record(p1, word("abc"));
  ASSERT_EQ(t.classify(p1).reason, MatchEnd::IdenticalPrompt);
}

ARCJET_TEST(client_that_drops_the_reasoning_text_is_thinking_stripped) {
  PrefixMatchTracker t(make_vocab());
  auto p1 = make_prompt(kSys, "hello");  // ends with <think>
  auto g1 = word("reasoning");
  g1.push_back(kThinkClose);
  append(g1, word("answer"));
  g1.push_back(kEnd);
  t.record(p1, g1);

  auto p2 = p1;                    // ...<think>
  p2.push_back(kThinkClose);       // client re-sent "<think></think>answer" without the reasoning
  append(p2, word("answer"));
  p2.push_back(kEnd);
  append(p2, {kStart, kUser});
  append(p2, word("again"));
  auto m = t.classify(p2);
  ASSERT_EQ(m.reason, MatchEnd::ThinkingStripped);
  ASSERT_EQ(m.matched_tokens, uint32_t(p1.size()));  // matched exactly the previous prompt
}

ARCJET_TEST(same_text_with_other_token_ids_is_retokenized) {
  PrefixMatchTracker t(make_vocab());
  auto p1 = make_prompt(kSys, "hello");
  std::vector<uint32_t> g1 = {kF, kO, kO, L('x'), kEnd};  // "f" "o" "o" "x"
  t.record(p1, g1);

  auto p2 = p1;
  append(p2, {kFoo, L('x'), kEnd});                       // "foo" "x": same bytes, different ids
  append(p2, {kStart, kUser});
  append(p2, word("next"));
  ASSERT_EQ(t.classify(p2).reason, MatchEnd::Retokenized);
}

ARCJET_TEST(different_text_in_the_generated_region_is_render_drift) {
  PrefixMatchTracker t(make_vocab());
  auto p1 = make_prompt(kSys, "hello");
  std::vector<uint32_t> g1 = {kF, kO, kO, L('x'), kEnd};
  t.record(p1, g1);

  auto p2 = p1;
  append(p2, {kF, kO, L('p'), L('x'), kEnd});  // "fop..." vs "foo...": the re-render changed the text
  append(p2, {kStart, kUser});
  append(p2, word("next"));
  auto m = t.classify(p2);
  ASSERT_EQ(m.reason, MatchEnd::RenderDrift);
  ASSERT_EQ(m.matched_tokens, uint32_t(p1.size() + 2));
}

ARCJET_TEST(text_that_diverges_inside_a_resplit_token_is_drift_not_retokenization) {
  PrefixMatchTracker t(make_vocab());
  auto p1 = make_prompt(kSys, "hello");
  t.record(p1, {kFoo, L('x'), kEnd});  // "foo" "x"

  auto p2 = p1;
  append(p2, {kF, kO, L('p'), L('x'), kEnd});  // "f" "o" "p" "x": first two bytes agree, then text differs
  append(p2, {kStart, kUser});
  append(p2, word("next"));
  ASSERT_EQ(t.classify(p2).reason, MatchEnd::RenderDrift);
}

ARCJET_TEST(divergence_inside_the_earlier_prompt_is_edited_or_system_changed) {
  PrefixMatchTracker t(make_vocab());
  auto p1 = make_prompt(kSys, "hello world");
  t.record(p1, word("ok"));

  // History edited after the first user turn started.
  auto edited = make_prompt(kSys, "hello there");
  auto m = t.classify(edited);
  ASSERT_EQ(m.reason, MatchEnd::Edited);
  ASSERT_TRUE(!m.in_system_prefix);

  // System prompt differs but shares a long prefix (e.g. a new session with another attribution line).
  auto other_sys = make_prompt(kSys + "extra", "hello world");
  auto s = t.classify(other_sys);
  ASSERT_EQ(s.reason, MatchEnd::SystemChanged);
  ASSERT_TRUE(s.in_system_prefix);

  // New prompt is a strict prefix of the old one (history truncated).
  std::vector<uint32_t> shorter(p1.begin(), p1.begin() + 30);
  ASSERT_EQ(t.classify(shorter).reason, MatchEnd::Edited);

  // Unrelated prompt sharing only a couple of tokens.
  std::vector<uint32_t> unrelated = {kStart, kSystem, L('z'), L('z'), kEnd};
  ASSERT_EQ(t.classify(unrelated).reason, MatchEnd::NoHistory);
}

ARCJET_TEST(an_interleaved_side_request_does_not_hide_the_main_conversation) {
  PrefixMatchTracker t(make_vocab());
  auto main1 = make_prompt(kSys, "mainconversationfirstquestion");
  auto g1 = word("answer");
  g1.push_back(kEnd);
  t.record(main1, g1);
  t.record(make_prompt("titlegeneratorsystemprompt", "summarise"), word("t"));  // side request
  ASSERT_EQ(t.lineage_count(), size_t(2));

  auto main2 = main1;
  append(main2, g1);
  append(main2, word("x"));
  auto m = t.classify(main2);
  ASSERT_EQ(m.reason, MatchEnd::ReusedAll);  // found among the remembered lineages
  t.record(main2, word("more"));
  ASSERT_EQ(t.lineage_count(), size_t(2));   // the conversation replaced its own lineage
}

ARCJET_TEST(lineage_memory_is_capped_and_totals_accumulate) {
  PrefixMatchTracker t(make_vocab(), 4);
  for (char c = 'a'; c < 'a' + 7; ++c) {
    t.record(make_prompt(std::string(20, c), "q"), word("r"));
  }
  ASSERT_EQ(t.lineage_count(), size_t(4));

  PrefixMatchTotals totals;
  PrefixMatch a;
  a.reason = MatchEnd::ReusedAll;
  a.prompt_tokens = 100;
  a.matched_tokens = 90;
  PrefixMatch b;
  b.reason = MatchEnd::NoHistory;
  b.prompt_tokens = 50;
  totals.add(a, 80);
  totals.add(b, 0);
  ASSERT_EQ(totals.requests, uint64_t(2));
  ASSERT_EQ(totals.prompt_tokens, uint64_t(150));
  ASSERT_EQ(totals.matched_tokens, uint64_t(90));
  ASSERT_EQ(totals.cached_tokens, uint64_t(80));
  ASSERT_EQ(totals.reasons[static_cast<size_t>(MatchEnd::ReusedAll)], uint64_t(1));
  ASSERT_EQ(totals.reasons[static_cast<size_t>(MatchEnd::NoHistory)], uint64_t(1));
  ASSERT_EQ(totals.last.reason, MatchEnd::NoHistory);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
