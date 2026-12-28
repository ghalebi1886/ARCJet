// v17 Ticket 03 (C1 + C2/C5 + C4): host unit tests for prefix-delta prompt-lookup ingestion,
// the measured-row-cost adaptive-K / long-context / multi-agent depth policy, and non-mutating
// grammar-forced burst extraction. CPU only: no GPU, no I/O, no NAS.
//
// The transcript used here is a synthetic 120K-token multi-turn agent edit session (verbatim block
// copies, edited copies, unified-diff hunks, escaped JSON tool payloads). It is a *shape* model, not
// a measurement: the hit-rate numbers it prints are properties of this generator, and the only
// claim the tests make is a before/after comparison on the same transcript.
#include "test_harness.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "constrained_select.h"
#include "prompt_lookup.h"
#include "v17_spec_policy.h"

using arcjet::TokenConstraint;
using arcjet::models::qwen4::PromptIngestStats;
using arcjet::models::qwen4::PromptLookupConfig;
using arcjet::models::qwen4::PromptLookupProposer;

// ---------------------------------------------------------------------------------------------
// Allocation counter (zero steady-state heap allocation guard, CODING_STANDARDS.md 1.1 / 1.5).
// ---------------------------------------------------------------------------------------------
namespace {
std::atomic<bool> g_track_allocs{false};
std::atomic<uint64_t> g_alloc_count{0};
}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_TEST_ALLOC_NOINLINE __attribute__((noinline))
#else
#define ARCJET_TEST_ALLOC_NOINLINE
#endif

ARCJET_TEST_ALLOC_NOINLINE void* operator new(std::size_t n) {
  if (g_track_allocs.load(std::memory_order_relaxed)) {
    g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
  }
  void* p = std::malloc(n != 0u ? n : 1u);
  if (p == nullptr) throw std::bad_alloc();
  return p;
}
ARCJET_TEST_ALLOC_NOINLINE void* operator new[](std::size_t n) { return ::operator new(n); }
ARCJET_TEST_ALLOC_NOINLINE void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
  if (g_track_allocs.load(std::memory_order_relaxed)) {
    g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
  }
  return std::malloc(n != 0u ? n : 1u);
}
ARCJET_TEST_ALLOC_NOINLINE void* operator new[](std::size_t n, const std::nothrow_t& nt) noexcept {
  return ::operator new(n, nt);
}
ARCJET_TEST_ALLOC_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_TEST_ALLOC_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
ARCJET_TEST_ALLOC_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
ARCJET_TEST_ALLOC_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

// ---------------------------------------------------------------------------------------------
// Toy invertible tokenizer: word ids 1..kNumWords plus single-character ids kCharBase + c.
// Decoding a token span reproduces the exact text, which is what the AgSpec shadow path needs.
// ---------------------------------------------------------------------------------------------
constexpr uint32_t kNumWords = 512u;
constexpr uint32_t kCharBase = 4096u;

uint64_t splitmix(uint64_t& s) noexcept {
  s += 0x9e3779b97f4a7c15ULL;
  uint64_t z = s;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

struct ToyVocab {
  std::vector<std::string> pieces;  // index = token id
  std::unordered_map<std::string, uint32_t> word_ids;

  ToyVocab() {
    pieces.resize(kCharBase + 256u);
    uint64_t seed = 0x5eed1234ULL;
    for (uint32_t i = 0u; i < kNumWords; ++i) {
      const uint32_t len = 3u + static_cast<uint32_t>(splitmix(seed) % 7u);
      std::string w;
      w.reserve(len);
      for (uint32_t j = 0u; j < len; ++j) {
        w.push_back(static_cast<char>('a' + static_cast<int>(splitmix(seed) % 26u)));
      }
      const uint32_t id = i + 1u;
      pieces[id] = w;
      word_ids.emplace(w, id);
    }
    for (uint32_t c = 0u; c < 256u; ++c) {
      pieces[kCharBase + c] = std::string(1, static_cast<char>(c));
    }
  }

  const std::string& piece(uint32_t id) const { return pieces[id]; }

  void encode(std::string_view text, std::vector<uint32_t>* out) const {
    out->clear();
    size_t i = 0u;
    while (i < text.size()) {
      uint32_t hit = 0u;
      const size_t max_len = (text.size() - i) < 9u ? (text.size() - i) : 9u;
      for (size_t len = max_len; len >= 3u; --len) {
        const auto it = word_ids.find(std::string(text.substr(i, len)));
        if (it != word_ids.end()) {
          hit = it->second;
          i += len;
          break;
        }
      }
      if (hit != 0u) {
        out->push_back(hit);
        continue;
      }
      out->push_back(kCharBase + static_cast<uint32_t>(static_cast<unsigned char>(text[i])));
      ++i;
    }
  }
};

const ToyVocab& vocab() {
  static const ToyVocab v;
  return v;
}

std::vector<uint32_t> encode_text(std::string_view text) {
  std::vector<uint32_t> out;
  vocab().encode(text, &out);
  return out;
}

// ---------------------------------------------------------------------------------------------
// Synthetic multi-turn agent edit transcript.
// ---------------------------------------------------------------------------------------------
struct Transcript {
  std::vector<uint32_t> tokens;                    // whole conversation, turn after turn
  std::vector<size_t> turn_prompt_end;              // tokens[..] = prompt of turn i
  std::vector<std::pair<size_t, size_t>> gen_span;  // assistant response span of turn i
};

struct TranscriptBuilder {
  std::vector<std::string> blocks;  // raw file blocks
  std::vector<std::string> payloads;

  TranscriptBuilder() {
    uint64_t seed = 0xabc0ffeeULL;
    for (uint32_t b = 0u; b < 40u; ++b) {
      const uint32_t lines = 24u + static_cast<uint32_t>(splitmix(seed) % 24u);
      std::string text;
      for (uint32_t l = 0u; l < lines; ++l) {
        const uint32_t words = 4u + static_cast<uint32_t>(splitmix(seed) % 7u);
        for (uint32_t w = 0u; w < words; ++w) {
          const uint32_t id = 1u + static_cast<uint32_t>(splitmix(seed) % kNumWords);
          text += vocab().piece(id);
          text.push_back(' ');
        }
        text += "= ";
        text += vocab().piece(1u + static_cast<uint32_t>(splitmix(seed) % kNumWords));
        text += "();\n";
      }
      blocks.push_back(std::move(text));
    }
    for (uint32_t p = 0u; p < 24u; ++p) {
      std::string text = "{\"name\":\"tool_";
      text += std::to_string(p);
      text += "\",\"arguments\":{\"path\":\"/src/file_";
      text += std::to_string(p);
      text += ".cpp\",\"limit\":";
      text += std::to_string(10u + p);
      text += ",\"mode\":\"strict\"}}";
      payloads.push_back(std::move(text));
    }
  }

  static std::string edited(const std::string& block, uint64_t& seed) {
    std::string out = block;
    for (int e = 0; e < 2; ++e) {
      const size_t pos = static_cast<size_t>(splitmix(seed) % out.size());
      size_t end = out.find(' ', pos);
      if (end == std::string::npos) end = out.size();
      const uint32_t id = 1u + static_cast<uint32_t>(splitmix(seed) % kNumWords);
      out.replace(pos, end - pos, vocab().piece(id));
    }
    return out;
  }

  static std::string diff_plus(const std::string& block) {
    std::string out;
    size_t pos = 0u;
    while (pos < block.size()) {
      const size_t nl = block.find('\n', pos);
      out.push_back('+');
      if (nl == std::string::npos) {
        out.append(block.substr(pos));
        break;
      }
      out.append(block.substr(pos, nl - pos + 1u));
      pos = nl + 1u;
    }
    return out;
  }

  static std::string json_escaped(const std::string& raw) {
    std::string out;
    for (const char c : raw) {
      if (c == '"' || c == '\\') out.push_back('\\');
      out.push_back(c);
    }
    return out;
  }
};

Transcript build_transcript(size_t target_tokens) {
  TranscriptBuilder tb;
  Transcript t;
  uint64_t seed = 0x1234abcdULL;
  uint32_t turn = 0u;
  std::vector<uint32_t> emitted_blocks;
  while (t.tokens.size() < target_tokens) {
    // User turn: a short instruction referencing a file.
    std::string user = "user: update file ";
    const uint32_t block_id = static_cast<uint32_t>(splitmix(seed) % tb.blocks.size());
    user += std::to_string(block_id);
    user += "\nassistant:\n";

    std::string answer;
    const uint32_t kind = turn % 4u;
    if (kind == 0u || emitted_blocks.size() < 4u) {
      answer = tb.blocks[block_id];  // verbatim copy
      emitted_blocks.push_back(block_id);
    } else if (kind == 1u) {
      answer = TranscriptBuilder::edited(tb.blocks[block_id], seed);  // 2-token edit
      emitted_blocks.push_back(block_id);
    } else if (kind == 2u) {
      // Unified-diff hunk of a block that already appeared raw in the prompt.
      const uint32_t prior = emitted_blocks[static_cast<size_t>(splitmix(seed) %
                                                               emitted_blocks.size())];
      answer = TranscriptBuilder::diff_plus(tb.blocks[prior]);
    } else {
      // Tool call whose argument body is a JSON-escaped payload seen raw earlier.
      const uint32_t p = static_cast<uint32_t>(splitmix(seed) % tb.payloads.size());
      answer = "{\"escaped\":\"";
      answer += TranscriptBuilder::json_escaped(tb.payloads[p]);
      answer += "\"}";
      if (turn % 8u == 3u) answer += tb.payloads[p];  // raw payload also lands in the prompt
    }

    const std::vector<uint32_t> user_tok = encode_text(user);
    const std::vector<uint32_t> ans_tok = encode_text(answer);
    t.tokens.insert(t.tokens.end(), user_tok.begin(), user_tok.end());
    const size_t gen_begin = t.tokens.size();
    t.tokens.insert(t.tokens.end(), ans_tok.begin(), ans_tok.end());
    t.turn_prompt_end.push_back(gen_begin);  // prompt of the NEXT turn ends here
    t.gen_span.emplace_back(gen_begin, t.tokens.size());
    ++turn;
  }
  return t;
}

// ---------------------------------------------------------------------------------------------
// Generation loop: feed the known response token by token and score every wide proposal.
// ---------------------------------------------------------------------------------------------
struct LookupScore {
  uint64_t probes = 0u;
  uint64_t first_tok_hits = 0u;
  uint64_t correct_tokens = 0u;
  uint64_t proposed_tokens = 0u;
  uint64_t extension_sum = 0u;
  double propose_ms = 0.0;
};

LookupScore score_generation(PromptLookupProposer& p,
                             const uint32_t* gen,
                             size_t gen_len,
                             uint32_t max_len) {
  LookupScore s;
  uint32_t drafts[32] = {};
  for (size_t i = 0u; i + 1u < gen_len; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t ext = 0u;
    uint32_t n = 0u;
    const uint32_t got = p.propose_long(gen[i], max_len, drafts, &ext, &n);
    const auto t1 = std::chrono::steady_clock::now();
    s.propose_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++s.probes;
    s.proposed_tokens += got;
    s.extension_sum += ext;
    if (got > 0u && drafts[0] == gen[i + 1u]) ++s.first_tok_hits;
    for (uint32_t j = 0u; j < got; ++j) {
      if (i + 1u + j >= gen_len || drafts[j] != gen[i + 1u + j]) break;
      ++s.correct_tokens;
    }
    p.feed_token(gen[i]);
  }
  if (gen_len > 0u) p.feed_token(gen[gen_len - 1u]);
  return s;
}

PromptLookupConfig base_cfg() {
  PromptLookupConfig cfg;
  cfg.use_global_corpus = false;  // keep the process-wide corpus out of the test
  cfg.agspec_shadow = true;
  return cfg;
}

void attach_shadow(PromptLookupProposer& p) {
  p.set_shadow_piece_table(&vocab().pieces,
                           [](std::string_view text, std::vector<uint32_t>* out) -> bool {
                             vocab().encode(text, out);
                             return !out->empty();
                           });
}

// ---------------------------------------------------------------------------------------------
// C1: prefix-delta ingestion
// ---------------------------------------------------------------------------------------------
ARCJET_TEST(c1_prefix_delta_ingest_indexes_only_the_delta) {
  const Transcript t = build_transcript(120000u);
  ASSERT_TRUE(t.tokens.size() >= 120000u);

  PromptLookupProposer p(base_cfg());
  attach_shadow(p);

  // First turn: cold fill of the whole prompt.
  const size_t n0 = t.turn_prompt_end[0];
  const PromptIngestStats s0 = p.ingest_prompt_prefix_delta(t.tokens.data(), n0, true);
  ASSERT_EQ(s0.tokens_seen, static_cast<uint64_t>(n0));
  ASSERT_EQ(s0.tokens_indexed, static_cast<uint64_t>(n0));
  ASSERT_EQ(s0.tokens_verified, 0u);
  ASSERT_TRUE(!s0.rewound);

  // Every later turn appends: only the delta may be indexed.
  uint64_t total_indexed = s0.tokens_indexed;
  uint64_t total_verified = 0u;
  for (size_t turn = 1u; turn < t.turn_prompt_end.size(); ++turn) {
    const size_t n = t.turn_prompt_end[turn];
    const size_t prev = t.turn_prompt_end[turn - 1u];
    const PromptIngestStats s = p.ingest_prompt_prefix_delta(t.tokens.data(), n, true);
    ASSERT_EQ(s.tokens_seen, static_cast<uint64_t>(n));
    ASSERT_EQ(s.tokens_indexed, static_cast<uint64_t>(n - prev));
    ASSERT_TRUE(!s.rewound);
    total_indexed += s.tokens_indexed;
    total_verified += s.tokens_verified;
  }
  // Every prompt token indexed exactly once; the shared prefixes were verified, never re-indexed.
  ASSERT_EQ(total_indexed, static_cast<uint64_t>(t.turn_prompt_end.back()));
  ASSERT_TRUE(total_verified > 1000000u);
  std::printf("  [c1] turns=%zu tokens=%zu indexed=%llu verified=%llu\n",
              t.turn_prompt_end.size(), t.tokens.size(),
              static_cast<unsigned long long>(total_indexed),
              static_cast<unsigned long long>(total_verified));
}

ARCJET_TEST(c1_ingest_rewinds_only_the_edited_tail) {
  // A (unique) + P (a repeated 16-token phrase) + B (unique), then re-ingest with one token of B
  // edited: only the tail after the edit may be dropped and re-indexed.
  std::vector<uint32_t> h;
  for (uint32_t i = 0u; i < 1000u; ++i) h.push_back(i);
  const size_t p0 = h.size();
  for (uint32_t j = 0u; j < 16u; ++j) h.push_back(900000u + j);
  const size_t b0 = h.size();
  for (uint32_t i = 0u; i < 1000u; ++i) h.push_back(500000u + i);

  PromptLookupProposer p(base_cfg());
  (void)p.ingest_prompt_prefix_delta(h.data(), h.size(), false);

  std::vector<uint32_t> edited = h;
  edited[b0 + 5u] = 777777u;
  const PromptIngestStats s = p.ingest_prompt_prefix_delta(edited.data(), edited.size(), false);
  ASSERT_TRUE(s.rewound);
  ASSERT_EQ(s.tokens_verified, static_cast<uint64_t>(b0 + 5u));
  ASSERT_EQ(s.rewind_tokens, static_cast<uint64_t>(h.size() - (b0 + 5u)));
  ASSERT_EQ(s.tokens_indexed, static_cast<uint64_t>(h.size() - (b0 + 5u)));

  // The retained prefix is still indexed: re-appending P at the tail must resolve to the retained
  // occurrence, continuing into B (with the edited token in place).
  p.feed_tokens(edited.data() + p0, 15u);  // P[0..14]; P[15] is the token about to be emitted
  uint32_t out[32] = {};
  uint32_t ext = 0u;
  uint32_t mn = 0u;
  const uint32_t got = p.propose_long(900000u + 15u, 16u, out, &ext, &mn);
  ASSERT_TRUE(got >= 6u);
  for (uint32_t j = 0u; j < 5u; ++j) ASSERT_EQ(out[j], 500000u + j);
  ASSERT_EQ(out[5], 777777u);
}

ARCJET_TEST(c1_ingest_memory_is_bounded_across_turns) {
  const Transcript t = build_transcript(60000u);
  PromptLookupProposer p(base_cfg());
  attach_shadow(p);

  const uint64_t ring_bytes = p.memory_bytes();
  for (size_t turn = 0u; turn < t.turn_prompt_end.size(); ++turn) {
    const size_t n = t.turn_prompt_end[turn];
    (void)p.ingest_prompt_prefix_delta(t.tokens.data(), n, true);
    ASSERT_EQ(p.memory_bytes(), ring_bytes);
    ASSERT_TRUE(p.shadow_memory_bytes() <=
                static_cast<uint64_t>(PromptLookupProposer::kShadowRingCapacity) * sizeof(uint32_t) +
                    static_cast<uint64_t>(PromptLookupProposer::kShadowNumBuckets) *
                        PromptLookupProposer::kWays * sizeof(uint32_t));
  }
  std::printf("  [c1] ring+tables=%llu B shadow=%llu B (bounded)\n",
              static_cast<unsigned long long>(ring_bytes),
              static_cast<unsigned long long>(p.shadow_memory_bytes()));
}

ARCJET_TEST(c1_steady_state_ingest_and_lookup_do_not_allocate) {
  const Transcript t = build_transcript(60000u);
  PromptLookupProposer p(base_cfg());
  attach_shadow(p);

  // Warm up: first ingests reserve every buffer (shadow ring, shadow scratch, ring/table capacity).
  for (size_t turn = 0u; turn < 6u; ++turn) {
    (void)p.ingest_prompt_prefix_delta(t.tokens.data(), t.turn_prompt_end[turn], true);
  }
  uint32_t drafts[32] = {};
  for (uint32_t i = 0u; i < 64u; ++i) {
    (void)p.propose_long(t.tokens[1000u + i], 24u, drafts, nullptr, nullptr);
    p.feed_token(t.tokens[1000u + i]);
  }

  g_alloc_count.store(0u);
  g_track_allocs.store(true);
  for (size_t turn = 6u; turn < 12u; ++turn) {
    (void)p.ingest_prompt_prefix_delta(t.tokens.data(), t.turn_prompt_end[turn], true);
    const std::pair<size_t, size_t> span = t.gen_span[turn];
    for (size_t i = span.first; i < span.second; ++i) {
      (void)p.propose_long(t.tokens[i], 24u, drafts, nullptr, nullptr);
      p.feed_token(t.tokens[i]);
    }
  }
  g_track_allocs.store(false);
  const uint64_t allocs = g_alloc_count.load();
  std::printf("  [c1] steady-state allocations over 6 turns: %llu\n",
              static_cast<unsigned long long>(allocs));
  ASSERT_EQ(allocs, 0u);
}

ARCJET_TEST(c1_shadow_delta_clears_buffer_for_appending_encoders) {
  PromptLookupProposer p(base_cfg());
  // Encoder that APPENDS to `out` without calling `out->clear()`, matching callers that treat
  // `out` as an append target or forget to clear it.
  p.set_shadow_piece_table(&vocab().pieces,
                           [](std::string_view text, std::vector<uint32_t>* out) -> bool {
                             for (unsigned char c : text) {
                               out->push_back(kCharBase + static_cast<uint32_t>(c));
                             }
                             return !text.empty();
                           });

  const std::vector<uint32_t> chunk = encode_text("alpha = beta();\n");
  // Expected per-turn shadow tokens for 1 chunk ("alpha = beta();\n", 16 chars):
  // variant 0 (JSON-escaped: '\n' -> "\\n"): len = 17
  // variant 1 ('+' diff, 1 line): '+' + 16 chars = 17
  // variant 2 ('-' diff, 1 line): '-' + 16 chars = 17
  // variant 3 (' ' diff context, 1 line, v1.9 T03): ' ' + 16 chars = 17
  // Total = 68 tokens per turn (never 17 + 34 + 51 + 68 = 170 or growing across turns).
  std::vector<uint32_t> prompt;
  prompt.reserve(chunk.size() * 12u);
  for (int turn = 0; turn < 12; ++turn) {
    prompt.insert(prompt.end(), chunk.begin(), chunk.end());
    if (turn == 2) {
      g_alloc_count.store(0u);
      g_track_allocs.store(true);
    }
    const PromptIngestStats st = p.ingest_prompt_prefix_delta(prompt.data(), prompt.size(), true);
    ASSERT_EQ(st.shadow_spans, 4u);
    ASSERT_EQ(st.shadow_tokens, 68u);
  }
  g_track_allocs.store(false);
  ASSERT_EQ(g_alloc_count.load(), 0u);
  ASSERT_TRUE(p.shadow_memory_bytes() <=
              static_cast<uint64_t>(PromptLookupProposer::kShadowRingCapacity) * sizeof(uint32_t) +
                  static_cast<uint64_t>(PromptLookupProposer::kShadowNumBuckets) *
                      PromptLookupProposer::kWays * sizeof(uint32_t));
}

ARCJET_TEST(c1_shadow_answers_projected_forms_the_raw_ring_cannot) {
  // First-emission case: the prompt holds raw file blocks and raw tool payloads, and the model is
  // about to emit their unified-diff and JSON-escaped forms for the first time. Nothing in the raw
  // ring carries the projected tokens, so only the AgSpec shadow index can answer.
  const TranscriptBuilder tb;
  std::vector<uint32_t> prompt;
  for (uint32_t b = 0u; b < 12u; ++b) {
    const std::vector<uint32_t> toks = encode_text(tb.blocks[b]);
    prompt.insert(prompt.end(), toks.begin(), toks.end());
  }
  for (uint32_t p = 0u; p < 6u; ++p) {
    const std::vector<uint32_t> toks = encode_text(tb.payloads[p]);
    prompt.insert(prompt.end(), toks.begin(), toks.end());
  }
  std::vector<uint32_t> gen = encode_text(TranscriptBuilder::diff_plus(tb.blocks[3]));
  const std::vector<uint32_t> escaped = encode_text(TranscriptBuilder::json_escaped(tb.payloads[2]));
  gen.insert(gen.end(), escaped.begin(), escaped.end());

  PromptLookupConfig cfg_a = base_cfg();
  cfg_a.agspec_shadow = false;
  PromptLookupProposer a(cfg_a);
  PromptLookupProposer b(base_cfg());
  attach_shadow(b);

  a.feed_tokens(prompt.data(), prompt.size());
  (void)b.ingest_prompt_prefix_delta(prompt.data(), prompt.size(), true);

  const LookupScore sa = score_generation(a, gen.data(), gen.size(), 24u);
  const LookupScore sb = score_generation(b, gen.data(), gen.size(), 24u);
  const double hit_a = static_cast<double>(sa.first_tok_hits) / static_cast<double>(sa.probes);
  const double hit_b = static_cast<double>(sb.first_tok_hits) / static_cast<double>(sb.probes);
  const double ext_a = static_cast<double>(sa.extension_sum) / static_cast<double>(sa.probes);
  const double ext_b = static_cast<double>(sb.extension_sum) / static_cast<double>(sb.probes);
  std::printf("  [c1] first-emission probes=%llu raw-only: hit=%.4f mean-ext=%.3f | "
              "shadow: hit=%.4f mean-ext=%.3f\n",
              static_cast<unsigned long long>(sa.probes), hit_a, ext_a, hit_b, ext_b);
  ASSERT_TRUE(sb.probes == sa.probes);
  ASSERT_TRUE(hit_b > hit_a);
  ASSERT_TRUE(ext_b > ext_a);
}

ARCJET_TEST(c1_cumulative_transcript_does_not_regress_lookup_quality) {
  const Transcript t = build_transcript(120000u);

  // Arm A = today's live path: whole-prompt feed per turn, no AgSpec shadow (ingest_prompt is
  // uncalled in src/, so nothing ever populates the shadow ring).
  PromptLookupConfig cfg_a = base_cfg();
  cfg_a.agspec_shadow = false;
  PromptLookupProposer a(cfg_a);

  // Arm B = prefix-delta ingest with full-coverage shadow synthesis.
  PromptLookupProposer b(base_cfg());
  attach_shadow(b);

  LookupScore sa;
  LookupScore sb;
  LookupScore kind_a[4];
  LookupScore kind_b[4];
  for (size_t turn = 0u; turn < t.turn_prompt_end.size(); ++turn) {
    const size_t n = t.turn_prompt_end[turn];
    a.clear();
    a.feed_tokens(t.tokens.data(), n);
    (void)b.ingest_prompt_prefix_delta(t.tokens.data(), n, true);

    const std::pair<size_t, size_t> span = t.gen_span[turn];
    const size_t gen_len = span.second - span.first;
    const LookupScore da = score_generation(a, t.tokens.data() + span.first, gen_len, 24u);
    const LookupScore db = score_generation(b, t.tokens.data() + span.first, gen_len, 24u);
    sa.probes += da.probes;
    sa.first_tok_hits += da.first_tok_hits;
    sa.correct_tokens += da.correct_tokens;
    sa.proposed_tokens += da.proposed_tokens;
    sa.extension_sum += da.extension_sum;
    sa.propose_ms += da.propose_ms;
    kind_a[turn % 4u].probes += da.probes;
    kind_a[turn % 4u].first_tok_hits += da.first_tok_hits;
    kind_a[turn % 4u].correct_tokens += da.correct_tokens;
    kind_b[turn % 4u].probes += db.probes;
    kind_b[turn % 4u].first_tok_hits += db.first_tok_hits;
    kind_b[turn % 4u].correct_tokens += db.correct_tokens;
    sb.probes += db.probes;
    sb.first_tok_hits += db.first_tok_hits;
    sb.correct_tokens += db.correct_tokens;
    sb.proposed_tokens += db.proposed_tokens;
    sb.extension_sum += db.extension_sum;
    sb.propose_ms += db.propose_ms;
  }

  const double hit_a = static_cast<double>(sa.first_tok_hits) / static_cast<double>(sa.probes);
  const double hit_b = static_cast<double>(sb.first_tok_hits) / static_cast<double>(sb.probes);
  const double len_a = static_cast<double>(sa.correct_tokens) / static_cast<double>(sa.probes);
  const double len_b = static_cast<double>(sb.correct_tokens) / static_cast<double>(sb.probes);
  const double ext_a = static_cast<double>(sa.extension_sum) / static_cast<double>(sa.probes);
  const double ext_b = static_cast<double>(sb.extension_sum) / static_cast<double>(sb.probes);
  std::printf("  [c1] probes=%llu  legacy: first-tok hit=%.4f mean-correct-len=%.3f mean-ext=%.3f  "
              "delta+shadow: first-tok hit=%.4f mean-correct-len=%.3f mean-ext=%.3f\n",
              static_cast<unsigned long long>(sa.probes), hit_a, len_a, ext_a, hit_b, len_b, ext_b);
  for (uint32_t k = 0u; k < 4u; ++k) {
    if (kind_a[k].probes == 0u) continue;
    std::printf("  [c1] kind=%u probes=%llu legacy hit=%.4f len=%.3f | new hit=%.4f len=%.3f\n", k,
                static_cast<unsigned long long>(kind_a[k].probes),
                static_cast<double>(kind_a[k].first_tok_hits) / static_cast<double>(kind_a[k].probes),
                static_cast<double>(kind_a[k].correct_tokens) / static_cast<double>(kind_a[k].probes),
                static_cast<double>(kind_b[k].first_tok_hits) / static_cast<double>(kind_b[k].probes),
                static_cast<double>(kind_b[k].correct_tokens) / static_cast<double>(kind_b[k].probes));
  }
  ASSERT_TRUE(sb.probes == sa.probes);
  // Honest scope: on a cumulative transcript every projected form the model emits later appears
  // raw in the next prompt, so the shadow index is redundant there and the measured hit rate and
  // extension are identical. This asserts non-regression only; the shadow's contribution is
  // measured by c1_shadow_answers_projected_forms_the_raw_ring_cannot.
  ASSERT_TRUE(hit_b >= hit_a);
  ASSERT_TRUE(len_b >= len_a);
}

ARCJET_TEST(c1_lookup_cpu_stays_under_the_budget) {
  const Transcript t = build_transcript(120000u);
  PromptLookupProposer p(base_cfg());
  attach_shadow(p);
  (void)p.ingest_prompt_prefix_delta(t.tokens.data(), t.turn_prompt_end.back(), true);

  LookupScore s;
  for (size_t turn = 0u; turn < t.gen_span.size(); ++turn) {
    const std::pair<size_t, size_t> span = t.gen_span[turn];
    const LookupScore d = score_generation(p, t.tokens.data() + span.first,
                                           span.second - span.first, 24u);
    s.probes += d.probes;
    s.propose_ms += d.propose_ms;
  }
  const double mean_ms = s.propose_ms / static_cast<double>(s.probes);
  std::printf("  [c1] propose_long mean=%.5f ms over %llu probes (budget 0.1 ms)\n", mean_ms,
              static_cast<unsigned long long>(s.probes));
  ASSERT_TRUE(mean_ms < 0.1);
}

ARCJET_TEST(c1_sync_to_history_rewind_is_incremental) {
  // A rollback (history shrinks by a few tokens) must not force a full re-index of the prompt.
  std::vector<uint32_t> history;
  uint64_t seed = 99ULL;
  for (uint32_t i = 0u; i < 120000u; ++i) {
    history.push_back(static_cast<uint32_t>(splitmix(seed) % 5000u));
  }
  // A repeated 64-token phrase so there is something to find after the rewind.
  for (uint32_t rep = 0u; rep < 3u; ++rep) {
    for (uint32_t j = 0u; j < 64u; ++j) history.push_back(900000u + j);
  }

  PromptLookupProposer p(base_cfg());
  p.sync_to_history(history.data(), history.size());
  const uint64_t work_full = p.work_ns();

  p.reset_work_counters();
  p.sync_to_history(history.data(), history.size() - 8u);  // rollback of 8 tokens
  const uint64_t work_rewind = p.work_ns();

  // The phrase from before the rewound region must still resolve (the index was not wiped).
  // After the rollback the stream ends at `tail`; `history[tail]` is the next token to emit.
  const size_t tail = history.size() - 8u;
  uint32_t out[32] = {};
  uint32_t ext = 0u;
  uint32_t n = 0u;
  const uint32_t got = p.propose_long(history[tail], 32u, out, &ext, &n);
  ASSERT_TRUE(got > 0u);
  ASSERT_EQ(out[0], history[tail + 1u]);

  std::printf("  [c1] full sync=%.3f ms, rollback sync=%.3f ms\n",
              static_cast<double>(work_full) * 1e-6, static_cast<double>(work_rewind) * 1e-6);
  ASSERT_TRUE(work_rewind * 8u < work_full);  // rewind must be far cheaper than a full re-index
}

ARCJET_TEST(c1_ring_wrap_rewind_never_resurrects_stale_slots_or_reads_overwritten_tail) {
  constexpr uint32_t kCap = PromptLookupProposer::kRingCapacity;
  std::vector<uint32_t> history(kCap + 100u);
  // Keep filler to a small periodic alphabet so m=50 and m=127 are never evicted from their
  // 8-way buckets across 524K tokens, ensuring the test exercises real slot/window-floor logic.
  for (size_t i = 0u; i < history.size(); ++i) {
    history[i] = 10000u + static_cast<uint32_t>(i % 64u);
  }
  // Overwritten region [50..57] vs [kCap+50..kCap+57]: the old slot m=50 had a 4-gram
  // {700000..700003} -> {700004..700007}, which gets overwritten at kCap+50 by {700000..700003}
  // -> {999901..999904}. Rewinding to kCap+20 must NEVER resurrect m=50 or expose [20..99].
  for (uint32_t j = 0u; j < 8u; ++j) history[50u + j] = 700000u + j;
  for (uint32_t j = 0u; j < 4u; ++j) history[kCap + 50u + j] = 700000u + j;
  for (uint32_t j = 0u; j < 4u; ++j) history[kCap + 54u + j] = 999901u + j;

  // Put a repeated phrase across the window boundary [90..131]: [90..99] matches [kCap+90..kCap+99]
  // (which overwrites slots 90..99!), while [100..131] is live in the retained window.
  for (uint32_t j = 0u; j < 10u; ++j) {
    history[90u + j] = 810000u + j;
    history[kCap + 90u + j] = 810000u + j;
  }
  for (uint32_t j = 0u; j < 32u; ++j) history[100u + j] = 820000u + j;
  // Repeat [100..130] near the retained tail [kCap-20 .. kCap+10] so the tail query matches m=100.
  for (uint32_t j = 0u; j < 31u; ++j) history[kCap - 20u + j] = 820000u + j;

  PromptLookupProposer p(base_cfg());
  // Sync in two steps so [0..99] (including m=50) are indexed before wrapping past kCap.
  p.sync_to_history(history.data(), kCap);
  p.sync_to_history(history.data(), history.size());
  const uint64_t win_before_rewind = p.window_start();
  ASSERT_EQ(win_before_rewind, 100ULL);

  // Rewind past kCap+50 to kCap+20.
  p.sync_to_history(history.data(), kCap + 20u);
  ASSERT_EQ(p.total_fed(), static_cast<uint64_t>(kCap + 20u));
  ASSERT_TRUE(p.window_start() >= win_before_rewind);

  // 1) Zero resurrected stale hits at {700000..700003}.
  p.feed_token(700000u);
  p.feed_token(700001u);
  p.feed_token(700002u);
  uint32_t out[32] = {};
  uint32_t ext = 0u;
  uint32_t mn = 0u;
  ASSERT_EQ(p.propose_long(700003u, 16u, out, &ext, &mn), 0u);

  // 2) Valid backward extension on the live phrase [100..131] must stay bounded at window_start().
  p.sync_to_history(history.data(), kCap + 10u);
  ASSERT_TRUE(p.window_start() >= win_before_rewind);
  const uint32_t got = p.propose_long(820030u, 8u, out, &ext, &mn);
  ASSERT_TRUE(got >= 1u);
  ASSERT_EQ(out[0], 820031u);
  ASSERT_EQ(ext, 31u);  // stopped at window_start()==100, never crossed into overwritten [90..99]
}

ARCJET_TEST(c1_stale_prompt_base_after_ring_wrap_does_not_wipe_valid_ring) {
  constexpr uint32_t kCap = PromptLookupProposer::kRingCapacity;
  PromptLookupProposer p(base_cfg());

  std::vector<uint32_t> prompt_a(128u);
  for (uint32_t i = 0u; i < 128u; ++i) prompt_a[i] = 100u + i;
  const PromptIngestStats s0 = p.ingest_prompt_prefix_delta(prompt_a.data(), prompt_a.size(), false);
  ASSERT_EQ(s0.tokens_indexed, 128ULL);

  // Advance past kRingCapacity via feed_token, embedding a repeatable phrase Q near the end.
  for (uint32_t i = 0u; i < kCap + 200u; ++i) {
    p.feed_token(50000u + i);
  }
  // Place Q = [610000..610015] into the ring inside the live window.
  for (uint32_t j = 0u; j < 16u; ++j) p.feed_token(610000u + j);
  for (uint32_t i = 0u; i < 32u; ++i) p.feed_token(710000u + i);

  ASSERT_TRUE(p.window_start() > 128ULL);  // prompt_a rolled completely out of the ring

  std::vector<uint32_t> prompt_b(64u);
  for (uint32_t i = 0u; i < 64u; ++i) prompt_b[i] = 950000u + i;
  const PromptIngestStats s1 = p.ingest_prompt_prefix_delta(prompt_b.data(), prompt_b.size(), false);
  ASSERT_TRUE(!s1.rewound);
  ASSERT_EQ(s1.rewind_tokens, 0ULL);
  ASSERT_EQ(s1.tokens_indexed, 64ULL);

  // Extend prompt_b: must anchor at prompt_b and verify all 64 tokens.
  for (uint32_t i = 0u; i < 16u; ++i) prompt_b.push_back(960000u + i);
  const PromptIngestStats s2 = p.ingest_prompt_prefix_delta(prompt_b.data(), prompt_b.size(), false);
  ASSERT_TRUE(!s2.rewound);
  ASSERT_EQ(s2.tokens_verified, 64ULL);
  ASSERT_EQ(s2.tokens_indexed, 16ULL);

  // Phrase Q from before prompt_b must STILL be in the ring (ring was not wiped!).
  for (uint32_t j = 0u; j < 7u; ++j) p.feed_token(610000u + j);
  uint32_t out[16] = {};
  const uint32_t got = p.propose_long(610007u, 8u, out, nullptr, nullptr);
  ASSERT_EQ(got, 8u);
  ASSERT_EQ(out[0], 610008u);
}

ARCJET_TEST(c1_oversized_prompt_over_524k_reuses_trailing_window) {
  constexpr uint32_t kCap = PromptLookupProposer::kRingCapacity;
  PromptLookupProposer p(base_cfg());

  std::vector<uint32_t> prompt(kCap + 180u);
  for (size_t i = 0u; i < prompt.size(); ++i) {
    prompt[i] = 1000u + static_cast<uint32_t>(i);
  }

  // Turn 1: kCap + 64 tokens -> indexes trailing kCap tokens cleanly.
  const PromptIngestStats s1 = p.ingest_prompt_prefix_delta(prompt.data(), kCap + 64u, false);
  ASSERT_EQ(s1.tokens_seen, static_cast<uint64_t>(kCap + 64u));
  ASSERT_EQ(s1.tokens_indexed, static_cast<uint64_t>(kCap));
  ASSERT_TRUE(!s1.rewound);
  ASSERT_EQ(p.indexed_prompt_len(), static_cast<uint64_t>(kCap));

  // Turn 2: kCap + 80 tokens -> verifies all kCap trailing tokens and indexes only 16!
  const PromptIngestStats s2 = p.ingest_prompt_prefix_delta(prompt.data(), kCap + 80u, false);
  ASSERT_EQ(s2.tokens_seen, static_cast<uint64_t>(kCap + 80u));
  ASSERT_EQ(s2.tokens_verified, static_cast<uint64_t>(kCap));
  ASSERT_EQ(s2.tokens_indexed, 16ULL);
  ASSERT_TRUE(!s2.rewound);
  ASSERT_EQ(p.indexed_prompt_len(), static_cast<uint64_t>(kCap));

  // Turn 3: simulate generated answer fed via feed_token pushing prompt_base_ past window_start(),
  // then next turn prompt contains that answer + 16 new user tokens -> still reuses the kCap tail.
  for (uint32_t i = 0u; i < 80u; ++i) {
    p.feed_token(prompt[kCap + 80u + i]);
  }
  const PromptIngestStats s3 = p.ingest_prompt_prefix_delta(prompt.data(), kCap + 180u, false);
  ASSERT_TRUE(!s3.rewound);
  ASSERT_EQ(s3.tokens_verified, static_cast<uint64_t>(kCap));
  ASSERT_EQ(s3.tokens_indexed, 20ULL);
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// C2 / C5: measured-cost adaptive K policy
// ---------------------------------------------------------------------------------------------
namespace {

using arcjet::models::qwen4::v17::agent_depth_cap;
using arcjet::models::qwen4::v17::choose_draft_depth;
using arcjet::models::qwen4::v17::DraftPlan;
using arcjet::models::qwen4::v17::expected_accepted_tokens;
using arcjet::models::qwen4::v17::post_d2_cost_model;
using arcjet::models::qwen4::v17::SpecCostModel;
using arcjet::models::qwen4::v17::stage_a_cost_model;
using arcjet::models::qwen4::v17::step_ms_for;
using arcjet::models::qwen4::v17::verify_ms_for_rows;

ARCJET_TEST(c2_expected_accepted_tokens_matches_the_exact_formula) {
  const float p[4] = {0.9f, 0.5f, 0.8f, 0.25f};
  // E[tok(0)] = 1; E[tok(k)] = 1 + sum_{j<=k} prod_{i<=j} p_i
  ASSERT_NEAR(expected_accepted_tokens(p, 4u, 0u, 0.0), 1.0, 1e-12);
  ASSERT_NEAR(expected_accepted_tokens(p, 4u, 1u, 0.0), 1.9, 1e-6);
  ASSERT_NEAR(expected_accepted_tokens(p, 4u, 2u, 0.0), 1.9 + 0.45, 1e-6);
  ASSERT_NEAR(expected_accepted_tokens(p, 4u, 3u, 0.0), 1.9 + 0.45 + 0.36, 1e-6);
  ASSERT_NEAR(expected_accepted_tokens(p, 4u, 4u, 0.0), 1.9 + 0.45 + 0.36 + 0.09, 1e-6);
  // Missing confidences fall back to the EMA p_hat.
  ASSERT_NEAR(expected_accepted_tokens(p, 2u, 3u, 0.5), 1.9 + 0.45 + 0.225, 1e-6);
}

ARCJET_TEST(c2_row_costs_reproduce_the_measured_stage_a_anchors) {
  const SpecCostModel m = stage_a_cost_model();
  ASSERT_NEAR(verify_ms_for_rows(m, 1u, 0.0), 37.51, 1e-9);
  ASSERT_NEAR(verify_ms_for_rows(m, 2u, 0.0), 44.86, 1e-9);
  ASSERT_NEAR(verify_ms_for_rows(m, 3u, 0.0), 54.97, 1e-9);
  ASSERT_NEAR(verify_ms_for_rows(m, 4u, 0.0), 65.96, 1e-9);
  ASSERT_NEAR(verify_ms_for_rows(m, 5u, 0.0), 89.61, 1e-9);
  // Spec-recorded 4-row long-context verify totals.
  ASSERT_NEAR(verify_ms_for_rows(m, 4u, 64000.0), 91.0, 1e-6);
  ASSERT_NEAR(verify_ms_for_rows(m, 4u, 200000.0), 117.0, 1e-6);
  // The M=5 shared-mask cliff at 200K must be priced far above the M=4 row.
  ASSERT_TRUE(verify_ms_for_rows(m, 5u, 200000.0) > verify_ms_for_rows(m, 4u, 200000.0) + 150.0);
  // K=0 is a plain decode step: draft and rollback cost nothing.
  ASSERT_NEAR(step_ms_for(m, 0u, 0.0), 37.51, 1e-9);
  ASSERT_TRUE(step_ms_for(m, 3u, 0.0) > verify_ms_for_rows(m, 4u, 0.0));
}

ARCJET_TEST(c2_low_confidence_chooses_no_drafting) {
  const SpecCostModel m = stage_a_cost_model();
  const float low[4] = {0.2f, 0.2f, 0.2f, 0.2f};
  const DraftPlan plan = choose_draft_depth(m, low, 4u, 0.2, 4u, 0.0, 1u, false);
  ASSERT_EQ(plan.k, 0u);
  ASSERT_EQ(plan.rows, 1u);
  ASSERT_NEAR(plan.expected_tokens, 1.0, 1e-9);
  ASSERT_TRUE(std::isfinite(plan.tok_per_ms));
  ASSERT_TRUE(plan.tok_per_ms > 0.0);
}

ARCJET_TEST(c2_m5_cliff_is_avoided_unless_confidence_pays_for_it) {
  const SpecCostModel stage_a = stage_a_cost_model();
  const float perfect[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  // Under the measured Stage A anchors the M=5 row (89.61 ms) never pays for itself.
  const DraftPlan a = choose_draft_depth(stage_a, perfect, 4u, 1.0, 4u, 0.0, 1u, false);
  ASSERT_TRUE(a.k < 4u);

  // After Ticket 02 (D2) removes the cliff, K=4 becomes reachable - but only at very high
  // confidence, and never at moderate confidence.
  const SpecCostModel d2 = post_d2_cost_model();
  const DraftPlan b = choose_draft_depth(d2, perfect, 4u, 1.0, 4u, 0.0, 1u, false);
  ASSERT_EQ(b.k, 4u);
  const float moderate[4] = {0.9f, 0.9f, 0.9f, 0.8f};
  const DraftPlan c = choose_draft_depth(d2, moderate, 4u, 0.85, 4u, 0.0, 1u, false);
  ASSERT_TRUE(c.k < 4u);
}

ARCJET_TEST(c2_long_context_caps_depth_and_never_takes_the_cliff) {
  const SpecCostModel m = stage_a_cost_model();
  const float p[4] = {0.95f, 0.95f, 0.95f, 0.95f};
  const DraftPlan short_ctx = choose_draft_depth(m, p, 4u, 0.95, 4u, 0.0, 1u, false);
  const DraftPlan at_64k = choose_draft_depth(m, p, 4u, 0.95, 4u, 64000.0, 1u, false);
  const DraftPlan at_200k = choose_draft_depth(m, p, 4u, 0.95, 4u, 200000.0, 1u, false);
  ASSERT_TRUE(short_ctx.k >= at_64k.k);
  ASSERT_TRUE(at_64k.k >= at_200k.k);
  ASSERT_TRUE(at_64k.k <= 3u);
  ASSERT_TRUE(at_200k.k <= 3u);  // M=5 at 200K is the measured 250 ms QSA cliff
  for (const DraftPlan* plan : {&short_ctx, &at_64k, &at_200k}) {
    ASSERT_TRUE(std::isfinite(plan->step_ms));
    ASSERT_TRUE(std::isfinite(plan->tok_per_ms));
    ASSERT_TRUE(plan->tok_per_ms > 0.0);
  }
}

ARCJET_TEST(c2_multi_agent_load_caps_draft_depth) {
  ASSERT_EQ(agent_depth_cap(1u, false), 4u);
  ASSERT_EQ(agent_depth_cap(2u, false), 0u);
  ASSERT_EQ(agent_depth_cap(2u, true), 1u);
  ASSERT_EQ(agent_depth_cap(3u, true), 0u);
  ASSERT_EQ(agent_depth_cap(4u, true), 0u);
  ASSERT_EQ(agent_depth_cap(0u, false), 4u);  // 0 = unknown -> treat as a single agent

  const SpecCostModel m = stage_a_cost_model();
  const float p[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  ASSERT_EQ(choose_draft_depth(m, p, 4u, 1.0, 4u, 0.0, 4u, true).k, 0u);
  ASSERT_EQ(choose_draft_depth(m, p, 4u, 1.0, 4u, 0.0, 3u, true).k, 0u);
  ASSERT_TRUE(choose_draft_depth(m, p, 4u, 1.0, 4u, 0.0, 2u, true).k <= 1u);
  ASSERT_EQ(choose_draft_depth(m, p, 4u, 1.0, 4u, 0.0, 2u, true).capped_by_agents, true);
}

ARCJET_TEST(c2_policy_survives_hostile_inputs) {
  const SpecCostModel m = stage_a_cost_model();
  const float nan_p[4] = {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity(),
                          -3.0f};
  const DraftPlan a = choose_draft_depth(m, nan_p, 4u, 0.0, 4u, 0.0, 1u, false);
  ASSERT_EQ(a.k, 0u);
  ASSERT_TRUE(std::isfinite(a.tok_per_ms));

  // Null confidences -> EMA fallback only.
  const DraftPlan b = choose_draft_depth(m, nullptr, 0u, 0.9, 4u, 0.0, 1u, false);
  ASSERT_TRUE(b.k >= 1u);
  ASSERT_TRUE(std::isfinite(b.tok_per_ms));

  // Out-of-range probabilities are clamped, never trusted.
  const float over[4] = {2.0f, 2.0f, 2.0f, 2.0f};
  const DraftPlan c = choose_draft_depth(m, over, 4u, 1.0, 4u, 0.0, 1u, false);
  ASSERT_TRUE(c.expected_tokens <= 5.0 + 1e-9);

  // k_max = 0, absurd context, absurd agent count, NaN p_hat: no NaN, no crash.
  const DraftPlan d = choose_draft_depth(m, over, 4u, 1.0, 0u, 1e12, 1000u, false);
  ASSERT_EQ(d.k, 0u);
  ASSERT_TRUE(std::isfinite(d.step_ms));
  const DraftPlan e = choose_draft_depth(m, over, 4u, std::numeric_limits<double>::quiet_NaN(),
                                         4u, 0.0, 1u, false);
  ASSERT_TRUE(std::isfinite(e.tok_per_ms));
  ASSERT_TRUE(e.k <= 4u);
  // Rows beyond the measured table extrapolate instead of reading out of bounds.
  ASSERT_TRUE(std::isfinite(verify_ms_for_rows(m, 64u, 0.0)));
  ASSERT_TRUE(std::isfinite(step_ms_for(m, 64u, 1e9)));
}

ARCJET_TEST(c2_pos_inf_confidence_and_ctx_tokens_are_clamped_cleanly) {
  const SpecCostModel m = stage_a_cost_model();
  const float pos_inf = std::numeric_limits<float>::infinity();
  const float neg_inf = -std::numeric_limits<float>::infinity();

  // +Inf at index 0 (not masked by NaN) must contribute 0.0 acceptance -> K = 0.
  const float p_inf_first[3] = {pos_inf, 0.9f, 0.9f};
  ASSERT_NEAR(expected_accepted_tokens(p_inf_first, 3u, 3u, 0.9), 1.0, 1e-12);
  const DraftPlan plan_inf = choose_draft_depth(m, p_inf_first, 3u, 0.9, 4u, 0.0, 1u, false);
  ASSERT_EQ(plan_inf.k, 0u);
  ASSERT_NEAR(plan_inf.expected_tokens, 1.0, 1e-12);

  // +Inf at index 1 truncates the survival chain after index 0.
  const float p_inf_second[3] = {0.9f, pos_inf, 0.9f};
  ASSERT_NEAR(expected_accepted_tokens(p_inf_second, 3u, 3u, 0.9), 1.9, 1e-6);

  // -Inf at index 0 also contributes 0.0 acceptance.
  const float p_neg_inf[3] = {neg_inf, 0.9f, 0.9f};
  ASSERT_NEAR(expected_accepted_tokens(p_neg_inf, 3u, 3u, 0.9), 1.0, 1e-12);

  // +Inf / -Inf / NaN ctx_tokens must clamp to 0.0 so step_ms / verify_ms stay finite.
  const float high[3] = {0.95f, 0.95f, 0.95f};
  for (double bad_ctx : {static_cast<double>(pos_inf), static_cast<double>(neg_inf),
                         std::numeric_limits<double>::quiet_NaN()}) {
    ASSERT_TRUE(std::isfinite(verify_ms_for_rows(m, 5u, bad_ctx)));
    ASSERT_TRUE(std::isfinite(step_ms_for(m, 2u, bad_ctx)));
    ASSERT_NEAR(step_ms_for(m, 2u, bad_ctx), step_ms_for(m, 2u, 0.0), 1e-12);
    const DraftPlan p_ctx = choose_draft_depth(m, high, 3u, 0.95, 3u, bad_ctx, 1u, false);
    ASSERT_TRUE(std::isfinite(p_ctx.step_ms));
    ASSERT_TRUE(std::isfinite(p_ctx.tok_per_ms));
    ASSERT_TRUE(!p_ctx.extrapolated);
  }
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// C4: non-mutating grammar-forced bursts
// ---------------------------------------------------------------------------------------------
namespace {

using arcjet::models::qwen4::commit_grammar_burst;
using arcjet::models::qwen4::extract_grammar_forced_burst;
using arcjet::models::qwen4::GrammarBurst;

/// Deterministic grammar: state 0..kChainLen-1 admits exactly one token (the next chain token),
/// the terminal state admits everything. Mirrors a forced JSON boilerplate span.
class ForcedChainConstraint : public TokenConstraint {
 public:
  explicit ForcedChainConstraint(uint32_t chain_len) : chain_len_(chain_len) {}

  bool active() const noexcept override { return true; }
  bool allows(uint32_t token) const noexcept override {
    if (pos_ >= chain_len_) return true;
    return token == chain_start() + pos_;
  }
  void accept(uint32_t token) noexcept override {
    ++accepted_;
    if (pos_ < chain_len_ && token == chain_start() + pos_) ++pos_;
    else if (pos_ < chain_len_) pos_ = chain_len_;  // refused token ends the forced span
  }
  uint32_t allowed_prefix(const uint32_t* tokens, uint32_t n) const noexcept override {
    uint32_t pos = pos_;
    for (uint32_t i = 0u; i < n; ++i) {
      if (pos >= chain_len_) return n;
      if (tokens[i] != chain_start() + pos) return i;
      ++pos;
    }
    return n;
  }
  uint32_t propose_drafts(uint32_t* out, uint32_t max_tokens) const override {
    if (out == nullptr || max_tokens == 0u) return 0u;
    uint32_t n = 0u;
    while (n < max_tokens && pos_ + n < chain_len_) {
      out[n] = chain_start() + pos_ + n;
      ++n;
    }
    return n;
  }
  bool drafts_are_forced() const noexcept override { return pos_ < chain_len_; }
  uint32_t fallback_token() const noexcept override { return chain_start() + pos_; }

  uint32_t pos() const noexcept { return pos_; }
  uint32_t accepted() const noexcept { return accepted_; }
  uint32_t chain_start() const noexcept { return 700u; }

 private:
  uint32_t chain_len_;
  uint32_t pos_ = 0u;
  uint32_t accepted_ = 0u;
};

ARCJET_TEST(c4_forced_burst_is_extracted_exactly) {
  ForcedChainConstraint c(6u);
  uint32_t out[8] = {};
  const GrammarBurst b = extract_grammar_forced_burst(c, 1000u, out, 8u);
  ASSERT_TRUE(b.certain);
  ASSERT_EQ(b.len, 6u);
  for (uint32_t j = 0u; j < 6u; ++j) ASSERT_EQ(out[j], 700u + j);
  // max_k caps the burst.
  const GrammarBurst capped = extract_grammar_forced_burst(c, 1000u, out, 3u);
  ASSERT_EQ(capped.len, 3u);
  ASSERT_TRUE(capped.certain);
  // A dormant or non-forced constraint yields nothing.
  ForcedChainConstraint done(2u);
  done.accept(700u);
  done.accept(701u);
  const GrammarBurst none = extract_grammar_forced_burst(done, 1000u, out, 8u);
  ASSERT_EQ(none.len, 0u);
  ASSERT_TRUE(!none.certain);
}

ARCJET_TEST(c4_extraction_never_mutates_the_live_constraint) {
  ForcedChainConstraint c(8u);
  c.accept(700u);  // one token already committed
  const uint32_t pos_before = c.pos();
  const uint32_t accepted_before = c.accepted();

  uint32_t out[8] = {};
  const GrammarBurst b = extract_grammar_forced_burst(c, 1000u, out, 8u);
  ASSERT_TRUE(b.len > 0u);
  ASSERT_EQ(c.pos(), pos_before);
  ASSERT_EQ(c.accepted(), accepted_before);
  // The live grammar still answers exactly as before for every probe token.
  for (uint32_t t = 0u; t < 16u; ++t) {
    const bool expected = (t == 700u + pos_before);
    ASSERT_EQ(c.allows(t), expected);
  }
  // Rejection by the verify must not have advanced anything either.
  ASSERT_EQ(c.pos(), pos_before);
}

ARCJET_TEST(c4_commit_stops_at_the_first_refused_token) {
  ForcedChainConstraint c(6u);
  uint32_t burst[6] = {700u, 701u, 702u, 999u, 704u, 705u};  // 999u is not grammar-legal here
  const uint32_t committed = commit_grammar_burst(c, burst, 6u);
  ASSERT_EQ(committed, 3u);
  ASSERT_EQ(c.pos(), 3u);
  ASSERT_EQ(c.accepted(), 3u);

  // Committing a fully verified burst advances the whole span.
  ForcedChainConstraint d(6u);
  uint32_t ok[6] = {700u, 701u, 702u, 703u, 704u, 705u};
  ASSERT_EQ(commit_grammar_burst(d, ok, 6u), 6u);
  ASSERT_EQ(d.pos(), 6u);
  // Zero-length and null inputs are no-ops.
  ASSERT_EQ(commit_grammar_burst(d, nullptr, 0u), 0u);
  ASSERT_EQ(commit_grammar_burst(d, ok, 0u), 0u);
}

ARCJET_TEST(c4_forced_burst_refuses_out_of_vocab_and_unforced_grammars) {
  ForcedChainConstraint c(4u);
  uint32_t out[8] = {};
  // vocab_size below the chain ids: the burst is refused outright, never emitted.
  const GrammarBurst small = extract_grammar_forced_burst(c, 100u, out, 8u);
  ASSERT_EQ(small.len, 0u);
  ASSERT_TRUE(!small.certain);
  // Null output / zero cap.
  ASSERT_EQ(extract_grammar_forced_burst(c, 1000u, nullptr, 8u).len, 0u);
  ASSERT_EQ(extract_grammar_forced_burst(c, 1000u, out, 0u).len, 0u);
}

ARCJET_TEST(c4_failed_burst_extraction_leaves_caller_buffer_untouched) {
  // Verify extract_grammar_forced_burst is not marked noexcept while calling non-noexcept propose_drafts().
  {
    ForcedChainConstraint probe(1u);
    uint32_t probe_out[1] = {};
    static_assert(!noexcept(extract_grammar_forced_burst(probe, 1000u, probe_out, 1u)),
                  "extract_grammar_forced_burst must not be noexcept");
  }

  // 1) Out-of-vocab refusal leaves pre-filled `out` untouched.
  ForcedChainConstraint oov(4u);
  uint32_t out[8];
  for (uint32_t i = 0u; i < 8u; ++i) out[i] = 0xAA00u + i;
  const GrammarBurst b_oov = extract_grammar_forced_burst(oov, 100u, out, 8u);
  ASSERT_EQ(b_oov.len, 0u);
  ASSERT_TRUE(!b_oov.certain);
  for (uint32_t i = 0u; i < 8u; ++i) ASSERT_EQ(out[i], 0xAA00u + i);

  // 2) Partially disallowed burst (`allowed_prefix` < `got`) leaves pre-filled `out` untouched.
  class MidRefusalConstraint : public ForcedChainConstraint {
   public:
    MidRefusalConstraint() : ForcedChainConstraint(4u) {}
    uint32_t allowed_prefix(const uint32_t* /*tokens*/, uint32_t n) const noexcept override {
      return n > 2u ? 2u : n;
    }
  };
  MidRefusalConstraint mid;
  const GrammarBurst b_mid = extract_grammar_forced_burst(mid, 1000u, out, 8u);
  ASSERT_EQ(b_mid.len, 0u);
  ASSERT_TRUE(!b_mid.certain);
  for (uint32_t i = 0u; i < 8u; ++i) ASSERT_EQ(out[i], 0xAA00u + i);
}

}  // namespace

int main(int argc, char** argv) { return ::arcjet_test::run_all(argc, argv); }
