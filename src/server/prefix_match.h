#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "../vision/vision_cache_key.h"

namespace arcjet::server {

/// Ticket 24 (telemetry for oMLX R4 / MTPLX R7): why did the longest shared prefix between this
/// request and an earlier one end where it did?
///
/// The tracker remembers the token ids the server forwarded for the last few conversations
/// (prompt tokens plus the tokens it generated) and, for each new prompt, finds the earlier
/// sequence it shares the longest prefix with. The reason says WHERE the new prompt left the old
/// sequence and, for the generated region, WHY the client's re-send differs from what the model
/// produced. It is observation only: it never changes what is prefilled or cached.
enum class MatchEnd : uint8_t {
  /// No earlier sequence shares even a few tokens (first request, or an unrelated prompt).
  NoHistory = 0,
  /// Diverges before the first user turn: tool list, system prompt or attribution line changed
  /// (a new session, another agent, or a client-side prompt change).
  SystemChanged,
  /// Diverges inside the earlier PROMPT region after the system prefix: history was edited,
  /// truncated, summarised (compaction) or reordered by the client.
  Edited,
  /// The new prompt is identical to the earlier prompt (retry / regenerate).
  IdenticalPrompt,
  /// The new prompt extends the whole earlier sequence: prompt and generated tokens all match.
  ReusedAll,
  /// Diverges inside the earlier GENERATED region: the client sent the answer back without the
  /// model's reasoning text (the `<think>` body was stripped).
  ThinkingStripped,
  /// Diverges inside the generated region with identical text but different token ids.
  Retokenized,
  /// Diverges inside the generated region and the text itself differs: the re-render of our own
  /// parsed answer (tool-call arguments, whitespace) is not byte-identical to what was generated.
  RenderDrift,
};

constexpr size_t kMatchEndCount = 8;

const char* match_end_name(MatchEnd reason) noexcept;

struct PrefixMatch {
  MatchEnd reason = MatchEnd::NoHistory;
  uint32_t prompt_tokens = 0;              // length of the new prompt
  uint32_t matched_tokens = 0;             // longest common prefix with the best earlier sequence
  uint32_t previous_prompt_tokens = 0;     // best earlier sequence: prompt part
  uint32_t previous_generated_tokens = 0;  // best earlier sequence: generated part
  uint32_t message_index = 0;              // chat turns (`<|im_start|>`) before the divergence
  bool in_system_prefix = false;           // divergence before the first user turn
};

/// Token ids and the id -> bytes map the tracker needs; supplied by the server (and by tests).
struct PrefixMatchVocab {
  uint32_t im_start = 0;
  uint32_t im_end = 0;
  uint32_t think_close = 0;
  std::vector<uint32_t> user_role;  // the token(s) that spell "user" right after `<|im_start|>`
  std::function<std::string(uint32_t)> token_bytes;
  /// T08: how a prompt begins that names the reasoning effort. A turn with only that line says nothing
  /// about which conversation it is, so it does not count as a match.
  std::vector<uint32_t> effort_line = {};
};

class PrefixMatchTracker {
 public:
  /// Sequences sharing fewer tokens than this count as unrelated.
  static constexpr uint32_t kMinMatchTokens = 16;

  explicit PrefixMatchTracker(PrefixMatchVocab vocab, size_t max_lineages = 4);

  /// Classifies `prompt` against the remembered sequences. Never mutates the history.
  /// V08: `spans` are the request's images; the shared prefix stops where they disagree with
  /// the remembered ones, so the tracker never reports reuse the engine would refuse.
  PrefixMatch classify(const std::vector<uint32_t>& prompt,
                       const std::vector<arcjet::vision::KeySpan>& spans = {}) const;

  /// Remembers a finished (or aborted) request: `generated` are the tokens the engine produced,
  /// including a trailing `<|im_end|>` when generation ended on one. A request whose prompt fully
  /// contained an earlier prompt replaces that lineage (same conversation, next turn); anything
  /// else becomes a new lineage and the least recently used one is dropped beyond the cap.
  void record(const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& generated,
              const std::vector<arcjet::vision::KeySpan>& spans = {});

  size_t lineage_count() const;

  /// Forgets every remembered sequence. The server calls it after a model swap: the engine's cached
  /// prefix went with the old model, so no earlier request can match any more.
  void clear();

 private:
  struct Lineage {
    std::vector<uint32_t> prompt;
    std::vector<uint32_t> generated;
    arcjet::vision::SpanQuery vision{};  // the images in `prompt` (V08)
  };
  static size_t common_prefix(const std::vector<uint32_t>& prompt, const Lineage& lin,
                              const arcjet::vision::SpanQuery& req_vision);
  PrefixMatch classify_locked(const std::vector<uint32_t>& prompt,
                              const arcjet::vision::SpanQuery& req_vision,
                              size_t* best_index) const;
  std::string bytes_of(const std::vector<uint32_t>& toks, size_t from, size_t max_tokens) const;

  PrefixMatchVocab vocab_;
  size_t max_lineages_;
  mutable std::mutex mu_;
  std::vector<Lineage> lineages_;  // most recently used first
};

/// Running totals across requests, reported on /health.
struct PrefixMatchTotals {
  uint64_t requests = 0;
  uint64_t prompt_tokens = 0;
  uint64_t matched_tokens = 0;  // what a perfect cache could have reused
  uint64_t cached_tokens = 0;   // what the engine actually reused
  uint64_t reasons[kMatchEndCount] = {};
  PrefixMatch last{};
  uint64_t last_cached_tokens = 0;
  bool has_last = false;

  void add(const PrefixMatch& m, uint64_t cached);
};

}  // namespace arcjet::server
