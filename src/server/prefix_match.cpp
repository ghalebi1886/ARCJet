#include "prefix_match.h"

#include <algorithm>
#include <utility>

namespace arcjet::server {

const char* match_end_name(MatchEnd reason) noexcept {
  switch (reason) {
    case MatchEnd::NoHistory: return "no_history";
    case MatchEnd::SystemChanged: return "system_changed";
    case MatchEnd::Edited: return "edited";
    case MatchEnd::IdenticalPrompt: return "identical_prompt";
    case MatchEnd::ReusedAll: return "reused_all";
    case MatchEnd::ThinkingStripped: return "thinking_stripped";
    case MatchEnd::Retokenized: return "retokenized";
    case MatchEnd::RenderDrift: return "render_drift";
  }
  return "no_history";
}

PrefixMatchTracker::PrefixMatchTracker(PrefixMatchVocab vocab, size_t max_lineages)
    : vocab_(std::move(vocab)), max_lineages_(std::max<size_t>(1u, max_lineages)) {}

size_t PrefixMatchTracker::lineage_count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return lineages_.size();
}

void PrefixMatchTracker::clear() {
  std::lock_guard<std::mutex> lk(mu_);
  lineages_.clear();
}

// Longest common prefix of `prompt` and (lin.prompt ++ lin.generated), without concatenating.
// V08: the shared prefix also stops where the images disagree and never inside one.
size_t PrefixMatchTracker::common_prefix(const std::vector<uint32_t>& prompt,
                                         const Lineage& lin,
                                         const arcjet::vision::SpanQuery& req_vision) {
  const size_t total = lin.prompt.size() + lin.generated.size();
  const size_t limit = std::min(prompt.size(), total);
  size_t i = 0;
  while (i < limit) {
    const uint32_t have = (i < lin.prompt.size()) ? lin.prompt[i] : lin.generated[i - lin.prompt.size()];
    if (prompt[i] != have) break;
    ++i;
  }
  return arcjet::vision::clip_cut(lin.vision, req_vision, static_cast<uint32_t>(i));
}

std::string PrefixMatchTracker::bytes_of(const std::vector<uint32_t>& toks, size_t from,
                                         size_t max_tokens) const {
  std::string out;
  const size_t end = std::min(toks.size(), from + max_tokens);
  for (size_t i = from; i < end; ++i) {
    if (vocab_.token_bytes) out += vocab_.token_bytes(toks[i]);
  }
  return out;
}

// Length of an opening turn that holds only the reasoning effort line, else 0.
static size_t effort_turn_tokens(const std::vector<uint32_t>& prompt, const PrefixMatchVocab& v) {
  const size_t n = v.effort_line.size();
  if (n == 0 || prompt.size() < n || !std::equal(v.effort_line.begin(), v.effort_line.end(), prompt.begin())) {
    return 0;
  }
  constexpr size_t kLevelAndEnd = 16;  // " xhigh.", even one token per byte, `<|im_end|>`, newline
  for (size_t i = n; i < prompt.size() && i < n + kLevelAndEnd; ++i) {
    if (prompt[i] == v.im_end) return i + 2u;
  }
  return 0;
}

PrefixMatch PrefixMatchTracker::classify_locked(const std::vector<uint32_t>& prompt,
                                                const arcjet::vision::SpanQuery& req_vision,
                                                size_t* best_index) const {
  PrefixMatch m;
  m.prompt_tokens = static_cast<uint32_t>(prompt.size());

  size_t best = lineages_.size();
  size_t best_len = 0;
  for (size_t i = 0; i < lineages_.size(); ++i) {  // most recent first: ties keep the newer one
    const size_t l = common_prefix(prompt, lineages_[i], req_vision);
    if (l > best_len) {
      best_len = l;
      best = i;
    }
  }
  if (best_index != nullptr) *best_index = best;
  m.matched_tokens = static_cast<uint32_t>(best_len);
  if (best == lineages_.size() || best_len < kMinMatchTokens + effort_turn_tokens(prompt, vocab_)) {
    m.reason = MatchEnd::NoHistory;
    return m;
  }

  const Lineage& lin = lineages_[best];
  const size_t n_prompt = lin.prompt.size();
  const size_t n_total = n_prompt + lin.generated.size();
  m.previous_prompt_tokens = static_cast<uint32_t>(n_prompt);
  m.previous_generated_tokens = static_cast<uint32_t>(lin.generated.size());

  // Where is the divergence in chat terms: how many turns precede it, and is it still inside the
  // system prefix (everything before the first user turn)?
  size_t first_user = prompt.size();
  uint32_t turns_before = 0;
  for (size_t i = 0; i < prompt.size(); ++i) {
    if (prompt[i] != vocab_.im_start) continue;
    const bool is_user =
        !vocab_.user_role.empty() && i + vocab_.user_role.size() < prompt.size() &&
        std::equal(vocab_.user_role.begin(), vocab_.user_role.end(), prompt.begin() + static_cast<std::ptrdiff_t>(i + 1));
    if (is_user && first_user == prompt.size()) first_user = i;
    if (i < best_len) ++turns_before;
  }
  m.message_index = turns_before;
  m.in_system_prefix = best_len < first_user;

  if (best_len == n_total) {
    m.reason = MatchEnd::ReusedAll;
    return m;
  }
  if (best_len < n_prompt) {
    // Strictly inside the earlier prompt region.
    m.reason = (best_len < prompt.size() && m.in_system_prefix) ? MatchEnd::SystemChanged
                                                                 : MatchEnd::Edited;
    return m;
  }
  if (best_len == prompt.size()) {
    // The new prompt ended exactly where the earlier prompt did, or inside its generated part.
    m.reason = (best_len == n_prompt) ? MatchEnd::IdenticalPrompt : MatchEnd::Edited;
    return m;
  }

  // Diverges inside the earlier GENERATED region (n_prompt <= best_len < n_total).
  const size_t g = best_len - n_prompt;
  if (prompt[best_len] == vocab_.think_close) {
    for (size_t j = g; j < lin.generated.size(); ++j) {
      if (lin.generated[j] == vocab_.think_close) {
        m.reason = MatchEnd::ThinkingStripped;  // client dropped the reasoning text, kept `</think>`
        return m;
      }
    }
  }
  constexpr size_t kCompareTokens = 64;
  const std::string a = bytes_of(lin.generated, g, kCompareTokens);
  const std::string b = bytes_of(prompt, best_len, kCompareTokens);
  size_t same = 0;
  while (same < a.size() && same < b.size() && a[same] == b[same]) ++same;
  const size_t need = std::max(vocab_.token_bytes ? vocab_.token_bytes(lin.generated[g]).size() : 0u,
                               vocab_.token_bytes ? vocab_.token_bytes(prompt[best_len]).size() : 0u);
  m.reason = (same > 0 && same >= need) ? MatchEnd::Retokenized : MatchEnd::RenderDrift;
  return m;
}

PrefixMatch PrefixMatchTracker::classify(const std::vector<uint32_t>& prompt,
                                       const std::vector<arcjet::vision::KeySpan>& spans) const {
  std::lock_guard<std::mutex> lk(mu_);
  const arcjet::vision::SpanQuery q =
      arcjet::vision::make_span_query(prompt.data(), prompt.size(), spans);
  return classify_locked(prompt, q, nullptr);
}

void PrefixMatchTracker::record(const std::vector<uint32_t>& prompt,
                                const std::vector<uint32_t>& generated,
                                const std::vector<arcjet::vision::KeySpan>& spans) {
  std::lock_guard<std::mutex> lk(mu_);
  size_t best = lineages_.size();
  const arcjet::vision::SpanQuery q =
      arcjet::vision::make_span_query(prompt.data(), prompt.size(), spans);
  const PrefixMatch m = classify_locked(prompt, q, &best);
  Lineage next{prompt, generated,
               arcjet::vision::make_span_query(prompt.data(), prompt.size(), spans)};
  // Same conversation, next turn: the new prompt contains the whole earlier PROMPT.
  const bool continues = best < lineages_.size() && m.reason != MatchEnd::NoHistory &&
                         m.matched_tokens >= lineages_[best].prompt.size();
  if (continues) lineages_.erase(lineages_.begin() + static_cast<std::ptrdiff_t>(best));
  lineages_.insert(lineages_.begin(), std::move(next));
  if (lineages_.size() > max_lineages_) lineages_.resize(max_lineages_);
}

void PrefixMatchTotals::add(const PrefixMatch& m, uint64_t cached) {
  ++requests;
  prompt_tokens += m.prompt_tokens;
  matched_tokens += m.matched_tokens;
  cached_tokens += cached;
  const auto idx = static_cast<size_t>(m.reason);
  if (idx < kMatchEndCount) ++reasons[idx];
  last = m;
  last_cached_tokens = cached;
  has_last = true;
}

}  // namespace arcjet::server
