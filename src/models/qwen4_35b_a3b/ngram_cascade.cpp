#include "ngram_cascade.h"

#include "vision_rows.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace arcjet::models::qwen4 {

namespace {

inline uint64_t fnv1a_ngram(const uint32_t* tokens, uint32_t n) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (uint32_t i = 0u; i < n; ++i) {
    h ^= static_cast<uint64_t>(tokens[i]);
    h *= 1099511628211ULL;
  }
  // Mix upper bits into lower bucket bits to reduce collisions on sequential token IDs.
  h ^= (h >> 33u);
  h *= 0xFF51AFD7ED558CCDULL;
  h ^= (h >> 33u);
  return h;
}

}  // namespace

// ============================================================================
// DraftTreeProposal
// ============================================================================

void DraftTreeProposal::reset_with_root(uint32_t root_token) noexcept {
  active_b = 1u;
  tokens.fill(root_token);
  parent.fill(-1);
  depth.fill(0u);
  ancestor_mask.fill(0u);
  node_probs.fill(0.0f);
  node_reach.fill(0.0f);
  num_children.fill(0u);
  for (auto& ch : children) ch.fill(0u);
  source.fill(DraftNodeSource::kRoot);
  is_ngram.fill(0u);
  node_has_neural_draft.fill(false);

  tokens[0] = root_token;
  parent[0] = -1;
  depth[0] = 0u;
  ancestor_mask[0] = 1u;
  node_probs[0] = 1.0f;
  node_reach[0] = 1.0f;
  source[0] = DraftNodeSource::kRoot;
  is_ngram[0] = 0u;

  is_tree = false;
  fast_root_used = false;
  neural_nodes = 0u;
  ngram_nodes = 0u;
  cascade_stage = NgramStage::kNone;
  finalize_topology();
}

int DraftTreeProposal::add_node(uint32_t parent_idx,
                                uint32_t token,
                                float step_prob,
                                float reach,
                                DraftNodeSource src,
                                bool ngram_flag) noexcept {
  if (parent_idx >= active_b || active_b >= kDraftTreeMaxNodes) return -1;
  const uint8_t nc = num_children[parent_idx];
  for (uint8_t k = 0u; k < nc; ++k) {
    const uint32_t ch = children[parent_idx][k];
    if (tokens[ch] == token) return -1;
  }
  if (nc >= 4u) return -1;

  const uint32_t idx = active_b++;
  tokens[idx] = token;
  parent[idx] = static_cast<int8_t>(parent_idx);
  depth[idx] = static_cast<uint8_t>(depth[parent_idx] + 1u);
  ancestor_mask[idx] =
      static_cast<uint16_t>(ancestor_mask[parent_idx] | static_cast<uint16_t>(1u << idx));
  node_probs[idx] = step_prob;
  node_reach[idx] = reach;
  source[idx] = src;
  is_ngram[idx] = ngram_flag ? 1u : 0u;
  children[parent_idx][nc] = static_cast<uint8_t>(idx);
  num_children[parent_idx] = static_cast<uint8_t>(nc + 1u);
  return static_cast<int>(idx);
}

void DraftTreeProposal::finalize_topology() noexcept {
  if (active_b > kDraftTreeMaxNodes) active_b = kDraftTreeMaxNodes;
  if (active_b > 0u) {
    parent[0] = -1;
    depth[0] = 0u;
    ancestor_mask[0] = 1u;
  }
  for (uint32_t i = active_b; i < kDraftTreeMaxNodes; ++i) {
    parent[i] = -1;
    depth[i] = 0u;
    ancestor_mask[i] = 0u;
    num_children[i] = 0u;
    is_ngram[i] = 0u;
    node_has_neural_draft[i] = false;
  }

  bool branching = false;
  uint32_t ng_cnt = 0u;
  uint32_t neu_cnt = 0u;
  for (uint32_t i = 1u; i < active_b; ++i) {
    if (parent[i] != static_cast<int8_t>(i - 1u)) branching = true;
    if (is_ngram[i] != 0u) {
      ++ng_cnt;
    } else {
      ++neu_cnt;
    }
  }
  is_tree = branching && (active_b >= 2u);
  ngram_nodes = ng_cnt;
  neural_nodes = neu_cnt;

  for (uint32_t k = 0u; k < 8u; ++k) {
    const uint32_t lo = static_cast<uint32_t>(ancestor_mask[2u * k]);
    const uint32_t hi = static_cast<uint32_t>(ancestor_mask[2u * k + 1u]);
    packed_topo.anc_packed[k] = lo | (hi << 16u);
  }
  uint32_t plo = 0u;
  uint32_t phi = 0u;
  for (uint32_t i = 0u; i < kDraftTreeMaxNodes; ++i) {
    const uint32_t nib =
        (i < active_b && parent[i] >= 0) ? (static_cast<uint32_t>(parent[i]) & 0xFu) : 0xFu;
    if (i < 8u) {
      plo |= (nib << (4u * i));
    } else {
      phi |= (nib << (4u * (i - 8u)));
    }
  }
  packed_topo.parent_lo = plo;
  packed_topo.parent_hi = phi;
}

// ============================================================================
// NgramCascade
// ============================================================================

NgramCascade::NgramCascade(const NgramCascadeConfig& cfg)
    : cfg_(cfg),
      ema_(std::clamp(cfg.initial_ema, 0.0, 1.0)),
      ring_(kRingCapacity, 0u),
      table3_(static_cast<size_t>(kNumBuckets) * kWays),
      table4_(static_cast<size_t>(kNumBuckets) * kWays) {}

uint64_t NgramCascade::static_memory_bytes() const noexcept {
  return static_cast<uint64_t>(ring_.capacity()) * sizeof(uint32_t) +
         static_cast<uint64_t>(table3_.capacity() + table4_.capacity()) * sizeof(BucketEntry);
}

void NgramCascade::set_ema(double value) noexcept {
  if (!std::isfinite(value)) return;
  ema_ = std::clamp(value, 0.0, 1.0);
}

void NgramCascade::reset() noexcept {
  total_tokens_ = 0ULL;
  ema_ = std::clamp(cfg_.initial_ema, 0.0, 1.0);
  non_ngram_steps_ = 0u;
  ++generation_;
  if (generation_ == 0u) {
    // Wraparound every 2^32 resets: clear entries in-place with zero heap allocations.
    for (auto& e : table3_) e.gen = 0u;
    for (auto& e : table4_) e.gen = 0u;
    generation_ = 1u;
  }
}

void NgramCascade::insert_bucket(std::vector<BucketEntry>& table,
                                 uint64_t hash,
                                 uint64_t end_pos) noexcept {
  const size_t base = static_cast<size_t>(hash & kBucketMask) * kWays;
  BucketEntry* slots = table.data() + base;

  // Keep up to `kWays` (8) most recent end positions in MRU order. Refresh in-place if `(tag,
  // end_pos)` is already present; if the bucket is full and a single hot 4-gram already fills
  // >= 5 ways, evict its oldest duplicate so colliding distinct 4-grams in a large code file
  // are preserved.
  uint32_t evict_way = kWays;
  uint32_t same_tag_count = 0u;
  uint32_t oldest_same_tag = kWays - 1u;
  for (uint32_t w = 0u; w < kWays; ++w) {
    const BucketEntry& e = slots[w];
    if (e.gen != generation_) {
      if (evict_way == kWays) evict_way = w;
      continue;
    }
    if (e.tag == hash) {
      if (e.end_pos == end_pos) {
        if (w == 0u) return;
        const BucketEntry cur = slots[w];
        for (uint32_t k = w; k > 0u; --k) slots[k] = slots[k - 1u];
        slots[0] = cur;
        return;
      }
      ++same_tag_count;
      oldest_same_tag = w;
    }
  }
  if (evict_way == kWays) {
    evict_way = (same_tag_count >= 5u && same_tag_count < kWays) ? oldest_same_tag : (kWays - 1u);
  }
  for (uint32_t k = evict_way; k > 0u; --k) {
    slots[k] = slots[k - 1u];
  }
  slots[0].tag = hash;
  slots[0].end_pos = end_pos;
  slots[0].gen = generation_;
}

void NgramCascade::index_end_pos(uint64_t end_pos) noexcept {
  // ADR-0010 §3: media placeholder ids never seed, enter, or head a draft continuation.
  if (vision::is_forbidden_draft_id(ring_at(end_pos))) return;
  const uint64_t lo = ring_start();
  if (end_pos >= lo + 3ULL) {
    const uint32_t g3[3] = {
        ring_at(end_pos - 3ULL),
        ring_at(end_pos - 2ULL),
        ring_at(end_pos - 1ULL),
    };
    if (!vision::is_forbidden_draft_id(g3[0]) && !vision::is_forbidden_draft_id(g3[1]) &&
        !vision::is_forbidden_draft_id(g3[2])) {
      insert_bucket(table3_, fnv1a_ngram(g3, 3u), end_pos);
    }
  }
  if (end_pos >= lo + 4ULL) {
    const uint32_t g4[4] = {
        ring_at(end_pos - 4ULL),
        ring_at(end_pos - 3ULL),
        ring_at(end_pos - 2ULL),
        ring_at(end_pos - 1ULL),
    };
    if (!vision::is_forbidden_draft_id(g4[0]) && !vision::is_forbidden_draft_id(g4[1]) &&
        !vision::is_forbidden_draft_id(g4[2]) && !vision::is_forbidden_draft_id(g4[3])) {
      insert_bucket(table4_, fnv1a_ngram(g4, 4u), end_pos);
    }
  }
}

void NgramCascade::feed_token(uint32_t token) noexcept {
  const uint64_t prev_end = total_tokens_;
  ring_[static_cast<size_t>(prev_end & kRingMask)] = token;
  ++total_tokens_;
  // Index `prev_end` only once a real following token exists at `prev_end`, matching Veltra's
  // `index_upto(ctx, ctx.size() - 1)` so the current suffix never self-matches at period == 0.
  if (prev_end >= 3ULL) {
    index_end_pos(prev_end);
  }
}

void NgramCascade::feed_tokens(const uint32_t* tokens, size_t count) noexcept {
  if (!tokens || count == 0u) return;
  for (size_t i = 0u; i < count; ++i) {
    feed_token(tokens[i]);
  }
}

void NgramCascade::sync_history(const uint32_t* history, size_t len) noexcept {
  if (!history || len == 0u) {
    // Clear token state without altering online EMA.
    total_tokens_ = 0ULL;
    ++generation_;
    if (generation_ == 0u) {
      for (auto& e : table3_) e.gen = 0u;
      for (auto& e : table4_) e.gen = 0u;
      generation_ = 1u;
    }
    return;
  }

  // Fast-path incremental extension when the existing ring matches the corresponding prefix.
  if (total_tokens_ > 0ULL && static_cast<uint64_t>(len) >= total_tokens_) {
    const uint64_t lo = ring_start();
    bool matches = true;
    for (uint64_t pos = lo; pos < total_tokens_; ++pos) {
      if (ring_at(pos) != history[static_cast<size_t>(pos)]) {
        matches = false;
        break;
      }
    }
    if (matches) {
      for (uint64_t pos = total_tokens_; pos < static_cast<uint64_t>(len); ++pos) {
        feed_token(history[static_cast<size_t>(pos)]);
      }
      return;
    }
  }

  // Divergence or rewind: O(1) generation bump and bounded ring refill (preserving EMA).
  total_tokens_ = 0ULL;
  ++generation_;
  if (generation_ == 0u) {
    for (auto& e : table3_) e.gen = 0u;
    for (auto& e : table4_) e.gen = 0u;
    generation_ = 1u;
  }
  const size_t start = (len > kRingCapacity) ? (len - kRingCapacity) : 0u;
  feed_tokens(history + start, len - start);
}

void NgramCascade::sync_history_with_tail(const uint32_t* prefix,
                                          size_t prefix_len,
                                          uint32_t tail_token) noexcept {
  const size_t eff_prefix = (prefix != nullptr) ? prefix_len : 0u;
  const uint64_t total_len = static_cast<uint64_t>(eff_prefix) + 1ULL;
  auto at = [&](uint64_t pos) noexcept -> uint32_t {
    return (pos < static_cast<uint64_t>(eff_prefix)) ? prefix[static_cast<size_t>(pos)]
                                                     : tail_token;
  };

  if (total_tokens_ > 0ULL && total_len >= total_tokens_) {
    const uint64_t lo = ring_start();
    bool matches = true;
    for (uint64_t pos = lo; pos < total_tokens_; ++pos) {
      if (ring_at(pos) != at(pos)) {
        matches = false;
        break;
      }
    }
    if (matches) {
      for (uint64_t pos = total_tokens_; pos < total_len; ++pos) {
        feed_token(at(pos));
      }
      return;
    }
  }

  // Divergence or rewind: O(1) generation bump and bounded ring refill (preserving EMA).
  total_tokens_ = 0ULL;
  ++generation_;
  if (generation_ == 0u) {
    for (auto& e : table3_) e.gen = 0u;
    for (auto& e : table4_) e.gen = 0u;
    generation_ = 1u;
  }
  const uint64_t start = (total_len > static_cast<uint64_t>(kRingCapacity))
                             ? (total_len - static_cast<uint64_t>(kRingCapacity))
                             : 0ULL;
  for (uint64_t pos = start; pos < total_len; ++pos) {
    feed_token(at(pos));
  }
}

NgramCascade::MatchResult NgramCascade::find_best_match(const uint32_t* extra,
                                                        uint32_t extra_len,
                                                        uint32_t min_match,
                                                        bool allow_3gram,
                                                        uint32_t target_draft_len) const noexcept {
  MatchResult best{};
  uint32_t best_proj = 0u;
  uint32_t best_avail = 0u;
  const uint64_t query_len = total_tokens_ + static_cast<uint64_t>(extra_len);
  const uint64_t lo = ring_start();
  if (query_len < 3ULL || total_tokens_ < 4ULL) return best;
  const uint32_t eff_target = std::max<uint32_t>(1u, target_draft_len);

  auto query_at = [&](uint64_t abs_pos) noexcept -> uint32_t {
    if (abs_pos < total_tokens_) {
      return ring_at(abs_pos);
    }
    return extra[static_cast<size_t>(abs_pos - total_tokens_)];
  };

  auto check_table = [&](const std::vector<BucketEntry>& table, uint32_t n) noexcept {
    if (query_len < static_cast<uint64_t>(n)) return;
    if (query_len - static_cast<uint64_t>(n) < lo) return;
    uint32_t key_toks[4]{};
    for (uint32_t i = 0u; i < n; ++i) {
      key_toks[i] = query_at(query_len - static_cast<uint64_t>(n) + i);
      if (vision::is_forbidden_draft_id(key_toks[i])) return;
    }
    const uint64_t h = fnv1a_ngram(key_toks, n);
    const size_t base = static_cast<size_t>(h & kBucketMask) * kWays;

    for (uint32_t w = 0u; w < kWays; ++w) {
      const BucketEntry& ent = table[base + w];
      if (ent.gen != generation_ || ent.tag != h) continue;
      const uint64_t e = ent.end_pos;
      if (e >= query_len || e >= total_tokens_) continue;
      if (e < lo + static_cast<uint64_t>(n)) continue;
      if (vision::is_forbidden_draft_id(ring_at(e))) continue;

      // Exact backward verification up to kMaxMatchLen (eliminates hash collisions and stops
      // at any media placeholder fence).
      uint32_t ml = 0u;
      while (ml < kMaxMatchLen) {
        const uint64_t qpos = query_len - 1ULL - ml;
        const uint64_t epos = e - 1ULL - ml;
        if (qpos < lo || epos < lo) break;
        const uint32_t qt = query_at(qpos);
        if (vision::is_forbidden_draft_id(qt) || qt != ring_at(epos)) break;
        ++ml;
        if (qpos == 0ULL || epos == 0ULL) break;
      }
      if (ml < n || ml < min_match) continue;

      const uint64_t period64 = query_len - e;
      if (period64 == 0ULL) continue;
      // v1.5 T23 projected usable length ranking: `min(avail, floor(4 * strict / 3))`,
      // stopping both at the target cap and at the first media placeholder in the continuation
      // so a placeholder-fenced occurrence never shadows a clean text continuation.
      const uint32_t raw_avail = static_cast<uint32_t>(
          std::min<uint64_t>(period64, static_cast<uint64_t>(eff_target)));
      uint32_t avail = 0u;
      while (avail < raw_avail) {
        const uint64_t src = e + static_cast<uint64_t>(avail);
        const uint32_t ct = (src < total_tokens_)
                                ? ring_at(src)
                                : ((src < query_len && extra != nullptr)
                                       ? extra[static_cast<size_t>(src - total_tokens_)]
                                       : 0u);
        if (vision::is_forbidden_draft_id(ct)) break;
        ++avail;
      }
      if (avail == 0u) continue;
      const uint32_t max_by_ext = static_cast<uint32_t>((4ULL * static_cast<uint64_t>(ml)) / 3ULL);
      const uint32_t proj = std::min(avail, max_by_ext);

      const bool better =
          !best.found || proj > best_proj ||
          (proj == best_proj &&
           (avail > best_avail ||
            (avail == best_avail &&
             (ml > best.match_len || (ml == best.match_len && e > best.end_pos)))));
      if (better) {
        best.found = true;
        best.end_pos = e;
        best.match_len = ml;
        best.period = static_cast<uint32_t>(std::min<uint64_t>(period64, 0xFFFFFFFFULL));
        best_proj = proj;
        best_avail = avail;
      }
    }
  };

  check_table(table4_, 4u);
  if (!best.found && allow_3gram) {
    check_table(table3_, 3u);
  }
  return best;
}

uint32_t NgramCascade::extract_continuation(const MatchResult& m,
                                            const uint32_t* extra,
                                            uint32_t extra_len,
                                            uint32_t max_len,
                                            uint32_t* out_tokens) const noexcept {
  if (!m.found || m.period == 0u || max_len == 0u || !out_tokens) return 0u;
  const uint64_t period = static_cast<uint64_t>(m.period);
  const uint64_t query_len = total_tokens_ + static_cast<uint64_t>(extra_len);
  uint32_t out_n = 0u;
  for (uint32_t k = 0u; k < max_len; ++k) {
    const uint64_t src = m.end_pos + (static_cast<uint64_t>(k) % period);
    uint32_t tok = 0u;
    if (src < total_tokens_) {
      tok = ring_at(src);
    } else if (src < query_len && extra != nullptr) {
      tok = extra[static_cast<size_t>(src - total_tokens_)];
    } else {
      break;
    }
    if (vision::is_forbidden_draft_id(tok)) break;
    out_tokens[out_n++] = tok;
  }
  return out_n;
}

NgramProposal NgramCascade::propose_stage0(uint32_t max_draft) const noexcept {
  NgramProposal prop{};
  if (!cfg_.enabled || ema_ < cfg_.stage0_min_ema) return prop;
  const uint32_t cap = std::min({max_draft, cfg_.stage0_max_draft, kDraftTreeMaxNodes - 1u});
  if (cap < cfg_.stage0_min_draft) return prop;

  const MatchResult m = find_best_match(nullptr, 0u, cfg_.stage0_min_match, /*allow_3gram=*/false,
                                        /*target_draft_len=*/cap);
  if (!m.found) return prop;

  const uint32_t len = extract_continuation(m, nullptr, 0u, cap, prop.tokens.data());
  if (len < cfg_.stage0_min_draft) {
    prop.len = 0u;
    return prop;
  }
  prop.len = len;
  prop.ngram_count = len;
  prop.match_len = m.match_len;
  prop.period = m.period;
  prop.stage = NgramStage::kStage0PreMtp;
  return prop;
}

NgramProposal NgramCascade::propose_stage15(uint32_t mtp_token,
                                            float mtp_p1,
                                            uint32_t max_draft) const noexcept {
  NgramProposal prop{};
  if (!cfg_.enabled) return prop;
  if (vision::is_forbidden_draft_id(mtp_token)) return prop;
  if (!std::isfinite(mtp_p1) || mtp_p1 < cfg_.stage15_min_mtp_p1) return prop;
  if (ema_ < cfg_.stage15_min_ema) return prop;

  const uint32_t total_cap = std::min({max_draft, cfg_.stage15_max_total, kDraftTreeMaxNodes - 1u});
  if (total_cap <= cfg_.stage15_min_ng_len) return prop;
  const uint32_t ng_avail = total_cap - 1u;

  const MatchResult m = find_best_match(&mtp_token, 1u, cfg_.stage15_min_match,
                                        /*allow_3gram=*/false, /*target_draft_len=*/ng_avail);
  if (!m.found) return prop;

  uint32_t ng_cap = ng_avail;
  if (ng_cap > cfg_.stage15_short_cap &&
      (m.match_len < cfg_.stage0_min_match || ema_ < cfg_.stage0_min_ema)) {
    ng_cap = cfg_.stage15_short_cap;
  }
  if (ng_cap < cfg_.stage15_min_ng_len) return prop;

  prop.tokens[0] = mtp_token;
  const uint32_t ng_len =
      extract_continuation(m, &mtp_token, 1u, ng_cap, prop.tokens.data() + 1u);
  if (ng_len < cfg_.stage15_min_ng_len) {
    prop.len = 0u;
    return prop;
  }

  prop.len = 1u + ng_len;
  prop.ngram_count = ng_len;
  prop.match_len = m.match_len;
  prop.period = m.period;
  prop.stage = NgramStage::kStage15PostMtp;
  return prop;
}

uint32_t NgramCascade::graft_tree_leaf(DraftTreeProposal& tree,
                                       uint32_t max_total_nodes) const noexcept {
  if (!cfg_.enabled || ema_ < cfg_.stage3_min_ema) return 0u;
  const uint32_t hard_cap = std::min(max_total_nodes, kDraftTreeMaxNodes);
  if (tree.active_b < 2u || tree.active_b >= hard_cap) return 0u;

  const uint32_t avail = std::min(cfg_.stage3_max_graft, hard_cap - tree.active_b);
  if (avail < cfg_.stage3_min_graft) return 0u;

  // Select deepest leaf; break ties by highest cumulative reach probability.
  uint32_t best_leaf = 0u;
  for (uint32_t u = 1u; u < tree.active_b; ++u) {
    if (tree.num_children[u] != 0u) continue;
    if (best_leaf == 0u || tree.depth[u] > tree.depth[best_leaf] ||
        (tree.depth[u] == tree.depth[best_leaf] &&
         tree.node_reach[u] > tree.node_reach[best_leaf])) {
      best_leaf = u;
    }
  }
  if (best_leaf == 0u || tree.node_reach[best_leaf] < cfg_.stage3_min_reach) return 0u;

  // Reconstruct root-excluded leaf path on stack (zero heap allocations).
  uint32_t rev_path[kDraftTreeMaxNodes]{};
  uint32_t path_len = 0u;
  for (int cur = static_cast<int>(best_leaf); cur > 0 && path_len < kDraftTreeMaxNodes;
       cur = static_cast<int>(tree.parent[static_cast<uint32_t>(cur)])) {
    rev_path[path_len++] = tree.tokens[static_cast<uint32_t>(cur)];
  }
  if (path_len == 0u) return 0u;

  uint32_t leaf_path[kDraftTreeMaxNodes]{};
  for (uint32_t i = 0u; i < path_len; ++i) {
    leaf_path[i] = rev_path[path_len - 1u - i];
  }

  const bool allow3 = (cfg_.stage3_min_match <= 3u);
  const MatchResult m = find_best_match(leaf_path, path_len, cfg_.stage3_min_match, allow3,
                                        /*target_draft_len=*/avail);
  if (!m.found) return 0u;

  uint32_t ext[kDraftTreeMaxNodes]{};
  const uint32_t ext_len = extract_continuation(m, leaf_path, path_len, avail, ext);
  if (ext_len < cfg_.stage3_min_graft) return 0u;

  uint32_t cur_parent = best_leaf;
  uint32_t grafted = 0u;
  for (uint32_t i = 0u; i < ext_len && tree.active_b < hard_cap; ++i) {
    const float next_reach = tree.node_reach[cur_parent] * 0.5f;
    const int added = tree.add_node(cur_parent, ext[i], 0.5f, next_reach,
                                    DraftNodeSource::kNgramGraft, /*ngram_flag=*/true);
    if (added < 0) break;
    cur_parent = static_cast<uint32_t>(added);
    ++grafted;
  }

  if (grafted > 0u) {
    tree.cascade_stage = NgramStage::kStage3LeafGraft;
    tree.finalize_topology();
  }
  return grafted;
}

void NgramCascade::observe_ngram_outcome(uint32_t ngram_drafted,
                                         uint32_t ngram_accepted) noexcept {
  if (ngram_drafted == 0u) return;
  non_ngram_steps_ = 0u;
  const uint32_t acc = std::min(ngram_accepted, ngram_drafted);
  if (acc == 0u) {
    ema_ *= cfg_.miss_decay;
  } else {
    const double rate = static_cast<double>(acc) / static_cast<double>(ngram_drafted);
    ema_ = cfg_.hit_decay * ema_ + (1.0 - cfg_.hit_decay) * rate;
  }
  ema_ = std::clamp(ema_, 0.0, 1.0);
}

void NgramCascade::tick_non_ngram_step() noexcept {
  if (non_ngram_steps_ < 0xFFFFFFFFu) ++non_ngram_steps_;
  const double target = std::clamp(cfg_.initial_ema, 0.0, 1.0);
  if (non_ngram_steps_ >= cfg_.recovery_cooldown_steps && ema_ < target) {
    ema_ = std::min(target, ema_ + std::max(0.0, cfg_.recovery_step_delta));
  }
}

void NgramCascade::on_phase_exit_think() noexcept {
  non_ngram_steps_ = 0u;
  const double target = std::clamp(cfg_.initial_ema, 0.0, 1.0);
  if (ema_ < target) {
    ema_ = target;
  }
}

void NgramCascade::build_linear_proposal_tree(uint32_t root_token,
                                              const NgramProposal& prop,
                                              DraftTreeProposal& out) noexcept {
  out.reset_with_root(root_token);
  out.cascade_stage = prop.stage;
  const uint32_t max_steps = std::min<uint32_t>(prop.len, kDraftTreeMaxNodes - 1u);
  uint32_t cur_parent = 0u;
  for (uint32_t i = 0u; i < max_steps; ++i) {
    const bool is_mtp0 = (prop.stage == NgramStage::kStage15PostMtp && i == 0u);
    const DraftNodeSource src = is_mtp0 ? DraftNodeSource::kMtpPrimary : DraftNodeSource::kNgramGraft;
    const int idx = out.add_node(cur_parent, prop.tokens[i], 1.0f, 1.0f, src, !is_mtp0);
    if (idx < 0) break;
    cur_parent = static_cast<uint32_t>(idx);
  }
  out.finalize_topology();
}

}  // namespace arcjet::models::qwen4
