#pragma once

// Ticket 54 (v1.4 Roadmap #8): 64-Token Paged QSA RadixCache (pure-host header, zero GPU deps).
//
// Manages physical 64-token KV pages `[0 .. num_pages - 1]` with:
//   - Content-addressed Radix Prefix Tree (64-token page hashes + exact 64-token verification),
//   - Zero-copy multi-agent prefix sharing via page refcounts (`copied_pages == 0`),
//   - Copy-on-Write (CoW) partial tail page allocation on mid-page divergence,
//   - Non-destructive capacity check before strict LRU unpinned leaf-page eviction,
//   - Free-list recycling of dead TreeNode and released SlotRecord indices (bounded memory),
//   - In-place multi-turn slot growth (`grow_slot`),
//   - Dense `page_table` export matching Wave 1's `xe::seq::PagedKvDesc`
//     (`phys_row = (pt[pt_offset + (pos >> 6)] << 6) | (pos & 63)`).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../vision/vision_cache_key.h"

namespace arcjet::models::qwen4 {

inline constexpr uint32_t kPagedKvPageTokens = 64u;
inline constexpr uint32_t kPagedKvPageShift = 6u;
inline constexpr uint32_t kPagedKvPageMask = kPagedKvPageTokens - 1u;

/// Exact physical row mapping matching Wave 1's `xe::seq::PagedKvDesc` OpenCL C kernels.
inline constexpr uint32_t paged_kv_row(uint32_t pos,
                                       const uint32_t* page_table,
                                       uint32_t pt_offset = 0u) noexcept {
  return (page_table[pt_offset + (pos >> kPagedKvPageShift)] << kPagedKvPageShift) |
         (pos & kPagedKvPageMask);
}

struct PagedAcquireResult {
  bool ok = false;
  int slot_id = -1;
  uint32_t shared_full_pages = 0u;
  uint32_t copied_pages = 0u;    // Always 0 for shared full prefix pages (zero-copy refcount share)
  uint32_t cow_tail_pages = 0u;  // 1 when a fork diverges mid-page (CoW partial tail page), else 0
  uint32_t evicted_pages = 0u;   // Unpinned LRU leaf pages evicted to satisfy this acquire
  uint32_t reused_tokens = 0u;   // shared_full_pages * 64
  std::vector<uint32_t> page_table;
};

struct PagedRadixStats {
  uint32_t total_pages = 0u;
  uint32_t free_pages = 0u;
  uint32_t pinned_pages = 0u;
  uint32_t cached_unpinned_pages = 0u;
  uint64_t total_shared_page_hits = 0ULL;
  uint64_t total_cow_tail_pages = 0ULL;
  uint64_t total_evicted_pages = 0ULL;
  uint64_t total_zero_copy_rows_saved = 0ULL;
};

class PagedRadixPool {
 public:
  explicit PagedRadixPool(uint32_t num_pages = 0u) { reset(num_pages); }

  void reset(uint32_t num_pages) {
    total_pages_ = num_pages;
    pages_.assign(num_pages, PhysicalPage{});
    free_list_.clear();
    free_list_.reserve(num_pages);
    // Push in reverse order so physical page IDs allocate starting from 0.
    for (uint32_t i = num_pages; i-- > 0u;) {
      free_list_.push_back(i);
      pages_[i].in_free_list = true;
    }
    nodes_.clear();
    free_node_ids_.clear();
    TreeNode root{};
    root.parent = -1;
    root.alive = true;
    nodes_.push_back(std::move(root));
    slots_.clear();
    free_slot_ids_.clear();
    clock_ = 0ULL;
    total_shared_page_hits_ = 0ULL;
    total_cow_tail_pages_ = 0ULL;
    total_evicted_pages_ = 0ULL;
  }

  /// Acquire a paged slot covering `need_tokens` (at least `tokens.size()`), sharing all matching
  /// resident 64-token prefix pages with zero KV byte copies (`refcount++`). Non-destructive on
  /// failure: verifies enough free + evictable unpinned leaf pages exist BEFORE evicting anything.
  PagedAcquireResult acquire_slot(const std::vector<uint32_t>& tokens, uint32_t need_tokens,
                                const arcjet::vision::SpanQuery& req_vision = {}) {
    PagedAcquireResult res{};
    if (total_pages_ == 0u) return res;

    // Compute page count in uint64_t to prevent uint32_t overflow for large `need_tokens`.
    const uint64_t eff_tokens =
        std::max<uint64_t>(static_cast<uint64_t>(need_tokens), static_cast<uint64_t>(tokens.size()));
    const uint64_t need_pages64 = std::max<uint64_t>(
        1ULL, (eff_tokens + static_cast<uint64_t>(kPagedKvPageTokens) - 1ULL) /
                  static_cast<uint64_t>(kPagedKvPageTokens));
    if (need_pages64 > static_cast<uint64_t>(total_pages_)) return res;
    const uint32_t need_pages = static_cast<uint32_t>(need_pages64);

    // 1. Walk the radix prefix tree over full 64-token pages.
    const uint32_t full_pages = static_cast<uint32_t>(tokens.size() / kPagedKvPageTokens);
    std::vector<uint32_t> matched_phys;
    std::vector<int32_t> matched_nodes;
    matched_phys.reserve(std::min(full_pages, need_pages));
    matched_nodes.reserve(std::min(full_pages, need_pages));

    int32_t cur = 0;  // root
    bool cow_tail = false;
    const uint32_t match_lim = std::min(full_pages, need_pages);
    for (uint32_t p = 0u; p < match_lim; ++p) {
      const uint32_t* page_toks = tokens.data() + static_cast<size_t>(p) * kPagedKvPageTokens;
      const uint64_t h = hash_page_tokens(page_toks);
      // V08: a page is shared only when the images inside it are the same images.
      const arcjet::vision::SpanQuery page_vision =
          arcjet::vision::sub_span_query(page_toks, kPagedKvPageTokens, p * kPagedKvPageTokens,
                                         req_vision.spans.data(), req_vision.spans.size());
      const int32_t child = find_exact_child(cur, h, page_toks, page_vision);
      if (child >= 0) {
        const uint32_t phys = nodes_[static_cast<size_t>(child)].phys_page;
        matched_phys.push_back(phys);
        matched_nodes.push_back(child);
        cur = child;
      } else {
        if (has_partial_prefix_child(cur, page_toks, kPagedKvPageTokens, page_vision)) {
          cow_tail = true;
        }
        break;
      }
    }
    if (!cow_tail && matched_phys.size() == full_pages) {
      const size_t rem_tokens = tokens.size() - static_cast<size_t>(full_pages) * kPagedKvPageTokens;
      if (rem_tokens > 0u) {
        const uint32_t* tail_toks =
            tokens.data() + static_cast<size_t>(full_pages) * kPagedKvPageTokens;
        const arcjet::vision::SpanQuery tail_vision = arcjet::vision::sub_span_query(
            tail_toks, rem_tokens, full_pages * kPagedKvPageTokens, req_vision.spans.data(),
            req_vision.spans.size());
        if (has_partial_prefix_child(cur, tail_toks, static_cast<uint32_t>(rem_tokens),
                                     tail_vision)) {
          cow_tail = true;
        }
      }
    }

    const uint32_t shared_n = static_cast<uint32_t>(matched_phys.size());
    const uint32_t fresh_needed = (need_pages > shared_n) ? (need_pages - shared_n) : 0u;

    // 2. Pin matched prefix pages BEFORE checking evictable capacity so eviction never drops them.
    for (size_t i = 0u; i < matched_phys.size(); ++i) {
      pages_[matched_phys[i]].refcount += 1u;
    }

    // 3. Non-destructive capacity check: ensure enough free + evictable unpinned pages exist
    //    BEFORE evicting a single cached page.
    if (free_list_.size() < fresh_needed) {
      const uint32_t deficit = fresh_needed - static_cast<uint32_t>(free_list_.size());
      if (count_evictable_unpinned_pages(deficit) < deficit) {
        for (uint32_t phys : matched_phys) {
          pages_[phys].refcount -= 1u;
        }
        return PagedAcquireResult{};
      }
    }

    // Touch LRU ticks now that the acquire is guaranteed to succeed.
    for (int32_t nid : matched_nodes) {
      nodes_[static_cast<size_t>(nid)].lru_tick = ++clock_;
    }

    uint32_t evicted = 0u;
    while (free_list_.size() < fresh_needed) {
      if (!evict_one_lru_leaf()) {
        for (uint32_t phys : matched_phys) {
          pages_[phys].refcount -= 1u;
        }
        return PagedAcquireResult{};
      }
      ++evicted;
    }

    // 4. Allocate fresh physical pages and assemble dense page table (recycling slot indices).
    const int assigned_id = alloc_slot_record();
    SlotRecord& slot = slots_[static_cast<size_t>(assigned_id)];
    slot.id = assigned_id;
    slot.active = true;
    slot.page_table.clear();
    slot.node_ids.clear();
    slot.page_table.reserve(need_pages);
    slot.node_ids.reserve(need_pages);
    for (size_t i = 0u; i < matched_phys.size(); ++i) {
      slot.page_table.push_back(matched_phys[i]);
      slot.node_ids.push_back(matched_nodes[i]);
    }
    for (uint32_t f = 0u; f < fresh_needed; ++f) {
      const uint32_t phys = alloc_free_phys_page();
      slot.page_table.push_back(phys);
      slot.node_ids.push_back(-1);
    }

    res.ok = true;
    res.slot_id = assigned_id;
    res.shared_full_pages = shared_n;
    res.copied_pages = 0u;
    res.cow_tail_pages = (cow_tail && fresh_needed > 0u) ? 1u : 0u;
    res.evicted_pages = evicted;
    res.reused_tokens = shared_n * kPagedKvPageTokens;
    res.page_table = slot.page_table;

    total_shared_page_hits_ += shared_n;
    total_cow_tail_pages_ += res.cow_tail_pages;
    return res;
  }

  /// Grow an active slot in-place across turns so its `page_table` covers at least `need_tokens`.
  /// Non-destructive on failure (evicts nothing if capacity cannot be met).
  bool grow_slot(int slot_id, uint32_t need_tokens) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots_.size()) return false;
    SlotRecord& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.active) return false;
    const uint64_t need_pages64 = std::max<uint64_t>(
        1ULL, (static_cast<uint64_t>(need_tokens) + static_cast<uint64_t>(kPagedKvPageTokens) - 1ULL) /
                  static_cast<uint64_t>(kPagedKvPageTokens));
    if (need_pages64 > static_cast<uint64_t>(total_pages_)) return false;
    const uint32_t need_pages = static_cast<uint32_t>(need_pages64);
    if (need_pages <= slot.page_table.size()) return true;

    const uint32_t extra = need_pages - static_cast<uint32_t>(slot.page_table.size());
    if (free_list_.size() < extra) {
      const uint32_t deficit = extra - static_cast<uint32_t>(free_list_.size());
      if (count_evictable_unpinned_pages(deficit) < deficit) return false;
      while (free_list_.size() < extra) {
        if (!evict_one_lru_leaf()) return false;
      }
    }
    slot.page_table.reserve(need_pages);
    slot.node_ids.reserve(need_pages);
    for (uint32_t i = 0u; i < extra; ++i) {
      slot.page_table.push_back(alloc_free_phys_page());
      slot.node_ids.push_back(-1);
    }
    return true;
  }

  /// Publish all completed full 64-token pages of `slot_id` into the content-addressed radix tree
  /// so subsequent agents share them with zero copies. Never aliases two alive `TreeNode`s onto
  /// the same `phys_page`, and verifies exact 64-token equality before reusing an existing node.
  bool commit_slot_tokens(int slot_id, const std::vector<uint32_t>& tokens,
                          const arcjet::vision::SpanQuery& vision = {}) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots_.size()) return false;
    SlotRecord& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.active) return false;

    const uint32_t full_pages = std::min<uint32_t>(
        static_cast<uint32_t>(tokens.size() / kPagedKvPageTokens),
        static_cast<uint32_t>(slot.page_table.size()));
    int32_t cur = 0;  // root
    for (uint32_t p = 0u; p < full_pages; ++p) {
      const uint32_t* page_toks = tokens.data() + static_cast<size_t>(p) * kPagedKvPageTokens;
      const arcjet::vision::SpanQuery page_vision = arcjet::vision::sub_span_query(
          page_toks, kPagedKvPageTokens, p * kPagedKvPageTokens, vision.spans.data(),
          vision.spans.size());
      const int32_t existing_node = slot.node_ids[p];
      if (existing_node > 0 && static_cast<size_t>(existing_node) < nodes_.size()) {
        TreeNode& en = nodes_[static_cast<size_t>(existing_node)];
        if (en.alive && en.parent == cur &&
            std::equal(en.tokens.begin(), en.tokens.end(), page_toks) &&
            arcjet::vision::same_span_query(en.vision, page_vision)) {
          en.lru_tick = ++clock_;
          cur = existing_node;
          continue;
        }
      }
      const uint64_t h = hash_page_tokens(page_toks);
      const int32_t match = find_exact_child(cur, h, page_toks, page_vision);
      if (match >= 0) {
        // Identical page already indexed: deduplicate to the shared physical page.
        const uint32_t old_phys = slot.page_table[p];
        const uint32_t shared_phys = nodes_[static_cast<size_t>(match)].phys_page;
        if (old_phys != shared_phys) {
          release_phys_ref(old_phys);
          pages_[shared_phys].refcount += 1u;
          slot.page_table[p] = shared_phys;
        }
        slot.node_ids[p] = match;
        nodes_[static_cast<size_t>(match)].lru_tick = ++clock_;
        cur = match;
      } else {
        uint32_t phys = slot.page_table[p];
        // Never overwrite `pages_[phys].tree_node` when another alive TreeNode already owns `phys`
        // (e.g. diverging re-commit on a slot that previously pointed to an indexed prefix page).
        if (pages_[phys].tree_node >= 0) {
          if (free_list_.empty() && !evict_one_lru_leaf()) {
            return false;
          }
          const uint32_t fresh_phys = alloc_free_phys_page();
          release_phys_ref(phys);
          slot.page_table[p] = fresh_phys;
          phys = fresh_phys;
        }
        const int32_t new_id = alloc_tree_node();
        TreeNode& node = nodes_[static_cast<size_t>(new_id)];
        node.parent = cur;
        node.phys_page = phys;
        node.page_hash = h;
        node.vision = page_vision;
        std::copy(page_toks, page_toks + kPagedKvPageTokens, node.tokens.begin());
        node.lru_tick = ++clock_;
        node.alive = true;
        node.children.clear();
        nodes_[static_cast<size_t>(cur)].children.push_back(new_id);
        pages_[phys].tree_node = new_id;
        slot.node_ids[p] = new_id;
        cur = new_id;
      }
    }
    return true;
  }

  /// Release `slot_id`: decrements `refcount` on every page. Indexed radix pages stay resident as
  /// unpinned LRU cache entries; orphaned unindexed pages return immediately to the free-list.
  /// Recycles `slot_id` into `free_slot_ids_` so `slots_` stays bounded over long uptime.
  void release_slot(int slot_id) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots_.size()) return;
    SlotRecord& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.active) return;
    for (uint32_t phys : slot.page_table) {
      release_phys_ref(phys);
    }
    slot.page_table.clear();
    slot.node_ids.clear();
    slot.active = false;
    free_slot_ids_.push_back(slot_id);
  }

  /// Export `slot_id`'s dense physical page table into `out[0 .. max_pages)`. Returns count written.
  uint32_t export_page_table(int slot_id, uint32_t* out, uint32_t max_pages) const noexcept {
    if (out == nullptr || slot_id < 0 || static_cast<size_t>(slot_id) >= slots_.size()) return 0u;
    const SlotRecord& slot = slots_[static_cast<size_t>(slot_id)];
    if (!slot.active) return 0u;
    const uint32_t n =
        std::min<uint32_t>(max_pages, static_cast<uint32_t>(slot.page_table.size()));
    for (uint32_t i = 0u; i < n; ++i) {
      out[i] = slot.page_table[i];
    }
    return n;
  }

  uint32_t slot_page_count(int slot_id) const noexcept {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots_.size()) return 0u;
    const SlotRecord& slot = slots_[static_cast<size_t>(slot_id)];
    return slot.active ? static_cast<uint32_t>(slot.page_table.size()) : 0u;
  }

  uint32_t total_pages() const noexcept { return total_pages_; }
  uint32_t free_pages() const noexcept { return static_cast<uint32_t>(free_list_.size()); }
  size_t node_table_size() const noexcept { return nodes_.size(); }
  size_t slot_table_size() const noexcept { return slots_.size(); }
  uint32_t pinned_pages() const noexcept {
    uint32_t n = 0u;
    for (const auto& p : pages_) {
      if (p.refcount > 0u) ++n;
    }
    return n;
  }
  uint32_t cached_unpinned_pages() const noexcept {
    uint32_t n = 0u;
    for (const auto& p : pages_) {
      if (!p.in_free_list && p.refcount == 0u) ++n;
    }
    return n;
  }
  uint64_t total_shared_page_hits() const noexcept { return total_shared_page_hits_; }
  uint64_t total_cow_tail_pages() const noexcept { return total_cow_tail_pages_; }
  uint64_t total_evicted_pages() const noexcept { return total_evicted_pages_; }
  uint64_t total_zero_copy_rows_saved() const noexcept {
    return total_shared_page_hits_ * static_cast<uint64_t>(kPagedKvPageTokens);
  }

  PagedRadixStats stats() const noexcept {
    PagedRadixStats s{};
    s.total_pages = total_pages_;
    s.free_pages = free_pages();
    s.pinned_pages = pinned_pages();
    s.cached_unpinned_pages = cached_unpinned_pages();
    s.total_shared_page_hits = total_shared_page_hits_;
    s.total_cow_tail_pages = total_cow_tail_pages_;
    s.total_evicted_pages = total_evicted_pages_;
    s.total_zero_copy_rows_saved = total_zero_copy_rows_saved();
    return s;
  }

 private:
  struct PhysicalPage {
    uint32_t refcount = 0u;
    int32_t tree_node = -1;
    bool in_free_list = true;
  };

  struct TreeNode {
    int32_t parent = -1;
    uint32_t phys_page = 0u;
    uint64_t page_hash = 0ULL;
    std::array<uint32_t, kPagedKvPageTokens> tokens{};
    uint64_t lru_tick = 0ULL;
    bool alive = false;
    std::vector<int32_t> children;
    /// V08: the spans intersecting this page (absolute positions) and the first placeholder in
    /// it that no span covers. Two pages with equal tokens and different images are different
    /// pages.
    arcjet::vision::SpanQuery vision{};
  };

  struct SlotRecord {
    int id = -1;
    bool active = false;
    std::vector<uint32_t> page_table;
    std::vector<int32_t> node_ids;
  };

  static uint64_t hash_page_tokens(const uint32_t* toks) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0u; i < kPagedKvPageTokens; ++i) {
      h ^= static_cast<uint64_t>(toks[i]);
      h *= 1099511628211ULL;
    }
    return h;
  }

  uint32_t alloc_free_phys_page() {
    const uint32_t phys = free_list_.back();
    free_list_.pop_back();
    pages_[phys].in_free_list = false;
    pages_[phys].refcount = 1u;
    pages_[phys].tree_node = -1;
    return phys;
  }

  int32_t alloc_tree_node() {
    if (!free_node_ids_.empty()) {
      const int32_t id = free_node_ids_.back();
      free_node_ids_.pop_back();
      return id;
    }
    const int32_t id = static_cast<int32_t>(nodes_.size());
    nodes_.push_back(TreeNode{});
    return id;
  }

  int alloc_slot_record() {
    if (!free_slot_ids_.empty()) {
      const int id = free_slot_ids_.back();
      free_slot_ids_.pop_back();
      return id;
    }
    const int id = static_cast<int>(slots_.size());
    slots_.push_back(SlotRecord{});
    return id;
  }

  /// Count how many unpinned pages can be bottom-up leaf-evicted (stopping early once `limit` is
  /// reached). Pure read-only check so failed acquires never evict any resident cache pages.
  uint32_t count_evictable_unpinned_pages(uint32_t limit) const {
    if (limit == 0u || nodes_.size() <= 1u) return 0u;
    const size_t n = nodes_.size();
    std::vector<uint32_t> rem_children(n, 0u);
    std::vector<int32_t> ready;
    ready.reserve(n);
    for (size_t i = 1u; i < n; ++i) {
      if (!nodes_[i].alive) continue;
      rem_children[i] = static_cast<uint32_t>(nodes_[i].children.size());
      if (rem_children[i] == 0u && pages_[nodes_[i].phys_page].refcount == 0u) {
        ready.push_back(static_cast<int32_t>(i));
      }
    }
    uint32_t evictable = 0u;
    size_t head = 0u;
    while (head < ready.size() && evictable < limit) {
      const int32_t u = ready[head++];
      ++evictable;
      const int32_t p = nodes_[static_cast<size_t>(u)].parent;
      if (p >= 1 && nodes_[static_cast<size_t>(p)].alive) {
        if (rem_children[static_cast<size_t>(p)] > 0u) {
          --rem_children[static_cast<size_t>(p)];
          if (rem_children[static_cast<size_t>(p)] == 0u &&
              pages_[nodes_[static_cast<size_t>(p)].phys_page].refcount == 0u) {
            ready.push_back(p);
          }
        }
      }
    }
    return evictable;
  }

  int32_t find_exact_child(int32_t parent_id, uint64_t hash, const uint32_t* toks,
                           const arcjet::vision::SpanQuery& page_vision) const noexcept {
    const TreeNode& parent = nodes_[static_cast<size_t>(parent_id)];
    for (int32_t cid : parent.children) {
      const TreeNode& c = nodes_[static_cast<size_t>(cid)];
      if (!c.alive || c.page_hash != hash) continue;
      if (std::equal(c.tokens.begin(), c.tokens.end(), toks) &&
          arcjet::vision::prefix_reusable(c.vision, page_vision, arcjet::vision::kNoSpanLimit)) {
        return cid;
      }
    }
    return -1;
  }

  bool has_partial_prefix_child(int32_t parent_id, const uint32_t* toks, uint32_t len,
                                const arcjet::vision::SpanQuery& page_vision) const noexcept {
    if (len == 0u) return false;
    const TreeNode& parent = nodes_[static_cast<size_t>(parent_id)];
    for (int32_t cid : parent.children) {
      const TreeNode& c = nodes_[static_cast<size_t>(cid)];
      // Copy-on-write of a shared tail page is only right when the tail holds the same images.
      if (c.alive && c.tokens[0] == toks[0] &&
          arcjet::vision::prefix_reusable(c.vision, page_vision, arcjet::vision::kNoSpanLimit)) {
        return true;
      }
    }
    return false;
  }

  void release_phys_ref(uint32_t phys) {
    if (phys >= total_pages_ || pages_[phys].refcount == 0u) return;
    pages_[phys].refcount -= 1u;
    if (pages_[phys].refcount == 0u && pages_[phys].tree_node < 0 && !pages_[phys].in_free_list) {
      pages_[phys].in_free_list = true;
      free_list_.push_back(phys);
    }
  }

  bool evict_one_lru_leaf() {
    int32_t victim = -1;
    uint64_t oldest_tick = ~0ULL;
    for (size_t i = 1u; i < nodes_.size(); ++i) {
      const TreeNode& n = nodes_[i];
      if (!n.alive || !n.children.empty()) continue;
      if (pages_[n.phys_page].refcount > 0u) continue;
      if (victim < 0 || n.lru_tick < oldest_tick) {
        oldest_tick = n.lru_tick;
        victim = static_cast<int32_t>(i);
      }
    }
    if (victim < 0) return false;

    TreeNode& v = nodes_[static_cast<size_t>(victim)];
    const int32_t pid = v.parent;
    if (pid >= 0) {
      auto& ch = nodes_[static_cast<size_t>(pid)].children;
      ch.erase(std::remove(ch.begin(), ch.end(), victim), ch.end());
    }
    const uint32_t phys = v.phys_page;
    v.alive = false;
    v.parent = -1;
    v.children.clear();
    free_node_ids_.push_back(victim);
    if (pages_[phys].tree_node == victim) {
      pages_[phys].tree_node = -1;
    }
    if (!pages_[phys].in_free_list) {
      pages_[phys].in_free_list = true;
      free_list_.push_back(phys);
    }
    ++total_evicted_pages_;
    return true;
  }

  uint32_t total_pages_ = 0u;
  std::vector<PhysicalPage> pages_;
  std::vector<uint32_t> free_list_;
  std::vector<TreeNode> nodes_;
  std::vector<int32_t> free_node_ids_;
  std::vector<SlotRecord> slots_;
  std::vector<int> free_slot_ids_;
  uint64_t clock_ = 0ULL;
  uint64_t total_shared_page_hits_ = 0ULL;
  uint64_t total_cow_tail_pages_ = 0ULL;
  uint64_t total_evicted_pages_ = 0ULL;
};

}  // namespace arcjet::models::qwen4
