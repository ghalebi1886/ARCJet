#pragma once
// ARCJet v3.5 opt-in shortlist for the MTP draft LM head (`ARCJET_MTP_SHORTLIST_K`).
//
// Pure header-only C++20 module: zero GPU/Level-Zero headers, `-Wall -Wextra -Wpedantic -Werror`
// clean.
//
// The draft head already scores only a curated 40,282-id list (41,312 rows with padding and the
// 1,024-row history ring on W8 sources). A positive K cuts that head further, to K rows. The
// curated list is sorted by id and carries no frequency data, so a cut keeps every listed special
// token and then the lowest ids. That is a size limit, not a "most useful tokens" ranking, and it
// can lower draft acceptance.
//
// Output stays exact at any K: `q(y) == 0` for every token outside the shortlist, and verification
// (`include/arcjet/block_verify.h` or Leviathan-Chen) always scores the full vocabulary.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "arcjet/types.h"

namespace arcjet {

inline constexpr uint64_t kDraftShortlistMaxArenaBytes = 80ULL * 1024ULL * 1024ULL;  // 80 MiB cap

// Critical Qwen4 control / EOS / `<think>` / `<tool_call>` / `<tool_response>` special tokens.
inline constexpr uint32_t kQwen4SpecialTokenFirst = 248000u;
inline constexpr uint32_t kQwen4SpecialTokenLast = 248076u;

namespace detail {

inline constexpr uint64_t ds_align_up(uint64_t v, uint64_t a) noexcept {
  return ((v + a - 1ULL) / a) * a;
}

}  // namespace detail

/// Parsed `ARCJET_MTP_SHORTLIST_K`. Accepted values:
///   - unset, empty or `0`: no shortlist; the default draft head, exactly as before this option
///   - `full`: draft with the full source lm_head (same as `ARCJET_MTP_DRAFT_HEAD=full`)
///   - positive decimal K: at most K draft-head rows in total, history ring included
/// Anything else sets `valid = false` and behaves as unset.
struct DraftShortlistEnvResult {
  uint32_t shortlist_k = 0u;  // 0 = no shortlist
  bool full_head = false;
  bool valid = true;
};

inline DraftShortlistEnvResult parse_draft_shortlist_k_env(const char* env_value) noexcept {
  DraftShortlistEnvResult res{};
  if (env_value == nullptr || env_value[0] == '\0') return res;
  if (std::strcmp(env_value, "full") == 0) {
    res.full_head = true;
    return res;
  }
  uint64_t val = 0ULL;
  for (const char* p = env_value; *p != '\0'; ++p) {
    const bool is_digit = (*p >= '0' && *p <= '9');
    if (is_digit) val = val * 10ULL + static_cast<uint64_t>(*p - '0');
    if (!is_digit || val > UINT32_MAX) {
      res.valid = false;
      return res;
    }
  }
  res.shortlist_k = static_cast<uint32_t>(val);
  return res;
}

/// Configuration for building a sorted, deduplicated draft LM-head shortlist.
struct DraftShortlistConfig {
  uint32_t vocab_size = 0u;
  uint32_t max_rows = 0u;               // total rows, dynamic ones included; 0 disables
  uint32_t reserved_dynamic_rows = 0u;  // history-ring rows wanted inside max_rows
  // Never cut ids in [248000..248076]. With a candidate list only those it contains are kept.
  bool include_qwen4_specials = true;
};

/// Sorted, deduplicated draft vocabulary shortlist with bidirectional row <-> token mapping and
/// exact `q(y) == 0` projection for out-of-shortlist vocabulary tokens.
class DraftShortlist {
 public:
  static constexpr uint32_t kInvalidId = 0xFFFFFFFFu;

  static DraftShortlist build(const DraftShortlistConfig& cfg,
                              const uint32_t* candidate_ids = nullptr,
                              size_t candidate_count = 0u,
                              const uint32_t* extra_special_ids = nullptr,
                              size_t extra_special_count = 0u) {
    DraftShortlist sl{};
    sl.vocab_size_ = cfg.vocab_size;
    if (cfg.vocab_size == 0u || cfg.max_rows == 0u) {
      sl.enabled_ = false;
      return sl;
    }
    sl.enabled_ = true;

    const uint32_t total_cap = std::min<uint32_t>(cfg.max_rows, cfg.vocab_size);
    uint32_t static_cap = total_cap;
    // The ring is all or nothing: reserved only when it takes less than half of the budget. Static
    // rows are then a multiple of 8, so the tracker's 8-row padding stays inside the budget.
    const uint64_t ring = cfg.reserved_dynamic_rows;
    if (ring > 0u && static_cast<uint64_t>(cfg.max_rows) > ring * 2ULL) {
      sl.dynamic_rows_ = cfg.reserved_dynamic_rows;
      static_cap = std::min<uint32_t>((cfg.max_rows - cfg.reserved_dynamic_rows) & ~7u,
                                      cfg.vocab_size);
    }

    std::vector<uint32_t> cands;
    const bool have_cands = (candidate_ids != nullptr && candidate_count > 0u);
    if (have_cands) {
      cands.reserve(candidate_count);
      for (size_t i = 0u; i < candidate_count; ++i) {
        if (candidate_ids[i] < cfg.vocab_size) cands.push_back(candidate_ids[i]);
      }
      std::sort(cands.begin(), cands.end());
      cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
    }

    // 1. Collect required critical special/EOS/think/tool tokens (< vocab_size), sorted & unique.
    std::vector<uint32_t> specials;
    specials.reserve(extra_special_count + 80u);
    if (extra_special_ids != nullptr) {
      for (size_t i = 0u; i < extra_special_count; ++i) {
        if (extra_special_ids[i] < cfg.vocab_size) {
          specials.push_back(extra_special_ids[i]);
        }
      }
    }
    if (cfg.include_qwen4_specials && cfg.vocab_size > kQwen4SpecialTokenFirst) {
      const uint32_t hi = std::min<uint32_t>(kQwen4SpecialTokenLast, cfg.vocab_size - 1u);
      for (uint32_t id = kQwen4SpecialTokenFirst; id <= hi; ++id) {
        if (!have_cands || std::binary_search(cands.begin(), cands.end(), id)) {
          specials.push_back(id);
        }
      }
    }
    std::sort(specials.begin(), specials.end());
    specials.erase(std::unique(specials.begin(), specials.end()), specials.end());
    if (specials.size() > static_cap) {
      sl.enabled_ = false;  // refuse rather than cut special tokens
      sl.dynamic_rows_ = 0u;
      return sl;
    }

    // 2. Fill remaining slots up to `static_cap` with the lowest ids (id order, not frequency).
    sl.rows_.reserve(static_cap);
    sl.rows_.insert(sl.rows_.end(), specials.begin(), specials.end());
    const size_t remaining = static_cast<size_t>(static_cap) - specials.size();

    if (remaining > 0u) {
      if (have_cands) {
        size_t added = 0u;
        for (uint32_t id : cands) {
          if (added >= remaining) break;
          if (!std::binary_search(specials.begin(), specials.end(), id)) {
            sl.rows_.push_back(id);
            ++added;
          }
        }
      } else {
        size_t added = 0u;
        for (uint32_t id = 0u; id < cfg.vocab_size && added < remaining; ++id) {
          if (!std::binary_search(specials.begin(), specials.end(), id)) {
            sl.rows_.push_back(id);
            ++added;
          }
        }
      }
    }

    // 3. Final strict ascending sort + dedup guarantees O(log K) reverse mapping and coalesced scan.
    std::sort(sl.rows_.begin(), sl.rows_.end());
    sl.rows_.erase(std::unique(sl.rows_.begin(), sl.rows_.end()), sl.rows_.end());
    return sl;
  }

  bool enabled() const noexcept { return enabled_; }
  uint32_t size() const noexcept { return static_cast<uint32_t>(rows_.size()); }
  uint32_t vocab_size() const noexcept { return vocab_size_; }
  uint32_t dynamic_rows() const noexcept { return dynamic_rows_; }
  const uint32_t* rows() const noexcept { return rows_.empty() ? nullptr : rows_.data(); }
  const std::vector<uint32_t>& ids() const noexcept { return rows_; }

  uint32_t row_to_token(uint32_t row) const noexcept {
    if (!enabled_) {
      return (row < vocab_size_) ? row : kInvalidId;
    }
    return (row < rows_.size()) ? rows_[row] : kInvalidId;
  }

  uint32_t token_to_row(uint32_t token_id) const noexcept {
    if (!enabled_) {
      return (token_id < vocab_size_) ? token_id : kInvalidId;
    }
    if (token_id >= vocab_size_ || rows_.empty()) return kInvalidId;
    const auto it = std::lower_bound(rows_.begin(), rows_.end(), token_id);
    if (it != rows_.end() && *it == token_id) {
      return static_cast<uint32_t>(it - rows_.begin());
    }
    return kInvalidId;
  }

  bool contains(uint32_t token_id) const noexcept {
    return token_to_row(token_id) != kInvalidId;
  }

  /// Return draft probability `q(vocab_token_id)` from a shortlist probability array indexed by
  /// `[0..size())`, returning `0.0` for any token outside the shortlist (`TV == 0.000` lossless!).
  double draft_prob_for_vocab_token(const double* shortlist_probs,
                                    uint32_t vocab_token_id) const noexcept {
    if (shortlist_probs == nullptr) return 0.0;
    const uint32_t row = token_to_row(vocab_token_id);
    if (row == kInvalidId) return 0.0;
    const double p = shortlist_probs[row];
    return (std::isfinite(p) && p > 0.0) ? p : 0.0;
  }

 private:
  uint32_t vocab_size_ = 0u;
  uint32_t dynamic_rows_ = 0u;
  bool enabled_ = false;
  std::vector<uint32_t> rows_;
};

/// True iff `build_draft_head` can stream & repack rows of `dtype` into symmetric `W4_XE(g32)`.
inline constexpr bool draft_shortlist_source_dtype_supported(ArcjetDType dtype) noexcept {
  switch (dtype) {
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE:
    case ArcjetDType::Q6_K_XE:
    case ArcjetDType::Q5_K_XE:
    case ArcjetDType::Q4_K_XE:
    case ArcjetDType::IQ4_XS_XE:
    case ArcjetDType::FP16_XE:
    case ArcjetDType::W6_XE:
    case ArcjetDType::W5_XE:
    case ArcjetDType::W4_XE:
      return true;
    default:
      return false;
  }
}

/// Why the W4_XE(g32) draft head cannot be built from this source head, or nullptr when it can.
/// Without an explicit shortlist only the dtypes the default head has always taken are accepted.
inline constexpr const char* draft_head_source_reject_reason(ArcjetDType dtype,
                                                             bool scale_word_zp,
                                                             bool shortlist_set) noexcept {
  const bool shortlist_only = (dtype == ArcjetDType::W6_XE || dtype == ArcjetDType::W5_XE ||
                               dtype == ArcjetDType::W4_XE);
  if (!draft_shortlist_source_dtype_supported(dtype) || (shortlist_only && !shortlist_set)) {
    return "unsupported source lm_head dtype";
  }
  // The row repacker has no scale-word zero-point decode and would read these rows as symmetric.
  if (scale_word_zp) return "scale-word zero points on source lm_head dtype";
  return nullptr;
}

/// Draft-head rows chosen from the curated (or file) id list.
struct DraftHeadRows {
  bool ok = true;             // false: K cannot hold the listed special tokens
  std::vector<uint32_t> ids;  // sorted static rows
  uint32_t dynamic_rows = 0u;
  uint32_t dropped = 0u;      // listed ids cut by K
};

/// `shortlist_k == 0` returns the sorted, unique `ids` and `wanted_dynamic_rows` untouched.
inline DraftHeadRows select_draft_head_rows(std::vector<uint32_t> ids,
                                            uint32_t vocab_size,
                                            uint32_t shortlist_k,
                                            uint32_t wanted_dynamic_rows) {
  DraftHeadRows out{};
  if (shortlist_k == 0u) {
    out.ids = std::move(ids);
    out.dynamic_rows = wanted_dynamic_rows;
    return out;
  }
  DraftShortlistConfig cfg{};
  cfg.vocab_size = vocab_size;
  cfg.max_rows = shortlist_k;
  cfg.reserved_dynamic_rows = wanted_dynamic_rows;
  const DraftShortlist sl = DraftShortlist::build(cfg, ids.data(), ids.size());
  out.ok = sl.enabled() && sl.size() > 0u;
  out.ids = sl.ids();
  out.dynamic_rows = sl.dynamic_rows();
  out.dropped = static_cast<uint32_t>(ids.size() - out.ids.size());
  return out;
}

/// Memory budget plan for the `W4_XE(g32)` shortlist draft LM head arena.
struct DraftShortlistMemoryPlan {
  bool eligible = false;
  uint32_t fixed_rows = 0u;
  uint32_t cols = 0u;
  uint64_t matrix_bytes = 0ULL;
  uint64_t map_bytes = 0ULL;
  uint64_t aux_bytes = 0ULL;
  uint64_t total_arena_bytes = 0ULL;
  const char* reject_reason = nullptr;
};

/// Compute exact `W4_XE(g32)` shortlist arena sizing and validate dtype and the `<= 80 MiB` device
/// USM budget cap. The ADR-0003 host headroom guard is not here: it runs in `alloc_device_arena`.
/// Zero heap allocations, `noexcept`.
inline DraftShortlistMemoryPlan plan_draft_shortlist_memory(
    ArcjetDType source_dtype,
    uint32_t vocab_rows,
    uint32_t hidden_size,
    uint32_t fixed_shortlist_rows,
    uint32_t map_rows,
    uint32_t bonus_rows,
    uint32_t dyn_update_slots,
    uint64_t max_arena_bytes = kDraftShortlistMaxArenaBytes) noexcept {
  DraftShortlistMemoryPlan p{};
  p.fixed_rows = fixed_shortlist_rows;
  p.cols = hidden_size;

  if (!draft_shortlist_source_dtype_supported(source_dtype)) {
    p.reject_reason = "unsupported source lm_head dtype";
    return p;
  }
  if (vocab_rows == 0u || hidden_size == 0u || fixed_shortlist_rows == 0u || map_rows == 0u) {
    p.reject_reason = "invalid shortlist matrix geometry";
    return p;
  }

  // Exact symmetric W4_XE(g32) layout: 8-row blocks, 32-col groups -> 128 B nibbles + 16 B FP16
  // scales = 144 B per (8 x 32) tile.
  const uint64_t nb = (static_cast<uint64_t>(fixed_shortlist_rows) + 7ULL) / 8ULL;
  const uint64_t k_pad = detail::ds_align_up(static_cast<uint64_t>(hidden_size), 32ULL);
  const uint64_t groups_k = k_pad / 32ULL;
  constexpr uint64_t kBytesPer8x32Tile = 144ULL;
  if (groups_k == 0ULL || nb > std::numeric_limits<uint64_t>::max() / kBytesPer8x32Tile ||
      (nb * kBytesPer8x32Tile) > std::numeric_limits<uint64_t>::max() / groups_k) {
    p.reject_reason = "shortlist matrix byte size overflow";
    return p;
  }

  p.matrix_bytes = nb * groups_k * kBytesPer8x32Tile;
  p.map_bytes = static_cast<uint64_t>(map_rows) * sizeof(uint32_t);
  const uint64_t map_off = detail::ds_align_up(p.matrix_bytes, 256ULL);
  const uint64_t bonus_off = detail::ds_align_up(map_off + p.map_bytes, 256ULL);
  const uint64_t bonus_bytes = static_cast<uint64_t>(bonus_rows) * sizeof(uint32_t);
  const uint64_t upd_off = detail::ds_align_up(bonus_off + bonus_bytes, 256ULL);
  constexpr uint64_t kDynamicUpdateBytes = 8ULL;  // sizeof(xe::gemv::DynamicW4RowUpdate)
  const uint64_t upd_bytes = static_cast<uint64_t>(dyn_update_slots) * kDynamicUpdateBytes;

  p.total_arena_bytes = upd_off + upd_bytes;
  p.aux_bytes = p.total_arena_bytes - p.matrix_bytes - p.map_bytes;

  if (p.total_arena_bytes > max_arena_bytes) {
    p.reject_reason = "shortlist device arena exceeds 80 MiB budget";
    return p;
  }
  p.eligible = true;
  return p;
}

}  // namespace arcjet
