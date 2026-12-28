#include "tokenizer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <fstream>
#include <list>
#include <sstream>
#include <string>
#include <string_view>

#include "arcjet/format.h"
#include "json.h"

namespace arcjet::server {

struct BpeTokenizer::PrefixCacheState {
  static constexpr size_t kMaxEntries = 16;
  struct Entry {
    std::string text;
    bool parse_special = true;
    bool literal_control_text = false;  // v2.0 T07: part of the key, see encode_impl()
    bool span_edges = false;            // v2.0 T08: likewise
    std::vector<std::pair<size_t, size_t>> literal_spans;
    std::vector<uint32_t> tokens;
    std::vector<ResyncPoint> splits;
  };
  mutable std::mutex mu;
  std::list<Entry> lru;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t spliced_tokens = 0;
};

struct BpeTokenizer::PieceCacheState {
  static constexpr size_t kNumShards = 16;
  static constexpr size_t kShardSlots = 256;  // 4096 total slots shared across threads (~0 per-thread RAM churn)
  struct Slot {
    uint64_t hash = 0;
    uint64_t vocab_uid = 0;
    uint64_t stamp = 0;
    std::string piece;
    std::vector<uint32_t> tokens;
  };
  struct Shard {
    mutable std::mutex mu;
    std::array<Slot, kShardSlots> slots{};
    uint64_t clock = 0;
  };
  std::array<Shard, kNumShards> shards;

  bool lookup_append(uint64_t vocab_uid, uint64_t h, std::string_view piece,
                     std::vector<uint32_t>& out) {
    Shard& sh = shards[(h >> 8) & (kNumShards - 1)];
    std::lock_guard<std::mutex> lk(sh.mu);
    const size_t mask = kShardSlots - 1;
    const size_t idx = static_cast<size_t>(h) & mask;
    for (size_t probe = 0; probe < 4; ++probe) {
      Slot& s = sh.slots[(idx + probe) & mask];
      if (s.hash == 0) break;
      if (s.hash == h && s.vocab_uid == vocab_uid && s.piece == piece) {
        s.stamp = ++sh.clock;
        out.insert(out.end(), s.tokens.begin(), s.tokens.end());
        return true;
      }
    }
    return false;
  }

  void insert(uint64_t vocab_uid, uint64_t h, std::string_view piece,
              const uint32_t* toks, size_t n) {
    Shard& sh = shards[(h >> 8) & (kNumShards - 1)];
    std::lock_guard<std::mutex> lk(sh.mu);
    const size_t mask = kShardSlots - 1;
    const size_t idx = static_cast<size_t>(h) & mask;
    size_t victim = idx;
    uint64_t oldest = UINT64_MAX;
    for (size_t probe = 0; probe < 4; ++probe) {
      const size_t cur = (idx + probe) & mask;
      Slot& s = sh.slots[cur];
      if (s.hash == 0 || (s.hash == h && s.vocab_uid == vocab_uid && s.piece == piece)) {
        victim = cur;
        break;
      }
      if (s.stamp < oldest) {
        oldest = s.stamp;
        victim = cur;
      }
    }
    Slot& dst = sh.slots[victim];
    dst.hash = h;
    dst.vocab_uid = vocab_uid;
    dst.stamp = ++sh.clock;
    dst.piece.assign(piece);
    dst.tokens.assign(toks, toks + n);
  }
};

namespace {

bool eq_icase_tok(std::string_view a, std::string_view lower_b) noexcept {
  if (a.size() != lower_b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(a[i]);
    const char lc = (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
    if (lc != lower_b[i]) return false;
  }
  return true;
}

inline uint64_t hash_pair64(uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

inline uint64_t fnv1a_piece(uint64_t vocab_uid, std::string_view piece) noexcept {
  uint64_t h = 14695981039346656037ULL ^ hash_pair64(vocab_uid);
  for (unsigned char c : piece) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h ? h : 1ULL;
}

bool env_prefix_token_cache_enabled() noexcept {
  const char* raw = std::getenv("ARCJET_PREFIX_TOKEN_CACHE");
  if (raw == nullptr || raw[0] == '\0') return true;
  const std::string_view sv(raw);
  if (eq_icase_tok(sv, "1") || eq_icase_tok(sv, "true") || eq_icase_tok(sv, "on")) return true;
  if (eq_icase_tok(sv, "0") || eq_icase_tok(sv, "false") || eq_icase_tok(sv, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "WARNING: invalid ARCJET_PREFIX_TOKEN_CACHE='%s', using default 1\n",
                 raw);
  }
  return true;
}

// v2.0 T07 follow-up: inside a literal span (client text) no added token matches, so text that
// spells a turn or media control token is ordinary text, as the model's own encoder does for
// data (encoding_qwen4.py `_dt`, allow_special=False). `ARCJET_LITERAL_CONTROL_TEXT=0` restores
// the old behaviour (only the six think/tool tags literal inside a span).
bool env_literal_control_text_enabled() noexcept {
  const char* raw = std::getenv("ARCJET_LITERAL_CONTROL_TEXT");
  if (raw == nullptr || raw[0] == '\0') return true;
  const std::string_view sv(raw);
  if (eq_icase_tok(sv, "1") || eq_icase_tok(sv, "true") || eq_icase_tok(sv, "on")) return true;
  if (eq_icase_tok(sv, "0") || eq_icase_tok(sv, "false") || eq_icase_tok(sv, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "WARNING: invalid ARCJET_LITERAL_CONTROL_TEXT='%s', using default 1\n",
                 raw);
  }
  return true;
}

bool is_safe_plain_resync_boundary(std::string_view text, size_t split_off) noexcept {
  if (split_off == 0 || split_off >= text.size()) return false;
  const unsigned char prev = static_cast<unsigned char>(text[split_off - 1]);
  const unsigned char next = static_cast<unsigned char>(text[split_off]);
  // Never split inside or immediately adjacent to whitespace/newlines or Rule-2 apostrophes/letters.
  const bool prev_ascii_letter =
      (prev >= 'A' && prev <= 'Z') || (prev >= 'a' && prev <= 'z');
  if (!prev_ascii_letter) return false;
  // Rule 2 stops unconditionally on `' '` or ASCII punctuation (excluding apostrophe `'`).
  return next == ' ';
}

struct ThreadBpeNode {
  uint32_t token_id = 0;
  int32_t prev = -1;
  int32_t next = -1;
  bool alive = false;
};

struct ThreadBpeCand {
  uint32_t rank;
  uint32_t merged_id;
  int32_t left_idx;
  uint32_t left_id;
  uint32_t right_id;
};

struct ThreadBpeCandHeapCmp {
  bool operator()(const ThreadBpeCand& a, const ThreadBpeCand& b) const noexcept {
    // Max-heap on top of `std::push_heap`: smaller rank (tie: smaller left_idx) comes to front().
    if (a.rank != b.rank) return a.rank > b.rank;
    return a.left_idx > b.left_idx;
  }
};

constexpr size_t kResyncTokenStride = 256;

constexpr uint64_t pack_pair(uint32_t left, uint32_t right) noexcept {
  return (static_cast<uint64_t>(left) << 32) | static_cast<uint64_t>(right);
}

bool is_direct_gpt2_byte(uint32_t b) noexcept {
  return (b >= 33u && b <= 126u) || (b >= 161u && b <= 172u) || (b >= 174u && b <= 255u);
}

struct ByteTables {
  std::array<std::string, 256> byte_to_utf8;
  std::array<int16_t, 512> cp_to_byte;

  ByteTables() {
    cp_to_byte.fill(-1);
    uint32_t extra = 0;
    for (uint32_t b = 0; b < 256; ++b) {
      uint32_t cp = is_direct_gpt2_byte(b) ? b : (256u + extra++);
      cp_to_byte[cp] = static_cast<int16_t>(b);
      if (cp <= 0x7Fu) {
        byte_to_utf8[b].push_back(static_cast<char>(cp));
      } else {
        byte_to_utf8[b].push_back(static_cast<char>(0xC0u | (cp >> 6)));
        byte_to_utf8[b].push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
      }
    }
  }
};

const ByteTables& gpt2_tables() {
  static const ByteTables tables;
  return tables;
}

void append_utf8_cp(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

// Decodes one UTF-8 codepoint at `pos`; advances `pos`. Returns `0xFFFD` on malformed byte.
uint32_t next_utf8_cp(std::string_view s, size_t& pos) noexcept {
  uint8_t b0 = static_cast<uint8_t>(s[pos]);
  if (b0 <= 0x7Fu) {
    ++pos;
    return b0;
  }
  if (b0 >= 0xC2u && b0 <= 0xDFu && pos + 1 < s.size()) {
    uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    if ((b1 & 0xC0u) == 0x80u) {
      pos += 2;
      return ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
    }
  } else if (b0 >= 0xE0u && b0 <= 0xEFu && pos + 2 < s.size()) {
    uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u &&
        !(b0 == 0xE0u && b1 < 0xA0u) && !(b0 == 0xEDu && b1 > 0x9Fu)) {
      pos += 3;
      return ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
    }
  } else if (b0 >= 0xF0u && b0 <= 0xF4u && pos + 3 < s.size()) {
    uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
    uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
    uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u &&
        !(b0 == 0xF0u && b1 < 0x90u) && !(b0 == 0xF4u && b1 > 0x8Fu)) {
      pos += 4;
      return ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) |
             (b3 & 0x3Fu);
    }
  }
  ++pos;
  return 0xFFFDu;
}

std::string decode_gpt2_token_to_raw_bytes(std::string_view token) {
  const auto& tables = gpt2_tables();
  std::string raw;
  raw.reserve(token.size());
  size_t pos = 0;
  while (pos < token.size()) {
    uint32_t cp = next_utf8_cp(token, pos);
    if (cp < tables.cp_to_byte.size() && tables.cp_to_byte[cp] >= 0) {
      raw.push_back(static_cast<char>(tables.cp_to_byte[cp]));
    } else {
      append_utf8_cp(raw, cp);
    }
  }
  return raw;
}

bool is_unicode_letter(uint32_t cp) noexcept {
  if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
  if (cp < 0x80u) return false;
  if (cp >= 0x00C0u && cp <= 0x02AFu) return cp != 0x00D7u && cp != 0x00F7u;
  if (cp >= 0x0370u && cp <= 0x052Fu) return true;  // Greek, Cyrillic
  if (cp >= 0x0530u && cp <= 0x06FFu) return true;  // Armenian, Hebrew, Arabic
  if (cp >= 0x0900u && cp <= 0x137Fu) return true;  // Indic, Thai, Tibetan, etc.
  if (cp >= 0x1100u && cp <= 0x11FFu) return true;  // Hangul Jamo
  if (cp >= 0x1E00u && cp <= 0x1FFFu) return true;  // Latin Ext Additional, Greek Ext
  if (cp >= 0x3040u && cp <= 0x30FFu) return true;  // Hiragana, Katakana
  if (cp >= 0x3130u && cp <= 0x318Fu) return true;  // Hangul Compat Jamo
  if (cp >= 0x3400u && cp <= 0x4DBFu) return true;  // CJK Ext A
  if (cp >= 0x4E00u && cp <= 0x9FFFu) return true;  // CJK Unified
  if (cp >= 0xAC00u && cp <= 0xD7AFu) return true;  // Hangul Syllables
  if (cp >= 0xF900u && cp <= 0xFAFFu) return true;  // CJK Compat
  if (cp >= 0x20000u && cp <= 0x2EBEFu) return true;
  return false;
}

bool is_unicode_number(uint32_t cp) noexcept {
  if (cp >= '0' && cp <= '9') return true;
  if (cp >= 0x0660u && cp <= 0x0669u) return true;
  if (cp >= 0x06F0u && cp <= 0x06F9u) return true;
  if (cp >= 0xFF10u && cp <= 0xFF19u) return true;
  return false;
}

bool is_unicode_ws(uint32_t cp) noexcept {
  if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') {
    return true;
  }
  if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || cp == 0x2028u || cp == 0x2029u ||
      cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) {
    return true;
  }
  return cp >= 0x2000u && cp <= 0x200Au;
}

size_t match_contraction(std::string_view s, size_t pos) noexcept {
  if (pos + 1 >= s.size() || s[pos] != '\'') return 0;
  char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 1])));
  if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
  if (pos + 2 < s.size()) {
    char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 2])));
    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
      return 3;
    }
  }
  return 0;
}

size_t next_qwen_piece_end(std::string_view s, size_t start, bool single_digit_split) noexcept {
  // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
  if (size_t clen = match_contraction(s, start); clen > 0) {
    return start + clen;
  }

  size_t p0 = start;
  uint32_t cp0 = next_utf8_cp(s, p0);

  // 2. [^\r\n\p{L}\p{N}]?\p{L}+
  if (is_unicode_letter(cp0)) {
    size_t end = p0;
    while (end < s.size()) {
      size_t tmp = end;
      if (!is_unicode_letter(next_utf8_cp(s, tmp))) break;
      end = tmp;
    }
    return end;
  }
  if (cp0 != '\r' && cp0 != '\n' && !is_unicode_number(cp0) && p0 < s.size()) {
    size_t p1 = p0;
    uint32_t cp1 = next_utf8_cp(s, p1);
    if (is_unicode_letter(cp1)) {
      size_t end = p1;
      while (end < s.size()) {
        size_t tmp = end;
        if (!is_unicode_letter(next_utf8_cp(s, tmp))) break;
        end = tmp;
      }
      return end;
    }
  }

  // 3. \p{N} (Qwen2/3/4) or \p{N}{1,3}
  if (is_unicode_number(cp0)) {
    if (single_digit_split) return p0;
    size_t end = p0;
    for (int count = 1; count < 3 && end < s.size(); ++count) {
      size_t tmp = end;
      if (!is_unicode_number(next_utf8_cp(s, tmp))) break;
      end = tmp;
    }
    return end;
  }

  // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
  auto is_punct_or_sym = [](uint32_t cp) noexcept {
    return !is_unicode_ws(cp) && !is_unicode_letter(cp) && !is_unicode_number(cp);
  };
  {
    size_t scan = start;
    bool ok = false;
    if (cp0 == ' ' && p0 < s.size()) {
      size_t p1 = p0;
      if (is_punct_or_sym(next_utf8_cp(s, p1))) {
        scan = p1;
        ok = true;
      }
    } else if (is_punct_or_sym(cp0)) {
      scan = p0;
      ok = true;
    }
    if (ok) {
      while (scan < s.size()) {
        size_t tmp = scan;
        if (!is_punct_or_sym(next_utf8_cp(s, tmp))) break;
        scan = tmp;
      }
      while (scan < s.size() && (s[scan] == '\r' || s[scan] == '\n')) {
        ++scan;
      }
      return scan;
    }
  }

  // 5. \s*[\r\n]+
  if (is_unicode_ws(cp0)) {
    size_t scan = p0;
    size_t last_nl_end = (cp0 == '\r' || cp0 == '\n') ? p0 : 0;
    while (scan < s.size()) {
      size_t tmp = scan;
      uint32_t cp = next_utf8_cp(s, tmp);
      if (!is_unicode_ws(cp)) break;
      scan = tmp;
      if (cp == '\r' || cp == '\n') last_nl_end = scan;
    }
    if (last_nl_end > start) return last_nl_end;

    // 6. \s+(?!\S)
    if (scan == s.size()) {
      return scan;
    }
    // Backtrack by one whitespace codepoint so the final space remains before \S
    if (scan > p0) {
      size_t prev_end = start;
      while (prev_end < scan) {
        size_t tmp = prev_end;
        next_utf8_cp(s, tmp);
        if (tmp == scan) break;
        prev_end = tmp;
      }
      if (prev_end > start) return prev_end;
    }
    // 7. \s+
    return scan;
  }

  return p0;
}

bool detect_single_digit_split(const JsonValue& root) {
  const auto* pre = root.find("pre_tokenizer");
  if (!pre || !pre->is_object()) return true;
  std::string dumped = pre->dump();
  if (dumped.find("\\\\p{N}{1,3}") != std::string::npos ||
      dumped.find("\\p{N}{1,3}") != std::string::npos) {
    return false;
  }
  return true;
}

Result<std::string> read_entire_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    return Result<std::string>::Err(ErrorCode::IO_ERROR, "Failed to open file: " + path);
  }
  auto size = ifs.tellg();
  if (size < 0) {
    return Result<std::string>::Err(ErrorCode::IO_ERROR, "Failed to stat file: " + path);
  }
  std::string buf(static_cast<size_t>(size), '\0');
  ifs.seekg(0, std::ios::beg);
  if (!buf.empty() && !ifs.read(buf.data(), size)) {
    return Result<std::string>::Err(ErrorCode::IO_ERROR, "Failed to read file: " + path);
  }
  return Result<std::string>::Ok(std::move(buf));
}

}  // namespace

bool official_prompt_enabled() noexcept {
  const char* raw = std::getenv("ARCJET_OFFICIAL_PROMPT");
  if (raw == nullptr || raw[0] == '\0') return true;
  const std::string_view sv(raw);
  if (eq_icase_tok(sv, "0") || eq_icase_tok(sv, "false") || eq_icase_tok(sv, "off")) return false;
  if (eq_icase_tok(sv, "1") || eq_icase_tok(sv, "true") || eq_icase_tok(sv, "on")) return true;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr, "WARNING: invalid ARCJET_OFFICIAL_PROMPT='%s', using default 1\n", raw);
  }
  return true;
}

void BpeTokenizer::init_byte_tables() {
  byte_to_token_id_.fill(0);
  byte_has_token_.fill(false);
  const auto& tables = gpt2_tables();
  for (uint32_t b = 0; b < 256; ++b) {
    auto it = token_to_id_.find(tables.byte_to_utf8[b]);
    if (it != token_to_id_.end()) {
      byte_to_token_id_[b] = it->second;
      byte_has_token_[b] = true;
    }
  }
}

void BpeTokenizer::finalize_tables() {
  static std::atomic<uint64_t> next_vocab_uid{1};
  vocab_uid_ = next_vocab_uid.fetch_add(1, std::memory_order_relaxed);
  prefix_cache_ = std::make_shared<PrefixCacheState>();
  piece_cache_ = std::make_shared<PieceCacheState>();

  init_byte_tables();
  added_first_byte_.fill(false);
  added_first_chars_.clear();
  max_added_len_ = 0;
  for (auto& at : added_tokens_) {
    at.structural_tag = false;
    for (std::string_view tag : {"<think>", "</think>", "<tool_call>", "</tool_call>",
                                 "<tool_response>", "</tool_response>"}) {
      at.structural_tag |= (at.content == tag);
    }
    if (!at.content.empty()) {
      const unsigned char c0 = static_cast<unsigned char>(at.content[0]);
      if (!added_first_byte_[c0]) {
        added_first_byte_[c0] = true;
        added_first_chars_.push_back(static_cast<char>(c0));
      }
      max_added_len_ = std::max(max_added_len_, at.content.size());
    }
  }
  std::sort(added_tokens_.begin(), added_tokens_.end(),
            [](const AddedToken& a, const AddedToken& b) {
              if (a.content.size() != b.content.size()) {
                return a.content.size() > b.content.size();
              }
              return a.id < b.id;
            });

  // Build flat open-addressed merge hash table (<50% load factor).
  flat_merges_.clear();
  flat_merge_mask_ = 0;
  if (!merges_.empty()) {
    size_t cap = 16;
    const size_t min_cap = merges_.size() * 2 + 8;
    while (cap < min_cap) cap <<= 1;
    flat_merges_.resize(cap);
    flat_merge_mask_ = static_cast<uint64_t>(cap - 1);
    for (const auto& kv : merges_) {
      size_t idx = static_cast<size_t>(hash_pair64(kv.first) & flat_merge_mask_);
      while (flat_merges_[idx].occupied) {
        idx = (idx + 1) & static_cast<size_t>(flat_merge_mask_);
      }
      flat_merges_[idx].key = kv.first;
      flat_merges_[idx].rank = kv.second.rank;
      flat_merges_[idx].merged_id = kv.second.merged_id;
      flat_merges_[idx].occupied = true;
    }
  }
}

const BpeTokenizer::FlatMergeSlot* BpeTokenizer::find_merge(uint32_t left_id,
                                                            uint32_t right_id) const noexcept {
  if (flat_merges_.empty()) return nullptr;
  const uint64_t key = pack_pair(left_id, right_id);
  size_t idx = static_cast<size_t>(hash_pair64(key) & flat_merge_mask_);
  for (;;) {
    const FlatMergeSlot& s = flat_merges_[idx];
    if (!s.occupied) return nullptr;
    if (s.key == key) return &s;
    idx = (idx + 1) & static_cast<size_t>(flat_merge_mask_);
  }
}

const BpeTokenizer::TokenEntry* BpeTokenizer::find_entry(uint32_t token_id) const noexcept {
  if (token_id < dense_tokens_.size()) {
    return dense_tokens_[token_id].present ? &dense_tokens_[token_id] : nullptr;
  }
  auto it = sparse_tokens_.find(token_id);
  return it != sparse_tokens_.end() ? &it->second : nullptr;
}

Result<BpeTokenizer> BpeTokenizer::load_from_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    return Result<BpeTokenizer>::Err(ErrorCode::IO_ERROR,
                                     "Failed to open tokenizer file: " + path);
  }
  char magic[8] = {};
  ifs.read(magic, 8);
  if (ifs.gcount() == 8 && std::memcmp(magic, "ARCJ\0\0\0\1", 8) == 0) {
    ifs.close();
    return load_from_arcjet(path);
  }
  ifs.close();

  auto content = read_entire_file(path);
  if (!content.ok()) {
    return Result<BpeTokenizer>::Err(content.error(), content.message());
  }
  return load_from_json_string(content.value());
}

Result<BpeTokenizer> BpeTokenizer::load_from_arcjet(const std::string& arcjet_path) {
  std::ifstream ifs(arcjet_path, std::ios::binary);
  if (!ifs.is_open()) {
    return Result<BpeTokenizer>::Err(ErrorCode::IO_ERROR,
                                     "Failed to open .arcjet file: " + arcjet_path);
  }
  ArcjetHeader hdr{};
  ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (!ifs || std::memcmp(hdr.magic, "ARCJ\0\0\0\1", 8) != 0) {
    return Result<BpeTokenizer>::Err(ErrorCode::CORRUPT_FORMAT,
                                     "Invalid .arcjet header magic: " + arcjet_path);
  }
  if (hdr.metadata_kv_size == 0 ||
      (hdr.flags & header_flags::kHasEmbeddedTokenizer) == 0) {
    return Result<BpeTokenizer>::Err(ErrorCode::UNSUPPORTED,
                                     "No embedded tokenizer metadata in .arcjet file");
  }
  if (hdr.metadata_kv_size > 128ULL * 1024 * 1024) {
    return Result<BpeTokenizer>::Err(ErrorCode::CORRUPT_FORMAT,
                                     "Metadata KV blob exceeds 128 MiB limit");
  }

  std::string kv_blob(static_cast<size_t>(hdr.metadata_kv_size), '\0');
  ifs.seekg(static_cast<std::streamoff>(hdr.metadata_kv_offset), std::ios::beg);
  ifs.read(kv_blob.data(), static_cast<std::streamsize>(hdr.metadata_kv_size));
  if (!ifs) {
    return Result<BpeTokenizer>::Err(ErrorCode::IO_ERROR,
                                     "Truncated metadata KV blob in .arcjet file");
  }
  return load_from_json_string(kv_blob);
}

Result<BpeTokenizer> BpeTokenizer::load_from_json_string(std::string_view json_text) {
  auto parsed = JsonValue::parse(json_text);
  if (!parsed.ok()) {
    return Result<BpeTokenizer>::Err(parsed.error(), parsed.message());
  }
  const JsonValue* root = &parsed.value();
  if (!root->is_object()) {
    return Result<BpeTokenizer>::Err(ErrorCode::CORRUPT_FORMAT,
                                     "Tokenizer JSON root must be an object");
  }

  // Handle wrapper object `{"tokenizer_json": ...}` from `.arcjet` metadata KV
  if (const auto* wrapped = root->find("tokenizer_json")) {
    if (wrapped->is_string()) {
      return load_from_json_string(wrapped->as_string());
    }
    if (wrapped->is_object()) {
      root = wrapped;
    }
  }

  BpeTokenizer tok;
  auto insert_token = [&](uint32_t id, const std::string& token_str, TokenEntry entry) {
    entry.present = true;
    if (id < 512000u) {
      if (id >= tok.dense_tokens_.size()) {
        tok.dense_tokens_.resize(id + 1);
      }
      if (!tok.dense_tokens_[id].present) ++tok.vocab_count_;
      tok.dense_tokens_[id] = std::move(entry);
    } else {
      if (tok.sparse_tokens_.find(id) == tok.sparse_tokens_.end()) ++tok.vocab_count_;
      tok.sparse_tokens_[id] = std::move(entry);
    }
    tok.token_to_id_[token_str] = id;
  };

  // Format A: HuggingFace `tokenizer.json`
  if (const auto* model = root->find("model"); model && model->is_object()) {
    tok.single_digit_split_ = detect_single_digit_split(*root);
    const auto* vocab = model->find("vocab");
    if (!vocab || !vocab->is_object()) {
      return Result<BpeTokenizer>::Err(ErrorCode::CORRUPT_FORMAT,
                                       "Missing model.vocab object in tokenizer.json");
    }
    for (const auto& [token_str, id_val] : vocab->as_object()) {
      if (!id_val.is_int() || id_val.as_int() < 0) {
        return Result<BpeTokenizer>::Err(ErrorCode::CORRUPT_FORMAT,
                                         "Invalid token ID in model.vocab");
      }
      uint32_t id = static_cast<uint32_t>(id_val.as_int());
      TokenEntry entry;
      entry.raw_bytes = decode_gpt2_token_to_raw_bytes(token_str);
      insert_token(id, token_str, std::move(entry));
    }

    if (const auto* merges = model->find("merges")) {
      if (!merges->is_array()) {
        return Result<BpeTokenizer>::Err(ErrorCode::CORRUPT_FORMAT,
                                         "model.merges must be an array");
      }
      uint32_t rank = 0;
      for (const auto& m : merges->as_array()) {
        std::string left;
        std::string right;
        if (m.is_string()) {
          const auto& ms = m.as_string();
          auto sp = ms.find(' ');
          if (sp == std::string::npos || sp == 0 || sp + 1 >= ms.size()) {
            ++rank;
            continue;
          }
          left = ms.substr(0, sp);
          right = ms.substr(sp + 1);
        } else if (m.is_array() && m.as_array().size() == 2 &&
                   m.as_array()[0].is_string() && m.as_array()[1].is_string()) {
          left = m.as_array()[0].as_string();
          right = m.as_array()[1].as_string();
        } else {
          return Result<BpeTokenizer>::Err(ErrorCode::CORRUPT_FORMAT,
                                           "Unsupported merge entry in model.merges");
        }
        auto it_l = tok.token_to_id_.find(left);
        auto it_r = tok.token_to_id_.find(right);
        auto it_m = tok.token_to_id_.find(left + right);
        if (it_l != tok.token_to_id_.end() && it_r != tok.token_to_id_.end() &&
            it_m != tok.token_to_id_.end()) {
          tok.merges_[pack_pair(it_l->second, it_r->second)] = {rank, it_m->second};
        }
        ++rank;
      }
    }

    if (const auto* added = root->find("added_tokens"); added && added->is_array()) {
      for (const auto& item : added->as_array()) {
        if (!item.is_object()) continue;
        const auto* id_val = item.find("id");
        const auto* content_val = item.find("content");
        if (!id_val || !id_val->is_int() || id_val->as_int() < 0 ||
            id_val->as_int() > static_cast<int64_t>(UINT32_MAX) ||
            !content_val || !content_val->is_string()) {
          return Result<BpeTokenizer>::Err(ErrorCode::CORRUPT_FORMAT,
                                           "Invalid entry in added_tokens");
        }
        uint32_t id = static_cast<uint32_t>(id_val->as_int());
        bool is_special = false;
        if (const auto* sp_val = item.find("special"); sp_val && sp_val->is_bool()) {
          is_special = sp_val->as_bool();
        }
        const std::string& content = content_val->as_string();
        const bool is_structural_tag =
            (content == "<think>" || content == "</think>" ||
             content == "<tool_call>" || content == "</tool_call>" ||
             content == "<tool_response>" || content == "</tool_response>");
        TokenEntry entry;
        entry.raw_bytes = content;
        entry.is_added = true;
        entry.is_special = is_special && !is_structural_tag;
        insert_token(id, content, std::move(entry));
        tok.added_tokens_.push_back({content, id, entry.is_special});
      }
    }

    // Some exported tokenizer.json files (the deployed qwen4_tokenizer.json among them) list only
    // the `special: true` tokens in `added_tokens`; the structural tool tags then exist only in
    // `model.vocab`. Without this they would be ordinary vocab entries: the prompt would spell
    // every prior `<tool_call>` / `<tool_response>` as BPE pieces, and the token-id tag handling
    // (stream parser, tool-call grammar) would see them as text. Format B already does this.
    for (std::string_view tag : {"<think>", "</think>", "<tool_call>", "</tool_call>",
                                 "<tool_response>", "</tool_response>"}) {
      const auto it = tok.token_to_id_.find(std::string(tag));
      if (it == tok.token_to_id_.end()) continue;
      const uint32_t id = it->second;
      bool listed = false;
      for (const auto& at : tok.added_tokens_) listed |= (at.id == id);
      if (listed) continue;
      TokenEntry entry;
      entry.raw_bytes = std::string(tag);
      entry.is_added = true;
      entry.is_special = false;
      insert_token(id, std::string(tag), std::move(entry));
      tok.added_tokens_.push_back({std::string(tag), id, false});
    }

    tok.finalize_tables();
    return Result<BpeTokenizer>::Ok(std::move(tok));
  }

  // Format B: GGUF-extracted KV JSON (`tokenizer.ggml.tokens` / `tokenizer.ggml.merges`)
  if (const auto* ggml_tokens = root->find("tokenizer.ggml.tokens");
      ggml_tokens && ggml_tokens->is_array()) {
    const auto* ggml_types = root->find("tokenizer.ggml.token_type");
    const auto& tokens_arr = ggml_tokens->as_array();
    for (size_t i = 0; i < tokens_arr.size(); ++i) {
      if (!tokens_arr[i].is_string()) continue;
      uint32_t id = static_cast<uint32_t>(i);
      const std::string& tstr = tokens_arr[i].as_string();
      int64_t ttype = 1;
      if (ggml_types && ggml_types->is_array() && i < ggml_types->as_array().size() &&
          ggml_types->as_array()[i].is_int()) {
        ttype = ggml_types->as_array()[i].as_int();
      }
      bool is_control = (ttype == 3);
      bool is_user_def = (ttype == 4);
      bool is_structural_tag =
          (tstr == "<think>" || tstr == "</think>" ||
           tstr == "<tool_call>" || tstr == "</tool_call>" ||
           tstr == "<tool_response>" || tstr == "</tool_response>");
      TokenEntry entry;
      entry.raw_bytes = (is_control || is_user_def || is_structural_tag)
                            ? tstr
                            : decode_gpt2_token_to_raw_bytes(tstr);
      entry.is_special = is_control && !is_structural_tag;
      entry.is_added = (is_control || is_user_def || is_structural_tag);
      insert_token(id, tstr, std::move(entry));
      if (entry.is_added) {
        tok.added_tokens_.push_back({tstr, id, entry.is_special});
      }
    }

    if (const auto* merges = root->find("tokenizer.ggml.merges");
        merges && merges->is_array()) {
      uint32_t rank = 0;
      for (const auto& m : merges->as_array()) {
        if (!m.is_string()) {
          ++rank;
          continue;
        }
        const auto& ms = m.as_string();
        auto sp = ms.find(' ');
        if (sp != std::string::npos && sp > 0 && sp + 1 < ms.size()) {
          std::string left = ms.substr(0, sp);
          std::string right = ms.substr(sp + 1);
          auto it_l = tok.token_to_id_.find(left);
          auto it_r = tok.token_to_id_.find(right);
          auto it_m = tok.token_to_id_.find(left + right);
          if (it_l != tok.token_to_id_.end() && it_r != tok.token_to_id_.end() &&
              it_m != tok.token_to_id_.end()) {
            tok.merges_[pack_pair(it_l->second, it_r->second)] = {rank, it_m->second};
          }
        }
        ++rank;
      }
    }

    tok.finalize_tables();
    return Result<BpeTokenizer>::Ok(std::move(tok));
  }

  return Result<BpeTokenizer>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "Unrecognized tokenizer JSON format");
}

BpeTokenizer BpeTokenizer::create_qwen4_byte_fallback() {
  BpeTokenizer tok;
  const auto& tables = gpt2_tables();
  tok.dense_tokens_.resize(256);
  for (uint32_t b = 0; b < 256; ++b) {
    TokenEntry e;
    e.raw_bytes = std::string(1, static_cast<char>(b));
    e.present = true;
    tok.dense_tokens_[b] = std::move(e);
    tok.token_to_id_[tables.byte_to_utf8[b]] = b;
    ++tok.vocab_count_;
  }
  auto add_tok = [&](uint32_t id, const std::string& content, bool is_special) {
    if (id >= tok.dense_tokens_.size()) {
      tok.dense_tokens_.resize(id + 1);
    }
    TokenEntry e;
    e.raw_bytes = content;
    e.is_special = is_special;
    e.is_added = true;
    e.present = true;
    tok.dense_tokens_[id] = std::move(e);
    tok.token_to_id_[content] = id;
    tok.added_tokens_.push_back({content, id, is_special});
    ++tok.vocab_count_;
  };
  add_tok(Qwen4Config::eos_token_id, "<|endoftext|>", true);
  add_tok(Qwen4Config::im_start_token_id, "<|im_start|>", true);
  add_tok(Qwen4Config::im_end_token_id, "<|im_end|>", true);
  add_tok(248058u, "<tool_call>", false);
  add_tok(248059u, "</tool_call>", false);
  add_tok(248066u, "<tool_response>", false);
  add_tok(248067u, "</tool_response>", false);
  add_tok(248068u, "<think>", false);
  add_tok(248069u, "</think>", false);
  tok.finalize_tables();
  return tok;
}

void BpeTokenizer::encode_bpe_piece(std::string_view piece,
                                    std::vector<uint32_t>& out) const {
  if (piece.empty()) return;

  constexpr size_t kMaxCacheablePieceBytes = 256;
  uint64_t piece_hash = 0;
  const bool cacheable =
      (piece_cache_ != nullptr && piece.size() <= kMaxCacheablePieceBytes && vocab_uid_ != 0);
  if (cacheable) {
    piece_hash = fnv1a_piece(vocab_uid_, piece);
    if (piece_cache_->lookup_append(vocab_uid_, piece_hash, piece, out)) {
      return;
    }
  }

  std::array<ThreadBpeNode, kMaxCacheablePieceBytes> stack_nodes;
  std::vector<ThreadBpeNode> heap_nodes;
  ThreadBpeNode* nodes_ptr = stack_nodes.data();
  size_t nodes_count = 0;
  if (piece.size() > kMaxCacheablePieceBytes) {
    heap_nodes.reserve(piece.size());
  }

  for (size_t i = 0; i < piece.size(); ++i) {
    uint8_t b = static_cast<uint8_t>(piece[i]);
    if (!byte_has_token_[b]) continue;
    int32_t idx = static_cast<int32_t>(nodes_count);
    ThreadBpeNode node{byte_to_token_id_[b], idx - 1, -1, true};
    if (piece.size() <= kMaxCacheablePieceBytes) {
      stack_nodes[nodes_count++] = node;
      if (idx > 0) stack_nodes[idx - 1].next = idx;
    } else {
      heap_nodes.push_back(node);
      ++nodes_count;
      nodes_ptr = heap_nodes.data();
      if (idx > 0) heap_nodes[idx - 1].next = idx;
    }
  }
  if (nodes_count == 0) return;

  const size_t out_start = out.size();
  if (nodes_count == 1 || flat_merges_.empty()) {
    for (size_t i = 0; i < nodes_count; ++i) out.push_back(nodes_ptr[i].token_id);
    if (cacheable) {
      piece_cache_->insert(vocab_uid_, piece_hash, piece, out.data() + out_start,
                           out.size() - out_start);
    }
    return;
  }

  std::vector<ThreadBpeCand> heap;
  heap.reserve(nodes_count);
  ThreadBpeCandHeapCmp cmp;
  auto push_if_merge = [&](int32_t left_idx) {
    if (left_idx < 0) return;
    int32_t right_idx = nodes_ptr[left_idx].next;
    if (right_idx < 0) return;
    const FlatMergeSlot* m =
        find_merge(nodes_ptr[left_idx].token_id, nodes_ptr[right_idx].token_id);
    if (m != nullptr) {
      heap.push_back({m->rank, m->merged_id, left_idx, nodes_ptr[left_idx].token_id,
                      nodes_ptr[right_idx].token_id});
      std::push_heap(heap.begin(), heap.end(), cmp);
    }
  };

  for (int32_t i = 0; i + 1 < static_cast<int32_t>(nodes_count); ++i) {
    push_if_merge(i);
  }

  while (!heap.empty()) {
    std::pop_heap(heap.begin(), heap.end(), cmp);
    ThreadBpeCand c = heap.back();
    heap.pop_back();
    ThreadBpeNode& left = nodes_ptr[c.left_idx];
    if (!left.alive || left.next < 0 || left.token_id != c.left_id) continue;
    int32_t right_idx = left.next;
    ThreadBpeNode& right = nodes_ptr[right_idx];
    if (!right.alive || right.token_id != c.right_id) continue;

    // Merged ID is stored directly in Candidate; zero second hash lookup.
    left.token_id = c.merged_id;
    right.alive = false;
    left.next = right.next;
    if (left.next >= 0) {
      nodes_ptr[left.next].prev = c.left_idx;
    }
    push_if_merge(left.prev);
    push_if_merge(c.left_idx);
  }

  for (int32_t idx = 0; idx >= 0; idx = nodes_ptr[idx].next) {
    if (nodes_ptr[idx].alive) out.push_back(nodes_ptr[idx].token_id);
  }

  if (cacheable) {
    piece_cache_->insert(vocab_uid_, piece_hash, piece, out.data() + out_start,
                         out.size() - out_start);
  }
}

void BpeTokenizer::encode_normal_text(std::string_view text,
                                      std::vector<uint32_t>& out,
                                      size_t base_char_off,
                                      std::vector<ResyncPoint>* resync_out,
                                      size_t* tokens_since_resync) const {
  size_t pos = 0;
  while (pos < text.size()) {
    size_t end = next_qwen_piece_end(text, pos, single_digit_split_);
    if (end <= pos) end = pos + 1;
    const size_t before = out.size();
    encode_bpe_piece(text.substr(pos, end - pos), out);
    if (resync_out != nullptr && tokens_since_resync != nullptr) {
      *tokens_since_resync += (out.size() - before);
      if (*tokens_since_resync >= kResyncTokenStride &&
          is_safe_plain_resync_boundary(text, end)) {
        resync_out->push_back({base_char_off + end, out.size(), false, false});
        *tokens_since_resync = 0;
      }
    }
    pos = end;
  }
}

std::vector<uint32_t> BpeTokenizer::encode(std::string_view text,
                                           bool parse_special) const {
  return encode_impl(text, parse_special, nullptr, env_prefix_token_cache_enabled());
}

std::vector<uint32_t> BpeTokenizer::encode_uncached(std::string_view text,
                                                    bool parse_special) const {
  return encode_impl(text, parse_special, nullptr, /*use_prefix_cache=*/false);
}

BpeTokenizer::PrefixCacheStats BpeTokenizer::prefix_cache_stats() const {
  PrefixCacheStats st;
  if (!prefix_cache_) return st;
  std::lock_guard<std::mutex> lk(prefix_cache_->mu);
  st.hits = prefix_cache_->hits;
  st.misses = prefix_cache_->misses;
  st.spliced_tokens = prefix_cache_->spliced_tokens;
  st.entries = prefix_cache_->lru.size();
  return st;
}

void BpeTokenizer::clear_prefix_cache() {
  if (!prefix_cache_) return;
  std::lock_guard<std::mutex> lk(prefix_cache_->mu);
  prefix_cache_->lru.clear();
  prefix_cache_->hits = 0;
  prefix_cache_->misses = 0;
  prefix_cache_->spliced_tokens = 0;
}

std::vector<uint32_t> BpeTokenizer::encode_prompt(
    std::string_view text, const std::vector<std::pair<size_t, size_t>>& literal_spans) const {
  return encode_impl(text, /*parse_special=*/true, &literal_spans, env_prefix_token_cache_enabled());
}

std::vector<uint32_t> BpeTokenizer::encode_impl(
    std::string_view text, bool parse_special,
    const std::vector<std::pair<size_t, size_t>>* literal,
    bool use_prefix_cache) const {
  std::vector<uint32_t> out;
  if (text.empty()) return out;
  out.reserve(text.size() / 3 + 16);

  size_t resume_char_off = 0;
  std::vector<ResyncPoint> splits;
  const bool track_splits = (use_prefix_cache && prefix_cache_ != nullptr && text.size() >= 16);
  // v2.0 T07: client text (inside a literal span) never produces an added token, so control
  // tokens spelled in a message cannot inject a turn or a media placeholder.
  const bool literal_control_text =
      literal != nullptr && !literal->empty() && env_literal_control_text_enabled();
  const bool span_edges = literal != nullptr && !literal->empty() && official_prompt_enabled();

  if (track_splits) {
    std::lock_guard<std::mutex> lk(prefix_cache_->mu);
    auto best_it = prefix_cache_->lru.end();
    size_t best_resume_char_off = 0;
    size_t best_tok_off = 0;

    for (auto it = prefix_cache_->lru.begin(); it != prefix_cache_->lru.end(); ++it) {
      if (it->parse_special != parse_special) continue;
      if (it->literal_control_text != literal_control_text) continue;
      if (it->span_edges != span_edges) continue;
      // Fast common prefix scan between entry.text and text.
      const size_t lim = std::min(it->text.size(), text.size());
      const char* p1 = it->text.data();
      const char* p2 = text.data();
      size_t lcp = 0;
      while (lcp + 8 <= lim && std::memcmp(p1 + lcp, p2 + lcp, 8) == 0) lcp += 8;
      while (lcp < lim && p1[lcp] == p2[lcp]) ++lcp;

      // Full exact hit (text + literal spans equal).
      const bool lit_eq = (literal == nullptr && it->literal_spans.empty()) ||
                          (literal != nullptr && *literal == it->literal_spans);
      if (lcp == text.size() && lcp == it->text.size() && lit_eq) {
        ++prefix_cache_->hits;
        prefix_cache_->spliced_tokens += it->tokens.size();
        std::vector<uint32_t> hit_toks = it->tokens;
        prefix_cache_->lru.splice(prefix_cache_->lru.begin(), prefix_cache_->lru, it);
        return hit_toks;
      }

      // Check highest safe resync point where lookahead bytes + literal spans before split match.
      const size_t safety = std::max<size_t>(max_added_len_, 8u);
      auto spans_match_before = [&](size_t off) {
        auto collect = [off](const std::vector<std::pair<size_t, size_t>>* sp,
                              std::vector<std::pair<size_t, size_t>>& prefix,
                              bool& inside) {
          inside = false;
          if (!sp) return;
          for (const auto& r : *sp) {
            if (r.first < off && off < r.second) {
              inside = true;
              return;
            }
            if (r.second <= off) prefix.push_back(r);
          }
        };
        std::vector<std::pair<size_t, size_t>> a, b;
        bool in_a = false, in_b = false;
        collect(&it->literal_spans, a, in_a);
        collect(literal, b, in_b);
        return !in_a && !in_b && a == b;
      };

      for (auto sit = it->splits.rbegin(); sit != it->splits.rend(); ++sit) {
        if (sit->inside_literal) continue;
        if (sit->char_off == 0 || sit->char_off + safety > lcp) continue;
        if (sit->char_off <= best_resume_char_off) break;
        if (!sit->is_structural && !is_safe_plain_resync_boundary(text, sit->char_off)) continue;
        if (spans_match_before(sit->char_off)) {
          best_it = it;
          best_resume_char_off = sit->char_off;
          best_tok_off = sit->tok_off;
          break;
        }
      }
    }

    if (best_resume_char_off > 0 && best_it != prefix_cache_->lru.end()) {
      resume_char_off = best_resume_char_off;
      out.assign(best_it->tokens.begin(),
                 best_it->tokens.begin() + static_cast<std::ptrdiff_t>(best_tok_off));
      for (const auto& sp : best_it->splits) {
        if (sp.char_off <= resume_char_off) splits.push_back(sp);
      }
      prefix_cache_->lru.splice(prefix_cache_->lru.begin(), prefix_cache_->lru, best_it);
      ++prefix_cache_->hits;
      prefix_cache_->spliced_tokens += out.size();
    } else {
      ++prefix_cache_->misses;
    }
  }

  size_t tokens_since_resync = 0;

  if (!parse_special || added_tokens_.empty()) {
    encode_normal_text(text.substr(resume_char_off), out, resume_char_off,
                       track_splits ? &splits : nullptr,
                       track_splits ? &tokens_since_resync : nullptr);
  } else {
    size_t span = 0;
    if (literal != nullptr) {
      while (span < literal->size() && (*literal)[span].second <= resume_char_off) ++span;
    }
    auto in_literal = [&](size_t at) {
      if (literal == nullptr) return false;
      while (span < literal->size() && (*literal)[span].second <= at) ++span;
      return span < literal->size() && (*literal)[span].first <= at;
    };

    // T08: text without added tokens, cut at every span edge.
    size_t edge_span = span;
    auto encode_plain = [&](size_t b, size_t e) {
      while (span_edges && b < e) {
        while (edge_span < literal->size() && (*literal)[edge_span].second <= b) ++edge_span;
        if (edge_span == literal->size()) break;
        const auto& s = (*literal)[edge_span];
        const size_t cut = s.first > b ? s.first : s.second;
        if (cut >= e) break;
        encode_normal_text(text.substr(b, cut - b), out, b, track_splits ? &splits : nullptr,
                           track_splits ? &tokens_since_resync : nullptr);
        b = cut;
      }
      encode_normal_text(text.substr(b, e - b), out, b, track_splits ? &splits : nullptr,
                         track_splits ? &tokens_since_resync : nullptr);
    };

    size_t pos = resume_char_off;
    size_t plain_start = resume_char_off;
    const size_t n = text.size();
    const bool single_first_byte = (added_first_chars_.size() == 1);
    const char fast_c0 = single_first_byte ? added_first_chars_[0] : '\0';

    while (pos < n) {
      // Fast-skip contiguous bytes that cannot begin any added token.
      if (single_first_byte) {
        const void* hit = std::memchr(text.data() + pos, fast_c0, n - pos);
        if (hit == nullptr) {
          pos = n;
          break;
        }
        pos = static_cast<size_t>(static_cast<const char*>(hit) - text.data());
      } else {
        while (pos < n && !added_first_byte_[static_cast<unsigned char>(text[pos])]) {
          ++pos;
        }
        if (pos >= n) break;
      }

      const AddedToken* matched = nullptr;
      const bool literal_here = in_literal(pos);
      for (const auto& at : added_tokens_) {
        if (literal_here && (literal_control_text || at.structural_tag)) continue;
        if (at.content.empty() || pos + at.content.size() > n) continue;
        if (text[pos] == at.content[0] &&
            std::memcmp(text.data() + pos, at.content.data(), at.content.size()) == 0) {
          matched = &at;
          break;
        }
      }
      if (matched) {
        if (pos > plain_start) {
          encode_plain(plain_start, pos);
        }
        out.push_back(matched->id);
        pos += matched->content.size();
        plain_start = pos;
        if (track_splits) {
          ++tokens_since_resync;
          const bool lit_end = (literal != nullptr && span < literal->size() &&
                                (*literal)[span].first < pos && pos < (*literal)[span].second);
          if (matched->id == Qwen4Config::im_end_token_id ||
              (tokens_since_resync >= kResyncTokenStride &&
               is_safe_plain_resync_boundary(text, pos))) {
            splits.push_back({pos, out.size(), lit_end,
                              matched->id == Qwen4Config::im_end_token_id});
            tokens_since_resync = 0;
          }
        }
      } else {
        ++pos;
      }
    }
    if (pos > plain_start) {
      encode_plain(plain_start, pos);
    }
  }

  if (track_splits) {
    std::lock_guard<std::mutex> lk(prefix_cache_->mu);
    PrefixCacheState::Entry e;
    e.text.assign(text);
    e.parse_special = parse_special;
    e.literal_control_text = literal_control_text;
    e.span_edges = span_edges;
    if (literal != nullptr) e.literal_spans = *literal;
    e.tokens = out;
    e.splits = std::move(splits);
    prefix_cache_->lru.push_front(std::move(e));
    while (prefix_cache_->lru.size() > PrefixCacheState::kMaxEntries) {
      prefix_cache_->lru.pop_back();
    }
  }
  return out;
}

std::string BpeTokenizer::decode_token_raw_bytes(uint32_t token_id,
                                                 bool skip_special_tokens) const {
  const TokenEntry* entry = find_entry(token_id);
  if (!entry) return {};
  if (skip_special_tokens && entry->is_special) return {};
  return entry->raw_bytes;
}

std::string BpeTokenizer::decode(const std::vector<uint32_t>& tokens,
                                 bool skip_special_tokens) const {
  StreamingDetokenizer detok(*this, skip_special_tokens);
  std::string out;
  for (uint32_t id : tokens) {
    out += detok.push_token(id);
  }
  out += detok.flush();
  return out;
}

bool BpeTokenizer::is_added_token(uint32_t token_id) const noexcept {
  const TokenEntry* entry = find_entry(token_id);
  return entry && (entry->is_added || entry->is_special);
}

bool BpeTokenizer::is_special_token(uint32_t token_id) const noexcept {
  const TokenEntry* entry = find_entry(token_id);
  return entry != nullptr && entry->is_special;
}

bool BpeTokenizer::is_stop_token(uint32_t token_id) const noexcept {
  for (uint32_t s : stop_tokens_) {
    if (s == token_id) return true;
  }
  return false;
}

std::optional<uint32_t> BpeTokenizer::token_to_id(std::string_view token) const {
  auto it = token_to_id_.find(std::string(token));
  if (it == token_to_id_.end()) return std::nullopt;
  return it->second;
}

std::string StreamingDetokenizer::push_token(uint32_t token_id) {
  std::string raw = tokenizer_.decode_token_raw_bytes(token_id, skip_special_tokens_);
  if (raw.empty()) return {};
  pending_bytes_ += raw;

  std::string out;
  size_t pos = 0;
  const size_t n = pending_bytes_.size();
  while (pos < n) {
    uint8_t b0 = static_cast<uint8_t>(pending_bytes_[pos]);
    if (b0 <= 0x7Fu) {
      out.push_back(static_cast<char>(b0));
      ++pos;
    } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
      if (pos + 1 >= n) break;  // incomplete 2-byte tail
      uint8_t b1 = static_cast<uint8_t>(pending_bytes_[pos + 1]);
      if ((b1 & 0xC0u) == 0x80u) {
        out.append(pending_bytes_, pos, 2);
        pos += 2;
      } else {
        out += "\xEF\xBF\xBD";
        ++pos;
      }
    } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
      if (pos + 1 < n) {
        uint8_t b1 = static_cast<uint8_t>(pending_bytes_[pos + 1]);
        if ((b1 & 0xC0u) != 0x80u || (b0 == 0xE0u && b1 < 0xA0u) ||
            (b0 == 0xEDu && b1 > 0x9Fu)) {
          out += "\xEF\xBF\xBD";
          ++pos;
          continue;
        }
      }
      if (pos + 2 >= n) break;  // incomplete 3-byte tail
      uint8_t b2 = static_cast<uint8_t>(pending_bytes_[pos + 2]);
      if ((b2 & 0xC0u) == 0x80u) {
        out.append(pending_bytes_, pos, 3);
        pos += 3;
      } else {
        out += "\xEF\xBF\xBD";
        ++pos;
      }
    } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
      if (pos + 1 < n) {
        uint8_t b1 = static_cast<uint8_t>(pending_bytes_[pos + 1]);
        if ((b1 & 0xC0u) != 0x80u || (b0 == 0xF0u && b1 < 0x90u) ||
            (b0 == 0xF4u && b1 > 0x8Fu)) {
          out += "\xEF\xBF\xBD";
          ++pos;
          continue;
        }
      }
      if (pos + 2 < n) {
        uint8_t b2 = static_cast<uint8_t>(pending_bytes_[pos + 2]);
        if ((b2 & 0xC0u) != 0x80u) {
          out += "\xEF\xBF\xBD";
          ++pos;
          continue;
        }
      }
      if (pos + 3 >= n) break;  // incomplete 4-byte tail
      uint8_t b3 = static_cast<uint8_t>(pending_bytes_[pos + 3]);
      if ((b3 & 0xC0u) == 0x80u) {
        out.append(pending_bytes_, pos, 4);
        pos += 4;
      } else {
        out += "\xEF\xBF\xBD";
        ++pos;
      }
    } else {
      out += "\xEF\xBF\xBD";
      ++pos;
    }
  }
  pending_bytes_.erase(0, pos);
  return out;
}

std::string StreamingDetokenizer::flush() {
  if (pending_bytes_.empty()) return {};
  std::string out;
  // Remaining bytes could only be an incomplete trailing UTF-8 sequence.
  out += "\xEF\xBF\xBD";
  pending_bytes_.clear();
  return out;
}

void StreamingDetokenizer::reset() {
  pending_bytes_.clear();
}

}  // namespace arcjet::server
