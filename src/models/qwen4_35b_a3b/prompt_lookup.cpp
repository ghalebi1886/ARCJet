#include "prompt_lookup.h"

#include "vision_rows.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string_view>
#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sys/sysmacros.h>
#endif

namespace arcjet::models::qwen4 {

namespace {

bool ascii_iequals_pl(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    const char la =
        (ca >= 'A' && ca <= 'Z') ? static_cast<char>(ca + ('a' - 'A')) : static_cast<char>(ca);
    const char lb =
        (cb >= 'A' && cb <= 'Z') ? static_cast<char>(cb + ('a' - 'A')) : static_cast<char>(cb);
    if (la != lb) return false;
  }
  return true;
}

uint32_t crc32c_compute(const uint8_t* data, size_t len) noexcept {
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (int bit = 0; bit < 8; ++bit) {
      const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
      crc = (crc >> 1) ^ (0x82F63B78u & mask);
    }
  }
  return crc ^ 0xFFFFFFFFu;
}

// v17 Ticket 03 (C1): append-style shadow projections. They write into a caller-owned buffer whose
// capacity is retained across turns, so a steady-state ingest performs no heap allocation.
void append_json_escaped_shadow_text(std::string& out, std::string_view raw) {
  static constexpr char kHex[] = "0123456789abcdef";
  for (unsigned char c : raw) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          out += "\\u00";
          out.push_back(kHex[(c >> 4) & 0xF]);
          out.push_back(kHex[c & 0xF]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
}

void append_diff_shadow_text(std::string& out, std::string_view raw, char sign) {
  size_t pos = 0;
  while (pos < raw.size()) {
    size_t nl = raw.find('\n', pos);
    out.push_back(sign);
    if (nl == std::string_view::npos) {
      out.append(raw.substr(pos));
      break;
    }
    out.append(raw.substr(pos, nl - pos + 1));
    pos = nl + 1;
  }
}

bool starts_with_sv(std::string_view s, std::string_view prefix) noexcept {
  return s.size() >= prefix.size() && s.substr(0u, prefix.size()) == prefix;
}

/// Detect whether `raw` contains real unified-diff hunks (requiring an explicit diff marker such
/// as `@@ ... @@`, `diff --git `, or paired `--- `/`+++ ` headers alongside diff body lines) so
/// plain Markdown bullet lists and indented prose are never falsely stripped.
bool looks_like_unified_diff(std::string_view raw) noexcept {
  bool has_hunk_hdr = false;
  bool has_diff_git = false;
  bool has_minus_file_hdr = false;
  bool has_plus_file_hdr = false;
  uint32_t plus_lines = 0u;
  uint32_t minus_lines = 0u;
  uint32_t space_lines = 0u;

  size_t pos = 0u;
  while (pos < raw.size()) {
    const size_t nl = raw.find('\n', pos);
    const std::string_view line =
        (nl == std::string_view::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos);
    pos = (nl == std::string_view::npos) ? raw.size() : (nl + 1u);
    if (line.empty()) continue;

    if (starts_with_sv(line, "@@ ") && line.find(" @@", 3u) != std::string_view::npos) {
      has_hunk_hdr = true;
      continue;
    }
    if (starts_with_sv(line, "diff --git ")) {
      has_diff_git = true;
      continue;
    }
    if (starts_with_sv(line, "--- ")) {
      has_minus_file_hdr = true;
      continue;
    }
    if (starts_with_sv(line, "+++ ")) {
      has_plus_file_hdr = true;
      continue;
    }
    if (starts_with_sv(line, "index ")) continue;
    if (line[0] == ' ') {
      ++space_lines;
    } else if (line[0] == '+' && !starts_with_sv(line, "++")) {
      ++plus_lines;
    } else if (line[0] == '-' && !starts_with_sv(line, "--")) {
      ++minus_lines;
    }
  }

  const bool has_diff_marker =
      has_hunk_hdr || has_diff_git || (has_minus_file_hdr && has_plus_file_hdr);
  return has_diff_marker && (plus_lines + minus_lines + space_lines) >= 2u;
}

/// Strip unified-diff prefixes (`' '` context and `'+'` added lines) into clean post-patch code,
/// skipping `'-'` removed lines and diff headers (`@@`, `+++`, `---`, `diff --git`, `index`).
void append_stripped_diff_shadow_text(std::string& out, std::string_view raw) {
  size_t pos = 0u;
  while (pos < raw.size()) {
    const size_t nl = raw.find('\n', pos);
    const std::string_view line_with_nl =
        (nl == std::string_view::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos + 1u);
    pos = (nl == std::string_view::npos) ? raw.size() : (nl + 1u);
    if (line_with_nl.empty()) continue;

    if (starts_with_sv(line_with_nl, "@@ ") || starts_with_sv(line_with_nl, "+++ ") ||
        starts_with_sv(line_with_nl, "--- ") || starts_with_sv(line_with_nl, "diff --git ") ||
        starts_with_sv(line_with_nl, "index ") ||
        starts_with_sv(line_with_nl, "\\ No newline")) {
      continue;
    }
    const char first = line_with_nl[0];
    if (first == '-') continue;
    if (first == ' ' || first == '+') {
      out.append(line_with_nl.substr(1u));
    } else {
      out.append(line_with_nl);
    }
  }
}

constexpr size_t kMaxRawShadowBytes = 262144u;

template <typename EmitSpanFn>
void synthesize_shadow_projections(std::string_view raw,
                                   const PromptLookupProposer::ShadowEncodeFn& encode_fn,
                                   std::string& projected,
                                   std::vector<uint32_t>& shadow_toks,
                                   EmitSpanFn&& emit_span) {
  if (raw.empty() || !encode_fn) return;
  // 4 standard AgSpec projections: JSON-escaped, '+' added, '-' removed, and ' ' context lines.
  for (int variant = 0; variant < 4; ++variant) {
    projected.clear();
    if (variant == 0) {
      append_json_escaped_shadow_text(projected, raw);
    } else if (variant == 1) {
      append_diff_shadow_text(projected, raw, '+');
    } else if (variant == 2) {
      append_diff_shadow_text(projected, raw, '-');
    } else {
      append_diff_shadow_text(projected, raw, ' ');
    }
    shadow_toks.clear();
    if (!encode_fn(projected, &shadow_toks) || shadow_toks.size() < 4u) continue;
    emit_span(shadow_toks.data(), shadow_toks.size());
  }
  // When the input chunk itself is a unified diff, also emit a clean stripped-code shadow view.
  if (looks_like_unified_diff(raw)) {
    projected.clear();
    append_stripped_diff_shadow_text(projected, raw);
    if (!projected.empty()) {
      shadow_toks.clear();
      if (encode_fn(projected, &shadow_toks) && shadow_toks.size() >= 4u) {
        emit_span(shadow_toks.data(), shadow_toks.size());
      }
    }
  }
}

/// Slice `raw_text` into <= `kMaxRawShadowBytes` chunks, preferring `\n` boundaries so diff line
/// prefixes never split mid-line.
size_t next_shadow_chunk_end(std::string_view raw_text, size_t start) noexcept {
  const size_t remaining = raw_text.size() - start;
  if (remaining <= kMaxRawShadowBytes) return raw_text.size();
  const size_t hard_end = start + kMaxRawShadowBytes;
  const size_t nl = raw_text.rfind('\n', hard_end - 1u);
  if (nl != std::string_view::npos && nl >= start) {
    return nl + 1u;
  }
  return hard_end;
}

template <typename EmitRawFn, typename EmitShadowFn>
WorkspaceShadowStats ingest_workspace_document_chunks(
    std::string_view raw_text,
    const PromptLookupProposer::ShadowEncodeFn& encode_fn,
    bool emit_shadows,
    std::string& projected,
    std::vector<uint32_t>& tok_buf,
    EmitRawFn&& on_raw_span,
    EmitShadowFn&& on_shadow_span) {
  WorkspaceShadowStats st{};
  if (raw_text.empty() || !encode_fn) return st;

  size_t pos = 0u;
  while (pos < raw_text.size()) {
    const size_t end = next_shadow_chunk_end(raw_text, pos);
    const std::string_view chunk = raw_text.substr(pos, end - pos);
    pos = end;
    if (chunk.empty()) continue;

    tok_buf.clear();
    if (encode_fn(chunk, &tok_buf) && !tok_buf.empty()) {
      on_raw_span(tok_buf.data(), tok_buf.size());
      st.raw_tokens += tok_buf.size();
    }

    if (emit_shadows) {
      synthesize_shadow_projections(
          chunk, encode_fn, projected, tok_buf,
          [&](const uint32_t* toks, size_t n) {
            on_shadow_span(toks, n);
            ++st.shadow_spans;
            st.shadow_tokens += n;
          });
    }
  }
  return st;
}

constexpr uint64_t kMaxPersistedCorpusBytes = 8ULL * 1024ULL * 1024ULL;
constexpr uint32_t kCorpusMagic1 = 0x4A435241u;  // "ARCJ"
constexpr uint32_t kCorpusMagic2 = 0x50524F43u;  // "CORP"
constexpr uint32_t kCorpusFormatVersion = 1u;

bool is_unsafe_corpus_path(const std::string& path) noexcept {
  if (path.empty()) return true;
  std::error_code ec;
  const std::filesystem::path p(path);
  const std::filesystem::path parent = p.has_parent_path() ? p.parent_path() : std::filesystem::path(".");
  const std::filesystem::path canon = std::filesystem::weakly_canonical(parent, ec);
#if defined(__linux__)
  const std::string target = (!ec && !canon.empty()) ? canon.string() : parent.string();
  struct stat st{};
  if (::stat(target.c_str(), &st) == 0) {
    const unsigned int maj = major(st.st_dev);
    const unsigned int min = minor(st.st_dev);
    for (unsigned int cand_min : {min, 0u}) {
      char sys_path[128];
      std::snprintf(sys_path, sizeof(sys_path), "/sys/dev/block/%u:%u/queue/rotational", maj, cand_min);
      FILE* rf = std::fopen(sys_path, "rb");
      if (rf != nullptr) {
        const int ch = std::fgetc(rf);
        std::fclose(rf);
        if (ch == '1') return true;
        break;
      }
    }
  }
#endif
  return false;
}

bool atomic_write_corpus_file(const std::string& path,
                              const std::vector<uint32_t>& primary,
                              const std::vector<uint32_t>& shadow) {
  if (is_unsafe_corpus_path(path)) return false;
  const uint64_t header_bytes = 24ULL;
  const uint64_t payload_bytes =
      (static_cast<uint64_t>(primary.size()) + static_cast<uint64_t>(shadow.size())) * sizeof(uint32_t);
  const uint64_t total_bytes = header_bytes + payload_bytes + sizeof(uint32_t);
  if (total_bytes > kMaxPersistedCorpusBytes) return false;

  std::vector<uint8_t> buf(static_cast<size_t>(total_bytes));
  uint32_t hdr[6] = {
      kCorpusMagic1,
      kCorpusMagic2,
      kCorpusFormatVersion,
      static_cast<uint32_t>(primary.size()),
      static_cast<uint32_t>(shadow.size()),
      0u,
  };
  std::memcpy(buf.data(), hdr, sizeof(hdr));
  size_t off = sizeof(hdr);
  if (!primary.empty()) {
    std::memcpy(buf.data() + off, primary.data(), primary.size() * sizeof(uint32_t));
    off += primary.size() * sizeof(uint32_t);
  }
  if (!shadow.empty()) {
    std::memcpy(buf.data() + off, shadow.data(), shadow.size() * sizeof(uint32_t));
    off += shadow.size() * sizeof(uint32_t);
  }
  const uint32_t crc = crc32c_compute(buf.data(), off);
  std::memcpy(buf.data() + off, &crc, sizeof(crc));

  static std::atomic<uint64_t> tmp_seq{0u};
  const uint64_t seq = tmp_seq.fetch_add(1u, std::memory_order_relaxed);
#if defined(_WIN32)
  const std::string tmp = path + ".tmp." + std::to_string(seq);
#else
  const std::string tmp =
      path + ".tmp." + std::to_string(static_cast<long>(::getpid())) + "." + std::to_string(seq);
#endif
  FILE* fp = std::fopen(tmp.c_str(), "wb");
  if (!fp) return false;
  const size_t written = std::fwrite(buf.data(), 1, buf.size(), fp);
  const int flush_rc = std::fflush(fp);
#if !defined(_WIN32)
  const int fsync_rc = (written == buf.size() && flush_rc == 0) ? ::fsync(::fileno(fp)) : -1;
#else
  const int fsync_rc = 0;
#endif
  const int close_rc = std::fclose(fp);
  if (written != buf.size() || flush_rc != 0 || fsync_rc != 0 || close_rc != 0) {
    std::remove(tmp.c_str());
    return false;
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    return false;
  }
  return true;
}

bool read_corpus_file(const std::string& path,
                      std::vector<uint32_t>& primary_out,
                      std::vector<uint32_t>& shadow_out) {
  primary_out.clear();
  shadow_out.clear();
  if (path.empty()) return false;
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) return false;
  if (std::fseek(fp, 0, SEEK_END) != 0) {
    std::fclose(fp);
    return false;
  }
  const long sz = std::ftell(fp);
  if (sz < 28L || static_cast<uint64_t>(sz) > kMaxPersistedCorpusBytes) {
    std::fclose(fp);
    return false;
  }
  std::fseek(fp, 0, SEEK_SET);
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  const size_t got = std::fread(buf.data(), 1, buf.size(), fp);
  std::fclose(fp);
  if (got != buf.size()) return false;

  uint32_t hdr[6] = {};
  std::memcpy(hdr, buf.data(), sizeof(hdr));
  if (hdr[0] != kCorpusMagic1 || hdr[1] != kCorpusMagic2 || hdr[2] != kCorpusFormatVersion) {
    return false;
  }
  const uint64_t n_prim = hdr[3];
  const uint64_t n_shad = hdr[4];
  const uint64_t expected_sz = 24ULL + (n_prim + n_shad) * sizeof(uint32_t) + sizeof(uint32_t);
  if (expected_sz != buf.size()) return false;

  const uint32_t expected_crc = crc32c_compute(buf.data(), buf.size() - sizeof(uint32_t));
  uint32_t stored_crc = 0u;
  std::memcpy(&stored_crc, buf.data() + buf.size() - sizeof(uint32_t), sizeof(uint32_t));
  if (stored_crc != expected_crc) return false;

  primary_out.resize(static_cast<size_t>(n_prim));
  shadow_out.resize(static_cast<size_t>(n_shad));
  size_t off = 24u;
  if (n_prim > 0) {
    std::memcpy(primary_out.data(), buf.data() + off, n_prim * sizeof(uint32_t));
    off += n_prim * sizeof(uint32_t);
  }
  if (n_shad > 0) {
    std::memcpy(shadow_out.data(), buf.data() + off, n_shad * sizeof(uint32_t));
  }
  return true;
}

// Ticket 23: Largest wide copy-block rung length a match with strict backward extension `strict_ext`
// can unlock, capped by its usable continuation length `take`.
// `copy_block.cpp::copy_min_extension(L) = ceil(3 * L / 4)`, so
// `strict_ext >= ceil(3 * L / 4)` <=> `L <= floor(4 * strict_ext / 3)`.
// Ranking candidates by this usable length (instead of only absolute max tol/strict extension)
// stops a newer occurrence that extends far backward but has tiny `avail` from shadowing an older
// occurrence that can supply a long usable continuation (e.g. early in an alternating loop).
inline uint32_t lookup_projected_take(uint32_t strict_ext, uint32_t take) noexcept {
  const uint64_t max_by_ext = (4ULL * static_cast<uint64_t>(strict_ext)) / 3ULL;
  return static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(take), max_by_ext));
}

}  // namespace

bool parse_agspec_suffix_env(bool default_val) noexcept {
  const char* env = std::getenv("ARCJET_AGSPEC_SUFFIX");
  if (env == nullptr || env[0] == '\0') return default_val;
  const std::string_view v(env);
  if (v == "1" || ascii_iequals_pl(v, "true") || ascii_iequals_pl(v, "on")) return true;
  if (v == "0" || ascii_iequals_pl(v, "false") || ascii_iequals_pl(v, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet-suffix] WARNING: invalid ARCJET_AGSPEC_SUFFIX='%s' "
                 "(expected 1/true/on or 0/false/off); using %s\n",
                 env, default_val ? "true" : "false");
  }
  return default_val;
}

bool parse_lookup_8gram_env(bool default_val) noexcept {
  const char* env = std::getenv("ARCJET_LOOKUP_8GRAM");
  if (env == nullptr || env[0] == '\0') return default_val;
  const std::string_view v(env);
  if (v == "1" || ascii_iequals_pl(v, "true") || ascii_iequals_pl(v, "on")) return true;
  if (v == "0" || ascii_iequals_pl(v, "false") || ascii_iequals_pl(v, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet-suffix] WARNING: invalid ARCJET_LOOKUP_8GRAM='%s' "
                 "(expected 1/true/on or 0/false/off); using %s\n",
                 env, default_val ? "true" : "false");
  }
  return default_val;
}

bool parse_global_suffix_env(bool default_val) noexcept {
  const char* env = std::getenv("ARCJET_GLOBAL_SUFFIX_RING");
  if (env == nullptr || env[0] == '\0') return default_val;
  const std::string_view v(env);
  if (v == "1" || ascii_iequals_pl(v, "true") || ascii_iequals_pl(v, "on")) return true;
  if (v == "0" || ascii_iequals_pl(v, "false") || ascii_iequals_pl(v, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet-suffix] WARNING: invalid ARCJET_GLOBAL_SUFFIX_RING='%s' "
                 "(expected 1/true/on or 0/false/off); using %s\n",
                 env, default_val ? "true" : "false");
  }
  return default_val;
}

// =============================================================================================
// GlobalSuffixCorpus
// =============================================================================================

GlobalSuffixCorpus::GlobalSuffixCorpus()
    : ring_(kCorpusCapacity, kBoundaryToken),
      tables_(static_cast<size_t>(kNumBuckets) * kWays, kEmptySlot) {}

GlobalSuffixCorpus& GlobalSuffixCorpus::instance() {
  static GlobalSuffixCorpus corpus;
  return corpus;
}

void GlobalSuffixCorpus::clear() noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  std::fill(tables_.begin(), tables_.end(), kEmptySlot);
  total_len_ = 0ULL;
}

uint64_t GlobalSuffixCorpus::total_published() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return total_len_;
}

void GlobalSuffixCorpus::publish(const uint32_t* tokens, size_t count, size_t index_from) noexcept {
  if (tokens == nullptr || count <= kNgram) return;
  std::lock_guard<std::mutex> lk(mu_);

  size_t start = 0u;
  if (count + 1u > kCorpusCapacity) {
    start = count - (kCorpusCapacity - 1u);
  }

  uint64_t span_begin = total_len_;
  for (size_t i = start; i < count; ++i) {
    if (vision::is_forbidden_draft_id(tokens[i])) {
      // ADR-0010 §3: treat media placeholder ids as hard boundary fences in the global corpus so
      // 2K-token image runs never pollute buckets, never seed matches, and never leak across chats.
      ring_[total_len_ & kCorpusMask] = kBoundaryToken;
      total_len_ += 1ULL;
      span_begin = total_len_;
      continue;
    }
    const uint32_t tok = (tokens[i] == kBoundaryToken) ? 0u : tokens[i];
    const uint64_t pos = total_len_;
    ring_[pos & kCorpusMask] = tok;
    total_len_ = pos + 1ULL;

    const uint64_t span_len = total_len_ - span_begin;
    if (span_len >= kNgram && i >= index_from && (i + 1u) < count &&
        !vision::is_forbidden_draft_id(tokens[i + 1u])) {
      const uint64_t start_pos = total_len_ - kNgram;
      const uint32_t slot_val = static_cast<uint32_t>(start_pos);
      if (slot_val != kEmptySlot) {
        uint32_t gram[kNgram];
        for (uint32_t k = 0u; k < kNgram; ++k) {
          gram[k] = ring_[(start_pos + k) & kCorpusMask];
        }
        const uint32_t bucket =
            static_cast<uint32_t>(PromptLookupProposer::hash_ngram(gram, kNgram) & kBucketMask);
        uint32_t* slots = tables_.data() + static_cast<size_t>(bucket) * kWays;
        if (slots[0] != slot_val) {
          const uint64_t c_win_start =
              (total_len_ > kCorpusCapacity) ? (total_len_ - kCorpusCapacity) : 0ULL;
          uint32_t evict_way = kWays;
          uint32_t same_count = 0u;
          uint32_t oldest_same = kWays - 1u;
          for (uint32_t w = 0u; w < kWays; ++w) {
            const uint32_t s = slots[w];
            if (s == kEmptySlot) {
              evict_way = w;
              break;
            }
            uint64_t m = ~0ULL;
            if (total_len_ <= 0xFFFFFFFFULL) {
              m = static_cast<uint64_t>(s);
              if (m < c_win_start || m >= total_len_) {
                evict_way = w;
                break;
              }
            } else {
              const uint32_t delta = static_cast<uint32_t>(total_len_) - s;
              if (delta == 0u || delta > kCorpusCapacity ||
                  (total_len_ - static_cast<uint64_t>(delta)) < c_win_start) {
                evict_way = w;
                break;
              }
              m = total_len_ - static_cast<uint64_t>(delta);
            }
            if (ring_[m & kCorpusMask] == gram[0] &&
                ring_[(m + 1u) & kCorpusMask] == gram[1] &&
                ring_[(m + 2u) & kCorpusMask] == gram[2] &&
                ring_[(m + 3u) & kCorpusMask] == gram[3]) {
              ++same_count;
              oldest_same = w;
            }
          }
          if (evict_way == kWays) {
            evict_way = (same_count >= 5u && same_count < kWays) ? oldest_same : (kWays - 1u);
          }
          for (uint32_t w = evict_way; w > 0u; --w) {
            slots[w] = slots[w - 1u];
          }
          slots[0] = slot_val;
        }
      }
    }
  }

  // Fence span end so backward extension and forward continuations never cross unrelated spans.
  ring_[total_len_ & kCorpusMask] = kBoundaryToken;
  total_len_ += 1ULL;
}

uint32_t GlobalSuffixCorpus::query(const uint32_t* query4,
                                   const uint32_t* local_tail,
                                   uint32_t local_tail_len,
                                   uint32_t max_extension,
                                   uint32_t min_strict_ext,
                                   uint32_t max_out_toks,
                                   MatchCandidate (&out_cands)[kWays]) const noexcept {
  if (query4 == nullptr || max_out_toks == 0u) return 0u;
  if (local_tail == nullptr) local_tail_len = 0u;
  const uint32_t preview_cap = std::min<uint32_t>(max_out_toks, 32u);
  const uint32_t bucket =
      static_cast<uint32_t>(PromptLookupProposer::hash_ngram(query4, kNgram) & kBucketMask);

  std::lock_guard<std::mutex> lk(mu_);
  if (total_len_ <= kNgram) return 0u;
  const uint64_t win_start =
      (total_len_ > kCorpusCapacity) ? (total_len_ - kCorpusCapacity) : 0ULL;
  const uint32_t* slots = tables_.data() + static_cast<size_t>(bucket) * kWays;

  uint32_t found = 0u;
  for (uint32_t w = 0u; w < kWays; ++w) {
    const uint32_t slot = slots[w];
    if (slot == kEmptySlot) continue;
    uint64_t m = ~0ULL;
    if (total_len_ <= 0xFFFFFFFFULL) {
      m = static_cast<uint64_t>(slot);
      if (m < win_start || m + kNgram >= total_len_) continue;
    } else {
      const uint32_t delta = static_cast<uint32_t>(total_len_) - slot;
      if (delta <= kNgram || delta > kCorpusCapacity) continue;
      m = total_len_ - static_cast<uint64_t>(delta);
      if (m < win_start) continue;
    }

    bool exact = true;
    for (uint32_t i = 0u; i < kNgram; ++i) {
      const uint32_t rt = ring_[(m + i) & kCorpusMask];
      if (rt == kBoundaryToken || rt != query4[i]) {
        exact = false;
        break;
      }
    }
    if (!exact) continue;

    // Count available continuation tokens before the span's kBoundaryToken fence (capped at 32).
    const uint64_t cont_start = m + kNgram;
    uint32_t avail = 0u;
    MatchCandidate cand{};
    while (avail < preview_cap && (cont_start + avail) < total_len_) {
      const uint32_t ct = ring_[(cont_start + avail) & kCorpusMask];
      if (ct == kBoundaryToken) break;
      cand.preview[avail] = ct;
      ++avail;
    }
    if (avail == 0u) continue;

    // Backward extension against `local_tail` (which ends with query4[0..2] -> local_tail_len >= 3).
    uint32_t strict = kNgram;
    uint32_t tol = kNgram;
    bool skipped = false;
    bool in_strict = true;
    // local_tail[local_tail_len - 1] == query4[2], local_tail[local_tail_len - 3] == query4[0].
    for (uint32_t k = kNgram; k < max_extension; ++k) {
      if (m + kNgram - 1u < k) break;
      const uint64_t pc = m + kNgram - 1u - k;
      if (pc < win_start) break;
      const uint32_t ctok = ring_[pc & kCorpusMask];
      if (ctok == kBoundaryToken) break;
      // Offset into local_tail: k == 3 corresponds to query4[0] = local_tail[local_tail_len - 3];
      // k >= 4 corresponds to local_tail[local_tail_len - k].
      if (k > local_tail_len) break;
      const uint32_t qtok = local_tail[local_tail_len - k];
      if (ctok == qtok) {
        ++tol;
        if (in_strict) ++strict;
      } else if (!skipped) {
        skipped = true;
        in_strict = false;
      } else {
        break;
      }
    }

    if (strict < min_strict_ext && tol < min_strict_ext) continue;

    cand.strict_ext = strict;
    cand.tol_ext = tol;
    cand.avail = avail;
    cand.preview_len = avail;
    cand.first_tok = cand.preview[0];
    cand.second_tok = (avail >= 2u) ? cand.preview[1] : ~0U;
    cand.recency = m;
    out_cands[found++] = cand;
  }
  return found;
}

void GlobalSuffixCorpus::snapshot(std::vector<uint32_t>& out, size_t max_tokens) const {
  out.clear();
  std::lock_guard<std::mutex> lk(mu_);
  const uint64_t avail = std::min<uint64_t>({total_len_, kCorpusCapacity, max_tokens});
  if (avail == 0u) return;
  const uint64_t start = total_len_ - avail;
  out.resize(static_cast<size_t>(avail));
  for (uint64_t i = 0u; i < avail; ++i) {
    out[static_cast<size_t>(i)] = ring_[(start + i) & kCorpusMask];
  }
}

bool GlobalSuffixCorpus::save(const std::string& path) const {
  std::vector<uint32_t> primary;
  snapshot(primary, 900000u);
  return atomic_write_corpus_file(path, primary, {});
}

bool GlobalSuffixCorpus::load(const std::string& path) {
  if (is_unsafe_corpus_path(path)) return false;
  std::vector<uint32_t> primary, shadow;
  if (!read_corpus_file(path, primary, shadow)) return false;
  clear();
  auto publish_spans = [&](const std::vector<uint32_t>& seq) {
    size_t i = 0u;
    while (i < seq.size()) {
      if (seq[i] == kBoundaryToken) {
        ++i;
        continue;
      }
      size_t j = i;
      while (j < seq.size() && seq[j] != kBoundaryToken) ++j;
      if (j - i > kNgram) {
        publish(seq.data() + i, j - i);
      }
      i = j;
    }
  };
  publish_spans(primary);
  publish_spans(shadow);
  return true;
}

uint32_t GlobalSuffixCorpus::query_prefix(const uint32_t* prefix,
                                          size_t prefix_len,
                                          uint32_t max_out_toks,
                                          uint32_t* out_tokens,
                                          uint32_t* match_len_out) const noexcept {
  if (match_len_out) *match_len_out = 0u;
  if (prefix == nullptr || prefix_len < kNgram || out_tokens == nullptr || max_out_toks == 0u) {
    return 0u;
  }
  const uint32_t* tail4 = prefix + (prefix_len - kNgram);
  const uint32_t tail_len = static_cast<uint32_t>(std::min<size_t>(prefix_len - 1u, 63u));
  const uint32_t* local_tail = prefix + (prefix_len - 1u - tail_len);
  MatchCandidate cands[kWays];
  const uint32_t n =
      query(tail4, local_tail, tail_len, 64u, kNgram, std::min(max_out_toks, 32u), cands);
  if (n == 0u) return 0u;
  uint32_t best = 0u;
  for (uint32_t i = 1u; i < n; ++i) {
    if (cands[i].strict_ext > cands[best].strict_ext ||
        (cands[i].strict_ext == cands[best].strict_ext && cands[i].recency > cands[best].recency)) {
      best = i;
    }
  }
  const uint32_t take = std::min(cands[best].preview_len, max_out_toks);
  for (uint32_t i = 0u; i < take; ++i) out_tokens[i] = cands[best].preview[i];
  if (match_len_out) *match_len_out = cands[best].strict_ext;
  return take;
}

// =============================================================================================
// PromptLookupProposer
// =============================================================================================

PromptLookupProposer::PromptLookupProposer()
    : PromptLookupProposer(PromptLookupConfig{}) {}

PromptLookupProposer::PromptLookupProposer(const PromptLookupConfig& cfg)
    : cfg_(cfg),
      ring_(kRingCapacity, 0u),
      tables_(static_cast<size_t>(kNumOrders) * kNumBuckets * kWays, kEmptySlot),
      table8_(static_cast<size_t>(kAnchor8NumBuckets) * kAnchor8Ways, kEmptySlot),
      anchor8_enabled_(parse_lookup_8gram_env(true)) {
  if (global_corpus_active()) {
    (void)GlobalSuffixCorpus::instance();
  }
}

PromptLookupProposer::PromptLookupProposer(const PromptLookupProposer& other)
    : cfg_(other.cfg_),
      ring_(other.ring_),
      tables_(other.tables_),
      table8_(other.table8_),
      total_len_(other.total_len_),
      ring_valid_floor_(other.ring_valid_floor_),
      published_len_(other.published_len_),
      work_ns_(other.work_ns_),
      cooldown_(other.cooldown_),
      consecutive_rejects_(other.consecutive_rejects_),
      follow_valid_(other.follow_valid_),
      follow_cont_(other.follow_cont_),
      follow_e_(other.follow_e_),
      verified_tails_(other.verified_tails_),
      verified_tail_head_(other.verified_tail_head_),
      last_verified_slot_(other.last_verified_slot_),
      last_verified_off_(other.last_verified_off_),
      last_step_was_verified_tail_(other.last_step_was_verified_tail_),
      last_step_was_anchor8_(other.last_step_was_anchor8_),
      last_matched_order_(other.last_matched_order_),
      anchor8_hits_(other.anchor8_hits_),
      shadow_id_to_piece_(other.shadow_id_to_piece_),
      shadow_encode_fn_(other.shadow_encode_fn_),
      shadow_ring_(other.shadow_ring_),
      shadow_table_(other.shadow_table_),
      shadow_len_(other.shadow_len_),
      // v17 Ticket 03 (C1): carry the prefix-delta bookkeeping; the shadow scratch buffers are
      // transient, so a copy keeps whatever capacity it already has.
      prompt_base_(other.prompt_base_),
      prompt_token_offset_(other.prompt_token_offset_),
      prompt_synced_len_(other.prompt_synced_len_),
      last_ingest_(other.last_ingest_),
      tables_dirty_(other.tables_dirty_),
      table8_dirty_(other.table8_dirty_),
      shadow_dirty_(other.shadow_dirty_),
      anchor8_enabled_(other.anchor8_enabled_) {}

PromptLookupProposer& PromptLookupProposer::operator=(
    const PromptLookupProposer& other) noexcept {
  if (this == &other) return *this;
  cfg_ = other.cfg_;
  if (ring_.size() == other.ring_.size() && !ring_.empty()) {
    std::memcpy(ring_.data(), other.ring_.data(), ring_.size() * sizeof(uint32_t));
  } else {
    ring_ = other.ring_;
  }
  if (tables_.size() == other.tables_.size() && !tables_.empty()) {
    std::memcpy(tables_.data(), other.tables_.data(), tables_.size() * sizeof(uint32_t));
  } else {
    tables_ = other.tables_;
  }
  if (table8_.size() == other.table8_.size() && !table8_.empty()) {
    std::memcpy(table8_.data(), other.table8_.data(), table8_.size() * sizeof(uint32_t));
  } else {
    table8_ = other.table8_;
  }
  total_len_ = other.total_len_;
  ring_valid_floor_ = other.ring_valid_floor_;
  published_len_ = other.published_len_;
  work_ns_ = other.work_ns_;
  cooldown_ = other.cooldown_;
  consecutive_rejects_ = other.consecutive_rejects_;
  follow_valid_ = other.follow_valid_;
  follow_cont_ = other.follow_cont_;
  follow_e_ = other.follow_e_;
  verified_tails_ = other.verified_tails_;
  verified_tail_head_ = other.verified_tail_head_;
  last_verified_slot_ = other.last_verified_slot_;
  last_verified_off_ = other.last_verified_off_;
  last_step_was_verified_tail_ = other.last_step_was_verified_tail_;
  last_step_was_anchor8_ = other.last_step_was_anchor8_;
  last_matched_order_ = other.last_matched_order_;
  anchor8_hits_ = other.anchor8_hits_;
  shadow_id_to_piece_ = other.shadow_id_to_piece_;
  shadow_encode_fn_ = other.shadow_encode_fn_;
  if (shadow_ring_.size() == other.shadow_ring_.size() && !shadow_ring_.empty()) {
    std::memcpy(shadow_ring_.data(), other.shadow_ring_.data(),
                shadow_ring_.size() * sizeof(uint32_t));
  } else {
    shadow_ring_ = other.shadow_ring_;
  }
  if (shadow_table_.size() == other.shadow_table_.size() && !shadow_table_.empty()) {
    std::memcpy(shadow_table_.data(), other.shadow_table_.data(),
                shadow_table_.size() * sizeof(uint32_t));
  } else {
    shadow_table_ = other.shadow_table_;
  }
  shadow_len_ = other.shadow_len_;
  prompt_base_ = other.prompt_base_;
  prompt_token_offset_ = other.prompt_token_offset_;
  prompt_synced_len_ = other.prompt_synced_len_;
  last_ingest_ = other.last_ingest_;
  tables_dirty_ = other.tables_dirty_;
  table8_dirty_ = other.table8_dirty_;
  shadow_dirty_ = other.shadow_dirty_;
  anchor8_enabled_ = other.anchor8_enabled_;
  return *this;
}

void PromptLookupProposer::swap(PromptLookupProposer& other) noexcept {
  if (this == &other) return;
  using std::swap;
  swap(cfg_, other.cfg_);
  ring_.swap(other.ring_);
  tables_.swap(other.tables_);
  table8_.swap(other.table8_);
  swap(total_len_, other.total_len_);
  swap(ring_valid_floor_, other.ring_valid_floor_);
  swap(published_len_, other.published_len_);
  swap(work_ns_, other.work_ns_);
  swap(cooldown_, other.cooldown_);
  swap(consecutive_rejects_, other.consecutive_rejects_);
  swap(follow_valid_, other.follow_valid_);
  swap(follow_cont_, other.follow_cont_);
  swap(follow_e_, other.follow_e_);
  swap(verified_tails_, other.verified_tails_);
  swap(verified_tail_head_, other.verified_tail_head_);
  swap(last_verified_slot_, other.last_verified_slot_);
  swap(last_verified_off_, other.last_verified_off_);
  swap(last_step_was_verified_tail_, other.last_step_was_verified_tail_);
  swap(last_step_was_anchor8_, other.last_step_was_anchor8_);
  swap(last_matched_order_, other.last_matched_order_);
  swap(anchor8_hits_, other.anchor8_hits_);
  swap(shadow_id_to_piece_, other.shadow_id_to_piece_);
  shadow_encode_fn_.swap(other.shadow_encode_fn_);
  shadow_ring_.swap(other.shadow_ring_);
  shadow_table_.swap(other.shadow_table_);
  swap(shadow_len_, other.shadow_len_);
  shadow_raw_scratch_.swap(other.shadow_raw_scratch_);
  shadow_text_scratch_.swap(other.shadow_text_scratch_);
  shadow_tok_scratch_.swap(other.shadow_tok_scratch_);
  swap(prompt_base_, other.prompt_base_);
  swap(prompt_token_offset_, other.prompt_token_offset_);
  swap(prompt_synced_len_, other.prompt_synced_len_);
  swap(last_ingest_, other.last_ingest_);
  swap(tables_dirty_, other.tables_dirty_);
  swap(table8_dirty_, other.table8_dirty_);
  swap(shadow_dirty_, other.shadow_dirty_);
  swap(anchor8_enabled_, other.anchor8_enabled_);
}

void PromptLookupProposer::copy_runtime_hooks_from(const PromptLookupProposer& other) noexcept {
  cfg_ = other.cfg_;
  shadow_id_to_piece_ = other.shadow_id_to_piece_;
  shadow_encode_fn_ = other.shadow_encode_fn_;
  if (global_corpus_active()) {
    (void)GlobalSuffixCorpus::instance();
  }
}

void PromptLookupProposer::inherit_missing_shadow_hooks_from(
    const PromptLookupProposer& other) noexcept {
  if (shadow_id_to_piece_ == nullptr && other.shadow_id_to_piece_ != nullptr) {
    shadow_id_to_piece_ = other.shadow_id_to_piece_;
  }
  if (!shadow_encode_fn_ && other.shadow_encode_fn_) {
    shadow_encode_fn_ = other.shadow_encode_fn_;
  }
}

void PromptLookupProposer::set_config(const PromptLookupConfig& cfg) noexcept {
  cfg_ = cfg;
  anchor8_enabled_ = parse_lookup_8gram_env(true);
  if (global_corpus_active()) {
    (void)GlobalSuffixCorpus::instance();
  }
}

bool PromptLookupProposer::global_corpus_active() const noexcept {
  // Explicit kill-switch `ARCJET_GLOBAL_SUFFIX_RING=0/false/off` always disables global sharing.
  if (!parse_global_suffix_env(/*default_val=*/true)) return false;
  return cfg_.use_global_corpus || parse_global_suffix_env(/*default_val=*/false);
}

void PromptLookupProposer::publish_to_global_corpus(const uint32_t* toks, size_t n) noexcept {
  GlobalSuffixCorpus::instance().publish(toks, n);
}

void PromptLookupProposer::maybe_publish_batched(bool force_flush) noexcept {
  if (total_len_ <= published_len_) return;
  if (!force_flush && (total_len_ - published_len_) < kPublishBatchTokens) return;
  if (!global_corpus_active()) return;

  const uint64_t win_start = window_start();
  const uint64_t win = total_len_ - win_start;
  if (win <= GlobalSuffixCorpus::kNgram) {
    published_len_ = total_len_;
    return;
  }

  // Include up to kMaxExtension preceding context tokens in the ring span so backward extensions
  // across batch boundaries remain intact, while `index_from` prevents re-indexing already-published
  // lookback 4-grams. Streams in fixed 4096-token stack chunks with 64-token overlap (0 heap allocs).
  const uint64_t lookback_start =
      (published_len_ > kMaxExtension) ? (published_len_ - kMaxExtension) : 0ULL;
  uint64_t pos = std::max(win_start, lookback_start);
  uint64_t indexed_up_to = std::max(published_len_, pos);

  constexpr size_t kChunkCap = 4096u;
  uint32_t buf[kChunkCap];
  while (pos < total_len_) {
    const size_t take =
        static_cast<size_t>(std::min<uint64_t>(kChunkCap, total_len_ - pos));
    if (take <= GlobalSuffixCorpus::kNgram) break;
    for (size_t i = 0; i < take; ++i) {
      buf[i] = ring_[(pos + i) & kRingMask];
    }
    const size_t index_from =
        (indexed_up_to > pos) ? static_cast<size_t>(indexed_up_to - pos) : 0u;
    GlobalSuffixCorpus::instance().publish(buf, take, index_from);
    indexed_up_to = pos + take;
    if (pos + take >= total_len_) break;
    const size_t step = (take > kMaxExtension) ? (take - kMaxExtension) : take;
    pos += step;
  }
  published_len_ = total_len_;
}

void PromptLookupProposer::clear() noexcept {
  if (total_len_ > published_len_) {
    maybe_publish_batched(/*force_flush=*/true);
  }
  if (tables_dirty_) {
    std::fill(tables_.begin(), tables_.end(), kEmptySlot);
    tables_dirty_ = false;
  }
  if (table8_dirty_) {
    std::fill(table8_.begin(), table8_.end(), kEmptySlot);
    table8_dirty_ = false;
  }
  total_len_ = 0ULL;
  ring_valid_floor_ = 0ULL;
  published_len_ = 0ULL;
  work_ns_ = 0ULL;
  cooldown_.fill(0u);
  consecutive_rejects_.fill(0u);
  follow_valid_ = false;
  follow_cont_ = 0ULL;
  follow_e_ = 0ULL;
  for (auto& vt : verified_tails_) {
    vt.origin_len = 0ULL;
    vt.len = 0u;
    vt.valid = false;
  }
  verified_tail_head_ = 0u;
  last_verified_slot_ = -1;
  last_verified_off_ = 0u;
  last_step_was_verified_tail_ = false;
  last_step_was_anchor8_ = false;
  last_matched_order_ = 0u;
  anchor8_hits_ = 0ULL;
  anchor8_enabled_ = parse_lookup_8gram_env(true);
  shadow_len_ = 0ULL;
  if (shadow_dirty_ && !shadow_table_.empty()) {
    std::fill(shadow_table_.begin(), shadow_table_.end(), kEmptySlot);
  }
  shadow_dirty_ = false;
  reset_prompt_tracking();
}

void PromptLookupProposer::ensure_shadow_alloc() {
  if (shadow_ring_.empty()) {
    shadow_ring_.assign(kShadowRingCapacity, 0u);
    shadow_table_.assign(static_cast<size_t>(kShadowNumBuckets) * kWays, kEmptySlot);
  }
}

void PromptLookupProposer::set_shadow_piece_table(const std::vector<std::string>* id_to_piece,
                                                  ShadowEncodeFn encode_fn) {
  shadow_id_to_piece_ = id_to_piece;
  shadow_encode_fn_ =
      encode_fn ? std::make_shared<const ShadowEncodeFn>(std::move(encode_fn)) : nullptr;
}

void PromptLookupProposer::feed_shadow_span(const uint32_t* toks, size_t n) {
  if (toks == nullptr || n == 0u) return;
  ensure_shadow_alloc();
  // Guard span boundary with sentinel (~0U) when previous shadow span exists so n-grams never
  // cross unrelated shadow projections.
  if (shadow_len_ > 0ULL) {
    shadow_ring_[shadow_len_ & kShadowRingMask] = ~0U;
    ++shadow_len_;
  }
  uint64_t span_begin = shadow_len_;
  for (size_t i = 0u; i < n; ++i) {
    if (vision::is_forbidden_draft_id(toks[i])) {
      shadow_ring_[shadow_len_ & kShadowRingMask] = ~0U;
      ++shadow_len_;
      span_begin = shadow_len_;
      continue;
    }
    const uint32_t tok = (toks[i] == ~0U) ? 0u : toks[i];
    const uint64_t pos = shadow_len_;
    shadow_ring_[pos & kShadowRingMask] = tok;
    shadow_len_ = pos + 1ULL;
    if (shadow_len_ - span_begin >= 4u && (i + 1u < n) &&
        !vision::is_forbidden_draft_id(toks[i + 1u])) {
      const uint64_t m = shadow_len_ - 4u;
      const uint32_t slot_val = static_cast<uint32_t>(m);
      if (slot_val == kEmptySlot) continue;
      uint32_t gram[4];
      for (uint32_t k = 0u; k < 4u; ++k) gram[k] = shadow_ring_[(m + k) & kShadowRingMask];
      const uint32_t bucket = static_cast<uint32_t>(hash_ngram(gram, 4u) & kShadowBucketMask);
      uint32_t* slots = shadow_table_.data() + static_cast<size_t>(bucket) * kWays;
      if (slots[0] != slot_val) {
        for (uint32_t w = kWays - 1u; w > 0u; --w) slots[w] = slots[w - 1u];
        slots[0] = slot_val;
        shadow_dirty_ = true;
      }
    }
  }
}

void PromptLookupProposer::truncate_index_from(uint64_t pos) noexcept {
  if (pos >= total_len_) return;
  const uint64_t old_win_start = window_start();
  if (pos <= old_win_start) {
    // Cut lies at or before the live ring window: zero valid tokens survive.
    std::fill(tables_.begin(), tables_.end(), kEmptySlot);
    if (table8_dirty_) {
      std::fill(table8_.begin(), table8_.end(), kEmptySlot);
      table8_dirty_ = false;
    }
    total_len_ = pos;
    ring_valid_floor_ = pos;
  } else {
    for (uint32_t order_idx = 0u; order_idx < kNumOrders; ++order_idx) {
      const uint64_t n = static_cast<uint64_t>(order_idx) + kMinNgram;
      for (uint32_t b = 0u; b < kNumBuckets; ++b) {
        uint32_t* slots = bucket_ptr(order_idx, b);
        if (slots[0] == kEmptySlot) continue;
        // Fast path when the ring has not wrapped yet (`old_win_start == 0`) and even the newest
        // entry in the bucket ends before `pos`. When `old_win_start > 0`, always scan so any
        // expired slot (< old_win_start) is purged and can never resurrect.
        if (old_win_start == 0ULL) {
          const uint64_t newest = decode_slot(slots[0], total_len_, old_win_start, kRingCapacity);
          if (newest != kEmptyPos && newest + n <= pos) continue;
        }
        uint32_t keep = 0u;
        for (uint32_t r = 0u; r < kWays; ++r) {
          const uint32_t s = slots[r];
          if (s == kEmptySlot) break;
          const uint64_t m = decode_slot(s, total_len_, old_win_start, kRingCapacity);
          if (m != kEmptyPos && m >= old_win_start && m + n <= pos) slots[keep++] = s;
        }
        for (uint32_t r = keep; r < kWays; ++r) slots[r] = kEmptySlot;
      }
    }
    if (table8_dirty_ && !table8_.empty()) {
      for (uint32_t b = 0u; b < kAnchor8NumBuckets; ++b) {
        uint32_t* slots = anchor8_bucket_ptr(b);
        if (slots[0] == kEmptySlot) continue;
        if (old_win_start == 0ULL) {
          const uint64_t newest = decode_slot(slots[0], total_len_, old_win_start, kRingCapacity);
          if (newest != kEmptyPos && newest + kAnchor8Ngram <= pos) continue;
        }
        uint32_t keep = 0u;
        for (uint32_t r = 0u; r < kAnchor8Ways; ++r) {
          const uint32_t s = slots[r];
          if (s == kEmptySlot) break;
          const uint64_t m = decode_slot(s, total_len_, old_win_start, kRingCapacity);
          if (m != kEmptyPos && m >= old_win_start && m + kAnchor8Ngram <= pos) slots[keep++] = s;
        }
        for (uint32_t r = keep; r < kAnchor8Ways; ++r) slots[r] = kEmptySlot;
      }
    }
    if (total_len_ > kRingCapacity) {
      ring_valid_floor_ = std::max(ring_valid_floor_, old_win_start);
    }
    total_len_ = pos;
  }
  published_len_ = std::min(published_len_, pos);
  if (follow_valid_ && follow_cont_ + kMaxNgram > pos) follow_valid_ = false;
  for (auto& vt : verified_tails_) {
    if (vt.valid && vt.origin_len > pos) {
      vt.valid = false;
      vt.len = 0u;
      vt.origin_len = 0ULL;
    }
  }
  if (pos < prompt_base_ + prompt_synced_len_) {
    reset_prompt_tracking();
    // v2.0 S4: AgSpec shadow spans have no per-token rewind offsets; rewinding into the prompt
    // invalidates previously synthesized prompt shadows so diverged suffixes never leak stale
    // shadows from the overwritten branch.
    shadow_len_ = 0ULL;
    if (shadow_dirty_ && !shadow_table_.empty()) {
      std::fill(shadow_table_.begin(), shadow_table_.end(), kEmptySlot);
    }
    shadow_dirty_ = false;
  }
}

void PromptLookupProposer::ingest_shadow_delta(const uint32_t* tokens,
                                               size_t count,
                                               PromptIngestStats& st) {
  if (tokens == nullptr || count == 0u) return;
  if (shadow_id_to_piece_ == nullptr || !shadow_encode_fn_) return;
  ensure_shadow_alloc();

  // v2.0 S4: Keep synchronous prefill-start shadow synthesis strictly O(1)-bounded even for
  // 200K–500K cold prompts by capping to the tail <= 65,536 tokens and <= kMaxRawShadowBytes
  // (256 KiB of decoded bytes — where active edits and recent tool outputs reside).
  constexpr size_t kMaxPromptShadowTokens = 65536u;
  if (count > kMaxPromptShadowTokens) {
    tokens += (count - kMaxPromptShadowTokens);
    count = kMaxPromptShadowTokens;
  }
  const size_t pt_size = shadow_id_to_piece_->size();
  size_t tail_bytes = 0u;
  size_t start = count;
  while (start > 0u) {
    const uint32_t tid = tokens[start - 1u];
    if (!vision::is_forbidden_draft_id(tid) && tid < pt_size) {
      const size_t plen = (*shadow_id_to_piece_)[tid].size();
      if (tail_bytes > 0u && tail_bytes + plen > kMaxRawShadowBytes) break;
      tail_bytes += plen;
    }
    --start;
  }

  std::string& raw = shadow_raw_scratch_;
  std::string& projected = shadow_text_scratch_;
  std::vector<uint32_t>& shadow_toks = shadow_tok_scratch_;

  while (start < count) {
    // ADR-0010 §3: fence media placeholder runs (`<|image_pad|>` / `<|video_pad|>`) out of AgSpec
    // shadow projections so placeholders never enter shadow strings and pre/post-media spans never
    // merge across an image/video boundary.
    while (start < count && vision::is_forbidden_draft_id(tokens[start])) {
      ++start;
    }
    if (start >= count) break;
    raw.clear();
    size_t i = start;
    while (i < count) {
      const uint32_t tid = tokens[i];
      if (vision::is_forbidden_draft_id(tid)) break;
      if (tid < pt_size) {
        const std::string& piece = (*shadow_id_to_piece_)[tid];
        if (!raw.empty() && raw.size() + piece.size() > kMaxRawShadowBytes) break;
        raw.append(piece);
      }
      ++i;
    }
    start = i;
    if (raw.empty()) continue;

    synthesize_shadow_projections(
        raw, *shadow_encode_fn_, projected, shadow_toks,
        [&](const uint32_t* toks, size_t n) {
          feed_shadow_span(toks, n);
          if (global_corpus_active()) {
            GlobalSuffixCorpus::instance().publish(toks, n);
          }
          ++st.shadow_spans;
          st.shadow_tokens += n;
        });
  }
}

PromptIngestStats PromptLookupProposer::ingest_prompt_prefix_delta(const uint32_t* tokens,
                                                                  size_t count,
                                                                  bool is_code_or_tool) {
  anchor8_enabled_ = parse_lookup_8gram_env(true);
  PromptIngestStats st{};
  st.tokens_seen = count;
  if (tokens == nullptr || count == 0u) {
    last_ingest_ = st;
    return st;
  }
  const auto t0 = std::chrono::steady_clock::now();

  // Longest leading run of the new prompt that the ring already holds, starting where the
  // previously ingested prompt began. Tokens appended after that ingest (a generated answer fed
  // through feed_token / feed_tokens) are part of the same stream, so a next-turn prompt that
  // contains the answer is recognized as a pure extension.
  const uint64_t win_start = window_start();
  bool anchored = false;
  uint64_t anchor_stream_pos = 0ULL;
  uint64_t anchor_tok_off = 0ULL;
  uint64_t common = 0ULL;

  if (prompt_synced_len_ > 0ULL && prompt_base_ <= total_len_) {
    if (prompt_base_ >= win_start && prompt_token_offset_ < count) {
      anchored = true;
      anchor_stream_pos = prompt_base_;
      anchor_tok_off = prompt_token_offset_;
      const uint64_t avail = total_len_ - anchor_stream_pos;
      const uint64_t check_len = std::min<uint64_t>(avail, count - anchor_tok_off);
      while (common < check_len &&
             ring_[(anchor_stream_pos + common) & kRingMask] == tokens[anchor_tok_off + common]) {
        ++common;
      }
    } else if (prompt_base_ < win_start) {
      // Prompt anchor rolled past window_start() (e.g., feed_token advanced the ring).
      // Stay anchored only if the entire live ring window matches the shifted prompt offset;
      // otherwise treat the rolled-out prompt as unanchored without truncating the valid ring.
      const uint64_t advance = win_start - prompt_base_;
      const uint64_t shifted_off = prompt_token_offset_ + advance;
      const uint64_t avail = total_len_ - win_start;
      if (avail > 0ULL && shifted_off < count && (count - shifted_off) >= avail) {
        uint64_t matched = 0ULL;
        while (matched < avail &&
               ring_[(win_start + matched) & kRingMask] == tokens[shifted_off + matched]) {
          ++matched;
        }
        if (matched == avail) {
          anchored = true;
          anchor_stream_pos = win_start;
          anchor_tok_off = shifted_off;
          common = avail;
        }
      }
    }
  }
  st.tokens_verified = common;

  size_t from = 0u;
  if (anchored) {
    const uint64_t keep_end = anchor_stream_pos + common;
    if (total_len_ > keep_end) {
      st.rewound = true;
      st.rewind_tokens = total_len_ - keep_end;
      truncate_index_from(keep_end);
    }
    from = static_cast<size_t>(anchor_tok_off + common);
  }

  if (count - from > kRingCapacity) {
    const uint64_t skip = (count - from) - kRingCapacity;
    total_len_ += skip;  // positions that would fall straight out of the ring window
    ring_valid_floor_ = std::max(ring_valid_floor_, total_len_);
    from += skip;
  }
  for (size_t i = from; i < count; ++i) {
    feed_token_unchecked(tokens[i]);
  }
  st.tokens_indexed = count - from;

  const uint64_t span_len = anchored ? (count - anchor_tok_off) : (count - from);
  const uint64_t synced = std::min<uint64_t>(span_len, total_len_ - window_start());
  prompt_base_ = total_len_ - synced;
  prompt_token_offset_ = count - synced;
  prompt_synced_len_ = synced;

  if (cfg_.agspec_shadow && parse_agspec_suffix_env(true) && is_code_or_tool) {
    ingest_shadow_delta(tokens + from, count - from, st);
  }

  maybe_publish_batched(/*force_flush=*/false);
  const auto t1 = std::chrono::steady_clock::now();
  work_ns_ += static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  last_ingest_ = st;
  return st;
}

void PromptLookupProposer::ingest_prompt(const uint32_t* tokens, size_t count, bool is_code_or_tool) {
  (void)ingest_prompt_prefix_delta(tokens, count, is_code_or_tool);
}

WorkspaceShadowStats PromptLookupProposer::add_workspace_document_with_shadows(
    std::string_view raw_text,
    const ShadowEncodeFn& encode_fn,
    bool publish_global) {
  WorkspaceShadowStats st{};
  if (raw_text.empty()) return st;
  const ShadowEncodeFn* eff_encode =
      encode_fn ? &encode_fn : (shadow_encode_fn_ ? shadow_encode_fn_.get() : nullptr);
  if (eff_encode == nullptr || !(*eff_encode)) return st;

  const auto t0 = std::chrono::steady_clock::now();
  anchor8_enabled_ = parse_lookup_8gram_env(true);
  const bool emit_shadows = cfg_.agspec_shadow && parse_agspec_suffix_env(true);
  if (emit_shadows) {
    ensure_shadow_alloc();
  }
  // Decouple workspace tokens from any prior prompt prefix-delta anchor so a subsequent
  // `ingest_prompt_prefix_delta` never rewinds/truncates indexed workspace tokens.
  reset_prompt_tracking();

  st = ingest_workspace_document_chunks(
      raw_text, *eff_encode, emit_shadows, shadow_text_scratch_, shadow_tok_scratch_,
      [&](const uint32_t* toks, size_t n) {
        size_t start = 0u;
        if (n > kRingCapacity) {
          start = n - kRingCapacity;
          total_len_ += static_cast<uint64_t>(start);
          ring_valid_floor_ = std::max(ring_valid_floor_, total_len_);
        }
        for (size_t i = start; i < n; ++i) {
          feed_token_unchecked(toks[i]);
        }
        // Advance `published_len_` unconditionally past this workspace span so a subsequent
        // `maybe_publish_batched` neither double-publishes (`publish_global == true`) nor leaks a
        // private workspace span (`publish_global == false`) into `GlobalSuffixCorpus`.
        published_len_ = total_len_;
        if (publish_global) {
          GlobalSuffixCorpus::instance().publish(toks, n);
        }
      },
      [&](const uint32_t* toks, size_t n) {
        feed_shadow_span(toks, n);
        if (publish_global) {
          GlobalSuffixCorpus::instance().publish(toks, n);
        }
      });

  const auto t1 = std::chrono::steady_clock::now();
  work_ns_ += static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  return st;
}

WorkspaceShadowStats add_workspace_document_with_shadows(
    std::string_view raw_text,
    const PromptLookupProposer::ShadowEncodeFn& encode_fn,
    const std::function<void(const uint32_t*, size_t)>& sink) {
  if (raw_text.empty() || !encode_fn) return WorkspaceShadowStats{};

  const bool emit_shadows = parse_agspec_suffix_env(true);
  auto emit_span = [&](const uint32_t* toks, size_t n) {
    if (toks == nullptr || n == 0u) return;
    if (sink) {
      sink(toks, n);
    } else {
      GlobalSuffixCorpus::instance().publish(toks, n);
    }
  };

  std::string projected;
  std::vector<uint32_t> tok_buf;
  return ingest_workspace_document_chunks(raw_text, encode_fn, emit_shadows, projected, tok_buf,
                                          emit_span, emit_span);
}

uint32_t PromptLookupProposer::query_shadow_candidates(
    const uint32_t* query4,
    const uint32_t* local_tail,
    uint32_t local_tail_len,
    uint32_t max_extension,
    uint32_t max_out_toks,
    GlobalSuffixCorpus::MatchCandidate (&out_cands)[kWays]) const noexcept {
  if (shadow_ring_.empty() || shadow_len_ <= 4u || query4 == nullptr || max_out_toks == 0u) {
    return 0u;
  }
  if (local_tail == nullptr) local_tail_len = 0u;
  const uint32_t preview_cap = std::min<uint32_t>(max_out_toks, 32u);
  const uint32_t bucket = static_cast<uint32_t>(hash_ngram(query4, 4u) & kShadowBucketMask);
  const uint32_t* slots = shadow_table_.data() + static_cast<size_t>(bucket) * kWays;
  const uint64_t win_start =
      (shadow_len_ > kShadowRingCapacity) ? (shadow_len_ - kShadowRingCapacity) : 0ULL;

  uint32_t found = 0u;
  for (uint32_t w = 0u; w < kWays; ++w) {
    const uint32_t slot = slots[w];
    if (slot == kEmptySlot) continue;
    uint64_t m = 0ULL;
    if (shadow_len_ <= 0xFFFFFFFFULL) {
      m = static_cast<uint64_t>(slot);
      if (m < win_start || m + 4u >= shadow_len_) continue;
    } else {
      const uint32_t delta = static_cast<uint32_t>(shadow_len_) - slot;
      if (delta <= 4u || delta > kShadowRingCapacity) continue;
      m = shadow_len_ - static_cast<uint64_t>(delta);
      if (m < win_start) continue;
    }
    bool exact = true;
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t rt = shadow_ring_[(m + i) & kShadowRingMask];
      if (rt == ~0U || rt != query4[i]) {
        exact = false;
        break;
      }
    }
    if (!exact) continue;

    const uint64_t cont_start = m + 4u;
    uint32_t avail = 0u;
    GlobalSuffixCorpus::MatchCandidate cand{};
    while (avail < preview_cap && (cont_start + avail) < shadow_len_) {
      const uint32_t ct = shadow_ring_[(cont_start + avail) & kShadowRingMask];
      if (ct == ~0U) break;
      cand.preview[avail] = ct;
      ++avail;
    }
    if (avail == 0u) continue;

    uint32_t strict = 4u;
    uint32_t tol = 4u;
    bool skipped = false;
    bool in_strict = true;
    for (uint32_t k = 4u; k < max_extension; ++k) {
      if (m + 3u < k) break;
      const uint64_t pc = m + 3u - k;
      if (pc < win_start) break;
      const uint32_t ctok = shadow_ring_[pc & kShadowRingMask];
      if (ctok == ~0U || k > local_tail_len) break;
      const uint32_t qtok = local_tail[local_tail_len - k];
      if (ctok == qtok) {
        ++tol;
        if (in_strict) ++strict;
      } else if (!skipped) {
        skipped = true;
        in_strict = false;
      } else {
        break;
      }
    }

    cand.strict_ext = strict;
    cand.tol_ext = tol;
    cand.avail = avail;
    cand.preview_len = avail;
    cand.first_tok = cand.preview[0];
    cand.second_tok = (avail >= 2u) ? cand.preview[1] : ~0U;
    cand.recency = m;
    out_cands[found++] = cand;
  }
  return found;
}

uint32_t PromptLookupProposer::query_shadow_prefix(const uint32_t* prefix,
                                                   size_t prefix_len,
                                                   uint32_t max_draft,
                                                   uint32_t* out_tokens,
                                                   uint32_t* match_len_out) const noexcept {
  if (match_len_out) *match_len_out = 0u;
  if (shadow_ring_.empty() || shadow_len_ <= 4u || prefix == nullptr || prefix_len < 4u ||
      out_tokens == nullptr || max_draft == 0u) {
    return 0u;
  }
  const uint32_t min_match = cfg_.clamped_min_ngram();
  const uint64_t win_start =
      (shadow_len_ > kShadowRingCapacity) ? (shadow_len_ - kShadowRingCapacity) : 0ULL;

  // Try n = 4 exact bucket lookup at the prefix tail.
  const uint32_t* gram = prefix + (prefix_len - 4u);
  const uint32_t bucket = static_cast<uint32_t>(hash_ngram(gram, 4u) & kShadowBucketMask);
  const uint32_t* slots = shadow_table_.data() + static_cast<size_t>(bucket) * kWays;

  uint32_t best_ext = 0u;
  uint32_t best_take = 0u;
  uint64_t best_m = 0ULL;
  for (uint32_t w = 0u; w < kWays; ++w) {
    const uint32_t slot = slots[w];
    if (slot == kEmptySlot) continue;
    uint64_t m = 0ULL;
    if (shadow_len_ <= 0xFFFFFFFFULL) {
      m = static_cast<uint64_t>(slot);
      if (m < win_start || m + 4u >= shadow_len_) continue;
    } else {
      const uint32_t delta = static_cast<uint32_t>(shadow_len_) - slot;
      if (delta <= 4u || delta > kShadowRingCapacity) continue;
      m = shadow_len_ - static_cast<uint64_t>(delta);
      if (m < win_start) continue;
    }
    bool exact = true;
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t rt = shadow_ring_[(m + i) & kShadowRingMask];
      if (rt == ~0U || rt != gram[i]) {
        exact = false;
        break;
      }
    }
    if (!exact) continue;
    uint32_t ext = 4u;
    const size_t max_back = std::min<size_t>(prefix_len, kMaxExtension);
    for (size_t k = 4u; k < max_back; ++k) {
      if (m + 3u < k) break;
      const uint64_t pc = m + 3u - k;
      if (pc < win_start) break;
      const uint32_t rt = shadow_ring_[pc & kShadowRingMask];
      if (rt == ~0U || rt != prefix[prefix_len - 1u - k]) break;
      ++ext;
    }
    if (ext < min_match) continue;
    const uint64_t cont = m + 4u;
    uint32_t take = 0u;
    while (take < max_draft && (cont + take) < shadow_len_) {
      const uint32_t ct = shadow_ring_[(cont + take) & kShadowRingMask];
      if (ct == ~0U) break;
      ++take;
    }
    if (take == 0u) continue;
    if (ext > best_ext || (ext == best_ext && (take > best_take || m > best_m))) {
      best_ext = ext;
      best_take = take;
      best_m = m;
    }
  }
  if (best_take == 0u) return 0u;
  const uint64_t cont = best_m + 4u;
  for (uint32_t j = 0u; j < best_take; ++j) {
    out_tokens[j] = shadow_ring_[(cont + j) & kShadowRingMask];
  }
  if (match_len_out) *match_len_out = best_ext;
  return best_take;
}

namespace {

/// V05 (ADR-0010 section 3): a draft is a contiguous continuation of the matched context, so the
/// first media placeholder id ends it. Returns how many leading tokens may be proposed.
inline uint32_t clip_placeholder_draft(const uint32_t* toks, uint32_t n) noexcept {
  if (toks == nullptr) return 0u;
  for (uint32_t i = 0u; i < n; ++i) {
    if (arcjet::vision::is_forbidden_draft_id(toks[i])) return i;
  }
  return n;
}

}  // namespace

uint32_t PromptLookupProposer::propose_prefix_impl(const uint32_t* prefix,
                                       size_t prefix_len,
                                       uint32_t* out_tokens,
                                       uint32_t* match_len_out,
                                       uint32_t max_draft) noexcept {
  if (match_len_out) *match_len_out = 0u;
  if (!cfg_.enabled || prefix == nullptr || prefix_len < 4u || out_tokens == nullptr ||
      max_draft == 0u) {
    return 0u;
  }
  anchor8_enabled_ = parse_lookup_8gram_env(true);
  const uint32_t cap = std::min(max_draft, cfg_.max_draft_len);
  uint32_t best_len = 0u;
  uint32_t best_ext = 0u;
  std::array<uint32_t, 64> tmp{};
  const uint32_t probe_cap = std::min<uint32_t>(cap, static_cast<uint32_t>(tmp.size()));

  // 0. v2.1 SPEC-4A: Probe 8-gram long-context anchor table ahead of 4-gram bucket when
  // `prefix_len >= 8` so common 4-gram indentation collisions never hide an 8-token file anchor.
  if (anchor8_probe_active() && prefix_len >= kAnchor8Ngram) {
    const uint32_t* gram8 = prefix + (prefix_len - kAnchor8Ngram);
    bool query8_forbidden = false;
    for (uint32_t i = 0u; i < kAnchor8Ngram; ++i) {
      if (vision::is_forbidden_draft_id(gram8[i])) {
        query8_forbidden = true;
        break;
      }
    }
    if (!query8_forbidden) {
      const uint32_t bucket8 = static_cast<uint32_t>(hash_ngram8(gram8) & kAnchor8BucketMask);
      const uint32_t* slots8 = anchor8_bucket_ptr(bucket8);
      const uint64_t win_start = window_start();
      for (uint32_t w = 0u; w < kAnchor8Ways; ++w) {
        const uint64_t m = decode_slot(slots8[w], total_len_, win_start, kRingCapacity);
        if (m == kEmptyPos || m + kAnchor8Ngram >= total_len_) continue;
        bool exact = true;
        for (uint32_t i = 0u; i < kAnchor8Ngram; ++i) {
          if (ring_[(m + i) & kRingMask] != gram8[i]) {
            exact = false;
            break;
          }
        }
        if (!exact) continue;
        uint32_t ext = kAnchor8Ngram;
        const size_t max_back = std::min<size_t>(prefix_len, kMaxExtension);
        for (size_t k = kAnchor8Ngram; k < max_back; ++k) {
          if (m + kAnchor8Ngram - 1u < k || m + kAnchor8Ngram - 1u - k < win_start) break;
          const uint32_t pt = prefix[prefix_len - 1u - k];
          if (vision::is_forbidden_draft_id(pt) ||
              ring_[(m + kAnchor8Ngram - 1u - k) & kRingMask] != pt) {
            break;
          }
          ++ext;
        }
        const uint32_t raw_take = static_cast<uint32_t>(
            std::min<uint64_t>(total_len_ - (m + kAnchor8Ngram), probe_cap));
        uint32_t take = 0u;
        while (take < raw_take &&
               !vision::is_forbidden_draft_id(ring_[(m + kAnchor8Ngram + take) & kRingMask])) {
          ++take;
        }
        if (take > 0u && (ext > best_ext || (ext == best_ext && take >= best_len))) {
          best_ext = ext;
          best_len = take;
          for (uint32_t j = 0u; j < take; ++j) {
            out_tokens[j] = ring_[(m + kAnchor8Ngram + j) & kRingMask];
          }
        }
      }
    }
  }

  // 1. Query primary local ring (`tables_` n=4 bucket)
  if (total_len_ >= 4u) {
    const uint32_t* gram = prefix + (prefix_len - 4u);
    const bool query_has_forbidden =
        vision::is_forbidden_draft_id(gram[0]) || vision::is_forbidden_draft_id(gram[1]) ||
        vision::is_forbidden_draft_id(gram[2]) || vision::is_forbidden_draft_id(gram[3]);
    if (!query_has_forbidden) {
      const uint32_t bucket = static_cast<uint32_t>(hash_ngram(gram, 4u) & kBucketMask);
      const uint32_t* slots = bucket_ptr(4u - kMinNgram, bucket);
      const uint64_t win_start = window_start();
      for (uint32_t w = 0u; w < kWays; ++w) {
        const uint64_t m = decode_slot(slots[w], total_len_, win_start, kRingCapacity);
        if (m == kEmptyPos || m + 4u >= total_len_) continue;
        bool exact = true;
        for (uint32_t i = 0u; i < 4u; ++i) {
          if (ring_[(m + i) & kRingMask] != gram[i]) {
            exact = false;
            break;
          }
        }
        if (!exact) continue;
        uint32_t ext = 4u;
        const size_t max_back = std::min<size_t>(prefix_len, kMaxExtension);
        for (size_t k = 4u; k < max_back; ++k) {
          if (m + 3u < k || m + 3u - k < win_start) break;
          const uint32_t pt = prefix[prefix_len - 1u - k];
          if (vision::is_forbidden_draft_id(pt) || ring_[(m + 3u - k) & kRingMask] != pt) break;
          ++ext;
        }
        const uint32_t raw_take = static_cast<uint32_t>(
            std::min<uint64_t>(total_len_ - (m + 4u), probe_cap));
        uint32_t take = 0u;
        while (take < raw_take &&
               !vision::is_forbidden_draft_id(ring_[(m + 4u + take) & kRingMask])) {
          ++take;
        }
        if (take > 0u && ext >= best_ext) {
          best_ext = ext;
          best_len = take;
          for (uint32_t j = 0u; j < take; ++j) out_tokens[j] = ring_[(m + 4u + j) & kRingMask];
        }
      }
    }
  }

  // 2. Query AgSpec dual JSON/diff shadow ring
  uint32_t sh_ext = 0u;
  const uint32_t sh_len = query_shadow_prefix(prefix, prefix_len, probe_cap, tmp.data(), &sh_ext);
  if (sh_len > 0u && (sh_ext > best_ext || (sh_ext == best_ext && sh_len > best_len))) {
    best_ext = sh_ext;
    best_len = sh_len;
    for (uint32_t j = 0u; j < sh_len; ++j) out_tokens[j] = tmp[j];
  }

  // 3. Query GlobalSuffixCorpus if enabled
  if (global_corpus_active()) {
    uint32_t g_ext = 0u;
    const uint32_t g_len = GlobalSuffixCorpus::instance().query_prefix(
        prefix, prefix_len, probe_cap, tmp.data(), &g_ext);
    if (g_len > 0u && (g_ext > best_ext || (g_ext == best_ext && g_len > best_len))) {
      best_ext = g_ext;
      best_len = g_len;
      for (uint32_t j = 0u; j < g_len; ++j) out_tokens[j] = tmp[j];
    }
  }

  if (match_len_out) *match_len_out = best_ext;
  return best_len;
}

bool PromptLookupProposer::save_global_corpus(const std::string& path) const {
  if (is_unsafe_corpus_path(path)) return false;
  // Keep file <= 8 MiB: primary (GlobalSuffixCorpus + unpublished local tail) + shadow bounded cleanly.
  constexpr uint64_t kMaxTokensEach = 900000ULL;
  std::vector<uint32_t> primary;
  GlobalSuffixCorpus::instance().snapshot(primary, static_cast<size_t>(kMaxTokensEach));
  if (total_len_ > published_len_ && primary.size() < kMaxTokensEach) {
    const uint64_t unpub = std::min<uint64_t>({total_len_ - published_len_, kRingCapacity,
                                               kMaxTokensEach - primary.size()});
    if (unpub > 0u) {
      if (!primary.empty() && primary.size() + 1u < kMaxTokensEach) {
        primary.push_back(GlobalSuffixCorpus::kBoundaryToken);
      }
      const uint64_t take = std::min<uint64_t>(unpub, kMaxTokensEach - primary.size());
      const uint64_t p_start = total_len_ - take;
      for (uint64_t i = 0u; i < take; ++i) {
        primary.push_back(ring_[(p_start + i) & kRingMask]);
      }
    }
  }

  std::vector<uint32_t> shadow;
  if (!shadow_ring_.empty() && shadow_len_ > 0ULL) {
    const uint64_t s_avail = std::min<uint64_t>({shadow_len_, kShadowRingCapacity, kMaxTokensEach});
    shadow.resize(static_cast<size_t>(s_avail));
    const uint64_t s_start = shadow_len_ - s_avail;
    for (uint64_t i = 0u; i < s_avail; ++i) {
      shadow[static_cast<size_t>(i)] = shadow_ring_[(s_start + i) & kShadowRingMask];
    }
  }
  return atomic_write_corpus_file(path, primary, shadow);
}

bool PromptLookupProposer::load_global_corpus(const std::string& path) {
  if (is_unsafe_corpus_path(path)) return false;
  std::vector<uint32_t> primary, shadow;
  if (!read_corpus_file(path, primary, shadow)) return false;

  // Populate shared GlobalSuffixCorpus::instance() so all subsequent requests/proposers hit it.
  GlobalSuffixCorpus& global = GlobalSuffixCorpus::instance();
  global.clear();
  auto publish_global_spans = [&](const std::vector<uint32_t>& seq) {
    size_t i = 0u;
    while (i < seq.size()) {
      if (seq[i] == GlobalSuffixCorpus::kBoundaryToken) {
        ++i;
        continue;
      }
      size_t j = i;
      while (j < seq.size() && seq[j] != GlobalSuffixCorpus::kBoundaryToken) ++j;
      if (j - i > GlobalSuffixCorpus::kNgram) {
        global.publish(seq.data() + i, j - i);
      }
      i = j;
    }
  };
  publish_global_spans(primary);
  publish_global_spans(shadow);

  // Also restore into this proposer's local/shadow ring for single-proposer isolated mode.
  clear();
  for (size_t i = 0u; i < primary.size();) {
    if (primary[i] == ~0U) {
      ++i;
      continue;
    }
    size_t j = i;
    while (j < primary.size() && primary[j] != ~0U) ++j;
    if (j > i) feed_tokens(primary.data() + i, j - i);
    i = j;
  }
  if (!shadow.empty()) {
    size_t i = 0u;
    while (i < shadow.size()) {
      if (shadow[i] == ~0U) {
        ++i;
        continue;
      }
      size_t j = i;
      while (j < shadow.size() && shadow[j] != ~0U) ++j;
      if (j > i) feed_shadow_span(shadow.data() + i, j - i);
      i = j;
    }
  }
  return true;
}

void PromptLookupProposer::record_verified_tail(const uint32_t* verified_tokens,
                                                uint32_t count) noexcept {
  if (verified_tokens == nullptr || count < 2u) return;
  const uint32_t len = std::min<uint32_t>(count, kVerifiedTailCapacity);
  VerifiedTailEntry& dst = verified_tails_[verified_tail_head_];
  for (uint32_t i = 0u; i < len; ++i) {
    dst.toks[i] = verified_tokens[i];
  }
  dst.origin_len = total_len_;
  dst.len = len;
  dst.valid = true;
  verified_tail_head_ = (verified_tail_head_ + 1u) % kMaxVerifiedEntries;
}

uint32_t PromptLookupProposer::try_propose_verified_tail(uint32_t cur_token,
                                                         uint32_t min_avail,
                                                         uint32_t max_out,
                                                         uint32_t* out_tokens,
                                                         uint32_t* ext_out) noexcept {
  const uint64_t win_start = window_start();
  for (uint32_t age = 0u; age < kMaxVerifiedEntries; ++age) {
    const uint32_t idx =
        (verified_tail_head_ + kMaxVerifiedEntries - 1u - age) % kMaxVerifiedEntries;
    const VerifiedTailEntry& e = verified_tails_[idx];
    if (!e.valid || e.len < 2u || total_len_ < e.origin_len) continue;

    const uint64_t delta_off = total_len_ - e.origin_len;
    if (delta_off + 1ULL >= static_cast<uint64_t>(e.len)) continue;
    const uint32_t off = static_cast<uint32_t>(delta_off);
    if (e.toks[off] != cur_token) continue;
    const uint32_t avail = e.len - 1u - off;
    if (avail < min_avail) continue;
    if (off > 0u) {
      if ((total_len_ - static_cast<uint64_t>(off)) < win_start) {
        continue;
      }
      bool prefix_ok = true;
      for (uint32_t k = 1u; k <= off; ++k) {
        if (ring_[(total_len_ - k) & kRingMask] != e.toks[off - k]) {
          prefix_ok = false;
          break;
        }
      }
      if (!prefix_ok) continue;
    }

    const uint32_t got = std::min<uint32_t>(avail, max_out);
    for (uint32_t j = 0u; j < got; ++j) {
      out_tokens[j] = e.toks[off + 1u + j];
    }
    if (ext_out) {
      // Position-anchored target-verified Ouroboros tokens carry full target-model verification
      // evidence, unlocking the wide ladder rung corresponding to `avail`.
      *ext_out = std::min<uint32_t>(kMaxExtension, std::max<uint32_t>(off + 1u, avail));
    }
    last_verified_slot_ = static_cast<int32_t>(idx);
    last_verified_off_ = off;
    last_step_was_verified_tail_ = true;
    return got;
  }
  return 0u;
}

void PromptLookupProposer::feed_token_unchecked(uint32_t token) noexcept {
  const uint64_t pos = total_len_;
  ring_[pos & kRingMask] = token;
  total_len_ = pos + 1ULL;
  // ADR-0010 §3: never index any n-gram containing a media placeholder id (prevents 2K-token
  // image runs from polluting buckets or evicting real text n-grams).
  if (vision::is_forbidden_draft_id(token)) return;

  const uint64_t win_start = window_start();
  const uint64_t avail_win = total_len_ - win_start;
  const uint32_t max_check =
      static_cast<uint32_t>(std::min<uint64_t>(avail_win, anchor8_enabled_ ? kAnchor8Ngram : kMaxNgram));
  if (max_check < kMinNgram) return;

  // Single backward scan up to 8 tokens loads the clean suffix once for n = 2, 3, 4, and 8.
  uint32_t tail_buf[kAnchor8Ngram];
  tail_buf[kAnchor8Ngram - 1u] = token;
  uint32_t clean_len = 1u;
  for (uint32_t back = 1u; back < max_check; ++back) {
    const uint32_t t_prev = ring_[(pos - back) & kRingMask];
    if (vision::is_forbidden_draft_id(t_prev)) break;
    tail_buf[kAnchor8Ngram - 1u - back] = t_prev;
    ++clean_len;
  }

  for (uint32_t n = kMinNgram; n <= kMaxNgram && n <= clean_len; ++n) {
    const uint64_t start_pos = total_len_ - static_cast<uint64_t>(n);
    const uint32_t slot_val = static_cast<uint32_t>(start_pos);
    if (slot_val == kEmptySlot) continue;
    const uint32_t* gram = tail_buf + (kAnchor8Ngram - n);
    const uint32_t bucket = static_cast<uint32_t>(hash_ngram(gram, n) & kBucketMask);
    uint32_t* slots = bucket_ptr(n - kMinNgram, bucket);
    if (slots[0] != slot_val) {
      uint32_t evict_way = kWays;
      if (slots[kWays - 1u] == kEmptySlot) {
        for (uint32_t w = 0u; w < kWays; ++w) {
          if (slots[w] == kEmptySlot) {
            evict_way = w;
            break;
          }
        }
      } else {
        uint32_t same_count = 0u;
        uint32_t oldest_same = kWays - 1u;
        for (uint32_t w = 0u; w < kWays; ++w) {
          const uint64_t m = decode_slot(slots[w], total_len_, win_start, kRingCapacity);
          if (m == kEmptyPos) {
            evict_way = w;
            break;
          }
          if (ring_[m & kRingMask] == gram[0]) {
            bool match = true;
            for (uint32_t i = 1u; i < n; ++i) {
              if (ring_[(m + i) & kRingMask] != gram[i]) {
                match = false;
                break;
              }
            }
            if (match) {
              ++same_count;
              oldest_same = w;
            }
          }
        }
        if (evict_way == kWays) {
          evict_way = (same_count >= 5u && same_count < kWays) ? oldest_same : (kWays - 1u);
        }
      }
      for (uint32_t w = evict_way; w > 0u; --w) {
        slots[w] = slots[w - 1u];
      }
      slots[0] = slot_val;
      tables_dirty_ = true;
    }
  }

  // v2.1 SPEC-4A: O(1) insert into 32K x 4-way MRU 8-gram anchor table (`512 KiB`).
  if (anchor8_enabled_ && clean_len >= kAnchor8Ngram && !table8_.empty()) {
    const uint64_t start_pos8 = total_len_ - static_cast<uint64_t>(kAnchor8Ngram);
    const uint32_t slot_val8 = static_cast<uint32_t>(start_pos8);
    if (slot_val8 != kEmptySlot) {
      const uint32_t bucket8 = static_cast<uint32_t>(hash_ngram8(tail_buf) & kAnchor8BucketMask);
      uint32_t* slots8 = anchor8_bucket_ptr(bucket8);
      if (slots8[0] != slot_val8) {
        uint32_t evict_way = kAnchor8Ways;
        if (slots8[kAnchor8Ways - 1u] == kEmptySlot) {
          for (uint32_t w = 0u; w < kAnchor8Ways; ++w) {
            if (slots8[w] == kEmptySlot) {
              evict_way = w;
              break;
            }
          }
        } else {
          uint32_t same_count = 0u;
          uint32_t oldest_same = kAnchor8Ways - 1u;
          for (uint32_t w = 0u; w < kAnchor8Ways; ++w) {
            const uint64_t m = decode_slot(slots8[w], total_len_, win_start, kRingCapacity);
            if (m == kEmptyPos) {
              evict_way = w;
              break;
            }
            if (ring_[m & kRingMask] == tail_buf[0]) {
              bool match = true;
              for (uint32_t i = 1u; i < kAnchor8Ngram; ++i) {
                if (ring_[(m + i) & kRingMask] != tail_buf[i]) {
                  match = false;
                  break;
                }
              }
              if (match) {
                ++same_count;
                oldest_same = w;
              }
            }
          }
          if (evict_way == kAnchor8Ways) {
            evict_way =
                (same_count >= 3u && same_count < kAnchor8Ways) ? oldest_same : (kAnchor8Ways - 1u);
          }
        }
        for (uint32_t w = evict_way; w > 0u; --w) {
          slots8[w] = slots8[w - 1u];
        }
        slots8[0] = slot_val8;
        table8_dirty_ = true;
      }
    }
  }
}

void PromptLookupProposer::feed_token(uint32_t token) noexcept {
  const auto t0 = std::chrono::steady_clock::now();
  anchor8_enabled_ = parse_lookup_8gram_env(true);
  feed_token_unchecked(token);
  maybe_publish_batched(/*force_flush=*/false);
  const auto t1 = std::chrono::steady_clock::now();
  work_ns_ += static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
}

void PromptLookupProposer::feed_tokens(const uint32_t* tokens, size_t count) noexcept {
  if (!tokens || count == 0u) return;
  const auto t0 = std::chrono::steady_clock::now();
  anchor8_enabled_ = parse_lookup_8gram_env(true);
  size_t start = 0u;
  if (count > kRingCapacity) {
    start = count - kRingCapacity;
    total_len_ += static_cast<uint64_t>(start);
    ring_valid_floor_ = std::max(ring_valid_floor_, total_len_);
    // The ring just rolled past the tracked prompt region: nothing of it can be verified anymore.
    reset_prompt_tracking();
  }
  for (size_t i = start; i < count; ++i) {
    feed_token_unchecked(tokens[i]);
  }
  maybe_publish_batched(/*force_flush=*/false);
  const auto t1 = std::chrono::steady_clock::now();
  work_ns_ += static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
}

void PromptLookupProposer::sync_to_history(const uint32_t* history, size_t len) noexcept {
  if (!history || len == 0u) {
    if (total_len_ > 0ULL) clear();
    return;
  }
  const uint64_t target_len = static_cast<uint64_t>(len);
  if (target_len == total_len_) {
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  anchor8_enabled_ = parse_lookup_8gram_env(true);
  if (target_len < total_len_) {
    cooldown_.fill(0u);
    consecutive_rejects_.fill(0u);
    follow_valid_ = false;
    follow_cont_ = 0ULL;
    follow_e_ = 0ULL;
    for (auto& vt : verified_tails_) {
      vt.origin_len = 0ULL;
      vt.len = 0u;
      vt.valid = false;
    }
    verified_tail_head_ = 0u;
    last_verified_slot_ = -1;
    last_verified_off_ = 0u;
    last_step_was_verified_tail_ = false;
    last_step_was_anchor8_ = false;
    last_matched_order_ = 0u;

    // v17 Ticket 03 (C1): a rollback only drops the tail, so keep the index and cut it back
    // instead of wiping every table and re-feeding up to 524,288 tokens. The retained window is
    // confirmed against `history` with a bounded sequential compare; if it no longer matches
    // (an edited prefix, or a rewind past the ring window) the full rebuild below still runs.
    const uint64_t keep_from = window_start();
    bool retained_matches = target_len >= keep_from;
    for (uint64_t i = keep_from; retained_matches && i < target_len; ++i) {
      if (ring_[i & kRingMask] != history[i]) retained_matches = false;
    }
    if (retained_matches) {
      truncate_index_from(target_len);
    } else {
      std::fill(tables_.begin(), tables_.end(), kEmptySlot);
      if (!table8_.empty()) {
        std::fill(table8_.begin(), table8_.end(), kEmptySlot);
        table8_dirty_ = false;
      }
      published_len_ = std::min(published_len_, target_len);
      const size_t start = (len > kRingCapacity) ? (len - kRingCapacity) : 0u;
      total_len_ = static_cast<uint64_t>(start);
      ring_valid_floor_ = static_cast<uint64_t>(start);
      reset_prompt_tracking();
      for (size_t i = start; i < len; ++i) {
        feed_token_unchecked(history[i]);
      }
    }
  } else {
    const uint64_t delta = target_len - total_len_;
    size_t start = static_cast<size_t>(total_len_);
    if (delta > kRingCapacity) {
      start = len - kRingCapacity;
      total_len_ = static_cast<uint64_t>(start);
      ring_valid_floor_ = std::max(ring_valid_floor_, total_len_);
      reset_prompt_tracking();
    }
    for (size_t i = start; i < len; ++i) {
      feed_token_unchecked(history[i]);
    }
    maybe_publish_batched(/*force_flush=*/false);
  }
  const auto t1 = std::chrono::steady_clock::now();
  work_ns_ += static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
}

uint32_t PromptLookupProposer::propose_impl(uint32_t cur_token,
                                       uint32_t max_draft,
                                       uint32_t* out_tokens,
                                       uint32_t* matched_n_out) noexcept {
  if (matched_n_out) *matched_n_out = 0u;
  last_matched_order_ = 0u;
  last_step_was_anchor8_ = false;
  if (!cfg_.enabled || max_draft == 0u || !out_tokens) {
    return 0u;
  }

  const auto t0 = std::chrono::steady_clock::now();
  anchor8_enabled_ = parse_lookup_8gram_env(true);
  last_verified_slot_ = -1;
  last_verified_off_ = 0u;
  last_step_was_verified_tail_ = false;
  const uint32_t min_n = cfg_.clamped_min_ngram();
  const uint32_t max_n = cfg_.clamped_max_ngram();
  const uint32_t min_draft = std::min(cfg_.clamped_min_draft(), max_draft);

  // 1. Check Ouroboros verified-tail cache first.
  if (const uint32_t vt_got =
          try_propose_verified_tail(cur_token, min_draft, max_draft, out_tokens, nullptr);
      vt_got > 0u) {
    const auto t1 = std::chrono::steady_clock::now();
    work_ns_ += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    last_matched_order_ = max_n;
    if (matched_n_out) *matched_n_out = max_n;
    return vt_got;
  }

  const uint64_t win_start = window_start();
  const uint64_t e = total_len_;
  auto at = [&](uint64_t i) noexcept -> uint32_t {
    return (i < total_len_) ? ring_[i & kRingMask] : cur_token;
  };

  struct NarrowCand {
    bool is_local = true;
    uint8_t source = 0u;  // 0 = local, 1 = shadow, 2 = global
    uint64_t m = 0ULL;
    uint32_t ext = 0u;
    uint32_t take = 0u;
    uint32_t first_tok = 0u;
    uint32_t second_tok = ~0U;
    uint32_t global_idx = 0u;
  };

  // 2. v2.1 SPEC-4A: Probe 8-gram long-context anchor table AHEAD of 4/3/2-gram lookup so common
  // 4-gram indentation collisions never evict unique long-file anchors in 32K-200K contexts.
  if (anchor8_probe_active() && (e + 1u - kAnchor8Ngram) >= win_start) {
    uint32_t query8[kAnchor8Ngram];
    const uint64_t tail8_start = total_len_ - static_cast<uint64_t>(kAnchor8Ngram - 1u);
    bool query8_forbidden = vision::is_forbidden_draft_id(cur_token);
    for (uint32_t i = 0u; i + 1u < kAnchor8Ngram; ++i) {
      query8[i] = ring_[(tail8_start + i) & kRingMask];
      if (vision::is_forbidden_draft_id(query8[i])) query8_forbidden = true;
    }
    query8[kAnchor8Ngram - 1u] = cur_token;

    if (!query8_forbidden) {
      NarrowCand cands8[kAnchor8Ways + 2u];
      uint32_t num_cands8 = 0u;
      auto add_anchor8 = [&](uint64_t m) noexcept {
        if (m == kEmptyPos || m < win_start) return;
        for (uint32_t c = 0u; c < num_cands8; ++c) {
          if (cands8[c].m == m) return;
        }
        const uint64_t cont_start = m + static_cast<uint64_t>(kAnchor8Ngram);
        if (cont_start > total_len_) return;
        const uint64_t raw_avail = (total_len_ + 1ULL) - cont_start;
        if (raw_avail < static_cast<uint64_t>(min_draft)) return;
        for (uint32_t i = 0u; i < kAnchor8Ngram; ++i) {
          if (ring_[(m + i) & kRingMask] != query8[i]) return;
        }
        const uint32_t take_lim = static_cast<uint32_t>(std::min<uint64_t>(raw_avail, max_draft));
        uint32_t take = 0u;
        while (take < take_lim && !vision::is_forbidden_draft_id(at(cont_start + take))) {
          ++take;
        }
        if (take < min_draft) return;
        uint32_t ext = kAnchor8Ngram;
        for (uint32_t k = kAnchor8Ngram; k < kMaxExtension; ++k) {
          if (m + kAnchor8Ngram - 1u < k || e < k) break;
          const uint64_t pc = m + kAnchor8Ngram - 1u - k;
          const uint64_t pq = e - k;
          if (pc < win_start || pq < win_start) break;
          const uint32_t qt = at(pq);
          if (vision::is_forbidden_draft_id(qt) || at(pc) != qt) break;
          ++ext;
        }
        NarrowCand& dst = cands8[num_cands8++];
        dst.is_local = true;
        dst.m = m;
        dst.ext = ext;
        dst.take = take;
        dst.first_tok = at(cont_start);
        dst.second_tok = (take >= 2u) ? at(cont_start + 1ULL) : ~0U;
      };

      const uint32_t bucket8 = static_cast<uint32_t>(hash_ngram8(query8) & kAnchor8BucketMask);
      const uint32_t* slots8 = anchor8_bucket_ptr(bucket8);
      for (uint32_t w = 0u; w < kAnchor8Ways; ++w) {
        add_anchor8(decode_slot(slots8[w], total_len_, win_start, kRingCapacity));
      }
      if (follow_valid_ && e > follow_e_) {
        const uint64_t cont = follow_cont_ + (e - follow_e_);
        if (cont >= static_cast<uint64_t>(kAnchor8Ngram) + 1u) {
          add_anchor8(cont - 1u - (kAnchor8Ngram - 1u));
        }
      }

      if (num_cands8 > 0u) {
        uint32_t max_projected = 0u;
        for (uint32_t i = 0u; i < num_cands8; ++i) {
          const uint32_t proj = lookup_projected_take(cands8[i].ext, cands8[i].take);
          if (proj > max_projected) max_projected = proj;
        }
        int32_t best_idx = -1;
        uint32_t best_freq1 = 0u;
        uint32_t best_freq2 = 0u;
        for (uint32_t i = 0u; i < num_cands8; ++i) {
          const uint32_t proj_i = lookup_projected_take(cands8[i].ext, cands8[i].take);
          if (proj_i != max_projected) continue;
          uint32_t freq1 = 0u;
          uint32_t freq2 = 0u;
          for (uint32_t j = 0u; j < num_cands8; ++j) {
            if (lookup_projected_take(cands8[j].ext, cands8[j].take) == proj_i &&
                cands8[j].take == cands8[i].take && cands8[j].ext == cands8[i].ext &&
                cands8[j].first_tok == cands8[i].first_tok) {
              ++freq1;
              if (cands8[i].second_tok != ~0U && cands8[j].second_tok == cands8[i].second_tok) {
                ++freq2;
              }
            }
          }
          bool better = false;
          if (best_idx < 0) {
            better = true;
          } else {
            const NarrowCand& b = cands8[best_idx];
            if (cands8[i].take != b.take) {
              better = (cands8[i].take > b.take);
            } else if (cands8[i].ext != b.ext) {
              better = (cands8[i].ext > b.ext);
            } else if (freq1 != best_freq1) {
              better = (freq1 > best_freq1);
            } else if (freq2 != best_freq2) {
              better = (freq2 > best_freq2);
            } else {
              better = (cands8[i].m > b.m);
            }
          }
          if (better) {
            best_idx = static_cast<int32_t>(i);
            best_freq1 = freq1;
            best_freq2 = freq2;
          }
        }
        if (best_idx >= 0) {
          const NarrowCand& chosen = cands8[best_idx];
          const uint64_t cont_start = chosen.m + static_cast<uint64_t>(kAnchor8Ngram);
          for (uint32_t j = 0u; j < chosen.take; ++j) {
            out_tokens[j] = at(cont_start + j);
          }
          follow_valid_ = true;
          follow_cont_ = cont_start;
          follow_e_ = e;
          last_step_was_anchor8_ = true;
          last_matched_order_ = kAnchor8Ngram;
          ++anchor8_hits_;
          const auto t1 = std::chrono::steady_clock::now();
          work_ns_ += static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
          if (matched_n_out) *matched_n_out = max_n;
          return chosen.take;
        }
      }
    }
  }

  uint32_t query[kMaxNgram];
  uint32_t proposed = 0u;
  uint32_t matched_n = 0u;

  for (uint32_t n = max_n; n >= min_n; --n) {
    const uint32_t order_idx = n - kMinNgram;
    if (cooldown_[order_idx] > 0u) {
      if (n == min_n) break;
      continue;
    }
    if (total_len_ < static_cast<uint64_t>(n - 1u) || (e + 1u - n) < win_start) {
      if (n == min_n) break;
      continue;
    }

    const uint64_t tail_start = total_len_ - static_cast<uint64_t>(n - 1u);
    bool query_forbidden = vision::is_forbidden_draft_id(cur_token);
    for (uint32_t i = 0u; i + 1u < n; ++i) {
      query[i] = ring_[(tail_start + i) & kRingMask];
      if (vision::is_forbidden_draft_id(query[i])) query_forbidden = true;
    }
    query[n - 1u] = cur_token;
    if (query_forbidden) {
      if (n == min_n) break;
      continue;
    }

    NarrowCand cands[3u * kWays + 2u];
    uint32_t num_cands = 0u;

    auto add_local = [&](uint64_t m) noexcept {
      if (m == kEmptyPos || m < win_start) return;
      for (uint32_t c = 0u; c < num_cands; ++c) {
        if (cands[c].is_local && cands[c].m == m) return;
      }
      const uint64_t cont_start = m + static_cast<uint64_t>(n);
      if (cont_start > total_len_) return;
      const uint64_t raw_avail = (total_len_ + 1ULL) - cont_start;
      if (raw_avail < static_cast<uint64_t>(min_draft)) return;
      for (uint32_t i = 0u; i < n; ++i) {
        if (ring_[(m + i) & kRingMask] != query[i]) return;
      }
      const uint32_t take_lim = static_cast<uint32_t>(std::min<uint64_t>(raw_avail, max_draft));
      uint32_t take = 0u;
      while (take < take_lim && !vision::is_forbidden_draft_id(at(cont_start + take))) {
        ++take;
      }
      if (take < min_draft) return;
      uint32_t ext = n;
      for (uint32_t k = n; k < kMaxExtension; ++k) {
        if (m + n - 1u < k || e < k) break;
        const uint64_t pc = m + n - 1u - k;
        const uint64_t pq = e - k;
        if (pc < win_start || pq < win_start) break;
        const uint32_t qt = at(pq);
        if (vision::is_forbidden_draft_id(qt) || at(pc) != qt) break;
        ++ext;
      }
      NarrowCand& dst = cands[num_cands++];
      dst.is_local = true;
      dst.m = m;
      dst.ext = ext;
      dst.take = take;
      dst.first_tok = at(cont_start);
      dst.second_tok = (take >= 2u) ? at(cont_start + 1ULL) : ~0U;
    };

    const uint32_t bucket = static_cast<uint32_t>(hash_ngram(query, n) & kBucketMask);
    const uint32_t* slots = bucket_ptr(order_idx, bucket);
    for (uint32_t w = 0u; w < kWays; ++w) {
      add_local(decode_slot(slots[w], total_len_, win_start, kRingCapacity));
    }
    if (n == max_n && follow_valid_ && e > follow_e_) {
      const uint64_t cont = follow_cont_ + (e - follow_e_);
      if (cont >= static_cast<uint64_t>(n) + 1u) {
        add_local(cont - 1u - (n - 1u));
      }
    }

    GlobalSuffixCorpus::MatchCandidate gcands[GlobalSuffixCorpus::kWays];
    uint32_t num_gcands = 0u;
    GlobalSuffixCorpus::MatchCandidate scands[kWays];
    uint32_t num_scands = 0u;
    const bool need_shadow4 =
        (n == 4u && cfg_.agspec_shadow && parse_agspec_suffix_env(true) && !shadow_ring_.empty());
    const bool need_global4 = (n == GlobalSuffixCorpus::kNgram && global_corpus_active());
    if (need_shadow4 || need_global4) {
      uint32_t local_tail[kMaxExtension];
      const uint64_t avail_hist = total_len_ - win_start;
      const uint32_t tail_len =
          static_cast<uint32_t>(std::min<uint64_t>(avail_hist, kMaxExtension - 1u));
      const uint64_t t0_pos = total_len_ - tail_len;
      for (uint32_t i = 0u; i < tail_len; ++i) {
        local_tail[i] = ring_[(t0_pos + i) & kRingMask];
      }
      if (need_shadow4) {
        num_scands = query_shadow_candidates(query, local_tail, tail_len, kMaxExtension,
                                             max_draft, scands);
        for (uint32_t s = 0u; s < num_scands; ++s) {
          if (scands[s].avail < min_draft) continue;
          NarrowCand& dst = cands[num_cands++];
          dst.is_local = false;
          dst.source = 1u;
          dst.m = scands[s].recency;
          dst.ext = scands[s].strict_ext;
          dst.take = std::min<uint32_t>(scands[s].avail, max_draft);
          dst.first_tok = scands[s].first_tok;
          dst.second_tok = scands[s].second_tok;
          dst.global_idx = s;
        }
      }
      if (need_global4) {
        num_gcands = GlobalSuffixCorpus::instance().query(
            query, local_tail, tail_len, kMaxExtension,
            GlobalSuffixCorpus::kMinCrossRequestExtension, max_draft, gcands);
      const uint32_t num_local = num_cands;
      bool local_echo_claimed[3u * kWays + 2u] = {};
      for (uint32_t g = 0u; g < num_gcands; ++g) {
        if (gcands[g].strict_ext < GlobalSuffixCorpus::kMinCrossRequestExtension) continue;
        if (gcands[g].avail < min_draft) continue;
        // Deduplicate self-echoes of this proposer's own already-published local occurrences so
        // earlier published local matches are never double-counted in continuation voting.
        bool is_self_echo = false;
        if (published_len_ > 0ULL) {
          for (uint32_t l = 0u; l < num_local; ++l) {
            if (local_echo_claimed[l] || !cands[l].is_local || cands[l].m >= published_len_) continue;
            if (gcands[g].strict_ext > cands[l].ext) continue;
            const uint32_t cmp_len = std::min<uint32_t>(cands[l].take, gcands[g].preview_len);
            if (cmp_len == 0u) continue;
            const uint64_t l_cont = cands[l].m + static_cast<uint64_t>(n);
            bool same_cont = true;
            for (uint32_t j = 0u; j < cmp_len; ++j) {
              if (at(l_cont + j) != gcands[g].preview[j]) {
                same_cont = false;
                break;
              }
            }
            if (same_cont) {
              local_echo_claimed[l] = true;
              is_self_echo = true;
              break;
            }
          }
        }
        if (is_self_echo) continue;
        NarrowCand& dst = cands[num_cands++];
        dst.is_local = false;
        dst.source = 2u;
        dst.m = gcands[g].recency;
        dst.ext = gcands[g].strict_ext;
        dst.take = std::min<uint32_t>(gcands[g].avail, max_draft);
        dst.first_tok = gcands[g].first_tok;
        dst.second_tok = gcands[g].second_tok;
        dst.global_idx = g;
      }
      }
    }

    if (num_cands > 0u) {
      // Ticket 23: rank by projected usable draft length rather than absolute max extension. With
      // n >= 3 and max_draft <= 4 the projection preserves `take` for exact n-gram matches, so
      // an older occurrence with a full usable draft beats the newest occurrence with tiny avail.
      uint32_t max_projected = 0u;
      for (uint32_t i = 0u; i < num_cands; ++i) {
        const uint32_t proj = lookup_projected_take(cands[i].ext, cands[i].take);
        if (proj > max_projected) max_projected = proj;
      }

      int32_t best_idx = -1;
      uint32_t best_freq1 = 0u;
      uint32_t best_freq2 = 0u;
      for (uint32_t i = 0u; i < num_cands; ++i) {
        const uint32_t proj_i = lookup_projected_take(cands[i].ext, cands[i].take);
        if (proj_i != max_projected) continue;
        uint32_t freq1 = 0u;
        uint32_t freq2 = 0u;
        for (uint32_t j = 0u; j < num_cands; ++j) {
          if (lookup_projected_take(cands[j].ext, cands[j].take) == proj_i &&
              cands[j].take == cands[i].take && cands[j].ext == cands[i].ext &&
              cands[j].first_tok == cands[i].first_tok) {
            ++freq1;
            if (cands[i].second_tok != ~0U && cands[j].second_tok == cands[i].second_tok) {
              ++freq2;
            }
          }
        }
        bool better = false;
        if (best_idx < 0) {
          better = true;
        } else {
          const NarrowCand& b = cands[best_idx];
          const uint32_t proj_b = lookup_projected_take(b.ext, b.take);
          if (proj_i != proj_b) {
            better = (proj_i > proj_b);
          } else if (cands[i].take != b.take) {
            better = (cands[i].take > b.take);
          } else if (cands[i].ext != b.ext) {
            better = (cands[i].ext > b.ext);
          } else if (freq1 != best_freq1) {
            better = (freq1 > best_freq1);
          } else if (freq2 != best_freq2) {
            better = (freq2 > best_freq2);
          } else if (cands[i].is_local != b.is_local) {
            better = cands[i].is_local;
          } else {
            better = (cands[i].m > b.m);
          }
        }
        if (better) {
          best_idx = static_cast<int32_t>(i);
          best_freq1 = freq1;
          best_freq2 = freq2;
        }
      }

      if (best_idx >= 0) {
        const NarrowCand& chosen = cands[best_idx];
        proposed = chosen.take;
        if (chosen.is_local) {
          const uint64_t cont_start = chosen.m + static_cast<uint64_t>(n);
          for (uint32_t j = 0u; j < proposed; ++j) {
            out_tokens[j] = at(cont_start + j);
          }
        } else if (chosen.source == 1u) {
          const auto& sc = scands[chosen.global_idx];
          for (uint32_t j = 0u; j < proposed; ++j) {
            out_tokens[j] = sc.preview[j];
          }
        } else {
          const auto& gc = gcands[chosen.global_idx];
          for (uint32_t j = 0u; j < proposed; ++j) {
            out_tokens[j] = gc.preview[j];
          }
        }
        matched_n = n;
        break;
      }
    }

    if (n == min_n) break;
  }

  const auto t1 = std::chrono::steady_clock::now();
  work_ns_ += static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

  last_matched_order_ = matched_n;
  if (matched_n_out) *matched_n_out = matched_n;
  return proposed;
}

uint32_t PromptLookupProposer::propose_long_impl(uint32_t cur_token,
                                            uint32_t max_len,
                                            uint32_t* out_tokens,
                                            uint32_t* extension_out,
                                            uint32_t* matched_n_out) noexcept {
  if (extension_out) *extension_out = 0u;
  if (matched_n_out) *matched_n_out = 0u;
  last_matched_order_ = 0u;
  last_step_was_anchor8_ = false;
  if (!cfg_.enabled || max_len == 0u || !out_tokens) return 0u;

  const auto t0 = std::chrono::steady_clock::now();
  anchor8_enabled_ = parse_lookup_8gram_env(true);
  last_verified_slot_ = -1;
  last_verified_off_ = 0u;
  last_step_was_verified_tail_ = false;
  const uint32_t n = cfg_.clamped_max_ngram();

  // 1. Check Ouroboros verified-tail cache first.
  uint32_t vt_ext = 0u;
  if (const uint32_t vt_got =
          try_propose_verified_tail(cur_token, /*min_avail=*/1u, max_len, out_tokens, &vt_ext);
      vt_got > 0u) {
    const auto t1 = std::chrono::steady_clock::now();
    work_ns_ += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    last_matched_order_ = n;
    if (extension_out) *extension_out = vt_ext;
    if (matched_n_out) *matched_n_out = n;
    return vt_got;
  }

  const uint64_t win_start = window_start();
  const uint64_t e = total_len_;
  auto at = [&](uint64_t i) noexcept -> uint32_t {
    return (i < total_len_) ? ring_[i & kRingMask] : cur_token;
  };

  struct LongCand {
    bool is_local = true;
    bool from_anchor8 = false;
    uint8_t source = 0u;
    uint64_t m = 0ULL;
    uint32_t tol = 0u;
    uint32_t strict = 0u;
    uint32_t take = 0u;
    uint32_t first_tok = 0u;
    uint32_t second_tok = ~0U;
    uint32_t global_idx = 0u;
  };

  uint32_t got = 0u;
  if (total_len_ >= static_cast<uint64_t>(n - 1u) && (e + 1u - n) >= win_start) {
    uint32_t query[kMaxNgram];
    bool query_forbidden = false;
    for (uint32_t i = 0u; i < n; ++i) {
      query[i] = at(e + 1u - n + i);
      if (vision::is_forbidden_draft_id(query[i])) query_forbidden = true;
    }

    LongCand cands[3u * kWays + kAnchor8Ways + 2u];
    uint32_t num_cands = 0u;

    auto consider_local = [&](uint64_t m, bool is_anchor8 = false) noexcept {
      if (query_forbidden || m == kEmptyPos || m < win_start) return;
      for (uint32_t c = 0u; c < num_cands; ++c) {
        if (cands[c].is_local && cands[c].m == m) return;
      }
      const uint64_t cont_start = m + static_cast<uint64_t>(n);
      if (cont_start > total_len_) return;
      const uint64_t raw_avail = (total_len_ + 1ULL) - cont_start;
      if (raw_avail < 1ULL) return;
      for (uint32_t i = 0u; i < n; ++i) {
        if (at(m + i) != query[i]) return;
      }
      const uint32_t take_lim = static_cast<uint32_t>(std::min<uint64_t>(raw_avail, max_len));
      uint32_t take = 0u;
      while (take < take_lim && !vision::is_forbidden_draft_id(at(cont_start + take))) {
        ++take;
      }
      if (take == 0u) return;
      uint32_t strict = n;
      uint32_t tol = n;
      bool skipped = false;
      bool in_strict = true;
      for (uint32_t k = n; k < kMaxExtension; ++k) {
        const uint64_t back = static_cast<uint64_t>(k);
        if (m + n - 1u < back || e < back) break;
        const uint64_t pc = m + n - 1u - back;
        const uint64_t pq = e - back;
        if (pc < win_start || pq < win_start) break;
        const uint32_t qt = at(pq);
        const uint32_t ct = at(pc);
        if (vision::is_forbidden_draft_id(qt) || vision::is_forbidden_draft_id(ct)) break;
        if (ct == qt) {
          ++tol;
          if (in_strict) ++strict;
        } else if (!skipped) {
          skipped = true;
          in_strict = false;
        } else {
          break;
        }
      }
      LongCand& dst = cands[num_cands++];
      dst.is_local = true;
      dst.from_anchor8 = is_anchor8;
      dst.m = m;
      dst.tol = tol;
      dst.strict = strict;
      dst.take = take;
      dst.first_tok = at(cont_start);
      dst.second_tok = (take >= 2u) ? at(cont_start + 1ULL) : ~0U;
    };

    if (!query_forbidden) {
      // v2.1 SPEC-4A: Probe 8-gram long-context anchor table ahead of 4-gram bucket so wide
      // copy-block (`M = 5..33`) finds 32K-200K anchors even when the 4-gram bucket overflowed.
      if (anchor8_probe_active() && (e + 1u - kAnchor8Ngram) >= win_start) {
        uint32_t query8[kAnchor8Ngram];
        bool q8_forbidden = false;
        for (uint32_t i = 0u; i < kAnchor8Ngram; ++i) {
          query8[i] = at(e + 1u - kAnchor8Ngram + i);
          if (vision::is_forbidden_draft_id(query8[i])) q8_forbidden = true;
        }
        if (!q8_forbidden) {
          const uint32_t* slots8 = anchor8_bucket_ptr(
              static_cast<uint32_t>(hash_ngram8(query8) & kAnchor8BucketMask));
          for (uint32_t w = 0u; w < kAnchor8Ways; ++w) {
            const uint64_t m8 = decode_slot(slots8[w], total_len_, win_start, kRingCapacity);
            if (m8 == kEmptyPos || m8 < win_start) continue;
            bool exact8 = true;
            for (uint32_t i = 0u; i < kAnchor8Ngram; ++i) {
              if (at(m8 + i) != query8[i]) {
                exact8 = false;
                break;
              }
            }
            if (exact8) {
              // Position `m8 + (kAnchor8Ngram - n)` is the aligned `n`-gram start position!
              consider_local(m8 + static_cast<uint64_t>(kAnchor8Ngram - n), /*is_anchor8=*/true);
            }
          }
        }
      }

      const uint32_t* slots =
          bucket_ptr(n - kMinNgram, static_cast<uint32_t>(hash_ngram(query, n) & kBucketMask));
      for (uint32_t w = 0u; w < kWays; ++w) {
        consider_local(decode_slot(slots[w], total_len_, win_start, kRingCapacity));
      }

      if (follow_valid_ && e > follow_e_) {
        const uint64_t cont = follow_cont_ + (e - follow_e_);
        if (cont >= static_cast<uint64_t>(n) + 1u) consider_local(cont - 1u - (n - 1u));
      }
    }

    GlobalSuffixCorpus::MatchCandidate gcands[GlobalSuffixCorpus::kWays];
    uint32_t num_gcands = 0u;
    GlobalSuffixCorpus::MatchCandidate scands[kWays];
    uint32_t num_scands = 0u;
    const bool need_shadow4 =
        !query_forbidden &&
        (n == 4u && cfg_.agspec_shadow && parse_agspec_suffix_env(true) && !shadow_ring_.empty());
    const bool need_global4 =
        !query_forbidden && (n == GlobalSuffixCorpus::kNgram && global_corpus_active());
    if (need_shadow4 || need_global4) {
      uint32_t local_tail[kMaxExtension];
      const uint64_t avail_hist = total_len_ - win_start;
      const uint32_t tail_len =
          static_cast<uint32_t>(std::min<uint64_t>(avail_hist, kMaxExtension - 1u));
      const uint64_t t0_pos = total_len_ - tail_len;
      for (uint32_t i = 0u; i < tail_len; ++i) {
        local_tail[i] = ring_[(t0_pos + i) & kRingMask];
      }
      if (need_shadow4) {
        num_scands = query_shadow_candidates(query, local_tail, tail_len, kMaxExtension,
                                             max_len, scands);
        for (uint32_t s = 0u; s < num_scands; ++s) {
          LongCand& dst = cands[num_cands++];
          dst.is_local = false;
          dst.source = 1u;
          dst.m = scands[s].recency;
          dst.tol = scands[s].tol_ext;
          dst.strict = scands[s].strict_ext;
          dst.take = std::min<uint32_t>(scands[s].avail, max_len);
          dst.first_tok = scands[s].first_tok;
          dst.second_tok = scands[s].second_tok;
          dst.global_idx = s;
        }
      }
      if (need_global4) {
        num_gcands = GlobalSuffixCorpus::instance().query(
            query, local_tail, tail_len, kMaxExtension,
            GlobalSuffixCorpus::kMinCrossRequestExtension, max_len, gcands);
      const uint32_t num_local = num_cands;
      bool local_echo_claimed[3u * kWays + kAnchor8Ways + 2u] = {};
      for (uint32_t g = 0u; g < num_gcands; ++g) {
        bool is_self_echo = false;
        if (published_len_ > 0ULL) {
          for (uint32_t l = 0u; l < num_local; ++l) {
            if (local_echo_claimed[l] || !cands[l].is_local || cands[l].m >= published_len_) continue;
            if (gcands[g].tol_ext > cands[l].tol || gcands[g].strict_ext > cands[l].strict) {
              continue;
            }
            const uint32_t cmp_len = std::min<uint32_t>(cands[l].take, gcands[g].preview_len);
            if (cmp_len == 0u) continue;
            const uint64_t l_cont = cands[l].m + static_cast<uint64_t>(n);
            bool same_cont = true;
            for (uint32_t j = 0u; j < cmp_len; ++j) {
              if (at(l_cont + j) != gcands[g].preview[j]) {
                same_cont = false;
                break;
              }
            }
            if (same_cont) {
              local_echo_claimed[l] = true;
              is_self_echo = true;
              break;
            }
          }
        }
        if (is_self_echo) continue;
        LongCand& dst = cands[num_cands++];
        dst.is_local = false;
        dst.source = 2u;
        dst.m = gcands[g].recency;
        dst.tol = gcands[g].tol_ext;
        dst.strict = gcands[g].strict_ext;
        dst.take = std::min<uint32_t>(gcands[g].avail, max_len);
        dst.first_tok = gcands[g].first_tok;
        dst.second_tok = gcands[g].second_tok;
        dst.global_idx = g;
      }
      }
    }

    if (num_cands > 0u) {
      // Ticket 23: choose the candidate with the largest projected usable continuation length
      // (`min(take, floor(4 * strict / 3))`, matching CopyBlockPolicy's `copy_min_extension(L) =
      // ceil(3L/4)` gate), not the candidate with the absolute maximum backward extension. On
      // periodic text strict grows with candidate recency while avail shrinks, so max-strict
      // discarded every older occurrence that could supply a long block.
      uint32_t max_projected = 0u;
      for (uint32_t i = 0u; i < num_cands; ++i) {
        const uint32_t proj = lookup_projected_take(cands[i].strict, cands[i].take);
        if (proj > max_projected) max_projected = proj;
      }

      int32_t best_idx = -1;
      uint32_t best_freq1 = 0u;
      uint32_t best_freq2 = 0u;
      for (uint32_t i = 0u; i < num_cands; ++i) {
        const uint32_t proj_i = lookup_projected_take(cands[i].strict, cands[i].take);
        if (proj_i != max_projected) continue;
        uint32_t freq1 = 0u;
        uint32_t freq2 = 0u;
        for (uint32_t j = 0u; j < num_cands; ++j) {
          // Empirical continuation frequency votes only among matches tied on the ranking keys
          // above it (projected, take, strict, tol) so weaker candidates cannot skew the vote.
          if (lookup_projected_take(cands[j].strict, cands[j].take) == proj_i &&
              cands[j].take == cands[i].take && cands[j].strict == cands[i].strict &&
              cands[j].tol == cands[i].tol &&
              cands[j].first_tok == cands[i].first_tok) {
            ++freq1;
            if (cands[i].second_tok != ~0U && cands[j].second_tok == cands[i].second_tok) {
              ++freq2;
            }
          }
        }
        bool better = false;
        if (best_idx < 0) {
          better = true;
        } else {
          const LongCand& b = cands[best_idx];
          const uint32_t proj_b = lookup_projected_take(b.strict, b.take);
          if (proj_i != proj_b) {
            better = (proj_i > proj_b);
          } else if (cands[i].take != b.take) {
            better = (cands[i].take > b.take);
          } else if (cands[i].strict != b.strict) {
            better = (cands[i].strict > b.strict);
          } else if (cands[i].tol != b.tol) {
            better = (cands[i].tol > b.tol);
          } else if (freq1 != best_freq1) {
            better = (freq1 > best_freq1);
          } else if (freq2 != best_freq2) {
            better = (freq2 > best_freq2);
          } else if (cands[i].is_local != b.is_local) {
            better = cands[i].is_local;
          } else {
            better = (cands[i].m > b.m);
          }
        }
        if (better) {
          best_idx = static_cast<int32_t>(i);
          best_freq1 = freq1;
          best_freq2 = freq2;
        }
      }

      if (best_idx >= 0) {
        const LongCand& chosen = cands[best_idx];
        got = chosen.take;
        if (chosen.is_local) {
          const uint64_t cont_start = chosen.m + static_cast<uint64_t>(n);
          for (uint32_t j = 0u; j < got; ++j) out_tokens[j] = at(cont_start + j);
          follow_valid_ = true;
          follow_cont_ = cont_start;
          follow_e_ = e;
        } else if (chosen.source == 1u) {
          const auto& sc = scands[chosen.global_idx];
          for (uint32_t j = 0u; j < got; ++j) out_tokens[j] = sc.preview[j];
        } else {
          const auto& gc = gcands[chosen.global_idx];
          for (uint32_t j = 0u; j < got; ++j) out_tokens[j] = gc.preview[j];
        }
        if (chosen.is_local && chosen.from_anchor8) {
          last_matched_order_ = kAnchor8Ngram;
          last_step_was_anchor8_ = true;
          ++anchor8_hits_;
        } else {
          last_matched_order_ = n;
        }
        if (extension_out) *extension_out = chosen.strict;
        if (matched_n_out) *matched_n_out = n;
      }
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  work_ns_ += static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  return got;
}

SuffixBranchProposal PromptLookupProposer::propose_branch_impl(uint32_t cur_token,
                                                          uint32_t max_len) noexcept {
  SuffixBranchProposal res{};
  if (!cfg_.enabled || max_len == 0u) return res;
  const uint32_t cap = std::min<uint32_t>(max_len, static_cast<uint32_t>(res.tokens.size()));
  const uint32_t min_n = cfg_.clamped_min_ngram();
  const uint32_t max_n = cfg_.clamped_max_ngram();
  const uint32_t min_draft = std::min(cfg_.clamped_min_draft(), cap);

  const auto t0 = std::chrono::steady_clock::now();
  anchor8_enabled_ = parse_lookup_8gram_env(true);
  const uint64_t win_start = window_start();

  // 1. Check Ouroboros verified-tail cache first (side-effect-free on last_step_was_verified_tail_).
  for (uint32_t age = 0u; age < kMaxVerifiedEntries; ++age) {
    const uint32_t idx =
        (verified_tail_head_ + kMaxVerifiedEntries - 1u - age) % kMaxVerifiedEntries;
    const VerifiedTailEntry& ve = verified_tails_[idx];
    if (!ve.valid || ve.len < 2u || total_len_ < ve.origin_len) continue;
    const uint64_t delta_off = total_len_ - ve.origin_len;
    if (delta_off + 1ULL >= static_cast<uint64_t>(ve.len)) continue;
    const uint32_t off = static_cast<uint32_t>(delta_off);
    if (ve.toks[off] != cur_token) continue;
    const uint32_t avail = ve.len - 1u - off;
    if (avail < min_draft) continue;
    if (off > 0u) {
      if ((total_len_ - static_cast<uint64_t>(off)) < win_start) continue;
      bool prefix_ok = true;
      for (uint32_t k = 1u; k <= off; ++k) {
        if (ring_[(total_len_ - k) & kRingMask] != ve.toks[off - k]) {
          prefix_ok = false;
          break;
        }
      }
      if (!prefix_ok) continue;
    }
    const uint32_t got = std::min<uint32_t>(avail, cap);
    for (uint32_t j = 0u; j < got; ++j) res.tokens[j] = ve.toks[off + 1u + j];
    res.len = got;
    res.matched_n = max_n;
    res.extension = std::min<uint32_t>(kMaxExtension, std::max<uint32_t>(off + 1u, avail));
    res.score = 1.0f;
    const auto t1 = std::chrono::steady_clock::now();
    work_ns_ += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    return res;
  }

  const uint64_t e = total_len_;
  auto at = [&](uint64_t i) noexcept -> uint32_t {
    return (i < total_len_) ? ring_[i & kRingMask] : cur_token;
  };

  struct BranchCand {
    bool is_local = true;
    uint64_t m = 0ULL;
    uint32_t ext = 0u;
    uint32_t take = 0u;
    uint32_t first_tok = 0u;
    uint32_t second_tok = ~0U;
    uint32_t global_idx = 0u;
  };

  uint32_t query[kMaxNgram];
  for (uint32_t n = max_n; n >= min_n; --n) {
    const uint32_t order_idx = n - kMinNgram;
    if (cooldown_[order_idx] > 0u) {
      if (n == min_n) break;
      continue;
    }
    if (total_len_ < static_cast<uint64_t>(n - 1u) || (e + 1u - n) < win_start) {
      if (n == min_n) break;
      continue;
    }

    const uint64_t tail_start = total_len_ - static_cast<uint64_t>(n - 1u);
    bool query_forbidden = vision::is_forbidden_draft_id(cur_token);
    for (uint32_t i = 0u; i + 1u < n; ++i) {
      query[i] = ring_[(tail_start + i) & kRingMask];
      if (vision::is_forbidden_draft_id(query[i])) query_forbidden = true;
    }
    query[n - 1u] = cur_token;
    if (query_forbidden) {
      if (n == min_n) break;
      continue;
    }

    BranchCand cands[2u * kWays + kAnchor8Ways + 2u];
    uint32_t num_cands = 0u;

    auto add_local = [&](uint64_t m) noexcept {
      if (m == kEmptyPos || m < win_start) return;
      for (uint32_t c = 0u; c < num_cands; ++c) {
        if (cands[c].is_local && cands[c].m == m) return;
      }
      const uint64_t cont_start = m + static_cast<uint64_t>(n);
      if (cont_start > total_len_) return;
      const uint64_t raw_avail = (total_len_ + 1ULL) - cont_start;
      if (raw_avail < static_cast<uint64_t>(min_draft)) return;
      for (uint32_t i = 0u; i < n; ++i) {
        if (ring_[(m + i) & kRingMask] != query[i]) return;
      }
      const uint32_t take_lim = static_cast<uint32_t>(std::min<uint64_t>(raw_avail, cap));
      uint32_t take = 0u;
      while (take < take_lim && !vision::is_forbidden_draft_id(at(cont_start + take))) {
        ++take;
      }
      if (take < min_draft) return;
      uint32_t ext = n;
      for (uint32_t k = n; k < kMaxExtension; ++k) {
        if (m + n - 1u < k || e < k) break;
        const uint64_t pc = m + n - 1u - k;
        const uint64_t pq = e - k;
        if (pc < win_start || pq < win_start) break;
        const uint32_t qt = at(pq);
        if (vision::is_forbidden_draft_id(qt) || at(pc) != qt) break;
        ++ext;
      }
      BranchCand& dst = cands[num_cands++];
      dst.is_local = true;
      dst.m = m;
      dst.ext = ext;
      dst.take = take;
      dst.first_tok = at(cont_start);
      dst.second_tok = (take >= 2u) ? at(cont_start + 1ULL) : ~0U;
    };

    if (n == max_n && anchor8_probe_active() && (e + 1u - kAnchor8Ngram) >= win_start) {
      uint32_t query8[kAnchor8Ngram];
      bool q8_forbidden = false;
      for (uint32_t i = 0u; i < kAnchor8Ngram; ++i) {
        query8[i] = at(e + 1u - kAnchor8Ngram + i);
        if (vision::is_forbidden_draft_id(query8[i])) q8_forbidden = true;
      }
      if (!q8_forbidden) {
        const uint32_t* slots8 =
            anchor8_bucket_ptr(static_cast<uint32_t>(hash_ngram8(query8) & kAnchor8BucketMask));
        for (uint32_t w = 0u; w < kAnchor8Ways; ++w) {
          const uint64_t m8 = decode_slot(slots8[w], total_len_, win_start, kRingCapacity);
          if (m8 == kEmptyPos || m8 < win_start) continue;
          bool exact8 = true;
          for (uint32_t i = 0u; i < kAnchor8Ngram; ++i) {
            if (at(m8 + i) != query8[i]) {
              exact8 = false;
              break;
            }
          }
          if (exact8) {
            add_local(m8 + static_cast<uint64_t>(kAnchor8Ngram - n));
          }
        }
      }
    }
    const uint32_t bucket = static_cast<uint32_t>(hash_ngram(query, n) & kBucketMask);
    const uint32_t* slots = bucket_ptr(order_idx, bucket);
    for (uint32_t w = 0u; w < kWays; ++w) {
      add_local(decode_slot(slots[w], total_len_, win_start, kRingCapacity));
    }
    if (n == max_n && follow_valid_ && e > follow_e_) {
      const uint64_t cont = follow_cont_ + (e - follow_e_);
      if (cont >= static_cast<uint64_t>(n) + 1u) {
        add_local(cont - 1u - (n - 1u));
      }
    }

    GlobalSuffixCorpus::MatchCandidate gcands[GlobalSuffixCorpus::kWays];
    uint32_t num_gcands = 0u;
    if (n == GlobalSuffixCorpus::kNgram && global_corpus_active()) {
      uint32_t local_tail[kMaxExtension];
      const uint64_t avail_hist = total_len_ - win_start;
      const uint32_t tail_len =
          static_cast<uint32_t>(std::min<uint64_t>(avail_hist, kMaxExtension - 1u));
      const uint64_t t0_pos = total_len_ - tail_len;
      for (uint32_t i = 0u; i < tail_len; ++i) {
        local_tail[i] = ring_[(t0_pos + i) & kRingMask];
      }
      num_gcands = GlobalSuffixCorpus::instance().query(
          query, local_tail, tail_len, kMaxExtension,
          GlobalSuffixCorpus::kMinCrossRequestExtension, cap, gcands);
      const uint32_t num_local = num_cands;
      bool local_echo_claimed[2u * kWays + kAnchor8Ways + 2u] = {};
      for (uint32_t g = 0u; g < num_gcands; ++g) {
        if (gcands[g].strict_ext < GlobalSuffixCorpus::kMinCrossRequestExtension) continue;
        if (gcands[g].avail < min_draft) continue;
        bool is_self_echo = false;
        if (published_len_ > 0ULL) {
          for (uint32_t l = 0u; l < num_local; ++l) {
            if (local_echo_claimed[l] || cands[l].m >= published_len_) continue;
            if (gcands[g].strict_ext > cands[l].ext) continue;
            const uint32_t cmp_len = std::min<uint32_t>(cands[l].take, gcands[g].preview_len);
            if (cmp_len == 0u) continue;
            const uint64_t l_cont = cands[l].m + static_cast<uint64_t>(n);
            bool same_cont = true;
            for (uint32_t j = 0u; j < cmp_len; ++j) {
              if (at(l_cont + j) != gcands[g].preview[j]) {
                same_cont = false;
                break;
              }
            }
            if (same_cont) {
              local_echo_claimed[l] = true;
              is_self_echo = true;
              break;
            }
          }
        }
        if (is_self_echo) continue;
        BranchCand& dst = cands[num_cands++];
        dst.is_local = false;
        dst.m = gcands[g].recency;
        dst.ext = gcands[g].strict_ext;
        dst.take = std::min<uint32_t>(gcands[g].avail, cap);
        dst.first_tok = gcands[g].first_tok;
        dst.second_tok = gcands[g].second_tok;
        dst.global_idx = g;
      }
    }

    if (num_cands > 0u) {
      uint32_t max_ext = 0u;
      for (uint32_t i = 0u; i < num_cands; ++i) {
        if (cands[i].ext > max_ext) max_ext = cands[i].ext;
      }
      uint32_t total_at_max_ext = 0u;
      for (uint32_t i = 0u; i < num_cands; ++i) {
        if (cands[i].ext == max_ext) ++total_at_max_ext;
      }

      int32_t best_idx = -1;
      uint32_t best_freq1 = 0u;
      uint32_t best_freq2 = 0u;
      for (uint32_t i = 0u; i < num_cands; ++i) {
        if (cands[i].ext != max_ext) continue;
        uint32_t freq1 = 0u;
        uint32_t freq2 = 0u;
        for (uint32_t j = 0u; j < num_cands; ++j) {
          if (cands[j].ext == max_ext && cands[j].first_tok == cands[i].first_tok) {
            ++freq1;
            if (cands[i].second_tok != ~0U && cands[j].second_tok == cands[i].second_tok) {
              ++freq2;
            }
          }
        }
        bool better = false;
        if (best_idx < 0) {
          better = true;
        } else {
          const BranchCand& b = cands[best_idx];
          if (freq1 != best_freq1) {
            better = (freq1 > best_freq1);
          } else if (freq2 != best_freq2) {
            better = (freq2 > best_freq2);
          } else if (cands[i].take != b.take) {
            better = (cands[i].take > b.take);
          } else if (cands[i].is_local != b.is_local) {
            better = cands[i].is_local;
          } else {
            better = (cands[i].m > b.m);
          }
        }
        if (better) {
          best_idx = static_cast<int32_t>(i);
          best_freq1 = freq1;
          best_freq2 = freq2;
        }
      }

      if (best_idx >= 0) {
        const BranchCand& chosen = cands[best_idx];
        res.len = chosen.take;
        if (chosen.is_local) {
          const uint64_t cont_start = chosen.m + static_cast<uint64_t>(n);
          for (uint32_t j = 0u; j < res.len; ++j) {
            res.tokens[j] = at(cont_start + j);
          }
        } else {
          const auto& gc = gcands[chosen.global_idx];
          for (uint32_t j = 0u; j < res.len; ++j) {
            res.tokens[j] = gc.preview[j];
          }
        }
        res.matched_n = n;
        res.extension = max_ext;
        const float vote_prob =
            static_cast<float>(best_freq1) / static_cast<float>(std::max(1u, total_at_max_ext));
        const float ext_factor = std::min(1.0f, static_cast<float>(max_ext) / 6.0f);
        res.score = vote_prob * ext_factor;
        break;
      }
    }

    if (n == min_n) break;
  }

  const auto t1 = std::chrono::steady_clock::now();
  work_ns_ += static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  return res;
}


// V05 (ADR-0010 section 3): every public proposer cuts its draft at the first media placeholder
// id, whatever produced it (n-gram, wide copy block, verified tail, shadow or global corpus).

uint32_t PromptLookupProposer::propose(const uint32_t* prefix,
                                       size_t prefix_len,
                                       uint32_t* out_tokens,
                                       uint32_t* match_len_out,
                                       uint32_t max_draft) noexcept {
  const uint32_t n =
      propose_prefix_impl(prefix, prefix_len, out_tokens, match_len_out, max_draft);
  return clip_placeholder_draft(out_tokens, n);
}

uint32_t PromptLookupProposer::propose(uint32_t cur_token,
                                       uint32_t max_draft,
                                       uint32_t* out_tokens,
                                       uint32_t* matched_n_out) noexcept {
  const uint32_t n = propose_impl(cur_token, max_draft, out_tokens, matched_n_out);
  return clip_placeholder_draft(out_tokens, n);
}

uint32_t PromptLookupProposer::propose_long(uint32_t cur_token,
                                            uint32_t max_len,
                                            uint32_t* out_tokens,
                                            uint32_t* extension_out,
                                            uint32_t* matched_n_out) noexcept {
  const uint32_t n =
      propose_long_impl(cur_token, max_len, out_tokens, extension_out, matched_n_out);
  return clip_placeholder_draft(out_tokens, n);
}

SuffixBranchProposal PromptLookupProposer::propose_branch(uint32_t cur_token,
                                                          uint32_t max_len) noexcept {
  SuffixBranchProposal p = propose_branch_impl(cur_token, max_len);
  p.len = clip_placeholder_draft(p.tokens.data(), p.len);
  // Nothing beyond `len` is ever read; clear it so the struct carries no placeholder at all.
  for (uint32_t i = p.len; i < p.tokens.size(); ++i) p.tokens[i] = 0u;
  return p;
}

void PromptLookupProposer::observe_outcome(uint32_t matched_n,
                                           uint32_t proposed,
                                           uint32_t accepted) noexcept {
  if (last_step_was_verified_tail_) {
    if (last_verified_slot_ >= 0 &&
        static_cast<uint32_t>(last_verified_slot_) < kMaxVerifiedEntries) {
      VerifiedTailEntry& e = verified_tails_[static_cast<uint32_t>(last_verified_slot_)];
      if (accepted < proposed || (last_verified_off_ + 1u + accepted) >= e.len) {
        e.valid = false;
        e.len = 0u;
        e.origin_len = 0ULL;
      }
    }
    last_step_was_verified_tail_ = false;
    last_verified_slot_ = -1;
    last_verified_off_ = 0u;
    return;
  }
  if (last_step_was_anchor8_) {
    last_step_was_anchor8_ = false;
    return;
  }
  if (matched_n < kMinNgram || matched_n > kMaxNgram || proposed == 0u) return;
  const uint32_t idx = matched_n - kMinNgram;

  if (accepted >= 2u || accepted == proposed) {
    consecutive_rejects_[idx] = 0u;
    cooldown_[idx] = 0u;
    return;
  }

  consecutive_rejects_[idx]++;
  const uint32_t streak = consecutive_rejects_[idx];

  if (matched_n == 2u) {
    const uint32_t base = (accepted == 0u) ? 8u : 4u;
    const uint32_t shift = (streak > 4u) ? 3u : (streak - 1u);
    cooldown_[idx] = std::min<uint32_t>(64u, base << shift);
  } else if (matched_n == 3u) {
    if (accepted == 0u || streak >= 2u) {
      const uint32_t shift = (streak > 4u) ? 3u : (streak - 1u);
      cooldown_[idx] = std::min<uint32_t>(32u, 4u << shift);
    }
  } else {  // matched_n == 4u
    if (accepted == 0u && streak >= 2u) {
      const uint32_t shift = (streak > 5u) ? 3u : (streak - 2u);
      cooldown_[idx] = std::min<uint32_t>(16u, 2u << shift);
    }
  }
}

void PromptLookupProposer::tick_fallback_step() noexcept {
  for (uint32_t i = 0u; i < kNumOrders; ++i) {
    if (cooldown_[i] > 0u) {
      --cooldown_[i];
    }
  }
}

}  // namespace arcjet::models::qwen4
