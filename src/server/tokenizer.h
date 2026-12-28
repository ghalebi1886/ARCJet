#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "arcjet/types.h"

namespace arcjet::server {

/// T08: prompts exactly as the model's own encoder (encoding_qwen4.py) makes them, text and token
/// ids. `ARCJET_OFFICIAL_PROMPT=0` restores the earlier prompts byte for byte (default 1).
bool official_prompt_enabled() noexcept;

/// Pure C++20 byte-level BPE tokenizer compatible with Qwen4 `tokenizer.json` and `.arcjet` KV.
class BpeTokenizer {
 public:
  static Result<BpeTokenizer> load_from_file(const std::string& path);
  static Result<BpeTokenizer> load_from_json_string(std::string_view json_text);
  static Result<BpeTokenizer> load_from_arcjet(const std::string& arcjet_path);

  /// Creates a built-in 256-byte BPE fallback with Qwen4 special tokens (`--mock` fallback).
  static BpeTokenizer create_qwen4_byte_fallback();

  /// Encodes UTF-8 text into token IDs. When `parse_special` is true, control/added tokens
  /// such as `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>` match directly.
  /// Uses incremental prefix-tokenization cache when `ARCJET_PREFIX_TOKEN_CACHE=1` (default ON).
  std::vector<uint32_t> encode(std::string_view text, bool parse_special = true) const;

  /// Encodes without touching the incremental prefix-tokenization cache (baseline differential reference).
  std::vector<uint32_t> encode_uncached(std::string_view text, bool parse_special = true) const;

  struct PrefixCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t spliced_tokens = 0;
    size_t entries = 0;
  };
  PrefixCacheStats prefix_cache_stats() const;
  void clear_prefix_cache();

  /// Encodes a rendered chat prompt (`parse_special = true`) where `literal_spans` (sorted,
  /// disjoint `[begin, end)` byte ranges, see `ChatTemplate::render_prompt`) hold client text.
  /// Inside a span no added token matches: the six structural tags (`<tool_call>`, `</tool_call>`,
  /// `<tool_response>`, `</tool_response>`, `<think>`, `</think>`) and the turn/media control
  /// tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<|vision_*|>`, `<|image_pad|>`,
  /// `<|video_pad|>`) spelled in a message are ordinary text, as the model's own encoder does for
  /// data (encoding_qwen4.py `_dt`, allow_special=False). Only the template's own tokens are
  /// special. `ARCJET_LITERAL_CONTROL_TEXT=0` restores the old behaviour (only the six tags
  /// literal). With no spans this equals `encode(text, true)`.
  /// T08: no token crosses the edge of a span, because the model's encoder tokenises client text and
  /// template text separately (`official_prompt_enabled()`).
  std::vector<uint32_t> encode_prompt(
      std::string_view text, const std::vector<std::pair<size_t, size_t>>& literal_spans) const;

  /// Decodes a sequence of token IDs back into a UTF-8 string.
  std::string decode(const std::vector<uint32_t>& tokens,
                     bool skip_special_tokens = true) const;

  /// Returns raw unvalidated bytes for a single token (used by `StreamingDetokenizer`).
  std::string decode_token_raw_bytes(uint32_t token_id,
                                     bool skip_special_tokens = true) const;

  bool is_special_token(uint32_t token_id) const noexcept;
  /// True for added tokens (structural tags such as `<tool_call>`, plus every special token).
  bool is_added_token(uint32_t token_id) const noexcept;
  bool is_stop_token(uint32_t token_id) const noexcept;
  std::optional<uint32_t> token_to_id(std::string_view token) const;

  size_t vocab_size() const noexcept { return vocab_count_; }
  const std::vector<uint32_t>& stop_tokens() const noexcept { return stop_tokens_; }
  void set_stop_tokens(std::vector<uint32_t> stops) { stop_tokens_ = std::move(stops); }

 private:
  struct TokenEntry {
    std::string raw_bytes;
    bool is_special = false;
    bool is_added = false;
    bool present = false;
  };

  struct AddedToken {
    std::string content;
    uint32_t id = 0;
    bool is_special = false;
    bool structural_tag = false;  // one of the six tags; set by finalize_tables()
  };

  struct MergeResult {
    uint32_t rank = 0;
    uint32_t merged_id = 0;
  };

  struct FlatMergeSlot {
    uint64_t key = 0;
    uint32_t rank = 0;
    uint32_t merged_id = 0;
    bool occupied = false;
  };

  struct ResyncPoint {
    size_t char_off = 0;
    size_t tok_off = 0;
    bool inside_literal = false;
    bool is_structural = false;
  };

  struct PrefixCacheState;
  struct PieceCacheState;

  void init_byte_tables();
  void encode_normal_text(std::string_view text, std::vector<uint32_t>& out,
                          size_t base_char_off = 0,
                          std::vector<ResyncPoint>* resync_out = nullptr,
                          size_t* tokens_since_resync = nullptr) const;
  void encode_bpe_piece(std::string_view piece, std::vector<uint32_t>& out) const;
  void finalize_tables();
  std::vector<uint32_t> encode_impl(std::string_view text, bool parse_special,
                                    const std::vector<std::pair<size_t, size_t>>* literal,
                                    bool use_prefix_cache) const;
  const FlatMergeSlot* find_merge(uint32_t left_id, uint32_t right_id) const noexcept;

  const TokenEntry* find_entry(uint32_t token_id) const noexcept;

  std::array<uint32_t, 256> byte_to_token_id_{};
  std::array<bool, 256> byte_has_token_{};
  std::array<bool, 256> added_first_byte_{};
  std::vector<char> added_first_chars_;
  size_t max_added_len_ = 0;

  std::unordered_map<std::string, uint32_t> token_to_id_;
  std::vector<TokenEntry> dense_tokens_;
  std::unordered_map<uint32_t, TokenEntry> sparse_tokens_;
  std::unordered_map<uint64_t, MergeResult> merges_;
  std::vector<FlatMergeSlot> flat_merges_;
  uint64_t flat_merge_mask_ = 0;
  uint64_t vocab_uid_ = 0;
  std::vector<AddedToken> added_tokens_;
  std::vector<uint32_t> stop_tokens_ = {Qwen4Config::im_end_token_id,
                                        Qwen4Config::eos_token_id};
  bool single_digit_split_ = true;
  size_t vocab_count_ = 0;
  std::shared_ptr<PrefixCacheState> prefix_cache_;
  std::shared_ptr<PieceCacheState> piece_cache_;
};

/// Incremental UTF-8 streaming detokenizer that buffers incomplete multi-byte codepoints
/// across token boundaries so SSE chunks never emit split codepoints or spurious U+FFFD.
class StreamingDetokenizer {
 public:
  explicit StreamingDetokenizer(const BpeTokenizer& tokenizer,
                                bool skip_special_tokens = true)
      : tokenizer_(tokenizer), skip_special_tokens_(skip_special_tokens) {}

  std::string push_token(uint32_t token_id);
  std::string flush();
  void reset();

 private:
  const BpeTokenizer& tokenizer_;
  bool skip_special_tokens_;
  std::string pending_bytes_;
};

}  // namespace arcjet::server
