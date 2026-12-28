#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace arcjet::server {

/// Tracks whether assistant text is currently inside Markdown code: an inline span (`` `x` ``,
/// ``` ``x`` ```) or a fenced block (a run of three or more backticks).
///
/// Deploy #4.2 (2026-12-11): a `<tool_call>` (or `<think>`) the model writes while quoting code
/// ("the literal text `<tool_call>`", a pasted parser test inside a ``` block) is text, not a call. The stream parser
/// and the T19 grammar guard both consult this tracker over the same assistant bytes so they always
/// agree on whether a tag opens a call. Deliberate simplifications (keep both callers identical):
///  - an inline span never crosses a newline, so a stray backtick cannot swallow a later real call;
///  - backticks inside a fence only matter as the closing fence (any run of >= 3);
///  - the state is not reset after a call: a recovered text-spelled call whose arguments hold an
///    unmatched ``` leaves the rest of that reply "inside code" (both sides agree; the guard cannot
///    know a spelled block was recovered, so neither side resets).
/// Trivially copyable (3 bytes) so the guard can copy it inside its per-token lookahead state.
class CodeQuoteTracker {
 public:
  void feed(char c) noexcept {
    if (c == '`') {
      if (run_ < 255) ++run_;
      return;
    }
    end_run();
    if (c == '\n') inline_run_ = 0;
  }
  void feed(std::string_view s) noexcept {
    for (char c : s) feed(c);
  }

  /// True when a tag arriving now would sit inside code. A pending backtick run counts as ended
  /// (so "`" immediately followed by the tag is quoted).
  bool quoted() const noexcept {
    CodeQuoteTracker t = *this;
    t.end_run();
    return t.fence_ || t.inline_run_ != 0;
  }

  /// The last character was a backtick.
  bool after_backtick() const noexcept { return run_ != 0; }

  /// A token shown as text that holds no backtick and no newline (an added tag token such as
  /// `<tool_response>` left as text): it only ends the current backtick run.
  void separator() noexcept { end_run(); }

  void reset() noexcept { *this = CodeQuoteTracker{}; }

 private:
  void end_run() noexcept {
    const uint8_t r = run_;
    run_ = 0;
    if (r == 0) return;
    if (fence_) {
      if (r >= 3) fence_ = false;
    } else if (inline_run_ != 0) {
      if (r == inline_run_) inline_run_ = 0;
    } else if (r >= 3) {
      fence_ = true;
    } else {
      inline_run_ = r;
    }
  }

  bool fence_ = false;
  uint8_t inline_run_ = 0;  // length of the backtick run that opened the inline span; 0 = none
  uint8_t run_ = 0;         // backticks seen in a row, not yet classified
};

/// A `<tool_call>` tag token directly after a backtick may be quoted even when `CodeQuoteTracker` has
/// lost count (a span cut in two by a misread `</think>`). The first character after the tag decides:
/// every real call goes on with a newline or `<`, possibly after blanks, so no real call is refused.
enum class ToolTagUse : uint8_t { Undecided, Call, Text };
inline ToolTagUse tool_tag_use(char next) noexcept {
  if (next == ' ' || next == '\t') return ToolTagUse::Undecided;
  return (next == '\n' || next == '\r' || next == '<' || next == '{') ? ToolTagUse::Call
                                                                      : ToolTagUse::Text;
}

/// Decides whether a `</think>` inside the reasoning is a quotation (`` `</think>` ``) or the real end
/// of thinking (v2.0 T04, #211). The stream parser and the constraints feed it the same reasoning
/// bytes, so they agree on where thinking ends.
///
/// Quoted means: a run of one or two backticks that opens an inline span sits directly before the tag
/// (or before a `<think>` whose pair the tag closes, on the same line) and an equal run sits directly
/// after it. Everything else ends thinking: leaking a little reasoning is better than losing the
/// answer. The runs after the tag need lookahead, so a possible quotation is `pending()` until the next
/// characters (or the end of the stream) decide it.
/// Trivially copyable so constraints can copy it inside their per-token lookahead state.
class ThinkCloseTracker {
 public:
  enum class Verdict : uint8_t { Pending, Quoted, Closed };

  void feed(char c) noexcept {
    if (c == '`') {
      if (run_ == 0) before_run_ = last_;
      if (run_ < 255) ++run_;
      pair_pos_ = 0;
    } else {
      if (run_ != 0) {
        if (c == kThinkOpen[0] && at_opener()) {
          pair_pos_ = 1;
          pair_run_ = run_;
        }
        end_run(run_);
        run_ = 0;
      } else if (pair_pos_ != 0 && pair_pos_ < kThinkOpen.size()) {
        pair_pos_ = (c == kThinkOpen[pair_pos_]) ? static_cast<uint8_t>(pair_pos_ + 1) : uint8_t{0};
      }
      if (c == '\n') {  // inline spans never cross a line
        num_open_ = 0;
        overflow_ = false;
        pair_pos_ = 0;
      }
    }
    last_ = c;
  }
  void feed(std::string_view s) noexcept {
    for (char c : s) feed(c);
  }

  /// `</think>` arrived. False: it ends thinking. True: now `pending()`.
  bool on_close_tag() noexcept {
    after_ = 0;
    if (at_opener()) {
      need_ = run_;
    } else if (pair_pos_ == kThinkOpen.size()) {
      need_ = pair_run_;
    }
    return pending();
  }
  bool pending() const noexcept { return need_ != 0; }

  /// Next character after a pending tag. A backtick is consumed (`backticks_after()` counts it); any
  /// other character is not, and the caller handles it as reasoning (Quoted) or answer (Closed).
  Verdict step(char c) noexcept {
    if (c != '`') return at_boundary_and_settle();
    if (++after_ <= need_) return Verdict::Pending;
    return Verdict::Closed;
  }
  /// Verdict when nothing but a control token or the end of the stream follows a pending tag.
  Verdict at_boundary() const noexcept {
    return after_ == need_ ? Verdict::Quoted : Verdict::Closed;
  }
  Verdict at_boundary_and_settle() noexcept {
    const Verdict v = at_boundary();
    if (v == Verdict::Quoted) {
      end_run(need_);  // the span opened and closed
      need_ = 0;
      run_ = 0;
      pair_pos_ = 0;
      last_ = '`';
    }
    return v;
  }
  /// Pending after a first closing backtick, and only another one can complete the quotation.
  bool needs_backtick() const noexcept { return pending() && after_ != 0 && after_ < need_; }
  /// Backticks consumed since the pending tag; still valid after a verdict until `reset()`.
  uint8_t backticks_after() const noexcept { return after_; }

  void reset() noexcept { *this = ThinkCloseTracker{}; }

 private:
  static constexpr std::string_view kThinkOpen = "<think>";

  /// The current run opens a span: it is not the closing run of an earlier one on this line.
  bool at_opener() const noexcept {
    return (run_ == 1 || run_ == 2) && !overflow_ && find_open(run_) == num_open_ &&
           may_precede_opener(before_run_);
  }
  uint8_t find_open(uint8_t len) const noexcept {
    uint8_t i = 0;
    while (i < num_open_ && open_[i] != len) ++i;
    return i;
  }
  /// Markdown pairing: a run closes the earliest unmatched run of the same length, and whatever was
  /// unmatched in between is code. An unmatched run (a mentioned ```, an empty ``) hides nothing.
  void end_run(uint8_t len) noexcept {
    const uint8_t i = find_open(len);
    if (i < num_open_) {
      num_open_ = i;
    } else if (len != need_ && num_open_ < open_.size()) {
      open_[num_open_++] = len;
    } else if (len != need_) {
      overflow_ = true;  // too many different runs on one line: end thinking
    }
  }

  /// Second opinion on `at_opener()`: a run right after a word or a closing bracket closes a span.
  static bool may_precede_opener(char c) noexcept {
    const auto u = static_cast<unsigned char>(c);
    return u >= 0x80 || std::string_view(" \t\r\n([{\"'*_,:;/|=-").find(c) != std::string_view::npos;
  }

  uint8_t run_ = 0;                // current backtick run
  char last_ = '\n';
  char before_run_ = '\n';         // character before the current run
  std::array<uint8_t, 6> open_{};  // unmatched runs on this line, oldest first (distinct lengths)
  uint8_t num_open_ = 0;
  bool overflow_ = false;
  uint8_t pair_pos_ = 0;           // characters of `<think>` seen right after an opening run
  uint8_t pair_run_ = 0;           // that run
  uint8_t need_ = 0;               // pending: the run that must follow the tag
  uint8_t after_ = 0;
};

}  // namespace arcjet::server
