#pragma once

// V07: the pictures of one chat request, as clients send them (OpenAI `image_url` parts, Anthropic
// `image` blocks). Nothing is ever fetched, guessed or dropped in silence, and a picture never refuses
// a request: one that cannot be used becomes a short note at its place, which the model reads
// (`[picture left out: truncated or malformed WebP container]`). Clients send the whole chat
// every time, so refusing it would end the chat. The note depends on the picture only: the prompt
// stays the same from turn to turn.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "chat_template.h"
#include "json.h"
#include "vision_service.h"

namespace arcjet::server {

/// More picture parts than this refuse the request, the one exception to "a picture never refuses": no
/// real chat gets there, and each part costs memory.
inline constexpr size_t kMaxPictureParts = 1000;
/// Usable pictures of one request, and how many are checked (decoded) at most to find them. Older ones
/// become notes, `kPictureBlock` at a time: the start of the prompt changes only at those steps.
inline constexpr size_t kMaxPicturesPerRequest = 20;
inline constexpr size_t kMaxCheckedPictures = 60;
inline constexpr size_t kPictureBlock = 10;

/// RFC 4648 base64: standard alphabet, padding required, zero trailing bits. ASCII whitespace (line
/// breaks) is skipped.
bool decode_base64(std::string_view text, std::vector<uint8_t>* out);

/// Takes the bytes out of `data:image/<type>[;param]*;base64,<data>`. False with the reason in `error`.
bool decode_picture_address(std::string_view url, std::vector<uint8_t>* out, std::string* error);

/// Bytes of a JSON text outside long stretches of base64: a cheap upper look at how much of a large
/// body is not picture data, before anything is parsed.
size_t bytes_outside_base64(std::string_view json) noexcept;

struct RequestPicture {
  std::string where;  ///< position in the request, e.g. `messages[2].content[0].content[1]`
  std::vector<uint8_t> bytes;
  bool low_detail = false;
  std::string note;        ///< not empty: left out, this text takes its place
  vision::PreparedPicture info;
  vision::VisionService::Rows rows;  ///< once encoded, or remembered from an earlier turn
  vision::Digest128 rows_key{};      ///< the engine's cache key of `rows`

  void leave_out(std::string_view why);
};

/// Which request format is being read: the names of the picture parts differ.
enum class PictureFormat : uint8_t { OpenAi, Anthropic };

/// Collects the pictures while a request is parsed.
class PictureSink {
 public:
  PictureSink(PictureFormat format, bool enabled) noexcept : format_(format), enabled_(enabled) {}

  /// True for a content part of any format that means a picture.
  static bool is_picture(const JsonValue& part) noexcept;

  /// Takes one picture part. Its place in the message text (`offset` bytes come before it) is added to
  /// `slots`. `allowed`: this message may hold pictures (user messages and tool results).
  void take(const JsonValue& part, const std::string& where, size_t offset, bool allowed,
            std::vector<PictureSlot>* slots);

  /// Writes the notes into the messages; `pictures` and the slots keep the usable pictures only.
  /// Logs one line for all pictures left out: where the newest were and why, never what the client wrote.
  void write_notes(std::vector<ChatMessage>& messages);

  std::vector<RequestPicture> pictures;
  /// There were more than `kMaxPictureParts`; the rest was not read. Refuse the request.
  bool too_many = false;
  /// Bytes of the request body that are picture data (base64).
  size_t body_bytes = 0;

 private:
  /// Fills `pic`; otherwise says why it cannot be used.
  std::string read(const JsonValue& part, RequestPicture* pic);

  PictureFormat format_;
  bool enabled_;
};

}  // namespace arcjet::server
