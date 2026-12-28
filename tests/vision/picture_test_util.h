#pragma once
// Shared by the picture-service and picture-request tests: small real pictures made in memory, and an
// encoder that answers at once and writes down what happened to it.

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "vision_service.h"

namespace arcjet_test {

/// A 24-bit BMP of one colour (with a different first pixel, so `seed` changes the bytes).
inline std::vector<uint8_t> make_bmp(uint32_t w, uint32_t h, uint8_t seed) {
  const uint32_t stride = (w * 3u + 3u) & ~3u;
  const uint32_t data = stride * h;
  std::vector<uint8_t> b(54u + data, seed);
  auto le = [&b](size_t at, uint32_t v, int n) {
    for (int i = 0; i < n; ++i) b[at + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i));
  };
  b[0] = 'B';
  b[1] = 'M';
  le(2, 54u + data, 4);
  le(6, 0u, 4);
  le(10, 54u, 4);
  le(14, 40u, 4);
  le(18, w, 4);
  le(22, h, 4);
  le(26, 1u, 2);
  le(28, 24u, 2);
  for (size_t i = 30; i < 54; ++i) b[i] = 0;
  le(34, data, 4);
  return b;
}

/// A black and white BMP: a Full HD picture in 260 KB. `seed` changes the colours.
inline std::vector<uint8_t> make_bmp1(uint32_t w, uint32_t h, uint8_t seed) {
  const uint32_t stride = (w + 31u) / 32u * 4u;
  const uint32_t data = stride * h;
  std::vector<uint8_t> b(62u + data, 0u);
  auto le = [&b](size_t at, uint32_t v, int n) {
    for (int i = 0; i < n; ++i) b[at + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i));
  };
  b[0] = 'B';
  b[1] = 'M';
  le(2, 62u + data, 4);
  le(10, 62u, 4);
  le(14, 40u, 4);
  le(18, w, 4);
  le(22, h, 4);
  le(26, 1u, 2);
  le(28, 1u, 2);
  le(34, data, 4);
  le(46, 2u, 4);
  b[54] = b[55] = b[56] = seed;
  b[58] = b[59] = b[60] = 255u;
  return b;
}

/// A minimal valid lossless VP8L WebP of dimensions w x h (1..16384) filled with (r, g, b, a).
inline std::vector<uint8_t> make_webp(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b,
                                      uint8_t a = 255u, bool has_alpha = false) {
  std::vector<uint8_t> vp8l;
  uint32_t cur = 0;
  int nbits = 0;
  auto put = [&](uint32_t v, int n) {
    for (int i = 0; i < n; ++i) {
      cur |= ((v >> i) & 1u) << nbits;
      if (++nbits == 8) {
        vp8l.push_back(static_cast<uint8_t>(cur));
        cur = 0;
        nbits = 0;
      }
    }
  };
  put(0x2Fu, 8);
  put((w - 1u) & 0x3FFFu, 14);
  put((h - 1u) & 0x3FFFu, 14);
  put(has_alpha ? 1u : 0u, 1);
  put(0u, 3);  // version 0
  put(0u, 1);  // no transforms
  put(0u, 1);  // no color cache
  put(0u, 1);  // no meta-Huffman
  for (uint8_t sym : {g, r, b, a, uint8_t{0}}) {
    put(1u, 1);  // simple prefix code
    put(0u, 1);  // 1 symbol
    put(1u, 1);  // 8-bit symbol
    put(sym, 8);
  }
  if (nbits != 0) vp8l.push_back(static_cast<uint8_t>(cur));

  const uint32_t clen = static_cast<uint32_t>(vp8l.size());
  const uint32_t pad = clen & 1u;
  const uint32_t riff_size = 4u + 8u + clen + pad;
  std::vector<uint8_t> out;
  out.reserve(8u + riff_size);
  auto le32 = [&](uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
  };
  out.insert(out.end(), {'R', 'I', 'F', 'F'});
  le32(riff_size);
  out.insert(out.end(), {'W', 'E', 'B', 'P', 'V', 'P', '8', 'L'});
  le32(clen);
  out.insert(out.end(), vp8l.begin(), vp8l.end());
  if (pad) out.push_back(0u);
  return out;
}

inline std::string base64(const std::vector<uint8_t>& in) {
  static const char* abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((in.size() + 2u) / 3u * 4u);
  for (size_t i = 0; i < in.size(); i += 3u) {
    const size_t n = std::min<size_t>(3u, in.size() - i);
    uint32_t v = static_cast<uint32_t>(in[i]) << 16u;
    if (n > 1u) v |= static_cast<uint32_t>(in[i + 1u]) << 8u;
    if (n > 2u) v |= in[i + 2u];
    out.push_back(abc[v >> 18u]);
    out.push_back(abc[(v >> 12u) & 63u]);
    out.push_back(n > 1u ? abc[(v >> 6u) & 63u] : '=');
    out.push_back(n > 2u ? abc[v & 63u] : '=');
  }
  return out;
}

/// What the mock encoders of one test share. Outlives every encoder.
struct EncoderLog {
  std::atomic<int> opens{0};
  std::atomic<int> closes{0};
  std::atomic<int> encodes{0};    ///< started
  std::atomic<int> finished{0};
  std::atomic<int> cancelled{0};
  std::atomic<int> running{0};
  std::atomic<int> most_running{0};
  std::atomic<bool> fail_open{false};
  std::atomic<bool> fail_encode{false};
  std::atomic<bool> bad_numbers{false};
  std::atomic<bool> encode_out_of_memory{false};
  std::atomic<int> launches{4};   ///< per encode
  std::atomic<int> launch_ms{0};
  std::atomic<bool> hold{false};  ///< keep launching until released or cancelled
  std::function<void()> on_launch;  ///< runs inside every launch (set before the first encode)
  std::string backend = "mock";

  std::atomic<int> decodes{0};    ///< started
  std::atomic<int> decoding{0};
  std::atomic<int> most_decoding{0};
  std::atomic<bool> hold_decode{false};  ///< a decode that started waits until released
  std::atomic<bool> decode_out_of_memory{false};
};

class MockEncoder final : public arcjet::vision::Encoder {
 public:
  explicit MockEncoder(std::shared_ptr<EncoderLog> log) : log_(std::move(log)) { ++log_->opens; }
  ~MockEncoder() override { ++log_->closes; }

  /// The value of every float the encoder returns for these pixels.
  static float value_of(const float* pixels) { return pixels[0] + 2.0f; }

  bool encode(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, float* out,
              std::string* error, const std::function<bool()>& yield) override {
    ++log_->encodes;
    const int now = ++log_->running;
    if (now > log_->most_running) log_->most_running = now;
    struct Leave {
      std::atomic<int>& n;
      ~Leave() { --n; }
    } leave{log_->running};
    for (int i = 0; i < log_->launches || log_->hold; ++i) {
      if (yield && !yield()) {
        ++log_->cancelled;
        *error = "cancelled";
        return false;
      }
      if (log_->on_launch) log_->on_launch();
      std::this_thread::sleep_for(std::chrono::milliseconds(log_->hold ? 1 : log_->launch_ms.load()));
    }
    if (log_->encode_out_of_memory) throw std::bad_alloc();
    if (log_->fail_encode) {
      *error = "device lost";
      return false;
    }
    const size_t n = static_cast<size_t>(grid_t) * grid_h * grid_w / 4u * arcjet::vision::kHiddenSize;
    const float v = log_->bad_numbers ? std::numeric_limits<float>::quiet_NaN() : value_of(pixels);
    std::fill(out, out + n, v);
    ++log_->finished;
    return true;
  }
  const char* backend() const override { return log_->backend.c_str(); }

 private:
  std::shared_ptr<EncoderLog> log_;
};

/// A small file standing in for visual.safetensors (only its existence and size matter here).
class TempWeights {
 public:
  TempWeights() {
    char name[] = "/tmp/arcjet_v07_XXXXXX";
    const int fd = ::mkstemp(name);
    if (fd >= 0) ::close(fd);
    path_ = name;
    std::ofstream(path_) << "weights";
  }
  ~TempWeights() { std::remove(path_.c_str()); }
  TempWeights(const TempWeights&) = delete;
  TempWeights& operator=(const TempWeights&) = delete;
  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

inline arcjet::vision::VisionServiceConfig mock_vision_config(
    const TempWeights& weights, const std::shared_ptr<EncoderLog>& log,
    const std::shared_ptr<std::atomic<uint64_t>>& free_bytes) {
  arcjet::vision::VisionServiceConfig cfg;
  cfg.weights_path = weights.path();
  cfg.open_encoder = [log](const std::string&,
                           std::string* error) -> std::unique_ptr<arcjet::vision::Encoder> {
    if (log->fail_open) {
      *error = "no device";
      return nullptr;
    }
    return std::make_unique<MockEncoder>(log);
  };
  cfg.mem_available_bytes = [free_bytes] { return free_bytes->load(); };
  cfg.decode = [log](std::span<const uint8_t> bytes, arcjet::vision::Image* out, std::string* error) {
    ++log->decodes;
    const int now = ++log->decoding;
    if (now > log->most_decoding) log->most_decoding = now;
    while (log->hold_decode) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    --log->decoding;
    if (log->decode_out_of_memory) throw std::bad_alloc();
    return arcjet::vision::decode_image(bytes, out, error);
  };
  return cfg;
}

}  // namespace arcjet_test
