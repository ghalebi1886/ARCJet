#include "image_api.h"
#include "image_memory.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct Rng {
  uint64_t state;
  explicit Rng(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t next() {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  size_t range(size_t n) { return n == 0 ? 0 : static_cast<size_t>(next() % n); }
};

std::vector<uint8_t> read_bytes(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
  return data;
}

bool check_decode(const uint8_t* data, size_t size, uint64_t* decode_ok, uint64_t* decode_err,
                  uint64_t* pre_ok) {
  arcjet::vision::Image img;
  std::string error;
  // Decode with two different fills of new memory: equal output means that no
  // uninitialised memory reaches the picture.
  arcjet::vision::Image other;
  std::string other_error;
  arcjet::vision::detail::set_allocation_fill_for_tests(0xA5);
  const bool other_ok =
      arcjet::vision::decode_image(std::span<const uint8_t>(data, size), &other, &other_error);
  arcjet::vision::detail::set_allocation_fill_for_tests(0);
  const bool ok =
      arcjet::vision::decode_image(std::span<const uint8_t>(data, size), &img, &error);
  arcjet::vision::detail::set_allocation_fill_for_tests(-1);
  if (ok != other_ok || img.rgb != other.rgb) return false;
  if (ok) {
    ++*decode_ok;
    if (img.rgb.size() != static_cast<size_t>(img.width) * img.height * 3) return false;
    if (img.width == 0 || img.height == 0 ||
        img.width > arcjet::vision::kMaxImageDimension ||
        img.height > arcjet::vision::kMaxImageDimension) {
      return false;
    }
    if (static_cast<uint64_t>(img.width) * img.height > arcjet::vision::kMaxImagePixels) {
      return false;
    }
    if (static_cast<uint64_t>(img.width) * img.height <= 65536) {
      arcjet::vision::Patches p;
      std::string perr;
      if (arcjet::vision::preprocess_image(img, 256, 65536, &p, &perr)) {
        if (p.pixels.size() !=
            static_cast<size_t>(p.grid_t) * p.grid_h * p.grid_w *
                arcjet::vision::kPatchFloats) {
          return false;
        }
        ++*pre_ok;
      } else if (perr.empty()) {
        return false;
      }
    }
  } else {
    ++*decode_err;
    if (error.empty()) return false;
  }
  return true;
}

#ifdef ARCJET_VISION_LIBFUZZER
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  uint64_t a = 0, b = 0, c = 0;
  (void)check_decode(data, size, &a, &b, &c);
  return 0;
}
#else
}  // namespace

int main(int argc, char** argv) {
  uint64_t iterations = 1000;
  uint64_t seed = 0x12345678ull;
  std::string fixtures = ARCJET_VISION_FIXTURES;
  std::string extra;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--iterations" && i + 1 < argc) {
      iterations = std::strtoull(argv[++i], nullptr, 10);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = std::strtoull(argv[++i], nullptr, 10);
    } else if (arg == "--fixtures" && i + 1 < argc) {
      fixtures = argv[++i];
    } else if (arg == "--corpus" && i + 1 < argc) {
      extra = argv[++i];
    } else {
      std::fprintf(stderr,
                   "usage: %s [--iterations N] [--seed S] [--fixtures DIR] [--corpus DIR]\n",
                   argv[0]);
      return 2;
    }
  }
  std::vector<std::vector<uint8_t>> corpus;
  const auto inputs = std::filesystem::path(fixtures) / "inputs";
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(inputs, ec)) {
    if (!entry.is_regular_file()) continue;
    auto bytes = read_bytes(entry.path());
    if (!bytes.empty()) corpus.push_back(std::move(bytes));
  }
  if (!extra.empty()) {  // more seeds, e.g. from test_vision --dump-hostile DIR
    for (const auto& entry : std::filesystem::directory_iterator(extra, ec)) {
      auto bytes = entry.is_regular_file() ? read_bytes(entry.path()) : std::vector<uint8_t>{};
      if (!bytes.empty()) corpus.push_back(std::move(bytes));
    }
  }
  if (corpus.empty()) {
    std::fprintf(stderr, "no corpus files under %s\n", inputs.string().c_str());
    return 1;
  }
  Rng rng(seed);
  uint64_t decode_ok = 0, decode_err = 0, pre_ok = 0;
  constexpr size_t kMaxMutatedBytes = 256 * 1024;
  for (uint64_t it = 0; it < iterations; ++it) {
    std::vector<uint8_t> buf;
    if (rng.range(20) == 0) {
      buf.resize(rng.range(257));
      for (auto& b : buf) b = static_cast<uint8_t>(rng.next());
    } else {
      buf = corpus[rng.range(corpus.size())];
      const unsigned nmut = 1u + static_cast<unsigned>(rng.range(10));
      for (unsigned m = 0; m < nmut; ++m) {
        const unsigned kind = static_cast<unsigned>(rng.range(10));
        if (kind == 0 && !buf.empty()) {
          const size_t pos = rng.range(buf.size());
          buf[pos] ^= static_cast<uint8_t>(1u << rng.range(8));
        } else if (kind == 1 && !buf.empty()) {
          buf[rng.range(buf.size())] = static_cast<uint8_t>(rng.next());
        } else if (kind == 2 && !buf.empty()) {
          buf[rng.range(buf.size())] = 0;
        } else if (kind == 3 && !buf.empty()) {
          buf[rng.range(buf.size())] = 0xFF;
        } else if (kind == 4) {
          buf.resize(rng.range(buf.size() + 1));
        } else if (kind == 5 && !buf.empty()) {
          const size_t pos = rng.range(buf.size());
          const size_t len = std::min<size_t>(1 + rng.range(8), buf.size() - pos);
          buf.erase(buf.begin() + static_cast<long>(pos),
                    buf.begin() + static_cast<long>(pos + len));
        } else if (kind == 6 && buf.size() < kMaxMutatedBytes) {
          const size_t pos = rng.range(buf.size() + 1);
          const size_t len = 1 + rng.range(8);
          std::vector<uint8_t> ins(std::min(len, kMaxMutatedBytes - buf.size()));
          for (auto& b : ins) b = static_cast<uint8_t>(rng.next());
          buf.insert(buf.begin() + static_cast<long>(pos), ins.begin(), ins.end());
        } else if (kind == 7 && buf.size() >= 2) {
          const size_t pos = rng.range(buf.size());
          const size_t len = std::min<size_t>(1 + rng.range(16), buf.size() - pos);
          if (buf.size() + len <= kMaxMutatedBytes) {
            std::vector<uint8_t> seg(buf.begin() + static_cast<long>(pos),
                                     buf.begin() + static_cast<long>(pos + len));
            const size_t ins = rng.range(buf.size() + 1);
            buf.insert(buf.begin() + static_cast<long>(ins), seg.begin(), seg.end());
          }
        } else if (kind == 8 && !buf.empty()) {
          const auto& other = corpus[rng.range(corpus.size())];
          if (!other.empty()) {
            const size_t pos = rng.range(buf.size());
            const size_t opos = rng.range(other.size());
            const size_t len = std::min<size_t>(
                {1 + rng.range(32), other.size() - opos, kMaxMutatedBytes - buf.size()});
            buf.insert(buf.begin() + static_cast<long>(pos),
                       other.begin() + static_cast<long>(opos),
                       other.begin() + static_cast<long>(opos + len));
          }
        } else if (kind == 9 && !buf.empty()) {
          const size_t a = rng.range(buf.size());
          const size_t b = rng.range(buf.size());
          std::swap(buf[a], buf[b]);
        }
      }
    }
    if (!check_decode(buf.data(), buf.size(), &decode_ok, &decode_err, &pre_ok)) {
      std::fprintf(stderr, "fuzz invariant failed at iteration %llu (size=%zu)\n",
                   static_cast<unsigned long long>(it), buf.size());
      return 3;
    }
  }
  std::printf("fuzz: iterations=%llu decode_ok=%llu decode_err=%llu preprocess_ok=%llu corpus=%zu\n",
              static_cast<unsigned long long>(iterations),
              static_cast<unsigned long long>(decode_ok),
              static_cast<unsigned long long>(decode_err),
              static_cast<unsigned long long>(pre_ok), corpus.size());
  return 0;
}
#endif
