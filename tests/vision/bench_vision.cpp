#include "image_api.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                              std::istreambuf_iterator<char>());
}

double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

}  // namespace

int main(int argc, char** argv) {
  std::string image_path;
  uint32_t min_pixels = arcjet::vision::kDefaultMinPixels;
  uint32_t max_pixels = 16777216;
  int decode_iters = 50;
  int preprocess_iters = 20;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--image" && i + 1 < argc) {
      image_path = argv[++i];
    } else if (a == "--min" && i + 1 < argc) {
      min_pixels = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--max" && i + 1 < argc) {
      max_pixels = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--decode-iters" && i + 1 < argc) {
      decode_iters = std::atoi(argv[++i]);
    } else if (a == "--preprocess-iters" && i + 1 < argc) {
      preprocess_iters = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "usage: %s --image FILE [--min N] [--max N] [--decode-iters N] [--preprocess-iters N]\n", argv[0]);
      return 2;
    }
  }
  if (image_path.empty()) {
    std::fprintf(stderr, "--image is required\n");
    return 2;
  }
  const auto bytes = read_file(image_path);
  if (bytes.empty()) {
    std::fprintf(stderr, "cannot read %s\n", image_path.c_str());
    return 1;
  }
  arcjet::vision::Image img;
  std::string error;
  if (!arcjet::vision::decode_image(bytes, &img, &error)) {
    std::fprintf(stderr, "decode failed: %s\n", error.c_str());
    return 1;
  }
  arcjet::vision::Patches patches;
  if (!arcjet::vision::preprocess_image(img, min_pixels, max_pixels, &patches, &error)) {
    std::fprintf(stderr, "preprocess failed: %s\n", error.c_str());
    return 1;
  }
  std::vector<double> decode_ms;
  for (int i = 0; i < decode_iters; ++i) {
    auto t0 = Clock::now();
    arcjet::vision::Image tmp;
    std::string err;
    if (!arcjet::vision::decode_image(bytes, &tmp, &err)) return 1;
    auto t1 = Clock::now();
    decode_ms.push_back(ms_between(t0, t1));
  }
  std::vector<double> pre_ms;
  for (int i = 0; i < preprocess_iters; ++i) {
    auto t0 = Clock::now();
    arcjet::vision::Patches tmp;
    std::string err;
    if (!arcjet::vision::preprocess_image(img, min_pixels, max_pixels, &tmp, &err)) return 1;
    auto t1 = Clock::now();
    pre_ms.push_back(ms_between(t0, t1));
  }
  auto summarize = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    struct S { double min, median, mean; } s{v.front(), v[v.size() / 2], sum / v.size()};
    return s;
  };
  const auto ds = summarize(decode_ms);
  const auto ps = summarize(pre_ms);
  std::printf("image: %s (%ux%u), grid %ux%ux%u, patches=%zu\n", image_path.c_str(), img.width,
              img.height, patches.grid_t, patches.grid_h, patches.grid_w, patches.pixels.size() / 1536);
  std::printf("decode:     min=%.3f ms median=%.3f ms mean=%.3f ms (%d iters)\n", ds.min,
              ds.median, ds.mean, decode_iters);
  std::printf("preprocess: min=%.3f ms median=%.3f ms mean=%.3f ms (%d iters)\n", ps.min,
              ps.median, ps.mean, preprocess_iters);
  std::printf("total median: %.3f ms\n", ds.median + ps.median);
  return 0;
}
