#pragma once

// Shared by the vision encoder tests and the NAS runner.

#include <unistd.h>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <string>

#include "test_harness.h"

namespace vision_test {

// $ARCJET_VISION_DATA, or ~/.cache/arcjet-vision-data.
inline std::string data_dir() {
  const char* env = std::getenv("ARCJET_VISION_DATA");
  if (env != nullptr && env[0] != '\0') return env;
  const char* home = std::getenv("HOME");
  return std::string(home != nullptr ? home : ".") + "/.cache/arcjet-vision-data";
}

// Path of visual.safetensors; skips the running test case when the file is not there.
inline std::string require_weights() {
  const std::string path = data_dir() + "/visual.safetensors";
  if (::access(path.c_str(), R_OK) != 0) {
    throw arcjet_test::Skipped("no readable vision weights at " + path +
                               " (set ARCJET_VISION_DATA to their folder)");
  }
  return path;
}

// Cosine of two rows; -1 when either holds a NaN or an infinity. A NaN result would pass
// unnoticed through std::min.
inline double row_cosine(const float* a, const float* b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  if (!std::isfinite(na) || !std::isfinite(nb) || !std::isfinite(dot)) return -1.0;
  if (na == 0.0 || nb == 0.0) return (na == nb) ? 1.0 : 0.0;
  return dot / std::sqrt(na * nb);
}

}  // namespace vision_test
