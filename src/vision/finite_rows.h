#pragma once

#include <cmath>
#include <cstddef>
#include <string>

#include "encoder.h"

namespace arcjet::vision {

// True when all `rows` output rows (Geometry::kOutWidth floats each) are finite; otherwise false
// with *error naming the first bad row. Both backends end encode() with it.
inline bool output_rows_finite(const float* out, size_t rows, std::string* error) {
  for (size_t i = 0; i < rows * Geometry::kOutWidth; ++i) {
    if (std::isfinite(out[i])) continue;
    if (error != nullptr) {
      *error = "encoder output has a non-finite value in row " + std::to_string(i / Geometry::kOutWidth);
    }
    return false;
  }
  return true;
}

}  // namespace arcjet::vision
