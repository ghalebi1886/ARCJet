#pragma once

#include <cstddef>
#include <cstdint>

#include "arcjet/types.h"

namespace arcjet::runtime {

/// Dequantize a single Engram row of `n` elements (multiple of 32) from `src` into `dst`.
/// Uses AVX2 + F16C on x86_64 CPUs when supported at runtime, with exact scalar fallback.
bool engram_dequant_row(ArcjetDType dtype, const uint8_t* src, float* dst, size_t n) noexcept;

}  // namespace arcjet::runtime
