#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "arcjet/repack_xe.h"
#include "arcjet/types.h"

namespace arcjet::pack {

/// One 256-weight `Q5_K_XE` superblock: `x ~= d * sc[i/32] * q[i] - dmin * m[i/32]`, `q` in 0..31.
/// `sc` and `m` use all 8 bits of the XE scale plane (GGUF itself only stores 6).
struct Q5KSuperblock {
  uint16_t d = 0;     // FP16 bits
  uint16_t dmin = 0;  // FP16 bits
  uint8_t sc[8]{};
  uint8_t m[8]{};
  uint8_t q[256]{};
};

/// One 256-weight `Q6_K_XE` superblock: `x ~= d * sc[i/16] * (q[i] - 32)`, `q` in 0..63.
struct Q6KSuperblock {
  uint16_t d = 0;  // FP16 bits
  int8_t sc[16]{};
  uint8_t q[256]{};
};

enum class KQuantFit {
  kAbsmax,  // Scale from the block's min/max only
  kSearch,  // Error-minimising scale search; never worse than kAbsmax on any superblock
};

/// Fits one superblock to `x[0..len)` (`len` <= 256, the rest is zero padding with zero weight).
/// `w` is an optional per-element importance; null means plain squared error.
void fit_q5_k_superblock(const float* x, const float* w, uint64_t len, KQuantFit fit,
                         Q5KSuperblock& out) noexcept;
void fit_q6_k_superblock(const float* x, const float* w, uint64_t len, KQuantFit fit,
                         Q6KSuperblock& out) noexcept;

/// Weighted squared error of the decoded superblock (with the FP16-rounded scales).
double superblock_error(const Q5KSuperblock& s, const float* x, const float* w,
                        uint64_t len) noexcept;
double superblock_error(const Q6KSuperblock& s, const float* x, const float* w,
                        uint64_t len) noexcept;

/// Writes `n * ceil(k/256)` row-major superblocks into the SG8 plane layout the kernels read.
Result<void> pack_q5_k_xe_superblocks(uint64_t n, uint64_t k, const Q5KSuperblock* blocks,
                                      std::vector<uint8_t>& dst);
Result<void> pack_q6_k_xe_superblocks(uint64_t n, uint64_t k, const Q6KSuperblock* blocks,
                                      std::vector<uint8_t>& dst);

/// FP32 `[n, k]` -> `Q5_K_XE` / `Q6_K_XE`. Uses `qopts.kquant_search`, `qopts.imatrix` and
/// `qopts.threads`; the output bytes do not depend on the thread count.
Result<void> quantize_f32_to_kquant_xe(ArcjetDType dtype, uint64_t n, uint64_t k, const float* src,
                                       std::vector<uint8_t>& dst, const QuantizeOptions& qopts);

/// Runs `fn(begin, end)` over `[0, n)` in chunks of `grain` on up to `threads` threads.
void parallel_chunks(uint32_t threads, uint64_t n, uint64_t grain,
                     const std::function<void(uint64_t, uint64_t)>& fn);

}  // namespace arcjet::pack
