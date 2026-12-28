#pragma once

#include <cstdint>
#include <string>

#include "arcjet/xe_dispatch.h"

// Faster decode kernels for W6_XE and the W8_XE hyper-connection up projection (`xe_w6_decode.cl`). They replace the
// `mtp_small_m_matmul_w6_xe_*_v18` / `mtp_hc_up_mix_collapse_w8_xe` launch one for one: same arguments, same geometry, bit-identical
// results. Everything they do not cover stays on those kernels. `ARCJET_DECODE_W6_FAST` (default on, 0 = off) is read once per
// process, so cached PreRecordedCmdList graphs never mix the two.
namespace arcjet::xe::mtp {

inline constexpr uint32_t kW6DecodeMinM = 2u;
inline constexpr uint32_t kW6DecodeMaxM = 8u;
inline constexpr uint32_t kHcUpDecodeMaxM = 4u;
/// Small matrices split K this many ways (512x2048: 8). At M <= 4 the older kernels are as fast or faster there (measured 1-5 %).
inline constexpr uint32_t kW6DecodeSmallSplit = 8u;

/// AOT module that holds the kernels.
const std::string& w6_decode_module_name() noexcept;

bool w6_decode_enabled() noexcept;
bool w6_decode_module_ready() noexcept;
/// Cleared by `init()` when the module is not staged; tests use it to run the older kernels in the same process.
void set_w6_decode_module_ready(bool ready) noexcept;

/// Kernel for `C[M, N] = A[M, K] @ W[N, K]^T` launched with `k_par` sub-groups per row block, or nullptr when the
/// combination is not covered (M outside 2..8, not W6_XE g32 with zero point, K not a multiple of 32) or not faster (small matrices at M <= 4). Ignores the switch.
const std::string* w6_decode_kernel_name(const QuantMatrixView& W, uint32_t M, uint32_t k_par) noexcept;

/// Kernel for `hc_up_mix_collapse` or nullptr when not covered (M outside 2..4, not symmetric W8 g32, 4 streams, or a hidden size
/// for which the older kernel splits K). Ignores the switch.
const std::string* hc_up_decode_kernel_name(const QuantMatrixView& W_up,
                                            uint32_t M,
                                            uint32_t hc_count,
                                            uint32_t hidden_size) noexcept;

/// The two above, or nullptr while the switch is off or the module is missing.
const std::string* select_w6_decode_kernel(const QuantMatrixView& W, uint32_t M, uint32_t k_par) noexcept;
const std::string* select_hc_up_decode_kernel(const QuantMatrixView& W_up,
                                              uint32_t M,
                                              uint32_t hc_count,
                                              uint32_t hidden_size) noexcept;

}  // namespace arcjet::xe::mtp
