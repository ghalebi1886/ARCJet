#include "xe_w6_decode.h"

#include <array>
#include <atomic>

#include "xe_moe_w4_common.h"

namespace arcjet::xe::mtp {
namespace {

std::atomic<bool>& module_ready_flag() noexcept {
  static std::atomic<bool> ready{true};
  return ready;
}

bool active() noexcept { return w6_decode_enabled() && w6_decode_module_ready(); }

}  // namespace

const std::string& w6_decode_module_name() noexcept {
  static const std::string kName("xe_w6_decode");
  return kName;
}

bool w6_decode_enabled() noexcept {
  static const bool on = detail_moe_w4::parse_env_bool_default_on("ARCJET_DECODE_W6_FAST").on;
  return on;
}

bool w6_decode_module_ready() noexcept {
  return module_ready_flag().load(std::memory_order_acquire);
}

void set_w6_decode_module_ready(bool ready) noexcept {
  module_ready_flag().store(ready, std::memory_order_release);
}

const std::string* w6_decode_kernel_name(const QuantMatrixView& W, uint32_t M, uint32_t k_par) noexcept {
  static const std::array<std::string, 7> kPair = {
      "w6_decode_pair_m2", "w6_decode_pair_m3", "w6_decode_pair_m4", "w6_decode_pair_m5",
      "w6_decode_pair_m6", "w6_decode_pair_m7", "w6_decode_pair_m8"};
  static const std::array<std::string, 7> kSplit = {
      "w6_decode_split_m2", "w6_decode_split_m3", "w6_decode_split_m4", "w6_decode_split_m5",
      "w6_decode_split_m6", "w6_decode_split_m7", "w6_decode_split_m8"};
  if (M < kW6DecodeMinM || M > kW6DecodeMaxM || W.dtype != ArcjetDType::W6_XE || W.group_size != 32u ||
      !W.has_zero_point || W.rows == 0u || W.cols == 0u || (W.cols & 31u) != 0u || k_par == 0u ||
      k_par > 16u) {
    return nullptr;
  }
  if (k_par >= kW6DecodeSmallSplit && M <= 4u) return nullptr;
  const bool pair = (k_par == 1u && (W.cols & 63u) == 0u);
  return &(pair ? kPair : kSplit)[M - kW6DecodeMinM];
}

const std::string* hc_up_decode_kernel_name(const QuantMatrixView& W_up,
                                            uint32_t M,
                                            uint32_t hc_count,
                                            uint32_t hidden_size) noexcept {
  static const std::array<std::string, 3> kNames = {"hc_up_decode_w8_m2", "hc_up_decode_w8_m3",
                                                    "hc_up_decode_w8_m4"};
  const bool w8_g32 = (W_up.dtype == ArcjetDType::Q8_0_XE) ||
                      (W_up.dtype == ArcjetDType::W8_XE && (W_up.group_size == 0u || W_up.group_size == 32u));
  if (M < kW6DecodeMinM || M > kHcUpDecodeMaxM || !w8_g32 || W_up.has_zero_point || hc_count != 4u ||
      (hidden_size & 15u) != 0u || hidden_size < 1024u || W_up.rows != hc_count * hidden_size ||
      W_up.cols == 0u || (W_up.cols & 31u) != 0u) {
    return nullptr;
  }
  return &kNames[M - kW6DecodeMinM];
}

const std::string* select_w6_decode_kernel(const QuantMatrixView& W, uint32_t M, uint32_t k_par) noexcept {
  return active() ? w6_decode_kernel_name(W, M, k_par) : nullptr;
}

const std::string* select_hc_up_decode_kernel(const QuantMatrixView& W_up,
                                              uint32_t M,
                                              uint32_t hc_count,
                                              uint32_t hidden_size) noexcept {
  return active() ? hc_up_decode_kernel_name(W_up, M, hc_count, hidden_size) : nullptr;
}

}  // namespace arcjet::xe::mtp
