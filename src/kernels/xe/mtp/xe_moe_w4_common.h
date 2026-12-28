#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

#include "arcjet/xe_dispatch.h"

namespace arcjet::xe::mtp::detail_moe_w4 {

inline bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    unsigned char ca = static_cast<unsigned char>(a[i]);
    unsigned char cb = static_cast<unsigned char>(b[i]);
    if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
    if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb - 'A' + 'a');
    if (ca != cb) return false;
  }
  return true;
}

inline bool ascii_digits_only(std::string_view s) noexcept {
  if (s.empty()) return false;
  for (char ch : s) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c < '0' || c > '9') return false;
  }
  return true;
}

struct SwitchState {
  bool on = false;
  bool unrecognized = false;
  std::string raw;
};

inline SwitchState parse_env_bool_default_on(const char* env_name) {
  SwitchState st;
  const char* v = std::getenv(env_name);
  st.raw = (v != nullptr) ? v : "";
  if (st.raw.empty() || ascii_iequals(st.raw, "1") || ascii_iequals(st.raw, "true") ||
      ascii_iequals(st.raw, "on")) {
    st.on = true;
  } else if (!ascii_iequals(st.raw, "0") && !ascii_iequals(st.raw, "false") &&
             !ascii_iequals(st.raw, "off")) {
    st.unrecognized = true;
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized %s='%s' "
                 "(expected 1/true/on or 0/false/off; default on); staying off\n",
                 env_name, st.raw.c_str());
  }
  return st;
}

inline const char* dtype_label(ArcjetDType dt) noexcept {
  switch (dt) {
    case ArcjetDType::FP32: return "FP32";
    case ArcjetDType::FP16_XE: return "FP16_XE";
    case ArcjetDType::W8_XE: return "W8_XE";
    case ArcjetDType::Q8_0_XE: return "Q8_0_XE";
    case ArcjetDType::W4_XE: return "W4_XE";
    case ArcjetDType::IQ4_XS_XE: return "IQ4_XS_XE";
    case ArcjetDType::Q4_K_XE: return "Q4_K_XE";
    case ArcjetDType::Q5_K_XE: return "Q5_K_XE";
    case ArcjetDType::Q6_K_XE: return "Q6_K_XE";
    case ArcjetDType::W6_XE: return "W6_XE";
    case ArcjetDType::W5_XE: return "W5_XE";
    default: return "OTHER";
  }
}

inline std::string view_label(const QuantMatrixView& W) {
  if (W.data == nullptr) return "missing";
  const uint32_t gs =
      (W.group_size == 0u && W.dtype == ArcjetDType::W4_XE) ? 32u : W.group_size;
  const char* zp_lbl = (W.dtype == ArcjetDType::W4_XE && W.scale_word_zp)
                           ? "swzp"
                           : (W.has_zero_point ? "asym" : "sym");
  char buf[128];
  std::snprintf(buf, sizeof(buf), "%s g%u %s %ux%u", dtype_label(W.dtype), gs, zp_lbl, W.rows,
                W.cols);
  return buf;
}

inline bool w4_g32(const QuantMatrixView& W,
                   uint32_t rows,
                   uint32_t cols,
                   bool zero_point,
                   uint64_t min_stride,
                   bool scale_word_zp = false) noexcept {
  return W.data != nullptr && W.dtype == ArcjetDType::W4_XE &&
         (W.group_size == 32u || W.group_size == 0u) && W.has_zero_point == zero_point &&
         W.scale_word_zp == scale_word_zp && W.rows == rows && W.cols == cols &&
         W.expert_stride_bytes >= min_stride && (W.expert_stride_bytes & 63u) == 0u &&
         (reinterpret_cast<uintptr_t>(W.data) & 63u) == 0u;
}

}  // namespace arcjet::xe::mtp::detail_moe_w4
