// Sketch for ADR-0010 section 5. Header only, not part of the build. V03 owns the loader
// (Encoder::open); this file fixes the switch and the file contract.

#pragma once

#include <cstdint>
#include <string>

namespace arcjet::vision {

/// Environment variable holding the path of the vision sidecar.
inline constexpr const char* kVisionEnv = "ARCJET_VISION";

/// The off switch. Unset, empty or "0" means off: no sidecar is opened, no device buffer is
/// allocated, no span list exists and every chunk plan is Legacy. Read once at model load.
inline bool vision_enabled(const char* env_value) noexcept {
  if (env_value == nullptr || env_value[0] == '\0') return false;
  if (env_value[0] == '0' && env_value[1] == '\0') return false;
  return true;
}

/// What the sidecar is: a standard safetensors file holding the 333 `model.visual.*` BF16
/// tensors (0.9 GB) with config.json beside it. The live .arcjet model pack is never
/// modified and never carries vision tensors (packer.cpp:1158-1161 drops them).
struct SidecarInfo {
  std::string path;         ///< value of ARCJET_VISION
  uint32_t tensor_count = 333u;
  uint64_t bytes = 0ull;    ///< file size, checked before any allocation
  bool enabled = false;
};

}  // namespace arcjet::vision
