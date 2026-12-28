#pragma once
// Diagnostic only: counts kernel launches by name and barriers while armed (needs the --wrap link options).
#include <cstdint>
#include <map>
#include <string>

namespace arcjet::moe_probe {
struct LaunchCount {
  bool on = false;
  uint32_t barriers = 0;
  std::map<std::string, uint32_t> kernels;
};
LaunchCount& launch_count();
}  // namespace arcjet::moe_probe
