#pragma once

#include <cstddef>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "arcjet/types.h"
#include "ze_context.h"

namespace arcjet::runtime {

/// C++20 transparent hasher enabling zero-allocation `std::string_view` lookups on
/// `std::unordered_map<std::string, V, TransparentStringHash, std::equal_to<>>`.
struct TransparentStringHash {
  using is_transparent = void;
  size_t operator()(std::string_view sv) const noexcept {
    return std::hash<std::string_view>{}(sv);
  }
  size_t operator()(const std::string& s) const noexcept {
    return std::hash<std::string_view>{}(s);
  }
  size_t operator()(const char* s) const noexcept {
    return std::hash<std::string_view>{}(s ? std::string_view(s) : std::string_view{});
  }
};

/// Format `"<module_name>::<kernel_name>"` into a caller-supplied stack buffer with zero heap
/// allocations whenever `module_name.size() + 2 + kernel_name.size() <= stack_cap`, falling back
/// to `overflow_out` only for unusually long names.
inline std::string_view format_kernel_cache_key(std::string_view module_name,
                                                std::string_view kernel_name,
                                                char* stack_buf,
                                                size_t stack_cap,
                                                std::string& overflow_out) {
  const size_t mlen = module_name.size();
  const size_t klen = kernel_name.size();
  if (stack_buf != nullptr && stack_cap >= 2u && mlen <= stack_cap - 2u &&
      klen <= stack_cap - 2u - mlen) {
    if (mlen > 0u) std::memcpy(stack_buf, module_name.data(), mlen);
    stack_buf[mlen] = ':';
    stack_buf[mlen + 1u] = ':';
    if (klen > 0u) std::memcpy(stack_buf + mlen + 2u, kernel_name.data(), klen);
    return std::string_view(stack_buf, mlen + 2u + klen);
  }
  overflow_out.clear();
  overflow_out.reserve(mlen + 2u + klen);
  overflow_out.append(module_name);
  overflow_out.append("::");
  overflow_out.append(kernel_name);
  return std::string_view(overflow_out);
}

#ifndef ARCJET_OCLOC_DEVICE_STR
#define ARCJET_OCLOC_DEVICE_STR "arl-h"
#endif

/// Loader & cache for AOT-compiled native Xe kernel modules (`ocloc -device <target>`).
class ZeModuleCache {
 public:
  ZeModuleCache() = default;
  ~ZeModuleCache();

  ZeModuleCache(const ZeModuleCache&) = delete;
  ZeModuleCache& operator=(const ZeModuleCache&) = delete;

  Result<void> init(ZeContext* ctx,
                    const std::string& device_suffix = ARCJET_OCLOC_DEVICE_STR);
  void add_search_dir(const std::string& dir);
  void shutdown() noexcept;

  /// Load `<module_name>_<device_suffix>.bin` via `zeModuleCreate(ZE_MODULE_FORMAT_NATIVE)`.
  Result<void> load_module(const std::string& module_name);

  /// Load a native `.bin` directly from an explicit path under `module_name`.
  Result<void> load_module_from_file(const std::string& module_name, const std::string& path);

  /// Where `load_module` finds the file of a module; empty = nowhere. Needs `init`, no device.
  std::string resolve_module_path(const std::string& module_name) const;

#ifdef ARCJET_ENABLE_GPU
  /// Retrieve (or create and cache) a kernel handle from a loaded module.
  /// Zero heap allocations on cache hit via transparent `std::string_view` lookup.
  Result<ze_kernel_handle_t> get_kernel(std::string_view module_name,
                                        std::string_view kernel_name);
#endif

  /// Kernel-binary search directories in priority order (used for the SSD cache numerics_rev).
  const std::vector<std::string>& search_dirs() const noexcept { return search_dirs_; }

 private:

  ZeContext* ctx_ = nullptr;
  std::string device_suffix_ = ARCJET_OCLOC_DEVICE_STR;
  std::vector<std::string> search_dirs_;

#ifdef ARCJET_ENABLE_GPU
  std::unordered_map<std::string, ze_module_handle_t, TransparentStringHash, std::equal_to<>>
      modules_;
  std::unordered_map<std::string, ze_kernel_handle_t, TransparentStringHash, std::equal_to<>>
      kernels_;
#endif
};

}  // namespace arcjet::runtime
