#include "ze_module.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace arcjet::runtime {

namespace {

std::string get_executable_dir() {
#if defined(__linux__)
  char buf[4096] = {};
  const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n > 0) {
    buf[n] = '\0';
    return std::filesystem::path(buf).parent_path().string();
  }
#endif
  return {};
}

}  // namespace

ZeModuleCache::~ZeModuleCache() {
  shutdown();
}

Result<void> ZeModuleCache::init(ZeContext* ctx, const std::string& device_suffix) {
  if (!ctx) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "ZeModuleCache: null ZeContext");
  }
  ctx_ = ctx;
  device_suffix_ = device_suffix;
  search_dirs_.clear();

  if (const char* env_dir = std::getenv("ARCJET_XE_BIN_DIR"); env_dir && env_dir[0] != '\0') {
    search_dirs_.push_back(env_dir);
  }
#ifdef ARCJET_DEFAULT_XE_BIN_DIR
  search_dirs_.push_back(ARCJET_DEFAULT_XE_BIN_DIR);
#endif
  const std::string exe_dir = get_executable_dir();
  if (!exe_dir.empty()) {
    namespace fs = std::filesystem;
    fs::path p(exe_dir);
    search_dirs_.push_back((p / "xe_bins").string());
    search_dirs_.push_back((p.parent_path() / "xe_bins").string());
    search_dirs_.push_back((p.parent_path().parent_path() / "xe_bins").string());
    search_dirs_.push_back((p.parent_path().parent_path().parent_path() / "xe_bins").string());
  }
  search_dirs_.push_back("xe_bins");
  return Result<void>::Ok();
}

void ZeModuleCache::add_search_dir(const std::string& dir) {
  if (!dir.empty()) {
    search_dirs_.insert(search_dirs_.begin(), dir);
  }
}

void ZeModuleCache::shutdown() noexcept {
#ifdef ARCJET_ENABLE_GPU
  for (auto& kv : kernels_) {
    if (kv.second) zeKernelDestroy(kv.second);
  }
  kernels_.clear();
  for (auto& kv : modules_) {
    if (kv.second) zeModuleDestroy(kv.second);
  }
  modules_.clear();
#endif
  ctx_ = nullptr;
}

std::string ZeModuleCache::resolve_module_path(const std::string& module_name) const {
  namespace fs = std::filesystem;
  const std::string fname_dev = module_name + "_" + device_suffix_ + ".bin";
  const std::string fname_plain = module_name + ".bin";
  std::error_code ec;
  for (const auto& dir : search_dirs_) {
    fs::path p1 = fs::path(dir) / fname_dev;
    if (fs::exists(p1, ec)) return p1.string();
    fs::path p2 = fs::path(dir) / fname_plain;
    if (fs::exists(p2, ec)) return p2.string();
  }
  return {};
}

Result<void> ZeModuleCache::load_module(const std::string& module_name) {
#ifndef ARCJET_ENABLE_GPU
  (void)module_name;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (modules_.find(module_name) != modules_.end()) {
    return Result<void>::Ok();
  }
  const std::string path = resolve_module_path(module_name);
  if (path.empty()) {
    std::ostringstream oss;
    oss << "AOT kernel binary not found for module '" << module_name << "' (suffix '"
        << device_suffix_ << "')";
    return Result<void>::Err(ErrorCode::IO_ERROR, oss.str());
  }
  return load_module_from_file(module_name, path);
#endif
}

Result<void> ZeModuleCache::load_module_from_file(const std::string& module_name,
                                                  const std::string& path) {
#ifndef ARCJET_ENABLE_GPU
  (void)module_name;
  (void)path;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!ctx_ || !ctx_->is_initialized()) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "ZeModuleCache: ZeContext not initialized");
  }
  if (modules_.find(module_name) != modules_.end()) {
    return Result<void>::Ok();
  }

  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "Failed to open AOT kernel bin: " + path);
  }
  const std::streamsize sz = ifs.tellg();
  if (sz <= 0) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Empty AOT kernel bin: " + path);
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> binary(static_cast<size_t>(sz));
  if (!ifs.read(reinterpret_cast<char*>(binary.data()), sz)) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "Failed to read AOT kernel bin: " + path);
  }

  ze_module_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
  desc.format = ZE_MODULE_FORMAT_NATIVE;
  desc.inputSize = binary.size();
  desc.pInputModule = binary.data();

  ze_module_handle_t mod = nullptr;
  ze_module_build_log_handle_t build_log = nullptr;
  const ze_result_t rc = zeModuleCreate(ctx_->context(), ctx_->device(), &desc, &mod, &build_log);
  if (rc != ZE_RESULT_SUCCESS) {
    std::string log_str;
    if (build_log) {
      size_t log_sz = 0;
      if (zeModuleBuildLogGetString(build_log, &log_sz, nullptr) == ZE_RESULT_SUCCESS &&
          log_sz > 1) {
        log_str.resize(log_sz);
        zeModuleBuildLogGetString(build_log, &log_sz, log_str.data());
      }
      zeModuleBuildLogDestroy(build_log);
    }
    std::ostringstream oss;
    oss << "zeModuleCreate(NATIVE) failed for '" << path << "' rc=0x" << std::hex
        << static_cast<uint32_t>(rc);
    if (!log_str.empty()) oss << " log: " << log_str;
    return Result<void>::Err(ErrorCode::GPU_ERROR, oss.str());
  }
  if (build_log) {
    zeModuleBuildLogDestroy(build_log);
  }
  modules_[module_name] = mod;
  return Result<void>::Ok();
#endif
}

#ifdef ARCJET_ENABLE_GPU
Result<ze_kernel_handle_t> ZeModuleCache::get_kernel(std::string_view module_name,
                                                     std::string_view kernel_name) {
  char key_buf[256];
  std::string key_overflow;
  const std::string_view key =
      format_kernel_cache_key(module_name, kernel_name, key_buf, sizeof(key_buf), key_overflow);
  auto it = kernels_.find(key);
  if (it != kernels_.end()) {
    return Result<ze_kernel_handle_t>::Ok(it->second);
  }
  auto mit = modules_.find(module_name);
  if (mit == modules_.end()) {
    const std::string mod_str(module_name);
    auto lr = load_module(mod_str);
    if (!lr.ok()) {
      return Result<ze_kernel_handle_t>::Err(lr.error(), lr.message());
    }
    mit = modules_.find(module_name);
  }
  char kname_buf[256];
  std::string kname_overflow;
  const char* kname_cstr = nullptr;
  if (kernel_name.size() < sizeof(kname_buf)) {
    if (!kernel_name.empty()) {
      std::memcpy(kname_buf, kernel_name.data(), kernel_name.size());
    }
    kname_buf[kernel_name.size()] = '\0';
    kname_cstr = kname_buf;
  } else {
    kname_overflow.assign(kernel_name);
    kname_cstr = kname_overflow.c_str();
  }
  ze_kernel_desc_t kdesc{};
  kdesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
  kdesc.pKernelName = kname_cstr;
  ze_kernel_handle_t kern = nullptr;
  const ze_result_t rc = zeKernelCreate(mit->second, &kdesc, &kern);
  if (rc != ZE_RESULT_SUCCESS) {
    std::ostringstream oss;
    oss << "zeKernelCreate failed for '" << key << "' rc=0x" << std::hex
        << static_cast<uint32_t>(rc);
    return Result<ze_kernel_handle_t>::Err(ErrorCode::GPU_ERROR, oss.str());
  }
  kernels_.emplace(std::string(key), kern);
  return Result<ze_kernel_handle_t>::Ok(kern);
}
#endif

}  // namespace arcjet::runtime
