#include "ze_context.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string_view>
#include <vector>

namespace arcjet::runtime {

namespace {
bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    const char la =
        (ca >= 'A' && ca <= 'Z') ? static_cast<char>(ca + ('a' - 'A')) : static_cast<char>(ca);
    const char lb =
        (cb >= 'A' && cb <= 'Z') ? static_cast<char>(cb + ('a' - 'A')) : static_cast<char>(cb);
    if (la != lb) return false;
  }
  return true;
}

std::mutex& pre_destroy_mutex() noexcept {
  static std::mutex mu;
  return mu;
}

std::vector<ZeContext::PreDestroyHook>& pre_destroy_hooks() noexcept {
  static std::vector<ZeContext::PreDestroyHook> hooks;
  return hooks;
}

std::string ze_err_str(const char* call, ZeResultCode rc) {
  return format_ze_error(call, rc);
}

#ifdef ARCJET_ENABLE_GPU
ZeResultCode l0_create_cmd_list(void* ud, uint32_t queue_ordinal, void** out_cl) {
  auto* self = static_cast<ZeContext*>(ud);
  ze_command_list_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
  desc.commandQueueGroupOrdinal = queue_ordinal;
  ze_command_list_handle_t cl = nullptr;
  const ze_result_t rc = zeCommandListCreate(self->context(), self->device(), &desc, &cl);
  if (out_cl) *out_cl = static_cast<void*>(cl);
  return static_cast<ZeResultCode>(rc);
}
ZeResultCode l0_destroy_cmd_list(void* /*ud*/, void* cl) {
  return static_cast<ZeResultCode>(zeCommandListDestroy(static_cast<ze_command_list_handle_t>(cl)));
}
ZeResultCode l0_reset_cmd_list(void* /*ud*/, void* cl) {
  return static_cast<ZeResultCode>(zeCommandListReset(static_cast<ze_command_list_handle_t>(cl)));
}
ZeResultCode l0_append_memory_copy(void* /*ud*/, void* cl, void* dst, const void* src, size_t bytes) {
  return static_cast<ZeResultCode>(zeCommandListAppendMemoryCopy(
      static_cast<ze_command_list_handle_t>(cl), dst, src, bytes, nullptr, 0, nullptr));
}
ZeResultCode l0_append_memory_fill(void* /*ud*/,
                                   void* cl,
                                   void* dst,
                                   const void* pattern,
                                   size_t pattern_size,
                                   size_t bytes) {
  return static_cast<ZeResultCode>(zeCommandListAppendMemoryFill(
      static_cast<ze_command_list_handle_t>(cl), dst, pattern, pattern_size, bytes, nullptr, 0,
      nullptr));
}
ZeResultCode l0_close_cmd_list(void* /*ud*/, void* cl) {
  return static_cast<ZeResultCode>(zeCommandListClose(static_cast<ze_command_list_handle_t>(cl)));
}
ZeResultCode l0_create_fence(void* /*ud*/, void* queue, void** out_fence) {
  ze_fence_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
  ze_fence_handle_t fence = nullptr;
  const ze_result_t rc =
      zeFenceCreate(static_cast<ze_command_queue_handle_t>(queue), &desc, &fence);
  if (out_fence) *out_fence = static_cast<void*>(fence);
  return static_cast<ZeResultCode>(rc);
}
ZeResultCode l0_destroy_fence(void* /*ud*/, void* fence) {
  return static_cast<ZeResultCode>(zeFenceDestroy(static_cast<ze_fence_handle_t>(fence)));
}
ZeResultCode l0_reset_fence(void* /*ud*/, void* fence) {
  return static_cast<ZeResultCode>(zeFenceReset(static_cast<ze_fence_handle_t>(fence)));
}
ZeResultCode l0_execute_cmd_lists(void* /*ud*/, void* queue, void* cl, void* fence) {
  auto h = static_cast<ze_command_list_handle_t>(cl);
  return static_cast<ZeResultCode>(zeCommandQueueExecuteCommandLists(
      static_cast<ze_command_queue_handle_t>(queue), 1, &h, static_cast<ze_fence_handle_t>(fence)));
}
ZeResultCode l0_fence_host_sync(void* /*ud*/, void* fence, uint64_t timeout_ns) {
  return static_cast<ZeResultCode>(
      zeFenceHostSynchronize(static_cast<ze_fence_handle_t>(fence), timeout_ns));
}
ZeResultCode l0_queue_sync(void* /*ud*/, void* queue, uint64_t timeout_ns) {
  return static_cast<ZeResultCode>(
      zeCommandQueueSynchronize(static_cast<ze_command_queue_handle_t>(queue), timeout_ns));
}
ZeResultCode l0_destroy_queue(void* /*ud*/, void* queue) {
  return static_cast<ZeResultCode>(
      zeCommandQueueDestroy(static_cast<ze_command_queue_handle_t>(queue)));
}
ZeResultCode l0_destroy_context(void* /*ud*/, void* ctx) {
  return static_cast<ZeResultCode>(zeContextDestroy(static_cast<ze_context_handle_t>(ctx)));
}

const ZeCommandOps kLevelZeroCommandOps = {
    &l0_create_cmd_list,
    &l0_destroy_cmd_list,
    &l0_reset_cmd_list,
    &l0_append_memory_copy,
    &l0_append_memory_fill,
    &l0_close_cmd_list,
    &l0_create_fence,
    &l0_destroy_fence,
    &l0_reset_fence,
    &l0_execute_cmd_lists,
    &l0_fence_host_sync,
    &l0_queue_sync,
    &l0_destroy_queue,
    &l0_destroy_context,
    nullptr,
    nullptr,
};

// ABI-compatible Counter-Based Event descriptor for dynamic L0 1.15+ / compute-runtime resolution.
struct LocalCbEventDesc {
  ze_structure_type_t stype;
  const void* pNext;
  uint32_t flags;
  uint32_t signalScope;
  uint32_t waitScope;
};
#endif
}  // namespace

std::string format_ze_error(const char* call, ZeResultCode rc) {
  std::ostringstream oss;
  oss << call << " failed with ze_result_t=0x" << std::hex << rc;
  return oss.str();
}

bool ZeContext::parse_bool_env(const char* name,
                               const char* val,
                               bool default_val,
                               bool* is_valid_out) {
  if (is_valid_out) *is_valid_out = true;
  if (val == nullptr || val[0] == '\0') return default_val;
  const std::string_view sv(val);
  if (sv == "1" || ascii_iequals(sv, "true") || ascii_iequals(sv, "on")) return true;
  if (sv == "0" || ascii_iequals(sv, "false") || ascii_iequals(sv, "off")) return false;
  if (is_valid_out) *is_valid_out = false;
  if (name != nullptr) {
    static std::mutex warn_mu;
    static std::vector<std::string> seen;
    const std::string key = std::string(name) + "=" + std::string(val);
    bool should_warn = false;
    {
      std::lock_guard<std::mutex> lk(warn_mu);
      if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
        if (seen.size() < 64u) seen.push_back(key);
        should_warn = true;
      }
    }
    if (should_warn) {
      std::fprintf(stderr,
                   "[arcjet-runtime] WARNING: invalid %s='%s' (expected 1/true/on or 0/false/off); "
                   "using %s\n",
                   name, val, default_val ? "true" : "false");
    }
  }
  return default_val;
}

bool ZeContext::cb_events_enabled() {
  return parse_bool_env("ARCJET_CB_EVENTS", std::getenv("ARCJET_CB_EVENTS"), false);
}

bool ZeContext::kmd_wait_enabled() {
  return parse_bool_env("ARCJET_KMD_WAIT", std::getenv("ARCJET_KMD_WAIT"), kDefaultKmdWaitEnabled);
}

bool ZeContext::neo_no_ccs_enabled() {
  return parse_bool_env("ARCJET_NEO_NO_CCS", std::getenv("ARCJET_NEO_NO_CCS"),
                        kDefaultNeoNoCcsEnabled);
}

bool ZeContext::neo_no_usm_pool_enabled() {
  return parse_bool_env("ARCJET_NEO_NO_USM_POOL", std::getenv("ARCJET_NEO_NO_USM_POOL"),
                        kDefaultNeoNoUsmPoolEnabled);
}

bool ZeContext::copy_on_compute_enabled() {
  return parse_bool_env("ARCJET_ZE_COPY_ON_COMPUTE", std::getenv("ARCJET_ZE_COPY_ON_COMPUTE"),
                        false);
}

void ZeContext::apply_neo_env_toggles() noexcept {
  const bool kmd_wait = kmd_wait_enabled();
  const bool no_ccs = neo_no_ccs_enabled();
  const bool no_pool = neo_no_usm_pool_enabled();
  if (!kmd_wait && !no_ccs && !no_pool) {
    return;
  }
  auto set_env_if_absent = [](const char* key, const char* val) noexcept {
    if (std::getenv(key) == nullptr) {
      (void)::setenv(key, val, 0);
    }
  };
  // Always skip existing keys (`overwrite=0` + `getenv == nullptr`) so explicit user env wins and
  // already-configured environments are never mutated.
  // Per ADR-0001 / compute-runtime#1058: NEVER set EnableDirectSubmission=1.
  set_env_if_absent("NEOReadDebugKeys", "1");
  if (kmd_wait) {
    set_env_if_absent("OverrideUseKmdWaitFunction", "1");
  }
  if (no_ccs) {
    set_env_if_absent("RenderCompressedBuffersEnabled", "0");
  }
  if (no_pool) {
    set_env_if_absent("EnableDeviceUsmAllocationPool", "0");
  }
}

ZeContext::~ZeContext() {
  shutdown();
}

void* ZeContext::primary_cmd_list() const noexcept {
#ifdef ARCJET_ENABLE_GPU
  return static_cast<void*>(compute_cmd_list_);
#else
  return nullptr;
#endif
}

Result<void> ZeContext::init() {
  if (initialized_) {
    return Result<void>::Ok();
  }
  static std::once_flag neo_env_once;
  std::call_once(neo_env_once, []() noexcept { ZeContext::apply_neo_env_toggles(); });
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED,
                           "Level Zero GPU backend disabled in CPU-only build");
#else
  ze_result_t rc = zeInit(ZE_INIT_FLAG_GPU_ONLY);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeInit", rc));
  }

  uint32_t driver_count = 0;
  rc = zeDriverGet(&driver_count, nullptr);
  if (rc != ZE_RESULT_SUCCESS || driver_count == 0) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "No Level Zero GPU drivers found");
  }
  std::vector<ze_driver_handle_t> drivers(driver_count);
  rc = zeDriverGet(&driver_count, drivers.data());
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeDriverGet", rc));
  }

  // Prefer Intel Arc Arrow Lake (8086:7d51), fallback to first Intel GPU (vendor 0x8086).
  ze_driver_handle_t chosen_driver = nullptr;
  ze_device_handle_t chosen_device = nullptr;
  ze_device_properties_t chosen_props{};
  bool exact_match = false;

  for (auto drv : drivers) {
    uint32_t dev_count = 0;
    if (zeDeviceGet(drv, &dev_count, nullptr) != ZE_RESULT_SUCCESS || dev_count == 0) {
      continue;
    }
    std::vector<ze_device_handle_t> devs(dev_count);
    if (zeDeviceGet(drv, &dev_count, devs.data()) != ZE_RESULT_SUCCESS) {
      continue;
    }
    for (auto dev : devs) {
      ze_device_properties_t props{};
      props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
      if (zeDeviceGetProperties(dev, &props) != ZE_RESULT_SUCCESS) {
        continue;
      }
      if (props.type != ZE_DEVICE_TYPE_GPU) {
        continue;
      }
      const bool is_intel = (props.vendorId == 0x8086u);
      const bool is_arl = (is_intel && props.deviceId == 0x7d51u);
      if (is_arl || (!exact_match && (chosen_device == nullptr || is_intel))) {
        chosen_driver = drv;
        chosen_device = dev;
        chosen_props = props;
        if (is_arl) {
          exact_match = true;
          break;
        }
      }
    }
    if (exact_match) break;
  }

  if (chosen_device == nullptr) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "No Intel Level Zero GPU device found");
  }

  driver_ = chosen_driver;
  device_ = chosen_device;

  info_.name = chosen_props.name;
  info_.vendor_id = chosen_props.vendorId;
  info_.device_id = chosen_props.deviceId;
  info_.num_slices = chosen_props.numSlices;
  info_.num_subslices_per_slice = chosen_props.numSubslicesPerSlice;
  info_.num_eus_per_subslice = chosen_props.numEUsPerSubslice;
  info_.num_threads_per_eu = chosen_props.numThreadsPerEU;
  info_.simd_width = chosen_props.physicalEUSimdWidth;
  info_.max_mem_alloc_size = chosen_props.maxMemAllocSize;

  // Query command queue groups (prefer compute ordinal and optional dedicated copy ordinal).
  uint32_t qg_count = 0;
  rc = zeDeviceGetCommandQueueGroupProperties(device_, &qg_count, nullptr);
  if (rc != ZE_RESULT_SUCCESS || qg_count == 0) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             ze_err_str("zeDeviceGetCommandQueueGroupProperties", rc));
  }
  std::vector<ze_command_queue_group_properties_t> qgs(qg_count);
  for (auto& qg : qgs) {
    qg.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
  }
  rc = zeDeviceGetCommandQueueGroupProperties(device_, &qg_count, qgs.data());
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             ze_err_str("zeDeviceGetCommandQueueGroupProperties", rc));
  }

  bool found_compute = false;
  bool found_copy = false;
  for (uint32_t i = 0; i < qg_count; ++i) {
    const auto flags = qgs[i].flags;
    if (!found_compute && (flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) {
      info_.compute_queue_ordinal = i;
      found_compute = true;
    }
    if (!found_copy && (flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
        !(flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) {
      info_.copy_queue_ordinal = i;
      found_copy = true;
    }
  }
  if (!found_compute) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "No compute command queue group found");
  }
  const bool force_compute_copy = copy_on_compute_enabled();
  if (!found_copy || force_compute_copy) {
    info_.copy_queue_ordinal = info_.compute_queue_ordinal;
    copy_uses_compute_queue_.store(true, std::memory_order_release);
  } else {
    copy_uses_compute_queue_.store(false, std::memory_order_release);
  }
  copy_demoted_to_compute_.store(false, std::memory_order_release);
  bcs0_submits_.store(0ULL, std::memory_order_relaxed);
  ccs0_copy_submits_.store(0ULL, std::memory_order_relaxed);

  ze_context_desc_t ctx_desc{};
  ctx_desc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
  ze_context_handle_t raw_ctx = nullptr;
  rc = zeContextCreate(driver_, &ctx_desc, &raw_ctx);
  if (rc != ZE_RESULT_SUCCESS) {
    shutdown();
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeContextCreate", rc));
  }
  context_opaque_ = static_cast<void*>(raw_ctx);
  cmd_ops_ = &kLevelZeroCommandOps;
  cmd_ops_ud_ = this;

  // Create compute command queue (ASYNCHRONOUS with explicit fence sync).
  ze_command_queue_desc_t cq_desc{};
  cq_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  cq_desc.ordinal = info_.compute_queue_ordinal;
  cq_desc.index = 0;
  cq_desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  cq_desc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  ze_command_queue_handle_t raw_compute_q = nullptr;
  rc = zeCommandQueueCreate(context(), device_, &cq_desc, &raw_compute_q);
  if (rc != ZE_RESULT_SUCCESS) {
    shutdown();
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeCommandQueueCreate(compute)", rc));
  }
  compute_queue_opaque_ = static_cast<void*>(raw_compute_q);

  if (copy_uses_compute_queue_.load(std::memory_order_acquire)) {
    copy_queue_opaque_ = compute_queue_opaque_;
  } else {
    ze_command_queue_desc_t cpq_desc{};
    cpq_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    cpq_desc.ordinal = info_.copy_queue_ordinal;
    cpq_desc.index = 0;
    cpq_desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    cpq_desc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    ze_command_queue_handle_t raw_copy_q = nullptr;
    rc = zeCommandQueueCreate(context(), device_, &cpq_desc, &raw_copy_q);
    if (rc != ZE_RESULT_SUCCESS) {
      shutdown();
      return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeCommandQueueCreate(copy)", rc));
    }
    copy_queue_opaque_ = static_cast<void*>(raw_copy_q);
  }

  // Create Regular Command Lists ONLY (ADR-0001 prohibits Immediate Command Lists).
  ze_command_list_desc_t cl_desc{};
  cl_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
  cl_desc.commandQueueGroupOrdinal = info_.compute_queue_ordinal;
  rc = zeCommandListCreate(context(), device_, &cl_desc, &compute_cmd_list_);
  if (rc != ZE_RESULT_SUCCESS) {
    shutdown();
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeCommandListCreate(compute)", rc));
  }

  ze_command_list_desc_t cpcl_desc{};
  cpcl_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
  cpcl_desc.commandQueueGroupOrdinal = info_.copy_queue_ordinal;
  ze_command_list_handle_t raw_copy_cl = nullptr;
  rc = zeCommandListCreate(context(), device_, &cpcl_desc, &raw_copy_cl);
  if (rc != ZE_RESULT_SUCCESS) {
    shutdown();
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeCommandListCreate(copy)", rc));
  }
  copy_cmd_list_opaque_ = static_cast<void*>(raw_copy_cl);

  ze_fence_desc_t fence_desc{};
  fence_desc.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
  rc = zeFenceCreate(compute_queue(), &fence_desc, &compute_fence_);
  if (rc != ZE_RESULT_SUCCESS) {
    shutdown();
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeFenceCreate(compute)", rc));
  }
  ze_fence_handle_t raw_copy_fence = nullptr;
  rc = zeFenceCreate(copy_queue(), &fence_desc, &raw_copy_fence);
  if (rc != ZE_RESULT_SUCCESS) {
    shutdown();
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeFenceCreate(copy)", rc));
  }
  copy_fence_opaque_ = static_cast<void*>(raw_copy_fence);

  // Dynamically resolve optional Level Zero extensions (external host pointer import & CB events).
  // Use std::memcpy for void* -> function pointer conversion (ISO C++ / GCC -Wpedantic clean).
  {
    void* fn_imp = nullptr;
    void* fn_rel = nullptr;
    if (zeDriverGetExtensionFunctionAddress(driver_, "zexDriverImportExternalPointer", &fn_imp) ==
            ZE_RESULT_SUCCESS &&
        zeDriverGetExtensionFunctionAddress(driver_, "zexDriverReleaseImportedPointer", &fn_rel) ==
            ZE_RESULT_SUCCESS &&
        fn_imp != nullptr && fn_rel != nullptr) {
      std::memcpy(&fn_import_ext_ptr_, &fn_imp, sizeof(fn_import_ext_ptr_));
      std::memcpy(&fn_release_ext_ptr_, &fn_rel, sizeof(fn_release_ext_ptr_));
    }

    void* fn_cb = nullptr;
    if (zeDriverGetExtensionFunctionAddress(driver_, "zeEventCounterBasedCreate", &fn_cb) ==
            ZE_RESULT_SUCCESS &&
        fn_cb != nullptr) {
      std::memcpy(&fn_cb_event_create_, &fn_cb, sizeof(fn_cb_event_create_));
    }
    void* fn_zex_cb = nullptr;
    if (zeDriverGetExtensionFunctionAddress(driver_, "zexCounterBasedEventCreate2", &fn_zex_cb) ==
            ZE_RESULT_SUCCESS &&
        fn_zex_cb != nullptr) {
      std::memcpy(&fn_zex_cb_event_create2_, &fn_zex_cb, sizeof(fn_zex_cb_event_create2_));
    }
  }

  initialized_ = true;
  return Result<void>::Ok();
#endif
}

Result<void> ZeContext::init_with_ops_for_test(const DeviceInfo& info,
                                               void* context_handle,
                                               void* compute_queue_handle,
                                               void* copy_queue_handle,
                                               const ZeCommandOps* ops,
                                               void* ops_ud,
                                               bool force_copy_on_compute) {
  shutdown();
  if (ops == nullptr || compute_queue_handle == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "ZeContext::init_with_ops_for_test: invalid ops or queue");
  }
  info_ = info;
  cmd_ops_ = ops;
  cmd_ops_ud_ = ops_ud;
  context_opaque_ = context_handle;
  compute_queue_opaque_ = compute_queue_handle;
  const bool use_compute_for_copy =
      force_copy_on_compute || copy_queue_handle == nullptr ||
      copy_queue_handle == compute_queue_handle;
  copy_uses_compute_queue_.store(use_compute_for_copy, std::memory_order_release);
  copy_demoted_to_compute_.store(false, std::memory_order_release);
  bcs0_submits_.store(0ULL, std::memory_order_relaxed);
  ccs0_copy_submits_.store(0ULL, std::memory_order_relaxed);
  copy_queue_opaque_ = use_compute_for_copy ? compute_queue_handle : copy_queue_handle;
  if (use_compute_for_copy) {
    info_.copy_queue_ordinal = info_.compute_queue_ordinal;
  }

  if (cmd_ops_->create_cmd_list) {
    const ZeResultCode rc = cmd_ops_->create_cmd_list(
        cmd_ops_ud_, active_copy_queue_ordinal(), &copy_cmd_list_opaque_);
    if (rc != kZeResultSuccess) {
      shutdown();
      return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeCommandListCreate(copy)", rc));
    }
  }
  if (cmd_ops_->create_fence) {
    const ZeResultCode rc =
        cmd_ops_->create_fence(cmd_ops_ud_, copy_queue_opaque(), &copy_fence_opaque_);
    if (rc != kZeResultSuccess) {
      shutdown();
      return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeFenceCreate(copy)", rc));
    }
  }
  initialized_ = true;
  return Result<void>::Ok();
}

void ZeContext::register_pre_destroy_hook(PreDestroyHook hook) noexcept {
  if (!hook) return;
  std::lock_guard<std::mutex> lk(pre_destroy_mutex());
  auto& hooks = pre_destroy_hooks();
  if (std::find(hooks.begin(), hooks.end(), hook) == hooks.end()) {
    hooks.push_back(hook);
  }
}

void ZeContext::drain_queues() noexcept {
  if (!cmd_ops_ || !cmd_ops_->queue_sync) return;
  constexpr uint64_t kShutdownDrainTimeoutNs = 5000000000ULL;
  if (compute_queue_opaque_) {
    (void)cmd_ops_->queue_sync(cmd_ops_ud_, compute_queue_opaque_, kShutdownDrainTimeoutNs);
  }
  if (copy_queue_opaque_ && copy_queue_opaque_ != compute_queue_opaque_ &&
      !copy_demoted_to_compute_.load(std::memory_order_acquire)) {
    (void)cmd_ops_->queue_sync(cmd_ops_ud_, copy_queue_opaque_, kShutdownDrainTimeoutNs);
  }
}

void ZeContext::demote_copy_to_compute_locked() noexcept {
  if (copy_fence_opaque_) {
    if (cmd_ops_ && cmd_ops_->destroy_fence) {
      (void)cmd_ops_->destroy_fence(cmd_ops_ud_, copy_fence_opaque_);
    }
    copy_fence_opaque_ = nullptr;
  }
  if (copy_cmd_list_opaque_) {
    if (cmd_ops_ && cmd_ops_->destroy_cmd_list) {
      (void)cmd_ops_->destroy_cmd_list(cmd_ops_ud_, copy_cmd_list_opaque_);
    }
    copy_cmd_list_opaque_ = nullptr;
  }
  copy_uses_compute_queue_.store(true, std::memory_order_release);
  copy_demoted_to_compute_.store(true, std::memory_order_release);
}

void ZeContext::shutdown() noexcept {
  // Best-effort bounded queue drain FIRST, before pre-destroy hooks free workspaces or handles
  // are destroyed.
  drain_queues();
  if (context_opaque_) {
    std::vector<PreDestroyHook> hooks_copy;
    {
      std::lock_guard<std::mutex> lk(pre_destroy_mutex());
      hooks_copy = pre_destroy_hooks();
    }
    for (PreDestroyHook hook : hooks_copy) {
      if (hook) hook(context_opaque_);
    }
  }
  {
    std::lock_guard<std::mutex> lk(copy_mu_);
    if (compute_copy_fence_opaque_) {
      if (cmd_ops_ && cmd_ops_->destroy_fence) {
        (void)cmd_ops_->destroy_fence(cmd_ops_ud_, compute_copy_fence_opaque_);
      }
      compute_copy_fence_opaque_ = nullptr;
    }
    if (copy_fence_opaque_) {
      if (cmd_ops_ && cmd_ops_->destroy_fence) {
        (void)cmd_ops_->destroy_fence(cmd_ops_ud_, copy_fence_opaque_);
      }
      copy_fence_opaque_ = nullptr;
    }
    if (compute_copy_cl_opaque_) {
      if (cmd_ops_ && cmd_ops_->destroy_cmd_list) {
        (void)cmd_ops_->destroy_cmd_list(cmd_ops_ud_, compute_copy_cl_opaque_);
      }
      compute_copy_cl_opaque_ = nullptr;
    }
    if (copy_cmd_list_opaque_) {
      if (cmd_ops_ && cmd_ops_->destroy_cmd_list) {
        (void)cmd_ops_->destroy_cmd_list(cmd_ops_ud_, copy_cmd_list_opaque_);
      }
      copy_cmd_list_opaque_ = nullptr;
    }
  }
#ifdef ARCJET_ENABLE_GPU
  if (compute_fence_) {
    zeFenceDestroy(compute_fence_);
    compute_fence_ = nullptr;
  }
  if (compute_cmd_list_) {
    zeCommandListDestroy(compute_cmd_list_);
    compute_cmd_list_ = nullptr;
  }
  device_ = nullptr;
  driver_ = nullptr;
  fn_import_ext_ptr_ = nullptr;
  fn_release_ext_ptr_ = nullptr;
  fn_cb_event_create_ = nullptr;
  fn_zex_cb_event_create2_ = nullptr;
#endif
  if (copy_queue_opaque_ && copy_queue_opaque_ != compute_queue_opaque_) {
    if (cmd_ops_ && cmd_ops_->destroy_queue) {
      (void)cmd_ops_->destroy_queue(cmd_ops_ud_, copy_queue_opaque_);
    }
  }
  copy_queue_opaque_ = nullptr;
  if (compute_queue_opaque_) {
    if (cmd_ops_ && cmd_ops_->destroy_queue) {
      (void)cmd_ops_->destroy_queue(cmd_ops_ud_, compute_queue_opaque_);
    }
    compute_queue_opaque_ = nullptr;
  }
  if (context_opaque_) {
    if (cmd_ops_ && cmd_ops_->destroy_context) {
      (void)cmd_ops_->destroy_context(cmd_ops_ud_, context_opaque_);
    }
    context_opaque_ = nullptr;
  }
  copy_uses_compute_queue_.store(false, std::memory_order_release);
  copy_demoted_to_compute_.store(false, std::memory_order_release);
  bcs0_submits_.store(0ULL, std::memory_order_relaxed);
  ccs0_copy_submits_.store(0ULL, std::memory_order_relaxed);
  cmd_ops_ = nullptr;
  cmd_ops_ud_ = nullptr;
  initialized_ = false;
}

Result<void> ZeContext::reset_cmd_list() {
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "ZeContext not initialized");
  }
  const ze_result_t rc = zeCommandListReset(compute_cmd_list_);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeCommandListReset", rc));
  }
  return Result<void>::Ok();
#endif
}

Result<void> ZeContext::append_barrier(void* cmd_list) {
#ifndef ARCJET_ENABLE_GPU
  (void)cmd_list;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "ZeContext not initialized");
  }
  ze_command_list_handle_t cl =
      cmd_list ? static_cast<ze_command_list_handle_t>(cmd_list) : compute_cmd_list_;
  const ze_result_t rc = zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeCommandListAppendBarrier", rc));
  }
  return Result<void>::Ok();
#endif
}

Result<void> ZeContext::submit_and_sync() {
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "ZeContext not initialized");
  }
  ze_result_t rc = zeCommandListClose(compute_cmd_list_);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeCommandListClose", rc));
  }
  rc = zeFenceReset(compute_fence_);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeFenceReset", rc));
  }
  rc = zeCommandQueueExecuteCommandLists(compute_queue(), 1, &compute_cmd_list_, compute_fence_);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             ze_err_str("zeCommandQueueExecuteCommandLists", rc));
  }
  rc = zeFenceHostSynchronize(compute_fence_, UINT64_MAX);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeFenceHostSynchronize", rc));
  }
  return Result<void>::Ok();
#endif
}

Result<void> ZeContext::copy_regions_sync_locked(const CopyRegion* regions,
                                                 size_t count,
                                                 bool force_compute) {
  if (cmd_ops_ == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
  }
  if (!initialized_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "ZeContext not initialized");
  }

  auto run_copy_on = [&](void* queue,
                         uint32_t ordinal,
                         void*& cl_slot,
                         void*& fence_slot,
                         const char* tag) -> Result<void> {
    auto destroy_handles = [&]() noexcept {
      if (fence_slot != nullptr) {
        if (cmd_ops_->destroy_fence) (void)cmd_ops_->destroy_fence(cmd_ops_ud_, fence_slot);
        fence_slot = nullptr;
      }
      if (cl_slot != nullptr) {
        if (cmd_ops_->destroy_cmd_list) (void)cmd_ops_->destroy_cmd_list(cmd_ops_ud_, cl_slot);
        cl_slot = nullptr;
      }
    };
    if (cl_slot == nullptr) {
      const ZeResultCode crc = cmd_ops_->create_cmd_list(cmd_ops_ud_, ordinal, &cl_slot);
      if (crc != kZeResultSuccess || cl_slot == nullptr) {
        cl_slot = nullptr;
        return Result<void>::Err(
            ErrorCode::GPU_ERROR,
            ze_err_str(std::string("zeCommandListCreate(").append(tag).append(")").c_str(), crc));
      }
    }
    if (fence_slot == nullptr) {
      const ZeResultCode frc = cmd_ops_->create_fence(cmd_ops_ud_, queue, &fence_slot);
      if (frc != kZeResultSuccess || fence_slot == nullptr) {
        fence_slot = nullptr;
        destroy_handles();
        return Result<void>::Err(
            ErrorCode::GPU_ERROR,
            ze_err_str(std::string("zeFenceCreate(").append(tag).append(")").c_str(), frc));
      }
    }
    ZeResultCode rc = cmd_ops_->reset_cmd_list(cmd_ops_ud_, cl_slot);
    if (rc != kZeResultSuccess) {
      destroy_handles();
      return Result<void>::Err(
          ErrorCode::GPU_ERROR,
          ze_err_str(std::string("zeCommandListReset(").append(tag).append(")").c_str(), rc));
    }
    for (size_t i = 0; i < count; ++i) {
      if (regions[i].bytes == 0u) continue;
      rc = cmd_ops_->append_memory_copy(cmd_ops_ud_, cl_slot, regions[i].dst, regions[i].src,
                                        regions[i].bytes);
      if (rc != kZeResultSuccess) {
        destroy_handles();
        return Result<void>::Err(
            ErrorCode::GPU_ERROR,
            ze_err_str(count == 1u ? "zeCommandListAppendMemoryCopy"
                                   : "zeCommandListAppendMemoryCopy(batch)",
                       rc));
      }
    }
    rc = cmd_ops_->close_cmd_list(cmd_ops_ud_, cl_slot);
    if (rc != kZeResultSuccess) {
      destroy_handles();
      return Result<void>::Err(
          ErrorCode::GPU_ERROR,
          ze_err_str(std::string("zeCommandListClose(").append(tag).append(")").c_str(), rc));
    }
    rc = cmd_ops_->reset_fence(cmd_ops_ud_, fence_slot);
    if (rc != kZeResultSuccess) {
      destroy_handles();
      return Result<void>::Err(
          ErrorCode::GPU_ERROR,
          ze_err_str(std::string("zeFenceReset(").append(tag).append(")").c_str(), rc));
    }
    record_copy_submit(queue == compute_queue_opaque_);
    rc = cmd_ops_->execute_cmd_lists(cmd_ops_ud_, queue, cl_slot, fence_slot);
    if (rc != kZeResultSuccess) {
      destroy_handles();
      return Result<void>::Err(
          ErrorCode::GPU_ERROR,
          ze_err_str(
              std::string("zeCommandQueueExecuteCommandLists(").append(tag).append(")").c_str(),
              rc));
    }
    rc = cmd_ops_->fence_host_sync(cmd_ops_ud_, fence_slot, UINT64_MAX);
    if (rc != kZeResultSuccess) {
      destroy_handles();
      return Result<void>::Err(
          ErrorCode::GPU_ERROR,
          ze_err_str(std::string("zeFenceHostSynchronize(").append(tag).append(")").c_str(), rc));
    }
    return Result<void>::Ok();
  };

  if (force_compute && !copy_uses_compute_queue_.load(std::memory_order_acquire)) {
    return run_copy_on(compute_queue_opaque_, info_.compute_queue_ordinal, compute_copy_cl_opaque_,
                       compute_copy_fence_opaque_, "compute_copy");
  }
  const bool was_using_compute = copy_uses_compute_queue_.load(std::memory_order_acquire);
  auto r = run_copy_on(copy_queue_opaque(), active_copy_queue_ordinal(), copy_cmd_list_opaque_,
                       copy_fence_opaque_, "copy");
  if (!r.ok() && !was_using_compute && compute_queue_opaque_ != nullptr) {
    std::fprintf(stderr,
                 "[arcjet-runtime] WARNING: copy_queue (BCS0) failed (%s); demoting synchronous "
                 "copies to compute_queue (CCS0)\n",
                 r.message().c_str());
    // `run_copy_on` already destroyed and nulled `copy_fence_opaque_` & `copy_cmd_list_opaque_`.
    demote_copy_to_compute_locked();
    return run_copy_on(compute_queue_opaque_, info_.compute_queue_ordinal, copy_cmd_list_opaque_,
                       copy_fence_opaque_, "copy_ccs0_failover");
  }
  return r;
}

Result<void> ZeContext::copy_sync(void* dst, const void* src, size_t bytes) {
  if (bytes == 0u) {
    if (cmd_ops_ == nullptr) {
#ifndef ARCJET_ENABLE_GPU
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#endif
    }
    return initialized_ ? Result<void>::Ok()
                        : Result<void>::Err(ErrorCode::GPU_ERROR, "ZeContext not initialized");
  }
  CopyRegion r{dst, src, bytes};
  std::lock_guard<std::mutex> lk(copy_mu_);
  return copy_regions_sync_locked(&r, 1u, /*force_compute=*/false);
}

Result<void> ZeContext::copy_sync_on_compute(void* dst, const void* src, size_t bytes) {
  if (bytes == 0u) {
    return initialized_ ? Result<void>::Ok()
                        : Result<void>::Err(ErrorCode::GPU_ERROR, "ZeContext not initialized");
  }
  CopyRegion r{dst, src, bytes};
  std::lock_guard<std::mutex> lk(copy_mu_);
  return copy_regions_sync_locked(&r, 1u, /*force_compute=*/true);
}

Result<void> ZeContext::copy_regions_sync(const CopyRegion* regions, size_t count) {
  if (count == 0u || regions == nullptr) {
    return Result<void>::Ok();
  }
  bool any_nonzero = false;
  for (size_t i = 0; i < count; ++i) {
    if (regions[i].bytes > 0u) {
      any_nonzero = true;
      break;
    }
  }
  if (!any_nonzero) {
    return Result<void>::Ok();
  }
  std::lock_guard<std::mutex> lk(copy_mu_);
  return copy_regions_sync_locked(regions, count, /*force_compute=*/false);
}

Result<void> ZeContext::copy_regions_sync(const std::vector<CopyRegion>& regions) {
  return copy_regions_sync(regions.data(), regions.size());
}

bool ZeContext::has_external_pointer_import() const noexcept {
#ifdef ARCJET_ENABLE_GPU
  return initialized_ && fn_import_ext_ptr_ != nullptr && fn_release_ext_ptr_ != nullptr;
#else
  return false;
#endif
}

bool ZeContext::import_external_pointer(void* ptr, size_t bytes) noexcept {
#ifdef ARCJET_ENABLE_GPU
  if (!has_external_pointer_import() || ptr == nullptr || bytes == 0u) return false;
  return fn_import_ext_ptr_(driver_, ptr, bytes) == ZE_RESULT_SUCCESS;
#else
  (void)ptr;
  (void)bytes;
  return false;
#endif
}

bool ZeContext::release_imported_pointer(void* ptr) noexcept {
#ifdef ARCJET_ENABLE_GPU
  if (!has_external_pointer_import() || ptr == nullptr) return false;
  return fn_release_ext_ptr_(driver_, ptr) == ZE_RESULT_SUCCESS;
#else
  (void)ptr;
  return false;
#endif
}

bool ZeContext::has_counter_based_events() const noexcept {
#ifdef ARCJET_ENABLE_GPU
  return initialized_ && (fn_cb_event_create_ != nullptr || fn_zex_cb_event_create2_ != nullptr);
#else
  return false;
#endif
}

bool ZeContext::create_counter_based_event(void** out_event,
                                           bool host_visible,
                                           bool non_immediate) noexcept {
  if (out_event == nullptr) return false;
  *out_event = nullptr;
#ifdef ARCJET_ENABLE_GPU
  if (!has_counter_based_events()) return false;
  const CounterBasedEventConfig cfg = make_cb_event_config(host_visible, non_immediate);
  LocalCbEventDesc desc{};
  desc.pNext = nullptr;
  desc.flags = cfg.flags;
  desc.signalScope = cfg.signal_scope;
  desc.waitScope = cfg.wait_scope;

  ze_event_handle_t ev = nullptr;
  if (fn_cb_event_create_ != nullptr) {
    desc.stype = static_cast<ze_structure_type_t>(kZeStructureTypeEventCounterBasedDesc);
    if (fn_cb_event_create_(context(), device_, &desc, &ev) == ZE_RESULT_SUCCESS && ev != nullptr) {
      *out_event = static_cast<void*>(ev);
      return true;
    }
  }
  if (fn_zex_cb_event_create2_ != nullptr) {
    desc.stype = static_cast<ze_structure_type_t>(kZexStructureTypeCounterBasedEventDesc);
    if (fn_zex_cb_event_create2_(context(), device_, &desc, &ev) == ZE_RESULT_SUCCESS &&
        ev != nullptr) {
      *out_event = static_cast<void*>(ev);
      return true;
    }
  }
  return false;
#else
  (void)host_visible;
  (void)non_immediate;
  return false;
#endif
}

// ============================================================================
// ExternalPointerGuard
// ============================================================================

ExternalPointerGuard::ExternalPointerGuard(ZeContext* ctx, void* ptr, size_t bytes) noexcept
    : ctx_(ctx), ptr_(ptr), imported_(false) {
  if (ctx_ != nullptr && ptr_ != nullptr && bytes > 0u) {
    imported_ = ctx_->import_external_pointer(ptr_, bytes);
  }
}

ExternalPointerGuard::~ExternalPointerGuard() {
  release();
}

ExternalPointerGuard::ExternalPointerGuard(ExternalPointerGuard&& other) noexcept
    : ctx_(other.ctx_), ptr_(other.ptr_), imported_(other.imported_) {
  other.ctx_ = nullptr;
  other.ptr_ = nullptr;
  other.imported_ = false;
}

ExternalPointerGuard& ExternalPointerGuard::operator=(ExternalPointerGuard&& other) noexcept {
  if (this != &other) {
    release();
    ctx_ = other.ctx_;
    ptr_ = other.ptr_;
    imported_ = other.imported_;
    other.ctx_ = nullptr;
    other.ptr_ = nullptr;
    other.imported_ = false;
  }
  return *this;
}

void ExternalPointerGuard::release() noexcept {
  if (imported_ && ctx_ != nullptr && ptr_ != nullptr) {
    (void)ctx_->release_imported_pointer(ptr_);
  }
  ctx_ = nullptr;
  ptr_ = nullptr;
  imported_ = false;
}

// ============================================================================
// AsyncCopyPipeline
// ============================================================================

AsyncCopyPipeline::~AsyncCopyPipeline() {
  shutdown();
}

void AsyncCopyPipeline::destroy_handles_locked() noexcept {
  const ZeCommandOps* ops = ctx_ ? ctx_->command_ops() : nullptr;
  void* ud = ctx_ ? ctx_->command_ops_ud() : nullptr;
  for (uint32_t i = 0; i < kSlots; ++i) {
    if (fences_opaque_[i] != nullptr) {
      if (ops && ops->destroy_fence) (void)ops->destroy_fence(ud, fences_opaque_[i]);
      fences_opaque_[i] = nullptr;
    }
    if (cmd_lists_opaque_[i] != nullptr) {
      if (ops && ops->destroy_cmd_list) (void)ops->destroy_cmd_list(ud, cmd_lists_opaque_[i]);
      cmd_lists_opaque_[i] = nullptr;
    }
    in_flight_[i] = false;
  }
}

Result<void> AsyncCopyPipeline::create_handles_locked() {
  const ZeCommandOps* ops = ctx_ ? ctx_->command_ops() : nullptr;
  void* ud = ctx_ ? ctx_->command_ops_ud() : nullptr;
  if (!ops || !ops->create_cmd_list || !ops->create_fence || bound_queue_opaque_ == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
  }
  for (uint32_t i = 0; i < kSlots; ++i) {
    ZeResultCode rc = ops->create_cmd_list(ud, bound_queue_ordinal_, &cmd_lists_opaque_[i]);
    if (rc != kZeResultSuccess || cmd_lists_opaque_[i] == nullptr) {
      cmd_lists_opaque_[i] = nullptr;
      destroy_handles_locked();
      return Result<void>::Err(ErrorCode::GPU_ERROR,
                               ze_err_str("zeCommandListCreate(async_copy)", rc));
    }
    rc = ops->create_fence(ud, bound_queue_opaque_, &fences_opaque_[i]);
    if (rc != kZeResultSuccess || fences_opaque_[i] == nullptr) {
      fences_opaque_[i] = nullptr;
      destroy_handles_locked();
      return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeFenceCreate(async_copy)", rc));
    }
    in_flight_[i] = false;
  }
  return Result<void>::Ok();
}

Result<void> AsyncCopyPipeline::rebuild_for_compute_locked() {
  if (!ctx_ || ctx_->compute_queue_opaque() == nullptr) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             "AsyncCopyPipeline::rebuild_for_compute: null compute queue");
  }
  const ZeCommandOps* ops = ctx_->command_ops();
  void* ud = ctx_->command_ops_ud();
  // Drain any previously submitted BCS0 slot with a bounded wait before destroying old fences/CLs.
  constexpr uint64_t kFailoverSyncTimeoutNs = 5000000000ULL;
  if (ops && ops->fence_host_sync) {
    for (uint32_t i = 0; i < kSlots; ++i) {
      if (in_flight_[i] && fences_opaque_[i] != nullptr) {
        (void)ops->fence_host_sync(ud, fences_opaque_[i], kFailoverSyncTimeoutNs);
        in_flight_[i] = false;
      }
    }
  }
  destroy_handles_locked();
  bound_to_compute_ = true;
  bound_queue_opaque_ = ctx_->compute_queue_opaque();
  bound_queue_ordinal_ = ctx_->device_info().compute_queue_ordinal;
  return create_handles_locked();
}

Result<void> AsyncCopyPipeline::record_and_execute_locked(uint32_t slot,
                                                          const CopyRegion* regions,
                                                          size_t count) {
  const ZeCommandOps* ops = ctx_->command_ops();
  void* ud = ctx_->command_ops_ud();
  void* cl = cmd_lists_opaque_[slot];
  void* fence = fences_opaque_[slot];
  if (!ops || cl == nullptr || fence == nullptr || bound_queue_opaque_ == nullptr) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "AsyncCopyPipeline handles not initialized");
  }
  ZeResultCode rc = ops->reset_cmd_list(ud, cl);
  if (rc != kZeResultSuccess) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             ze_err_str("zeCommandListReset(async_copy)", rc));
  }
  for (size_t i = 0; i < count; ++i) {
    if (regions[i].bytes == 0u) continue;
    rc = ops->append_memory_copy(ud, cl, regions[i].dst, regions[i].src, regions[i].bytes);
    if (rc != kZeResultSuccess) {
      return Result<void>::Err(ErrorCode::GPU_ERROR,
                               ze_err_str("zeCommandListAppendMemoryCopy(async_copy)", rc));
    }
  }
  rc = ops->close_cmd_list(ud, cl);
  if (rc != kZeResultSuccess) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             ze_err_str("zeCommandListClose(async_copy)", rc));
  }
  rc = ops->reset_fence(ud, fence);
  if (rc != kZeResultSuccess) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_err_str("zeFenceReset(async_copy)", rc));
  }
  // Always submit to the exact `bound_queue_opaque_` matching `cl` ordinal and `fence` queue!
  ctx_->record_copy_submit(bound_to_compute_);
  rc = ops->execute_cmd_lists(ud, bound_queue_opaque_, cl, fence);
  if (rc != kZeResultSuccess) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             ze_err_str("zeCommandQueueExecuteCommandLists(async_copy)", rc));
  }
  in_flight_[slot] = true;
  return Result<void>::Ok();
}

Result<void> AsyncCopyPipeline::init(ZeContext* ctx) {
  shutdown();
  if (!ctx || !ctx->is_initialized()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "AsyncCopyPipeline::init: invalid ZeContext");
  }
  if (ctx->command_ops() == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
  }
  ctx_ = ctx;
  std::lock_guard<std::mutex> lk(ctx_->copy_mu_);
  bound_to_compute_ = ctx_->copy_uses_compute_queue();
  bound_queue_opaque_ =
      bound_to_compute_ ? ctx_->compute_queue_opaque() : ctx_->copy_queue_opaque();
  bound_queue_ordinal_ = bound_to_compute_ ? ctx_->device_info().compute_queue_ordinal
                                           : ctx_->device_info().copy_queue_ordinal;
  auto r = create_handles_locked();
  if (!r.ok()) {
    ctx_ = nullptr;
    bound_queue_opaque_ = nullptr;
    bound_queue_ordinal_ = 0u;
    bound_to_compute_ = false;
    return r;
  }
  initialized_ = true;
  return Result<void>::Ok();
}

void AsyncCopyPipeline::shutdown() noexcept {
  (void)wait_all();
  if (ctx_ != nullptr) {
    std::lock_guard<std::mutex> lk(ctx_->copy_mu_);
    destroy_handles_locked();
  } else {
    for (uint32_t i = 0; i < kSlots; ++i) {
      cmd_lists_opaque_[i] = nullptr;
      fences_opaque_[i] = nullptr;
      in_flight_[i] = false;
    }
  }
  ctx_ = nullptr;
  bound_queue_opaque_ = nullptr;
  bound_queue_ordinal_ = 0u;
  bound_to_compute_ = false;
  initialized_ = false;
}

bool AsyncCopyPipeline::slot_in_flight(uint32_t slot) const noexcept {
  if (slot >= kSlots) return false;
  return in_flight_[slot];
}

Result<void> AsyncCopyPipeline::submit_batch(uint32_t slot,
                                             const CopyRegion* regions,
                                             size_t count) {
  if (slot >= kSlots) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "AsyncCopyPipeline::submit_batch: slot out of range");
  }
  if (count == 0u || regions == nullptr) {
    return Result<void>::Ok();
  }
  bool any_nonzero = false;
  for (size_t i = 0; i < count; ++i) {
    if (regions[i].bytes > 0u) {
      any_nonzero = true;
      break;
    }
  }
  if (!any_nonzero) {
    return Result<void>::Ok();
  }
  if (!initialized_ || !ctx_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "AsyncCopyPipeline not initialized");
  }
  if (ctx_->command_ops() == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
  }
  auto wr = wait_slot(slot);
  if (!wr.ok()) {
    if (bound_to_compute_) return wr;
    // BCS0 slot sync failed: wait_slot already demoted ctx_, rebuild cleanly on CCS0 below.
  }

  std::lock_guard<std::mutex> lk(ctx_->copy_mu_);
  // If `ZeContext::copy_sync()` (or `wait_slot`) demoted BCS0 -> CCS0, rebuild our CLs & fences
  // on CCS0 under `copy_mu_` so we NEVER submit BCS0-ordinal CLs / BCS0 fences onto CCS0!
  if (!bound_to_compute_ && ctx_->copy_uses_compute_queue()) {
    auto rb = rebuild_for_compute_locked();
    if (!rb.ok()) return rb;
  }

  auto sr = record_and_execute_locked(slot, regions, count);
  if (!sr.ok() && !bound_to_compute_ && ctx_->compute_queue_opaque() != nullptr) {
    std::fprintf(stderr,
                 "[arcjet-runtime] WARNING: AsyncCopyPipeline BCS0 failed (%s); rebuilding on "
                 "compute_queue (CCS0)\n",
                 sr.message().c_str());
    ctx_->demote_copy_to_compute_locked();
    auto rb = rebuild_for_compute_locked();
    if (!rb.ok()) return rb;
    return record_and_execute_locked(slot, regions, count);
  }
  return sr;
}

Result<void> AsyncCopyPipeline::submit_batch(uint32_t slot,
                                             const std::vector<CopyRegion>& regions) {
  return submit_batch(slot, regions.data(), regions.size());
}

Result<void> AsyncCopyPipeline::wait_slot(uint32_t slot) {
  if (slot >= kSlots) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "AsyncCopyPipeline::wait_slot: slot out of range");
  }
  if (!initialized_ || !in_flight_[slot] || !ctx_) {
    return Result<void>::Ok();
  }
  const ZeCommandOps* ops = ctx_->command_ops();
  if (!ops || !ops->fence_host_sync || fences_opaque_[slot] == nullptr) {
    in_flight_[slot] = false;
    return Result<void>::Ok();
  }
  const ZeResultCode rc =
      ops->fence_host_sync(ctx_->command_ops_ud(), fences_opaque_[slot], UINT64_MAX);
  in_flight_[slot] = false;
  if (rc != kZeResultSuccess) {
    if (!bound_to_compute_ && ctx_->compute_queue_opaque() != nullptr) {
      std::lock_guard<std::mutex> lk(ctx_->copy_mu_);
      ctx_->demote_copy_to_compute_locked();
    }
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             ze_err_str("zeFenceHostSynchronize(async_copy)", rc));
  }
  return Result<void>::Ok();
}

Result<void> AsyncCopyPipeline::wait_all() {
  Result<void> first_err = Result<void>::Ok();
  for (uint32_t i = 0; i < kSlots; ++i) {
    auto r = wait_slot(i);
    if (!r.ok() && first_err.ok()) first_err = r;
  }
  return first_err;
}

}  // namespace arcjet::runtime
