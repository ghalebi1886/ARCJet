#include "prerecorded_cmdlist.h"

#include <cstring>
#include <sstream>

namespace arcjet::runtime {

namespace {
#ifdef ARCJET_ENABLE_GPU
std::string ze_cmd_err(const char* call, ze_result_t rc) {
  std::ostringstream oss;
  oss << call << " failed with ze_result_t=0x" << std::hex << static_cast<uint32_t>(rc);
  return oss.str();
}
#endif
}  // namespace

// ============================================================================
// GpuHostEvent
// ============================================================================

GpuHostEvent::~GpuHostEvent() {
  shutdown();
}

void* GpuHostEvent::raw_event() const noexcept {
#ifdef ARCJET_ENABLE_GPU
  return static_cast<void*>(event_);
#else
  return nullptr;
#endif
}

Result<void> GpuHostEvent::init(ZeContext* ctx) {
  shutdown();
#ifndef ARCJET_ENABLE_GPU
  (void)ctx;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!ctx || !ctx->is_initialized()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "GpuHostEvent::init: invalid ZeContext");
  }
  ze_event_pool_desc_t pdesc{};
  pdesc.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
  pdesc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
  pdesc.count = 1u;
  ze_result_t rc = zeEventPoolCreate(ctx->context(), &pdesc, 0u, nullptr, &pool_);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_cmd_err("zeEventPoolCreate", rc));
  }

  ze_event_desc_t edesc{};
  edesc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
  edesc.index = 0u;
  edesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
  edesc.wait = ZE_EVENT_SCOPE_FLAG_HOST;
  rc = zeEventCreate(pool_, &edesc, &event_);
  if (rc != ZE_RESULT_SUCCESS) {
    shutdown();
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_cmd_err("zeEventCreate", rc));
  }
  initialized_ = true;
  return Result<void>::Ok();
#endif
}

void GpuHostEvent::shutdown() noexcept {
#ifdef ARCJET_ENABLE_GPU
  if (event_) {
    zeEventDestroy(event_);
    event_ = nullptr;
  }
  if (pool_) {
    zeEventPoolDestroy(pool_);
    pool_ = nullptr;
  }
#endif
  initialized_ = false;
}

Result<void> GpuHostEvent::reset_from_host() {
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "GpuHostEvent not initialized");
  }
  const ze_result_t rc = zeEventHostReset(event_);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_cmd_err("zeEventHostReset", rc));
  }
  return Result<void>::Ok();
#endif
}

Result<void> GpuHostEvent::signal_from_host() {
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "GpuHostEvent not initialized");
  }
  const ze_result_t rc = zeEventHostSignal(event_);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_cmd_err("zeEventHostSignal", rc));
  }
  return Result<void>::Ok();
#endif
}

// ============================================================================
// PreRecordedCmdList (Regular & Mutable Regular Command List — NEVER Immediate!)
// ============================================================================

PreRecordedCmdList::~PreRecordedCmdList() {
  shutdown();
}

void* PreRecordedCmdList::raw_cmd_list() const noexcept {
#ifdef ARCJET_ENABLE_GPU
  return static_cast<void*>(cmd_list_);
#else
  return nullptr;
#endif
}

size_t PreRecordedCmdList::mutable_patch_count() const noexcept {
#ifdef ARCJET_ENABLE_GPU
  return mutable_args_.size();
#else
  return 0;
#endif
}

Result<void> PreRecordedCmdList::init(ZeContext* ctx, bool request_mutable) {
  shutdown();
#ifndef ARCJET_ENABLE_GPU
  (void)ctx;
  (void)request_mutable;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!ctx || !ctx->is_initialized()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "PreRecordedCmdList::init: invalid ZeContext");
  }
  ctx_ = ctx;

  const bool want_cb_events = ZeContext::cb_events_enabled() && ctx_->has_counter_based_events();
  ze_command_list_desc_t cl_desc{};
  cl_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
  cl_desc.commandQueueGroupOrdinal = ctx_->device_info().compute_queue_ordinal;
  // Counter-Based Events on regular command lists require ZE_COMMAND_LIST_FLAG_IN_ORDER.
  cl_desc.flags = want_cb_events ? static_cast<ze_command_list_flags_t>(ZE_COMMAND_LIST_FLAG_IN_ORDER)
                                 : 0u;

  ze_result_t rc = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
  if (request_mutable) {
    ze_mutable_command_list_exp_desc_t mut_desc{};
    mut_desc.stype = ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_DESC;
    mut_desc.pNext = nullptr;
    mut_desc.flags = 0u;
    cl_desc.pNext = &mut_desc;
    rc = zeCommandListCreate(ctx_->context(), ctx_->device(), &cl_desc, &cmd_list_);
    if (rc == ZE_RESULT_SUCCESS) {
      ze_bool_t is_mut = 0;
      if (zeCommandListIsMutableExp(cmd_list_, &is_mut) == ZE_RESULT_SUCCESS && is_mut != 0) {
        is_mutable_ = true;
      }
    }
  }

  // Fallback to standard Regular Command List if mutable creation was not requested or unsupported.
  if (cmd_list_ == nullptr) {
    cl_desc.pNext = nullptr;
    rc = zeCommandListCreate(ctx_->context(), ctx_->device(), &cl_desc, &cmd_list_);
    if (rc != ZE_RESULT_SUCCESS) {
      shutdown();
      return Result<void>::Err(ErrorCode::GPU_ERROR, ze_cmd_err("zeCommandListCreate", rc));
    }
    is_mutable_ = false;
  }

  ze_fence_desc_t fdesc{};
  fdesc.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
  rc = zeFenceCreate(ctx_->compute_queue(), &fdesc, &fence_);
  if (rc != ZE_RESULT_SUCCESS) {
    shutdown();
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_cmd_err("zeFenceCreate", rc));
  }

  if (want_cb_events) {
    void* raw_cb = nullptr;
    if (ctx_->create_counter_based_event(&raw_cb, /*host_visible=*/false, /*non_immediate=*/true) &&
        raw_cb != nullptr) {
      cb_barrier_event_ = static_cast<ze_event_handle_t>(raw_cb);
      uses_cb_events_ = true;
    }
  }

  initialized_ = true;
  closed_ = false;
  return Result<void>::Ok();
#endif
}

void PreRecordedCmdList::shutdown() noexcept {
#ifdef ARCJET_ENABLE_GPU
  mutable_args_.clear();
  if (cb_barrier_event_) {
    zeEventDestroy(cb_barrier_event_);
    cb_barrier_event_ = nullptr;
  }
  if (fence_) {
    zeFenceDestroy(fence_);
    fence_ = nullptr;
  }
  if (cmd_list_) {
    zeCommandListDestroy(cmd_list_);
    cmd_list_ = nullptr;
  }
#endif
  ctx_ = nullptr;
  initialized_ = false;
  is_mutable_ = false;
  closed_ = false;
  uses_cb_events_ = false;
}

Result<void> PreRecordedCmdList::reset() {
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "PreRecordedCmdList not initialized");
  }
  mutable_args_.clear();
  const ze_result_t rc = zeCommandListReset(cmd_list_);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_cmd_err("zeCommandListReset", rc));
  }
  closed_ = false;
  return Result<void>::Ok();
#endif
}

Result<void> PreRecordedCmdList::close() {
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "PreRecordedCmdList not initialized");
  }
  const ze_result_t rc = zeCommandListClose(cmd_list_);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_cmd_err("zeCommandListClose", rc));
  }
  closed_ = true;
  return Result<void>::Ok();
#endif
}

void PreRecordedCmdList::reserve_mutable_patches(size_t count) {
#ifdef ARCJET_ENABLE_GPU
  mutable_args_.reserve(count);
#else
  (void)count;
#endif
}

Result<uint64_t> PreRecordedCmdList::next_mutable_command_id() {
#ifndef ARCJET_ENABLE_GPU
  return Result<uint64_t>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_ || !is_mutable_) {
    return Result<uint64_t>::Err(ErrorCode::UNSUPPORTED,
                                 "PreRecordedCmdList is not mutable");
  }
  ze_mutable_command_id_exp_desc_t id_desc{};
  id_desc.stype = ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_ID_EXP_DESC;
  id_desc.pNext = nullptr;
  id_desc.flags = ZE_MUTABLE_COMMAND_EXP_FLAG_KERNEL_ARGUMENTS;
  uint64_t cmd_id = 0;
  const ze_result_t rc = zeCommandListGetNextCommandIdExp(cmd_list_, &id_desc, &cmd_id);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<uint64_t>::Err(ErrorCode::GPU_ERROR,
                                 ze_cmd_err("zeCommandListGetNextCommandIdExp", rc));
  }
  return Result<uint64_t>::Ok(cmd_id);
#endif
}

Result<void> PreRecordedCmdList::register_mutable_u32_arg(uint64_t cmd_id,
                                                          uint32_t arg_index,
                                                          const uint32_t* value_ptr) {
#ifndef ARCJET_ENABLE_GPU
  (void)cmd_id;
  (void)arg_index;
  (void)value_ptr;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_ || !is_mutable_) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "PreRecordedCmdList is not mutable");
  }
  if (!value_ptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "register_mutable_u32_arg: null value_ptr");
  }
  ze_mutable_kernel_argument_exp_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_MUTABLE_KERNEL_ARGUMENT_EXP_DESC;
  desc.pNext = nullptr;
  desc.commandId = cmd_id;
  desc.argIndex = arg_index;
  desc.argSize = sizeof(uint32_t);
  desc.pArgValue = value_ptr;
  mutable_args_.push_back(desc);
  return Result<void>::Ok();
#endif
}

Result<void> PreRecordedCmdList::append_barrier() {
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "PreRecordedCmdList not initialized");
  }
  const ze_result_t rc =
      (uses_cb_events_ && cb_barrier_event_ != nullptr)
          ? zeCommandListAppendBarrier(cmd_list_, cb_barrier_event_, 0u, nullptr)
          : zeCommandListAppendBarrier(cmd_list_, nullptr, 0u, nullptr);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_cmd_err("zeCommandListAppendBarrier", rc));
  }
  return Result<void>::Ok();
#endif
}

Result<void> PreRecordedCmdList::append_memcpy(void* dst, const void* src, size_t bytes) {
#ifndef ARCJET_ENABLE_GPU
  (void)dst;
  (void)src;
  (void)bytes;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "PreRecordedCmdList not initialized");
  }
  if (bytes == 0) return Result<void>::Ok();
  const ze_result_t rc =
      zeCommandListAppendMemoryCopy(cmd_list_, dst, src, bytes, nullptr, 0u, nullptr);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             ze_cmd_err("zeCommandListAppendMemoryCopy", rc));
  }
  return Result<void>::Ok();
#endif
}

Result<void> PreRecordedCmdList::append_wait_event(const GpuHostEvent& ev) {
#ifndef ARCJET_ENABLE_GPU
  (void)ev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_ || !ev.is_initialized()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "append_wait_event: uninitialized command list or event");
  }
  auto h = static_cast<ze_event_handle_t>(ev.raw_event());
  const ze_result_t rc = zeCommandListAppendWaitOnEvents(cmd_list_, 1u, &h);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             ze_cmd_err("zeCommandListAppendWaitOnEvents", rc));
  }
  return Result<void>::Ok();
#endif
}

Result<void> PreRecordedCmdList::append_write_global_timestamp(uint64_t* dst_ptr) {
#ifndef ARCJET_ENABLE_GPU
  (void)dst_ptr;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_ || !dst_ptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "append_write_global_timestamp: invalid args");
  }
  const ze_result_t rc =
      zeCommandListAppendWriteGlobalTimestamp(cmd_list_, dst_ptr, nullptr, 0u, nullptr);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             ze_cmd_err("zeCommandListAppendWriteGlobalTimestamp", rc));
  }
  return Result<void>::Ok();
#endif
}

Result<void> PreRecordedCmdList::commit_mutable_updates() {
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "PreRecordedCmdList not initialized");
  }
  if (mutable_args_.empty()) {
    return Result<void>::Ok();
  }
  if (!is_mutable_) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "PreRecordedCmdList is not mutable");
  }

  // Link pre-allocated descriptors via pNext with zero heap allocations.
  for (size_t i = 0; i + 1 < mutable_args_.size(); ++i) {
    mutable_args_[i].pNext = &mutable_args_[i + 1];
  }
  mutable_args_.back().pNext = nullptr;

  ze_mutable_commands_exp_desc_t mut_cmds{};
  mut_cmds.stype = ZE_STRUCTURE_TYPE_MUTABLE_COMMANDS_EXP_DESC;
  mut_cmds.pNext = mutable_args_.data();
  mut_cmds.flags = 0u;

  ze_result_t rc = zeCommandListUpdateMutableCommandsExp(cmd_list_, &mut_cmds);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             ze_cmd_err("zeCommandListUpdateMutableCommandsExp", rc));
  }
  rc = zeCommandListClose(cmd_list_);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             ze_cmd_err("zeCommandListClose(after mutate)", rc));
  }
  closed_ = true;
  return Result<void>::Ok();
#endif
}

Result<void> PreRecordedCmdList::execute_async() {
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_ || !closed_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             "PreRecordedCmdList::execute_async: not initialized or not closed");
  }
  ze_result_t rc = zeFenceReset(fence_);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_cmd_err("zeFenceReset", rc));
  }
  rc = zeCommandQueueExecuteCommandLists(ctx_->compute_queue(), 1u, &cmd_list_, fence_);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR,
                             ze_cmd_err("zeCommandQueueExecuteCommandLists", rc));
  }
  return Result<void>::Ok();
#endif
}

Result<void> PreRecordedCmdList::wait_complete() {
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!initialized_) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "PreRecordedCmdList not initialized");
  }
  const ze_result_t rc = zeFenceHostSynchronize(fence_, UINT64_MAX);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_cmd_err("zeFenceHostSynchronize", rc));
  }
  return Result<void>::Ok();
#endif
}

Result<void> PreRecordedCmdList::execute_sync() {
  auto r = execute_async();
  if (!r.ok()) return r;
  return wait_complete();
}

// ============================================================================
// GpuTimestampProfiler
// ============================================================================

GpuTimestampProfiler::~GpuTimestampProfiler() {
  shutdown();
}

Result<void> GpuTimestampProfiler::init(ZeContext* ctx,
                                        ZeArenaAllocator* allocator,
                                        uint32_t max_slots) {
  shutdown();
#ifndef ARCJET_ENABLE_GPU
  (void)ctx;
  (void)allocator;
  (void)max_slots;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!ctx || !ctx->is_initialized() || !allocator || max_slots == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "GpuTimestampProfiler::init: invalid args");
  }
  ze_device_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
  const ze_result_t rc = zeDeviceGetProperties(ctx->device(), &props);
  if (rc != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, ze_cmd_err("zeDeviceGetProperties", rc));
  }
  // In Level Zero 1.2+, timerResolution is frequency in Hz; in 1.0, ns per tick.
  if (props.timerResolution > 100000ULL) {
    tick_ns_ = 1e9 / static_cast<double>(props.timerResolution);
  } else if (props.timerResolution > 0ULL) {
    tick_ns_ = static_cast<double>(props.timerResolution);
  } else {
    tick_ns_ = 52.0833333333;
  }
  if (props.timestampValidBits > 0u && props.timestampValidBits < 64u) {
    timestamp_mask_ = (1ULL << props.timestampValidBits) - 1ULL;
  } else {
    timestamp_mask_ = UINT64_MAX;
  }

  auto hres = allocator->alloc_host_handoff(static_cast<uint64_t>(max_slots) * sizeof(uint64_t));
  if (!hres.ok()) {
    return Result<void>::Err(hres.error(), hres.message());
  }
  allocator_ = allocator;
  slots_host_ = static_cast<uint64_t*>(hres.value());
  max_slots_ = max_slots;
  std::memset(slots_host_, 0, static_cast<size_t>(max_slots) * sizeof(uint64_t));
  return Result<void>::Ok();
#endif
}

void GpuTimestampProfiler::shutdown() noexcept {
  if (allocator_ && slots_host_) {
    allocator_->free_host_handoff(slots_host_);
  }
  allocator_ = nullptr;
  slots_host_ = nullptr;
  max_slots_ = 0;
}

double GpuTimestampProfiler::elapsed_us(uint32_t start_slot, uint32_t end_slot) const noexcept {
  if (!slots_host_ || start_slot >= max_slots_ || end_slot >= max_slots_) {
    return 0.0;
  }
  const uint64_t t0 = slots_host_[start_slot] & timestamp_mask_;
  const uint64_t t1 = slots_host_[end_slot] & timestamp_mask_;
  const uint64_t delta = (t1 >= t0) ? (t1 - t0) : ((timestamp_mask_ - t0) + t1 + 1ULL);
  return (static_cast<double>(delta) * tick_ns_) * 1e-3;
}

Result<void> init_cmdlist_kernels(ZeModuleCache* modules) {
#ifndef ARCJET_ENABLE_GPU
  (void)modules;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "init_cmdlist_kernels: null ZeModuleCache");
  }
  return modules->load_module("cmdlist_sync");
#endif
}

}  // namespace arcjet::runtime
