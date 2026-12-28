#include "launch_profiler.h"

#include <cstring>

namespace arcjet::runtime {

std::atomic<LaunchProfiler*> LaunchProfiler::current_{nullptr};

LaunchProfiler::~LaunchProfiler() {
  uninstall();
#ifdef ARCJET_ENABLE_GPU
  if (slots_ != nullptr) (void)zeMemFree(ctx_->context(), slots_);
#endif
}

Result<void> LaunchProfiler::init(ZeContext* ctx, uint32_t max_launches) {
#ifndef ARCJET_ENABLE_GPU
  (void)ctx;
  (void)max_launches;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (ctx == nullptr || !ctx->is_initialized() || max_launches == 0u || slots_ != nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "LaunchProfiler::init: invalid args");
  }
  ze_device_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
  if (zeDeviceGetProperties(ctx->device(), &props) != ZE_RESULT_SUCCESS ||
      props.timerResolution == 0u) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "LaunchProfiler: no device timer");
  }
  tick_ns_ = 1e9 / static_cast<double>(props.timerResolution);  // Hz in the 1.2 properties
  if (props.timestampValidBits > 0u && props.timestampValidBits < 64u) {
    mask_ = (1ULL << props.timestampValidBits) - 1ULL;
  }
  ze_host_mem_alloc_desc_t desc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
  const size_t bytes = static_cast<size_t>(max_launches) * 2u * sizeof(uint64_t);
  void* p = nullptr;
  if (zeMemAllocHost(ctx->context(), &desc, bytes, 64u, &p) != ZE_RESULT_SUCCESS) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "LaunchProfiler: timestamp buffer");
  }
  std::memset(p, 0, bytes);
  ctx_ = ctx;
  slots_ = static_cast<uint64_t*>(p);
  cap_ = max_launches;
  launches_.reserve(max_launches);
  return Result<void>::Ok();
#endif
}

void LaunchProfiler::install() noexcept { current_.store(this, std::memory_order_relaxed); }

void LaunchProfiler::uninstall() noexcept {
  LaunchProfiler* self = this;
  (void)current_.compare_exchange_strong(self, nullptr);
}

#ifdef ARCJET_ENABLE_GPU
void LaunchProfiler::begin(ze_command_list_handle_t cl) {
  if (launches_.size() >= cap_) return;
  begin_ok_ = zeCommandListAppendWriteGlobalTimestamp(cl, slots_ + 2u * launches_.size(), nullptr, 0,
                                                      nullptr) == ZE_RESULT_SUCCESS;
}

void LaunchProfiler::end(ze_command_list_handle_t cl, ze_kernel_handle_t kern) {
  if (launches_.size() >= cap_) {
    ++dropped_;
    return;
  }
  const bool end_ok = zeCommandListAppendWriteGlobalTimestamp(
                          cl, slots_ + 2u * launches_.size() + 1u, nullptr, 0, nullptr) == ZE_RESULT_SUCCESS;
  char name[128] = {};
  size_t n = sizeof(name);
  if (zeKernelGetName(kern, &n, name) != ZE_RESULT_SUCCESS) std::strcpy(name, "?");
  launches_.push_back({stage_, name, begin_ok_ && end_ok});
  begin_ok_ = false;
}
#endif

std::map<std::string, LaunchProfiler::Row> LaunchProfiler::add_up(const std::vector<Launch>& launches,
                                                                  const uint64_t* slots, uint64_t mask,
                                                                  double tick_ns, uint32_t& unstamped) {
  std::map<std::string, Row> rows;
  for (size_t i = 0; i < launches.size(); ++i) {
    if (!launches[i].stamped) {
      ++unstamped;
      continue;
    }
    const uint64_t ticks = (slots[2u * i + 1u] - slots[2u * i]) & mask;
    Row& r = rows[std::string(launches[i].stage) + "/" + launches[i].kernel];
    ++r.launches;
    r.us += static_cast<double>(ticks) * tick_ns * 1e-3;
  }
  return rows;
}

std::map<std::string, LaunchProfiler::Row> LaunchProfiler::collect() {
  auto rows = add_up(launches_, slots_, mask_, tick_ns_, unstamped_);
  launches_.clear();
  return rows;
}

}  // namespace arcjet::runtime
