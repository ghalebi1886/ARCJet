#include "encoder_gpu_ze.h"

#include <chrono>
#include <new>
#include <sstream>
#include <unordered_map>

#include "ze_arena.h"
#include "ze_context.h"
#include "ze_device_session.h"
#include "ze_module.h"

namespace arcjet::vision {
namespace {

// Work-group size of the kernels that are a flat 1D or 2D grid. The dpas kernels take theirs from
// GpuPipeline::kMatmulSubgroups and kAttentionSubgroups.
constexpr uint32_t kGroup = 64;

// AOT modules that make_ze_vision_device() loads (src/kernels/xe/vision/CMakeLists.txt).
constexpr const char* kModules[] = {"vision_encoder"};

using Clock = std::chrono::steady_clock;

// Kernel arguments: pointers to the caller's values, in argument order.
struct KernelArgs {
  const void* values[12];
  size_t sizes[12];
  uint32_t count = 0;
  template <class T>
  void add(const T& value) {
    values[count] = &value;
    sizes[count] = sizeof(T);
    ++count;
  }
};

std::string hex_rc(const char* what, uint32_t rc) {
  std::ostringstream oss;
  oss << what << " rc=0x" << std::hex << rc;
  return oss.str();
}

}  // namespace

struct ZeVisionDevice::Impl {
  // Owned session is created ONLY for standalone callers passing `shared_session == nullptr`.
  // In `arcjet-server`, `session` borrows the process-wide `ZeDeviceSession` so opening/closing
  // the vision encoder NEVER creates or destroys a `ZeContext`, `ZeArenaAllocator`, or queues.
  std::unique_ptr<arcjet::runtime::ZeDeviceSession> owned_session;
  arcjet::runtime::ZeDeviceSession* session = nullptr;
  // Vision keeps its own module cache and private Regular Compute Command List + fence on
  // `session->ctx`, allocating all Vision device arenas directly through `session->allocator`
  // (`zero_fill=false, allow_keeper=false, persistent=false`) and freeing ONLY its own pointers.
  arcjet::runtime::ZeModuleCache modules;
  std::unordered_map<void*, size_t> sizes;
  ze_command_list_handle_t vision_cl = nullptr;
  ze_fence_handle_t vision_fence = nullptr;
  bool vision_fence_submitted = false;

  ~Impl() {
    // 1. Drain in-flight Vision fence (if submitted) & session queues BEFORE freeing any arena,
    //    module, fence, or command list.
    constexpr uint64_t kTeardownDrainNs = 5000000000ULL;
    if (vision_fence != nullptr && vision_fence_submitted) {
      (void)zeFenceHostSynchronize(vision_fence, kTeardownDrainNs);
      vision_fence_submitted = false;
    }
    if (session != nullptr && session->ctx.is_initialized()) {
      session->ctx.drain_queues();
    }
    // 2. Release ONLY Vision's own device allocations from `session->allocator` (never call
    //    `shutdown()` on a borrowed `shared_session->allocator`).
    if (session != nullptr) {
      for (const auto& kv : sizes) {
        session->allocator.free_device_arena(kv.first);
      }
    }
    sizes.clear();
    // 3. Destroy Vision modules, fence, and CL BEFORE `owned_session` (if any).
    modules.shutdown();
    if (vision_fence != nullptr) {
      zeFenceDestroy(vision_fence);
      vision_fence = nullptr;
    }
    if (vision_cl != nullptr) {
      zeCommandListDestroy(vision_cl);
      vision_cl = nullptr;
    }
    session = nullptr;
  }
};

ZeVisionDevice::ZeVisionDevice() : impl_(std::make_unique<Impl>()) {}
ZeVisionDevice::~ZeVisionDevice() = default;

void* ZeVisionDevice::ze_context_handle() const noexcept {
  if (!impl_ || !impl_->session) return nullptr;
  return static_cast<void*>(impl_->session->ctx.context());
}

bool ZeVisionDevice::init(std::string* error,
                          arcjet::runtime::ZeDeviceSession* shared_session) {
  if (shared_session != nullptr) {
    impl_->session = shared_session;
  } else {
    impl_->owned_session = std::make_unique<arcjet::runtime::ZeDeviceSession>();
    impl_->session = impl_->owned_session.get();
  }
  if (!impl_->session->ctx.is_initialized()) {
    auto r = impl_->session->ctx.init();
    if (!r.ok()) {
      *error = "Level Zero: " + r.message();
      return false;
    }
  }
  if (!impl_->session->allocator.is_initialized()) {
    // Preserve any custom `min_host_headroom_bytes` already configured on `shared_session`.
    auto r = impl_->session->allocator.init(&impl_->session->ctx);
    if (!r.ok()) {
      *error = "ZeArenaAllocator: " + r.message();
      return false;
    }
  }
  auto r = impl_->modules.init(&impl_->session->ctx);
  if (!r.ok()) {
    *error = "ZeModuleCache: " + r.message();
    return false;
  }
  for (const char* module : kModules) {
    r = impl_->modules.load_module(module);
    if (!r.ok()) {
      *error = std::string("AOT module ") + module + ": " + r.message();
      return false;
    }
  }
  // Private Regular Compute Command List + fence (ADR-0001: NEVER Immediate CL, and NEVER touch
  // `session->ctx.primary_cmd_list()` owned by the LLM runner).
  ze_command_list_desc_t cl_desc{};
  cl_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
  cl_desc.commandQueueGroupOrdinal = impl_->session->ctx.device_info().compute_queue_ordinal;
  ze_result_t rc = zeCommandListCreate(impl_->session->ctx.context(), impl_->session->ctx.device(),
                                       &cl_desc, &impl_->vision_cl);
  if (rc != ZE_RESULT_SUCCESS || impl_->vision_cl == nullptr) {
    impl_->vision_cl = nullptr;
    *error = hex_rc("zeCommandListCreate(vision)", static_cast<uint32_t>(rc));
    return false;
  }
  ze_fence_desc_t fdesc{};
  fdesc.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
  rc = zeFenceCreate(impl_->session->ctx.compute_queue(), &fdesc, &impl_->vision_fence);
  if (rc != ZE_RESULT_SUCCESS || impl_->vision_fence == nullptr) {
    impl_->vision_fence = nullptr;
    *error = hex_rc("zeFenceCreate(vision)", static_cast<uint32_t>(rc));
    return false;
  }
  device_name_ = impl_->session->ctx.device_info().name;
  return true;
}

void* ZeVisionDevice::alloc(size_t bytes) {
  if (!last_error_.empty()) return nullptr;
  // Vision weight and activation buffers are 100% written before read and transient across idle
  // closes: allocate through `session->allocator` with zero_fill=false, allow_keeper=false,
  // persistent=false so no private ZeArenaAllocator is created and only Vision's arenas are freed.
  arcjet::runtime::ArenaAllocOptions opts{};
  opts.zero_fill = false;
  opts.allow_keeper = false;
  opts.persistent = false;
  auto r = impl_->session->allocator.allocate_arena(bytes == 0 ? 1 : bytes, opts);
  if (!r.ok()) {
    out_of_memory_ = classify_vision_alloc_oom(r.error());
    last_error_ = "alloc_device_arena(" + std::to_string(bytes) + "): " + r.message();
    return nullptr;
  }
  void* p = r.value();
  impl_->sizes[p] = bytes;
  stats_.live_device_bytes += bytes;
  if (stats_.live_device_bytes > stats_.peak_device_bytes) stats_.peak_device_bytes = stats_.live_device_bytes;
  return p;
}

void ZeVisionDevice::release(void* p) {
  if (p == nullptr) return;
  const auto it = impl_->sizes.find(p);
  if (it != impl_->sizes.end()) {
    stats_.live_device_bytes -= it->second;
    impl_->sizes.erase(it);
    impl_->session->allocator.free_device_arena(p);
  }
}

void ZeVisionDevice::upload(void* dst, const void* src, size_t bytes) {
  if (!last_error_.empty()) return;
  // Route Vision transfers strictly through CCS0 (compute queue) so ZERO BCS0 submits occur!
  auto r = impl_->session->allocator.upload_to_device_on_compute(dst, src, bytes);
  if (!r.ok()) last_error_ = "upload_to_device: " + r.message();
}

void ZeVisionDevice::download(void* dst, const void* src, size_t bytes) {
  if (!last_error_.empty()) return;
  // Route Vision transfers strictly through CCS0 (compute queue) so ZERO BCS0 submits occur!
  auto r = impl_->session->allocator.download_from_device_on_compute(dst, src, bytes);
  if (!r.ok()) last_error_ = "download_from_device: " + r.message();
}

void ZeVisionDevice::sync() {
  // Every launch is submitted and synchronised before it returns.
}

void ZeVisionDevice::stage(const char* name) {
  stage_ = (name != nullptr && name[0] != '\0') ? name : "other";
}

void ZeVisionDevice::reset_stats() {
  // Timing only: the memory counters keep running, because the weight buffers stay allocated.
  stats_.stages.clear();
  stats_.launches = 0;
  stats_.total_ms = 0.0;
  stats_.longest_launch_ms = 0.0;
  stats_.longest_launch.clear();
}

bool ZeVisionDevice::launch(const char* module, const char* kernel, uint32_t gx, uint32_t gy,
                            uint32_t local_x, const void* const* values, const size_t* sizes,
                            uint32_t count) {
  if (!last_error_.empty()) return false;
  auto k_res = impl_->modules.get_kernel(module, kernel);
  if (!k_res.ok()) {
    last_error_ = std::string("kernel ") + module + "::" + kernel + ": " + k_res.message();
    return false;
  }
  const ze_kernel_handle_t k = k_res.value();
  for (uint32_t i = 0; i < count; ++i) {
    const ze_result_t rc = zeKernelSetArgumentValue(k, i, sizes[i], values[i]);
    if (rc != ZE_RESULT_SUCCESS) {
      last_error_ = hex_rc("zeKernelSetArgumentValue", static_cast<uint32_t>(rc));
      return false;
    }
  }
  ze_result_t rc = zeKernelSetGroupSize(k, local_x, 1u, 1u);
  if (rc != ZE_RESULT_SUCCESS) {
    last_error_ = hex_rc("zeKernelSetGroupSize", static_cast<uint32_t>(rc));
    return false;
  }
  rc = zeCommandListReset(impl_->vision_cl);
  if (rc != ZE_RESULT_SUCCESS) {
    last_error_ = hex_rc("zeCommandListReset(vision)", static_cast<uint32_t>(rc));
    return false;
  }
  const ze_group_count_t groups{gx, gy, 1u};
  const auto t0 = Clock::now();
  rc = zeCommandListAppendLaunchKernel(impl_->vision_cl, k, &groups, nullptr, 0u, nullptr);
  if (rc != ZE_RESULT_SUCCESS) {
    last_error_ = hex_rc("zeCommandListAppendLaunchKernel", static_cast<uint32_t>(rc));
    return false;
  }
  rc = zeCommandListClose(impl_->vision_cl);
  if (rc != ZE_RESULT_SUCCESS) {
    last_error_ = hex_rc("zeCommandListClose(vision)", static_cast<uint32_t>(rc));
    return false;
  }
  rc = zeFenceReset(impl_->vision_fence);
  if (rc != ZE_RESULT_SUCCESS) {
    last_error_ = hex_rc("zeFenceReset(vision)", static_cast<uint32_t>(rc));
    return false;
  }
  rc = zeCommandQueueExecuteCommandLists(impl_->session->ctx.compute_queue(), 1u, &impl_->vision_cl,
                                         impl_->vision_fence);
  if (rc != ZE_RESULT_SUCCESS) {
    last_error_ = std::string("submit_and_sync(") + kernel + "): " +
                  hex_rc("zeCommandQueueExecuteCommandLists(vision)", static_cast<uint32_t>(rc));
    return false;
  }
  impl_->vision_fence_submitted = true;
  rc = zeFenceHostSynchronize(impl_->vision_fence, UINT64_MAX);
  if (rc != ZE_RESULT_SUCCESS) {
    last_error_ = std::string("submit_and_sync(") + kernel + "): " +
                  hex_rc("zeFenceHostSynchronize(vision)", static_cast<uint32_t>(rc));
    return false;
  }
  impl_->vision_fence_submitted = false;
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

  ZeStageStats* stage = nullptr;
  for (ZeStageStats& s : stats_.stages) {
    if (s.name == stage_) {
      stage = &s;
      break;
    }
  }
  if (stage == nullptr) {
    stats_.stages.push_back(ZeStageStats{stage_, 0, 0.0, 0.0});
    stage = &stats_.stages.back();
  }
  stage->launches += 1;
  stage->total_ms += ms;
  if (ms > stage->longest_ms) stage->longest_ms = ms;
  stats_.launches += 1;
  stats_.total_ms += ms;
  if (ms > stats_.longest_launch_ms) {
    stats_.longest_launch_ms = ms;
    stats_.longest_launch = stage_ + "/" + kernel;
  }
  return true;
}

void ZeVisionDevice::f32_to_f16(const float* src, void* dst, uint32_t count) {
  KernelArgs args;
  args.add(src);
  args.add(dst);
  args.add(count);
  launch(kModules[0], "vision_f32_to_f16", (count + kGroup - 1u) / kGroup, 1u, kGroup, args.values,
         args.sizes, args.count);
}

void ZeVisionDevice::matmul(const void* a, const void* w, const void* bias, const void* resid,
                            void* c, uint32_t M, uint32_t N, uint32_t K, uint32_t act,
                            uint32_t out_f32) {
  KernelArgs args;
  args.add(a);
  args.add(w);
  args.add(bias);
  args.add(resid);
  args.add(c);
  args.add(M);
  args.add(N);
  args.add(K);
  args.add(act);
  args.add(out_f32);
  if (GpuPipeline::matmul_uses_dpas(M)) {
    constexpr uint32_t kRows = GpuPipeline::kMatmulSubgroups * GpuPipeline::kMatmulTileRows;
    launch(kModules[0], "vision_matmul_f16_xmx", (N + 15u) / 16u, (M + kRows - 1u) / kRows,
           GpuPipeline::kMatmulSubgroups * 8u, args.values, args.sizes, args.count);
  } else {
    launch(kModules[0], "vision_matmul_f16", (N + kGroup - 1u) / kGroup, M, kGroup, args.values,
           args.sizes, args.count);
  }
}

void ZeVisionDevice::layernorm(const void* x, const void* w, const void* b, void* out,
                               uint32_t rows, uint32_t width, uint32_t in_f32) {
  const void* xh = (in_f32 != 0u) ? nullptr : x;
  const void* xf = (in_f32 != 0u) ? x : nullptr;
  KernelArgs args;
  args.add(xh);
  args.add(xf);
  args.add(w);
  args.add(b);
  args.add(out);
  args.add(rows);
  args.add(width);
  args.add(in_f32);
  launch(kModules[0], "vision_layernorm_f16", (rows + kGroup - 1u) / kGroup, 1u, kGroup, args.values,
         args.sizes, args.count);
}

void ZeVisionDevice::pos_embed_add(const void* table, void* x, uint32_t grid_h, uint32_t grid_w,
                                   uint32_t frames) {
  KernelArgs args;
  args.add(table);
  args.add(x);
  args.add(grid_h);
  args.add(grid_w);
  args.add(frames);
  launch(kModules[0], "vision_pos_embed_add_f16", (grid_h * grid_w + kGroup - 1u) / kGroup, frames,
         kGroup, args.values, args.sizes, args.count);
}

void ZeVisionDevice::rotary_tables(void* cosv, void* sinv, uint32_t grid_h, uint32_t grid_w,
                                   uint32_t frames) {
  KernelArgs args;
  args.add(cosv);
  args.add(sinv);
  args.add(grid_h);
  args.add(grid_w);
  args.add(frames);
  launch(kModules[0], "vision_rotary_tables_f16", (grid_h * grid_w + kGroup - 1u) / kGroup, frames,
         kGroup, args.values, args.sizes, args.count);
}

void ZeVisionDevice::rotary_qkv(void* qkv, const void* cosv, const void* sinv, uint32_t tokens) {
  KernelArgs args;
  args.add(qkv);
  args.add(cosv);
  args.add(sinv);
  args.add(tokens);
  launch(kModules[0], "vision_rotary_qkv_f16", (tokens + kGroup - 1u) / kGroup,
         2u * Geometry::kHeads, kGroup, args.values, args.sizes, args.count);
}

void ZeVisionDevice::pack_qkv(const void* qkv, void* packed, uint32_t frame, uint32_t frames) {
  KernelArgs args;
  args.add(qkv);
  args.add(packed);
  args.add(frame);
  args.add(frames);
  const uint32_t items = ((frame + 15u) / 16u) * 8u;  // token pairs up to the padded frame
  launch(kModules[0], "vision_pack_qkv_f16", (items + kGroup - 1u) / kGroup, frames * Geometry::kHeads,
         kGroup, args.values, args.sizes, args.count);
}

void ZeVisionDevice::attention_xmx(const void* packed, void* out, uint32_t frame, uint32_t frames,
                                   uint32_t q_base, uint32_t q_count) {
  KernelArgs args;
  args.add(packed);
  args.add(out);
  args.add(frame);
  args.add(frames);
  args.add(q_base);
  args.add(q_count);
  constexpr uint32_t kQueries = GpuPipeline::kAttentionSubgroups * 8u;
  launch(kModules[0], "vision_attention_xmx", (q_count + kQueries - 1u) / kQueries,
         frames * Geometry::kHeads, kQueries, args.values, args.sizes, args.count);
}

std::string missing_vision_kernels() {
  // Only the search path is used; the context is not touched and no device is opened.
  arcjet::runtime::ZeContext ctx;
  arcjet::runtime::ZeModuleCache modules;
  if (const auto r = modules.init(&ctx); !r.ok()) return r.message();
  for (const char* module : kModules) {
    if (modules.resolve_module_path(module).empty()) {
      return std::string("the kernel file ") + module + "_" + ARCJET_OCLOC_DEVICE_STR +
             ".bin is missing (target xe_vision_aot)";
    }
  }
  return {};
}

std::unique_ptr<ZeVisionDevice> make_ze_vision_device(
    std::string* error, arcjet::runtime::ZeDeviceSession* shared_session) {
  std::unique_ptr<ZeVisionDevice> dev(new ZeVisionDevice());
  std::string err;
  if (!dev->init(&err, shared_session)) {
    if (error != nullptr) *error = err;
    return nullptr;
  }
  return dev;
}

bool GpuEncoder::encode(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                        float* out, std::string* error, const std::function<bool()>& yield) {
  (void)dev_->take_out_of_memory();
  const bool ok = gpu_->encode(pixels, grid_t, grid_h, grid_w, out, error, yield);
  if (!ok && dev_->take_out_of_memory()) throw std::bad_alloc();
  return ok;
}

std::unique_ptr<GpuEncoder> make_gpu_encoder(
    const WeightFile& file, std::string* why, bool* out_of_memory,
    arcjet::runtime::ZeDeviceSession* shared_session) {
  std::string err;
  std::unique_ptr<ZeVisionDevice> dev = make_ze_vision_device(&err, shared_session);
  if (dev == nullptr) {
    if (why != nullptr) *why = err;
    return nullptr;
  }
  auto gpu = std::make_unique<GpuPipeline>(dev.get(), file);
  if (!gpu->ok() || !dev->last_error().empty()) {
    if (out_of_memory != nullptr) *out_of_memory = dev->take_out_of_memory();
    if (why != nullptr) *why = dev->last_error().empty() ? gpu->init_error() : dev->last_error();
    return nullptr;
  }
  return std::unique_ptr<GpuEncoder>(new GpuEncoder(std::move(dev), std::move(gpu)));
}

}  // namespace arcjet::vision
