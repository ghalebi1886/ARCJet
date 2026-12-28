#include "arcjet/xt_gpu_encoder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <sstream>
#include <utility>

#ifdef ARCJET_ENABLE_GPU
#include <level_zero/ze_api.h>
#endif

namespace arcjet::pack {
namespace {

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a > UINT64_MAX - b) return false;
  out = a + b;
  return true;
}

bool checked_sum_u64(std::initializer_list<uint64_t> vals, uint64_t& out) noexcept {
  uint64_t acc = 0ULL;
  for (uint64_t v : vals) {
    if (!checked_add_u64(acc, v, acc)) return false;
  }
  out = acc;
  return true;
}

XtGpuDeviceTables build_gpu_device_tables() {
  XtGpuDeviceTables dt{};
  dt.meta_u32.assign(XT_RATE_COUNT * 32u, 0u);
  dt.meta_c_unit.assign(XT_RATE_COUNT, 0.0f);

  for (uint32_t r = 0; r < XT_RATE_COUNT; ++r) {
    const auto rate = static_cast<xt::XtRate>(r);
    const auto& tr = get_xt_trellis(rate);
    const uint32_t mbase = r * 32u;
    const uint32_t edge_base = static_cast<uint32_t>(dt.fwd_prev_all.size());
    const uint32_t rules_off = static_cast<uint32_t>(dt.new_rules_all.size());

    dt.meta_u32[mbase + 0u] = tr.q_dwords;
    dt.meta_u32[mbase + 1u] = tr.p_dwords;
    dt.meta_u32[mbase + 2u] = tr.lane_bits;
    dt.meta_u32[mbase + 3u] = tr.lanes_per_dword;
    dt.meta_u32[mbase + 4u] = tr.ring_cols;
    dt.meta_u32[mbase + 5u] = edge_base;
    dt.meta_u32[mbase + 6u] = rules_off;
    dt.meta_u32[mbase + 7u] = static_cast<uint32_t>(tr.new_bits.size());
    dt.meta_c_unit[r] = static_cast<float>(tr.c_unit);

    for (uint32_t j = 0; j < tr.p_dwords; ++j) {
      dt.meta_u32[mbase + 8u + j] =
          static_cast<uint32_t>(tr.sin_bits[j]) |
          (static_cast<uint32_t>(tr.lw_bits[j]) << 8) |
          (static_cast<uint32_t>(tr.so_bits[j]) << 16);
      dt.meta_u32[mbase + 16u + j] = tr.phase_edge_offset[j];
    }

    dt.fwd_prev_all.insert(dt.fwd_prev_all.end(), tr.fwd_prev_state.begin(),
                           tr.fwd_prev_state.end());
    for (int8_t sv : tr.fwd_signed_val) {
      dt.fwd_val_all.push_back(static_cast<int16_t>(sv));
    }
    dt.bwd_w_all.insert(dt.bwd_w_all.end(), tr.bwd_edge_w.begin(), tr.bwd_edge_w.end());

    for (const auto& nb : tr.new_bits) {
      const uint32_t g_biased =
          static_cast<uint32_t>(static_cast<int32_t>(nb.lane_group_off) + 8) & 15u;
      const uint32_t packed_rule =
          (static_cast<uint32_t>(nb.win_bit_pos) & 15u) |
          ((static_cast<uint32_t>(nb.payload_dword) & 7u) << 4) |
          ((static_cast<uint32_t>(nb.bit_in_lane) & 7u) << 7) |
          (g_biased << 10) |
          ((static_cast<uint32_t>(nb.phase_j) & 7u) << 14);
      dt.new_rules_all.push_back(packed_rule);
    }
  }
  return dt;
}

#ifdef ARCJET_ENABLE_GPU
uint64_t read_linux_mem_available_bytes() noexcept {
  std::ifstream is("/proc/meminfo");
  if (!is) return 0ULL;
  std::string key;
  uint64_t val_kb = 0ULL;
  std::string unit;
  while (is >> key >> val_kb >> unit) {
    if (key == "MemAvailable:") return val_kb * 1024ULL;
  }
  return 0ULL;
}

Result<void> check_ze(ze_result_t rc, const char* what) {
  if (rc == ZE_RESULT_SUCCESS) return Result<void>::Ok();
  std::ostringstream oss;
  oss << what << " failed with ze_result_t=0x" << std::hex << static_cast<uint32_t>(rc);
  return Result<void>::Err(ErrorCode::GPU_ERROR, oss.str());
}
#endif

}  // namespace

const XtGpuDeviceTables& get_xt_gpu_device_tables() {
  static const XtGpuDeviceTables kTables = build_gpu_device_tables();
  return kTables;
}

Result<void> check_xt_gpu_memory_budget(uint64_t max_single_alloc_bytes,
                                        uint64_t total_needed_bytes,
                                        uint64_t mem_available_bytes,
                                        bool is_linux) {
  constexpr uint64_t kTwoGiB = 2ULL * 1024ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kMinHeadroom = 6ULL * 1024ULL * 1024ULL * 1024ULL;

  if (max_single_alloc_bytes > kTwoGiB) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                             "XtGpuEncoder: device buffer exceeds ADR-0002 2 GiB cap");
  }
  if (is_linux && mem_available_bytes == 0ULL) {
    return Result<void>::Err(
        ErrorCode::OUT_OF_MEMORY,
        "XtGpuEncoder: refused allocation because /proc/meminfo MemAvailable could not be read");
  }
  if (mem_available_bytes > 0ULL &&
      (mem_available_bytes <= total_needed_bytes ||
       (mem_available_bytes - total_needed_bytes) < kMinHeadroom)) {
    return Result<void>::Err(
        ErrorCode::OUT_OF_MEMORY,
        "XtGpuEncoder: refused allocation to preserve ADR-0003 >= 6 GiB host RAM headroom");
  }
  (void)checked_sum_u64;
  return Result<void>::Ok();
}

Result<XtGpuPlanBuffers> prepare_xt_gpu_plan_buffers(const xt::XtColumnPlan& plan,
                                                     const double* h_reg_kk,
                                                     const XtEncodeOptions& opts) {
  auto sched_res = prepare_xt_schedule(plan, h_reg_kk, opts);
  if (!sched_res.ok()) {
    return Result<XtGpuPlanBuffers>::Err(sched_res.error(), sched_res.message());
  }
  XtPreparedSchedule sched = std::move(sched_res.value());

  XtGpuPlanBuffers pb{};
  pb.trellis_order = std::move(sched.trellis_order);
  pb.d_weights = std::move(sched.d_weights);
  pb.has_ldlq = sched.has_ldlq;
  pb.any_psp = sched.any_psp;
  pb.scale_mult = sched.scale_mult;
  pb.ring_use_psp.resize(sched.segs.size(), 0u);
  for (size_t i = 0; i < sched.segs.size(); ++i) {
    pb.ring_use_psp[i] = sched.segs[i].use_psp ? 1u : 0u;
  }
  if (sched.has_ldlq && !sched.lam_kk.empty()) {
    pb.lam_kk = std::move(sched.lam_kk);
  } else {
    pb.lam_kk.assign(1u, 0.0f);
  }
  return Result<XtGpuPlanBuffers>::Ok(std::move(pb));
}

struct XtGpuEncoder::Impl {
  mutable std::mutex mu;
  bool initialized = false;
#ifdef ARCJET_ENABLE_GPU
  ze_driver_handle_t driver = nullptr;
  ze_device_handle_t device = nullptr;
  ze_context_handle_t context = nullptr;
  ze_command_queue_handle_t queue = nullptr;
  ze_command_list_handle_t cmd_list = nullptr;
  ze_fence_handle_t fence = nullptr;
  ze_module_handle_t module = nullptr;
  ze_kernel_handle_t kernel = nullptr;

  void* d_meta_u32 = nullptr;
  void* d_meta_c_unit = nullptr;
  void* d_fwd_prev = nullptr;
  void* d_fwd_val = nullptr;
  void* d_bwd_w = nullptr;
  void* d_new_rules = nullptr;

  void free_dev(void*& p) noexcept {
    if (p != nullptr && context != nullptr) {
      (void)zeMemFree(context, p);
    }
    p = nullptr;
  }

  void reset_handles() noexcept {
    if (queue != nullptr) (void)zeCommandQueueSynchronize(queue, UINT64_MAX);
    free_dev(d_meta_u32);
    free_dev(d_meta_c_unit);
    free_dev(d_fwd_prev);
    free_dev(d_fwd_val);
    free_dev(d_bwd_w);
    free_dev(d_new_rules);
    if (kernel != nullptr) {
      (void)zeKernelDestroy(kernel);
      kernel = nullptr;
    }
    if (module != nullptr) {
      (void)zeModuleDestroy(module);
      module = nullptr;
    }
    if (fence != nullptr) {
      (void)zeFenceDestroy(fence);
      fence = nullptr;
    }
    if (cmd_list != nullptr) {
      (void)zeCommandListDestroy(cmd_list);
      cmd_list = nullptr;
    }
    if (queue != nullptr) {
      (void)zeCommandQueueDestroy(queue);
      queue = nullptr;
    }
    if (context != nullptr) {
      (void)zeContextDestroy(context);
      context = nullptr;
    }
    device = nullptr;
    driver = nullptr;
    initialized = false;
  }

  Result<void> init_locked(const std::string& aot_bin_path) {
    if (initialized) return Result<void>::Ok();
    reset_handles();

    struct CleanupOnFail {
      Impl* self = nullptr;
      bool committed = false;
      ~CleanupOnFail() {
        if (!committed && self != nullptr) self->reset_handles();
      }
    } guard{this, false};

    auto r = check_ze(zeInit(ZE_INIT_FLAG_GPU_ONLY), "zeInit");
    if (!r.ok()) return r;

    uint32_t driver_count = 0u;
    r = check_ze(zeDriverGet(&driver_count, nullptr), "zeDriverGet(count)");
    if (!r.ok() || driver_count == 0u) {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "No Level Zero GPU driver found");
    }
    std::vector<ze_driver_handle_t> drivers(driver_count);
    r = check_ze(zeDriverGet(&driver_count, drivers.data()), "zeDriverGet");
    if (!r.ok()) return r;

    for (auto drv : drivers) {
      uint32_t dev_count = 0u;
      if (zeDeviceGet(drv, &dev_count, nullptr) != ZE_RESULT_SUCCESS || dev_count == 0u) continue;
      std::vector<ze_device_handle_t> devs(dev_count);
      if (zeDeviceGet(drv, &dev_count, devs.data()) != ZE_RESULT_SUCCESS) continue;
      for (auto dev : devs) {
        ze_device_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        if (zeDeviceGetProperties(dev, &props) == ZE_RESULT_SUCCESS &&
            props.type == ZE_DEVICE_TYPE_GPU) {
          driver = drv;
          device = dev;
          break;
        }
      }
      if (device != nullptr) break;
    }
    if (device == nullptr) {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "No Intel Level Zero GPU device found");
    }

    ze_context_desc_t cdesc{ZE_STRUCTURE_TYPE_CONTEXT_DESC, nullptr, 0};
    r = check_ze(zeContextCreate(driver, &cdesc, &context), "zeContextCreate");
    if (!r.ok()) return r;

    uint32_t qgrp_count = 0u;
    r = check_ze(zeDeviceGetCommandQueueGroupProperties(device, &qgrp_count, nullptr),
                 "zeDeviceGetCommandQueueGroupProperties(count)");
    if (!r.ok() || qgrp_count == 0u) {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "No command queue groups on device");
    }
    std::vector<ze_command_queue_group_properties_t> qgrps(qgrp_count);
    for (auto& g : qgrps) g.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    r = check_ze(zeDeviceGetCommandQueueGroupProperties(device, &qgrp_count, qgrps.data()),
                 "zeDeviceGetCommandQueueGroupProperties");
    if (!r.ok()) return r;

    uint32_t compute_ord = 0u;
    for (uint32_t i = 0; i < qgrp_count; ++i) {
      if ((qgrps[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) != 0u) {
        compute_ord = i;
        break;
      }
    }

    ze_command_queue_desc_t qdesc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
                                  nullptr,
                                  compute_ord,
                                  0u,
                                  0u,
                                  ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
                                  ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
    r = check_ze(zeCommandQueueCreate(context, device, &qdesc, &queue), "zeCommandQueueCreate");
    if (!r.ok()) return r;

    // ADR-0001: Regular command list only (never Immediate CL).
    ze_command_list_desc_t cldesc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, compute_ord, 0u};
    r = check_ze(zeCommandListCreate(context, device, &cldesc, &cmd_list), "zeCommandListCreate");
    if (!r.ok()) return r;

    ze_fence_desc_t fdesc{ZE_STRUCTURE_TYPE_FENCE_DESC, nullptr, 0u};
    r = check_ze(zeFenceCreate(queue, &fdesc, &fence), "zeFenceCreate");
    if (!r.ok()) return r;

#ifndef ARCJET_OCLOC_DEVICE_STR
#define ARCJET_OCLOC_DEVICE_STR "arl-h"
#endif
    const std::string bin_name = std::string("xe_xt_viterbi_enc_") + ARCJET_OCLOC_DEVICE_STR + ".bin";
    std::vector<std::string> candidates;
    if (!aot_bin_path.empty()) candidates.push_back(aot_bin_path);
    if (const char* env_dir = std::getenv("ARCJET_XE_BIN_DIR")) {
      candidates.push_back(std::string(env_dir) + "/" + bin_name);
    }
#ifdef ARCJET_DEFAULT_XE_BIN_DIR
    candidates.push_back(std::string(ARCJET_DEFAULT_XE_BIN_DIR) + "/" + bin_name);
#endif
    candidates.push_back("/app/xe_bins/" + bin_name);

    std::vector<uint8_t> bin_bytes;
    for (const auto& path : candidates) {
      std::ifstream is(path, std::ios::binary);
      if (is) {
        bin_bytes.assign((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());
        if (!bin_bytes.empty()) break;
      }
    }
    if (bin_bytes.empty()) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "XtGpuEncoder::init: " + bin_name + " not found");
    }

    ze_module_desc_t mdesc{ZE_STRUCTURE_TYPE_MODULE_DESC,
                           nullptr,
                           ZE_MODULE_FORMAT_NATIVE,
                           bin_bytes.size(),
                           bin_bytes.data(),
                           nullptr,
                           nullptr};
    r = check_ze(zeModuleCreate(context, device, &mdesc, &module, nullptr),
                 "zeModuleCreate(xe_xt_viterbi_enc)");
    if (!r.ok()) return r;

    ze_kernel_desc_t kdesc{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr, 0u,
                           "xt_viterbi_encode_rows_kernel"};
    r = check_ze(zeKernelCreate(module, &kdesc, &kernel),
                 "zeKernelCreate(xt_viterbi_encode_rows_kernel)");
    if (!r.ok()) return r;

    const auto& dt = get_xt_gpu_device_tables();
    ze_device_mem_alloc_desc_t dalloc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0u, 0u};
    auto alloc_and_upload = [&](void*& dst_ptr, const void* src_data,
                                size_t bytes) -> Result<void> {
      auto ar =
          check_ze(zeMemAllocDevice(context, &dalloc, bytes, 64u, device, &dst_ptr),
                   "zeMemAllocDevice(trellis_table)");
      if (!ar.ok()) return ar;
      return check_ze(zeCommandListAppendMemoryCopy(cmd_list, dst_ptr, src_data, bytes, nullptr,
                                                    0u, nullptr),
                      "zeCommandListAppendMemoryCopy(trellis_table)");
    };

    r = check_ze(zeCommandListReset(cmd_list), "zeCommandListReset");
    if (!r.ok()) return r;
    r = alloc_and_upload(d_meta_u32, dt.meta_u32.data(), dt.meta_u32.size() * sizeof(uint32_t));
    if (!r.ok()) return r;
    r = alloc_and_upload(d_meta_c_unit, dt.meta_c_unit.data(),
                         dt.meta_c_unit.size() * sizeof(float));
    if (!r.ok()) return r;
    r = alloc_and_upload(d_fwd_prev, dt.fwd_prev_all.data(),
                         dt.fwd_prev_all.size() * sizeof(uint16_t));
    if (!r.ok()) return r;
    r = alloc_and_upload(d_fwd_val, dt.fwd_val_all.data(), dt.fwd_val_all.size() * sizeof(int16_t));
    if (!r.ok()) return r;
    r = alloc_and_upload(d_bwd_w, dt.bwd_w_all.data(), dt.bwd_w_all.size() * sizeof(uint16_t));
    if (!r.ok()) return r;
    r = alloc_and_upload(d_new_rules, dt.new_rules_all.data(),
                         dt.new_rules_all.size() * sizeof(uint32_t));
    if (!r.ok()) return r;

    r = check_ze(zeCommandListClose(cmd_list), "zeCommandListClose");
    if (!r.ok()) return r;
    r = check_ze(zeFenceReset(fence), "zeFenceReset");
    if (!r.ok()) return r;
    r = check_ze(zeCommandQueueExecuteCommandLists(queue, 1u, &cmd_list, fence),
                 "zeCommandQueueExecuteCommandLists");
    if (!r.ok()) return r;
    r = check_ze(zeFenceHostSynchronize(fence, UINT64_MAX), "zeFenceHostSynchronize");
    if (!r.ok()) return r;

    initialized = true;
    guard.committed = true;
    return Result<void>::Ok();
  }

  ~Impl() { reset_handles(); }
#endif
};

XtGpuEncoder::XtGpuEncoder() : impl_(std::make_unique<Impl>()) {}
XtGpuEncoder::~XtGpuEncoder() = default;

bool XtGpuEncoder::is_initialized() const noexcept {
  if (!impl_) return false;
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->initialized;
}

Result<void> XtGpuEncoder::init(const std::string& aot_bin_path) {
#ifndef ARCJET_ENABLE_GPU
  (void)aot_bin_path;
  return Result<void>::Err(ErrorCode::UNSUPPORTED,
                           "XtGpuEncoder::init: ARCJET_ENABLE_GPU is OFF on this host build");
#else
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->init_locked(aot_bin_path);
#endif
}

Result<XtEncodeStats> XtGpuEncoder::encode_matrix(uint32_t rows,
                                                  uint32_t cols,
                                                  const float* src_nk,
                                                  const xt::XtColumnPlan& plan,
                                                  std::vector<uint8_t>& packed_out,
                                                  std::vector<float>* dequant_out,
                                                  const double* h_reg_kk,
                                                  const XtEncodeOptions& opts) {
  if (src_nk == nullptr || plan.cols != cols || !plan.matrix_dims_valid(rows)) {
    return Result<XtEncodeStats>::Err(ErrorCode::INVALID_ARGUMENT,
                                      "XtGpuEncoder::encode_matrix: invalid dimensions or plan");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)packed_out;
  (void)dequant_out;
  (void)h_reg_kk;
  (void)opts;
  return Result<XtEncodeStats>::Err(ErrorCode::UNSUPPORTED,
                                    "XtGpuEncoder::encode_matrix: ARCJET_ENABLE_GPU is OFF");
#else
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->initialized) {
    auto ir = impl_->init_locked({});
    if (!ir.ok()) return Result<XtEncodeStats>::Err(ir.error(), ir.message());
  }

  auto pb_res = prepare_xt_gpu_plan_buffers(plan, h_reg_kk, opts);
  if (!pb_res.ok()) return Result<XtEncodeStats>::Err(pb_res.error(), pb_res.message());
  const XtGpuPlanBuffers& pb = pb_res.value();

  const uint32_t batch_rows = std::min(rows, 1024u);
  const uint64_t total_elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
  const uint64_t total_packed = plan.total_packed_bytes(rows);
  const uint64_t scales_off = plan.scales_offset_bytes(rows);
  const uint64_t payload_bytes = scales_off;
  const uint64_t scales_bytes = xt::XtColumnPlan::padded_rows(rows) * sizeof(uint16_t);
  const uint64_t src_bytes = total_elems * sizeof(float);
  const uint64_t err_bytes =
      static_cast<uint64_t>(batch_rows) * static_cast<uint64_t>(cols) * sizeof(float);
  const uint64_t psp_bytes =
      pb.any_psp ? (static_cast<uint64_t>(batch_rows) * 2ULL * 512ULL * 64ULL * sizeof(float))
                 : sizeof(float);
  const uint64_t order_bytes = pb.trellis_order.size() * sizeof(uint32_t);
  const uint64_t dw_bytes = pb.d_weights.size() * sizeof(float);
  const uint64_t lam_bytes = pb.lam_kk.size() * sizeof(float);
  const uint64_t ring_psp_bytes = std::max<size_t>(pb.ring_use_psp.size(), 1u) * sizeof(uint8_t);
  const bool need_gpu_deq = (dequant_out != nullptr) || opts.verify_swar;
  const bool need_gpu_lv = opts.verify_swar;
  const uint64_t deq_bytes = need_gpu_deq ? src_bytes : sizeof(float);
  const uint64_t lv_bytes = need_gpu_lv ? total_elems : sizeof(int8_t);

  const uint64_t max_single =
      std::max({src_bytes, err_bytes, psp_bytes, order_bytes, dw_bytes, lam_bytes, ring_psp_bytes,
                payload_bytes, scales_bytes, deq_bytes, lv_bytes});
  const uint64_t host_deq_bytes = need_gpu_deq ? src_bytes : 0ULL;
  const uint64_t host_swar_bytes = src_bytes + (opts.verify_swar ? (2ULL * total_elems) : 0ULL);
  uint64_t total_needed = 0ULL;
  if (!checked_sum_u64({src_bytes, err_bytes, psp_bytes, order_bytes, dw_bytes, lam_bytes,
                        ring_psp_bytes, payload_bytes, scales_bytes, deq_bytes, lv_bytes,
                        total_packed, host_deq_bytes, host_swar_bytes},
                       total_needed)) {
    return Result<XtEncodeStats>::Err(ErrorCode::OUT_OF_MEMORY,
                                      "XtGpuEncoder::encode_matrix: total byte budget overflow");
  }

#ifdef __linux__
  constexpr bool kIsLinux = true;
#else
  constexpr bool kIsLinux = false;
#endif
  const uint64_t avail = read_linux_mem_available_bytes();
  auto budget_res = check_xt_gpu_memory_budget(max_single, total_needed, avail, kIsLinux);
  if (!budget_res.ok()) {
    return Result<XtEncodeStats>::Err(budget_res.error(), budget_res.message());
  }

  struct ScopedDevBuf {
    ze_context_handle_t ctx = nullptr;
    void* ptr = nullptr;
    ~ScopedDevBuf() {
      if (ptr != nullptr && ctx != nullptr) (void)zeMemFree(ctx, ptr);
    }
  };

  ze_device_mem_alloc_desc_t dalloc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0u, 0u};
  auto alloc_buf = [&](ScopedDevBuf& b, uint64_t bytes) -> Result<void> {
    b.ctx = impl_->context;
    return check_ze(
        zeMemAllocDevice(impl_->context, &dalloc, static_cast<size_t>(bytes), 64u, impl_->device,
                         &b.ptr),
        "zeMemAllocDevice");
  };

  ScopedDevBuf d_src, d_order, d_dw, d_lam, d_rpsp, d_err, d_psp, d_payload, d_scales, d_deq, d_lv;
  auto r = alloc_buf(d_src, src_bytes); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = alloc_buf(d_order, order_bytes); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = alloc_buf(d_dw, dw_bytes); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = alloc_buf(d_lam, lam_bytes); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = alloc_buf(d_rpsp, ring_psp_bytes); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = alloc_buf(d_err, err_bytes); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = alloc_buf(d_psp, psp_bytes); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = alloc_buf(d_payload, payload_bytes); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = alloc_buf(d_scales, scales_bytes); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = alloc_buf(d_deq, deq_bytes); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = alloc_buf(d_lv, lv_bytes); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());

  r = check_ze(zeCommandListReset(impl_->cmd_list), "zeCommandListReset");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());

  const uint8_t zero_pat = 0u;
  r = check_ze(zeCommandListAppendMemoryFill(impl_->cmd_list, d_payload.ptr, &zero_pat, 1u,
                                             static_cast<size_t>(payload_bytes), nullptr, 0u,
                                             nullptr),
               "zeCommandListAppendMemoryFill(payload)");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = check_ze(zeCommandListAppendMemoryFill(impl_->cmd_list, d_scales.ptr, &zero_pat, 1u,
                                             static_cast<size_t>(scales_bytes), nullptr, 0u,
                                             nullptr),
               "zeCommandListAppendMemoryFill(scales)");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = check_ze(zeCommandListAppendMemoryCopy(impl_->cmd_list, d_src.ptr, src_nk,
                                             static_cast<size_t>(src_bytes), nullptr, 0u, nullptr),
               "zeCommandListAppendMemoryCopy(src)");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = check_ze(zeCommandListAppendMemoryCopy(impl_->cmd_list, d_order.ptr, pb.trellis_order.data(),
                                             static_cast<size_t>(order_bytes), nullptr, 0u,
                                             nullptr),
               "zeCommandListAppendMemoryCopy(order)");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = check_ze(zeCommandListAppendMemoryCopy(impl_->cmd_list, d_dw.ptr, pb.d_weights.data(),
                                             static_cast<size_t>(dw_bytes), nullptr, 0u, nullptr),
               "zeCommandListAppendMemoryCopy(d_weights)");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = check_ze(zeCommandListAppendMemoryCopy(impl_->cmd_list, d_lam.ptr, pb.lam_kk.data(),
                                             static_cast<size_t>(lam_bytes), nullptr, 0u, nullptr),
               "zeCommandListAppendMemoryCopy(lam)");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  if (!pb.ring_use_psp.empty()) {
    r = check_ze(zeCommandListAppendMemoryCopy(impl_->cmd_list, d_rpsp.ptr, pb.ring_use_psp.data(),
                                               pb.ring_use_psp.size(), nullptr, 0u, nullptr),
                 "zeCommandListAppendMemoryCopy(ring_use_psp)");
    if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  }
  r = check_ze(zeCommandListAppendBarrier(impl_->cmd_list, nullptr, 0u, nullptr),
               "zeCommandListAppendBarrier(upload)");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());

  r = check_ze(zeKernelSetGroupSize(impl_->kernel, 256u, 1u, 1u), "zeKernelSetGroupSize");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());

  const uint32_t rate_a = static_cast<uint32_t>(plan.rate_a);
  const uint32_t rings_a = plan.rings_a();
  const uint32_t rate_b = static_cast<uint32_t>(plan.rate_b);
  const uint32_t rings_b = plan.rings_b();
  const uint32_t band_stride_u32 = plan.band_stride_u32();
  const uint32_t ncand = opts.num_candidates;
  const float scale_mult = pb.scale_mult;
  const uint32_t has_ldlq = pb.has_ldlq ? 1u : 0u;
  const uint32_t write_dequant = need_gpu_deq ? 1u : 0u;
  const uint32_t write_levels = need_gpu_lv ? 1u : 0u;

  for (uint32_t r0 = 0; r0 < rows; r0 += batch_rows) {
    const uint32_t cur_rows = std::min(batch_rows, rows - r0);
    uint32_t ai = 0u;
    auto sa = [&](const auto& v) {
      return check_ze(zeKernelSetArgumentValue(impl_->kernel, ai++, sizeof(v), &v),
                      "zeKernelSetArgumentValue");
    };
    r = sa(d_src.ptr); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(d_order.ptr); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(d_dw.ptr); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(d_lam.ptr); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(d_rpsp.ptr); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(d_err.ptr); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(d_psp.ptr); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(impl_->d_meta_u32); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(impl_->d_meta_c_unit); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(impl_->d_fwd_prev); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(impl_->d_fwd_val); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(impl_->d_bwd_w); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(impl_->d_new_rules); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(d_payload.ptr); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(d_scales.ptr); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(d_deq.ptr); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(d_lv.ptr); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(r0); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(rows); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(cols); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(rate_a); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(rings_a); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(rate_b); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(rings_b); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(band_stride_u32); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(ncand); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(scale_mult); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(has_ldlq); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(write_dequant); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = sa(write_levels); if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());

    const ze_group_count_t groups{cur_rows, 1u, 1u};
    r = check_ze(zeCommandListAppendLaunchKernel(impl_->cmd_list, impl_->kernel, &groups, nullptr,
                                                 0u, nullptr),
                 "zeCommandListAppendLaunchKernel(xt_viterbi_encode_rows_kernel)");
    if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
    r = check_ze(zeCommandListAppendBarrier(impl_->cmd_list, nullptr, 0u, nullptr),
                 "zeCommandListAppendBarrier(batch)");
    if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  }

  packed_out.assign(static_cast<size_t>(total_packed), 0u);
  r = check_ze(zeCommandListAppendMemoryCopy(impl_->cmd_list, packed_out.data(), d_payload.ptr,
                                             static_cast<size_t>(payload_bytes), nullptr, 0u,
                                             nullptr),
               "zeCommandListAppendMemoryCopy(download_payload)");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = check_ze(zeCommandListAppendMemoryCopy(impl_->cmd_list, packed_out.data() + scales_off,
                                             d_scales.ptr, static_cast<size_t>(scales_bytes),
                                             nullptr, 0u, nullptr),
               "zeCommandListAppendMemoryCopy(download_scales)");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());

  std::vector<float> local_gpu_deq;
  float* gpu_deq_host = nullptr;
  if (need_gpu_deq) {
    if (dequant_out != nullptr) {
      dequant_out->assign(static_cast<size_t>(total_elems), 0.0f);
      gpu_deq_host = dequant_out->data();
    } else {
      local_gpu_deq.assign(static_cast<size_t>(total_elems), 0.0f);
      gpu_deq_host = local_gpu_deq.data();
    }
    r = check_ze(zeCommandListAppendMemoryCopy(impl_->cmd_list, gpu_deq_host, d_deq.ptr,
                                               static_cast<size_t>(src_bytes), nullptr, 0u,
                                               nullptr),
                 "zeCommandListAppendMemoryCopy(download_dequant)");
    if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  }

  std::vector<int8_t> gpu_levels_host;
  if (need_gpu_lv) {
    gpu_levels_host.assign(static_cast<size_t>(total_elems), 0);
    r = check_ze(zeCommandListAppendMemoryCopy(impl_->cmd_list, gpu_levels_host.data(), d_lv.ptr,
                                               static_cast<size_t>(lv_bytes), nullptr, 0u,
                                               nullptr),
                 "zeCommandListAppendMemoryCopy(download_levels)");
    if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  }

  r = check_ze(zeCommandListClose(impl_->cmd_list), "zeCommandListClose");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = check_ze(zeFenceReset(impl_->fence), "zeFenceReset");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = check_ze(zeCommandQueueExecuteCommandLists(impl_->queue, 1u, &impl_->cmd_list, impl_->fence),
               "zeCommandQueueExecuteCommandLists");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());
  r = check_ze(zeFenceHostSynchronize(impl_->fence, UINT64_MAX), "zeFenceHostSynchronize");
  if (!r.ok()) return Result<XtEncodeStats>::Err(r.error(), r.message());

  XtEncodeStats stats{};
  stats.total_weights = total_elems;

  std::vector<float> swar_deq;
  std::vector<int8_t> swar_lv;
  auto dec_res = xt_swar_decode_matrix(rows, cols, packed_out.data(), packed_out.size(), plan,
                                       swar_deq, opts.verify_swar ? &swar_lv : nullptr);
  if (!dec_res.ok()) return Result<XtEncodeStats>::Err(dec_res.error(), dec_res.message());

  if (opts.verify_swar) {
    uint64_t bad = 0ULL;
    for (size_t i = 0; i < swar_lv.size(); ++i) {
      if (swar_lv[i] != gpu_levels_host[i] || !std::isfinite(swar_deq[i]) ||
          !std::isfinite(gpu_deq_host[i]) ||
          std::fabs(swar_deq[i] - gpu_deq_host[i]) > 1.0e-5f) {
        ++bad;
      }
    }
    stats.swar_mismatches = bad;
    if (bad != 0ULL) {
      return Result<XtEncodeStats>::Err(
          ErrorCode::INTERNAL_ERROR,
          "XtGpuEncoder::encode_matrix: SWAR verification mismatch (" + std::to_string(bad) + ")");
    }
  }

  double err2 = 0.0;
  double ref2 = 0.0;
  for (size_t i = 0; i < stats.total_weights; ++i) {
    const double s = std::isfinite(src_nk[i]) ? static_cast<double>(src_nk[i]) : 0.0;
    const double d = static_cast<double>(swar_deq[i]) - s;
    err2 += d * d;
    ref2 += s * s;
  }
  stats.plain_sqnr_db = -10.0 * std::log10(std::max(err2 / std::max(ref2, 1.0e-30), 1.0e-30));
  return Result<XtEncodeStats>::Ok(stats);
#endif
}

}  // namespace arcjet::pack
