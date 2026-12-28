#pragma once

#include <cstdint>
#include <sstream>
#include <string>

#include "arcjet/xe_dispatch.h"
#include "launch_profiler.h"
#include "ze_context.h"
#include "ze_module.h"

namespace arcjet::xe::detail {

#ifdef ARCJET_ENABLE_GPU

inline ze_command_list_handle_t get_cmd_list(const XeExecContext& exec) noexcept {
  if (exec.cmd_list) {
    return static_cast<ze_command_list_handle_t>(exec.cmd_list);
  }
  return exec.ctx ? exec.ctx->ze_primary_cmd_list() : nullptr;
}

template <typename T>
inline Result<void> set_arg(ze_kernel_handle_t kern, uint32_t idx, const T& val) {
  const ze_result_t rc = zeKernelSetArgumentValue(kern, idx, sizeof(T), &val);
  if (rc != ZE_RESULT_SUCCESS) {
    std::ostringstream oss;
    oss << "zeKernelSetArgumentValue(idx=" << idx << ") failed rc=0x" << std::hex
        << static_cast<uint32_t>(rc);
    return Result<void>::Err(ErrorCode::GPU_ERROR, oss.str());
  }
  return Result<void>::Ok();
}

inline Result<void> launch_1d(const XeExecContext& exec,
                              ze_kernel_handle_t kern,
                              uint32_t group_count_x,
                              uint32_t group_size_x,
                              uint32_t group_count_y = 1,
                              uint32_t group_size_y = 1) {
  ze_command_list_handle_t cl = get_cmd_list(exec);
  if (!cl) {
    return Result<void>::Err(ErrorCode::GPU_ERROR, "Null Level Zero command list");
  }
  ze_result_t rc = zeKernelSetGroupSize(kern, group_size_x, group_size_y, 1);
  if (rc != ZE_RESULT_SUCCESS) {
    std::ostringstream oss;
    oss << "zeKernelSetGroupSize(" << group_size_x << "," << group_size_y << ") failed rc=0x"
        << std::hex << static_cast<uint32_t>(rc);
    return Result<void>::Err(ErrorCode::GPU_ERROR, oss.str());
  }
  auto* const prof = runtime::LaunchProfiler::installed();
  if (prof != nullptr) prof->begin(cl);
  ze_group_count_t gc{group_count_x, group_count_y, 1};
  rc = zeCommandListAppendLaunchKernel(cl, kern, &gc, nullptr, 0, nullptr);
  if (rc != ZE_RESULT_SUCCESS) {
    std::ostringstream oss;
    oss << "zeCommandListAppendLaunchKernel failed rc=0x" << std::hex << static_cast<uint32_t>(rc);
    return Result<void>::Err(ErrorCode::GPU_ERROR, oss.str());
  }
  if (exec.auto_barrier) {
    rc = zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
    if (rc != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "zeCommandListAppendBarrier failed");
    }
  }
  if (prof != nullptr) prof->end(cl, kern);
  return Result<void>::Ok();
}

#endif

}  // namespace arcjet::xe::detail
