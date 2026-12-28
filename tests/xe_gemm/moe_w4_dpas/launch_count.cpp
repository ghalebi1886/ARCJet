#include "launch_count.h"

#include <level_zero/ze_api.h>

namespace arcjet::moe_probe {
LaunchCount& launch_count() {
  static LaunchCount c;
  return c;
}
}  // namespace arcjet::moe_probe

extern "C" {
ze_result_t __real_zeCommandListAppendLaunchKernel(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t*,
                                                   ze_event_handle_t, uint32_t, ze_event_handle_t*);
ze_result_t __real_zeCommandListAppendBarrier(ze_command_list_handle_t, ze_event_handle_t, uint32_t, ze_event_handle_t*);

ze_result_t __wrap_zeCommandListAppendLaunchKernel(ze_command_list_handle_t cl, ze_kernel_handle_t k,
                                                   const ze_group_count_t* g, ze_event_handle_t e, uint32_t n,
                                                   ze_event_handle_t* w) {
  auto& c = arcjet::moe_probe::launch_count();
  if (c.on) {
    char name[256] = {0};
    size_t sz = sizeof(name);
    zeKernelGetName(k, &sz, name);
    ++c.kernels[name];
  }
  return __real_zeCommandListAppendLaunchKernel(cl, k, g, e, n, w);
}
ze_result_t __wrap_zeCommandListAppendBarrier(ze_command_list_handle_t cl, ze_event_handle_t e, uint32_t n,
                                              ze_event_handle_t* w) {
  auto& c = arcjet::moe_probe::launch_count();
  if (c.on) ++c.barriers;
  return __real_zeCommandListAppendBarrier(cl, e, n, w);
}
}
