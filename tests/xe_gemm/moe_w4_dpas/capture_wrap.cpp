#include "capture_wrap.h"

#include <level_zero/ze_api.h>

#include <cstdio>
#include <vector>

#include "arcjet/xe_dispatch.h"
#include "ze_context.h"

namespace arcjet::moe_probe {
namespace {
constexpr uint32_t kHidden = 2048u, kTopK = 8u;
struct Slot {
  uint32_t rows = 0u;
};
uint8_t* g_buf = nullptr;
size_t g_slot_bytes = 0u;
uint32_t g_rows_cap = 0u;
std::vector<Slot> g_slots;
uint32_t g_calls = 0u;
bool g_overflow = false;
}  // namespace

void capture_begin(uint32_t layers, uint32_t rows) {
  g_calls = 0u;
  g_rows_cap = rows;
  g_slot_bytes = static_cast<size_t>(rows) * (kTopK * 8u + kHidden * 4u);
  g_slots.assign(layers, {});
}
void capture_rewind() noexcept { g_calls = 0u; }
uint32_t capture_calls() noexcept { return g_overflow ? UINT32_MAX : g_calls; }

Result<void> capture_append(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "ab");
  if (f == nullptr) return Result<void>::Err(ErrorCode::IO_ERROR, "open " + path);
  bool ok = true;
  for (uint32_t l = 0u; l < g_calls; ++l) {
    const uint32_t hdr[2] = {l, g_slots[l].rows};
    const size_t n = static_cast<size_t>(hdr[1]);
    const uint8_t* s = g_buf + g_slot_bytes * l;
    ok = ok && std::fwrite(hdr, 4u, 2u, f) == 2u;
    ok = ok && std::fwrite(s, 1u, n * (kTopK * 8u + kHidden * 4u), f) == n * (kTopK * 8u + kHidden * 4u);
  }
  ok = (std::fclose(f) == 0) && ok;
  return ok ? Result<void>::Ok() : Result<void>::Err(ErrorCode::IO_ERROR, "write " + path);
}

/// Records one call; copies are appended ahead of the MoE launches, when the inputs are final.
Result<void> record(const xe::XeExecContext& exec, const uint32_t* ids, const float* w, uint32_t T,
                    uint32_t top_k, const float* x) {
  if (g_slots.empty()) return Result<void>::Ok();
  if (g_buf == nullptr) {
    ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
    void* p = nullptr;
    if (zeMemAllocHost(exec.ctx->context(), &hd, g_slot_bytes * g_slots.size(), 64, &p) != ZE_RESULT_SUCCESS) {
      return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "capture buffer");
    }
    g_buf = static_cast<uint8_t*>(p);
  }
  if (g_calls >= g_slots.size() || T > g_rows_cap || top_k != kTopK) {
    g_overflow = true;
    return Result<void>::Ok();
  }
  auto cl = static_cast<ze_command_list_handle_t>(exec.cmd_list);
  uint8_t* d = g_buf + g_slot_bytes * g_calls;
  const size_t n = T;
  bool ok = zeCommandListAppendBarrier(cl, nullptr, 0, nullptr) == ZE_RESULT_SUCCESS;
  ok = ok && zeCommandListAppendMemoryCopy(cl, d, ids, n * kTopK * 4u, nullptr, 0, nullptr) == ZE_RESULT_SUCCESS;
  ok = ok && zeCommandListAppendMemoryCopy(cl, d + n * kTopK * 4u, w, n * kTopK * 4u, nullptr, 0, nullptr) ==
                 ZE_RESULT_SUCCESS;
  ok = ok && zeCommandListAppendMemoryCopy(cl, d + n * kTopK * 8u, x, n * kHidden * 4u, nullptr, 0, nullptr) ==
                 ZE_RESULT_SUCCESS;
  ok = ok && zeCommandListAppendBarrier(cl, nullptr, 0, nullptr) == ZE_RESULT_SUCCESS;
  if (!ok) return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "capture copy");
  g_slots[g_calls++].rows = T;
  return Result<void>::Ok();
}

}  // namespace arcjet::moe_probe

// Linker --wrap pair for arcjet::xe::gemm::moe_swiglu_prefill (mangled name checked at link time:
// an unresolved __real_ symbol fails the build if the signature ever changes).
#define MOE_PREFILL_SYM                                                                            \
  _ZN6arcjet2xe4gemm18moe_swiglu_prefillERKNS0_13XeExecContextERKNS0_15QuantMatrixViewES7_S7_PKjPKfjjSB_PfSC_SC_SC_
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
extern "C" {
arcjet::Result<void> CAT(__real_, MOE_PREFILL_SYM)(
    const arcjet::xe::XeExecContext&, const arcjet::xe::QuantMatrixView&, const arcjet::xe::QuantMatrixView&,
    const arcjet::xe::QuantMatrixView&, const uint32_t*, const float*, uint32_t, uint32_t, const float*, float*,
    float*, float*, float*);
arcjet::Result<void> CAT(__wrap_, MOE_PREFILL_SYM)(
    const arcjet::xe::XeExecContext& exec, const arcjet::xe::QuantMatrixView& g, const arcjet::xe::QuantMatrixView& u,
    const arcjet::xe::QuantMatrixView& d, const uint32_t* ids, const float* w, uint32_t T, uint32_t top_k,
    const float* x, float* s0, float* s1, float* s2, float* y) {
  auto r = arcjet::moe_probe::record(exec, ids, w, T, top_k, x);
  if (!r.ok()) return r;
  return CAT(__real_, MOE_PREFILL_SYM)(exec, g, u, d, ids, w, T, top_k, x, s0, s1, s2, y);
}
}
