#include "arcjet/xe_dispatch.h"
#include "xe_seq_v16.h"
#include "xe_seq_mrope.h"
#include "xe_launch_util.h"

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>

#ifdef ARCJET_ENABLE_GPU
#include <algorithm>
#include <array>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#endif

namespace arcjet::xe::seq {

namespace {

inline bool dn_eq_icase(const char* s, const char* lower_lit) noexcept {
  for (; *s != '\0' && *lower_lit != '\0'; ++s, ++lower_lit) {
    if (std::tolower(static_cast<unsigned char>(*s)) != static_cast<unsigned char>(*lower_lit)) {
      return false;
    }
  }
  return *s == '\0' && *lower_lit == '\0';
}

#ifdef ARCJET_ENABLE_GPU
constexpr const char* kModHcNorm = "hc_and_norm";
constexpr const char* kModEngram = "engram_conv";
constexpr const char* kModDeltaNet = "deltanet_fused";
constexpr const char* kModDeltaNetChunk = "deltanet_chunk";
// Ticket 14: own module, loaded lazily on the first tape-mode dispatch (see get_kernel), so the
// default replay path never touches this binary.
constexpr const char* kModDeltaNetTape = "deltanet_tape";
constexpr const char* kModDeltaNetBf16 = "deltanet_bf16";
constexpr const char* kModQsa = "qsa_fused";
constexpr const char* kModQsaFsa = "qsa_fsa_xmx";
constexpr const char* kModQsaPrefillXmx = "qsa_prefill_xmx";

constexpr size_t kQsaSplitScratchInitBytes = 2ULL * 1024ULL * 1024ULL;  // 2 MiB pre-sized in init()
constexpr size_t kQsaFsaScratchInitBytes = 12ULL * 1024ULL * 1024ULL;   // 12 MiB pre-sized in init()
// v1.6 Ticket 04/07: Pre-sized multi-WG radix top-K scratch (covers up to T=16, P=16:
// 16*16*2048*4 = 2 MiB part_hist + 4 KiB state/part_counts). Post-init calls never allocate:
// they fail cleanly when a request exceeds this pre-sized budget (CODING_STANDARDS §1.5).
constexpr size_t kMaxCachedContexts = 8u;

struct QsaSplitScratchEntry {
  ze_context_handle_t ctx_handle = nullptr;
  float* ptr = nullptr;
  size_t bytes = 0;
  std::vector<void*> retired_ptrs;
};

struct QsaSplitScratchCache {
  std::mutex mu;
  std::array<QsaSplitScratchEntry, kMaxCachedContexts> entries{};
  size_t next_evict = 0;
};

QsaSplitScratchCache& qsa_split_cache() {
  static QsaSplitScratchCache cache;
  return cache;
}

QsaSplitScratchCache& qsa_radix_cache() {
  static QsaSplitScratchCache cache;
  return cache;
}

void flush_qsa_radix_retired_for_ctx(ze_context_handle_t cur_ctx) noexcept {
  if (!cur_ctx) return;
  auto& cache = qsa_radix_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  for (auto& e : cache.entries) {
    if (e.ctx_handle == cur_ctx) {
      for (void* p : e.retired_ptrs) {
        if (p) (void)zeMemFree(cur_ctx, p);
      }
      e.retired_ptrs.clear();
      return;
    }
  }
}

Result<uint32_t*> ensure_qsa_radix_scratch(const XeExecContext& exec,
                                            size_t min_bytes,
                                            bool allow_alloc) {
  if (!exec.ctx || !exec.ctx->context() || !exec.ctx->device()) {
    return Result<uint32_t*>::Err(ErrorCode::INVALID_ARGUMENT,
                                  "seq: invalid ZeContext for QSA radix scratch");
  }
  auto& cache = qsa_radix_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  ze_context_handle_t cur_ctx = exec.ctx->context();
  const size_t want_bytes = std::max<size_t>(min_bytes, kQsaRadixScratchInitBytes);

  QsaSplitScratchEntry* slot = nullptr;
  for (auto& e : cache.entries) {
    if (e.ctx_handle == cur_ctx) {
      if (e.ptr != nullptr && e.bytes >= min_bytes) {
        return Result<uint32_t*>::Ok(reinterpret_cast<uint32_t*>(e.ptr));
      }
      slot = &e;
      break;
    }
  }
  if (!allow_alloc) {
    // CODING_STANDARDS §1.5: zero steady-state heap/USM allocations in decode/prefill loops.
    // The scratch was pre-sized in seq::init() for T <= 16, P <= 16 (~2 MiB); callers must
    // keep requests inside that budget rather than triggering a raw zeMemAllocDevice mid-run.
    return Result<uint32_t*>::Err(
        ErrorCode::OUT_OF_MEMORY,
        "seq: QSA radix scratch too small (pre-sized in init for T<=16, P<=16)");
  }
  if (!slot) {
    for (auto& e : cache.entries) {
      if (e.ctx_handle == nullptr) {
        slot = &e;
        break;
      }
    }
  }
  if (!slot) {
    slot = &cache.entries[cache.next_evict % kMaxCachedContexts];
    cache.next_evict++;
    slot->ctx_handle = nullptr;
    slot->ptr = nullptr;
    slot->bytes = 0;
    slot->retired_ptrs.clear();
  }

  ze_device_mem_alloc_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  void* new_ptr = nullptr;
  const ze_result_t rc =
      zeMemAllocDevice(cur_ctx, &desc, want_bytes, 256u, exec.ctx->device(), &new_ptr);
  if (rc != ZE_RESULT_SUCCESS || new_ptr == nullptr) {
    return Result<uint32_t*>::Err(ErrorCode::OUT_OF_MEMORY,
                                  "seq: zeMemAllocDevice QSA radix scratch failed");
  }
  // Never zeMemFree mid-recording (CODING_STANDARDS §2.2): retire until init() / teardown.
  if (slot->ctx_handle == cur_ctx && slot->ptr != nullptr) {
    slot->retired_ptrs.push_back(slot->ptr);
  }
  slot->ctx_handle = cur_ctx;
  slot->ptr = static_cast<float*>(new_ptr);
  slot->bytes = want_bytes;
  return Result<uint32_t*>::Ok(static_cast<uint32_t*>(new_ptr));
}

void flush_qsa_retired_for_ctx(ze_context_handle_t cur_ctx) noexcept {
  if (!cur_ctx) return;
  auto& cache = qsa_split_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  for (auto& e : cache.entries) {
    if (e.ctx_handle == cur_ctx) {
      for (void* p : e.retired_ptrs) {
        if (p) (void)zeMemFree(cur_ctx, p);
      }
      e.retired_ptrs.clear();
      return;
    }
  }
}

Result<float*> ensure_qsa_split_scratch(const XeExecContext& exec, size_t min_bytes) {
  if (!exec.ctx || !exec.ctx->context() || !exec.ctx->device()) {
    return Result<float*>::Err(ErrorCode::INVALID_ARGUMENT,
                               "seq: invalid ZeContext for QSA split scratch");
  }
  auto& cache = qsa_split_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  ze_context_handle_t cur_ctx = exec.ctx->context();
  const size_t want_bytes = std::max<size_t>(min_bytes, kQsaSplitScratchInitBytes);

  QsaSplitScratchEntry* slot = nullptr;
  for (auto& e : cache.entries) {
    if (e.ctx_handle == cur_ctx) {
      if (e.ptr != nullptr && e.bytes >= min_bytes) {
        return Result<float*>::Ok(e.ptr);
      }
      slot = &e;
      break;
    }
  }
  if (!slot) {
    for (auto& e : cache.entries) {
      if (e.ctx_handle == nullptr) {
        slot = &e;
        break;
      }
    }
  }
  if (!slot) {
    slot = &cache.entries[cache.next_evict % kMaxCachedContexts];
    cache.next_evict++;
    // Do NOT zeMemFree pointers from another context (it may already be destroyed).
    slot->ctx_handle = nullptr;
    slot->ptr = nullptr;
    slot->bytes = 0;
    slot->retired_ptrs.clear();
  }

  ze_device_mem_alloc_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  void* new_ptr = nullptr;
  const ze_result_t rc =
      zeMemAllocDevice(cur_ctx, &desc, want_bytes, 256u, exec.ctx->device(), &new_ptr);
  if (rc != ZE_RESULT_SUCCESS || new_ptr == nullptr) {
    return Result<float*>::Err(ErrorCode::OUT_OF_MEMORY,
                               "seq: zeMemAllocDevice QSA split scratch failed");
  }
  // Never zeMemFree an active buffer mid-recording (CODING_STANDARDS §2.2): retire until init().
  if (slot->ctx_handle == cur_ctx && slot->ptr != nullptr) {
    slot->retired_ptrs.push_back(slot->ptr);
  }
  slot->ctx_handle = cur_ctx;
  slot->ptr = static_cast<float*>(new_ptr);
  slot->bytes = want_bytes;
  return Result<float*>::Ok(slot->ptr);
}

/// Persistent USM_Device workspace for the exact-FP32 C=16 chunkwise DeltaNet prefill
/// (`deltanet_chunk.cl`): one 4 KiB operator record (Tb, Tg, Mq, gate vectors) per (chunk, v-head).
/// Sized for one segment of kSegTokens tokens (16 MiB for HV=32); longer prompts are processed in
/// consecutive segments that carry the state through `state_dev`. Keyed by ze_context_handle_t,
/// pre-sized in seq::init(); replaced buffers are retired, never freed mid-recording (§2.2).
struct DeltaNetWorkspace {
  static constexpr uint32_t kSegTokens = 2048u;
  static constexpr uint32_t kChunk = 16u;
  static constexpr size_t kRecBytes = 1024u * sizeof(float);

  ze_context_handle_t ctx_handle = nullptr;
  ze_device_handle_t dev_handle = nullptr;
  void* rec_buf = nullptr;
  size_t rec_bytes = 0;
  std::vector<void*> retired_ptrs;

  void reset_handles() noexcept {
    rec_buf = nullptr;
    rec_bytes = 0;
    retired_ptrs.clear();
  }

  void flush_retired() noexcept {
    for (void* p : retired_ptrs) {
      if (p) (void)zeMemFree(ctx_handle, p);
    }
    retired_ptrs.clear();
  }

  bool is_live_on_context(ze_context_handle_t c) const noexcept {
    if (!rec_buf) return false;
    ze_memory_allocation_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
    const ze_result_t rc = zeMemGetAllocProperties(c, rec_buf, &props, nullptr);
    return (rc == ZE_RESULT_SUCCESS && props.type == ZE_MEMORY_TYPE_DEVICE);
  }

  Result<void> ensure_for(uint32_t num_v_heads) {
    const size_t need =
        static_cast<size_t>(kSegTokens / kChunk) * num_v_heads * kRecBytes;
    if (need <= rec_bytes && rec_buf != nullptr) return Result<void>::Ok();
    void* new_ptr = nullptr;
    ze_device_mem_alloc_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    const ze_result_t rc = zeMemAllocDevice(ctx_handle, &desc, need, 256u, dev_handle, &new_ptr);
    if (rc != ZE_RESULT_SUCCESS || new_ptr == nullptr) {
      return Result<void>::Err(ErrorCode::GPU_ERROR, "deltanet workspace zeMemAllocDevice failed");
    }
    if (rec_buf != nullptr) retired_ptrs.push_back(rec_buf);
    rec_buf = new_ptr;
    rec_bytes = need;
    return Result<void>::Ok();
  }
};

std::mutex g_dn_ws_mutex;
std::unordered_map<ze_context_handle_t, DeltaNetWorkspace> g_dn_workspaces;

Result<void*> get_or_init_dn_workspace_rec(const XeExecContext& exec,
                                           uint32_t num_v_heads,
                                           bool on_init) {
  if (!exec.ctx || !exec.ctx->context() || !exec.ctx->device()) {
    return Result<void*>::Err(ErrorCode::INVALID_ARGUMENT,
                              "deltanet: null ZeContext in XeExecContext");
  }
  std::lock_guard<std::mutex> lk(g_dn_ws_mutex);
  const ze_context_handle_t ch = exec.ctx->context();
  const ze_device_handle_t dh = exec.ctx->device();
  DeltaNetWorkspace& ws = g_dn_workspaces[ch];
  if (on_init) {
    if (ws.ctx_handle == ch && ws.is_live_on_context(ch)) {
      ws.flush_retired();
    } else {
      ws.reset_handles();
    }
    ws.ctx_handle = ch;
    ws.dev_handle = dh;
    auto r = ws.ensure_for(num_v_heads);
    if (!r.ok()) {
      g_dn_workspaces.erase(ch);
      return Result<void*>::Err(r.error(), r.message());
    }
    return Result<void*>::Ok(ws.rec_buf);
  }
  if (ws.ctx_handle != ch || !ws.rec_buf) {
    ws.reset_handles();
    ws.ctx_handle = ch;
    ws.dev_handle = dh;
  }
  auto r = ws.ensure_for(num_v_heads);
  if (!r.ok()) return Result<void*>::Err(r.error(), r.message());
  return Result<void*>::Ok(ws.rec_buf);
}

/// v1.4 T49: Persistent USM_Device scratch for FSA query-batched block unions (`union_blocks` +
/// `union_qmask` + `union_counts`), keyed by ze_context_handle_t with retired-ptr discipline (§2.2).
struct QsaFsaScratchEntry {
  ze_context_handle_t ctx_handle = nullptr;
  uint8_t* ptr = nullptr;
  size_t bytes = 0;
  std::vector<void*> retired_ptrs;
};

struct QsaFsaScratchCache {
  std::mutex mu;
  std::array<QsaFsaScratchEntry, kMaxCachedContexts> entries{};
  size_t next_evict = 0;
};

QsaFsaScratchCache& qsa_fsa_cache() {
  static QsaFsaScratchCache cache;
  return cache;
}

void flush_qsa_fsa_retired_for_ctx(ze_context_handle_t cur_ctx) noexcept {
  if (!cur_ctx) return;
  auto& cache = qsa_fsa_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  for (auto& e : cache.entries) {
    if (e.ctx_handle == cur_ctx) {
      for (void* p : e.retired_ptrs) {
        if (p) (void)zeMemFree(cur_ctx, p);
      }
      e.retired_ptrs.clear();
      return;
    }
  }
}

Result<uint8_t*> ensure_qsa_fsa_scratch(const XeExecContext& exec, size_t min_bytes) {
  if (!exec.ctx || !exec.ctx->context() || !exec.ctx->device()) {
    return Result<uint8_t*>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "seq: invalid ZeContext for QSA FSA scratch");
  }
  auto& cache = qsa_fsa_cache();
  std::lock_guard<std::mutex> lock(cache.mu);
  ze_context_handle_t cur_ctx = exec.ctx->context();
  const size_t want_bytes = std::max<size_t>(min_bytes, kQsaFsaScratchInitBytes);

  QsaFsaScratchEntry* slot = nullptr;
  for (auto& e : cache.entries) {
    if (e.ctx_handle == cur_ctx) {
      if (e.ptr != nullptr && e.bytes >= min_bytes) return Result<uint8_t*>::Ok(e.ptr);
      slot = &e;
      break;
    }
  }
  if (!slot) {
    for (auto& e : cache.entries) {
      if (e.ctx_handle == nullptr) {
        slot = &e;
        break;
      }
    }
  }
  if (!slot) {
    slot = &cache.entries[cache.next_evict % kMaxCachedContexts];
    cache.next_evict++;
    // Do NOT zeMemFree pointers from another context (it may already be destroyed);
    // live contexts are cleaned up by `cleanup_seq_workspaces_for_ctx` before zeContextDestroy.
    slot->ctx_handle = nullptr;
    slot->ptr = nullptr;
    slot->bytes = 0;
    slot->retired_ptrs.clear();
  }
  ze_device_mem_alloc_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  void* new_ptr = nullptr;
  const ze_result_t rc =
      zeMemAllocDevice(cur_ctx, &desc, want_bytes, 256u, exec.ctx->device(), &new_ptr);
  if (rc != ZE_RESULT_SUCCESS || new_ptr == nullptr) {
    return Result<uint8_t*>::Err(ErrorCode::OUT_OF_MEMORY,
                                 "seq: zeMemAllocDevice QSA FSA scratch failed");
  }
  if (slot->ctx_handle == cur_ctx && slot->ptr != nullptr) {
    slot->retired_ptrs.push_back(slot->ptr);
  }
  slot->ctx_handle = cur_ctx;
  slot->ptr = static_cast<uint8_t*>(new_ptr);
  slot->bytes = want_bytes;
  return Result<uint8_t*>::Ok(slot->ptr);
}

/// v1.4 T49: Persistent USM_Device workspace for the 4-kernel `fla` `C=64` XMX WY DeltaNet
/// prefill (`deltanet_chunk.cl`). Segmented at `kSegTokens = 1024u` (`16` chunks = ~37.5 MiB for
/// `HV=32`), keyed by `ze_context_handle_t`, retired-ptr safe (§2.2).
struct DeltaNetC64Workspace {
  static constexpr uint32_t kSegTokens = 1024u;
  static constexpr uint32_t kChunk = 64u;
  static constexpr size_t kF32RecBytes = 4480u * sizeof(float);
  static constexpr size_t kF16RecBytes = 28672u * sizeof(uint16_t);

  ze_context_handle_t ctx_handle = nullptr;
  ze_device_handle_t dev_handle = nullptr;
  float* ws_f32 = nullptr;
  uint16_t* ws_f16 = nullptr;
  size_t f32_bytes = 0;
  size_t f16_bytes = 0;
  std::vector<void*> retired_ptrs;

  void reset_handles() noexcept {
    ws_f32 = nullptr;
    ws_f16 = nullptr;
    f32_bytes = 0;
    f16_bytes = 0;
    retired_ptrs.clear();
  }

  void flush_retired() noexcept {
    for (void* p : retired_ptrs) {
      if (p) (void)zeMemFree(ctx_handle, p);
    }
    retired_ptrs.clear();
  }

  bool is_live_on_context(ze_context_handle_t c) const noexcept {
    if (!ws_f32 || !ws_f16) return false;
    ze_memory_allocation_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
    const ze_result_t rc = zeMemGetAllocProperties(c, ws_f32, &props, nullptr);
    return (rc == ZE_RESULT_SUCCESS && props.type == ZE_MEMORY_TYPE_DEVICE);
  }

  Result<void> ensure_for(uint32_t num_v_heads) {
    const size_t n_recs = static_cast<size_t>(kSegTokens / kChunk) * num_v_heads;
    const size_t need_f32 = n_recs * kF32RecBytes;
    const size_t need_f16 = n_recs * kF16RecBytes;
    if (need_f32 <= f32_bytes && need_f16 <= f16_bytes && ws_f32 && ws_f16) {
      return Result<void>::Ok();
    }
    ze_device_mem_alloc_desc_t desc{};
    desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    if (need_f32 > f32_bytes || !ws_f32) {
      void* p = nullptr;
      const ze_result_t rc = zeMemAllocDevice(ctx_handle, &desc, need_f32, 256u, dev_handle, &p);
      if (rc != ZE_RESULT_SUCCESS || p == nullptr) {
        return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                                 "deltanet c64 ws_f32 zeMemAllocDevice failed");
      }
      if (ws_f32 != nullptr) retired_ptrs.push_back(ws_f32);
      ws_f32 = static_cast<float*>(p);
      f32_bytes = need_f32;
    }
    if (need_f16 > f16_bytes || !ws_f16) {
      void* p = nullptr;
      const ze_result_t rc = zeMemAllocDevice(ctx_handle, &desc, need_f16, 256u, dev_handle, &p);
      if (rc != ZE_RESULT_SUCCESS || p == nullptr) {
        return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                                 "deltanet c64 ws_f16 zeMemAllocDevice failed");
      }
      if (ws_f16 != nullptr) retired_ptrs.push_back(ws_f16);
      ws_f16 = static_cast<uint16_t*>(p);
      f16_bytes = need_f16;
    }
    return Result<void>::Ok();
  }
};

std::mutex g_dn_c64_ws_mutex;
std::unordered_map<ze_context_handle_t, DeltaNetC64Workspace> g_dn_c64_workspaces;

Result<std::pair<float*, uint16_t*>> get_or_init_dn_c64_workspace(const XeExecContext& exec,
                                                                  uint32_t num_v_heads,
                                                                  bool on_init) {
  if (!exec.ctx || !exec.ctx->context() || !exec.ctx->device()) {
    return Result<std::pair<float*, uint16_t*>>::Err(
        ErrorCode::INVALID_ARGUMENT, "deltanet c64: null ZeContext in XeExecContext");
  }
  std::lock_guard<std::mutex> lk(g_dn_c64_ws_mutex);
  const ze_context_handle_t ch = exec.ctx->context();
  const ze_device_handle_t dh = exec.ctx->device();
  DeltaNetC64Workspace& ws = g_dn_c64_workspaces[ch];
  if (on_init) {
    if (ws.ctx_handle == ch && ws.is_live_on_context(ch)) {
      ws.flush_retired();
    } else {
      ws.reset_handles();
    }
    ws.ctx_handle = ch;
    ws.dev_handle = dh;
    auto r = ws.ensure_for(num_v_heads);
    if (!r.ok()) {
      g_dn_c64_workspaces.erase(ch);
      return Result<std::pair<float*, uint16_t*>>::Err(r.error(), r.message());
    }
    return Result<std::pair<float*, uint16_t*>>::Ok({ws.ws_f32, ws.ws_f16});
  }
  if (ws.ctx_handle != ch || !ws.ws_f32 || !ws.ws_f16) {
    ws.reset_handles();
    ws.ctx_handle = ch;
    ws.dev_handle = dh;
  }
  auto r = ws.ensure_for(num_v_heads);
  if (!r.ok()) return Result<std::pair<float*, uint16_t*>>::Err(r.error(), r.message());
  return Result<std::pair<float*, uint16_t*>>::Ok({ws.ws_f32, ws.ws_f16});
}

void cleanup_seq_workspaces_for_ctx(void* raw_ctx) noexcept {
  if (!raw_ctx) return;
  const auto ch = static_cast<ze_context_handle_t>(raw_ctx);
  {
    auto& cache = qsa_split_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    for (auto& e : cache.entries) {
      if (e.ctx_handle == ch) {
        for (void* p : e.retired_ptrs) {
          if (p) (void)zeMemFree(ch, p);
        }
        if (e.ptr) (void)zeMemFree(ch, e.ptr);
        e.ctx_handle = nullptr;
        e.ptr = nullptr;
        e.bytes = 0;
        e.retired_ptrs.clear();
      }
    }
  }
  {
    auto& cache = qsa_fsa_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    for (auto& e : cache.entries) {
      if (e.ctx_handle == ch) {
        for (void* p : e.retired_ptrs) {
          if (p) (void)zeMemFree(ch, p);
        }
        if (e.ptr) (void)zeMemFree(ch, e.ptr);
        e.ctx_handle = nullptr;
        e.ptr = nullptr;
        e.bytes = 0;
        e.retired_ptrs.clear();
      }
    }
  }
  {
    auto& cache = qsa_radix_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    for (auto& e : cache.entries) {
      if (e.ctx_handle == ch) {
        for (void* p : e.retired_ptrs) {
          if (p) (void)zeMemFree(ch, p);
        }
        if (e.ptr) (void)zeMemFree(ch, e.ptr);
        e.ctx_handle = nullptr;
        e.ptr = nullptr;
        e.bytes = 0;
        e.retired_ptrs.clear();
      }
    }
  }
  {
    std::lock_guard<std::mutex> lk(g_dn_ws_mutex);
    auto it = g_dn_workspaces.find(ch);
    if (it != g_dn_workspaces.end()) {
      it->second.flush_retired();
      if (it->second.rec_buf) (void)zeMemFree(ch, it->second.rec_buf);
      g_dn_workspaces.erase(it);
    }
  }
  {
    std::lock_guard<std::mutex> lk(g_dn_c64_ws_mutex);
    auto it = g_dn_c64_workspaces.find(ch);
    if (it != g_dn_c64_workspaces.end()) {
      it->second.flush_retired();
      if (it->second.ws_f32) (void)zeMemFree(ch, it->second.ws_f32);
      if (it->second.ws_f16) (void)zeMemFree(ch, it->second.ws_f16);
      g_dn_c64_workspaces.erase(it);
    }
  }
}

void ensure_seq_cleanup_hook_registered() noexcept {
  static std::once_flag reg_flag;
  std::call_once(reg_flag, []() {
    runtime::ZeContext::register_pre_destroy_hook(&cleanup_seq_workspaces_for_ctx);
  });
}

/// T08 chunkwise DeltaNet prefill gate: default ON (=1); parses 1/true/on vs 0/false/off
/// case-insensitively and warns once on unrecognized spellings.
bool t08_dn_prefill_enabled() noexcept {
  const char* e = std::getenv("ARCJET_T08_DN_PREFILL");
  if (e == nullptr || *e == '\0') return true;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_T08_DN_PREFILL='%s', defaulting to 1\n", e);
  }
  return true;
}

/// Parity-audit switch: ARCJET_DN_FORCE_RECURRENT=1 routes every DeltaNet prefill through the
/// per-token FP32 recurrent kernel instead of the chunkwise path.
bool dn_force_recurrent() noexcept {
  const char* e = std::getenv("ARCJET_DN_FORCE_RECURRENT");
  if (e == nullptr || *e == '\0') return false;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_DN_FORCE_RECURRENT='%s', defaulting to 0\n",
                 e);
  }
  return false;
}

struct DnNormEpilogue {
  const float* norm_w = nullptr;
  const float* z = nullptr;
  uint32_t z_offset = 0;
  uint32_t z_stride = 0;
  float eps = 1e-6f;
  bool use_sigmoid_gate = true;
  bool norm_untied = false;
};

/// v1.4 T49: `fla` unfused 4-kernel `C=64` XMX WY DeltaNet prefill (`head_k == head_v == 128`).
Result<void> launch_dn_chunk64_xmx(const XeExecContext& exec,
                                   const float* q_dev,
                                   const float* k_dev,
                                   const float* v_dev,
                                   const float* g_d_dev,
                                   const float* beta_dev,
                                   float* state_dev,
                                   float* out_dev,
                                   uint32_t T,
                                   uint32_t num_k_heads,
                                   uint32_t num_v_heads,
                                   const DnNormEpilogue& norm) {
  auto ws_res = get_or_init_dn_c64_workspace(exec, num_v_heads, /*on_init=*/false);
  if (!ws_res.ok()) return Result<void>::Err(ws_res.error(), ws_res.message());
  float* ws_f32 = ws_res.value().first;
  uint16_t* ws_f16 = ws_res.value().second;

  auto k1_res = exec.modules->get_kernel(kModDeltaNetChunk, "deltanet_chunk64_kkt_xmx_kernel");
  if (!k1_res.ok()) return Result<void>::Err(k1_res.error(), k1_res.message());
  auto k2_res = exec.modules->get_kernel(kModDeltaNetChunk, "deltanet_chunk64_solve_tril_kernel");
  if (!k2_res.ok()) return Result<void>::Err(k2_res.error(), k2_res.message());
  auto k3_res = exec.modules->get_kernel(kModDeltaNetChunk, "deltanet_chunk64_wy_xmx_kernel");
  if (!k3_res.ok()) return Result<void>::Err(k3_res.error(), k3_res.message());
  auto k4_res = exec.modules->get_kernel(kModDeltaNetChunk, "deltanet_chunk64_h_and_o_xmx_kernel");
  if (!k4_res.ok()) return Result<void>::Err(k4_res.error(), k4_res.message());
  ze_kernel_handle_t k1 = k1_res.value();
  ze_kernel_handle_t k2 = k2_res.value();
  ze_kernel_handle_t k3 = k3_res.value();
  ze_kernel_handle_t k4 = k4_res.value();

  const size_t k_dim = static_cast<size_t>(num_k_heads) * 128u;
  const size_t v_dim = static_cast<size_t>(num_v_heads) * 128u;
  const uint32_t use_sig = norm.use_sigmoid_gate ? 1u : 0u;

  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  for (uint32_t seg = 0u; seg < T; seg += DeltaNetC64Workspace::kSegTokens) {
    const uint32_t len = std::min(DeltaNetC64Workspace::kSegTokens, T - seg);
    const uint32_t chunks = (len + DeltaNetC64Workspace::kChunk - 1u) / DeltaNetC64Workspace::kChunk;
    const float* q_s = q_dev + static_cast<size_t>(seg) * k_dim;
    const float* k_s = k_dev + static_cast<size_t>(seg) * k_dim;
    const float* v_s = v_dev + static_cast<size_t>(seg) * v_dim;
    const float* g_s = g_d_dev + static_cast<size_t>(seg) * num_v_heads;
    const float* b_s = beta_dev + static_cast<size_t>(seg) * num_v_heads;
    float* o_s = out_dev + static_cast<size_t>(seg) * v_dim;
    const bool last_seg = (seg + len >= T);
    const float* z_s = norm.z ? (norm.z + static_cast<size_t>(seg) * norm.z_stride) : nullptr;

    // Stage 1: KKT & QK XMX
    {
      uint32_t a = 0;
      auto r = detail::set_arg(k1, a++, q_s); if (!r.ok()) return r;
      r = detail::set_arg(k1, a++, k_s); if (!r.ok()) return r;
      r = detail::set_arg(k1, a++, g_s); if (!r.ok()) return r;
      r = detail::set_arg(k1, a++, b_s); if (!r.ok()) return r;
      r = detail::set_arg(k1, a++, ws_f32); if (!r.ok()) return r;
      r = detail::set_arg(k1, a++, ws_f16); if (!r.ok()) return r;
      r = detail::set_arg(k1, a++, len); if (!r.ok()) return r;
      r = detail::set_arg(k1, a++, num_k_heads); if (!r.ok()) return r;
      r = detail::set_arg(k1, a++, num_v_heads); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, k1, chunks * num_v_heads, 128u);
      if (!r.ok()) return r;
    }
    // Stage 2: 16x16 block-hierarchical exact FP32 solve_tril
    {
      uint32_t a = 0;
      auto r = detail::set_arg(k2, a++, static_cast<const float*>(ws_f32)); if (!r.ok()) return r;
      r = detail::set_arg(k2, a++, ws_f16); if (!r.ok()) return r;
      r = detail::set_arg(k2, a++, chunks); if (!r.ok()) return r;
      r = detail::set_arg(k2, a++, num_v_heads); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, k2, chunks * num_v_heads, 64u);
      if (!r.ok()) return r;
    }
    // Stage 3: XMX WY transform (U = Tb @ V, W = Tg @ K)
    {
      uint32_t a = 0;
      auto r = detail::set_arg(k3, a++, k_s); if (!r.ok()) return r;
      r = detail::set_arg(k3, a++, v_s); if (!r.ok()) return r;
      r = detail::set_arg(k3, a++, ws_f16); if (!r.ok()) return r;
      r = detail::set_arg(k3, a++, len); if (!r.ok()) return r;
      r = detail::set_arg(k3, a++, num_k_heads); if (!r.ok()) return r;
      r = detail::set_arg(k3, a++, num_v_heads); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, k3, chunks * num_v_heads, 128u);
      if (!r.ok()) return r;
    }
    // Stage 4: Sequential inter-chunk state H + output O (+ optional fused RMSNorm*gate(z))
    {
      XeExecContext s4_exec = exec;
      if (!last_seg) s4_exec.auto_barrier = true;
      uint32_t a = 0;
      auto r = detail::set_arg(k4, a++, q_s); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, k_s); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, static_cast<const float*>(ws_f32)); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, static_cast<const uint16_t*>(ws_f16)); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, state_dev); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, o_s); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, len); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, num_k_heads); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, num_v_heads); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, norm.norm_w); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, z_s); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, norm.z_offset); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, norm.z_stride); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, norm.eps); if (!r.ok()) return r;
      r = detail::set_arg(k4, a++, use_sig); if (!r.ok()) return r;
      const uint32_t untied_flag = norm.norm_untied ? 1u : 0u;
      r = detail::set_arg(k4, a++, untied_flag); if (!r.ok()) return r;
      r = detail::launch_1d(s4_exec, k4, num_v_heads, 256u);
      if (!r.ok()) return r;
    }
  }
  return Result<void>::Ok();
}

/// Exact-FP32 C=16 chunkwise Gated DeltaNet prefill (head dims 128): chunk-parallel operator prep
/// then one sequential launch with the state slice register-resident.
/// When `deltanet_xmx_enabled() && T >= 64`, routes through the v1.4 `C=64` XMX WY pipeline.
Result<void> launch_dn_chunkwise(const XeExecContext& exec,
                                 const float* q_dev,
                                 const float* k_dev,
                                 const float* v_dev,
                                 const float* g_d_dev,
                                 const float* beta_dev,
                                 float* state_dev,
                                 float* out_dev,
                                 uint32_t T,
                                 uint32_t num_k_heads,
                                 uint32_t num_v_heads,
                                 const DnNormEpilogue& norm) {
  if (deltanet_xmx_enabled() && T >= 64u) {
    return launch_dn_chunk64_xmx(exec, q_dev, k_dev, v_dev, g_d_dev, beta_dev, state_dev, out_dev,
                                 T, num_k_heads, num_v_heads, norm);
  }
  constexpr uint32_t head_k_dim = 128u;
  constexpr uint32_t head_v_dim = 128u;
  const uint32_t use_sig = norm.use_sigmoid_gate ? 1u : 0u;
  auto rec_res = get_or_init_dn_workspace_rec(exec, num_v_heads, /*on_init=*/false);
  if (!rec_res.ok()) return Result<void>::Err(rec_res.error(), rec_res.message());
  void* rec = rec_res.value();
  auto kp_res = exec.modules->get_kernel(kModDeltaNetChunk, "deltanet_chunk_prep_c16_kernel");
  if (!kp_res.ok()) return Result<void>::Err(kp_res.error(), kp_res.message());
  auto ks_res = exec.modules->get_kernel(kModDeltaNetChunk, "deltanet_chunk_state_c16_kernel");
  if (!ks_res.ok()) return Result<void>::Err(ks_res.error(), ks_res.message());
  ze_kernel_handle_t kp = kp_res.value();
  ze_kernel_handle_t ks = ks_res.value();

  const size_t k_dim = static_cast<size_t>(num_k_heads) * head_k_dim;
  const size_t v_dim = static_cast<size_t>(num_v_heads) * head_v_dim;
  constexpr uint32_t kStateWgLanes = 128u;
  const uint32_t state_wgs = num_v_heads;

  for (uint32_t seg = 0u; seg < T; seg += DeltaNetWorkspace::kSegTokens) {
    const uint32_t len = std::min(DeltaNetWorkspace::kSegTokens, T - seg);
    const uint32_t chunks = (len + DeltaNetWorkspace::kChunk - 1u) / DeltaNetWorkspace::kChunk;
    const float* q_s = q_dev + static_cast<size_t>(seg) * k_dim;
    const float* k_s = k_dev + static_cast<size_t>(seg) * k_dim;
    const float* v_s = v_dev + static_cast<size_t>(seg) * v_dim;
    const float* g_s = g_d_dev + static_cast<size_t>(seg) * num_v_heads;
    const float* b_s = beta_dev + static_cast<size_t>(seg) * num_v_heads;
    float* o_s = out_dev + static_cast<size_t>(seg) * v_dim;
    const bool last_seg = (seg + len >= T);
    const float* z_s =
        norm.z ? norm.z + static_cast<size_t>(seg) * norm.z_stride
               : static_cast<const float*>(nullptr);

    // Stage 1: chunk-parallel operators. Always barriered (§2.3): stage 2 reads the workspace.
    {
      XeExecContext s1_exec = exec;
      s1_exec.auto_barrier = true;
      uint32_t a = 0;
      auto r = detail::set_arg(kp, a++, q_s);
      if (!r.ok()) return r;
      r = detail::set_arg(kp, a++, k_s);
      if (!r.ok()) return r;
      r = detail::set_arg(kp, a++, g_s);
      if (!r.ok()) return r;
      r = detail::set_arg(kp, a++, b_s);
      if (!r.ok()) return r;
      r = detail::set_arg(kp, a++, rec);
      if (!r.ok()) return r;
      r = detail::set_arg(kp, a++, len);
      if (!r.ok()) return r;
      r = detail::set_arg(kp, a++, num_k_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(kp, a++, num_v_heads);
      if (!r.ok()) return r;
      r = detail::launch_1d(s1_exec, kp, (chunks * num_k_heads + 7u) / 8u, 128u);
      if (!r.ok()) return r;
    }
    // Stage 2: sequential recurrence, S register-resident. Barriered unless final launch (§2.3).
    {
      XeExecContext s2_exec = exec;
      if (!last_seg) s2_exec.auto_barrier = true;
      uint32_t a = 0;
      auto r = detail::set_arg(ks, a++, q_s);
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, k_s);
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, v_s);
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, static_cast<const void*>(rec));
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, state_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, o_s);
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, len);
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, num_k_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, num_v_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, norm.norm_w);
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, z_s);
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, norm.z_offset);
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, norm.z_stride);
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, norm.eps);
      if (!r.ok()) return r;
      r = detail::set_arg(ks, a++, use_sig);
      if (!r.ok()) return r;
      const uint32_t untied_flag = norm.norm_untied ? 1u : 0u;
      r = detail::set_arg(ks, a++, untied_flag);
      if (!r.ok()) return r;
      r = detail::launch_1d(s2_exec, ks, state_wgs, kStateWgLanes);
      if (!r.ok()) return r;
    }
  }
  return Result<void>::Ok();
}
#endif

}  // namespace

Result<void> init(const XeExecContext& exec) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "seq::init: null module cache");
  }
  auto r = exec.modules->load_module(kModHcNorm);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kModEngram);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kModDeltaNet);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kModDeltaNetChunk);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kModQsa);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kModQsaPrefillXmx);
  if (!r.ok()) return r;
  r = exec.modules->load_module(kModQsaFsa);
  if (!r.ok()) return r;
  if (exec.ctx && exec.ctx->context() && exec.ctx->device()) {
    ensure_seq_cleanup_hook_registered();
    auto ws = get_or_init_dn_workspace_rec(exec, 32u, /*on_init=*/true);
    if (!ws.ok()) return Result<void>::Err(ws.error(), ws.message());
    if (deltanet_xmx_enabled()) {
      auto ws64 = get_or_init_dn_c64_workspace(exec, 32u, /*on_init=*/true);
      if (!ws64.ok()) return Result<void>::Err(ws64.error(), ws64.message());
    }
    flush_qsa_retired_for_ctx(exec.ctx->context());
    auto sr = ensure_qsa_split_scratch(exec, kQsaSplitScratchInitBytes);
    if (!sr.ok()) return Result<void>::Err(sr.error(), sr.message());
    flush_qsa_fsa_retired_for_ctx(exec.ctx->context());
    auto fs = ensure_qsa_fsa_scratch(exec, kQsaFsaScratchInitBytes);
    if (!fs.ok()) return Result<void>::Err(fs.error(), fs.message());
    flush_qsa_radix_retired_for_ctx(exec.ctx->context());
    auto rs = ensure_qsa_radix_scratch(exec, kQsaRadixScratchInitBytes, /*allow_alloc=*/true);
    if (!rs.ok()) return Result<void>::Err(rs.error(), rs.message());
  }
  return Result<void>::Ok();
#endif
}

Result<void> rms_norm(const XeExecContext& exec,
                      const float* x_dev,
                      const float* w_dev,
                      float* out_dev,
                      uint32_t num_rows,
                      uint32_t dim,
                      float eps) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_dev; (void)w_dev; (void)out_dev; (void)num_rows; (void)dim; (void)eps;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const uint32_t w_groups = 1u;
  if ((dim & 3u) == 0u && dim <= 2048u) {
    auto kres = exec.modules->get_kernel(kModHcNorm, "rms_norm_f4_reg_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t dim4 = dim >> 2;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, x_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_rows);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, dim4);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w_groups);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, num_rows, 128u);
  }
  auto kres = exec.modules->get_kernel(kModHcNorm, "rms_norm_generic_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_groups);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, num_rows, 64u);
#endif
}

Result<void> grouped_rms_norm(const XeExecContext& exec,
                              const float* x_dev,
                              const float* w_dev,
                              float* out_dev,
                              uint32_t T,
                              uint32_t num_groups,
                              uint32_t group_dim,
                              float eps) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_dev; (void)w_dev; (void)out_dev; (void)T; (void)num_groups; (void)group_dim;
  (void)eps;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const uint32_t num_rows = T * num_groups;
  if ((group_dim & 3u) == 0u && group_dim <= 2048u) {
    auto kres = exec.modules->get_kernel(kModHcNorm, "rms_norm_f4_reg_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t dim4 = group_dim >> 2;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, x_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_rows);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, dim4);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_groups);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, num_rows, 128u);
  }
  auto kres = exec.modules->get_kernel(kModHcNorm, "rms_norm_generic_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_rows);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, group_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_groups);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, num_rows, 64u);
#endif
}

Result<void> hc_init(const XeExecContext& exec,
                     const float* tok_embd_dev,
                     float* res_hc_dev,
                     uint32_t T,
                     uint32_t hc_count,
                     uint32_t hidden_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)tok_embd_dev; (void)res_hc_dev; (void)T; (void)hc_count; (void)hidden_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if ((hidden_size & 3u) == 0u) {
    auto kres = exec.modules->get_kernel(kModHcNorm, "hc_init_f4_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t dim4 = hidden_size >> 2;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, tok_embd_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, res_hc_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, dim4);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, (dim4 + 63u) / 64u, 64u, T, 1u);
  }
  auto kres = exec.modules->get_kernel(kModHcNorm, "hc_init_scalar_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, tok_embd_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, res_hc_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size);
  if (!r.ok()) return r;
  const uint32_t total = T * hc_count * hidden_size;
  return detail::launch_1d(exec, k, (total + 63u) / 64u, 64u);
#endif
}

Result<void> hc_down_silu_split(const XeExecContext& exec,
                                const float* down_inject_dev,
                                float* lo_out_dev,
                                float* inject_out_dev,
                                uint32_t T,
                                uint32_t hc_lowrank,
                                uint32_t hc_count,
                                uint32_t src_stride) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)down_inject_dev; (void)lo_out_dev; (void)inject_out_dev; (void)T;
  (void)hc_lowrank; (void)hc_count; (void)src_stride;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  auto kres = exec.modules->get_kernel(kModHcNorm, "hc_down_silu_split_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, down_inject_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, lo_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inject_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_lowrank);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, src_stride);
  if (!r.ok()) return r;
  const uint32_t max_r = (hc_lowrank > hc_count) ? hc_lowrank : hc_count;
  return detail::launch_1d(exec, k, (max_r + 63u) / 64u, 64u, T, 1u);
#endif
}

Result<void> hc_mix_collapse(const XeExecContext& exec,
                             const float* x_norm_dev,
                             const float* gate_dev,
                             float* mixed_out_dev,
                             uint32_t T,
                             uint32_t hc_count,
                             uint32_t hidden_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_norm_dev; (void)gate_dev; (void)mixed_out_dev; (void)T; (void)hc_count;
  (void)hidden_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if ((hidden_size & 3u) == 0u) {
    auto kres = exec.modules->get_kernel(kModHcNorm, "hc_mix_collapse_f4_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t dim4 = hidden_size >> 2;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, x_norm_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, mixed_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, dim4);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, (dim4 + 63u) / 64u, 64u, T, 1u);
  }
  auto kres = exec.modules->get_kernel(kModHcNorm, "hc_mix_collapse_scalar_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, x_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mixed_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (hidden_size + 63u) / 64u, 64u, T, 1u);
#endif
}

Result<void> hc_combine(const XeExecContext& exec,
                        float* res_hc_dev,
                        const float* y_dev,
                        const float* inject_dev,
                        uint32_t T,
                        uint32_t hc_count,
                        uint32_t hidden_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)res_hc_dev; (void)y_dev; (void)inject_dev; (void)T; (void)hc_count;
  (void)hidden_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if ((hidden_size & 3u) == 0u) {
    auto kres = exec.modules->get_kernel(kModHcNorm, "hc_combine_f4_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t dim4 = hidden_size >> 2;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, res_hc_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, y_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, inject_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, dim4);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, (dim4 + 63u) / 64u, 64u, T, 1u);
  }
  auto kres = exec.modules->get_kernel(kModHcNorm, "hc_combine_scalar_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, res_hc_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, y_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inject_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (hidden_size + 63u) / 64u, 64u, T, 1u);
#endif
}

Result<void> engram_gate_and_dilated_conv1d(const XeExecContext& exec,
                                            float* res_hc_dev,
                                            const float* key_dev,
                                            const float* value_dev,
                                            const float* w_norm_key_dev,
                                            const float* w_norm_query_dev,
                                            const float* w_norm_conv_dev,
                                            const float* w_conv_dev,
                                            float* conv_state_dev,
                                            uint32_t conv_pos,
                                            float* scratch_dev,
                                            float* debug_gate_dev,
                                            float* debug_gated_dev,
                                            float* debug_conv_out_dev,
                                            uint32_t T,
                                            uint32_t hc_count,
                                            uint32_t hidden_size,
                                            uint32_t kernel_size,
                                            uint32_t dilation,
                                            float eps,
                                            const XeMutableU32Patcher* mut_conv_pos) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)res_hc_dev; (void)key_dev; (void)value_dev; (void)w_norm_key_dev;
  (void)w_norm_query_dev; (void)w_norm_conv_dev; (void)w_conv_dev; (void)conv_state_dev;
  (void)conv_pos; (void)scratch_dev; (void)debug_gate_dev; (void)debug_gated_dev;
  (void)debug_conv_out_dev; (void)T; (void)hc_count; (void)hidden_size; (void)kernel_size;
  (void)dilation; (void)eps; (void)mut_conv_pos;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if ((hidden_size & 3u) != 0u || hidden_size > 2048u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "engram_gate_and_dilated_conv1d requires hidden_size <= 2048 and % 4 == 0");
  }
  const uint32_t flat_dim = hc_count * hidden_size;
  const size_t chunk = static_cast<size_t>(T) * flat_dim;
  float* normed = scratch_dev;
  float* gate_scalars = scratch_dev + chunk;  // T * hc_count floats (fits easily inside 4*chunk)

  // Fused Pass 1: key/query RMSNorm + dot + signed-sqrt gate + conv RMSNorm (1 dispatch!)
  {
    auto kres = exec.modules->get_kernel(kModEngram, "engram_fused_gate_norm_f4_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t dim4 = hidden_size >> 2;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, res_hc_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, key_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, value_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w_norm_key_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w_norm_query_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w_norm_conv_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, normed);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_scalars);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, debug_gate_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, debug_gated_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, dim4);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps);
    if (!r.ok()) return r;
    r = detail::launch_1d(exec, k, T * hc_count, 128u);
    if (!r.ok()) return r;
  }

  // Fused Pass 2: Register-buffered dilated conv1d + SiLU + residual add (1 dispatch!)
  if (kernel_size == 4u && dilation == 3u) {
    auto kres = exec.modules->get_kernel(kModEngram, "engram_dilated_conv_add_k4d3_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, res_hc_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, value_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_scalars);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, normed);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w_conv_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, conv_state_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, debug_conv_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, conv_pos);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hidden_size);
    if (!r.ok()) return r;
    const bool reg_mut = (mut_conv_pos != nullptr && mut_conv_pos->active());
    uint64_t cmd_id = 0ULL;
    if (reg_mut) {
      auto cid = mut_conv_pos->next_cmd_id(mut_conv_pos->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = detail::launch_1d(exec, k, (flat_dim + 63u) / 64u, 64u);
    if (!r.ok()) return r;
    if (reg_mut) {
      return mut_conv_pos->register_u32(mut_conv_pos->user, cmd_id, 7u, mut_conv_pos->value_ptr);
    }
    return Result<void>::Ok();
  }

  auto kres = exec.modules->get_kernel(kModEngram, "engram_dilated_conv_add_generic_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, res_hc_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, value_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_scalars);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, normed);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_conv_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, conv_state_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_conv_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, conv_pos);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kernel_size);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, dilation);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (flat_dim + 63u) / 64u, 64u);
#endif
}

Result<void> deltanet_prep_gates(const XeExecContext& exec,
                                 const float* beta_alpha_dev,
                                 const float* dt_bias_dev,
                                 const float* ssm_a_dev,
                                 float* g_d_out_dev,
                                 float* beta_out_dev,
                                 float* debug_softplus_dev,
                                 uint32_t T,
                                 uint32_t num_v_heads,
                                 uint32_t beta_offset,
                                 uint32_t alpha_offset,
                                 uint32_t src_stride) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)beta_alpha_dev; (void)dt_bias_dev; (void)ssm_a_dev; (void)g_d_out_dev;
  (void)beta_out_dev; (void)debug_softplus_dev; (void)T; (void)num_v_heads; (void)beta_offset;
  (void)alpha_offset; (void)src_stride;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  auto kres = exec.modules->get_kernel(kModDeltaNet, "deltanet_prep_gates_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, beta_alpha_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, dt_bias_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, ssm_a_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, g_d_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_softplus_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_v_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta_offset);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, alpha_offset);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, src_stride);
  if (!r.ok()) return r;
  const uint32_t wg = (num_v_heads < 32u) ? num_v_heads : 32u;
  return detail::launch_1d(exec, k, (num_v_heads + wg - 1u) / wg, wg, T, 1u);
#endif
}

Result<void> causal_conv1d_silu(const XeExecContext& exec,
                                const float* x_dev,
                                uint32_t x_stride,
                                const float* w_conv_dev,
                                float* raw_out_dev,
                                float* silu_out_dev,
                                float* conv_state_dev,
                                uint32_t conv_pos,
                                uint32_t T,
                                uint32_t channels,
                                uint32_t kernel_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_dev; (void)x_stride; (void)w_conv_dev; (void)raw_out_dev;
  (void)silu_out_dev; (void)conv_state_dev; (void)conv_pos; (void)T; (void)channels;
  (void)kernel_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (kernel_size == 4u) {
    auto kres = exec.modules->get_kernel(kModDeltaNet, "causal_conv1d_silu_k4_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, x_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, x_stride);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w_conv_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, raw_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, silu_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, conv_state_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, conv_pos);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, channels);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, (channels + 63u) / 64u, 64u);
  }
  auto kres = exec.modules->get_kernel(kModDeltaNet, "causal_conv1d_silu_generic_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_stride);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_conv_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, raw_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, silu_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, conv_state_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, conv_pos);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, channels);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kernel_size);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (channels + 63u) / 64u, 64u);
#endif
}

Result<void> deltanet_split_l2_norm(const XeExecContext& exec,
                                    const float* qkv_conv_dev,
                                    float* q_out_dev,
                                    float* k_out_dev,
                                    float* v_out_dev,
                                    uint32_t T,
                                    uint32_t num_k_heads,
                                    uint32_t head_k_dim,
                                    uint32_t num_v_heads,
                                    uint32_t head_v_dim,
                                    float eps) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)qkv_conv_dev; (void)q_out_dev; (void)k_out_dev; (void)v_out_dev; (void)T;
  (void)num_k_heads; (void)head_k_dim; (void)num_v_heads; (void)head_v_dim; (void)eps;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if ((head_k_dim & 3u) != 0u || (head_v_dim & 3u) != 0u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "deltanet_split_l2_norm requires head dims multiple of 4");
  }
  auto kres = exec.modules->get_kernel(kModDeltaNet, "deltanet_split_l2_norm_f4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t hk4 = head_k_dim >> 2;
  const uint32_t hv4 = head_v_dim >> 2;
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, qkv_conv_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_k_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hk4);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_v_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hv4);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps);
  if (!r.ok()) return r;
  const uint32_t wgs = T * (2u * num_k_heads + num_v_heads);
  return detail::launch_1d(exec, k, wgs, 32u);
#endif
}

/// T13 DeltaNet recurrent speedup gate (default ON = 1): selects the 64-lane scalar streaming
/// v2 recurrent kernels (`deltanet_recurrent_f4_v2_kernel`,
/// `deltanet_recurrent_pingpong_f4_v2_kernel`), bit-identical to the legacy 16-lane float4
/// kernels; `ARCJET_DELTANET_T13=0|false|off` falls back to the legacy kernels.
bool deltanet_t13_v2_enabled() noexcept {
  const char* e = std::getenv("ARCJET_DELTANET_T13");
  if (e == nullptr || *e == '\0') return true;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(
        stderr,
        "[arcjet] warning: unrecognized ARCJET_DELTANET_T13='%s', defaulting to 1\n", e);
  }
  return true;
}

Result<void> deltanet_recurrent(const XeExecContext& exec,
                                const float* q_dev,
                                const float* k_dev,
                                const float* v_dev,
                                const float* g_d_dev,
                                const float* beta_dev,
                                float* state_dev,
                                float* out_dev,
                                uint32_t T,
                                uint32_t num_k_heads,
                                uint32_t head_k_dim,
                                uint32_t num_v_heads,
                                uint32_t head_v_dim,
                                bool allow_chunkwise) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)k_dev; (void)v_dev; (void)g_d_dev; (void)beta_dev;
  (void)state_dev; (void)out_dev; (void)T; (void)num_k_heads; (void)head_k_dim; (void)num_v_heads;
  (void)head_v_dim; (void)allow_chunkwise;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (allow_chunkwise && T >= 32u && head_k_dim == 128u && head_v_dim == 128u &&
      num_k_heads > 0u && num_v_heads > 0u && (num_v_heads % num_k_heads) == 0u &&
      !dn_force_recurrent()) {
    if (t08_dn_prefill_enabled()) {
      return launch_dn_chunkwise(exec, q_dev, k_dev, v_dev, g_d_dev, beta_dev, state_dev, out_dev,
                                 T, num_k_heads, num_v_heads, DnNormEpilogue{});
    }
    auto kres = exec.modules->get_kernel(kModDeltaNet, "deltanet_chunkwise_wy_xmx_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, q_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, g_d_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, beta_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, state_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_k_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, head_k_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_v_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, head_v_dim);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, num_v_heads, 512u);
  }

  if (head_k_dim <= 128u && ((head_v_dim & 63u) == 0u) && head_v_dim > 0u) {
    const bool use_v2 = deltanet_t13_v2_enabled();
    const char* kname =
        use_v2 ? "deltanet_recurrent_f4_v2_kernel" : "deltanet_recurrent_f4_kernel";
    auto kres = exec.modules->get_kernel(kModDeltaNet, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t hv4 = head_v_dim >> 2;
    const uint32_t wgs = num_v_heads * (hv4 >> 4);
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, q_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, g_d_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, beta_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, state_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_k_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, head_k_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_v_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hv4);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, wgs, use_v2 ? 64u : 16u);
  }

  // Note: `deltanet_chunkwise_wy_kernel` (C=64) is also AOT-compiled in `deltanet_fused.cl`
  // and verified in `tests/xe_seq/test_xe_seq.cpp`; `deltanet_recurrent_f4_kernel` is dispatched
  // here because it measured 3.6x faster than scalar FP32 WY on Arc 140T.
  const bool slm_eligible = (head_k_dim <= 128u) && ((head_v_dim & 31u) == 0u) && head_v_dim > 0u;

  const char* kname = slm_eligible ? "deltanet_recurrent_slm_kernel"
                                   : "deltanet_recurrent_generic_kernel";
  const uint32_t wgs = slm_eligible ? (num_v_heads * (head_v_dim >> 5)) : num_v_heads;
  const uint32_t wg_sz = slm_eligible ? 32u : head_v_dim;

  auto kres = exec.modules->get_kernel(kModDeltaNet, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, g_d_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_k_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_k_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_v_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_v_dim);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, wgs, wg_sz);
#endif
}

Result<void> deltanet_recurrent_batched(const XeExecContext& exec,
                                        const float* q_dev,
                                        const float* k_dev,
                                        const float* v_dev,
                                        const float* g_d_dev,
                                        const float* beta_dev,
                                        float* const* state_devs,
                                        float* out_dev,
                                        uint32_t M,
                                        uint32_t num_k_heads,
                                        uint32_t head_k_dim,
                                        uint32_t num_v_heads,
                                        uint32_t head_v_dim) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)k_dev; (void)v_dev; (void)g_d_dev; (void)beta_dev;
  (void)state_devs; (void)out_dev; (void)M; (void)num_k_heads; (void)head_k_dim;
  (void)num_v_heads; (void)head_v_dim;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (M == 0u) return Result<void>::Ok();
  if (num_k_heads == 0u || num_v_heads == 0u || head_k_dim == 0u || head_v_dim == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_recurrent_batched: zero head count or head dim");
  }
  if (!state_devs || !q_dev || !k_dev || !v_dev || !g_d_dev || !beta_dev || !out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_recurrent_batched: null pointer argument");
  }
  for (uint32_t i = 0; i < M; ++i) {
    if (!state_devs[i]) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "deltanet_recurrent_batched: null state pointer");
    }
  }

  if (M <= 4u && head_k_dim <= 128u && ((head_v_dim & 63u) == 0u) && head_v_dim > 0u) {
    auto kres = exec.modules->get_kernel(kModDeltaNet, "deltanet_recurrent_batched_f4_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t hv4 = head_v_dim >> 2;
    const uint32_t wgs = num_v_heads * (hv4 >> 4);
    float* s0 = state_devs[0];
    float* s1 = (M > 1u) ? state_devs[1] : s0;
    float* s2 = (M > 2u) ? state_devs[2] : s0;
    float* s3 = (M > 3u) ? state_devs[3] : s0;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, q_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, g_d_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, beta_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, s0);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, s1);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, s2);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, s3);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, M);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_k_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, head_k_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_v_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hv4);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, wgs, 16u, M, 1u);
  }

  // Fallback for M > 4 or non-float4 shapes: independent per-row T=1 launches.
  // Rows write disjoint state/output ranges; honor caller's exec.auto_barrier on the final launch.
  const size_t k_dim = static_cast<size_t>(num_k_heads) * static_cast<size_t>(head_k_dim);
  const size_t v_dim = static_cast<size_t>(num_v_heads) * static_cast<size_t>(head_v_dim);
  XeExecContext row_exec = exec;
  row_exec.auto_barrier = false;
  for (uint32_t i = 0; i < M; ++i) {
    const bool last = (i + 1u == M);
    auto r = deltanet_recurrent(
        last ? exec : row_exec,
        q_dev + static_cast<size_t>(i) * k_dim,
        k_dev + static_cast<size_t>(i) * k_dim,
        v_dev + static_cast<size_t>(i) * v_dim,
        g_d_dev + static_cast<size_t>(i) * num_v_heads,
        beta_dev + static_cast<size_t>(i) * num_v_heads,
        state_devs[i],
        out_dev + static_cast<size_t>(i) * v_dim,
        1u, num_k_heads, head_k_dim, num_v_heads, head_v_dim, false);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

Result<void> deltanet_norm_gated(const XeExecContext& exec,
                                 const float* o_dev,
                                 const float* ssm_norm_dev,
                                 const float* z_dev,
                                 uint32_t z_offset,
                                 uint32_t z_stride,
                                 float* out_dev,
                                 uint32_t T,
                                 uint32_t num_v_heads,
                                 uint32_t head_v_dim,
                                 float eps,
                                 bool use_sigmoid_gate,
                                 bool ssm_norm_untied) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)o_dev; (void)ssm_norm_dev; (void)z_dev; (void)z_offset; (void)z_stride;
  (void)out_dev; (void)T; (void)num_v_heads; (void)head_v_dim; (void)eps; (void)use_sigmoid_gate;
  (void)ssm_norm_untied;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const uint32_t use_sig = use_sigmoid_gate ? 1u : 0u;
  const uint32_t untied_flag = ssm_norm_untied ? 1u : 0u;
  if ((head_v_dim & 3u) == 0u) {
    auto kres = exec.modules->get_kernel(kModDeltaNet, "deltanet_norm_gated_f4_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t hv4 = head_v_dim >> 2;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, o_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, ssm_norm_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, z_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, z_offset);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, z_stride);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_v_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hv4);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, use_sig);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, untied_flag);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, T * num_v_heads, 32u);
  }
  auto kres = exec.modules->get_kernel(kModDeltaNet, "deltanet_norm_gated_generic_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, o_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, ssm_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, z_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, z_offset);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, z_stride);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_v_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_v_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, use_sig);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, untied_flag);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * num_v_heads, 64u);
#endif
}

Result<void> qsa_prepare_qkv(const XeExecContext& exec,
                             const float* q_gate_raw_dev,
                             const float* k_raw_dev,
                             const float* v_raw_dev,
                             const float* q_norm_dev,
                             const float* k_norm_dev,
                             float* q_out_dev,
                             float* gate_out_dev,
                             uint16_t* k_cache_fp16_dev,
                             uint16_t* v_cache_fp16_dev,
                             float* debug_q_normed_dev,
                             float* debug_k_normed_dev,
                             uint32_t pos0,
                             uint32_t T,
                             uint32_t num_q_heads,
                             uint32_t num_kv_heads,
                             uint32_t head_dim,
                             uint32_t rotary_dim,
                             float rope_theta,
                             float eps) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_gate_raw_dev; (void)k_raw_dev; (void)v_raw_dev; (void)q_norm_dev;
  (void)k_norm_dev; (void)q_out_dev; (void)gate_out_dev; (void)k_cache_fp16_dev;
  (void)v_cache_fp16_dev; (void)debug_q_normed_dev; (void)debug_k_normed_dev; (void)pos0;
  (void)T; (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)rotary_dim;
  (void)rope_theta; (void)eps;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  // Single fused dispatch for Q+gate + K+V!
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_prepare_qkv_fused_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_gate_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_fp16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_fp16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_q_normed_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_k_normed_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * (num_q_heads + num_kv_heads), 64u);
#endif
}

Result<void> qsa_indexer_update(const XeExecContext& exec,
                                const float* idx_q_raw_dev,
                                const float* idx_k_raw_dev,
                                const float* idx_q_norm_dev,
                                const float* idx_k_norm_dev,
                                float* idx_q_out_dev,
                                uint16_t* idx_k_raw_cache_fp16_dev,
                                uint16_t* idx_k_pool_cache_fp16_dev,
                                uint32_t pos0,
                                uint32_t T,
                                uint32_t indexer_n_heads,
                                uint32_t indexer_head_dim,
                                uint32_t rotary_dim,
                                float rope_theta,
                                uint32_t kpool,
                                float eps,
                                const XeMutableU32Patcher* mut_pos0,
                                const XeMutableU32Patcher* mut_first_pool,
                                const XeMutableU32Patcher* mut_num_new_pools) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_q_raw_dev; (void)idx_k_raw_dev; (void)idx_q_norm_dev; (void)idx_k_norm_dev;
  (void)idx_q_out_dev; (void)idx_k_raw_cache_fp16_dev; (void)idx_k_pool_cache_fp16_dev; (void)pos0;
  (void)T; (void)indexer_n_heads; (void)indexer_head_dim; (void)rotary_dim; (void)rope_theta;
  (void)kpool; (void)eps; (void)mut_pos0; (void)mut_first_pool; (void)mut_num_new_pools;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const bool reg_mut_pos = (mut_pos0 != nullptr && mut_pos0->active());
  // Single-token mutable decode path: fused kernel handles both idx_q/idx_k_raw and conditional
  // idx_k_pool update internally from mutable arg 7 (`pos0`), so the graph never depends on
  // whether `(pos0 + 1) % kpool == 0`.
  if (reg_mut_pos && T == 1u && indexer_head_dim <= 256u) {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_q_kraw_kpool_decode_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_raw_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_norm_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_norm_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_n_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rotary_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rope_theta);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps);
    if (!r.ok()) return r;
    auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    r = detail::launch_1d(exec, k, indexer_n_heads + 1u, 64u);
    if (!r.ok()) return r;
    return mut_pos0->register_u32(mut_pos0->user, cid.value(), 7u, mut_pos0->value_ptr);
  }

  const bool reg_mut_pools = (reg_mut_pos && mut_first_pool != nullptr && mut_first_pool->active() &&
                              mut_num_new_pools != nullptr && mut_num_new_pools->active());
  // Fused Pass 1: idx_q (norm + M-RoPE) + idx_k_raw FP16 cache append in 1 dispatch!
  // Pass 2 below READS the idx_k_raw cache written here, so whenever pass 2 follows, pass 1 is an
  // intermediate stage and forces auto_barrier = true (CODING_STANDARDS §2.3); only the final
  // launch honors the caller's exec.auto_barrier. When pass 2 is skipped, pass 1 IS the final
  // launch and keeps honoring the caller's exec (no hidden barrier on the common decode token).
  const uint32_t old_pools = pos0 / kpool;
  const uint32_t new_pools = (pos0 + T) / kpool;
  const bool has_pool_stage = reg_mut_pools || (new_pools > old_pools);

  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  const XeExecContext& pass1_exec = has_pool_stage ? internal_exec : exec;

  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_q_kraw_fused_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_raw_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_norm_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_n_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rotary_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rope_theta);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps);
    if (!r.ok()) return r;
    uint64_t cmd_id = 0ULL;
    if (reg_mut_pos) {
      auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = detail::launch_1d(pass1_exec, k, T * (indexer_n_heads + 1u), 64u);
    if (!r.ok()) return r;
    if (reg_mut_pos) {
      r = mut_pos0->register_u32(mut_pos0->user, cmd_id, 5u, mut_pos0->value_ptr);
      if (!r.ok()) return r;
    }
  }

  if (has_pool_stage) {
    if (indexer_head_dim > 256u) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "qsa_indexer_update requires indexer_head_dim <= 256");
    }
    const uint32_t count = new_pools - old_pools;
    const uint32_t launch_wgs = reg_mut_pools ? ((T / kpool) + 1u) : count;
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_k_pool_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_norm_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, old_pools);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, count);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rotary_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rope_theta);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps);
    if (!r.ok()) return r;
    uint64_t cmd_id = 0ULL;
    if (reg_mut_pools) {
      auto cid = mut_first_pool->next_cmd_id(mut_first_pool->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = detail::launch_1d(exec, k, launch_wgs, 64u);
    if (!r.ok()) return r;
    if (reg_mut_pools) {
      r = mut_first_pool->register_u32(mut_first_pool->user, cmd_id, 3u, mut_first_pool->value_ptr);
      if (!r.ok()) return r;
      r = mut_num_new_pools->register_u32(mut_num_new_pools->user, cmd_id, 4u,
                                          mut_num_new_pools->value_ptr);
      if (!r.ok()) return r;
    }
  }
  return Result<void>::Ok();
#endif
}

#ifdef ARCJET_ENABLE_GPU
namespace {
// Fast-path bypass: when max_visible_seq / kpool <= indexer_budget / kpool, ALL causal keys fit
// within budget -> skip indexer select & mask DRAM I/O completely.
uint32_t qsa_use_mask(uint32_t pos0, uint32_t T, uint32_t kpool, uint32_t indexer_budget) {
  const uint32_t max_visible_pools = (pos0 + T) / kpool;
  const uint32_t max_top_pools = indexer_budget / kpool;
  return (max_visible_pools > max_top_pools) ? 1u : 0u;
}

// T17 prefill score tile: pooled-key rows per (split, 8-query tile) work group.
constexpr uint32_t kQsaPrefillScoreBlocksPerSplit = 512u;
// Decode/verify (T <= 8) score sweep work groups (T05). T17 measured 128 WGs: no gain at
// 32K-200K (17_03 log: 506 vs 486 us at 200K), so 32 stays.
constexpr uint32_t kQsaDecodeScoreWgs = 32u;

// The token-tiled prefill score kernel implements the 4-head x 128-dim indexer shape only.
bool qsa_tiled_prefill_scores(uint32_t indexer_n_heads, uint32_t indexer_head_dim) {
  return indexer_n_heads == 4u && indexer_head_dim == 128u;
}
}  // namespace
#endif

/// T39 XMX `dpas` QSA Indexer prefill gate: default ON (=1); parses 1/true/on vs 0/false/off
/// case-insensitively and warns once on unrecognized spellings.
bool t39_qsa_xmx_indexer_enabled() noexcept {
  const char* e = std::getenv("ARCJET_T39_QSA_XMX_INDEXER");
  if (e == nullptr || *e == '\0') return true;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(
        stderr,
        "[arcjet] warning: unrecognized ARCJET_T39_QSA_XMX_INDEXER='%s', defaulting to 1\n", e);
  }
  return true;
}

/// T39 compact block-list QSA sparse prefill gate: default ON (=1); parses 1/true/on vs
/// 0/false/off case-insensitively and warns once on unrecognized spellings.
bool t39_qsa_compact_enabled() noexcept {
  const char* e = std::getenv("ARCJET_T39_QSA_COMPACT");
  if (e == nullptr || *e == '\0') return true;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_T39_QSA_COMPACT='%s', defaulting to 1\n",
                 e);
  }
  return true;
}

/// T39 fused DeltaNet prefill gate (default ON = 1): connects `deltanet_prep_gates` +
/// `deltanet_conv_split_l2_prefill_kernel` -> `deltanet_chunk_prep_c16_kernel` ->
/// `deltanet_chunk_state_c16_kernel` with `DnNormEpilogue` active.
bool t39_dn_fused_enabled() noexcept {
  const char* e = std::getenv("ARCJET_T39_DN_FUSED");
  if (e == nullptr || *e == '\0') return true;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_T39_DN_FUSED='%s', defaulting to 1\n", e);
  }
  return true;
}

bool qsa_prefill_xmx_enabled() noexcept {
  const char* e = std::getenv("ARCJET_QSA_PREFILL_XMX");
  if (e == nullptr || *e == '\0') return true;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_QSA_PREFILL_XMX='%s', defaulting to 1\n", e);
  }
  return true;
}

bool qsa_prefill_xmx_selected(bool prompt_read, uint32_t T, uint32_t gqa_group, uint32_t kpool,
                              bool patched_pos0) noexcept {
  return prompt_read && T >= 16u && gqa_group == 8u && kpool == 4u && !patched_pos0 &&
         qsa_prefill_xmx_enabled();
}

bool qsa_fsa_enabled() noexcept {
  const char* e = std::getenv("ARCJET_QSA_FSA");
  if (e == nullptr || *e == '\0') return false;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr, "[arcjet] warning: unrecognized ARCJET_QSA_FSA='%s', defaulting to 0\n",
                 e);
  }
  return false;
}

bool qsa_hisa_enabled() noexcept {
  const char* e = std::getenv("ARCJET_QSA_HISA");
  if (e == nullptr || *e == '\0') return false;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr, "[arcjet] warning: unrecognized ARCJET_QSA_HISA='%s', defaulting to 0\n",
                 e);
  }
  return false;
}

bool paged_kv_enabled() noexcept {
  const char* e = std::getenv("ARCJET_PAGED_KV");
  if (e == nullptr || *e == '\0') return false;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr, "[arcjet] warning: unrecognized ARCJET_PAGED_KV='%s', defaulting to 0\n",
                 e);
  }
  return false;
}

bool kv_smooth_fwht_enabled() noexcept {
  const char* e = std::getenv("ARCJET_KV_SMOOTH_FWHT");
  if (e == nullptr || *e == '\0') return false;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_KV_SMOOTH_FWHT='%s', defaulting to 0\n", e);
  }
  return false;
}

bool kv_nvfp4_enabled() noexcept {
  const char* e = std::getenv("ARCJET_KV_NVFP4");
  if (e == nullptr || *e == '\0') return false;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr, "[arcjet] warning: unrecognized ARCJET_KV_NVFP4='%s', defaulting to 0\n",
                 e);
  }
  return false;
}

bool deltanet_xmx_enabled() noexcept {
  const char* e = std::getenv("ARCJET_DELTANET_XMX");
  if (e == nullptr || *e == '\0') return false;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_DELTANET_XMX='%s', defaulting to 0\n", e);
  }
  return false;
}

bool qsa_verify_shared_kv_enabled() noexcept {
  const char* e = std::getenv("ARCJET_QSA_VERIFY_SHARED_KV");
  if (e == nullptr || *e == '\0') return true;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_QSA_VERIFY_SHARED_KV='%s', defaulting to 1\n",
                 e);
  }
  return true;
}

/// v15 Ticket 21: fast Q8G32 split kernel gate (default ON = 1). The optimized
/// qsa_flash_decode_gqa8_split_q8g32_kernel dequantizes each Q8G32 KV row once per loader subgroup
/// into an 8 KiB float SMEM staging area instead of re-decoding it in all 8 Q-head subgroups per
/// token; ARCJET_QSA_Q8G32_SPLIT_FAST=0/false/off selects the unchanged legacy kernel on the
/// qsa_attention_q8g32 dispatcher paths (the pre-recorded MTP verify graph launches the fast kernel
/// by fixed name; flip there or revert the commit if NAS parity fails). Unrecognized values warn
/// once and default to 1.
bool qsa_q8g32_split_fast_enabled() noexcept {
  const char* e = std::getenv("ARCJET_QSA_Q8G32_SPLIT_FAST");
  if (e == nullptr || *e == '\0') return true;
  if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
  if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized ARCJET_QSA_Q8G32_SPLIT_FAST='%s', defaulting to 1\n",
                 e);
  }
  return true;
}

namespace {

// Strict unsigned decimal parse (digits only): rejects empty, negative, whitespace, trailing text
// and uint64 overflow so env overrides fail closed to their documented fallback.
inline bool qsa_parse_dec_u64(const char* s, uint64_t* out) noexcept {
  if (s == nullptr || *s == '\0') return false;
  uint64_t v = 0ULL;
  const uint64_t kMax = ~static_cast<uint64_t>(0);
  for (const char* p = s; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') return false;
    const uint64_t d = static_cast<uint64_t>(*p - '0');
    if (v > (kMax - d) / 10ULL) return false;
    v = v * 10ULL + d;
  }
  *out = v;
  return true;
}

}  // namespace

/// Adaptive QSA split count for single-token decode / draft (v15 ticket 15):
/// total_blocks = (pos0 + T + 3) >> 2, splits = clamp(4 * ceil(total_blocks / 256), 4, 32) so each
/// split owns ~64 KV blocks (256 tokens) and num_kv_heads * splits stays a multiple of 4.
/// ARCJET_QSA_DECODE_SPLITS overrides: unset/empty/0 = adaptive; a nonzero decimal forces the value
/// clamped to 4..32; invalid/negative warns once and falls back to adaptive.
uint32_t qsa_decode_splits(uint32_t pos0, uint32_t T) noexcept {
  const char* e = std::getenv("ARCJET_QSA_DECODE_SPLITS");
  if (e != nullptr && *e != '\0') {
    uint64_t forced = 0ULL;
    if (qsa_parse_dec_u64(e, &forced)) {
      if (forced != 0ULL) {
        if (forced < 4ULL) return 4u;
        if (forced > 32ULL) return 32u;
        return static_cast<uint32_t>(forced);
      }
    } else {
      static std::atomic<bool> warned{false};
      if (!warned.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(
            stderr,
            "[arcjet] warning: unrecognized ARCJET_QSA_DECODE_SPLITS='%s', using adaptive splits\n",
            e);
      }
    }
  }
  const uint64_t total_blocks = (static_cast<uint64_t>(pos0) + static_cast<uint64_t>(T) + 3ULL) >> 2;
  const uint64_t slices = (total_blocks + 255ULL) >> 8;  // ceil(total_blocks / 256)
  uint64_t splits = 4ULL * slices;
  if (splits < 4ULL) splits = 4ULL;
  if (splits > 32ULL) splits = 32ULL;
  return static_cast<uint32_t>(splits);
}

/// Shared-KV verify gate (v15 ticket 15, revised after NAS gate): ARCJET_QSA_VERIFY_SHARED_KV is an
/// explicit 1/true/on vs 0/false/off override that wins. Otherwise shared-KV verify is OPT-IN via
/// ARCJET_QSA_SHARED_KV_MIN_CTX (enabled when pos0 + T >= that value; invalid warns once and stays
/// disabled). Default is OFF: on the merged zero-spill build at 16K context shared verify measured
/// qsa_seq 20.57 ms vs 9.65 ms for the non-shared per-row path (decode 41.14 vs 46.21 tok/s), and
/// pre-T15 64K measured 48.49 vs 23.05 ms; the legacy qsa_verify_shared_kv_enabled() (default ON)
/// contract is kept untouched for existing callers/tests.
bool qsa_verify_shared_kv_active(uint32_t pos0, uint32_t T) noexcept {
  const char* e = std::getenv("ARCJET_QSA_VERIFY_SHARED_KV");
  if (e != nullptr && *e != '\0') {
    if (dn_eq_icase(e, "1") || dn_eq_icase(e, "true") || dn_eq_icase(e, "on")) return true;
    if (dn_eq_icase(e, "0") || dn_eq_icase(e, "false") || dn_eq_icase(e, "off")) return false;
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(stderr,
                   "[arcjet] warning: unrecognized ARCJET_QSA_VERIFY_SHARED_KV='%s', falling back to "
                   "the default (disabled)\n",
                   e);
    }
  }
  const char* m = std::getenv("ARCJET_QSA_SHARED_KV_MIN_CTX");
  if (m == nullptr || *m == '\0') return false;
  uint64_t min_ctx = 0ULL;
  if (qsa_parse_dec_u64(m, &min_ctx)) {
    return (static_cast<uint64_t>(pos0) + static_cast<uint64_t>(T)) >= min_ctx;
  }
  static std::atomic<bool> warned_min{false};
  if (!warned_min.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(
        stderr,
        "[arcjet] warning: unrecognized ARCJET_QSA_SHARED_KV_MIN_CTX='%s', keeping shared-KV "
        "verify disabled\n",
        m);
  }
  return false;
}

Result<void> qsa_indexer_scores(const XeExecContext& exec,
                                const float* idx_q_dev,
                                const uint16_t* idx_k_pool_cache_fp16_dev,
                                float* idx_scores_scratch_dev,
                                uint32_t pos0,
                                uint32_t T,
                                uint32_t indexer_n_heads,
                                uint32_t indexer_head_dim,
                                uint32_t kpool,
                                uint32_t indexer_budget,
                                const XeMutableU32Patcher* mut_pos0) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_q_dev; (void)idx_k_pool_cache_fp16_dev; (void)idx_scores_scratch_dev;
  (void)pos0; (void)T; (void)indexer_n_heads; (void)indexer_head_dim; (void)kpool;
  (void)indexer_budget; (void)mut_pos0;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "qsa_indexer_scores: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (kpool == 0u || indexer_budget < kpool) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_scores: invalid kpool or indexer_budget");
  }
  if (qsa_use_mask(pos0, T, kpool, indexer_budget) == 0u) return Result<void>::Ok();
  // CODING_STANDARDS §2.3: this stage is never the final launch of the QSA pipeline (its scores
  // are consumed by qsa_indexer_select / the fused select kernel), so force an internal barrier
  // exactly like qsa_sparse_attention's internal_exec does for its intermediate stages. Only
  // qsa_attention's final launch honors the caller's exec.auto_barrier.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  if (T <= 8u) {
    // Parallel multi-WG score sweep across all 8 Xe-cores.
    const uint32_t score_wgs_per_t = std::max(1u, kQsaDecodeScoreWgs / T);
    {
      auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_scores_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0;
      auto r = detail::set_arg(k, a++, idx_q_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, idx_scores_scratch_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pos0);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, T);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, indexer_n_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, indexer_head_dim);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, kpool);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, indexer_budget);
      if (!r.ok()) return r;
      const bool reg_mut = (mut_pos0 != nullptr && mut_pos0->active());
      uint64_t cmd_id = 0ULL;
      if (reg_mut) {
        auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
        if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
        cmd_id = cid.value();
      }
      r = detail::launch_1d(internal_exec, k, T * score_wgs_per_t, 64u);
      if (!r.ok()) return r;
      if (reg_mut) {
        r = mut_pos0->register_u32(mut_pos0->user, cmd_id, 3u, mut_pos0->value_ptr);
        if (!r.ok()) return r;
      }
    }
    return Result<void>::Ok();
  }
  if (!qsa_tiled_prefill_scores(indexer_n_heads, indexer_head_dim)) {
    // Other indexer shapes: scores are produced inside qsa_indexer_select's fused kernel.
    return Result<void>::Ok();
  }
  const uint32_t max_pools = (pos0 + T) / kpool;
  const uint32_t n_splits = (max_pools + kQsaPrefillScoreBlocksPerSplit - 1u) /
                            kQsaPrefillScoreBlocksPerSplit;
  // v1.4 T49: Low-SLM (12.0 KiB, 2x occupancy) single-slice XMX dpas.8x8x16 prefill score sweep
  // (opt-in with ARCJET_QSA_FSA=1 until Gate 3 KLD; default keeps T39 exact 2-slice XMX <= 5e-5).
  if (T >= 16u && qsa_fsa_enabled()) {
    const uint32_t n_qtiles8 = (T + 7u) / 8u;
    const uint32_t* null_pt = nullptr;
    const uint32_t zero_off = 0u;
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_scores_xmx_lowslm_prefill_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, null_pt);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, zero_off);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_scores_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_budget);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kQsaPrefillScoreBlocksPerSplit);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, n_splits * n_qtiles8, 64u);
  }
  if (T >= 16u && t39_qsa_xmx_indexer_enabled()) {
    const uint32_t n_qtiles16 = (T + 15u) / 16u;
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_scores_xmx_prefill_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_scores_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_budget);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kQsaPrefillScoreBlocksPerSplit);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, n_splits * n_qtiles16, 128u);
  }
  // Fallback (T in 9..15 or ARCJET_T39_QSA_XMX_INDEXER=0): T17 8-query scalar EU score sweep.
  const uint32_t n_tiles = (T + 7u) / 8u;
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_scores_prefill_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_q_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_scores_scratch_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_budget);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kQsaPrefillScoreBlocksPerSplit);
  if (!r.ok()) return r;
  return detail::launch_1d(internal_exec, k, n_splits * n_tiles, 128u);
#endif
}

Result<void> qsa_indexer_select(const XeExecContext& exec,
                                const float* idx_q_dev,
                                const uint16_t* idx_k_pool_cache_fp16_dev,
                                float* idx_scores_scratch_dev,
                                uint8_t* visible_mask_scratch_dev,
                                uint32_t pos0,
                                uint32_t T,
                                uint32_t indexer_n_heads,
                                uint32_t indexer_head_dim,
                                uint32_t kpool,
                                uint32_t indexer_budget) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_q_dev; (void)idx_k_pool_cache_fp16_dev; (void)idx_scores_scratch_dev;
  (void)visible_mask_scratch_dev; (void)pos0; (void)T; (void)indexer_n_heads;
  (void)indexer_head_dim; (void)kpool; (void)indexer_budget;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (qsa_use_mask(pos0, T, kpool, indexer_budget) == 0u) return Result<void>::Ok();
  // CODING_STANDARDS §2.3: this stage is never the final launch of the QSA pipeline (its mask is
  // consumed by qsa_attention), so force an internal barrier exactly like qsa_sparse_attention's
  // internal_exec does for its intermediate stages. Only qsa_attention's final launch honors the
  // caller's exec.auto_barrier.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  if (T <= 8u || qsa_tiled_prefill_scores(indexer_n_heads, indexer_head_dim)) {
    // One 256-thread WG per query over the scores written by qsa_indexer_scores: register-cached
    // (n_pool <= 2048) / SLM (<= 4096) 8-way binary search, or exact SLM radix select beyond.
    {
      auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_select_from_scores_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0;
      auto r = detail::set_arg(k, a++, idx_scores_scratch_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, visible_mask_scratch_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pos0);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, T);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, kpool);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, indexer_budget);
      if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, k, T, 256u);
      if (!r.ok()) return r;
    }
    return Result<void>::Ok();
  }
  // T > 8 with other indexer shapes: legacy fused per-token score + 4-SG binary search.
  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_select_fast_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_scores_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, visible_mask_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_n_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_budget);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, T, 64u);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

Result<void> qsa_attention(const XeExecContext& exec,
                           const float* q_dev,
                           const float* gate_dev,
                           const uint16_t* k_cache_fp16_dev,
                           const uint16_t* v_cache_fp16_dev,
                           const uint8_t* visible_mask_scratch_dev,
                           float* attn_pregate_out_dev,
                           float* attn_gated_out_dev,
                           uint32_t pos0,
                           uint32_t T,
                           uint32_t num_q_heads,
                           uint32_t num_kv_heads,
                           uint32_t head_dim,
                           uint32_t kpool,
                           uint32_t indexer_budget) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_fp16_dev; (void)v_cache_fp16_dev;
  (void)visible_mask_scratch_dev; (void)attn_pregate_out_dev; (void)attn_gated_out_dev;
  (void)pos0; (void)T; (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)kpool;
  (void)indexer_budget;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const uint32_t use_mask = qsa_use_mask(pos0, T, kpool, indexer_budget);
  // Intermediate stages force auto_barrier = true (CODING_STANDARDS §2.3); only the final
  // kernel launch honors the caller's exec.auto_barrier.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  // GQA-8 Shared-KV Split-S Flash Decode for decode (T=1) AND small batched verify (T=2..8)!
  if (T >= 1u && T <= 8u && head_dim == 256u && num_kv_heads > 0u &&
      (num_q_heads % num_kv_heads) == 0u) {
    const uint32_t gqa_group = num_q_heads / num_kv_heads;
    const uint32_t q_chunks = (gqa_group + 7u) >> 3;
    const uint32_t base_wgs = T * num_kv_heads * q_chunks;
    const uint32_t max_blocks = (pos0 + T + 3u) >> 2;
    // 64 WGs (32 splits x 2 KV heads for M=1 -> 8 WGs/Xe-core x 8 KiB SLM = 100% HW thread
    // & SLM occupancy; 8 splits x 2 KV heads x 4 tokens = 64 WGs for M=4 verify!).
    const uint32_t target_wgs = 64u;
    uint32_t num_splits = (target_wgs + base_wgs - 1u) / base_wgs;
    if (num_splits < 1u) num_splits = 1u;
    if (num_splits > 32u) num_splits = 32u;
    if (max_blocks > 0u && num_splits > max_blocks) num_splits = max_blocks;

    const size_t total_slices =
        static_cast<size_t>(T) * static_cast<size_t>(num_q_heads) * static_cast<size_t>(num_splits);
    const size_t acc_floats = total_slices * 256u;
    const size_t need_bytes = (acc_floats + total_slices * 2u) * sizeof(float);
    auto sres = ensure_qsa_split_scratch(exec, need_bytes);
    if (!sres.ok()) return Result<void>::Err(sres.error(), sres.message());
    float* split_acc_dev = sres.value();
    float* split_ml_dev = split_acc_dev + acc_floats;

    {
      auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_split_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0;
      auto r = detail::set_arg(k, a++, q_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, k_cache_fp16_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, v_cache_fp16_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, visible_mask_scratch_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, split_acc_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, split_ml_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pos0);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, T);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_q_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_kv_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_splits);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, use_mask);
      if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, k, base_wgs * num_splits, 128u);
      if (!r.ok()) return r;
    }

    {
      auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_reduce_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0;
      auto r = detail::set_arg(k, a++, split_acc_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, split_ml_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, gate_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, attn_pregate_out_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, attn_gated_out_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, T);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_q_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_splits);
      if (!r.ok()) return r;
      return detail::launch_1d(exec, k, T * num_q_heads * 2u, 64u);
    }
  }

  // T > 8 prefill (T17): one 8-SG WG per (t, KV head, 8-head chunk) so the GQA heads share K/V
  // rows, with a 64-position-per-step mask scan. Byte-identical to the sg16 kernel below.
  if (head_dim == 256u && num_kv_heads > 0u && (num_q_heads % num_kv_heads) == 0u) {
    const uint32_t gqa_group = num_q_heads / num_kv_heads;
    const uint32_t q_chunks = (gqa_group + 7u) >> 3;
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_prefill_gqa_masked_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, q_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, visible_mask_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_pregate_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_gated_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_kv_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, head_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, use_mask);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, T * num_kv_heads * q_chunks, 128u);
  }

  // Other shapes: qsa_flash_decode_sg16_kernel launches T * num_q_heads subgroups
  // with ZERO SLM and ZERO barriers (8,192 subgroups at T=512, L2-shared KV)!
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_sg16_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_fp16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_fp16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, visible_mask_scratch_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_pregate_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_gated_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, use_mask);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * num_q_heads, 16u);
#endif
}

Result<void> qsa_sparse_attention(const XeExecContext& exec,
                                  const float* q_dev,
                                  const float* gate_dev,
                                  const uint16_t* k_cache_fp16_dev,
                                  const uint16_t* v_cache_fp16_dev,
                                  const float* idx_q_dev,
                                  const uint16_t* idx_k_pool_cache_fp16_dev,
                                  float* attn_pregate_out_dev,
                                  float* attn_gated_out_dev,
                                  float* idx_scores_scratch_dev,
                                  uint8_t* visible_mask_scratch_dev,
                                  uint32_t pos0,
                                  uint32_t T,
                                  uint32_t num_q_heads,
                                  uint32_t num_kv_heads,
                                  uint32_t head_dim,
                                  uint32_t indexer_n_heads,
                                  uint32_t indexer_head_dim,
                                  uint32_t kpool,
                                  uint32_t indexer_budget) {
#ifdef ARCJET_ENABLE_GPU
  if (t39_qsa_compact_enabled() && T > 8u && kpool > 0u && indexer_budget >= kpool &&
      visible_mask_scratch_dev != nullptr &&
      (reinterpret_cast<uintptr_t>(visible_mask_scratch_dev) & 3u) == 0u) {
    const uint32_t max_blocks = indexer_budget / kpool;
    const size_t compact_row_bytes = static_cast<size_t>(max_blocks + 1u) * sizeof(uint32_t);
    if ((pos0 + T) >= 4096u && static_cast<size_t>(pos0 + T) >= compact_row_bytes) {
      uint32_t* sel_blocks = reinterpret_cast<uint32_t*>(visible_mask_scratch_dev);
      uint32_t* sel_counts = sel_blocks + static_cast<size_t>(T) * max_blocks;
      return qsa_sparse_attention_compact(
          exec, q_dev, gate_dev, k_cache_fp16_dev, v_cache_fp16_dev, idx_q_dev,
          idx_k_pool_cache_fp16_dev, attn_pregate_out_dev, attn_gated_out_dev,
          idx_scores_scratch_dev, sel_blocks, sel_counts, pos0, T, num_q_heads, num_kv_heads,
          head_dim, indexer_n_heads, indexer_head_dim, kpool, indexer_budget);
    }
  }
#endif
  // All intermediate stages force auto_barrier = true (CODING_STANDARDS §2.3); only the final
  // kernel launch honors the caller's exec.auto_barrier.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  auto r = qsa_indexer_scores(internal_exec, idx_q_dev, idx_k_pool_cache_fp16_dev,
                              idx_scores_scratch_dev, pos0, T, indexer_n_heads, indexer_head_dim,
                              kpool, indexer_budget);
  if (!r.ok()) return r;
  r = qsa_indexer_select(internal_exec, idx_q_dev, idx_k_pool_cache_fp16_dev,
                         idx_scores_scratch_dev, visible_mask_scratch_dev, pos0, T,
                         indexer_n_heads, indexer_head_dim, kpool, indexer_budget);
  if (!r.ok()) return r;
  return qsa_attention(exec, q_dev, gate_dev, k_cache_fp16_dev, v_cache_fp16_dev,
                       visible_mask_scratch_dev, attn_pregate_out_dev, attn_gated_out_dev, pos0, T,
                       num_q_heads, num_kv_heads, head_dim, kpool, indexer_budget);
}

Result<void> qsa_prepare_qkv_q8g32(const XeExecContext& exec,
                                   const float* q_gate_raw_dev,
                                   const float* k_raw_dev,
                                   const float* v_raw_dev,
                                   const float* q_norm_dev,
                                   const float* k_norm_dev,
                                   float* q_out_dev,
                                   float* gate_out_dev,
                                   uint8_t* k_cache_q8g32_dev,
                                   uint8_t* v_cache_q8g32_dev,
                                   float* debug_q_normed_dev,
                                   float* debug_k_normed_dev,
                                   uint32_t pos0,
                                   uint32_t T,
                                   uint32_t num_q_heads,
                                   uint32_t num_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t rotary_dim,
                                   float rope_theta,
                                   float eps) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_gate_raw_dev; (void)k_raw_dev; (void)v_raw_dev; (void)q_norm_dev;
  (void)k_norm_dev; (void)q_out_dev; (void)gate_out_dev; (void)k_cache_q8g32_dev;
  (void)v_cache_q8g32_dev; (void)debug_q_normed_dev; (void)debug_k_normed_dev; (void)pos0;
  (void)T; (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)rotary_dim;
  (void)rope_theta; (void)eps;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if ((head_dim % 32u) != 0u || head_dim == 0u || head_dim > 256u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_prepare_qkv_q8g32 requires head_dim in {32..256} multiple of 32");
  }
  // v1.4 T49: honor ARCJET_KV_SMOOTH_FWHT=1 on the non-paged Q8g32 QKV prepare path too.
  if (kv_smooth_fwht_enabled()) {
    return qsa_prepare_qkv_q8g32_paged(exec, q_gate_raw_dev, k_raw_dev, v_raw_dev, q_norm_dev,
                                       k_norm_dev, q_out_dev, gate_out_dev, k_cache_q8g32_dev,
                                       v_cache_q8g32_dev, debug_q_normed_dev, debug_k_normed_dev,
                                       pos0, T, num_q_heads, num_kv_heads, head_dim, rotary_dim,
                                       rope_theta, eps, PagedKvDesc{}, /*use_fwht=*/true);
  }
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_prepare_qkv_q8g32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_gate_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_q8g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_q8g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_q_normed_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_k_normed_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * (num_q_heads + num_kv_heads), 64u);
#endif
}

Result<void> qsa_attention_q8g32(const XeExecContext& exec,
                                 const float* q_dev,
                                 const float* gate_dev,
                                 const uint8_t* k_cache_q8g32_dev,
                                 const uint8_t* v_cache_q8g32_dev,
                                 const uint8_t* visible_mask_scratch_dev,
                                 float* attn_pregate_out_dev,
                                 float* attn_gated_out_dev,
                                 uint32_t pos0,
                                 uint32_t T,
                                 uint32_t num_q_heads,
                                 uint32_t num_kv_heads,
                                 uint32_t head_dim,
                                 uint32_t kpool,
                                 uint32_t indexer_budget) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_q8g32_dev; (void)v_cache_q8g32_dev;
  (void)visible_mask_scratch_dev; (void)attn_pregate_out_dev; (void)attn_gated_out_dev;
  (void)pos0; (void)T; (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)kpool;
  (void)indexer_budget;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if ((head_dim % 32u) != 0u || head_dim == 0u || head_dim > 256u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_q8g32 requires head_dim in {32..256} multiple of 32");
  }
  const uint32_t use_mask = qsa_use_mask(pos0, T, kpool, indexer_budget);
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  if (T >= 1u && T <= 8u && head_dim == 256u && num_kv_heads > 0u &&
      (num_q_heads % num_kv_heads) == 0u) {
    const uint32_t gqa_group = num_q_heads / num_kv_heads;
    // v1.4 T49: M=2..5 shared-KV Q8g32 verify kernel (reads each K/V row ONCE for all M queries).
    if (qsa_verify_shared_kv_active(pos0, T) && T >= 2u && T <= 5u && gqa_group == 8u) {
      return qsa_attention_q8g32_paged(exec, q_dev, gate_dev, k_cache_q8g32_dev, v_cache_q8g32_dev,
                                       visible_mask_scratch_dev, attn_pregate_out_dev,
                                       attn_gated_out_dev, pos0, T, num_q_heads, num_kv_heads,
                                       head_dim, kpool, indexer_budget, PagedKvDesc{});
    }
    const uint32_t q_chunks = (gqa_group + 7u) >> 3;
    const uint32_t base_wgs = T * num_kv_heads * q_chunks;
    uint32_t num_splits = 0u;
    if (T == 1u) {
      // v15 ticket 15: adaptive decode splits (milestone buckets 4..32); empty splits are safe
      // because the split kernel writes (-FLT_MAX, 0) and the reduce kernel skips l <= 0.
      num_splits = qsa_decode_splits(pos0, T);
    } else {
      const uint32_t max_blocks = (pos0 + T + 3u) >> 2;
      const uint32_t target_wgs = 64u;
      num_splits = (target_wgs + base_wgs - 1u) / base_wgs;
      if (num_splits < 1u) num_splits = 1u;
      if (num_splits > 32u) num_splits = 32u;
      if (max_blocks > 0u && num_splits > max_blocks) num_splits = max_blocks;
    }

    const size_t total_slices =
        static_cast<size_t>(T) * static_cast<size_t>(num_q_heads) * static_cast<size_t>(num_splits);
    const size_t acc_floats = total_slices * 256u;
    const size_t need_bytes = (acc_floats + total_slices * 2u) * sizeof(float);
    auto sres = ensure_qsa_split_scratch(exec, need_bytes);
    if (!sres.ok()) return Result<void>::Err(sres.error(), sres.message());
    float* split_acc_dev = sres.value();
    float* split_ml_dev = split_acc_dev + acc_floats;

    {
      // v15 Ticket 21: optimized dequant-once-to-SMEM split kernel by default; legacy fallback
      // kernel behind ARCJET_QSA_Q8G32_SPLIT_FAST=0 for A/B.
      const char* split_kname = qsa_q8g32_split_fast_enabled()
                                    ? "qsa_flash_decode_gqa8_split_q8g32_kernel"
                                    : "qsa_flash_decode_gqa8_split_q8g32_legacy_kernel";
      auto kres = exec.modules->get_kernel(kModQsa, split_kname);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0;
      auto r = detail::set_arg(k, a++, q_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, k_cache_q8g32_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, v_cache_q8g32_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, visible_mask_scratch_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, split_acc_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, split_ml_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pos0);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, T);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_q_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_kv_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_splits);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, use_mask);
      if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, k, base_wgs * num_splits, 128u);
      if (!r.ok()) return r;
    }

    {
      auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_reduce_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0;
      auto r = detail::set_arg(k, a++, split_acc_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, split_ml_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, gate_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, attn_pregate_out_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, attn_gated_out_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, T);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_q_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_splits);
      if (!r.ok()) return r;
      return detail::launch_1d(exec, k, T * num_q_heads * 2u, 64u);
    }
  }

  if (head_dim == 256u && num_kv_heads > 0u && (num_q_heads % num_kv_heads) == 0u) {
    const uint32_t gqa_group = num_q_heads / num_kv_heads;
    const uint32_t q_chunks = (gqa_group + 7u) >> 3;
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_prefill_gqa_masked_q8g32_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, q_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_cache_q8g32_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_cache_q8g32_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, visible_mask_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_pregate_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_gated_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_kv_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, head_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, use_mask);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, T * num_kv_heads * q_chunks, 128u);
  }

  auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_sg16_q8g32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_q8g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_q8g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, visible_mask_scratch_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_pregate_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_gated_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, use_mask);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * num_q_heads, 16u);
#endif
}

Result<void> qsa_sparse_attention_q8g32(const XeExecContext& exec,
                                        const float* q_dev,
                                        const float* gate_dev,
                                        const uint8_t* k_cache_q8g32_dev,
                                        const uint8_t* v_cache_q8g32_dev,
                                        const float* idx_q_dev,
                                        const uint16_t* idx_k_pool_cache_fp16_dev,
                                        float* attn_pregate_out_dev,
                                        float* attn_gated_out_dev,
                                        float* idx_scores_scratch_dev,
                                        uint8_t* visible_mask_scratch_dev,
                                        uint32_t pos0,
                                        uint32_t T,
                                        uint32_t num_q_heads,
                                        uint32_t num_kv_heads,
                                        uint32_t head_dim,
                                        uint32_t indexer_n_heads,
                                        uint32_t indexer_head_dim,
                                        uint32_t kpool,
                                        uint32_t indexer_budget) {
#ifdef ARCJET_ENABLE_GPU
  if (t39_qsa_compact_enabled() && T > 8u && kpool > 0u && indexer_budget >= kpool &&
      visible_mask_scratch_dev != nullptr &&
      (reinterpret_cast<uintptr_t>(visible_mask_scratch_dev) & 3u) == 0u) {
    const uint32_t max_blocks = indexer_budget / kpool;
    const size_t compact_row_bytes = static_cast<size_t>(max_blocks + 1u) * sizeof(uint32_t);
    if ((pos0 + T) >= 4096u && static_cast<size_t>(pos0 + T) >= compact_row_bytes) {
      uint32_t* sel_blocks = reinterpret_cast<uint32_t*>(visible_mask_scratch_dev);
      uint32_t* sel_counts = sel_blocks + static_cast<size_t>(T) * max_blocks;
      return qsa_sparse_attention_compact_q8g32(
          exec, q_dev, gate_dev, k_cache_q8g32_dev, v_cache_q8g32_dev, idx_q_dev,
          idx_k_pool_cache_fp16_dev, attn_pregate_out_dev, attn_gated_out_dev,
          idx_scores_scratch_dev, sel_blocks, sel_counts, pos0, T, num_q_heads, num_kv_heads,
          head_dim, indexer_n_heads, indexer_head_dim, kpool, indexer_budget);
    }
  }
#endif
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  auto r = qsa_indexer_scores(internal_exec, idx_q_dev, idx_k_pool_cache_fp16_dev,
                              idx_scores_scratch_dev, pos0, T, indexer_n_heads, indexer_head_dim,
                              kpool, indexer_budget);
  if (!r.ok()) return r;
  r = qsa_indexer_select(internal_exec, idx_q_dev, idx_k_pool_cache_fp16_dev,
                         idx_scores_scratch_dev, visible_mask_scratch_dev, pos0, T,
                         indexer_n_heads, indexer_head_dim, kpool, indexer_budget);
  if (!r.ok()) return r;
  return qsa_attention_q8g32(exec, q_dev, gate_dev, k_cache_q8g32_dev, v_cache_q8g32_dev,
                             visible_mask_scratch_dev, attn_pregate_out_dev, attn_gated_out_dev,
                             pos0, T, num_q_heads, num_kv_heads, head_dim, kpool, indexer_budget);
}

Result<void> qsa_indexer_select_compact(const XeExecContext& exec,
                                        const float* idx_q_dev,
                                        const uint16_t* idx_k_pool_cache_fp16_dev,
                                        float* idx_scores_scratch_dev,
                                        uint32_t* selected_blocks_out_dev,
                                        uint32_t* selected_counts_out_dev,
                                        uint32_t pos0,
                                        uint32_t T,
                                        uint32_t indexer_n_heads,
                                        uint32_t indexer_head_dim,
                                        uint32_t kpool,
                                        uint32_t indexer_budget,
                                        const XeMutableU32Patcher* mut_pos0) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_q_dev; (void)idx_k_pool_cache_fp16_dev; (void)idx_scores_scratch_dev;
  (void)selected_blocks_out_dev; (void)selected_counts_out_dev; (void)pos0; (void)T;
  (void)indexer_n_heads; (void)indexer_head_dim; (void)kpool; (void)indexer_budget;
  (void)mut_pos0;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_select_compact: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (kpool == 0u || indexer_budget < kpool || selected_blocks_out_dev == nullptr ||
      selected_counts_out_dev == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_select_compact: invalid kpool/budget or null outputs");
  }
  const uint32_t use_compact = qsa_use_mask(pos0, T, kpool, indexer_budget);
  if (use_compact != 0u && idx_scores_scratch_dev == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_select_compact: null idx_scores_scratch_dev");
  }
  // CODING_STANDARDS §2.3: always force internal_exec.auto_barrier = true on intermediate stages.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  // If T > 8 with a non-(4,128) synthetic test shape, qsa_indexer_scores deferred scoring; compute
  // scores here via qsa_indexer_scores_kernel before running compact selection.
  if (use_compact != 0u && T > 8u &&
      !qsa_tiled_prefill_scores(indexer_n_heads, indexer_head_dim)) {
    if (idx_q_dev == nullptr || idx_k_pool_cache_fp16_dev == nullptr) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "qsa_indexer_select_compact: null idx_q/idx_k_pool for non-4x128");
    }
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_scores_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_scores_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_n_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_budget);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, T, 64u);
    if (!r.ok()) return r;
  }

  auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_select_compact_from_scores_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_scores_scratch_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, selected_blocks_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, selected_counts_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_budget);
  if (!r.ok()) return r;
  const bool reg_mut = (mut_pos0 != nullptr && mut_pos0->active());
  uint64_t cmd_id = 0ULL;
  if (reg_mut) {
    auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
  }
  r = detail::launch_1d(internal_exec, k, T, 256u);
  if (!r.ok()) return r;
  if (reg_mut) {
    return mut_pos0->register_u32(mut_pos0->user, cmd_id, 3u, mut_pos0->value_ptr);
  }
  return Result<void>::Ok();
#endif
}

Result<void> qsa_attention_compact(const XeExecContext& exec,
                                   const float* q_dev,
                                   const float* gate_dev,
                                   const uint16_t* k_cache_fp16_dev,
                                   const uint16_t* v_cache_fp16_dev,
                                   const uint32_t* selected_blocks_dev,
                                   const uint32_t* selected_counts_dev,
                                   float* attn_pregate_out_dev,
                                   float* attn_gated_out_dev,
                                   uint32_t pos0,
                                   uint32_t T,
                                   uint32_t num_q_heads,
                                   uint32_t num_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t kpool,
                                   uint32_t indexer_budget,
                                   const XeMutableU32Patcher* mut_pos0) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_fp16_dev; (void)v_cache_fp16_dev;
  (void)selected_blocks_dev; (void)selected_counts_dev; (void)attn_pregate_out_dev;
  (void)attn_gated_out_dev; (void)pos0; (void)T; (void)num_q_heads; (void)num_kv_heads;
  (void)head_dim; (void)kpool; (void)indexer_budget; (void)mut_pos0;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_compact: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (q_dev == nullptr || gate_dev == nullptr || k_cache_fp16_dev == nullptr ||
      v_cache_fp16_dev == nullptr || attn_gated_out_dev == nullptr || num_q_heads == 0u ||
      num_kv_heads == 0u || num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0u ||
      head_dim == 0u || head_dim > 256u || kpool == 0u || indexer_budget < kpool) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_compact: invalid shape or null buffer");
  }
  const uint32_t use_compact = qsa_use_mask(pos0, T, kpool, indexer_budget);
  if (use_compact != 0u && (selected_blocks_dev == nullptr || selected_counts_dev == nullptr)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_compact: null selected_blocks/selected_counts");
  }
  const uint32_t max_blocks = indexer_budget / kpool;

  if (head_dim == 256u && (num_q_heads % num_kv_heads) == 0u) {
    const uint32_t gqa_group = num_q_heads / num_kv_heads;
    if (qsa_fsa_enabled() && T >= 16u && gqa_group == 8u && kpool == 4u) {
      return qsa_attention_compact_paged(exec, q_dev, gate_dev, k_cache_fp16_dev, v_cache_fp16_dev,
                                         selected_blocks_dev, selected_counts_dev,
                                         attn_pregate_out_dev, attn_gated_out_dev, pos0, T,
                                         num_q_heads, num_kv_heads, head_dim, kpool,
                                         indexer_budget, PagedKvDesc{});
    }
    const uint32_t q_chunks = (gqa_group + 7u) >> 3;
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_prefill_gqa_compact_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, q_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_blocks_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_counts_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_pregate_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_gated_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_kv_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, head_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, max_blocks);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, use_compact);
    if (!r.ok()) return r;
    const bool reg_mut = (mut_pos0 != nullptr && mut_pos0->active());
    uint64_t cmd_id = 0ULL;
    if (reg_mut) {
      auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = detail::launch_1d(exec, k, T * num_kv_heads * q_chunks, 128u);
    if (!r.ok()) return r;
    if (reg_mut) {
      return mut_pos0->register_u32(mut_pos0->user, cmd_id, 8u, mut_pos0->value_ptr);
    }
    return Result<void>::Ok();
  }

  auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_compact_sg16_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_fp16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_fp16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, selected_blocks_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, selected_counts_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_pregate_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_gated_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, max_blocks);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, use_compact);
  if (!r.ok()) return r;
  const bool reg_mut = (mut_pos0 != nullptr && mut_pos0->active());
  uint64_t cmd_id = 0ULL;
  if (reg_mut) {
    auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
  }
  r = detail::launch_1d(exec, k, T * num_q_heads, 16u);
  if (!r.ok()) return r;
  if (reg_mut) {
    return mut_pos0->register_u32(mut_pos0->user, cmd_id, 8u, mut_pos0->value_ptr);
  }
  return Result<void>::Ok();
#endif
}

Result<void> qsa_attention_compact_q8g32(const XeExecContext& exec,
                                         const float* q_dev,
                                         const float* gate_dev,
                                         const uint8_t* k_cache_q8g32_dev,
                                         const uint8_t* v_cache_q8g32_dev,
                                         const uint32_t* selected_blocks_dev,
                                         const uint32_t* selected_counts_dev,
                                         float* attn_pregate_out_dev,
                                         float* attn_gated_out_dev,
                                         uint32_t pos0,
                                         uint32_t T,
                                         uint32_t num_q_heads,
                                         uint32_t num_kv_heads,
                                         uint32_t head_dim,
                                         uint32_t kpool,
                                         uint32_t indexer_budget,
                                         const XeMutableU32Patcher* mut_pos0) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_q8g32_dev; (void)v_cache_q8g32_dev;
  (void)selected_blocks_dev; (void)selected_counts_dev; (void)attn_pregate_out_dev;
  (void)attn_gated_out_dev; (void)pos0; (void)T; (void)num_q_heads; (void)num_kv_heads;
  (void)head_dim; (void)kpool; (void)indexer_budget; (void)mut_pos0;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_compact_q8g32: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if ((head_dim % 32u) != 0u || head_dim == 0u || head_dim > 256u) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_attention_compact_q8g32 requires head_dim in {32..256} multiple of 32");
  }
  if (q_dev == nullptr || gate_dev == nullptr || k_cache_q8g32_dev == nullptr ||
      v_cache_q8g32_dev == nullptr || attn_gated_out_dev == nullptr || num_q_heads == 0u ||
      num_kv_heads == 0u || num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0u ||
      kpool == 0u || indexer_budget < kpool) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_compact_q8g32: invalid shape or null buffer");
  }
  const uint32_t use_compact = qsa_use_mask(pos0, T, kpool, indexer_budget);
  if (use_compact != 0u && (selected_blocks_dev == nullptr || selected_counts_dev == nullptr)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_compact_q8g32: null selected_blocks/selected_counts");
  }
  const uint32_t max_blocks = indexer_budget / kpool;

  if (head_dim == 256u && (num_q_heads % num_kv_heads) == 0u) {
    const uint32_t gqa_group = num_q_heads / num_kv_heads;
    if (qsa_fsa_enabled() && T >= 16u && gqa_group == 8u && kpool == 4u) {
      return qsa_attention_compact_q8g32_paged(exec, q_dev, gate_dev, k_cache_q8g32_dev,
                                               v_cache_q8g32_dev, selected_blocks_dev,
                                               selected_counts_dev, attn_pregate_out_dev,
                                               attn_gated_out_dev, pos0, T, num_q_heads,
                                               num_kv_heads, head_dim, kpool, indexer_budget,
                                               PagedKvDesc{});
    }
    if (qsa_prefill_xmx_selected(exec.prompt_read, T, gqa_group, kpool,
                                 mut_pos0 != nullptr && mut_pos0->active())) {
      static const bool logged_once = [] {
        std::fprintf(stderr, "[arcjet] prompt attention: qsa_prefill_gqa8_xmx_q8g32_kernel\n");
        return true;
      }();
      (void)logged_once;
      auto kx = exec.modules->get_kernel(kModQsaPrefillXmx, "qsa_prefill_gqa8_xmx_q8g32_kernel");
      if (!kx.ok()) return Result<void>::Err(kx.error(), kx.message());
      ze_kernel_handle_t k = kx.value();
      uint32_t a = 0;
      auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, gate_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, k_cache_q8g32_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, v_cache_q8g32_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, selected_blocks_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, selected_counts_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, attn_pregate_out_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, attn_gated_out_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, max_blocks); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, use_compact); if (!r.ok()) return r;
      return detail::launch_1d(exec, k, T * num_kv_heads, 256u);
    }
    const uint32_t q_chunks = (gqa_group + 7u) >> 3;
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_prefill_gqa_compact_q8g32_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, q_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_cache_q8g32_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_cache_q8g32_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_blocks_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_counts_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_pregate_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_gated_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_kv_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, head_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, max_blocks);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, use_compact);
    if (!r.ok()) return r;
    const bool reg_mut = (mut_pos0 != nullptr && mut_pos0->active());
    uint64_t cmd_id = 0ULL;
    if (reg_mut) {
      auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = detail::launch_1d(exec, k, T * num_kv_heads * q_chunks, 128u);
    if (!r.ok()) return r;
    if (reg_mut) {
      return mut_pos0->register_u32(mut_pos0->user, cmd_id, 8u, mut_pos0->value_ptr);
    }
    return Result<void>::Ok();
  }

  auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_compact_sg16_q8g32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_q8g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_q8g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, selected_blocks_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, selected_counts_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_pregate_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_gated_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, max_blocks);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, use_compact);
  if (!r.ok()) return r;
  const bool reg_mut = (mut_pos0 != nullptr && mut_pos0->active());
  uint64_t cmd_id = 0ULL;
  if (reg_mut) {
    auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
  }
  r = detail::launch_1d(exec, k, T * num_q_heads, 16u);
  if (!r.ok()) return r;
  if (reg_mut) {
    return mut_pos0->register_u32(mut_pos0->user, cmd_id, 8u, mut_pos0->value_ptr);
  }
  return Result<void>::Ok();
#endif
}

Result<void> qsa_sparse_attention_compact(const XeExecContext& exec,
                                          const float* q_dev,
                                          const float* gate_dev,
                                          const uint16_t* k_cache_fp16_dev,
                                          const uint16_t* v_cache_fp16_dev,
                                          const float* idx_q_dev,
                                          const uint16_t* idx_k_pool_cache_fp16_dev,
                                          float* attn_pregate_out_dev,
                                          float* attn_gated_out_dev,
                                          float* idx_scores_scratch_dev,
                                          uint32_t* selected_blocks_scratch_dev,
                                          uint32_t* selected_counts_scratch_dev,
                                          uint32_t pos0,
                                          uint32_t T,
                                          uint32_t num_q_heads,
                                          uint32_t num_kv_heads,
                                          uint32_t head_dim,
                                          uint32_t indexer_n_heads,
                                          uint32_t indexer_head_dim,
                                          uint32_t kpool,
                                          uint32_t indexer_budget,
                                          const XeMutableU32Patcher* mut_pos0) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_fp16_dev; (void)v_cache_fp16_dev;
  (void)idx_q_dev; (void)idx_k_pool_cache_fp16_dev; (void)attn_pregate_out_dev;
  (void)attn_gated_out_dev; (void)idx_scores_scratch_dev; (void)selected_blocks_scratch_dev;
  (void)selected_counts_scratch_dev; (void)pos0; (void)T; (void)num_q_heads; (void)num_kv_heads;
  (void)head_dim; (void)indexer_n_heads; (void)indexer_head_dim; (void)kpool; (void)indexer_budget;
  (void)mut_pos0;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (T == 0u) return Result<void>::Ok();
  if (kpool == 0u || indexer_budget < kpool) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_sparse_attention_compact: invalid kpool/budget");
  }
  if (qsa_use_mask(pos0, T, kpool, indexer_budget) != 0u) {
    XeExecContext internal_exec = exec;
    internal_exec.auto_barrier = true;
    auto r = qsa_indexer_scores(internal_exec, idx_q_dev, idx_k_pool_cache_fp16_dev,
                                idx_scores_scratch_dev, pos0, T, indexer_n_heads,
                                indexer_head_dim, kpool, indexer_budget, mut_pos0);
    if (!r.ok()) return r;
    r = qsa_indexer_select_compact(internal_exec, idx_q_dev, idx_k_pool_cache_fp16_dev,
                                   idx_scores_scratch_dev, selected_blocks_scratch_dev,
                                   selected_counts_scratch_dev, pos0, T, indexer_n_heads,
                                   indexer_head_dim, kpool, indexer_budget, mut_pos0);
    if (!r.ok()) return r;
  }
  return qsa_attention_compact(exec, q_dev, gate_dev, k_cache_fp16_dev, v_cache_fp16_dev,
                               selected_blocks_scratch_dev, selected_counts_scratch_dev,
                               attn_pregate_out_dev, attn_gated_out_dev, pos0, T, num_q_heads,
                               num_kv_heads, head_dim, kpool, indexer_budget, mut_pos0);
#endif
}

Result<void> qsa_sparse_attention_compact_q8g32(const XeExecContext& exec,
                                                const float* q_dev,
                                                const float* gate_dev,
                                                const uint8_t* k_cache_q8g32_dev,
                                                const uint8_t* v_cache_q8g32_dev,
                                                const float* idx_q_dev,
                                                const uint16_t* idx_k_pool_cache_fp16_dev,
                                                float* attn_pregate_out_dev,
                                                float* attn_gated_out_dev,
                                                float* idx_scores_scratch_dev,
                                                uint32_t* selected_blocks_scratch_dev,
                                                uint32_t* selected_counts_scratch_dev,
                                                uint32_t pos0,
                                                uint32_t T,
                                                uint32_t num_q_heads,
                                                uint32_t num_kv_heads,
                                                uint32_t head_dim,
                                                uint32_t indexer_n_heads,
                                                uint32_t indexer_head_dim,
                                                uint32_t kpool,
                                                uint32_t indexer_budget,
                                                const XeMutableU32Patcher* mut_pos0) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_q8g32_dev; (void)v_cache_q8g32_dev;
  (void)idx_q_dev; (void)idx_k_pool_cache_fp16_dev; (void)attn_pregate_out_dev;
  (void)attn_gated_out_dev; (void)idx_scores_scratch_dev; (void)selected_blocks_scratch_dev;
  (void)selected_counts_scratch_dev; (void)pos0; (void)T; (void)num_q_heads; (void)num_kv_heads;
  (void)head_dim; (void)indexer_n_heads; (void)indexer_head_dim; (void)kpool; (void)indexer_budget;
  (void)mut_pos0;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (T == 0u) return Result<void>::Ok();
  if (kpool == 0u || indexer_budget < kpool) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_sparse_attention_compact_q8g32: invalid kpool/budget");
  }
  if (qsa_use_mask(pos0, T, kpool, indexer_budget) != 0u) {
    XeExecContext internal_exec = exec;
    internal_exec.auto_barrier = true;
    auto r = qsa_indexer_scores(internal_exec, idx_q_dev, idx_k_pool_cache_fp16_dev,
                                idx_scores_scratch_dev, pos0, T, indexer_n_heads,
                                indexer_head_dim, kpool, indexer_budget, mut_pos0);
    if (!r.ok()) return r;
    r = qsa_indexer_select_compact(internal_exec, idx_q_dev, idx_k_pool_cache_fp16_dev,
                                   idx_scores_scratch_dev, selected_blocks_scratch_dev,
                                   selected_counts_scratch_dev, pos0, T, indexer_n_heads,
                                   indexer_head_dim, kpool, indexer_budget, mut_pos0);
    if (!r.ok()) return r;
  }
  return qsa_attention_compact_q8g32(exec, q_dev, gate_dev, k_cache_q8g32_dev, v_cache_q8g32_dev,
                                     selected_blocks_scratch_dev, selected_counts_scratch_dev,
                                     attn_pregate_out_dev, attn_gated_out_dev, pos0, T,
                                     num_q_heads, num_kv_heads, head_dim, kpool, indexer_budget,
                                     mut_pos0);
#endif
}

Result<void> moe_router_topk_softmax(const XeExecContext& exec,
                                     const float* router_logits_dev,
                                     uint32_t* expert_ids_out_dev,
                                     float* expert_weights_out_dev,
                                     uint32_t T,
                                     uint32_t num_experts,
                                     uint32_t top_k,
                                     const RouterTailConfig& tail_cfg) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)router_logits_dev; (void)expert_ids_out_dev; (void)expert_weights_out_dev;
  (void)T; (void)num_experts; (void)top_k; (void)tail_cfg;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  auto kres = exec.modules->get_kernel(kModHcNorm, "moe_router_topk_softmax_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, router_logits_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, expert_ids_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, expert_weights_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_experts);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, top_k);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tail_cfg.expert_nu);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tail_cfg.rho_out);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tail_cfg.eps2_tail);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T, 64u);
#endif
}

Result<void> moe_router_topk_softmax(const XeExecContext& exec,
                                     const float* router_logits_dev,
                                     uint32_t* expert_ids_out_dev,
                                     float* expert_weights_out_dev,
                                     uint32_t T,
                                     uint32_t num_experts,
                                     uint32_t top_k) {
  return moe_router_topk_softmax(exec, router_logits_dev, expert_ids_out_dev,
                                 expert_weights_out_dev, T, num_experts, top_k,
                                 router_tail_config_from_env());
}

Result<void> swiglu_mul(const XeExecContext& exec,
                        const float* gate_dev,
                        const float* up_dev,
                        float* out_dev,
                        uint32_t count) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)gate_dev; (void)up_dev; (void)out_dev; (void)count;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if ((count & 3u) == 0u) {
    auto kres = exec.modules->get_kernel(kModHcNorm, "swiglu_mul_f4_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t count4 = count >> 2;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, gate_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, up_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, count4);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, (count4 + 63u) / 64u, 64u);
  }
  auto kres = exec.modules->get_kernel(kModHcNorm, "swiglu_mul_scalar_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, gate_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, up_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, count);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (count + 63u) / 64u, 64u);
#endif
}

Result<void> weighted_accum(const XeExecContext& exec,
                            const float* exp_out_dev,
                            const float* expert_weights_dev,
                            uint32_t slot_idx,
                            float* y_inout_dev,
                            uint32_t dim) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)exp_out_dev; (void)expert_weights_dev; (void)slot_idx; (void)y_inout_dev;
  (void)dim;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if ((dim & 3u) == 0u) {
    auto kres = exec.modules->get_kernel(kModHcNorm, "weighted_accum_f4_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t dim4 = dim >> 2;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, exp_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, expert_weights_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, slot_idx);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, y_inout_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, dim4);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, (dim4 + 63u) / 64u, 64u);
  }
  auto kres = exec.modules->get_kernel(kModHcNorm, "weighted_accum_scalar_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, exp_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, expert_weights_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, slot_idx);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, y_inout_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, dim);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (dim + 63u) / 64u, 64u);
#endif
}

Result<void> shared_expert_gate_add(const XeExecContext& exec,
                                    const float* x_dev,
                                    const float* w_sh_gate_scalar_dev,
                                    const float* sh_out_dev,
                                    float* y_inout_dev,
                                    uint32_t T,
                                    uint32_t hidden_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_dev; (void)w_sh_gate_scalar_dev; (void)sh_out_dev; (void)y_inout_dev;
  (void)T; (void)hidden_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if ((hidden_size & 3u) == 0u) {
    auto kres = exec.modules->get_kernel(kModHcNorm, "shared_expert_gate_add_f4_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t dim4 = hidden_size >> 2;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, x_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w_sh_gate_scalar_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, sh_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, y_inout_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, dim4);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, T, 128u);
  }
  auto kres = exec.modules->get_kernel(kModHcNorm, "shared_expert_gate_add_scalar_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_sh_gate_scalar_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, sh_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, y_inout_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T, 64u);
#endif
}

Result<void> zero_buffer(const XeExecContext& exec, void* dst_dev, uint64_t byte_size) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)dst_dev; (void)byte_size;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!dst_dev || byte_size == 0) return Result<void>::Ok();
  if ((byte_size & 15ULL) == 0ULL) {
    auto kres = exec.modules->get_kernel(kModHcNorm, "zero_buffer_u4_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t count_u4 = static_cast<uint32_t>(byte_size >> 4);
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, dst_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, count_u4);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, (count_u4 + 63u) / 64u, 64u);
  }
  auto kres = exec.modules->get_kernel(kModHcNorm, "zero_buffer_u32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t count_u32 = static_cast<uint32_t>((byte_size + 3ULL) / 4ULL);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, dst_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, count_u32);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (count_u32 + 63u) / 64u, 64u);
#endif
}

bool deltanet_recurrent_pingpong_supported(uint32_t T,
                                           uint32_t head_k_dim,
                                           uint32_t head_v_dim) noexcept {
  // Same eligibility as the float4 branch of deltanet_recurrent (T >= 32 uses the chunkwise WY
  // kernel, which has no out-of-place variant).
  if (T == 0u || T >= 32u) return false;
  return (head_k_dim <= 128u) && ((head_v_dim & 63u) == 0u) && (head_v_dim > 0u);
}

bool deltanet_tape_supported(uint32_t T, uint32_t head_k_dim, uint32_t head_v_dim) noexcept {
  // The rewind kernel keeps `T` delta rows in registers and `T` k rows in SLM (head_k_dim <= 128).
  if (T == 0u || T > kDeltaNetTapeMaxRows) return false;
  return deltanet_recurrent_pingpong_supported(T, head_k_dim, head_v_dim);
}

Result<void> deltanet_recurrent_pingpong(const XeExecContext& exec,
                                         const float* q_dev,
                                         const float* k_dev,
                                         const float* v_dev,
                                         const float* g_d_dev,
                                         const float* beta_dev,
                                         float* state_a_dev,
                                         float* state_b_dev,
                                         uint32_t swap,
                                         float* out_dev,
                                         uint32_t T,
                                         uint32_t num_k_heads,
                                         uint32_t head_k_dim,
                                         uint32_t num_v_heads,
                                         uint32_t head_v_dim,
                                         float* tape_delta_dev,
                                         float* tape_decay_dev,
                                         uint32_t tape_rows) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)k_dev; (void)v_dev; (void)g_d_dev; (void)beta_dev;
  (void)state_a_dev; (void)state_b_dev; (void)swap; (void)out_dev; (void)T; (void)num_k_heads;
  (void)head_k_dim; (void)num_v_heads; (void)head_v_dim; (void)tape_delta_dev;
  (void)tape_decay_dev; (void)tape_rows;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!deltanet_recurrent_pingpong_supported(T, head_k_dim, head_v_dim)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "deltanet_recurrent_pingpong: shape not supported");
  }
  const bool want_tape = (tape_delta_dev != nullptr) || (tape_decay_dev != nullptr);
  if (want_tape) {
    if (tape_delta_dev == nullptr || tape_decay_dev == nullptr) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "deltanet_recurrent_pingpong: tape needs both delta and decay");
    }
    if (T > tape_rows || tape_rows > kDeltaNetTapeMaxRows) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "deltanet_recurrent_pingpong: tape_rows out of range for T");
    }
  }
  const bool use_v2 = deltanet_t13_v2_enabled();
  const char* kname = use_v2 ? "deltanet_recurrent_pingpong_f4_v2_kernel"
                             : "deltanet_recurrent_pingpong_f4_kernel";
  auto kres = exec.modules->get_kernel(kModDeltaNetTape, kname);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t hv4 = head_v_dim >> 2;
  const uint64_t wgs_u64 = static_cast<uint64_t>(num_v_heads) * static_cast<uint64_t>(hv4 >> 4);
  if (wgs_u64 == 0ULL || wgs_u64 > static_cast<uint64_t>(UINT32_MAX)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_recurrent_pingpong: launch grid overflow");
  }
  const uint32_t wgs = static_cast<uint32_t>(wgs_u64);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, g_d_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_a_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_b_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, swap);  // kernel arg 7 (mutable in the pre-recorded verify graph)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);  // kernel arg 9
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_k_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_k_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_v_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hv4);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_delta_dev);  // kernel arg 14 (null = no tape)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_decay_dev);  // kernel arg 15
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, wgs, use_v2 ? 64u : 16u);
#endif
}

Result<void> deltanet_tape_rewind(const XeExecContext& exec,
                                  const float* k_dev,
                                  const float* tape_delta_dev,
                                  const float* tape_decay_dev,
                                  float* state_a_dev,
                                  float* state_b_dev,
                                  uint32_t swap,
                                  uint32_t T,
                                  uint32_t num_k_heads,
                                  uint32_t head_k_dim,
                                  uint32_t num_v_heads,
                                  uint32_t head_v_dim) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)k_dev; (void)tape_delta_dev; (void)tape_decay_dev; (void)state_a_dev;
  (void)state_b_dev; (void)swap; (void)T; (void)num_k_heads; (void)head_k_dim;
  (void)num_v_heads; (void)head_v_dim;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!deltanet_tape_supported(T, head_k_dim, head_v_dim)) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "deltanet_tape_rewind: shape not supported");
  }
  if (tape_delta_dev == nullptr || tape_decay_dev == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "deltanet_tape_rewind: null tape");
  }
  auto kres = exec.modules->get_kernel(kModDeltaNetTape, "deltanet_tape_rewind_f4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t hv4 = head_v_dim >> 2;
  const uint64_t wgs_u64 = static_cast<uint64_t>(num_v_heads) * static_cast<uint64_t>(hv4 >> 4);
  if (wgs_u64 == 0ULL || wgs_u64 > static_cast<uint64_t>(UINT32_MAX)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_tape_rewind: launch grid overflow");
  }
  const uint32_t wgs = static_cast<uint32_t>(wgs_u64);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, k_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_delta_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_decay_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_a_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_b_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, swap);  // kernel arg 5 (mutable in the pre-recorded rollback graph)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);  // kernel arg 6 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_k_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_k_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_v_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hv4);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, wgs, 16u);
#endif
}

Result<void> conv1d_ring_rewind(const XeExecContext& exec,
                                const float* x_dev,
                                uint32_t x_stride,
                                const float* snapshot_dev,
                                float* ring_dev,
                                uint32_t conv_pos,
                                uint32_t hist_len,
                                uint32_t commit_n,
                                uint32_t channels) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_dev; (void)x_stride; (void)snapshot_dev; (void)ring_dev; (void)conv_pos;
  (void)hist_len; (void)commit_n; (void)channels;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (hist_len == 0u || commit_n == 0u || channels == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "conv1d_ring_rewind: empty argument");
  }
  auto kres = exec.modules->get_kernel(kModDeltaNetTape, "conv1d_ring_rewind_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_stride);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, snapshot_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, ring_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, conv_pos);  // kernel arg 4 (mutable in the pre-recorded rollback graph)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hist_len);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, commit_n);  // kernel arg 6 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, channels);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (channels + 63u) / 64u, 64u);
#endif
}

bool deltanet_tree_wy_supported(uint32_t B, uint32_t head_k_dim, uint32_t head_v_dim) noexcept {
  if (B == 0u || B > kDeltaNetTapeMaxRows) return false;
  return (head_k_dim > 0u) && (head_k_dim <= 128u) && ((head_v_dim & 63u) == 0u) &&
         (head_v_dim > 0u);
}

Result<void> deltanet_tree_wy(const XeExecContext& exec,
                              const float* q_dev,
                              const float* k_dev,
                              const float* v_dev,
                              const float* g_d_dev,
                              const float* beta_dev,
                              const float* state_a_dev,
                              const float* state_b_dev,
                              uint32_t swap,
                              float* out_dev,
                              uint32_t B,
                              uint32_t num_k_heads,
                              uint32_t head_k_dim,
                              uint32_t num_v_heads,
                              uint32_t head_v_dim,
                              float* tape_delta_dev,
                              float* tape_decay_dev,
                              const TreeTopologyPacked& topo) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)k_dev; (void)v_dev; (void)g_d_dev; (void)beta_dev;
  (void)state_a_dev; (void)state_b_dev; (void)swap; (void)out_dev; (void)B; (void)num_k_heads;
  (void)head_k_dim; (void)num_v_heads; (void)head_v_dim; (void)tape_delta_dev;
  (void)tape_decay_dev; (void)topo;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!deltanet_tree_wy_supported(B, head_k_dim, head_v_dim) || num_k_heads == 0u ||
      num_v_heads == 0u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "deltanet_tree_wy: shape not supported");
  }
  if ((tape_delta_dev == nullptr) != (tape_decay_dev == nullptr)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_tree_wy: tape needs both delta and decay or neither");
  }
  auto kres = exec.modules->get_kernel(kModDeltaNetTape, "deltanet_tree_wy_f4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t hv4 = head_v_dim >> 2;
  const uint64_t wgs_u64 = static_cast<uint64_t>(num_v_heads) * static_cast<uint64_t>(hv4 >> 4);
  if (wgs_u64 == 0ULL || wgs_u64 > static_cast<uint64_t>(UINT32_MAX)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_tree_wy: launch grid overflow");
  }
  const uint32_t wgs = static_cast<uint32_t>(wgs_u64);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, g_d_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_a_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_b_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, swap);  // arg 7 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, B);  // arg 9
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_k_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_k_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_v_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hv4);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_delta_dev);  // arg 14
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_decay_dev);  // arg 15
  if (!r.ok()) return r;
  for (uint32_t i = 0u; i < 8u; ++i) {
    r = detail::set_arg(k, a++, topo.anc_packed[i]);  // args 16..23 (mutable)
    if (!r.ok()) return r;
  }
  r = detail::set_arg(k, a++, topo.parent_lo);  // arg 24 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, topo.parent_hi);  // arg 25 (mutable)
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, wgs, 64u);
#endif
}

Result<void> deltanet_tape_tree_commit(const XeExecContext& exec,
                                       const float* k_dev,
                                       const float* tape_delta_dev,
                                       const float* tape_decay_dev,
                                       float* state_a_dev,
                                       float* state_b_dev,
                                       uint32_t swap,
                                       uint32_t path_lo,
                                       uint32_t path_hi,
                                       uint32_t commit_n,
                                       uint32_t num_k_heads,
                                       uint32_t head_k_dim,
                                       uint32_t num_v_heads,
                                       uint32_t head_v_dim) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)k_dev; (void)tape_delta_dev; (void)tape_decay_dev; (void)state_a_dev;
  (void)state_b_dev; (void)swap; (void)path_lo; (void)path_hi; (void)commit_n; (void)num_k_heads;
  (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!deltanet_tree_wy_supported(commit_n, head_k_dim, head_v_dim) || num_k_heads == 0u ||
      num_v_heads == 0u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "deltanet_tape_tree_commit: shape not supported");
  }
  if (tape_delta_dev == nullptr || tape_decay_dev == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_tape_tree_commit: null tape");
  }
  auto kres = exec.modules->get_kernel(kModDeltaNetTape, "deltanet_tape_tree_commit_f4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t hv4 = head_v_dim >> 2;
  const uint64_t wgs_u64 = static_cast<uint64_t>(num_v_heads) * static_cast<uint64_t>(hv4 >> 4);
  if (wgs_u64 == 0ULL || wgs_u64 > static_cast<uint64_t>(UINT32_MAX)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_tape_tree_commit: launch grid overflow");
  }
  const uint32_t wgs = static_cast<uint32_t>(wgs_u64);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, k_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_delta_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_decay_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_a_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_b_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, swap);  // arg 5 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, path_lo);  // arg 6 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, path_hi);  // arg 7 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, commit_n);  // arg 8 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_k_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_k_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_v_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hv4);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, wgs, 16u);
#endif
}

Result<void> conv1d_ring_tree_commit(const XeExecContext& exec,
                                     const float* x_dev,
                                     uint32_t x_stride,
                                     float* ring_dev,
                                     uint32_t conv_pos,
                                     uint32_t hist_len,
                                     uint32_t path_lo,
                                     uint32_t path_hi,
                                     uint32_t commit_n,
                                     uint32_t channels) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_dev; (void)x_stride; (void)ring_dev; (void)conv_pos; (void)hist_len;
  (void)path_lo; (void)path_hi; (void)commit_n; (void)channels;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (hist_len == 0u || commit_n == 0u || commit_n > kDeltaNetTapeMaxRows || channels == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "conv1d_ring_tree_commit: invalid argument");
  }
  auto kres = exec.modules->get_kernel(kModDeltaNetTape, "conv1d_ring_tree_commit_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_stride);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, ring_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, conv_pos);  // arg 3 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hist_len);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, path_lo);  // arg 5 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, path_hi);  // arg 6 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, commit_n);  // arg 7 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, channels);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (channels + 63u) / 64u, 64u);
#endif
}

Result<void> causal_conv1d_silu_tree(const XeExecContext& exec,
                                     const float* x_dev,
                                     uint32_t x_stride,
                                     const float* w_conv_dev,
                                     float* raw_out_dev,
                                     float* silu_out_dev,
                                     const float* conv_state_dev,
                                     uint32_t conv_pos,
                                     uint32_t B,
                                     uint32_t channels,
                                     uint32_t parent_lo,
                                     uint32_t parent_hi) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_dev; (void)x_stride; (void)w_conv_dev; (void)raw_out_dev; (void)silu_out_dev;
  (void)conv_state_dev; (void)conv_pos; (void)B; (void)channels; (void)parent_lo; (void)parent_hi;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (B == 0u || B > kDeltaNetTapeMaxRows || channels == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "causal_conv1d_silu_tree: invalid B or channels");
  }
  auto kres = exec.modules->get_kernel(kModDeltaNet, "causal_conv1d_silu_tree_k4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, x_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_stride);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_conv_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, raw_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, silu_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, conv_state_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, conv_pos);  // arg 6 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, B);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, channels);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, parent_lo);  // arg 9 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, parent_hi);  // arg 10 (mutable)
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (channels + 63u) / 64u, 64u);
#endif
}

Result<void> engram_dilated_conv_add_tree(const XeExecContext& exec,
                                          float* res_hc_dev,
                                          const float* value_dev,
                                          const float* gate_scalars_dev,
                                          const float* normed_dev,
                                          const float* w_conv_dev,
                                          const float* conv_state_dev,
                                          float* debug_conv_out_dev,
                                          uint32_t conv_pos,
                                          uint32_t B,
                                          uint32_t hc_count,
                                          uint32_t hidden_size,
                                          uint32_t parent_lo,
                                          uint32_t parent_hi) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)res_hc_dev; (void)value_dev; (void)gate_scalars_dev; (void)normed_dev;
  (void)w_conv_dev; (void)conv_state_dev; (void)debug_conv_out_dev; (void)conv_pos; (void)B;
  (void)hc_count; (void)hidden_size; (void)parent_lo; (void)parent_hi;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const uint32_t flat_dim = hc_count * hidden_size;
  if (B == 0u || B > kDeltaNetTapeMaxRows || flat_dim == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "engram_dilated_conv_add_tree: invalid B or dims");
  }
  auto kres = exec.modules->get_kernel(kModEngram, "engram_dilated_conv_add_tree_k4d3_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, res_hc_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, value_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_scalars_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, normed_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_conv_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, conv_state_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_conv_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, conv_pos);  // arg 7 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, B);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, parent_lo);  // arg 11 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, parent_hi);  // arg 12 (mutable)
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (flat_dim + 63u) / 64u, 64u);
#endif
}

Result<void> deltanet_prefill_fused(const XeExecContext& exec, const DeltaNetPrefillArgs& args) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  (void)args;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_prefill_fused: null module cache");
  }
  if (args.T == 0u) return Result<void>::Ok();
  if (args.num_k_heads == 0u || args.num_v_heads == 0u || args.head_k_dim == 0u ||
      args.head_v_dim == 0u || (args.num_v_heads % args.num_k_heads) != 0u ||
      args.kernel_size < 2u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_prefill_fused: invalid head dims or kernel_size");
  }
  const uint32_t k_dim = args.num_k_heads * args.head_k_dim;
  const uint32_t v_dim = args.num_v_heads * args.head_v_dim;
  const uint32_t conv_channels = 2u * k_dim + v_dim;
  if (args.qkv_stride < conv_channels ||
      static_cast<uint64_t>(args.ba_stride) <
          static_cast<uint64_t>(args.beta_offset) + args.num_v_heads ||
      static_cast<uint64_t>(args.ba_stride) <
          static_cast<uint64_t>(args.alpha_offset) + args.num_v_heads ||
      static_cast<uint64_t>(args.z_stride) < static_cast<uint64_t>(args.z_offset) + v_dim) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_prefill_fused: row stride smaller than slice width");
  }
  if (!args.qkv_dev || !args.w_conv_dev || !args.conv_state_dev || !args.beta_alpha_dev ||
      !args.dt_bias_dev || !args.ssm_a_dev || !args.ssm_state_dev || !args.ssm_norm_dev ||
      !args.z_dev || !args.out_dev || !args.g_d_scratch_dev || !args.beta_scratch_dev ||
      !args.q_scratch_dev || !args.k_scratch_dev || !args.v_scratch_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_prefill_fused: null required device pointer");
  }

  const auto aligned16 = [](const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
  };
  const bool can_fuse = t39_dn_fused_enabled() && t08_dn_prefill_enabled() &&
                        !dn_force_recurrent() && args.kernel_size == 4u &&
                        args.head_k_dim == 128u && args.head_v_dim == 128u &&
                        (args.qkv_stride & 3u) == 0u && aligned16(args.qkv_dev) &&
                        aligned16(args.conv_state_dev) && aligned16(args.q_scratch_dev) &&
                        aligned16(args.k_scratch_dev) && aligned16(args.v_scratch_dev) &&
                        (args.debug_conv_raw_dev == nullptr || aligned16(args.debug_conv_raw_dev));

  XeExecContext no_barrier_exec = exec;
  no_barrier_exec.auto_barrier = false;
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  if (can_fuse) {
    if (!exec.ctx || !exec.ctx->context() || !exec.ctx->device()) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "deltanet_prefill_fused: null ZeContext in XeExecContext");
    }
    auto kres =
        exec.modules->get_kernel(kModDeltaNetChunk, "deltanet_conv_split_l2_prefill_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k_conv = kres.value();

    // Concurrent stage 1a: gate preparation (writes g_d_scratch_dev, beta_scratch_dev).
    auto r = deltanet_prep_gates(no_barrier_exec, args.beta_alpha_dev, args.dt_bias_dev,
                                 args.ssm_a_dev, args.g_d_scratch_dev, args.beta_scratch_dev,
                                 args.debug_softplus_dev, args.T, args.num_v_heads,
                                 args.beta_offset, args.alpha_offset, args.ba_stride);
    if (!r.ok()) return r;

    // Concurrent stage 1b (barriered on exit): fused causal conv1d(k=4) + SiLU + split + L2 norm.
    const uint32_t x_stride4 = args.qkv_stride >> 2;
    const uint32_t num_slices = 2u * args.num_k_heads + args.num_v_heads;
    const uint32_t num_tb = (args.T + 31u) / 32u;
    const uint32_t conv_wgs = (num_slices * num_tb + 7u) / 8u;
    uint32_t a = 0;
    r = detail::set_arg(k_conv, a++, args.qkv_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k_conv, a++, x_stride4);
    if (!r.ok()) return r;
    r = detail::set_arg(k_conv, a++, args.w_conv_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k_conv, a++, args.debug_conv_raw_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k_conv, a++, args.conv_state_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k_conv, a++, args.conv_pos);
    if (!r.ok()) return r;
    r = detail::set_arg(k_conv, a++, args.q_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k_conv, a++, args.k_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k_conv, a++, args.v_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k_conv, a++, args.T);
    if (!r.ok()) return r;
    r = detail::set_arg(k_conv, a++, args.num_k_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k_conv, a++, args.num_v_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k_conv, a++, args.eps);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k_conv, conv_wgs, 128u);
    if (!r.ok()) return r;

    // Stage 2: C=16 chunkwise prep + register-resident state recurrence with fused gated RMSNorm.
    DnNormEpilogue norm_ep{};
    norm_ep.norm_w = args.ssm_norm_dev;
    norm_ep.z = args.z_dev;
    norm_ep.z_offset = args.z_offset;
    norm_ep.z_stride = args.z_stride;
    norm_ep.eps = args.eps;
    norm_ep.use_sigmoid_gate = args.use_sigmoid_gate;
    norm_ep.norm_untied = args.ssm_norm_untied;
    return launch_dn_chunkwise(exec, args.q_scratch_dev, args.k_scratch_dev, args.v_scratch_dev,
                               args.g_d_scratch_dev, args.beta_scratch_dev, args.ssm_state_dev,
                               args.out_dev, args.T, args.num_k_heads, args.num_v_heads, norm_ep);
  }

  // Fallback 5-stage unfused chain (ARCJET_T39_DN_FUSED=0, ARCJET_DN_FORCE_RECURRENT=1, or non-128/k4).
  if (!args.conv_silu_scratch_dev) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "deltanet_prefill_fused: conv_silu_scratch_dev required on unfused fallback path");
  }
  float* o_buf = args.o_scratch_dev ? args.o_scratch_dev : args.out_dev;
  auto r = deltanet_prep_gates(no_barrier_exec, args.beta_alpha_dev, args.dt_bias_dev,
                               args.ssm_a_dev, args.g_d_scratch_dev, args.beta_scratch_dev,
                               args.debug_softplus_dev, args.T, args.num_v_heads,
                               args.beta_offset, args.alpha_offset, args.ba_stride);
  if (!r.ok()) return r;
  r = causal_conv1d_silu(internal_exec, args.qkv_dev, args.qkv_stride, args.w_conv_dev,
                         args.debug_conv_raw_dev, args.conv_silu_scratch_dev, args.conv_state_dev,
                         args.conv_pos, args.T, conv_channels, args.kernel_size);
  if (!r.ok()) return r;
  r = deltanet_split_l2_norm(internal_exec, args.conv_silu_scratch_dev, args.q_scratch_dev,
                             args.k_scratch_dev, args.v_scratch_dev, args.T, args.num_k_heads,
                             args.head_k_dim, args.num_v_heads, args.head_v_dim, args.eps);
  if (!r.ok()) return r;
  r = deltanet_recurrent(internal_exec, args.q_scratch_dev, args.k_scratch_dev, args.v_scratch_dev,
                         args.g_d_scratch_dev, args.beta_scratch_dev, args.ssm_state_dev, o_buf,
                         args.T, args.num_k_heads, args.head_k_dim, args.num_v_heads,
                         args.head_v_dim, /*allow_chunkwise=*/true);
  if (!r.ok()) return r;
  return deltanet_norm_gated(exec, o_buf, args.ssm_norm_dev, args.z_dev, args.z_offset,
                             args.z_stride, args.out_dev, args.T, args.num_v_heads,
                             args.head_v_dim, args.eps, args.use_sigmoid_gate,
                             args.ssm_norm_untied);
#endif
}

Result<void> qsa_prepare_qkv_tree(const XeExecContext& exec,
                                  const float* q_gate_raw_dev,
                                  const float* k_raw_dev,
                                  const float* v_raw_dev,
                                  const float* q_norm_dev,
                                  const float* k_norm_dev,
                                  float* q_out_dev,
                                  float* gate_out_dev,
                                  uint16_t* k_cache_fp16_dev,
                                  uint16_t* v_cache_fp16_dev,
                                  float* debug_q_normed_dev,
                                  float* debug_k_normed_dev,
                                  uint32_t pos0,
                                  uint32_t B,
                                  uint32_t num_q_heads,
                                  uint32_t num_kv_heads,
                                  uint32_t head_dim,
                                  uint32_t rotary_dim,
                                  float rope_theta,
                                  float eps,
                                  const uint32_t anc_packed[8]) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_gate_raw_dev; (void)k_raw_dev; (void)v_raw_dev; (void)q_norm_dev;
  (void)k_norm_dev; (void)q_out_dev; (void)gate_out_dev; (void)k_cache_fp16_dev;
  (void)v_cache_fp16_dev; (void)debug_q_normed_dev; (void)debug_k_normed_dev; (void)pos0;
  (void)B; (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)rotary_dim;
  (void)rope_theta; (void)eps; (void)anc_packed;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (B == 0u || B > kDeltaNetTapeMaxRows || anc_packed == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_prepare_qkv_tree requires B in 1..16 and non-null anc_packed");
  }
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_prepare_qkv_tree_fused_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_gate_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_fp16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_fp16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_q_normed_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_k_normed_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);  // arg 11 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, B);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps);
  if (!r.ok()) return r;
  for (uint32_t i = 0u; i < 8u; ++i) {
    r = detail::set_arg(k, a++, anc_packed[i]);  // args 19..26 (mutable)
    if (!r.ok()) return r;
  }
  return detail::launch_1d(exec, k, B * (num_q_heads + num_kv_heads), 64u);
#endif
}

Result<void> qsa_prepare_qkv_tree_q8g32(const XeExecContext& exec,
                                        const float* q_gate_raw_dev,
                                        const float* k_raw_dev,
                                        const float* v_raw_dev,
                                        const float* q_norm_dev,
                                        const float* k_norm_dev,
                                        float* q_out_dev,
                                        float* gate_out_dev,
                                        uint8_t* k_cache_q8g32_dev,
                                        uint8_t* v_cache_q8g32_dev,
                                        float* debug_q_normed_dev,
                                        float* debug_k_normed_dev,
                                        uint32_t pos0,
                                        uint32_t B,
                                        uint32_t num_q_heads,
                                        uint32_t num_kv_heads,
                                        uint32_t head_dim,
                                        uint32_t rotary_dim,
                                        float rope_theta,
                                        float eps,
                                        const uint32_t anc_packed[8]) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_gate_raw_dev; (void)k_raw_dev; (void)v_raw_dev; (void)q_norm_dev;
  (void)k_norm_dev; (void)q_out_dev; (void)gate_out_dev; (void)k_cache_q8g32_dev;
  (void)v_cache_q8g32_dev; (void)debug_q_normed_dev; (void)debug_k_normed_dev; (void)pos0;
  (void)B; (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)rotary_dim;
  (void)rope_theta; (void)eps; (void)anc_packed;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (B == 0u || B > kDeltaNetTapeMaxRows || anc_packed == nullptr ||
      (head_dim % 32u) != 0u || head_dim == 0u || head_dim > 256u) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_prepare_qkv_tree_q8g32 requires B in 1..16 and head_dim in {32..256} multiple of 32");
  }
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_prepare_qkv_tree_q8g32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_gate_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_q8g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_q8g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_q_normed_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_k_normed_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);  // arg 11 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, B);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps);
  if (!r.ok()) return r;
  for (uint32_t i = 0u; i < 8u; ++i) {
    r = detail::set_arg(k, a++, anc_packed[i]);  // args 19..26 (mutable)
    if (!r.ok()) return r;
  }
  return detail::launch_1d(exec, k, B * (num_q_heads + num_kv_heads), 64u);
#endif
}

Result<void> qsa_indexer_q_kraw_tree(const XeExecContext& exec,
                                     const float* idx_q_raw_dev,
                                     const float* idx_k_raw_dev,
                                     const float* idx_q_norm_dev,
                                     float* idx_q_out_dev,
                                     uint16_t* idx_k_raw_cache_fp16_dev,
                                     uint32_t pos0,
                                     uint32_t B,
                                     uint32_t indexer_n_heads,
                                     uint32_t indexer_head_dim,
                                     uint32_t rotary_dim,
                                     float rope_theta,
                                     float eps,
                                     const uint32_t anc_packed[8]) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_q_raw_dev; (void)idx_k_raw_dev; (void)idx_q_norm_dev; (void)idx_q_out_dev;
  (void)idx_k_raw_cache_fp16_dev; (void)pos0; (void)B; (void)indexer_n_heads;
  (void)indexer_head_dim; (void)rotary_dim; (void)rope_theta; (void)eps; (void)anc_packed;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (B == 0u || B > kDeltaNetTapeMaxRows || anc_packed == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_q_kraw_tree requires B in 1..16 and non-null anc_packed");
  }
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_q_kraw_tree_fused_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_q_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_q_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_q_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);  // arg 5 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, B);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_n_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps);
  if (!r.ok()) return r;
  for (uint32_t i = 0u; i < 8u; ++i) {
    r = detail::set_arg(k, a++, anc_packed[i]);  // args 12..19 (mutable)
    if (!r.ok()) return r;
  }
  return detail::launch_1d(exec, k, B * (indexer_n_heads + 1u), 64u);
#endif
}

#ifdef ARCJET_ENABLE_GPU
namespace {

Result<void> qsa_indexer_tree_mask_stages(const XeExecContext& internal_exec,
                                          const float* idx_q_dev,
                                          const uint16_t* idx_k_pool_cache_fp16_dev,
                                          float* idx_scores_scratch_dev,
                                          uint8_t* visible_mask_scratch_dev,
                                          uint32_t pos0,
                                          uint32_t B,
                                          uint32_t indexer_n_heads,
                                          uint32_t indexer_head_dim,
                                          uint32_t kpool,
                                          uint32_t indexer_budget,
                                          uint32_t* out_use_mask) {
  const uint32_t committed_pools = (kpool > 0u) ? (pos0 / kpool) : 0u;
  const uint32_t max_top_pools = (kpool > 0u) ? (indexer_budget / kpool) : 0u;
  const uint32_t use_mask = (committed_pools > max_top_pools) ? 1u : 0u;
  *out_use_mask = use_mask;
  if (use_mask == 0u) return Result<void>::Ok();

  const uint32_t score_wgs_per_t = std::max(1u, kQsaDecodeScoreWgs / B);
  {
    auto kres = internal_exec.modules->get_kernel(kModQsa, "qsa_indexer_scores_tree_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_scores_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, B);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_n_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_budget);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, B * score_wgs_per_t, 64u);
    if (!r.ok()) return r;
  }
  {
    auto kres =
        internal_exec.modules->get_kernel(kModQsa, "qsa_indexer_select_tree_from_scores_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_scores_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, visible_mask_scratch_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, B);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_budget);
    if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, B, 256u);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
}

}  // namespace
#endif

Result<void> qsa_sparse_attention_tree(const XeExecContext& exec,
                                       const float* q_dev,
                                       const float* gate_dev,
                                       const uint16_t* k_cache_fp16_dev,
                                       const uint16_t* v_cache_fp16_dev,
                                       const float* idx_q_dev,
                                       const uint16_t* idx_k_pool_cache_fp16_dev,
                                       float* attn_pregate_out_dev,
                                       float* attn_gated_out_dev,
                                       float* idx_scores_scratch_dev,
                                       uint8_t* visible_mask_scratch_dev,
                                       uint32_t pos0,
                                       uint32_t B,
                                       uint32_t num_q_heads,
                                       uint32_t num_kv_heads,
                                       uint32_t head_dim,
                                       uint32_t indexer_n_heads,
                                       uint32_t indexer_head_dim,
                                       const uint32_t anc_packed[8],
                                       uint32_t kpool,
                                       uint32_t indexer_budget) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_fp16_dev; (void)v_cache_fp16_dev;
  (void)idx_q_dev; (void)idx_k_pool_cache_fp16_dev; (void)attn_pregate_out_dev;
  (void)attn_gated_out_dev; (void)idx_scores_scratch_dev; (void)visible_mask_scratch_dev;
  (void)pos0; (void)B; (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
  (void)indexer_n_heads; (void)indexer_head_dim; (void)anc_packed; (void)kpool;
  (void)indexer_budget;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || B == 0u || B > kDeltaNetTapeMaxRows || anc_packed == nullptr ||
      kpool == 0u || indexer_budget < kpool) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_sparse_attention_tree: invalid B, kpool, budget, or anc_packed");
  }
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  uint32_t use_mask = 0u;
  auto r = qsa_indexer_tree_mask_stages(internal_exec, idx_q_dev, idx_k_pool_cache_fp16_dev,
                                        idx_scores_scratch_dev, visible_mask_scratch_dev, pos0, B,
                                        indexer_n_heads, indexer_head_dim, kpool, indexer_budget,
                                        &use_mask);
  if (!r.ok()) return r;

  if (head_dim == 256u && num_kv_heads > 0u && (num_q_heads % num_kv_heads) == 0u) {
    const uint32_t gqa_group = num_q_heads / num_kv_heads;
    const uint32_t q_chunks = (gqa_group + 7u) >> 3;
    const uint32_t base_wgs = B * num_kv_heads * q_chunks;
    const uint32_t max_blocks = (pos0 + B + 3u) >> 2;
    const uint32_t target_wgs = 64u;
    uint32_t num_splits = (target_wgs + base_wgs - 1u) / base_wgs;
    if (num_splits < 1u) num_splits = 1u;
    if (num_splits > 32u) num_splits = 32u;
    if (max_blocks > 0u && num_splits > max_blocks) num_splits = max_blocks;

    const size_t total_slices =
        static_cast<size_t>(B) * static_cast<size_t>(num_q_heads) * static_cast<size_t>(num_splits);
    const size_t acc_floats = total_slices * 256u;
    const size_t need_bytes = (acc_floats + total_slices * 2u) * sizeof(float);
    auto sres = ensure_qsa_split_scratch(exec, need_bytes);
    if (!sres.ok()) return Result<void>::Err(sres.error(), sres.message());
    float* split_acc_dev = sres.value();
    float* split_ml_dev = split_acc_dev + acc_floats;

    {
      auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_split_tree_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0;
      r = detail::set_arg(k, a++, q_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, k_cache_fp16_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, v_cache_fp16_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, visible_mask_scratch_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, split_acc_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, split_ml_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pos0);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, B);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_q_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_kv_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_splits);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, use_mask);
      if (!r.ok()) return r;
      for (uint32_t i = 0u; i < 8u; ++i) {
        r = detail::set_arg(k, a++, anc_packed[i]);
        if (!r.ok()) return r;
      }
      r = detail::launch_1d(internal_exec, k, base_wgs * num_splits, 128u);
      if (!r.ok()) return r;
    }

    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_reduce_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    r = detail::set_arg(k, a++, split_acc_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_ml_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_pregate_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_gated_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, B);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_splits);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, B * num_q_heads * 2u, 64u);
  }

  auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_sg16_tree_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  r = detail::set_arg(k, a++, q_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_fp16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_fp16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, visible_mask_scratch_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_pregate_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_gated_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, B);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, use_mask);
  if (!r.ok()) return r;
  for (uint32_t i = 0u; i < 8u; ++i) {
    r = detail::set_arg(k, a++, anc_packed[i]);
    if (!r.ok()) return r;
  }
  return detail::launch_1d(exec, k, B * num_q_heads, 16u);
#endif
}

Result<void> qsa_sparse_attention_tree_q8g32(const XeExecContext& exec,
                                             const float* q_dev,
                                             const float* gate_dev,
                                             const uint8_t* k_cache_q8g32_dev,
                                             const uint8_t* v_cache_q8g32_dev,
                                             const float* idx_q_dev,
                                             const uint16_t* idx_k_pool_cache_fp16_dev,
                                             float* attn_pregate_out_dev,
                                             float* attn_gated_out_dev,
                                             float* idx_scores_scratch_dev,
                                             uint8_t* visible_mask_scratch_dev,
                                             uint32_t pos0,
                                             uint32_t B,
                                             uint32_t num_q_heads,
                                             uint32_t num_kv_heads,
                                             uint32_t head_dim,
                                             uint32_t indexer_n_heads,
                                             uint32_t indexer_head_dim,
                                             const uint32_t anc_packed[8],
                                             uint32_t kpool,
                                             uint32_t indexer_budget) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_q8g32_dev; (void)v_cache_q8g32_dev;
  (void)idx_q_dev; (void)idx_k_pool_cache_fp16_dev; (void)attn_pregate_out_dev;
  (void)attn_gated_out_dev; (void)idx_scores_scratch_dev; (void)visible_mask_scratch_dev;
  (void)pos0; (void)B; (void)num_q_heads; (void)num_kv_heads; (void)head_dim;
  (void)indexer_n_heads; (void)indexer_head_dim; (void)anc_packed; (void)kpool;
  (void)indexer_budget;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules || B == 0u || B > kDeltaNetTapeMaxRows || anc_packed == nullptr ||
      kpool == 0u || indexer_budget < kpool ||
      (head_dim % 32u) != 0u || head_dim == 0u || head_dim > 256u) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_sparse_attention_tree_q8g32: invalid B, head_dim, kpool, budget, or anc_packed");
  }
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  uint32_t use_mask = 0u;
  auto r = qsa_indexer_tree_mask_stages(internal_exec, idx_q_dev, idx_k_pool_cache_fp16_dev,
                                        idx_scores_scratch_dev, visible_mask_scratch_dev, pos0, B,
                                        indexer_n_heads, indexer_head_dim, kpool, indexer_budget,
                                        &use_mask);
  if (!r.ok()) return r;

  if (head_dim == 256u && num_kv_heads > 0u && (num_q_heads % num_kv_heads) == 0u) {
    const uint32_t gqa_group = num_q_heads / num_kv_heads;
    const uint32_t q_chunks = (gqa_group + 7u) >> 3;
    const uint32_t base_wgs = B * num_kv_heads * q_chunks;
    const uint32_t max_blocks = (pos0 + B + 3u) >> 2;
    const uint32_t target_wgs = 64u;
    uint32_t num_splits = (target_wgs + base_wgs - 1u) / base_wgs;
    if (num_splits < 1u) num_splits = 1u;
    if (num_splits > 32u) num_splits = 32u;
    if (max_blocks > 0u && num_splits > max_blocks) num_splits = max_blocks;

    const size_t total_slices =
        static_cast<size_t>(B) * static_cast<size_t>(num_q_heads) * static_cast<size_t>(num_splits);
    const size_t acc_floats = total_slices * 256u;
    const size_t need_bytes = (acc_floats + total_slices * 2u) * sizeof(float);
    auto sres = ensure_qsa_split_scratch(exec, need_bytes);
    if (!sres.ok()) return Result<void>::Err(sres.error(), sres.message());
    float* split_acc_dev = sres.value();
    float* split_ml_dev = split_acc_dev + acc_floats;

    {
      auto kres =
          exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_split_tree_q8g32_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0;
      r = detail::set_arg(k, a++, q_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, k_cache_q8g32_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, v_cache_q8g32_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, visible_mask_scratch_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, split_acc_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, split_ml_dev);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pos0);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, B);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_q_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_kv_heads);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_splits);
      if (!r.ok()) return r;
      r = detail::set_arg(k, a++, use_mask);
      if (!r.ok()) return r;
      for (uint32_t i = 0u; i < 8u; ++i) {
        r = detail::set_arg(k, a++, anc_packed[i]);
        if (!r.ok()) return r;
      }
      r = detail::launch_1d(internal_exec, k, base_wgs * num_splits, 128u);
      if (!r.ok()) return r;
    }

    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_reduce_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    r = detail::set_arg(k, a++, split_acc_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_ml_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_pregate_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_gated_out_dev);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, B);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads);
    if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_splits);
    if (!r.ok()) return r;
    return detail::launch_1d(exec, k, B * num_q_heads * 2u, 64u);
  }

  auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_sg16_tree_q8g32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  r = detail::set_arg(k, a++, q_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_q8g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_q8g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, visible_mask_scratch_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_pregate_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_gated_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, B);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, use_mask);
  if (!r.ok()) return r;
  for (uint32_t i = 0u; i < 8u; ++i) {
    r = detail::set_arg(k, a++, anc_packed[i]);
    if (!r.ok()) return r;
  }
  return detail::launch_1d(exec, k, B * num_q_heads, 16u);
#endif
}

Result<void> qsa_tree_kv_compact(const XeExecContext& exec,
                                 void* k_cache_dev,
                                 void* v_cache_dev,
                                 uint16_t* idx_k_raw_cache_fp16_dev,
                                 uint32_t pos0,
                                 uint32_t path_lo,
                                 uint32_t path_hi,
                                 uint32_t commit_n,
                                 uint32_t kv_row_bytes,
                                 uint32_t indexer_head_dim) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)k_cache_dev; (void)v_cache_dev; (void)idx_k_raw_cache_fp16_dev;
  (void)pos0; (void)path_lo; (void)path_hi; (void)commit_n; (void)kv_row_bytes;
  (void)indexer_head_dim;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (commit_n == 0u || commit_n > kDeltaNetTapeMaxRows || (kv_row_bytes & 3u) != 0u ||
      k_cache_dev == nullptr || v_cache_dev == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_tree_kv_compact: invalid commit_n, kv_row_bytes, or cache ptr");
  }
  const uint32_t kv_row_u32 = kv_row_bytes >> 2;
  const uint32_t max_cols = std::max(kv_row_u32, indexer_head_dim);
  if (max_cols == 0u) return Result<void>::Ok();
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_tree_kv_compact_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, k_cache_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);      // arg 3 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, path_lo);   // arg 4 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, path_hi);   // arg 5 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, commit_n);  // arg 6 (mutable)
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kv_row_u32);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_head_dim);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (max_cols + 63u) / 64u, 64u);
#endif
}

// ============================================================================
// Ticket 49 (v1.4): Pillar 2 (INT8 Indexer, HISA, FSA XMX, M=4 Shared-KV Verify)
//                   & Pillar 3 (64-tok Paged KV, FWHT, Native QAT NVFP4)
// ============================================================================

Result<void> qsa_indexer_k_pool_i8(const XeExecContext& exec,
                                   const uint16_t* idx_k_pool_fp16_dev,
                                   int8_t* idx_k_pool_i8_dev,
                                   uint16_t* idx_k_pool_scale_fp16_dev,
                                   uint32_t pool_start,
                                   uint32_t num_pools,
                                   uint32_t indexer_head_dim,
                                   const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_k_pool_fp16_dev; (void)idx_k_pool_i8_dev; (void)idx_k_pool_scale_fp16_dev;
  (void)pool_start; (void)num_pools; (void)indexer_head_dim; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_k_pool_i8: null module cache");
  }
  if (num_pools == 0u) return Result<void>::Ok();
  if (!idx_k_pool_fp16_dev || !idx_k_pool_i8_dev || !idx_k_pool_scale_fp16_dev ||
      indexer_head_dim == 0u || indexer_head_dim > 128u || (indexer_head_dim & 15u) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_k_pool_i8: invalid args or null buffer");
  }
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_k_pool_i8_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_k_pool_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_scale_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pool_start); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_pools); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, num_pools, 16u);
#endif
}

Result<void> qsa_indexer_scores_i8(const XeExecContext& exec,
                                   const float* idx_q_dev,
                                   const int8_t* idx_k_pool_i8_dev,
                                   const uint16_t* idx_k_pool_scale_fp16_dev,
                                   float* idx_scores_scratch_dev,
                                   uint32_t pos0,
                                   uint32_t T,
                                   uint32_t indexer_n_heads,
                                   uint32_t indexer_head_dim,
                                   uint32_t kpool,
                                   uint32_t indexer_budget,
                                   const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_q_dev; (void)idx_k_pool_i8_dev; (void)idx_k_pool_scale_fp16_dev;
  (void)idx_scores_scratch_dev; (void)pos0; (void)T; (void)indexer_n_heads;
  (void)indexer_head_dim; (void)kpool; (void)indexer_budget; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_scores_i8: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (indexer_n_heads != 4u || indexer_head_dim != 128u || kpool == 0u ||
      indexer_budget < kpool || !idx_q_dev || !idx_k_pool_i8_dev ||
      !idx_k_pool_scale_fp16_dev || !idx_scores_scratch_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_scores_i8: requires 4x128 indexer shape and non-null ptrs");
  }
  if (qsa_use_mask(pos0, T, kpool, indexer_budget) == 0u) return Result<void>::Ok();
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  const uint32_t max_pools = (pos0 + T) / kpool;
  const uint32_t n_splits = (max_pools + kQsaPrefillScoreBlocksPerSplit - 1u) /
                            kQsaPrefillScoreBlocksPerSplit;
  const uint32_t n_qtiles8 = (T + 7u) / 8u;
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_scores_i8_xmx_prefill_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_q_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_scale_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_scores_scratch_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kQsaPrefillScoreBlocksPerSplit); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, n_splits * n_qtiles8, 64u);
#endif
}

Result<void> qsa_hisa_build_superpool(const XeExecContext& exec,
                                      const uint16_t* idx_k_pool_fp16_dev,
                                      uint16_t* super_k_fp16_dev,
                                      float* super_rmax_dev,
                                      uint32_t super_start,
                                      uint32_t num_super,
                                      uint32_t indexer_head_dim,
                                      const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_k_pool_fp16_dev; (void)super_k_fp16_dev; (void)super_rmax_dev;
  (void)super_start; (void)num_super; (void)indexer_head_dim; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_hisa_build_superpool: null module cache");
  }
  if (num_super == 0u) return Result<void>::Ok();
  if (!idx_k_pool_fp16_dev || !super_k_fp16_dev || !super_rmax_dev || indexer_head_dim == 0u ||
      indexer_head_dim > 128u || (indexer_head_dim & 15u) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_hisa_build_superpool: invalid args or null buffer");
  }
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_hisa_build_superpool_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_k_pool_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, super_k_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, super_rmax_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, super_start); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_super); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, num_super, 16u);
#endif
}

Result<void> qsa_hisa_select_compact(const XeExecContext& exec,
                                     const float* idx_q_dev,
                                     const uint16_t* super_k_fp16_dev,
                                     const float* super_rmax_dev,
                                     const uint16_t* idx_k_pool_fp16_dev,
                                     uint32_t* coarse_sel_scratch_dev,
                                     uint32_t* coarse_cnt_scratch_dev,
                                     uint32_t* selected_blocks_out_dev,
                                     uint32_t* selected_counts_out_dev,
                                     uint32_t pos0,
                                     uint32_t T,
                                     uint32_t indexer_n_heads,
                                     uint32_t indexer_head_dim,
                                     uint32_t coarse_budget,
                                     uint32_t kpool,
                                     uint32_t indexer_budget,
                                     const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_q_dev; (void)super_k_fp16_dev; (void)super_rmax_dev;
  (void)idx_k_pool_fp16_dev; (void)coarse_sel_scratch_dev; (void)coarse_cnt_scratch_dev;
  (void)selected_blocks_out_dev; (void)selected_counts_out_dev; (void)pos0; (void)T;
  (void)indexer_n_heads; (void)indexer_head_dim; (void)coarse_budget; (void)kpool;
  (void)indexer_budget; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_hisa_select_compact: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (indexer_n_heads != 4u || indexer_head_dim != 128u || kpool == 0u ||
      indexer_budget < kpool || coarse_budget == 0u || !idx_q_dev || !super_k_fp16_dev ||
      !super_rmax_dev || !idx_k_pool_fp16_dev || !coarse_sel_scratch_dev ||
      !coarse_cnt_scratch_dev || !selected_blocks_out_dev || !selected_counts_out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_hisa_select_compact: invalid args or null buffer");
  }
  if (qsa_use_mask(pos0, T, kpool, indexer_budget) == 0u) return Result<void>::Ok();
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;

  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_hisa_coarse_select_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, super_k_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, super_rmax_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, coarse_sel_scratch_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, coarse_cnt_scratch_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, coarse_budget); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, T, 64u);
    if (!r.ok()) return r;
  }
  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_hisa_fine_select_compact_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, static_cast<const uint32_t*>(coarse_sel_scratch_dev)); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, static_cast<const uint32_t*>(coarse_cnt_scratch_dev)); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_blocks_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_counts_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, coarse_budget); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, T, 64u);
  }
#endif
}

Result<void> qsa_prepare_qkv_paged(const XeExecContext& exec,
                                   const float* q_gate_raw_dev,
                                   const float* k_raw_dev,
                                   const float* v_raw_dev,
                                   const float* q_norm_dev,
                                   const float* k_norm_dev,
                                   float* q_out_dev,
                                   float* gate_out_dev,
                                   uint16_t* k_cache_fp16_dev,
                                   uint16_t* v_cache_fp16_dev,
                                   float* debug_q_normed_dev,
                                   float* debug_k_normed_dev,
                                   uint32_t pos0,
                                   uint32_t T,
                                   uint32_t num_q_heads,
                                   uint32_t num_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t rotary_dim,
                                   float rope_theta,
                                   float eps,
                                   const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_gate_raw_dev; (void)k_raw_dev; (void)v_raw_dev; (void)q_norm_dev;
  (void)k_norm_dev; (void)q_out_dev; (void)gate_out_dev; (void)k_cache_fp16_dev;
  (void)v_cache_fp16_dev; (void)debug_q_normed_dev; (void)debug_k_normed_dev; (void)pos0;
  (void)T; (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)rotary_dim;
  (void)rope_theta; (void)eps; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_prepare_qkv_paged: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_prepare_qkv_paged_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_gate_raw_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_raw_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_raw_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_q_normed_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_k_normed_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * (num_q_heads + num_kv_heads), 64u);
#endif
}

Result<void> qsa_prepare_qkv_q8g32_paged(const XeExecContext& exec,
                                         const float* q_gate_raw_dev,
                                         const float* k_raw_dev,
                                         const float* v_raw_dev,
                                         const float* q_norm_dev,
                                         const float* k_norm_dev,
                                         float* q_out_dev,
                                         float* gate_out_dev,
                                         uint8_t* k_cache_q8g32_dev,
                                         uint8_t* v_cache_q8g32_dev,
                                         float* debug_q_normed_dev,
                                         float* debug_k_normed_dev,
                                         uint32_t pos0,
                                         uint32_t T,
                                         uint32_t num_q_heads,
                                         uint32_t num_kv_heads,
                                         uint32_t head_dim,
                                         uint32_t rotary_dim,
                                         float rope_theta,
                                         float eps,
                                         const PagedKvDesc& paged,
                                         bool use_fwht) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_gate_raw_dev; (void)k_raw_dev; (void)v_raw_dev; (void)q_norm_dev;
  (void)k_norm_dev; (void)q_out_dev; (void)gate_out_dev; (void)k_cache_q8g32_dev;
  (void)v_cache_q8g32_dev; (void)debug_q_normed_dev; (void)debug_k_normed_dev; (void)pos0;
  (void)T; (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)rotary_dim;
  (void)rope_theta; (void)eps; (void)paged; (void)use_fwht;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_prepare_qkv_q8g32_paged: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if ((head_dim % 32u) != 0u || head_dim == 0u || head_dim > 256u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_prepare_qkv_q8g32_paged: invalid head_dim");
  }
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  const uint32_t fwht_flag = (use_fwht && kv_smooth_fwht_enabled()) ? 1u : 0u;
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_prepare_qkv_q8g32_paged_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_gate_raw_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_raw_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_raw_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_q8g32_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_q8g32_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_q_normed_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_k_normed_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, fwht_flag); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * (num_q_heads + num_kv_heads), 64u);
#endif
}

Result<void> qsa_indexer_update_paged(const XeExecContext& exec,
                                      const float* idx_q_raw_dev,
                                      const float* idx_k_raw_dev,
                                      const float* idx_q_norm_dev,
                                      const float* idx_k_norm_dev,
                                      float* idx_q_out_dev,
                                      uint16_t* idx_k_raw_cache_fp16_dev,
                                      uint16_t* idx_k_pool_cache_fp16_dev,
                                      uint32_t pos0,
                                      uint32_t T,
                                      uint32_t indexer_n_heads,
                                      uint32_t indexer_head_dim,
                                      uint32_t rotary_dim,
                                      float rope_theta,
                                      uint32_t kpool,
                                      float eps,
                                      const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_q_raw_dev; (void)idx_k_raw_dev; (void)idx_q_norm_dev;
  (void)idx_k_norm_dev; (void)idx_q_out_dev; (void)idx_k_raw_cache_fp16_dev;
  (void)idx_k_pool_cache_fp16_dev; (void)pos0; (void)T; (void)indexer_n_heads;
  (void)indexer_head_dim; (void)rotary_dim; (void)rope_theta; (void)kpool; (void)eps; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_update_paged: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (kpool == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "qsa_indexer_update_paged: kpool == 0");
  }
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  const uint32_t pool_start = pos0 / kpool;
  const uint32_t pool_end = (pos0 + T) / kpool;
  const uint32_t num_pools = (pool_end > pool_start) ? (pool_end - pool_start) : 0u;

  {
    XeExecContext s1_exec = exec;
    if (num_pools > 0u) s1_exec.auto_barrier = true;
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_q_kraw_paged_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_n_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
    r = detail::launch_1d(s1_exec, k, T * (indexer_n_heads + 1u), 64u);
    if (!r.ok()) return r;
  }
  if (num_pools > 0u) {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_k_pool_paged_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, static_cast<const uint16_t*>(idx_k_raw_cache_fp16_dev)); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pool_start); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_pools); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, num_pools, 64u);
  }
  return Result<void>::Ok();
#endif
}

Result<void> qsa_indexer_scores_paged(const XeExecContext& exec,
                                      const float* idx_q_dev,
                                      const uint16_t* idx_k_pool_cache_fp16_dev,
                                      float* idx_scores_scratch_dev,
                                      uint32_t pos0,
                                      uint32_t T,
                                      uint32_t indexer_n_heads,
                                      uint32_t indexer_head_dim,
                                      uint32_t kpool,
                                      uint32_t indexer_budget,
                                      const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_q_dev; (void)idx_k_pool_cache_fp16_dev; (void)idx_scores_scratch_dev;
  (void)pos0; (void)T; (void)indexer_n_heads; (void)indexer_head_dim; (void)kpool;
  (void)indexer_budget; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_scores_paged: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (kpool == 0u || indexer_budget < kpool || !idx_q_dev || !idx_k_pool_cache_fp16_dev ||
      !idx_scores_scratch_dev || indexer_n_heads == 0u || indexer_head_dim == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_scores_paged: invalid args or null buffer");
  }
  if (qsa_use_mask(pos0, T, kpool, indexer_budget) == 0u) return Result<void>::Ok();
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;

  if (T >= 16u && qsa_tiled_prefill_scores(indexer_n_heads, indexer_head_dim) &&
      t39_qsa_xmx_indexer_enabled()) {
    const uint32_t max_pools = (pos0 + T) / kpool;
    const uint32_t n_splits = (max_pools + kQsaPrefillScoreBlocksPerSplit - 1u) /
                              kQsaPrefillScoreBlocksPerSplit;
    const uint32_t n_qtiles8 = (T + 7u) / 8u;
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_scores_xmx_lowslm_prefill_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_scores_scratch_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kQsaPrefillScoreBlocksPerSplit); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, n_splits * n_qtiles8, 64u);
  }

  // Decode / verify (T <= 15) or fallback when XMX indexer is disabled / non-4x128.
  const uint32_t score_wgs_per_t = std::max(1u, kQsaDecodeScoreWgs / T);
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_scores_paged_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_q_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_scores_scratch_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_n_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * score_wgs_per_t, 64u);
#endif
}

Result<void> qsa_attention_paged(const XeExecContext& exec,
                                 const float* q_dev,
                                 const float* gate_dev,
                                 const uint16_t* k_cache_fp16_dev,
                                 const uint16_t* v_cache_fp16_dev,
                                 const uint8_t* visible_mask_scratch_dev,
                                 float* attn_pregate_out_dev,
                                 float* attn_gated_out_dev,
                                 uint32_t pos0,
                                 uint32_t T,
                                 uint32_t num_q_heads,
                                 uint32_t num_kv_heads,
                                 uint32_t head_dim,
                                 uint32_t kpool,
                                 uint32_t indexer_budget,
                                 const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_fp16_dev; (void)v_cache_fp16_dev;
  (void)visible_mask_scratch_dev; (void)attn_pregate_out_dev; (void)attn_gated_out_dev;
  (void)pos0; (void)T; (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)kpool;
  (void)indexer_budget; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_paged: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (head_dim != 256u || num_kv_heads == 0u || (num_q_heads % num_kv_heads) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_paged: requires head_dim == 256 and valid GQA heads");
  }
  const uint32_t use_mask = qsa_use_mask(pos0, T, kpool, indexer_budget);
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  const uint32_t gqa_group = num_q_heads / num_kv_heads;
  const uint32_t q_chunks = (gqa_group + 7u) >> 3;
  const uint32_t base_wgs = T * num_kv_heads * q_chunks;
  uint32_t num_splits = 0u;
  if (T == 1u) {
    num_splits = qsa_decode_splits(pos0, T);
  } else {
    const uint32_t max_blocks = (pos0 + T + 3u) >> 2;
    num_splits = (64u + base_wgs - 1u) / base_wgs;
    if (num_splits < 1u) num_splits = 1u;
    if (num_splits > 32u) num_splits = 32u;
    if (max_blocks > 0u && num_splits > max_blocks) num_splits = max_blocks;
  }

  const size_t total_slices =
      static_cast<size_t>(T) * static_cast<size_t>(num_q_heads) * static_cast<size_t>(num_splits);
  const size_t acc_floats = total_slices * 256u;
  const size_t need_bytes = (acc_floats + total_slices * 2u) * sizeof(float);
  auto sres = ensure_qsa_split_scratch(exec, need_bytes);
  if (!sres.ok()) return Result<void>::Err(sres.error(), sres.message());
  float* split_acc_dev = sres.value();
  float* split_ml_dev = split_acc_dev + acc_floats;

  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_split_paged_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, visible_mask_scratch_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_acc_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_ml_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_splits); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, use_mask); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, base_wgs * num_splits, 128u);
    if (!r.ok()) return r;
  }
  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_reduce_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, split_acc_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_ml_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_pregate_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_gated_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_splits); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, T * num_q_heads * 2u, 64u);
  }
#endif
}

Result<void> qsa_attention_q8g32_paged(const XeExecContext& exec,
                                       const float* q_dev,
                                       const float* gate_dev,
                                       const uint8_t* k_cache_q8g32_dev,
                                       const uint8_t* v_cache_q8g32_dev,
                                       const uint8_t* visible_mask_scratch_dev,
                                       float* attn_pregate_out_dev,
                                       float* attn_gated_out_dev,
                                       uint32_t pos0,
                                       uint32_t T,
                                       uint32_t num_q_heads,
                                       uint32_t num_kv_heads,
                                       uint32_t head_dim,
                                       uint32_t kpool,
                                       uint32_t indexer_budget,
                                       const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_q8g32_dev; (void)v_cache_q8g32_dev;
  (void)visible_mask_scratch_dev; (void)attn_pregate_out_dev; (void)attn_gated_out_dev;
  (void)pos0; (void)T; (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)kpool;
  (void)indexer_budget; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_q8g32_paged: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (head_dim != 256u || num_kv_heads == 0u || (num_q_heads % num_kv_heads) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_q8g32_paged: requires head_dim == 256 and valid GQA heads");
  }
  const uint32_t use_mask = qsa_use_mask(pos0, T, kpool, indexer_budget);
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  const uint32_t gqa_group = num_q_heads / num_kv_heads;
  const bool use_shared_verify =
      qsa_verify_shared_kv_active(pos0, T) && (T >= 2u && T <= 5u && gqa_group == 8u);
  const uint32_t q_chunks = (gqa_group + 7u) >> 3;
  const uint32_t base_wgs = use_shared_verify ? num_kv_heads : (T * num_kv_heads * q_chunks);
  uint32_t num_splits = 0u;
  if (T == 1u) {
    num_splits = qsa_decode_splits(pos0, T);
  } else {
    const uint32_t max_blocks = (pos0 + T + 3u) >> 2;
    num_splits = (64u + base_wgs - 1u) / base_wgs;
    if (num_splits < 1u) num_splits = 1u;
    if (num_splits > 32u) num_splits = 32u;
    if (max_blocks > 0u && num_splits > max_blocks) num_splits = max_blocks;
  }

  const size_t total_slices =
      static_cast<size_t>(T) * static_cast<size_t>(num_q_heads) * static_cast<size_t>(num_splits);
  const size_t acc_floats = total_slices * 256u;
  const size_t need_bytes = (acc_floats + total_slices * 2u) * sizeof(float);
  auto sres = ensure_qsa_split_scratch(exec, need_bytes);
  if (!sres.ok()) return Result<void>::Err(sres.error(), sres.message());
  float* split_acc_dev = sres.value();
  float* split_ml_dev = split_acc_dev + acc_floats;

  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  {
    const char* kname = use_shared_verify ? "qsa_flash_verify_gqa8_split_q8g32_kernel"
                                          : "qsa_flash_decode_gqa8_split_q8g32_paged_kernel";
    const uint32_t wg_sz = use_shared_verify ? (T * 64u) : 128u;
    auto kres = exec.modules->get_kernel(kModQsa, kname);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_cache_q8g32_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_cache_q8g32_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, visible_mask_scratch_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_acc_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_ml_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_splits); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, use_mask); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, base_wgs * num_splits, wg_sz);
    if (!r.ok()) return r;
  }
  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_reduce_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, split_acc_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_ml_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_pregate_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_gated_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_splits); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, T * num_q_heads * 2u, 64u);
  }
#endif
}

Result<void> qsa_attention_compact_paged(const XeExecContext& exec,
                                         const float* q_dev,
                                         const float* gate_dev,
                                         const uint16_t* k_cache_fp16_dev,
                                         const uint16_t* v_cache_fp16_dev,
                                         const uint32_t* selected_blocks_dev,
                                         const uint32_t* selected_counts_dev,
                                         float* attn_pregate_out_dev,
                                         float* attn_gated_out_dev,
                                         uint32_t pos0,
                                         uint32_t T,
                                         uint32_t num_q_heads,
                                         uint32_t num_kv_heads,
                                         uint32_t head_dim,
                                         uint32_t kpool,
                                         uint32_t indexer_budget,
                                         const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_fp16_dev; (void)v_cache_fp16_dev;
  (void)selected_blocks_dev; (void)selected_counts_dev; (void)attn_pregate_out_dev;
  (void)attn_gated_out_dev; (void)pos0; (void)T; (void)num_q_heads; (void)num_kv_heads;
  (void)head_dim; (void)kpool; (void)indexer_budget; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_compact_paged: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (num_q_heads == 0u || num_kv_heads == 0u || num_q_heads < num_kv_heads ||
      (num_q_heads % num_kv_heads) != 0u || head_dim == 0u || head_dim > 256u ||
      kpool == 0u || indexer_budget < kpool) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_compact_paged: invalid shape or budget");
  }
  const uint32_t use_compact = qsa_use_mask(pos0, T, kpool, indexer_budget);
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  const uint32_t max_blocks = indexer_budget / kpool;
  const uint32_t gqa_group = num_q_heads / num_kv_heads;

  // Respect ARCJET_QSA_FSA=0 kill-switch (and handle non-FSA shapes cleanly).
  if (!qsa_fsa_enabled() || head_dim != 256u || gqa_group != 8u || kpool != 4u) {
    if (paged.page_tables_dev == nullptr && !qsa_fsa_enabled()) {
      return qsa_attention_compact(exec, q_dev, gate_dev, k_cache_fp16_dev, v_cache_fp16_dev,
                                   selected_blocks_dev, selected_counts_dev, attn_pregate_out_dev,
                                   attn_gated_out_dev, pos0, T, num_q_heads, num_kv_heads,
                                   head_dim, kpool, indexer_budget);
    }
    if (use_compact != 0u && (!selected_blocks_dev || !selected_counts_dev)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "qsa_attention_compact_paged: null selected_blocks/counts");
    }
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_compact_sg16_paged_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_blocks_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_counts_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_pregate_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_gated_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, max_blocks); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, use_compact); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, T * num_q_heads, 16u);
  }

  const uint32_t n_qtiles16 = (T + 15u) / 16u;
  const uint32_t n_qtiles8 = (T + 7u) / 8u;
  const uint32_t max_union = std::min<uint32_t>(max_blocks * 16u, 8192u);

  const uint32_t* union_blocks_dev = nullptr;
  const uint16_t* union_qmask_dev = nullptr;
  const uint32_t* union_counts_dev = nullptr;
  if (use_compact != 0u) {
    if (!selected_blocks_dev || !selected_counts_dev) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "qsa_attention_compact_paged: null selected_blocks/counts");
    }
    const size_t blk_bytes = static_cast<size_t>(n_qtiles16) * max_union * sizeof(uint32_t);
    const size_t msk_off = (blk_bytes + 255u) & ~size_t{255u};
    const size_t msk_bytes = static_cast<size_t>(n_qtiles16) * max_union * sizeof(uint16_t);
    const size_t cnt_off = (msk_off + msk_bytes + 255u) & ~size_t{255u};
    const size_t need_bytes = cnt_off + static_cast<size_t>(n_qtiles16) * sizeof(uint32_t);
    auto fs = ensure_qsa_fsa_scratch(exec, need_bytes);
    if (!fs.ok()) return Result<void>::Err(fs.error(), fs.message());
    uint8_t* base = fs.value();
    auto* ub = reinterpret_cast<uint32_t*>(base);
    auto* uq = reinterpret_cast<uint16_t*>(base + msk_off);
    auto* uc = reinterpret_cast<uint32_t*>(base + cnt_off);
    union_blocks_dev = ub;
    union_qmask_dev = uq;
    union_counts_dev = uc;

    XeExecContext internal_exec = exec;
    internal_exec.auto_barrier = true;
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_fsa_build_union_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, selected_blocks_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_counts_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, ub); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, uq); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, uc); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, max_blocks); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, max_union); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, n_qtiles16, 16u);
    if (!r.ok()) return r;
  }

  auto kres = exec.modules->get_kernel(kModQsaFsa, "qsa_fsa_prefill_gqa8_xmx_fp16_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, union_blocks_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, union_qmask_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, union_counts_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_pregate_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_gated_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, max_union); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, use_compact); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, n_qtiles8 * num_kv_heads * 2u, 256u);
#endif
}

Result<void> qsa_attention_compact_q8g32_paged(const XeExecContext& exec,
                                               const float* q_dev,
                                               const float* gate_dev,
                                               const uint8_t* k_cache_q8g32_dev,
                                               const uint8_t* v_cache_q8g32_dev,
                                               const uint32_t* selected_blocks_dev,
                                               const uint32_t* selected_counts_dev,
                                               float* attn_pregate_out_dev,
                                               float* attn_gated_out_dev,
                                               uint32_t pos0,
                                               uint32_t T,
                                               uint32_t num_q_heads,
                                               uint32_t num_kv_heads,
                                               uint32_t head_dim,
                                               uint32_t kpool,
                                               uint32_t indexer_budget,
                                               const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_q8g32_dev; (void)v_cache_q8g32_dev;
  (void)selected_blocks_dev; (void)selected_counts_dev; (void)attn_pregate_out_dev;
  (void)attn_gated_out_dev; (void)pos0; (void)T; (void)num_q_heads; (void)num_kv_heads;
  (void)head_dim; (void)kpool; (void)indexer_budget; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_compact_q8g32_paged: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if ((head_dim % 32u) != 0u || head_dim == 0u || head_dim > 256u || num_q_heads == 0u ||
      num_kv_heads == 0u || num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0u ||
      kpool == 0u || indexer_budget < kpool) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_compact_q8g32_paged: invalid shape or budget");
  }
  const uint32_t use_compact = qsa_use_mask(pos0, T, kpool, indexer_budget);
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  const uint32_t max_blocks = indexer_budget / kpool;
  const uint32_t gqa_group = num_q_heads / num_kv_heads;

  // Respect ARCJET_QSA_FSA=0 kill-switch (and handle non-FSA shapes cleanly).
  if (!qsa_fsa_enabled() || head_dim != 256u || gqa_group != 8u || kpool != 4u) {
    if (paged.page_tables_dev == nullptr && !qsa_fsa_enabled()) {
      return qsa_attention_compact_q8g32(exec, q_dev, gate_dev, k_cache_q8g32_dev,
                                         v_cache_q8g32_dev, selected_blocks_dev,
                                         selected_counts_dev, attn_pregate_out_dev,
                                         attn_gated_out_dev, pos0, T, num_q_heads, num_kv_heads,
                                         head_dim, kpool, indexer_budget);
    }
    if (use_compact != 0u && (!selected_blocks_dev || !selected_counts_dev)) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "qsa_attention_compact_q8g32_paged: null selected_blocks/counts");
    }
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_compact_sg16_q8g32_paged_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_cache_q8g32_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_cache_q8g32_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_blocks_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_counts_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_pregate_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_gated_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, max_blocks); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, use_compact); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, T * num_q_heads, 16u);
  }

  const uint32_t n_qtiles16 = (T + 15u) / 16u;
  const uint32_t n_qtiles8 = (T + 7u) / 8u;
  const uint32_t max_union = std::min<uint32_t>(max_blocks * 16u, 8192u);

  const uint32_t* union_blocks_dev = nullptr;
  const uint16_t* union_qmask_dev = nullptr;
  const uint32_t* union_counts_dev = nullptr;
  if (use_compact != 0u) {
    if (!selected_blocks_dev || !selected_counts_dev) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "qsa_attention_compact_q8g32_paged: null selected_blocks/counts");
    }
    const size_t blk_bytes = static_cast<size_t>(n_qtiles16) * max_union * sizeof(uint32_t);
    const size_t msk_off = (blk_bytes + 255u) & ~size_t{255u};
    const size_t msk_bytes = static_cast<size_t>(n_qtiles16) * max_union * sizeof(uint16_t);
    const size_t cnt_off = (msk_off + msk_bytes + 255u) & ~size_t{255u};
    const size_t need_bytes = cnt_off + static_cast<size_t>(n_qtiles16) * sizeof(uint32_t);
    auto fs = ensure_qsa_fsa_scratch(exec, need_bytes);
    if (!fs.ok()) return Result<void>::Err(fs.error(), fs.message());
    uint8_t* base = fs.value();
    auto* ub = reinterpret_cast<uint32_t*>(base);
    auto* uq = reinterpret_cast<uint16_t*>(base + msk_off);
    auto* uc = reinterpret_cast<uint32_t*>(base + cnt_off);
    union_blocks_dev = ub;
    union_qmask_dev = uq;
    union_counts_dev = uc;

    XeExecContext internal_exec = exec;
    internal_exec.auto_barrier = true;
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_fsa_build_union_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, selected_blocks_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_counts_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, ub); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, uq); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, uc); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, max_blocks); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, max_union); if (!r.ok()) return r;
    r = detail::launch_1d(internal_exec, k, n_qtiles16, 16u);
    if (!r.ok()) return r;
  }

  auto kres = exec.modules->get_kernel(kModQsaFsa, "qsa_fsa_prefill_gqa8_xmx_q8g32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_q8g32_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_q8g32_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, union_blocks_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, union_qmask_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, union_counts_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_pregate_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_gated_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, max_union); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, use_compact); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, n_qtiles8 * num_kv_heads * 2u, 256u);
#endif
}

Result<void> qsa_prepare_qkv_nvfp4(const XeExecContext& exec,
                                   const float* q_gate_raw_dev,
                                   const float* k_raw_dev,
                                   const float* v_raw_dev,
                                   const float* q_norm_dev,
                                   const float* k_norm_dev,
                                   float* q_out_dev,
                                   float* gate_out_dev,
                                   uint8_t* k_cache_nvfp4_dev,
                                   uint8_t* v_cache_nvfp4_dev,
                                   uint32_t pos0,
                                   uint32_t T,
                                   uint32_t num_q_heads,
                                   uint32_t num_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t rotary_dim,
                                   float rope_theta,
                                   float eps,
                                   const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_gate_raw_dev; (void)k_raw_dev; (void)v_raw_dev; (void)q_norm_dev;
  (void)k_norm_dev; (void)q_out_dev; (void)gate_out_dev; (void)k_cache_nvfp4_dev;
  (void)v_cache_nvfp4_dev; (void)pos0; (void)T; (void)num_q_heads; (void)num_kv_heads;
  (void)head_dim; (void)rotary_dim; (void)rope_theta; (void)eps; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_prepare_qkv_nvfp4: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if ((head_dim % 16u) != 0u || head_dim == 0u || head_dim > 256u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_prepare_qkv_nvfp4: invalid head_dim");
  }
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_prepare_qkv_nvfp4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_gate_raw_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_raw_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_raw_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_nvfp4_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_nvfp4_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * (num_q_heads + num_kv_heads), 64u);
#endif
}

Result<void> qsa_attention_nvfp4(const XeExecContext& exec,
                                 const float* q_dev,
                                 const float* gate_dev,
                                 const uint8_t* k_cache_nvfp4_dev,
                                 const uint8_t* v_cache_nvfp4_dev,
                                 const uint8_t* visible_mask_scratch_dev,
                                 float* attn_pregate_out_dev,
                                 float* attn_gated_out_dev,
                                 uint32_t pos0,
                                 uint32_t T,
                                 uint32_t num_q_heads,
                                 uint32_t num_kv_heads,
                                 uint32_t head_dim,
                                 uint32_t kpool,
                                 uint32_t indexer_budget,
                                 const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_nvfp4_dev; (void)v_cache_nvfp4_dev;
  (void)visible_mask_scratch_dev; (void)attn_pregate_out_dev; (void)attn_gated_out_dev;
  (void)pos0; (void)T; (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)kpool;
  (void)indexer_budget; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_nvfp4: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (head_dim != 256u || num_kv_heads == 0u || (num_q_heads % num_kv_heads) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_nvfp4: requires head_dim == 256 and valid GQA heads");
  }
  const uint32_t use_mask = qsa_use_mask(pos0, T, kpool, indexer_budget);
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  const uint32_t gqa_group = num_q_heads / num_kv_heads;
  const uint32_t q_chunks = (gqa_group + 7u) >> 3;

  if (T <= 8u || use_mask != 0u) {
    const uint32_t base_wgs = T * num_kv_heads * q_chunks;
    const uint32_t max_blocks = (pos0 + T + 3u) >> 2;
    uint32_t num_splits = (64u + base_wgs - 1u) / base_wgs;
    if (num_splits < 1u) num_splits = 1u;
    if (num_splits > 32u) num_splits = 32u;
    if (max_blocks > 0u && num_splits > max_blocks) num_splits = max_blocks;

    const size_t total_slices =
        static_cast<size_t>(T) * static_cast<size_t>(num_q_heads) * static_cast<size_t>(num_splits);
    const size_t acc_floats = total_slices * 256u;
    const size_t need_bytes = (acc_floats + total_slices * 2u) * sizeof(float);
    auto sres = ensure_qsa_split_scratch(exec, need_bytes);
    if (!sres.ok()) return Result<void>::Err(sres.error(), sres.message());
    float* split_acc_dev = sres.value();
    float* split_ml_dev = split_acc_dev + acc_floats;

    XeExecContext internal_exec = exec;
    internal_exec.auto_barrier = true;
    {
      auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_split_nvfp4_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0;
      auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, k_cache_nvfp4_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, v_cache_nvfp4_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, visible_mask_scratch_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, split_acc_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, split_ml_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_splits); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, use_mask); if (!r.ok()) return r;
      r = detail::launch_1d(internal_exec, k, base_wgs * num_splits, 64u);
      if (!r.ok()) return r;
    }
    {
      auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_reduce_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0;
      auto r = detail::set_arg(k, a++, split_acc_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, split_ml_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, gate_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, attn_pregate_out_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, attn_gated_out_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, num_splits); if (!r.ok()) return r;
      return detail::launch_1d(exec, k, T * num_q_heads * 2u, 64u);
    }
  }

  return qsa_attention_compact_nvfp4(exec, q_dev, gate_dev, k_cache_nvfp4_dev, v_cache_nvfp4_dev,
                                     nullptr, nullptr, attn_pregate_out_dev, attn_gated_out_dev,
                                     pos0, T, num_q_heads, num_kv_heads, head_dim, kpool,
                                     indexer_budget, paged);
#endif
}

Result<void> qsa_attention_compact_nvfp4(const XeExecContext& exec,
                                         const float* q_dev,
                                         const float* gate_dev,
                                         const uint8_t* k_cache_nvfp4_dev,
                                         const uint8_t* v_cache_nvfp4_dev,
                                         const uint32_t* selected_blocks_dev,
                                         const uint32_t* selected_counts_dev,
                                         float* attn_pregate_out_dev,
                                         float* attn_gated_out_dev,
                                         uint32_t pos0,
                                         uint32_t T,
                                         uint32_t num_q_heads,
                                         uint32_t num_kv_heads,
                                         uint32_t head_dim,
                                         uint32_t kpool,
                                         uint32_t indexer_budget,
                                         const PagedKvDesc& paged) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)gate_dev; (void)k_cache_nvfp4_dev; (void)v_cache_nvfp4_dev;
  (void)selected_blocks_dev; (void)selected_counts_dev; (void)attn_pregate_out_dev;
  (void)attn_gated_out_dev; (void)pos0; (void)T; (void)num_q_heads; (void)num_kv_heads;
  (void)head_dim; (void)kpool; (void)indexer_budget; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_compact_nvfp4: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (head_dim != 256u || num_kv_heads == 0u || (num_q_heads % num_kv_heads) != 0u ||
      kpool == 0u || indexer_budget < kpool) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_compact_nvfp4: invalid shape or budget");
  }
  const uint32_t use_compact = qsa_use_mask(pos0, T, kpool, indexer_budget);
  if (use_compact != 0u && (!selected_blocks_dev || !selected_counts_dev)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_attention_compact_nvfp4: null selected_blocks/counts");
  }
  const uint32_t max_blocks = indexer_budget / kpool;
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  const uint32_t gqa_group = num_q_heads / num_kv_heads;
  const uint32_t q_chunks = (gqa_group + 7u) >> 3;

  auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_prefill_nvfp4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_nvfp4_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_nvfp4_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, selected_blocks_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, selected_counts_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_pregate_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, attn_gated_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, max_blocks); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, use_compact); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * num_kv_heads * q_chunks, 64u);
#endif
}

// ============================================================================
// v1.6 Ticket 04: BF16 Gated DeltaNet, Query-Shared INT8 Verify QSA Indexer +
//                 Multi-WG Partitioned Radix Top-K, & Fused HC Mix+RMSNorm
// ============================================================================

namespace {

inline bool v16_parse_bool_env(const char* name, bool default_val) noexcept {
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0') return default_val;
  if (dn_eq_icase(v, "1") || dn_eq_icase(v, "true") || dn_eq_icase(v, "on") ||
      dn_eq_icase(v, "yes")) {
    return true;
  }
  if (dn_eq_icase(v, "0") || dn_eq_icase(v, "false") || dn_eq_icase(v, "off") ||
      dn_eq_icase(v, "no")) {
    return false;
  }
  return default_val;
}

}  // namespace

bool deltanet_state_bf16_enabled() noexcept {
  return v16_parse_bool_env("ARCJET_DN_STATE_BF16", false);
}

bool qsa_indexer_i8_verify_enabled() noexcept {
  // v1.6 Ticket 07 default ON: query-shared INT8 verify QSA indexer scored KLD 0.041365 (identical
  // to baseline), 128/128 greedy parity, and cut long-context qsa_seq (17.9 vs 20.1 ms @ 64K).
  return v16_parse_bool_env("ARCJET_QSA_INDEXER_I8_VERIFY", true);
}

bool hc_mix_norm_fused_enabled() noexcept {
  const char* v = std::getenv("ARCJET_HC_FUSE_MIX_NORM");
  if (v != nullptr && v[0] != '\0') {
    return v16_parse_bool_env("ARCJET_HC_FUSE_MIX_NORM", false);
  }
  return v16_parse_bool_env("ARCJET_HC_FUSED_Q8", false);
}

bool deltanet_bf16_supported(uint32_t T, uint32_t head_k_dim, uint32_t head_v_dim) noexcept {
  return T >= 1u && T <= kDeltaNetTapeMaxRows && head_k_dim >= 1u && head_k_dim <= 128u &&
         head_v_dim >= 64u && (head_v_dim & 63u) == 0u;
}

uint32_t qsa_radix_choose_partitions(uint32_t pos0,
                                     uint32_t T,
                                     uint32_t kpool,
                                     uint32_t indexer_budget) noexcept {
  if (T == 0u || kpool == 0u || indexer_budget < kpool) return 1u;
  const uint32_t n_pool_max = (pos0 + T) / kpool;
  const uint32_t max_top_pools = indexer_budget / kpool;
  if (n_pool_max <= max_top_pools || n_pool_max < 4096u) return 1u;
  if (n_pool_max >= 16384u) return 16u;
  return 8u;
}

uint32_t qsa_radix_effective_partitions(uint32_t pos0,
                                        uint32_t T,
                                        uint32_t kpool,
                                        uint32_t indexer_budget,
                                        uint32_t forced_partitions,
                                        bool reg_mut) noexcept {
  if (forced_partitions > 0u) {
    return (forced_partitions > 16u) ? 16u : forced_partitions;
  }
  if (reg_mut) return 16u;
  return qsa_radix_choose_partitions(pos0, T, kpool, indexer_budget);
}

bool hc_mix_collapse_rms_norm_f4_eligible(uint32_t hidden_size, uint32_t hc_count) noexcept {
  return hc_count > 0u && hidden_size > 0u && hidden_size <= 2048u && (hidden_size & 3u) == 0u;
}

Result<void> deltanet_bf16_convert_from_f32(const XeExecContext& exec,
                                            const float* src_f32_dev,
                                            uint16_t* dst_bf16_dev,
                                            uint32_t count) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)src_f32_dev; (void)dst_bf16_dev; (void)count;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_bf16_convert_from_f32: null module cache");
  }
  if (count == 0u) return Result<void>::Ok();
  if (!src_f32_dev || !dst_bf16_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_bf16_convert_from_f32: null buffer");
  }
  auto kres = exec.modules->get_kernel(kModDeltaNetBf16, "deltanet_bf16_convert_from_f32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, src_f32_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, dst_bf16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, count); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (count + 255u) / 256u, 256u);
#endif
}

Result<void> deltanet_bf16_convert_to_f32(const XeExecContext& exec,
                                          const uint16_t* src_bf16_dev,
                                          float* dst_f32_dev,
                                          uint32_t count) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)src_bf16_dev; (void)dst_f32_dev; (void)count;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_bf16_convert_to_f32: null module cache");
  }
  if (count == 0u) return Result<void>::Ok();
  if (!src_bf16_dev || !dst_f32_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_bf16_convert_to_f32: null buffer");
  }
  auto kres = exec.modules->get_kernel(kModDeltaNetBf16, "deltanet_bf16_convert_to_f32_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, src_bf16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, dst_f32_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, count); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, (count + 255u) / 256u, 256u);
#endif
}

Result<void> deltanet_bf16_decode(const XeExecContext& exec,
                                  const float* q_dev,
                                  const float* k_dev,
                                  const float* v_dev,
                                  const float* g_d_dev,
                                  const float* beta_dev,
                                  uint16_t* state_bf16_dev,
                                  float* out_dev,
                                  uint32_t num_k_heads,
                                  uint32_t head_k_dim,
                                  uint32_t num_v_heads,
                                  uint32_t head_v_dim) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)k_dev; (void)v_dev; (void)g_d_dev; (void)beta_dev;
  (void)state_bf16_dev; (void)out_dev; (void)num_k_heads; (void)head_k_dim;
  (void)num_v_heads; (void)head_v_dim;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "deltanet_bf16_decode: null module cache");
  }
  if (!deltanet_bf16_supported(1u, head_k_dim, head_v_dim) || num_k_heads == 0u ||
      num_v_heads == 0u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "deltanet_bf16_decode: unsupported shape");
  }
  if (!q_dev || !k_dev || !v_dev || !g_d_dev || !beta_dev || !state_bf16_dev || !out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "deltanet_bf16_decode: null pointer");
  }
  auto kres = exec.modules->get_kernel(kModDeltaNetBf16, "deltanet_bf16_decode_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, g_d_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_bf16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_k_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_k_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_v_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_v_dim); if (!r.ok()) return r;
  const uint32_t wgs = num_v_heads * (head_v_dim >> 6);
  return detail::launch_1d(exec, k, wgs, 32u);
#endif
}

Result<void> deltanet_bf16_verify_pingpong(const XeExecContext& exec,
                                           const float* q_dev,
                                           const float* k_dev,
                                           const float* v_dev,
                                           const float* g_d_dev,
                                           const float* beta_dev,
                                           uint16_t* state_a_bf16_dev,
                                           uint16_t* state_b_bf16_dev,
                                           uint32_t swap,
                                           float* out_dev,
                                           uint32_t T,
                                           uint32_t num_k_heads,
                                           uint32_t head_k_dim,
                                           uint32_t num_v_heads,
                                           uint32_t head_v_dim,
                                           float* tape_delta_dev,
                                           float* tape_decay_dev,
                                           uint32_t tape_rows) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_dev; (void)k_dev; (void)v_dev; (void)g_d_dev; (void)beta_dev;
  (void)state_a_bf16_dev; (void)state_b_bf16_dev; (void)swap; (void)out_dev; (void)T;
  (void)num_k_heads; (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
  (void)tape_delta_dev; (void)tape_decay_dev; (void)tape_rows;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_bf16_verify_pingpong: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (!deltanet_bf16_supported(T, head_k_dim, head_v_dim) || num_k_heads == 0u ||
      num_v_heads == 0u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "deltanet_bf16_verify_pingpong: unsupported shape");
  }
  if (!q_dev || !k_dev || !v_dev || !g_d_dev || !beta_dev || !state_a_bf16_dev ||
      !state_b_bf16_dev || !out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_bf16_verify_pingpong: null buffer");
  }
  const bool want_tape = (tape_delta_dev != nullptr) || (tape_decay_dev != nullptr);
  if (want_tape && (!tape_delta_dev || !tape_decay_dev || tape_rows < T)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_bf16_verify_pingpong: invalid tape buffers or tape_rows");
  }
  auto kres = exec.modules->get_kernel(kModDeltaNetBf16, "deltanet_bf16_verify_pingpong_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, g_d_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_a_bf16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_b_bf16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, swap); if (!r.ok()) return r;          // arg 7 (mutable)
  r = detail::set_arg(k, a++, out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T); if (!r.ok()) return r;             // arg 9 (mutable)
  r = detail::set_arg(k, a++, num_k_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_k_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_v_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_v_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_delta_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_decay_dev); if (!r.ok()) return r;
  const uint32_t wgs = num_v_heads * (head_v_dim >> 6);
  return detail::launch_1d(exec, k, wgs, 64u);
#endif
}

Result<void> deltanet_bf16_tape_replay_batch(const XeExecContext& exec,
                                             const float* k_base_dev,
                                             const float* tape_delta_base_dev,
                                             const float* tape_decay_base_dev,
                                             uint16_t* state_a_base_bf16_dev,
                                             uint16_t* state_b_base_bf16_dev,
                                             const uint64_t* layer_offsets_elems_dev,
                                             uint64_t k_layer_stride,
                                             uint64_t tape_delta_layer_stride,
                                             uint64_t tape_decay_layer_stride,
                                             uint64_t state_layer_stride,
                                             uint32_t swap,
                                             uint32_t in_place,
                                             uint32_t commit_n,
                                             uint32_t num_layers,
                                             uint32_t num_k_heads,
                                             uint32_t head_k_dim,
                                             uint32_t num_v_heads,
                                             uint32_t head_v_dim) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)k_base_dev; (void)tape_delta_base_dev; (void)tape_decay_base_dev;
  (void)state_a_base_bf16_dev; (void)state_b_base_bf16_dev; (void)layer_offsets_elems_dev;
  (void)k_layer_stride; (void)tape_delta_layer_stride; (void)tape_decay_layer_stride;
  (void)state_layer_stride; (void)swap; (void)in_place; (void)commit_n; (void)num_layers;
  (void)num_k_heads; (void)head_k_dim; (void)num_v_heads; (void)head_v_dim;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_bf16_tape_replay_batch: null module cache");
  }
  if (num_layers == 0u) return Result<void>::Ok();
  // Note: do NOT skip launch when commit_n == 0u! When in_place == 0u the kernel copies
  // S_pre -> S_dst to overwrite rejected state, and launching unconditionally preserves
  // mutable command-list ID alignment.
  if (commit_n > kDeltaNetTapeMaxRows ||
      !deltanet_bf16_supported(1u, head_k_dim, head_v_dim) || num_k_heads == 0u ||
      num_v_heads == 0u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "deltanet_bf16_tape_replay_batch: unsupported shape");
  }
  if (!state_a_base_bf16_dev || (in_place == 0u && !state_b_base_bf16_dev) ||
      (commit_n > 0u && (!k_base_dev || !tape_delta_base_dev || !tape_decay_base_dev))) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_bf16_tape_replay_batch: null buffer");
  }
  auto kres =
      exec.modules->get_kernel(kModDeltaNetBf16, "deltanet_bf16_tape_replay_batch_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, k_base_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_delta_base_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_decay_base_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_a_base_bf16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_b_base_bf16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, layer_offsets_elems_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_layer_stride); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_delta_layer_stride); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_decay_layer_stride); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_layer_stride); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, swap); if (!r.ok()) return r;          // arg 10 (mutable)
  r = detail::set_arg(k, a++, in_place); if (!r.ok()) return r;      // arg 11 (mutable)
  r = detail::set_arg(k, a++, commit_n); if (!r.ok()) return r;      // arg 12 (mutable)
  r = detail::set_arg(k, a++, num_layers); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_k_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_k_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_v_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_v_dim); if (!r.ok()) return r;
  const uint32_t wgs = num_layers * num_v_heads * (head_v_dim >> 6);
  return detail::launch_1d(exec, k, wgs, 64u);
#endif
}

Result<void> qsa_indexer_update_i8(const XeExecContext& exec,
                                   const float* idx_q_raw_dev,
                                   const float* idx_k_raw_dev,
                                   const float* idx_q_norm_dev,
                                   const float* idx_k_norm_dev,
                                   float* idx_q_out_dev,
                                   uint16_t* idx_k_raw_cache_fp16_dev,
                                   uint16_t* idx_k_pool_cache_fp16_dev,
                                   int8_t* idx_k_pool_i8_dev,
                                   uint16_t* idx_k_pool_scale_fp16_dev,
                                   uint32_t pos0,
                                   uint32_t T,
                                   uint32_t indexer_n_heads,
                                   uint32_t indexer_head_dim,
                                   uint32_t rotary_dim,
                                   float rope_theta,
                                   uint32_t kpool,
                                   float eps,
                                   const PagedKvDesc& paged,
                                   const XeMutableU32Patcher* mut_pos0,
                                   const XeMutableU32Patcher* mut_first_pool,
                                   const XeMutableU32Patcher* mut_num_new_pools) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_q_raw_dev; (void)idx_k_raw_dev; (void)idx_q_norm_dev; (void)idx_k_norm_dev;
  (void)idx_q_out_dev; (void)idx_k_raw_cache_fp16_dev; (void)idx_k_pool_cache_fp16_dev;
  (void)idx_k_pool_i8_dev; (void)idx_k_pool_scale_fp16_dev; (void)pos0; (void)T;
  (void)indexer_n_heads; (void)indexer_head_dim; (void)rotary_dim; (void)rope_theta;
  (void)kpool; (void)eps; (void)paged; (void)mut_pos0; (void)mut_first_pool;
  (void)mut_num_new_pools;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_update_i8: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (kpool == 0u || indexer_n_heads == 0u || indexer_head_dim == 0u || indexer_head_dim > 256u ||
      !idx_q_raw_dev || !idx_k_raw_dev || !idx_q_norm_dev || !idx_k_norm_dev || !idx_q_out_dev ||
      !idx_k_raw_cache_fp16_dev || !idx_k_pool_i8_dev || !idx_k_pool_scale_fp16_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_update_i8: invalid shape or null pointer");
  }
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  const bool reg_mut_pos = (mut_pos0 != nullptr && mut_pos0->active());
  const bool reg_mut_pools = (reg_mut_pos && mut_first_pool != nullptr && mut_first_pool->active() &&
                              mut_num_new_pools != nullptr && mut_num_new_pools->active());

  // T = 1 fused single-launch decode fast path (zero extra launch / barrier!)
  if (T == 1u && !reg_mut_pools) {
    auto kres =
        exec.modules->get_kernel(kModQsa, "qsa_indexer_q_kraw_kpool_i8_decode_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_i8_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_scale_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 11 (mutable)
    r = detail::set_arg(k, a++, indexer_n_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
    uint64_t cmd_id = 0ULL;
    if (reg_mut_pos) {
      auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = detail::launch_1d(exec, k, indexer_n_heads + 1u, 64u);
    if (!r.ok()) return r;
    if (reg_mut_pos) {
      return mut_pos0->register_u32(mut_pos0->user, cmd_id, 11u, mut_pos0->value_ptr);
    }
    return Result<void>::Ok();
  }

  // Multi-token path (M = 1..8 verify or arbitrary T):
  // Stage 1: Q norm + RoPE & Kraw append (forced barrier when Stage 2 runs, §2.3)
  const uint32_t old_pools = pos0 / kpool;
  const uint32_t new_pools = (pos0 + T) / kpool;
  const bool has_pool_stage = reg_mut_pools || (new_pools > old_pools);

  XeExecContext stage1_exec = exec;
  if (has_pool_stage) stage1_exec.auto_barrier = true;

  {
    const bool use_paged = (paged.page_tables_dev != nullptr);
    auto kres = exec.modules->get_kernel(
        kModQsa, use_paged ? "qsa_indexer_q_kraw_paged_kernel" : "qsa_indexer_q_kraw_fused_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev); if (!r.ok()) return r;
    if (use_paged) {
      r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    }
    const uint32_t pos0_arg_idx = a;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_n_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
    uint64_t cmd_id = 0ULL;
    if (reg_mut_pos) {
      auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = detail::launch_1d(stage1_exec, k, T * (indexer_n_heads + 1u), 64u);
    if (!r.ok()) return r;
    if (reg_mut_pos) {
      r = mut_pos0->register_u32(mut_pos0->user, cmd_id, pos0_arg_idx, mut_pos0->value_ptr);
      if (!r.ok()) return r;
    }
  }

  if (!has_pool_stage) return Result<void>::Ok();

  // Stage 2: Incremental INT8 pool builder (honors caller exec.auto_barrier on final launch)
  const uint32_t first_pool = old_pools;
  const uint32_t num_new_pools = (new_pools > old_pools) ? (new_pools - old_pools) : 0u;
  const uint32_t max_new_pools = reg_mut_pools ? ((T + kpool - 1u) / kpool + 1u) : num_new_pools;

  auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_k_pool_i8_append_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_scale_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, first_pool); if (!r.ok()) return r;      // arg 7 (mutable)
  r = detail::set_arg(k, a++, num_new_pools); if (!r.ok()) return r;   // arg 8 (mutable)
  r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
  uint64_t cmd_id = 0ULL;
  if (reg_mut_pools) {
    auto cid = mut_first_pool->next_cmd_id(mut_first_pool->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
  }
  r = detail::launch_1d(exec, k, max_new_pools, 64u);
  if (!r.ok()) return r;
  if (reg_mut_pools) {
    r = mut_first_pool->register_u32(mut_first_pool->user, cmd_id, 7u, mut_first_pool->value_ptr);
    if (!r.ok()) return r;
    r = mut_num_new_pools->register_u32(mut_num_new_pools->user, cmd_id, 8u,
                                        mut_num_new_pools->value_ptr);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

Result<void> qsa_indexer_scores_i8_verify(const XeExecContext& exec,
                                          const float* idx_q_dev,
                                          const int8_t* idx_k_pool_i8_dev,
                                          const uint16_t* idx_k_pool_scale_fp16_dev,
                                          float* idx_scores_scratch_dev,
                                          uint32_t pos0,
                                          uint32_t T,
                                          uint32_t indexer_n_heads,
                                          uint32_t indexer_head_dim,
                                          uint32_t kpool,
                                          uint32_t indexer_budget,
                                          const PagedKvDesc& paged,
                                          const XeMutableU32Patcher* mut_pos0) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_q_dev; (void)idx_k_pool_i8_dev; (void)idx_k_pool_scale_fp16_dev;
  (void)idx_scores_scratch_dev; (void)pos0; (void)T; (void)indexer_n_heads; (void)indexer_head_dim;
  (void)kpool; (void)indexer_budget; (void)paged; (void)mut_pos0;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_scores_i8_verify: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (kpool == 0u || indexer_budget < kpool || indexer_n_heads == 0u || indexer_head_dim == 0u ||
      !idx_q_dev || !idx_k_pool_i8_dev || !idx_k_pool_scale_fp16_dev || !idx_scores_scratch_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_scores_i8_verify: invalid args or null buffer");
  }
  const bool reg_mut = (mut_pos0 != nullptr && mut_pos0->active());
  const uint32_t n_pool_max = (pos0 + T) / kpool;
  const uint32_t max_top_pools = indexer_budget / kpool;
  if (!reg_mut && n_pool_max <= max_top_pools) {
    return Result<void>::Ok();
  }
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;
  // Scale WG count across Arc 140T's 8 Xe-cores (up to 64 WGs = 512 SG=8 subgroups)
  uint32_t num_wgs = reg_mut ? 64u : std::min<uint32_t>(64u, std::max<uint32_t>(8u, (n_pool_max + 63u) / 64u));

  auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_scores_i8_verify_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_q_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_scale_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_scores_scratch_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 6 (mutable)
  r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_n_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
  uint64_t cmd_id = 0ULL;
  if (reg_mut) {
    auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
  }
  r = detail::launch_1d(exec, k, num_wgs, 64u);
  if (!r.ok()) return r;
  if (reg_mut) {
    return mut_pos0->register_u32(mut_pos0->user, cmd_id, 6u, mut_pos0->value_ptr);
  }
  return Result<void>::Ok();
#endif
}

Result<void> qsa_indexer_select_compact_partitioned(const XeExecContext& exec,
                                                    const float* idx_scores_scratch_dev,
                                                    uint32_t* selected_blocks_out_dev,
                                                    uint32_t* selected_counts_out_dev,
                                                    uint32_t pos0,
                                                    uint32_t T,
                                                    uint32_t kpool,
                                                    uint32_t indexer_budget,
                                                    uint32_t forced_partitions,
                                                    const XeMutableU32Patcher* mut_pos0,
                                                    uint8_t* visible_mask_out_dev,
                                                    uint32_t visible_mask_stride) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_scores_scratch_dev; (void)selected_blocks_out_dev;
  (void)selected_counts_out_dev; (void)pos0; (void)T; (void)kpool; (void)indexer_budget;
  (void)forced_partitions; (void)mut_pos0; (void)visible_mask_out_dev; (void)visible_mask_stride;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_select_compact_partitioned: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  const bool want_compact = (selected_blocks_out_dev != nullptr || selected_counts_out_dev != nullptr);
  const bool want_mask = (visible_mask_out_dev != nullptr);
  if (kpool == 0u || indexer_budget < kpool || !idx_scores_scratch_dev ||
      (!want_compact && !want_mask) ||
      (want_compact && (!selected_blocks_out_dev || !selected_counts_out_dev))) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_select_compact_partitioned: invalid args or null ptr");
  }
  const bool reg_mut = (mut_pos0 != nullptr && mut_pos0->active());
  const uint32_t P = qsa_radix_effective_partitions(pos0, T, kpool, indexer_budget,
                                                    forced_partitions, reg_mut);

  auto launch_mut_pos0 = [&](const XeExecContext& e, ze_kernel_handle_t k, uint32_t gx,
                             uint32_t lx, uint32_t pos0_arg_idx) -> Result<void> {
    uint64_t cmd_id = 0ULL;
    if (reg_mut) {
      auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    auto r = detail::launch_1d(e, k, gx, lx);
    if (!r.ok()) return r;
    if (reg_mut) {
      return mut_pos0->register_u32(mut_pos0->user, cmd_id, pos0_arg_idx, mut_pos0->value_ptr);
    }
    return Result<void>::Ok();
  };

  // Short-context single-WG fast paths when P == 1 and output matches an existing single-WG kernel
  if (P <= 1u && want_compact && !want_mask) {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_select_compact_from_scores_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_scores_scratch_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_blocks_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_counts_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 3 (mutable)
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
    return launch_mut_pos0(exec, k, T, 256u, 3u);
  }
  if (P <= 1u && want_mask && !want_compact && visible_mask_stride == 0u) {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_select_from_scores_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_scores_scratch_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, visible_mask_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 2 (mutable)
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
    return launch_mut_pos0(exec, k, T, 256u, 2u);
  }

  // Multi-WG partitioned radix scratch layout: [part_hist | radix_state | part_counts]
  const size_t hist_u32 = static_cast<size_t>(T) * P * 2048u;
  const size_t state_u32 = static_cast<size_t>(T) * 4u;
  const size_t counts_u32 = static_cast<size_t>(T) * P * 2u;
  const size_t need_bytes = (hist_u32 + state_u32 + counts_u32 + 64u) * sizeof(uint32_t);
  auto sres = ensure_qsa_radix_scratch(exec, need_bytes, /*allow_alloc=*/false);
  if (!sres.ok()) return Result<void>::Err(sres.error(), sres.message());
  uint32_t* part_hist_dev = sres.value();
  uint32_t* radix_state_dev = part_hist_dev + hist_u32;
  uint32_t* part_counts_dev = radix_state_dev + ((state_u32 + 15u) & ~size_t{15u});

  // CODING_STANDARDS §2.3: force internal_exec.auto_barrier = true on all intermediate launches;
  // honor caller exec.auto_barrier ONLY on the final emit launch.
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  auto k_part_res = exec.modules->get_kernel(kModQsa, "qsa_radix_hist_part_kernel");
  if (!k_part_res.ok()) return Result<void>::Err(k_part_res.error(), k_part_res.message());
  auto k_red_res = exec.modules->get_kernel(kModQsa, "qsa_radix_hist_reduce_kernel");
  if (!k_red_res.ok()) return Result<void>::Err(k_red_res.error(), k_red_res.message());
  auto k_cnt_res = exec.modules->get_kernel(kModQsa, "qsa_radix_part_count_kernel");
  if (!k_cnt_res.ok()) return Result<void>::Err(k_cnt_res.error(), k_cnt_res.message());
  auto k_emit_res = exec.modules->get_kernel(kModQsa, "qsa_radix_part_emit_kernel");
  if (!k_emit_res.ok()) return Result<void>::Err(k_emit_res.error(), k_emit_res.message());

  for (uint32_t pass = 0u; pass < 3u; ++pass) {
    {
      ze_kernel_handle_t k = k_part_res.value();
      uint32_t a = 0;
      auto r = detail::set_arg(k, a++, idx_scores_scratch_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, radix_state_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, part_hist_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 3 (mutable)
      r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, P); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pass); if (!r.ok()) return r;
      r = launch_mut_pos0(internal_exec, k, T * P, 256u, 3u);
      if (!r.ok()) return r;
    }
    {
      ze_kernel_handle_t k = k_red_res.value();
      uint32_t a = 0;
      auto r = detail::set_arg(k, a++, part_hist_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, radix_state_dev); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 2 (mutable)
      r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, P); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
      r = detail::set_arg(k, a++, pass); if (!r.ok()) return r;
      r = launch_mut_pos0(internal_exec, k, T, 256u, 2u);
      if (!r.ok()) return r;
    }
  }

  {
    ze_kernel_handle_t k = k_cnt_res.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_scores_scratch_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, radix_state_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, part_counts_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 3 (mutable)
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, P); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
    r = launch_mut_pos0(internal_exec, k, T * P, 256u, 3u);
    if (!r.ok()) return r;
  }

  {
    ze_kernel_handle_t k = k_emit_res.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_scores_scratch_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, radix_state_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, part_counts_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_blocks_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_counts_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, visible_mask_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, visible_mask_stride); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 7 (mutable)
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, P); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
    return launch_mut_pos0(exec, k, T * P, 256u, 7u);
  }
#endif
}

Result<void> hc_mix_collapse_rms_norm(const XeExecContext& exec,
                                      const float* x_norm_dev,
                                      const float* gate_dev,
                                      const float* w_norm_dev,
                                      float* mixed_out_dev,
                                      float* normed_out_dev,
                                      void* a_i8_out_dev,
                                      float* a_scale_out_dev,
                                      uint32_t T,
                                      uint32_t hc_count,
                                      uint32_t hidden_size,
                                      float eps,
                                      bool apply_rms_norm) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_norm_dev; (void)gate_dev; (void)w_norm_dev; (void)mixed_out_dev;
  (void)normed_out_dev; (void)a_i8_out_dev; (void)a_scale_out_dev; (void)T; (void)hc_count;
  (void)hidden_size; (void)eps; (void)apply_rms_norm;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "hc_mix_collapse_rms_norm: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (hc_count == 0u || hidden_size == 0u || !x_norm_dev || !gate_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "hc_mix_collapse_rms_norm: invalid shape or null input");
  }
  if ((a_i8_out_dev != nullptr) != (a_scale_out_dev != nullptr)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "hc_mix_collapse_rms_norm: a_i8_out and a_scale_out must both be set or null");
  }
  const uint32_t apply_rms_u32 = apply_rms_norm ? 1u : 0u;

  if (hc_mix_collapse_rms_norm_f4_eligible(hidden_size, hc_count)) {
    auto kres = exec.modules->get_kernel(kModHcNorm, "hc_mix_collapse_rms_norm_f4_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t dim4 = hidden_size >> 2;
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, mixed_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, normed_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, a_i8_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, a_scale_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, dim4); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, apply_rms_u32); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, T, 128u);
  }

  auto kres = exec.modules->get_kernel(kModHcNorm, "hc_mix_collapse_rms_norm_generic_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mixed_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, normed_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, a_i8_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, a_scale_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hidden_size); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, apply_rms_u32); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T, 64u);
#endif
}

Result<void> hc_mix_collapse_q8(const XeExecContext& exec,
                                const float* x_norm_dev,
                                const float* gate_dev,
                                float* mixed_out_dev,
                                void* a_i8_out_dev,
                                float* a_scale_out_dev,
                                uint32_t T,
                                uint32_t hc_count,
                                uint32_t hidden_size) {
  return hc_mix_collapse_rms_norm(exec, x_norm_dev, gate_dev, /*w_norm_dev=*/nullptr,
                                  mixed_out_dev, /*normed_out_dev=*/nullptr,
                                  a_i8_out_dev, a_scale_out_dev,
                                  T, hc_count, hidden_size, /*eps=*/1e-6f,
                                  /*apply_rms_norm=*/false);
}

Result<void> hc_combine_rms_norm(const XeExecContext& exec,
                                 float* res_hc_dev,
                                 const float* y_dev,
                                 const float* inject_dev,
                                 const float* w_norm_dev,
                                 float* x_norm_dev,
                                 uint32_t* a_i8_out_dev,
                                 float* a_scale_out_dev,
                                 uint32_t T,
                                 uint32_t hc_count,
                                 uint32_t hidden_size,
                                 float eps) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)res_hc_dev; (void)y_dev; (void)inject_dev; (void)w_norm_dev; (void)x_norm_dev;
  (void)a_i8_out_dev; (void)a_scale_out_dev; (void)T; (void)hc_count; (void)hidden_size; (void)eps;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "hc_combine_rms_norm: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (!hc_mix_collapse_rms_norm_f4_eligible(hidden_size, hc_count) || !res_hc_dev || !y_dev ||
      !inject_dev || !x_norm_dev) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "hc_combine_rms_norm: unsupported shape or null buffer");
  }
  if ((a_i8_out_dev != nullptr) != (a_scale_out_dev != nullptr)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "hc_combine_rms_norm: a_i8_out and a_scale_out must both be set or null");
  }
  const uint32_t dim4 = hidden_size >> 2;
  if (a_i8_out_dev != nullptr && a_scale_out_dev != nullptr) {
    if ((hc_count != 2u && hc_count != 4u) || !w_norm_dev) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "hc_combine_rms_norm(q8): requires hc_count in {2,4} and w_norm");
    }
    auto kres = exec.modules->get_kernel(kModHcNorm, "hc_combine_norm_encode_f4_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, res_hc_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, y_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, inject_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, w_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, a_i8_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, a_scale_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, dim4); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, static_cast<const void*>(nullptr)); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, T, 256u);
  }

  auto kres = exec.modules->get_kernel(kModHcNorm, "hc_combine_rms_norm_f4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, res_hc_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, y_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inject_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, dim4); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * hc_count, 128u);
#endif
}

Result<void> shared_gate_hc_combine_rms_norm(const XeExecContext& exec,
                                             const float* x_dev,
                                             const float* w_sh_gate_scalar_dev,
                                             const float* sh_out_dev,
                                             const float* y_old_dev,
                                             float* res_hc_dev,
                                             const float* inject_dev,
                                             const float* w_norm_dev,
                                             float* x_norm_dev,
                                             uint32_t T,
                                             uint32_t hc_count,
                                             uint32_t hidden_size,
                                             float eps) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)x_dev; (void)w_sh_gate_scalar_dev; (void)sh_out_dev; (void)y_old_dev;
  (void)res_hc_dev; (void)inject_dev; (void)w_norm_dev; (void)x_norm_dev; (void)T; (void)hc_count;
  (void)hidden_size; (void)eps;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "shared_gate_hc_combine_rms_norm: null module cache");
  }
  if (T == 0u) return Result<void>::Ok();
  if (!hc_mix_collapse_rms_norm_f4_eligible(hidden_size, hc_count) || !x_dev ||
      !w_sh_gate_scalar_dev || !sh_out_dev || !y_old_dev || !res_hc_dev || !inject_dev ||
      !x_norm_dev) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "shared_gate_hc_combine_rms_norm: unsupported shape or null buffer");
  }
  auto kres = exec.modules->get_kernel(kModHcNorm, "shared_gate_hc_combine_rms_norm_f4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t dim4 = hidden_size >> 2;
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, x_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_sh_gate_scalar_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, sh_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, y_old_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, res_hc_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inject_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, w_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hc_count); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, dim4); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * hc_count, 128u);
#endif
}

bool qsa_radix_long_context_active(bool radix_enabled, uint32_t pos) noexcept {
  return radix_enabled && pos >= kQsaRadixLongContextPos;
}

bool qsa_radix_prefill_partitioned_enabled(bool radix_enabled, uint32_t pos0, uint32_t T) noexcept {
  if (!radix_enabled || T == 0u || T > kQsaRadixMaxPartitionedT) return false;
  return static_cast<uint64_t>(pos0) + static_cast<uint64_t>(T) >=
         static_cast<uint64_t>(kQsaRadixLongContextPos);
}

size_t qsa_radix_scratch_bytes(uint32_t T, uint32_t P) noexcept {
  if (T == 0u || P == 0u) return 0u;
  const uint64_t hist_u32 = static_cast<uint64_t>(T) * static_cast<uint64_t>(P) * 2048ULL;
  const uint64_t state_u32 = static_cast<uint64_t>(T) * 4ULL;
  const uint64_t counts_u32 = static_cast<uint64_t>(T) * static_cast<uint64_t>(P) * 2ULL;
  const uint64_t total = hist_u32 + state_u32 + counts_u32 + 64ULL;
  if (total > static_cast<uint64_t>(SIZE_MAX) / sizeof(uint32_t)) return 0u;
  return static_cast<size_t>(total * sizeof(uint32_t));
}

size_t qsa_radix_preallocated_bytes() noexcept { return kQsaRadixScratchInitBytes; }

uint32_t qsa_compact_split_choose_splits(uint32_t M,
                                         uint32_t num_q_heads,
                                         uint32_t num_kv_heads,
                                         uint32_t max_blocks) noexcept {
  if (M == 0u || num_q_heads == 0u || num_kv_heads == 0u || num_q_heads < num_kv_heads ||
      (num_q_heads % num_kv_heads) != 0u) {
    return 0u;
  }
  const uint32_t gqa_group = num_q_heads / num_kv_heads;
  const uint32_t q_chunks = (gqa_group + 7u) >> 3;
  const uint64_t base_wgs = static_cast<uint64_t>(M) * static_cast<uint64_t>(num_kv_heads) *
                            static_cast<uint64_t>(q_chunks);
  if (base_wgs == 0ULL) return 0u;
  constexpr uint64_t kTargetWgs = 64ULL;
  uint64_t splits = (kTargetWgs + base_wgs - 1ULL) / base_wgs;
  if (splits < 1ULL) splits = 1ULL;
  if (splits > 32ULL) splits = 32ULL;
  if (max_blocks > 0u && splits > static_cast<uint64_t>(max_blocks)) {
    splits = static_cast<uint64_t>(max_blocks);
  }
  return static_cast<uint32_t>(splits);
}

Result<QsaCompactSplitPlan> qsa_compact_split_make_plan(uint32_t pos0,
                                                        uint32_t T,
                                                        uint32_t num_q_heads,
                                                        uint32_t num_kv_heads,
                                                        uint32_t head_dim,
                                                        uint32_t kpool,
                                                        uint32_t indexer_budget,
                                                        bool reg_mut,
                                                        uint32_t forced_splits) noexcept {
  if (T == 0u || T > 8u) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_q8g32: requires T in [1, 8]");
  }
  if (head_dim != 256u) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_q8g32: requires head_dim == 256");
  }
  if (kpool != 4u || indexer_budget < kpool) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_q8g32: requires kpool == 4 and indexer_budget >= 4");
  }
  if (num_q_heads == 0u || num_kv_heads == 0u || num_q_heads < num_kv_heads ||
      (num_q_heads % num_kv_heads) != 0u) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_q8g32: invalid GQA head geometry");
  }
  if (forced_splits > 32u) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_q8g32: forced_splits must be <= 32");
  }

  const uint32_t max_blocks = indexer_budget / kpool;
  const uint32_t num_splits =
      (forced_splits > 0u)
          ? forced_splits
          : qsa_compact_split_choose_splits(T, num_q_heads, num_kv_heads, max_blocks);
  if (num_splits == 0u) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_q8g32: invalid split count");
  }

  const uint32_t gqa_group = num_q_heads / num_kv_heads;
  const uint32_t q_chunks = (gqa_group + 7u) >> 3;
  const uint64_t split_wgs_u64 = static_cast<uint64_t>(T) * static_cast<uint64_t>(num_kv_heads) *
                                 static_cast<uint64_t>(q_chunks) *
                                 static_cast<uint64_t>(num_splits);
  const uint64_t reduce_wgs_u64 =
      static_cast<uint64_t>(T) * static_cast<uint64_t>(num_q_heads) * 2ULL;
  const uint64_t total_slices = static_cast<uint64_t>(T) * static_cast<uint64_t>(num_q_heads) *
                                static_cast<uint64_t>(num_splits);
  if (split_wgs_u64 > static_cast<uint64_t>(UINT32_MAX) ||
      reduce_wgs_u64 > static_cast<uint64_t>(UINT32_MAX) ||
      total_slices > (static_cast<uint64_t>(SIZE_MAX) / (258ULL * sizeof(float)))) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_q8g32: launch geometry or scratch size overflow");
  }

  const uint64_t max_visible_pools =
      (static_cast<uint64_t>(pos0) + static_cast<uint64_t>(T)) / static_cast<uint64_t>(kpool);
  const uint32_t use_compact =
      (reg_mut || max_visible_pools > static_cast<uint64_t>(max_blocks)) ? 1u : 0u;

  QsaCompactSplitPlan plan{};
  plan.num_splits = num_splits;
  plan.split_wgs = static_cast<uint32_t>(split_wgs_u64);
  plan.split_wg_size = 128u;
  plan.reduce_wgs = static_cast<uint32_t>(reduce_wgs_u64);
  plan.reduce_wg_size = 64u;
  plan.max_blocks = max_blocks;
  plan.use_compact = use_compact;
  plan.pos0_arg_index = kQsaCompactSplitPos0ArgIndex;
  plan.scratch_bytes = static_cast<size_t>(total_slices * 258ULL * sizeof(float));
  return Result<QsaCompactSplitPlan>::Ok(plan);
}

Result<void> qsa_compact_split_with_mut_pos0(const XeMutableU32Patcher* mut_pos0,
                                             Result<void> (*launch_fn)(void* ctx),
                                             void* launch_ctx) {
  if (launch_fn == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_compact_split_with_mut_pos0: null launch callback");
  }
  const bool reg_mut = (mut_pos0 != nullptr && mut_pos0->active());
  uint64_t cmd_id = 0ULL;
  if (reg_mut) {
    auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
  }
  auto r = launch_fn(launch_ctx);
  if (!r.ok()) return r;
  if (reg_mut) {
    return mut_pos0->register_u32(mut_pos0->user, cmd_id, kQsaCompactSplitPos0ArgIndex,
                                  mut_pos0->value_ptr);
  }
  return Result<void>::Ok();
}

Result<void> qsa_flash_compact_gqa8_split_q8g32(const XeExecContext& exec,
                                                const float* q_dev,
                                                const float* gate_dev,
                                                const uint8_t* k_cache_q8g32_dev,
                                                const uint8_t* v_cache_q8g32_dev,
                                                const uint32_t* selected_blocks_dev,
                                                const uint32_t* selected_counts_dev,
                                                float* attn_pregate_out_dev,
                                                float* attn_gated_out_dev,
                                                uint32_t pos0,
                                                uint32_t T,
                                                uint32_t num_q_heads,
                                                uint32_t num_kv_heads,
                                                uint32_t head_dim,
                                                uint32_t kpool,
                                                uint32_t indexer_budget,
                                                const PagedKvDesc& paged,
                                                const XeMutableU32Patcher* mut_pos0,
                                                uint32_t forced_splits) {
  if (T == 0u) return Result<void>::Ok();
  const bool reg_mut = (mut_pos0 != nullptr && mut_pos0->active());
  auto plan_res = qsa_compact_split_make_plan(pos0, T, num_q_heads, num_kv_heads, head_dim,
                                              kpool, indexer_budget, reg_mut, forced_splits);
  if (!plan_res.ok()) {
    return Result<void>::Err(plan_res.error(), plan_res.message());
  }
  const QsaCompactSplitPlan& plan = plan_res.value();
  if (!q_dev || !gate_dev || !k_cache_q8g32_dev || !v_cache_q8g32_dev || !attn_gated_out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_flash_compact_gqa8_split_q8g32: null required buffer");
  }
  if (plan.use_compact != 0u && (!selected_blocks_dev || !selected_counts_dev)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_flash_compact_gqa8_split_q8g32: null selected_blocks/counts");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)attn_pregate_out_dev; (void)paged;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_flash_compact_gqa8_split_q8g32: null module cache");
  }

  auto sres = ensure_qsa_split_scratch(exec, plan.scratch_bytes);
  if (!sres.ok()) return Result<void>::Err(sres.error(), sres.message());
  float* split_acc_dev = sres.value();
  const size_t total_slices = static_cast<size_t>(T) * static_cast<size_t>(num_q_heads) *
                              static_cast<size_t>(plan.num_splits);
  float* split_ml_dev = split_acc_dev + total_slices * 256u;
  const uint32_t pt_offset = paged.slot_id * paged.page_table_stride;

  // CODING_STANDARDS §2.3: force auto_barrier = true on Stage 1 (internal intermediate);
  // honor caller exec.auto_barrier ONLY on Stage 2 (final reduce launch).
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_compact_gqa8_split_q8g32_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_cache_q8g32_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_cache_q8g32_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_blocks_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_counts_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_acc_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_ml_dev); if (!r.ok()) return r;
    // Arg 9 (kQsaCompactSplitPos0ArgIndex) is the mutable pos0 argument.
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, plan.max_blocks); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, plan.num_splits); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, plan.use_compact); if (!r.ok()) return r;

    struct Stage1Ctx {
      const XeExecContext* exec_ctx;
      ze_kernel_handle_t kernel;
      uint32_t gx;
      uint32_t lx;
    } stage1_ctx{&internal_exec, k, plan.split_wgs, plan.split_wg_size};
    auto launch_stage1 = [](void* p) -> Result<void> {
      const auto* c = static_cast<const Stage1Ctx*>(p);
      return detail::launch_1d(*c->exec_ctx, c->kernel, c->gx, c->lx);
    };
    r = qsa_compact_split_with_mut_pos0(mut_pos0, launch_stage1, &stage1_ctx);
    if (!r.ok()) return r;
  }

  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_reduce_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, split_acc_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_ml_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_pregate_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_gated_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, plan.num_splits); if (!r.ok()) return r;
    return detail::launch_1d(exec, k, plan.reduce_wgs, plan.reduce_wg_size);
  }
#endif
}

// ============================================================================
// v1.8 Ticket 03: TreeWY Fused HCW_LAZY DeltaNet Replay & Flush
// ============================================================================

Result<void> deltanet_tree_wy_lazy(const XeExecContext& exec,
                                   const float* q_dev,
                                   const float* k_dev,
                                   const float* v_dev,
                                   const float* g_d_dev,
                                   const float* beta_dev,
                                   float* state_a_dev,
                                   float* state_b_dev,
                                   uint32_t swap,
                                   float* out_dev,
                                   uint32_t B,
                                   uint32_t num_k_heads,
                                   uint32_t head_k_dim,
                                   uint32_t num_v_heads,
                                   uint32_t head_v_dim,
                                   float* tape_delta_dev,
                                   float* tape_decay_dev,
                                   const TreeTopologyPacked& topo,
                                   const float* prev_k_dev,
                                   const float* prev_tape_delta_dev,
                                   const float* prev_tape_decay_dev,
                                   uint32_t prev_path_lo,
                                   uint32_t prev_path_hi,
                                   uint32_t prev_commit_n,
                                   const DeltaNetTreeWyLazyMutArgs* mut_args) {
  if (!deltanet_tree_wy_supported(B, head_k_dim, head_v_dim) || num_k_heads == 0u ||
      num_v_heads == 0u || (num_v_heads % num_k_heads) != 0u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "deltanet_tree_wy_lazy: shape not supported");
  }
  if ((tape_delta_dev == nullptr) != (tape_decay_dev == nullptr)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_tree_wy_lazy: tape needs both delta and decay or neither");
  }
  if (prev_commit_n > kDeltaNetTapeMaxRows) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_tree_wy_lazy: prev_commit_n exceeds kDeltaNetTapeMaxRows");
  }
  const float* active_state = (swap != 0u && state_b_dev != nullptr) ? state_b_dev : state_a_dev;
  if (!q_dev || !k_dev || !v_dev || !g_d_dev || !beta_dev || !active_state || !out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_tree_wy_lazy: null required input/state/output buffer");
  }
  const bool mut_prev_commit =
      (mut_args != nullptr && mut_args->active() && mut_args->prev_commit_n_ptr != nullptr);
  if ((prev_commit_n > 0u || mut_prev_commit) &&
      (!prev_k_dev || !prev_tape_delta_dev || !prev_tape_decay_dev)) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "deltanet_tree_wy_lazy: non-null prev_k/prev_tape_delta/prev_tape_decay required");
  }
  if ((tape_decay_dev != nullptr && prev_tape_decay_dev == tape_decay_dev) ||
      (tape_delta_dev != nullptr && prev_tape_delta_dev == tape_delta_dev)) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "deltanet_tree_wy_lazy: prev_tape_delta/decay must not alias active tape_delta/decay");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)topo; (void)prev_path_lo; (void)prev_path_hi;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_tree_wy_lazy: null module cache");
  }
  auto kres = exec.modules->get_kernel(kModDeltaNetTape, "deltanet_tree_wy_lazy_f4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t hv4 = head_v_dim >> 2;
  const uint64_t wgs_u64 = static_cast<uint64_t>(num_v_heads) * static_cast<uint64_t>(hv4 >> 4);
  if (wgs_u64 == 0ULL || wgs_u64 > static_cast<uint64_t>(UINT32_MAX)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "deltanet_tree_wy_lazy: launch grid overflow");
  }
  const uint32_t wgs = static_cast<uint32_t>(wgs_u64);
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, g_d_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, beta_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_a_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, state_b_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, swap); if (!r.ok()) return r;          // arg 7
  r = detail::set_arg(k, a++, out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, B); if (!r.ok()) return r;             // arg 9
  r = detail::set_arg(k, a++, num_k_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_k_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_v_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, hv4); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_delta_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, tape_decay_dev); if (!r.ok()) return r;
  for (uint32_t i = 0u; i < 8u; ++i) {
    r = detail::set_arg(k, a++, topo.anc_packed[i]);                 // args 16..23
    if (!r.ok()) return r;
  }
  r = detail::set_arg(k, a++, topo.parent_lo); if (!r.ok()) return r;     // arg 24
  r = detail::set_arg(k, a++, topo.parent_hi); if (!r.ok()) return r;     // arg 25
  r = detail::set_arg(k, a++, prev_k_dev); if (!r.ok()) return r;         // arg 26
  r = detail::set_arg(k, a++, prev_tape_delta_dev); if (!r.ok()) return r;// arg 27
  r = detail::set_arg(k, a++, prev_tape_decay_dev); if (!r.ok()) return r;// arg 28
  r = detail::set_arg(k, a++, prev_path_lo); if (!r.ok()) return r;       // arg 29
  r = detail::set_arg(k, a++, prev_path_hi); if (!r.ok()) return r;       // arg 30
  r = detail::set_arg(k, a++, prev_commit_n); if (!r.ok()) return r;      // arg 31

  const bool reg_mut = (mut_args != nullptr && mut_args->active());
  uint64_t cmd_id = 0ULL;
  if (reg_mut) {
    auto cid = mut_args->next_cmd_id(mut_args->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
  }
  r = detail::launch_1d(exec, k, wgs, 64u);
  if (!r.ok()) return r;
  if (reg_mut) {
    auto reg_one = [&](uint32_t idx, const uint32_t* ptr) -> Result<void> {
      if (ptr == nullptr) return Result<void>::Ok();
      return mut_args->register_u32(mut_args->user, cmd_id, idx, ptr);
    };
    r = reg_one(kDeltaNetTreeWyLazySwapArgIndex, mut_args->swap_ptr); if (!r.ok()) return r;
    r = reg_one(kDeltaNetTreeWyLazyBArgIndex, mut_args->b_ptr); if (!r.ok()) return r;
    for (uint32_t i = 0u; i < 8u; ++i) {
      r = reg_one(kDeltaNetTreeWyLazyAnc0ArgIndex + i, mut_args->anc_packed_ptrs[i]);
      if (!r.ok()) return r;
    }
    r = reg_one(kDeltaNetTreeWyLazyParentLoArgIndex, mut_args->parent_lo_ptr);
    if (!r.ok()) return r;
    r = reg_one(kDeltaNetTreeWyLazyParentHiArgIndex, mut_args->parent_hi_ptr);
    if (!r.ok()) return r;
    r = reg_one(kDeltaNetTreeWyLazyPrevPathLoArgIndex, mut_args->prev_path_lo_ptr);
    if (!r.ok()) return r;
    r = reg_one(kDeltaNetTreeWyLazyPrevPathHiArgIndex, mut_args->prev_path_hi_ptr);
    if (!r.ok()) return r;
    r = reg_one(kDeltaNetTreeWyLazyPrevCommitNArgIndex, mut_args->prev_commit_n_ptr);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

Result<void> flush_lazy_deltanet_commit(const XeExecContext& exec,
                                        const float* prev_k_dev,
                                        const float* prev_tape_delta_dev,
                                        const float* prev_tape_decay_dev,
                                        float* state_a_dev,
                                        float* state_b_dev,
                                        uint32_t swap,
                                        uint32_t prev_path_lo,
                                        uint32_t prev_path_hi,
                                        uint32_t prev_commit_n,
                                        uint32_t num_k_heads,
                                        uint32_t head_k_dim,
                                        uint32_t num_v_heads,
                                        uint32_t head_v_dim,
                                        uint32_t* pending_commit_n_out) {
  if (prev_commit_n == 0u) {
    if (pending_commit_n_out != nullptr) *pending_commit_n_out = 0u;
    return Result<void>::Ok();
  }
  if (prev_commit_n > kDeltaNetTapeMaxRows) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "flush_lazy_deltanet_commit: prev_commit_n exceeds max tape rows");
  }
  if (!deltanet_tree_wy_supported(prev_commit_n, head_k_dim, head_v_dim) || num_k_heads == 0u ||
      num_v_heads == 0u || (num_v_heads % num_k_heads) != 0u) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "flush_lazy_deltanet_commit: shape not supported");
  }
  const float* active_state = (swap != 0u && state_b_dev != nullptr) ? state_b_dev : state_a_dev;
  if (!prev_k_dev || !prev_tape_delta_dev || !prev_tape_decay_dev || !active_state) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "flush_lazy_deltanet_commit: null tape or state buffer");
  }
  auto r = deltanet_tape_tree_commit(exec, prev_k_dev, prev_tape_delta_dev, prev_tape_decay_dev,
                                     state_a_dev, state_b_dev, swap, prev_path_lo, prev_path_hi,
                                     prev_commit_n, num_k_heads, head_k_dim, num_v_heads,
                                     head_v_dim);
  if (r.ok() && pending_commit_n_out != nullptr) {
    *pending_commit_n_out = 0u;
  }
  return r;
}

// ============================================================================
// v1.8 Ticket 03: Tree-Aware Compact Split-S 200K QSA & Dynamic `comp_k` Scoring
// ============================================================================

Result<QsaCompactSplitPlan> qsa_compact_split_tree_make_plan(uint32_t pos0,
                                                             uint32_t B,
                                                             uint32_t num_q_heads,
                                                             uint32_t num_kv_heads,
                                                             uint32_t head_dim,
                                                             uint32_t kpool,
                                                             uint32_t indexer_budget,
                                                             bool reg_mut,
                                                             bool include_tree_pools,
                                                             uint32_t forced_splits) noexcept {
  if (B == 0u || B > kDeltaNetTapeMaxRows) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_tree_q8g32: requires B in [1, 16]");
  }
  if (head_dim != 256u) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_tree_q8g32: requires head_dim == 256");
  }
  if (kpool != 4u || indexer_budget < kpool) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_tree_q8g32: requires kpool == 4 and indexer_budget >= 4");
  }
  if (num_q_heads == 0u || num_kv_heads == 0u || num_q_heads < num_kv_heads ||
      (num_q_heads % num_kv_heads) != 0u) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_tree_q8g32: invalid GQA head geometry");
  }
  if (forced_splits > 32u) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_tree_q8g32: forced_splits must be <= 32");
  }

  // CODING_STANDARDS §1.5: keep split scratch strictly inside the 2 MiB buffer pre-sized in
  // seq::init() so steady-state tree verify NEVER triggers a raw zeMemAllocDevice reallocation.
  constexpr uint64_t kPreSizedSplitScratchBudgetBytes = 2ULL * 1024ULL * 1024ULL;
  const uint64_t bytes_per_split =
      static_cast<uint64_t>(B) * static_cast<uint64_t>(num_q_heads) * 258ULL * sizeof(float);
  if (bytes_per_split == 0ULL || bytes_per_split > kPreSizedSplitScratchBudgetBytes) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_tree_q8g32: head geometry exceeds 2 MiB split scratch budget");
  }
  const uint32_t max_budget_splits = static_cast<uint32_t>(
      std::min<uint64_t>(32ULL, kPreSizedSplitScratchBudgetBytes / bytes_per_split));
  if (forced_splits > max_budget_splits) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_tree_q8g32: forced_splits exceeds 2 MiB split scratch budget");
  }

  const uint32_t max_blocks = indexer_budget / kpool;
  const uint32_t bt_cap = (B >= 2u) ? 2u : 1u;
  const uint32_t split_wg_size = (bt_cap == 2u) ? 256u : 128u;
  const uint32_t t_tiles = (B + bt_cap - 1u) / bt_cap;

  const uint64_t max_visible_tokens =
      static_cast<uint64_t>(pos0) + static_cast<uint64_t>(B);
  const uint64_t eff_pools =
      include_tree_pools ? (max_visible_tokens / static_cast<uint64_t>(kpool))
                         : (static_cast<uint64_t>(pos0) / static_cast<uint64_t>(kpool));
  const bool need_compact = reg_mut || (eff_pools > static_cast<uint64_t>(max_blocks));
  const uint32_t use_compact = need_compact ? (include_tree_pools ? 2u : 1u) : 0u;

  // At short non-mutable context (use_compact == 0), bound automatic splits by the actual physical
  // 4-token KV block count so short prompts never launch empty split WGs or excess reduce slices.
  uint32_t cap_blocks = max_blocks;
  if (!reg_mut && use_compact == 0u) {
    const uint64_t phys_blocks = (max_visible_tokens + 3ULL) >> 2;
    cap_blocks = static_cast<uint32_t>(
        std::max<uint64_t>(1ULL, std::min<uint64_t>(phys_blocks, max_blocks)));
  }

  const uint32_t num_splits =
      (forced_splits > 0u)
          ? forced_splits
          : std::min(qsa_compact_split_choose_splits(t_tiles, num_q_heads, num_kv_heads, cap_blocks),
                     max_budget_splits);
  if (num_splits == 0u) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_tree_q8g32: invalid split count");
  }

  const uint32_t gqa_group = num_q_heads / num_kv_heads;
  const uint32_t q_chunks = (gqa_group + 7u) >> 3;
  const uint64_t split_wgs_u64 = static_cast<uint64_t>(t_tiles) *
                                 static_cast<uint64_t>(num_kv_heads) *
                                 static_cast<uint64_t>(q_chunks) *
                                 static_cast<uint64_t>(num_splits);
  const uint64_t reduce_wgs_u64 =
      static_cast<uint64_t>(B) * static_cast<uint64_t>(num_q_heads) * 2ULL;
  const uint64_t total_slices = static_cast<uint64_t>(B) * static_cast<uint64_t>(num_q_heads) *
                                static_cast<uint64_t>(num_splits);
  if (split_wgs_u64 > static_cast<uint64_t>(UINT32_MAX) ||
      reduce_wgs_u64 > static_cast<uint64_t>(UINT32_MAX) ||
      total_slices > (static_cast<uint64_t>(SIZE_MAX) / (258ULL * sizeof(float)))) {
    return Result<QsaCompactSplitPlan>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_flash_compact_gqa8_split_tree_q8g32: launch geometry or scratch size overflow");
  }

  QsaCompactSplitPlan plan{};
  plan.num_splits = num_splits;
  plan.split_wgs = static_cast<uint32_t>(split_wgs_u64);
  plan.split_wg_size = split_wg_size;
  plan.reduce_wgs = static_cast<uint32_t>(reduce_wgs_u64);
  plan.reduce_wg_size = 64u;
  plan.max_blocks = max_blocks;
  plan.use_compact = use_compact;
  plan.pos0_arg_index = kQsaCompactSplitTreePos0ArgIndex;
  plan.scratch_bytes = static_cast<size_t>(total_slices * 258ULL * sizeof(float));
  return Result<QsaCompactSplitPlan>::Ok(plan);
}

namespace {

Result<uint32_t> checked_paged_pt_offset(const PagedKvDesc& paged) noexcept {
  if (paged.page_tables_dev == nullptr) return Result<uint32_t>::Ok(0u);
  const uint64_t off =
      static_cast<uint64_t>(paged.slot_id) * static_cast<uint64_t>(paged.page_table_stride);
  if (off > static_cast<uint64_t>(UINT32_MAX)) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "seq: paged KV page_table offset overflow");
  }
  return Result<uint32_t>::Ok(static_cast<uint32_t>(off));
}

Result<void> launch_with_qsa_tree_mut_args(const XeExecContext& exec_ctx,
                                           void* kernel_raw,
                                           uint32_t gx,
                                           uint32_t lx,
                                           const QsaTreeMutArgs* mut_args,
                                           uint32_t pos0_idx,
                                           uint32_t b_idx,
                                           uint32_t anc0_idx,
                                           uint32_t use_compact_idx = UINT32_MAX) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec_ctx; (void)kernel_raw; (void)gx; (void)lx; (void)mut_args;
  (void)pos0_idx; (void)b_idx; (void)anc0_idx; (void)use_compact_idx;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const bool reg_mut = (mut_args != nullptr && mut_args->active());
  uint64_t cmd_id = 0ULL;
  if (reg_mut) {
    auto cid = mut_args->next_cmd_id(mut_args->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
  }
  auto r = detail::launch_1d(exec_ctx, static_cast<ze_kernel_handle_t>(kernel_raw), gx, lx);
  if (!r.ok()) return r;
  if (reg_mut) {
    if (mut_args->pos0_ptr != nullptr && pos0_idx != UINT32_MAX) {
      r = mut_args->register_u32(mut_args->user, cmd_id, pos0_idx, mut_args->pos0_ptr);
      if (!r.ok()) return r;
    }
    if (mut_args->b_ptr != nullptr && b_idx != UINT32_MAX) {
      r = mut_args->register_u32(mut_args->user, cmd_id, b_idx, mut_args->b_ptr);
      if (!r.ok()) return r;
    }
    if (mut_args->use_compact_ptr != nullptr && use_compact_idx != UINT32_MAX) {
      r = mut_args->register_u32(mut_args->user, cmd_id, use_compact_idx,
                                 mut_args->use_compact_ptr);
      if (!r.ok()) return r;
    }
    if (anc0_idx != UINT32_MAX) {
      for (uint32_t i = 0u; i < 8u; ++i) {
        if (mut_args->anc_packed_ptrs[i] != nullptr) {
          r = mut_args->register_u32(mut_args->user, cmd_id, anc0_idx + i,
                                     mut_args->anc_packed_ptrs[i]);
          if (!r.ok()) return r;
        }
      }
    }
  }
  return Result<void>::Ok();
#endif
}

}  // namespace

Result<void> qsa_indexer_scores_i8_tree(const XeExecContext& exec,
                                        const float* idx_q_dev,
                                        const int8_t* idx_k_pool_i8_dev,
                                        const uint16_t* idx_k_pool_scale_fp16_dev,
                                        const uint16_t* idx_k_raw_cache_fp16_dev,
                                        const float* idx_k_norm_dev,
                                        float* idx_scores_scratch_dev,
                                        uint32_t pos0,
                                        uint32_t B,
                                        uint32_t indexer_n_heads,
                                        uint32_t indexer_head_dim,
                                        uint32_t rotary_dim,
                                        float rope_theta,
                                        const uint32_t anc_packed[8],
                                        uint32_t kpool,
                                        uint32_t indexer_budget,
                                        float eps,
                                        bool include_tree_pools,
                                        const PagedKvDesc& paged,
                                        const QsaTreeMutArgs* mut_args) {
  if (B == 0u) return Result<void>::Ok();
  if (B > kDeltaNetTapeMaxRows || anc_packed == nullptr || kpool == 0u ||
      indexer_budget < kpool || indexer_n_heads == 0u || indexer_head_dim == 0u ||
      indexer_head_dim > 256u || !idx_q_dev || !idx_k_pool_i8_dev ||
      !idx_k_pool_scale_fp16_dev || !idx_scores_scratch_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_scores_i8_tree: invalid shape or null buffer");
  }
  if (include_tree_pools && (!idx_k_raw_cache_fp16_dev || !idx_k_norm_dev)) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_indexer_scores_i8_tree: idx_k_raw_cache_fp16 and idx_k_norm required when include_tree_pools=true");
  }
  if (paged.page_tables_dev != nullptr && kpool != 4u) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_indexer_scores_i8_tree: 64-token paged KV requires kpool == 4");
  }
  const bool reg_mut = (mut_args != nullptr && mut_args->active());
  const uint64_t max_pools =
      include_tree_pools
          ? ((static_cast<uint64_t>(pos0) + static_cast<uint64_t>(B)) / static_cast<uint64_t>(kpool))
          : (static_cast<uint64_t>(pos0) / static_cast<uint64_t>(kpool));
  const uint32_t max_top_pools = indexer_budget / kpool;
  if (!reg_mut && max_pools <= static_cast<uint64_t>(max_top_pools)) {
    return Result<void>::Ok();
  }
  auto pt_res = checked_paged_pt_offset(paged);
  if (!pt_res.ok()) return Result<void>::Err(pt_res.error(), pt_res.message());
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)rotary_dim; (void)rope_theta; (void)eps;
  (void)&launch_with_qsa_tree_mut_args;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_scores_i8_tree: null module cache");
  }
  const uint32_t pt_offset = pt_res.value();
  const uint32_t committed_pools = pos0 / kpool;
  const uint32_t num_wgs =
      reg_mut ? 64u : std::min<uint32_t>(64u, std::max<uint32_t>(8u, (committed_pools + 63u) / 64u));

  // CODING_STANDARDS §2.3: force internal_exec.auto_barrier = true on intermediate Stage 1 when
  // Stage 2 (dynamic tree-overlapping comp_k blocks) follows.
  XeExecContext stage1_exec = exec;
  if (include_tree_pools) stage1_exec.auto_barrier = true;

  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_scores_i8_tree_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_i8_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_scale_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_scores_scratch_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 6
    r = detail::set_arg(k, a++, B); if (!r.ok()) return r;     // arg 7
    r = detail::set_arg(k, a++, indexer_n_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
    for (uint32_t i = 0u; i < 8u; ++i) {
      r = detail::set_arg(k, a++, anc_packed[i]);              // args 12..19
      if (!r.ok()) return r;
    }
    r = launch_with_qsa_tree_mut_args(stage1_exec, k, num_wgs, 64u, mut_args, 6u, 7u, 12u);
    if (!r.ok()) return r;
  }

  if (!include_tree_pools) return Result<void>::Ok();

  const uint32_t max_overlap_blocks = (kDeltaNetTapeMaxRows / kpool) + 1u;
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_scores_tree_overlap_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_q_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_scores_scratch_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 6
  r = detail::set_arg(k, a++, B); if (!r.ok()) return r;     // arg 7
  r = detail::set_arg(k, a++, indexer_n_heads); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
  for (uint32_t i = 0u; i < 8u; ++i) {
    r = detail::set_arg(k, a++, anc_packed[i]);              // args 15..22
    if (!r.ok()) return r;
  }
  return launch_with_qsa_tree_mut_args(exec, k, B * max_overlap_blocks, 64u, mut_args, 6u, 7u, 15u);
#endif
}

Result<void> qsa_indexer_select_compact_tree(const XeExecContext& exec,
                                             const float* idx_scores_scratch_dev,
                                             uint32_t* selected_blocks_out_dev,
                                             uint32_t* selected_counts_out_dev,
                                             uint32_t pos0,
                                             uint32_t B,
                                             const uint32_t anc_packed[8],
                                             uint32_t kpool,
                                             uint32_t indexer_budget,
                                             bool include_tree_pools,
                                             const QsaTreeMutArgs* mut_args) {
  if (B == 0u) return Result<void>::Ok();
  if (B > kDeltaNetTapeMaxRows || anc_packed == nullptr || kpool == 0u ||
      indexer_budget < kpool || !idx_scores_scratch_dev || !selected_blocks_out_dev ||
      !selected_counts_out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_select_compact_tree: invalid shape or null buffer");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)pos0; (void)include_tree_pools; (void)mut_args;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_select_compact_tree: null module cache");
  }
  auto kres =
      exec.modules->get_kernel(kModQsa, "qsa_indexer_select_compact_tree_from_scores_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t inc_u32 = include_tree_pools ? 1u : 0u;
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_scores_scratch_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, selected_blocks_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, selected_counts_out_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 3
  r = detail::set_arg(k, a++, B); if (!r.ok()) return r;     // arg 4
  r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, indexer_budget); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, inc_u32); if (!r.ok()) return r;
  for (uint32_t i = 0u; i < 8u; ++i) {
    r = detail::set_arg(k, a++, anc_packed[i]);              // args 8..15
    if (!r.ok()) return r;
  }
  return launch_with_qsa_tree_mut_args(exec, k, B, 256u, mut_args, 3u, 4u, 8u);
#endif
}

Result<void> qsa_flash_compact_gqa8_split_tree_q8g32(const XeExecContext& exec,
                                                     const float* q_dev,
                                                     const float* gate_dev,
                                                     const uint8_t* k_cache_q8g32_dev,
                                                     const uint8_t* v_cache_q8g32_dev,
                                                     const uint32_t* selected_blocks_dev,
                                                     const uint32_t* selected_counts_dev,
                                                     float* attn_pregate_out_dev,
                                                     float* attn_gated_out_dev,
                                                     uint32_t pos0,
                                                     uint32_t B,
                                                     uint32_t num_q_heads,
                                                     uint32_t num_kv_heads,
                                                     const uint32_t anc_packed[8],
                                                     uint32_t head_dim,
                                                     uint32_t kpool,
                                                     uint32_t indexer_budget,
                                                     bool include_tree_pools,
                                                     const PagedKvDesc& paged,
                                                     const QsaTreeMutArgs* mut_args,
                                                     uint32_t forced_splits) {
  if (B == 0u) return Result<void>::Ok();
  if (anc_packed == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_flash_compact_gqa8_split_tree_q8g32: null anc_packed");
  }
  const bool reg_mut = (mut_args != nullptr && mut_args->active());
  auto plan_res = qsa_compact_split_tree_make_plan(pos0, B, num_q_heads, num_kv_heads, head_dim,
                                                   kpool, indexer_budget, reg_mut,
                                                   include_tree_pools, forced_splits);
  if (!plan_res.ok()) {
    return Result<void>::Err(plan_res.error(), plan_res.message());
  }
  const QsaCompactSplitPlan& plan = plan_res.value();
  if (!q_dev || !gate_dev || !k_cache_q8g32_dev || !v_cache_q8g32_dev || !attn_gated_out_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_flash_compact_gqa8_split_tree_q8g32: null required buffer");
  }
  if (plan.use_compact != 0u && (!selected_blocks_dev || !selected_counts_dev)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_flash_compact_gqa8_split_tree_q8g32: null selected_blocks/counts");
  }
  auto pt_res = checked_paged_pt_offset(paged);
  if (!pt_res.ok()) return Result<void>::Err(pt_res.error(), pt_res.message());
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)attn_pregate_out_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_flash_compact_gqa8_split_tree_q8g32: null module cache");
  }
  auto sres = ensure_qsa_split_scratch(exec, plan.scratch_bytes);
  if (!sres.ok()) return Result<void>::Err(sres.error(), sres.message());
  float* split_acc_dev = sres.value();
  const size_t total_slices = static_cast<size_t>(B) * static_cast<size_t>(num_q_heads) *
                              static_cast<size_t>(plan.num_splits);
  float* split_ml_dev = split_acc_dev + total_slices * 256u;
  const uint32_t pt_offset = pt_res.value();

  // CODING_STANDARDS §2.3: force internal_exec.auto_barrier = true on Stage 1; honor caller
  // exec.auto_barrier ONLY on Stage 2 (final reduce launch).
  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;

  {
    auto kres =
        exec.modules->get_kernel(kModQsa, "qsa_flash_compact_gqa8_split_tree_q8g32_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, q_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, k_cache_q8g32_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_cache_q8g32_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_blocks_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, selected_counts_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_acc_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_ml_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 9
    r = detail::set_arg(k, a++, B); if (!r.ok()) return r;     // arg 10
    r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, num_kv_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, plan.max_blocks); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, plan.num_splits); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, plan.use_compact); if (!r.ok()) return r;
    for (uint32_t i = 0u; i < 8u; ++i) {
      r = detail::set_arg(k, a++, anc_packed[i]);              // args 16..23
      if (!r.ok()) return r;
    }
    r = launch_with_qsa_tree_mut_args(internal_exec, k, plan.split_wgs, plan.split_wg_size,
                                      mut_args, kQsaCompactSplitTreePos0ArgIndex,
                                      kQsaCompactSplitTreeBArgIndex,
                                      kQsaCompactSplitTreeAnc0ArgIndex,
                                      kQsaCompactSplitTreeUseCompactArgIndex);
    if (!r.ok()) return r;
  }

  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_flash_decode_gqa8_reduce_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, split_acc_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, split_ml_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, gate_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_pregate_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, attn_gated_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, B); if (!r.ok()) return r;  // arg 5
    r = detail::set_arg(k, a++, num_q_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, plan.num_splits); if (!r.ok()) return r;
    return launch_with_qsa_tree_mut_args(exec, k, plan.reduce_wgs, plan.reduce_wg_size, mut_args,
                                         UINT32_MAX, 5u, UINT32_MAX);
  }
#endif
}

QsaTreePoolCommitSpan qsa_tree_commit_pool_span(uint32_t pos0,
                                                uint32_t commit_n,
                                                uint32_t kpool) noexcept {
  QsaTreePoolCommitSpan out{};
  if (kpool == 0u) return out;
  const uint64_t old_pools = static_cast<uint64_t>(pos0) / static_cast<uint64_t>(kpool);
  const uint64_t new_pools =
      (static_cast<uint64_t>(pos0) + static_cast<uint64_t>(commit_n)) /
      static_cast<uint64_t>(kpool);
  out.first_pool = static_cast<uint32_t>(old_pools);
  out.num_new_pools = (commit_n > 0u && new_pools > old_pools)
                          ? static_cast<uint32_t>(new_pools - old_pools)
                          : 0u;
  out.max_new_pools = (kDeltaNetTapeMaxRows / kpool) + 1u;
  return out;
}

Result<void> qsa_tree_kv_and_pool_i8_commit(const XeExecContext& exec,
                                            void* k_cache_dev,
                                            void* v_cache_dev,
                                            uint16_t* idx_k_raw_cache_fp16_dev,
                                            const float* idx_k_norm_dev,
                                            uint16_t* idx_k_pool_cache_fp16_dev,
                                            int8_t* idx_k_pool_i8_dev,
                                            uint16_t* idx_k_pool_scale_fp16_dev,
                                            uint32_t pos0,
                                            uint32_t path_lo,
                                            uint32_t path_hi,
                                            uint32_t commit_n,
                                            uint32_t kv_row_bytes,
                                            uint32_t indexer_head_dim,
                                            uint32_t rotary_dim,
                                            float rope_theta,
                                            uint32_t kpool,
                                            float eps,
                                            const PagedKvDesc& paged,
                                            const QsaTreeCommitMutArgs* mut_args) {
  if (commit_n > kDeltaNetTapeMaxRows || (kv_row_bytes & 3u) != 0u || kv_row_bytes == 0u ||
      kpool == 0u || indexer_head_dim == 0u || indexer_head_dim > 256u || !k_cache_dev ||
      !v_cache_dev || !idx_k_raw_cache_fp16_dev || !idx_k_norm_dev || !idx_k_pool_i8_dev ||
      !idx_k_pool_scale_fp16_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_tree_kv_and_pool_i8_commit: invalid args or null buffer");
  }
  if (paged.page_tables_dev != nullptr && kpool != 4u) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "qsa_tree_kv_and_pool_i8_commit: 64-token paged KV requires kpool == 4");
  }
  auto pt_res = checked_paged_pt_offset(paged);
  if (!pt_res.ok()) return Result<void>::Err(pt_res.error(), pt_res.message());
  const bool mut_compact = (mut_args != nullptr && mut_args->active_compact());
  const bool mut_pools = (mut_args != nullptr && mut_args->active_pools());
  if (commit_n == 0u && !mut_compact && !mut_pools) {
    return Result<void>::Ok();
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_k_pool_cache_fp16_dev; (void)pos0; (void)path_lo; (void)path_hi;
  (void)rotary_dim; (void)rope_theta; (void)eps;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_tree_kv_and_pool_i8_commit: null module cache");
  }
  const uint32_t pt_offset = pt_res.value();
  const QsaTreePoolCommitSpan span = qsa_tree_commit_pool_span(pos0, commit_n, kpool);
  const bool run_pool_stage = (span.num_new_pools > 0u) || mut_pools;

  // CODING_STANDARDS §2.3: force internal_exec.auto_barrier = true on Stage 1 when Stage 2 runs.
  XeExecContext stage1_exec = exec;
  if (run_pool_stage) stage1_exec.auto_barrier = true;

  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_tree_kv_compact_paged_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t kv_row_u32 = kv_row_bytes >> 2;
    const uint32_t max_cols = std::max(kv_row_u32, indexer_head_dim);
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, k_cache_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, v_cache_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;      // arg 5
    r = detail::set_arg(k, a++, path_lo); if (!r.ok()) return r;   // arg 6
    r = detail::set_arg(k, a++, path_hi); if (!r.ok()) return r;   // arg 7
    r = detail::set_arg(k, a++, commit_n); if (!r.ok()) return r;  // arg 8
    r = detail::set_arg(k, a++, kv_row_u32); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;

    uint64_t cmd_id = 0ULL;
    if (mut_compact) {
      auto cid = mut_args->next_cmd_id(mut_args->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = detail::launch_1d(stage1_exec, k, (max_cols + 63u) / 64u, 64u);
    if (!r.ok()) return r;
    if (mut_compact) {
      if (mut_args->pos0_ptr) {
        r = mut_args->register_u32(mut_args->user, cmd_id, kQsaTreeKvCompactPagedPos0ArgIndex,
                                   mut_args->pos0_ptr);
        if (!r.ok()) return r;
      }
      if (mut_args->path_lo_ptr) {
        r = mut_args->register_u32(mut_args->user, cmd_id, kQsaTreeKvCompactPagedPathLoArgIndex,
                                   mut_args->path_lo_ptr);
        if (!r.ok()) return r;
      }
      if (mut_args->path_hi_ptr) {
        r = mut_args->register_u32(mut_args->user, cmd_id, kQsaTreeKvCompactPagedPathHiArgIndex,
                                   mut_args->path_hi_ptr);
        if (!r.ok()) return r;
      }
      if (mut_args->commit_n_ptr) {
        r = mut_args->register_u32(mut_args->user, cmd_id, kQsaTreeKvCompactPagedCommitNArgIndex,
                                   mut_args->commit_n_ptr);
        if (!r.ok()) return r;
      }
    }
  }

  if (!run_pool_stage) return Result<void>::Ok();

  const uint32_t pool_wgs = mut_pools ? span.max_new_pools : span.num_new_pools;
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_k_pool_i8_append_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_scale_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, paged.page_tables_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pt_offset); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, span.first_pool); if (!r.ok()) return r;     // arg 7
  r = detail::set_arg(k, a++, span.num_new_pools); if (!r.ok()) return r;  // arg 8
  r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;

  uint64_t cmd_id = 0ULL;
  if (mut_pools) {
    auto cid = mut_args->next_cmd_id(mut_args->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
  }
  r = detail::launch_1d(exec, k, pool_wgs, 64u);
  if (!r.ok()) return r;
  if (mut_pools) {
    if (mut_args->first_pool_ptr) {
      r = mut_args->register_u32(mut_args->user, cmd_id, 7u, mut_args->first_pool_ptr);
      if (!r.ok()) return r;
    }
    if (mut_args->num_new_pools_ptr) {
      r = mut_args->register_u32(mut_args->user, cmd_id, 8u, mut_args->num_new_pools_ptr);
      if (!r.ok()) return r;
    }
  }
  return Result<void>::Ok();
#endif
}

// ============================================================================
// V06 (branch vision/v06-mrope): 3-axis (T, H, W) interleaved M-RoPE dispatch.
//
// The legacy entry points above are untouched: same kernels, same arguments.
// These select the `*_mrope` twins added at the end of `qsa_fused.cl`.
// ============================================================================

namespace {

/// Named error for a rotating kernel that has no 3-axis twin because production
/// cannot reach it. Returning this is deliberate: silently rotating with the row
/// index would produce a plausible but wrong answer.
Result<void> mrope_unreached(const char* variant) {
  return Result<void>::Err(
      ErrorCode::UNSUPPORTED,
      std::string(variant) +
          ": no 3-axis mrope kernel (unreached under the production settings: "
          "ARCJET_KV_QUANT=q8g32, paged KV off, ARCJET_QSA_INDEXER_I8=1, tree/TreeWY off, "
          "HISA off)");
}

bool mrope_section_ok(uint32_t sec_h, uint32_t sec_w) {
  // The kernels compute `3 * section`; keep it inside uint32.
  return sec_h <= 0x55555555u && sec_w <= 0x55555555u;
}

}  // namespace

Result<void> qsa_prepare_qkv_q8g32_mrope(const XeExecContext& exec,
                                         const float* q_gate_raw_dev,
                                         const float* k_raw_dev,
                                         const float* v_raw_dev,
                                         const float* q_norm_dev,
                                         const float* k_norm_dev,
                                         float* q_out_dev,
                                         float* gate_out_dev,
                                         uint8_t* k_cache_q8g32_dev,
                                         uint8_t* v_cache_q8g32_dev,
                                         float* debug_q_normed_dev,
                                         float* debug_k_normed_dev,
                                         uint32_t pos0,
                                         uint32_t T,
                                         uint32_t num_q_heads,
                                         uint32_t num_kv_heads,
                                         uint32_t head_dim,
                                         uint32_t rotary_dim,
                                         float rope_theta,
                                         float eps,
                                         const uint32_t* pos3_dev,
                                         uint32_t mrope_sec_h,
                                         uint32_t mrope_sec_w) {
  if (pos3_dev == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_prepare_qkv_q8g32_mrope: null pos3 device buffer");
  }
  if (T == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_prepare_qkv_q8g32_mrope: T must be >= 1");
  }
  if ((head_dim % 32u) != 0u || head_dim == 0u || head_dim > 256u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_prepare_qkv_q8g32_mrope requires head_dim in {32..256} "
                             "multiple of 32");
  }
  if (!mrope_section_ok(mrope_sec_h, mrope_sec_w)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_prepare_qkv_q8g32_mrope: mrope_section overflows 3 * section");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)q_gate_raw_dev; (void)k_raw_dev; (void)v_raw_dev; (void)q_norm_dev;
  (void)k_norm_dev; (void)q_out_dev; (void)gate_out_dev; (void)k_cache_q8g32_dev;
  (void)v_cache_q8g32_dev; (void)debug_q_normed_dev; (void)debug_k_normed_dev; (void)pos0;
  (void)num_q_heads; (void)num_kv_heads; (void)rotary_dim; (void)rope_theta; (void)eps;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  // The FWHT / paged twin of this kernel has no 3-axis variant (unreached: paged KV off,
  // ARCJET_KV_SMOOTH_FWHT unset). Refuse instead of rotating with the row index.
  if (kv_smooth_fwht_enabled()) {
    return mrope_unreached("qsa_prepare_qkv_q8g32_mrope with ARCJET_KV_SMOOTH_FWHT");
  }
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_prepare_qkv_q8g32_mrope_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, q_gate_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_raw_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_norm_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, q_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, gate_out_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, k_cache_q8g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, v_cache_q8g32_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_q_normed_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, debug_k_normed_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos0);          // arg 11
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, T);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_q_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_kv_heads);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, head_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pos3_dev);       // arg 19
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mrope_sec_h);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mrope_sec_w);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, T * (num_q_heads + num_kv_heads), 64u);
#endif
}

Result<void> qsa_indexer_update_mrope(const XeExecContext& exec,
                                      const float* idx_q_raw_dev,
                                      const float* idx_k_raw_dev,
                                      const float* idx_q_norm_dev,
                                      const float* idx_k_norm_dev,
                                      float* idx_q_out_dev,
                                      uint16_t* idx_k_raw_cache_fp16_dev,
                                      uint16_t* idx_k_pool_cache_fp16_dev,
                                      uint32_t pos0,
                                      uint32_t T,
                                      uint32_t indexer_n_heads,
                                      uint32_t indexer_head_dim,
                                      uint32_t rotary_dim,
                                      float rope_theta,
                                      uint32_t kpool,
                                      float eps,
                                      const uint32_t* pos3_dev,
                                      const uint32_t* pool_pos3_dev,
                                      uint32_t mrope_sec_h,
                                      uint32_t mrope_sec_w,
                                      const XeMutableU32Patcher* mut_pos0,
                                      const XeMutableU32Patcher* mut_first_pool,
                                      const XeMutableU32Patcher* mut_num_new_pools) {
  if (pos3_dev == nullptr || pool_pos3_dev == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_update_mrope: null pos3 / pool_pos3 device buffer");
  }
  if (T == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_update_mrope: T must be >= 1");
  }
  if (kpool == 0u || indexer_head_dim == 0u || indexer_head_dim > 256u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_update_mrope: kpool >= 1 and indexer_head_dim in 1..256");
  }
  if (!mrope_section_ok(mrope_sec_h, mrope_sec_w)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_update_mrope: mrope_section overflows 3 * section");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)idx_q_raw_dev; (void)idx_k_raw_dev; (void)idx_q_norm_dev;
  (void)idx_k_norm_dev; (void)idx_q_out_dev; (void)idx_k_raw_cache_fp16_dev;
  (void)idx_k_pool_cache_fp16_dev; (void)pos0; (void)indexer_n_heads; (void)rotary_dim;
  (void)rope_theta; (void)eps; (void)mut_pos0; (void)mut_first_pool; (void)mut_num_new_pools;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const bool reg_mut_pos = (mut_pos0 != nullptr && mut_pos0->active());
  // Single-token mutable decode path: one fused launch for idx_q + idx_k_raw + conditional pool.
  if (reg_mut_pos && T == 1u) {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_q_kraw_kpool_decode_mrope_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 7 (mutable)
    r = detail::set_arg(k, a++, indexer_n_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos3_dev); if (!r.ok()) return r;       // arg 15
    r = detail::set_arg(k, a++, pool_pos3_dev); if (!r.ok()) return r;  // arg 16
    r = detail::set_arg(k, a++, mrope_sec_h); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, mrope_sec_w); if (!r.ok()) return r;
    auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    r = detail::launch_1d(exec, k, indexer_n_heads + 1u, 64u);
    if (!r.ok()) return r;
    return mut_pos0->register_u32(mut_pos0->user, cid.value(), 7u, mut_pos0->value_ptr);
  }

  const bool reg_mut_pools = (reg_mut_pos && mut_first_pool != nullptr && mut_first_pool->active() &&
                              mut_num_new_pools != nullptr && mut_num_new_pools->active());
  const uint32_t old_pools = pos0 / kpool;
  const uint32_t new_pools = (pos0 + T) / kpool;
  const bool has_pool_stage = reg_mut_pools || (new_pools > old_pools);

  XeExecContext internal_exec = exec;
  internal_exec.auto_barrier = true;
  const XeExecContext& pass1_exec = has_pool_stage ? internal_exec : exec;

  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_q_kraw_fused_mrope_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 5 (mutable)
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_n_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos3_dev); if (!r.ok()) return r;  // arg 12
    r = detail::set_arg(k, a++, mrope_sec_h); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, mrope_sec_w); if (!r.ok()) return r;
    uint64_t cmd_id = 0ULL;
    if (reg_mut_pos) {
      auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = detail::launch_1d(pass1_exec, k, T * (indexer_n_heads + 1u), 64u);
    if (!r.ok()) return r;
    if (reg_mut_pos) {
      r = mut_pos0->register_u32(mut_pos0->user, cmd_id, 5u, mut_pos0->value_ptr);
      if (!r.ok()) return r;
    }
  }

  if (!has_pool_stage) return Result<void>::Ok();

  const uint32_t count = new_pools - old_pools;
  const uint32_t launch_wgs = reg_mut_pools ? ((T / kpool) + 1u) : count;
  auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_k_pool_mrope_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, old_pools); if (!r.ok()) return r;  // arg 3 (mutable)
  r = detail::set_arg(k, a++, count); if (!r.ok()) return r;      // arg 4 (mutable)
  r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pool_pos3_dev); if (!r.ok()) return r;  // arg 10
  r = detail::set_arg(k, a++, mrope_sec_h); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mrope_sec_w); if (!r.ok()) return r;
  uint64_t cmd_id = 0ULL;
  if (reg_mut_pools) {
    auto cid = mut_first_pool->next_cmd_id(mut_first_pool->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
  }
  r = detail::launch_1d(exec, k, launch_wgs, 64u);
  if (!r.ok()) return r;
  if (reg_mut_pools) {
    r = mut_first_pool->register_u32(mut_first_pool->user, cmd_id, 3u, mut_first_pool->value_ptr);
    if (!r.ok()) return r;
    r = mut_num_new_pools->register_u32(mut_num_new_pools->user, cmd_id, 4u,
                                        mut_num_new_pools->value_ptr);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

Result<void> qsa_indexer_update_i8_mrope(const XeExecContext& exec,
                                         const float* idx_q_raw_dev,
                                         const float* idx_k_raw_dev,
                                         const float* idx_q_norm_dev,
                                         const float* idx_k_norm_dev,
                                         float* idx_q_out_dev,
                                         uint16_t* idx_k_raw_cache_fp16_dev,
                                         uint16_t* idx_k_pool_cache_fp16_dev,
                                         int8_t* idx_k_pool_i8_dev,
                                         uint16_t* idx_k_pool_scale_fp16_dev,
                                         uint32_t pos0,
                                         uint32_t T,
                                         uint32_t indexer_n_heads,
                                         uint32_t indexer_head_dim,
                                         uint32_t rotary_dim,
                                         float rope_theta,
                                         uint32_t kpool,
                                         float eps,
                                         const uint32_t* pos3_dev,
                                         const uint32_t* pool_pos3_dev,
                                         uint32_t mrope_sec_h,
                                         uint32_t mrope_sec_w,
                                         const PagedKvDesc& paged,
                                         const XeMutableU32Patcher* mut_pos0,
                                         const XeMutableU32Patcher* mut_first_pool,
                                         const XeMutableU32Patcher* mut_num_new_pools) {
  if (pos3_dev == nullptr || pool_pos3_dev == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_update_i8_mrope: null pos3 / pool_pos3 device buffer");
  }
  if (T == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_update_i8_mrope: T must be >= 1");
  }
  if (kpool == 0u || indexer_n_heads == 0u || indexer_head_dim == 0u ||
      indexer_head_dim > 256u || !idx_q_raw_dev || !idx_k_raw_dev || !idx_q_norm_dev ||
      !idx_k_norm_dev || !idx_q_out_dev || !idx_k_raw_cache_fp16_dev || !idx_k_pool_i8_dev ||
      !idx_k_pool_scale_fp16_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_update_i8_mrope: invalid shape or null pointer");
  }
  if (!mrope_section_ok(mrope_sec_h, mrope_sec_w)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_update_i8_mrope: mrope_section overflows 3 * section");
  }
  // Paged KV is off in production and the paged INT8 kernels have no 3-axis twin.
  if (paged.page_tables_dev != nullptr) {
    return mrope_unreached("qsa_indexer_update_i8_mrope with paged KV");
  }
#ifndef ARCJET_ENABLE_GPU
  (void)exec; (void)rotary_dim; (void)rope_theta; (void)eps; (void)mut_pos0;
  (void)mut_first_pool; (void)mut_num_new_pools; (void)pos0; (void)idx_k_pool_cache_fp16_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "qsa_indexer_update_i8_mrope: null module cache");
  }
  const bool reg_mut_pos = (mut_pos0 != nullptr && mut_pos0->active());
  const bool reg_mut_pools = (reg_mut_pos && mut_first_pool != nullptr && mut_first_pool->active() &&
                              mut_num_new_pools != nullptr && mut_num_new_pools->active());

  // T = 1 fused single-launch decode fast path (same launch count as the legacy path).
  if (T == 1u && !reg_mut_pools) {
    auto kres =
        exec.modules->get_kernel(kModQsa, "qsa_indexer_q_kraw_kpool_i8_decode_mrope_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_i8_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_pool_scale_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 9 (mutable)
    r = detail::set_arg(k, a++, indexer_n_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos3_dev); if (!r.ok()) return r;       // arg 16
    r = detail::set_arg(k, a++, pool_pos3_dev); if (!r.ok()) return r;  // arg 17
    r = detail::set_arg(k, a++, mrope_sec_h); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, mrope_sec_w); if (!r.ok()) return r;
    uint64_t cmd_id = 0ULL;
    if (reg_mut_pos) {
      auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = detail::launch_1d(exec, k, indexer_n_heads + 1u, 64u);
    if (!r.ok()) return r;
    if (reg_mut_pos) {
      return mut_pos0->register_u32(mut_pos0->user, cmd_id, 9u, mut_pos0->value_ptr);
    }
    return Result<void>::Ok();
  }

  // Multi-token path (M = 1..5 verify / prompt-KV): Stage 1 Q + Kraw, Stage 2 INT8 pool append.
  const uint32_t old_pools = pos0 / kpool;
  const uint32_t new_pools = (pos0 + T) / kpool;
  const bool has_pool_stage = reg_mut_pools || (new_pools > old_pools);

  XeExecContext stage1_exec = exec;
  if (has_pool_stage) stage1_exec.auto_barrier = true;

  {
    auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_q_kraw_fused_mrope_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    auto r = detail::set_arg(k, a++, idx_q_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_norm_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_q_out_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos0); if (!r.ok()) return r;  // arg 5 (mutable)
    r = detail::set_arg(k, a++, T); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_n_heads); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, pos3_dev); if (!r.ok()) return r;  // arg 12
    r = detail::set_arg(k, a++, mrope_sec_h); if (!r.ok()) return r;
    r = detail::set_arg(k, a++, mrope_sec_w); if (!r.ok()) return r;
    uint64_t cmd_id = 0ULL;
    if (reg_mut_pos) {
      auto cid = mut_pos0->next_cmd_id(mut_pos0->user);
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = detail::launch_1d(stage1_exec, k, T * (indexer_n_heads + 1u), 64u);
    if (!r.ok()) return r;
    if (reg_mut_pos) {
      r = mut_pos0->register_u32(mut_pos0->user, cmd_id, 5u, mut_pos0->value_ptr);
      if (!r.ok()) return r;
    }
  }

  if (!has_pool_stage) return Result<void>::Ok();

  const uint32_t first_pool = old_pools;
  const uint32_t num_new_pools = (new_pools > old_pools) ? (new_pools - old_pools) : 0u;
  const uint32_t max_new_pools = reg_mut_pools ? ((T + kpool - 1u) / kpool + 1u) : num_new_pools;

  auto kres = exec.modules->get_kernel(kModQsa, "qsa_indexer_k_pool_i8_append_mrope_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  uint32_t a = 0;
  auto r = detail::set_arg(k, a++, idx_k_raw_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_norm_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_cache_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_i8_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, idx_k_pool_scale_fp16_dev); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, first_pool); if (!r.ok()) return r;     // arg 5 (mutable)
  r = detail::set_arg(k, a++, num_new_pools); if (!r.ok()) return r;  // arg 6 (mutable)
  r = detail::set_arg(k, a++, indexer_head_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rotary_dim); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, rope_theta); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, kpool); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, eps); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, pool_pos3_dev); if (!r.ok()) return r;  // arg 12
  r = detail::set_arg(k, a++, mrope_sec_h); if (!r.ok()) return r;
  r = detail::set_arg(k, a++, mrope_sec_w); if (!r.ok()) return r;
  uint64_t cmd_id = 0ULL;
  if (reg_mut_pools) {
    auto cid = mut_first_pool->next_cmd_id(mut_first_pool->user);
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
  }
  r = detail::launch_1d(exec, k, max_new_pools, 64u);
  if (!r.ok()) return r;
  if (reg_mut_pools) {
    r = mut_first_pool->register_u32(mut_first_pool->user, cmd_id, 5u, mut_first_pool->value_ptr);
    if (!r.ok()) return r;
    r = mut_num_new_pools->register_u32(mut_num_new_pools->user, cmd_id, 6u,
                                        mut_num_new_pools->value_ptr);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

// --- Unreached variants: named errors, no kernel ----------------------------

Result<void> qsa_prepare_qkv_mrope(const XeExecContext&,
                                   const float*, const float*, const float*, const float*,
                                   const float*, float*, float*, uint16_t*, uint16_t*, float*,
                                   float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                   uint32_t, float, float, const uint32_t*, uint32_t, uint32_t) {
  return mrope_unreached("qsa_prepare_qkv_mrope (FP16 KV)");
}

Result<void> qsa_prepare_qkv_nvfp4_mrope(const XeExecContext&,
                                         const float*, const float*, const float*, const float*,
                                         const float*, float*, float*, uint8_t*, uint8_t*, float*,
                                         float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                         uint32_t, float, float, const uint32_t*, uint32_t,
                                         uint32_t) {
  return mrope_unreached("qsa_prepare_qkv_nvfp4_mrope");
}

Result<void> qsa_prepare_qkv_q8g32_paged_mrope(const XeExecContext&,
                                               const float*, const float*, const float*,
                                               const float*, const float*, float*, float*,
                                               uint8_t*, uint8_t*, float*, float*, uint32_t,
                                               uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                               float, float, const uint32_t*, uint32_t,
                                               uint32_t) {
  return mrope_unreached("qsa_prepare_qkv_q8g32_paged_mrope");
}

Result<void> qsa_prepare_qkv_tree_q8g32_mrope(const XeExecContext&,
                                              const float*, const float*, const float*,
                                              const float*, const float*, float*, float*, uint8_t*,
                                              uint8_t*, float*, float*, uint32_t, uint32_t,
                                              uint32_t, uint32_t, uint32_t, uint32_t, float, float,
                                              const uint32_t*, const uint32_t*, uint32_t,
                                              uint32_t) {
  return mrope_unreached("qsa_prepare_qkv_tree_q8g32_mrope");
}

Result<void> qsa_indexer_q_kraw_tree_mrope(const XeExecContext&,
                                           const float*, const float*, const float*, float*,
                                           uint16_t*, uint32_t, uint32_t, uint32_t, uint32_t,
                                           uint32_t, float, float, const uint32_t*,
                                           const uint32_t*, uint32_t, uint32_t) {
  return mrope_unreached("qsa_indexer_q_kraw_tree_mrope");
}

Result<void> qsa_prepare_qkv_paged_mrope(const XeExecContext&,
                                         const float*, const float*, const float*, const float*,
                                         const float*, float*, float*, uint16_t*, uint16_t*, float*,
                                         float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                         uint32_t, float, float, const PagedKvDesc&,
                                         const uint32_t*, uint32_t, uint32_t) {
  return mrope_unreached("qsa_prepare_qkv_paged_mrope");
}

Result<void> qsa_indexer_update_paged_mrope(const XeExecContext&,
                                            const float*, const float*, const float*, const float*,
                                            float*, uint16_t*, uint16_t*, uint32_t, uint32_t,
                                            uint32_t, uint32_t, uint32_t, float, uint32_t, float,
                                            const PagedKvDesc&, const uint32_t*, const uint32_t*,
                                            uint32_t, uint32_t) {
  return mrope_unreached("qsa_indexer_update_paged_mrope");
}

Result<void> qsa_prepare_qkv_tree_mrope(const XeExecContext&,
                                        const float*, const float*, const float*, const float*,
                                        const float*, float*, float*, uint16_t*, uint16_t*, float*,
                                        float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                        uint32_t, float, float, const uint32_t*, const uint32_t*,
                                        uint32_t, uint32_t) {
  return mrope_unreached("qsa_prepare_qkv_tree_mrope");
}

Result<void> qsa_indexer_scores_i8_tree_mrope(const XeExecContext&,
                                              const float*, const int8_t*, const uint16_t*,
                                              const uint16_t*, const float*, float*, uint32_t,
                                              uint32_t, uint32_t, uint32_t, uint32_t, float,
                                              const uint32_t*, uint32_t, uint32_t, float, bool,
                                              const PagedKvDesc&, const QsaTreeMutArgs*,
                                              const uint32_t*, const uint32_t*, uint32_t,
                                              uint32_t) {
  return mrope_unreached("qsa_indexer_scores_i8_tree_mrope");
}

}  // namespace arcjet::xe::seq
