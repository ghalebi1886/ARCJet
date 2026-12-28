#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "arcjet/types.h"
#include "arcjet/xt_encoder.h"
#include "arcjet/xt_tables.h"

namespace arcjet::pack {

/// Flattened, ABI-clean device constant tables for `xt_viterbi_encode_rows_kernel`
/// (`src/kernels/xe/xt/xe_xt_viterbi_enc.cl`), built from single-source `get_xt_trellis(...)`.
/// Exposed cleanly so host OpenCL C emulation tests and Level Zero GPU dispatch execute the
/// exact same flattened trellis buffers.
struct XtGpuDeviceTables {
  std::vector<uint32_t> meta_u32;        // [4 * 32]
  std::vector<float> meta_c_unit;        // [4]
  std::vector<uint16_t> fwd_prev_all;    // [160,768]
  std::vector<int16_t> fwd_val_all;      // [160,768]
  std::vector<uint16_t> bwd_w_all;       // [160,768]
  std::vector<uint32_t> new_rules_all;   // [132]
};

/// Flattened per-plan column order and optional Block-LDLQ + PSP matrices (`B`/`Lam`, `D_diag`,
/// `ring_use_psp`) consumed by `xt_viterbi_encode_rows_kernel`.
struct XtGpuPlanBuffers {
  std::vector<uint32_t> trellis_order;  // [cols]
  std::vector<float> d_weights;         // [cols]
  std::vector<float> lam_kk;            // [cols * cols] when has_ldlq == true, else [1]
  std::vector<uint8_t> ring_use_psp;    // [rings_a + rings_b] (1 when PSP active on ring)
  bool has_ldlq = false;
  bool any_psp = false;
  float scale_mult = 1.0f;
};

/// Builds the cached flattened trellis device tables across all 4 `XtRate`s.
const XtGpuDeviceTables& get_xt_gpu_device_tables();

/// Prepares `trellis_order`, `d_weights`, `ring_use_psp`, and optional `lam_kk` for `plan`,
/// honoring `opts.psp` (`Auto` / `All` / `None`) via single-source `prepare_xt_schedule(...)`.
Result<XtGpuPlanBuffers> prepare_xt_gpu_plan_buffers(const xt::XtColumnPlan& plan,
                                                     const double* h_reg_kk = nullptr,
                                                     const XtEncodeOptions& opts = {});

/// Verifies ADR-0002 (`<= 2 GiB` per device allocation) and ADR-0003 (`>= 6 GiB` unified LPDDR5X /
/// host `MemAvailable` headroom, failing closed on Linux when `mem_available_bytes == 0`).
Result<void> check_xt_gpu_memory_budget(uint64_t max_single_alloc_bytes,
                                        uint64_t total_needed_bytes,
                                        uint64_t mem_available_bytes,
                                        bool is_linux);

/// Level Zero GPU Batch 512-State Tail-Biting Viterbi Encoder (`Arc Pro 140T`, `arl-h`).
/// Runs 1 work-group (256 threads) per row in bounded `<= 1024`-row batches (respecting ADR-0001
/// regular command lists, ADR-0002 `<= 2 GiB` allocations, and ADR-0003 `>= 6 GiB` host headroom)
/// and performs mandatory `xt_swar_decode_matrix` exact `int8_t` 0-mismatch verification.
class XtGpuEncoder {
 public:
  XtGpuEncoder();
  ~XtGpuEncoder();

  XtGpuEncoder(const XtGpuEncoder&) = delete;
  XtGpuEncoder& operator=(const XtGpuEncoder&) = delete;

  /// Initializes Level Zero device, regular command list, AOT `xe_xt_viterbi_enc` module, and
  /// uploads the `~1 MiB` constant trellis tables to `USM_Device`.
  /// Thread-safe and leak-free if initialization fails mid-way and is retried.
  Result<void> init(const std::string& aot_bin_path = {});
  bool is_initialized() const noexcept;

  /// Encodes `[rows, cols]` matrix `src_nk` on GPU into 64 B-aligned `packed_out`, matching CPU
  /// 512-state Viterbi within `< 0.01 dB` and verifying `0` SWAR round-trip mismatches.
  Result<XtEncodeStats> encode_matrix(uint32_t rows,
                                      uint32_t cols,
                                      const float* src_nk,
                                      const xt::XtColumnPlan& plan,
                                      std::vector<uint8_t>& packed_out,
                                      std::vector<float>* dequant_out = nullptr,
                                      const double* h_reg_kk = nullptr,
                                      const XtEncodeOptions& opts = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace arcjet::pack
