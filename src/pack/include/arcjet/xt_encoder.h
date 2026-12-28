#pragma once

#include <cstdint>
#include <vector>

#include "arcjet/types.h"
#include "arcjet/xt_tables.h"

namespace arcjet::pack {

/// Intra-ring per-survivor error feedback policy when a Hessian `h_reg_kk` is supplied
/// (`xt_probe.py --psp auto|all|none`).
enum class XtPspMode : uint8_t {
  Auto = 0,  // Per-survivor feedback on rings accounting for >1% excess correlation loss
  None = 1,  // Block-LDLQ inter-ring feedback only (fastest; uses Lam[:k,sl] @ inv(Lam[sl,sl]))
  All = 2,   // Per-survivor feedback on every ring
};

struct XtEncodeOptions {
  uint32_t num_candidates = 4;   // Tail-biting start states tried per ring (4..8; 8 within 0.01 dB)
  float ldlq_scale_mult = 1.03f; // Scale multiplier when Hessian feedback is active (1.0 when null)
  double extra_ridge_rel = 0.0;  // Optional relative diagonal ridge added to `h_reg_kk`
  XtPspMode psp = XtPspMode::Auto;
  uint32_t threads = 1;          // Deterministic parallel row worker threads (0 = hardware)
  bool verify_swar = true;       // Mandatory bit-exact SWAR round-trip check before returning
};

struct XtEncodeStats {
  uint64_t total_weights = 0;
  uint64_t swar_mismatches = 0;
  double plain_sqnr_db = 0.0;
};

/// Programmatic trellis descriptor built directly from `kXtRateSpecs` in `include/arcjet/xt_tables.h`
/// (consumed by both the CPU Viterbi reference and the Level Zero GPU batch Viterbi encoder).
struct XtTrellisTables {
  xt::XtRate rate = xt::XtRate::XT30;
  uint32_t q_dwords = 0;
  uint32_t p_dwords = 0;
  uint32_t lane_bits = 0;
  uint32_t lanes_per_dword = 0;
  uint32_t ring_cols = 0;
  int32_t zero_point = 0;
  double opt_u = 0.0;
  double empirical_sd = 0.0;
  double c_unit = 0.0;

  // Per-phase (j in 0..P-1) trellis dimensions:
  //   w in [0, 1 << lw_bits[j]) decomposes as w = (branch << so_bits[j]) | next_state.
  std::vector<uint8_t> sin_bits;  // [P] input state width (<= 9 -> <= 512 states)
  std::vector<uint8_t> lw_bits;   // [P] window width (<= 13 -> <= 8192 edges)
  std::vector<uint8_t> so_bits;   // [P] output state width (<= 9 -> <= 512 states)

  // Flattened per-phase edge tables: phase j starts at `phase_edge_offset[j]` of length `1 << lw_bits[j]`.
  std::vector<uint32_t> phase_edge_offset;  // [P + 1]
  std::vector<uint16_t> fwd_prev_state;     // [total_edges] w -> input state in [0, 1 << sin_bits[j])
  std::vector<int8_t> fwd_signed_val;       // [total_edges] w -> zero-centered signed level (level - zp)

  // Flattened backward adjacency (grouped by input state `st` for `_back` cost-to-go):
  // phase j has `(1 << sin_bits[j])` states each of uniform degree `1 << (lw_bits[j] - sin_bits[j])`.
  std::vector<uint32_t> bwd_phase_offset;   // [P + 1]
  std::vector<uint16_t> bwd_edge_w;         // [total_edges] sorted stably by fwd_prev_state

  // Payload bit packing rules at phase j: bit `pos` of `w` writes to payload `(dword, bit_in_lane, g_offset)`.
  struct NewBitRule {
    uint8_t phase_j = 0;
    uint8_t win_bit_pos = 0;
    uint8_t payload_dword = 0;
    uint8_t bit_in_lane = 0;
    int8_t lane_group_off = 0;
  };
  std::vector<NewBitRule> new_bits;

  // Trellis time t in [0, T) -> column inside ring [0, T): `k_of_t[t] = lanes_per_dword * (t % P) + (t / P)`.
  std::vector<uint16_t> k_of_t;
  std::vector<uint16_t> t_of_k;
};

/// Returns the cached single-source trellis tables for `rate`.
const XtTrellisTables& get_xt_trellis(xt::XtRate rate);

struct XtPreparedRingSeg {
  xt::XtRate rate = xt::XtRate::XT30;
  uint32_t k0 = 0;
  uint32_t ring_cols = 32;
  uint32_t band_u32_off = 0;
  bool use_psp = false;
};

/// Shared single-source ring schedule + reversed-Cholesky Block-LDLQ / `XtPspMode` preparation
/// consumed identically by both CPU `xt_encode_matrix` and GPU `prepare_xt_gpu_plan_buffers`.
struct XtPreparedSchedule {
  std::vector<XtPreparedRingSeg> segs;
  std::vector<uint32_t> trellis_order;  // [cols]
  std::vector<float> d_weights;         // [cols]
  std::vector<float> lam_kk;            // [cols * cols] when has_ldlq == true, else empty
  bool has_ldlq = false;
  bool any_psp = false;
  float scale_mult = 1.0f;
};

Result<XtPreparedSchedule> prepare_xt_schedule(const xt::XtColumnPlan& plan,
                                               const double* h_reg_kk = nullptr,
                                               const XtEncodeOptions& opts = {});

/// Exact CPU tail-biting 512-state Viterbi encoder (`xt_probe.py::quantize_xt`):
///   - Supports all 4 rates (`XT25`, `XT30`, `XT40`, `XT50`) and mixed-rate column splits
///     (`XT4.5 = XT4.0 + XT5.0`, `XT2.75 = XT2.5 + XT3.0`, etc.).
///   - Compatible with optional `[cols, cols]` symmetric positive-definite Hessian `h_reg_kk`
///     for reversed-Cholesky Block-LDLQ inter-ring + auto-PSP intra-ring error feedback.
///   - Performs mandatory bit-exact SWAR round-trip verification (`0` mismatches) when
///     `opts.verify_swar == true`.
///   - Deterministic across `opts.threads`.
Result<XtEncodeStats> xt_encode_matrix(uint32_t rows,
                                       uint32_t cols,
                                       const float* src_nk,
                                       const xt::XtColumnPlan& plan,
                                       std::vector<uint8_t>& packed_out,
                                       std::vector<float>* dequant_out = nullptr,
                                       const double* h_reg_kk = nullptr,
                                       const XtEncodeOptions& opts = {});

/// Exact SWAR round-trip decoder executing the zero-centered (`zp == 0`) `s4` / `s8` bit-parallel
/// decode instruction-for-instruction on `packed_bytes`:
///   - Writes reconstructed FP32 weights `[rows, cols]` into `dequant_f32_out`.
///   - Optionally writes exact zero-centered signed integer levels (`[-7..+7]`, `[-15..+15]`,
///     or `[-31..+31]`, `zp == 0`) into `signed_levels_i8_out` (`[rows, cols]`).
Result<void> xt_swar_decode_matrix(uint32_t rows,
                                   uint32_t cols,
                                   const uint8_t* packed_bytes,
                                   size_t packed_size,
                                   const xt::XtColumnPlan& plan,
                                   std::vector<float>& dequant_f32_out,
                                   std::vector<int8_t>* signed_levels_i8_out = nullptr);

}  // namespace arcjet::pack
