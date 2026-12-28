#pragma once

#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

#include "arcjet/format.h"
#include "arcjet/repack_xe.h"
#include "arcjet/types.h"

namespace arcjet::pack {

/// Supported quantization/layout packing profiles for `arcjet-pack`.
enum class PackProfile {
  PRESERVE_GGUF,
  NATIVE_W4,
  NATIVE_W8,
  MIXED_W8_W4,
  MIXED_W8_Q6,
  NATIVE_IQ4_XS,
  MIXED_W8_IQ4_XS,
  V18_W4_XE,
  V18_IQ4_XS,
  V18_HYBRID_W4,
  V18_MIXED_W8_W4_ASYM,
};

Result<PackProfile> parse_pack_profile(const std::string& name);
const char* pack_profile_name(PackProfile p) noexcept;

/// `--dtype-override <tensor>=<mode>` for one dense backbone group.
/// Supported modes: `w8`, `q5_k`, `q6_k`, native dual-plane `w6_xe_{zp,sym}_g{32,64}` &
/// `w5_xe_{zp,sym}_g{32,64}`, plus `W8_XE(g32)`-container scale-word ZP/sym probe modes
/// (`w{4,5,6}_zp_g{32,64}`, `w{4,5,6}_sym_g{32,64}`).
struct DtypeOverride {
  std::string target;  // `attn_q` (every backbone layer) or `blk.3.attn_q` (one layer)
  ArcjetDType dtype = ArcjetDType::W8_XE;
  W8ContainerMode w8_fake_quant = W8ContainerMode::NONE;
  uint16_t group_size = 0;       // Native W6_XE/W5_XE group size (32 or 64; 0 = default)
  bool has_zero_point = false;   // Native W6_XE/W5_XE 0-extra-byte scale-word ZP flag
};

/// Parses `<tensor>=<mode>`. Accepts `attn_qkv_gate`, `attn_qkv`, `attn_gate`, `ssm_out`,
/// `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_{gate,up,down}_shexp`, with optional
/// `blk.<N>.` prefix and `.weight` suffix. Refuses Hyper-Connections, LM head, embeddings,
/// routers, and routed experts by name.
Result<DtypeOverride> parse_dtype_override(const std::string& spec);

/// Options controlling `arcjet-pack pack`.
struct PackOptions {
  std::string input_path;
  std::string output_dir;
  std::string output_stem;  // Default derived from model/profile if empty
  PackProfile profile = PackProfile::PRESERVE_GGUF;
  uint16_t group_size = 32;            // 32 or 128 for W4_XE / W8_XE routed experts
  uint16_t w8_group_size = 0;          // 0 = follow group_size; 32 or 128 for W8_XE layers
  uint16_t dense_w4_group_size = 0;    // 0 = follow group_size; dense W4_XE group size (32/128)
  uint64_t max_arena_bytes = kArcjetMaxArenaBytes;
  bool pack_engram = true;
  bool verify_after_pack = true;
  ArcjetDType engram_dtype = ArcjetDType::IQ4_NL;  // Or auto-preserved when GGUF
  bool engram_dtype_explicit = false;
  bool awq_mse = false;                // Per-group MSE-optimal clipping (--mse-clip / --awq-mse; default ON in v18 profiles)
  bool asymmetric_w4 = false;          // Pack W4_XE matrices with 3-plane asymmetric zero-point (Plane 3)
  bool asymmetric_moe_down = false;    // Pack routed MoE ffn_down_exps.weight with Plane-3 zero-point while keeping gate/up symmetric
  bool moe_scale_word_zp = false;      // Pack routed MoE ffn_{gate,up,down}_exps.weight as 4.50 bpw W4_XE with 0-extra-byte Plane-2 scale-word ZP
  bool hadamard_w4 = false;            // Block-32 orthonormal FWHT along K before W4_XE quant
  bool fp16_router = false;            // Pack MoE routers (ffn_gate_inp) as FP16_XE only
  bool fp16_router_explicit = false;   // True if caller explicitly set/cleared fp16_router
  bool fp16_router_hc = false;         // Pack router & HC matrices as FP16_XE
  bool hc_w4_mse = false;              // Pack HC down/up as MSE W4_XE(g32) asym, inject as FP16_XE
  bool hc_w4_sym = false;              // Use symmetric W4_XE(g32) for --hc-w4-mse (inject still FP16_XE)
  std::string calib_imatrix_path;      // Optional calibration importance matrix (.json/.txt/.npz/.bin)
  std::vector<DtypeOverride> dtype_overrides;  // Later entries win; safetensors input only
  uint32_t threads = 1;                // Quantizer threads; output does not depend on thread count
  std::string reuse_pack_path;         // Copy unchanged routed experts from this `.arcjet`
  bool split_qkvz = false;             // Emit blk.{l}.attn_qkv + blk.{l}.attn_gate separately
  bool shexp_smooth = false;           // Exact offline up->down diagonal S + variance perm P_512
  bool ssm_norm_smooth_shared = false; // Exact offline [128] shared-head ssm_norm->ssm_out D-fold
  bool untie_ssm_norm = false;         // Broadcast ssm_norm[128]->[4096] + exact [4096] D-fold (V21-D04)
  bool zp_no_subnormal = true;         // Clamp positive scale-word scales >= 0x0400 (FP16 min normal)
  std::string hessian_dir;             // Directory of `.ajhs`/`.ajmr` Hessians from `--dump-hessian`
  bool ldlq = false;                   // Enable Block-LDLQ / Qronos quantization using `hessian_dir`
  bool qronos = true;                  // Enable held-out-gated Qronos target correction on MoE down under `--ldlq`
};

/// Options controlling `arcjet-pack probe-dense`.
struct DenseProbeOptions {
  std::string input_path;
  uint16_t w8_group_size = 32;
  uint32_t threads = 1;
  bool per_tensor = false;
  bool split_qkvz = false;
};

/// Options controlling surgical `arcjet-pack --patch-mtp`.
struct PatchMtpOptions {
  std::string existing_arcjet_path;
  std::string mtp_source_path;
  std::string output_arcjet_path;
  /// Optional second MTP source blended in FP32 with `mtp_source_path`:
  /// `(1 - mtp_blend_alpha) * headA + mtp_blend_alpha * headB`.
  std::string mtp_source_b_path;
  double mtp_blend_alpha = 0.5;
  bool mtp_blend_alpha_explicit = false;
  /// Optional explicit Talus dense.txt manifest path paired with `mtp_source_path`.
  std::string mtp_manifest_path;
  uint64_t max_arena_bytes = kArcjetMaxArenaBytes;
  bool verify_after_pack = true;
};

/// Measured summary emitted by `inspect_checkpoint`, `pack_checkpoint`, and `patch_mtp_checkpoint`.
struct PackReport {
  std::string arcjet_path;
  std::string engram_path;
  uint32_t arena_count = 0;
  uint32_t tensor_count = 0;
  uint64_t arcjet_bytes = 0;
  uint64_t engram_bytes = 0;
  uint64_t peak_rss_bytes = 0;
};

/// Inspects a GGUF or safetensors checkpoint directory/file and prints inventory & PLE metadata.
Result<void> inspect_checkpoint(const std::string& input_path, std::ostream& out);

/// Packs a GGUF or safetensors checkpoint into `.arcjet` (+ optional `.arcjet-engram`).
Result<PackReport> pack_checkpoint(const PackOptions& opts, std::ostream& log_out);

/// Dry run: quantizes every overridable dense tensor of a safetensors checkpoint to each candidate
/// format and prints the reconstruction error and bytes saved per group. Writes no file.
Result<void> probe_dense_groups(const DenseProbeOptions& opts, std::ostream& out);

/// Surgically replaces ONLY the MTP (`blk.<L>.*` / `mtp.*`) arena(s) in `existing_arcjet_path`
/// using weights from `mtp_source_path` (HF safetensors dir/index or GGUF), preserving ALL
/// backbone & global arenas 100% byte-identically and writing `output_arcjet_path` atomically.
Result<PackReport> patch_mtp_checkpoint(const PatchMtpOptions& opts, std::ostream& log_out);

/// Canonicalizes a HuggingFace safetensors tensor name to ARCJet's `<= 63`-char name.
/// Returns empty string for ignored non-text/metadata tensors (e.g. `visual.*`, `*_scale_inv`).
std::string canonicalize_safetensors_name(
    const std::string& hf_name,
    uint32_t num_hidden_layers = Qwen4Config::num_hidden_layers);

/// Returns true if `canonical_name` needs `1.0f + w` RMSNorm folding when loaded from safetensors.
bool needs_one_plus_w_fold(const std::string& canonical_name) noexcept;

/// Queries current process peak RSS in bytes (`getrusage(RUSAGE_SELF)`).
uint64_t current_peak_rss_bytes() noexcept;

}  // namespace arcjet::pack
