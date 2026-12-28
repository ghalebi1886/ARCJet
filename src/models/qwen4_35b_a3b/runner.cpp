#include "runner.h"
#include "cache_reuse_plan.h"
#include "prompt_lookup.h"
#include "slot_pool.h"
#include "prefix_plan.h"
#include "vision_rows.h"

#include "arcjet_source_rev.h"

#include "arcjet/hc_prefill_plan.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <deque>
#include <map>
#include <filesystem>
#include <cstdio>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_set>

#include "arcjet/format_io.h"
#include "io_uring_reader.h"
#include "launch_profiler.h"
#include "mem_settle.h"
#include "xe_gemm_i8.h"
#include "xe_moe_w4_dpas.h"
#include "xe_fwht_dispatch.h"
#include "xe_screened_lm_head.h"
#include "xe_seq_mrope.h"
#include "xe_seq_v16.h"
#include "xe_two_level_head.h"

namespace arcjet::models::qwen4 {

namespace {

inline Result<void> linear_op(const xe::XeExecContext& exec,
                              const xe::QuantMatrixView& W,
                              const float* x_dev,
                              float* y_dev,
                              uint32_t T) {
  if (T == 1u) {
    return xe::gemv::matvec_f32(exec, W, x_dev, y_dev);
  }
  return xe::gemm::matmul_f32(exec, W, x_dev, y_dev, T);
}

inline Result<void> linear_op_f16_or_f32(const xe::XeExecContext& exec,
                                         const xe::QuantMatrixView& W,
                                         const float* x_f32_dev,
                                         const uint16_t* x_f16_dev,
                                         float* y_dev,
                                         uint32_t T,
                                         uint32_t K_pad,
                                         bool use_f16) {
  if (T > 1u && use_f16 && x_f16_dev != nullptr && prefill_f16_in_supported(W, K_pad)) {
    return xe::gemm::matmul_f16_in(exec, W, x_f16_dev, y_dev, T, K_pad);
  }
  return linear_op(exec, W, x_f32_dev, y_dev, T);
}

template <typename W>
void log_moe_w4_dpas_path(const W& weights) {
  static const xe::QuantMatrixView kEmpty{};
  const xe::QuantMatrixView* gate = nullptr;
  const xe::QuantMatrixView* up = nullptr;
  const xe::QuantMatrixView* down = nullptr;
  for (const auto& layer : weights.layers()) {
    if (layer.moe.w_exp_gate.data != nullptr && layer.moe.w_exp_up.data != nullptr &&
        layer.moe.w_exp_down.data != nullptr) {
      gate = &layer.moe.w_exp_gate;
      up = &layer.moe.w_exp_up;
      down = &layer.moe.w_exp_down;
      break;
    }
  }
  if (gate == nullptr) gate = up = down = &kEmpty;
  const std::string line = xe::mtp::moe_w4_dpas_load_summary(
      *gate, *up, *down, weights.config().num_experts_per_tok);
  std::fprintf(stderr, "[arcjet] %s\n", line.c_str());
}

bool should_warn_once_env(const std::string& key) noexcept {
  static std::mutex mu;
  static std::unordered_set<std::string> seen;
  std::lock_guard<std::mutex> lk(mu);
  return seen.insert(key).second;
}

struct HostCandidate {
  float val;
  uint32_t id;
};

inline bool host_candidate_better(const HostCandidate& a, const HostCandidate& b) noexcept {
  if (a.val != b.val) return a.val > b.val;
  return a.id < b.id;
}

Result<uint32_t> sample_sorted_host_candidates(HostCandidate* cands,
                                               size_t count,
                                               const GenerationRequest& req,
                                               std::mt19937_64& rng) {
  if (!cands || count == 0u) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "No finite candidate logits available");
  }
  const float inv_t = 1.0f / req.temperature;
  const float max_l = cands[0].val;
  if (std::isnan(max_l) || max_l <= -std::numeric_limits<float>::infinity()) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "No finite candidate logits available");
  }
  double prob_sum = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const double p = std::exp(static_cast<double>((cands[i].val - max_l) * inv_t));
    cands[i].val = static_cast<float>(p);
    prob_sum += p;
  }
  if (prob_sum <= 0.0 || !std::isfinite(prob_sum)) {
    return Result<uint32_t>::Ok(cands[0].id);
  }

  // Ticket 52 (v1.4): min_p truncation (0 < min_p <= 1): keep tokens with p_i >= min_p * max_p
  // (max_p == 1.0 for cands[0] in unnormalized exp space) before top_p renormalization.
  size_t minp_count = count;
  if (req.min_p > 0.0f && req.min_p <= 1.0f) {
    const double thresh = static_cast<double>(req.min_p);
    minp_count = 1u;  // Always retain argmax token cands[0]
    double filtered_sum = static_cast<double>(cands[0].val);
    for (size_t i = 1u; i < count; ++i) {
      const double p = static_cast<double>(cands[i].val);
      if (p < thresh) {
        break;
      }
      filtered_sum += p;
      minp_count = i + 1u;
    }
    prob_sum = filtered_sum;
  } else if (req.min_p > 1.0f) {
    return Result<uint32_t>::Ok(cands[0].id);
  }

  size_t active = minp_count;
  if (req.top_p > 0.0f && req.top_p < 1.0f) {
    double cum = 0.0;
    active = 0;
    for (size_t i = 0; i < minp_count; ++i) {
      cum += static_cast<double>(cands[i].val) / prob_sum;
      active = i + 1;
      if (cum >= static_cast<double>(req.top_p)) {
        break;
      }
    }
  } else if (req.top_p <= 0.0f) {
    return Result<uint32_t>::Ok(cands[0].id);
  }

  double active_sum = 0.0;
  for (size_t i = 0; i < active; ++i) {
    active_sum += static_cast<double>(cands[i].val);
  }
  std::uniform_real_distribution<double> dist(0.0, active_sum);
  const double target = dist(rng);
  double running = 0.0;
  for (size_t i = 0; i < active; ++i) {
    running += static_cast<double>(cands[i].val);
    if (target <= running) {
      return Result<uint32_t>::Ok(cands[i].id);
    }
  }
  return Result<uint32_t>::Ok(cands[active - 1].id);
}

Result<uint32_t> sample_sorted_host_candidates_with_z(
    const xe::gemv::TokenSelectTopKOutput& topk_out,
    const GenerationRequest& req,
    std::mt19937_64& rng,
    double z_rel_tol = 1e-4) {
  const uint32_t cnt = std::min(topk_out.header.count, xe::gemv::kTokenSelectMaxTopK);
  if (cnt == 0u) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "No finite candidate logits available");
  }
  const float max_l = topk_out.candidates[0].logit;
  if (std::isnan(max_l) || max_l <= -std::numeric_limits<float>::infinity()) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "No finite candidate logits available");
  }
  if (req.top_p <= 0.0f) {
    return Result<uint32_t>::Ok(topk_out.candidates[0].id);
  }
  if (req.top_p >= 1.0f || req.min_p > 0.0f) {
    return Result<uint32_t>::Err(ErrorCode::UNSUPPORTED, "top_p >= 1.0 or min_p needs full vocab or dual-pivot");
  }

  const float inv_t = 1.0f / req.temperature;
  std::array<HostCandidate, xe::gemv::kTokenSelectMaxTopK> cands{};
  size_t n_cands = 0u;
  double z_prefix = 0.0;
  for (uint32_t i = 0; i < cnt; ++i) {
    const float v = topk_out.candidates[i].logit;
    if (std::isnan(v) || v <= -std::numeric_limits<float>::infinity()) continue;
    const double p = std::exp(static_cast<double>((v - max_l) * inv_t));
    cands[n_cands++] = {static_cast<float>(p), topk_out.candidates[i].id};
    z_prefix += p;
  }
  if (n_cands == 0u) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "No finite candidate logits available");
  }
  if (z_prefix <= 0.0 || !std::isfinite(z_prefix)) {
    return Result<uint32_t>::Ok(cands[0].id);
  }

  const double z_est = static_cast<double>(topk_out.header.z_all_hi) +
                       static_cast<double>(topk_out.header.z_all_lo);
  if (!std::isfinite(z_est) || z_est <= 0.0) {
    return Result<uint32_t>::Err(ErrorCode::UNSUPPORTED, "Invalid Z_all estimate");
  }

  const double z_lo = std::max(z_prefix, z_est * (1.0 - z_rel_tol));
  const double z_hi = std::max(z_prefix, z_est * (1.0 + z_rel_tol));

  auto find_active = [&](double denom) -> size_t {
    double cum = 0.0;
    for (size_t i = 0; i < n_cands; ++i) {
      cum += static_cast<double>(cands[i].val) / denom;
      if (cum >= static_cast<double>(req.top_p)) {
        return i + 1;
      }
    }
    return n_cands + 1;
  };

  const size_t active_lo = find_active(z_lo);
  const size_t active_hi = find_active(z_hi);
  if (active_lo > n_cands || active_hi > n_cands || active_lo != active_hi) {
    return Result<uint32_t>::Err(ErrorCode::UNSUPPORTED,
                                 "top_p cutoff not provably covered by top-K prefix");
  }

  const size_t active = active_lo;
  double active_sum = 0.0;
  for (size_t i = 0; i < active; ++i) {
    active_sum += static_cast<double>(cands[i].val);
  }
  std::uniform_real_distribution<double> dist(0.0, active_sum);
  const double target = dist(rng);
  double running = 0.0;
  for (size_t i = 0; i < active; ++i) {
    running += static_cast<double>(cands[i].val);
    if (target <= running) {
      return Result<uint32_t>::Ok(cands[i].id);
    }
  }
  return Result<uint32_t>::Ok(cands[active - 1].id);
}

uint32_t sample_logits(const std::vector<float>& logits,
                       const GenerationRequest& req,
                       std::mt19937_64& rng) {
  auto r = Qwen4Runner::sample_logits_host(logits.data(), logits.size(), req, rng);
  return r.ok() ? r.value() : Qwen4Config::eos_token_id;
}

}  // namespace

uint32_t resolve_prefill_max_chunk(const char* env_chunk,
                                   uint32_t max_seq_len,
                                   bool compact_qsa) noexcept {
  const uint32_t eff_seq = (max_seq_len > 0u) ? max_seq_len : 32768u;
  // Arc Pro 140T 8 MiB L3 ablation (verification/v13/03c_prefill_ablation_and_batch.log):
  // chunk=896 keeps 8192-wide INT8 activations inside L3 (433 tok/s vs 348 tok/s at 2048, +24%)
  // while still allowing ARCJET_PREFILL_CHUNK=2048..4096 opt-in under aliased <=1.5 GiB scratch.
  uint32_t desired_chunk = compact_qsa ? 896u : 1024u;
  if (env_chunk && env_chunk[0] != '\0') {
    errno = 0;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(env_chunk, &end, 10);
    if (errno == 0 && end != env_chunk && *end == '\0' && parsed >= 64ul && parsed <= 4096ul) {
      desired_chunk = static_cast<uint32_t>((parsed / 64ul) * 64ul);
    } else {
      std::fprintf(stderr,
                   "[arcjet-prefill] WARNING: invalid ARCJET_PREFILL_CHUNK='%s' (expected 64..4096); "
                   "using %u\n",
                   env_chunk, desired_chunk);
    }
  }
  if (!compact_qsa) {
    const uint64_t bytes_per_tok = 700ULL * 1024ULL + 2ULL * static_cast<uint64_t>(eff_seq);
    const uint32_t arena_cap = std::max<uint32_t>(
        64u, (static_cast<uint32_t>((1536ULL * 1024ULL * 1024ULL) / bytes_per_tok) / 64u) * 64u);
    return std::min<uint32_t>({desired_chunk, arena_cap, eff_seq});
  }
  return std::min<uint32_t>({desired_chunk, 4096u, eff_seq});
}

namespace {

bool runner_eq_icase(const char* a, const char* b) noexcept {
  if (!a || !b) return false;
  while (*a != '\0' && *b != '\0') {
    const int ca = std::tolower(static_cast<unsigned char>(*a));
    const int cb = std::tolower(static_cast<unsigned char>(*b));
    if (ca != cb) return false;
    ++a;
    ++b;
  }
  return *a == '\0' && *b == '\0';
}

}  // namespace

uint32_t effective_prefill_chunk_size(uint32_t hw_max_chunk,
                                      uint32_t cap,
                                      bool align64) noexcept {
  if (hw_max_chunk == 0u) return 0u;
  if (cap == 0u || cap >= hw_max_chunk) return hw_max_chunk;
  if (align64) {
    constexpr uint32_t kAlign = 64u;
    if (hw_max_chunk <= kAlign) return hw_max_chunk;
    const uint32_t floored = (cap / kAlign) * kAlign;
    return std::min(hw_max_chunk, std::max<uint32_t>(kAlign, floored));
  }
  return std::max<uint32_t>(1u, cap);
}

bool batch_row_allows_screened_logits(const GenerationRequest& req) noexcept {
  const bool greedy = (req.temperature <= 0.0f || req.top_k == 1u);
  if (greedy) return true;
  if (req.min_p > 0.0f || req.top_k == 0u ||
      req.top_k > xe::gemv::kTwoLevelDefaultK2Sampled) {
    return false;
  }
  return true;
}

bool parse_runner_bool_env(const char* name, const char* raw, bool default_val) noexcept {
  if (raw == nullptr || raw[0] == '\0') return default_val;
  if (runner_eq_icase(raw, "1") || runner_eq_icase(raw, "true") || runner_eq_icase(raw, "on")) {
    return true;
  }
  if (runner_eq_icase(raw, "0") || runner_eq_icase(raw, "false") || runner_eq_icase(raw, "off")) {
    return false;
  }
  const char* var = (name && name[0] != '\0') ? name : "ARCJET_ENV";
  if (should_warn_once_env(std::string(var) + "=" + raw)) {
    std::fprintf(stderr,
                 "[arcjet] WARNING: unrecognized %s='%s' (expected 1|true|on or 0|false|off); "
                 "defaulting to %d\n",
                 var, raw, default_val ? 1 : 0);
  }
  return default_val;
}

bool pre_attn_should_apply_deferred_combine(uint32_t l,
                                            uint32_t l_begin,
                                            bool prev_combined_explicit) noexcept {
  return (l > l_begin) && !prev_combined_explicit;
}

uint32_t two_level_calib_take_rows(uint32_t T,
                                   uint32_t max_chunk,
                                   uint32_t gate_hc_rows) noexcept {
  constexpr uint32_t kMaxCalibTokens = 64u;
  return std::min<uint32_t>(std::min<uint32_t>(T, kMaxCalibTokens),
                            std::min<uint32_t>(max_chunk, gate_hc_rows));
}

uint32_t resolve_prefill_layer_group(const char* env_layered,
                                     const char* env_group,
                                     uint32_t num_layers) noexcept {
  const uint32_t L = (num_layers > 0u) ? num_layers : 40u;
  if (!parse_runner_bool_env("ARCJET_LAYERED_PREFILL", env_layered, /*default_val=*/true)) {
    return L;
  }
  const uint32_t default_group = std::min<uint32_t>(8u, L);
  if (env_group == nullptr || env_group[0] == '\0') return default_group;
  errno = 0;
  char* end = nullptr;
  const unsigned long parsed = std::strtoul(env_group, &end, 10);
  if (errno == 0 && end != env_group && *end == '\0' && parsed >= 1ul && parsed <= 256ul) {
    return std::min<uint32_t>(static_cast<uint32_t>(parsed), L);
  }
  std::fprintf(stderr,
               "[arcjet-prefill] WARNING: invalid ARCJET_PREFILL_LAYER_GROUP='%s' (expected 1..%u); "
               "using %u\n",
               env_group, L, default_group);
  return default_group;
}

/// `ARCJET_ENGRAM_WARM_NEXT` (default on; `0`/`false`/`off` = off): read the n-gram rows of the next prompt chunk ahead.
bool engram_warm_next_enabled() noexcept {
  return parse_runner_bool_env("ARCJET_ENGRAM_WARM_NEXT", std::getenv("ARCJET_ENGRAM_WARM_NEXT"),
                               /*default_val=*/true);
}

ResolvedEngramMode resolve_engram_open_mode(const char* env_mode,
                                            bool opt_pin_engram_ram) noexcept {
  if (opt_pin_engram_ram) {
    return ResolvedEngramMode{/*pin_in_ram=*/true, /*direct_io=*/false};
  }
  if (env_mode == nullptr || env_mode[0] == '\0') {
    return ResolvedEngramMode{/*pin_in_ram=*/false, /*direct_io=*/true};
  }
  if (runner_eq_icase(env_mode, "pin") || runner_eq_icase(env_mode, "ram")) {
    return ResolvedEngramMode{/*pin_in_ram=*/true, /*direct_io=*/false};
  }
  if (runner_eq_icase(env_mode, "direct") || runner_eq_icase(env_mode, "stream") ||
      runner_eq_icase(env_mode, "odirect") || runner_eq_icase(env_mode, "o_direct")) {
    return ResolvedEngramMode{/*pin_in_ram=*/false, /*direct_io=*/true};
  }
  if (runner_eq_icase(env_mode, "mmap") || runner_eq_icase(env_mode, "buffered")) {
    return ResolvedEngramMode{/*pin_in_ram=*/false, /*direct_io=*/false};
  }
  std::fprintf(stderr,
               "[arcjet-engram] WARNING: unrecognized ARCJET_ENGRAM_MODE='%s' "
               "(expected direct|stream|mmap|pin); defaulting to direct\n",
               env_mode);
  return ResolvedEngramMode{/*pin_in_ram=*/false, /*direct_io=*/true};
}

bool resolve_batched_spec_decode(const char* env_val, bool default_val) noexcept {
  return parse_runner_bool_env("ARCJET_BATCHED_SPEC_DECODE", env_val, default_val);
}

bool resolve_fast_batch_spec_env(const char* env_val, bool default_val) noexcept {
  return parse_runner_bool_env("ARCJET_FAST_BATCH_SPEC", env_val, default_val);
}

uint64_t FastBatchSpecPlan::signature_bits() const noexcept {
  uint64_t bits = 0ULL;
  if (fast_enabled) bits |= (1ULL << 0);
  if (use_fast_linear) bits |= (1ULL << 1);
  if (use_fused_hc_norm) bits |= (1ULL << 2);
  if (eliminate_redundant_dn_copies) bits |= (1ULL << 3);
  bits |= (static_cast<uint64_t>(head_mode) & 0xFULL) << 4;
  bits |= (static_cast<uint64_t>(head_k2) & 0xFFFFULL) << 8;
  return bits;
}

FastBatchSpecPlan plan_fast_batch_spec(bool fast_enabled,
                                       uint32_t N_tot,
                                       uint32_t hidden_size,
                                       bool all_greedy,
                                       bool all_screened_sampled_ok,
                                       bool use_stochastic_draft,
                                       xe::gemv::TwoLevelHeadBackend tl_backend) noexcept {
  FastBatchSpecPlan plan{};
  if (!fast_enabled || N_tot == 0u) {
    return plan;
  }
  plan.fast_enabled = true;
  plan.use_fast_linear = true;
  plan.use_fused_hc_norm =
      (hidden_size > 0u && hidden_size <= 2048u && (hidden_size & 3u) == 0u);
  plan.eliminate_redundant_dn_copies = true;

  if (!use_stochastic_draft && N_tot <= xe::gemv::kTwoLevelGpuMaxM) {
    if (tl_backend == xe::gemv::TwoLevelHeadBackend::GpuXe) {
      if (all_greedy) {
        plan.head_mode = Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelGreedy;
        plan.head_k2 = xe::gemv::kTwoLevelDefaultK2Greedy;
      } else if (all_screened_sampled_ok) {
        plan.head_mode = Qwen4MtpRunner::BatchedHeadMode::kGpuTwoLevelSampled;
        plan.head_k2 = xe::gemv::kTwoLevelDefaultK2Sampled;
      }
    } else if (tl_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac &&
               N_tot <= xe::gemv::kTwoLevelMaxM && all_greedy) {
      plan.head_mode = Qwen4MtpRunner::BatchedHeadMode::kCpuTwoLevelGreedy;
      plan.head_k2 = xe::gemv::kTwoLevelDefaultK2Greedy;
    }
  }
  return plan;
}

ParkCopyBatchPlan plan_park_copy_batch(bool has_lazy_pending,
                                       bool shadow_parity_odd,
                                       uint32_t num_deltanet_layers,
                                       uint64_t h_backbone_bytes,
                                       uint64_t partial_res_hc_bytes) noexcept {
  ParkCopyBatchPlan plan{};
  plan.needs_lazy_flush = has_lazy_pending;
  plan.direct_from_shadow = shadow_parity_odd;
  plan.num_submissions = 1u;
  plan.includes_h_backbone = (h_backbone_bytes > 0u);
  plan.includes_partial_res_hc = (partial_res_hc_bytes > 0u);
  uint32_t ops = shadow_parity_odd ? (2u * num_deltanet_layers + 1u) : 1u;
  if (plan.includes_h_backbone) ++ops;
  if (plan.includes_partial_res_hc) ++ops;
  plan.num_copy_ops = ops;
  return plan;
}

ParkCopyBatchPlan plan_unpark_copy_batch(uint64_t h_backbone_bytes,
                                         uint64_t partial_res_hc_bytes) noexcept {
  ParkCopyBatchPlan plan{};
  plan.needs_lazy_flush = false;
  plan.direct_from_shadow = false;
  plan.num_submissions = 1u;
  plan.includes_h_backbone = (h_backbone_bytes > 0u);
  plan.includes_partial_res_hc = (partial_res_hc_bytes > 0u);
  uint32_t ops = 1u;
  if (plan.includes_h_backbone) ++ops;
  if (plan.includes_partial_res_hc) ++ops;
  plan.num_copy_ops = ops;
  return plan;
}

namespace {

constexpr uint32_t kMaxEmbeddedVocabId = 512000u;

struct Gpt2ReverseByteTable {
  std::array<int16_t, 512> cp_to_byte;
  Gpt2ReverseByteTable() {
    cp_to_byte.fill(-1);
    uint32_t extra = 0u;
    for (uint32_t b = 0u; b < 256u; ++b) {
      const bool direct = (b >= 33u && b <= 126u) || (b >= 161u && b <= 172u) ||
                          (b >= 174u && b <= 255u);
      const uint32_t cp = direct ? b : (256u + extra++);
      cp_to_byte[cp] = static_cast<int16_t>(b);
    }
  }
};

const Gpt2ReverseByteTable& gpt2_rev_table() {
  static const Gpt2ReverseByteTable tbl;
  return tbl;
}

void append_utf8_codepoint(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

uint32_t decode_next_utf8_cp(std::string_view s, size_t& pos) noexcept {
  const uint8_t b0 = static_cast<uint8_t>(s[pos]);
  if (b0 <= 0x7Fu) {
    ++pos;
    return b0;
  }
  if (b0 >= 0xC2u && b0 <= 0xDFu && pos + 1u < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
    if ((b1 & 0xC0u) == 0x80u) {
      pos += 2u;
      return ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
    }
  } else if (b0 >= 0xE0u && b0 <= 0xEFu && pos + 2u < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
    const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u &&
        !(b0 == 0xE0u && b1 < 0xA0u) && !(b0 == 0xEDu && b1 > 0x9Fu)) {
      pos += 3u;
      return ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
    }
  } else if (b0 >= 0xF0u && b0 <= 0xF4u && pos + 3u < s.size()) {
    const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
    const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
    const uint8_t b3 = static_cast<uint8_t>(s[pos + 3u]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u &&
        !(b0 == 0xF0u && b1 < 0x90u) && !(b0 == 0xF4u && b1 > 0x8Fu)) {
      pos += 4u;
      return ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
    }
  }
  ++pos;
  return 0xFFFDu;
}

std::string decode_gpt2_piece(std::string_view token) {
  const auto& tbl = gpt2_rev_table();
  std::string raw;
  raw.reserve(token.size());
  size_t pos = 0u;
  while (pos < token.size()) {
    const uint32_t cp = decode_next_utf8_cp(token, pos);
    if (cp < tbl.cp_to_byte.size() && tbl.cp_to_byte[cp] >= 0) {
      raw.push_back(static_cast<char>(tbl.cp_to_byte[cp]));
    } else {
      append_utf8_codepoint(raw, cp);
    }
  }
  return raw;
}

struct VocabJsonScanner {
  std::string_view s;
  size_t pos = 0u;

  void skip_ws() noexcept {
    while (pos < s.size()) {
      const char c = s[pos];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos;
      } else {
        break;
      }
    }
  }

  bool consume(char ch) noexcept {
    skip_ws();
    if (pos < s.size() && s[pos] == ch) {
      ++pos;
      return true;
    }
    return false;
  }

  bool parse_hex4(uint32_t& out) noexcept {
    if (pos + 4u > s.size()) return false;
    uint32_t val = 0u;
    for (int i = 0; i < 4; ++i) {
      const char c = s[pos++];
      val <<= 4u;
      if (c >= '0' && c <= '9') {
        val |= static_cast<uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        val |= static_cast<uint32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        val |= static_cast<uint32_t>(c - 'A' + 10);
      } else {
        return false;
      }
    }
    out = val;
    return true;
  }

  bool parse_string(std::string& out) {
    skip_ws();
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
      const char c = s[pos++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos >= s.size()) return false;
        const char esc = s[pos++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0u;
            if (!parse_hex4(cp)) return false;
            if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 6u <= s.size() &&
                s[pos] == '\\' && s[pos + 1u] == 'u') {
              const size_t saved_pos = pos;
              pos += 2u;
              uint32_t lo = 0u;
              if (parse_hex4(lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
              } else {
                pos = saved_pos;
              }
            }
            append_utf8_codepoint(out, cp);
            break;
          }
          default:
            return false;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool skip_string() noexcept {
    skip_ws();
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    while (pos < s.size()) {
      const char c = s[pos++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos >= s.size()) return false;
        ++pos;
      }
    }
    return false;
  }

  bool parse_uint(uint64_t& out) noexcept {
    skip_ws();
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
    uint64_t val = 0ULL;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
      const uint32_t d = static_cast<uint32_t>(s[pos++] - '0');
      if (val > (UINT64_MAX - d) / 10ULL) return false;
      val = val * 10ULL + d;
    }
    out = val;
    return true;
  }

  bool skip_value(int depth) noexcept {
    if (depth > 64) return false;
    skip_ws();
    if (pos >= s.size()) return false;
    const char c = s[pos];
    if (c == '"') return skip_string();
    if (c == '{') {
      ++pos;
      if (consume('}')) return true;
      for (;;) {
        if (!skip_string()) return false;
        if (!consume(':')) return false;
        if (!skip_value(depth + 1)) return false;
        if (consume(',')) continue;
        return consume('}');
      }
    }
    if (c == '[') {
      ++pos;
      if (consume(']')) return true;
      for (;;) {
        if (!skip_value(depth + 1)) return false;
        if (consume(',')) continue;
        return consume(']');
      }
    }
    if (c == 't' && s.substr(pos, 4u) == "true") {
      pos += 4u;
      return true;
    }
    if (c == 'f' && s.substr(pos, 5u) == "false") {
      pos += 5u;
      return true;
    }
    if (c == 'n' && s.substr(pos, 4u) == "null") {
      pos += 4u;
      return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      if (c == '-') ++pos;
      if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
      while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
      if (pos < s.size() && s[pos] == '.') {
        ++pos;
        if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
      }
      if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
        ++pos;
        if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
        if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
      }
      return true;
    }
    return false;
  }
};

Result<void> parse_vocab_object_into(VocabJsonScanner& sc,
                                     EmbeddedVocabTable& table,
                                     int wrap_depth) {
  if (wrap_depth > 2) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                             "Embedded vocab JSON wrapper depth exceeded");
  }
  if (!sc.consume('{')) {
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Embedded vocab JSON must be an object");
  }
  auto set_piece = [&](uint32_t id, std::string piece) {
    if (id >= kMaxEmbeddedVocabId) return;
    if (id >= table.id_to_piece.size()) {
      table.id_to_piece.resize(static_cast<size_t>(id) + 1u);
    }
    table.id_to_piece[id] = std::move(piece);
  };

  if (sc.consume('}')) return Result<void>::Ok();
  std::string key;
  std::string val_str;
  for (;;) {
    if (!sc.parse_string(key)) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Malformed key in embedded vocab JSON");
    }
    if (!sc.consume(':')) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Expected ':' in embedded vocab JSON");
    }
    sc.skip_ws();
    if (key == "tokenizer_json") {
      if (sc.pos < sc.s.size() && sc.s[sc.pos] == '"') {
        if (!sc.parse_string(val_str)) {
          return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "Malformed wrapped tokenizer_json string");
        }
        VocabJsonScanner inner{val_str, 0u};
        auto ir = parse_vocab_object_into(inner, table, wrap_depth + 1);
        if (!ir.ok()) return ir;
      } else if (sc.pos < sc.s.size() && sc.s[sc.pos] == '{') {
        auto ir = parse_vocab_object_into(sc, table, wrap_depth + 1);
        if (!ir.ok()) return ir;
      } else if (!sc.skip_value(0)) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Malformed tokenizer_json value");
      }
    } else if (key == "model" && sc.pos < sc.s.size() && sc.s[sc.pos] == '{') {
      ++sc.pos;
      if (!sc.consume('}')) {
        std::string mkey;
        for (;;) {
          if (!sc.parse_string(mkey) || !sc.consume(':')) {
            return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Malformed model object");
          }
          sc.skip_ws();
          if (mkey == "vocab" && sc.pos < sc.s.size() && sc.s[sc.pos] == '{') {
            ++sc.pos;
            if (!sc.consume('}')) {
              std::string tok_str;
              for (;;) {
                if (!sc.parse_string(tok_str) || !sc.consume(':')) {
                  return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Malformed model.vocab");
                }
                uint64_t tid = 0ULL;
                if (!sc.parse_uint(tid) || tid >= kMaxEmbeddedVocabId) {
                  return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Invalid id in model.vocab");
                }
                set_piece(static_cast<uint32_t>(tid), decode_gpt2_piece(tok_str));
                if (sc.consume(',')) continue;
                if (!sc.consume('}')) {
                  return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Unterminated model.vocab");
                }
                break;
              }
            }
          } else {
            if (!sc.skip_value(0)) {
              return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Malformed model field");
            }
          }
          if (sc.consume(',')) continue;
          if (!sc.consume('}')) {
            return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Unterminated model object");
          }
          break;
        }
      }
    } else if (key == "added_tokens" && sc.pos < sc.s.size() && sc.s[sc.pos] == '[') {
      ++sc.pos;
      if (!sc.consume(']')) {
        for (;;) {
          sc.skip_ws();
          if (sc.pos < sc.s.size() && sc.s[sc.pos] == '{') {
            ++sc.pos;
            bool has_id = false;
            bool has_content = false;
            uint64_t tid = 0ULL;
            std::string content;
            if (!sc.consume('}')) {
              std::string akey;
              for (;;) {
                if (!sc.parse_string(akey) || !sc.consume(':')) {
                  return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Malformed added_tokens");
                }
                if (akey == "id") {
                  if (sc.parse_uint(tid)) has_id = true;
                  else if (!sc.skip_value(0)) {
                    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Bad added_tokens.id");
                  }
                } else if (akey == "content") {
                  if (sc.parse_string(content)) has_content = true;
                  else if (!sc.skip_value(0)) {
                    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                             "Bad added_tokens.content");
                  }
                } else if (!sc.skip_value(0)) {
                  return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Bad added_tokens field");
                }
                if (sc.consume(',')) continue;
                if (!sc.consume('}')) {
                  return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                           "Unterminated added_tokens entry");
                }
                break;
              }
            }
            if (has_id && has_content && tid < kMaxEmbeddedVocabId) {
              set_piece(static_cast<uint32_t>(tid), std::move(content));
            }
          } else if (!sc.skip_value(0)) {
            return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Bad added_tokens element");
          }
          if (sc.consume(',')) continue;
          if (!sc.consume(']')) {
            return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Unterminated added_tokens");
          }
          break;
        }
      }
    } else if (key == "tokenizer_tokens" && sc.pos < sc.s.size() && sc.s[sc.pos] == '[') {
      ++sc.pos;
      if (!sc.consume(']')) {
        uint32_t idx = 0u;
        for (;;) {
          if (!sc.parse_string(val_str)) {
            return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                     "Bad element in tokenizer_tokens");
          }
          if (idx < kMaxEmbeddedVocabId) {
            set_piece(idx, decode_gpt2_piece(val_str));
          }
          ++idx;
          if (sc.consume(',')) continue;
          if (!sc.consume(']')) {
            return Result<void>::Err(ErrorCode::CORRUPT_FORMAT,
                                     "Unterminated tokenizer_tokens");
          }
          break;
        }
      }
    } else {
      if (!sc.skip_value(0)) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Malformed field in vocab JSON");
      }
    }
    if (sc.consume(',')) continue;
    if (!sc.consume('}')) {
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "Unterminated embedded vocab JSON");
    }
    break;
  }
  return Result<void>::Ok();
}

}  // namespace

void EmbeddedVocabTable::build_trie() {
  root_next.fill(0u);
  trie_nodes.clear();
  trie_edge_bytes.clear();
  trie_edge_children.clear();

  struct Entry {
    std::string_view piece;
    uint32_t id;
  };
  std::vector<Entry> entries;
  entries.reserve(id_to_piece.size());
  for (uint32_t id = 0u; id < static_cast<uint32_t>(id_to_piece.size()); ++id) {
    const std::string& piece = id_to_piece[id];
    if (piece.empty() || vision::is_forbidden_draft_id(id)) continue;
    entries.push_back(Entry{std::string_view(piece), id});
  }
  if (entries.empty()) return;

  // Sort lexicographically by (piece, id) and deduplicate identical pieces keeping lowest ID.
  std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) noexcept {
    if (a.piece != b.piece) return a.piece < b.piece;
    return a.id < b.id;
  });
  size_t uniq = 0u;
  for (size_t i = 0u; i < entries.size(); ++i) {
    if (uniq == 0u || entries[i].piece != entries[uniq - 1u].piece) {
      entries[uniq++] = entries[i];
    }
  }
  entries.resize(uniq);

  // BFS construction packs shallow hot prefix nodes contiguously at the front of the flat arrays
  // with zero recursion and strictly ascending edge bytes per node.
  struct RangeTask {
    uint32_t node_idx;
    uint32_t lo;
    uint32_t hi;
    uint32_t depth;
  };
  trie_nodes.reserve(entries.size() * 2u);
  trie_edge_bytes.reserve(entries.size() * 2u);
  trie_edge_children.reserve(entries.size() * 2u);
  trie_nodes.emplace_back();  // node 0 = root

  std::vector<RangeTask> queue;
  queue.reserve(entries.size() * 2u);
  queue.push_back(RangeTask{0u, 0u, static_cast<uint32_t>(entries.size()), 0u});

  for (size_t qhead = 0u; qhead < queue.size(); ++qhead) {
    const RangeTask task = queue[qhead];
    uint32_t idx = task.lo;
    if (entries[idx].piece.size() == task.depth) {
      trie_nodes[task.node_idx].token_id = entries[idx].id;
      ++idx;
    }
    if (idx >= task.hi) continue;

    const uint32_t first_edge = static_cast<uint32_t>(trie_edge_bytes.size());
    while (idx < task.hi) {
      const uint8_t b = static_cast<uint8_t>(entries[idx].piece[task.depth]);
      uint32_t run_end = idx + 1u;
      while (run_end < task.hi &&
             static_cast<uint8_t>(entries[run_end].piece[task.depth]) == b) {
        ++run_end;
      }
      const uint32_t child = static_cast<uint32_t>(trie_nodes.size());
      trie_nodes.emplace_back();
      if (task.node_idx == 0u) {
        root_next[b] = child;
      } else {
        trie_edge_bytes.push_back(b);
        trie_edge_children.push_back(child);
      }
      queue.push_back(RangeTask{child, idx, run_end, task.depth + 1u});
      idx = run_end;
    }
    if (task.node_idx != 0u) {
      trie_nodes[task.node_idx].first_edge = first_edge;
      trie_nodes[task.node_idx].edge_count =
          static_cast<uint16_t>(trie_edge_bytes.size() - first_edge);
    }
  }
  trie_nodes.shrink_to_fit();
  trie_edge_bytes.shrink_to_fit();
  trie_edge_children.shrink_to_fit();
}

bool EmbeddedVocabTable::encode(std::string_view text, std::vector<uint32_t>* out) const {
  if (out == nullptr || text.empty() || trie_nodes.empty()) {
    return false;
  }
  const size_t start_sz = out->size();
  const size_t n = text.size();
  const auto* bytes = reinterpret_cast<const uint8_t*>(text.data());
  const TrieNode* nodes = trie_nodes.data();
  const uint8_t* edge_b = trie_edge_bytes.data();
  const uint32_t* edge_c = trie_edge_children.data();

  size_t pos = 0u;
  while (pos < n) {
    uint32_t cur = root_next[bytes[pos]];
    if (cur == 0u) {
      out->resize(start_sz);
      return false;
    }
    uint32_t best_id = UINT32_MAX;
    size_t best_end = pos;
    size_t p = pos + 1u;
    for (;;) {
      const TrieNode& nd = nodes[cur];
      if (nd.token_id != UINT32_MAX) {
        best_id = nd.token_id;
        best_end = p;
      }
      if (p >= n || nd.edge_count == 0u) break;
      const uint8_t target = bytes[p];
      const uint32_t first = nd.first_edge;
      const uint32_t cnt = nd.edge_count;
      uint32_t next_node = 0u;
      if (cnt <= 16u) {
        for (uint32_t i = 0u; i < cnt; ++i) {
          const uint8_t eb = edge_b[first + i];
          if (eb >= target) {
            if (eb == target) next_node = edge_c[first + i];
            break;
          }
        }
      } else {
        uint32_t lo = 0u;
        uint32_t hi = cnt;
        while (lo < hi) {
          const uint32_t mid = lo + ((hi - lo) >> 1u);
          if (edge_b[first + mid] < target) {
            lo = mid + 1u;
          } else {
            hi = mid;
          }
        }
        if (lo < cnt && edge_b[first + lo] == target) {
          next_node = edge_c[first + lo];
        }
      }
      if (next_node == 0u) break;
      cur = next_node;
      ++p;
    }
    if (best_id == UINT32_MAX) {
      out->resize(start_sz);
      return false;
    }
    out->push_back(best_id);
    pos = best_end;
  }
  return out->size() > start_sz;
}

Result<std::shared_ptr<EmbeddedVocabTable>> parse_embedded_vocab_json(std::string_view json_text) {
  using R = Result<std::shared_ptr<EmbeddedVocabTable>>;
  if (json_text.empty()) {
    return R::Err(ErrorCode::INVALID_ARGUMENT, "Empty embedded vocab JSON");
  }
  auto table = std::make_shared<EmbeddedVocabTable>();
  VocabJsonScanner sc{json_text, 0u};
  auto pr = parse_vocab_object_into(sc, *table, 0);
  if (!pr.ok()) return R::Err(pr.error(), pr.message());
  if (table->id_to_piece.empty()) {
    return R::Err(ErrorCode::CORRUPT_FORMAT, "No vocab entries found in embedded tokenizer JSON");
  }
  table->build_trie();
  return R::Ok(std::move(table));
}

Result<std::shared_ptr<EmbeddedVocabTable>> load_embedded_vocab_from_arcjet(
    const std::string& arcjet_path) {
  using R = Result<std::shared_ptr<EmbeddedVocabTable>>;
  if (arcjet_path.empty()) {
    return R::Err(ErrorCode::INVALID_ARGUMENT, "Empty .arcjet path");
  }
  std::ifstream ifs(arcjet_path, std::ios::binary);
  if (!ifs.is_open()) {
    return R::Err(ErrorCode::IO_ERROR, "Failed to open .arcjet file: " + arcjet_path);
  }
  ArcjetHeader hdr{};
  ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (!ifs || std::memcmp(hdr.magic, "ARCJ\0\0\0\1", 8) != 0) {
    return R::Err(ErrorCode::CORRUPT_FORMAT, "Invalid .arcjet header magic");
  }
  if (hdr.metadata_kv_size == 0ULL ||
      (hdr.flags & header_flags::kHasEmbeddedTokenizer) == 0u) {
    return R::Err(ErrorCode::UNSUPPORTED, "No embedded tokenizer metadata in .arcjet file");
  }
  if (hdr.metadata_kv_size > 128ULL * 1024ULL * 1024ULL) {
    return R::Err(ErrorCode::CORRUPT_FORMAT, "Metadata KV blob exceeds 128 MiB limit");
  }
  std::string kv_blob(static_cast<size_t>(hdr.metadata_kv_size), '\0');
  ifs.seekg(static_cast<std::streamoff>(hdr.metadata_kv_offset), std::ios::beg);
  ifs.read(kv_blob.data(), static_cast<std::streamsize>(hdr.metadata_kv_size));
  if (!ifs) {
    return R::Err(ErrorCode::IO_ERROR, "Truncated metadata KV blob in .arcjet file");
  }
  return parse_embedded_vocab_json(kv_blob);
}

bool prefill_f16_in_supported(const xe::QuantMatrixView& W, uint32_t K_pad) noexcept {
  if (W.cols == 0u || K_pad < W.cols) return false;
  if (W.dtype == ArcjetDType::FP16_XE) {
    return (K_pad % 32u) == 0u;
  }
  if (W.dtype == ArcjetDType::W4_XE || W.dtype == ArcjetDType::W8_XE ||
      W.dtype == ArcjetDType::Q8_0_XE) {
    const uint32_t eff_gs = (W.group_size > 0u) ? static_cast<uint32_t>(W.group_size) : 32u;
    if (eff_gs != 32u && eff_gs != 128u) return false;
    return (K_pad % eff_gs) == 0u;
  }
  return false;
}

uint32_t resolve_moe_superchunk_size(const char* env_val,
                                     uint32_t max_chunk,
                                     uint32_t max_seq_len,
                                     bool compact_qsa) noexcept {
  if (env_val == nullptr || env_val[0] == '\0') return 0u;
  constexpr uint32_t kMicro = 512u;
  constexpr uint32_t kMaxSuper = 4096u;
  for (const char* p = env_val; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') {
      if (should_warn_once_env(std::string("ARCJET_MOE_SUPERCHUNK=") + env_val)) {
        std::fprintf(stderr,
                     "[arcjet-prefill] WARNING: invalid ARCJET_MOE_SUPERCHUNK='%s' "
                     "(expected 0 or multiple of 512 in 512..4096); using default 0\n",
                     env_val);
      }
      return 0u;
    }
  }
  errno = 0;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(env_val, &end, 10);
  if (errno == ERANGE || end == env_val || *end != '\0' || parsed > kMaxSuper) {
    if (should_warn_once_env(std::string("ARCJET_MOE_SUPERCHUNK=") + env_val)) {
      std::fprintf(stderr,
                   "[arcjet-prefill] WARNING: invalid ARCJET_MOE_SUPERCHUNK='%s' "
                   "(expected 0 or multiple of 512 in 512..4096); using default 0\n",
                   env_val);
    }
    return 0u;
  }
  const uint32_t v = static_cast<uint32_t>(parsed);
  if (v == 0u) return 0u;
  if ((v % kMicro) != 0u) {
    if (should_warn_once_env(std::string("ARCJET_MOE_SUPERCHUNK=") + env_val)) {
      std::fprintf(stderr,
                   "[arcjet-prefill] WARNING: invalid ARCJET_MOE_SUPERCHUNK='%s' "
                   "(must be a multiple of %u); using default 0\n",
                   env_val, kMicro);
    }
    return 0u;
  }
  uint32_t cap = max_seq_len;
  if (!compact_qsa && max_chunk > 0u) {
    // ADR-0002: without compact QSA scratch, cap super-chunk <= max_chunk so dense visible mask
    // never pushes scratch_arena above the 2 GiB single-allocation limit.
    cap = std::min<uint32_t>(cap, max_chunk);
  }
  const uint32_t clamped = std::min<uint32_t>(v, cap);
  return (clamped / kMicro) * kMicro;
}

bool resolve_hybrid_prefill_decode(const char* env_val, bool default_val) noexcept {
  return parse_runner_bool_env("ARCJET_HYBRID_PREFILL_DECODE", env_val, default_val);
}

bool decode_select_is_greedy(const GenerationRequest& req) noexcept {
  return (req.temperature <= 0.0f || req.top_k == 1u || req.top_p <= 0.0f || req.min_p > 1.0f);
}

HybridPrefillPlan plan_hybrid_prefill_batch(uint32_t prefill_rem,
                                            uint32_t active_decodes,
                                            uint32_t token_budget) noexcept {
  HybridPrefillPlan plan{};
  plan.decode_tokens = std::min<uint32_t>(active_decodes, token_budget);
  const uint32_t rem = token_budget - plan.decode_tokens;
  plan.prefill_tokens = std::min<uint32_t>(prefill_rem, rem);
  plan.total_tokens = plan.prefill_tokens + plan.decode_tokens;
  plan.piggybacked = (plan.prefill_tokens > 0u && plan.decode_tokens > 0u);
  return plan;
}

Result<void> write_ajtrac01(const std::string& path, const AjTraceData& trace) {
  if (path.empty()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "write_ajtrac01: empty output path");
  }
  if (trace.hidden_size == 0u || trace.aux_dim != 3u * trace.hidden_size) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "write_ajtrac01: invalid hidden_size or aux_dim != 3*H");
  }
  const uint64_t n_tok = static_cast<uint64_t>(trace.prompt_len) + trace.gen_len;
  if (trace.tokens.size() != n_tok) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "write_ajtrac01: tokens.size() mismatch");
  }
  if (trace.emb_f16.size() != n_tok * trace.hidden_size) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "write_ajtrac01: emb_f16.size() mismatch");
  }
  if (trace.aux_f16.size() != n_tok * trace.aux_dim) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "write_ajtrac01: aux_f16.size() mismatch");
  }
  if (trace.gen_hidden_f16.size() != static_cast<uint64_t>(trace.gen_len) * trace.hidden_size) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "write_ajtrac01: gen_hidden_f16.size() mismatch");
  }
  if (trace.has_mtp && trace.mtp_top3.size() != trace.gen_len) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "write_ajtrac01: mtp_top3.size() mismatch");
  }

  const std::string tmp_path = path + ".tmp";
  std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "write_ajtrac01: failed to open " + tmp_path);
  }

  static constexpr char kMagic[8] = {'A', 'J', 'T', 'R', 'A', 'C', '0', '1'};
  const uint32_t hdr[6] = {
      trace.prompt_len,
      trace.gen_len,
      trace.hidden_size,
      trace.aux_dim,
      trace.has_mtp ? 1u : 0u,
      0u,
  };
  ofs.write(kMagic, 8);
  ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
  if (!trace.tokens.empty()) {
    ofs.write(reinterpret_cast<const char*>(trace.tokens.data()),
              static_cast<std::streamsize>(trace.tokens.size() * sizeof(uint32_t)));
  }
  if (!trace.emb_f16.empty()) {
    ofs.write(reinterpret_cast<const char*>(trace.emb_f16.data()),
              static_cast<std::streamsize>(trace.emb_f16.size() * sizeof(uint16_t)));
  }
  if (!trace.aux_f16.empty()) {
    ofs.write(reinterpret_cast<const char*>(trace.aux_f16.data()),
              static_cast<std::streamsize>(trace.aux_f16.size() * sizeof(uint16_t)));
  }
  if (!trace.gen_hidden_f16.empty()) {
    ofs.write(reinterpret_cast<const char*>(trace.gen_hidden_f16.data()),
              static_cast<std::streamsize>(trace.gen_hidden_f16.size() * sizeof(uint16_t)));
  }
  if (trace.has_mtp) {
    for (const auto& mt : trace.mtp_top3) {
      for (uint32_t k = 0u; k < 3u; ++k) {
        ofs.write(reinterpret_cast<const char*>(&mt.ids[k]), sizeof(uint32_t));
        ofs.write(reinterpret_cast<const char*>(&mt.probs[k]), sizeof(float));
      }
    }
  }
  ofs.flush();
  if (!ofs.good()) {
    ofs.close();
    std::remove(tmp_path.c_str());
    return Result<void>::Err(ErrorCode::IO_ERROR, "write_ajtrac01: write failed for " + tmp_path);
  }
  ofs.close();
  if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
    std::remove(tmp_path.c_str());
    return Result<void>::Err(ErrorCode::IO_ERROR, "write_ajtrac01: atomic rename failed for " + path);
  }
  return Result<void>::Ok();
}

Qwen4Runner::Qwen4Runner()
    : batched_spec_decode_(
          resolve_batched_spec_decode(std::getenv("ARCJET_BATCHED_SPEC_DECODE"), true)),
      owned_dev_(std::make_unique<runtime::ZeDeviceSession>()),
      ctx_(owned_dev_->ctx),
      modules_(owned_dev_->modules),
      allocator_(owned_dev_->allocator),
      dev_(*owned_dev_) {}

Qwen4Runner::Qwen4Runner(runtime::ZeDeviceSession& session)
    : batched_spec_decode_(
          resolve_batched_spec_decode(std::getenv("ARCJET_BATCHED_SPEC_DECODE"), true)),
      ctx_(session.ctx),
      modules_(session.modules),
      allocator_(session.allocator),
      dev_(session) {}

Qwen4Runner::~Qwen4Runner() {
  batch_spec_ready_pub_.set_ready(false);
  ensure_disk_cache_ready();
  // Detach shadow piece table pointers before embedded_vocab_ / mtp_runner_ teardown.
  mtp_runner_.set_shadow_piece_table(nullptr, {});
  park_cl_.shutdown();
  // Destroy DFlash2 & disk_cache_ BEFORE owned_dev_/ctx_ so arenas release cleanly.
  shutdown_dflash2_provider();
  disk_cache_.reset();
  if (dual_pivot_tok_dev_ != nullptr) {
    allocator_.free_device_arena(dual_pivot_tok_dev_);
    dual_pivot_tok_dev_ = nullptr;
  }
  xe::gemv::token_select_free_scratch(&ctx_, dual_pivot_scratch_);
}

void Qwen4Runner::set_shadow_piece_table(const std::vector<std::string>* id_to_piece,
                                         PromptLookupProposer::ShadowEncodeFn encode_fn) {
  shadow_piece_table_ = id_to_piece;
  mtp_runner_.set_shadow_piece_table(id_to_piece, std::move(encode_fn));
}

PromptIngestStats Qwen4Runner::ingest_prompt_tokens(const uint32_t* tokens, size_t count) {
  const std::vector<std::string>* pieces =
      (shadow_piece_table_ != nullptr)
          ? shadow_piece_table_
          : (embedded_vocab_ ? &embedded_vocab_->id_to_piece : nullptr);
  const bool is_code_or_tool = classify_prompt_is_code_or_tool(tokens, count, pieces);
  return mtp_runner_.ingest_prompt(tokens, count, is_code_or_tool);
}

Result<void> Qwen4Runner::load(const LoadOptions& opts) {
  ensure_disk_cache_ready();
  loaded_ = false;
  sync_batched_spec_ready_published();
  park_cl_.shutdown();
  if (shadow_piece_table_ == nullptr) {
    mtp_runner_.set_shadow_piece_table(nullptr, {});
    embedded_vocab_.reset();
  }
  decode_graph_.shutdown();
  shutdown_dflash2_provider();
  mtp_runner_.shutdown();
  batch_spec_.shutdown();
  graph_and_mtp_inhibited_ = false;
  use_decode_graph_ = requested_decode_graph_;
  if (opts.model_path.empty()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Qwen4Runner::load: empty model_path");
  }

  // Context, kernel modules and allocator: brought up once per process by the session (idempotent).
  auto r = dev_.init(opts.min_host_headroom_bytes);
  if (!r.ok()) return r;

  exec_.ctx = &ctx_;
  exec_.modules = &modules_;
  exec_.cmd_list = ctx_.primary_cmd_list();
  exec_.auto_barrier = true;

  r = xe::seq::init(exec_);
  if (!r.ok()) return r;
  r = xe::gemv::init(exec_);
  if (!r.ok()) return r;
  r = xe::gemm::init(exec_);
  if (!r.ok()) return r;
  if (xe::gemv::lm_head_hi6_enabled() || xe::gemv::lm_head_proxy3_enabled() ||
      xe::gemv::lm_head_two_level_backend(xe::gemv::TwoLevelHeadBackend::Auto) !=
          xe::gemv::TwoLevelHeadBackend::Disabled ||
      xe::gemv::w4_draft_fast_enabled() ||
      parse_draft_bonus_rows_env(std::getenv("ARCJET_DRAFT_BONUS_ROWS"))) {
    r = xe::gemv::screened_lm_head_init(exec_);
    if (!r.ok()) return r;
  }

  r = weights_.load(opts.model_path, &allocator_, /*load_mtp=*/opts.enable_mtp, &ctx_);
  if (!r.ok()) return r;
  if (ctx_.is_initialized() && weights_.has_any_tensor_rotation()) {
    r = xe::seq::fwht_init(exec_);
    if (!r.ok()) return r;
  }
  log_moe_w4_dpas_path(weights_);

  const auto& cfg = weights_.config();
  const uint32_t max_seq = (opts.context_length > 0) ? opts.context_length : 32768u;
  qsa_compact_prefill_ =
      xe::seq::t39_qsa_compact_enabled() &&
      parse_runner_bool_env("ARCJET_QSA_COMPACT_PREFILL",
                            std::getenv("ARCJET_QSA_COMPACT_PREFILL"),
                            /*default_val=*/true);
  deltanet_fused_prefill_ =
      xe::seq::t39_dn_fused_enabled() &&
      parse_runner_bool_env("ARCJET_DELTANET_FUSED_PREFILL",
                            std::getenv("ARCJET_DELTANET_FUSED_PREFILL"),
                            /*default_val=*/true);
  layered_prefill_ = parse_runner_bool_env(
      "ARCJET_LAYERED_PREFILL", std::getenv("ARCJET_LAYERED_PREFILL"), /*default_val=*/true);
  batched_spec_decode_ =
      resolve_batched_spec_decode(std::getenv("ARCJET_BATCHED_SPEC_DECODE"), /*default_val=*/true);
  prefill_layer_group_ = resolve_prefill_layer_group(
      std::getenv("ARCJET_LAYERED_PREFILL"), std::getenv("ARCJET_PREFILL_LAYER_GROUP"),
      cfg.num_hidden_layers);
  const uint32_t max_chunk =
      resolve_prefill_max_chunk(std::getenv("ARCJET_PREFILL_CHUNK"), max_seq, qsa_compact_prefill_);
  moe_superchunk_ = resolve_moe_superchunk_size(
      std::getenv("ARCJET_MOE_SUPERCHUNK"), max_chunk, max_seq, qsa_compact_prefill_);
  const uint32_t alloc_chunk = (moe_superchunk_ > 0u) ? moe_superchunk_ : max_chunk;
  qsa_hisa_ = xe::seq::qsa_hisa_enabled();
  qsa_indexer_i8_verify_ = xe::seq::qsa_indexer_i8_verify_enabled();
  qsa_indexer_i8_ = parse_runner_bool_env(
      "ARCJET_QSA_INDEXER_I8", std::getenv("ARCJET_QSA_INDEXER_I8"), /*default_val=*/false) ||
      qsa_indexer_i8_verify_;
  qsa_radix_topk_ = parse_qsa_radix_topk_env(std::getenv("ARCJET_QSA_RADIX_TOPK"));
  dn_state_bf16_ = xe::seq::deltanet_state_bf16_enabled();
  prefill_shared_i8_ = parse_runner_bool_env(
      "ARCJET_PREFILL_SHARED_I8", std::getenv("ARCJET_PREFILL_SHARED_I8"), /*default_val=*/false);
  kv_smooth_fwht_ = xe::seq::kv_smooth_fwht_enabled();
  prefill_w4a16_ = xe::gemm::prefill_w4a16_enabled();
  hybrid_prefill_decode_ = resolve_hybrid_prefill_decode(
      std::getenv("ARCJET_HYBRID_PREFILL_DECODE"), /*default_val=*/false);

  auto kv_quant_res = parse_kv_quant_mode(std::getenv("ARCJET_KV_QUANT"));
  if (!kv_quant_res.ok()) return Result<void>::Err(kv_quant_res.error(), kv_quant_res.message());
  const KvQuantMode kv_quant = kv_quant_res.value();

  auto kv_pool_res = parse_kv_pool_rows(std::getenv("ARCJET_KV_POOL_ROWS"), max_seq);
  if (!kv_pool_res.ok()) return Result<void>::Err(kv_pool_res.error(), kv_pool_res.message());
  const uint32_t kv_pool_rows = kv_pool_res.value();

  r = state_.allocate(cfg, weights_.indexer_n_heads(), weights_.indexer_head_dim(),
                      weights_.ple_embed_dim(), max_seq, alloc_chunk, &allocator_, kv_pool_rows,
                      kv_quant, qsa_compact_prefill_, qsa_hisa_, qsa_indexer_i8_, dn_state_bf16_);
  if (!r.ok()) return r;
  std::fprintf(stderr,
               "[arcjet-v16] hi6=%d proxy3=%d draft_bonus=%d w4_draft_fast=%d dn_bf16=%d "
               "qsa_i8_verify=%d qsa_radix=%d hc_fuse=%d xmx_verify=%d prefill_shared_i8=%d "
               "prefill_i8_group=%d rec_arena_mib=%.2f\n",
               weights_.has_hi6_lm_head() ? 1 : 0, weights_.has_proxy3_lm_head() ? 1 : 0,
               parse_draft_bonus_rows_env(std::getenv("ARCJET_DRAFT_BONUS_ROWS")) ? 1 : 0,
               xe::gemv::w4_draft_fast_enabled() ? 1 : 0, state_.deltanet_state_bf16() ? 1 : 0,
               qsa_indexer_i8_verify_ ? 1 : 0, qsa_radix_topk_ ? 1 : 0,
               xe::seq::hc_mix_norm_fused_enabled() ? 1 : 0,
               xe::mtp::xmx_verify_enabled() ? 1 : 0, prefill_shared_i8_ ? 1 : 0,
               xe::gemm::prefill_i8_group_enabled() ? 1 : 0,
               static_cast<double>(state_.recurrent_arena_bytes()) / (1024.0 * 1024.0));
  if (kv_quant != KvQuantMode::Fp16 || kv_pool_rows != max_seq) {
    std::fprintf(stderr,
                 "[arcjet-kv] quant=%s max_ctx=%u kv_pool_rows=%u max_chunk=%u "
                 "backbone_kv_bytes_per_tok=%llu\n",
                 kv_quant_mode_name(kv_quant), max_seq, kv_pool_rows, state_.max_chunk(),
                 static_cast<unsigned long long>(state_.kv_bytes_per_token()));
  }

  if (!opts.engram_path.empty()) {
    const ResolvedEngramMode emode =
        resolve_engram_open_mode(std::getenv("ARCJET_ENGRAM_MODE"), opts.pin_engram_ram);
    runtime::EngramOpenOptions eopts{};
    eopts.engram_path = opts.engram_path;
    eopts.pin_in_ram = emode.pin_in_ram;
    eopts.direct_io = emode.direct_io;
    eopts.min_host_headroom_bytes = opts.min_host_headroom_bytes;
    r = engram_.open(eopts);
    if (!r.ok()) return r;
    if (engram_.embed_dim() != weights_.ple_embed_dim()) {
      std::ostringstream oss;
      oss << "Engram embed_dim mismatch: file=" << engram_.embed_dim()
          << " vs model ple_value cols=" << weights_.ple_embed_dim();
      return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, oss.str());
    }
  }

  r = prefill_engram_event_.init(&ctx_);
  if (!r.ok()) return r;
  r = prefill_cl_.init(&ctx_, /*request_mutable=*/false);
  if (!r.ok()) return r;

  // Ticket 52 (v1.4) + Wave 2 Track W2-2: DecodeGraph / MtpRunner / DFlash2 / BatchSpec do not
  // yet execute NVFP4, FWHT-rotated Q8G32, per-tensor FWHT rotations, or untied [4096] ssm_norm.
  // Tear them down cleanly when inhibited and preserve `requested_decode_graph_` for later loads/swaps.
  const FastDecodeAndMtpPolicy fast_policy = evaluate_fast_decode_and_mtp_policy(
      requested_decode_graph_, kv_quant, kv_smooth_fwht_, weights_.has_any_tensor_rotation(),
      weights_.has_any_untied_ssm_norm());
  const bool disable_graph_and_mtp = fast_policy.inhibit;
  if (disable_graph_and_mtp) {
    disable_fast_decode_and_mtp();
    std::fprintf(stderr,
                 "[arcjet-kv] notice: disabling DecodeGraph/MTP/BatchSpec for kv_quant=%s fwht=%d "
                 "tensor_rot=%d untied_ssm_norm=%d "
                 "(running prefill & decode consistently via forward_layer_group)\n",
                 kv_quant_mode_name(kv_quant), kv_smooth_fwht_ ? 1 : 0,
                 weights_.has_any_tensor_rotation() ? 1 : 0,
                 weights_.has_any_untied_ssm_norm() ? 1 : 0);
  } else {
    graph_and_mtp_inhibited_ = false;
    use_decode_graph_ = fast_policy.effective_use_decode_graph;
  }

  // v1.8 Review 1 (#1): Register MTP fused HC modules unconditionally BEFORE DecodeGraph::init()
  // so --no-mtp & DecodeGraph runs on --hc-w4-mse (W4_XE + FP16_XE hc_inject) packs never fail!
  if (ctx_.is_initialized()) {
    auto mr = xe::mtp::init(exec_);
    if (!mr.ok()) return mr;
  }

  // Build static 40-layer Pre-Recorded Decode Graph (falls back cleanly if driver lacks mutable CL).
  if (!disable_graph_and_mtp) {
    auto dg_res = decode_graph_.init(&ctx_, &modules_, &allocator_, &engram_, &weights_, &state_,
                                     deltanet_sigmoid_gate_);
    if (!dg_res.ok() && dg_res.error() != ErrorCode::UNSUPPORTED) {
      return dg_res;
    }
  }

  // Ticket 52 (v1.4): Pre-allocate GPU Dual-Pivot token-select scratch once at load (0 steady-state allocs).
  if (ctx_.is_initialized() && dual_pivot_scratch_.device_buf == nullptr) {
    auto tsr = xe::gemv::token_select_init(exec_);
    if (tsr.ok()) {
      tsr = xe::gemv::token_select_alloc_scratch(&ctx_, dual_pivot_scratch_);
    }
    if (tsr.ok() && dual_pivot_tok_dev_ == nullptr) {
      auto atr = allocator_.alloc_device_arena(4096ULL);
      if (atr.ok()) {
        dual_pivot_tok_dev_ = static_cast<uint32_t*>(atr.value());
      } else {
        xe::gemv::token_select_free_scratch(&ctx_, dual_pivot_scratch_);
      }
    }
  }

  // v1.8 Wave 4: Resolve draft provider mode (`mtp|dflash2|auto`) & DFlash2 draft K BEFORE
  // `mtp_runner_.init()` so verify buffers (`verify_rows_cap_`, `verify_topk_cap_`) are sized
  // for `M <= 8` and `draft_head_` builds cleanly as static planar `W4_XE` rows when needed.
  const char* env_provider = !opts.draft_provider.empty() ? opts.draft_provider.c_str()
                                                          : std::getenv("ARCJET_DRAFT_PROVIDER");
  auto provider_res = parse_draft_provider_env(env_provider);
  if (!provider_res.ok()) {
    return Result<void>::Err(provider_res.error(), provider_res.message());
  }
  const DraftProviderKind requested_provider = provider_res.value();
  requested_draft_provider_ = requested_provider;
  draft_provider_kind_ = requested_provider;
  const char* env_dflash2_k =
      !opts.dflash2_k.empty() ? opts.dflash2_k.c_str() : std::getenv("ARCJET_DFLASH2_K");
  auto k_res = parse_dflash2_k_env(env_dflash2_k);
  if (!k_res.ok()) {
    return Result<void>::Err(k_res.error(), k_res.message());
  }
  const uint32_t req_dflash2_k = k_res.value();
  requested_dflash2_k_ = req_dflash2_k;

  // Initialize native 1-layer MTP Head speculative runner when enabled and present in .arcjet.
  if (!disable_graph_and_mtp && opts.enable_mtp && weights_.has_mtp()) {
    mtp_runner_.set_draft_provider_kind(requested_provider);
    mtp_runner_.set_dflash2_draft_k(req_dflash2_k);
    auto mr = mtp_runner_.init(&ctx_, &modules_, &allocator_, &engram_, &weights_, &state_,
                               deltanet_sigmoid_gate_);
    if (!mr.ok()) return mr;
    MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.draft_k = opts.mtp_draft_k;
    mcfg.adaptive_k = opts.mtp_adaptive;
    mcfg.prompt_lookup = opts.enable_prompt_lookup;
    mtp_runner_.set_config(mcfg);

    if (requested_provider != DraftProviderKind::kMtp) {
      auto dfr = init_dflash2_provider(opts);
      if (!dfr.ok()) {
        if (requested_provider == DraftProviderKind::kAuto) {
          std::fprintf(stderr,
                       "[arcjet-dflash2] WARNING: ARCJET_DRAFT_PROVIDER=auto could not load "
                       "DFlash2 (%s); falling back to blk.40 MTP\n",
                       dfr.message().c_str());
          draft_provider_kind_ = DraftProviderKind::kMtp;
          mtp_runner_.set_draft_provider_kind(DraftProviderKind::kMtp);
        } else {
          return dfr;
        }
      }
    }

    auto bsr = xe::gemv::token_select_init(exec_);
    if (bsr.ok()) bsr = batch_spec_.init(&ctx_, &allocator_, weights_);
    if (!bsr.ok()) {
      std::fprintf(stderr,
                   "[arcjet-batch-spec] WARNING: batched speculative workspace unavailable (%s); "
                   "falling back to 1-token batched decode\n",
                   bsr.message().c_str());
    }
  } else if (requested_provider == DraftProviderKind::kDflash2) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "ARCJET_DRAFT_PROVIDER=dflash2 requires MTP speculative verify runner (--mtp)");
  }

  r = open_disk_cache(opts, max_seq, state_.max_chunk());
  if (!r.ok()) return r;

  // v2.0 S4: Best-effort auto-load embedded `.arcjet` vocab piece table so `ingest_prompt()`
  // classifies code/tool vs plain chat accurately and enables AgSpec prompt suffix shadows.
  if (shadow_piece_table_ == nullptr) {
    auto vr = load_embedded_vocab_from_arcjet(opts.model_path);
    if (vr.ok() && vr.value() != nullptr) {
      embedded_vocab_ = vr.value();
      std::shared_ptr<const EmbeddedVocabTable> vref = embedded_vocab_;
      mtp_runner_.set_shadow_piece_table(
          &embedded_vocab_->id_to_piece,
          [vref](std::string_view text, std::vector<uint32_t>* out) -> bool {
            return vref->encode(text, out);
          });
    }
  }

  loaded_opts_ = opts;
  two_level_outliers_calibrated_ = false;
  two_level_calib_samples_.clear();
  two_level_calib_count_ = 0u;
  loaded_ = true;
  sync_batched_spec_ready_published();
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::dflash2_embed_hook(const xe::XeExecContext& exec,
                                             const uint32_t* token_ids_host,
                                             uint32_t count,
                                             float* out_hidden_dev,
                                             void* user) {
  auto* h = static_cast<Dflash2HookCtx*>(user);
  if (h == nullptr || h->weights == nullptr || h->block_ids_dev == nullptr ||
      token_ids_host == nullptr || out_hidden_dev == nullptr || count == 0u ||
      count > kDflash2MaxVerifyRows) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dflash2 embed hook: invalid arguments");
  }
  auto cr = xe::dflash2::append_copy(exec, h->block_ids_dev, token_ids_host,
                                     static_cast<size_t>(count) * sizeof(uint32_t));
  if (!cr.ok()) return cr;
  return xe::gemv::embed_lookup_f32(exec, h->weights->tok_embd(), h->block_ids_dev, count,
                                    out_hidden_dev);
}

Result<void> Qwen4Runner::dflash2_lm_head_hook(const xe::XeExecContext& exec,
                                               const float* hidden_normed_dev,
                                               uint32_t count,
                                               float* logits_out_dev,
                                               uint32_t* out_vocab_size,
                                               const uint32_t** out_vocab_id_map_dev,
                                               void* user) {
  auto* h = static_cast<Dflash2HookCtx*>(user);
  if (h == nullptr || hidden_normed_dev == nullptr || logits_out_dev == nullptr ||
      h->lm_head.data == nullptr || h->lm_head.rows == 0u || h->lm_head_rows == 0u ||
      count == 0u || count > kDflash2MaxBlockDrafts) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "dflash2 lm_head hook: invalid arguments");
  }
  const uint32_t rows = std::min<uint32_t>(h->lm_head_rows, h->lm_head.rows);
  if (rows != h->lm_head.rows) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                             "dflash2 lm_head hook: partial-row views are unsupported");
  }
  if (out_vocab_size != nullptr) *out_vocab_size = rows;
  if (out_vocab_id_map_dev != nullptr) *out_vocab_id_map_dev = h->lm_head_map;
  return xe::gemm::matmul_f32(exec, h->lm_head, hidden_normed_dev, logits_out_dev, count);
}

void Qwen4Runner::shutdown_dflash2_provider() noexcept {
  if (mtp_runner_.dflash2_provider() != nullptr) {
    mtp_runner_.detach_dflash2_provider();
  }
  dflash2_drafter_.shutdown();
  if (dflash2_block_ids_dev_ != nullptr) {
    allocator_.free_device_arena(dflash2_block_ids_dev_);
    dflash2_block_ids_dev_ = nullptr;
  }
  dflash2_hooks_ = Dflash2HookCtx{};
  dflash2_ring_owner_.fill(-1);
}

void Qwen4Runner::disable_fast_decode_and_mtp() noexcept {
  graph_and_mtp_inhibited_ = true;
  use_decode_graph_ = false;
  decode_graph_.shutdown();
  shutdown_dflash2_provider();
  mtp_runner_.shutdown();
  batch_spec_.shutdown();
  sync_batched_spec_ready_published();
}

Result<void> Qwen4Runner::init_dflash2_provider(const LoadOptions& opts) {
  shutdown_dflash2_provider();
  std::string path = opts.dflash2_weights_path;
  if (path.empty()) {
    if (const char* env_p = std::getenv("ARCJET_DFLASH2_WEIGHTS");
        env_p != nullptr && env_p[0] != '\0') {
      path = env_p;
    }
  }
  if (path.empty()) {
    return Result<void>::Err(
        ErrorCode::INVALID_ARGUMENT,
        "DFlash2 weights path not set (pass --dflash2 or set ARCJET_DFLASH2_WEIGHTS)");
  }

  auto br = allocator_.alloc_device_arena(4096ULL, /*zero_fill=*/false);
  if (!br.ok()) return Result<void>::Err(br.error(), br.message());
  dflash2_block_ids_dev_ = static_cast<uint32_t*>(br.value());

  // Reuse the static 40,282-row W4_XE draft head when available; fall back to full lm_head.
  xe::QuantMatrixView head = weights_.lm_head();
  const uint32_t* head_map = nullptr;
  const xe::QuantMatrixView& dh = mtp_runner_.draft_head();
  if (dh.data != nullptr && dh.rows > 0u && mtp_runner_.draft_vocab_map_dev() != nullptr &&
      dh.rows == mtp_runner_.draft_head_rows()) {
    head = dh;
    head_map = mtp_runner_.draft_vocab_map_dev();
  }

  dflash2_hooks_ = Dflash2HookCtx{};
  dflash2_hooks_.weights = &weights_;
  dflash2_hooks_.block_ids_dev = dflash2_block_ids_dev_;
  dflash2_hooks_.lm_head = head;
  dflash2_hooks_.lm_head_map = head_map;
  dflash2_hooks_.lm_head_rows = head.rows;

  // v1.8 Wave 4 perf upgrade: when `head` is directly supported by `dflash2_gemm_*_xmx`
  // (`W4_XE`, `W8_XE`, `Q8_0_XE`, `FP16_XE`, `FP32`), pass `target_lm_head_view` directly
  // (leaving `lm_head_fn = nullptr`) so scoring runs on the 0-spill BM=8 XMX kernel (~87.5% tile
  // utilization for K=7 vs BM=32's 21.9% in v16, saving ~2 ms/step with zero extra allocation!).
  const bool direct_bm8_xmx =
      (head.dtype == ArcjetDType::W4_XE || head.dtype == ArcjetDType::W8_XE ||
       head.dtype == ArcjetDType::Q8_0_XE || head.dtype == ArcjetDType::FP16_XE ||
       head.dtype == ArcjetDType::FP32);

  Dflash2GpuInitConfig dcfg{};
  dcfg.weights_path = path;
  dcfg.max_slots = kDflash2MaxConversationSlots;
  dcfg.max_context_chunk = 64u;
  dcfg.min_host_headroom_bytes = opts.min_host_headroom_bytes;
  dcfg.ze_ctx = &ctx_;
  dcfg.ze_modules = &modules_;
  dcfg.ze_arena = &allocator_;
  dcfg.target_hooks.embed_fn = &Qwen4Runner::dflash2_embed_hook;
  dcfg.target_hooks.user = &dflash2_hooks_;
  dcfg.target_hooks.max_scorer_vocab = head.rows;
  if (direct_bm8_xmx) {
    dcfg.target_hooks.lm_head_fn = nullptr;
    dcfg.target_hooks.target_lm_head_view = head;
    dcfg.target_hooks.vocab_id_map_dev = head_map;
  } else {
    dcfg.target_hooks.lm_head_fn = &Qwen4Runner::dflash2_lm_head_hook;
  }

  auto ir = dflash2_drafter_.init(dcfg);
  if (!ir.ok()) {
    shutdown_dflash2_provider();
    return Result<void>::Err(ir.error(), ir.message());
  }
  auto at = mtp_runner_.attach_dflash2_provider(&dflash2_drafter_);
  if (!at.ok()) {
    shutdown_dflash2_provider();
    return Result<void>::Err(at.error(), at.message());
  }
  const auto& m = dflash2_drafter_.memory_stats();
  std::fprintf(stderr,
               "[arcjet-dflash2] loaded %s | mode=%s weights=%.1f MiB kv_rings=%.1f MiB "
               "scratch=%.1f MiB slots=%u scorer=%s(%s) rows=%u draft_k=%u\n",
               path.c_str(), draft_provider_kind_name(draft_provider_kind_),
               static_cast<double>(m.weight_arena_bytes) / (1024.0 * 1024.0),
               static_cast<double>(m.kv_ring_arena_bytes) / (1024.0 * 1024.0),
               static_cast<double>(m.scratch_arena_bytes) / (1024.0 * 1024.0), m.max_slots,
               head_map != nullptr ? "draft_head_w4" : "full_lm_head",
               direct_bm8_xmx ? "bm8_xmx" : "fallback_f32", head.rows,
               mtp_runner_.dflash2_draft_k());
  return Result<void>::Ok();
}

template <typename W>
Result<void> Qwen4Runner::check_swap_weights_in_place_impl(const W& weights,
                                                           const LoadOptions& opts) const {
  if constexpr (!HasInPlaceWeightReload<W>) {
    (void)weights;
    (void)opts;
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "in-place weight reload not compiled into Qwen4Weights");
  } else {
    if (!loaded_) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "runner not currently loaded");
    }
    if (!parse_runner_bool_env("ARCJET_INPLACE_SWAP", std::getenv("ARCJET_INPLACE_SWAP"),
                               /*default_val=*/true)) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "ARCJET_INPLACE_SWAP=0 disabled in-place swap");
    }
    if (opts.model_path.empty()) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "swap_weights_in_place: empty model_path");
    }
    const uint32_t cur_ctx =
        (loaded_opts_.context_length > 0u) ? loaded_opts_.context_length : 32768u;
    const uint32_t req_ctx = (opts.context_length > 0u) ? opts.context_length : 32768u;
    if (opts.engram_path != loaded_opts_.engram_path ||
        opts.pin_engram_ram != loaded_opts_.pin_engram_ram || req_ctx != cur_ctx ||
        opts.enable_mtp != loaded_opts_.enable_mtp ||
        opts.draft_provider != loaded_opts_.draft_provider ||
        opts.dflash2_weights_path != loaded_opts_.dflash2_weights_path ||
        opts.dflash2_k != loaded_opts_.dflash2_k) {
      return Result<void>::Err(
          ErrorCode::UNSUPPORTED,
          "in-place swap requires matching engram_path, pin_engram_ram, context_length, "
          "enable_mtp, and DFlash2 draft options");
    }
    return weights.can_reload_in_place(opts.model_path, opts.enable_mtp);
  }
}

Result<void> Qwen4Runner::check_swap_weights_in_place(const LoadOptions& opts) const {
  return check_swap_weights_in_place_impl(weights_, opts);
}

template <typename W>
Result<void> Qwen4Runner::swap_weights_in_place_impl(W& weights, const LoadOptions& opts) {
  if constexpr (!HasInPlaceWeightReload<W>) {
    (void)weights;
    (void)opts;
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "in-place weight reload not compiled into Qwen4Weights");
  } else {
    auto can_r = check_swap_weights_in_place_impl(weights, opts);
    if (!can_r.ok()) return can_r;

    if (engram_.is_open()) {
      (void)engram_.wait_ready();
      (void)engram_.wait_warm_ahead();
    }
    auto cr = ctx_.reset_cmd_list();
    if (!cr.ok()) return cr;

    // State mutation begins here: any unexpected post-mutation UNSUPPORTED error MUST map to
    // INTERNAL_ERROR so callers (ModelManager::activate) run full unload cleanup + restore.
    auto map_post_mutation_err = [this](const auto& res) -> Result<void> {
      sync_batched_spec_ready_published();
      const ErrorCode code =
          (res.error() == ErrorCode::UNSUPPORTED) ? ErrorCode::INTERNAL_ERROR : res.error();
      return Result<void>::Err(code, res.message());
    };

    flush_disk_cache();
    disk_cache_.reset();

    const uint32_t saved_max_slots = max_slots_;
    auto rep_res = weights.reload_in_place(opts.model_path, opts.enable_mtp);
    if (!rep_res.ok()) {
      loaded_ = false;
      return map_post_mutation_err(rep_res);
    }
    const auto& rep = rep_res.value();
    last_reload_report_ = rep;
    last_reload_total_arenas_ = static_cast<uint32_t>(weights.arena_telemetry().arenas.size());

    auto rr = reset();
    if (!rr.ok()) {
      loaded_ = false;
      return map_post_mutation_err(rr);
    }
    decode_graph_.invalidate_recorded();
    mtp_runner_.invalidate_graphs();
    if (park_cl_.is_initialized()) park_cl_.shutdown();
    two_level_outliers_calibrated_ = false;
    two_level_calib_samples_.clear();
    two_level_calib_count_ = 0u;

    if (ctx_.is_initialized() && weights_.has_any_tensor_rotation()) {
      auto fr = xe::seq::fwht_init(exec_);
      if (!fr.ok()) {
        loaded_ = false;
        return map_post_mutation_err(fr);
      }
    }

    const FastDecodeAndMtpPolicy fast_policy = evaluate_fast_decode_and_mtp_policy(
        requested_decode_graph_, state_.kv_quant_mode(), kv_smooth_fwht_,
        weights_.has_any_tensor_rotation(), weights_.has_any_untied_ssm_norm());
    if (fast_policy.inhibit) {
      disable_fast_decode_and_mtp();
    } else {
      graph_and_mtp_inhibited_ = false;
      use_decode_graph_ = fast_policy.effective_use_decode_graph;
      if (!decode_graph_.is_ready() && ctx_.is_initialized()) {
        auto dg_res = decode_graph_.init(&ctx_, &modules_, &allocator_, &engram_, &weights_,
                                         &state_, deltanet_sigmoid_gate_);
        if (!dg_res.ok() && dg_res.error() != ErrorCode::UNSUPPORTED) {
          loaded_ = false;
          return map_post_mutation_err(dg_res);
        }
      }
      if (opts.enable_mtp && weights.has_mtp()) {
        const bool was_mtp_ready = mtp_runner_.is_ready();
        MtpConfig mcfg = was_mtp_ready ? mtp_runner_.config() : MtpConfig{};
        mcfg.enabled = true;
        mcfg.draft_k = opts.mtp_draft_k;
        mcfg.adaptive_k = opts.mtp_adaptive;
        mcfg.prompt_lookup = opts.enable_prompt_lookup;
        const bool need_reinit_mtp =
            !was_mtp_ready || rep.lm_head_changed || !rep.tensor_views_identical;
        if (need_reinit_mtp) {
          const bool want_dflash2 = (requested_draft_provider_ != DraftProviderKind::kMtp);
          if (has_dflash2_drafter() || dflash2_drafter_.ready()) {
            shutdown_dflash2_provider();
          }
          draft_provider_kind_ = requested_draft_provider_;
          mtp_runner_.set_draft_provider_kind(requested_draft_provider_);
          mtp_runner_.set_dflash2_draft_k(requested_dflash2_k_);
          auto mr = mtp_runner_.init(&ctx_, &modules_, &allocator_, &engram_, &weights_, &state_,
                                     deltanet_sigmoid_gate_);
          if (!mr.ok()) {
            loaded_ = false;
            return map_post_mutation_err(mr);
          }
          if (want_dflash2) {
            auto dfr = init_dflash2_provider(opts);
            if (!dfr.ok()) {
              if (requested_draft_provider_ == DraftProviderKind::kAuto) {
                draft_provider_kind_ = DraftProviderKind::kMtp;
                mtp_runner_.set_draft_provider_kind(DraftProviderKind::kMtp);
              } else {
                loaded_ = false;
                return map_post_mutation_err(dfr);
              }
            }
          }
        }
        mtp_runner_.set_config(mcfg);
        if (!batch_spec_.ready && ctx_.is_initialized()) {
          auto bsr = xe::gemv::token_select_init(exec_);
          if (bsr.ok()) (void)batch_spec_.init(&ctx_, &allocator_, weights_);
        }
      } else {
        shutdown_dflash2_provider();
        mtp_runner_.shutdown();
        batch_spec_.shutdown();
      }
    }

    enable_conversation_slots(saved_max_slots);
    // Ticket 52 (v1.4): Reopen /kvcache asynchronously on a background thread so ~500 ms of
    // directory scan latency stays off the model-swap critical path.
    ensure_disk_cache_ready();
    if (!opts.kv_cache_dir.empty()) {
      const LoadOptions async_opts = opts;
      const uint32_t async_max_seq = state_.max_context_rows();
      const uint32_t async_max_chunk = state_.max_chunk();
      std::lock_guard<std::mutex> lk(disk_reopen_mu_);
      disk_reopen_status_ = Result<void>::Ok();
      disk_reopen_thread_ = std::thread([this, async_opts, async_max_seq, async_max_chunk]() {
        auto dr = open_disk_cache_sync(async_opts, async_max_seq, async_max_chunk);
        if (!dr.ok()) {
          std::fprintf(stderr,
                       "[arcjet-ssd-cache] WARNING: async reopen after swap failed (%s)\n",
                       dr.message().c_str());
        }
        disk_reopen_status_ = std::move(dr);
      });
    }
    loaded_opts_ = opts;
    if (shadow_piece_table_ == nullptr) {
      mtp_runner_.set_shadow_piece_table(nullptr, {});
      embedded_vocab_.reset();
      auto vr = load_embedded_vocab_from_arcjet(opts.model_path);
      if (vr.ok() && vr.value() != nullptr) {
        embedded_vocab_ = vr.value();
        std::shared_ptr<const EmbeddedVocabTable> vref = embedded_vocab_;
        mtp_runner_.set_shadow_piece_table(
            &embedded_vocab_->id_to_piece,
            [vref](std::string_view text, std::vector<uint32_t>* out) -> bool {
              return vref->encode(text, out);
            });
      }
    }
    log_moe_w4_dpas_path(weights);
    std::fprintf(stderr,
                 "[arcjet-swap] in-place weights reloaded: bytes=%llu ms=%.1f GB/s=%.2f "
                 "direct_io=%d views_identical=%d lm_head_changed=%d\n",
                 static_cast<unsigned long long>(rep.bytes_streamed), rep.wall_ms,
                 rep.effective_gbps, rep.used_direct_io ? 1 : 0,
                 rep.tensor_views_identical ? 1 : 0, rep.lm_head_changed ? 1 : 0);
    sync_batched_spec_ready_published();
    return Result<void>::Ok();
  }
}

Result<void> Qwen4Runner::swap_weights_in_place(const LoadOptions& opts) {
  return swap_weights_in_place_impl(weights_, opts);
}

void Qwen4Runner::abort_partial_layer_group() noexcept {
  if (!prefill_.active || prefill_.layer_cursor == 0u) return;
  prefill_ = PrefillCursor{};
  recurrent_live_ = false;
  mtp_runner_.discard_shadow_authority();
}

Result<void> Qwen4Runner::park_partial_layer_res_hc(void** dev_io,
                                                    uint64_t* cap_bytes_io,
                                                    uint64_t* valid_bytes_out) {
  if (!dev_io || !cap_bytes_io || !valid_bytes_out) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "park_partial_layer_res_hc: null arg");
  }
  *valid_bytes_out = 0u;
  if (!has_partial_layer_group() || prefill_.chunk_len == 0u) {
    return Result<void>::Ok();
  }
  const auto& cfg = weights_.config();
  const uint64_t flat = static_cast<uint64_t>(cfg.hc_count) * cfg.hidden_size;
  const uint64_t need = static_cast<uint64_t>(prefill_.chunk_len) * flat * sizeof(float);
  if (*dev_io == nullptr || *cap_bytes_io < need) {
    if (*dev_io != nullptr) {
      if (park_cl_.is_initialized()) park_cl_.shutdown();
      allocator_.free_device_arena(*dev_io);
      *dev_io = nullptr;
      *cap_bytes_io = 0u;
    }
    const uint64_t alloc_sz = std::max<uint64_t>(need, 4096u);
    auto a = allocator_.alloc_device_arena(alloc_sz, /*zero_fill=*/false);
    if (!a.ok()) return Result<void>::Err(a.error(), a.message());
    *dev_io = a.value();
    *cap_bytes_io = alloc_sz;
  }
  auto r = allocator_.copy_device(*dev_io, state_.res_hc_dev, static_cast<size_t>(need));
  if (!r.ok()) return r;
  *valid_bytes_out = need;
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::unpark_partial_layer_res_hc(const void* dev_src, uint64_t valid_bytes) {
  if (valid_bytes == 0u) return Result<void>::Ok();
  if (dev_src == nullptr || state_.res_hc_dev == nullptr) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                             "unpark_partial_layer_res_hc: missing buffer");
  }
  const auto& cfg = weights_.config();
  const uint64_t max_bytes =
      static_cast<uint64_t>(state_.max_chunk()) * cfg.hc_count * cfg.hidden_size * sizeof(float);
  if (valid_bytes > max_bytes) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "unpark_partial_layer_res_hc: size exceeds scratch res_hc");
  }
  return allocator_.copy_device(state_.res_hc_dev, dev_src, static_cast<size_t>(valid_bytes));
}

void Qwen4Runner::free_partial_layer_res_hc(void*& dev_io,
                                            uint64_t& cap_bytes_io,
                                            uint64_t& valid_bytes_io) noexcept {
  if (dev_io != nullptr) {
    if (park_cl_.is_initialized()) park_cl_.shutdown();
    allocator_.free_device_arena(dev_io);
    dev_io = nullptr;
  }
  cap_bytes_io = 0u;
  valid_bytes_io = 0u;
}

Result<std::vector<uint32_t>> Qwen4Runner::download_expert_ids(uint32_t rows) {
  std::vector<uint32_t> ids(static_cast<size_t>(rows) * weights_.config().num_experts_per_tok);
  auto r = allocator_.download_from_device(ids.data(), state_.moe_expert_ids_dev,
                                           ids.size() * sizeof(uint32_t));
  if (!r.ok()) return Result<std::vector<uint32_t>>::Err(r.error(), r.message());
  return Result<std::vector<uint32_t>>::Ok(std::move(ids));
}

Result<void> Qwen4Runner::reset() {
  if (!loaded_) return Result<void>::Ok();
  ssd_capture_pending_ = false;
  prefix_cache_.clear();
  prefill_ = PrefillCursor{};
  // Ticket 32a: a full engine reset forgets every resident conversation and gives the whole pool back
  // to one conversation at row 0.
  if (max_slots_ > 1u) {
    slots_.clear();
    bound_slot_ = -1;
    auto rb = state_.bind_kv_rows(0u, state_.max_context_rows());
    if (!rb.ok()) return rb;
    auto rm = mtp_runner_.bind_kv_rows(0u, state_.max_context_rows());
    if (!rm.ok()) return rm;
    decode_graph_.invalidate_recorded();
  } else if (state_.max_seq_len() != state_.max_context_rows() || state_.slot_base() != 0u) {
    auto rb = state_.bind_kv_rows(0u, state_.max_context_rows());
    if (!rb.ok()) return rb;
    auto rm = mtp_runner_.bind_kv_rows(0u, state_.max_context_rows());
    if (!rm.ok()) return rm;
  }
  recurrent_live_ = true;
  live_vision_ = arcjet::vision::SpanQuery{};  // V08: nothing left in the rows
  legacy_disk_chain_.clear();
  // Ticket 14: state_.reset() below zeroes the recurrent arena, so the MTP ping-pong shadow must
  // simply stop being authoritative -- normalizing here would copy ~60 MiB of S that is
  // immediately discarded.
  reset_all_dflash2_rings();
  mtp_runner_.discard_shadow_authority();
  mtp_runner_.reset();
  return state_.reset();
}

bool Qwen4Runner::uses_chunk64_prefill_align() const noexcept {
  const auto& cfg = weights_.config();
  return cfg.deltanet_head_k_dim == 128u && cfg.deltanet_head_v_dim == 128u;
}

// ============================================================================
// SSD cold tier (ticket 16)
// ============================================================================

void Qwen4Runner::ensure_disk_cache_ready() const noexcept {
  std::lock_guard<std::mutex> lk(disk_reopen_mu_);
  if (disk_reopen_thread_.joinable()) {
    disk_reopen_thread_.join();
  }
}

Result<void> Qwen4Runner::open_disk_cache(const LoadOptions& opts, uint32_t max_seq,
                                          uint32_t max_chunk) {
  ensure_disk_cache_ready();
  return open_disk_cache_sync(opts, max_seq, max_chunk);
}

Result<void> Qwen4Runner::open_disk_cache_sync(const LoadOptions& opts, uint32_t max_seq,
                                               uint32_t max_chunk) {
  disk_cache_.reset();
  kv_block_compress_ = parse_runner_bool_env(
      "ARCJET_KV_BLOCK_COMPRESS", std::getenv("ARCJET_KV_BLOCK_COMPRESS"), /*default_val=*/false);
  if (opts.kv_cache_dir.empty()) return Result<void>::Ok();
  if (state_.kv_quant_mode() == KvQuantMode::Q8G32 &&
      !parse_runner_bool_env("ARCJET_KV_CACHE_Q8G32", std::getenv("ARCJET_KV_CACHE_Q8G32"),
                             /*default_val=*/true)) {
    std::fprintf(stderr,
                 "[arcjet-ssd-cache] DISABLED: ARCJET_KV_CACHE_Q8G32=0 with kv_quant=%s\n",
                 kv_quant_mode_name(state_.kv_quant_mode()));
    return Result<void>::Ok();
  }
  const auto& cfg = weights_.config();
  // Model/engram identity is content-based (the pack's own declared content id + size + a content
  // sample), never the file name or mtime, so entries written under one model are never restored
  // into another when the server switches models (ticket 31).
  auto file_id = [](const std::string& path) { return runtime::model_file_identity(path); };
  // numerics_rev: every kernel binary the loader would load (first occurrence across all search
  // dirs) + the engine source revision (host-side numerics, e.g. ticket 08) + the align policy.
  const uint64_t kernels_hash = runtime::hash_kernel_binaries(modules_.search_dirs());
  const std::string kernels_dir = modules_.search_dirs().empty() ? "none" : modules_.search_dirs().front();
  char numerics_rev[96];
  std::snprintf(numerics_rev, sizeof(numerics_rev), "%016llx/src=%s/a%u",
                static_cast<unsigned long long>(kernels_hash), ARCJET_SOURCE_REV,
                kPrefixChunkAlign);
  std::ostringstream key;
  key << "qwen4_35b_a3b;numerics_rev=" << numerics_rev << ";kvfmt=" << kEngineKvFormatVersion << ";dtype=" << weights_.dtype_summary()
      << ";model=" << file_id(opts.model_path) << ";engram=" << file_id(opts.engram_path)
      << ";ctx=" << max_seq << ";chunk=" << max_chunk << ";L=" << cfg.num_hidden_layers
      << ";kv=" << format_kv_ssd_key_tag(cfg.qsa_num_kv_heads, cfg.qsa_head_dim,
                                         state_.kv_quant_mode())
      << ";idx=" << weights_.indexer_head_dim() << "/" << cfg.indexer_compress_ratio
      << ";rec=" << state_.recurrent_arena_bytes()
      << ";sigmoid_gate=" << (deltanet_sigmoid_gate_ ? 1 : 0);
  if (kv_smooth_fwht_ && state_.kv_quant_mode() == KvQuantMode::Q8G32) {
    key << ";fwht=1";
  }
  runtime::PrefixDiskCacheConfig dc{};
  dc.dir = opts.kv_cache_dir;
  dc.model_key = key.str();
  dc.cap_bytes = opts.kv_cache_cap_bytes;
  dc.min_free_bytes = opts.kv_cache_min_free_bytes;
  dc.async_writer = true;
  dc.enforce_mount_policy = true;
  // O_DIRECT restores by default (true SSD bandwidth, no page-cache pollution on the NAS);
  // ARCJET_KV_CACHE_DIRECT_IO=0 switches to buffered reads (diagnostics).
  const char* dio = std::getenv("ARCJET_KV_CACHE_DIRECT_IO");
  dc.direct_io = !(dio && std::string(dio) == "0");
  dc.compress_kv_blocks = kv_block_compress_;
  if (ctx_.has_external_pointer_import()) {
    dc.register_staging_fn = [this](void* p, size_t n) {
      return ctx_.import_external_pointer(p, n);
    };
    dc.release_staging_fn = [this](void* p) {
      (void)ctx_.release_imported_pointer(p);
    };
  }
  auto cache = std::make_unique<runtime::PrefixDiskCache>();
  auto r = cache->open(dc);
  if (!r.ok()) return r;
  disk_cfg_ = cache->config();
  disk_cache_ = std::move(cache);
  // Ticket 21 follow-up: the MTP layer's prompt rows travel with the entries unless switched off.
  const char* mtp_rows_env = std::getenv("ARCJET_KV_CACHE_MTP_ROWS");
  const MtpPromptKvEnv mtp_rows_parsed = parse_mtp_prompt_kv_env(mtp_rows_env);
  if (mtp_rows_parsed == MtpPromptKvEnv::Invalid) {
    // Same rule as ARCJET_MTP_PROMPT_KV: a typo fails closed (rows off) but never silently.
    std::fprintf(stderr,
                 "[arcjet-ssd-cache] WARNING: invalid ARCJET_KV_CACHE_MTP_ROWS='%s' (expected "
                 "1|true|on or 0|false|off); MTP rows are NOT stored in SSD entries\n",
                 mtp_rows_env);
  }
  ssd_mtp_rows_ = mtp_prompt_kv_resolve(mtp_rows_parsed, /*default_on=*/true);
  {
    uint32_t qsa_layers = 0u;
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
      if (weights_.layers()[l].is_qsa) ++qsa_layers;
    }
    const uint64_t layer_bytes = disk_layer_bytes_per_token();
    const uint64_t backbone_bytes = layer_bytes * qsa_layers;
    std::fprintf(stderr,
                 "[arcjet-ssd-cache] KV bytes per token: backbone=%llu (%u QSA layers x %llu) "
                 "mtp_layer=%llu (+%.1f%% when MTP rows are stored) mtp_rows=%s\n",
                 static_cast<unsigned long long>(backbone_bytes), qsa_layers,
                 static_cast<unsigned long long>(layer_bytes),
                 static_cast<unsigned long long>(layer_bytes),
                 backbone_bytes > 0u ? 100.0 * static_cast<double>(layer_bytes) /
                                           static_cast<double>(backbone_bytes)
                                     : 0.0,
                 ssd_mtp_rows_ ? "on"
                 : mtp_rows_parsed == MtpPromptKvEnv::Invalid ? "off (invalid ARCJET_KV_CACHE_MTP_ROWS)"
                                                              : "off (ARCJET_KV_CACHE_MTP_ROWS)");
  }
  const auto st = disk_cache_->stats();
  if (st.obsolete_purged > 0ULL) {
    std::fprintf(stderr, "[arcjet-ssd-cache] purged %llu obsolete-version files on startup\n",
                 static_cast<unsigned long long>(st.obsolete_purged));
  }
  std::fprintf(stderr,
               "[arcjet-ssd-cache] dir=%s kernels=%s checkpoints=%llu blocks=%llu foreign=%llu "
               "obsolete_purged=%llu bytes=%llu cap=%llu corrupt_deleted=%llu compress_blocks=%d "
               "ext_ptr_staging=%d key=%s\n",
               disk_cfg_.dir.c_str(), kernels_dir.c_str(),
               static_cast<unsigned long long>(st.entries),
               static_cast<unsigned long long>(st.blocks),
               static_cast<unsigned long long>(st.foreign_entries),
               static_cast<unsigned long long>(st.obsolete_purged),
               static_cast<unsigned long long>(st.bytes),
               static_cast<unsigned long long>(st.cap_bytes),
               static_cast<unsigned long long>(st.corrupt_deleted),
               kv_block_compress_ ? 1 : 0,
               ctx_.has_external_pointer_import() ? 1 : 0,
               disk_cfg_.model_key.c_str());
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::reopen_disk_cache() {
  ensure_disk_cache_ready();
  if (!disk_cache_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "SSD prefix cache not enabled");
  }
  disk_cache_->close();
  return disk_cache_->open(disk_cfg_);
}

runtime::PrefixDiskStats Qwen4Runner::disk_cache_stats() const {
  ensure_disk_cache_ready();
  return disk_cache_ ? disk_cache_->stats() : runtime::PrefixDiskStats{};
}

void Qwen4Runner::flush_disk_cache() {
  ensure_disk_cache_ready();
  if (disk_cache_) disk_cache_->flush();
}

void Qwen4Runner::disk_sections(uint32_t P, std::vector<runtime::PrefixDiskSection>* sections,
                                std::vector<uint8_t*>* dev_bases) const {
  const auto& cfg = weights_.config();
  const QsaKvDiskGeometry g = qsa_kv_disk_geometry(
      cfg.qsa_num_kv_heads, cfg.qsa_head_dim, weights_.indexer_head_dim(),
      cfg.indexer_compress_ratio, state_.kv_quant_mode());
  const uint64_t kv_row = g.kv_row_bytes;
  const uint64_t idx_row = g.idx_row_bytes;
  const uint32_t kpool = g.kpool;
  const uint64_t pool_rows = (static_cast<uint64_t>(P) + kpool - 1u) / kpool;
  auto& qsa = const_cast<Qwen4State&>(state_).qsa_states();
  sections->clear();
  if (dev_bases) dev_bases->clear();
  for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    if (!weights_.layers()[l].is_qsa || !qsa[l].k_cache) continue;
    const runtime::PrefixDiskSection s_kv{kv_row, P, 1u, false};
    const runtime::PrefixDiskSection s_idx{idx_row, P, 1u, kv_block_compress_};
    const runtime::PrefixDiskSection s_pool{idx_row, pool_rows, kpool, kv_block_compress_};
    sections->push_back(s_kv);
    sections->push_back(s_kv);
    sections->push_back(s_idx);
    sections->push_back(s_pool);
    if (dev_bases) {
      dev_bases->push_back(reinterpret_cast<uint8_t*>(qsa[l].k_cache));
      dev_bases->push_back(reinterpret_cast<uint8_t*>(qsa[l].v_cache));
      dev_bases->push_back(reinterpret_cast<uint8_t*>(qsa[l].idx_k_raw));
      dev_bases->push_back(reinterpret_cast<uint8_t*>(qsa[l].idx_k_pool));
    }
  }
}

uint64_t Qwen4Runner::disk_layer_bytes_per_token() const noexcept {
  const auto& cfg = weights_.config();
  return qsa_kv_disk_geometry(cfg.qsa_num_kv_heads, cfg.qsa_head_dim, weights_.indexer_head_dim(),
                              cfg.indexer_compress_ratio, state_.kv_quant_mode())
      .layer_bytes_per_token();  // K + V + raw Indexer-K + pooled Indexer-K
}

void Qwen4Runner::mtp_disk_sections(uint32_t slots, uint32_t pool_rows,
                                    std::vector<runtime::PrefixDiskSection>* sections) const {
  const auto& cfg = weights_.config();
  const QsaKvDiskGeometry g = qsa_kv_disk_geometry(
      cfg.qsa_num_kv_heads, cfg.qsa_head_dim, weights_.indexer_head_dim(),
      cfg.indexer_compress_ratio, state_.kv_quant_mode());
  sections->push_back(runtime::PrefixDiskSection{g.kv_row_bytes, slots, 1u, false});
  sections->push_back(runtime::PrefixDiskSection{g.kv_row_bytes, slots, 1u, false});
  sections->push_back(runtime::PrefixDiskSection{g.idx_row_bytes, slots, 1u, kv_block_compress_});
  sections->push_back(
      runtime::PrefixDiskSection{g.idx_row_bytes, pool_rows, g.kpool, kv_block_compress_});
}

Result<uint32_t> Qwen4Runner::restore_from_disk(const runtime::PrefixDiskMatch& m,
                                                const std::vector<uint32_t>& new_tokens) {
  ensure_disk_cache_ready();
  const auto t0 = std::chrono::steady_clock::now();
  const uint32_t p = m.pos;
  bound_disk_chain().clear();  // rows [0, p) are replaced by the restored blocks
  // Defensive, not an assert(): an abort would take a live server down. The candidate filter
  // already enforces this (it passes `align_mod` = 64 whenever this policy is active), so this
  // is unreachable today and only guards a future caller. A violation is a miss, never a
  // wrong restore.
  if (uses_chunk64_prefill_align() && new_tokens.size() >= kPrefixChunkAlign &&
      (p % kPrefixChunkAlign) != 0u) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "SSD restore position is not 64-aligned");
  }
  const uint32_t L = weights_.config().num_hidden_layers;
  const uint32_t kpool_r = (weights_.config().indexer_compress_ratio > 0u)
                               ? weights_.config().indexer_compress_ratio
                               : 4u;
  std::vector<runtime::PrefixDiskSection> secs;
  std::vector<uint8_t*> bases;
  disk_sections(p, &secs, &bases);

  // An entry stores the Backbone's QSA sections and, when it was written with the MTP prompt
  // pass on and a complete MTP history, four more (the MTP layer's K, V, Indexer raw-K, pooled
  // Indexer-K). `restore()` needs the exact section count, so the request is shaped by what the
  // entry stores; anything else is refused before the first device write (a miss).
  const size_t n_main = secs.size();
  if (m.sections != n_main && m.sections != n_main + kMtpPromptKvDiskSections) {
    return Result<uint32_t>::Err(ErrorCode::CORRUPT_FORMAT,
                                 "SSD entry section count does not match this engine");
  }
  const bool entry_has_mtp = (m.sections == n_main + kMtpPromptKvDiskSections);
  const bool mtp_wanted = ssd_mtp_rows_ && mtp_runner_.is_ready() && mtp_runner_.prompt_kv_enabled();
  const MtpPromptKvDiskRestorePlan mtp_plan =
      plan_mtp_prompt_kv_disk_restore(mtp_wanted, entry_has_mtp, p, kpool_r);
  MtpPromptKvDiskView mtp_views[kMtpPromptKvDiskSections];
  const bool restore_mtp = mtp_plan.restore && mtp_runner_.prompt_kv_disk_views(mtp_views);
  if (entry_has_mtp) {
    // Slot p-1 pairs with the token AT p, which the lookup never compared: rows [0, p-1) only.
    mtp_disk_sections(restore_mtp ? mtp_plan.rows.slots : 0u,
                      restore_mtp ? mtp_plan.rows.pool_rows : 0u, &secs);
    for (uint32_t k = 0; k < kMtpPromptKvDiskSections; ++k) {
      bases.push_back(restore_mtp ? mtp_views[k].base : nullptr);
    }
  }
  std::vector<uint64_t> rows(secs.size());
  for (size_t i = 0; i < secs.size(); ++i) rows[i] = secs[i].rows;

  auto batch_sink = [&](const runtime::PrefixDiskCopySlice* slices, size_t count) -> Result<void> {
    if (count == 0u) return Result<void>::Ok();
    std::vector<runtime::CopyRegion> regions;
    regions.reserve(count);
    for (size_t i = 0u; i < count; ++i) {
      const uint32_t sec = slices[i].section;
      const uint64_t off = slices[i].byte_offset;
      const size_t len = slices[i].len;
      if (sec >= bases.size() || bases[sec] == nullptr ||
          off + len > secs[sec].rows * secs[sec].row_bytes) {
        return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, "SSD restore section out of range");
      }
      if (len > 0u) {
        regions.push_back(runtime::CopyRegion{bases[sec] + off, slices[i].data, len});
      }
    }
    if (regions.empty()) return Result<void>::Ok();
    if (ctx_.is_initialized()) {
      return ctx_.copy_regions_sync(regions);
    }
    for (const auto& reg : regions) {
      auto ur = allocator_.upload_to_device(reg.dst, reg.src, reg.bytes);
      if (!ur.ok()) return ur;
    }
    return Result<void>::Ok();
  };
  // The MTP arena is zeroed BEFORE its rows are uploaded (it is all zero beyond the restored
  // slots, which is the state `finish_disk_restore` records). A failed restore falls back to
  // reset_miss() in the caller, which zeroes it again.
  mtp_runner_.reset();
  // Ticket 14: the recurrent arena is overwritten from the SSD snapshot below; the ping-pong shadow
  // (if authoritative) is dead, exactly as in the RAM rewind path.
  mtp_runner_.discard_shadow_authority();
  runtime::PrefixDiskSnapshot snap{};
  auto r = disk_cache_->restore_batched(m, rows, batch_sink, snap);
  if (!r.ok()) return Result<uint32_t>::Err(r.error(), r.message());
  if (snap.pos != p || snap.blob.size() != state_.recurrent_arena_bytes() ||
      snap.meta.size() != static_cast<size_t>(L) + 1u) {
    return Result<uint32_t>::Err(ErrorCode::CORRUPT_FORMAT, "SSD snapshot geometry mismatch");
  }
  r = allocator_.upload_to_device(state_.recurrent_arena_dev(), snap.blob.data(), snap.blob.size());
  if (!r.ok()) return Result<uint32_t>::Err(r.error(), r.message());
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_.layers()[l].is_qsa) state_.deltanet_states()[l].conv_pos = snap.meta[l];
  }
  state_.engram_conv_pos() = snap.meta[L];
  state_.set_seq_len(p);
  state_.token_history().assign(new_tokens.begin(),
                                new_tokens.begin() + static_cast<ptrdiff_t>(p));
  // Ticket 52 (v1.4): Rebuild optional INT8 indexer & HISA superpool auxiliary caches for [0, p)
  // after SSD restore so prefill turns never read uninitialized VRAM.
  const uint32_t restored_pools = p / kpool_r;
  const uint32_t restored_super = restored_pools / 16u;
  state_.reset_qsa_indexer_aux_watermarks(0u, 0u);
  if (ctx_.is_initialized() && (qsa_indexer_i8_ || qsa_hisa_) && restored_pools > 0u) {
    const uint32_t idx_hd = weights_.indexer_head_dim();
    auto cr = ctx_.reset_cmd_list();
    if (!cr.ok()) return Result<uint32_t>::Err(cr.error(), cr.message());
    xe::XeExecContext aux_exec = exec_;
    aux_exec.cmd_list = ctx_.primary_cmd_list();
    aux_exec.auto_barrier = true;
    bool launched_any = false;
    for (uint32_t l = 0u; l < L; ++l) {
      if (!weights_.layers()[l].is_qsa) continue;
      auto& qs = state_.qsa_states()[l];
      if (qsa_indexer_i8_ && qs.idx_k_pool_i8 != nullptr && qs.idx_k_pool != nullptr) {
        cr = xe::seq::qsa_indexer_k_pool_i8(aux_exec, qs.idx_k_pool, qs.idx_k_pool_i8,
                                            qs.idx_k_pool_scale_fp16, 0u, restored_pools, idx_hd);
        if (!cr.ok()) return Result<uint32_t>::Err(cr.error(), cr.message());
        launched_any = true;
      }
      if (qsa_hisa_ && qs.super_k_fp16 != nullptr && qs.idx_k_pool != nullptr &&
          restored_super > 0u) {
        cr = xe::seq::qsa_hisa_build_superpool(aux_exec, qs.idx_k_pool, qs.super_k_fp16,
                                               qs.super_rmax, 0u, restored_super, idx_hd);
        if (!cr.ok()) return Result<uint32_t>::Err(cr.error(), cr.message());
        launched_any = true;
      }
    }
    if (launched_any) {
      cr = ctx_.submit_and_sync();
      if (!cr.ok()) return Result<uint32_t>::Err(cr.error(), cr.message());
      state_.reset_qsa_indexer_aux_watermarks(qsa_indexer_i8_ ? restored_pools : 0u,
                                              qsa_hisa_ ? restored_super : 0u);
    }
  }
  // RAM checkpoints that disagree with the restored KV rows are no longer valid (ticket 32a: unless
  // another resident conversation still holds their rows).
  if (max_slots_ > 1u) {
    gc_checkpoints();
  } else {
    prefix_cache_.retain_matching_prefix(state_.token_history(), p, live_vision_);
  }
  // Keep the restored snapshot in RAM so later rewinds in this conversation stay in RAM.
  if (allocator_.check_host_headroom(snap.blob.size()).ok()) {
    prefix_cache_.save(make_restored_ram_checkpoint(state_.token_history(), p,
                                                    std::move(snap.blob), snap.meta, L,
                                                    live_vision_));
  }
  const uint32_t mtp_slots = restore_mtp ? mtp_plan.rows.slots : 0u;
  mtp_runner_.finish_disk_restore(p, mtp_slots);
  mtp_runner_.sync_eagle3_to_pos(p);
  last_ssd_mtp_slots_restored_ = mtp_slots;
  if (!restore_mtp && mtp_runner_.is_ready() && ssd_mtp_rows_ && mtp_runner_.prompt_kv_enabled()) {
    std::fprintf(stderr,
                 "[arcjet-ssd-cache] MTP rows not restored (%s): main KV restored to %u tokens, "
                 "the MTP layer's history for that prefix stays empty\n",
                 mtp_plan.restore ? "MTP arena unavailable" : mtp_plan.reason, p);
  }
  last_ssd_restored_tokens_ = p;
  last_ssd_restore_bytes_ = disk_cache_->stats().last_restore_bytes;
  last_ssd_restore_ms_ =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return Result<uint32_t>::Ok(p);
}

Result<void> Qwen4Runner::spill_prefix_to_disk(bool allow_streamed) {
  ensure_disk_cache_ready();
  last_ssd_capture_deferred_ = false;
  ssd_capture_pending_ = false;
  if (!loaded_ || !has_disk_cache()) return Result<void>::Ok();
  const auto t0 = std::chrono::steady_clock::now();
  // 0 = "nothing was captured by this call" (covered by an existing entry, or no candidate); the
  // request-complete log line prints only for a real capture instead of repeating an older one.
  last_ssd_capture_ms_ = 0.0;
  last_ssd_stream_ = runtime::PrefixDiskStreamResult{};
  // Ticket 32a: streamed capture. The job carries geometry + snapshots only; KV rows are pulled one
  // 2,048-token block at a time (about 53 MB) straight from the device, so the host never holds the
  // whole KV (the old path copied up to 5 GiB at 200K and spiked RSS by that much). Same files.
  runtime::PrefixDiskWriteJob job{};
  CaptureLayout lay{};
  auto r = capture_disk_job_meta(/*skip_if_covered=*/true, &job, &lay);
  if (!r.ok()) return r;
  if (job.tokens.empty()) return Result<void>::Ok();
  uint64_t kv_bytes = 0;
  for (const auto& sct : job.sections) kv_bytes += sct.row_bytes * sct.rows;
  if (kv_bytes <= kStreamedCaptureMinBytes && !force_streamed_capture_) {
    // Small capture: the deploy #5 path (host copy + async write), so short single requests keep
    // their exact timing. Its transient host copy is at most kStreamedCaptureMinBytes.
    r = download_capture_data(lay, &job);
    if (!r.ok() || job.tokens.empty()) return r;
    bound_disk_chain().clear();  // async: ids unknown here
    (void)disk_cache_->submit(std::move(job));
    last_ssd_capture_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return Result<void>::Ok();
  }
  if (!allow_streamed) {
    last_ssd_capture_deferred_ = true;
    ssd_capture_pending_ = true;
    return Result<void>::Ok();
  }
  std::vector<uint64_t>& chain = bound_disk_chain();
  // `job` is moved into the writer below: the fetch callback must not look at it.
  std::vector<uint64_t> row_bytes;
  for (const auto& sct : job.sections) row_bytes.push_back(sct.row_bytes);
  const size_t n_job_sections = job.sections.size();
  std::vector<uint64_t> known;
  if (bound_disk_chain_sections() == n_job_sections) known = chain;
  const auto fetch = [&](uint32_t sec, uint64_t row_start, uint64_t rows, uint8_t* dst) -> Result<void> {
    if (sec >= lay.bases.size() || sec >= row_bytes.size() || lay.bases[sec] == nullptr) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "streamed capture: no base for section");
    }
    const uint64_t rb = row_bytes[sec];
    uint64_t real = rows;
    if (sec >= lay.n_main) {
      // MTP sections: only rows the MTP layer really holds; the rest stays zero (as the old path).
      const uint64_t real_rows = (sec - lay.n_main < 3u) ? lay.mtp_valid_slots : lay.mtp_valid_pool;
      real = (row_start >= real_rows) ? 0u : std::min<uint64_t>(rows, real_rows - row_start);
    }
    if (real > 0u) {
      auto d = allocator_.download_from_device(dst, lay.bases[sec] + row_start * rb, static_cast<size_t>(real * rb));
      if (!d.ok()) return d;
    }
    if (real < rows) std::memset(dst + real * rb, 0, static_cast<size_t>((rows - real) * rb));
    return Result<void>::Ok();
  };
  // Earlier async writes (tools) must not interleave with this synchronous one.
  disk_cache_->flush();
  runtime::PrefixDiskStreamResult res;
  r = disk_cache_->write_streamed(std::move(job), fetch, known, &res, active_stream_abort_);
  const uint32_t BT = disk_cache_->config().block_tokens;
  const uint32_t P = lay.capture_pos;
  // Vouch only when every MTP row the blocks cover was real (no MTP sections, or MTP valid to P-1).
  const bool mtp_full = (lay.n_sections == lay.n_main) || (lay.mtp_valid_slots + 1u >= P);
  if (!r.ok()) {
    if (res.aborted) {
      chain.clear();
      for (size_t k = 0; mtp_full && k < res.block_ids.size(); ++k) {
        if ((static_cast<uint64_t>(k) + 1u) * BT + kDiskChainMarginRows <= P) {
          chain.push_back(res.block_ids[k]);
        }
      }
      set_bound_disk_chain_sections(lay.n_sections);
      last_ssd_stream_ = res;
      last_ssd_capture_deferred_ = true;
      ssd_capture_pending_ = true;
      last_ssd_capture_ms_ =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr,
                   "[arcjet-ssd-cache] streamed capture preempted after %zu blocks (%.1f ms); "
                   "will resume on next idle window\n",
                   res.block_ids.size(), last_ssd_capture_ms_);
      return r;
    }
    chain.clear();
    std::fprintf(stderr, "[arcjet-ssd-cache] streamed write skipped: %s\n", r.message().c_str());
    return Result<void>::Ok();
  }
  // Full blocks whose rows stay untouched until the slot is rewound (see trim_bound_disk_chain).
  chain.clear();
  for (size_t k = 0; mtp_full && k < res.block_ids.size(); ++k) {
    if ((static_cast<uint64_t>(k) + 1u) * BT + kDiskChainMarginRows <= P) chain.push_back(res.block_ids[k]);
  }
  set_bound_disk_chain_sections(lay.n_sections);
  last_ssd_stream_ = res;
  last_ssd_capture_ms_ =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::capture_disk_job(bool skip_if_covered,
                                           runtime::PrefixDiskWriteJob* out) {
  CaptureLayout lay{};
  auto r = capture_disk_job_meta(skip_if_covered, out, &lay);
  if (!r.ok() || out->tokens.empty()) return r;
  return download_capture_data(lay, out);
}

Result<void> Qwen4Runner::download_capture_data(const CaptureLayout& lay,
                                                runtime::PrefixDiskWriteJob* out) {
  runtime::PrefixDiskWriteJob& job = *out;
  uint64_t kv_bytes = 0;
  for (const auto& sct : job.sections) kv_bytes += sct.row_bytes * sct.rows;
  const uint64_t snap_bytes = static_cast<uint64_t>(job.snapshots.size()) * state_.recurrent_arena_bytes();
  if (!allocator_.check_host_headroom(kv_bytes + snap_bytes).ok()) {
    std::fprintf(stderr, "[arcjet-ssd-cache] capture skipped: host RAM headroom (ADR-0003)\n");
    *out = runtime::PrefixDiskWriteJob{};
    return Result<void>::Ok();
  }
  job.section_data.resize(static_cast<size_t>(kv_bytes));
  uint64_t off = 0;
  for (size_t i = 0; i < job.sections.size(); ++i) {
    const uint64_t n = job.sections[i].row_bytes * job.sections[i].rows;
    // MTP sections download only their real rows; the rest of the (zero-initialised) host copy
    // stays zero: slot P-1 (it pairs with the token AT P) and anything the MTP layer never reached.
    uint64_t n_dl = n;
    if (i >= lay.n_main) {
      const uint64_t real_rows = (i - lay.n_main < 3u) ? lay.mtp_valid_slots : lay.mtp_valid_pool;
      n_dl = std::min<uint64_t>(n, real_rows * job.sections[i].row_bytes);
    }
    if (n_dl > 0u) {
      auto d = allocator_.download_from_device(job.section_data.data() + off, lay.bases[i],
                                               static_cast<size_t>(n_dl));
      if (!d.ok()) return d;
    }
    off += n;
  }
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::capture_disk_job_meta(bool skip_if_covered,
                                                runtime::PrefixDiskWriteJob* out,
                                                CaptureLayout* lay) {
  ensure_disk_cache_ready();
  *out = runtime::PrefixDiskWriteJob{};
  *lay = CaptureLayout{};
  last_ssd_capture_mtp_slots_ = 0u;  // never report a previous capture's count for a no-op call
  if (!loaded_ || !has_disk_cache()) return Result<void>::Ok();
  const auto& hist = state_.token_history();
  const uint32_t live = std::min<uint32_t>(state_.seq_len(), static_cast<uint32_t>(hist.size()));
  // Content-addressed KV blocks require every stored row to depend only on tokens < pos, so a
  // checkpoint must not split an Indexer pool row (always true for the 64-aligned real model).
  const uint32_t kpool_c = (weights_.config().indexer_compress_ratio > 0u)
                               ? weights_.config().indexer_compress_ratio
                               : 4u;
  // V08: one host function owns the capture decision (candidate rule, pictures, "already
  // covered"). It is safe by itself, whatever guard the caller has: a checkpoint of another
  // picture is never offered and the entry is keyed by the live pictures.
  const DiskCapturePlan plan = plan_disk_capture(
      prefix_cache_.entries(), hist, live, live_vision_, state_.recurrent_arena_bytes(), kpool_c,
      /*require_kpool_aligned=*/true, kMaxDiskSnapshotsPerEntry,
      skip_if_covered ? disk_cache_.get() : nullptr);
  if (plan.empty() || plan.covered) return Result<void>::Ok();
  const std::vector<const PrefixCheckpoint*>& chosen = plan.chosen;
  const uint32_t P = plan.pos;

  runtime::PrefixDiskWriteJob& job = *out;
  std::vector<uint8_t*>& bases = lay->bases;
  disk_sections(P, &job.sections, &bases);
  // Ticket 21 follow-up: the MTP layer's prompt rows ride along as four trailing sections, but
  // only while the MTP runner vouches for a complete history (never persist fallback zeros).
  const size_t n_main_sections = job.sections.size();
  uint32_t mtp_valid_slots = 0u;
  uint32_t mtp_valid_pool = 0u;
  if (mtp_runner_.is_ready() && ssd_mtp_rows_) {
    const MtpPromptKvDiskCapturePlan cap = plan_mtp_prompt_kv_disk_capture(
        mtp_runner_.prompt_kv_enabled(), mtp_runner_.prompt_hist_ok(), P, mtp_runner_.mtp_seq_len());
    MtpPromptKvDiskView views[kMtpPromptKvDiskSections];
    if (cap.include && mtp_runner_.prompt_kv_disk_views(views)) {
      mtp_disk_sections(P, (P + kpool_c - 1u) / kpool_c, &job.sections);
      for (uint32_t k = 0; k < kMtpPromptKvDiskSections; ++k) bases.push_back(views[k].base);
      mtp_valid_slots = cap.valid_slots;
      mtp_valid_pool = mtp_prompt_kv_disk_zero_ranges(cap.valid_slots, kpool_c).pool_lo;
    } else if (mtp_runner_.prompt_kv_enabled()) {
      std::fprintf(stderr,
                   "[arcjet-ssd-cache] MTP rows not stored for this entry (%s): main KV only, a "
                   "later restore leaves the MTP history empty\n",
                   cap.include ? "MTP arena unavailable" : cap.reason);
    }
  }
  // Ticket 32a: the KV bytes are not copied here (see spill_prefix_to_disk / capture_disk_job); only
  // the recurrent snapshots (<= 4 x 63 MiB) are, so the host headroom check covers those plus one
  // streamed block.
  const uint64_t snap_bytes = static_cast<uint64_t>(chosen.size()) * state_.recurrent_arena_bytes();
  if (!allocator_.check_host_headroom(snap_bytes + (64ULL << 20)).ok()) {
    std::fprintf(stderr, "[arcjet-ssd-cache] capture skipped: host RAM headroom (ADR-0003)\n");
    return Result<void>::Ok();
  }
  key_disk_job(plan, hist, &job);
  lay->n_main = n_main_sections;
  lay->n_sections = static_cast<uint32_t>(job.sections.size());
  lay->mtp_valid_slots = mtp_valid_slots;
  lay->mtp_valid_pool = mtp_valid_pool;
  lay->capture_pos = P;
  last_ssd_capture_mtp_slots_ = mtp_valid_slots;
  const uint32_t L = weights_.config().num_hidden_layers;
  for (const auto* cp : chosen) {
    runtime::PrefixDiskSnapshot snap{};
    snap.pos = cp->pos;
    snap.blob = cp->materialize_fp32();
    snap.meta.assign(L + 1u, 0u);
    for (uint32_t l = 0; l < L && l < cp->dn_conv_pos.size(); ++l) snap.meta[l] = cp->dn_conv_pos[l];
    snap.meta[L] = cp->engram_conv_pos;
    job.snapshots.push_back(std::move(snap));
  }
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::prefill_with_prefix_cache(
    const std::vector<uint32_t>& tokens,
    const std::vector<uint32_t>& checkpoint_hints,
    std::vector<float>& logits_out,
    uint32_t* cached_tokens_out) {
  // Ticket 32b: the same chunks as before, read back to back (the scheduler calls the two halves with
  // other requests' work in between).
  auto rb = prefill_begin(tokens, checkpoint_hints, cached_tokens_out);
  if (!rb.ok()) return Result<void>::Err(rb.error(), rb.message());
  while (prefill_.active) {
    auto rc = prefill_continue(logits_out);
    if (!rc.ok()) return Result<void>::Err(rc.error(), rc.message());
  }
  return Result<void>::Ok();
}

Result<uint32_t> Qwen4Runner::prefill_begin(const std::vector<uint32_t>& tokens,
                                            const std::vector<uint32_t>& checkpoint_hints,
                                            uint32_t* cached_tokens_out) {
  using R = Result<uint32_t>;
  // Always consume per-request settings up front so early returns can never leak stale state onto
  // an unrelated request; callers re-supply budget & cap on UNAVAILABLE retry.
  const uint32_t req_cap = std::exchange(next_request_context_cap_, 0u);
  const uint32_t budget = std::exchange(next_budget_, 0u);
  vision::VisionInput vision = std::exchange(next_vision_, vision::VisionInput{});
  if (!loaded_) {
    return R::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Runner not loaded");
  }
  if (tokens.empty()) {
    return R::Err(ErrorCode::INVALID_ARGUMENT, "Empty token input");
  }
  // Ticket 32a + T36: per-conversation limit is effective_ctx_cap (<= state_.max_context_rows()),
  // while the slot is placed inside the decoupled `state_.arena_rows()` pool.
  const uint32_t effective_ctx_cap =
      effective_request_context_cap(req_cap, state_.max_context_rows());
  if (tokens.size() > static_cast<size_t>(effective_ctx_cap)) {
    return R::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds allocated context");
  }
  if (has_partial_layer_group()) {
    abort_partial_layer_group();
  }
  prefill_ = PrefillCursor{};
  const uint32_t total_len = static_cast<uint32_t>(tokens.size());

  // V05: the request's pictures. Everything below happens before any state change: a count
  // mismatch, a malformed span list, tokens that disagree with the spans, or a path that cannot
  // take pictures is a request error, never a partial fill.
  if (!vision.empty() || vision.rows || !vision.span_rows.empty()) {  // rows without a span are refused by plan_chunk
    const uint32_t kpool_v =
        (weights_.config().indexer_compress_ratio > 0) ? weights_.config().indexer_compress_ratio : 4u;
    auto pr = vision::plan_chunk(vision, tokens, 0u, total_len, kpool_v);
    if (!pr.ok()) return R::Err(pr.error(), pr.message());
    // V08: this request's cache keys. The digests are computed from the rows the engine is about
    // to copy in, so they describe what its KV rows will actually depend on.
    request_spans_ = arcjet::vision::key_spans_of(vision);
    const std::string why = vision_refusal_reason();
    if (!why.empty()) {
      std::fprintf(stderr, "[vision] picture request refused: %s\n", why.c_str());
      return R::Err(ErrorCode::UNSUPPORTED, "vision input refused: " + why);
    }
  } else {
    request_spans_.clear();  // V08: a text-only request never carries a picture's key
  }

  // Ticket 32a: pick / place / bind this conversation's slot first; the restore below then works on
  // the bound slot exactly as it worked on the one arena before.
  if (max_slots_ > 1u) {
    auto rs = plan_and_bind_slot(tokens, budget, effective_ctx_cap);
    if (!rs.ok()) {
      return R::Err(rs.error(), rs.message());
    }
  } else {
    // Slots off (ARCJET_KV_SLOTS=1): arm the exact prompt-end (pre-<think>) checkpoint for this
    // request; it is saved immediately when prefill finishes (non-MTP, slots=1 and batched too).
    if (vision.empty()) prompt_end_checkpoint_pending_ = true;  // V05: no checkpoint for a picture
    if (ssd_capture_pending_) {
    // Slots off (ARCJET_KV_SLOTS=1): the one conversation is replaced unless this prompt continues
    // it, so a capture deferred to idle is written now (plan_and_bind_slot does this with slots on).
    const auto& h = state_.token_history();
    const uint32_t len = std::min<uint32_t>(state_.seq_len(), static_cast<uint32_t>(h.size()));
    if (pending_capture_must_run_first(h, len, legacy_own_from_, tokens)) {
      auto rc = spill_prefix_to_disk(/*allow_streamed=*/true);
      ++slot_stats_.early_captures;
      std::fprintf(stderr,
                   "[arcjet-ssd-cache] pending capture ran before leaving the conversation (%s) in %.1f ms\n",
                   rc.ok() ? "ok" : rc.message().c_str(), last_ssd_capture_ms());
    }
    }
    // Slots off (ARCJET_KV_SLOTS=1): bind directly to effective_ctx_cap so solo decode also enforces
    // exact :200k/:500k or X-ARCJet-Max-Context caps without truncation.
    if (effective_ctx_cap != state_.max_seq_len() || state_.slot_base() != 0u) {
      auto rb = state_.bind_kv_rows(0u, effective_ctx_cap);
      if (rb.ok()) rb = mtp_runner_.bind_kv_rows(0u, effective_ctx_cap);
      if (!rb.ok()) return R::Err(rb.error(), rb.message());
    }
  }

  uint32_t restored = 0u;
  if (vision.empty()) {
    auto res_pos = restore_best_prefix_checkpoint(tokens);
    if (!res_pos.ok()) return R::Err(res_pos.error(), res_pos.message());
    restored = res_pos.value();
    state_.set_rope(vision::RopeState{});  // V05: a text conversation never carries an offset
  } else {
    // V08: the cache keys know the pictures, so a picture request reuses a cached prefix exactly
    // as a text request does, and only up to where its own spans agree with the entry's: never
    // inside an image, and back to before the span for another or an unknown picture. The same
    // picture in the next turn of one chat therefore resumes its own rows.
    auto res_pos = restore_best_prefix_checkpoint(tokens);
    if (!res_pos.ok()) return R::Err(res_pos.error(), res_pos.message());
    restored = res_pos.value();
    prefill_.vision = std::move(vision);
    // Every later row's 3-axis angle depends on this conversation's spans, including the rows of
    // a fully cached prompt (no chunk runs, so the chunk path cannot set it).
    vision::RopeState rope;
    rope.set(prefill_.vision.spans);
    state_.set_rope(rope);
    auto eb = state_.ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) return R::Err(eb.error(), eb.message());
    // A deferred capture owed by another conversation's slot would be written under this
    // request's tokens; drop it (that conversation simply misses the SSD tier next time).
    if (ssd_capture_pending_) {
      drop_pending_disk_capture();
      std::fprintf(stderr, "[vision] dropped a deferred SSD capture owed by another slot\n");
    }
    std::fprintf(stderr,
                 "[vision] picture request: %zu span(s), %u prompt tokens; %u cached tokens reused\n",
                 prefill_.vision.spans.size(), total_len, restored);
  }
  if (cached_tokens_out) *cached_tokens_out = restored;
  // v2.0 Speed Track S4: Wire `ingest_prompt()` after prefix-cache restore so
  // `last_prompt_is_code_or_tool_` is accurately classified (code/tool vs plain chat) and
  // AgSpec prompt suffix shadows activate cleanly (with vision placeholder fencing).
  (void)ingest_prompt_tokens(tokens.data(), tokens.size());
  // Rows from `restored` on are rewritten by this request: SSD blocks reaching there are stale.
  trim_bound_disk_chain(restored);

  const uint32_t max_chunk = state_.max_chunk();
  const bool align64 = uses_chunk64_prefill_align() && total_len >= kPrefixChunkAlign;
  const uint32_t rem_chunk = total_len % max_chunk;
  const bool short_tail = align64 && rem_chunk > 0u && rem_chunk < kPrefixChunkAlign;
  const uint32_t max_interior =
      align64 ? (short_tail ? (total_len - rem_chunk) : (total_len - kPrefixChunkAlign))
              : total_len;

  prefill_.targets = plan_prefill_checkpoint_targets(
      checkpoint_hints, restored, total_len, max_chunk, align64, max_interior, kPrefixChunkAlign);
  // V05: a picture request writes no prefix checkpoint. The cache keys know the pictures (V08), but
  // capturing a picture conversation has not run on the NAS yet, so the block stays.
  if (!prefill_.vision.empty()) prefill_.targets.clear();
  prefill_.tokens = tokens;
  prefill_.cursor = restored;
  prefill_.total = total_len;
  prefill_.align64 = align64;
  prefill_.short_tail = short_tail;
  prefill_.tidx = 0;
  prefill_.active = restored < total_len;
  prefill_.dflash2_capture_active = false;
  prefill_.dflash2_capture_start = 0u;
  prefill_.dflash2_capture_end = 0u;
  if (mtp_runner_.dflash2_attached()) {
    const uint32_t dslot = dflash2_ring_for_bound_slot();
    mtp_runner_.dflash2_select_slot(dslot);
    const uint32_t dctx = mtp_runner_.dflash2_slot_context_len(dslot);
    if (restored == 0u) {
      mtp_runner_.dflash2_begin_prefill(dslot);
    } else if (dctx == restored) {
      // Exact prefix cache hit: keep the warm DFlash2 KV ring as-is.
    } else if (dctx > restored &&
               (dctx - restored) <= mtp_runner_.dflash2_slot_ring_rows(dslot)) {
      mtp_runner_.dflash2_rollback_slot(dslot, dctx - restored);
    } else {
      mtp_runner_.dflash2_begin_prefill(dslot);
    }
    const uint32_t tail_start =
        (total_len > kDflash2MaxTapRows) ? (total_len - kDflash2MaxTapRows) : 0u;
    prefill_.dflash2_capture_active = (restored < total_len);
    prefill_.dflash2_capture_start = std::max<uint32_t>(restored, tail_start);
    prefill_.dflash2_capture_end = total_len;
  }
  return R::Ok(total_len - restored);
}

Result<uint32_t> Qwen4Runner::prefill_continue(std::vector<float>& logits_out) {
  using R = Result<uint32_t>;
  if (!prefill_.active) return R::Ok(0u);
  PrefillCursor& pc = prefill_;
  const std::vector<uint32_t>& tokens = pc.tokens;
  const uint32_t total_len = pc.total;
  const bool align64 = pc.align64;
  const uint32_t max_chunk =
      effective_prefill_chunk_size(state_.max_chunk(), prefill_chunk_cap_, align64);
  const bool short_tail = pc.short_tail;
  const auto& uniq_targets = pc.targets;

  if (pc.layer_cursor == 0u) {
    auto nr = mtp_runner_.normalize_recurrent_state();
    if (!nr.ok()) {
      pc = PrefillCursor{};
      recurrent_live_ = false;
      return R::Err(nr.error(), nr.message());
    }
    while (pc.tidx < uniq_targets.size() && uniq_targets[pc.tidx].first <= pc.cursor) {
      ++pc.tidx;
    }
    uint32_t next_stop = total_len;
    bool pin_at_stop = false;
    bool hit_target = false;
    if (pc.tidx < uniq_targets.size() && uniq_targets[pc.tidx].first <= pc.cursor + max_chunk) {
      next_stop = uniq_targets[pc.tidx].first;
      pin_at_stop = uniq_targets[pc.tidx].second;
      hit_target = true;
    } else {
      next_stop = std::min<uint32_t>(total_len, pc.cursor + max_chunk);
      // Avoid leaving a <64-token sliver right before the next 64-aligned checkpoint or prompt end
      // (unless total_len itself has a <64-token short_tail matching forward_tokens).
      if (align64 && next_stop < total_len && (next_stop - pc.cursor) > kPrefixChunkAlign) {
        const uint32_t bound =
            (pc.tidx < uniq_targets.size()) ? uniq_targets[pc.tidx].first : total_len;
        const bool is_short_final = (bound == total_len) && short_tail;
        if (!is_short_final && bound > next_stop && (bound - next_stop) < kPrefixChunkAlign) {
          next_stop -= kPrefixChunkAlign;
        }
      }
    }
    pc.chunk_len = next_stop - pc.cursor;
    pc.chunk_stop = next_stop;
    pc.chunk_hit_target = hit_target;
    pc.chunk_pin_at_stop = pin_at_stop;
  }

  const uint32_t L = weights_.config().num_hidden_layers;
  // v1.8 Review 1 (#15) + Wave 4: When EAGLE-3, --dump-eagle3-traces, or DFlash2 tap capture is
  // active, run all L layers per prefill chunk so cross-slot preemption never clobbers taps!
  const uint32_t group =
      (layered_prefill_ && prefill_layer_group_ > 0u && !mtp_runner_.eagle3_loaded() &&
       eagle3_trace_sink_ == nullptr && imatrix_capture_ == nullptr &&
       hessian_capture_ == nullptr && acts_dump_capture_ == nullptr &&
       !pc.dflash2_capture_active)
          ? std::min(prefill_layer_group_, L)
          : L;
  const uint32_t l_begin = pc.layer_cursor;
  const uint32_t l_end = std::min<uint32_t>(L, l_begin + group);
  const bool chunk_completes = (l_end >= L);
  const bool is_last_chunk = (pc.chunk_stop == total_len);
  const bool compute_logits = chunk_completes && is_last_chunk;

  MtpPromptChunkInfo prompt_info{};
  prompt_info.is_prompt = true;
  prompt_info.has_next = !is_last_chunk;
  prompt_info.next_token = is_last_chunk ? 0u : tokens[pc.chunk_stop];

  struct Dflash2CapWindowGuard {
    Qwen4Runner* self = nullptr;
    bool prev_active = false;
    uint32_t prev_start = 0u;
    uint32_t prev_end = 0u;
    ~Dflash2CapWindowGuard() {
      if (self != nullptr) {
        self->dflash2_cap_window_active_ = prev_active;
        self->dflash2_cap_window_start_ = prev_start;
        self->dflash2_cap_window_end_ = prev_end;
      }
    }
  } df_win_guard{this, dflash2_cap_window_active_, dflash2_cap_window_start_,
                 dflash2_cap_window_end_};
  if (pc.dflash2_capture_active) {
    dflash2_cap_window_active_ = true;
    dflash2_cap_window_start_ = pc.dflash2_capture_start;
    dflash2_cap_window_end_ = pc.dflash2_capture_end;
  }

  auto r = forward_layer_group(tokens.data() + pc.cursor, pc.chunk_len, l_begin, l_end,
                               tokens.data(), compute_logits,
                               compute_logits ? &logits_out : nullptr,
                               /*dump_out=*/nullptr, /*dump_step=*/0,
                               /*prof_out=*/nullptr, prompt_info);
  if (!r.ok()) {
    // V05: if the chunk's final wait failed the GPU may still copy from the picture rows, so they
    // outlive the cursor (see `retired_vision_`).
    retired_vision_ = std::move(pc.vision);
    pc = PrefillCursor{};
    recurrent_live_ = false;  // a failed chunk leaves the state arena undefined
    return R::Err(r.error(), r.message());
  }

  if (!chunk_completes) {
    pc.layer_cursor = l_end;
    // Once the layer group containing ple_layer_id has consumed this chunk's n-gram rows, warm the next
    // chunk's rows asynchronously while the GPU runs the remaining groups.
    const uint32_t ple = weights_.config().ple_layer_id;
    if (l_begin <= ple && ple < l_end && !is_last_chunk && weights_.ple().present &&
        engram_.is_open() && engram_warm_next_enabled()) {
      (void)engram_.warm_ahead_async(tokens.data(), pc.chunk_stop,
                                     std::min(max_chunk, total_len - pc.chunk_stop));
    }
    return R::Ok(total_len - pc.cursor);
  }

  pc.layer_cursor = 0u;
  pc.chunk_len = 0u;
  pc.cursor = pc.chunk_stop;
  if (pc.chunk_hit_target) {
    auto sr = save_prefix_checkpoint(pc.chunk_pin_at_stop);
    if (!sr.ok()) {
      pc = PrefillCursor{};
      recurrent_live_ = false;
      return R::Err(sr.error(), sr.message());
    }
    ++pc.tidx;
  }
  pc.chunk_hit_target = false;
  pc.chunk_pin_at_stop = false;

  if (pc.cursor < total_len) return R::Ok(total_len - pc.cursor);

  pc.active = false;
  if (max_slots_ > 1u) {
    // Ticket 32a: the state arena now holds this conversation's live state; remember where its prompt
    // ended so a later prompt can tell "my own next turn" from "another agent sharing my start".
    recurrent_live_ = true;
    const int idx = slot_index(bound_slot_);
    if (idx >= 0) {
      slots_[static_cast<size_t>(idx)].own_from =
          slot_own_from(tokens, Qwen4Config::im_start_token_id, Qwen4Config::im_end_token_id);
      slots_[static_cast<size_t>(idx)].last_use = ++slot_clock_;
    }
  } else {
    legacy_own_from_ = slot_own_from(tokens, Qwen4Config::im_start_token_id, Qwen4Config::im_end_token_id);
  }
  pc.tokens = std::vector<uint32_t>();
  pc.vision.release_rows();  // the last chunk has run and was waited for
  // Ticket 02 (v1.6) cold-review fix: save the exact prompt-end (pre-<think>) checkpoint right here
  // at the end of prefill, while the turn is held, for every decode mode (non-MTP, slots=1, batched).
  if (prefill_.vision.empty()) maybe_save_prompt_end_checkpoint();  // V05: never for a picture
  return R::Ok(0u);
}

Result<void> Qwen4Runner::run_hc_mix(const HcLayerWeights& hc,
                                     const float* res_hc_dev,
                                     uint32_t T,
                                     bool with_inject) {
  const auto& cfg = weights_.config();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t LR = cfg.hc_lowrank;

  auto r = xe::seq::grouped_rms_norm(exec_, res_hc_dev, hc.w_norm, state_.x_norm_dev, T, HC, D,
                                     cfg.rms_norm_eps);
  if (!r.ok()) return r;

  // Site (c3): dual-output block-2048 FWHT for hc_down / hc_inject.
  // Writes strictly to a separate scratch slice (`x_norm_rot_dev`), NEVER overwriting
  // `state_.x_norm_dev` (which `hc_mix_collapse` MUST read in unrotated D*n_s basis — Trap 6!).
  const TensorRotationMeta down_rot =
      hc.fused_down_inject ? hc.w_down_inject.rotation : hc.w_down.rotation;
  if (!hc.fused_down_inject && with_inject && hc.w_down.rotation != hc.w_inject.rotation) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "run_hc_mix: mismatched rotation metadata on split hc_down/hc_inject");
  }
  const float* down_in_dev = state_.x_norm_dev;
  if (down_rot.enabled()) {
    if (state_.ple_scratch_dev == nullptr) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                               "run_hc_mix: null ple_scratch_dev for Site (c3) x_norm_rot_dev");
    }
    // ple_scratch_dev holds 4 * max_chunk * HC * D floats and is free during HC transitions;
    // [0..T*HC*D) is reserved for gate_buf fallback, [T*HC*D..2*T*HC*D) holds x_norm_rot_dev.
    float* x_norm_rot_dev = state_.ple_scratch_dev + static_cast<size_t>(T) * HC * D;
    r = xe::seq::fwht_transform_f32(exec_, state_.x_norm_dev, x_norm_rot_dev, T * HC, D, down_rot);
    if (!r.ok()) return r;
    down_in_dev = x_norm_rot_dev;
  }

  if (hc.fused_down_inject) {
    r = linear_op(exec_, hc.w_down_inject, down_in_dev, state_.down_inject_dev, T);
    if (!r.ok()) return r;
    r = xe::seq::hc_down_silu_split(exec_, state_.down_inject_dev, state_.lo_dev,
                                    with_inject ? state_.inject_dev : nullptr, T, LR, HC,
                                    hc.w_down_inject.rows);
    if (!r.ok()) return r;
  } else {
    r = linear_op(exec_, hc.w_down, down_in_dev, state_.down_inject_dev, T);
    if (!r.ok()) return r;
    r = xe::seq::hc_down_silu_split(exec_, state_.down_inject_dev, state_.lo_dev, nullptr, T, LR,
                                    HC, LR);
    if (!r.ok()) return r;
    if (with_inject) {
      r = linear_op(exec_, hc.w_inject, down_in_dev, state_.inject_dev, T);
      if (!r.ok()) return r;
      // Scale inject by 1/hc_count
      // Reuse hc_down_silu_split with hc_lowrank=0? Use dedicated split with offset 0:
      r = xe::seq::hc_down_silu_split(exec_, state_.inject_dev, state_.lo_dev, state_.inject_dev, T,
                                      0, HC, HC);
      if (!r.ok()) return r;
    }
  }

  // Site (d): optional online D_256 + H_256 on lo -> separate lo_rot_dev (preserving state_.lo_dev).
  const float* up_in_dev = state_.lo_dev;
  if (hc.w_up.rotation.enabled()) {
    if (state_.ple_scratch_dev == nullptr || LR > 2u * HC * D) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "run_hc_mix: Site (d) lo_rot_dev exceeds ple_scratch_dev capacity (LR > 2*HC*D)");
    }
    float* lo_rot_dev = state_.ple_scratch_dev + 2ULL * static_cast<size_t>(T) * HC * D;
    r = xe::seq::fwht_transform_f32(exec_, state_.lo_dev, lo_rot_dev, T, LR, hc.w_up.rotation);
    if (!r.ok()) return r;
    up_in_dev = lo_rot_dev;
  }

  float* gate_buf = (T <= state_.gate_hc_rows()) ? state_.gate_hc_dev : state_.ple_scratch_dev;
  r = linear_op(exec_, hc.w_up, up_in_dev, gate_buf, T);
  if (!r.ok()) return r;
  return xe::seq::hc_mix_collapse(exec_, state_.x_norm_dev, gate_buf, state_.mixed_dev, T,
                                  HC, D);
}

Result<void> Qwen4Runner::run_hc_transition(const HcLayerWeights& hc,
                                            float* res_hc_dev,
                                            const float* y_sub_dev,
                                            uint32_t T,
                                            bool with_inject,
                                            bool elide_x_norm) {
  const auto& cfg = weights_.config();
  const bool hc_has_rot =
      (hc.fused_down_inject ? hc.w_down_inject.rotation.enabled()
                            : (hc.w_down.rotation.enabled() || hc.w_inject.rotation.enabled())) ||
      hc.w_up.rotation.enabled();
  const auto res_base_addr = reinterpret_cast<std::uintptr_t>(state_.res_hc_dev);
  const auto res_end_addr =
      res_base_addr + static_cast<std::uintptr_t>(state_.max_chunk()) * cfg.hc_count *
                          cfg.hidden_size * sizeof(float);
  const auto res_cur_addr = reinterpret_cast<std::uintptr_t>(res_hc_dev);
  const bool in_res_hc =
      (state_.res_hc_dev != nullptr && res_cur_addr >= res_base_addr && res_cur_addr < res_end_addr);
  if (!hc_has_rot && T >= 2u && hc.fused_down_inject && in_res_hc) {
    const auto plan = xe::plan_hc_prefill(hc.w_down_inject, T, cfg.hc_count, cfg.hidden_size,
                                          cfg.hc_lowrank);
    if (plan.fused) {
      xe::hc::HcPrefillArgs a{};
      a.w_down_inject = &hc.w_down_inject;
      a.w_up = &hc.w_up;
      a.w_norm_dev = hc.w_norm;
      a.res_hc_dev = res_hc_dev;
      a.y_sub_dev = y_sub_dev;
      a.inject_in_dev = (y_sub_dev != nullptr) ? state_.inject_dev : nullptr;
      a.x_norm_dev = state_.x_norm_dev;
      a.down_inject_scratch_dev = state_.down_inject_dev;
      a.lo_dev = state_.lo_dev;
      a.inject_out_dev = with_inject ? state_.inject_dev : nullptr;
      // Pass a valid scratch pointer unconditionally (ple_scratch_dev is free between sub-blocks
      // when T > gate_hc_rows); xe::hc::prefill_mix ignores gate_dev when fused w_up is active.
      a.gate_dev = (T <= state_.gate_hc_rows()) ? state_.gate_hc_dev : state_.ple_scratch_dev;
      a.mixed_dev = state_.mixed_dev;
      a.T = T;
      a.hc_count = cfg.hc_count;
      a.hidden_size = cfg.hidden_size;
      a.hc_lowrank = cfg.hc_lowrank;
      a.eps = cfg.rms_norm_eps;
      a.elide_x_norm = elide_x_norm;
      return xe::hc::prefill_mix(exec_, a);
    }
  }
  if (y_sub_dev != nullptr) {
    auto r = xe::seq::hc_combine(exec_, res_hc_dev, y_sub_dev, state_.inject_dev, T, cfg.hc_count,
                                 cfg.hidden_size);
    if (!r.ok()) return r;
  }
  return run_hc_mix(hc, res_hc_dev, T, with_inject);
}

Result<void> Qwen4Runner::forward_tokens(const uint32_t* tokens,
                                         uint32_t T,
                                         std::vector<float>& logits_out,
                                         parity::ParityDump* dump_out,
                                         int32_t dump_step) {
  // Ticket 14: prefill / forward reads and writes the state arena directly, so hand the
  // authoritative DeltaNet S back before touching it (no-op unless MTP ping-pong left parity odd).
  {
    auto nr = mtp_runner_.normalize_recurrent_state();
    if (!nr.ok()) return nr;
  }

  if (!loaded_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Runner not loaded");
  }
  if (!tokens || T == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Empty token input");
  }
  if (state_.seq_len() + T > state_.max_seq_len()) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds allocated context");
  }

  // Fast path: static Pre-Recorded Decode Graph for T=1 when parity dumps are not requested.
  if (T == 1u && dump_out == nullptr && is_decode_graph_ready()) {
    const float* logits_ptr = nullptr;
    auto r = decode_graph_.execute_step(tokens[0], &logits_ptr);
    if (!r.ok()) return r;
    logits_out.assign(logits_ptr, logits_ptr + weights_.config().vocab_size);
    return Result<void>::Ok();
  }

  const uint32_t start_pos = state_.seq_len();
  const uint32_t end_pos = start_pos + T;
  if (start_pos == 0u && T > 1u) {
    (void)ingest_prompt_tokens(tokens, T);
  }
  struct Dflash2FwdWindowGuard {
    Qwen4Runner* self = nullptr;
    bool prev_active = false;
    uint32_t prev_start = 0u;
    uint32_t prev_end = 0u;
    ~Dflash2FwdWindowGuard() {
      if (self != nullptr) {
        self->dflash2_cap_window_active_ = prev_active;
        self->dflash2_cap_window_start_ = prev_start;
        self->dflash2_cap_window_end_ = prev_end;
      }
    }
  } df_fwd_guard{this, dflash2_cap_window_active_, dflash2_cap_window_start_,
                 dflash2_cap_window_end_};
  if (mtp_runner_.dflash2_attached()) {
    const uint32_t dslot = dflash2_ring_for_bound_slot();
    if (start_pos == 0u) {
      mtp_runner_.dflash2_begin_prefill(dslot);
    } else {
      mtp_runner_.dflash2_select_slot(dslot);
    }
    const uint32_t tail_start =
        (end_pos > kDflash2MaxTapRows) ? (end_pos - kDflash2MaxTapRows) : 0u;
    dflash2_cap_window_active_ = true;
    dflash2_cap_window_start_ = std::max<uint32_t>(start_pos, tail_start);
    dflash2_cap_window_end_ = end_pos;
  }

  const uint32_t max_chunk = state_.max_chunk();
  uint32_t offset = 0;
  while (offset < T) {
    const uint32_t chunk = std::min<uint32_t>(max_chunk, T - offset);
    const bool is_last = (offset + chunk == T);
    // Ticket 21: T > 1 is a prompt prefill; a single token is a decode step and never fills MTP KV.
    MtpPromptChunkInfo prompt_info{};
    prompt_info.is_prompt = (T > 1u);
    prompt_info.has_next = !is_last;
    prompt_info.next_token = is_last ? 0u : tokens[offset + chunk];
    auto r = forward_chunk(tokens + offset, chunk, is_last, is_last ? &logits_out : nullptr,
                           is_last ? dump_out : nullptr, dump_step, nullptr, prompt_info);
    if (!r.ok()) return r;
    offset += chunk;
  }
  return Result<void>::Ok();
}

Result<uint32_t> Qwen4Runner::sample_logits_host(const float* logits,
                                                 size_t vocab_size,
                                                 const GenerationRequest& req,
                                                 std::mt19937_64& rng) {
  if (!logits || vocab_size == 0u) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "sample_logits_host: empty logits");
  }
  if (req.temperature <= 0.0f || req.top_k == 1u) {
    uint32_t best_id = 0u;
    float best_val = -std::numeric_limits<float>::infinity();
    bool found = false;
    for (size_t i = 0; i < vocab_size; ++i) {
      const float v = logits[i];
      if (std::isnan(v)) continue;
      if (!found || v > best_val) {
        best_val = v;
        best_id = static_cast<uint32_t>(i);
        found = true;
      }
    }
    if (!found) {
      return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "All logits are NaN");
    }
    return Result<uint32_t>::Ok(best_id);
  }

  std::vector<HostCandidate> cands;
  cands.reserve(vocab_size);
  for (size_t i = 0; i < vocab_size; ++i) {
    const float v = logits[i];
    if (!std::isnan(v) && v > -std::numeric_limits<float>::infinity()) {
      cands.push_back({v, static_cast<uint32_t>(i)});
    }
  }
  if (cands.empty()) {
    return Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "No finite candidate logits available");
  }

  if (req.top_k > 0u && req.top_k < cands.size()) {
    std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(req.top_k),
                      cands.end(), host_candidate_better);
    cands.resize(req.top_k);
  } else {
    std::sort(cands.begin(), cands.end(), host_candidate_better);
  }
  return sample_sorted_host_candidates(cands.data(), cands.size(), req, rng);
}

uint32_t Qwen4Runner::sample_logits_host_masked(const float* logits,
                                                size_t vocab_size,
                                                const GenerationRequest& req,
                                                std::mt19937_64& rng,
                                                const TokenConstraint& constraint) {
  const auto V = static_cast<uint32_t>(vocab_size);
  if (req.temperature <= 0.0f || req.top_k == 1u) {
    return masked_argmax(logits, V, constraint);
  }
  thread_local std::vector<RankedLogit> ranked;
  collect_allowed_desc(logits, V, constraint, req.top_k, -std::numeric_limits<float>::infinity(),
                       ranked);
  if (ranked.empty()) return constraint.fallback_token();
  thread_local std::vector<HostCandidate> cands;
  cands.clear();
  for (const auto& r : ranked) cands.push_back({r.val, r.id});
  auto sr = sample_sorted_host_candidates(cands.data(), cands.size(), req, rng);
  return sr.ok() ? sr.value() : constraint.fallback_token();
}

const float* Qwen4Runner::download_last_logits() {
  if (!loaded_) return nullptr;
#ifdef ARCJET_ENABLE_GPU
  if ((weights_.has_two_level_lm_head() || weights_.has_hi6_lm_head() ||
       weights_.has_proxy3_lm_head()) &&
      state_.mixed_dev != nullptr && state_.logits_dev != nullptr) {
    auto cr = ctx_.reset_cmd_list();
    if (cr.ok()) {
      xe::XeExecContext ex{};
      ex.ctx = &ctx_;
      ex.modules = &modules_;
      ex.cmd_list = ctx_.primary_cmd_list();
      ex.auto_barrier = true;
      cr = xe::gemv::matvec_f32(ex, weights_.lm_head(), state_.mixed_dev, state_.logits_dev);
      if (cr.ok()) cr = ctx_.submit_and_sync();
    }
    if (!cr.ok()) return nullptr;
  }
#endif
  const size_t bytes = static_cast<size_t>(weights_.config().vocab_size) * sizeof(float);
  auto r = allocator_.download_from_device(state_.logits_host(), state_.logits_dev, bytes);
  return r.ok() ? state_.logits_host() : nullptr;
}

std::string Qwen4Runner::vision_refusal_reason() const {
  // The paths of ADR-0010 section 2.3 that have no 3-axis twin. A picture request is refused
  // before any state changes; text-only requests are never affected.
  if (state_.kv_quant_mode() != KvQuantMode::Q8G32) {
    return "KV format is not Q8G32 (FP16 / NVFP4 KV have no 3-axis kernel)";
  }
  if (kv_smooth_fwht_) return "ARCJET_KV_SMOOTH_FWHT is on (no 3-axis kernel)";
  if (xe::seq::paged_kv_enabled()) return "paged KV is on (no 3-axis kernel)";
  if (mtp_runner_.eagle3_loaded() || eagle3_trace_sink_ != nullptr) {
    return "EAGLE-3 is loaded (its catch-up re-embeds context tokens)";
  }
  if (mtp_runner_.dflash2_attached()) return "DFlash2 is attached (it re-embeds context tokens)";
  if (weights_.has_hetero_moe()) return "hetero MoE is on (its decode path has no 3-axis twin)";
  return {};
}

uint32_t Qwen4Runner::max_batched_vision_rows() const noexcept {
  if (!loaded_ || state_.kv_quant_mode() != KvQuantMode::Q8G32 || kv_smooth_fwht_) return 0u;
  const uint32_t kpool = (weights_.config().indexer_compress_ratio > 0u)
                             ? weights_.config().indexer_compress_ratio
                             : 4u;
  return vision::compute_batched_vision_pool_cap(state_.max_context_rows(), kpool,
                                                 Qwen4MtpRunner::kMaxBatchRows);
}

Result<void> Qwen4Runner::decode_step_fast(uint32_t token_id, const float** logits_host_out) {
  // Ticket 14: the non-MTP decode path reads the state arena directly, so hand the authoritative
  // DeltaNet S back before touching it (no-op unless MTP ping-pong left the parity odd).
  {
    auto nr = mtp_runner_.normalize_recurrent_state();
    if (!nr.ok()) return nr;
  }

  if (!loaded_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Runner not loaded");
  }
  if (is_decode_graph_ready()) {
    return decode_graph_.execute_step(token_id, logits_host_out);
  }
  auto r = forward_chunk(&token_id, 1u, /*compute_logits=*/true, nullptr, nullptr, 0, nullptr);
  if (!r.ok()) return r;
  if (logits_host_out) {
    *logits_host_out = state_.logits_host();
  }
  return Result<void>::Ok();
}

bool Qwen4Runner::io_uring_weights_active() const noexcept {
#if defined(ARCJET_HAS_RAW_IO_URING)
  return parse_runner_bool_env("ARCJET_WEIGHT_IO_URING", std::getenv("ARCJET_WEIGHT_IO_URING"),
                               /*default_val=*/true) &&
         runtime::io_uring_enabled();
#else
  return false;
#endif
}

bool Qwen4Runner::cb_events_active() const noexcept {
  return runtime::ZeContext::cb_events_enabled() && ctx_.has_counter_based_events();
}

Result<void> Qwen4Runner::decode_step_greedy(uint32_t token_id,
                                             uint32_t* next_token_out,
                                             float* max_logit_out,
                                             size_t* host_bytes_copied_out,
                                             bool allow_hi4) {
  // Ticket 14: the non-MTP decode path reads the state arena directly, so hand the authoritative
  // DeltaNet S back before touching it (no-op unless MTP ping-pong left the parity odd).
  {
    auto nr = mtp_runner_.normalize_recurrent_state();
    if (!nr.ok()) return nr;
  }
  if (!loaded_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Runner not loaded");
  }
  if (!next_token_out) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "decode_step_greedy: null output");
  }
  if (is_decode_graph_ready()) {
    xe::gemv::TokenSelectGreedyResult gres{};
    auto r = decode_graph_.execute_step_greedy(token_id, &gres, allow_hi4);
    if (!r.ok()) return r;
    if (host_bytes_copied_out) {
      *host_bytes_copied_out = sizeof(xe::gemv::TokenSelectGreedyResult);
    }
    if (gres.token_id == xe::gemv::kTokenSelectInvalidId) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "All logits are NaN");
    }
    *next_token_out = gres.token_id;
    if (max_logit_out) *max_logit_out = gres.max_logit;
    return Result<void>::Ok();
  }

  const float* lptr = nullptr;
  auto r = decode_step_fast(token_id, &lptr);
  if (!r.ok()) return r;
  const size_t vocab_sz = weights_.config().vocab_size;
  if (host_bytes_copied_out) {
    *host_bytes_copied_out = vocab_sz * sizeof(float);
  }
  GenerationRequest greedy_req{};
  greedy_req.temperature = 0.0f;
  std::mt19937_64 dummy_rng(0);
  auto sr = sample_logits_host(lptr, vocab_sz, greedy_req, dummy_rng);
  if (!sr.ok()) return Result<void>::Err(sr.error(), sr.message());
  *next_token_out = sr.value();
  if (max_logit_out) *max_logit_out = lptr[sr.value()];
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::decode_step_select(uint32_t token_id,
                                             const GenerationRequest& req,
                                             std::mt19937_64& rng,
                                             uint32_t* next_token_out,
                                             size_t* host_bytes_copied_out) {
  // Ticket 14: the non-MTP decode path reads the state arena directly, so hand the authoritative
  // DeltaNet S back before touching it (no-op unless MTP ping-pong left the parity odd).
  {
    auto nr = mtp_runner_.normalize_recurrent_state();
    if (!nr.ok()) return nr;
  }
  if (!loaded_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Runner not loaded");
  }
  if (!next_token_out) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "decode_step_select: null output");
  }
  if (decode_select_is_greedy(req)) {
    const bool allow_hi4 = !(req.constraint != nullptr && req.constraint->active());
    return decode_step_greedy(token_id, next_token_out, nullptr, host_bytes_copied_out,
                              allow_hi4);
  }

  const size_t vocab_sz = weights_.config().vocab_size;
  auto run_gpu_dual_pivot_on_logits_dev = [&](size_t prior_copied_bytes) -> Result<void> {
    const uint64_t seed64 = rng();
    const uint32_t seed_lo = static_cast<uint32_t>(seed64);
    const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);
    auto r = ctx_.reset_cmd_list();
    if (!r.ok()) return r;
    xe::XeExecContext dp_exec = exec_;
    dp_exec.cmd_list = ctx_.primary_cmd_list();
    dp_exec.auto_barrier = true;
    r = xe::gemv::token_select_sample(
        dp_exec, state_.logits_dev, static_cast<uint32_t>(vocab_sz), req.temperature,
        /*top_k=*/0u, req.top_p, seed_lo, seed_hi, state_.seq_len(), /*subseq=*/0u,
        dual_pivot_scratch_, dual_pivot_tok_dev_, /*use_wide_vocab_mode=*/true,
        /*vocab_map_dev=*/nullptr, /*out_active_probs_dev=*/nullptr, /*patcher=*/nullptr,
        req.min_p, /*use_dual_pivot=*/true);
    if (!r.ok()) return r;
    r = ctx_.submit_and_sync();
    if (!r.ok()) return r;
    uint32_t sampled_tok = 0u;
    r = allocator_.download_from_device(&sampled_tok, dual_pivot_tok_dev_, sizeof(uint32_t));
    if (!r.ok()) return r;
    if (host_bytes_copied_out) {
      *host_bytes_copied_out = prior_copied_bytes + sizeof(uint32_t);
    }
    *next_token_out = sampled_tok;
    return Result<void>::Ok();
  };

  if (is_decode_graph_ready()) {
    // Fast Dual-Pivot path (Ticket 53 / T55, v1.4): min_p > 0 with top_k <= 256 dispatches
    // directly through `decode_graph_.execute_step_sample(...)` (1 mutable CL, 4 B D2H, zero
    // double-CL submission and zero HI4/LO4 logit-pruning hazard). top_k > 256 falls through to
    // host sampling so top_k is never silently dropped.
    if (req.min_p > 0.0f && req.top_k <= xe::gemv::kTokenSelectMaxTopK &&
        xe::gemv::token_select_dual_pivot_enabled()) {
      const uint64_t seed64 = rng();
      uint32_t tok = 0u;
      size_t copied = 0u;
      auto r = decode_graph_.execute_step_sample(
          token_id, req.temperature, req.top_k, req.top_p, req.min_p, seed64, &tok, &copied);
      if (!r.ok()) return r;
      if (tok == xe::gemv::kTokenSelectInvalidId) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "All logits are NaN");
      }
      if (host_bytes_copied_out) *host_bytes_copied_out = copied;
      *next_token_out = tok;
      return Result<void>::Ok();
    }

    // Fast exact path A: 0 < top_k <= 256 (always exact, zero fallback).
    if (req.top_k > 0u && req.top_k <= xe::gemv::kTokenSelectMaxTopK) {
      const xe::gemv::TokenSelectTopKOutput* topk_out = nullptr;
      size_t copied = 0u;
      auto r = decode_graph_.execute_step_topk(token_id, req.top_k, /*compute_z_all=*/false,
                                               1.0f / req.temperature, &topk_out, &copied);
      if (!r.ok()) return r;
      if (host_bytes_copied_out) *host_bytes_copied_out = copied;
      const uint32_t cnt = std::min(topk_out->header.count, xe::gemv::kTokenSelectMaxTopK);
      std::array<HostCandidate, xe::gemv::kTokenSelectMaxTopK> cands{};
      for (uint32_t i = 0; i < cnt; ++i) {
        cands[i] = {topk_out->candidates[i].logit, topk_out->candidates[i].id};
      }
      auto sr = sample_sorted_host_candidates(cands.data(), cnt, req, rng);
      if (!sr.ok()) return Result<void>::Err(sr.error(), sr.message());
      *next_token_out = sr.value();
      return Result<void>::Ok();
    }

    // Fast exact path B (kept FIRST for 100% bit-exact parity with sample_logits_host on
    // top_k == 0, min_p <= 0, 0 < top_p < 1): interval-proven top-256 coverage; falls back to
    // GPU Dual-Pivot on already-computed `state_.logits_dev` (zero 993 KB download!) when enabled.
    if (req.top_k == 0u && req.min_p <= 0.0f && req.top_p > 0.0f && req.top_p < 1.0f) {
      const xe::gemv::TokenSelectTopKOutput* topk_out = nullptr;
      size_t copied = 0u;
      auto r = decode_graph_.execute_step_topk(token_id, xe::gemv::kTokenSelectMaxTopK,
                                               /*compute_z_all=*/true, 1.0f / req.temperature,
                                               &topk_out, &copied);
      if (!r.ok()) return r;
      auto sr = sample_sorted_host_candidates_with_z(*topk_out, req, rng);
      if (sr.ok()) {
        if (host_bytes_copied_out) *host_bytes_copied_out = copied;
        *next_token_out = sr.value();
        return Result<void>::Ok();
      }
      if (sr.error() != ErrorCode::UNSUPPORTED) {
        return Result<void>::Err(sr.error(), sr.message());
      }
      if (xe::gemv::token_select_dual_pivot_enabled() &&
          dual_pivot_scratch_.device_buf != nullptr && dual_pivot_tok_dev_ != nullptr) {
        return run_gpu_dual_pivot_on_logits_dev(copied);
      }
      // Lossless fallback: download already-computed `state_.logits_dev` without re-running model.
      const size_t full_bytes = vocab_sz * sizeof(float);
      auto dr = allocator_.download_from_device(state_.logits_host(), state_.logits_dev, full_bytes);
      if (!dr.ok()) return dr;
      if (host_bytes_copied_out) *host_bytes_copied_out = copied + full_bytes;
      auto fr = sample_logits_host(state_.logits_host(), vocab_sz, req, rng);
      if (!fr.ok()) return Result<void>::Err(fr.error(), fr.message());
      *next_token_out = fr.value();
      return Result<void>::Ok();
    }
  }

  // Fallback path (top_k > 256, top_k == 0 & top_p >= 1.0, or decode graph disabled).
  const float* lptr = nullptr;
  auto r = decode_step_fast(token_id, &lptr);
  if (!r.ok()) return r;
  if (host_bytes_copied_out) *host_bytes_copied_out = vocab_sz * sizeof(float);
  auto sr = sample_logits_host(lptr, vocab_sz, req, rng);
  if (!sr.ok()) return Result<void>::Err(sr.error(), sr.message());
  *next_token_out = sr.value();
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::profile_decode_step(uint32_t token_id,
                                              DecodeStageProfile& profile_out,
                                              const float** logits_host_out) {
  // Ticket 14: profiling decode reads the state arena directly (no-op unless parity is odd).
  {
    auto nr = mtp_runner_.normalize_recurrent_state();
    if (!nr.ok()) return nr;
  }

  if (!loaded_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Runner not loaded");
  }
  if (!decode_graph_.is_ready()) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "Decode graph not ready");
  }
  return decode_graph_.profile_step(token_id, profile_out, logits_host_out);
}

Result<void> Qwen4Runner::profile_decode_step_select(
    uint32_t token_id,
    DecodeSelectMode mode,
    uint32_t top_k,
    bool compute_z_all,
    float inv_temperature,
    DecodeStageProfile& profile_out,
    xe::gemv::TokenSelectGreedyResult* greedy_out,
    const xe::gemv::TokenSelectTopKOutput** topk_out,
    const float** logits_host_out) {
  // Ticket 14: profiling decode reads the state arena directly (no-op unless parity is odd).
  {
    auto nr = mtp_runner_.normalize_recurrent_state();
    if (!nr.ok()) return nr;
  }

  if (!loaded_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Runner not loaded");
  }
  if (!decode_graph_.is_ready()) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "Decode graph not ready");
  }
  return decode_graph_.profile_step_select(token_id, mode, top_k, compute_z_all, inv_temperature,
                                           profile_out, greedy_out, topk_out, logits_host_out);
}

Result<void> Qwen4Runner::profile_prefill_tokens(const uint32_t* tokens,
                                                 uint32_t T,
                                                 PrefillStageProfile& profile_out,
                                                 const float** logits_host_out) {
  // Ticket 14: profiling prefill reads and writes the state arena directly (no-op unless MTP
  // ping-pong left the parity odd).
  {
    auto nr = mtp_runner_.normalize_recurrent_state();
    if (!nr.ok()) return nr;
  }

  if (!loaded_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Runner not loaded");
  }
  if (!tokens || T == 0) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Empty token input");
  }
  if (state_.seq_len() + T > state_.max_seq_len()) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds allocated context");
  }

  profile_out = PrefillStageProfile{};
  profile_out.num_tokens = T;
  const uint32_t max_chunk = state_.max_chunk();
  uint32_t offset = 0;
  while (offset < T) {
    const uint32_t chunk = std::min<uint32_t>(max_chunk, T - offset);
    const bool is_last = (offset + chunk == T);
    PrefillStageProfile cp{};
    MtpPromptChunkInfo prompt_info{};
    prompt_info.is_prompt = (T > 1u);
    prompt_info.has_next = !is_last;
    prompt_info.next_token = is_last ? 0u : tokens[offset + chunk];
    auto r = forward_chunk(tokens + offset, chunk, is_last, nullptr, nullptr, 0, &cp, prompt_info);
    if (!r.ok()) return r;
    profile_out.embed_and_hc_init_us += cp.embed_and_hc_init_us;
    profile_out.engram_wait_and_copy_us += cp.engram_wait_and_copy_us;
    profile_out.engram_compute_us += cp.engram_compute_us;
    profile_out.hc_norm_and_gemm_us += cp.hc_norm_and_gemm_us;
    profile_out.deltanet_gemm_us += cp.deltanet_gemm_us;
    profile_out.deltanet_seq_us += cp.deltanet_seq_us;
    profile_out.qsa_gemm_us += cp.qsa_gemm_us;
    profile_out.qsa_seq_us += cp.qsa_seq_us;
    profile_out.qsa_prep_us += cp.qsa_prep_us;
    profile_out.qsa_idx_score_us += cp.qsa_idx_score_us;
    profile_out.qsa_idx_select_us += cp.qsa_idx_select_us;
    profile_out.qsa_attn_us += cp.qsa_attn_us;
    profile_out.moe_gemm_us += cp.moe_gemm_us;
    profile_out.moe_seq_us += cp.moe_seq_us;
    profile_out.lm_head_us += cp.lm_head_us;
    profile_out.gpu_total_us += cp.gpu_total_us;
    profile_out.host_wall_us += cp.host_wall_us;
    offset += chunk;
  }
  if (logits_host_out) {
    *logits_host_out = state_.logits_host();
  }
  return Result<void>::Ok();
}

Result<void> Qwen4Runner::forward_chunk(const uint32_t* tokens,
                                        uint32_t T,
                                        bool compute_logits,
                                        std::vector<float>* logits_out,
                                        parity::ParityDump* dump_out,
                                        int32_t dump_step,
                                        PrefillStageProfile* prof_out,
                                        MtpPromptChunkInfo prompt_info) {
  return forward_layer_group(tokens, T, 0u, weights_.config().num_hidden_layers,
                             /*full_history_override=*/nullptr, compute_logits, logits_out,
                             dump_out, dump_step, prof_out, prompt_info);
}

Result<void> Qwen4Runner::forward_layer_group(const uint32_t* tokens,
                                              uint32_t T,
                                              uint32_t l_begin,
                                              uint32_t l_end,
                                              const uint32_t* full_history_override,
                                              bool compute_logits,
                                              std::vector<float>* logits_out,
                                              parity::ParityDump* dump_out,
                                              int32_t dump_step,
                                              PrefillStageProfile* prof_out,
                                              MtpPromptChunkInfo prompt_info) {
  const auto& cfg = weights_.config();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t pos0 = state_.seq_len();
  if (l_begin >= l_end || l_end > L) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "forward_layer_group: invalid layer range");
  }
  const bool chunk_completes = (l_end >= L);

  // Kernels meant for prompt reading only look at this flag, never at the row count: drafting and draft
  // checks record with contexts of their own, where it stays off.
  struct PromptReadScope {
    xe::XeExecContext& exec;
    ~PromptReadScope() { exec.prompt_read = false; }
  } prompt_read_scope{exec_};
  exec_.prompt_read = prompt_info.is_prompt;

  // V05 (ADR-0010 sections 1 and 2): the chunk's picture rows and 3-axis rope angles. A text-only
  // request takes one empty-span check and then exactly today's path: mode Legacy, no copy, no
  // angle buffer, the legacy kernels with the same arguments.
  // Every earlier call left no GPU reader (it waited for its list, or never executed it and the
  // next call resets it), so rows kept alive for such a list can go now.
  retired_vision_ = vision::VisionInput{};
  vision::ChunkVision chunk_vision;
  const uint32_t kpool_v =
      (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  if (!prefill_.vision.empty()) {
    auto pr = vision::plan_chunk(prefill_.vision, std::span<const uint32_t>(tokens, T), pos0,
                                 prefill_.total, kpool_v);
    if (!pr.ok()) return Result<void>::Err(pr.error(), pr.message());
    chunk_vision = std::move(pr.value());
    vision::RopeState rope;
    rope.set(prefill_.vision.spans);
    state_.set_rope(rope);
    // Sized once for the largest chunk and for every pool block of the context, so the buffers are
    // never reallocated: a growing reallocation would free a buffer an earlier list still reads.
    auto eb = state_.ensure_vision_rope_buffers(std::max(T, state_.max_chunk()),
                                                state_.max_context_rows() / kpool_v + 2u);
    if (!eb.ok()) return eb;
    std::copy(chunk_vision.pos3.begin(), chunk_vision.pos3.end(), state_.vision_pos3());
    vision::write_pool_pos3(rope, chunk_vision.pool_lo, chunk_vision.pool_hi, kpool_v,
                            state_.vision_pool_pos3());
  }
  const bool chunk_mrope = (chunk_vision.mode != vision::ChunkMode::Legacy);
  const uint32_t mrope_sec_h = Qwen4Config::qsa_mrope_section[1];
  const uint32_t mrope_sec_w = Qwen4Config::qsa_mrope_section[2];

  // v1.8 Wave 4: Chunk-local DFlash2 tap capture overlap [dflash2_chunk_g0, dflash2_chunk_g1).
  uint32_t dflash2_chunk_g0 = 0u;
  uint32_t dflash2_chunk_g1 = 0u;
  if (mtp_runner_.dflash2_attached()) {
    if (dflash2_cap_window_active_) {
      dflash2_chunk_g0 = std::max<uint32_t>(pos0, dflash2_cap_window_start_);
      dflash2_chunk_g1 = std::min<uint32_t>(pos0 + T, dflash2_cap_window_end_);
    } else {
      const uint32_t end_p = pos0 + T;
      const uint32_t tail_s = (end_p > kDflash2MaxTapRows) ? (end_p - kDflash2MaxTapRows) : 0u;
      dflash2_chunk_g0 = std::max<uint32_t>(pos0, tail_s);
      dflash2_chunk_g1 = end_p;
    }
    if (dflash2_chunk_g1 > dflash2_chunk_g0 &&
        (dflash2_chunk_g1 - dflash2_chunk_g0) > kDflash2MaxTapRows) {
      dflash2_chunk_g0 = dflash2_chunk_g1 - kDflash2MaxTapRows;
    }
  }
  auto capture_dflash2_tap_rows = [&](uint32_t layer_idx, uint32_t local_row_start, uint32_t rows,
                                      uint32_t global_pos_start) -> Result<void> {
    if (!mtp_runner_.dflash2_attached() || dflash2_chunk_g1 <= dflash2_chunk_g0 || rows == 0u) {
      return Result<void>::Ok();
    }
    uint32_t tap_slot = 0u;
    if (!dflash2_tap_slot_for_attention_layer(layer_idx, &tap_slot)) {
      return Result<void>::Ok();
    }
    const uint32_t g0 = std::max<uint32_t>(global_pos_start, dflash2_chunk_g0);
    const uint32_t g1 = std::min<uint32_t>(global_pos_start + rows, dflash2_chunk_g1);
    if (g1 <= g0) return Result<void>::Ok();
    float* dst_base = mtp_runner_.dflash2_prefill_tap_slot(tap_slot);
    if (dst_base == nullptr) return Result<void>::Ok();
    const uint32_t src_row = local_row_start + (g0 - global_pos_start);
    const uint32_t dst_row = g0 - dflash2_chunk_g0;
    const size_t copy_bytes = static_cast<size_t>(g1 - g0) * D * sizeof(float);
    return xe::dflash2::append_copy(
        exec_, dst_base + static_cast<size_t>(dst_row) * D,
        state_.mixed_dev + static_cast<size_t>(src_row) * D, copy_bytes);
  };

  // Ticket 21 + v2.0 vision drafting: after the chunk's final layer group finished on GPU, fill
  // the MTP layer's own KV for its prompt positions (with image embedding substitution + 3-axis
  // M-RoPE when this chunk belongs to a picture conversation).
  auto fill_mtp_prompt_kv = [&]() {
    if (!mtp_runner_.is_ready()) return;
    const vision::VisionInput* vis_ptr = prefill_.vision.empty() ? nullptr : &prefill_.vision;
    runtime::profile_stage("mtp_prompt_kv");
    auto pk = mtp_runner_.run_prompt_kv_chunk(pos0, tokens, T, prompt_info, vis_ptr);
    if (!pk.ok()) {
      std::fprintf(stderr,
                   "[MTP] WARNING: prompt-KV pass failed (%s); pass disabled, continuing with an "
                   "empty MTP prompt history\n",
                   pk.message().c_str());
    }
  };

  const auto t_wall0 = std::chrono::steady_clock::now();

  if (l_begin == 0u) {
    for (uint32_t t = 0; t < T; ++t) {
      state_.token_ids_host()[t] = tokens[t];
    }
  }

  struct HistoryRollbackGuard {
    std::vector<uint32_t>* hist = nullptr;
    size_t prev_size = 0;
    bool active = false;
    ~HistoryRollbackGuard() {
      if (active && hist && hist->size() > prev_size) {
        hist->resize(prev_size);
      }
    }
  } hist_guard{};

  const uint32_t* hist_ptr = full_history_override;
  if (hist_ptr == nullptr) {
    auto& h = state_.token_history();
    if (h.size() > pos0) h.resize(pos0);
    hist_guard.hist = &h;
    hist_guard.prev_size = h.size();
    hist_guard.active = true;
    for (uint32_t t = 0; t < T; ++t) {
      h.push_back(tokens[t]);
    }
    hist_ptr = h.data();
  }

  const bool use_ple = weights_.ple().present && engram_.is_open();
  const bool group_has_ple = use_ple && (cfg.ple_layer_id >= l_begin && cfg.ple_layer_id < l_end);
  const bool hetero_moe = weights_.has_hetero_moe();
  const bool need_eagle3_taps = (eagle3_trace_sink_ != nullptr) || mtp_runner_.eagle3_loaded();
  const std::array<uint32_t, 3> eagle3_taps =
      mtp_runner_.eagle3_loaded() ? mtp_runner_.eagle3_tap_layers()
                                  : resolve_eagle3_tap_layers(L, nullptr);
  if (l_begin == 0u) {
    eagle3_prefill_tap_valid_ = {false, false, false};
  }
  const bool capture_imatrix =
      (imatrix_capture_ != nullptr) || (hessian_capture_ != nullptr) ||
      (acts_dump_capture_ != nullptr);
  const bool use_prefill_cl =
      (dump_out == nullptr) && !need_eagle3_taps && !hetero_moe && !capture_imatrix;
  const uint32_t engram_cap = std::max<uint32_t>(1u, state_.engram_host_rows());
  const uint32_t first_ple_rows = std::min<uint32_t>(T, engram_cap);
  const bool async_ple_single_cl =
      use_prefill_cl && group_has_ple && (T <= engram_cap) && (cfg.ple_layer_id > l_begin);
  const bool async_ple_stream_cl = use_prefill_cl && group_has_ple && !async_ple_single_cl;

  bool engram_in_flight = false;
  struct EngramWaitGuard {
    runtime::EngramPrefetcher* eng = nullptr;
    bool* in_flight = nullptr;
    ~EngramWaitGuard() {
      if (in_flight && *in_flight && eng) {
        (void)eng->wait_ready();
        *in_flight = false;
      }
    }
  } engram_wait_guard{&engram_, &engram_in_flight};

  if (async_ple_single_cl) {
    auto er = prefill_engram_event_.reset_from_host();
    if (!er.ok()) return er;
    er = engram_.prefetch_async(hist_ptr, pos0, T, state_.engram_emb_host());
    if (!er.ok()) return er;
    engram_in_flight = true;
  } else if (async_ple_stream_cl) {
    auto er = engram_.prefetch_async(hist_ptr, pos0, first_ple_rows, state_.engram_emb_host());
    if (!er.ok()) return er;
    engram_in_flight = true;
    if (T > first_ple_rows) {
      (void)engram_.warm_ahead_async(hist_ptr, pos0 + first_ple_rows, T - first_ple_rows);
    }
  }

  // Helper for parity tensor capture (syncs current command list, reads back tensor, resets CL)
  auto capture_dev = [&](const std::string& name, const float* dev_ptr,
                         std::array<uint64_t, 4> shape) -> Result<void> {
    if (!dump_out) return Result<void>::Ok();
    auto sr = ctx_.submit_and_sync();
    if (!sr.ok()) return sr;
    const uint64_t n = shape[0] * shape[1] * shape[2] * shape[3];
    parity::ParityTensor pt;
    pt.step = dump_step;
    pt.name = name;
    pt.shape = shape;
    pt.data.resize(static_cast<size_t>(n));
    sr = allocator_.download_from_device(pt.data.data(), dev_ptr,
                                         static_cast<size_t>(n) * sizeof(float));
    if (!sr.ok()) return sr;
    dump_out->tensors.push_back(std::move(pt));
    return ctx_.reset_cmd_list();
  };

  auto capture_host = [&](const std::string& name, const float* host_ptr,
                          std::array<uint64_t, 4> shape) {
    if (!dump_out) return;
    const uint64_t n = shape[0] * shape[1] * shape[2] * shape[3];
    parity::ParityTensor pt;
    pt.step = dump_step;
    pt.name = name;
    pt.shape = shape;
    pt.data.assign(host_ptr, host_ptr + n);
    dump_out->tensors.push_back(std::move(pt));
  };

  // v2.1 D01C + v3.0 W1-4: Activation calibration capture (`--dump-imatrix`, `--dump-hessian`,
  // `--dump-acts`). Completely dormant when all three sinks are `nullptr` (zero allocations,
  // zero CL syncs, zero GPU overhead), and skips GPU sync/D2H on layers outside active windows.
  auto capture_imatrix_site = [&](ImatrixSite site, uint32_t layer_idx, const float* dev_ptr,
                                  uint32_t rows, uint32_t cols) -> Result<void> {
    if (!capture_imatrix || rows == 0u || cols == 0u) return Result<void>::Ok();
    const bool want_im = (imatrix_capture_ != nullptr);
    const bool want_hc = (hessian_capture_ != nullptr && hessian_capture_->wants_layer(layer_idx));
    const bool want_ac =
        (acts_dump_capture_ != nullptr && acts_dump_capture_->wants_layer(layer_idx));
    if (!want_im && !want_hc && !want_ac) return Result<void>::Ok();

    auto sr = ctx_.submit_and_sync();
    if (!sr.ok()) return sr;
    constexpr uint32_t kTileRows = 512u;
    const uint32_t max_tile = std::min<uint32_t>(rows, kTileRows);
    const size_t tile_elems = static_cast<size_t>(max_tile) * cols;
    if (imatrix_host_scratch_.size() < tile_elems) {
      imatrix_host_scratch_.resize(tile_elems);
    }
    for (uint32_t r0 = 0u; r0 < rows; r0 += kTileRows) {
      const uint32_t take = std::min<uint32_t>(kTileRows, rows - r0);
      const size_t n_elems = static_cast<size_t>(take) * cols;
      sr = allocator_.download_from_device(imatrix_host_scratch_.data(),
                                           dev_ptr + static_cast<size_t>(r0) * cols,
                                           n_elems * sizeof(float));
      if (!sr.ok()) return sr;
      if (want_im) {
        sr = imatrix_capture_->accumulate(site, layer_idx, imatrix_host_scratch_.data(), take, cols);
        if (!sr.ok()) return sr;
      }
      if (want_hc) {
        sr = hessian_capture_->accumulate_dense(site, layer_idx, imatrix_host_scratch_.data(), take,
                                                cols);
        if (!sr.ok()) return sr;
      }
      if (want_ac) {
        sr = acts_dump_capture_->accumulate_dense(site, layer_idx, imatrix_host_scratch_.data(),
                                                  take, cols);
        if (!sr.ok()) return sr;
      }
    }
    return ctx_.reset_cmd_list();
  };

  auto capture_hc_site = [&](bool is_ffn, uint32_t layer_idx, uint32_t rows) -> Result<void> {
    if (!capture_imatrix || rows == 0u) return Result<void>::Ok();
    const uint32_t lr = cfg.hc_lowrank;
    const bool want_hc =
        (hessian_capture_ != nullptr && hessian_capture_->wants_layer(layer_idx) && lr > 0u);
    const bool want_ac =
        (acts_dump_capture_ != nullptr && acts_dump_capture_->wants_layer(layer_idx));
    if (!want_hc && !want_ac) return Result<void>::Ok();

    auto sr = ctx_.submit_and_sync();
    if (!sr.ok()) return sr;
    constexpr uint32_t kTileRows = 512u;
    const uint32_t max_tile = std::min<uint32_t>(rows, kTileRows);
    if (lr > 0u && imatrix_host_scratch_.size() < static_cast<size_t>(max_tile) * lr) {
      imatrix_host_scratch_.resize(static_cast<size_t>(max_tile) * lr);
    }
    if (want_ac && calib_aux_host_scratch_.size() < static_cast<size_t>(max_tile) * FLAT) {
      calib_aux_host_scratch_.resize(static_cast<size_t>(max_tile) * FLAT);
    }
    for (uint32_t r0 = 0u; r0 < rows; r0 += kTileRows) {
      const uint32_t take = std::min<uint32_t>(kTileRows, rows - r0);
      if (lr > 0u) {
        sr = allocator_.download_from_device(
            imatrix_host_scratch_.data(), state_.lo_dev + static_cast<size_t>(r0) * lr,
            static_cast<size_t>(take) * lr * sizeof(float));
        if (!sr.ok()) return sr;
      }
      if (want_hc) {
        sr = hessian_capture_->accumulate_hc_up(is_ffn, layer_idx, imatrix_host_scratch_.data(),
                                                take, lr);
        if (!sr.ok()) return sr;
      }
      if (want_ac) {
        sr = allocator_.download_from_device(
            calib_aux_host_scratch_.data(), state_.x_norm_dev + static_cast<size_t>(r0) * FLAT,
            static_cast<size_t>(take) * FLAT * sizeof(float));
        if (!sr.ok()) return sr;
        sr = acts_dump_capture_->accumulate_hc(
            is_ffn, layer_idx, calib_aux_host_scratch_.data(), FLAT,
            lr > 0u ? imatrix_host_scratch_.data() : nullptr, lr, take);
        if (!sr.ok()) return sr;
      }
    }
    return ctx_.reset_cmd_list();
  };

  auto capture_routed_moe_site = [&](uint32_t layer_idx, uint32_t rows) -> Result<void> {
    if (!capture_imatrix || rows == 0u) return Result<void>::Ok();
    const uint32_t top_k = cfg.num_experts_per_tok;
    if (top_k == 0u || cfg.num_experts == 0u) return Result<void>::Ok();
    const bool want_hc = (hessian_capture_ != nullptr && hessian_capture_->wants_layer(layer_idx));
    const bool want_ac =
        (acts_dump_capture_ != nullptr && acts_dump_capture_->wants_layer(layer_idx));
    if (!want_hc && !want_ac) return Result<void>::Ok();

    auto sr = ctx_.submit_and_sync();
    if (!sr.ok()) return sr;
    constexpr uint32_t kTileRows = 512u;
    const uint32_t max_tile = std::min<uint32_t>(rows, kTileRows);
    if (imatrix_host_scratch_.size() < static_cast<size_t>(max_tile) * D) {
      imatrix_host_scratch_.resize(static_cast<size_t>(max_tile) * D);
    }
    if (calib_eids_host_scratch_.size() < static_cast<size_t>(max_tile) * top_k) {
      calib_eids_host_scratch_.resize(static_cast<size_t>(max_tile) * top_k);
    }
    for (uint32_t r0 = 0u; r0 < rows; r0 += kTileRows) {
      const uint32_t take = std::min<uint32_t>(kTileRows, rows - r0);
      sr = allocator_.download_from_device(
          imatrix_host_scratch_.data(), state_.mixed_dev + static_cast<size_t>(r0) * D,
          static_cast<size_t>(take) * D * sizeof(float));
      if (!sr.ok()) return sr;
      sr = allocator_.download_from_device(
          calib_eids_host_scratch_.data(),
          state_.moe_expert_ids_dev + static_cast<size_t>(r0) * top_k,
          static_cast<size_t>(take) * top_k * sizeof(uint32_t));
      if (!sr.ok()) return sr;
      if (want_hc) {
        sr = hessian_capture_->accumulate_routed_moe(
            layer_idx, imatrix_host_scratch_.data(), calib_eids_host_scratch_.data(), take, D,
            top_k);
        if (!sr.ok()) return sr;
      }
      if (want_ac) {
        sr = acts_dump_capture_->accumulate_routed_expert0(
            layer_idx, imatrix_host_scratch_.data(), calib_eids_host_scratch_.data(), take, D,
            top_k);
        if (!sr.ok()) return sr;
      }
    }
    return ctx_.reset_cmd_list();
  };

  runtime::GpuTimestampProfiler profiler;
  std::vector<uint32_t> ts_slots;
  uint32_t ts_cursor = 0;
  if (prof_out != nullptr && use_prefill_cl) {
    const uint32_t ts_cap = (moe_superchunk_ > 512u && T > 512u) ? 4096u : 1024u;
    auto pr = profiler.init(&ctx_, &allocator_, ts_cap);
    if (!pr.ok()) return pr;
    ts_slots.reserve(ts_cap);
  }

  auto mark_ts = [&]() -> Result<void> {
    if (!prof_out || !use_prefill_cl) return Result<void>::Ok();
    if (ts_cursor >= profiler.max_slots()) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Prefill timestamp slot overflow");
    }
    auto tr = prefill_cl_.append_write_global_timestamp(profiler.slot_ptr(ts_cursor));
    if (!tr.ok()) return tr;
    ts_slots.push_back(ts_cursor++);
    return Result<void>::Ok();
  };

  Result<void> r = Result<void>::Ok();
  if (use_prefill_cl) {
    if (!prefill_cl_.is_initialized()) {
      r = prefill_cl_.init(&ctx_, /*request_mutable=*/false);
      if (!r.ok()) return r;
    }
    r = prefill_cl_.reset();
    if (!r.ok()) return r;
    exec_.cmd_list = prefill_cl_.raw_cmd_list();
    exec_.auto_barrier = true;

    r = mark_ts();
    if (!r.ok()) return r;

    if (l_begin == 0u) {
      r = prefill_cl_.append_memcpy(state_.token_ids_dev, state_.token_ids_host(),
                                    static_cast<size_t>(T) * sizeof(uint32_t));
      if (!r.ok()) return r;
      r = prefill_cl_.append_barrier();
      if (!r.ok()) return r;
    }
  } else {
    exec_.cmd_list = ctx_.primary_cmd_list();
    exec_.auto_barrier = true;
    if (l_begin == 0u) {
      r = allocator_.upload_to_device(state_.token_ids_dev, state_.token_ids_host(),
                                      static_cast<size_t>(T) * sizeof(uint32_t));
      if (!r.ok()) return r;
    }
    r = ctx_.reset_cmd_list();
    if (!r.ok()) return r;
  }

  // 1. Token embedding lookup + 4-stream Hyper-Connection init (first layer group only)
  if (l_begin == 0u) {
    runtime::profile_stage("embed");
    r = xe::gemv::embed_lookup_f32(exec_, weights_.tok_embd(), state_.token_ids_dev, T,
                                   state_.tok_emb_dev);
    if (!r.ok()) return r;
    if (dump_out) {
      r = capture_dev("model.input_embed", state_.tok_emb_dev, {D, T, 1, 1});
      if (!r.ok()) return r;
    }
    if (eagle3_trace_sink_ != nullptr) {
      auto sr = ctx_.submit_and_sync();
      if (!sr.ok()) return sr;
      eagle3_emb_scratch_.resize(static_cast<size_t>(T) * D);
      sr = allocator_.download_from_device(eagle3_emb_scratch_.data(), state_.tok_emb_dev,
                                           static_cast<size_t>(T) * D * sizeof(float));
      if (!sr.ok()) return sr;
      sr = ctx_.reset_cmd_list();
      if (!sr.ok()) return sr;
      eagle3_trace_sink_->tokens.insert(eagle3_trace_sink_->tokens.end(), tokens, tokens + T);
      const size_t base = eagle3_trace_sink_->emb_f16.size();
      eagle3_trace_sink_->emb_f16.resize(base + static_cast<size_t>(T) * D);
      for (size_t i = 0u; i < static_cast<size_t>(T) * D; ++i) {
        eagle3_trace_sink_->emb_f16[base + i] = eagle3_f32_to_f16(eagle3_emb_scratch_[i]);
      }
    }

    // V05 (ADR-0010 section 1.1): the picture rows replace the placeholder embeddings here, after
    // the lookup and before hc_init copies tok_emb into the Hyper-Connection streams.
    if (!chunk_vision.copies.empty()) {
      if (!use_prefill_cl) {
        // Immediate uploads would race the lookup still recorded in the primary list.
        r = ctx_.submit_and_sync();
        if (!r.ok()) return r;
      }
      for (const vision::RowCopy& c : chunk_vision.copies) {
        const float* src = vision::copy_source(prefill_.vision, c);
        if (src == nullptr) {
          return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "vision rows missing");
        }
        float* dst = state_.tok_emb_dev + static_cast<size_t>(c.dst_row) * D;
        const size_t bytes = static_cast<size_t>(c.rows) * D * sizeof(float);
        r = use_prefill_cl ? prefill_cl_.append_memcpy(dst, src, bytes)
                           : allocator_.upload_to_device(dst, src, bytes);
        if (!r.ok()) return r;
      }
      if (use_prefill_cl) {
        r = prefill_cl_.append_barrier();
      } else {
        r = ctx_.reset_cmd_list();
      }
      if (!r.ok()) return r;
    }

    r = xe::seq::hc_init(exec_, state_.tok_emb_dev, state_.res_hc_dev, T, HC, D);
    if (!r.ok()) return r;
    if (dump_out) {
      r = capture_dev("hc_init", state_.res_hc_dev, {D, HC, T, 1});
      if (!r.ok()) return r;
    }
    r = mark_ts();  // end embed+hc_init
    if (!r.ok()) return r;
  }

  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint32_t qsa_qdim = cfg.qsa_num_attention_heads * cfg.qsa_head_dim;
  const uint32_t qsa_kvdim = cfg.qsa_num_kv_heads * cfg.qsa_head_dim;
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t D_pad = (D + 127u) & ~127u;
  constexpr uint32_t kMicroChunk = 512u;

  auto try_shared_a_i8_bus = [&](const xe::QuantMatrixView* ws, float* const* cs, uint32_t n_mats,
                                 uint32_t rows, bool use_w4a16_path, bool trunk_rotated,
                                 bool& ran) -> Result<void> {
    ran = false;
    if (use_w4a16_path || dump_out != nullptr || n_mats == 0u) return Result<void>::Ok();
    const bool explicit_shared = prefill_shared_i8_ && rows > 1u;
    const bool prompt_shared =
        exec_.prompt_read && xe::gemm::prefill_dense_slm_a_enabled() && rows >= 32u;
    if (!explicit_shared && !prompt_shared) return Result<void>::Ok();

    bool any_w4 = false, all_w4 = true, any_w4_zp = false;
    uint32_t w4_zp_gs = 0u;
    for (uint32_t i = 0u; i < n_mats; ++i) {
      const bool is_w4 = (ws[i].dtype == ArcjetDType::W4_XE);
      any_w4 = any_w4 || is_w4;
      all_w4 = all_w4 && is_w4;
      if (is_w4 && xe::quant_w4_any_zp(ws[i])) {
        any_w4_zp = true;
        if (w4_zp_gs == 0u) w4_zp_gs = (ws[i].group_size != 0u) ? ws[i].group_size : 32u;
      }
    }
    const bool fwht_conflict = !trunk_rotated && weights_.has_hadamard_w4() && any_w4 && !all_w4;
    if (fwht_conflict) return Result<void>::Ok();
    const uint32_t a_gs =
        (any_w4_zp && xe::gemm::prefill_i8_group_enabled()) ? w4_zp_gs : 0u;
    if (!explicit_shared && a_gs != 0u) return Result<void>::Ok();
    const bool use_fwht = !trunk_rotated && weights_.has_hadamard_w4() && all_w4;
    if (!xe::gemm::matmul_shared_a_i8_supported(ws, n_mats, use_fwht, a_gs)) {
      return Result<void>::Ok();
    }
    auto sr = xe::gemm::matmul_shared_a_i8_f32(exec_, state_.mixed_dev, ws, cs, n_mats, rows,
                                               use_fwht, a_gs);
    if (!sr.ok()) return sr;
    ran = true;
    return Result<void>::Ok();
  };
  const bool use_superchunk = (moe_superchunk_ > kMicroChunk) && (T > kMicroChunk) &&
                              (dump_out == nullptr) && !capture_imatrix;

  // Helper: execute one layer's DeltaNet or QSA attention sub-block for `(m_pos0, m_T)` reading
  // `state_.mixed_dev[0..m_T)` and writing `state_.y_sub_dev[0..m_T)`.
  auto run_attn_subblock = [&](uint32_t l, const auto& lw, uint32_t m_pos0, uint32_t m_T,
                               bool emit_ts) -> Result<void> {
    auto maybe_ts = [&]() -> Result<void> {
      return emit_ts ? mark_ts() : Result<void>::Ok();
    };
    if (capture_imatrix) {
      auto ir = capture_imatrix_site(ImatrixSite::kAttnIn, l, state_.mixed_dev, m_T, D);
      if (!ir.ok()) return ir;
    }

    runtime::profile_stage(lw.is_qsa ? "qsa_proj" : "dn_proj");
    // Site (c1): optional shared FWHT_2048 on attention trunk `state_.mixed_dev`
    // (co-rotated across qkv/z + ssm_beta_alpha on DeltaNet, or q/k/v/idx_q/idx_k on QSA).
    TensorRotationMeta attn_trunk_rot{};
    if (!lw.is_qsa) {
      const auto& dn = lw.deltanet;
      attn_trunk_rot = dn.fused_qkvz ? dn.w_qkvz.rotation : dn.w_qkv.rotation;
      const TensorRotationMeta ba_rot =
          dn.fused_ba ? dn.w_beta_alpha.rotation : dn.w_beta.rotation;
      if ((!dn.fused_qkvz && dn.w_z.rotation != attn_trunk_rot) || ba_rot != attn_trunk_rot ||
          (!dn.fused_ba && dn.w_alpha.rotation != attn_trunk_rot)) {
        return Result<void>::Err(
            ErrorCode::INVALID_ARGUMENT,
            "Site (c1): DeltaNet attention consumers have mismatched rotation metadata (Trap 4)");
      }
    } else {
      const auto& q = lw.qsa;
      attn_trunk_rot = q.wq.rotation;
      if (q.wk.rotation != attn_trunk_rot || q.wv.rotation != attn_trunk_rot ||
          q.idx_q_proj.rotation != attn_trunk_rot || q.idx_k_proj.rotation != attn_trunk_rot) {
        return Result<void>::Err(
            ErrorCode::INVALID_ARGUMENT,
            "Site (c1): QSA attention consumers have mismatched rotation metadata");
      }
    }
    if (attn_trunk_rot.enabled()) {
      auto fr = xe::seq::fwht_transform_f32(exec_, state_.mixed_dev, state_.mixed_dev, m_T, D,
                                            attn_trunk_rot);
      if (!fr.ok()) return fr;
    }

    const bool use_w4a16 =
        prefill_w4a16_ && (m_T > 1u) && (state_.mixed_f16_dev != nullptr) && (dump_out == nullptr);
    if (use_w4a16) {
      auto pr = xe::gemm::prep_a_f16(exec_, state_.mixed_dev, state_.mixed_f16_dev, m_T, D, D_pad);
      if (!pr.ok()) return pr;
    }

    if (!lw.is_qsa) {
      const auto& dn = lw.deltanet;
      auto& dns = state_.deltanet_states()[l];
      uint32_t qkv_stride = dn_cch;
      const float* z_ptr = state_.dn_qkvz_dev;
      uint32_t z_off = dn_cch;
      uint32_t z_stride = dn_cch + dn_vdim;

      uint32_t ba_stride = 2u * cfg.deltanet_num_v_heads;
      uint32_t beta_off = 0;
      uint32_t alpha_off = cfg.deltanet_num_v_heads;
      bool dn_shared_ran = false;
      if (dn.fused_ba) {
        if (dn.fused_qkvz) {
          const xe::QuantMatrixView ws[2] = {dn.w_qkvz, dn.w_beta_alpha};
          float* const cs[2] = {state_.dn_qkvz_dev, state_.dn_ba_dev};
          auto ar = try_shared_a_i8_bus(ws, cs, 2u, m_T, use_w4a16, attn_trunk_rot.enabled(),
                                        dn_shared_ran);
          if (!ar.ok()) return ar;
          if (dn_shared_ran) qkv_stride = dn_cch + dn_vdim;
        } else {
          float* z_dst = state_.dn_qkvz_dev + static_cast<size_t>(m_T) * dn_cch;
          const xe::QuantMatrixView ws[3] = {dn.w_qkv, dn.w_z, dn.w_beta_alpha};
          float* const cs[3] = {state_.dn_qkvz_dev, z_dst, state_.dn_ba_dev};
          auto ar = try_shared_a_i8_bus(ws, cs, 3u, m_T, use_w4a16, attn_trunk_rot.enabled(),
                                        dn_shared_ran);
          if (!ar.ok()) return ar;
          if (dn_shared_ran) {
            qkv_stride = dn_cch;
            z_ptr = z_dst;
            z_off = 0;
            z_stride = dn_vdim;
          }
        }
      }
      if (!dn_shared_ran) {
        if (dn.fused_qkvz) {
          auto ar = linear_op_f16_or_f32(exec_, dn.w_qkvz, state_.mixed_dev, state_.mixed_f16_dev,
                                         state_.dn_qkvz_dev, m_T, D_pad, use_w4a16);
          if (!ar.ok()) return ar;
          qkv_stride = dn_cch + dn_vdim;
        } else {
          auto ar = linear_op_f16_or_f32(exec_, dn.w_qkv, state_.mixed_dev, state_.mixed_f16_dev,
                                         state_.dn_qkvz_dev, m_T, D_pad, use_w4a16);
          if (!ar.ok()) return ar;
          float* z_dst = state_.dn_qkvz_dev + static_cast<size_t>(m_T) * dn_cch;
          ar = linear_op_f16_or_f32(exec_, dn.w_z, state_.mixed_dev, state_.mixed_f16_dev, z_dst,
                                    m_T, D_pad, use_w4a16);
          if (!ar.ok()) return ar;
          qkv_stride = dn_cch;
          z_ptr = z_dst;
          z_off = 0;
          z_stride = dn_vdim;
        }

        if (dump_out && l == 0 && dn.fused_qkvz) {
          auto cr =
              capture_dev("linear_attn_qkvz-0", state_.dn_qkvz_dev, {dn_cch + dn_vdim, m_T, 1, 1});
          if (!cr.ok()) return cr;
        }

        if (dn.fused_ba) {
          auto ar = linear_op_f16_or_f32(exec_, dn.w_beta_alpha, state_.mixed_dev,
                                         state_.mixed_f16_dev, state_.dn_ba_dev, m_T, D_pad,
                                         use_w4a16);
          if (!ar.ok()) return ar;
        } else {
          auto ar = linear_op_f16_or_f32(exec_, dn.w_beta, state_.mixed_dev, state_.mixed_f16_dev,
                                         state_.dn_beta_dev, m_T, D_pad, use_w4a16);
          if (!ar.ok()) return ar;
          ar = linear_op_f16_or_f32(exec_, dn.w_alpha, state_.mixed_dev, state_.mixed_f16_dev,
                                    state_.dn_gd_dev, m_T, D_pad, use_w4a16);
          if (!ar.ok()) return ar;
          return Result<void>::Err(ErrorCode::UNSUPPORTED, "split ssm_beta/ssm_alpha not wired");
        }
      }

      runtime::profile_stage("dn_seq");
      auto tr = maybe_ts();  // end dn_in_proj / start dn_seq
      if (!tr.ok()) return tr;

      const bool dn_bf16_layer = state_.deltanet_state_bf16() && dns.ssm_state_bf16 != nullptr;
      const uint32_t ssm_elems =
          cfg.deltanet_num_v_heads * cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim;
      float* active_ssm_f32 = dn_bf16_layer ? state_.dn_ssm_f32_scratch_dev : dns.ssm_state;
      if (dn_bf16_layer && (m_T > 1u || dump_out != nullptr)) {
        auto cr = xe::seq::deltanet_bf16_convert_to_f32(exec_, dns.ssm_state_bf16, active_ssm_f32,
                                                        ssm_elems);
        if (!cr.ok()) return cr;
      }

      if (deltanet_fused_prefill_ && dump_out == nullptr && m_T > 1u) {
        xe::seq::DeltaNetPrefillArgs dna{};
        dna.qkv_dev = state_.dn_qkvz_dev;
        dna.qkv_stride = qkv_stride;
        dna.w_conv_dev = dn.w_conv;
        dna.conv_state_dev = dns.conv_state;
        dna.conv_pos = dns.conv_pos;
        dna.beta_alpha_dev = state_.dn_ba_dev;
        dna.beta_offset = beta_off;
        dna.alpha_offset = alpha_off;
        dna.ba_stride = ba_stride;
        dna.dt_bias_dev = dn.dt_bias;
        dna.ssm_a_dev = dn.ssm_a;
        dna.ssm_state_dev = active_ssm_f32;
        dna.ssm_norm_dev = dn.ssm_norm;
        dna.z_dev = z_ptr;
        dna.z_offset = z_off;
        dna.z_stride = z_stride;
        dna.out_dev = state_.dn_onorm_dev;
        dna.g_d_scratch_dev = state_.dn_gd_dev;
        dna.beta_scratch_dev = state_.dn_beta_dev;
        dna.q_scratch_dev = state_.dn_q_dev;
        dna.k_scratch_dev = state_.dn_k_dev;
        dna.v_scratch_dev = state_.dn_v_dev;
        dna.conv_silu_scratch_dev = state_.dn_conv_silu_dev;
        dna.o_scratch_dev = state_.dn_o_dev;
        dna.T = m_T;
        dna.num_k_heads = cfg.deltanet_num_k_heads;
        dna.head_k_dim = cfg.deltanet_head_k_dim;
        dna.num_v_heads = cfg.deltanet_num_v_heads;
        dna.head_v_dim = cfg.deltanet_head_v_dim;
        dna.kernel_size = 4u;
        dna.eps = cfg.rms_norm_eps;
        dna.use_sigmoid_gate = deltanet_sigmoid_gate_;
        dna.ssm_norm_untied = dn.ssm_norm_untied;
        auto fr = xe::seq::deltanet_prefill_fused(exec_, dna);
        if (!fr.ok()) return fr;
        dns.conv_pos = (dns.conv_pos + m_T) % 3u;
        if (dn_bf16_layer) {
          fr = xe::seq::deltanet_bf16_convert_from_f32(exec_, active_ssm_f32, dns.ssm_state_bf16,
                                                       ssm_elems);
          if (!fr.ok()) return fr;
        }
      } else {
        auto fr = xe::seq::deltanet_prep_gates(
            exec_, state_.dn_ba_dev, dn.dt_bias, dn.ssm_a, state_.dn_gd_dev, state_.dn_beta_dev,
            (dump_out && l == 0) ? state_.dn_softplus_dev : nullptr, m_T, cfg.deltanet_num_v_heads,
            beta_off, alpha_off, ba_stride);
        if (!fr.ok()) return fr;

        fr = xe::seq::causal_conv1d_silu(exec_, state_.dn_qkvz_dev, qkv_stride, dn.w_conv,
                                         (dump_out && l == 0) ? state_.dn_conv_raw_dev : nullptr,
                                         state_.dn_conv_silu_dev, dns.conv_state, dns.conv_pos, m_T,
                                         dn_cch, 4u);
        if (!fr.ok()) return fr;
        dns.conv_pos = (dns.conv_pos + m_T) % 3u;

        if (dump_out && l == 0) {
          fr = capture_dev("conv_output_raw-0", state_.dn_conv_raw_dev, {dn_cch, m_T, 1, 1});
          if (!fr.ok()) return fr;
          fr = capture_dev("conv_output_silu-0", state_.dn_conv_silu_dev, {dn_cch, m_T, 1, 1});
          if (!fr.ok()) return fr;
        }

        fr = xe::seq::deltanet_split_l2_norm(exec_, state_.dn_conv_silu_dev, state_.dn_q_dev,
                                             state_.dn_k_dev, state_.dn_v_dev, m_T,
                                             cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
                                             cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim,
                                             cfg.rms_norm_eps);
        if (!fr.ok()) return fr;

        if (dump_out && l == 0) {
          fr = capture_dev("q_conv_predelta-0", state_.dn_q_dev,
                           {cfg.deltanet_head_k_dim, cfg.deltanet_num_k_heads, m_T, 1});
          if (!fr.ok()) return fr;
          fr = capture_dev("k_conv_predelta-0", state_.dn_k_dev,
                           {cfg.deltanet_head_k_dim, cfg.deltanet_num_k_heads, m_T, 1});
          if (!fr.ok()) return fr;
          fr = capture_dev("v_conv_predelta-0", state_.dn_v_dev,
                           {cfg.deltanet_head_v_dim, cfg.deltanet_num_v_heads, m_T, 1});
          if (!fr.ok()) return fr;
          fr = capture_dev("a_softplus-0", state_.dn_softplus_dev,
                           {cfg.deltanet_num_v_heads, m_T, 1, 1});
          if (!fr.ok()) return fr;
          fr = capture_dev("gate-0", state_.dn_gd_dev, {cfg.deltanet_num_v_heads, m_T, 1, 1});
          if (!fr.ok()) return fr;
          fr = capture_dev("beta_sigmoid-0", state_.dn_beta_dev,
                           {1, cfg.deltanet_num_v_heads, m_T, 1});
          if (!fr.ok()) return fr;
        }

        if (dn_bf16_layer && m_T == 1u && dump_out == nullptr) {
          fr = xe::seq::deltanet_bf16_decode(exec_, state_.dn_q_dev, state_.dn_k_dev,
                                             state_.dn_v_dev, state_.dn_gd_dev, state_.dn_beta_dev,
                                             dns.ssm_state_bf16, state_.dn_o_dev,
                                             cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
                                             cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim);
        } else {
          fr = xe::seq::deltanet_recurrent(exec_, state_.dn_q_dev, state_.dn_k_dev, state_.dn_v_dev,
                                           state_.dn_gd_dev, state_.dn_beta_dev, active_ssm_f32,
                                           state_.dn_o_dev, m_T, cfg.deltanet_num_k_heads,
                                           cfg.deltanet_head_k_dim, cfg.deltanet_num_v_heads,
                                           cfg.deltanet_head_v_dim);
          if (fr.ok() && dn_bf16_layer) {
            fr = xe::seq::deltanet_bf16_convert_from_f32(exec_, active_ssm_f32, dns.ssm_state_bf16,
                                                         ssm_elems);
          }
        }
        if (!fr.ok()) return fr;

        fr = xe::seq::deltanet_norm_gated(exec_, state_.dn_o_dev, dn.ssm_norm, z_ptr, z_off,
                                          z_stride, state_.dn_onorm_dev, m_T,
                                          cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim,
                                          cfg.rms_norm_eps, deltanet_sigmoid_gate_,
                                          dn.ssm_norm_untied);
        if (!fr.ok()) return fr;
        if (dump_out && l == 0) {
          fr = capture_dev("final_output-0", state_.dn_onorm_dev, {dn_vdim, m_T, 1, 1});
          if (!fr.ok()) return fr;
        }
      }

      runtime::profile_stage("dn_proj");
      tr = maybe_ts();  // end dn_seq / start dn_out_proj
      if (!tr.ok()) return tr;

      if (capture_imatrix) {
        auto ir = capture_imatrix_site(ImatrixSite::kDnSsmOutIn, l, state_.dn_onorm_dev, m_T,
                                       dn_vdim);
        if (!ir.ok()) return ir;
      }

      // Site (a): optional online FWHT_4096 on DeltaNet ssm_out input (D_4096 folded into untied ssm_norm).
      if (dn.w_out.rotation.enabled()) {
        auto fr = xe::seq::fwht_transform_f32(exec_, state_.dn_onorm_dev, state_.dn_onorm_dev, m_T,
                                              dn_vdim, dn.w_out.rotation);
        if (!fr.ok()) return fr;
      }

      auto orr = linear_op(exec_, dn.w_out, state_.dn_onorm_dev, state_.y_sub_dev, m_T);
      if (!orr.ok()) return orr;
      if (dump_out && l == 0) {
        orr = capture_dev("linear_attn_out-0", state_.y_sub_dev, {D, m_T, 1, 1});
        if (!orr.ok()) return orr;
      }
      return maybe_ts();  // end dn_out_proj
    }

    // QSA attention layer
    const auto& q = lw.qsa;
    auto& qs = state_.qsa_states()[l];
    const uint32_t idx_nh = weights_.indexer_n_heads();
    const uint32_t idx_hd = weights_.indexer_head_dim();

    bool qsa_shared_ran = false;
    {
      const xe::QuantMatrixView ws[5] = {q.wq, q.wk, q.wv, q.idx_q_proj, q.idx_k_proj};
      float* const cs[5] = {state_.qsa_qg_raw_dev, state_.qsa_k_raw_dev, state_.qsa_v_raw_dev,
                            state_.qsa_idx_q_raw_dev, state_.qsa_idx_k_raw_dev};
      auto ar = try_shared_a_i8_bus(ws, cs, 5u, m_T, use_w4a16, attn_trunk_rot.enabled(),
                                    qsa_shared_ran);
      if (!ar.ok()) return ar;
    }
    if (!qsa_shared_ran) {
      auto ar = linear_op_f16_or_f32(exec_, q.wq, state_.mixed_dev, state_.mixed_f16_dev,
                                     state_.qsa_qg_raw_dev, m_T, D_pad, use_w4a16);
      if (!ar.ok()) return ar;
      ar = linear_op_f16_or_f32(exec_, q.wk, state_.mixed_dev, state_.mixed_f16_dev,
                                state_.qsa_k_raw_dev, m_T, D_pad, use_w4a16);
      if (!ar.ok()) return ar;
      ar = linear_op_f16_or_f32(exec_, q.wv, state_.mixed_dev, state_.mixed_f16_dev,
                                state_.qsa_v_raw_dev, m_T, D_pad, use_w4a16);
      if (!ar.ok()) return ar;
      ar = linear_op_f16_or_f32(exec_, q.idx_q_proj, state_.mixed_dev, state_.mixed_f16_dev,
                                state_.qsa_idx_q_raw_dev, m_T, D_pad, use_w4a16);
      if (!ar.ok()) return ar;
      ar = linear_op_f16_or_f32(exec_, q.idx_k_proj, state_.mixed_dev, state_.mixed_f16_dev,
                                state_.qsa_idx_k_raw_dev, m_T, D_pad, use_w4a16);
      if (!ar.ok()) return ar;
    }
    Result<void> ar = Result<void>::Ok();

    const bool dump_qsa = (dump_out != nullptr && l == 3u);
    if (dump_qsa) {
      ar = capture_dev("Qcur_full-3", state_.qsa_qg_raw_dev, {2u * qsa_qdim, m_T, 1, 1});
      if (!ar.ok()) return ar;
      ar = capture_dev("Kcur-3", state_.qsa_k_raw_dev, {qsa_kvdim, m_T, 1, 1});
      if (!ar.ok()) return ar;
      ar = capture_dev("Vcur-3", state_.qsa_v_raw_dev, {qsa_kvdim, m_T, 1, 1});
      if (!ar.ok()) return ar;
      ar = capture_dev("indexer_k_raw-3", state_.qsa_idx_k_raw_dev, {idx_hd, m_T, 1, 1});
      if (!ar.ok()) return ar;
    }

    runtime::profile_stage("qsa_prep");
    auto tr = maybe_ts();  // end qsa_in_proj / start qsa_seq
    if (!tr.ok()) return tr;

    if (chunk_mrope) {
      // V05: at least one row's angle is not `pos0 + row`. The KV row stays the logical index;
      // only the angle comes from the host-written buffer (indexed by the slice's first row).
      if (state_.kv_quant_mode() != KvQuantMode::Q8G32 || kv_smooth_fwht_) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED,
                                 "vision: 3-axis angles need Q8G32 KV without FWHT");
      }
      const uint32_t* pos3 = state_.vision_pos3() + 3u * (m_pos0 - pos0);
      ar = xe::seq::qsa_prepare_qkv_q8g32_mrope(
          exec_, state_.qsa_qg_raw_dev, state_.qsa_k_raw_dev, state_.qsa_v_raw_dev, q.q_norm,
          q.k_norm, state_.qsa_q_dev, state_.qsa_gate_dev,
          reinterpret_cast<uint8_t*>(qs.k_cache), reinterpret_cast<uint8_t*>(qs.v_cache),
          dump_qsa ? state_.qsa_q_normed_dev : nullptr,
          dump_qsa ? state_.qsa_k_normed_dev : nullptr, m_pos0, m_T, cfg.qsa_num_attention_heads,
          cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
          cfg.rms_norm_eps, pos3, mrope_sec_h, mrope_sec_w);
      if (!ar.ok()) return ar;
      ar = xe::seq::qsa_indexer_update_mrope(
          exec_, state_.qsa_idx_q_raw_dev, state_.qsa_idx_k_raw_dev, q.idx_q_norm, q.idx_k_norm,
          state_.qsa_idx_q_dev, qs.idx_k_raw, qs.idx_k_pool, m_pos0, m_T, idx_nh, idx_hd,
          cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps, pos3,
          state_.vision_pool_pos3(), mrope_sec_h, mrope_sec_w);
      if (!ar.ok()) return ar;
    } else if (state_.kv_quant_mode() == KvQuantMode::NvFp4) {
      ar = xe::seq::qsa_prepare_qkv_nvfp4(
          exec_, state_.qsa_qg_raw_dev, state_.qsa_k_raw_dev, state_.qsa_v_raw_dev, q.q_norm,
          q.k_norm, state_.qsa_q_dev, state_.qsa_gate_dev,
          reinterpret_cast<uint8_t*>(qs.k_cache), reinterpret_cast<uint8_t*>(qs.v_cache), m_pos0,
          m_T, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim,
          cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps);
    } else if (state_.kv_quant_mode() == KvQuantMode::Q8G32) {
      if (kv_smooth_fwht_) {
        ar = xe::seq::qsa_prepare_qkv_q8g32_paged(
            exec_, state_.qsa_qg_raw_dev, state_.qsa_k_raw_dev, state_.qsa_v_raw_dev, q.q_norm,
            q.k_norm, state_.qsa_q_dev, state_.qsa_gate_dev,
            reinterpret_cast<uint8_t*>(qs.k_cache), reinterpret_cast<uint8_t*>(qs.v_cache),
            dump_qsa ? state_.qsa_q_normed_dev : nullptr,
            dump_qsa ? state_.qsa_k_normed_dev : nullptr, m_pos0, m_T, cfg.qsa_num_attention_heads,
            cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
            cfg.rms_norm_eps, xe::seq::PagedKvDesc{}, /*use_fwht=*/true);
      } else {
        ar = xe::seq::qsa_prepare_qkv_q8g32(
            exec_, state_.qsa_qg_raw_dev, state_.qsa_k_raw_dev, state_.qsa_v_raw_dev, q.q_norm,
            q.k_norm, state_.qsa_q_dev, state_.qsa_gate_dev,
            reinterpret_cast<uint8_t*>(qs.k_cache), reinterpret_cast<uint8_t*>(qs.v_cache),
            dump_qsa ? state_.qsa_q_normed_dev : nullptr,
            dump_qsa ? state_.qsa_k_normed_dev : nullptr, m_pos0, m_T, cfg.qsa_num_attention_heads,
            cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
            cfg.rms_norm_eps);
      }
    } else {
      ar = xe::seq::qsa_prepare_qkv(exec_, state_.qsa_qg_raw_dev, state_.qsa_k_raw_dev,
                                    state_.qsa_v_raw_dev, q.q_norm, q.k_norm, state_.qsa_q_dev,
                                    state_.qsa_gate_dev, qs.k_cache, qs.v_cache,
                                    dump_qsa ? state_.qsa_q_normed_dev : nullptr,
                                    dump_qsa ? state_.qsa_k_normed_dev : nullptr, m_pos0, m_T,
                                    cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
                                    cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
                                    cfg.rms_norm_eps);
    }
    if (!ar.ok()) return ar;

    if (!chunk_mrope) {
      ar = xe::seq::qsa_indexer_update(exec_, state_.qsa_idx_q_raw_dev, state_.qsa_idx_k_raw_dev,
                                       q.idx_q_norm, q.idx_k_norm, state_.qsa_idx_q_dev,
                                       qs.idx_k_raw, qs.idx_k_pool, m_pos0, m_T, idx_nh, idx_hd,
                                       cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool,
                                       cfg.rms_norm_eps);
      if (!ar.ok()) return ar;
    }

    // Optional Wave 1 INT8 indexer pool quantization & HISA superpool maintenance.
    // Track per-layer built high-water marks so pools completed during decode turns or after
    // prefix truncation are always populated (zero uninitialized VRAM reads).
    const bool idx_shape_4x128 = (idx_nh == 4u && idx_hd == 128u);
    const uint32_t pool_begin = m_pos0 / kpool;
    const uint32_t pool_end = (m_pos0 + m_T) / kpool;
    if (qsa_indexer_i8_ && idx_shape_4x128 && qs.idx_k_pool_i8 != nullptr) {
      auto& built = state_.qsa_i8_built_pools()[l];
      const uint32_t start_pool = std::min<uint32_t>(built, pool_begin);
      if (pool_end > start_pool) {
        ar = xe::seq::qsa_indexer_k_pool_i8(exec_, qs.idx_k_pool, qs.idx_k_pool_i8,
                                            qs.idx_k_pool_scale_fp16, start_pool,
                                            pool_end - start_pool, idx_hd);
        if (!ar.ok()) return ar;
        built = pool_end;
      } else if (pool_end < built) {
        built = pool_end;
      }
    }
    if (qsa_hisa_ && idx_shape_4x128 && qs.super_k_fp16 != nullptr) {
      auto& built_s = state_.qsa_hisa_built_super()[l];
      const uint32_t super_begin = pool_begin / 16u;
      const uint32_t super_end = pool_end / 16u;
      const uint32_t start_super = std::min<uint32_t>(built_s, super_begin);
      if (super_end > start_super) {
        ar = xe::seq::qsa_hisa_build_superpool(exec_, qs.idx_k_pool, qs.super_k_fp16, qs.super_rmax,
                                               start_super, super_end - start_super, idx_hd);
        if (!ar.ok()) return ar;
        built_s = super_end;
      } else if (super_end < built_s) {
        built_s = super_end;
      }
    }

    if (dump_qsa) {
      ar = capture_dev("Qcur_normed-3", state_.qsa_q_normed_dev,
                       {cfg.qsa_head_dim, cfg.qsa_num_attention_heads, m_T, 1});
      if (!ar.ok()) return ar;
      ar = capture_dev("Qcur-3", state_.qsa_q_dev,
                       {cfg.qsa_head_dim, cfg.qsa_num_attention_heads, m_T, 1});
      if (!ar.ok()) return ar;
      ar = capture_dev("Kcur_normed-3", state_.qsa_k_normed_dev,
                       {cfg.qsa_head_dim, cfg.qsa_num_kv_heads, m_T, 1});
      if (!ar.ok()) return ar;
      ar = capture_dev("gate_reshaped-3", state_.qsa_gate_dev, {qsa_qdim, m_T, 1, 1});
      if (!ar.ok()) return ar;
      ar = capture_dev("indexer_q-3", state_.qsa_idx_q_dev, {idx_hd, idx_nh, m_T, 1});
      if (!ar.ok()) return ar;
    }

    runtime::profile_stage("qsa_index");
    tr = maybe_ts();  // end qsa prep / start indexer scores
    if (!tr.ok()) return tr;
    const bool use_compact_qsa =
        qsa_compact_prefill_ && state_.qsa_compact_scratch() && !dump_qsa && (m_T > 1u);
    auto run_idx_scores = [&](const float* iq, uint32_t p0, uint32_t len) -> Result<void> {
      if (qsa_indexer_i8_ && idx_shape_4x128 && qs.idx_k_pool_i8 != nullptr) {
        return xe::seq::qsa_indexer_scores_i8(exec_, iq, qs.idx_k_pool_i8,
                                              qs.idx_k_pool_scale_fp16, state_.qsa_idx_scores_dev,
                                              p0, len, idx_nh, idx_hd, kpool, cfg.indexer_budget);
      }
      return xe::seq::qsa_indexer_scores(exec_, iq, qs.idx_k_pool, state_.qsa_idx_scores_dev, p0,
                                         len, idx_nh, idx_hd, kpool, cfg.indexer_budget);
    };

    if (use_compact_qsa) {
      const uint32_t max_top_blocks =
          (cfg.indexer_budget >= kpool) ? (cfg.indexer_budget / kpool) : 1u;
      const bool need_compact_select = ((m_pos0 + m_T) / kpool) > max_top_blocks;
      const uint32_t tile_rows = std::max<uint32_t>(1u, state_.qsa_idx_score_tile_rows());
      if (!need_compact_select) {
        tr = maybe_ts();  // end indexer scores / start indexer select
        if (!tr.ok()) return tr;
        tr = maybe_ts();  // end indexer select / start attention
        if (!tr.ok()) return tr;
      } else if (qsa_hisa_ && idx_shape_4x128 && qs.super_k_fp16 != nullptr &&
                 state_.qsa_hisa_coarse_sel_dev != nullptr) {
        tr = maybe_ts();  // end indexer scores / start indexer select (fused in HISA)
        if (!tr.ok()) return tr;
        ar = xe::seq::qsa_hisa_select_compact(
            exec_, state_.qsa_idx_q_dev, qs.super_k_fp16, qs.super_rmax, qs.idx_k_pool,
            state_.qsa_hisa_coarse_sel_dev, state_.qsa_hisa_coarse_cnt_dev,
            state_.qsa_selected_blocks_dev, state_.qsa_selected_counts_dev, m_pos0, m_T, idx_nh,
            idx_hd, /*coarse_budget=*/64u, kpool, cfg.indexer_budget);
        if (!ar.ok()) return ar;
        tr = maybe_ts();  // end indexer select / start attention
        if (!tr.ok()) return tr;
      } else if (m_T <= tile_rows) {
        ar = run_idx_scores(state_.qsa_idx_q_dev, m_pos0, m_T);
        if (!ar.ok()) return ar;
        tr = maybe_ts();  // end indexer scores / start indexer select
        if (!tr.ok()) return tr;
        if (xe::seq::qsa_radix_prefill_partitioned_enabled(qsa_radix_topk_, m_pos0, m_T)) {
          ar = xe::seq::qsa_indexer_select_compact_partitioned(
              exec_, state_.qsa_idx_scores_dev, state_.qsa_selected_blocks_dev,
              state_.qsa_selected_counts_dev, m_pos0, m_T, kpool, cfg.indexer_budget);
        } else {
          ar = xe::seq::qsa_indexer_select_compact(
              exec_, state_.qsa_idx_q_dev, qs.idx_k_pool, state_.qsa_idx_scores_dev,
              state_.qsa_selected_blocks_dev, state_.qsa_selected_counts_dev, m_pos0, m_T, idx_nh,
              idx_hd, kpool, cfg.indexer_budget);
        }
        if (!ar.ok()) return ar;
        tr = maybe_ts();  // end indexer select / start attention
        if (!tr.ok()) return tr;
      } else {
        for (uint32_t s_off = 0u; s_off < m_T; s_off += tile_rows) {
          const uint32_t s_len = std::min<uint32_t>(tile_rows, m_T - s_off);
          const bool last_slice = (s_off + s_len >= m_T);
          const float* slice_idx_q =
              state_.qsa_idx_q_dev + static_cast<size_t>(s_off) * idx_nh * idx_hd;
          uint32_t* slice_blocks =
              state_.qsa_selected_blocks_dev + static_cast<size_t>(s_off) * max_top_blocks;
          uint32_t* slice_counts = state_.qsa_selected_counts_dev + s_off;
          ar = run_idx_scores(slice_idx_q, m_pos0 + s_off, s_len);
          if (!ar.ok()) return ar;
          if (last_slice) {
            tr = maybe_ts();  // end indexer scores / start indexer select
            if (!tr.ok()) return tr;
          }
          if (xe::seq::qsa_radix_prefill_partitioned_enabled(qsa_radix_topk_, m_pos0 + s_off,
                                                             s_len)) {
            ar = xe::seq::qsa_indexer_select_compact_partitioned(
                exec_, state_.qsa_idx_scores_dev, slice_blocks, slice_counts, m_pos0 + s_off, s_len,
                kpool, cfg.indexer_budget);
          } else {
            ar = xe::seq::qsa_indexer_select_compact(
                exec_, slice_idx_q, qs.idx_k_pool, state_.qsa_idx_scores_dev, slice_blocks,
                slice_counts, m_pos0 + s_off, s_len, idx_nh, idx_hd, kpool, cfg.indexer_budget);
          }
          if (!ar.ok()) return ar;
        }
        tr = maybe_ts();  // end indexer select / start attention
        if (!tr.ok()) return tr;
      }

      runtime::profile_stage("qsa_attn");
      if (state_.kv_quant_mode() == KvQuantMode::NvFp4) {
        ar = xe::seq::qsa_attention_compact_nvfp4(
            exec_, state_.qsa_q_dev, state_.qsa_gate_dev,
            reinterpret_cast<const uint8_t*>(qs.k_cache),
            reinterpret_cast<const uint8_t*>(qs.v_cache), state_.qsa_selected_blocks_dev,
            state_.qsa_selected_counts_dev, nullptr, state_.qsa_attn_gated_dev, m_pos0, m_T,
            cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, kpool,
            cfg.indexer_budget);
      } else if (state_.kv_quant_mode() == KvQuantMode::Q8G32) {
        ar = xe::seq::qsa_attention_compact_q8g32(
            exec_, state_.qsa_q_dev, state_.qsa_gate_dev,
            reinterpret_cast<const uint8_t*>(qs.k_cache),
            reinterpret_cast<const uint8_t*>(qs.v_cache), state_.qsa_selected_blocks_dev,
            state_.qsa_selected_counts_dev, nullptr, state_.qsa_attn_gated_dev, m_pos0, m_T,
            cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, kpool,
            cfg.indexer_budget);
      } else {
        ar = xe::seq::qsa_attention_compact(
            exec_, state_.qsa_q_dev, state_.qsa_gate_dev, qs.k_cache, qs.v_cache,
            state_.qsa_selected_blocks_dev, state_.qsa_selected_counts_dev, nullptr,
            state_.qsa_attn_gated_dev, m_pos0, m_T, cfg.qsa_num_attention_heads,
            cfg.qsa_num_kv_heads, cfg.qsa_head_dim, kpool, cfg.indexer_budget);
      }
      if (!ar.ok()) return ar;
    } else {
      const uint32_t dense_cap = std::max<uint32_t>(
          1u, std::min<uint32_t>(state_.qsa_visible_mask_rows(), state_.qsa_idx_score_tile_rows()));
      if (m_T <= dense_cap) {
        ar = run_idx_scores(state_.qsa_idx_q_dev, m_pos0, m_T);
        if (!ar.ok()) return ar;
        tr = maybe_ts();  // end indexer scores / start indexer select
        if (!tr.ok()) return tr;
        ar = xe::seq::qsa_indexer_select(exec_, state_.qsa_idx_q_dev, qs.idx_k_pool,
                                         state_.qsa_idx_scores_dev, state_.qsa_visible_mask_dev,
                                         m_pos0, m_T, idx_nh, idx_hd, kpool, cfg.indexer_budget);
        if (!ar.ok()) return ar;
        tr = maybe_ts();  // end indexer select / start attention
        if (!tr.ok()) return tr;
        if (state_.kv_quant_mode() == KvQuantMode::NvFp4) {
          ar = xe::seq::qsa_attention_nvfp4(
              exec_, state_.qsa_q_dev, state_.qsa_gate_dev,
              reinterpret_cast<const uint8_t*>(qs.k_cache),
              reinterpret_cast<const uint8_t*>(qs.v_cache), state_.qsa_visible_mask_dev,
              dump_qsa ? state_.qsa_attn_pregate_dev : nullptr, state_.qsa_attn_gated_dev, m_pos0,
              m_T, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, kpool,
              cfg.indexer_budget);
        } else if (state_.kv_quant_mode() == KvQuantMode::Q8G32) {
          ar = xe::seq::qsa_attention_q8g32(
              exec_, state_.qsa_q_dev, state_.qsa_gate_dev,
              reinterpret_cast<const uint8_t*>(qs.k_cache),
              reinterpret_cast<const uint8_t*>(qs.v_cache), state_.qsa_visible_mask_dev,
              dump_qsa ? state_.qsa_attn_pregate_dev : nullptr, state_.qsa_attn_gated_dev, m_pos0,
              m_T, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, kpool,
              cfg.indexer_budget);
        } else {
          ar = xe::seq::qsa_attention(
              exec_, state_.qsa_q_dev, state_.qsa_gate_dev, qs.k_cache, qs.v_cache,
              state_.qsa_visible_mask_dev, dump_qsa ? state_.qsa_attn_pregate_dev : nullptr,
              state_.qsa_attn_gated_dev, m_pos0, m_T, cfg.qsa_num_attention_heads,
              cfg.qsa_num_kv_heads, cfg.qsa_head_dim, kpool, cfg.indexer_budget);
        }
        if (!ar.ok()) return ar;
      } else {
        tr = maybe_ts();
        if (!tr.ok()) return tr;
        tr = maybe_ts();
        if (!tr.ok()) return tr;
        const uint32_t dense_tile = (dense_cap >= 16u) ? ((dense_cap / 16u) * 16u) : dense_cap;
        for (uint32_t s_off = 0u; s_off < m_T; s_off += dense_tile) {
          const uint32_t s_len = std::min<uint32_t>(dense_tile, m_T - s_off);
          const float* slice_idx_q =
              state_.qsa_idx_q_dev + static_cast<size_t>(s_off) * idx_nh * idx_hd;
          const float* slice_q = state_.qsa_q_dev + static_cast<size_t>(s_off) * qsa_qdim;
          const float* slice_gate = state_.qsa_gate_dev + static_cast<size_t>(s_off) * qsa_qdim;
          float* slice_pregate =
              dump_qsa ? (state_.qsa_attn_pregate_dev + static_cast<size_t>(s_off) * qsa_qdim)
                       : nullptr;
          float* slice_gated = state_.qsa_attn_gated_dev + static_cast<size_t>(s_off) * qsa_qdim;
          ar = run_idx_scores(slice_idx_q, m_pos0 + s_off, s_len);
          if (!ar.ok()) return ar;
          ar = xe::seq::qsa_indexer_select(exec_, slice_idx_q, qs.idx_k_pool,
                                           state_.qsa_idx_scores_dev, state_.qsa_visible_mask_dev,
                                           m_pos0 + s_off, s_len, idx_nh, idx_hd, kpool,
                                           cfg.indexer_budget);
          if (!ar.ok()) return ar;
          if (state_.kv_quant_mode() == KvQuantMode::NvFp4) {
            ar = xe::seq::qsa_attention_nvfp4(
                exec_, slice_q, slice_gate, reinterpret_cast<const uint8_t*>(qs.k_cache),
                reinterpret_cast<const uint8_t*>(qs.v_cache), state_.qsa_visible_mask_dev,
                slice_pregate, slice_gated, m_pos0 + s_off, s_len, cfg.qsa_num_attention_heads,
                cfg.qsa_num_kv_heads, cfg.qsa_head_dim, kpool, cfg.indexer_budget);
          } else if (state_.kv_quant_mode() == KvQuantMode::Q8G32) {
            ar = xe::seq::qsa_attention_q8g32(
                exec_, slice_q, slice_gate, reinterpret_cast<const uint8_t*>(qs.k_cache),
                reinterpret_cast<const uint8_t*>(qs.v_cache), state_.qsa_visible_mask_dev,
                slice_pregate, slice_gated, m_pos0 + s_off, s_len, cfg.qsa_num_attention_heads,
                cfg.qsa_num_kv_heads, cfg.qsa_head_dim, kpool, cfg.indexer_budget);
          } else {
            ar = xe::seq::qsa_attention(
                exec_, slice_q, slice_gate, qs.k_cache, qs.v_cache, state_.qsa_visible_mask_dev,
                slice_pregate, slice_gated, m_pos0 + s_off, s_len, cfg.qsa_num_attention_heads,
                cfg.qsa_num_kv_heads, cfg.qsa_head_dim, kpool, cfg.indexer_budget);
          }
          if (!ar.ok()) return ar;
        }
      }
    }

    if (dump_qsa) {
      ar = capture_dev("attn_pregate-3", state_.qsa_attn_pregate_dev, {qsa_qdim, m_T, 1, 1});
      if (!ar.ok()) return ar;
      ar = capture_dev("attn_gated-3", state_.qsa_attn_gated_dev, {qsa_qdim, m_T, 1, 1});
      if (!ar.ok()) return ar;
    }

    runtime::profile_stage("qsa_proj");
    tr = maybe_ts();  // end qsa_seq / start qsa_out_proj
    if (!tr.ok()) return tr;

    if (capture_imatrix) {
      auto ir = capture_imatrix_site(ImatrixSite::kQsaAttnOutIn, l, state_.qsa_attn_gated_dev, m_T,
                                     qsa_qdim);
      if (!ir.ok()) return ir;
    }

    // Site (e): optional online D_4096 + H_4096 on QSA o_proj input.
    if (q.wo.rotation.enabled()) {
      ar = xe::seq::fwht_transform_f32(exec_, state_.qsa_attn_gated_dev, state_.qsa_attn_gated_dev,
                                       m_T, qsa_qdim, q.wo.rotation);
      if (!ar.ok()) return ar;
    }
    ar = linear_op(exec_, q.wo, state_.qsa_attn_gated_dev, state_.y_sub_dev, m_T);
    if (!ar.ok()) return ar;
    if (dump_qsa) {
      ar = capture_dev("attn_output-3", state_.y_sub_dev, {D, m_T, 1, 1});
      if (!ar.ok()) return ar;
    }
    return maybe_ts();  // end qsa_out_proj
  };

  // 2. Hardcoded Backbone layer-group loop [l_begin, l_end) (zero virtual dispatch)
  // v1.8 Review 1 (#2): Track actual `prev_combined_explicit` across layers so EAGLE-3 taps
  // `{1, 19, 37}` and `ARCJET_HETERO_MOE=1` layers NEVER suffer double `hc_combine`!
  bool prev_combined_explicit = false;
  for (uint32_t l = l_begin; l < l_end; ++l) {
    const auto& lw = weights_.layers()[l];

    // Dynamic PLE (Engram) injection at ArcjetModelConfig::ple_layer_id before attention
    if (use_ple && l == cfg.ple_layer_id) {
      const uint32_t ple_dim = weights_.ple_embed_dim();
      r = mark_ts();  // start engram wait+copy
      if (!r.ok()) return r;
      if (async_ple_single_cl) {
        r = prefill_cl_.append_wait_event(prefill_engram_event_);
        if (!r.ok()) return r;
        r = prefill_cl_.append_memcpy(state_.ple_emb_dev, state_.engram_emb_host(),
                                      static_cast<size_t>(T) * ple_dim * sizeof(float));
        if (!r.ok()) return r;
        r = prefill_cl_.append_barrier();
        if (!r.ok()) return r;
      } else if (async_ple_stream_cl) {
        // Flush prior layers in this group asynchronously while Engram workers gather [0..512)
        // and warm [512..T), then stream remaining 512-row slices into state_.ple_emb_dev
        // after prior layers finish using the aliased sub-block scratch union.
        const bool flush_prior_cl = (cfg.ple_layer_id > l_begin);
        if (flush_prior_cl) {
          r = prefill_cl_.close();
          if (!r.ok()) {
            exec_.cmd_list = ctx_.primary_cmd_list();
            return r;
          }
          r = prefill_cl_.execute_async();
          if (!r.ok()) {
            exec_.cmd_list = ctx_.primary_cmd_list();
            return r;
          }
        }
        r = engram_.wait_ready();
        engram_in_flight = false;
        if (!r.ok()) {
          if (flush_prior_cl) (void)prefill_cl_.wait_complete();
          exec_.cmd_list = ctx_.primary_cmd_list();
          return r;
        }
        if (flush_prior_cl) {
          r = prefill_cl_.wait_complete();
          if (!r.ok()) {
            exec_.cmd_list = ctx_.primary_cmd_list();
            return r;
          }
        }
        r = allocator_.upload_to_device(
            state_.ple_emb_dev, state_.engram_emb_host(),
            static_cast<size_t>(first_ple_rows) * ple_dim * sizeof(float));
        if (!r.ok()) {
          exec_.cmd_list = ctx_.primary_cmd_list();
          return r;
        }
        for (uint32_t s_off = first_ple_rows; s_off < T; s_off += engram_cap) {
          const uint32_t s_len = std::min<uint32_t>(engram_cap, T - s_off);
          r = engram_.gather_sync(hist_ptr, pos0 + s_off, s_len, state_.engram_emb_host());
          if (!r.ok()) {
            exec_.cmd_list = ctx_.primary_cmd_list();
            return r;
          }
          r = allocator_.upload_to_device(
              state_.ple_emb_dev + static_cast<size_t>(s_off) * ple_dim,
              state_.engram_emb_host(),
              static_cast<size_t>(s_len) * ple_dim * sizeof(float));
          if (!r.ok()) {
            exec_.cmd_list = ctx_.primary_cmd_list();
            return r;
          }
        }
        if (flush_prior_cl) {
          r = prefill_cl_.reset();
          if (!r.ok()) {
            exec_.cmd_list = ctx_.primary_cmd_list();
            return r;
          }
          exec_.cmd_list = prefill_cl_.raw_cmd_list();
          exec_.auto_barrier = true;
        }
      } else {
        // Parity dump path (!use_prefill_cl): finish prior commands before writing aliased ple_emb_dev.
        if (cfg.ple_layer_id > l_begin || l_begin == 0u) {
          r = ctx_.submit_and_sync();
          if (!r.ok()) return r;
          r = ctx_.reset_cmd_list();
          if (!r.ok()) return r;
        }
        std::vector<float> ple_dump_full;
        if (dump_out) {
          ple_dump_full.resize(static_cast<size_t>(T) * ple_dim);
        }
        for (uint32_t s_off = 0u; s_off < T; s_off += engram_cap) {
          const uint32_t s_len = std::min<uint32_t>(engram_cap, T - s_off);
          r = engram_.gather_sync(hist_ptr, pos0 + s_off, s_len, state_.engram_emb_host());
          if (!r.ok()) return r;
          r = allocator_.upload_to_device(
              state_.ple_emb_dev + static_cast<size_t>(s_off) * ple_dim,
              state_.engram_emb_host(),
              static_cast<size_t>(s_len) * ple_dim * sizeof(float));
          if (!r.ok()) return r;
          if (dump_out) {
            std::memcpy(ple_dump_full.data() + static_cast<size_t>(s_off) * ple_dim,
                        state_.engram_emb_host(),
                        static_cast<size_t>(s_len) * ple_dim * sizeof(float));
          }
        }
        if (dump_out) {
          capture_host("ple_embd", ple_dump_full.data(), {ple_dim, T, 1, 1});
        }
        r = ctx_.reset_cmd_list();
        if (!r.ok()) return r;
      }
      runtime::profile_stage("engram");
      r = mark_ts();  // end engram wait+copy / start engram compute
      if (!r.ok()) return r;

      const auto& pw = weights_.ple();
      r = linear_op(exec_, pw.w_key, state_.ple_emb_dev, state_.ple_key_dev, T);
      if (!r.ok()) return r;
      r = linear_op(exec_, pw.w_value, state_.ple_emb_dev, state_.ple_val_dev, T);
      if (!r.ok()) return r;

      float* dbg_g = dump_out ? state_.ple_debug_gate_dev : nullptr;
      float* dbg_gv = dump_out ? state_.ple_debug_gated_dev : nullptr;
      float* dbg_co = dump_out ? state_.ple_debug_conv_dev : nullptr;
      r = xe::seq::engram_gate_and_dilated_conv1d(
          exec_, state_.res_hc_dev, state_.ple_key_dev, state_.ple_val_dev, pw.w_norm_key,
          pw.w_norm_query, pw.w_norm_conv, pw.w_conv, state_.engram_conv_state(),
          state_.engram_conv_pos(), state_.ple_scratch_dev, dbg_g, dbg_gv, dbg_co, T, HC, D,
          Qwen4Config::ple_conv_kernel_size, Qwen4Config::ple_dilation, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      const uint32_t ple_hist =
          (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;
      state_.engram_conv_pos() = (state_.engram_conv_pos() + T) % ple_hist;

      if (dump_out) {
        const std::string sfx = "-" + std::to_string(l);
        r = capture_dev("ple_gate" + sfx, dbg_g, {1, HC, T, 1});
        if (!r.ok()) return r;
        r = capture_dev("ple_gated_value" + sfx, dbg_gv, {D, HC, T, 1});
        if (!r.ok()) return r;
        r = capture_dev("ple_conv_out" + sfx, dbg_co, {D, HC, T, 1});
        if (!r.ok()) return r;
      }
      r = mark_ts();  // end engram compute
      if (!r.ok()) return r;
    }

    // 2a–2d. Attention sub-block (Gated DeltaNet or QSA) + HC pre-attn / post-attn combine.
    // Ticket 52 (v1.4): When decoupled MoE super-chunking is active (`S_moe > u_micro` and
    // `T > 512`), execute HC pre-attn + DeltaNet/QSA + HC post-attn combine in `u_micro=512`
    // micro-chunks writing back into `res_hc_dev[T, FLAT]`, THEN run HC pre-FFN + MoE +
    // Shared Expert ONCE across the full `T <= S_moe` super-chunk!
    const bool elide_x_norm = (dump_out == nullptr) && !capture_imatrix;
    if (use_superchunk) {
      runtime::profile_stage("hc_attn");
      r = mark_ts();  // start hc_attn (micro-chunk 0)
      if (!r.ok()) return r;
      for (uint32_t m_off = 0u; m_off < T; m_off += kMicroChunk) {
        const uint32_t m_len = std::min<uint32_t>(kMicroChunk, T - m_off);
        float* res_slice = state_.res_hc_dev + static_cast<size_t>(m_off) * FLAT;
        r = run_hc_transition(lw.hc_attn, res_slice, nullptr, m_len, /*with_inject=*/true,
                              elide_x_norm);
        if (!r.ok()) return r;
        r = capture_dflash2_tap_rows(l, 0u, m_len, pos0 + m_off);
        if (!r.ok()) return r;
        r = mark_ts();  // end hc_attn / start attn in_proj
        if (!r.ok()) return r;
        r = run_attn_subblock(l, lw, pos0 + m_off, m_len, /*emit_ts=*/true);
        if (!r.ok()) return r;
        r = xe::seq::hc_combine(exec_, res_slice, state_.y_sub_dev, state_.inject_dev, m_len, HC,
                                D);
        if (!r.ok()) return r;
        runtime::profile_stage("hc_ffn");
        r = mark_ts();  // end micro-chunk hc_combine
        if (!r.ok()) return r;
      }
      r = run_hc_transition(lw.hc_ffn, state_.res_hc_dev, nullptr, T, /*with_inject=*/true,
                            elide_x_norm);
      if (!r.ok()) return r;
      r = mark_ts();  // end hc_ffn / start moe_gemm
      if (!r.ok()) return r;
    } else {
      // 2a. Pre-attention Hyper-Connection mix. For l > l_begin the previous layer's
      // post-FFN combine is fused into this transition iff layer l-1 deferred it!
      runtime::profile_stage("hc_attn");
      r = mark_ts();  // start hc_attn
      if (!r.ok()) return r;
      const bool pre_attn_applies_combine =
          pre_attn_should_apply_deferred_combine(l, l_begin, prev_combined_explicit);
      r = run_hc_transition(lw.hc_attn, state_.res_hc_dev,
                            pre_attn_applies_combine ? state_.y_sub_dev : nullptr, T,
                            /*with_inject=*/true, elide_x_norm);
      if (!r.ok()) return r;
      if (capture_imatrix) {
        r = capture_hc_site(/*is_ffn=*/false, l, T);
        if (!r.ok()) return r;
      }
      r = capture_dflash2_tap_rows(l, 0u, T, pos0);
      if (!r.ok()) return r;
      if (dump_out && l == cfg.ple_layer_id) {
        r = capture_dev("hc_norm-" + std::to_string(l), state_.x_norm_dev, {FLAT, T, 1, 1});
        if (!r.ok()) return r;
      }
      if (dump_out && pre_attn_applies_combine) {
        // res_hc now holds layer l-1's post-FFN combine (fused above). When the
        // combine ran explicitly at 2f it was captured there instead.
        r = capture_dev("l_last-" + std::to_string(l - 1u), state_.res_hc_dev, {D, HC, T, 1});
        if (!r.ok()) return r;
      }
      r = mark_ts();  // end hc_attn / start attn in_proj
      if (!r.ok()) return r;

      // 2b. Attention sub-block (Gated DeltaNet or QSA)
      r = run_attn_subblock(l, lw, pos0, T, /*emit_ts=*/true);
      if (!r.ok()) return r;

      runtime::profile_stage("hc_ffn");
      // 2c + 2d. Post-attention combine fused into the pre-FFN HC transition
      // (Ticket 20): one combine+norm+encode launch instead of combine + norm +
      // prep_a_i8.
      r = run_hc_transition(lw.hc_ffn, state_.res_hc_dev, state_.y_sub_dev, T,
                            /*with_inject=*/true, elide_x_norm);
      if (!r.ok()) return r;
      if (capture_imatrix) {
        r = capture_hc_site(/*is_ffn=*/true, l, T);
        if (!r.ok()) return r;
      }
      if (dump_out && l == cfg.ple_layer_id) {
        r = capture_dev("hc_combine-" + std::to_string(l), state_.res_hc_dev, {D, HC, T, 1});
        if (!r.ok()) return r;
      }
      r = mark_ts();  // end hc_ffn / start moe_gemm
      if (!r.ok()) return r;
    }

    // 2e. MoE + Shared Expert FFN
    if (capture_imatrix) {
      r = capture_imatrix_site(ImatrixSite::kMlpIn, l, state_.mixed_dev, T, D);
      if (!r.ok()) return r;
    }
    const auto& moe = lw.moe;

    // Site (c2): optional shared FWHT_2048 on FFN trunk `state_.mixed_dev`
    // (co-rotated across w_router, w_exp_{gate,up}, w_sh_{gate,up}, and w_sh_gate_scalar — Trap 5!).
    const TensorRotationMeta ffn_trunk_rot = moe.w_router.rotation;
    if (moe.w_sh_gate.rotation != ffn_trunk_rot || moe.w_sh_up.rotation != ffn_trunk_rot ||
        (!hetero_moe &&
         (moe.w_exp_gate.rotation != ffn_trunk_rot || moe.w_exp_up.rotation != ffn_trunk_rot))) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "Site (c2): FFN trunk consumers have mismatched rotation metadata (Trap 5)");
    }
    if (hetero_moe && (ffn_trunk_rot.enabled() || moe.w_exp_down.rotation.enabled() ||
                       moe.w_sh_down.rotation.enabled())) {
      return Result<void>::Err(
          ErrorCode::UNSUPPORTED,
          "Heterogeneous CPU+GPU MoE split does not yet support per-tensor FWHT rotations");
    }
    const float* router_in_dev = state_.mixed_dev;
    if (ffn_trunk_rot.enabled()) {
      if (capture_imatrix) {
        // Keep state_.mixed_dev in natural basis for capture_routed_moe_site() below; route
        // w_router through idle state_.moe_out_dev ([T, D] FP32) first.
        r = xe::seq::fwht_transform_f32(exec_, state_.mixed_dev, state_.moe_out_dev, T, D,
                                        ffn_trunk_rot);
        if (!r.ok()) return r;
        router_in_dev = state_.moe_out_dev;
      } else {
        r = xe::seq::fwht_transform_f32(exec_, state_.mixed_dev, state_.mixed_dev, T, D,
                                        ffn_trunk_rot);
        if (!r.ok()) return r;
      }
    }

    runtime::profile_stage("moe_router");
    r = linear_op(exec_, moe.w_router, router_in_dev, state_.moe_router_logits_dev, T);
    if (!r.ok()) return r;
    r = mark_ts();  // end router_gemm / start router_topk
    if (!r.ok()) return r;
    r = xe::seq::moe_router_topk_softmax(exec_, state_.moe_router_logits_dev,
                                         state_.moe_expert_ids_dev, state_.moe_expert_weights_dev,
                                         T, cfg.num_experts, cfg.num_experts_per_tok);
    if (!r.ok()) return r;
    if (capture_imatrix) {
      r = capture_routed_moe_site(l, T);
      if (!r.ok()) return r;
      if (ffn_trunk_rot.enabled()) {
        // Apply in-place FWHT_2048 to state_.mixed_dev AFTER natural-basis capture!
        r = xe::seq::fwht_transform_f32(exec_, state_.mixed_dev, state_.mixed_dev, T, D,
                                        ffn_trunk_rot);
        if (!r.ok()) return r;
      }
    }
    runtime::profile_stage("moe_expert");
    r = mark_ts();  // end router_topk / start moe_swiglu
    if (!r.ok()) return r;

    const bool use_sh_w4a16 =
        prefill_w4a16_ && (T > 1u) && (state_.mixed_f16_dev != nullptr) && (dump_out == nullptr);
    bool ffn_shared_i8_ran = false;
    if (hetero_moe) {
      // v1.8 T08 (Req 5) + Review 1 (#16): Concurrent GPU partial MoE ([0..I_gpu)) + CpuMoeWorker
      // ([I_gpu..I)) via pre-allocated scratch buffers (zero steady-state heap allocs!).
      const uint32_t top_k = cfg.num_experts_per_tok;
      const uint32_t gpu_i = weights_.hetero_gpu_intermediate_size();
      auto sr = ctx_.submit_and_sync();
      if (!sr.ok()) return sr;

      const size_t td_elems = static_cast<size_t>(T) * D;
      const size_t tk_elems = static_cast<size_t>(T) * top_k;
      if (hetero_mixed_scratch_.size() < td_elems) hetero_mixed_scratch_.resize(td_elems);
      if (hetero_cpu_out_scratch_.size() < td_elems) hetero_cpu_out_scratch_.resize(td_elems);
      if (hetero_eids_scratch_.size() < tk_elems) hetero_eids_scratch_.resize(tk_elems);
      if (hetero_ewts_scratch_.size() < tk_elems) hetero_ewts_scratch_.resize(tk_elems);
      sr = allocator_.download_from_device(hetero_mixed_scratch_.data(), state_.mixed_dev,
                                           td_elems * sizeof(float));
      if (!sr.ok()) return sr;
      sr = allocator_.download_from_device(hetero_eids_scratch_.data(), state_.moe_expert_ids_dev,
                                           tk_elems * sizeof(uint32_t));
      if (!sr.ok()) return sr;
      sr = allocator_.download_from_device(hetero_ewts_scratch_.data(),
                                           state_.moe_expert_weights_dev,
                                           tk_elems * sizeof(float));
      if (!sr.ok()) return sr;

      auto* mailbox = weights_.hetero_mailbox();
      auto dispatch_cpu_chunk = [&](uint32_t t0, uint32_t chunk,
                                    runtime::HeteroLayerWaitGuard& guard_out) -> Result<void> {
        const uint64_t ep = mailbox->allocate_epoch();
        float* in_slot = mailbox->slot_input_f32(ep);
        std::memcpy(in_slot, hetero_mixed_scratch_.data() + static_cast<size_t>(t0) * D,
                    static_cast<size_t>(chunk) * D * sizeof(float));
        runtime::HeteroLayerRequest hreq{};
        hreq.layer_idx = l;
        hreq.M = chunk;
        hreq.hidden_size = D;
        hreq.top_k = top_k;
        hreq.input_dtype = runtime::HeteroActDType::FP32;
        hreq.include_shared_expert = false;
        hreq.epoch = ep;
        hreq.input_act_ptr = in_slot;
        hreq.cpu_out_fp16_ptr = mailbox->slot_output_fp16(ep);
        hreq.cpu_out_f32_ptr = hetero_cpu_out_scratch_.data() + static_cast<size_t>(t0) * D;
        for (uint32_t i = 0u; i < chunk * top_k; ++i) {
          hreq.active_expert_ids[i] = hetero_eids_scratch_[static_cast<size_t>(t0) * top_k + i];
          hreq.expert_weights[i] = hetero_ewts_scratch_[static_cast<size_t>(t0) * top_k + i];
        }
        auto pr = mailbox->publish_layer(hreq);
        if (!pr.ok()) return Result<void>::Err(pr.error(), pr.message());
        guard_out = runtime::HeteroLayerWaitGuard(mailbox, pr.value());
        return Result<void>::Ok();
      };

      // Launch first CPU sub-batch asynchronously so P-cores overlap with GPU partial MoE + shared!
      const uint32_t first_chunk = std::min<uint32_t>(T, runtime::kHeteroMaxTokens);
      runtime::HeteroLayerWaitGuard first_guard;
      sr = dispatch_cpu_chunk(0u, first_chunk, first_guard);
      if (!sr.ok()) return sr;

      sr = ctx_.reset_cmd_list();
      if (!sr.ok()) return sr;
      if (T == 1u) {
        r = xe::gemv::moe_swiglu_decode(exec_, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down,
                                        state_.moe_expert_ids_dev, state_.moe_expert_weights_dev,
                                        top_k, state_.mixed_dev, state_.moe_gate_dev,
                                        state_.moe_up_dev, state_.moe_out_dev, state_.y_sub_dev);
      } else if (xe::gemm::moe_swiglu_prefill_partial_supported(moe.w_exp_gate, moe.w_exp_up,
                                                                moe.w_exp_down, gpu_i)) {
        r = xe::gemm::moe_swiglu_prefill_partial(exec_, moe.w_exp_gate, moe.w_exp_up,
                                                 moe.w_exp_down, state_.moe_expert_ids_dev,
                                                 state_.moe_expert_weights_dev, T, top_k,
                                                 state_.mixed_dev, state_.y_sub_dev, gpu_i);
      } else {
        r = xe::gemm::moe_swiglu_prefill(exec_, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down,
                                         state_.moe_expert_ids_dev, state_.moe_expert_weights_dev,
                                         T, top_k, state_.mixed_dev, state_.moe_gate_dev,
                                         state_.moe_up_dev, state_.moe_out_dev, state_.y_sub_dev);
      }
      if (!r.ok()) return r;
      if (use_sh_w4a16) {
        r = xe::gemm::prep_a_f16(exec_, state_.mixed_dev, state_.mixed_f16_dev, T, D, D_pad);
        if (!r.ok()) return r;
      }
      r = linear_op_f16_or_f32(exec_, moe.w_sh_gate, state_.mixed_dev, state_.mixed_f16_dev,
                               state_.moe_gate_dev, T, D_pad, use_sh_w4a16);
      if (!r.ok()) return r;
      r = linear_op_f16_or_f32(exec_, moe.w_sh_up, state_.mixed_dev, state_.mixed_f16_dev,
                               state_.moe_up_dev, T, D_pad, use_sh_w4a16);
      if (!r.ok()) return r;
      r = xe::seq::swiglu_mul(exec_, state_.moe_gate_dev, state_.moe_up_dev, state_.moe_gate_dev,
                              T * cfg.shared_expert_intermediate_size);
      if (!r.ok()) return r;
      if (capture_imatrix) {
        r = capture_imatrix_site(ImatrixSite::kShexpDownIn, l, state_.moe_gate_dev, T,
                                 cfg.shared_expert_intermediate_size);
        if (!r.ok()) return r;
      }
      r = linear_op(exec_, moe.w_sh_down, state_.moe_gate_dev, state_.moe_out_dev, T);
      if (!r.ok()) return r;
      r = xe::seq::shared_expert_gate_add(exec_, state_.mixed_dev, moe.w_sh_gate_scalar,
                                          state_.moe_out_dev, state_.y_sub_dev, T, D);
      if (!r.ok()) return r;
      sr = ctx_.submit_and_sync();
      if (!sr.ok()) return sr;

      sr = first_guard.wait();
      if (!sr.ok()) return sr;
      for (uint32_t t0 = first_chunk; t0 < T; t0 += runtime::kHeteroMaxTokens) {
        const uint32_t chunk = std::min<uint32_t>(runtime::kHeteroMaxTokens, T - t0);
        runtime::HeteroLayerWaitGuard cg;
        sr = dispatch_cpu_chunk(t0, chunk, cg);
        if (!sr.ok()) return sr;
        sr = cg.wait();
        if (!sr.ok()) return sr;
      }

      // Upload FP32 CPU partial sum into idle state_.moe_out_dev and resume primary CL for combine.
      sr = allocator_.upload_to_device(state_.moe_out_dev, hetero_cpu_out_scratch_.data(),
                                       td_elems * sizeof(float));
      if (!sr.ok()) return sr;
      sr = ctx_.reset_cmd_list();
      if (!sr.ok()) return sr;
      ffn_shared_i8_ran = true;
    }
    if (!hetero_moe && !ffn_trunk_rot.enabled() && !moe.w_exp_down.rotation.enabled() &&
        prefill_shared_i8_ && !use_sh_w4a16 && T > 1u && dump_out == nullptr &&
        state_.mixed_f16_dev != nullptr && moe.w_exp_gate.dtype == ArcjetDType::W4_XE &&
        moe.w_exp_up.dtype == ArcjetDType::W4_XE && moe.w_exp_down.dtype == ArcjetDType::W4_XE) {
      const bool exp_zp = xe::quant_w4_any_zp(moe.w_exp_gate) || xe::quant_w4_any_zp(moe.w_exp_up);
      const bool sh_zp = xe::quant_w4_any_zp(moe.w_sh_gate) || xe::quant_w4_any_zp(moe.w_sh_up);
      const uint32_t a_gs =
          ((exp_zp || sh_zp) && xe::gemm::prefill_i8_group_enabled())
              ? ((moe.w_exp_gate.group_size == 128u || moe.w_sh_gate.group_size == 128u) ? 128u
                                                                                          : 32u)
              : 0u;
      const bool sh_w4 =
          moe.w_sh_gate.dtype == ArcjetDType::W4_XE && moe.w_sh_up.dtype == ArcjetDType::W4_XE;
      const bool use_fwht_x = weights_.has_hadamard_w4() && sh_w4;
      const bool fwht_conflict = weights_.has_hadamard_w4() && !sh_w4;
      const uint64_t avail_bytes = static_cast<uint64_t>(T) * D_pad * sizeof(uint16_t);
      const uint64_t i8_bytes = (static_cast<uint64_t>(T) * D_pad + 63ULL) & ~63ULL;
      const uint32_t num_grps = (a_gs > 0u) ? (D_pad / a_gs) : 1u;
      const uint64_t sc_bytes =
          (static_cast<uint64_t>(T) * num_grps * sizeof(float) + 63ULL) & ~63ULL;
      const uint64_t sum_bytes = (a_gs > 0u) ? sc_bytes : 0ULL;
      if (!fwht_conflict && (i8_bytes + sc_bytes + sum_bytes) <= avail_bytes &&
          xe::gemm::matmul_i8_in_supported(moe.w_sh_gate, a_gs) &&
          xe::gemm::matmul_i8_in_supported(moe.w_sh_up, a_gs)) {
        auto* base_i8 = reinterpret_cast<uint8_t*>(state_.mixed_f16_dev);
        auto* x_i8 = reinterpret_cast<int8_t*>(base_i8);
        auto* x_sc = reinterpret_cast<float*>(base_i8 + i8_bytes);
        float* x_sum =
            (a_gs > 0u) ? reinterpret_cast<float*>(base_i8 + i8_bytes + sc_bytes) : nullptr;
        if (a_gs > 0u) {
          r = xe::gemm::prep_a_i8_group(exec_, state_.mixed_dev, x_i8, x_sc, x_sum, T, D, D_pad,
                                        a_gs, use_fwht_x);
        } else {
          r = xe::gemm::prep_a_i8_row(exec_, state_.mixed_dev, x_i8, x_sc, T, D, D_pad, use_fwht_x);
        }
        if (!r.ok()) return r;
        r = xe::gemm::moe_swiglu_prefill_i8_in(
            exec_, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down, state_.moe_expert_ids_dev,
            state_.moe_expert_weights_dev, T, cfg.num_experts_per_tok, x_i8, x_sc, x_sum, a_gs,
            state_.y_sub_dev, weights_.has_hadamard_w4());
        if (!r.ok()) return r;
        r = xe::gemm::matmul_i8_in(exec_, moe.w_sh_gate, x_i8, x_sc, state_.moe_gate_dev, T, D_pad,
                                   1.0f, 0.0f, x_sum, a_gs);
        if (!r.ok()) return r;
        r = xe::gemm::matmul_i8_in(exec_, moe.w_sh_up, x_i8, x_sc, state_.moe_up_dev, T, D_pad,
                                   1.0f, 0.0f, x_sum, a_gs);
        if (!r.ok()) return r;
        ffn_shared_i8_ran = true;
      }
    }
    if (!ffn_shared_i8_ran) {
      if (T == 1u && moe.w_exp_down.rotation.enabled()) {
        // Site (b) single-token decode: O(1) = top_k (8) slots in pure FP32 (C5 overflow-safe).
        const uint32_t top_k = cfg.num_experts_per_tok;
        const uint32_t inter = cfg.moe_intermediate_size;
        r = xe::seq::zero_buffer(exec_, state_.y_sub_dev,
                                 static_cast<uint64_t>(D) * sizeof(float));
        if (!r.ok()) return r;
        for (uint32_t slot = 0u; slot < top_k; ++slot) {
          r = xe::gemv::moe_expert_matvec_f32(exec_, moe.w_exp_gate, state_.moe_expert_ids_dev,
                                              slot, state_.mixed_dev, state_.moe_gate_dev);
          if (!r.ok()) return r;
          r = xe::gemv::moe_expert_matvec_f32(exec_, moe.w_exp_up, state_.moe_expert_ids_dev,
                                              slot, state_.mixed_dev, state_.moe_up_dev);
          if (!r.ok()) return r;
          r = xe::seq::swiglu_mul(exec_, state_.moe_gate_dev, state_.moe_up_dev,
                                  state_.moe_gate_dev, inter);
          if (!r.ok()) return r;
          r = xe::seq::fwht_transform_f32(exec_, state_.moe_gate_dev, state_.moe_gate_dev, 1u,
                                          inter, moe.w_exp_down.rotation);
          if (!r.ok()) return r;
          r = xe::gemv::moe_expert_matvec_f32(exec_, moe.w_exp_down, state_.moe_expert_ids_dev,
                                              slot, state_.moe_gate_dev, state_.moe_out_dev);
          if (!r.ok()) return r;
          r = xe::seq::weighted_accum(exec_, state_.moe_out_dev, state_.moe_expert_weights_dev,
                                      slot, state_.y_sub_dev, D);
          if (!r.ok()) return r;
        }
      } else if (T == 1u) {
        r = xe::gemv::moe_swiglu_decode(exec_, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down,
                                        state_.moe_expert_ids_dev, state_.moe_expert_weights_dev,
                                        cfg.num_experts_per_tok, state_.mixed_dev,
                                        state_.moe_gate_dev, state_.moe_up_dev, state_.moe_out_dev,
                                        state_.y_sub_dev);
      } else {
        // Batched T > 1 prefill: O(1) launches even when moe.w_exp_down.rotation.enabled()
        // via single-launch `fwht512_f16_in_f32` inside `xe::gemm::moe_swiglu_prefill`.
        r = xe::gemm::moe_swiglu_prefill(exec_, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down,
                                         state_.moe_expert_ids_dev, state_.moe_expert_weights_dev,
                                         T, cfg.num_experts_per_tok, state_.mixed_dev,
                                         state_.moe_gate_dev, state_.moe_up_dev, state_.moe_out_dev,
                                         state_.y_sub_dev);
      }
      if (!r.ok()) return r;

      runtime::profile_stage("moe_shared");
      // Always-active Shared Expert: share one prep_a across gate+up when supported (e.g. W6_XE zp).
      bool sh_shared_ran = false;
      {
        const xe::QuantMatrixView ws[2] = {moe.w_sh_gate, moe.w_sh_up};
        float* const cs[2] = {state_.moe_gate_dev, state_.moe_up_dev};
        r = try_shared_a_i8_bus(ws, cs, 2u, T, use_sh_w4a16, ffn_trunk_rot.enabled(),
                                sh_shared_ran);
        if (!r.ok()) return r;
      }
      if (!sh_shared_ran) {
        if (use_sh_w4a16) {
          r = xe::gemm::prep_a_f16(exec_, state_.mixed_dev, state_.mixed_f16_dev, T, D, D_pad);
          if (!r.ok()) return r;
        }
        r = linear_op_f16_or_f32(exec_, moe.w_sh_gate, state_.mixed_dev, state_.mixed_f16_dev,
                                 state_.moe_gate_dev, T, D_pad, use_sh_w4a16);
        if (!r.ok()) return r;
        r = linear_op_f16_or_f32(exec_, moe.w_sh_up, state_.mixed_dev, state_.mixed_f16_dev,
                                 state_.moe_up_dev, T, D_pad, use_sh_w4a16);
        if (!r.ok()) return r;
      }
    }
    if (!hetero_moe) {
      r = mark_ts();  // end moe+sh_gu / start swiglu_mul
      if (!r.ok()) return r;
      r = xe::seq::swiglu_mul(exec_, state_.moe_gate_dev, state_.moe_up_dev, state_.moe_gate_dev,
                              T * cfg.shared_expert_intermediate_size);
      if (!r.ok()) return r;
      if (capture_imatrix) {
        r = capture_imatrix_site(ImatrixSite::kShexpDownIn, l, state_.moe_gate_dev, T,
                                 cfg.shared_expert_intermediate_size);
        if (!r.ok()) return r;
      }
      r = mark_ts();  // end swiglu_mul / start sh_down
      if (!r.ok()) return r;
      // Site (b): optional online FP32 FWHT_512 on shared expert down_proj input.
      if (moe.w_sh_down.rotation.enabled()) {
        r = xe::seq::fwht_transform_f32(exec_, state_.moe_gate_dev, state_.moe_gate_dev, T,
                                        cfg.shared_expert_intermediate_size,
                                        moe.w_sh_down.rotation);
        if (!r.ok()) return r;
      }
      r = linear_op(exec_, moe.w_sh_down, state_.moe_gate_dev, state_.moe_out_dev, T);
      if (!r.ok()) return r;
      r = mark_ts();  // end sh_down / start sh_gate_add
      if (!r.ok()) return r;
      r = xe::seq::shared_expert_gate_add(exec_, state_.mixed_dev, moe.w_sh_gate_scalar,
                                          state_.moe_out_dev, state_.y_sub_dev, T, D);
      if (!r.ok()) return r;
      r = mark_ts();  // end sh_gate_add / start hc_post_ffn
      if (!r.ok()) return r;
    }

    if (dump_out) {
      if (l == L - 1u) {
        // llama.cpp slices final layer FFN output to last token only
        r = capture_dev("ffn_out-" + std::to_string(l),
                        state_.y_sub_dev + static_cast<size_t>(T - 1u) * D, {D, 1, 1, 1});
      } else {
        r = capture_dev("ffn_out-" + std::to_string(l), state_.y_sub_dev, {D, T, 1, 1});
      }
      if (!r.ok()) return r;
    }

    // 2f. Post-FFN Hyper-Connection combine. Explicit at the end of each layer group
    // (`l + 1u >= l_end`, so only `res_hc_dev` is live between groups), after the final
    // layer (`L - 1`), and before `ple_layer_id`.
    const bool is_eagle3_tap =
        need_eagle3_taps &&
        (l == eagle3_taps[0] || l == eagle3_taps[1] || l == eagle3_taps[2]);
    const bool combine_explicit =
        use_superchunk || is_eagle3_tap || hetero_moe || (l + 1u >= l_end) ||
        xe::hc_post_ffn_combine_is_explicit(l, L, use_ple, cfg.ple_layer_id);
    runtime::profile_stage("hc_ffn");
    if (combine_explicit) {
      r = xe::seq::hc_combine(exec_, state_.res_hc_dev, state_.y_sub_dev, state_.inject_dev, T, HC,
                              D);
      if (!r.ok()) return r;
      if (hetero_moe) {
        // Exact linear residual fusion of FP32 CPU partial expert sum into 4-stream res_hc_dev!
        r = xe::seq::hc_combine(exec_, state_.res_hc_dev, state_.moe_out_dev, state_.inject_dev, T,
                                HC, D);
        if (!r.ok()) return r;
      }
    }
    prev_combined_explicit = combine_explicit;
    r = mark_ts();  // end layer
    if (!r.ok()) return r;

    if (is_eagle3_tap) {
      auto sr = ctx_.submit_and_sync();
      if (!sr.ok()) return sr;
      for (uint32_t ti = 0u; ti < 3u; ++ti) {
        if (l == eagle3_taps[ti]) {
          if (eagle3_prefill_tap_bufs_[ti].size() < static_cast<size_t>(T) * FLAT) {
            eagle3_prefill_tap_bufs_[ti].resize(static_cast<size_t>(T) * FLAT);
          }
          sr = allocator_.download_from_device(eagle3_prefill_tap_bufs_[ti].data(),
                                               state_.res_hc_dev,
                                               static_cast<size_t>(T) * FLAT * sizeof(float));
          if (!sr.ok()) return sr;
          eagle3_prefill_tap_valid_[ti] = true;
        }
      }
      sr = ctx_.reset_cmd_list();
      if (!sr.ok()) return sr;
      if (eagle3_prefill_tap_valid_[0] && eagle3_prefill_tap_valid_[1] &&
          eagle3_prefill_tap_valid_[2]) {
        const size_t aux_elems = static_cast<size_t>(T) * 3u * D;
        if (eagle3_aux_scratch_.size() < aux_elems) eagle3_aux_scratch_.resize(aux_elems);
        for (uint32_t t = 0u; t < T; ++t) {
          compute_backbone_aux_tap(
              eagle3_prefill_tap_bufs_[0].data() + static_cast<size_t>(t) * FLAT,
              eagle3_prefill_tap_bufs_[1].data() + static_cast<size_t>(t) * FLAT,
              eagle3_prefill_tap_bufs_[2].data() + static_cast<size_t>(t) * FLAT, D,
              eagle3_aux_scratch_.data() + static_cast<size_t>(t) * 3u * D);
        }
        if (eagle3_trace_sink_ != nullptr) {
          const size_t base = eagle3_trace_sink_->aux_f16.size();
          eagle3_trace_sink_->aux_f16.resize(base + aux_elems);
          for (size_t i = 0u; i < aux_elems; ++i) {
            eagle3_trace_sink_->aux_f16[base + i] = eagle3_f32_to_f16(eagle3_aux_scratch_[i]);
          }
        }
        if (mtp_runner_.eagle3_loaded()) {
          auto pr = mtp_runner_.push_eagle3_aux(eagle3_aux_scratch_.data(), T, pos0);
          if (!pr.ok()) return pr;
        }
        eagle3_prefill_tap_valid_ = {false, false, false};
      }
    }

    if (dump_out && combine_explicit) {
      if (l + 1u == L) {
        r = capture_dev("l_last-" + std::to_string(l),
                        state_.res_hc_dev + static_cast<size_t>(T - 1u) * FLAT, {D, HC, 1, 1});
      } else {
        r = capture_dev("l_last-" + std::to_string(l), state_.res_hc_dev, {D, HC, T, 1});
      }
      if (!r.ok()) return r;
    }
  }

  // 3. Final head collapse (no separate output_norm) -> lm_head -> logits (last token only)
  if (chunk_completes && compute_logits) {
    const float* last_res_hc = state_.res_hc_dev + static_cast<size_t>(T - 1u) * FLAT;
    if (dump_out) {
      r = capture_dev("h_nextn", last_res_hc, {FLAT, 1, 1, 1});
      if (!r.ok()) return r;
    }

    runtime::profile_stage("lm_head");
    r = run_hc_mix(weights_.hc_head(), last_res_hc, 1u, /*with_inject=*/false);
    if (!r.ok()) return r;
    if (dump_out) {
      r = capture_dev("result_norm", state_.mixed_dev, {D, 1, 1, 1});
      if (!r.ok()) return r;
    }
    if (eagle3_trace_sink_ != nullptr && eagle3_trace_gen_step_) {
      auto sr = ctx_.submit_and_sync();
      if (!sr.ok()) return sr;
      if (eagle3_gh_scratch_.size() < D) eagle3_gh_scratch_.resize(D);
      sr = allocator_.download_from_device(eagle3_gh_scratch_.data(), state_.mixed_dev,
                                           D * sizeof(float));
      if (!sr.ok()) return sr;
      sr = ctx_.reset_cmd_list();
      if (!sr.ok()) return sr;
      const size_t base = eagle3_trace_sink_->gen_hidden_f16.size();
      eagle3_trace_sink_->gen_hidden_f16.resize(base + D);
      for (uint32_t i = 0u; i < D; ++i) {
        eagle3_trace_sink_->gen_hidden_f16[base + i] = eagle3_f32_to_f16(eagle3_gh_scratch_[i]);
      }
    }
    r = mark_ts();  // end head_hc / start lm_head
    if (!r.ok()) return r;

    r = xe::gemv::matvec_f32(exec_, weights_.lm_head(), state_.mixed_dev, state_.logits_dev);
    if (!r.ok()) return r;
    if (dump_out) {
      r = capture_dev("result_output", state_.logits_dev, {cfg.vocab_size, 1, 1, 1});
      if (!r.ok()) return r;
    }
    if (use_prefill_cl) {
      r = prefill_cl_.append_memcpy(state_.logits_host(), state_.logits_dev,
                                    static_cast<size_t>(cfg.vocab_size) * sizeof(float));
      if (!r.ok()) return r;
      if (mtp_runner_.is_ready()) {
        r = prefill_cl_.append_memcpy(mtp_runner_.h_backbone_last_dev(), last_res_hc,
                                      static_cast<size_t>(FLAT) * sizeof(float));
        if (!r.ok()) return r;
      }
    }
    r = mark_ts();  // end lm_head+copy
    if (!r.ok()) return r;
  }

  auto commit_chunk_completion = [&]() {
    if (!chunk_completes) return;
    if (full_history_override != nullptr) {
      auto& h = state_.token_history();
      if (h.size() > pos0) h.resize(pos0);
      h.insert(h.end(), tokens, tokens + T);
    } else {
      hist_guard.active = false;
    }
    state_.set_seq_len(pos0 + T);
    fill_mtp_prompt_kv();
    if (mtp_runner_.dflash2_attached() && dflash2_chunk_g1 > dflash2_chunk_g0) {
      auto dr = mtp_runner_.dflash2_finish_prefill(dflash2_chunk_g0,
                                                  dflash2_chunk_g1 - dflash2_chunk_g0);
      if (!dr.ok()) {
        std::fprintf(stderr,
                     "[arcjet-dflash2] WARNING: prefill tap ingest failed (%s); disabling DFlash2\n",
                     dr.message().c_str());
        mtp_runner_.detach_dflash2_provider();
      }
    }
    if (compute_logits && mtp_runner_.is_ready()) {
      mtp_runner_.set_mtp_seq_len((pos0 + T > 0u) ? (pos0 + T - 1u) : 0u);
    }
  };

  if (use_prefill_cl) {
    r = prefill_cl_.close();
    if (!r.ok()) {
      exec_.cmd_list = ctx_.primary_cmd_list();
      return r;
    }
    r = prefill_cl_.execute_async();
    if (!r.ok()) {
      exec_.cmd_list = ctx_.primary_cmd_list();
      return r;
    }
    if (async_ple_single_cl) {
      r = engram_.wait_ready();
      engram_in_flight = false;
      if (!r.ok()) {
        (void)prefill_engram_event_.signal_from_host();
        (void)prefill_cl_.wait_complete();
        exec_.cmd_list = ctx_.primary_cmd_list();
        return r;
      }
      r = prefill_engram_event_.signal_from_host();
      if (!r.ok()) {
        (void)prefill_cl_.wait_complete();
        exec_.cmd_list = ctx_.primary_cmd_list();
        return r;
      }
    }
    r = prefill_cl_.wait_complete();
    exec_.cmd_list = ctx_.primary_cmd_list();
    if (!r.ok()) return r;

    commit_chunk_completion();
    if (chunk_completes && compute_logits && dump_out == nullptr &&
        !two_level_outliers_calibrated_ && weights_.has_two_level_lm_head_cpu()) {
      maybe_calibrate_two_level_outliers(T);
    }
    const auto t_wall1 = std::chrono::steady_clock::now();

    if (chunk_completes && compute_logits && logits_out) {
      logits_out->assign(state_.logits_host(), state_.logits_host() + cfg.vocab_size);
    }

    if (prof_out != nullptr && ts_slots.size() >= 2) {
      size_t k = 0;
      auto next_dur = [&]() -> double {
        if (k + 1 >= ts_slots.size()) return 0.0;
        const double d = profiler.elapsed_us(ts_slots[k], ts_slots[k + 1]);
        ++k;
        return d;
      };
      prof_out->host_wall_us +=
          std::chrono::duration<double, std::micro>(t_wall1 - t_wall0).count();
      prof_out->gpu_total_us += profiler.elapsed_us(ts_slots.front(), ts_slots.back());
      if (l_begin == 0u) {
        prof_out->embed_and_hc_init_us += next_dur();
      }
      for (uint32_t l = l_begin; l < l_end; ++l) {
        if (use_ple && l == cfg.ple_layer_id) {
          ++k;
          prof_out->engram_wait_and_copy_us += next_dur();
          prof_out->engram_compute_us += next_dur();
        }
        ++k;
        auto read_attn_ts = [&]() {
          if (!weights_.layers()[l].is_qsa) {
            prof_out->deltanet_gemm_us += next_dur();
            prof_out->deltanet_seq_us += next_dur();
            prof_out->deltanet_gemm_us += next_dur();
          } else {
            prof_out->qsa_gemm_us += next_dur();
            const double prep = next_dur();
            const double score = next_dur();
            const double select = next_dur();
            const double attn = next_dur();
            prof_out->qsa_prep_us += prep;
            prof_out->qsa_idx_score_us += score;
            prof_out->qsa_idx_select_us += select;
            prof_out->qsa_attn_us += attn;
            prof_out->qsa_seq_us += prep + score + select + attn;
            prof_out->qsa_gemm_us += next_dur();
          }
        };
        if (use_superchunk) {
          for (uint32_t m_off = 0u; m_off < T; m_off += kMicroChunk) {
            prof_out->hc_norm_and_gemm_us += next_dur();  // micro hc_attn
            read_attn_ts();
            prof_out->hc_norm_and_gemm_us += next_dur();  // micro hc_combine
          }
          prof_out->hc_norm_and_gemm_us += next_dur();    // full super-chunk hc_ffn
        } else {
          prof_out->hc_norm_and_gemm_us += next_dur();
          read_attn_ts();
          prof_out->hc_norm_and_gemm_us += next_dur();
        }
        prof_out->moe_gemm_us += next_dur();
        prof_out->moe_seq_us += next_dur();
        prof_out->moe_gemm_us += next_dur();
        prof_out->moe_seq_us += next_dur();
        prof_out->moe_gemm_us += next_dur();
        prof_out->moe_seq_us += next_dur();
        prof_out->hc_norm_and_gemm_us += next_dur();
      }
      if (chunk_completes && compute_logits) {
        prof_out->hc_norm_and_gemm_us += next_dur();
        prof_out->lm_head_us += next_dur();
      }
    }
    return Result<void>::Ok();
  }

  r = ctx_.submit_and_sync();
  if (!r.ok()) return r;

  commit_chunk_completion();
  if (chunk_completes && compute_logits && dump_out == nullptr &&
      !two_level_outliers_calibrated_ && weights_.has_two_level_lm_head_cpu()) {
    maybe_calibrate_two_level_outliers(T);
  }

  if (chunk_completes && compute_logits && logits_out) {
    r = allocator_.download_from_device(state_.logits_host(), state_.logits_dev,
                                        static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    if (!r.ok()) return r;
    logits_out->assign(state_.logits_host(), state_.logits_host() + cfg.vocab_size);
  }

  return Result<void>::Ok();
}

void Qwen4Runner::maybe_calibrate_two_level_outliers(uint32_t T) {
  if (two_level_outliers_calibrated_ || !weights_.has_two_level_lm_head_cpu() ||
      !ctx_.is_initialized() || T == 0u) {
    return;
  }
  const auto& cfg = weights_.config();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t LR = cfg.hc_lowrank;
  constexpr uint32_t kMinCalibTokens = 32u;
  const uint32_t n_take = two_level_calib_take_rows(T, state_.max_chunk(), state_.gate_hc_rows());
  if (n_take >= kMinCalibTokens) {
    // 1-shot empirical top-32 outlier calibration from the first prompt chunk's final hidden rows!
    // v1.8 Re-Review 2 (#1): cap n_take <= gate_hc_rows (63 under hc_fuse_up=1) and collapse into
    // idle `state_.y_sub_dev` so `state_.mixed_dev[0..D)` (token T-1) stays completely untouched!
    if (!ctx_.reset_cmd_list().ok()) return;
    xe::XeExecContext cal_exec = exec_;
    cal_exec.cmd_list = ctx_.primary_cmd_list();
    cal_exec.auto_barrier = true;
    const auto& hc = weights_.hc_head();
    auto r = xe::seq::grouped_rms_norm(cal_exec, state_.res_hc_dev, hc.w_norm, state_.x_norm_dev,
                                       n_take, HC, D, cfg.rms_norm_eps);
    if (r.ok()) {
      const auto& w_dn = hc.fused_down_inject ? hc.w_down_inject : hc.w_down;
      r = xe::gemm::matmul_f32(cal_exec, w_dn, state_.x_norm_dev, state_.down_inject_dev, n_take);
    }
    if (r.ok()) {
      const uint32_t row_stride = hc.fused_down_inject ? hc.w_down_inject.rows : LR;
      r = xe::seq::hc_down_silu_split(cal_exec, state_.down_inject_dev, state_.lo_dev, nullptr,
                                      n_take, LR, HC, row_stride);
    }
    if (r.ok()) {
      r = xe::gemm::matmul_f32(cal_exec, hc.w_up, state_.lo_dev, state_.gate_hc_dev, n_take);
    }
    if (r.ok()) {
      r = xe::seq::hc_mix_collapse(cal_exec, state_.x_norm_dev, state_.gate_hc_dev,
                                   state_.y_sub_dev, n_take, HC, D);
    }
    if (r.ok()) r = ctx_.submit_and_sync();
    if (!r.ok()) return;

    two_level_calib_samples_.resize(static_cast<size_t>(n_take) * D);
    if (!allocator_.download_from_device(two_level_calib_samples_.data(), state_.y_sub_dev,
                                         two_level_calib_samples_.size() * sizeof(float))
             .ok()) {
      return;
    }
    if (weights_.recalibrate_two_level_lm_head_outliers(two_level_calib_samples_.data(), n_take)
            .ok()) {
      two_level_outliers_calibrated_ = true;
      std::vector<float>().swap(two_level_calib_samples_);
      two_level_calib_count_ = 0u;
      decode_graph_.invalidate_recorded();
      mtp_runner_.invalidate_graphs();
    }
    return;
  }

  // Short-prompt accumulator: append the already-computed `state_.mixed_dev[0]` row until >= 32.
  const size_t base = static_cast<size_t>(two_level_calib_count_) * D;
  two_level_calib_samples_.resize(base + D);
  if (!allocator_.download_from_device(two_level_calib_samples_.data() + base, state_.mixed_dev,
                                       static_cast<size_t>(D) * sizeof(float))
           .ok()) {
    two_level_calib_samples_.resize(base);
    return;
  }
  ++two_level_calib_count_;
  if (two_level_calib_count_ >= kMinCalibTokens) {
    if (weights_.recalibrate_two_level_lm_head_outliers(two_level_calib_samples_.data(),
                                                        two_level_calib_count_)
            .ok()) {
      two_level_outliers_calibrated_ = true;
      std::vector<float>().swap(two_level_calib_samples_);
      two_level_calib_count_ = 0u;
      decode_graph_.invalidate_recorded();
      mtp_runner_.invalidate_graphs();
    }
  }
}

// ============================================================================
// Pack validation (ticket 31): run before a running model is unloaded for another one
// ============================================================================

namespace {

Result<void> validate_qwen4_pack(const LoadOptions& opts) {
  if (opts.model_path.empty()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "empty model_path");
  }
  pack::ArcjetReader reader;
  auto r = reader.open(opts.model_path);
  if (!r.ok()) {
    return Result<void>::Err(r.error(), "'" + opts.model_path + "' is not a usable .arcjet pack: " +
                                            r.message());
  }
  if (reader.config().arch_id != Qwen4Config::arch_id) {
    std::ostringstream oss;
    oss << "'" << opts.model_path << "' is a pack for another architecture (arch_id="
        << reader.config().arch_id << ", this engine runs " << Qwen4Config::arch_id << ")";
    return Result<void>::Err(ErrorCode::CORRUPT_FORMAT, oss.str());
  }
  if (!opts.engram_path.empty()) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(opts.engram_path, ec)) {
      return Result<void>::Err(ErrorCode::IO_ERROR,
                               "Engram file '" + opts.engram_path + "' is not readable");
    }
  }
  return Result<void>::Ok();
}

}  // namespace

// ============================================================================
// InferenceEngine adapter for `arcjet-server`
// ============================================================================

class Qwen4InferenceEngine final : public InferenceEngine {
 public:
  // v1.9 (ADR-0008): default 12 resident conversation slots (ARCJET_KV_SLOTS overrides in 1..64).
  static constexpr uint32_t kDefaultConversationSlots = 12u;
  explicit Qwen4InferenceEngine(std::shared_ptr<runtime::ZeDeviceSession> session = nullptr)
      : dev_(session ? std::move(session) : std::make_shared<runtime::ZeDeviceSession>()),
        runner_(std::make_unique<Qwen4Runner>(*dev_)) {}

  ~Qwen4InferenceEngine() override { drop_all_sequences(); }

  /// Ticket 31: cheap check that `opts.model_path` is a usable Qwen4 pack, before anything running
  /// is touched. `ArcjetReader::open` verifies the header and directory checksums and that every
  /// arena lies inside the file (a truncated download fails here); no payload is read.
  Result<void> validate_model(const LoadOptions& opts) override {
    return validate_qwen4_pack(opts);
  }

  Result<void> swap_model(const LoadOptions& opts) override {
    if (!runner_ || !runner_->is_loaded()) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED, "Qwen4Engine: no loaded model to swap");
    }
    // Enforce engine_iface.h contract: on ErrorCode::UNSUPPORTED (or option validation error),
    // return BEFORE running deferred captures or dropping active sequence contexts.
    auto elig = runner_->check_swap_weights_in_place(opts);
    if (!elig.ok()) return elig;

    run_pending_capture("swap");
    drop_all_sequences();

    auto r = runner_->swap_weights_in_place(opts);
    if (!r.ok()) return r;
    drop_all_sequences();
    cur_->last_logits.clear();
    cur_->pending_token = 0;
    cur_->has_pending_token = false;
    cur_->pending_mtp_tokens.clear();
    mtp_emitted_scratch_.clear();
    cur_->decode_tokens = 0;
    cur_->grammar_redraws = 0;
    cur_->decode_elapsed_s = 0.0;
    cur_->request_mtp_line_printed = false;
    cur_->stats = EngineStats{};
    cur_->stats.slots = runner_->slot_stats();
    cur_->stats.resident_device_bytes = runner_->resident_device_bytes();
    cur_->stats.mem_available_bytes = runtime::query_host_mem_available_bytes();
    sync_lookup_stats(cur_->stats);
    return Result<void>::Ok();
  }

  void set_idle_abort_callback(std::function<bool()> should_abort) override {
    std::lock_guard<std::mutex> lk(idle_abort_mu_);
    idle_abort_cb_ = std::move(should_abort);
  }

  void notify_incoming_request() noexcept override {
    incoming_req_epoch_.fetch_add(1u, std::memory_order_release);
  }

  Result<void> load(const LoadOptions& opts) override {
    if (runner_->is_loaded()) {
      return Result<void>::Err(
          ErrorCode::INVALID_ARGUMENT,
          "Qwen4Engine: a model is already loaded; unload() it before loading another");
    }
    auto r = runner_->load(opts);
    if (!r.ok()) {
      // A half-built runner is never reused: destroy it (every component frees what it allocated)
      // and keep a fresh, unloaded one so the engine stays in a well-defined state.
      const ReleaseReport rep = discard_runner("load failed");
      if (!rep.error.empty()) {
        return Result<void>::Err(r.error(), r.message() + "; and cleaning up after it failed: " + rep.error);
      }
      return r;
    }
    cur_->stats = EngineStats{};
    // Ticket 32a (ADR-0005): conversation slots in the KV pool. ARCJET_KV_SLOTS = how many
    // conversations stay resident (default 8); 1 = off (one conversation owns the whole pool).
    {
      uint32_t slots = kDefaultConversationSlots;
      if (const char* e = std::getenv("ARCJET_KV_SLOTS"); e != nullptr && e[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(e, &end, 10);
        if (end != e && *end == '\0' && v >= 1ul && v <= 64ul) {
          slots = static_cast<uint32_t>(v);
        } else {
          std::fprintf(stderr, "[arcjet-slot] WARNING: invalid ARCJET_KV_SLOTS='%s' (1..64); using %u\n", e,
                       slots);
        }
      }
      runner_->enable_conversation_slots(slots);
      std::fprintf(stderr, "[arcjet-slot] conversation slots: %s max=%u pool_rows=%llu binding=%s\n",
                   slots > 1u ? "on" : "off", slots,
                   static_cast<unsigned long long>(runner_->slot_stats().pool_rows),
                   runner_->slot_stats().binding);
    }
    cur_->stats.slots = runner_->slot_stats();
    cur_->stats.resident_device_bytes = runner_->resident_device_bytes();
    cur_->stats.mem_available_bytes = runtime::query_host_mem_available_bytes();
    sync_lookup_stats(cur_->stats);
    return Result<void>::Ok();
  }

  /// Ticket 31: free the model completely (device arenas, KV/state, graphs, Engram mapping and
  /// threads, RAM prefix checkpoints, SSD-cache writer after it drained) so another model can be
  /// loaded in the same process. Idempotent. The device context and loaded kernels stay (see
  /// `runtime::ZeDeviceSession`). Call only while no request is running.
  Result<void> unload() override {
    run_pending_capture("unload");  // ticket 32a: a deferred capture is written before the model goes
    drop_all_sequences();            // ticket 32b: the server drains first; free any parked copies
    // Frees the model and waits for the memory to come back. A device call that failed on the way is
    // reported (after the host-side state below is cleaned too): the caller must not load another
    // model on an engine that could not confirm it is clean.
    const ReleaseReport rep = discard_runner("unload");
    // Per-model host state of the engine adapter itself.
    cur_->last_logits = std::vector<float>();
    cur_->pending_token = 0;
    cur_->has_pending_token = false;
    cur_->pending_mtp_tokens.clear();
    mtp_emitted_scratch_ = std::vector<uint32_t>();
    cur_->decode_tokens = 0;
    cur_->grammar_redraws = 0;
    cur_->decode_elapsed_s = 0.0;
    cur_->request_mtp_line_printed = false;
    cur_->stats = EngineStats{};
    if (!rep.error.empty()) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "unload could not finish cleanly: " + rep.error);
    }
    return Result<void>::Ok();
  }

  Result<void> prefill(const std::vector<uint32_t>& tokens) override {
    if (!runner_->is_loaded()) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Engine not loaded");
    }
    if (tokens.empty()) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Empty prompt tokens");
    }
    log_and_reset_request_mtp_stats();
    cur_->has_pending_token = false;
    cur_->pending_mtp_tokens.clear();
    cur_->decode_tokens = 0;
    cur_->grammar_redraws = 0;
    cur_->decode_elapsed_s = 0.0;

    const auto t0 = std::chrono::steady_clock::now();
    auto r = runner_->forward_tokens(tokens.data(), static_cast<uint32_t>(tokens.size()),
                                    cur_->last_logits);
    const auto t1 = std::chrono::steady_clock::now();
    if (!r.ok()) return r;

    const double secs = std::chrono::duration<double>(t1 - t0).count();
    cur_->stats.prompt_tokens = tokens.size();
    cur_->stats.cached_prompt_tokens = 0;
    cur_->stats.ssd.cached_tokens = 0;
    cur_->stats.completion_tokens = 0;
    cur_->stats.pp_tok_s = (secs > 0.0) ? (static_cast<double>(tokens.size()) / secs) : 0.0;
    cur_->stats.tg_tok_s = 0.0;
    cur_->stats.resident_device_bytes = runner_->resident_device_bytes();
    cur_->stats.mem_available_bytes = runtime::query_host_mem_available_bytes();
    sync_lookup_stats(cur_->stats);
    return Result<void>::Ok();
  }

  Result<void> prefill_cached_with_budget(const std::vector<uint32_t>& tokens,
                                          const std::vector<uint32_t>& checkpoint_hints,
                                          uint32_t max_new_tokens) override {
    runner_->set_next_request_budget(max_new_tokens);
    return prefill_cached(tokens, checkpoint_hints);
  }

  Result<void> prefill_cached(const std::vector<uint32_t>& tokens,
                              const std::vector<uint32_t>& checkpoint_hints) override {
    // One call, chunks back to back (tools, warm-up, a server without interleaving): the same code
    // as the chunked path, without marking the slot busy (no end_sequence will follow).
    auto rb = begin_prefill(tokens, checkpoint_hints, /*track_busy=*/false);
    if (!rb.ok()) return Result<void>::Err(rb.error(), rb.message());
    uint32_t left = rb.value();
    while (left > 0u) {
      auto rc = prefill_continue();
      if (!rc.ok()) return Result<void>::Err(rc.error(), rc.message());
      left = rc.value();
    }
    return Result<void>::Ok();
  }

  // ---- Ticket 32b + v1.9: up to max_slots requests in flight (`B=12` default) ----
  uint32_t max_concurrent_sequences() const override {
    const SlotStats st = runner_->slot_stats();
    return (st.enabled && st.max_slots > 1u) ? st.max_slots : 1u;
  }

  Result<void> activate_sequence(uint64_t seq) override {
    if (seq == cur_id_) return Result<void>::Ok();
    // Park the request using the engine now when it is still in flight (an ended one leaves nothing).
    if (cur_->in_flight && cur_->track_busy && runner_->is_loaded()) {
      const auto t0 = std::chrono::steady_clock::now();
      auto r = runner_->park_sequence(&cur_->parked,
                                      &cur_->partial_res_hc_dev,
                                      &cur_->partial_res_hc_cap_bytes,
                                      &cur_->partial_res_hc_valid_bytes);
      if (!r.ok()) return r;
      park_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    SeqCtx* target = nullptr;
    if (seq == 0u) {
      target = &idle_ctx_;
    } else {
      auto it = seqs_.find(seq);
      if (it == seqs_.end()) it = seqs_.emplace(seq, std::make_unique<SeqCtx>()).first;
      target = it->second.get();
    }
    if (target->parked.parked) {
      if (target->slot_tail_trimmed) {
        target->parked.recurrent_trimmed = true;
      }
      const auto t0 = std::chrono::steady_clock::now();
      const bool restore_partial =
          (target->partial_res_hc_valid_bytes > 0u && target->parked.prefill.active &&
           target->parked.prefill.layer_cursor > 0u);
      auto r = runner_->unpark_sequence(
          target->parked,
          restore_partial ? target->partial_res_hc_dev : nullptr,
          restore_partial ? target->partial_res_hc_valid_bytes : 0u);
      if (!r.ok()) {
        if (cur_->parked.parked) {
          // Review fix: the request using the engine until now may already be parked; leaving it as the
          // current one would let its next turn skip the unpark and run on another request's state.
          // The engine belongs to nobody now: every request continues through a full unpark.
          cur_ = &idle_ctx_;
          cur_id_ = 0u;
        }
        return r;
      }
      target->partial_res_hc_valid_bytes = 0u;
      unpark_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      ++switches_;
    }
    cur_ = target;
    cur_id_ = seq;
    return Result<void>::Ok();
  }

  void end_sequence(uint64_t seq) override {
    if (seq == 0u) return;
    auto it = seqs_.find(seq);
    if (it == seqs_.end()) return;
    SeqCtx* c = it->second.get();
    const uint32_t discarded = discard_unconsumed_pending_mtp_tokens(c->pending_mtp_tokens);
    if (discarded > 0u) {
      trim_pending_mtp_tail(*c, discarded);
    }
    if (c == cur_) {
      if (c->in_flight && c->track_busy && runner_->is_loaded()) {
        if (runner_->has_partial_layer_group()) {
          runner_->abort_partial_layer_group();
        }
        runner_->end_bound_sequence();
        // V08: a cancelled partial prompt of a picture conversation stays reusable: its rows are
        // keyed by its own spans, so only a request with the same picture at the same position
        // continues them (finish_request_slot still writes no checkpoint and no SSD entry for it).
        runner_->finish_request_slot();
      }
      runner_->free_parked(c->parked);
      runner_->free_partial_layer_res_hc(c->partial_res_hc_dev, c->partial_res_hc_cap_bytes,
                                         c->partial_res_hc_valid_bytes);
      // Keep the finished request's numbers readable (/health, refresh after the request).
      idle_ctx_.stats = c->stats;
      cur_ = &idle_ctx_;
      cur_id_ = 0u;
    } else if (runner_->is_loaded()) {
      if (c->parked.parked) {
        runner_->end_parked_sequence(c->parked);
      } else {
        runner_->free_parked(c->parked);
      }
      runner_->free_partial_layer_res_hc(c->partial_res_hc_dev, c->partial_res_hc_cap_bytes,
                                         c->partial_res_hc_valid_bytes);
    }
    seqs_.erase(it);
  }

  void set_next_request_context_cap(uint32_t max_context_tokens) override {
    cur_->context_cap_rows = max_context_tokens;
  }

  // V07: pictures of the next request.
  std::string picture_refusal() const override {
    return runner_->is_loaded() ? runner_->vision_refusal_reason() : "no model is loaded";
  }
  Result<void> set_next_request_vision(const vision::VisionInput& pictures) override {
    if (!runner_->is_loaded()) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Engine not loaded");
    }
    runner_->set_vision_input(pictures);
    return Result<void>::Ok();
  }

  Result<uint32_t> prefill_begin(const std::vector<uint32_t>& tokens,
                                 const std::vector<uint32_t>& checkpoint_hints,
                                 uint32_t max_new_tokens) override {
    runner_->set_next_request_budget(max_new_tokens);
    return begin_prefill(tokens, checkpoint_hints, /*track_busy=*/cur_ != &idle_ctx_);
  }

  Result<uint32_t> prefill_continue() override {
    using R = Result<uint32_t>;
    if (!runner_->prefill_in_progress()) return R::Ok(0u);
    const auto t0 = std::chrono::steady_clock::now();
    auto r = runner_->prefill_continue(cur_->last_logits);
    cur_->prefill_secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (runner_->prefill_layer_cursor() == 0u && cur_->partial_res_hc_dev != nullptr) {
      runner_->free_partial_layer_res_hc(cur_->partial_res_hc_dev, cur_->partial_res_hc_cap_bytes,
                                         cur_->partial_res_hc_valid_bytes);
    }
    if (!r.ok()) return r;
    if (r.value() == 0u) finish_prefill_stats();
    return r;
  }

  uint32_t prefill_chunk_tokens() const override { return runner_->max_prefill_chunk(); }

  void set_prefill_chunk_cap(uint32_t max_tokens) noexcept override {
    runner_->set_prefill_chunk_cap(max_tokens);
  }

  uint32_t max_batch_decode_size() const override {
    if (!runner_->batched_decode_ready()) return 1u;
    return std::min<uint32_t>(max_concurrent_sequences(), Qwen4MtpRunner::kMaxBatchRows);
  }

  /// Ticket 02 (v1.6): verified MTP burst tokens still buffered on the host for `seq_id`.
  uint32_t pending_burst_tokens(uint64_t seq_id) const override {
    if (seq_id == 0u) return 0u;
    auto it = seqs_.find(seq_id);
    if (it == seqs_.end() || !it->second) return 0u;
    return static_cast<uint32_t>(it->second->pending_mtp_tokens.size());
  }

  double sequence_copy_hot_rate(uint64_t seq_id, const GenerationRequest& req) override {
    if (!runner_->is_loaded() || seq_id == 0u) return 0.0;
    auto it = seqs_.find(seq_id);
    if (it == seqs_.end()) return 0.0;
    SeqCtx* c = it->second.get();
    if (!c->has_pending_token || !c->pending_mtp_tokens.empty()) return 0.0;
    if (c != cur_ && !c->parked.parked) return 0.0;
    return runner_->sequence_copy_hot_rate((c == cur_) ? nullptr : &c->parked, c->pending_token, req);
  }

  Result<void> decode_batch(const BatchDecodeItem* items,
                            uint32_t count,
                            BatchDecodeResult* out) override {
    if (!runner_->is_loaded()) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Engine not loaded");
    }
    if (items == nullptr || out == nullptr || count == 0u || count > Qwen4MtpRunner::kMaxBatchRows) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "decode_batch: bad arguments");
    }

    struct GpuRow {
      uint32_t orig_idx = 0;
      uint64_t seq_id = 0;
      SeqCtx* ctx = nullptr;
      const GenerationRequest* req = nullptr;
    };
    GpuRow gpu_rows[Qwen4MtpRunner::kMaxBatchRows];
    uint32_t gpu_orig_idx[Qwen4MtpRunner::kMaxBatchRows] = {};
    uint32_t gpu_count = 0u;

    // v2.0 vision drafting: batched decode and batched speculative decode run per-row *_mrope
    // kernels on picture rows alongside untouched legacy kernels on text rows, up to the bounded
    // USM_Host pool_pos3 budget; any excess picture rows spill cleanly to solo MTP decode_step.
    bool row_picture[Qwen4MtpRunner::kMaxBatchRows] = {};
    for (uint32_t i = 0u; i < count; ++i) {
      auto it = seqs_.find(items[i].seq_id);
      row_picture[i] = (it != seqs_.end()) && ctx_has_picture(it->second.get());
    }
    const vision::BatchVisionPlan vplan = vision::plan_batch_vision_with_cap(
        std::span<const bool>(row_picture, count), runner_->max_batched_vision_rows());
    bool row_is_single[Qwen4MtpRunner::kMaxBatchRows] = {};
    for (uint32_t idx : vplan.single) row_is_single[idx] = true;
    GpuRow single_rows[Qwen4MtpRunner::kMaxBatchRows];
    uint32_t single_count = 0u;
    auto run_single_rows = [&]() {
      for (uint32_t k = 0u; k < single_count; ++k) {
        auto ar = activate_sequence(single_rows[k].seq_id);
        if (!ar.ok()) {
          out[single_rows[k].orig_idx].token = Result<uint32_t>::Err(ar.error(), ar.message());
          continue;
        }
        out[single_rows[k].orig_idx].token = decode_step(*single_rows[k].req);
        if (out[single_rows[k].orig_idx].token.ok()) {
          out[single_rows[k].orig_idx].emitted_tokens =
              static_cast<uint32_t>(1u + single_rows[k].ctx->pending_mtp_tokens.size());
        }
      }
    };

    for (uint32_t i = 0u; i < count; ++i) {
      out[i].ran_gpu_batch = false;
      out[i].emitted_tokens = 0u;
      out[i].burst_tokens.clear();
      out[i].verify_replayed = false;
      out[i].verify_rebuilt = false;
      if (items[i].req == nullptr || items[i].seq_id == 0u) {
        out[i].token = Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "decode_batch: bad item");
        continue;
      }
      auto it = seqs_.find(items[i].seq_id);
      if (it == seqs_.end()) {
        out[i].token = Result<uint32_t>::Err(ErrorCode::INVALID_ARGUMENT, "decode_batch: unknown sequence");
        continue;
      }
      SeqCtx* c = it->second.get();
      const GenerationRequest& req = *items[i].req;
      if (c->decode_tokens == 0u) {
        c->rng.seed(req.seed != 0u ? req.seed : 42ULL);
      }

      // Host-buffered MTP tokens (already verified): drain immediately without a GPU row.
      if (!c->pending_mtp_tokens.empty()) {
        const auto dr = drain_pending_mtp_token(c->pending_mtp_tokens, req.stop_tokens);
        if (dr.rollback_history_tokens > 0u) {
          trim_pending_mtp_tail(*c, dr.rollback_history_tokens);
        }
        const uint32_t tok = dr.token;
        if (dr.hit_stop_token) {
          c->has_pending_token = false;
        } else {
          c->pending_token = tok;
          c->has_pending_token = true;
        }
        ++c->decode_tokens;
        c->stats.completion_tokens = c->decode_tokens;
        c->stats.mtp_accept_rate = (c != cur_ && c->parked.parked && c->parked.mtp.valid)
                                       ? c->parked.mtp.stats.accept_rate()
                                       : runner_->mtp_stats().accept_rate();
        if (c->decode_elapsed_s > 0.0 && c->decode_tokens > 1u) {
          c->stats.tg_tok_s = static_cast<double>(c->decode_tokens - 1u) / c->decode_elapsed_s;
        }
        c->stats.mem_available_bytes = runtime::query_host_mem_available_bytes();
        out[i].token = Result<uint32_t>::Ok(tok);
        continue;
      }

      // First token after prefill (logits already on host): sample immediately without a GPU row.
      if (!c->has_pending_token) {
        uint32_t tok = sample_logits(c->last_logits, req, c->rng);
        tok = constrain_token_for(*c, tok, req, [c] { return c->last_logits.data(); });
        if (is_stop_token(tok, req.stop_tokens)) {
          c->has_pending_token = false;
        } else {
          c->pending_token = tok;
          c->has_pending_token = true;
        }
        ++c->decode_tokens;
        c->stats.completion_tokens = c->decode_tokens;
        if (c->decode_elapsed_s > 0.0 && c->decode_tokens > 1u) {
          c->stats.tg_tok_s = static_cast<double>(c->decode_tokens - 1u) / c->decode_elapsed_s;
        }
        c->stats.mem_available_bytes = runtime::query_host_mem_available_bytes();
        out[i].token = Result<uint32_t>::Ok(tok);
        continue;
      }

      if (row_is_single[i]) {
        single_rows[single_count++] = GpuRow{i, items[i].seq_id, c, items[i].req};
        continue;
      }

      gpu_orig_idx[gpu_count] = i;
      gpu_rows[gpu_count++] = GpuRow{i, items[i].seq_id, c, items[i].req};
    }

    if (gpu_count == 0u) {
      run_single_rows();
      return Result<void>::Ok();
    }

    // Only 1 row actually needs a GPU forward pass: run it on the full solo MTP fast path.
    if (gpu_count == 1u || !runner_->batched_decode_ready()) {
      for (uint32_t j = 0u; j < gpu_count; ++j) {
        auto ar = activate_sequence(gpu_rows[j].seq_id);
        if (!ar.ok()) {
          out[gpu_rows[j].orig_idx].token = Result<uint32_t>::Err(ar.error(), ar.message());
          continue;
        }
        out[gpu_rows[j].orig_idx].token = decode_step(*gpu_rows[j].req);
        if (out[gpu_rows[j].orig_idx].token.ok()) {
          out[gpu_rows[j].orig_idx].emitted_tokens =
              static_cast<uint32_t>(1u + gpu_rows[j].ctx->pending_mtp_tokens.size());
        }
      }
      run_single_rows();
      return Result<void>::Ok();
    }

    // The text rows share the batched graph; the picture rows run afterwards, one at a time.
    auto run_batched = [&]() -> Result<void> {
    // Park the currently bound sequence (if any) once so all GPU rows are parked and stay parked
    // across consecutive batched steps (zero park/unpark churn in steady-state batching).
    if (cur_ != &idle_ctx_ && cur_->in_flight && cur_->track_busy && runner_->is_loaded()) {
      const auto tp0 = std::chrono::steady_clock::now();
      auto pr = runner_->park_sequence(&cur_->parked,
                                       &cur_->partial_res_hc_dev,
                                       &cur_->partial_res_hc_cap_bytes,
                                       &cur_->partial_res_hc_valid_bytes);
      if (!pr.ok()) return pr;
      park_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
      cur_ = &idle_ctx_;
      cur_id_ = 0u;
    }

    // Ticket 45b + v1.7 Ticket 06: Batched M = 2..4 speculative decode (`TwigBatchPlanner::plan_stable`),
    // gated by T04's per-item `allow_speculation` (when false / `BatchedNoDraft`, skip directly to
    // fast 1-token `batched_decode_step`).
    const bool allow_speculation =
        batch_items_allow_speculation(items, gpu_orig_idx, gpu_count);
    if (allow_speculation && runner_->batched_spec_decode_ready() &&
        runner_->mtp_config().enabled) {
      Qwen4Runner::BatchedSpecRequest spec_reqs[Qwen4MtpRunner::kMaxBatchRows];
      Qwen4Runner::BatchedSpecOutput spec_outs[Qwen4MtpRunner::kMaxBatchRows];
      for (uint32_t j = 0u; j < gpu_count; ++j) {
        SeqCtx* c = gpu_rows[j].ctx;
        const GenerationRequest& req = *gpu_rows[j].req;
        spec_reqs[j].parked = &c->parked;
        spec_reqs[j].cur_token = c->pending_token;
        spec_reqs[j].req = &req;
        spec_reqs[j].rng = &c->rng;
        spec_reqs[j].max_remaining_tokens =
            (req.max_new_tokens > 0u)
                ? (static_cast<uint64_t>(req.max_new_tokens) > c->decode_tokens
                       ? (static_cast<uint64_t>(req.max_new_tokens) - c->decode_tokens)
                       : 1ULL)
                : 0ULL;
      }
      const SlotStats stats_before = runner_->slot_stats();
      const auto ts0 = std::chrono::steady_clock::now();
      auto sr = runner_->batched_speculative_decode_step(spec_reqs, gpu_count, spec_outs);
      if (sr.ok()) {
        const double step_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
        const SlotStats stats_after = runner_->slot_stats();
        const bool step_replayed =
            stats_after.batched_verify_replays > stats_before.batched_verify_replays;
        const bool step_rebuilt =
            stats_after.batched_verify_rebuilds > stats_before.batched_verify_rebuilds;
        for (uint32_t j = 0u; j < gpu_count; ++j) {
          SeqCtx* c = gpu_rows[j].ctx;
          const auto& em = spec_outs[j].emitted;
          const uint32_t tok = em.empty() ? Qwen4Config::eos_token_id : em[0];
          const size_t n_em = std::max<size_t>(1u, em.size());
          auto& dst_out = out[gpu_rows[j].orig_idx];
          if (!em.empty()) {
            dst_out.burst_tokens = em;
          } else {
            dst_out.burst_tokens = {tok};
          }
          c->pending_mtp_tokens.clear();
          c->pending_token = dst_out.burst_tokens.back();
          c->has_pending_token = !spec_outs[j].hit_stop_token;
          c->decode_elapsed_s += step_s;
          c->decode_tokens += n_em;
          c->stats.completion_tokens = c->decode_tokens;
          c->stats.mtp_accept_rate = c->parked.mtp.stats.accept_rate();
          c->stats.grammar_redraws = c->grammar_redraws + c->parked.mtp.stats.grammar_redraws;
          if (c->decode_elapsed_s > 0.0 && c->decode_tokens > 1u) {
            c->stats.tg_tok_s = static_cast<double>(c->decode_tokens - 1u) / c->decode_elapsed_s;
          }
          c->stats.mem_available_bytes = runtime::query_host_mem_available_bytes();
          dst_out.token = Result<uint32_t>::Ok(tok);
          dst_out.ran_gpu_batch = true;
          dst_out.emitted_tokens = static_cast<uint32_t>(n_em);
          dst_out.verify_replayed = step_replayed;
          dst_out.verify_rebuilt = step_rebuilt;
        }
        return Result<void>::Ok();
      }
      if (sr.error() != ErrorCode::UNSUPPORTED) {
        for (uint32_t j = 0u; j < gpu_count; ++j) {
          out[gpu_rows[j].orig_idx].token = Result<uint32_t>::Err(sr.error(), sr.message());
        }
        return sr;
      }
      // ErrorCode::UNSUPPORTED (e.g. < 2 free slot rows remaining): fall back to 1-token batch.
    }

    ParkedSequence* parked_ptrs[Qwen4MtpRunner::kMaxBatchRows] = {};
    uint32_t in_tokens[Qwen4MtpRunner::kMaxBatchRows] = {};
    uint32_t argmax_out[Qwen4MtpRunner::kMaxBatchRows] = {};
    bool any_sampled = false;
    bool all_screened_ok = true;
    for (uint32_t j = 0u; j < gpu_count; ++j) {
      parked_ptrs[j] = &gpu_rows[j].ctx->parked;
      in_tokens[j] = gpu_rows[j].ctx->pending_token;
      const GenerationRequest& req = *gpu_rows[j].req;
      const bool greedy = (req.temperature <= 0.0f || req.top_k == 1u);
      if (!greedy) {
        any_sampled = true;
        if (!batch_row_allows_screened_logits(req)) {
          all_screened_ok = false;
        }
      }
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto br = runner_->batched_decode_step(parked_ptrs, in_tokens, gpu_count, argmax_out,
                                           /*prof=*/nullptr, /*need_logits=*/any_sampled,
                                           /*allow_screened_logits=*/all_screened_ok);
    if (!br.ok()) {
      for (uint32_t j = 0u; j < gpu_count; ++j) {
        out[gpu_rows[j].orig_idx].token = Result<uint32_t>::Err(br.error(), br.message());
      }
      return br;
    }

    const size_t vocab_sz = runner_->config().vocab_size;
    for (uint32_t j = 0u; j < gpu_count; ++j) {
      SeqCtx* c = gpu_rows[j].ctx;
      const GenerationRequest& req = *gpu_rows[j].req;
      uint32_t tok = argmax_out[j];
      const bool greedy = (req.temperature <= 0.0f || req.top_k == 1u);
      const float* row_logits = nullptr;
      bool row_logits_exact = false;
      auto fetch_logits = [&](bool require_exact) -> const float* {
        if (row_logits == nullptr || (require_exact && !row_logits_exact)) {
          auto lr = runner_->download_batched_logits_row(j, require_exact);
          if (lr.ok()) {
            row_logits = lr.value();
            row_logits_exact = require_exact || !all_screened_ok;
          }
        }
        return row_logits;
      };
      if (!greedy) {
        const float* lptr = fetch_logits(/*require_exact=*/false);
        if (lptr == nullptr) {
          out[gpu_rows[j].orig_idx].token =
              Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "decode_batch: failed to download row logits");
          continue;
        }
        auto sr = Qwen4Runner::sample_logits_host(lptr, vocab_sz, req, c->rng);
        if (!sr.ok()) {
          out[gpu_rows[j].orig_idx].token = Result<uint32_t>::Err(sr.error(), sr.message());
          continue;
        }
        tok = sr.value();
      }
      tok = constrain_token_for(*c, tok, req, [&]() { return fetch_logits(/*require_exact=*/true); });

      const double step_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      c->decode_elapsed_s += step_s;
      c->pending_token = tok;
      c->has_pending_token = true;
      ++c->decode_tokens;
      c->stats.completion_tokens = c->decode_tokens;
      c->stats.grammar_redraws = c->grammar_redraws;
      if (c->decode_elapsed_s > 0.0 && c->decode_tokens > 1u) {
        c->stats.tg_tok_s = static_cast<double>(c->decode_tokens - 1u) / c->decode_elapsed_s;
      }
      c->stats.mem_available_bytes = runtime::query_host_mem_available_bytes();
      out[gpu_rows[j].orig_idx].token = Result<uint32_t>::Ok(tok);
      out[gpu_rows[j].orig_idx].ran_gpu_batch = true;
      out[gpu_rows[j].orig_idx].emitted_tokens = 1u;
    }
    return Result<void>::Ok();
    };
    const Result<void> batched_status = run_batched();
    run_single_rows();
    return batched_status;
  }

  Result<void> decode_batch_burst(const BatchDecodeItem* items,
                                  uint32_t count,
                                  BatchDecodeBurstResult* out) override {
    if (items == nullptr || out == nullptr || count == 0u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "decode_batch_burst: empty");
    }
    std::vector<BatchDecodeResult> single(count);
    auto br = decode_batch(items, count, single.data());
    if (!br.ok()) return br;
    for (uint32_t i = 0u; i < count; ++i) {
      out[i].ran_gpu_batch = single[i].ran_gpu_batch;
      out[i].verify_replayed = single[i].verify_replayed;
      out[i].verify_rebuilt = single[i].verify_rebuilt;
      out[i].tokens.clear();
      if (single[i].token.ok()) {
        if (!single[i].burst_tokens.empty()) {
          out[i].tokens = std::move(single[i].burst_tokens);
        } else {
          out[i].tokens.push_back(single[i].token.value());
        }
        out[i].status = Result<void>::Ok();
      } else {
        out[i].status = Result<void>::Err(single[i].token.error(), single[i].token.message());
      }
    }
    return Result<void>::Ok();
  }

  void ingest_suffix_tokens(const uint32_t* tokens, size_t count) override {
    if (tokens == nullptr || count == 0u) return;
    GlobalSuffixCorpus::instance().publish(tokens, count);
  }

  uint64_t ingest_workspace_document_with_shadows(
      std::string_view raw_text,
      const std::function<bool(std::string_view, std::vector<uint32_t>*)>& encode_fn) override {
    if (raw_text.empty() || !encode_fn) return 0ULL;
    const WorkspaceShadowStats st =
        add_workspace_document_with_shadows(raw_text, encode_fn);
    return st.raw_tokens + st.shadow_tokens;
  }

  bool save_suffix_corpus(const std::string& path) const override {
    if (path.empty()) return false;
    return GlobalSuffixCorpus::instance().save(path);
  }

  bool load_suffix_corpus(const std::string& path) override {
    if (path.empty()) return false;
    return GlobalSuffixCorpus::instance().load(path);
  }

  Result<uint32_t> decode_step(const GenerationRequest& req) override {
    if (!runner_->is_loaded()) {
      return Result<uint32_t>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Engine not loaded");
    }
    if (cur_->decode_tokens == 0) {
      cur_->rng.seed(req.seed != 0 ? req.seed : 42ULL);
    }

    if (!cur_->pending_mtp_tokens.empty()) {
      const auto dr = drain_pending_mtp_token(cur_->pending_mtp_tokens, req.stop_tokens);
      if (dr.rollback_history_tokens > 0u) {
        trim_pending_mtp_tail(*cur_, dr.rollback_history_tokens);
      }
      const uint32_t tok = dr.token;
      if (dr.hit_stop_token) {
        cur_->has_pending_token = false;
      } else {
        cur_->pending_token = tok;
        cur_->has_pending_token = true;
      }
      ++cur_->decode_tokens;
      cur_->stats.completion_tokens = cur_->decode_tokens;
      cur_->stats.mtp_accept_rate = runner_->mtp_stats().accept_rate();
      sync_lookup_stats(cur_->stats);
      if (cur_->decode_elapsed_s > 0.0 && cur_->decode_tokens > 1) {
        cur_->stats.tg_tok_s = static_cast<double>(cur_->decode_tokens - 1) / cur_->decode_elapsed_s;
      }
      cur_->stats.mem_available_bytes = runtime::query_host_mem_available_bytes();
      return Result<uint32_t>::Ok(tok);
    }

    if (cur_->has_pending_token) {
      if (runner_->has_mtp() && runner_->mtp_config().enabled) {
        mtp_emitted_scratch_.clear();
        const auto t0 = std::chrono::steady_clock::now();
        auto r =
            runner_->mtp_speculative_step_sample(cur_->pending_token, req, cur_->rng, mtp_emitted_scratch_);
        const auto t1 = std::chrono::steady_clock::now();
        if (!r.ok()) return Result<uint32_t>::Err(r.error(), r.message());
        cur_->decode_elapsed_s += std::chrono::duration<double>(t1 - t0).count();
        const uint32_t tok =
            mtp_emitted_scratch_.empty() ? Qwen4Config::eos_token_id : mtp_emitted_scratch_[0];
        if (is_stop_token(tok, req.stop_tokens)) {
          if (mtp_emitted_scratch_.size() > 1u) {
            trim_pending_mtp_tail(*cur_, static_cast<uint32_t>(mtp_emitted_scratch_.size() - 1u));
          }
          cur_->has_pending_token = false;
        } else {
          for (size_t i = 1; i < mtp_emitted_scratch_.size(); ++i) {
            cur_->pending_mtp_tokens.push_back(mtp_emitted_scratch_[i]);
          }
          cur_->pending_token = tok;
          cur_->has_pending_token = true;
        }
        ++cur_->decode_tokens;
        cur_->stats.completion_tokens = cur_->decode_tokens;
        cur_->stats.mtp_accept_rate = runner_->mtp_stats().accept_rate();
        sync_lookup_stats(cur_->stats);
        if (cur_->decode_elapsed_s > 0.0 && cur_->decode_tokens > 1) {
          cur_->stats.tg_tok_s = static_cast<double>(cur_->decode_tokens - 1) / cur_->decode_elapsed_s;
        }
        cur_->stats.mem_available_bytes = runtime::query_host_mem_available_bytes();
        return Result<uint32_t>::Ok(tok);
      }

      uint32_t tok = Qwen4Config::eos_token_id;
      const auto t0 = std::chrono::steady_clock::now();
      auto r = runner_->decode_step_select(cur_->pending_token, req, cur_->rng, &tok);
      if (r.ok()) {
        tok = constrain_token(tok, req, [this] { return runner_->download_last_logits(); });
      }
      const auto t1 = std::chrono::steady_clock::now();
      if (!r.ok()) return Result<uint32_t>::Err(r.error(), r.message());
      cur_->decode_elapsed_s += std::chrono::duration<double>(t1 - t0).count();
      cur_->pending_token = tok;
      cur_->has_pending_token = true;
      ++cur_->decode_tokens;
      cur_->stats.completion_tokens = cur_->decode_tokens;
      if (cur_->decode_elapsed_s > 0.0 && cur_->decode_tokens > 1) {
        cur_->stats.tg_tok_s = static_cast<double>(cur_->decode_tokens - 1) / cur_->decode_elapsed_s;
      }
      cur_->stats.mem_available_bytes = runtime::query_host_mem_available_bytes();
      return Result<uint32_t>::Ok(tok);
    }

    uint32_t tok = sample_logits(cur_->last_logits, req, cur_->rng);
    tok = constrain_token(tok, req, [this] { return cur_->last_logits.data(); });
    cur_->pending_token = tok;
    cur_->has_pending_token = true;
    ++cur_->decode_tokens;
    cur_->stats.completion_tokens = cur_->decode_tokens;
    if (cur_->decode_elapsed_s > 0.0 && cur_->decode_tokens > 1) {
      cur_->stats.tg_tok_s = static_cast<double>(cur_->decode_tokens - 1) / cur_->decode_elapsed_s;
    }
    cur_->stats.mem_available_bytes = runtime::query_host_mem_available_bytes();
    return Result<uint32_t>::Ok(tok);
  }

  void on_request_complete() override {
    const uint32_t discarded = discard_unconsumed_pending_mtp_tokens(cur_->pending_mtp_tokens);
    if (discarded > 0u) {
      trim_pending_mtp_tail(*cur_, discarded);
    }
    // Print this request's MTP line now (not only when the next request starts), so the last
    // request of a run is never lost. The counters stay intact: /health still reads them.
    print_request_mtp_stats();
    // Ticket 32a: after the capture (which reads the slot's rows) the idle slot gives back its unused
    // answer budget.
    struct TrimAfter {
      Qwen4InferenceEngine* e;
      ~TrimAfter() {
        // Ticket 32b: a request's end-of-generation checkpoint is saved here, while its slot is still
        // bound (the legacy one-call path saves it at the start of the next prefill; with requests
        // interleaved the next prefill may belong to another conversation). After the capture, so the
        // capture itself is unchanged.
        if (e->cur_->track_busy && !e->cur_->slot_tail_trimmed && e->cur_->decode_tokens > 0 &&
            e->runner_->seq_len() > 0u && !e->cur_->has_vision) {  // V05: none for a picture
          (void)e->runner_->save_prefix_checkpoint(/*pinned=*/false);
        }
        // V08: a picture conversation's live state stays reusable for its own next turn (its rows
        // are keyed by its spans). finish_request_slot writes no checkpoint and no SSD entry for a
        // conversation whose rows hold a picture, and the spill below still refuses one.
        e->runner_->finish_request_slot();
        e->runner_->end_vision_request();
        e->cur_->stats.slots = e->runner_->slot_stats();
      }
    } trim_after{this};
    // V05: a picture request writes no SSD entry. The cache keys know the pictures (V08), but
    // capturing a picture conversation has not run on the NAS yet, so the block stays.
    if (!runner_->has_disk_cache() || cur_->has_vision) return;
    // Ticket 32a: a streamed (large) capture waits until the server is idle (run_idle_work) instead
    // of delaying an immediate follow-up by seconds; small captures keep the deploy #5 timing.
    auto r = runner_->spill_prefix_to_disk(/*allow_streamed=*/false);
    if (runner_->last_ssd_capture_deferred()) {
      std::fprintf(stderr, "[arcjet-ssd-cache] large capture deferred until the server is idle\n");
      return;
    }
    log_capture(r);
  }

  bool idle_work_pending() const override { return runner_ && runner_->any_capture_owed(); }

  void run_idle_work() override {
    const uint64_t epoch0 = incoming_req_epoch_.load(std::memory_order_acquire);
    std::function<bool()> ext_cb;
    {
      std::lock_guard<std::mutex> lk(idle_abort_mu_);
      ext_cb = idle_abort_cb_;
    }
    struct ScopedStreamAbort {
      Qwen4Runner* r;
      ScopedStreamAbort(Qwen4Runner* runner, runtime::PrefixDiskAbortFn fn) : r(runner) {
        if (r) r->set_active_stream_abort(std::move(fn));
      }
      ~ScopedStreamAbort() {
        if (r) r->set_active_stream_abort(runtime::PrefixDiskAbortFn{});
      }
    } guard(runner_.get(), [this, epoch0, ext_cb]() -> bool {
      if (incoming_req_epoch_.load(std::memory_order_acquire) != epoch0) return true;
      return ext_cb ? ext_cb() : false;
    });
    run_pending_capture("idle");
  }

  // Ticket 32a: the deferred capture of the bound conversation (if still owed) runs now. Callers:
  // the server's idle thread, shutdown, and unload (a model swap). plan_and_bind_slot covers the
  // case where the next request leaves the bound conversation.
  void run_pending_capture(const char* why) {
    if (!runner_ || !runner_->any_capture_owed()) return;
    if (!runner_->has_disk_cache()) return;
    // V05: never for a picture request. `end_vision_request` ends that with the reply, so an owed
    // capture of a text conversation is not held up by a picture that came before.
    if (runner_->ssd_capture_pending() && !runner_->vision_request_active()) {
      auto r = runner_->spill_prefix_to_disk(/*allow_streamed=*/true);
      std::fprintf(stderr, "[arcjet-ssd-cache] %s capture ran\n", why);
      log_capture(r);
      if (!r.ok() && r.error() == ErrorCode::UNAVAILABLE) {
        cur_->stats.slots = runner_->slot_stats();
        return;
      }
    }
    // Ticket 32b: captures owed by conversations that are no longer bound (requests overlapped). Only
    // called with nothing in flight (idle, shutdown, unload): each slot is bound in turn.
    if (runner_->any_capture_owed()) {
      auto r = runner_->run_owed_captures();
      std::fprintf(stderr, "[arcjet-ssd-cache] %s capture ran (conversations left while others ran)\n", why);
      log_capture(r);
    }
    cur_->stats.slots = runner_->slot_stats();
  }

  void log_capture(const Result<void>& r) {
    cur_->stats.ssd.capture_ms = runner_->last_ssd_capture_ms();
    if (!r.ok()) {
      if (r.error() == ErrorCode::UNAVAILABLE && runner_->last_ssd_stream().aborted) {
        return;
      }
      std::fprintf(stderr, "[arcjet-ssd-cache] capture failed: %s\n", r.message().c_str());
    } else if (runner_->last_ssd_capture_ms() > 0.0) {
      const auto& st = runner_->last_ssd_stream();
      if (st.blocks_fetched + st.blocks_deduped + st.blocks_written > 0u) {
        std::fprintf(stderr,
                     "[arcjet-ssd-cache] streamed capture in %.1f ms mtp_rows=%u blocks=%zu "
                     "fetched=%llu written=%llu deduped=%llu staging_peak=%.1f MiB\n",
                     runner_->last_ssd_capture_ms(), runner_->last_ssd_capture_mtp_slots(),
                     st.block_ids.size(), static_cast<unsigned long long>(st.blocks_fetched),
                     static_cast<unsigned long long>(st.blocks_written),
                     static_cast<unsigned long long>(st.blocks_deduped),
                     static_cast<double>(st.peak_staging_bytes) / (1024.0 * 1024.0));
      } else {
        std::fprintf(stderr,
                     "[arcjet-ssd-cache] captured prefix for async write in %.1f ms mtp_rows=%u\n",
                     runner_->last_ssd_capture_ms(), runner_->last_ssd_capture_mtp_slots());
      }
    }
  }

  void reset() override {
    log_and_reset_request_mtp_stats();
    drop_all_sequences();  // ticket 32b: only called with nothing in flight (warm-up, swap)
    (void)runner_->reset();
    cur_->has_pending_token = false;
    cur_->pending_mtp_tokens.clear();
    cur_->slot_tail_trimmed = false;
    cur_->last_logits.clear();
    cur_->decode_tokens = 0;
    cur_->decode_elapsed_s = 0.0;
  }

  EngineStats stats() const override {
    EngineStats s = cur_->stats;
    if (runner_->is_loaded()) {
      s.slots = runner_->slot_stats();  // ticket 32b: fresh (parks happen between other requests' calls)
      s.slots.park_ms = park_ms_;
      s.slots.unpark_ms = unpark_ms_;
    }
    s.resident_device_bytes = runner_->resident_device_bytes();
    s.mem_available_bytes = runtime::query_host_mem_available_bytes();
    s.mtp_prompt_kv_enabled = runner_->has_mtp() && runner_->mtp_prompt_kv_enabled();
    sync_lookup_stats(s);
    sync_rollback_mode(s);
    sync_ssd_stats(s);
    {
      auto& dp = s.draft_provider;
      dp.configured = draft_provider_kind_name(runner_->draft_provider_kind());
      dp.dflash2_ready = runner_->has_dflash2_drafter();
      if (runner_->has_mtp()) {
        const auto& ms = runner_->mtp_stats();
        dp.active_regime =
            (runner_->has_dflash2_drafter() &&
             (runner_->draft_provider_kind() == DraftProviderKind::kDflash2 ||
              ms.auto_draft_regime != 0u))
                ? "dflash2"
                : "mtp";
        dp.dflash2_draft_k = runner_->dflash2_draft_k();
        dp.dflash2_steps = ms.dflash2_steps;
        dp.dflash2_drafted = ms.dflash2_drafted;
        dp.dflash2_accepted = ms.dflash2_accepted;
        dp.dflash2_emitted = ms.dflash2_emitted;
        dp.dflash2_draft_ms = ms.dflash2_draft_ms;
        dp.dflash2_verify_ms = ms.dflash2_verify_ms;
        dp.dflash2_rollback_ms = ms.dflash2_rollback_ms;
        dp.dflash2_tap_rows = ms.dflash2_tap_rows;
        dp.auto_dflash2_steps = static_cast<uint32_t>(ms.auto_dflash2_steps);
        dp.auto_mtp_steps = static_cast<uint32_t>(ms.auto_mtp_steps);
        dp.dflash2_truncations = ms.dflash2_truncations;
        dp.dflash2_lazy_flushes = ms.dflash2_lazy_flushes;
        if (dp.dflash2_ready) {
          const auto& dm = runner_->dflash2_memory_stats();
          dp.dflash2_weight_bytes = dm.weight_arena_bytes;
          dp.dflash2_kv_ring_bytes = dm.kv_ring_arena_bytes;
          dp.dflash2_scratch_bytes = dm.scratch_arena_bytes;
        }
      }
    }
    return s;
  }

  V14RuntimeTelemetry v14_telemetry() const override {
    V14RuntimeTelemetry t{};
    if (runner_ && runner_->is_loaded()) {
      switch (runner_->kv_quant_mode()) {
        case KvQuantMode::Q8G32:
          t.kv_quant_mode = "q8_g32";
          break;
        case KvQuantMode::NvFp4:
          t.kv_quant_mode = "nvfp4";
          break;
        case KvQuantMode::Fp16:
        default:
          t.kv_quant_mode = "fp16";
          break;
      }
      const SlotStats st = runner_->slot_stats();
      t.kv_binding = (st.binding != nullptr && std::string_view(st.binding) == "paged_mutable")
                         ? "paged_mutable"
                         : "contiguous";
      const bool dg_active = runner_->is_decode_graph_ready();
      t.hi4_lo4_lm_head = dg_active && runner_->has_hi4_lo4_lm_head();
      t.hadamard_w4 = runner_->has_hadamard_w4();
      t.qk_smooth_fold = runner_->has_qk_smooth_fold();
      t.io_uring_weights = runner_->io_uring_weights_active();
      t.dual_pivot_sampling = dg_active && xe::gemv::token_select_dual_pivot_enabled();
      t.cb_events = runner_->cb_events_active();
    }
    return t;
  }

 private:
  // Ticket 32b: shared by the one-call and the chunked prefill.
  Result<uint32_t> begin_prefill(const std::vector<uint32_t>& tokens,
                                 const std::vector<uint32_t>& checkpoint_hints, bool track_busy) {
    using R = Result<uint32_t>;
    if (!runner_->is_loaded()) {
      runner_->set_vision_input({});  // V07: a refused request never leaves its pictures to the next
      return R::Err(ErrorCode::INTERNAL_ERROR, "Qwen4Engine not loaded");
    }
    if (tokens.empty()) {
      runner_->set_vision_input({});
      return R::Err(ErrorCode::INVALID_ARGUMENT, "Empty prompt tokens");
    }
    // If a previous generation ran on this context (legacy one-call use), snapshot its end state
    // before checking prefix match so subsequent turns can also rewind to the completed generation
    // boundary. Sequences do this in on_request_complete (another request may be bound by now).
    if (!track_busy && !cur_->slot_tail_trimmed && cur_->decode_tokens > 0 &&
        runner_->seq_len() > 0u && !cur_->has_vision) {  // V05: a picture request writes none
      (void)runner_->save_prefix_checkpoint(/*pinned=*/false);
    }
    log_and_reset_request_mtp_stats();
    cur_->has_pending_token = false;
    cur_->pending_mtp_tokens.clear();
    cur_->slot_tail_trimmed = false;
    cur_->decode_tokens = 0;
    cur_->grammar_redraws = 0;
    cur_->decode_elapsed_s = 0.0;
    cur_->prefill_secs = 0.0;
    cur_->prompt_tokens = tokens.size();
    cur_->cached_tokens = 0u;

    uint32_t cached_tok = 0u;
    runner_->set_next_request_context_cap(cur_->context_cap_rows);
    const auto t0 = std::chrono::steady_clock::now();
    auto r = runner_->prefill_begin(tokens, checkpoint_hints, &cached_tok);
    cur_->prefill_secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!r.ok()) return r;
    cur_->cached_tokens = cached_tok;
    cur_->has_vision = runner_->vision_request_active();  // V05: this request's own pictures
    cur_->in_flight = true;
    cur_->track_busy = track_busy;
    if (track_busy) runner_->mark_bound_busy();
    return r;
  }

  void finish_prefill_stats() {
    const double secs = cur_->prefill_secs;
    const uint64_t total = cur_->prompt_tokens;
    const uint32_t cached_tok = cur_->cached_tokens;
    const uint64_t uncached = (total > cached_tok) ? (total - cached_tok) : 0ULL;
    cur_->stats.prompt_tokens = total;
    cur_->stats.cached_prompt_tokens = cached_tok;
    cur_->stats.ssd.cached_tokens = runner_->last_ssd_restored_tokens();
    cur_->stats.ssd.restore_ms = runner_->last_ssd_restore_ms();
    cur_->stats.ssd.restore_gbps =
        (runner_->last_ssd_restore_ms() > 0.0)
            ? static_cast<double>(runner_->last_ssd_restore_bytes()) /
                  (runner_->last_ssd_restore_ms() * 1e6)
            : 0.0;
    if (cur_->stats.ssd.cached_tokens > 0u) {
      std::fprintf(stderr,
                   "[arcjet-ssd-cache] restore tokens=%llu bytes=%llu ms=%.1f GB/s=%.2f "
                   "(read+crc=%.1f ms sink=%.1f ms) mtp_rows=%u\n",
                   static_cast<unsigned long long>(cur_->stats.ssd.cached_tokens),
                   static_cast<unsigned long long>(runner_->last_ssd_restore_bytes()),
                   cur_->stats.ssd.restore_ms, cur_->stats.ssd.restore_gbps,
                   runner_->disk_cache_stats().last_restore_read_ms,
                   runner_->disk_cache_stats().last_restore_sink_ms,
                   runner_->last_ssd_mtp_slots_restored());
    }
    cur_->stats.completion_tokens = 0;
    cur_->stats.slots = runner_->slot_stats();
    cur_->stats.pp_tok_s = (secs > 0.0) ? (static_cast<double>(uncached) / secs) : 0.0;
    cur_->stats.tg_tok_s = 0.0;
    cur_->stats.resident_device_bytes = runner_->resident_device_bytes();
    cur_->stats.mem_available_bytes = runtime::query_host_mem_available_bytes();
    sync_lookup_stats(cur_->stats);
  }

  /// Ticket 32b: forget every request context (unload / reset; nothing is in flight then).
  void drop_all_sequences() {
    if (runner_) {
      runner_->free_parked(idle_ctx_.parked);
      runner_->free_partial_layer_res_hc(idle_ctx_.partial_res_hc_dev,
                                         idle_ctx_.partial_res_hc_cap_bytes,
                                         idle_ctx_.partial_res_hc_valid_bytes);
    }
    for (auto& kv : seqs_) {
      if (runner_) {
        runner_->free_parked(kv.second->parked);
        runner_->free_partial_layer_res_hc(kv.second->partial_res_hc_dev,
                                           kv.second->partial_res_hc_cap_bytes,
                                           kv.second->partial_res_hc_valid_bytes);
      }
    }
    seqs_.clear();
    cur_ = &idle_ctx_;
    cur_id_ = 0u;
  }

  double park_ms_ = 0.0;
  double unpark_ms_ = 0.0;
  uint64_t switches_ = 0;

  // Ticket 14: report the EFFECTIVE MTP rollback mode (after any downgrade) so a running server
  // can be asked which recovery path it is on; 0xFF when MTP is off.
  void sync_rollback_mode(EngineStats& s) const noexcept {
    if (runner_->has_mtp()) {
      const auto& ms = runner_->mtp_stats();
      s.mtp_rollback_mode = ms.rollback_mode;
      s.mtp_rollback_requested = ms.rollback_requested;
    } else {
      s.mtp_rollback_mode = 0xFFu;
      s.mtp_rollback_requested = 0xFFu;
    }
  }

  void sync_ssd_stats(EngineStats& s) const {
    auto& o = s.ssd;
    o.enabled = runner_->has_disk_cache();
    if (!o.enabled) return;
    const auto d = runner_->disk_cache_stats();
    o.entries = d.entries;
    o.foreign_entries = d.foreign_entries;
    o.bytes = d.bytes;
    o.cap_bytes = d.cap_bytes;
    o.hits = d.hits;
    o.misses = d.misses;
    o.writes = d.writes;
    o.write_bytes = d.write_bytes;
    o.writes_refused = d.writes_refused_cap + d.writes_refused_free_space;
    o.writes_dropped = d.writes_dropped;
    o.write_errors = d.write_errors;
    o.evictions = d.evictions;
    o.orphan_blocks_removed = d.orphan_blocks_removed;
    o.blocks = d.blocks;
    o.blocks_written = d.blocks_written;
    o.blocks_deduped = d.blocks_deduped;
    o.corrupt_deleted = d.corrupt_deleted;
    o.obsolete_purged = d.obsolete_purged;
    o.pending_writes = d.pending_writes;
  }

  // Ticket 19 check-after-sampling: keep `tok` if the request's constraint allows it, else redraw
  // from the masked distribution (logits fetched only on refusal). Advances the constraint.
  template <typename Ctx, typename FetchLogits>
  uint32_t constrain_token_for(Ctx& ctx, uint32_t tok, const GenerationRequest& req,
                               FetchLogits&& fetch) {
    TokenConstraint* c = req.constraint;
    if (c == nullptr) return tok;
    if (!c->allows(tok)) {
      c->note_refused(tok);
      const float* logits = fetch();
      tok = logits ? Qwen4Runner::sample_logits_host_masked(
                         logits, runner_->config().vocab_size, req, ctx.rng, *c)
                   : c->fallback_token();
      ++ctx.grammar_redraws;
    }
    c->accept(tok);
    return tok;
  }

  template <typename FetchLogits>
  uint32_t constrain_token(uint32_t tok, const GenerationRequest& req, FetchLogits&& fetch) {
    return constrain_token_for(*cur_, tok, req, std::forward<FetchLogits>(fetch));
  }

  template <typename Ctx>
  void trim_pending_mtp_tail(Ctx& c, uint32_t rollback_n) noexcept {
    if (rollback_n == 0u || !runner_ || !runner_->is_loaded()) return;
    runner_->trim_unconsumed_slot_tail((&c == cur_) ? nullptr : &c.parked, rollback_n);
    c.slot_tail_trimmed = true;
  }

  void sync_lookup_stats(EngineStats& s) const noexcept {
    s.grammar_redraws = cur_->grammar_redraws;
    s.grammar_forced_steps = 0;
    s.grammar_forced_proposals = 0;
    s.grammar_forced_accepted = 0;
    if (runner_->has_mtp()) {
      const auto& gs = runner_->mtp_stats();
      s.grammar_redraws += gs.grammar_redraws;
      s.grammar_forced_steps = gs.forced_steps;
      s.grammar_forced_proposals = gs.forced_proposals;
      s.grammar_forced_accepted = gs.forced_accepted;
    }
    if (runner_->has_mtp()) {
      const auto& ms = runner_->mtp_stats();
      const auto& mc = runner_->mtp_config();
      s.prompt_lookup_enabled = mc.enabled && mc.prompt_lookup;
      s.lookup_proposals = ms.lookup_proposals;
      s.lookup_accepted = ms.lookup_accepted;
      s.lookup_steps = ms.lookup_steps;
      s.lookup_total_steps = ms.total_steps;
      s.lookup_hit_rate = ms.lookup_hit_rate();
      s.lookup_index_bytes = ms.lookup_index_bytes;
      s.lookup_work_ms = ms.lookup_work_ms;
    } else {
      s.prompt_lookup_enabled = false;
      s.lookup_proposals = 0;
      s.lookup_accepted = 0;
      s.lookup_steps = 0;
      s.lookup_total_steps = 0;
      s.lookup_hit_rate = 0.0;
      s.lookup_index_bytes = 0;
      s.lookup_work_ms = 0.0;
    }
  }

  // Start of the next request (or reset): print the line unless `on_request_complete` already
  // did, then clear the per-request counters.
  void log_and_reset_request_mtp_stats() noexcept {
    print_request_mtp_stats();
    cur_->request_mtp_line_printed = false;
    runner_->reset_mtp_stats();
  }

  // Prints the `[arcjet-mtp-req]` line once per request; does not touch the counters.
  void print_request_mtp_stats() noexcept {
    if (cur_->request_mtp_line_printed) return;
    if (runner_->has_mtp() && runner_->mtp_stats().total_steps > 0u) {
      cur_->request_mtp_line_printed = true;
      const auto& ms = runner_->mtp_stats();
      const auto& mc = runner_->mtp_config();
      char depth_buf[256];
      format_mtp_depth_telemetry(ms, depth_buf, sizeof(depth_buf));
      std::fprintf(stderr,
                   "[arcjet-mtp-req] mode=%s steps=%llu accept=%.1f%% (%llu/%llu) "
                   "avg_tok=%.2f avg_k=%.2f k_hist=[%llu,%llu,%llu,%llu] "
                   "lookup=%s lsteps=%llu/%llu (hit=%.1f%%) ltok=%llu/%llu (lacc=%.1f%%) "
                   "lmem=%lluB lwork=%.3fms "
                   "verify_replays=%llu draft_replays=%llu rollbacks=%llu depth=%s "
                   "grammar_redraws=%llu grammar_forced_steps=%llu grammar_forced_proposals=%llu "
                   "grammar_forced_accepted=%llu pkv_rows=%llu pkv_ms=%.1f\n",
                   mc.adaptive_k ? "auto" : "fixed",
                   static_cast<unsigned long long>(ms.total_steps), ms.accept_rate() * 100.0,
                   static_cast<unsigned long long>(ms.total_accepted),
                   static_cast<unsigned long long>(ms.total_drafted), ms.avg_tokens_per_step(),
                   ms.avg_k(), static_cast<unsigned long long>(ms.k_histogram[1]),
                   static_cast<unsigned long long>(ms.k_histogram[2]),
                   static_cast<unsigned long long>(ms.k_histogram[3]),
                   static_cast<unsigned long long>(ms.k_histogram[4]),
                   mc.prompt_lookup ? "on" : "off",
                   static_cast<unsigned long long>(ms.lookup_steps),
                   static_cast<unsigned long long>(ms.total_steps), ms.lookup_hit_rate() * 100.0,
                   static_cast<unsigned long long>(ms.lookup_accepted),
                   static_cast<unsigned long long>(ms.lookup_proposals),
                   ms.lookup_accept_rate() * 100.0,
                   static_cast<unsigned long long>(ms.lookup_index_bytes), ms.lookup_work_ms,
                   static_cast<unsigned long long>(ms.verify_graph_replays),
                   static_cast<unsigned long long>(ms.draft_graph_replays),
                   static_cast<unsigned long long>(ms.total_rollbacks), depth_buf,
                   // Ticket 19: same four counters /health reports (redraws = engine + MTP rows).
                   static_cast<unsigned long long>(cur_->grammar_redraws + ms.grammar_redraws),
                   static_cast<unsigned long long>(ms.forced_steps),
                   static_cast<unsigned long long>(ms.forced_proposals),
                   static_cast<unsigned long long>(ms.forced_accepted),
                   // Ticket 21: prompt-KV pass rows / time written for this request.
                   static_cast<unsigned long long>(ms.prompt_kv_rows), ms.prompt_kv_ms);
      // Ticket 25: one extra line per request while the wide copy-block path is wired. The NAS
      // harness fails an A/B whose flag-on arm reports wide_steps=0 (a vacuous comparison).
      if (ms.copy_block_active) {
        // Ticket 06: print every ladder rung (4..8, 12, 16, 24, 32), not just the first five.
        char rungs_buf[160];
        size_t rung_pos = 0;
        for (uint32_t i = 0; i < kCopyLadderRungs && rung_pos + 24 < sizeof(rungs_buf); ++i) {
          const int n = std::snprintf(rungs_buf + rung_pos, sizeof(rungs_buf) - rung_pos,
                                      "%s%llu", i == 0 ? "" : ",",
                                      static_cast<unsigned long long>(ms.wide_rung_steps[i]));
          if (n < 0) break;
          rung_pos += static_cast<size_t>(n);
        }
        std::fprintf(stderr,
                     "[arcjet-copy-block] wide_steps=%llu drafted=%llu accepted=%llu (acc=%.1f%%) "
                     "emitted=%llu rollbacks=%llu rungs=[%s] "
                     "verify_ms=%.1f rollback_ms=%.1f\n",
                     static_cast<unsigned long long>(ms.wide_steps),
                     static_cast<unsigned long long>(ms.wide_drafted),
                     static_cast<unsigned long long>(ms.wide_accepted),
                     ms.wide_drafted > 0u ? 100.0 * static_cast<double>(ms.wide_accepted) /
                                                static_cast<double>(ms.wide_drafted)
                                          : 0.0,
                     static_cast<unsigned long long>(ms.wide_emitted),
                     static_cast<unsigned long long>(ms.wide_rollbacks),
                     rungs_buf, ms.wide_verify_ms,
                     ms.wide_rollback_ms);
      }
      if (runner_->has_dflash2_drafter() || ms.dflash2_steps > 0u) {
        const double df_acc =
            (ms.dflash2_drafted > 0u)
                ? (100.0 * static_cast<double>(ms.dflash2_accepted) /
                   static_cast<double>(ms.dflash2_drafted))
                : 0.0;
        const double df_tau =
            (ms.dflash2_steps > 0u)
                ? (static_cast<double>(ms.dflash2_emitted) / static_cast<double>(ms.dflash2_steps))
                : 0.0;
        std::fprintf(stderr,
                     "[arcjet-dflash2-req] mode=%s regime=%s df_steps=%llu df_acc=%.1f%% "
                     "(%llu/%llu) df_tau=%.2f df_draft=%.1fms df_verify=%.1fms df_rb=%.1fms "
                     "tap_rows=%u auto_df=%llu auto_mtp=%llu\n",
                     draft_provider_kind_name(runner_->draft_provider_kind()),
                     ms.auto_draft_regime ? "dflash2" : "mtp",
                     static_cast<unsigned long long>(ms.dflash2_steps), df_acc,
                     static_cast<unsigned long long>(ms.dflash2_accepted),
                     static_cast<unsigned long long>(ms.dflash2_drafted), df_tau,
                     ms.dflash2_draft_ms, ms.dflash2_verify_ms, ms.dflash2_rollback_ms,
                     ms.dflash2_tap_rows,
                     static_cast<unsigned long long>(ms.auto_dflash2_steps),
                     static_cast<unsigned long long>(ms.auto_mtp_steps));
      }
    }
  }
  /// What destroying the runner released (device bytes are the allocator's own accounting).
  struct ReleaseReport {
    uint64_t device_bytes_before = 0;
    uint64_t host_handoff_bytes_before = 0;
    uint64_t device_bytes_leaked = 0;
    uint64_t host_handoff_bytes_leaked = 0;
    /// Non-empty when a device call on the unload path failed (the allocator could not be
    /// re-initialised after the leak backstop, or the primary command list could not be reset): the
    /// engine is NOT known to be clean and `unload()` reports it.
    std::string error;
  };

  /// Destroys the current runner and installs a fresh unloaded one on the same device session.
  /// Everything a runner allocates goes through `dev_->allocator`, and every component frees its
  /// own allocations in its destructor, so afterwards the allocator must be empty. If it is not,
  /// a component leaked: say so loudly and release the remainder here (no live object can still
  /// refer to allocator-owned memory once the runner is gone; the process-wide kernel scratch
  /// caches allocate on their own, not through the allocator).
  static void note_release_error(ReleaseReport* rep, const char* why, const std::string& what) {
    std::fprintf(stderr, "[arcjet-unload] ERROR after %s: %s\n", why, what.c_str());
    if (!rep->error.empty()) rep->error += "; ";
    rep->error += what;
  }

  ReleaseReport discard_runner(const char* why) {
    ReleaseReport rep;
    const uint64_t avail_before = runtime::query_host_mem_available_bytes();
    rep.device_bytes_before = dev_->allocator.total_persistent_device_bytes();
    rep.host_handoff_bytes_before = dev_->allocator.total_host_handoff_bytes();
    runner_.reset();
    rep.device_bytes_leaked = dev_->allocator.total_persistent_device_bytes();
    rep.host_handoff_bytes_leaked = dev_->allocator.total_host_handoff_bytes();
    if (rep.device_bytes_leaked != 0 || rep.host_handoff_bytes_leaked != 0) {
      std::fprintf(stderr,
                   "[arcjet-unload] LEAK after %s: %llu device bytes and %llu host-handoff bytes "
                   "were still allocated after the runner was destroyed; releasing them now\n",
                   why, static_cast<unsigned long long>(rep.device_bytes_leaked),
                   static_cast<unsigned long long>(rep.host_handoff_bytes_leaked));
      // Free ONLY persistent runner-owned arenas & host handoffs so any transient non-persistent
      // allocations sharing `dev_->allocator` (e.g. an open ZeVisionDevice) remain intact.
      dev_->allocator.free_persistent_arenas();
    }
    // The context (and its primary command list) outlives the model: make sure no command recorded
    // for the dead model (they point at memory that is now freed) can be replayed by the next one.
    if (dev_->ctx.is_initialized()) {
      auto rc = dev_->ctx.reset_cmd_list();
      if (!rc.ok()) {
        note_release_error(&rep, why, "resetting the primary command list failed: " + rc.message());
      }
    }
    runner_ = std::make_unique<Qwen4Runner>(*dev_);
    std::fprintf(stderr,
                 "[arcjet-unload] %s: released device_bytes=%llu host_handoff_bytes=%llu "
                 "leak_backstop_bytes=%llu\n",
                 why, static_cast<unsigned long long>(rep.device_bytes_before),
                 static_cast<unsigned long long>(rep.host_handoff_bytes_before),
                 static_cast<unsigned long long>(rep.device_bytes_leaked +
                                                 rep.host_handoff_bytes_leaked));
    // The driver may return the pages to the system lazily, and the next load (a different model,
    // or the previous one again after a failed switch) checks free memory before it allocates: wait
    // (bounded) instead of failing a load that has room. Shared by unload() and a failed load().
    if (rep.device_bytes_before > 0) {
      runtime::MemSettleOptions so;
      so.baseline_bytes = avail_before;
      so.expected_gain_bytes = rep.device_bytes_before;
      const auto res = runtime::wait_for_mem_available_to_settle(
          so, [] { return runtime::query_host_mem_available_bytes(); },
          [](uint32_t ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); });
      std::fprintf(stderr,
                   "[arcjet-unload] memory settle (%s): %s waited_ms=%u polls=%u "
                   "mem_available_mib(before/after)=%llu/%llu gain_mib=%llu expected_mib=%llu\n",
                   why, runtime::to_string(res.reason), res.waited_ms, res.polls,
                   static_cast<unsigned long long>(avail_before >> 20),
                   static_cast<unsigned long long>(res.end_bytes >> 20),
                   static_cast<unsigned long long>(res.gain_bytes >> 20),
                   static_cast<unsigned long long>(rep.device_bytes_before >> 20));
    }
    return rep;
  }

  // `dev_` is declared first so it is destroyed last: the runner (and everything it allocated)
  // goes before the context, kernel modules and allocator it uses.
  std::shared_ptr<runtime::ZeDeviceSession> dev_;
  std::unique_ptr<Qwen4Runner> runner_;
  /// Ticket 32b: per-request state. One context per request in flight (several when the server's
  /// scheduler interleaves them); `cur_` is the context of the request using the engine now. Context
  /// 0 is the legacy one (warm-up, tools, requests that never call `activate_sequence`).
  struct SeqCtx {
    std::vector<float> last_logits;
    uint32_t pending_token = 0;
    bool has_pending_token = false;
    std::deque<uint32_t> pending_mtp_tokens;
    uint64_t decode_tokens = 0;
    uint64_t grammar_redraws = 0;
    double decode_elapsed_s = 0.0;
    std::mt19937_64 rng{42ULL};
    bool request_mtp_line_printed = false;
    EngineStats stats{};
    bool in_flight = false;   // prefill_begin succeeded and end_sequence has not run
    bool track_busy = false;  // its slot is marked busy in the runner (sequence API only)
    bool has_vision = false;   // V05: its prompt carried pictures (set when its prefill began)
    bool slot_tail_trimmed = false;  // unconsumed bonus tokens trimmed on stop/cancel
    size_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    double prefill_secs = 0.0;  // engine time of this request's prefill turns (waits excluded)
    uint32_t context_cap_rows = 0;  // T36: per-sequence context cap (0 = engine max)
    ParkedSequence parked{};
    void* partial_res_hc_dev = nullptr;
    uint64_t partial_res_hc_cap_bytes = 0;
    uint64_t partial_res_hc_valid_bytes = 0;
  };

  /// V05: does this request's conversation carry pictures? Decided from the request's own context,
  /// never from whichever conversation happens to be bound: its flag set when its prefill began,
  /// the bound engine state while it is bound, and its parked cursor while it is parked.
  bool ctx_has_picture(const SeqCtx* c) const {
    if (c == nullptr) return false;
    if (c->has_vision) return true;
    if (c == cur_) return runner_ != nullptr && runner_->vision_request_active();
    return !c->parked.prefill.vision.empty();
  }

  std::map<uint64_t, std::unique_ptr<SeqCtx>> seqs_;
  SeqCtx idle_ctx_{};
  SeqCtx* cur_ = &idle_ctx_;
  uint64_t cur_id_ = 0;  // 0 = the legacy context
  std::vector<uint32_t> mtp_emitted_scratch_;
  std::atomic<uint64_t> incoming_req_epoch_{0};
  std::mutex idle_abort_mu_;
  std::function<bool()> idle_abort_cb_;
};

}  // namespace arcjet::models::qwen4

namespace arcjet {

std::shared_ptr<InferenceEngine> create_qwen4_engine() {
  return std::make_shared<models::qwen4::Qwen4InferenceEngine>();
}

std::shared_ptr<InferenceEngine> create_qwen4_engine(
    std::shared_ptr<runtime::ZeDeviceSession> session) {
  return std::make_shared<models::qwen4::Qwen4InferenceEngine>(std::move(session));
}

}  // namespace arcjet
