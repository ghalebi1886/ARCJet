#include "mtp_runner.h"
#include "decode_graph.h"
#include "dflash2_gpu.h"
#include "slot_pool.h"
#include "vision_rows.h"
#include "xe_gemm_i8.h"
#include "xe_seq_mrope.h"
#include "xe_seq_v16.h"

#include "arcjet/cpu_ops.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

#ifdef ARCJET_ENABLE_GPU
#include <level_zero/ze_api.h>
#endif

namespace arcjet::xe::seq {
// Defined in xe_seq_dispatch.cpp (QSA host policy); not declared in xe_dispatch.h.
uint32_t qsa_decode_splits(uint32_t pos0, uint32_t T) noexcept;
bool qsa_verify_shared_kv_active(uint32_t pos0, uint32_t T) noexcept;
bool qsa_q8g32_split_fast_enabled() noexcept;
}  // namespace arcjet::xe::seq

namespace arcjet::models::qwen4 {

void accumulate_mtp_depth_stats(MtpStats& stats, uint32_t drafted, uint32_t accepted) noexcept {
  const uint32_t k = (drafted > 4u) ? 4u : drafted;
  const uint32_t a = (accepted > k) ? k : accepted;
  for (uint32_t d = 1u; d <= k; ++d) {
    stats.depth_drafted[d]++;
    if (d <= a) stats.depth_accepted[d]++;
  }
}

void format_mtp_depth_telemetry(const MtpStats& stats, char* buf, size_t buf_bytes) noexcept {
  if (buf == nullptr || buf_bytes == 0u) return;
  char tmp[256];
  const int n0 = std::snprintf(tmp, sizeof(tmp), "depth=[");
  if (n0 < 0) {
    buf[0] = '\0';
    return;
  }
  size_t off = static_cast<size_t>(n0);
  uint32_t deepest = 0u;
  for (uint32_t d = 1u; d <= 4u; ++d) {
    if (stats.depth_drafted[d] > 0u) deepest = d;
  }
  for (uint32_t d = 1u; d <= deepest && off + 1u < sizeof(tmp); ++d) {
    const double pct =
        (stats.depth_drafted[d] > 0u)
            ? (100.0 * static_cast<double>(stats.depth_accepted[d]) /
               static_cast<double>(stats.depth_drafted[d]))
            : 0.0;
    const size_t room = sizeof(tmp) - off;
    const int w = std::snprintf(tmp + off, room, "%sd%u %llu/%llu %.1f%%", (d > 1u) ? ", " : "",
                                d, static_cast<unsigned long long>(stats.depth_accepted[d]),
                                static_cast<unsigned long long>(stats.depth_drafted[d]), pct);
    if (w < 0) break;
    off = (static_cast<size_t>(w) >= room) ? (sizeof(tmp) - 1u) : (off + static_cast<size_t>(w));
  }
  if (off + 1u < sizeof(tmp)) std::snprintf(tmp + off, sizeof(tmp) - off, "]");
  std::snprintf(buf, buf_bytes, "%s", tmp);
}

std::string format_mtp_depth_telemetry(const MtpStats& stats) {
  char buf[256];
  format_mtp_depth_telemetry(stats, buf, sizeof(buf));
  return std::string(buf);
}

void format_mtp_tree_cache_telemetry(const MtpStats& stats, char* buf, size_t buf_bytes) noexcept {
  if (buf == nullptr || buf_bytes == 0u) return;
  std::snprintf(buf, buf_bytes,
                "[arcjet-tree-cache] tree_steps=%llu tree_cache_hits=%llu tree_cache_misses=%llu "
                "hit_rate=%.1f%% evictions=%llu hetero_cache_hits=%llu hetero_cache_misses=%llu",
                static_cast<unsigned long long>(stats.tree_steps),
                static_cast<unsigned long long>(stats.tree_cache_hits),
                static_cast<unsigned long long>(stats.tree_cache_misses),
                stats.tree_cache_hit_rate() * 100.0,
                static_cast<unsigned long long>(stats.tree_cache_evictions),
                static_cast<unsigned long long>(stats.hetero_cache_hits),
                static_cast<unsigned long long>(stats.hetero_cache_misses));
}

bool mtp_should_log_tree_cache_stats(const MtpStats& stats) noexcept {
  return stats.tree_steps > 0u || stats.tree_cache_hits > 0u || stats.tree_cache_misses > 0u ||
         stats.hetero_cache_hits > 0u || stats.hetero_cache_misses > 0u;
}

v17::SpecCostModel v18_spec_cost_model(bool w8_dense, bool screened_lm_head) noexcept {
  if (!w8_dense) return v17::stage_a_cost_model();
  // Calibrated for v1.8 W8_XE dense backbone + 2LVL CPU head: heavier M=1 dense base with a
  // flatter M=1..4 slope (prevents mode=auto K=1 collapse on ~65% chat acceptance while keeping
  // the M=5 cliff so K=4 is not over-selected).
  v17::SpecCostModel m = v17::stage_a_cost_model();
  m.verify_ms = {0.0, 56.0, 62.0, 68.5, 75.5, 96.0, 112.0, 124.0, 144.0};
  m.draft_ms_per_token = screened_lm_head ? 1.55 : 1.75;
  m.rollback_ms_per_draft = 0.35;
  return m;
}

bool verify_two_level_head_eligible(uint32_t M,
                                    VerifyReadoutMode readout_mode,
                                    uint32_t requested_top_k,
                                    float min_p,
                                    bool forced_rows_available) noexcept {
  if (M == 0u || M > xe::gemv::kTwoLevelMaxM) return false;
  if (min_p > 0.0f) return false;
  if (readout_mode == VerifyReadoutMode::kGreedyArgmax) return true;
  if (readout_mode == VerifyReadoutMode::kPositionSampled) {
    return requested_top_k >= 1u && requested_top_k <= xe::gemv::kTwoLevelDefaultK2Sampled;
  }
  if (readout_mode == VerifyReadoutMode::kSparseTopK) {
    if (requested_top_k == 0u || requested_top_k > xe::gemv::kTwoLevelDefaultK2Sampled) {
      return false;
    }
    return forced_rows_available;
  }
  return false;
}

VerifyScreenPlan resolve_verify_screen_plan(uint32_t M,
                                            VerifyReadoutMode readout_mode,
                                            uint32_t requested_top_k,
                                            float min_p,
                                            bool tl_active,
                                            bool has_legacy_screened_head,
                                            bool forced_rows_available) noexcept {
  VerifyScreenPlan p{};
  const uint32_t eff_tl_k =
      (readout_mode == VerifyReadoutMode::kGreedyArgmax) ? 1u : requested_top_k;
  p.two_level_ok =
      tl_active &&
      verify_two_level_head_eligible(M, readout_mode, eff_tl_k, min_p, forced_rows_available);
  if (!p.two_level_ok && has_legacy_screened_head) {
    const uint32_t eff_leg_k =
        (readout_mode == VerifyReadoutMode::kGreedyArgmax) ? 1u : requested_top_k;
    const uint32_t sk =
        mtp_verify_screened_top_k(M, readout_mode, eff_leg_k, min_p, forced_rows_available);
    if (sk > 0u) {
      p.legacy_screen_top_k =
          (readout_mode == VerifyReadoutMode::kGreedyArgmax)
              ? 1u
              : mtp_verify_screened_top_k(M, readout_mode, xe::gemv::kScreenedMaxTopK - 1u, min_p,
                                          forced_rows_available);
    }
  }
  return p;
}

uint32_t sample_sparse_topk_philox(const xe::gemv::TokenSelectTopKOutput& topk,
                                   float temperature,
                                   float top_p,
                                   uint32_t top_k,
                                   uint64_t seed64,
                                   uint32_t seq_pos,
                                   uint32_t subseq) noexcept {
  uint32_t cnt = topk.header.count;
  if (cnt > xe::gemv::kTokenSelectMaxTopK) cnt = xe::gemv::kTokenSelectMaxTopK;
  if (top_k > 0u && cnt > top_k) cnt = top_k;
  if (cnt == 0u) return xe::gemv::kTokenSelectInvalidId;
  if (!(temperature > 0.0f)) return topk.candidates[0].id;

  const float max_l = topk.candidates[0].logit;
  double probs[xe::gemv::kTokenSelectMaxTopK]{};
  double z = 0.0;
  for (uint32_t i = 0u; i < cnt; ++i) {
    probs[i] = std::exp(static_cast<double>(topk.candidates[i].logit - max_l) /
                        static_cast<double>(temperature));
    z += probs[i];
  }
  uint32_t kept = cnt;
  double kept_z = z;
  if (top_p > 0.0f && top_p < 1.0f && z > 0.0) {
    double cum = 0.0;
    kept = 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
      cum += probs[i] / z;
      ++kept;
      if (cum >= static_cast<double>(top_p)) break;
    }
    kept_z = 0.0;
    for (uint32_t i = 0u; i < kept; ++i) kept_z += probs[i];
  }
  const uint32_t seed_lo = static_cast<uint32_t>(seed64 & 0xFFFFFFFFULL);
  const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);
  const auto ph = xe::gemv::philox4x32_10(seed_lo, seed_hi, seq_pos, subseq, 0u, 0u);
  const double u = static_cast<double>(xe::gemv::philox_uniform_01(ph.v[0])) * kept_z;
  double acc = 0.0;
  uint32_t picked = topk.candidates[kept - 1u].id;
  for (uint32_t i = 0u; i < kept; ++i) {
    acc += probs[i];
    if (u <= acc) {
      picked = topk.candidates[i].id;
      break;
    }
  }
  return picked;
}

namespace {

bool ascii_iequals_mtp_flag(const char* a, const char* b) noexcept {
  if (a == nullptr || b == nullptr) return false;
  while (*a != '\0' && *b != '\0') {
    const unsigned char ca = static_cast<unsigned char>(*a++);
    const unsigned char cb = static_cast<unsigned char>(*b++);
    const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + 32u) : ca;
    const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + 32u) : cb;
    if (la != lb) return false;
  }
  return *a == '\0' && *b == '\0';
}

bool parse_v21_bool_env(const char* env_value,
                        bool default_val,
                        const char* env_name,
                        std::atomic<bool>& warned) noexcept {
  if (env_value == nullptr || env_value[0] == '\0') return default_val;
  if (std::strcmp(env_value, "1") == 0 || ascii_iequals_mtp_flag(env_value, "true") ||
      ascii_iequals_mtp_flag(env_value, "yes") || ascii_iequals_mtp_flag(env_value, "on")) {
    return true;
  }
  if (std::strcmp(env_value, "0") == 0 || ascii_iequals_mtp_flag(env_value, "false") ||
      ascii_iequals_mtp_flag(env_value, "no") || ascii_iequals_mtp_flag(env_value, "off")) {
    return false;
  }
  if (!warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[MTP] WARNING: unrecognized %s='%s' (expected 1/true/on or 0/false/off); "
                 "using %s\n",
                 env_name, env_value, default_val ? "true" : "false");
  }
  return default_val;
}

}  // namespace

bool parse_block_verify_env(const char* env_value, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  bool valid = true;
  const bool val = arcjet::parse_block_verify_flag(env_value, default_val, &valid);
  if (!valid && !warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[MTP] WARNING: unrecognized ARCJET_BLOCK_VERIFY='%s' (expected 1/true/on or "
                 "0/false/off); using %s\n",
                 env_value ? env_value : "", default_val ? "true" : "false");
  }
  return val;
}

bool parse_stochastic_topk0_draft_env(const char* env_value, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_v21_bool_env(env_value, default_val, "ARCJET_STOCHASTIC_TOPK0_DRAFT", warned);
}

bool parse_grammar_fuse_mtp_env(const char* env_value, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_v21_bool_env(env_value, default_val, "ARCJET_GRAMMAR_FUSE_MTP", warned);
}

bool xe_matrix_plane_layout(ArcjetDType dtype,
                            size_t N,
                            size_t K,
                            uint16_t group_size,
                            bool has_zero_point,
                            XeMatrixPlaneLayout& out) noexcept {
  out = XeMatrixPlaneLayout{};
  if (N == 0u || K == 0u) return false;
  auto align_up_u64 = [](uint64_t v, uint64_t a) noexcept -> uint64_t {
    return ((v + a - 1ULL) / a) * a;
  };
  const uint64_t nb_cnt = (static_cast<uint64_t>(N) + 7ULL) >> 3u;
  uint16_t eff_gs = group_size;

  switch (dtype) {
    case ArcjetDType::FP16_XE: {
      const uint64_t kp = align_up_u64(K, 16ULL);
      out.plane_per_nb[0] = (kp / 16ULL) * 256ULL;
      out.n_planes = 1u;
      eff_gs = 0u;
      break;
    }
    case ArcjetDType::Q8_0_XE:
    case ArcjetDType::W8_XE: {
      eff_gs = (dtype == ArcjetDType::Q8_0_XE || eff_gs == 0u) ? 32u : eff_gs;
      if ((eff_gs % 32u) != 0u) return false;
      const uint64_t kp = align_up_u64(K, eff_gs);
      out.plane_per_nb[0] = (kp / 32ULL) * 256ULL;
      out.plane_per_nb[1] = (kp / eff_gs) * 16ULL;
      out.n_planes = 2u;
      break;
    }
    case ArcjetDType::W4_XE: {
      eff_gs = (eff_gs == 0u) ? 32u : eff_gs;
      if ((eff_gs % 32u) != 0u) return false;
      const uint64_t kp = align_up_u64(K, eff_gs);
      out.plane_per_nb[0] = (kp / 32ULL) * 128ULL;
      out.plane_per_nb[1] = (kp / eff_gs) * 16ULL;
      out.n_planes = 2u;
      if (has_zero_point) {
        out.plane_per_nb[2] = out.plane_per_nb[1];
        out.n_planes = 3u;
      }
      break;
    }
    case ArcjetDType::IQ4_XS_XE: {
      const uint64_t kp = align_up_u64(K, 256ULL);
      out.plane_per_nb[0] = (kp / 32ULL) * 128ULL;
      out.plane_per_nb[1] = (kp / 32ULL) * 8ULL;
      out.plane_per_nb[2] = (kp / 256ULL) * 16ULL;
      out.n_planes = 3u;
      eff_gs = 32u;
      break;
    }
    case ArcjetDType::Q4_K_XE: {
      const uint64_t kp = align_up_u64(K, 256ULL);
      out.plane_per_nb[0] = (kp / 32ULL) * 128ULL;
      out.plane_per_nb[1] = (kp / 32ULL) * 16ULL;
      out.plane_per_nb[2] = (kp / 256ULL) * 32ULL;
      out.n_planes = 3u;
      eff_gs = 32u;
      break;
    }
    case ArcjetDType::Q5_K_XE: {
      const uint64_t kp = align_up_u64(K, 256ULL);
      out.plane_per_nb[0] = (kp / 32ULL) * 128ULL;
      out.plane_per_nb[1] = (kp / 32ULL) * 32ULL;
      out.plane_per_nb[2] = (kp / 32ULL) * 16ULL;
      out.plane_per_nb[3] = (kp / 256ULL) * 32ULL;
      out.n_planes = 4u;
      eff_gs = 32u;
      break;
    }
    case ArcjetDType::Q6_K_XE: {
      const uint64_t kp = align_up_u64(K, 256ULL);
      out.plane_per_nb[0] = (kp / 32ULL) * 128ULL;
      out.plane_per_nb[1] = (kp / 32ULL) * 64ULL;
      out.plane_per_nb[2] = (kp / 16ULL) * 8ULL;
      out.plane_per_nb[3] = (kp / 256ULL) * 16ULL;
      out.n_planes = 4u;
      eff_gs = 32u;
      break;
    }
    case ArcjetDType::W6_XE: {
      eff_gs = (eff_gs == 0u) ? 64u : eff_gs;
      if (eff_gs != 32u && eff_gs != 64u) return false;
      const uint64_t kp = align_up_u64(K, eff_gs);
      out.plane_per_nb[0] = (kp / 32ULL) * 192ULL;
      out.plane_per_nb[1] = (kp / eff_gs) * 16ULL;
      out.n_planes = 2u;
      break;
    }
    case ArcjetDType::W5_XE: {
      eff_gs = (eff_gs == 0u) ? 64u : eff_gs;
      if (eff_gs != 32u && eff_gs != 64u) return false;
      const uint64_t kp = align_up_u64(K, 64ULL);
      out.plane_per_nb[0] = (kp / 64ULL) * 320ULL;
      out.plane_per_nb[1] = (kp / eff_gs) * 16ULL;
      out.n_planes = 2u;
      break;
    }
    default:
      return false;
  }

  out.eff_group_size = eff_gs;
  uint64_t off = 0ULL;
  for (uint32_t p = 0u; p < out.n_planes; ++p) {
    out.plane_offset[p] = off;
    off += nb_cnt * out.plane_per_nb[p];
  }
  out.total_bytes = off;
  return out.total_bytes > 0ULL;
}

bool requant_xe_chunk_rows_to_w4_xe_sym(ArcjetDType dtype,
                                        const uint8_t* const* chunk_planes,
                                        uint32_t n_planes,
                                        const uint64_t* plane_per_nb,
                                        size_t src_nb0,
                                        size_t src_nb_count,
                                        const uint32_t* src_rows,
                                        size_t count,
                                        size_t dst_row0,
                                        uint8_t* w4_p1,
                                        uint8_t* w4_p2,
                                        size_t K,
                                        uint16_t src_group_size,
                                        bool src_has_zero_point) {
  if (count == 0u) return true;
  if (!chunk_planes || !plane_per_nb || !src_rows || !w4_p1 || !w4_p2 || K == 0u ||
      n_planes == 0u || n_planes > 4u || src_nb_count == 0u) {
    return false;
  }
  uint64_t single_blk_bytes = 0ULL;
  for (uint32_t p = 0u; p < n_planes; ++p) {
    if (chunk_planes[p] == nullptr || plane_per_nb[p] == 0ULL) return false;
    single_blk_bytes += plane_per_nb[p];
  }

  const size_t kb4 = ((K + 31u) / 32u);
  const size_t eff_gs =
      (dtype == ArcjetDType::Q8_0_XE)
          ? 32u
          : ((src_group_size == 0u)
                 ? ((dtype == ArcjetDType::W6_XE || dtype == ArcjetDType::W5_XE) ? 64u : 32u)
                 : src_group_size);

  std::vector<uint8_t> blk_in(static_cast<size_t>(single_blk_bytes));
  std::vector<float> deq_blk(8u * K, 0.0f);
  size_t cached_snb = ~size_t{0};

  for (size_t i = 0u; i < count; ++i) {
    const size_t sr = static_cast<size_t>(src_rows[i]);
    if (sr < src_nb0 * 8u) return false;
    const size_t snb = (sr >> 3) - src_nb0;
    if (snb >= src_nb_count) return false;
    if (snb != cached_snb) {
      size_t dst_off = 0u;
      for (uint32_t p = 0u; p < n_planes; ++p) {
        const size_t pb = static_cast<size_t>(plane_per_nb[p]);
        std::memcpy(blk_in.data() + dst_off, chunk_planes[p] + snb * pb, pb);
        dst_off += pb;
      }
      if (!cpu::dequant_matrix(dtype, blk_in.data(), deq_blk.data(), /*N=*/8u, K, eff_gs,
                               src_has_zero_point)) {
        return false;
      }
      cached_snb = snb;
    }

    const float* row = deq_blk.data() + (sr & 7u) * K;
    const size_t dr = dst_row0 + i;
    const size_t dnb = dr >> 3;
    const size_t dlane = dr & 7u;

    for (size_t kb = 0u; kb < kb4; ++kb) {
      const size_t c0 = kb * 32u;
      const size_t c1 = std::min(K, c0 + 32u);
      float smax = 0.0f;
      for (size_t c = c0; c < c1; ++c) {
        if (std::fabs(row[c]) > std::fabs(smax)) smax = row[c];
      }
      const uint16_t d16 = cpu::fp32_to_fp16(smax / -8.0f);
      const float d = cpu::fp16_to_fp32(d16);
      const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;

      for (size_t u = 0u; u < 4u; ++u) {
        uint32_t packed = 0u;
        for (size_t nib = 0u; nib < 8u; ++nib) {
          const size_t c = c0 + u * 8u + nib;
          int qi = 8;
          if (c < K) {
            qi = static_cast<int>(std::lround(row[c] * id)) + 8;
            qi = std::clamp(qi, 0, 15);
          }
          packed |= (static_cast<uint32_t>(qi & 0x0F) << (nib * 4u));
        }
        const size_t byte_off = ((dnb * kb4 + kb) * 32u + u * 8u + dlane) * 4u;
        w4_p1[byte_off + 0u] = static_cast<uint8_t>(packed & 0xFFu);
        w4_p1[byte_off + 1u] = static_cast<uint8_t>((packed >> 8u) & 0xFFu);
        w4_p1[byte_off + 2u] = static_cast<uint8_t>((packed >> 16u) & 0xFFu);
        w4_p1[byte_off + 3u] = static_cast<uint8_t>((packed >> 24u) & 0xFFu);
      }

      const size_t s_off = ((dnb * kb4 + kb) * 8u + dlane) * 2u;
      w4_p2[s_off + 0u] = static_cast<uint8_t>(d16 & 0xFFu);
      w4_p2[s_off + 1u] = static_cast<uint8_t>((d16 >> 8u) & 0xFFu);
    }
  }
  return true;
}

bool v18_prefer_wide_copy_block_before_cascade(bool copy_block_active,
                                               bool prompt_lookup_enabled,
                                               bool sampled,
                                               bool sampled_copy_block_enabled) noexcept {
  if (!copy_block_active || !prompt_lookup_enabled) return false;
  return sampled ? sampled_copy_block_enabled : true;
}

void record_v18_cascade_step_stats(MtpStats& stats,
                                   uint32_t drafted_nodes,
                                   uint32_t accepted_tokens,
                                   uint32_t emitted_tokens,
                                   uint32_t ng_drafted,
                                   uint32_t ng_accepted,
                                   bool is_tree,
                                   bool accepted_secondary,
                                   double draft_ms,
                                   double verify_ms,
                                   double rollback_ms) noexcept {
  stats.total_steps++;
  stats.tree_steps++;
  stats.tree_spec_active = true;
  stats.tree_drafted_nodes += drafted_nodes;
  stats.tree_accepted_tokens += accepted_tokens;
  if (accepted_secondary) stats.tree_secondary_accepts++;
  stats.total_drafted += drafted_nodes;
  stats.total_accepted += accepted_tokens;
  stats.total_emitted += emitted_tokens;
  if (ng_drafted > 0u) {
    stats.lookup_steps++;
    stats.lookup_proposals += ng_drafted;
    stats.lookup_accepted += ng_accepted;
    stats.tree_suffix_accepts += ng_accepted;
  } else if (!is_tree && drafted_nodes >= 1u && drafted_nodes <= Qwen4MtpRunner::kMaxDraftK) {
    stats.k_histogram[drafted_nodes]++;
    accumulate_mtp_depth_stats(stats, drafted_nodes, accepted_tokens);
  }
  stats.draft_ms += draft_ms;
  stats.verify_ms += verify_ms;
  stats.rollback_ms += rollback_ms;
}

uint64_t hetero_staging_host_bytes(uint32_t max_tokens,
                                   uint32_t hidden_size,
                                   uint32_t top_k) noexcept {
  if (max_tokens == 0u || hidden_size == 0u || top_k == 0u) return 0ULL;
  if (max_tokens > runtime::kHeteroMaxTokens || top_k > runtime::kHeteroMaxTopK) return 0ULL;
  auto align64 = [](uint64_t v) noexcept { return (v + 63ULL) & ~63ULL; };
  const uint64_t act_bytes =
      static_cast<uint64_t>(max_tokens) * static_cast<uint64_t>(hidden_size) * sizeof(float);
  const uint64_t ids_bytes =
      static_cast<uint64_t>(max_tokens) * static_cast<uint64_t>(top_k) * sizeof(uint32_t);
  const uint64_t wts_bytes =
      static_cast<uint64_t>(max_tokens) * static_cast<uint64_t>(top_k) * sizeof(float);
  return align64(act_bytes) + align64(act_bytes) + align64(ids_bytes) + align64(wts_bytes);
}

HeteroVerifyStepPlan plan_hetero_verify_step(uint32_t num_layers,
                                             bool cache_hit,
                                             bool mutable_supported) noexcept {
  HeteroVerifyStepPlan p{};
  if (num_layers == 0u) return p;
  const bool need_record = !(cache_hit && mutable_supported);
  p.pre_moe_records = need_record ? num_layers : 0u;
  p.post_moe_records = need_record ? num_layers : 0u;
  p.head_records = need_record ? 1u : 0u;
  // All D2H copies are folded into pre_moe_cl[l], and all H2D + hc_combine steps are folded into
  // pre_moe_cl[l+1] / head_cl: zero separate download/upload/tree_commit_cl_ submits!
  p.separate_d2h_submits = 0u;
  p.separate_h2d_submits = 0u;
  p.separate_commit_submits = 0u;
  p.total_submits = 2u * num_layers + 1u;
  return p;
}

// ============================================================================
// Ticket 21 -- KV-only MTP prompt pass: pure host-side decisions
// ============================================================================

MtpPromptKvEnv parse_mtp_prompt_kv_env(const char* env_value) noexcept {
  if (env_value == nullptr || env_value[0] == '\0') return MtpPromptKvEnv::Unset;
  if (std::strcmp(env_value, "1") == 0 || std::strcmp(env_value, "true") == 0 ||
      std::strcmp(env_value, "on") == 0) {
    return MtpPromptKvEnv::On;
  }
  if (std::strcmp(env_value, "0") == 0 || std::strcmp(env_value, "false") == 0 ||
      std::strcmp(env_value, "off") == 0) {
    return MtpPromptKvEnv::Off;
  }
  return MtpPromptKvEnv::Invalid;
}

QsaDiskGeometry qsa_disk_geometry(uint32_t kv_heads, uint32_t head_dim, uint32_t indexer_head_dim,
                                  uint32_t compress_ratio) noexcept {
  QsaDiskGeometry g;
  g.kv_row = static_cast<uint64_t>(kv_heads) * head_dim * 2u;
  g.idx_row = static_cast<uint64_t>(indexer_head_dim) * 2u;
  g.kpool = (compress_ratio > 0u) ? compress_ratio : 4u;
  return g;
}

void mtp_prompt_kv_disk_layout(const QsaDiskGeometry& g,
                               MtpPromptKvDiskView (&out)[kMtpPromptKvDiskSections]) noexcept {
  out[0] = {nullptr, g.kv_row, 1u};
  out[1] = {nullptr, g.kv_row, 1u};
  out[2] = {nullptr, g.idx_row, 1u};
  out[3] = {nullptr, g.idx_row, g.kpool};
}

bool mtp_prompt_kv_resolve(MtpPromptKvEnv env, bool default_on) noexcept {
  switch (env) {
    case MtpPromptKvEnv::Unset: return default_on;
    case MtpPromptKvEnv::On: return true;
    case MtpPromptKvEnv::Off:
    case MtpPromptKvEnv::Invalid: return false;
  }
  return false;
}

MtpPromptKvPlan plan_mtp_prompt_kv_chunk(bool enabled,
                                         bool ready,
                                         const MtpPromptChunkInfo& info,
                                         uint32_t pos0,
                                         uint32_t T,
                                         uint32_t max_seq_len,
                                         uint32_t batch) noexcept {
  MtpPromptKvPlan p{};
  if (!enabled || !info.is_prompt || T == 0u) return p;  // not a prompt chunk: silent no-op
  const uint32_t rows = info.has_next ? T : (T - 1u);
  if (rows == 0u) return p;  // final one-token chunk: its slot belongs to the first draft step
  if (!ready || pos0 >= max_seq_len || rows > (max_seq_len - pos0)) {
    p.fallback = true;  // guards the uint32 add: the rows must fit inside the MTP KV arena
    return p;
  }
  if (batch == 0u) batch = 1u;
  p.run = true;
  p.slot_lo = pos0;
  p.rows = rows;
  p.batches = (rows + batch - 1u) / batch;
  return p;
}

void fill_mtp_prompt_kv_ids(const uint32_t* chunk_tokens,
                            uint32_t T,
                            const MtpPromptChunkInfo& info,
                            uint32_t first_row,
                            uint32_t n,
                            uint32_t* out) noexcept {
  for (uint32_t i = 0u; i < n; ++i) {
    const uint32_t row = first_row + i;
    out[i] = (row + 1u < T) ? chunk_tokens[row + 1u] : info.next_token;
  }
}

MtpPromptKvRestorePlan plan_mtp_prompt_kv_restore(bool enabled,
                                                  uint32_t restore_pos,
                                                  uint32_t lcp,
                                                  uint32_t mtp_seq_len,
                                                  uint32_t dirty_end) noexcept {
  MtpPromptKvRestorePlan d{};
  if (!enabled || lcp == 0u) return d;
  uint32_t keep = restore_pos;
  if (lcp - 1u < keep) keep = lcp - 1u;
  if (mtp_seq_len < keep) keep = mtp_seq_len;
  if (keep == 0u) return d;
  d.keep = true;
  d.keep_slots = keep;
  d.zero_lo = keep;
  d.zero_hi = (dirty_end > keep) ? dirty_end : keep;
  d.gap = (restore_pos > keep) && (restore_pos - keep > kMtpPromptKvMaxHoleSlots);
  return d;
}

MtpPromptKvDiskRows mtp_prompt_kv_disk_rows(uint32_t pos, uint32_t kpool) noexcept {
  MtpPromptKvDiskRows r{};
  if (pos == 0u) return r;
  r.slots = pos - 1u;  // slot pos - 1 pairs with the token AT pos, which no lookup compared
  r.pool_rows = mtp_prompt_kv_pool_rows_kept(r.slots, kpool);
  return r;
}

MtpPromptKvDiskCapturePlan plan_mtp_prompt_kv_disk_capture(bool pass_enabled,
                                                           bool history_ok,
                                                           uint32_t P,
                                                           uint32_t mtp_seq_len) noexcept {
  MtpPromptKvDiskCapturePlan d{};
  if (!pass_enabled) {
    d.reason = "MTP prompt pass off";
    return d;
  }
  if (!history_ok) {
    d.reason = "MTP prompt history incomplete";
    return d;
  }
  if (P < 2u) {
    d.reason = "prefix too short";
    return d;
  }
  d.valid_slots = (mtp_seq_len < P - 1u) ? mtp_seq_len : (P - 1u);
  if (d.valid_slots == 0u) {
    d.reason = "MTP layer has not reached any slot";
    return d;
  }
  d.include = true;
  return d;
}

MtpPromptKvDiskZeroRanges mtp_prompt_kv_disk_zero_ranges(uint32_t valid_slots,
                                                         uint32_t kpool) noexcept {
  MtpPromptKvDiskZeroRanges z{};
  z.raw_lo = valid_slots;
  z.pool_lo = mtp_prompt_kv_pool_rows_kept(valid_slots, kpool);
  return z;
}

MtpPromptKvDiskRestorePlan plan_mtp_prompt_kv_disk_restore(bool pass_enabled,
                                                           bool entry_has_rows,
                                                           uint32_t pos,
                                                           uint32_t kpool) noexcept {
  MtpPromptKvDiskRestorePlan d{};
  if (!pass_enabled) {
    d.reason = "MTP prompt pass off";
    return d;
  }
  if (!entry_has_rows) {
    d.reason = "entry holds no MTP rows";
    return d;
  }
  d.rows = mtp_prompt_kv_disk_rows(pos, kpool);
  if (d.rows.slots == 0u) {
    d.reason = "prefix too short";
    return d;
  }
  d.restore = true;
  return d;
}

namespace {

inline uint64_t align_up_64(uint64_t v) noexcept {
  return (v + 63ULL) & ~63ULL;
}

// Engram conv1d ring depth in rows ((kernel - 1) * dilation = 9), shared by the snapshot, restore and
// rewind paths so they cannot disagree.
constexpr uint32_t kPleRingRows = (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;

class BumpCarver {
 public:
  uint64_t reserve(uint64_t bytes) noexcept {
    const uint64_t off = offset_;
    offset_ = align_up_64(offset_ + bytes);
    return off;
  }
  uint64_t total_bytes() const noexcept { return offset_; }

 private:
  uint64_t offset_ = 0;
};

// Ticket 03: fixed-grid partition for `qsa_indexer_scores_i8_xmx_prefill_kernel` (4x128 shape).
// Query tiles (`n_qtiles = ceil(T / 8)`) occupy the low grid dimensions and `splits` the rest; the
// per-split pool range is patched per step (`blocks_per_split`, a multiple of 16 so every 16-pool
// tile is aligned to its split boundary and per-score results are independent of the partition).
inline uint32_t mtp_i8_align16(uint32_t v) noexcept { return (v + 15u) & ~15u; }

inline uint32_t mtp_i8_score_splits(uint32_t T) noexcept {
  const uint32_t n_qtiles = (T + 7u) >> 3;
  const uint32_t s = 32u / std::max(1u, n_qtiles);
  return std::max(1u, s);
}

[[maybe_unused]] inline uint32_t mtp_i8_score_wgs(uint32_t T) noexcept {
  const uint32_t n_qtiles = std::max(1u, (T + 7u) >> 3);
  return n_qtiles * mtp_i8_score_splits(T);
}

inline uint32_t mtp_i8_blocks_per_split(uint32_t max_pools, uint32_t splits) noexcept {
  if (splits == 0u) splits = 1u;
  const uint32_t per = (max_pools + splits - 1u) / splits;
  return mtp_i8_align16(std::max(16u, per));
}

inline uint32_t choose_qsa_splits(uint32_t M,
                                  uint32_t num_q_heads,
                                  uint32_t num_kv_heads) noexcept {
  const uint32_t gqa_group = num_q_heads / num_kv_heads;
  const uint32_t q_chunks = (gqa_group + 7u) >> 3;
  const uint32_t base_wgs = M * num_kv_heads * q_chunks;
  uint32_t splits = (64u + base_wgs - 1u) / base_wgs;
  if (splits < 1u) splits = 1u;
  if (splits > 32u) splits = 32u;
  return splits;
}

#ifdef ARCJET_ENABLE_GPU
constexpr const char* kModHcNorm = "hc_and_norm";
constexpr const char* kModGemvOpt = "xe_gemv_opt";
constexpr const char* kModEngram = "engram_conv";
constexpr const char* kModQsa = "qsa_fused";
constexpr uint32_t kMtpIdxScoreWgs = 32u;

template <typename T>
inline Result<void> ze_set_arg(ze_kernel_handle_t kern, uint32_t idx, const T& val) {
  const ze_result_t rc = zeKernelSetArgumentValue(kern, idx, sizeof(T), &val);
  if (rc != ZE_RESULT_SUCCESS) {
    std::ostringstream oss;
    oss << "mtp zeKernelSetArgumentValue(idx=" << idx << ") failed rc=0x" << std::hex
        << static_cast<uint32_t>(rc);
    return Result<void>::Err(ErrorCode::GPU_ERROR, oss.str());
  }
  return Result<void>::Ok();
}

inline Result<void> ze_launch_1d(const xe::XeExecContext& exec,
                                 ze_kernel_handle_t kern,
                                 uint32_t gx,
                                 uint32_t lx) {
  auto cl = static_cast<ze_command_list_handle_t>(exec.cmd_list);
  if (!cl) return Result<void>::Err(ErrorCode::GPU_ERROR, "Null command list");
  ze_result_t rc = zeKernelSetGroupSize(kern, lx, 1u, 1u);
  if (rc != ZE_RESULT_SUCCESS) {
    std::ostringstream oss;
    oss << "mtp zeKernelSetGroupSize(" << lx << ") failed rc=0x" << std::hex
        << static_cast<uint32_t>(rc);
    return Result<void>::Err(ErrorCode::GPU_ERROR, oss.str());
  }
  ze_group_count_t gc{gx, 1u, 1u};
  rc = zeCommandListAppendLaunchKernel(cl, kern, &gc, nullptr, 0u, nullptr);
  if (rc != ZE_RESULT_SUCCESS) {
    std::ostringstream oss;
    oss << "mtp zeCommandListAppendLaunchKernel failed rc=0x" << std::hex
        << static_cast<uint32_t>(rc);
    return Result<void>::Err(ErrorCode::GPU_ERROR, oss.str());
  }
  return Result<void>::Ok();
}

Result<void> launch_hc_combine_rms_norm_f4(const xe::XeExecContext& exec_nb,
                                           runtime::ZeModuleCache* modules,
                                           float* res_hc_dev,
                                           const float* y_dev,
                                           const float* inject_dev,
                                           const float* w_norm_dev,
                                           float* x_norm_dev,
                                           uint32_t T,
                                           uint32_t hc_count,
                                           uint32_t hidden_size,
                                           float eps) {
  auto kres = modules->get_kernel(kModHcNorm, "hc_combine_rms_norm_f4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t dim4 = hidden_size >> 2;
  uint32_t a = 0;
  auto r = ze_set_arg(k, a++, res_hc_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, y_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, inject_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, w_norm_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, T); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, hc_count); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, dim4); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, eps); if (!r.ok()) return r;
  return ze_launch_1d(exec_nb, k, T * hc_count, 128u);
}

// v15 T16: draft M=1 HC mix through the decode graph's fused gemv_opt kernels.
// Mirrors decode_graph.cpp helpers (internal linkage per TU); eligibility/geometry comes from
// xe::mtp::draft_hc_mix_geometry so host tests can pin the launch contract.
inline uint32_t mtp_hc_group_size_to_shift(ArcjetDType dtype, uint16_t gs) noexcept {
  if (dtype == ArcjetDType::Q8_0_XE) return 0u;
  const uint32_t eff = (gs == 0u) ? 32u : static_cast<uint32_t>(gs);
  if (eff <= 32u) return 0u;
  uint32_t shift = 0u;
  uint32_t v = eff >> 5;
  while (v > 1u) {
    v >>= 1;
    ++shift;
  }
  return shift;
}

inline const char* mtp_hc_down_kernel_name(ArcjetDType dtype) noexcept {
  switch (dtype) {
    case ArcjetDType::FP16_XE: return "hc_down_silu_split_fp16_xe";
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE: return "hc_down_silu_split_w8_xe";
    case ArcjetDType::W4_XE: return "hc_down_silu_split_w4_xe";
    case ArcjetDType::IQ4_XS_XE: return "hc_down_silu_split_iq4_xs_xe";
    case ArcjetDType::Q4_K_XE: return "hc_down_silu_split_q4_k_xe";
    case ArcjetDType::Q5_K_XE: return "hc_down_silu_split_q5_k_xe";
    case ArcjetDType::Q6_K_XE: return "hc_down_silu_split_q6_k_xe";
    default: return nullptr;
  }
}

inline const char* mtp_hc_up_kernel_name(ArcjetDType dtype) noexcept {
  switch (dtype) {
    case ArcjetDType::FP16_XE: return "hc_up_mix_collapse_fp16_xe";
    case ArcjetDType::W8_XE:
    case ArcjetDType::Q8_0_XE: return "hc_up_mix_collapse_w8_xe";
    case ArcjetDType::W4_XE: return "hc_up_mix_collapse_w4_xe";
    case ArcjetDType::IQ4_XS_XE: return "hc_up_mix_collapse_iq4_xs_xe";
    case ArcjetDType::Q4_K_XE: return "hc_up_mix_collapse_q4_k_xe";
    case ArcjetDType::Q5_K_XE: return "hc_up_mix_collapse_q5_k_xe";
    case ArcjetDType::Q6_K_XE: return "hc_up_mix_collapse_q6_k_xe";
    default: return nullptr;
  }
}

// v15 T16: fused post-FFN shared-expert gate add + HC combine + next-subblock RMSNorm
// (bit-identical to shared_expert_gate_add_f4_kernel + hc_combine_rms_norm_f4_kernel at T = 1).
// Same kernel as decode_graph.cpp; y_old_dev is read-only and y_sub is not rewritten.
Result<void> launch_draft_shared_gate_hc_combine_rms_norm_f4(
    const xe::XeExecContext& exec_nb,
    runtime::ZeModuleCache* modules,
    const float* mixed_dev,
    const float* w_gate_dev,
    const float* sh_out_dev,
    const float* y_old_dev,
    float* res_hc_dev,
    const float* inject_dev,
    const float* w_norm_dev,
    float* x_norm_dev,
    uint32_t hc_count,
    uint32_t hidden_size,
    float eps) {
  auto kres = modules->get_kernel(kModHcNorm, "shared_gate_hc_combine_rms_norm_f4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t one = 1u;
  const uint32_t dim4 = hidden_size >> 2;
  uint32_t a = 0;
  auto r = ze_set_arg(k, a++, mixed_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, w_gate_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, sh_out_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, y_old_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, res_hc_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, inject_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, w_norm_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, hc_count); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, dim4); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, eps); if (!r.ok()) return r;
  return ze_launch_1d(exec_nb, k, hc_count, 128u);
}

// v15 T16: draft M=1 HC mix on the decode graph's fused gemv_opt kernels
// (hc_down_silu_split_* contiguous chunks + hc_up_mix_collapse_*), same math as decode
// record_hc_mix_fused. Requires xe::mtp::draft_hc_mix_geometry to have accepted the weights.
Result<void> record_draft_hc_mix_fused(runtime::PreRecordedCmdList& cl,
                                       const xe::XeExecContext& exec_nb,
                                       const ArcjetModelConfig& cfg,
                                       runtime::ZeModuleCache* modules,
                                       Qwen4State* state,
                                       const HcLayerWeights& hc,
                                       const float* res_hc_dev,
                                       bool with_inject,
                                       bool skip_norm,
                                       const xe::mtp::DraftHcMixGeometry& geo) {
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t LR = cfg.hc_lowrank;
  if (!skip_norm) {
    auto r = xe::seq::grouped_rms_norm(exec_nb, res_hc_dev, hc.w_norm, state->x_norm_dev, 1u, HC,
                                       D, cfg.rms_norm_eps);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  }

  const auto& w_dn = hc.fused_down_inject ? hc.w_down_inject : hc.w_down;
  const char* kdown = mtp_hc_down_kernel_name(w_dn.dtype);
  if (kdown == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "draft hc fused: unsupported down dtype");
  }
  auto kres = modules->get_kernel(kModGemvOpt, kdown);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t kd = kres.value();
  const uint32_t gs_shift_dn = mtp_hc_group_size_to_shift(w_dn.dtype, w_dn.group_size);
  const uint32_t hz_dn = w_dn.has_zero_point ? 1u : 0u;
  float* inj_ptr = (with_inject && !geo.deferred_inject) ? state->inject_dev : nullptr;
  uint32_t a = 0;
  auto r = ze_set_arg(kd, a++, w_dn.data); if (!r.ok()) return r;
  r = ze_set_arg(kd, a++, state->x_norm_dev); if (!r.ok()) return r;
  r = ze_set_arg(kd, a++, state->lo_dev); if (!r.ok()) return r;
  r = ze_set_arg(kd, a++, inj_ptr); if (!r.ok()) return r;
  r = ze_set_arg(kd, a++, w_dn.rows); if (!r.ok()) return r;
  r = ze_set_arg(kd, a++, w_dn.cols); if (!r.ok()) return r;
  r = ze_set_arg(kd, a++, gs_shift_dn); if (!r.ok()) return r;
  r = ze_set_arg(kd, a++, hz_dn); if (!r.ok()) return r;
  r = ze_set_arg(kd, a++, LR); if (!r.ok()) return r;
  r = ze_set_arg(kd, a++, HC); if (!r.ok()) return r;
  r = ze_set_arg(kd, a++, 0u); if (!r.ok()) return r;  // nb_offset
  r = ze_launch_1d(exec_nb, kd, geo.down_groups, geo.down_local_x);
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  const char* kup = mtp_hc_up_kernel_name(hc.w_up.dtype);
  if (kup == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "draft hc fused: unsupported up dtype");
  }
  kres = modules->get_kernel(kModGemvOpt, kup);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t ku = kres.value();
  const uint32_t gs_shift_up = mtp_hc_group_size_to_shift(hc.w_up.dtype, hc.w_up.group_size);
  const uint32_t hz_up = hc.w_up.has_zero_point ? 1u : 0u;
  a = 0;
  r = ze_set_arg(ku, a++, hc.w_up.data); if (!r.ok()) return r;
  r = ze_set_arg(ku, a++, state->lo_dev); if (!r.ok()) return r;
  r = ze_set_arg(ku, a++, state->x_norm_dev); if (!r.ok()) return r;
  r = ze_set_arg(ku, a++, state->mixed_dev); if (!r.ok()) return r;
  r = ze_set_arg(ku, a++, D); if (!r.ok()) return r;
  r = ze_set_arg(ku, a++, hc.w_up.cols); if (!r.ok()) return r;
  r = ze_set_arg(ku, a++, gs_shift_up); if (!r.ok()) return r;
  r = ze_set_arg(ku, a++, hz_up); if (!r.ok()) return r;
  r = ze_set_arg(ku, a++, HC); if (!r.ok()) return r;
  r = ze_set_arg(ku, a++, geo.up_k_par); if (!r.ok()) return r;
  r = ze_launch_1d(exec_nb, ku, geo.up_groups, geo.up_local_x);
  if (!r.ok()) return r;

  if (geo.deferred_inject) {
    // The inject-only tail writes disjoint rows after the up launch; one shared barrier follows.
    kres = modules->get_kernel(kModGemvOpt, kdown);
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    kd = kres.value();
    a = 0;
    r = ze_set_arg(kd, a++, w_dn.data); if (!r.ok()) return r;
    r = ze_set_arg(kd, a++, state->x_norm_dev); if (!r.ok()) return r;
    r = ze_set_arg(kd, a++, state->lo_dev); if (!r.ok()) return r;
    r = ze_set_arg(kd, a++, state->inject_dev); if (!r.ok()) return r;
    r = ze_set_arg(kd, a++, w_dn.rows); if (!r.ok()) return r;
    r = ze_set_arg(kd, a++, w_dn.cols); if (!r.ok()) return r;
    r = ze_set_arg(kd, a++, gs_shift_dn); if (!r.ok()) return r;
    r = ze_set_arg(kd, a++, hz_dn); if (!r.ok()) return r;
    r = ze_set_arg(kd, a++, LR); if (!r.ok()) return r;
    r = ze_set_arg(kd, a++, HC); if (!r.ok()) return r;
    r = ze_set_arg(kd, a++, geo.deferred_nb_offset); if (!r.ok()) return r;
    r = ze_launch_1d(exec_nb, kd, geo.deferred_nb_tail, geo.deferred_k_par * 8u);
    if (!r.ok()) return r;
  }
  return cl.append_barrier();
}

inline bool can_coschedule_moe(const MoeLayerWeights& moe, bool flag_enabled) noexcept {
  if (!flag_enabled) return false;
  // Shared experts (w_sh_*) use dense matvec_f32 (supports W6_XE/W5_XE); only routed experts
  // (w_exp_*) must use a fused moe_swiglu_decode dtype so private scratch never races with w_sh_*.
  auto is_cosched_routed_dtype = [](ArcjetDType dt) noexcept {
    return dt != ArcjetDType::FP32 && dt != ArcjetDType::W6_XE && dt != ArcjetDType::W5_XE;
  };
  return moe.w_sh_gate.dtype != ArcjetDType::FP32 &&
         moe.w_sh_up.dtype != ArcjetDType::FP32 &&
         moe.w_sh_down.dtype != ArcjetDType::FP32 &&
         is_cosched_routed_dtype(moe.w_exp_gate.dtype) &&
         is_cosched_routed_dtype(moe.w_exp_down.dtype) &&
         moe.w_exp_gate.dtype == moe.w_exp_up.dtype &&
         moe.w_exp_gate.group_size == moe.w_exp_up.group_size &&
         xe::quant_w4_zp_mode(moe.w_exp_gate) == xe::quant_w4_zp_mode(moe.w_exp_up);
}

Result<uint64_t> cmdlist_next_id_cb(void* user) {
  return static_cast<runtime::PreRecordedCmdList*>(user)->next_mutable_command_id();
}

Result<void> cmdlist_reg_u32_cb(void* user,
                                uint64_t cmd_id,
                                uint32_t arg_index,
                                const uint32_t* value_ptr) {
  return static_cast<runtime::PreRecordedCmdList*>(user)->register_mutable_u32_arg(
      cmd_id, arg_index, value_ptr);
}
#endif

inline uint32_t f32_to_u32_bits(float v) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(uint32_t));
  return bits;
}

inline Result<void> verify_linear_op(const xe::XeExecContext& exec,
                                     const xe::QuantMatrixView& W,
                                     const float* x_dev,
                                     float* y_dev,
                                     uint32_t T,
                                     bool is_router,
                                     const xe::mtp::VerifyDispatchOptions& opts) {
  const xe::mtp::VerifyLinearRoute route =
      xe::mtp::plan_verify_linear_route(W, T, is_router, opts);
  // GemmWorkspace::a_buf / a_scale is shared singleton scratch across matmul_f32 calls, so ALWAYS
  // force auto_barrier = true on kGemmPrefill even when caller passed exec_nb!
  xe::XeExecContext exec_eff = exec;
  if (route == xe::mtp::VerifyLinearRoute::kGemmPrefill) {
    exec_eff.auto_barrier = true;
  }
  return xe::mtp::dispatch_verify_linear(exec_eff, W, x_dev, y_dev, T, is_router, opts);
}

inline Result<void> linear_op(const xe::XeExecContext& exec,
                              const xe::QuantMatrixView& W,
                              const float* x_dev,
                              float* y_dev,
                              uint32_t T,
                              bool use_xmx_wide = false,
                              bool is_router = false) {
  xe::mtp::VerifyDispatchOptions opts = xe::mtp::verify_dispatch_options_from_env();
  opts.force_dense_xmx_wide = use_xmx_wide && (T >= 9u) && !opts.force_simt;
  return verify_linear_op(exec, W, x_dev, y_dev, T, is_router, opts);
}

// Temperature + top-p over candidates already sorted best-first and cut to top-k.
void finish_filtered_probs(const std::vector<std::pair<uint32_t, float>>& cands,
                           uint32_t best_id,
                           float max_l,
                           float temperature,
                           float top_p,
                           std::vector<SparseProb>& probs_out) {
  const double inv_t = 1.0 / static_cast<double>(temperature);
  probs_out.reserve(cands.size());
  double sum = 0.0;
  for (const auto& [tid, lv] : cands) {
    const double p = std::exp(static_cast<double>(lv - max_l) * inv_t);
    probs_out.push_back({tid, p});
    sum += p;
  }
  if (sum <= 0.0) {
    probs_out.assign(1u, {best_id, 1.0});
    return;
  }
  for (auto& sp : probs_out) sp.prob /= sum;

  size_t keep = probs_out.size();
  if (top_p > 0.0f && top_p < 1.0f) {
    double cum = 0.0;
    for (size_t i = 0; i < probs_out.size(); ++i) {
      cum += probs_out[i].prob;
      if (cum >= static_cast<double>(top_p)) {
        keep = i + 1u;
        break;
      }
    }
  }
  probs_out.resize(keep);

  double renorm = 0.0;
  for (const auto& sp : probs_out) renorm += sp.prob;
  if (renorm <= 0.0) {
    probs_out.assign(1u, {best_id, 1.0});
    return;
  }
  for (auto& sp : probs_out) sp.prob /= renorm;
}

void compute_filtered_probs_sparse(const float* logits,
                                   uint32_t vocab_size,
                                   float temperature,
                                   float top_p,
                                   uint32_t top_k,
                                   std::vector<SparseProb>& probs_out) {
  probs_out.clear();
  if (!logits || vocab_size == 0u) return;

  uint32_t best_id = 0u;
  float max_l = -std::numeric_limits<float>::infinity();
  for (uint32_t i = 0; i < vocab_size; ++i) {
    const float v = logits[i];
    if (std::isfinite(v) && v > max_l) {
      max_l = v;
      best_id = i;
    }
  }
  if (!std::isfinite(max_l)) {
    probs_out.push_back({0u, 1.0});
    return;
  }
  if (temperature <= 0.0f || top_k == 1u) {
    probs_out.push_back({best_id, 1.0});
    return;
  }

  const float thresh = max_l - 20.0f * temperature;
  std::vector<std::pair<uint32_t, float>> cands;
  cands.reserve(256u);
  for (uint32_t i = 0; i < vocab_size; ++i) {
    const float v = logits[i];
    if (std::isfinite(v) && v >= thresh) {
      cands.emplace_back(i, v);
    }
  }
  if (cands.empty()) {
    probs_out.push_back({best_id, 1.0});
    return;
  }

  auto cmp = [](const std::pair<uint32_t, float>& a, const std::pair<uint32_t, float>& b) {
    if (a.second != b.second) return a.second > b.second;
    return a.first < b.first;
  };
  if (top_k > 0u && top_k < cands.size()) {
    std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(top_k), cands.end(),
                      cmp);
    cands.resize(top_k);
  } else {
    std::sort(cands.begin(), cands.end(), cmp);
  }
  finish_filtered_probs(cands, best_id, max_l, temperature, top_p, probs_out);
}

// Ticket 19: `compute_filtered_probs_sparse` over the masked logits (refused tokens = -inf, the mask
// applied before temperature / top-k / top-p). Runs only after a refusal.
void compute_masked_filtered_probs_sparse(const float* logits,
                                          uint32_t vocab_size,
                                          float temperature,
                                          float top_p,
                                          uint32_t top_k,
                                          const TokenConstraint& constraint,
                                          std::vector<SparseProb>& probs_out) {
  probs_out.clear();
  thread_local std::vector<RankedLogit> ranked;
  collect_allowed_desc(logits, vocab_size, constraint, 1u,
                       -std::numeric_limits<float>::infinity(), ranked);
  if (ranked.empty()) {
    probs_out.push_back({constraint.fallback_token(), 1.0});
    return;
  }
  const uint32_t best_id = ranked[0].id;
  const float max_l = ranked[0].val;
  if (temperature <= 0.0f || top_k == 1u) {
    probs_out.push_back({best_id, 1.0});
    return;
  }
  collect_allowed_desc(logits, vocab_size, constraint, top_k, max_l - 20.0f * temperature, ranked);
  std::vector<std::pair<uint32_t, float>> cands;
  cands.reserve(ranked.size());
  for (const auto& r : ranked) cands.emplace_back(r.id, r.val);
  finish_filtered_probs(cands, best_id, max_l, temperature, top_p, probs_out);
}

double lookup_sparse_prob(const std::vector<SparseProb>& probs, uint32_t token_id) noexcept {
  for (const auto& sp : probs) {
    if (sp.token_id == token_id) return sp.prob;
  }
  return 0.0;
}

uint32_t sample_from_sparse(const std::vector<SparseProb>& probs, std::mt19937_64& rng) {
  if (probs.empty()) return 0u;
  double sum = 0.0;
  for (const auto& sp : probs) sum += sp.prob;
  if (sum <= 0.0) return probs[0].token_id;
  std::uniform_real_distribution<double> u01(0.0, sum);
  const double target = u01(rng);
  double acc = 0.0;
  uint32_t last_nonzero = probs[0].token_id;
  for (const auto& sp : probs) {
    if (sp.prob > 0.0) last_nonzero = sp.token_id;
    acc += sp.prob;
    if (acc >= target) return sp.token_id;
  }
  return last_nonzero;
}

// Turns the row distribution `p_target` into the constrained target `p_c` (ticket 19):
// p_c = p * 1[allowed] + p(refused) * q, q = masked distribution. Untouched when nothing is refused.
void constrain_row_probs(std::vector<SparseProb>& p_target,
                         const float* row_logits,
                         uint32_t vocab_size,
                         float temperature,
                         float top_p,
                         uint32_t top_k,
                         const TokenConstraint& constraint,
                         uint64_t* redraws) {
  if (!constraint.active()) return;
  double refused = 0.0;
  bool any_refused = false;
  for (const auto& sp : p_target) {
    if (!constraint.allows(sp.token_id)) {
      if (!any_refused) constraint.note_refused(sp.token_id);  // diagnostics: first refused candidate
      refused += sp.prob;
      any_refused = true;
    }
  }
  if (!any_refused) return;
  if (redraws) ++*redraws;
  thread_local std::vector<SparseProb> q;
  compute_masked_filtered_probs_sparse(row_logits, vocab_size, temperature, top_p, top_k,
                                       constraint, q);
  std::vector<SparseProb> out;
  out.reserve(p_target.size() + q.size());
  for (const auto& sp : p_target) {
    if (constraint.allows(sp.token_id)) out.push_back(sp);
  }
  for (const auto& sq : q) {
    bool merged = false;
    for (auto& o : out) {
      if (o.token_id == sq.token_id) {
        o.prob += refused * sq.prob;
        merged = true;
        break;
      }
    }
    if (!merged) out.push_back({sq.token_id, refused * sq.prob});
  }
  p_target = std::move(out);
}

// "Sample p; only if refused, redraw from q" == one draw from p_c, identical RNG use when valid.
uint32_t sample_sparse_constrained(const std::vector<SparseProb>& p_target,
                                   const float* row_logits,
                                   uint32_t vocab_size,
                                   float temperature,
                                   float top_p,
                                   uint32_t top_k,
                                   std::mt19937_64& rng,
                                   TokenConstraint* constraint,
                                   uint64_t* redraws) {
  uint32_t tok = sample_from_sparse(p_target, rng);
  if (constraint) {
    if (!constraint->allows(tok)) {
      constraint->note_refused(tok);
      if (redraws) ++*redraws;
      thread_local std::vector<SparseProb> q;
      compute_masked_filtered_probs_sparse(row_logits, vocab_size, temperature, top_p, top_k,
                                           *constraint, q);
      tok = sample_from_sparse(q, rng);
    }
    constraint->accept(tok);
  }
  return tok;
}

/// Release-visible signal for a broken draft contract (`q(x) == 0`); see `block_verify.h`.
void warn_zero_q_drafts(const arcjet::BlockVerifySchedule& sched) noexcept {
  static std::atomic<bool> warned{false};
  if (sched.zero_q_drafts > 0u && !warned.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[MTP] WARNING: %u of %u draft tokens had draft probability 0 and were rejected "
                 "(draft probabilities do not match the drafted tokens)\n",
                 sched.zero_q_drafts, sched.k);
  }
}

VerifyDecision verify_draft_stochastic_with_cached_draft(
    const std::vector<uint32_t>& draft_tokens,
    const std::vector<std::vector<SparseProb>>& draft_probs_cached,
    const float* target_logits_flat,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    std::mt19937_64& rng,
    TokenConstraint* constraint = nullptr,
    uint64_t* redraws = nullptr) {
  VerifyDecision dec{};
  const uint32_t K = static_cast<uint32_t>(draft_tokens.size());
  dec.emitted_tokens.reserve(K + 1u);
  if (!target_logits_flat || vocab_size == 0u || draft_probs_cached.size() < K) {
    return dec;
  }

  std::vector<SparseProb> p_target;
  std::vector<SparseProb> p_residual;
  std::uniform_real_distribution<double> u01(0.0, 1.0);

  // v3.5 Exact Adaptive-Depth Block Verification (`include/arcjet/block_verify.h`, `TV == 0.000`).
  // Active when `ARCJET_BLOCK_VERIFY` is enabled (default ON), `1 <= K <= kBlockVerifyMaxK`, and
  // no active stateful `TokenConstraint` requires eager per-row mask updates prior to acceptance.
  const bool use_block_verify =
      parse_block_verify_env(std::getenv("ARCJET_BLOCK_VERIFY")) &&
      (K >= 1u && K <= arcjet::kBlockVerifyMaxK) &&
      (constraint == nullptr || !constraint->active());
  if (use_block_verify) {
    std::vector<std::vector<SparseProb>> target_rows(K);
    arcjet::BlockVerifySchedule sched{};
    sched.r[0] = 1.0;

    for (uint32_t j = 0u; j < K; ++j) {
      const float* t_log = target_logits_flat + static_cast<size_t>(j) * vocab_size;
      compute_filtered_probs_sparse(t_log, vocab_size, temperature, top_p, top_k, target_rows[j]);
      const auto& p_draft = draft_probs_cached[j];
      arcjet::block_verify_observe_position(
          sched, j, draft_tokens[j],
          [&](auto&& emit) noexcept {
            for (const auto& sp : target_rows[j]) emit(sp.token_id, sp.prob);
          },
          [&](uint32_t tid) noexcept { return lookup_sparse_prob(p_draft, tid); });
    }
    arcjet::block_verify_finalize(sched, K);
    warn_zero_q_drafts(sched);
    const arcjet::BlockVerifyOutcome outcome = arcjet::block_verify_select_level(
        sched, [&](uint32_t) noexcept { return u01(rng); });

    const uint32_t tau = outcome.accepted_count;
    for (uint32_t j = 0u; j < tau; ++j) {
      dec.emitted_tokens.push_back(draft_tokens[j]);
    }
    dec.accepted_count = tau;

    if (outcome.sample_bonus) {
      const float* t_bonus = target_logits_flat + static_cast<size_t>(K) * vocab_size;
      compute_filtered_probs_sparse(t_bonus, vocab_size, temperature, top_p, top_k, p_target);
      dec.emitted_tokens.push_back(sample_from_sparse(p_target, rng));
    } else if (outcome.sample_residual) {
      const auto& p_draft_tau = draft_probs_cached[tau];
      p_residual.clear();
      p_residual.reserve(target_rows[tau].size());
      const double rsum = arcjet::block_verify_build_residual(
          outcome.residual_scale_r,
          [&](auto&& emit) noexcept {
            for (const auto& sp : target_rows[tau]) emit(sp.token_id, sp.prob);
          },
          [&](uint32_t tid) noexcept { return lookup_sparse_prob(p_draft_tau, tid); },
          [&](uint32_t tid, double w) noexcept { p_residual.push_back({tid, w}); });
      const uint32_t corr = (rsum > 1e-12) ? sample_from_sparse(p_residual, rng)
                                           : sample_from_sparse(target_rows[tau], rng);
      dec.emitted_tokens.push_back(corr);
    }

    if (constraint != nullptr) {
      for (size_t i = 0u; i < dec.emitted_tokens.size(); ++i) {
        const uint32_t tok = dec.emitted_tokens[i];
        if (constraint->active() && !constraint->allows(tok)) {
          constraint->note_refused(tok);
          if (redraws) ++*redraws;
          const float* row_log = target_logits_flat + i * static_cast<size_t>(vocab_size);
          thread_local std::vector<SparseProb> q;
          compute_masked_filtered_probs_sparse(row_log, vocab_size, temperature, top_p, top_k,
                                               *constraint, q);
          const uint32_t redrawn = sample_from_sparse(q, rng);
          constraint->accept(redrawn);
          dec.emitted_tokens[i] = redrawn;
          dec.emitted_tokens.resize(i + 1u);
          dec.accepted_count = static_cast<uint32_t>(i);
          break;
        }
        constraint->accept(tok);
      }
    }
    return dec;
  }

  for (uint32_t i = 0; i < K; ++i) {
    const float* t_log = target_logits_flat + static_cast<size_t>(i) * vocab_size;
    compute_filtered_probs_sparse(t_log, vocab_size, temperature, top_p, top_k, p_target);
    if (constraint) {
      constrain_row_probs(p_target, t_log, vocab_size, temperature, top_p, top_k, *constraint,
                          redraws);
    }
    const auto& p_draft = draft_probs_cached[i];

    const uint32_t d = draft_tokens[i];
    const double pt = lookup_sparse_prob(p_target, d);
    const double pd = lookup_sparse_prob(p_draft, d);
    const double accept_prob = (pd > 0.0) ? std::min(1.0, pt / pd) : (pt > 0.0 ? 1.0 : 0.0);

    if (u01(rng) < accept_prob) {
      dec.emitted_tokens.push_back(d);
      dec.accepted_count++;
      if (constraint) constraint->accept(d);
    } else {
      p_residual.clear();
      p_residual.reserve(p_target.size());
      double rsum = 0.0;
      for (const auto& sp : p_target) {
        const double diff = std::max(0.0, sp.prob - lookup_sparse_prob(p_draft, sp.token_id));
        if (diff > 0.0) {
          p_residual.push_back({sp.token_id, diff});
          rsum += diff;
        }
      }
      const uint32_t corr =
          (rsum > 1e-12) ? sample_from_sparse(p_residual, rng) : sample_from_sparse(p_target, rng);
      dec.emitted_tokens.push_back(corr);
      if (constraint) constraint->accept(corr);
      return dec;
    }
  }

  const float* t_bonus = target_logits_flat + static_cast<size_t>(K) * vocab_size;
  compute_filtered_probs_sparse(t_bonus, vocab_size, temperature, top_p, top_k, p_target);
  dec.emitted_tokens.push_back(sample_sparse_constrained(p_target, t_bonus, vocab_size, temperature,
                                                         top_p, top_k, rng, constraint, redraws));
  return dec;
}

uint32_t verify_draft_greedy_into(const uint32_t* draft_tokens,
                                  uint32_t K,
                                  const uint32_t* target_argmax,
                                  std::vector<uint32_t>& emitted_out) {
  emitted_out.clear();
  uint32_t accepted = 0u;
  for (uint32_t i = 0u; i < K; ++i) {
    if (target_argmax[i] == draft_tokens[i]) {
      emitted_out.push_back(draft_tokens[i]);
      accepted++;
    } else {
      emitted_out.push_back(target_argmax[i]);
      return accepted;
    }
  }
  emitted_out.push_back(target_argmax[K]);
  return accepted;
}

}  // namespace

// ============================================================================
// ============================================================================
// Ticket 53 (v1.4) -- MoE-Aware AdaptiveK, SVIP, HybridSpec, LeapQuant, Compact TreeWY
// ============================================================================

namespace {

bool eq_ci_ascii(const char* a, const char* b) noexcept {
  if (!a || !b) return false;
  while (*a != '\0' && *b != '\0') {
    const unsigned char ca = static_cast<unsigned char>(*a++);
    const unsigned char cb = static_cast<unsigned char>(*b++);
    if (std::tolower(ca) != std::tolower(cb)) return false;
  }
  return *a == '\0' && *b == '\0';
}

bool parse_t53_bool_env(const char* env_name,
                        const char* env_value,
                        bool default_val,
                        std::atomic<bool>& warned_flag) noexcept {
  if (env_value == nullptr || env_value[0] == '\0') return default_val;
  if (eq_ci_ascii(env_value, "1") || eq_ci_ascii(env_value, "true") ||
      eq_ci_ascii(env_value, "yes") || eq_ci_ascii(env_value, "on")) {
    return true;
  }
  if (eq_ci_ascii(env_value, "0") || eq_ci_ascii(env_value, "false") ||
      eq_ci_ascii(env_value, "no") || eq_ci_ascii(env_value, "off")) {
    return false;
  }
  if (!warned_flag.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
                 "[arcjet] warning: unrecognized %s='%s' (expected 1/0/true/false/yes/no/on/off); "
                 "defaulting to %s\n",
                 env_name, env_value, default_val ? "enabled" : "disabled");
  }
  return default_val;
}

}  // namespace

bool parse_adaptive_k_moe_env(const char* env_value, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_ADAPTIVE_K_MOE", env_value, default_val, warned);
}

uint32_t adaptive_k_moe_optimal(double p_hat, double alpha_moe) noexcept {
  const double p = std::clamp(p_hat, 0.0, 1.0);
  const double alpha = (alpha_moe >= 0.0) ? alpha_moe : 0.14;
  uint32_t best_k = 1u;
  double best_score = -1.0;
  double p_pow = p;
  double expected_tokens = 1.0;
  for (uint32_t k = 1u; k <= 4u; ++k) {
    expected_tokens += p_pow;
    p_pow *= p;
    const double cost = 1.0 + alpha * static_cast<double>(k);
    const double score = expected_tokens / cost;
    if (score > best_score + 1e-12) {
      best_score = score;
      best_k = k;
    }
  }
  return best_k;
}

uint32_t adaptive_k_unique_experts(uint32_t m) noexcept {
  if (m == 0u) return 0u;
  if (m > 5u) m = 5u;
  const AdaptiveKCostModel defaults{};
  return static_cast<uint32_t>(defaults.union_experts[m] + 0.5);
}

uint32_t adaptive_k_max_k(uint32_t context_tokens, const AdaptiveKPolicyCaps& caps) noexcept {
  uint32_t max_k = std::clamp<uint32_t>(caps.max_k, 1u, 4u);
  if (caps.long_ctx_threshold > 0u && context_tokens >= caps.long_ctx_threshold) {
    max_k = std::min<uint32_t>(max_k, std::clamp<uint32_t>(caps.long_ctx_max_k, 1u, 4u));
  }
  return max_k;
}

double adaptive_k_verify_ms(uint32_t m,
                            uint32_t context_tokens,
                            const AdaptiveKCostModel& model) noexcept {
  if (m < 1u) m = 1u;
  if (m > 5u) m = 5u;
  const double mm = static_cast<double>(m);
  const double bw = (model.moe_bandwidth_gbps > 0.0) ? model.moe_bandwidth_gbps : 93.51;
  const double moe_ms =
      static_cast<double>(model.moe_layers) * model.union_experts[m] * model.expert_layer_mb / bw;
  const double dense_ms = model.dense_base_ms + model.dense_per_row_ms * (mm - 1.0);
  const double qsa_ms =
      model.qsa_row_ms * mm +
      model.qsa_per_ktok_row_ms * mm * (static_cast<double>(context_tokens) / 1024.0);
  const double cliff_ms = (m == 5u) ? model.m5_cliff_ms : 0.0;
  return dense_ms + qsa_ms + moe_ms + cliff_ms;
}

double adaptive_k_draft_ms(uint32_t k, const AdaptiveKCostModel& model) noexcept {
  return model.draft_per_token_ms * static_cast<double>(k);
}

double adaptive_k_expected_tokens(uint32_t k, double p_hat) noexcept {
  const double p = std::clamp(p_hat, 0.0, 1.0);
  double expected = 1.0;
  double p_pow = 1.0;
  for (uint32_t i = 0u; i < k; ++i) {
    p_pow *= p;
    expected += p_pow;
  }
  return expected;
}

uint32_t adaptive_k_select(double p_hat,
                           uint32_t context_tokens,
                           const AdaptiveKCostModel& model,
                           const AdaptiveKPolicyCaps& caps) noexcept {
  const uint32_t max_k = adaptive_k_max_k(context_tokens, caps);
  const uint32_t first_k = caps.allow_zero ? 0u : 1u;
  uint32_t best_k = first_k;
  double best_score = -1.0;
  for (uint32_t k = first_k; k <= max_k; ++k) {
    const double cost =
        adaptive_k_verify_ms(k + 1u, context_tokens, model) + adaptive_k_draft_ms(k, model);
    if (!(cost > 0.0)) continue;
    const double score = adaptive_k_expected_tokens(k, p_hat) / cost;
    if (score > best_score + 1e-12) {
      best_score = score;
      best_k = k;
    }
  }
  return best_k;
}

bool parse_adaptive_k_allow_zero_env(const char* env_value, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_ADAPTIVE_K_ALLOW_ZERO", env_value, default_val, warned);
}

uint32_t parse_adaptive_k_long_ctx_env(const char* env_value) noexcept {
  constexpr uint32_t kDefault = 65536u;
  if (env_value == nullptr || env_value[0] == '\0') return kDefault;
  uint64_t v = 0ULL;
  bool ok = true;
  for (const char* p = env_value; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') {
      ok = false;
      break;
    }
    v = v * 10ULL + static_cast<uint64_t>(*p - '0');
    if (v > 1000000000ULL) {
      ok = false;
      break;
    }
  }
  if (!ok) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(stderr,
                   "[arcjet] warning: invalid ARCJET_ADAPTIVE_K_LONG_CTX='%s' (expected integer "
                   "tokens >= 0, 0 disables); defaulting to %u\n",
                   env_value, kDefault);
    }
    return kDefault;
  }
  return static_cast<uint32_t>(v);
}

uint32_t parse_adaptive_k_long_max_env(const char* env_value) noexcept {
  constexpr uint32_t kDefault = 3u;
  if (env_value == nullptr || env_value[0] == '\0') return kDefault;
  uint64_t v = 0ULL;
  bool ok = true;
  for (const char* p = env_value; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') {
      ok = false;
      break;
    }
    v = v * 10ULL + static_cast<uint64_t>(*p - '0');
    if (v > 100ULL) {
      ok = false;
      break;
    }
  }
  if (!ok || v < 1ULL || v > 4ULL) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(stderr,
                   "[arcjet] warning: invalid ARCJET_ADAPTIVE_K_LONG_MAX='%s' (expected 1..4); "
                   "defaulting to %u\n",
                   env_value, kDefault);
    }
    return kDefault;
  }
  return static_cast<uint32_t>(v);
}

bool parse_mtp_adaptive_v2_env(const char* env_value, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_MTP_ADAPTIVE_V2", env_value, default_val, warned);
}

bool parse_qsa_compact_split_env(const char* env_value, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_QSA_COMPACT_SPLIT", env_value, default_val, warned);
}

bool qsa_compact_split_verify_active(bool compact_scratch,
                                     KvQuantMode kv_quant,
                                     bool use_qsa_mask,
                                     bool radix_active,
                                     uint32_t M,
                                     uint32_t head_dim,
                                     uint32_t kpool,
                                     uint32_t num_q_heads,
                                     uint32_t num_kv_heads,
                                     bool env_enabled) noexcept {
  if (!env_enabled || !compact_scratch) return false;
  if (kv_quant != KvQuantMode::Q8G32) return false;
  if (!use_qsa_mask || !radix_active) return false;
  if (M == 0u || M > 8u) return false;
  if (head_dim != 256u || kpool != 4u) return false;
  if (num_q_heads == 0u || num_kv_heads == 0u || num_q_heads < num_kv_heads ||
      (num_q_heads % num_kv_heads) != 0u) {
    return false;
  }
  return true;
}

bool parse_v17_spec_policy_env(const char* env_value, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_V17_SPEC_POLICY", env_value, default_val, warned);
}

bool mtp_verify_shared_kv_active(uint32_t pos0,
                                 uint32_t M,
                                 const ArcjetModelConfig& cfg,
                                 KvQuantMode kv_mode) noexcept {
  if (kv_mode != KvQuantMode::Q8G32) return false;
  if (cfg.qsa_head_dim != 256u || cfg.qsa_num_kv_heads == 0u) return false;
  if ((cfg.qsa_num_attention_heads % cfg.qsa_num_kv_heads) != 0u) return false;
  const uint32_t gqa_group = cfg.qsa_num_attention_heads / cfg.qsa_num_kv_heads;
  if (gqa_group != 8u) return false;
  if (M < 2u || M > 5u) return false;
  return xe::seq::qsa_verify_shared_kv_active(pos0, M);
}

bool mtp_verify_should_use_shared_kv(bool compact_split_active,
                                     uint32_t pos0,
                                     uint32_t M,
                                     const ArcjetModelConfig& cfg,
                                     KvQuantMode kv_mode) noexcept {
  if (compact_split_active) return false;
  return mtp_verify_shared_kv_active(pos0, M, cfg, kv_mode);
}

void AdaptiveKAcceptance::observe(uint32_t drafted, uint32_t accepted) noexcept {
  const uint32_t last = std::min<uint32_t>(drafted, kMaxDepth);
  for (uint32_t d = 1u; d <= last; ++d) {
    const double observed = (accepted >= d) ? 1.0 : 0.0;
    p_hat[d] = std::clamp((1.0 - kAlpha) * p_hat[d] + kAlpha * observed, 0.0, 1.0);
  }
}

double AdaptiveKAcceptance::at(uint32_t depth) const noexcept {
  if (depth == 0u) return 0.0;
  if (depth > kMaxDepth) depth = kMaxDepth;
  return p_hat[depth];
}

double AdaptiveKAcceptance::expected_tokens(uint32_t k) const noexcept {
  if (k > kMaxDepth) k = kMaxDepth;
  double expected = 1.0;
  for (uint32_t d = 1u; d <= k; ++d) expected += std::clamp(p_hat[d], 0.0, 1.0);
  return expected;
}

double adaptive_k_v2_verify_ms(uint32_t m,
                               uint32_t context_tokens,
                               const AdaptiveKCostModelV2& model,
                               const std::array<double, 6>* calibration) noexcept {
  if (m < 1u) m = 1u;
  if (m > 5u) m = 5u;
  double ms = (model.verify_ms_ref[m] > 0.0) ? model.verify_ms_ref[m] : 0.0;
  if (context_tokens > model.ref_context_tokens) {
    const double ktok = static_cast<double>(context_tokens - model.ref_context_tokens) / 1024.0;
    const double qsa = (model.qsa_per_ktok_row_ms > 0.0) ? model.qsa_per_ktok_row_ms : 0.0;
    ms += qsa * static_cast<double>(m) * ktok;
  }
  if (calibration != nullptr) {
    const double cal = std::clamp((*calibration)[m], 0.5, 2.0);
    ms *= cal;
  }
  return ms;
}

double adaptive_k_v2_draft_ms(uint32_t k, const AdaptiveKCostModelV2& model) noexcept {
  const double per_token = (model.draft_per_token_ms > 0.0) ? model.draft_per_token_ms : 0.0;
  return per_token * static_cast<double>(k);
}

double adaptive_k_v2_expected_tokens(const std::array<double, 5>& p_hat, uint32_t k) noexcept {
  if (k > AdaptiveKAcceptance::kMaxDepth) k = AdaptiveKAcceptance::kMaxDepth;
  double expected = 1.0;
  for (uint32_t d = 1u; d <= k; ++d) expected += std::clamp(p_hat[d], 0.0, 1.0);
  return expected;
}

double adaptive_k_v2_score(uint32_t k,
                           const std::array<double, 5>& p_hat,
                           uint32_t context_tokens,
                           const AdaptiveKCostModelV2& model,
                           const std::array<double, 6>* calibration) noexcept {
  if (k > AdaptiveKAcceptance::kMaxDepth) k = AdaptiveKAcceptance::kMaxDepth;
  const double cost = adaptive_k_v2_verify_ms(k + 1u, context_tokens, model, calibration) +
                      adaptive_k_v2_draft_ms(k, model);
  if (!(cost > 0.0)) return 0.0;
  return adaptive_k_v2_expected_tokens(p_hat, k) / cost;
}

uint32_t adaptive_k_v2_select(const std::array<double, 5>& p_hat,
                              uint32_t context_tokens,
                              const AdaptiveKCostModelV2& model,
                              const AdaptiveKPolicyCaps& caps,
                              const std::array<double, 6>* calibration) noexcept {
  const uint32_t max_k = adaptive_k_max_k(context_tokens, caps);
  const uint32_t first_k = caps.allow_zero ? 0u : 1u;
  uint32_t best_k = first_k;
  double best_score = -1.0;
  for (uint32_t k = first_k; k <= max_k; ++k) {
    const double score = adaptive_k_v2_score(k, p_hat, context_tokens, model, calibration);
    if (score > best_score + 1e-12) {
      best_score = score;
      best_k = k;
    }
  }
  return best_k;
}

AdaptiveKCostModel v16_adaptive_k_cost_model(bool xmx_verify,
                                             bool screened_lm_head,
                                             bool dn_bf16,
                                             bool qsa_i8) noexcept {
  AdaptiveKCostModel m{};
  // Calibrated on Arc Pro 140T (DRIVER=xe) with default-on v1.6 fast paths
  // (HI6 Screened LM Head + INT8 verify QSA + multi-WG radix top-k):
  //   short-context verify wall M=1..5 ~= 37 / 55 / 58 / 68 / 92 ms (M=5 cliff +15.5 ms);
  //   draft ~2.1 ms/tok; long-context QSA growth ~0.08 ms per verify row per 1K tokens
  //   (measured verify wall 92.3 ms @ 64K and 116.9 ms @ 200K).
  // Opt-in paths: BF16 DeltaNet measured ~0.65 ms lower base (but KLD 0.0437 -> left OFF);
  // MTP XMX verify measured slower at M=5 on this build, so it does NOT reduce the M=5 cost.
  if (screened_lm_head) {
    m.dense_base_ms -= 2.2;
    m.dense_per_row_ms = std::max(0.5, m.dense_per_row_ms - 0.35);
  }
  if (dn_bf16) {
    m.dense_base_ms -= 0.65;
  }
  // Cold-review fix: measured M=2 (K=1) verify wall is ~55 ms (not ~50 ms); anchor the V1 dense
  // term so M=2 predicts ~55.0 ms while preserving the measured M=5 cliff and K selection.
  m.dense_base_ms += 5.3;
  (void)xmx_verify;
  m.qsa_per_ktok_row_ms = qsa_i8 ? 0.08 : 0.27;
  m.draft_per_token_ms = 2.1;
  m.m5_cliff_ms = 15.5;
  return m;
}

AdaptiveKCostModelV2 v16_adaptive_k_cost_model_v2(bool xmx_verify,
                                                  bool screened_lm_head,
                                                  bool dn_bf16,
                                                  bool qsa_i8) noexcept {
  AdaptiveKCostModelV2 m{};
  // Measured default-on (HI6 + QSA I8/radix) verify wall anchors on Arc Pro 140T (DRIVER=xe):
  // M=1..5 = 37 / 55 / 58 / 68 / 92 ms (short-context profile A/B + K-sweep, 2026-12-17).
  const double measured[6] = {0.0, 37.0, 55.0, 58.0, 68.0, 92.0};
  const double hi6_saving = screened_lm_head ? 0.0 : 2.2;
  const double bf16_saving = dn_bf16 ? 0.5 : 0.0;
  for (uint32_t i = 1u; i <= 5u; ++i) {
    m.verify_ms_ref[i] = std::max(28.0, measured[i] + hi6_saving - bf16_saving);
  }
  // ARCJET_MTP_XMX_VERIFY measured slower at M=5 (102.7 vs 89.6 ms) on this build.
  if (xmx_verify) m.verify_ms_ref[5] += 11.0;
  m.qsa_per_ktok_row_ms = qsa_i8 ? 0.08 : 0.20;
  m.draft_per_token_ms = 2.1;
  return m;
}

bool parse_draft_bonus_rows_env(const char* env_value, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_DRAFT_BONUS_ROWS", env_value, default_val, warned);
}

uint32_t mtp_verify_screened_top_k(uint32_t M,
                                   VerifyReadoutMode readout_mode,
                                   uint32_t requested_top_k,
                                   float min_p,
                                   bool forced_rows_available) noexcept {
  if (M == 0u || M > xe::gemv::kScreenedMaxM) return 0u;
  if (min_p > 0.0f) return 0u;  // min_p needs the full-vocab tail; never screen
  if (readout_mode == VerifyReadoutMode::kGreedyArgmax) return 1u;
  if (readout_mode != VerifyReadoutMode::kPositionSampled &&
      readout_mode != VerifyReadoutMode::kSparseTopK) {
    return 0u;  // kFullLogits / kPositionSampledWide -> full exact W8_XE
  }
  // Sampled/sparse verify: bypass for top_k == 0 or >= 64 (kScreenedMaxTopK).
  if (requested_top_k == 0u || requested_top_k >= xe::gemv::kScreenedMaxTopK) return 0u;
  if (requested_top_k == 1u) return 1u;
  // Forced-row rescue writes an out-of-top-K forced id into slot screen_k - 1, so we need one
  // extra slot (screen_k = requested_top_k + 1) to keep all true top-K candidates intact.
  if (!forced_rows_available) return 0u;  // unscreened LM head fallback (no forced rescue buffers)
  return std::min<uint32_t>(requested_top_k + 1u, xe::gemv::kScreenedMaxTopK);
}

float parse_svip_entropy_env(const char* env_value) noexcept {
  if (env_value == nullptr || env_value[0] == '\0') return 0.0f;
  char* end = nullptr;
  const float val = std::strtof(env_value, &end);
  if (end == env_value || *end != '\0' || !std::isfinite(val) || val < 0.0f) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(stderr,
                   "[arcjet] warning: invalid ARCJET_SVIP_ENTROPY='%s' (expected finite >= 0); "
                   "defaulting to 0.0 (disabled)\n",
                   env_value);
    }
    return 0.0f;
  }
  return val;
}

bool parse_hybrid_spec_env(const char* env_value) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_HYBRID_SPEC", env_value, false, warned);
}

uint32_t hybrid_spec_trim_draft_k(uint32_t proposed_k,
                                  uint32_t est_unique_experts,
                                  uint32_t expert_budget) noexcept {
  if (proposed_k <= 1u || expert_budget == 0u || est_unique_experts <= expert_budget) {
    return proposed_k;
  }
  // Proportionally trim tail draft steps when unique-expert pressure exceeds budget,
  // preserving at least 1 draft step.
  const uint32_t scaled =
      (proposed_k * expert_budget) / std::max<uint32_t>(est_unique_experts, 1u);
  return std::clamp<uint32_t>(scaled, 1u, proposed_k - 1u);
}

bool parse_leap_quant_env(const char* env_value) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_LEAP_QUANT", env_value, false, warned);
}

bool parse_tree_spec_compact_b_env(const char* env_value, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_TREE_SPEC_COMPACT_B", env_value, default_val, warned);
}

uint32_t try_dflash2_propose(DFlash2DraftProvider* provider,
                             const float* h_backbone,
                             uint32_t cur_tok,
                             uint32_t k,
                             uint32_t vocab_size,
                             uint32_t* out_drafts) noexcept {
  if (provider == nullptr || !provider->ready() || out_drafts == nullptr || k == 0u) return 0u;
  const uint32_t got = provider->propose_block(h_backbone, cur_tok, k, out_drafts);
  if (got == 0u || got > k) return 0u;
  for (uint32_t i = 0u; i < got; ++i) {
    if (out_drafts[i] >= vocab_size) return 0u;
  }
  return got;
}

Result<DraftProviderKind> parse_draft_provider_env(const char* env_value) {
  if (env_value == nullptr || env_value[0] == '\0') {
    return Result<DraftProviderKind>::Ok(DraftProviderKind::kMtp);
  }
  std::string lower;
  for (const char* p = env_value; *p != '\0'; ++p) {
    if (*p >= 'A' && *p <= 'Z') {
      lower.push_back(static_cast<char>(*p - 'A' + 'a'));
    } else {
      lower.push_back(*p);
    }
  }
  if (lower == "mtp") return Result<DraftProviderKind>::Ok(DraftProviderKind::kMtp);
  if (lower == "dflash2") return Result<DraftProviderKind>::Ok(DraftProviderKind::kDflash2);
  if (lower == "auto") return Result<DraftProviderKind>::Ok(DraftProviderKind::kAuto);
  return Result<DraftProviderKind>::Err(
      ErrorCode::INVALID_ARGUMENT,
      std::string("ARCJET_DRAFT_PROVIDER must be mtp, dflash2 or auto (default mtp); got '") +
          std::string(env_value) + "'");
}

const char* draft_provider_kind_name(DraftProviderKind kind) noexcept {
  switch (kind) {
    case DraftProviderKind::kMtp:
      return "mtp";
    case DraftProviderKind::kDflash2:
      return "dflash2";
    case DraftProviderKind::kAuto:
      return "auto";
  }
  return "mtp";
}

uint32_t dflash2_choose_k(double p_accept,
                          double draft_ms,
                          double verify_fixed_ms,
                          double verify_per_row_ms,
                          uint32_t max_rem,
                          uint32_t max_k) noexcept {
  if (max_rem <= 1u || max_k == 0u) return 0u;
  uint32_t cap = (max_k < kDflash2MaxBlockDrafts) ? max_k : kDflash2MaxBlockDrafts;
  const uint32_t rem_cap = max_rem - 1u;
  if (rem_cap < cap) cap = rem_cap;
  if (cap == 0u) return 0u;
  const double p = (p_accept < 0.0) ? 0.0 : ((p_accept > 1.0) ? 1.0 : p_accept);
  const double d_ms = (draft_ms > 0.01) ? draft_ms : 0.01;
  const double v_fix = (verify_fixed_ms > 0.01) ? verify_fixed_ms : 0.01;
  const double v_row = (verify_per_row_ms > 0.001) ? verify_per_row_ms : 0.001;
  uint32_t best_k = 1u;
  double best = -1.0;
  for (uint32_t k = 1u; k <= cap; ++k) {
    double expected = 0.0;
    double pk = 1.0;
    for (uint32_t i = 0u; i <= k; ++i) {
      expected += pk;
      pk *= p;
    }
    const double cost = d_ms + v_fix + v_row * static_cast<double>(k + 1u);
    const double score = expected / cost;
    if (score > best + 1e-12) {
      best = score;
      best_k = k;
    }
  }
  return best_k;
}

Result<uint32_t> parse_dflash2_k_env(const char* env_value) {
  if (env_value == nullptr || env_value[0] == '\0') {
    return Result<uint32_t>::Ok(6u);
  }
  std::string lower;
  for (const char* p = env_value; *p != '\0'; ++p) {
    if (*p >= 'A' && *p <= 'Z') {
      lower.push_back(static_cast<char>(*p - 'A' + 'a'));
    } else {
      lower.push_back(*p);
    }
  }
  if (lower == "auto") return Result<uint32_t>::Ok(0u);
  if (lower.empty() || lower.size() > 2u) {
    return Result<uint32_t>::Err(
        ErrorCode::INVALID_ARGUMENT,
        std::string("ARCJET_DFLASH2_K must be auto or 1..7; got '") + std::string(env_value) +
            "'");
  }
  uint32_t value = 0u;
  for (char c : lower) {
    if (c < '0' || c > '9') {
      return Result<uint32_t>::Err(
          ErrorCode::INVALID_ARGUMENT,
          std::string("ARCJET_DFLASH2_K must be auto or 1..7; got '") + std::string(env_value) +
              "'");
    }
    value = value * 10u + static_cast<uint32_t>(c - '0');
  }
  if (value < 1u || value > kDflash2MaxBlockDrafts) {
    return Result<uint32_t>::Err(
        ErrorCode::INVALID_ARGUMENT,
        std::string("ARCJET_DFLASH2_K must be auto or 1..7; got '") + std::string(env_value) +
            "'");
  }
  return Result<uint32_t>::Ok(value);
}

void dflash2_block_to_draft_topk_probs(
    const Dflash2BlockResult& block,
    uint32_t vocab_size,
    xe::gemv::TokenSelectTopKOutput* out_draft_probs) noexcept {
  if (out_draft_probs == nullptr) return;
  const uint32_t K = std::min<uint32_t>(block.count, kDflash2MaxBlockDrafts);
  const uint32_t cand_cap = std::min<uint32_t>(block.candidate_count, kDflash2MaxSelectorTopK);
  for (uint32_t j = 0u; j < K; ++j) {
    auto& dst = out_draft_probs[j];
    dst = xe::gemv::TokenSelectTopKOutput{};
    uint32_t out_n = 0u;
    double psum = 0.0;
    if (cand_cap > 0u) {
      for (uint32_t c = 0u; c < cand_cap; ++c) {
        const uint32_t cid = block.candidates[j][c];
        const float pv = block.probs[j][c];
        if (cid >= vocab_size || !(pv > 0.0f) || !std::isfinite(pv)) continue;
        dst.candidates[out_n].id = cid;
        dst.candidates[out_n].logit = pv;
        psum += static_cast<double>(pv);
        ++out_n;
      }
    }
    if (out_n > 0u && psum > 0.0) {
      const double inv_sum = 1.0 / psum;
      for (uint32_t c = 0u; c < out_n; ++c) {
        dst.candidates[c].logit = static_cast<float>(static_cast<double>(dst.candidates[c].logit) *
                                                     inv_sum);
      }
      dst.header.count = out_n;
    } else {
      dst.header.count = 1u;
      dst.candidates[0].id = (block.tokens[j] < vocab_size) ? block.tokens[j] : 0u;
      dst.candidates[0].logit = 1.0f;
    }
  }
}

uint32_t try_dflash2_propose_v2(DFlash2DraftProvider* provider,
                                const Dflash2BlockRequest& req,
                                Dflash2BlockResult& out,
                                uint32_t vocab_size) noexcept {
  out = Dflash2BlockResult{};
  if (provider == nullptr || !provider->ready() || vocab_size == 0u || req.max_drafts == 0u) {
    return 0u;
  }
  const uint32_t requested = dflash2_clamp_drafts(req.max_drafts, provider->max_block_drafts());
  if (requested == 0u) return 0u;
  Dflash2BlockRequest clamped = req;
  clamped.max_drafts = requested;
  if (provider->wants_taps()) {
    if (clamped.tap_count != kDflash2MaxTaps) return 0u;
    if (clamped.tap_rows > 0u) {
      for (uint32_t s = 0u; s < kDflash2MaxTaps; ++s) {
        if (clamped.taps[s] == nullptr) return 0u;
      }
    }
  }
  Dflash2BlockResult result{};
  const uint32_t got = provider->propose_block_v2(clamped, result);
  if (got == 0u || got > requested) return 0u;
  if (result.candidate_count > kDflash2MaxSelectorTopK) return 0u;
  for (uint32_t i = 0u; i < got; ++i) {
    if (result.tokens[i] >= vocab_size) return 0u;
  }
  result.count = got;
  out = result;
  return got;
}

// AdaptiveKController (K-invariant rolling-EMA acceptance policy)
// ============================================================================

void AdaptiveKController::set_long_context_policy(uint32_t threshold_tokens,
                                                   uint32_t max_k) noexcept {
  long_ctx_threshold_ = threshold_tokens;
  long_ctx_max_k_ = std::clamp<uint32_t>(max_k, 1u, 4u);
}

uint32_t AdaptiveKController::effective_max_k(uint32_t context_tokens) const noexcept {
  AdaptiveKPolicyCaps caps{};
  caps.long_ctx_threshold = long_ctx_threshold_;
  caps.long_ctx_max_k = long_ctx_max_k_;
  caps.allow_zero = allow_zero_;
  uint32_t max_k = adaptive_k_max_k(context_tokens, caps);
  if (v17_spec_policy_active()) {
    max_k = std::min(max_k, v17::agent_depth_cap(v17_agents_, /*strong_lookup_hit=*/false));
  }
  return max_k;
}

v17::DraftPlan AdaptiveKController::select_v17_draft_plan(
    uint32_t context_tokens,
    bool strong_lookup_hit) const noexcept {
  AdaptiveKPolicyCaps caps{};
  caps.long_ctx_threshold = long_ctx_threshold_;
  caps.long_ctx_max_k = long_ctx_max_k_;
  caps.allow_zero = allow_zero_;
  const uint32_t k_max = adaptive_k_max_k(context_tokens, caps);
  float p_cond[AdaptiveKAcceptance::kMaxDepth] = {};
  uint32_t n_p = 0u;
  for (uint32_t d = 1u; d <= AdaptiveKAcceptance::kMaxDepth; ++d) {
    if (!depth_observed_[d]) break;
    if (d == 1u) {
      p_cond[n_p++] = static_cast<float>(std::clamp(acceptance_.p_hat[1], 0.0, 1.0));
    } else {
      const double prev = acceptance_.p_hat[d - 1u];
      const double cur = acceptance_.p_hat[d];
      const double cond = (prev > 1e-12) ? std::clamp(cur / prev, 0.0, 1.0) : 0.0;
      p_cond[n_p++] = static_cast<float>(cond);
    }
  }
  v17::DraftPlan plan = v17::choose_draft_depth(
      v17_cost_model_, (n_p > 0u) ? p_cond : nullptr, n_p, ema_accept(), k_max,
      static_cast<double>(context_tokens), v17_agents_, strong_lookup_hit);
  if (!allow_zero_ && plan.k == 0u && plan.k_max_considered >= 1u) {
    plan.k = 1u;
    plan.rows = 2u;
  }
  return plan;
}

void AdaptiveKController::reset(uint32_t initial_k) noexcept {
  if (initial_k < 1u) initial_k = 1u;
  if (initial_k > 4u) initial_k = 4u;
  current_k_ = initial_k;
  steps_at_k_ = 0u;
  steps_observed_ = 0u;
  consecutive_full_ = 0u;
  zero_plain_steps_ = 0u;
  ema_accepts_ = 2.1;
  ema_trials_ = 3.0;
  // Ticket 19 V2 per-request state (config: adaptive_v2_, cost_model_v2_, v17 policy & caps preserved).
  acceptance_.reset();
  verify_calibration_ = {0.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  depth_observed_ = {false, false, false, false, false};
  neural_steps_observed_ = 0u;
  skipped_lookup_steps_ = 0u;
  skipped_forced_steps_ = 0u;
  steps_since_up_probe_ = 0u;
  probe_steps_remaining_ = 0u;
  last_opt_k_ = 0u;
  v17_up_probe_rejected_ = false;
  last_v17_plan_ = v17::DraftPlan{};
}

uint32_t AdaptiveKController::observe(uint32_t drafted,
                                      uint32_t accepted,
                                      uint32_t context_tokens,
                                      AdaptiveKStepSource source,
                                      double measured_verify_ms) noexcept {
  if (drafted == 0u) return current_k_;
  if (accepted > drafted) accepted = drafted;

  // v1.7 Ticket 05 (C2 + C5): measured-row-cost confidence-weighted policy (`ARCJET_V17_SPEC_POLICY=1`).
  // Lookup/forced steps are excluded from neural acceptance estimates; ARCJET_V17_SPEC_POLICY=0
  // falls through cleanly to the v1.6 V2/V1 policy below.
  if (v17_spec_policy_active()) {
    const uint32_t max_k = effective_max_k(context_tokens);
    if (current_k_ > max_k) {
      current_k_ = max_k;
      steps_at_k_ = 0u;
      consecutive_full_ = 0u;
    }
    if (source != AdaptiveKStepSource::kNeural) {
      if (source == AdaptiveKStepSource::kLookup) {
        skipped_lookup_steps_++;
      } else {
        skipped_forced_steps_++;
      }
      return current_k_;
    }

    acceptance_.observe(drafted, accepted);
    const uint32_t observed_depth = std::min<uint32_t>(drafted, AdaptiveKAcceptance::kMaxDepth);
    for (uint32_t d = 1u; d <= observed_depth; ++d) depth_observed_[d] = true;
    const double step_accepts = static_cast<double>(accepted);
    const double step_trials =
        static_cast<double>((accepted < drafted) ? (accepted + 1u) : accepted);
    constexpr double kAlpha = 0.28;
    ema_accepts_ = (1.0 - kAlpha) * ema_accepts_ + kAlpha * step_accepts;
    ema_trials_ = (1.0 - kAlpha) * ema_trials_ + kAlpha * step_trials;
    neural_steps_observed_++;
    steps_observed_++;
    steps_at_k_++;
    zero_plain_steps_ = 0u;
    steps_since_up_probe_++;
    if (accepted == drafted) {
      consecutive_full_++;
    } else {
      consecutive_full_ = 0u;
      v17_up_probe_rejected_ = true;
    }

    last_v17_plan_ = select_v17_draft_plan(context_tokens, /*strong_lookup_hit=*/false);
    last_opt_k_ = last_v17_plan_.k;
    uint32_t next_k = last_v17_plan_.k;
    if (next_k < current_k_) {
      if (accepted == drafted) {
        // Hold current depth on a full-accept step while priors catch up.
        next_k = current_k_;
      } else if (steps_at_k_ < 2u && acceptance_.p_hat[1] >= 0.35) {
        // Filter single-step noise before dropping depth.
        next_k = current_k_;
      } else if (acceptance_.p_hat[1] >= 0.25 && current_k_ > next_k + 1u) {
        // Step down smoothly by 1 depth unless acceptance sharply collapsed (< 0.25).
        next_k = current_k_ - 1u;
      }
    } else if (next_k == current_k_ && accepted == drafted && consecutive_full_ >= 2u &&
               current_k_ < max_k) {
      const uint32_t cooldown = v17_up_probe_rejected_ ? kUpProbeCooldown : 2u;
      if (steps_since_up_probe_ >= cooldown) {
        AdaptiveKPolicyCaps caps{};
        caps.long_ctx_threshold = long_ctx_threshold_;
        caps.long_ctx_max_k = long_ctx_max_k_;
        caps.allow_zero = allow_zero_;
        const uint32_t k_max = adaptive_k_max_k(context_tokens, caps);
        float p_opt[AdaptiveKAcceptance::kMaxDepth] = {};
        uint32_t n_opt = 0u;
        for (uint32_t d = 1u; d <= AdaptiveKAcceptance::kMaxDepth; ++d) {
          if (d == current_k_ + 1u) {
            p_opt[n_opt++] = 1.0f;
            break;
          }
          if (!depth_observed_[d]) {
            p_opt[n_opt++] = static_cast<float>(std::clamp(ema_accept(), 0.0, 1.0));
          } else if (d == 1u) {
            p_opt[n_opt++] = static_cast<float>(std::clamp(acceptance_.p_hat[1], 0.0, 1.0));
          } else {
            const double prev = acceptance_.p_hat[d - 1u];
            const double cur = acceptance_.p_hat[d];
            p_opt[n_opt++] =
                static_cast<float>((prev > 1e-12) ? std::clamp(cur / prev, 0.0, 1.0) : 0.0);
          }
        }
        const v17::DraftPlan opt_plan = v17::choose_draft_depth(
            v17_cost_model_, p_opt, n_opt, ema_accept(), k_max,
            static_cast<double>(context_tokens), v17_agents_, /*strong_lookup_hit=*/false);
        if (opt_plan.k >= current_k_ + 1u) {
          next_k = current_k_ + 1u;
          steps_since_up_probe_ = 0u;
          v17_up_probe_rejected_ = false;
        }
      }
    }
    if (next_k > max_k) next_k = max_k;
    if (!allow_zero_ && max_k >= 1u && next_k < 1u) next_k = 1u;
    if (next_k != current_k_) {
      if (next_k > current_k_) {
        steps_since_up_probe_ = 0u;
      } else {
        // Clear stale deeper-depth observations when stepping down so `select_v17_draft_plan()`
        // uses live K-invariant `ema_accept()` instead of dividing frozen `p_hat[d]` by a
        // climbing `p_hat[d - 1]`.
        for (uint32_t d = next_k + 1u; d <= AdaptiveKAcceptance::kMaxDepth; ++d) {
          depth_observed_[d] = false;
        }
      }
      current_k_ = next_k;
      steps_at_k_ = 0u;
      consecutive_full_ = 0u;
    }
    return current_k_;
  }

  // Ticket 19 (v15): V2 per-depth policy (active when ARCJET_MTP_ADAPTIVE_V2 != 0 and
  // ARCJET_ADAPTIVE_K_MOE = 1). Lookup/forced steps never feed P_hat or move K; the legacy
  // branch below is byte-for-byte the pre-Ticket-19 fallback for one-binary NAS A/B.
  if (adaptive_v2_active()) {
    const uint32_t max_k = effective_max_k(context_tokens);
    if (current_k_ > max_k) {
      current_k_ = max_k;
      steps_at_k_ = 0u;
      consecutive_full_ = 0u;
      steps_since_up_probe_ = 0u;
      probe_steps_remaining_ = 0u;
    }
    if (source != AdaptiveKStepSource::kNeural) {
      if (source == AdaptiveKStepSource::kLookup) {
        skipped_lookup_steps_++;
      } else {
        skipped_forced_steps_++;
      }
      return current_k_;
    }

    acceptance_.observe(drafted, accepted);
    const uint32_t observed_depth = std::min<uint32_t>(drafted, AdaptiveKAcceptance::kMaxDepth);
    for (uint32_t d = 1u; d <= observed_depth; ++d) depth_observed_[d] = true;
    neural_steps_observed_++;
    steps_observed_++;
    steps_at_k_++;
    zero_plain_steps_ = 0u;
    steps_since_up_probe_++;
    if (accepted == drafted) {
      consecutive_full_++;
    } else {
      consecutive_full_ = 0u;
    }

    // Optional in-request calibration: measured_verify_ms / predicted_verify_ms per M, EMA
    // alpha 0.80 (fast enough to flip within one bounded probe dwell), clamp [0.5, 2.0].
    // Neural steps only (host-only, O(1)).
    if (std::isfinite(measured_verify_ms) && measured_verify_ms > 0.0) {
      const uint32_t m = std::clamp<uint32_t>(drafted + 1u, 1u, 5u);
      const double predicted = adaptive_k_v2_verify_ms(m, context_tokens, cost_model_v2_, nullptr);
      if (predicted > 0.0) {
        const double ratio = std::clamp(measured_verify_ms / predicted, 0.5, 2.0);
        constexpr double kCalibAlpha = 0.80;
        const double updated =
            (1.0 - kCalibAlpha) * verify_calibration_[m] + kCalibAlpha * ratio;
        verify_calibration_[m] = std::clamp(updated, 0.5, 2.0);
      }
    }

    // Bounded exploration probe state: a step executed at the probed depth consumes one dwell
    // credit and can abort the probe if its optimistic score can no longer beat the alternative.
    bool probe_step = false;
    if (probe_steps_remaining_ > 0u) {
      probe_step = true;
      probe_steps_remaining_--;
    }

    AdaptiveKPolicyCaps caps{};
    caps.long_ctx_threshold = long_ctx_threshold_;
    caps.long_ctx_max_k = long_ctx_max_k_;
    caps.allow_zero = allow_zero_;
    const uint32_t first_k = allow_zero_ ? 0u : 1u;
    const auto& p = acceptance_.p_hat;
    const uint32_t opt_k =
        adaptive_k_v2_select(p, context_tokens, cost_model_v2_, caps, &verify_calibration_);
    last_opt_k_ = opt_k;

    uint32_t next_k = current_k_;
    bool force_down = false;
    if (current_k_ == 0u) {
      // Returning from a K=1 probe while parked: resume K=1 iff MTP still wins.
      probe_steps_remaining_ = 0u;
      next_k = (opt_k > 0u) ? 1u : 0u;
    } else if (probe_step) {
      // Stay at the probe depth only while the best-case score at this depth (P_hat(K)=1)
      // can beat the best alternative at current P_hat; abort immediately otherwise (e.g.
      // M=5~90 ms stops after one K=4 sample) or when the dwell budget is exhausted.
      bool keep_probe = (accepted == drafted) && (probe_steps_remaining_ > 0u);
      if (keep_probe) {
        std::array<double, 5> optimistic = p;
        optimistic[current_k_] = 1.0;
        const double up_score = adaptive_k_v2_score(current_k_, optimistic, context_tokens,
                                                    cost_model_v2_, &verify_calibration_);
        double best_alt = -1.0;
        for (uint32_t k = first_k; k <= max_k; ++k) {
          if (k == current_k_) continue;
          const double alt =
              adaptive_k_v2_score(k, p, context_tokens, cost_model_v2_, &verify_calibration_);
          if (alt > best_alt) best_alt = alt;
        }
        if (best_alt >= 0.0 && up_score <= best_alt + 1e-12) keep_probe = false;
      }
      if (keep_probe) {
        next_k = current_k_;
        if (opt_k > current_k_) {
          next_k = opt_k;
          probe_steps_remaining_ = 0u;
          steps_since_up_probe_ = 0u;
        }
      } else {
        probe_steps_remaining_ = 0u;
        if (opt_k > current_k_) {
          next_k = opt_k;
          steps_since_up_probe_ = 0u;
        } else if (opt_k < current_k_) {
          // Probe exit/abort bypasses the full-accept hold so slow M=5 returns to K=3.
          force_down = true;
        }
      }
    } else if (opt_k > current_k_) {
      next_k = opt_k;  // direct upward jump
    } else if (opt_k < current_k_) {
      // Full-accept steps hold (hysteresis); non-full steps apply the downward rule below.
      if (accepted != drafted) force_down = true;
    } else {
      next_k = current_k_;
      // Bounded exploration/probe after 2 consecutive full accepts. An unobserved depth is
      // probed immediately once (cost sample makes per-M calibration reachable); an observed
      // depth is probed after kUpProbeCooldown only when the optimistic K+1 score beats current.
      if (consecutive_full_ >= 2u && current_k_ < max_k) {
        bool allow_probe = !depth_observed_[current_k_ + 1u];
        if (!allow_probe && steps_since_up_probe_ >= kUpProbeCooldown) {
          std::array<double, 5> optimistic = p;
          optimistic[current_k_ + 1u] = 1.0;
          const double up_score =
              adaptive_k_v2_score(current_k_ + 1u, optimistic, context_tokens, cost_model_v2_,
                                  &verify_calibration_);
          const double cur_score = adaptive_k_v2_score(current_k_, p, context_tokens,
                                                       cost_model_v2_, &verify_calibration_);
          allow_probe = up_score > cur_score + 1e-12;
        }
        if (allow_probe) {
          probe_steps_remaining_ = kProbeDwellSteps;
          steps_since_up_probe_ = 0u;
          next_k = current_k_ + 1u;
        }
      }
    }
    if (force_down) {
      const double cur_score = adaptive_k_v2_score(current_k_, p, context_tokens, cost_model_v2_,
                                                   &verify_calibration_);
      const double opt_score = adaptive_k_v2_score(opt_k, p, context_tokens, cost_model_v2_,
                                                   &verify_calibration_);
      const double drop = (opt_score > 1e-12) ? ((opt_score - cur_score) / opt_score) : 0.0;
      next_k = (drop >= kJumpDownScoreDrop) ? opt_k : (current_k_ - 1u);
      if (next_k > current_k_) next_k = current_k_;
    }
    if (next_k > max_k) next_k = max_k;
    if (!allow_zero_ && next_k < 1u) next_k = 1u;
    if (next_k != current_k_) {
      if (next_k > current_k_) steps_since_up_probe_ = 0u;
      current_k_ = next_k;
      steps_at_k_ = 0u;
      consecutive_full_ = 0u;
    }
    return current_k_;
  }

  // Legacy fallback (ARCJET_MTP_ADAPTIVE_V2=0 or ARCJET_ADAPTIVE_K_MOE=0): exact pre-Ticket-19
  // geometric EMA + hysteresis policy.
  // Geometric-distribution MLE trial count:
  // If accepted < drafted, we observed `accepted` successes and 1 mismatch (`accepted + 1` trials).
  // If accepted == drafted, all `accepted` trials succeeded (`accepted` trials).
  const double step_accepts = static_cast<double>(accepted);
  const double step_trials =
      static_cast<double>((accepted < drafted) ? (accepted + 1u) : accepted);
  constexpr double kAlpha = 0.28;
  ema_accepts_ = (1.0 - kAlpha) * ema_accepts_ + kAlpha * step_accepts;
  ema_trials_ = (1.0 - kAlpha) * ema_trials_ + kAlpha * step_trials;

  steps_observed_++;
  steps_at_k_++;
  if (accepted == drafted) {
    consecutive_full_++;
  } else {
    consecutive_full_ = 0u;
  }
  zero_plain_steps_ = 0u;

  const uint32_t max_k = effective_max_k(context_tokens);
  if (current_k_ > max_k) {
    // Ticket 04: crossed the long-context threshold mid-request; apply the cap immediately.
    current_k_ = max_k;
    steps_at_k_ = 0u;
    consecutive_full_ = 0u;
  }

  const double p = ema_accept();
  uint32_t next_k = current_k_;

  if (moe_cost_enabled_) {
    // Ticket 04: union-aware cost model with expected tok/ms selection (K in 0..max_k).
    AdaptiveKPolicyCaps caps{};
    caps.long_ctx_threshold = long_ctx_threshold_;
    caps.long_ctx_max_k = long_ctx_max_k_;
    caps.allow_zero = allow_zero_;
    const uint32_t opt_k = adaptive_k_select(p, context_tokens, cost_model_, caps);
    if (current_k_ == 0u) {
      // Returning from a K=1 probe while parked at plain decode: resume K=1 only if it wins.
      next_k = (opt_k > 0u) ? 1u : 0u;
    } else if (consecutive_full_ >= 2u && current_k_ < max_k && opt_k > current_k_) {
      next_k = current_k_ + 1u;
    } else if (steps_at_k_ >= 2u) {
      if (opt_k > current_k_) {
        next_k = current_k_ + 1u;
      } else if (opt_k < current_k_) {
        next_k = current_k_ - 1u;
      }
    }
    if (next_k > max_k) next_k = max_k;
    if (!allow_zero_ && next_k < 1u) next_k = 1u;
  } else {
    // Legacy (`ARCJET_ADAPTIVE_K_MOE=0`): original hardcoded thresholds, K always in 1..max_k.
    if (consecutive_full_ >= 2u && current_k_ < max_k) {
      next_k = current_k_ + 1u;
    } else if (steps_at_k_ >= 2u) {
      if (current_k_ == 4u) {
        if (p < 0.72) next_k = 3u;
      } else if (current_k_ == 3u) {
        if (p >= 0.78) {
          next_k = 4u;
        } else if (p < 0.60) {
          next_k = 2u;
        }
      } else if (current_k_ == 2u) {
        if (p >= 0.66) {
          next_k = 3u;
        } else if (p < 0.34) {
          next_k = 1u;
        }
      } else if (current_k_ == 1u) {  // p >= 0.42 -> 2
        if (p >= 0.42) next_k = 2u;
      }
    }
    if (next_k < 1u) next_k = 1u;
    if (next_k > max_k) next_k = max_k;
  }

  if (next_k != current_k_) {
    current_k_ = next_k;
    steps_at_k_ = 0u;
    consecutive_full_ = 0u;
  }
  return current_k_;
}

namespace {

// Ticket 19: single adaptive narrow-step observation helper updating controller + MtpStats.
uint32_t observe_adaptive_step(AdaptiveKController& ctrl,
                               MtpStats& stats,
                               uint32_t drafted,
                               uint32_t accepted,
                               uint32_t context_tokens,
                               AdaptiveKStepSource source,
                               double measured_verify_ms) noexcept {
  const uint32_t next_k = ctrl.observe(drafted, accepted, context_tokens, source,
                                       measured_verify_ms);
  stats.adaptive_v2 = ctrl.adaptive_v2_active() ? 1u : 0u;
  stats.adaptive_feed_steps = ctrl.neural_steps_observed();
  stats.adaptive_lookup_skipped = ctrl.skipped_lookup_steps();
  stats.adaptive_forced_skipped = ctrl.skipped_forced_steps();
  stats.current_k = next_k;
  return next_k;
}

}  // namespace

bool AdaptiveKController::should_probe_from_zero(uint32_t context_tokens) noexcept {
  if (current_k_ != 0u || !allow_zero_ || effective_max_k(context_tokens) == 0u) {
    zero_plain_steps_ = 0u;
    return false;
  }
  ++zero_plain_steps_;
  if (zero_plain_steps_ >= kZeroProbeInterval) {
    zero_plain_steps_ = 0u;
    return true;
  }
  return false;
}

VerifyDecision verify_draft_greedy(const std::vector<uint32_t>& draft_tokens,
                                   const std::vector<uint32_t>& target_argmax) {
  VerifyDecision dec{};
  const uint32_t K = static_cast<uint32_t>(draft_tokens.size());
  dec.emitted_tokens.reserve(K + 1u);
  if (target_argmax.size() < static_cast<size_t>(K) + 1u) {
    return dec;
  }
  dec.accepted_count =
      verify_draft_greedy_into(draft_tokens.data(), K, target_argmax.data(), dec.emitted_tokens);
  return dec;
}

VerifyDecision verify_draft_stochastic(const std::vector<uint32_t>& draft_tokens,
                                       const std::vector<std::vector<float>>& draft_logits,
                                       const float* target_logits_flat,
                                       uint32_t vocab_size,
                                       float temperature,
                                       float top_p,
                                       uint32_t top_k,
                                       std::mt19937_64& rng,
                                       TokenConstraint* constraint,
                                       uint64_t* redraws) {
  const uint32_t K = static_cast<uint32_t>(draft_tokens.size());
  if (!target_logits_flat || vocab_size == 0u || draft_logits.size() < K) {
    return VerifyDecision{};
  }
  std::vector<std::vector<SparseProb>> draft_probs_cached(K);
  for (uint32_t i = 0; i < K; ++i) {
    // A draft-only head may cover a vocabulary prefix (Ticket 13 pruned draft vocab): q(t) = 0
    // for ids beyond it, which the residual `max(0, p - q)` handles exactly.
    const uint32_t dn =
        static_cast<uint32_t>(std::min<size_t>(vocab_size, draft_logits[i].size()));
    if (dn == 0u) return VerifyDecision{};
    compute_filtered_probs_sparse(draft_logits[i].data(), dn, temperature, top_p, top_k,
                                  draft_probs_cached[i]);
  }
  return verify_draft_stochastic_with_cached_draft(draft_tokens, draft_probs_cached,
                                                   target_logits_flat, vocab_size, temperature,
                                                   top_p, top_k, rng, constraint, redraws);
}

uint32_t sample_draft_token(const float* draft_logits,
                            uint32_t draft_vocab,
                            float temperature,
                            float top_p,
                            uint32_t top_k,
                            std::mt19937_64& rng) {
  if (!draft_logits || draft_vocab == 0u) return 0u;
  std::vector<SparseProb> q;
  compute_filtered_probs_sparse(draft_logits, draft_vocab, temperature, top_p, top_k, q);
  return sample_from_sparse(q, rng);
}

VerifyDecision verify_draft_stochastic_deterministic(const std::vector<uint32_t>& draft_tokens,
                                                     const float* target_logits_flat,
                                                     uint32_t vocab_size,
                                                     float temperature,
                                                     float top_p,
                                                     uint32_t top_k,
                                                     std::mt19937_64& rng,
                                                     TokenConstraint* constraint,
                                                     uint64_t* redraws) {
  const uint32_t K = static_cast<uint32_t>(draft_tokens.size());
  if (!target_logits_flat || vocab_size == 0u) {
    return VerifyDecision{};
  }
  std::vector<std::vector<SparseProb>> draft_probs_cached(K);
  for (uint32_t i = 0; i < K; ++i) {
    draft_probs_cached[i].push_back({draft_tokens[i], 1.0});
  }
  return verify_draft_stochastic_with_cached_draft(draft_tokens, draft_probs_cached,
                                                   target_logits_flat, vocab_size, temperature,
                                                   top_p, top_k, rng, constraint, redraws);
}

uint32_t verify_draft_greedy_constrained(const uint32_t* draft_tokens,
                                         uint32_t K,
                                         const uint32_t* target_argmax,
                                         uint32_t vocab_size,
                                         TokenConstraint& constraint,
                                         const RowLogitsFn& row_logits,
                                         std::vector<uint32_t>& emitted_out,
                                         uint64_t* redraws) {
  emitted_out.clear();
  uint32_t accepted = 0u;
  for (uint32_t i = 0u; i <= K; ++i) {
    uint32_t t = target_argmax[i];
    if (!constraint.allows(t)) {
      constraint.note_refused(t);
      const float* row = row_logits ? row_logits(i) : nullptr;
      t = row ? masked_argmax(row, vocab_size, constraint) : constraint.fallback_token();
      if (redraws) ++*redraws;
    }
    emitted_out.push_back(t);
    constraint.accept(t);
    if (i == K || t != draft_tokens[i]) break;
    ++accepted;
  }
  return accepted;
}

uint32_t verify_sequence_lazy_constrained_greedy(const uint32_t* draft_tokens,
                                                 uint32_t K,
                                                 const uint32_t* target_argmax,
                                                 uint32_t vocab_size,
                                                 TokenConstraint& constraint,
                                                 const RowLogitsFn& row_logits,
                                                 std::vector<uint32_t>& emitted_out,
                                                 uint64_t* redraws) {
  emitted_out.clear();
  uint32_t accepted = 0u;
  for (uint32_t j = 0u; j <= K; ++j) {
    const uint32_t t = target_argmax[j];
    if (!constraint.allows(t)) {
      constraint.note_refused(t);
      const float* row = row_logits ? row_logits(j) : nullptr;
      const uint32_t redrawn =
          row ? masked_argmax(row, vocab_size, constraint) : constraint.fallback_token();
      constraint.accept(redrawn);
      if (redraws) ++*redraws;
      emitted_out.push_back(redrawn);
      return j;  // Truncate burst at j + 1 -> normal rollback for rows > j
    }
    emitted_out.push_back(t);
    constraint.accept(t);
    if (j == K || draft_tokens == nullptr || t != draft_tokens[j]) break;
    ++accepted;
  }
  return accepted;
}

uint32_t verify_sequence_lazy_constrained_sampled(const uint32_t* draft_tokens,
                                                  uint32_t K,
                                                  const uint32_t* target_sampled,
                                                  uint32_t vocab_size,
                                                  float temperature,
                                                  float top_p,
                                                  uint32_t top_k,
                                                  float min_p,
                                                  uint64_t seed64,
                                                  uint32_t pos0,
                                                  TokenConstraint& constraint,
                                                  const RowLogitsFn& row_logits,
                                                  std::vector<uint32_t>& emitted_out,
                                                  uint64_t* redraws) {
  emitted_out.clear();
  uint32_t accepted = 0u;
  for (uint32_t j = 0u; j <= K; ++j) {
    const uint32_t t = target_sampled[j];
    if (!constraint.allows(t)) {
      constraint.note_refused(t);
      const float* row = row_logits ? row_logits(j) : nullptr;
      const uint32_t redrawn =
          row ? sample_logits_host_masked(row, vocab_size, temperature, top_p, top_k, min_p,
                                          seed64, pos0 + j, constraint)
              : constraint.fallback_token();
      constraint.accept(redrawn);
      if (redraws) ++*redraws;
      emitted_out.push_back(redrawn);
      return j;  // Truncate burst at j + 1 -> normal rollback for rows > j
    }
    emitted_out.push_back(t);
    constraint.accept(t);
    if (j == K || draft_tokens == nullptr || t != draft_tokens[j]) break;
    ++accepted;
  }
  return accepted;
}

CopyPhase infer_copy_phase(bool constraint_active,
                           const uint32_t* recent_tokens,
                           size_t count) noexcept {
  if (constraint_active) return CopyPhase::kCodeOrTool;
  if (recent_tokens == nullptr || count == 0u) return CopyPhase::kProse;
  // Qwen4 structural special token IDs (CODING_STANDARDS §4.4):
  //   248058 = <tool_call>, 248059 = </tool_call>, 248068 = <think>, 248069 = </think>
  constexpr uint32_t kTokToolCallOpen = 248058u;
  constexpr uint32_t kTokToolCallClose = 248059u;
  constexpr uint32_t kTokThinkOpen = 248068u;
  constexpr uint32_t kTokThinkClose = 248069u;
  // Scan backwards to the most recent structural delimiter (no arbitrary length cap, so long
  // `<think>` or `<tool_call>` blocks >256 tokens preserve their exact phase).
  for (size_t i = 0u; i < count; ++i) {
    const uint32_t tok = recent_tokens[count - 1u - i];
    if (tok == kTokToolCallOpen) return CopyPhase::kCodeOrTool;
    if (tok == kTokToolCallClose) return CopyPhase::kProse;
    if (tok == kTokThinkOpen) return CopyPhase::kThink;
    if (tok == kTokThinkClose) return CopyPhase::kProse;
  }
  return CopyPhase::kProse;
}

uint32_t sample_row_constrained(const float* logits,
                                uint32_t vocab_size,
                                float temperature,
                                float top_p,
                                uint32_t top_k,
                                std::mt19937_64& rng,
                                TokenConstraint* constraint,
                                uint64_t* redraws) {
  std::vector<SparseProb> p_target;
  compute_filtered_probs_sparse(logits, vocab_size, temperature, top_p, top_k, p_target);
  return sample_sparse_constrained(p_target, logits, vocab_size, temperature, top_p, top_k, rng,
                                   constraint, redraws);
}

uint32_t pick_grammar_forced_drafts(const TokenConstraint& constraint,
                                    uint32_t vocab_size,
                                    uint32_t* drafts,
                                    uint32_t max_tokens,
                                    bool* forced) {
  if (forced) *forced = false;
  // v1.7 Ticket 05 (C4): delegate to `extract_grammar_forced_burst` for non-mutation,
  // `allowed_prefix` validation, vocab guard, and stack-staged output preservation.
  const GrammarBurst burst =
      extract_grammar_forced_burst(constraint, vocab_size, drafts, max_tokens);
  if (!burst.certain || burst.len == 0u) return 0u;
  if (forced) *forced = true;
  return burst.len;
}

uint32_t fuse_forced_and_lookup_drafts(uint32_t cur_token,
                                       const uint32_t* history,
                                       size_t history_len,
                                       uint32_t lookup_max_k,
                                       uint32_t min_k_req,
                                       uint32_t vocab_size,
                                       const TokenConstraint* constraint,
                                       PromptLookupProposer* lookup,
                                       bool prompt_lookup_enabled,
                                       bool fuse_enabled,
                                       uint32_t* drafts_out,
                                       bool* forced_out,
                                       uint32_t* matched_n_out,
                                       uint32_t* forced_only_len_out) {
  if (forced_out) *forced_out = false;
  if (matched_n_out) *matched_n_out = 0u;
  if (forced_only_len_out) *forced_only_len_out = 0u;
  if (drafts_out == nullptr || lookup_max_k == 0u || vocab_size == 0u) return 0u;

  auto all_valid = [&](uint32_t n) noexcept -> bool {
    for (uint32_t j = 0u; j < n; ++j) {
      if (drafts_out[j] >= vocab_size) return false;
    }
    return true;
  };

  if (constraint != nullptr && constraint->active()) {
    bool is_forced = false;
    const uint32_t f =
        pick_grammar_forced_drafts(*constraint, vocab_size, drafts_out, lookup_max_k, &is_forced);
    if (f > 0u && is_forced) {
      if (forced_out) *forced_out = true;
      if (forced_only_len_out) *forced_only_len_out = f;
      if (!fuse_enabled || f >= lookup_max_k || !prompt_lookup_enabled || lookup == nullptr) {
        return f;
      }
      // v2.1 SPEC-4B: Append up to `lookup_max_k - f` zero-cost SuffixDecoding tokens after the
      // forced singleton prefix `[history..., cur_token, drafts_out[0..f-1]]`!
      if (history != nullptr && history_len > 0u) {
        lookup->sync_to_history(history, history_len);
      }
      constexpr size_t kMaxPrefixBuf = 64u;
      if (static_cast<size_t>(f) + 1u <= kMaxPrefixBuf) {
        uint32_t prefix_buf[kMaxPrefixBuf]{};
        const size_t max_hist_copy = kMaxPrefixBuf - 1u - static_cast<size_t>(f);
        const size_t hist_take =
            (history != nullptr) ? std::min<size_t>(history_len, max_hist_copy) : 0u;
        const size_t hist_off = (history != nullptr) ? (history_len - hist_take) : 0u;
        size_t p_len = 0u;
        for (size_t i = 0u; i < hist_take; ++i) {
          prefix_buf[p_len++] = history[hist_off + i];
        }
        prefix_buf[p_len++] = cur_token;
        for (uint32_t j = 0u; j < f; ++j) {
          prefix_buf[p_len++] = drafts_out[j];
        }
        if (p_len >= 4u) {
          uint32_t sfx_match_len = 0u;
          const uint32_t sfx_got = lookup->propose(prefix_buf, p_len, drafts_out + f,
                                                   &sfx_match_len, lookup_max_k - f);
          uint32_t valid_sfx = 0u;
          while (valid_sfx < sfx_got && drafts_out[f + valid_sfx] < vocab_size) {
            ++valid_sfx;
          }
          if (valid_sfx > 0u) {
            const uint32_t legal_tot = constraint->allowed_prefix(drafts_out, f + valid_sfx);
            if (legal_tot > f) {
              if (matched_n_out) *matched_n_out = std::min<uint32_t>(sfx_match_len, 4u);
              return std::min<uint32_t>(legal_tot, lookup_max_k);
            }
          }
        }
      }
      return f;
    }
  }

  if (!prompt_lookup_enabled || lookup == nullptr) return 0u;
  if (history != nullptr || history_len == 0u) {
    lookup->sync_to_history(history, history_len);
  }
  uint32_t matched_n = 0u;
  uint32_t got = lookup->propose(cur_token, lookup_max_k, drafts_out, &matched_n);
  if (constraint != nullptr && got > 0u) got = constraint->allowed_prefix(drafts_out, got);
  if (got >= min_k_req && got > 0u && all_valid(got)) {
    if (matched_n_out) *matched_n_out = matched_n;
    return got;
  }
  return 0u;
}

bool select_masked_greedy_draft_from_topk(const xe::gemv::TokenSelectTopKOutput& topk,
                                          uint32_t vocab_size,
                                          const TokenConstraint& constraint,
                                          uint32_t* chain_tokens,
                                          uint32_t slot_idx) noexcept {
  if (chain_tokens == nullptr || vocab_size == 0u) return false;
  const uint32_t cnt = std::min<uint32_t>(topk.header.count, xe::gemv::kTokenSelectMaxTopK);
  const uint32_t prev = chain_tokens[slot_idx];
  for (uint32_t i = 0u; i < cnt; ++i) {
    const uint32_t tid = topk.candidates[i].id;
    const float lv = topk.candidates[i].logit;
    if (tid >= vocab_size || !std::isfinite(lv)) continue;
    chain_tokens[slot_idx] = tid;
    if (constraint.allowed_prefix(chain_tokens, slot_idx + 1u) == (slot_idx + 1u)) {
      return true;
    }
  }
  chain_tokens[slot_idx] = prev;
  return false;
}

bool select_masked_sampled_draft_from_topk(const xe::gemv::TokenSelectTopKOutput& raw_probs,
                                           uint32_t vocab_size,
                                           const TokenConstraint& constraint,
                                           uint64_t seed64,
                                           uint32_t seq_pos,
                                           uint32_t subseq,
                                           uint32_t* chain_tokens,
                                           uint32_t slot_idx,
                                           xe::gemv::TokenSelectTopKOutput& masked_probs_out,
                                           bool keep_existing_if_allowed) noexcept {
  masked_probs_out = xe::gemv::TokenSelectTopKOutput{};
  if (chain_tokens == nullptr || vocab_size == 0u) return false;
  const uint32_t cnt = std::min<uint32_t>(raw_probs.header.count, xe::gemv::kTokenSelectMaxTopK);
  const uint32_t existing_tok = chain_tokens[slot_idx];

  uint32_t kept = 0u;
  double z_allowed = 0.0;
  bool existing_allowed = false;
  for (uint32_t i = 0u; i < cnt; ++i) {
    const uint32_t tid = raw_probs.candidates[i].id;
    const float pv = raw_probs.candidates[i].logit;
    if (tid >= vocab_size || !(pv > 0.0f) || !std::isfinite(pv)) continue;
    chain_tokens[slot_idx] = tid;
    if (constraint.allowed_prefix(chain_tokens, slot_idx + 1u) == (slot_idx + 1u)) {
      masked_probs_out.candidates[kept].id = tid;
      masked_probs_out.candidates[kept].logit = pv;
      ++kept;
      z_allowed += static_cast<double>(pv);
      if (tid == existing_tok) existing_allowed = true;
    }
  }

  if (kept == 0u || !(z_allowed > 0.0) || !std::isfinite(z_allowed)) {
    chain_tokens[slot_idx] = existing_tok;
    masked_probs_out = xe::gemv::TokenSelectTopKOutput{};
    return false;
  }

  masked_probs_out.header.count = kept;
  masked_probs_out.header.total_valid = kept;
  for (uint32_t i = 0u; i < kept; ++i) {
    masked_probs_out.candidates[i].logit =
        static_cast<float>(static_cast<double>(masked_probs_out.candidates[i].logit) / z_allowed);
  }

  if (keep_existing_if_allowed && existing_allowed) {
    chain_tokens[slot_idx] = existing_tok;
    return true;
  }

  const uint32_t seed_lo = static_cast<uint32_t>(seed64);
  const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);
  const double u = static_cast<double>(
      xe::gemv::philox_uniform_01(
          xe::gemv::philox4x32_10(seed_lo, seed_hi, seq_pos, subseq, 0u, 0u).v[0]));
  double acc = 0.0;
  uint32_t picked = masked_probs_out.candidates[kept - 1u].id;
  for (uint32_t i = 0u; i < kept; ++i) {
    acc += static_cast<double>(masked_probs_out.candidates[i].logit);
    if (acc >= u) {
      picked = masked_probs_out.candidates[i].id;
      break;
    }
  }
  chain_tokens[slot_idx] = picked;
  return true;
}

// ============================================================================
// Ticket 42 -- Pure host-side seams implementation
// ============================================================================

void DynamicDraftVocabTracker::init(uint32_t full_vocab_size,
                                    const uint32_t* static_ids,
                                    uint32_t static_count) {
  full_vocab_size_ = full_vocab_size;
  static_rows_ = static_count;
  if (static_count > 0u && static_count < full_vocab_size) {
    static_padded_rows_ = (static_count + 7u) & ~7u;
    const uint32_t max_oov_aligned = ((full_vocab_size - static_count) + 7u) & ~7u;
    dyn_cap_ = std::min(kDynamicDraftVocabCap, max_oov_aligned);
    fixed_total_rows_ = static_padded_rows_ + dyn_cap_;
  } else {
    static_padded_rows_ = static_count;
    dyn_cap_ = 0u;
    fixed_total_rows_ = static_count;
  }

  bitset_words_ = (full_vocab_size + 63u) / 64u;
  static_bitset_.assign(bitset_words_, 0ULL);
  present_bitset_.assign(bitset_words_, 0ULL);
  vocab_map_.assign(fixed_total_rows_, kDraftVocabMaskedId);

  if (static_ids != nullptr) {
    for (uint32_t i = 0u; i < static_count; ++i) {
      const uint32_t tid = static_ids[i];
      vocab_map_[i] = tid;
      if (tid < full_vocab_size_) {
        static_bitset_[tid >> 6u] |= (1ULL << (tid & 63u));
      }
    }
  }
  if (bitset_words_ > 0u) {
    std::memcpy(present_bitset_.data(), static_bitset_.data(), bitset_words_ * sizeof(uint64_t));
  }
  dyn_ring_.fill(kDraftVocabMaskedId);
  dirty_order_.fill(0u);
  dirty_flags_.fill(0u);
  dyn_head_ = 0u;
  dyn_count_ = 0u;
  has_synced_ = false;
  force_resync_on_next_ = false;
  synced_slot_base_ = 0u;
  synced_len_ = 0u;
  synced_prefix_hash_ = 0ULL;
}

void DynamicDraftVocabTracker::clear_dynamic() noexcept {
  if (bitset_words_ > 0u && !present_bitset_.empty() && !static_bitset_.empty()) {
    std::memcpy(present_bitset_.data(), static_bitset_.data(), bitset_words_ * sizeof(uint64_t));
  }
  for (uint32_t s = 0u; s < dyn_cap_; ++s) {
    dyn_ring_[s] = kDraftVocabMaskedId;
    if (static_padded_rows_ + s < vocab_map_.size()) {
      vocab_map_[static_padded_rows_ + s] = kDraftVocabMaskedId;
    }
  }
  dyn_head_ = 0u;
  dyn_count_ = 0u;
  has_synced_ = false;
  force_resync_on_next_ = false;
  synced_slot_base_ = 0u;
  synced_len_ = 0u;
  synced_prefix_hash_ = 0ULL;
}

uint32_t DynamicDraftBonusTracker::bitset_words_for(uint32_t full_vocab_size) noexcept {
  const size_t words = (static_cast<size_t>(full_vocab_size) + 63u) / 64u;
  return static_cast<uint32_t>((words > 0xFFFFFFFFu) ? 0xFFFFFFFFu : words);
}

void DynamicDraftBonusTracker::init(uint32_t full_vocab_size,
                                    const uint32_t* static_ids,
                                    uint32_t static_count) {
  full_vocab_size_ = full_vocab_size;
  static_rows_ = static_count;
  bitset_words_ = bitset_words_for(full_vocab_size_);
  present_bitset_.assign(bitset_words_, 0ULL);
  vocab_map_.assign(static_cast<size_t>(static_rows_) + kCapacity,
                    xe::gemv::kScreenedInvalidTokenId);
  bonus_ids_.fill(xe::gemv::kScreenedInvalidTokenId);
  for (uint32_t i = 0u; i < static_count; ++i) {
    const uint32_t tid = static_ids ? static_ids[i] : i;
    vocab_map_[i] = tid;
    if (tid < full_vocab_size_ && (tid >> 6u) < present_bitset_.size()) {
      present_bitset_[tid >> 6u] |= (1ULL << (tid & 63u));
    }
  }
  bonus_head_ = 0u;
  bonus_count_ = 0u;
  has_synced_ = false;
  force_resync_on_next_ = false;
  synced_slot_base_ = 0u;
  synced_len_ = 0u;
  synced_prefix_hash_ = 0ULL;
}

void DynamicDraftBonusTracker::clear_dynamic() noexcept {
  for (uint32_t i = 0u; i < kCapacity; ++i) {
    const uint32_t tid = bonus_ids_[i];
    if (tid < full_vocab_size_ && (tid >> 6u) < present_bitset_.size()) {
      present_bitset_[tid >> 6u] &= ~(1ULL << (tid & 63u));
    }
    bonus_ids_[i] = xe::gemv::kScreenedInvalidTokenId;
    if (static_rows_ + i < vocab_map_.size()) {
      vocab_map_[static_rows_ + i] = xe::gemv::kScreenedInvalidTokenId;
    }
  }
  bonus_head_ = 0u;
  bonus_count_ = 0u;
  has_synced_ = false;
  force_resync_on_next_ = false;
  synced_slot_base_ = 0u;
  synced_len_ = 0u;
  synced_prefix_hash_ = 0ULL;
}

bool DynamicDraftBonusTracker::contains(uint32_t token_id) const noexcept {
  if (token_id >= full_vocab_size_) return false;
  const uint32_t word = token_id >> 6u;
  if (word >= present_bitset_.size()) return false;
  return (present_bitset_[word] & (1ULL << (token_id & 63u))) != 0ULL;
}

bool DynamicDraftBonusTracker::sync_history(const uint32_t* history,
                                            size_t history_len,
                                            uint32_t slot_base,
                                            bool* out_rewound,
                                            uint32_t extra_token) noexcept {
  if (out_rewound) *out_rewound = false;
  if (full_vocab_size_ == 0u || static_rows_ == 0u) return false;
  constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
  constexpr uint64_t kFnvPrime = 1099511628211ULL;
  auto hash_prefix = [](const uint32_t* p, size_t n) noexcept -> uint64_t {
    uint64_t h = kFnvOffset;
    if (!p) return h;
    for (size_t i = 0u; i < n; ++i) {
      h ^= static_cast<uint64_t>(p[i]);
      h *= kFnvPrime;
    }
    return h;
  };
  bool rewound = !has_synced_ || force_resync_on_next_ || (slot_base != synced_slot_base_) ||
                 (history_len < synced_len_);
  if (!rewound && synced_len_ > 0u) {
    if (hash_prefix(history, synced_len_) != synced_prefix_hash_) {
      rewound = true;
    }
  }
  bool changed = false;
  size_t scan_from = synced_len_;
  if (rewound) {
    if (out_rewound) *out_rewound = true;
    for (uint32_t i = 0u; i < kCapacity; ++i) {
      const uint32_t old = bonus_ids_[i];
      if (old != xe::gemv::kScreenedInvalidTokenId) {
        if (old < full_vocab_size_) {
          present_bitset_[old >> 6u] &= ~(1ULL << (old & 63u));
        }
        bonus_ids_[i] = xe::gemv::kScreenedInvalidTokenId;
        vocab_map_[static_rows_ + i] = xe::gemv::kScreenedInvalidTokenId;
        changed = true;
      }
    }
    bonus_head_ = 0u;
    bonus_count_ = 0u;
    scan_from = 0u;
    force_resync_on_next_ = false;
  }
  auto insert_tok = [&](uint32_t tid) noexcept {
    if (tid >= full_vocab_size_) return;
    const uint64_t bit = 1ULL << (tid & 63u);
    if ((present_bitset_[tid >> 6u] & bit) != 0ULL) return;
    const uint32_t slot = bonus_head_;
    const uint32_t evicted = bonus_ids_[slot];
    if (evicted != xe::gemv::kScreenedInvalidTokenId && evicted < full_vocab_size_) {
      present_bitset_[evicted >> 6u] &= ~(1ULL << (evicted & 63u));
    } else if (bonus_count_ < kCapacity) {
      ++bonus_count_;
    }
    bonus_ids_[slot] = tid;
    vocab_map_[static_rows_ + slot] = tid;
    present_bitset_[tid >> 6u] |= bit;
    bonus_head_ = (bonus_head_ + 1u) % kCapacity;
    changed = true;
  };
  if (history != nullptr) {
    for (size_t i = scan_from; i < history_len; ++i) {
      insert_tok(history[i]);
    }
  }
  if (extra_token != xe::gemv::kScreenedInvalidTokenId) {
    insert_tok(extra_token);
  }
  synced_slot_base_ = slot_base;
  synced_len_ = history_len;
  synced_prefix_hash_ = hash_prefix(history, history_len);
  has_synced_ = true;
  return changed;
}

bool DynamicDraftVocabTracker::contains(uint32_t token_id) const noexcept {
  if (token_id >= full_vocab_size_ || (token_id >> 6u) >= present_bitset_.size()) return false;
  return (present_bitset_[token_id >> 6u] & (1ULL << (token_id & 63u))) != 0ULL;
}

uint32_t DynamicDraftVocabTracker::sync_history(const uint32_t* history,
                                                size_t history_len,
                                                uint32_t slot_base,
                                                DynamicVocabSlotUpdate* updates_out,
                                                uint32_t max_updates,
                                                bool* out_rewound,
                                                uint32_t extra_token) noexcept {
  if (out_rewound) *out_rewound = false;
  if (dyn_cap_ == 0u || (history_len > 0u && history == nullptr)) return 0u;

  constexpr uint64_t kFnvOffset = 0xCBF29CE484222325ULL;
  constexpr uint64_t kFnvPrime = 0x100000001B3ULL;
  auto hash_prefix = [&](size_t n) noexcept -> uint64_t {
    uint64_t h = kFnvOffset;
    for (size_t i = 0u; i < n; ++i) {
      h ^= static_cast<uint64_t>(history[i]);
      h *= kFnvPrime;
    }
    return h;
  };

  bool need_resync = false;
  size_t scan_start = 0u;
  uint64_t cur_hash = kFnvOffset;

  if (force_resync_on_next_) {
    force_resync_on_next_ = false;
    need_resync = (dyn_count_ > 0u);
    scan_start = 0u;
  } else if (!has_synced_) {
    scan_start = 0u;
  } else if (slot_base != synced_slot_base_ || history_len < synced_len_) {
    need_resync = true;
  } else {
    const uint64_t pfx_hash = hash_prefix(synced_len_);
    if (pfx_hash == synced_prefix_hash_) {
      if (history_len == synced_len_ &&
          (extra_token >= full_vocab_size_ || contains(extra_token))) {
        return 0u;
      }
      scan_start = synced_len_;
      cur_hash = pfx_hash;
    } else {
      need_resync = true;
    }
  }

  uint32_t dirty_count = 0u;
  auto mark_slot_dirty = [&](uint32_t slot) noexcept {
    if (dirty_flags_[slot] == 0u) {
      dirty_flags_[slot] = 1u;
      dirty_order_[dirty_count++] = static_cast<uint16_t>(slot);
    }
  };
  auto insert_oov_tok = [&](uint32_t tok) noexcept {
    if (tok >= full_vocab_size_) return;
    const uint32_t w = tok >> 6u;
    const uint64_t mask = 1ULL << (tok & 63u);
    if ((present_bitset_[w] & mask) != 0ULL) return;

    const uint32_t slot = dyn_head_;
    const uint32_t evicted_tok = dyn_ring_[slot];
    if (evicted_tok != kDraftVocabMaskedId && evicted_tok < full_vocab_size_) {
      present_bitset_[evicted_tok >> 6u] &= ~(1ULL << (evicted_tok & 63u));
    }
    dyn_ring_[slot] = tok;
    vocab_map_[static_padded_rows_ + slot] = tok;
    present_bitset_[w] |= mask;
    mark_slot_dirty(slot);

    dyn_head_ = (slot + 1u < dyn_cap_) ? (slot + 1u) : 0u;
    if (dyn_count_ < dyn_cap_) ++dyn_count_;
  };

  if (need_resync) {
    if (out_rewound) *out_rewound = true;
    const uint32_t prev_active = dyn_count_;
    if (bitset_words_ > 0u) {
      std::memcpy(present_bitset_.data(), static_bitset_.data(), bitset_words_ * sizeof(uint64_t));
    }
    for (uint32_t s = 0u; s < dyn_cap_; ++s) {
      dyn_ring_[s] = kDraftVocabMaskedId;
      vocab_map_[static_padded_rows_ + s] = kDraftVocabMaskedId;
    }
    for (uint32_t s = 0u; s < prev_active && s < dyn_cap_; ++s) {
      mark_slot_dirty(s);
    }
    dyn_head_ = 0u;
    dyn_count_ = 0u;
    scan_start = 0u;
    cur_hash = kFnvOffset;
  }

  for (size_t idx = scan_start; idx < history_len; ++idx) {
    const uint32_t tok = history[idx];
    cur_hash ^= static_cast<uint64_t>(tok);
    cur_hash *= kFnvPrime;
    insert_oov_tok(tok);
  }
  if (extra_token < full_vocab_size_) {
    insert_oov_tok(extra_token);
  }

  has_synced_ = true;
  synced_slot_base_ = slot_base;
  synced_len_ = history_len;
  synced_prefix_hash_ = cur_hash;

  uint32_t emitted = 0u;
  const uint32_t cap = (updates_out != nullptr) ? std::min(dirty_count, max_updates) : 0u;
  for (uint32_t i = 0u; i < dirty_count; ++i) {
    const uint32_t slot = dirty_order_[i];
    dirty_flags_[slot] = 0u;
    if (i < cap) {
      updates_out[emitted++] = {static_padded_rows_ + slot, vocab_map_[static_padded_rows_ + slot]};
    }
  }
  return emitted;
}

MtpDecodeKvUpkeepPlan plan_mtp_decode_kv_upkeep(bool prompt_kv_enabled,
                                                bool zero_hole_enabled,
                                                bool skipped_mtp_draft,
                                                uint32_t pos0,
                                                uint32_t M,
                                                uint32_t accepted_count,
                                                uint32_t old_mtp_seq,
                                                uint32_t max_seq_len) noexcept {
  (void)old_mtp_seq;
  MtpDecodeKvUpkeepPlan p{};
  if (M == 0u || accepted_count >= M) return p;
  const uint32_t commit_n = accepted_count + 1u;
  const bool need_rollback = (commit_n < M);
  const uint32_t new_mtp_seq = (pos0 + commit_n > 0u) ? (pos0 + commit_n - 1u) : 0u;

  if (!prompt_kv_enabled || !zero_hole_enabled) {
    if (!skipped_mtp_draft && !need_rollback && M > 1u && new_mtp_seq > 0u) {
      p.zero_skipped_in_commit = true;
      p.zero_skipped_pos = new_mtp_seq - 1u;
    }
    return p;
  }

  if (skipped_mtp_draft) {
    if (pos0 > 0u) {
      const uint32_t slot_lo = pos0 - 1u;
      const uint32_t rows = accepted_count + 1u;
      if (slot_lo < max_seq_len && rows <= max_seq_len - slot_lo) {
        p.run = true;
        p.slot_lo = slot_lo;
        p.rows = rows;
        p.prepend_prev_backbone_last = true;
        p.res_hc_first_row = 0u;
        p.res_hc_rows = accepted_count;
        p.token_hist_first_pos = pos0;
      }
    } else if (accepted_count > 0u && accepted_count <= max_seq_len) {
      p.run = true;
      p.slot_lo = 0u;
      p.rows = accepted_count;
      p.prepend_prev_backbone_last = false;
      p.res_hc_first_row = 0u;
      p.res_hc_rows = accepted_count;
      p.token_hist_first_pos = 1u;
    }
    return p;
  }

  // Neural MTP ran (`skipped_mtp_draft == false`): partial reject already has [0, new_mtp_seq)
  // populated by the draft chain; full accept (`!need_rollback && M > 1`) is missing 1 bonus slot.
  if (!need_rollback && M > 1u && new_mtp_seq > 0u) {
    const uint32_t bonus_slot = new_mtp_seq - 1u;  // == pos0 + K - 1
    if (bonus_slot < max_seq_len && accepted_count >= 1u) {
      p.run = true;
      p.slot_lo = bonus_slot;
      p.rows = 1u;
      p.prepend_prev_backbone_last = false;
      p.res_hc_first_row = accepted_count - 1u;
      p.res_hc_rows = 1u;
      p.token_hist_first_pos = bonus_slot + 1u;
      p.zero_skipped_in_commit = false;
    } else {
      p.zero_skipped_in_commit = true;
      p.zero_skipped_pos = bonus_slot;
    }
  }
  return p;
}

uint32_t parse_slot_graph_cache_ways(const char* env_val, uint32_t default_ways) noexcept {
  const uint32_t clamped_def =
      std::max<uint32_t>(1u, std::min<uint32_t>(default_ways, kMaxSlotGraphCacheWays));
  if (env_val == nullptr || env_val[0] == '\0') return clamped_def;
  char* end = nullptr;
  const unsigned long parsed = std::strtoul(env_val, &end, 10);
  if (end == env_val || *end != '\0') return clamped_def;
  if (parsed < 1ul) return 1u;
  if (parsed > static_cast<unsigned long>(kMaxSlotGraphCacheWays)) return kMaxSlotGraphCacheWays;
  return static_cast<uint32_t>(parsed);
}

void SlotGraphLruPolicy::set_ways(uint32_t ways) noexcept {
  ways_ = std::max<uint32_t>(1u, std::min<uint32_t>(ways, kMaxSlotGraphCacheWays));
  for (uint32_t i = ways_; i < kMaxSlotGraphCacheWays; ++i) {
    entries_[i] = Entry{};
  }
}

SlotGraphLruPolicy::LookupResult SlotGraphLruPolicy::lookup_or_assign(uint32_t slot_base) noexcept {
  for (uint32_t i = 0u; i < ways_; ++i) {
    if (entries_[i].valid && entries_[i].slot_base == slot_base) {
      entries_[i].last_touch = ++clock_;
      ++hits_;
      return {i, /*hit=*/true, /*evicted=*/false, 0u};
    }
  }

  ++misses_;
  for (uint32_t i = 0u; i < ways_; ++i) {
    if (!entries_[i].valid) {
      entries_[i].valid = true;
      entries_[i].slot_base = slot_base;
      entries_[i].last_touch = ++clock_;
      return {i, /*hit=*/false, /*evicted=*/false, 0u};
    }
  }

  uint32_t victim = 0u;
  for (uint32_t i = 1u; i < ways_; ++i) {
    if (entries_[i].last_touch < entries_[victim].last_touch) {
      victim = i;
    }
  }
  const uint32_t old_base = entries_[victim].slot_base;
  entries_[victim].slot_base = slot_base;
  entries_[victim].last_touch = ++clock_;
  entries_[victim].valid = true;
  ++evictions_;
  return {victim, /*hit=*/false, /*evicted=*/true, old_base};
}

void SlotGraphLruPolicy::invalidate_all() noexcept {
  for (auto& e : entries_) {
    e = Entry{};
  }
  ++invalidations_;
}

bool SlotGraphLruPolicy::is_resident(uint32_t slot_base) const noexcept {
  for (uint32_t i = 0u; i < ways_; ++i) {
    if (entries_[i].valid && entries_[i].slot_base == slot_base) return true;
  }
  return false;
}

namespace {

bool env_flag_is_true(const char* v) noexcept {
  if (v == nullptr || v[0] == '\0') return false;
  return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
         std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0;
}

bool env_flag_is_false(const char* v) noexcept {
  if (v == nullptr || v[0] == '\0') return false;
  return std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
         std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0;
}

struct SparseTopKDist {
  uint32_t count = 0u;
  uint32_t ids[xe::gemv::kTokenSelectMaxTopK]{};
  double probs[xe::gemv::kTokenSelectMaxTopK]{};
};

void build_target_dist_from_topk(const xe::gemv::TokenSelectTopKOutput& tk,
                                 float temperature,
                                 float top_p,
                                 uint32_t top_k,
                                 SparseTopKDist& out,
                                 float min_p = 0.0f) noexcept {
  uint32_t cnt = std::min<uint32_t>(tk.header.count, xe::gemv::kTokenSelectMaxTopK);
  if (top_k > 0u && top_k < cnt) cnt = top_k;
  if (cnt == 0u) {
    out.count = 1u;
    out.ids[0] = 0u;
    out.probs[0] = 1.0;
    return;
  }
  const float max_l = tk.candidates[0].logit;
  const uint32_t best_id = tk.candidates[0].id;
  if (temperature <= 0.0f || cnt <= 1u || top_p <= 0.0f || min_p >= 1.0f ||
      !std::isfinite(max_l)) {
    out.count = 1u;
    out.ids[0] = best_id;
    out.probs[0] = 1.0;
    return;
  }

  const double inv_t = 1.0 / static_cast<double>(temperature);
  const bool use_min_p = (min_p > 0.0f);
  const double min_p_d = static_cast<double>(min_p);
  double w[xe::gemv::kTokenSelectMaxTopK]{};
  uint32_t surviving = 0u;
  double z = 0.0;
  for (uint32_t i = 0u; i < cnt; ++i) {
    const double wr = std::exp(static_cast<double>(tk.candidates[i].logit - max_l) * inv_t);
    if (i > 0u && use_min_p && wr < min_p_d) break;
    w[i] = wr;
    z += wr;
    ++surviving;
  }
  if (surviving == 0u || !(z > 0.0) || !std::isfinite(z)) {
    out.count = 1u;
    out.ids[0] = best_id;
    out.probs[0] = 1.0;
    return;
  }

  // When `top_k == 0` and `min_p == 0`, use exact GPU full-vocab partition function `z_all`
  // (`header.z_all_hi + header.z_all_lo`) whenever available so `top_p` cutoff matches the exact
  // full-vocabulary nucleus (`TV == 0.0`).
  double z_denom = z;
  if (top_k == 0u && !use_min_p) {
    const double z_all =
        static_cast<double>(tk.header.z_all_hi) + static_cast<double>(tk.header.z_all_lo);
    if (z_all > z && std::isfinite(z_all)) {
      z_denom = z_all;
    }
  }

  uint32_t active = surviving;
  if (top_p > 0.0f && top_p < 1.0f) {
    const double thresh = static_cast<double>(top_p) * z_denom;
    double cum = 0.0;
    for (uint32_t i = 0u; i < surviving; ++i) {
      cum += w[i];
      active = i + 1u;
      if (cum >= thresh) break;
    }
  }
  double asum = 0.0;
  for (uint32_t i = 0u; i < active; ++i) asum += w[i];
  if (!(asum > 0.0) || !std::isfinite(asum)) {
    out.count = 1u;
    out.ids[0] = best_id;
    out.probs[0] = 1.0;
    return;
  }
  out.count = active;
  for (uint32_t i = 0u; i < active; ++i) {
    out.ids[i] = tk.candidates[i].id;
    out.probs[i] = w[i] / asum;
  }
}

/// True iff `tk` (`count <= 256` + optional `z_all_{hi,lo}`) mathematically contains 100% of the
/// full-vocabulary `top_k` / `min_p` / `top_p` target distribution support (zero tail truncation).
bool target_topk_covers_full_support(const xe::gemv::TokenSelectTopKOutput& tk,
                                     uint32_t vocab_size,
                                     float temperature,
                                     float top_p,
                                     uint32_t top_k,
                                     float min_p) noexcept {
  const uint32_t raw_cnt = std::min<uint32_t>(tk.header.count, xe::gemv::kTokenSelectMaxTopK);
  if (raw_cnt == 0u) return true;
  const float max_l = tk.candidates[0].logit;
  if (temperature <= 0.0f || top_k == 1u || top_p <= 0.0f || min_p >= 1.0f ||
      !std::isfinite(max_l)) {
    return true;
  }
  if (top_k > 0u && top_k <= raw_cnt) return true;
  if (vocab_size > 0u && raw_cnt >= vocab_size) return true;
  if (tk.header.total_valid > 0u && raw_cnt >= tk.header.total_valid) return true;

  const double inv_t = 1.0 / static_cast<double>(temperature);
  if (min_p > 0.0f) {
    const double w_last =
        std::exp(static_cast<double>(tk.candidates[raw_cnt - 1u].logit - max_l) * inv_t);
    return w_last < static_cast<double>(min_p);
  }
  if (top_k == 0u && top_p > 0.0f && top_p < 1.0f) {
    const double z_all =
        static_cast<double>(tk.header.z_all_hi) + static_cast<double>(tk.header.z_all_lo);
    if (!(z_all > 0.0) || !std::isfinite(z_all)) return false;
    double sum_top = 0.0;
    for (uint32_t i = 0u; i < raw_cnt; ++i) {
      sum_top += std::exp(static_cast<double>(tk.candidates[i].logit - max_l) * inv_t);
    }
    return sum_top >= static_cast<double>(top_p) * z_all * (1.0 + 1e-5);
  }
  return false;
}

uint32_t sample_from_topk_dist(const uint32_t* ids,
                               const double* weights,
                               uint32_t count,
                               double sum,
                               double u01) noexcept {
  if (count == 0u) return 0u;
  if (!(sum > 0.0)) return ids[0];
  const double target = u01 * sum;
  double acc = 0.0;
  uint32_t last_nz = ids[0];
  for (uint32_t i = 0u; i < count; ++i) {
    if (weights[i] > 0.0) last_nz = ids[i];
    acc += weights[i];
    if (acc >= target) return ids[i];
  }
  return last_nz;
}

}  // namespace

bool resolve_wide_verify_xmx(uint32_t M,
                             uint32_t hidden_size,
                             bool is_sampled,
                             const char* env_xmx,
                             const char* env_simt) noexcept {
  if (M < 8u) return false;
  if (env_flag_is_true(env_simt)) return false;
  if (env_flag_is_false(env_xmx)) return false;
  if (env_flag_is_true(env_xmx)) return true;
  return (hidden_size >= 512u) || is_sampled;
}

namespace {

uint32_t verify_draft_stochastic_sparse_topk_into(
    const uint32_t* draft_tokens,
    const xe::gemv::TokenSelectTopKOutput* draft_active_probs,
    uint32_t K,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed64,
    uint32_t pos0,
    std::vector<uint32_t>& emitted_out,
    float min_p = 0.0f,
    bool emit_bonus_at_leaf = true) {
  emitted_out.clear();
  if (!target_topk_rows) return 0u;

  const uint32_t seed_lo = static_cast<uint32_t>(seed64);
  const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);

  SparseTopKDist target_dist{};
  double res_weights[xe::gemv::kTokenSelectMaxTopK]{};
  uint32_t res_ids[xe::gemv::kTokenSelectMaxTopK]{};

  auto compute_draft_sum = [&](uint32_t row_j, uint32_t& out_cnt) noexcept -> double {
    out_cnt = 0u;
    if (draft_active_probs == nullptr) return 0.0;
    out_cnt =
        std::min<uint32_t>(draft_active_probs[row_j].header.count, xe::gemv::kTokenSelectMaxTopK);
    double d_sum = 0.0;
    for (uint32_t i = 0u; i < out_cnt; ++i) {
      const double pv = static_cast<double>(draft_active_probs[row_j].candidates[i].logit);
      if (pv > 0.0 && std::isfinite(pv)) d_sum += pv;
    }
    return d_sum;
  };

  auto lookup_draft_prob = [&](uint32_t row_j, uint32_t d_cnt, double d_sum,
                               uint32_t tid) noexcept -> double {
    if (draft_active_probs == nullptr) {  // point mass at the drafted token
      return (tid == (draft_tokens ? draft_tokens[row_j] : 0u)) ? 1.0 : 0.0;
    }
    if (!(d_sum > 0.0)) return 0.0;
    double acc_p = 0.0;
    for (uint32_t i = 0u; i < d_cnt; ++i) {
      if (draft_active_probs[row_j].candidates[i].id == tid) {
        const double pv = static_cast<double>(draft_active_probs[row_j].candidates[i].logit);
        if (pv > 0.0 && std::isfinite(pv)) acc_p += pv;
      }
    }
    return acc_p / d_sum;
  };

  // v3.5 Exact Adaptive-Depth Block Verification (`include/arcjet/block_verify.h`, `TV == 0.000`).
  // Stack-allocated (`<= 32` draft tokens = zero heap allocations); falls back cleanly to
  // token-by-token Leviathan-Chen when `ARCJET_BLOCK_VERIFY=0` or `K > kBlockVerifyMaxK`.
  if (K >= 1u && K <= arcjet::kBlockVerifyMaxK &&
      parse_block_verify_env(std::getenv("ARCJET_BLOCK_VERIFY"))) {
    arcjet::BlockVerifySchedule sched{};
    sched.r[0] = 1.0;

    for (uint32_t j = 0u; j < K; ++j) {
      build_target_dist_from_topk(target_topk_rows[j], temperature, top_p, top_k, target_dist,
                                  min_p);
      const uint32_t d = draft_tokens ? draft_tokens[j] : 0u;
      uint32_t d_cnt = 0u;
      const double d_sum = compute_draft_sum(j, d_cnt);
      arcjet::block_verify_observe_position(
          sched, j, d,
          [&](auto&& emit) noexcept {
            for (uint32_t i = 0u; i < target_dist.count; ++i) {
              emit(target_dist.ids[i], target_dist.probs[i]);
            }
          },
          [&](uint32_t tid) noexcept { return lookup_draft_prob(j, d_cnt, d_sum, tid); });
    }
    arcjet::block_verify_finalize(sched, K, emit_bonus_at_leaf);
    warn_zero_q_drafts(sched);

    const arcjet::BlockVerifyOutcome outcome = arcjet::block_verify_select_level(
        sched, [&](uint32_t j_pos) noexcept {
          return static_cast<double>(xe::gemv::philox_uniform_01(
              xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + j_pos, 0x100u + j_pos, 0u, 0u)
                  .v[0]));
        });

    const uint32_t tau = outcome.accepted_count;
    for (uint32_t j = 0u; j < tau; ++j) {
      emitted_out.push_back(draft_tokens ? draft_tokens[j] : 0u);
    }

    if (outcome.sample_bonus) {
      build_target_dist_from_topk(target_topk_rows[K], temperature, top_p, top_k, target_dist,
                                  min_p);
      const double u_bonus = static_cast<double>(xe::gemv::philox_uniform_01(
          xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + K, 0x300u, 0u, 0u).v[0]));
      const uint32_t bonus = sample_from_topk_dist(target_dist.ids, target_dist.probs,
                                                   target_dist.count, 1.0, u_bonus);
      emitted_out.push_back(bonus);
      return K;
    }
    if (!outcome.sample_residual) {
      return K;
    }

    build_target_dist_from_topk(target_topk_rows[tau], temperature, top_p, top_k, target_dist,
                                min_p);
    uint32_t d_cnt_tau = 0u;
    const double d_sum_tau = compute_draft_sum(tau, d_cnt_tau);
    uint32_t rcnt = 0u;
    const double rsum = arcjet::block_verify_build_residual(
        outcome.residual_scale_r,
        [&](auto&& emit) noexcept {
          for (uint32_t i = 0u; i < target_dist.count; ++i) {
            emit(target_dist.ids[i], target_dist.probs[i]);
          }
        },
        [&](uint32_t tid) noexcept { return lookup_draft_prob(tau, d_cnt_tau, d_sum_tau, tid); },
        [&](uint32_t tid, double w) noexcept {
          res_ids[rcnt] = tid;
          res_weights[rcnt] = w;
          ++rcnt;
        });
    const double u_res = static_cast<double>(xe::gemv::philox_uniform_01(
        xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + tau, 0x200u + tau, 0u, 0u).v[0]));
    const uint32_t corr =
        (rsum > 1e-12)
            ? sample_from_topk_dist(res_ids, res_weights, rcnt, rsum, u_res)
            : sample_from_topk_dist(target_dist.ids, target_dist.probs, target_dist.count, 1.0,
                                    u_res);
    emitted_out.push_back(corr);
    return tau;
  }

  // Fallback (`ARCJET_BLOCK_VERIFY=0` or `K <= 1`): token-by-token Leviathan-Chen.
  uint32_t accepted_count = 0u;
  for (uint32_t j = 0u; j < K; ++j) {
    build_target_dist_from_topk(target_topk_rows[j], temperature, top_p, top_k, target_dist, min_p);
    const uint32_t d = draft_tokens ? draft_tokens[j] : 0u;

    double pt = 0.0;
    for (uint32_t i = 0u; i < target_dist.count; ++i) {
      if (target_dist.ids[i] == d) {
        pt = target_dist.probs[i];
        break;
      }
    }

    uint32_t d_cnt = 0u;
    const double d_sum = compute_draft_sum(j, d_cnt);
    const double pd = lookup_draft_prob(j, d_cnt, d_sum, d);
    const double accept_prob = (pd > 0.0) ? std::min(1.0, pt / pd) : (pt > 0.0 ? 1.0 : 0.0);
    const double u_acc = static_cast<double>(
        xe::gemv::philox_uniform_01(
            xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + j, 0x100u + j, 0u, 0u).v[0]));

    if (u_acc < accept_prob) {
      emitted_out.push_back(d);
      accepted_count++;
    } else {
      uint32_t rcnt = 0u;
      double rsum = 0.0;
      for (uint32_t i = 0u; i < target_dist.count; ++i) {
        const uint32_t tid = target_dist.ids[i];
        const double diff = std::max(0.0, target_dist.probs[i] - lookup_draft_prob(j, d_cnt, d_sum, tid));
        if (diff > 0.0) {
          res_ids[rcnt] = tid;
          res_weights[rcnt] = diff;
          ++rcnt;
          rsum += diff;
        }
      }
      const double u_res = static_cast<double>(
          xe::gemv::philox_uniform_01(
              xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + j, 0x200u + j, 0u, 0u).v[0]));
      const uint32_t corr =
          (rsum > 1e-12)
              ? sample_from_topk_dist(res_ids, res_weights, rcnt, rsum, u_res)
              : sample_from_topk_dist(target_dist.ids, target_dist.probs, target_dist.count, 1.0,
                                      u_res);
      emitted_out.push_back(corr);
      return accepted_count;
    }
  }

  if (!emit_bonus_at_leaf && K > 0u) {
    return accepted_count;
  }
  build_target_dist_from_topk(target_topk_rows[K], temperature, top_p, top_k, target_dist, min_p);
  const double u_bonus = static_cast<double>(
      xe::gemv::philox_uniform_01(
          xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + K, 0x300u, 0u, 0u).v[0]));
  const uint32_t bonus =
      sample_from_topk_dist(target_dist.ids, target_dist.probs, target_dist.count, 1.0, u_bonus);
  emitted_out.push_back(bonus);
  return accepted_count;
}

}  // namespace

VerifyDecision verify_draft_stochastic_sparse_topk(
    const uint32_t* draft_tokens,
    const xe::gemv::TokenSelectTopKOutput* draft_active_probs,
    uint32_t K,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed64,
    uint32_t pos0,
    float min_p,
    bool emit_bonus_at_leaf) {
  VerifyDecision dec{};
  if (!target_topk_rows) return dec;
  const uint32_t reserve_n = (emit_bonus_at_leaf || K == 0u) ? (K + 1u) : K;
  dec.emitted_tokens.reserve(reserve_n);
  dec.accepted_count = verify_draft_stochastic_sparse_topk_into(
      draft_tokens, draft_active_probs, K, target_topk_rows, temperature, top_p, top_k, seed64,
      pos0, dec.emitted_tokens, min_p, emit_bonus_at_leaf);
  return dec;
}

namespace {

uint32_t verify_dflash2_block_sampled_sparse_topk_into(
    const Dflash2BlockResult& block,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed64,
    uint32_t pos0,
    std::vector<uint32_t>& emitted_out) {
  emitted_out.clear();
  const uint32_t K = std::min<uint32_t>(block.count, kDflash2MaxBlockDrafts);
  if (!target_topk_rows || K == 0u || vocab_size == 0u) return 0u;
  xe::gemv::TokenSelectTopKOutput draft_probs[kDflash2MaxBlockDrafts]{};
  dflash2_block_to_draft_topk_probs(block, vocab_size, draft_probs);
  return verify_draft_stochastic_sparse_topk_into(
      block.tokens, draft_probs, K, target_topk_rows, temperature, top_p, top_k, seed64, pos0,
      emitted_out);
}

void compute_filtered_probs_full_minp_into(
    const float* logits,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    float min_p,
    std::vector<std::pair<uint32_t, float>>& cands,
    std::vector<SparseProb>& probs_out) {
  probs_out.clear();
  cands.clear();
  if (!logits || vocab_size == 0u) return;

  uint32_t best_id = 0u;
  float max_l = -std::numeric_limits<float>::infinity();
  for (uint32_t i = 0u; i < vocab_size; ++i) {
    const float v = logits[i];
    if (std::isfinite(v) && v > max_l) {
      max_l = v;
      best_id = i;
    }
  }
  if (!std::isfinite(max_l)) {
    probs_out.push_back({0u, 1.0});
    return;
  }
  if (temperature <= 0.0f || top_k == 1u) {
    probs_out.push_back({best_id, 1.0});
    return;
  }

  float thresh = max_l - 45.0f * temperature;
  if (min_p > 0.0f) {
    if (min_p >= 1.0f) {
      probs_out.push_back({best_id, 1.0});
      return;
    }
    const float minp_thresh =
        static_cast<float>(static_cast<double>(max_l) +
                           static_cast<double>(temperature) * std::log(static_cast<double>(min_p)));
    if (minp_thresh > thresh) thresh = minp_thresh;
  }

  for (uint32_t i = 0u; i < vocab_size; ++i) {
    const float v = logits[i];
    if (std::isfinite(v) && v >= thresh) {
      cands.emplace_back(i, v);
    }
  }
  if (cands.empty()) {
    probs_out.push_back({best_id, 1.0});
    return;
  }

  auto cmp = [](const std::pair<uint32_t, float>& a, const std::pair<uint32_t, float>& b) {
    if (a.second != b.second) return a.second > b.second;
    return a.first < b.first;
  };
  if (top_k > 0u && top_k < cands.size()) {
    std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(top_k), cands.end(),
                      cmp);
    cands.resize(top_k);
  } else {
    std::sort(cands.begin(), cands.end(), cmp);
  }
  finish_filtered_probs(cands, best_id, max_l, temperature, top_p, probs_out);
}

uint32_t sample_from_sparse_u01(const std::vector<SparseProb>& probs, double u01) noexcept {
  if (probs.empty()) return 0u;
  double acc = 0.0;
  uint32_t last_nz = probs[0].token_id;
  for (const auto& sp : probs) {
    if (sp.prob > 0.0) last_nz = sp.token_id;
    acc += sp.prob;
    if (acc >= u01) return sp.token_id;
  }
  return last_nz;
}

uint32_t verify_draft_stochastic_full_logits_philox_into(
    const uint32_t* draft_tokens,
    const xe::gemv::TokenSelectTopKOutput* draft_active_probs,
    uint32_t K,
    const float* target_logits_rows,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint64_t seed64,
    uint32_t pos0,
    std::vector<std::pair<uint32_t, float>>& cands_scratch,
    std::vector<SparseProb>& target_probs_scratch,
    std::vector<SparseProb>& residual_scratch,
    std::vector<uint32_t>& emitted_out,
    bool emit_bonus_at_leaf = true) {
  emitted_out.clear();
  if (!target_logits_rows || vocab_size == 0u) return 0u;

  const uint32_t seed_lo = static_cast<uint32_t>(seed64);
  const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);

  auto compute_draft_sum = [&](uint32_t row_j, uint32_t& out_cnt) noexcept -> double {
    out_cnt = 0u;
    if (draft_active_probs == nullptr) return 0.0;
    out_cnt =
        std::min<uint32_t>(draft_active_probs[row_j].header.count, xe::gemv::kTokenSelectMaxTopK);
    double d_sum = 0.0;
    for (uint32_t i = 0u; i < out_cnt; ++i) {
      const double pv = static_cast<double>(draft_active_probs[row_j].candidates[i].logit);
      if (pv > 0.0 && std::isfinite(pv)) d_sum += pv;
    }
    return d_sum;
  };

  auto lookup_draft_prob = [&](uint32_t row_j, uint32_t d_cnt, double d_sum,
                               uint32_t tid) noexcept -> double {
    if (draft_active_probs == nullptr) {  // point mass at the drafted token
      return (tid == (draft_tokens ? draft_tokens[row_j] : 0u)) ? 1.0 : 0.0;
    }
    if (!(d_sum > 0.0)) return 0.0;
    double acc_p = 0.0;
    for (uint32_t i = 0u; i < d_cnt; ++i) {
      if (draft_active_probs[row_j].candidates[i].id == tid) {
        const double pv = static_cast<double>(draft_active_probs[row_j].candidates[i].logit);
        if (pv > 0.0 && std::isfinite(pv)) acc_p += pv;
      }
    }
    return acc_p / d_sum;
  };

  // v3.5 Exact Adaptive-Depth Block Verification over full-vocab logits (`TV == 0.000`,
  // zero extra allocations via `include/arcjet/block_verify.h`).
  if (K >= 1u && K <= arcjet::kBlockVerifyMaxK &&
      parse_block_verify_env(std::getenv("ARCJET_BLOCK_VERIFY"))) {
    arcjet::BlockVerifySchedule sched{};
    sched.r[0] = 1.0;

    for (uint32_t j = 0u; j < K; ++j) {
      const float* row = target_logits_rows + static_cast<size_t>(j) * vocab_size;
      compute_filtered_probs_full_minp_into(row, vocab_size, temperature, top_p, top_k, min_p,
                                            cands_scratch, target_probs_scratch);
      const uint32_t d = draft_tokens ? draft_tokens[j] : 0u;
      uint32_t d_cnt = 0u;
      const double d_sum = compute_draft_sum(j, d_cnt);
      arcjet::block_verify_observe_position(
          sched, j, d,
          [&](auto&& emit) noexcept {
            for (const auto& sp : target_probs_scratch) emit(sp.token_id, sp.prob);
          },
          [&](uint32_t tid) noexcept { return lookup_draft_prob(j, d_cnt, d_sum, tid); });
    }
    arcjet::block_verify_finalize(sched, K, emit_bonus_at_leaf);
    warn_zero_q_drafts(sched);

    const arcjet::BlockVerifyOutcome outcome = arcjet::block_verify_select_level(
        sched, [&](uint32_t j_pos) noexcept {
          return static_cast<double>(xe::gemv::philox_uniform_01(
              xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + j_pos, 0x100u + j_pos, 0u, 0u)
                  .v[0]));
        });

    const uint32_t tau = outcome.accepted_count;
    for (uint32_t j = 0u; j < tau; ++j) {
      emitted_out.push_back(draft_tokens ? draft_tokens[j] : 0u);
    }

    if (outcome.sample_bonus) {
      const float* bonus_row = target_logits_rows + static_cast<size_t>(K) * vocab_size;
      compute_filtered_probs_full_minp_into(bonus_row, vocab_size, temperature, top_p, top_k,
                                            min_p, cands_scratch, target_probs_scratch);
      const double u_bonus = static_cast<double>(xe::gemv::philox_uniform_01(
          xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + K, 0x300u, 0u, 0u).v[0]));
      emitted_out.push_back(sample_from_sparse_u01(target_probs_scratch, u_bonus));
      return K;
    }
    if (!outcome.sample_residual) {
      return K;
    }

    const float* tau_row = target_logits_rows + static_cast<size_t>(tau) * vocab_size;
    compute_filtered_probs_full_minp_into(tau_row, vocab_size, temperature, top_p, top_k, min_p,
                                          cands_scratch, target_probs_scratch);
    uint32_t d_cnt_tau = 0u;
    const double d_sum_tau = compute_draft_sum(tau, d_cnt_tau);
    residual_scratch.clear();
    const double rsum = arcjet::block_verify_build_residual(
        outcome.residual_scale_r,
        [&](auto&& emit) noexcept {
          for (const auto& sp : target_probs_scratch) emit(sp.token_id, sp.prob);
        },
        [&](uint32_t tid) noexcept { return lookup_draft_prob(tau, d_cnt_tau, d_sum_tau, tid); },
        [&](uint32_t tid, double w) noexcept { residual_scratch.push_back({tid, w}); });
    const double u_res = static_cast<double>(xe::gemv::philox_uniform_01(
        xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + tau, 0x200u + tau, 0u, 0u).v[0]));
    if (rsum > 1e-12) {
      for (auto& rp : residual_scratch) rp.prob /= rsum;
      emitted_out.push_back(sample_from_sparse_u01(residual_scratch, u_res));
    } else {
      emitted_out.push_back(sample_from_sparse_u01(target_probs_scratch, u_res));
    }
    return tau;
  }

  // Fallback (`ARCJET_BLOCK_VERIFY=0` or `K <= 1`): token-by-token Leviathan-Chen.
  uint32_t accepted_count = 0u;
  for (uint32_t j = 0u; j < K; ++j) {
    const float* row = target_logits_rows + static_cast<size_t>(j) * vocab_size;
    compute_filtered_probs_full_minp_into(row, vocab_size, temperature, top_p, top_k, min_p,
                                          cands_scratch, target_probs_scratch);
    const uint32_t d = draft_tokens ? draft_tokens[j] : 0u;

    double pt = 0.0;
    for (const auto& sp : target_probs_scratch) {
      if (sp.token_id == d) {
        pt = sp.prob;
        break;
      }
    }

    uint32_t d_cnt = 0u;
    const double d_sum = compute_draft_sum(j, d_cnt);
    const double pd = lookup_draft_prob(j, d_cnt, d_sum, d);
    const double accept_prob = (pd > 0.0) ? std::min(1.0, pt / pd) : (pt > 0.0 ? 1.0 : 0.0);
    const double u_acc = static_cast<double>(xe::gemv::philox_uniform_01(
        xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + j, 0x100u + j, 0u, 0u).v[0]));

    if (u_acc < accept_prob) {
      emitted_out.push_back(d);
      ++accepted_count;
    } else {
      residual_scratch.clear();
      double rsum = 0.0;
      for (const auto& sp : target_probs_scratch) {
        const double diff = std::max(0.0, sp.prob - lookup_draft_prob(j, d_cnt, d_sum, sp.token_id));
        if (diff > 0.0) {
          residual_scratch.push_back({sp.token_id, diff});
          rsum += diff;
        }
      }
      const double u_res = static_cast<double>(xe::gemv::philox_uniform_01(
          xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + j, 0x200u + j, 0u, 0u).v[0]));
      if (rsum > 1e-12) {
        for (auto& rp : residual_scratch) rp.prob /= rsum;
        emitted_out.push_back(sample_from_sparse_u01(residual_scratch, u_res));
      } else {
        emitted_out.push_back(sample_from_sparse_u01(target_probs_scratch, u_res));
      }
      return accepted_count;
    }
  }

  if (!emit_bonus_at_leaf && K > 0u) {
    return accepted_count;
  }
  const float* bonus_row = target_logits_rows + static_cast<size_t>(K) * vocab_size;
  compute_filtered_probs_full_minp_into(bonus_row, vocab_size, temperature, top_p, top_k, min_p,
                                        cands_scratch, target_probs_scratch);
  const double u_bonus = static_cast<double>(xe::gemv::philox_uniform_01(
      xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + K, 0x300u, 0u, 0u).v[0]));
  emitted_out.push_back(sample_from_sparse_u01(target_probs_scratch, u_bonus));
  return accepted_count;
}

uint32_t verify_dflash2_block_sampled_full_logits_into(
    const Dflash2BlockResult& block,
    const float* target_logits_rows,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint64_t seed64,
    uint32_t pos0,
    std::vector<std::pair<uint32_t, float>>& cands_scratch,
    std::vector<SparseProb>& target_probs_scratch,
    std::vector<SparseProb>& residual_scratch,
    std::vector<uint32_t>& emitted_out) {
  emitted_out.clear();
  const uint32_t K = std::min<uint32_t>(block.count, kDflash2MaxBlockDrafts);
  if (!target_logits_rows || K == 0u || vocab_size == 0u) return 0u;

  xe::gemv::TokenSelectTopKOutput draft_probs[kDflash2MaxBlockDrafts]{};
  dflash2_block_to_draft_topk_probs(block, vocab_size, draft_probs);
  return verify_draft_stochastic_full_logits_philox_into(
      block.tokens, draft_probs, K, target_logits_rows, vocab_size, temperature, top_p, top_k,
      min_p, seed64, pos0, cands_scratch, target_probs_scratch, residual_scratch, emitted_out);
}

}  // namespace

uint32_t verify_draft_stochastic_auto_topk_or_full_into(
    const uint32_t* draft_tokens,
    const xe::gemv::TokenSelectTopKOutput* draft_active_probs,
    uint32_t K,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    const float* target_full_logits_rows,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint64_t seed64,
    uint32_t pos0,
    std::vector<uint32_t>& emitted_out,
    bool* out_used_full_logits,
    bool emit_bonus_at_leaf,
    std::vector<std::pair<uint32_t, float>>* cands_scratch,
    std::vector<SparseProb>* target_probs_scratch,
    std::vector<SparseProb>* residual_scratch) {
  emitted_out.clear();
  const uint32_t num_rows = (emit_bonus_at_leaf || K == 0u) ? (K + 1u) : K;
  bool topk_covers_all = (target_topk_rows != nullptr);
  if (topk_covers_all) {
    for (uint32_t r = 0u; r < num_rows; ++r) {
      if (!target_topk_covers_full_support(target_topk_rows[r], vocab_size, temperature, top_p,
                                           top_k, min_p)) {
        topk_covers_all = false;
        break;
      }
    }
  }
  if (topk_covers_all || target_full_logits_rows == nullptr) {
    if (out_used_full_logits != nullptr) *out_used_full_logits = false;
    if (target_topk_rows == nullptr) return 0u;
    if (emitted_out.capacity() < num_rows) emitted_out.reserve(num_rows);
    return verify_draft_stochastic_sparse_topk_into(
        draft_tokens, draft_active_probs, K, target_topk_rows, temperature, top_p, top_k, seed64,
        pos0, emitted_out, min_p, emit_bonus_at_leaf);
  }

  if (out_used_full_logits != nullptr) *out_used_full_logits = true;
  if (vocab_size == 0u) return 0u;
  if (emitted_out.capacity() < num_rows) emitted_out.reserve(num_rows);

  std::vector<std::pair<uint32_t, float>> local_cands;
  std::vector<SparseProb> local_target_probs;
  std::vector<SparseProb> local_residual;
  auto& cands = (cands_scratch != nullptr) ? *cands_scratch : local_cands;
  auto& tprobs = (target_probs_scratch != nullptr) ? *target_probs_scratch : local_target_probs;
  auto& resid = (residual_scratch != nullptr) ? *residual_scratch : local_residual;
  const uint32_t min_cap = std::min<uint32_t>(vocab_size, 512u);
  if (cands.capacity() < min_cap) cands.reserve(min_cap);
  if (tprobs.capacity() < min_cap) tprobs.reserve(min_cap);
  if (resid.capacity() < min_cap) resid.reserve(min_cap);

  return verify_draft_stochastic_full_logits_philox_into(
      draft_tokens, draft_active_probs, K, target_full_logits_rows, vocab_size, temperature, top_p,
      top_k, min_p, seed64, pos0, cands, tprobs, resid, emitted_out, emit_bonus_at_leaf);
}

VerifyDecision verify_draft_stochastic_auto_topk_or_full(
    const uint32_t* draft_tokens,
    const xe::gemv::TokenSelectTopKOutput* draft_active_probs,
    uint32_t K,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    const float* target_full_logits_rows,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint64_t seed64,
    uint32_t pos0,
    bool* out_used_full_logits,
    bool emit_bonus_at_leaf) {
  VerifyDecision dec{};
  dec.accepted_count = verify_draft_stochastic_auto_topk_or_full_into(
      draft_tokens, draft_active_probs, K, target_topk_rows, target_full_logits_rows, vocab_size,
      temperature, top_p, top_k, min_p, seed64, pos0, dec.emitted_tokens, out_used_full_logits,
      emit_bonus_at_leaf);
  return dec;
}

namespace {

bool extract_draft_z_all_confidence(const xe::gemv::TokenSelectTopKHeader& header,
                                    float* out_max_q,
                                    float* out_drawn_qx) noexcept {
  if (out_max_q != nullptr) *out_max_q = 1.0f;
  if (out_drawn_qx != nullptr) *out_drawn_qx = 1.0f;
  if (header.count == 0u) return false;
  const double z_all =
      static_cast<double>(header.z_all_hi) + static_cast<double>(header.z_all_lo);
  if (!std::isfinite(z_all) || !(z_all >= 1.0)) return false;
  const float pmax = static_cast<float>(std::clamp(1.0 / z_all, 0.0, 1.0));
  if (out_max_q != nullptr) *out_max_q = pmax;
  if (out_drawn_qx != nullptr) *out_drawn_qx = pmax;
  return true;
}

}  // namespace

bool extract_draft_greedy_confidence(const DraftGreedyConfRow& row,
                                     float* out_max_q,
                                     float* out_drawn_qx) noexcept {
  return extract_draft_z_all_confidence(row.header, out_max_q, out_drawn_qx);
}

bool extract_draft_topk_confidence(const xe::gemv::TokenSelectTopKOutput& topk,
                                   uint32_t drawn_token,
                                   bool is_sampled_probs,
                                   float* out_max_q,
                                   float* out_drawn_qx) noexcept {
  if (out_max_q != nullptr) *out_max_q = 1.0f;
  if (out_drawn_qx != nullptr) *out_drawn_qx = 1.0f;

  if (is_sampled_probs) {
    const uint32_t cnt =
        std::min<uint32_t>(topk.header.count, xe::gemv::kTokenSelectMaxTopK);
    if (cnt == 0u) return false;
    double d_sum = 0.0;
    double max_raw = 0.0;
    double drawn_raw = 0.0;
    for (uint32_t i = 0u; i < cnt; ++i) {
      const double pv = static_cast<double>(topk.candidates[i].logit);
      if (pv > 0.0 && std::isfinite(pv)) {
        d_sum += pv;
        if (pv > max_raw) max_raw = pv;
        if (topk.candidates[i].id == drawn_token) drawn_raw += pv;
      }
    }
    if (!(d_sum > 0.0) || !std::isfinite(d_sum)) return false;
    const float max_p = static_cast<float>(std::clamp(max_raw / d_sum, 0.0, 1.0));
    const float drawn_p = static_cast<float>(std::clamp(drawn_raw / d_sum, 0.0, 1.0));
    if (out_max_q != nullptr) *out_max_q = max_p;
    if (out_drawn_qx != nullptr) *out_drawn_qx = drawn_p;
    return true;
  }

  // Greedy full-vocab z_all mode (`token_select_topk(..., top_k=1, compute_z_all=true)`):
  return extract_draft_z_all_confidence(topk.header, out_max_q, out_drawn_qx);
}

size_t format_draft_log_jsonl_line(char* buf,
                                   size_t buf_bytes,
                                   uint32_t pos0,
                                   bool sampled,
                                   uint32_t drafted_k,
                                   uint32_t verified_k,
                                   uint32_t verify_rows,
                                   bool emit_bonus,
                                   uint32_t accepted_len,
                                   uint32_t emitted_len,
                                   const float* draft_pmax,
                                   const float* draft_qx) noexcept {
  if (buf == nullptr || buf_bytes == 0u) return 0u;
  buf[0] = '\0';
  const uint32_t k_clamped = std::min<uint32_t>(drafted_k, kDraftStopMaxDepth);
  size_t off = 0u;

  auto append_fmt = [&](const char* fmt, auto... args) noexcept -> bool {
    if (off >= buf_bytes) return false;
    const int n = std::snprintf(buf + off, buf_bytes - off, fmt, args...);
    if (n < 0) {
      buf[buf_bytes - 1u] = '\0';
      return false;
    }
    const size_t un = static_cast<size_t>(n);
    if (un >= buf_bytes - off) {
      off = buf_bytes - 1u;
      buf[off] = '\0';
      return false;
    }
    off += un;
    return true;
  };

  auto sanitize_f = [](float v) noexcept -> double {
    return std::isfinite(v) ? static_cast<double>(std::clamp(v, 0.0f, 1.0f)) : 0.0;
  };

  if (!append_fmt("{\"pos\":%u,\"sampled\":%u,\"drafted_k\":%u,\"verified_k\":%u,"
                  "\"verify_rows\":%u,\"emit_bonus\":%u,\"accepted_len\":%u,\"emitted_len\":%u,"
                  "\"depth\":[",
                  pos0, sampled ? 1u : 0u, drafted_k, verified_k, verify_rows,
                  emit_bonus ? 1u : 0u, accepted_len, emitted_len)) {
    return off;
  }
  for (uint32_t j = 0u; j < k_clamped; ++j) {
    if (!append_fmt("%s%u", (j > 0u) ? "," : "", j + 1u)) return off;
  }
  if (!append_fmt("%s", "],\"draft_pmax\":[")) return off;
  for (uint32_t j = 0u; j < k_clamped; ++j) {
    const double pv = (draft_pmax != nullptr) ? sanitize_f(draft_pmax[j]) : 0.0;
    if (!append_fmt("%s%.6f", (j > 0u) ? "," : "", pv)) return off;
  }
  if (!append_fmt("%s", "],\"draft_qx\":[")) return off;
  for (uint32_t j = 0u; j < k_clamped; ++j) {
    const double qv =
        (draft_qx != nullptr) ? sanitize_f(draft_qx[j])
                              : ((draft_pmax != nullptr) ? sanitize_f(draft_pmax[j]) : 0.0);
    if (!append_fmt("%s%.6f", (j > 0u) ? "," : "", qv)) return off;
  }
  (void)append_fmt("%s", "]}\n");
  return off;
}

VerifyDecision verify_dflash2_block_sampled_sparse_topk(
    const Dflash2BlockResult& block,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed64,
    uint32_t pos0) {
  VerifyDecision dec{};
  const uint32_t K = std::min<uint32_t>(block.count, kDflash2MaxBlockDrafts);
  dec.emitted_tokens.reserve(K + 1u);
  dec.accepted_count = verify_dflash2_block_sampled_sparse_topk_into(
      block, target_topk_rows, vocab_size, temperature, top_p, top_k, seed64, pos0,
      dec.emitted_tokens);
  return dec;
}

VerifyDecision verify_dflash2_block_sampled_full_logits(
    const Dflash2BlockResult& block,
    const float* target_logits_rows,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint64_t seed64,
    uint32_t pos0) {
  VerifyDecision dec{};
  const uint32_t K = std::min<uint32_t>(block.count, kDflash2MaxBlockDrafts);
  dec.emitted_tokens.reserve(K + 1u);
  std::vector<std::pair<uint32_t, float>> cands;
  std::vector<SparseProb> target_probs;
  std::vector<SparseProb> residual;
  cands.reserve(256u);
  target_probs.reserve(256u);
  residual.reserve(256u);
  dec.accepted_count = verify_dflash2_block_sampled_full_logits_into(
      block, target_logits_rows, vocab_size, temperature, top_p, top_k, min_p, seed64, pos0,
      cands, target_probs, residual, dec.emitted_tokens);
  return dec;
}

// ============================================================================
// v1.8 Wave 4: DFlash2 block drafter runtime integration (tap capture,
// conversation-slot synchronization, prefill ingestion, greedy & lossless
// Leviathan-Chen T=0.7 sampled steps, smart auto regime routing)
// ============================================================================

void Qwen4MtpRunner::free_dflash2_tap_arena() noexcept {
  wait_dflash2_lazy_copy();
  dflash2_lazy_copy_cl_.shutdown();
  if (allocator_ != nullptr && dflash2_tap_arena_ != nullptr) {
    allocator_->free_device_arena(dflash2_tap_arena_);
  }
  dflash2_tap_arena_ = nullptr;
  dflash2_prefill_taps_dev_ = nullptr;
  dflash2_verify_taps_dev_ = nullptr;
  dflash2_taps_h_ = 0u;
}

Result<void> Qwen4MtpRunner::attach_dflash2_provider(DFlash2DraftProvider* provider) {
  if (provider == nullptr || !provider->ready()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "attach_dflash2_provider: provider not initialized");
  }
  if (!provider->wants_taps()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "attach_dflash2_provider: provider does not request taps");
  }
  if (verify_rows_cap_ < kDflash2MaxVerifyRows) {
    return Result<void>::Err(
        ErrorCode::UNSUPPORTED,
        "attach_dflash2_provider: DFlash2 requires verify_rows_cap >= 8 (M <= 8)");
  }
  if (state_ == nullptr || weights_ == nullptr || allocator_ == nullptr) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                             "attach_dflash2_provider: MTP runner not initialized");
  }
  const uint32_t H = weights_->config().hidden_size;
  if (dflash2_taps_h_ != H) free_dflash2_tap_arena();
  if (dflash2_tap_arena_ == nullptr) {
    const uint64_t prefill_bytes =
        static_cast<uint64_t>(kDflash2MaxTaps) * kDflash2MaxTapRows * H * sizeof(float);
    const uint64_t verify_bytes =
        static_cast<uint64_t>(kDflash2MaxTaps) * kDflash2MaxVerifyTapRows * H * sizeof(float);
    const uint64_t prefill_aligned = (prefill_bytes + 255ULL) & ~255ULL;
    const uint64_t total = prefill_aligned + ((verify_bytes + 255ULL) & ~255ULL);
    auto ar = allocator_->alloc_device_arena(total, /*zero_fill=*/false);
    if (!ar.ok()) {
      return Result<void>::Err(ar.error(), ar.message());
    }
    dflash2_tap_arena_ = ar.value();
    auto* base = static_cast<float*>(dflash2_tap_arena_);
    dflash2_prefill_taps_dev_ = base;
    dflash2_verify_taps_dev_ =
        reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(ar.value()) + prefill_aligned);
    dflash2_taps_h_ = H;
  }
  if (dflash2_pos_scratch_.size() < kDflash2MaxTapRows) {
    dflash2_pos_scratch_.resize(kDflash2MaxTapRows);
  }
  // Pre-reserve full-logits sampled fallback scratch once (zero steady-state heap allocs).
  if (dflash2_cands_scratch_.capacity() < 4096u) dflash2_cands_scratch_.reserve(4096u);
  if (dflash2_target_probs_scratch_.capacity() < 4096u) dflash2_target_probs_scratch_.reserve(4096u);
  if (dflash2_residual_scratch_.capacity() < 4096u) dflash2_residual_scratch_.reserve(4096u);
  dflash2_provider_ = provider;
  dflash2_gpu_drafter_ = dynamic_cast<Dflash2GpuDrafter*>(provider);
  dflash2_attached_ = true;
  dflash2_active_slot_ = 0u;
  (void)provider->select_slot(0u);
  dflash2_phase_policy_.reset();
  dflash2_cur_phase_ = v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse;
  dflash2_last_arm_was_dflash2_ = false;
  dflash2_saw_think_close_ = false;
  dflash2_accept_ema_ = 0.0;
  dflash2_accept_samples_ = 0u;
  dflash2_verify_ema_ms_ = 0.0;
  dflash2_draft_ema_ms_ = 0.0;
  // Any graph recorded before tap buffers existed lacks verify tap copies: re-record cleanly.
  invalidate_graphs();
  return Result<void>::Ok();
}

void Qwen4MtpRunner::set_dflash2_provider(DFlash2DraftProvider* provider) noexcept {
  wait_dflash2_lazy_copy();
  dflash2_provider_ = provider;
  dflash2_gpu_drafter_ = dynamic_cast<Dflash2GpuDrafter*>(provider);
}

void Qwen4MtpRunner::wait_dflash2_lazy_copy() noexcept {
  if (!dflash2_lazy_copy_in_flight_) return;
  (void)dflash2_lazy_copy_cl_.wait_complete();
  dflash2_lazy_copy_in_flight_ = false;
}

void Qwen4MtpRunner::detach_dflash2_provider() noexcept {
  wait_dflash2_lazy_copy();
  dflash2_lazy_copy_cl_.shutdown();
  dflash2_provider_ = nullptr;
  dflash2_gpu_drafter_ = nullptr;
  dflash2_attached_ = false;
  free_dflash2_tap_arena();
  if (ready_) invalidate_graphs();
}

void Qwen4MtpRunner::dflash2_select_slot(uint32_t slot) noexcept {
  if (dflash2_provider_ == nullptr) return;
  wait_dflash2_lazy_copy();
  const uint32_t clamped =
      (slot < kDflash2MaxConversationSlots) ? slot : (kDflash2MaxConversationSlots - 1u);
  if (dflash2_provider_->select_slot(clamped).ok()) dflash2_active_slot_ = clamped;
}

void Qwen4MtpRunner::dflash2_reset_slot(uint32_t slot) noexcept {
  if (dflash2_provider_ == nullptr) return;
  wait_dflash2_lazy_copy();
  const uint32_t clamped =
      (slot < kDflash2MaxConversationSlots) ? slot : (kDflash2MaxConversationSlots - 1u);
  (void)dflash2_provider_->reset_slot(clamped);
}

void Qwen4MtpRunner::dflash2_rollback_slot(uint32_t slot, uint32_t drop_rows) noexcept {
  if (dflash2_provider_ == nullptr || drop_rows == 0u) return;
  wait_dflash2_lazy_copy();
  const uint32_t clamped =
      (slot < kDflash2MaxConversationSlots) ? slot : (kDflash2MaxConversationSlots - 1u);
  const uint64_t live_avail =
      static_cast<uint64_t>(dflash2_provider_->slot_ring_rows(clamped)) +
      static_cast<uint64_t>(dflash2_lazy_pending_rows(clamped)) +
      static_cast<uint64_t>(dflash2_lazy_dropped_rows(clamped));
  const uint32_t live =
      (live_avail < static_cast<uint64_t>(drop_rows)) ? static_cast<uint32_t>(live_avail) : drop_rows;
  if (live == 0u) return;
  if (dflash2_provider_->select_slot(clamped).ok()) {
    (void)dflash2_provider_->rollback_active(live);
    (void)dflash2_provider_->select_slot(dflash2_active_slot_);
  }
}

uint32_t Qwen4MtpRunner::dflash2_slot_context_len(uint32_t slot) const noexcept {
  if (dflash2_provider_ == nullptr) return 0u;
  const uint32_t clamped =
      (slot < kDflash2MaxConversationSlots) ? slot : (kDflash2MaxConversationSlots - 1u);
  return dflash2_provider_->slot_context_len(clamped);
}

uint32_t Qwen4MtpRunner::dflash2_slot_ring_rows(uint32_t slot) const noexcept {
  if (dflash2_provider_ == nullptr) return 0u;
  const uint32_t clamped =
      (slot < kDflash2MaxConversationSlots) ? slot : (kDflash2MaxConversationSlots - 1u);
  return dflash2_provider_->slot_ring_rows(clamped);
}

float* Qwen4MtpRunner::dflash2_prefill_tap_slot(uint32_t slot) const noexcept {
  if (dflash2_prefill_taps_dev_ == nullptr || dflash2_taps_h_ == 0u ||
      slot >= kDflash2MaxTaps) {
    return nullptr;
  }
  return dflash2_prefill_taps_dev_ +
         static_cast<size_t>(slot) * kDflash2MaxTapRows * dflash2_taps_h_;
}

void Qwen4MtpRunner::dflash2_begin_prefill(uint32_t slot) noexcept {
  if (dflash2_provider_ == nullptr) return;
  dflash2_select_slot(slot);
  dflash2_reset_slot(dflash2_active_slot_);
}

Result<void> Qwen4MtpRunner::dflash2_finish_prefill(uint32_t capture_start,
                                                    uint32_t capture_rows) {
  if (!dflash2_attached_ || dflash2_provider_ == nullptr || !dflash2_provider_->ready()) {
    return Result<void>::Ok();
  }
  if (capture_rows == 0u) return Result<void>::Ok();
  if (capture_rows > kDflash2MaxTapRows) {
    const uint32_t skip = capture_rows - kDflash2MaxTapRows;
    capture_start += skip;
    capture_rows = kDflash2MaxTapRows;
  }
  const float* taps[kDflash2MaxTaps] = {};
  for (uint32_t s = 0u; s < kDflash2MaxTaps; ++s) {
    taps[s] = dflash2_prefill_tap_slot(s);
    if (taps[s] == nullptr) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                               "dflash2_finish_prefill: tap capture buffer unavailable");
    }
  }
  if (dflash2_pos_scratch_.size() < capture_rows) dflash2_pos_scratch_.resize(capture_rows);
  for (uint32_t i = 0u; i < capture_rows; ++i) {
    dflash2_pos_scratch_[i] = capture_start + i;
  }
  wait_dflash2_lazy_copy();
  auto r = dflash2_provider_->append_context_taps(taps, capture_rows,
                                                  dflash2_pos_scratch_.data());
  if (r.ok()) {
    stats_.dflash2_tap_rows = dflash2_provider_->slot_context_len(dflash2_active_slot_);
  }
  return r;
}

v19::Dflash2PhasePolicy::StreamPhase classify_dflash2_stream_phase(
    uint32_t cur_token,
    const uint32_t* history,
    size_t history_len,
    bool prompt_is_code_or_tool) noexcept {
  constexpr uint32_t kTokToolCallOpen = 248058u;
  constexpr uint32_t kTokToolCallClose = 248059u;
  constexpr uint32_t kTokThinkOpen = 248068u;
  constexpr uint32_t kTokThinkClose = 248069u;
  if (cur_token == kTokThinkOpen) {
    return v19::Dflash2PhasePolicy::StreamPhase::Think;
  }
  if (cur_token == kTokToolCallOpen) {
    return v19::Dflash2PhasePolicy::StreamPhase::CodeOrTool;
  }
  if (cur_token == kTokThinkClose) {
    return prompt_is_code_or_tool ? v19::Dflash2PhasePolicy::StreamPhase::CodeOrTool
                                  : v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse;
  }
  if (cur_token == kTokToolCallClose) {
    return prompt_is_code_or_tool ? v19::Dflash2PhasePolicy::StreamPhase::CodeOrTool
                                  : v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse;
  }
  const CopyPhase phase = infer_copy_phase(/*constraint_active=*/false, history, history_len);
  if (phase == CopyPhase::kThink) {
    return v19::Dflash2PhasePolicy::StreamPhase::Think;
  }
  if (phase == CopyPhase::kCodeOrTool || prompt_is_code_or_tool) {
    return v19::Dflash2PhasePolicy::StreamPhase::CodeOrTool;
  }
  return v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse;
}

bool classify_prompt_is_code_or_tool(
    const uint32_t* tokens,
    size_t count,
    const std::vector<std::string>* id_to_piece) noexcept {
  if (tokens == nullptr || count == 0u) return false;
  constexpr uint32_t kTokToolCallOpen = 248058u;
  constexpr uint32_t kTokToolCallClose = 248059u;
  constexpr uint32_t kTokToolRespOpen = 248066u;
  constexpr uint32_t kTokToolRespClose = 248067u;

  const size_t pt_size = (id_to_piece != nullptr) ? id_to_piece->size() : 0u;
  uint32_t backtick_run = 0u;
  uint32_t brace_or_semi = 0u;
  uint32_t syntax_hits = 0u;

  for (size_t i = 0u; i < count; ++i) {
    const uint32_t tid = tokens[i];
    if (vision::is_forbidden_draft_id(tid)) {
      backtick_run = 0u;
      continue;
    }
    if (tid == kTokToolCallOpen || tid == kTokToolCallClose ||
        tid == kTokToolRespOpen || tid == kTokToolRespClose) {
      return true;
    }
    if (pt_size == 0u || tid >= pt_size) continue;

    const std::string& p = (*id_to_piece)[tid];
    if (p.empty()) continue;

    if (p.find("```") != std::string::npos ||
        p.find("<tools>") != std::string::npos ||
        p.find("</tools>") != std::string::npos ||
        p.find("<tool_call>") != std::string::npos ||
        p.find("<tool_response>") != std::string::npos ||
        p.find("<function=") != std::string::npos ||
        p.find("diff --git") != std::string::npos ||
        p.find("#include") != std::string::npos ||
        p.find("constexpr") != std::string::npos ||
        p.find("nullptr") != std::string::npos) {
      return true;
    }

    for (unsigned char uc : p) {
      const char ch = static_cast<char>(uc);
      if (ch == '`') {
        if (++backtick_run >= 3u) return true;
      } else {
        backtick_run = 0u;
      }
      if (ch == '{' || ch == '}' || ch == ';') {
        ++brace_or_semi;
        ++syntax_hits;
      } else if (ch == '[' || ch == ']' || ch == '=' || ch == '(' || ch == ')') {
        ++syntax_hits;
      }
    }
    if (p.find("->") != std::string::npos || p.find("::") != std::string::npos ||
        p.find("==") != std::string::npos || p.find("!=") != std::string::npos ||
        p.find("@@ ") != std::string::npos) {
      syntax_hits += 2u;
    }
    if (brace_or_semi >= 3u && syntax_hits >= 6u) {
      return true;
    }
  }
  return false;
}

uint32_t Qwen4MtpRunner::dflash2_lazy_pending_rows(uint32_t slot) const noexcept {
  if (dflash2_provider_ == nullptr) return 0u;
  if (dflash2_gpu_drafter_ != nullptr) {
    return dflash2_gpu_drafter_->pending_tap_rows(slot);
  }
  return dflash2_provider_->lazy_pending_tap_rows(slot);
}

uint32_t Qwen4MtpRunner::dflash2_lazy_dropped_rows(uint32_t slot) const noexcept {
  if (dflash2_provider_ == nullptr) return 0u;
  if (dflash2_gpu_drafter_ != nullptr) {
    return dflash2_gpu_drafter_->dropped_lazy_tap_rows(slot);
  }
  return dflash2_provider_->lazy_dropped_tap_rows(slot);
}

uint64_t Qwen4MtpRunner::dflash2_lazy_flush_count() const noexcept {
  if (dflash2_provider_ == nullptr) return 0ULL;
  if (dflash2_gpu_drafter_ != nullptr) {
    return dflash2_gpu_drafter_->total_lazy_flushes();
  }
  return dflash2_provider_->lazy_tap_flush_count();
}

bool Qwen4MtpRunner::dflash2_should_buffer_taps_lazy() const noexcept {
  if (draft_provider_kind_ != DraftProviderKind::kAuto) return false;
  return (dflash2_cur_phase_ == v19::Dflash2PhasePolicy::StreamPhase::Think) ||
         !dflash2_last_arm_was_dflash2_;
}

Result<void> Qwen4MtpRunner::dflash2_route_committed_taps(
    const float* const taps[kDflash2MaxTaps],
    uint32_t rows,
    const uint32_t* positions) {
  if (dflash2_provider_ == nullptr || !dflash2_provider_->ready() || rows == 0u) {
    return Result<void>::Ok();
  }
  if (dflash2_should_buffer_taps_lazy()) {
    if (dflash2_gpu_drafter_ != nullptr) {
#ifdef ARCJET_ENABLE_GPU
      if (ctx_ != nullptr && ctx_->is_initialized() && modules_ != nullptr) {
        wait_dflash2_lazy_copy();
        if (!dflash2_lazy_copy_cl_.is_initialized()) {
          auto ir = dflash2_lazy_copy_cl_.init(ctx_, /*request_mutable=*/false);
          if (!ir.ok()) {
            return dflash2_gpu_drafter_->buffer_context_taps_lazy(taps, rows, positions);
          }
        }
        auto rr = dflash2_lazy_copy_cl_.reset();
        if (!rr.ok()) return rr;
        xe::XeExecContext lazy_exec{};
        lazy_exec.ctx = ctx_;
        lazy_exec.modules = modules_;
        lazy_exec.cmd_list = dflash2_lazy_copy_cl_.raw_cmd_list();
        lazy_exec.auto_barrier = false;
        rr = dflash2_gpu_drafter_->buffer_context_taps_lazy(taps, rows, positions, &lazy_exec);
        if (rr.ok()) {
          rr = dflash2_lazy_copy_cl_.close();
          if (!rr.ok()) return rr;
          rr = dflash2_lazy_copy_cl_.execute_async();
          if (!rr.ok()) return rr;
          dflash2_lazy_copy_in_flight_ = true;
          return Result<void>::Ok();
        }
        // Host-emulation drafter attached under a GPU build: fall through to direct call.
        if (rr.error() != ErrorCode::INVALID_ARGUMENT) return rr;
      }
#endif
      return dflash2_gpu_drafter_->buffer_context_taps_lazy(taps, rows, positions);
    }
    return dflash2_provider_->append_context_taps_lazy(taps, rows, positions);
  }
  wait_dflash2_lazy_copy();
  return dflash2_provider_->append_context_taps(taps, rows, positions);
}

bool Qwen4MtpRunner::dflash2_select_step_regime(
    bool dflash2_available,
    v19::Dflash2PhasePolicy::StreamPhase phase,
    bool cold_plain_chat) noexcept {
  dflash2_cur_phase_ = phase;
  if (draft_provider_kind_ == DraftProviderKind::kMtp) {
    dflash2_last_arm_was_dflash2_ = false;
    return false;
  }
  if (draft_provider_kind_ == DraftProviderKind::kDflash2) {
    dflash2_last_arm_was_dflash2_ = dflash2_available;
    return dflash2_available;
  }
  const v19::Dflash2PhasePolicy::Regime reg =
      (phase == v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse && cold_plain_chat)
          ? dflash2_phase_policy_.select_regime(dflash2_available, /*in_think=*/false,
                                                /*structured_or_post_think=*/false)
          : dflash2_phase_policy_.select_regime(dflash2_available, phase);
  dflash2_last_arm_was_dflash2_ = (reg == v19::Dflash2PhasePolicy::Regime::Dflash2);
  return dflash2_last_arm_was_dflash2_;
}

uint32_t Qwen4MtpRunner::apply_dflash2_confidence_truncation(Dflash2BlockResult& block,
                                                             bool sampled) noexcept {
  if (block.count == 0u) return 0u;
  uint32_t k_eff = block.count;
  if (block.has_top1_probs) {
    if (sampled) {
      // v3.0 TV == 0.0 fix: in sampled mode `dflash2_selector_walk_f32` conditions `probs[j]`
      // on `tokens[j-1]` and `verify_ms` has a non-convex jump at M=4->5->6; strictly causal
      // pre-sample rate stopping guarantees exact TV == 0.0 for every Markov walk and cost table!
      const auto& pcfg = dflash2_phase_policy_.config();
      const uint32_t trunc_k = choose_causal_rate_truncated_k(
          block.top1_probs, block.count, pcfg.draft_ms, pcfg.verify_ms.data(),
          static_cast<uint32_t>(pcfg.verify_ms.size()), pcfg.confidence_scale);
      if (trunc_k >= 1u && trunc_k < block.count) {
        k_eff = trunc_k;
        block.count = k_eff;
        ++dflash2_sampled_truncations_;
      }
    } else {
      const uint32_t trunc_k =
          dflash2_phase_policy_.choose_truncated_k(block.top1_probs, block.count);
      if (trunc_k >= 1u && trunc_k < block.count) {
        k_eff = trunc_k;
        block.count = k_eff;
      }
    }
    stats_.dflash2_truncations = dflash2_phase_policy_.truncations() + dflash2_sampled_truncations_;
  }
  return k_eff;
}

void Qwen4MtpRunner::set_draft_stop_config(const DraftStopConfig& cfg) noexcept {
  const bool prev_want = draft_stop_cfg_.enabled || (draft_log_fp_ != nullptr);
  draft_stop_cfg_ = cfg;
  const bool next_want = draft_stop_cfg_.enabled || (draft_log_fp_ != nullptr);
  if (prev_want != next_want) {
    invalidate_graphs();
  }
}

bool Qwen4MtpRunner::open_draft_log(const char* path) noexcept {
  const bool prev_want = draft_stop_cfg_.enabled || (draft_log_fp_ != nullptr);
  if (draft_log_fp_ != nullptr) {
    std::fflush(draft_log_fp_);
    std::fclose(draft_log_fp_);
    draft_log_fp_ = nullptr;
  }
  if (path != nullptr && path[0] != '\0') {
    draft_log_fp_ = std::fopen(path, "a");
    if (draft_log_fp_ != nullptr) {
      (void)std::setvbuf(draft_log_fp_, nullptr, _IOLBF, BUFSIZ);
    }
  }
  const bool next_want = draft_stop_cfg_.enabled || (draft_log_fp_ != nullptr);
  if (prev_want != next_want) {
    invalidate_graphs();
  }
  return draft_log_fp_ != nullptr;
}

void Qwen4MtpRunner::close_draft_log() noexcept {
  const bool prev_want = draft_stop_cfg_.enabled || (draft_log_fp_ != nullptr);
  if (draft_log_fp_ != nullptr) {
    std::fflush(draft_log_fp_);
    std::fclose(draft_log_fp_);
    draft_log_fp_ = nullptr;
  }
  const bool next_want = draft_stop_cfg_.enabled || (draft_log_fp_ != nullptr);
  if (prev_want != next_want) {
    invalidate_graphs();
  }
}

void Qwen4MtpRunner::record_draft_log_step(uint32_t pos0,
                                           bool sampled,
                                           uint32_t drafted_k,
                                           uint32_t verified_k,
                                           uint32_t verify_rows,
                                           bool emit_bonus,
                                           uint32_t accepted_len,
                                           uint32_t emitted_len,
                                           const float* draft_pmax,
                                           const float* draft_qx) noexcept {
  if (draft_log_fp_ == nullptr) return;
  char line[512];
  const size_t n = format_draft_log_jsonl_line(line, sizeof(line), pos0, sampled, drafted_k,
                                               verified_k, verify_rows, emit_bonus, accepted_len,
                                               emitted_len, draft_pmax, draft_qx);
  if (n > 0u) {
    (void)std::fwrite(line, 1u, n, draft_log_fp_);
  }
}

namespace {
constexpr uint32_t kQwenThinkCloseToken = 248069u;
}  // namespace

v19::Dflash2PhasePolicy::StreamPhase Qwen4MtpRunner::dflash2_current_phase(
    uint32_t cur_token,
    bool* out_cold_plain_chat) const noexcept {
  const uint32_t* hist_ptr = nullptr;
  size_t hist_len = 0u;
  if (state_ != nullptr) {
    const auto& hist = state_->token_history();
    hist_ptr = hist.data();
    hist_len = hist.size();
  }
  const auto phase = classify_dflash2_stream_phase(cur_token, hist_ptr, hist_len,
                                                   last_prompt_is_code_or_tool_);
  bool saw_close = dflash2_saw_think_close_ || (cur_token == kQwenThinkCloseToken);
  if (!saw_close && hist_ptr != nullptr && hist_len > 0u) {
    const size_t scan_lo = (hist_len > 512u) ? (hist_len - 512u) : 0u;
    for (size_t i = hist_len; i-- > scan_lo;) {
      if (hist_ptr[i] == kQwenThinkCloseToken) {
        saw_close = true;
        break;
      }
    }
  }
  if (out_cold_plain_chat != nullptr) {
    *out_cold_plain_chat = (phase == v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse) &&
                           !saw_close && !last_prompt_is_code_or_tool_;
  }
  return phase;
}

bool Qwen4MtpRunner::dflash2_route_step(uint32_t cur_token,
                                        const TokenConstraint* constraint,
                                        bool dflash2_ready) noexcept {
  if (cur_token == kQwenThinkCloseToken) dflash2_saw_think_close_ = true;
  if (draft_provider_kind_ == DraftProviderKind::kMtp) return false;
  if (!dflash2_constraint_permits(constraint)) return false;
  bool cold_plain_chat = false;
  const auto stream_phase = dflash2_current_phase(cur_token, &cold_plain_chat);
  return dflash2_select_step_regime(dflash2_ready, stream_phase, cold_plain_chat);
}

Result<void> Qwen4MtpRunner::dflash2_append_committed_taps(uint32_t pos0, uint32_t rows) {
  if (!dflash2_attached_ || dflash2_provider_ == nullptr || !dflash2_provider_->ready()) {
    return Result<void>::Ok();
  }
  if (rows == 0u) return Result<void>::Ok();
  if (dflash2_verify_taps_dev_ == nullptr || dflash2_taps_h_ == 0u) {
    std::fprintf(stderr,
                 "[arcjet-dflash2] WARNING: verify tap buffer missing; disabling DFlash2 drafts\n");
    dflash2_attached_ = false;
    invalidate_graphs();
    return Result<void>::Ok();
  }
  if (rows > kDflash2MaxVerifyTapRows) rows = kDflash2MaxVerifyTapRows;
  const float* taps[kDflash2MaxTaps] = {};
  for (uint32_t s = 0u; s < kDflash2MaxTaps; ++s) {
    taps[s] = dflash2_verify_taps_dev_ +
              static_cast<size_t>(s) * kDflash2MaxVerifyTapRows * dflash2_taps_h_;
  }
  if (dflash2_pos_scratch_.size() < rows) dflash2_pos_scratch_.resize(rows);
  for (uint32_t i = 0u; i < rows; ++i) dflash2_pos_scratch_[i] = pos0 + i;
  auto r = dflash2_route_committed_taps(taps, rows, dflash2_pos_scratch_.data());
  if (!r.ok()) {
    // Draft context is an optimization only: never fail a generation for a ring append error.
    std::fprintf(stderr,
                 "[arcjet-dflash2] WARNING: draft KV ring append failed (%s); disabling DFlash2\n",
                 r.message().c_str());
    dflash2_attached_ = false;
    invalidate_graphs();
    return Result<void>::Ok();
  }
  stats_.dflash2_tap_rows = dflash2_provider_->slot_context_len(dflash2_active_slot_);
  stats_.dflash2_lazy_flushes = dflash2_lazy_flush_count();
  return Result<void>::Ok();
}

uint32_t Qwen4MtpRunner::dflash2_active_k(uint32_t max_rem) noexcept {
  if (max_rem <= 1u) return 0u;
  uint32_t cap = kDflash2MaxBlockDrafts;
  if (max_rem - 1u < cap) cap = max_rem - 1u;
  if (cap == 0u) return 0u;
  if (dflash2_draft_k_ > 0u) {
    return (dflash2_draft_k_ < cap) ? dflash2_draft_k_ : cap;
  }
  // v1.8 cost model with 2LVL=cpu head (~2.7 ms) + single-pass M<=8 SIMT verify.
  const double p = (dflash2_accept_samples_ > 0u) ? dflash2_accept_ema_ : 0.72;
  const double draft_ms = (dflash2_draft_ema_ms_ > 0.0) ? dflash2_draft_ema_ms_ : 7.5;
  const double verify_fixed_ms = 34.0;
  const double verify_row_ms = 7.5;
  uint32_t k = dflash2_choose_k(p, draft_ms, verify_fixed_ms, verify_row_ms, max_rem, cap);
  if (draft_provider_kind_ == DraftProviderKind::kAuto && p >= 0.55 && cap >= 5u && k < 5u) {
    k = 5u;
  }
  return k;
}

Result<bool> Qwen4MtpRunner::try_dflash2_step_greedy(uint32_t cur_token,
                                                     uint32_t pos0,
                                                     uint32_t max_rem,
                                                     TokenConstraint* constraint,
                                                     std::vector<uint32_t>& emitted_out) {
  if (!dflash2_attached_ || dflash2_provider_ == nullptr || !dflash2_provider_->ready()) {
    return Result<bool>::Ok(false);
  }
  if (!dflash2_constraint_permits(constraint)) return Result<bool>::Ok(false);
  const uint32_t K = dflash2_active_k(max_rem);
  if (K == 0u) return Result<bool>::Ok(false);
  const uint32_t V = weights_->config().vocab_size;
  const double record_ms_before = stats_.verify_record_ms + stats_.draft_record_ms;
  const auto t_d0 = std::chrono::steady_clock::now();
  Dflash2BlockRequest req{};
  req.tap_count = kDflash2MaxTaps;
  req.tap_rows = 0u;
  req.anchor_token = cur_token;
  req.anchor_position = pos0;
  req.max_drafts = K;
  req.greedy = true;
  Dflash2BlockResult block{};
  wait_dflash2_lazy_copy();
  const uint32_t got = try_dflash2_propose_v2(dflash2_provider_, req, block, V);
  stats_.dflash2_lazy_flushes = dflash2_lazy_flush_count();
  if (got == 0u) {
    dflash2_phase_policy_.observe_dflash2_outcome(0u);
    return Result<bool>::Ok(false);
  }
  const uint32_t k_eff = apply_dflash2_confidence_truncation(block, /*sampled=*/false);
  const auto t_d1 = std::chrono::steady_clock::now();
  uint32_t batch_tokens[kDflash2MaxVerifyRows] = {};
  batch_tokens[0] = cur_token;
  for (uint32_t j = 0u; j < k_eff; ++j) batch_tokens[1u + j] = block.tokens[j];
  uint32_t target_argmax[kDflash2MaxVerifyRows] = {};
  const uint32_t M = k_eff + 1u;
  auto r = run_verify_batch(batch_tokens, M, VerifyReadoutMode::kGreedyArgmax, target_argmax);
  const auto t_v1 = std::chrono::steady_clock::now();
  if (!r.ok()) return Result<bool>::Err(r.error(), r.message());
  const uint32_t accepted_count =
      constraint ? verify_draft_greedy_constrained(
                       block.tokens, k_eff, target_argmax, V, *constraint,
                       [this](uint32_t row) { return fetch_verify_row(row); }, emitted_out,
                       &stats_.grammar_redraws)
                 : verify_draft_greedy_into(block.tokens, k_eff, target_argmax, emitted_out);
  r = commit_and_rollback(pos0, M, accepted_count, /*skipped_mtp_draft=*/true);
  const auto t_r1 = std::chrono::steady_clock::now();
  if (!r.ok()) return Result<bool>::Err(r.error(), r.message());
  auto tr = dflash2_append_committed_taps(pos0, accepted_count + 1u);
  if (!tr.ok()) return Result<bool>::Err(tr.error(), tr.message());

  if (cfg_.prompt_lookup) {
    lookup_proposer_.sync_to_history(state_->token_history().data(),
                                     state_->token_history().size());
    lookup_proposer_.tick_fallback_step();
  }
  ngram_cascade_.tick_non_ngram_step();

  const double draft_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
  const double verify_ms = std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
  const double rollback_ms = std::chrono::duration<double, std::milli>(t_r1 - t_v1).count();
  const double record_ms = (stats_.verify_record_ms + stats_.draft_record_ms) - record_ms_before;
  const double steady_step_ms = std::max(0.01, draft_ms + verify_ms + rollback_ms - record_ms);

  stats_.total_steps++;
  stats_.total_drafted += k_eff;
  stats_.total_accepted += accepted_count;
  stats_.total_emitted += emitted_out.size();
  stats_.dflash2_steps++;
  stats_.dflash2_drafted += k_eff;
  stats_.dflash2_accepted += accepted_count;
  stats_.dflash2_emitted += emitted_out.size();
  stats_.dflash2_draft_ms += draft_ms;
  stats_.dflash2_verify_ms += verify_ms;
  stats_.dflash2_rollback_ms += rollback_ms;
  stats_.draft_ms += draft_ms;
  stats_.verify_ms += verify_ms;
  stats_.rollback_ms += rollback_ms;
  stats_.current_k = k_eff;
  stats_.lookup_index_bytes = lookup_proposer_.memory_bytes();
  if (copy_block_active_) {
    copy_policy_.observe_narrow(static_cast<uint32_t>(emitted_out.size()), steady_step_ms);
  }
  const double acc_rate = (k_eff > 0u) ? (static_cast<double>(accepted_count) / k_eff) : 0.0;
  if (dflash2_accept_samples_ == 0u) {
    dflash2_accept_ema_ = acc_rate;
    dflash2_draft_ema_ms_ = draft_ms;
    dflash2_verify_ema_ms_ = std::max(0.01, verify_ms - record_ms);
  } else {
    dflash2_accept_ema_ = 0.25 * acc_rate + 0.75 * dflash2_accept_ema_;
    dflash2_draft_ema_ms_ = 0.25 * draft_ms + 0.75 * dflash2_draft_ema_ms_;
    dflash2_verify_ema_ms_ =
        0.25 * std::max(0.01, verify_ms - record_ms) + 0.75 * dflash2_verify_ema_ms_;
  }
  ++dflash2_accept_samples_;
  dflash2_phase_policy_.observe_dflash2_outcome(static_cast<uint32_t>(emitted_out.size()));
  if (draft_provider_kind_ == DraftProviderKind::kAuto) stats_.auto_dflash2_steps++;
  stats_.auto_draft_regime =
      (draft_provider_kind_ == DraftProviderKind::kDflash2 || dflash2_last_arm_was_dflash2_)
          ? 1u
          : 0u;
  return Result<bool>::Ok(true);
}

Result<bool> Qwen4MtpRunner::try_dflash2_step_sample(uint32_t cur_token,
                                                     uint32_t pos0,
                                                     uint32_t max_rem,
                                                     const GenerationRequest& req,
                                                     uint64_t seed64,
                                                     std::vector<uint32_t>& emitted_out) {
  if (!dflash2_attached_ || dflash2_provider_ == nullptr || !dflash2_provider_->ready()) {
    return Result<bool>::Ok(false);
  }
  if (!dflash2_constraint_permits(req.constraint)) return Result<bool>::Ok(false);
  uint32_t K = dflash2_active_k(max_rem);
  if (K == 0u) return Result<bool>::Ok(false);

  const uint32_t V = weights_->config().vocab_size;
  const xe::gemv::TwoLevelHeadBackend tl_b = xe::gemv::resolve_two_level_backend(
      weights_->two_level_lm_head_backend(),
      weights_->has_two_level_lm_head_cpu() && verify_mixed_host_ != nullptr,
      weights_->has_two_level_lm_head_gpu() && two_level_scratch_.device_buf != nullptr &&
          two_level_cand_ids_dev_ != nullptr && two_level_cand_logits_dev_ != nullptr);
  const bool tl_active = (tl_b == xe::gemv::TwoLevelHeadBackend::CpuTmac ||
                          tl_b == xe::gemv::TwoLevelHeadBackend::GpuXe);
  const bool legacy_screen =
      (weights_->has_proxy3_lm_head() && proxy3_scratch_.device_buf != nullptr &&
       proxy3_cand_ids_dev_ != nullptr && proxy3_cand_logits_dev_ != nullptr) ||
      (weights_->has_hi6_lm_head() && hi6_scratch_.device_buf != nullptr);
  const uint32_t sparse_topk_cap =
      tl_active ? xe::gemv::kTwoLevelDefaultK2Sampled
                : (legacy_screen ? (xe::gemv::kScreenedMaxTopK - 1u)
                                 : xe::gemv::kTokenSelectMaxTopK);
  const bool use_sparse_topk =
      (req.min_p <= 0.0f && req.top_k > 0u && req.top_k <= sparse_topk_cap &&
       verify_topk_host_ != nullptr && (K + 1u) <= verify_topk_cap_);
  if (!use_sparse_topk) {
    if (verify_logits_host_ == nullptr) return Result<bool>::Ok(false);
    // Exact full-vocab Leviathan-Chen path (`top_k == 0`, `top_k > cap`, or `min_p > 0`):
    // verify_logits_host_ holds `kMaxVerifyM` (5) rows, so cap K <= 4 while keeping TV == 0.0!
    K = std::min<uint32_t>(K, kMaxVerifyM - 1u);
    if (K == 0u) return Result<bool>::Ok(false);
  }

  const double record_ms_before = stats_.verify_record_ms + stats_.draft_record_ms;
  const auto t_d0 = std::chrono::steady_clock::now();
  Dflash2BlockRequest breq{};
  breq.tap_count = kDflash2MaxTaps;
  breq.tap_rows = 0u;
  breq.anchor_token = cur_token;
  breq.anchor_position = pos0;
  breq.max_drafts = K;
  breq.greedy = false;
  breq.temperature = req.temperature;
  // Derive a non-zero deterministic seed from the request seed (independent of Philox subseq).
  breq.sample_seed =
      static_cast<uint32_t>(seed64 ^ (seed64 >> 32u) ^ 0xD2F1A542u) | 1u;
  Dflash2BlockResult block{};
  wait_dflash2_lazy_copy();
  const uint32_t got = try_dflash2_propose_v2(dflash2_provider_, breq, block, V);
  stats_.dflash2_lazy_flushes = dflash2_lazy_flush_count();
  if (got == 0u) {
    dflash2_phase_policy_.observe_dflash2_outcome(0u);
    return Result<bool>::Ok(false);
  }
  const uint32_t k_eff = apply_dflash2_confidence_truncation(block, /*sampled=*/true);
  const auto t_d1 = std::chrono::steady_clock::now();
  uint32_t batch_tokens[kDflash2MaxVerifyRows] = {};
  batch_tokens[0] = cur_token;
  for (uint32_t j = 0u; j < k_eff; ++j) batch_tokens[1u + j] = block.tokens[j];
  const uint32_t M = k_eff + 1u;

  uint32_t accepted_count = 0u;
  std::chrono::steady_clock::time_point t_v1{};
  if (use_sparse_topk) {
    auto r = run_verify_batch(batch_tokens, M, VerifyReadoutMode::kSparseTopK, nullptr,
                              req.temperature, req.top_k, req.top_p, seed64, req.min_p);
    t_v1 = std::chrono::steady_clock::now();
    if (!r.ok()) return Result<bool>::Err(r.error(), r.message());
    accepted_count = verify_dflash2_block_sampled_sparse_topk_into(
        block, verify_topk_host_, V, req.temperature, req.top_p, req.top_k, seed64, pos0,
        emitted_out);
  } else {
    auto r = run_verify_batch(batch_tokens, M, VerifyReadoutMode::kFullLogits, nullptr,
                              req.temperature, req.top_k, req.top_p, seed64, req.min_p);
    t_v1 = std::chrono::steady_clock::now();
    if (!r.ok()) return Result<bool>::Err(r.error(), r.message());
    accepted_count = verify_dflash2_block_sampled_full_logits_into(
        block, verify_logits_host_, V, req.temperature, req.top_p, req.top_k, req.min_p, seed64,
        pos0, dflash2_cands_scratch_, dflash2_target_probs_scratch_, dflash2_residual_scratch_,
        emitted_out);
  }
  if (req.constraint != nullptr) {
    const auto row_logits = [&](uint32_t row) -> const float* {
      return use_sparse_topk ? download_verify_logits_row(row)
                             : (verify_logits_host_ + static_cast<size_t>(row) * V);
    };
    accepted_count = constrain_sampled_burst(emitted_out, accepted_count, V, req.temperature,
                                             req.top_p, req.top_k, req.min_p, seed64, pos0,
                                             *req.constraint, row_logits, &stats_.grammar_redraws);
  }

  auto r = commit_and_rollback(pos0, M, accepted_count, /*skipped_mtp_draft=*/true);
  const auto t_r1 = std::chrono::steady_clock::now();
  if (!r.ok()) return Result<bool>::Err(r.error(), r.message());
  auto tr = dflash2_append_committed_taps(pos0, accepted_count + 1u);
  if (!tr.ok()) return Result<bool>::Err(tr.error(), tr.message());

  if (cfg_.prompt_lookup) {
    lookup_proposer_.sync_to_history(state_->token_history().data(),
                                     state_->token_history().size());
    lookup_proposer_.tick_fallback_step();
  }
  ngram_cascade_.tick_non_ngram_step();

  const uint32_t emitted_n = static_cast<uint32_t>(emitted_out.size());
  const double draft_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
  const double verify_ms = std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
  const double rollback_ms = std::chrono::duration<double, std::milli>(t_r1 - t_v1).count();
  const double record_ms = (stats_.verify_record_ms + stats_.draft_record_ms) - record_ms_before;
  const double steady_step_ms = std::max(0.01, draft_ms + verify_ms + rollback_ms - record_ms);

  stats_.total_steps++;
  stats_.total_drafted += k_eff;
  stats_.total_accepted += accepted_count;
  stats_.total_emitted += emitted_n;
  stats_.dflash2_steps++;
  stats_.dflash2_drafted += k_eff;
  stats_.dflash2_accepted += accepted_count;
  stats_.dflash2_emitted += emitted_n;
  stats_.dflash2_draft_ms += draft_ms;
  stats_.dflash2_verify_ms += verify_ms;
  stats_.dflash2_rollback_ms += rollback_ms;
  stats_.draft_ms += draft_ms;
  stats_.verify_ms += verify_ms;
  stats_.rollback_ms += rollback_ms;
  stats_.current_k = k_eff;
  stats_.lookup_index_bytes = lookup_proposer_.memory_bytes();
  if (copy_block_active_) {
    copy_policy_.observe_narrow(emitted_n, steady_step_ms);
  }
  const double acc_rate = (k_eff > 0u) ? (static_cast<double>(accepted_count) / k_eff) : 0.0;
  if (dflash2_accept_samples_ == 0u) {
    dflash2_accept_ema_ = acc_rate;
    dflash2_draft_ema_ms_ = draft_ms;
    dflash2_verify_ema_ms_ = std::max(0.01, verify_ms - record_ms);
  } else {
    dflash2_accept_ema_ = 0.25 * acc_rate + 0.75 * dflash2_accept_ema_;
    dflash2_draft_ema_ms_ = 0.25 * draft_ms + 0.75 * dflash2_draft_ema_ms_;
    dflash2_verify_ema_ms_ =
        0.25 * std::max(0.01, verify_ms - record_ms) + 0.75 * dflash2_verify_ema_ms_;
  }
  ++dflash2_accept_samples_;
  dflash2_phase_policy_.observe_dflash2_outcome(emitted_n);
  if (draft_provider_kind_ == DraftProviderKind::kAuto) stats_.auto_dflash2_steps++;
  stats_.auto_draft_regime =
      (draft_provider_kind_ == DraftProviderKind::kDflash2 || dflash2_last_arm_was_dflash2_)
          ? 1u
          : 0u;
  return Result<bool>::Ok(true);
}

// ============================================================================
// Ticket 45a -- `TreeWY` Snapshot-Free Hybrid MTP + SuffixDecoding Tree Seams
// ============================================================================

Result<bool> parse_mtp_tree_env(const char* env_value, bool default_enabled) {
  if (env_value == nullptr || env_value[0] == '\0') {
    return Result<bool>::Ok(default_enabled);
  }
  auto eq_ci = [](const char* a, const char* b) noexcept -> bool {
    while (*a != '\0' && *b != '\0') {
      char ca = *a;
      char cb = *b;
      if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca + ('a' - 'A'));
      if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb + ('a' - 'A'));
      if (ca != cb) return false;
      ++a;
      ++b;
    }
    return *a == '\0' && *b == '\0';
  };
  if (eq_ci(env_value, "1") || eq_ci(env_value, "true") || eq_ci(env_value, "on")) {
    return Result<bool>::Ok(true);
  }
  if (eq_ci(env_value, "0") || eq_ci(env_value, "false") || eq_ci(env_value, "off")) {
    return Result<bool>::Ok(false);
  }
  return Result<bool>::Err(
      ErrorCode::INVALID_ARGUMENT,
      std::string("invalid ARCJET_MTP_TREE='") + env_value + "' (expected 0|1|false|true|off|on)");
}

namespace {

void pack_tree_topology_into(const HybridCandidateTree& tree,
                             xe::seq::TreeTopologyPacked& out) noexcept {
  for (uint32_t k = 0u; k < 8u; ++k) {
    const uint32_t lo = static_cast<uint32_t>(tree.ancestor_mask[2u * k]);
    const uint32_t hi = static_cast<uint32_t>(tree.ancestor_mask[2u * k + 1u]);
    out.anc_packed[k] = lo | (hi << 16u);
  }
  uint32_t plo = 0u;
  uint32_t phi = 0u;
  for (uint32_t i = 0u; i < kMaxTreeNodes; ++i) {
    const uint32_t nib =
        (i < tree.active_b && tree.parent[i] >= 0) ? (static_cast<uint32_t>(tree.parent[i]) & 0xFu)
                                                   : 0xFu;
    if (i < 8u) {
      plo |= (nib << (4u * i));
    } else {
      phi |= (nib << (4u * (i - 8u)));
    }
  }
  out.parent_lo = plo;
  out.parent_hi = phi;
}

void finalize_tree_verify_decision_path(TreeVerifyDecision& dec) noexcept {
  uint32_t plo = 0u;
  uint32_t phi = 0u;
  for (uint32_t s = 0u; s < kMaxTreeNodes; ++s) {
    const uint32_t nib =
        (s < dec.commit_n) ? (static_cast<uint32_t>(dec.path_nodes[s]) & 0xFu) : 0xFu;
    if (s < 8u) {
      plo |= (nib << (4u * s));
    } else {
      phi |= (nib << (4u * (s - 8u)));
    }
  }
  dec.path_lo = plo;
  dec.path_hi = phi;
}

}  // namespace

HybridCandidateTree build_hybrid_candidate_tree(const HybridTreeBuildInput& in) noexcept {
  HybridCandidateTree out{};
  out.tokens.fill(in.cur_token);
  out.parent.fill(-1);
  out.depth.fill(0u);
  out.ancestor_mask.fill(0u);
  out.source.fill(TreeNodeSource::kRoot);
  out.num_children.fill(0u);
  pack_tree_topology_into(out, out.packed_topo);

  const uint32_t max_depth = (in.max_rem > 1u) ? std::min<uint32_t>(in.max_rem - 1u, 5u) : 0u;
  const uint32_t prim_take =
      (in.primary_tokens != nullptr) ? std::min<uint32_t>({in.primary_len, 4u, max_depth}) : 0u;
  if (prim_take == 0u) {
    out.is_tree = false;
    out.linear_k = 0u;
    return out;
  }

  const uint32_t suf_take =
      (in.suffix_tokens != nullptr) ? std::min<uint32_t>({in.suffix_len, 5u, max_depth}) : 0u;
  const bool has_disjoint_suffix =
      (suf_take > 0u && in.suffix_score >= in.suffix_tau &&
       in.suffix_tokens[0] != in.primary_tokens[0]);

  // EVICT adaptive width pruning: when MTP step-1 top-1 confidence exceeds threshold and no
  // disjoint high-confidence SuffixDecoding branch exists, collapse to linear K <= 4 verify.
  if (in.step1_p1 > in.evict_p1_thresh && !has_disjoint_suffix) {
    out.is_tree = false;
    out.evicted_to_linear = true;
    out.linear_k = prim_take;
    return out;
  }

  const uint32_t sec_take =
      (in.secondary_tokens != nullptr) ? std::min<uint32_t>({in.secondary_len, 2u, max_depth}) : 0u;
  const bool has_secondary =
      (sec_take > 0u && in.secondary_tokens[0] != in.primary_tokens[0] && in.step1_p1 > 0.0f &&
       (in.step1_p2 / in.step1_p1) >= in.secondary_ratio_min);

  if (!has_secondary && !has_disjoint_suffix) {
    out.is_tree = false;
    out.evicted_to_linear = false;
    out.linear_k = prim_take;
    return out;
  }

  // Root node 0: cur_token
  out.tokens[0] = in.cur_token;
  out.parent[0] = -1;
  out.depth[0] = 0u;
  out.ancestor_mask[0] = 1u;
  out.source[0] = TreeNodeSource::kRoot;
  out.active_b = 1u;

  auto insert_or_find_child = [&](uint32_t u, uint32_t tok, TreeNodeSource src) noexcept -> int {
    const uint8_t nc = out.num_children[u];
    for (uint8_t k = 0u; k < nc; ++k) {
      const uint32_t ch = out.children[u][k];
      if (out.tokens[ch] == tok) return static_cast<int>(ch);
    }
    if (out.active_b >= kMaxHybridTreeActiveNodes || nc >= 4u) return -1;
    const uint32_t idx = out.active_b++;
    out.tokens[idx] = tok;
    out.parent[idx] = static_cast<int8_t>(u);
    out.depth[idx] = static_cast<uint8_t>(out.depth[u] + 1u);
    out.ancestor_mask[idx] =
        static_cast<uint16_t>(out.ancestor_mask[u] | static_cast<uint16_t>(1u << idx));
    out.source[idx] = src;
    out.children[u][nc] = static_cast<uint8_t>(idx);
    out.num_children[u] = static_cast<uint8_t>(nc + 1u);
    return static_cast<int>(idx);
  };

  uint32_t cur = 0u;
  for (uint32_t d = 0u; d < prim_take; ++d) {
    const int nxt = insert_or_find_child(cur, in.primary_tokens[d], TreeNodeSource::kMtpPrimary);
    if (nxt < 0) break;
    cur = static_cast<uint32_t>(nxt);
  }

  if (has_secondary) {
    cur = 0u;
    bool added_sec = false;
    for (uint32_t d = 0u; d < sec_take; ++d) {
      const uint32_t before = out.active_b;
      const int nxt =
          insert_or_find_child(cur, in.secondary_tokens[d], TreeNodeSource::kMtpSecondary);
      if (nxt < 0) break;
      if (out.active_b > before) added_sec = true;
      cur = static_cast<uint32_t>(nxt);
    }
    out.has_secondary_branch = added_sec;
  }

  if (has_disjoint_suffix) {
    cur = 0u;
    bool added_suf = false;
    for (uint32_t d = 0u; d < suf_take; ++d) {
      const uint32_t before = out.active_b;
      const int nxt = insert_or_find_child(cur, in.suffix_tokens[d], TreeNodeSource::kSuffix);
      if (nxt < 0) break;
      if (out.active_b > before) added_suf = true;
      cur = static_cast<uint32_t>(nxt);
    }
    out.has_suffix_branch = added_suf;
  }

  if (out.active_b < 2u) {
    out.is_tree = false;
    out.linear_k = prim_take;
    return out;
  }

  out.is_tree = true;
  if (in.compact_b && (out.active_b == 5u || out.active_b == 6u)) {
    out.padded_b = out.active_b;
  } else {
    out.padded_b = (out.active_b <= 8u) ? 8u : 12u;
  }
  pack_tree_topology_into(out, out.packed_topo);
  return out;
}

void plan_tree_engram_chains(const HybridCandidateTree& tree,
                             const uint32_t* committed_history,
                             uint32_t pos0,
                             TreeEngramChainPlan& out) noexcept {
  out.num_chains = 0u;
  const uint32_t n_active = std::min<uint32_t>(tree.active_b, kMaxTreeNodes);
  if (n_active == 0u) return;

  uint32_t i = 0u;
  while (i < n_active && out.num_chains < kMaxTreeNodes) {
    const uint32_t start = i;
    uint32_t cnt = 1u;
    while (start + cnt < n_active &&
           tree.parent[start + cnt] == static_cast<int8_t>(start + cnt - 1u)) {
      ++cnt;
    }

    // Collect up to 7 strict tree ancestors above `start` in root-to-parent order.
    uint32_t tree_anc_rev[kMaxTreeNodes]{};
    uint32_t n_tree_anc = 0u;
    int p = static_cast<int>(tree.parent[start]);
    while (p >= 0 && n_tree_anc < 7u) {
      tree_anc_rev[n_tree_anc++] = tree.tokens[static_cast<uint32_t>(p)];
      p = static_cast<int>(tree.parent[static_cast<uint32_t>(p)]);
    }

    const uint32_t want_hist = (7u > n_tree_anc) ? (7u - n_tree_anc) : 0u;
    const uint32_t take_hist =
        (committed_history != nullptr) ? std::min<uint32_t>(want_hist, pos0) : 0u;

    TreeEngramChain& ch = out.chains[out.num_chains++];
    ch.ctx.fill(0u);
    uint32_t w = 0u;
    for (uint32_t h = 0u; h < take_hist; ++h) {
      ch.ctx[w++] = committed_history[pos0 - take_hist + h];
    }
    for (uint32_t a = 0u; a < n_tree_anc; ++a) {
      ch.ctx[w++] = tree_anc_rev[n_tree_anc - 1u - a];
    }
    ch.pos0 = w;
    ch.start_node = start;
    ch.count = cnt;
    for (uint32_t k = 0u; k < cnt && (w + k) < ch.ctx.size(); ++k) {
      ch.ctx[w + k] = tree.tokens[start + k];
    }

    i = start + cnt;
  }
}

TreeVerifyDecision verify_tree_greedy(const HybridCandidateTree& tree,
                                      const uint32_t* target_argmax) {
  TreeVerifyDecision dec{};
  dec.path_nodes.fill(0xFu);
  dec.path_nodes[0] = 0u;
  if (!target_argmax || tree.active_b == 0u) {
    finalize_tree_verify_decision_path(dec);
    return dec;
  }

  uint32_t cur = 0u;
  uint32_t depth_walk = 0u;

  while (cur < tree.active_b && depth_walk < kMaxTreeNodes) {
    const uint32_t tgt = target_argmax[cur];
    int matched_ch = -1;
    if (depth_walk + 1u < kMaxTreeNodes) {
      const uint8_t nc = tree.num_children[cur];
      for (uint8_t c = 0u; c < nc; ++c) {
        const uint32_t ch = tree.children[cur][c];
        if (ch < tree.active_b && tree.tokens[ch] == tgt) {
          matched_ch = static_cast<int>(ch);
          break;
        }
      }
    }
    dec.emitted_tokens.push_back(tgt);
    if (matched_ch < 0) {
      break;
    }
    ++depth_walk;
    cur = static_cast<uint32_t>(matched_ch);
    dec.path_nodes[depth_walk] = static_cast<uint8_t>(cur);
    if (tree.source[cur] == TreeNodeSource::kMtpSecondary) dec.accepted_secondary = true;
    if (tree.source[cur] == TreeNodeSource::kSuffix) dec.accepted_suffix = true;
  }

  dec.accepted_count = depth_walk;
  dec.commit_n = depth_walk + 1u;
  dec.terminal_node = cur;
  finalize_tree_verify_decision_path(dec);
  return dec;
}

void apply_dormant_constraint_to_tree_decision(TreeVerifyDecision& dec,
                                               const HybridCandidateTree& tree,
                                               TokenConstraint* constraint) {
  if (constraint == nullptr || dec.emitted_tokens.empty()) return;
  const uint32_t orig_n = static_cast<uint32_t>(dec.emitted_tokens.size());
  uint32_t keep_n = 0u;
  for (uint32_t i = 0u; i < orig_n; ++i) {
    const uint32_t tok = dec.emitted_tokens[i];
    if (constraint->active() && !constraint->allows(tok)) {
      if (i > 0u) {
        keep_n = i;
        break;
      }
    }
    constraint->accept(tok);
    keep_n = i + 1u;
    // If accepting token `i` activated a previously dormant constraint (e.g. ForceCloseThinkConstraint
    // hitting think_budget or ToolCallGuard entering <tool_call>), stop the unconstrained burst here so
    // the next step enforces the active constraint from the exact activation boundary!
    if (constraint->active() && keep_n < orig_n) {
      break;
    }
  }
  if (keep_n == 0u || keep_n >= orig_n) return;

  dec.emitted_tokens.len_ = keep_n;
  dec.commit_n = keep_n;
  dec.accepted_count = keep_n - 1u;
  dec.terminal_node = dec.path_nodes[keep_n - 1u];
  dec.accepted_secondary = false;
  dec.accepted_suffix = false;
  for (uint32_t s = 1u; s < keep_n; ++s) {
    const uint32_t node = dec.path_nodes[s];
    if (node < kMaxTreeNodes) {
      if (tree.source[node] == TreeNodeSource::kMtpSecondary) dec.accepted_secondary = true;
      if (tree.source[node] == TreeNodeSource::kSuffix) dec.accepted_suffix = true;
    }
  }
  for (uint32_t s = keep_n; s < kMaxTreeNodes; ++s) {
    dec.path_nodes[s] = 0xFu;
  }
  finalize_tree_verify_decision_path(dec);
}

TreeVerifyDecision verify_tree_sampled_pointmass(const HybridCandidateTree& tree,
                                                 const uint32_t* target_sampled_per_node) {
  return verify_tree_greedy(tree, target_sampled_per_node);
}

bool sample_tree_neural_top2_without_replacement(
    const xe::gemv::TokenSelectTopKOutput& step_probs,
    uint64_t seed64,
    uint32_t seq_pos,
    uint32_t* out_tok1,
    float* out_top1_prob,
    uint32_t* out_tok2,
    float* out_top2_prob,
    uint32_t subseq_base,
    float secondary_ratio_min) noexcept {
  if (out_tok1) *out_tok1 = 0u;
  if (out_top1_prob) *out_top1_prob = 0.0f;
  if (out_tok2) *out_tok2 = 0u;
  if (out_top2_prob) *out_top2_prob = 0.0f;

  const uint32_t raw_cnt =
      std::min<uint32_t>(step_probs.header.count, xe::gemv::kTokenSelectMaxTopK);
  if (raw_cnt == 0u) return false;

  uint32_t ids[xe::gemv::kTokenSelectMaxTopK]{};
  double q1[xe::gemv::kTokenSelectMaxTopK]{};
  uint32_t cnt = 0u;
  double sum = 0.0;
  for (uint32_t i = 0u; i < raw_cnt; ++i) {
    const double pv = static_cast<double>(step_probs.candidates[i].logit);
    if (!(pv > 0.0) || !std::isfinite(pv)) continue;
    const uint32_t tid = step_probs.candidates[i].id;
    bool merged = false;
    for (uint32_t k = 0u; k < cnt; ++k) {
      if (ids[k] == tid) {
        q1[k] += pv;
        merged = true;
        break;
      }
    }
    if (!merged) {
      ids[cnt] = tid;
      q1[cnt] = pv;
      ++cnt;
    }
    sum += pv;
  }
  if (cnt == 0u || !(sum > 0.0)) {
    if (out_tok1) *out_tok1 = step_probs.candidates[0].id;
    if (out_top1_prob) *out_top1_prob = 1.0f;
    return false;
  }

  double top1 = 0.0;
  double top2 = 0.0;
  for (uint32_t i = 0u; i < cnt; ++i) {
    q1[i] /= sum;
    if (q1[i] > top1) {
      top2 = top1;
      top1 = q1[i];
    } else if (q1[i] > top2) {
      top2 = q1[i];
    }
  }
  if (out_top1_prob) *out_top1_prob = static_cast<float>(top1);
  if (out_top2_prob) *out_top2_prob = static_cast<float>(top2);

  const uint32_t seed_lo = static_cast<uint32_t>(seed64);
  const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);
  const double u1 = static_cast<double>(xe::gemv::philox_uniform_01(
      xe::gemv::philox4x32_10(seed_lo, seed_hi, seq_pos, subseq_base, 0u, 0u).v[0]));
  const uint32_t tok1 = sample_from_topk_dist(ids, q1, cnt, 1.0, u1);
  if (out_tok1) *out_tok1 = tok1;

  if (cnt < 2u || !(top1 > 0.0) || (top2 / top1) < static_cast<double>(secondary_ratio_min)) {
    return false;
  }

  double q1_tok1 = 0.0;
  double q2_weights[xe::gemv::kTokenSelectMaxTopK]{};
  for (uint32_t i = 0u; i < cnt; ++i) {
    if (ids[i] == tok1) {
      q1_tok1 = q1[i];
      q2_weights[i] = 0.0;
    } else {
      q2_weights[i] = q1[i];
    }
  }
  const double rem_mass = 1.0 - q1_tok1;
  if (!(rem_mass > 1e-12)) return false;

  const double u2 = static_cast<double>(xe::gemv::philox_uniform_01(
      xe::gemv::philox4x32_10(seed_lo, seed_hi, seq_pos, subseq_base + 1u, 0u, 0u).v[0]));
  const uint32_t tok2 = sample_from_topk_dist(ids, q2_weights, cnt, rem_mass, u2);
  if (tok2 == tok1) return false;
  if (out_tok2) *out_tok2 = tok2;
  return true;
}

TreeVerifyDecision verify_tree_stochastic_multicandidate(
    const HybridCandidateTree& tree,
    const xe::gemv::TokenSelectTopKOutput* node_neural_draft_probs,
    const bool* node_has_neural_draft,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed64,
    uint32_t pos0) {
  TreeVerifyDecision dec{};
  dec.path_nodes.fill(0xFu);
  dec.path_nodes[0] = 0u;
  if (!target_topk_rows || tree.active_b == 0u) {
    finalize_tree_verify_decision_path(dec);
    return dec;
  }
  if (!(temperature > 0.0f)) {
    uint32_t argmax[kMaxTreeNodes]{};
    for (uint32_t i = 0u; i < tree.active_b; ++i) {
      argmax[i] = (target_topk_rows[i].header.count > 0u) ? target_topk_rows[i].candidates[0].id
                                                          : 0u;
    }
    return verify_tree_greedy(tree, argmax);
  }

  const uint32_t seed_lo = static_cast<uint32_t>(seed64);
  const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);

  SparseTopKDist target_dist{};
  double residual[xe::gemv::kTokenSelectMaxTopK]{};
  uint32_t q_ids[xe::gemv::kTokenSelectMaxTopK]{};
  double q_probs[xe::gemv::kTokenSelectMaxTopK]{};

  uint32_t cur = 0u;
  uint32_t depth_walk = 0u;

  while (cur < tree.active_b && depth_walk < kMaxTreeNodes) {
    build_target_dist_from_topk(target_topk_rows[cur], temperature, top_p, top_k, target_dist);
    for (uint32_t i = 0u; i < target_dist.count; ++i) {
      residual[i] = target_dist.probs[i];
    }

    // Build normalized neural draft distribution q_cur (if available at `cur`).
    uint32_t q_cnt = 0u;
    const bool has_neural_q =
        (node_neural_draft_probs != nullptr && node_has_neural_draft != nullptr &&
         node_has_neural_draft[cur]);
    if (has_neural_q) {
      const auto& tk_q = node_neural_draft_probs[cur];
      const uint32_t raw_cnt = std::min<uint32_t>(tk_q.header.count, xe::gemv::kTokenSelectMaxTopK);
      double q_sum = 0.0;
      for (uint32_t i = 0u; i < raw_cnt; ++i) {
        const double pv = static_cast<double>(tk_q.candidates[i].logit);
        if (!(pv > 0.0) || !std::isfinite(pv)) continue;
        const uint32_t tid = tk_q.candidates[i].id;
        bool merged = false;
        for (uint32_t k = 0u; k < q_cnt; ++k) {
          if (q_ids[k] == tid) {
            q_probs[k] += pv;
            merged = true;
            break;
          }
        }
        if (!merged) {
          q_ids[q_cnt] = tid;
          q_probs[q_cnt] = pv;
          ++q_cnt;
        }
        q_sum += pv;
      }
      if (q_cnt > 0u && q_sum > 0.0) {
        for (uint32_t k = 0u; k < q_cnt; ++k) q_probs[k] /= q_sum;
      } else {
        q_cnt = 0u;
      }
    }

    auto lookup_q1 = [&](uint32_t tid) noexcept -> double {
      for (uint32_t k = 0u; k < q_cnt; ++k) {
        if (q_ids[k] == tid) return q_probs[k];
      }
      return 0.0;
    };

    const uint32_t d = static_cast<uint32_t>(tree.depth[cur]);
    const uint8_t nc = (depth_walk + 1u < kMaxTreeNodes) ? tree.num_children[cur] : 0u;
    bool accepted_child = false;
    uint32_t next_node = 0u;

    bool seen_first_neural_child = false;
    uint32_t first_neural_tok = 0u;
    double first_neural_q1 = 0.0;

    for (uint8_t r = 0u; r < nc; ++r) {
      const uint32_t ch = tree.children[cur][r];
      if (ch >= tree.active_b) continue;
      const uint32_t cand_tok = tree.tokens[ch];

      const bool is_neural_child =
          (q_cnt > 0u && (tree.source[ch] == TreeNodeSource::kMtpPrimary ||
                          tree.source[ch] == TreeNodeSource::kMtpSecondary));
      int proposal_kind = 0;  // 0 = point-mass delta_{cand_tok}, 1 = q1, 2 = q2(. | first_neural_tok)
      double q2_denom = 1.0;
      if (is_neural_child) {
        if (!seen_first_neural_child) {
          proposal_kind = 1;
          seen_first_neural_child = true;
          first_neural_tok = cand_tok;
          first_neural_q1 = lookup_q1(cand_tok);
        } else if (1.0 - first_neural_q1 > 1e-12) {
          proposal_kind = 2;
          q2_denom = 1.0 - first_neural_q1;
        }
      }

      auto eval_qr = [&](uint32_t tid) noexcept -> double {
        if (proposal_kind == 1) {
          return lookup_q1(tid);
        }
        if (proposal_kind == 2) {
          if (tid == first_neural_tok) return 0.0;
          return lookup_q1(tid) / q2_denom;
        }
        return (tid == cand_tok) ? 1.0 : 0.0;
      };

      double r_cand = 0.0;
      for (uint32_t i = 0u; i < target_dist.count; ++i) {
        if (target_dist.ids[i] == cand_tok) {
          r_cand = residual[i];
          break;
        }
      }

      const double q_cand = eval_qr(cand_tok);
      const double alpha =
          (q_cand > 0.0) ? std::min(1.0, r_cand / q_cand) : ((r_cand > 0.0) ? 1.0 : 0.0);
      const double u_acc = static_cast<double>(xe::gemv::philox_uniform_01(
          xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + d, 0x400u + d * 16u + r, 0u, 0u).v[0]));

      if (u_acc < alpha) {
        accepted_child = true;
        next_node = ch;
        dec.emitted_tokens.push_back(cand_tok);
        break;
      }

      // Rejected candidate `r`: update residual R <- max(0, R - q_r) / sum(max(0, R - q_r)).
      // Because supp(R) is always a subset of supp(P) = target_dist.ids, R(x) == 0 outside
      // target_dist.ids, so max(0, R(x) - q_r(x)) == 0 outside target_dist.ids!
      double z_next = 0.0;
      for (uint32_t i = 0u; i < target_dist.count; ++i) {
        const double diff = std::max(0.0, residual[i] - eval_qr(target_dist.ids[i]));
        residual[i] = diff;
        z_next += diff;
      }
      if (z_next > 1e-15) {
        for (uint32_t i = 0u; i < target_dist.count; ++i) {
          residual[i] /= z_next;
        }
      }
    }

    if (accepted_child) {
      ++depth_walk;
      cur = next_node;
      dec.path_nodes[depth_walk] = static_cast<uint8_t>(cur);
      if (tree.source[cur] == TreeNodeSource::kMtpSecondary) dec.accepted_secondary = true;
      if (tree.source[cur] == TreeNodeSource::kSuffix) dec.accepted_suffix = true;
      continue;
    }

    // Either `cur` is a leaf (`nc == 0`, so `residual == P`) or all children at `cur` rejected:
    // draw bonus / correction token from the exact normalized residual distribution!
    const double u_res = static_cast<double>(xe::gemv::philox_uniform_01(
        xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + d, 0x500u + d, 0u, 0u).v[0]));
    double rsum = 0.0;
    for (uint32_t i = 0u; i < target_dist.count; ++i) rsum += residual[i];
    const uint32_t bonus_or_corr =
        (rsum > 1e-12)
            ? sample_from_topk_dist(target_dist.ids, residual, target_dist.count, rsum, u_res)
            : sample_from_topk_dist(target_dist.ids, target_dist.probs, target_dist.count, 1.0,
                                    u_res);
    dec.emitted_tokens.push_back(bonus_or_corr);
    break;
  }

  dec.accepted_count = depth_walk;
  dec.commit_n = depth_walk + 1u;
  dec.terminal_node = cur;
  finalize_tree_verify_decision_path(dec);
  return dec;
}

// ============================================================================
// Qwen4MtpRunner
// ============================================================================

void Qwen4MtpRunner::PerSlotMtpGraphs::clear_recorded() noexcept {
  radix_regime_valid = false;
  mrope_regime_valid = false;
  for (auto& a : verify_graphs) {
    for (auto& b : a) {
      for (auto& c : b) {
        for (auto& g : c) g.recorded = false;
      }
    }
  }
  for (auto& a : draft_graphs) {
    for (auto& g : a) g.recorded = false;
  }
  for (auto& a : sample_draft_graphs) {
    for (auto& g : a) g.recorded = false;
  }
  for (auto& a : wide_verify_graphs) {
    for (auto& b : a) {
      for (auto& c : b) {
        for (auto& g : c) g.recorded = false;
      }
    }
  }
  full_accept_graph.recorded = false;
  rollback_graph.recorded = false;
  wide_rollback_graph.recorded = false;
  decode_kv_upkeep_hb_graph.recorded = false;
  decode_kv_upkeep_res_graph.recorded = false;
  for (auto& g : decode_kv_upkeep_res_graphs) g.recorded = false;
  decode_kv_upkeep_wide8_graph.recorded = false;
  for (auto& g : tree_commit_graphs) g.recorded = false;
  eager_stale = true;
}

void Qwen4MtpRunner::PerSlotMtpGraphs::shutdown_all() noexcept {
  for (auto& a : verify_graphs) {
    for (auto& b : a) {
      for (auto& c : b) {
        for (auto& g : c) {
          g.cl.shutdown();
          g.recorded = false;
        }
      }
    }
  }
  for (auto& a : draft_graphs) {
    for (auto& g : a) {
      g.cl.shutdown();
      g.recorded = false;
    }
  }
  for (auto& a : sample_draft_graphs) {
    for (auto& g : a) {
      g.cl.shutdown();
      g.recorded = false;
    }
  }
  for (auto& a : wide_verify_graphs) {
    for (auto& b : a) {
      for (auto& c : b) {
        for (auto& g : c) {
          g.cl.shutdown();
          g.recorded = false;
        }
      }
    }
  }
  full_accept_graph.cl.shutdown();
  full_accept_graph.recorded = false;
  rollback_graph.cl.shutdown();
  rollback_graph.recorded = false;
  wide_rollback_graph.cl.shutdown();
  wide_rollback_graph.recorded = false;
  decode_kv_upkeep_hb_graph.cl.shutdown();
  decode_kv_upkeep_hb_graph.recorded = false;
  decode_kv_upkeep_res_graph.cl.shutdown();
  decode_kv_upkeep_res_graph.recorded = false;
  for (auto& g : decode_kv_upkeep_res_graphs) {
    g.cl.shutdown();
    g.recorded = false;
  }
  decode_kv_upkeep_wide8_graph.cl.shutdown();
  decode_kv_upkeep_wide8_graph.recorded = false;
  for (auto& g : tree_commit_graphs) {
    g.cl.shutdown();
    g.recorded = false;
  }
  eager_stale = true;
}

Result<void> Qwen4MtpRunner::ensure_mutable_cl(CachedGraph& g) {
  if (g.cl.is_initialized()) return Result<void>::Ok();
  return g.cl.init(ctx_, /*request_mutable=*/true);
}

void Qwen4MtpRunner::arm_radix_regime(bool radix_active) noexcept {
  auto& sg = cur_slot_graphs();
  if (!sg.radix_regime_valid || sg.radix_regime != radix_active) {
    // Only the QSA model-forward graphs bake the radix top-K selection kernel; eager commit /
    // rollback / upkeep graphs stay recorded across the 32K regime flip.
    for (auto& a : sg.verify_graphs)
      for (auto& b : a)
        for (auto& c : b)
          for (auto& g : c) g.recorded = false;
    for (auto& a : sg.draft_graphs)
      for (auto& g : a) g.recorded = false;
    for (auto& a : sg.sample_draft_graphs)
      for (auto& g : a) g.recorded = false;
    for (auto& a : sg.wide_verify_graphs)
      for (auto& b : a)
        for (auto& c : b)
          for (auto& g : c) g.recorded = false;
    sg.radix_regime = radix_active;
    sg.radix_regime_valid = true;
  }
}

void Qwen4MtpRunner::arm_mrope_regime(bool mrope_active) noexcept {
  auto& sg = cur_slot_graphs();
  if (!sg.mrope_regime_valid || sg.mrope_regime != mrope_active) {
    // Flip between untouched legacy 1-axis QSA kernels and 3-axis M-RoPE kernels on a reused
    // `slot_base`: invalidate every QSA-rotating graph including MTP decode KV upkeep graphs.
    for (auto& a : sg.verify_graphs)
      for (auto& b : a)
        for (auto& c : b)
          for (auto& g : c) g.recorded = false;
    for (auto& a : sg.draft_graphs)
      for (auto& g : a) g.recorded = false;
    for (auto& a : sg.sample_draft_graphs)
      for (auto& g : a) g.recorded = false;
    for (auto& a : sg.wide_verify_graphs)
      for (auto& b : a)
        for (auto& c : b)
          for (auto& g : c) g.recorded = false;
    sg.decode_kv_upkeep_hb_graph.recorded = false;
    sg.decode_kv_upkeep_res_graph.recorded = false;
    for (auto& g : sg.decode_kv_upkeep_res_graphs) g.recorded = false;
    sg.decode_kv_upkeep_wide8_graph.recorded = false;
    sg.eager_stale = true;
    sg.mrope_regime = mrope_active;
    sg.mrope_regime_valid = true;
  }
}

Qwen4MtpRunner::~Qwen4MtpRunner() {
  shutdown();
}

void Qwen4MtpRunner::shutdown() noexcept {
  for (auto& sg : slot_graph_cache_) {
    sg.shutdown_all();
  }
  slot_cache_policy_ = SlotGraphLruPolicy{kMaxSlotGraphCacheWays};
  active_slot_cache_idx_ = 0u;
  dyn_vocab_update_graph_.cl.shutdown();
  dyn_vocab_update_graph_.recorded = false;
  batched_graph_lru_policy_.invalidate_all();
  for (auto& g : batched_graph_lru_) {
    g.cl.shutdown();
    g.recorded = false;
  }
  last_batched_m_ = 0u;
  last_batched_head_mode_ = BatchedHeadMode::kFullUnscreened;

  tree_verify_cl_.shutdown();
  tree_verify_prefix_cl_.shutdown();
  tree_verify_tail_cl_.shutdown();
  tree_commit_cl_.shutdown();
  for (auto& e : tree_verify_cache_) {
    e.cl.shutdown();
    e.prefix_cl.shutdown();
    e.tail_cl.shutdown();
  }
  tree_verify_cache_policy_.invalidate_all();
  tree_verify_cache_policy_.reset_counters();
  for (auto& e : hetero_tree_cache_) e.shutdown();
  hetero_tree_cache_policy_.invalidate_all();
  hetero_tree_cache_policy_.reset_counters();
  for (auto& e : hetero_legacy_cache_) e.shutdown();
  hetero_legacy_cache_policy_.invalidate_all();
  hetero_legacy_cache_policy_.reset_counters();
  verify_engram_event_.shutdown();
  rollback_cl_.shutdown();
  verify_cl_.shutdown();
  mtp_cl_.shutdown();
  prompt_kv_cl_.shutdown();  // Ticket 21
  wait_dflash2_lazy_copy();
  dflash2_lazy_copy_cl_.shutdown();

  xe::gemv::token_select_free_scratch(ctx_, select_scratch_);
  xe::gemv::free_hi6_screen_scratch(allocator_, hi6_scratch_);
  xe::gemv::free_proxy3_scratch(allocator_, proxy3_scratch_);
  xe::gemv::free_two_level_head_gpu_scratch(allocator_, two_level_scratch_);
  xe::gemv::free_two_level_head_gpu_scratch(allocator_, draft_two_level_scratch_);
  xe::gemv::free_two_level_head_device_buffer(allocator_, draft_two_level_dev_);
  draft_two_level_head_.reset();
  std::vector<uint8_t>().swap(draft_two_level_w4_raw_);

  if (allocator_) {
    if (draft_two_level_w4_arena_) allocator_->free_device_arena(draft_two_level_w4_arena_);
    if (draft_two_level_cand_arena_) allocator_->free_device_arena(draft_two_level_cand_arena_);
    if (eagle3_tap_res_hc_host_) allocator_->free_host_handoff(eagle3_tap_res_hc_host_);
    if (two_level_cand_arena_) allocator_->free_device_arena(two_level_cand_arena_);
    if (verify_mixed_host_) allocator_->free_host_handoff(verify_mixed_host_);
    if (hetero_staging_host_) allocator_->free_host_handoff(hetero_staging_host_);
    if (proxy3_cand_arena_) allocator_->free_device_arena(proxy3_cand_arena_);
    if (verify_forced_row_ids_dev_) allocator_->free_device_arena(verify_forced_row_ids_dev_);
    if (verify_forced_row_ids_host_) allocator_->free_host_handoff(verify_forced_row_ids_host_);
    if (draft_bonus_ids_host_) allocator_->free_host_handoff(draft_bonus_ids_host_);
    if (mtp_kv_arena_) allocator_->free_device_arena(mtp_kv_arena_);
    if (mtp_scratch_arena_) allocator_->free_device_arena(mtp_scratch_arena_);
    if (recurrent_snapshot_dev_) allocator_->free_device_arena(recurrent_snapshot_dev_);
    if (ssm_shadow_dev_) allocator_->free_device_arena(ssm_shadow_dev_);
    if (conv_snapshot_dev_) allocator_->free_device_arena(conv_snapshot_dev_);
    if (tape_dev_) allocator_->free_device_arena(tape_dev_);
    if (lazy_k_slot1_arena_) allocator_->free_device_arena(lazy_k_slot1_arena_);
    if (rollback_vectors_arena_) allocator_->free_device_arena(rollback_vectors_arena_);
    if (wide_arena_) allocator_->free_device_arena(wide_arena_);
    if (draft_head_arena_) allocator_->free_device_arena(draft_head_arena_);
    if (prompt_kv_arena_) allocator_->free_device_arena(prompt_kv_arena_);  // Ticket 21
    free_dflash2_tap_arena();
    if (verify_argmax_host_) allocator_->free_host_handoff(verify_argmax_host_);
    if (narrow_argmax_host_) allocator_->free_host_handoff(narrow_argmax_host_);
    if (draft_tokens_host_) allocator_->free_host_handoff(draft_tokens_host_);
    if (verify_logits_host_) allocator_->free_host_handoff(verify_logits_host_);
    if (verify_topk_host_) allocator_->free_host_handoff(verify_topk_host_);
    if (draft_topk_host_) allocator_->free_host_handoff(draft_topk_host_);
    if (draft_greedy_conf_host_) allocator_->free_host_handoff(draft_greedy_conf_host_);
    if (dyn_vocab_updates_host_) allocator_->free_host_handoff(dyn_vocab_updates_host_);
  }

  mtp_kv_arena_ = nullptr;
  mtp_kv_arena_bytes_ = 0;
  mtp_scratch_arena_ = nullptr;
  recurrent_snapshot_dev_ = nullptr;
  ssm_shadow_dev_ = nullptr;
  ssm_shadow_bytes_ = 0;
  ssm_shadow_layer_.clear();
  ssm_shadow_layer_bf16_.clear();
  bf16_tape_offsets_dev_ = nullptr;
  num_dn_layers_ = 0u;
  proxy3_cand_arena_ = nullptr;
  proxy3_cand_ids_dev_ = nullptr;
  proxy3_cand_logits_dev_ = nullptr;
  two_level_cand_arena_ = nullptr;
  two_level_cand_ids_dev_ = nullptr;
  two_level_cand_logits_dev_ = nullptr;
  draft_two_level_w4_arena_ = nullptr;
  draft_two_level_cand_arena_ = nullptr;
  draft_two_level_cand_ids_dev_ = nullptr;
  draft_two_level_cand_logits_dev_ = nullptr;
  verify_mixed_host_ = nullptr;
  hetero_staging_host_ = nullptr;
  hetero_staging_bytes_ = 0ULL;
  hetero_in_host_ = nullptr;
  hetero_cpu_out_host_ = nullptr;
  hetero_eids_host_ = nullptr;
  hetero_ewts_host_ = nullptr;
  eagle3_tap_res_hc_host_ = nullptr;
  eagle3_aux_host_.clear();
  eagle3_commit_aux_scratch_.clear();
  cascade_hist_scratch_.clear();
  draft_root_logits_scratch_.clear();
  eagle3_last_async_lin_n_ = 0u;
  last_tree_skip_idx_k_ = false;
  last_prompt_is_code_or_tool_ = true;
  in_think_phase_ = false;
  tree_linear_fast_enabled_ = true;
  mtp_profile_enabled_ = false;
  verify_topk_cap_ = kMaxVerifyM;
  if (eagle3_drafter_.is_loaded()) eagle3_drafter_.reset();
  ngram_cascade_.reset();
  ngram_cascade_enabled_ = true;
  verify_forced_row_ids_dev_ = nullptr;
  verify_forced_row_ids_host_ = nullptr;
  last_verify_used_screened_ = false;
  qsa_i8_verify_enabled_ = false;
  qsa_radix_topk_enabled_ = false;
  hc_fuse_mix_norm_enabled_ = false;
  conv_snapshot_dev_ = nullptr;
  conv_snapshot_bytes_ = 0;
  conv_snapshot_layer_.clear();
  conv_snapshot_engram_ = nullptr;
  tape_dev_ = nullptr;
  tape_bytes_ = 0;
  tape_delta_layer_.clear();
  tape_decay_layer_.clear();
  tape_delta_slots_[0].clear();
  tape_delta_slots_[1].clear();
  tape_decay_slots_[0].clear();
  tape_decay_slots_[1].clear();
  saved_dn_k_slots_[0].clear();
  saved_dn_k_slots_[1].clear();
  lazy_k_slot1_arena_ = nullptr;
  lazy_dn_state_.reset();
  ssm_parity_ = 0;
  patched_verify_ssm_swap_ = 0;
  patched_rb_ssm_swap_ = 0;
  rollback_mode_ = MtpRollbackMode::kReplaySnapshot;
  rollback_requested_ = MtpRollbackMode::kReplaySnapshot;
  ssm_state_bytes_ = 0;
  conv_state_bytes_ = 0;
  rollback_vectors_arena_ = nullptr;
  wide_arena_ = nullptr;
  wide_arena_bytes_ = 0;
  narrow_argmax_host_ = nullptr;
  copy_block_active_ = false;
  verify_rows_cap_ = kMaxVerifyM;
  qsa_split_cap_slices_ = 0;
  draft_head_arena_ = nullptr;
  draft_head_bytes_ = 0;
  draft_head_ = xe::QuantMatrixView{};
  draft_vocab_ids_.clear();
  draft_vocab_map_dev_ = nullptr;
  draft_vocab_tracker_ = DynamicDraftVocabTracker{};
  draft_bonus_tracker_ = DynamicDraftBonusTracker{};
  draft_bonus_rows_enabled_ = false;
  w4_draft_fast_enabled_ = false;
  draft_bonus_ids_dev_ = nullptr;
  draft_bonus_ids_host_ = nullptr;
  dyn_vocab_updates_dev_ = nullptr;
  dyn_vocab_updates_host_ = nullptr;
  dyn_vocab_scratch_updates_.clear();
  latched_req_seed64_ = 0ULL;
  req_seed_latched_ = false;
  verify_argmax_host_ = nullptr;
  draft_tokens_host_ = nullptr;
  verify_logits_host_ = nullptr;
  verify_topk_host_ = nullptr;
  draft_topk_host_ = nullptr;
  draft_greedy_conf_host_ = nullptr;
  close_draft_log();
  draft_stop_cfg_ = DraftStopConfig::blk40_default();
  last_draft_conf_count_ = 0u;
  dflash2_sampled_truncations_ = 0ULL;
  verify_topk_dev_ = nullptr;
  draft_topk_dev_ = nullptr;
  draft_greedy_conf_dev_ = nullptr;
  draft_greedy_sentinel_dev_ = nullptr;
  mtp_qsa_state_ = QsaLayerState{};
  mtp_idx_hd_ = 0u;
  mtp_i8_enabled_ = false;
  mtp_i8_built_pools_ = 0u;
  // Ticket 21: the scratch arena was freed above; nothing may keep a pointer into it.
  prompt_kv_arena_ = nullptr;
  prompt_kv_arena_bytes_ = 0;
  prompt_kv_enabled_ = false;
  prompt_kv_warned_ = false;
  dflash2_provider_ = nullptr;
  dflash2_gpu_drafter_ = nullptr;
  dflash2_attached_ = false;
  dflash2_active_slot_ = 0u;
  dflash2_pos_scratch_.clear();
  dflash2_cands_scratch_.clear();
  dflash2_target_probs_scratch_.clear();
  dflash2_residual_scratch_.clear();
  dflash2_accept_ema_ = 0.0;
  dflash2_accept_samples_ = 0u;
  dflash2_verify_ema_ms_ = 0.0;
  dflash2_draft_ema_ms_ = 0.0;
  dflash2_phase_policy_.reset();
  dflash2_cur_phase_ = v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse;
  dflash2_last_arm_was_dflash2_ = false;
  dflash2_saw_think_close_ = false;
  pk_ids_dev_ = nullptr;
  pk_eh_cat_dev_ = nullptr;
  pk_h_mtp_dev_ = nullptr;
  h_backbone_last_dev_ = nullptr;
  h_mtp_cur_dev_ = nullptr;
  eh_cat_dev_ = nullptr;
  verify_logits_dev_ = nullptr;
  verify_argmax_dev_ = nullptr;
  draft_tokens_dev_ = nullptr;
  qsa_split_scratch_dev_ = nullptr;
  saved_engram_normed_dev_ = nullptr;
  saved_dn_slices_.clear();
  saved_dn_conv_pos_.clear();
  patched_verify_dn_conv_pos_.clear();
  mtp_seq_len_ = 0;
  mtp_kv_dirty_end_ = 0;
  lookup_proposer_.clear();
  use_ple_ = false;
  mutable_supported_ = false;
  ready_ = false;
  ctx_ = nullptr;
  modules_ = nullptr;
  allocator_ = nullptr;
  engram_ = nullptr;
  weights_ = nullptr;
  state_ = nullptr;
}

void Qwen4MtpRunner::refresh_rollback_stats() noexcept {
  const bool tape = (rollback_mode_ == MtpRollbackMode::kPingPongTape);
  stats_.rollback_mode = tape ? 1u : 0u;
  stats_.rollback_requested = (rollback_requested_ == MtpRollbackMode::kPingPongTape) ? 1u : 0u;
  stats_.ssm_shadow_bytes = ssm_shadow_bytes_;
  stats_.conv_snapshot_bytes = conv_snapshot_bytes_;
  stats_.tape_bytes = tape_bytes_;
  // Replay: S + rings ride inside one full recurrent-arena copy per verify step, and the whole
  // copy is restored on every rejection. Tape: S is never copied; only the rings are (small).
  // `*_bytes_per_*` count bytes COPIED (the source read is the same size again).
  stats_.ssm_snapshot_bytes_per_step = tape ? 0ULL : ssm_state_bytes_;
  stats_.ssm_restore_bytes_per_rollback = tape ? 0ULL : ssm_state_bytes_;
  stats_.conv_snapshot_bytes_per_step = conv_state_bytes_;
  stats_.conv_restore_bytes_per_rollback = conv_state_bytes_;
  // Tape mode rebuilds S after a rejection with one streaming pass: read S_pre + write S_dst.
  stats_.ssm_rewind_bytes_per_rollback = tape ? 2ULL * ssm_state_bytes_ : 0ULL;
  if (tape && weights_ != nullptr) {
    const auto& cfg = weights_->config();
    const uint64_t dn_layers = ssm_state_bytes_ /
                               (static_cast<uint64_t>(cfg.deltanet_num_v_heads) *
                                cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim * 4ULL);
    stats_.tape_bytes_per_row =
        dn_layers * (static_cast<uint64_t>(cfg.deltanet_num_v_heads) * cfg.deltanet_head_v_dim +
                     cfg.deltanet_num_v_heads) * 4ULL;
  } else {
    stats_.tape_bytes_per_row = 0ULL;
  }
  stats_.recurrent_arena_bytes = (state_ != nullptr) ? state_->recurrent_arena_bytes() : 0ULL;
}

void Qwen4MtpRunner::zero_mtp_kv_arena() noexcept {
  if (allocator_ && mtp_kv_arena_ && mtp_kv_arena_bytes_ > 0ULL) {
    if (mtp_slot_base_ == 0u && mtp_slot_rows_ == mtp_arena_rows_) {
      (void)allocator_->zero_device(mtp_kv_arena_, mtp_kv_arena_bytes_);  // one slot = the whole pool
    } else {
      // Ticket 32a: zero only the bound slot's rows; other conversations' MTP rows stay.
      const uint64_t rows = mtp_slot_rows_;
      const uint64_t pool_rows = (rows + mtp_kpool_ - 1u) / mtp_kpool_;
      (void)allocator_->zero_device(mtp_qsa_state_.k_cache, static_cast<size_t>(rows * mtp_kv_row_bytes_));
      (void)allocator_->zero_device(mtp_qsa_state_.v_cache, static_cast<size_t>(rows * mtp_kv_row_bytes_));
      (void)allocator_->zero_device(mtp_qsa_state_.idx_k_raw, static_cast<size_t>(rows * mtp_idx_row_bytes_));
      (void)allocator_->zero_device(mtp_qsa_state_.idx_k_pool,
                                    static_cast<size_t>(pool_rows * mtp_idx_row_bytes_));
      if (mtp_qsa_state_.idx_k_pool_i8 != nullptr) {
        (void)allocator_->zero_device(mtp_qsa_state_.idx_k_pool_i8,
                                      static_cast<size_t>(pool_rows * mtp_idx_hd_));
      }
      if (mtp_qsa_state_.idx_k_pool_scale_fp16 != nullptr) {
        (void)allocator_->zero_device(mtp_qsa_state_.idx_k_pool_scale_fp16,
                                      static_cast<size_t>(pool_rows * sizeof(uint16_t)));
      }
    }
  }
  mtp_i8_built_pools_ = 0u;
}

void Qwen4MtpRunner::reset() noexcept {
  // Ticket 14: per-request bookkeeping only. The ping-pong parity is deliberately NOT touched
  // here: this path is noexcept, so it cannot report a failed ~60 MiB normalize copy, and in the
  // full-reset path (Qwen4Runner::reset -> state_.reset) that copy would be zeroed right away.
  // Callers must either normalize_recurrent_state() (state arena stays valid) or
  // discard_shadow_authority() (state arena about to be zeroed / overwritten).
  zero_mtp_kv_arena();
  reset_request_state(0u, /*clear_lookup=*/true);
  // A fully zeroed arena at position 0 misses nothing yet: the next prompt pass fills it from the
  // start. Callers that continue a prefix on top of this reset clear the flag themselves.
  prompt_hist_.on_reset();
}

void Qwen4MtpRunner::invalidate_graphs() noexcept {
  // Ticket 32a + Ticket 42: unconditionally clear ALL 4 cached per-slot graph entries (critical for
  // in-place model swaps / engine resets), while retaining initialized PreRecordedCmdList handles.
  slot_cache_policy_.invalidate_all();
  for (auto& sg : slot_graph_cache_) {
    sg.clear_recorded();
  }
  dyn_vocab_update_graph_.recorded = false;
  batched_graph_lru_policy_.invalidate_all();
  for (auto& g : batched_graph_lru_) {
    g.cl.shutdown();
    g.recorded = false;
  }
  last_batched_m_ = 0u;
  last_batched_head_mode_ = BatchedHeadMode::kFullUnscreened;
  invalidate_tree_verify_cache();
  active_slot_cache_idx_ = slot_cache_policy_.lookup_or_assign(mtp_slot_base_).entry_index;
  graphs_stale_ = true;
  ++graph_invalidations_;
}

Result<void> Qwen4MtpRunner::bind_kv_rows(uint32_t base, uint32_t rows) {
  if (lazy_dn_state_.has_pending()) {
    auto fl = flush_lazy_deltanet_commit();
    if (!fl.ok()) return fl;
  }
  if (mtp_kv_arena_ == nullptr) return Result<void>::Ok();
  const uint32_t ctx_cap = (state_ != nullptr) ? state_->max_context_rows() : mtp_arena_rows_;
  if (rows == 0u || rows > ctx_cap || static_cast<uint64_t>(base) + rows > mtp_arena_rows_ ||
      (base % mtp_kpool_) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Qwen4MtpRunner::bind_kv_rows: bad slot range");
  }
  if (base == mtp_slot_base_ && rows == mtp_slot_rows_) return Result<void>::Ok();
  const bool moved = (base != mtp_slot_base_);
  const bool same_base = (base == mtp_slot_base_);
  const uint64_t base64 = static_cast<uint64_t>(base);
  auto at = [](uint16_t* p, uint64_t off) { return reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(p) + off); };
  mtp_qsa_state_.k_cache = at(mtp_arena_views_.k_cache, base64 * mtp_kv_row_bytes_);
  mtp_qsa_state_.v_cache = at(mtp_arena_views_.v_cache, base64 * mtp_kv_row_bytes_);
  mtp_qsa_state_.idx_k_raw = at(mtp_arena_views_.idx_k_raw, base64 * mtp_idx_row_bytes_);
  mtp_qsa_state_.idx_k_pool = at(mtp_arena_views_.idx_k_pool, (base64 / mtp_kpool_) * mtp_idx_row_bytes_);
  if (mtp_arena_views_.idx_k_pool_i8 != nullptr && mtp_idx_hd_ > 0u) {
    const uint64_t pool_off = base64 / mtp_kpool_;
    mtp_qsa_state_.idx_k_pool_i8 = mtp_arena_views_.idx_k_pool_i8 + pool_off * mtp_idx_hd_;
    mtp_qsa_state_.idx_k_pool_scale_fp16 =
        mtp_arena_views_.idx_k_pool_scale_fp16 + pool_off;
  }
  mtp_slot_base_ = base;
  mtp_slot_rows_ = rows;
  // v1.6 T07: same-base trims keep existing built pools (clamped); a moved slot starts zeroed
  // until `load_slot_state` restores that conversation's own per-slot watermark.
  if (same_base) {
    mtp_i8_built_pools_ = std::min(mtp_i8_built_pools_, rows / mtp_kpool_);
  } else {
    mtp_i8_built_pools_ = 0u;
  }
  if (moved) {
    // TreeVerifyGraphKey and HeteroLegacyGraphKey already include `slot_base`, so 2+ active slots
    // peacefully share the 32-way TreeWY / Hetero LRU caches without wiping on slot switches!
    const auto lr = slot_cache_policy_.lookup_or_assign(base);
    active_slot_cache_idx_ = lr.entry_index;
    stats_.slot_graph_cache_hits = slot_cache_policy_.hits();
    stats_.slot_graph_cache_misses = slot_cache_policy_.misses();
    stats_.slot_graph_cache_evictions = slot_cache_policy_.evictions();
    if (lr.hit) {
      graphs_stale_ = cur_slot_graphs().eager_stale;
    } else {
      cur_slot_graphs().clear_recorded();
      graphs_stale_ = true;
      ++graph_invalidations_;
    }
  }
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::copy_kv_rows(uint32_t src_base, uint32_t dst_base, uint32_t n) {
  if (mtp_kv_arena_ == nullptr || allocator_ == nullptr || n == 0u || src_base == dst_base) {
    return Result<void>::Ok();
  }
  if (static_cast<uint64_t>(src_base) + n > mtp_arena_rows_ ||
      static_cast<uint64_t>(dst_base) + n > mtp_arena_rows_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Qwen4MtpRunner::copy_kv_rows: bad range");
  }
  // Forks copy into a disjoint range; slot moves and compaction may overlap (moved in safe pieces).
  const uint64_t pool_rows = (static_cast<uint64_t>(n) + mtp_kpool_ - 1u) / mtp_kpool_;
  auto cp = [&](void* arena, uint64_t row_bytes, uint64_t s_row, uint64_t d_row, uint64_t rows) {
    auto* b = static_cast<uint8_t*>(arena);
    return move_device_bytes(allocator_, b + d_row * row_bytes, b + s_row * row_bytes, rows * row_bytes);
  };
  auto r = cp(mtp_arena_views_.k_cache, mtp_kv_row_bytes_, src_base, dst_base, n);
  if (r.ok()) r = cp(mtp_arena_views_.v_cache, mtp_kv_row_bytes_, src_base, dst_base, n);
  if (r.ok()) r = cp(mtp_arena_views_.idx_k_raw, mtp_idx_row_bytes_, src_base, dst_base, n);
  if (r.ok()) {
    r = cp(mtp_arena_views_.idx_k_pool, mtp_idx_row_bytes_, src_base / mtp_kpool_, dst_base / mtp_kpool_, pool_rows);
  }
  if (r.ok() && mtp_arena_views_.idx_k_pool_i8 != nullptr && mtp_idx_hd_ > 0u) {
    r = cp(mtp_arena_views_.idx_k_pool_i8, mtp_idx_hd_, src_base / mtp_kpool_,
           dst_base / mtp_kpool_, pool_rows);
    if (r.ok()) {
      r = cp(mtp_arena_views_.idx_k_pool_scale_fp16, sizeof(uint16_t), src_base / mtp_kpool_,
             dst_base / mtp_kpool_, pool_rows);
    }
  }
  return r;
}

void Qwen4MtpRunner::clamp_mtp_i8_built_pools(uint32_t max_pos) noexcept {
  const uint32_t cap = max_pos / (mtp_kpool_ > 0u ? mtp_kpool_ : 4u);
  if (mtp_i8_built_pools_ > cap) mtp_i8_built_pools_ = cap;
}

Result<void> Qwen4MtpRunner::ensure_mtp_i8_ready(uint32_t mtp_pos) {
#ifndef ARCJET_ENABLE_GPU
  (void)mtp_pos;
  return Result<void>::Ok();
#else
  if (!mtp_i8_enabled_) return Result<void>::Ok();
  if (!ready_ || ctx_ == nullptr || !ctx_->is_initialized() || modules_ == nullptr) {
    return Result<void>::Ok();
  }
  if (mtp_qsa_state_.idx_k_pool == nullptr || mtp_qsa_state_.idx_k_pool_i8 == nullptr ||
      mtp_qsa_state_.idx_k_pool_scale_fp16 == nullptr || mtp_idx_hd_ == 0u) {
    return Result<void>::Ok();
  }
  const uint32_t pool_begin = std::min<uint32_t>(mtp_pos / mtp_kpool_, mtp_slot_rows_ / mtp_kpool_);
  if (mtp_i8_built_pools_ >= pool_begin) return Result<void>::Ok();
  const uint32_t start = mtp_i8_built_pools_;
  auto cr = ctx_->reset_cmd_list();
  if (!cr.ok()) return cr;
  xe::XeExecContext exec{};
  exec.ctx = ctx_;
  exec.modules = modules_;
  exec.cmd_list = ctx_->primary_cmd_list();
  exec.auto_barrier = true;
  cr = xe::seq::qsa_indexer_k_pool_i8(exec, mtp_qsa_state_.idx_k_pool,
                                      mtp_qsa_state_.idx_k_pool_i8,
                                      mtp_qsa_state_.idx_k_pool_scale_fp16, start,
                                      pool_begin - start, mtp_idx_hd_);
  if (!cr.ok()) return cr;
  cr = ctx_->submit_and_sync();
  if (!cr.ok()) return cr;
  mtp_i8_built_pools_ = pool_begin;
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::ensure_backbone_i8_pools(uint32_t pool_begin) {
#ifndef ARCJET_ENABLE_GPU
  (void)pool_begin;
  return Result<void>::Ok();
#else
  if (pool_begin == 0u || state_ == nullptr || weights_ == nullptr ||
      !state_->qsa_indexer_i8_enabled() || weights_->indexer_n_heads() != 4u ||
      weights_->indexer_head_dim() != 128u) {
    return Result<void>::Ok();
  }
  if (!ready_ || ctx_ == nullptr || !ctx_->is_initialized() || modules_ == nullptr) {
    return Result<void>::Ok();
  }
  auto& built = state_->qsa_i8_built_pools();
  auto& qs_all = state_->qsa_states();
  if (built.size() != qs_all.size()) return Result<void>::Ok();
  bool any = false;
  for (size_t l = 0; l < qs_all.size(); ++l) {
    if (qs_all[l].idx_k_pool_i8 != nullptr && qs_all[l].idx_k_pool != nullptr &&
        built[l] < pool_begin) {
      any = true;
      break;
    }
  }
  if (!any) return Result<void>::Ok();
  auto cr = ctx_->reset_cmd_list();
  if (!cr.ok()) return cr;
  xe::XeExecContext exec{};
  exec.ctx = ctx_;
  exec.modules = modules_;
  exec.cmd_list = ctx_->primary_cmd_list();
  exec.auto_barrier = true;
  const uint32_t idx_hd = weights_->indexer_head_dim();
  for (size_t l = 0; l < qs_all.size(); ++l) {
    auto& qs = qs_all[l];
    if (qs.idx_k_pool_i8 == nullptr || qs.idx_k_pool == nullptr ||
        qs.idx_k_pool_scale_fp16 == nullptr) {
      continue;
    }
    const uint32_t start = built[l];
    if (pool_begin <= start) continue;
    cr = xe::seq::qsa_indexer_k_pool_i8(exec, qs.idx_k_pool, qs.idx_k_pool_i8,
                                        qs.idx_k_pool_scale_fp16, start, pool_begin - start,
                                        idx_hd);
    if (!cr.ok()) return cr;
  }
  cr = ctx_->submit_and_sync();
  if (!cr.ok()) return cr;
  for (size_t l = 0; l < qs_all.size(); ++l) {
    if (qs_all[l].idx_k_pool_i8 != nullptr && built[l] < pool_begin) built[l] = pool_begin;
  }
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::ensure_backbone_i8_pools_at(uint32_t slot_base,
                                                         std::vector<uint32_t>& built,
                                                         uint32_t pool_begin) {
#ifndef ARCJET_ENABLE_GPU
  (void)slot_base;
  (void)built;
  (void)pool_begin;
  return Result<void>::Ok();
#else
  if (pool_begin == 0u || state_ == nullptr || weights_ == nullptr ||
      !state_->qsa_indexer_i8_enabled() || weights_->indexer_n_heads() != 4u ||
      weights_->indexer_head_dim() != 128u) {
    return Result<void>::Ok();
  }
  if (!ready_ || ctx_ == nullptr || !ctx_->is_initialized() || modules_ == nullptr) {
    return Result<void>::Ok();
  }
  const uint32_t L = weights_->config().num_hidden_layers;
  if (built.size() < L) built.assign(L, 0u);
  bool any = false;
  for (uint32_t l = 0u; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) continue;
    const QsaLayerState v = state_->qsa_view_at(l, slot_base);
    if (v.idx_k_pool_i8 != nullptr && v.idx_k_pool != nullptr &&
        v.idx_k_pool_scale_fp16 != nullptr && built[l] < pool_begin) {
      any = true;
      break;
    }
  }
  if (!any) return Result<void>::Ok();
  auto cr = ctx_->reset_cmd_list();
  if (!cr.ok()) return cr;
  xe::XeExecContext exec{};
  exec.ctx = ctx_;
  exec.modules = modules_;
  exec.cmd_list = ctx_->primary_cmd_list();
  exec.auto_barrier = true;
  const uint32_t idx_hd = weights_->indexer_head_dim();
  for (uint32_t l = 0u; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) continue;
    const QsaLayerState v = state_->qsa_view_at(l, slot_base);
    if (v.idx_k_pool_i8 == nullptr || v.idx_k_pool == nullptr ||
        v.idx_k_pool_scale_fp16 == nullptr) {
      continue;
    }
    const uint32_t start = built[l];
    if (pool_begin <= start) continue;
    cr = xe::seq::qsa_indexer_k_pool_i8(exec, v.idx_k_pool, v.idx_k_pool_i8,
                                        v.idx_k_pool_scale_fp16, start, pool_begin - start,
                                        idx_hd);
    if (!cr.ok()) return cr;
  }
  cr = ctx_->submit_and_sync();
  if (!cr.ok()) return cr;
  for (uint32_t l = 0u; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) continue;
    const QsaLayerState v = state_->qsa_view_at(l, slot_base);
    if (v.idx_k_pool_i8 != nullptr && built[l] < pool_begin) built[l] = pool_begin;
  }
  return Result<void>::Ok();
#endif
}

MtpSlotState Qwen4MtpRunner::save_slot_state() const noexcept {
  MtpSlotState st;
  st.seq_len = mtp_seq_len_;
  st.dirty_end = mtp_kv_dirty_end_;
  st.i8_built_pools = mtp_i8_enabled_ ? mtp_i8_built_pools_ : 0u;
  st.hist = prompt_hist_;
  st.valid = true;
  return st;
}

void Qwen4MtpRunner::park_host_state(MtpParkedState* out) {
  if (out == nullptr) return;
  out->adaptive = adaptive_ctrl_;
  out->copy_policy = copy_policy_;
  // v2.0 Speed Track S4: O(1) pointer swap eliminates 3.5-9.5 MiB CPU deep-copy on every park!
  // Preserve runner config/shadow hooks on the swapped-in spare buffer, and clear the spare ONLY
  // when it holds stale indexed tokens so a fresh slot starting next never sees another slot's data.
  out->lookup.swap(lookup_proposer_);
  lookup_proposer_.copy_runtime_hooks_from(out->lookup);
  if (lookup_proposer_.has_indexed_data()) {
    lookup_proposer_.clear();
  }
  out->stats = stats_;
  out->latched_seed64 = latched_req_seed64_;
  out->seed_latched = req_seed_latched_;
  out->last_prompt_is_code_or_tool = last_prompt_is_code_or_tool_;
  out->in_think_phase = in_think_phase_;
  out->ngram_cascade_ema = ngram_cascade_.ema();
  out->dflash2_phase_policy = dflash2_phase_policy_;
  out->dflash2_cur_phase = dflash2_cur_phase_;
  out->dflash2_last_arm_was_dflash2 = dflash2_last_arm_was_dflash2_;
  out->dflash2_saw_think_close = dflash2_saw_think_close_;
  out->valid = true;
}

void Qwen4MtpRunner::unpark_host_state(MtpParkedState& in) {
  if (!in.valid) return;
  adaptive_ctrl_ = in.adaptive;
  adaptive_ctrl_.set_v17_spec_policy(v17_spec_policy_enabled_);
  copy_policy_ = in.copy_policy;
  // v2.0 Speed Track S4: O(1) pointer swap restores parked lookup proposer with zero CPU deep-copy!
  lookup_proposer_.swap(in.lookup);
  lookup_proposer_.inherit_missing_shadow_hooks_from(in.lookup);
  stats_ = in.stats;
  stats_.lookup_index_bytes = lookup_proposer_.memory_bytes();
  stats_.batched_graph_lru_hits = batched_graph_lru_policy_.hits();
  stats_.batched_graph_lru_misses = batched_graph_lru_policy_.misses();
  stats_.batched_graph_lru_evictions = batched_graph_lru_policy_.evictions();
  stats_.batched_graph_dev_invalidations = batched_graph_lru_policy_.dev_invalidations();
  latched_req_seed64_ = in.latched_seed64;
  req_seed_latched_ = in.seed_latched;
  last_prompt_is_code_or_tool_ = in.last_prompt_is_code_or_tool;
  in_think_phase_ = in.in_think_phase;
  ngram_cascade_.set_ema(in.ngram_cascade_ema);
  dflash2_phase_policy_ = in.dflash2_phase_policy;
  dflash2_cur_phase_ = in.dflash2_cur_phase;
  dflash2_last_arm_was_dflash2_ = in.dflash2_last_arm_was_dflash2;
  dflash2_saw_think_close_ = in.dflash2_saw_think_close;
  draft_vocab_tracker_.request_resync();
  draft_bonus_tracker_.request_resync();
}

PromptIngestStats Qwen4MtpRunner::ingest_prompt(const uint32_t* tokens,
                                                size_t count,
                                                bool is_code_or_tool) {
  last_prompt_is_code_or_tool_ = is_code_or_tool;
  in_think_phase_ = false;
  dflash2_saw_think_close_ = false;
  dflash2_phase_policy_.reset();
  dflash2_cur_phase_ = is_code_or_tool ? v19::Dflash2PhasePolicy::StreamPhase::CodeOrTool
                                       : v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse;
  dflash2_last_arm_was_dflash2_ = false;
  if (!cfg_.prompt_lookup) return PromptIngestStats{};
  const PromptIngestStats st =
      lookup_proposer_.ingest_prompt_prefix_delta(tokens, count, is_code_or_tool);
  if (ngram_cascade_enabled_ && tokens != nullptr && count > 0u) {
    ngram_cascade_.sync_history(tokens, count);
  }
  stats_.lookup_index_bytes = lookup_proposer_.memory_bytes();
  stats_.lookup_work_ms = lookup_proposer_.work_ms();
  return st;
}

void Qwen4MtpRunner::log_tree_cache_stats() const noexcept {
  if (mtp_should_log_tree_cache_stats(stats_)) {
    char buf[256];
    format_mtp_tree_cache_telemetry(stats_, buf, sizeof(buf));
    std::fprintf(stderr, "%s\n", buf);
  }
  if (mtp_profile_enabled_ && stats_.total_steps > 0u) {
    const double inv = 1.0 / static_cast<double>(stats_.total_steps);
    std::fprintf(stderr,
                 "[arcjet-mtp-profile] steps=%llu avg_draft=%.2fms avg_verify=%.2fms "
                 "avg_commit=%.2fms total_draft=%.1fms total_verify=%.1fms total_commit=%.1fms "
                 "rec=%.1fms mut=%.2fms\n",
                 static_cast<unsigned long long>(stats_.total_steps), stats_.draft_ms * inv,
                 stats_.verify_ms * inv, stats_.rollback_ms * inv, stats_.draft_ms,
                 stats_.verify_ms, stats_.rollback_ms,
                 stats_.verify_record_ms + stats_.draft_record_ms,
                 stats_.verify_mutate_ms + stats_.draft_mutate_ms);
  }
}

void Qwen4MtpRunner::load_slot_state(const MtpSlotState& st) noexcept {
  draft_vocab_tracker_.request_resync();
  draft_bonus_tracker_.request_resync();
  if (!st.valid) {
    // A fresh range may hold another conversation's old rows: treat the whole slot as dirty so the
    // next reset / restore zeroes all of it, and record that nothing is known yet.
    mtp_seq_len_ = 0u;
    mtp_kv_dirty_end_ = mtp_slot_rows_;
    mtp_i8_built_pools_ = 0u;
    prompt_hist_ = MtpPromptHistory{};
    prompt_hist_.on_failure();
    return;
  }
  mtp_seq_len_ = std::min(st.seq_len, mtp_slot_rows_);
  mtp_kv_dirty_end_ = std::min(st.dirty_end, mtp_slot_rows_);
  mtp_i8_built_pools_ =
      std::min(st.i8_built_pools, std::min(mtp_seq_len_, mtp_slot_rows_) / mtp_kpool_);
  prompt_hist_ = st.hist;
}

void Qwen4MtpRunner::reset_request_state(uint32_t dirty_end, bool clear_lookup) noexcept {
  log_tree_cache_stats();
  mtp_seq_len_ = 0;
  mtp_kv_dirty_end_ = dirty_end;
  latched_req_seed64_ = 0ULL;
  req_seed_latched_ = false;
  in_think_phase_ = false;
  draft_vocab_tracker_.request_resync();
  draft_bonus_tracker_.request_resync();
  if (clear_lookup) {
    last_prompt_is_code_or_tool_ = true;
    lookup_proposer_.clear();
    ngram_cascade_.reset();
  } else {
    lookup_proposer_.reset_work_counters();
  }
  if (eagle3_drafter_.is_loaded()) {
    eagle3_drafter_.reset();
  }
  stats_ = MtpStats{};
  stats_.lookup_index_bytes = lookup_proposer_.memory_bytes();
  stats_.lookup_work_ms = lookup_proposer_.work_ms();
  stats_.draft_head_bytes = draft_head_bytes_;
  stats_.draft_head_rows = (draft_bonus_rows_enabled_ && draft_bonus_tracker_.static_rows() > 0u)
                               ? draft_bonus_tracker_.static_rows()
                               : ((draft_vocab_tracker_.fixed_total_rows() > 0u)
                                      ? draft_vocab_tracker_.static_rows()
                                      : draft_head_.rows);
  stats_.dynamic_draft_vocab_active = 0u;
  stats_.slot_graph_cache_hits = slot_cache_policy_.hits();
  stats_.slot_graph_cache_misses = slot_cache_policy_.misses();
  stats_.slot_graph_cache_evictions = slot_cache_policy_.evictions();
  stats_.batched_graph_lru_hits = batched_graph_lru_policy_.hits();
  stats_.batched_graph_lru_misses = batched_graph_lru_policy_.misses();
  stats_.batched_graph_lru_evictions = batched_graph_lru_policy_.evictions();
  stats_.batched_graph_dev_invalidations = batched_graph_lru_policy_.dev_invalidations();
  refresh_rollback_stats();
  stats_.copy_block_active = copy_block_active_;
  copy_policy_.reset_request();
  adaptive_ctrl_.reset(cfg_.clamped_k());
  stats_.adaptive_v2 = (cfg_.adaptive_k && adaptive_ctrl_.adaptive_v2_active()) ? 1u : 0u;
  wait_dflash2_lazy_copy();
  dflash2_phase_policy_.reset();
  dflash2_cur_phase_ = v19::Dflash2PhasePolicy::StreamPhase::PostThinkProse;
  dflash2_last_arm_was_dflash2_ = false;
  dflash2_saw_think_close_ = false;
  stats_.dflash2_truncations = dflash2_phase_policy_.truncations() + dflash2_sampled_truncations_;
  stats_.dflash2_lazy_flushes = dflash2_lazy_flush_count();
}

namespace {

// Qwen4 draft vocabulary (Basalt MIT list, base tier) for the draft vocabulary head (Ticket 13).
constexpr uint32_t kQwen4DraftVocab[] = {
#include "draft_vocab_qwen4.inc"
};

/// Draft vocabulary ids, sorted and unique, all `< vocab_rows`. Default: the embedded Qwen4 list.
/// `ARCJET_MTP_DRAFT_VOCAB_FILE` overrides it (whitespace/comma-separated decimal ids, `#` comment
/// lines) — kept for (a) the GPU e2e test of ids outside the draft vocabulary on the mini model and
/// (b) re-ranking the list from ARCJet's own traffic. Malformed tokens fail closed; out-of-range
/// and duplicate ids are dropped and counted in a warning.
Result<std::vector<uint32_t>> load_draft_vocab_ids(uint32_t vocab_rows) {
  using R = Result<std::vector<uint32_t>>;
  std::vector<uint32_t> ids;
  size_t dropped_range = 0;
  const char* path = std::getenv("ARCJET_MTP_DRAFT_VOCAB_FILE");
  const bool from_file = (path != nullptr && path[0] != '\0');
  if (from_file) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return R::Err(ErrorCode::INVALID_ARGUMENT, std::string("cannot open ") + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    size_t i = 0;
    while (i < text.size()) {
      const char c = text[i];
      if (c == '#') {  // comment to end of line
        while (i < text.size() && text[i] != '\n') ++i;
      } else if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == ',') {
        ++i;
      } else if (c >= '0' && c <= '9') {
        uint64_t v = 0;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
          v = std::min<uint64_t>(v * 10u + static_cast<uint64_t>(text[i] - '0'), UINT64_C(1) << 40);
          ++i;
        }
        if (v < vocab_rows) {
          ids.push_back(static_cast<uint32_t>(v));
        } else {
          ++dropped_range;
        }
      } else {
        return R::Err(ErrorCode::INVALID_ARGUMENT,
                      std::string("malformed draft vocabulary file ") + path + " at byte " +
                          std::to_string(i));
      }
    }
  } else {
    for (uint32_t v : kQwen4DraftVocab) {
      if (v < vocab_rows) {
        ids.push_back(v);
      } else {
        ++dropped_range;
      }
    }
  }
  const size_t parsed = ids.size();
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  const size_t dropped_dup = parsed - ids.size();
  if (dropped_range > 0u || dropped_dup > 0u) {
    std::fprintf(stderr,
                 "[MTP] WARNING: draft vocabulary (%s): dropped %zu ids >= vocab %u and %zu "
                 "duplicates; %zu ids kept\n",
                 from_file ? path : "embedded", dropped_range, vocab_rows, dropped_dup, ids.size());
  }
  if (ids.empty()) return R::Err(ErrorCode::INVALID_ARGUMENT, "draft vocabulary is empty");
  return R::Ok(std::move(ids));
}

void parallel_for_row_blocks(size_t nb_count, size_t n_threads,
                             const std::function<void(size_t, size_t)>& fn) {
  const size_t per = (nb_count + n_threads - 1u) / n_threads;
  std::vector<std::thread> workers;
  workers.reserve(n_threads);
  for (size_t t = 0; t < n_threads; ++t) {
    const size_t lo = t * per;
    if (lo >= nb_count) break;
    workers.emplace_back(fn, lo, std::min(per, nb_count - lo));
  }
  for (auto& w : workers) w.join();
}

}  // namespace

Result<void> Qwen4MtpRunner::build_draft_head() {
  const xe::QuantMatrixView& lm = weights_->lm_head();
  draft_head_ = lm;
  draft_head_bytes_ = 0;
  draft_vocab_ids_.clear();
  draft_vocab_map_dev_ = nullptr;
  draft_vocab_tracker_ = DynamicDraftVocabTracker{};
  draft_bonus_tracker_ = DynamicDraftBonusTracker{};
  draft_bonus_ids_dev_ = nullptr;
  dyn_vocab_updates_dev_ = nullptr;
  stats_.draft_head_bytes = 0;
  stats_.draft_head_rows = lm.rows;
  stats_.dynamic_draft_vocab_active = 0u;

  dynamic_draft_vocab_enabled_ = !env_flag_is_false(std::getenv("ARCJET_MTP_DYNAMIC_VOCAB"));
  draft_bonus_rows_enabled_ = parse_draft_bonus_rows_env(std::getenv("ARCJET_DRAFT_BONUS_ROWS"));
  if (draft_provider_kind_ != DraftProviderKind::kMtp) {
    // DFlash2 shares the static 40,282-row W4_XE draft head directly with its BM=8 XMX scorer
    // (`fixed_rows == rows`); disable dynamic ring/bonus rows so row indices stay invariant.
    dynamic_draft_vocab_enabled_ = false;
    draft_bonus_rows_enabled_ = false;
  }
  w4_draft_fast_enabled_ = xe::gemv::w4_draft_fast_enabled();

  // Opt-in shortlist; accepted values are documented at `DraftShortlistEnvResult`.
  const char* sl_raw = std::getenv("ARCJET_MTP_SHORTLIST_K");
  const DraftShortlistEnvResult sl_env = parse_draft_shortlist_k_env(sl_raw);
  if (!sl_env.valid) {
    std::fprintf(stderr,
                 "[MTP] WARNING: invalid ARCJET_MTP_SHORTLIST_K='%s' (expected 0, full or a "
                 "positive integer); using the default draft head\n",
                 sl_raw ? sl_raw : "");
  }
  if (sl_env.full_head) {
    std::printf("[MTP] draft head: full lm_head (ARCJET_MTP_SHORTLIST_K=full)\n");
    return Result<void>::Ok();
  }
  const bool shortlist_set = sl_env.shortlist_k > 0u;

  // `sub4` (default): 4-bit copy of the draft vocabulary's rows (picked by measurement, Ticket 13
  // run 2, verification/v11-perf/13_w4_xe_draft_head_ab_run2.log). `full`: the 8-bit head itself
  // (pre-ticket behaviour, escape hatch). Any other value warns and uses `full`.
  const char* mode_env = std::getenv("ARCJET_MTP_DRAFT_HEAD");
  const std::string mode = (mode_env != nullptr && mode_env[0] != '\0') ? mode_env : "sub4";
  if (mode != "sub4") {
    if (mode != "full") {
      std::fprintf(stderr,
                   "[MTP] WARNING: invalid ARCJET_MTP_DRAFT_HEAD='%s' (expected sub4|full); "
                   "using the full 8-bit lm_head for drafting\n",
                   mode.c_str());
    }
    std::printf("[MTP] draft head: full 8-bit lm_head (ARCJET_MTP_DRAFT_HEAD=%s)\n", mode.c_str());
    return Result<void>::Ok();
  }
  const bool is_w8_source = (lm.dtype == ArcjetDType::W8_XE || lm.dtype == ArcjetDType::Q8_0_XE);
  if (const char* why =
          draft_head_source_reject_reason(lm.dtype, lm.scale_word_zp, shortlist_set)) {
    std::printf("[MTP] draft head: full lm_head (%s=%u)\n", why, static_cast<unsigned>(lm.dtype));
    return Result<void>::Ok();
  }
  constexpr size_t kGs4 = 32u;
  const size_t K = lm.cols;
  XeMatrixPlaneLayout src_layout{};
  if (!xe_matrix_plane_layout(lm.dtype, lm.rows, K, lm.group_size, lm.has_zero_point, src_layout)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "draft head: invalid lm_head geometry");
  }

  auto ids = load_draft_vocab_ids(lm.rows);
  if (!ids.ok()) return Result<void>::Err(ids.error(), ids.message());
  const uint32_t wanted_dynamic =
      !is_w8_source ? 0u
                    : (draft_bonus_rows_enabled_
                           ? DynamicDraftBonusTracker::kCapacity
                           : (dynamic_draft_vocab_enabled_ ? kDynamicDraftVocabCap : 0u));
  DraftHeadRows sel = select_draft_head_rows(std::move(ids.value()), lm.rows, sl_env.shortlist_k,
                                             wanted_dynamic);
  if (!sel.ok) {
    std::printf("[MTP] draft head: full lm_head (ARCJET_MTP_SHORTLIST_K=%u cannot hold the special "
                "tokens)\n",
                sl_env.shortlist_k);
    return Result<void>::Ok();
  }
  // An explicit K counts the ring (or bonus rows) too, so a small K runs without them.
  const bool bonus_fits = !shortlist_set || sel.dynamic_rows >= DynamicDraftBonusTracker::kCapacity;
  const bool ring_fits = !shortlist_set || sel.dynamic_rows >= kDynamicDraftVocabCap;
  draft_vocab_ids_ = std::move(sel.ids);
  const uint32_t rows = static_cast<uint32_t>(draft_vocab_ids_.size());
  // Dynamic W4 ring and W8 bonus-row kernels read W8_XE/Q8_0_XE source rows on-GPU; non-W8
  // source heads (e.g. UD-IQ4_XS Q6_K_XE) use the static 40,282-row W4_XE(g32) draft head.
  const bool use_bonus_mode =
      is_w8_source && draft_bonus_rows_enabled_ && bonus_fits &&
      (static_cast<uint64_t>(rows) + DynamicDraftBonusTracker::kCapacity <=
       static_cast<uint64_t>(kMaxVerifyM) * lm.rows);
  draft_bonus_rows_enabled_ = use_bonus_mode;
  uint32_t fixed_rows = rows;
  uint32_t dyn_cap = 0u;
  uint32_t map_rows = rows;
  if (use_bonus_mode) {
    draft_bonus_tracker_.init(lm.rows, draft_vocab_ids_.data(), rows);
    fixed_rows = rows;
    dyn_cap = 0u;
    map_rows = draft_bonus_tracker_.total_logit_rows();  // static_rows + 512
  } else {
    draft_vocab_tracker_.init(
        (is_w8_source && dynamic_draft_vocab_enabled_ && ring_fits) ? lm.rows : rows,
        draft_vocab_ids_.data(), rows);
    if (static_cast<uint64_t>(draft_vocab_tracker_.fixed_total_rows()) >
        static_cast<uint64_t>(kMaxVerifyM) * lm.rows) {
      // Guard small-vocab test models (`verify_logits_{dev,host}_` holds `kMaxVerifyM * lm.rows`
      // floats): fall back to static `rows` (or full `lm_head` if still wider).
      draft_vocab_tracker_.init(rows, draft_vocab_ids_.data(), rows);
    }
    fixed_rows = draft_vocab_tracker_.fixed_total_rows();
    dyn_cap = draft_vocab_tracker_.dynamic_capacity();
    map_rows = fixed_rows;
  }
  if (static_cast<uint64_t>(map_rows) > static_cast<uint64_t>(kMaxVerifyM) * lm.rows) {
    draft_vocab_ids_.clear();
    draft_vocab_tracker_ = DynamicDraftVocabTracker{};
    draft_bonus_tracker_ = DynamicDraftBonusTracker{};
    draft_bonus_rows_enabled_ = false;
    return Result<void>::Ok();
  }

  if (shortlist_set) {
    static_assert(sizeof(xe::gemv::DynamicW4RowUpdate) == 8u,
                  "DynamicW4RowUpdate must match plan_draft_shortlist_memory 8-byte stride");
    const DraftShortlistMemoryPlan mem_plan = plan_draft_shortlist_memory(
        lm.dtype, lm.rows, static_cast<uint32_t>(K), fixed_rows, map_rows,
        use_bonus_mode ? DynamicDraftBonusTracker::kCapacity : 0u, dyn_cap);
    if (!mem_plan.eligible) {
      std::printf(
          "[MTP] draft head: full lm_head (shortlist rejected: %s; arena=%llu B cap=%llu B)\n",
          mem_plan.reject_reason ? mem_plan.reject_reason : "budget",
          static_cast<unsigned long long>(mem_plan.total_arena_bytes),
          static_cast<unsigned long long>(kDraftShortlistMaxArenaBytes));
      draft_vocab_ids_.clear();
      draft_vocab_tracker_ = DynamicDraftVocabTracker{};
      draft_bonus_tracker_ = DynamicDraftBonusTracker{};
      draft_bonus_rows_enabled_ = false;
      return Result<void>::Ok();
    }
  }
  if (sel.dropped > 0u) {
    std::printf("[MTP] draft shortlist: ARCJET_MTP_SHORTLIST_K=%u keeps %u static rows + %u ring "
                "rows and drops %u curated ids (highest ids first, special tokens kept; the list "
                "has no frequency order, so acceptance may fall)\n",
                sl_env.shortlist_k, rows,
                use_bonus_mode ? DynamicDraftBonusTracker::kCapacity : dyn_cap, sel.dropped);
  }

  const auto t0 = std::chrono::steady_clock::now();
  // Size W4_XE planes for fixed_rows (e.g. 41,312 = 40,288 static + 1,024 dynamic for W8_XE, or
  // 40,282 static rows for Q6_K_XE / ARCJET_DRAFT_BONUS_ROWS=1).
  const cpu::XeRowBlockPlanes d4 = cpu::w4_xe_row_block_planes(fixed_rows, K, kGs4, false);
  const uint64_t mat_bytes = cpu::w4_xe_bytes(fixed_rows, K, kGs4, false);
  if (mat_bytes == 0u || d4.p1_per_nb == 0u) {
    draft_vocab_ids_.clear();
    draft_vocab_tracker_ = DynamicDraftVocabTracker{};
    draft_bonus_tracker_ = DynamicDraftBonusTracker{};
    draft_bonus_rows_enabled_ = false;
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "draft head: invalid lm_head geometry");
  }
  const uint64_t map_off = (mat_bytes + 255u) & ~uint64_t{255u};
  const uint64_t bonus_off =
      (map_off + static_cast<uint64_t>(map_rows) * sizeof(uint32_t) + 255u) & ~uint64_t{255u};
  const uint64_t upd_off =
      (bonus_off +
       (use_bonus_mode ? static_cast<uint64_t>(DynamicDraftBonusTracker::kCapacity) * sizeof(uint32_t)
                       : 0ULL) +
       255u) &
      ~uint64_t{255u};
  const uint64_t arena_bytes =
      upd_off + (dyn_cap > 0u
                     ? static_cast<uint64_t>(dyn_cap) * sizeof(xe::gemv::DynamicW4RowUpdate)
                     : 0ULL);

  // ADR-0003 headroom guard runs inside alloc_device_arena; a rejection keeps the full head.
  auto ar = allocator_->alloc_device_arena(arena_bytes);
  if (!ar.ok()) {
    std::printf("[MTP] draft head: full lm_head (draft arena of %llu B rejected: %s)\n",
                static_cast<unsigned long long>(arena_bytes), ar.message().c_str());
    draft_vocab_ids_.clear();
    draft_vocab_tracker_ = DynamicDraftVocabTracker{};
    draft_bonus_tracker_ = DynamicDraftBonusTracker{};
    draft_bonus_rows_enabled_ = false;
    return Result<void>::Ok();
  }
  draft_head_arena_ = ar.value();
  auto* dst = static_cast<uint8_t*>(draft_head_arena_);
  const auto* src = static_cast<const uint8_t*>(lm.data);
  const size_t n_threads =
      std::max<size_t>(1u, std::min<size_t>(16u, std::thread::hardware_concurrency()));

  constexpr size_t kChunkNb = 2048u;
  const size_t src_nb_total = (static_cast<size_t>(lm.rows) + 7u) / 8u;
  const size_t static_nb_total = (static_cast<size_t>(rows) + 7u) / 8u;
  std::vector<uint8_t> h4(mat_bytes, 0u);

  if (is_w8_source) {
    const size_t gs8 = static_cast<size_t>(src_layout.eff_group_size);
    const cpu::XeRowBlockPlanes p8 = cpu::w8_xe_row_block_planes(lm.rows, K, gs8);
    const cpu::XeRowBlockPlanes d8 = cpu::w8_xe_row_block_planes(rows, K, gs8);
    if (p8.p1_per_nb == 0u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "draft head: invalid W8_XE geometry");
    }
    // 1. Gather the listed 8-bit rows into a compact host W8_XE matrix, streaming the source head
    //    in row-block chunks (~35 MB host staging per chunk).
    std::vector<uint8_t> h8_p1(std::min(kChunkNb, src_nb_total) * p8.p1_per_nb);
    std::vector<uint8_t> h8_p2(std::min(kChunkNb, src_nb_total) * p8.p2_per_nb);
    std::vector<uint8_t> g8(cpu::w8_xe_bytes(rows, K, gs8), 0u);
    size_t i0 = 0;
    for (size_t nb0 = 0; nb0 < src_nb_total && i0 < rows; nb0 += kChunkNb) {
      const size_t nbn = std::min(kChunkNb, src_nb_total - nb0);
      size_t i1 = i0;
      while (i1 < rows && draft_vocab_ids_[i1] < (nb0 + nbn) * 8u) ++i1;
      if (i1 == i0) continue;
      auto r = allocator_->download_from_device(h8_p1.data(), src + nb0 * p8.p1_per_nb,
                                                nbn * p8.p1_per_nb);
      if (!r.ok()) return r;
      r = allocator_->download_from_device(h8_p2.data(), src + p8.p2_offset + nb0 * p8.p2_per_nb,
                                           nbn * p8.p2_per_nb);
      if (!r.ok()) return r;
      cpu::gather_w8_xe_rows(h8_p1.data(), h8_p2.data(), nb0, draft_vocab_ids_.data() + i0, i1 - i0,
                             i0, g8.data(), g8.data() + d8.p2_offset, K, gs8);
      i0 = i1;
    }

    // 2. Requantize static blocks to W4_XE g32 inside the fixed_rows planar buffer.
    parallel_for_row_blocks(static_nb_total, n_threads, [&](size_t lo, size_t cnt) {
      cpu::requant_w8_xe_rows_to_w4_xe(g8.data() + lo * d8.p1_per_nb,
                                       g8.data() + d8.p2_offset + lo * d8.p2_per_nb, gs8,
                                       h4.data() + lo * d4.p1_per_nb,
                                       h4.data() + d4.p2_offset + lo * d4.p2_per_nb, nullptr, kGs4,
                                       cnt, K);
    });
  } else {
    // Non-W8 source head (e.g. UD-IQ4_XS Q6_K_XE): stream 8-row-block plane chunks (~27.5 MB
    // host staging for Q6_K_XE), dequantize touched 8-row blocks on-the-fly, and pack selected
    // rows directly into symmetric W4_XE(g32) in parallel across threads!
    const size_t chunk_cap = std::min(kChunkNb, src_nb_total);
    std::array<std::vector<uint8_t>, 4> chunk_bufs{};
    std::array<const uint8_t*, 4> chunk_ptrs{};
    for (uint32_t p = 0u; p < src_layout.n_planes; ++p) {
      chunk_bufs[p].resize(chunk_cap * static_cast<size_t>(src_layout.plane_per_nb[p]));
      chunk_ptrs[p] = chunk_bufs[p].data();
    }
    std::atomic<bool> req_ok{true};
    size_t i0 = 0;
    for (size_t nb0 = 0; nb0 < src_nb_total && i0 < rows; nb0 += kChunkNb) {
      const size_t nbn = std::min(kChunkNb, src_nb_total - nb0);
      size_t i1 = i0;
      while (i1 < rows && draft_vocab_ids_[i1] < (nb0 + nbn) * 8u) ++i1;
      if (i1 == i0) continue;
      for (uint32_t p = 0u; p < src_layout.n_planes; ++p) {
        const size_t pb = static_cast<size_t>(src_layout.plane_per_nb[p]);
        auto r = allocator_->download_from_device(
            chunk_bufs[p].data(), src + src_layout.plane_offset[p] + nb0 * pb, nbn * pb);
        if (!r.ok()) return r;
      }
      const size_t chunk_rows = i1 - i0;
      const size_t per_thr = (chunk_rows + n_threads - 1u) / n_threads;
      std::vector<std::thread> workers;
      workers.reserve(n_threads);
      for (size_t t = 0u; t < n_threads; ++t) {
        const size_t sub_lo = t * per_thr;
        if (sub_lo >= chunk_rows) break;
        const size_t sub_cnt = std::min(per_thr, chunk_rows - sub_lo);
        workers.emplace_back([&, sub_lo, sub_cnt]() {
          if (!requant_xe_chunk_rows_to_w4_xe_sym(
                  lm.dtype, chunk_ptrs.data(), src_layout.n_planes, src_layout.plane_per_nb.data(),
                  nb0, nbn, draft_vocab_ids_.data() + i0 + sub_lo, sub_cnt, i0 + sub_lo, h4.data(),
                  h4.data() + d4.p2_offset, K, src_layout.eff_group_size, lm.has_zero_point)) {
            req_ok.store(false, std::memory_order_relaxed);
          }
        });
      }
      for (auto& w : workers) w.join();
      if (!req_ok.load(std::memory_order_relaxed)) {
        return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                                 "draft head: failed to requantize lm_head rows to W4_XE");
      }
      i0 = i1;
    }
  }
  auto r = allocator_->upload_to_device(dst, h4.data(), h4.size());
  if (!r.ok()) return r;
  draft_vocab_map_dev_ = reinterpret_cast<uint32_t*>(dst + map_off);
  const uint32_t* host_vmap =
      use_bonus_mode ? draft_bonus_tracker_.vocab_map() : draft_vocab_tracker_.vocab_map();
  r = allocator_->upload_to_device(draft_vocab_map_dev_, host_vmap,
                                   static_cast<size_t>(map_rows) * sizeof(uint32_t));
  if (!r.ok()) return r;
  if (use_bonus_mode) {
    draft_bonus_ids_dev_ = reinterpret_cast<uint32_t*>(dst + bonus_off);
    auto r_hb = allocator_->alloc_host_handoff(
        static_cast<uint64_t>(DynamicDraftBonusTracker::kCapacity) * sizeof(uint32_t));
    if (r_hb.ok()) {
      draft_bonus_ids_host_ = static_cast<uint32_t*>(r_hb.value());
      const size_t bonus_bytes =
          static_cast<size_t>(DynamicDraftBonusTracker::kCapacity) * sizeof(uint32_t);
      std::memcpy(draft_bonus_ids_host_, draft_bonus_tracker_.bonus_ids(), bonus_bytes);
      r = allocator_->upload_to_device(draft_bonus_ids_dev_, draft_bonus_ids_host_, bonus_bytes);
      if (!r.ok()) return r;
    } else {
      std::fprintf(stderr,
                   "[MTP] warning: bonus draft-vocab USM_Host staging alloc failed; disabling "
                   "bonus rows\n");
      draft_bonus_ids_dev_ = nullptr;
      draft_bonus_rows_enabled_ = false;
    }
  }
  if (dyn_cap > 0u) {
    dyn_vocab_updates_dev_ = reinterpret_cast<xe::gemv::DynamicW4RowUpdate*>(dst + upd_off);
    auto r_hu = allocator_->alloc_host_handoff(
        static_cast<uint64_t>(dyn_cap) * sizeof(xe::gemv::DynamicW4RowUpdate));
    if (r_hu.ok()) {
      dyn_vocab_updates_host_ = static_cast<xe::gemv::DynamicW4RowUpdate*>(r_hu.value());
      dyn_vocab_scratch_updates_.resize(dyn_cap);
    } else {
      dyn_vocab_updates_dev_ = nullptr;
    }
  }
  allocator_->record_arena_upload_complete(draft_head_arena_);

  draft_head_ = xe::QuantMatrixView{};
  draft_head_.data = draft_head_arena_;
  draft_head_.dtype = ArcjetDType::W4_XE;
  draft_head_.rows = fixed_rows;
  draft_head_.cols = static_cast<uint32_t>(K);
  draft_head_.group_size = static_cast<uint16_t>(kGs4);
  draft_head_.has_zero_point = false;
  draft_head_bytes_ = arena_bytes;
  stats_.draft_head_bytes = draft_head_bytes_;
  stats_.draft_head_rows = rows;  // Active unmasked vocab rows at load time (static_rows)

  // Opt-in blk.40 TwoLevelScreenedHead (`ARCJET_MTP_DRAFT_2LVL=1`, default OFF):
  // slicing the first 16,384 sorted IDs drops 23,898 static draft tokens (including <tool_call>,
  // <think>, <|im_end|>) and all 1,024 dynamic rows, costing -4.3% acceptance on live NAS for
  // only -0.33 ms saved. Default keeps the full 41,312-row W4_XE draft head (zero truncation!).
  draft_two_level_head_.reset();
  std::vector<uint8_t>().swap(draft_two_level_w4_raw_);
  if (draft_two_level_w4_arena_ != nullptr) {
    allocator_->free_device_arena(draft_two_level_w4_arena_);
    draft_two_level_w4_arena_ = nullptr;
  }
  if (draft_two_level_cand_arena_ != nullptr) {
    allocator_->free_device_arena(draft_two_level_cand_arena_);
    draft_two_level_cand_arena_ = nullptr;
    draft_two_level_cand_ids_dev_ = nullptr;
    draft_two_level_cand_logits_dev_ = nullptr;
  }
  xe::gemv::free_two_level_head_device_buffer(allocator_, draft_two_level_dev_);
  xe::gemv::free_two_level_head_gpu_scratch(allocator_, draft_two_level_scratch_);
  const bool want_draft_2lvl = parse_mtp_draft_2lvl_env(std::getenv("ARCJET_MTP_DRAFT_2LVL"), false);
  if (want_draft_2lvl &&
      xe::gemv::lm_head_two_level_backend(xe::gemv::TwoLevelHeadBackend::Auto) !=
          xe::gemv::TwoLevelHeadBackend::Disabled &&
      rows > 0u) {
    const xe::gemv::TwoLevelHeadConfig dcfg = two_level_draft_head_config(rows, static_cast<uint32_t>(K));
    const size_t sub_nb = (static_cast<size_t>(dcfg.V) + 7u) / 8u;
    const size_t sub_p1_bytes = sub_nb * d4.p1_per_nb;
    const size_t sub_p2_bytes = sub_nb * d4.p2_per_nb;
    const uint64_t sub_w4_bytes = static_cast<uint64_t>(sub_p1_bytes) + sub_p2_bytes;
    if (sub_w4_bytes > 0u && sub_p1_bytes <= d4.p2_offset &&
        d4.p2_offset + sub_p2_bytes <= h4.size() &&
        allocator_->check_host_headroom(sub_w4_bytes * 3ULL).ok()) {
      // Repack contiguous Plane 1 [0..sub_nb) + Plane 2 [0..sub_nb) so W4_XE offsets match dcfg.V!
      draft_two_level_w4_raw_.resize(static_cast<size_t>(sub_w4_bytes));
      std::memcpy(draft_two_level_w4_raw_.data(), h4.data(), sub_p1_bytes);
      std::memcpy(draft_two_level_w4_raw_.data() + sub_p1_bytes, h4.data() + d4.p2_offset,
                  sub_p2_bytes);
      auto dhead = std::make_unique<xe::gemv::TwoLevelScreenedHead>();
      xe::gemv::TwoLevelHeadConfig build_cfg = dcfg;
      build_cfg.min_host_headroom_bytes = 0ULL;
      // v1.8 Review 1 (#11): pass subset_ids=nullptr (identity draft rows [0..dcfg.V)) so
      // lm_head_two_level_gpu_f32 scatters to y_dev[row] in-bounds and draft_row_to_token(row)
      // maps it to target vocab ID exactly ONCE without double-remapping!
      auto dr = dhead->build_from_w4_xe(
          draft_two_level_w4_raw_.data(), static_cast<uint16_t>(kGs4), /*has_zero_point=*/false,
          build_cfg, nullptr, 0u, nullptr, /*subset_ids=*/nullptr, /*num_subset_ids=*/0u);
      if (dr.ok()) {
        xe::QuantMatrixView sub_view = draft_head_;
        sub_view.rows = dcfg.V;
        bool sub_view_ready = (dcfg.V == fixed_rows);
        if (!sub_view_ready) {
          auto sa = allocator_->alloc_device_arena(
              std::max<uint64_t>(sub_w4_bytes, 4096ULL), /*zero_fill=*/false);
          if (sa.ok()) {
            draft_two_level_w4_arena_ = sa.value();
            if (allocator_->upload_to_device(draft_two_level_w4_arena_,
                                             draft_two_level_w4_raw_.data(),
                                             draft_two_level_w4_raw_.size())
                    .ok()) {
              allocator_->record_arena_upload_complete(draft_two_level_w4_arena_);
              sub_view.data = draft_two_level_w4_arena_;
              sub_view_ready = true;
            } else {
              allocator_->free_device_arena(draft_two_level_w4_arena_);
              draft_two_level_w4_arena_ = nullptr;
            }
          }
        }
        if (sub_view_ready) {
          (void)xe::gemv::upload_two_level_head_to_device(allocator_, dhead->packed_host(), sub_view,
                                                          draft_two_level_dev_);
          if (draft_two_level_dev_.arena_buf != nullptr) {
            const uint32_t dk1_cap = dcfg.K1 + xe::gemv::kTwoLevelS1Slack;
            if (xe::gemv::alloc_two_level_head_gpu_scratch(
                    allocator_, dcfg.V, static_cast<uint32_t>(K), /*max_m=*/1u, dk1_cap, dcfg.K2,
                    draft_two_level_scratch_)
                    .ok()) {
              auto dca = allocator_->alloc_device_arena(4096ULL, /*zero_fill=*/true);
              if (dca.ok()) {
                draft_two_level_cand_arena_ = dca.value();
                auto* dcb = static_cast<uint8_t*>(draft_two_level_cand_arena_);
                draft_two_level_cand_ids_dev_ = reinterpret_cast<uint32_t*>(dcb);
                draft_two_level_cand_logits_dev_ = reinterpret_cast<float*>(dcb + 1024u);
              } else {
                xe::gemv::free_two_level_head_gpu_scratch(allocator_, draft_two_level_scratch_);
              }
            }
          }
        }
        draft_two_level_head_ = std::move(dhead);
      } else {
        std::vector<uint8_t>().swap(draft_two_level_w4_raw_);
      }
    }
  }
  draft_root_logits_scratch_.reserve(draft_head_logit_rows());

  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[MTP] draft head: mode=sub4 W4_XE g32 rows=%u (+%u dynamic -> %u fixed)/%u "
              "bytes=%llu (%.2f MB; src head dtype=%u %.2f MB) built in %.1f ms (%zu threads); "
              "verify keeps full exact lm_head\n",
              rows, dyn_cap, fixed_rows, lm.rows, static_cast<unsigned long long>(arena_bytes),
              static_cast<double>(arena_bytes) / 1e6, static_cast<unsigned>(lm.dtype),
              static_cast<double>(src_layout.total_bytes) / 1e6, ms, n_threads);
  std::fflush(stdout);
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::record_dyn_vocab_update_graph() {
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const uint32_t dyn_cap = draft_vocab_tracker_.dynamic_capacity();
  if (dyn_cap == 0u || dyn_vocab_updates_dev_ == nullptr || dyn_vocab_updates_host_ == nullptr ||
      draft_vocab_map_dev_ == nullptr) {
    return Result<void>::Ok();
  }
  auto r = ensure_mutable_cl(dyn_vocab_update_graph_);
  if (!r.ok()) return r;
  auto& cl = dyn_vocab_update_graph_.cl;
  if (!cl.is_mutable()) return Result<void>::Ok();
  r = cl.reset();
  if (!r.ok()) return r;
  cl.reserve_mutable_patches(4u);

  r = cl.append_memcpy(dyn_vocab_updates_dev_, dyn_vocab_updates_host_,
                       static_cast<size_t>(dyn_cap) * sizeof(xe::gemv::DynamicW4RowUpdate));
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  xe::XeExecContext exec_nb{};
  exec_nb.ctx = ctx_;
  exec_nb.modules = modules_;
  exec_nb.cmd_list = cl.raw_cmd_list();
  exec_nb.auto_barrier = false;

  xe::gemv::TokenSelectMutablePatcher patcher{};
  patcher.user = &cl;
  patcher.next_cmd_id = &cmdlist_next_id_cb;
  patcher.register_u32 = &cmdlist_reg_u32_cb;
  patcher.num_updates = &patched_dyn_vocab_num_updates_;

  r = xe::gemv::token_select_update_dynamic_w4_rows(
      exec_nb, weights_->lm_head(), draft_head_, draft_vocab_map_dev_, dyn_vocab_updates_dev_,
      patched_dyn_vocab_num_updates_, dyn_cap, &patcher);
  if (!r.ok()) return r;
  r = cl.close();
  if (!r.ok()) return r;
  dyn_vocab_update_graph_.recorded = true;
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::sync_dynamic_draft_vocab_gpu(uint32_t cur_token) {
  // When opt-in 16,384-row GPU 2LVL draft head is active, dynamic ring rows [40288..41311] are
  // never read; skip synchronous GPU dynamic-vocab update submits!
  if (draft_two_level_gpu_active()) {
    return Result<void>::Ok();
  }
  if (draft_bonus_rows_enabled_ && draft_bonus_ids_dev_ != nullptr &&
      draft_vocab_map_dev_ != nullptr && draft_bonus_tracker_.static_rows() > 0u) {
    const auto& hist = state_->token_history();
    bool rewound = false;
    const bool changed = draft_bonus_tracker_.sync_history(
        hist.data(), hist.size(), mtp_slot_base_, &rewound, cur_token);
    stats_.draft_head_rows =
        draft_bonus_tracker_.static_rows() + draft_bonus_tracker_.active_bonus_count();
    stats_.dynamic_draft_vocab_active = draft_bonus_tracker_.active_bonus_count();
    if (!changed) return Result<void>::Ok();
    if (draft_bonus_ids_host_ == nullptr) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                               "sync_dynamic_draft_vocab_gpu: missing USM_Host bonus staging buffer");
    }
    const size_t bytes =
        static_cast<size_t>(DynamicDraftBonusTracker::kCapacity) * sizeof(uint32_t);
    // Stage through the pre-allocated USM_Host buffer (CODING_STANDARDS §1.1: no pageable heap
    // pointers in steady-state H2D uploads).
    std::memcpy(draft_bonus_ids_host_, draft_bonus_tracker_.bonus_ids(), bytes);
    auto r = allocator_->upload_to_device(draft_bonus_ids_dev_, draft_bonus_ids_host_, bytes);
    if (!r.ok()) return r;
    return allocator_->upload_to_device(draft_vocab_map_dev_ + draft_bonus_tracker_.static_rows(),
                                        draft_bonus_ids_host_, bytes);
  }
  const uint32_t dyn_cap = draft_vocab_tracker_.dynamic_capacity();
  if (dyn_cap == 0u || dyn_vocab_updates_dev_ == nullptr || dyn_vocab_updates_host_ == nullptr ||
      draft_vocab_map_dev_ == nullptr || dyn_vocab_scratch_updates_.size() < dyn_cap) {
    return Result<void>::Ok();
  }
  const auto& hist = state_->token_history();
  bool rewound = false;
  const uint32_t n_up = draft_vocab_tracker_.sync_history(
      hist.data(), hist.size(), mtp_slot_base_, dyn_vocab_scratch_updates_.data(), dyn_cap,
      &rewound, cur_token);
  stats_.draft_head_rows = draft_vocab_tracker_.active_vocab_rows();
  stats_.dynamic_draft_vocab_active = draft_vocab_tracker_.active_dynamic_count();
  if (n_up == 0u) return Result<void>::Ok();

  for (uint32_t i = 0u; i < n_up; ++i) {
    dyn_vocab_updates_host_[i] = {dyn_vocab_scratch_updates_[i].dst_row,
                                  dyn_vocab_scratch_updates_[i].token_id};
  }
#ifdef ARCJET_ENABLE_GPU
  if (dyn_vocab_update_graph_.recorded && dyn_vocab_update_graph_.cl.is_mutable()) {
    patched_dyn_vocab_num_updates_ = n_up;
    auto r = dyn_vocab_update_graph_.cl.commit_mutable_updates();
    if (!r.ok()) return r;
    return dyn_vocab_update_graph_.cl.execute_sync();
  }
  auto r = mtp_cl_.reset();
  if (!r.ok()) return r;
  r = mtp_cl_.append_memcpy(dyn_vocab_updates_dev_, dyn_vocab_updates_host_,
                            static_cast<size_t>(n_up) * sizeof(xe::gemv::DynamicW4RowUpdate));
  if (!r.ok()) return r;
  r = mtp_cl_.append_barrier();
  if (!r.ok()) return r;
  xe::XeExecContext exec{};
  exec.ctx = ctx_;
  exec.modules = modules_;
  exec.cmd_list = mtp_cl_.raw_cmd_list();
  exec.auto_barrier = true;
  r = xe::gemv::token_select_update_dynamic_w4_rows(
      exec, weights_->lm_head(), draft_head_, draft_vocab_map_dev_, dyn_vocab_updates_dev_, n_up);
  if (!r.ok()) return r;
  r = mtp_cl_.close();
  if (!r.ok()) return r;
  return mtp_cl_.execute_sync();
#else
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::draft_head_matvec(const xe::XeExecContext& exec,
                                               float* y_dev) const {
  // v1.8 T08 (Req 3) + Review 1 (#11): Screened TwoLevelScreenedHead for blk.40 draft
  // (`MTP_SCREEN_V=16384`, `K1=512`, `K2=32`) using dedicated draft candidate scratch and
  // identity row indices `[0..dv)` matching `draft_head_logit_rows()`.
  if (draft_two_level_gpu_active()) {
    const uint32_t dv = draft_two_level_dev_.view.V;
    const uint32_t k1 = std::min<uint32_t>(dv, xe::gemv::kTwoLevelDraftK1);
    const uint32_t k2 = std::min<uint32_t>(dv, xe::gemv::kTwoLevelDraftK2);
    return xe::gemv::lm_head_two_level_gpu_f32(
        exec, draft_two_level_dev_.view, state_->mixed_dev, 1u, k1, k2,
        const_cast<xe::gemv::TwoLevelHeadGpuScratch&>(draft_two_level_scratch_),
        draft_two_level_cand_ids_dev_, draft_two_level_cand_logits_dev_, nullptr, nullptr, y_dev,
        dv);
  }
  if (draft_bonus_rows_enabled_ && draft_bonus_ids_dev_ != nullptr &&
      draft_head_.dtype == ArcjetDType::W4_XE &&
      (weights_->lm_head().dtype == ArcjetDType::W8_XE ||
       weights_->lm_head().dtype == ArcjetDType::Q8_0_XE)) {
    return xe::gemv::draft_head_with_bonus_f32(exec, draft_head_, weights_->lm_head(),
                                              state_->mixed_dev, draft_bonus_ids_dev_,
                                              DynamicDraftBonusTracker::kCapacity, y_dev);
  }
  if (w4_draft_fast_enabled_ && draft_head_.dtype == ArcjetDType::W4_XE) {
    return xe::gemv::draft_head_w4_fast_f32(exec, draft_head_, state_->mixed_dev, y_dev);
  }
  // Tall W4 GEMV: in-model sub4 draft lm_head 0.86-0.88 ms/token vs 1.06-1.08 with the default
  // gemv_sg8_w4_xe (verification/v11-perf/13_hardening_gemv_ab_zeinfo.log). Falls back to
  // matvec_f32 for the 8-bit `full` head.
  // v15 T02: draft-only tall W4_XE kernel (same geometry & bit-identical arithmetic to
  // gemv_sg8_w4_xe_rb4_v2; only the activation/nibble loads change). ARCJET_MTP_DRAFT_GEMV=0
  // disables.
  if (!env_flag_is_false(std::getenv("ARCJET_MTP_DRAFT_GEMV")) &&
      xe::mtp::draft_w4_gemv_supported(draft_head_)) {
    return xe::mtp::draft_head_w4_matvec_f32(exec, draft_head_, state_->mixed_dev, y_dev);
  }
  return xe::gemv::matvec_f32_tall(exec, draft_head_, state_->mixed_dev, y_dev);
}

uint32_t Qwen4MtpRunner::active_draft_k(uint32_t max_rem) noexcept {
  const uint32_t ctx = state_ ? state_->seq_len() : 0u;
  uint32_t req_k = cfg_.adaptive_k ? adaptive_ctrl_.current_k() : cfg_.clamped_k();
  if (max_rem <= 1u) return 0u;
  if (cfg_.adaptive_k) {
    if (req_k == 0u) {
      // Ticket 04: parked at K=0 (plain decode). Run a periodic K=1 probe so a change in
      // acceptance (new phase / tool result) can bring MTP back without waiting for request end.
      if (!adaptive_ctrl_.should_probe_from_zero(ctx)) return 0u;
      req_k = 1u;
    }
    // Ticket 04: long-context cap (default K <= 3 at/above 64K until Ticket 03 lands).
    req_k = std::min(req_k, adaptive_ctrl_.effective_max_k(ctx));
  }
  req_k = std::min(req_k, max_rem - 1u);
  if (hybrid_spec_enabled_ && moe_spec_budget_ > 0u && req_k > 1u) {
    const uint32_t est_unique = 8u + 6u * req_k;
    req_k = hybrid_spec_trim_draft_k(req_k, est_unique, moe_spec_budget_);
  }
  return req_k;
}

HcFusedDownMode hc_fused_down_mode(const HcLayerWeights& hc,
                                   uint32_t M,
                                   bool with_inject,
                                   uint32_t hc_lowrank,
                                   uint32_t hc_count) noexcept {
  if (M < 1u || M > xe::seq::kDeltaNetTapeMaxRows || hc_lowrank == 0u || hc_count == 0u) {
    return HcFusedDownMode::kUnfused;
  }
  const xe::QuantMatrixView& w_dn = hc.fused_down_inject ? hc.w_down_inject : hc.w_down;
  if (w_dn.data == nullptr) return HcFusedDownMode::kUnfused;
  const bool sep_inject = with_inject && !hc.fused_down_inject;
  bool geometry_ok = false;
  if (sep_inject) {
    geometry_ok = (hc.w_inject.dtype == ArcjetDType::FP16_XE && hc.w_inject.data != nullptr &&
                   hc.w_inject.rows == hc_count && hc.w_inject.cols == w_dn.cols &&
                   (hc_lowrank & 7u) == 0u && w_dn.rows >= hc_lowrank);
  } else {
    const uint32_t expected_rows = with_inject ? (hc_lowrank + hc_count) : hc_lowrank;
    geometry_ok = (w_dn.rows >= expected_rows);
  }
  if (!geometry_ok) return HcFusedDownMode::kUnfused;
  const auto eff_gs = [](const xe::QuantMatrixView& w) noexcept -> uint16_t {
    return (w.dtype == ArcjetDType::Q8_0_XE || w.group_size == 0u) ? 32u : w.group_size;
  };
  if (w_dn.dtype == ArcjetDType::W4_XE && eff_gs(w_dn) == 32u) {
    return HcFusedDownMode::kW4G32Fp16Inj;
  }
  if ((w_dn.dtype == ArcjetDType::W8_XE || w_dn.dtype == ArcjetDType::Q8_0_XE) &&
      eff_gs(w_dn) == 32u) {
    return HcFusedDownMode::kW8G32Fp16Inj;
  }
  if (w_dn.dtype == ArcjetDType::Q5_K_XE) {
    return HcFusedDownMode::kQ5KXe;
  }
  if (M <= 5u && !sep_inject && w_dn.dtype != ArcjetDType::FP32 &&
      w_dn.dtype != ArcjetDType::W6_XE && w_dn.dtype != ArcjetDType::W5_XE) {
    return HcFusedDownMode::kLegacySmallM;
  }
  return HcFusedDownMode::kUnfused;
}

HcFusedUpMode hc_fused_up_mode(const HcLayerWeights& hc,
                               uint32_t M,
                               uint32_t hidden_size,
                               uint32_t hc_count) noexcept {
  if (M < 1u || M > xe::seq::kDeltaNetTapeMaxRows) return HcFusedUpMode::kUnfused;
  const xe::QuantMatrixView& w_up = hc.w_up;
  if (w_up.data == nullptr || (hidden_size & 7u) != 0u || hc_count == 0u || hc_count > 8u ||
      w_up.rows != hc_count * hidden_size) {
    return HcFusedUpMode::kUnfused;
  }
  const uint16_t eff_gs =
      (w_up.dtype == ArcjetDType::Q8_0_XE || w_up.group_size == 0u) ? 32u : w_up.group_size;
  if (w_up.dtype == ArcjetDType::W4_XE && eff_gs == 32u) return HcFusedUpMode::kW4G32;
  if ((w_up.dtype == ArcjetDType::W8_XE || w_up.dtype == ArcjetDType::Q8_0_XE) && eff_gs == 32u) {
    return HcFusedUpMode::kW8G32;
  }
  if (w_up.dtype == ArcjetDType::Q5_K_XE) return HcFusedUpMode::kQ5KXe;
  if (w_up.dtype == ArcjetDType::Q6_K_XE) return HcFusedUpMode::kQ6KXe;
  if (M <= 5u && w_up.dtype != ArcjetDType::FP32 && w_up.dtype != ArcjetDType::W6_XE &&
      w_up.dtype != ArcjetDType::W5_XE) {
    return HcFusedUpMode::kLegacySmallM;
  }
  return HcFusedUpMode::kUnfused;
}

HcFusedSmallMMode hc_fused_small_m_mode(const HcLayerWeights& hc,
                                        uint32_t M,
                                        bool with_inject) noexcept {
  if (M < 1u || M > xe::seq::kDeltaNetTapeMaxRows) return HcFusedSmallMMode::kUnfused;
  const xe::QuantMatrixView& w_dn = hc.fused_down_inject ? hc.w_down_inject : hc.w_down;
  const xe::QuantMatrixView& w_up = hc.w_up;
  const bool inject_ok = !with_inject || hc.fused_down_inject ||
                         (hc.w_inject.dtype == ArcjetDType::FP16_XE && hc.w_inject.data != nullptr);
  const auto eff_gs = [](const xe::QuantMatrixView& w) noexcept -> uint16_t {
    return (w.dtype == ArcjetDType::Q8_0_XE || w.group_size == 0u) ? 32u : w.group_size;
  };
  if (inject_ok && w_dn.dtype == ArcjetDType::W4_XE && w_up.dtype == ArcjetDType::W4_XE &&
      eff_gs(w_dn) == 32u && eff_gs(w_up) == 32u) {
    return HcFusedSmallMMode::kW4G32Fp16Inj;
  }
  if (inject_ok &&
      (w_dn.dtype == ArcjetDType::W8_XE || w_dn.dtype == ArcjetDType::Q8_0_XE) &&
      (w_up.dtype == ArcjetDType::W8_XE || w_up.dtype == ArcjetDType::Q8_0_XE) &&
      eff_gs(w_dn) == 32u && eff_gs(w_up) == 32u) {
    return HcFusedSmallMMode::kW8G32Fp16Inj;
  }
  if (M <= 5u && (hc.fused_down_inject || !with_inject) &&
      w_dn.dtype != ArcjetDType::FP32 && w_dn.dtype != ArcjetDType::W6_XE &&
      w_dn.dtype != ArcjetDType::W5_XE && w_up.dtype != ArcjetDType::FP32 &&
      w_up.dtype != ArcjetDType::W6_XE && w_up.dtype != ArcjetDType::W5_XE) {
    return HcFusedSmallMMode::kLegacySmallM;
  }
  return HcFusedSmallMMode::kUnfused;
}

xe::mtp::VerifyLinearRoute resolve_verify_linear_route(
    const xe::QuantMatrixView& W,
    uint32_t M,
    bool is_router,
    const xe::mtp::VerifyDispatchOptions& opts) noexcept {
  return xe::mtp::plan_verify_linear_route(W, M, is_router, opts);
}

bool verify_tape_supports_rows(MtpRollbackMode mode, uint32_t M) noexcept {
  return mode == MtpRollbackMode::kPingPongTape && M >= 1u && M <= xe::seq::kDeltaNetTapeMaxRows;
}

uint32_t safe_speculative_verify_budget(uint32_t slot_base,
                                        uint32_t slot_rows,
                                        uint32_t seq_len,
                                        uint32_t pool_rows,
                                        uint32_t requested_m) noexcept {
  return clamp_speculative_verify_rows(slot_base, slot_rows, seq_len, pool_rows, requested_m);
}

bool parse_treewy_env(const char* raw, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_TREEWY", raw, default_val, warned);
}

bool parse_hcw_lazy_env(const char* raw, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_HCW_LAZY", raw, default_val, warned);
}

bool parse_qsa_skip_env(const char* raw, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_QSA_SKIP", raw, default_val, warned);
}

bool parse_tree_linear_fast_env(const char* raw, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_TREE_LINEAR_FAST", raw, default_val, warned);
}

bool parse_mtp_profile_env(const char* raw, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_MTP_PROFILE", raw, default_val, warned);
}

bool parse_mtp_draft_2lvl_env(const char* raw, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_MTP_DRAFT_2LVL", raw, default_val, warned);
}

QsaSkipDecision plan_qsa_skip(uint32_t pos0,
                              uint32_t B,
                              uint32_t budget,
                              uint32_t max_seq_len,
                              bool qsa_skip_env_enabled,
                              bool include_tree_pools) noexcept {
  QsaSkipDecision d{};
  if (qsa_skip_env_enabled && xe::seq::qsa_skip_indexer(pos0, B, budget)) {
    d.skip_idx_q_and_score = true;
    d.skip_idx_k_proj = (max_seq_len > 0u && max_seq_len <= budget);
    d.use_compact_arg = 0u;
    return d;
  }
  d.skip_idx_q_and_score = false;
  d.skip_idx_k_proj = false;
  d.use_compact_arg = include_tree_pools ? 2u : 1u;
  return d;
}

bool treewy_runtime_eligible(bool env_enabled,
                             bool deltanet_bf16,
                             MtpRollbackMode rollback_mode,
                             KvQuantMode kv_quant,
                             uint32_t head_k_dim,
                             uint32_t head_v_dim) noexcept {
  return env_enabled && !deltanet_bf16 && rollback_mode == MtpRollbackMode::kPingPongTape &&
         kv_quant == KvQuantMode::Q8G32 &&
         xe::seq::deltanet_tree_wy_supported(xe::seq::kDeltaNetTapeMaxRows, head_k_dim, head_v_dim);
}

bool v18_cascade_step_eligible(bool treewy_enabled,
                               uint32_t max_rem,
                               bool constraint_active,
                               uint32_t pos0,
                               uint32_t indexer_budget,
                               bool qsa_i8_enabled,
                               bool sampled,
                               float min_p,
                               uint32_t top_k) noexcept {
  if (!treewy_enabled || max_rem <= 1u || constraint_active) return false;
  if (sampled) {
    if (min_p > 0.0f) return false;
    if (top_k == 0u || top_k > xe::gemv::kTwoLevelDefaultK2Sampled) return false;
  }
  // If any candidate tree node crosses indexer_budget, TreeWY QSA scoring requires INT8 pools.
  const uint32_t max_b = std::min<uint32_t>(max_rem, kMaxTreeNodes);
  if (!xe::seq::qsa_skip_indexer(pos0, max_b, indexer_budget) && !qsa_i8_enabled) {
    return false;
  }
  return true;
}

uint32_t eagle3_linear_prefix_len(const HybridCandidateTree& tree) noexcept {
  if (tree.active_b == 0u) return 0u;
  uint32_t lin_n = 1u;
  while (lin_n < tree.active_b &&
         tree.parent[lin_n] == static_cast<int8_t>(lin_n - 1u)) {
    ++lin_n;
  }
  return lin_n;
}

bool tree_is_linear_chain(const HybridCandidateTree& tree) noexcept {
  if (tree.active_b < 2u || tree.active_b > kMaxTreeNodes) return false;
  if (tree.parent[0] != -1) return false;
  for (uint32_t i = 1u; i < tree.active_b; ++i) {
    if (tree.parent[i] != static_cast<int8_t>(i - 1u)) return false;
  }
  return true;
}

bool v18_cascade_should_use_linear_verify(const HybridCandidateTree& tree,
                                          bool eagle3_active,
                                          bool sampled,
                                          uint32_t verify_rows_cap,
                                          uint32_t verify_topk_cap,
                                          bool env_linear_fast_enabled) noexcept {
  if (!env_linear_fast_enabled || eagle3_active) return false;
  if (!tree_is_linear_chain(tree)) return false;
  if (tree.active_b > verify_rows_cap) return false;
  if (sampled && tree.active_b > verify_topk_cap) return false;
  return true;
}

bool eagle3_decision_diverges_from_linear_prefix(const TreeVerifyDecision& dec,
                                                 uint32_t submitted_lin_n) noexcept {
  if (dec.commit_n > submitted_lin_n) return true;
  for (uint32_t i = 0u; i < dec.commit_n && i < dec.path_nodes.size(); ++i) {
    if (dec.path_nodes[i] != i) return true;
  }
  return false;
}

uint32_t two_level_head_k2_for_mode(bool is_greedy, uint32_t requested_top_k) noexcept {
  if (is_greedy) return xe::gemv::kTwoLevelDefaultK2Greedy;
  (void)requested_top_k;
  return xe::gemv::kTwoLevelDefaultK2Sampled;
}

xe::gemv::TwoLevelHeadConfig two_level_draft_head_config(uint32_t vocab_rows,
                                                         uint32_t hidden_size,
                                                         uint32_t top_outl) noexcept {
  xe::gemv::TwoLevelHeadConfig cfg{};
  const uint32_t v_eff = std::min<uint32_t>(vocab_rows, xe::gemv::kTwoLevelDraftScreenV);
  cfg.V = v_eff;
  cfg.H = hidden_size;
  cfg.K1 = std::min<uint32_t>(v_eff, xe::gemv::kTwoLevelDraftK1);
  cfg.K2 = std::min<uint32_t>(v_eff, xe::gemv::kTwoLevelDraftK2);
  cfg.max_k2 = cfg.K2;
  cfg.top_outl = std::min<uint32_t>(hidden_size, top_outl);
  cfg.max_m = 4u;
  cfg.build_gpu_plane = true;
  return cfg;
}

Result<void> score_verify_rows_two_level_cpu(const xe::gemv::TwoLevelScreenedHead& head,
                                             const float* X_rows,
                                             uint32_t M,
                                             bool is_greedy,
                                             const uint32_t* forced_row_ids,
                                             uint32_t* argmax_out,
                                             xe::gemv::TokenSelectTopKOutput* topk_out) {
  if (!head.is_initialized() || X_rows == nullptr) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "score_verify_rows_two_level_cpu: uninitialized head or null X");
  }
  if (M == 0u) return Result<void>::Ok();
  if (M > xe::gemv::kTwoLevelMaxM) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "score_verify_rows_two_level_cpu: M exceeds kTwoLevelMaxM");
  }

  const uint32_t V = head.config().V;
  const uint32_t k2 = std::min<uint32_t>(two_level_head_k2_for_mode(is_greedy, 0u), V);
  const uint32_t k1 = std::min<uint32_t>(head.config().K1, V);

  std::array<uint32_t, xe::gemv::kTwoLevelMaxM> local_argmax{};
  std::array<float, xe::gemv::kTwoLevelMaxM> local_logits{};
  std::array<uint32_t, xe::gemv::kTwoLevelMaxM> local_counts{};
  std::array<xe::gemv::TwoLevelHeadCandidate,
             xe::gemv::kTwoLevelMaxM * xe::gemv::kTwoLevelMaxK2>
      local_topk{};

  xe::gemv::TwoLevelHeadCpuOutput out{};
  out.argmax_ids = (argmax_out != nullptr) ? argmax_out : local_argmax.data();
  out.argmax_logits = local_logits.data();
  if (topk_out != nullptr) {
    out.topk = local_topk.data();
    out.topk_counts = local_counts.data();
    out.topk_stride = xe::gemv::kTwoLevelMaxK2;
  }

  xe::gemv::TwoLevelHeadRunOptions ropts{};
  ropts.k1_override = k1;
  ropts.k2_override = k2;
  ropts.forced_row_ids = forced_row_ids;

  auto r = head.score_cpu_tmac(X_rows, M, out, ropts);
  if (!r.ok()) return r;

  if (topk_out != nullptr) {
    for (uint32_t m = 0u; m < M; ++m) {
      auto& dst = topk_out[m];
      dst = xe::gemv::TokenSelectTopKOutput{};
      const uint32_t cnt = std::min<uint32_t>(local_counts[m], xe::gemv::kTokenSelectMaxTopK);
      dst.header.count = cnt;
      for (uint32_t k = 0u; k < cnt; ++k) {
        const auto& c = local_topk[m * xe::gemv::kTwoLevelMaxK2 + k];
        dst.candidates[k].id = c.token_id;
        dst.candidates[k].logit = c.logit;
      }
    }
  }
  return Result<void>::Ok();
}

std::array<uint32_t, 3> resolve_eagle3_tap_layers(uint32_t num_hidden_layers,
                                                  const Eagle3HeaderInfo* hdr) noexcept {
  if (num_hidden_layers == 0u) return {0u, 0u, 0u};
  if (hdr != nullptr) {
    const auto a = hdr->aux_layers_1based;
    if (a[0] >= 1u && a[0] < a[1] && a[1] < a[2] && a[2] <= num_hidden_layers) {
      return {a[0] - 1u, a[1] - 1u, a[2] - 1u};
    }
  }
  if (num_hidden_layers == 40u) {
    return {1u, 19u, 37u};  // Canonical Qwen4-35B-A3B EAGLE-3 v5 0-indexed tap layers
  }
  const uint32_t last = num_hidden_layers - 1u;
  const uint32_t t0 = std::min<uint32_t>(1u, last);
  const uint32_t t1 = std::min<uint32_t>(std::max<uint32_t>(t0, num_hidden_layers / 2u - 1u), last);
  const uint32_t t2 =
      std::min<uint32_t>(std::max<uint32_t>(t1, (num_hidden_layers >= 3u) ? (num_hidden_layers - 3u) : last),
                         last);
  return {t0, t1, t2};
}

bool parse_ngram_cascade_env(const char* raw, bool default_val) noexcept {
  static std::atomic<bool> warned{false};
  return parse_t53_bool_env("ARCJET_NGRAM_CASCADE", raw, default_val, warned);
}

HybridCandidateTree draft_tree_proposal_to_hybrid(const DraftTreeProposal& prop,
                                                  uint32_t max_rem) noexcept {
  HybridCandidateTree out{};
  const uint32_t cap = std::min<uint32_t>(
      std::min<uint32_t>(prop.active_b, kMaxTreeNodes),
      std::max<uint32_t>(1u, std::min<uint32_t>(max_rem, kMaxTreeNodes)));
  if (cap == 0u || prop.active_b == 0u) return out;

  out.active_b = cap;
  out.padded_b = cap;
  out.is_tree = prop.is_tree && (cap > 1u);
  out.linear_k = (cap > 0u) ? (cap - 1u) : 0u;

  for (uint32_t i = 0u; i < kMaxTreeNodes; ++i) {
    out.parent[i] = -1;
    out.depth[i] = 0u;
    out.ancestor_mask[i] = 0u;
    out.num_children[i] = 0u;
    out.source[i] = TreeNodeSource::kRoot;
  }

  for (uint32_t i = 0u; i < cap; ++i) {
    out.tokens[i] = prop.tokens[i];
    if (i == 0u) {
      out.parent[0] = -1;
      out.depth[0] = 0u;
      out.ancestor_mask[0] = 1u;
      out.source[0] = TreeNodeSource::kRoot;
    } else {
      const int8_t p = prop.parent[i];
      const uint32_t up = (p >= 0 && static_cast<uint32_t>(p) < i) ? static_cast<uint32_t>(p) : 0u;
      out.parent[i] = static_cast<int8_t>(up);
      out.depth[i] = static_cast<uint8_t>(out.depth[up] + 1u);
      out.ancestor_mask[i] = static_cast<uint16_t>(out.ancestor_mask[up] | (1u << i));
      if (out.num_children[up] < 4u) {
        out.children[up][out.num_children[up]++] = static_cast<uint8_t>(i);
      }
      switch (prop.source[i]) {
        case DraftNodeSource::kRoot:
          out.source[i] = TreeNodeSource::kRoot;
          break;
        case DraftNodeSource::kMtpPrimary:
        case DraftNodeSource::kEaglePrimary:
          out.source[i] = TreeNodeSource::kMtpPrimary;
          break;
        case DraftNodeSource::kEagleSecondary:
          out.source[i] = TreeNodeSource::kMtpSecondary;
          out.has_secondary_branch = true;
          break;
        case DraftNodeSource::kNgramGraft:
          out.source[i] = TreeNodeSource::kSuffix;
          out.has_suffix_branch = true;
          break;
      }
    }
  }
  pack_tree_topology_into(out, out.packed_topo);
  return out;
}

Result<void> propose_v18_cascade_tree_into(const V18CascadeContext& ctx,
                                           NgramCascade& cascade,
                                           Eagle3CpuDrafter* eagle3,
                                           const V18CascadeCallbacks& cbs,
                                           V18CascadeResult& out) {
  out.stage = NgramStage::kNone;
  out.used_eagle3 = false;
  out.used_blk40_fallback = false;
  out.skipped_mtp_draft = false;
  out.blk40_calls = 0u;
  out.mtp_kv_written = 0u;
  const uint32_t max_total = std::min<uint32_t>(kMaxTreeNodes, std::max<uint32_t>(1u, ctx.max_rem));
  const uint32_t max_draft = (max_total > 1u) ? std::min<uint32_t>(14u, max_total - 1u) : 0u;
  out.proposal.reset_with_root(ctx.cur_token);
  if (max_draft == 0u) {
    out.proposal.finalize_topology();
    out.tree = draft_tree_proposal_to_hybrid(out.proposal, max_total);
    return Result<void>::Ok();
  }

  if (ctx.ngram_cascade_enabled &&
      (ctx.has_tail_token || (ctx.history != nullptr && ctx.history_len > 0u))) {
    if (ctx.has_tail_token) {
      cascade.sync_history_with_tail(ctx.history, ctx.history_len, ctx.cur_token);
    } else {
      cascade.sync_history(ctx.history, ctx.history_len);
    }

    // Stage 0 (Pre-MTP Long Copy): ema >= 0.70, match >= 8 -> bypasses BOTH blk.40 and Eagle3!
    const NgramProposal p0 = cascade.propose_stage0(max_draft);
    if (p0.len > 0u) {
      NgramCascade::build_linear_proposal_tree(ctx.cur_token, p0, out.proposal);
      out.stage = NgramStage::kStage0PreMtp;
      out.skipped_mtp_draft = true;
      out.mtp_kv_written = 0u;
      out.tree = draft_tree_proposal_to_hybrid(out.proposal, max_total);
      return Result<void>::Ok();
    }
  }

  const bool eagle3_active = (eagle3 != nullptr && eagle3->is_loaded() && !ctx.has_tail_token &&
                              ctx.history != nullptr && ctx.history_len > 0u);

  if (eagle3_active) {
    // 1-step screened blk.40 root candidate prediction (feeds Stage 1.5 & Eagle3 fusion).
    MtpRootCandidates mtp_root{};
    xe::gemv::TokenSelectTopKOutput root_sparse{};
    if (cbs.blk40_root_fn != nullptr) {
      auto rr = cbs.blk40_root_fn(cbs.user, mtp_root, &root_sparse);
      if (!rr.ok()) return rr;
      out.blk40_calls++;
      out.mtp_kv_written = 1u;
    }

    // Stage 1.5 (Post-MTP Copy): mtp_p1 >= 0.45, ema >= 0.50, match >= 6 -> bypasses Eagle3!
    if (ctx.ngram_cascade_enabled && mtp_root.valid && mtp_root.count > 0u) {
      const NgramProposal p15 =
          cascade.propose_stage15(mtp_root.ids[0], mtp_root.probs[0], max_draft);
      if (p15.len > 0u) {
        NgramCascade::build_linear_proposal_tree(ctx.cur_token, p15, out.proposal);
        out.stage = NgramStage::kStage15PostMtp;
        out.tree = draft_tree_proposal_to_hybrid(out.proposal, max_total);
        return Result<void>::Ok();
      }
    }

    // Stage 2: Eagle3CpuDrafter best-first hybrid tree.
    Q4TreeConfig tcfg = eagle3->config().tree;
    tcfg.sampled_mode = ctx.sampled_mode;
    tcfg.sample_seed = ctx.sample_seed;
    tcfg.sample_pos0 = ctx.sample_pos0;
    eagle3->set_tree_config(tcfg);
    auto er = eagle3->propose_tree(ctx.history, ctx.history_len,
                                   mtp_root.valid ? &mtp_root : nullptr, max_draft, out.proposal);
    if (!er.ok()) return er;
    out.used_eagle3 = true;
  } else if (cbs.blk40_fallback_fn != nullptr ||
             (ctx.sampled_mode && cbs.blk40_fallback_sample_fn != nullptr)) {
    // v1.8 Re-Review 2 (#2 bonus perf win): No EAGLE-3 loaded — run pre-recorded graphed
    // blk.40 chain FIRST (honoring `ctx.neural_k` and using exact stochastic `blk40_fallback_sample_fn`
    // when `sampled_mode` so Leviathan-Chen receives the true draft distribution `q_d` for
    // analytical `TV == 0.0`!), skipping ungraphed `blk40_root_fn` unless a >=6-token Stage 1.5
    // suffix actually matches at (history + fb_toks[0])!
    const uint32_t req_neural_k =
        (ctx.neural_k > 0u) ? std::min<uint32_t>(ctx.neural_k, 4u) : 3u;
    const uint32_t fb_k = std::min<uint32_t>(req_neural_k, max_draft);
    std::array<uint32_t, 4> fb_toks{};
    uint32_t fb_cnt = 0u;
    const bool use_sample_fb = ctx.sampled_mode && cbs.blk40_fallback_sample_fn != nullptr;
    Result<void> fr = Result<void>::Ok();
    if (use_sample_fb) {
      fr = cbs.blk40_fallback_sample_fn(cbs.user, fb_k, fb_toks.data(),
                                        out.proposal.node_draft_probs.data(), &fb_cnt);
    } else {
      fr = cbs.blk40_fallback_fn(cbs.user, fb_k, fb_toks.data(), &fb_cnt);
    }
    if (!fr.ok()) return fr;
    fb_cnt = std::min<uint32_t>(fb_cnt, fb_k);

    if (ctx.ngram_cascade_enabled && cascade.config().enabled && fb_cnt > 0u &&
        cascade.ema() >= cascade.config().stage15_min_ema) {
      const NgramProposal probe15 = cascade.propose_stage15(fb_toks[0], 1.0f, max_draft);
      if (probe15.len > 0u) {
        // Fast-accept Stage 1.5 with ZERO extra ungraphed blk40_root_fn calls when neural blk.40
        // already independently predicted both token 0 and token 1 of the N-gram continuation!
        if (fb_cnt >= 2u && probe15.len >= 2u && fb_toks[1] == probe15.tokens[1]) {
          NgramCascade::build_linear_proposal_tree(ctx.cur_token, probe15, out.proposal);
          out.stage = NgramStage::kStage15PostMtp;
          out.mtp_kv_written =
              (fb_cnt >= 3u && probe15.len >= 3u && fb_toks[2] == probe15.tokens[2]) ? 3u : 2u;
          out.tree = draft_tree_proposal_to_hybrid(out.proposal, max_total);
          return Result<void>::Ok();
        }
        MtpRootCandidates mtp_root{};
        xe::gemv::TokenSelectTopKOutput root_sparse{};
        if (cbs.blk40_root_fn != nullptr) {
          auto rr = cbs.blk40_root_fn(cbs.user, mtp_root, &root_sparse);
          if (!rr.ok()) return rr;
          out.blk40_calls++;
          if (mtp_root.valid && mtp_root.count > 0u) {
            const NgramProposal p15 =
                cascade.propose_stage15(mtp_root.ids[0], mtp_root.probs[0], max_draft);
            if (p15.len > 0u) {
              NgramCascade::build_linear_proposal_tree(ctx.cur_token, p15, out.proposal);
              out.stage = NgramStage::kStage15PostMtp;
              out.mtp_kv_written = 1u;  // Only slot old_mtp_seq matches Stage 1.5 path!
              out.tree = draft_tree_proposal_to_hybrid(out.proposal, max_total);
              return Result<void>::Ok();
            }
          }
        }
      }
    }

    out.used_blk40_fallback = true;
    out.mtp_kv_written = fb_cnt;
    // Note: reset_with_root preserves `node_draft_probs[]` populated in-place by
    // `blk40_fallback_sample_fn` and clears `node_has_neural_draft[]` cleanly.
    out.proposal.reset_with_root(ctx.cur_token);
    uint32_t cur_parent = 0u;
    for (uint32_t i = 0u; i < fb_cnt; ++i) {
      const int idx = out.proposal.add_node(cur_parent, fb_toks[i], 0.7f, 0.7f,
                                            DraftNodeSource::kMtpPrimary, /*ngram_flag=*/false);
      if (idx < 0) break;
      if (use_sample_fb && cur_parent < kDraftTreeMaxNodes &&
          out.proposal.node_draft_probs[cur_parent].header.count > 0u) {
        out.proposal.node_has_neural_draft[cur_parent] = true;
      }
      cur_parent = static_cast<uint32_t>(idx);
    }
    out.proposal.finalize_topology();
  } else {
    // Only blk40_root_fn provided (no EAGLE-3 and no fallback chain).
    MtpRootCandidates mtp_root{};
    xe::gemv::TokenSelectTopKOutput root_sparse{};
    if (cbs.blk40_root_fn != nullptr) {
      auto rr = cbs.blk40_root_fn(cbs.user, mtp_root, &root_sparse);
      if (!rr.ok()) return rr;
      out.blk40_calls++;
      out.mtp_kv_written = 1u;
    }
    if (ctx.ngram_cascade_enabled && mtp_root.valid && mtp_root.count > 0u) {
      const NgramProposal p15 =
          cascade.propose_stage15(mtp_root.ids[0], mtp_root.probs[0], max_draft);
      if (p15.len > 0u) {
        NgramCascade::build_linear_proposal_tree(ctx.cur_token, p15, out.proposal);
        out.stage = NgramStage::kStage15PostMtp;
        out.tree = draft_tree_proposal_to_hybrid(out.proposal, max_total);
        return Result<void>::Ok();
      }
    }
    out.used_blk40_fallback = true;
    out.proposal.reset_with_root(ctx.cur_token);
    if (mtp_root.valid && mtp_root.count > 0u) {
      (void)out.proposal.add_node(0u, mtp_root.ids[0], mtp_root.probs[0], mtp_root.probs[0],
                                  DraftNodeSource::kMtpPrimary, /*ngram_flag=*/false);
    }
    out.proposal.finalize_topology();
  }

  // Stage 3 (Post-Tree Leaf N-Gram Grafting):
  // - With EAGLE-3: Veltra default (`match >= 3`, `ema >= 0.40`, up to `max_total <= 16`).
  // - Without EAGLE-3 (default `eagle3 == nullptr`): keep `B <= 8` and require a real `>= 4`-token
  //   N-gram suffix match (`>= 6` on non-code prose) so weak 3-token coincidences never inflate `B`
  //   blindly (high-confidence Stage 0 / Stage 1.5 copies still widen up to `B <= 15` above!).
  if (ctx.ngram_cascade_enabled) {
    const uint32_t stage3_cap = eagle3_active ? max_total : std::min<uint32_t>(max_total, 8u);
    if (out.proposal.active_b < stage3_cap) {
      uint32_t grafted = 0u;
      if (!eagle3_active) {
        const NgramCascadeConfig saved_cfg = cascade.config();
        const uint32_t min_match = ctx.is_code_or_tool ? 4u : 6u;
        if (saved_cfg.stage3_min_match < min_match) {
          NgramCascadeConfig tight_cfg = saved_cfg;
          tight_cfg.stage3_min_match = min_match;
          cascade.set_config(tight_cfg);
          grafted = cascade.graft_tree_leaf(out.proposal, stage3_cap);
          cascade.set_config(saved_cfg);
        } else {
          grafted = cascade.graft_tree_leaf(out.proposal, stage3_cap);
        }
      } else {
        grafted = cascade.graft_tree_leaf(out.proposal, stage3_cap);
      }
      if (grafted > 0u) {
        out.stage = NgramStage::kStage3LeafGraft;
      }
    }
  }

  out.proposal.finalize_topology();
  out.tree = draft_tree_proposal_to_hybrid(out.proposal, max_total);
  return Result<void>::Ok();
}

Result<V18CascadeResult> propose_v18_cascade_tree(
    const V18CascadeContext& ctx,
    NgramCascade& cascade,
    Eagle3CpuDrafter* eagle3,
    const Blk40RootFn& blk40_root_fn,
    const Blk40FallbackChainFn& blk40_fallback_fn) {
  struct Shim {
    const Blk40RootFn* root_fn;
    const Blk40FallbackChainFn* fb_fn;
  } shim{&blk40_root_fn, &blk40_fallback_fn};
  V18CascadeCallbacks cbs{};
  cbs.user = &shim;
  if (blk40_root_fn) {
    cbs.blk40_root_fn = [](void* u, MtpRootCandidates& out_root,
                           xe::gemv::TokenSelectTopKOutput* out_sparse) -> Result<void> {
      return (*static_cast<const Shim*>(u)->root_fn)(out_root, out_sparse);
    };
  }
  if (blk40_fallback_fn) {
    cbs.blk40_fallback_fn = [](void* u, uint32_t k, uint32_t* out_toks,
                               uint32_t* out_n) -> Result<void> {
      return (*static_cast<const Shim*>(u)->fb_fn)(k, out_toks, out_n);
    };
  }
  V18CascadeResult res{};
  auto r = propose_v18_cascade_tree_into(ctx, cascade, eagle3, cbs, res);
  if (!r.ok()) return Result<V18CascadeResult>::Err(r.error(), r.message());
  return Result<V18CascadeResult>::Ok(std::move(res));
}

bool v18_cascade_is_linear_blk40_neural(const V18CascadeResult& cres,
                                        uint32_t k_drafted) noexcept {
  if (!cres.used_blk40_fallback || cres.tree.is_tree || cres.stage != NgramStage::kNone) {
    return false;
  }
  if (k_drafted == 0u || k_drafted != cres.mtp_kv_written || k_drafted >= kDraftTreeMaxNodes) {
    return false;
  }
  for (uint32_t j = 0u; j < k_drafted; ++j) {
    if (!cres.proposal.node_has_neural_draft[j]) return false;
  }
  return true;
}

TreeVerifyDecision verify_v18_cascade_linear_greedy_decision(const HybridCandidateTree& tree,
                                                             uint32_t verify_tokens,
                                                             const uint32_t* target_argmax,
                                                             TokenConstraint* constraint) {
  TreeVerifyDecision dec{};
  dec.path_nodes.fill(0xFu);
  dec.path_nodes[0] = 0u;
  if (!target_argmax || tree.active_b == 0u) {
    finalize_tree_verify_decision_path(dec);
    return dec;
  }

  const uint32_t max_k =
      (tree.active_b > 1u) ? std::min<uint32_t>(verify_tokens, tree.active_b - 1u) : 0u;
  uint32_t accepted = 0u;
  for (uint32_t j = 0u; j < max_k; ++j) {
    const uint32_t tgt = target_argmax[j];
    dec.emitted_tokens.push_back(tgt);
    if (tgt != tree.tokens[1u + j]) {
      dec.accepted_count = accepted;
      dec.commit_n = accepted + 1u;
      for (uint32_t i = 0u; i < dec.commit_n && i < kMaxTreeNodes; ++i) {
        dec.path_nodes[i] = static_cast<uint8_t>(i);
      }
      dec.terminal_node = dec.path_nodes[dec.commit_n - 1u];
      finalize_tree_verify_decision_path(dec);
      apply_dormant_constraint_to_tree_decision(dec, tree, constraint);
      return dec;
    }
    ++accepted;
  }
  dec.emitted_tokens.push_back(target_argmax[max_k]);
  dec.accepted_count = accepted;
  dec.commit_n = accepted + 1u;
  for (uint32_t i = 0u; i < dec.commit_n && i < kMaxTreeNodes; ++i) {
    dec.path_nodes[i] = static_cast<uint8_t>(i);
  }
  dec.terminal_node = dec.path_nodes[dec.commit_n - 1u];
  finalize_tree_verify_decision_path(dec);
  apply_dormant_constraint_to_tree_decision(dec, tree, constraint);
  return dec;
}

TreeVerifyDecision verify_v18_cascade_linear_sample_decision(
    const HybridCandidateTree& tree,
    const xe::gemv::TokenSelectTopKOutput* draft_probs,
    uint32_t verify_tokens,
    uint32_t verify_rows,
    bool emit_bonus_at_leaf,
    const xe::gemv::TokenSelectTopKOutput* target_topk_rows,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed64,
    uint32_t pos0,
    float min_p,
    TokenConstraint* constraint,
    std::vector<uint32_t>& emitted_scratch) {
  TreeVerifyDecision dec{};
  dec.path_nodes.fill(0xFu);
  dec.path_nodes[0] = 0u;
  if (!target_topk_rows || tree.active_b == 0u || verify_rows == 0u) {
    finalize_tree_verify_decision_path(dec);
    return dec;
  }

  const uint32_t max_k =
      (tree.active_b > 1u) ? std::min<uint32_t>(verify_tokens, tree.active_b - 1u) : 0u;
  dec.accepted_count = verify_draft_stochastic_sparse_topk_into(
      tree.tokens.data() + 1u, draft_probs, max_k, target_topk_rows, temperature, top_p, top_k,
      seed64, pos0, emitted_scratch, min_p, emit_bonus_at_leaf);
  for (uint32_t t : emitted_scratch) {
    dec.emitted_tokens.push_back(t);
  }
  const uint32_t commit_acc = std::min<uint32_t>(dec.accepted_count, verify_rows - 1u);
  dec.commit_n = commit_acc + 1u;
  for (uint32_t i = 0u; i < dec.commit_n && i < kMaxTreeNodes; ++i) {
    dec.path_nodes[i] = static_cast<uint8_t>(i);
  }
  dec.terminal_node = (dec.commit_n > 0u) ? dec.path_nodes[dec.commit_n - 1u] : 0u;
  finalize_tree_verify_decision_path(dec);
  apply_dormant_constraint_to_tree_decision(dec, tree, constraint);
  return dec;
}

MtpDecodeKvUpkeepPlan plan_tree_mtp_kv_upkeep(bool upkeep_usable,
                                              uint32_t pos0,
                                              uint32_t commit_n,
                                              uint32_t old_mtp_seq,
                                              uint32_t mtp_kv_written,
                                              bool path_is_branched,
                                              uint32_t slot_ceiling,
                                              uint32_t* valid_mtp_end_out) noexcept {
  MtpDecodeKvUpkeepPlan p{};
  if (commit_n == 0u) {
    if (valid_mtp_end_out != nullptr) *valid_mtp_end_out = old_mtp_seq;
    return p;
  }
  const uint32_t new_mtp_seq = (pos0 + commit_n > 0u) ? (pos0 + commit_n - 1u) : 0u;
  const uint32_t eff_written =
      (path_is_branched && mtp_kv_written > 1u) ? 1u : mtp_kv_written;
  const uint32_t valid_mtp_end =
      std::min<uint32_t>(new_mtp_seq, old_mtp_seq + eff_written);
  if (valid_mtp_end_out != nullptr) *valid_mtp_end_out = valid_mtp_end;
  if (!upkeep_usable || new_mtp_seq <= valid_mtp_end) {
    return p;
  }
  const uint32_t min_fillable = (pos0 > 0u) ? (pos0 - 1u) : 0u;
  const uint32_t slot_lo = std::max<uint32_t>(valid_mtp_end, min_fillable);
  if (slot_lo >= new_mtp_seq || slot_lo >= slot_ceiling) {
    return p;
  }
  const uint32_t rows = std::min<uint32_t>(new_mtp_seq - slot_lo, slot_ceiling - slot_lo);
  if (rows == 0u) return p;
  p.run = true;
  p.slot_lo = slot_lo;
  p.rows = rows;
  p.prepend_prev_backbone_last = (pos0 > 0u && slot_lo == pos0 - 1u);
  p.res_hc_first_row = p.prepend_prev_backbone_last ? 0u : (slot_lo - pos0);
  p.res_hc_rows = p.prepend_prev_backbone_last ? (rows - 1u) : rows;
  p.token_hist_first_pos = slot_lo + 1u;
  return p;
}

Result<void> push_eagle3_aux_aligned(Eagle3CpuDrafter& drafter,
                                     const float* aux_rows_3h,
                                     uint32_t count,
                                     uint32_t expected_pos0) {
  if (!drafter.is_loaded() || count == 0u) return Result<void>::Ok();
  if (drafter.aux_positions() > expected_pos0) {
    if (expected_pos0 == 0u || !drafter.rewind(expected_pos0).ok()) {
      drafter.reset();
    }
  }
  if (drafter.aux_positions() != expected_pos0) {
    return Result<void>::Ok();
  }
  // Always clear any stale async_valid fc.q8 cache covering >= expected_pos0 (e.g. from Turn 1
  // rejected drafts before Turn 2 prefill) before pushing new aux rows!
  if (expected_pos0 == 0u) {
    drafter.reset();
  } else if (!drafter.rewind(expected_pos0).ok()) {
    drafter.reset();
    return Result<void>::Ok();
  }
  return drafter.push_aux(aux_rows_3h, count);
}

Result<MtpRollbackMode> parse_mtp_rollback_mode(const char* env_value) {
  // Default is the delta tape since deploy #5 (NAS-verified in T14b: real-chat decode +4-6 %, same
  // output). `replay` (or 0/off) selects the pre-ticket snapshot + replay path.
  if (env_value == nullptr) return Result<MtpRollbackMode>::Ok(MtpRollbackMode::kPingPongTape);
  const std::string v(env_value);
  if (v == "replay" || v == "REPLAY" || v == "0" || v == "off") {
    return Result<MtpRollbackMode>::Ok(MtpRollbackMode::kReplaySnapshot);
  }
  if (v == "tape" || v == "TAPE" || v == "1" || v == "on") {
    return Result<MtpRollbackMode>::Ok(MtpRollbackMode::kPingPongTape);
  }
  return Result<MtpRollbackMode>::Err(
      ErrorCode::INVALID_ARGUMENT,
      "ARCJET_MTP_ROLLBACK must be one of replay|REPLAY|0|off or tape|TAPE|1|on (default); got '" +
          v + "'");
}

Result<void> Qwen4MtpRunner::init(runtime::ZeContext* ctx,
                                  runtime::ZeModuleCache* modules,
                                  runtime::ZeArenaAllocator* allocator,
                                  runtime::EngramPrefetcher* engram,
                                  const Qwen4Weights* weights,
                                  Qwen4State* state,
                                  bool deltanet_sigmoid_gate) {
  shutdown();
  if (!ctx || !modules || !allocator || !weights || !state) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "Qwen4MtpRunner::init: null args");
  }
  if (!weights->has_mtp()) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "Model weights do not contain MTP Head");
  }

  // Ticket 14: resolve the rollback mode BEFORE any allocation. Default = the exact pre-ticket
  // snapshot + replay path; an unknown spelling is a hard error, never a silent default.
  MtpRollbackMode requested_mode = MtpRollbackMode::kReplaySnapshot;
  {
    auto pr = parse_mtp_rollback_mode(std::getenv("ARCJET_MTP_ROLLBACK"));
    if (!pr.ok()) {
      shutdown();
      return Result<void>::Err(pr.error(), pr.message());
    }
    requested_mode = pr.value();
  }

  ctx_ = ctx;
  modules_ = modules;
  allocator_ = allocator;
  engram_ = engram;
  weights_ = weights;
  state_ = state;
  deltanet_sigmoid_gate_ = deltanet_sigmoid_gate;
  use_ple_ = weights_->ple().present && (engram_ != nullptr) && engram_->is_open();
  zero_hole_mtp_kv_enabled_ = !env_flag_is_false(std::getenv("ARCJET_MTP_ZERO_HOLE_KV"));
  coschedule_moe_enabled_ = !env_flag_is_false(std::getenv("ARCJET_COSCHEDULE_MOE"));
  adaptive_ctrl_.set_moe_cost_enabled(
      parse_adaptive_k_moe_env(std::getenv("ARCJET_ADAPTIVE_K_MOE")));
  adaptive_ctrl_.set_allow_zero(
      parse_adaptive_k_allow_zero_env(std::getenv("ARCJET_ADAPTIVE_K_ALLOW_ZERO")));
  adaptive_ctrl_.set_long_context_policy(
      parse_adaptive_k_long_ctx_env(std::getenv("ARCJET_ADAPTIVE_K_LONG_CTX")),
      parse_adaptive_k_long_max_env(std::getenv("ARCJET_ADAPTIVE_K_LONG_MAX")));
  adaptive_ctrl_.set_adaptive_v2(
      parse_mtp_adaptive_v2_env(std::getenv("ARCJET_MTP_ADAPTIVE_V2")));
  qsa_compact_split_enabled_ =
      parse_qsa_compact_split_env(std::getenv("ARCJET_QSA_COMPACT_SPLIT"));
  v17_spec_policy_enabled_ =
      parse_v17_spec_policy_env(std::getenv("ARCJET_V17_SPEC_POLICY"));
  verify_dispatch_opts_ = xe::mtp::verify_dispatch_options_from_env();
  const auto& cfg = weights_->config();
  const bool tape_supported = xe::seq::deltanet_tape_supported(
      kMaxVerifyM, cfg.deltanet_head_k_dim, cfg.deltanet_head_v_dim);
  rollback_requested_ = requested_mode;
  rollback_mode_ = (requested_mode == MtpRollbackMode::kPingPongTape && tape_supported)
                       ? MtpRollbackMode::kPingPongTape
                       : MtpRollbackMode::kReplaySnapshot;
  // v1.8 Review 1 (#4, #5): Gate TreeWY strictly on tape rollback mode + Q8G32 KV + FP32 DeltaNet!
  treewy_enabled_ = treewy_runtime_eligible(
      parse_treewy_env(std::getenv("ARCJET_TREEWY"), /*default_val=*/true),
      state_->deltanet_state_bf16(), rollback_mode_, state_->kv_quant_mode(),
      cfg.deltanet_head_k_dim, cfg.deltanet_head_v_dim);
  hcw_lazy_enabled_ =
      treewy_enabled_ && parse_hcw_lazy_env(std::getenv("ARCJET_HCW_LAZY"), /*default_val=*/true);
  qsa_skip_enabled_ = parse_qsa_skip_env(std::getenv("ARCJET_QSA_SKIP"), /*default_val=*/true);
  tree_linear_fast_enabled_ =
      parse_tree_linear_fast_env(std::getenv("ARCJET_TREE_LINEAR_FAST"), /*default_val=*/true);
  mtp_profile_enabled_ =
      parse_mtp_profile_env(std::getenv("ARCJET_MTP_PROFILE"), /*default_val=*/false);
  draft_stop_cfg_ = DraftStopConfig::blk40_default();
  {
    const char* env_en = std::getenv("ARCJET_DRAFT_CONF_STOP");
    const char* env_mode = std::getenv("ARCJET_DRAFT_CONF_STOP_MODE");
    const char* env_theta = std::getenv("ARCJET_DRAFT_CONF_STOP_THETA");
    const char* env_logit = std::getenv("ARCJET_DRAFT_CONF_STOP_LOGIT");
    const DraftStopEnvStatus ds_st =
        apply_draft_stop_env(draft_stop_cfg_, env_en, env_mode, env_theta, env_logit);
    if (!ds_st.enabled_valid) {
      std::fprintf(stderr,
                   "[arcjet-mtp] WARNING: invalid ARCJET_DRAFT_CONF_STOP='%s' (ignored)\n",
                   env_en ? env_en : "");
    }
    if (!ds_st.mode_valid) {
      std::fprintf(stderr,
                   "[arcjet-mtp] WARNING: invalid ARCJET_DRAFT_CONF_STOP_MODE='%s' (ignored)\n",
                   env_mode ? env_mode : "");
    }
    if (!ds_st.theta_valid) {
      std::fprintf(stderr,
                   "[arcjet-mtp] WARNING: invalid ARCJET_DRAFT_CONF_STOP_THETA='%s' (ignored)\n",
                   env_theta ? env_theta : "");
    }
    if (!ds_st.logit_valid) {
      std::fprintf(stderr,
                   "[arcjet-mtp] WARNING: invalid ARCJET_DRAFT_CONF_STOP_LOGIT='%s' (ignored)\n",
                   env_logit ? env_logit : "");
    }
  }
  last_draft_conf_count_ = 0u;
  close_draft_log();
  if (const char* log_path = std::getenv("ARCJET_DUMP_DRAFT_LOG");
      log_path != nullptr && log_path[0] != '\0') {
    if (!open_draft_log(log_path)) {
      std::fprintf(stderr,
                   "[arcjet-mtp] WARNING: failed to open ARCJET_DUMP_DRAFT_LOG='%s'\n", log_path);
    }
  }
  if (dflash2_cands_scratch_.capacity() < 512u) dflash2_cands_scratch_.reserve(512u);
  if (dflash2_target_probs_scratch_.capacity() < 512u) dflash2_target_probs_scratch_.reserve(512u);
  if (dflash2_residual_scratch_.capacity() < 512u) dflash2_residual_scratch_.reserve(512u);
  lazy_dn_state_.reset();
  adaptive_ctrl_.set_v17_spec_policy(v17_spec_policy_enabled_);
  {
    bool is_w8_dense = false;
    if (!weights_->layers().empty()) {
      const auto& l0 = weights_->layers()[0];
      const ArcjetDType dt_attn = l0.is_qsa ? l0.qsa.wq.dtype
                                            : (l0.deltanet.fused_qkvz ? l0.deltanet.w_qkvz.dtype
                                                                      : l0.deltanet.w_qkv.dtype);
      is_w8_dense = (dt_attn == ArcjetDType::W8_XE || dt_attn == ArcjetDType::Q8_0_XE ||
                     l0.hc_attn.w_up.dtype == ArcjetDType::W8_XE ||
                     l0.hc_attn.w_up.dtype == ArcjetDType::Q8_0_XE);
    }
    adaptive_ctrl_.set_v17_cost_model(
        v18_spec_cost_model(is_w8_dense, weights_->has_two_level_lm_head()));
  }
  hybrid_spec_enabled_ = parse_hybrid_spec_env(std::getenv("ARCJET_HYBRID_SPEC"));
  moe_spec_budget_ = xe::mtp::moe_spec_budget_from_env();
  router_tail_cfg_ = router_tail_config_from_env();
  slot_cache_policy_ =
      SlotGraphLruPolicy{parse_slot_graph_cache_ways(std::getenv("ARCJET_SLOT_GRAPH_CACHE"))};
  active_slot_cache_idx_ = slot_cache_policy_.lookup_or_assign(0u).entry_index;

  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t V = cfg.vocab_size;
  const uint32_t pool_rows = state_->arena_rows();  // ticket 32a + T36: decoupled slot pool
  const uint32_t ctx_rows = state_->max_context_rows();
  const uint64_t mtp_kv_row_b =
      kv_row_bytes(cfg.qsa_num_kv_heads, cfg.qsa_head_dim, state_->kv_quant_mode());
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t idx_nh = weights_->indexer_n_heads();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t max_pools = (pool_rows / kpool) + 1u;
  // Ticket 03: incremental INT8 indexer pool for the MTP layer (same flag + 4x128 shape gate as
  // the Backbone's `ARCJET_QSA_INDEXER_I8` path).
  const bool mtp_i8 = state_->qsa_indexer_i8_enabled() && idx_nh == 4u && idx_hd == 128u;

  // 1. Allocate MTP QSA KV + Indexer cache arena (FP16 or Q8G32 K/V, exact FP16 Indexer)
  BumpCarver kv_carver;
  const uint64_t o_k = kv_carver.reserve(static_cast<uint64_t>(pool_rows) * mtp_kv_row_b);
  const uint64_t o_v = kv_carver.reserve(static_cast<uint64_t>(pool_rows) * mtp_kv_row_b);
  const uint64_t o_ikr = kv_carver.reserve(static_cast<uint64_t>(pool_rows) * idx_hd * 2ULL);
  const uint64_t o_ikp = kv_carver.reserve(static_cast<uint64_t>(max_pools) * idx_hd * 2ULL);
  const uint64_t o_ikp_i8 =
      kv_carver.reserve(mtp_i8 ? static_cast<uint64_t>(max_pools) * idx_hd : 0ULL);
  const uint64_t o_ikp_sc =
      kv_carver.reserve(mtp_i8 ? static_cast<uint64_t>(max_pools) * sizeof(uint16_t) : 0ULL);
  mtp_kv_arena_bytes_ = std::max<uint64_t>(kv_carver.total_bytes(), 4096ULL);
  auto r_kv = allocator_->alloc_device_arena(mtp_kv_arena_bytes_);
  if (!r_kv.ok()) {
    shutdown();
    return Result<void>::Err(r_kv.error(), r_kv.message());
  }
  mtp_kv_arena_ = r_kv.value();
  auto r_kv_zero = allocator_->zero_device(mtp_kv_arena_, mtp_kv_arena_bytes_);
  if (!r_kv_zero.ok()) {
    shutdown();
    return r_kv_zero;
  }
  auto* kv_b = static_cast<uint8_t*>(mtp_kv_arena_);
  mtp_qsa_state_.k_cache = reinterpret_cast<uint16_t*>(kv_b + o_k);
  mtp_qsa_state_.v_cache = reinterpret_cast<uint16_t*>(kv_b + o_v);
  mtp_qsa_state_.idx_k_raw = reinterpret_cast<uint16_t*>(kv_b + o_ikr);
  mtp_qsa_state_.idx_k_pool = reinterpret_cast<uint16_t*>(kv_b + o_ikp);
  mtp_qsa_state_.idx_k_pool_i8 = mtp_i8 ? reinterpret_cast<int8_t*>(kv_b + o_ikp_i8) : nullptr;
  mtp_qsa_state_.idx_k_pool_scale_fp16 =
      mtp_i8 ? reinterpret_cast<uint16_t*>(kv_b + o_ikp_sc) : nullptr;
  // Ticket 32a + T36: arena holds `pool_rows`, initial bound slot covers [0, ctx_rows).
  mtp_arena_views_ = mtp_qsa_state_;
  mtp_arena_rows_ = pool_rows;
  mtp_slot_base_ = 0u;
  mtp_slot_rows_ = ctx_rows;
  mtp_kv_row_bytes_ = mtp_kv_row_b;
  mtp_idx_row_bytes_ = static_cast<uint64_t>(idx_hd) * 2ULL;
  mtp_kpool_ = kpool;
  mtp_idx_hd_ = idx_hd;
  mtp_i8_enabled_ = mtp_i8;
  mtp_i8_built_pools_ = 0u;

  // 2. Allocate MTP scratch + verify logits + expert-union + QSA Split-S scratch arena
  // v1.8 Review 1 (#7) + Wave 4: Size verify device & host buffers for `kMaxTreeNodes` (16) when
  // TreeWY is enabled, and at least `kDflash2MaxVerifyRows` (8) whenever DFlash2 is enabled so
  // single-pass `M = 5..8` greedy & `kSparseTopK` verification works even when TREEWY=0!
  uint32_t verify_init_rows =
      treewy_enabled_ ? std::max<uint32_t>(kMaxVerifyM, kMaxTreeNodes) : kMaxVerifyM;
  verify_init_rows = std::max<uint32_t>(verify_init_rows, kMaxBatchRows);
  if (draft_provider_kind_ != DraftProviderKind::kMtp) {
    verify_init_rows = std::max<uint32_t>(verify_init_rows, kDflash2MaxVerifyRows);
  }
  verify_rows_cap_ = verify_init_rows;
  verify_topk_cap_ = verify_init_rows;

  BumpCarver sc_carver;
  const uint64_t o_hb = sc_carver.reserve(static_cast<uint64_t>(FLAT) * sizeof(float));
  const uint64_t o_hm = sc_carver.reserve(static_cast<uint64_t>(kMaxBatchRows) * FLAT * sizeof(float));
  const uint64_t o_eh = sc_carver.reserve(static_cast<uint64_t>(kMaxBatchRows) * HC * 2ULL * D * sizeof(float));
  const uint64_t o_vl = sc_carver.reserve(static_cast<uint64_t>(verify_init_rows) * V * sizeof(float));
  const uint64_t o_va = sc_carver.reserve(static_cast<uint64_t>(verify_init_rows) * sizeof(uint32_t));
  const uint64_t o_dt = sc_carver.reserve(static_cast<uint64_t>(verify_init_rows) * sizeof(uint32_t));
  const uint64_t eu_bytes = xe::mtp::expert_union_scratch_bytes(
      verify_init_rows, cfg.num_experts_per_tok, cfg.num_experts, D, cfg.moe_intermediate_size);
  const uint64_t o_eu = sc_carver.reserve(eu_bytes);
  uint64_t qsa_split_bytes = 0ULL;
  if (cfg.qsa_head_dim == 256u && cfg.qsa_num_kv_heads > 0u &&
      (cfg.qsa_num_attention_heads % cfg.qsa_num_kv_heads) == 0u) {
    const uint64_t max_slices = compute_qsa_split_cap_slices(
        verify_init_rows, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads);
    qsa_split_cap_slices_ = max_slices;
    qsa_split_bytes = max_slices * (256ULL + 2ULL) * sizeof(float);
  }
  const uint64_t o_qs = (qsa_split_bytes > 0ULL) ? sc_carver.reserve(qsa_split_bytes) : 0ULL;
  const uint64_t o_vtk = sc_carver.reserve(static_cast<uint64_t>(verify_init_rows) *
                                           sizeof(xe::gemv::TokenSelectTopKOutput));
  const uint64_t o_dtk = sc_carver.reserve(static_cast<uint64_t>(kMaxDraftK) *
                                           sizeof(xe::gemv::TokenSelectTopKOutput));
  const uint64_t o_dgc = sc_carver.reserve(static_cast<uint64_t>(kMaxDraftK + 1u) *
                                           sizeof(DraftGreedyConfRow));

  auto r_sc = allocator_->alloc_device_arena(std::max<uint64_t>(sc_carver.total_bytes(), 4096ULL));
  if (!r_sc.ok()) {
    shutdown();
    return Result<void>::Err(r_sc.error(), r_sc.message());
  }
  mtp_scratch_arena_ = r_sc.value();
  auto* sc_b = static_cast<uint8_t*>(mtp_scratch_arena_);
  h_backbone_last_dev_ = reinterpret_cast<float*>(sc_b + o_hb);
  h_backbone_last_bytes_ = static_cast<uint64_t>(FLAT) * sizeof(float);
  h_mtp_cur_dev_ = reinterpret_cast<float*>(sc_b + o_hm);
  eh_cat_dev_ = reinterpret_cast<float*>(sc_b + o_eh);
  verify_logits_dev_ = reinterpret_cast<float*>(sc_b + o_vl);
  verify_argmax_dev_ = reinterpret_cast<uint32_t*>(sc_b + o_va);
  draft_tokens_dev_ = reinterpret_cast<uint32_t*>(sc_b + o_dt);
  verify_topk_dev_ = reinterpret_cast<xe::gemv::TokenSelectTopKOutput*>(sc_b + o_vtk);
  draft_topk_dev_ = reinterpret_cast<xe::gemv::TokenSelectTopKOutput*>(sc_b + o_dtk);
  draft_greedy_conf_dev_ = reinterpret_cast<DraftGreedyConfRow*>(sc_b + o_dgc);
  draft_greedy_sentinel_dev_ = draft_greedy_conf_dev_ + kMaxDraftK;
  {
    const DraftGreedyConfRow sentinel = make_draft_greedy_conf_sentinel();
    auto r_sent = allocator_->upload_to_device(draft_greedy_sentinel_dev_, &sentinel,
                                               sizeof(sentinel));
    if (!r_sent.ok()) {
      shutdown();
      return r_sent;
    }
  }
  if (qsa_split_bytes > 0ULL) {
    qsa_split_scratch_dev_ = reinterpret_cast<float*>(sc_b + o_qs);
  }
  xe::mtp::bind_expert_union_scratch(sc_b + o_eu, verify_init_rows, cfg.num_experts_per_tok,
                                     cfg.num_experts, D, cfg.moe_intermediate_size, eu_scratch_);

  // Initialize on-device GPU token selection scratch (Ticket 06: 16 KiB USM_Device) + XMX GEMM modules
  {
    xe::XeExecContext sel_exec{};
    sel_exec.ctx = ctx_;
    sel_exec.modules = modules_;
    auto sr = xe::gemv::token_select_init(sel_exec);
    if (!sr.ok()) {
      shutdown();
      return sr;
    }
    sr = xe::gemv::token_select_alloc_scratch(ctx_, select_scratch_);
    if (!sr.ok()) {
      shutdown();
      return sr;
    }
    sr = xe::gemm::init(sel_exec);
    if (!sr.ok()) {
      shutdown();
      return sr;
    }
    qsa_i8_verify_enabled_ = xe::seq::qsa_indexer_i8_verify_enabled();
    qsa_radix_topk_enabled_ = parse_qsa_radix_topk_env(std::getenv("ARCJET_QSA_RADIX_TOPK"));
    hc_fuse_mix_norm_enabled_ = xe::seq::hc_mix_norm_fused_enabled();
    draft_bonus_rows_enabled_ = parse_draft_bonus_rows_env(std::getenv("ARCJET_DRAFT_BONUS_ROWS"));
    w4_draft_fast_enabled_ = xe::gemv::w4_draft_fast_enabled();
    if (weights_->has_hi6_lm_head() || weights_->has_proxy3_lm_head() ||
        weights_->has_two_level_lm_head() || draft_bonus_rows_enabled_ ||
        w4_draft_fast_enabled_) {
      auto scr_r = xe::gemv::screened_lm_head_init(sel_exec);
      if (!scr_r.ok()) {
        std::fprintf(stderr, "[MTP] warning: screened_lm_head_init failed: %s\n",
                     scr_r.message().c_str());
      } else {
        if (weights_->has_two_level_lm_head_gpu()) {
          const uint32_t k1_cap =
              std::min<uint32_t>(V, xe::gemv::kTwoLevelDefaultK1) + xe::gemv::kTwoLevelS1Slack;
          if (xe::gemv::alloc_two_level_head_gpu_scratch(
                  allocator_, V, D, xe::gemv::kTwoLevelGpuMaxM, k1_cap, xe::gemv::kTwoLevelMaxK2,
                  two_level_scratch_)
                  .ok()) {
            const uint64_t cbytes =
                static_cast<uint64_t>(xe::gemv::kTwoLevelGpuMaxM) * xe::gemv::kTwoLevelMaxK2 *
                (sizeof(uint32_t) + sizeof(float));
            auto ca = allocator_->alloc_device_arena(std::max<uint64_t>(cbytes, 4096ULL), true);
            if (ca.ok()) {
              two_level_cand_arena_ = ca.value();
              auto* cb = static_cast<uint8_t*>(two_level_cand_arena_);
              two_level_cand_ids_dev_ = reinterpret_cast<uint32_t*>(cb);
              two_level_cand_logits_dev_ = reinterpret_cast<float*>(
                  cb + static_cast<size_t>(xe::gemv::kTwoLevelGpuMaxM) * xe::gemv::kTwoLevelMaxK2 *
                           sizeof(uint32_t));
            } else {
              xe::gemv::free_two_level_head_gpu_scratch(allocator_, two_level_scratch_);
            }
          }
        }
        if (weights_->has_hi6_lm_head()) {
          auto hr = xe::gemv::alloc_hi6_screen_scratch(
              allocator_, V, D, xe::gemv::kScreenedMaxM,
              xe::gemv::kScreenedDefaultMaxSurvivors, hi6_scratch_);
          if (!hr.ok()) {
            std::fprintf(stderr, "[MTP] warning: alloc_hi6_screen_scratch skipped: %s\n",
                         hr.message().c_str());
          }
        }
        if (weights_->has_proxy3_lm_head()) {
          auto pr = xe::gemv::alloc_proxy3_scratch(allocator_, V, D, xe::gemv::kScreenedMaxM,
                                                   proxy3_scratch_);
          if (!pr.ok()) {
            std::fprintf(stderr, "[MTP] warning: alloc_proxy3_scratch skipped: %s\n",
                         pr.message().c_str());
          } else {
            const uint64_t cand_bytes =
                std::max<uint64_t>(static_cast<uint64_t>(xe::gemv::kScreenedMaxM) *
                                       xe::gemv::kScreenedMaxTopK * (sizeof(uint32_t) + sizeof(float)),
                                   4096ULL);
            auto cres = allocator_->alloc_device_arena(cand_bytes, /*zero_fill=*/true);
            if (cres.ok()) {
              proxy3_cand_arena_ = cres.value();
              auto* cb = static_cast<uint8_t*>(proxy3_cand_arena_);
              proxy3_cand_ids_dev_ = reinterpret_cast<uint32_t*>(cb);
              proxy3_cand_logits_dev_ = reinterpret_cast<float*>(
                  cb + static_cast<size_t>(xe::gemv::kScreenedMaxM) * xe::gemv::kScreenedMaxTopK *
                           sizeof(uint32_t));
            } else {
              xe::gemv::free_proxy3_scratch(allocator_, proxy3_scratch_);
            }
          }
        }
      }
    }
    if (weights_->has_two_level_lm_head()) {
      auto mh = allocator_->alloc_host_handoff(
          static_cast<uint64_t>(xe::gemv::kTwoLevelMaxM) * D * sizeof(float));
      if (mh.ok()) {
        verify_mixed_host_ = static_cast<float*>(mh.value());
      }
    }
    if (has_screened_verify_lm_head()) {
      auto fd_res = allocator_->alloc_device_arena(4096ULL, /*zero_fill=*/true);
      auto fh_res = allocator_->alloc_host_handoff(
          static_cast<uint64_t>(kForcedVerifyRowsCap) * sizeof(uint32_t));
      if (fd_res.ok() && fh_res.ok()) {
        verify_forced_row_ids_dev_ = static_cast<uint32_t*>(fd_res.value());
        verify_forced_row_ids_host_ = static_cast<uint32_t*>(fh_res.value());
        for (uint32_t i = 0u; i < kForcedVerifyRowsCap; ++i) {
          verify_forced_row_ids_host_[i] = xe::gemv::kScreenedInvalidTokenId;
        }
      } else {
        if (fd_res.ok()) allocator_->free_device_arena(fd_res.value());
        if (fh_res.ok()) allocator_->free_host_handoff(fh_res.value());
      }
    }
  }

  // 3. Ticket 14: recurrent-state recovery arenas.
  //    replay mode (ARCJET_MTP_ROLLBACK=replay, and whenever the shape is unsupported): the full
  //      recurrent-arena snapshot (63.1 MiB on 35B = 60.0 MiB DeltaNet S + 3.09 MiB conv1d and
  //      Engram rings), uploaded before every verify step and restored on every rejection.
  //    tape mode (DEFAULT since deploy #5): a shadow arena holding the DeltaNet S blocks
  //      (ping-pong partner of the state arena), the delta tape (kMaxVerifyM rows of delta + decay
  //      per DeltaNet layer, 2.36 MiB on 35B) and the small conv1d/Engram ring snapshot. ONLY S is
  //      no longer copied; the rings are still snapshotted every step. With the Ticket 25 wide path
  //      on, init_wide_resources() also allocates the full snapshot for wide (replay) steps.
  const uint32_t flat_ = cfg.hc_count * cfg.hidden_size;
  const uint32_t dn_cch_ = 2u * (cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim) +
                           (cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim);
  const uint32_t layers_ = cfg.num_hidden_layers;
  const bool dn_bf16 = state_->deltanet_state_bf16();
  const uint64_t ssm_elem_bytes = dn_bf16 ? sizeof(uint16_t) : sizeof(float);
  const uint64_t ssm_bytes = static_cast<uint64_t>(cfg.deltanet_num_v_heads) *
                             cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim * ssm_elem_bytes;
  const uint64_t conv_bytes = 3ULL * dn_cch_ * 4ULL;
  const uint64_t eng_bytes = static_cast<uint64_t>(kPleRingRows) * flat_ * 4ULL;
  const uint64_t tape_layer_bytes =
      static_cast<uint64_t>(xe::seq::kDeltaNetTapeMaxRows) *
      (static_cast<uint64_t>(cfg.deltanet_num_v_heads) * cfg.deltanet_head_v_dim +
       cfg.deltanet_num_v_heads) *
      4ULL;

  // Bytes actually moved per verify step / per rejection, split S vs rings (both modes).
  ssm_state_bytes_ = 0ULL;
  conv_state_bytes_ = 0ULL;
  for (uint32_t l = 0; l < layers_; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      ssm_state_bytes_ += ssm_bytes;
      conv_state_bytes_ += conv_bytes;
    }
  }
  if (use_ple_) conv_state_bytes_ += eng_bytes;

  static_assert(kMaxVerifyM <= xe::seq::kDeltaNetTapeMaxRows,
                "delta tape must hold every verify row");
  if (requested_mode == MtpRollbackMode::kPingPongTape && !tape_supported) {
    std::fprintf(stderr,
                 "[MTP] WARNING: ARCJET_MTP_ROLLBACK=tape requested but head_k_dim=%u "
                 "head_v_dim=%u is unsupported by the delta-tape kernels; using replay.\n",
                 cfg.deltanet_head_k_dim, cfg.deltanet_head_v_dim);
  }

  if (rollback_mode_ == MtpRollbackMode::kPingPongTape) {
    BumpCarver ssm_carver;
    std::vector<uint64_t> o_ssm(layers_, 0);
    for (uint32_t l = 0; l < layers_; ++l) {
      if (!weights_->layers()[l].is_qsa) o_ssm[l] = ssm_carver.reserve(ssm_bytes);
    }
    auto r_sh =
        allocator_->alloc_device_arena(std::max<uint64_t>(ssm_carver.total_bytes(), 4096ULL));
    if (!r_sh.ok()) {
      shutdown();
      return Result<void>::Err(r_sh.error(), r_sh.message());
    }
    ssm_shadow_dev_ = r_sh.value();
    ssm_shadow_bytes_ = ssm_carver.total_bytes();
    auto* sh_b = static_cast<uint8_t*>(ssm_shadow_dev_);
    ssm_shadow_layer_.assign(layers_, nullptr);
    ssm_shadow_layer_bf16_.assign(layers_, nullptr);
    num_dn_layers_ = 0u;
    for (uint32_t l = 0; l < layers_; ++l) {
      if (!weights_->layers()[l].is_qsa) {
        ++num_dn_layers_;
        if (dn_bf16) {
          ssm_shadow_layer_bf16_[l] = reinterpret_cast<uint16_t*>(sh_b + o_ssm[l]);
        } else {
          ssm_shadow_layer_[l] = reinterpret_cast<float*>(sh_b + o_ssm[l]);
        }
      }
    }

    BumpCarver cs_carver;
    std::vector<uint64_t> o_cs(layers_, 0);
    for (uint32_t l = 0; l < layers_; ++l) {
      if (!weights_->layers()[l].is_qsa) o_cs[l] = cs_carver.reserve(conv_bytes);
    }
    const uint64_t o_ce = cs_carver.reserve(eng_bytes);
    auto r_cs =
        allocator_->alloc_device_arena(std::max<uint64_t>(cs_carver.total_bytes(), 4096ULL));
    if (!r_cs.ok()) {
      shutdown();
      return Result<void>::Err(r_cs.error(), r_cs.message());
    }
    conv_snapshot_dev_ = r_cs.value();
    conv_snapshot_bytes_ = cs_carver.total_bytes();
    auto* cs_b = static_cast<uint8_t*>(conv_snapshot_dev_);
    conv_snapshot_layer_.assign(layers_, nullptr);
    for (uint32_t l = 0; l < layers_; ++l) {
      if (!weights_->layers()[l].is_qsa) {
        conv_snapshot_layer_[l] = reinterpret_cast<float*>(cs_b + o_cs[l]);
      }
    }
    conv_snapshot_engram_ = reinterpret_cast<float*>(cs_b + o_ce);

    // Delta tape: [2] non-aliasing slots x ([delta 16 rows | decay 16 rows]) per DeltaNet layer
    // (64 B aligned for float4 loads), supporting HCW_LAZY double-buffering across consecutive
    // TreeWY verify steps.
    BumpCarver tp_carver;
    std::array<std::vector<uint64_t>, 2> o_tp;
    o_tp[0].assign(layers_, 0);
    o_tp[1].assign(layers_, 0);
    for (uint32_t s = 0u; s < 2u; ++s) {
      for (uint32_t l = 0; l < layers_; ++l) {
        if (!weights_->layers()[l].is_qsa) o_tp[s][l] = tp_carver.reserve(tape_layer_bytes);
      }
    }
    const uint64_t o_bf16_offs =
        dn_bf16 ? tp_carver.reserve(static_cast<uint64_t>(num_dn_layers_) * 5ULL * sizeof(uint64_t))
                : 0ULL;
    auto r_tp =
        allocator_->alloc_device_arena(std::max<uint64_t>(tp_carver.total_bytes(), 4096ULL));
    if (!r_tp.ok()) {
      shutdown();
      return Result<void>::Err(r_tp.error(), r_tp.message());
    }
    tape_dev_ = r_tp.value();
    tape_bytes_ = tp_carver.total_bytes();
    auto* tp_b = static_cast<uint8_t*>(tape_dev_);
    const uint64_t delta_rows_bytes = static_cast<uint64_t>(xe::seq::kDeltaNetTapeMaxRows) *
                                      cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim * 4ULL;
    tape_delta_layer_.assign(layers_, nullptr);
    tape_decay_layer_.assign(layers_, nullptr);
    tape_delta_slots_[0].assign(layers_, nullptr);
    tape_delta_slots_[1].assign(layers_, nullptr);
    tape_decay_slots_[0].assign(layers_, nullptr);
    tape_decay_slots_[1].assign(layers_, nullptr);
    for (uint32_t s = 0u; s < 2u; ++s) {
      for (uint32_t l = 0; l < layers_; ++l) {
        if (!weights_->layers()[l].is_qsa) {
          tape_delta_slots_[s][l] = reinterpret_cast<float*>(tp_b + o_tp[s][l]);
          tape_decay_slots_[s][l] =
              reinterpret_cast<float*>(tp_b + o_tp[s][l] + delta_rows_bytes);
        }
      }
    }
    tape_delta_layer_ = tape_delta_slots_[0];
    tape_decay_layer_ = tape_decay_slots_[0];
    if (dn_bf16 && num_dn_layers_ > 0u) {
      bf16_tape_offsets_dev_ = reinterpret_cast<uint64_t*>(tp_b + o_bf16_offs);
    }
    recurrent_snapshot_dev_ = nullptr;
  } else {
    auto r_snap = allocator_->alloc_device_arena(state_->recurrent_arena_bytes());
    if (!r_snap.ok()) {
      shutdown();
      return Result<void>::Err(r_snap.error(), r_snap.message());
    }
    recurrent_snapshot_dev_ = r_snap.value();
  }

  // 4. Allocate per-token rollback vector arena (~8.8 MiB on 35B)
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint32_t L = cfg.num_hidden_layers;

  const uint32_t rb_rows = std::max<uint32_t>(kMaxVerifyM, xe::seq::kDeltaNetTapeMaxRows);
  BumpCarver rb_carver;
  const uint64_t o_eng = rb_carver.reserve(static_cast<uint64_t>(rb_rows) * FLAT * sizeof(float));
  saved_dn_slices_.assign(L, SavedDeltaNetSlice{});
  saved_dn_conv_pos_.assign(L, 0u);
  patched_verify_dn_conv_pos_.assign(L, 0u);
  std::vector<uint64_t> o_qkv(L, 0), o_dk(L, 0), o_dv(L, 0), o_dgd(L, 0), o_db(L, 0);
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      const uint32_t stride = weights_->layers()[l].deltanet.fused_qkvz ? (dn_cch + dn_vdim) : dn_cch;
      saved_dn_slices_[l].qkv_stride = stride;
      o_qkv[l] = rb_carver.reserve(static_cast<uint64_t>(rb_rows) * stride * sizeof(float));
      o_dk[l] = rb_carver.reserve(static_cast<uint64_t>(rb_rows) * dn_kdim * sizeof(float));
      o_dv[l] = rb_carver.reserve(static_cast<uint64_t>(rb_rows) * dn_vdim * sizeof(float));
      o_dgd[l] = rb_carver.reserve(static_cast<uint64_t>(rb_rows) * cfg.deltanet_num_v_heads *
                                   sizeof(float));
      o_db[l] = rb_carver.reserve(static_cast<uint64_t>(rb_rows) * cfg.deltanet_num_v_heads *
                                  sizeof(float));
    }
  }
  auto r_rb = allocator_->alloc_device_arena(std::max<uint64_t>(rb_carver.total_bytes(), 4096ULL));
  if (!r_rb.ok()) {
    shutdown();
    return Result<void>::Err(r_rb.error(), r_rb.message());
  }
  rollback_vectors_arena_ = r_rb.value();
  auto* rb_b = static_cast<uint8_t*>(rollback_vectors_arena_);
  saved_engram_normed_dev_ = reinterpret_cast<float*>(rb_b + o_eng);
  saved_dn_k_slots_[0].assign(L, nullptr);
  saved_dn_k_slots_[1].assign(L, nullptr);
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      saved_dn_slices_[l].qkv_dev = reinterpret_cast<float*>(rb_b + o_qkv[l]);
      saved_dn_slices_[l].k_dev = reinterpret_cast<float*>(rb_b + o_dk[l]);
      saved_dn_slices_[l].v_dev = reinterpret_cast<float*>(rb_b + o_dv[l]);
      saved_dn_slices_[l].gd_dev = reinterpret_cast<float*>(rb_b + o_dgd[l]);
      saved_dn_slices_[l].beta_dev = reinterpret_cast<float*>(rb_b + o_db[l]);
      saved_dn_k_slots_[0][l] = saved_dn_slices_[l].k_dev;
    }
  }
  if (treewy_enabled_ && rollback_mode_ == MtpRollbackMode::kPingPongTape) {
    BumpCarver k1_carver;
    std::vector<uint64_t> o_k1(L, 0);
    for (uint32_t l = 0; l < L; ++l) {
      if (!weights_->layers()[l].is_qsa) {
        o_k1[l] = k1_carver.reserve(static_cast<uint64_t>(xe::seq::kDeltaNetTapeMaxRows) * dn_kdim *
                                    sizeof(float));
      }
    }
    auto r_k1 = allocator_->alloc_device_arena(std::max<uint64_t>(k1_carver.total_bytes(), 4096ULL));
    if (r_k1.ok()) {
      lazy_k_slot1_arena_ = r_k1.value();
      auto* k1_b = static_cast<uint8_t*>(lazy_k_slot1_arena_);
      for (uint32_t l = 0; l < L; ++l) {
        if (!weights_->layers()[l].is_qsa) {
          saved_dn_k_slots_[1][l] = reinterpret_cast<float*>(k1_b + o_k1[l]);
        }
      }
    } else {
      hcw_lazy_enabled_ = false;
      saved_dn_k_slots_[1] = saved_dn_k_slots_[0];
    }
  }
  {
    auto r_tc = tree_verify_cl_.init(ctx_, /*request_mutable=*/true);
    if (!r_tc.ok()) { shutdown(); return r_tc; }
    r_tc = tree_verify_prefix_cl_.init(ctx_, /*request_mutable=*/true);
    if (!r_tc.ok()) { shutdown(); return r_tc; }
    r_tc = tree_verify_tail_cl_.init(ctx_, /*request_mutable=*/true);
    if (!r_tc.ok()) { shutdown(); return r_tc; }
    r_tc = tree_commit_cl_.init(ctx_, /*request_mutable=*/false);
    if (!r_tc.ok()) { shutdown(); return r_tc; }
  }
  if (weights_->has_hetero_moe()) {
    // Pre-allocate tiny (~257 KiB << 16 MiB ADR-0003) USM_Host staging for folded D2H/H2D copies
    // inside cached per-layer mutable Hetero MoE command lists (0 B when hetero MoE is off).
    const uint64_t h_bytes =
        hetero_staging_host_bytes(kMaxTreeNodes, D, cfg.num_experts_per_tok);
    if (h_bytes == 0ULL) {
      shutdown();
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "Qwen4MtpRunner::init: invalid hetero staging geometry");
    }
    auto h_res = allocator_->alloc_host_handoff(h_bytes);
    if (!h_res.ok()) {
      shutdown();
      return Result<void>::Err(h_res.error(), h_res.message());
    }
    hetero_staging_host_ = h_res.value();
    hetero_staging_bytes_ = h_bytes;
    auto align64 = [](uint64_t v) noexcept { return (v + 63ULL) & ~63ULL; };
    const uint64_t act_b = static_cast<uint64_t>(kMaxTreeNodes) * D * sizeof(float);
    const uint64_t ids_b =
        static_cast<uint64_t>(kMaxTreeNodes) * cfg.num_experts_per_tok * sizeof(uint32_t);
    auto* hb = static_cast<uint8_t*>(hetero_staging_host_);
    const uint64_t o_in = 0ULL;
    const uint64_t o_out = align64(o_in + act_b);
    const uint64_t o_eids = align64(o_out + act_b);
    const uint64_t o_ewts = align64(o_eids + ids_b);
    hetero_in_host_ = reinterpret_cast<float*>(hb + o_in);
    hetero_cpu_out_host_ = reinterpret_cast<float*>(hb + o_out);
    hetero_eids_host_ = reinterpret_cast<uint32_t*>(hb + o_eids);
    hetero_ewts_host_ = reinterpret_cast<float*>(hb + o_ewts);

    // Pre-size C++ PreRecordedCmdList arrays once in init() (0 Level Zero handles created until
    // first cache miss; 0 steady-state heap allocations during decode!).
    for (auto& e : hetero_tree_cache_) e.allocate_slots(L);
    for (auto& e : hetero_legacy_cache_) e.allocate_slots(L);
  }

  // v1.8 T08 (Req 4): 3-stage NgramCascade + optional Eagle3CpuDrafter (`ARCJET_EAGLE3_MODEL`).
  ngram_cascade_enabled_ = parse_ngram_cascade_env(std::getenv("ARCJET_NGRAM_CASCADE"), true);
  ngram_cascade_.reset();
  eagle3_tap_layers_ = resolve_eagle3_tap_layers(L, nullptr);
  if (const char* e3_path = std::getenv("ARCJET_EAGLE3_MODEL");
      e3_path != nullptr && e3_path[0] != '\0') {
    Eagle3Config ecfg{};
    ecfg.kv_recent_tokens =
        parse_eagle3_kv_window_env(std::getenv("ARCJET_EAGLE3_KV_WINDOW"), 2048u);
    Eagle3HostCallbacks ehost{};
    ehost.expected_hidden_size = D;
    ehost.embed_user_data = const_cast<Qwen4Weights*>(weights_);
    ehost.embed_fn = [](void* ud, uint32_t token_id, float* out_hidden) {
      const auto* w = static_cast<const Qwen4Weights*>(ud);
      if (w == nullptr) return;
      auto rr = w->read_tok_embd_row(token_id, out_hidden);
      if (!rr.ok()) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed)) {
          std::fprintf(stderr,
                       "[MTP] WARNING: EAGLE-3 read_tok_embd_row(tok=%u) failed: %s\n",
                       token_id, rr.message().c_str());
        }
        std::memset(out_hidden, 0, static_cast<size_t>(w->config().hidden_size) * sizeof(float));
      }
    };
    auto er = eagle3_drafter_.load(e3_path, ehost, ecfg);
    if (er.ok()) {
      cascade_hist_scratch_.reserve(static_cast<size_t>(state_->max_context_rows()) + 1u);
      eagle3_tap_layers_ = resolve_eagle3_tap_layers(L, &eagle3_drafter_.header());
      const uint64_t tap_bytes =
          3ULL * xe::seq::kDeltaNetTapeMaxRows * static_cast<uint64_t>(FLAT) * sizeof(float);
      auto th = allocator_->alloc_host_handoff(tap_bytes);
      if (th.ok()) {
        eagle3_tap_res_hc_host_ = static_cast<float*>(th.value());
        eagle3_aux_host_.assign(static_cast<size_t>(xe::seq::kDeltaNetTapeMaxRows) * 3u * D, 0.0f);
        eagle3_commit_aux_scratch_.assign(
            static_cast<size_t>(xe::seq::kDeltaNetTapeMaxRows) * 3u * D, 0.0f);
        std::fprintf(stderr,
                     "[MTP] EAGLE-3 CPU drafter loaded (%s, taps={%u,%u,%u}, kv_win=%u, isa=%s)\n",
                     e3_path, eagle3_tap_layers_[0], eagle3_tap_layers_[1], eagle3_tap_layers_[2],
                     ecfg.kv_recent_tokens, eagle3_isa_name(eagle3_drafter_.active_isa()));
      } else {
        std::fprintf(stderr,
                     "[MTP] WARNING: EAGLE-3 tap staging alloc failed (%s); falling back to blk.40\n",
                     th.message().c_str());
        eagle3_drafter_.reset();
      }
    } else {
      std::fprintf(stderr,
                   "[MTP] WARNING: Failed to load ARCJET_EAGLE3_MODEL='%s' (%s); falling back to "
                   "screened blk.40 K=3\n",
                   e3_path, er.message().c_str());
    }
  }

  // 5. Tiny USM_Host handoff buffers (sized for `verify_init_rows` so TreeWY B<=16 never overflows!)
  auto r_ha =
      allocator_->alloc_host_handoff(static_cast<uint64_t>(verify_init_rows) * sizeof(uint32_t));
  if (!r_ha.ok()) {
    shutdown();
    return Result<void>::Err(r_ha.error(), r_ha.message());
  }
  verify_argmax_host_ = static_cast<uint32_t*>(r_ha.value());

  auto r_hd =
      allocator_->alloc_host_handoff(static_cast<uint64_t>(verify_init_rows) * sizeof(uint32_t));
  if (!r_hd.ok()) {
    shutdown();
    return Result<void>::Err(r_hd.error(), r_hd.message());
  }
  draft_tokens_host_ = static_cast<uint32_t*>(r_hd.value());

  auto r_hl =
      allocator_->alloc_host_handoff(static_cast<uint64_t>(kMaxVerifyM) * V * sizeof(float));
  if (!r_hl.ok()) {
    shutdown();
    return Result<void>::Err(r_hl.error(), r_hl.message());
  }
  verify_logits_host_ = static_cast<float*>(r_hl.value());

  auto r_hvtk = allocator_->alloc_host_handoff(
      static_cast<uint64_t>(verify_init_rows) * sizeof(xe::gemv::TokenSelectTopKOutput));
  if (!r_hvtk.ok()) {
    shutdown();
    return Result<void>::Err(r_hvtk.error(), r_hvtk.message());
  }
  verify_topk_host_ = static_cast<xe::gemv::TokenSelectTopKOutput*>(r_hvtk.value());

  auto r_hdtk = allocator_->alloc_host_handoff(
      static_cast<uint64_t>(kMaxDraftK) * sizeof(xe::gemv::TokenSelectTopKOutput));
  if (!r_hdtk.ok()) {
    shutdown();
    return Result<void>::Err(r_hdtk.error(), r_hdtk.message());
  }
  draft_topk_host_ = static_cast<xe::gemv::TokenSelectTopKOutput*>(r_hdtk.value());

  auto r_hdgc = allocator_->alloc_host_handoff(
      static_cast<uint64_t>(kMaxDraftK) * sizeof(DraftGreedyConfRow));
  if (!r_hdgc.ok()) {
    shutdown();
    return Result<void>::Err(r_hdgc.error(), r_hdgc.message());
  }
  draft_greedy_conf_host_ = static_cast<DraftGreedyConfRow*>(r_hdgc.value());

  // 5b. Draft-only shadow lm_head (Ticket 13; verify keeps the full-precision head)
  {
    auto r_dh = build_draft_head();
    if (!r_dh.ok()) {
      shutdown();
      return r_dh;
    }
  }

  // 5c. Ticket 25: wide copy-block buffers (default on; no-op with ARCJET_COPY_BLOCK=0). Must precede every
  // graph recording: graphs bake the (possibly rebound) verify / rollback buffer pointers.
  {
    auto r_wide = init_wide_resources();
    if (!r_wide.ok()) {
      shutdown();
      return r_wide;
    }
  }

  // Ticket 25: init_wide_resources() may rebind saved_dn_slices_[l].k_dev to wide_arena_;
  // keep slot 0 synchronized with the live rollback k_dev slice.
  for (uint32_t l = 0u; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa && l < saved_dn_k_slots_[0].size()) {
      saved_dn_k_slots_[0][l] = saved_dn_slices_[l].k_dev;
      if (lazy_k_slot1_arena_ == nullptr && l < saved_dn_k_slots_[1].size()) {
        saved_dn_k_slots_[1][l] = saved_dn_slices_[l].k_dev;
      }
    }
  }

  // 5d. v1.6 Ticket 07: populate single-dispatch BF16 DeltaNet batch tape-replay element offset
  //     table AFTER init_wide_resources() so `saved_dn_slices_[l].k_dev` reflects its final arena!
  if (dn_bf16 && rollback_mode_ == MtpRollbackMode::kPingPongTape &&
      bf16_tape_offsets_dev_ != nullptr && num_dn_layers_ > 0u) {
    std::vector<uint64_t> host_offs(static_cast<size_t>(num_dn_layers_) * 5u, 0ULL);
    const float* k_base = nullptr;
    const float* td_base = reinterpret_cast<const float*>(tape_dev_);
    const float* tc_base = reinterpret_cast<const float*>(tape_dev_);
    const uint16_t* sa_base = reinterpret_cast<const uint16_t*>(state_->recurrent_arena_dev());
    const uint16_t* sb_base = reinterpret_cast<const uint16_t*>(ssm_shadow_dev_);
    for (uint32_t l = 0u; l < L; ++l) {
      if (!weights_->layers()[l].is_qsa) {
        k_base = saved_dn_slices_[l].k_dev;
        break;
      }
    }
    uint32_t dn_idx = 0u;
    for (uint32_t l = 0u; l < L; ++l) {
      if (!weights_->layers()[l].is_qsa) {
        host_offs[static_cast<size_t>(dn_idx) * 5u + 0u] =
            static_cast<uint64_t>(saved_dn_slices_[l].k_dev - k_base);
        host_offs[static_cast<size_t>(dn_idx) * 5u + 1u] =
            static_cast<uint64_t>(tape_delta_layer_[l] - td_base);
        host_offs[static_cast<size_t>(dn_idx) * 5u + 2u] =
            static_cast<uint64_t>(tape_decay_layer_[l] - tc_base);
        host_offs[static_cast<size_t>(dn_idx) * 5u + 3u] =
            static_cast<uint64_t>(state_->deltanet_states()[l].ssm_state_bf16 - sa_base);
        host_offs[static_cast<size_t>(dn_idx) * 5u + 4u] =
            static_cast<uint64_t>(ssm_shadow_layer_bf16_[l] - sb_base);
        ++dn_idx;
      }
    }
    auto r_off = allocator_->upload_to_device(
        bf16_tape_offsets_dev_, host_offs.data(), host_offs.size() * sizeof(uint64_t));
    if (!r_off.ok()) {
      shutdown();
      return r_off;
    }
  }

  // 5e. v1.6 Ticket 07: calibrate AdaptiveKController cost models for active Wave-1/Wave-2 paths.
  {
    const bool v16_xmx = xe::mtp::xmx_verify_enabled();
    const bool v16_screen = has_screened_verify_lm_head();
    const bool v16_qsa = state_->qsa_indexer_i8_enabled();
    if (v16_xmx || v16_screen || dn_bf16 || v16_qsa) {
      adaptive_ctrl_.set_cost_model(
          v16_adaptive_k_cost_model(v16_xmx, v16_screen, dn_bf16, v16_qsa));
      adaptive_ctrl_.set_cost_model_v2(
          v16_adaptive_k_cost_model_v2(v16_xmx, v16_screen, dn_bf16, v16_qsa));
    }
  }

  // 6. Command lists & host event
  auto r = mtp_cl_.init(ctx_, /*request_mutable=*/false);
  if (!r.ok()) {
    shutdown();
    return r;
  }
  r = verify_cl_.init(ctx_, /*request_mutable=*/false);
  if (!r.ok()) {
    shutdown();
    return r;
  }
  r = rollback_cl_.init(ctx_, /*request_mutable=*/false);
  if (!r.ok()) {
    shutdown();
    return r;
  }
  r = verify_engram_event_.init(ctx_);
  if (!r.ok()) {
    shutdown();
    return r;
  }

  // Probe mutable command-list support via cur_slot_graphs().full_accept_graph (recorded once up front!)
  auto& sg0 = cur_slot_graphs();
  r = ensure_mutable_cl(sg0.full_accept_graph);
  if (!r.ok()) {
    shutdown();
    return r;
  }
  mutable_supported_ = sg0.full_accept_graph.cl.is_mutable();
  sg0.radix_regime = false;
  sg0.radix_regime_valid = true;
  sg0.mrope_regime = false;
  sg0.mrope_regime_valid = true;
  if (mutable_supported_) {
    r = record_full_accept_graph();
    if (!r.ok()) {
      shutdown();
      return r;
    }
    r = ensure_mutable_cl(sg0.rollback_graph);
    if (!r.ok()) {
      shutdown();
      return r;
    }
    if (sg0.rollback_graph.cl.is_mutable()) {
      r = record_rollback_graph(sg0.rollback_graph,
                                rollback_mode_ == MtpRollbackMode::kPingPongTape);
      if (!r.ok()) {
        shutdown();
        return r;
      }
    }
    sg0.eager_stale = false;
  }

  // 6b. Ticket 21: KV-only prompt pass scratch. Nothing is allocated unless the pass is on
  //     (ARCJET_MTP_PROMPT_KV; default per kMtpPromptKvDefaultOn), so the A/B arms differ only by
  //     this one small arena and the pass itself.
  prompt_kv_enabled_ = false;
  prompt_kv_warned_ = false;
  prompt_kv_exact_ = false;
  prompt_kv_batch_ = 256u;
  {
    const char* env = std::getenv("ARCJET_MTP_PROMPT_KV");
    const MtpPromptKvEnv parsed = parse_mtp_prompt_kv_env(env);
    if (parsed == MtpPromptKvEnv::Invalid) {
      std::fprintf(stderr,
                   "[MTP] WARNING: invalid ARCJET_MTP_PROMPT_KV='%s' (expected 1|true|on or "
                   "0|false|off); the prompt-KV pass stays OFF\n",
                   env);
    }
    if (mtp_prompt_kv_resolve(parsed, kMtpPromptKvDefaultOn)) {
      // eh_proj runs as one GEMM of `batch * HC` rows; the GEMM workspace is preallocated for
      // M <= 2048 (xe_gemm_dispatch.cpp) and must never grow mid-serving, hence the row cap.
      const uint32_t chunk_cap =
          std::max<uint32_t>(std::min<uint32_t>(state_->max_chunk(), 2048u / std::max(HC, 1u)), 1u);
      uint32_t batch = std::min<uint32_t>(prompt_kv_batch_, chunk_cap);
      const char* be = std::getenv("ARCJET_MTP_PROMPT_KV_BATCH");
      if (be != nullptr && be[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(be, &end, 10);
        if (end != be && *end == '\0' && v >= 1ul && v <= static_cast<unsigned long>(chunk_cap)) {
          batch = static_cast<uint32_t>(v);
        } else {
          std::fprintf(stderr,
                       "[MTP] WARNING: ARCJET_MTP_PROMPT_KV_BATCH='%s' outside 1..%u; using %u\n",
                       be, chunk_cap, batch);
        }
      }
      BumpCarver pk;
      const uint64_t o_ids = pk.reserve(static_cast<uint64_t>(batch) * sizeof(uint32_t));
      const uint64_t o_eh2 = pk.reserve(static_cast<uint64_t>(batch) * HC * 2ULL * D * sizeof(float));
      const uint64_t o_hm2 = pk.reserve(static_cast<uint64_t>(batch) * FLAT * sizeof(float));
      const uint64_t bytes = std::max<uint64_t>(pk.total_bytes(), 4096ULL);
      auto r_pk = allocator_->alloc_device_arena(bytes);  // ADR-0003 headroom guard applies
      auto r_pcl = r_pk.ok() ? prompt_kv_cl_.init(ctx_, /*request_mutable=*/false)
                             : Result<void>::Ok();
      if (r_pk.ok() && r_pcl.ok()) {
        prompt_kv_arena_ = r_pk.value();
        prompt_kv_arena_bytes_ = bytes;
        prompt_kv_batch_ = batch;
        auto* b = static_cast<uint8_t*>(prompt_kv_arena_);
        pk_ids_dev_ = reinterpret_cast<uint32_t*>(b + o_ids);
        pk_eh_cat_dev_ = reinterpret_cast<float*>(b + o_eh2);
        pk_h_mtp_dev_ = reinterpret_cast<float*>(b + o_hm2);
        prompt_kv_enabled_ = true;
        const char* xe_env = std::getenv("ARCJET_MTP_PROMPT_KV_EXACT");
        prompt_kv_exact_ = (xe_env != nullptr && std::strcmp(xe_env, "1") == 0);
        const char* ce = std::getenv("ARCJET_MTP_PROMPT_KV_CHECK");
        prompt_kv_check_left_ = (ce != nullptr && std::strcmp(ce, "1") == 0) ? 3u : 0u;
        std::fprintf(stderr,
                     "[MTP] prompt-KV pass ENABLED (batch=%u rows, scratch=%.2f MiB%s)\n", batch,
                     static_cast<double>(bytes) / (1024.0 * 1024.0),
                     prompt_kv_exact_ ? ", EXACT small-M projections (diagnostic)" : "");
      } else {
        // Allocation or command list refused: keep today's behaviour (empty MTP prompt history).
        if (r_pk.ok()) allocator_->free_device_arena(r_pk.value());
        std::fprintf(stderr,
                     "[MTP] WARNING: prompt-KV pass disabled (scratch unavailable: %s)\n",
                     r_pk.ok() ? r_pcl.message().c_str() : r_pk.message().c_str());
      }
    } else {
      std::fprintf(stderr,
                   "[MTP] prompt-KV pass OFF (%s; the MTP layer starts every prompt with an empty "
                   "history)\n",
                   parsed == MtpPromptKvEnv::Off ? "ARCJET_MTP_PROMPT_KV opt-out"
                   : parsed == MtpPromptKvEnv::Invalid ? "invalid ARCJET_MTP_PROMPT_KV"
                                                       : "compiled-in default");
    }
  }

  finish_wide_init();  // Ticket 25: disables the wide path (loudly) if mutable graphs are missing
  if (mutable_supported_ && draft_vocab_tracker_.dynamic_capacity() > 0u &&
      dyn_vocab_updates_dev_ != nullptr) {
    auto r_dv = record_dyn_vocab_update_graph();
    if (!r_dv.ok()) {
      shutdown();
      return r_dv;
    }
  }
  if (mutable_supported_ && prompt_kv_enabled_) {
    auto r_uk = record_eager_upkeep_graphs();
    if (!r_uk.ok()) {
      shutdown();
      return r_uk;
    }
  }
  adaptive_ctrl_.reset(cfg_.clamped_k());
  stats_.adaptive_v2 = (cfg_.adaptive_k && adaptive_ctrl_.adaptive_v2_active()) ? 1u : 0u;
  mtp_kv_dirty_end_ = 0;
  prompt_hist_.on_reset();
  lookup_proposer_.clear();
  refresh_rollback_stats();
  stats_.lookup_index_bytes = lookup_proposer_.memory_bytes();
  stats_.copy_block_active = copy_block_active_;
  ready_ = true;
  // Ticket 14: say which rejection-recovery path this process is on (also on /health).
  std::fprintf(stderr,
               "[MTP] rollback mode: %s (requested: %s)%s\n",
               (rollback_mode_ == MtpRollbackMode::kPingPongTape) ? "tape" : "replay",
               (rollback_requested_ == MtpRollbackMode::kPingPongTape) ? "tape" : "replay",
               (rollback_mode_ != rollback_requested_) ? " -- DOWNGRADED, shape unsupported" : "");
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::record_hc_mix_small_m(
    runtime::PreRecordedCmdList& cl,
    const xe::XeExecContext& exec_nb,
    const HcLayerWeights& hc,
    const float* res_hc_dev,
    uint32_t M,
    bool with_inject,
    bool skip_norm,
    bool use_xmx_wide,
    const xe::mtp::VerifyDispatchOptions* dispatch_opts) {
  const auto& cfg = weights_->config();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t LR = cfg.hc_lowrank;

  if (!skip_norm) {
    auto r = xe::seq::grouped_rms_norm(exec_nb, res_hc_dev, hc.w_norm, state_->x_norm_dev, M, HC,
                                       D, cfg.rms_norm_eps);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  }

  auto run_hc_linear = [&](const xe::QuantMatrixView& W, const float* A, float* C) -> Result<void> {
    if (dispatch_opts != nullptr) {
      return verify_linear_op(exec_nb, W, A, C, M, /*is_router=*/false, *dispatch_opts);
    }
    return linear_op(exec_nb, W, A, C, M, use_xmx_wide, /*is_router=*/false);
  };

  // Decoupled M = 1..16 fused HC down (+ optional separate FP16_XE hc_inject) and HC up +
  // sigmoid + multi-stream collapse so mixed-dtype layers (e.g. UD-IQ4_XS Q8_0_XE down +
  // Q6_K_XE up, or blk.40 Q5_K_XE + Q5_K_XE) stay 100% fused across ALL M = 1..16!
  const HcFusedDownMode down_mode = hc_fused_down_mode(hc, M, with_inject, LR, HC);
  const xe::QuantMatrixView& w_dn = hc.fused_down_inject ? hc.w_down_inject : hc.w_down;
  const xe::QuantMatrixView* w_inj_opt =
      (with_inject && !hc.fused_down_inject) ? &hc.w_inject : nullptr;
  float* inj_out = with_inject ? state_->inject_dev : nullptr;

  if (down_mode == HcFusedDownMode::kW4G32Fp16Inj) {
    auto r = xe::mtp::hc_down_silu_split_w4_g32_fp16inj(
        exec_nb, w_dn, w_inj_opt, state_->x_norm_dev, state_->lo_dev, inj_out, M, LR, HC);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  } else if (down_mode == HcFusedDownMode::kW8G32Fp16Inj) {
    auto r = xe::mtp::hc_down_silu_split_w8_g32_fp16inj(
        exec_nb, w_dn, w_inj_opt, state_->x_norm_dev, state_->lo_dev, inj_out, M, LR, HC);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  } else if (down_mode == HcFusedDownMode::kQ5KXe) {
    auto r = xe::mtp::hc_down_silu_split_q5_k_xe(
        exec_nb, w_dn, w_inj_opt, state_->x_norm_dev, state_->lo_dev, inj_out, M, LR, HC);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  } else if (down_mode == HcFusedDownMode::kLegacySmallM) {
    auto r = xe::mtp::hc_down_silu_split_small_m(
        exec_nb, w_dn, state_->x_norm_dev, state_->lo_dev, inj_out, M, LR, HC);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  } else if (hc.fused_down_inject) {
    auto r = run_hc_linear(hc.w_down_inject, state_->x_norm_dev, state_->down_inject_dev);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = xe::seq::hc_down_silu_split(exec_nb, state_->down_inject_dev, state_->lo_dev, inj_out, M,
                                    LR, HC, hc.w_down_inject.rows);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  } else {
    auto r = run_hc_linear(hc.w_down, state_->x_norm_dev, state_->down_inject_dev);
    if (!r.ok()) return r;
    if (with_inject) {
      r = run_hc_linear(hc.w_inject, state_->x_norm_dev, state_->inject_dev);
      if (!r.ok()) return r;
    }
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = xe::seq::hc_down_silu_split(exec_nb, state_->down_inject_dev, state_->lo_dev, nullptr, M,
                                    LR, HC, LR);
    if (!r.ok()) return r;
    if (with_inject) {
      r = xe::seq::hc_down_silu_split(exec_nb, state_->inject_dev, state_->lo_dev,
                                      state_->inject_dev, M, 0u, HC, HC);
      if (!r.ok()) return r;
    }
    r = cl.append_barrier();
    if (!r.ok()) return r;
  }

  // Fused single-launch HC up + sigmoid + multi-stream collapse across ALL M = 1..16 (zero
  // gate_hc DRAM traffic!).
  const HcFusedUpMode up_mode = hc_fused_up_mode(hc, M, D, HC);
  if (up_mode == HcFusedUpMode::kW4G32) {
    auto r = xe::mtp::hc_up_mix_collapse_w4_g32(exec_nb, hc.w_up, state_->lo_dev,
                                                state_->x_norm_dev, state_->mixed_dev, M, HC, D);
    if (!r.ok()) return r;
    return cl.append_barrier();
  }
  if (up_mode == HcFusedUpMode::kW8G32) {
    auto r = xe::mtp::hc_up_mix_collapse_w8_g32(exec_nb, hc.w_up, state_->lo_dev,
                                                state_->x_norm_dev, state_->mixed_dev, M, HC, D);
    if (!r.ok()) return r;
    return cl.append_barrier();
  }
  if (up_mode == HcFusedUpMode::kQ5KXe) {
    auto r = xe::mtp::hc_up_mix_collapse_q5_k_xe(exec_nb, hc.w_up, state_->lo_dev,
                                                 state_->x_norm_dev, state_->mixed_dev, M, HC, D);
    if (!r.ok()) return r;
    return cl.append_barrier();
  }
  if (up_mode == HcFusedUpMode::kQ6KXe) {
    auto r = xe::mtp::hc_up_mix_collapse_q6_k_xe(exec_nb, hc.w_up, state_->lo_dev,
                                                 state_->x_norm_dev, state_->mixed_dev, M, HC, D);
    if (!r.ok()) return r;
    return cl.append_barrier();
  }
  if (up_mode == HcFusedUpMode::kLegacySmallM) {
    auto r = xe::mtp::hc_up_mix_collapse_small_m(exec_nb, hc.w_up, state_->lo_dev,
                                                 state_->x_norm_dev, state_->mixed_dev, M, HC, D);
    if (!r.ok()) return r;
    return cl.append_barrier();
  }

  auto r = run_hc_linear(hc.w_up, state_->lo_dev, state_->gate_hc_dev);
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;
  if (hc_fuse_mix_norm_enabled_ && xe::seq::hc_mix_collapse_rms_norm_f4_eligible(D, HC)) {
    r = xe::seq::hc_mix_collapse_q8(exec_nb, state_->x_norm_dev, state_->gate_hc_dev,
                                    state_->mixed_dev, nullptr, nullptr, M, HC, D);
  } else {
    r = xe::seq::hc_mix_collapse(exec_nb, state_->x_norm_dev, state_->gate_hc_dev, state_->mixed_dev,
                                 M, HC, D);
  }
  if (!r.ok()) return r;
  return cl.append_barrier();
}

// ============================================================================
// Pre-Recorded Mutable Chained K-Step Greedy Draft Graph (K = 1..4)
// ============================================================================

Result<void> Qwen4MtpRunner::record_draft_greedy_graph(runtime::PreRecordedCmdList& cl,
                                                       uint32_t K,
                                                       bool use_qsa_mask,
                                                       runtime::GpuTimestampProfiler* profiler,
                                                       std::vector<uint32_t>* ts_slots,
                                                       std::vector<uint8_t>* ts_tags,
                                                       bool sampled,
                                                       float sample_temperature,
                                                       float sample_top_p,
                                                       float sample_min_p) {
#ifndef ARCJET_ENABLE_GPU
  (void)cl; (void)K; (void)use_qsa_mask; (void)profiler; (void)ts_slots; (void)ts_tags;
  (void)sampled; (void)sample_temperature; (void)sample_top_p; (void)sample_min_p;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const auto& cfg = weights_->config();
  const auto& mtp = weights_->mtp();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t idx_nh = weights_->indexer_n_heads();
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const bool radix_active =
      xe::seq::qsa_radix_long_context_active(qsa_radix_topk_enabled_, state_->seq_len());
  const bool mrope_active = state_->rope().active();
  const uint32_t mrope_sec_h = Qwen4Config::qsa_mrope_section[1];
  const uint32_t mrope_sec_w = Qwen4Config::qsa_mrope_section[2];
  if (mrope_active) {
    if (state_->kv_quant_mode() != KvQuantMode::Q8G32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "MTP draft graph: 3-axis M-RoPE requires Q8G32 KV");
    }
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) return eb;
  }
  const bool can_fuse_combine_norm = ((D & 3u) == 0u && D <= 2048u);
  // v15 T16 draft blk.40 fusions (env toggles allow NAS A/B; default on).
  const bool fuse_embed_eh =
      !env_flag_is_false(std::getenv("ARCJET_MTP_DRAFT_FUSED_EMBED")) &&
      xe::mtp::draft_embed_eh_supported(weights_->tok_embd());
  const bool fuse_post_ffn_gate =
      can_fuse_combine_norm &&
      !env_flag_is_false(std::getenv("ARCJET_MTP_DRAFT_FUSED_POSTFFN"));
  const bool fuse_hc_enabled =
      !env_flag_is_false(std::getenv("ARCJET_MTP_DRAFT_FUSED_HC"));
  xe::mtp::DraftHcMixGeometry hc_geo_attn{};
  xe::mtp::DraftHcMixGeometry hc_geo_ffn{};
  xe::mtp::DraftHcMixGeometry hc_geo_head{};
  const bool fuse_hc_attn =
      fuse_hc_enabled &&
      xe::mtp::draft_hc_mix_geometry(mtp.hc_attn.w_down_inject, mtp.hc_attn.w_down,
                                     mtp.hc_attn.w_up, cfg.hc_lowrank, HC, D,
                                     /*with_inject=*/true, mtp.hc_attn.fused_down_inject,
                                     hc_geo_attn);
  const bool fuse_hc_ffn =
      fuse_hc_enabled &&
      xe::mtp::draft_hc_mix_geometry(mtp.hc_ffn.w_down_inject, mtp.hc_ffn.w_down,
                                     mtp.hc_ffn.w_up, cfg.hc_lowrank, HC, D,
                                     /*with_inject=*/true, mtp.hc_ffn.fused_down_inject,
                                     hc_geo_ffn);
  const bool fuse_hc_head =
      fuse_hc_enabled &&
      xe::mtp::draft_hc_mix_geometry(mtp.hc_head.w_down_inject, mtp.hc_head.w_down,
                                     mtp.hc_head.w_up, cfg.hc_lowrank, HC, D,
                                     /*with_inject=*/false, mtp.hc_head.fused_down_inject,
                                     hc_geo_head);

  auto r = cl.reset();
  if (!r.ok()) return r;
  if (cl.is_mutable()) {
    // Ticket 15: 4 extra patches per draft step (adaptive QSA split count on split + reduce);
    // v1.6 Ticket 07 adds 8 patches per step when multi-WG radix top-K is enabled.
    const size_t per_step = (sampled ? 24u : 16u) + (radix_active ? 8u : 0u);
    cl.reserve_mutable_patches(static_cast<size_t>(K) * per_step);
  }

  xe::XeExecContext exec_nb{};
  exec_nb.ctx = ctx_;
  exec_nb.modules = modules_;
  exec_nb.cmd_list = cl.raw_cmd_list();
  exec_nb.auto_barrier = false;

  auto run_draft_hc_mix = [&](const HcLayerWeights& hc, const float* res_hc_dev,
                              bool with_inject, bool skip_norm, bool fused,
                              const xe::mtp::DraftHcMixGeometry& geo) -> Result<void> {
    if (fused) {
      return record_draft_hc_mix_fused(cl, exec_nb, cfg, modules_, state_, hc, res_hc_dev,
                                       with_inject, skip_norm, geo);
    }
    return record_hc_mix_small_m(cl, exec_nb, hc, res_hc_dev, 1u, with_inject, skip_norm);
  };

  uint32_t ts_cursor = 0u;
  auto mark_ts = [&](uint8_t tag) -> Result<void> {
    if (!profiler || !profiler->is_initialized() || !ts_slots || !ts_tags ||
        ts_cursor >= profiler->max_slots()) {
      return Result<void>::Ok();
    }
    auto tr = cl.append_write_global_timestamp(profiler->slot_ptr(ts_cursor));
    if (!tr.ok()) return tr;
    ts_slots->push_back(ts_cursor++);
    ts_tags->push_back(tag);
    return Result<void>::Ok();
  };

  // Upload cur_token (4 B) into draft_tokens_dev_[0]
  r = mark_ts(0u);
  if (!r.ok()) return r;
  r = cl.append_memcpy(draft_tokens_dev_, state_->token_ids_host(), sizeof(uint32_t));
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  const bool want_greedy_conf =
      (!sampled) && (draft_stop_cfg_.enabled || draft_log_fp_ != nullptr) &&
      (draft_greedy_conf_host_ != nullptr) && (draft_greedy_conf_dev_ != nullptr) &&
      (draft_greedy_sentinel_dev_ != nullptr);

  for (uint32_t j = 0u; j < K; ++j) {
    const float* h_in = (j == 0u) ? h_backbone_last_dev_ : h_mtp_cur_dev_;

    // 1. Embedding + EH fusion + eh_proj
    r = mark_ts(1u);
    if (!r.ok()) return r;
    if (fuse_embed_eh) {
      // v15 T16: single launch for embedding lookup + EH RMSNorm + concat (bit-identical).
      r = xe::mtp::draft_embed_eh_f32(exec_nb, weights_->tok_embd(), draft_tokens_dev_ + j, h_in,
                                      mtp.w_e_norm, mtp.w_h_norm, eh_cat_dev_, HC, D,
                                      cfg.rms_norm_eps);
      if (!r.ok()) return r;
    } else {
      r = xe::gemv::embed_lookup_f32(exec_nb, weights_->tok_embd(), draft_tokens_dev_ + j, 1u,
                                     state_->tok_emb_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = xe::mtp::eh_fuse_concat(exec_nb, state_->tok_emb_dev, h_in, mtp.w_e_norm, mtp.w_h_norm,
                                  eh_cat_dev_, 1u, HC, D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
    }
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = xe::mtp::small_m_matmul_f32(exec_nb, mtp.w_eh_proj, eh_cat_dev_, h_mtp_cur_dev_, HC);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;

    // 2. Attention sub-block (HC attn -> QSA -> combine)
    r = mark_ts(2u);
    if (!r.ok()) return r;
    r = run_draft_hc_mix(mtp.hc_attn, h_mtp_cur_dev_, /*with_inject=*/true,
                         /*skip_norm=*/false, fuse_hc_attn, hc_geo_attn);
    if (!r.ok()) return r;

    r = mark_ts(3u);
    if (!r.ok()) return r;
    const auto& q = mtp.qsa;
    // Exact lossless QSA_SKIP for blk.40 draft: omit dead idx_q_proj when !use_qsa_mask, and omit
    // idx_k_proj + indexer update too when the immutable context ceiling fits inside indexer_budget.
    const bool skip_idx_q_draft = qsa_skip_enabled_ && !use_qsa_mask;
    const bool skip_idx_k_draft =
        skip_idx_q_draft && state_->max_context_rows() > 0u &&
        state_->max_context_rows() <= cfg.indexer_budget;
    // v15 T02: one fused W4_XE launch for active QSA input projections (ARCJET_MTP_FUSED_PROJ=0
    // disables).
    xe::QuantMatrixView qsa_ws[5] = {q.wq, q.wk, q.wv, {}, {}};
    float* qsa_ys[5] = {state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev,
                        nullptr, nullptr};
    uint32_t qsa_proj_n = 3u;
    if (!skip_idx_q_draft) {
      qsa_ws[qsa_proj_n] = q.idx_q_proj;
      qsa_ys[qsa_proj_n] = state_->qsa_idx_q_raw_dev;
      ++qsa_proj_n;
    }
    if (!skip_idx_k_draft) {
      qsa_ws[qsa_proj_n] = q.idx_k_proj;
      qsa_ys[qsa_proj_n] = state_->qsa_idx_k_raw_dev;
      ++qsa_proj_n;
    }
    const bool fuse_qsa_proj =
        !env_flag_is_false(std::getenv("ARCJET_MTP_FUSED_PROJ")) &&
        xe::mtp::draft_multi_w4_gemv_compatible(qsa_ws, qsa_proj_n);
    if (fuse_qsa_proj) {
      r = xe::mtp::draft_multi_w4_gemv_f32(exec_nb, state_->mixed_dev, qsa_ws, qsa_ys, qsa_proj_n);
      if (!r.ok()) return r;
    } else {
      for (uint32_t pi = 0u; pi < qsa_proj_n; ++pi) {
        r = xe::gemv::matvec_f32(exec_nb, qsa_ws[pi], state_->mixed_dev, qsa_ys[pi]);
        if (!r.ok()) return r;
      }
    }
    r = cl.append_barrier();
    if (!r.ok()) return r;

    // QSA prepare_qkv (mutable arg 11 = patched_draft_pos_[j])
    const uint32_t* step_pos3 = mrope_active ? (state_->vision_pos3() + 3u * j) : nullptr;
    {
      uint64_t cmd_id = 0;
      if (cl.is_mutable()) {
        auto cid = cl.next_mutable_command_id();
        if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
        cmd_id = cid.value();
      }
      if (mrope_active) {
        r = xe::seq::qsa_prepare_qkv_q8g32_mrope(
            exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev,
            q.q_norm, q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
            reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
            reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), nullptr, nullptr,
            patched_draft_pos_[j], 1u, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
            cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps,
            step_pos3, mrope_sec_h, mrope_sec_w);
      } else if (state_->kv_quant_mode() == KvQuantMode::Q8G32) {
        r = xe::seq::qsa_prepare_qkv_q8g32(
            exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev,
            q.q_norm, q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
            reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
            reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), nullptr, nullptr,
            patched_draft_pos_[j], 1u, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
            cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps);
      } else {
        r = xe::seq::qsa_prepare_qkv(exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev,
                                     state_->qsa_v_raw_dev, q.q_norm, q.k_norm, state_->qsa_q_dev,
                                     state_->qsa_gate_dev, mtp_qsa_state_.k_cache,
                                     mtp_qsa_state_.v_cache, nullptr, nullptr, patched_draft_pos_[j],
                                     1u, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
                                     cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
                                     cfg.rms_norm_eps);
      }
      if (!r.ok()) return r;
      if (cl.is_mutable()) {
        r = cl.register_mutable_u32_arg(cmd_id, 11u, &patched_draft_pos_[j]);
        if (!r.ok()) return r;
      }
    }

    const bool draft_i8_ready =
        mtp_i8_enabled_ && mtp_qsa_state_.idx_k_pool_i8 != nullptr &&
        mtp_qsa_state_.idx_k_pool_scale_fp16 != nullptr;
    xe::XeMutableU32Patcher mut_draft_pos{};
    if (cl.is_mutable()) {
      mut_draft_pos.user = &cl;
      mut_draft_pos.next_cmd_id = &cmdlist_next_id_cb;
      mut_draft_pos.register_u32 = &cmdlist_reg_u32_cb;
      mut_draft_pos.value_ptr = &patched_draft_pos_[j];
    }

    if (skip_idx_k_draft) {
      r = cl.append_barrier();
      if (!r.ok()) return r;
    } else if (qsa_i8_verify_enabled_ && draft_i8_ready) {
      // v1.6 Ticket 04/07: single-launch fused Q + K_raw + conditional FP16/INT8 K_pool update
      if (mrope_active) {
        r = xe::seq::qsa_indexer_update_i8_mrope(
            exec_nb, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm,
            q.idx_k_norm, state_->qsa_idx_q_dev, mtp_qsa_state_.idx_k_raw,
            mtp_qsa_state_.idx_k_pool, mtp_qsa_state_.idx_k_pool_i8,
            mtp_qsa_state_.idx_k_pool_scale_fp16, patched_draft_pos_[j], 1u, idx_nh, idx_hd,
            cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps, step_pos3,
            state_->vision_pool_pos3(), mrope_sec_h, mrope_sec_w, xe::seq::PagedKvDesc{},
            cl.is_mutable() ? &mut_draft_pos : nullptr);
      } else {
        r = xe::seq::qsa_indexer_update_i8(
            exec_nb, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm,
            q.idx_k_norm, state_->qsa_idx_q_dev, mtp_qsa_state_.idx_k_raw,
            mtp_qsa_state_.idx_k_pool, mtp_qsa_state_.idx_k_pool_i8,
            mtp_qsa_state_.idx_k_pool_scale_fp16, patched_draft_pos_[j], 1u, idx_nh, idx_hd,
            cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps,
            xe::seq::PagedKvDesc{}, cl.is_mutable() ? &mut_draft_pos : nullptr);
      }
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    } else {
      // Fused indexer Q + K_raw + conditional K_pool update (mutable arg 7 = patched_draft_pos_[j])
      if (mrope_active) {
        r = xe::seq::qsa_indexer_update_mrope(
            exec_nb, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm,
            q.idx_k_norm, state_->qsa_idx_q_dev, mtp_qsa_state_.idx_k_raw,
            mtp_qsa_state_.idx_k_pool, patched_draft_pos_[j], 1u, idx_nh, idx_hd,
            cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps, step_pos3,
            state_->vision_pool_pos3(), mrope_sec_h, mrope_sec_w,
            cl.is_mutable() ? &mut_draft_pos : nullptr);
        if (!r.ok()) return r;
      } else {
        auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_q_kraw_kpool_decode_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        uint32_t a = 0;
        r = ze_set_arg(k, a++, state_->qsa_idx_q_raw_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_idx_k_raw_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, q.idx_q_norm); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, q.idx_k_norm); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_idx_q_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_raw); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_draft_pos_[j]); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, idx_nh); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.qsa_rotary_dim); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.qsa_rope_theta); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.rms_norm_eps); if (!r.ok()) return r;

        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = ze_launch_1d(exec_nb, k, idx_nh + 1u, 64u);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_draft_pos_[j]);
          if (!r.ok()) return r;
        }
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;

      if (draft_i8_ready) {
        // Ticket 03: incremental INT8 pool for the pool completed by this draft token (num_pools is
        // 0 on non-boundary steps; the kernel early-returns).
        auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_k_pool_i8_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        const uint32_t* null_pt = nullptr;
        uint32_t a = 0;
        r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool_i8); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool_scale_fp16); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_draft_pool_[j]); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_draft_num_pools_[j]); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = ze_launch_1d(exec_nb, k, 1u, 16u);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 5u, &patched_draft_pool_[j]);
          if (!r.ok()) return r;
          r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_draft_num_pools_[j]);
          if (!r.ok()) return r;
        }
        if (use_qsa_mask) {
          r = cl.append_barrier();
          if (!r.ok()) return r;
        }
      }
    }

    if (use_qsa_mask) {
      const uint32_t one = 1u;
      if (qsa_i8_verify_enabled_ && draft_i8_ready) {
        r = xe::seq::qsa_indexer_scores_i8_verify(
            exec_nb, state_->qsa_idx_q_dev, mtp_qsa_state_.idx_k_pool_i8,
            mtp_qsa_state_.idx_k_pool_scale_fp16, state_->qsa_idx_scores_dev, patched_draft_pos_[j],
            1u, idx_nh, idx_hd, kpool, cfg.indexer_budget, xe::seq::PagedKvDesc{},
            cl.is_mutable() ? &mut_draft_pos : nullptr);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      } else if (draft_i8_ready) {
        auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_scores_i8_xmx_prefill_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        const uint32_t* null_pt = nullptr;
        uint32_t a = 0;
        r = ze_set_arg(k, a++, state_->qsa_idx_q_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool_i8); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool_scale_fp16); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_idx_scores_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_draft_pos_[j]); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.indexer_budget); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_draft_score_blocks_[j]); if (!r.ok()) return r;
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = ze_launch_1d(exec_nb, k, mtp_i8_score_wgs(1u), 64u);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_draft_pos_[j]);
          if (!r.ok()) return r;
          r = cl.register_mutable_u32_arg(cmd_id, 11u, &patched_draft_score_blocks_[j]);
          if (!r.ok()) return r;
        }
        r = cl.append_barrier();
        if (!r.ok()) return r;
      } else {
        auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_scores_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        uint32_t a = 0;
        r = ze_set_arg(k, a++, state_->qsa_idx_q_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_idx_scores_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_draft_pos_[j]); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, idx_nh); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.indexer_budget); if (!r.ok()) return r;
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = ze_launch_1d(exec_nb, k, kMtpIdxScoreWgs, 64u);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 3u, &patched_draft_pos_[j]);
          if (!r.ok()) return r;
        }
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
      if (radix_active) {
        r = xe::seq::qsa_indexer_select_compact_partitioned(
            exec_nb, state_->qsa_idx_scores_dev, nullptr, nullptr, patched_draft_pos_[j], 1u, kpool,
            cfg.indexer_budget, /*forced_partitions=*/0u,
            cl.is_mutable() ? &mut_draft_pos : nullptr, state_->qsa_visible_mask_dev,
            /*visible_mask_stride=*/0u);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      } else {
        auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_select_from_scores_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        uint32_t a = 0;
        r = ze_set_arg(k, a++, state_->qsa_idx_scores_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_visible_mask_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_draft_pos_[j]); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.indexer_budget); if (!r.ok()) return r;
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = ze_launch_1d(exec_nb, k, 1u, 256u);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 2u, &patched_draft_pos_[j]);
          if (!r.ok()) return r;
        }
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
    }

    // QSA Flash Decode (GQA-8 Split-S when head_dim==256, else SG=16)
    const uint32_t use_mask_u32 = use_qsa_mask ? 1u : 0u;
    const uint32_t one = 1u;
    if (qsa_split_scratch_dev_ != nullptr) {
      const uint32_t gqa_group = cfg.qsa_num_attention_heads / cfg.qsa_num_kv_heads;
      const uint32_t q_chunks = (gqa_group + 7u) >> 3;
      // Ticket 15: adaptive decode splits on a fixed max-split grid and fixed max-split split_ml
      // base. `num_splits` is patched per draft step from `patched_draft_pos_[j]`; non-mutable
      // recordings bake the adaptive value for the current position.
      const uint32_t split_wgs = cfg.qsa_num_kv_heads * q_chunks * 32u;
      float* split_acc = qsa_split_scratch_dev_;
      float* split_ml = split_acc + static_cast<size_t>(cfg.qsa_num_attention_heads) * 32u * 256u;
      const uint32_t splits_arg =
          cl.is_mutable() ? patched_draft_splits_[j]
                          : xe::seq::qsa_decode_splits(patched_draft_pos_[j], 1u);
      {
        const char* split_kname =
            (state_->kv_quant_mode() == KvQuantMode::Q8G32)
                ? (xe::seq::qsa_q8g32_split_fast_enabled()
                       ? "qsa_flash_decode_gqa8_split_q8g32_kernel"
                       : "qsa_flash_decode_gqa8_split_q8g32_legacy_kernel")
                : "qsa_flash_decode_gqa8_split_kernel";
        auto kres = modules_->get_kernel(kModQsa, split_kname);
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        uint32_t a = 0;
        r = ze_set_arg(k, a++, state_->qsa_q_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mtp_qsa_state_.k_cache); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mtp_qsa_state_.v_cache); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_visible_mask_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, split_acc); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, split_ml); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_draft_pos_[j]); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.qsa_num_attention_heads); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.qsa_num_kv_heads); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, splits_arg); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, use_mask_u32); if (!r.ok()) return r;
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = ze_launch_1d(exec_nb, k, split_wgs, 128u);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_draft_pos_[j]);
          if (!r.ok()) return r;
          r = cl.register_mutable_u32_arg(cmd_id, 10u, &patched_draft_splits_[j]);
          if (!r.ok()) return r;
        }
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
      {
        auto kres = modules_->get_kernel(kModQsa, "qsa_flash_decode_gqa8_reduce_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        float* null_f = nullptr;
        uint32_t a = 0;
        r = ze_set_arg(k, a++, split_acc); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, split_ml); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_gate_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_attn_gated_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.qsa_num_attention_heads); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, splits_arg); if (!r.ok()) return r;
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = ze_launch_1d(exec_nb, k, cfg.qsa_num_attention_heads * 2u, 64u);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_draft_splits_[j]);
          if (!r.ok()) return r;
        }
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
    } else {
      const char* sg16_kname = (state_->kv_quant_mode() == KvQuantMode::Q8G32)
                                   ? "qsa_flash_decode_sg16_q8g32_kernel"
                                   : "qsa_flash_decode_sg16_kernel";
      auto kres = modules_->get_kernel(kModQsa, sg16_kname);
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      float* null_f = nullptr;
      uint32_t a = 0;
      r = ze_set_arg(k, a++, state_->qsa_q_dev); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, state_->qsa_gate_dev); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, mtp_qsa_state_.k_cache); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, mtp_qsa_state_.v_cache); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, state_->qsa_visible_mask_dev); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, state_->qsa_attn_gated_dev); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, patched_draft_pos_[j]); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, cfg.qsa_num_attention_heads); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, cfg.qsa_num_kv_heads); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, cfg.qsa_head_dim); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, use_mask_u32); if (!r.ok()) return r;
      uint64_t cmd_id = 0;
      if (cl.is_mutable()) {
        auto cid = cl.next_mutable_command_id();
        if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
        cmd_id = cid.value();
      }
      r = ze_launch_1d(exec_nb, k, cfg.qsa_num_attention_heads, 16u);
      if (!r.ok()) return r;
      if (cl.is_mutable()) {
        r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_draft_pos_[j]);
        if (!r.ok()) return r;
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }

    r = xe::gemv::matvec_f32(exec_nb, q.wo, state_->qsa_attn_gated_dev, state_->y_sub_dev);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;

    // 3. Fused post-attn HC combine + pre-FFN HC mix
    r = mark_ts(2u);
    if (!r.ok()) return r;
    if (can_fuse_combine_norm) {
      r = launch_hc_combine_rms_norm_f4(exec_nb, modules_, h_mtp_cur_dev_, state_->y_sub_dev,
                                        state_->inject_dev, mtp.hc_ffn.w_norm, state_->x_norm_dev,
                                        1u, HC, D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = run_draft_hc_mix(mtp.hc_ffn, h_mtp_cur_dev_, /*with_inject=*/true,
                           /*skip_norm=*/true, fuse_hc_ffn, hc_geo_ffn);
      if (!r.ok()) return r;
    } else {
      r = xe::seq::hc_combine(exec_nb, h_mtp_cur_dev_, state_->y_sub_dev, state_->inject_dev, 1u,
                              HC, D);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = run_draft_hc_mix(mtp.hc_ffn, h_mtp_cur_dev_, /*with_inject=*/true,
                           /*skip_norm=*/false, fuse_hc_ffn, hc_geo_ffn);
      if (!r.ok()) return r;
    }

    // 4. MoE + Shared Expert FFN (Ticket 42: 4-barrier co-scheduled MoE when quantized!)
    r = mark_ts(4u);
    if (!r.ok()) return r;
    const auto& moe = mtp.moe;
    if (can_coschedule_moe(moe, coschedule_moe_enabled_)) {
      // Stage 1: w_sh_gate + w_sh_up + w_router (w_router last so its FP32 Split-K barrier doesn't
      // serialize w_sh_gate / w_sh_up) -> barrier 1
      // v15 T02: fuse w_sh_gate + w_sh_up into one W4_XE launch when compatible.
      const xe::QuantMatrixView sh_ws[2] = {moe.w_sh_gate, moe.w_sh_up};
      if (!env_flag_is_false(std::getenv("ARCJET_MTP_FUSED_PROJ")) &&
          xe::mtp::draft_multi_w4_gemv_compatible(sh_ws, 2u)) {
        float* const sh_ys[2] = {state_->moe_gate_dev, state_->moe_up_dev};
        r = xe::mtp::draft_multi_w4_gemv_f32(exec_nb, state_->mixed_dev, sh_ws, sh_ys, 2u);
        if (!r.ok()) return r;
      } else {
        r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_gate, state_->mixed_dev, state_->moe_gate_dev);
        if (!r.ok()) return r;
        r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_up, state_->mixed_dev, state_->moe_up_dev);
        if (!r.ok()) return r;
      }
      r = xe::gemv::matvec_f32(exec_nb, moe.w_router, state_->mixed_dev,
                               state_->moe_router_logits_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      // Stage 2: moe_router_topk_softmax + swiglu_mul(sh_gate, sh_up) -> barrier 2
      r = xe::seq::moe_router_topk_softmax(exec_nb, state_->moe_router_logits_dev,
                                           state_->moe_expert_ids_dev,
                                           state_->moe_expert_weights_dev, 1u, cfg.num_experts,
                                           cfg.num_experts_per_tok, router_tail_cfg_);
      if (!r.ok()) return r;
      r = xe::seq::swiglu_mul(exec_nb, state_->moe_gate_dev, state_->moe_up_dev,
                              state_->moe_gate_dev, cfg.shared_expert_intermediate_size);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      // Stage 3: moe_swiglu_decode (uses private h_dev, writes y_sub_dev) + w_sh_down (writes
      // moe_out_dev) -> barrier 3
      r = xe::gemv::moe_swiglu_decode(exec_nb, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down,
                                      state_->moe_expert_ids_dev, state_->moe_expert_weights_dev,
                                      cfg.num_experts_per_tok, state_->mixed_dev,
                                      state_->moe_gate_dev, state_->moe_up_dev, state_->moe_out_dev,
                                      state_->y_sub_dev);
      if (!r.ok()) return r;
      r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_down, state_->moe_gate_dev, state_->moe_out_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      // Stage 4: shared_expert_gate_add -> barrier 4 (v15 T16: skipped when fused into the
      // post-FFN HC combine below).
      if (!fuse_post_ffn_gate) {
        r = xe::seq::shared_expert_gate_add(exec_nb, state_->mixed_dev, moe.w_sh_gate_scalar,
                                            state_->moe_out_dev, state_->y_sub_dev, 1u, D);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
    } else {
      r = xe::gemv::matvec_f32(exec_nb, moe.w_router, state_->mixed_dev,
                               state_->moe_router_logits_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = xe::seq::moe_router_topk_softmax(exec_nb, state_->moe_router_logits_dev,
                                           state_->moe_expert_ids_dev,
                                           state_->moe_expert_weights_dev, 1u, cfg.num_experts,
                                           cfg.num_experts_per_tok, router_tail_cfg_);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = xe::gemv::moe_swiglu_decode(exec_nb, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down,
                                      state_->moe_expert_ids_dev, state_->moe_expert_weights_dev,
                                      cfg.num_experts_per_tok, state_->mixed_dev,
                                      state_->moe_gate_dev, state_->moe_up_dev, state_->moe_out_dev,
                                      state_->y_sub_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      // Shared expert (uses moe_gate_dev/moe_up_dev after moe_swiglu_decode completes)
      // v15 T02: fuse w_sh_gate + w_sh_up into one W4_XE launch when compatible.
      const xe::QuantMatrixView sh_ws[2] = {moe.w_sh_gate, moe.w_sh_up};
      if (!env_flag_is_false(std::getenv("ARCJET_MTP_FUSED_PROJ")) &&
          xe::mtp::draft_multi_w4_gemv_compatible(sh_ws, 2u)) {
        float* const sh_ys[2] = {state_->moe_gate_dev, state_->moe_up_dev};
        r = xe::mtp::draft_multi_w4_gemv_f32(exec_nb, state_->mixed_dev, sh_ws, sh_ys, 2u);
        if (!r.ok()) return r;
      } else {
        r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_gate, state_->mixed_dev, state_->moe_gate_dev);
        if (!r.ok()) return r;
        r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_up, state_->mixed_dev, state_->moe_up_dev);
        if (!r.ok()) return r;
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = xe::seq::swiglu_mul(exec_nb, state_->moe_gate_dev, state_->moe_up_dev,
                              state_->moe_gate_dev, cfg.shared_expert_intermediate_size);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_down, state_->moe_gate_dev, state_->moe_out_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      if (!fuse_post_ffn_gate) {
        r = xe::seq::shared_expert_gate_add(exec_nb, state_->mixed_dev, moe.w_sh_gate_scalar,
                                            state_->moe_out_dev, state_->y_sub_dev, 1u, D);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
    }

    // 5. Fused post-FFN HC combine + HC head collapse
    r = mark_ts(2u);
    if (!r.ok()) return r;
    if (fuse_post_ffn_gate) {
      // v15 T16: fused shared_expert_gate_add + hc_combine_rms_norm_f4 (bit-identical).
      r = launch_draft_shared_gate_hc_combine_rms_norm_f4(
          exec_nb, modules_, state_->mixed_dev, moe.w_sh_gate_scalar, state_->moe_out_dev,
          state_->y_sub_dev, h_mtp_cur_dev_, state_->inject_dev, mtp.hc_head.w_norm,
          state_->x_norm_dev, HC, D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = run_draft_hc_mix(mtp.hc_head, h_mtp_cur_dev_, /*with_inject=*/false,
                           /*skip_norm=*/true, fuse_hc_head, hc_geo_head);
      if (!r.ok()) return r;
    } else if (can_fuse_combine_norm) {
      r = launch_hc_combine_rms_norm_f4(exec_nb, modules_, h_mtp_cur_dev_, state_->y_sub_dev,
                                        state_->inject_dev, mtp.hc_head.w_norm, state_->x_norm_dev,
                                        1u, HC, D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = run_draft_hc_mix(mtp.hc_head, h_mtp_cur_dev_, /*with_inject=*/false,
                           /*skip_norm=*/true, fuse_hc_head, hc_geo_head);
      if (!r.ok()) return r;
    } else {
      r = xe::seq::hc_combine(exec_nb, h_mtp_cur_dev_, state_->y_sub_dev, state_->inject_dev, 1u,
                              HC, D);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = run_draft_hc_mix(mtp.hc_head, h_mtp_cur_dev_, /*with_inject=*/false,
                           /*skip_norm=*/false, fuse_hc_head, hc_geo_head);
      if (!r.ok()) return r;
    }

    // 6. Draft-only lm_head (Ticket 13): by default a 4-bit copy of the 40,282-row Qwen4 draft
    //    vocabulary (46.6 MB vs the 540.34 MB 8-bit head), remapped to real ids below; or the
    //    shared 8-bit head when ARCJET_MTP_DRAFT_HEAD=full. Verify always keeps the 8-bit head.
    r = mark_ts(5u);
    if (!r.ok()) return r;
    r = draft_head_matvec(exec_nb, verify_logits_dev_);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;

    // 7. On-device GPU token selection (greedy argmax or position-keyed Philox top-K sample),
    //    chaining chosen token directly into draft_tokens_dev_[j + 1] ON-GPU (zero host sync!).
    r = mark_ts(6u);
    if (!r.ok()) return r;
    const uint32_t draft_logits_n = draft_head_logit_rows();
    if (sampled) {
      xe::gemv::TokenSelectMutablePatcher patcher{};
      if (cl.is_mutable()) {
        patcher.user = &cl;
        patcher.next_cmd_id = &cmdlist_next_id_cb;
        patcher.register_u32 = &cmdlist_reg_u32_cb;
        patcher.inv_temp_bits = &patched_sample_inv_temp_bits_;
        patcher.top_p_bits = &patched_sample_top_p_bits_;
        patcher.min_p_bits = &patched_sample_min_p_bits_;
        patcher.top_k = &patched_sample_top_k_;
        patcher.seed_lo = &patched_sample_seed_lo_;
        patcher.seed_hi = &patched_sample_seed_hi_;
        patcher.seq_pos = &patched_draft_sample_pos_[j];
      }
      r = xe::gemv::token_select_sample(
          exec_nb, verify_logits_dev_, draft_logits_n, sample_temperature,
          patched_sample_top_k_, sample_top_p, patched_sample_seed_lo_, patched_sample_seed_hi_,
          patched_draft_sample_pos_[j], /*subseq=*/1u + j, select_scratch_,
          &select_scratch_.greedy_out_dev->token_id, /*use_wide_vocab_mode=*/false,
          draft_vocab_map_dev_, draft_topk_dev_ + j, cl.is_mutable() ? &patcher : nullptr,
          sample_min_p);
    } else if (want_greedy_conf) {
      // v3.0 pre-verify DraftStopPolicy (greedy): pre-seed `candidates[0]` with
      // `kTokenSelectInvalidId` (`0xFFFFFFFFu`) so all-`-Inf`/NaN rows (`actual_k == 0`, where
      // `token_select_radix_finalize` returns without overwriting `candidates[0]`) never chain
      // stale scratch IDs, then compute top-1 + full-vocab `z_all` in the same 1-submit graph.
      r = cl.append_memcpy(&select_scratch_.topk_out_dev->candidates[0],
                           &draft_greedy_sentinel_dev_->top0,
                           sizeof(xe::gemv::TokenSelectCandidate));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = xe::gemv::token_select_topk(exec_nb, verify_logits_dev_, draft_logits_n, /*top_k=*/1u,
                                      select_scratch_, /*compute_z_all=*/true,
                                      /*inv_temperature=*/1.0f, draft_vocab_map_dev_);
    } else {
      r = xe::gemv::token_select_argmax(exec_nb, verify_logits_dev_, draft_logits_n,
                                        select_scratch_, draft_vocab_map_dev_);
    }
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    if (want_greedy_conf) {
      // Preserve compact 24-byte (header + z_all + top-1 candidate) in packed buffer.
      r = cl.append_memcpy(draft_greedy_conf_dev_ + j, select_scratch_.topk_out_dev,
                           sizeof(DraftGreedyConfRow));
      if (!r.ok()) return r;
    }
    const uint32_t* selected_id_dev = want_greedy_conf
                                          ? &select_scratch_.topk_out_dev->candidates[0].id
                                          : &select_scratch_.greedy_out_dev->token_id;
    if (draft_vocab_map_dev_ != nullptr) {
      // Subset draft head: draft row index -> real token id, on-GPU (zero host sync).
      r = xe::gemv::token_select_remap(exec_nb, select_scratch_, draft_vocab_map_dev_,
                                       draft_logits_n, draft_tokens_dev_ + (j + 1u),
                                       selected_id_dev);
    } else {
      r = cl.append_memcpy(draft_tokens_dev_ + (j + 1u), selected_id_dev, sizeof(uint32_t));
    }
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  }

  // Final tiny D2H copy of K drafted token IDs (+ compact 24 B/step greedy z_all OR sampled probs)
  const bool copy_draft_topk =
      sampled && (draft_topk_host_ != nullptr) && (draft_topk_dev_ != nullptr);
  r = cl.append_memcpy(draft_tokens_host_, draft_tokens_dev_ + 1u,
                       static_cast<size_t>(K) * sizeof(uint32_t));
  if (!r.ok()) return r;
  if (copy_draft_topk) {
    r = cl.append_memcpy(draft_topk_host_, draft_topk_dev_,
                         static_cast<size_t>(K) * sizeof(xe::gemv::TokenSelectTopKOutput));
    if (!r.ok()) return r;
  } else if (want_greedy_conf) {
    r = cl.append_memcpy(draft_greedy_conf_host_, draft_greedy_conf_dev_,
                         static_cast<size_t>(K) * sizeof(DraftGreedyConfRow));
    if (!r.ok()) return r;
  }
  r = mark_ts(7u);
  if (!r.ok()) return r;

  return cl.close();
#endif
}

Result<void> Qwen4MtpRunner::record_draft_sample_graph(runtime::PreRecordedCmdList& cl,
                                                       uint32_t K,
                                                       bool use_qsa_mask,
                                                       float temperature,
                                                       float top_p,
                                                       float min_p) {
  return record_draft_greedy_graph(cl, K, use_qsa_mask, nullptr, nullptr, nullptr,
                                   /*sampled=*/true, temperature, top_p, min_p);
}

void Qwen4MtpRunner::finalize_greedy_draft_outputs(uint32_t K,
                                                   uint32_t vocab_size,
                                                   uint32_t* draft_tokens_out) noexcept {
  last_draft_conf_count_ = 0u;
  const bool have_greedy_conf =
      (draft_stop_cfg_.enabled || draft_log_fp_ != nullptr) &&
      (draft_greedy_conf_host_ != nullptr);
  uint32_t valid_conf = 0u;
  for (uint32_t j = 0u; j < K; ++j) {
    const uint32_t tid = draft_tokens_host_[j];
    draft_tokens_out[j] = (tid < vocab_size) ? tid : 0u;
    if (have_greedy_conf && j < kMaxDraftK) {
      float pmax = 1.0f, qx = 1.0f;
      if (extract_draft_greedy_confidence(draft_greedy_conf_host_[j], &pmax, &qx)) {
        ++valid_conf;
      }
      last_draft_pmax_[j] = pmax;
      last_draft_qx_[j] = qx;
    }
  }
  if (valid_conf > 0u) last_draft_conf_count_ = std::min<uint32_t>(K, kMaxDraftK);
}

Result<void> Qwen4MtpRunner::run_draft_chain_greedy(uint32_t cur_token,
                                                    uint32_t K,
                                                    uint32_t* draft_tokens_out) {
  auto r_dyn = sync_dynamic_draft_vocab_gpu(cur_token);
  if (!r_dyn.ok()) return r_dyn;

  const auto& cfg = weights_->config();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const bool use_qsa_mask = ((mtp_seq_len_ + K) / kpool) > (cfg.indexer_budget / kpool);
  arm_radix_regime(xe::seq::qsa_radix_long_context_active(qsa_radix_topk_enabled_, state_->seq_len()));
  arm_mrope_regime(state_->rope().active());
  if (state_->rope().active()) {
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) return eb;
    vision::fill_rope_pos3(state_->rope(), mtp_seq_len_, K, state_->vision_pos3());
    vision::write_pool_pos3(state_->rope(), mtp_seq_len_ / kpool, (mtp_seq_len_ + K) / kpool,
                            kpool, state_->vision_pool_pos3());
  }
  {
    auto eir = ensure_mtp_i8_ready(mtp_seq_len_);
    if (!eir.ok()) return eir;
    auto ebb = ensure_backbone_i8_pools(state_->seq_len() / kpool);
    if (!ebb.ok()) return ebb;
  }

  state_->token_ids_host()[0] = cur_token;
  for (uint32_t j = 0u; j < K; ++j) {
    const uint32_t dp = mtp_seq_len_ + j;
    patched_draft_pos_[j] = dp;
    patched_draft_splits_[j] = xe::seq::qsa_decode_splits(dp, 1u);
    patched_draft_pool_[j] = dp / kpool;
    patched_draft_num_pools_[j] = ((dp + 1u) / kpool) - (dp / kpool);
    patched_draft_score_blocks_[j] =
        mtp_i8_blocks_per_split((dp + 1u) / kpool, mtp_i8_score_splits(1u));
  }

  const bool do_prof = ((std::getenv("ARCJET_PROFILE_MTP") != nullptr) ||
                        (std::getenv("ARCJET_PROFILE_VERIFY") != nullptr)) &&
                       (stats_.total_steps == 2u);

  if (do_prof) {
    runtime::GpuTimestampProfiler prof;
    std::vector<uint32_t> ts_slots;
    std::vector<uint8_t> ts_tags;
    if (prof.init(ctx_, allocator_, 256u).ok()) {
      ts_slots.reserve(256u);
      ts_tags.reserve(256u);
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto r = record_draft_greedy_graph(mtp_cl_, K, use_qsa_mask, &prof, &ts_slots, &ts_tags);
    if (!r.ok()) return r;
    const auto t1 = std::chrono::steady_clock::now();
    r = mtp_cl_.execute_sync();
    if (!r.ok()) return r;
    const auto t2 = std::chrono::steady_clock::now();

    if (prof.is_initialized() && ts_slots.size() >= 2u) {
      double stage_us[7] = {};
      for (size_t i = 0; i + 1u < ts_slots.size(); ++i) {
        const uint8_t tag = ts_tags[i];
        if (tag < 7u) stage_us[tag] += prof.elapsed_us(ts_slots[i], ts_slots[i + 1u]);
      }
      const double gpu_tot = prof.elapsed_us(ts_slots.front(), ts_slots.back());
      const double rec_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
      const double exec_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
      const double blk40_us = stage_us[0] + stage_us[1] + stage_us[2] + stage_us[3] + stage_us[4];
      std::printf(
          "[PROFILE-DRAFT] K=%u mtp_pos=%u pruned=%d | wall=%.1f us (record=%.1f us exec=%.1f us) "
          "gpu=%.1f us | blk.40=%.1f us (%.2f ms/tok) | lm_head=%.1f us (%.2f ms/tok) | "
          "argmax+copy=%.1f us\n"
          "  upload        : %8.1f us (%5.1f%%)\n"
          "  embed+eh_proj : %8.1f us (%5.1f%%)\n"
          "  hc_mix+comb   : %8.1f us (%5.1f%%)\n"
          "  qsa_proj+seq  : %8.1f us (%5.1f%%)\n"
          "  moe+shared    : %8.1f us (%5.1f%%)\n"
          "  lm_head       : %8.1f us (%5.1f%%)\n"
          "  argmax+copy   : %8.1f us (%5.1f%%)\n",
          K, mtp_seq_len_, use_qsa_mask ? 1 : 0, rec_us + exec_us, rec_us, exec_us, gpu_tot,
          blk40_us, (blk40_us * 1e-3) / static_cast<double>(K), stage_us[5],
          (stage_us[5] * 1e-3) / static_cast<double>(K), stage_us[6], stage_us[0],
          100.0 * stage_us[0] / std::max(gpu_tot, 1.0), stage_us[1],
          100.0 * stage_us[1] / std::max(gpu_tot, 1.0), stage_us[2],
          100.0 * stage_us[2] / std::max(gpu_tot, 1.0), stage_us[3],
          100.0 * stage_us[3] / std::max(gpu_tot, 1.0), stage_us[4],
          100.0 * stage_us[4] / std::max(gpu_tot, 1.0), stage_us[5],
          100.0 * stage_us[5] / std::max(gpu_tot, 1.0), stage_us[6],
          100.0 * stage_us[6] / std::max(gpu_tot, 1.0));
      std::fflush(stdout);
    }

    finalize_greedy_draft_outputs(K, cfg.vocab_size, draft_tokens_out);
  if (mtp_i8_enabled_) {
    const uint32_t pools_done =
        std::min<uint32_t>((mtp_seq_len_ + K) / kpool, mtp_slot_rows_ / mtp_kpool_);
    if (pools_done > mtp_i8_built_pools_) mtp_i8_built_pools_ = pools_done;
  }
    mtp_kv_dirty_end_ = std::max(mtp_kv_dirty_end_, mtp_seq_len_ + K);
    stats_.draft_graph_rebuilds++;
    return Result<void>::Ok();
  }

  // Hot path: pre-recorded mutable chained K-step draft graph (ZERO CL rebuild, ZERO heap alloc!)
  if (mutable_supported_ && K >= 1u && K <= kMaxDraftK) {
    auto& slot = cur_slot_graphs().draft_graphs[K - 1u][use_qsa_mask ? 1u : 0u];
    if (!slot.recorded) {
      const auto t0 = std::chrono::steady_clock::now();
      auto r = ensure_mutable_cl(slot);
      if (!r.ok()) return r;
      r = record_draft_greedy_graph(slot.cl, K, use_qsa_mask, nullptr, nullptr, nullptr);
      if (!r.ok()) return r;
      slot.recorded = true;
      stats_.draft_record_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      stats_.draft_graph_rebuilds++;
    } else {
      const auto t0 = std::chrono::steady_clock::now();
      auto r = slot.cl.commit_mutable_updates();
      if (!r.ok()) return r;
      stats_.draft_mutate_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      stats_.draft_graph_replays++;
    }
    auto r = slot.cl.execute_sync();
    if (!r.ok()) return r;
  } else {
    const auto t0 = std::chrono::steady_clock::now();
    auto r = record_draft_greedy_graph(mtp_cl_, K, use_qsa_mask, nullptr, nullptr, nullptr);
    if (!r.ok()) return r;
    stats_.draft_record_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    stats_.draft_graph_rebuilds++;
    r = mtp_cl_.execute_sync();
    if (!r.ok()) return r;
  }

  finalize_greedy_draft_outputs(K, cfg.vocab_size, draft_tokens_out);
  if (mtp_i8_enabled_) {
    const uint32_t pools_done =
        std::min<uint32_t>((mtp_seq_len_ + K) / kpool, mtp_slot_rows_ / mtp_kpool_);
    if (pools_done > mtp_i8_built_pools_) mtp_i8_built_pools_ = pools_done;
  }
  mtp_kv_dirty_end_ = std::max(mtp_kv_dirty_end_, mtp_seq_len_ + K);
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::run_draft_chain_sample(
    uint32_t cur_token,
    uint32_t K,
    uint32_t pos0,
    float temperature,
    uint32_t top_k,
    float top_p,
    uint64_t seed64,
    uint32_t* draft_tokens_out,
    xe::gemv::TokenSelectTopKOutput* draft_probs_out,
    float min_p) {
  auto r_dyn = sync_dynamic_draft_vocab_gpu(cur_token);
  if (!r_dyn.ok()) return r_dyn;

  const auto& cfg = weights_->config();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const bool use_qsa_mask = ((mtp_seq_len_ + K) / kpool) > (cfg.indexer_budget / kpool);

  state_->token_ids_host()[0] = cur_token;
  const float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 0.0f;
  patched_sample_inv_temp_bits_ = f32_to_u32_bits(inv_temp);
  patched_sample_top_p_bits_ = f32_to_u32_bits(top_p);
  patched_sample_min_p_bits_ = f32_to_u32_bits(min_p);
  patched_sample_top_k_ = top_k;
  patched_sample_seed_lo_ = static_cast<uint32_t>(seed64);
  patched_sample_seed_hi_ = static_cast<uint32_t>(seed64 >> 32u);
  arm_radix_regime(xe::seq::qsa_radix_long_context_active(qsa_radix_topk_enabled_, state_->seq_len()));
  arm_mrope_regime(state_->rope().active());
  if (state_->rope().active()) {
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) return eb;
    vision::fill_rope_pos3(state_->rope(), mtp_seq_len_, K, state_->vision_pos3());
    vision::write_pool_pos3(state_->rope(), mtp_seq_len_ / kpool, (mtp_seq_len_ + K) / kpool,
                            kpool, state_->vision_pool_pos3());
  }
  {
    auto eir = ensure_mtp_i8_ready(mtp_seq_len_);
    if (!eir.ok()) return eir;
    auto ebb = ensure_backbone_i8_pools(state_->seq_len() / kpool);
    if (!ebb.ok()) return ebb;
  }
  for (uint32_t j = 0u; j < K; ++j) {
    const uint32_t dp = mtp_seq_len_ + j;
    patched_draft_pos_[j] = dp;
    patched_draft_splits_[j] = xe::seq::qsa_decode_splits(dp, 1u);
    patched_draft_pool_[j] = dp / kpool;
    patched_draft_num_pools_[j] = ((dp + 1u) / kpool) - (dp / kpool);
    patched_draft_score_blocks_[j] =
        mtp_i8_blocks_per_split((dp + 1u) / kpool, mtp_i8_score_splits(1u));
    patched_draft_sample_pos_[j] = pos0 + j;
  }

  if (mutable_supported_ && K >= 1u && K <= kMaxDraftK) {
    auto& slot = cur_slot_graphs().sample_draft_graphs[K - 1u][use_qsa_mask ? 1u : 0u];
    if (!slot.recorded) {
      const auto t0 = std::chrono::steady_clock::now();
      auto r = ensure_mutable_cl(slot);
      if (!r.ok()) return r;
      r = record_draft_sample_graph(slot.cl, K, use_qsa_mask, temperature, top_p, min_p);
      if (!r.ok()) return r;
      if (slot.cl.is_mutable()) {
        r = slot.cl.commit_mutable_updates();
        if (!r.ok()) return r;
      }
      slot.recorded = true;
      stats_.draft_record_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      stats_.draft_graph_rebuilds++;
    } else {
      const auto t0 = std::chrono::steady_clock::now();
      auto r = slot.cl.commit_mutable_updates();
      if (!r.ok()) return r;
      stats_.draft_mutate_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      stats_.draft_graph_replays++;
    }
    auto r = slot.cl.execute_sync();
    if (!r.ok()) return r;
  } else {
    const auto t0 = std::chrono::steady_clock::now();
    auto r = record_draft_sample_graph(mtp_cl_, K, use_qsa_mask, temperature, top_p, min_p);
    if (!r.ok()) return r;
    stats_.draft_record_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    stats_.draft_graph_rebuilds++;
    r = mtp_cl_.execute_sync();
    if (!r.ok()) return r;
  }

  const uint32_t V = cfg.vocab_size;
  last_draft_conf_count_ = 0u;
  uint32_t valid_conf = 0u;
  for (uint32_t j = 0u; j < K; ++j) {
    const uint32_t tid = draft_tokens_host_[j];
    draft_tokens_out[j] = (tid < V) ? tid : 0u;
    if (draft_probs_out != nullptr && draft_topk_host_ != nullptr) {
      draft_probs_out[j] = draft_topk_host_[j];
    }
    if (draft_topk_host_ != nullptr && j < kMaxDraftK) {
      float pmax = 1.0f, qx = 1.0f;
      if (extract_draft_topk_confidence(draft_topk_host_[j], draft_tokens_out[j],
                                        /*is_sampled_probs=*/true, &pmax, &qx)) {
        ++valid_conf;
      }
      last_draft_pmax_[j] = pmax;
      last_draft_qx_[j] = qx;
    }
  }
  if (valid_conf > 0u) last_draft_conf_count_ = std::min<uint32_t>(K, kMaxDraftK);
  if (mtp_i8_enabled_) {
    const uint32_t pools_done =
        std::min<uint32_t>((mtp_seq_len_ + K) / kpool, mtp_slot_rows_ / mtp_kpool_);
    if (pools_done > mtp_i8_built_pools_) mtp_i8_built_pools_ = pools_done;
  }
  mtp_kv_dirty_end_ = std::max(mtp_kv_dirty_end_, mtp_seq_len_ + K);
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::run_mtp_draft_step(uint32_t token_id,
                                                const float* h_in_dev,
                                                uint32_t mtp_pos,
                                                bool argmax_only,
                                                bool use_draft_head,
                                                uint32_t* argmax_out,
                                                std::vector<float>* logits_out) {
  const auto& cfg = weights_->config();
  const auto& mtp = weights_->mtp();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t idx_nh = weights_->indexer_n_heads();
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;

  {
    auto eir = ensure_mtp_i8_ready(mtp_pos);
    if (!eir.ok()) return eir;
    auto ebb = ensure_backbone_i8_pools(state_->seq_len() / kpool);
    if (!ebb.ok()) return ebb;
  }
  state_->token_ids_host()[0] = token_id;

  auto r = mtp_cl_.reset();
  if (!r.ok()) return r;

  xe::XeExecContext exec{};
  exec.ctx = ctx_;
  exec.modules = modules_;
  exec.cmd_list = mtp_cl_.raw_cmd_list();
  exec.auto_barrier = true;

  xe::XeExecContext exec_nb = exec;
  exec_nb.auto_barrier = false;

  r = mtp_cl_.append_memcpy(state_->token_ids_dev, state_->token_ids_host(), sizeof(uint32_t));
  if (!r.ok()) return r;
  r = mtp_cl_.append_barrier();
  if (!r.ok()) return r;

  // 1. Token embedding + MTP fusion (`e_norm`, `h_norm` -> `eh_proj` -> `res_hc_mtp`)
  r = xe::gemv::embed_lookup_f32(exec, weights_->tok_embd(), state_->token_ids_dev, 1u,
                                 state_->tok_emb_dev);
  if (!r.ok()) return r;

  r = xe::mtp::eh_fuse_concat(exec, state_->tok_emb_dev, h_in_dev, mtp.w_e_norm, mtp.w_h_norm,
                              eh_cat_dev_, 1u, HC, D, cfg.rms_norm_eps);
  if (!r.ok()) return r;

  r = xe::mtp::small_m_matmul_f32(exec, mtp.w_eh_proj, eh_cat_dev_, h_mtp_cur_dev_, HC);
  if (!r.ok()) return r;

  // 2. Attention sub-block (hc_attn -> QSA -> hc_combine)
  r = record_hc_mix_small_m(mtp_cl_, exec_nb, mtp.hc_attn, h_mtp_cur_dev_, 1u,
                            /*with_inject=*/true, /*skip_norm=*/false);
  if (!r.ok()) return r;

  const auto& q = mtp.qsa;
  r = xe::gemv::matvec_f32(exec_nb, q.wq, state_->mixed_dev, state_->qsa_qg_raw_dev);
  if (!r.ok()) return r;
  r = xe::gemv::matvec_f32(exec_nb, q.wk, state_->mixed_dev, state_->qsa_k_raw_dev);
  if (!r.ok()) return r;
  r = xe::gemv::matvec_f32(exec_nb, q.wv, state_->mixed_dev, state_->qsa_v_raw_dev);
  if (!r.ok()) return r;
  r = xe::gemv::matvec_f32(exec_nb, q.idx_q_proj, state_->mixed_dev, state_->qsa_idx_q_raw_dev);
  if (!r.ok()) return r;
  r = xe::gemv::matvec_f32(exec_nb, q.idx_k_proj, state_->mixed_dev, state_->qsa_idx_k_raw_dev);
  if (!r.ok()) return r;
  r = mtp_cl_.append_barrier();
  if (!r.ok()) return r;

  const bool mrope_active = state_->rope().active();
  const uint32_t mrope_sec_h = Qwen4Config::qsa_mrope_section[1];
  const uint32_t mrope_sec_w = Qwen4Config::qsa_mrope_section[2];
  if (mrope_active) {
    if (state_->kv_quant_mode() != KvQuantMode::Q8G32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "run_mtp_draft_step: 3-axis M-RoPE requires Q8G32 KV");
    }
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) return eb;
    vision::fill_rope_pos3(state_->rope(), mtp_pos, 1u, state_->vision_pos3());
    vision::write_pool_pos3(state_->rope(), mtp_pos / kpool, (mtp_pos + 1u) / kpool, kpool,
                            state_->vision_pool_pos3());
    r = xe::seq::qsa_prepare_qkv_q8g32_mrope(
        exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
        q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
        reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
        reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), nullptr, nullptr, mtp_pos, 1u,
        cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim,
        cfg.qsa_rope_theta, cfg.rms_norm_eps, state_->vision_pos3(), mrope_sec_h, mrope_sec_w);
    if (!r.ok()) return r;
    r = xe::seq::qsa_indexer_update_mrope(
        exec, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm, q.idx_k_norm,
        state_->qsa_idx_q_dev, mtp_qsa_state_.idx_k_raw, mtp_qsa_state_.idx_k_pool, mtp_pos, 1u,
        idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps,
        state_->vision_pos3(), state_->vision_pool_pos3(), mrope_sec_h, mrope_sec_w);
    if (!r.ok()) return r;
  } else {
    if (state_->kv_quant_mode() == KvQuantMode::Q8G32) {
      r = xe::seq::qsa_prepare_qkv_q8g32(
          exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
          q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
          reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
          reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), nullptr, nullptr, mtp_pos, 1u,
          cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim,
          cfg.qsa_rope_theta, cfg.rms_norm_eps);
    } else {
      r = xe::seq::qsa_prepare_qkv(exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev,
                                   state_->qsa_v_raw_dev, q.q_norm, q.k_norm, state_->qsa_q_dev,
                                   state_->qsa_gate_dev, mtp_qsa_state_.k_cache,
                                   mtp_qsa_state_.v_cache, nullptr, nullptr, mtp_pos, 1u,
                                   cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim,
                                   cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps);
    }
    if (!r.ok()) return r;

    r = xe::seq::qsa_indexer_update(exec, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev,
                                    q.idx_q_norm, q.idx_k_norm, state_->qsa_idx_q_dev,
                                    mtp_qsa_state_.idx_k_raw, mtp_qsa_state_.idx_k_pool, mtp_pos, 1u,
                                    idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool,
                                    cfg.rms_norm_eps);
    if (!r.ok()) return r;
  }
  if (mtp_i8_enabled_ && mtp_qsa_state_.idx_k_pool_i8 != nullptr &&
      mtp_qsa_state_.idx_k_pool_scale_fp16 != nullptr) {
    const uint32_t pool_start = mtp_pos / kpool;
    const uint32_t num_pools = ((mtp_pos + 1u) / kpool) - pool_start;
    if (num_pools > 0u) {
      r = xe::seq::qsa_indexer_k_pool_i8(exec, mtp_qsa_state_.idx_k_pool,
                                         mtp_qsa_state_.idx_k_pool_i8,
                                         mtp_qsa_state_.idx_k_pool_scale_fp16, pool_start,
                                         num_pools, idx_hd);
      if (!r.ok()) return r;
    }
  }

  if (state_->kv_quant_mode() == KvQuantMode::Q8G32) {
    r = xe::seq::qsa_sparse_attention_q8g32(
        exec, state_->qsa_q_dev, state_->qsa_gate_dev,
        reinterpret_cast<const uint8_t*>(mtp_qsa_state_.k_cache),
        reinterpret_cast<const uint8_t*>(mtp_qsa_state_.v_cache), state_->qsa_idx_q_dev,
        mtp_qsa_state_.idx_k_pool, nullptr, state_->qsa_attn_gated_dev, state_->qsa_idx_scores_dev,
        state_->qsa_visible_mask_dev, mtp_pos, 1u, cfg.qsa_num_attention_heads,
        cfg.qsa_num_kv_heads, cfg.qsa_head_dim, idx_nh, idx_hd, kpool, cfg.indexer_budget);
  } else {
    r = xe::seq::qsa_sparse_attention(
        exec, state_->qsa_q_dev, state_->qsa_gate_dev, mtp_qsa_state_.k_cache, mtp_qsa_state_.v_cache,
        state_->qsa_idx_q_dev, mtp_qsa_state_.idx_k_pool, nullptr, state_->qsa_attn_gated_dev,
        state_->qsa_idx_scores_dev, state_->qsa_visible_mask_dev, mtp_pos, 1u,
        cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, idx_nh, idx_hd, kpool,
        cfg.indexer_budget);
  }
  if (!r.ok()) return r;

  r = xe::gemv::matvec_f32(exec, q.wo, state_->qsa_attn_gated_dev, state_->y_sub_dev);
  if (!r.ok()) return r;

  r = xe::seq::hc_combine(exec, h_mtp_cur_dev_, state_->y_sub_dev, state_->inject_dev, 1u, HC, D);
  if (!r.ok()) return r;

  // 3. FFN sub-block (hc_ffn -> MoE + Shared Expert -> hc_combine)
  r = record_hc_mix_small_m(mtp_cl_, exec_nb, mtp.hc_ffn, h_mtp_cur_dev_, 1u,
                            /*with_inject=*/true, /*skip_norm=*/false);
  if (!r.ok()) return r;

  const auto& moe = mtp.moe;
  r = xe::gemv::matvec_f32(exec, moe.w_router, state_->mixed_dev, state_->moe_router_logits_dev);
  if (!r.ok()) return r;
  r = xe::seq::moe_router_topk_softmax(exec, state_->moe_router_logits_dev,
                                       state_->moe_expert_ids_dev, state_->moe_expert_weights_dev,
                                       1u, cfg.num_experts, cfg.num_experts_per_tok,
                                       router_tail_cfg_);
  if (!r.ok()) return r;

  r = xe::gemv::moe_swiglu_decode(exec, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down,
                                  state_->moe_expert_ids_dev, state_->moe_expert_weights_dev,
                                  cfg.num_experts_per_tok, state_->mixed_dev, state_->moe_gate_dev,
                                  state_->moe_up_dev, state_->moe_out_dev, state_->y_sub_dev);
  if (!r.ok()) return r;

  r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_gate, state_->mixed_dev, state_->moe_gate_dev);
  if (!r.ok()) return r;
  r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_up, state_->mixed_dev, state_->moe_up_dev);
  if (!r.ok()) return r;
  r = mtp_cl_.append_barrier();
  if (!r.ok()) return r;
  r = xe::seq::swiglu_mul(exec, state_->moe_gate_dev, state_->moe_up_dev, state_->moe_gate_dev,
                          cfg.shared_expert_intermediate_size);
  if (!r.ok()) return r;
  r = xe::gemv::matvec_f32(exec, moe.w_sh_down, state_->moe_gate_dev, state_->moe_out_dev);
  if (!r.ok()) return r;
  r = xe::seq::shared_expert_gate_add(exec, state_->mixed_dev, moe.w_sh_gate_scalar,
                                      state_->moe_out_dev, state_->y_sub_dev, 1u, D);
  if (!r.ok()) return r;

  r = xe::seq::hc_combine(exec, h_mtp_cur_dev_, state_->y_sub_dev, state_->inject_dev, 1u, HC, D);
  if (!r.ok()) return r;

  // 4. Final MTP head collapse -> shared lm_head -> argmax or logits
  r = record_hc_mix_small_m(mtp_cl_, exec_nb, mtp.hc_head, h_mtp_cur_dev_, 1u,
                            /*with_inject=*/false, /*skip_norm=*/false);
  if (!r.ok()) return r;

  const xe::QuantMatrixView& head = use_draft_head ? draft_head_ : weights_->lm_head();
  const uint32_t head_rows = use_draft_head ? draft_head_logit_rows() : head.rows;
  r = use_draft_head ? draft_head_matvec(exec, verify_logits_dev_)
                     : xe::gemv::matvec_f32(exec, head, state_->mixed_dev, verify_logits_dev_);
  if (!r.ok()) return r;

  if (argmax_only) {
    r = xe::gemv::token_select_argmax(exec, verify_logits_dev_, head_rows, select_scratch_,
                                      use_draft_head ? draft_vocab_map_dev_ : nullptr);
    if (!r.ok()) return r;
    r = mtp_cl_.append_memcpy(verify_argmax_host_, &select_scratch_.greedy_out_dev->token_id,
                              sizeof(uint32_t));
    if (!r.ok()) return r;
  } else {
    r = mtp_cl_.append_memcpy(verify_logits_host_, verify_logits_dev_,
                              static_cast<size_t>(head_rows) * sizeof(float));
    if (!r.ok()) return r;
  }

  r = mtp_cl_.close();
  if (!r.ok()) return r;
  r = mtp_cl_.execute_sync();
  if (!r.ok()) return r;
  mtp_kv_dirty_end_ = std::max(mtp_kv_dirty_end_, mtp_pos + 1u);

  if (argmax_only && argmax_out) {
    const uint32_t tid = verify_argmax_host_[0];
    *argmax_out = (tid < head_rows) ? (use_draft_head ? draft_row_to_token(tid) : tid) : 0u;
  }
  if (!argmax_only && logits_out) {
    logits_out->assign(verify_logits_host_, verify_logits_host_ + head_rows);
    if (use_draft_head && draft_vocab_tracker_.fixed_total_rows() == head_rows) {
      const uint32_t* vmap = draft_vocab_tracker_.vocab_map();
      if (vmap != nullptr) {
        for (uint32_t row = 0u; row < head_rows; ++row) {
          if (vmap[row] == kDraftVocabMaskedId) {
            (*logits_out)[row] = -std::numeric_limits<float>::infinity();
          }
        }
      }
    }
  }
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::run_mtp_draft_step_topk(
    uint32_t token_id,
    const float* h_in_dev,
    uint32_t mtp_pos,
    bool skip_head,
    uint32_t top_k_cands,
    xe::gemv::TokenSelectTopKOutput* topk_out) {
  if (mtp_pos >= mtp_slot_rows_) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                             "run_mtp_draft_step_topk: mtp_pos exceeds slot rows");
  }
  const auto& cfg = weights_->config();
  const auto& mtp = weights_->mtp();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t idx_nh = weights_->indexer_n_heads();
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;

  {
    auto eir = ensure_mtp_i8_ready(mtp_pos);
    if (!eir.ok()) return eir;
    auto ebb = ensure_backbone_i8_pools(state_->seq_len() / kpool);
    if (!ebb.ok()) return ebb;
  }
  state_->token_ids_host()[0] = token_id;

  auto r = mtp_cl_.reset();
  if (!r.ok()) return r;

  xe::XeExecContext exec{};
  exec.ctx = ctx_;
  exec.modules = modules_;
  exec.cmd_list = mtp_cl_.raw_cmd_list();
  exec.auto_barrier = true;

  xe::XeExecContext exec_nb = exec;
  exec_nb.auto_barrier = false;

  r = mtp_cl_.append_memcpy(state_->token_ids_dev, state_->token_ids_host(), sizeof(uint32_t));
  if (!r.ok()) return r;
  r = mtp_cl_.append_barrier();
  if (!r.ok()) return r;

  // 1. Token embedding + MTP fusion (`e_norm`, `h_norm` -> `eh_proj` -> `h_mtp_cur_dev_`)
  r = xe::gemv::embed_lookup_f32(exec, weights_->tok_embd(), state_->token_ids_dev, 1u,
                                 state_->tok_emb_dev);
  if (!r.ok()) return r;
  r = xe::mtp::eh_fuse_concat(exec, state_->tok_emb_dev, h_in_dev, mtp.w_e_norm, mtp.w_h_norm,
                              eh_cat_dev_, 1u, HC, D, cfg.rms_norm_eps);
  if (!r.ok()) return r;
  r = xe::mtp::small_m_matmul_f32(exec, mtp.w_eh_proj, eh_cat_dev_, h_mtp_cur_dev_, HC);
  if (!r.ok()) return r;

  // 2. Attention sub-block (hc_attn -> QSA -> hc_combine)
  r = record_hc_mix_small_m(mtp_cl_, exec_nb, mtp.hc_attn, h_mtp_cur_dev_, 1u,
                            /*with_inject=*/true, /*skip_norm=*/false);
  if (!r.ok()) return r;

  const auto& q = mtp.qsa;
  r = xe::gemv::matvec_f32(exec_nb, q.wq, state_->mixed_dev, state_->qsa_qg_raw_dev);
  if (!r.ok()) return r;
  r = xe::gemv::matvec_f32(exec_nb, q.wk, state_->mixed_dev, state_->qsa_k_raw_dev);
  if (!r.ok()) return r;
  r = xe::gemv::matvec_f32(exec_nb, q.wv, state_->mixed_dev, state_->qsa_v_raw_dev);
  if (!r.ok()) return r;
  r = xe::gemv::matvec_f32(exec_nb, q.idx_q_proj, state_->mixed_dev, state_->qsa_idx_q_raw_dev);
  if (!r.ok()) return r;
  r = xe::gemv::matvec_f32(exec_nb, q.idx_k_proj, state_->mixed_dev, state_->qsa_idx_k_raw_dev);
  if (!r.ok()) return r;
  r = mtp_cl_.append_barrier();
  if (!r.ok()) return r;

  const bool mrope_active = state_->rope().active();
  const uint32_t mrope_sec_h = Qwen4Config::qsa_mrope_section[1];
  const uint32_t mrope_sec_w = Qwen4Config::qsa_mrope_section[2];
  if (mrope_active) {
    if (state_->kv_quant_mode() != KvQuantMode::Q8G32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "run_mtp_draft_step_topk: 3-axis M-RoPE requires Q8G32 KV");
    }
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) return eb;
    vision::fill_rope_pos3(state_->rope(), mtp_pos, 1u, state_->vision_pos3());
    vision::write_pool_pos3(state_->rope(), mtp_pos / kpool, (mtp_pos + 1u) / kpool, kpool,
                            state_->vision_pool_pos3());
    r = xe::seq::qsa_prepare_qkv_q8g32_mrope(
        exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
        q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
        reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
        reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), nullptr, nullptr, mtp_pos, 1u,
        cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim,
        cfg.qsa_rope_theta, cfg.rms_norm_eps, state_->vision_pos3(), mrope_sec_h, mrope_sec_w);
    if (!r.ok()) return r;
    r = xe::seq::qsa_indexer_update_mrope(
        exec, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm, q.idx_k_norm,
        state_->qsa_idx_q_dev, mtp_qsa_state_.idx_k_raw, mtp_qsa_state_.idx_k_pool, mtp_pos, 1u,
        idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps,
        state_->vision_pos3(), state_->vision_pool_pos3(), mrope_sec_h, mrope_sec_w);
    if (!r.ok()) return r;
  } else {
    if (state_->kv_quant_mode() == KvQuantMode::Q8G32) {
      r = xe::seq::qsa_prepare_qkv_q8g32(
          exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
          q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
          reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
          reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), nullptr, nullptr, mtp_pos, 1u,
          cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim,
          cfg.qsa_rope_theta, cfg.rms_norm_eps);
    } else {
      r = xe::seq::qsa_prepare_qkv(exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev,
                                   state_->qsa_v_raw_dev, q.q_norm, q.k_norm, state_->qsa_q_dev,
                                   state_->qsa_gate_dev, mtp_qsa_state_.k_cache,
                                   mtp_qsa_state_.v_cache, nullptr, nullptr, mtp_pos, 1u,
                                   cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim,
                                   cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps);
    }
    if (!r.ok()) return r;

    r = xe::seq::qsa_indexer_update(exec, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev,
                                    q.idx_q_norm, q.idx_k_norm, state_->qsa_idx_q_dev,
                                    mtp_qsa_state_.idx_k_raw, mtp_qsa_state_.idx_k_pool, mtp_pos, 1u,
                                    idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool,
                                    cfg.rms_norm_eps);
    if (!r.ok()) return r;
  }
  if (mtp_i8_enabled_ && mtp_qsa_state_.idx_k_pool_i8 != nullptr &&
      mtp_qsa_state_.idx_k_pool_scale_fp16 != nullptr) {
    const uint32_t pool_start = mtp_pos / kpool;
    const uint32_t num_pools = ((mtp_pos + 1u) / kpool) - pool_start;
    if (num_pools > 0u) {
      r = xe::seq::qsa_indexer_k_pool_i8(exec, mtp_qsa_state_.idx_k_pool,
                                         mtp_qsa_state_.idx_k_pool_i8,
                                         mtp_qsa_state_.idx_k_pool_scale_fp16, pool_start,
                                         num_pools, idx_hd);
      if (!r.ok()) return r;
    }
  }

  if (state_->kv_quant_mode() == KvQuantMode::Q8G32) {
    r = xe::seq::qsa_sparse_attention_q8g32(
        exec, state_->qsa_q_dev, state_->qsa_gate_dev,
        reinterpret_cast<const uint8_t*>(mtp_qsa_state_.k_cache),
        reinterpret_cast<const uint8_t*>(mtp_qsa_state_.v_cache), state_->qsa_idx_q_dev,
        mtp_qsa_state_.idx_k_pool, nullptr, state_->qsa_attn_gated_dev, state_->qsa_idx_scores_dev,
        state_->qsa_visible_mask_dev, mtp_pos, 1u, cfg.qsa_num_attention_heads,
        cfg.qsa_num_kv_heads, cfg.qsa_head_dim, idx_nh, idx_hd, kpool, cfg.indexer_budget);
  } else {
    r = xe::seq::qsa_sparse_attention(
        exec, state_->qsa_q_dev, state_->qsa_gate_dev, mtp_qsa_state_.k_cache, mtp_qsa_state_.v_cache,
        state_->qsa_idx_q_dev, mtp_qsa_state_.idx_k_pool, nullptr, state_->qsa_attn_gated_dev,
        state_->qsa_idx_scores_dev, state_->qsa_visible_mask_dev, mtp_pos, 1u,
        cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, idx_nh, idx_hd, kpool,
        cfg.indexer_budget);
  }
  if (!r.ok()) return r;

  r = xe::gemv::matvec_f32(exec, q.wo, state_->qsa_attn_gated_dev, state_->y_sub_dev);
  if (!r.ok()) return r;
  r = xe::seq::hc_combine(exec, h_mtp_cur_dev_, state_->y_sub_dev, state_->inject_dev, 1u, HC, D);
  if (!r.ok()) return r;

  // 3. FFN sub-block (hc_ffn -> MoE + Shared Expert -> hc_combine)
  r = record_hc_mix_small_m(mtp_cl_, exec_nb, mtp.hc_ffn, h_mtp_cur_dev_, 1u,
                            /*with_inject=*/true, /*skip_norm=*/false);
  if (!r.ok()) return r;

  const auto& moe = mtp.moe;
  r = xe::gemv::matvec_f32(exec, moe.w_router, state_->mixed_dev, state_->moe_router_logits_dev);
  if (!r.ok()) return r;
  r = xe::seq::moe_router_topk_softmax(exec, state_->moe_router_logits_dev,
                                       state_->moe_expert_ids_dev, state_->moe_expert_weights_dev,
                                       1u, cfg.num_experts, cfg.num_experts_per_tok,
                                       router_tail_cfg_);
  if (!r.ok()) return r;
  r = xe::gemv::moe_swiglu_decode(exec, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down,
                                  state_->moe_expert_ids_dev, state_->moe_expert_weights_dev,
                                  cfg.num_experts_per_tok, state_->mixed_dev, state_->moe_gate_dev,
                                  state_->moe_up_dev, state_->moe_out_dev, state_->y_sub_dev);
  if (!r.ok()) return r;
  r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_gate, state_->mixed_dev, state_->moe_gate_dev);
  if (!r.ok()) return r;
  r = xe::gemv::matvec_f32(exec_nb, moe.w_sh_up, state_->mixed_dev, state_->moe_up_dev);
  if (!r.ok()) return r;
  r = mtp_cl_.append_barrier();
  if (!r.ok()) return r;
  r = xe::seq::swiglu_mul(exec, state_->moe_gate_dev, state_->moe_up_dev, state_->moe_gate_dev,
                          cfg.shared_expert_intermediate_size);
  if (!r.ok()) return r;
  r = xe::gemv::matvec_f32(exec, moe.w_sh_down, state_->moe_gate_dev, state_->moe_out_dev);
  if (!r.ok()) return r;
  r = xe::seq::shared_expert_gate_add(exec, state_->mixed_dev, moe.w_sh_gate_scalar,
                                      state_->moe_out_dev, state_->y_sub_dev, 1u, D);
  if (!r.ok()) return r;
  r = xe::seq::hc_combine(exec, h_mtp_cur_dev_, state_->y_sub_dev, state_->inject_dev, 1u, HC, D);
  if (!r.ok()) return r;

  if (!skip_head) {
    if (draft_topk_host_ == nullptr || select_scratch_.topk_out_dev == nullptr) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                               "run_mtp_draft_step_topk: draft topk scratch unavailable");
    }
    r = record_hc_mix_small_m(mtp_cl_, exec_nb, mtp.hc_head, h_mtp_cur_dev_, 1u,
                              /*with_inject=*/false, /*skip_norm=*/false);
    if (!r.ok()) return r;
    const uint32_t head_rows = draft_head_logit_rows();
    r = draft_head_matvec(exec, verify_logits_dev_);
    if (!r.ok()) return r;
    const uint32_t clamped_k = std::max<uint32_t>(
        1u, std::min<uint32_t>({top_k_cands, head_rows, xe::gemv::kTokenSelectMaxTopK}));
    r = xe::gemv::token_select_topk(exec, verify_logits_dev_, head_rows, clamped_k,
                                    select_scratch_, /*compute_z_all=*/false, 1.0f,
                                    draft_vocab_map_dev_);
    if (!r.ok()) return r;
    r = mtp_cl_.append_memcpy(draft_topk_host_, select_scratch_.topk_out_dev,
                              sizeof(xe::gemv::TokenSelectTopKOutput));
    if (!r.ok()) return r;
  }

  r = mtp_cl_.close();
  if (!r.ok()) return r;
  r = mtp_cl_.execute_sync();
  if (!r.ok()) return r;

  if (mtp_i8_enabled_) {
    const uint32_t pools_done =
        std::min<uint32_t>((mtp_pos + 1u) / kpool, mtp_slot_rows_ / mtp_kpool_);
    if (pools_done > mtp_i8_built_pools_) mtp_i8_built_pools_ = pools_done;
  }
  mtp_kv_dirty_end_ = std::max(mtp_kv_dirty_end_, mtp_pos + 1u);

  if (!skip_head && topk_out != nullptr) {
    *topk_out = draft_topk_host_[0];
    const uint32_t head_rows = draft_head_logit_rows();
    const uint32_t cnt =
        std::min<uint32_t>(topk_out->header.count, xe::gemv::kTokenSelectMaxTopK);
    topk_out->header.count = cnt;
    for (uint32_t i = 0u; i < cnt; ++i) {
      const uint32_t raw_id = topk_out->candidates[i].id;
      topk_out->candidates[i].id = (raw_id < head_rows) ? draft_row_to_token(raw_id) : 0u;
    }
  }
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::run_draft_chain_fused_constrained_greedy(
    uint32_t cur_token,
    uint32_t prefix_k,
    uint32_t target_k,
    const TokenConstraint* constraint,
    uint32_t* draft_tokens_io,
    uint32_t* out_final_k,
    bool* out_ran_mtp_draft) {
  if (!draft_tokens_io || !out_final_k || !out_ran_mtp_draft || target_k == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "run_draft_chain_fused_constrained_greedy: invalid args");
  }
  if (prefix_k >= target_k) {
    *out_final_k = target_k;
    *out_ran_mtp_draft = false;
    return Result<void>::Ok();
  }

  const uint32_t V = weights_->config().vocab_size;
  const bool constraint_active = (constraint != nullptr && constraint->active());

  if (prefix_k == 0u) {
    auto r = run_draft_chain_greedy(cur_token, target_k, draft_tokens_io);
    if (!r.ok()) return r;
    *out_ran_mtp_draft = true;
    if (!constraint_active) {
      *out_final_k = target_k;
      return Result<void>::Ok();
    }
    const uint32_t ok_len = constraint->allowed_prefix(draft_tokens_io, target_k);
    if (ok_len >= target_k) {
      *out_final_k = target_k;
      return Result<void>::Ok();
    }
    prefix_k = ok_len;
  } else {
    auto r_dyn = sync_dynamic_draft_vocab_gpu(cur_token);
    if (!r_dyn.ok()) return r_dyn;
  }

  // Advance `0 .. prefix_k - 1` without running `hc_head` / `draft_head` so `blk.40` KV and
  // `h_mtp_cur_dev_` reflect the exact forced/suffix/legal prefix!
  last_draft_conf_count_ = 0u;
  for (uint32_t j = 0u; j < prefix_k; ++j) {
    const uint32_t in_tok = (j == 0u) ? cur_token : draft_tokens_io[j - 1u];
    const float* h_in = (j == 0u) ? h_backbone_last_dev_ : h_mtp_cur_dev_;
    auto r = run_mtp_draft_step_topk(in_tok, h_in, mtp_seq_len_ + j, /*skip_head=*/true, 0u,
                                     nullptr);
    if (!r.ok()) return r;
  }

  uint32_t final_k = prefix_k;
  for (uint32_t j = prefix_k; j < target_k; ++j) {
    const uint32_t in_tok = (j == 0u) ? cur_token : draft_tokens_io[j - 1u];
    const float* h_in = (j == 0u) ? h_backbone_last_dev_ : h_mtp_cur_dev_;
    xe::gemv::TokenSelectTopKOutput tk{};
    auto r = run_mtp_draft_step_topk(in_tok, h_in, mtp_seq_len_ + j, /*skip_head=*/false,
                                     xe::gemv::kTwoLevelDefaultK2Sampled, &tk);
    if (!r.ok()) return r;
    if (constraint_active) {
      if (!select_masked_greedy_draft_from_topk(tk, V, *constraint, draft_tokens_io, j)) {
        if (j == 0u) {
          draft_tokens_io[0] = constraint->fallback_token();
          final_k = 1u;
        }
        break;
      }
      final_k = j + 1u;
    } else {
      draft_tokens_io[j] = (tk.header.count > 0u && tk.candidates[0].id < V)
                               ? tk.candidates[0].id
                               : 0u;
      final_k = j + 1u;
    }
  }

  *out_final_k = (final_k > 0u) ? final_k : 1u;
  *out_ran_mtp_draft = true;
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::run_draft_chain_fused_constrained_sample(
    uint32_t cur_token,
    uint32_t prefix_k,
    uint32_t target_k,
    uint32_t pos0,
    float temperature,
    uint32_t draft_top_k,
    float top_p,
    float min_p,
    uint64_t seed64,
    const TokenConstraint* constraint,
    uint32_t* draft_tokens_io,
    xe::gemv::TokenSelectTopKOutput* draft_probs_out,
    uint32_t* out_final_k) {
  if (!draft_tokens_io || !draft_probs_out || !out_final_k || target_k == 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "run_draft_chain_fused_constrained_sample: invalid args");
  }

  const uint32_t V = weights_->config().vocab_size;
  const bool constraint_active = (constraint != nullptr && constraint->active());
  const uint32_t seed_lo = static_cast<uint32_t>(seed64);
  const uint32_t seed_hi = static_cast<uint32_t>(seed64 >> 32u);

  auto set_point_mass_draft = [&](uint32_t slot, uint32_t tok) noexcept {
    draft_probs_out[slot] = xe::gemv::TokenSelectTopKOutput{};
    draft_probs_out[slot].header.count = 1u;
    draft_probs_out[slot].header.total_valid = 1u;
    draft_probs_out[slot].candidates[0] = {1.0f, tok};
  };

  auto shape_topk_logits_to_probs = [&](const xe::gemv::TokenSelectTopKOutput& tk_logits,
                                        xe::gemv::TokenSelectTopKOutput& probs_out) noexcept {
    SparseTopKDist d_dist{};
    build_target_dist_from_topk(tk_logits, temperature, top_p, draft_top_k, d_dist, min_p);
    probs_out = xe::gemv::TokenSelectTopKOutput{};
    probs_out.header.count = d_dist.count;
    probs_out.header.total_valid = d_dist.count;
    for (uint32_t i = 0u; i < d_dist.count; ++i) {
      probs_out.candidates[i].id = (d_dist.ids[i] < V) ? d_dist.ids[i] : 0u;
      probs_out.candidates[i].logit = static_cast<float>(d_dist.probs[i]);
    }
  };

  if (prefix_k >= target_k) {
    for (uint32_t j = 0u; j < target_k; ++j) {
      set_point_mass_draft(j, draft_tokens_io[j]);
    }
    *out_final_k = target_k;
    return Result<void>::Ok();
  }

  if (prefix_k == 0u) {
    auto r = run_draft_chain_sample(cur_token, target_k, pos0, temperature, draft_top_k, top_p,
                                    seed64, draft_tokens_io, draft_probs_out, min_p);
    if (!r.ok()) return r;
    if (!constraint_active) {
      *out_final_k = target_k;
      return Result<void>::Ok();
    }

    uint32_t final_k = target_k;
    for (uint32_t j = 0u; j < target_k; ++j) {
      const xe::gemv::TokenSelectTopKOutput raw_j = draft_probs_out[j];
      const uint32_t orig_tok = draft_tokens_io[j];
      if (!select_masked_sampled_draft_from_topk(raw_j, V, *constraint, seed64, pos0 + j,
                                                 0x50u + j, draft_tokens_io, j, draft_probs_out[j],
                                                 /*keep_existing_if_allowed=*/true)) {
        if (j == 0u) {
          draft_tokens_io[0] = constraint->fallback_token();
          set_point_mass_draft(0u, draft_tokens_io[0]);
          final_k = 1u;
        } else {
          final_k = j;
        }
        break;
      }
      if (draft_tokens_io[j] != orig_tok) {
        // Step `j` drew an illegal token on GPU and was redrawn to a grammar-legal token on host;
        // re-condition remaining steps `j + 1 .. target_k - 1` on the masked token!
        final_k = j + 1u;
        if (j + 1u < target_k) {
          for (uint32_t s = 0u; s <= j; ++s) {
            const uint32_t in_tok = (s == 0u) ? cur_token : draft_tokens_io[s - 1u];
            const float* h_in = (s == 0u) ? h_backbone_last_dev_ : h_mtp_cur_dev_;
            r = run_mtp_draft_step_topk(in_tok, h_in, mtp_seq_len_ + s, /*skip_head=*/true, 0u,
                                        nullptr);
            if (!r.ok()) return r;
          }
          for (uint32_t m = j + 1u; m < target_k; ++m) {
            xe::gemv::TokenSelectTopKOutput tk_m{};
            r = run_mtp_draft_step_topk(draft_tokens_io[m - 1u], h_mtp_cur_dev_, mtp_seq_len_ + m,
                                        /*skip_head=*/false, draft_top_k, &tk_m);
            if (!r.ok()) return r;
            xe::gemv::TokenSelectTopKOutput raw_m{};
            shape_topk_logits_to_probs(tk_m, raw_m);
            if (!select_masked_sampled_draft_from_topk(
                    raw_m, V, *constraint, seed64, pos0 + m, 0x50u + m, draft_tokens_io, m,
                    draft_probs_out[m], /*keep_existing_if_allowed=*/false)) {
              break;
            }
            final_k = m + 1u;
          }
        }
        break;
      }
    }
    *out_final_k = final_k;
    return Result<void>::Ok();
  }

  // Fused `1 <= prefix_k < target_k` forced/suffix prefix + `blk.40` stochastic continuation:
  auto r_dyn = sync_dynamic_draft_vocab_gpu(cur_token);
  if (!r_dyn.ok()) return r_dyn;

  for (uint32_t j = 0u; j < prefix_k; ++j) {
    set_point_mass_draft(j, draft_tokens_io[j]);
    const uint32_t in_tok = (j == 0u) ? cur_token : draft_tokens_io[j - 1u];
    const float* h_in = (j == 0u) ? h_backbone_last_dev_ : h_mtp_cur_dev_;
    auto r = run_mtp_draft_step_topk(in_tok, h_in, mtp_seq_len_ + j, /*skip_head=*/true, 0u,
                                     nullptr);
    if (!r.ok()) return r;
  }

  uint32_t final_k = prefix_k;
  for (uint32_t j = prefix_k; j < target_k; ++j) {
    xe::gemv::TokenSelectTopKOutput tk_j{};
    auto r = run_mtp_draft_step_topk(draft_tokens_io[j - 1u], h_mtp_cur_dev_, mtp_seq_len_ + j,
                                     /*skip_head=*/false, draft_top_k, &tk_j);
    if (!r.ok()) return r;
    xe::gemv::TokenSelectTopKOutput raw_j{};
    shape_topk_logits_to_probs(tk_j, raw_j);
    if (constraint_active) {
      if (!select_masked_sampled_draft_from_topk(raw_j, V, *constraint, seed64, pos0 + j,
                                                 0x50u + j, draft_tokens_io, j,
                                                 draft_probs_out[j],
                                                 /*keep_existing_if_allowed=*/false)) {
        break;
      }
      final_k = j + 1u;
    } else {
      draft_probs_out[j] = raw_j;
      const uint32_t cnt = raw_j.header.count;
      double sum = 0.0;
      uint32_t ids[xe::gemv::kTokenSelectMaxTopK]{};
      double wts[xe::gemv::kTokenSelectMaxTopK]{};
      for (uint32_t i = 0u; i < cnt; ++i) {
        ids[i] = raw_j.candidates[i].id;
        wts[i] = static_cast<double>(raw_j.candidates[i].logit);
        sum += wts[i];
      }
      const double u_draw = static_cast<double>(xe::gemv::philox_uniform_01(
          xe::gemv::philox4x32_10(seed_lo, seed_hi, pos0 + j, 1u + j, 0u, 0u).v[0]));
      draft_tokens_io[j] = (cnt > 0u) ? sample_from_topk_dist(ids, wts, cnt, sum, u_draw) : 0u;
      final_k = j + 1u;
    }
  }

  *out_final_k = final_k;
  return Result<void>::Ok();
}

// ============================================================================
// Ticket 21 -- KV-only MTP prompt pass (the MTP layer's INPUT side only)
// ============================================================================
// Prefill never runs the MTP layer, so before this pass its own attention KV was all zeros for
// the prompt (verified: no MTP kernel is launched anywhere in Qwen4Runner::forward_chunk) and
// every draft attended over empty rows.
//
// For prompt rows [first_row, first_row + n) of the chunk just prefilled this runs exactly the
// prefix of a draft step that produces the MTP layer's K/V and Indexer-K:
//   embed -> e_norm/h_norm concat -> eh_proj -> hc_attn mix -> wq/wk/wv/idx_q/idx_k
//   -> qsa_prepare_qkv (K/V cache write) -> qsa_indexer_update (idx raw + pooled K write)
// and stops. wo, hc_combine, hc_ffn, MoE, hc_head, the draft lm_head and the argmax are not run,
// so nothing the Backbone, the verifier or the draft head reads is touched: output cannot change.
//
// Pairing (see plan_mtp_prompt_kv_chunk): slot s <- hidden state at position s (the chunk's
// res_hc row s - pos0) and the token at position s + 1. Same pair a draft step uses.
//
// Numerics: the batched projections go through the prefill GEMM (INT8-activation XMX for most
// weight types) where a draft step uses the T=1 gemv kernels. Same inputs, same weights, not
// bit-identical K/V -- which can only move draft acceptance, never the emitted tokens.

Result<void> Qwen4MtpRunner::run_prompt_kv_chunk(uint32_t pos0,
                                                 const uint32_t* chunk_tokens,
                                                 uint32_t T,
                                                 const MtpPromptChunkInfo& info,
                                                 const vision::VisionInput* vision) {
  const bool usable = prompt_kv_enabled_ && ready_ && cfg_.enabled && state_ != nullptr &&
                      weights_ != nullptr && chunk_tokens != nullptr && pk_ids_dev_ != nullptr;
  const MtpPromptKvPlan plan = plan_mtp_prompt_kv_chunk(prompt_kv_enabled_, usable, info, pos0, T,
                                                        usable ? state_->max_seq_len() : 0u,
                                                        prompt_kv_batch_);
  if (!plan.run) {
    // A prompt chunk with slots to fill that the pass did not fill (feature off, MTP disabled at
    // runtime, shape fallback): the arena misses those rows, so it is no longer a complete
    // history. A final one-token chunk owns no slot (`rows == 0`) and stays a legitimate no-op.
    prompt_hist_.on_prompt_chunk(mtp_prompt_kv_slots_expected(info, T), /*filled=*/false);
    if (plan.fallback && !prompt_kv_warned_) {
      prompt_kv_warned_ = true;
      std::fprintf(stderr,
                   "[MTP] WARNING: prompt-KV pass skipped for chunk pos0=%u T=%u; MTP prompt "
                   "history stays empty for it\n",
                   pos0, T);
    }
    return Result<void>::Ok();
  }

  const auto t0 = std::chrono::steady_clock::now();
  const auto& cfg = weights_->config();
  const auto& mtp = weights_->mtp();
  const auto& q = mtp.qsa;
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t idx_nh = weights_->indexer_n_heads();
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const bool mrope_active = state_->rope().active();
  const uint32_t mrope_sec_h = Qwen4Config::qsa_mrope_section[1];
  const uint32_t mrope_sec_w = Qwen4Config::qsa_mrope_section[2];
  if (mrope_active) {
    if (state_->kv_quant_mode() != KvQuantMode::Q8G32) {
      prompt_hist_.on_failure();
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "mtp prompt-kv: 3-axis M-RoPE requires Q8G32 KV");
    }
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) {
      prompt_hist_.on_failure();
      return eb;
    }
  }
  {
    auto eir = ensure_mtp_i8_ready(plan.slot_lo);
    if (!eir.ok()) return eir;
  }

  auto run_batches = [&]() -> Result<void> {
    std::vector<vision::RowCopy> vis_copies;
    for (uint32_t first = 0u; first < plan.rows; first += prompt_kv_batch_) {
      const uint32_t n = std::min(prompt_kv_batch_, plan.rows - first);
      const uint32_t slot = plan.slot_lo + first;  // slot s <- hidden row s - pos0
      const float* h_rows = state_->res_hc_dev + static_cast<size_t>(first) * FLAT;

      // The chunk's own token-id staging buffer is idle once the chunk finished; the draft steps
      // use it the same way (state_->token_ids_host()[0] = ...).
      fill_mtp_prompt_kv_ids(chunk_tokens, T, info, first, n, state_->token_ids_host());

      auto r = prompt_kv_cl_.reset();
      if (!r.ok()) return r;
      xe::XeExecContext exec{};
      exec.ctx = ctx_;
      exec.modules = modules_;
      exec.cmd_list = prompt_kv_cl_.raw_cmd_list();
      exec.auto_barrier = true;
      xe::XeExecContext exec_nb = exec;
      exec_nb.auto_barrier = false;
      // Default: the batched prefill GEMM (INT8-activation XMX for most weight types). EXACT:
      // the small-M kernels the draft step uses (rows in groups of <= 5), slower but closer.
      auto mm = [&](const auto& W, const float* A, float* C, uint32_t rows) {
        return prompt_kv_exact_ ? xe::mtp::small_m_matmul_f32(exec, W, A, C, rows)
                                : xe::gemm::matmul_f32(exec, W, A, C, rows);
      };

      r = prompt_kv_cl_.append_memcpy(pk_ids_dev_, state_->token_ids_host(),
                                      static_cast<size_t>(n) * sizeof(uint32_t));
      if (!r.ok()) return r;
      r = prompt_kv_cl_.append_barrier();
      if (!r.ok()) return r;

      // 1. embed(token s + 1), optional ADR-0010 §1.1 image row substitution for next-token
      //    positions [slot + 1, slot + 1 + n), e_norm/h_norm concat with hidden s, eh_proj.
      r = xe::gemv::embed_lookup_f32(exec, weights_->tok_embd(), pk_ids_dev_, n,
                                     state_->tok_emb_dev);
      if (!r.ok()) return r;
      if (vision != nullptr && !vision->empty()) {
        vis_copies.clear();
        vision::plan_row_copies(vision->spans, slot + 1u, n, &vis_copies);
        if (!vis_copies.empty()) {
          for (const vision::RowCopy& c : vis_copies) {
            const float* src = vision::copy_source(*vision, c);
            if (src == nullptr) {
              return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                       "mtp prompt-kv: vision rows missing");
            }
            float* dst = state_->tok_emb_dev + static_cast<size_t>(c.dst_row) * D;
            const size_t bytes = static_cast<size_t>(c.rows) * D * sizeof(float);
            r = prompt_kv_cl_.append_memcpy(dst, src, bytes);
            if (!r.ok()) return r;
          }
          r = prompt_kv_cl_.append_barrier();
          if (!r.ok()) return r;
        }
      }
      r = xe::mtp::eh_fuse_concat(exec, state_->tok_emb_dev, h_rows, mtp.w_e_norm, mtp.w_h_norm,
                                  pk_eh_cat_dev_, n, HC, D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = mm(mtp.w_eh_proj, pk_eh_cat_dev_, pk_h_mtp_dev_, n * HC);
      if (!r.ok()) return r;

      // 2. hc_attn mix -> state_->mixed_dev [n, D] (the inject branch only feeds hc_combine)
      r = record_hc_mix_small_m(prompt_kv_cl_, exec_nb, mtp.hc_attn, pk_h_mtp_dev_, n,
                                /*with_inject=*/false, /*skip_norm=*/false);
      if (!r.ok()) return r;

      // 3. K / V / Indexer-K projections, then cache writes at slots [slot, slot + n).
      // Ticket 53 (v1.4): Deleted dead `q.wq` ([8192, 2048]) and `q.idx_q_proj` ([512, 2048])
      // GEMMs; `qsa_prepare_qkv*` and `qsa_indexer_update` compute K/V and `idx_k_{raw,pool}` in
      // disjoint work-groups with zero data dependency on `qsa_qg_raw_dev` / `qsa_idx_q_raw_dev`.
      r = mm(q.wk, state_->mixed_dev, state_->qsa_k_raw_dev, n);
      if (!r.ok()) return r;
      r = mm(q.wv, state_->mixed_dev, state_->qsa_v_raw_dev, n);
      if (!r.ok()) return r;
      r = mm(q.idx_k_proj, state_->mixed_dev, state_->qsa_idx_k_raw_dev, n);
      if (!r.ok()) return r;

      const auto is_nvfp4_kv = [](auto m) constexpr noexcept {
        if constexpr (requires { decltype(m)::NvFp4; }) {
          return m == decltype(m)::NvFp4;
        } else {
          (void)m;
          return false;
        }
      };
      if (mrope_active) {
        vision::fill_rope_pos3(state_->rope(), slot, n, state_->vision_pos3());
        vision::write_pool_pos3(state_->rope(), slot / kpool, (slot + n) / kpool, kpool,
                                state_->vision_pool_pos3());
        r = xe::seq::qsa_prepare_qkv_q8g32_mrope(
            exec, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
            q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
            reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
            reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), nullptr, nullptr, slot, n,
            cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim,
            cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps, state_->vision_pos3(),
            mrope_sec_h, mrope_sec_w);
        if (!r.ok()) return r;
        r = xe::seq::qsa_indexer_update_mrope(
            exec, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm, q.idx_k_norm,
            state_->qsa_idx_q_dev, mtp_qsa_state_.idx_k_raw, mtp_qsa_state_.idx_k_pool, slot, n,
            idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps,
            state_->vision_pos3(), state_->vision_pool_pos3(), mrope_sec_h, mrope_sec_w);
        if (!r.ok()) return r;
      } else {
        if (is_nvfp4_kv(state_->kv_quant_mode())) {
          r = xe::seq::qsa_prepare_qkv_nvfp4(
              exec, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
              q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
              reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
              reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), slot, n,
              cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim,
              cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps);
        } else if (state_->kv_quant_mode() == KvQuantMode::Q8G32) {
          r = xe::seq::qsa_prepare_qkv_q8g32(
              exec, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
              q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
              reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
              reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), nullptr, nullptr, slot, n,
              cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim,
              cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps);
        } else {
          r = xe::seq::qsa_prepare_qkv(exec, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev,
                                       state_->qsa_v_raw_dev, q.q_norm, q.k_norm, state_->qsa_q_dev,
                                       state_->qsa_gate_dev, mtp_qsa_state_.k_cache,
                                       mtp_qsa_state_.v_cache, nullptr, nullptr, slot, n,
                                       cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
                                       cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
                                       cfg.rms_norm_eps);
        }
        if (!r.ok()) return r;
        r = xe::seq::qsa_indexer_update(exec, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev,
                                        q.idx_q_norm, q.idx_k_norm, state_->qsa_idx_q_dev,
                                        mtp_qsa_state_.idx_k_raw, mtp_qsa_state_.idx_k_pool, slot, n,
                                        idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool,
                                        cfg.rms_norm_eps);
        if (!r.ok()) return r;
      }
      if (mtp_i8_enabled_ && mtp_qsa_state_.idx_k_pool_i8 != nullptr &&
          mtp_qsa_state_.idx_k_pool_scale_fp16 != nullptr) {
        const uint32_t pool_start = slot / kpool;
        const uint32_t num_pools = ((slot + n) / kpool) - pool_start;
        if (num_pools > 0u) {
          r = xe::seq::qsa_indexer_k_pool_i8(exec, mtp_qsa_state_.idx_k_pool,
                                             mtp_qsa_state_.idx_k_pool_i8,
                                             mtp_qsa_state_.idx_k_pool_scale_fp16, pool_start,
                                             num_pools, idx_hd);
          if (!r.ok()) return r;
        }
      }

      r = prompt_kv_cl_.close();
      if (!r.ok()) return r;
      r = prompt_kv_cl_.execute_sync();
      if (!r.ok()) return r;
    }
    return Result<void>::Ok();
  };

  auto r = run_batches();
  if (!r.ok()) {
    // Never retry a failing pass: drop to today's behaviour for the rest of the process.
    prompt_kv_enabled_ = false;
    prompt_hist_.on_failure();
    return r;
  }
  mtp_kv_dirty_end_ = std::max(mtp_kv_dirty_end_, plan.slot_lo + plan.rows);
  stats_.prompt_kv_rows += plan.rows;
  stats_.prompt_kv_ms +=
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (prompt_kv_check_left_ > 0u) {
    --prompt_kv_check_left_;
    check_prompt_kv_rows(plan, chunk_tokens, T, info);  // not counted in prompt_kv_ms
  }
  return Result<void>::Ok();
}

namespace {

/// IEEE binary16 bits -> float (diagnostic helper; handles subnormals, inf and NaN).
float half_bits_to_float(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {  // subnormal half -> normal float
      exp = 127u - 15u + 1u;
      while ((mant & 0x400u) == 0u) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

}  // namespace

void Qwen4MtpRunner::check_prompt_kv_rows(const MtpPromptKvPlan& plan,
                                          const uint32_t* chunk_tokens,
                                          uint32_t T,
                                          const MtpPromptChunkInfo& info) {
  if (state_ != nullptr && state_->kv_quant_mode() != KvQuantMode::Fp16) {
    std::fprintf(stderr,
                 "[MTP] prompt-KV check skipped under kv_quant=%s (FP16 row comparator only)\n",
                 kv_quant_mode_name(state_->kv_quant_mode()));
    return;
  }
  const auto& cfg = weights_->config();
  const uint32_t FLAT = cfg.hc_count * cfg.hidden_size;
  const uint32_t kvdim = cfg.qsa_num_kv_heads * cfg.qsa_head_dim;
  const uint32_t idx_hd = weights_->indexer_head_dim();

  struct Cache {
    const char* name;
    uint16_t* base;
    uint32_t row_elems;
  };
  const Cache caches[3] = {{"K", mtp_qsa_state_.k_cache, kvdim},
                           {"V", mtp_qsa_state_.v_cache, kvdim},
                           {"idxK", mtp_qsa_state_.idx_k_raw, idx_hd}};

  uint32_t picks[3] = {0u, plan.rows / 2u, plan.rows - 1u};
  for (uint32_t pi = 0u; pi < 3u; ++pi) {
    if (pi > 0u && picks[pi] == picks[pi - 1u]) continue;
    const uint32_t row = picks[pi];
    const uint32_t slot = plan.slot_lo + row;
    uint32_t token = 0u;
    fill_mtp_prompt_kv_ids(chunk_tokens, T, info, row, 1u, &token);

    std::vector<uint16_t> before[3];
    bool ok = true;
    for (int c = 0; c < 3; ++c) {
      before[c].assign(caches[c].row_elems, 0u);
      ok = ok && allocator_
                     ->download_from_device(before[c].data(),
                                            caches[c].base +
                                                static_cast<size_t>(slot) * caches[c].row_elems,
                                            caches[c].row_elems * sizeof(uint16_t))
                     .ok();
    }
    uint32_t argmax = 0u;
    auto r = ok ? run_mtp_draft_step(token, state_->res_hc_dev + static_cast<size_t>(row) * FLAT,
                                     slot, /*argmax_only=*/true, /*use_draft_head=*/false, &argmax,
                                     nullptr)
                : Result<void>::Err(ErrorCode::GPU_ERROR, "download failed");
    if (!r.ok()) {
      std::fprintf(stderr, "[MTP] prompt-KV check slot=%u: draft step failed: %s\n", slot,
                   r.message().c_str());
      continue;
    }
    std::fprintf(stderr, "[MTP] prompt-KV check slot=%u token=%u (pass vs T=1 draft step):", slot,
                 token);
    for (int c = 0; c < 3; ++c) {
      std::vector<uint16_t> after(caches[c].row_elems, 0u);
      if (!allocator_
               ->download_from_device(after.data(),
                                      caches[c].base +
                                          static_cast<size_t>(slot) * caches[c].row_elems,
                                      caches[c].row_elems * sizeof(uint16_t))
               .ok()) {
        std::fprintf(stderr, " %s=download-failed", caches[c].name);
        continue;
      }
      double max_diff = 0.0;
      double max_ref = 0.0;
      for (uint32_t i = 0u; i < caches[c].row_elems; ++i) {
        const double a = half_bits_to_float(before[c][i]);
        const double b = half_bits_to_float(after[i]);
        max_diff = std::max(max_diff, std::fabs(a - b));
        max_ref = std::max(max_ref, std::fabs(b));
      }
      std::fprintf(stderr, " %s rel_max_err=%.3e (ref_max=%.3e)", caches[c].name,
                   max_diff / std::max(max_ref, 1e-12), max_ref);
    }
    std::fprintf(stderr, "\n");
  }
}

void Qwen4MtpRunner::restore_prompt_kv(uint32_t restore_pos, uint32_t lcp) noexcept {
  const bool usable = prompt_kv_enabled_ && ready_ && allocator_ != nullptr &&
                      weights_ != nullptr && state_ != nullptr;
  const MtpPromptKvRestorePlan plan =
      plan_mtp_prompt_kv_restore(usable, restore_pos, lcp, mtp_seq_len_, mtp_kv_dirty_end_);
  const bool clear_lookup = (lcp == 0u);
  if (!plan.keep) {
    // v1.7 Ticket 05 (C1): on an extending turn (lcp > 0), zero the MTP KV arena without wiping
    // `lookup_proposer_` so `ingest_prompt_prefix_delta` preserves prefix-delta reuse.
    zero_mtp_kv_arena();
    reset_request_state(0u, clear_lookup);
    // The suffix pass only fills slots from `restore_pos` on, so every earlier slot stays zero.
    prompt_hist_.on_restore_reset(restore_pos);
    return;
  }

  // Keep slots [0, keep_slots); zero only the stale tail [zero_lo, zero_hi) of the four caches.
  bool zeroed_ok = true;
  if (plan.zero_hi > plan.zero_lo) {
    const auto& cfg = weights_->config();
    const uint32_t qsa_kvdim = cfg.qsa_num_kv_heads * cfg.qsa_head_dim;
    const uint32_t idx_hd = weights_->indexer_head_dim();
    const uint32_t kpool = (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;
    const uint32_t max_seq = state_->max_seq_len();
    const uint32_t hi = std::min(plan.zero_hi, max_seq);
    auto zero_rows = [&](void* base, uint64_t row_bytes, uint32_t lo_row, uint32_t hi_row) {
      if (base == nullptr || hi_row <= lo_row) return;
      auto zr = allocator_->zero_device(reinterpret_cast<uint8_t*>(base) +
                                            static_cast<uint64_t>(lo_row) * row_bytes,
                                        static_cast<size_t>((hi_row - lo_row) * row_bytes));
      if (!zr.ok()) zeroed_ok = false;
    };
    zero_rows(mtp_qsa_state_.k_cache, mtp_kv_row_bytes_, plan.zero_lo, hi);
    zero_rows(mtp_qsa_state_.v_cache, mtp_kv_row_bytes_, plan.zero_lo, hi);
    zero_rows(mtp_qsa_state_.idx_k_raw, mtp_idx_row_bytes_, plan.zero_lo, hi);
    // Pooled indexer K row p covers raw slots [p * kpool, (p + 1) * kpool): it is only valid if
    // the whole block lies below keep_slots, so rows from keep_slots / kpool on are cleared.
    const uint32_t pool_lo = mtp_prompt_kv_pool_rows_kept(plan.zero_lo, kpool);
    const uint32_t pool_hi = std::min<uint32_t>((hi + kpool - 1u) / kpool, (max_seq / kpool) + 1u);
    zero_rows(mtp_qsa_state_.idx_k_pool, mtp_idx_row_bytes_, pool_lo, pool_hi);
    if (mtp_qsa_state_.idx_k_pool_i8 != nullptr) {
      zero_rows(mtp_qsa_state_.idx_k_pool_i8, mtp_idx_hd_, pool_lo, pool_hi);
      zero_rows(mtp_qsa_state_.idx_k_pool_scale_fp16, sizeof(uint16_t), pool_lo, pool_hi);
    }
    (void)qsa_kvdim;
    (void)idx_hd;
  }
  if (!zeroed_ok) {
    zero_mtp_kv_arena();  // a stale tail must never survive: fall back to the full zero
    reset_request_state(0u, clear_lookup);
    prompt_hist_.on_failure();
    return;
  }
  if (weights_ != nullptr) {
    const uint32_t clamp_kpool = (weights_->config().indexer_compress_ratio > 0u)
                                     ? weights_->config().indexer_compress_ratio : 4u;
    mtp_i8_built_pools_ =
        std::min(mtp_i8_built_pools_, mtp_prompt_kv_pool_rows_kept(plan.keep_slots, clamp_kpool));
  }
  reset_request_state(plan.keep_slots, clear_lookup);
  // Rows below keep_slots are what they were (complete or not: the flag is inherited); slots
  // between keep_slots and restore_pos are not refilled by the suffix pass.
  prompt_hist_.on_restore_keep(plan.gap);
}

bool Qwen4MtpRunner::prompt_kv_disk_views(
    MtpPromptKvDiskView (&out)[kMtpPromptKvDiskSections]) const noexcept {
  if (weights_ == nullptr || mtp_kv_arena_ == nullptr || mtp_qsa_state_.k_cache == nullptr ||
      mtp_qsa_state_.v_cache == nullptr || mtp_qsa_state_.idx_k_raw == nullptr ||
      mtp_qsa_state_.idx_k_pool == nullptr) {
    return false;
  }
  const auto& cfg = weights_->config();
  mtp_prompt_kv_disk_layout(qsa_disk_geometry(cfg.qsa_num_kv_heads, cfg.qsa_head_dim,
                                              weights_->indexer_head_dim(),
                                              cfg.indexer_compress_ratio),
                            out);
  out[0].base = reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache);
  out[1].base = reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache);
  out[2].base = reinterpret_cast<uint8_t*>(mtp_qsa_state_.idx_k_raw);
  out[3].base = reinterpret_cast<uint8_t*>(mtp_qsa_state_.idx_k_pool);
  return true;
}

void Qwen4MtpRunner::finish_disk_restore(uint32_t pos, uint32_t slots_restored) noexcept {
  // Slots [0, slots_restored) were uploaded into an arena that `reset()` had zeroed, so the arena
  // is all zero from there on: that is exactly what `dirty_end` records after a restore with keep.
  reset_request_state(slots_restored, /*clear_lookup=*/(pos == 0u));
  // Nothing restored for a prefix of `pos > 0` tokens = the whole prefix has zero history.
  prompt_hist_.on_disk_restore(pos, slots_restored);
  // v1.6 T07: the restored arena carries FP16 KV/pool rows only; INT8 pools are rebuilt lazily
  // from row 0 up to the first scoring position by `ensure_mtp_i8_ready(mtp_pos)`.
  mtp_i8_built_pools_ = 0u;
}

// ============================================================================
// Pre-Recorded Mutable Verify Graph (M = 2..5, unpruned & pruned)
// ============================================================================

// v15 T18: verify-path fused shared-expert gate-add + HC combine + next-subblock RMSNorm.
// Same kernel as the draft/decode fused path (bit-identical to shared_expert_gate_add_f4 +
// hc_combine_rms_norm_f4 for any T); y_sub is read-only and left untouched (dead after combine).
#ifdef ARCJET_ENABLE_GPU
Result<void> launch_verify_shared_gate_hc_combine_rms_norm_f4(
    const xe::XeExecContext& exec_nb,
    runtime::ZeModuleCache* modules,
    const float* mixed_dev,
    const float* w_gate_dev,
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
  auto kres = modules->get_kernel(kModHcNorm, "shared_gate_hc_combine_rms_norm_f4_kernel");
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();
  const uint32_t dim4 = hidden_size >> 2;
  uint32_t a = 0;
  auto r = ze_set_arg(k, a++, mixed_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, w_gate_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, sh_out_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, y_old_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, res_hc_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, inject_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, w_norm_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, x_norm_dev); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, T); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, hc_count); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, dim4); if (!r.ok()) return r;
  r = ze_set_arg(k, a++, eps); if (!r.ok()) return r;
  return ze_launch_1d(exec_nb, k, T * hc_count, 128u);
}
#endif

Result<void> Qwen4MtpRunner::record_verify_graph(runtime::PreRecordedCmdList& cl,
                                                 uint32_t M,
                                                 bool use_qsa_mask,
                                                 bool use_shared_verify,
                                                 VerifyReadoutMode readout_mode,
                                                 runtime::GpuTimestampProfiler* profiler,
                                                 std::vector<uint32_t>* ts_slots,
                                                 std::vector<uint8_t>* ts_tags,
                                                 float sample_temperature,
                                                 float sample_top_p,
                                                 float sample_min_p,
                                                 uint32_t sample_top_k,
                                                 uint32_t l_begin,
                                                 uint32_t l_end,
                                                 bool run_embed,
                                                 bool run_head,
                                                 TreeVerifyPhase phase,
                                                 bool hetero_per_layer) {
#ifndef ARCJET_ENABLE_GPU
  (void)cl; (void)M; (void)use_qsa_mask; (void)use_shared_verify; (void)readout_mode;
  (void)profiler; (void)ts_slots; (void)ts_tags;
  (void)sample_temperature; (void)sample_top_p; (void)sample_min_p; (void)sample_top_k;
  (void)l_begin; (void)l_end; (void)run_embed; (void)run_head; (void)phase; (void)hetero_per_layer;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const auto& cfg = weights_->config();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t eff_l_end = (l_end == 0u || l_end > L) ? L : l_end;
  const uint32_t V = cfg.vocab_size;
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t idx_nh = weights_->indexer_n_heads();
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t ple_dim = weights_->ple_embed_dim();
  const bool mrope_active = state_->rope().active();
  const uint32_t mrope_sec_h = Qwen4Config::qsa_mrope_section[1];
  const uint32_t mrope_sec_w = Qwen4Config::qsa_mrope_section[2];
  if (mrope_active) {
    if (state_->kv_quant_mode() != KvQuantMode::Q8G32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "MTP verify graph: 3-axis M-RoPE requires Q8G32 KV");
    }
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) return eb;
  }
  const bool i8_ready =
      state_->qsa_indexer_i8_enabled() && idx_nh == 4u && idx_hd == 128u;
  const bool can_fuse_combine_norm = ((D & 3u) == 0u && D <= 2048u);
  const bool can_fuse_engram = ((D & 3u) == 0u && D <= 2048u);
  const bool is_sampled_readout = (readout_mode != VerifyReadoutMode::kGreedyArgmax);
  xe::mtp::VerifyDispatchOptions dispatch_opts = xe::mtp::verify_dispatch_options_from_env();
  // Preserve explicit ARCJET_WIDE_VERIFY_XMX / ARCJET_WIDE_VERIFY_SIMT overrides cleanly while
  // ensuring M=8 dense & ALL FP32/FP16_XE routers NEVER route to kGemmPrefill (fixing +33 ms bug).
  const bool legacy_xmx_wide =
      resolve_wide_verify_xmx(M, D, is_sampled_readout, std::getenv("ARCJET_WIDE_VERIFY_XMX"),
                              std::getenv("ARCJET_WIDE_VERIFY_SIMT"));
  if (legacy_xmx_wide && M >= 9u && !dispatch_opts.force_simt && !dispatch_opts.xmx_verify_enabled) {
    dispatch_opts.force_dense_xmx_wide = true;
  }
  const bool radix_active =
      xe::seq::qsa_radix_long_context_active(qsa_radix_topk_enabled_, state_->seq_len());
  const bool use_radix_partitioned = verify_uses_radix_partitioned(radix_active, M);
  const bool use_compact_split = qsa_compact_split_verify_active(
      state_->qsa_compact_scratch() && state_->qsa_selected_blocks_dev != nullptr &&
          state_->qsa_selected_counts_dev != nullptr,
      state_->kv_quant_mode(), use_qsa_mask, radix_active, M, cfg.qsa_head_dim, kpool,
      cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, qsa_compact_split_enabled_);
  const bool effective_shared_verify = use_shared_verify && !use_compact_split;
  const xe::gemv::TwoLevelHeadBackend tl_backend = xe::gemv::resolve_two_level_backend(
      weights_->two_level_lm_head_backend(),
      weights_->has_two_level_lm_head_cpu() && verify_mixed_host_ != nullptr,
      weights_->has_two_level_lm_head_gpu() && two_level_scratch_.device_buf != nullptr &&
          two_level_cand_ids_dev_ != nullptr && two_level_cand_logits_dev_ != nullptr);
  const bool forced_rows_available =
      (verify_forced_row_ids_host_ != nullptr) &&
      (tl_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac ||
       verify_forced_row_ids_dev_ != nullptr);
  // Unified screened-LM-head decision shared verbatim with `run_verify_batch` so host readout
  // and recorded command list never diverge (including `kSparseTopK` with `top_k > 128`!).
  const bool tl_active = (tl_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac ||
                          tl_backend == xe::gemv::TwoLevelHeadBackend::GpuXe);
  const bool has_legacy_screened_head =
      (weights_->has_proxy3_lm_head() && proxy3_scratch_.device_buf != nullptr &&
       proxy3_cand_ids_dev_ != nullptr && proxy3_cand_logits_dev_ != nullptr) ||
      (weights_->has_hi6_lm_head() && hi6_scratch_.device_buf != nullptr);
  const VerifyScreenPlan screen_plan = resolve_verify_screen_plan(
      M, readout_mode, sample_top_k, sample_min_p, tl_active, has_legacy_screened_head,
      forced_rows_available);
  const uint32_t screen_top_k = screen_plan.legacy_screen_top_k;
  const bool two_level_screen_ok = screen_plan.two_level_ok;

  enum VerifyStage : uint8_t {
    kVsSnapUpload = 0,
    kVsEmbedHcInit = 1,
    kVsEngram = 2,
    kVsHcAttn = 3,
    kVsDnProj = 4,
    kVsDnConvNorm = 5,
    kVsDnRbCopy = 6,
    kVsDnRecurrent = 7,
    kVsDnNormGated = 8,
    kVsDnOutProj = 9,
    kVsQsaProj = 10,
    kVsQsaSeq = 11,
    kVsQsaOutProj = 12,
    kVsHcCombine = 13,
    kVsHcFfn = 14,
    kVsMoeRouter = 15,
    kVsMoeEu = 16,
    kVsMoeShared = 17,
    kVsHcHead = 18,
    kVsLmHead = 19,
    kVsArgmaxCopy = 20,
    kVsCount = 21
  };

  auto r = cl.reset();
  if (!r.ok()) return r;
  if (cl.is_mutable()) {
    // Pre-ticket base (160); tape mode adds one `swap` patch per DeltaNet layer (Ticket 14);
    // Ticket 42 adds up to 11 Philox/temperature/nucleus scalar patches per verify row;
    // v1.6 Ticket 07 adds 8 patches per QSA layer when multi-WG radix top-K is enabled (M <= 16).
    const uint32_t rec_layers = (eff_l_end > l_begin) ? (eff_l_end - l_begin) : 0u;
    const size_t radix_extra = use_radix_partitioned ? static_cast<size_t>(rec_layers) * 8u : 0u;
    const size_t base_patches = (rec_layers <= 1u && !run_head) ? 32u : 160u;
    cl.reserve_mutable_patches(base_patches + (tape_rows(M) ? rec_layers : 0u) +
                               static_cast<size_t>(rec_layers) * 4u +
                               (run_head ? static_cast<size_t>(M) * 24u : 0u) + radix_extra);
  }

  xe::XeExecContext exec{};
  exec.ctx = ctx_;
  exec.modules = modules_;
  exec.cmd_list = cl.raw_cmd_list();
  exec.auto_barrier = true;

  xe::XeExecContext exec_nb = exec;
  exec_nb.auto_barrier = false;

  auto vlin = [&](const xe::QuantMatrixView& W, const float* A, float* C,
                  bool is_router = false) -> Result<void> {
    return verify_linear_op(exec_nb, W, A, C, M, is_router, dispatch_opts);
  };

  uint32_t ts_cursor = 0u;
  auto mark_ts = [&](uint8_t tag) -> Result<void> {
    if (!profiler || !profiler->is_initialized() || !ts_slots || !ts_tags ||
        ts_cursor >= profiler->max_slots()) {
      return Result<void>::Ok();
    }
    auto tr = cl.append_write_global_timestamp(profiler->slot_ptr(ts_cursor));
    if (!tr.ok()) return tr;
    ts_slots->push_back(ts_cursor++);
    ts_tags->push_back(tag);
    return Result<void>::Ok();
  };

  r = mark_ts(kVsSnapUpload);
  if (!r.ok()) return r;

  if (run_embed) {
    // 1. Pre-verify state snapshot + M token IDs upload
    if (tape_rows(M)) {
      // Ticket 14 tape mode: S is NOT copied (the verify recurrent kernel writes the other buffer of
      // the ping-pong pair); only the small conv1d / Engram rings are snapshotted (~3.1 MiB on 35B).
      r = append_conv_ring_snapshot(cl);
    } else if ((state_->recurrent_arena_bytes() & 15ULL) == 0ULL) {
      r = xe::mtp::copy_f4(exec_nb, recurrent_snapshot_dev_, state_->recurrent_arena_dev(),
                           state_->recurrent_arena_bytes());
    } else {
      r = cl.append_memcpy(recurrent_snapshot_dev_, state_->recurrent_arena_dev(),
                           state_->recurrent_arena_bytes());
    }
    if (!r.ok()) return r;
    r = cl.append_memcpy(state_->token_ids_dev, state_->token_ids_host(),
                         static_cast<size_t>(M) * sizeof(uint32_t));
    if (!r.ok()) return r;
    const bool need_gpu_forced_rows =
        ((screen_top_k > 1u) ||
         (two_level_screen_ok && readout_mode == VerifyReadoutMode::kSparseTopK)) &&
        tl_backend != xe::gemv::TwoLevelHeadBackend::CpuTmac &&
        verify_forced_row_ids_dev_ != nullptr && verify_forced_row_ids_host_ != nullptr;
    if (need_gpu_forced_rows) {
      r = cl.append_memcpy(verify_forced_row_ids_dev_, verify_forced_row_ids_host_,
                           static_cast<size_t>(std::min<uint32_t>(M, kForcedVerifyRowsCap)) *
                               sizeof(uint32_t));
      if (!r.ok()) return r;
    }
    r = cl.append_barrier();
    if (!r.ok()) return r;

    r = mark_ts(kVsEmbedHcInit);
    if (!r.ok()) return r;

    // 2. Embedding + 4-stream HC init
    r = xe::gemv::embed_lookup_f32(exec_nb, weights_->tok_embd(), state_->token_ids_dev, M,
                                   state_->tok_emb_dev);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = xe::seq::hc_init(exec_nb, state_->tok_emb_dev, state_->res_hc_dev, M, HC, D);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  }

  // 3. Batched 40-layer Backbone forward pass
  bool prev_fused_next_norm = false;
  for (uint32_t l = l_begin; l < eff_l_end; ++l) {
    const auto& lw = weights_->layers()[l];
    if (phase != TreeVerifyPhase::kPostMoe) {
    // v1.8 perf-boost: Fold previous layer's CPU partial-MoE H2D + hc_combine (and next-layer
    // RMSNorm when eligible!) directly into the start of pre_moe_cl[l], eliminating 40 separate
    // upload_to_device submits and 40 tree_commit_cl_ submits per verify step!
    if (hetero_per_layer && l > 0u && hetero_cpu_out_host_ != nullptr) {
      r = cl.append_memcpy(state_->moe_out_dev, hetero_cpu_out_host_,
                           static_cast<size_t>(M) * D * sizeof(float));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      const bool can_fuse_prev_norm =
          can_fuse_combine_norm && !(use_ple_ && l == cfg.ple_layer_id);
      if (can_fuse_prev_norm) {
        r = launch_hc_combine_rms_norm_f4(exec_nb, modules_, state_->res_hc_dev,
                                          state_->moe_out_dev, state_->inject_dev,
                                          lw.hc_attn.w_norm, state_->x_norm_dev, M, HC, D,
                                          cfg.rms_norm_eps);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
        prev_fused_next_norm = true;
      } else {
        r = xe::seq::hc_combine(exec_nb, state_->res_hc_dev, state_->moe_out_dev,
                                state_->inject_dev, M, HC, D);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
        prev_fused_next_norm = false;
      }
    }

    // Dynamic PLE (Engram) injection at ArcjetModelConfig::ple_layer_id
    if (use_ple_ && l == cfg.ple_layer_id) {
      r = mark_ts(kVsEngram);
      if (!r.ok()) return r;
      r = cl.append_wait_event(verify_engram_event_);
      if (!r.ok()) return r;
      r = cl.append_memcpy(state_->ple_emb_dev, state_->engram_emb_host(),
                           static_cast<size_t>(M) * ple_dim * sizeof(float));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      const auto& pw = weights_->ple();
      r = vlin(pw.w_key, state_->ple_emb_dev, state_->ple_key_dev);
      if (!r.ok()) return r;
      r = vlin(pw.w_value, state_->ple_emb_dev, state_->ple_val_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      if (can_fuse_engram) {
        float* normed = state_->ple_scratch_dev;
        float* gate_scalars = state_->ple_scratch_dev + static_cast<size_t>(M) * FLAT;
        {
          auto kres = modules_->get_kernel(kModEngram, "engram_fused_gate_norm_f4_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          float* null_f = nullptr;
          const uint32_t dim4 = D >> 2;
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->res_hc_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->ple_key_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->ple_val_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, pw.w_norm_key); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, pw.w_norm_query); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, pw.w_norm_conv); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, normed); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, gate_scalars); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, M); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, HC); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, dim4); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.rms_norm_eps); if (!r.ok()) return r;
          r = ze_launch_1d(exec_nb, k, M * HC, 128u);
          if (!r.ok()) return r;
          r = cl.append_barrier();
          if (!r.ok()) return r;
        }
        {
          auto kres = modules_->get_kernel(kModEngram, "engram_dilated_conv_add_k4d3_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          float* null_f = nullptr;
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->res_hc_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->ple_val_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, gate_scalars); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, normed); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, pw.w_conv); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->engram_conv_state()); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_verify_ple_conv_pos_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, M); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, HC); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, D); if (!r.ok()) return r;

          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, (FLAT + 63u) / 64u, 64u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_verify_ple_conv_pos_);
            if (!r.ok()) return r;
          }
        }
        // Copy `normed` concurrently with conv_add (normed is read-only in conv_add)
        r = cl.append_memcpy(saved_engram_normed_dev_, state_->ple_scratch_dev,
                             static_cast<size_t>(M) * FLAT * sizeof(float));
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      } else {
        r = xe::seq::engram_gate_and_dilated_conv1d(
            exec, state_->res_hc_dev, state_->ple_key_dev, state_->ple_val_dev, pw.w_norm_key,
            pw.w_norm_query, pw.w_norm_conv, pw.w_conv, state_->engram_conv_state(),
            patched_verify_ple_conv_pos_, state_->ple_scratch_dev, nullptr, nullptr, nullptr, M, HC,
            D, Qwen4Config::ple_conv_kernel_size, Qwen4Config::ple_dilation, cfg.rms_norm_eps);
        if (!r.ok()) return r;
        r = cl.append_memcpy(saved_engram_normed_dev_, state_->ple_scratch_dev,
                             static_cast<size_t>(M) * FLAT * sizeof(float));
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
      prev_fused_next_norm = false;
    }

    r = mark_ts(kVsHcAttn);
    if (!r.ok()) return r;
    r = record_hc_mix_small_m(cl, exec_nb, lw.hc_attn, state_->res_hc_dev, M,
                              /*with_inject=*/true, /*skip_norm=*/prev_fused_next_norm,
                              /*use_xmx_wide=*/false, &dispatch_opts);
    if (!r.ok()) return r;
    prev_fused_next_norm = false;

    if (dflash2_attached_ && dflash2_verify_taps_dev_ != nullptr &&
        M <= kDflash2MaxVerifyTapRows) {
      uint32_t tap_slot = 0u;
      if (dflash2_tap_slot_for_attention_layer(l, &tap_slot)) {
        r = cl.append_memcpy(
            dflash2_verify_taps_dev_ +
                static_cast<size_t>(tap_slot) * kDflash2MaxVerifyTapRows * D,
            state_->mixed_dev, static_cast<size_t>(M) * D * sizeof(float));
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
    }

    if (!lw.is_qsa) {
      const auto& dn = lw.deltanet;
      auto& dns = state_->deltanet_states()[l];
      auto& sl = saved_dn_slices_[l];
      uint32_t qkv_stride = dn_cch;
      const float* z_ptr = state_->dn_qkvz_dev;
      uint32_t z_off = dn_cch;
      uint32_t z_stride = dn_cch + dn_vdim;

      r = mark_ts(kVsDnProj);
      if (!r.ok()) return r;
      if (dn.fused_qkvz) {
        r = vlin(dn.w_qkvz, state_->mixed_dev, state_->dn_qkvz_dev);
        if (!r.ok()) return r;
        qkv_stride = dn_cch + dn_vdim;
      } else {
        r = vlin(dn.w_qkv, state_->mixed_dev, state_->dn_qkvz_dev);
        if (!r.ok()) return r;
        float* z_dst = state_->dn_qkvz_dev + static_cast<size_t>(M) * dn_cch;
        r = vlin(dn.w_z, state_->mixed_dev, z_dst);
        if (!r.ok()) return r;
        qkv_stride = dn_cch;
        z_ptr = z_dst;
        z_off = 0;
        z_stride = dn_vdim;
      }
      if (!dn.fused_ba) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "split ssm_beta/ssm_alpha not wired");
      }
      r = vlin(dn.w_beta_alpha, state_->mixed_dev, state_->dn_ba_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = mark_ts(kVsDnConvNorm);
      if (!r.ok()) return r;
      r = xe::seq::deltanet_prep_gates(exec_nb, state_->dn_ba_dev, dn.dt_bias, dn.ssm_a,
                                       state_->dn_gd_dev, state_->dn_beta_dev, nullptr, M,
                                       cfg.deltanet_num_v_heads, 0u, cfg.deltanet_num_v_heads,
                                       2u * cfg.deltanet_num_v_heads);
      if (!r.ok()) return r;

      {
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = xe::seq::causal_conv1d_silu(exec_nb, state_->dn_qkvz_dev, qkv_stride, dn.w_conv,
                                        nullptr, state_->dn_conv_silu_dev, dns.conv_state,
                                        patched_verify_dn_conv_pos_[l], M, dn_cch, 4u);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_verify_dn_conv_pos_[l]);
          if (!r.ok()) return r;
        }
      }

      r = cl.append_memcpy(sl.qkv_dev, state_->dn_qkvz_dev,
                           static_cast<size_t>(M) * qkv_stride * sizeof(float));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = xe::seq::deltanet_split_l2_norm(exec_nb, state_->dn_conv_silu_dev, state_->dn_q_dev,
                                          state_->dn_k_dev, state_->dn_v_dev, M,
                                          cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
                                          cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim,
                                          cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = mark_ts(kVsDnRecurrent);
      if (!r.ok()) return r;
      r = cl.append_memcpy(sl.k_dev, state_->dn_k_dev,
                           static_cast<size_t>(M) * dn_kdim * sizeof(float));
      if (!r.ok()) return r;
      if (!tape_rows(M)) {
        // Replay mode re-runs the recurrent kernel on a rejection, so it needs v / gd / beta too.
        // Tape mode rebuilds S from the tape (decay + delta) and the saved k alone.
        r = cl.append_memcpy(sl.v_dev, state_->dn_v_dev,
                             static_cast<size_t>(M) * dn_vdim * sizeof(float));
        if (!r.ok()) return r;
        r = cl.append_memcpy(sl.gd_dev, state_->dn_gd_dev,
                             static_cast<size_t>(M) * cfg.deltanet_num_v_heads * sizeof(float));
        if (!r.ok()) return r;
        r = cl.append_memcpy(sl.beta_dev, state_->dn_beta_dev,
                             static_cast<size_t>(M) * cfg.deltanet_num_v_heads * sizeof(float));
        if (!r.ok()) return r;
      }

      if (state_->deltanet_state_bf16() && dns.ssm_state_bf16 != nullptr) {
        if (tape_rows(M) && ssm_shadow_layer_bf16_[l] != nullptr) {
          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = xe::seq::deltanet_bf16_verify_pingpong(
              exec_nb, state_->dn_q_dev, state_->dn_k_dev, state_->dn_v_dev, state_->dn_gd_dev,
              state_->dn_beta_dev, dns.ssm_state_bf16, ssm_shadow_layer_bf16_[l],
              patched_verify_ssm_swap_, state_->dn_o_dev, M, cfg.deltanet_num_k_heads,
              cfg.deltanet_head_k_dim, cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim,
              tape_delta_layer_[l], tape_decay_layer_[l], xe::seq::kDeltaNetTapeMaxRows);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_verify_ssm_swap_);
            if (!r.ok()) return r;
          }
        } else {
          // Non-tape BF16 verify (replay mode or wide copy-block M=6..33): run exact per-token
          // BF16 verify ping-pong in <= 16-row chunks using aliased dn_ssm_f32_scratch_dev as
          // ping-pong partner (0 extra VRAM), then copy back if odd chunk count.
          uint16_t* tmp_bf16 = reinterpret_cast<uint16_t*>(state_->dn_ssm_f32_scratch_dev);
          const uint64_t ssm_b = static_cast<uint64_t>(cfg.deltanet_num_v_heads) *
                                 cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim *
                                 sizeof(uint16_t);
          uint32_t cur_swap = 0u;
          for (uint32_t off = 0u; off < M; off += xe::seq::kDeltaNetTapeMaxRows) {
            const uint32_t chunk = std::min<uint32_t>(xe::seq::kDeltaNetTapeMaxRows, M - off);
            r = xe::seq::deltanet_bf16_verify_pingpong(
                exec_nb, state_->dn_q_dev + static_cast<size_t>(off) * dn_kdim,
                state_->dn_k_dev + static_cast<size_t>(off) * dn_kdim,
                state_->dn_v_dev + static_cast<size_t>(off) * dn_vdim,
                state_->dn_gd_dev + static_cast<size_t>(off) * cfg.deltanet_num_v_heads,
                state_->dn_beta_dev + static_cast<size_t>(off) * cfg.deltanet_num_v_heads,
                dns.ssm_state_bf16, tmp_bf16, cur_swap,
                state_->dn_o_dev + static_cast<size_t>(off) * dn_vdim, chunk,
                cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim, cfg.deltanet_num_v_heads,
                cfg.deltanet_head_v_dim);
            if (!r.ok()) return r;
            cur_swap ^= 1u;
            if (off + chunk < M || cur_swap == 1u) {
              r = cl.append_barrier();
              if (!r.ok()) return r;
            }
          }
          if (cur_swap == 1u) {
            r = xe::mtp::copy_f4(exec_nb, dns.ssm_state_bf16, tmp_bf16, ssm_b);
            if (!r.ok()) return r;
          }
        }
      } else if (tape_rows(M)) {
        // Ticket 14: out-of-place update + delta tape. `swap` (kernel arg 7) selects the
        // pre-verify buffer and is patched per replay.
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = xe::seq::deltanet_recurrent_pingpong(
            exec_nb, state_->dn_q_dev, state_->dn_k_dev, state_->dn_v_dev, state_->dn_gd_dev,
            state_->dn_beta_dev, dns.ssm_state, ssm_shadow_layer_[l], patched_verify_ssm_swap_,
            state_->dn_o_dev, M, cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
            cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim, tape_delta_layer_[l],
            tape_decay_layer_[l], xe::seq::kDeltaNetTapeMaxRows);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_verify_ssm_swap_);
          if (!r.ok()) return r;
        }
      } else {
        // `allow_chunkwise=false`: a 32+ row wide block must keep the token-by-token kernel so it
        // stays bit-comparable with the narrow verify and with the replay rollback (Ticket 25).
        r = xe::seq::deltanet_recurrent(exec_nb, state_->dn_q_dev, state_->dn_k_dev,
                                        state_->dn_v_dev, state_->dn_gd_dev, state_->dn_beta_dev,
                                        dns.ssm_state, state_->dn_o_dev, M,
                                        cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
                                        cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim,
                                        /*allow_chunkwise=*/false);
        if (!r.ok()) return r;
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = mark_ts(kVsDnNormGated);
      if (!r.ok()) return r;
      r = xe::seq::deltanet_norm_gated(exec_nb, state_->dn_o_dev, dn.ssm_norm, z_ptr, z_off,
                                       z_stride, state_->dn_onorm_dev, M, cfg.deltanet_num_v_heads,
                                       cfg.deltanet_head_v_dim, cfg.rms_norm_eps,
                                       deltanet_sigmoid_gate_);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = mark_ts(kVsDnOutProj);
      if (!r.ok()) return r;
      r = vlin(dn.w_out, state_->dn_onorm_dev, state_->y_sub_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    } else {
      const auto& q = lw.qsa;
      auto& qs = state_->qsa_states()[l];
      // Exact lossless QSA_SKIP on linear verify graphs: omit idx_q_proj when !use_qsa_mask
      // (qsa_idx_q_dev is never read!), and omit idx_k_proj + indexer update too when the
      // immutable context ceiling cannot exceed indexer_budget.
      const bool skip_idx_q_lin = qsa_skip_enabled_ && !use_qsa_mask;
      const bool skip_idx_k_lin =
          skip_idx_q_lin && state_->max_context_rows() > 0u &&
          state_->max_context_rows() <= cfg.indexer_budget;

      r = mark_ts(kVsQsaProj);
      if (!r.ok()) return r;
      r = vlin(q.wq, state_->mixed_dev, state_->qsa_qg_raw_dev);
      if (!r.ok()) return r;
      r = vlin(q.wk, state_->mixed_dev, state_->qsa_k_raw_dev);
      if (!r.ok()) return r;
      r = vlin(q.wv, state_->mixed_dev, state_->qsa_v_raw_dev);
      if (!r.ok()) return r;
      if (!skip_idx_q_lin) {
        r = vlin(q.idx_q_proj, state_->mixed_dev, state_->qsa_idx_q_raw_dev);
        if (!r.ok()) return r;
      }
      if (!skip_idx_k_lin) {
        r = vlin(q.idx_k_proj, state_->mixed_dev, state_->qsa_idx_k_raw_dev);
        if (!r.ok()) return r;
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = mark_ts(kVsQsaSeq);
      if (!r.ok()) return r;
      // qsa_prepare_qkv (mutable arg 11 = patched_verify_pos0_)
      {
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        if (mrope_active) {
          r = xe::seq::qsa_prepare_qkv_q8g32_mrope(
              exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev,
              q.q_norm, q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
              reinterpret_cast<uint8_t*>(qs.k_cache), reinterpret_cast<uint8_t*>(qs.v_cache),
              nullptr, nullptr, patched_verify_pos0_, M, cfg.qsa_num_attention_heads,
              cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
              cfg.rms_norm_eps, state_->vision_pos3(), mrope_sec_h, mrope_sec_w);
        } else if (state_->kv_quant_mode() == KvQuantMode::Q8G32) {
          r = xe::seq::qsa_prepare_qkv_q8g32(
              exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev,
              q.q_norm, q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
              reinterpret_cast<uint8_t*>(qs.k_cache), reinterpret_cast<uint8_t*>(qs.v_cache),
              nullptr, nullptr, patched_verify_pos0_, M, cfg.qsa_num_attention_heads,
              cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
              cfg.rms_norm_eps);
        } else {
          r = xe::seq::qsa_prepare_qkv(exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev,
                                       state_->qsa_v_raw_dev, q.q_norm, q.k_norm, state_->qsa_q_dev,
                                       state_->qsa_gate_dev, qs.k_cache, qs.v_cache, nullptr, nullptr,
                                       patched_verify_pos0_, M, cfg.qsa_num_attention_heads,
                                       cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim,
                                       cfg.qsa_rope_theta, cfg.rms_norm_eps);
        }
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 11u, &patched_verify_pos0_);
          if (!r.ok()) return r;
        }
      }

      const bool verify_i8_v16 =
          qsa_i8_verify_enabled_ && i8_ready && qs.idx_k_pool_i8 != nullptr &&
          qs.idx_k_pool_scale_fp16 != nullptr;
      xe::XeMutableU32Patcher mut_v_pos0{};
      xe::XeMutableU32Patcher mut_v_first_pool{};
      xe::XeMutableU32Patcher mut_v_num_pools{};
      if (cl.is_mutable()) {
        mut_v_pos0.user = &cl;
        mut_v_pos0.next_cmd_id = &cmdlist_next_id_cb;
        mut_v_pos0.register_u32 = &cmdlist_reg_u32_cb;
        mut_v_pos0.value_ptr = &patched_verify_pos0_;
        mut_v_first_pool = mut_v_pos0;
        mut_v_first_pool.value_ptr = &patched_verify_first_pool_;
        mut_v_num_pools = mut_v_pos0;
        mut_v_num_pools.value_ptr = &patched_verify_num_new_pools_;
      }

      if (skip_idx_k_lin) {
        r = cl.append_barrier();
        if (!r.ok()) return r;
      } else if (verify_i8_v16) {
        // v1.6 Ticket 04/07: incremental Q + K_raw + FP16/INT8 K_pool append
        if (mrope_active) {
          r = xe::seq::qsa_indexer_update_i8_mrope(
              exec_nb, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm,
              q.idx_k_norm, state_->qsa_idx_q_dev, qs.idx_k_raw, qs.idx_k_pool, qs.idx_k_pool_i8,
              qs.idx_k_pool_scale_fp16, patched_verify_pos0_, M, idx_nh, idx_hd, cfg.qsa_rotary_dim,
              cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps, state_->vision_pos3(),
              state_->vision_pool_pos3(), mrope_sec_h, mrope_sec_w, xe::seq::PagedKvDesc{},
              cl.is_mutable() ? &mut_v_pos0 : nullptr,
              cl.is_mutable() ? &mut_v_first_pool : nullptr,
              cl.is_mutable() ? &mut_v_num_pools : nullptr);
        } else {
          r = xe::seq::qsa_indexer_update_i8(
              exec_nb, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm,
              q.idx_k_norm, state_->qsa_idx_q_dev, qs.idx_k_raw, qs.idx_k_pool, qs.idx_k_pool_i8,
              qs.idx_k_pool_scale_fp16, patched_verify_pos0_, M, idx_nh, idx_hd, cfg.qsa_rotary_dim,
              cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps, xe::seq::PagedKvDesc{},
              cl.is_mutable() ? &mut_v_pos0 : nullptr,
              cl.is_mutable() ? &mut_v_first_pool : nullptr,
              cl.is_mutable() ? &mut_v_num_pools : nullptr);
        }
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      } else {
        if (mrope_active) {
          r = xe::seq::qsa_indexer_update_mrope(
              exec_nb, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm,
              q.idx_k_norm, state_->qsa_idx_q_dev, qs.idx_k_raw, qs.idx_k_pool, patched_verify_pos0_,
              M, idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps,
              state_->vision_pos3(), state_->vision_pool_pos3(), mrope_sec_h, mrope_sec_w,
              cl.is_mutable() ? &mut_v_pos0 : nullptr,
              cl.is_mutable() ? &mut_v_first_pool : nullptr,
              cl.is_mutable() ? &mut_v_num_pools : nullptr);
          if (!r.ok()) return r;
          r = cl.append_barrier();
          if (!r.ok()) return r;
        } else {
        // Pass 1: qsa_indexer_q_kraw_fused_kernel (mutable arg 5 = patched_verify_pos0_)
        {
          auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_q_kraw_fused_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->qsa_idx_q_raw_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_idx_k_raw_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, q.idx_q_norm); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_idx_q_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_raw); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_verify_pos0_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, M); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_nh); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_rotary_dim); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_rope_theta); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.rms_norm_eps); if (!r.ok()) return r;
          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, M * (idx_nh + 1u), 64u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 5u, &patched_verify_pos0_);
            if (!r.ok()) return r;
          }
        }
        r = cl.append_barrier();
        if (!r.ok()) return r;

        // Pass 2: qsa_indexer_k_pool_kernel (mutable args 3 = first_pool, 4 = num_new_pools)
        // Fixed grid = (M / kpool) + 1 (kernel early-returns if pi >= num_new_pools!).
        {
          auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_k_pool_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          const uint32_t max_new_pools = (M / kpool) + 1u;
          uint32_t a = 0;
          r = ze_set_arg(k, a++, qs.idx_k_raw); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, q.idx_k_norm); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_pool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_verify_first_pool_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_verify_num_new_pools_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_rotary_dim); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_rope_theta); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.rms_norm_eps); if (!r.ok()) return r;
          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, max_new_pools, 64u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 3u, &patched_verify_first_pool_);
            if (!r.ok()) return r;
            r = cl.register_mutable_u32_arg(cmd_id, 4u, &patched_verify_num_new_pools_);
            if (!r.ok()) return r;
          }
        }
        r = cl.append_barrier();
        if (!r.ok()) return r;
        }

        // Ticket 03: incremental INT8 indexer pool (same completed-pool range as the FP16 pool pass).
        if (i8_ready && qs.idx_k_pool_i8 != nullptr && qs.idx_k_pool_scale_fp16 != nullptr) {
          auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_k_pool_i8_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          const uint32_t max_new_pools = (M / kpool) + 1u;
          const uint32_t* null_pt = nullptr;
          uint32_t a = 0;
          r = ze_set_arg(k, a++, qs.idx_k_pool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_pool_i8); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_pool_scale_fp16); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_verify_first_pool_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_verify_num_new_pools_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, max_new_pools, 16u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 5u, &patched_verify_first_pool_);
            if (!r.ok()) return r;
            r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_verify_num_new_pools_);
            if (!r.ok()) return r;
          }
          if (use_qsa_mask) {
            r = cl.append_barrier();
            if (!r.ok()) return r;
          }
        }
      }

      if (use_qsa_mask) {
        const uint32_t score_wgs_per_t = std::max(1u, kMtpIdxScoreWgs / M);
        if (verify_i8_v16 && M <= 8u) {
          // v1.6 Ticket 04/07: query-shared SG=8 single-read dp4a INT8 indexer scores across M=1..8
          r = xe::seq::qsa_indexer_scores_i8_verify(
              exec_nb, state_->qsa_idx_q_dev, qs.idx_k_pool_i8, qs.idx_k_pool_scale_fp16,
              state_->qsa_idx_scores_dev, patched_verify_pos0_, M, idx_nh, idx_hd, kpool,
              cfg.indexer_budget, xe::seq::PagedKvDesc{}, cl.is_mutable() ? &mut_v_pos0 : nullptr);
          if (!r.ok()) return r;
          r = cl.append_barrier();
          if (!r.ok()) return r;
        } else if (i8_ready && qs.idx_k_pool_i8 != nullptr &&
                   qs.idx_k_pool_scale_fp16 != nullptr) {
          // Ticket 03: query-tiled INT8 XMX (dpas.8x8x32) indexer scores over the I8 pool.
          auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_scores_i8_xmx_prefill_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          const uint32_t* null_pt = nullptr;
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->qsa_idx_q_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_pool_i8); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_pool_scale_fp16); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_idx_scores_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_verify_pos0_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, M); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.indexer_budget); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_verify_score_blocks_); if (!r.ok()) return r;
          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, mtp_i8_score_wgs(M), 64u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_verify_pos0_);
            if (!r.ok()) return r;
            r = cl.register_mutable_u32_arg(cmd_id, 11u, &patched_verify_score_blocks_);
            if (!r.ok()) return r;
          }
          r = cl.append_barrier();
          if (!r.ok()) return r;
        } else {
          auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_scores_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->qsa_idx_q_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, qs.idx_k_pool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_idx_scores_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_verify_pos0_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, M); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_nh); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.indexer_budget); if (!r.ok()) return r;
          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, M * score_wgs_per_t, 64u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 3u, &patched_verify_pos0_);
            if (!r.ok()) return r;
          }
          r = cl.append_barrier();
          if (!r.ok()) return r;
        }
        if (use_radix_partitioned) {
          r = xe::seq::qsa_indexer_select_compact_partitioned(
              exec_nb, state_->qsa_idx_scores_dev,
              use_compact_split ? state_->qsa_selected_blocks_dev : nullptr,
              use_compact_split ? state_->qsa_selected_counts_dev : nullptr,
              patched_verify_pos0_, M, kpool, cfg.indexer_budget, /*forced_partitions=*/0u,
              cl.is_mutable() ? &mut_v_pos0 : nullptr,
              use_compact_split ? nullptr : state_->qsa_visible_mask_dev,
              /*visible_mask_stride=*/0u);
          if (!r.ok()) return r;
          r = cl.append_barrier();
          if (!r.ok()) return r;
        } else {
          auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_select_from_scores_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->qsa_idx_scores_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_visible_mask_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_verify_pos0_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, M); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.indexer_budget); if (!r.ok()) return r;
          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, M, 256u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 2u, &patched_verify_pos0_);
            if (!r.ok()) return r;
          }
          r = cl.append_barrier();
          if (!r.ok()) return r;
        }
      }

      // Flash QSA attention: v1.7 T01 Split-S compact-block kernel when compact-split is active
      // (M <= 8, Q8G32, head_dim == 256, kpool == 4, use_qsa_mask && radix_active), bypassing the
      // legacy shared-KV kernel (`use_shared_verify = false`). Otherwise Ticket 03 shared-KV verify
      // or per-row Split-S.
      const uint32_t use_mask_u32 = use_qsa_mask ? 1u : 0u;
      if (use_compact_split) {
        r = xe::seq::qsa_flash_compact_gqa8_split_q8g32(
            exec_nb, state_->qsa_q_dev, state_->qsa_gate_dev,
            reinterpret_cast<const uint8_t*>(qs.k_cache),
            reinterpret_cast<const uint8_t*>(qs.v_cache),
            state_->qsa_selected_blocks_dev, state_->qsa_selected_counts_dev, nullptr,
            state_->qsa_attn_gated_dev, patched_verify_pos0_, M, cfg.qsa_num_attention_heads,
            cfg.qsa_num_kv_heads, cfg.qsa_head_dim, kpool, cfg.indexer_budget,
            xe::seq::PagedKvDesc{}, cl.is_mutable() ? &mut_v_pos0 : nullptr);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      } else if (qsa_split_scratch_dev_ != nullptr) {
        const uint32_t gqa_group = cfg.qsa_num_attention_heads / cfg.qsa_num_kv_heads;
        const uint32_t q_chunks = (gqa_group + 7u) >> 3;
        uint32_t splits =
            choose_qsa_splits(M, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads);
        if (effective_shared_verify) {
          // Same WG/split target as the dispatcher, capped by the narrow verify split scratch.
          const uint32_t base_wgs = cfg.qsa_num_kv_heads * q_chunks;
          uint32_t s = (64u + base_wgs - 1u) / base_wgs;
          if (s < 1u) s = 1u;
          if (s > 32u) s = 32u;
          splits = s;
        }
        const uint64_t cap_slices = qsa_split_cap_slices_ /
                                    (static_cast<uint64_t>(M) * cfg.qsa_num_attention_heads);
        if (cap_slices < static_cast<uint64_t>(splits)) {
          splits = static_cast<uint32_t>(std::max<uint64_t>(1ULL, cap_slices));
        }
        if (static_cast<uint64_t>(M) * cfg.qsa_num_attention_heads * splits >
            qsa_split_cap_slices_) {
          return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                                   "MTP verify: QSA split scratch too small for this verify width");
        }
        float* split_acc = qsa_split_scratch_dev_;
        float* split_ml =
            split_acc + static_cast<size_t>(M) * cfg.qsa_num_attention_heads * splits * 256u;
        {
          const uint32_t split_wgs = effective_shared_verify
                                         ? (cfg.qsa_num_kv_heads * q_chunks * splits)
                                         : (M * cfg.qsa_num_kv_heads * q_chunks * splits);
          const char* split_kname =
              effective_shared_verify
                  ? "qsa_flash_verify_gqa8_split_q8g32_kernel"
                  : ((state_->kv_quant_mode() == KvQuantMode::Q8G32)
                         ? (xe::seq::qsa_q8g32_split_fast_enabled()
                                ? "qsa_flash_decode_gqa8_split_q8g32_kernel"
                                : "qsa_flash_decode_gqa8_split_q8g32_legacy_kernel")
                         : "qsa_flash_decode_gqa8_split_kernel");
          auto kres = modules_->get_kernel(kModQsa, split_kname);
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->qsa_q_dev); if (!r.ok()) return r;
          if (state_->kv_quant_mode() == KvQuantMode::Q8G32) {
            r = ze_set_arg(k, a++, reinterpret_cast<const uint8_t*>(qs.k_cache));
            if (!r.ok()) return r;
            r = ze_set_arg(k, a++, reinterpret_cast<const uint8_t*>(qs.v_cache));
            if (!r.ok()) return r;
          } else {
            r = ze_set_arg(k, a++, qs.k_cache); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, qs.v_cache); if (!r.ok()) return r;
          }
          r = ze_set_arg(k, a++, state_->qsa_visible_mask_dev); if (!r.ok()) return r;
          uint32_t pos_arg = 6u;
          if (effective_shared_verify) {
            const uint32_t* null_pt = nullptr;
            r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
            pos_arg = 8u;
          }
          r = ze_set_arg(k, a++, split_acc); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, split_ml); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_verify_pos0_); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, M); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_num_attention_heads); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_num_kv_heads); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, splits); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, use_mask_u32); if (!r.ok()) return r;
          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          r = ze_launch_1d(exec_nb, k, split_wgs, effective_shared_verify ? (M * 64u) : 128u);
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, pos_arg, &patched_verify_pos0_);
            if (!r.ok()) return r;
          }
          r = cl.append_barrier();
          if (!r.ok()) return r;
        }
        {
          auto kres = modules_->get_kernel(kModQsa, "qsa_flash_decode_gqa8_reduce_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          float* null_f = nullptr;
          uint32_t a = 0;
          r = ze_set_arg(k, a++, split_acc); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, split_ml); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_gate_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_attn_gated_dev); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, M); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_num_attention_heads); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, splits); if (!r.ok()) return r;
          r = ze_launch_1d(exec_nb, k, M * cfg.qsa_num_attention_heads * 2u, 64u);
          if (!r.ok()) return r;
          r = cl.append_barrier();
          if (!r.ok()) return r;
        }
      } else {
        const char* sg16_kname = (state_->kv_quant_mode() == KvQuantMode::Q8G32)
                                     ? "qsa_flash_decode_sg16_q8g32_kernel"
                                     : "qsa_flash_decode_sg16_kernel";
        auto kres = modules_->get_kernel(kModQsa, sg16_kname);
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        float* null_f = nullptr;
        uint32_t a = 0;
        r = ze_set_arg(k, a++, state_->qsa_q_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_gate_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, qs.k_cache); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, qs.v_cache); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_visible_mask_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_attn_gated_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_verify_pos0_); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, M); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.qsa_num_attention_heads); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.qsa_num_kv_heads); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.qsa_head_dim); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, use_mask_u32); if (!r.ok()) return r;
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = ze_launch_1d(exec_nb, k, M * cfg.qsa_num_attention_heads, 16u);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_verify_pos0_);
          if (!r.ok()) return r;
        }
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }

      r = mark_ts(kVsQsaOutProj);
      if (!r.ok()) return r;
      r = vlin(q.wo, state_->qsa_attn_gated_dev, state_->y_sub_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }

    // Fused post-attn HC combine + pre-FFN HC mix
    r = mark_ts(kVsHcFfn);
    if (!r.ok()) return r;
    if (can_fuse_combine_norm) {
      r = launch_hc_combine_rms_norm_f4(exec_nb, modules_, state_->res_hc_dev, state_->y_sub_dev,
                                        state_->inject_dev, lw.hc_ffn.w_norm, state_->x_norm_dev, M,
                                        HC, D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = record_hc_mix_small_m(cl, exec_nb, lw.hc_ffn, state_->res_hc_dev, M,
                                /*with_inject=*/true, /*skip_norm=*/true, /*use_xmx_wide=*/false,
                                &dispatch_opts);
      if (!r.ok()) return r;
    } else {
      r = xe::seq::hc_combine(exec_nb, state_->res_hc_dev, state_->y_sub_dev, state_->inject_dev, M,
                              HC, D);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = record_hc_mix_small_m(cl, exec_nb, lw.hc_ffn, state_->res_hc_dev, M,
                                /*with_inject=*/true, /*skip_norm=*/false, /*use_xmx_wide=*/false,
                                &dispatch_opts);
      if (!r.ok()) return r;
    }

    // MoE + Shared Expert (note: when `use_xmx_wide == true`, `linear_op` forces `auto_barrier=true`
    // so shared singleton `GemmWorkspace::a_buf` is never clobbered!)
    const auto& moe = lw.moe;
    // T18 gates M >= 2: production verify M=1 runs linear_op -> matvec_f32 (gemv_sg16_fp32 /
    // W4 v2/kpar), so M=1 keeps the exact legacy path.
    const bool verify_shared_fuse =
        M >= 2u && M <= 5u && xe::mtp::verify_shared_fusion_enabled();
    const bool verify_router_fuse =
        M >= 2u && M <= 5u && xe::mtp::verify_router_fusion_enabled() &&
        xe::mtp::verify_router_f32_supported(moe.w_router, M);
    const bool verify_shared_gate_up_fused =
        verify_shared_fuse &&
        xe::mtp::verify_shared_gate_up_supported(moe.w_sh_gate, moe.w_sh_up, M);
    r = mark_ts(kVsMoeRouter);
    if (!r.ok()) return r;
    if (verify_router_fuse) {
      r = xe::mtp::verify_router_f32(exec_nb, moe.w_router, state_->mixed_dev,
                                     state_->moe_router_logits_dev, M);
    } else {
      r = vlin(moe.w_router, state_->mixed_dev, state_->moe_router_logits_dev,
               /*is_router=*/true);
    }
    if (!r.ok()) return r;
    r = mark_ts(kVsMoeShared);
    if (!r.ok()) return r;
    if (verify_shared_gate_up_fused) {
      r = xe::mtp::verify_shared_gate_up_swiglu(exec_nb, moe.w_sh_gate, moe.w_sh_up,
                                                state_->mixed_dev, state_->moe_gate_dev, M);
    } else {
      r = vlin(moe.w_sh_gate, state_->mixed_dev, state_->moe_gate_dev);
      if (!r.ok()) return r;
      r = vlin(moe.w_sh_up, state_->mixed_dev, state_->moe_up_dev);
    }
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;

    r = mark_ts(kVsMoeRouter);
    if (!r.ok()) return r;
    if (verify_router_fuse &&
        xe::mtp::verify_router_topk_supported(cfg.num_experts, cfg.num_experts_per_tok)) {
      r = xe::mtp::verify_router_topk_softmax(exec_nb, state_->moe_router_logits_dev,
                                              state_->moe_expert_ids_dev,
                                              state_->moe_expert_weights_dev, M,
                                              cfg.num_experts, cfg.num_experts_per_tok,
                                              router_tail_cfg_);
    } else {
      r = xe::seq::moe_router_topk_softmax(exec_nb, state_->moe_router_logits_dev,
                                           state_->moe_expert_ids_dev,
                                           state_->moe_expert_weights_dev, M, cfg.num_experts,
                                           cfg.num_experts_per_tok, router_tail_cfg_);
    }
    if (!r.ok()) return r;
    if (!verify_shared_gate_up_fused) {
      r = xe::seq::swiglu_mul(exec_nb, state_->moe_gate_dev, state_->moe_up_dev,
                              state_->moe_gate_dev, M * cfg.shared_expert_intermediate_size);
      if (!r.ok()) return r;
    }
    r = cl.append_barrier();
    if (!r.ok()) return r;
    if (phase == TreeVerifyPhase::kPreMoe && hetero_per_layer && hetero_in_host_ != nullptr &&
        hetero_eids_host_ != nullptr && hetero_ewts_host_ != nullptr) {
      // Fold all 3 D2H copies into pre_moe_cl[l] (eliminates 120 blocking download_from_device calls!).
      r = cl.append_memcpy(hetero_in_host_, state_->mixed_dev,
                           static_cast<size_t>(M) * D * sizeof(float));
      if (!r.ok()) return r;
      r = cl.append_memcpy(hetero_eids_host_, state_->moe_expert_ids_dev,
                           static_cast<size_t>(M) * cfg.num_experts_per_tok * sizeof(uint32_t));
      if (!r.ok()) return r;
      r = cl.append_memcpy(hetero_ewts_host_, state_->moe_expert_weights_dev,
                           static_cast<size_t>(M) * cfg.num_experts_per_tok * sizeof(float));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }
    }  // end if (phase != TreeVerifyPhase::kPostMoe)
    if (phase == TreeVerifyPhase::kPreMoe) {
      continue;
    }

    const auto& moe_post = lw.moe;
    const bool verify_shared_fuse_post =
        M >= 2u && M <= xe::seq::kDeltaNetTapeMaxRows && xe::mtp::verify_shared_fusion_enabled();
    const bool fuse_post_ffn_norm =
        can_fuse_combine_norm && !hetero_per_layer && (l + 1u < eff_l_end || run_head) &&
        !(use_ple_ && (l + 1u) == cfg.ple_layer_id);
    const xe::mtp::VerifyDispatchPlan moe_plan = xe::mtp::plan_verify_dispatch(
        M, moe_post.w_router, moe_post.w_sh_down, moe_post.w_exp_gate, moe_post.w_exp_up,
        moe_post.w_exp_down, dispatch_opts);
    const bool use_prefill_moe = (moe_plan.moe_route == xe::mtp::VerifyMoeRoute::kGemmPrefill);
    if (use_prefill_moe) {
      // Run `w_sh_down` first (`auto_barrier=true`), then `moe_swiglu_prefill_partial` (`exec.auto_barrier=true`).
      r = mark_ts(kVsMoeShared);
      if (!r.ok()) return r;
      r = vlin(moe_post.w_sh_down, state_->moe_gate_dev, state_->moe_out_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = mark_ts(kVsMoeEu);
      if (!r.ok()) return r;
      const uint32_t gpu_i_active =
          weights_->has_hetero_moe() ? weights_->hetero_gpu_intermediate_size() : 0u;
      if (xe::gemm::moe_swiglu_prefill_partial_supported(moe_post.w_exp_gate, moe_post.w_exp_up,
                                                         moe_post.w_exp_down, gpu_i_active)) {
        r = xe::gemm::moe_swiglu_prefill_partial(
            exec, moe_post.w_exp_gate, moe_post.w_exp_up, moe_post.w_exp_down,
            state_->moe_expert_ids_dev, state_->moe_expert_weights_dev, M, cfg.num_experts_per_tok,
            state_->mixed_dev, state_->y_sub_dev, gpu_i_active);
      } else {
        r = xe::gemm::moe_swiglu_prefill(
            exec, moe_post.w_exp_gate, moe_post.w_exp_up, moe_post.w_exp_down,
            state_->moe_expert_ids_dev, state_->moe_expert_weights_dev, M, cfg.num_experts_per_tok,
            state_->mixed_dev, nullptr, nullptr, nullptr, state_->y_sub_dev);
      }
      if (!r.ok()) return r;
    } else if (moe_plan.moe_route == xe::mtp::VerifyMoeRoute::kExpertUnionXmx) {
      r = mark_ts(kVsMoeEu);
      if (!r.ok()) return r;
      r = xe::mtp::moe_swiglu_expert_union_xmx(
          exec_nb, moe_post.w_exp_gate, moe_post.w_exp_up, moe_post.w_exp_down,
          state_->moe_expert_ids_dev, state_->moe_expert_weights_dev, M, cfg.num_experts_per_tok,
          cfg.num_experts, state_->mixed_dev, eu_scratch_, state_->y_sub_dev, moe_spec_budget_);
      if (!r.ok()) return r;
      r = mark_ts(kVsMoeShared);
      if (!r.ok()) return r;
      r = vlin(moe_post.w_sh_down, state_->moe_gate_dev, state_->moe_out_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    } else {
      r = mark_ts(kVsMoeEu);
      if (!r.ok()) return r;
      const uint32_t gpu_i_active =
          weights_->has_hetero_moe() ? weights_->hetero_gpu_intermediate_size() : 0u;
      r = xe::mtp::moe_swiglu_expert_union(
          exec_nb, moe_post.w_exp_gate, moe_post.w_exp_up, moe_post.w_exp_down,
          state_->moe_expert_ids_dev, state_->moe_expert_weights_dev, M, cfg.num_experts_per_tok,
          cfg.num_experts, state_->mixed_dev, eu_scratch_, state_->y_sub_dev, moe_spec_budget_,
          nullptr, gpu_i_active);
      if (!r.ok()) return r;

      r = mark_ts(kVsMoeShared);
      if (!r.ok()) return r;
      r = vlin(moe_post.w_sh_down, state_->moe_gate_dev, state_->moe_out_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }
    const bool fuse_shared_gate_combine =
        verify_shared_fuse_post && !use_prefill_moe && fuse_post_ffn_norm;
    if (!fuse_shared_gate_combine) {
      r = xe::seq::shared_expert_gate_add(exec_nb, state_->mixed_dev, moe_post.w_sh_gate_scalar,
                                          state_->moe_out_dev, state_->y_sub_dev, M, D);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }

    // Fused post-FFN HC combine + next layer HC RMSNorm (unless Engram precedes next layer!)
    r = mark_ts(kVsHcCombine);
    if (!r.ok()) return r;
    if (fuse_shared_gate_combine) {
      const float* next_w_norm =
          (l + 1u < L) ? weights_->layers()[l + 1u].hc_attn.w_norm : weights_->hc_head().w_norm;
      r = launch_verify_shared_gate_hc_combine_rms_norm_f4(
          exec_nb, modules_, state_->mixed_dev, moe_post.w_sh_gate_scalar, state_->moe_out_dev,
          state_->y_sub_dev, state_->res_hc_dev, state_->inject_dev, next_w_norm,
          state_->x_norm_dev, M, HC, D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = true;
    } else if (fuse_post_ffn_norm) {
      const float* next_w_norm =
          (l + 1u < L) ? weights_->layers()[l + 1u].hc_attn.w_norm : weights_->hc_head().w_norm;
      r = launch_hc_combine_rms_norm_f4(exec_nb, modules_, state_->res_hc_dev, state_->y_sub_dev,
                                        state_->inject_dev, next_w_norm, state_->x_norm_dev, M, HC,
                                        D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = true;
    } else {
      r = xe::seq::hc_combine(exec_nb, state_->res_hc_dev, state_->y_sub_dev, state_->inject_dev, M,
                              HC, D);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = false;
    }
  }

  if (!run_head) {
    return cl.close();
  }

  // v1.8 perf-boost: Fold final layer (L - 1)'s CPU partial-MoE H2D + hc_combine (+ hc_head
  // RMSNorm when eligible) into head_cl!
  if (hetero_per_layer && l_begin == L && L > 0u && hetero_cpu_out_host_ != nullptr) {
    r = cl.append_memcpy(state_->moe_out_dev, hetero_cpu_out_host_,
                         static_cast<size_t>(M) * D * sizeof(float));
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    if (can_fuse_combine_norm) {
      r = launch_hc_combine_rms_norm_f4(exec_nb, modules_, state_->res_hc_dev,
                                        state_->moe_out_dev, state_->inject_dev,
                                        weights_->hc_head().w_norm, state_->x_norm_dev, M, HC, D,
                                        cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = true;
    } else {
      r = xe::seq::hc_combine(exec_nb, state_->res_hc_dev, state_->moe_out_dev,
                              state_->inject_dev, M, HC, D);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = false;
    }
  }

  // 4. Final head collapse -> lm_head for ALL M tokens
  r = mark_ts(kVsHcHead);
  if (!r.ok()) return r;
  r = record_hc_mix_small_m(cl, exec_nb, weights_->hc_head(), state_->res_hc_dev, M,
                            /*with_inject=*/false, /*skip_norm=*/prev_fused_next_norm,
                            /*use_xmx_wide=*/false, &dispatch_opts);
  if (!r.ok()) return r;

  r = mark_ts(kVsLmHead);
  if (!r.ok()) return r;
  // v1.8 Review 1 (#10) + spec-opt: Wire TwoLevelScreenedHead (GpuXe or CpuTmac) for ALL M=1..16
  // linear verify chains (greedy, kSparseTopK, and kPositionSampled!) and skip redundant
  // full-vocab scatter + argmax scans on GpuXe greedy!
  bool used_gpu_two_level_greedy = false;
  if (two_level_screen_ok && tl_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac &&
      M <= xe::gemv::kTwoLevelMaxM &&
      (readout_mode == VerifyReadoutMode::kGreedyArgmax ||
       readout_mode == VerifyReadoutMode::kSparseTopK ||
       readout_mode == VerifyReadoutMode::kPositionSampled)) {
    r = cl.append_memcpy(verify_mixed_host_, state_->mixed_dev,
                         static_cast<size_t>(M) * D * sizeof(float));
    if (!r.ok()) return r;
    r = mark_ts(kVsCount);
    if (!r.ok()) return r;
    return cl.close();
  }
  if (two_level_screen_ok && tl_backend == xe::gemv::TwoLevelHeadBackend::GpuXe) {
    const bool is_greedy_tl = (readout_mode == VerifyReadoutMode::kGreedyArgmax);
    const uint32_t k1 = std::min<uint32_t>(V, xe::gemv::kTwoLevelDefaultK1);
    const uint32_t k2 = std::min<uint32_t>(two_level_head_k2_for_mode(is_greedy_tl, screen_top_k),
                                           V);
    for (uint32_t off = 0u; off < M; off += xe::gemv::kTwoLevelGpuMaxM) {
      const uint32_t chunk = std::min<uint32_t>(xe::gemv::kTwoLevelGpuMaxM, M - off);
      const uint32_t* forced_ptr =
          (readout_mode == VerifyReadoutMode::kSparseTopK && verify_forced_row_ids_dev_ != nullptr &&
           off + chunk <= kForcedVerifyRowsCap)
              ? (verify_forced_row_ids_dev_ + off)
              : nullptr;
      float* scatter_dst = is_greedy_tl ? nullptr : (verify_logits_dev_ + static_cast<size_t>(off) * V);
      r = xe::gemv::lm_head_two_level_gpu_f32(
          exec_nb, weights_->two_level_lm_head_gpu(),
          state_->mixed_dev + static_cast<size_t>(off) * D, chunk, k1, k2, two_level_scratch_,
          two_level_cand_ids_dev_, two_level_cand_logits_dev_,
          is_greedy_tl ? (verify_argmax_dev_ + off) : nullptr, forced_ptr, scatter_dst, V);
      if (!r.ok()) return r;
      if (off + chunk < M) {
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
    }
    used_gpu_two_level_greedy = is_greedy_tl;
  } else if (screen_top_k > 0u && weights_->has_proxy3_lm_head() &&
      proxy3_scratch_.device_buf != nullptr && proxy3_cand_ids_dev_ != nullptr &&
      proxy3_cand_logits_dev_ != nullptr) {
    const uint32_t* forced = (screen_top_k > 1u) ? verify_forced_row_ids_dev_ : nullptr;
    r = xe::gemv::lm_head_proxy3_topk_rescore_f32(
        exec_nb, weights_->proxy3_lm_head(), state_->mixed_dev, M, xe::gemv::kScreenedMaxTopK,
        proxy3_scratch_, proxy3_cand_ids_dev_, proxy3_cand_logits_dev_, forced, verify_logits_dev_);
  } else if (screen_top_k > 0u && weights_->has_hi6_lm_head() &&
             hi6_scratch_.device_buf != nullptr) {
    const uint32_t* forced = (screen_top_k > 1u) ? verify_forced_row_ids_dev_ : nullptr;
    r = xe::gemv::lm_head_hi6_screen_f32(exec_nb, weights_->hi6_lm_head(), state_->mixed_dev, M,
                                         screen_top_k, hi6_scratch_, verify_logits_dev_, forced);
  } else {
    r = vlin(weights_->lm_head(), state_->mixed_dev, verify_logits_dev_);
  }
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  r = mark_ts(kVsArgmaxCopy);
  if (!r.ok()) return r;
  if (readout_mode == VerifyReadoutMode::kGreedyArgmax) {
    if (!used_gpu_two_level_greedy) {
      // On-device GPU argmax (Ticket 06 `token_select_argmax`, 128 WGs across all 8 Xe-cores -> 4*M B D2H!)
      for (uint32_t t = 0u; t < M; ++t) {
        r = xe::gemv::token_select_argmax(
            exec_nb, verify_logits_dev_ + static_cast<size_t>(t) * V, V, select_scratch_);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
        r = cl.append_memcpy(verify_argmax_dev_ + t, &select_scratch_.greedy_out_dev->token_id,
                             sizeof(uint32_t));
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
    }
    r = cl.append_memcpy(verify_argmax_host_, verify_argmax_dev_,
                         static_cast<size_t>(M) * sizeof(uint32_t));
    if (!r.ok()) return r;
  } else if (readout_mode == VerifyReadoutMode::kPositionSampled ||
             readout_mode == VerifyReadoutMode::kPositionSampledWide) {
    // Ticket 42 + Ticket 53: Zero-download position-keyed Philox on-GPU sampling (`4*M B` D2H,
    // TV == 0.0!) with Wave 1 GPU Dual-Pivot Rejection Sampling for `top_k==0` / `top_p` / `min_p`.
    const bool wide_vocab_mode = (readout_mode == VerifyReadoutMode::kPositionSampledWide);
    const bool use_dual_pivot =
        wide_vocab_mode || sample_min_p > 0.0f || xe::gemv::token_select_dual_pivot_enabled();
    for (uint32_t t = 0u; t < M; ++t) {
      xe::gemv::TokenSelectMutablePatcher patcher{};
      if (cl.is_mutable()) {
        patcher.user = &cl;
        patcher.next_cmd_id = &cmdlist_next_id_cb;
        patcher.register_u32 = &cmdlist_reg_u32_cb;
        patcher.inv_temp_bits = &patched_sample_inv_temp_bits_;
        patcher.top_p_bits = &patched_sample_top_p_bits_;
        patcher.min_p_bits = &patched_sample_min_p_bits_;
        patcher.top_k = &patched_sample_top_k_;
        patcher.seed_lo = &patched_sample_seed_lo_;
        patcher.seed_hi = &patched_sample_seed_hi_;
        patcher.seq_pos = &patched_verify_row_pos_[t];
      }
      r = xe::gemv::token_select_sample(
          exec_nb, verify_logits_dev_ + static_cast<size_t>(t) * V, V, sample_temperature,
          patched_sample_top_k_, sample_top_p, patched_sample_seed_lo_, patched_sample_seed_hi_,
          patched_verify_row_pos_[t], /*subseq=*/0u, select_scratch_, verify_argmax_dev_ + t,
          wide_vocab_mode, /*vocab_map_dev=*/nullptr, /*out_active_probs_dev=*/nullptr,
          cl.is_mutable() ? &patcher : nullptr, sample_min_p, use_dual_pivot);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }
    r = cl.append_memcpy(verify_argmax_host_, verify_argmax_dev_,
                         static_cast<size_t>(M) * sizeof(uint32_t));
    if (!r.ok()) return r;
  } else if (readout_mode == VerifyReadoutMode::kSparseTopK) {
    if (verify_topk_dev_ == nullptr || verify_topk_host_ == nullptr || M > verify_topk_cap_) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "MTP verify: kSparseTopK unavailable for this M");
    }
    const bool compute_z_all = !two_level_screen_ok && (screen_top_k == 0u);
    const float inv_temp = (sample_temperature > 0.0f) ? (1.0f / sample_temperature) : 1.0f;
    for (uint32_t t = 0u; t < M; ++t) {
      xe::gemv::TokenSelectMutablePatcher topk_patcher{};
      if (compute_z_all && cl.is_mutable()) {
        topk_patcher.user = &cl;
        topk_patcher.next_cmd_id = &cmdlist_next_id_cb;
        topk_patcher.register_u32 = &cmdlist_reg_u32_cb;
        topk_patcher.inv_temp_bits = &patched_sample_inv_temp_bits_;
      }
      r = xe::gemv::token_select_topk(
          exec_nb, verify_logits_dev_ + static_cast<size_t>(t) * V, V,
          xe::gemv::kTokenSelectMaxTopK, select_scratch_, compute_z_all, inv_temp,
          /*vocab_map_dev=*/nullptr, (compute_z_all && cl.is_mutable()) ? &topk_patcher : nullptr);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = cl.append_memcpy(verify_topk_dev_ + t, select_scratch_.topk_out_dev,
                           sizeof(xe::gemv::TokenSelectTopKOutput));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }
    r = cl.append_memcpy(verify_topk_host_, verify_topk_dev_,
                         static_cast<size_t>(M) * sizeof(xe::gemv::TokenSelectTopKOutput));
    if (!r.ok()) return r;
  } else {
    r = cl.append_memcpy(verify_logits_host_, verify_logits_dev_,
                         static_cast<size_t>(M) * V * sizeof(float));
    if (!r.ok()) return r;
  }
  r = mark_ts(kVsCount);
  if (!r.ok()) return r;

  return cl.close();
#endif
}

Result<void> Qwen4MtpRunner::run_verify_batch(const uint32_t* tokens,
                                              uint32_t M,
                                              VerifyReadoutMode readout_mode,
                                              uint32_t* selected_tokens_out,
                                              float temperature,
                                              uint32_t top_k,
                                              float top_p,
                                              uint64_t seed64,
                                              float min_p) {
  const auto& cfg = weights_->config();
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t V = cfg.vocab_size;
  const uint32_t pos0 = state_->seq_len();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;

  // v1.8 Review 1 (#8): Always materialize any pending HCW_LAZY DeltaNet commit BEFORE entering
  // legacy verify (e.g., <tool_call> constrained fallback, K=0 probe, or forced debug verify)!
  {
    auto fl = flush_lazy_deltanet_commit();
    if (!fl.ok()) return fl;
  }

  if (M == 0u || M > verify_rows_cap_ ||
      (readout_mode == VerifyReadoutMode::kFullLogits && M > kMaxVerifyM) ||
      (readout_mode == VerifyReadoutMode::kSparseTopK && M > verify_topk_cap_)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "MTP verify batch M out of range");
  }
  const uint32_t safe_budget = safe_speculative_verify_budget(
      state_->slot_base(), state_->max_seq_len(), pos0, state_->arena_rows(), M);
  if (safe_budget < M) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds slot/pool capacity");
  }
  const xe::gemv::TwoLevelHeadBackend tl_backend = xe::gemv::resolve_two_level_backend(
      weights_->two_level_lm_head_backend(),
      weights_->has_two_level_lm_head_cpu() && verify_mixed_host_ != nullptr,
      weights_->has_two_level_lm_head_gpu() && two_level_scratch_.device_buf != nullptr &&
          two_level_cand_ids_dev_ != nullptr && two_level_cand_logits_dev_ != nullptr);
  const bool tl_active = (tl_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac ||
                          tl_backend == xe::gemv::TwoLevelHeadBackend::GpuXe);
  const bool has_legacy_screened_head =
      (weights_->has_proxy3_lm_head() && proxy3_scratch_.device_buf != nullptr &&
       proxy3_cand_ids_dev_ != nullptr && proxy3_cand_logits_dev_ != nullptr) ||
      (weights_->has_hi6_lm_head() && hi6_scratch_.device_buf != nullptr);
  // Promote kPositionSampled -> kPositionSampledWide whenever the active screened LM head cannot
  // serve this (M, top_k, min_p), ensuring kPositionSampled graph slots NEVER alias screened vs
  // unscreened recordings!
  if (readout_mode == VerifyReadoutMode::kPositionSampled) {
    if (tl_active) {
      if (M > xe::gemv::kTwoLevelMaxM || top_k == 0u ||
          top_k > xe::gemv::kTwoLevelDefaultK2Sampled || min_p > 0.0f) {
        readout_mode = VerifyReadoutMode::kPositionSampledWide;
      }
    } else if (has_legacy_screened_head) {
      if (M > 8u || top_k == 0u || top_k >= xe::gemv::kScreenedMaxTopK || min_p > 0.0f) {
        readout_mode = VerifyReadoutMode::kPositionSampledWide;
      }
    }
  }
  const bool forced_rows_available =
      (verify_forced_row_ids_host_ != nullptr) &&
      (tl_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac ||
       verify_forced_row_ids_dev_ != nullptr);
  const VerifyScreenPlan screen_plan = resolve_verify_screen_plan(
      M, readout_mode, top_k, min_p, tl_active, has_legacy_screened_head, forced_rows_available);
  const bool two_level_screen_ok = screen_plan.two_level_ok;
  last_verify_used_screened_ = screen_plan.any_screened();
  if (verify_forced_row_ids_host_ != nullptr && M <= kForcedVerifyRowsCap) {
    for (uint32_t m = 0u; m < M; ++m) {
      verify_forced_row_ids_host_[m] =
          (m + 1u < M) ? tokens[m + 1u] : xe::gemv::kScreenedInvalidTokenId;
    }
  }
  if (rollback_mode_ == MtpRollbackMode::kPingPongTape && !tape_rows(M)) {
    // Wide copy-block step in tape mode: it snapshots and replays the state arena in place, so the
    // arena must hold the authoritative S first (one S copy when the shadow is authoritative).
    auto nr = normalize_recurrent_state();
    if (!nr.ok()) return nr;
  }

  // Save pre-verify conv positions & token history length for exact rollback on error or rejection
  const size_t saved_hist_len = state_->token_history().size();
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      const uint32_t cp = state_->deltanet_states()[l].conv_pos;
      saved_dn_conv_pos_[l] = cp;
      patched_verify_dn_conv_pos_[l] = cp;
    }
  }
  saved_engram_conv_pos_ = state_->engram_conv_pos();
  patched_verify_ple_conv_pos_ = saved_engram_conv_pos_;
  patched_verify_pos0_ = pos0;
  patched_verify_ssm_swap_ = ssm_parity_;  // Ticket 14: pre-verify S buffer for this step
  patched_verify_first_pool_ = pos0 / kpool;
  patched_verify_num_new_pools_ = ((pos0 + M) / kpool) - patched_verify_first_pool_;
  patched_verify_score_blocks_ =
      mtp_i8_blocks_per_split((pos0 + M) / kpool, mtp_i8_score_splits(M));
  // Ticket 03: keep the INT8 indexer pools current before the graph reads them (lazy SSD-restore
  // rebuild for the MTP layer; Backbone catch-up for any writer that bypassed the I8 watermark).
  arm_radix_regime(xe::seq::qsa_radix_long_context_active(qsa_radix_topk_enabled_, pos0));
  arm_mrope_regime(state_->rope().active());
  if (state_->rope().active()) {
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) return eb;
    vision::fill_rope_pos3(state_->rope(), pos0, M, state_->vision_pos3());
    vision::write_pool_pos3(state_->rope(), pos0 / kpool, (pos0 + M) / kpool, kpool,
                            state_->vision_pool_pos3());
  }
  {
    auto eir = ensure_mtp_i8_ready(mtp_seq_len_);
    if (!eir.ok()) return eir;
    auto ebb = ensure_backbone_i8_pools(pos0 / kpool);
    if (!ebb.ok()) return ebb;
  }

  const float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 0.0f;
  patched_sample_inv_temp_bits_ = f32_to_u32_bits(inv_temp);
  patched_sample_top_p_bits_ = f32_to_u32_bits(top_p);
  patched_sample_min_p_bits_ = f32_to_u32_bits(min_p);
  patched_sample_top_k_ = top_k;
  patched_sample_seed_lo_ = static_cast<uint32_t>(seed64);
  patched_sample_seed_hi_ = static_cast<uint32_t>(seed64 >> 32u);
  for (uint32_t t = 0u; t < M && t < kCopyMaxRows; ++t) {
    patched_verify_row_pos_[t] = pos0 + t;
  }

  struct HostStateGuard {
    Qwen4State* st = nullptr;
    const Qwen4Weights* w = nullptr;
    size_t hist_len = 0;
    uint32_t eng_pos = 0;
    const std::vector<uint32_t>* dn_pos = nullptr;
    bool committed = false;
    ~HostStateGuard() {
      if (!committed && st && w && dn_pos) {
        st->token_history().resize(hist_len);
        st->engram_conv_pos() = eng_pos;
        const uint32_t num_l = w->config().num_hidden_layers;
        for (uint32_t l = 0; l < num_l; ++l) {
          if (!w->layers()[l].is_qsa) {
            st->deltanet_states()[l].conv_pos = (*dn_pos)[l];
          }
        }
      }
    }
  } host_guard{state_, weights_, saved_hist_len, saved_engram_conv_pos_, &saved_dn_conv_pos_,
               false};

  for (uint32_t t = 0; t < M; ++t) {
    state_->token_history().push_back(tokens[t]);
    state_->token_ids_host()[t] = tokens[t];
  }

  bool engram_in_flight = false;
  struct EngramGuard {
    runtime::EngramPrefetcher* eng = nullptr;
    bool* active = nullptr;
    ~EngramGuard() {
      if (active && *active && eng) {
        (void)eng->wait_ready();
        *active = false;
      }
    }
  } engram_guard{engram_, &engram_in_flight};

  if (use_ple_) {
    auto er = verify_engram_event_.reset_from_host();
    if (!er.ok()) return er;
    er = engram_->prefetch_async(state_->token_history().data(), pos0, M,
                                 state_->engram_emb_host());
    if (!er.ok()) return er;
    engram_in_flight = true;
  }

  const bool use_qsa_mask = ((pos0 + M) / kpool) > (cfg.indexer_budget / kpool);
  const bool radix_active =
      xe::seq::qsa_radix_long_context_active(qsa_radix_topk_enabled_, pos0);
  const bool use_compact_split = qsa_compact_split_verify_active(
      state_->qsa_compact_scratch() && state_->qsa_selected_blocks_dev != nullptr &&
          state_->qsa_selected_counts_dev != nullptr,
      state_->kv_quant_mode(), use_qsa_mask, radix_active, M, cfg.qsa_head_dim, kpool,
      cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, qsa_compact_split_enabled_);
  // Ticket 15 + v1.7 T05: suppress legacy shared-KV verify whenever Split-S compact-block QSA
  // is active (`M <= 8`), preventing the 200K M=4 (35.65 ms) / M=5 (245.15 ms) cliff.
  const bool use_shared_verify =
      mtp_verify_should_use_shared_kv(use_compact_split, pos0, M, cfg, state_->kv_quant_mode());
  const bool do_prof =
      (mtp_profile_enabled_ || (std::getenv("ARCJET_PROFILE_VERIFY") != nullptr) ||
       (std::getenv("ARCJET_PROFILE_MTP") != nullptr)) &&
      (stats_.total_steps == 2u);

  runtime::PreRecordedCmdList* active_cl = &verify_cl_;
  double rec_us = 0.0;
  double mutate_us = 0.0;
  bool used_mutable_replay = false;

  runtime::GpuTimestampProfiler prof;
  std::vector<uint32_t> ts_slots;
  std::vector<uint8_t> ts_tags;

  wait_dflash2_lazy_copy();

  const auto t_exec0 = std::chrono::steady_clock::now();
  Result<void> r = Result<void>::Ok();
  if (weights_->has_hetero_moe()) {
#ifndef ARCJET_ENABLE_GPU
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
    // v1.8 Review 1 (#14) + perf-boost: Cached per-layer mutable Hetero MoE command lists
    // (`pre_moe_cl[L]` + `post_moe_cl[L]` + `head_cl`) with folded D2H/H2D/hc_combine —
    // ZERO per-step CL re-records, ZERO blocking download/upload submits, ZERO tree_commit_cl_!
    if (M > runtime::kHeteroMaxTokens) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                               "hetero legacy verify M exceeds kHeteroMaxTokens");
    }
    if (hetero_in_host_ == nullptr || hetero_cpu_out_host_ == nullptr ||
        hetero_eids_host_ == nullptr || hetero_ewts_host_ == nullptr) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                               "hetero legacy verify: staging buffer not initialized");
    }
    if (use_ple_) {
      r = engram_->wait_ready();
      engram_in_flight = false;
      if (!r.ok()) return r;
      r = verify_engram_event_.signal_from_host();
      if (!r.ok()) return r;
    }
    const uint32_t D = cfg.hidden_size;
    const uint32_t top_k_exp = cfg.num_experts_per_tok;
    auto* mailbox = weights_->hetero_mailbox();
    auto exec_cl_sync = [](runtime::PreRecordedCmdList& cl) -> Result<void> {
      if (cl.is_mutable()) {
        auto cr = cl.commit_mutable_updates();
        if (!cr.ok()) return cr;
      }
      return cl.execute_sync();
    };

    HeteroLegacyGraphKey hkey{};
    hkey.valid = true;
    hkey.M = M;
    hkey.use_qsa_mask = use_qsa_mask;
    hkey.use_shared_verify = use_shared_verify;
    hkey.radix_active = radix_active;
    hkey.min_p_active = (min_p > 0.0f);
    hkey.screened_head = last_verify_used_screened_;
    hkey.readout_mode = readout_mode;
    hkey.slot_base = state_->slot_base();
    hkey.dflash2_capture = (dflash2_attached_ && dflash2_verify_taps_dev_ != nullptr);
    hkey.mrope_active = state_->rope().active();

    HeteroLayerCmdEntry* h_cached = nullptr;
    uint32_t h_idx = 0u;
    bool h_hit = false;
    if (mutable_supported_ && !do_prof) {
      const auto lr = hetero_legacy_cache_policy_.lookup_or_assign(hkey);
      h_idx = lr.entry_index;
      h_hit = lr.hit;
      h_cached = &hetero_legacy_cache_[h_idx];
      if (h_hit) {
        stats_.hetero_cache_hits++;
        stats_.verify_graph_replays++;
        used_mutable_replay = true;
      } else {
        stats_.hetero_cache_misses++;
        stats_.verify_graph_rebuilds++;
      }
    }

    const bool use_cached_plan = (h_cached != nullptr && h_cached->num_layers >= L);
    if (use_cached_plan && !h_hit) {
      const auto t_rec0 = std::chrono::steady_clock::now();
      bool all_mut = true;
      for (uint32_t l = 0u; l < L; ++l) {
        if (!h_cached->pre_moe_cl[l].is_initialized()) {
          r = h_cached->pre_moe_cl[l].init(ctx_, /*request_mutable=*/true);
          if (!r.ok()) return r;
        }
        if (!h_cached->post_moe_cl[l].is_initialized()) {
          r = h_cached->post_moe_cl[l].init(ctx_, /*request_mutable=*/false);
          if (!r.ok()) return r;
        }
        r = record_verify_graph(h_cached->pre_moe_cl[l], M, use_qsa_mask, use_shared_verify,
                                readout_mode, nullptr, nullptr, nullptr, temperature, top_p, min_p,
                                top_k, l, l + 1u, /*run_embed=*/(l == 0u), /*run_head=*/false,
                                TreeVerifyPhase::kPreMoe, /*hetero_per_layer=*/true);
        if (!r.ok()) return r;
        r = record_verify_graph(h_cached->post_moe_cl[l], M, use_qsa_mask, use_shared_verify,
                                readout_mode, nullptr, nullptr, nullptr, temperature, top_p, min_p,
                                top_k, l, l + 1u, /*run_embed=*/false, /*run_head=*/false,
                                TreeVerifyPhase::kPostMoe, /*hetero_per_layer=*/true);
        if (!r.ok()) return r;
        if (!h_cached->pre_moe_cl[l].is_mutable()) all_mut = false;
      }
      if (!h_cached->head_cl.is_initialized()) {
        r = h_cached->head_cl.init(ctx_, /*request_mutable=*/true);
        if (!r.ok()) return r;
      }
      r = record_verify_graph(h_cached->head_cl, M, use_qsa_mask, use_shared_verify, readout_mode,
                              nullptr, nullptr, nullptr, temperature, top_p, min_p, top_k,
                              /*l_begin=*/L, /*l_end=*/L, /*run_embed=*/false, /*run_head=*/true,
                              TreeVerifyPhase::kFull, /*hetero_per_layer=*/true);
      if (!r.ok()) return r;
      if (!h_cached->head_cl.is_mutable()) all_mut = false;
      rec_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_rec0)
                   .count();
      stats_.verify_record_ms += rec_us * 1e-3;
      if (all_mut) {
        hetero_legacy_cache_policy_.commit_valid(h_idx, hkey);
      }
    }

    for (uint32_t l = 0u; l < L; ++l) {
      runtime::PreRecordedCmdList* pre_cl =
          use_cached_plan ? &h_cached->pre_moe_cl[l] : &verify_cl_;
      runtime::PreRecordedCmdList* post_cl =
          use_cached_plan ? &h_cached->post_moe_cl[l] : &rollback_cl_;
      if (!use_cached_plan) {
        r = record_verify_graph(*pre_cl, M, use_qsa_mask, use_shared_verify, readout_mode, nullptr,
                                nullptr, nullptr, temperature, top_p, min_p, top_k, l, l + 1u,
                                /*run_embed=*/(l == 0u), /*run_head=*/false,
                                TreeVerifyPhase::kPreMoe, /*hetero_per_layer=*/true);
        if (!r.ok()) return r;
      }
      r = exec_cl_sync(*pre_cl);
      if (!r.ok()) return r;

      // D2H copies already completed inside pre_cl! Wake P-core CpuMoeWorker immediately.
      const uint64_t ep = mailbox->allocate_epoch();
      runtime::HeteroLayerRequest hreq{};
      hreq.layer_idx = l;
      hreq.M = M;
      hreq.hidden_size = D;
      hreq.top_k = top_k_exp;
      hreq.input_dtype = runtime::HeteroActDType::FP32;
      hreq.include_shared_expert = false;
      hreq.epoch = ep;
      hreq.input_act_ptr = hetero_in_host_;
      hreq.cpu_out_fp16_ptr = nullptr;
      hreq.cpu_out_f32_ptr = hetero_cpu_out_host_;
      const uint32_t n_exp = M * top_k_exp;
      std::memcpy(hreq.active_expert_ids, hetero_eids_host_,
                  static_cast<size_t>(n_exp) * sizeof(uint32_t));
      std::memcpy(hreq.expert_weights, hetero_ewts_host_,
                  static_cast<size_t>(n_exp) * sizeof(float));
      auto pr = mailbox->publish_layer(hreq);
      if (!pr.ok()) return Result<void>::Err(pr.error(), pr.message());
      runtime::HeteroLayerWaitGuard wait_guard(mailbox, pr.value());

      if (!use_cached_plan) {
        r = record_verify_graph(*post_cl, M, use_qsa_mask, use_shared_verify, readout_mode, nullptr,
                                nullptr, nullptr, temperature, top_p, min_p, top_k, l, l + 1u,
                                /*run_embed=*/false, /*run_head=*/false, TreeVerifyPhase::kPostMoe,
                                /*hetero_per_layer=*/true);
        if (!r.ok()) return r;
      }
      r = post_cl->execute_async();
      if (!r.ok()) return r;

      Result<void> gpu_r = post_cl->wait_complete();
      Result<void> cpu_r = wait_guard.wait();
      if (!gpu_r.ok()) return gpu_r;
      if (!cpu_r.ok()) return cpu_r;
    }

    runtime::PreRecordedCmdList* head_cl =
        use_cached_plan ? &h_cached->head_cl : &verify_cl_;
    if (!use_cached_plan) {
      r = record_verify_graph(*head_cl, M, use_qsa_mask, use_shared_verify, readout_mode, nullptr,
                              nullptr, nullptr, temperature, top_p, min_p, top_k, /*l_begin=*/L,
                              /*l_end=*/L, /*run_embed=*/false, /*run_head=*/true,
                              TreeVerifyPhase::kFull, /*hetero_per_layer=*/true);
      if (!r.ok()) return r;
    }
    r = exec_cl_sync(*head_cl);
    if (!r.ok()) return r;
#endif
  } else {
    const bool bypass_sparse_slot =
        (readout_mode == VerifyReadoutMode::kSparseTopK) && !last_verify_used_screened_ &&
        (has_screened_verify_lm_head() || weights_->has_two_level_lm_head());
    if (do_prof) {
      if (prof.init(ctx_, allocator_, 1024u).ok()) {
        ts_slots.reserve(1024u);
        ts_tags.reserve(1024u);
      }
      const auto t0 = std::chrono::steady_clock::now();
      r = record_verify_graph(verify_cl_, M, use_qsa_mask, use_shared_verify, readout_mode,
                              &prof, &ts_slots, &ts_tags, temperature, top_p, min_p, top_k);
      if (!r.ok()) return r;
      rec_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      stats_.verify_record_ms += rec_us * 1e-3;
      stats_.verify_graph_rebuilds++;
    } else if (mutable_supported_ && !bypass_sparse_slot &&
               verify_graph_slot(M, use_qsa_mask, use_shared_verify, readout_mode) != nullptr) {
      auto& slot = *verify_graph_slot(M, use_qsa_mask, use_shared_verify, readout_mode);
      if (!slot.recorded) {
        const auto t0 = std::chrono::steady_clock::now();
        r = ensure_mutable_cl(slot);
        if (!r.ok()) return r;
        r = record_verify_graph(slot.cl, M, use_qsa_mask, use_shared_verify, readout_mode, nullptr,
                                nullptr, nullptr, temperature, top_p, min_p, top_k);
        if (!r.ok()) return r;
        if (slot.cl.is_mutable()) {
          r = slot.cl.commit_mutable_updates();
          if (!r.ok()) return r;
        }
        slot.recorded = true;
        rec_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                     .count();
        stats_.verify_record_ms += rec_us * 1e-3;
        stats_.verify_graph_rebuilds++;
      } else {
        const auto t0 = std::chrono::steady_clock::now();
        r = slot.cl.commit_mutable_updates();
        if (!r.ok()) return r;
        mutate_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                        .count();
        stats_.verify_mutate_ms += mutate_us * 1e-3;
        stats_.verify_graph_replays++;
        used_mutable_replay = true;
      }
      active_cl = &slot.cl;
    } else if (mutable_supported_ && M <= xe::seq::kDeltaNetTapeMaxRows &&
               (readout_mode == VerifyReadoutMode::kGreedyArgmax ||
                readout_mode == VerifyReadoutMode::kSparseTopK ||
                readout_mode == VerifyReadoutMode::kPositionSampled ||
                readout_mode == VerifyReadoutMode::kPositionSampledWide)) {
      // v1.8 spec-opt: Cache non-ladder linear-chain graphs (e.g. M=1 sampled/greedy, M=6..16
      // cascade copy-blocks & kSparseTopK, plus unscreened kSparseTopK when min_p > 0) in the
      // 32-way LRU mutable cache with zero steady-state rebuilds and strict isolation!
      TreeVerifyGraphKey lin_key{};
      lin_key.valid = true;
      lin_key.B = M;
      lin_key.qsa_skip = qsa_skip_enabled_ && !use_qsa_mask;
      lin_key.skip_idx_k = lin_key.qsa_skip && state_->max_context_rows() > 0u &&
                           state_->max_context_rows() <= cfg.indexer_budget;
      lin_key.readout_mode = readout_mode;
      lin_key.slot_base = state_->slot_base();
      lin_key.linear_chain = true;
      lin_key.use_qsa_mask = use_qsa_mask;
      lin_key.use_shared_verify = use_shared_verify;
      lin_key.radix_active = radix_active;
      lin_key.screened_head = last_verify_used_screened_;
      lin_key.min_p_active = (min_p > 0.0f);
      lin_key.dflash2_capture = (dflash2_attached_ && dflash2_verify_taps_dev_ != nullptr);
      lin_key.mrope_active = state_->rope().active();
      const auto lr = tree_verify_cache_policy_.lookup_or_assign(lin_key);
      auto& entry = tree_verify_cache_[lr.entry_index];
      if (!lr.hit) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!entry.cl.is_initialized()) {
          r = entry.cl.init(ctx_, /*request_mutable=*/true);
          if (!r.ok()) return r;
        }
        r = record_verify_graph(entry.cl, M, use_qsa_mask, use_shared_verify, readout_mode, nullptr,
                                nullptr, nullptr, temperature, top_p, min_p, top_k);
        if (!r.ok()) return r;
        if (entry.cl.is_mutable()) {
          r = entry.cl.commit_mutable_updates();
          if (!r.ok()) return r;
          tree_verify_cache_policy_.commit_valid(lr.entry_index, lin_key);
        }
        rec_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                     .count();
        stats_.verify_record_ms += rec_us * 1e-3;
        stats_.verify_graph_rebuilds++;
        stats_.tree_cache_misses++;
        if (lr.evicted) stats_.tree_cache_evictions++;
      } else {
        const auto t0 = std::chrono::steady_clock::now();
        r = entry.cl.commit_mutable_updates();
        if (!r.ok()) return r;
        mutate_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                        .count();
        stats_.verify_mutate_ms += mutate_us * 1e-3;
        stats_.verify_graph_replays++;
        stats_.tree_cache_hits++;
        used_mutable_replay = true;
      }
      active_cl = &entry.cl;
    } else {
      const auto t0 = std::chrono::steady_clock::now();
      r = record_verify_graph(verify_cl_, M, use_qsa_mask, use_shared_verify, readout_mode,
                              nullptr, nullptr, nullptr, temperature, top_p, min_p, top_k);
      if (!r.ok()) return r;
      rec_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      stats_.verify_record_ms += rec_us * 1e-3;
      stats_.verify_graph_rebuilds++;
    }

    r = active_cl->execute_async();
    if (!r.ok()) return r;

    if (use_ple_) {
      r = engram_->wait_ready();
      engram_in_flight = false;
      if (!r.ok()) {
        (void)verify_engram_event_.signal_from_host();
        (void)active_cl->wait_complete();
        return r;
      }
      r = verify_engram_event_.signal_from_host();
      if (!r.ok()) {
        (void)active_cl->wait_complete();
        return r;
      }
    }

    r = active_cl->wait_complete();
    if (!r.ok()) return r;
  }
  const auto t_exec1 = std::chrono::steady_clock::now();

  // v1.8 Review 1 (#10): If TwoLevelScreenedHead CPU T-MAC handled lm_head in legacy verify,
  // score verify_mixed_host_[0..M-1] on CPU right now (greedy, kSparseTopK, AND kPositionSampled)!
  {
    if (two_level_screen_ok && tl_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac &&
        weights_->two_level_lm_head() != nullptr && M <= xe::gemv::kTwoLevelMaxM &&
        (readout_mode == VerifyReadoutMode::kGreedyArgmax ||
         readout_mode == VerifyReadoutMode::kSparseTopK ||
         readout_mode == VerifyReadoutMode::kPositionSampled)) {
      const bool is_greedy = (readout_mode == VerifyReadoutMode::kGreedyArgmax);
      if (readout_mode == VerifyReadoutMode::kPositionSampled) {
        if (verify_topk_host_ != nullptr && M <= verify_topk_cap_) {
          r = score_verify_rows_two_level_cpu(*weights_->two_level_lm_head(), verify_mixed_host_, M,
                                              /*is_greedy=*/false, nullptr, verify_argmax_host_,
                                              verify_topk_host_);
          if (!r.ok()) return r;
          for (uint32_t t = 0u; t < M; ++t) {
            verify_argmax_host_[t] = sample_sparse_topk_philox(
                verify_topk_host_[t], temperature, top_p, top_k, seed64, pos0 + t, /*subseq=*/0u);
          }
        } else {
          // Safe stack-chunked fallback when TREEWY=0 (verify_topk_cap_ == 5) and wide M=6..16.
          const uint32_t D_h = cfg.hidden_size;
          std::array<xe::gemv::TokenSelectTopKOutput, 4> chunk_topk{};
          for (uint32_t off = 0u; off < M; off += 4u) {
            const uint32_t cnt = std::min<uint32_t>(4u, M - off);
            r = score_verify_rows_two_level_cpu(
                *weights_->two_level_lm_head(),
                verify_mixed_host_ + static_cast<size_t>(off) * D_h, cnt, /*is_greedy=*/false,
                nullptr, verify_argmax_host_ + off, chunk_topk.data());
            if (!r.ok()) return r;
            for (uint32_t j = 0u; j < cnt; ++j) {
              verify_argmax_host_[off + j] = sample_sparse_topk_philox(
                  chunk_topk[j], temperature, top_p, top_k, seed64, pos0 + off + j, /*subseq=*/0u);
            }
          }
        }
      } else {
        const uint32_t* forced_ptr = (!is_greedy && verify_forced_row_ids_host_ != nullptr &&
                                      M <= kForcedVerifyRowsCap)
                                         ? verify_forced_row_ids_host_
                                         : nullptr;
        r = score_verify_rows_two_level_cpu(*weights_->two_level_lm_head(), verify_mixed_host_, M,
                                            is_greedy, forced_ptr, verify_argmax_host_,
                                            is_greedy ? nullptr : verify_topk_host_);
        if (!r.ok()) return r;
      }
    }
  }

  // Advance host-side conv ring cursors after successful GPU execution
  if (use_ple_) {
    const uint32_t ple_hist =
        (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;
    state_->engram_conv_pos() = (saved_engram_conv_pos_ + M) % ple_hist;
  }
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      state_->deltanet_states()[l].conv_pos = (saved_dn_conv_pos_[l] + M) % 3u;
    }
  }

  if (do_prof && prof.is_initialized() && ts_slots.size() >= 2u) {
    constexpr uint8_t kVsCount = 21u;
    double stage_us[kVsCount] = {};
    for (size_t i = 0; i + 1u < ts_slots.size(); ++i) {
      const uint8_t tag = ts_tags[i];
      if (tag < kVsCount) {
        stage_us[tag] += prof.elapsed_us(ts_slots[i], ts_slots[i + 1u]);
      }
    }
    const double gpu_tot = prof.elapsed_us(ts_slots.front(), ts_slots.back());
    const double exec_us = std::chrono::duration<double, std::micro>(t_exec1 - t_exec0).count();
    const double wall_us = rec_us + mutate_us + exec_us;
    static const char* kStageNames[kVsCount] = {
        "snap_upload",   "embed_hc_init", "engram",        "hc_attn",       "dn_proj",
        "dn_conv_norm",  "dn_rb_copy",    "dn_recurrent",  "dn_norm_gated", "dn_out_proj",
        "qsa_proj",      "qsa_seq",       "qsa_out_proj",  "hc_combine",    "hc_ffn",
        "moe_router",    "moe_eu",        "moe_shared",    "hc_head",       "lm_head",
        "argmax_copy",
    };
    std::printf(
        "[PROFILE-VERIFY] M=%u pos0=%u pruned=%d mutable_replay=%d | wall=%.1f us "
        "(record=%.1f us mutate=%.1f us exec=%.1f us) gpu=%.1f us (ts=%zu)\n",
        M, pos0, use_qsa_mask ? 1 : 0, used_mutable_replay ? 1 : 0, wall_us, rec_us, mutate_us,
        exec_us, gpu_tot, ts_slots.size());
    for (uint8_t s = 0; s < kVsCount; ++s) {
      std::printf("  %-14s: %9.1f us (%5.1f%%)\n", kStageNames[s], stage_us[s],
                  (gpu_tot > 0.0) ? (100.0 * stage_us[s] / gpu_tot) : 0.0);
    }
    std::fflush(stdout);
  }

  host_guard.committed = true;

  const bool has_token_readout =
      (readout_mode == VerifyReadoutMode::kGreedyArgmax ||
       readout_mode == VerifyReadoutMode::kPositionSampled ||
       readout_mode == VerifyReadoutMode::kPositionSampledWide);
  if (has_token_readout && selected_tokens_out != nullptr) {
    for (uint32_t t = 0u; t < M; ++t) {
      const uint32_t tid = verify_argmax_host_[t];
      selected_tokens_out[t] = (tid < V) ? tid : 0u;
    }
  }
  return Result<void>::Ok();
}

// ============================================================================
// Ticket 32c: batched decode across conversations (rows = different sequences)
// ============================================================================
//
// One step for M conversations: the weight-bound stages (small-M linear ops, HC small-M, expert-union
// MoE, lm_head, argmax) are the verify graph's, recorded once over M rows. Every per-sequence stage
// runs once per row with M = 1 on that row's own state: its slot's QSA KV / Indexer rows at its own
// position, and its own recurrent copy (DeltaNet S + conv1d ring + Engram dilated-conv ring). The row
// launches of one stage write disjoint scratch and share one barrier. No snapshot / tape: a batched
// step is never rolled back.

Qwen4MtpRunner::BatchedDispatchPlan Qwen4MtpRunner::plan_batched_dispatch(
    uint32_t M,
    bool need_logits,
    bool allow_screened_logits,
    bool want_full_logits,
    xe::gemv::TwoLevelHeadBackend tl_backend,
    bool has_i8_qsa,
    bool has_compact_qsa,
    bool dual_tier_moe_enabled) noexcept {
  BatchedDispatchPlan plan{};
  plan.use_i8_qsa = has_i8_qsa;
  plan.use_compact_qsa = has_compact_qsa;
  plan.use_dual_tier_moe = dual_tier_moe_enabled;

  const bool m_ok_gpu = (M >= 1u && M <= xe::gemv::kTwoLevelGpuMaxM);
  const bool m_ok_cpu = (M >= 1u && M <= xe::gemv::kTwoLevelMaxM);
  if (!want_full_logits) {
    if (tl_backend == xe::gemv::TwoLevelHeadBackend::GpuXe && m_ok_gpu) {
      if (!need_logits) {
        plan.head_mode = BatchedHeadMode::kGpuTwoLevelGreedy;
        plan.head_k2 = xe::gemv::kTwoLevelDefaultK2Greedy;
      } else if (allow_screened_logits) {
        plan.head_mode = BatchedHeadMode::kGpuTwoLevelSampled;
        plan.head_k2 = xe::gemv::kTwoLevelDefaultK2Sampled;
      }
    } else if (tl_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac && m_ok_cpu) {
      if (!need_logits) {
        plan.head_mode = BatchedHeadMode::kCpuTwoLevelGreedy;
        plan.head_k2 = xe::gemv::kTwoLevelDefaultK2Greedy;
      } else if (allow_screened_logits) {
        plan.head_mode = BatchedHeadMode::kCpuTwoLevelSampled;
        plan.head_k2 = xe::gemv::kTwoLevelDefaultK2Sampled;
      }
    }
  }

  plan.dispatch_flags =
      static_cast<uint32_t>(plan.head_mode) |
      (plan.use_i8_qsa ? (1u << 3u) : 0u) |
      (plan.use_compact_qsa ? (1u << 4u) : 0u) |
      (plan.use_dual_tier_moe ? (1u << 5u) : 0u);
  return plan;
}

uint64_t Qwen4MtpRunner::compute_qsa_split_cap_slices(uint32_t max_rows,
                                                      uint32_t num_q_heads,
                                                      uint32_t num_kv_heads) noexcept {
  if (max_rows == 0u || num_q_heads == 0u || num_kv_heads == 0u ||
      (num_q_heads % num_kv_heads) != 0u) {
    return 0ULL;
  }
  uint64_t max_m_splits = std::max<uint64_t>(48ULL, static_cast<uint64_t>(max_rows) * 4ULL);
  for (uint32_t m = 1u; m <= max_rows; ++m) {
    const uint32_t s = choose_qsa_splits(m, num_q_heads, num_kv_heads);
    const uint64_t prod = static_cast<uint64_t>(m) * static_cast<uint64_t>(s);
    if (prod > max_m_splits) max_m_splits = prod;
  }
  return static_cast<uint64_t>(num_q_heads) * max_m_splits;
}

bool Qwen4MtpRunner::batched_qsa_i8_active(bool state_i8_enabled,
                                           bool verify_i8_enabled,
                                           uint32_t idx_nh,
                                           uint32_t idx_hd,
                                           uint32_t kpool) noexcept {
  return state_i8_enabled && verify_i8_enabled && idx_nh == 4u && idx_hd == 128u && kpool == 4u;
}

Qwen4MtpRunner::BatchedGraphSlotLookup Qwen4MtpRunner::prepare_batched_graph_slot(
    const BatchedRow* rows,
    uint32_t M,
    const uint8_t* row_mask,
    const BatchedDispatchPlan& plan) noexcept {
  BatchedGraphSlotLookup out{};
  if (rows == nullptr || row_mask == nullptr || M == 0u || M > kMaxBatchRows) {
    return out;
  }
  std::array<v19::BatchedRowKeyInput, kMaxBatchRows> key_in{};
  for (uint32_t i = 0u; i < M; ++i) {
    key_in[i].slot_base = rows[i].slot_base;
    key_in[i].rec = rows[i].recurrent;
    key_in[i].rec_gen = rows[i].rec_gen;
    key_in[i].h_backbone = rows[i].h_backbone;
    key_in[i].mask = row_mask[i];
    key_in[i].mtp_kv = (rows[i].update_mtp_kv && rows[i].h_backbone != nullptr) ? 1u : 0u;
    key_in[i].mrope = (rows[i].rope != nullptr && rows[i].rope->active()) ? 1u : 0u;
  }
  out.canon_map = v19::canonicalize_batch_rows(key_in.data(), M, plan.dispatch_flags, plan.head_k2);
  if (!out.canon_map.valid) {
    return out;
  }
  const auto lru = batched_graph_lru_policy_.lookup_or_allocate(out.canon_map.key);
  out.entry_idx = lru.entry_idx;
  out.hit = lru.hit;
  out.evicted = lru.evicted_dirty;
  out.valid = true;
  // v1.9: On ANY miss/eviction (`!hit`), IMMEDIATELY destroy the victim command list and clear
  // `recorded` BEFORE any prefetch/record work can run or fail, so evicted `p_old.dev` handles
  // NEVER linger in Level Zero residency or see `zeCommandListReset` after `zeMemFree`.
  if (!lru.hit && out.entry_idx < batched_graph_lru_.size()) {
    batched_graph_lru_[out.entry_idx].cl.shutdown();
    batched_graph_lru_[out.entry_idx].recorded = false;
  }
  stats_.batched_graph_lru_hits = batched_graph_lru_policy_.hits();
  stats_.batched_graph_lru_misses = batched_graph_lru_policy_.misses();
  stats_.batched_graph_lru_evictions = batched_graph_lru_policy_.evictions();
  stats_.batched_graph_dev_invalidations = batched_graph_lru_policy_.dev_invalidations();
  return out;
}

void Qwen4MtpRunner::abandon_batched_graph_slot(uint32_t entry_idx) noexcept {
  if (entry_idx < batched_graph_lru_.size()) {
    batched_graph_lru_[entry_idx].cl.shutdown();
    batched_graph_lru_[entry_idx].recorded = false;
    batched_graph_lru_policy_.mark_invalid(entry_idx);
  }
}

bool Qwen4MtpRunner::batched_graph_slot_recorded(uint32_t entry_idx) const noexcept {
  return (entry_idx < batched_graph_lru_.size()) && batched_graph_lru_[entry_idx].recorded;
}

void Qwen4MtpRunner::mark_batched_graph_slot_recorded_for_test(uint32_t entry_idx) noexcept {
  if (entry_idx < batched_graph_lru_.size()) {
    batched_graph_lru_[entry_idx].recorded = true;
  }
}

uint32_t Qwen4MtpRunner::invalidate_batched_graphs_for_dev(const void* dev) noexcept {
  if (dev == nullptr) return 0u;
  uint32_t total = 0u;
  std::array<uint32_t, v19::BatchedGraphLruPolicy::kCapacity> indices{};
  while (true) {
    const uint32_t n = batched_graph_lru_policy_.invalidate_for_dev(
        dev, indices.data(), static_cast<uint32_t>(indices.size()));
    if (n == 0u) break;
    for (uint32_t i = 0u; i < n; ++i) {
      const uint32_t idx = indices[i];
      if (idx < batched_graph_lru_.size()) {
        batched_graph_lru_[idx].cl.shutdown();
        batched_graph_lru_[idx].recorded = false;
      }
    }
    total += n;
  }
  stats_.batched_graph_dev_invalidations = batched_graph_lru_policy_.dev_invalidations();
  return total;
}

QsaLayerState Qwen4MtpRunner::mtp_qsa_view_at(uint32_t base) const noexcept {
  QsaLayerState v{};
  if (mtp_arena_views_.k_cache == nullptr || mtp_kpool_ == 0u) return v;
  auto at = [](uint16_t* p, uint64_t byte_off) -> uint16_t* {
    return reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(p) + byte_off);
  };
  v.k_cache = at(mtp_arena_views_.k_cache, static_cast<uint64_t>(base) * mtp_kv_row_bytes_);
  v.v_cache = at(mtp_arena_views_.v_cache, static_cast<uint64_t>(base) * mtp_kv_row_bytes_);
  v.idx_k_raw = at(mtp_arena_views_.idx_k_raw, static_cast<uint64_t>(base) * mtp_idx_row_bytes_);
  v.idx_k_pool = at(mtp_arena_views_.idx_k_pool, static_cast<uint64_t>(base / mtp_kpool_) * mtp_idx_row_bytes_);
  if (mtp_arena_views_.idx_k_pool_i8 != nullptr && mtp_idx_hd_ > 0u) {
    const uint64_t pool_off = static_cast<uint64_t>(base / mtp_kpool_);
    v.idx_k_pool_i8 = mtp_arena_views_.idx_k_pool_i8 + pool_off * mtp_idx_hd_;
    v.idx_k_pool_scale_fp16 = mtp_arena_views_.idx_k_pool_scale_fp16 + pool_off;
  }
  return v;
}

Result<const float*> Qwen4MtpRunner::download_batched_logits_row(uint32_t row_idx,
                                                                 bool require_exact_unscreened) {
#ifndef ARCJET_ENABLE_GPU
  (void)row_idx;
  (void)require_exact_unscreened;
  return Result<const float*>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!ready_ || weights_ == nullptr || state_ == nullptr || verify_logits_dev_ == nullptr ||
      verify_logits_host_ == nullptr) {
    return Result<const float*>::Err(ErrorCode::INTERNAL_ERROR, "batched logits: MTP runner not ready");
  }
  if (row_idx >= last_batched_m_ || row_idx >= kMaxBatchRows) {
    return Result<const float*>::Err(ErrorCode::INVALID_ARGUMENT, "batched logits: row_idx out of range");
  }
  const uint32_t canon_idx = last_batched_orig_to_canon_[row_idx];
  if (canon_idx >= verify_rows_cap_) {
    return Result<const float*>::Err(ErrorCode::INVALID_ARGUMENT, "batched logits: canon_idx out of range");
  }
  const uint32_t V = weights_->config().vocab_size;
  const uint32_t D = weights_->config().hidden_size;

  // CpuTmac sampled mode already scored exact top-K2 candidates on host: scatter into host row 0
  // with zero GPU round-trip when unscreened full-vocab logits are not required!
  if (last_batched_head_mode_ == BatchedHeadMode::kCpuTwoLevelSampled &&
      !require_exact_unscreened && verify_topk_host_ != nullptr && canon_idx < verify_topk_cap_) {
    std::fill_n(verify_logits_host_, V, -std::numeric_limits<float>::infinity());
    const auto& topk = verify_topk_host_[canon_idx];
    const uint32_t cnt = std::min<uint32_t>(topk.header.count, xe::gemv::kTokenSelectMaxTopK);
    for (uint32_t c = 0u; c < cnt; ++c) {
      const uint32_t id = topk.candidates[c].id;
      if (id < V) verify_logits_host_[id] = topk.candidates[c].logit;
    }
    return Result<const float*>::Ok(verify_logits_host_);
  }

  // Greedy screened mode skipped full-vocab logits, and rare grammar redraws need exact full-vocab
  // logits across every allowed token: run 1-row exact `matvec_f32` from intact `state_->mixed_dev`.
  const bool need_exact_recompute =
      (last_batched_head_mode_ == BatchedHeadMode::kGpuTwoLevelGreedy) ||
      (last_batched_head_mode_ == BatchedHeadMode::kCpuTwoLevelGreedy) ||
      (require_exact_unscreened &&
       (last_batched_head_mode_ == BatchedHeadMode::kGpuTwoLevelSampled ||
        last_batched_head_mode_ == BatchedHeadMode::kCpuTwoLevelSampled));
  const size_t dev_off = static_cast<size_t>(canon_idx) * V;
  if (need_exact_recompute) {
    auto r = rollback_cl_.reset();
    if (!r.ok()) return Result<const float*>::Err(r.error(), r.message());
    xe::XeExecContext exec{};
    exec.ctx = ctx_;
    exec.modules = modules_;
    exec.cmd_list = rollback_cl_.raw_cmd_list();
    exec.auto_barrier = true;
    r = xe::gemv::matvec_f32(exec, weights_->lm_head(),
                             state_->mixed_dev + static_cast<size_t>(canon_idx) * D,
                             verify_logits_dev_ + dev_off);
    if (!r.ok()) return Result<const float*>::Err(r.error(), r.message());
    r = rollback_cl_.append_memcpy(verify_logits_host_, verify_logits_dev_ + dev_off,
                                   static_cast<size_t>(V) * sizeof(float));
    if (!r.ok()) return Result<const float*>::Err(r.error(), r.message());
    r = rollback_cl_.close();
    if (!r.ok()) return Result<const float*>::Err(r.error(), r.message());
    r = rollback_cl_.execute_sync();
    if (!r.ok()) return Result<const float*>::Err(r.error(), r.message());
    return Result<const float*>::Ok(verify_logits_host_);
  }

  // Copy 1 single row into offset 0 of `verify_logits_host_` (keeps ADR-0003 USM_Host <= 16 MiB!).
  auto r = allocator_->copy_device(verify_logits_host_, verify_logits_dev_ + dev_off,
                                   static_cast<size_t>(V) * sizeof(float));
  if (!r.ok()) return Result<const float*>::Err(r.error(), r.message());
  return Result<const float*>::Ok(verify_logits_host_);
#endif
}

Result<void> Qwen4MtpRunner::record_batched_graph(runtime::PreRecordedCmdList& cl,
                                                  const BatchedRow* rows,
                                                  uint32_t M,
                                                  const uint8_t* row_mask,
                                                  const BatchedDispatchPlan& plan,
                                                  runtime::GpuTimestampProfiler* profiler,
                                                  std::vector<uint32_t>* ts_slots,
                                                  std::vector<uint8_t>* ts_tags,
                                                  uint32_t* expert_dbg_dev) {
#ifndef ARCJET_ENABLE_GPU
  (void)cl; (void)rows; (void)M; (void)row_mask; (void)plan; (void)profiler; (void)ts_slots;
  (void)ts_tags; (void)expert_dbg_dev;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const auto& cfg = weights_->config();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t V = cfg.vocab_size;
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint32_t nvh = cfg.deltanet_num_v_heads;
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t idx_nh = weights_->indexer_n_heads();
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t ple_dim = weights_->ple_embed_dim();
  const uint32_t qdim = cfg.qsa_num_attention_heads * cfg.qsa_head_dim;
  const uint32_t kvdim = cfg.qsa_num_kv_heads * cfg.qsa_head_dim;
  const uint32_t topk = cfg.num_experts_per_tok;
  const uint32_t mask_stride_rows = state_->max_context_rows();
  const uint32_t pool_stride_rows = mask_stride_rows / kpool + 1u;
  const uint32_t max_top_blocks = std::max<uint32_t>(1u, cfg.indexer_budget / kpool);
  const uint32_t mrope_sec_h = Qwen4Config::qsa_mrope_section[1];
  const uint32_t mrope_sec_w = Qwen4Config::qsa_mrope_section[2];
  int32_t row_vis_ord[kMaxBatchRows];
  uint32_t vis_count = 0u;
  for (uint32_t i = 0u; i < M; ++i) {
    if (rows[i].rope != nullptr && rows[i].rope->active()) {
      row_vis_ord[i] = static_cast<int32_t>(vis_count++);
    } else {
      row_vis_ord[i] = -1;
    }
  }
  if (vis_count > 0u) {
    if (state_->kv_quant_mode() != KvQuantMode::Q8G32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "batched decode: 3-axis M-RoPE requires Q8G32 KV");
    }
    auto eb = state_->ensure_batch_vision_rope_buffers(
        vis_count, kMaxBatchRows * 2u, state_->max_context_rows() / kpool + 2u);
    if (!eb.ok()) return eb;
  }
  const bool can_fuse = ((D & 3u) == 0u && D <= 2048u);
  if (!can_fuse) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "batched decode: needs the fused HC/Engram path");
  }
  if (qsa_split_scratch_dev_ == nullptr) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "batched decode: needs the GQA-8 split attention path");
  }
  uint32_t masked_rows = 0u;
  for (uint32_t i = 0; i < M; ++i) {
    if (row_mask[i] != 0u) ++masked_rows;
  }
  const uint32_t max_splits = static_cast<uint32_t>(
      qsa_split_cap_slices_ / (static_cast<uint64_t>(M) * cfg.qsa_num_attention_heads));
  uint32_t splits = choose_qsa_splits(M, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads);
  if (masked_rows > 0u && max_splits > splits) {
    // When only 1..masked_rows rows are long (past indexer budget), give them more attention splits
    // up to what the split scratch holds so a single 120K row is not throttled by M short rows.
    splits = std::min(choose_qsa_splits(masked_rows, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads),
                      max_splits);
  }
  if (max_splits > 0u && splits > max_splits) {
    splits = max_splits;
  }
  if (static_cast<uint64_t>(M) * cfg.qsa_num_attention_heads * splits > qsa_split_cap_slices_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "batched decode: QSA split scratch too small");
  }
  const uint32_t gqa_group = cfg.qsa_num_attention_heads / cfg.qsa_num_kv_heads;
  const uint32_t q_chunks = (gqa_group + 7u) >> 3;
  const uint32_t split_wgs_row = cfg.qsa_num_kv_heads * q_chunks * splits;
  float* split_acc = qsa_split_scratch_dev_;
  float* split_ml = split_acc + static_cast<size_t>(M) * cfg.qsa_num_attention_heads * splits * 256u;
  const uint32_t score_wgs_row = std::max(1u, kMtpIdxScoreWgs / std::max(1u, masked_rows));

  // Same stage tags as the verify graph so the two profiles read side by side.
  enum : uint8_t {
    kBsUpload = 0, kBsEmbed = 1, kBsEngram = 2, kBsHcAttn = 3, kBsDnProj = 4, kBsDnConvNorm = 5,
    kBsDnRecurrent = 7, kBsDnNormGated = 8, kBsDnOutProj = 9, kBsQsaProj = 10, kBsQsaSeq = 11,
    kBsQsaOutProj = 12, kBsHcCombine = 13, kBsHcFfn = 14, kBsMoeRouter = 15, kBsMoeEu = 16,
    kBsMoeShared = 17, kBsHcHead = 18, kBsLmHead = 19, kBsArgmax = 20, kBsCount = 21
  };

  // Row r's pointer into the recurrent copy for a pointer `p` into the state arena.
  const auto* arena0 = static_cast<const uint8_t*>(state_->recurrent_arena_dev());
  auto row_rec = [&](uint32_t r, const float* p) -> float* {
    return reinterpret_cast<float*>(rows[r].recurrent + (reinterpret_cast<const uint8_t*>(p) - arena0));
  };
  auto row_rec_u16 = [&](uint32_t r, const uint16_t* p) -> uint16_t* {
    return reinterpret_cast<uint16_t*>(rows[r].recurrent +
                                       (reinterpret_cast<const uint8_t*>(p) - arena0));
  };

  auto r = cl.reset();
  if (!r.ok()) return r;
  if (cl.is_mutable()) {
    // Per row: 30 conv1d + 1 Engram + 10 QSA x (prep + idx + i8_pool[2] + score + sel + split) + 4 MTP KV
    cl.reserve_mutable_patches(static_cast<size_t>(M) * (L * 8u + 32u));
  }

  xe::XeExecContext exec{};
  exec.ctx = ctx_;
  exec.modules = modules_;
  exec.cmd_list = cl.raw_cmd_list();
  exec.auto_barrier = true;
  xe::XeExecContext exec_nb = exec;
  exec_nb.auto_barrier = false;

  uint32_t ts_cursor = 0u;
  auto mark_ts = [&](uint8_t tag) -> Result<void> {
    if (!profiler || !profiler->is_initialized() || !ts_slots || !ts_tags ||
        ts_cursor >= profiler->max_slots()) {
      return Result<void>::Ok();
    }
    auto tr = cl.append_write_global_timestamp(profiler->slot_ptr(ts_cursor));
    if (!tr.ok()) return tr;
    ts_slots->push_back(ts_cursor++);
    ts_tags->push_back(tag);
    return Result<void>::Ok();
  };
  // A u32 kernel argument patched per step (positions, ring cursors).
  auto mutable_launch = [&](ze_kernel_handle_t k, uint32_t gx, uint32_t lx,
                            std::initializer_list<std::pair<uint32_t, const uint32_t*>> patches) -> Result<void> {
    uint64_t cmd_id = 0;
    if (cl.is_mutable()) {
      auto cid = cl.next_mutable_command_id();
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    auto lr = ze_launch_1d(exec_nb, k, gx, lx);
    if (!lr.ok()) return lr;
    if (cl.is_mutable()) {
      for (const auto& pa : patches) {
        lr = cl.register_mutable_u32_arg(cmd_id, pa.first, pa.second);
        if (!lr.ok()) return lr;
      }
    }
    return Result<void>::Ok();
  };
  auto get_k = [&](const char* mod, const char* name) -> Result<ze_kernel_handle_t> {
    return modules_->get_kernel(mod, name);
  };

  r = mark_ts(kBsUpload);
  if (!r.ok()) return r;
  r = cl.append_memcpy(state_->token_ids_dev, state_->token_ids_host(), static_cast<size_t>(M) * sizeof(uint32_t));
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  r = mark_ts(kBsEmbed);
  if (!r.ok()) return r;
  r = xe::gemv::embed_lookup_f32(exec_nb, weights_->tok_embd(), state_->token_ids_dev, M, state_->tok_emb_dev);
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  // Ticket 32c/32d: MTP-layer KV-only upkeep for batched rows (runs right after embed_lookup while
  // tok_emb_dev holds embed(token[pos]) and CPU Engram gather overlaps on the host). Keeps each
  // sequence's MTP KV current so returning to solo speculation recovers acceptance immediately.
  bool any_mtp_kv = false;
  if (weights_->has_mtp() && mtp_arena_views_.k_cache != nullptr) {
    for (uint32_t i = 0; i < M; ++i) {
      if (rows[i].update_mtp_kv && rows[i].h_backbone != nullptr) any_mtp_kv = true;
    }
  }
  if (any_mtp_kv) {
    const auto& mtp = weights_->mtp();
    const auto& mq = mtp.qsa;
    for (uint32_t i = 0; i < M; ++i) {
      if (rows[i].update_mtp_kv && rows[i].h_backbone != nullptr) {
        r = cl.append_memcpy(state_->res_hc_dev + static_cast<size_t>(i) * FLAT, rows[i].h_backbone,
                             static_cast<size_t>(FLAT) * sizeof(float));
        if (!r.ok()) return r;
      }
    }
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = xe::mtp::eh_fuse_concat(exec_nb, state_->tok_emb_dev, state_->res_hc_dev, mtp.w_e_norm,
                                mtp.w_h_norm, eh_cat_dev_, M, HC, D, cfg.rms_norm_eps);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = xe::gemm::matmul_f32(exec, mtp.w_eh_proj, eh_cat_dev_, h_mtp_cur_dev_, M * HC);
    if (!r.ok()) return r;
    r = record_hc_mix_small_m(cl, exec_nb, mtp.hc_attn, h_mtp_cur_dev_, M,
                              /*with_inject=*/false, /*skip_norm=*/false);
    if (!r.ok()) return r;
    r = linear_op(exec_nb, mq.wq, state_->mixed_dev, state_->qsa_qg_raw_dev, M);
    if (!r.ok()) return r;
    r = linear_op(exec_nb, mq.wk, state_->mixed_dev, state_->qsa_k_raw_dev, M);
    if (!r.ok()) return r;
    r = linear_op(exec_nb, mq.wv, state_->mixed_dev, state_->qsa_v_raw_dev, M);
    if (!r.ok()) return r;
    r = linear_op(exec_nb, mq.idx_q_proj, state_->mixed_dev, state_->qsa_idx_q_raw_dev, M);
    if (!r.ok()) return r;
    r = linear_op(exec_nb, mq.idx_k_proj, state_->mixed_dev, state_->qsa_idx_k_raw_dev, M);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    for (uint32_t i = 0; i < M; ++i) {
      if (!rows[i].update_mtp_kv || rows[i].h_backbone == nullptr) continue;
      const QsaLayerState mv = mtp_qsa_view_at(rows[i].slot_base);
      const bool row_mrope = (row_vis_ord[i] >= 0);
      const uint32_t* mtp_pos3_i =
          row_mrope ? (state_->batch_vision_pos3() + 3u * (kMaxBatchRows + i)) : nullptr;
      const uint32_t* pool_pos3_i =
          row_mrope ? state_->batch_vision_pool_pos3(static_cast<uint32_t>(row_vis_ord[i]))
                    : nullptr;
      {
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        if (row_mrope) {
          r = xe::seq::qsa_prepare_qkv_q8g32_mrope(
              exec_nb, state_->qsa_qg_raw_dev + static_cast<size_t>(i) * 2u * qdim,
              state_->qsa_k_raw_dev + static_cast<size_t>(i) * kvdim,
              state_->qsa_v_raw_dev + static_cast<size_t>(i) * kvdim, mq.q_norm, mq.k_norm,
              state_->qsa_q_dev + static_cast<size_t>(i) * qdim,
              state_->qsa_gate_dev + static_cast<size_t>(i) * qdim,
              reinterpret_cast<uint8_t*>(mv.k_cache), reinterpret_cast<uint8_t*>(mv.v_cache),
              nullptr, nullptr, patched_batch_mtp_pos_[i], 1u, cfg.qsa_num_attention_heads,
              cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
              cfg.rms_norm_eps, mtp_pos3_i, mrope_sec_h, mrope_sec_w);
        } else if (state_->kv_quant_mode() == KvQuantMode::Q8G32) {
          r = xe::seq::qsa_prepare_qkv_q8g32(
              exec_nb, state_->qsa_qg_raw_dev + static_cast<size_t>(i) * 2u * qdim,
              state_->qsa_k_raw_dev + static_cast<size_t>(i) * kvdim,
              state_->qsa_v_raw_dev + static_cast<size_t>(i) * kvdim, mq.q_norm, mq.k_norm,
              state_->qsa_q_dev + static_cast<size_t>(i) * qdim,
              state_->qsa_gate_dev + static_cast<size_t>(i) * qdim,
              reinterpret_cast<uint8_t*>(mv.k_cache), reinterpret_cast<uint8_t*>(mv.v_cache),
              nullptr, nullptr, patched_batch_mtp_pos_[i], 1u, cfg.qsa_num_attention_heads,
              cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
              cfg.rms_norm_eps);
        } else {
          r = xe::seq::qsa_prepare_qkv(
              exec_nb, state_->qsa_qg_raw_dev + static_cast<size_t>(i) * 2u * qdim,
              state_->qsa_k_raw_dev + static_cast<size_t>(i) * kvdim,
              state_->qsa_v_raw_dev + static_cast<size_t>(i) * kvdim, mq.q_norm, mq.k_norm,
              state_->qsa_q_dev + static_cast<size_t>(i) * qdim, state_->qsa_gate_dev + static_cast<size_t>(i) * qdim,
              mv.k_cache, mv.v_cache, nullptr, nullptr, patched_batch_mtp_pos_[i], 1u, cfg.qsa_num_attention_heads,
              cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps);
        }
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 11u, &patched_batch_mtp_pos_[i]);
          if (!r.ok()) return r;
        }
      }
      if (row_mrope) {
        xe::XeMutableU32Patcher mut_mtp_pos{};
        if (cl.is_mutable()) {
          mut_mtp_pos.user = &cl;
          mut_mtp_pos.next_cmd_id = &cmdlist_next_id_cb;
          mut_mtp_pos.register_u32 = &cmdlist_reg_u32_cb;
          mut_mtp_pos.value_ptr = &patched_batch_mtp_pos_[i];
        }
        r = xe::seq::qsa_indexer_update_mrope(
            exec_nb, state_->qsa_idx_q_raw_dev + static_cast<size_t>(i) * idx_nh * idx_hd,
            state_->qsa_idx_k_raw_dev + static_cast<size_t>(i) * idx_hd, mq.idx_q_norm,
            mq.idx_k_norm, state_->qsa_idx_q_dev + static_cast<size_t>(i) * idx_nh * idx_hd,
            mv.idx_k_raw, mv.idx_k_pool, patched_batch_mtp_pos_[i], 1u, idx_nh, idx_hd,
            cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps, mtp_pos3_i,
            pool_pos3_i, mrope_sec_h, mrope_sec_w, cl.is_mutable() ? &mut_mtp_pos : nullptr);
        if (!r.ok()) return r;
      } else {
        auto kres = get_k(kModQsa, "qsa_indexer_q_kraw_kpool_decode_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        uint32_t a = 0;
        r = ze_set_arg(k, a++, state_->qsa_idx_q_raw_dev + static_cast<size_t>(i) * idx_nh * idx_hd); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_idx_k_raw_dev + static_cast<size_t>(i) * idx_hd); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mq.idx_q_norm); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mq.idx_k_norm); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_idx_q_dev + static_cast<size_t>(i) * idx_nh * idx_hd); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mv.idx_k_raw); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mv.idx_k_pool); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_batch_mtp_pos_[i]); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, idx_nh); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.qsa_rotary_dim); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.qsa_rope_theta); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.rms_norm_eps); if (!r.ok()) return r;
        r = mutable_launch(k, idx_nh + 1u, 64u, {{7u, &patched_batch_mtp_pos_[i]}});
        if (!r.ok()) return r;
      }
    }
    r = cl.append_barrier();
    if (!r.ok()) return r;
    if (mtp_i8_enabled_) {
      for (uint32_t i = 0; i < M; ++i) {
        if (!rows[i].update_mtp_kv || rows[i].h_backbone == nullptr) continue;
        const QsaLayerState mv = mtp_qsa_view_at(rows[i].slot_base);
        if (mv.idx_k_pool_i8 == nullptr || mv.idx_k_pool_scale_fp16 == nullptr) continue;
        auto kres = get_k(kModQsa, "qsa_indexer_k_pool_i8_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        const uint32_t* null_pt = nullptr;
        uint32_t a = 0u;
        r = ze_set_arg(k, a++, mv.idx_k_pool); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mv.idx_k_pool_i8); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, mv.idx_k_pool_scale_fp16); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_batch_mtp_pool_[i]); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_batch_mtp_num_pools_[i]); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
        r = mutable_launch(k, 1u, 16u,
                           {{5u, &patched_batch_mtp_pool_[i]},
                            {6u, &patched_batch_mtp_num_pools_[i]}});
        if (!r.ok()) return r;
      }
    }
  }

  r = xe::seq::hc_init(exec_nb, state_->tok_emb_dev, state_->res_hc_dev, M, HC, D);
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  bool prev_fused_next_norm = false;
  const bool use_batched_dn = [&]() noexcept {
    if (M < 2u || M > 4u) return false;
    const char* v = std::getenv("ARCJET_T34_BATCHED_DN");
    if (v == nullptr || v[0] == '\0') return false;
    auto eq_ci = [](const char* a, const char* lit) noexcept {
      while (*a != '\0' && *lit != '\0') {
        const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a + ('a' - 'A')) : *a;
        if (ca != *lit) return false;
        ++a;
        ++lit;
      }
      return *a == '\0' && *lit == '\0';
    };
    if (eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on")) return true;
    if (eq_ci(v, "0") || eq_ci(v, "false") || eq_ci(v, "off")) return false;
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(stderr,
                   "[arcjet] warning: unrecognized ARCJET_T34_BATCHED_DN='%s' "
                   "(expected 1/true/on or 0/false/off); defaulting to disabled\n",
                   v);
    }
    return false;
  }();
  for (uint32_t l = 0; l < L; ++l) {
    const auto& lw = weights_->layers()[l];

    if (use_ple_ && l == cfg.ple_layer_id) {
      r = mark_ts(kBsEngram);
      if (!r.ok()) return r;
      // The rows' Engram embeddings are gathered on the host while layer 0 runs (one queued gather per
      // row, each on its own history); the host signals the event when all of them are written.
      r = cl.append_wait_event(verify_engram_event_);
      if (!r.ok()) return r;
      r = cl.append_memcpy(state_->ple_emb_dev, state_->engram_emb_host(),
                           static_cast<size_t>(M) * ple_dim * sizeof(float));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      const auto& pw = weights_->ple();
      r = linear_op(exec_nb, pw.w_key, state_->ple_emb_dev, state_->ple_key_dev, M);
      if (!r.ok()) return r;
      r = linear_op(exec_nb, pw.w_value, state_->ple_emb_dev, state_->ple_val_dev, M);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      float* normed = state_->ple_scratch_dev;
      float* gate_scalars = state_->ple_scratch_dev + static_cast<size_t>(M) * FLAT;
      {
        auto kres = get_k(kModEngram, "engram_fused_gate_norm_f4_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        float* null_f = nullptr;
        const uint32_t dim4 = D >> 2;
        uint32_t a = 0;
        r = ze_set_arg(k, a++, state_->res_hc_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->ple_key_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->ple_val_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, pw.w_norm_key); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, pw.w_norm_query); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, pw.w_norm_conv); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, normed); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, gate_scalars); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, M); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, HC); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, dim4); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.rms_norm_eps); if (!r.ok()) return r;
        r = ze_launch_1d(exec_nb, k, M * HC, 128u);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
      for (uint32_t i = 0; i < M; ++i) {
        auto kres = get_k(kModEngram, "engram_dilated_conv_add_k4d3_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        float* null_f = nullptr;
        const uint32_t one = 1u;
        uint32_t a = 0;
        r = ze_set_arg(k, a++, state_->res_hc_dev + static_cast<size_t>(i) * FLAT); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->ple_val_dev + static_cast<size_t>(i) * D); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, gate_scalars + static_cast<size_t>(i) * HC); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, normed + static_cast<size_t>(i) * FLAT); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, pw.w_conv); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, row_rec(i, state_->engram_conv_state())); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, patched_batch_ple_conv_pos_[i]); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, HC); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, D); if (!r.ok()) return r;
        r = mutable_launch(k, (FLAT + 63u) / 64u, 64u, {{7u, &patched_batch_ple_conv_pos_[i]}});
        if (!r.ok()) return r;
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = false;
    }

    r = mark_ts(kBsHcAttn);
    if (!r.ok()) return r;
    r = record_hc_mix_small_m(cl, exec_nb, lw.hc_attn, state_->res_hc_dev, M, /*with_inject=*/true,
                              /*skip_norm=*/prev_fused_next_norm);
    if (!r.ok()) return r;
    prev_fused_next_norm = false;

    if (!lw.is_qsa) {
      const auto& dn = lw.deltanet;
      auto& dns = state_->deltanet_states()[l];
      uint32_t qkv_stride = dn_cch;
      const float* z_ptr = state_->dn_qkvz_dev;
      uint32_t z_off = dn_cch;
      uint32_t z_stride = dn_cch + dn_vdim;

      r = mark_ts(kBsDnProj);
      if (!r.ok()) return r;
      if (dn.fused_qkvz) {
        r = linear_op(exec_nb, dn.w_qkvz, state_->mixed_dev, state_->dn_qkvz_dev, M);
        if (!r.ok()) return r;
        qkv_stride = dn_cch + dn_vdim;
      } else {
        r = linear_op(exec_nb, dn.w_qkv, state_->mixed_dev, state_->dn_qkvz_dev, M);
        if (!r.ok()) return r;
        float* z_dst = state_->dn_qkvz_dev + static_cast<size_t>(M) * dn_cch;
        r = linear_op(exec_nb, dn.w_z, state_->mixed_dev, z_dst, M);
        if (!r.ok()) return r;
        qkv_stride = dn_cch;
        z_ptr = z_dst;
        z_off = 0;
        z_stride = dn_vdim;
      }
      if (!dn.fused_ba) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "split ssm_beta/ssm_alpha not wired");
      }
      r = linear_op(exec_nb, dn.w_beta_alpha, state_->mixed_dev, state_->dn_ba_dev, M);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = mark_ts(kBsDnConvNorm);
      if (!r.ok()) return r;
      r = xe::seq::deltanet_prep_gates(exec_nb, state_->dn_ba_dev, dn.dt_bias, dn.ssm_a, state_->dn_gd_dev,
                                       state_->dn_beta_dev, nullptr, M, nvh, 0u, nvh, 2u * nvh);
      if (!r.ok()) return r;
      for (uint32_t i = 0; i < M; ++i) {
        uint32_t* cp = &patched_batch_dn_conv_pos_[static_cast<size_t>(i) * L + l];
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = xe::seq::causal_conv1d_silu(exec_nb, state_->dn_qkvz_dev + static_cast<size_t>(i) * qkv_stride,
                                        qkv_stride, dn.w_conv, nullptr,
                                        state_->dn_conv_silu_dev + static_cast<size_t>(i) * dn_cch,
                                        row_rec(i, dns.conv_state), *cp, 1u, dn_cch, 4u);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 6u, cp);
          if (!r.ok()) return r;
        }
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = xe::seq::deltanet_split_l2_norm(exec_nb, state_->dn_conv_silu_dev, state_->dn_q_dev, state_->dn_k_dev,
                                          state_->dn_v_dev, M, cfg.deltanet_num_k_heads,
                                          cfg.deltanet_head_k_dim, nvh, cfg.deltanet_head_v_dim,
                                          cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = mark_ts(kBsDnRecurrent);
      if (!r.ok()) return r;
      if (state_->deltanet_state_bf16() && dns.ssm_state_bf16 != nullptr) {
        for (uint32_t i = 0; i < M; ++i) {
          r = xe::seq::deltanet_bf16_decode(
              exec_nb, state_->dn_q_dev + static_cast<size_t>(i) * dn_kdim,
              state_->dn_k_dev + static_cast<size_t>(i) * dn_kdim,
              state_->dn_v_dev + static_cast<size_t>(i) * dn_vdim,
              state_->dn_gd_dev + static_cast<size_t>(i) * nvh,
              state_->dn_beta_dev + static_cast<size_t>(i) * nvh,
              row_rec_u16(i, dns.ssm_state_bf16),
              state_->dn_o_dev + static_cast<size_t>(i) * dn_vdim,
              cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim, nvh, cfg.deltanet_head_v_dim);
          if (!r.ok()) return r;
        }
      } else if (use_batched_dn) {
        float* state_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        for (uint32_t i = 0; i < M; ++i) {
          state_ptrs[i] = row_rec(i, dns.ssm_state);
        }
        r = xe::seq::deltanet_recurrent_batched(
            exec_nb, state_->dn_q_dev, state_->dn_k_dev, state_->dn_v_dev, state_->dn_gd_dev,
            state_->dn_beta_dev, state_ptrs, state_->dn_o_dev, M, cfg.deltanet_num_k_heads,
            cfg.deltanet_head_k_dim, nvh, cfg.deltanet_head_v_dim);
        if (!r.ok()) return r;
      } else {
        for (uint32_t i = 0; i < M; ++i) {
          r = xe::seq::deltanet_recurrent(
              exec_nb, state_->dn_q_dev + static_cast<size_t>(i) * dn_kdim,
              state_->dn_k_dev + static_cast<size_t>(i) * dn_kdim, state_->dn_v_dev + static_cast<size_t>(i) * dn_vdim,
              state_->dn_gd_dev + static_cast<size_t>(i) * nvh, state_->dn_beta_dev + static_cast<size_t>(i) * nvh,
              row_rec(i, dns.ssm_state), state_->dn_o_dev + static_cast<size_t>(i) * dn_vdim, 1u,
              cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim, nvh, cfg.deltanet_head_v_dim);
          if (!r.ok()) return r;
        }
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = mark_ts(kBsDnNormGated);
      if (!r.ok()) return r;
      r = xe::seq::deltanet_norm_gated(exec_nb, state_->dn_o_dev, dn.ssm_norm, z_ptr, z_off, z_stride,
                                       state_->dn_onorm_dev, M, nvh, cfg.deltanet_head_v_dim, cfg.rms_norm_eps,
                                       deltanet_sigmoid_gate_);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = mark_ts(kBsDnOutProj);
      if (!r.ok()) return r;
      r = linear_op(exec_nb, dn.w_out, state_->dn_onorm_dev, state_->y_sub_dev, M);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    } else {
      const auto& q = lw.qsa;

      r = mark_ts(kBsQsaProj);
      if (!r.ok()) return r;
      r = linear_op(exec_nb, q.wq, state_->mixed_dev, state_->qsa_qg_raw_dev, M);
      if (!r.ok()) return r;
      r = linear_op(exec_nb, q.wk, state_->mixed_dev, state_->qsa_k_raw_dev, M);
      if (!r.ok()) return r;
      r = linear_op(exec_nb, q.wv, state_->mixed_dev, state_->qsa_v_raw_dev, M);
      if (!r.ok()) return r;
      r = linear_op(exec_nb, q.idx_q_proj, state_->mixed_dev, state_->qsa_idx_q_raw_dev, M);
      if (!r.ok()) return r;
      r = linear_op(exec_nb, q.idx_k_proj, state_->mixed_dev, state_->qsa_idx_k_raw_dev, M);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = mark_ts(kBsQsaSeq);
      if (!r.ok()) return r;
      // Per row: Q norm + RoPE + K/V append into the row's slot, and the fused T=1 indexer kernel
      // (indexer Q, raw-K append, pooled-K update when the row completes a pool). Independent writes.
      for (uint32_t i = 0; i < M; ++i) {
        const QsaLayerState v = state_->qsa_view_at(l, rows[i].slot_base);
        const bool row_mrope = (row_vis_ord[i] >= 0);
        const uint32_t* pos3_i = row_mrope ? (state_->batch_vision_pos3() + 3u * i) : nullptr;
        const uint32_t* pool_pos3_i =
            row_mrope ? state_->batch_vision_pool_pos3(static_cast<uint32_t>(row_vis_ord[i]))
                      : nullptr;
        {
          uint64_t cmd_id = 0;
          if (cl.is_mutable()) {
            auto cid = cl.next_mutable_command_id();
            if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
            cmd_id = cid.value();
          }
          if (row_mrope) {
            r = xe::seq::qsa_prepare_qkv_q8g32_mrope(
                exec_nb, state_->qsa_qg_raw_dev + static_cast<size_t>(i) * 2u * qdim,
                state_->qsa_k_raw_dev + static_cast<size_t>(i) * kvdim,
                state_->qsa_v_raw_dev + static_cast<size_t>(i) * kvdim, q.q_norm, q.k_norm,
                state_->qsa_q_dev + static_cast<size_t>(i) * qdim,
                state_->qsa_gate_dev + static_cast<size_t>(i) * qdim,
                reinterpret_cast<uint8_t*>(v.k_cache), reinterpret_cast<uint8_t*>(v.v_cache),
                nullptr, nullptr, patched_batch_pos_[i], 1u, cfg.qsa_num_attention_heads,
                cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
                cfg.rms_norm_eps, pos3_i, mrope_sec_h, mrope_sec_w);
          } else if (state_->kv_quant_mode() == KvQuantMode::Q8G32) {
            r = xe::seq::qsa_prepare_qkv_q8g32(
                exec_nb, state_->qsa_qg_raw_dev + static_cast<size_t>(i) * 2u * qdim,
                state_->qsa_k_raw_dev + static_cast<size_t>(i) * kvdim,
                state_->qsa_v_raw_dev + static_cast<size_t>(i) * kvdim, q.q_norm, q.k_norm,
                state_->qsa_q_dev + static_cast<size_t>(i) * qdim,
                state_->qsa_gate_dev + static_cast<size_t>(i) * qdim,
                reinterpret_cast<uint8_t*>(v.k_cache), reinterpret_cast<uint8_t*>(v.v_cache),
                nullptr, nullptr, patched_batch_pos_[i], 1u, cfg.qsa_num_attention_heads,
                cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
                cfg.rms_norm_eps);
          } else {
            r = xe::seq::qsa_prepare_qkv(
                exec_nb, state_->qsa_qg_raw_dev + static_cast<size_t>(i) * 2u * qdim,
                state_->qsa_k_raw_dev + static_cast<size_t>(i) * kvdim,
                state_->qsa_v_raw_dev + static_cast<size_t>(i) * kvdim, q.q_norm, q.k_norm,
                state_->qsa_q_dev + static_cast<size_t>(i) * qdim, state_->qsa_gate_dev + static_cast<size_t>(i) * qdim,
                v.k_cache, v.v_cache, nullptr, nullptr, patched_batch_pos_[i], 1u, cfg.qsa_num_attention_heads,
                cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps);
          }
          if (!r.ok()) return r;
          if (cl.is_mutable()) {
            r = cl.register_mutable_u32_arg(cmd_id, 11u, &patched_batch_pos_[i]);
            if (!r.ok()) return r;
          }
        }
        if (row_mrope) {
          xe::XeMutableU32Patcher mut_pos{};
          if (cl.is_mutable()) {
            mut_pos.user = &cl;
            mut_pos.next_cmd_id = &cmdlist_next_id_cb;
            mut_pos.register_u32 = &cmdlist_reg_u32_cb;
            mut_pos.value_ptr = &patched_batch_pos_[i];
          }
          r = xe::seq::qsa_indexer_update_mrope(
              exec_nb, state_->qsa_idx_q_raw_dev + static_cast<size_t>(i) * idx_nh * idx_hd,
              state_->qsa_idx_k_raw_dev + static_cast<size_t>(i) * idx_hd, q.idx_q_norm,
              q.idx_k_norm, state_->qsa_idx_q_dev + static_cast<size_t>(i) * idx_nh * idx_hd,
              v.idx_k_raw, v.idx_k_pool, patched_batch_pos_[i], 1u, idx_nh, idx_hd,
              cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps, pos3_i, pool_pos3_i,
              mrope_sec_h, mrope_sec_w, cl.is_mutable() ? &mut_pos : nullptr);
          if (!r.ok()) return r;
        } else {
          auto kres = get_k(kModQsa, "qsa_indexer_q_kraw_kpool_decode_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->qsa_idx_q_raw_dev + static_cast<size_t>(i) * idx_nh * idx_hd); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_idx_k_raw_dev + static_cast<size_t>(i) * idx_hd); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, q.idx_q_norm); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, q.idx_k_norm); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_idx_q_dev + static_cast<size_t>(i) * idx_nh * idx_hd); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, v.idx_k_raw); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, v.idx_k_pool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_batch_pos_[i]); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_nh); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_rotary_dim); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_rope_theta); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.rms_norm_eps); if (!r.ok()) return r;
          r = mutable_launch(k, idx_nh + 1u, 64u, {{7u, &patched_batch_pos_[i]}});
          if (!r.ok()) return r;
        }
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;

      // v1.9: Mirror newly completed indexer pools into each row's INT8 indexer pool buffer.
      if (plan.use_i8_qsa) {
        bool any_i8_update = false;
        for (uint32_t i = 0; i < M; ++i) {
          const QsaLayerState v = state_->qsa_view_at(l, rows[i].slot_base);
          if (v.idx_k_pool_i8 == nullptr || v.idx_k_pool_scale_fp16 == nullptr) continue;
          auto kres = get_k(kModQsa, "qsa_indexer_k_pool_i8_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          const uint32_t* null_pt = nullptr;
          uint32_t a = 0u;
          r = ze_set_arg(k, a++, v.idx_k_pool); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, v.idx_k_pool_i8); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, v.idx_k_pool_scale_fp16); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_batch_qsa_pool_[i]); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_batch_qsa_num_pools_[i]); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
          r = mutable_launch(k, 1u, 16u,
                             {{5u, &patched_batch_qsa_pool_[i]},
                              {6u, &patched_batch_qsa_num_pools_[i]}});
          if (!r.ok()) return r;
          any_i8_update = true;
        }
        if (any_i8_update) {
          r = cl.append_barrier();
          if (!r.ok()) return r;
        }
      }

      // Indexer top-k (only rows past the indexer budget): INT8 or FP16 scores, then compact
      // top-512 block list or visible mask selection into disjoint per-row slices.
      bool any_mask = false;
      for (uint32_t i = 0; i < M; ++i) any_mask = any_mask || (row_mask[i] != 0u);
      if (any_mask) {
        for (uint32_t i = 0; i < M; ++i) {
          if (row_mask[i] == 0u) continue;
          const QsaLayerState v = state_->qsa_view_at(l, rows[i].slot_base);
          const uint32_t one = 1u;
          if (plan.use_i8_qsa && v.idx_k_pool_i8 != nullptr &&
              v.idx_k_pool_scale_fp16 != nullptr) {
            auto kres = get_k(kModQsa, "qsa_indexer_scores_i8_verify_kernel");
            if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
            ze_kernel_handle_t k = kres.value();
            const uint32_t* null_pt = nullptr;
            uint32_t a = 0;
            r = ze_set_arg(k, a++, state_->qsa_idx_q_dev + static_cast<size_t>(i) * idx_nh * idx_hd); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, v.idx_k_pool_i8); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, v.idx_k_pool_scale_fp16); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, state_->qsa_idx_scores_dev + static_cast<size_t>(i) * pool_stride_rows); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, patched_batch_pos_[i]); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, idx_nh); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, cfg.indexer_budget); if (!r.ok()) return r;
            r = mutable_launch(k, score_wgs_row, 64u, {{6u, &patched_batch_pos_[i]}});
            if (!r.ok()) return r;
          } else {
            auto kres = get_k(kModQsa, "qsa_indexer_scores_kernel");
            if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
            ze_kernel_handle_t k = kres.value();
            uint32_t a = 0;
            r = ze_set_arg(k, a++, state_->qsa_idx_q_dev + static_cast<size_t>(i) * idx_nh * idx_hd); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, v.idx_k_pool); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, state_->qsa_idx_scores_dev + static_cast<size_t>(i) * pool_stride_rows); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, patched_batch_pos_[i]); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, idx_nh); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, cfg.indexer_budget); if (!r.ok()) return r;
            r = mutable_launch(k, score_wgs_row, 64u, {{3u, &patched_batch_pos_[i]}});
            if (!r.ok()) return r;
          }
        }
        r = cl.append_barrier();
        if (!r.ok()) return r;
        for (uint32_t i = 0; i < M; ++i) {
          if (row_mask[i] == 0u) continue;
          const uint32_t one = 1u;
          if (plan.use_compact_qsa) {
            auto kres = get_k(kModQsa, "qsa_indexer_select_compact_from_scores_kernel");
            if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
            ze_kernel_handle_t k = kres.value();
            uint32_t a = 0;
            r = ze_set_arg(k, a++, state_->qsa_idx_scores_dev + static_cast<size_t>(i) * pool_stride_rows); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, state_->qsa_selected_blocks_dev + static_cast<size_t>(i) * max_top_blocks); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, state_->qsa_selected_counts_dev + i); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, patched_batch_pos_[i]); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, cfg.indexer_budget); if (!r.ok()) return r;
            r = mutable_launch(k, 1u, 256u, {{3u, &patched_batch_pos_[i]}});
            if (!r.ok()) return r;
          } else {
            auto kres = get_k(kModQsa, "qsa_indexer_select_from_scores_kernel");
            if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
            ze_kernel_handle_t k = kres.value();
            uint32_t a = 0;
            r = ze_set_arg(k, a++, state_->qsa_idx_scores_dev + static_cast<size_t>(i) * pool_stride_rows); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, state_->qsa_visible_mask_dev + static_cast<size_t>(i) * mask_stride_rows); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, patched_batch_pos_[i]); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
            r = ze_set_arg(k, a++, cfg.indexer_budget); if (!r.ok()) return r;
            r = mutable_launch(k, 1u, 256u, {{2u, &patched_batch_pos_[i]}});
            if (!r.ok()) return r;
          }
        }
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }

      // Flash attention per row over its own slot (compact top-512 gather for masked rows when
      // Q8G32 compact QSA is active; unmasked Split-S otherwise), followed by one M-row reduce.
      for (uint32_t i = 0; i < M; ++i) {
        const QsaLayerState v = state_->qsa_view_at(l, rows[i].slot_base);
        const uint32_t one = 1u;
        float* acc_i = split_acc + static_cast<size_t>(i) * cfg.qsa_num_attention_heads * splits * 256u;
        float* ml_i = split_ml + static_cast<size_t>(i) * cfg.qsa_num_attention_heads * splits * 2u;
        if (plan.use_compact_qsa && row_mask[i] != 0u) {
          auto kres = get_k(kModQsa, "qsa_flash_compact_gqa8_split_q8g32_kernel");
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          const uint32_t* null_pt = nullptr;
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->qsa_q_dev + static_cast<size_t>(i) * qdim); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, reinterpret_cast<const uint8_t*>(v.k_cache)); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, reinterpret_cast<const uint8_t*>(v.v_cache)); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_selected_blocks_dev + static_cast<size_t>(i) * max_top_blocks); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_selected_counts_dev + i); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, acc_i); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, ml_i); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_batch_pos_[i]); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_num_attention_heads); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_num_kv_heads); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, max_top_blocks); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, splits); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
          r = mutable_launch(k, split_wgs_row, 128u, {{9u, &patched_batch_pos_[i]}});
          if (!r.ok()) return r;
        } else {
          const char* split_kname =
              (state_->kv_quant_mode() == KvQuantMode::Q8G32)
                  ? (xe::seq::qsa_q8g32_split_fast_enabled()
                         ? "qsa_flash_decode_gqa8_split_q8g32_kernel"
                         : "qsa_flash_decode_gqa8_split_q8g32_legacy_kernel")
                  : "qsa_flash_decode_gqa8_split_kernel";
          auto kres = get_k(kModQsa, split_kname);
          if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
          ze_kernel_handle_t k = kres.value();
          const uint32_t use_mask_u32 = row_mask[i] ? 1u : 0u;
          uint32_t a = 0;
          r = ze_set_arg(k, a++, state_->qsa_q_dev + static_cast<size_t>(i) * qdim); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, v.k_cache); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, v.v_cache); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, state_->qsa_visible_mask_dev + static_cast<size_t>(i) * mask_stride_rows); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, acc_i); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, ml_i); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, patched_batch_pos_[i]); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, one); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_num_attention_heads); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, cfg.qsa_num_kv_heads); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, splits); if (!r.ok()) return r;
          r = ze_set_arg(k, a++, use_mask_u32); if (!r.ok()) return r;
          r = mutable_launch(k, split_wgs_row, 128u, {{6u, &patched_batch_pos_[i]}});
          if (!r.ok()) return r;
        }
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;
      {
        auto kres = get_k(kModQsa, "qsa_flash_decode_gqa8_reduce_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        float* null_f = nullptr;
        uint32_t a = 0;
        r = ze_set_arg(k, a++, split_acc); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, split_ml); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_gate_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->qsa_attn_gated_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, M); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.qsa_num_attention_heads); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, splits); if (!r.ok()) return r;
        r = ze_launch_1d(exec_nb, k, M * cfg.qsa_num_attention_heads * 2u, 64u);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }

      r = mark_ts(kBsQsaOutProj);
      if (!r.ok()) return r;
      r = linear_op(exec_nb, q.wo, state_->qsa_attn_gated_dev, state_->y_sub_dev, M);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }

    // Post-attention HC combine + pre-FFN HC mix (as the verify graph)
    r = mark_ts(kBsHcFfn);
    if (!r.ok()) return r;
    r = launch_hc_combine_rms_norm_f4(exec_nb, modules_, state_->res_hc_dev, state_->y_sub_dev, state_->inject_dev,
                                      lw.hc_ffn.w_norm, state_->x_norm_dev, M, HC, D, cfg.rms_norm_eps);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = record_hc_mix_small_m(cl, exec_nb, lw.hc_ffn, state_->res_hc_dev, M, /*with_inject=*/true,
                              /*skip_norm=*/true);
    if (!r.ok()) return r;

    const auto& moe = lw.moe;
    r = mark_ts(kBsMoeRouter);
    if (!r.ok()) return r;
    r = linear_op(exec_nb, moe.w_router, state_->mixed_dev, state_->moe_router_logits_dev, M,
                  /*use_xmx_wide=*/false, /*is_router=*/true);
    if (!r.ok()) return r;
    r = mark_ts(kBsMoeShared);
    if (!r.ok()) return r;
    r = linear_op(exec_nb, moe.w_sh_gate, state_->mixed_dev, state_->moe_gate_dev, M);
    if (!r.ok()) return r;
    r = linear_op(exec_nb, moe.w_sh_up, state_->mixed_dev, state_->moe_up_dev, M);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;

    r = mark_ts(kBsMoeRouter);
    if (!r.ok()) return r;
    r = xe::seq::moe_router_topk_softmax(exec_nb, state_->moe_router_logits_dev, state_->moe_expert_ids_dev,
                                         state_->moe_expert_weights_dev, M, cfg.num_experts, topk,
                                         router_tail_cfg_);
    if (!r.ok()) return r;
    r = xe::seq::swiglu_mul(exec_nb, state_->moe_gate_dev, state_->moe_up_dev, state_->moe_gate_dev,
                            M * cfg.shared_expert_intermediate_size);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    if (expert_dbg_dev != nullptr) {
      r = cl.append_memcpy(expert_dbg_dev + static_cast<size_t>(l) * M * topk, state_->moe_expert_ids_dev,
                           static_cast<size_t>(M) * topk * sizeof(uint32_t));
      if (!r.ok()) return r;
    }

    r = mark_ts(kBsMoeEu);
    if (!r.ok()) return r;
    // IMPORTANT: `record_batched_graph` runs M independent live user conversations (NOT speculative
    // draft tokens), so `max_unique_experts` MUST stay `0u` (exact routing for all M conversations).
    if (plan.use_dual_tier_moe) {
      r = xe::mtp::moe_swiglu_expert_union_dual_tier(
          exec_nb, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down, state_->moe_expert_ids_dev,
          state_->moe_expert_weights_dev, M, topk, cfg.num_experts, state_->mixed_dev, eu_scratch_,
          state_->y_sub_dev, 0u);
    } else {
      r = xe::mtp::moe_swiglu_expert_union(
          exec_nb, moe.w_exp_gate, moe.w_exp_up, moe.w_exp_down, state_->moe_expert_ids_dev,
          state_->moe_expert_weights_dev, M, topk, cfg.num_experts, state_->mixed_dev, eu_scratch_,
          state_->y_sub_dev, 0u);
    }
    if (!r.ok()) return r;

    r = mark_ts(kBsMoeShared);
    if (!r.ok()) return r;
    r = linear_op(exec_nb, moe.w_sh_down, state_->moe_gate_dev, state_->moe_out_dev, M);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = xe::seq::shared_expert_gate_add(exec_nb, state_->mixed_dev, moe.w_sh_gate_scalar, state_->moe_out_dev,
                                        state_->y_sub_dev, M, D);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;

    r = mark_ts(kBsHcCombine);
    if (!r.ok()) return r;
    const bool fuse_post_ffn_norm = !(use_ple_ && (l + 1u) == cfg.ple_layer_id);
    if (fuse_post_ffn_norm) {
      const float* next_w_norm =
          (l + 1u < L) ? weights_->layers()[l + 1u].hc_attn.w_norm : weights_->hc_head().w_norm;
      r = launch_hc_combine_rms_norm_f4(exec_nb, modules_, state_->res_hc_dev, state_->y_sub_dev,
                                        state_->inject_dev, next_w_norm, state_->x_norm_dev, M, HC, D,
                                        cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = true;
    } else {
      r = xe::seq::hc_combine(exec_nb, state_->res_hc_dev, state_->y_sub_dev, state_->inject_dev, M, HC, D);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = false;
    }
  }

  // Save each row's h_backbone[pos] back to its parked h_backbone buffer so the next step
  // (batched or solo MTP) has the exact backbone hidden state.
  bool any_hb_save = false;
  for (uint32_t i = 0; i < M; ++i) {
    if (rows[i].h_backbone != nullptr) {
      r = cl.append_memcpy(rows[i].h_backbone, state_->res_hc_dev + static_cast<size_t>(i) * FLAT,
                           static_cast<size_t>(FLAT) * sizeof(float));
      if (!r.ok()) return r;
      any_hb_save = true;
    }
  }
  if (any_hb_save) {
    r = cl.append_barrier();
    if (!r.ok()) return r;
  }

  r = mark_ts(kBsHcHead);
  if (!r.ok()) return r;
  r = record_hc_mix_small_m(cl, exec_nb, weights_->hc_head(), state_->res_hc_dev, M, /*with_inject=*/false,
                            /*skip_norm=*/prev_fused_next_norm);
  if (!r.ok()) return r;

  r = mark_ts(kBsLmHead);
  if (!r.ok()) return r;
  bool skip_gpu_argmax = false;
  if (plan.head_mode == BatchedHeadMode::kCpuTwoLevelGreedy ||
      plan.head_mode == BatchedHeadMode::kCpuTwoLevelSampled) {
    r = cl.append_memcpy(verify_mixed_host_, state_->mixed_dev,
                         static_cast<size_t>(M) * D * sizeof(float));
    if (!r.ok()) return r;
    r = mark_ts(kBsCount);
    if (!r.ok()) return r;
    return cl.close();
  } else if (plan.head_mode == BatchedHeadMode::kGpuTwoLevelGreedy ||
             plan.head_mode == BatchedHeadMode::kGpuTwoLevelSampled) {
    const bool is_greedy_tl = (plan.head_mode == BatchedHeadMode::kGpuTwoLevelGreedy);
    const uint32_t k1 = std::min<uint32_t>(V, xe::gemv::kTwoLevelDefaultK1);
    const uint32_t k2 = std::min<uint32_t>(V, plan.head_k2);
    xe::gemv::TwoLevelHeadGpuOutput tl_out{};
    tl_out.argmax_ids_dev = verify_argmax_dev_;
    tl_out.cand_ids_dev = two_level_cand_ids_dev_;
    tl_out.cand_logits_dev = two_level_cand_logits_dev_;
    if (!is_greedy_tl) {
      tl_out.scatter_logits_dev = verify_logits_dev_;
      tl_out.scatter_vocab_stride = V;
    }
    r = xe::gemv::two_level_head_gpu_screen_and_refine(
        exec_nb, weights_->two_level_lm_head_gpu(), state_->mixed_dev, M, k1, k2,
        two_level_scratch_, tl_out, /*forced_row_ids_dev=*/nullptr);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    skip_gpu_argmax = true;
  } else {
    r = linear_op(exec_nb, weights_->lm_head(), state_->mixed_dev, verify_logits_dev_, M);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  }

  r = mark_ts(kBsArgmax);
  if (!r.ok()) return r;
  if (!skip_gpu_argmax) {
    for (uint32_t t = 0u; t < M; ++t) {
      r = xe::gemv::token_select_argmax(exec_nb, verify_logits_dev_ + static_cast<size_t>(t) * V, V,
                                        select_scratch_);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = cl.append_memcpy(verify_argmax_dev_ + t, &select_scratch_.greedy_out_dev->token_id, sizeof(uint32_t));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }
  }
  r = cl.append_memcpy(verify_argmax_host_, verify_argmax_dev_, static_cast<size_t>(M) * sizeof(uint32_t));
  if (!r.ok()) return r;
  r = mark_ts(kBsCount);
  if (!r.ok()) return r;
  return cl.close();
#endif
}

Result<void> Qwen4MtpRunner::run_batched_decode(const BatchedRow* rows,
                                                uint32_t M,
                                                uint32_t* argmax_out,
                                                BatchedProfile* prof,
                                                bool need_logits,
                                                bool allow_screened_logits) {
#ifndef ARCJET_ENABLE_GPU
  (void)rows; (void)M; (void)argmax_out; (void)prof; (void)need_logits; (void)allow_screened_logits;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!ready_ || state_ == nullptr || weights_ == nullptr) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "batched decode: MTP runner not ready");
  }
  if (rows == nullptr || argmax_out == nullptr || M == 0u || M > kMaxBatchRows ||
      M > verify_rows_cap_ || M > state_->max_chunk() ||
      (use_ple_ && M > state_->engram_host_rows())) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "batched decode: M out of range");
  }
  const auto& cfg = weights_->config();
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t V = cfg.vocab_size;
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t idx_nh = weights_->indexer_n_heads();
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t ple_dim = weights_->ple_embed_dim();
  for (uint32_t i = 0; i < M; ++i) {
    if (rows[i].recurrent == nullptr || rows[i].dn_conv_pos == nullptr || rows[i].history == nullptr ||
        rows[i].pos + 1u > state_->max_context_rows() ||
        static_cast<uint64_t>(rows[i].slot_base) + rows[i].pos + 1u > state_->arena_rows() ||
        (rows[i].update_mtp_kv &&
         (rows[i].mtp_pos + 1u > state_->max_context_rows() ||
          static_cast<uint64_t>(rows[i].slot_base) + rows[i].mtp_pos + 1u > state_->arena_rows())) ||
        (rows[i].slot_base % 64u) != 0u) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "batched decode: bad row");
    }
    for (uint32_t j = 0; j < i; ++j) {
      if (rows[j].recurrent == rows[i].recurrent || rows[j].slot_base == rows[i].slot_base) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "batched decode: two rows share a sequence");
      }
    }
  }
  if (patched_batch_dn_conv_pos_.size() < static_cast<size_t>(kMaxBatchRows) * L) {
    patched_batch_dn_conv_pos_.assign(static_cast<size_t>(kMaxBatchRows) * L, 0u);
  }

  // Resolve active fast-path plan (`2LVL`, INT8 QSA indexer, compact top-512 QSA, dual-tier MoE).
  last_batched_m_ = 0u;
  const xe::gemv::TwoLevelHeadBackend tl_backend = xe::gemv::resolve_two_level_backend(
      weights_->two_level_lm_head_backend(),
      weights_->has_two_level_lm_head_cpu() && verify_mixed_host_ != nullptr,
      weights_->has_two_level_lm_head_gpu() && two_level_scratch_.device_buf != nullptr &&
          two_level_cand_ids_dev_ != nullptr && two_level_cand_logits_dev_ != nullptr);
  const bool has_i8_qsa = batched_qsa_i8_active(state_->qsa_indexer_i8_enabled(),
                                                qsa_i8_verify_enabled_, idx_nh, idx_hd, kpool);
  const bool has_compact_qsa =
      state_->qsa_compact_scratch() && state_->kv_quant_mode() == KvQuantMode::Q8G32 &&
      cfg.qsa_head_dim == 256u && kpool == 4u && cfg.indexer_budget >= kpool &&
      cfg.qsa_num_attention_heads > 0u && cfg.qsa_num_kv_heads > 0u &&
      (cfg.qsa_num_attention_heads % cfg.qsa_num_kv_heads) == 0u &&
      state_->qsa_selected_blocks_dev != nullptr && state_->qsa_selected_counts_dev != nullptr &&
      qsa_compact_split_enabled_;
  const BatchedDispatchPlan plan = plan_batched_dispatch(
      M, need_logits, allow_screened_logits, prof != nullptr && prof->want_logits, tl_backend,
      has_i8_qsa, has_compact_qsa, xe::mtp::moe_dual_tier_enabled());

  std::array<uint8_t, kMaxBatchRows> orig_mask{};
  for (uint32_t i = 0; i < M; ++i) {
    orig_mask[i] = (((rows[i].pos + 1u) / kpool) > (cfg.indexer_budget / kpool)) ? 1u : 0u;
  }

  const bool want_ts = prof != nullptr && prof->stages;
  const bool want_ex = prof != nullptr && prof->experts;
  BatchedGraphSlotLookup lru_res{};
  v19::CanonicalBatchMap canon_map{};
  if (want_ts || want_ex) {
    // Diagnostic profiling does not pollute the 8-way LRU cache, while still canonicalizing order.
    std::array<v19::BatchedRowKeyInput, kMaxBatchRows> key_in{};
    for (uint32_t i = 0u; i < M; ++i) {
      key_in[i].slot_base = rows[i].slot_base;
      key_in[i].rec = rows[i].recurrent;
      key_in[i].rec_gen = rows[i].rec_gen;
      key_in[i].h_backbone = rows[i].h_backbone;
      key_in[i].mask = orig_mask[i];
      key_in[i].mtp_kv = (rows[i].update_mtp_kv && rows[i].h_backbone != nullptr) ? 1u : 0u;
      key_in[i].mrope = (rows[i].rope != nullptr && rows[i].rope->active()) ? 1u : 0u;
    }
    canon_map = v19::canonicalize_batch_rows(key_in.data(), M, plan.dispatch_flags, plan.head_k2);
    if (!canon_map.valid) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "batched decode: canonicalization failed");
    }
  } else {
    lru_res = prepare_batched_graph_slot(rows, M, orig_mask.data(), plan);
    if (!lru_res.valid) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "batched decode: LRU lookup failed");
    }
    canon_map = lru_res.canon_map;
  }

  // RAII guard: if ANY early return occurs before `record_batched_graph` succeeds (e.g. Engram
  // prefetch failure, `cl.init` failure, or partial record failure), destroy the slot CL and mark
  // the LRU entry invalid so no half-recorded CL or unrecorded valid entry can survive!
  struct BatchedSlotRecordGuard {
    Qwen4MtpRunner* self = nullptr;
    uint32_t entry_idx = 0u;
    bool armed = false;
    ~BatchedSlotRecordGuard() {
      if (armed && self != nullptr) {
        self->abandon_batched_graph_slot(entry_idx);
      }
    }
  } slot_guard{
      this, lru_res.entry_idx,
      !want_ts && !want_ex &&
          (!lru_res.hit || !batched_graph_lru_[lru_res.entry_idx].recorded ||
           !batched_graph_lru_[lru_res.entry_idx].cl.is_mutable())};

  std::array<BatchedRow, kMaxBatchRows> canon_rows{};
  uint32_t batch_vis_count = 0u;
  for (uint32_t c = 0u; c < M; ++c) {
    const uint32_t orig = canon_map.canon_to_orig[c];
    canon_rows[c] = rows[orig];
    if (canon_rows[c].rope != nullptr && canon_rows[c].rope->active()) {
      ++batch_vis_count;
    }
    patched_batch_pos_[c] = canon_rows[c].pos;
    patched_batch_qsa_pool_[c] = canon_rows[c].pos / kpool;
    patched_batch_qsa_num_pools_[c] =
        ((canon_rows[c].pos + 1u) / kpool) - patched_batch_qsa_pool_[c];
    patched_batch_mtp_pos_[c] = canon_rows[c].mtp_pos;
    patched_batch_mtp_pool_[c] = canon_rows[c].mtp_pos / kpool;
    patched_batch_mtp_num_pools_[c] =
        ((canon_rows[c].mtp_pos + 1u) / kpool) - patched_batch_mtp_pool_[c];
    patched_batch_ple_conv_pos_[c] = canon_rows[c].engram_conv_pos;
    for (uint32_t l = 0; l < L; ++l) {
      patched_batch_dn_conv_pos_[static_cast<size_t>(c) * L + l] = canon_rows[c].dn_conv_pos[l];
    }
    state_->token_ids_host()[c] = canon_rows[c].token;
  }
  if (batch_vis_count > 0u) {
    if (state_->kv_quant_mode() != KvQuantMode::Q8G32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "batched decode: 3-axis M-RoPE requires Q8G32 KV");
    }
    auto eb = state_->ensure_batch_vision_rope_buffers(
        batch_vis_count, kMaxBatchRows * 2u, state_->max_context_rows() / kpool + 2u);
    if (!eb.ok()) return eb;
    uint32_t vis_ord = 0u;
    for (uint32_t c = 0u; c < M; ++c) {
      if (canon_rows[c].rope == nullptr || !canon_rows[c].rope->active()) continue;
      uint32_t* pool_buf = state_->batch_vision_pool_pos3(vis_ord++);
      vision::fill_rope_pos3(*canon_rows[c].rope, canon_rows[c].pos, 1u,
                             state_->batch_vision_pos3() + 3u * c);
      vision::write_pool_pos3(*canon_rows[c].rope, canon_rows[c].pos / kpool,
                              (canon_rows[c].pos + 1u) / kpool, kpool, pool_buf);
      if (canon_rows[c].update_mtp_kv && canon_rows[c].h_backbone != nullptr) {
        vision::fill_rope_pos3(*canon_rows[c].rope, canon_rows[c].mtp_pos, 1u,
                               state_->batch_vision_pos3() + 3u * (kMaxBatchRows + c));
        vision::write_pool_pos3(*canon_rows[c].rope, canon_rows[c].mtp_pos / kpool,
                                (canon_rows[c].mtp_pos + 1u) / kpool, kpool, pool_buf);
      }
    }
  }

  // Engram: one gather per canonical row, queued on the prefetcher's worker before launch.
  bool engram_in_flight = false;
  struct EngramGuard {
    runtime::EngramPrefetcher* eng = nullptr;
    bool* active = nullptr;
    ~EngramGuard() {
      if (active && *active && eng) (void)eng->wait_ready();
    }
  } engram_guard{engram_, &engram_in_flight};
  if (use_ple_) {
    auto er = verify_engram_event_.reset_from_host();
    if (!er.ok()) return er;
    for (uint32_t c = 0; c < M; ++c) {
      er = engram_->prefetch_async(canon_rows[c].history, canon_rows[c].pos, 1u,
                                   state_->engram_emb_host() + static_cast<size_t>(c) * ple_dim);
      if (!er.ok()) return er;
      engram_in_flight = true;
    }
  }

  runtime::PreRecordedCmdList* active = nullptr;
  runtime::PreRecordedCmdList prof_cl;
  runtime::GpuTimestampProfiler ts;
  std::vector<uint32_t> ts_slots;
  std::vector<uint8_t> ts_tags;
  uint32_t* ex_dev = nullptr;
  uint32_t* ex_host = nullptr;
  struct Free {
    runtime::ZeArenaAllocator* a;
    uint32_t** dev;
    uint32_t** host;
    ~Free() {
      if (*dev) a->free_device_arena(*dev);
      if (*host) a->free_host_handoff(*host);
    }
  } freer{allocator_, &ex_dev, &ex_host};
  double rec_us = 0.0;
  const auto tr0 = std::chrono::steady_clock::now();
  if (want_ts || want_ex) {
    const size_t ex_bytes = static_cast<size_t>(L) * M * cfg.num_experts_per_tok * sizeof(uint32_t);
    if (want_ex) {
      auto a = allocator_->alloc_device_arena(std::max<uint64_t>(ex_bytes, 4096u));
      if (!a.ok()) return Result<void>::Err(a.error(), a.message());
      ex_dev = static_cast<uint32_t*>(a.value());
      auto h = allocator_->alloc_host_handoff(std::max<uint64_t>(ex_bytes, 4096u));
      if (!h.ok()) return Result<void>::Err(h.error(), h.message());
      ex_host = static_cast<uint32_t*>(h.value());
    }
    if (want_ts) {
      auto pr = ts.init(ctx_, allocator_, 2048u);
      if (!pr.ok()) return pr;
      ts_slots.reserve(2048u);
      ts_tags.reserve(2048u);
    }
    auto r = prof_cl.init(ctx_, /*request_mutable=*/false);
    if (!r.ok()) return r;
    r = record_batched_graph(prof_cl, canon_rows.data(), M, canon_map.key.mask.data(), plan,
                             want_ts ? &ts : nullptr, &ts_slots, &ts_tags, ex_dev);
    if (!r.ok()) return r;
    active = &prof_cl;
  } else {
    CachedGraph& slot = batched_graph_lru_[lru_res.entry_idx];
    if (!slot.cl.is_initialized()) {
      auto r = slot.cl.init(ctx_, /*request_mutable=*/mutable_supported_);
      if (!r.ok()) return r;
    }
    if (!lru_res.hit || !slot.recorded || !slot.cl.is_mutable()) {
      slot.recorded = false;
      auto r = record_batched_graph(slot.cl, canon_rows.data(), M, canon_map.key.mask.data(), plan,
                                    nullptr, nullptr, nullptr, nullptr);
      if (!r.ok()) return r;
      slot.recorded = true;
      slot_guard.armed = false;
      ++batched_records_;
    } else {
      auto r = slot.cl.commit_mutable_updates();
      if (!r.ok()) {
        abandon_batched_graph_slot(lru_res.entry_idx);
        return r;
      }
    }
    active = &slot.cl;
  }
  rec_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tr0).count();

  auto r = active->execute_async();
  if (!r.ok()) return r;
  double gather_us = 0.0;
  if (use_ple_) {
    const auto tg0 = std::chrono::steady_clock::now();
    r = engram_->wait_ready();  // jobs complete in order: the last one done = all rows written
    engram_in_flight = false;
    gather_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tg0).count();
    if (!r.ok()) {
      (void)verify_engram_event_.signal_from_host();
      (void)active->wait_complete();
      return r;
    }
    r = verify_engram_event_.signal_from_host();
    if (!r.ok()) {
      (void)active->wait_complete();
      return r;
    }
  }
  r = active->wait_complete();
  if (!r.ok()) return r;

  if ((plan.head_mode == BatchedHeadMode::kCpuTwoLevelGreedy ||
       plan.head_mode == BatchedHeadMode::kCpuTwoLevelSampled) &&
      weights_->two_level_lm_head() != nullptr) {
    const bool is_greedy_cpu = (plan.head_mode == BatchedHeadMode::kCpuTwoLevelGreedy);
    r = score_verify_rows_two_level_cpu(
        *weights_->two_level_lm_head(), verify_mixed_host_, M, is_greedy_cpu,
        /*forced_row_ids=*/nullptr, verify_argmax_host_,
        is_greedy_cpu ? nullptr : verify_topk_host_);
    if (!r.ok()) return r;
  }

  last_batched_orig_to_canon_ = canon_map.orig_to_canon;
  last_batched_canon_to_orig_ = canon_map.canon_to_orig;
  last_batched_m_ = M;
  last_batched_head_mode_ = plan.head_mode;

  for (uint32_t orig = 0u; orig < M; ++orig) {
    const uint32_t c = canon_map.orig_to_canon[orig];
    const uint32_t tid = verify_argmax_host_[c];
    argmax_out[orig] = (tid < V) ? tid : 0u;
  }
  if (prof != nullptr) {
    prof->engram_gather_us = gather_us;
    prof->record_us = rec_us;
    if (want_ts && ts_slots.size() >= 2u) {
      for (double& s : prof->stage_us) s = 0.0;
      for (size_t i = 0; i + 1u < ts_slots.size(); ++i) {
        if (ts_tags[i] < 21u) prof->stage_us[ts_tags[i]] += ts.elapsed_us(ts_slots[i], ts_slots[i + 1u]);
      }
      prof->gpu_us = ts.elapsed_us(ts_slots.front(), ts_slots.back());
    }
    if (want_ex) {
      const uint32_t topk_e = cfg.num_experts_per_tok;
      const size_t n = static_cast<size_t>(L) * M * topk_e;
      auto cr = allocator_->copy_device(ex_host, ex_dev, n * sizeof(uint32_t));
      if (!cr.ok()) return cr;
      prof->expert_ids.resize(n);
      for (uint32_t l = 0u; l < L; ++l) {
        for (uint32_t orig = 0u; orig < M; ++orig) {
          const uint32_t c = canon_map.orig_to_canon[orig];
          std::memcpy(prof->expert_ids.data() + (static_cast<size_t>(l) * M + orig) * topk_e,
                      ex_host + (static_cast<size_t>(l) * M + c) * topk_e,
                      static_cast<size_t>(topk_e) * sizeof(uint32_t));
        }
      }
    }
    if (prof->want_logits) {
      // Download row-by-row through offset 0 of `verify_logits_host_` so M=1..12 never exceeds
      // `verify_logits_host_`'s ADR-0003 5-row USM_Host cap, un-permuted to caller order.
      prof->logits.resize(static_cast<size_t>(M) * V);
      for (uint32_t orig = 0u; orig < M; ++orig) {
        const uint32_t c = canon_map.orig_to_canon[orig];
        auto cr = allocator_->copy_device(verify_logits_host_,
                                          verify_logits_dev_ + static_cast<size_t>(c) * V,
                                          static_cast<size_t>(V) * sizeof(float));
        if (!cr.ok()) return cr;
        std::memcpy(prof->logits.data() + static_cast<size_t>(orig) * V, verify_logits_host_,
                    static_cast<size_t>(V) * sizeof(float));
      }
    }
  }
  return Result<void>::Ok();
#endif
}

// ============================================================================
// Pre-Recorded Mutable Full-Accept Commit + Bit-Exact 5-Subsystem Rollback
// ============================================================================

Result<void> Qwen4MtpRunner::record_full_accept_graph() {
#ifndef ARCJET_ENABLE_GPU
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const auto& cfg = weights_->config();
  const uint32_t FLAT = cfg.hc_count * cfg.hidden_size;
  const uint32_t qsa_kvdim = cfg.qsa_num_kv_heads * cfg.qsa_head_dim;
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;

  auto& fa_graph = cur_slot_graphs().full_accept_graph;
  auto& cl = fa_graph.cl;
  auto r = cl.reset();
  if (!r.ok()) return r;
  cl.reserve_mutable_patches(8u);

  xe::XeExecContext exec_nb{};
  exec_nb.ctx = ctx_;
  exec_nb.modules = modules_;
  exec_nb.cmd_list = cl.raw_cmd_list();
  exec_nb.auto_barrier = false;

  uint64_t cmd_id = 0;
  if (cl.is_mutable()) {
    auto cid = cl.next_mutable_command_id();
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
  }
  const uint32_t mtp_kv_u16 = static_cast<uint32_t>(mtp_kv_row_bytes_ / sizeof(uint16_t));
  r = xe::mtp::full_accept_commit(exec_nb, state_->res_hc_dev, h_backbone_last_dev_,
                                  patched_commit_accepted_, FLAT, mtp_qsa_state_.k_cache,
                                  mtp_qsa_state_.v_cache, mtp_qsa_state_.idx_k_raw,
                                  mtp_qsa_state_.idx_k_pool, patched_commit_zero_flag_,
                                  patched_commit_skipped_pos_, mtp_kv_u16, idx_hd, kpool);
  (void)qsa_kvdim;
  if (!r.ok()) return r;
  if (cl.is_mutable()) {
    r = cl.register_mutable_u32_arg(cmd_id, 2u, &patched_commit_accepted_);
    if (!r.ok()) return r;
    r = cl.register_mutable_u32_arg(cmd_id, 8u, &patched_commit_zero_flag_);
    if (!r.ok()) return r;
    r = cl.register_mutable_u32_arg(cmd_id, 9u, &patched_commit_skipped_pos_);
    if (!r.ok()) return r;
  }
  // Ticket 03: if full_accept_commit zeroed a completed MTP indexer pool row, mirror the zero
  // into the INT8 mirror pool (num = 0 on all non-zeroing steps -> early return in the kernel).
  if (mtp_i8_enabled_ && mtp_qsa_state_.idx_k_pool_i8 != nullptr &&
      mtp_qsa_state_.idx_k_pool_scale_fp16 != nullptr) {
    r = cl.append_barrier();
    if (!r.ok()) return r;
    auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_k_pool_i8_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t* null_pt = nullptr;
    uint32_t a = 0;
    r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool_i8); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool_scale_fp16); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, patched_commit_i8_pool_); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, patched_commit_i8_num_); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
    uint64_t i8_cmd_id = 0;
    if (cl.is_mutable()) {
      auto cid = cl.next_mutable_command_id();
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      i8_cmd_id = cid.value();
    }
    r = ze_launch_1d(exec_nb, k, 1u, 16u);
    if (!r.ok()) return r;
    if (cl.is_mutable()) {
      r = cl.register_mutable_u32_arg(i8_cmd_id, 5u, &patched_commit_i8_pool_);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(i8_cmd_id, 6u, &patched_commit_i8_num_);
      if (!r.ok()) return r;
    }
  }
  r = cl.close();
  if (!r.ok()) return r;
  fa_graph.recorded = true;
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::append_conv_ring_snapshot(runtime::PreRecordedCmdList& cl) {
#ifndef ARCJET_ENABLE_GPU
  (void)cl;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const auto& cfg = weights_->config();
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t FLAT = cfg.hc_count * cfg.hidden_size;
  const uint32_t dn_cch = 2u * (cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim) +
                          (cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim);
  const uint64_t conv_bytes = 3ULL * dn_cch * sizeof(float);
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      auto r = cl.append_memcpy(conv_snapshot_layer_[l], state_->deltanet_states()[l].conv_state,
                                conv_bytes);
      if (!r.ok()) return r;
    }
  }
  if (use_ple_) {
    auto r = cl.append_memcpy(conv_snapshot_engram_, state_->engram_conv_state(),
                              static_cast<uint64_t>(kPleRingRows) * FLAT * sizeof(float));
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::append_tape_rollback(runtime::PreRecordedCmdList& cl,
                                                  const xe::XeExecContext& exec,
                                                  bool as_graph,
                                                  uint32_t commit_n,
                                                  uint32_t swap) {
#ifndef ARCJET_ENABLE_GPU
  (void)cl; (void)exec; (void)as_graph; (void)commit_n; (void)swap;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const auto& cfg = weights_->config();
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t FLAT = cfg.hc_count * cfg.hidden_size;
  const uint32_t dn_cch = 2u * (cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim) +
                          (cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim);

  // Register the mutable arguments of the dispatch that was JUST appended (graph mode only).
  auto next_id = [&](uint64_t& cmd_id) -> Result<void> {
    cmd_id = 0;
    if (!as_graph) return Result<void>::Ok();
    auto cid = cl.next_mutable_command_id();
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    cmd_id = cid.value();
    return Result<void>::Ok();
  };

  // 1. Conv1d rings: one pure-move dispatch per layer (+ Engram). Kernel args: 4 = cursor before
  //    the verify step, 6 = commit_n.
  for (uint32_t l = 0; l < L; ++l) {
    if (weights_->layers()[l].is_qsa) continue;
    auto& dns = state_->deltanet_states()[l];
    const auto& sl = saved_dn_slices_[l];
    uint64_t cmd_id = 0;
    auto r = next_id(cmd_id);
    if (!r.ok()) return r;
    r = xe::seq::conv1d_ring_rewind(exec, sl.qkv_dev, sl.qkv_stride, conv_snapshot_layer_[l],
                                    dns.conv_state, saved_dn_conv_pos_[l], 3u,
                                    as_graph ? patched_rb_commit_n_ : commit_n, dn_cch);
    if (!r.ok()) return r;
    if (as_graph) {
      r = cl.register_mutable_u32_arg(cmd_id, 4u, &saved_dn_conv_pos_[l]);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_rb_commit_n_);
      if (!r.ok()) return r;
    }
  }
  if (use_ple_) {
    uint64_t cmd_id = 0;
    auto r = next_id(cmd_id);
    if (!r.ok()) return r;
    r = xe::seq::conv1d_ring_rewind(exec, saved_engram_normed_dev_, FLAT, conv_snapshot_engram_,
                                    state_->engram_conv_state(), saved_engram_conv_pos_,
                                    kPleRingRows, as_graph ? patched_rb_commit_n_ : commit_n,
                                    FLAT);
    if (!r.ok()) return r;
    if (as_graph) {
      r = cl.register_mutable_u32_arg(cmd_id, 4u, &saved_engram_conv_pos_);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_rb_commit_n_);
      if (!r.ok()) return r;
    }
  }

  // 2. DeltaNet S: rebuild the state after the accepted prefix from the untouched pre-verify
  //    buffer + tape. In v1.6 BF16 mode, runs ONE single multi-layer batch dispatch across all
  //    30 DeltaNet layers (mutable args: 10 = swap, 12 = commit_n).
  if (state_->deltanet_state_bf16() && bf16_tape_offsets_dev_ != nullptr && num_dn_layers_ > 0u) {
    const float* k_base = nullptr;
    for (uint32_t l = 0u; l < L; ++l) {
      if (!weights_->layers()[l].is_qsa) {
        k_base = saved_dn_slices_[l].k_dev;
        break;
      }
    }
    uint64_t cmd_id = 0;
    auto r = next_id(cmd_id);
    if (!r.ok()) return r;
    r = xe::seq::deltanet_bf16_tape_replay_batch(
        exec, k_base, reinterpret_cast<const float*>(tape_dev_),
        reinterpret_cast<const float*>(tape_dev_),
        reinterpret_cast<uint16_t*>(state_->recurrent_arena_dev()),
        reinterpret_cast<uint16_t*>(ssm_shadow_dev_), bf16_tape_offsets_dev_, 0ULL, 0ULL, 0ULL,
        0ULL, as_graph ? patched_rb_ssm_swap_ : swap, /*in_place=*/0u,
        as_graph ? patched_rb_commit_n_ : commit_n, num_dn_layers_, cfg.deltanet_num_k_heads,
        cfg.deltanet_head_k_dim, cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim);
    if (!r.ok()) return r;
    if (as_graph) {
      r = cl.register_mutable_u32_arg(cmd_id, 10u, &patched_rb_ssm_swap_);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cmd_id, 12u, &patched_rb_commit_n_);
      if (!r.ok()) return r;
    }
    return Result<void>::Ok();
  }

  //    Legacy FP32: one dispatch per layer, NO barrier between layers.
  //    Kernel args: 5 = swap, 6 = T (= commit_n).
  for (uint32_t l = 0; l < L; ++l) {
    if (weights_->layers()[l].is_qsa) continue;
    auto& dns = state_->deltanet_states()[l];
    const auto& sl = saved_dn_slices_[l];
    uint64_t cmd_id = 0;
    auto r = next_id(cmd_id);
    if (!r.ok()) return r;
    r = xe::seq::deltanet_tape_rewind(
        exec, sl.k_dev, tape_delta_layer_[l], tape_decay_layer_[l], dns.ssm_state,
        ssm_shadow_layer_[l], as_graph ? patched_rb_ssm_swap_ : swap,
        as_graph ? patched_rb_commit_n_ : commit_n, cfg.deltanet_num_k_heads,
        cfg.deltanet_head_k_dim, cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim);
    if (!r.ok()) return r;
    if (as_graph) {
      r = cl.register_mutable_u32_arg(cmd_id, 5u, &patched_rb_ssm_swap_);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_rb_commit_n_);
      if (!r.ok()) return r;
    }
  }
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::record_rollback_graph(CachedGraph& g, bool tape) {
#ifndef ARCJET_ENABLE_GPU
  (void)g;
  (void)tape;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const auto& cfg = weights_->config();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint32_t qsa_kvdim = cfg.qsa_num_kv_heads * cfg.qsa_head_dim;
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;

  auto& cl = g.cl;
  auto r = cl.reset();
  if (!r.ok()) return r;
  // Replay: 3 (hc commit) + 2 per conv layer + 2 (engram) + 1 per recurrent layer. Tape: 3 +
  // (2 conv + 2 S-rewind) per layer + 2 (engram). Ticket 03 adds 2 commit-zero I8 patches.
  cl.reserve_mutable_patches(8u + (tape ? 4u : 3u) * L);

  xe::XeExecContext exec_nb{};
  exec_nb.ctx = ctx_;
  exec_nb.modules = modules_;
  exec_nb.cmd_list = cl.raw_cmd_list();
  exec_nb.auto_barrier = false;

  patched_rb_commit_n_ = 1u;

  // 1. Copy res_hc[accepted_count] -> h_backbone_last_dev_ (zero_flag patched to 0)
  {
    auto cid = cl.next_mutable_command_id();
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    const uint64_t cmd_id = cid.value();
    const uint32_t mtp_kv_u16 = static_cast<uint32_t>(mtp_kv_row_bytes_ / sizeof(uint16_t));
    r = xe::mtp::full_accept_commit(exec_nb, state_->res_hc_dev, h_backbone_last_dev_,
                                    patched_commit_accepted_, FLAT, mtp_qsa_state_.k_cache,
                                    mtp_qsa_state_.v_cache, mtp_qsa_state_.idx_k_raw,
                                    mtp_qsa_state_.idx_k_pool, patched_commit_zero_flag_,
                                    patched_commit_skipped_pos_, mtp_kv_u16, idx_hd, kpool);
    (void)qsa_kvdim;
    if (!r.ok()) return r;
    r = cl.register_mutable_u32_arg(cmd_id, 2u, &patched_commit_accepted_);
    if (!r.ok()) return r;
    r = cl.register_mutable_u32_arg(cmd_id, 8u, &patched_commit_zero_flag_);
    if (!r.ok()) return r;
    r = cl.register_mutable_u32_arg(cmd_id, 9u, &patched_commit_skipped_pos_);
    if (!r.ok()) return r;
  }
  r = cl.append_barrier();
  if (!r.ok()) return r;

  // Ticket 03: mirror a commit-zeroed MTP indexer pool row into the INT8 mirror pool.
  if (mtp_i8_enabled_ && mtp_qsa_state_.idx_k_pool_i8 != nullptr &&
      mtp_qsa_state_.idx_k_pool_scale_fp16 != nullptr) {
    auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_k_pool_i8_kernel");
    if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
    ze_kernel_handle_t k = kres.value();
    const uint32_t* null_pt = nullptr;
    uint32_t a = 0;
    r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool_i8); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool_scale_fp16); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, patched_commit_i8_pool_); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, patched_commit_i8_num_); if (!r.ok()) return r;
    r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
    uint64_t i8_cmd_id = 0;
    if (cl.is_mutable()) {
      auto cid = cl.next_mutable_command_id();
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      i8_cmd_id = cid.value();
    }
    r = ze_launch_1d(exec_nb, k, 1u, 16u);
    if (!r.ok()) return r;
    if (cl.is_mutable()) {
      r = cl.register_mutable_u32_arg(i8_cmd_id, 5u, &patched_commit_i8_pool_);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(i8_cmd_id, 6u, &patched_commit_i8_num_);
      if (!r.ok()) return r;
    }
  }

  if (tape) {
    // Ticket 14 tape mode: no S restore, no recurrent-kernel replay. One concurrent dispatch per
    // layer rebuilds the conv rings and S after the accepted prefix (see append_tape_rollback).
    r = append_tape_rollback(cl, exec_nb, /*as_graph=*/true, /*commit_n=*/0u, /*swap=*/0u);
    if (!r.ok()) return r;
    r = cl.close();
    if (!r.ok()) return r;
    g.recorded = true;
    return Result<void>::Ok();
  }

  // 2. Restore pre-verify recurrent arena snapshot (DeltaNet S + conv1d + Engram conv1d)
  if ((state_->recurrent_arena_bytes() & 15ULL) == 0ULL) {
    r = xe::mtp::copy_f4(exec_nb, state_->recurrent_arena_dev(), recurrent_snapshot_dev_,
                         state_->recurrent_arena_bytes());
    if (!r.ok()) return r;
  } else {
    r = cl.append_memcpy(state_->recurrent_arena_dev(), recurrent_snapshot_dev_,
                         state_->recurrent_arena_bytes());
    if (!r.ok()) return r;
  }
  r = cl.append_barrier();
  if (!r.ok()) return r;

  // 3. Replay conv1d ring updates for `commit_n` accepted tokens (all layers in parallel)
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      auto& dns = state_->deltanet_states()[l];
      const auto& sl = saved_dn_slices_[l];
      auto cid = cl.next_mutable_command_id();
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      const uint64_t cmd_id = cid.value();
      r = xe::mtp::conv1d_state_advance(exec_nb, sl.qkv_dev, sl.qkv_stride, dns.conv_state,
                                        saved_dn_conv_pos_[l], 3u, patched_rb_commit_n_, dn_cch);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cmd_id, 3u, &saved_dn_conv_pos_[l]);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cmd_id, 5u, &patched_rb_commit_n_);
      if (!r.ok()) return r;
    }
  }
  if (use_ple_) {
    const uint32_t ple_hist =
        (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;
    auto cid = cl.next_mutable_command_id();
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    const uint64_t cmd_id = cid.value();
    r = xe::mtp::conv1d_state_advance(exec_nb, saved_engram_normed_dev_, FLAT,
                                      state_->engram_conv_state(), saved_engram_conv_pos_,
                                      ple_hist, patched_rb_commit_n_, FLAT);
    if (!r.ok()) return r;
    r = cl.register_mutable_u32_arg(cmd_id, 3u, &saved_engram_conv_pos_);
    if (!r.ok()) return r;
    r = cl.register_mutable_u32_arg(cmd_id, 5u, &patched_rb_commit_n_);
    if (!r.ok()) return r;
  }
  r = cl.append_barrier();
  if (!r.ok()) return r;

  // 4. Replay DeltaNet SSM updates for `commit_n` accepted tokens
  const uint32_t ssm_elems_rb =
      cfg.deltanet_num_v_heads * cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim;
  for (uint32_t l = 0; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      auto& dns = state_->deltanet_states()[l];
      const auto& sl = saved_dn_slices_[l];
      if (state_->deltanet_state_bf16() && dns.ssm_state_bf16 != nullptr) {
        r = xe::seq::deltanet_bf16_convert_to_f32(exec_nb, dns.ssm_state_bf16,
                                                  state_->dn_ssm_f32_scratch_dev, ssm_elems_rb);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
        auto cid = cl.next_mutable_command_id();
        if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
        const uint64_t cmd_id = cid.value();
        r = xe::seq::deltanet_recurrent(exec_nb, sl.k_dev, sl.k_dev, sl.v_dev, sl.gd_dev,
                                        sl.beta_dev, state_->dn_ssm_f32_scratch_dev,
                                        state_->dn_o_dev, patched_rb_commit_n_,
                                        cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
                                        cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim,
                                        /*allow_chunkwise=*/false);
        if (!r.ok()) return r;
        r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_rb_commit_n_);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
        r = xe::seq::deltanet_bf16_convert_from_f32(exec_nb, state_->dn_ssm_f32_scratch_dev,
                                                    dns.ssm_state_bf16, ssm_elems_rb);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      } else {
        auto cid = cl.next_mutable_command_id();
        if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
        const uint64_t cmd_id = cid.value();
        r = xe::seq::deltanet_recurrent(exec_nb, sl.k_dev, sl.k_dev, sl.v_dev, sl.gd_dev,
                                        sl.beta_dev, dns.ssm_state, state_->dn_o_dev,
                                        patched_rb_commit_n_, cfg.deltanet_num_k_heads,
                                        cfg.deltanet_head_k_dim, cfg.deltanet_num_v_heads,
                                        cfg.deltanet_head_v_dim, /*allow_chunkwise=*/false);
        if (!r.ok()) return r;
        r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_rb_commit_n_);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
    }
  }

  r = cl.close();
  if (!r.ok()) return r;
  g.recorded = true;
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::record_decode_kv_upkeep_graph(CachedGraph& g,
                                                           uint32_t n,
                                                           bool from_hb) {
#ifndef ARCJET_ENABLE_GPU
  (void)g;
  (void)n;
  (void)from_hb;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (n == 0u || n > 8u || (from_hb && n != 1u)) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "bad decode_kv_upkeep_graph shape");
  }
  auto r = ensure_mutable_cl(g);
  if (!r.ok()) return r;
  auto& cl = g.cl;
  if (!cl.is_mutable()) return Result<void>::Ok();
  r = cl.reset();
  if (!r.ok()) return r;
  cl.reserve_mutable_patches(n * 2u + 16u);

  const auto& cfg = weights_->config();
  const auto& mtp = weights_->mtp();
  const auto& q = mtp.qsa;
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t idx_nh = weights_->indexer_n_heads();
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;
  const bool i8_upkeep_ok = mtp_i8_enabled_ && mtp_qsa_state_.idx_k_pool_i8 != nullptr &&
                            mtp_qsa_state_.idx_k_pool_scale_fp16 != nullptr;
  const bool mrope_active = state_->rope().active();
  const uint32_t mrope_sec_h = Qwen4Config::qsa_mrope_section[1];
  const uint32_t mrope_sec_w = Qwen4Config::qsa_mrope_section[2];
  if (mrope_active) {
    if (state_->kv_quant_mode() != KvQuantMode::Q8G32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "MTP decode upkeep graph: 3-axis M-RoPE requires Q8G32 KV");
    }
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) return eb;
  }

  xe::XeExecContext exec_nb{};
  exec_nb.ctx = ctx_;
  exec_nb.modules = modules_;
  exec_nb.cmd_list = cl.raw_cmd_list();
  exec_nb.auto_barrier = false;

  r = cl.append_memcpy(pk_ids_dev_, state_->token_ids_host(),
                       static_cast<size_t>(n) * sizeof(uint32_t));
  if (!r.ok()) return r;

  const float* h_rows = h_backbone_last_dev_;
  if (!from_hb) {
    const uint32_t mtp_kv_u16 = static_cast<uint32_t>(mtp_kv_row_bytes_ / sizeof(uint16_t));
    for (uint32_t i = 0u; i < n; ++i) {
      const uint32_t* row_patch =
          (n == 1u) ? &patched_upkeep_res_row_ : &patched_upkeep_wide_rows_[i];
      auto cid = cl.next_mutable_command_id();
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      r = xe::mtp::full_accept_commit(
          exec_nb, state_->res_hc_dev, pk_h_mtp_dev_ + static_cast<size_t>(i) * FLAT, *row_patch,
          FLAT, mtp_qsa_state_.k_cache, mtp_qsa_state_.v_cache, mtp_qsa_state_.idx_k_raw,
          mtp_qsa_state_.idx_k_pool, 0u, 0u, mtp_kv_u16, idx_hd, kpool);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cid.value(), 2u, row_patch);
      if (!r.ok()) return r;
    }
    h_rows = pk_h_mtp_dev_;
  }
  r = cl.append_barrier();
  if (!r.ok()) return r;

  r = xe::gemv::embed_lookup_f32(exec_nb, weights_->tok_embd(), pk_ids_dev_, n,
                                 state_->tok_emb_dev);
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  r = xe::mtp::eh_fuse_concat(exec_nb, state_->tok_emb_dev, h_rows, mtp.w_e_norm, mtp.w_h_norm,
                              pk_eh_cat_dev_, n, HC, D, cfg.rms_norm_eps);
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  const bool use_xmx_eh = (!prompt_kv_exact_ && (n * HC) >= 8u);
  r = linear_op(exec_nb, mtp.w_eh_proj, pk_eh_cat_dev_, pk_h_mtp_dev_, n * HC, use_xmx_eh);
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  r = record_hc_mix_small_m(cl, exec_nb, mtp.hc_attn, pk_h_mtp_dev_, n, /*with_inject=*/false,
                            /*skip_norm=*/false, /*use_xmx_wide=*/false);
  if (!r.ok()) return r;

  // Ticket 53 (v1.4): Skip dead `q.wq` and `q.idx_q_proj` GEMMs on KV-only upkeep graphs.
  r = linear_op(exec_nb, q.wk, state_->mixed_dev, state_->qsa_k_raw_dev, n, false);
  if (!r.ok()) return r;
  r = linear_op(exec_nb, q.wv, state_->mixed_dev, state_->qsa_v_raw_dev, n, false);
  if (!r.ok()) return r;
  r = linear_op(exec_nb, q.idx_k_proj, state_->mixed_dev, state_->qsa_idx_k_raw_dev, n, false);
  if (!r.ok()) return r;
  r = cl.append_barrier();
  if (!r.ok()) return r;

  {
    auto cid = cl.next_mutable_command_id();
    if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
    const auto is_nvfp4_kv = [](auto m) constexpr noexcept {
      if constexpr (requires { decltype(m)::NvFp4; }) {
        return m == decltype(m)::NvFp4;
      } else {
        (void)m;
        return false;
      }
    };
    if (mrope_active) {
      r = xe::seq::qsa_prepare_qkv_q8g32_mrope(
          exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
          q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
          reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
          reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), nullptr, nullptr,
          patched_upkeep_slot_, n, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
          cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps,
          state_->vision_pos3(), mrope_sec_h, mrope_sec_w);
    } else if (is_nvfp4_kv(state_->kv_quant_mode())) {
      r = xe::seq::qsa_prepare_qkv_nvfp4(
          exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
          q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
          reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
          reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), patched_upkeep_slot_, n,
          cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim,
          cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps);
    } else if (state_->kv_quant_mode() == KvQuantMode::Q8G32) {
      r = xe::seq::qsa_prepare_qkv_q8g32(
          exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
          q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
          reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
          reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), nullptr, nullptr,
          patched_upkeep_slot_, n, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
          cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps);
    } else {
      r = xe::seq::qsa_prepare_qkv(
          exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
          q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev, mtp_qsa_state_.k_cache,
          mtp_qsa_state_.v_cache, nullptr, nullptr, patched_upkeep_slot_, n,
          cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim,
          cfg.qsa_rope_theta, cfg.rms_norm_eps);
    }
    if (!r.ok()) return r;
    r = cl.register_mutable_u32_arg(cid.value(), 11u, &patched_upkeep_slot_);
    if (!r.ok()) return r;
  }

  if (n == 1u) {
    if (mrope_active) {
      xe::XeMutableU32Patcher mut_upkeep_slot{};
      mut_upkeep_slot.user = &cl;
      mut_upkeep_slot.next_cmd_id = &cmdlist_next_id_cb;
      mut_upkeep_slot.register_u32 = &cmdlist_reg_u32_cb;
      mut_upkeep_slot.value_ptr = &patched_upkeep_slot_;
      r = xe::seq::qsa_indexer_update_mrope(
          exec_nb, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm, q.idx_k_norm,
          state_->qsa_idx_q_dev, mtp_qsa_state_.idx_k_raw, mtp_qsa_state_.idx_k_pool,
          patched_upkeep_slot_, 1u, idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool,
          cfg.rms_norm_eps, state_->vision_pos3(), state_->vision_pool_pos3(), mrope_sec_h,
          mrope_sec_w, &mut_upkeep_slot);
      if (!r.ok()) return r;
    } else {
      auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_q_kraw_kpool_decode_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0u;
      r = ze_set_arg(k, a++, state_->qsa_idx_q_raw_dev); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, state_->qsa_idx_k_raw_dev); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, q.idx_q_norm); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, q.idx_k_norm); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, state_->qsa_idx_q_dev); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_raw); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, patched_upkeep_slot_); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, idx_nh); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, cfg.qsa_rotary_dim); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, cfg.qsa_rope_theta); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, cfg.rms_norm_eps); if (!r.ok()) return r;
      auto cid = cl.next_mutable_command_id();
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      r = ze_launch_1d(exec_nb, k, idx_nh + 1u, 64u);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cid.value(), 7u, &patched_upkeep_slot_);
      if (!r.ok()) return r;
    }
    r = cl.append_barrier();
    if (!r.ok()) return r;
    if (i8_upkeep_ok) {
      auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_k_pool_i8_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      const uint32_t* null_pt = nullptr;
      uint32_t a = 0u;
      r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool_i8); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool_scale_fp16); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, patched_upkeep_first_pool_); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, patched_upkeep_num_new_pools_); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
      auto cid8 = cl.next_mutable_command_id();
      if (!cid8.ok()) return Result<void>::Err(cid8.error(), cid8.message());
      r = ze_launch_1d(exec_nb, k, 1u, 16u);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cid8.value(), 5u, &patched_upkeep_first_pool_);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cid8.value(), 6u, &patched_upkeep_num_new_pools_);
      if (!r.ok()) return r;
    }
  } else {
    if (mrope_active) {
      xe::XeMutableU32Patcher mut_upkeep_slot{};
      mut_upkeep_slot.user = &cl;
      mut_upkeep_slot.next_cmd_id = &cmdlist_next_id_cb;
      mut_upkeep_slot.register_u32 = &cmdlist_reg_u32_cb;
      mut_upkeep_slot.value_ptr = &patched_upkeep_slot_;
      xe::XeMutableU32Patcher mut_upkeep_fp = mut_upkeep_slot;
      mut_upkeep_fp.value_ptr = &patched_upkeep_first_pool_;
      xe::XeMutableU32Patcher mut_upkeep_np = mut_upkeep_slot;
      mut_upkeep_np.value_ptr = &patched_upkeep_num_new_pools_;
      r = xe::seq::qsa_indexer_update_mrope(
          exec_nb, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm, q.idx_k_norm,
          state_->qsa_idx_q_dev, mtp_qsa_state_.idx_k_raw, mtp_qsa_state_.idx_k_pool,
          patched_upkeep_slot_, n, idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool,
          cfg.rms_norm_eps, state_->vision_pos3(), state_->vision_pool_pos3(), mrope_sec_h,
          mrope_sec_w, &mut_upkeep_slot, &mut_upkeep_fp, &mut_upkeep_np);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    } else {
    {
      auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_q_kraw_fused_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      uint32_t a = 0u;
      r = ze_set_arg(k, a++, state_->qsa_idx_q_raw_dev); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, state_->qsa_idx_k_raw_dev); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, q.idx_q_norm); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, state_->qsa_idx_q_dev); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_raw); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, patched_upkeep_slot_); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, n); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, idx_nh); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, cfg.qsa_rotary_dim); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, cfg.qsa_rope_theta); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, cfg.rms_norm_eps); if (!r.ok()) return r;
      auto cid = cl.next_mutable_command_id();
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      r = ze_launch_1d(exec_nb, k, n * (idx_nh + 1u), 64u);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cid.value(), 5u, &patched_upkeep_slot_);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }
    {
      auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_k_pool_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      const uint32_t max_new_pools = (n / kpool) + 1u;
      uint32_t a = 0u;
      r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_raw); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, q.idx_k_norm); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, patched_upkeep_first_pool_); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, patched_upkeep_num_new_pools_); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, cfg.qsa_rotary_dim); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, cfg.qsa_rope_theta); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, kpool); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, cfg.rms_norm_eps); if (!r.ok()) return r;
      auto cid = cl.next_mutable_command_id();
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      r = ze_launch_1d(exec_nb, k, max_new_pools, 64u);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cid.value(), 3u, &patched_upkeep_first_pool_);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cid.value(), 4u, &patched_upkeep_num_new_pools_);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }
    }
    if (i8_upkeep_ok) {
      auto kres = modules_->get_kernel(kModQsa, "qsa_indexer_k_pool_i8_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      const uint32_t max_new_pools = (n / kpool) + 1u;
      const uint32_t* null_pt = nullptr;
      uint32_t a = 0u;
      r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool_i8); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, mtp_qsa_state_.idx_k_pool_scale_fp16); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, patched_upkeep_first_pool_); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, patched_upkeep_num_new_pools_); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
      auto cid8 = cl.next_mutable_command_id();
      if (!cid8.ok()) return Result<void>::Err(cid8.error(), cid8.message());
      r = ze_launch_1d(exec_nb, k, max_new_pools, 16u);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cid8.value(), 5u, &patched_upkeep_first_pool_);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cid8.value(), 6u, &patched_upkeep_num_new_pools_);
      if (!r.ok()) return r;
    }
  }

  r = cl.close();
  if (!r.ok()) return r;
  g.recorded = true;
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::record_eager_upkeep_graphs() {
  if (!mutable_supported_ || !prompt_kv_enabled_ || pk_ids_dev_ == nullptr ||
      pk_eh_cat_dev_ == nullptr || pk_h_mtp_dev_ == nullptr) {
    return Result<void>::Ok();
  }
  auto& sg = cur_slot_graphs();
  auto r = record_decode_kv_upkeep_graph(sg.decode_kv_upkeep_hb_graph, 1u, /*from_hb=*/true);
  if (!r.ok()) return r;
  r = record_decode_kv_upkeep_graph(sg.decode_kv_upkeep_res_graph, 1u, /*from_hb=*/false);
  if (!r.ok()) return r;
  for (uint32_t n = 2u; n <= 4u && n <= prompt_kv_batch_; ++n) {
    r = record_decode_kv_upkeep_graph(sg.decode_kv_upkeep_res_graphs[n - 1u], n, /*from_hb=*/false);
    if (!r.ok()) return r;
  }
  if (copy_block_active_ && prompt_kv_batch_ >= 8u) {
    r = record_decode_kv_upkeep_graph(sg.decode_kv_upkeep_wide8_graph, 8u, /*from_hb=*/false);
    if (!r.ok()) return r;
  }
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::run_decode_mtp_kv_upkeep(const MtpDecodeKvUpkeepPlan& plan,
                                                      bool* out_filled) {
  if (out_filled != nullptr) *out_filled = false;
  if (!plan.run || plan.rows == 0u || !prompt_kv_enabled_ || !zero_hole_mtp_kv_enabled_ ||
      !ready_ || state_ == nullptr || weights_ == nullptr || pk_ids_dev_ == nullptr ||
      pk_eh_cat_dev_ == nullptr || pk_h_mtp_dev_ == nullptr || prompt_kv_batch_ == 0u) {
    return Result<void>::Ok();
  }
  const size_t hist_len = state_->token_history().size();
  if (static_cast<size_t>(plan.token_hist_first_pos) + plan.rows > hist_len ||
      static_cast<uint64_t>(plan.slot_lo) + plan.rows > mtp_slot_rows_) {
    return Result<void>::Ok();
  }
  {
    auto eir = ensure_mtp_i8_ready(mtp_seq_len_);
    if (!eir.ok()) return eir;
  }

  const auto t0 = std::chrono::steady_clock::now();
  const auto& cfg = weights_->config();
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t* hist = state_->token_history().data();
  const bool mrope_active = state_->rope().active();
  const uint32_t mrope_sec_h = Qwen4Config::qsa_mrope_section[1];
  const uint32_t mrope_sec_w = Qwen4Config::qsa_mrope_section[2];
  arm_mrope_regime(mrope_active);
  if (mrope_active) {
    if (state_->kv_quant_mode() != KvQuantMode::Q8G32) {
      return Result<void>::Err(ErrorCode::UNSUPPORTED,
                               "run_decode_mtp_kv_upkeep: 3-axis M-RoPE requires Q8G32 KV");
    }
    auto eb = state_->ensure_vision_rope_buffers_for_context();
    if (!eb.ok()) return eb;
  }

  // Fast Path (zero steady-state heap allocations!): replay pre-recorded mutable upkeep graphs.
  auto& sg = cur_slot_graphs();
  if (mutable_supported_ &&
      (!sg.decode_kv_upkeep_hb_graph.recorded || !sg.decode_kv_upkeep_res_graph.recorded)) {
    auto er = record_eager_upkeep_graphs();
    if (!er.ok()) return er;
  }
  if (mutable_supported_ && sg.decode_kv_upkeep_hb_graph.recorded &&
      sg.decode_kv_upkeep_res_graph.recorded) {
    uint32_t cur_row = 0u;
    if (plan.prepend_prev_backbone_last) {
      state_->token_ids_host()[0] = hist[plan.token_hist_first_pos];
      patched_upkeep_slot_ = plan.slot_lo;
      patched_upkeep_first_pool_ = patched_upkeep_slot_ / kpool;
      patched_upkeep_num_new_pools_ =
          ((patched_upkeep_slot_ + 1u) / kpool) - patched_upkeep_first_pool_;
      if (mrope_active) {
        vision::fill_rope_pos3(state_->rope(), patched_upkeep_slot_, 1u, state_->vision_pos3());
        vision::write_pool_pos3(state_->rope(), patched_upkeep_first_pool_,
                                patched_upkeep_first_pool_ + patched_upkeep_num_new_pools_, kpool,
                                state_->vision_pool_pos3());
      }
      auto r = sg.decode_kv_upkeep_hb_graph.cl.commit_mutable_updates();
      if (!r.ok()) return r;
      r = sg.decode_kv_upkeep_hb_graph.cl.execute_sync();
      if (!r.ok()) return r;
      cur_row = 1u;
    }
    uint32_t res_cursor = plan.res_hc_first_row;
    while (plan.rows - cur_row >= 8u && sg.decode_kv_upkeep_wide8_graph.recorded) {
      for (uint32_t i = 0u; i < 8u; ++i) {
        state_->token_ids_host()[i] = hist[plan.token_hist_first_pos + cur_row + i];
        patched_upkeep_wide_rows_[i] = res_cursor + i;
      }
      patched_upkeep_slot_ = plan.slot_lo + cur_row;
      patched_upkeep_first_pool_ = patched_upkeep_slot_ / kpool;
      patched_upkeep_num_new_pools_ =
          ((patched_upkeep_slot_ + 8u) / kpool) - patched_upkeep_first_pool_;
      if (mrope_active) {
        vision::fill_rope_pos3(state_->rope(), patched_upkeep_slot_, 8u, state_->vision_pos3());
        vision::write_pool_pos3(state_->rope(), patched_upkeep_first_pool_,
                                patched_upkeep_first_pool_ + patched_upkeep_num_new_pools_, kpool,
                                state_->vision_pool_pos3());
      }
      auto r = sg.decode_kv_upkeep_wide8_graph.cl.commit_mutable_updates();
      if (!r.ok()) return r;
      r = sg.decode_kv_upkeep_wide8_graph.cl.execute_sync();
      if (!r.ok()) return r;
      cur_row += 8u;
      res_cursor += 8u;
    }
    while (cur_row < plan.rows) {
      const uint32_t rem = plan.rows - cur_row;
      const uint32_t step_n = std::min<uint32_t>(rem, 4u);
      if (step_n >= 2u && sg.decode_kv_upkeep_res_graphs[step_n - 1u].recorded) {
        for (uint32_t i = 0u; i < step_n; ++i) {
          state_->token_ids_host()[i] = hist[plan.token_hist_first_pos + cur_row + i];
          patched_upkeep_wide_rows_[i] = res_cursor + i;
        }
        patched_upkeep_slot_ = plan.slot_lo + cur_row;
        patched_upkeep_first_pool_ = patched_upkeep_slot_ / kpool;
        patched_upkeep_num_new_pools_ =
            ((patched_upkeep_slot_ + step_n) / kpool) - patched_upkeep_first_pool_;
        if (mrope_active) {
          vision::fill_rope_pos3(state_->rope(), patched_upkeep_slot_, step_n,
                                 state_->vision_pos3());
          vision::write_pool_pos3(state_->rope(), patched_upkeep_first_pool_,
                                  patched_upkeep_first_pool_ + patched_upkeep_num_new_pools_, kpool,
                                  state_->vision_pool_pos3());
        }
        auto& g = sg.decode_kv_upkeep_res_graphs[step_n - 1u];
        auto r = g.cl.commit_mutable_updates();
        if (!r.ok()) return r;
        r = g.cl.execute_sync();
        if (!r.ok()) return r;
        cur_row += step_n;
        res_cursor += step_n;
      } else {
        state_->token_ids_host()[0] = hist[plan.token_hist_first_pos + cur_row];
        patched_upkeep_slot_ = plan.slot_lo + cur_row;
        patched_upkeep_first_pool_ = patched_upkeep_slot_ / kpool;
        patched_upkeep_num_new_pools_ =
            ((patched_upkeep_slot_ + 1u) / kpool) - patched_upkeep_first_pool_;
        patched_upkeep_res_row_ = res_cursor;
        if (mrope_active) {
          vision::fill_rope_pos3(state_->rope(), patched_upkeep_slot_, 1u, state_->vision_pos3());
          vision::write_pool_pos3(state_->rope(), patched_upkeep_first_pool_,
                                  patched_upkeep_first_pool_ + patched_upkeep_num_new_pools_, kpool,
                                  state_->vision_pool_pos3());
        }
        auto r = sg.decode_kv_upkeep_res_graph.cl.commit_mutable_updates();
        if (!r.ok()) return r;
        r = sg.decode_kv_upkeep_res_graph.cl.execute_sync();
        if (!r.ok()) return r;
        cur_row += 1u;
        res_cursor += 1u;
      }
    }
    mtp_kv_dirty_end_ = std::max(mtp_kv_dirty_end_, plan.slot_lo + plan.rows);
    stats_.decode_kv_upkeep_rows += plan.rows;
    stats_.decode_kv_upkeep_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_filled != nullptr) *out_filled = true;
    return Result<void>::Ok();
  }

  const auto& mtp = weights_->mtp();
  const auto& q = mtp.qsa;
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t idx_nh = weights_->indexer_n_heads();
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const bool use_xmx_upkeep = !prompt_kv_exact_;

  for (uint32_t first = 0u; first < plan.rows; first += prompt_kv_batch_) {
    const uint32_t n = std::min(prompt_kv_batch_, plan.rows - first);
    const uint32_t slot = plan.slot_lo + first;
    for (uint32_t i = 0u; i < n; ++i) {
      state_->token_ids_host()[i] = hist[plan.token_hist_first_pos + first + i];
    }

    auto r = prompt_kv_cl_.reset();
    if (!r.ok()) return r;
    xe::XeExecContext exec{};
    exec.ctx = ctx_;
    exec.modules = modules_;
    exec.cmd_list = prompt_kv_cl_.raw_cmd_list();
    exec.auto_barrier = true;
    xe::XeExecContext exec_nb = exec;
    exec_nb.auto_barrier = false;

    r = prompt_kv_cl_.append_memcpy(pk_ids_dev_, state_->token_ids_host(),
                                    static_cast<size_t>(n) * sizeof(uint32_t));
    if (!r.ok()) return r;

    const float* h_rows = nullptr;
    if (plan.prepend_prev_backbone_last) {
      if (first == 0u && n == 1u) {
        h_rows = h_backbone_last_dev_;
      } else if (first == 0u) {
        // Stage [h_backbone_last_dev_, res_hc_dev[res_hc_first_row .. + n - 1)] into pk_h_mtp_dev_
        // before eh_fuse_concat reads it into pk_eh_cat_dev_ (so state_->res_hc_dev stays intact).
        r = prompt_kv_cl_.append_memcpy(pk_h_mtp_dev_, h_backbone_last_dev_,
                                        static_cast<size_t>(FLAT) * sizeof(float));
        if (!r.ok()) return r;
        r = prompt_kv_cl_.append_memcpy(
            pk_h_mtp_dev_ + FLAT,
            state_->res_hc_dev + static_cast<size_t>(plan.res_hc_first_row) * FLAT,
            static_cast<size_t>(n - 1u) * FLAT * sizeof(float));
        if (!r.ok()) return r;
        h_rows = pk_h_mtp_dev_;
      } else {
        h_rows =
            state_->res_hc_dev + static_cast<size_t>(plan.res_hc_first_row + first - 1u) * FLAT;
      }
    } else {
      h_rows = state_->res_hc_dev + static_cast<size_t>(plan.res_hc_first_row + first) * FLAT;
    }

    r = prompt_kv_cl_.append_barrier();
    if (!r.ok()) return r;

    // 1. embed(token s + 1), e_norm/h_norm concat with hidden s, eh_proj -> pk_h_mtp_dev_
    r = xe::gemv::embed_lookup_f32(exec, weights_->tok_embd(), pk_ids_dev_, n,
                                   state_->tok_emb_dev);
    if (!r.ok()) return r;
    r = xe::mtp::eh_fuse_concat(exec, state_->tok_emb_dev, h_rows, mtp.w_e_norm, mtp.w_h_norm,
                                pk_eh_cat_dev_, n, HC, D, cfg.rms_norm_eps);
    if (!r.ok()) return r;
    r = linear_op(exec, mtp.w_eh_proj, pk_eh_cat_dev_, pk_h_mtp_dev_, n * HC, use_xmx_upkeep);
    if (!r.ok()) return r;

    // 2. hc_attn mix -> state_->mixed_dev [n, D]
    r = record_hc_mix_small_m(prompt_kv_cl_, exec_nb, mtp.hc_attn, pk_h_mtp_dev_, n,
                              /*with_inject=*/false, /*skip_norm=*/false, use_xmx_upkeep);
    if (!r.ok()) return r;

    // 3. K / V / Indexer-K projections, then cache writes at slots [slot, slot + n)
    // Ticket 53 (v1.4): Skip dead `q.wq` and `q.idx_q_proj` GEMMs.
    r = linear_op(exec_nb, q.wk, state_->mixed_dev, state_->qsa_k_raw_dev, n, use_xmx_upkeep);
    if (!r.ok()) return r;
    r = linear_op(exec_nb, q.wv, state_->mixed_dev, state_->qsa_v_raw_dev, n, use_xmx_upkeep);
    if (!r.ok()) return r;
    r = linear_op(exec_nb, q.idx_k_proj, state_->mixed_dev, state_->qsa_idx_k_raw_dev, n,
                  use_xmx_upkeep);
    if (!r.ok()) return r;
    r = prompt_kv_cl_.append_barrier();
    if (!r.ok()) return r;

    const auto is_nvfp4_kv = [](auto m) constexpr noexcept {
      if constexpr (requires { decltype(m)::NvFp4; }) {
        return m == decltype(m)::NvFp4;
      } else {
        (void)m;
        return false;
      }
    };
    if (mrope_active) {
      vision::fill_rope_pos3(state_->rope(), slot, n, state_->vision_pos3());
      vision::write_pool_pos3(state_->rope(), slot / kpool, (slot + n) / kpool, kpool,
                              state_->vision_pool_pos3());
      r = xe::seq::qsa_prepare_qkv_q8g32_mrope(
          exec, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
          q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
          reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
          reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), nullptr, nullptr, slot, n,
          cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim,
          cfg.qsa_rope_theta, cfg.rms_norm_eps, state_->vision_pos3(), mrope_sec_h, mrope_sec_w);
      if (!r.ok()) return r;
      r = xe::seq::qsa_indexer_update_mrope(
          exec, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm, q.idx_k_norm,
          state_->qsa_idx_q_dev, mtp_qsa_state_.idx_k_raw, mtp_qsa_state_.idx_k_pool, slot, n,
          idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps,
          state_->vision_pos3(), state_->vision_pool_pos3(), mrope_sec_h, mrope_sec_w);
      if (!r.ok()) return r;
    } else {
      if (is_nvfp4_kv(state_->kv_quant_mode())) {
        r = xe::seq::qsa_prepare_qkv_nvfp4(
            exec, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
            q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
            reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
            reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), slot, n,
            cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim,
            cfg.qsa_rope_theta, cfg.rms_norm_eps);
      } else if (state_->kv_quant_mode() == KvQuantMode::Q8G32) {
        r = xe::seq::qsa_prepare_qkv_q8g32(
            exec, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
            q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
            reinterpret_cast<uint8_t*>(mtp_qsa_state_.k_cache),
            reinterpret_cast<uint8_t*>(mtp_qsa_state_.v_cache), nullptr, nullptr, slot, n,
            cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim,
            cfg.qsa_rope_theta, cfg.rms_norm_eps);
      } else {
        r = xe::seq::qsa_prepare_qkv(
            exec, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev, q.q_norm,
            q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev, mtp_qsa_state_.k_cache,
            mtp_qsa_state_.v_cache, nullptr, nullptr, slot, n, cfg.qsa_num_attention_heads,
            cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
            cfg.rms_norm_eps);
      }
      if (!r.ok()) return r;
      r = xe::seq::qsa_indexer_update(exec, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev,
                                      q.idx_q_norm, q.idx_k_norm, state_->qsa_idx_q_dev,
                                      mtp_qsa_state_.idx_k_raw, mtp_qsa_state_.idx_k_pool, slot, n,
                                      idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool,
                                      cfg.rms_norm_eps);
      if (!r.ok()) return r;
    }
    if (mtp_i8_enabled_ && mtp_qsa_state_.idx_k_pool_i8 != nullptr &&
        mtp_qsa_state_.idx_k_pool_scale_fp16 != nullptr) {
      const uint32_t pool_start = slot / kpool;
      const uint32_t num_pools = ((slot + n) / kpool) - pool_start;
      if (num_pools > 0u) {
        r = xe::seq::qsa_indexer_k_pool_i8(exec, mtp_qsa_state_.idx_k_pool,
                                           mtp_qsa_state_.idx_k_pool_i8,
                                           mtp_qsa_state_.idx_k_pool_scale_fp16, pool_start,
                                           num_pools, idx_hd);
        if (!r.ok()) return r;
      }
    }

    r = prompt_kv_cl_.close();
    if (!r.ok()) return r;
    r = prompt_kv_cl_.execute_sync();
    if (!r.ok()) return r;
  }

  mtp_kv_dirty_end_ = std::max(mtp_kv_dirty_end_, plan.slot_lo + plan.rows);
  stats_.decode_kv_upkeep_rows += plan.rows;
  stats_.decode_kv_upkeep_ms +=
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (out_filled != nullptr) *out_filled = true;
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::commit_and_rollback(uint32_t pos0,
                                                 uint32_t M,
                                                 uint32_t accepted_count,
                                                 bool skipped_mtp_draft,
                                                 int32_t mtp_kv_written_override) {
  const auto& cfg = weights_->config();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;

  const uint32_t commit_n = accepted_count + 1u;  // 1 .. M
  const bool need_rollback = (commit_n < M);
  // Ticket 14 + 25: narrow steps in tape mode use the tape; replay mode and wide copy-block steps
  // (M > kMaxVerifyM, verified in place after normalize) use snapshot + replay.
  const bool tape = tape_rows(M);
  auto& sg = cur_slot_graphs();
  CachedGraph& fa_graph = sg.full_accept_graph;
  CachedGraph& rb_graph =
      (rollback_mode_ == MtpRollbackMode::kPingPongTape && !tape) ? sg.wide_rollback_graph
                                                                  : sg.rollback_graph;
  if (tape) {
    patched_rb_ssm_swap_ = ssm_parity_;  // Ticket 14: buffer that holds the pre-verify S for this step
  }
  const uint32_t old_mtp_seq = mtp_seq_len_;
  const uint32_t new_mtp_seq = (pos0 + commit_n > 0u) ? (pos0 + commit_n - 1u) : 0u;

  // Ticket 42: Zero-hole MTP KV upkeep MUST run BEFORE `full_accept_commit` overwrites
  // `h_backbone_last_dev_` (when `skipped_mtp_draft == true`, slot `pos0 - 1` needs the old
  // `h_backbone_last_dev_` paired with `token_history()[pos0]`).
  const bool upkeep_usable = prompt_kv_enabled_ && zero_hole_mtp_kv_enabled_ && cfg_.enabled &&
                             ready_ && prompt_kv_batch_ > 0u && pk_ids_dev_ != nullptr &&
                             pk_eh_cat_dev_ != nullptr && pk_h_mtp_dev_ != nullptr;
  const uint32_t slot_ceiling = std::min(state_->max_seq_len(), mtp_slot_rows_);
  const bool has_written_override = (mtp_kv_written_override >= 0);
  const uint32_t tree_written =
      has_written_override ? static_cast<uint32_t>(mtp_kv_written_override) : 0u;
  uint32_t valid_mtp_end = old_mtp_seq;
  MtpDecodeKvUpkeepPlan upkeep_plan =
      has_written_override
          ? plan_tree_mtp_kv_upkeep(upkeep_usable, pos0, commit_n, old_mtp_seq, tree_written,
                                    /*path_is_branched=*/false, slot_ceiling, &valid_mtp_end)
          : plan_mtp_decode_kv_upkeep(upkeep_usable, zero_hole_mtp_kv_enabled_, skipped_mtp_draft,
                                      pos0, M, accepted_count, old_mtp_seq, slot_ceiling);
  bool upkeep_filled = false;
  if (upkeep_plan.run) {
    auto ur = run_decode_mtp_kv_upkeep(upkeep_plan, &upkeep_filled);
    if (!ur.ok()) {
      zero_hole_mtp_kv_enabled_ = false;
    }
    if (!upkeep_filled && !has_written_override) {
      upkeep_plan = plan_mtp_decode_kv_upkeep(false, false, skipped_mtp_draft, pos0, M,
                                              accepted_count, old_mtp_seq, slot_ceiling);
    }
  }

  // Determine which MTP KV slots must be zeroed so future neural MTP fallback steps never
  // attend to stale KV entries left behind by earlier rejected neural drafts.
  uint32_t extra_dirty_lo = 0u;
  uint32_t extra_dirty_hi = 0u;
  bool zero_skipped = false;
  uint32_t skipped_pos = 0u;

  if (upkeep_filled) {
    // `[upkeep_plan.slot_lo, upkeep_plan.slot_lo + upkeep_plan.rows)` now holds real MTP KV rows;
    // only zero any legacy dirty gap strictly below `upkeep_plan.slot_lo` (normally empty).
    if ((!has_written_override || tree_written == 0u) && old_mtp_seq < upkeep_plan.slot_lo &&
        old_mtp_seq < mtp_kv_dirty_end_) {
      extra_dirty_lo = old_mtp_seq;
      extra_dirty_hi = std::min(upkeep_plan.slot_lo, mtp_kv_dirty_end_);
    }
  } else if (has_written_override) {
    const uint32_t z_lo = (tree_written == 0u) ? old_mtp_seq : valid_mtp_end;
    const uint32_t z_hi = new_mtp_seq;
    if (z_hi > z_lo) {
      extra_dirty_lo = z_lo;
      extra_dirty_hi = z_hi;
      if (!need_rollback && extra_dirty_lo < extra_dirty_hi) {
        zero_skipped = true;
        skipped_pos = extra_dirty_lo;
        extra_dirty_lo++;
      }
    }
  } else if (!skipped_mtp_draft) {
    zero_skipped = upkeep_plan.zero_skipped_in_commit;
    skipped_pos = upkeep_plan.zero_skipped_pos;
  } else if (old_mtp_seq < mtp_kv_dirty_end_ && new_mtp_seq > old_mtp_seq) {
    extra_dirty_lo = old_mtp_seq;
    extra_dirty_hi = std::min(new_mtp_seq, mtp_kv_dirty_end_);
    if (!need_rollback && extra_dirty_lo < extra_dirty_hi) {
      // Piggyback the first dirty slot onto the primary full-accept commit dispatch.
      zero_skipped = true;
      skipped_pos = extra_dirty_lo;
      extra_dirty_lo++;
    }
  }

  const uint32_t commit_kpool =
      (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;
  const bool commit_i8_ok = mtp_i8_enabled_ && mtp_qsa_state_.idx_k_pool_i8 != nullptr &&
                            mtp_qsa_state_.idx_k_pool_scale_fp16 != nullptr;
  auto set_commit_patches = [&](uint32_t accepted, bool zero, uint32_t skipped) {
    patched_commit_accepted_ = accepted;
    patched_commit_zero_flag_ = zero ? 1u : 0u;
    patched_commit_skipped_pos_ = skipped;
    const bool zero_pool = commit_i8_ok && zero && commit_kpool > 0u &&
                           (skipped % commit_kpool) == (commit_kpool - 1u);
    patched_commit_i8_pool_ = zero_pool ? (skipped / commit_kpool) : 0u;
    patched_commit_i8_num_ = zero_pool ? 1u : 0u;
  };

  // Fast path: full acceptance (`!need_rollback`) via pre-recorded mutable 1-dispatch commit!
  // Atomically copies `res_hc[accepted_count]` -> `h_backbone_last_dev_` AND zeroes any skipped
  // MTP QSA KV + Indexer slot (0 rebuilds, 0 extra `zero_device` syncs!).
  if (!need_rollback && fa_graph.recorded && fa_graph.cl.is_mutable()) {
    set_commit_patches(accepted_count, zero_skipped, skipped_pos);
    auto r = fa_graph.cl.commit_mutable_updates();
    if (!r.ok()) return r;
    r = fa_graph.cl.execute_sync();
    if (!r.ok()) return r;
  } else if (need_rollback && rb_graph.recorded && rb_graph.cl.is_mutable()) {
    stats_.total_rollbacks++;
    set_commit_patches(accepted_count, false, 0u);
    patched_rb_commit_n_ = commit_n;

    auto r = rb_graph.cl.commit_mutable_updates();
    if (!r.ok()) return r;
    r = rb_graph.cl.execute_sync();
    if (!r.ok()) return r;
  } else {
    auto r = rollback_cl_.reset();
    if (!r.ok()) return r;

    xe::XeExecContext exec{};
    exec.ctx = ctx_;
    exec.modules = modules_;
    exec.cmd_list = rollback_cl_.raw_cmd_list();
    exec.auto_barrier = true;

    const uint32_t qsa_kvdim = cfg.qsa_num_kv_heads * cfg.qsa_head_dim;
    const uint32_t idx_hd = weights_->indexer_head_dim();
    const uint32_t kpool = (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;

    const uint32_t mtp_kv_u16 = static_cast<uint32_t>(mtp_kv_row_bytes_ / sizeof(uint16_t));
    r = xe::mtp::full_accept_commit(exec, state_->res_hc_dev, h_backbone_last_dev_, accepted_count,
                                    FLAT, mtp_qsa_state_.k_cache, mtp_qsa_state_.v_cache,
                                    mtp_qsa_state_.idx_k_raw, mtp_qsa_state_.idx_k_pool,
                                    zero_skipped ? 1u : 0u, skipped_pos, mtp_kv_u16, idx_hd, kpool);
    (void)qsa_kvdim;
    if (!r.ok()) return r;
    if (mtp_i8_enabled_ && mtp_qsa_state_.idx_k_pool_i8 != nullptr &&
        mtp_qsa_state_.idx_k_pool_scale_fp16 != nullptr && zero_skipped && kpool > 0u &&
        (skipped_pos % kpool) == (kpool - 1u)) {
      r = xe::seq::qsa_indexer_k_pool_i8(exec, mtp_qsa_state_.idx_k_pool,
                                         mtp_qsa_state_.idx_k_pool_i8,
                                         mtp_qsa_state_.idx_k_pool_scale_fp16,
                                         skipped_pos / kpool, 1u, idx_hd);
      if (!r.ok()) return r;
    }

    if (need_rollback && tape) {
      stats_.total_rollbacks++;
      r = append_tape_rollback(rollback_cl_, exec, /*as_graph=*/false, commit_n, ssm_parity_);
      if (!r.ok()) return r;
    } else if (need_rollback) {
      stats_.total_rollbacks++;

      // 1. Restore pre-verify recurrent arena snapshot (DeltaNet S + conv1d + Engram conv1d)
      if ((state_->recurrent_arena_bytes() & 15ULL) == 0ULL) {
        r = xe::mtp::copy_f4(exec, state_->recurrent_arena_dev(), recurrent_snapshot_dev_,
                             state_->recurrent_arena_bytes());
        if (!r.ok()) return r;
      } else {
        r = rollback_cl_.append_memcpy(state_->recurrent_arena_dev(), recurrent_snapshot_dev_,
                                       state_->recurrent_arena_bytes());
        if (!r.ok()) return r;
        r = rollback_cl_.append_barrier();
        if (!r.ok()) return r;
      }

      // 2. Replay ONLY the `commit_n` accepted tokens' lightweight recurrent state updates
      xe::XeExecContext rb_nb = exec;
      rb_nb.auto_barrier = false;
      for (uint32_t l = 0; l < L; ++l) {
        if (!weights_->layers()[l].is_qsa) {
          auto& dns = state_->deltanet_states()[l];
          const auto& sl = saved_dn_slices_[l];
          r = xe::mtp::conv1d_state_advance(rb_nb, sl.qkv_dev, sl.qkv_stride, dns.conv_state,
                                            saved_dn_conv_pos_[l], 3u, commit_n, dn_cch);
          if (!r.ok()) return r;
        }
      }
      if (use_ple_) {
        const uint32_t ple_hist =
            (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;
        r = xe::mtp::conv1d_state_advance(rb_nb, saved_engram_normed_dev_, FLAT,
                                          state_->engram_conv_state(), saved_engram_conv_pos_,
                                          ple_hist, commit_n, FLAT);
        if (!r.ok()) return r;
      }
      r = rollback_cl_.append_barrier();
      if (!r.ok()) return r;

      const uint32_t ssm_elems_ng =
          cfg.deltanet_num_v_heads * cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim;
      for (uint32_t l = 0; l < L; ++l) {
        if (!weights_->layers()[l].is_qsa) {
          auto& dns = state_->deltanet_states()[l];
          const auto& sl = saved_dn_slices_[l];
          if (state_->deltanet_state_bf16() && dns.ssm_state_bf16 != nullptr) {
            r = xe::seq::deltanet_bf16_convert_to_f32(exec, dns.ssm_state_bf16,
                                                      state_->dn_ssm_f32_scratch_dev, ssm_elems_ng);
            if (!r.ok()) return r;
            r = xe::seq::deltanet_recurrent(exec, sl.k_dev, sl.k_dev, sl.v_dev, sl.gd_dev,
                                            sl.beta_dev, state_->dn_ssm_f32_scratch_dev,
                                            state_->dn_o_dev, commit_n, cfg.deltanet_num_k_heads,
                                            cfg.deltanet_head_k_dim, cfg.deltanet_num_v_heads,
                                            cfg.deltanet_head_v_dim, /*allow_chunkwise=*/false);
            if (!r.ok()) return r;
            r = xe::seq::deltanet_bf16_convert_from_f32(exec, state_->dn_ssm_f32_scratch_dev,
                                                        dns.ssm_state_bf16, ssm_elems_ng);
            if (!r.ok()) return r;
          } else {
            r = xe::seq::deltanet_recurrent(exec, sl.k_dev, sl.k_dev, sl.v_dev, sl.gd_dev,
                                            sl.beta_dev, dns.ssm_state, state_->dn_o_dev, commit_n,
                                            cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
                                            cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim,
                                            /*allow_chunkwise=*/false);
            if (!r.ok()) return r;
          }
        }
      }
    }

    r = rollback_cl_.close();
    if (!r.ok()) return r;
    r = rollback_cl_.execute_sync();
    if (!r.ok()) return r;
  }

  // Zero any remaining previously-dirtied MTP KV slots skipped by a lookup-only step.
  // Reuses pre-recorded mutable `fa_graph` (0 heap allocs; only runs when a prior
  // neural draft rejected and left stale slots ahead of `old_mtp_seq`).
  if (extra_dirty_lo < extra_dirty_hi) {
    if (fa_graph.recorded && fa_graph.cl.is_mutable()) {
      for (uint32_t s = extra_dirty_lo; s < extra_dirty_hi; ++s) {
        set_commit_patches(accepted_count, true, s);
        auto r = fa_graph.cl.commit_mutable_updates();
        if (!r.ok()) return r;
        r = fa_graph.cl.execute_sync();
        if (!r.ok()) return r;
      }
    } else {
      const uint32_t qsa_kvdim = cfg.qsa_num_kv_heads * cfg.qsa_head_dim;
      const uint32_t idx_hd = weights_->indexer_head_dim();
      const uint32_t kpool = (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;
      auto r = rollback_cl_.reset();
      if (!r.ok()) return r;
      xe::XeExecContext exec{};
      exec.ctx = ctx_;
      exec.modules = modules_;
      exec.cmd_list = rollback_cl_.raw_cmd_list();
      exec.auto_barrier = true;
      const uint32_t mtp_kv_u16 = static_cast<uint32_t>(mtp_kv_row_bytes_ / sizeof(uint16_t));
      (void)qsa_kvdim;
      for (uint32_t s = extra_dirty_lo; s < extra_dirty_hi; ++s) {
        r = xe::mtp::full_accept_commit(exec, state_->res_hc_dev, h_backbone_last_dev_,
                                        accepted_count, FLAT, mtp_qsa_state_.k_cache,
                                        mtp_qsa_state_.v_cache, mtp_qsa_state_.idx_k_raw,
                                        mtp_qsa_state_.idx_k_pool, 1u, s, mtp_kv_u16, idx_hd, kpool);
        if (!r.ok()) return r;
        if (mtp_i8_enabled_ && mtp_qsa_state_.idx_k_pool_i8 != nullptr &&
            mtp_qsa_state_.idx_k_pool_scale_fp16 != nullptr && kpool > 0u &&
            (s % kpool) == (kpool - 1u)) {
          r = xe::seq::qsa_indexer_k_pool_i8(exec, mtp_qsa_state_.idx_k_pool,
                                             mtp_qsa_state_.idx_k_pool_i8,
                                             mtp_qsa_state_.idx_k_pool_scale_fp16, s / kpool, 1u,
                                             idx_hd);
          if (!r.ok()) return r;
        }
      }
      r = rollback_cl_.close();
      if (!r.ok()) return r;
      r = rollback_cl_.execute_sync();
      if (!r.ok()) return r;
    }
  }

  // Atomic host-side pointer rewind/advance only after all GPU dispatches succeed (§2.5).
  if (need_rollback) {
    for (uint32_t l = 0; l < L; ++l) {
      if (!weights_->layers()[l].is_qsa) {
        state_->deltanet_states()[l].conv_pos = (saved_dn_conv_pos_[l] + commit_n) % 3u;
      }
    }
    if (use_ple_) {
      const uint32_t ple_hist =
          (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;
      state_->engram_conv_pos() = (saved_engram_conv_pos_ + commit_n) % ple_hist;
    }
  }
  state_->set_seq_len(pos0 + commit_n);
  if (state_->qsa_indexer_i8_enabled() && weights_->indexer_n_heads() == 4u &&
      weights_->indexer_head_dim() == 128u) {
    const uint32_t i8_kpool =
        (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;
    auto& built = state_->qsa_i8_built_pools();
    const uint32_t pool_end = (pos0 + commit_n) / i8_kpool;
    for (size_t l = 0; l < built.size(); ++l) built[l] = pool_end;
  }
  state_->token_history().resize(pos0 + commit_n);
  mtp_seq_len_ = new_mtp_seq;
  // v1.6 T07: clamp the MTP INT8 built-pool watermark to the committed MTP slot count.
  if (mtp_i8_enabled_) {
    const uint32_t mtp_kpool =
        (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;
    const uint32_t cap_pools = new_mtp_seq / mtp_kpool;
    if (mtp_i8_built_pools_ > cap_pools) mtp_i8_built_pools_ = cap_pools;
  }

  // Ticket 14 tape mode: the authoritative S now lives in the buffer the verify step (full accept)
  // or the rejection rewind wrote. Pure host-side pointer flip: no copy, no dispatch. A wide step
  // in tape mode verified and rolled back in place in the (normalized) state arena: no flip.
  if (tape) {
    ssm_parity_ ^= 1u;
  }
  return Result<void>::Ok();
}


Result<void> Qwen4MtpRunner::flush_lazy_deltanet_commit() {
  if (!lazy_dn_state_.has_pending()) {
    return Result<void>::Ok();
  }
#ifndef ARCJET_ENABLE_GPU
  lazy_dn_state_.mark_flushed();
  return Result<void>::Ok();
#else
  if (!allocator_ || !state_ || !ctx_ || !weights_) {
    lazy_dn_state_.mark_flushed();
    return Result<void>::Ok();
  }
  const auto& cfg = weights_->config();
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t slot = lazy_dn_state_.pending_slot & 1u;
  const uint32_t commit_n = lazy_dn_state_.pending_commit_n;
  const uint32_t path_lo = lazy_dn_state_.pending_path_lo;
  const uint32_t path_hi = lazy_dn_state_.pending_path_hi;

  auto r = rollback_cl_.reset();
  if (!r.ok()) return r;
  xe::XeExecContext exec_nb{};
  exec_nb.ctx = ctx_;
  exec_nb.modules = modules_;
  exec_nb.cmd_list = rollback_cl_.raw_cmd_list();
  exec_nb.auto_barrier = false;

  for (uint32_t l = 0u; l < L; ++l) {
    if (weights_->layers()[l].is_qsa) continue;
    auto& dns = state_->deltanet_states()[l];
    const float* k_dev =
        (l < saved_dn_k_slots_[slot].size() && saved_dn_k_slots_[slot][l] != nullptr)
            ? saved_dn_k_slots_[slot][l]
            : saved_dn_slices_[l].k_dev;
    const float* td_dev =
        (l < tape_delta_slots_[slot].size() && tape_delta_slots_[slot][l] != nullptr)
            ? tape_delta_slots_[slot][l]
            : tape_delta_layer_[l];
    const float* tc_dev =
        (l < tape_decay_slots_[slot].size() && tape_decay_slots_[slot][l] != nullptr)
            ? tape_decay_slots_[slot][l]
            : tape_decay_layer_[l];
    r = xe::seq::flush_lazy_deltanet_commit(
        exec_nb, k_dev, td_dev, tc_dev, dns.ssm_state,
        (l < ssm_shadow_layer_.size()) ? ssm_shadow_layer_[l] : nullptr, ssm_parity_, path_lo,
        path_hi, commit_n, cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
        cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim);
    if (!r.ok()) return r;
  }
  r = rollback_cl_.append_barrier();
  if (!r.ok()) return r;
  r = rollback_cl_.close();
  if (!r.ok()) return r;
  r = rollback_cl_.execute_sync();
  if (!r.ok()) return r;

  lazy_dn_state_.mark_flushed();
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::record_verify_tree_graph(runtime::PreRecordedCmdList& cl,
                                                      uint32_t B,
                                                      bool qsa_skip_active,
                                                      bool skip_idx_k,
                                                      uint32_t active_tape_slot,
                                                      uint32_t prev_tape_slot,
                                                      VerifyReadoutMode readout_mode,
                                                      float sample_temperature,
                                                      float sample_top_p,
                                                      float sample_min_p,
                                                      uint32_t l_begin,
                                                      uint32_t l_end,
                                                      bool run_embed,
                                                      bool run_head,
                                                      bool capture_eagle3_taps,
                                                      TreeVerifyPhase phase,
                                                      bool fuse_hetero_cpu_out,
                                                      runtime::GpuTimestampProfiler* profiler,
                                                      std::vector<uint32_t>* ts_slots,
                                                      std::vector<uint8_t>* ts_tags) {
#ifndef ARCJET_ENABLE_GPU
  (void)cl; (void)B; (void)qsa_skip_active; (void)skip_idx_k;
  (void)active_tape_slot; (void)prev_tape_slot; (void)readout_mode;
  (void)sample_temperature; (void)sample_top_p; (void)sample_min_p;
  (void)l_begin; (void)l_end; (void)run_embed; (void)run_head; (void)capture_eagle3_taps;
  (void)phase; (void)fuse_hetero_cpu_out; (void)profiler; (void)ts_slots; (void)ts_tags;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const auto& cfg = weights_->config();
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t eff_l_end = (l_end == 0u || l_end > L) ? L : l_end;
  const uint32_t V = cfg.vocab_size;
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t idx_nh = weights_->indexer_n_heads();
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t ple_dim = weights_->ple_embed_dim();
  const uint32_t cur_slot = active_tape_slot & 1u;
  const uint32_t prev_slot = prev_tape_slot & 1u;
  // v1.8 Review 1 (#4, #5): Strictly enforce Q8G32 KV cache and non-aliasing tape slots!
  if (state_->kv_quant_mode() != KvQuantMode::Q8G32) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "record_verify_tree_graph requires KvQuantMode::Q8G32");
  }
  if (cur_slot == prev_slot) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "record_verify_tree_graph: active_tape_slot aliases prev_tape_slot");
  }
  const bool can_fuse_combine_norm = ((D & 3u) == 0u && D <= 2048u);
  const xe::mtp::VerifyDispatchOptions dispatch_opts = xe::mtp::verify_dispatch_options_from_env();

  enum TreeVerifyStage : uint8_t {
    kTvUploadEmbed = 0,
    kTvEngram = 1,
    kTvHcAttn = 2,
    kTvDnProj = 3,
    kTvDnConvNorm = 4,
    kTvDnTreeWy = 5,
    kTvDnOut = 6,
    kTvQsaProj = 7,
    kTvQsaSeq = 8,
    kTvQsaOut = 9,
    kTvHcFfn = 10,
    kTvMoeRouter = 11,
    kTvMoeEu = 12,
    kTvMoeShared = 13,
    kTvHcCombine = 14,
    kTvHcHead = 15,
    kTvLmHead = 16,
    kTvArgmax = 17,
    kTvCount = 18
  };

  auto r = cl.reset();
  if (!r.ok()) return r;
  if (cl.is_mutable()) {
    const uint32_t rec_layers = (eff_l_end > l_begin) ? (eff_l_end - l_begin) : 0u;
    // Cold Review minor fix: TreeWY registers ~18-26 patches per layer across DN+QSA+Engram.
    cl.reserve_mutable_patches(static_cast<size_t>(rec_layers) * 64u + 32u);
  }

  xe::XeExecContext exec{};
  exec.ctx = ctx_;
  exec.modules = modules_;
  exec.cmd_list = cl.raw_cmd_list();
  exec.auto_barrier = true;

  xe::XeExecContext exec_nb = exec;
  exec_nb.auto_barrier = false;

  auto vlin = [&](const xe::QuantMatrixView& W, const float* A, float* C,
                  bool is_router = false) -> Result<void> {
    return verify_linear_op(exec_nb, W, A, C, B, is_router, dispatch_opts);
  };

  uint32_t ts_cursor = 0u;
  auto mark_ts = [&](uint8_t tag) -> Result<void> {
    if (!profiler || !profiler->is_initialized() || !ts_slots || !ts_tags ||
        ts_cursor >= profiler->max_slots()) {
      return Result<void>::Ok();
    }
    auto tr = cl.append_write_global_timestamp(profiler->slot_ptr(ts_cursor));
    if (!tr.ok()) return tr;
    ts_slots->push_back(ts_cursor++);
    ts_tags->push_back(tag);
    return Result<void>::Ok();
  };

  if (run_embed) {
    r = mark_ts(kTvUploadEmbed);
    if (!r.ok()) return r;
    // Upload B candidate tree tokens (no 63 MiB recurrent snapshot copy under TreeWY!).
    r = cl.append_memcpy(state_->token_ids_dev, state_->token_ids_host(),
                         static_cast<size_t>(B) * sizeof(uint32_t));
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;

    r = xe::gemv::embed_lookup_f32(exec_nb, weights_->tok_embd(), state_->token_ids_dev, B,
                                   state_->tok_emb_dev);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    r = xe::seq::hc_init(exec_nb, state_->tok_emb_dev, state_->res_hc_dev, B, HC, D);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  }

  xe::seq::TreeTopologyPacked topo{};
  for (uint32_t k = 0u; k < 8u; ++k) topo.anc_packed[k] = patched_tree_anc_[k];
  topo.parent_lo = patched_tree_parent_lo_;
  topo.parent_hi = patched_tree_parent_hi_;

  xe::seq::DeltaNetTreeWyLazyMutArgs dn_mut{};
  xe::seq::QsaTreeMutArgs qsa_mut{};
  if (cl.is_mutable()) {
    dn_mut.user = &cl;
    dn_mut.next_cmd_id = &cmdlist_next_id_cb;
    dn_mut.register_u32 = &cmdlist_reg_u32_cb;
    dn_mut.swap_ptr = &patched_verify_ssm_swap_;
    dn_mut.b_ptr = &patched_tree_b_;
    for (uint32_t k = 0u; k < 8u; ++k) dn_mut.anc_packed_ptrs[k] = &patched_tree_anc_[k];
    dn_mut.parent_lo_ptr = &patched_tree_parent_lo_;
    dn_mut.parent_hi_ptr = &patched_tree_parent_hi_;
    dn_mut.prev_path_lo_ptr = &patched_tree_prev_path_lo_;
    dn_mut.prev_path_hi_ptr = &patched_tree_prev_path_hi_;
    dn_mut.prev_commit_n_ptr = &patched_tree_prev_commit_n_;

    qsa_mut.user = &cl;
    qsa_mut.next_cmd_id = &cmdlist_next_id_cb;
    qsa_mut.register_u32 = &cmdlist_reg_u32_cb;
    qsa_mut.pos0_ptr = &patched_verify_pos0_;
    qsa_mut.b_ptr = &patched_tree_b_;
    qsa_mut.use_compact_ptr = &patched_tree_use_compact_;
    for (uint32_t k = 0u; k < 8u; ++k) qsa_mut.anc_packed_ptrs[k] = &patched_tree_anc_[k];
  }

  bool prev_fused_next_norm = false;
  for (uint32_t l = l_begin; l < eff_l_end; ++l) {
    const auto& lw = weights_->layers()[l];

    if (phase != TreeVerifyPhase::kPostMoe) {
    // v1.8 perf-boost: Fold previous layer's CPU partial-MoE H2D + hc_combine (and next-layer
    // RMSNorm when eligible, or EAGLE-3 tap capture on tap layers) directly into pre_moe_cl[l]!
    if (fuse_hetero_cpu_out && l > 0u && hetero_cpu_out_host_ != nullptr) {
      r = cl.append_memcpy(state_->moe_out_dev, hetero_cpu_out_host_,
                           static_cast<size_t>(B) * D * sizeof(float));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      const uint32_t prev_l = l - 1u;
      const bool prev_is_tap =
          capture_eagle3_taps && eagle3_tap_res_hc_host_ != nullptr &&
          (prev_l == eagle3_tap_layers_[0] || prev_l == eagle3_tap_layers_[1] ||
           prev_l == eagle3_tap_layers_[2]);
      const bool can_fuse_prev_norm =
          can_fuse_combine_norm && !prev_is_tap && !(use_ple_ && l == cfg.ple_layer_id);
      if (can_fuse_prev_norm) {
        r = launch_hc_combine_rms_norm_f4(exec_nb, modules_, state_->res_hc_dev,
                                          state_->moe_out_dev, state_->inject_dev,
                                          lw.hc_attn.w_norm, state_->x_norm_dev, B, HC, D,
                                          cfg.rms_norm_eps);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
        prev_fused_next_norm = true;
      } else {
        r = xe::seq::hc_combine(exec_nb, state_->res_hc_dev, state_->moe_out_dev,
                                state_->inject_dev, B, HC, D);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
        prev_fused_next_norm = false;
        if (prev_is_tap) {
          for (uint32_t ti = 0u; ti < 3u; ++ti) {
            if (prev_l == eagle3_tap_layers_[ti]) {
              float* dst_tap = eagle3_tap_res_hc_host_ +
                               static_cast<size_t>(ti) * xe::seq::kDeltaNetTapeMaxRows * FLAT;
              r = cl.append_memcpy(dst_tap, state_->res_hc_dev,
                                   static_cast<size_t>(B) * FLAT * sizeof(float));
              if (!r.ok()) return r;
              r = cl.append_barrier();
              if (!r.ok()) return r;
            }
          }
        }
      }
    }
    // Dynamic PLE (Engram) tree injection at ArcjetModelConfig::ple_layer_id (never hardcoded!).
    if (use_ple_ && l == cfg.ple_layer_id) {
      r = mark_ts(kTvEngram);
      if (!r.ok()) return r;
      r = cl.append_wait_event(verify_engram_event_);
      if (!r.ok()) return r;
      r = cl.append_memcpy(state_->ple_emb_dev, state_->engram_emb_host(),
                           static_cast<size_t>(B) * ple_dim * sizeof(float));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      const auto& pw = weights_->ple();
      r = vlin(pw.w_key, state_->ple_emb_dev, state_->ple_key_dev);
      if (!r.ok()) return r;
      r = vlin(pw.w_value, state_->ple_emb_dev, state_->ple_val_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      float* normed = state_->ple_scratch_dev;
      float* gate_scalars = state_->ple_scratch_dev + static_cast<size_t>(B) * FLAT;
      {
        auto kres = modules_->get_kernel(kModEngram, "engram_fused_gate_norm_f4_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        float* null_f = nullptr;
        const uint32_t dim4 = D >> 2;
        uint32_t a = 0;
        r = ze_set_arg(k, a++, state_->res_hc_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->ple_key_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, state_->ple_val_dev); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, pw.w_norm_key); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, pw.w_norm_query); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, pw.w_norm_conv); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, normed); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, gate_scalars); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_f); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, B); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, HC); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, dim4); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, cfg.rms_norm_eps); if (!r.ok()) return r;
        r = ze_launch_1d(exec_nb, k, B * HC, 128u);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
      {
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = xe::seq::engram_dilated_conv_add_tree(
            exec_nb, state_->res_hc_dev, state_->ple_val_dev, gate_scalars, normed, pw.w_conv,
            state_->engram_conv_state(), nullptr, patched_verify_ple_conv_pos_, B, HC, D,
            patched_tree_parent_lo_, patched_tree_parent_hi_);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_verify_ple_conv_pos_);
          if (!r.ok()) return r;
          r = cl.register_mutable_u32_arg(cmd_id, 11u, &patched_tree_parent_lo_);
          if (!r.ok()) return r;
          r = cl.register_mutable_u32_arg(cmd_id, 12u, &patched_tree_parent_hi_);
          if (!r.ok()) return r;
        }
      }
      r = cl.append_memcpy(saved_engram_normed_dev_, normed,
                           static_cast<size_t>(B) * FLAT * sizeof(float));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = false;
    }

    r = mark_ts(kTvHcAttn);
    if (!r.ok()) return r;
    r = record_hc_mix_small_m(cl, exec_nb, lw.hc_attn, state_->res_hc_dev, B,
                              /*with_inject=*/true, /*skip_norm=*/prev_fused_next_norm,
                              /*use_xmx_wide=*/false, &dispatch_opts);
    if (!r.ok()) return r;
    prev_fused_next_norm = false;

    if (dflash2_attached_ && dflash2_verify_taps_dev_ != nullptr &&
        B <= kDflash2MaxVerifyTapRows) {
      uint32_t tap_slot = 0u;
      if (dflash2_tap_slot_for_attention_layer(l, &tap_slot)) {
        r = cl.append_memcpy(
            dflash2_verify_taps_dev_ +
                static_cast<size_t>(tap_slot) * kDflash2MaxVerifyTapRows * D,
            state_->mixed_dev, static_cast<size_t>(B) * D * sizeof(float));
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
    }

    if (!lw.is_qsa) {
      const auto& dn = lw.deltanet;
      auto& dns = state_->deltanet_states()[l];
      auto& sl = saved_dn_slices_[l];
      uint32_t qkv_stride = dn_cch;
      const float* z_ptr = state_->dn_qkvz_dev;
      uint32_t z_off = dn_cch;
      uint32_t z_stride = dn_cch + dn_vdim;

      r = mark_ts(kTvDnProj);
      if (!r.ok()) return r;
      if (dn.fused_qkvz) {
        r = vlin(dn.w_qkvz, state_->mixed_dev, state_->dn_qkvz_dev);
        if (!r.ok()) return r;
        qkv_stride = dn_cch + dn_vdim;
      } else {
        r = vlin(dn.w_qkv, state_->mixed_dev, state_->dn_qkvz_dev);
        if (!r.ok()) return r;
        float* z_dst = state_->dn_qkvz_dev + static_cast<size_t>(B) * dn_cch;
        r = vlin(dn.w_z, state_->mixed_dev, z_dst);
        if (!r.ok()) return r;
        qkv_stride = dn_cch;
        z_ptr = z_dst;
        z_off = 0u;
        z_stride = dn_vdim;
      }
      if (!dn.fused_ba) {
        return Result<void>::Err(ErrorCode::UNSUPPORTED, "split ssm_beta/ssm_alpha not wired");
      }
      r = vlin(dn.w_beta_alpha, state_->mixed_dev, state_->dn_ba_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = mark_ts(kTvDnConvNorm);
      if (!r.ok()) return r;
      r = xe::seq::deltanet_prep_gates(exec_nb, state_->dn_ba_dev, dn.dt_bias, dn.ssm_a,
                                       state_->dn_gd_dev, state_->dn_beta_dev, nullptr, B,
                                       cfg.deltanet_num_v_heads, 0u, cfg.deltanet_num_v_heads,
                                       2u * cfg.deltanet_num_v_heads);
      if (!r.ok()) return r;
      {
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = xe::seq::causal_conv1d_silu_tree(
            exec_nb, state_->dn_qkvz_dev, qkv_stride, dn.w_conv, nullptr, state_->dn_conv_silu_dev,
            dns.conv_state, patched_verify_dn_conv_pos_[l], B, dn_cch, patched_tree_parent_lo_,
            patched_tree_parent_hi_);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_verify_dn_conv_pos_[l]);
          if (!r.ok()) return r;
          r = cl.register_mutable_u32_arg(cmd_id, 9u, &patched_tree_parent_lo_);
          if (!r.ok()) return r;
          r = cl.register_mutable_u32_arg(cmd_id, 10u, &patched_tree_parent_hi_);
          if (!r.ok()) return r;
        }
      }
      r = cl.append_memcpy(sl.qkv_dev, state_->dn_qkvz_dev,
                           static_cast<size_t>(B) * qkv_stride * sizeof(float));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = xe::seq::deltanet_split_l2_norm(exec_nb, state_->dn_conv_silu_dev, state_->dn_q_dev,
                                          state_->dn_k_dev, state_->dn_v_dev, B,
                                          cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
                                          cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim,
                                          cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      float* cur_k_dev =
          (l < saved_dn_k_slots_[cur_slot].size() && saved_dn_k_slots_[cur_slot][l] != nullptr)
              ? saved_dn_k_slots_[cur_slot][l]
              : sl.k_dev;
      const float* prev_k_dev =
          (l < saved_dn_k_slots_[prev_slot].size() && saved_dn_k_slots_[prev_slot][l] != nullptr)
              ? saved_dn_k_slots_[prev_slot][l]
              : sl.k_dev;
      float* cur_td = (l < tape_delta_slots_[cur_slot].size()) ? tape_delta_slots_[cur_slot][l] : nullptr;
      float* cur_tc = (l < tape_decay_slots_[cur_slot].size()) ? tape_decay_slots_[cur_slot][l] : nullptr;
      const float* prev_td = (l < tape_delta_slots_[prev_slot].size()) ? tape_delta_slots_[prev_slot][l] : nullptr;
      const float* prev_tc = (l < tape_decay_slots_[prev_slot].size()) ? tape_decay_slots_[prev_slot][l] : nullptr;
      if (cur_td == nullptr || cur_tc == nullptr || prev_td == nullptr || prev_tc == nullptr ||
          cur_tc == prev_tc) {
        return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                                 "record_verify_tree_graph: missing or aliasing DeltaNet tape slots");
      }

      r = mark_ts(kTvDnTreeWy);
      if (!r.ok()) return r;
      r = cl.append_memcpy(cur_k_dev, state_->dn_k_dev,
                           static_cast<size_t>(B) * dn_kdim * sizeof(float));
      if (!r.ok()) return r;
      r = xe::seq::deltanet_tree_wy_lazy(
          exec_nb, state_->dn_q_dev, state_->dn_k_dev, state_->dn_v_dev, state_->dn_gd_dev,
          state_->dn_beta_dev, dns.ssm_state,
          (l < ssm_shadow_layer_.size()) ? ssm_shadow_layer_[l] : nullptr, patched_verify_ssm_swap_,
          state_->dn_o_dev, B, cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
          cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim, cur_td, cur_tc, topo, prev_k_dev,
          prev_td, prev_tc, patched_tree_prev_path_lo_, patched_tree_prev_path_hi_,
          patched_tree_prev_commit_n_, cl.is_mutable() ? &dn_mut : nullptr);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = mark_ts(kTvDnOut);
      if (!r.ok()) return r;
      r = xe::seq::deltanet_norm_gated(exec_nb, state_->dn_o_dev, dn.ssm_norm, z_ptr, z_off,
                                       z_stride, state_->dn_onorm_dev, B, cfg.deltanet_num_v_heads,
                                       cfg.deltanet_head_v_dim, cfg.rms_norm_eps,
                                       deltanet_sigmoid_gate_);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = vlin(dn.w_out, state_->dn_onorm_dev, state_->y_sub_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    } else {
      const auto& q = lw.qsa;
      auto& qs = state_->qsa_states()[l];

      r = mark_ts(kTvQsaProj);
      if (!r.ok()) return r;
      r = vlin(q.wq, state_->mixed_dev, state_->qsa_qg_raw_dev);
      if (!r.ok()) return r;
      r = vlin(q.wk, state_->mixed_dev, state_->qsa_k_raw_dev);
      if (!r.ok()) return r;
      r = vlin(q.wv, state_->mixed_dev, state_->qsa_v_raw_dev);
      if (!r.ok()) return r;
      // Exact lossless QSA_SKIP: omit idx_q_proj when pos0 + B <= budget, and omit idx_k_proj
      // too when max_seq_len <= budget.
      if (!qsa_skip_active) {
        r = vlin(q.idx_q_proj, state_->mixed_dev, state_->qsa_idx_q_raw_dev);
        if (!r.ok()) return r;
      }
      if (!skip_idx_k) {
        r = vlin(q.idx_k_proj, state_->mixed_dev, state_->qsa_idx_k_raw_dev);
        if (!r.ok()) return r;
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;

      // v1.8 Review 1 (#5): Tree-depth-aware QSA QKV prep (RoPE at pos0 + depth(node), NOT pos0+t!
      // Mutable pos0 at arg 11 and anc_packed[0..7] at args 19..26).
      r = mark_ts(kTvQsaSeq);
      if (!r.ok()) return r;
      {
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = xe::seq::qsa_prepare_qkv_tree_q8g32(
            exec_nb, state_->qsa_qg_raw_dev, state_->qsa_k_raw_dev, state_->qsa_v_raw_dev,
            q.q_norm, q.k_norm, state_->qsa_q_dev, state_->qsa_gate_dev,
            reinterpret_cast<uint8_t*>(qs.k_cache), reinterpret_cast<uint8_t*>(qs.v_cache),
            nullptr, nullptr, patched_verify_pos0_, B, cfg.qsa_num_attention_heads,
            cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.qsa_rotary_dim, cfg.qsa_rope_theta,
            cfg.rms_norm_eps, topo.anc_packed);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 11u, &patched_verify_pos0_);
          if (!r.ok()) return r;
          for (uint32_t k = 0u; k < 8u; ++k) {
            r = cl.register_mutable_u32_arg(cmd_id, 19u + k, &patched_tree_anc_[k]);
            if (!r.ok()) return r;
          }
        }
      }

      if (!skip_idx_k) {
        // Tree-depth-aware indexer Q + raw K write (RoPE at pos0 + depth(node); mutable pos0 at
        // arg 5 and anc_packed[0..7] at args 12..19).
        uint64_t cmd_id = 0;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          cmd_id = cid.value();
        }
        r = xe::seq::qsa_indexer_q_kraw_tree(
            exec_nb, state_->qsa_idx_q_raw_dev, state_->qsa_idx_k_raw_dev, q.idx_q_norm,
            state_->qsa_idx_q_dev, qs.idx_k_raw, patched_verify_pos0_, B, idx_nh, idx_hd,
            cfg.qsa_rotary_dim, cfg.qsa_rope_theta, cfg.rms_norm_eps, topo.anc_packed);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(cmd_id, 5u, &patched_verify_pos0_);
          if (!r.ok()) return r;
          for (uint32_t k = 0u; k < 8u; ++k) {
            r = cl.register_mutable_u32_arg(cmd_id, 12u + k, &patched_tree_anc_[k]);
            if (!r.ok()) return r;
          }
        }
      }
      r = cl.append_barrier();
      if (!r.ok()) return r;

      if (!qsa_skip_active) {
        if (qs.idx_k_pool_i8 == nullptr || qs.idx_k_pool_scale_fp16 == nullptr) {
          return Result<void>::Err(
              ErrorCode::UNSUPPORTED,
              "record_verify_tree_graph requires INT8 indexer pools past indexer_budget");
        }
        r = xe::seq::qsa_indexer_scores_i8_tree(
            exec_nb, state_->qsa_idx_q_dev, qs.idx_k_pool_i8, qs.idx_k_pool_scale_fp16,
            qs.idx_k_raw, q.idx_k_norm, state_->qsa_idx_scores_dev, patched_verify_pos0_, B,
            idx_nh, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, topo.anc_packed, kpool,
            cfg.indexer_budget, cfg.rms_norm_eps, /*include_tree_pools=*/true,
            xe::seq::PagedKvDesc{}, cl.is_mutable() ? &qsa_mut : nullptr);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;

        r = xe::seq::qsa_indexer_select_compact_tree(
            exec_nb, state_->qsa_idx_scores_dev, state_->qsa_selected_blocks_dev,
            state_->qsa_selected_counts_dev, patched_verify_pos0_, B, topo.anc_packed, kpool,
            cfg.indexer_budget, /*include_tree_pools=*/true, cl.is_mutable() ? &qsa_mut : nullptr);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }

      // Tree-Aware Split-S Compact-Block 200K Q8G32 Sparse Attention (handles BOTH QSA_SKIP
      // via use_compact=0u AND 200K sparse via use_compact=2u!).
      r = xe::seq::qsa_flash_compact_gqa8_split_tree_q8g32(
          exec_nb, state_->qsa_q_dev, state_->qsa_gate_dev,
          reinterpret_cast<const uint8_t*>(qs.k_cache),
          reinterpret_cast<const uint8_t*>(qs.v_cache), state_->qsa_selected_blocks_dev,
          state_->qsa_selected_counts_dev, nullptr, state_->qsa_attn_gated_dev,
          patched_verify_pos0_, B, cfg.qsa_num_attention_heads, cfg.qsa_num_kv_heads,
          topo.anc_packed, cfg.qsa_head_dim, kpool, cfg.indexer_budget,
          /*include_tree_pools=*/!qsa_skip_active, xe::seq::PagedKvDesc{},
          cl.is_mutable() ? &qsa_mut : nullptr);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;

      r = mark_ts(kTvQsaOut);
      if (!r.ok()) return r;
      r = vlin(q.wo, state_->qsa_attn_gated_dev, state_->y_sub_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }

    // Post-attn HC combine + pre-FFN HC mix
    r = mark_ts(kTvHcFfn);
    if (!r.ok()) return r;
    if (can_fuse_combine_norm) {
      r = launch_hc_combine_rms_norm_f4(exec_nb, modules_, state_->res_hc_dev, state_->y_sub_dev,
                                        state_->inject_dev, lw.hc_ffn.w_norm, state_->x_norm_dev, B,
                                        HC, D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = record_hc_mix_small_m(cl, exec_nb, lw.hc_ffn, state_->res_hc_dev, B,
                                /*with_inject=*/true, /*skip_norm=*/true,
                                /*use_xmx_wide=*/false, &dispatch_opts);
      if (!r.ok()) return r;
    } else {
      r = xe::seq::hc_combine(exec_nb, state_->res_hc_dev, state_->y_sub_dev, state_->inject_dev, B,
                              HC, D);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = record_hc_mix_small_m(cl, exec_nb, lw.hc_ffn, state_->res_hc_dev, B,
                                /*with_inject=*/true, /*skip_norm=*/false,
                                /*use_xmx_wide=*/false, &dispatch_opts);
      if (!r.ok()) return r;
    }

    // MoE + Shared Expert FFN via VerifyDispatchPlan (is_router=true on w_router!) +
    // T18 router / shared-expert gate-up fusion matching record_verify_graph.
    const auto& moe = lw.moe;
    const bool verify_shared_fuse =
        B >= 2u && B <= 5u && xe::mtp::verify_shared_fusion_enabled();
    const bool verify_router_fuse =
        B >= 2u && B <= 5u && xe::mtp::verify_router_fusion_enabled() &&
        xe::mtp::verify_router_f32_supported(moe.w_router, B);
    const bool verify_shared_gate_up_fused =
        verify_shared_fuse &&
        xe::mtp::verify_shared_gate_up_supported(moe.w_sh_gate, moe.w_sh_up, B);
    r = mark_ts(kTvMoeRouter);
    if (!r.ok()) return r;
    if (verify_router_fuse) {
      r = xe::mtp::verify_router_f32(exec_nb, moe.w_router, state_->mixed_dev,
                                     state_->moe_router_logits_dev, B);
    } else {
      r = vlin(moe.w_router, state_->mixed_dev, state_->moe_router_logits_dev, /*is_router=*/true);
    }
    if (!r.ok()) return r;
    r = mark_ts(kTvMoeShared);
    if (!r.ok()) return r;
    if (verify_shared_gate_up_fused) {
      r = xe::mtp::verify_shared_gate_up_swiglu(exec_nb, moe.w_sh_gate, moe.w_sh_up,
                                                state_->mixed_dev, state_->moe_gate_dev, B);
    } else {
      r = vlin(moe.w_sh_gate, state_->mixed_dev, state_->moe_gate_dev);
      if (!r.ok()) return r;
      r = vlin(moe.w_sh_up, state_->mixed_dev, state_->moe_up_dev);
    }
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;

    r = mark_ts(kTvMoeRouter);
    if (!r.ok()) return r;
    if (verify_router_fuse &&
        xe::mtp::verify_router_topk_supported(cfg.num_experts, cfg.num_experts_per_tok)) {
      r = xe::mtp::verify_router_topk_softmax(exec_nb, state_->moe_router_logits_dev,
                                              state_->moe_expert_ids_dev,
                                              state_->moe_expert_weights_dev, B, cfg.num_experts,
                                              cfg.num_experts_per_tok, router_tail_cfg_);
    } else {
      r = xe::seq::moe_router_topk_softmax(exec_nb, state_->moe_router_logits_dev,
                                           state_->moe_expert_ids_dev,
                                           state_->moe_expert_weights_dev, B, cfg.num_experts,
                                           cfg.num_experts_per_tok, router_tail_cfg_);
    }
    if (!r.ok()) return r;
    if (!verify_shared_gate_up_fused) {
      r = xe::seq::swiglu_mul(exec_nb, state_->moe_gate_dev, state_->moe_up_dev,
                              state_->moe_gate_dev, B * cfg.shared_expert_intermediate_size);
      if (!r.ok()) return r;
    }
    r = cl.append_barrier();
    if (!r.ok()) return r;
    if (phase == TreeVerifyPhase::kPreMoe && fuse_hetero_cpu_out && hetero_in_host_ != nullptr &&
        hetero_eids_host_ != nullptr && hetero_ewts_host_ != nullptr) {
      // Fold all 3 D2H copies into pre_moe_cl[l] (eliminates 120 blocking download_from_device calls!).
      r = cl.append_memcpy(hetero_in_host_, state_->mixed_dev,
                           static_cast<size_t>(B) * D * sizeof(float));
      if (!r.ok()) return r;
      r = cl.append_memcpy(hetero_eids_host_, state_->moe_expert_ids_dev,
                           static_cast<size_t>(B) * cfg.num_experts_per_tok * sizeof(uint32_t));
      if (!r.ok()) return r;
      r = cl.append_memcpy(hetero_ewts_host_, state_->moe_expert_weights_dev,
                           static_cast<size_t>(B) * cfg.num_experts_per_tok * sizeof(float));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }
    }  // end if (phase != TreeVerifyPhase::kPostMoe)
    if (phase == TreeVerifyPhase::kPreMoe) {
      continue;
    }

    const auto& moe_post = lw.moe;
    const uint32_t gpu_i_active =
        weights_->has_hetero_moe() ? weights_->hetero_gpu_intermediate_size() : 0u;
    const xe::mtp::VerifyDispatchPlan moe_plan = xe::mtp::plan_verify_dispatch(
        B, moe_post.w_router, moe_post.w_sh_down, moe_post.w_exp_gate, moe_post.w_exp_up,
        moe_post.w_exp_down, dispatch_opts);
    const bool use_prefill_moe = (moe_plan.moe_route == xe::mtp::VerifyMoeRoute::kGemmPrefill);
    if (use_prefill_moe) {
      r = mark_ts(kTvMoeShared);
      if (!r.ok()) return r;
      r = vlin(moe_post.w_sh_down, state_->moe_gate_dev, state_->moe_out_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = mark_ts(kTvMoeEu);
      if (!r.ok()) return r;
      if (xe::gemm::moe_swiglu_prefill_partial_supported(moe_post.w_exp_gate, moe_post.w_exp_up,
                                                         moe_post.w_exp_down, gpu_i_active)) {
        r = xe::gemm::moe_swiglu_prefill_partial(
            exec, moe_post.w_exp_gate, moe_post.w_exp_up, moe_post.w_exp_down,
            state_->moe_expert_ids_dev, state_->moe_expert_weights_dev, B, cfg.num_experts_per_tok,
            state_->mixed_dev, state_->y_sub_dev, gpu_i_active);
      } else {
        r = xe::gemm::moe_swiglu_prefill(
            exec, moe_post.w_exp_gate, moe_post.w_exp_up, moe_post.w_exp_down,
            state_->moe_expert_ids_dev, state_->moe_expert_weights_dev, B, cfg.num_experts_per_tok,
            state_->mixed_dev, nullptr, nullptr, nullptr, state_->y_sub_dev);
      }
      if (!r.ok()) return r;
    } else if (moe_plan.moe_route == xe::mtp::VerifyMoeRoute::kExpertUnionXmx) {
      r = mark_ts(kTvMoeEu);
      if (!r.ok()) return r;
      r = xe::mtp::moe_swiglu_expert_union_xmx(
          exec_nb, moe_post.w_exp_gate, moe_post.w_exp_up, moe_post.w_exp_down,
          state_->moe_expert_ids_dev, state_->moe_expert_weights_dev, B, cfg.num_experts_per_tok,
          cfg.num_experts, state_->mixed_dev, eu_scratch_, state_->y_sub_dev, moe_spec_budget_);
      if (!r.ok()) return r;
      r = mark_ts(kTvMoeShared);
      if (!r.ok()) return r;
      r = vlin(moe_post.w_sh_down, state_->moe_gate_dev, state_->moe_out_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    } else {
      r = mark_ts(kTvMoeEu);
      if (!r.ok()) return r;
      r = xe::mtp::moe_swiglu_expert_union(
          exec_nb, moe_post.w_exp_gate, moe_post.w_exp_up, moe_post.w_exp_down,
          state_->moe_expert_ids_dev, state_->moe_expert_weights_dev, B, cfg.num_experts_per_tok,
          cfg.num_experts, state_->mixed_dev, eu_scratch_, state_->y_sub_dev, moe_spec_budget_,
          nullptr, gpu_i_active);
      if (!r.ok()) return r;
      r = mark_ts(kTvMoeShared);
      if (!r.ok()) return r;
      r = vlin(moe_post.w_sh_down, state_->moe_gate_dev, state_->moe_out_dev);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }

    const bool is_tap_layer =
        capture_eagle3_taps && eagle3_tap_res_hc_host_ != nullptr &&
        (l == eagle3_tap_layers_[0] || l == eagle3_tap_layers_[1] || l == eagle3_tap_layers_[2]);
    const bool fuse_post_ffn_norm =
        can_fuse_combine_norm && !is_tap_layer && !fuse_hetero_cpu_out &&
        (l + 1u < eff_l_end || run_head) && !(use_ple_ && (l + 1u) == cfg.ple_layer_id);
    const bool fuse_shared_gate_combine =
        B >= 2u && B <= xe::seq::kDeltaNetTapeMaxRows && xe::mtp::verify_shared_fusion_enabled() &&
        !use_prefill_moe && fuse_post_ffn_norm;
    if (!fuse_shared_gate_combine) {
      r = xe::seq::shared_expert_gate_add(exec_nb, state_->mixed_dev, moe_post.w_sh_gate_scalar,
                                          state_->moe_out_dev, state_->y_sub_dev, B, D);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }

    r = mark_ts(kTvHcCombine);
    if (!r.ok()) return r;
    if (fuse_shared_gate_combine) {
      const float* next_w_norm =
          (l + 1u < L) ? weights_->layers()[l + 1u].hc_attn.w_norm : weights_->hc_head().w_norm;
      r = launch_verify_shared_gate_hc_combine_rms_norm_f4(
          exec_nb, modules_, state_->mixed_dev, moe_post.w_sh_gate_scalar, state_->moe_out_dev,
          state_->y_sub_dev, state_->res_hc_dev, state_->inject_dev, next_w_norm,
          state_->x_norm_dev, B, HC, D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = true;
    } else if (fuse_post_ffn_norm) {
      const float* next_w_norm =
          (l + 1u < L) ? weights_->layers()[l + 1u].hc_attn.w_norm : weights_->hc_head().w_norm;
      r = launch_hc_combine_rms_norm_f4(exec_nb, modules_, state_->res_hc_dev, state_->y_sub_dev,
                                        state_->inject_dev, next_w_norm, state_->x_norm_dev, B, HC,
                                        D, cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = true;
    } else {
      r = xe::seq::hc_combine(exec_nb, state_->res_hc_dev, state_->y_sub_dev, state_->inject_dev, B,
                              HC, D);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = false;
      if (is_tap_layer) {
        for (uint32_t ti = 0u; ti < 3u; ++ti) {
          if (l == eagle3_tap_layers_[ti]) {
            float* dst_tap = eagle3_tap_res_hc_host_ +
                             static_cast<size_t>(ti) * xe::seq::kDeltaNetTapeMaxRows * FLAT;
            r = cl.append_memcpy(dst_tap, state_->res_hc_dev,
                                 static_cast<size_t>(B) * FLAT * sizeof(float));
            if (!r.ok()) return r;
            r = cl.append_barrier();
            if (!r.ok()) return r;
          }
        }
      }
    }
  }

  if (!run_head) {
    return cl.close();
  }

  // v1.8 perf-boost: Fold final layer (L - 1)'s CPU partial-MoE H2D + hc_combine (+ hc_head
  // RMSNorm when eligible) directly into head_cl!
  if (fuse_hetero_cpu_out && l_begin == L && L > 0u && hetero_cpu_out_host_ != nullptr) {
    r = cl.append_memcpy(state_->moe_out_dev, hetero_cpu_out_host_,
                         static_cast<size_t>(B) * D * sizeof(float));
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
    if (can_fuse_combine_norm) {
      r = launch_hc_combine_rms_norm_f4(exec_nb, modules_, state_->res_hc_dev,
                                        state_->moe_out_dev, state_->inject_dev,
                                        weights_->hc_head().w_norm, state_->x_norm_dev, B, HC, D,
                                        cfg.rms_norm_eps);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = true;
    } else {
      r = xe::seq::hc_combine(exec_nb, state_->res_hc_dev, state_->moe_out_dev,
                              state_->inject_dev, B, HC, D);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      prev_fused_next_norm = false;
    }
  }

  // Final head collapse + LM head (TwoLevelScreenedHead GPU or full W8_XE fallback; CPU T-MAC
  // runs after sync from verify_mixed_host_ when resolved backend == CpuTmac!)
  r = mark_ts(kTvHcHead);
  if (!r.ok()) return r;
  r = record_hc_mix_small_m(cl, exec_nb, weights_->hc_head(), state_->res_hc_dev, B,
                            /*with_inject=*/false, /*skip_norm=*/prev_fused_next_norm,
                            /*use_xmx_wide=*/false, &dispatch_opts);
  if (!r.ok()) return r;
  r = mark_ts(kTvLmHead);
  if (!r.ok()) return r;
  const xe::gemv::TwoLevelHeadBackend tl_backend = xe::gemv::resolve_two_level_backend(
      weights_->two_level_lm_head_backend(),
      weights_->has_two_level_lm_head_cpu() && verify_mixed_host_ != nullptr,
      weights_->has_two_level_lm_head_gpu() && two_level_scratch_.device_buf != nullptr &&
          two_level_cand_ids_dev_ != nullptr && two_level_cand_logits_dev_ != nullptr);
  if (tl_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac) {
    r = cl.append_memcpy(verify_mixed_host_, state_->mixed_dev,
                         static_cast<size_t>(B) * D * sizeof(float));
    if (!r.ok()) return r;
    r = mark_ts(kTvCount);
    if (!r.ok()) return r;
    return cl.close();
  }
  bool used_gpu_two_level_greedy = false;
  if (tl_backend == xe::gemv::TwoLevelHeadBackend::GpuXe) {
    const bool is_greedy_tl = (readout_mode == VerifyReadoutMode::kGreedyArgmax);
    const uint32_t k1 = std::min<uint32_t>(V, xe::gemv::kTwoLevelDefaultK1);
    const uint32_t k2 = std::min<uint32_t>(two_level_head_k2_for_mode(is_greedy_tl, 0u), V);
    for (uint32_t off = 0u; off < B; off += xe::gemv::kTwoLevelGpuMaxM) {
      const uint32_t chunk = std::min<uint32_t>(xe::gemv::kTwoLevelGpuMaxM, B - off);
      const uint32_t* forced_ptr =
          (!is_greedy_tl && verify_forced_row_ids_dev_ != nullptr &&
           off + chunk <= kForcedVerifyRowsCap)
              ? (verify_forced_row_ids_dev_ + off)
              : nullptr;
      float* scatter_dst =
          is_greedy_tl ? nullptr : (verify_logits_dev_ + static_cast<size_t>(off) * V);
      r = xe::gemv::lm_head_two_level_gpu_f32(
          exec_nb, weights_->two_level_lm_head_gpu(),
          state_->mixed_dev + static_cast<size_t>(off) * D, chunk, k1, k2, two_level_scratch_,
          two_level_cand_ids_dev_, two_level_cand_logits_dev_,
          is_greedy_tl ? (verify_argmax_dev_ + off) : nullptr, forced_ptr, scatter_dst, V);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }
    used_gpu_two_level_greedy = is_greedy_tl;
  } else {
    r = vlin(weights_->lm_head(), state_->mixed_dev, verify_logits_dev_);
    if (!r.ok()) return r;
    r = cl.append_barrier();
    if (!r.ok()) return r;
  }

  r = mark_ts(kTvArgmax);
  if (!r.ok()) return r;
  if (readout_mode == VerifyReadoutMode::kGreedyArgmax) {
    if (!used_gpu_two_level_greedy) {
      for (uint32_t t = 0u; t < B; ++t) {
        r = xe::gemv::token_select_argmax(
            exec_nb, verify_logits_dev_ + static_cast<size_t>(t) * V, V, select_scratch_);
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
        r = cl.append_memcpy(verify_argmax_dev_ + t, &select_scratch_.greedy_out_dev->token_id,
                             sizeof(uint32_t));
        if (!r.ok()) return r;
        r = cl.append_barrier();
        if (!r.ok()) return r;
      }
    }
    r = cl.append_memcpy(verify_argmax_host_, verify_argmax_dev_,
                         static_cast<size_t>(B) * sizeof(uint32_t));
    if (!r.ok()) return r;
  } else {
    (void)sample_temperature; (void)sample_top_p; (void)sample_min_p;
    for (uint32_t t = 0u; t < B; ++t) {
      r = xe::gemv::token_select_topk(
          exec_nb, verify_logits_dev_ + static_cast<size_t>(t) * V, V,
          xe::gemv::kTokenSelectMaxTopK, select_scratch_, /*compute_z_all=*/false, 1.0f);
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
      r = cl.append_memcpy(verify_topk_dev_ + t, select_scratch_.topk_out_dev,
                           sizeof(xe::gemv::TokenSelectTopKOutput));
      if (!r.ok()) return r;
      r = cl.append_barrier();
      if (!r.ok()) return r;
    }
    r = cl.append_memcpy(verify_topk_host_, verify_topk_dev_,
                         static_cast<size_t>(B) * sizeof(xe::gemv::TokenSelectTopKOutput));
    if (!r.ok()) return r;
  }
  r = mark_ts(kTvCount);
  if (!r.ok()) return r;
  return cl.close();
#endif
}

Result<void> Qwen4MtpRunner::run_verify_tree_batch(const HybridCandidateTree& tree,
                                                   VerifyReadoutMode readout_mode,
                                                   uint32_t* selected_tokens_out,
                                                   float temperature,
                                                   uint32_t top_k,
                                                   float top_p,
                                                   uint64_t seed64,
                                                   float min_p) {
#ifndef ARCJET_ENABLE_GPU
  (void)tree; (void)readout_mode; (void)selected_tokens_out;
  (void)temperature; (void)top_k; (void)top_p; (void)seed64; (void)min_p;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (state_ != nullptr && state_->rope().active()) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED,
                             "TreeWY branched verify has no 3-axis M-RoPE kernel");
  }
  const uint32_t B = tree.active_b;
  if (B == 0u || B > xe::seq::kDeltaNetTapeMaxRows || B > verify_rows_cap_) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "TreeWY verify B out of range");
  }
  const auto& cfg = weights_->config();
  const uint32_t pos0 = state_->seq_len();
  const uint32_t safe_budget = safe_speculative_verify_budget(
      state_->slot_base(), state_->max_seq_len(), pos0, state_->arena_rows(), B);
  if (safe_budget < B) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY,
                             "TreeWY verify exceeds slot/pool capacity (T07 guard)");
  }
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;

  for (uint32_t l = 0u; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      const uint32_t cp = state_->deltanet_states()[l].conv_pos;
      saved_dn_conv_pos_[l] = cp;
      patched_verify_dn_conv_pos_[l] = cp;
    }
  }
  saved_engram_conv_pos_ = state_->engram_conv_pos();
  patched_verify_ple_conv_pos_ = saved_engram_conv_pos_;
  patched_verify_pos0_ = pos0;
  patched_verify_ssm_swap_ = ssm_parity_;
  patched_tree_b_ = B;
  for (uint32_t k = 0u; k < 8u; ++k) patched_tree_anc_[k] = tree.packed_topo.anc_packed[k];
  patched_tree_parent_lo_ = tree.packed_topo.parent_lo;
  patched_tree_parent_hi_ = tree.packed_topo.parent_hi;
  patched_tree_prev_path_lo_ = lazy_dn_state_.pending_path_lo;
  patched_tree_prev_path_hi_ = lazy_dn_state_.pending_path_hi;
  patched_tree_prev_commit_n_ = lazy_dn_state_.pending_commit_n;

  // v1.8 Review 1 (#6): pass immutable `state_->max_context_rows()` (NOT dynamic `max_seq_len()`)
  // so a conversation slot that starts <= 2048 and later grows past 2048 NEVER skips `idx_k`!
  const QsaSkipDecision qskip = plan_qsa_skip(
      pos0, B, cfg.indexer_budget, state_->max_context_rows(), qsa_skip_enabled_,
      /*include_tree_pools=*/true);
  patched_tree_use_compact_ = qskip.use_compact_arg;
  last_tree_skip_idx_k_ = qskip.skip_idx_k_proj;

  auto ebb = ensure_backbone_i8_pools(pos0 / kpool);
  if (!ebb.ok()) return ebb;

  const xe::gemv::TwoLevelHeadBackend tl_backend = xe::gemv::resolve_two_level_backend(
      weights_->two_level_lm_head_backend(),
      weights_->has_two_level_lm_head_cpu() && verify_mixed_host_ != nullptr,
      weights_->has_two_level_lm_head_gpu() && two_level_scratch_.device_buf != nullptr &&
          two_level_cand_ids_dev_ != nullptr && two_level_cand_logits_dev_ != nullptr);

  for (uint32_t i = 0u; i < B; ++i) state_->token_ids_host()[i] = tree.tokens[i];
  if (tl_backend == xe::gemv::TwoLevelHeadBackend::GpuXe &&
      readout_mode != VerifyReadoutMode::kGreedyArgmax &&
      verify_forced_row_ids_dev_ != nullptr && verify_forced_row_ids_host_ != nullptr) {
    const uint32_t nf = std::min<uint32_t>(B, kForcedVerifyRowsCap);
    for (uint32_t i = 0u; i < nf; ++i) {
      verify_forced_row_ids_host_[i] =
          (tree.num_children[i] > 0u) ? tree.tokens[tree.children[i][0]]
                                      : xe::gemv::kTwoLevelInvalidTokenId;
    }
    auto fu = allocator_->upload_to_device(verify_forced_row_ids_dev_, verify_forced_row_ids_host_,
                                           static_cast<size_t>(nf) * sizeof(uint32_t));
    if (!fu.ok()) return fu;
  }

  const uint32_t D = cfg.hidden_size;
  const uint32_t FLAT = cfg.hc_count * D;
  const bool use_eagle3_overlap = eagle3_drafter_.is_loaded() &&
                                  eagle3_tap_res_hc_host_ != nullptr &&
                                  (eagle3_tap_layers_[2] + 1u < L);
  const uint32_t eagle3_lin_n = use_eagle3_overlap ? eagle3_linear_prefix_len(tree) : 0u;
  eagle3_last_async_lin_n_ = eagle3_lin_n;

  // Engram chain-decomposed prefetch (exact 2..8-gram ancestor windows with zero sibling contamination).
  // Overlap the final chain's CPU Engram prefetch with GPU embed + Layer 0 when running a single
  // non-hetero, non-EAGLE-3 command list (eliminates serial Engram stall on the critical path!).
  struct TreeEngramGuard {
    runtime::EngramPrefetcher* engram = nullptr;
    bool in_flight = false;
    ~TreeEngramGuard() {
      if (in_flight && engram) (void)engram->wait_ready();
    }
  } engram_guard{engram_, false};

  TreeEngramChainPlan chain_plan{};
  bool overlap_engram_last_chain = false;
  if (use_ple_) {
    auto er = verify_engram_event_.reset_from_host();
    if (!er.ok()) return er;
    plan_tree_engram_chains(tree, state_->token_history().data(), pos0, chain_plan);
    overlap_engram_last_chain =
        !weights_->has_hetero_moe() && !use_eagle3_overlap && (chain_plan.num_chains > 0u);
    const uint32_t ple_dim = weights_->ple_embed_dim();
    for (uint32_t ci = 0u; ci < chain_plan.num_chains; ++ci) {
      const auto& ch = chain_plan.chains[ci];
      er = engram_->prefetch_async(ch.ctx.data(), ch.pos0, ch.count,
                                   state_->engram_emb_host() +
                                       static_cast<size_t>(ch.start_node) * ple_dim);
      if (!er.ok()) return er;
      engram_guard.in_flight = true;
      const bool keep_in_flight =
          overlap_engram_last_chain && (ci + 1u == chain_plan.num_chains);
      if (!keep_in_flight) {
        er = engram_->wait_ready();
        engram_guard.in_flight = false;
        if (!er.ok()) return er;
      }
    }
    if (!overlap_engram_last_chain) {
      er = verify_engram_event_.signal_from_host();
      if (!er.ok()) return er;
    }
  }

  wait_dflash2_lazy_copy();

  Result<void> r = Result<void>::Ok();

  auto exec_tree_cl = [](runtime::PreRecordedCmdList& cl) -> Result<void> {
    if (cl.is_mutable()) {
      auto cr = cl.commit_mutable_updates();
      if (!cr.ok()) return cr;
    }
    return cl.execute_sync();
  };

  if (weights_->has_hetero_moe()) {
    // v1.8 Review 1 (#8) + perf-boost: Flush pending HCW_LAZY DeltaNet commit UP FRONT and
    // normalize active_slot = 0u (nothing pending -> (cur_slot, prev_slot) == (0, 1) halves cache
    // key space!). Execute through cached per-layer mutable `pre_moe_cl[L]` + non-mutable
    // `post_moe_cl[L]` + `head_cl` with folded D2H/H2D/hc_combine: ZERO per-step CL re-records,
    // ZERO blocking download/upload submits, ZERO `tree_commit_cl_` submits!
    if (hetero_in_host_ == nullptr || hetero_cpu_out_host_ == nullptr ||
        hetero_eids_host_ == nullptr || hetero_ewts_host_ == nullptr) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                               "TreeWY hetero verify: staging buffer not initialized");
    }
    r = flush_lazy_deltanet_commit();
    if (!r.ok()) return r;
    patched_tree_prev_commit_n_ = 0u;
    lazy_dn_state_.active_slot = 0u;
    const uint32_t cur_slot = 0u;
    const uint32_t prev_slot = 1u;

    const uint32_t top_k_exp = cfg.num_experts_per_tok;
    auto* mailbox = weights_->hetero_mailbox();

    TreeVerifyGraphKey hkey{};
    hkey.valid = true;
    hkey.B = B;
    hkey.qsa_skip = qskip.skip_idx_q_and_score;
    hkey.skip_idx_k = qskip.skip_idx_k_proj;
    hkey.active_slot = cur_slot;
    hkey.prev_slot = prev_slot;
    hkey.readout_mode = readout_mode;
    hkey.slot_base = state_->slot_base();
    hkey.eagle3_overlap = use_eagle3_overlap;
    hkey.dflash2_capture = (dflash2_attached_ && dflash2_verify_taps_dev_ != nullptr);

    HeteroLayerCmdEntry* h_cached = nullptr;
    uint32_t h_idx = 0u;
    bool h_hit = false;
    if (mutable_supported_) {
      const auto lr = hetero_tree_cache_policy_.lookup_or_assign(hkey);
      h_idx = lr.entry_index;
      h_hit = lr.hit;
      h_cached = &hetero_tree_cache_[h_idx];
      if (h_hit) {
        stats_.hetero_cache_hits++;
        stats_.tree_cache_hits++;
        stats_.verify_graph_replays++;
      } else {
        stats_.hetero_cache_misses++;
        stats_.tree_cache_misses++;
        stats_.verify_graph_rebuilds++;
        if (lr.evicted) stats_.tree_cache_evictions++;
      }
    }

    const bool use_cached_plan = (h_cached != nullptr && h_cached->num_layers >= L);
    if (use_cached_plan && !h_hit) {
      const auto t_rec0 = std::chrono::steady_clock::now();
      bool all_mut = true;
      for (uint32_t l = 0u; l < L; ++l) {
        if (!h_cached->pre_moe_cl[l].is_initialized()) {
          r = h_cached->pre_moe_cl[l].init(ctx_, /*request_mutable=*/true);
          if (!r.ok()) return r;
        }
        if (!h_cached->post_moe_cl[l].is_initialized()) {
          r = h_cached->post_moe_cl[l].init(ctx_, /*request_mutable=*/false);
          if (!r.ok()) return r;
        }
        r = record_verify_tree_graph(h_cached->pre_moe_cl[l], B, qskip.skip_idx_q_and_score,
                                     qskip.skip_idx_k_proj, cur_slot, prev_slot, readout_mode,
                                     temperature, top_p, min_p, l, l + 1u, /*run_embed=*/(l == 0u),
                                     /*run_head=*/false,
                                     /*capture_eagle3_taps=*/use_eagle3_overlap,
                                     TreeVerifyPhase::kPreMoe, /*fuse_hetero_cpu_out=*/true);
        if (!r.ok()) return r;
        r = record_verify_tree_graph(h_cached->post_moe_cl[l], B, qskip.skip_idx_q_and_score,
                                     qskip.skip_idx_k_proj, cur_slot, prev_slot, readout_mode,
                                     temperature, top_p, min_p, l, l + 1u, /*run_embed=*/false,
                                     /*run_head=*/false, /*capture_eagle3_taps=*/false,
                                     TreeVerifyPhase::kPostMoe, /*fuse_hetero_cpu_out=*/true);
        if (!r.ok()) return r;
        if (!h_cached->pre_moe_cl[l].is_mutable()) all_mut = false;
      }
      if (!h_cached->head_cl.is_initialized()) {
        r = h_cached->head_cl.init(ctx_, /*request_mutable=*/true);
        if (!r.ok()) return r;
      }
      r = record_verify_tree_graph(h_cached->head_cl, B, qskip.skip_idx_q_and_score,
                                   qskip.skip_idx_k_proj, cur_slot, prev_slot, readout_mode,
                                   temperature, top_p, min_p, /*l_begin=*/L, /*l_end=*/L,
                                   /*run_embed=*/false, /*run_head=*/true,
                                   /*capture_eagle3_taps=*/false, TreeVerifyPhase::kFull,
                                   /*fuse_hetero_cpu_out=*/true);
      if (!r.ok()) return r;
      if (!h_cached->head_cl.is_mutable()) all_mut = false;
      stats_.verify_record_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rec0)
              .count();
      if (all_mut) {
        hetero_tree_cache_policy_.commit_valid(h_idx, hkey);
      }
    }

    std::optional<FcWaitGuard> fc_guard;
    for (uint32_t l = 0u; l < L; ++l) {
      runtime::PreRecordedCmdList* pre_cl =
          use_cached_plan ? &h_cached->pre_moe_cl[l] : &tree_verify_prefix_cl_;
      runtime::PreRecordedCmdList* post_cl =
          use_cached_plan ? &h_cached->post_moe_cl[l] : &tree_verify_tail_cl_;
      if (!use_cached_plan) {
        r = record_verify_tree_graph(*pre_cl, B, qskip.skip_idx_q_and_score, qskip.skip_idx_k_proj,
                                     cur_slot, prev_slot, readout_mode, temperature, top_p, min_p,
                                     l, l + 1u, /*run_embed=*/(l == 0u), /*run_head=*/false,
                                     /*capture_eagle3_taps=*/use_eagle3_overlap,
                                     TreeVerifyPhase::kPreMoe, /*fuse_hetero_cpu_out=*/true);
        if (!r.ok()) return r;
      }
      r = exec_tree_cl(*pre_cl);
      if (!r.ok()) return r;

      // EAGLE-3 tap 2 was captured inside pre_cl[eagle3_tap_layers_[2] + 1] right after layer
      // eagle3_tap_layers_[2]'s CPU partial sum combined into res_hc_dev!
      if (use_eagle3_overlap && l == eagle3_tap_layers_[2] + 1u) {
        for (uint32_t i = 0u; i < B; ++i) {
          const float* h0 = eagle3_tap_res_hc_host_ + static_cast<size_t>(i) * FLAT;
          const float* h1 = eagle3_tap_res_hc_host_ +
                            (static_cast<size_t>(xe::seq::kDeltaNetTapeMaxRows) + i) * FLAT;
          const float* h2 = eagle3_tap_res_hc_host_ +
                            (static_cast<size_t>(2u * xe::seq::kDeltaNetTapeMaxRows) + i) * FLAT;
          compute_backbone_aux_tap(h0, h1, h2, D,
                                   eagle3_aux_host_.data() + static_cast<size_t>(i) * 3u * D);
        }
        auto fc_r = eagle3_drafter_.submit_fc_async(eagle3_aux_host_.data(), eagle3_lin_n, pos0);
        if (!fc_r.ok()) return fc_r;
        fc_guard.emplace(eagle3_drafter_);
      }

      // All 3 D2H copies already completed inside pre_cl! Wake P-core CpuMoeWorker immediately.
      const uint64_t ep = mailbox->allocate_epoch();
      runtime::HeteroLayerRequest hreq{};
      hreq.layer_idx = l;
      hreq.M = B;
      hreq.hidden_size = D;
      hreq.top_k = top_k_exp;
      hreq.input_dtype = runtime::HeteroActDType::FP32;
      hreq.include_shared_expert = false;
      hreq.epoch = ep;
      hreq.input_act_ptr = hetero_in_host_;
      hreq.cpu_out_fp16_ptr = nullptr;
      hreq.cpu_out_f32_ptr = hetero_cpu_out_host_;
      const uint32_t n_exp = B * top_k_exp;
      std::memcpy(hreq.active_expert_ids, hetero_eids_host_,
                  static_cast<size_t>(n_exp) * sizeof(uint32_t));
      std::memcpy(hreq.expert_weights, hetero_ewts_host_,
                  static_cast<size_t>(n_exp) * sizeof(float));
      auto pr = mailbox->publish_layer(hreq);
      if (!pr.ok()) return Result<void>::Err(pr.error(), pr.message());
      runtime::HeteroLayerWaitGuard wait_guard(mailbox, pr.value());

      if (!use_cached_plan) {
        r = record_verify_tree_graph(*post_cl, B, qskip.skip_idx_q_and_score,
                                     qskip.skip_idx_k_proj, cur_slot, prev_slot, readout_mode,
                                     temperature, top_p, min_p, l, l + 1u, /*run_embed=*/false,
                                     /*run_head=*/false, /*capture_eagle3_taps=*/false,
                                     TreeVerifyPhase::kPostMoe, /*fuse_hetero_cpu_out=*/true);
        if (!r.ok()) return r;
      }
      // Execute GPU partial MoE asynchronously to overlap 100% with P-core CpuMoeWorker!
      r = post_cl->execute_async();
      if (!r.ok()) return r;

      Result<void> gpu_r = post_cl->wait_complete();
      Result<void> cpu_r = wait_guard.wait();
      if (!gpu_r.ok()) return gpu_r;
      if (!cpu_r.ok()) return cpu_r;
    }

    runtime::PreRecordedCmdList* head_cl =
        use_cached_plan ? &h_cached->head_cl : &tree_verify_cl_;
    if (!use_cached_plan) {
      r = record_verify_tree_graph(*head_cl, B, qskip.skip_idx_q_and_score, qskip.skip_idx_k_proj,
                                   cur_slot, prev_slot, readout_mode, temperature, top_p, min_p,
                                   /*l_begin=*/L, /*l_end=*/L, /*run_embed=*/false,
                                   /*run_head=*/true, /*capture_eagle3_taps=*/false,
                                   TreeVerifyPhase::kFull, /*fuse_hetero_cpu_out=*/true);
      if (!r.ok()) return r;
    }
    r = exec_tree_cl(*head_cl);
    if (!r.ok()) return r;
    if (fc_guard.has_value()) {
      auto fw = fc_guard->wait_now();
      if (!fw.ok()) return fw;
    }
  } else {
    // v1.8 Review 1 (#4, #6, #16) + perf-boost: Non-aliasing tape slots + 32-way LRU cached
    // mutable TreeWY command lists (B=1..16 x 2 tape slots never thrash; 0 steady-state allocs!).
    const uint32_t cur_slot = lazy_dn_state_.active_slot & 1u;
    const uint32_t prev_slot = lazy_dn_state_.non_aliasing_prev_slot();
    TreeVerifyGraphKey key{};
    key.valid = true;
    key.B = B;
    key.qsa_skip = qskip.skip_idx_q_and_score;
    key.skip_idx_k = qskip.skip_idx_k_proj;
    key.active_slot = cur_slot;
    key.prev_slot = prev_slot;
    key.readout_mode = readout_mode;
    key.slot_base = state_->slot_base();
    key.eagle3_overlap = use_eagle3_overlap;
    key.dflash2_capture = (dflash2_attached_ && dflash2_verify_taps_dev_ != nullptr);

    TreeVerifyCacheEntry* cached = nullptr;
    uint32_t cache_idx = 0u;
    bool cache_hit = false;
    if (mutable_supported_) {
      const auto lr = tree_verify_cache_policy_.lookup_or_assign(key);
      cache_idx = lr.entry_index;
      cache_hit = lr.hit;
      cached = &tree_verify_cache_[cache_idx];
      if (cache_hit) {
        stats_.tree_cache_hits++;
        stats_.verify_graph_replays++;
      } else {
        stats_.tree_cache_misses++;
        stats_.verify_graph_rebuilds++;
        if (lr.evicted) stats_.tree_cache_evictions++;
      }
    }

    if (use_eagle3_overlap) {
      const uint32_t split_l = eagle3_tap_layers_[2] + 1u;
      runtime::PreRecordedCmdList* p_cl =
          (cached != nullptr) ? &cached->prefix_cl : &tree_verify_prefix_cl_;
      runtime::PreRecordedCmdList* t_cl =
          (cached != nullptr) ? &cached->tail_cl : &tree_verify_tail_cl_;
      if (cached == nullptr || !cache_hit) {
        const auto t_rec0 = std::chrono::steady_clock::now();
        if (!p_cl->is_initialized()) {
          r = p_cl->init(ctx_, /*request_mutable=*/true);
          if (!r.ok()) return r;
        }
        if (!t_cl->is_initialized()) {
          r = t_cl->init(ctx_, /*request_mutable=*/true);
          if (!r.ok()) return r;
        }
        r = record_verify_tree_graph(*p_cl, B, qskip.skip_idx_q_and_score, qskip.skip_idx_k_proj,
                                     cur_slot, prev_slot, readout_mode, temperature, top_p, min_p,
                                     /*l_begin=*/0u, /*l_end=*/split_l, /*run_embed=*/true,
                                     /*run_head=*/false, /*capture_eagle3_taps=*/true);
        if (!r.ok()) return r;
        r = record_verify_tree_graph(*t_cl, B, qskip.skip_idx_q_and_score, qskip.skip_idx_k_proj,
                                     cur_slot, prev_slot, readout_mode, temperature, top_p, min_p,
                                     /*l_begin=*/split_l, /*l_end=*/L, /*run_embed=*/false,
                                     /*run_head=*/true, /*capture_eagle3_taps=*/false);
        if (!r.ok()) return r;
        stats_.verify_record_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rec0)
                .count();
        if (cached != nullptr && p_cl->is_mutable() && t_cl->is_mutable()) {
          tree_verify_cache_policy_.commit_valid(cache_idx, key);
        }
      }
      r = exec_tree_cl(*p_cl);
      if (!r.ok()) return r;

      // Compute 4-stream mean tap across {tap0, tap1, tap2} and launch async CPU fc.q8 on ONLY
      // the primary linear prefix [0..eagle3_lin_n) overlapping GPU blk.38..39 + lm_head!
      for (uint32_t i = 0u; i < B; ++i) {
        const float* h0 = eagle3_tap_res_hc_host_ + static_cast<size_t>(i) * FLAT;
        const float* h1 = eagle3_tap_res_hc_host_ +
                          (static_cast<size_t>(xe::seq::kDeltaNetTapeMaxRows) + i) * FLAT;
        const float* h2 = eagle3_tap_res_hc_host_ +
                          (static_cast<size_t>(2u * xe::seq::kDeltaNetTapeMaxRows) + i) * FLAT;
        compute_backbone_aux_tap(h0, h1, h2, D,
                                 eagle3_aux_host_.data() + static_cast<size_t>(i) * 3u * D);
      }
      auto fc_r = eagle3_drafter_.submit_fc_async(eagle3_aux_host_.data(), eagle3_lin_n, pos0);
      if (!fc_r.ok()) {
        lazy_dn_state_.reset();
        return fc_r;
      }
      FcWaitGuard fc_guard(eagle3_drafter_);

      r = exec_tree_cl(*t_cl);
      if (!r.ok()) {
        // Prefix layers already consumed prev_commit_n into S_pre; prevent double-replay.
        lazy_dn_state_.reset();
        return r;
      }
      auto fw = fc_guard.wait_now();
      if (!fw.ok()) return fw;
    } else {
      const bool do_tree_prof = mtp_profile_enabled_ && (stats_.total_steps == 2u);
      runtime::GpuTimestampProfiler prof;
      std::vector<uint32_t> ts_slots;
      std::vector<uint8_t> ts_tags;
      runtime::PreRecordedCmdList* g_cl =
          (!do_tree_prof && cached != nullptr) ? &cached->cl : &tree_verify_cl_;
      if (do_tree_prof) {
        if (prof.init(ctx_, allocator_, 1024u).ok()) {
          ts_slots.reserve(1024u);
          ts_tags.reserve(1024u);
        }
        const auto t_rec0 = std::chrono::steady_clock::now();
        r = record_verify_tree_graph(*g_cl, B, qskip.skip_idx_q_and_score, qskip.skip_idx_k_proj,
                                     cur_slot, prev_slot, readout_mode, temperature, top_p, min_p,
                                     0u, 0u, true, true, false, TreeVerifyPhase::kFull, false,
                                     &prof, &ts_slots, &ts_tags);
        if (!r.ok()) return r;
        stats_.verify_record_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rec0)
                .count();
      } else if (cached == nullptr || !cache_hit) {
        const auto t_rec0 = std::chrono::steady_clock::now();
        if (!g_cl->is_initialized()) {
          r = g_cl->init(ctx_, /*request_mutable=*/true);
          if (!r.ok()) return r;
        }
        r = record_verify_tree_graph(*g_cl, B, qskip.skip_idx_q_and_score, qskip.skip_idx_k_proj,
                                     cur_slot, prev_slot, readout_mode, temperature, top_p, min_p);
        if (!r.ok()) return r;
        stats_.verify_record_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rec0)
                .count();
        if (cached != nullptr && g_cl->is_mutable()) {
          tree_verify_cache_policy_.commit_valid(cache_idx, key);
        }
      }
      if (g_cl->is_mutable()) {
        r = g_cl->commit_mutable_updates();
        if (!r.ok()) return r;
      }
      const auto t_exec0 = std::chrono::steady_clock::now();
      r = g_cl->execute_async();
      if (!r.ok()) return r;
      if (engram_guard.in_flight) {
        r = engram_->wait_ready();
        engram_guard.in_flight = false;
        if (!r.ok()) {
          (void)verify_engram_event_.signal_from_host();
          (void)g_cl->wait_complete();
          return r;
        }
        r = verify_engram_event_.signal_from_host();
        if (!r.ok()) {
          (void)g_cl->wait_complete();
          return r;
        }
      }
      r = g_cl->wait_complete();
      if (!r.ok()) return r;
      if (do_tree_prof && prof.is_initialized() && ts_slots.size() >= 2u) {
        constexpr uint8_t kTvCount = 18u;
        double stage_us[kTvCount] = {};
        for (size_t i = 0u; i + 1u < ts_slots.size(); ++i) {
          const uint8_t tag = ts_tags[i];
          if (tag < kTvCount) {
            stage_us[tag] += prof.elapsed_us(ts_slots[i], ts_slots[i + 1u]);
          }
        }
        const double gpu_tot = prof.elapsed_us(ts_slots.front(), ts_slots.back());
        const double exec_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_exec0)
                .count();
        static const char* kTreeStageNames[kTvCount] = {
            "upload_embed", "engram",      "hc_attn",     "dn_proj",      "dn_conv_norm",
            "dn_treewy",    "dn_out",      "qsa_proj",    "qsa_seq",      "qsa_out",
            "hc_ffn",       "moe_router",  "moe_eu",      "moe_shared",   "hc_combine",
            "hc_head",      "lm_head",     "argmax_copy",
        };
        std::printf(
            "[PROFILE-TREE-VERIFY] B=%u pos0=%u qsa_skip=%d | exec=%.1f us gpu=%.1f us (ts=%zu)\n",
            B, pos0, qskip.skip_idx_q_and_score ? 1 : 0, exec_us, gpu_tot, ts_slots.size());
        for (uint8_t s = 0u; s < kTvCount; ++s) {
          std::printf("  %-14s: %9.1f us (%5.1f%%)\n", kTreeStageNames[s], stage_us[s],
                      (gpu_tot > 0.0) ? (100.0 * stage_us[s] / gpu_tot) : 0.0);
        }
        std::fflush(stdout);
      }
    }
  }

  // Previous deferred lazy DeltaNet commit has now been fused in-place into S_pre!
  lazy_dn_state_.consume_in_fused_verify();

  // If TwoLevelScreenedHead CPU T-MAC was selected, score verify_mixed_host_[0..B-1] on CPU now!
  if (tl_backend == xe::gemv::TwoLevelHeadBackend::CpuTmac &&
      weights_->two_level_lm_head() != nullptr) {
    const bool is_greedy = (readout_mode == VerifyReadoutMode::kGreedyArgmax);
    std::array<uint32_t, xe::gemv::kTwoLevelMaxM> forced_rows{};
    const uint32_t* forced_ptr = nullptr;
    if (!is_greedy) {
      forced_rows.fill(xe::gemv::kTwoLevelInvalidTokenId);
      for (uint32_t i = 0u; i < B; ++i) {
        if (tree.num_children[i] > 0u) {
          forced_rows[i] = tree.tokens[tree.children[i][0]];
        }
      }
      forced_ptr = forced_rows.data();
    }
    r = score_verify_rows_two_level_cpu(
        *weights_->two_level_lm_head(), verify_mixed_host_, B, is_greedy, forced_ptr,
        verify_argmax_host_, is_greedy ? nullptr : verify_topk_host_);
    if (!r.ok()) return r;
    last_verify_used_screened_ = true;
  }

  (void)top_k;
  (void)seed64;
  if (selected_tokens_out != nullptr && readout_mode == VerifyReadoutMode::kGreedyArgmax) {
    for (uint32_t t = 0u; t < B; ++t) selected_tokens_out[t] = verify_argmax_host_[t];
  }
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::record_tree_commit_graph(CachedGraph& g, bool skip_idx_k) {
#ifndef ARCJET_ENABLE_GPU
  (void)g; (void)skip_idx_k;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  const auto& cfg = weights_->config();
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t kv_row_b = static_cast<uint32_t>(
      kv_row_bytes(cfg.qsa_num_kv_heads, cfg.qsa_head_dim, state_->kv_quant_mode()));
  const uint32_t mtp_kv_u16 = static_cast<uint32_t>(mtp_kv_row_bytes_ / sizeof(uint16_t));

  auto& cl = g.cl;
  auto r = cl.reset();
  if (!r.ok()) return r;
  if (cl.is_mutable()) {
    cl.reserve_mutable_patches(static_cast<size_t>(L) * 8u + 16u);
  }

  xe::XeExecContext exec_nb{};
  exec_nb.ctx = ctx_;
  exec_nb.modules = modules_;
  exec_nb.cmd_list = cl.raw_cmd_list();
  exec_nb.auto_barrier = false;

  // 1. Copy terminal winning node's hidden state -> h_backbone_last_dev_ (mutable arg 2 = term_row).
  {
    uint64_t cmd_id = 0ULL;
    if (cl.is_mutable()) {
      auto cid = cl.next_mutable_command_id();
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = xe::mtp::full_accept_commit(exec_nb, state_->res_hc_dev, h_backbone_last_dev_,
                                    patched_tree_commit_term_row_, FLAT, mtp_qsa_state_.k_cache,
                                    mtp_qsa_state_.v_cache, mtp_qsa_state_.idx_k_raw,
                                    mtp_qsa_state_.idx_k_pool, /*zero_skipped=*/0u,
                                    /*skipped_pos=*/0u, mtp_kv_u16, idx_hd, kpool);
    if (!r.ok()) return r;
    if (cl.is_mutable()) {
      r = cl.register_mutable_u32_arg(cmd_id, 2u, &patched_tree_commit_term_row_);
      if (!r.ok()) return r;
    }
  }

  // 2. Commit conv1d rings along winning path (30x DeltaNet hist=3 + 1x Engram hist=9).
  for (uint32_t l = 0u; l < L; ++l) {
    if (weights_->layers()[l].is_qsa) continue;
    auto& dns = state_->deltanet_states()[l];
    const auto& sl = saved_dn_slices_[l];
    uint64_t cmd_id = 0ULL;
    if (cl.is_mutable()) {
      auto cid = cl.next_mutable_command_id();
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = xe::seq::conv1d_ring_tree_commit(exec_nb, sl.qkv_dev, sl.qkv_stride, dns.conv_state,
                                         saved_dn_conv_pos_[l], 3u, patched_tree_commit_path_lo_,
                                         patched_tree_commit_path_hi_, patched_tree_commit_n_,
                                         dn_cch);
    if (!r.ok()) return r;
    if (cl.is_mutable()) {
      r = cl.register_mutable_u32_arg(cmd_id, 3u, &saved_dn_conv_pos_[l]);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cmd_id, 5u, &patched_tree_commit_path_lo_);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_tree_commit_path_hi_);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_tree_commit_n_);
      if (!r.ok()) return r;
    }
  }
  if (use_ple_) {
    const uint32_t ple_hist =
        (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;
    uint64_t cmd_id = 0ULL;
    if (cl.is_mutable()) {
      auto cid = cl.next_mutable_command_id();
      if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
      cmd_id = cid.value();
    }
    r = xe::seq::conv1d_ring_tree_commit(exec_nb, saved_engram_normed_dev_, FLAT,
                                         state_->engram_conv_state(), saved_engram_conv_pos_,
                                         ple_hist, patched_tree_commit_path_lo_,
                                         patched_tree_commit_path_hi_, patched_tree_commit_n_,
                                         FLAT);
    if (!r.ok()) return r;
    if (cl.is_mutable()) {
      r = cl.register_mutable_u32_arg(cmd_id, 3u, &saved_engram_conv_pos_);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cmd_id, 5u, &patched_tree_commit_path_lo_);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cmd_id, 6u, &patched_tree_commit_path_hi_);
      if (!r.ok()) return r;
      r = cl.register_mutable_u32_arg(cmd_id, 7u, &patched_tree_commit_n_);
      if (!r.ok()) return r;
    }
  }

  // 3. Compact QSA KV + idx_k_raw along winning path & append completed INT8/FP16 indexer pools.
  xe::seq::QsaTreeCommitMutArgs qsa_commit_mut{};
  if (cl.is_mutable()) {
    qsa_commit_mut.user = &cl;
    qsa_commit_mut.next_cmd_id = &cmdlist_next_id_cb;
    qsa_commit_mut.register_u32 = &cmdlist_reg_u32_cb;
    qsa_commit_mut.pos0_ptr = &patched_verify_pos0_;
    qsa_commit_mut.path_lo_ptr = &patched_tree_commit_path_lo_;
    qsa_commit_mut.path_hi_ptr = &patched_tree_commit_path_hi_;
    qsa_commit_mut.commit_n_ptr = &patched_tree_commit_n_;
    qsa_commit_mut.first_pool_ptr = &patched_tree_commit_first_pool_;
    qsa_commit_mut.num_new_pools_ptr = &patched_tree_commit_num_pools_;
  }
  for (uint32_t l = 0u; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) continue;
    auto& qs = state_->qsa_states()[l];
    const auto& q = weights_->layers()[l].qsa;
    if (!skip_idx_k && qs.idx_k_pool_i8 != nullptr && qs.idx_k_pool_scale_fp16 != nullptr) {
      r = xe::seq::qsa_tree_kv_and_pool_i8_commit(
          exec_nb, qs.k_cache, qs.v_cache, qs.idx_k_raw, q.idx_k_norm, qs.idx_k_pool,
          qs.idx_k_pool_i8, qs.idx_k_pool_scale_fp16, patched_verify_pos0_,
          patched_tree_commit_path_lo_, patched_tree_commit_path_hi_, patched_tree_commit_n_,
          kv_row_b, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool, cfg.rms_norm_eps,
          xe::seq::PagedKvDesc{}, cl.is_mutable() ? &qsa_commit_mut : nullptr);
      if (!r.ok()) return r;
    } else {
      auto kres = modules_->get_kernel(kModQsa, "qsa_tree_kv_compact_paged_kernel");
      if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
      ze_kernel_handle_t k = kres.value();
      const uint32_t kv_row_u32 = kv_row_b >> 2u;
      const uint32_t max_cols = std::max(kv_row_u32, idx_hd);
      const uint32_t* null_pt = nullptr;
      uint32_t a = 0u;
      r = ze_set_arg(k, a++, qs.k_cache); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, qs.v_cache); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, qs.idx_k_raw); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, patched_verify_pos0_); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, patched_tree_commit_path_lo_); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, patched_tree_commit_path_hi_); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, patched_tree_commit_n_); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, kv_row_u32); if (!r.ok()) return r;
      r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
      uint64_t cmd_id = 0ULL;
      if (cl.is_mutable()) {
        auto cid = cl.next_mutable_command_id();
        if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
        cmd_id = cid.value();
      }
      r = ze_launch_1d(exec_nb, k, (max_cols + 63u) / 64u, 64u);
      if (!r.ok()) return r;
      if (cl.is_mutable()) {
        r = cl.register_mutable_u32_arg(cmd_id, xe::seq::kQsaTreeKvCompactPagedPos0ArgIndex,
                                        &patched_verify_pos0_);
        if (!r.ok()) return r;
        r = cl.register_mutable_u32_arg(cmd_id, xe::seq::kQsaTreeKvCompactPagedPathLoArgIndex,
                                        &patched_tree_commit_path_lo_);
        if (!r.ok()) return r;
        r = cl.register_mutable_u32_arg(cmd_id, xe::seq::kQsaTreeKvCompactPagedPathHiArgIndex,
                                        &patched_tree_commit_path_hi_);
        if (!r.ok()) return r;
        r = cl.register_mutable_u32_arg(cmd_id, xe::seq::kQsaTreeKvCompactPagedCommitNArgIndex,
                                        &patched_tree_commit_n_);
        if (!r.ok()) return r;
      }
      if (!skip_idx_k && qs.idx_k_pool != nullptr && idx_hd <= 256u) {
        r = cl.append_barrier();
        if (!r.ok()) return r;
        auto pkres = modules_->get_kernel(kModQsa, "qsa_indexer_k_pool_kernel");
        if (!pkres.ok()) return Result<void>::Err(pkres.error(), pkres.message());
        ze_kernel_handle_t pk = pkres.value();
        const uint32_t max_new_pools = (xe::seq::kDeltaNetTapeMaxRows / kpool) + 1u;
        uint32_t pa = 0u;
        r = ze_set_arg(pk, pa++, qs.idx_k_raw); if (!r.ok()) return r;
        r = ze_set_arg(pk, pa++, q.idx_k_norm); if (!r.ok()) return r;
        r = ze_set_arg(pk, pa++, qs.idx_k_pool); if (!r.ok()) return r;
        r = ze_set_arg(pk, pa++, patched_tree_commit_first_pool_); if (!r.ok()) return r;
        r = ze_set_arg(pk, pa++, patched_tree_commit_num_pools_); if (!r.ok()) return r;
        r = ze_set_arg(pk, pa++, idx_hd); if (!r.ok()) return r;
        r = ze_set_arg(pk, pa++, cfg.qsa_rotary_dim); if (!r.ok()) return r;
        r = ze_set_arg(pk, pa++, cfg.qsa_rope_theta); if (!r.ok()) return r;
        r = ze_set_arg(pk, pa++, kpool); if (!r.ok()) return r;
        r = ze_set_arg(pk, pa++, cfg.rms_norm_eps); if (!r.ok()) return r;
        uint64_t p_cmd_id = 0ULL;
        if (cl.is_mutable()) {
          auto cid = cl.next_mutable_command_id();
          if (!cid.ok()) return Result<void>::Err(cid.error(), cid.message());
          p_cmd_id = cid.value();
        }
        r = ze_launch_1d(exec_nb, pk, max_new_pools, 64u);
        if (!r.ok()) return r;
        if (cl.is_mutable()) {
          r = cl.register_mutable_u32_arg(p_cmd_id, 3u, &patched_tree_commit_first_pool_);
          if (!r.ok()) return r;
          r = cl.register_mutable_u32_arg(p_cmd_id, 4u, &patched_tree_commit_num_pools_);
          if (!r.ok()) return r;
        }
      }
    }
  }

  r = cl.append_barrier();
  if (!r.ok()) return r;
  r = cl.close();
  if (!r.ok()) return r;
  g.recorded = true;
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::commit_tree_decision(uint32_t pos0,
                                                  const HybridCandidateTree& tree,
                                                  const TreeVerifyDecision& dec,
                                                  uint32_t mtp_kv_written,
                                                  bool skip_idx_k) {
#ifndef ARCJET_ENABLE_GPU
  (void)pos0; (void)tree; (void)dec; (void)mtp_kv_written; (void)skip_idx_k;
  return Result<void>::Ok();
#else
  const auto& cfg = weights_->config();
  const uint32_t L = cfg.num_hidden_layers;
  const uint32_t D = cfg.hidden_size;
  const uint32_t HC = cfg.hc_count;
  const uint32_t FLAT = HC * D;
  const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
  const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
  const uint32_t dn_cch = 2u * dn_kdim + dn_vdim;
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4u;
  const uint32_t idx_hd = weights_->indexer_head_dim();
  const uint32_t kv_row_b = static_cast<uint32_t>(
      kv_row_bytes(cfg.qsa_num_kv_heads, cfg.qsa_head_dim, state_->kv_quant_mode()));

  // v1.8 Review 1 (#9) + Re-Review 2 (#2): Synchronize blk.40 MTP QSA KV + INT8 pools BEFORE
  // overwriting `h_backbone_last_dev_`, leaving ZERO holes across Stage 0, Stage 1.5, EAGLE-3
  // branching trees, and blk.40 K=3 + Stage 3 Leaf Graft!
  const uint32_t old_mtp_seq = mtp_seq_len_;
  const uint32_t new_mtp_seq = (pos0 + dec.commit_n > 0u) ? (pos0 + dec.commit_n - 1u) : 0u;

  // Compact branching winning path rows in state_->res_hc_dev forward (`path_nodes[i] >= i` holds
  // for topological BFS tree ordering) so contiguous MTP KV upkeep reads rows [0..commit_n).
  bool path_is_branched = false;
  for (uint32_t i = 0u; i < dec.commit_n; ++i) {
    if (dec.path_nodes[i] != i) {
      path_is_branched = true;
      break;
    }
  }
  if (path_is_branched && dec.commit_n > 0u) {
    auto cr = rollback_cl_.reset();
    if (!cr.ok()) return cr;
    for (uint32_t i = 0u; i < dec.commit_n; ++i) {
      const uint32_t src_node = dec.path_nodes[i];
      if (src_node != i) {
        cr = rollback_cl_.append_memcpy(
            state_->res_hc_dev + static_cast<size_t>(i) * FLAT,
            state_->res_hc_dev + static_cast<size_t>(src_node) * FLAT,
            static_cast<size_t>(FLAT) * sizeof(float));
        if (!cr.ok()) return cr;
        if (dflash2_attached_ && dflash2_verify_taps_dev_ != nullptr) {
          for (uint32_t s = 0u; s < kDflash2MaxTaps; ++s) {
            float* slot_base_ptr =
                dflash2_verify_taps_dev_ +
                static_cast<size_t>(s) * kDflash2MaxVerifyTapRows * D;
            cr = rollback_cl_.append_memcpy(
                slot_base_ptr + static_cast<size_t>(i) * D,
                slot_base_ptr + static_cast<size_t>(src_node) * D,
                static_cast<size_t>(D) * sizeof(float));
            if (!cr.ok()) return cr;
          }
        }
        cr = rollback_cl_.append_barrier();
        if (!cr.ok()) return cr;
      }
    }
    cr = rollback_cl_.close();
    if (!cr.ok()) return cr;
    cr = rollback_cl_.execute_sync();
    if (!cr.ok()) return cr;
  }

  // Temporarily populate committed tokens in history for run_decode_mtp_kv_upkeep (RAII rollback
  // on any GPU failure before final commit, §2.5).
  struct TreeHistGuard {
    std::vector<uint32_t>* h = nullptr;
    uint32_t restore_len = 0u;
    bool committed = false;
    ~TreeHistGuard() {
      if (!committed && h != nullptr && h->size() > restore_len) {
        h->resize(restore_len);
      }
    }
  } th_guard{&state_->token_history(), pos0, false};
  state_->token_history().resize(pos0);
  for (uint32_t i = 0u; i < dec.commit_n; ++i) {
    state_->token_history().push_back(tree.tokens[dec.path_nodes[i]]);
  }

  const bool upkeep_usable = prompt_kv_enabled_ && zero_hole_mtp_kv_enabled_ && cfg_.enabled &&
                             ready_ && prompt_kv_batch_ > 0u && pk_ids_dev_ != nullptr &&
                             pk_eh_cat_dev_ != nullptr && pk_h_mtp_dev_ != nullptr;
  const uint32_t slot_ceiling = std::min(state_->max_seq_len(), mtp_slot_rows_);
  uint32_t valid_mtp_end = old_mtp_seq;
  MtpDecodeKvUpkeepPlan upkeep_plan =
      plan_tree_mtp_kv_upkeep(upkeep_usable, pos0, dec.commit_n, old_mtp_seq, mtp_kv_written,
                              path_is_branched, slot_ceiling, &valid_mtp_end);
  bool upkeep_filled = false;
  if (upkeep_plan.run) {
    auto ur = run_decode_mtp_kv_upkeep(upkeep_plan, &upkeep_filled);
    if (!ur.ok()) {
      zero_hole_mtp_kv_enabled_ = false;
    }
  }

  // Copy terminal winning node's hidden state -> h_backbone_last_dev_ for next draft step.
  const uint32_t term_row =
      path_is_branched ? ((dec.commit_n > 0u) ? (dec.commit_n - 1u) : 0u) : dec.terminal_node;

  // Zero any unpopulated MTP KV slots (dirty prefix when mtp_kv_written==0 AND unpopulated tail
  // [valid_mtp_end, new_mtp_seq) when upkeep did not run, plus INT8 pool refresh on pool ends).
  uint32_t z_lo = 0u;
  uint32_t z_hi = 0u;
  if (upkeep_filled) {
    if (mtp_kv_written == 0u && old_mtp_seq < upkeep_plan.slot_lo &&
        old_mtp_seq < mtp_kv_dirty_end_) {
      z_lo = old_mtp_seq;
      z_hi = std::min(upkeep_plan.slot_lo, mtp_kv_dirty_end_);
    }
  } else {
    z_lo = (mtp_kv_written == 0u) ? old_mtp_seq : valid_mtp_end;
    z_hi = new_mtp_seq;
  }

  // v1.8 spec-opt: Fast path via pre-recorded mutable `tree_commit_graphs[skip_idx_k]` whenever
  // no ad-hoc MTP KV slot zeroing is needed (eliminates 71-kernel CL record+close every step!).
  Result<void> r = Result<void>::Ok();
  bool used_mutable_tree_commit = false;
  if (mutable_supported_ && z_hi == z_lo && dec.commit_n > 0u) {
    patched_verify_pos0_ = pos0;
    patched_tree_commit_term_row_ = term_row;
    patched_tree_commit_path_lo_ = dec.path_lo;
    patched_tree_commit_path_hi_ = dec.path_hi;
    patched_tree_commit_n_ = dec.commit_n;
    const auto cspan = xe::seq::qsa_tree_commit_pool_span(pos0, dec.commit_n, kpool);
    patched_tree_commit_first_pool_ = cspan.first_pool;
    patched_tree_commit_num_pools_ = cspan.num_new_pools;

    CachedGraph& tcg = cur_slot_graphs().tree_commit_graphs[skip_idx_k ? 1u : 0u];
    if (!tcg.recorded) {
      r = ensure_mutable_cl(tcg);
      if (!r.ok()) return r;
      if (tcg.cl.is_mutable()) {
        r = record_tree_commit_graph(tcg, skip_idx_k);
        if (!r.ok()) return r;
      }
    }
    if (tcg.recorded && tcg.cl.is_mutable()) {
      r = tcg.cl.commit_mutable_updates();
      if (!r.ok()) return r;
      r = tcg.cl.execute_sync();
      if (!r.ok()) return r;
      used_mutable_tree_commit = true;
    }
  }

  if (!used_mutable_tree_commit) {
    r = tree_commit_cl_.reset();
    if (!r.ok()) return r;
    xe::XeExecContext exec_nb{};
    exec_nb.ctx = ctx_;
    exec_nb.modules = modules_;
    exec_nb.cmd_list = tree_commit_cl_.raw_cmd_list();
    exec_nb.auto_barrier = false;

    r = tree_commit_cl_.append_memcpy(
        h_backbone_last_dev_,
        state_->res_hc_dev + static_cast<size_t>(term_row) * FLAT,
        static_cast<size_t>(FLAT) * sizeof(float));
    if (!r.ok()) return r;

    if (z_hi > z_lo) {
      const uint32_t mtp_kv_u16 = static_cast<uint32_t>(mtp_kv_row_bytes_ / sizeof(uint16_t));
      xe::XeExecContext exec_b = exec_nb;
      exec_b.auto_barrier = true;
      for (uint32_t s = z_lo; s < z_hi; ++s) {
        r = xe::mtp::full_accept_commit(exec_b, state_->res_hc_dev, h_backbone_last_dev_, term_row,
                                        FLAT, mtp_qsa_state_.k_cache, mtp_qsa_state_.v_cache,
                                        mtp_qsa_state_.idx_k_raw, mtp_qsa_state_.idx_k_pool, 1u, s,
                                        mtp_kv_u16, idx_hd, kpool);
        if (!r.ok()) return r;
        if (mtp_i8_enabled_ && mtp_qsa_state_.idx_k_pool_i8 != nullptr &&
            mtp_qsa_state_.idx_k_pool_scale_fp16 != nullptr && kpool > 0u &&
            (s % kpool) == (kpool - 1u)) {
          r = xe::seq::qsa_indexer_k_pool_i8(exec_b, mtp_qsa_state_.idx_k_pool,
                                             mtp_qsa_state_.idx_k_pool_i8,
                                             mtp_qsa_state_.idx_k_pool_scale_fp16, s / kpool, 1u,
                                             idx_hd);
          if (!r.ok()) return r;
        }
      }
    }

    // Commit conv1d rings along winning path (DeltaNet hist=3 + Engram hist=9).
    for (uint32_t l = 0u; l < L; ++l) {
      if (!weights_->layers()[l].is_qsa) {
        auto& dns = state_->deltanet_states()[l];
        const auto& sl = saved_dn_slices_[l];
        r = xe::seq::conv1d_ring_tree_commit(exec_nb, sl.qkv_dev, sl.qkv_stride, dns.conv_state,
                                             saved_dn_conv_pos_[l], 3u, dec.path_lo, dec.path_hi,
                                             dec.commit_n, dn_cch);
        if (!r.ok()) return r;
      }
    }
    if (use_ple_) {
      const uint32_t ple_hist =
          (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;
      r = xe::seq::conv1d_ring_tree_commit(exec_nb, saved_engram_normed_dev_, FLAT,
                                           state_->engram_conv_state(), saved_engram_conv_pos_,
                                           ple_hist, dec.path_lo, dec.path_hi, dec.commit_n, FLAT);
      if (!r.ok()) return r;
    }

    // Compact QSA KV + idx_k_raw along winning path & append newly completed INT8 pools!
    // v1.8 Review 1 (#6): guard against `skip_idx_k` or null `idx_k_pool_i8` (where
    // `qsa_tree_kv_and_pool_i8_commit` would reject null pointers!).
    for (uint32_t l = 0u; l < L; ++l) {
      if (!weights_->layers()[l].is_qsa) continue;
      auto& qs = state_->qsa_states()[l];
      const auto& q = weights_->layers()[l].qsa;
      if (!skip_idx_k && qs.idx_k_pool_i8 != nullptr && qs.idx_k_pool_scale_fp16 != nullptr) {
        r = xe::seq::qsa_tree_kv_and_pool_i8_commit(
            exec_nb, qs.k_cache, qs.v_cache, qs.idx_k_raw, q.idx_k_norm, qs.idx_k_pool,
            qs.idx_k_pool_i8, qs.idx_k_pool_scale_fp16, pos0, dec.path_lo, dec.path_hi,
            dec.commit_n, kv_row_b, idx_hd, cfg.qsa_rotary_dim, cfg.qsa_rope_theta, kpool,
            cfg.rms_norm_eps);
        if (!r.ok()) return r;
      } else if (dec.commit_n > 0u) {
        auto kres = modules_->get_kernel(kModQsa, "qsa_tree_kv_compact_paged_kernel");
        if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
        ze_kernel_handle_t k = kres.value();
        const uint32_t kv_row_u32 = kv_row_b >> 2u;
        const uint32_t max_cols = std::max(kv_row_u32, idx_hd);
        const uint32_t* null_pt = nullptr;
        uint32_t a = 0u;
        r = ze_set_arg(k, a++, qs.k_cache); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, qs.v_cache); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, qs.idx_k_raw); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, null_pt); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, 0u); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, pos0); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, dec.path_lo); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, dec.path_hi); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, dec.commit_n); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, kv_row_u32); if (!r.ok()) return r;
        r = ze_set_arg(k, a++, idx_hd); if (!r.ok()) return r;
        r = ze_launch_1d(exec_nb, k, (max_cols + 63u) / 64u, 64u);
        if (!r.ok()) return r;
        if (!skip_idx_k && qs.idx_k_pool != nullptr && idx_hd <= 256u) {
          const auto span = xe::seq::qsa_tree_commit_pool_span(pos0, dec.commit_n, kpool);
          if (span.num_new_pools > 0u) {
            r = tree_commit_cl_.append_barrier();
            if (!r.ok()) return r;
            auto pkres = modules_->get_kernel(kModQsa, "qsa_indexer_k_pool_kernel");
            if (!pkres.ok()) return Result<void>::Err(pkres.error(), pkres.message());
            ze_kernel_handle_t pk = pkres.value();
            uint32_t pa = 0u;
            r = ze_set_arg(pk, pa++, qs.idx_k_raw); if (!r.ok()) return r;
            r = ze_set_arg(pk, pa++, q.idx_k_norm); if (!r.ok()) return r;
            r = ze_set_arg(pk, pa++, qs.idx_k_pool); if (!r.ok()) return r;
            r = ze_set_arg(pk, pa++, span.first_pool); if (!r.ok()) return r;
            r = ze_set_arg(pk, pa++, span.num_new_pools); if (!r.ok()) return r;
            r = ze_set_arg(pk, pa++, idx_hd); if (!r.ok()) return r;
            r = ze_set_arg(pk, pa++, cfg.qsa_rotary_dim); if (!r.ok()) return r;
            r = ze_set_arg(pk, pa++, cfg.qsa_rope_theta); if (!r.ok()) return r;
            r = ze_set_arg(pk, pa++, kpool); if (!r.ok()) return r;
            r = ze_set_arg(pk, pa++, cfg.rms_norm_eps); if (!r.ok()) return r;
            r = ze_launch_1d(exec_nb, pk, span.num_new_pools, 64u);
            if (!r.ok()) return r;
          }
        }
      }
    }

    r = tree_commit_cl_.append_barrier();
    if (!r.ok()) return r;
    r = tree_commit_cl_.close();
    if (!r.ok()) return r;
    r = tree_commit_cl_.execute_sync();
    if (!r.ok()) return r;
  }

  // Defer DeltaNet S commit into next step's TreeWY kernel (HCW_LAZY), or flush immediately if off.
  lazy_dn_state_.defer_commit(dec.commit_n, dec.path_lo, dec.path_hi);
  if (!hcw_lazy_enabled_) {
    r = flush_lazy_deltanet_commit();
    if (!r.ok()) return r;
  }

  // Advance host state counters atomically after GPU commit succeeds (§2.5).
  th_guard.committed = true;
  for (uint32_t l = 0u; l < L; ++l) {
    if (!weights_->layers()[l].is_qsa) {
      state_->deltanet_states()[l].conv_pos = (saved_dn_conv_pos_[l] + dec.commit_n) % 3u;
    }
  }
  if (use_ple_) {
    const uint32_t ple_hist =
        (Qwen4Config::ple_conv_kernel_size - 1u) * Qwen4Config::ple_dilation;
    state_->engram_conv_pos() = (saved_engram_conv_pos_ + dec.commit_n) % ple_hist;
  }
  state_->set_seq_len(pos0 + dec.commit_n);
  if (!skip_idx_k && state_->qsa_indexer_i8_enabled() && weights_->indexer_n_heads() == 4u &&
      weights_->indexer_head_dim() == 128u) {
    const uint32_t pool_end = (pos0 + dec.commit_n) / kpool;
    for (auto& bp : state_->qsa_i8_built_pools()) bp = pool_end;
  }
  mtp_seq_len_ = new_mtp_seq;
  if (mtp_i8_enabled_) {
    const uint32_t cap_pools = new_mtp_seq / kpool;
    if (mtp_i8_built_pools_ > cap_pools) mtp_i8_built_pools_ = cap_pools;
  }
  if (eagle3_drafter_.is_loaded() && !eagle3_aux_host_.empty() &&
      eagle3_commit_aux_scratch_.size() >= static_cast<size_t>(dec.commit_n) * 3u * D) {
    // v1.8 Review 1 (#12): If a secondary/branch node was accepted, invalidate the pre-submitted
    // linear async `fc.q8` cache via `rewind(pos0)` before pushing accepted branch aux rows!
    if (eagle3_decision_diverges_from_linear_prefix(dec, eagle3_last_async_lin_n_)) {
      (void)eagle3_drafter_.rewind(pos0);
    }
    for (uint32_t i = 0u; i < dec.commit_n; ++i) {
      const uint32_t node = dec.path_nodes[i];
      std::memcpy(eagle3_commit_aux_scratch_.data() + static_cast<size_t>(i) * 3u * D,
                  eagle3_aux_host_.data() + static_cast<size_t>(node) * 3u * D,
                  static_cast<size_t>(3u * D) * sizeof(float));
    }
    if (eagle3_drafter_.aux_positions() == pos0) {
      auto pa = eagle3_drafter_.push_aux(eagle3_commit_aux_scratch_.data(), dec.commit_n);
      if (!pa.ok()) return pa;
    }
  }
  if (dflash2_attached_ && dflash2_provider_ != nullptr && dec.commit_n > 0u) {
    auto tr = dflash2_append_committed_taps(pos0, dec.commit_n);
    if (!tr.ok()) return tr;
  }
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::normalize_recurrent_state() {
  // v1.8 T08: ALWAYS materialize any pending HCW_LAZY DeltaNet commit BEFORE checking ssm_parity_
  // or exposing state_->recurrent_arena_dev() to checkpoints / slot parks / prefill / rewind!
  auto fl = flush_lazy_deltanet_commit();
  if (!fl.ok()) return fl;
  if (rollback_mode_ != MtpRollbackMode::kPingPongTape || ssm_parity_ == 0u || !allocator_ ||
      !state_ || !ctx_) {
    return Result<void>::Ok();
  }
#ifndef ARCJET_ENABLE_GPU
  ssm_parity_ = 0u;
  return Result<void>::Ok();
#else
  const auto& cfg = weights_->config();
  const bool dn_bf16 = state_->deltanet_state_bf16();
  const uint64_t ssm_bytes = static_cast<uint64_t>(cfg.deltanet_num_v_heads) *
                             cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim *
                             (dn_bf16 ? sizeof(uint16_t) : sizeof(float));

  auto r = rollback_cl_.reset();
  if (!r.ok()) return r;
  for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    if (weights_->layers()[l].is_qsa) continue;
    if (dn_bf16 && ssm_shadow_layer_bf16_[l] != nullptr) {
      r = rollback_cl_.append_memcpy(state_->deltanet_states()[l].ssm_state_bf16,
                                     ssm_shadow_layer_bf16_[l], ssm_bytes);
      if (!r.ok()) return r;
    } else if (!dn_bf16 && ssm_shadow_layer_[l] != nullptr) {
      r = rollback_cl_.append_memcpy(state_->deltanet_states()[l].ssm_state, ssm_shadow_layer_[l],
                                     ssm_bytes);
      if (!r.ok()) return r;
    }
  }
  r = rollback_cl_.close();
  if (!r.ok()) return r;
  r = rollback_cl_.execute_sync();
  if (!r.ok()) return r;
  ssm_parity_ = 0u;
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::append_park_recurrent_copies(runtime::PreRecordedCmdList& cl,
                                                          uint8_t* dst_rec_dev,
                                                          uint64_t rec_arena_bytes) {
#ifndef ARCJET_ENABLE_GPU
  (void)cl;
  (void)dst_rec_dev;
  (void)rec_arena_bytes;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (state_ == nullptr || weights_ == nullptr || ctx_ == nullptr || modules_ == nullptr ||
      dst_rec_dev == nullptr || rec_arena_bytes == 0ULL) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "append_park_recurrent_copies: invalid runner state or dst");
  }
  const auto& cfg = weights_->config();
  const uint32_t L = cfg.num_hidden_layers;
  xe::XeExecContext exec_nb{};
  exec_nb.ctx = ctx_;
  exec_nb.modules = modules_;
  exec_nb.cmd_list = cl.raw_cmd_list();
  exec_nb.auto_barrier = false;

  auto append_fast_copy = [&](void* dst, const void* src, uint64_t bytes) -> Result<void> {
    if (bytes == 0ULL) return Result<void>::Ok();
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | bytes) & 15ULL) ==
        0ULL) {
      return xe::mtp::copy_f4(exec_nb, dst, src, bytes);
    }
    return cl.append_memcpy(dst, src, static_cast<size_t>(bytes));
  };

  // 1. Materialize any pending HCW_LAZY DeltaNet commit into the authoritative S buffer inside
  //    the SAME command list (followed by a barrier before reading S).
  if (lazy_dn_state_.has_pending()) {
    const uint32_t slot = lazy_dn_state_.pending_slot & 1u;
    const uint32_t commit_n = lazy_dn_state_.pending_commit_n;
    const uint32_t path_lo = lazy_dn_state_.pending_path_lo;
    const uint32_t path_hi = lazy_dn_state_.pending_path_hi;
    for (uint32_t l = 0u; l < L; ++l) {
      if (weights_->layers()[l].is_qsa) continue;
      auto& dns = state_->deltanet_states()[l];
      const float* k_dev =
          (l < saved_dn_k_slots_[slot].size() && saved_dn_k_slots_[slot][l] != nullptr)
              ? saved_dn_k_slots_[slot][l]
              : saved_dn_slices_[l].k_dev;
      const float* td_dev =
          (l < tape_delta_slots_[slot].size() && tape_delta_slots_[slot][l] != nullptr)
              ? tape_delta_slots_[slot][l]
              : tape_delta_layer_[l];
      const float* tc_dev =
          (l < tape_decay_slots_[slot].size() && tape_decay_slots_[slot][l] != nullptr)
              ? tape_decay_slots_[slot][l]
              : tape_decay_layer_[l];
      auto r = xe::seq::flush_lazy_deltanet_commit(
          exec_nb, k_dev, td_dev, tc_dev, dns.ssm_state,
          (l < ssm_shadow_layer_.size()) ? ssm_shadow_layer_[l] : nullptr, ssm_parity_, path_lo,
          path_hi, commit_n, cfg.deltanet_num_k_heads, cfg.deltanet_head_k_dim,
          cfg.deltanet_num_v_heads, cfg.deltanet_head_v_dim);
      if (!r.ok()) return r;
    }
    auto br = cl.append_barrier();
    if (!br.ok()) return br;
  }

  // 2. When ping-pong parity is odd, copy authoritative S directly from `ssm_shadow_layer_` and
  //    conv/Engram rings from `recurrent_arena_dev()` into `dst_rec_dev` in ONE pass (avoiding
  //    120 MiB double-copy through `state_->recurrent_arena_dev()` since `park_sequence` clears
  //    `recurrent_live_ = false`). When parity is even, stream the whole contiguous arena in 1 op.
  if (has_pending_shadow_parity()) {
    const auto* arena0 = static_cast<const uint8_t*>(state_->recurrent_arena_dev());
    const bool dn_bf16 = state_->deltanet_state_bf16();
    const uint64_t ssm_bytes = static_cast<uint64_t>(cfg.deltanet_num_v_heads) *
                               cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim *
                               (dn_bf16 ? sizeof(uint16_t) : sizeof(float));
    const uint32_t dn_kdim = cfg.deltanet_num_k_heads * cfg.deltanet_head_k_dim;
    const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
    const uint64_t conv_bytes = 3ULL * (2u * dn_kdim + dn_vdim) * sizeof(float);
    const uint64_t eng_bytes =
        static_cast<uint64_t>(kPleRingRows) * cfg.hc_count * cfg.hidden_size * sizeof(float);

    for (uint32_t l = 0u; l < L; ++l) {
      if (weights_->layers()[l].is_qsa) continue;
      const auto& dns = state_->deltanet_states()[l];
      if (dn_bf16 && dns.ssm_state_bf16 != nullptr) {
        const void* src_s =
            (l < ssm_shadow_layer_bf16_.size() && ssm_shadow_layer_bf16_[l] != nullptr)
                ? static_cast<const void*>(ssm_shadow_layer_bf16_[l])
                : static_cast<const void*>(dns.ssm_state_bf16);
        const uint64_t s_off =
            static_cast<uint64_t>(reinterpret_cast<const uint8_t*>(dns.ssm_state_bf16) - arena0);
        auto r = append_fast_copy(dst_rec_dev + s_off, src_s, ssm_bytes);
        if (!r.ok()) return r;
      } else if (!dn_bf16 && dns.ssm_state != nullptr) {
        const void* src_s = (l < ssm_shadow_layer_.size() && ssm_shadow_layer_[l] != nullptr)
                                ? static_cast<const void*>(ssm_shadow_layer_[l])
                                : static_cast<const void*>(dns.ssm_state);
        const uint64_t s_off =
            static_cast<uint64_t>(reinterpret_cast<const uint8_t*>(dns.ssm_state) - arena0);
        auto r = append_fast_copy(dst_rec_dev + s_off, src_s, ssm_bytes);
        if (!r.ok()) return r;
      }
      if (dns.conv_state != nullptr) {
        const uint64_t c_off =
            static_cast<uint64_t>(reinterpret_cast<const uint8_t*>(dns.conv_state) - arena0);
        auto r = append_fast_copy(dst_rec_dev + c_off, dns.conv_state, conv_bytes);
        if (!r.ok()) return r;
      }
    }
    if (state_->engram_conv_state() != nullptr) {
      const uint64_t e_off = static_cast<uint64_t>(
          reinterpret_cast<const uint8_t*>(state_->engram_conv_state()) - arena0);
      auto r = append_fast_copy(dst_rec_dev + e_off, state_->engram_conv_state(), eng_bytes);
      if (!r.ok()) return r;
    }
    return Result<void>::Ok();
  }

  return append_fast_copy(dst_rec_dev, state_->recurrent_arena_dev(), rec_arena_bytes);
#endif
}

Result<void> Qwen4MtpRunner::append_hc_combine_rms_norm_f4(
    const xe::XeExecContext& exec_nb,
    float* res_hc_dev,
    const float* y_dev,
    const float* inject_dev,
    const float* w_norm_dev,
    float* x_norm_dev,
    uint32_t T,
    uint32_t hc_count,
    uint32_t hidden_size,
    float eps) const {
#ifndef ARCJET_ENABLE_GPU
  (void)exec_nb;
  (void)res_hc_dev;
  (void)y_dev;
  (void)inject_dev;
  (void)w_norm_dev;
  (void)x_norm_dev;
  (void)T;
  (void)hc_count;
  (void)hidden_size;
  (void)eps;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (modules_ == nullptr) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR,
                             "append_hc_combine_rms_norm_f4: null modules");
  }
  return launch_hc_combine_rms_norm_f4(exec_nb, modules_, res_hc_dev, y_dev, inject_dev,
                                       w_norm_dev, x_norm_dev, T, hc_count, hidden_size, eps);
#endif
}

Result<void> Qwen4MtpRunner::append_two_level_lm_head_gpu(
    const xe::XeExecContext& exec,
    const float* mixed_dev,
    uint32_t M,
    uint32_t k2,
    uint32_t* argmax_ids_dev,
    float* scatter_logits_dev,
    uint32_t scatter_vocab_stride) const {
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  (void)mixed_dev;
  (void)M;
  (void)k2;
  (void)argmax_ids_dev;
  (void)scatter_logits_dev;
  (void)scatter_vocab_stride;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!has_two_level_lm_head_gpu_ready() || mixed_dev == nullptr || M == 0u ||
      M > xe::gemv::kTwoLevelGpuMaxM) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "append_two_level_lm_head_gpu: invalid args or 2LVL GPU not ready");
  }
  const uint32_t V = weights_->config().vocab_size;
  const uint32_t k1 = std::min<uint32_t>(V, xe::gemv::kTwoLevelDefaultK1);
  const uint32_t k2_eff = std::min<uint32_t>(V, std::max<uint32_t>(1u, k2));
  xe::gemv::TwoLevelHeadGpuOutput tl_out{};
  tl_out.argmax_ids_dev = argmax_ids_dev;
  tl_out.cand_ids_dev = two_level_cand_ids_dev_;
  tl_out.cand_logits_dev = two_level_cand_logits_dev_;
  if (scatter_logits_dev != nullptr) {
    tl_out.scatter_logits_dev = scatter_logits_dev;
    tl_out.scatter_vocab_stride = (scatter_vocab_stride > 0u) ? scatter_vocab_stride : V;
  }
  return xe::gemv::two_level_head_gpu_screen_and_refine(
      exec, weights_->two_level_lm_head_gpu(), mixed_dev, M, k1, k2_eff, two_level_scratch_,
      tl_out, /*forced_row_ids_dev=*/nullptr);
#endif
}

Result<void> Qwen4MtpRunner::score_two_level_cpu_greedy(uint32_t M, uint32_t* argmax_out) {
  if (!has_two_level_lm_head_cpu_ready() || weights_->two_level_lm_head() == nullptr ||
      argmax_out == nullptr || M == 0u || M > xe::gemv::kTwoLevelMaxM) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "score_two_level_cpu_greedy: invalid args or 2LVL CPU not ready");
  }
  return score_verify_rows_two_level_cpu(*weights_->two_level_lm_head(), verify_mixed_host_, M,
                                         /*is_greedy=*/true, /*forced_row_ids=*/nullptr,
                                         argmax_out, /*topk_out=*/nullptr);
}

uint32_t Qwen4MtpRunner::pick_deterministic_drafts(uint32_t cur_token,
                                                   uint32_t neural_k,
                                                   uint32_t max_rem,
                                                   const TokenConstraint* constraint,
                                                   uint32_t* drafts,
                                                   bool* forced,
                                                   uint32_t* matched_n,
                                                   uint32_t* forced_only_len) {
  const uint32_t V = weights_->config().vocab_size;
  const uint32_t lookup_max_k =
      cfg_.adaptive_k ? std::min<uint32_t>(kMaxDraftK, max_rem - 1u) : neural_k;
  const uint32_t min_k_req = cfg_.adaptive_k ? std::min<uint32_t>(2u, lookup_max_k) : lookup_max_k;
  const bool fuse_enabled = parse_grammar_fuse_mtp_env(std::getenv("ARCJET_GRAMMAR_FUSE_MTP"));
  return fuse_forced_and_lookup_drafts(
      cur_token, state_->token_history().data(), state_->token_history().size(), lookup_max_k,
      min_k_req, V, constraint, &lookup_proposer_, cfg_.prompt_lookup, fuse_enabled, drafts,
      forced, matched_n, forced_only_len);
}

const float* Qwen4MtpRunner::download_verify_logits_row(uint32_t row) {
  if (row >= verify_rows_cap_ || verify_logits_dev_ == nullptr || verify_logits_host_ == nullptr) {
    return nullptr;
  }
  const uint32_t V = weights_->config().vocab_size;
#ifdef ARCJET_ENABLE_GPU
  // v1.6 Ticket 07: if the verify step used Screened LM Head (pruned rows = -INF) and a grammar
  // constraint refused the top token, compute the exact full-vocab W8_XE logits for this single
  // row from `state_->mixed_dev[row]` before downloading so grammar redraws remain 100% bit-exact.
  if (last_verify_used_screened_ && state_ != nullptr && weights_ != nullptr &&
      state_->mixed_dev != nullptr && ctx_ != nullptr && modules_ != nullptr) {
    const uint32_t D = weights_->config().hidden_size;
    auto cr = rollback_cl_.reset();
    if (cr.ok()) {
      xe::XeExecContext ex{};
      ex.ctx = ctx_;
      ex.modules = modules_;
      ex.cmd_list = rollback_cl_.raw_cmd_list();
      ex.auto_barrier = true;
      cr = xe::gemv::matvec_f32(ex, weights_->lm_head(),
                                state_->mixed_dev + static_cast<size_t>(row) * D,
                                verify_logits_dev_ + static_cast<size_t>(row) * V);
      if (cr.ok()) cr = rollback_cl_.close();
      if (cr.ok()) cr = rollback_cl_.execute_sync();
    }
    if (!cr.ok()) return nullptr;
  }
#endif
  // Always stage single-row downloads into offset 0 of `verify_logits_host_` so wide rows
  // (`row >= kMaxVerifyM`) never overflow the 5-row narrow host staging buffer!
  float* dst = verify_logits_host_;
  auto r = allocator_->download_from_device(dst, verify_logits_dev_ + static_cast<size_t>(row) * V,
                                            static_cast<size_t>(V) * sizeof(float));
  return r.ok() ? dst : nullptr;
}

const float* Qwen4MtpRunner::fetch_verify_row(uint32_t row) {
  return download_verify_logits_row(row);
}

void Qwen4MtpRunner::record_draft_source_stats(bool used_lookup, bool forced, uint32_t matched_n,
                                               uint32_t K, uint32_t accepted) {
  if (forced) {
    stats_.forced_steps++;
    stats_.forced_proposals += K;
    stats_.forced_accepted += accepted;
  } else if (used_lookup) {
    stats_.lookup_steps++;
    stats_.lookup_proposals += K;
    stats_.lookup_accepted += accepted;
    lookup_proposer_.observe_outcome(matched_n, K, accepted);
  } else if (cfg_.prompt_lookup) {
    lookup_proposer_.tick_fallback_step();
  }
  stats_.lookup_index_bytes = lookup_proposer_.memory_bytes();
  stats_.lookup_work_ms = lookup_proposer_.work_ms();
}

Result<void> Qwen4MtpRunner::run_draft_step1_screened_root(
    uint32_t cur_token,
    MtpRootCandidates& out_root,
    xe::gemv::TokenSelectTopKOutput* out_sparse) {
  out_root = MtpRootCandidates{};
#ifndef ARCJET_ENABLE_GPU
  (void)cur_token; (void)out_sparse;
  return Result<void>::Ok();
#else
  draft_root_logits_scratch_.clear();
  auto& logits = draft_root_logits_scratch_;
  uint32_t best_tok = 0u;
  auto r = run_mtp_draft_step(cur_token, h_backbone_last_dev_, mtp_seq_len_,
                              /*argmax_only=*/false, /*use_draft_head=*/true, &best_tok, &logits);
  if (!r.ok()) return r;
  if (logits.empty()) {
    out_root.valid = true;
    out_root.count = 1u;
    out_root.ids[0] = best_tok;
    out_root.probs[0] = 1.0f;
    return Result<void>::Ok();
  }

  float max_l = -std::numeric_limits<float>::infinity();
  std::array<std::pair<float, uint32_t>, 3> top3{
      {{-std::numeric_limits<float>::infinity(), 0u},
       {-std::numeric_limits<float>::infinity(), 0u},
       {-std::numeric_limits<float>::infinity(), 0u}}};
  for (uint32_t i = 0u; i < static_cast<uint32_t>(logits.size()); ++i) {
    const float v = logits[i];
    if (!std::isfinite(v)) continue;
    if (v > max_l) max_l = v;
    if (v > top3[2].first) {
      top3[2] = {v, draft_row_to_token(i)};
      if (top3[2].first > top3[1].first) std::swap(top3[2], top3[1]);
      if (top3[1].first > top3[0].first) std::swap(top3[1], top3[0]);
    }
  }
  double z = 0.0;
  for (float v : logits) {
    if (std::isfinite(v)) z += std::exp(static_cast<double>(v - max_l));
  }
  const double inv_z = (z > 0.0) ? (1.0 / z) : 0.0;
  out_root.valid = true;
  out_root.count = 0u;
  for (uint32_t j = 0u; j < 3u; ++j) {
    if (std::isfinite(top3[j].first)) {
      out_root.ids[out_root.count] = top3[j].second;
      out_root.probs[out_root.count] =
          static_cast<float>(std::exp(static_cast<double>(top3[j].first - max_l)) * inv_z);
      ++out_root.count;
    }
  }
  if (out_sparse != nullptr) {
    *out_sparse = xe::gemv::TokenSelectTopKOutput{};
    out_sparse->header.count = out_root.count;
    for (uint32_t j = 0u; j < out_root.count; ++j) {
      out_sparse->candidates[j].id = out_root.ids[j];
      out_sparse->candidates[j].logit = top3[j].first;
    }
  }
  return Result<void>::Ok();
#endif
}

Result<void> Qwen4MtpRunner::try_v18_cascade_step_greedy(uint32_t cur_token,
                                                         uint32_t pos0,
                                                         uint32_t max_rem,
                                                         uint32_t neural_k,
                                                         TokenConstraint* constraint,
                                                         std::vector<uint32_t>& emitted_out,
                                                         bool* handled) {
  *handled = false;
  const auto& cfg = weights_->config();
  const bool mrope_active = (state_ != nullptr && state_->rope().active());
  if (!v18_cascade_vision_allows_step(mrope_active, tree_linear_fast_enabled_)) {
    return Result<void>::Ok();
  }
  if (!v18_cascade_step_eligible(treewy_enabled_, max_rem,
                                 constraint != nullptr && constraint->active(), pos0,
                                 cfg.indexer_budget, state_->qsa_indexer_i8_enabled(),
                                 /*sampled=*/false, 0.0f, 0u)) {
    return Result<void>::Ok();
  }
  const auto t_step0 = std::chrono::steady_clock::now();
  const double record_ms_before = stats_.verify_record_ms + stats_.draft_record_ms;

  // v1.8 Review 1 (#15): Only pass Eagle3CpuDrafter when its aux queue matches pos0!
  Eagle3CpuDrafter* active_e3 =
      (eagle3_drafter_.is_loaded() && eagle3_drafter_.aux_positions() == pos0) ? &eagle3_drafter_
                                                                               : nullptr;

  // v1.8 T08b: Zero-alloc history view — when EAGLE-3 is inactive, pass prefix + tail directly
  // via `has_tail_token=true` (0 copy, 0 mutation, 0 allocs at any context length up to 524K+).
  auto& hist = state_->token_history();
  const uint32_t* h_ptr = nullptr;
  size_t h_len = 0u;
  bool use_tail_token = false;
  struct TempPushGuard {
    std::vector<uint32_t>* v = nullptr;
    ~TempPushGuard() { if (v != nullptr) v->pop_back(); }
  } push_guard;
  if (active_e3 == nullptr) {
    h_ptr = hist.data();
    h_len = std::min<size_t>(hist.size(), pos0);
    use_tail_token = true;
  } else if (hist.size() == pos0 && hist.capacity() > pos0) {
    hist.push_back(cur_token);
    push_guard.v = &hist;
    h_ptr = hist.data();
    h_len = hist.size();
  } else {
    cascade_hist_scratch_.clear();
    const size_t copy_n = std::min<size_t>(hist.size(), pos0);
    cascade_hist_scratch_.insert(cascade_hist_scratch_.end(), hist.begin(),
                                 hist.begin() + static_cast<std::ptrdiff_t>(copy_n));
    cascade_hist_scratch_.push_back(cur_token);
    h_ptr = cascade_hist_scratch_.data();
    h_len = cascade_hist_scratch_.size();
  }

  V18CascadeContext cctx{};
  cctx.cur_token = cur_token;
  cctx.history = h_ptr;
  cctx.history_len = h_len;
  cctx.max_rem = std::min<uint32_t>(std::min<uint32_t>(max_rem, kMaxTreeNodes), verify_rows_cap_);
  cctx.ngram_cascade_enabled =
      v18_effective_ngram_cascade_enabled(ngram_cascade_enabled_, cfg_.prompt_lookup);
  cctx.sampled_mode = false;
  cctx.has_tail_token = use_tail_token;
  cctx.neural_k = (neural_k > 0u) ? std::min<uint32_t>(neural_k, kMaxDraftK) : 3u;
  {
    constexpr uint32_t kTokToolCallOpen = 248058u;
    constexpr uint32_t kTokToolCallClose = 248059u;
    constexpr uint32_t kTokThinkOpen = 248068u;
    constexpr uint32_t kTokThinkClose = 248069u;
    CopyPhase cur_phase = CopyPhase::kProse;
    if (use_tail_token && cur_token == kTokThinkOpen) {
      cur_phase = CopyPhase::kThink;
    } else if (use_tail_token && cur_token == kTokToolCallOpen) {
      cur_phase = CopyPhase::kCodeOrTool;
    } else if (use_tail_token && (cur_token == kTokThinkClose || cur_token == kTokToolCallClose)) {
      cur_phase = CopyPhase::kProse;
    } else {
      cur_phase = infer_copy_phase(/*constraint_active=*/false, h_ptr, h_len);
    }
    if (cur_phase == CopyPhase::kThink) {
      in_think_phase_ = true;
      cctx.is_code_or_tool = false;
    } else {
      if (in_think_phase_) {
        in_think_phase_ = false;
        ngram_cascade_.on_phase_exit_think();
      }
      cctx.is_code_or_tool =
          (cur_phase == CopyPhase::kCodeOrTool) || last_prompt_is_code_or_tool_;
    }
  }

  struct CascadeStepCb {
    Qwen4MtpRunner* self;
    uint32_t cur_tok;
  } cb_ctx{this, cur_token};
  V18CascadeCallbacks cbs{};
  cbs.user = &cb_ctx;
  cbs.blk40_root_fn = [](void* u, MtpRootCandidates& out_root,
                         xe::gemv::TokenSelectTopKOutput* out_sparse) -> Result<void> {
    auto* c = static_cast<CascadeStepCb*>(u);
    return c->self->run_draft_step1_screened_root(c->cur_tok, out_root, out_sparse);
  };
  cbs.blk40_fallback_fn = [](void* u, uint32_t k, uint32_t* out_toks,
                             uint32_t* out_n) -> Result<void> {
    auto* c = static_cast<CascadeStepCb*>(u);
    const uint32_t req_k = std::min<uint32_t>(k, kMaxDraftK);
    auto dr = c->self->run_draft_chain_greedy(c->cur_tok, req_k, out_toks);
    if (!dr.ok()) return dr;
    *out_n = req_k;
    return Result<void>::Ok();
  };

  const auto t0 = std::chrono::steady_clock::now();
  auto pr = propose_v18_cascade_tree_into(cctx, ngram_cascade_, active_e3, cbs,
                                          v18_cascade_result_scratch_);
  if (push_guard.v != nullptr) {
    push_guard.v->pop_back();
    push_guard.v = nullptr;
  }
  if (!pr.ok()) return pr;
  const auto& cres = v18_cascade_result_scratch_;
  if (cres.tree.active_b <= 1u) return Result<void>::Ok();
  const auto t1 = std::chrono::steady_clock::now();

  const bool use_linear_fast = v18_cascade_should_use_linear_verify(
      cres.tree, active_e3 != nullptr, /*sampled=*/false, verify_rows_cap_, verify_topk_cap_,
      tree_linear_fast_enabled_);
  std::array<uint32_t, kMaxTreeNodes> argmax_rows{};
  TreeVerifyDecision dec{};
  std::chrono::steady_clock::time_point t2{};
  uint32_t verify_drafted_n = cres.tree.active_b - 1u;
  if (use_linear_fast) {
    const uint32_t k_drafted = cres.tree.active_b - 1u;
    const bool can_conf_stop =
        cres.used_blk40_fallback && !cres.tree.is_tree && cres.stage == NgramStage::kNone &&
        (last_draft_conf_count_ >= k_drafted);
    DraftStopDecision stop_dec{};
    stop_dec.verify_tokens = k_drafted;
    stop_dec.verify_rows = cres.tree.active_b;
    stop_dec.emit_bonus_at_leaf = true;
    if (can_conf_stop && draft_stop_cfg_.enabled) {
      stop_dec = evaluate_draft_stop(draft_stop_cfg_, last_draft_pmax_.data(),
                                     last_draft_qx_.data(), k_drafted, /*sampled=*/false);
    }
    auto vr = run_verify_batch(cres.tree.tokens.data(), stop_dec.verify_rows,
                               VerifyReadoutMode::kGreedyArgmax, argmax_rows.data());
    if (!vr.ok()) return vr;
    t2 = std::chrono::steady_clock::now();
    if (stop_dec.truncated) {
      dec = verify_v18_cascade_linear_greedy_decision(cres.tree, stop_dec.verify_tokens,
                                                      argmax_rows.data(), constraint);
      stats_.draft_conf_truncations++;
      stats_.draft_conf_rows_saved += (cres.tree.active_b - stop_dec.verify_rows);
      verify_drafted_n = stop_dec.verify_tokens;
    } else {
      dec = verify_tree_greedy(cres.tree, argmax_rows.data());
      apply_dormant_constraint_to_tree_decision(dec, cres.tree, constraint);
    }
    auto cr = commit_and_rollback(pos0, stop_dec.verify_rows, dec.accepted_count,
                                  /*skipped_mtp_draft=*/(cres.mtp_kv_written == 0u),
                                  /*mtp_kv_written_override=*/static_cast<int32_t>(cres.mtp_kv_written));
    if (!cr.ok()) return cr;
    if (dflash2_attached_ && dflash2_provider_ != nullptr) {
      auto tr = dflash2_append_committed_taps(pos0, dec.accepted_count + 1u);
      if (!tr.ok()) return tr;
    }
    if (draft_log_fp_ != nullptr && can_conf_stop) {
      record_draft_log_step(pos0, /*sampled=*/false, k_drafted, stop_dec.verify_tokens,
                            stop_dec.verify_rows, stop_dec.emit_bonus_at_leaf, dec.accepted_count,
                            static_cast<uint32_t>(dec.emitted_tokens.size()),
                            last_draft_pmax_.data(), last_draft_qx_.data());
    }
  } else {
    if (mrope_active) return Result<void>::Ok();
    auto vr = run_verify_tree_batch(cres.tree, VerifyReadoutMode::kGreedyArgmax, argmax_rows.data());
    if (!vr.ok()) return vr;
    t2 = std::chrono::steady_clock::now();
    dec = verify_tree_greedy(cres.tree, argmax_rows.data());
    apply_dormant_constraint_to_tree_decision(dec, cres.tree, constraint);
    auto cr = commit_tree_decision(pos0, cres.tree, dec, cres.mtp_kv_written,
                                   last_tree_skip_idx_k_);
    if (!cr.ok()) return cr;
  }
  const auto t3 = std::chrono::steady_clock::now();

  // Feed online N-gram cascade acceptance EMA cleanly from accepted path (and decay cooldown
  // on neural-only steps so NgramCascade recovers after prose/<think> phases).
  uint32_t ng_drafted = 0u, ng_accepted = 0u;
  for (uint32_t i = 1u; i < cres.proposal.active_b; ++i) {
    if (cres.proposal.is_ngram[i]) ++ng_drafted;
  }
  for (uint32_t i = 1u; i < dec.commit_n; ++i) {
    if (cres.proposal.is_ngram[dec.path_nodes[i]]) ++ng_accepted;
  }
  if (ng_drafted > 0u) {
    ngram_cascade_.observe_ngram_outcome(ng_drafted, ng_accepted);
  } else {
    ngram_cascade_.tick_non_ngram_step();
  }

  emitted_out.assign(dec.emitted_tokens.begin(), dec.emitted_tokens.end());
  const double verify_step_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  record_v18_cascade_step_stats(
      stats_, verify_drafted_n, dec.accepted_count,
      static_cast<uint32_t>(emitted_out.size()), ng_drafted, ng_accepted, cres.tree.is_tree,
      dec.accepted_secondary,
      std::chrono::duration<double, std::milli>(t1 - t0).count(),
      verify_step_ms,
      std::chrono::duration<double, std::milli>(t3 - t2).count());
  if (cfg_.adaptive_k) {
    const uint32_t drafted_n = verify_drafted_n;
    if (ng_drafted == 0u && !cres.tree.is_tree && drafted_n >= 1u && drafted_n <= kMaxDraftK) {
      stats_.current_k = observe_adaptive_step(adaptive_ctrl_, stats_, drafted_n,
                                               dec.accepted_count, state_->seq_len(),
                                               AdaptiveKStepSource::kNeural, verify_step_ms);
    } else {
      stats_.current_k = adaptive_ctrl_.current_k();
    }
  } else {
    stats_.current_k = cctx.neural_k;
  }
  const double step_ms_g =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
  const double record_ms_g =
      (stats_.verify_record_ms + stats_.draft_record_ms) - record_ms_before;
  const double steady_ms_g = std::max(0.01, step_ms_g - record_ms_g);
  if (copy_block_active_) {
    copy_policy_.observe_narrow(static_cast<uint32_t>(emitted_out.size()), steady_ms_g);
  }
  if (draft_provider_kind_ == DraftProviderKind::kAuto && ng_drafted == 0u) {
    stats_.auto_mtp_steps++;
    stats_.auto_draft_regime = dflash2_last_arm_was_dflash2_ ? 1u : 0u;
  }
  stats_.lookup_index_bytes = lookup_proposer_.memory_bytes();
  *handled = true;
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::try_v18_cascade_step_sample(uint32_t cur_token,
                                                         uint32_t pos0,
                                                         uint32_t max_rem,
                                                         uint32_t neural_k,
                                                         const GenerationRequest& req,
                                                         uint64_t seed64,
                                                         std::vector<uint32_t>& emitted_out,
                                                         bool* handled) {
  *handled = false;
  const auto& cfg = weights_->config();
  const bool mrope_active = (state_ != nullptr && state_->rope().active());
  if (!v18_cascade_vision_allows_step(mrope_active, tree_linear_fast_enabled_)) {
    return Result<void>::Ok();
  }
  if (!v18_cascade_step_eligible(treewy_enabled_, max_rem,
                                 req.constraint != nullptr && req.constraint->active(), pos0,
                                 cfg.indexer_budget, state_->qsa_indexer_i8_enabled(),
                                 /*sampled=*/true, req.min_p, req.top_k)) {
    return Result<void>::Ok();
  }
  const auto t_step0 = std::chrono::steady_clock::now();
  const double record_ms_before = stats_.verify_record_ms + stats_.draft_record_ms;

  Eagle3CpuDrafter* active_e3 =
      (eagle3_drafter_.is_loaded() && eagle3_drafter_.aux_positions() == pos0) ? &eagle3_drafter_
                                                                               : nullptr;

  auto& hist = state_->token_history();
  const uint32_t* h_ptr = nullptr;
  size_t h_len = 0u;
  bool use_tail_token = false;
  struct TempPushGuard {
    std::vector<uint32_t>* v = nullptr;
    ~TempPushGuard() { if (v != nullptr) v->pop_back(); }
  } push_guard;
  if (active_e3 == nullptr) {
    h_ptr = hist.data();
    h_len = std::min<size_t>(hist.size(), pos0);
    use_tail_token = true;
  } else if (hist.size() == pos0 && hist.capacity() > pos0) {
    hist.push_back(cur_token);
    push_guard.v = &hist;
    h_ptr = hist.data();
    h_len = hist.size();
  } else {
    cascade_hist_scratch_.clear();
    const size_t copy_n = std::min<size_t>(hist.size(), pos0);
    cascade_hist_scratch_.insert(cascade_hist_scratch_.end(), hist.begin(),
                                 hist.begin() + static_cast<std::ptrdiff_t>(copy_n));
    cascade_hist_scratch_.push_back(cur_token);
    h_ptr = cascade_hist_scratch_.data();
    h_len = cascade_hist_scratch_.size();
  }

  const uint32_t eff_topk =
      (req.top_k > 0u) ? std::min<uint32_t>(req.top_k, xe::gemv::kTwoLevelDefaultK2Sampled)
                       : xe::gemv::kTwoLevelDefaultK2Sampled;

  V18CascadeContext cctx{};
  cctx.cur_token = cur_token;
  cctx.history = h_ptr;
  cctx.history_len = h_len;
  cctx.max_rem = std::min<uint32_t>(std::min<uint32_t>(max_rem, kMaxTreeNodes), verify_rows_cap_);
  if (mrope_active) {
    cctx.max_rem = std::min<uint32_t>(cctx.max_rem, verify_topk_cap_);
  }
  cctx.ngram_cascade_enabled =
      v18_effective_ngram_cascade_enabled(ngram_cascade_enabled_, cfg_.prompt_lookup);
  cctx.sampled_mode = true;
  cctx.sample_seed = seed64;
  cctx.sample_pos0 = pos0;
  cctx.has_tail_token = use_tail_token;
  cctx.neural_k = (neural_k > 0u) ? std::min<uint32_t>(neural_k, kMaxDraftK) : 3u;
  {
    constexpr uint32_t kTokToolCallOpen = 248058u;
    constexpr uint32_t kTokToolCallClose = 248059u;
    constexpr uint32_t kTokThinkOpen = 248068u;
    constexpr uint32_t kTokThinkClose = 248069u;
    CopyPhase cur_phase = CopyPhase::kProse;
    if (use_tail_token && cur_token == kTokThinkOpen) {
      cur_phase = CopyPhase::kThink;
    } else if (use_tail_token && cur_token == kTokToolCallOpen) {
      cur_phase = CopyPhase::kCodeOrTool;
    } else if (use_tail_token && (cur_token == kTokThinkClose || cur_token == kTokToolCallClose)) {
      cur_phase = CopyPhase::kProse;
    } else {
      cur_phase = infer_copy_phase(/*constraint_active=*/false, h_ptr, h_len);
    }
    if (cur_phase == CopyPhase::kThink) {
      in_think_phase_ = true;
      cctx.is_code_or_tool = false;
    } else {
      if (in_think_phase_) {
        in_think_phase_ = false;
        ngram_cascade_.on_phase_exit_think();
      }
      cctx.is_code_or_tool =
          (cur_phase == CopyPhase::kCodeOrTool) || last_prompt_is_code_or_tool_;
    }
  }

  struct CascadeSampleCb {
    Qwen4MtpRunner* self;
    uint32_t cur_tok;
    uint32_t pos0;
    float temperature;
    uint32_t eff_topk;
    float top_p;
    uint64_t seed64;
  } cb_ctx{this, cur_token, pos0, req.temperature, eff_topk, req.top_p, seed64};
  V18CascadeCallbacks cbs{};
  cbs.user = &cb_ctx;
  cbs.blk40_root_fn = [](void* u, MtpRootCandidates& out_root,
                         xe::gemv::TokenSelectTopKOutput* out_sparse) -> Result<void> {
    auto* c = static_cast<CascadeSampleCb*>(u);
    return c->self->run_draft_step1_screened_root(c->cur_tok, out_root, out_sparse);
  };
  cbs.blk40_fallback_fn = [](void* u, uint32_t k, uint32_t* out_toks,
                             uint32_t* out_n) -> Result<void> {
    auto* c = static_cast<CascadeSampleCb*>(u);
    const uint32_t req_k = std::min<uint32_t>(k, kMaxDraftK);
    auto dr = c->self->run_draft_chain_greedy(c->cur_tok, req_k, out_toks);
    if (!dr.ok()) return dr;
    *out_n = req_k;
    return Result<void>::Ok();
  };
  // Exact stochastic Leviathan-Chen draft chain (`TV == 0.0`!): samples `K` tokens from `q_d`
  // via pre-recorded `run_draft_chain_sample` and returns normalized `q_d` into
  // `proposal.node_draft_probs[]` instead of collapsing to point-mass greedy rejection!
  if (draft_topk_host_ != nullptr) {
    cbs.blk40_fallback_sample_fn =
        [](void* u, uint32_t k, uint32_t* out_toks, xe::gemv::TokenSelectTopKOutput* out_probs,
           uint32_t* out_n) -> Result<void> {
      auto* c = static_cast<CascadeSampleCb*>(u);
      const uint32_t req_k = std::min<uint32_t>(k, kMaxDraftK);
      auto dr = c->self->run_draft_chain_sample(c->cur_tok, req_k, c->pos0, c->temperature,
                                                c->eff_topk, c->top_p, c->seed64, out_toks,
                                                out_probs);
      if (!dr.ok()) return dr;
      *out_n = req_k;
      return Result<void>::Ok();
    };
  }

  const auto t0 = std::chrono::steady_clock::now();
  auto pr = propose_v18_cascade_tree_into(cctx, ngram_cascade_, active_e3, cbs,
                                          v18_cascade_result_scratch_);
  if (push_guard.v != nullptr) {
    push_guard.v->pop_back();
    push_guard.v = nullptr;
  }
  if (!pr.ok()) return pr;
  const auto& cres = v18_cascade_result_scratch_;
  if (cres.tree.active_b <= 1u) return Result<void>::Ok();
  const auto t1 = std::chrono::steady_clock::now();

  const bool use_linear_fast = v18_cascade_should_use_linear_verify(
      cres.tree, active_e3 != nullptr, /*sampled=*/true, verify_rows_cap_, verify_topk_cap_,
      tree_linear_fast_enabled_);
  TreeVerifyDecision dec{};
  std::chrono::steady_clock::time_point t2{};
  uint32_t verify_drafted_n = cres.tree.active_b - 1u;
  if (use_linear_fast) {
    const uint32_t k_drafted = cres.tree.active_b - 1u;
    const bool linear_blk40_neural = v18_cascade_is_linear_blk40_neural(cres, k_drafted);
    const bool can_conf_stop = linear_blk40_neural && (last_draft_conf_count_ >= k_drafted);
    DraftStopDecision stop_dec{};
    stop_dec.verify_tokens = k_drafted;
    stop_dec.verify_rows = cres.tree.active_b;
    stop_dec.emit_bonus_at_leaf = true;
    if (can_conf_stop && draft_stop_cfg_.enabled) {
      stop_dec = evaluate_draft_stop(draft_stop_cfg_, last_draft_pmax_.data(),
                                     last_draft_qx_.data(), k_drafted, /*sampled=*/true);
    }
    auto vr = run_verify_batch(cres.tree.tokens.data(), stop_dec.verify_rows,
                               VerifyReadoutMode::kSparseTopK, nullptr, req.temperature, req.top_k,
                               req.top_p, seed64, req.min_p);
    if (!vr.ok()) return vr;
    t2 = std::chrono::steady_clock::now();
    uint32_t commit_accepted = 0u;
    if (linear_blk40_neural) {
      // Exact TV == 0.0 invariant: BOTH truncated AND non-truncated linear `blk.40` chains run the
      // identical verifier (`verify_draft_stochastic_sparse_topk_into`, never branching BV vs LC on
      // post-sample `drawn_qx`) and apply dormant `TokenConstraint` boundaries cleanly.
      dec = verify_v18_cascade_linear_sample_decision(
          cres.tree, cres.proposal.node_draft_probs.data(), stop_dec.verify_tokens,
          stop_dec.verify_rows, stop_dec.emit_bonus_at_leaf, verify_topk_host_, req.temperature,
          req.top_p, eff_topk, seed64, pos0, req.min_p, req.constraint, emitted_out);
      if (stop_dec.truncated) {
        stats_.draft_conf_truncations++;
        stats_.draft_conf_rows_saved += (cres.tree.active_b - stop_dec.verify_rows);
        verify_drafted_n = stop_dec.verify_tokens;
      }
      commit_accepted = (dec.commit_n > 0u) ? (dec.commit_n - 1u) : 0u;
    } else {
      dec = verify_tree_stochastic_multicandidate(
          cres.tree, cres.proposal.node_draft_probs.data(),
          cres.proposal.node_has_neural_draft.data(), verify_topk_host_, req.temperature, req.top_p,
          eff_topk, seed64, pos0);
      apply_dormant_constraint_to_tree_decision(dec, cres.tree, req.constraint);
      commit_accepted = (dec.commit_n > 0u) ? (dec.commit_n - 1u) : 0u;
    }
    auto cr = commit_and_rollback(pos0, stop_dec.verify_rows, commit_accepted,
                                  /*skipped_mtp_draft=*/(cres.mtp_kv_written == 0u),
                                  /*mtp_kv_written_override=*/static_cast<int32_t>(cres.mtp_kv_written));
    if (!cr.ok()) return cr;
    if (dflash2_attached_ && dflash2_provider_ != nullptr) {
      auto tr = dflash2_append_committed_taps(pos0, commit_accepted + 1u);
      if (!tr.ok()) return tr;
    }
    if (draft_log_fp_ != nullptr && can_conf_stop) {
      record_draft_log_step(pos0, /*sampled=*/true, k_drafted, stop_dec.verify_tokens,
                            stop_dec.verify_rows, stop_dec.emit_bonus_at_leaf, dec.accepted_count,
                            static_cast<uint32_t>(dec.emitted_tokens.size()),
                            last_draft_pmax_.data(), last_draft_qx_.data());
    }
  } else {
    if (mrope_active) return Result<void>::Ok();
    auto vr = run_verify_tree_batch(cres.tree, VerifyReadoutMode::kSparseTopK, nullptr,
                                    req.temperature, req.top_k, req.top_p, seed64, req.min_p);
    if (!vr.ok()) return vr;
    t2 = std::chrono::steady_clock::now();
    dec = verify_tree_stochastic_multicandidate(
        cres.tree, cres.proposal.node_draft_probs.data(), cres.proposal.node_has_neural_draft.data(),
        verify_topk_host_, req.temperature, req.top_p, eff_topk, seed64, pos0);
    apply_dormant_constraint_to_tree_decision(dec, cres.tree, req.constraint);
    auto cr = commit_tree_decision(pos0, cres.tree, dec, cres.mtp_kv_written,
                                   last_tree_skip_idx_k_);
    if (!cr.ok()) return cr;
  }
  const auto t3 = std::chrono::steady_clock::now();

  uint32_t ng_drafted = 0u, ng_accepted = 0u;
  for (uint32_t i = 1u; i < cres.proposal.active_b; ++i) {
    if (cres.proposal.is_ngram[i]) ++ng_drafted;
  }
  for (uint32_t i = 1u; i < dec.commit_n; ++i) {
    if (cres.proposal.is_ngram[dec.path_nodes[i]]) ++ng_accepted;
  }
  if (ng_drafted > 0u) {
    ngram_cascade_.observe_ngram_outcome(ng_drafted, ng_accepted);
  } else {
    ngram_cascade_.tick_non_ngram_step();
  }

  emitted_out.assign(dec.emitted_tokens.begin(), dec.emitted_tokens.end());
  const double verify_step_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  record_v18_cascade_step_stats(
      stats_, verify_drafted_n, dec.accepted_count,
      static_cast<uint32_t>(emitted_out.size()), ng_drafted, ng_accepted, cres.tree.is_tree,
      dec.accepted_secondary,
      std::chrono::duration<double, std::milli>(t1 - t0).count(),
      verify_step_ms,
      std::chrono::duration<double, std::milli>(t3 - t2).count());
  if (cfg_.adaptive_k) {
    const uint32_t drafted_n = verify_drafted_n;
    if (ng_drafted == 0u && !cres.tree.is_tree && drafted_n >= 1u && drafted_n <= kMaxDraftK) {
      stats_.current_k = observe_adaptive_step(adaptive_ctrl_, stats_, drafted_n,
                                               dec.accepted_count, state_->seq_len(),
                                               AdaptiveKStepSource::kNeural, verify_step_ms);
    } else {
      stats_.current_k = adaptive_ctrl_.current_k();
    }
  } else {
    stats_.current_k = cctx.neural_k;
  }
  const double step_ms_s =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
  const double record_ms_s =
      (stats_.verify_record_ms + stats_.draft_record_ms) - record_ms_before;
  const double steady_ms_s = std::max(0.01, step_ms_s - record_ms_s);
  if (copy_block_active_) {
    copy_policy_.observe_narrow(static_cast<uint32_t>(emitted_out.size()), steady_ms_s);
  }
  if (draft_provider_kind_ == DraftProviderKind::kAuto && ng_drafted == 0u) {
    stats_.auto_mtp_steps++;
    stats_.auto_draft_regime = dflash2_last_arm_was_dflash2_ ? 1u : 0u;
  }
  stats_.lookup_index_bytes = lookup_proposer_.memory_bytes();
  *handled = true;
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::speculative_step_greedy(uint32_t cur_token,
                                                     std::vector<uint32_t>& emitted_out,
                                                     TokenConstraint* constraint) {
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4MtpRunner not initialized");
  }
  if (graphs_stale_) {
    auto rr = refresh_graphs_after_rebind();
    if (!rr.ok()) return rr;
  }
  const uint32_t pos0 = state_->seq_len();
  const uint32_t max_rem = safe_speculative_verify_budget(
      state_->slot_base(), state_->max_seq_len(), pos0, state_->arena_rows(),
      (state_->max_seq_len() > pos0) ? (state_->max_seq_len() - pos0) : 0u);
  if (max_rem == 0u) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds context");
  }
  const uint32_t V = weights_->config().vocab_size;
  const RowLogitsFn fetch_row = [this](uint32_t row) { return fetch_verify_row(row); };

  const auto t_step0 = std::chrono::steady_clock::now();
  const double record_ms_before = stats_.verify_record_ms + stats_.draft_record_ms;
  const uint32_t neural_k = active_draft_k(max_rem);

  // 0. Ticket 25: offer wide copy-block (`M = 5..33`) BEFORE v1.8 cascade (`len <= 14`) so long
  // verbatim copies (e.g. code edits, file rewrites, pp2048 repeats) reach M = 17, 25, 33 instead
  // of being intercepted at Stage 0 len <= 14! Also runs before K=0 park.
  if (v18_prefer_wide_copy_block_before_cascade(copy_block_active_, cfg_.prompt_lookup,
                                                /*sampled=*/false, sampled_copy_block_enabled_)) {
    bool wide_handled = false;
    auto wr = try_copy_block_step_greedy(cur_token, pos0, max_rem, constraint, emitted_out,
                                         &wide_handled);
    if (!wr.ok()) return wr;
    if (wide_handled) return Result<void>::Ok();
  }

  // v1.9: Phase-locked DFlash2-Agent `auto` routing: strict `<think>` lock to `blk.40` with lazy
  // tap buffering, 0-step instant snap on `</think>` / `<tool_call>`, and pre-verify truncation.
  if (draft_provider_kind_ != DraftProviderKind::kMtp) {
    const bool dflash2_ready = dflash2_attached_ && dflash2_provider_ != nullptr &&
                               dflash2_provider_->ready() && dflash2_taps_available();
    if (dflash2_route_step(cur_token, constraint, dflash2_ready)) {
      auto dr = try_dflash2_step_greedy(cur_token, pos0, max_rem, constraint, emitted_out);
      if (!dr.ok()) return Result<void>::Err(dr.error(), dr.message());
      if (dr.value()) return Result<void>::Ok();
    }
  }

  // v1.8 T08 + Review 1 (#10): Default GPU-only mode ALSO enters TreeWY + HCW_LAZY + QSA_SKIP +
  // TwoLevelScreenedHead + 3-stage NgramCascade (+ screened blk.40 K=neural_k when no .e3 loaded;
  // cleanly skipped under active ToolCallGuard constraints, Adaptive-K park K=0, or if
  // long-context lacks INT8 pools).
  if (neural_k > 0u &&
      v18_cascade_step_eligible(treewy_enabled_, max_rem,
                                constraint != nullptr && constraint->active(), pos0,
                                weights_->config().indexer_budget,
                                state_->qsa_indexer_i8_enabled(), /*sampled=*/false, 0.0f, 0u)) {
    bool cascade_handled = false;
    auto cr = try_v18_cascade_step_greedy(cur_token, pos0, max_rem, neural_k, constraint,
                                          emitted_out, &cascade_handled);
    if (!cr.ok()) return cr;
    if (cascade_handled) return Result<void>::Ok();
  }

  // Ticket 04: Adaptive-K parked at K=0 (MTP predicted slower than plain decode): M=1 verify of the
  // current token only, no draft chain. Counted as a step with K=0 so auto logs expose the park.
  if (neural_k == 0u) {
    uint32_t target_argmax[1] = {};
    const auto t_v0 = std::chrono::steady_clock::now();
    auto r = run_verify_batch(&cur_token, 1u, VerifyReadoutMode::kGreedyArgmax, target_argmax);
    const auto t_v1 = std::chrono::steady_clock::now();
    if (!r.ok()) return r;
    if (constraint) {
      verify_draft_greedy_constrained(nullptr, 0u, target_argmax, V, *constraint, fetch_row,
                                      emitted_out, &stats_.grammar_redraws);
    } else {
      emitted_out.clear();
      emitted_out.push_back(target_argmax[0]);
    }
    r = commit_and_rollback(pos0, 1u, 0u, /*skipped_mtp_draft=*/true);
    const auto t_r1 = std::chrono::steady_clock::now();
    if (!r.ok()) return r;
    if (dflash2_attached_ && dflash2_provider_ != nullptr) {
      auto tr = dflash2_append_committed_taps(pos0, 1u);
      if (!tr.ok()) return tr;
    }
    stats_.total_steps++;
    stats_.total_emitted += emitted_out.size();
    stats_.k_histogram[0]++;
    stats_.verify_ms += std::chrono::duration<double, std::milli>(t_v1 - t_v0).count();
    stats_.rollback_ms += std::chrono::duration<double, std::milli>(t_r1 - t_v1).count();
    stats_.current_k = cfg_.adaptive_k ? adaptive_ctrl_.current_k() : 0u;
    if (cfg_.prompt_lookup) {
      lookup_proposer_.sync_to_history(state_->token_history().data(),
                                       state_->token_history().size());
    }
    return r;
  }

  // 1. Deterministic drafts (grammar-forced or prompt-lookup) first; when SPEC-4B
  //    `ARCJET_GRAMMAR_FUSE_MTP` is active and `1 <= det_k < K` forced tokens were produced, fuse
  //    remaining `K - det_k` neural `blk.40` draft tokens onto the SAME verify chain (and mask
  //    illegal draft candidates under active `TokenConstraint`).
  const auto t_d0 = std::chrono::steady_clock::now();
  const bool grammar_fuse_on = parse_grammar_fuse_mtp_env(std::getenv("ARCJET_GRAMMAR_FUSE_MTP"));
  uint32_t draft_tokens[kMaxDraftK] = {};
  uint32_t K = neural_k;
  bool forced = false;
  uint32_t matched_n = 0u;
  uint32_t forced_only_k = 0u;
  const uint32_t det_k = pick_deterministic_drafts(
      cur_token, neural_k, max_rem, constraint, draft_tokens, &forced, &matched_n, &forced_only_k);
  const bool used_lookup = det_k > 0u;
  bool used_dflash2 = false;
  bool ran_mtp_draft = false;
  if (used_lookup) {
    if (forced && grammar_fuse_on && det_k < K) {
      auto r = run_draft_chain_fused_constrained_greedy(
          cur_token, det_k, K, constraint, draft_tokens, &K, &ran_mtp_draft);
      if (!r.ok()) return r;
    } else {
      K = det_k;
    }
  } else {
    wait_dflash2_lazy_copy();
    const uint32_t df_k =
        try_dflash2_propose(dflash2_provider_, h_backbone_last_dev_, cur_token, K, V, draft_tokens);
    if (df_k > 0u) {
      K = df_k;
      used_dflash2 = true;
    } else {
      auto r = run_draft_chain_fused_constrained_greedy(
          cur_token, 0u, K, grammar_fuse_on ? constraint : nullptr, draft_tokens, &K,
          &ran_mtp_draft);
      if (!r.ok()) return r;
    }
  }
  const auto t_d1 = std::chrono::steady_clock::now();

  // v3.0 pre-verify DraftStopPolicy (`truncOnly`, T == 0 greedy): keeps 1-submit pre-recorded
  // draft graph intact and drops low-confidence tail tokens before backbone verification.
  const uint32_t drafted_k = K;
  const bool can_conf_stop =
      !used_lookup && !used_dflash2 && ran_mtp_draft && (last_draft_conf_count_ >= drafted_k);
  DraftStopDecision stop_dec{};
  stop_dec.verify_tokens = drafted_k;
  stop_dec.verify_rows = drafted_k + 1u;
  stop_dec.emit_bonus_at_leaf = true;
  if (can_conf_stop && draft_stop_cfg_.enabled) {
    stop_dec = evaluate_draft_stop(draft_stop_cfg_, last_draft_pmax_.data(),
                                   last_draft_qx_.data(), drafted_k, /*sampled=*/false);
    K = stop_dec.verify_tokens;
    if (stop_dec.truncated) {
      stats_.draft_conf_truncations++;
      stats_.draft_conf_rows_saved += ((drafted_k + 1u) - stop_dec.verify_rows);
    }
  }

  // 2. Verify all M = K + 1 tokens in ONE pre-recorded mutable Backbone graph (zero heap alloc!)
  uint32_t batch_tokens[kMaxVerifyM] = {};
  batch_tokens[0] = cur_token;
  for (uint32_t j = 0u; j < K; ++j) batch_tokens[1u + j] = draft_tokens[j];

  uint32_t target_argmax[kMaxVerifyM] = {};
  auto r = run_verify_batch(batch_tokens, K + 1u, VerifyReadoutMode::kGreedyArgmax, target_argmax);
  const auto t_v1 = std::chrono::steady_clock::now();
  if (!r.ok()) return r;

  // 3. Exact greedy verification (constrained rows redrawn under the mask) + atomic commit/rollback
  const uint32_t accepted_count =
      constraint ? verify_draft_greedy_constrained(draft_tokens, K, target_argmax, V, *constraint,
                                                   fetch_row, emitted_out, &stats_.grammar_redraws)
                 : verify_draft_greedy_into(draft_tokens, K, target_argmax, emitted_out);
  const int32_t mtp_written_override =
      (ran_mtp_draft && stop_dec.truncated) ? static_cast<int32_t>(drafted_k) : -1;
  r = commit_and_rollback(pos0, K + 1u, accepted_count,
                          /*skipped_mtp_draft=*/!ran_mtp_draft, mtp_written_override);
  const auto t_r1 = std::chrono::steady_clock::now();
  if (!r.ok()) return r;
  if (dflash2_attached_ && dflash2_provider_ != nullptr) {
    auto tr = dflash2_append_committed_taps(pos0, accepted_count + 1u);
    if (!tr.ok()) return tr;
  }
  if (draft_log_fp_ != nullptr && can_conf_stop) {
    record_draft_log_step(pos0, /*sampled=*/false, drafted_k, K, K + 1u, /*emit_bonus=*/true,
                          accepted_count, static_cast<uint32_t>(emitted_out.size()),
                          last_draft_pmax_.data(), last_draft_qx_.data());
  }

  if (cfg_.prompt_lookup) {
    lookup_proposer_.sync_to_history(state_->token_history().data(),
                                     state_->token_history().size());
    if (used_lookup && !forced && accepted_count < K &&
        !(constraint != nullptr && constraint->active())) {
      uint32_t tail_buf[PromptLookupProposer::kVerifiedTailCapacity] = {};
      const uint32_t tail_n =
          extract_verified_tail(draft_tokens, K, target_argmax, accepted_count, tail_buf,
                                PromptLookupProposer::kVerifiedTailCapacity);
      if (tail_n >= 2u) {
        lookup_proposer_.record_verified_tail(tail_buf, tail_n);
      }
    }
  }

  stats_.total_steps++;
  stats_.total_drafted += K;
  stats_.total_accepted += accepted_count;
  stats_.total_emitted += emitted_out.size();
  if (K <= kMaxDraftK) stats_.k_histogram[K]++;
  accumulate_mtp_depth_stats(stats_, K, accepted_count);  // Ticket 21: counters only
  stats_.draft_ms += std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
  const double verify_step_ms =
      std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
  stats_.verify_ms += verify_step_ms;
  stats_.rollback_ms += std::chrono::duration<double, std::milli>(t_r1 - t_v1).count();
  if (forced && forced_only_k > 0u && forced_only_k < K) {
    record_draft_source_stats(/*used_lookup=*/true, /*forced=*/true, matched_n, forced_only_k,
                              std::min<uint32_t>(accepted_count, forced_only_k));
    if (det_k > forced_only_k) {
      const uint32_t lk_prop = det_k - forced_only_k;
      const uint32_t lk_acc = (accepted_count > forced_only_k)
                                  ? std::min<uint32_t>(accepted_count - forced_only_k, lk_prop)
                                  : 0u;
      stats_.lookup_proposals += lk_prop;
      stats_.lookup_accepted += lk_acc;
    }
  } else {
    record_draft_source_stats(used_lookup, forced, matched_n, K, accepted_count);
  }

  if (cfg_.adaptive_k) {
    // Ticket 19: V2 feeds only neural, non-lookup, non-forced narrow steps into P_hat; lookup
    // (and grammar-forced) steps are counted and skipped. V1 fallback observes every step as
    // before (source is ignored inside the controller).
    const AdaptiveKStepSource step_source =
        forced ? AdaptiveKStepSource::kForced
               : (used_lookup ? AdaptiveKStepSource::kLookup : AdaptiveKStepSource::kNeural);
    if (K >= 1u) {
      stats_.current_k = observe_adaptive_step(adaptive_ctrl_, stats_, K, accepted_count,
                                               state_->seq_len(), step_source, verify_step_ms);
    } else {
      stats_.current_k = adaptive_ctrl_.current_k();
    }
  } else {
    stats_.current_k = drafted_k;
  }
  const double step_ms_ng =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
  const double record_ms_ng =
      (stats_.verify_record_ms + stats_.draft_record_ms) - record_ms_before;
  const double steady_ms_ng = std::max(0.01, step_ms_ng - record_ms_ng);
  if (copy_block_active_) {
    // Ticket 25: the narrow step time is the cost gate's baseline (tokens per ms); one-time graph
    // recording inside the step is not part of the steady-state cost.
    copy_policy_.observe_narrow(static_cast<uint32_t>(emitted_out.size()), steady_ms_ng);
  }
  if (draft_provider_kind_ == DraftProviderKind::kAuto && !used_lookup && !used_dflash2) {
    stats_.auto_mtp_steps++;
    stats_.auto_draft_regime = dflash2_last_arm_was_dflash2_ ? 1u : 0u;
  }
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::speculative_step_sample(uint32_t cur_token,
                                                     const GenerationRequest& req,
                                                     std::mt19937_64& rng,
                                                     std::vector<uint32_t>& emitted_out) {
  if (req.temperature <= 0.0f || req.top_k == 1u) {
    return speculative_step_greedy(cur_token, emitted_out, req.constraint);
  }
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4MtpRunner not initialized");
  }
  if (graphs_stale_) {
    auto rr = refresh_graphs_after_rebind(/*for_greedy=*/false);
    if (!rr.ok()) return rr;
  }
  if (!req_seed_latched_) {
    latched_req_seed64_ = rng();
    req_seed_latched_ = true;
  }
  const uint64_t seed64 = latched_req_seed64_;

  TokenConstraint* constraint = req.constraint;
  const bool constraint_active = (constraint != nullptr && constraint->active());
  const uint32_t pos0 = state_->seq_len();
  const uint32_t max_rem = safe_speculative_verify_budget(
      state_->slot_base(), state_->max_seq_len(), pos0, state_->arena_rows(),
      (state_->max_seq_len() > pos0) ? (state_->max_seq_len() - pos0) : 0u);
  if (max_rem == 0u) {
    return Result<void>::Err(ErrorCode::OUT_OF_MEMORY, "Sequence length exceeds context");
  }
  const auto t_step0 = std::chrono::steady_clock::now();
  const double record_ms_before = stats_.verify_record_ms + stats_.draft_record_ms;
  const uint32_t neural_k = active_draft_k(max_rem);
  const uint32_t V = weights_->config().vocab_size;

  // 0. Ticket 42 + Ticket 53: Offer zero-download sampled wide copy-block (`M in {5..33}`,
  // `TV == 0.0`!) BEFORE v1.8 cascade (`len <= 14`) so long verbatim copies reach M = 17, 25, 33
  // instead of being intercepted at Stage 0! Also runs before K=0 park.
  if (v18_prefer_wide_copy_block_before_cascade(copy_block_active_, cfg_.prompt_lookup,
                                                /*sampled=*/true, sampled_copy_block_enabled_)) {
    bool wide_handled = false;
    auto wr =
        try_copy_block_step_sample(cur_token, pos0, max_rem, req, seed64, emitted_out, &wide_handled);
    if (!wr.ok()) return wr;
    if (wide_handled) return Result<void>::Ok();
  }

  // v1.9: Lossless Leviathan-Chen T=0.7 DFlash2 sampled step with strict `<think>` lock, lazy tap
  // buffering during `<think>`, 0-step instant snap on `</think>`/`<tool_call>`, and truncation.
  if (draft_provider_kind_ != DraftProviderKind::kMtp) {
    const bool dflash2_ready = dflash2_attached_ && dflash2_provider_ != nullptr &&
                               dflash2_provider_->ready() && dflash2_taps_available();
    if (dflash2_route_step(cur_token, constraint, dflash2_ready)) {
      auto dr = try_dflash2_step_sample(cur_token, pos0, max_rem, req, seed64, emitted_out);
      if (!dr.ok()) return Result<void>::Err(dr.error(), dr.message());
      if (dr.value()) return Result<void>::Ok();
    }
  }

  // v1.8 T08 + Review 1 (#10): Default GPU-only mode ALSO enters TreeWY + HCW_LAZY + QSA_SKIP +
  // TwoLevelScreenedHead + 3-stage NgramCascade sampled verification (exact analytical TV == 0.0).
  if (neural_k > 0u &&
      v18_cascade_step_eligible(treewy_enabled_, max_rem, constraint_active, pos0,
                                weights_->config().indexer_budget,
                                state_->qsa_indexer_i8_enabled(), /*sampled=*/true, req.min_p,
                                req.top_k)) {
    bool cascade_handled = false;
    auto cr = try_v18_cascade_step_sample(cur_token, pos0, max_rem, neural_k, req, seed64,
                                          emitted_out, &cascade_handled);
    if (!cr.ok()) return cr;
    if (cascade_handled) return Result<void>::Ok();
  }

  // Ticket 04: Adaptive-K parked at K=0 (MTP predicted slower than plain decode): M=1 verify of the
  // current token only, no draft chain. Counted as a step with K=0 so auto logs expose the park.
  if (neural_k == 0u) {
    const VerifyReadoutMode mode =
        (req.top_k > 0u && req.top_k <= xe::gemv::kTokenSelectMaxTopK)
            ? VerifyReadoutMode::kPositionSampled
            : VerifyReadoutMode::kPositionSampledWide;
    uint32_t sampled_tok[1] = {};
    const auto t_v0 = std::chrono::steady_clock::now();
    auto r = run_verify_batch(&cur_token, 1u, mode, sampled_tok, req.temperature, req.top_k,
                              req.top_p, seed64, req.min_p);
    const auto t_v1 = std::chrono::steady_clock::now();
    if (!r.ok()) return r;
    if (constraint != nullptr && constraint->active()) {
      const RowLogitsFn fetch_row = [this](uint32_t row) { return download_verify_logits_row(row); };
      verify_sequence_lazy_constrained_sampled(nullptr, 0u, sampled_tok, V, req.temperature,
                                               req.top_p, req.top_k, req.min_p, seed64, pos0,
                                               *constraint, fetch_row, emitted_out,
                                               &stats_.grammar_redraws);
    } else {
      if (constraint != nullptr) constraint->accept(sampled_tok[0]);
      emitted_out.clear();
      emitted_out.push_back(sampled_tok[0]);
    }
    r = commit_and_rollback(pos0, 1u, 0u, /*skipped_mtp_draft=*/true);
    const auto t_r1 = std::chrono::steady_clock::now();
    if (!r.ok()) return r;
    if (dflash2_attached_ && dflash2_provider_ != nullptr) {
      auto tr = dflash2_append_committed_taps(pos0, 1u);
      if (!tr.ok()) return tr;
    }
    stats_.total_steps++;
    stats_.total_emitted += emitted_out.size();
    stats_.k_histogram[0]++;
    stats_.verify_ms += std::chrono::duration<double, std::milli>(t_v1 - t_v0).count();
    stats_.rollback_ms += std::chrono::duration<double, std::milli>(t_r1 - t_v1).count();
    stats_.current_k = cfg_.adaptive_k ? adaptive_ctrl_.current_k() : 0u;
    if (cfg_.prompt_lookup) {
      lookup_proposer_.sync_to_history(state_->token_history().data(),
                                       state_->token_history().size());
    }
    return Result<void>::Ok();
  }

  const auto t_d0 = std::chrono::steady_clock::now();
  const bool grammar_fuse_on = parse_grammar_fuse_mtp_env(std::getenv("ARCJET_GRAMMAR_FUSE_MTP"));
  const bool stochastic_topk0_on =
      parse_stochastic_topk0_draft_env(std::getenv("ARCJET_STOCHASTIC_TOPK0_DRAFT"));
  const xe::gemv::TwoLevelHeadBackend tl_b_fp = xe::gemv::resolve_two_level_backend(
      weights_->two_level_lm_head_backend(),
      weights_->has_two_level_lm_head_cpu() && verify_mixed_host_ != nullptr,
      weights_->has_two_level_lm_head_gpu() && two_level_scratch_.device_buf != nullptr &&
          two_level_cand_ids_dev_ != nullptr && two_level_cand_logits_dev_ != nullptr);
  const bool tl_active_fp = (tl_b_fp == xe::gemv::TwoLevelHeadBackend::CpuTmac ||
                             tl_b_fp == xe::gemv::TwoLevelHeadBackend::GpuXe);
  const bool legacy_screen_fp =
      (weights_->has_proxy3_lm_head() && proxy3_scratch_.device_buf != nullptr &&
       proxy3_cand_ids_dev_ != nullptr && proxy3_cand_logits_dev_ != nullptr) ||
      (weights_->has_hi6_lm_head() && hi6_scratch_.device_buf != nullptr);
  const uint32_t sparse_topk_cap =
      tl_active_fp ? xe::gemv::kTwoLevelDefaultK2Sampled
                   : (legacy_screen_fp ? (xe::gemv::kScreenedMaxTopK - 1u)
                                       : xe::gemv::kTokenSelectMaxTopK);
  const bool can_stochastic_draft = mtp_should_route_stochastic_draft(
      req.temperature, req.top_k, req.top_p, req.min_p, sparse_topk_cap, stochastic_topk0_on,
      draft_topk_host_ != nullptr && verify_topk_host_ != nullptr);

  uint32_t lookup_buf[kMaxDraftK] = {};
  uint32_t K = neural_k;
  bool forced = false;
  uint32_t matched_n = 0u;
  uint32_t forced_only_k = 0u;
  const uint32_t det_k = pick_deterministic_drafts(
      cur_token, neural_k, max_rem, constraint, lookup_buf, &forced, &matched_n, &forced_only_k);
  const bool used_lookup = det_k > 0u;
  const bool fuse_forced_with_neural =
      used_lookup && forced && grammar_fuse_on && (det_k < neural_k) && can_stochastic_draft;
  if (used_lookup && !fuse_forced_with_neural) K = det_k;

  // Fast Path A: Narrow deterministic verify (`M in {2..5}`, `8..20 B` D2H, `TV == 0.0`!),
  // kept ON under active `ToolCallGuard` via lazy 1-row constrained redraw (when all `K` slots are
  // filled deterministically or neural fusion is disabled).
  if (used_lookup && !fuse_forced_with_neural && sampled_copy_block_enabled_) {
    const auto t_d1 = std::chrono::steady_clock::now();
    uint32_t batch_tokens[kMaxVerifyM] = {};
    batch_tokens[0] = cur_token;
    for (uint32_t j = 0u; j < K; ++j) batch_tokens[1u + j] = lookup_buf[j];

    const VerifyReadoutMode mode =
        (req.top_k > 0u && req.top_k <= xe::gemv::kTokenSelectMaxTopK)
            ? VerifyReadoutMode::kPositionSampled
            : VerifyReadoutMode::kPositionSampledWide;
    uint32_t target_sampled[kMaxVerifyM] = {};
    auto r = run_verify_batch(batch_tokens, K + 1u, mode, target_sampled, req.temperature,
                              req.top_k, req.top_p, seed64, req.min_p);
    const auto t_v1 = std::chrono::steady_clock::now();
    if (!r.ok()) return r;

    uint32_t emitted_buf[kMaxVerifyM] = {};
    uint32_t emitted_n = 0u;
    uint32_t accepted_count = 0u;
    if (constraint_active) {
      const RowLogitsFn fetch_row = [this](uint32_t row) { return download_verify_logits_row(row); };
      accepted_count = verify_sequence_lazy_constrained_sampled(
          lookup_buf, K, target_sampled, V, req.temperature, req.top_p, req.top_k, req.min_p,
          seed64, pos0, *constraint, fetch_row, emitted_out, &stats_.grammar_redraws);
      emitted_n = static_cast<uint32_t>(emitted_out.size());
    } else {
      accepted_count = verify_copy_block_sampled(lookup_buf, K, target_sampled, emitted_buf,
                                                 &emitted_n, constraint);
      emitted_out.assign(emitted_buf, emitted_buf + emitted_n);
    }
    r = commit_and_rollback(pos0, K + 1u, accepted_count, /*skipped_mtp_draft=*/true);
    const auto t_r1 = std::chrono::steady_clock::now();
    if (!r.ok()) return r;
    if (dflash2_attached_ && dflash2_provider_ != nullptr) {
      auto tr = dflash2_append_committed_taps(pos0, accepted_count + 1u);
      if (!tr.ok()) return tr;
    }

    if (cfg_.prompt_lookup) {
      // Ticket 42: at `temp > 0`, feed `lookup_proposer_` strictly from committed tokens
      // (`state_->token_history()`). Never record rejected `target_sampled[accepted_count + 1..]`
      // into Ouroboros, because conditioning future Fast Path A vs neural MTP dispatch on
      // unconsumed `Philox(seed64, pos0 + accepted_count + 1, subseq = 0)` would break TV == 0.0.
      lookup_proposer_.sync_to_history(state_->token_history().data(),
                                       state_->token_history().size());
    }

    stats_.total_steps++;
    stats_.total_drafted += K;
    stats_.total_accepted += accepted_count;
    stats_.total_emitted += emitted_n;
    if (K <= kMaxDraftK) stats_.k_histogram[K]++;
    accumulate_mtp_depth_stats(stats_, K, accepted_count);
    stats_.draft_ms += std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
    const double verify_step_ms =
        std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
    stats_.verify_ms += verify_step_ms;
    stats_.rollback_ms += std::chrono::duration<double, std::milli>(t_r1 - t_v1).count();
    if (forced && forced_only_k > 0u && forced_only_k < K) {
      record_draft_source_stats(/*used_lookup=*/true, /*forced=*/true, matched_n, forced_only_k,
                                std::min<uint32_t>(accepted_count, forced_only_k));
      const uint32_t lk_prop = K - forced_only_k;
      const uint32_t lk_acc = (accepted_count > forced_only_k)
                                  ? std::min<uint32_t>(accepted_count - forced_only_k, lk_prop)
                                  : 0u;
      stats_.lookup_proposals += lk_prop;
      stats_.lookup_accepted += lk_acc;
    } else {
      record_draft_source_stats(used_lookup, forced, matched_n, K, accepted_count);
    }
    if (cfg_.adaptive_k) {
      // Ticket 19: deterministic lookup/forced steps are excluded from V2 P_hat (counted only).
      const AdaptiveKStepSource step_source =
          forced ? AdaptiveKStepSource::kForced
                 : (used_lookup ? AdaptiveKStepSource::kLookup : AdaptiveKStepSource::kNeural);
      stats_.current_k = observe_adaptive_step(adaptive_ctrl_, stats_, K, accepted_count,
                                               state_->seq_len(), step_source, verify_step_ms);
    } else {
      stats_.current_k = K;
    }
    if (copy_block_active_) {
      const double step_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0)
              .count();
      const double record_ms =
          (stats_.verify_record_ms + stats_.draft_record_ms) - record_ms_before;
      copy_policy_.observe_narrow(emitted_n, std::max(0.0, step_ms - record_ms));
    }
    return Result<void>::Ok();
  }

  // Legacy Fast Path B (Dual-Pivot fallback when `ARCJET_STOCHASTIC_TOPK0_DRAFT=0`, or when an
  // external v1 `DFlash2` block sidecar without draft probs is attached).
  const bool has_v1_dflash2 = (dflash2_provider_ != nullptr && dflash2_provider_->ready() &&
                               !dflash2_provider_->wants_taps());
  if (!used_lookup &&
      mtp_fast_path_b_dual_pivot_eligible(req.temperature, req.top_k, req.top_p, req.min_p) &&
      (!can_stochastic_draft || has_v1_dflash2)) {
    uint32_t draft_arr[kMaxDraftK] = {};
    bool used_dflash2 = false;
    wait_dflash2_lazy_copy();
    const uint32_t df_k =
        try_dflash2_propose(dflash2_provider_, h_backbone_last_dev_, cur_token, K, V, draft_arr);
    if (df_k > 0u) {
      K = df_k;
      used_dflash2 = true;
    } else {
      auto r = run_draft_chain_greedy(cur_token, K, draft_arr);
      if (!r.ok()) return r;
    }
    const auto t_d1 = std::chrono::steady_clock::now();

    uint32_t batch_tokens[kMaxVerifyM] = {};
    batch_tokens[0] = cur_token;
    for (uint32_t j = 0u; j < K; ++j) batch_tokens[1u + j] = draft_arr[j];

    const VerifyReadoutMode mode =
        (req.top_k > 0u && req.top_k <= xe::gemv::kTokenSelectMaxTopK)
            ? VerifyReadoutMode::kPositionSampled
            : VerifyReadoutMode::kPositionSampledWide;
    uint32_t target_sampled[kMaxVerifyM] = {};
    auto r = run_verify_batch(batch_tokens, K + 1u, mode, target_sampled, req.temperature,
                              req.top_k, req.top_p, seed64, req.min_p);
    const auto t_v1 = std::chrono::steady_clock::now();
    if (!r.ok()) return r;

    uint32_t emitted_buf[kMaxVerifyM] = {};
    uint32_t emitted_n = 0u;
    uint32_t accepted_count = 0u;
    if (constraint_active) {
      const RowLogitsFn fetch_row = [this](uint32_t row) { return download_verify_logits_row(row); };
      accepted_count = verify_sequence_lazy_constrained_sampled(
          draft_arr, K, target_sampled, V, req.temperature, req.top_p, req.top_k, req.min_p,
          seed64, pos0, *constraint, fetch_row, emitted_out, &stats_.grammar_redraws);
      emitted_n = static_cast<uint32_t>(emitted_out.size());
    } else {
      accepted_count = verify_copy_block_sampled(draft_arr, K, target_sampled, emitted_buf,
                                                 &emitted_n, constraint);
      emitted_out.assign(emitted_buf, emitted_buf + emitted_n);
    }

    r = commit_and_rollback(pos0, K + 1u, accepted_count, /*skipped_mtp_draft=*/used_dflash2);
    const auto t_r1 = std::chrono::steady_clock::now();
    if (!r.ok()) return r;
    if (dflash2_attached_ && dflash2_provider_ != nullptr) {
      auto tr = dflash2_append_committed_taps(pos0, accepted_count + 1u);
      if (!tr.ok()) return tr;
    }

    if (cfg_.prompt_lookup) {
      lookup_proposer_.sync_to_history(state_->token_history().data(),
                                       state_->token_history().size());
    }

    stats_.total_steps++;
    stats_.total_drafted += K;
    stats_.total_accepted += accepted_count;
    stats_.total_emitted += emitted_n;
    if (K <= kMaxDraftK) stats_.k_histogram[K]++;
    accumulate_mtp_depth_stats(stats_, K, accepted_count);
    stats_.draft_ms += std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
    const double verify_step_ms =
        std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
    stats_.verify_ms += verify_step_ms;
    stats_.rollback_ms += std::chrono::duration<double, std::milli>(t_r1 - t_v1).count();
    record_draft_source_stats(/*used_lookup=*/false, /*forced=*/false, /*matched_n=*/0u, K,
                              accepted_count);
    if (cfg_.adaptive_k) {
      stats_.current_k = observe_adaptive_step(adaptive_ctrl_, stats_, K, accepted_count,
                                               state_->seq_len(), AdaptiveKStepSource::kNeural,
                                               verify_step_ms);
    } else {
      stats_.current_k = K;
    }
    const double step_ms_dp =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0)
            .count();
    const double record_ms_dp =
        (stats_.verify_record_ms + stats_.draft_record_ms) - record_ms_before;
    const double steady_ms_dp = std::max(0.01, step_ms_dp - record_ms_dp);
    if (copy_block_active_) {
      copy_policy_.observe_narrow(emitted_n, steady_ms_dp);
    }
    if (draft_provider_kind_ == DraftProviderKind::kAuto && !used_dflash2) {
      stats_.auto_mtp_steps++;
      stats_.auto_draft_regime = dflash2_last_arm_was_dflash2_ ? 1u : 0u;
    }
    return Result<void>::Ok();
  }

  // v2.1 SPEC-3A + SPEC-3B + SPEC-4B: Graphed on-device neural `K = 1..4` stochastic `sub4` draft
  // (compact `K2 = 128` / `top_p` / `min_p` draft distribution, optionally fused with `1 <= det_k < K`
  // forced/suffix prefix tokens and masked against `ToolCallGuard`) + ICLR-2025 Algorithm 2 Block
  // Verification (`TV == 0.0`! Zero full-logit D2H whenever top-256 + `z_all` / `min_p` covers
  // 100% of target support, with lossless full-logit fallback when tail mass > 0).
  if ((!used_lookup || fuse_forced_with_neural) && can_stochastic_draft) {
    uint32_t draft_arr[kMaxDraftK] = {};
    const uint32_t prefix_k = fuse_forced_with_neural ? det_k : 0u;
    for (uint32_t j = 0u; j < prefix_k; ++j) draft_arr[j] = lookup_buf[j];
    const uint32_t draft_tk = mtp_effective_stochastic_draft_topk(req.top_k);

    xe::gemv::TokenSelectTopKOutput draft_probs_arr[kMaxDraftK]{};
    auto r = run_draft_chain_fused_constrained_sample(
        cur_token, prefix_k, neural_k, pos0, req.temperature, draft_tk, req.top_p, req.min_p,
        seed64, grammar_fuse_on ? constraint : nullptr, draft_arr, draft_probs_arr, &K);
    const auto t_d1 = std::chrono::steady_clock::now();
    if (!r.ok()) return r;

    const uint32_t drafted_k = K;
    float step_pmax[kMaxDraftK]{};
    float step_qx[kMaxDraftK]{};
    bool have_step_conf = false;
    {
      uint32_t valid_n = 0u;
      for (uint32_t j = 0u; j < drafted_k && j < kMaxDraftK; ++j) {
        if (extract_draft_topk_confidence(draft_probs_arr[j], draft_arr[j],
                                          /*is_sampled_probs=*/true, &step_pmax[j], &step_qx[j])) {
          ++valid_n;
        }
      }
      have_step_conf = (valid_n > 0u);
    }

    // v3.0 pre-verify DraftStopPolicy (`truncOnly`, T > 0 exact TV == 0.0 row-less leaf):
    // Keeps 1-submit pre-recorded draft graph intact; stops verify rows at the first token J
    // whose confidence drops below theta, verifying token J on row J-1 with emit_bonus=false!
    DraftStopDecision stop_dec{};
    stop_dec.verify_tokens = drafted_k;
    stop_dec.verify_rows = drafted_k + 1u;
    stop_dec.emit_bonus_at_leaf = true;
    if (draft_stop_cfg_.enabled && have_step_conf) {
      stop_dec = evaluate_draft_stop(draft_stop_cfg_, step_pmax, step_qx, drafted_k,
                                     /*sampled=*/true);
      if (stop_dec.truncated) {
        stats_.draft_conf_truncations++;
        stats_.draft_conf_rows_saved += ((drafted_k + 1u) - stop_dec.verify_rows);
      }
    }
    const uint32_t verify_k = stop_dec.verify_tokens;
    const uint32_t verify_m = stop_dec.verify_rows;
    const bool emit_bonus = stop_dec.emit_bonus_at_leaf;

    uint32_t batch_tokens[kMaxVerifyM] = {};
    batch_tokens[0] = cur_token;
    for (uint32_t j = 0u; j + 1u < verify_m; ++j) batch_tokens[1u + j] = draft_arr[j];

    const bool force_full_logits =
        (req.top_k == 0u && req.top_p >= 1.0f && req.min_p <= 0.0f && V > xe::gemv::kTokenSelectMaxTopK);
    r = run_verify_batch(batch_tokens, verify_m,
                         force_full_logits ? VerifyReadoutMode::kFullLogits
                                           : VerifyReadoutMode::kSparseTopK,
                         nullptr, req.temperature, req.top_k, req.top_p, seed64, req.min_p);
    const auto t_v1 = std::chrono::steady_clock::now();
    if (!r.ok()) return r;

    const float* full_logits_ptr = nullptr;
    if (force_full_logits) {
      full_logits_ptr = verify_logits_host_;
    } else {
      bool need_full = false;
      for (uint32_t row = 0u; row < verify_m; ++row) {
        if (!target_topk_covers_full_support(verify_topk_host_[row], V, req.temperature, req.top_p,
                                             req.top_k, req.min_p)) {
          need_full = true;
          break;
        }
      }
      if (need_full && verify_logits_dev_ != nullptr && verify_logits_host_ != nullptr) {
        const size_t n_rows = static_cast<size_t>(verify_m);
        auto dl = allocator_->download_from_device(
            verify_logits_host_, verify_logits_dev_,
            n_rows * static_cast<size_t>(V) * sizeof(float));
        if (!dl.ok()) return dl;
        full_logits_ptr = verify_logits_host_;
      }
    }

    uint32_t accepted_count = verify_draft_stochastic_auto_topk_or_full_into(
        draft_arr, draft_probs_arr, verify_k, force_full_logits ? nullptr : verify_topk_host_,
        full_logits_ptr, V, req.temperature, req.top_p, req.top_k, req.min_p, seed64, pos0,
        emitted_out, /*out_used_full_logits=*/nullptr, emit_bonus, &dflash2_cands_scratch_,
        &dflash2_target_probs_scratch_, &dflash2_residual_scratch_);
    if (constraint != nullptr) {
      accepted_count = constrain_sampled_burst(
          emitted_out, accepted_count, V, req.temperature, req.top_p, req.top_k, req.min_p,
          seed64, pos0, *constraint,
          [this](uint32_t row_idx) { return download_verify_logits_row(row_idx); },
          &stats_.grammar_redraws);
    }

    // Zero changes to `commit_and_rollback`: row-less leaf full accept (`tau == verify_k == verify_m`)
    // commits all `verify_m` rows (`commit_n == verify_m`, `commit_accepted = verify_m - 1`).
    // Pass `mtp_kv_written_override = drafted_k` when truncated so `plan_tree_mtp_kv_upkeep` sees
    // the already-written neural draft KV slots and avoids spurious upkeep submits / slot zeroing.
    const uint32_t commit_accepted = std::min<uint32_t>(accepted_count, verify_m - 1u);
    const int32_t mtp_written_override =
        stop_dec.truncated ? static_cast<int32_t>(drafted_k) : -1;
    r = commit_and_rollback(pos0, verify_m, commit_accepted, /*skipped_mtp_draft=*/false,
                            mtp_written_override);
    const auto t_r1 = std::chrono::steady_clock::now();
    if (!r.ok()) return r;
    if (dflash2_attached_ && dflash2_provider_ != nullptr) {
      auto tr = dflash2_append_committed_taps(pos0, commit_accepted + 1u);
      if (!tr.ok()) return tr;
    }
    if (draft_log_fp_ != nullptr && have_step_conf) {
      record_draft_log_step(pos0, /*sampled=*/true, drafted_k, verify_k, verify_m, emit_bonus,
                            accepted_count, static_cast<uint32_t>(emitted_out.size()), step_pmax,
                            step_qx);
    }

    if (cfg_.prompt_lookup) {
      lookup_proposer_.sync_to_history(state_->token_history().data(),
                                       state_->token_history().size());
    }

    stats_.total_steps++;
    stats_.total_drafted += verify_k;
    stats_.total_accepted += accepted_count;
    stats_.total_emitted += emitted_out.size();
    if (verify_k <= kMaxDraftK) stats_.k_histogram[verify_k]++;
    accumulate_mtp_depth_stats(stats_, verify_k, accepted_count);
    stats_.draft_ms += std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
    const double verify_step_ms =
        std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
    stats_.verify_ms += verify_step_ms;
    stats_.rollback_ms += std::chrono::duration<double, std::milli>(t_r1 - t_v1).count();
    if (fuse_forced_with_neural && forced_only_k > 0u) {
      const uint32_t eff_forced = std::min<uint32_t>(forced_only_k, verify_k);
      record_draft_source_stats(/*used_lookup=*/true, /*forced=*/true, matched_n, eff_forced,
                                std::min<uint32_t>(accepted_count, eff_forced));
      if (det_k > forced_only_k && verify_k > forced_only_k) {
        const uint32_t lk_prop = std::min<uint32_t>(det_k, verify_k) - forced_only_k;
        const uint32_t lk_acc = (accepted_count > forced_only_k)
                                    ? std::min<uint32_t>(accepted_count - forced_only_k, lk_prop)
                                    : 0u;
        stats_.lookup_proposals += lk_prop;
        stats_.lookup_accepted += lk_acc;
      }
    } else {
      record_draft_source_stats(/*used_lookup=*/false, /*forced=*/false, /*matched_n=*/0u, verify_k,
                                accepted_count);
    }
    if (cfg_.adaptive_k) {
      const AdaptiveKStepSource step_source =
          fuse_forced_with_neural ? AdaptiveKStepSource::kForced : AdaptiveKStepSource::kNeural;
      if (verify_k >= 1u) {
        stats_.current_k = observe_adaptive_step(adaptive_ctrl_, stats_, verify_k, accepted_count,
                                                 state_->seq_len(), step_source, verify_step_ms);
      } else {
        stats_.current_k = adaptive_ctrl_.current_k();
      }
    } else {
      stats_.current_k = drafted_k;
    }
    const double step_ms_sp =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0)
            .count();
    const double record_ms_sp =
        (stats_.verify_record_ms + stats_.draft_record_ms) - record_ms_before;
    const double steady_ms_sp = std::max(0.01, step_ms_sp - record_ms_sp);
    if (copy_block_active_) {
      copy_policy_.observe_narrow(static_cast<uint32_t>(emitted_out.size()), steady_ms_sp);
    }
    if (draft_provider_kind_ == DraftProviderKind::kAuto && !fuse_forced_with_neural) {
      stats_.auto_mtp_steps++;
      stats_.auto_draft_regime = dflash2_last_arm_was_dflash2_ ? 1u : 0u;
    }
    return Result<void>::Ok();
  }

  // Fallback Path: active grammar constraint (`constraint->active()`) or `top_k == 0 / > 256` on
  // neural MTP drafting (uses `verify_logits_host_` within the 5-row narrow budget).
  std::vector<uint32_t> draft_tokens(K);
  std::vector<std::vector<SparseProb>> draft_probs_cached(K);
  if (used_lookup) {
    for (uint32_t j = 0u; j < K; ++j) {
      draft_tokens[j] = lookup_buf[j];
      draft_probs_cached[j].push_back({lookup_buf[j], 1.0});
    }
  } else {
    auto r_dyn = sync_dynamic_draft_vocab_gpu(cur_token);
    if (!r_dyn.ok()) return r_dyn;
    std::vector<float> draft_logits_tmp;
    uint32_t draft_in_tok = cur_token;
    for (uint32_t j = 0; j < K; ++j) {
      const float* h_in = (j == 0u) ? h_backbone_last_dev_ : h_mtp_cur_dev_;
      auto r = run_mtp_draft_step(draft_in_tok, h_in, mtp_seq_len_ + j, /*argmax_only=*/false,
                                  /*use_draft_head=*/true, nullptr, &draft_logits_tmp);
      if (!r.ok()) return r;
      // q comes from the draft-only head (possibly a vocab subset + dynamic ring); the draft token
      // is sampled from this q and verify uses the same q, so p_target is preserved.
      compute_filtered_probs_sparse(draft_logits_tmp.data(),
                                    static_cast<uint32_t>(draft_logits_tmp.size()),
                                    req.temperature, req.top_p, req.top_k, draft_probs_cached[j]);
      for (auto& sp : draft_probs_cached[j]) sp.token_id = draft_row_to_token(sp.token_id);
      draft_tokens[j] = sample_from_sparse(draft_probs_cached[j], rng);
      draft_in_tok = draft_tokens[j];
    }
  }
  const auto t_d1 = std::chrono::steady_clock::now();

  uint32_t batch_tokens[kMaxVerifyM] = {};
  batch_tokens[0] = cur_token;
  for (uint32_t j = 0; j < K; ++j) batch_tokens[1u + j] = draft_tokens[j];

  auto r = run_verify_batch(batch_tokens, K + 1u, VerifyReadoutMode::kFullLogits, nullptr);
  const auto t_v1 = std::chrono::steady_clock::now();
  if (!r.ok()) return r;

  auto dec = verify_draft_stochastic_with_cached_draft(
      draft_tokens, draft_probs_cached, verify_logits_host_, V, req.temperature, req.top_p,
      req.top_k, rng, constraint, &stats_.grammar_redraws);
  r = commit_and_rollback(pos0, K + 1u, dec.accepted_count, /*skipped_mtp_draft=*/used_lookup);
  const auto t_r1 = std::chrono::steady_clock::now();
  if (!r.ok()) return r;
  if (dflash2_attached_ && dflash2_provider_ != nullptr) {
    auto tr = dflash2_append_committed_taps(pos0, dec.accepted_count + 1u);
    if (!tr.ok()) return tr;
  }

  if (cfg_.prompt_lookup) {
    lookup_proposer_.sync_to_history(state_->token_history().data(),
                                     state_->token_history().size());
  }

  stats_.total_steps++;
  stats_.total_drafted += K;
  stats_.total_accepted += dec.accepted_count;
  stats_.total_emitted += dec.emitted_tokens.size();
  if (K <= kMaxDraftK) stats_.k_histogram[K]++;
  accumulate_mtp_depth_stats(stats_, K, dec.accepted_count);  // Ticket 21: counters only
  stats_.draft_ms += std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
  const double verify_step_ms =
      std::chrono::duration<double, std::milli>(t_v1 - t_d1).count();
  stats_.verify_ms += verify_step_ms;
  stats_.rollback_ms += std::chrono::duration<double, std::milli>(t_r1 - t_v1).count();
  record_draft_source_stats(used_lookup, forced, matched_n, K, dec.accepted_count);

  if (cfg_.adaptive_k) {
    // Ticket 19: V2 excludes lookup/forced fallback steps from P_hat; V1 fallback observes all.
    const AdaptiveKStepSource step_source =
        forced ? AdaptiveKStepSource::kForced
               : (used_lookup ? AdaptiveKStepSource::kLookup : AdaptiveKStepSource::kNeural);
    stats_.current_k = observe_adaptive_step(adaptive_ctrl_, stats_, K, dec.accepted_count,
                                             state_->seq_len(), step_source, verify_step_ms);
  } else {
    stats_.current_k = K;
  }
  const double step_ms_fb =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
  const double record_ms_fb =
      (stats_.verify_record_ms + stats_.draft_record_ms) - record_ms_before;
  const double steady_ms_fb = std::max(0.01, step_ms_fb - record_ms_fb);
  if (copy_block_active_) {
    copy_policy_.observe_narrow(static_cast<uint32_t>(dec.emitted_tokens.size()), steady_ms_fb);
  }
  if (draft_provider_kind_ == DraftProviderKind::kAuto && !used_lookup) {
    stats_.auto_mtp_steps++;
    stats_.auto_draft_regime = dflash2_last_arm_was_dflash2_ ? 1u : 0u;
  }

  emitted_out = std::move(dec.emitted_tokens);
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::forward_step_debug(uint32_t token_id,
                                                const float* h_in_host,
                                                float* h_out_host,
                                                float* logits_out_host) {
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4MtpRunner not initialized");
  }
  const auto& cfg = weights_->config();
  const size_t flat_bytes = static_cast<size_t>(cfg.hc_count) * cfg.hidden_size * sizeof(float);

  auto r = allocator_->upload_to_device(h_backbone_last_dev_, h_in_host, flat_bytes);
  if (!r.ok()) return r;

  std::vector<float> logits;
  r = run_mtp_draft_step(token_id, h_backbone_last_dev_, mtp_seq_len_, /*argmax_only=*/false,
                         /*use_draft_head=*/false, nullptr, &logits);
  if (!r.ok()) return r;
  mtp_seq_len_++;

  if (h_out_host) {
    r = allocator_->download_from_device(h_out_host, h_mtp_cur_dev_, flat_bytes);
    if (!r.ok()) return r;
  }
  if (logits_out_host) {
    std::memcpy(logits_out_host, logits.data(), logits.size() * sizeof(float));
  }
  return Result<void>::Ok();
}

Result<void> Qwen4MtpRunner::verify_forced_draft_greedy_debug(
    uint32_t cur_token,
    const std::vector<uint32_t>& forced_draft,
    std::vector<uint32_t>& emitted_out,
    uint32_t* accepted_out) {
  if (!ready_) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "Qwen4MtpRunner not initialized");
  }
  if (graphs_stale_) {
    auto rr = refresh_graphs_after_rebind();
    if (!rr.ok()) return rr;
  }
  const uint32_t pos0 = state_->seq_len();
  const uint32_t K = static_cast<uint32_t>(forced_draft.size());
  if (K == 0u || K > kMaxDraftK) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "forced_draft size must be 1..4");
  }

  uint32_t batch_tokens[kMaxVerifyM] = {};
  batch_tokens[0] = cur_token;
  for (uint32_t j = 0; j < K; ++j) batch_tokens[1u + j] = forced_draft[j];

  uint32_t target_argmax[kMaxVerifyM] = {};
  auto r = run_verify_batch(batch_tokens, K + 1u, VerifyReadoutMode::kGreedyArgmax, target_argmax);
  if (!r.ok()) return r;

  const uint32_t accepted =
      verify_draft_greedy_into(forced_draft.data(), K, target_argmax, emitted_out);
  r = commit_and_rollback(pos0, K + 1u, accepted, /*skipped_mtp_draft=*/true);
  if (!r.ok()) return r;

  if (accepted_out) *accepted_out = accepted;
  return Result<void>::Ok();
}

}  // namespace arcjet::models::qwen4
