#include "roofline.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string_view>

#include "arcjet/format_io.h"
#include "paged_radix.h"
#include "slot_pool.h"

namespace arcjet::models::qwen4 {

namespace {

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

bool parse_blk_tensor(std::string_view name, uint32_t& layer_out, std::string_view& suffix_out) {
  if (!starts_with(name, "blk.")) return false;
  size_t pos = 4;
  if (pos >= name.size() || name[pos] < '0' || name[pos] > '9') return false;
  uint32_t layer = 0;
  while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
    layer = layer * 10u + static_cast<uint32_t>(name[pos] - '0');
    ++pos;
  }
  if (pos >= name.size() || name[pos] != '.') return false;
  layer_out = layer;
  suffix_out = name.substr(pos + 1);
  return true;
}

uint32_t detect_indexer_head_dim(const std::vector<ArcjetTensorDesc>& tensors) noexcept {
  for (const auto& td : tensors) {
    const std::string_view name(td.name, ::strnlen(td.name, sizeof(td.name)));
    uint32_t layer = 0;
    std::string_view suf;
    if (parse_blk_tensor(name, layer, suf) && suf == "indexer.k_proj.weight" && td.shape[0] > 0) {
      return static_cast<uint32_t>(td.shape[0]);
    }
  }
  return Qwen4Config::indexer_head_dim;
}

void accumulate_weight_bytes(const ArcjetModelConfig& cfg,
                             const std::vector<ArcjetTensorDesc>& tensors,
                             bool is_prefill,
                             uint32_t num_tokens,
                             StageByteBudget& out) noexcept {
  const uint32_t full_interval = (cfg.full_attention_interval > 0) ? cfg.full_attention_interval : 4u;

  for (const auto& td : tensors) {
    const std::string_view name(td.name, ::strnlen(td.name, sizeof(td.name)));
    if (name == "token_embd.weight") {
      const uint64_t rows = (td.shape[0] > 0) ? td.shape[0] : std::max<uint32_t>(cfg.vocab_size, 1u);
      const uint64_t row_bytes = td.byte_size / rows;
      if (is_prefill) {
        out.embed_and_hc_init += std::min<uint64_t>(td.byte_size, row_bytes * num_tokens);
      } else {
        out.embed_and_hc_init += row_bytes;
      }
      continue;
    }
    if (name == "output.weight") {
      out.lm_head += td.byte_size;
      continue;
    }
    if (name == "output_hc_norm.weight" || name == "hc_head_norm.weight" ||
        name == "output_hc_down.weight" || name == "hc_head_down.weight" ||
        name == "output_hc_up.weight" || name == "hc_head_up.weight") {
      out.hc_norm_and_proj += td.byte_size;
      continue;
    }

    uint32_t layer = 0;
    std::string_view suf;
    if (!parse_blk_tensor(name, layer, suf)) continue;
    // Exclude MTP head layers (`blk.<num_hidden_layers>.*`) from backbone stage budgets.
    if (layer >= cfg.num_hidden_layers) continue;

    if (starts_with(suf, "hc_attn") || starts_with(suf, "hc_ffn")) {
      out.hc_norm_and_proj += td.byte_size;
      continue;
    }
    if (starts_with(suf, "ple_")) {
      out.engram_compute += td.byte_size;
      continue;
    }

    const bool is_qsa = ((layer % full_interval) == (full_interval - 1u));
    if (!is_qsa) {
      if (suf == "attn_qkv_gate.weight" || suf == "attn_qkv.weight" || suf == "attn_gate.weight" ||
          suf == "ssm_beta_alpha.weight" || suf == "ssm_beta.weight" || suf == "ssm_alpha.weight" ||
          suf == "ssm_out.weight") {
        out.deltanet_proj += td.byte_size;
        continue;
      }
      if (suf == "ssm_dt.bias" || suf == "ssm_a" || suf == "ssm_conv1d.weight" ||
          suf == "ssm_norm.weight") {
        out.deltanet_seq += td.byte_size;
        continue;
      }
    } else {
      if (suf == "attn_q.weight" || suf == "attn_k.weight" || suf == "attn_v.weight" ||
          suf == "attn_output.weight" || suf == "indexer.q_proj.weight" ||
          suf == "indexer.k_proj.weight") {
        out.qsa_proj += td.byte_size;
        continue;
      }
      if (suf == "attn_q_norm.weight" || suf == "attn_k_norm.weight" ||
          suf == "indexer.q_norm.weight" || suf == "indexer.k_norm.weight") {
        out.qsa_seq += td.byte_size;
        continue;
      }
    }

    if (suf == "ffn_gate_inp.weight" || suf == "ffn_gate_shexp.weight" ||
        suf == "ffn_up_shexp.weight" || suf == "ffn_down_shexp.weight") {
      out.moe_gemv += td.byte_size;
      continue;
    }
    if (suf == "ffn_gate_inp_shexp.weight") {
      out.moe_seq += td.byte_size;
      continue;
    }
    if (suf == "ffn_gate_exps.weight" || suf == "ffn_up_exps.weight" ||
        suf == "ffn_down_exps.weight") {
      const uint64_t E =
          (td.ndim == 3 && td.shape[0] > 0) ? td.shape[0] : std::max<uint32_t>(cfg.num_experts, 1u);
      const uint64_t k = std::min<uint64_t>(E, std::max<uint32_t>(cfg.num_experts_per_tok, 1u));
      if (!is_prefill || num_tokens <= 1u) {
        out.moe_gemv += (td.byte_size / E) * k;
      } else {
        // Expected distinct experts touched across `num_tokens` tokens (exact coupon-collector).
        const double p_miss = 1.0 - static_cast<double>(k) / static_cast<double>(E);
        const double touched_e =
            static_cast<double>(E) * (1.0 - std::pow(p_miss, static_cast<double>(num_tokens)));
        const double bytes_d =
            touched_e * (static_cast<double>(td.byte_size) / static_cast<double>(E));
        out.moe_gemv += std::min<uint64_t>(td.byte_size,
                                           static_cast<uint64_t>(std::llround(bytes_d)));
      }
      continue;
    }
  }
}

void count_layer_types(const ArcjetModelConfig& cfg, uint32_t& dn_layers, uint32_t& qsa_layers) noexcept {
  dn_layers = 0;
  qsa_layers = 0;
  const uint32_t full_interval = (cfg.full_attention_interval > 0) ? cfg.full_attention_interval : 4u;
  for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    if ((l % full_interval) == (full_interval - 1u)) {
      ++qsa_layers;
    } else {
      ++dn_layers;
    }
  }
}

std::string format_stage_line(const char* label,
                              double gpu_us,
                              double total_gpu_us,
                              uint64_t bytes,
                              double ceiling_gbs) {
  const double ms = gpu_us * 1e-3;
  const double share = (total_gpu_us > 0.0) ? (100.0 * gpu_us / total_gpu_us) : 0.0;
  const double mb = static_cast<double>(bytes) / 1e6;
  const double gbs = (gpu_us > 0.0 && bytes > 0) ? (static_cast<double>(bytes) / (gpu_us * 1e3)) : 0.0;
  const double pct_ceil = (ceiling_gbs > 0.0) ? (100.0 * gbs / ceiling_gbs) : 0.0;
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "  %-16s | %8.2f ms | %5.1f%% | %9.2f MB | %7.2f GB/s | %5.1f%%\n",
                label, ms, share, mb, gbs, pct_ceil);
  return std::string(buf);
}

std::string read_trimmed_file(const std::filesystem::path& p) {
  std::ifstream f(p);
  if (!f.is_open()) return {};
  std::string s;
  std::getline(f, s);
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
    s.pop_back();
  }
  return s;
}

uint64_t deltanet_state_rw_bytes(const ArcjetModelConfig& cfg, uint32_t dn_layers) noexcept {
  const uint64_t conv_ch =
      uint64_t(cfg.deltanet_num_k_heads) * cfg.deltanet_head_k_dim * 2ULL +
      uint64_t(cfg.deltanet_num_v_heads) * cfg.deltanet_head_v_dim;
  const uint64_t per_layer =
      2ULL *
      (uint64_t(cfg.deltanet_num_v_heads) * cfg.deltanet_head_k_dim * cfg.deltanet_head_v_dim +
       3ULL * conv_ch) *
      sizeof(float);
  return uint64_t(dn_layers) * per_layer;
}

}  // namespace

StageByteBudget derive_decode_stage_bytes(const ArcjetModelConfig& cfg,
                                          const std::vector<ArcjetTensorDesc>& tensors,
                                          uint32_t seq_len) noexcept {
  StageByteBudget out{};
  accumulate_weight_bytes(cfg, tensors, /*is_prefill=*/false, /*num_tokens=*/1u, out);

  uint32_t dn_layers = 0;
  uint32_t qsa_layers = 0;
  count_layer_types(cfg, dn_layers, qsa_layers);

  // DeltaNet recurrent state (FP32 ssm_state + conv_state, read + write per token).
  out.deltanet_seq += deltanet_state_rw_bytes(cfg, dn_layers);

  // QSA K/V cache: unique K/V read over visible tokens (clamped to indexer_budget when pruned)
  // + 1 token write, FP16.
  const bool pruned = (cfg.indexer_budget > 0 && seq_len > cfg.indexer_budget);
  const uint64_t visible_toks = pruned ? uint64_t(cfg.indexer_budget) : uint64_t(seq_len);
  const uint64_t kv_tok_bytes =
      2ULL * cfg.qsa_num_kv_heads * cfg.qsa_head_dim * sizeof(uint16_t);
  const uint64_t unique_kv_read = uint64_t(qsa_layers) * visible_toks * kv_tok_bytes;
  const uint64_t kv_write = uint64_t(qsa_layers) * kv_tok_bytes;
  uint64_t idx_pool_read = 0;
  if (pruned) {
    const uint64_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4ULL;
    const uint64_t idx_hd = detect_indexer_head_dim(tensors);
    idx_pool_read = uint64_t(qsa_layers) * (uint64_t(seq_len) / kpool) * idx_hd * sizeof(uint16_t);
  }
  out.qsa_seq += unique_kv_read + kv_write + idx_pool_read;

  const uint64_t gqa_ratio =
      (cfg.qsa_num_kv_heads > 0) ? (cfg.qsa_num_attention_heads / cfg.qsa_num_kv_heads) : 1ULL;
  out.qsa_seq_unique_kv_bytes = unique_kv_read;
  out.qsa_seq_current_duplicated_bytes = unique_kv_read * gqa_ratio;

  out.qsa_prep = kv_write;
  out.qsa_idx_score = idx_pool_read;
  out.qsa_attn = unique_kv_read;
  if (pruned) {
    const uint64_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4ULL;
    out.qsa_idx_select =
        uint64_t(qsa_layers) * ((uint64_t(seq_len) / kpool) * sizeof(float) + uint64_t(seq_len));
  }

  // Host handoff copy of FP32 logits (`[vocab_size]`).
  out.logits_copy = uint64_t(cfg.vocab_size) * sizeof(float);
  return out;
}

StageByteBudget derive_prefill_stage_bytes(const ArcjetModelConfig& cfg,
                                           const std::vector<ArcjetTensorDesc>& tensors,
                                           uint32_t num_tokens,
                                           uint32_t seq_offset) noexcept {
  StageByteBudget out{};
  accumulate_weight_bytes(cfg, tensors, /*is_prefill=*/true, num_tokens, out);

  uint32_t dn_layers = 0;
  uint32_t qsa_layers = 0;
  count_layer_types(cfg, dn_layers, qsa_layers);

  // DeltaNet recurrent state read once at chunk entry + written once at chunk exit.
  out.deltanet_seq += deltanet_state_rw_bytes(cfg, dn_layers);

  // QSA K/V write for `num_tokens` + unique K/V read over `[0 .. seq_offset + num_tokens)`.
  const uint64_t kv_tok_bytes =
      2ULL * cfg.qsa_num_kv_heads * cfg.qsa_head_dim * sizeof(uint16_t);
  const uint64_t total_kv_toks = uint64_t(seq_offset) + uint64_t(num_tokens);
  out.qsa_seq += uint64_t(qsa_layers) * (uint64_t(num_tokens) + total_kv_toks) * kv_tok_bytes;

  out.qsa_prep = uint64_t(qsa_layers) * uint64_t(num_tokens) * kv_tok_bytes;
  out.qsa_attn = uint64_t(qsa_layers) * total_kv_toks * kv_tok_bytes;
  if (cfg.indexer_budget > 0 && total_kv_toks > cfg.indexer_budget) {
    const uint64_t kpool = (cfg.indexer_compress_ratio > 0) ? cfg.indexer_compress_ratio : 4ULL;
    const uint64_t idx_hd = detect_indexer_head_dim(tensors);
    const uint64_t pools = total_kv_toks / kpool;
    out.qsa_idx_score = uint64_t(qsa_layers) * pools * idx_hd * sizeof(uint16_t);
    out.qsa_idx_select = uint64_t(qsa_layers) * uint64_t(num_tokens) *
                         (pools * sizeof(float) + total_kv_toks);
  }

  out.logits_copy = uint64_t(cfg.vocab_size) * sizeof(float);
  return out;
}

Result<StageByteBudget> derive_decode_stage_bytes_from_file(const std::string& arcjet_path,
                                                            uint32_t seq_len) {
  pack::ArcjetReader reader;
  auto r = reader.open(arcjet_path);
  if (!r.ok()) return Result<StageByteBudget>::Err(r.error(), r.message());
  return Result<StageByteBudget>::Ok(
      derive_decode_stage_bytes(reader.config(), reader.tensors(), seq_len));
}

Result<StageByteBudget> derive_prefill_stage_bytes_from_file(const std::string& arcjet_path,
                                                             uint32_t num_tokens,
                                                             uint32_t seq_offset) {
  pack::ArcjetReader reader;
  auto r = reader.open(arcjet_path);
  if (!r.ok()) return Result<StageByteBudget>::Err(r.error(), r.message());
  return Result<StageByteBudget>::Ok(
      derive_prefill_stage_bytes(reader.config(), reader.tensors(), num_tokens, seq_offset));
}

std::string format_decode_roofline_table(const DecodeStageProfile& prof,
                                         const StageByteBudget& bytes,
                                         double ceiling_gbs) {
  std::ostringstream os;
  char hdr[256];
  std::snprintf(hdr, sizeof(hdr),
                "[ROOFLINE-DECODE] seq_pos=%u mutable=%d | wall=%.2f ms gpu=%.2f ms "
                "overhead=%.2f ms (mutate=%.2f ms) | STREAM_ceiling=%.2f GB/s\n",
                prof.seq_pos, prof.used_mutable_graph ? 1 : 0, prof.host_wall_us * 1e-3,
                prof.gpu_total_us * 1e-3, prof.host_and_dispatch_overhead_us * 1e-3,
                prof.mutable_update_us * 1e-3, ceiling_gbs);
  os << hdr;
  os << "  Stage            |    GPU ms   | Share |  Nec. Bytes  |   Eff. GB/s | %Ceil\n";
  os << "  -----------------+-------------+-------+--------------+-------------+-------\n";

  const double tot_gpu = prof.gpu_total_us;
  os << format_stage_line("embed+hc_init", prof.embed_and_hc_init_us, tot_gpu,
                          bytes.embed_and_hc_init, ceiling_gbs);
  os << format_stage_line("engram_wait", prof.engram_wait_and_copy_us, tot_gpu, 0, ceiling_gbs);
  os << format_stage_line("engram_comp", prof.engram_compute_us, tot_gpu, bytes.engram_compute,
                          ceiling_gbs);
  os << format_stage_line("hc_norm+proj", prof.hc_norm_and_proj_us, tot_gpu, bytes.hc_norm_and_proj,
                          ceiling_gbs);
  os << format_stage_line("deltanet_proj", prof.deltanet_proj_us, tot_gpu, bytes.deltanet_proj,
                          ceiling_gbs);
  os << format_stage_line("deltanet_seq", prof.deltanet_seq_us, tot_gpu, bytes.deltanet_seq,
                          ceiling_gbs);
  os << format_stage_line("qsa_proj", prof.qsa_proj_us, tot_gpu, bytes.qsa_proj, ceiling_gbs);
  os << format_stage_line("qsa_seq", prof.qsa_seq_us, tot_gpu, bytes.qsa_seq, ceiling_gbs);
  os << format_stage_line(" .prep", prof.qsa_prep_us, tot_gpu, bytes.qsa_prep, ceiling_gbs);
  os << format_stage_line(" .idx_score", prof.qsa_idx_score_us, tot_gpu, bytes.qsa_idx_score,
                          ceiling_gbs);
  os << format_stage_line(" .idx_select", prof.qsa_idx_select_us, tot_gpu, bytes.qsa_idx_select,
                          ceiling_gbs);
  os << format_stage_line(" .attn", prof.qsa_attn_us, tot_gpu, bytes.qsa_attn, ceiling_gbs);
  os << format_stage_line("moe_gemv", prof.moe_gemv_us, tot_gpu, bytes.moe_gemv, ceiling_gbs);
  os << format_stage_line("moe_seq", prof.moe_seq_us, tot_gpu, bytes.moe_seq, ceiling_gbs);
  os << format_stage_line("lm_head", prof.lm_head_us, tot_gpu, bytes.lm_head, ceiling_gbs);
  os << format_stage_line("logits_copy", prof.logits_copy_us, tot_gpu, bytes.logits_copy,
                          ceiling_gbs);
  os << "  -----------------+-------------+-------+--------------+-------------+-------\n";
  os << format_stage_line("TOTAL_NECESSARY", tot_gpu, tot_gpu, bytes.total_necessary(),
                          ceiling_gbs);
  if (bytes.qsa_seq_current_duplicated_bytes > bytes.qsa_seq_unique_kv_bytes &&
      bytes.qsa_seq_unique_kv_bytes > 0) {
    char note[256];
    std::snprintf(
        note, sizeof(note),
        "  [NOTE] qsa_seq GQA-shared K/V read: %.2f MB unique K/V "
        "(%.2f MB eliminated vs pre-T05 %.2f MB 8x duplicated)\n",
        static_cast<double>(bytes.qsa_seq_unique_kv_bytes) / 1e6,
        static_cast<double>(bytes.qsa_seq_current_duplicated_bytes -
                            bytes.qsa_seq_unique_kv_bytes) /
            1e6,
        static_cast<double>(bytes.qsa_seq_current_duplicated_bytes) / 1e6);
    os << note;
  }
  const auto arena_tel = Qwen4Weights::last_loaded_arena_telemetry();
  if (arena_tel.valid) {
    os << format_arena_locality_report(arena_tel);
  }
  return os.str();
}

std::string format_arena_locality_report(const WeightArenaTelemetry& tel) {
  if (!tel.valid) return {};
  std::ostringstream os;
  char line[512];
  std::snprintf(
      line, sizeof(line),
      "[ARENA-LOCALITY] mode=%s | container_flags=(locality=%d, moe_interleaved=%d) | "
      "arenas=%zu | total_mapped=%.2f GiB | GPU_page_size=%llu..%llu KiB "
      "(host_1GiB_hugetlb_free=%llu) | ShmemHugePages_delta=%.1f MiB\n",
      tel.layout_mode.c_str(), tel.container_locality_ordered ? 1 : 0,
      tel.container_moe_interleaved ? 1 : 0, tel.arenas.size(),
      static_cast<double>(tel.total_mapped_bytes) / (1024.0 * 1024.0 * 1024.0),
      static_cast<unsigned long long>(tel.min_arena_page_size_bytes / 1024ULL),
      static_cast<unsigned long long>(tel.max_arena_page_size_bytes / 1024ULL),
      static_cast<unsigned long long>(tel.host_hugetlb_1g_free_pages),
      static_cast<double>(tel.total_shmem_huge_delta_bytes) / (1024.0 * 1024.0));
  os << line;
  std::snprintf(
      line, sizeof(line),
      "  Dense-hot weights: %u arena(s), VA_span=%.2f MiB\n"
      "  MoE pages touched/token (%llu KiB pages): routed=%.1f + router/shared=%.1f -> "
      "total=%.1f pages/tok\n",
      tel.dense_hot_arena_count,
      static_cast<double>(tel.dense_hot_va_span_bytes) / (1024.0 * 1024.0),
      static_cast<unsigned long long>(tel.moe_page_size_bytes / 1024ULL),
      tel.moe_routed_pages_per_token, tel.moe_shared_router_pages_per_token,
      tel.moe_total_pages_per_token);
  os << line;
  for (const auto& a : tel.arenas) {
    std::snprintf(
        line, sizeof(line),
        "  Arena %2u [%-11s L%2u..%2u]: mapped=%7.2f MiB (req=%7.2f MiB) | page=%4llu KiB | "
        "vmem=%d res=%d | shmem_2M=+%6.1f MiB\n",
        a.arena_index, a.role.c_str(), a.layer_start, a.layer_end,
        static_cast<double>(a.mapped_bytes) / (1024.0 * 1024.0),
        static_cast<double>(a.requested_bytes) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(a.page_size_bytes / 1024ULL), a.used_virtual_mem ? 1 : 0,
        a.resident ? 1 : 0, static_cast<double>(a.shmem_huge_delta_bytes) / (1024.0 * 1024.0));
    os << line;
  }
  return os.str();
}

std::string format_prefill_roofline_table(const PrefillStageProfile& prof,
                                          const StageByteBudget& bytes,
                                          double ceiling_gbs) {
  std::ostringstream os;
  const double tok_s =
      (prof.host_wall_us > 0.0) ? (static_cast<double>(prof.num_tokens) / (prof.host_wall_us * 1e-6))
                                : 0.0;
  char hdr[256];
  std::snprintf(hdr, sizeof(hdr),
                "[ROOFLINE-PREFILL] T=%u | wall=%.2f ms (%.2f tok/s) gpu=%.2f ms | "
                "STREAM_ceiling=%.2f GB/s\n",
                prof.num_tokens, prof.host_wall_us * 1e-3, tok_s, prof.gpu_total_us * 1e-3,
                ceiling_gbs);
  os << hdr;
  os << "  Stage            |    GPU ms   | Share |  Nec. Bytes  |   Eff. GB/s | %Ceil\n";
  os << "  -----------------+-------------+-------+--------------+-------------+-------\n";

  const double tot_gpu = prof.gpu_total_us;
  os << format_stage_line("embed+hc_init", prof.embed_and_hc_init_us, tot_gpu,
                          bytes.embed_and_hc_init, ceiling_gbs);
  os << format_stage_line("engram_wait", prof.engram_wait_and_copy_us, tot_gpu, 0, ceiling_gbs);
  os << format_stage_line("engram_comp", prof.engram_compute_us, tot_gpu, bytes.engram_compute,
                          ceiling_gbs);
  os << format_stage_line("hc_norm+gemm", prof.hc_norm_and_gemm_us, tot_gpu, bytes.hc_norm_and_proj,
                          ceiling_gbs);
  os << format_stage_line("deltanet_gemm", prof.deltanet_gemm_us, tot_gpu, bytes.deltanet_proj,
                          ceiling_gbs);
  os << format_stage_line("deltanet_seq", prof.deltanet_seq_us, tot_gpu, bytes.deltanet_seq,
                          ceiling_gbs);
  os << format_stage_line("qsa_gemm", prof.qsa_gemm_us, tot_gpu, bytes.qsa_proj, ceiling_gbs);
  os << format_stage_line("qsa_seq", prof.qsa_seq_us, tot_gpu, bytes.qsa_seq, ceiling_gbs);
  os << format_stage_line(" .prep", prof.qsa_prep_us, tot_gpu, bytes.qsa_prep, ceiling_gbs);
  os << format_stage_line(" .idx_score", prof.qsa_idx_score_us, tot_gpu, bytes.qsa_idx_score,
                          ceiling_gbs);
  os << format_stage_line(" .idx_select", prof.qsa_idx_select_us, tot_gpu, bytes.qsa_idx_select,
                          ceiling_gbs);
  os << format_stage_line(" .attn", prof.qsa_attn_us, tot_gpu, bytes.qsa_attn, ceiling_gbs);
  os << format_stage_line("moe_gemm", prof.moe_gemm_us, tot_gpu, bytes.moe_gemv, ceiling_gbs);
  os << format_stage_line("moe_seq", prof.moe_seq_us, tot_gpu, bytes.moe_seq, ceiling_gbs);
  os << format_stage_line("lm_head", prof.lm_head_us, tot_gpu, bytes.lm_head, ceiling_gbs);
  os << format_stage_line("logits_copy", 0.0, tot_gpu, bytes.logits_copy, ceiling_gbs);
  os << "  -----------------+-------------+-------+--------------+-------------+-------\n";
  os << format_stage_line("TOTAL_NECESSARY", tot_gpu, tot_gpu, bytes.total_necessary(),
                          ceiling_gbs);
  return os.str();
}

std::string read_gpu_clock_telemetry() {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path drm_dir("/sys/class/drm");
  if (!fs::exists(drm_dir, ec)) {
    return "unavailable (no /sys/class/drm)";
  }
  std::ostringstream os;
  bool found = false;
  for (const auto& entry : fs::directory_iterator(drm_dir, ec)) {
    const std::string cname = entry.path().filename().string();
    if (!starts_with(cname, "card") || cname.find('-') != std::string::npos) continue;
    const std::string cur = read_trimmed_file(entry.path() / "gt_cur_freq_mhz");
    const std::string act = read_trimmed_file(entry.path() / "gt_act_freq_mhz");
    const std::string min_f = read_trimmed_file(entry.path() / "gt_min_freq_mhz");
    const std::string max_f = read_trimmed_file(entry.path() / "gt_max_freq_mhz");
    const std::string rp0 = read_trimmed_file(entry.path() / "gt_RP0_freq_mhz");
    if (cur.empty() && act.empty() && max_f.empty()) continue;
    if (found) os << "; ";
    os << cname << " cur=" << (cur.empty() ? "?" : cur)
       << " act=" << (act.empty() ? "?" : act)
       << " min=" << (min_f.empty() ? "?" : min_f)
       << " max=" << (max_f.empty() ? "?" : max_f)
       << " RP0=" << (rp0.empty() ? "?" : rp0) << " MHz";
    found = true;
  }
  return found ? os.str() : "unavailable (no gt_*_freq_mhz sysfs)";
}

PagedKvRooflineMetrics derive_paged_kv_roofline(const ArcjetModelConfig& cfg,
                                                uint32_t total_pages,
                                                uint32_t pinned_pages,
                                                uint32_t cached_unpinned_pages,
                                                uint32_t free_pages,
                                                uint64_t shared_page_hits,
                                                uint64_t cow_tail_pages,
                                                uint64_t evicted_pages,
                                                bool paged_enabled,
                                                bool is_q8g32,
                                                bool is_nvfp4,
                                                uint64_t kv_budget_bytes) noexcept {
  PagedKvRooflineMetrics m{};
  m.paged_kv_enabled = paged_enabled;
  m.total_pages = total_pages;
  m.pinned_pages = pinned_pages;
  m.cached_unpinned_pages = cached_unpinned_pages;
  m.free_pages = free_pages;
  m.shared_page_hits = shared_page_hits;
  m.cow_tail_pages = cow_tail_pages;
  m.evicted_pages = evicted_pages;
  m.zero_copy_rows_saved = shared_page_hits * static_cast<uint64_t>(kPagedKvPageTokens);

  uint32_t dn_layers = 0u;
  uint32_t qsa_layers = 0u;
  count_layer_types(cfg, dn_layers, qsa_layers);
  const uint32_t kpool = (cfg.indexer_compress_ratio > 0u) ? cfg.indexer_compress_ratio : 4u;
  const bool has_mtp = (cfg.mtp_num_hidden_layers > 0u);
  const uint32_t elem_x2 = is_nvfp4 ? 1u : (is_q8g32 ? 2u : 4u);
  const KvPoolTrimRecommendation cur_rec =
      recommend_kv_pool_rows(qsa_layers, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, elem_x2,
                             kv_budget_bytes, Qwen4Config::indexer_head_dim, kpool, has_mtp);
  const KvPoolTrimRecommendation q8_rec =
      recommend_kv_pool_rows(qsa_layers, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, 2u,
                             kv_budget_bytes, Qwen4Config::indexer_head_dim, kpool, has_mtp);
  const KvPoolTrimRecommendation nv4_rec =
      recommend_kv_pool_rows(qsa_layers, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, 1u,
                             kv_budget_bytes, Qwen4Config::indexer_head_dim, kpool, has_mtp);
  m.bytes_per_row = cur_rec.bytes_per_row;
  m.zero_copy_bytes_saved = m.zero_copy_rows_saved * cur_rec.bytes_per_row;
  m.recommended_q8g32_rows = q8_rec.recommended_rows;
  m.recommended_nvfp4_rows = nv4_rec.recommended_rows;
  return m;
}

std::string format_paged_kv_roofline_report(const PagedKvRooflineMetrics& m) {
  char buf[512];
  std::snprintf(
      buf, sizeof(buf),
      "[PAGED-KV-ROOFLINE] mode=%s | pages=%u (pinned=%u cached=%u free=%u) | "
      "zero_copy_hits=%llu pages (%llu rows, %.2f MiB saved) | cow_tails=%llu evicted=%llu | "
      "ARCJET_KV_POOL_ROWS_rec(Q8g32=%u, NVFP4=%u)\n",
      m.paged_kv_enabled ? "paged_mutable" : "rerecord",
      m.total_pages, m.pinned_pages, m.cached_unpinned_pages, m.free_pages,
      static_cast<unsigned long long>(m.shared_page_hits),
      static_cast<unsigned long long>(m.zero_copy_rows_saved),
      static_cast<double>(m.zero_copy_bytes_saved) / (1024.0 * 1024.0),
      static_cast<unsigned long long>(m.cow_tail_pages),
      static_cast<unsigned long long>(m.evicted_pages),
      m.recommended_q8g32_rows, m.recommended_nvfp4_rows);
  return std::string(buf);
}

}  // namespace arcjet::models::qwen4
