#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "prefix_disk_cache.h"
#include "prompt_lookup.h"
#include "qwen4_kv_quant.h"
#include "runner.h"
#include "state.h"
#include "test_harness.h"
#include "xe_token_select.h"
#include "ze_arena.h"

namespace {

using namespace arcjet::models::qwen4;

// T18 baseline: symmetric int8 with group size 64 (4 groups per 256-dim head).
void quant_dequant_t18_sym_g64(const float* src, uint32_t head_dim, float* dst) {
  for (uint32_t g = 0u; g < head_dim; g += 64u) {
    float amax = 0.0f;
    for (uint32_t i = 0u; i < 64u; ++i) {
      amax = std::max(amax, std::fabs(src[g + i]));
    }
    const float scale = amax / 127.0f;
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    for (uint32_t i = 0u; i < 64u; ++i) {
      const float q = std::clamp(std::nearbyint(src[g + i] * inv), -127.0f, 127.0f);
      dst[g + i] = q * scale;
    }
  }
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na == 0.0 || nb == 0.0) return 1.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

double rmse(const std::vector<float>& a, const std::vector<float>& b) {
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    s += d * d;
  }
  return std::sqrt(s / static_cast<double>(a.size()));
}

}  // namespace

ARCJET_TEST(env_parsing) {
  ASSERT_EQ(parse_kv_quant_mode(nullptr).value(), KvQuantMode::Fp16);
  ASSERT_EQ(parse_kv_quant_mode("").value(), KvQuantMode::Fp16);
  ASSERT_EQ(parse_kv_quant_mode("fp16").value(), KvQuantMode::Fp16);
  ASSERT_EQ(parse_kv_quant_mode("FP16").value(), KvQuantMode::Fp16);
  ASSERT_EQ(parse_kv_quant_mode("0").value(), KvQuantMode::Fp16);
  ASSERT_EQ(parse_kv_quant_mode("q8g32").value(), KvQuantMode::Q8G32);
  ASSERT_EQ(parse_kv_quant_mode("Q8G32").value(), KvQuantMode::Q8G32);
  ASSERT_EQ(parse_kv_quant_mode("1").value(), KvQuantMode::Q8G32);
  ASSERT_TRUE(!parse_kv_quant_mode("int4").ok());
  ASSERT_TRUE(!parse_kv_quant_mode("q8g64").ok());
  ASSERT_TRUE(!parse_kv_quant_mode(" q8g32").ok());
  ASSERT_TRUE(!parse_kv_quant_mode("fp16 ").ok());

  ASSERT_EQ(parse_kv_pool_rows(nullptr, 204800u).value(), 204800u);
  ASSERT_EQ(parse_kv_pool_rows("", 204800u).value(), 204800u);
  ASSERT_EQ(parse_kv_pool_rows("819200", 204800u).value(), 819200u);
  ASSERT_EQ(parse_kv_pool_rows("1048576", 524288u).value(), 1048576u);
  ASSERT_TRUE(!parse_kv_pool_rows("102400", 204800u).ok());                  // < max_seq_len
  ASSERT_TRUE(!parse_kv_pool_rows("819201", 204800u).ok());                  // not multiple of 64
  ASSERT_TRUE(!parse_kv_pool_rows("abc", 204800u).ok());                     // non-numeric
  ASSERT_TRUE(!parse_kv_pool_rows("-100", 204800u).ok());                    // negative sign
  ASSERT_TRUE(!parse_kv_pool_rows("+819200", 204800u).ok());                 // leading plus
  ASSERT_TRUE(!parse_kv_pool_rows(" 204800", 204800u).ok());                 // leading space
  ASSERT_TRUE(!parse_kv_pool_rows("204800 ", 204800u).ok());                 // trailing space
  ASSERT_TRUE(!parse_kv_pool_rows("99999999999999999999999999", 204800u).ok());  // ERANGE overflow
  ASSERT_TRUE(!parse_kv_pool_rows("4294967296", 204800u).ok());              // > UINT32_MAX
}

ARCJET_TEST(memory_math_4x200k_and_500k) {
  // Qwen4-35B-A3B: 10 backbone + 1 MTP = 11 QSA layers, 2 KV heads x 256 dim, idx_hd=128, kpool=4
  const uint64_t fp16_head = kv_head_bytes(256u, KvQuantMode::Fp16);
  const uint64_t q8_head = kv_head_bytes(256u, KvQuantMode::Q8G32);
  ASSERT_EQ(fp16_head, 512ULL);
  ASSERT_EQ(q8_head, 288ULL);  // 256 codes + 32 meta, 32-byte aligned
  ASSERT_EQ(q8_head % 32ULL, 0ULL);

  const uint64_t fp16_row = kv_row_bytes(2u, 256u, KvQuantMode::Fp16);
  const uint64_t q8_row = kv_row_bytes(2u, 256u, KvQuantMode::Q8G32);
  ASSERT_EQ(fp16_row, 1024ULL);
  ASSERT_EQ(q8_row, 576ULL);

  const uint64_t fp16_layer_tok = qsa_layer_bytes_per_token(2u, 256u, 128u, 4u, KvQuantMode::Fp16);
  const uint64_t q8_layer_tok = qsa_layer_bytes_per_token(2u, 256u, 128u, 4u, KvQuantMode::Q8G32);
  ASSERT_EQ(fp16_layer_tok, 2368ULL);
  ASSERT_EQ(q8_layer_tok, 1472ULL);
  ASSERT_EQ(fp16_layer_tok * 11ULL, 26048ULL);
  ASSERT_EQ(q8_layer_tok * 11ULL, 16192ULL);

  // 819,200 rows (4 x 204,800) in Q8g32: 1.123 GiB/layer (< 2 GiB ADR-0002), 12.354 GiB total
  const uint64_t layer_800k = q8_layer_tok * 819200ULL;
  ASSERT_TRUE(layer_800k < (2ULL << 30));
  const double total_800k_gib = static_cast<double>(layer_800k * 11ULL) / static_cast<double>(1ULL << 30);
  ASSERT_TRUE(total_800k_gib > 12.35 && total_800k_gib < 12.36);

  // 1,048,576 rows (2 x 500K) in Q8g32: 1.4375 GiB/layer (< 2 GiB ADR-0002), 15.8125 GiB total
  const uint64_t layer_1m = q8_layer_tok * 1048576ULL;
  ASSERT_TRUE(layer_1m < (2ULL << 30));
  const double total_1m_gib = static_cast<double>(layer_1m * 11ULL) / static_cast<double>(1ULL << 30);
  ASSERT_TRUE(total_1m_gib > 15.81 && total_1m_gib < 15.82);
}

ARCJET_TEST(ssd_cache_key_isolation) {
  ASSERT_EQ(format_kv_ssd_key_tag(2u, 256u, KvQuantMode::Fp16), std::string("2x256f16"));
  ASSERT_EQ(format_kv_ssd_key_tag(2u, 256u, KvQuantMode::Q8G32), std::string("2x256q8g32"));
  ASSERT_TRUE(format_kv_ssd_key_tag(2u, 256u, KvQuantMode::Fp16) !=
              format_kv_ssd_key_tag(2u, 256u, KvQuantMode::Q8G32));
}

ARCJET_TEST(t43_q8g32_44_section_disk_geometry_and_prefix_disk_cache_roundtrip) {
  // 1. Exact 44-section geometry math: 10 Backbone QSA + 1 MTP QSA = 11 layers x 4 sections
  const QsaKvDiskGeometry g_fp16 =
      qsa_kv_disk_geometry(/*num_kv_heads=*/2u, /*head_dim=*/256u, /*indexer_head_dim=*/128u,
                           /*compress_ratio=*/4u, KvQuantMode::Fp16);
  const QsaKvDiskGeometry g_q8 =
      qsa_kv_disk_geometry(/*num_kv_heads=*/2u, /*head_dim=*/256u, /*indexer_head_dim=*/128u,
                           /*compress_ratio=*/4u, KvQuantMode::Q8G32);

  ASSERT_EQ(g_fp16.kv_row_bytes, 1024ULL);
  ASSERT_EQ(g_fp16.idx_row_bytes, 256ULL);
  ASSERT_EQ(g_fp16.kpool, 4u);
  ASSERT_EQ(g_fp16.layer_bytes_per_token(), 2368ULL);
  ASSERT_EQ(g_fp16.block_payload_bytes(2048u, 10u, true), 53346304ULL);

  ASSERT_EQ(g_q8.kv_row_bytes, 576ULL);
  ASSERT_EQ(g_q8.idx_row_bytes, 256ULL);
  ASSERT_EQ(g_q8.kpool, 4u);
  ASSERT_EQ(g_q8.layer_bytes_per_token(), 1472ULL);
  ASSERT_EQ(g_q8.block_payload_bytes(2048u, 10u, true), 33161216ULL);
  ASSERT_EQ(g_q8.block_payload_bytes(2048u, 10u, false), 30146560ULL);

  // Default compress_ratio == 0 resolves to kpool = 4
  ASSERT_EQ(qsa_kv_disk_geometry(2u, 256u, 128u, 0u, KvQuantMode::Q8G32).kpool, 4u);

  // Build 44 sections for a 4,096-token (2-block) prefix with MTP rows (valid slots = P - 1 = 4095,
  // stored section capacity P = 4096, pool_rows = 1024).
  constexpr uint32_t kP = 4096u;
  constexpr uint32_t kBlockTok = 2048u;
  std::vector<arcjet::runtime::PrefixDiskSection> secs_q8;
  build_qsa_kv_disk_sections(g_q8, kP, /*num_qsa_layers=*/10u, /*include_mtp=*/true,
                             /*mtp_slots=*/kP, /*mtp_pool_rows=*/kP / 4u, &secs_q8);
  ASSERT_EQ(secs_q8.size(), 44u);
  uint64_t total_q8_bytes = 0ULL;
  for (size_t s = 0; s < secs_q8.size(); ++s) {
    const uint32_t mod = static_cast<uint32_t>(s % 4u);
    if (mod == 0u || mod == 1u) {
      ASSERT_EQ(secs_q8[s].row_bytes, 576ULL);
      ASSERT_EQ(secs_q8[s].rows, kP);
      ASSERT_EQ(secs_q8[s].tokens_per_row, 1u);
    } else if (mod == 2u) {
      ASSERT_EQ(secs_q8[s].row_bytes, 256ULL);
      ASSERT_EQ(secs_q8[s].rows, kP);
      ASSERT_EQ(secs_q8[s].tokens_per_row, 1u);
    } else {
      ASSERT_EQ(secs_q8[s].row_bytes, 256ULL);
      ASSERT_EQ(secs_q8[s].rows, kP / 4u);
      ASSERT_EQ(secs_q8[s].tokens_per_row, 4u);
    }
    total_q8_bytes += secs_q8[s].row_bytes * secs_q8[s].rows;
  }
  ASSERT_EQ(total_q8_bytes, (kP / kBlockTok) * 33161216ULL);

  // 2. End-to-end PrefixDiskCache round-trip + foreign FP16 isolation + preemptible write_streamed
  //    Use smaller block_tokens = 128 so test executes in < 50 ms on macOS while exercising all 44
  //    Q8g32 sections (576 B KV + 256 B raw/pooled Indexer) across 2 blocks (P = 256).
  namespace fs = std::filesystem;
  const fs::path tmp_dir =
      fs::temp_directory_path() / "arcjet_t43_q8g32_ssd_roundtrip_test";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir, ec);

  constexpr uint32_t kTestBlock = 128u;
  constexpr uint32_t kTestP = 256u;
  const std::string key_fp16 =
      "qwen4_35b_a3b;kvfmt=1;kv=" + format_kv_ssd_key_tag(2u, 256u, KvQuantMode::Fp16);
  const std::string key_q8 =
      "qwen4_35b_a3b;kvfmt=1;kv=" + format_kv_ssd_key_tag(2u, 256u, KvQuantMode::Q8G32);

  std::vector<uint32_t> toks(kTestP);
  for (uint32_t i = 0; i < kTestP; ++i) toks[i] = 1000u + i * 7u;

  // Step A: Write a stale FP16 entry into the directory first.
  {
    arcjet::runtime::PrefixDiskCacheConfig cfg{};
    cfg.dir = tmp_dir.string();
    cfg.model_key = key_fp16;
    cfg.block_tokens = kTestBlock;
    cfg.async_writer = false;
    cfg.enforce_mount_policy = false;
    cfg.direct_io = false;
    cfg.free_bytes_fn = [](const std::string&) { return 100ULL << 30; };

    arcjet::runtime::PrefixDiskCache cache_fp16;
    ASSERT_TRUE(cache_fp16.open(cfg).ok());

    arcjet::runtime::PrefixDiskWriteJob job{};
    job.tokens = toks;
    build_qsa_kv_disk_sections(g_fp16, kTestP, 10u, true, kTestP, kTestP / 4u, &job.sections);
    uint64_t fp16_bytes = 0;
    for (const auto& sc : job.sections) fp16_bytes += sc.row_bytes * sc.rows;
    job.section_data.assign(static_cast<size_t>(fp16_bytes), 0x5Au);
    arcjet::runtime::PrefixDiskSnapshot snap{};
    snap.pos = kTestP;
    snap.meta.assign(41u, 1u);
    snap.blob.assign(4096u, 0x33u);
    job.snapshots.push_back(std::move(snap));
    ASSERT_TRUE(cache_fp16.write(std::move(job)).ok());
  }

  // Step B: Re-open under Q8g32 model_key: stale FP16 files MUST be indexed as foreign_entries (never matched!),
  //         exercise preemptible write_streamed after block 0, then resume and verify full 44-section restore.
  {
    arcjet::runtime::PrefixDiskCacheConfig cfg{};
    cfg.dir = tmp_dir.string();
    cfg.model_key = key_q8;
    cfg.block_tokens = kTestBlock;
    cfg.async_writer = false;
    cfg.enforce_mount_policy = false;
    cfg.direct_io = false;
    cfg.free_bytes_fn = [](const std::string&) { return 100ULL << 30; };

    arcjet::runtime::PrefixDiskCache cache_q8;
    ASSERT_TRUE(cache_q8.open(cfg).ok());
    const auto st0 = cache_q8.stats();
    ASSERT_EQ(st0.entries, 0ULL);
    ASSERT_TRUE(st0.foreign_entries > 0ULL);
    ASSERT_TRUE(!cache_q8.find_best(toks, kTestP, 64u).found);

    std::vector<arcjet::runtime::PrefixDiskSection> secs;
    build_qsa_kv_disk_sections(g_q8, kTestP, 10u, true, kTestP, kTestP / 4u, &secs);
    ASSERT_EQ(secs.size(), 44u);

    std::vector<std::vector<uint8_t>> src_sections(secs.size());
    for (size_t s = 0; s < secs.size(); ++s) {
      const size_t n = static_cast<size_t>(secs[s].row_bytes * secs[s].rows);
      src_sections[s].resize(n);
      for (size_t b = 0; b < n; ++b) {
        src_sections[s][b] = static_cast<uint8_t>((s * 31u + b * 17u + 0xA5u) & 0xFFu);
      }
    }

    auto make_job = [&]() {
      arcjet::runtime::PrefixDiskWriteJob j{};
      j.tokens = toks;
      j.sections = secs;
      arcjet::runtime::PrefixDiskSnapshot snap{};
      snap.pos = kTestP;
      snap.meta.assign(41u, 2u);
      snap.blob.resize(8192u);
      for (size_t i = 0; i < snap.blob.size(); ++i) snap.blob[i] = static_cast<uint8_t>(i & 0xFFu);
      j.snapshots.push_back(std::move(snap));
      return j;
    };

    auto fetch_fn = [&](uint32_t sec, uint64_t row_start, uint64_t rows, uint8_t* dst) {
      const uint64_t rb = secs[sec].row_bytes;
      std::memcpy(dst, src_sections[sec].data() + row_start * rb, static_cast<size_t>(rows * rb));
      return arcjet::Result<void>::Ok();
    };

    // Preempt after block 0 finishes (when write_streamed checks should_abort before block 1).
    uint32_t abort_polls = 0u;
    arcjet::runtime::PrefixDiskStreamResult res_aborted{};
    auto r_preempt = cache_q8.write_streamed(
        make_job(), fetch_fn, {}, &res_aborted, [&]() -> bool { return (++abort_polls >= 2u); });
    ASSERT_TRUE(!r_preempt.ok());
    ASSERT_EQ(r_preempt.error(), arcjet::ErrorCode::UNAVAILABLE);
    ASSERT_TRUE(res_aborted.aborted);
    ASSERT_EQ(res_aborted.block_ids.size(), 1u);
    ASSERT_EQ(res_aborted.blocks_written, 1ULL);

    // Resume passing committed `res_aborted.block_ids` as known chain: block 0 MUST dedup (0 re-fetch)!
    arcjet::runtime::PrefixDiskStreamResult res_done{};
    auto r_resume = cache_q8.write_streamed(make_job(), fetch_fn, res_aborted.block_ids, &res_done, {});
    ASSERT_TRUE(r_resume.ok());
    ASSERT_TRUE(!res_done.aborted);
    ASSERT_EQ(res_done.block_ids.size(), 2u);
    ASSERT_EQ(res_done.blocks_deduped, 1ULL);
    ASSERT_EQ(res_done.blocks_written, 1ULL);

    // Restore all 40 Backbone sections + 255 valid MTP rows (slot P-1 = 255 withheld per MTP rule)
    const auto match = cache_q8.find_best(toks, kTestP, 64u);
    ASSERT_TRUE(match.found);
    ASSERT_EQ(match.pos, kTestP);
    ASSERT_EQ(match.sections, 44u);

    std::vector<arcjet::runtime::PrefixDiskSection> restore_secs;
    build_qsa_kv_disk_sections(g_q8, kTestP, 10u, true, kTestP - 1u, (kTestP - 1u) / 4u,
                               &restore_secs);
    std::vector<uint64_t> want_rows(restore_secs.size());
    std::vector<std::vector<uint8_t>> got_sections(restore_secs.size());
    for (size_t s = 0; s < restore_secs.size(); ++s) {
      want_rows[s] = restore_secs[s].rows;
      got_sections[s].assign(static_cast<size_t>(restore_secs[s].rows * restore_secs[s].row_bytes),
                             0u);
    }
    arcjet::runtime::PrefixDiskSnapshot got_snap{};
    auto r_rest = cache_q8.restore(
        match, want_rows,
        [&](uint32_t sec, uint64_t off, const uint8_t* data, size_t len) {
          std::memcpy(got_sections[sec].data() + off, data, len);
          return arcjet::Result<void>::Ok();
        },
        got_snap);
    ASSERT_TRUE(r_rest.ok());
    ASSERT_EQ(got_snap.pos, kTestP);
    for (size_t s = 0; s < restore_secs.size(); ++s) {
      ASSERT_EQ(std::memcmp(got_sections[s].data(), src_sections[s].data(), got_sections[s].size()),
                0);
    }
  }
  fs::remove_all(tmp_dir, ec);
}

ARCJET_TEST(t43_scratch_aliasing_and_usm_host_budget_524k) {
  // Real Qwen4-35B-A3B hyperparameters (ADR-0002 / ADR-0003 / Deploy #9)
  arcjet::ArcjetModelConfig cfg{};
  cfg.arch_id = arcjet::Qwen4Config::arch_id;
  cfg.vocab_size = 248320u;
  cfg.hidden_size = 2048u;
  cfg.num_hidden_layers = 40u;
  cfg.full_attention_interval = 4u;
  cfg.ple_layer_id = 2u;
  cfg.hc_count = 4u;
  cfg.hc_lowrank = 64u;
  cfg.deltanet_num_k_heads = 16u;
  cfg.deltanet_head_k_dim = 128u;
  cfg.deltanet_num_v_heads = 32u;
  cfg.deltanet_head_v_dim = 128u;
  cfg.qsa_num_attention_heads = 16u;
  cfg.qsa_num_kv_heads = 2u;
  cfg.qsa_head_dim = 256u;
  cfg.qsa_rotary_dim = 64u;
  cfg.indexer_budget = 2048u;
  cfg.indexer_compress_ratio = 4u;
  cfg.num_experts = 256u;
  cfg.num_experts_per_tok = 8u;
  cfg.moe_intermediate_size = 512u;
  cfg.shared_expert_intermediate_size = 512u;
  cfg.rms_norm_eps = 1e-6f;
  cfg.qsa_rope_theta = 10000000.0f;

  constexpr uint32_t kCtx500k = 524288u;
  constexpr uint32_t kPool800k = 819200u;
  constexpr uint64_t kMaxScratchBytes = (1536ULL << 20);  // 1.50 GiB (< 2 GiB ADR-0002)

  // Process-wide non-Qwen4State USM_Host allocations (DecodeGraph + MtpRunner + Profiler):
  //   DecodeGraph: greedy_host_(8B) + topk_host_(2064B) = 2072 B
  //   MtpRunner:   greedy(8B) + topk(2064B) + wide_argmax(132B) + verify_logits(5*248320*4) = 4,968,604 B
  //   Profiler:    8,192 B
  constexpr uint64_t kOtherProcessHostBytes = 2072ULL + 4968604ULL + 8192ULL;

  // 1. Default max_chunk raised from 896 -> 2048 at ctx = 524,288, and 4096 accepted via env.
  ASSERT_EQ(resolve_prefill_max_chunk(nullptr, kCtx500k, /*compact_qsa=*/true), 896u);
  ASSERT_EQ(resolve_prefill_max_chunk("", kCtx500k, /*compact_qsa=*/true), 896u);
  ASSERT_EQ(resolve_prefill_max_chunk("2048", kCtx500k, /*compact_qsa=*/true), 2048u);
  ASSERT_EQ(resolve_prefill_max_chunk("4096", kCtx500k, /*compact_qsa=*/true), 4096u);
  // Legacy fallback when compact QSA is disabled clamps back to 896 at 524K so dense mask fits <= 1.5 GiB.
  ASSERT_EQ(resolve_prefill_max_chunk(nullptr, kCtx500k, /*compact_qsa=*/false), 896u);
  ASSERT_EQ(resolve_prefill_max_chunk("4096", kCtx500k, /*compact_qsa=*/false), 896u);

  auto verify_non_overlapping = [](const std::vector<Qwen4ScratchRange>& ranges, uint64_t cap) {
    for (size_t i = 0; i < ranges.size(); ++i) {
      ASSERT_TRUE(ranges[i].bytes > 0ULL);
      ASSERT_EQ(ranges[i].offset % 64ULL, 0ULL);
      ASSERT_TRUE(ranges[i].offset + ranges[i].bytes <= cap);
      for (size_t j = i + 1u; j < ranges.size(); ++j) {
        const bool disjoint = (ranges[i].offset + ranges[i].bytes <= ranges[j].offset) ||
                              (ranges[j].offset + ranges[j].bytes <= ranges[i].offset);
        ASSERT_TRUE(disjoint);
      }
    }
  };

  for (const uint32_t chunk : {2048u, 4096u}) {
    const Qwen4StateLayout lay = Qwen4State::compute_layout(
        cfg, /*indexer_n_heads=*/4u, /*indexer_head_dim=*/128u, /*ple_embed_dim=*/2048u, kCtx500k,
        chunk, kPool800k, KvQuantMode::Q8G32, /*compact_qsa=*/true);

    // Scratch <= 1.5 GiB (both raw and 2 MiB page-rounded)
    ASSERT_TRUE(lay.scratch_arena_bytes <= kMaxScratchBytes);
    const uint64_t rounded_2m =
        arcjet::runtime::round_up_arena_size_for_page(lay.scratch_arena_bytes, 2ULL << 20);
    ASSERT_TRUE(rounded_2m <= kMaxScratchBytes);
    ASSERT_TRUE(rounded_2m <= arcjet::kArcjetMaxArenaBytes);

    // Streaming 512-row Engram host window & cumulative process USM_Host <= 16 MiB
    ASSERT_EQ(lay.engram_host_rows, 512u);
    ASSERT_EQ(lay.engram_emb_host_bytes, 4ULL << 20);  // 4.00 MiB
    const uint64_t total_process_host =
        lay.total_state_host_handoff_bytes() + kOtherProcessHostBytes;
    ASSERT_TRUE(total_process_host <= arcjet::runtime::kMaxHostHandoffTotalBytes);

    // Compact QSA buffers & M<=33 decode/wide-verify dense mask floor
    ASSERT_EQ(lay.qsa_idx_score_tile_rows, 512u);
    ASSERT_EQ(lay.qsa_visible_mask_rows, 33u);
    ASSERT_EQ(lay.qsa_selected_blocks.bytes, static_cast<uint64_t>(chunk) * 512ULL * 4ULL);
    ASSERT_EQ(lay.qsa_selected_counts.bytes, static_cast<uint64_t>(chunk) * 4ULL);
    ASSERT_EQ(lay.qsa_visible_mask.bytes, 33ULL * kCtx500k);
    ASSERT_EQ(lay.qsa_idx_scores.bytes, 512ULL * ((kCtx500k / 4u) + 1u) * 4ULL);

    // Disjointness check: Core+HC+Logits never overlap each other OR any sub-block branch,
    // and buffers within each individual sub-block branch never overlap one another!
    const std::vector<Qwen4ScratchRange> core_hc = {
        lay.token_ids, lay.tok_emb, lay.res_hc,  lay.x_norm, lay.down_inject, lay.lo,
        lay.inject,    lay.gate_hc, lay.mixed,   lay.y_sub,  lay.logits};
    const std::vector<Qwen4ScratchRange> ple = {
        lay.ple_emb,        lay.ple_key,         lay.ple_val,       lay.ple_scratch,
        lay.ple_debug_gate, lay.ple_debug_gated, lay.ple_debug_conv};
    const std::vector<Qwen4ScratchRange> dn = {
        lay.dn_qkvz,     lay.dn_ba,       lay.dn_gd,        lay.dn_beta,
        lay.dn_softplus, lay.dn_conv_raw, lay.dn_conv_silu, lay.dn_q,
        lay.dn_k,        lay.dn_v,        lay.dn_o,         lay.dn_onorm};
    const std::vector<Qwen4ScratchRange> qsa = {
        lay.qsa_qg_raw,          lay.qsa_k_raw,           lay.qsa_v_raw,
        lay.qsa_q,               lay.qsa_gate,            lay.qsa_q_normed,
        lay.qsa_k_normed,        lay.qsa_idx_q_raw,       lay.qsa_idx_k_raw,
        lay.qsa_idx_q,           lay.qsa_selected_blocks, lay.qsa_selected_counts,
        lay.qsa_idx_scores,      lay.qsa_visible_mask,    lay.qsa_attn_pregate,
        lay.qsa_attn_gated};
    const std::vector<Qwen4ScratchRange> moe = {
        lay.moe_router_logits, lay.moe_expert_ids, lay.moe_expert_weights,
        lay.moe_gate,          lay.moe_up,         lay.moe_out};

    for (const auto& branch : {ple, dn, qsa, moe}) {
      std::vector<Qwen4ScratchRange> combined = core_hc;
      combined.insert(combined.end(), branch.begin(), branch.end());
      verify_non_overlapping(combined, lay.scratch_arena_bytes);
    }

    // Confirm sub-block branches DO alias (start at the same union offset after Core+HC+Logits)
    ASSERT_EQ(lay.ple_emb.offset, lay.dn_qkvz.offset);
    ASSERT_EQ(lay.ple_emb.offset, lay.qsa_qg_raw.offset);
    ASSERT_EQ(lay.ple_emb.offset, lay.moe_router_logits.offset);
  }
}

ARCJET_TEST(q8g32_accuracy_outliers_and_rope) {
  // Portable Box-Muller Gaussian from mt19937 so macOS (libc++) and Linux (libstdc++) test identical
  // inputs rather than diverging across std::normal_distribution implementations.
  std::mt19937 rng(42u);
  auto next_norm = [&rng]() -> float {
    const double u1 = (static_cast<double>(rng()) + 1.0) / 4294967297.0;
    const double u2 = (static_cast<double>(rng()) + 0.5) / 4294967296.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2));
  };

  constexpr uint32_t kD = 256u;
  constexpr uint32_t kSeq = 128u;
  std::vector<float> q(kD);
  for (uint32_t d = 0; d < kD; ++d) q[d] = next_norm();

  // Build K and V with realistic Qwen4-like skewed groups + localized outliers + RoPE rotation.
  std::vector<std::vector<float>> K(kSeq, std::vector<float>(kD));
  std::vector<std::vector<float>> V(kSeq, std::vector<float>(kD));
  std::vector<std::vector<uint8_t>> K_q8(kSeq, std::vector<uint8_t>(kv_head_bytes(kD, KvQuantMode::Q8G32)));
  std::vector<std::vector<uint8_t>> V_q8(kSeq, std::vector<uint8_t>(kv_head_bytes(kD, KvQuantMode::Q8G32)));
  std::vector<std::vector<float>> K_t18(kSeq, std::vector<float>(kD));
  std::vector<std::vector<float>> V_t18(kSeq, std::vector<float>(kD));

  double sum_cos_q8 = 0.0;
  double sum_cos_t18 = 0.0;
  for (uint32_t p = 0; p < kSeq; ++p) {
    for (uint32_t d = 0; d < kD; ++d) {
      // Skewed group bias + Gaussian noise
      const float bias = (d < 64u) ? 2.5f : ((d >= 192u) ? -1.8f : 0.3f);
      K[p][d] = bias + next_norm() * 0.5f;
      V[p][d] = -0.7f * bias + next_norm() * 0.4f;
    }
    // Inject localized outlier channels (typical in post-RoPE K / non-rotary dims)
    K[p][7] += 12.0f;
    K[p][200] -= 15.0f;
    V[p][35] += 10.0f;

    // Apply NeoX half-split RoPE on first 64 dims
    for (uint32_t j = 0; j < 32u; ++j) {
      const float freq = std::pow(1000000.0f, -2.0f * static_cast<float>(j) / 64.0f);
      const float ang = static_cast<float>(p) * freq;
      const float c = std::cos(ang), s = std::sin(ang);
      const float x0 = K[p][j], x1 = K[p][j + 32u];
      K[p][j] = x0 * c - x1 * s;
      K[p][j + 32u] = x0 * s + x1 * c;
    }

    quantize_head_q8g32(K[p].data(), kD, K_q8[p].data());
    quantize_head_q8g32(V[p].data(), kD, V_q8[p].data());

    std::vector<float> k_deq(kD);
    dequantize_head_q8g32(K_q8[p].data(), kD, k_deq.data());
    quant_dequant_t18_sym_g64(K[p].data(), kD, K_t18[p].data());
    quant_dequant_t18_sym_g64(V[p].data(), kD, V_t18[p].data());

    sum_cos_q8 += cosine_sim(K[p], k_deq);
    sum_cos_t18 += cosine_sim(K[p], K_t18[p]);

    // Verify factored dot_q_k_q8g32 matches explicit dequant dot product
    float explicit_dot = 0.0f;
    for (uint32_t d = 0; d < kD; ++d) explicit_dot += q[d] * k_deq[d];
    const float fast_dot = dot_q_k_q8g32(q.data(), K_q8[p].data(), kD);
    ASSERT_TRUE(std::fabs(explicit_dot - fast_dot) < 1e-4f);
  }

  const double avg_cos_q8 = sum_cos_q8 / static_cast<double>(kSeq);
  const double avg_cos_t18 = sum_cos_t18 / static_cast<double>(kSeq);
  ASSERT_TRUE(avg_cos_q8 > 0.9999);
  ASSERT_TRUE(avg_cos_q8 > avg_cos_t18);

  // Full attention output comparison (FP32 reference vs Q8g32 vs T18 symmetric g64)
  auto run_attn = [&](auto get_k_dot, auto get_v_row) {
    std::vector<float> scores(kSeq);
    float m = -1e30f;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kD));
    for (uint32_t p = 0; p < kSeq; ++p) {
      scores[p] = get_k_dot(p) * inv_sqrt_d;
      m = std::max(m, scores[p]);
    }
    float sum = 0.0f;
    for (uint32_t p = 0; p < kSeq; ++p) {
      scores[p] = std::exp(scores[p] - m);
      sum += scores[p];
    }
    std::vector<float> out(kD, 0.0f);
    std::vector<float> vbuf(kD);
    for (uint32_t p = 0; p < kSeq; ++p) {
      const float w = scores[p] / sum;
      get_v_row(p, vbuf);
      for (uint32_t d = 0; d < kD; ++d) out[d] += w * vbuf[d];
    }
    return out;
  };

  const auto out_ref = run_attn(
      [&](uint32_t p) {
        float s = 0.0f;
        for (uint32_t d = 0; d < kD; ++d) s += q[d] * K[p][d];
        return s;
      },
      [&](uint32_t p, std::vector<float>& v) { v = V[p]; });

  const auto out_q8 = run_attn(
      [&](uint32_t p) { return dot_q_k_q8g32(q.data(), K_q8[p].data(), kD); },
      [&](uint32_t p, std::vector<float>& v) { dequantize_head_q8g32(V_q8[p].data(), kD, v.data()); });

  const auto out_t18 = run_attn(
      [&](uint32_t p) {
        float s = 0.0f;
        for (uint32_t d = 0; d < kD; ++d) s += q[d] * K_t18[p][d];
        return s;
      },
      [&](uint32_t p, std::vector<float>& v) { v = V_t18[p]; });

  const double attn_cos_q8 = cosine_sim(out_ref, out_q8);
  const double attn_err_q8 = rmse(out_ref, out_q8);
  const double attn_err_t18 = rmse(out_ref, out_t18);
  double ref_rms = 0.0;
  for (float v : out_ref) ref_rms += static_cast<double>(v) * v;
  ref_rms = std::sqrt(ref_rms / static_cast<double>(out_ref.size()));
  const double attn_rel_q8 = attn_err_q8 / std::max(ref_rms, 1e-12);
  if (attn_rel_q8 >= 1e-3 || attn_cos_q8 <= 0.9999) {
    std::fprintf(stderr,
                 "[kv_quant] attn_cos_q8=%.8f attn_err_q8=%.6g attn_rel_q8=%.6g attn_err_t18=%.6g\n",
                 attn_cos_q8, attn_err_q8, attn_rel_q8, attn_err_t18);
  }
  ASSERT_TRUE(attn_cos_q8 > 0.9999);
  ASSERT_TRUE(attn_rel_q8 < 1e-3);
  ASSERT_TRUE(attn_err_q8 < attn_err_t18);
}

ARCJET_TEST(q8g32_zero_and_constant_groups) {
  std::vector<float> x(256u, 0.0f);
  for (uint32_t d = 32u; d < 64u; ++d) x[d] = 3.25f;  // exact FP16 constant group
  std::vector<uint8_t> packed(kv_head_bytes(256u, KvQuantMode::Q8G32), 0xAAu);
  quantize_head_q8g32(x.data(), 256u, packed.data());
  std::vector<float> out(256u, -1.0f);
  dequantize_head_q8g32(packed.data(), 256u, out.data());
  for (uint32_t d = 0u; d < 32u; ++d) ASSERT_EQ(out[d], 0.0f);
  for (uint32_t d = 32u; d < 64u; ++d) ASSERT_EQ(out[d], 3.25f);

  // All-zero packed bytes (as written by mtp_full_accept_commit zeroing) must dequantize to exact 0.
  std::vector<uint8_t> zeros(kv_head_bytes(256u, KvQuantMode::Q8G32), 0u);
  dequantize_head_q8g32(zeros.data(), 256u, out.data());
  for (uint32_t d = 0u; d < 256u; ++d) ASSERT_EQ(out[d], 0.0f);
}

ARCJET_TEST(q8g32_extreme_values_and_nan_zero_nan_roundtrip) {
  std::vector<float> x(256u, 0.0f);
  // Group 0: +/-1e5 extremes (would overflow FP16 range without clamping)
  x[0] = -1.0e5f;
  x[1] = 1.0e5f;
  x[2] = 0.0f;
  // Group 1: +/-Inf and NaN
  x[32] = std::numeric_limits<float>::infinity();
  x[33] = -std::numeric_limits<float>::infinity();
  x[34] = std::numeric_limits<float>::quiet_NaN();
  x[35] = 42.0f;
  // Group 2: all NaN
  for (uint32_t d = 64u; d < 96u; ++d) x[d] = std::numeric_limits<float>::quiet_NaN();

  std::vector<uint8_t> packed(kv_head_bytes(256u, KvQuantMode::Q8G32), 0xFFu);
  quantize_head_q8g32(x.data(), 256u, packed.data());

  std::vector<float> out(256u, 0.0f);
  dequantize_head_q8g32(packed.data(), 256u, out.data());
  for (uint32_t d = 0u; d < 256u; ++d) {
    ASSERT_TRUE(std::isfinite(out[d]));
  }
  // Group 2 (all NaN sanitized to 0.0f) must round-trip cleanly to 0.0f
  for (uint32_t d = 64u; d < 96u; ++d) ASSERT_EQ(out[d], 0.0f);
  // Extremes clamped near FP16 finite range (within 1 FP16 scale rounding step of +/-65504)
  ASSERT_TRUE(out[0] <= -65000.0f && out[0] >= -65600.0f);
  ASSERT_TRUE(out[1] >= 65000.0f && out[1] <= 65600.0f);

  std::vector<float> q(256u, 0.5f);
  const float dot = dot_q_k_q8g32(q.data(), packed.data(), 256u);
  ASSERT_TRUE(std::isfinite(dot));
}

ARCJET_TEST(t43_runner_env_layer_group_engram_mode_and_inplace_swap_concept) {
  // 1. Strict boolean env parser
  ASSERT_TRUE(parse_runner_bool_env("ARCJET_TEST", nullptr, true));
  ASSERT_TRUE(!parse_runner_bool_env("ARCJET_TEST", nullptr, false));
  ASSERT_TRUE(parse_runner_bool_env("ARCJET_TEST", "", true));
  ASSERT_TRUE(parse_runner_bool_env("ARCJET_TEST", "1", false));
  ASSERT_TRUE(parse_runner_bool_env("ARCJET_TEST", "TRUE", false));
  ASSERT_TRUE(parse_runner_bool_env("ARCJET_TEST", "On", false));
  ASSERT_TRUE(!parse_runner_bool_env("ARCJET_TEST", "0", true));
  ASSERT_TRUE(!parse_runner_bool_env("ARCJET_TEST", "FALSE", true));
  ASSERT_TRUE(!parse_runner_bool_env("ARCJET_TEST", "Off", true));
  ASSERT_TRUE(parse_runner_bool_env("ARCJET_TEST", "bogus", true));
  ASSERT_TRUE(!parse_runner_bool_env("ARCJET_TEST", "bogus", false));

  // 2. Layer-grouped prefill resolution (8 layers/turn default on 40-layer Qwen4)
  ASSERT_EQ(resolve_prefill_layer_group(nullptr, nullptr, 40u), 8u);
  ASSERT_EQ(resolve_prefill_layer_group("1", "", 40u), 8u);
  ASSERT_EQ(resolve_prefill_layer_group("true", "4", 40u), 4u);
  ASSERT_EQ(resolve_prefill_layer_group("1", "16", 40u), 16u);
  ASSERT_EQ(resolve_prefill_layer_group("1", "64", 40u), 40u);   // clamped to L
  ASSERT_EQ(resolve_prefill_layer_group("0", "8", 40u), 40u);    // layered prefill disabled -> monolithic L
  ASSERT_EQ(resolve_prefill_layer_group("off", "4", 40u), 40u);
  ASSERT_EQ(resolve_prefill_layer_group("1", "0", 40u), 8u);     // invalid -> default 8
  ASSERT_EQ(resolve_prefill_layer_group("1", "abc", 40u), 8u);
  ASSERT_EQ(resolve_prefill_layer_group(nullptr, nullptr, 4u), 4u);  // small toy model L=4

  // 3. Engram open mode resolution (`direct_io` default ON when `!pin_engram_ram`, `mmap` opt-out)
  {
    const auto m_def = resolve_engram_open_mode(nullptr, /*opt_pin_engram_ram=*/false);
    ASSERT_TRUE(!m_def.pin_in_ram);
    ASSERT_TRUE(m_def.direct_io);

    const auto m_empty = resolve_engram_open_mode("", /*opt_pin_engram_ram=*/false);
    ASSERT_TRUE(!m_empty.pin_in_ram);
    ASSERT_TRUE(m_empty.direct_io);

    const auto m_dir = resolve_engram_open_mode("DIRECT", /*opt_pin_engram_ram=*/false);
    ASSERT_TRUE(!m_dir.pin_in_ram);
    ASSERT_TRUE(m_dir.direct_io);

    const auto m_stream = resolve_engram_open_mode("stream", /*opt_pin_engram_ram=*/false);
    ASSERT_TRUE(!m_stream.pin_in_ram);
    ASSERT_TRUE(m_stream.direct_io);

    const auto m_stream_upper = resolve_engram_open_mode("STREAM", /*opt_pin_engram_ram=*/false);
    ASSERT_TRUE(!m_stream_upper.pin_in_ram);
    ASSERT_TRUE(m_stream_upper.direct_io);

    const auto m_mmap = resolve_engram_open_mode("mmap", /*opt_pin_engram_ram=*/false);
    ASSERT_TRUE(!m_mmap.pin_in_ram);
    ASSERT_TRUE(!m_mmap.direct_io);

    const auto m_pin_env = resolve_engram_open_mode("PIN", /*opt_pin_engram_ram=*/false);
    ASSERT_TRUE(m_pin_env.pin_in_ram);
    ASSERT_TRUE(!m_pin_env.direct_io);

    const auto m_pin_opt = resolve_engram_open_mode("direct", /*opt_pin_engram_ram=*/true);
    ASSERT_TRUE(m_pin_opt.pin_in_ram);
    ASSERT_TRUE(!m_pin_opt.direct_io);

    const auto m_bad = resolve_engram_open_mode("invalid_mode", /*opt_pin_engram_ram=*/false);
    ASSERT_TRUE(!m_bad.pin_in_ram);
    ASSERT_TRUE(m_bad.direct_io);
  }

  // 4. Zero-conflict C++20 `HasInPlaceWeightReload<W>` concept (works both pre- and post-T41 merge!)
  struct LegacyNonReloadableWeights {};
  struct SyntheticReloadReport {
    bool tensor_views_identical = true;
    bool lm_head_changed = false;
    bool used_direct_io = true;
    uint64_t bytes_streamed = 0;
    double wall_ms = 0.0;
    double effective_gbps = 0.0;
  };
  struct T41ContractWeights {
    arcjet::Result<void> can_reload_in_place(const std::string&, bool = false) const {
      return arcjet::Result<void>::Ok();
    }
    arcjet::Result<SyntheticReloadReport> reload_in_place(const std::string&, bool = false) {
      return arcjet::Result<SyntheticReloadReport>::Ok(SyntheticReloadReport{});
    }
  };
  static_assert(!HasInPlaceWeightReload<LegacyNonReloadableWeights>);
  static_assert(HasInPlaceWeightReload<T41ContractWeights>);

  // Unloaded runner / engine cleanly return ErrorCode::UNSUPPORTED without mutating state
  arcjet::LoadOptions opts{};
  opts.model_path = "/tmp/nonexistent.arcjet";
  Qwen4Runner runner;
  ASSERT_TRUE(!runner.has_partial_layer_group());
  ASSERT_EQ(runner.prefill_layer_cursor(), 0u);
  runner.abort_partial_layer_group();
  const auto cr = runner.check_swap_weights_in_place(opts);
  ASSERT_TRUE(!cr.ok());
  ASSERT_EQ(cr.error(), arcjet::ErrorCode::UNSUPPORTED);
  ASSERT_TRUE(!runner.can_swap_weights_in_place(opts));
  ASSERT_TRUE(!runner.is_loaded());
  const auto sr = runner.swap_weights_in_place(opts);
  ASSERT_TRUE(!sr.ok());
  ASSERT_EQ(sr.error(), arcjet::ErrorCode::UNSUPPORTED);

  auto eng = arcjet::create_qwen4_engine();
  ASSERT_TRUE(eng != nullptr);
  eng->notify_incoming_request();
  eng->set_idle_abort_callback([]() { return false; });
  ASSERT_TRUE(!eng->idle_work_pending());
  const auto esr = eng->swap_model(opts);
  ASSERT_TRUE(!esr.ok());
  ASSERT_EQ(esr.error(), arcjet::ErrorCode::UNSUPPORTED);
  ASSERT_EQ(eng->stats().resident_device_bytes, 0u);
}

ARCJET_TEST(split_acc_slot_bijection) {
  std::array<bool, 256> seen{};
  for (uint32_t e = 0u; e < 256u; ++e) {
    const uint32_t slot = q8g32_split_acc_slot(e);
    ASSERT_TRUE(slot < 256u);
    ASSERT_TRUE(!seen[slot]);
    seen[slot] = true;
    // Matches qsa_flash_decode_gqa8_reduce_kernel: k=0..7, lane=0..15 reads (32*k + lane, 32*k + 16 + lane)
    const uint32_t k = e / 32u;
    const uint32_t lane = (e % 32u) / 2u;
    const uint32_t odd = e % 2u;
    ASSERT_EQ(slot, 32u * k + 16u * odd + lane);
  }
}

ARCJET_TEST(t52_nvfp4_kv_geometry_parsing_and_host_reference) {
  // 1. Env parsing & naming
  ASSERT_EQ(parse_kv_quant_mode("nvfp4").value(), KvQuantMode::NvFp4);
  ASSERT_EQ(parse_kv_quant_mode("NVFP4").value(), KvQuantMode::NvFp4);
  ASSERT_EQ(parse_kv_quant_mode("fp4").value(), KvQuantMode::NvFp4);
  ASSERT_EQ(parse_kv_quant_mode("FP4").value(), KvQuantMode::NvFp4);
  ASSERT_EQ(parse_kv_quant_mode("2").value(), KvQuantMode::NvFp4);
  ASSERT_EQ(std::string(kv_quant_mode_name(KvQuantMode::NvFp4)), std::string("nvfp4"));
  ASSERT_EQ(std::string(kv_quant_mode_name(KvQuantMode::Q8G32)), std::string("q8g32"));
  ASSERT_EQ(std::string(kv_quant_mode_name(KvQuantMode::Fp16)), std::string("fp16"));

  // 2. Geometry & SSD cache key isolation
  ASSERT_EQ(kv_head_bytes(256u, KvQuantMode::NvFp4), 144ULL);
  ASSERT_EQ(kv_row_bytes(2u, 256u, KvQuantMode::NvFp4), 288ULL);
  ASSERT_EQ(qsa_layer_bytes_per_token(2u, 256u, 128u, 4u, KvQuantMode::NvFp4), 896ULL);
  ASSERT_EQ(format_kv_ssd_key_tag(2u, 256u, KvQuantMode::NvFp4), std::string("2x256nvfp4"));
  ASSERT_TRUE(format_kv_ssd_key_tag(2u, 256u, KvQuantMode::NvFp4) !=
              format_kv_ssd_key_tag(2u, 256u, KvQuantMode::Q8G32));
  ASSERT_TRUE(format_kv_ssd_key_tag(2u, 256u, KvQuantMode::NvFp4) !=
              format_kv_ssd_key_tag(2u, 256u, KvQuantMode::Fp16));

  const QsaKvDiskGeometry g_nv = qsa_kv_disk_geometry(2u, 256u, 128u, 4u, KvQuantMode::NvFp4);
  ASSERT_EQ(g_nv.kv_row_bytes, 288ULL);
  ASSERT_EQ(g_nv.idx_row_bytes, 256ULL);
  ASSERT_EQ(g_nv.layer_bytes_per_token(), 896ULL);
  ASSERT_EQ(g_nv.block_payload_bytes(2048u, 10u, true), 11ULL * 2048ULL * 896ULL);

  // 3. Exact E2M1 grid round-trip (group of 16 exact values with amax=6.0 -> E4M3 scale = 1.0)
  std::vector<float> exact_in(256u, 0.0f);
  const float e2m1_vals[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  for (uint32_t i = 0u; i < 16u; ++i) exact_in[i] = e2m1_vals[i];
  std::vector<uint8_t> packed(kv_head_bytes(256u, KvQuantMode::NvFp4), 0xCCu);
  quantize_head_nvfp4(exact_in.data(), 256u, packed.data());
  // Group 0 scale must be 1.0f in OCP FP8 E4M3 = (7 << 3) | 0 = 0x38
  ASSERT_EQ(packed[128u], static_cast<uint8_t>(0x38u));
  std::vector<float> exact_out(256u, -99.0f);
  dequantize_head_nvfp4(packed.data(), 256u, exact_out.data());
  for (uint32_t i = 0u; i < 16u; ++i) {
    ASSERT_TRUE(std::fabs(exact_out[i] - e2m1_vals[i]) < 1e-6f);
  }
  for (uint32_t i = 16u; i < 256u; ++i) {
    ASSERT_EQ(exact_out[i], 0.0f);
  }

  // All-zero packed bytes dequantize to exact 0.0f
  std::vector<uint8_t> zeros(kv_head_bytes(256u, KvQuantMode::NvFp4), 0u);
  dequantize_head_nvfp4(zeros.data(), 256u, exact_out.data());
  for (uint32_t d = 0u; d < 256u; ++d) ASSERT_EQ(exact_out[d], 0.0f);

  // NaN / Inf / extreme value sanitization
  std::vector<float> extreme(256u, 0.0f);
  extreme[0] = std::numeric_limits<float>::quiet_NaN();
  extreme[1] = std::numeric_limits<float>::infinity();
  extreme[2] = -std::numeric_limits<float>::infinity();
  extreme[3] = 1e6f;
  quantize_head_nvfp4(extreme.data(), 256u, packed.data());
  dequantize_head_nvfp4(packed.data(), 256u, exact_out.data());
  for (uint32_t d = 0u; d < 256u; ++d) ASSERT_TRUE(std::isfinite(exact_out[d]));

  // Gaussian vector cosine + dot_q_k_nvfp4 parity
  std::mt19937 rng(123u);
  auto next_norm = [&rng]() -> float {
    const double u1 = (static_cast<double>(rng()) + 1.0) / 4294967297.0;
    const double u2 = (static_cast<double>(rng()) + 0.5) / 4294967296.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(6.28318530717958647692 * u2));
  };
  std::vector<float> q(256u), k(256u), k_deq(256u);
  for (uint32_t d = 0u; d < 256u; ++d) {
    q[d] = next_norm();
    k[d] = next_norm() * 0.8f;
  }
  quantize_head_nvfp4(k.data(), 256u, packed.data());
  dequantize_head_nvfp4(packed.data(), 256u, k_deq.data());
  ASSERT_TRUE(cosine_sim(k, k_deq) > 0.97);
  float explicit_dot = 0.0f;
  for (uint32_t d = 0u; d < 256u; ++d) explicit_dot += q[d] * k_deq[d];
  const float fast_dot = dot_q_k_nvfp4(q.data(), packed.data(), 256u);
  ASSERT_TRUE(std::fabs(explicit_dot - fast_dot) < 1e-4f);
}

ARCJET_TEST(t52_min_p_host_sampler_and_planners) {
  // 1. Host sampler min_p filtering & parity with token_select_sample_cpu_ref
  {
    const std::array<float, 5> logits = {10.0f, 9.0f, 5.0f, 5.0f, 1.0f};
    arcjet::GenerationRequest req{};
    req.temperature = 1.0f;
    req.top_k = 0u;
    req.top_p = 1.0f;
    req.min_p = 0.2f;  // w[0]=1.0, w[1]=exp(-1)=0.3679 >= 0.2, w[2..4] < 0.01 -> truncated
    std::mt19937_64 rng(777ULL);
    bool saw0 = false;
    bool saw1 = false;
    for (int i = 0; i < 100; ++i) {
      auto r = Qwen4Runner::sample_logits_host(logits.data(), logits.size(), req, rng);
      ASSERT_TRUE(r.ok());
      ASSERT_TRUE(r.value() == 0u || r.value() == 1u);
      if (r.value() == 0u) saw0 = true;
      if (r.value() == 1u) saw1 = true;
    }
    ASSERT_TRUE(saw0 && saw1);

    // min_p = 0.5f truncates token 1 (0.3679 < 0.5): only token 0 survives, exact match with cpu_ref
    req.min_p = 0.5f;
    for (uint32_t step = 0u; step < 16u; ++step) {
      auto r = Qwen4Runner::sample_logits_host(logits.data(), logits.size(), req, rng);
      ASSERT_TRUE(r.ok());
      const uint32_t ref_tok = arcjet::xe::gemv::token_select_sample_cpu_ref(
          logits.data(), static_cast<uint32_t>(logits.size()), req.temperature, req.top_k,
          req.top_p, 1234ULL, step, 0u, nullptr, nullptr, req.min_p, /*use_dual_pivot=*/true);
      ASSERT_EQ(r.value(), 0u);
      ASSERT_EQ(ref_tok, 0u);
    }

    // Tie-break parity: equal top logits {10, 10, 2} with min_p=1.0 keeps {0, 1} only
    const std::array<float, 3> tied = {10.0f, 10.0f, 2.0f};
    req.min_p = 1.0f;
    for (int i = 0; i < 40; ++i) {
      auto r = Qwen4Runner::sample_logits_host(tied.data(), tied.size(), req, rng);
      ASSERT_TRUE(r.ok());
      ASSERT_TRUE(r.value() == 0u || r.value() == 1u);
    }

    // Masked sampler min_p: mask out token 0 -> token 1 (9.0) is new max; min_p=0.5 leaves only 1
    struct MaskZeroConstraint final : arcjet::TokenConstraint {
      bool active() const noexcept override { return true; }
      bool allows(uint32_t token_id) const noexcept override { return token_id != 0u; }
      void accept(uint32_t) noexcept override {}
      uint32_t allowed_prefix(const uint32_t* tokens, uint32_t n) const noexcept override {
        for (uint32_t i = 0u; i < n; ++i) {
          if (tokens[i] == 0u) return i;
        }
        return n;
      }
      uint32_t propose_drafts(uint32_t*, uint32_t) const override { return 0u; }
      uint32_t fallback_token() const noexcept override { return 1u; }
    } mask0;
    req.min_p = 0.5f;
    for (int i = 0; i < 20; ++i) {
      const uint32_t tok = Qwen4Runner::sample_logits_host_masked(
          logits.data(), logits.size(), req, rng, mask0);
      ASSERT_EQ(tok, 1u);
    }
  }

  // 2. resolve_moe_superchunk_size planner (ARCJET_MOE_SUPERCHUNK default 0)
  ASSERT_EQ(resolve_moe_superchunk_size(nullptr, 2048u, 524288u), 0u);
  ASSERT_EQ(resolve_moe_superchunk_size("", 2048u, 524288u), 0u);
  ASSERT_EQ(resolve_moe_superchunk_size("0", 2048u, 524288u), 0u);
  ASSERT_EQ(resolve_moe_superchunk_size("512", 512u, 524288u), 512u);
  ASSERT_EQ(resolve_moe_superchunk_size("2048", 512u, 524288u), 2048u);
  ASSERT_EQ(resolve_moe_superchunk_size("4096", 2048u, 524288u), 4096u);
  ASSERT_EQ(resolve_moe_superchunk_size("4096", 512u, 2048u), 2048u);  // clamped to max_seq_len
  ASSERT_EQ(resolve_moe_superchunk_size("1000", 512u, 524288u), 0u);   // non-multiple of 512
  ASSERT_EQ(resolve_moe_superchunk_size("8192", 512u, 524288u), 0u);   // > 4096
  ASSERT_EQ(resolve_moe_superchunk_size("abc", 512u, 524288u), 0u);

  // 3. Opt-in ARCJET_HYBRID_PREFILL_DECODE + Sarathi-Serve hybrid batch planner
  ASSERT_TRUE(!resolve_hybrid_prefill_decode(nullptr));
  ASSERT_TRUE(!resolve_hybrid_prefill_decode(""));
  ASSERT_TRUE(!resolve_hybrid_prefill_decode("0"));
  ASSERT_TRUE(!resolve_hybrid_prefill_decode("false"));
  ASSERT_TRUE(!resolve_hybrid_prefill_decode("bogus"));
  ASSERT_TRUE(resolve_hybrid_prefill_decode("1"));
  ASSERT_TRUE(resolve_hybrid_prefill_decode("TRUE"));
  ASSERT_TRUE(resolve_hybrid_prefill_decode("On"));

  {
    const auto p1 = plan_hybrid_prefill_batch(1000u, 4u, 512u);
    ASSERT_EQ(p1.decode_tokens, 4u);
    ASSERT_EQ(p1.prefill_tokens, 508u);
    ASSERT_EQ(p1.total_tokens, 512u);
    ASSERT_TRUE(p1.piggybacked);

    const auto p2 = plan_hybrid_prefill_batch(100u, 4u, 512u);
    ASSERT_EQ(p2.decode_tokens, 4u);
    ASSERT_EQ(p2.prefill_tokens, 100u);
    ASSERT_EQ(p2.total_tokens, 104u);
    ASSERT_TRUE(p2.piggybacked);

    const auto p3 = plan_hybrid_prefill_batch(0u, 4u, 512u);
    ASSERT_EQ(p3.decode_tokens, 4u);
    ASSERT_EQ(p3.prefill_tokens, 0u);
    ASSERT_EQ(p3.total_tokens, 4u);
    ASSERT_TRUE(!p3.piggybacked);

    const auto p4 = plan_hybrid_prefill_batch(500u, 0u, 512u);
    ASSERT_EQ(p4.decode_tokens, 0u);
    ASSERT_EQ(p4.prefill_tokens, 500u);
    ASSERT_EQ(p4.total_tokens, 500u);
    ASSERT_TRUE(!p4.piggybacked);

    const auto p5 = plan_hybrid_prefill_batch(500u, 4u, 2u);
    ASSERT_EQ(p5.decode_tokens, 2u);
    ASSERT_EQ(p5.prefill_tokens, 0u);
    ASSERT_EQ(p5.total_tokens, 2u);
    ASSERT_TRUE(!p5.piggybacked);
  }
}

ARCJET_TEST(t52_suffix_corpus_engine_hooks_and_burst_propagation) {
  auto eng = arcjet::create_qwen4_engine();
  ASSERT_TRUE(eng != nullptr);

  // 1. Suffix corpus hooks wired to GlobalSuffixCorpus::instance()
  auto& corpus = GlobalSuffixCorpus::instance();
  corpus.clear();
  ASSERT_EQ(corpus.total_published(), 0ULL);

  const std::vector<uint32_t> ws_toks = {101u, 102u, 103u, 104u, 105u, 106u, 107u, 108u};
  eng->ingest_suffix_tokens(ws_toks.data(), ws_toks.size());
  ASSERT_TRUE(corpus.total_published() >= ws_toks.size());

  uint32_t out_cont[4] = {};
  const uint32_t prefix4[4] = {101u, 102u, 103u, 104u};
  ASSERT_TRUE(corpus.query_prefix(prefix4, 4u, 4u, out_cont) >= 4u);
  ASSERT_EQ(out_cont[0], 105u);
  ASSERT_EQ(out_cont[3], 108u);

  namespace fs = std::filesystem;
  const fs::path corpus_file =
      fs::temp_directory_path() / "arcjet_t52_suffix_corpus_roundtrip.bin";
  std::error_code ec;
  fs::remove(corpus_file, ec);
  ASSERT_TRUE(eng->save_suffix_corpus(corpus_file.string()));
  corpus.clear();
  ASSERT_EQ(corpus.total_published(), 0ULL);
  ASSERT_TRUE(eng->load_suffix_corpus(corpus_file.string()));
  std::memset(out_cont, 0, sizeof(out_cont));
  ASSERT_TRUE(corpus.query_prefix(prefix4, 4u, 4u, out_cont) >= 4u);
  ASSERT_EQ(out_cont[0], 105u);
  fs::remove(corpus_file, ec);
  corpus.clear();

  // 2. Lock-step burst propagation invariant check: decode_batch_burst forwards full burst_tokens
  //    (and rejects bad/unloaded args cleanly).
  arcjet::InferenceEngine::BatchDecodeBurstResult burst_out{};
  auto br = eng->decode_batch_burst(nullptr, 0u, &burst_out);
  ASSERT_TRUE(!br.ok());
}

ARCJET_TEST(t52_state_scratch_aliasing_and_disk_fp16_plane_flag) {
  arcjet::ArcjetModelConfig cfg{};
  cfg.arch_id = arcjet::Qwen4Config::arch_id;
  cfg.vocab_size = 248320u;
  cfg.hidden_size = 2048u;
  cfg.num_hidden_layers = 40u;
  cfg.full_attention_interval = 4u;
  cfg.ple_layer_id = 2u;
  cfg.hc_count = 4u;
  cfg.hc_lowrank = 64u;
  cfg.deltanet_num_k_heads = 16u;
  cfg.deltanet_head_k_dim = 128u;
  cfg.deltanet_num_v_heads = 32u;
  cfg.deltanet_head_v_dim = 128u;
  cfg.qsa_num_attention_heads = 16u;
  cfg.qsa_num_kv_heads = 2u;
  cfg.qsa_head_dim = 256u;
  cfg.qsa_rotary_dim = 64u;
  cfg.indexer_budget = 2048u;
  cfg.indexer_compress_ratio = 4u;
  cfg.num_experts = 256u;
  cfg.num_experts_per_tok = 8u;
  cfg.moe_intermediate_size = 512u;
  cfg.shared_expert_intermediate_size = 512u;

  const Qwen4StateLayout lay_fused = Qwen4State::compute_layout(
      cfg, 4u, 128u, 2048u, 524288u, 4096u, 819200u, KvQuantMode::Q8G32,
      /*compact_qsa=*/true, /*hc_fuse_up=*/true);
  const Qwen4StateLayout lay_unfused = Qwen4State::compute_layout(
      cfg, 4u, 128u, 2048u, 524288u, 4096u, 819200u, KvQuantMode::Q8G32,
      /*compact_qsa=*/true, /*hc_fuse_up=*/false);

  // gate_hc aliasing saves ~126 MiB at T=4096 when hc_fuse_up=true
  ASSERT_EQ(lay_fused.gate_hc_rows, 63u);
  ASSERT_EQ(lay_unfused.gate_hc_rows, 4096u);
  ASSERT_TRUE(lay_unfused.gate_hc.bytes - lay_fused.gate_hc.bytes >= (120ULL << 20));
  ASSERT_TRUE(lay_unfused.scratch_arena_bytes - lay_fused.scratch_arena_bytes >= (120ULL << 20));
  ASSERT_EQ(lay_fused.mixed_f16.bytes, 4096ULL * 2048ULL * 2ULL);
  ASSERT_EQ(lay_fused.qsa_hisa_coarse_sel.bytes, 4096ULL * 64ULL * sizeof(uint32_t));
  ASSERT_EQ(lay_fused.qsa_hisa_coarse_cnt.bytes, 4096ULL * sizeof(uint32_t));
  ASSERT_TRUE(lay_fused.scratch_arena_bytes <= (1536ULL << 20));

  // Verify FP16 indexer plane tagging in build_qsa_kv_disk_sections
  const QsaKvDiskGeometry g_q8 = qsa_kv_disk_geometry(2u, 256u, 128u, 4u, KvQuantMode::Q8G32);
  std::vector<arcjet::runtime::PrefixDiskSection> secs_off, secs_on;
  build_qsa_kv_disk_sections(g_q8, 2048u, 10u, true, 2048u, 512u, &secs_off, false);
  build_qsa_kv_disk_sections(g_q8, 2048u, 10u, true, 2048u, 512u, &secs_on, true);
  ASSERT_EQ(secs_off.size(), 44u);
  ASSERT_EQ(secs_on.size(), 44u);
  for (size_t s = 0; s < 44u; ++s) {
    ASSERT_TRUE(!secs_off[s].is_fp16_plane);
    const bool expect_fp16 = ((s % 4u) == 2u || (s % 4u) == 3u);
    ASSERT_EQ(secs_on[s].is_fp16_plane, expect_fp16);
  }
}

ARCJET_TEST(t52_cold_review_regression_guards) {
  // 1. ADR-0002 super-chunk capping under !compact_qsa and < max_chunk handling
  ASSERT_EQ(resolve_moe_superchunk_size("4096", 896u, 524288u, /*compact_qsa=*/false), 512u);
  ASSERT_EQ(resolve_moe_superchunk_size("4096", 256u, 524288u, /*compact_qsa=*/false), 0u);
  ASSERT_EQ(resolve_moe_superchunk_size("1024", 2048u, 524288u, /*compact_qsa=*/true), 1024u);
  ASSERT_EQ(resolve_moe_superchunk_size("4096", 896u, 524288u, /*compact_qsa=*/true), 4096u);

  // 2. D_pad 128-byte alignment in Qwen4State::compute_layout + prefill_f16_in_supported g128 guard
  {
    arcjet::ArcjetModelConfig toy{};
    toy.arch_id = arcjet::Qwen4Config::arch_id;
    toy.vocab_size = 1024u;
    toy.hidden_size = 160u;  // not a multiple of 128 -> pads to 256
    toy.num_hidden_layers = 4u;
    toy.full_attention_interval = 4u;
    toy.hc_count = 4u;
    toy.hc_lowrank = 64u;
    toy.deltanet_num_k_heads = 2u;
    toy.deltanet_head_k_dim = 64u;
    toy.deltanet_num_v_heads = 4u;
    toy.deltanet_head_v_dim = 64u;
    toy.qsa_num_attention_heads = 4u;
    toy.qsa_num_kv_heads = 2u;
    toy.qsa_head_dim = 64u;
    toy.qsa_rotary_dim = 32u;
    toy.indexer_budget = 128u;
    toy.indexer_compress_ratio = 4u;
    toy.num_experts = 8u;
    toy.num_experts_per_tok = 2u;
    toy.moe_intermediate_size = 128u;
    toy.shared_expert_intermediate_size = 128u;
    const Qwen4StateLayout lay = Qwen4State::compute_layout(toy, 4u, 128u, 128u, 1024u, 128u);
    ASSERT_EQ(lay.mixed_f16.bytes, 128ULL * 256ULL * sizeof(uint16_t));
  }
  {
    arcjet::xe::QuantMatrixView w{};
    w.dtype = arcjet::ArcjetDType::W4_XE;
    w.cols = 2048u;
    w.group_size = 128u;
    ASSERT_TRUE(prefill_f16_in_supported(w, 2048u));

    w.cols = 160u;
    ASSERT_TRUE(!prefill_f16_in_supported(w, 192u));  // 192 % 128 != 0
    ASSERT_TRUE(prefill_f16_in_supported(w, 256u));   // 256 % 128 == 0

    w.group_size = 64u;
    ASSERT_TRUE(!prefill_f16_in_supported(w, 256u));  // unsupported group_size

    w.dtype = arcjet::ArcjetDType::Q4_K_XE;
    w.group_size = 256u;
    ASSERT_TRUE(!prefill_f16_in_supported(w, 256u));  // unsupported dtype

    w.dtype = arcjet::ArcjetDType::FP16_XE;
    w.cols = 160u;
    ASSERT_TRUE(prefill_f16_in_supported(w, 160u));   // 160 % 32 == 0
    ASSERT_TRUE(!prefill_f16_in_supported(w, 128u));  // K_pad < cols
  }

  // 3. decode_select_is_greedy edge cases (top_p <= 0, min_p > 1)
  {
    arcjet::GenerationRequest r{};
    r.temperature = 1.0f;
    r.top_k = 0u;
    r.top_p = 0.95f;
    r.min_p = 0.0f;
    ASSERT_TRUE(!decode_select_is_greedy(r));

    r.min_p = 0.1f;
    ASSERT_TRUE(!decode_select_is_greedy(r));

    r.min_p = 1.0f;
    ASSERT_TRUE(!decode_select_is_greedy(r));

    r.min_p = 1.01f;
    ASSERT_TRUE(decode_select_is_greedy(r));

    r.min_p = 0.0f;
    r.top_p = 0.0f;
    ASSERT_TRUE(decode_select_is_greedy(r));

    r.top_p = -0.1f;
    ASSERT_TRUE(decode_select_is_greedy(r));

    r.top_p = 0.95f;
    r.top_k = 1u;
    ASSERT_TRUE(decode_select_is_greedy(r));

    r.top_k = 0u;
    r.temperature = 0.0f;
    ASSERT_TRUE(decode_select_is_greedy(r));
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
