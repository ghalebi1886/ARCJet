#include "test_harness.h"

#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <vector>

#include "io_uring_reader.h"
#include "kv_codec.h"
#include "prefix_disk_cache.h"
#include "runner.h"

using arcjet::models::qwen4::bf16_to_fp32;
using arcjet::models::qwen4::CheckpointBf16Span;
using arcjet::models::qwen4::CheckpointDType;
using arcjet::models::qwen4::fp32_to_bf16_rne;
using arcjet::models::qwen4::parse_checkpoint_dtype_env;
using arcjet::models::qwen4::parse_prefix_checkpoints_env;
using arcjet::models::qwen4::PrefixCheckpoint;
using arcjet::models::qwen4::PrefixCheckpointCache;

namespace {

std::vector<uint32_t> make_seq(uint32_t len, uint32_t salt = 100u) {
  std::vector<uint32_t> v(len);
  for (uint32_t i = 0; i < len; ++i) {
    v[i] = salt + i;
  }
  return v;
}

PrefixCheckpoint make_cp(const std::vector<uint32_t>& seq, uint32_t pos, bool pinned,
                         size_t arena_bytes, uint8_t tag) {
  PrefixCheckpoint cp{};
  cp.pos = pos;
  cp.pinned = pinned;
  cp.tokens.assign(seq.begin(), seq.begin() + static_cast<ptrdiff_t>(pos));
  cp.recurrent_arena_host.assign(arena_bytes, tag);
  cp.dn_conv_pos = {pos % 3u, (pos + 1u) % 3u};
  cp.engram_conv_pos = pos % 9u;
  return cp;
}

bool has_pos(const PrefixCheckpointCache& cache, uint32_t pos) {
  for (const auto& e : cache.entries()) {
    if (e.pos == pos) return true;
  }
  return false;
}

}  // namespace

ARCJET_TEST(prefix_cache_lru_eviction_protects_pinned_and_recency) {
  PrefixCheckpointCache cache(8u);
  const auto seq = make_seq(1000u);
  constexpr size_t kArena = 1024u;

  // Fill to capacity (8): pos=50 pinned (system prompt), pos=100..700 unpinned.
  cache.save(make_cp(seq, 50u, /*pinned=*/true, kArena, 1u));
  for (uint32_t p = 100u; p <= 700u; p += 100u) {
    cache.save(make_cp(seq, p, /*pinned=*/false, kArena, static_cast<uint8_t>(p / 100u)));
  }
  ASSERT_EQ(cache.size(), size_t(8));
  ASSERT_EQ(cache.total_host_bytes(), uint64_t(8u * kArena));

  // Hit pos=100 via find_best (lcp=150): refreshes pos=100's LRU recency so pos=200 is now LRU!
  const PrefixCheckpoint* hit = cache.find_best(seq, 150u);
  ASSERT_TRUE(hit != nullptr);
  ASSERT_EQ(hit->pos, 100u);

  // Save pos=800 -> MUST evict pos=200 (least-recently-used), NOT pos=50 (pinned) and NOT pos=100 (recently hit)!
  cache.save(make_cp(seq, 800u, /*pinned=*/false, kArena, 8u));
  ASSERT_EQ(cache.size(), size_t(8));
  ASSERT_TRUE(has_pos(cache, 50u));
  ASSERT_TRUE(has_pos(cache, 100u));
  ASSERT_TRUE(!has_pos(cache, 200u));
  ASSERT_TRUE(has_pos(cache, 800u));

  // Deduplicating pos=300 refreshes its recency, so saving pos=900 must evict pos=400!
  cache.save(make_cp(seq, 300u, /*pinned=*/false, kArena, 3u));
  ASSERT_EQ(cache.size(), size_t(8));
  cache.save(make_cp(seq, 900u, /*pinned=*/false, kArena, 9u));
  ASSERT_EQ(cache.size(), size_t(8));
  ASSERT_TRUE(has_pos(cache, 50u));
  ASSERT_TRUE(has_pos(cache, 300u));
  ASSERT_TRUE(!has_pos(cache, 400u));
  ASSERT_TRUE(has_pos(cache, 900u));
}

ARCJET_TEST(prefix_cache_mid_edit_rewind_and_invalidation) {
  PrefixCheckpointCache cache(8u);
  const auto base = make_seq(900u);
  constexpr size_t kArena = 512u;

  cache.save(make_cp(base, 50u, /*pinned=*/true, kArena, 10u));
  cache.save(make_cp(base, 200u, /*pinned=*/false, kArena, 20u));
  cache.save(make_cp(base, 400u, /*pinned=*/false, kArena, 30u));
  cache.save(make_cp(base, 600u, /*pinned=*/false, kArena, 40u));
  cache.save(make_cp(base, 800u, /*pinned=*/false, kArena, 50u));

  // Mid-conversation edit at token 450 -> matches up to lcp=450 -> restores pos=400.
  auto edited = base;
  edited[450] ^= 0x5555u;
  const PrefixCheckpoint* best = cache.find_best(edited, 450u);
  ASSERT_TRUE(best != nullptr);
  ASSERT_EQ(best->pos, 400u);
  ASSERT_EQ(best->recurrent_arena_host[0], uint8_t(30u));
  ASSERT_EQ(best->engram_conv_pos, 400u % 9u);

  // Invalidate entries > 400 because QSA KV slots >= 400 are overwritten by the new suffix.
  cache.invalidate_after(400u);
  ASSERT_EQ(cache.size(), size_t(3));
  ASSERT_TRUE(has_pos(cache, 50u));
  ASSERT_TRUE(has_pos(cache, 200u));
  ASSERT_TRUE(has_pos(cache, 400u));
  ASSERT_TRUE(!has_pos(cache, 600u));
  ASSERT_TRUE(!has_pos(cache, 800u));

  // Token mismatch inside [0..400) must be rejected even if caller passes lcp=400.
  auto tampered = base;
  tampered[250] ^= 0x1234u;
  const PrefixCheckpoint* safe = cache.find_best(tampered, 400u);
  ASSERT_TRUE(safe != nullptr);
  ASSERT_EQ(safe->pos, 200u);
}

ARCJET_TEST(prefix_cache_40_turn_session_bounded_host_ram) {
  PrefixCheckpointCache cache(PrefixCheckpointCache::kDefaultMaxEntries);
  constexpr size_t kArenaBytes = 16384u;
  constexpr uint32_t kSysLen = 48u;
  constexpr uint32_t kTurnStep = 120u;

  std::vector<uint32_t> history = make_seq(kSysLen, 1000u);
  cache.save(make_cp(history, kSysLen, /*pinned=*/true, kArenaBytes, 0xAAu));

  uint64_t peak_host_bytes = 0;
  for (uint32_t turn = 1u; turn <= 40u; ++turn) {
    // Append new turn tokens (assistant + user)
    const uint32_t prev_end = static_cast<uint32_t>(history.size());
    for (uint32_t k = 0; k < kTurnStep; ++k) {
      history.push_back(10000u + turn * 1000u + k);
    }

    // Lookup best prefix match (should hit prev_end on normal consecutive turns)
    const PrefixCheckpoint* best = cache.find_best(history, prev_end);
    ASSERT_TRUE(best != nullptr);
    ASSERT_EQ(best->pos, prev_end);

    // Save mid-turn boundary + prompt end
    const uint32_t mid_pos = prev_end + 40u;
    const uint32_t end_pos = static_cast<uint32_t>(history.size());
    cache.save(make_cp(history, mid_pos, /*pinned=*/false, kArenaBytes, static_cast<uint8_t>(turn)));
    cache.save(make_cp(history, end_pos, /*pinned=*/false, kArenaBytes, static_cast<uint8_t>(turn + 100u)));

    // Strictly bounded size & host RAM on every single turn!
    ASSERT_TRUE(cache.size() <= PrefixCheckpointCache::kDefaultMaxEntries);
    const uint64_t cur_bytes = cache.total_host_bytes();
    if (cur_bytes > peak_host_bytes) peak_host_bytes = cur_bytes;
    ASSERT_TRUE(cur_bytes <= PrefixCheckpointCache::kDefaultMaxEntries * kArenaBytes);

    // Pinned system prompt boundary MUST survive all 40 turns!
    ASSERT_TRUE(has_pos(cache, kSysLen));

    // Exercise mid-session edits at turn 15 and turn 30
    if (turn == 15u || turn == 30u) {
      const uint32_t edit_lcp = prev_end - kTurnStep;  // 1 turn back
      auto edited = history;
      edited.resize(edit_lcp + 30u);
      for (uint32_t k = 0; k < 30u; ++k) edited[edit_lcp + k] = 99000u + k;
      const PrefixCheckpoint* rew = cache.find_best(edited, edit_lcp);
      ASSERT_TRUE(rew != nullptr);
      ASSERT_EQ(rew->pos, edit_lcp);
    }
  }

  ASSERT_EQ(peak_host_bytes, uint64_t(PrefixCheckpointCache::kDefaultMaxEntries * kArenaBytes));
  // Verify system prompt is still intact and matches after 40 turns
  const PrefixCheckpoint* sys_hit = cache.find_best(history, kSysLen);
  ASSERT_TRUE(sys_hit != nullptr);
  ASSERT_EQ(sys_hit->pos, kSysLen);
  ASSERT_EQ(sys_hit->recurrent_arena_host[0], uint8_t(0xAAu));
}

ARCJET_TEST(prefix_cache_align_mod_64_selection) {
  PrefixCheckpointCache cache(8u);
  const auto seq = make_seq(512u);
  cache.save(make_cp(seq, 64u, /*pinned=*/true, 256u, 1u));
  cache.save(make_cp(seq, 192u, /*pinned=*/false, 256u, 2u));
  cache.save(make_cp(seq, 224u, /*pinned=*/false, 256u, 3u));

  // Unaligned query (align_mod=1) hits 224; 64-token aligned query (align_mod=64) hits 192.
  const PrefixCheckpoint* unaligned = cache.find_best(seq, 250u, 1u);
  ASSERT_TRUE(unaligned != nullptr);
  ASSERT_EQ(unaligned->pos, 224u);

  const PrefixCheckpoint* aligned = cache.find_best(seq, 250u, 64u);
  ASSERT_TRUE(aligned != nullptr);
  ASSERT_EQ(aligned->pos, 192u);
}

ARCJET_TEST(prefix_cache_retain_matching_prefix_drops_entries_invalid_after_ssd_restore) {
  PrefixCheckpointCache cache(8u);
  const auto old_conv = make_seq(2000u, 100u);
  // New conversation shares the first 300 tokens with the old one.
  auto new_conv = old_conv;
  for (uint32_t i = 300u; i < new_conv.size(); ++i) new_conv[i] = 900000u + i;
  cache.save(make_cp(old_conv, 64u, /*pinned=*/true, 16u, 1u));
  cache.save(make_cp(old_conv, 256u, false, 16u, 2u));
  cache.save(make_cp(old_conv, 512u, false, 16u, 3u));   // diverges from new_conv
  cache.save(make_cp(new_conv, 1024u, false, 16u, 4u));  // matches but beyond restore pos
  // SSD restore wrote KV rows [0, 768) from new_conv's history.
  cache.retain_matching_prefix(new_conv, 768u, arcjet::vision::SpanQuery{});
  ASSERT_EQ(cache.size(), size_t(2));
  ASSERT_TRUE(has_pos(cache, 64u));
  ASSERT_TRUE(has_pos(cache, 256u));
  ASSERT_TRUE(!has_pos(cache, 512u));
  ASSERT_TRUE(!has_pos(cache, 1024u));
}

ARCJET_TEST(prefix_checkpoint_bf16_rne_accuracy_specials_and_fp32_conv_preservation) {
  // 1. Environment parsing contract: default BF16, explicit FP32/BF16, warning fallback on invalid.
  bool valid = false;
  ASSERT_TRUE(parse_checkpoint_dtype_env(nullptr, &valid) == CheckpointDType::Bf16 && valid);
  ASSERT_TRUE(parse_checkpoint_dtype_env("", &valid) == CheckpointDType::Bf16 && valid);
  ASSERT_TRUE(parse_checkpoint_dtype_env("bf16", &valid) == CheckpointDType::Bf16 && valid);
  ASSERT_TRUE(parse_checkpoint_dtype_env("BF16", &valid) == CheckpointDType::Bf16 && valid);
  ASSERT_TRUE(parse_checkpoint_dtype_env("fp32", &valid) == CheckpointDType::Fp32 && valid);
  ASSERT_TRUE(parse_checkpoint_dtype_env("FP32", &valid) == CheckpointDType::Fp32 && valid);
  ASSERT_TRUE(parse_checkpoint_dtype_env("bogus", &valid) == CheckpointDType::Bf16 && !valid);

  // 2. IEEE-754 round-to-nearest-even known bit vectors, +-0, subnormals, +-Inf, and tricky NaNs.
  ASSERT_EQ(fp32_to_bf16_rne(std::bit_cast<float>(0x00000000u)), uint16_t(0x0000u));
  ASSERT_EQ(std::bit_cast<uint32_t>(bf16_to_fp32(0x0000u)), 0x00000000u);
  ASSERT_EQ(fp32_to_bf16_rne(std::bit_cast<float>(0x80000000u)), uint16_t(0x8000u));
  ASSERT_EQ(std::bit_cast<uint32_t>(bf16_to_fp32(0x8000u)), 0x80000000u);

  // Exact ties-to-even (positive and negative) + 1 ULP past tie.
  ASSERT_EQ(fp32_to_bf16_rne(std::bit_cast<float>(0x3F808000u)), uint16_t(0x3F80u));
  ASSERT_EQ(fp32_to_bf16_rne(std::bit_cast<float>(0x3F808001u)), uint16_t(0x3F81u));
  ASSERT_EQ(fp32_to_bf16_rne(std::bit_cast<float>(0x3F818000u)), uint16_t(0x3F82u));
  ASSERT_EQ(fp32_to_bf16_rne(std::bit_cast<float>(0xBF808000u)), uint16_t(0xBF80u));
  ASSERT_EQ(fp32_to_bf16_rne(std::bit_cast<float>(0xBF818000u)), uint16_t(0xBF82u));

  // Subnormals (BF16 shares FP32's 8-bit exponent bias).
  ASSERT_EQ(fp32_to_bf16_rne(std::bit_cast<float>(0x00408000u)), uint16_t(0x0040u));
  ASSERT_EQ(fp32_to_bf16_rne(std::bit_cast<float>(0x00418000u)), uint16_t(0x0042u));
  ASSERT_EQ(fp32_to_bf16_rne(std::bit_cast<float>(0x80000001u)), uint16_t(0x8000u));

  // +-Inf and overflow-to-Inf on FLT_MAX.
  ASSERT_EQ(fp32_to_bf16_rne(std::numeric_limits<float>::infinity()), uint16_t(0x7F80u));
  ASSERT_EQ(fp32_to_bf16_rne(-std::numeric_limits<float>::infinity()), uint16_t(0xFF80u));
  ASSERT_EQ(fp32_to_bf16_rne(std::bit_cast<float>(0x7F7FFFFFu)), uint16_t(0x7F80u));
  ASSERT_EQ(fp32_to_bf16_rne(std::bit_cast<float>(0xFF7FFFFFu)), uint16_t(0xFF80u));

  // NaN payloads in low 16 bits or all-ones payload must NEVER collapse to Inf or overflow to -0.
  for (uint32_t nan_bits : {0x7F800001u, 0xFF800001u, 0x7FC00000u, 0x7FFFFFFFu, 0xFFFFFFFFu}) {
    const uint16_t b = fp32_to_bf16_rne(std::bit_cast<float>(nan_bits));
    const float back = bf16_to_fp32(b);
    ASSERT_TRUE(std::isnan(back));
    ASSERT_EQ((std::bit_cast<uint32_t>(back) >> 31), (nan_bits >> 31));
  }

  // 3. Prefix-split checkpoint: BF16 ssm_state + exact bit-identical trailing FP32 conv1d taps.
  constexpr size_t kSsmFloats = 15360u;   // 60 KiB FP32 -> 30 KiB BF16
  constexpr size_t kTapFloats = 1024u;    // 4 KiB exact FP32
  constexpr size_t kTotalFloats = kSsmFloats + kTapFloats;
  std::vector<float> src_f32(kTotalFloats);
  for (size_t i = 0; i < kSsmFloats; ++i) {
    const float mag = 0.001f + static_cast<float>(i % 509u) * 0.13751f +
                      static_cast<float>(i) * 1.0e-5f;
    src_f32[i] = (i & 1u) ? -mag : mag;
  }
  src_f32[0] = 0.0f;
  src_f32[1] = -0.0f;
  for (size_t i = 0; i < kTapFloats; ++i) {
    // Low-mantissa values that would change if quantized to BF16.
    const uint32_t exact_bits = 0x3F800001u + static_cast<uint32_t>(i * 17u);
    src_f32[kSsmFloats + i] = std::bit_cast<float>(exact_bits);
  }

  const size_t total_bytes = kTotalFloats * sizeof(float);
  const size_t ssm_bytes = kSsmFloats * sizeof(float);
  const auto seq = make_seq(128u);

  PrefixCheckpoint cp{};
  cp.pos = 64u;
  cp.tokens.assign(seq.begin(), seq.begin() + 64);
  cp.encode_fp32(reinterpret_cast<const uint8_t*>(src_f32.data()), total_bytes,
                 CheckpointDType::Bf16, ssm_bytes);
  ASSERT_EQ(cp.recurrent_arena_host.size(), ssm_bytes / 2u + (total_bytes - ssm_bytes));
  ASSERT_EQ(cp.materialized_fp32_bytes(), total_bytes);

  const std::vector<uint8_t> mat = cp.materialize_fp32();
  ASSERT_EQ(mat.size(), total_bytes);
  const auto* got_f32 = reinterpret_cast<const float*>(mat.data());

  ASSERT_EQ(std::bit_cast<uint32_t>(got_f32[0]), 0x00000000u);
  ASSERT_EQ(std::bit_cast<uint32_t>(got_f32[1]), 0x80000000u);
  float max_rel_err = 0.0f;
  for (size_t i = 2; i < kSsmFloats; ++i) {
    const float rel = std::fabs(got_f32[i] - src_f32[i]) / std::fabs(src_f32[i]);
    if (rel > max_rel_err) max_rel_err = rel;
  }
  ASSERT_TRUE(max_rel_err <= (1.0f / 128.0f));  // <= 2^-7 (RNE theoretical bound is 2^-8)
  // Trailing conv1d/Engram taps must be 100% bit-for-bit identical!
  ASSERT_EQ(std::memcmp(mat.data() + ssm_bytes,
                        reinterpret_cast<const uint8_t*>(src_f32.data()) + ssm_bytes,
                        total_bytes - ssm_bytes),
            0);

  // 4. Interleaved 30-layer spans (matching Qwen4State's [ssm_l, conv_l] * 30 + engram_conv) +
  // full-buffer mode (`ssm_bytes == 0`) + cache `total_host_bytes()` ~50% reduction.
  PrefixCheckpoint cp_full{};
  cp_full.pos = 64u;
  cp_full.tokens = cp.tokens;
  cp_full.encode_fp32(reinterpret_cast<const uint8_t*>(src_f32.data()), total_bytes,
                      CheckpointDType::Bf16, /*ssm_prefix_bytes=*/0u);
  ASSERT_EQ(cp_full.recurrent_arena_host.size(), total_bytes / 2u);
  ASSERT_EQ(cp_full.materialized_fp32_bytes(), total_bytes);

  std::vector<CheckpointBf16Span> spans;
  constexpr size_t kLayers = 30u;
  constexpr size_t kLayerSsmB = 256u;
  constexpr size_t kLayerConvB = 32u;
  constexpr size_t kEngramB = 64u;
  const size_t arena_b = kLayers * (kLayerSsmB + kLayerConvB) + kEngramB;
  std::vector<uint8_t> interleaved(arena_b);
  for (size_t l = 0; l < kLayers; ++l) {
    const size_t ssm_off = l * (kLayerSsmB + kLayerConvB);
    const size_t conv_off = ssm_off + kLayerSsmB;
    spans.push_back(CheckpointBf16Span{ssm_off, kLayerSsmB});
    for (size_t j = 0; j < kLayerSsmB / 4u; ++j) {
      const float val = 1.25f + static_cast<float>(l * 31u + j) * 0.013f;
      std::memcpy(interleaved.data() + ssm_off + j * 4u, &val, 4u);
    }
    for (size_t j = 0; j < kLayerConvB / 4u; ++j) {
      const uint32_t exact = 0x3F900003u + static_cast<uint32_t>(l * 97u + j);
      std::memcpy(interleaved.data() + conv_off + j * 4u, &exact, 4u);
    }
  }
  for (size_t j = 0; j < kEngramB / 4u; ++j) {
    const uint32_t exact = 0x3FA00007u + static_cast<uint32_t>(j * 13u);
    std::memcpy(interleaved.data() + kLayers * (kLayerSsmB + kLayerConvB) + j * 4u, &exact, 4u);
  }
  PrefixCheckpoint cp_inter{};
  cp_inter.pos = 128u;
  cp_inter.tokens.assign(seq.begin(), seq.begin() + 128);
  cp_inter.encode_fp32_spans(interleaved.data(), arena_b, CheckpointDType::Bf16, spans);
  ASSERT_EQ(cp_inter.recurrent_arena_host.size(),
            kLayers * (kLayerSsmB / 2u + kLayerConvB) + kEngramB);
  ASSERT_EQ(cp_inter.materialized_fp32_bytes(), arena_b);
  const std::vector<uint8_t> mat_inter = cp_inter.materialize_fp32();
  ASSERT_EQ(mat_inter.size(), arena_b);
  for (size_t l = 0; l < kLayers; ++l) {
    const size_t conv_off = l * (kLayerSsmB + kLayerConvB) + kLayerSsmB;
    ASSERT_EQ(std::memcmp(mat_inter.data() + conv_off, interleaved.data() + conv_off, kLayerConvB),
              0);
  }
  ASSERT_EQ(std::memcmp(mat_inter.data() + kLayers * (kLayerSsmB + kLayerConvB),
                        interleaved.data() + kLayers * (kLayerSsmB + kLayerConvB), kEngramB),
            0);

  PrefixCheckpointCache cache(4u);
  cache.save(cp);
  ASSERT_EQ(cache.total_host_bytes(), uint64_t(cp.recurrent_arena_host.size()));
  ASSERT_TRUE(cache.total_host_bytes() < uint64_t(total_bytes * 60u / 100u));

  // 5. Overflow-safe span bounds guard (CODING_STANDARDS.md §5.3): corrupted span offsets reject cleanly.
  PrefixCheckpoint corrupt = cp;
  corrupt.bf16_spans = {CheckpointBf16Span{std::numeric_limits<size_t>::max() - 3u, 8u}};
  std::vector<uint8_t> dst_guard(total_bytes, 0u);
  ASSERT_TRUE(!corrupt.materialize_fp32(dst_guard.data(), dst_guard.size()));
  ASSERT_TRUE(corrupt.materialize_fp32().empty());
}

ARCJET_TEST(prefix_cache_48_default_and_lineage_t_t_minus_1_protection_under_4_agent_churn) {
  ASSERT_EQ(PrefixCheckpointCache::kDefaultMaxEntries, size_t(48));

  bool valid = false;
  ASSERT_TRUE(parse_prefix_checkpoints_env(nullptr, &valid) == size_t(48) && valid);
  ASSERT_TRUE(parse_prefix_checkpoints_env("", &valid) == size_t(48) && valid);
  ASSERT_TRUE(parse_prefix_checkpoints_env("32", &valid) == size_t(32) && valid);
  ASSERT_TRUE(parse_prefix_checkpoints_env("0", &valid) == size_t(48) && !valid);
  ASSERT_TRUE(parse_prefix_checkpoints_env("abc", &valid) == size_t(48) && !valid);

  PrefixCheckpointCache cache;  // default capacity = 48
  ASSERT_EQ(cache.capacity(), size_t(48));

  constexpr size_t kArena = 256u;
  constexpr uint32_t kRootLen = 4096u;
  const std::vector<uint32_t> shared_root = make_seq(kRootLen, 10u);
  cache.save(make_cp(shared_root, kRootLen, /*pinned=*/true, kArena, 0x01u));

  // Four concurrent sub-agents A, B, C, D sharing the 4096-token system+tools root.
  struct AgentState {
    std::vector<uint32_t> clean_hist;  // history with <think> stripped
    std::vector<uint32_t> full_hist;   // latest history including <think>
    uint32_t t_minus_1_pos = 0;        // prompt-end boundary before <think>
    uint32_t t_pos = 0;                // decode-end boundary including <think>
  };
  AgentState agents[4];
  for (uint32_t a = 0; a < 4u; ++a) {
    agents[a].clean_hist = shared_root;
  }

  auto advance_turn = [&](uint32_t a, uint32_t turn, uint32_t user_paste_tokens) {
    auto& st = agents[a];
    // Client strips previous turn's <think>, keeping clean_hist + visible reply, then appends user paste.
    if (turn > 1u) {
      for (uint32_t k = 0; k < 128u; ++k) {
        st.clean_hist.push_back(500000u + a * 100000u + turn * 1000u + k);
      }
    }
    const uint32_t start_pos = static_cast<uint32_t>(st.clean_hist.size());
    for (uint32_t k = 0; k < user_paste_tokens; ++k) {
      st.clean_hist.push_back(900000u + a * 200000u + turn * 50000u + k);
    }
    const uint32_t prompt_end = static_cast<uint32_t>(st.clean_hist.size());  // 64-aligned

    // Save 8K interior grid milestones inside this long user paste.
    for (uint32_t m = ((start_pos / 8192u) + 1u) * 8192u; m + 512u <= prompt_end; m += 8192u) {
      PrefixCheckpoint icp = make_cp(st.clean_hist, m, /*pinned=*/false, kArena,
                                     static_cast<uint8_t>(0x20u + a));
      icp.interior = true;
      cache.save(std::move(icp));
    }
    // Save prompt-end turn checkpoint (becomes t-1 once decode-end with <think> is saved).
    cache.save(make_cp(st.clean_hist, prompt_end, /*pinned=*/false, kArena,
                       static_cast<uint8_t>(0x40u + a)));

    // Model generates <think>...</think> + visible answer (512 tokens, 64-aligned) -> t.
    st.full_hist = st.clean_hist;
    for (uint32_t k = 0; k < 512u; ++k) {
      st.full_hist.push_back(1800000u + a * 100000u + turn * 1000u + k);
    }
    const uint32_t decode_end = static_cast<uint32_t>(st.full_hist.size());
    cache.save(make_cp(st.full_hist, decode_end, /*pinned=*/false, kArena,
                       static_cast<uint8_t>(0x80u + a)));

    st.t_minus_1_pos = prompt_end;
    st.t_pos = decode_end;
  };

  // All 4 agents run Turn 1 & Turn 2 (with 40,960-token pastes = ~5 interior 8K milestones each).
  for (uint32_t turn = 1u; turn <= 2u; ++turn) {
    for (uint32_t a = 0; a < 4u; ++a) {
      advance_turn(a, turn, 40960u);
    }
  }

  // Now Agent 0 goes idle while Agents 1, 2, 3 churn 4 more turns of 49,152-token pastes +
  // <think>-stripped branches (> 90 new checkpoints saved, ~2x the 48-entry cache capacity!).
  for (uint32_t turn = 3u; turn <= 6u; ++turn) {
    for (uint32_t a = 1u; a < 4u; ++a) {
      advance_turn(a, turn, 49152u);
    }
  }

  ASSERT_EQ(cache.size(), size_t(48));
  // Pinned root must still exist.
  ASSERT_TRUE(cache.peek_best_pos(shared_root, kRootLen, 64u) == kRootLen);

  // Every single one of the 4 branches (including long-idle Agent 0!) MUST still have BOTH its
  // t (full decode with <think>) AND its t-1 (prompt-end before <think> for thinking_stripped!).
  for (uint32_t a = 0; a < 4u; ++a) {
    const auto& st = agents[a];
    // Unstripped follow-up hits exact t_pos.
    auto unstripped_next = st.full_hist;
    unstripped_next.insert(unstripped_next.end(), 128u, 777u);
    const PrefixCheckpoint* hit_t = cache.find_best(unstripped_next, st.t_pos, 64u);
    ASSERT_TRUE(hit_t != nullptr);
    ASSERT_EQ(hit_t->pos, st.t_pos);

    // thinking_stripped follow-up diverges right at t_minus_1_pos and MUST hit exact t_minus_1_pos!
    auto stripped_next = st.clean_hist;
    for (uint32_t k = 0; k < 256u; ++k) stripped_next.push_back(4242000u + a * 1000u + k);
    const PrefixCheckpoint* hit_tm1 = cache.find_best(stripped_next, st.t_minus_1_pos + 64u, 64u);
    ASSERT_TRUE(hit_tm1 != nullptr);
    ASSERT_EQ(hit_tm1->pos, st.t_minus_1_pos);
  }

  // Also verify pure prefix-tree lineage t/t-1 protection even when `interior` is left false:
  // 4 branches each holding 10 checkpoints (8 interior + t-1 + t), then Branches 1..3 churn 60 more.
  {
    PrefixCheckpointCache untagged(48u);
    untagged.save(make_cp(shared_root, kRootLen, /*pinned=*/true, kArena, 0x01u));
    std::vector<uint32_t> br[4];
    uint32_t tm1[4] = {};
    uint32_t t_tip[4] = {};
    for (uint32_t a = 0; a < 4u; ++a) {
      br[a] = shared_root;
      for (uint32_t k = 0; k < 81920u; ++k) br[a].push_back(7700000u + a * 200000u + k);
      for (uint32_t p = 12288u; p <= 69632u; p += 8192u) {
        untagged.save(make_cp(br[a], p, /*pinned=*/false, kArena, 0x11u));
      }
      tm1[a] = 77824u;
      t_tip[a] = 81920u;
      untagged.save(make_cp(br[a], tm1[a], /*pinned=*/false, kArena, 0x22u));
      untagged.save(make_cp(br[a], t_tip[a], /*pinned=*/false, kArena, 0x33u));
    }
    // Branches 1..3 now churn 60 additional checkpoints while Branch 0 stays untouched.
    for (uint32_t step = 1u; step <= 20u; ++step) {
      for (uint32_t a = 1u; a < 4u; ++a) {
        for (uint32_t k = 0; k < 4096u; ++k) br[a].push_back(9900000u + a * 200000u + step * 5000u + k);
        tm1[a] = t_tip[a];
        t_tip[a] = static_cast<uint32_t>(br[a].size());
        untagged.save(make_cp(br[a], t_tip[a], /*pinned=*/false, kArena, 0x44u));
      }
    }
    for (uint32_t a = 0; a < 4u; ++a) {
      ASSERT_EQ(untagged.peek_best_pos(br[a], tm1[a], 64u), tm1[a]);
      ASSERT_EQ(untagged.peek_best_pos(br[a], t_tip[a], 64u), t_tip[a]);
    }
  }

  // Fallback check: when all entries in a small cache are t/t-1 protected, saving still succeeds
  // cleanly by falling back to non-pinned LRU without exceeding capacity.
  PrefixCheckpointCache tiny(4u);
  for (uint32_t b = 0; b < 3u; ++b) {
    const auto branch = make_seq(512u, 10000u + b * 5000u);
    tiny.save(make_cp(branch, 128u, false, 64u, 1u));
    tiny.save(make_cp(branch, 256u, false, 64u, 2u));
    ASSERT_TRUE(tiny.size() <= size_t(4));
  }
  ASSERT_EQ(tiny.size(), size_t(4));
}

ARCJET_TEST(prefix_cache_shared_t_minus_1_never_protects_interior_or_evicts_shared_turn) {
  constexpr size_t kArena = 128u;
  const auto root = make_seq(4096u, 50u);

  // Branch A and Branch B diverge right after the shared t-1 turn checkpoint at pos = 4096.
  auto branch_a = root;
  for (uint32_t i = 0; i < 12288u; ++i) branch_a.push_back(200000u + i);
  auto branch_b = root;
  for (uint32_t i = 0; i < 12288u; ++i) branch_b.push_back(400000u + i);

  // Capacity 9 (max_lineages = 3): A and B BOTH share 4096 as their `t-1`, and A is inserted
  // before B (`A` marks 4096 first; `B` runs second and must still count 4096 toward B's chain
  // rather than falsely protecting B's disposable `B_int=12288`!).
  auto branch_c = root;
  for (uint32_t i = 0; i < 12288u; ++i) branch_c.push_back(600000u + i);

  PrefixCheckpointCache cache(9u);
  cache.save(make_cp(root, 512u, /*pinned=*/true, kArena, 0x01u));
  cache.save(make_cp(root, 1024u, /*pinned=*/true, kArena, 0x01u));
  cache.save(make_cp(root, 1536u, /*pinned=*/true, kArena, 0x01u));
  cache.save(make_cp(root, 2048u, /*pinned=*/true, kArena, 0x01u));
  cache.save(make_cp(root, 2560u, /*pinned=*/false, kArena, 0x07u));  // older genuine turn (LRU unpinned!)
  cache.save(make_cp(root, 4096u, /*pinned=*/false, kArena, 0x02u));  // shared t-1 of A, B, and C
  cache.save(make_cp(branch_a, 16384u, /*pinned=*/false, kArena, 0x05u));  // A's t (inserted BEFORE B!)
  PrefixCheckpoint b_int = make_cp(branch_b, 12288u, /*pinned=*/false, kArena, 0x03u);
  b_int.interior = true;
  cache.save(std::move(b_int));                                            // B's disposable interior
  cache.save(make_cp(branch_b, 16384u, /*pinned=*/false, kArena, 0x04u));  // B's t (cache now full at 9!)

  // Saving C's t (16384) triggers eviction at capacity=9 with active lineages {A, B, C} all sharing
  // 4096 as t-1: MUST evict `B_int` (12288, interior=true), NEVER the genuine turn at 2560!
  cache.save(make_cp(branch_c, 16384u, /*pinned=*/false, kArena, 0x09u));

  ASSERT_EQ(cache.size(), size_t(9));
  ASSERT_EQ(cache.peek_best_pos(root, 2560u, 64u), 2560u);          // genuine turn at 2560 survived!
  ASSERT_EQ(cache.peek_best_pos(root, 4096u, 64u), 4096u);          // shared t-1 survived!
  ASSERT_EQ(cache.peek_best_pos(branch_a, 16384u, 64u), 16384u);    // A's t
  ASSERT_EQ(cache.peek_best_pos(branch_b, 16384u, 64u), 16384u);    // B's t
  ASSERT_EQ(cache.peek_best_pos(branch_c, 16384u, 64u), 16384u);    // C's t
  ASSERT_EQ(cache.peek_best_pos(branch_b, 12288u, 64u), 4096u);     // B_int (12288) was evicted!

  auto branch_a2 = branch_a;
  for (uint32_t i = 0; i < 4096u; ++i) branch_a2.push_back(300000u + i);

  // Also test saturated fallback when ALL unpinned entries are protected tips (1 interior tip vs
  // genuine turn boundaries, capacity=6 -> max_lineages=2, 5 pinned/turn + 1 interior tip -> save 7th):
  PrefixCheckpointCache sat(6u);
  sat.save(make_cp(root, 512u, /*pinned=*/true, kArena, 0x01u));
  sat.save(make_cp(root, 1024u, /*pinned=*/true, kArena, 0x01u));
  sat.save(make_cp(root, 2048u, /*pinned=*/true, kArena, 0x01u));
  sat.save(make_cp(root, 4096u, /*pinned=*/false, kArena, 0x02u));  // oldest genuine turn (shared t-1)
  sat.save(make_cp(branch_a, 16384u, /*pinned=*/false, kArena, 0x05u));  // A's t
  PrefixCheckpoint b_tip_int = make_cp(branch_b, 12288u, /*pinned=*/false, kArena, 0x06u);
  b_tip_int.interior = true;  // mid-prefill interior tip on Branch B (newer than 4096)
  sat.save(std::move(b_tip_int));
  // Saving A's next turn (20480) saturates all 3 unpinned entries as protected ({4096, 16384, 12288}):
  // fallback pass MUST evict the protected interior tip (12288) before genuine turns (4096, 16384)!
  sat.save(make_cp(branch_a2, 20480u, /*pinned=*/false, kArena, 0x08u));
  ASSERT_EQ(sat.size(), size_t(6));
  ASSERT_EQ(sat.peek_best_pos(root, 4096u, 64u), 4096u);           // genuine turn survived!
  ASSERT_EQ(sat.peek_best_pos(branch_a2, 16384u, 64u), 16384u);    // A's t-1 survived!
  ASSERT_EQ(sat.peek_best_pos(branch_a2, 20480u, 64u), 20480u);    // A's t survived!
  ASSERT_EQ(sat.peek_best_pos(branch_b, 12288u, 64u), 4096u);      // interior tip evicted first!
}

ARCJET_TEST(prefix_cache_touch_at_promotes_interior_checkpoint_to_turn_boundary) {
  PrefixCheckpointCache cache(8u);
  const auto seq = make_seq(16384u, 77u);

  PrefixCheckpoint icp = make_cp(seq, 8192u, /*pinned=*/false, 128u, 0x11u);
  icp.interior = true;
  cache.save(std::move(icp));
  ASSERT_EQ(cache.size(), size_t(1));
  ASSERT_TRUE(cache.entries()[0].interior);
  ASSERT_TRUE(!cache.entries()[0].pinned);
  const uint64_t seq0 = cache.entries()[0].last_used_seq;

  // Touching as another interior stop keeps `interior == true` while refreshing recency.
  ASSERT_TRUE(cache.touch_at(8192u, seq, /*pin_if_found=*/false, /*promote_turn_boundary=*/false));
  ASSERT_TRUE(cache.entries()[0].interior);
  ASSERT_TRUE(!cache.entries()[0].pinned);
  ASSERT_TRUE(cache.entries()[0].last_used_seq > seq0);

  // Touching with `promote_turn_boundary=true` upgrades `interior` to `false` without pinning.
  const uint64_t seq1 = cache.entries()[0].last_used_seq;
  ASSERT_TRUE(cache.touch_at(8192u, seq, /*pin_if_found=*/false, /*promote_turn_boundary=*/true));
  ASSERT_TRUE(!cache.entries()[0].interior);
  ASSERT_TRUE(!cache.entries()[0].pinned);
  ASSERT_TRUE(cache.entries()[0].last_used_seq > seq1);
}

namespace {

std::filesystem::path make_t47_temp_dir(const char* tag) {
  namespace fs = std::filesystem;
  const fs::path d = fs::temp_directory_path() /
                     (std::string("arcjet_t47_") + tag + "_" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(d, ec);
  fs::create_directories(d, ec);
  return d;
}

arcjet::runtime::PrefixDiskWriteJob make_t47_kv_job(uint32_t n_tokens, uint32_t seed_salt,
                                                    uint32_t n_sections = 4u,
                                                    uint64_t row_bytes = 256u,
                                                    bool mark_fp16_planes = false) {
  arcjet::runtime::PrefixDiskWriteJob job{};
  job.tokens.resize(n_tokens);
  for (uint32_t i = 0; i < n_tokens; ++i) {
    job.tokens[i] = seed_salt + i * 7u;
  }
  job.sections.resize(n_sections);
  uint64_t total_data = 0;
  for (uint32_t s = 0; s < n_sections; ++s) {
    job.sections[s].row_bytes = row_bytes;
    job.sections[s].rows = n_tokens;
    job.sections[s].tokens_per_row = 1u;
    job.sections[s].is_fp16_plane = mark_fp16_planes && (s % 2u == 1u);
    total_data += row_bytes * n_tokens;
  }
  job.section_data.resize(static_cast<size_t>(total_data));
  for (uint32_t s = 0; s < n_sections; ++s) {
    uint8_t* base = job.section_data.data() + static_cast<size_t>(s) * n_tokens * row_bytes;
    if (job.sections[s].is_fp16_plane) {
      // Structured FP16-like values (common exponent byte 0x3C / 0x38).
      for (size_t i = 0; i + 1 < n_tokens * row_bytes; i += 2) {
        base[i] = static_cast<uint8_t>((i / 2 + s + seed_salt) & 0x3Fu);
        base[i + 1] = 0x3Cu;
      }
    } else {
      for (size_t i = 0; i < n_tokens * row_bytes; ++i) {
        base[i] = static_cast<uint8_t>((i / 8 + s * 13u + seed_salt) & 0xFFu);
      }
    }
  }
  arcjet::runtime::PrefixDiskSnapshot snap{};
  snap.pos = n_tokens;
  snap.meta = {n_tokens, seed_salt};
  snap.blob.assign(16384u, static_cast<uint8_t>(0x40u + (seed_salt & 0x1Fu)));
  job.snapshots.push_back(std::move(snap));
  return job;
}

}  // namespace

ARCJET_TEST(t47_kvdisk_free_space_deadlock_evicts_foreign_and_succeeds) {
  namespace fs = std::filesystem;
  using namespace arcjet::runtime;

  const fs::path dir = make_t47_temp_dir("deadlock");
  // Step 1: Write peer-model entries (same v5 format, different model_key) so foreign_ holds space.
  {
    PrefixDiskCache peer;
    PrefixDiskCacheConfig pcfg{};
    pcfg.dir = dir.string();
    pcfg.model_key = "peer-model-A";
    pcfg.cap_bytes = 64ULL << 20;
    pcfg.min_free_bytes = 0;
    pcfg.block_tokens = 64u;
    pcfg.async_writer = false;
    pcfg.enforce_mount_policy = false;
    pcfg.direct_io = false;
    ASSERT_TRUE(peer.open(pcfg).ok());
    ASSERT_TRUE(peer.write(make_t47_kv_job(128u, 100u, 4u, 512u)).ok());
    ASSERT_TRUE(peer.write(make_t47_kv_job(128u, 900u, 4u, 512u)).ok());
    peer.close();
  }

  // Compute total on-disk bytes currently held by peer files.
  auto dir_used_bytes = [&]() -> uint64_t {
    uint64_t sum = 0;
    std::error_code ec;
    for (const auto& de : fs::directory_iterator(dir, ec)) {
      if (de.is_regular_file()) sum += de.file_size(ec);
    }
    return sum;
  };
  const uint64_t initial_used = dir_used_bytes();
  ASSERT_TRUE(initial_used > 0u);

  // Simulate a volume whose total capacity is (min_free_bytes + initial_used + 4 KiB):
  // currently free_bytes == min_free_bytes + 4 KiB, so ANY new write would drop below
  // min_free_bytes UNLESS foreign_ files are evicted FIRST!
  constexpr uint64_t kMinFree = 25ULL * 1000 * 1000 * 1000;
  const uint64_t fake_vol_cap = kMinFree + initial_used + 4096ULL;

  PrefixDiskCache active;
  PrefixDiskCacheConfig cfg{};
  cfg.dir = dir.string();
  cfg.model_key = "active-model-B";
  cfg.cap_bytes = 64ULL << 20;
  cfg.min_free_bytes = kMinFree;
  cfg.block_tokens = 64u;
  cfg.async_writer = false;
  cfg.enforce_mount_policy = false;
  cfg.direct_io = false;
  cfg.free_bytes_fn = [&](const std::string&) -> uint64_t {
    const uint64_t used = dir_used_bytes();
    return (fake_vol_cap > used) ? (fake_vol_cap - used) : 0ULL;
  };
  ASSERT_TRUE(active.open(cfg).ok());
  ASSERT_TRUE(active.stats().foreign_entries >= 2u);

  // Synchronous write() must evict foreign_ to free space and SUCCEED (no deadlock!).
  auto wr = active.write(make_t47_kv_job(64u, 2000u, 4u, 512u));
  ASSERT_TRUE(wr.ok());
  ASSERT_EQ(active.stats().writes_refused_free_space, 0ULL);
  ASSERT_TRUE(active.stats().evictions >= 1u);

  // Streamed write_streamed() must also evict foreign_/LRU to free space and SUCCEED!
  auto job_s = make_t47_kv_job(64u, 3000u, 4u, 512u);
  const auto secs_s = job_s.sections;
  const std::vector<uint8_t> raw_data = std::move(job_s.section_data);
  job_s.section_data.clear();
  PrefixDiskFetch fetch = [&](uint32_t s, uint64_t r0, uint64_t rows, uint8_t* dst) -> arcjet::Result<void> {
    const uint64_t rb = secs_s[s].row_bytes;
    const uint64_t sec_off = static_cast<uint64_t>(s) * secs_s[s].rows * rb + r0 * rb;
    std::memcpy(dst, raw_data.data() + sec_off, static_cast<size_t>(rows * rb));
    return arcjet::Result<void>::Ok();
  };
  PrefixDiskStreamResult sres{};
  auto swr = active.write_streamed(std::move(job_s), fetch, {}, &sres);
  ASSERT_TRUE(swr.ok());
  ASSERT_EQ(active.stats().writes_refused_free_space, 0ULL);

  active.close();
  std::error_code ec;
  fs::remove_all(dir, ec);
}

ARCJET_TEST(t47_kvdisk_obsolete_v4_purged_on_open_peer_v5_retained) {
  namespace fs = std::filesystem;
  using namespace arcjet::runtime;

  const fs::path dir = make_t47_temp_dir("obsolete_v4");
  // Create a valid v5 peer-model file.
  {
    PrefixDiskCache peer;
    PrefixDiskCacheConfig pcfg{};
    pcfg.dir = dir.string();
    pcfg.model_key = "peer-v5-model";
    pcfg.cap_bytes = 64ULL << 20;
    pcfg.min_free_bytes = 0;
    pcfg.block_tokens = 64u;
    pcfg.async_writer = false;
    pcfg.enforce_mount_policy = false;
    pcfg.direct_io = false;
    ASSERT_TRUE(peer.open(pcfg).ok());
    ASSERT_TRUE(peer.write(make_t47_kv_job(64u, 50u)).ok());
    peer.close();
  }

  // Plant two fake obsolete v4 `.ajkv` files with valid magic + version=4.
  for (int i = 0; i < 2; ++i) {
    const fs::path v4_path = dir / ("b_dead_v4_" + std::to_string(i) + ".ajkv");
    std::vector<uint8_t> hdr(4096u, 0u);
    const char magic[8] = {'A', 'J', 'K', 'V', '2', '\0', '\0', '\0'};
    std::memcpy(hdr.data(), magic, 8);
    const uint32_t ver4 = 4u;
    std::memcpy(hdr.data() + 8, &ver4, sizeof(ver4));
    std::ofstream ofs(v4_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
  }

  PrefixDiskCache active;
  PrefixDiskCacheConfig cfg{};
  cfg.dir = dir.string();
  cfg.model_key = "active-v5-model";
  cfg.cap_bytes = 64ULL << 20;
  cfg.min_free_bytes = 0;
  cfg.block_tokens = 64u;
  cfg.async_writer = false;
  cfg.enforce_mount_policy = false;
  cfg.direct_io = false;
  ASSERT_TRUE(active.open(cfg).ok());

  const auto st = active.stats();
  // Both obsolete v4 files must be purged immediately at open(), while v5 peer files survive!
  ASSERT_EQ(st.obsolete_purged, 2ULL);
  ASSERT_TRUE(st.foreign_entries >= 2u);
  ASSERT_TRUE(!fs::exists(dir / "b_dead_v4_0.ajkv"));
  ASSERT_TRUE(!fs::exists(dir / "b_dead_v4_1.ajkv"));

  active.close();
  std::error_code ec;
  fs::remove_all(dir, ec);
}

ARCJET_TEST(t47_kv_planar_lz4_codec_roundtrip_ratio_and_random_fallback) {
  using namespace arcjet::runtime;

  // 1. Realistic 44-section Q8g32 K/V + FP16 scales/indexer block.
  constexpr uint32_t kSections = 44u;
  constexpr uint32_t kRows = 64u;
  std::vector<KvBlockSectionMeta> metas;
  metas.reserve(kSections);
  std::vector<uint8_t> raw;

  uint64_t off = 0;
  for (uint32_t s = 0; s < kSections; ++s) {
    // 12 FP16 sections (scales/mins/indexer), 32 Q8g32 uint8 sections.
    const bool is_fp16 = (s % 4u == 0u) || (s >= 40u);
    const uint32_t row_bytes = is_fp16 ? 256u : 512u;
    const uint64_t slen = static_cast<uint64_t>(kRows) * row_bytes;
    off = ((off + 4095ULL) / 4096ULL) * 4096ULL;
    raw.resize(static_cast<size_t>(off + slen), 0u);
    uint8_t* dst = raw.data() + off;
    if (is_fp16) {
      // Structured FP16 scales / indexer keys: concentrated exponents around 0x38..0x3E.
      for (size_t i = 0; i + 1 < slen; i += 2) {
        dst[i] = static_cast<uint8_t>((i / 2 + s * 7u) & 0x3Fu);
        dst[i + 1] = static_cast<uint8_t>(0x3Cu + ((i / 128u) & 1u));
      }
    } else {
      // Structured Q8g32 values with low-variance quantized residuals.
      for (size_t i = 0; i < slen; ++i) {
        dst[i] = static_cast<uint8_t>(128u + static_cast<int8_t>((i % 16u) - 8));
      }
    }
    metas.push_back(KvBlockSectionMeta{off, slen, row_bytes, is_fp16});
    off += slen;
  }

  std::vector<uint8_t> compressed;
  ASSERT_TRUE(try_compress_kv_block(raw.data(), raw.size(), metas, &compressed));
  const double ratio = static_cast<double>(compressed.size()) / static_cast<double>(raw.size());
  ASSERT_TRUE(ratio < 0.85);

  std::vector<uint8_t> decoded;
  ASSERT_TRUE(decompress_kv_block(compressed.data(), compressed.size(), raw.size(), &decoded));
  ASSERT_EQ(decoded.size(), raw.size());
  ASSERT_EQ(std::memcmp(decoded.data(), raw.data(), raw.size()), 0);

  // 2. Incompressible high-entropy random data must fall back cleanly (return false).
  std::mt19937_64 rng(0x123456789ABCDEF0ULL);
  std::vector<uint8_t> random_buf(128u * 1024u);
  for (size_t i = 0; i < random_buf.size(); i += 8) {
    const uint64_t v = rng();
    std::memcpy(random_buf.data() + i, &v, 8);
  }
  std::vector<KvBlockSectionMeta> rand_meta = {{0u, random_buf.size(), 512u, false}};
  std::vector<uint8_t> rand_comp;
  ASSERT_TRUE(!try_compress_kv_block(random_buf.data(), random_buf.size(), rand_meta, &rand_comp));
  ASSERT_TRUE(rand_comp.empty());
}

ARCJET_TEST(t47_kvdisk_restore_batched_one_callback_per_block_bit_exact) {
  namespace fs = std::filesystem;
  using namespace arcjet::runtime;

  const fs::path dir = make_t47_temp_dir("batched_restore");
  PrefixDiskCache cache;
  PrefixDiskCacheConfig cfg{};
  cfg.dir = dir.string();
  cfg.model_key = "batched-model";
  cfg.cap_bytes = 64ULL << 20;
  cfg.min_free_bytes = 0;
  cfg.block_tokens = 64u;
  cfg.async_writer = false;
  cfg.enforce_mount_policy = false;
  cfg.direct_io = false;
  ASSERT_TRUE(cache.open(cfg).ok());

  // 2 blocks (128 tokens, block_tokens=64), 44 sections with FP16 planes marked.
  auto job = make_t47_kv_job(128u, 777u, 44u, 128u, /*mark_fp16_planes=*/true);
  const auto expected_data = job.section_data;
  const auto expected_tokens = job.tokens;
  const auto expected_blob = job.snapshots[0].blob;
  ASSERT_TRUE(cache.write(std::move(job)).ok());

  auto match = cache.find_best(expected_tokens, 128u);
  ASSERT_TRUE(match.found);
  ASSERT_EQ(match.pos, 128u);
  ASSERT_EQ(match.sections, 44u);

  std::vector<uint8_t> restored_data(expected_data.size(), 0xAAu);
  std::vector<uint64_t> rows_per_sec(44u, 128u);
  uint64_t batch_callbacks = 0;
  uint64_t total_slices = 0;

  PrefixDiskBatchSink batch_sink = [&](const PrefixDiskCopySlice* slices,
                                       size_t count) -> arcjet::Result<void> {
    ++batch_callbacks;
    total_slices += count;
    for (size_t i = 0; i < count; ++i) {
      const auto& sl = slices[i];
      const uint64_t sec_base = static_cast<uint64_t>(sl.section) * 128u * 128u;
      std::memcpy(restored_data.data() + sec_base + sl.byte_offset, sl.data, sl.len);
    }
    return arcjet::Result<void>::Ok();
  };

  PrefixDiskSnapshot snap_out{};
  ASSERT_TRUE(cache.restore_batched(match, rows_per_sec, batch_sink, snap_out).ok());
  // Exactly 1 batched callback per block (2 blocks total), 44 sections per block!
  ASSERT_EQ(batch_callbacks, 2ULL);
  ASSERT_EQ(total_slices, 88ULL);
  ASSERT_EQ(std::memcmp(restored_data.data(), expected_data.data(), expected_data.size()), 0);
  ASSERT_EQ(snap_out.blob, expected_blob);

  cache.close();
  std::error_code ec;
  fs::remove_all(dir, ec);
}

ARCJET_TEST(t47_io_uring_reader_env_and_fallback) {
  using namespace arcjet::runtime;
  bool valid = false;
  ASSERT_TRUE(parse_io_uring_env_value("1", true, &valid) && valid);
  ASSERT_TRUE(!parse_io_uring_env_value("0", true, &valid) && valid);
  ASSERT_TRUE(!parse_io_uring_env_value("off", true, &valid) && valid);
  ASSERT_TRUE(parse_io_uring_env_value("invalid", true, &valid) && !valid);

  // Verify partial-submit / EINTR / uint32 wraparound SQE accounting logic.
  // 1. EINTR/EAGAIN (rc == -1) with 0 kernel-consumed SQEs preserves full unsubmitted count.
  ASSERT_EQ(io_uring_remaining_to_submit(10u, 2u, 8u, -1L), size_t(8));
  // 2. Partial submit (rc == 3 of 8, kernel advanced sq_head 2 -> 5) leaves 5 unsubmitted.
  ASSERT_EQ(io_uring_remaining_to_submit(10u, 5u, 8u, 3L), size_t(5));
  // 3. Full submit (rc == 5, sq_head == sq_tail == 10) leaves 0 unsubmitted.
  ASSERT_EQ(io_uring_remaining_to_submit(10u, 10u, 5u, 5L), size_t(0));
  // 4. Unsigned 32-bit wraparound across UINT32_MAX.
  ASSERT_EQ(io_uring_remaining_to_submit(3u, 0xFFFFFFFEu, 5u, -1L), size_t(5));
  ASSERT_EQ(io_uring_remaining_to_submit(3u, 1u, 5u, 3L), size_t(2));

  IoUringReader reader;
#if !defined(__linux__)
  // On macOS / non-Linux, init() must cleanly return false so callers fall back to pread.
  ASSERT_TRUE(!reader.init(32u));
  ASSERT_TRUE(!reader.is_ready());
#else
  (void)reader.init(32u);
#endif
}

ARCJET_TEST(t47_kvdisk_persistent_staging_ring_reused_and_released_before_free) {
  namespace fs = std::filesystem;
  using namespace arcjet::runtime;

  const fs::path dir = make_t47_temp_dir("staging_ring");
  uint64_t reg_calls = 0;
  uint64_t rel_calls = 0;
  bool pointer_valid_on_release = true;
  std::vector<void*> active_ptrs;

  PrefixDiskCache cache;
  PrefixDiskCacheConfig cfg{};
  cfg.dir = dir.string();
  cfg.model_key = "staging-ring-model";
  cfg.cap_bytes = 64ULL << 20;
  cfg.min_free_bytes = 0;
  cfg.block_tokens = 64u;
  cfg.async_writer = false;
  cfg.enforce_mount_policy = false;
  cfg.direct_io = false;
  cfg.register_staging_fn = [&](void* ptr, size_t bytes) -> bool {
    ++reg_calls;
    if (ptr != nullptr && bytes > 0u) {
      // Write a sentinel byte to prove memory is live at registration time.
      static_cast<uint8_t*>(ptr)[0] = 0x5Au;
      active_ptrs.push_back(ptr);
      return true;
    }
    return false;
  };
  cfg.release_staging_fn = [&](void* ptr) {
    ++rel_calls;
    // Touch memory inside release callback to confirm buffer is STILL live (not freed yet).
    volatile uint8_t probe = static_cast<const uint8_t*>(ptr)[0];
    (void)probe;
    auto it = std::find(active_ptrs.begin(), active_ptrs.end(), ptr);
    if (it == active_ptrs.end()) {
      pointer_valid_on_release = false;
    } else {
      active_ptrs.erase(it);
    }
  };
  ASSERT_TRUE(cache.open(cfg).ok());

  auto job = make_t47_kv_job(128u, 42u, 4u, 256u);
  const auto tokens = job.tokens;
  ASSERT_TRUE(cache.write(std::move(job)).ok());

  auto m = cache.find_best(tokens, 128u);
  ASSERT_TRUE(m.found);

  std::vector<uint64_t> rows(4u, 128u);
  PrefixDiskSnapshot snap{};
  PrefixDiskBatchSink noop = [](const PrefixDiskCopySlice*, size_t) {
    return arcjet::Result<void>::Ok();
  };
  ASSERT_TRUE(cache.restore_batched(m, rows, noop, snap).ok());
  const uint64_t reg_after_first = reg_calls;
  ASSERT_TRUE(reg_after_first >= 1u);
  ASSERT_EQ(rel_calls, 0ULL);  // Persistent ring stays registered across restores!

  // Second restore reuses the exact same registered staging slots with 0 new registrations.
  ASSERT_TRUE(cache.restore_batched(m, rows, noop, snap).ok());
  ASSERT_EQ(reg_calls, reg_after_first);
  ASSERT_EQ(rel_calls, 0ULL);

  // close() releases every registered staging pointer cleanly BEFORE freeing memory.
  cache.close();
  ASSERT_EQ(rel_calls, reg_after_first);
  ASSERT_TRUE(pointer_valid_on_release);
  ASSERT_TRUE(active_ptrs.empty());

  std::error_code ec;
  fs::remove_all(dir, ec);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
