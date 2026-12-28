#include "test_harness.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/xe_dispatch.h"
#include "xe_seq_v16.h"

namespace arcjet::xe::seq {
// Defined in xe_seq_dispatch.cpp (DeltaNet region); not declared in xe_dispatch.h.
bool deltanet_t13_v2_enabled() noexcept;
// Defined in xe_seq_dispatch.cpp (QSA host policy region); not declared in xe_dispatch.h.
uint32_t qsa_decode_splits(uint32_t pos0, uint32_t T) noexcept;
bool qsa_verify_shared_kv_active(uint32_t pos0, uint32_t T) noexcept;
bool qsa_q8g32_split_fast_enabled() noexcept;
}  // namespace arcjet::xe::seq

ARCJET_TEST(xe_seq_host_cpu_deltanet_chunkwise_vs_recurrent_130) {
  constexpr size_t T = 130;
  constexpr size_t HK = 4, DK = 32, HV = 8, DV = 32;
  std::mt19937 rng(7001);
  std::uniform_real_distribution<float> u(-0.35f, 0.35f);
  std::uniform_real_distribution<float> gd_dist(-0.6f, -0.02f);
  std::uniform_real_distribution<float> b_dist(0.05f, 0.95f);

  std::vector<float> q(T * HK * DK), k(T * HK * DK), v(T * HV * DV);
  std::vector<float> g_d(T * HV), beta(T * HV);
  for (auto& x : q) x = u(rng);
  for (auto& x : k) x = u(rng);
  for (auto& x : v) x = u(rng);
  for (auto& x : g_d) x = gd_dist(rng);
  for (auto& x : beta) x = b_dist(rng);
  for (size_t t = 0; t < T; ++t) {
    arcjet::cpu::gdn_l2_norm(q.data() + t * HK * DK, q.data() + t * HK * DK, HK, DK, 1e-6f);
    arcjet::cpu::gdn_l2_norm(k.data() + t * HK * DK, k.data() + t * HK * DK, HK, DK, 1e-6f);
  }

  std::vector<float> st_rec(HV * DK * DV, 0.0f), out_rec(T * HV * DV, 0.0f);
  std::vector<float> scr_rec(DV, 0.0f);
  arcjet::cpu::deltanet_recurrent(q.data(), k.data(), v.data(), g_d.data(), beta.data(),
                                  st_rec.data(), out_rec.data(), scr_rec.data(), T, HK, DK, HV, DV);

  std::vector<float> st_chk(HV * DK * DV, 0.0f), out_chk(T * HV * DV, 0.0f);
  std::vector<float> scr_chk(arcjet::cpu::deltanet_chunkwise_scratch_floats(64, DV), 0.0f);
  arcjet::cpu::deltanet_chunkwise(q.data(), k.data(), v.data(), g_d.data(), beta.data(),
                                  st_chk.data(), out_chk.data(), scr_chk.data(), T, HK, DK, HV, DV,
                                  64);

  double max_err = 0.0;
  for (size_t i = 0; i < out_rec.size(); ++i) {
    max_err = std::max(max_err, std::fabs(static_cast<double>(out_rec[i]) - out_chk[i]));
  }
  ASSERT_TRUE(max_err <= 1e-4);
}

#ifndef ARCJET_ENABLE_GPU
ARCJET_TEST(xe_seq_disabled_returns_unsupported) {
  arcjet::xe::XeExecContext exec{};
  auto r = arcjet::xe::seq::init(exec);
  ASSERT_TRUE(!r.ok());
  ASSERT_EQ(static_cast<int>(r.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));

  float* states[2] = {nullptr, nullptr};
  auto rb = arcjet::xe::seq::deltanet_recurrent_batched(
      exec, nullptr, nullptr, nullptr, nullptr, nullptr, states, nullptr, 2u, 16u, 128u, 32u,
      128u);
  ASSERT_TRUE(!rb.ok());
  ASSERT_EQ(static_cast<int>(rb.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));

  auto rc_sel = arcjet::xe::seq::qsa_indexer_select_compact(
      exec, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 16u, 4u, 128u, 4u, 2048u);
  ASSERT_TRUE(!rc_sel.ok());
  ASSERT_EQ(static_cast<int>(rc_sel.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));

  auto rc_att = arcjet::xe::seq::qsa_attention_compact(
      exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 16u, 16u,
      2u, 256u, 4u, 2048u);
  ASSERT_TRUE(!rc_att.ok());
  ASSERT_EQ(static_cast<int>(rc_att.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));

  auto rc_att_q8 = arcjet::xe::seq::qsa_attention_compact_q8g32(
      exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 16u, 16u,
      2u, 256u, 4u, 2048u);
  ASSERT_TRUE(!rc_att_q8.ok());
  ASSERT_EQ(static_cast<int>(rc_att_q8.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));

  auto rc_sp = arcjet::xe::seq::qsa_sparse_attention_compact(
      exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, 0u, 16u, 16u, 2u, 256u, 4u, 128u, 4u, 2048u);
  ASSERT_TRUE(!rc_sp.ok());
  ASSERT_EQ(static_cast<int>(rc_sp.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));

  auto rc_sp_q8 = arcjet::xe::seq::qsa_sparse_attention_compact_q8g32(
      exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, 0u, 16u, 16u, 2u, 256u, 4u, 128u, 4u, 2048u);
  ASSERT_TRUE(!rc_sp_q8.ok());
  ASSERT_EQ(static_cast<int>(rc_sp_q8.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));

  arcjet::xe::seq::DeltaNetPrefillArgs dn_args{};
  dn_args.T = 64u;
  auto r_dn = arcjet::xe::seq::deltanet_prefill_fused(exec, dn_args);
  ASSERT_TRUE(!r_dn.ok());
  ASSERT_EQ(static_cast<int>(r_dn.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));

  arcjet::xe::seq::PagedKvDesc paged{};
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_indexer_k_pool_i8(
                                 exec, nullptr, nullptr, nullptr, 0u, 4u, 128u, paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_indexer_scores_i8(
                                 exec, nullptr, nullptr, nullptr, nullptr, 0u, 16u, 4u, 128u, 4u,
                                 2048u, paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_hisa_build_superpool(
                                 exec, nullptr, nullptr, nullptr, 0u, 4u, 128u, paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_hisa_select_compact(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, 0u, 16u, 4u, 128u, 64u, 4u, 2048u, paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_prepare_qkv_paged(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 16u, 16u, 2u,
                                 256u, 64u, 10000.0f, 1e-6f, paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_prepare_qkv_q8g32_paged(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 16u, 16u, 2u,
                                 256u, 64u, 10000.0f, 1e-6f, paged, true)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_indexer_update_paged(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, 0u, 16u, 4u, 128u, 64u, 10000.0f, 4u, 1e-6f, paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_indexer_scores_paged(
                                 exec, nullptr, nullptr, nullptr, 0u, 16u, 4u, 128u, 4u, 2048u,
                                 paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_attention_paged(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, 0u, 1u, 16u, 2u, 256u, 4u, 2048u, paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_attention_q8g32_paged(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, 0u, 4u, 16u, 2u, 256u, 4u, 2048u, paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_attention_compact_paged(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, 0u, 16u, 16u, 2u, 256u, 4u, 2048u, paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_attention_compact_q8g32_paged(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, 0u, 16u, 16u, 2u, 256u, 4u, 2048u, paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_prepare_qkv_nvfp4(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, nullptr, 0u, 16u, 16u, 2u, 256u, 64u, 10000.0f,
                                 1e-6f, paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_attention_nvfp4(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, 0u, 1u, 16u, 2u, 256u, 4u, 2048u, paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(arcjet::xe::seq::qsa_attention_compact_nvfp4(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, 0u, 16u, 16u, 2u, 256u, 4u, 2048u, paged)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
}
#endif

namespace {

template <typename Fn>
void check_bool_env_flag(const char* name, bool default_val, Fn&& fn) {
  ::unsetenv(name);
  ASSERT_EQ(fn(), default_val);

  ::setenv(name, "", 1);
  ASSERT_EQ(fn(), default_val);

  for (const char* on_val : {"1", "true", "TRUE", "True", "on", "ON", "On"}) {
    ::setenv(name, on_val, 1);
    ASSERT_TRUE(fn());
  }
  for (const char* off_val : {"0", "false", "FALSE", "False", "off", "OFF", "Off"}) {
    ::setenv(name, off_val, 1);
    ASSERT_TRUE(!fn());
  }
  for (const char* bad_val : {"2", "yes", "bogus"}) {
    ::setenv(name, bad_val, 1);
    ASSERT_EQ(fn(), default_val);
  }
  ::unsetenv(name);
}

}  // namespace

ARCJET_TEST(xe_seq_deltanet_t13_env_flag_defaults_on) {
  check_bool_env_flag("ARCJET_DELTANET_T13", true,
                      [] { return arcjet::xe::seq::deltanet_t13_v2_enabled(); });
}

ARCJET_TEST(xe_seq_qsa_q8g32_split_fast_env_flag_defaults_on) {
  check_bool_env_flag("ARCJET_QSA_Q8G32_SPLIT_FAST", true,
                      [] { return arcjet::xe::seq::qsa_q8g32_split_fast_enabled(); });
}

ARCJET_TEST(xe_seq_t39_env_flags_strict_boolean_parsing) {
  check_bool_env_flag("ARCJET_T39_QSA_XMX_INDEXER", true,
                      [] { return arcjet::xe::seq::t39_qsa_xmx_indexer_enabled(); });
  check_bool_env_flag("ARCJET_T39_QSA_COMPACT", true,
                      [] { return arcjet::xe::seq::t39_qsa_compact_enabled(); });
  check_bool_env_flag("ARCJET_T39_DN_FUSED", true,
                      [] { return arcjet::xe::seq::t39_dn_fused_enabled(); });
  check_bool_env_flag("ARCJET_QSA_FSA", false,
                      [] { return arcjet::xe::seq::qsa_fsa_enabled(); });
  check_bool_env_flag("ARCJET_QSA_HISA", false,
                      [] { return arcjet::xe::seq::qsa_hisa_enabled(); });
  check_bool_env_flag("ARCJET_QSA_VERIFY_SHARED_KV", true,
                      [] { return arcjet::xe::seq::qsa_verify_shared_kv_enabled(); });
  check_bool_env_flag("ARCJET_PAGED_KV", false,
                      [] { return arcjet::xe::seq::paged_kv_enabled(); });
  check_bool_env_flag("ARCJET_KV_SMOOTH_FWHT", false,
                      [] { return arcjet::xe::seq::kv_smooth_fwht_enabled(); });
  check_bool_env_flag("ARCJET_KV_NVFP4", false,
                      [] { return arcjet::xe::seq::kv_nvfp4_enabled(); });
  check_bool_env_flag("ARCJET_DELTANET_XMX", false,
                      [] { return arcjet::xe::seq::deltanet_xmx_enabled(); });
  check_bool_env_flag("ARCJET_QSA_PREFILL_XMX", true,
                      [] { return arcjet::xe::seq::qsa_prefill_xmx_enabled(); });
}

ARCJET_TEST(xe_seq_prefill_attention_only_for_prompt_chunks) {
  using arcjet::xe::seq::qsa_prefill_xmx_selected;
  ::unsetenv("ARCJET_QSA_PREFILL_XMX");
  // Contexts start as "not reading a prompt": drafting and draft checks build their own.
  const bool other = arcjet::xe::XeExecContext{}.prompt_read;
  for (uint32_t T : {1u, 2u, 8u, 9u, 15u, 16u, 25u, 31u, 32u, 33u, 512u, 896u}) {
    ASSERT_TRUE(!qsa_prefill_xmx_selected(other, T, 8u, 4u, false));
    ASSERT_EQ(qsa_prefill_xmx_selected(true, T, 8u, 4u, false), T >= 16u);
  }
  ASSERT_TRUE(!qsa_prefill_xmx_selected(true, 512u, 4u, 4u, false));
  ASSERT_TRUE(!qsa_prefill_xmx_selected(true, 512u, 8u, 8u, false));
  ASSERT_TRUE(!qsa_prefill_xmx_selected(true, 512u, 8u, 4u, true));
  ::setenv("ARCJET_QSA_PREFILL_XMX", "0", 1);
  ASSERT_TRUE(!qsa_prefill_xmx_selected(true, 512u, 8u, 4u, false));
  ::unsetenv("ARCJET_QSA_PREFILL_XMX");
}

ARCJET_TEST(xe_seq_qsa_decode_splits_formula_and_env) {
  ::unsetenv("ARCJET_QSA_DECODE_SPLITS");
  auto splits = [](uint32_t pos0, uint32_t T) {
    return arcjet::xe::seq::qsa_decode_splits(pos0, T);
  };
  // total_blocks = (pos0 + T + 3) >> 2; splits = clamp(4 * ceil(total_blocks / 256), 4, 32).
  ASSERT_EQ(splits(0u, 0u), 4u);
  ASSERT_EQ(splits(0u, 1u), 4u);
  ASSERT_EQ(splits(1023u, 1u), 4u);    // 256 blocks -> 1 slice
  ASSERT_EQ(splits(1024u, 1u), 8u);    // 257 blocks -> 2 slices
  ASSERT_EQ(splits(2040u, 8u), 8u);    // 512 blocks -> 2 slices
  ASSERT_EQ(splits(2041u, 8u), 12u);   // 513 blocks -> 3 slices
  ASSERT_EQ(splits(2048u, 1u), 12u);   // 513 blocks
  ASSERT_EQ(splits(4095u, 1u), 16u);   // 1024 blocks
  ASSERT_EQ(splits(4096u, 1u), 20u);   // 1025 blocks
  ASSERT_EQ(splits(6144u, 1u), 28u);   // 1537 blocks -> 7 slices
  ASSERT_EQ(splits(8187u, 1u), 32u);   // 2047 blocks -> capped at 8 slices
  ASSERT_EQ(splits(8191u, 1u), 32u);
  ASSERT_EQ(splits(65535u, 1u), 32u);
  ASSERT_EQ(splits(1000000u, 16u), 32u);
  for (uint32_t p = 0u; p < 12000u; p += 137u) {
    const uint32_t s = splits(p, 1u);
    ASSERT_TRUE(s >= 4u && s <= 32u && (s % 4u) == 0u);
  }

  ::setenv("ARCJET_QSA_DECODE_SPLITS", "", 1);
  ASSERT_EQ(splits(1024u, 1u), 8u);
  ::setenv("ARCJET_QSA_DECODE_SPLITS", "0", 1);
  ASSERT_EQ(splits(1024u, 1u), 8u);
  ::setenv("ARCJET_QSA_DECODE_SPLITS", "16", 1);
  ASSERT_EQ(splits(0u, 0u), 16u);
  ASSERT_EQ(splits(100000u, 1u), 16u);
  for (const char* tiny : {"1", "3"}) {
    ::setenv("ARCJET_QSA_DECODE_SPLITS", tiny, 1);
    ASSERT_EQ(splits(0u, 1u), 4u);
  }
  ::setenv("ARCJET_QSA_DECODE_SPLITS", "4", 1);
  ASSERT_EQ(splits(8191u, 1u), 4u);
  ::setenv("ARCJET_QSA_DECODE_SPLITS", "32", 1);
  ASSERT_EQ(splits(0u, 1u), 32u);
  for (const char* big : {"33", "1000"}) {
    ::setenv("ARCJET_QSA_DECODE_SPLITS", big, 1);
    ASSERT_EQ(splits(0u, 1u), 32u);
  }
  for (const char* bad : {"-5", "-1", "abc", "12x", "3.5"}) {
    ::setenv("ARCJET_QSA_DECODE_SPLITS", bad, 1);
    ASSERT_EQ(splits(1024u, 1u), 8u);
  }
  ::unsetenv("ARCJET_QSA_DECODE_SPLITS");
  ASSERT_EQ(splits(1024u, 1u), 8u);
}

ARCJET_TEST(xe_seq_qsa_verify_shared_kv_context_gate) {
  const char* kOverride = "ARCJET_QSA_VERIFY_SHARED_KV";
  const char* kMinCtx = "ARCJET_QSA_SHARED_KV_MIN_CTX";
  auto active = [](uint32_t pos0, uint32_t T) {
    return arcjet::xe::seq::qsa_verify_shared_kv_active(pos0, T);
  };
  ::unsetenv(kOverride);
  ::unsetenv(kMinCtx);
  // Default is OFF (shared-KV verify is opt-in via override or explicit min-ctx).
  ASSERT_TRUE(!active(0u, 0u));
  ASSERT_TRUE(!active(0u, 2u));
  ASSERT_TRUE(!active(8187u, 4u));
  ASSERT_TRUE(!active(8188u, 4u));
  ASSERT_TRUE(!active(8192u, 0u));
  ASSERT_TRUE(!active(100000u, 4u));

  ::setenv(kMinCtx, "4096", 1);
  ASSERT_TRUE(!active(4091u, 4u));  // 4095
  ASSERT_TRUE(active(4092u, 4u));   // 4096
  ASSERT_TRUE(!active(0u, 100u));
  ASSERT_TRUE(active(0u, 4096u));
  ::setenv(kMinCtx, "0", 1);
  ASSERT_TRUE(active(0u, 0u));
  ASSERT_TRUE(active(0u, 1u));
  for (const char* bad : {"bogus", "-1", "4096x"}) {
    ::setenv(kMinCtx, bad, 1);
    ASSERT_TRUE(!active(8187u, 4u));
    ASSERT_TRUE(!active(8188u, 4u));
    ASSERT_TRUE(!active(100000u, 4u));
  }
  ::setenv(kMinCtx, "", 1);
  ASSERT_TRUE(!active(8187u, 4u));
  ASSERT_TRUE(!active(8188u, 4u));
  ::unsetenv(kMinCtx);

  for (const char* on : {"1", "true", "TRUE", "on", "On"}) {
    ::setenv(kOverride, on, 1);
    ASSERT_TRUE(active(0u, 2u));
    ASSERT_TRUE(active(0u, 0u));
  }
  for (const char* off : {"0", "false", "OFF", "off"}) {
    ::setenv(kOverride, off, 1);
    ASSERT_TRUE(!active(100000u, 4u));
  }
  for (const char* bad : {"2", "yes", "bogus"}) {
    ::setenv(kOverride, bad, 1);
    // Invalid override warns once and falls back to the default (disabled).
    ASSERT_TRUE(!active(8188u, 4u));
    ASSERT_TRUE(!active(0u, 2u));
  }
  ::unsetenv(kOverride);

  // Explicit override wins over min-ctx in both directions.
  ::setenv(kMinCtx, "100000", 1);
  ::setenv(kOverride, "1", 1);
  ASSERT_TRUE(active(0u, 2u));
  ::setenv(kOverride, "0", 1);
  ASSERT_TRUE(!active(200000u, 4u));
  ::unsetenv(kOverride);
  ::unsetenv(kMinCtx);
  ASSERT_TRUE(!active(0u, 2u));
}

ARCJET_TEST(xe_seq_v17_qsa_compact_split_choose_splits) {
  namespace seq = arcjet::xe::seq;
  constexpr uint32_t kHq = 16u, kHkv = 2u, kMaxBlocks = 512u;

  // M = 1..8 all target >= 64 WGs with splits in [1, 32] (stays on zero-SLM reduce fast path).
  const uint32_t expected[8] = {32u, 16u, 11u, 8u, 7u, 6u, 5u, 4u};
  for (uint32_t m = 1u; m <= 8u; ++m) {
    const uint32_t s = seq::qsa_compact_split_choose_splits(m, kHq, kHkv, kMaxBlocks);
    ASSERT_EQ(s, expected[m - 1u]);
    ASSERT_TRUE(s >= 1u && s <= 32u);
    ASSERT_TRUE(m * kHkv * s >= 64u);
  }

  // Capped by small max_blocks; max_blocks == 0 leaves split count uncapped (still <= 32).
  ASSERT_EQ(seq::qsa_compact_split_choose_splits(1u, kHq, kHkv, 3u), 3u);
  ASSERT_EQ(seq::qsa_compact_split_choose_splits(4u, kHq, kHkv, 5u), 5u);
  ASSERT_EQ(seq::qsa_compact_split_choose_splits(1u, kHq, kHkv, 0u), 32u);

  // Non-8 GQA group (q_chunks = 2 for gqa_group = 10, base_wgs = 1 * 2 * 2 = 4 -> 16 splits).
  ASSERT_EQ(seq::qsa_compact_split_choose_splits(1u, 20u, 2u, kMaxBlocks), 16u);
  // Wide batch where base_wgs >= 64 -> 1 split.
  ASSERT_EQ(seq::qsa_compact_split_choose_splits(8u, 64u, 8u, kMaxBlocks), 1u);

  // Invalid geometry returns 0.
  ASSERT_EQ(seq::qsa_compact_split_choose_splits(0u, kHq, kHkv, kMaxBlocks), 0u);
  ASSERT_EQ(seq::qsa_compact_split_choose_splits(4u, 0u, kHkv, kMaxBlocks), 0u);
  ASSERT_EQ(seq::qsa_compact_split_choose_splits(4u, kHq, 0u, kMaxBlocks), 0u);
  ASSERT_EQ(seq::qsa_compact_split_choose_splits(4u, 15u, kHkv, kMaxBlocks), 0u);
  ASSERT_EQ(seq::qsa_compact_split_choose_splits(4u, 1u, kHkv, kMaxBlocks), 0u);
}

ARCJET_TEST(xe_seq_v17_qsa_compact_split_plan_and_arg_validation) {
  namespace seq = arcjet::xe::seq;
  constexpr size_t kPreSizedSplitScratch = 2ULL * 1024ULL * 1024ULL;

  // Plan for M = 1..8 fits cleanly inside pre-sized 2 MiB split scratch (0 steady-state allocs).
  for (uint32_t m = 1u; m <= 8u; ++m) {
    auto plan = seq::qsa_compact_split_make_plan(200000u, m, 16u, 2u, 256u, 4u, 2048u,
                                                 /*reg_mut=*/false, 0u);
    ASSERT_TRUE(plan.ok());
    ASSERT_EQ(plan.value().pos0_arg_index, seq::kQsaCompactSplitPos0ArgIndex);
    ASSERT_EQ(plan.value().pos0_arg_index, 9u);
    ASSERT_EQ(plan.value().split_wg_size, 128u);
    ASSERT_EQ(plan.value().reduce_wg_size, 64u);
    ASSERT_EQ(plan.value().max_blocks, 512u);
    ASSERT_EQ(plan.value().use_compact, 1u);
    ASSERT_TRUE(plan.value().split_wgs >= 64u);
    ASSERT_EQ(plan.value().reduce_wgs, m * 16u * 2u);
    ASSERT_TRUE(plan.value().scratch_bytes <= kPreSizedSplitScratch);
  }

  // Short context: non-mutable uses dense (use_compact = 0), mutable at pos0 = 0 forces
  // use_compact = 1 so recording at pos0 = 0 never freezes dense mode at 200K.
  {
    auto non_mut = seq::qsa_compact_split_make_plan(256u, 4u, 16u, 2u, 256u, 4u, 2048u,
                                                    /*reg_mut=*/false, 0u);
    ASSERT_TRUE(non_mut.ok());
    ASSERT_EQ(non_mut.value().use_compact, 0u);
    ASSERT_EQ(non_mut.value().num_splits, 8u);

    auto mut = seq::qsa_compact_split_make_plan(0u, 4u, 16u, 2u, 256u, 4u, 2048u,
                                                /*reg_mut=*/true, 0u);
    ASSERT_TRUE(mut.ok());
    ASSERT_EQ(mut.value().use_compact, 1u);
    ASSERT_EQ(mut.value().num_splits, 8u);
  }

  // Forced splits override (1..32) and rejection (> 32).
  {
    auto forced = seq::qsa_compact_split_make_plan(65536u, 4u, 16u, 2u, 256u, 4u, 2048u,
                                                   false, 16u);
    ASSERT_TRUE(forced.ok());
    ASSERT_EQ(forced.value().num_splits, 16u);
    ASSERT_EQ(forced.value().split_wgs, 4u * 2u * 16u);

    auto bad_forced = seq::qsa_compact_split_make_plan(65536u, 4u, 16u, 2u, 256u, 4u, 2048u,
                                                       false, 33u);
    ASSERT_TRUE(!bad_forced.ok());
    ASSERT_EQ(static_cast<int>(bad_forced.error()),
              static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
  }

  // Invalid shapes rejected by planner.
  ASSERT_EQ(static_cast<int>(seq::qsa_compact_split_make_plan(0u, 0u, 16u, 2u, 256u, 4u, 2048u,
                                                              false, 0u)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
  ASSERT_EQ(static_cast<int>(seq::qsa_compact_split_make_plan(0u, 9u, 16u, 2u, 256u, 4u, 2048u,
                                                              false, 0u)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
  ASSERT_EQ(static_cast<int>(seq::qsa_compact_split_make_plan(0u, 4u, 16u, 2u, 128u, 4u, 2048u,
                                                              false, 0u)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
  ASSERT_EQ(static_cast<int>(seq::qsa_compact_split_make_plan(0u, 4u, 16u, 2u, 256u, 2u, 2048u,
                                                              false, 0u)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
  ASSERT_EQ(static_cast<int>(seq::qsa_compact_split_make_plan(0u, 4u, 16u, 2u, 256u, 4u, 2u,
                                                              false, 0u)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));

  // Direct dispatcher arg validation (runs even when ARCJET_ENABLE_GPU is off).
  arcjet::xe::XeExecContext exec{};
  float dummy_f = 0.0f;
  uint8_t dummy_u8 = 0u;
  uint32_t dummy_u32 = 0u;

  // T == 0 is a clean no-op.
  ASSERT_TRUE(seq::qsa_flash_compact_gqa8_split_q8g32(
                  exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                  0u, 0u, 16u, 2u)
                  .ok());

  // Missing required buffers -> INVALID_ARGUMENT.
  ASSERT_EQ(static_cast<int>(seq::qsa_flash_compact_gqa8_split_q8g32(
                                 exec, nullptr, &dummy_f, &dummy_u8, &dummy_u8, &dummy_u32,
                                 &dummy_u32, nullptr, &dummy_f, 65536u, 4u, 16u, 2u)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));

  // Compact mode with null selected_blocks / selected_counts -> INVALID_ARGUMENT.
  ASSERT_EQ(static_cast<int>(seq::qsa_flash_compact_gqa8_split_q8g32(
                                 exec, &dummy_f, &dummy_f, &dummy_u8, &dummy_u8, nullptr,
                                 &dummy_u32, nullptr, &dummy_f, 65536u, 4u, 16u, 2u)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
  ASSERT_EQ(static_cast<int>(seq::qsa_flash_compact_gqa8_split_q8g32(
                                 exec, &dummy_f, &dummy_f, &dummy_u8, &dummy_u8, &dummy_u32,
                                 nullptr, nullptr, &dummy_f, 65536u, 4u, 16u, 2u)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));

  // Invalid T > 8 -> INVALID_ARGUMENT.
  ASSERT_EQ(static_cast<int>(seq::qsa_flash_compact_gqa8_split_q8g32(
                                 exec, &dummy_f, &dummy_f, &dummy_u8, &dummy_u8, &dummy_u32,
                                 &dummy_u32, nullptr, &dummy_f, 65536u, 9u, 16u, 2u)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));

#ifndef ARCJET_ENABLE_GPU
  // Valid args on CPU-only host build reach the GPU backend guard cleanly.
  ASSERT_EQ(static_cast<int>(seq::qsa_flash_compact_gqa8_split_q8g32(
                                 exec, &dummy_f, &dummy_f, &dummy_u8, &dummy_u8, &dummy_u32,
                                 &dummy_u32, nullptr, &dummy_f, 65536u, 4u, 16u, 2u)
                                 .error()),
            static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
#endif
}

ARCJET_TEST(xe_seq_v17_qsa_compact_split_mut_pos0_registration) {
  namespace seq = arcjet::xe::seq;

  struct MockPatcherState {
    uint64_t next_id = 42ULL;
    bool fail_next_id = false;
    bool fail_launch = false;
    bool fail_reg = false;
    int step = 0;
    int next_id_order = 0;
    int launch_order = 0;
    int reg_order = 0;
    uint64_t reg_cmd_id = 0ULL;
    uint32_t reg_arg_idx = 0u;
    const uint32_t* reg_val_ptr = nullptr;
  };

  auto next_id_cb = [](void* u) -> arcjet::Result<uint64_t> {
    auto* st = static_cast<MockPatcherState*>(u);
    st->next_id_order = ++st->step;
    if (st->fail_next_id) {
      return arcjet::Result<uint64_t>::Err(arcjet::ErrorCode::GPU_ERROR, "next_id failed");
    }
    return arcjet::Result<uint64_t>::Ok(st->next_id);
  };
  auto reg_u32_cb = [](void* u, uint64_t cmd_id, uint32_t arg_index,
                       const uint32_t* value_ptr) -> arcjet::Result<void> {
    auto* st = static_cast<MockPatcherState*>(u);
    st->reg_order = ++st->step;
    st->reg_cmd_id = cmd_id;
    st->reg_arg_idx = arg_index;
    st->reg_val_ptr = value_ptr;
    if (st->fail_reg) {
      return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "register_u32 failed");
    }
    return arcjet::Result<void>::Ok();
  };
  auto launch_cb = [](void* u) -> arcjet::Result<void> {
    auto* st = static_cast<MockPatcherState*>(u);
    st->launch_order = ++st->step;
    if (st->fail_launch) {
      return arcjet::Result<void>::Err(arcjet::ErrorCode::GPU_ERROR, "launch failed");
    }
    return arcjet::Result<void>::Ok();
  };

  // 1. Active patcher: exact ordering next_cmd_id(1) -> launch(2) -> register_u32(3), arg 9.
  {
    MockPatcherState st{};
    uint32_t patched_pos0 = 200000u;
    arcjet::xe::XeMutableU32Patcher patcher{&st, next_id_cb, reg_u32_cb, &patched_pos0};
    ASSERT_TRUE(patcher.active());
    auto r = seq::qsa_compact_split_with_mut_pos0(&patcher, launch_cb, &st);
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(st.next_id_order, 1);
    ASSERT_EQ(st.launch_order, 2);
    ASSERT_EQ(st.reg_order, 3);
    ASSERT_EQ(st.reg_cmd_id, 42ULL);
    ASSERT_EQ(st.reg_arg_idx, 9u);
    ASSERT_TRUE(st.reg_val_ptr == &patched_pos0);
  }

  // 2. Null or inactive patcher: calls launch only, skips patcher hooks.
  {
    MockPatcherState st{};
    auto r1 = seq::qsa_compact_split_with_mut_pos0(nullptr, launch_cb, &st);
    ASSERT_TRUE(r1.ok());
    ASSERT_EQ(st.next_id_order, 0);
    ASSERT_EQ(st.launch_order, 1);
    ASSERT_EQ(st.reg_order, 0);

    MockPatcherState st2{};
    arcjet::xe::XeMutableU32Patcher inactive{};
    ASSERT_TRUE(!inactive.active());
    auto r2 = seq::qsa_compact_split_with_mut_pos0(&inactive, launch_cb, &st2);
    ASSERT_TRUE(r2.ok());
    ASSERT_EQ(st2.next_id_order, 0);
    ASSERT_EQ(st2.launch_order, 1);
    ASSERT_EQ(st2.reg_order, 0);
  }

  // 3. Error short-circuiting: next_cmd_id error skips launch & register; launch error skips reg.
  {
    MockPatcherState st{};
    st.fail_next_id = true;
    uint32_t patched_pos0 = 0u;
    arcjet::xe::XeMutableU32Patcher patcher{&st, next_id_cb, reg_u32_cb, &patched_pos0};
    auto r = seq::qsa_compact_split_with_mut_pos0(&patcher, launch_cb, &st);
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(st.next_id_order, 1);
    ASSERT_EQ(st.launch_order, 0);
    ASSERT_EQ(st.reg_order, 0);
  }
  {
    MockPatcherState st{};
    st.fail_launch = true;
    uint32_t patched_pos0 = 0u;
    arcjet::xe::XeMutableU32Patcher patcher{&st, next_id_cb, reg_u32_cb, &patched_pos0};
    auto r = seq::qsa_compact_split_with_mut_pos0(&patcher, launch_cb, &st);
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(st.next_id_order, 1);
    ASSERT_EQ(st.launch_order, 2);
    ASSERT_EQ(st.reg_order, 0);
  }
  {
    MockPatcherState st{};
    st.fail_reg = true;
    uint32_t patched_pos0 = 0u;
    arcjet::xe::XeMutableU32Patcher patcher{&st, next_id_cb, reg_u32_cb, &patched_pos0};
    auto r = seq::qsa_compact_split_with_mut_pos0(&patcher, launch_cb, &st);
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(st.reg_order, 3);
  }
  // Null launch_fn -> INVALID_ARGUMENT.
  ASSERT_EQ(static_cast<int>(seq::qsa_compact_split_with_mut_pos0(nullptr, nullptr, nullptr).error()),
            static_cast<int>(arcjet::ErrorCode::INVALID_ARGUMENT));
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
