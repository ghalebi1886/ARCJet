// Ticket 04 (v1.6): Host contract tests for `xe_seq_v16.h` public dispatchers,
// env toggles, shape guards, and multi-WG radix partition planning.

#include "test_harness.h"
#include "xe_seq_v16.h"

#include <cstdlib>

using namespace arcjet;
namespace seq = arcjet::xe::seq;

namespace {

struct ScopedEnv {
  const char* name;
  explicit ScopedEnv(const char* n, const char* val) : name(n) {
    if (val != nullptr) {
      setenv(name, val, 1);
    } else {
      unsetenv(name);
    }
  }
  ~ScopedEnv() { unsetenv(name); }
};

}  // namespace

ARCJET_TEST(v16_seq_env_toggles_and_shape_guards) {
  {
    // v1.6 T07: INT8 verify QSA indexer defaults ON (KLD 0.041365, 128/128 parity);
    // BF16 DeltaNet (KLD 0.0437 > 0.042 gate) and fused HC remain opt-in OFF.
    ScopedEnv e1("ARCJET_DN_STATE_BF16", nullptr);
    ScopedEnv e2("ARCJET_QSA_INDEXER_I8_VERIFY", nullptr);
    ScopedEnv e3("ARCJET_HC_FUSE_MIX_NORM", nullptr);
    ASSERT_TRUE(!seq::deltanet_state_bf16_enabled());
    ASSERT_TRUE(seq::qsa_indexer_i8_verify_enabled());
    ASSERT_TRUE(!seq::hc_mix_norm_fused_enabled());
  }
  {
    ScopedEnv e1("ARCJET_DN_STATE_BF16", "1");
    ScopedEnv e2("ARCJET_QSA_INDEXER_I8_VERIFY", "true");
    ScopedEnv e3("ARCJET_HC_FUSE_MIX_NORM", "ON");
    ASSERT_TRUE(seq::deltanet_state_bf16_enabled());
    ASSERT_TRUE(seq::qsa_indexer_i8_verify_enabled());
    ASSERT_TRUE(seq::hc_mix_norm_fused_enabled());
  }
  {
    ScopedEnv e1("ARCJET_DN_STATE_BF16", "false");
    ScopedEnv e2("ARCJET_QSA_INDEXER_I8_VERIFY", "0");
    ScopedEnv e3("ARCJET_HC_FUSE_MIX_NORM", "off");
    ASSERT_TRUE(!seq::deltanet_state_bf16_enabled());
    ASSERT_TRUE(!seq::qsa_indexer_i8_verify_enabled());
    ASSERT_TRUE(!seq::hc_mix_norm_fused_enabled());
  }

  // DeltaNet BF16 shape guards
  ASSERT_TRUE(seq::deltanet_bf16_supported(1u, 128u, 128u));
  ASSERT_TRUE(seq::deltanet_bf16_supported(8u, 128u, 128u));
  ASSERT_TRUE(seq::deltanet_bf16_supported(16u, 64u, 64u));
  ASSERT_TRUE(!seq::deltanet_bf16_supported(0u, 128u, 128u));
  ASSERT_TRUE(!seq::deltanet_bf16_supported(17u, 128u, 128u));
  ASSERT_TRUE(!seq::deltanet_bf16_supported(4u, 129u, 128u));
  ASSERT_TRUE(!seq::deltanet_bf16_supported(4u, 128u, 96u));

  // Multi-WG radix partition planning across 2K, 16K, 64K, 200K + reg_mut safety
  ASSERT_EQ(seq::qsa_radix_choose_partitions(2048u, 4u, 4u, 2048u), 1u);
  ASSERT_EQ(seq::qsa_radix_choose_partitions(16384u, 4u, 4u, 2048u), 8u);
  ASSERT_EQ(seq::qsa_radix_choose_partitions(65536u, 4u, 4u, 2048u), 16u);
  ASSERT_EQ(seq::qsa_radix_choose_partitions(200000u, 8u, 4u, 2048u), 16u);
  ASSERT_EQ(seq::qsa_radix_effective_partitions(0u, 4u, 4u, 2048u, 0u, /*reg_mut=*/true), 16u);
  ASSERT_EQ(seq::qsa_radix_effective_partitions(0u, 4u, 4u, 2048u, 0u, /*reg_mut=*/false), 1u);
  ASSERT_EQ(seq::qsa_radix_effective_partitions(0u, 4u, 4u, 2048u, 8u, /*reg_mut=*/true), 8u);

  // HC mix + RMSNorm float4 fast-path guard
  ASSERT_TRUE(seq::hc_mix_collapse_rms_norm_f4_eligible(2048u, 4u));
  ASSERT_TRUE(seq::hc_mix_collapse_rms_norm_f4_eligible(64u, 4u));
  ASSERT_TRUE(!seq::hc_mix_collapse_rms_norm_f4_eligible(70u, 4u));
  ASSERT_TRUE(!seq::hc_mix_collapse_rms_norm_f4_eligible(4096u, 4u));
  ASSERT_TRUE(!seq::hc_mix_collapse_rms_norm_f4_eligible(2048u, 0u));
}

ARCJET_TEST(v16_radix_long_context_gate_and_scratch_bounds) {
  // Long-context gate: radix_active = enabled && pos >= 32768.
  ASSERT_TRUE(!seq::qsa_radix_long_context_active(true, 32767u));
  ASSERT_TRUE(seq::qsa_radix_long_context_active(true, 32768u));
  ASSERT_TRUE(seq::qsa_radix_long_context_active(true, 200000u));
  ASSERT_TRUE(!seq::qsa_radix_long_context_active(false, 65536u));

  // Prefill/partitioned selector is only eligible for T <= 16 at long context.
  ASSERT_TRUE(seq::qsa_radix_prefill_partitioned_enabled(true, 32752u, 16u));
  ASSERT_TRUE(!seq::qsa_radix_prefill_partitioned_enabled(true, 32751u, 16u));
  ASSERT_TRUE(!seq::qsa_radix_prefill_partitioned_enabled(true, 65536u, 17u));
  ASSERT_TRUE(!seq::qsa_radix_prefill_partitioned_enabled(true, 65536u, 512u));
  ASSERT_TRUE(!seq::qsa_radix_prefill_partitioned_enabled(true, 65536u, 0u));
  ASSERT_TRUE(!seq::qsa_radix_prefill_partitioned_enabled(false, 65536u, 16u));

  // Pre-sized scratch covers T=16, P=16 (~2 MiB) and rejects T=17 (post-init never reallocates).
  ASSERT_TRUE(seq::qsa_radix_scratch_bytes(16u, 16u) <= seq::qsa_radix_preallocated_bytes());
  ASSERT_TRUE(seq::qsa_radix_scratch_bytes(17u, 16u) > seq::qsa_radix_preallocated_bytes());
  ASSERT_EQ(seq::qsa_radix_scratch_bytes(0u, 16u), 0u);
  ASSERT_EQ(seq::qsa_radix_scratch_bytes(16u, 0u), 0u);
}

#ifndef ARCJET_ENABLE_GPU
ARCJET_TEST(v16_seq_dispatchers_return_unsupported_when_gpu_disabled) {
  arcjet::xe::XeExecContext exec{};

  ASSERT_EQ(static_cast<int>(
                seq::deltanet_bf16_convert_from_f32(exec, nullptr, nullptr, 16u).error()),
            static_cast<int>(ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(
                seq::deltanet_bf16_convert_to_f32(exec, nullptr, nullptr, 16u).error()),
            static_cast<int>(ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(seq::deltanet_bf16_decode(exec, nullptr, nullptr, nullptr, nullptr,
                                                       nullptr, nullptr, nullptr, 16u, 128u, 32u,
                                                       128u)
                                 .error()),
            static_cast<int>(ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(seq::deltanet_bf16_verify_pingpong(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, 0u, nullptr, 4u, 16u, 128u, 32u, 128u)
                                 .error()),
            static_cast<int>(ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(seq::deltanet_bf16_tape_replay_batch(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0ul,
                                 0ul, 0ul, 0ul, 0u, 0u, 4u, 30u, 16u, 128u, 32u, 128u)
                                 .error()),
            static_cast<int>(ErrorCode::UNSUPPORTED));

  ASSERT_EQ(static_cast<int>(seq::qsa_indexer_update_i8(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, nullptr, 0u, 1u, 4u, 128u, 64u, 1e7f)
                                 .error()),
            static_cast<int>(ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(seq::qsa_indexer_scores_i8_verify(
                                 exec, nullptr, nullptr, nullptr, nullptr, 65536u, 4u, 4u, 128u)
                                 .error()),
            static_cast<int>(ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(seq::qsa_indexer_select_compact_partitioned(
                                 exec, nullptr, nullptr, nullptr, 65536u, 4u, 4u, 2048u, 0u,
                                 nullptr, nullptr, 0u)
                                 .error()),
            static_cast<int>(ErrorCode::UNSUPPORTED));

  ASSERT_EQ(static_cast<int>(seq::hc_mix_collapse_rms_norm(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, 4u, 4u, 2048u, 1e-6f, true)
                                 .error()),
            static_cast<int>(ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(seq::hc_mix_collapse_q8(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, 4u, 4u, 2048u)
                                 .error()),
            static_cast<int>(ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(seq::hc_combine_rms_norm(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, 4u, 4u, 2048u)
                                 .error()),
            static_cast<int>(ErrorCode::UNSUPPORTED));
  ASSERT_EQ(static_cast<int>(seq::shared_gate_hc_combine_rms_norm(
                                 exec, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, 4u, 4u, 2048u)
                                 .error()),
            static_cast<int>(ErrorCode::UNSUPPORTED));
}
#endif

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
