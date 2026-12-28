// Ticket 14 (MTP rollback without replay) -- host-side tests of PRODUCTION code.
//
// WHAT THIS EXERCISES (code the engine actually runs):
//   * parse_mtp_rollback_mode() (src/models/qwen4_35b_a3b/mtp_runner.cpp) -- the ARCJET_MTP_ROLLBACK
//     parser called by Qwen4MtpRunner::init(), including the default-is-replay rule and the hard
//     error on unknown spellings;
//   * xe::seq::deltanet_tape_supported() / deltanet_recurrent_pingpong_supported()
//     (src/kernels/xe/seq/xe_seq_dispatch.cpp) -- the shape gate init() uses to decide whether tape
//     mode is eligible, checked against the real Qwen4 shape and the mini-model shapes;
//   * the byte budget the ticket quotes (S, tape, rings, replay snapshot), recomputed from
//     `Qwen4Config` so the numbers in the ticket cannot drift away from the model dimensions.
//
// WHAT IS NOT HERE (and where it lives):
//   * the kernels' arithmetic -- tests/xe_seq/test_deltanet_tape_cl_emu.cpp runs the production
//     kernel text on the CPU; tests/xe_seq/test_xe_seq.cpp runs it on the GPU (NAS only);
//   * the swap / parity / mutable-argument plumbing, normalize_recurrent_state(), the pre-recorded
//     verify + rollback graphs, the sampled path -- tests/mtp/test_gpu_mtp_e2e.cpp (NAS only).

#include "test_harness.h"

#include <cstdint>

#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"
#include "mtp_runner.h"

namespace {

using arcjet::Qwen4Config;
using arcjet::models::qwen4::MtpRollbackMode;
using arcjet::models::qwen4::parse_mtp_rollback_mode;
using arcjet::models::qwen4::Qwen4MtpRunner;

constexpr uint64_t kMiB = 1024ULL * 1024ULL;

uint32_t count_deltanet_layers() {
  uint32_t n = 0;
  for (uint32_t l = 0; l < Qwen4Config::num_hidden_layers; ++l) {
    if (Qwen4Config::is_deltanet_layer(l)) ++n;
  }
  return n;
}

}  // namespace

// The production parser must default to the tape (deploy #5), accept the obvious
// spellings, and reject everything else instead of silently defaulting (the pre-fix code compared
// against "replay" exactly, so Replay / REPLAY / 1 silently selected the never-compiled tape path).
ARCJET_TEST(mtp_t14_env_parser_defaults_to_tape_and_rejects_unknown) {
  auto unset = parse_mtp_rollback_mode(nullptr);
  ASSERT_TRUE(unset.ok());
  ASSERT_TRUE(unset.value() == MtpRollbackMode::kPingPongTape);

  for (const char* v : {"replay", "REPLAY", "0", "off"}) {
    auto r = parse_mtp_rollback_mode(v);
    ASSERT_TRUE(r.ok());
    ASSERT_TRUE(r.value() == MtpRollbackMode::kReplaySnapshot);
  }
  for (const char* v : {"tape", "TAPE", "1", "on"}) {
    auto r = parse_mtp_rollback_mode(v);
    ASSERT_TRUE(r.ok());
    ASSERT_TRUE(r.value() == MtpRollbackMode::kPingPongTape);
  }
  for (const char* v : {"Replay", "Tape", "2", "", "yes", "replay ", " tape"}) {
    auto r = parse_mtp_rollback_mode(v);
    ASSERT_TRUE(!r.ok());
    ASSERT_TRUE(r.error() == arcjet::ErrorCode::INVALID_ARGUMENT);
    ASSERT_TRUE(!r.message().empty());
  }
}

// The production gate must accept every M the runner can verify (K + 1, K in 1..4) for the real
// Qwen4 head shape, and must reject shapes the float4 kernels cannot serve. The mini-model shape
// of tests/mtp/test_gpu_mtp_e2e.cpp (head_v_dim = 32) is rejected on purpose: a tape request there
// silently runs replay, which is why the GPU e2e test uses head_v_dim = 64 and asserts the
// effective mode.
ARCJET_TEST(mtp_t14_shape_gate_matches_real_and_mini_shapes) {
  using arcjet::xe::seq::deltanet_recurrent_pingpong_supported;
  using arcjet::xe::seq::deltanet_tape_supported;
  using arcjet::xe::seq::kDeltaNetTapeMaxRows;

  static_assert(Qwen4MtpRunner::kMaxVerifyM <= kDeltaNetTapeMaxRows,
                "tape depth must cover narrow verify batch (K_max + 1)");
  static_assert(kDeltaNetTapeMaxRows == 16u,
                "Ticket 45a bumps kDeltaNetTapeMaxRows to 16u for TreeWY B <= 16");

  for (uint32_t M = 1; M <= kDeltaNetTapeMaxRows; ++M) {
    ASSERT_TRUE(deltanet_tape_supported(M, Qwen4Config::deltanet_head_k_dim,
                                        Qwen4Config::deltanet_head_v_dim));
    ASSERT_TRUE(deltanet_recurrent_pingpong_supported(M, Qwen4Config::deltanet_head_k_dim,
                                                      Qwen4Config::deltanet_head_v_dim));
  }
  // Mini e2e shapes: 32/64 (accepted), 32/32 (rejected: v-dim tile is 64 columns).
  ASSERT_TRUE(deltanet_tape_supported(5u, 32u, 64u));
  ASSERT_TRUE(!deltanet_tape_supported(5u, 32u, 32u));
  // T = 0, one row more than the tape holds, head_k_dim > 128, head_v_dim not a multiple of 64.
  ASSERT_TRUE(!deltanet_tape_supported(0u, 128u, 128u));
  ASSERT_TRUE(!deltanet_tape_supported(kDeltaNetTapeMaxRows + 1u, 128u, 128u));
  ASSERT_TRUE(!deltanet_tape_supported(5u, 256u, 128u));
  ASSERT_TRUE(!deltanet_tape_supported(5u, 128u, 96u));
  // The old ping-pong gate still admits longer T (it is only the tape that is capped).
  ASSERT_TRUE(deltanet_recurrent_pingpong_supported(31u, 128u, 128u));
  ASSERT_TRUE(!deltanet_recurrent_pingpong_supported(32u, 128u, 128u));
}

// Recompute the byte budget quoted in the ticket from the model dimensions (per verify step,
// 35B-A3B, K = 3 -> M = 4 rows).
ARCJET_TEST(mtp_t14_byte_budget_from_model_dimensions) {
  const uint64_t dn_layers = count_deltanet_layers();
  ASSERT_EQ(dn_layers, 30u);

  // DeltaNet S: heads * k_dim * v_dim * 4 B per layer.
  const uint64_t s_layer = static_cast<uint64_t>(Qwen4Config::deltanet_num_v_heads) *
                           Qwen4Config::deltanet_head_k_dim * Qwen4Config::deltanet_head_v_dim *
                           4ULL;
  ASSERT_EQ(s_layer, 2ULL * kMiB);
  const uint64_t s_all = s_layer * dn_layers;
  ASSERT_EQ(s_all, 60ULL * kMiB);

  // conv1d ring (3 taps x channels) per layer + Engram ring (9 rows x flat) once.
  const uint64_t conv_ch = 2ULL * Qwen4Config::deltanet_num_k_heads * Qwen4Config::deltanet_head_k_dim +
                           static_cast<uint64_t>(Qwen4Config::deltanet_num_v_heads) *
                               Qwen4Config::deltanet_head_v_dim;
  ASSERT_EQ(conv_ch, 8192ULL);
  const uint64_t conv_layer = 3ULL * conv_ch * 4ULL;
  ASSERT_EQ(conv_layer, 96ULL * 1024ULL);
  const uint64_t flat = static_cast<uint64_t>(Qwen4Config::hc_count) * Qwen4Config::hidden_size;
  const uint64_t eng = 9ULL * flat * 4ULL;
  ASSERT_EQ(eng, 288ULL * 1024ULL);
  const uint64_t rings = conv_layer * dn_layers + eng;
  ASSERT_EQ(rings, 3ULL * kMiB + 96ULL * 1024ULL);  // 3.09375 MiB

  // Replay snapshot = S + rings = 63.09 MiB, copied (read + write) every verify step.
  ASSERT_EQ(s_all + rings, 63ULL * kMiB + 96ULL * 1024ULL);

  // Delta tape: per row per layer, delta = v_dim floats, decay = num_v_heads floats.
  const uint64_t delta_row = static_cast<uint64_t>(Qwen4Config::deltanet_num_v_heads) *
                             Qwen4Config::deltanet_head_v_dim * 4ULL;
  ASSERT_EQ(delta_row, 16ULL * 1024ULL);
  const uint64_t tape_row_layer = delta_row + Qwen4Config::deltanet_num_v_heads * 4ULL;
  const uint64_t tape_row_all = tape_row_layer * dn_layers;
  ASSERT_EQ(tape_row_all, 30ULL * (16384ULL + 128ULL));  // 495,360 B = 0.4724 MiB per verify row
  const uint64_t tape_capacity_narrow = tape_row_all * Qwen4MtpRunner::kMaxVerifyM;  // 5 rows
  ASSERT_EQ(tape_capacity_narrow, 2476800ULL);                                       // 2.362 MiB
  const uint64_t tape_capacity_tree =
      tape_row_all * arcjet::xe::seq::kDeltaNetTapeMaxRows;  // 16 TreeWY rows
  ASSERT_EQ(tape_capacity_tree, 7925760ULL);                 // 7.559 MiB (~7.56 MiB across 30 layers)

  // Written per verify step at K = 3 (M = 4): 4 tape rows = 1.89 MiB; one rewind = S read + S write.
  ASSERT_EQ(tape_row_all * 4ULL, 1981440ULL);
  ASSERT_EQ(2ULL * s_all, 120ULL * kMiB);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
