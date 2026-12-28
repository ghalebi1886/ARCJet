// Ticket 04 (v1.6): Multi-threaded OpenCL-C-as-C++ CPU emulation & oracle parity tests
// for the three Wave 1 sequence kernel upgrades in `src/kernels/xe/seq/`:
//   Slice 1: BF16 Gated DeltaNet decode, M=2..8 verify tape-capture, and 30-layer batch replay/commit
//   Slice 2: Incremental INT8 QSA Indexer append, M=1..8 query-shared INT8 scoring,
//            and multi-WG partitioned histogram radix top-512 selector
//   Slice 3: Fused M=1..8 4-stream Hyper-Connection mix + RMSNorm (+ optional Q8 quant)

#include "arcjet/cpu_ops.h"
#include "cl_xmx_cpu_shim.h"
#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

// Supplement cl_xmx_cpu_shim.h with int sub_group_reduce_add (used by INT8 dp4a indexer).
inline int sub_group_reduce_add(int v) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n = cl_xmx::g_wg->sg_sz;
  cl_xmx::g_wg->slots[sg][lane].u64 = static_cast<uint64_t>(static_cast<uint32_t>(v));
  cl_xmx::g_wg->sg_barriers[sg].wait();
  int acc = 0;
  for (uint i = 0; i < n; ++i) {
    acc += static_cast<int>(static_cast<uint32_t>(cl_xmx::g_wg->slots[sg][i].u64));
  }
  cl_xmx::g_wg->sg_barriers[sg].wait();
  return acc;
}

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

#include "deltanet_bf16_kernels.inc"

// Helpers expected by extracted qsa_fused.cl kernels (identical to qsa_fused.cl top-of-file)
inline ushort f32_to_u16(float f) { return as_ushort(half(f)); }
inline void rope_neox_pair(float x0, float x1, uint j, uint rotary_dim, uint pos,
                           float rope_theta, float* o0, float* o1) {
  const float exp_arg = -2.0f * static_cast<float>(j) / static_cast<float>(rotary_dim);
  const float freq = std::pow(rope_theta, exp_arg);
  const float angle = static_cast<float>(pos) * freq;
  const float c = std::cos(angle);
  const float s = std::sin(angle);
  *o0 = std::fma(x0, c, -x1 * s);
  *o1 = std::fma(x0, s, x1 * c);
}
inline uint paged_kv_row(uint pos, const uint* page_table, uint pt_offset) {
  if (page_table == nullptr) return pos;
  return (page_table[pt_offset + (pos >> 6)] << 6) | (pos & 63u);
}
inline uint paged_pool_row(uint pool, const uint* page_table, uint pt_offset) {
  if (page_table == nullptr) return pool;
  return (page_table[pt_offset + (pool >> 4)] << 4) | (pool & 15u);
}
inline uint float_to_sortable_u32(float f) {
  const uint bits = as_uint(f + 0.0f);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}
inline int qsa_dp4a_s8x4(uint a, uint b, int acc) {
  const char4 ca = as_char4(a);
  const char4 cb = as_char4(b);
  acc += static_cast<int>(ca.x) * static_cast<int>(cb.x);
  acc += static_cast<int>(ca.y) * static_cast<int>(cb.y);
  acc += static_cast<int>(ca.z) * static_cast<int>(cb.z);
  acc += static_cast<int>(ca.w) * static_cast<int>(cb.w);
  return acc;
}
#include "qsa_v16_kernels.inc"
#include "hc_v16_kernels.inc"

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace {

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = static_cast<double>(a[i]);
    const double y = static_cast<double>(b[i]);
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  if (na == 0.0 || nb == 0.0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

bool bit_eq_u16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(uint16_t)) == 0;
}

bool bit_eq_f32(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

float bits_to_f32(uint32_t u) {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

uint32_t f32_to_bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

}  // namespace

// ============================================================================
// Slice 1 Tests: BF16 Gated DeltaNet Recurrent State
// ============================================================================

ARCJET_TEST(v16_bf16_rne_exact_rounding_and_edges) {
  // Exact zero & negative zero
  ASSERT_EQ(f32_to_bf16_rne(0.0f), uint16_t{0x0000u});
  ASSERT_EQ(f32_to_bf16_rne(-0.0f), uint16_t{0x8000u});
  ASSERT_EQ(f32_to_bits(bf16_to_f32(0x0000u)), 0x00000000u);
  ASSERT_EQ(f32_to_bits(bf16_to_f32(0x8000u)), 0x80000000u);

  // Ties-to-even (positive & negative)
  ASSERT_EQ(f32_to_bf16_rne(bits_to_f32(0x3F808000u)), uint16_t{0x3F80u});  // even tie -> stay
  ASSERT_EQ(f32_to_bf16_rne(bits_to_f32(0x3F808001u)), uint16_t{0x3F81u});  // > half -> up
  ASSERT_EQ(f32_to_bf16_rne(bits_to_f32(0x3F818000u)), uint16_t{0x3F82u});  // odd tie -> even
  ASSERT_EQ(f32_to_bf16_rne(bits_to_f32(0xBF808000u)), uint16_t{0xBF80u});  // -even tie -> stay
  ASSERT_EQ(f32_to_bf16_rne(bits_to_f32(0xBF818000u)), uint16_t{0xBF82u});  // -odd tie -> even

  // Infinities, overflow, and NaN
  ASSERT_EQ(f32_to_bf16_rne(bits_to_f32(0x7F800000u)), uint16_t{0x7F80u});  // +Inf
  ASSERT_EQ(f32_to_bf16_rne(bits_to_f32(0xFF800000u)), uint16_t{0xFF80u});  // -Inf
  ASSERT_EQ(f32_to_bf16_rne(bits_to_f32(0x7F7FFFFFu)), uint16_t{0x7F80u});  // max f32 -> +Inf
  const uint16_t qnan = f32_to_bf16_rne(bits_to_f32(0x7F800001u));          // sNaN -> qNaN
  ASSERT_TRUE((qnan & 0x7FFFu) > 0x7F80u);

  // Packed pair round-trip
  const float2 p(1.5f, -2.25f);
  const uint packed = f32x2_to_bf16x2_rne(p);
  const float2 back = bf16x2_to_f32x2(packed);
  ASSERT_NEAR(back.x, 1.5f, 0.0f);
  ASSERT_NEAR(back.y, -2.25f, 0.0f);
}

ARCJET_TEST(v16_deltanet_bf16_30_layer_stacked_parity_and_bit_exact_replay) {
  constexpr uint32_t NUM_LAYERS = 30u;
  constexpr uint32_t M = 8u;
  constexpr uint32_t HK = 2u;
  constexpr uint32_t HV = 4u;
  constexpr uint32_t DK = 128u;
  constexpr uint32_t DV = 128u;
  constexpr uint32_t KDIM = HK * DK;
  constexpr uint32_t VDIM = HV * DV;
  constexpr size_t STATE_ELEMS = static_cast<size_t>(HV) * DK * DV;
  constexpr uint32_t TILES_PER_HEAD = DV / 64u;
  constexpr uint32_t WGS_PER_LAYER = HV * TILES_PER_HEAD;

  std::mt19937 rng(20260401u);
  std::uniform_real_distribution<float> u_qk(-0.5f, 0.5f);
  std::uniform_real_distribution<float> u_v(-0.8f, 0.8f);
  std::uniform_real_distribution<float> u_gd(-0.35f, -0.02f);
  std::uniform_real_distribution<float> u_beta(0.08f, 0.85f);
  std::uniform_real_distribution<float> u_s(-0.4f, 0.4f);

  // Per-layer initial FP32 states and BF16-converted states
  std::vector<float> fp32_states(static_cast<size_t>(NUM_LAYERS) * STATE_ELEMS);
  for (auto& x : fp32_states) x = u_s(rng);

  std::vector<uint16_t> bf16_state_a(static_cast<size_t>(NUM_LAYERS) * STATE_ELEMS, 0u);
  {
    const uint32_t total = static_cast<uint32_t>(bf16_state_a.size());
    cl_xmx::launch_nd((total + 255u) / 256u, 1u, 256u, 16u, [&] {
      deltanet_bf16_convert_from_f32_kernel(fp32_states.data(), bf16_state_a.data(), total);
    });
  }
  const std::vector<uint16_t> bf16_state_a_orig = bf16_state_a;
  std::vector<uint16_t> bf16_state_b(bf16_state_a.size(), 0xBEEFu);

  // Round-trip conversion check
  {
    std::vector<float> rt(256u, 0.0f);
    cl_xmx::launch_nd(1u, 1u, 256u, 16u, [&] {
      deltanet_bf16_convert_to_f32_kernel(bf16_state_a.data(), rt.data(), 256u);
    });
    for (uint32_t i = 0; i < 256u; ++i) {
      ASSERT_EQ(f32_to_bits(rt[i]), static_cast<uint32_t>(bf16_state_a[i]) << 16);
    }
  }

  // Generate 30 layers of inputs; chain each layer's residual output into the next layer's v
  // so numerical error accumulates realistically across all 30 stacked Gated DeltaNet layers.
  std::vector<float> all_q(static_cast<size_t>(NUM_LAYERS) * M * KDIM);
  std::vector<float> all_k(static_cast<size_t>(NUM_LAYERS) * M * KDIM);
  std::vector<float> all_v_base(static_cast<size_t>(NUM_LAYERS) * M * VDIM);
  std::vector<float> all_gd(static_cast<size_t>(NUM_LAYERS) * M * HV);
  std::vector<float> all_beta(static_cast<size_t>(NUM_LAYERS) * M * HV);
  for (auto& x : all_q) x = u_qk(rng);
  for (auto& x : all_k) x = u_qk(rng);
  for (auto& x : all_v_base) x = u_v(rng);
  for (auto& x : all_gd) x = u_gd(rng);
  for (auto& x : all_beta) x = u_beta(rng);

  for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
    for (uint32_t t = 0; t < M; ++t) {
      float* qt = all_q.data() + (static_cast<size_t>(l) * M + t) * KDIM;
      float* kt = all_k.data() + (static_cast<size_t>(l) * M + t) * KDIM;
      arcjet::cpu::gdn_l2_norm(qt, qt, HK, DK, 1e-6f);
      arcjet::cpu::gdn_l2_norm(kt, kt, HK, DK, 1e-6f);
    }
  }

  // 1) Stacked 30-layer FP32 oracle vs 30-layer BF16 verify ping-pong tape-capture
  std::vector<float> fp32_hidden(static_cast<size_t>(M) * VDIM, 0.0f);
  std::vector<float> bf16_hidden(static_cast<size_t>(M) * VDIM, 0.0f);
  std::vector<float> all_v_bf16(static_cast<size_t>(NUM_LAYERS) * M * VDIM);
  std::vector<float> tape_delta(static_cast<size_t>(NUM_LAYERS) * M * VDIM, 0.0f);
  std::vector<float> tape_decay(static_cast<size_t>(NUM_LAYERS) * M * HV, 0.0f);
  std::vector<float> scratch_dv(DV, 0.0f);

  std::vector<float> fp32_states_run = fp32_states;

  for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
    const float* ql = all_q.data() + static_cast<size_t>(l) * M * KDIM;
    const float* kl = all_k.data() + static_cast<size_t>(l) * M * KDIM;
    const float* gdl = all_gd.data() + static_cast<size_t>(l) * M * HV;
    const float* bl = all_beta.data() + static_cast<size_t>(l) * M * HV;
    const float* vbase = all_v_base.data() + static_cast<size_t>(l) * M * VDIM;

    std::vector<float> v_fp32(static_cast<size_t>(M) * VDIM);
    float* v_bf16_l = all_v_bf16.data() + static_cast<size_t>(l) * M * VDIM;
    for (size_t i = 0; i < v_fp32.size(); ++i) {
      v_fp32[i] = 0.85f * vbase[i] + 0.15f * fp32_hidden[i];
      v_bf16_l[i] = 0.85f * vbase[i] + 0.15f * bf16_hidden[i];
    }

    // FP32 CPU oracle
    std::vector<float> out_fp32(static_cast<size_t>(M) * VDIM, 0.0f);
    arcjet::cpu::deltanet_recurrent(
        ql, kl, v_fp32.data(), gdl, bl,
        fp32_states_run.data() + static_cast<size_t>(l) * STATE_ELEMS,
        out_fp32.data(), scratch_dv.data(), M, HK, DK, HV, DV);

    // BF16 verify ping-pong tape-capture (swap = 0: read A, write B)
    std::vector<float> out_bf16(static_cast<size_t>(M) * VDIM, 0.0f);
    uint16_t* sa_l = bf16_state_a.data() + static_cast<size_t>(l) * STATE_ELEMS;
    uint16_t* sb_l = bf16_state_b.data() + static_cast<size_t>(l) * STATE_ELEMS;
    float* td_l = tape_delta.data() + static_cast<size_t>(l) * M * VDIM;
    float* tc_l = tape_decay.data() + static_cast<size_t>(l) * M * HV;

    cl_xmx::launch_nd(WGS_PER_LAYER, 1u, 64u, 16u, [&] {
      deltanet_bf16_verify_pingpong_kernel(
          ql, kl, v_bf16_l, gdl, bl, sa_l, sb_l, /*swap=*/0u, out_bf16.data(),
          M, HK, DK, HV, DV, td_l, tc_l);
    });

    // Residual accumulation into next layer
    for (size_t i = 0; i < fp32_hidden.size(); ++i) {
      fp32_hidden[i] += out_fp32[i];
      bf16_hidden[i] += out_bf16[i];
    }
  }

  // Verify S_pre (state A) is 100% untouched across all 30 layers!
  ASSERT_TRUE(bit_eq_u16(bf16_state_a, bf16_state_a_orig));

  // Verify 30-layer stacked cosine similarity >= 0.9998 vs FP32 oracle!
  const double cos30 = cosine_sim(fp32_hidden, bf16_hidden);
  ASSERT_TRUE(cos30 >= 0.9998);

  // 2) Sequential M=1 BF16 decode step-by-step across ALL 30 layers for rows 0..M-1:
  //    Capture intermediate BF16 state at EVERY token boundary j = 0..M-1 and verify:
  //    (a) M=8 verify outputs are bit-identical to 8 sequential M=1 decode steps,
  //    (b) M=8 verify final state B is bit-identical to M=1 decode state after 8 steps,
  //    (c) Single-dispatch 30-layer batch tape-replay for every prefix c in {1, 2, 3, 5, 7, 8}
  //        is 100% BIT-IDENTICAL to the sequential M=1 decode state after c steps!
  std::vector<uint16_t> seq_states = bf16_state_a_orig;
  std::vector<std::vector<uint16_t>> expected_prefix_states(M);

  for (uint32_t t = 0; t < M; ++t) {
    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
      const float* qt = all_q.data() + (static_cast<size_t>(l) * M + t) * KDIM;
      const float* kt = all_k.data() + (static_cast<size_t>(l) * M + t) * KDIM;
      const float* vt = all_v_bf16.data() + (static_cast<size_t>(l) * M + t) * VDIM;
      const float* gdt = all_gd.data() + (static_cast<size_t>(l) * M + t) * HV;
      const float* bt = all_beta.data() + (static_cast<size_t>(l) * M + t) * HV;
      uint16_t* st_l = seq_states.data() + static_cast<size_t>(l) * STATE_ELEMS;
      std::vector<float> out_dec(VDIM, 0.0f);

      cl_xmx::launch_nd(WGS_PER_LAYER, 1u, 32u, 16u, [&] {
        deltanet_bf16_decode_kernel(qt, kt, vt, gdt, bt, st_l, out_dec.data(), HK, DK, HV, DV);
      });
    }
    expected_prefix_states[t] = seq_states;
  }

  // Final verify state B must be bit-identical to 8 sequential M=1 BF16 decode steps!
  ASSERT_TRUE(bit_eq_u16(bf16_state_b, expected_prefix_states[M - 1u]));

  // Test single-dispatch 30-layer batch tape-replay (out-of-place uniform stride) for c in {1,2,3,5,7,8}
  for (uint32_t c : {1u, 2u, 3u, 5u, 7u, 8u}) {
    std::vector<uint16_t> replay_dst(bf16_state_a_orig.size(), 0xDEADu);
    cl_xmx::launch_nd(NUM_LAYERS * WGS_PER_LAYER, 1u, 64u, 16u, [&] {
      deltanet_bf16_tape_replay_batch_kernel(
          all_k.data(),
          tape_delta.data(),
          tape_decay.data(),
          bf16_state_a.data(),
          replay_dst.data(),
          /*layer_offsets_elems=*/nullptr,
          /*k_layer_stride=*/static_cast<ulong>(M) * KDIM,
          /*tape_delta_layer_stride=*/static_cast<ulong>(M) * VDIM,
          /*tape_decay_layer_stride=*/static_cast<ulong>(M) * HV,
          /*state_layer_stride=*/static_cast<ulong>(STATE_ELEMS),
          /*swap=*/0u,
          /*in_place=*/0u,
          /*commit_n=*/c,
          /*num_layers=*/NUM_LAYERS,
          HK, DK, HV, DV);
    });
    ASSERT_TRUE(bit_eq_u16(replay_dst, expected_prefix_states[c - 1u]));
  }

  // Test single-dispatch 30-layer batch IN-PLACE commit with explicit per-layer offset table
  // (using reverse layer order in offset table to verify non-uniform arena addressing!)
  {
    constexpr uint32_t C_COMMIT = 4u;
    std::vector<uint16_t> inplace_states = bf16_state_a_orig;
    std::vector<ulong> layer_offsets(static_cast<size_t>(NUM_LAYERS) * 5u, 0ul);
    for (uint32_t i = 0; i < NUM_LAYERS; ++i) {
      const uint32_t l = NUM_LAYERS - 1u - i;
      layer_offsets[static_cast<size_t>(i) * 5u + 0u] = static_cast<ulong>(l) * M * KDIM;
      layer_offsets[static_cast<size_t>(i) * 5u + 1u] = static_cast<ulong>(l) * M * VDIM;
      layer_offsets[static_cast<size_t>(i) * 5u + 2u] = static_cast<ulong>(l) * M * HV;
      layer_offsets[static_cast<size_t>(i) * 5u + 3u] = static_cast<ulong>(l) * STATE_ELEMS;
      layer_offsets[static_cast<size_t>(i) * 5u + 4u] = static_cast<ulong>(l) * STATE_ELEMS;
    }
    cl_xmx::launch_nd(NUM_LAYERS * WGS_PER_LAYER, 1u, 64u, 16u, [&] {
      deltanet_bf16_tape_replay_batch_kernel(
          all_k.data(),
          tape_delta.data(),
          tape_decay.data(),
          inplace_states.data(),
          nullptr,
          layer_offsets.data(),
          0ul, 0ul, 0ul, 0ul,
          /*swap=*/0u,
          /*in_place=*/1u,
          /*commit_n=*/C_COMMIT,
          /*num_layers=*/NUM_LAYERS,
          HK, DK, HV, DV);
    });
    ASSERT_TRUE(bit_eq_u16(inplace_states, expected_prefix_states[C_COMMIT - 1u]));
  }

  // Also verify M=1 decode output matches M=8 verify output bit-for-bit on layer 0!
  {
    std::vector<uint16_t> s_dec(bf16_state_a_orig.begin(),
                                bf16_state_a_orig.begin() + static_cast<ptrdiff_t>(STATE_ELEMS));
    std::vector<float> out_seq(static_cast<size_t>(M) * VDIM, 0.0f);
    for (uint32_t t = 0; t < M; ++t) {
      cl_xmx::launch_nd(WGS_PER_LAYER, 1u, 32u, 16u, [&] {
        deltanet_bf16_decode_kernel(
            all_q.data() + static_cast<size_t>(t) * KDIM,
            all_k.data() + static_cast<size_t>(t) * KDIM,
            all_v_bf16.data() + static_cast<size_t>(t) * VDIM,
            all_gd.data() + static_cast<size_t>(t) * HV,
            all_beta.data() + static_cast<size_t>(t) * HV,
            s_dec.data(),
            out_seq.data() + static_cast<size_t>(t) * VDIM,
            HK, DK, HV, DV);
      });
    }
    std::vector<uint16_t> s_ver_a(bf16_state_a_orig.begin(),
                                  bf16_state_a_orig.begin() + static_cast<ptrdiff_t>(STATE_ELEMS));
    std::vector<uint16_t> s_ver_b(STATE_ELEMS, 0u);
    std::vector<float> out_ver(static_cast<size_t>(M) * VDIM, 0.0f);
    cl_xmx::launch_nd(WGS_PER_LAYER, 1u, 64u, 16u, [&] {
      deltanet_bf16_verify_pingpong_kernel(
          all_q.data(), all_k.data(), all_v_bf16.data(), all_gd.data(), all_beta.data(),
          s_ver_a.data(), s_ver_b.data(), /*swap=*/0u, out_ver.data(),
          M, HK, DK, HV, DV, nullptr, nullptr);
    });
    ASSERT_TRUE(bit_eq_f32(out_ver, out_seq));
    ASSERT_TRUE(bit_eq_u16(s_ver_b, s_dec));
  }
}

ARCJET_TEST(v16_deltanet_bf16_commit_n_zero_pingpong_and_inplace) {
  constexpr uint32_t NUM_LAYERS = 4u;
  constexpr uint32_t HK = 2u;
  constexpr uint32_t HV = 4u;
  constexpr uint32_t DK = 128u;
  constexpr uint32_t DV = 128u;
  constexpr size_t STATE_ELEMS = static_cast<size_t>(HV) * DK * DV;
  constexpr uint32_t WGS_PER_LAYER = HV * (DV / 64u);

  std::vector<uint16_t> state_a(static_cast<size_t>(NUM_LAYERS) * STATE_ELEMS);
  std::vector<uint16_t> state_b(static_cast<size_t>(NUM_LAYERS) * STATE_ELEMS);
  for (size_t i = 0; i < state_a.size(); ++i) {
    state_a[i] = static_cast<uint16_t>(0x3C00u + (i & 0x03FFu));
    state_b[i] = static_cast<uint16_t>(0xBC00u + ((i * 7u) & 0x03FFu));
  }
  const std::vector<uint16_t> orig_a = state_a;
  const std::vector<uint16_t> orig_b = state_b;

  // Case 1: commit_n == 0, in_place == 0, swap == 0 -> must copy S_pre (A) into S_dst (B)!
  // Tape pointers are intentionally nullptr to prove zero dereference when commit_n == 0.
  cl_xmx::launch_nd(NUM_LAYERS * WGS_PER_LAYER, 1u, 64u, 16u, [&] {
    deltanet_bf16_tape_replay_batch_kernel(
        nullptr, nullptr, nullptr,
        state_a.data(), state_b.data(),
        nullptr, 0ul, 0ul, 0ul, static_cast<ulong>(STATE_ELEMS),
        /*swap=*/0u, /*in_place=*/0u, /*commit_n=*/0u,
        NUM_LAYERS, HK, DK, HV, DV);
  });
  ASSERT_TRUE(bit_eq_u16(state_a, orig_a));
  ASSERT_TRUE(bit_eq_u16(state_b, orig_a));

  // Case 2: commit_n == 0, in_place == 0, swap == 1 -> must copy S_pre (B) into S_dst (A)!
  state_b = orig_b;
  cl_xmx::launch_nd(NUM_LAYERS * WGS_PER_LAYER, 1u, 64u, 16u, [&] {
    deltanet_bf16_tape_replay_batch_kernel(
        nullptr, nullptr, nullptr,
        state_a.data(), state_b.data(),
        nullptr, 0ul, 0ul, 0ul, static_cast<ulong>(STATE_ELEMS),
        /*swap=*/1u, /*in_place=*/0u, /*commit_n=*/0u,
        NUM_LAYERS, HK, DK, HV, DV);
  });
  ASSERT_TRUE(bit_eq_u16(state_b, orig_b));
  ASSERT_TRUE(bit_eq_u16(state_a, orig_b));

  // Case 3: commit_n == 0, in_place == 1 -> must leave authoritative S_pre untouched!
  state_a = orig_a;
  state_b = orig_b;
  cl_xmx::launch_nd(NUM_LAYERS * WGS_PER_LAYER, 1u, 64u, 16u, [&] {
    deltanet_bf16_tape_replay_batch_kernel(
        nullptr, nullptr, nullptr,
        state_a.data(), state_b.data(),
        nullptr, 0ul, 0ul, 0ul, static_cast<ulong>(STATE_ELEMS),
        /*swap=*/0u, /*in_place=*/1u, /*commit_n=*/0u,
        NUM_LAYERS, HK, DK, HV, DV);
  });
  ASSERT_TRUE(bit_eq_u16(state_a, orig_a));
  ASSERT_TRUE(bit_eq_u16(state_b, orig_b));
}

// ============================================================================
// Slice 2 Tests: Incremental INT8 QSA Indexer + M=1..8 Query-Shared Scoring
//                + Multi-WG Partitioned Radix Top-512 (2K, 64K, 200K)
// ============================================================================

ARCJET_TEST(v16_qsa_indexer_i8_incremental_append_and_verify_scoring_parity) {
  constexpr uint32_t NH = 4u;
  constexpr uint32_t HD = 128u;
  constexpr uint32_t ROT = 64u;
  constexpr uint32_t KPOOL = 4u;
  constexpr uint32_t BUDGET = 2048u;
  constexpr float THETA = 1e7f;
  constexpr float EPS = 1e-6f;

  // Test incremental T=1 decode append + M=8 verify append across 520 completed pools (2080 tokens)
  // vs batch qsa_indexer_k_pool_kernel + qsa_indexer_k_pool_i8_kernel!
  constexpr uint32_t BASE_POOLS = 516u;
  constexpr uint32_t ADD_POOLS = 4u;  // 16 tokens: 4 via T=1 decode, 12 via M=4/M=8 append
  constexpr uint32_t TOTAL_POOLS = BASE_POOLS + ADD_POOLS;
  constexpr uint32_t TOTAL_TOKS = TOTAL_POOLS * KPOOL;

  std::mt19937 rng(20260402u);
  std::uniform_real_distribution<float> dist(-1.2f, 1.2f);

  std::vector<float> idx_q_norm(HD, 1.0f);
  std::vector<float> idx_k_norm(HD, 1.0f);
  for (uint32_t d = 0; d < HD; ++d) {
    idx_q_norm[d] = 0.7f + 0.5f * std::sin(0.11f * static_cast<float>(d));
    idx_k_norm[d] = 0.8f + 0.4f * std::cos(0.13f * static_cast<float>(d));
  }

  std::vector<uint16_t> kraw_ref(static_cast<size_t>(TOTAL_TOKS) * HD);
  std::vector<float> kraw_f32(static_cast<size_t>(TOTAL_TOKS) * HD);
  for (size_t i = 0; i < kraw_f32.size(); ++i) {
    kraw_f32[i] = dist(rng);
    kraw_ref[i] = f32_to_u16(kraw_f32[i]);
  }

  // Reference batch build of all TOTAL_POOLS in FP16 -> INT8
  std::vector<uint16_t> kpool_fp16_ref(static_cast<size_t>(TOTAL_POOLS) * HD, 0u);
  std::vector<int8_t> kpool_i8_ref(static_cast<size_t>(TOTAL_POOLS) * HD, 0);
  std::vector<uint16_t> kpool_sc_ref(TOTAL_POOLS, 0u);
  cl_xmx::launch_nd(TOTAL_POOLS, 1u, 64u, 16u, [&] {
    qsa_indexer_k_pool_kernel(kraw_ref.data(), idx_k_norm.data(), kpool_fp16_ref.data(),
                              0u, TOTAL_POOLS, HD, ROT, THETA, KPOOL, EPS);
  });
  cl_xmx::launch_nd(TOTAL_POOLS, 1u, 16u, 16u, [&] {
    qsa_indexer_k_pool_i8_kernel(kpool_fp16_ref.data(), nullptr, 0u,
                                 reinterpret_cast<char*>(kpool_i8_ref.data()),
                                 kpool_sc_ref.data(), 0u, TOTAL_POOLS, HD);
  });

  // Incremental path: copy base pools [0..BASE_POOLS-1], then append 1 pool (4 tokens) via
  // T=1 fused decode kernel, and 3 pools (12 tokens) via M-append kernel!
  std::vector<uint16_t> kraw_inc = kraw_ref;
  std::vector<uint16_t> kpool_fp16_inc = kpool_fp16_ref;
  std::vector<int8_t> kpool_i8_inc = kpool_i8_ref;
  std::vector<uint16_t> kpool_sc_inc = kpool_sc_ref;
  for (uint32_t p = BASE_POOLS; p < TOTAL_POOLS; ++p) {
    std::fill_n(kpool_fp16_inc.data() + static_cast<size_t>(p) * HD, HD, uint16_t{0u});
    std::fill_n(kpool_i8_inc.data() + static_cast<size_t>(p) * HD, HD, int8_t{0});
    kpool_sc_inc[p] = 0u;
  }

  // 4 single-token decode steps completing pool BASE_POOLS
  std::vector<float> q_raw_1(NH * HD);
  std::vector<float> q_out_1(NH * HD, 0.0f);
  for (auto& x : q_raw_1) x = dist(rng);
  for (uint32_t step = 0; step < KPOOL; ++step) {
    const uint32_t pos = BASE_POOLS * KPOOL + step;
    cl_xmx::launch_nd(NH + 1u, 1u, 64u, 16u, [&] {
      qsa_indexer_q_kraw_kpool_i8_decode_kernel(
          q_raw_1.data(),
          kraw_f32.data() + static_cast<size_t>(pos) * HD,
          idx_q_norm.data(),
          idx_k_norm.data(),
          q_out_1.data(),
          kraw_inc.data(),
          kpool_fp16_inc.data(),
          reinterpret_cast<char*>(kpool_i8_inc.data()),
          kpool_sc_inc.data(),
          nullptr, 0u,
          pos, NH, HD, ROT, THETA, KPOOL, EPS);
    });
  }

  // Incremental multi-pool append for pools [BASE_POOLS + 1 .. TOTAL_POOLS - 1]
  cl_xmx::launch_nd(ADD_POOLS - 1u, 1u, 64u, 16u, [&] {
    qsa_indexer_k_pool_i8_append_kernel(
        kraw_inc.data(),
        idx_k_norm.data(),
        kpool_fp16_inc.data(),
        reinterpret_cast<char*>(kpool_i8_inc.data()),
        kpool_sc_inc.data(),
        nullptr, 0u,
        BASE_POOLS + 1u, ADD_POOLS - 1u, HD, ROT, THETA, KPOOL, EPS);
  });

  // Assert 100% bit-identical FP16 pool, INT8 pool, and FP16 scales!
  ASSERT_TRUE(bit_eq_u16(kpool_fp16_inc, kpool_fp16_ref));
  ASSERT_TRUE(bit_eq_u16(kpool_sc_inc, kpool_sc_ref));
  ASSERT_EQ(std::memcmp(kpool_i8_inc.data(), kpool_i8_ref.data(), kpool_i8_ref.size()), 0);

  // Now test M = 8 multi-query single-read INT8 verify scorer against XMX INT8 prefill scorer!
  constexpr uint32_t M = 8u;
  const uint32_t pos0 = TOTAL_TOKS - M;
  const uint32_t seq_stride = pos0 + M;
  const uint32_t pool_stride = (seq_stride / KPOOL) + 1u;

  std::vector<float> idx_q(static_cast<size_t>(M) * NH * HD);
  for (auto& x : idx_q) x = dist(rng);

  std::vector<float> scores_xmx(static_cast<size_t>(M) * pool_stride, -999.0f);
  std::vector<float> scores_ver(static_cast<size_t>(M) * pool_stride, -999.0f);

  // Reference: existing INT8 XMX prefill scorer (`dpas.8x8x32`)
  cl_xmx::launch_nd(4u, 1u, 64u, 8u, [&] {
    qsa_indexer_scores_i8_xmx_prefill_kernel(
        idx_q.data(),
        reinterpret_cast<const char*>(kpool_i8_ref.data()),
        kpool_sc_ref.data(),
        nullptr, 0u,
        scores_xmx.data(),
        pos0, M, HD, KPOOL, BUDGET, (TOTAL_POOLS + 3u) / 4u);
  });

  // New: M = 1..8 query-shared single-read SG=8 dp4a verify scorer
  cl_xmx::launch_nd(8u, 1u, 64u, 8u, [&] {
    qsa_indexer_scores_i8_verify_kernel(
        idx_q.data(),
        reinterpret_cast<const char*>(kpool_i8_ref.data()),
        kpool_sc_ref.data(),
        nullptr, 0u,
        scores_ver.data(),
        pos0, M, NH, HD, KPOOL, BUDGET);
  });

  // Must match bit-for-bit across all M queries and all valid pool blocks!
  for (uint32_t t = 0; t < M; ++t) {
    const uint32_t n_pool_t = (pos0 + t + 1u) / KPOOL;
    for (uint32_t b = 0; b < n_pool_t; ++b) {
      const size_t idx = static_cast<size_t>(t) * pool_stride + b;
      ASSERT_EQ(f32_to_bits(scores_ver[idx]), f32_to_bits(scores_xmx[idx]));
    }
  }
}

namespace {

void verify_partitioned_radix_matches_single_wg(const std::vector<float>& scores,
                                                uint32_t pos0,
                                                uint32_t T,
                                                uint32_t P,
                                                uint32_t kpool,
                                                uint32_t budget,
                                                uint32_t custom_mask_stride = 0u,
                                                bool mask_only = false) {
  const uint32_t K = budget / kpool;
  const uint32_t seq_stride = pos0 + T;
  const uint32_t eff_mask_stride = (custom_mask_stride != 0u) ? custom_mask_stride : seq_stride;

  std::vector<uint32_t> blocks_ref(static_cast<size_t>(T) * K, 0xCAFEBABEu);
  std::vector<uint32_t> counts_ref(T, 0xFFFFFFFFu);
  std::vector<uint8_t> mask_ref(static_cast<size_t>(T) * seq_stride, 0xAAu);

  cl_xmx::launch_nd(T, 1u, 256u, 16u, [&] {
    qsa_indexer_select_compact_from_scores_kernel(
        scores.data(), blocks_ref.data(), counts_ref.data(), pos0, T, kpool, budget);
  });
  cl_xmx::launch_nd(T, 1u, 256u, 16u, [&] {
    qsa_indexer_select_from_scores_kernel(
        scores.data(), mask_ref.data(), pos0, T, kpool, budget);
  });

  std::vector<uint32_t> blocks_part(static_cast<size_t>(T) * K, 0xDEADBEEFu);
  std::vector<uint32_t> counts_part(T, 0xFFFFFFFFu);
  std::vector<uint8_t> mask_part(static_cast<size_t>(T) * eff_mask_stride, 0x55u);
  std::vector<uint32_t> part_hist(static_cast<size_t>(T) * P * 2048u, 0u);
  std::vector<uint32_t> radix_state(static_cast<size_t>(T) * 4u, 0u);
  std::vector<uint32_t> part_counts(static_cast<size_t>(T) * P * 2u, 0u);

  for (uint32_t pass = 0u; pass < 3u; ++pass) {
    cl_xmx::launch_nd(T * P, 1u, 256u, 16u, [&] {
      qsa_radix_hist_part_kernel(scores.data(), radix_state.data(), part_hist.data(),
                                 pos0, T, P, kpool, budget, pass);
    });
    cl_xmx::launch_nd(T, 1u, 256u, 16u, [&] {
      qsa_radix_hist_reduce_kernel(part_hist.data(), radix_state.data(),
                                   pos0, T, P, kpool, budget, pass);
    });
  }
  cl_xmx::launch_nd(T * P, 1u, 256u, 16u, [&] {
    qsa_radix_part_count_kernel(scores.data(), radix_state.data(), part_counts.data(),
                                pos0, T, P, kpool, budget);
  });
  cl_xmx::launch_nd(T * P, 1u, 256u, 16u, [&] {
    qsa_radix_part_emit_kernel(scores.data(), radix_state.data(), part_counts.data(),
                               mask_only ? nullptr : blocks_part.data(),
                               mask_only ? nullptr : counts_part.data(),
                               mask_part.data(),
                               custom_mask_stride,
                               pos0, T, P, kpool, budget);
  });

  for (uint32_t t = 0; t < T; ++t) {
    if (!mask_only) {
      ASSERT_EQ(counts_part[t], counts_ref[t]);
      const uint32_t cnt = counts_ref[t];
      for (uint32_t i = 0; i < cnt; ++i) {
        ASSERT_EQ(blocks_part[static_cast<size_t>(t) * K + i],
                  blocks_ref[static_cast<size_t>(t) * K + i]);
      }
      for (uint32_t i = 1; i < cnt; ++i) {
        ASSERT_TRUE(blocks_part[static_cast<size_t>(t) * K + i - 1u] <
                    blocks_part[static_cast<size_t>(t) * K + i]);
      }
    }
    // Exact byte-for-byte visible_mask parity over [0 .. seq_stride - 1]
    for (uint32_t p = 0; p < seq_stride; ++p) {
      ASSERT_EQ(mask_part[static_cast<size_t>(t) * eff_mask_stride + p],
                mask_ref[static_cast<size_t>(t) * seq_stride + p]);
    }
  }
}

}  // namespace

ARCJET_TEST(v16_qsa_multi_wg_radix_top512_exact_match_2k_64k_200k_and_ties) {
  constexpr uint32_t KPOOL = 4u;
  constexpr uint32_t BUDGET = 2048u;
  std::mt19937 rng(20260403u);
  std::uniform_real_distribution<float> dist(-5.0f, 12.0f);

  // Case 1: 2K boundary crossing (pos0 = 2046, T = 4: t=0,1 <= 512 pools, t=2,3 > 512 pools!)
  {
    const uint32_t pos0 = 2046u;
    const uint32_t T = 4u;
    const uint32_t pool_stride = ((pos0 + T) / KPOOL) + 1u;
    std::vector<float> scores(static_cast<size_t>(T) * pool_stride);
    for (auto& x : scores) x = dist(rng);
    verify_partitioned_radix_matches_single_wg(scores, pos0, T, /*P=*/8u, KPOOL, BUDGET);
  }

  // Case 2: 2K over budget with heavy cutoff ties + negative/positive zero (n_pool = 600)
  {
    const uint32_t pos0 = 2400u;
    const uint32_t T = 2u;
    const uint32_t pool_stride = ((pos0 + T) / KPOOL) + 1u;
    std::vector<float> scores(static_cast<size_t>(T) * pool_stride, 0.0f);
    for (uint32_t b = 0; b < pool_stride; ++b) {
      // Query 0: 300 strict winners (> 1.5), 250 ties at 1.5, rest < 1.5
      scores[b] = (b % 2 == 0) ? 3.0f : ((b % 3 == 0) ? 1.5f : -0.5f);
      // Query 1: ALL tied at +0.0f / -0.0f (must pick blocks 0..511 deterministically!)
      scores[pool_stride + b] = (b & 1u) ? -0.0f : +0.0f;
    }
    verify_partitioned_radix_matches_single_wg(scores, pos0, T, /*P=*/8u, KPOOL, BUDGET);
  }

  // Case 3: 64K simulated context (pos0 = 65536 -> 16384 pools, P = 16, M = 4, mixed ties + high-tail)
  {
    const uint32_t pos0 = 65536u;
    const uint32_t T = 4u;
    const uint32_t pool_stride = ((pos0 + T) / KPOOL) + 1u;
    std::vector<float> scores(static_cast<size_t>(T) * pool_stride);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t b = 0; b < pool_stride; ++b) {
        if (t == 1u) {
          // Put all winners in the LAST partition (so partition 0 has my_sel_p == 0!)
          scores[static_cast<size_t>(t) * pool_stride + b] =
              (b >= 15800u) ? (10.0f + 0.001f * static_cast<float>(b - 15800u)) : 0.0f;
        } else if (t == 2u) {
          // Heavy multi-partition cutoff tie
          scores[static_cast<size_t>(t) * pool_stride + b] =
              (b % 64u == 0u) ? 5.0f : ((b % 17u == 0u) ? 2.25f : 0.1f);
        } else {
          scores[static_cast<size_t>(t) * pool_stride + b] = dist(rng);
        }
      }
    }
    verify_partitioned_radix_matches_single_wg(scores, pos0, T, /*P=*/16u, KPOOL, BUDGET);
  }

  // Case 4: 200K simulated context (pos0 = 200000 -> 50000 pools, P = 16, M = 2, random + cutoff ties)
  {
    const uint32_t pos0 = 200000u;
    const uint32_t T = 2u;
    const uint32_t pool_stride = ((pos0 + T) / KPOOL) + 1u;
    std::vector<float> scores(static_cast<size_t>(T) * pool_stride);
    for (uint32_t b = 0; b < pool_stride; ++b) {
      scores[b] = dist(rng);
      scores[pool_stride + b] = (b % 200u == 0u) ? 8.0f : ((b % 43u == 0u) ? 4.0f : 0.5f);
    }
    verify_partitioned_radix_matches_single_wg(scores, pos0, T, /*P=*/16u, KPOOL, BUDGET);
  }

  // Case 5: P = 16 at pos0 = 0 (mutable graph recorded at pos0=0) + P = 1 mask-only + M = 8 custom stride
  {
    const uint32_t pos0 = 0u;
    const uint32_t T = 1u;
    std::vector<float> scores(4u, 0.0f);
    verify_partitioned_radix_matches_single_wg(scores, pos0, T, /*P=*/16u, KPOOL, BUDGET);
  }
  {
    const uint32_t pos0 = 2501u;  // tail = 1..8 across M = 8
    const uint32_t T = 8u;
    const uint32_t pool_stride = ((pos0 + T) / KPOOL) + 1u;
    std::vector<float> scores(static_cast<size_t>(T) * pool_stride);
    for (auto& x : scores) x = dist(rng);
    // P = 1 mask-only with custom stride > seq_stride
    verify_partitioned_radix_matches_single_wg(scores, pos0, T, /*P=*/1u, KPOOL, BUDGET,
                                               /*custom_mask_stride=*/pos0 + T + 64u,
                                               /*mask_only=*/true);
    // P = 16 mask-only with default stride = seq_stride
    verify_partitioned_radix_matches_single_wg(scores, pos0, T, /*P=*/16u, KPOOL, BUDGET,
                                               /*custom_mask_stride=*/0u,
                                               /*mask_only=*/true);
  }
}

// ============================================================================
// Slice 3 Tests: Fused M = 1..8 4-Stream Hyper-Connection Mix + RMSNorm
//                (+ Optional Raw Mixed Tap & Per-Token Q8/INT8 Quant)
// ============================================================================

ARCJET_TEST(v16_hc_mix_collapse_rms_norm_and_q8_parity) {
  constexpr uint32_t HC = 4u;
  constexpr float EPS = 1e-6f;
  std::mt19937 rng(20260404u);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  auto run_f4_case = [&](uint32_t M, uint32_t D, bool use_w, bool want_mixed, bool want_q8) {
    const uint32_t dim4 = D >> 2;
    std::vector<float> x_norm(static_cast<size_t>(M) * HC * D);
    std::vector<float> gate(static_cast<size_t>(M) * HC * D);
    std::vector<float> w_norm(D);
    for (auto& x : x_norm) x = dist(rng);
    for (auto& x : gate) x = dist(rng);
    for (auto& x : w_norm) x = 0.5f + 0.5f * dist(rng);

    // Independent CPU oracle: unfused 4-stream collapse -> CPU rms_norm -> Q8 quant
    std::vector<float> mixed_ref(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> normed_ref(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> scale_ref(M, 0.0f);
    std::vector<int8_t> q8_ref(static_cast<size_t>(M) * D, 0);

    for (uint32_t t = 0; t < M; ++t) {
      for (uint32_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (uint32_t s = 0; s < HC; ++s) {
          const size_t idx = (static_cast<size_t>(t) * HC + s) * D + d;
          const double g = static_cast<double>(gate[idx]);
          const double sig = 1.0 / (1.0 + std::exp(-g));
          acc += static_cast<double>(x_norm[idx]) * sig;
        }
        mixed_ref[static_cast<size_t>(t) * D + d] = static_cast<float>(acc / static_cast<double>(HC));
      }
      arcjet::cpu::rms_norm(
          mixed_ref.data() + static_cast<size_t>(t) * D,
          use_w ? w_norm.data() : nullptr,
          normed_ref.data() + static_cast<size_t>(t) * D,
          D, EPS);
      float rmax = 0.0f;
      for (uint32_t d = 0; d < D; ++d) {
        rmax = std::fmax(rmax, std::fabs(normed_ref[static_cast<size_t>(t) * D + d]));
      }
      scale_ref[t] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
      const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
      for (uint32_t d = 0; d < D; ++d) {
        const float qv = std::nearbyint(normed_ref[static_cast<size_t>(t) * D + d] * inv);
        const float clamped = std::fmax(-127.0f, std::fmin(127.0f, qv));
        q8_ref[static_cast<size_t>(t) * D + d] = static_cast<int8_t>(clamped);
      }
    }

    std::vector<float> mixed_got(static_cast<size_t>(M) * D, -77.0f);
    std::vector<float> normed_got(static_cast<size_t>(M) * D, -88.0f);
    std::vector<uint32_t> a_i8_got(static_cast<size_t>(M) * dim4, 0u);
    std::vector<float> a_scale_got(M, -99.0f);

    cl_xmx::launch_nd(M, 1u, 128u, 16u, [&] {
      hc_mix_collapse_rms_norm_f4_kernel(
          reinterpret_cast<const float4*>(x_norm.data()),
          reinterpret_cast<const float4*>(gate.data()),
          use_w ? reinterpret_cast<const float4*>(w_norm.data()) : nullptr,
          want_mixed ? reinterpret_cast<float4*>(mixed_got.data()) : nullptr,
          reinterpret_cast<float4*>(normed_got.data()),
          want_q8 ? a_i8_got.data() : nullptr,
          want_q8 ? a_scale_got.data() : nullptr,
          M, HC, dim4, EPS, /*apply_rms_norm=*/1u);
    });

    float max_norm_err = 0.0f;
    for (size_t i = 0; i < normed_ref.size(); ++i) {
      max_norm_err = std::fmax(max_norm_err, std::fabs(normed_got[i] - normed_ref[i]));
    }
    ASSERT_TRUE(max_norm_err <= 1e-5f);

    if (want_mixed) {
      float max_mix_err = 0.0f;
      for (size_t i = 0; i < mixed_ref.size(); ++i) {
        max_mix_err = std::fmax(max_mix_err, std::fabs(mixed_got[i] - mixed_ref[i]));
      }
      ASSERT_TRUE(max_mix_err <= 1e-5f);
    }

    if (want_q8) {
      for (uint32_t t = 0; t < M; ++t) {
        ASSERT_NEAR(a_scale_got[t], scale_ref[t], 1e-5f);
      }
      const int8_t* q8_bytes = reinterpret_cast<const int8_t*>(a_i8_got.data());
      int max_q_diff = 0;
      for (size_t i = 0; i < q8_ref.size(); ++i) {
        max_q_diff = std::max(max_q_diff, std::abs(static_cast<int>(q8_bytes[i]) -
                                                   static_cast<int>(q8_ref[i])));
      }
      ASSERT_TRUE(max_q_diff <= 1);
    }
  };

  run_f4_case(1u, 64u, true, false, false);
  run_f4_case(4u, 512u, true, true, true);
  run_f4_case(8u, 2048u, true, false, true);
  run_f4_case(5u, 2048u, false, true, true);

  // Generic non-float4 fallback (D = 70, M = 3, HC = 4)
  {
    constexpr uint32_t M = 3u;
    constexpr uint32_t D = 70u;
    std::vector<float> x_norm(static_cast<size_t>(M) * HC * D);
    std::vector<float> gate(static_cast<size_t>(M) * HC * D);
    std::vector<float> w_norm(D);
    for (auto& x : x_norm) x = dist(rng);
    for (auto& x : gate) x = dist(rng);
    for (auto& x : w_norm) x = 0.6f + 0.3f * dist(rng);

    std::vector<float> mixed_ref(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> normed_ref(static_cast<size_t>(M) * D, 0.0f);
    for (uint32_t t = 0; t < M; ++t) {
      for (uint32_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (uint32_t s = 0; s < HC; ++s) {
          const size_t idx = (static_cast<size_t>(t) * HC + s) * D + d;
          acc += static_cast<double>(x_norm[idx]) / (1.0 + std::exp(-static_cast<double>(gate[idx])));
        }
        mixed_ref[static_cast<size_t>(t) * D + d] = static_cast<float>(acc / static_cast<double>(HC));
      }
      arcjet::cpu::rms_norm(mixed_ref.data() + static_cast<size_t>(t) * D, w_norm.data(),
                            normed_ref.data() + static_cast<size_t>(t) * D, D, EPS);
    }

    std::vector<float> mixed_got(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> normed_got(static_cast<size_t>(M) * D, 0.0f);
    std::vector<int8_t> a_i8_got(static_cast<size_t>(M) * D, 0);
    std::vector<float> a_scale_got(M, 0.0f);

    cl_xmx::launch_nd(M, 1u, 64u, 16u, [&] {
      hc_mix_collapse_rms_norm_generic_kernel(
          x_norm.data(), gate.data(), w_norm.data(),
          mixed_got.data(), normed_got.data(),
          reinterpret_cast<char*>(a_i8_got.data()), a_scale_got.data(),
          M, HC, D, EPS, /*apply_rms_norm=*/1u);
    });

    float max_err = 0.0f;
    for (size_t i = 0; i < normed_ref.size(); ++i) {
      max_err = std::fmax(max_err, std::fabs(normed_got[i] - normed_ref[i]));
      max_err = std::fmax(max_err, std::fabs(mixed_got[i] - mixed_ref[i]));
    }
    ASSERT_TRUE(max_err <= 1e-5f);
    for (uint32_t t = 0; t < M; ++t) {
      ASSERT_TRUE(a_scale_got[t] > 0.0f);
    }
  }
}

ARCJET_TEST(v16_hc_mix_collapse_q8_bypass_rms_norm_parity) {
  constexpr uint32_t HC = 4u;
  constexpr float EPS = 1e-6f;
  std::mt19937 rng(20260405u);
  // Deliberately non-unit RMS (~4.0) so any accidental inv_rms scaling immediately fails!
  std::uniform_real_distribution<float> dist(-7.0f, 7.0f);

  auto run_bypass_f4 = [&](uint32_t M, uint32_t D) {
    const uint32_t dim4 = D >> 2;
    std::vector<float> x_norm(static_cast<size_t>(M) * HC * D);
    std::vector<float> gate(static_cast<size_t>(M) * HC * D);
    for (auto& x : x_norm) x = dist(rng);
    for (auto& x : gate) x = 0.3f * dist(rng);

    std::vector<float> mixed_ref(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> scale_ref(M, 0.0f);
    std::vector<int8_t> q8_ref(static_cast<size_t>(M) * D, 0);
    for (uint32_t t = 0; t < M; ++t) {
      float rmax = 0.0f;
      for (uint32_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (uint32_t s = 0; s < HC; ++s) {
          const size_t idx = (static_cast<size_t>(t) * HC + s) * D + d;
          acc += static_cast<double>(x_norm[idx]) / (1.0 + std::exp(-static_cast<double>(gate[idx])));
        }
        const float mv = static_cast<float>(acc / static_cast<double>(HC));
        mixed_ref[static_cast<size_t>(t) * D + d] = mv;
        rmax = std::fmax(rmax, std::fabs(mv));
      }
      scale_ref[t] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
      const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
      for (uint32_t d = 0; d < D; ++d) {
        const float qv = std::nearbyint(mixed_ref[static_cast<size_t>(t) * D + d] * inv);
        q8_ref[static_cast<size_t>(t) * D + d] =
            static_cast<int8_t>(std::fmax(-127.0f, std::fmin(127.0f, qv)));
      }
    }

    std::vector<float> mixed_got(static_cast<size_t>(M) * D, -77.0f);
    std::vector<uint32_t> a_i8_got(static_cast<size_t>(M) * dim4, 0u);
    std::vector<float> a_scale_got(M, -99.0f);

    cl_xmx::launch_nd(M, 1u, 128u, 16u, [&] {
      hc_mix_collapse_rms_norm_f4_kernel(
          reinterpret_cast<const float4*>(x_norm.data()),
          reinterpret_cast<const float4*>(gate.data()),
          nullptr,
          reinterpret_cast<float4*>(mixed_got.data()),
          nullptr,
          a_i8_got.data(),
          a_scale_got.data(),
          M, HC, dim4, EPS, /*apply_rms_norm=*/0u);
    });

    float max_err = 0.0f;
    for (size_t i = 0; i < mixed_ref.size(); ++i) {
      max_err = std::fmax(max_err, std::fabs(mixed_got[i] - mixed_ref[i]));
    }
    ASSERT_TRUE(max_err <= 1e-5f);
    for (uint32_t t = 0; t < M; ++t) {
      ASSERT_NEAR(a_scale_got[t], scale_ref[t], 1e-5f);
    }
    const int8_t* q8_bytes = reinterpret_cast<const int8_t*>(a_i8_got.data());
    int max_q_diff = 0;
    for (size_t i = 0; i < q8_ref.size(); ++i) {
      max_q_diff = std::max(max_q_diff, std::abs(static_cast<int>(q8_bytes[i]) -
                                                 static_cast<int>(q8_ref[i])));
    }
    ASSERT_TRUE(max_q_diff <= 1);
  };

  run_bypass_f4(1u, 64u);
  run_bypass_f4(4u, 512u);
  run_bypass_f4(8u, 2048u);

  // Generic bypass path (D = 70, M = 3)
  {
    constexpr uint32_t M = 3u;
    constexpr uint32_t D = 70u;
    std::vector<float> x_norm(static_cast<size_t>(M) * HC * D);
    std::vector<float> gate(static_cast<size_t>(M) * HC * D);
    for (auto& x : x_norm) x = dist(rng);
    for (auto& x : gate) x = 0.3f * dist(rng);

    std::vector<float> mixed_ref(static_cast<size_t>(M) * D, 0.0f);
    std::vector<float> scale_ref(M, 0.0f);
    std::vector<int8_t> q8_ref(static_cast<size_t>(M) * D, 0);
    for (uint32_t t = 0; t < M; ++t) {
      float rmax = 0.0f;
      for (uint32_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (uint32_t s = 0; s < HC; ++s) {
          const size_t idx = (static_cast<size_t>(t) * HC + s) * D + d;
          acc += static_cast<double>(x_norm[idx]) / (1.0 + std::exp(-static_cast<double>(gate[idx])));
        }
        const float mv = static_cast<float>(acc / static_cast<double>(HC));
        mixed_ref[static_cast<size_t>(t) * D + d] = mv;
        rmax = std::fmax(rmax, std::fabs(mv));
      }
      scale_ref[t] = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
      const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
      for (uint32_t d = 0; d < D; ++d) {
        const float qv = std::nearbyint(mixed_ref[static_cast<size_t>(t) * D + d] * inv);
        q8_ref[static_cast<size_t>(t) * D + d] =
            static_cast<int8_t>(std::fmax(-127.0f, std::fmin(127.0f, qv)));
      }
    }

    std::vector<float> mixed_got(static_cast<size_t>(M) * D, 0.0f);
    std::vector<int8_t> a_i8_got(static_cast<size_t>(M) * D, 0);
    std::vector<float> a_scale_got(M, 0.0f);
    cl_xmx::launch_nd(M, 1u, 64u, 16u, [&] {
      hc_mix_collapse_rms_norm_generic_kernel(
          x_norm.data(), gate.data(), nullptr,
          mixed_got.data(), nullptr,
          reinterpret_cast<char*>(a_i8_got.data()), a_scale_got.data(),
          M, HC, D, EPS, /*apply_rms_norm=*/0u);
    });

    float max_err = 0.0f;
    for (size_t i = 0; i < mixed_ref.size(); ++i) {
      max_err = std::fmax(max_err, std::fabs(mixed_got[i] - mixed_ref[i]));
    }
    ASSERT_TRUE(max_err <= 1e-5f);
    for (uint32_t t = 0; t < M; ++t) {
      ASSERT_NEAR(a_scale_got[t], scale_ref[t], 1e-5f);
    }
    int max_q_diff = 0;
    for (size_t i = 0; i < q8_ref.size(); ++i) {
      max_q_diff = std::max(max_q_diff, std::abs(static_cast<int>(a_i8_got[i]) -
                                                 static_cast<int>(q8_ref[i])));
    }
    ASSERT_TRUE(max_q_diff <= 1);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
