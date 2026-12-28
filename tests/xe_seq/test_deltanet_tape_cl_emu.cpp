// Ticket 14 -- host execution of the PRODUCTION delta-tape kernel text.
//
// `src/kernels/xe/seq/deltanet_tape.cl` (ping-pong verify kernel with tape, tape rewind kernel,
// conv ring rewind kernel) is included here verbatim and compiled as C++ through cl_cpu_shim.h; the
// production in-place reference kernel (`deltanet_recurrent_f4_kernel`) and the production replay
// conv kernel (`mtp_conv1d_state_advance_kernel`) are extracted from their own `.cl` files at build
// time by extract_cl_kernel.py. Each work-group runs with 16 real threads and a real barrier.
//
// WHAT THIS SHOWS (host, IEEE binary32, no contraction):
//   * the ping-pong kernel's output rows and written state are bitwise equal to the in-place
//     kernel's for T = 1..5, both swap parities, with and without a tape; the pre-verify buffer is
//     never written; tape rows >= T are never written;
//   * rewinding to every prefix c = 1..T from the untouched pre-verify buffer yields exactly the
//     state the in-place kernel has after c rows;
//   * conv1d_ring_rewind_kernel equals "restore snapshot, then run the production replay kernel";
//   * (Ticket 13) the 64-lane scalar streaming v2 in-place kernel and ping-pong v2 kernel are
//     bitwise equal to the legacy 16-lane kernels for outputs, states and tape (and rewind from
//     the v2 tape matches the reference prefixes).
// WHAT IT DOES NOT SHOW: ocloc / IGC code generation, register pressure, contraction decisions or
// exp()/rsqrt() accuracy on the Arc 140T. Those are covered by the GPU tests in test_xe_seq.cpp and
// test_gpu_mtp_e2e.cpp, which only run on the NAS.

#include "test_harness.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "cl_cpu_shim.h"

// The `.cl` files carry `#pragma OPENCL ...` lines that a C++ compiler does not know.
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu_f(float x) { return x * sigmoid_f(x); }
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif
#include "deltanet_tape.cl"
#include "inplace_kernel.inc"
#include "inplace_v2_kernel.inc"
#include "advance_kernel.inc"
#include "dn_conv_kernels.inc"
#include "engram_conv_kernels.inc"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace {

constexpr uint32_t kSentinelBits = 0x7fc0deadu;  // quiet NaN: reading an unwritten element poisons the compare

float sentinel() {
  float f;
  std::memcpy(&f, &kSentinelBits, sizeof(f));
  return f;
}

bool is_sentinel(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u == kSentinelBits;
}

std::vector<float> rnd(size_t n, uint32_t seed, float lo, float hi) {
  std::mt19937 g(seed);
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = d(g);
  return v;
}

bool bit_eq(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Dims {
  uint32_t HK, DK, HV, DV;
  uint32_t kdim() const { return HK * DK; }
  uint32_t vdim() const { return HV * DV; }
  uint32_t state_size() const { return HV * DK * DV; }
  uint32_t wgs() const { return HV * ((DV / 4) >> 4); }
};

struct Inputs {
  std::vector<float> q, k, v, gd, beta, S0;
};

Inputs make_inputs(const Dims& d, uint32_t seed) {
  const uint32_t rows = ARCJET_TAPE_MAX_ROWS;
  Inputs in;
  in.q = rnd(static_cast<size_t>(rows) * d.kdim(), seed + 1, -0.5f, 0.5f);
  in.k = rnd(static_cast<size_t>(rows) * d.kdim(), seed + 2, -0.5f, 0.5f);
  in.v = rnd(static_cast<size_t>(rows) * d.vdim(), seed + 3, -1.0f, 1.0f);
  in.gd = rnd(static_cast<size_t>(rows) * d.HV, seed + 4, -0.9f, -0.01f);
  in.beta = rnd(static_cast<size_t>(rows) * d.HV, seed + 5, 0.05f, 0.95f);
  in.S0 = rnd(d.state_size(), seed + 6, -0.8f, 0.8f);
  return in;
}

void run_inplace(const Dims& d, const Inputs& in, std::vector<float>& S, std::vector<float>& out,
                 uint32_t T) {
  out.assign(static_cast<size_t>(T) * d.vdim(), 0.0f);
  cl_cpu::launch_work_groups(d.wgs(), 16, [&] {
    deltanet_recurrent_f4_kernel(in.q.data(), in.k.data(),
                                 reinterpret_cast<const float4*>(in.v.data()), in.gd.data(),
                                 in.beta.data(), reinterpret_cast<float4*>(S.data()),
                                 reinterpret_cast<float4*>(out.data()), T, d.HK, d.DK, d.HV,
                                 d.DV / 4);
  });
}

void run_pingpong(const Dims& d, const Inputs& in, std::vector<float>& A, std::vector<float>& B,
                  uint32_t swap, std::vector<float>& out, uint32_t T,
                  std::vector<float>* tape_delta, std::vector<float>* tape_decay) {
  out.assign(static_cast<size_t>(T) * d.vdim(), 0.0f);
  cl_cpu::launch_work_groups(d.wgs(), 16, [&] {
    deltanet_recurrent_pingpong_f4_kernel(
        in.q.data(), in.k.data(), reinterpret_cast<const float4*>(in.v.data()), in.gd.data(),
        in.beta.data(), reinterpret_cast<float4*>(A.data()), reinterpret_cast<float4*>(B.data()),
        swap, reinterpret_cast<float4*>(out.data()), T, d.HK, d.DK, d.HV, d.DV / 4,
        tape_delta ? reinterpret_cast<float4*>(tape_delta->data()) : nullptr,
        tape_decay ? tape_decay->data() : nullptr);
  });
}

void run_inplace_v2(const Dims& d, const Inputs& in, std::vector<float>& S,
                     std::vector<float>& out, uint32_t T) {
  out.assign(static_cast<size_t>(T) * d.vdim(), sentinel());
  cl_cpu::launch_work_groups(d.wgs(), 64, [&] {
    deltanet_recurrent_f4_v2_kernel(
        in.q.data(), in.k.data(), reinterpret_cast<const float4*>(in.v.data()), in.gd.data(),
        in.beta.data(), reinterpret_cast<float4*>(S.data()), reinterpret_cast<float4*>(out.data()),
        T, d.HK, d.DK, d.HV, d.DV / 4);
  });
}

void run_pingpong_v2(const Dims& d, const Inputs& in, std::vector<float>& A, std::vector<float>& B,
                     uint32_t swap, std::vector<float>& out, uint32_t T,
                     std::vector<float>* tape_delta, std::vector<float>* tape_decay) {
  out.assign(static_cast<size_t>(T) * d.vdim(), sentinel());
  cl_cpu::launch_work_groups(d.wgs(), 64, [&] {
    deltanet_recurrent_pingpong_f4_v2_kernel(
        in.q.data(), in.k.data(), reinterpret_cast<const float4*>(in.v.data()), in.gd.data(),
        in.beta.data(), reinterpret_cast<float4*>(A.data()), reinterpret_cast<float4*>(B.data()),
        swap, reinterpret_cast<float4*>(out.data()), T, d.HK, d.DK, d.HV, d.DV / 4,
        tape_delta ? reinterpret_cast<float4*>(tape_delta->data()) : nullptr,
        tape_decay ? tape_decay->data() : nullptr);
  });
}

void run_rewind(const Dims& d, const Inputs& in, const std::vector<float>& tape_delta,
                const std::vector<float>& tape_decay, std::vector<float>& A, std::vector<float>& B,
                uint32_t swap, uint32_t T) {
  cl_cpu::launch_work_groups(d.wgs(), 16, [&] {
    deltanet_tape_rewind_f4_kernel(in.k.data(), reinterpret_cast<const float4*>(tape_delta.data()),
                                   tape_decay.data(), reinterpret_cast<float4*>(A.data()),
                                   reinterpret_cast<float4*>(B.data()), swap, T, d.HK, d.DK, d.HV,
                                   d.DV / 4);
  });
}

void check_deltanet(const Dims& d, uint32_t seed, bool exhaustive = true) {
  static_assert(ARCJET_TAPE_MAX_ROWS == 16u, "Ticket 45a bumps ARCJET_TAPE_MAX_ROWS from 5u to 16u");
  const uint32_t rows = ARCJET_TAPE_MAX_ROWS;
  const Inputs in = make_inputs(d, seed);

  for (uint32_t T = 1; T <= rows; ++T) {
    if (!exhaustive && T != 1u && T != 2u && T != 4u && T != 5u && T != 8u && T != 12u && T != 16u) {
      continue;
    }
    std::vector<float> S_ref = in.S0;
    std::vector<float> out_ref;
    run_inplace(d, in, S_ref, out_ref, T);

    for (uint32_t swap = 0; swap <= 1; ++swap) {
      std::vector<float> A(d.state_size(), sentinel());
      std::vector<float> B(d.state_size(), sentinel());
      std::vector<float>& pre = (swap == 0) ? A : B;
      std::vector<float>& dst = (swap == 0) ? B : A;
      pre = in.S0;
      std::vector<float> tape_delta(static_cast<size_t>(rows) * d.vdim(), sentinel());
      std::vector<float> tape_decay(static_cast<size_t>(rows) * d.HV, sentinel());
      std::vector<float> out_pp;
      run_pingpong(d, in, A, B, swap, out_pp, T, &tape_delta, &tape_decay);

      ASSERT_TRUE(bit_eq(out_pp, out_ref));  // output rows
      ASSERT_TRUE(bit_eq(dst, S_ref));       // written state
      ASSERT_TRUE(bit_eq(pre, in.S0));       // pre-verify buffer untouched
      for (size_t i = static_cast<size_t>(T) * d.vdim(); i < tape_delta.size(); ++i) {
        ASSERT_TRUE(is_sentinel(tape_delta[i]));  // rows >= T never written
      }
      for (size_t i = static_cast<size_t>(T) * d.HV; i < tape_decay.size(); ++i) {
        ASSERT_TRUE(is_sentinel(tape_decay[i]));
      }

      // Same kernel with the tape pointers null: identical state and output.
      {
        std::vector<float> A2(d.state_size(), sentinel());
        std::vector<float> B2(d.state_size(), sentinel());
        ((swap == 0) ? A2 : B2) = in.S0;
        std::vector<float> out2;
        run_pingpong(d, in, A2, B2, swap, out2, T, nullptr, nullptr);
        ASSERT_TRUE(bit_eq(out2, out_ref));
        ASSERT_TRUE(bit_eq((swap == 0) ? B2 : A2, S_ref));
      }

      // Rewind to prefixes from the untouched pre-verify buffer.
      for (uint32_t c = 1; c <= T; ++c) {
        if (!exhaustive && c != 1u && c != (T / 2u) && c != T) continue;
        std::vector<float> S_c = in.S0;
        std::vector<float> out_c;
        run_inplace(d, in, S_c, out_c, c);
        std::vector<float> A3 = A;
        std::vector<float> B3 = B;
        std::vector<float>& dst3 = (swap == 0) ? B3 : A3;
        dst3.assign(d.state_size(), sentinel());  // destination fully poisoned
        run_rewind(d, in, tape_delta, tape_decay, A3, B3, swap, c);
        ASSERT_TRUE(bit_eq(dst3, S_c));
        ASSERT_TRUE(bit_eq((swap == 0) ? A3 : B3, in.S0));  // pre-verify buffer still untouched
      }
    }
  }
}

// Ticket 13: v2 (64-lane scalar streaming) must be bitwise equal to the legacy kernels for
// both in-place (T=1 decode and T>1 lookahead) and ping-pong verify + tape, across swaps.
void check_deltanet_v2(const Dims& d, uint32_t seed, bool exhaustive = true) {
  const uint32_t rows = ARCJET_TAPE_MAX_ROWS;
  const Inputs in = make_inputs(d, seed);

  for (uint32_t T = 1; T <= rows; ++T) {
    if (!exhaustive && T != 1u && T != 2u && T != 4u && T != 5u && T != 8u && T != 12u &&
        T != 16u) {
      continue;
    }
    std::vector<float> S_ref = in.S0;
    std::vector<float> out_ref;
    run_inplace(d, in, S_ref, out_ref, T);

    {
      std::vector<float> S_v2 = in.S0;
      std::vector<float> out_v2;
      run_inplace_v2(d, in, S_v2, out_v2, T);
      ASSERT_TRUE(bit_eq(out_v2, out_ref));
      ASSERT_TRUE(bit_eq(S_v2, S_ref));
    }

    for (uint32_t swap = 0; swap <= 1; ++swap) {
      std::vector<float> A(d.state_size(), sentinel());
      std::vector<float> B(d.state_size(), sentinel());
      ((swap == 0) ? A : B) = in.S0;
      std::vector<float> tape_delta_ref(static_cast<size_t>(rows) * d.vdim(), sentinel());
      std::vector<float> tape_decay_ref(static_cast<size_t>(rows) * d.HV, sentinel());
      std::vector<float> out_ref_pp;
      run_pingpong(d, in, A, B, swap, out_ref_pp, T, &tape_delta_ref, &tape_decay_ref);

      std::vector<float> A_v2(d.state_size(), sentinel());
      std::vector<float> B_v2(d.state_size(), sentinel());
      std::vector<float>& pre_v2 = (swap == 0) ? A_v2 : B_v2;
      std::vector<float>& dst_v2 = (swap == 0) ? B_v2 : A_v2;
      pre_v2 = in.S0;
      std::vector<float> tape_delta_v2(static_cast<size_t>(rows) * d.vdim(), sentinel());
      std::vector<float> tape_decay_v2(static_cast<size_t>(rows) * d.HV, sentinel());
      std::vector<float> out_v2_pp;
      run_pingpong_v2(d, in, A_v2, B_v2, swap, out_v2_pp, T, &tape_delta_v2, &tape_decay_v2);

      ASSERT_TRUE(bit_eq(out_v2_pp, out_ref_pp));
      ASSERT_TRUE(bit_eq(dst_v2, S_ref));
      ASSERT_TRUE(bit_eq(pre_v2, in.S0));
      ASSERT_TRUE(bit_eq(tape_delta_v2, tape_delta_ref));
      ASSERT_TRUE(bit_eq(tape_decay_v2, tape_decay_ref));
      for (size_t i = static_cast<size_t>(T) * d.vdim(); i < tape_delta_v2.size(); ++i) {
        ASSERT_TRUE(is_sentinel(tape_delta_v2[i]));
      }
      for (size_t i = static_cast<size_t>(T) * d.HV; i < tape_decay_v2.size(); ++i) {
        ASSERT_TRUE(is_sentinel(tape_decay_v2[i]));
      }

      {
        std::vector<float> A2(d.state_size(), sentinel());
        std::vector<float> B2(d.state_size(), sentinel());
        ((swap == 0) ? A2 : B2) = in.S0;
        std::vector<float> out2;
        run_pingpong_v2(d, in, A2, B2, swap, out2, T, nullptr, nullptr);
        ASSERT_TRUE(bit_eq(out2, out_ref_pp));
        ASSERT_TRUE(bit_eq((swap == 0) ? B2 : A2, S_ref));
        ASSERT_TRUE(bit_eq((swap == 0) ? A2 : B2, in.S0));
      }

      for (uint32_t c = 1; c <= T; ++c) {
        if (!exhaustive && c != 1u && c != (T / 2u) && c != T) continue;
        std::vector<float> S_c = in.S0;
        std::vector<float> out_c;
        run_inplace(d, in, S_c, out_c, c);
        std::vector<float> A3 = A_v2;
        std::vector<float> B3 = B_v2;
        std::vector<float>& dst3 = (swap == 0) ? B3 : A3;
        dst3.assign(d.state_size(), sentinel());
        run_rewind(d, in, tape_delta_v2, tape_decay_v2, A3, B3, swap, c);
        ASSERT_TRUE(bit_eq(dst3, S_c));
        ASSERT_TRUE(bit_eq((swap == 0) ? A3 : B3, in.S0));
      }
    }
  }
}

struct TreeFixture12 {
  static constexpr uint32_t B = 12u;
  // Branching B=12 depth-4 tree with 3 root branches + interior fork:
  //   0 (root, d=0)
  //   |- 1 (d=1) -> 2 (d=2) -> 3 (d=3) -> 4 (d=4)   [Branch A primary, depth 4]
  //   |              \- 11 (d=3)                     [Interior sub-branch off node 2]
  //   |- 5 (d=1) -> 6 (d=2)                          [Branch A secondary, depth 2]
  //   \- 7 (d=1) -> 8 (d=2) -> 9 (d=3) -> 10 (d=4)  [Branch B Suffix, depth 4]
  int parent[16] = {-1, 0, 1, 2, 3, 0, 5, 0, 7, 8, 9, 2, -1, -1, -1, -1};
  uint16_t anc[16] = {};
  uint32_t anc_packed[8] = {};
  uint32_t parent_lo = 0u;
  uint32_t parent_hi = 0u;

  TreeFixture12() {
    anc[0] = 1u;
    for (uint32_t i = 1u; i < B; ++i) {
      anc[i] = static_cast<uint16_t>(anc[parent[i]] | (1u << i));
    }
    for (uint32_t k = 0u; k < 8u; ++k) {
      anc_packed[k] = static_cast<uint32_t>(anc[2u * k]) |
                      (static_cast<uint32_t>(anc[2u * k + 1u]) << 16u);
    }
    for (uint32_t i = 0u; i < 8u; ++i) {
      const uint32_t nib = (parent[i] >= 0) ? static_cast<uint32_t>(parent[i]) : 0xFu;
      parent_lo |= (nib << (4u * i));
    }
    for (uint32_t i = 8u; i < 16u; ++i) {
      const uint32_t nib = (parent[i] >= 0) ? static_cast<uint32_t>(parent[i]) : 0xFu;
      parent_hi |= (nib << (4u * (i - 8u)));
    }
  }

  std::vector<uint32_t> path_to(uint32_t node) const {
    std::vector<uint32_t> rev;
    int cur = static_cast<int>(node);
    while (cur >= 0) {
      rev.push_back(static_cast<uint32_t>(cur));
      cur = parent[cur];
    }
    return std::vector<uint32_t>(rev.rbegin(), rev.rend());
  }
};

void pack_tree_path(const std::vector<uint32_t>& path, uint32_t* out_lo, uint32_t* out_hi) {
  uint32_t lo = 0u;
  uint32_t hi = 0u;
  for (size_t s = 0; s < path.size() && s < 16u; ++s) {
    const uint32_t nib = path[s] & 0xFu;
    if (s < 8u) {
      lo |= (nib << (4u * static_cast<uint32_t>(s)));
    } else {
      hi |= (nib << (4u * static_cast<uint32_t>(s - 8u)));
    }
  }
  *out_lo = lo;
  *out_hi = hi;
}

float max_abs_diff_vec(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

// Independent per-branch cloned FP32 reference recurrence (no WY math, pure 1-step-at-a-time
// cloning of the 60 MiB state along each root-to-node path).
void check_tree_wy_deltanet(const Dims& d, uint32_t seed) {
  const TreeFixture12 tf;
  const Inputs in = make_inputs(d, seed);

  std::vector<std::vector<float>> S_node_ref(TreeFixture12::B);
  std::vector<float> out_ref(static_cast<size_t>(TreeFixture12::B) * d.vdim(), 0.0f);
  for (uint32_t node = 0; node < TreeFixture12::B; ++node) {
    const std::vector<uint32_t> path = tf.path_to(node);
    std::vector<float> S_branch = in.S0;
    for (size_t s = 0; s < path.size(); ++s) {
      const uint32_t u = path[s];
      Inputs step_in;
      step_in.q.assign(in.q.begin() + static_cast<size_t>(u) * d.kdim(),
                       in.q.begin() + static_cast<size_t>(u + 1u) * d.kdim());
      step_in.k.assign(in.k.begin() + static_cast<size_t>(u) * d.kdim(),
                       in.k.begin() + static_cast<size_t>(u + 1u) * d.kdim());
      step_in.v.assign(in.v.begin() + static_cast<size_t>(u) * d.vdim(),
                       in.v.begin() + static_cast<size_t>(u + 1u) * d.vdim());
      step_in.gd.assign(in.gd.begin() + static_cast<size_t>(u) * d.HV,
                        in.gd.begin() + static_cast<size_t>(u + 1u) * d.HV);
      step_in.beta.assign(in.beta.begin() + static_cast<size_t>(u) * d.HV,
                          in.beta.begin() + static_cast<size_t>(u + 1u) * d.HV);
      std::vector<float> step_out;
      run_inplace(d, step_in, S_branch, step_out, 1u);
      if (u == node) {
        std::memcpy(out_ref.data() + static_cast<size_t>(node) * d.vdim(), step_out.data(),
                    d.vdim() * sizeof(float));
      }
    }
    S_node_ref[node] = std::move(S_branch);
  }

  for (uint32_t swap = 0; swap <= 1u; ++swap) {
    std::vector<float> A(d.state_size(), sentinel());
    std::vector<float> B_buf(d.state_size(), sentinel());
    std::vector<float>& active_S = (swap == 0u) ? A : B_buf;
    std::vector<float>& other_S = (swap == 0u) ? B_buf : A;
    active_S = in.S0;

    std::vector<float> tape_delta(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.vdim(), sentinel());
    std::vector<float> tape_decay(static_cast<size_t>(ARCJET_TAPE_MAX_ROWS) * d.HV, sentinel());
    std::vector<float> out_tree(static_cast<size_t>(TreeFixture12::B) * d.vdim(), sentinel());

    cl_cpu::launch_work_groups(d.wgs(), 64, [&] {
      deltanet_tree_wy_f4_kernel(
          in.q.data(), in.k.data(), reinterpret_cast<const float4*>(in.v.data()), in.gd.data(),
          in.beta.data(), reinterpret_cast<const float4*>(A.data()),
          reinterpret_cast<const float4*>(B_buf.data()), swap,
          reinterpret_cast<float4*>(out_tree.data()), TreeFixture12::B, d.HK, d.DK, d.HV, d.DV / 4u,
          reinterpret_cast<float4*>(tape_delta.data()), tape_decay.data(), tf.anc_packed[0],
          tf.anc_packed[1], tf.anc_packed[2], tf.anc_packed[3], tf.anc_packed[4], tf.anc_packed[5],
          tf.anc_packed[6], tf.anc_packed[7], tf.parent_lo, tf.parent_hi);
    });

    // 1. S_pre is strictly read-only during TreeWY verify!
    ASSERT_TRUE(bit_eq(active_S, in.S0));
    for (float x : other_S) ASSERT_TRUE(is_sentinel(x));

    // 2. Output across all 12 branching nodes matches cloned per-branch recurrence < 1e-5f!
    const float out_diff = max_abs_diff_vec(out_tree, out_ref);
    ASSERT_TRUE(out_diff < 1e-5f);

    // 3. Tape rows >= B untouched.
    for (size_t i = static_cast<size_t>(TreeFixture12::B) * d.vdim(); i < tape_delta.size(); ++i) {
      ASSERT_TRUE(is_sentinel(tape_delta[i]));
    }
    for (size_t i = static_cast<size_t>(TreeFixture12::B) * d.HV; i < tape_decay.size(); ++i) {
      ASSERT_TRUE(is_sentinel(tape_decay[i]));
    }

    // 4. Test packed_path in-place commit for EVERY node (root, interior forks, and all 4 leaves)!
    for (uint32_t node = 0; node < TreeFixture12::B; ++node) {
      const std::vector<uint32_t> path = tf.path_to(node);
      uint32_t path_lo = 0u;
      uint32_t path_hi = 0u;
      pack_tree_path(path, &path_lo, &path_hi);
      const uint32_t commit_n = static_cast<uint32_t>(path.size());

      std::vector<float> A_c = A;
      std::vector<float> B_c = B_buf;
      cl_cpu::launch_work_groups(d.wgs(), 16, [&] {
        deltanet_tape_tree_commit_f4_kernel(
            in.k.data(), reinterpret_cast<const float4*>(tape_delta.data()), tape_decay.data(),
            reinterpret_cast<float4*>(A_c.data()), reinterpret_cast<float4*>(B_c.data()), swap,
            path_lo, path_hi, commit_n, d.HK, d.DK, d.HV, d.DV / 4u);
      });

      const std::vector<float>& committed_S = (swap == 0u) ? A_c : B_c;
      const std::vector<float>& untouched_S = (swap == 0u) ? B_c : A_c;
      const float s_diff = max_abs_diff_vec(committed_S, S_node_ref[node]);
      ASSERT_TRUE(s_diff < 1e-5f);
      for (float x : untouched_S) ASSERT_TRUE(is_sentinel(x));
    }
  }
}

void check_tree_conv1d_and_commit() {
  const TreeFixture12 tf;
  constexpr uint32_t B = TreeFixture12::B;

  // A. DeltaNet causal conv1d (k=4, d=1 -> hist_len=3) with non-trivial x_stride + padded dummy rows
  {
    constexpr uint32_t C = 96u;
    constexpr uint32_t stride = 128u;
    constexpr uint32_t B_pad = 14u;  // includes 2 dummy padded rows (12, 13) with parent=0xF
    const std::vector<float> x = rnd(static_cast<size_t>(B_pad) * stride, 701u, -1.5f, 1.5f);
    const std::vector<float> w = rnd(static_cast<size_t>(C) * 4u, 702u, -0.7f, 0.7f);
    const std::vector<float> ring0 = rnd(3u * C, 703u, -1.2f, 1.2f);

    for (uint32_t conv_pos = 0u; conv_pos < 3u; ++conv_pos) {
      std::vector<float> ring_ro = ring0;
      std::vector<float> raw_tree(static_cast<size_t>(B_pad) * C, sentinel());
      std::vector<float> silu_tree(static_cast<size_t>(B_pad) * C, sentinel());
      cl_cpu::launch_global_ids(C, [&] {
        causal_conv1d_silu_tree_k4_kernel(x.data(), stride, w.data(), raw_tree.data(),
                                          silu_tree.data(), ring_ro.data(), conv_pos, B_pad, C,
                                          tf.parent_lo, tf.parent_hi);
      });
      ASSERT_TRUE(bit_eq(ring_ro, ring0));

      for (uint32_t node = 0u; node < B; ++node) {
        const std::vector<uint32_t> path = tf.path_to(node);
        const uint32_t plen = static_cast<uint32_t>(path.size());
        std::vector<float> x_lin(static_cast<size_t>(plen) * stride, 0.0f);
        for (uint32_t s = 0u; s < plen; ++s) {
          std::memcpy(x_lin.data() + static_cast<size_t>(s) * stride,
                      x.data() + static_cast<size_t>(path[s]) * stride, stride * sizeof(float));
        }
        std::vector<float> ring_ref = ring0;
        std::vector<float> raw_ref(static_cast<size_t>(plen) * C, 0.0f);
        std::vector<float> silu_ref(static_cast<size_t>(plen) * C, 0.0f);
        cl_cpu::launch_global_ids(C, [&] {
          causal_conv1d_silu_k4_kernel(x_lin.data(), stride, w.data(), raw_ref.data(),
                                       silu_ref.data(), ring_ref.data(), conv_pos, plen, C);
        });

        ASSERT_EQ(std::memcmp(raw_tree.data() + static_cast<size_t>(node) * C,
                              raw_ref.data() + static_cast<size_t>(plen - 1u) * C,
                              C * sizeof(float)),
                  0);
        ASSERT_EQ(std::memcmp(silu_tree.data() + static_cast<size_t>(node) * C,
                              silu_ref.data() + static_cast<size_t>(plen - 1u) * C,
                              C * sizeof(float)),
                  0);

        uint32_t path_lo = 0u, path_hi = 0u;
        pack_tree_path(path, &path_lo, &path_hi);
        std::vector<float> ring_commit = ring0;
        cl_cpu::launch_global_ids(C, [&] {
          conv1d_ring_tree_commit_kernel(x.data(), stride, ring_commit.data(), conv_pos, 3u,
                                         path_lo, path_hi, plen, C);
        });
        ASSERT_TRUE(bit_eq(ring_commit, ring_ref));
      }
    }
  }

  // B. Engram dilated causal conv1d (k=4, d=3 -> hist_len=9) + packed_path ring commit
  {
    constexpr uint32_t HC = 4u;
    constexpr uint32_t D = 32u;
    constexpr uint32_t FLAT = HC * D;
    const std::vector<float> res_in = rnd(static_cast<size_t>(B) * FLAT, 801u, -1.0f, 1.0f);
    const std::vector<float> val = rnd(static_cast<size_t>(B) * D, 802u, -1.0f, 1.0f);
    const std::vector<float> gates = rnd(static_cast<size_t>(B) * HC, 803u, 0.0f, 1.0f);
    const std::vector<float> normed = rnd(static_cast<size_t>(B) * FLAT, 804u, -1.5f, 1.5f);
    const std::vector<float> w = rnd(static_cast<size_t>(FLAT) * 4u, 805u, -0.6f, 0.6f);
    const std::vector<float> ring0 = rnd(9u * FLAT, 806u, -1.2f, 1.2f);

    for (uint32_t conv_pos = 0u; conv_pos < 9u; ++conv_pos) {
      std::vector<float> res_tree = res_in;
      std::vector<float> ring_ro = ring0;
      std::vector<float> dbg_tree(static_cast<size_t>(B) * FLAT, sentinel());
      cl_cpu::launch_global_ids(FLAT, [&] {
        engram_dilated_conv_add_tree_k4d3_kernel(res_tree.data(), val.data(), gates.data(),
                                                 normed.data(), w.data(), ring_ro.data(),
                                                 dbg_tree.data(), conv_pos, B, HC, D, tf.parent_lo,
                                                 tf.parent_hi);
      });
      ASSERT_TRUE(bit_eq(ring_ro, ring0));

      for (uint32_t node = 0u; node < B; ++node) {
        const std::vector<uint32_t> path = tf.path_to(node);
        const uint32_t plen = static_cast<uint32_t>(path.size());
        std::vector<float> res_lin(static_cast<size_t>(plen) * FLAT);
        std::vector<float> val_lin(static_cast<size_t>(plen) * D);
        std::vector<float> gates_lin(static_cast<size_t>(plen) * HC);
        std::vector<float> norm_lin(static_cast<size_t>(plen) * FLAT);
        for (uint32_t s = 0u; s < plen; ++s) {
          const uint32_t u = path[s];
          std::memcpy(res_lin.data() + static_cast<size_t>(s) * FLAT,
                      res_in.data() + static_cast<size_t>(u) * FLAT, FLAT * sizeof(float));
          std::memcpy(val_lin.data() + static_cast<size_t>(s) * D,
                      val.data() + static_cast<size_t>(u) * D, D * sizeof(float));
          std::memcpy(gates_lin.data() + static_cast<size_t>(s) * HC,
                      gates.data() + static_cast<size_t>(u) * HC, HC * sizeof(float));
          std::memcpy(norm_lin.data() + static_cast<size_t>(s) * FLAT,
                      normed.data() + static_cast<size_t>(u) * FLAT, FLAT * sizeof(float));
        }
        std::vector<float> ring_ref = ring0;
        std::vector<float> dbg_ref(static_cast<size_t>(plen) * FLAT, 0.0f);
        cl_cpu::launch_global_ids(FLAT, [&] {
          engram_dilated_conv_add_k4d3_kernel(res_lin.data(), val_lin.data(), gates_lin.data(),
                                              norm_lin.data(), w.data(), ring_ref.data(),
                                              dbg_ref.data(), conv_pos, plen, HC, D);
        });

        ASSERT_EQ(std::memcmp(res_tree.data() + static_cast<size_t>(node) * FLAT,
                              res_lin.data() + static_cast<size_t>(plen - 1u) * FLAT,
                              FLAT * sizeof(float)),
                  0);
        ASSERT_EQ(std::memcmp(dbg_tree.data() + static_cast<size_t>(node) * FLAT,
                              dbg_ref.data() + static_cast<size_t>(plen - 1u) * FLAT,
                              FLAT * sizeof(float)),
                  0);

        uint32_t path_lo = 0u, path_hi = 0u;
        pack_tree_path(path, &path_lo, &path_hi);
        std::vector<float> ring_commit = ring0;
        cl_cpu::launch_global_ids(FLAT, [&] {
          conv1d_ring_tree_commit_kernel(normed.data(), FLAT, ring_commit.data(), conv_pos, 9u,
                                         path_lo, path_hi, plen, FLAT);
        });
        ASSERT_TRUE(bit_eq(ring_commit, ring_ref));
      }
    }
  }
}

// Replay semantics of a conv ring: restore the snapshot, then run the production
// mtp_conv1d_state_advance_kernel for commit_n rows. conv1d_ring_rewind_kernel must be bitwise equal.
void check_conv_rewind(uint32_t hist, uint32_t channels, uint32_t x_stride, uint32_t seed) {
  const std::vector<float> x = rnd(static_cast<size_t>(8) * x_stride, seed, -2.0f, 2.0f);
  const std::vector<float> snap = rnd(static_cast<size_t>(hist) * channels, seed + 1, -2.0f, 2.0f);
  for (uint32_t pos = 0; pos < hist; ++pos) {
    for (uint32_t commit_n = 1; commit_n <= 5; ++commit_n) {
      std::vector<float> ring_replay = snap;
      cl_cpu::launch_global_ids(channels, [&] {
        mtp_conv1d_state_advance_kernel(x.data(), x_stride, ring_replay.data(), pos, hist, commit_n,
                                        channels);
      });
      std::vector<float> ring_rewind(static_cast<size_t>(hist) * channels, sentinel());
      cl_cpu::launch_global_ids(channels, [&] {
        conv1d_ring_rewind_kernel(x.data(), x_stride, snap.data(), ring_rewind.data(), pos, hist,
                                  commit_n, channels);
      });
      ASSERT_TRUE(bit_eq(ring_replay, ring_rewind));
    }
  }
}

}  // namespace

ARCJET_TEST(tape_cl_emu_pingpong_and_rewind_production_dims) {
  check_deltanet(Dims{16, 128, 32, 128}, 22, /*exhaustive=*/false);  // Qwen4-35B-A3B: 64 work-groups
}

ARCJET_TEST(tape_cl_emu_pingpong_and_rewind_small_dims) {
  check_deltanet(Dims{4, 128, 8, 128}, 11, /*exhaustive=*/true);
  check_deltanet(Dims{2, 32, 4, 64}, 33, /*exhaustive=*/true);
}

ARCJET_TEST(tape_cl_emu_t13_v2_inplace_and_pingpong_production_dims) {
  check_deltanet_v2(Dims{16, 128, 32, 128}, 122, /*exhaustive=*/false);
}

ARCJET_TEST(tape_cl_emu_t13_v2_inplace_and_pingpong_small_dims) {
  check_deltanet_v2(Dims{4, 128, 8, 128}, 111, /*exhaustive=*/true);
  check_deltanet_v2(Dims{2, 32, 4, 64}, 133, /*exhaustive=*/true);
  check_deltanet_v2(Dims{2, 30, 4, 64}, 144, /*exhaustive=*/true);  // tail: head_k_dim % 4 != 0
  check_deltanet_v2(Dims{2, 32, 3, 192}, 155, /*exhaustive=*/false);  // 3 tiles/head (9 WGs)
}

ARCJET_TEST(tape_cl_emu_tree_wy_branching_b12_and_packed_path_commit) {
  check_tree_wy_deltanet(Dims{16, 128, 32, 128}, 101);  // Production 35B-A3B 64 WGs
  check_tree_wy_deltanet(Dims{2, 32, 4, 64}, 202);      // Mini-model 4 WGs (DK=32, DV=64)
}

ARCJET_TEST(tape_cl_emu_tree_conv1d_k4_and_dilated_k4d3_and_ring_commit) {
  check_tree_conv1d_and_commit();
}

ARCJET_TEST(tape_cl_emu_conv_ring_rewind_matches_restore_plus_advance) {
  check_conv_rewind(3, 200, 300, 44);   // DeltaNet conv1d ring (kernel 4 -> 3 taps), fused qkvz stride
  check_conv_rewind(9, 160, 160, 55);   // Engram conv1d ring ((4-1)*3 = 9 taps)
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
