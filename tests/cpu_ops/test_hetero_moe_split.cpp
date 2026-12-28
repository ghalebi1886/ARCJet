#include "arcjet/cpu_ops.h"
#include "cpu_moe_worker.h"
#include "hetero_sync.h"
#include "test_harness.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

namespace {
std::atomic<bool> g_track_heap_allocs{false};
std::atomic<uint64_t> g_heap_alloc_count{0};
}  // namespace

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_TEST_ALLOC_NOINLINE __attribute__((noinline))
#else
#define ARCJET_TEST_ALLOC_NOINLINE
#endif

ARCJET_TEST_ALLOC_NOINLINE void* operator new(std::size_t sz) {
  if (g_track_heap_allocs.load(std::memory_order_relaxed)) {
    g_heap_alloc_count.fetch_add(1ULL, std::memory_order_relaxed);
  }
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (!p) throw std::bad_alloc();
  return p;
}

ARCJET_TEST_ALLOC_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_TEST_ALLOC_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace arcjet;
using namespace arcjet::cpu;
using namespace arcjet::runtime;

namespace {

double row_cosine_similarity(const float* a, const float* b, size_t n) {
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double va = static_cast<double>(a[i]);
    const double vb = static_cast<double>(b[i]);
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  if (na <= 0.0 || nb <= 0.0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

float row_max_abs_err(const float* a, const float* b, size_t n) {
  float mx = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    mx = std::max(mx, std::fabs(a[i] - b[i]));
  }
  return mx;
}

/// Pack deterministic synthetic `W4_XE(g32)` 3D expert stack `[E, N, K]`.
std::vector<uint8_t> make_synthetic_w4_xe_stack(uint32_t E,
                                                uint32_t N,
                                                uint32_t K,
                                                float base_scale,
                                                uint32_t seed_base,
                                                bool has_zp = false) {
  constexpr size_t kGs = 32;
  const size_t per_exp = w4_xe_bytes(N, K, kGs, has_zp);
  const size_t num_kg = K / kGs;
  std::vector<uint8_t> out(E * per_exp, 0);
  std::vector<uint8_t> q(static_cast<size_t>(N) * K);
  std::vector<uint16_t> sc(static_cast<size_t>(N) * num_kg);
  std::vector<uint16_t> zp(has_zp ? static_cast<size_t>(N) * num_kg : 0);

  for (uint32_t e = 0; e < E; ++e) {
    uint32_t s = seed_base + e * 7919u + 101u;
    for (size_t i = 0; i < q.size(); ++i) {
      s = s * 1664525u + 1013904223u;
      q[i] = static_cast<uint8_t>((s >> 20) & 0x0Fu);
    }
    for (size_t i = 0; i < sc.size(); ++i) {
      s = s * 1664525u + 1013904223u;
      const float mag = base_scale * (0.5f + 0.5f * static_cast<float>((s >> 16) & 0xFFu) / 255.0f);
      sc[i] = fp32_to_fp16(mag / 8.0f);
      if (has_zp) {
        zp[i] = fp32_to_fp16(7.5f * (mag / 8.0f));
      }
    }
    pack_w4_xe(q.data(), sc.data(), has_zp ? zp.data() : nullptr, out.data() + e * per_exp, N, K,
               kGs);
  }
  return out;
}

/// Pack deterministic synthetic `IQ4_XS_XE` 3D expert stack `[E, N, K]` (`K % 256 == 0`).
std::vector<uint8_t> make_synthetic_iq4_xs_xe_stack(uint32_t E,
                                                    uint32_t N,
                                                    uint32_t K,
                                                    float base_scale,
                                                    uint32_t seed_base) {
  const size_t per_exp = iq4_xs_xe_bytes(N, K);
  const size_t k_blocks_256 = K / 256;
  std::vector<uint8_t> out(E * per_exp, 0);
  std::vector<uint8_t> gguf_raw(static_cast<size_t>(N) * k_blocks_256 * 136u, 0);

  for (uint32_t e = 0; e < E; ++e) {
    uint32_t s = seed_base + e * 6151u + 37u;
    for (uint32_t r = 0; r < N; ++r) {
      for (size_t sb = 0; sb < k_blocks_256; ++sb) {
        uint8_t* blk = gguf_raw.data() + (r * k_blocks_256 + sb) * 136u;
        s = s * 1664525u + 1013904223u;
        const float d_val =
            (base_scale / (127.0f * 24.0f)) * (0.6f + 0.4f * static_cast<float>(s & 0xFFu) / 255.0f);
        const uint16_t d16 = fp32_to_fp16(d_val);
        blk[0] = static_cast<uint8_t>(d16 & 0xFFu);
        blk[1] = static_cast<uint8_t>(d16 >> 8);

        uint16_t sh = 0;
        uint8_t sl[4] = {};
        for (int ib = 0; ib < 8; ++ib) {
          s = s * 1664525u + 1013904223u;
          const uint32_t ls = 12u + ((s >> 18) % 41u);  // [12..52] -> ls - 32 in [-20..+20]
          sl[ib / 2] |= static_cast<uint8_t>((ls & 0x0Fu) << (4 * (ib & 1)));
          sh |= static_cast<uint16_t>(((ls >> 4) & 0x03u) << (2 * ib));
        }
        blk[2] = static_cast<uint8_t>(sh & 0xFFu);
        blk[3] = static_cast<uint8_t>(sh >> 8);
        std::memcpy(blk + 4, sl, 4);
        for (int j = 0; j < 128; ++j) {
          s = s * 1664525u + 1013904223u;
          blk[8 + j] = static_cast<uint8_t>((s >> 16) & 0xFFu);
        }
      }
    }
    pack_iq4_xs_xe_from_gguf(gguf_raw.data(), out.data() + e * per_exp, N, K);
  }
  return out;
}

/// Pre-dequantized 3D routed expert tensor cache for fast independent FP32 test oracle runs.
struct DequantRoutedOracleWeights {
  uint32_t E = 0;
  uint32_t H = 0;
  uint32_t I = 0;
  std::vector<float> wg;
  std::vector<float> wu;
  std::vector<float> wd;
};

DequantRoutedOracleWeights dequant_routed_stack_for_oracle(const uint8_t* packed_gate,
                                                           const uint8_t* packed_up,
                                                           const uint8_t* packed_down,
                                                           ArcjetDType dtype,
                                                           uint16_t gs,
                                                           bool has_zp,
                                                           uint32_t E,
                                                           uint32_t H,
                                                           uint32_t I) {
  const size_t gu_bytes =
      (dtype == ArcjetDType::W4_XE) ? w4_xe_bytes(I, H, gs, has_zp) : iq4_xs_xe_bytes(I, H);
  const size_t dn_bytes =
      (dtype == ArcjetDType::W4_XE) ? w4_xe_bytes(H, I, gs, has_zp) : iq4_xs_xe_bytes(H, I);

  DequantRoutedOracleWeights out{};
  out.E = E;
  out.H = H;
  out.I = I;
  out.wg.resize(static_cast<size_t>(E) * I * H);
  out.wu.resize(static_cast<size_t>(E) * I * H);
  out.wd.resize(static_cast<size_t>(E) * H * I);
  for (uint32_t e = 0; e < E; ++e) {
    ASSERT_TRUE(dequant_matrix(dtype, packed_gate + e * gu_bytes,
                               out.wg.data() + static_cast<size_t>(e) * I * H, I, H, gs, has_zp));
    ASSERT_TRUE(dequant_matrix(dtype, packed_up + e * gu_bytes,
                               out.wu.data() + static_cast<size_t>(e) * I * H, I, H, gs, has_zp));
    ASSERT_TRUE(dequant_matrix(dtype, packed_down + e * dn_bytes,
                               out.wd.data() + static_cast<size_t>(e) * H * I, H, I, gs, has_zp));
  }
  return out;
}

void eval_dequant_routed_oracle(const DequantRoutedOracleWeights& w,
                                uint32_t M,
                                uint32_t top_k,
                                const float* x,
                                const uint32_t* exp_ids,
                                const float* exp_weights,
                                float* y_out) {
  const uint32_t H = w.H;
  const uint32_t I = w.I;
  std::vector<float> g_buf(I);
  std::vector<float> u_buf(I);
  std::vector<float> o_buf(H);
  std::memset(y_out, 0, static_cast<size_t>(M) * H * sizeof(float));

  for (uint32_t m = 0; m < M; ++m) {
    const float* xm = x + static_cast<size_t>(m) * H;
    float* ym = y_out + static_cast<size_t>(m) * H;
    for (uint32_t k = 0; k < top_k; ++k) {
      const uint32_t e = exp_ids[m * top_k + k];
      const float wt = exp_weights[m * top_k + k];
      gemv_f32_nt(xm, w.wg.data() + static_cast<size_t>(e) * I * H, g_buf.data(), I, H);
      gemv_f32_nt(xm, w.wu.data() + static_cast<size_t>(e) * I * H, u_buf.data(), I, H);
      for (uint32_t i = 0; i < I; ++i) {
        g_buf[i] = silu_f32(g_buf[i]) * u_buf[i];
      }
      gemv_f32_nt(g_buf.data(), w.wd.data() + static_cast<size_t>(e) * H * I, o_buf.data(), H, I);
      for (uint32_t h = 0; h < H; ++h) {
        ym[h] += wt * o_buf[h];
      }
    }
  }
}

}  // namespace

ARCJET_TEST(pcore_cpulist_discovery_excludes_lpe_cpu14_15) {
  auto parsed = parse_linux_cpulist("0-5\n");
  ASSERT_EQ(parsed.size(), static_cast<size_t>(6));
  for (uint32_t i = 0; i < 6; ++i) {
    ASSERT_EQ(parsed[i], i);
  }

  auto mixed = parse_linux_cpulist("0-3, 8-9, 2");
  ASSERT_EQ(mixed.size(), static_cast<size_t>(6));
  ASSERT_EQ(mixed[0], 0u);
  ASSERT_EQ(mixed[3], 3u);
  ASSERT_EQ(mixed[4], 8u);
  ASSERT_EQ(mixed[5], 9u);

  auto all16 = parse_linux_cpulist("0-15");
  auto p6 = filter_pcore_cpus(all16, 16, 6);
  ASSERT_EQ(p6.size(), static_cast<size_t>(6));
  for (uint32_t c : p6) {
    ASSERT_TRUE(c < 6u);
    ASSERT_TRUE(c != 14u && c != 15u);
  }

  auto tail_only = filter_pcore_cpus({12u, 13u, 14u, 15u}, 16, 6);
  ASSERT_EQ(tail_only.size(), static_cast<size_t>(2));
  ASSERT_EQ(tail_only[0], 12u);
  ASSERT_EQ(tail_only[1], 13u);
}

ARCJET_TEST(hetero_sync_mailbox_40_layers_footprint_and_raii_abort) {
  ASSERT_TRUE(sizeof(HeteroSyncMailbox) <= kHeteroMaxMailboxBytes);
  ASSERT_TRUE(validate_host_handoff_bytes(0, sizeof(HeteroSyncMailbox)).ok());

  HeteroMailboxOwner mb_owner;
  ASSERT_TRUE(mb_owner.init(nullptr).ok());
  ASSERT_TRUE(mb_owner.allocated_bytes() <= kHeteroMaxMailboxBytes);
  HeteroSyncMailbox* mb = mb_owner.get();
  ASSERT_TRUE(mb != nullptr);

  std::thread consumer([mb]() {
    HeteroMailboxShutdownGuard shutdown_guard(mb);
    for (uint64_t ep = 1; ep <= 40; ++ep) {
      if (!mb->consumer_wait_ready(ep)) break;
      auto& slot = mb->slot_for_epoch(ep);
      const auto& req = slot.request;
      const auto* in_f32 = static_cast<const float*>(req.input_act_ptr);
      for (uint32_t m = 0; m < req.M; ++m) {
        for (uint32_t h = 0; h < req.hidden_size; ++h) {
          const float v = in_f32[m * req.hidden_size + h] + static_cast<float>(req.layer_idx + 1u);
          req.cpu_out_fp16_ptr[m * req.hidden_size + h] = fp32_to_fp16(v);
        }
      }
      mb->consumer_complete_epoch(ep, ErrorCode::OK);
    }
  });

  constexpr uint32_t kH = 256;
  for (uint32_t l = 0; l < 40; ++l) {
    const uint32_t M = (l % 8u) + 1u;
    const uint64_t ep = mb->allocate_epoch();
    float* in_buf = mb->slot_input_f32(ep);
    uint16_t* out_buf = mb->slot_output_fp16(ep);
    for (uint32_t i = 0; i < M * kH; ++i) {
      in_buf[i] = 0.25f * static_cast<float>((i + l) % 17u);
    }

    HeteroLayerRequest req{};
    req.layer_idx = l;
    req.M = M;
    req.hidden_size = kH;
    req.top_k = 8;
    req.epoch = ep;
    req.input_act_ptr = in_buf;
    req.cpu_out_fp16_ptr = out_buf;
    for (uint32_t i = 0; i < M * 8u; ++i) {
      req.active_expert_ids[i] = (l + i) % 16u;
      req.expert_weights[i] = 0.125f;
    }

    auto pub = mb->publish_layer(req);
    ASSERT_TRUE(pub.ok());
    HeteroLayerWaitGuard wait_guard(mb, pub.value());
    ASSERT_TRUE(wait_guard.wait().ok());

    for (uint32_t i = 0; i < M * kH; ++i) {
      const float expected = 0.25f * static_cast<float>((i + l) % 17u) + static_cast<float>(l + 1u);
      ASSERT_NEAR(fp16_to_fp32(out_buf[i]), expected, 1e-2f);
    }
  }
  consumer.join();

  mb->reset();
  std::thread abort_consumer([mb]() {
    if (mb->consumer_wait_ready(1)) {
      auto& slot = mb->slot_for_epoch(1);
      slot.request.cpu_out_fp16_ptr[0] = fp32_to_fp16(42.0f);
      mb->consumer_complete_epoch(1, ErrorCode::OK);
    }
    ASSERT_TRUE(!mb->consumer_wait_ready(2));
  });

  {
    const uint64_t ep = mb->allocate_epoch();
    HeteroLayerRequest req{};
    req.layer_idx = 0;
    req.M = 1;
    req.hidden_size = 16;
    req.top_k = 1;
    req.epoch = ep;
    req.input_act_ptr = mb->slot_input_f32(ep);
    req.cpu_out_fp16_ptr = mb->slot_output_fp16(ep);
    auto pub = mb->publish_layer(req);
    ASSERT_TRUE(pub.ok());
    HeteroLayerWaitGuard early_exit_guard(mb, pub.value());
  }
  ASSERT_TRUE(mb->is_aborted());
  abort_consumer.join();
}

ARCJET_TEST(thp_weight_slab_2mib_alignment_and_6gib_headroom_guard) {
  constexpr uint64_t kGiB = 1024ULL * 1024 * 1024;
  ThpWeightSlab slab;

  // Simulated 6.001 GiB available for a 4 MiB request -> drops below 6 GiB floor -> MUST fail!
  auto bad = slab.allocate(4ULL * 1024 * 1024, 6ULL * kGiB, 6ULL * kGiB + 1ULL * 1024 * 1024);
  ASSERT_TRUE(!bad.ok());
  ASSERT_EQ(bad.error(), ErrorCode::OUT_OF_MEMORY);

  // Simulated 12 GiB available -> succeeds and aligns to exact 2 MiB boundary!
  auto ok = slab.allocate(3ULL * 1024 * 1024, 6ULL * kGiB, 12ULL * kGiB);
  ASSERT_TRUE(ok.ok());
  ASSERT_TRUE(slab.data() != nullptr);
  ASSERT_EQ(reinterpret_cast<uintptr_t>(slab.data()) % kCpuMoeThpAlignBytes, static_cast<uintptr_t>(0));
  ASSERT_EQ(slab.mapped_bytes(), static_cast<size_t>(4ULL * 1024 * 1024));
  slab.release();
  ASSERT_TRUE(slab.data() == nullptr);

  // Overflow & unaligned-split rejection checks (CODING_STANDARDS.md §5.3)
  uint8_t dummy = 0;
  PackedExpertTripletView bad_view{};
  bad_view.gate_data = &dummy;
  bad_view.up_data = &dummy;
  bad_view.down_data = &dummy;
  bad_view.num_experts = 0x40000000u;
  bad_view.hidden_size = 65536u;
  bad_view.total_intermediate_size = 65536u;
  ASSERT_TRUE(!split_expert_weights_for_cpu(bad_view, 32768u, true).ok());

  PackedExpertTripletView u64_ovf_view = bad_view;
  u64_ovf_view.num_experts = 0xFFFFFFFFu;
  u64_ovf_view.hidden_size = 0x40000000u;
  u64_ovf_view.total_intermediate_size = 0x40000000u;
  ASSERT_TRUE(!split_expert_weights_for_cpu(u64_ovf_view, 0x20000000u, true).ok());

  // IQ4_XS_XE split crossing a 256-column super-block boundary (e.g. I_total=1024, I_gpu=320)
  // MUST be rejected cleanly rather than silently corrupting super-block d scales!
  PackedExpertTripletView cross_sb_view{};
  cross_sb_view.gate_data = &dummy;
  cross_sb_view.up_data = &dummy;
  cross_sb_view.down_data = &dummy;
  cross_sb_view.gate_up_dtype = ArcjetDType::IQ4_XS_XE;
  cross_sb_view.down_dtype = ArcjetDType::IQ4_XS_XE;
  cross_sb_view.num_experts = 2;
  cross_sb_view.hidden_size = 512;
  cross_sb_view.total_intermediate_size = 1024;
  ASSERT_TRUE(!split_expert_weights_for_cpu(cross_sb_view, 320u, true).ok());
}

ARCJET_TEST(exact_split_equivalence_320_192_w4_xe_g32_and_iq4_xs_xe) {
  constexpr uint32_t kE = 16;
  constexpr uint32_t kH = 2048;
  constexpr uint32_t kI = 512;
  constexpr uint32_t kIGpu = 320;
  constexpr uint32_t kICpu = 192;
  constexpr uint32_t kTopK = 8;
  const uint32_t kBatchSizes[] = {1, 4, 5, 8, 16};

  for (ArcjetDType dtype : {ArcjetDType::W4_XE, ArcjetDType::IQ4_XS_XE}) {
    const std::vector<uint8_t> gate_full =
        (dtype == ArcjetDType::W4_XE) ? make_synthetic_w4_xe_stack(kE, kI, kH, 0.025f, 1001u)
                                      : make_synthetic_iq4_xs_xe_stack(kE, kI, kH, 0.025f, 2001u);
    const std::vector<uint8_t> up_full =
        (dtype == ArcjetDType::W4_XE) ? make_synthetic_w4_xe_stack(kE, kI, kH, 0.025f, 3001u)
                                      : make_synthetic_iq4_xs_xe_stack(kE, kI, kH, 0.025f, 4001u);
    const std::vector<uint8_t> down_full =
        (dtype == ArcjetDType::W4_XE) ? make_synthetic_w4_xe_stack(kE, kH, kI, 0.025f, 5001u)
                                      : make_synthetic_iq4_xs_xe_stack(kE, kH, kI, 0.025f, 6001u);

    PackedExpertTripletView view{};
    view.gate_data = gate_full.data();
    view.up_data = up_full.data();
    view.down_data = down_full.data();
    view.gate_up_dtype = dtype;
    view.down_dtype = dtype;
    view.gate_up_group_size = 32;
    view.down_group_size = 32;
    view.num_experts = kE;
    view.hidden_size = kH;
    view.total_intermediate_size = kI;

    auto split_res = split_expert_weights_for_cpu(view, kIGpu, /*extract_gpu_slice=*/true);
    ASSERT_TRUE(split_res.ok());
    const auto& split = split_res.value();
    ASSERT_EQ(split.gpu_intermediate_size, kIGpu);
    ASSERT_EQ(split.cpu_intermediate_size, kICpu);

    // Zero RAM duplication check on W4_XE(g32): GPU bytes + CPU bytes == full monolithic bytes!
    if (dtype == ArcjetDType::W4_XE) {
      ASSERT_EQ(split.gpu_gate.size() + split.cpu_gate.size(), gate_full.size());
      ASSERT_EQ(split.gpu_up.size() + split.cpu_up.size(), up_full.size());
      ASSERT_EQ(split.gpu_down.size() + split.cpu_down.size(), down_full.size());
    }

    const auto mono_oracle = dequant_routed_stack_for_oracle(
        gate_full.data(), up_full.data(), down_full.data(), dtype, 32, false, kE, kH, kI);
    const auto gpu_oracle = dequant_routed_stack_for_oracle(
        split.gpu_gate.data(), split.gpu_up.data(), split.gpu_down.data(), dtype, 32, false, kE, kH,
        kIGpu);

    HeteroMailboxOwner mb_owner;
    ASSERT_TRUE(mb_owner.init(nullptr).ok());
    HeteroSyncMailbox* mb = mb_owner.get();

    CpuMoeConfig cfg{};
    cfg.num_layers = 1;
    cfg.num_experts = kE;
    cfg.hidden_size = kH;
    cfg.total_intermediate_size = kI;
    cfg.gpu_intermediate_size = kIGpu;
    cfg.max_tokens = 16;
    cfg.max_top_k = kTopK;
    cfg.gate_up_dtype = dtype;
    cfg.down_dtype = dtype;
    cfg.gate_up_group_size = 32;
    cfg.down_group_size = 32;
    cfg.num_threads = 4;

    CpuMoeWorker worker;
    ASSERT_TRUE(worker.init(cfg, mb).ok());
    ASSERT_EQ(worker.cpu_intermediate_size(), kICpu);
    ASSERT_TRUE(worker.load_layer_from_packed(0, view, nullptr).ok());

    for (uint32_t M : kBatchSizes) {
      std::vector<float> x(static_cast<size_t>(M) * kH);
      for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 0.35f * std::sin(0.071f * static_cast<float>(i + M * 13u));
      }

      std::vector<uint32_t> exp_ids(static_cast<size_t>(M) * kTopK);
      std::vector<float> exp_weights(static_cast<size_t>(M) * kTopK);
      std::vector<float> r_logits(kE), probs(kE);
      std::vector<uint32_t> idx_scr(kE);
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t e = 0; e < kE; ++e) {
          r_logits[e] = std::cos(0.41f * static_cast<float>(e * 7u + m * 3u + 1u));
        }
        moe_router_topk_softmax(r_logits.data(), kE, kTopK, exp_ids.data() + m * kTopK,
                                exp_weights.data() + m * kTopK, probs.data(), idx_scr.data());
      }

      std::vector<float> y_mono(static_cast<size_t>(M) * kH, 0.0f);
      eval_dequant_routed_oracle(mono_oracle, M, kTopK, x.data(), exp_ids.data(),
                                 exp_weights.data(), y_mono.data());

      std::vector<float> y_gpu(static_cast<size_t>(M) * kH, 0.0f);
      eval_dequant_routed_oracle(gpu_oracle, M, kTopK, x.data(), exp_ids.data(),
                                 exp_weights.data(), y_gpu.data());

      // 3. CPU slice I_cpu = 192 via HeteroSyncMailbox + background CpuMoeWorker pool
      const uint64_t ep = mb->allocate_epoch();
      float* mb_in = mb->slot_input_f32(ep);
      uint16_t* mb_out = mb->slot_output_fp16(ep);
      std::memcpy(mb_in, x.data(), x.size() * sizeof(float));

      HeteroLayerRequest req{};
      req.layer_idx = 0;
      req.M = M;
      req.hidden_size = kH;
      req.top_k = kTopK;
      req.epoch = ep;
      req.input_act_ptr = mb_in;
      req.cpu_out_fp16_ptr = mb_out;
      std::memcpy(req.active_expert_ids, exp_ids.data(), exp_ids.size() * sizeof(uint32_t));
      std::memcpy(req.expert_weights, exp_weights.data(), exp_weights.size() * sizeof(float));

      auto pub = mb->publish_layer(req);
      ASSERT_TRUE(pub.ok());
      HeteroLayerWaitGuard guard(mb, pub.value());
      ASSERT_TRUE(guard.wait().ok());

      // 4. Combine Y_total = Y_gpu + Y_cpu and assert max_abs_err < 1e-4 & cos >= 0.999999 per row!
      std::vector<float> y_total(static_cast<size_t>(M) * kH, 0.0f);
      for (size_t i = 0; i < y_total.size(); ++i) {
        y_total[i] = y_gpu[i] + fp16_to_fp32(mb_out[i]);
      }

      for (uint32_t m = 0; m < M; ++m) {
        const float* ref_row = y_mono.data() + static_cast<size_t>(m) * kH;
        const float* got_row = y_total.data() + static_cast<size_t>(m) * kH;
        const float err = row_max_abs_err(ref_row, got_row, kH);
        const double cos_sim = row_cosine_similarity(ref_row, got_row, kH);
        ASSERT_TRUE(err < 1e-4f);
        ASSERT_TRUE(cos_sim >= 0.999999);
      }
    }
  }
}

ARCJET_TEST(shared_expert_coexecution_matches_monolithic_moe_shared_oracle) {
  constexpr uint32_t kE = 16;
  constexpr uint32_t kH = 2048;
  constexpr uint32_t kI = 512;
  constexpr uint32_t kIGpu = 320;
  constexpr uint32_t kIShared = 512;
  constexpr uint32_t kTopK = 8;
  const uint32_t kBatchSizes[] = {1, 4, 16};

  for (ArcjetDType dtype : {ArcjetDType::W4_XE, ArcjetDType::IQ4_XS_XE}) {
    const std::vector<uint8_t> gate_full =
        (dtype == ArcjetDType::W4_XE) ? make_synthetic_w4_xe_stack(kE, kI, kH, 0.022f, 7101u)
                                      : make_synthetic_iq4_xs_xe_stack(kE, kI, kH, 0.022f, 7201u);
    const std::vector<uint8_t> up_full =
        (dtype == ArcjetDType::W4_XE) ? make_synthetic_w4_xe_stack(kE, kI, kH, 0.022f, 7301u)
                                      : make_synthetic_iq4_xs_xe_stack(kE, kI, kH, 0.022f, 7401u);
    const std::vector<uint8_t> down_full =
        (dtype == ArcjetDType::W4_XE) ? make_synthetic_w4_xe_stack(kE, kH, kI, 0.022f, 7501u)
                                      : make_synthetic_iq4_xs_xe_stack(kE, kH, kI, 0.022f, 7601u);

    const std::vector<uint8_t> sh_gate_pk =
        (dtype == ArcjetDType::W4_XE) ? make_synthetic_w4_xe_stack(1, kIShared, kH, 0.022f, 8101u)
                                      : make_synthetic_iq4_xs_xe_stack(1, kIShared, kH, 0.022f, 8201u);
    const std::vector<uint8_t> sh_up_pk =
        (dtype == ArcjetDType::W4_XE) ? make_synthetic_w4_xe_stack(1, kIShared, kH, 0.022f, 8301u)
                                      : make_synthetic_iq4_xs_xe_stack(1, kIShared, kH, 0.022f, 8401u);
    const std::vector<uint8_t> sh_down_pk =
        (dtype == ArcjetDType::W4_XE) ? make_synthetic_w4_xe_stack(1, kH, kIShared, 0.022f, 8501u)
                                      : make_synthetic_iq4_xs_xe_stack(1, kH, kIShared, 0.022f, 8601u);

    std::vector<float> sh_gate_scalar(kH);
    for (uint32_t h = 0; h < kH; ++h) {
      sh_gate_scalar[h] = 0.03f * std::cos(0.113f * static_cast<float>(h + 3u));
    }

    std::vector<float> w_router(static_cast<size_t>(kE) * kH);
    for (size_t i = 0; i < w_router.size(); ++i) {
      w_router[i] = 0.04f * std::sin(0.053f * static_cast<float>(i + 7u));
    }

    PackedExpertTripletView routed_view{};
    routed_view.gate_data = gate_full.data();
    routed_view.up_data = up_full.data();
    routed_view.down_data = down_full.data();
    routed_view.gate_up_dtype = dtype;
    routed_view.down_dtype = dtype;
    routed_view.gate_up_group_size = 32;
    routed_view.down_group_size = 32;
    routed_view.num_experts = kE;
    routed_view.hidden_size = kH;
    routed_view.total_intermediate_size = kI;

    PackedSharedExpertView shared_view{};
    shared_view.gate_scalar_f32 = sh_gate_scalar.data();
    shared_view.gate_data = sh_gate_pk.data();
    shared_view.up_data = sh_up_pk.data();
    shared_view.down_data = sh_down_pk.data();
    shared_view.gate_up_dtype = dtype;
    shared_view.down_dtype = dtype;
    shared_view.gate_up_group_size = 32;
    shared_view.down_group_size = 32;
    shared_view.hidden_size = kH;
    shared_view.shared_intermediate_size = kIShared;

    auto split_res = split_expert_weights_for_cpu(routed_view, kIGpu, /*extract_gpu_slice=*/true);
    ASSERT_TRUE(split_res.ok());
    const auto& split = split_res.value();
    const auto gpu_oracle = dequant_routed_stack_for_oracle(
        split.gpu_gate.data(), split.gpu_up.data(), split.gpu_down.data(), dtype, 32, false, kE, kH,
        kIGpu);

    // Prepare dequantized FP32 weights for ARCJet's canonical moe_shared_expert_forward oracle
    const size_t gu_b =
        (dtype == ArcjetDType::W4_XE) ? w4_xe_bytes(kI, kH, 32, false) : iq4_xs_xe_bytes(kI, kH);
    const size_t dn_b =
        (dtype == ArcjetDType::W4_XE) ? w4_xe_bytes(kH, kI, 32, false) : iq4_xs_xe_bytes(kH, kI);
    std::vector<float> weg_f32(static_cast<size_t>(kE) * kI * kH);
    std::vector<float> weu_f32(static_cast<size_t>(kE) * kI * kH);
    std::vector<float> wed_f32(static_cast<size_t>(kE) * kH * kI);
    for (uint32_t e = 0; e < kE; ++e) {
      ASSERT_TRUE(dequant_matrix(dtype, gate_full.data() + e * gu_b,
                                 weg_f32.data() + static_cast<size_t>(e) * kI * kH, kI, kH, 32, false));
      ASSERT_TRUE(dequant_matrix(dtype, up_full.data() + e * gu_b,
                                 weu_f32.data() + static_cast<size_t>(e) * kI * kH, kI, kH, 32, false));
      ASSERT_TRUE(dequant_matrix(dtype, down_full.data() + e * dn_b,
                                 wed_f32.data() + static_cast<size_t>(e) * kH * kI, kH, kI, 32, false));
    }
    std::vector<float> wshg_f32(static_cast<size_t>(kIShared) * kH);
    std::vector<float> wshu_f32(static_cast<size_t>(kIShared) * kH);
    std::vector<float> wshd_f32(static_cast<size_t>(kH) * kIShared);
    ASSERT_TRUE(dequant_matrix(dtype, sh_gate_pk.data(), wshg_f32.data(), kIShared, kH, 32, false));
    ASSERT_TRUE(dequant_matrix(dtype, sh_up_pk.data(), wshu_f32.data(), kIShared, kH, 32, false));
    ASSERT_TRUE(dequant_matrix(dtype, sh_down_pk.data(), wshd_f32.data(), kH, kIShared, 32, false));

    MoeWeights ref_mw{w_router.data(),        weg_f32.data(),  weu_f32.data(),  wed_f32.data(),
                      sh_gate_scalar.data(),  wshg_f32.data(), wshu_f32.data(), wshd_f32.data()};

    CpuMoeConfig cfg{};
    cfg.num_layers = 1;
    cfg.num_experts = kE;
    cfg.hidden_size = kH;
    cfg.total_intermediate_size = kI;
    cfg.gpu_intermediate_size = kIGpu;
    cfg.shared_intermediate_size = kIShared;
    cfg.has_shared_expert = true;
    cfg.gate_up_dtype = dtype;
    cfg.down_dtype = dtype;
    cfg.shared_gate_up_dtype = dtype;
    cfg.shared_down_dtype = dtype;
    cfg.num_threads = 4;

    HeteroMailboxOwner mb_owner;
    ASSERT_TRUE(mb_owner.init(nullptr).ok());
    HeteroSyncMailbox* mb = mb_owner.get();

    CpuMoeWorker worker;
    ASSERT_TRUE(worker.init(cfg, mb).ok());
    ASSERT_TRUE(worker.load_layer_from_packed(0, routed_view, &shared_view).ok());

    std::vector<float> ref_fscr(moe_forward_scratch_floats(kE, kTopK, kH, kI, kIShared));
    std::vector<uint32_t> ref_iscr(kE + kTopK);

    for (uint32_t M : kBatchSizes) {
      std::vector<float> x(static_cast<size_t>(M) * kH);
      for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 0.30f * std::sin(0.089f * static_cast<float>(i + M * 19u));
      }

      // 1. Independent monolithic moe_shared_expert_forward oracle
      std::vector<float> y_mono(static_cast<size_t>(M) * kH, 0.0f);
      moe_shared_expert_forward(x.data(), ref_mw, y_mono.data(), ref_fscr.data(), ref_iscr.data(),
                                M, kH, kE, kTopK, kI, kIShared);

      // Compute exact same router top-8 IDs & weights for GPU (I_gpu=320 routed) + CPU
      std::vector<uint32_t> exp_ids(static_cast<size_t>(M) * kTopK);
      std::vector<float> exp_weights(static_cast<size_t>(M) * kTopK);
      std::vector<float> r_logits(kE), probs(kE);
      std::vector<uint32_t> idx_scr(kE);
      for (uint32_t m = 0; m < M; ++m) {
        gemv_f32_nt(x.data() + static_cast<size_t>(m) * kH, w_router.data(), r_logits.data(), kE, kH);
        moe_router_topk_softmax(r_logits.data(), kE, kTopK, exp_ids.data() + m * kTopK,
                                exp_weights.data() + m * kTopK, probs.data(), idx_scr.data());
      }

      // 2. GPU routed-only I_gpu = 320
      std::vector<float> y_gpu(static_cast<size_t>(M) * kH, 0.0f);
      eval_dequant_routed_oracle(gpu_oracle, M, kTopK, x.data(), exp_ids.data(),
                                 exp_weights.data(), y_gpu.data());

      // 3. CPU routed I_cpu = 192 + Shared Expert I = 512 co-execution
      const uint64_t ep = mb->allocate_epoch();
      float* mb_in = mb->slot_input_f32(ep);
      uint16_t* mb_out = mb->slot_output_fp16(ep);
      std::memcpy(mb_in, x.data(), x.size() * sizeof(float));

      HeteroLayerRequest req{};
      req.layer_idx = 0;
      req.M = M;
      req.hidden_size = kH;
      req.top_k = kTopK;
      req.include_shared_expert = true;
      req.epoch = ep;
      req.input_act_ptr = mb_in;
      req.cpu_out_fp16_ptr = mb_out;
      std::memcpy(req.active_expert_ids, exp_ids.data(), exp_ids.size() * sizeof(uint32_t));
      std::memcpy(req.expert_weights, exp_weights.data(), exp_weights.size() * sizeof(float));

      auto pub = mb->publish_layer(req);
      ASSERT_TRUE(pub.ok());
      HeteroLayerWaitGuard guard(mb, pub.value());
      ASSERT_TRUE(guard.wait().ok());

      for (uint32_t m = 0; m < M; ++m) {
        std::vector<float> got_row(kH);
        for (uint32_t h = 0; h < kH; ++h) {
          got_row[h] = y_gpu[static_cast<size_t>(m) * kH + h] +
                       fp16_to_fp32(mb_out[static_cast<size_t>(m) * kH + h]);
        }
        const float* ref_row = y_mono.data() + static_cast<size_t>(m) * kH;
        const float err = row_max_abs_err(ref_row, got_row.data(), kH);
        const double cos_sim = row_cosine_similarity(ref_row, got_row.data(), kH);
        ASSERT_TRUE(err < 1e-4f);
        ASSERT_TRUE(cos_sim >= 0.999999);
      }
    }
  }
}

ARCJET_TEST(simd_isa_dispatch_parity_and_40_layer_worker_concurrency) {
  const CpuMoeIsa best = detect_best_cpu_moe_isa();
  ASSERT_TRUE(cpu_supports_moe_isa(CpuMoeIsa::kAuto));
  ASSERT_TRUE(cpu_supports_moe_isa(CpuMoeIsa::kScalar));
  ASSERT_TRUE(cpu_supports_moe_isa(best));
  ASSERT_EQ( std::string(cpu_moe_isa_name(CpuMoeIsa::kScalar)), std::string("scalar") );
  ASSERT_EQ( std::string(cpu_moe_isa_name(CpuMoeIsa::kAvx2)), std::string("avx2") );
  ASSERT_EQ( std::string(cpu_moe_isa_name(CpuMoeIsa::kAvxVnni)), std::string("avx-vnni") );

#if !defined(__x86_64__) && !defined(_M_X64)
  ASSERT_EQ(best, CpuMoeIsa::kScalar);
  ASSERT_TRUE(!cpu_supports_moe_isa(CpuMoeIsa::kAvx2));
  ASSERT_TRUE(!cpu_supports_moe_isa(CpuMoeIsa::kAvxVnni));
#endif

  // Test both asymmetric W4_XE(g32, has_zp=true) + interleaved expert stride AND IQ4_XS_XE I_cpu=256,
  // comparing every supported ISA on this host against Scalar (< 1e-4) and verifying clean rejection
  // of unsupported forced ISAs!
  constexpr uint32_t kE = 8;
  constexpr uint32_t kH = 512;
  constexpr uint32_t kI = 512;
  constexpr uint32_t kIGpu = 256;  // I_cpu = 256 aligned slice
  constexpr uint32_t kM = 6;
  constexpr uint32_t kTopK = 4;

  for (ArcjetDType dtype : {ArcjetDType::W4_XE, ArcjetDType::IQ4_XS_XE}) {
    const bool has_zp = (dtype == ArcjetDType::W4_XE);
    const std::vector<uint8_t> gate_raw =
        (dtype == ArcjetDType::W4_XE)
            ? make_synthetic_w4_xe_stack(kE, kI, kH, 0.03f, 9101u, /*has_zp=*/true)
            : make_synthetic_iq4_xs_xe_stack(kE, kI, kH, 0.03f, 9201u);
    const std::vector<uint8_t> up_raw =
        (dtype == ArcjetDType::W4_XE)
            ? make_synthetic_w4_xe_stack(kE, kI, kH, 0.03f, 9301u, /*has_zp=*/true)
            : make_synthetic_iq4_xs_xe_stack(kE, kI, kH, 0.03f, 9401u);
    const std::vector<uint8_t> down_raw =
        (dtype == ArcjetDType::W4_XE)
            ? make_synthetic_w4_xe_stack(kE, kH, kI, 0.03f, 9501u, /*has_zp=*/true)
            : make_synthetic_iq4_xs_xe_stack(kE, kH, kI, 0.03f, 9601u);

    // Interleave [gate_e, up_e, down_e] per expert to verify kMoeExpertInterleaved stride support!
    const size_t gu_e = gate_raw.size() / kE;
    const size_t dn_e = down_raw.size() / kE;
    const size_t joint_stride = gu_e * 2u + dn_e + 64u;
    std::vector<uint8_t> interleaved(kE * joint_stride, 0);
    for (uint32_t e = 0; e < kE; ++e) {
      uint8_t* dst_e = interleaved.data() + e * joint_stride;
      std::memcpy(dst_e, gate_raw.data() + e * gu_e, gu_e);
      std::memcpy(dst_e + gu_e, up_raw.data() + e * gu_e, gu_e);
      std::memcpy(dst_e + 2u * gu_e, down_raw.data() + e * dn_e, dn_e);
    }

    PackedExpertTripletView view{};
    view.gate_data = interleaved.data();
    view.up_data = interleaved.data() + gu_e;
    view.down_data = interleaved.data() + 2u * gu_e;
    view.gate_expert_stride_bytes = joint_stride;
    view.up_expert_stride_bytes = joint_stride;
    view.down_expert_stride_bytes = joint_stride;
    view.gate_up_dtype = dtype;
    view.down_dtype = dtype;
    view.gate_up_group_size = 32;
    view.down_group_size = 32;
    view.gate_up_has_zero_point = has_zp;
    view.down_has_zero_point = has_zp;
    view.num_experts = kE;
    view.hidden_size = kH;
    view.total_intermediate_size = kI;

    auto split_res = split_expert_weights_for_cpu(view, kIGpu, /*extract_gpu_slice=*/true);
    ASSERT_TRUE(split_res.ok());
    const auto mono_oracle = dequant_routed_stack_for_oracle(
        gate_raw.data(), up_raw.data(), down_raw.data(), dtype, 32, has_zp, kE, kH, kI);
    const auto gpu_oracle = dequant_routed_stack_for_oracle(
        split_res.value().gpu_gate.data(), split_res.value().gpu_up.data(),
        split_res.value().gpu_down.data(), dtype, 32, has_zp, kE, kH, kIGpu);

    std::vector<float> x_f32(static_cast<size_t>(kM) * kH);
    std::vector<uint16_t> x_fp16(x_f32.size());
    for (size_t i = 0; i < x_f32.size(); ++i) {
      const uint16_t h16 = fp32_to_fp16(0.4f * std::sin(0.11f * static_cast<float>(i + 5u)));
      x_fp16[i] = h16;
      x_f32[i] = fp16_to_fp32(h16);
    }
    uint32_t exp_ids[kM * kTopK] = {};
    float exp_w[kM * kTopK] = {};
    for (uint32_t m = 0; m < kM; ++m) {
      for (uint32_t k = 0; k < kTopK; ++k) {
        exp_ids[m * kTopK + k] = (m * 3u + k * 5u + 1u) % kE;
        exp_w[m * kTopK + k] = 0.25f;
      }
    }

    std::vector<float> y_mono(static_cast<size_t>(kM) * kH, 0.0f);
    std::vector<float> y_gpu(static_cast<size_t>(kM) * kH, 0.0f);
    eval_dequant_routed_oracle(mono_oracle, kM, kTopK, x_f32.data(), exp_ids, exp_w, y_mono.data());
    eval_dequant_routed_oracle(gpu_oracle, kM, kTopK, x_f32.data(), exp_ids, exp_w, y_gpu.data());

    std::vector<float> y_scalar_cpu(static_cast<size_t>(kM) * kH, 0.0f);
    bool have_scalar = false;

    for (CpuMoeIsa isa : {CpuMoeIsa::kScalar, CpuMoeIsa::kAvx2, CpuMoeIsa::kAvxVnni}) {
      CpuMoeConfig cfg{};
      cfg.num_layers = 1;
      cfg.num_experts = kE;
      cfg.hidden_size = kH;
      cfg.total_intermediate_size = kI;
      cfg.gpu_intermediate_size = kIGpu;
      cfg.gate_up_dtype = dtype;
      cfg.down_dtype = dtype;
      cfg.gate_up_has_zero_point = has_zp;
      cfg.down_has_zero_point = has_zp;
      cfg.num_threads = 3;
      cfg.isa = isa;

      CpuMoeWorker worker;
      auto ir = worker.init(cfg, nullptr);
      if (!cpu_supports_moe_isa(isa)) {
        ASSERT_TRUE(!ir.ok());
        ASSERT_EQ(ir.error(), ErrorCode::UNSUPPORTED);
        continue;
      }
      ASSERT_TRUE(ir.ok());
      ASSERT_EQ(worker.active_isa(), isa);
      ASSERT_TRUE(worker.load_layer_from_packed(0, view, nullptr).ok());

      std::vector<uint16_t> out_fp16(static_cast<size_t>(kM) * kH, 0);
      std::vector<float> out_f32(static_cast<size_t>(kM) * kH, 0.0f);
      HeteroLayerRequest req{};
      req.layer_idx = 0;
      req.M = kM;
      req.hidden_size = kH;
      req.top_k = kTopK;
      req.input_dtype = HeteroActDType::FP16;
      req.input_act_ptr = x_fp16.data();
      req.cpu_out_fp16_ptr = out_fp16.data();
      req.cpu_out_f32_ptr = out_f32.data();
      std::memcpy(req.active_expert_ids, exp_ids, sizeof(exp_ids));
      std::memcpy(req.expert_weights, exp_w, sizeof(exp_w));

      ASSERT_TRUE(worker.execute_layer_sync(req).ok());

      if (isa == CpuMoeIsa::kScalar) {
        y_scalar_cpu = out_f32;
        have_scalar = true;
      } else {
        ASSERT_TRUE(have_scalar);
        ASSERT_TRUE(row_max_abs_err(y_scalar_cpu.data(), out_f32.data(), out_f32.size()) < 1e-4f);
      }

      for (uint32_t m = 0; m < kM; ++m) {
        std::vector<float> tot(kH);
        for (uint32_t h = 0; h < kH; ++h) {
          tot[h] = y_gpu[m * kH + h] + fp16_to_fp32(out_fp16[m * kH + h]);
        }
        ASSERT_TRUE(row_max_abs_err(y_mono.data() + m * kH, tot.data(), kH) < 1e-4f);
        ASSERT_TRUE(row_cosine_similarity(y_mono.data() + m * kH, tot.data(), kH) >= 0.999999);
      }
    }
  }

  // Full 40-layer end-to-end background CpuMoeWorker + HeteroSyncMailbox run + destructor teardown!
  constexpr uint32_t kNumLayers = 40;
  constexpr uint32_t kSmallE = 4;
  constexpr uint32_t kSmallH = 256;
  constexpr uint32_t kSmallI = 512;
  constexpr uint32_t kSmallIGpu = 320;
  const auto g40 = make_synthetic_w4_xe_stack(kSmallE, kSmallI, kSmallH, 0.08f, 111u);
  const auto u40 = make_synthetic_w4_xe_stack(kSmallE, kSmallI, kSmallH, 0.08f, 222u);
  const auto d40 = make_synthetic_w4_xe_stack(kSmallE, kSmallH, kSmallI, 0.08f, 333u);

  PackedExpertTripletView v40{};
  v40.gate_data = g40.data();
  v40.up_data = u40.data();
  v40.down_data = d40.data();
  v40.gate_up_dtype = ArcjetDType::W4_XE;
  v40.down_dtype = ArcjetDType::W4_XE;
  v40.gate_up_group_size = 32;
  v40.down_group_size = 32;
  v40.num_experts = kSmallE;
  v40.hidden_size = kSmallH;
  v40.total_intermediate_size = kSmallI;

  auto split40 = split_expert_weights_for_cpu(v40, kSmallIGpu, /*extract_gpu_slice=*/false);
  ASSERT_TRUE(split40.ok());
  const auto cpu40_oracle = dequant_routed_stack_for_oracle(
      split40.value().cpu_gate.data(), split40.value().cpu_up.data(),
      split40.value().cpu_down.data(), ArcjetDType::W4_XE, 32, false, kSmallE, kSmallH,
      kSmallI - kSmallIGpu);

  HeteroMailboxOwner mb_owner;
  ASSERT_TRUE(mb_owner.init(nullptr).ok());
  HeteroSyncMailbox* mb = mb_owner.get();

  {
    CpuMoeConfig cfg40{};
    cfg40.num_layers = kNumLayers;
    cfg40.num_experts = kSmallE;
    cfg40.hidden_size = kSmallH;
    cfg40.total_intermediate_size = kSmallI;
    cfg40.gpu_intermediate_size = kSmallIGpu;
    cfg40.num_threads = 6;

    CpuMoeWorker worker40;
    ASSERT_TRUE(worker40.init(cfg40, mb).ok());
    for (uint32_t c : worker40.pinned_cpus()) {
      ASSERT_TRUE(c != 14u && c != 15u);
    }
    for (uint32_t l = 0; l < kNumLayers; ++l) {
      ASSERT_TRUE(worker40.load_layer_from_packed(l, v40, nullptr).ok());
    }

    std::vector<float> ref_cpu_out(16u * kSmallH, 0.0f);
    // Warm 1 pass, then enforce strictly ZERO steady-state heap allocations across all 40 layers
    // (`CODING_STANDARDS.md` §1.5)!
    for (int pass = 0; pass < 2; ++pass) {
      if (pass == 1) {
        g_heap_alloc_count.store(0ULL, std::memory_order_seq_cst);
        g_track_heap_allocs.store(true, std::memory_order_seq_cst);
      }
      for (uint32_t l = 0; l < kNumLayers; ++l) {
        const uint32_t M = (l % 8u) + 1u;
        const uint64_t ep = mb->allocate_epoch();
        float* in_p = mb->slot_input_f32(ep);
        uint16_t* out_p = mb->slot_output_fp16(ep);
        for (uint32_t i = 0; i < M * kSmallH; ++i) {
          in_p[i] = 0.6f * std::cos(0.05f * static_cast<float>(i + l));
        }
        HeteroLayerRequest req{};
        req.layer_idx = l;
        req.M = M;
        req.hidden_size = kSmallH;
        req.top_k = 2;
        req.epoch = ep;
        req.input_act_ptr = in_p;
        req.cpu_out_fp16_ptr = out_p;
        for (uint32_t m = 0; m < M; ++m) {
          req.active_expert_ids[m * 2u + 0u] = (l + m) % kSmallE;
          req.active_expert_ids[m * 2u + 1u] = (l + m + 1u) % kSmallE;
          req.expert_weights[m * 2u + 0u] = 0.6f;
          req.expert_weights[m * 2u + 1u] = 0.4f;
        }
        auto pub = mb->publish_layer(req);
        ASSERT_TRUE(pub.ok());
        HeteroLayerWaitGuard guard(mb, pub.value());
        ASSERT_TRUE(guard.wait().ok());

        if (pass == 0) {
          eval_dequant_routed_oracle(cpu40_oracle, M, 2, in_p, req.active_expert_ids,
                                     req.expert_weights, ref_cpu_out.data());
          float mag = 0.0f;
          for (uint32_t i = 0; i < M * kSmallH; ++i) {
            const float got = fp16_to_fp32(out_p[i]);
            mag = std::max(mag, std::fabs(got));
            ASSERT_NEAR(got, ref_cpu_out[i], 1e-4f);
          }
          ASSERT_TRUE(mag > 1e-3f);
        }
      }
      if (pass == 1) {
        g_track_heap_allocs.store(false, std::memory_order_seq_cst);
        ASSERT_EQ(g_heap_alloc_count.load(std::memory_order_seq_cst), static_cast<uint64_t>(0));
      }
    }
    // ~CpuMoeWorker() RAII destructor tears down 6 background threads cleanly on scope exit!
  }
}

ARCJET_TEST(iq4_xs_xe_256_256_zero_duplication_and_subnormal_activation_safety) {
  constexpr uint32_t kE = 16;
  constexpr uint32_t kH = 2048;
  constexpr uint32_t kI = 512;
  constexpr uint32_t kIGpu256 = 256;
  constexpr uint32_t kICpu256 = 256;
  constexpr uint32_t kTopK = 8;
  constexpr uint32_t kM = 16;

  const auto gate_full = make_synthetic_iq4_xs_xe_stack(kE, kI, kH, 0.025f, 12001u);
  const auto up_full = make_synthetic_iq4_xs_xe_stack(kE, kI, kH, 0.025f, 13001u);
  const auto down_full = make_synthetic_iq4_xs_xe_stack(kE, kH, kI, 0.025f, 14001u);

  PackedExpertTripletView view{};
  view.gate_data = gate_full.data();
  view.up_data = up_full.data();
  view.down_data = down_full.data();
  view.gate_up_dtype = ArcjetDType::IQ4_XS_XE;
  view.down_dtype = ArcjetDType::IQ4_XS_XE;
  view.gate_up_group_size = 0;
  view.down_group_size = 0;
  view.num_experts = kE;
  view.hidden_size = kH;
  view.total_intermediate_size = kI;

  ASSERT_EQ(recommended_gpu_intermediate_size(ArcjetDType::W4_XE, kI, 32), 320u);
  ASSERT_EQ(recommended_gpu_intermediate_size(ArcjetDType::IQ4_XS_XE, kI, 0), kIGpu256);

  auto split_res = split_expert_weights_for_cpu(view, /*gpu_intermediate_size=*/0,
                                                /*extract_gpu_slice=*/true);
  ASSERT_TRUE(split_res.ok());
  const auto& split = split_res.value();
  ASSERT_EQ(split.gpu_intermediate_size, kIGpu256);
  ASSERT_EQ(split.cpu_intermediate_size, kICpu256);

  // Exact ZERO RAM duplication for IQ4_XS_XE 256/256 split across gate, up, AND down!
  ASSERT_EQ(split.gpu_gate.size() + split.cpu_gate.size(), gate_full.size());
  ASSERT_EQ(split.gpu_up.size() + split.cpu_up.size(), up_full.size());
  ASSERT_EQ(split.gpu_down.size() + split.cpu_down.size(), down_full.size());

  const auto mono_oracle = dequant_routed_stack_for_oracle(
      gate_full.data(), up_full.data(), down_full.data(), ArcjetDType::IQ4_XS_XE, 0, false, kE, kH,
      kI);
  const auto gpu_oracle = dequant_routed_stack_for_oracle(
      split.gpu_gate.data(), split.gpu_up.data(), split.gpu_down.data(), ArcjetDType::IQ4_XS_XE, 0,
      false, kE, kH, kIGpu256);

  CpuMoeConfig cfg{};
  cfg.num_layers = 1;
  cfg.num_experts = kE;
  cfg.hidden_size = kH;
  cfg.total_intermediate_size = kI;
  cfg.gpu_intermediate_size = kIGpu256;
  cfg.max_tokens = kM;
  cfg.max_top_k = kTopK;
  cfg.gate_up_dtype = ArcjetDType::IQ4_XS_XE;
  cfg.down_dtype = ArcjetDType::IQ4_XS_XE;
  cfg.gate_up_group_size = 0;
  cfg.down_group_size = 0;
  cfg.num_threads = 6;

  CpuMoeWorker worker;
  ASSERT_TRUE(worker.init(cfg, nullptr).ok());
  ASSERT_TRUE(worker.load_layer_from_packed(0, view, nullptr).ok());

  // Row 0 mixes subnormal floats (1e-40f) and exact 0.0f inside the same 32-element block to guard
  // against 8127.0f / amax -> +Inf -> 0.0f * (+Inf) = NaN in 14-bit activation quantization!
  std::vector<float> x(static_cast<size_t>(kM) * kH, 0.0f);
  for (uint32_t h = 0; h < kH; ++h) {
    if ((h % 32u) == 0u) {
      x[h] = 1e-40f;
    } else if ((h % 32u) == 1u) {
      x[h] = -1e-42f;
    } else if (h >= 64u) {
      x[h] = ((h & 63u) < 32u) ? 0.0f : (0.35f * std::sin(0.05f * static_cast<float>(h)));
    }
  }
  for (uint32_t m = 1; m < kM; ++m) {
    for (uint32_t h = 0; h < kH; ++h) {
      x[static_cast<size_t>(m) * kH + h] =
          0.35f * std::sin(0.067f * static_cast<float>(m * 31u + h));
    }
  }

  std::vector<uint32_t> exp_ids(static_cast<size_t>(kM) * kTopK);
  std::vector<float> exp_weights(static_cast<size_t>(kM) * kTopK);
  for (uint32_t m = 0; m < kM; ++m) {
    for (uint32_t k = 0; k < kTopK; ++k) {
      exp_ids[m * kTopK + k] = (m * 5u + k * 3u) % kE;
      exp_weights[m * kTopK + k] = 1.0f / static_cast<float>(kTopK);
    }
  }

  std::vector<float> y_mono(static_cast<size_t>(kM) * kH, 0.0f);
  std::vector<float> y_gpu(static_cast<size_t>(kM) * kH, 0.0f);
  eval_dequant_routed_oracle(mono_oracle, kM, kTopK, x.data(), exp_ids.data(), exp_weights.data(),
                             y_mono.data());
  eval_dequant_routed_oracle(gpu_oracle, kM, kTopK, x.data(), exp_ids.data(), exp_weights.data(),
                             y_gpu.data());

  std::vector<uint16_t> out_fp16(static_cast<size_t>(kM) * kH, 0);
  std::vector<float> out_f32(static_cast<size_t>(kM) * kH, 0.0f);
  HeteroLayerRequest req{};
  req.layer_idx = 0;
  req.M = kM;
  req.hidden_size = kH;
  req.top_k = kTopK;
  req.input_act_ptr = x.data();
  req.cpu_out_fp16_ptr = out_fp16.data();
  req.cpu_out_f32_ptr = out_f32.data();
  std::memcpy(req.active_expert_ids, exp_ids.data(), exp_ids.size() * sizeof(uint32_t));
  std::memcpy(req.expert_weights, exp_weights.data(), exp_weights.size() * sizeof(float));

  ASSERT_TRUE(worker.execute_layer_sync(req).ok());

  for (size_t i = 0; i < out_f32.size(); ++i) {
    ASSERT_TRUE(std::isfinite(out_f32[i]));
  }
  for (uint32_t m = 0; m < kM; ++m) {
    std::vector<float> got_row(kH);
    for (uint32_t h = 0; h < kH; ++h) {
      got_row[h] = y_gpu[static_cast<size_t>(m) * kH + h] +
                   fp16_to_fp32(out_fp16[static_cast<size_t>(m) * kH + h]);
    }
    const float* ref_row = y_mono.data() + static_cast<size_t>(m) * kH;
    ASSERT_TRUE(row_max_abs_err(ref_row, got_row.data(), kH) < 1e-4f);
    ASSERT_TRUE(row_cosine_similarity(ref_row, got_row.data(), kH) >= 0.999999);
  }
}

ARCJET_TEST(adversarial_validation_guards_and_midflight_shutdown_concurrency_stress) {
  // 1. Mailbox reserved epoch bit (>= 2^63) rejection + backpressure abort/shutdown re-check
  {
    HeteroMailboxOwner mb_owner;
    ASSERT_TRUE(mb_owner.init(nullptr).ok());
    HeteroSyncMailbox* mb = mb_owner.get();

    float dummy_in[32] = {};
    uint16_t dummy_out[32] = {};
    HeteroLayerRequest hi_req{};
    hi_req.layer_idx = 0;
    hi_req.M = 1;
    hi_req.hidden_size = 32;
    hi_req.top_k = 1;
    hi_req.epoch = (1ULL << 63);
    hi_req.input_act_ptr = dummy_in;
    hi_req.cpu_out_fp16_ptr = dummy_out;
    auto bad_pub = mb->publish_layer(hi_req);
    ASSERT_TRUE(!bad_pub.ok());
    ASSERT_EQ(bad_pub.error(), ErrorCode::INVALID_ARGUMENT);
    ASSERT_EQ(mb->wait_layer_done(1ULL << 63).error(), ErrorCode::INVALID_ARGUMENT);

    // Fill all kHeteroRingSlots (4), then block a 5th publish in backpressure wait while consumer
    // completes epoch 1 AND immediately requests shutdown -> 5th publish must NOT slip through!
    for (uint64_t ep = 1; ep <= kHeteroRingSlots; ++ep) {
      HeteroLayerRequest r{};
      r.M = 1;
      r.hidden_size = 32;
      r.top_k = 1;
      r.epoch = ep;
      r.input_act_ptr = dummy_in;
      r.cpu_out_fp16_ptr = dummy_out;
      ASSERT_TRUE(mb->publish_layer(r).ok());
    }
    std::thread stopper([mb]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      mb->request_shutdown();
      mb->consumer_complete_epoch(1, ErrorCode::OK);
    });
    HeteroLayerRequest r5{};
    r5.M = 1;
    r5.hidden_size = 32;
    r5.top_k = 1;
    r5.epoch = kHeteroRingSlots + 1ULL;
    r5.input_act_ptr = dummy_in;
    r5.cpu_out_fp16_ptr = dummy_out;
    auto pub5 = mb->publish_layer(r5, /*spin_iters=*/64, /*timeout_ms=*/500);
    stopper.join();
    ASSERT_TRUE(!pub5.ok());
  }

  // 2. Group-size mismatch, stride overflow, per_layer_shared overflow, and null input_act_ptr
  constexpr uint32_t kE = 4;
  constexpr uint32_t kH = 256;
  constexpr uint32_t kI = 512;
  constexpr uint32_t kIGpu = 320;
  const auto g_pk = make_synthetic_w4_xe_stack(kE, kI, kH, 0.05f, 501u);
  const auto u_pk = make_synthetic_w4_xe_stack(kE, kI, kH, 0.05f, 502u);
  const auto d_pk = make_synthetic_w4_xe_stack(kE, kH, kI, 0.05f, 503u);
  const auto sh_g_pk = make_synthetic_w4_xe_stack(1, kI, kH, 0.05f, 504u);
  const auto sh_u_pk = make_synthetic_w4_xe_stack(1, kI, kH, 0.05f, 505u);
  const auto sh_d_pk = make_synthetic_w4_xe_stack(1, kH, kI, 0.05f, 506u);

  PackedExpertTripletView good_view{};
  good_view.gate_data = g_pk.data();
  good_view.up_data = u_pk.data();
  good_view.down_data = d_pk.data();
  good_view.gate_up_dtype = ArcjetDType::W4_XE;
  good_view.down_dtype = ArcjetDType::W4_XE;
  good_view.gate_up_group_size = 32;
  good_view.down_group_size = 32;
  good_view.num_experts = kE;
  good_view.hidden_size = kH;
  good_view.total_intermediate_size = kI;

  PackedSharedExpertView good_sh{};
  good_sh.gate_data = sh_g_pk.data();
  good_sh.up_data = sh_u_pk.data();
  good_sh.down_data = sh_d_pk.data();
  good_sh.gate_up_dtype = ArcjetDType::W4_XE;
  good_sh.down_dtype = ArcjetDType::W4_XE;
  good_sh.gate_up_group_size = 32;
  good_sh.down_group_size = 32;
  good_sh.hidden_size = kH;
  good_sh.shared_intermediate_size = kI;

  // Stride uint64_t overflow must be rejected in split_expert_weights_for_cpu
  {
    PackedExpertTripletView stride_ovf = good_view;
    stride_ovf.gate_expert_stride_bytes = 0x8000000000000000ULL;
    ASSERT_TRUE(!split_expert_weights_for_cpu(stride_ovf, kIGpu, false).ok());
  }

  // Shared expert byte-size overflow in CpuMoeWorker::init must return Err cleanly
  {
    CpuMoeConfig ovf_cfg{};
    ovf_cfg.num_layers = 1;
    ovf_cfg.num_experts = 1;
    ovf_cfg.hidden_size = 0x40000000u;
    ovf_cfg.total_intermediate_size = 512;
    ovf_cfg.gpu_intermediate_size = 320;
    ovf_cfg.has_shared_expert = true;
    ovf_cfg.shared_intermediate_size = 0x40000000u;
    CpuMoeWorker w_ovf;
    ASSERT_TRUE(!w_ovf.init(ovf_cfg, nullptr).ok());
  }

  {
    CpuMoeConfig cfg{};
    cfg.num_layers = 1;
    cfg.num_experts = kE;
    cfg.hidden_size = kH;
    cfg.total_intermediate_size = kI;
    cfg.gpu_intermediate_size = kIGpu;
    cfg.has_shared_expert = true;
    cfg.shared_intermediate_size = kI;
    cfg.num_threads = 4;

    CpuMoeWorker worker;
    ASSERT_TRUE(worker.init(cfg, nullptr).ok());

    PackedExpertTripletView bad_gs = good_view;
    bad_gs.gate_up_group_size = 128;
    ASSERT_TRUE(!worker.load_layer_from_packed(0, bad_gs, &good_sh).ok());

    PackedExpertTripletView bad_dn_gs = good_view;
    bad_dn_gs.down_group_size = 64;
    ASSERT_TRUE(!worker.load_layer_from_packed(0, bad_dn_gs, &good_sh).ok());

    PackedExpertTripletView bad_zero_gs = good_view;
    bad_zero_gs.gate_up_group_size = 0;
    ASSERT_TRUE(!worker.load_layer_from_packed(0, bad_zero_gs, &good_sh).ok());

    PackedExpertTripletView bad_stride = good_view;
    bad_stride.down_expert_stride_bytes = 0x6000000000000000ULL;
    ASSERT_TRUE(!worker.load_layer_from_packed(0, bad_stride, &good_sh).ok());

    PackedSharedExpertView bad_sh_gs = good_sh;
    bad_sh_gs.gate_up_group_size = 128;
    ASSERT_TRUE(!worker.load_layer_from_packed(0, good_view, &bad_sh_gs).ok());

    ASSERT_TRUE(worker.load_layer_from_packed(0, good_view, &good_sh).ok());

    // Null input_act_ptr and null output pointers in execute_layer_sync must fail cleanly!
    uint16_t out16[kH] = {};
    HeteroLayerRequest null_in{};
    null_in.layer_idx = 0;
    null_in.M = 1;
    null_in.hidden_size = kH;
    null_in.top_k = 1;
    null_in.input_act_ptr = nullptr;
    null_in.cpu_out_fp16_ptr = out16;
    auto nr = worker.execute_layer_sync(null_in);
    ASSERT_TRUE(!nr.ok());
    ASSERT_EQ(nr.error(), ErrorCode::INVALID_ARGUMENT);
  }

  // 3. Mid-flight shutdown + early-abort stress test (mailbox mode AND execute_layer_sync mode)
  // Exercises leader + 5 helper threads tearing down while requests are actively in flight!
  for (int iter = 0; iter < 16; ++iter) {
    HeteroMailboxOwner mb_owner;
    ASSERT_TRUE(mb_owner.init(nullptr).ok());
    HeteroSyncMailbox* mb = mb_owner.get();

    CpuMoeConfig cfg{};
    cfg.num_layers = 1;
    cfg.num_experts = kE;
    cfg.hidden_size = kH;
    cfg.total_intermediate_size = kI;
    cfg.gpu_intermediate_size = kIGpu;
    cfg.has_shared_expert = true;
    cfg.shared_intermediate_size = kI;
    cfg.num_threads = 6;

    CpuMoeWorker worker;
    ASSERT_TRUE(worker.init(cfg, mb).ok());
    ASSERT_TRUE(worker.load_layer_from_packed(0, good_view, &good_sh).ok());

    std::atomic<bool> started{false};
    std::thread producer([&]() {
      for (uint32_t step = 0; step < 64; ++step) {
        const uint64_t ep = mb->allocate_epoch();
        float* in_p = mb->slot_input_f32(ep);
        uint16_t* out_p = mb->slot_output_fp16(ep);
        in_p[0] = 0.25f * static_cast<float>(step + 1u);
        HeteroLayerRequest req{};
        req.layer_idx = 0;
        req.M = 16;
        req.hidden_size = kH;
        req.top_k = 4;
        req.include_shared_expert = true;
        req.epoch = ep;
        req.input_act_ptr = in_p;
        req.cpu_out_fp16_ptr = out_p;
        for (uint32_t i = 0; i < 64; ++i) {
          req.active_expert_ids[i] = i % kE;
          req.expert_weights[i] = 0.25f;
        }
        auto pub = mb->publish_layer(req, /*spin_iters=*/256, /*timeout_ms=*/1000);
        started.store(true, std::memory_order_release);
        if (!pub.ok()) break;
        HeteroLayerWaitGuard wg(mb, pub.value());
        if ((iter & 1) == 1 && step == 2) {
          // Trigger early-abort RAII drain path (~HeteroLayerWaitGuard without .wait())!
          break;
        }
        if (!wg.wait(/*spin_iters=*/256, /*timeout_ms=*/1000).ok()) break;
      }
    });

    while (!started.load(std::memory_order_acquire)) {
      hetero_cpu_pause();
    }
    if ((iter % 3) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(150));
    }
    worker.shutdown();
    producer.join();
  }

  for (int iter = 0; iter < 16; ++iter) {
    CpuMoeConfig cfg{};
    cfg.num_layers = 1;
    cfg.num_experts = kE;
    cfg.hidden_size = kH;
    cfg.total_intermediate_size = kI;
    cfg.gpu_intermediate_size = kIGpu;
    cfg.has_shared_expert = true;
    cfg.shared_intermediate_size = kI;
    cfg.num_threads = 6;

    CpuMoeWorker worker;
    ASSERT_TRUE(worker.init(cfg, nullptr).ok());
    ASSERT_TRUE(worker.load_layer_from_packed(0, good_view, &good_sh).ok());

    std::atomic<bool> in_flight{false};
    std::thread sync_caller([&]() {
      for (int step = 0; step < 32; ++step) {
        // Stack-allocated request & output buffers — would UAF/crash if execute_layer_sync
        // ever returned before leader + helpers finished touching req / out_stack!
        float in_stack[16 * kH] = {};
        uint16_t out_stack[16 * kH] = {};
        in_stack[0] = 0.5f;
        HeteroLayerRequest req{};
        req.layer_idx = 0;
        req.M = 16;
        req.hidden_size = kH;
        req.top_k = 4;
        req.include_shared_expert = true;
        req.input_act_ptr = in_stack;
        req.cpu_out_fp16_ptr = out_stack;
        for (uint32_t i = 0; i < 64; ++i) {
          req.active_expert_ids[i] = i % kE;
          req.expert_weights[i] = 0.25f;
        }
        in_flight.store(true, std::memory_order_release);
        auto r = worker.execute_layer_sync(req);
        if (!r.ok()) break;
      }
    });

    while (!in_flight.load(std::memory_order_acquire)) {
      hetero_cpu_pause();
    }
    if ((iter & 1) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    worker.shutdown();
    sync_caller.join();
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
