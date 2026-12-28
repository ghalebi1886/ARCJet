// Wave 2 Track W2-2 (Slice 2): Red -> Green tests for:
//   - Per-tensor `TensorRotationMeta` bit-packing in `ArcjetTensorDesc::reserved` (preserving bits 0..2 & 7)
//   - Deterministic Philox-2x32 sign generation & SplitMix64 seed derivation
//   - All 7 Qwen4-35B-A3B topology invariants & trap rejections (D_0 != D_1, Trap 4 ssm_beta_alpha,
//     Trap 5 w_sh_gate_scalar, Trap 6 dual-output x_norm_rot, hc_head / PLE / MTP blk.40 exemption)
//   - Full-layer Qwen4 mathematical invariance (< 1e-4 FP32 relative error) across sites (a)-(e)
//   - `Qwen4Weights::load` untied `ssm_norm` detection + per-tensor rotation metadata unpacking

#include "arcjet/format_io.h"
#include "arcjet/rotation.h"
#include "arcjet/rotation_fold.h"
#include "runner.h"
#include "test_harness.h"
#include "weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace arcjet;
using namespace arcjet::pack;

std::vector<float> rand_f32(size_t n, uint32_t seed, float scale = 0.25f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> out(n);
  for (auto& v : out) v = dist(rng);
  return out;
}

inline float sigmoid_f(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu_f(float x) noexcept { return x * sigmoid_f(x); }

double rel_l2_err(const std::vector<float>& ref, const std::vector<float>& got) {
  double num = 0.0;
  double den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
    num += d * d;
    den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

// Reference row-major GEMM: Y[T, N] = X[T, K] @ W[N, K]^T
std::vector<float> matmul_nt_f32(const float* X, const float* W, uint32_t T, uint32_t N,
                                 uint32_t K) {
  std::vector<float> Y(static_cast<size_t>(T) * N, 0.0f);
  for (uint32_t t = 0u; t < T; ++t) {
    const float* xr = X + static_cast<size_t>(t) * K;
    float* yr = Y.data() + static_cast<size_t>(t) * N;
    for (uint32_t n = 0u; n < N; ++n) {
      const float* wr = W + static_cast<size_t>(n) * K;
      float acc = 0.0f;
      for (uint32_t k = 0u; k < K; ++k) acc += xr[k] * wr[k];
      yr[n] = acc;
    }
  }
  return Y;
}

// Reference online FWHT matching `xe_fwht_ops.cl` (optional online Philox signs + block H_B).
std::vector<float> apply_online_fwht_f32(const float* src,
                                         uint32_t num_rows,
                                         uint32_t row_dim,
                                         const TensorRotationMeta& meta) {
  std::vector<float> out(src, src + static_cast<size_t>(num_rows) * row_dim);
  if (!meta.enabled()) return out;
  const uint32_t B = meta.block_size();
  const uint32_t blocks_per_row = row_dim / B;
  for (uint32_t r = 0u; r < num_rows; ++r) {
    for (uint32_t b = 0u; b < blocks_per_row; ++b) {
      float* blk = out.data() + static_cast<size_t>(r) * row_dim + static_cast<size_t>(b) * B;
      if (meta.signs_online) {
        for (uint32_t i = 0u; i < B; ++i) {
          blk[i] *= rotation_sign_f32(meta.seed_id, i);
        }
      }
      fwht_inplace_f32(blk, B);
    }
  }
  return out;
}

// Grouped RMSNorm over [T, HC, D] with w_norm[HC, D].
std::vector<float> grouped_rms_norm_f32(const float* res_hc,
                                        const float* w_norm,
                                        uint32_t T,
                                        uint32_t HC,
                                        uint32_t D,
                                        float eps) {
  std::vector<float> out(static_cast<size_t>(T) * HC * D, 0.0f);
  for (uint32_t t = 0u; t < T; ++t) {
    for (uint32_t s = 0u; s < HC; ++s) {
      const float* x = res_hc + (static_cast<size_t>(t) * HC + s) * D;
      const float* w = w_norm + static_cast<size_t>(s) * D;
      float* y = out.data() + (static_cast<size_t>(t) * HC + s) * D;
      float sq = 0.0f;
      for (uint32_t d = 0u; d < D; ++d) sq += x[d] * x[d];
      const float inv = 1.0f / std::sqrt(sq / static_cast<float>(D) + eps);
      for (uint32_t d = 0u; d < D; ++d) y[d] = x[d] * inv * w[d];
    }
  }
  return out;
}

struct HcForwardResult {
  std::vector<float> x_norm;
  std::vector<float> lo;
  std::vector<float> inject;
  std::vector<float> mixed;
};

// Runs one HC transition with optional Site (c3) dual-output `x_norm_rot` and Site (d) `hc_up`.
HcForwardResult run_hc_forward(const float* res_hc,
                               const float* w_norm,
                               const float* w_down_inject,
                               const float* w_up,
                               uint32_t T,
                               uint32_t HC,
                               uint32_t D,
                               uint32_t LR,
                               float eps,
                               const TensorRotationMeta& down_meta,
                               const TensorRotationMeta& up_meta,
                               bool buggy_overwrite_x_norm = false) {
  const uint32_t FLAT = HC * D;
  HcForwardResult out{};
  out.x_norm = grouped_rms_norm_f32(res_hc, w_norm, T, HC, D, eps);

  // Site (c3): dual-output x_norm_rot (MUST NOT overwrite x_norm!)
  std::vector<float> x_norm_rot =
      down_meta.enabled() ? apply_online_fwht_f32(out.x_norm.data(), T * HC, D, down_meta)
                          : out.x_norm;
  if (buggy_overwrite_x_norm) {
    out.x_norm = x_norm_rot;
  }

  const auto di = matmul_nt_f32(x_norm_rot.data(), w_down_inject, T, LR + HC, FLAT);
  out.lo.resize(static_cast<size_t>(T) * LR);
  out.inject.resize(static_cast<size_t>(T) * HC);
  for (uint32_t t = 0u; t < T; ++t) {
    const float* dir = di.data() + static_cast<size_t>(t) * (LR + HC);
    for (uint32_t r = 0u; r < LR; ++r) {
      out.lo[static_cast<size_t>(t) * LR + r] = silu_f(dir[r] / static_cast<float>(HC));
    }
    for (uint32_t s = 0u; s < HC; ++s) {
      out.inject[static_cast<size_t>(t) * HC + s] = dir[LR + s] / static_cast<float>(HC);
    }
  }

  // Site (d): online D_256 + H_256 on lo before W_up.
  const std::vector<float> lo_in =
      up_meta.enabled() ? apply_online_fwht_f32(out.lo.data(), T, LR, up_meta) : out.lo;
  const auto gate = matmul_nt_f32(lo_in.data(), w_up, T, FLAT, LR);

  // hc_mix_collapse reads UNROTATED x_norm!
  out.mixed.assign(static_cast<size_t>(T) * D, 0.0f);
  for (uint32_t t = 0u; t < T; ++t) {
    for (uint32_t d = 0u; d < D; ++d) {
      float sum = 0.0f;
      for (uint32_t s = 0u; s < HC; ++s) {
        const size_t idx = (static_cast<size_t>(t) * HC + s) * D + d;
        sum += out.x_norm[idx] * sigmoid_f(gate[idx]);
      }
      out.mixed[static_cast<size_t>(t) * D + d] = sum / static_cast<float>(HC);
    }
  }
  return out;
}

void hc_combine_inplace(std::vector<float>& res_hc,
                        const std::vector<float>& y_sub,
                        const std::vector<float>& inject,
                        uint32_t T,
                        uint32_t HC,
                        uint32_t D) {
  for (uint32_t t = 0u; t < T; ++t) {
    for (uint32_t s = 0u; s < HC; ++s) {
      const float g = 2.0f * sigmoid_f(inject[static_cast<size_t>(t) * HC + s]);
      for (uint32_t d = 0u; d < D; ++d) {
        res_hc[(static_cast<size_t>(t) * HC + s) * D + d] +=
            y_sub[static_cast<size_t>(t) * D + d] * g;
      }
    }
  }
}

// Host mock WeightArenaBackend for testing `Qwen4Weights::load` without GPU.
class HostMockArenaBackend final : public models::qwen4::WeightArenaBackend {
 public:
  Result<void> check_host_headroom(uint64_t) const override { return Result<void>::Ok(); }
  uint64_t query_largest_device_page_size(uint64_t) const noexcept override { return 4096ULL; }
  Result<void*> alloc_device_arena(uint64_t byte_size, bool zero_fill) override {
    auto buf = std::make_unique<uint8_t[]>(static_cast<size_t>(byte_size));
    if (zero_fill) std::memset(buf.get(), 0, static_cast<size_t>(byte_size));
    void* p = buf.get();
    arenas_.push_back(std::move(buf));
    return Result<void*>::Ok(p);
  }
  void free_device_arena(void* ptr) noexcept override {
    for (auto it = arenas_.begin(); it != arenas_.end(); ++it) {
      if (it->get() == ptr) {
        arenas_.erase(it);
        return;
      }
    }
  }
  Result<void> upload_to_device(void* dst_dev, const void* src_host, size_t bytes) override {
    std::memcpy(dst_dev, src_host, bytes);
    return Result<void>::Ok();
  }
  Result<void> zero_device(void* dst_dev, size_t bytes) override {
    std::memset(dst_dev, 0, bytes);
    return Result<void>::Ok();
  }
  void record_arena_upload_complete(void*) noexcept override {}
  const runtime::ArenaPageInfo* get_arena_info(const void*) const noexcept override {
    return nullptr;
  }

 private:
  std::vector<std::unique_ptr<uint8_t[]>> arenas_;
};

uint64_t align_up_u64(uint64_t v, uint64_t a) { return ((v + a - 1ULL) / a) * a; }
uint64_t w8_bytes_for(uint64_t N, uint64_t K, uint64_t gs = 32) {
  const uint64_t nb = align_up_u64(N, 8) / 8;
  const uint64_t kp = align_up_u64(K, gs);
  return nb * (kp / 32) * 256 + nb * (kp / gs) * 16;
}

}  // namespace

ARCJET_TEST(rotation_meta_bit_packing_and_philox_determinism) {
  // 1. All valid RotationKind x signs_online round-trip while preserving unrelated bits 0..2 & 7.
  const std::array<uint8_t, 4> preserved_patterns = {0x00u, 0x01u, 0x03u, 0x87u};
  const std::array<RotationKind, 5> kinds = {RotationKind::NONE, RotationKind::FWHT_256,
                                             RotationKind::FWHT_512, RotationKind::FWHT_2048,
                                             RotationKind::FWHT_4096};
  for (uint8_t base : preserved_patterns) {
    for (RotationKind k : kinds) {
      for (bool online : {false, true}) {
        TensorRotationMeta in{k, 0x12345678u, online};
        const uint8_t packed = pack_tensor_rotation_flags(base, in);
        // Bits 0..2 and 7 MUST remain untouched!
        ASSERT_EQ(static_cast<uint8_t>(packed & ~kTensorRotFlagsMask),
                  static_cast<uint8_t>(base & ~kTensorRotFlagsMask));

        TensorRotationMeta out{};
        ASSERT_TRUE(try_unpack_tensor_rotation_flags(packed, 0x12345678u, out));
        ASSERT_EQ(static_cast<uint8_t>(out.kind), static_cast<uint8_t>(k));
        if (k == RotationKind::NONE) {
          ASSERT_EQ(out.seed_id, 0u);
          ASSERT_TRUE(!out.signs_online);
        } else {
          ASSERT_EQ(out.seed_id, 0x12345678u);
          ASSERT_EQ(out.signs_online, online);
        }
      }
    }
  }

  // 2. Unknown future RotationKind values (5, 6, 7) fail closed.
  for (uint8_t bad_kind : {5u, 6u, 7u}) {
    const uint8_t bad_reserved = static_cast<uint8_t>(bad_kind << kTensorRotKindShift);
    TensorRotationMeta out{};
    ASSERT_TRUE(!try_unpack_tensor_rotation_flags(bad_reserved, 42u, out));
    ASSERT_EQ(static_cast<uint8_t>(out.kind), static_cast<uint8_t>(RotationKind::NONE));
  }

  // 3. Philox sign distribution & seed uniqueness.
  const uint32_t s0 = rotation_derive_seed(rotation_site_tag::kSiteA, 0u);
  const uint32_t s1 = rotation_derive_seed(rotation_site_tag::kSiteA, 1u);
  const uint32_t se = rotation_derive_seed(rotation_site_tag::kSiteE, 3u);
  ASSERT_TRUE(s0 != 0u && s1 != 0u && se != 0u);
  ASSERT_TRUE(s0 != s1 && s0 != se && s1 != se);

  uint32_t neg_cnt = 0u;
  for (uint32_t i = 0u; i < 4096u; ++i) {
    const float sg = rotation_sign_f32(s0, i);
    ASSERT_TRUE(sg == 1.0f || sg == -1.0f);
    if (sg < 0.0f) ++neg_cnt;
  }
  ASSERT_TRUE(neg_cnt > 1800u && neg_cnt < 2300u);
}

ARCJET_TEST(rotation_fold_enforces_exemptions_and_rejects_all_traps) {
  // 1. Exemptions: hc_head, lm_head, tok_embd, Layer-2 PLE, and MTP blk.40.
  ASSERT_TRUE(is_qwen4_rotation_exempt("output_hc_norm.weight"));
  ASSERT_TRUE(is_qwen4_rotation_exempt("output_hc_down.weight"));
  ASSERT_TRUE(is_qwen4_rotation_exempt("output_hc_up.weight"));
  ASSERT_TRUE(is_qwen4_rotation_exempt("hc_head_up.weight"));
  ASSERT_TRUE(is_qwen4_rotation_exempt("output.weight"));
  ASSERT_TRUE(is_qwen4_rotation_exempt("token_embd.weight"));
  ASSERT_TRUE(is_qwen4_rotation_exempt("blk.2.ple_key.weight"));
  ASSERT_TRUE(is_qwen4_rotation_exempt("blk.2.ple_value.weight"));
  ASSERT_TRUE(is_qwen4_rotation_exempt("blk.40.attn_q.weight"));
  ASSERT_TRUE(is_qwen4_rotation_exempt("blk.40.ffn_down_exps.weight"));
  ASSERT_TRUE(is_qwen4_rotation_exempt("blk.40.nextn.eh_proj.weight"));
  ASSERT_TRUE(!is_qwen4_rotation_exempt("blk.0.ssm_out.weight"));
  ASSERT_TRUE(!is_qwen4_rotation_exempt("blk.3.attn_output.weight"));
  ASSERT_TRUE(!is_qwen4_rotation_exempt("blk.39.ffn_down_exps.weight"));

  // 2. Trap 6: D_0 != D_1 MUST be rejected by validate_hc_shared_signs AND site (c1)/(c2) folders!
  constexpr uint32_t HC = 4u;
  constexpr uint32_t D = 2048u;
  std::vector<float> bad_stream_signs(HC * D, 1.0f);
  bad_stream_signs[1u * D + 77u] = -1.0f;  // Stream 1 differs from stream 0 at channel 77!
  ASSERT_TRUE(!validate_hc_shared_signs(bad_stream_signs.data(), HC, D).ok());

  std::vector<float> hc_norm(HC * D, 1.0f);
  std::vector<float> hc_wdi((32u + HC) * HC * D, 0.05f);
  std::vector<float> w_qkvz(16u * D, 0.1f);
  std::vector<float> w_ba(8u * D, 0.1f);
  SiteC1AttnTrunkSpec c1_bad{};
  c1_bad.layer_idx = 0u;
  c1_bad.is_qsa = false;
  c1_bad.hc_attn_w_norm = hc_norm.data();
  c1_bad.explicit_stream_signs = bad_stream_signs.data();
  c1_bad.w_qkvz = w_qkvz.data();
  c1_bad.qkvz_rows = 16u;
  c1_bad.w_beta_alpha = w_ba.data();
  c1_bad.beta_alpha_rows = 8u;
  c1_bad.hc_down.w_down_inject = hc_wdi.data();
  c1_bad.hc_down.down_inject_rows = 32u + HC;
  SiteC1RotationMetas c1_metas{};
  ASSERT_TRUE(!fold_site_c1_attn_trunk(c1_bad, c1_metas).ok());

  // 2b. Omitting hc_down targets (even when apply_fwht == false) MUST be rejected because
  //     hc_down reads x_norm' = diag(D,D,D,D) x_norm and MUST absorb D_2048 signs!
  SiteC1AttnTrunkSpec c1_no_hcdown = c1_bad;
  c1_no_hcdown.explicit_stream_signs = nullptr;
  c1_no_hcdown.hc_down = HcDownInjectTargets{};
  ASSERT_TRUE(!fold_site_c1_attn_trunk(c1_no_hcdown, c1_metas).ok());

  // 3. Trap 4: omitting w_beta_alpha on DeltaNet site (c1) MUST be rejected!
  SiteC1AttnTrunkSpec c1_no_ba = c1_bad;
  c1_no_ba.explicit_stream_signs = nullptr;
  c1_no_ba.w_beta_alpha = nullptr;
  c1_no_ba.beta_alpha_rows = 0u;
  ASSERT_TRUE(!fold_site_c1_attn_trunk(c1_no_ba, c1_metas).ok());

  // 4. Trap 5: omitting w_sh_gate_scalar on FFN site (c2) MUST be rejected!
  std::vector<float> exp_g(2u * 4u * D, 0.1f);
  std::vector<float> exp_u(2u * 4u * D, 0.1f);
  std::vector<float> sh_g(4u * D, 0.1f);
  std::vector<float> sh_u(4u * D, 0.1f);
  std::vector<float> router(2u * D, 0.1f);
  std::vector<float> sh_scalar(D, 0.1f);
  SiteC2FfnTrunkSpec c2_no_scalar{};
  c2_no_scalar.layer_idx = 0u;
  c2_no_scalar.num_experts = 2u;
  c2_no_scalar.moe_inter_size = 4u;
  c2_no_scalar.shared_inter_size = 4u;
  c2_no_scalar.hc_ffn_w_norm = hc_norm.data();
  c2_no_scalar.w_exp_gate = exp_g.data();
  c2_no_scalar.w_exp_up = exp_u.data();
  c2_no_scalar.w_sh_gate = sh_g.data();
  c2_no_scalar.w_sh_up = sh_u.data();
  c2_no_scalar.w_router = router.data();
  c2_no_scalar.w_sh_gate_scalar = nullptr;  // Trap 5 violation!
  c2_no_scalar.hc_down.w_down_inject = hc_wdi.data();
  c2_no_scalar.hc_down.down_inject_rows = 32u + HC;
  SiteC2RotationMetas c2_metas{};
  ASSERT_TRUE(!fold_site_c2_ffn_trunk(c2_no_scalar, c2_metas).ok());

  // Also reject D_0 != D_1 on Site (c2) and missing hc_down on Site (c2)!
  SiteC2FfnTrunkSpec c2_bad_signs = c2_no_scalar;
  c2_bad_signs.w_sh_gate_scalar = sh_scalar.data();
  c2_bad_signs.explicit_stream_signs = bad_stream_signs.data();
  ASSERT_TRUE(!fold_site_c2_ffn_trunk(c2_bad_signs, c2_metas).ok());

  SiteC2FfnTrunkSpec c2_no_hcdown = c2_no_scalar;
  c2_no_hcdown.w_sh_gate_scalar = sh_scalar.data();
  c2_no_hcdown.hc_down = HcDownInjectTargets{};
  ASSERT_TRUE(!fold_site_c2_ffn_trunk(c2_no_hcdown, c2_metas).ok());

  // 5. Reject hc_head and MTP blk.40 across all site folders!
  std::vector<float> w_up_256(HC * D * 256u, 0.1f);
  TensorRotationMeta meta{};
  SiteDHcUpSpec d_head{};
  d_head.layer_idx = 39u;
  d_head.is_hc_head = true;
  d_head.w_up = w_up_256.data();
  ASSERT_TRUE(!fold_site_d_hc_up(d_head, meta).ok());

  SiteDHcUpSpec d_mtp{};
  d_mtp.layer_idx = 40u;
  d_mtp.is_hc_head = false;
  d_mtp.w_up = w_up_256.data();
  ASSERT_TRUE(!fold_site_d_hc_up(d_mtp, meta).ok());

  std::vector<float> dummy_wo(16u * 4096u, 0.1f);
  SiteEQsaOutSpec e_mtp{};
  e_mtp.layer_idx = 40u;
  e_mtp.hidden_size = 16u;
  e_mtp.wo = dummy_wo.data();
  ASSERT_TRUE(!fold_site_e_qsa_out(e_mtp, meta).ok());
}

ARCJET_TEST(rotation_fold_full_deltanet_and_moe_layer_invariance_under_1e4) {
  // Exact Qwen4-35B-A3B block dimensions on EVERY rotation axis:
  //   D = 2048, HC = 4 (FLAT = 8192), LR = 256, V = 32*128 = 4096, inter = 512!
  // Compact output-row count only where non-rotated (4 experts with top-2 routing, 16-row qkvz
  // + 64-row ba, and full 2048-row w_out/w_down projections to keep host test < 1s!).
  constexpr uint32_t MAX_T = 64u;
  constexpr uint32_t HC = 4u;
  constexpr uint32_t D = 2048u;
  constexpr uint32_t FLAT = HC * D;  // 8192
  constexpr uint32_t LR = 256u;
  constexpr uint32_t HV = 32u;
  constexpr uint32_t DV = 128u;
  constexpr uint32_t VDIM = HV * DV;  // 4096
  constexpr uint32_t NUM_EXP = 4u;
  constexpr uint32_t TOP_K = 2u;
  constexpr uint32_t INTER = 512u;
  constexpr uint32_t QKVZ_ROWS = 32u;
  constexpr uint32_t BA_ROWS = 64u;
  constexpr float EPS = 1e-6f;

  // Input 4-stream residual with sharp synthetic outliers across M in {1, 4, 16, 64}.
  auto res_hc_init_full = rand_f32(static_cast<size_t>(MAX_T) * FLAT, 1001u, 0.5f);
  res_hc_init_full[17] = 18.0f;
  res_hc_init_full[FLAT + 513] = -22.0f;
  res_hc_init_full[15ULL * FLAT + 1021] = 27.0f;
  res_hc_init_full[63ULL * FLAT + 2047] = -31.0f;

  // Natural-basis weights
  auto hc_attn_wnorm = rand_f32(FLAT, 1002u, 1.0f);
  auto hc_attn_wdi = rand_f32(static_cast<size_t>(LR + HC) * FLAT, 1003u, 0.04f);
  auto hc_attn_wup = rand_f32(static_cast<size_t>(FLAT) * LR, 1004u, 0.08f);
  auto w_qkvz = rand_f32(static_cast<size_t>(QKVZ_ROWS) * D, 1005u, 0.05f);
  auto w_ba = rand_f32(static_cast<size_t>(BA_ROWS) * D, 1006u, 0.05f);
  auto ssm_norm_tied = rand_f32(DV, 1007u, 1.2f);
  auto w_ssm_out = rand_f32(static_cast<size_t>(D) * VDIM, 1008u, 0.03f);
  auto dn_o_raw_full = rand_f32(static_cast<size_t>(MAX_T) * VDIM, 1009u, 0.6f);
  auto dn_z_full = rand_f32(static_cast<size_t>(MAX_T) * VDIM, 1010u, 1.0f);

  auto hc_ffn_wnorm = rand_f32(FLAT, 1011u, 1.0f);
  auto hc_ffn_wdi = rand_f32(static_cast<size_t>(LR + HC) * FLAT, 1012u, 0.04f);
  auto hc_ffn_wup = rand_f32(static_cast<size_t>(FLAT) * LR, 1013u, 0.08f);
  auto w_router = rand_f32(static_cast<size_t>(NUM_EXP) * D, 1014u, 0.05f);
  auto w_exp_gate = rand_f32(static_cast<size_t>(NUM_EXP) * INTER * D, 1015u, 0.04f);
  auto w_exp_up = rand_f32(static_cast<size_t>(NUM_EXP) * INTER * D, 1016u, 0.04f);
  auto w_exp_down = rand_f32(static_cast<size_t>(NUM_EXP) * D * INTER, 1017u, 0.04f);
  auto w_sh_gate = rand_f32(static_cast<size_t>(INTER) * D, 1018u, 0.04f);
  auto w_sh_up = rand_f32(static_cast<size_t>(INTER) * D, 1019u, 0.04f);
  auto w_sh_down = rand_f32(static_cast<size_t>(D) * INTER, 1020u, 0.04f);
  auto w_sh_gate_scalar = rand_f32(D, 1021u, 0.06f);

  // Strictly exempt downstream consumers reading natural-basis `res_hc_final`:
  //   - Layer-2 PLE (norm + dilated gate/conv on natural-basis res_hc),
  //   - Final `hc_head` -> `lm_head` projection,
  //   - MTP `blk.40` (`nextn.hnorm` + `nextn.eh_proj`).
  auto ple_key_vec = rand_f32(static_cast<size_t>(MAX_T) * FLAT, 1030u, 0.4f);
  auto ple_val_vec = rand_f32(static_cast<size_t>(MAX_T) * D, 1031u, 0.4f);
  auto ple_wnorm_q = rand_f32(FLAT, 1032u, 1.0f);
  auto hc_head_wnorm = rand_f32(FLAT, 1033u, 1.0f);
  auto hc_head_wdi = rand_f32(static_cast<size_t>(LR + HC) * FLAT, 1034u, 0.04f);
  auto hc_head_wup = rand_f32(static_cast<size_t>(FLAT) * LR, 1035u, 0.08f);
  auto lm_head_w = rand_f32(32u * D, 1036u, 0.05f);
  auto mtp_hnorm = rand_f32(FLAT, 1037u, 1.0f);
  auto mtp_eh_proj = rand_f32(32u * FLAT, 1038u, 0.04f);

  // Helper running the complete DeltaNet + MoE + Shared + HC layer for batch size `T`,
  // plus downstream exempt Layer-2 PLE, `hc_head -> lm_head`, and MTP `blk.40` handoff.
  auto run_layer = [&](uint32_t T,
                       const std::vector<float>& attn_wnorm,
                       const std::vector<float>& attn_wdi,
                       const std::vector<float>& attn_wup,
                       const std::vector<float>& qkvz_w,
                       const std::vector<float>& ba_w,
                       const std::vector<float>& ssm_norm_w,
                       bool ssm_norm_untied,
                       const std::vector<float>& ssm_out_w,
                       const std::vector<float>& ffn_wnorm,
                       const std::vector<float>& ffn_wdi,
                       const std::vector<float>& ffn_wup,
                       const std::vector<float>& router_w,
                       const std::vector<float>& eg_w,
                       const std::vector<float>& eu_w,
                       const std::vector<float>& ed_w,
                       const std::vector<float>& sg_w,
                       const std::vector<float>& su_w,
                       const std::vector<float>& sd_w,
                       const std::vector<float>& sh_scalar_w,
                       const TensorRotationMeta& m_c3_attn,
                       const TensorRotationMeta& m_d_attn,
                       const TensorRotationMeta& m_c1,
                       const TensorRotationMeta& m_a,
                       const TensorRotationMeta& m_c3_ffn,
                       const TensorRotationMeta& m_d_ffn,
                       const TensorRotationMeta& m_c2,
                       const TensorRotationMeta& m_b_moe,
                       const TensorRotationMeta& m_b_sh,
                       bool buggy_overwrite_x_norm) {
    struct LayerOut {
      std::vector<float> qkvz, ba, y_attn, router_logits, sh_dots, y_ffn, res_hc_final;
      std::vector<float> ple_gated_out, hc_head_logits, mtp_handoff;
    } out{};

    std::vector<float> res_hc(res_hc_init_full.begin(),
                              res_hc_init_full.begin() + static_cast<ptrdiff_t>(T) * FLAT);

    // 1. Pre-attn HC (sites c3-attn & d-attn)
    const auto hc_a = run_hc_forward(res_hc.data(), attn_wnorm.data(), attn_wdi.data(),
                                     attn_wup.data(), T, HC, D, LR, EPS, m_c3_attn, m_d_attn,
                                     buggy_overwrite_x_norm);
    // 2. Site (c1): online H_2048 on u_attn -> qkvz AND beta_alpha (Trap 4!)
    const auto u_attn = apply_online_fwht_f32(hc_a.mixed.data(), T, D, m_c1);
    out.qkvz = matmul_nt_f32(u_attn.data(), qkvz_w.data(), T, QKVZ_ROWS, D);
    out.ba = matmul_nt_f32(u_attn.data(), ba_w.data(), T, BA_ROWS, D);

    // 3. Site (a): deltanet_norm_gated (tied or untied [4096]) + online H_4096 -> ssm_out
    std::vector<float> dn_onorm(static_cast<size_t>(T) * VDIM, 0.0f);
    for (uint32_t t = 0u; t < T; ++t) {
      for (uint32_t hv = 0u; hv < HV; ++hv) {
        const float* oh = dn_o_raw_full.data() + (static_cast<size_t>(t) * HV + hv) * DV;
        const float* zh = dn_z_full.data() + (static_cast<size_t>(t) * HV + hv) * DV;
        const float* nw = ssm_norm_w.data() + (ssm_norm_untied ? static_cast<size_t>(hv) * DV : 0u);
        float* dst = dn_onorm.data() + (static_cast<size_t>(t) * HV + hv) * DV;
        float sq = 0.0f;
        for (uint32_t d = 0u; d < DV; ++d) sq += oh[d] * oh[d];
        const float inv = 1.0f / std::sqrt(sq / static_cast<float>(DV) + EPS);
        for (uint32_t d = 0u; d < DV; ++d) dst[d] = oh[d] * inv * nw[d] * sigmoid_f(zh[d]);
      }
    }
    const auto dn_in = apply_online_fwht_f32(dn_onorm.data(), T, VDIM, m_a);
    out.y_attn = matmul_nt_f32(dn_in.data(), ssm_out_w.data(), T, D, VDIM);

    // 4. Post-attn HC combine (natural basis!)
    hc_combine_inplace(res_hc, out.y_attn, hc_a.inject, T, HC, D);

    // 5. Pre-FFN HC (sites c3-ffn & d-ffn)
    const auto hc_f = run_hc_forward(res_hc.data(), ffn_wnorm.data(), ffn_wdi.data(),
                                     ffn_wup.data(), T, HC, D, LR, EPS, m_c3_ffn, m_d_ffn,
                                     buggy_overwrite_x_norm);
    // 6. Site (c2): online H_2048 on u_ffn -> router, experts, shared expert, AND w_sh_gate_scalar!
    const auto u_ffn = apply_online_fwht_f32(hc_f.mixed.data(), T, D, m_c2);
    out.router_logits = matmul_nt_f32(u_ffn.data(), router_w.data(), T, NUM_EXP, D);

    out.y_ffn.assign(static_cast<size_t>(T) * D, 0.0f);
    out.sh_dots.resize(T, 0.0f);
    for (uint32_t t = 0u; t < T; ++t) {
      // Softmax top-2 routing
      const float* rl = out.router_logits.data() + static_cast<size_t>(t) * NUM_EXP;
      std::array<std::pair<float, uint32_t>, NUM_EXP> scored{};
      float mx = rl[0];
      for (uint32_t e = 0u; e < NUM_EXP; ++e) mx = std::max(mx, rl[e]);
      float sum_p = 0.0f;
      for (uint32_t e = 0u; e < NUM_EXP; ++e) {
        const float p = std::exp(rl[e] - mx);
        scored[e] = {p, e};
        sum_p += p;
      }
      std::sort(scored.begin(), scored.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
      float top_sum = 0.0f;
      for (uint32_t k = 0u; k < TOP_K; ++k) top_sum += scored[k].first / sum_p;

      const float* ut = u_ffn.data() + static_cast<size_t>(t) * D;
      for (uint32_t k = 0u; k < TOP_K; ++k) {
        const uint32_t e = scored[k].second;
        const float wt = (scored[k].first / sum_p) / top_sum;
        const auto g = matmul_nt_f32(ut, eg_w.data() + static_cast<size_t>(e) * INTER * D, 1u,
                                     INTER, D);
        const auto u = matmul_nt_f32(ut, eu_w.data() + static_cast<size_t>(e) * INTER * D, 1u,
                                     INTER, D);
        std::vector<float> act(INTER);
        for (uint32_t i = 0u; i < INTER; ++i) act[i] = silu_f(g[i]) * u[i];
        // Site (b): online H_512 before W_down[e]
        const auto act_rot = apply_online_fwht_f32(act.data(), 1u, INTER, m_b_moe);
        const auto eo = matmul_nt_f32(act_rot.data(),
                                      ed_w.data() + static_cast<size_t>(e) * D * INTER, 1u, D,
                                      INTER);
        for (uint32_t d = 0u; d < D; ++d) out.y_ffn[static_cast<size_t>(t) * D + d] += wt * eo[d];
      }

      // Shared expert + scalar gate (Trap 5!)
      const auto sg = matmul_nt_f32(ut, sg_w.data(), 1u, INTER, D);
      const auto su = matmul_nt_f32(ut, su_w.data(), 1u, INTER, D);
      std::vector<float> sact(INTER);
      for (uint32_t i = 0u; i < INTER; ++i) sact[i] = silu_f(sg[i]) * su[i];
      const auto sact_rot = apply_online_fwht_f32(sact.data(), 1u, INTER, m_b_sh);
      const auto so = matmul_nt_f32(sact_rot.data(), sd_w.data(), 1u, D, INTER);
      float dot_sc = 0.0f;
      for (uint32_t d = 0u; d < D; ++d) dot_sc += ut[d] * sh_scalar_w[d];
      out.sh_dots[t] = dot_sc;
      const float g_sh = sigmoid_f(dot_sc);
      for (uint32_t d = 0u; d < D; ++d) out.y_ffn[static_cast<size_t>(t) * D + d] += g_sh * so[d];
    }

    // 7. Post-FFN HC combine (natural basis!)
    hc_combine_inplace(res_hc, out.y_ffn, hc_f.inject, T, HC, D);
    out.res_hc_final = res_hc;

    // 8. Strictly exempt downstream natural-basis consumers:
    //    (i) Layer-2 PLE gate on natural-basis res_hc_final
    const auto ple_q_norm = grouped_rms_norm_f32(res_hc.data(), ple_wnorm_q.data(), T, HC, D, EPS);
    out.ple_gated_out.resize(static_cast<size_t>(T) * FLAT, 0.0f);
    for (uint32_t t = 0u; t < T; ++t) {
      for (uint32_t s = 0u; s < HC; ++s) {
        const float* pq = ple_q_norm.data() + (static_cast<size_t>(t) * HC + s) * D;
        const float* pk = ple_key_vec.data() + (static_cast<size_t>(t) * HC + s) * D;
        const float* pv = ple_val_vec.data() + static_cast<size_t>(t) * D;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < D; ++d) dot += pq[d] * pk[d];
        const float g = sigmoid_f(dot / std::sqrt(static_cast<float>(D)));
        float* dst = out.ple_gated_out.data() + (static_cast<size_t>(t) * HC + s) * D;
        for (uint32_t d = 0u; d < D; ++d) dst[d] = res_hc[(static_cast<size_t>(t) * HC + s) * D + d] + g * pv[d];
      }
    }
    //    (ii) Final exempt `hc_head` -> `lm_head`
    const TensorRotationMeta kNoneLocal{};
    const auto hc_h = run_hc_forward(res_hc.data(), hc_head_wnorm.data(), hc_head_wdi.data(),
                                     hc_head_wup.data(), T, HC, D, LR, EPS, kNoneLocal, kNoneLocal);
    out.hc_head_logits = matmul_nt_f32(hc_h.mixed.data(), lm_head_w.data(), T, 32u, D);
    //    (iii) Exempt MTP `blk.40` handoff (`nextn.hnorm` + `eh_proj` on natural-basis `res_hc`)
    const auto mtp_hn = grouped_rms_norm_f32(res_hc.data(), mtp_hnorm.data(), T, HC, D, EPS);
    out.mtp_handoff = matmul_nt_f32(mtp_hn.data(), mtp_eh_proj.data(), T, 32u, FLAT);

    return out;
  };

  // Clone weights & fold ALL sites (a), (b-moe), (b-shared), (c1), (c2), (c3-attn), (c3-ffn), (d-attn), (d-ffn)!
  auto r_attn_wnorm = hc_attn_wnorm;
  auto r_attn_wdi = hc_attn_wdi;
  auto r_attn_wup = hc_attn_wup;
  auto r_qkvz = w_qkvz;
  auto r_ba = w_ba;
  std::vector<float> r_ssm_norm_untied;
  auto r_ssm_out = w_ssm_out;

  auto r_ffn_wnorm = hc_ffn_wnorm;
  auto r_ffn_wdi = hc_ffn_wdi;
  auto r_ffn_wup = hc_ffn_wup;
  auto r_router = w_router;
  auto r_exp_gate = w_exp_gate;
  auto r_exp_up = w_exp_up;
  auto r_exp_down = w_exp_down;
  auto r_sh_gate = w_sh_gate;
  auto r_sh_up = w_sh_up;
  auto r_sh_down = w_sh_down;
  auto r_sh_scalar = w_sh_gate_scalar;

  SiteC1AttnTrunkSpec c1{};
  c1.layer_idx = 0u;
  c1.is_qsa = false;
  c1.hc_attn_w_norm = r_attn_wnorm.data();
  c1.w_qkvz = r_qkvz.data();
  c1.qkvz_rows = QKVZ_ROWS;
  c1.w_beta_alpha = r_ba.data();
  c1.beta_alpha_rows = BA_ROWS;
  c1.hc_down.apply_fwht = true;
  c1.hc_down.w_down_inject = r_attn_wdi.data();
  c1.hc_down.down_inject_rows = LR + HC;
  SiteC1RotationMetas m_c1{};
  ASSERT_TRUE(fold_site_c1_attn_trunk(c1, m_c1).ok());

  SiteDHcUpSpec d_attn{};
  d_attn.layer_idx = 0u;
  d_attn.is_ffn = false;
  d_attn.w_up = r_attn_wup.data();
  TensorRotationMeta m_d_attn{};
  ASSERT_TRUE(fold_site_d_hc_up(d_attn, m_d_attn).ok());
  ASSERT_TRUE(m_d_attn.signs_online);

  SiteASsmOutSpec sa{};
  sa.layer_idx = 0u;
  sa.ssm_norm_in = ssm_norm_tied.data();
  sa.ssm_norm_in_len = DV;
  sa.ssm_norm_untied_out = &r_ssm_norm_untied;
  sa.w_out = r_ssm_out.data();
  TensorRotationMeta m_a{};
  ASSERT_TRUE(fold_site_a_ssm_out(sa, m_a).ok());
  ASSERT_EQ(r_ssm_norm_untied.size(), static_cast<size_t>(VDIM));
  ASSERT_TRUE(!m_a.signs_online);

  SiteC2FfnTrunkSpec c2{};
  c2.layer_idx = 0u;
  c2.num_experts = NUM_EXP;
  c2.moe_inter_size = INTER;
  c2.shared_inter_size = INTER;
  c2.hc_ffn_w_norm = r_ffn_wnorm.data();
  c2.w_exp_gate = r_exp_gate.data();
  c2.w_exp_up = r_exp_up.data();
  c2.w_sh_gate = r_sh_gate.data();
  c2.w_sh_up = r_sh_up.data();
  c2.w_router = r_router.data();
  c2.w_sh_gate_scalar = r_sh_scalar.data();
  c2.hc_down.apply_fwht = true;
  c2.hc_down.w_down_inject = r_ffn_wdi.data();
  c2.hc_down.down_inject_rows = LR + HC;
  SiteC2RotationMetas m_c2{};
  ASSERT_TRUE(fold_site_c2_ffn_trunk(c2, m_c2).ok());

  SiteDHcUpSpec d_ffn{};
  d_ffn.layer_idx = 0u;
  d_ffn.is_ffn = true;
  d_ffn.w_up = r_ffn_wup.data();
  TensorRotationMeta m_d_ffn{};
  ASSERT_TRUE(fold_site_d_hc_up(d_ffn, m_d_ffn).ok());

  SiteBSwigluDownSpec sb_moe{};
  sb_moe.layer_idx = 0u;
  sb_moe.num_experts = NUM_EXP;
  sb_moe.is_shared_expert = false;
  sb_moe.w_up_exps = r_exp_up.data();
  sb_moe.w_down_exps = r_exp_down.data();
  TensorRotationMeta m_b_moe{};
  ASSERT_TRUE(fold_site_b_swiglu_down(sb_moe, m_b_moe).ok());

  SiteBSwigluDownSpec sb_sh{};
  sb_sh.layer_idx = 0u;
  sb_sh.num_experts = 1u;
  sb_sh.is_shared_expert = true;
  sb_sh.w_up_exps = r_sh_up.data();
  sb_sh.w_down_exps = r_sh_down.data();
  TensorRotationMeta m_b_sh{};
  ASSERT_TRUE(fold_site_b_swiglu_down(sb_sh, m_b_sh).ok());

  const TensorRotationMeta kNone{};
  // Verify exact invariance (< 1e-4 FP32 rel error) across ALL batch regimes M in {1, 4, 16, 64}
  // including natural-basis Layer-2 PLE, exempt hc_head -> lm_head, and exempt MTP blk.40!
  for (uint32_t M : {1u, 4u, 16u, 64u}) {
    const auto ref = run_layer(
        M, hc_attn_wnorm, hc_attn_wdi, hc_attn_wup, w_qkvz, w_ba, ssm_norm_tied, false, w_ssm_out,
        hc_ffn_wnorm, hc_ffn_wdi, hc_ffn_wup, w_router, w_exp_gate, w_exp_up, w_exp_down, w_sh_gate,
        w_sh_up, w_sh_down, w_sh_gate_scalar, kNone, kNone, kNone, kNone, kNone, kNone, kNone,
        kNone, kNone, /*buggy_overwrite_x_norm=*/false);

    const auto rot = run_layer(
        M, r_attn_wnorm, r_attn_wdi, r_attn_wup, r_qkvz, r_ba, r_ssm_norm_untied, /*untied=*/true,
        r_ssm_out, r_ffn_wnorm, r_ffn_wdi, r_ffn_wup, r_router, r_exp_gate, r_exp_up, r_exp_down,
        r_sh_gate, r_sh_up, r_sh_down, r_sh_scalar, m_c1.hc_down_meta, m_d_attn, m_c1.trunk_meta,
        m_a, m_c2.hc_down_meta, m_d_ffn, m_c2.trunk_meta, m_b_moe, m_b_sh,
        /*buggy_overwrite_x_norm=*/false);

    ASSERT_TRUE(rel_l2_err(ref.qkvz, rot.qkvz) < 1e-4);
    ASSERT_TRUE(rel_l2_err(ref.ba, rot.ba) < 1e-4);
    ASSERT_TRUE(rel_l2_err(ref.y_attn, rot.y_attn) < 1e-4);
    ASSERT_TRUE(rel_l2_err(ref.router_logits, rot.router_logits) < 1e-4);
    ASSERT_TRUE(rel_l2_err(ref.sh_dots, rot.sh_dots) < 1e-4);
    ASSERT_TRUE(rel_l2_err(ref.y_ffn, rot.y_ffn) < 1e-4);
    ASSERT_TRUE(rel_l2_err(ref.res_hc_final, rot.res_hc_final) < 1e-4);
    ASSERT_TRUE(rel_l2_err(ref.ple_gated_out, rot.ple_gated_out) < 1e-4);
    ASSERT_TRUE(rel_l2_err(ref.hc_head_logits, rot.hc_head_logits) < 1e-4);
    ASSERT_TRUE(rel_l2_err(ref.mtp_handoff, rot.mtp_handoff) < 1e-4);

    if (M == 4u) {
      // Non-tautological sensitivity check (Trap 6): overwriting x_norm in-place breaks output!
      const auto buggy = run_layer(
          M, r_attn_wnorm, r_attn_wdi, r_attn_wup, r_qkvz, r_ba, r_ssm_norm_untied, /*untied=*/true,
          r_ssm_out, r_ffn_wnorm, r_ffn_wdi, r_ffn_wup, r_router, r_exp_gate, r_exp_up, r_exp_down,
          r_sh_gate, r_sh_up, r_sh_down, r_sh_scalar, m_c1.hc_down_meta, m_d_attn, m_c1.trunk_meta,
          m_a, m_c2.hc_down_meta, m_d_ffn, m_c2.trunk_meta, m_b_moe, m_b_sh,
          /*buggy_overwrite_x_norm=*/true);
      ASSERT_TRUE(rel_l2_err(ref.qkvz, buggy.qkvz) > 0.5);
    }
  }

  // Also verify trunk-only folding (`hc_down.apply_fwht == false`): hc_down absorbs diag(D,D,D,D)
  // signs offline with `hc_down_meta == NONE` (zero runtime FWHT on hc_down) and < 1e-4 invariance!
  {
    auto t_attn_wnorm = hc_attn_wnorm;
    auto t_attn_wdi = hc_attn_wdi;
    auto t_qkvz = w_qkvz;
    auto t_ba = w_ba;
    SiteC1AttnTrunkSpec c1_trunk{};
    c1_trunk.layer_idx = 1u;
    c1_trunk.is_qsa = false;
    c1_trunk.hc_attn_w_norm = t_attn_wnorm.data();
    c1_trunk.w_qkvz = t_qkvz.data();
    c1_trunk.qkvz_rows = QKVZ_ROWS;
    c1_trunk.w_beta_alpha = t_ba.data();
    c1_trunk.beta_alpha_rows = BA_ROWS;
    c1_trunk.hc_down.apply_fwht = false;
    c1_trunk.hc_down.w_down_inject = t_attn_wdi.data();
    c1_trunk.hc_down.down_inject_rows = LR + HC;
    SiteC1RotationMetas m_c1_trunk{};
    ASSERT_TRUE(fold_site_c1_attn_trunk(c1_trunk, m_c1_trunk).ok());
    ASSERT_TRUE(!m_c1_trunk.hc_down_meta.enabled());
    ASSERT_TRUE(m_c1_trunk.trunk_meta.enabled());

    const auto ref4 = run_layer(
        4u, hc_attn_wnorm, hc_attn_wdi, hc_attn_wup, w_qkvz, w_ba, ssm_norm_tied, false, w_ssm_out,
        hc_ffn_wnorm, hc_ffn_wdi, hc_ffn_wup, w_router, w_exp_gate, w_exp_up, w_exp_down, w_sh_gate,
        w_sh_up, w_sh_down, w_sh_gate_scalar, kNone, kNone, kNone, kNone, kNone, kNone, kNone,
        kNone, kNone, false);
    const auto rot4 = run_layer(
        4u, t_attn_wnorm, t_attn_wdi, hc_attn_wup, t_qkvz, t_ba, ssm_norm_tied, false, w_ssm_out,
        hc_ffn_wnorm, hc_ffn_wdi, hc_ffn_wup, w_router, w_exp_gate, w_exp_up, w_exp_down, w_sh_gate,
        w_sh_up, w_sh_down, w_sh_gate_scalar, m_c1_trunk.hc_down_meta, kNone, m_c1_trunk.trunk_meta,
        kNone, kNone, kNone, kNone, kNone, kNone, false);
    ASSERT_TRUE(rel_l2_err(ref4.qkvz, rot4.qkvz) < 1e-4);
    ASSERT_TRUE(rel_l2_err(ref4.ba, rot4.ba) < 1e-4);
    ASSERT_TRUE(rel_l2_err(ref4.res_hc_final, rot4.res_hc_final) < 1e-4);
  }
}

ARCJET_TEST(rotation_fold_full_qsa_layer_c1_c3_d_e_invariance_under_1e4) {
  constexpr uint32_t T = 2u;
  constexpr uint32_t HC = 4u;
  constexpr uint32_t D = 2048u;
  constexpr uint32_t FLAT = HC * D;
  constexpr uint32_t LR = 256u;
  constexpr uint32_t QDIM = 4096u;
  constexpr float EPS = 1e-6f;

  auto res_hc = rand_f32(static_cast<size_t>(T) * FLAT, 2001u, 0.5f);
  auto hc_wnorm = rand_f32(FLAT, 2002u, 1.0f);
  auto hc_wdi = rand_f32(static_cast<size_t>(LR + HC) * FLAT, 2003u, 0.04f);
  auto hc_wup = rand_f32(static_cast<size_t>(FLAT) * LR, 2004u, 0.08f);
  auto wq = rand_f32(64u * D, 2005u, 0.05f);
  auto wk = rand_f32(32u * D, 2006u, 0.05f);
  auto wv = rand_f32(32u * D, 2007u, 0.05f);
  auto idx_q = rand_f32(32u * D, 2008u, 0.05f);
  auto idx_k = rand_f32(16u * D, 2009u, 0.05f);
  auto attn_gated = rand_f32(static_cast<size_t>(T) * QDIM, 2010u, 0.5f);
  auto wo = rand_f32(static_cast<size_t>(D) * QDIM, 2011u, 0.03f);

  const TensorRotationMeta kNone{};
  const auto hc_ref = run_hc_forward(res_hc.data(), hc_wnorm.data(), hc_wdi.data(), hc_wup.data(),
                                     T, HC, D, LR, EPS, kNone, kNone);
  const auto q_ref = matmul_nt_f32(hc_ref.mixed.data(), wq.data(), T, 64u, D);
  const auto k_ref = matmul_nt_f32(hc_ref.mixed.data(), wk.data(), T, 32u, D);
  const auto v_ref = matmul_nt_f32(hc_ref.mixed.data(), wv.data(), T, 32u, D);
  const auto iq_ref = matmul_nt_f32(hc_ref.mixed.data(), idx_q.data(), T, 32u, D);
  const auto ik_ref = matmul_nt_f32(hc_ref.mixed.data(), idx_k.data(), T, 16u, D);
  const auto y_ref = matmul_nt_f32(attn_gated.data(), wo.data(), T, D, QDIM);

  auto r_wnorm = hc_wnorm;
  auto r_wdi = hc_wdi;
  auto r_wup = hc_wup;
  auto r_wq = wq, r_wk = wk, r_wv = wv, r_iq = idx_q, r_ik = idx_k, r_wo = wo;

  SiteC1AttnTrunkSpec c1{};
  c1.layer_idx = 3u;
  c1.is_qsa = true;
  c1.hc_attn_w_norm = r_wnorm.data();
  c1.wq = r_wq.data();
  c1.wq_rows = 64u;
  c1.wk = r_wk.data();
  c1.wk_rows = 32u;
  c1.wv = r_wv.data();
  c1.wv_rows = 32u;
  c1.idx_q_proj = r_iq.data();
  c1.idx_q_rows = 32u;
  c1.idx_k_proj = r_ik.data();
  c1.idx_k_rows = 16u;
  c1.hc_down.apply_fwht = true;
  c1.hc_down.w_down_inject = r_wdi.data();
  c1.hc_down.down_inject_rows = LR + HC;
  SiteC1RotationMetas m_c1{};
  ASSERT_TRUE(fold_site_c1_attn_trunk(c1, m_c1).ok());

  SiteDHcUpSpec sd{};
  sd.layer_idx = 3u;
  sd.is_ffn = false;
  sd.w_up = r_wup.data();
  TensorRotationMeta m_d{};
  ASSERT_TRUE(fold_site_d_hc_up(sd, m_d).ok());

  SiteEQsaOutSpec se{};
  se.layer_idx = 3u;
  se.wo = r_wo.data();
  TensorRotationMeta m_e{};
  ASSERT_TRUE(fold_site_e_qsa_out(se, m_e).ok());
  ASSERT_TRUE(m_e.signs_online);
  ASSERT_EQ(static_cast<uint8_t>(m_e.kind), static_cast<uint8_t>(RotationKind::FWHT_4096));

  const auto hc_rot = run_hc_forward(res_hc.data(), r_wnorm.data(), r_wdi.data(), r_wup.data(), T,
                                     HC, D, LR, EPS, m_c1.hc_down_meta, m_d);
  const auto u_rot = apply_online_fwht_f32(hc_rot.mixed.data(), T, D, m_c1.trunk_meta);
  const auto q_rot = matmul_nt_f32(u_rot.data(), r_wq.data(), T, 64u, D);
  const auto k_rot = matmul_nt_f32(u_rot.data(), r_wk.data(), T, 32u, D);
  const auto v_rot = matmul_nt_f32(u_rot.data(), r_wv.data(), T, 32u, D);
  const auto iq_rot = matmul_nt_f32(u_rot.data(), r_iq.data(), T, 32u, D);
  const auto ik_rot = matmul_nt_f32(u_rot.data(), r_ik.data(), T, 16u, D);

  // Site (e): online D_4096 + H_4096 before wo.
  const auto ag_rot = apply_online_fwht_f32(attn_gated.data(), T, QDIM, m_e);
  const auto y_rot = matmul_nt_f32(ag_rot.data(), r_wo.data(), T, D, QDIM);

  ASSERT_TRUE(rel_l2_err(q_ref, q_rot) < 1e-4);
  ASSERT_TRUE(rel_l2_err(k_ref, k_rot) < 1e-4);
  ASSERT_TRUE(rel_l2_err(v_ref, v_rot) < 1e-4);
  ASSERT_TRUE(rel_l2_err(iq_ref, iq_rot) < 1e-4);
  ASSERT_TRUE(rel_l2_err(ik_ref, ik_rot) < 1e-4);
  ASSERT_TRUE(rel_l2_err(y_ref, y_rot) < 1e-4);
}

ARCJET_TEST(qwen4_weights_detects_untied_ssm_norm_and_per_tensor_rotation_meta) {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / "arcjet_w2_rot_weights_test";
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);

  struct MiniPackOpts {
    bool untie_ssm = false;
    bool set_rot_flags = false;
    bool set_site_a_flag = true;
    bool poison_exempt_hc_head = false;
    bool poison_exempt_mtp = false;
    bool poison_c3_without_c1 = false;
    bool poison_c3_without_c2 = false;
    bool poison_wrong_kind_on_ssm_out = false;
    bool poison_trap4_missing_ba_rot = false;
    bool poison_unaligned_ssm_norm_bytes = false;
  };

  auto build_mini_pack = [&](const fs::path& out_path, const MiniPackOpts& mo) {
    ArcjetModelConfig cfg{};
    cfg.arch_id = Qwen4Config::arch_id;
    cfg.num_hidden_layers = 4;  // layers 0,1,2 DeltaNet, layer 3 QSA
    cfg.hidden_size = 64;
    cfg.vocab_size = 64;
    cfg.rms_norm_eps = 1e-6f;
    cfg.max_position_embeddings = 1024;
    cfg.full_attention_interval = 4;
    cfg.hc_count = 4;
    cfg.hc_lowrank = 32;
    cfg.ple_layer_id = 1;
    cfg.deltanet_num_k_heads = 2;
    cfg.deltanet_head_k_dim = 32;
    cfg.deltanet_num_v_heads = 4;
    cfg.deltanet_head_v_dim = 32;
    cfg.qsa_num_attention_heads = 4;
    cfg.qsa_num_kv_heads = 2;
    cfg.qsa_head_dim = 32;
    cfg.qsa_rotary_dim = 16;
    cfg.qsa_rope_theta = 10000.0f;
    cfg.indexer_budget = 64;
    cfg.indexer_compress_ratio = 4;
    cfg.num_experts = 2;
    cfg.num_experts_per_tok = 2;
    cfg.moe_intermediate_size = 32;
    cfg.shared_expert_intermediate_size = 32;
    cfg.mtp_num_hidden_layers = 1;

    ArcjetWriter writer(64ULL * 1024 * 1024);
    std::array<uint8_t, 32> sha{};
    ASSERT_TRUE(writer.open(out_path.string(), cfg, header_flags::kHasMtp, sha).ok());

    struct Rec {
      uint32_t idx;
      uint64_t bytes;
    };
    std::vector<Rec> recs;
    auto add_f32 = [&](const std::string& name, uint64_t len, uint16_t lid, uint8_t gk,
                       uint64_t extra_unaligned_bytes = 0ULL) {
      PlannedTensorInput p{};
      p.name = name;
      p.dtype = ArcjetDType::FP32;
      p.layout = ArcjetLayout::ROW_MAJOR;
      p.ndim = 1;
      p.shape = {len, 0, 0, 0};
      p.byte_size = len * sizeof(float) + extra_unaligned_bytes;
      p.layer_idx = lid;
      p.group_kind = gk;
      auto r = writer.add_tensor_plan(p);
      ASSERT_TRUE(r.ok());
      recs.push_back({r.value(), p.byte_size});
    };
    auto add_w8 = [&](const std::string& name, uint64_t N, uint64_t K, uint16_t lid, uint8_t gk,
                      uint8_t flags = 0u) {
      PlannedTensorInput p{};
      p.name = name;
      p.dtype = ArcjetDType::W8_XE;
      p.layout = ArcjetLayout::XE_TILE;
      p.ndim = 2;
      p.quant_group_size = 32;
      p.shape = {N, K, 0, 0};
      p.byte_size = w8_bytes_for(N, K, 32);
      p.layer_idx = lid;
      p.group_kind = gk;
      p.tensor_flags = flags;
      auto r = writer.add_tensor_plan(p);
      ASSERT_TRUE(r.ok());
      recs.push_back({r.value(), p.byte_size});
    };
    auto add_w8_exp = [&](const std::string& name, uint64_t E, uint64_t N, uint64_t K, uint16_t lid,
                          uint8_t gk, uint8_t flags = 0u) {
      PlannedTensorInput p{};
      p.name = name;
      p.dtype = ArcjetDType::W8_XE;
      p.layout = ArcjetLayout::XE_TILE;
      p.ndim = 3;
      p.quant_group_size = 32;
      p.shape = {E, N, K, 0};
      p.byte_size = E * w8_bytes_for(N, K, 32);
      p.layer_idx = lid;
      p.group_kind = gk;
      p.tensor_flags = flags;
      auto r = writer.add_tensor_plan(p);
      ASSERT_TRUE(r.ok());
      recs.push_back({r.value(), p.byte_size});
    };

    const uint64_t H = cfg.hidden_size;
    const uint64_t FLAT = static_cast<uint64_t>(cfg.hc_count) * H;
    const uint64_t LR = cfg.hc_lowrank;
    const uint64_t KDIM = static_cast<uint64_t>(cfg.deltanet_num_k_heads) * cfg.deltanet_head_k_dim;
    const uint64_t VDIM = static_cast<uint64_t>(cfg.deltanet_num_v_heads) * cfg.deltanet_head_v_dim;
    const uint64_t CCH = 2ULL * KDIM + VDIM;
    const uint64_t QDIM = static_cast<uint64_t>(cfg.qsa_num_attention_heads) * cfg.qsa_head_dim;
    const uint64_t KVDIM = static_cast<uint64_t>(cfg.qsa_num_kv_heads) * cfg.qsa_head_dim;

    const uint8_t fl_a = (mo.set_rot_flags && mo.set_site_a_flag)
                             ? pack_tensor_rotation_flags(
                                   0u, {RotationKind::FWHT_4096, 0u, false})
                             : 0u;
    const uint8_t fl_b = mo.set_rot_flags
                             ? pack_tensor_rotation_flags(
                                   0u, {RotationKind::FWHT_512, 0u, false})
                             : 0u;
    const uint8_t fl_c = mo.set_rot_flags
                             ? pack_tensor_rotation_flags(
                                   0u, {RotationKind::FWHT_2048, 0u, false})
                             : 0u;
    const uint8_t fl_d = mo.set_rot_flags
                             ? pack_tensor_rotation_flags(
                                   0u, {RotationKind::FWHT_256, 0u, true})
                             : 0u;
    const uint8_t fl_e = mo.set_rot_flags
                             ? pack_tensor_rotation_flags(
                                   0u, {RotationKind::FWHT_4096, 0u, true})
                             : 0u;

    const uint8_t fl_poison =
        pack_tensor_rotation_flags(0u, {RotationKind::FWHT_2048, 0u, false});
    const uint8_t fl_wrong_kind =
        pack_tensor_rotation_flags(0u, {RotationKind::FWHT_256, 0u, true});

    add_w8("token_embd.weight", cfg.vocab_size, H, 0, 0);
    add_w8("output.weight", cfg.vocab_size, H, 0, 0);
    add_f32("output_hc_norm.weight", FLAT, 0, 0);
    add_w8("output_hc_down.weight", LR, FLAT, 0, 0, mo.poison_exempt_hc_head ? fl_poison : 0u);
    add_w8("output_hc_up.weight", FLAT, LR, 0, 0);

    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      const bool is_qsa = (l == 3u);
      const uint8_t c3_attn_fl =
          (mo.poison_c3_without_c1 && l == 0u) ? fl_poison : fl_c;
      const uint8_t c3_ffn_fl =
          (mo.poison_c3_without_c2 && l == 0u) ? fl_poison : fl_c;
      add_f32(p + "hc_attn_norm.weight", FLAT, static_cast<uint16_t>(l), 1);
      add_w8(p + "hc_attn_down_inject.weight", LR + cfg.hc_count, FLAT, static_cast<uint16_t>(l), 1,
             c3_attn_fl);
      add_w8(p + "hc_attn_up.weight", FLAT, LR, static_cast<uint16_t>(l), 1, fl_d);
      add_f32(p + "hc_ffn_norm.weight", FLAT, static_cast<uint16_t>(l), 1);
      add_w8(p + "hc_ffn_down_inject.weight", LR + cfg.hc_count, FLAT, static_cast<uint16_t>(l), 1,
             c3_ffn_fl);
      add_w8(p + "hc_ffn_up.weight", FLAT, LR, static_cast<uint16_t>(l), 1, fl_d);

      if (l == cfg.ple_layer_id) {
        add_w8(p + "ple_key.weight", FLAT, H, static_cast<uint16_t>(l), 1);
        add_w8(p + "ple_value.weight", H, H, static_cast<uint16_t>(l), 1);
        add_f32(p + "ple_norm_key.weight", FLAT, static_cast<uint16_t>(l), 1);
        add_f32(p + "ple_norm_query.weight", FLAT, static_cast<uint16_t>(l), 1);
        add_f32(p + "ple_norm_conv.weight", FLAT, static_cast<uint16_t>(l), 1);
        add_f32(p + "ple_conv1d.weight", FLAT * 4ULL, static_cast<uint16_t>(l), 1);
      }

      if (is_qsa) {
        add_w8(p + "attn_q.weight", 2ULL * QDIM, H, static_cast<uint16_t>(l), 1, fl_c);
        add_w8(p + "attn_k.weight", KVDIM, H, static_cast<uint16_t>(l), 1, fl_c);
        add_w8(p + "attn_v.weight", KVDIM, H, static_cast<uint16_t>(l), 1, fl_c);
        add_w8(p + "attn_output.weight", H, QDIM, static_cast<uint16_t>(l), 1, fl_e);
        add_f32(p + "attn_q_norm.weight", cfg.qsa_head_dim, static_cast<uint16_t>(l), 1);
        add_f32(p + "attn_k_norm.weight", cfg.qsa_head_dim, static_cast<uint16_t>(l), 1);
        add_w8(p + "indexer.q_proj.weight", 4ULL * 32ULL, H, static_cast<uint16_t>(l), 1, fl_c);
        add_w8(p + "indexer.k_proj.weight", 32ULL, H, static_cast<uint16_t>(l), 1, fl_c);
        add_f32(p + "indexer.q_norm.weight", 32ULL, static_cast<uint16_t>(l), 1);
        add_f32(p + "indexer.k_norm.weight", 32ULL, static_cast<uint16_t>(l), 1);
      } else {
        add_w8(p + "attn_qkv_gate.weight", CCH + VDIM, H, static_cast<uint16_t>(l), 1, fl_c);
        const uint8_t ba_fl = (mo.poison_trap4_missing_ba_rot && l == 0u) ? 0u : fl_c;
        add_w8(p + "ssm_beta_alpha.weight", 2ULL * cfg.deltanet_num_v_heads, H,
               static_cast<uint16_t>(l), 1, ba_fl);
        add_f32(p + "ssm_dt.bias", cfg.deltanet_num_v_heads, static_cast<uint16_t>(l), 1);
        add_f32(p + "ssm_a", cfg.deltanet_num_v_heads, static_cast<uint16_t>(l), 1);
        add_f32(p + "ssm_conv1d.weight", CCH * 4ULL, static_cast<uint16_t>(l), 1);
        const uint64_t extra_b = (mo.poison_unaligned_ssm_norm_bytes && l == 0u) ? 2ULL : 0ULL;
        add_f32(p + "ssm_norm.weight", mo.untie_ssm ? VDIM : cfg.deltanet_head_v_dim,
                static_cast<uint16_t>(l), 1, extra_b);
        const uint8_t out_fl =
            (mo.poison_wrong_kind_on_ssm_out && l == 0u) ? fl_wrong_kind : fl_a;
        add_w8(p + "ssm_out.weight", H, VDIM, static_cast<uint16_t>(l), 1, out_fl);
      }

      add_w8(p + "ffn_gate_inp.weight", cfg.num_experts, H, static_cast<uint16_t>(l), 1, fl_c);
      add_w8_exp(p + "ffn_gate_exps.weight", cfg.num_experts, cfg.moe_intermediate_size, H,
                 static_cast<uint16_t>(l), 2, fl_c);
      add_w8_exp(p + "ffn_up_exps.weight", cfg.num_experts, cfg.moe_intermediate_size, H,
                 static_cast<uint16_t>(l), 2, fl_c);
      add_w8_exp(p + "ffn_down_exps.weight", cfg.num_experts, H, cfg.moe_intermediate_size,
                 static_cast<uint16_t>(l), 2, fl_b);
      add_f32(p + "ffn_gate_inp_shexp.weight", H, static_cast<uint16_t>(l), 1);
      add_w8(p + "ffn_gate_shexp.weight", cfg.shared_expert_intermediate_size, H,
             static_cast<uint16_t>(l), 1, fl_c);
      add_w8(p + "ffn_up_shexp.weight", cfg.shared_expert_intermediate_size, H,
             static_cast<uint16_t>(l), 1, fl_c);
      add_w8(p + "ffn_down_shexp.weight", H, cfg.shared_expert_intermediate_size,
             static_cast<uint16_t>(l), 1, fl_b);
    }

    // MTP blk.4 (must stay untouched / unrotated!)
    {
      const std::string mp = "blk.4.";
      add_f32(mp + "nextn.enorm.weight", H, 4, 3);
      add_f32(mp + "nextn.hnorm.weight", FLAT, 4, 3);
      add_w8(mp + "nextn.eh_proj.weight", H, 2ULL * H, 4, 3);
      add_f32(mp + "hc_attn_norm.weight", FLAT, 4, 3);
      add_w8(mp + "hc_attn_down_inject.weight", LR + cfg.hc_count, FLAT, 4, 3);
      add_w8(mp + "hc_attn_up.weight", FLAT, LR, 4, 3);
      add_f32(mp + "hc_ffn_norm.weight", FLAT, 4, 3);
      add_w8(mp + "hc_ffn_down_inject.weight", LR + cfg.hc_count, FLAT, 4, 3);
      add_w8(mp + "hc_ffn_up.weight", FLAT, LR, 4, 3);
      add_w8(mp + "attn_q.weight", 2ULL * QDIM, H, 4, 3, mo.poison_exempt_mtp ? fl_poison : 0u);
      add_w8(mp + "attn_k.weight", KVDIM, H, 4, 3);
      add_w8(mp + "attn_v.weight", KVDIM, H, 4, 3);
      add_w8(mp + "attn_output.weight", H, QDIM, 4, 3);
      add_f32(mp + "attn_q_norm.weight", cfg.qsa_head_dim, 4, 3);
      add_f32(mp + "attn_k_norm.weight", cfg.qsa_head_dim, 4, 3);
      add_w8(mp + "indexer.q_proj.weight", 4ULL * 32ULL, H, 4, 3);
      add_w8(mp + "indexer.k_proj.weight", 32ULL, H, 4, 3);
      add_f32(mp + "indexer.q_norm.weight", 32ULL, 4, 3);
      add_f32(mp + "indexer.k_norm.weight", 32ULL, 4, 3);
      add_w8(mp + "ffn_gate_inp.weight", cfg.num_experts, H, 4, 3);
      add_w8_exp(mp + "ffn_gate_exps.weight", cfg.num_experts, cfg.moe_intermediate_size, H, 4, 3);
      add_w8_exp(mp + "ffn_up_exps.weight", cfg.num_experts, cfg.moe_intermediate_size, H, 4, 3);
      add_w8_exp(mp + "ffn_down_exps.weight", cfg.num_experts, H, cfg.moe_intermediate_size, 4, 3);
      add_f32(mp + "ffn_gate_inp_shexp.weight", H, 4, 3);
      add_w8(mp + "ffn_gate_shexp.weight", cfg.shared_expert_intermediate_size, H, 4, 3);
      add_w8(mp + "ffn_up_shexp.weight", cfg.shared_expert_intermediate_size, H, 4, 3);
      add_w8(mp + "ffn_down_shexp.weight", H, cfg.shared_expert_intermediate_size, 4, 3);
      add_f32(mp + "nextn.hc_head_norm.weight", FLAT, 4, 3);
      add_w8(mp + "nextn.hc_head_down.weight", LR, FLAT, 4, 3);
      add_w8(mp + "nextn.hc_head_up.weight", FLAT, LR, 4, 3);
    }

    ASSERT_TRUE(writer.begin_arenas().ok());
    std::vector<uint8_t> zeros;
    for (const auto& rec : recs) {
      zeros.assign(static_cast<size_t>(rec.bytes), 0u);
      ASSERT_TRUE(writer.write_tensor(rec.idx, zeros.data(), zeros.size()).ok());
    }
    ASSERT_TRUE(writer.finalize().ok());
  };

  // Case 1: Tied ssm_norm + unrotated legacy container -> ssm_norm_untied==false, all rotations NONE
  {
    const fs::path p = tmp_dir / "tied_unrot.arcjet";
    build_mini_pack(p, MiniPackOpts{});
    HostMockArenaBackend backend;
    models::qwen4::Qwen4Weights w;
    ASSERT_TRUE(w.load(p.string(), &backend, /*load_mtp=*/true).ok());
    ASSERT_TRUE(!w.has_any_untied_ssm_norm());
    ASSERT_TRUE(!w.has_any_tensor_rotation());
    ASSERT_TRUE(!w.layers()[0].deltanet.ssm_norm_untied);
    ASSERT_EQ(static_cast<uint8_t>(w.layers()[0].deltanet.w_out.rotation.kind),
              static_cast<uint8_t>(RotationKind::NONE));
  }

  // Case 2: Untied [4*32] ssm_norm + per-tensor rotations -> exact detection & deterministic seeds!
  {
    const fs::path p = tmp_dir / "untied_rot.arcjet";
    MiniPackOpts mo{};
    mo.untie_ssm = true;
    mo.set_rot_flags = true;
    build_mini_pack(p, mo);
    HostMockArenaBackend backend;
    models::qwen4::Qwen4Weights w;
    ASSERT_TRUE(w.load(p.string(), &backend, /*load_mtp=*/true).ok());
    ASSERT_TRUE(w.has_any_untied_ssm_norm());
    ASSERT_TRUE(w.has_any_tensor_rotation());
    ASSERT_TRUE(w.layers()[0].deltanet.ssm_norm_untied);
    ASSERT_EQ(static_cast<uint8_t>(w.layers()[0].deltanet.w_out.rotation.kind),
              static_cast<uint8_t>(RotationKind::FWHT_4096));
    ASSERT_TRUE(!w.layers()[0].deltanet.w_out.rotation.signs_online);
    ASSERT_EQ(w.layers()[0].deltanet.w_out.rotation.seed_id,
              rotation_derive_seed(rotation_site_tag::kSiteA, 0u));
    ASSERT_EQ(static_cast<uint8_t>(w.layers()[0].hc_attn.w_up.rotation.kind),
              static_cast<uint8_t>(RotationKind::FWHT_256));
    ASSERT_TRUE(w.layers()[0].hc_attn.w_up.rotation.signs_online);
    ASSERT_EQ(w.layers()[0].hc_attn.w_up.rotation.seed_id,
              rotation_derive_seed(rotation_site_tag::kSiteDAttn, 0u));
    ASSERT_EQ(static_cast<uint8_t>(w.layers()[3].qsa.wo.rotation.kind),
              static_cast<uint8_t>(RotationKind::FWHT_4096));
    ASSERT_TRUE(w.layers()[3].qsa.wo.rotation.signs_online);
    ASSERT_EQ(w.layers()[3].qsa.wo.rotation.seed_id,
              rotation_derive_seed(rotation_site_tag::kSiteE, 3u));
    // Exempt tensors remain strictly NONE:
    ASSERT_TRUE(!w.hc_head().w_down.rotation.enabled());
    ASSERT_TRUE(!w.ple().w_key.rotation.enabled());
    ASSERT_TRUE(!w.mtp().qsa.wq.rotation.enabled());
  }

  // Case 3: Corrupt/illegal rotation metadata & coupled-site violations MUST fail closed at load!
  {
    auto expect_load_fail = [&](const char* fname, const MiniPackOpts& mo) {
      const fs::path p = tmp_dir / fname;
      build_mini_pack(p, mo);
      HostMockArenaBackend backend;
      models::qwen4::Qwen4Weights w;
      ASSERT_TRUE(!w.load(p.string(), &backend, /*load_mtp=*/true).ok());
    };

    MiniPackOpts m_head{};
    m_head.poison_exempt_hc_head = true;
    expect_load_fail("bad_hc_head.arcjet", m_head);

    MiniPackOpts m_mtp{};
    m_mtp.poison_exempt_mtp = true;
    expect_load_fail("bad_mtp.arcjet", m_mtp);

    MiniPackOpts m_c3_c1{};
    m_c3_c1.poison_c3_without_c1 = true;
    expect_load_fail("bad_c3_no_c1.arcjet", m_c3_c1);

    MiniPackOpts m_c3_c2{};
    m_c3_c2.poison_c3_without_c2 = true;
    expect_load_fail("bad_c3_no_c2.arcjet", m_c3_c2);

    MiniPackOpts m_a_tied{};
    m_a_tied.untie_ssm = false;
    m_a_tied.set_rot_flags = true;
    m_a_tied.set_site_a_flag = true;
    expect_load_fail("bad_site_a_tied.arcjet", m_a_tied);

    MiniPackOpts m_wrong_kind{};
    m_wrong_kind.untie_ssm = true;
    m_wrong_kind.set_rot_flags = true;
    m_wrong_kind.poison_wrong_kind_on_ssm_out = true;
    expect_load_fail("bad_wrong_kind.arcjet", m_wrong_kind);

    MiniPackOpts m_trap4{};
    m_trap4.untie_ssm = true;
    m_trap4.set_rot_flags = true;
    m_trap4.poison_trap4_missing_ba_rot = true;
    expect_load_fail("bad_trap4_ba.arcjet", m_trap4);

    MiniPackOpts m_unaligned{};
    m_unaligned.poison_unaligned_ssm_norm_bytes = true;
    expect_load_fail("bad_unaligned_ssm_norm.arcjet", m_unaligned);
  }

  // Case 4: In-place hot-swap unrotated -> rotated -> unrotated preserves arena reuse AND
  //         FastDecodeAndMtpPolicy inhibits on rotated/untied then cleanly restores on swap-back!
  {
    const fs::path p_unrot = tmp_dir / "swap_unrot.arcjet";
    const fs::path p_rot = tmp_dir / "swap_rot_no_site_a.arcjet";
    build_mini_pack(p_unrot, MiniPackOpts{});
    MiniPackOpts mo_rot{};
    mo_rot.untie_ssm = false;
    mo_rot.set_rot_flags = true;
    mo_rot.set_site_a_flag = false;  // Identical tensor sizes -> eligible for in-place reload!
    build_mini_pack(p_rot, mo_rot);

    HostMockArenaBackend backend;
    models::qwen4::Qwen4Weights w;
    ASSERT_TRUE(w.load(p_unrot.string(), &backend, /*load_mtp=*/true).ok());
    ASSERT_TRUE(!w.has_any_tensor_rotation());

    // Swap 1: unrotated -> rotated
    ASSERT_TRUE(w.can_reload_in_place(p_rot.string(), /*load_mtp=*/true).ok());
    auto rep1 = w.reload_in_place(p_rot.string(), /*load_mtp=*/true);
    ASSERT_TRUE(rep1.ok());
    ASSERT_TRUE(!rep1.value().tensor_views_identical);
    ASSERT_TRUE(w.has_any_tensor_rotation());

    // Swap 2: rotated -> back to unrotated
    ASSERT_TRUE(w.can_reload_in_place(p_unrot.string(), /*load_mtp=*/true).ok());
    auto rep2 = w.reload_in_place(p_unrot.string(), /*load_mtp=*/true);
    ASSERT_TRUE(rep2.ok());
    ASSERT_TRUE(!rep2.value().tensor_views_identical);
    ASSERT_TRUE(!w.has_any_tensor_rotation());

    // Pure policy check: unrotated -> rotated/untied inhibits, swap-back restores user preference!
    using namespace models::qwen4;
    const auto pol_unrot = evaluate_fast_decode_and_mtp_policy(
        /*requested=*/true, KvQuantMode::Q8G32, false, false, false);
    ASSERT_TRUE(!pol_unrot.inhibit && pol_unrot.effective_use_decode_graph);

    const auto pol_rot = evaluate_fast_decode_and_mtp_policy(
        /*requested=*/true, KvQuantMode::Q8G32, false, true, false);
    ASSERT_TRUE(pol_rot.inhibit && !pol_rot.effective_use_decode_graph);

    const auto pol_untied = evaluate_fast_decode_and_mtp_policy(
        /*requested=*/true, KvQuantMode::Q8G32, false, false, true);
    ASSERT_TRUE(pol_untied.inhibit && !pol_untied.effective_use_decode_graph);

    const auto pol_restored = evaluate_fast_decode_and_mtp_policy(
        /*requested=*/true, KvQuantMode::Q8G32, false, false, false);
    ASSERT_TRUE(!pol_restored.inhibit && pol_restored.effective_use_decode_graph);

    const auto pol_user_off = evaluate_fast_decode_and_mtp_policy(
        /*requested=*/false, KvQuantMode::Q8G32, false, false, false);
    ASSERT_TRUE(!pol_user_off.inhibit && !pol_user_off.effective_use_decode_graph);

    // Verify Qwen4Runner preserves user preference cleanly via set_use_decode_graph().
    Qwen4Runner runner;
    ASSERT_TRUE(runner.requested_use_decode_graph());
    runner.set_use_decode_graph(false);
    ASSERT_TRUE(!runner.requested_use_decode_graph());
    runner.set_use_decode_graph(true);
    ASSERT_TRUE(runner.requested_use_decode_graph());
    ASSERT_TRUE(!runner.graph_and_mtp_inhibited());
  }

  fs::remove_all(tmp_dir);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
