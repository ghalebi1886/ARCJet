#include "test_harness.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "arcjet/xe_dispatch.h"
#include "xe_gemm_i8.h"

namespace {

template <typename Fn>
void check_t39_flag(const char* name, bool default_val, Fn&& fn) {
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

ARCJET_TEST(xe_gemm_t39_env_flags_strict_boolean_parsing) {
  check_t39_flag("ARCJET_T39_MOE_PERSIST", false,
                 [] { return arcjet::xe::gemm::t39_moe_persist_enabled(); });
  check_t39_flag("ARCJET_T39_HC_FUSE_UP", true,
                 [] { return arcjet::xe::hc::t39_hc_fuse_up_enabled(); });
  check_t39_flag("ARCJET_PREFILL_W4A16", false,
                 [] { return arcjet::xe::gemm::prefill_w4a16_enabled(); });
  check_t39_flag("ARCJET_SMALL_M_SPLITK", true,
                 [] { return arcjet::xe::gemm::small_m_splitk_enabled(); });
  check_t39_flag("ARCJET_PREFILL_I8_GROUP", true,
                 [] { return arcjet::xe::gemm::prefill_i8_group_enabled(); });
  check_t39_flag("ARCJET_PREFILL_MOE_OPT", true,
                 [] { return arcjet::xe::gemm::prefill_moe_opt_enabled(); });
  check_t39_flag("ARCJET_PREFILL_MOE_SHARED_A", true,
                 [] { return arcjet::xe::gemm::prefill_moe_slm_a_enabled(); });
  check_t39_flag("ARCJET_PREFILL_DENSE_SHARED_A", true,
                 [] { return arcjet::xe::gemm::prefill_dense_slm_a_enabled(); });
  check_t39_flag("ARCJET_PREFILL_HC_XMX", true,
                 [] { return arcjet::xe::gemm::prefill_hc_xmx_enabled(); });

  ::unsetenv("ARCJET_MOE_XMX_MIN_AVG_ME");
  ASSERT_EQ(arcjet::xe::gemm::moe_xmx_min_avg_m_e(), 24u);
  ::setenv("ARCJET_MOE_XMX_MIN_AVG_ME", "28", 1);
  ASSERT_EQ(arcjet::xe::gemm::moe_xmx_min_avg_m_e(), 28u);
  ::setenv("ARCJET_MOE_XMX_MIN_AVG_ME", "0", 1);
  ASSERT_EQ(arcjet::xe::gemm::moe_xmx_min_avg_m_e(), 24u);
  ::setenv("ARCJET_MOE_XMX_MIN_AVG_ME", "bogus", 1);
  ASSERT_EQ(arcjet::xe::gemm::moe_xmx_min_avg_m_e(), 24u);
  ::unsetenv("ARCJET_MOE_XMX_MIN_AVG_ME");
}

// The prompt-reading kernels, per caller and row count. Every caller except the runner's prompt path hands
// over a context of its own (`prompt_read` off): copy-block checks and tree verify (mtp_runner), batched
// drafting and batched verify (runner_slots). The scan below keeps it that way.
ARCJET_TEST(xe_gemm_slm_a_kernels_only_for_prompt_chunks) {
  using namespace arcjet::xe::gemm;
  using arcjet::ArcjetDType;
  using arcjet::xe::QuantMatrixView;
  for (const char* n : {"ARCJET_PREFILL_MOE_SHARED_A", "ARCJET_PREFILL_DENSE_SHARED_A", "ARCJET_MOE_XMX_MIN_AVG_ME"}) ::unsetenv(n);
  static uint8_t dummy = 0u;
  const auto view = [](ArcjetDType t, uint32_t rows, uint32_t cols) {
    QuantMatrixView v{&dummy, t, rows, cols, 32u, false, 65536u};
    v.scale_word_zp = (t == ArcjetDType::W4_XE);
    return v;
  };
  const auto gu = view(ArcjetDType::W4_XE, 512u, 2048u), dn = view(ArcjetDType::W4_XE, 2048u, 512u);
  ASSERT_TRUE(moe_prefill_slm_a_supported(gu, gu, dn, 32u, false));
  ASSERT_TRUE(!moe_prefill_slm_a_supported(gu, gu, dn, 0u, false));   // one scale per row
  ASSERT_TRUE(!moe_prefill_slm_a_supported(gu, gu, dn, 32u, true));   // rotated down projection
  for (int which = 0; which < 6; ++which) {
    auto g = gu, u = gu, d = dn;
    if (which == 0) g.scale_word_zp = false;
    if (which == 1) u.dtype = ArcjetDType::W6_XE;
    if (which == 2) d.group_size = 128u;
    if (which == 3) g.rows = 256u;
    if (which == 4) u.cols = 1024u;
    if (which == 5) d.rows = 1024u;
    ASSERT_TRUE(!moe_prefill_slm_a_supported(g, u, d, 32u, false));
  }

  const auto route = [&](bool prompt_read, uint32_t T, bool opt = true, bool on = true, bool ok = true) {
    return moe_prefill_select_i8_route(gu, dn, T, 8u, 32u, false, opt, moe_xmx_min_avg_m_e(), 256u,
                                       {prompt_read, on, ok, moe_xmx_min_avg_explicit()});
  };
  const bool other = arcjet::xe::XeExecContext{}.prompt_read;
  // Drafting from 2 rows, checks of 8 to 25 rows, last prompt chunks of any length.
  for (uint32_t T : {1u, 2u, 8u, 9u, 15u, 16u, 25u, 31u, 32u, 33u, 512u, 896u}) {
    ASSERT_TRUE(!route(other, T).slm_a);
    ASSERT_EQ(std::string(route(other, T).gu_kernel),
              T >= 768u ? "moe_gu_w4_zp_i8_fused_m32" : "moe_gu_w4_zp_i8_fused_m16");
    const auto r = route(true, T);
    ASSERT_TRUE(r.slm_a && r.use_grp_mid && !r.gu_use_sym_kernel);
    ASSERT_EQ(r.tile_m, 32u);
    ASSERT_EQ(std::string(r.gu_kernel), "moe_gu_w4_swzp_i8_slm_a");
    ASSERT_EQ(std::string(r.dn_kernel), "moe_dn_w4_swzp_i8_slm_a");
    // ARCJET_PREFILL_MOE_OPT=0 wins over everything.
    ASSERT_TRUE(!route(true, T, false).slm_a);
    ASSERT_EQ(std::string(route(true, T, false).gu_kernel), "moe_gu_w4_zp_i8_fused_m32");
    ASSERT_TRUE(!route(true, T, true, false).slm_a);
    ASSERT_TRUE(!route(true, T, true, true, false).slm_a);
  }
  // A hand-set ARCJET_MOE_XMX_MIN_AVG_ME wins too (T = 512 has 16 rows per expert, 896 has 28).
  ::setenv("ARCJET_MOE_XMX_MIN_AVG_ME", "24", 1);
  ASSERT_TRUE(!route(true, 512u).slm_a);
  ASSERT_EQ(route(true, 512u).tile_m, 16u);
  ASSERT_TRUE(route(true, 896u).slm_a);
  ::setenv("ARCJET_MOE_XMX_MIN_AVG_ME", "bogus", 1);  // ignored, like its value
  ASSERT_TRUE(route(true, 512u).slm_a);
  ::unsetenv("ARCJET_MOE_XMX_MIN_AVG_ME");

  const auto w6 = view(ArcjetDType::W6_XE, 2048u, 2048u);
  for (uint32_t T : {1u, 9u, 15u, 16u, 25u, 31u, 32u, 33u, 512u, 896u}) {
    ASSERT_TRUE(!gemm_w6_slm_a_selected(other, w6, 32u, T, 2048u, 0.0f));
    ASSERT_EQ(gemm_w6_slm_a_selected(true, w6, 32u, T, 2048u, 0.0f), T >= 32u);
  }
  ASSERT_TRUE(!gemm_w6_slm_a_selected(true, view(ArcjetDType::W5_XE, 2048u, 2048u), 32u, 512u, 2048u, 0.0f));
  ASSERT_TRUE(!gemm_w6_slm_a_selected(true, view(ArcjetDType::W6_XE, 2040u, 2048u), 32u, 512u, 2048u, 0.0f));
  ASSERT_TRUE(!gemm_w6_slm_a_selected(true, w6, 64u, 512u, 2048u, 0.0f));
  ASSERT_TRUE(!gemm_w6_slm_a_selected(true, w6, 32u, 512u, 2048u, 1.0f));
  ASSERT_TRUE(!gemm_w6_slm_a_selected(true, w6, 32u, 512u, 2080u, 0.0f));
  ASSERT_TRUE(!gemm_w6_slm_a_selected(true, w6, 32u, 512u, 8192u, 0.0f));
  ::setenv("ARCJET_PREFILL_DENSE_SHARED_A", "0", 1);
  ASSERT_TRUE(!gemm_w6_slm_a_selected(true, w6, 32u, 512u, 2048u, 0.0f));
  ::unsetenv("ARCJET_PREFILL_DENSE_SHARED_A");
  ::unsetenv("ARCJET_PREFILL_PREP_A_128");
  ASSERT_TRUE(prefill_prep_a_128_enabled());
  ::setenv("ARCJET_PREFILL_PREP_A_128", "0", 1);
  ASSERT_TRUE(!prefill_prep_a_128_enabled());
  ::setenv("ARCJET_PREFILL_PREP_A_128", "bogus", 1);
  ASSERT_TRUE(prefill_prep_a_128_enabled());
  ::unsetenv("ARCJET_PREFILL_PREP_A_128");

  const auto hc = [](bool prompt, uint32_t T, uint32_t K, uint32_t N, uint32_t LR, uint32_t D) {
    return hc_prefill_xmx_selected(prompt, T, ArcjetDType::W8_XE, 32u, 32u, K, N, LR, D, 4u);
  };
  ::unsetenv("ARCJET_PREFILL_HC_XMX");
  for (uint32_t T : {1u, 9u, 25u, 31u, 32u, 33u, 896u}) {
    ASSERT_TRUE(!hc(other, T, 8192u, 260u, 256u, 2048u));
    ASSERT_EQ(hc(true, T, 8192u, 260u, 256u, 2048u), T >= 32u);
  }
  ASSERT_TRUE(!hc(true, 512u, 8192u + 256u, 260u, 256u, 2048u));
  ASSERT_TRUE(!hc(true, 512u, 8192u, 240u, 256u, 2048u));
  ASSERT_TRUE(!hc(true, 512u, 8192u, 260u, 128u, 2048u));
  ASSERT_TRUE(!hc(true, 512u, 8192u, 260u, 256u, 2304u));
  ASSERT_TRUE(!hc_prefill_xmx_selected(true, 512u, ArcjetDType::W4_XE, 32u, 32u, 8192u, 260u, 256u, 2048u, 4u));
  ASSERT_TRUE(!hc_prefill_xmx_selected(true, 512u, ArcjetDType::W6_XE, 32u, 32u, 8192u, 260u, 256u, 2048u, 4u));
  ASSERT_TRUE(hc_prefill_xmx_selected(true, 512u, ArcjetDType::Q8_0_XE, 32u, 32u, 8192u, 260u, 256u, 2048u, 4u));
  ::setenv("ARCJET_PREFILL_HC_XMX", "0", 1);
  ASSERT_TRUE(!hc(true, 512u, 8192u, 260u, 256u, 2048u));
  ::unsetenv("ARCJET_PREFILL_HC_XMX");

  // Only runner.cpp may switch the flag on.
  uint32_t scanned = 0u;
  for (const auto& e : std::filesystem::recursive_directory_iterator(ARCJET_SOURCE_DIR "/src")) {
    const std::string f = e.path().filename().string();
    if (!f.ends_with(".cpp") && !f.ends_with(".h")) continue;
    std::ifstream in(e.path());
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    ASSERT_EQ(text.find("prompt_read = prompt_info.is_prompt") != std::string::npos, f == "runner.cpp");
    ASSERT_TRUE(text.find("prompt_read = true") == std::string::npos);
    ++scanned;
  }
  ASSERT_TRUE(scanned > 20u);
}

ARCJET_TEST(xe_gemm_invalid_args_rejected) {
  arcjet::xe::XeExecContext exec{};
  arcjet::xe::QuantMatrixView view{};

  auto r_init = arcjet::xe::gemm::init(exec);
  ASSERT_TRUE(!r_init.ok());

  auto r_mm = arcjet::xe::gemm::matmul_f32(exec, view, nullptr, nullptr, 0);
  ASSERT_TRUE(!r_mm.ok());

  auto r_moe = arcjet::xe::gemm::moe_swiglu_prefill(exec, view, view, view, nullptr, nullptr, 0, 8,
                                                    nullptr, nullptr, nullptr, nullptr, nullptr);
  ASSERT_TRUE(!r_moe.ok());

  auto r_moe_4k = arcjet::xe::gemm::moe_swiglu_prefill(
      exec, view, view, view, nullptr, nullptr, 4096u, 8u, nullptr, nullptr, nullptr, nullptr,
      nullptr);
  ASSERT_TRUE(!r_moe_4k.ok());

  arcjet::xe::hc::HcPrefillArgs hc_args{};
  auto r_hc = arcjet::xe::hc::prefill_mix(exec, hc_args);
  ASSERT_TRUE(!r_hc.ok());

  auto r_prep = arcjet::xe::gemm::prep_a_f16(exec, nullptr, nullptr, 16u, 256u, 256u);
  ASSERT_TRUE(!r_prep.ok());

  auto r_mm16 = arcjet::xe::gemm::matmul_f16_in(exec, view, nullptr, nullptr, 16u, 256u);
  ASSERT_TRUE(!r_mm16.ok());

  auto r_pi8 = arcjet::xe::gemm::prep_a_i8_row(exec, nullptr, nullptr, nullptr, 16u, 256u, 256u);
  ASSERT_TRUE(!r_pi8.ok());

  auto r_pi8g = arcjet::xe::gemm::prep_a_i8_group(exec, nullptr, nullptr, nullptr, nullptr, 16u, 256u, 256u, 32u);
  ASSERT_TRUE(!r_pi8g.ok());

  auto r_mmi8 = arcjet::xe::gemm::matmul_i8_in(exec, view, nullptr, nullptr, nullptr, 16u, 256u);
  ASSERT_TRUE(!r_mmi8.ok());

  auto r_sh = arcjet::xe::gemm::matmul_shared_a_i8_f32(exec, nullptr, nullptr, nullptr, 0u, 16u);
  ASSERT_TRUE(!r_sh.ok());

  auto r_moei8 = arcjet::xe::gemm::moe_swiglu_prefill_i8_in(exec, view, view, view, nullptr, nullptr, 16u, 8u,
                                                            nullptr, nullptr, nullptr, 0u, nullptr);
  ASSERT_TRUE(!r_moei8.ok());
}

ARCJET_TEST(xe_gemm_shared_a_i8_fwht_and_num_experts_contract) {
  uint8_t dummy[64]{};
  arcjet::xe::QuantMatrixView w4{};
  w4.data = dummy;
  w4.dtype = arcjet::ArcjetDType::W4_XE;
  w4.rows = 512u;
  w4.cols = 2048u;
  w4.group_size = 128u;

  arcjet::xe::QuantMatrixView w8 = w4;
  w8.dtype = arcjet::ArcjetDType::W8_XE;

  const arcjet::xe::QuantMatrixView mixed[2] = {w4, w8};
  const arcjet::xe::QuantMatrixView all_w4[2] = {w4, w4};

  // Unrotated shared-bus supports mixed W4_XE + W8_XE; FWHT-32 only rotates W4_XE!
  ASSERT_TRUE(arcjet::xe::gemm::matmul_shared_a_i8_supported(mixed, 2u, /*use_fwht32=*/false, 0u));
  ASSERT_TRUE(!arcjet::xe::gemm::matmul_shared_a_i8_supported(mixed, 2u, /*use_fwht32=*/true, 0u));
  ASSERT_TRUE(!arcjet::xe::gemm::matmul_shared_a_i8_supported(mixed, 2u, /*use_fwht32=*/true, 128u));
  ASSERT_TRUE(arcjet::xe::gemm::matmul_shared_a_i8_supported(all_w4, 2u, /*use_fwht32=*/true, 0u));
  ASSERT_TRUE(arcjet::xe::gemm::matmul_shared_a_i8_supported(all_w4, 2u, /*use_fwht32=*/true, 128u));

  // Optional num_experts parameter in moe_prefill_select_plan (default 256u)
  arcjet::xe::QuantMatrixView w_gu = w4;
  w_gu.rows = 512u;
  w_gu.cols = 2048u;
  arcjet::xe::QuantMatrixView w_dn = w4;
  w_dn.rows = 2048u;
  w_dn.cols = 512u;
  auto p_256 = arcjet::xe::gemm::moe_prefill_select_plan(w_gu, w_dn, 512u, 8u, false, true, 24u, 256u);
  ASSERT_EQ(p_256.avg_m_e, 16u);
  ASSERT_TRUE(!p_256.use_i8_m32);
  auto p_128 = arcjet::xe::gemm::moe_prefill_select_plan(w_gu, w_dn, 512u, 8u, false, true, 24u, 128u);
  ASSERT_EQ(p_128.avg_m_e, 32u);
  ASSERT_TRUE(p_128.use_i8_m32);
  ASSERT_EQ(p_128.tile_m, 32u);

  // 128-GRF prep_a prompt gating: prompt_read only, M >= 32, K == K_pad <= 4096, K % 32 == 0.
  ASSERT_TRUE(arcjet::xe::gemm::prep_a_128_selected(true, 32u, 2048u, 2048u));
  ASSERT_TRUE(arcjet::xe::gemm::prep_a_128_selected(true, 2048u, 4096u, 4096u));
  ASSERT_TRUE(!arcjet::xe::gemm::prep_a_128_selected(false, 2048u, 2048u, 2048u));
  ASSERT_TRUE(!arcjet::xe::gemm::prep_a_128_selected(true, 16u, 2048u, 2048u));
  ASSERT_TRUE(!arcjet::xe::gemm::prep_a_128_selected(true, 64u, 2040u, 2048u));
  ASSERT_TRUE(!arcjet::xe::gemm::prep_a_128_selected(true, 64u, 8192u, 8192u));
  ASSERT_TRUE(!arcjet::xe::gemm::prep_a_128_selected(true, 64u, 0u, 0u));
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
