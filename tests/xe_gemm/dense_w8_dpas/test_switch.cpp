// S3 (v2.0): ARCJET_DENSE_W8_DPAS and ARCJET_DENSE_W8_DPAS_MIN_M are read once per process
// and fixed for the lifetime of the process so cached PreRecordedCmdList graphs never mix kernels.
// Usage: test_dense_w8_dpas_switch <switch_val|unset|empty> <expected_on 0|1>
//                                  [<min_m_val|unset|empty> <expected_min_m>]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "xe_dense_w8_dpas.h"

namespace {
bool contains(const std::string& s, const char* needle) {
  return s.find(needle) != std::string::npos;
}

void apply_env(const char* name, const char* val) {
  if (std::strcmp(val, "unset") == 0) {
    ::unsetenv(name);
  } else if (std::strcmp(val, "empty") == 0) {
    ::setenv(name, "", 1);
  } else {
    ::setenv(name, val, 1);
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 && argc != 5) return 2;
  using namespace arcjet::xe::mtp;
  using arcjet::ArcjetDType;
  using arcjet::xe::QuantMatrixView;

  const char* kSwName = "ARCJET_DENSE_W8_DPAS";
  const char* kMinName = "ARCJET_DENSE_W8_DPAS_MIN_M";
  apply_env(kSwName, argv[1]);
  if (argc == 5) {
    apply_env(kMinName, argv[3]);
  } else {
    ::unsetenv(kMinName);
  }

  const bool want_on = (argv[2][0] == '1');
  const uint32_t want_min_m =
      (argc == 5) ? static_cast<uint32_t>(std::strtoul(argv[4], nullptr, 10))
                  : kDenseW8DpasDefaultMinM;

  // 1. Verify process-lifetime caching for ARCJET_DENSE_W8_DPAS.
  const bool first_on = dense_w8_dpas_enabled();
  ::setenv(kSwName, want_on ? "0" : "1", 1);
  const bool later_on = dense_w8_dpas_enabled();
  ::unsetenv(kSwName);
  const bool last_on = dense_w8_dpas_enabled();
  std::printf("%s='%s' -> %d, after flip %d, after unset %d (want %d)\n", kSwName, argv[1],
              first_on, later_on, last_on, want_on);

  // 2. Verify process-lifetime caching for ARCJET_DENSE_W8_DPAS_MIN_M.
  const uint32_t first_min = dense_w8_dpas_min_m();
  ::setenv(kMinName, (want_min_m == 2u) ? "8" : "2", 1);
  const uint32_t later_min = dense_w8_dpas_min_m();
  ::unsetenv(kMinName);
  const uint32_t last_min = dense_w8_dpas_min_m();
  std::printf("%s='%s' -> %u, after flip %u, after unset %u (want %u)\n", kMinName,
              (argc == 5) ? argv[3] : "unset", first_min, later_min, last_min, want_min_m);

  bool ok = (first_on == want_on && later_on == want_on && last_on == want_on &&
             first_min == want_min_m && later_min == want_min_m && last_min == want_min_m);
  auto check = [&](bool cond, const char* what) {
    if (!cond) {
      std::printf("FAIL %s\n", what);
      ok = false;
    }
  };

  alignas(64) uint8_t raw[64] = {};
  QuantMatrixView w{};
  w.data = raw;
  w.dtype = ArcjetDType::W8_XE;
  w.rows = 12288u;
  w.cols = 2048u;
  w.group_size = 32u;
  w.has_zero_point = false;

  // 3. M selection sweep: M = 0 and M = 1 are NEVER selected; M >= min_m selected iff enabled.
  for (uint32_t M = 0u; M <= 33u; ++M) {
    const bool expect = want_on && (M >= want_min_m);
    check(dense_w8_dpas_selected(w, M) == expect, "dense selection per M");
  }
  check(!dense_w8_dpas_selected(w, 0u), "M=0 never selected");
  check(!dense_w8_dpas_selected(w, 1u), "M=1 never selected (stays legacy SIMT)");

  // 4. Q8_0_XE and group_size == 0 default to g32; non-W8, g128, zero-point are rejected.
  QuantMatrixView w_q8 = w;
  w_q8.dtype = ArcjetDType::Q8_0_XE;
  w_q8.group_size = 0u;
  check(dense_w8_dpas_selected(w_q8, want_min_m) == want_on, "Q8_0_XE accepted");

  QuantMatrixView w_gs0 = w;
  w_gs0.group_size = 0u;
  check(dense_w8_dpas_selected(w_gs0, want_min_m) == want_on, "W8_XE group_size=0 accepted as g32");

  QuantMatrixView w_g128 = w;
  w_g128.group_size = 128u;
  check(!dense_w8_dpas_selected(w_g128, want_min_m), "W8_XE g128 rejected");

  QuantMatrixView w_zp = w;
  w_zp.has_zero_point = true;
  check(!dense_w8_dpas_selected(w_zp, want_min_m), "W8_XE with zero-point rejected");

  QuantMatrixView w_w4 = w;
  w_w4.dtype = ArcjetDType::W4_XE;
  check(!dense_w8_dpas_selected(w_w4, want_min_m), "W4_XE rejected");

  QuantMatrixView w_fp16 = w;
  w_fp16.dtype = ArcjetDType::FP16_XE;
  check(!dense_w8_dpas_selected(w_fp16, want_min_m), "FP16_XE rejected");

  QuantMatrixView w_fp32 = w;
  w_fp32.dtype = ArcjetDType::FP32;
  check(!dense_w8_dpas_selected(w_fp32, want_min_m), "FP32 rejected");

  QuantMatrixView w_null = w;
  w_null.data = nullptr;
  check(!dense_w8_dpas_selected(w_null, want_min_m), "null data rejected");

  // Unaligned pointer (<4B) must be rejected; non-zero expert_stride_bytes on dense views is OK.
  QuantMatrixView w_unaligned = w;
  w_unaligned.data = raw + 1;
  check(!dense_w8_dpas_selected(w_unaligned, want_min_m), "unaligned data rejected");

  QuantMatrixView w_stride = w;
  w_stride.expert_stride_bytes = 26419200u;
  check(dense_w8_dpas_selected(w_stride, want_min_m) == want_on,
        "non-zero expert_stride_bytes still accepted for dense views");

  // 5. HC down and HC up selection respect both switches and reject M=1 / wrong formats.
  QuantMatrixView w_hc_dn{};
  w_hc_dn.data = raw;
  w_hc_dn.dtype = ArcjetDType::W8_XE;
  w_hc_dn.rows = 260u;
  w_hc_dn.cols = 8192u;
  w_hc_dn.group_size = 32u;

  QuantMatrixView w_hc_dn_lr = w_hc_dn;
  w_hc_dn_lr.rows = 256u;

  QuantMatrixView w_inj{};
  w_inj.data = raw;
  w_inj.dtype = ArcjetDType::FP16_XE;
  w_inj.rows = 4u;
  w_inj.cols = 8192u;

  QuantMatrixView w_hc_up{};
  w_hc_up.data = raw;
  w_hc_up.dtype = ArcjetDType::W8_XE;
  w_hc_up.rows = 8192u;
  w_hc_up.cols = 256u;
  w_hc_up.group_size = 32u;

  check(!dense_w8_dpas_hc_down_selected(w_hc_dn, nullptr, 1u, 256u, 4u), "HC down M=1 off");
  check(dense_w8_dpas_hc_down_selected(w_hc_dn, nullptr, want_min_m, 256u, 4u) == want_on,
        "HC down fused at min_m");
  check(dense_w8_dpas_hc_down_selected(w_hc_dn_lr, &w_inj, want_min_m, 256u, 4u) == want_on,
        "HC down separate FP16 inject at min_m");
  check(!dense_w8_dpas_hc_up_selected(w_hc_up, 1u, 4u, 2048u), "HC up M=1 off");
  check(dense_w8_dpas_hc_up_selected(w_hc_up, want_min_m, 4u, 2048u) == want_on,
        "HC up at min_m");

  // 6. Load summary describes switch state and eligibility clearly.
  const std::string s = dense_w8_dpas_load_summary(w);
  if (want_on) {
    check(contains(s, "ON"), "on summary says ON");
    check(contains(s, "W8_XE"), "on summary names W8_XE");
    check(!contains(s, "OFF"), "on summary does not say OFF");
    const std::string bad_s = dense_w8_dpas_load_summary(w_g128);
    check(contains(bad_s, "OFF") && contains(bad_s, "g128"), "g128 summary explains OFF");
  } else {
    check(contains(s, "OFF"), "off summary says OFF");
    check(contains(s, "ARCJET_DENSE_W8_DPAS"), "off summary names switch");
    if (std::strcmp(argv[1], "yes-please") == 0) {
      check(contains(s, "unrecognized"), "invalid switch summary notes unrecognized");
    }
  }
  return ok ? 0 : 1;
}
