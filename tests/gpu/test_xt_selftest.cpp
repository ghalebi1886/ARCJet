#include "test_harness.h"

#include <level_zero/ze_api.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

namespace {

uint16_t rd_le16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

uint32_t rd_le32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t rd_le64(const uint8_t* p) noexcept {
  uint64_t v = 0ULL;
  for (int b = 7; b >= 0; --b) v = (v << 8) | static_cast<uint64_t>(p[b]);
  return v;
}

/// Extracts the `.ze_info` YAML metadata section from an `ocloc -device arl-h` ELF64 binary.
bool extract_elf64_ze_info(const std::string& bin_path, std::string& ze_info_out) {
  std::ifstream is(bin_path, std::ios::binary);
  if (!is) return false;
  std::vector<uint8_t> raw((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());
  const size_t n = raw.size();
  if (n < 64 || std::memcmp(raw.data(), "\x7f""ELF", 4) != 0) return false;

  const uint64_t e_shoff = rd_le64(raw.data() + 40);
  const uint16_t e_shentsize = rd_le16(raw.data() + 58);
  const uint16_t e_shnum = rd_le16(raw.data() + 60);
  const uint16_t e_shstrndx = rd_le16(raw.data() + 62);
  if (e_shoff == 0 || e_shnum == 0 || e_shentsize < 64 || e_shstrndx >= e_shnum) return false;
  if (e_shoff > n || static_cast<uint64_t>(e_shnum) * e_shentsize > n - e_shoff) return false;

  const uint64_t shstr_hdr = e_shoff + static_cast<uint64_t>(e_shstrndx) * e_shentsize;
  const uint64_t shstr_off = rd_le64(raw.data() + shstr_hdr + 24);
  const uint64_t shstr_sz = rd_le64(raw.data() + shstr_hdr + 32);
  if (shstr_off > n || shstr_sz > n - shstr_off) return false;

  for (uint16_t i = 0; i < e_shnum; ++i) {
    const uint64_t off = e_shoff + static_cast<uint64_t>(i) * e_shentsize;
    const uint32_t sh_name = rd_le32(raw.data() + off);
    if (sh_name >= shstr_sz) return false;
    const char* name_start = reinterpret_cast<const char*>(raw.data() + shstr_off + sh_name);
    const size_t max_len = static_cast<size_t>(shstr_sz - sh_name);
    const void* nul = std::memchr(name_start, '\0', max_len);
    if (nul == nullptr) return false;
    const std::string sec_name(name_start, static_cast<const char*>(nul) - name_start);
    if (sec_name == ".ze_info") {
      const uint64_t s_off = rd_le64(raw.data() + off + 24);
      const uint64_t s_sz = rd_le64(raw.data() + off + 32);
      if (s_off > n || s_sz > n - s_off) return false;
      ze_info_out.assign(reinterpret_cast<const char*>(raw.data() + s_off),
                         static_cast<size_t>(s_sz));
      return true;
    }
  }
  return false;
}

/// Returns the maximum integer value found for `<key>: <digits>` across `txt`.
uint64_t max_yaml_uint_field(const std::string& txt, const char* key) {
  const std::string needle = std::string(key) + ":";
  uint64_t max_v = 0ULL;
  size_t pos = 0;
  while ((pos = txt.find(needle, pos)) != std::string::npos) {
    if (pos > 0 && (std::isalnum(static_cast<unsigned char>(txt[pos - 1])) || txt[pos - 1] == '_')) {
      pos += needle.size();
      continue;
    }
    pos += needle.size();
    while (pos < txt.size() && (txt[pos] == ' ' || txt[pos] == '\t')) ++pos;
    uint64_t v = 0ULL;
    while (pos < txt.size() && std::isdigit(static_cast<unsigned char>(txt[pos]))) {
      v = v * 10ULL + static_cast<uint64_t>(txt[pos] - '0');
      ++pos;
    }
    if (v > max_v) max_v = v;
  }
  return max_v;
}

}  // namespace

ARCJET_TEST(xt_selftest_zero_spills_and_65536_work_items_dpas_parity) {
  const std::string bin_path = ARCJET_XT_SELFTEST_BIN;

  // 1. Audit AOT-compiled ELF64 `.ze_info` for literal 0 GRF spills and 0 private memory.
  std::string ze_info;
  ASSERT_TRUE(extract_elf64_ze_info(bin_path, ze_info));
  const std::string kernels_part = ze_info.substr(0, ze_info.find("kernels_misc_info:"));
  ASSERT_TRUE(kernels_part.find("xt_selftest") != std::string::npos);
  ASSERT_EQ(max_yaml_uint_field(kernels_part, "spill_size"), 0ULL);
  ASSERT_EQ(max_yaml_uint_field(kernels_part, "spill_mem_size"), 0ULL);
  ASSERT_EQ(max_yaml_uint_field(kernels_part, "private_size"), 0ULL);
  ASSERT_EQ(max_yaml_uint_field(kernels_part, "private_mem_size"), 0ULL);

  // 2. Initialize Level Zero on live Arc Pro 140T (`8086:7d51`), load `xt_codec`, and run
  //    `xt_selftest` across 65,536 work-items (`8,192` SG=8 work-groups).
  arcjet::runtime::ZeContext ctx;
  ASSERT_TRUE(ctx.init().ok());

  ze_device_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  ASSERT_EQ(zeDeviceGetProperties(ctx.device(), &props), ZE_RESULT_SUCCESS);
  ASSERT_EQ(props.vendorId, 0x8086u);
#ifdef ARCJET_XT_OCLOC_DEVICE
  if (std::strcmp(ARCJET_XT_OCLOC_DEVICE, "arl-h") == 0) {
    ASSERT_EQ(props.deviceId, 0x7d51u);
  }
#endif

  arcjet::runtime::ZeModuleCache modules;
  ASSERT_TRUE(modules.init(&ctx).ok());
  ASSERT_TRUE(modules.load_module_from_file("xt_codec", bin_path).ok());
  auto k_res = modules.get_kernel("xt_codec", "xt_selftest");
  ASSERT_TRUE(k_res.ok());
  ze_kernel_handle_t kernel = k_res.value();

  constexpr uint32_t kNumWorkItems = 65536u;
  constexpr uint32_t kLocalSize = 8u;
  static_assert((kNumWorkItems % kLocalSize) == 0u);
  const size_t buf_bytes = static_cast<size_t>(kNumWorkItems) * sizeof(uint32_t);

  arcjet::runtime::ZeArenaAllocator alloc;
  ASSERT_TRUE(alloc.init(&ctx, 1ULL * 1024ULL * 1024ULL * 1024ULL).ok());
  auto dev_res = alloc.alloc_device_arena(buf_bytes);
  ASSERT_TRUE(dev_res.ok());
  void* bad_dev = dev_res.value();

  // Poison output buffer with non-zero sentinel before dispatch so a no-op launch cannot pass.
  std::vector<uint32_t> bad_host(kNumWorkItems, 0xDEADBEEFu);
  ASSERT_TRUE(alloc.upload_to_device(bad_dev, bad_host.data(), buf_bytes).ok());

  ASSERT_TRUE(ctx.reset_cmd_list().ok());
  ASSERT_EQ(zeKernelSetGroupSize(kernel, kLocalSize, 1u, 1u), ZE_RESULT_SUCCESS);
  ASSERT_EQ(zeKernelSetArgumentValue(kernel, 0u, sizeof(bad_dev), &bad_dev), ZE_RESULT_SUCCESS);
  const ze_group_count_t groups{kNumWorkItems / kLocalSize, 1u, 1u};
  ASSERT_EQ(
      zeCommandListAppendLaunchKernel(ctx.ze_primary_cmd_list(), kernel, &groups, nullptr, 0u,
                                      nullptr),
      ZE_RESULT_SUCCESS);
  ASSERT_TRUE(ctx.submit_and_sync().ok());

  ASSERT_TRUE(alloc.download_from_device(bad_host.data(), bad_dev, buf_bytes).ok());
  uint64_t total_mismatches = 0ULL;
  for (uint32_t i = 0; i < kNumWorkItems; ++i) {
    total_mismatches += bad_host[i];
  }
  std::printf("[xt_selftest] %s (vendor=0x%04x, device=0x%04x): %llu mismatches across %u "
              "work-items (0 spills, 0 private mem) -> %s\n",
              props.name, props.vendorId, props.deviceId,
              static_cast<unsigned long long>(total_mismatches), kNumWorkItems,
              total_mismatches == 0ULL ? "PASS" : "FAIL");
  ASSERT_EQ(total_mismatches, 0ULL);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
