#include "arcjet/checksum.h"
#include "test_harness.h"

namespace arcjet::pack {
uint32_t crc32c_sw_for_test(const void* data, size_t size, uint32_t init = 0) noexcept;
}  // namespace arcjet::pack

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

// Independent bit-by-bit Castagnoli CRC32C reference (reflected poly 0x82F63B78).
uint32_t ref_crc32c(const void* data, size_t size, uint32_t init = 0) noexcept {
  if (!data || size == 0) {
    return init;
  }
  const auto* p = static_cast<const uint8_t*>(data);
  uint32_t crc = ~init;
  for (size_t i = 0; i < size; ++i) {
    crc ^= p[i];
    for (int b = 0; b < 8; ++b) {
      crc = (crc & 1u) ? ((crc >> 1) ^ 0x82F63B78u) : (crc >> 1);
    }
  }
  return ~crc;
}

}  // namespace

ARCJET_TEST(crc32c_known_vectors) {
  ASSERT_EQ(arcjet::pack::crc32c("", 0), 0x00000000u);
  ASSERT_EQ(arcjet::pack::crc32c("", 0, 0x12345678u), 0x12345678u);
  ASSERT_EQ(arcjet::pack::crc32c(nullptr, 16, 0xCAFEBABEu), 0xCAFEBABEu);

  const char* digits = "123456789";
  ASSERT_EQ(arcjet::pack::crc32c(digits, 9), 0xE3069283u);

  // RFC 3720 / iSCSI 32-byte test vectors.
  std::array<uint8_t, 32> zeros{};
  ASSERT_EQ(arcjet::pack::crc32c(zeros.data(), zeros.size()), 0x8A9136AAu);

  std::array<uint8_t, 32> ones{};
  ones.fill(0xFFu);
  ASSERT_EQ(arcjet::pack::crc32c(ones.data(), ones.size()), 0x62A8AB43u);

  std::array<uint8_t, 32> inc{};
  for (size_t i = 0; i < inc.size(); ++i) {
    inc[i] = static_cast<uint8_t>(i);
  }
  ASSERT_EQ(arcjet::pack::crc32c(inc.data(), inc.size()), 0x46DD794Eu);
}

ARCJET_TEST(crc32c_unaligned_and_all_lengths) {
  // Deterministic pattern large enough for 0..7 byte alignment offsets + 129 byte lengths.
  std::vector<uint8_t> buf(256);
  uint32_t rng = 0x9E3779B9u;
  for (size_t i = 0; i < buf.size(); ++i) {
    rng = rng * 1664525u + 1013904223u;
    buf[i] = static_cast<uint8_t>(rng >> 24);
  }

  for (size_t offset = 0; offset < 8; ++offset) {
    for (size_t len = 0; len <= 129; ++len) {
      const uint32_t expected = ref_crc32c(buf.data() + offset, len, 0xA5A55A5Au);
      const uint32_t sw = arcjet::pack::crc32c_sw_for_test(buf.data() + offset, len, 0xA5A55A5Au);
      const uint32_t actual = arcjet::pack::crc32c(buf.data() + offset, len, 0xA5A55A5Au);
      ASSERT_EQ(sw, expected);
      ASSERT_EQ(actual, sw);
    }
  }
}

ARCJET_TEST(crc32c_multimegabyte_incremental_matches_oneshot) {
  constexpr size_t kTotalBytes = 4ULL * 1024 * 1024 + 13;
  std::vector<uint8_t> buf(kTotalBytes);
  uint32_t rng = 0x13579BDFu;
  for (size_t i = 0; i < buf.size(); ++i) {
    rng = rng * 1664525u + 1013904223u;
    buf[i] = static_cast<uint8_t>(rng >> 24);
  }

  // Verify first 64 KiB + 7 bytes against independent bit-by-bit reference.
  constexpr size_t kRefLen = 65536 + 7;
  ASSERT_EQ(arcjet::pack::crc32c(buf.data() + 3, kRefLen),
            ref_crc32c(buf.data() + 3, kRefLen));

  const uint32_t oneshot = arcjet::pack::crc32c(buf.data(), buf.size());
  const uint32_t oneshot_sw = arcjet::pack::crc32c_sw_for_test(buf.data(), buf.size());
  ASSERT_EQ(oneshot, oneshot_sw);

  // Chunked incremental update with prime/awkward chunk sizes.
  constexpr size_t kChunks[] = {1, 3, 7, 15, 63, 257, 4096, 65537};
  uint32_t inc_crc = 0;
  size_t pos = 0;
  size_t chunk_idx = 0;
  while (pos < buf.size()) {
    const size_t want = kChunks[chunk_idx % (sizeof(kChunks) / sizeof(kChunks[0]))];
    const size_t take = (pos + want <= buf.size()) ? want : (buf.size() - pos);
    inc_crc = arcjet::pack::crc32c(buf.data() + pos, take, inc_crc);
    pos += take;
    ++chunk_idx;
  }
  ASSERT_EQ(inc_crc, oneshot);

  // Unaligned multi-MiB incremental vs unaligned one-shot.
  const uint32_t unaligned_oneshot =
      arcjet::pack::crc32c(buf.data() + 5, buf.size() - 5, 0xDEADBEEFu);
  const size_t half = (buf.size() - 5) / 2;
  uint32_t u_inc = arcjet::pack::crc32c(buf.data() + 5, half, 0xDEADBEEFu);
  u_inc = arcjet::pack::crc32c(buf.data() + 5 + half, (buf.size() - 5) - half, u_inc);
  ASSERT_EQ(u_inc, unaligned_oneshot);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
