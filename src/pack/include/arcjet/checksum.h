#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace arcjet::pack {

/// Computes Castagnoli CRC32C (polynomial 0x82F63B78 reflected) incrementally.
uint32_t crc32c(const void* data, size_t size, uint32_t init = 0) noexcept;

/// Streaming FIPS 180-4 SHA-256 hasher with zero external dependencies.
class Sha256 {
 public:
  Sha256() noexcept;

  void update(const void* data, size_t size) noexcept;
  std::array<uint8_t, 32> finish() noexcept;

  static std::array<uint8_t, 32> hash(const void* data, size_t size) noexcept;

 private:
  void transform(const uint8_t block[64]) noexcept;

  uint32_t state_[8];
  uint64_t total_bytes_;
  uint8_t buffer_[64];
  size_t buffer_len_;
};

}  // namespace arcjet::pack
