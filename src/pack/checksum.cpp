#include "arcjet/checksum.h"

#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <nmmintrin.h>
#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace arcjet::pack {

namespace {

// Slicing-by-8 Castagnoli CRC32C tables (reflected polynomial 0x82F63B78).
struct Crc32cTables {
  uint32_t t[8][256]{};

  constexpr Crc32cTables() noexcept {
    constexpr uint32_t kPoly = 0x82F63B78u;
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (kPoly ^ (c >> 1)) : (c >> 1);
      }
      t[0][i] = c;
    }
    for (int slice = 1; slice < 8; ++slice) {
      for (uint32_t i = 0; i < 256; ++i) {
        const uint32_t prev = t[slice - 1][i];
        t[slice][i] = (prev >> 8) ^ t[0][prev & 0xFFu];
      }
    }
  }
};

constexpr Crc32cTables kCrc32cTables{};

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
  return (x >> n) | (x << (32u - n));
}

[[maybe_unused]] uint32_t crc32c_sw(const uint8_t* p, size_t size, uint32_t init) noexcept {
  uint32_t crc = ~init;

  while (size >= 8) {
    uint64_t lo_hi = 0;
    std::memcpy(&lo_hi, p, sizeof(lo_hi));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    lo_hi = __builtin_bswap64(lo_hi);
#endif
    const uint32_t lo = static_cast<uint32_t>(lo_hi) ^ crc;
    const uint32_t hi = static_cast<uint32_t>(lo_hi >> 32);
    crc = kCrc32cTables.t[7][lo & 0xFFu] ^
          kCrc32cTables.t[6][(lo >> 8) & 0xFFu] ^
          kCrc32cTables.t[5][(lo >> 16) & 0xFFu] ^
          kCrc32cTables.t[4][(lo >> 24) & 0xFFu] ^
          kCrc32cTables.t[3][hi & 0xFFu] ^
          kCrc32cTables.t[2][(hi >> 8) & 0xFFu] ^
          kCrc32cTables.t[1][(hi >> 16) & 0xFFu] ^
          kCrc32cTables.t[0][(hi >> 24) & 0xFFu];
    p += 8;
    size -= 8;
  }

  while (size > 0) {
    crc = (crc >> 8) ^ kCrc32cTables.t[0][(crc ^ *p++) & 0xFFu];
    --size;
  }

  return ~crc;
}

template <typename ByteStep, typename U64Step>
__attribute__((always_inline)) inline uint32_t crc32c_hw_loop(
    const uint8_t* p, size_t size, uint32_t init,
    ByteStep&& byte_step, U64Step&& u64_step) noexcept {
  uint32_t crc = ~init;
  while (size > 0 && (reinterpret_cast<std::uintptr_t>(p) & 7u) != 0) {
    crc = byte_step(crc, *p++);
    --size;
  }
  while (size >= 8) {
    uint64_t val = 0;
    std::memcpy(&val, p, sizeof(val));
    crc = u64_step(crc, val);
    p += 8;
    size -= 8;
  }
  while (size > 0) {
    crc = byte_step(crc, *p++);
    --size;
  }
  return ~crc;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("sse4.2"))) uint32_t crc32c_sse42(
    const uint8_t* p, size_t size, uint32_t init) noexcept {
  return crc32c_hw_loop(
      p, size, init,
      [](uint32_t c, uint8_t b) noexcept { return _mm_crc32_u8(c, b); },
      [](uint32_t c, uint64_t v) noexcept {
        return static_cast<uint32_t>(_mm_crc32_u64(static_cast<uint64_t>(c), v));
      });
}
#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
uint32_t crc32c_armv8(const uint8_t* p, size_t size, uint32_t init) noexcept {
  return crc32c_hw_loop(
      p, size, init,
      [](uint32_t c, uint8_t b) noexcept { return __crc32cb(c, b); },
      [](uint32_t c, uint64_t v) noexcept { return __crc32cd(c, v); });
}
#endif

}  // namespace

uint32_t crc32c_sw_for_test(const void* data, size_t size, uint32_t init) noexcept {
  if (!data || size == 0) {
    return init;
  }
  return crc32c_sw(static_cast<const uint8_t*>(data), size, init);
}

uint32_t crc32c(const void* data, size_t size, uint32_t init) noexcept {
  if (!data || size == 0) {
    return init;
  }
  const auto* p = static_cast<const uint8_t*>(data);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  static const bool has_sse42 = __builtin_cpu_supports("sse4.2");
  if (has_sse42) {
    return crc32c_sse42(p, size, init);
  }
  return crc32c_sw(p, size, init);
#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
  return crc32c_armv8(p, size, init);
#else
  return crc32c_sw(p, size, init);
#endif
}

Sha256::Sha256() noexcept
    : state_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
             0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u},
      total_bytes_(0),
      buffer_{},
      buffer_len_(0) {}

void Sha256::transform(const uint8_t block[64]) noexcept {
  uint32_t w[64]{};
  for (int i = 0; i < 16; ++i) {
    const size_t j = static_cast<size_t>(i) * 4;
    w[i] = (static_cast<uint32_t>(block[j]) << 24) |
           (static_cast<uint32_t>(block[j + 1]) << 16) |
           (static_cast<uint32_t>(block[j + 2]) << 8) |
           static_cast<uint32_t>(block[j + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }

  uint32_t a = state_[0];
  uint32_t b = state_[1];
  uint32_t c = state_[2];
  uint32_t d = state_[3];
  uint32_t e = state_[4];
  uint32_t f = state_[5];
  uint32_t g = state_[6];
  uint32_t h = state_[7];

  for (int i = 0; i < 64; ++i) {
    const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    const uint32_t ch = (e & f) ^ ((~e) & g);
    const uint32_t temp1 = h + s1 + ch + kSha256K[i] + w[i];
    const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t temp2 = s0 + maj;

    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }

  state_[0] += a;
  state_[1] += b;
  state_[2] += c;
  state_[3] += d;
  state_[4] += e;
  state_[5] += f;
  state_[6] += g;
  state_[7] += h;
}

void Sha256::update(const void* data, size_t size) noexcept {
  if (!data || size == 0) {
    return;
  }
  const auto* p = static_cast<const uint8_t*>(data);
  total_bytes_ += static_cast<uint64_t>(size);

  if (buffer_len_ > 0) {
    const size_t space = 64 - buffer_len_;
    const size_t take = size < space ? size : space;
    std::memcpy(buffer_ + buffer_len_, p, take);
    buffer_len_ += take;
    p += take;
    size -= take;
    if (buffer_len_ == 64) {
      transform(buffer_);
      buffer_len_ = 0;
    }
  }

  while (size >= 64) {
    transform(p);
    p += 64;
    size -= 64;
  }

  if (size > 0) {
    std::memcpy(buffer_, p, size);
    buffer_len_ = size;
  }
}

std::array<uint8_t, 32> Sha256::finish() noexcept {
  const uint64_t total_bits = total_bytes_ * 8ULL;

  buffer_[buffer_len_++] = 0x80u;
  if (buffer_len_ > 56) {
    std::memset(buffer_ + buffer_len_, 0, 64 - buffer_len_);
    transform(buffer_);
    buffer_len_ = 0;
  }
  std::memset(buffer_ + buffer_len_, 0, 56 - buffer_len_);
  for (int i = 0; i < 8; ++i) {
    buffer_[56 + i] = static_cast<uint8_t>((total_bits >> ((7 - i) * 8)) & 0xFFu);
  }
  transform(buffer_);

  std::array<uint8_t, 32> out{};
  for (int i = 0; i < 8; ++i) {
    out[static_cast<size_t>(i) * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
    out[static_cast<size_t>(i) * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
    out[static_cast<size_t>(i) * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
    out[static_cast<size_t>(i) * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
  }
  return out;
}

std::array<uint8_t, 32> Sha256::hash(const void* data, size_t size) noexcept {
  Sha256 h;
  h.update(data, size);
  return h.finish();
}

}  // namespace arcjet::pack
