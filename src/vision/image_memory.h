#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace arcjet::vision::detail {

// Per-thread allocation tracking used by decode_image (stb allocator hooks via
// STBI_MALLOC/STBI_REALLOC_SIZED/STBI_FREE plus explicit charges for our own
// std::vector buffers). Tests use reset/peak to check the header estimate is
// never below the measured peak.
struct MemoryStats {
  uint64_t current_bytes = 0;
  uint64_t peak_bytes = 0;
};

void reset_memory_tracking() noexcept;
MemoryStats memory_tracking_stats() noexcept;
void* tracked_malloc(size_t size) noexcept;
void* tracked_realloc(void* ptr, size_t size) noexcept;
void* tracked_realloc_sized(void* ptr, size_t old_size, size_t size) noexcept;
void tracked_free(void* ptr) noexcept;
void track_allocate(uint64_t bytes) noexcept;
void track_release(uint64_t bytes) noexcept;

// Per-thread decode work in table-building and JPEG block units, so tests can
// check the work bounds without measuring time.
void reset_work_tracking() noexcept;
uint64_t work_tracking_units() noexcept;
void track_work(uint64_t units) noexcept;

// Tests only: fill new decoder memory on this thread with a byte (-1 = off).
// Output that depends on the byte shows uninitialised memory.
void set_allocation_fill_for_tests(int byte) noexcept;

// Tests only: decoder memory of this size or more cannot be had on this thread (SIZE_MAX = off).
void fail_allocations_from_for_tests(size_t bytes) noexcept;

// Header-derived decode memory information. width/height/channels/bit_depth
// describe the decoded stream; frames is the declared frame count (for
// animated GIF and WebP only the first frame is decoded, so decoded_frames is 1).
struct DecodeHeaderInfo {
  const char* format = "";
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t channels = 0;
  uint32_t bit_depth = 8;
  bool progressive = false;
  bool interlaced = false;
  bool colour_key_trns = false;
  uint32_t frames = 1;
  uint32_t decoded_frames = 1;
  int orientation = 1;
  uint64_t estimated_peak_bytes = 0;
  bool is_16_bit = false;
};

// Parses the header without decoding pixels and fills info, including
// estimated_peak_bytes (conservative upper bound on the decode peak). Returns
// false for malformed/unsupported headers.
bool estimate_decode_memory(std::span<const uint8_t> bytes,
                            DecodeHeaderInfo* info) noexcept;

}  // namespace arcjet::vision::detail
