#include "arcjet/parity.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <vector>

namespace arcjet::parity {

namespace {

template <typename T>
void append_pod(std::vector<uint8_t>& buf, const T& val) {
  const auto* p = reinterpret_cast<const uint8_t*>(&val);
  buf.insert(buf.end(), p, p + sizeof(T));
}

void append_bytes(std::vector<uint8_t>& buf, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  buf.insert(buf.end(), p, p + len);
}

template <typename T>
bool read_pod(const std::vector<uint8_t>& buf, size_t& offset, T& out) {
  if (offset > buf.size() || sizeof(T) > buf.size() - offset) {
    return false;
  }
  std::memcpy(&out, buf.data() + offset, sizeof(T));
  offset += sizeof(T);
  return true;
}

bool read_bytes(const std::vector<uint8_t>& buf, size_t& offset, void* out, size_t len) {
  if (offset > buf.size() || len > buf.size() - offset) {
    return false;
  }
  if (len > 0) {
    std::memcpy(out, buf.data() + offset, len);
  }
  offset += len;
  return true;
}

}  // namespace

uint32_t crc32c(const void* data, size_t len) noexcept {
  const auto* bytes = static_cast<const uint8_t*>(data);
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc ^= bytes[i];
    for (int bit = 0; bit < 8; ++bit) {
      const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
      crc = (crc >> 1) ^ (0x82F63B78u & mask);
    }
  }
  return ~crc;
}

Result<void> write_ajdump(const std::string& path, const ParityDump& dump) {
  std::vector<uint8_t> buf;
  buf.reserve(64 + dump.prompt_tokens.size() * 4 + dump.generated_tokens.size() * 4);

  append_bytes(buf, kAjdumpMagic, sizeof(kAjdumpMagic));
  append_pod(buf, kAjdumpVersion);

  const auto prompt_count = static_cast<uint32_t>(dump.prompt_tokens.size());
  const auto gen_count = static_cast<uint32_t>(dump.generated_tokens.size());
  const auto tensor_count = static_cast<uint32_t>(dump.tensors.size());

  append_pod(buf, prompt_count);
  append_pod(buf, gen_count);
  append_pod(buf, tensor_count);

  if (!dump.prompt_tokens.empty()) {
    append_bytes(buf, dump.prompt_tokens.data(), dump.prompt_tokens.size() * sizeof(int32_t));
  }
  if (!dump.generated_tokens.empty()) {
    append_bytes(buf, dump.generated_tokens.data(),
                 dump.generated_tokens.size() * sizeof(int32_t));
  }

  for (const auto& t : dump.tensors) {
    append_pod(buf, t.step);
    char name_buf[64] = {};
    const size_t copy_len = std::min<size_t>(t.name.size(), sizeof(name_buf) - 1);
    std::memcpy(name_buf, t.name.data(), copy_len);
    append_bytes(buf, name_buf, sizeof(name_buf));
    append_bytes(buf, t.shape.data(), sizeof(t.shape));
    const uint64_t n_elems = t.data.size();
    append_pod(buf, n_elems);
    if (n_elems > 0) {
      append_bytes(buf, t.data.data(), n_elems * sizeof(float));
    }
  }

  const uint32_t checksum = crc32c(buf.data(), buf.size());
  append_pod(buf, checksum);

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed to open file for writing: " + path);
  }
  ofs.write(reinterpret_cast<const char*>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
  if (!ofs.good()) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed to write ajdump: " + path);
  }
  return Result<void>::Ok();
}

Result<ParityDump> read_ajdump(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    return Result<ParityDump>::Err(ErrorCode::IO_ERROR, "failed to open ajdump: " + path);
  }
  const std::streamsize file_size = ifs.tellg();
  if (file_size < static_cast<std::streamsize>(sizeof(kAjdumpMagic) + 16 + sizeof(uint32_t))) {
    return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT,
                                         "ajdump file too small: " + path);
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(static_cast<size_t>(file_size));
  if (!ifs.read(reinterpret_cast<char*>(buf.data()), file_size)) {
    return Result<ParityDump>::Err(ErrorCode::IO_ERROR, "failed to read ajdump: " + path);
  }

  if (std::memcmp(buf.data(), kAjdumpMagic, sizeof(kAjdumpMagic)) != 0) {
    return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT, "invalid ajdump magic");
  }

  uint32_t expected_crc = 0;
  const size_t payload_size = buf.size() - sizeof(uint32_t);
  std::memcpy(&expected_crc, buf.data() + payload_size, sizeof(uint32_t));
  const uint32_t actual_crc = crc32c(buf.data(), payload_size);
  if (actual_crc != expected_crc) {
    return Result<ParityDump>::Err(ErrorCode::CHECKSUM_MISMATCH,
                                         "ajdump CRC32C checksum mismatch");
  }

  size_t offset = sizeof(kAjdumpMagic);
  uint32_t version = 0;
  uint32_t prompt_count = 0;
  uint32_t gen_count = 0;
  uint32_t tensor_count = 0;
  if (!read_pod(buf, offset, version) || !read_pod(buf, offset, prompt_count) ||
      !read_pod(buf, offset, gen_count) || !read_pod(buf, offset, tensor_count)) {
    return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT, "truncated ajdump header");
  }
  if (version != kAjdumpVersion) {
    return Result<ParityDump>::Err(ErrorCode::UNSUPPORTED, "unsupported ajdump version");
  }

  const size_t remaining_after_hdr = payload_size - offset;
  if (static_cast<size_t>(prompt_count) > remaining_after_hdr / sizeof(int32_t)) {
    return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "prompt_count exceeds ajdump payload size");
  }
  const size_t prompt_bytes = static_cast<size_t>(prompt_count) * sizeof(int32_t);
  if (static_cast<size_t>(gen_count) > (remaining_after_hdr - prompt_bytes) / sizeof(int32_t)) {
    return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "generated_token_count exceeds ajdump payload size");
  }
  const size_t gen_bytes = static_cast<size_t>(gen_count) * sizeof(int32_t);
  const size_t remaining_for_tensors = remaining_after_hdr - prompt_bytes - gen_bytes;
  constexpr size_t kMinTensorRecordBytes = sizeof(int32_t) + 64 + sizeof(uint64_t) * 5;
  if (static_cast<size_t>(tensor_count) > remaining_for_tensors / kMinTensorRecordBytes) {
    return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT,
                                   "tensor_count exceeds ajdump payload size");
  }

  ParityDump dump;
  dump.prompt_tokens.resize(prompt_count);
  dump.generated_tokens.resize(gen_count);
  if (!read_bytes(buf, offset, dump.prompt_tokens.data(), prompt_bytes) ||
      !read_bytes(buf, offset, dump.generated_tokens.data(), gen_bytes)) {
    return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT, "truncated token arrays");
  }

  dump.tensors.reserve(tensor_count);
  for (uint32_t i = 0; i < tensor_count; ++i) {
    ParityTensor t;
    char name_buf[64] = {};
    uint64_t n_elems = 0;
    if (!read_pod(buf, offset, t.step) ||
        !read_bytes(buf, offset, name_buf, sizeof(name_buf)) ||
        !read_bytes(buf, offset, t.shape.data(), sizeof(t.shape)) ||
        !read_pod(buf, offset, n_elems)) {
      return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT, "truncated tensor header");
    }
    name_buf[sizeof(name_buf) - 1] = '\0';
    t.name = std::string(name_buf);

    if (offset > payload_size || n_elems > (payload_size - offset) / sizeof(float)) {
      return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT, "truncated tensor payload");
    }
    const size_t n_elems_sz = static_cast<size_t>(n_elems);
    t.data.resize(n_elems_sz);
    if (!read_bytes(buf, offset, t.data.data(), n_elems_sz * sizeof(float))) {
      return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT, "failed reading tensor payload");
    }
    dump.tensors.push_back(std::move(t));
  }

  if (offset != payload_size) {
    return Result<ParityDump>::Err(ErrorCode::CORRUPT_FORMAT,
                                         "unexpected trailing bytes in ajdump");
  }

  return Result<ParityDump>::Ok(std::move(dump));
}

}  // namespace arcjet::parity
