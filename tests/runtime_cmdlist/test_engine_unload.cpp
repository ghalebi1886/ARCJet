// Ticket 31: the real Qwen4 engine's model-switching surface that needs no GPU: validating a pack
// before anything running is touched, and unload()/failed load() leaving a well-defined engine.
// (A real load -> unload -> load cycle needs the NAS GPU; see scripts/t31-model-switch.sh.)
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "arcjet/engine_iface.h"
#include "arcjet/format.h"
#include "arcjet/format_io.h"
#include "runner.h"
#include "test_harness.h"

namespace fs = std::filesystem;

namespace {

fs::path temp_path(const std::string& name) {
  const fs::path dir = fs::temp_directory_path() / "arcjet-t31-engine-unload";
  std::error_code ec;
  fs::create_directories(dir, ec);
  return dir / name;
}

// A tiny but structurally valid `.arcjet` pack (header, directory, one 1 MiB tensor).
std::string write_valid_pack(const std::string& name, uint32_t arch_id) {
  const fs::path out = temp_path(name);
  fs::remove(out);
  arcjet::pack::ArcjetWriter writer;
  arcjet::ArcjetModelConfig cfg{};
  cfg.arch_id = arch_id;
  std::array<uint8_t, 32> src{};
  src[0] = 0x42;
  if (!writer.open(out.string(), cfg, 0, src).ok()) std::abort();
  auto t = writer.add_tensor_plan({"token_embd.weight", arcjet::ArcjetDType::FP16_XE,
                                   arcjet::ArcjetLayout::XE_VNNI2, 2, 0, {64, 8192, 0, 0},
                                   1ULL << 20, 0, 0});
  if (!t.ok() || !writer.begin_arenas().ok()) std::abort();
  std::vector<uint8_t> data(1ULL << 20, 0x11);
  if (!writer.write_tensor(t.value(), data.data(), data.size()).ok()) std::abort();
  if (!writer.finalize().ok()) std::abort();
  return out.string();
}

arcjet::LoadOptions opts_for(const std::string& model, const std::string& engram = {}) {
  arcjet::LoadOptions o;
  o.model_path = model;
  o.engram_path = engram;
  return o;
}

}  // namespace

ARCJET_TEST(engine_validate_accepts_a_well_formed_qwen4_pack) {
  auto engine = arcjet::create_qwen4_engine();
  const std::string pack = write_valid_pack("ok.arcjet", arcjet::Qwen4Config::arch_id);
  ASSERT_TRUE(engine->validate_model(opts_for(pack)).ok());
}

ARCJET_TEST(engine_validate_rejects_everything_that_would_fail_a_swap_later) {
  auto engine = arcjet::create_qwen4_engine();
  // empty path
  ASSERT_TRUE(!engine->validate_model(opts_for("")).ok());
  // missing file: the message names the file so the 503 body is useful
  auto missing = engine->validate_model(opts_for("/definitely/not/here.arcjet"));
  ASSERT_TRUE(!missing.ok());
  ASSERT_TRUE(missing.message().find("/definitely/not/here.arcjet") != std::string::npos);
  // not a pack at all
  const fs::path junk = temp_path("junk.arcjet");
  { std::ofstream(junk, std::ios::binary) << std::string(4096, 'j'); }
  ASSERT_TRUE(!engine->validate_model(opts_for(junk.string())).ok());
  // a pack for another architecture
  const std::string other = write_valid_pack("other-arch.arcjet", arcjet::Qwen4Config::arch_id + 7);
  auto wrong = engine->validate_model(opts_for(other));
  ASSERT_TRUE(!wrong.ok());
  ASSERT_TRUE(wrong.message().find("another architecture") != std::string::npos);
  // a truncated download of a good pack
  const std::string good = write_valid_pack("truncated.arcjet", arcjet::Qwen4Config::arch_id);
  fs::resize_file(good, fs::file_size(good) / 2);
  ASSERT_TRUE(!engine->validate_model(opts_for(good)).ok());
  // a good pack with a missing Engram companion
  const std::string ok = write_valid_pack("engram-missing.arcjet", arcjet::Qwen4Config::arch_id);
  ASSERT_TRUE(!engine->validate_model(opts_for(ok, "/definitely/not/here.arcjet-engram")).ok());
}

ARCJET_TEST(engine_unload_is_idempotent_and_leaves_a_safe_engine) {
  auto engine = arcjet::create_qwen4_engine();
  ASSERT_TRUE(engine->unload().ok());
  ASSERT_TRUE(engine->unload().ok());
  const auto st = engine->stats();
  ASSERT_EQ(st.resident_device_bytes, uint64_t(0));
  ASSERT_EQ(st.prompt_tokens, uint64_t(0));
  // Serving without a model is an error, never a crash.
  ASSERT_TRUE(!engine->prefill({1, 2, 3}).ok());
  ASSERT_TRUE(!engine->prefill_cached({1, 2, 3}, {}).ok());
  arcjet::GenerationRequest req;
  ASSERT_TRUE(!engine->decode_step(req).ok());
  engine->reset();            // all three are safe on an unloaded engine
  engine->on_request_complete();
}

ARCJET_TEST(engine_failed_load_leaves_it_unloaded_and_a_later_load_is_a_fresh_attempt) {
#ifdef ARCJET_ENABLE_GPU
  // With a GPU backend a synthetic one-tensor pack would reach real device code; the real load,
  // failure and unload paths are exercised by scripts/t31-model-switch.sh on the NAS instead.
  std::printf("  (skipped in a GPU build)\n");
  return;
#else
  auto engine = arcjet::create_qwen4_engine();
  const std::string pack = write_valid_pack("loadme.arcjet", arcjet::Qwen4Config::arch_id);
  // Fails in a CPU-only build (no GPU backend) and in a GPU build (this pack has no layers).
  auto first = engine->load(opts_for(pack));
  ASSERT_TRUE(!first.ok());
  auto second = engine->load(opts_for(pack));
  ASSERT_TRUE(!second.ok());
  // The second failure is the load's own, not "already loaded": the half-built runner was replaced.
  ASSERT_TRUE(second.message().find("already loaded") == std::string::npos);
  ASSERT_TRUE(engine->unload().ok());
  ASSERT_EQ(engine->stats().resident_device_bytes, uint64_t(0));
  ASSERT_TRUE(!engine->prefill({1}).ok());
#endif
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
