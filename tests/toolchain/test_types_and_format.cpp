#include "arcjet/engine_iface.h"
#include "arcjet/format.h"
#include "arcjet/types.h"
#include "test_harness.h"

#include <cstddef>
#include <cstring>

// Compile-time ADR-0002 layout & size invariants
static_assert(sizeof(arcjet::ArcjetHeader) == 256, "ArcjetHeader must be 256 bytes");
static_assert(offsetof(arcjet::ArcjetHeader, header_crc32c) == 112,
              "header_crc32c must sit at offset 112");
static_assert(sizeof(arcjet::ArcjetArenaDesc) == 64, "ArcjetArenaDesc must be 64 bytes");
static_assert(sizeof(arcjet::ArcjetTensorDesc) == 128, "ArcjetTensorDesc must be 128 bytes");
static_assert(sizeof(arcjet::ArcjetEngramHeader) == 4096, "ArcjetEngramHeader must be 4096 bytes");
static_assert(sizeof(arcjet::ArcjetModelConfig) == 128, "ArcjetModelConfig must be 128 bytes");

ARCJET_TEST(format_magic_and_constants) {
  arcjet::ArcjetHeader hdr{};
  ASSERT_EQ(std::memcmp(hdr.magic, "ARCJ\0\0\0\1", 8), 0);
  ASSERT_EQ(hdr.header_size, 256u);
  ASSERT_EQ(hdr.format_version, 1u);

  arcjet::ArcjetEngramHeader ehdr{};
  ASSERT_EQ(std::memcmp(ehdr.magic, "ARCE\0\0\0\1", 8), 0);
  ASSERT_EQ(ehdr.format_version, 1u);
  ASSERT_EQ(ehdr.num_rows, 160003584ULL);
  ASSERT_EQ(ehdr.row_dim, 128u);
  ASSERT_EQ(ehdr.data_offset, 2097152ULL);
}

ARCJET_TEST(qwen4_layer_schedule_and_hyperparams) {
  using C = arcjet::Qwen4Config;
  ASSERT_EQ(C::num_hidden_layers, 40u);
  ASSERT_EQ(C::hidden_size, 2048u);
  ASSERT_EQ(C::vocab_size, 248320u);
  ASSERT_EQ(C::hc_count, 4u);
  ASSERT_EQ(C::hc_lowrank, 256u);
  ASSERT_EQ(C::ple_layer_id, 2u);
  ASSERT_EQ(C::num_experts, 256u);
  ASSERT_EQ(C::num_experts_per_tok, 8u);
  ASSERT_EQ(C::eos_token_id, 248044u);
  ASSERT_EQ(C::im_start_token_id, 248045u);
  ASSERT_EQ(C::im_end_token_id, 248046u);

  uint32_t qsa_count = 0;
  uint32_t deltanet_count = 0;
  for (uint32_t i = 0; i < C::num_hidden_layers; ++i) {
    if (C::is_qsa_layer(i)) {
      ASSERT_EQ(i % 4u, 3u);
      ASSERT_TRUE(!C::is_deltanet_layer(i));
      ++qsa_count;
    } else {
      ASSERT_TRUE(C::is_deltanet_layer(i));
      ++deltanet_count;
    }
  }
  ASSERT_EQ(qsa_count, 10u);
  ASSERT_EQ(deltanet_count, 30u);
  ASSERT_TRUE(!C::is_qsa_layer(40));
  ASSERT_TRUE(!C::is_deltanet_layer(40));
}

ARCJET_TEST(result_value_and_error_propagation) {
  auto ok_res = arcjet::Result<int>::Ok(42);
  ASSERT_TRUE(ok_res.ok());
  ASSERT_EQ(ok_res.value(), 42);
  ASSERT_EQ(static_cast<int>(ok_res.error()), static_cast<int>(arcjet::ErrorCode::OK));

  auto err_res = arcjet::Result<int>::Err(arcjet::ErrorCode::OUT_OF_MEMORY, "insufficient headroom");
  ASSERT_TRUE(!err_res.ok());
  ASSERT_EQ(static_cast<int>(err_res.error()), static_cast<int>(arcjet::ErrorCode::OUT_OF_MEMORY));
  ASSERT_EQ(err_res.message(), std::string("insufficient headroom"));

  auto void_ok = arcjet::Result<void>::Ok();
  ASSERT_TRUE(void_ok.ok());
  auto void_err = arcjet::Result<void>::Err(arcjet::ErrorCode::IO_ERROR, "disk full");
  ASSERT_TRUE(!void_err.ok());
  ASSERT_EQ(static_cast<int>(void_err.error()), static_cast<int>(arcjet::ErrorCode::IO_ERROR));
}

ARCJET_TEST(engine_iface_types_constructible) {
  arcjet::LoadOptions opts{};
  ASSERT_EQ(opts.context_length, 32768u);
  ASSERT_TRUE(opts.enable_mtp);

  arcjet::GenerationRequest req{};
  req.prompt_tokens = {1, 2, 3};
  req.max_new_tokens = 16;
  ASSERT_EQ(req.prompt_tokens.size(), 3u);

  arcjet::EngineStats stats{};
  ASSERT_NEAR(stats.pp_tok_s, 0.0, 1e-9);
  ASSERT_NEAR(stats.tg_tok_s, 0.0, 1e-9);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
