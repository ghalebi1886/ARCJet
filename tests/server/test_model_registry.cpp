// Ticket 31: model registry (NAME=PATH aliases from --model-alias and ARCJET_MODEL_ALIASES).
#include "model_registry.h"
#include "test_harness.h"

#include <string>
#include <vector>

#ifndef ASSERT_FALSE
#define ASSERT_FALSE(cond) ASSERT_TRUE(!(cond))
#endif

using arcjet::server::ModelRegistry;

ARCJET_TEST(registry_single_entry_is_today_behaviour) {
  auto r = ModelRegistry::build("Qwen4-35B-A3B", "/models/a.arcjet", {}, "");
  ASSERT_TRUE(r.ok());
  const auto& reg = r.value();
  ASSERT_EQ(reg.size(), size_t(1));
  ASSERT_FALSE(reg.switchable());
  ASSERT_EQ(reg.default_entry().name, std::string("Qwen4-35B-A3B"));
  ASSERT_EQ(reg.default_entry().path, std::string("/models/a.arcjet"));
  ASSERT_TRUE(reg.find("Qwen4-35B-A3B") != nullptr);
  ASSERT_TRUE(reg.find("something-else") == nullptr);
}

ARCJET_TEST(registry_cli_and_env_aliases_keep_order_default_first) {
  auto r = ModelRegistry::build(
      "base", "/models/base.arcjet",
      {"abl=/models/abl.arcjet", "third=/models/third.arcjet"},
      "env-one=/models/e1.arcjet;env-two=/models/e2.arcjet");
  ASSERT_TRUE(r.ok());
  const auto& e = r.value().entries();
  ASSERT_EQ(e.size(), size_t(5));
  ASSERT_EQ(e[0].name, std::string("base"));
  ASSERT_EQ(e[1].name, std::string("abl"));
  ASSERT_EQ(e[2].name, std::string("third"));
  ASSERT_EQ(e[3].name, std::string("env-one"));
  ASSERT_EQ(e[4].name, std::string("env-two"));
  ASSERT_EQ(e[4].path, std::string("/models/e2.arcjet"));
  ASSERT_TRUE(r.value().switchable());
  ASSERT_TRUE(r.value().find("env-one") != nullptr);
  ASSERT_EQ(r.value().find("abl")->path, std::string("/models/abl.arcjet"));
}

ARCJET_TEST(registry_env_list_tolerates_whitespace_newlines_and_empty_segments) {
  auto r = ModelRegistry::build("base", "/m/base.arcjet", {},
                                "  a = /m/a.arcjet ;\n\n b=/m/b.arcjet;; \n c=/m/c.arcjet\n");
  ASSERT_TRUE(r.ok());
  const auto& e = r.value().entries();
  ASSERT_EQ(e.size(), size_t(4));
  ASSERT_EQ(e[1].name, std::string("a"));
  ASSERT_EQ(e[1].path, std::string("/m/a.arcjet"));
  ASSERT_EQ(e[2].name, std::string("b"));
  ASSERT_EQ(e[3].name, std::string("c"));
}

ARCJET_TEST(registry_empty_env_and_cli_are_fine) {
  auto r = ModelRegistry::build("base", "/m/base.arcjet", {}, "   \n ; ;");
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.value().size(), size_t(1));
}

ARCJET_TEST(registry_path_may_contain_equals_sign_split_is_on_the_first_one) {
  auto r = ModelRegistry::parse_spec("abl=/models/dir=1/abl.arcjet");
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.value().name, std::string("abl"));
  ASSERT_EQ(r.value().path, std::string("/models/dir=1/abl.arcjet"));
}

ARCJET_TEST(registry_rejects_malformed_specs) {
  ASSERT_FALSE(ModelRegistry::parse_spec("").ok());
  ASSERT_FALSE(ModelRegistry::parse_spec("no-equals-sign").ok());
  ASSERT_FALSE(ModelRegistry::parse_spec("=/models/x.arcjet").ok());   // empty name
  ASSERT_FALSE(ModelRegistry::parse_spec("name=").ok());               // empty path
  ASSERT_FALSE(ModelRegistry::parse_spec("name=   ").ok());
  ASSERT_FALSE(ModelRegistry::parse_spec("bad name=/m/x.arcjet").ok());   // space in name
  ASSERT_FALSE(ModelRegistry::parse_spec("bad\"name=/m/x.arcjet").ok());  // quote
  ASSERT_FALSE(ModelRegistry::parse_spec("na\tme=/m/x.arcjet").ok());     // control char
  ASSERT_FALSE(ModelRegistry::parse_spec("n\xc3\xa4me=/m/x.arcjet").ok());  // non-ASCII
  ASSERT_FALSE(ModelRegistry::parse_spec(std::string("name=/m/x\0y.arcjet", 18)).ok());  // NUL
  ASSERT_FALSE(ModelRegistry::parse_spec("name=/m/x\ny.arcjet").ok());   // newline in path
  ASSERT_FALSE(ModelRegistry::parse_spec(std::string(129, 'a') + "=/m/x.arcjet").ok());  // too long
}

ARCJET_TEST(registry_accepts_common_model_id_characters) {
  for (const char* n : {"Qwen4-35B-A3B-abliterated", "org/name", "name:tag", "a.b_c-d", "x@1+2"}) {
    auto r = ModelRegistry::parse_spec(std::string(n) + "=/m/x.arcjet");
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(r.value().name, std::string(n));
  }
}

ARCJET_TEST(registry_rejects_duplicate_names_across_all_sources) {
  // within the CLI list
  ASSERT_FALSE(ModelRegistry::build("base", "/m/b.arcjet", {"a=/m/1", "a=/m/2"}, "").ok());
  // CLI vs env
  ASSERT_FALSE(ModelRegistry::build("base", "/m/b.arcjet", {"a=/m/1"}, "a=/m/2").ok());
  // alias vs the default name
  ASSERT_FALSE(ModelRegistry::build("base", "/m/b.arcjet", {"base=/m/2"}, "").ok());
  // names that differ only by case are ambiguous for clients that lower-case ids
  ASSERT_FALSE(ModelRegistry::build("base", "/m/b.arcjet", {"Abl=/m/1", "abl=/m/2"}, "").ok());
}

ARCJET_TEST(registry_the_same_model_listed_twice_is_kept_once_but_a_conflict_is_still_refused) {
  // The default model repeated in the alias list (what happens when the live .env already names the
  // abliterated model as the default and ARCJET_MODEL_ALIASES names it again): one entry, no error.
  auto r = ModelRegistry::build("Qwen4-35B-A3B-abliterated", "/m/a.arcjet",
                                {"Qwen4-35B-A3B-abliterated=/m/a.arcjet"}, "");
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.value().size(), size_t(1));
  // The same alias in the CLI list and in the env list, same path: kept once.
  auto d = ModelRegistry::build("base", "/m/b.arcjet", {"abl=/m/a.arcjet"}, "abl=/m/a.arcjet");
  ASSERT_TRUE(d.ok());
  ASSERT_EQ(d.value().size(), size_t(2));
  // Same name, other file: a real conflict. Names that differ only by case are never "the same".
  ASSERT_FALSE(ModelRegistry::build("base", "/m/b.arcjet", {"base=/m/other.arcjet"}, "").ok());
  ASSERT_FALSE(ModelRegistry::build("base", "/m/b.arcjet", {"Base=/m/b.arcjet"}, "").ok());
}

ARCJET_TEST(registry_error_message_names_the_offending_entry) {
  auto r = ModelRegistry::build("base", "/m/b.arcjet", {"good=/m/1", "bad entry=/m/2"}, "");
  ASSERT_FALSE(r.ok());
  ASSERT_TRUE(r.message().find("bad entry") != std::string::npos);
  auto d = ModelRegistry::build("base", "/m/b.arcjet", {"x=/m/1", "x=/m/2"}, "");
  ASSERT_FALSE(d.ok());
  ASSERT_TRUE(d.message().find("x") != std::string::npos);
}

ARCJET_TEST(registry_two_names_may_point_at_the_same_file) {
  auto r = ModelRegistry::build("base", "/m/b.arcjet", {"synonym=/m/b.arcjet"}, "");
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.value().size(), size_t(2));
}

ARCJET_TEST(registry_default_entry_may_have_no_path_for_the_mock) {
  auto r = ModelRegistry::build("mock", "", {"other=/m/other.arcjet"}, "");
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.value().default_entry().path, std::string(""));
}

ARCJET_TEST(registry_find_prefers_the_exact_name_and_otherwise_ignores_ascii_case) {
  auto r = ModelRegistry::build("Qwen4-35B-A3B", "/m/b.arcjet", {"Qwen4-35B-A3B-abliterated=/m/a.arcjet"}, "");
  ASSERT_TRUE(r.ok());
  const arcjet::server::ModelEntry* exact = r.value().find("Qwen4-35B-A3B");
  ASSERT_TRUE(exact != nullptr);
  ASSERT_EQ(exact->path, std::string("/m/b.arcjet"));
  // Apps and gateways that lower-case or upper-case ids still reach the model (the registry refuses
  // two names that differ only by case, so there is never more than one candidate).
  const arcjet::server::ModelEntry* lower = r.value().find("qwen4-35b-a3b-abliterated");
  ASSERT_TRUE(lower != nullptr);
  ASSERT_EQ(lower->name, std::string("Qwen4-35B-A3B-abliterated"));
  ASSERT_TRUE(r.value().find("QWEN4-35B-A3B") == exact);
  // A longer or shorter name is a different name; case folding is not a prefix match.
  ASSERT_TRUE(r.value().find("qwen4-35b-a3b-abliterate") == nullptr);
  ASSERT_TRUE(r.value().find("qwen4-35b") == nullptr);
  ASSERT_TRUE(r.value().find("") == nullptr);
  ASSERT_TRUE(r.value().find("Qwen4-35B-A3B ") == nullptr);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
