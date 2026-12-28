#include "tool_parser.h"

#include "chat_template.h"
#include "json.h"
#include "test_harness.h"

#include <string>
#include <vector>

using arcjet::server::JsonValue;
using arcjet::server::ParsedToolCall;
using arcjet::server::ToolCallStreamParser;
using arcjet::server::ToolDefinition;
using arcjet::server::ToolParamTypes;
using arcjet::server::build_tool_param_types;

ARCJET_TEST(tool_parser_qwen4_xml_single_and_think_1byte_streaming) {
  // Build schema so "path" is string, "limit" is integer, "recursive" is boolean
  ToolDefinition read_tool;
  read_tool.name = "read_file";
  read_tool.description = "Read a file";
  auto schema = JsonValue::parse(R"({
    "type": "object",
    "properties": {
      "path": {"type": "string"},
      "limit": {"type": "integer"},
      "recursive": {"type": "boolean"},
      "tag": {"type": "string"}
    },
    "required": ["path"]
  })");
  ASSERT_TRUE(schema.ok());
  read_tool.parameters = std::move(schema.value());

  ToolParamTypes types = build_tool_param_types({read_tool});
  ToolCallStreamParser parser(/*starts_in_think=*/true, /*split_thinking=*/true,
                              /*parse_tools=*/true, "call_", types);

  // Full Qwen4 output with think + text + XML tool call (note "tag" value "123" must stay string!)
  const std::string stream_text =
      "Need to inspect main.cpp</think>Let me read that file.\n"
      "<tool_call>\n"
      "<function=read_file>\n"
      "<parameter=path>\n"
      "src/main.cpp\n"
      "</parameter>\n"
      "<parameter=limit>\n"
      "50\n"
      "</parameter>\n"
      "<parameter=recursive>\n"
      "true\n"
      "</parameter>\n"
      "<parameter=tag>\n"
      "123\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call>";

  std::string acc_think;
  std::string acc_content;
  std::vector<ParsedToolCall> calls;

  // Feed 1 byte at a time to torture-test every possible token boundary split!
  for (char ch : stream_text) {
    auto ev = parser.push(std::string_view(&ch, 1));
    acc_think += ev.reasoning_content;
    acc_content += ev.content;
    // Zero raw tag leakage at any point in content!
    ASSERT_TRUE(acc_content.find("<tool_call>") == std::string::npos);
    ASSERT_TRUE(acc_content.find("</tool_call>") == std::string::npos);
    ASSERT_TRUE(acc_content.find("<function=") == std::string::npos);
    for (auto& tc : ev.tool_calls) calls.push_back(std::move(tc));
  }
  auto tail = parser.flush();
  acc_think += tail.reasoning_content;
  acc_content += tail.content;
  for (auto& tc : tail.tool_calls) calls.push_back(std::move(tc));

  ASSERT_EQ(acc_think, std::string("Need to inspect main.cpp"));
  ASSERT_EQ(acc_content, std::string("Let me read that file.\n"));
  ASSERT_EQ(calls.size(), size_t(1));
  ASSERT_EQ(calls[0].index, size_t(0));
  ASSERT_TRUE(calls[0].id.rfind("call_", 0) == 0);
  ASSERT_EQ(calls[0].name, std::string("read_file"));

  auto parsed_args = JsonValue::parse(calls[0].arguments_json);
  ASSERT_TRUE(parsed_args.ok());
  ASSERT_TRUE(parsed_args.value().is_object());
  ASSERT_EQ(parsed_args.value().find("path")->as_string(), std::string("src/main.cpp"));
  ASSERT_EQ(parsed_args.value().find("limit")->as_int(), int64_t(50));
  ASSERT_TRUE(parsed_args.value().find("recursive")->as_bool());
  // Because schema declares tag as string, "123" MUST remain a JSON string!
  ASSERT_TRUE(parsed_args.value().find("tag")->is_string());
  ASSERT_EQ(parsed_args.value().find("tag")->as_string(), std::string("123"));
}

ARCJET_TEST(tool_parser_parallel_xml_multiline_code_and_escaped_quotes) {
  ToolCallStreamParser parser(/*starts_in_think=*/false, /*split_thinking=*/true,
                              /*parse_tools=*/true, "toolu_");

  const std::string output =
      "<tool_call>\n"
      "<function=write_file>\n"
      "<parameter=path>\n"
      "hello.cpp\n"
      "</parameter>\n"
      "<parameter=content>\n"
      "#include <stdio.h>\n"
      "int main() {\n"
      "  printf(\"hello \\\"world\\\"\\n\");\n"
      "  return 0;\n"
      "}\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call>"
      "<tool_call>\n"
      "<function=run_command>\n"
      "<parameter=cmd>\n"
      "g++ hello.cpp && ./a.out\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call>";

  // Feed in 7-byte chunks to split across tags and lines awkwardly
  std::string acc_content;
  std::vector<ParsedToolCall> calls;
  for (size_t i = 0; i < output.size(); i += 7) {
    auto ev = parser.push(std::string_view(output).substr(i, 7));
    acc_content += ev.content;
    for (auto& tc : ev.tool_calls) calls.push_back(std::move(tc));
  }
  auto tail = parser.flush();
  acc_content += tail.content;
  for (auto& tc : tail.tool_calls) calls.push_back(std::move(tc));

  ASSERT_EQ(acc_content, std::string(""));
  ASSERT_EQ(calls.size(), size_t(2));

  ASSERT_EQ(calls[0].index, size_t(0));
  ASSERT_TRUE(calls[0].id.rfind("toolu_", 0) == 0);
  ASSERT_EQ(calls[0].name, std::string("write_file"));
  auto a0 = JsonValue::parse(calls[0].arguments_json);
  ASSERT_TRUE(a0.ok());
  ASSERT_EQ(a0.value().find("path")->as_string(), std::string("hello.cpp"));
  const std::string expected_code =
      "#include <stdio.h>\n"
      "int main() {\n"
      "  printf(\"hello \\\"world\\\"\\n\");\n"
      "  return 0;\n"
      "}";
  ASSERT_EQ(a0.value().find("content")->as_string(), expected_code);

  ASSERT_EQ(calls[1].index, size_t(1));
  ASSERT_TRUE(calls[1].id != calls[0].id);
  ASSERT_EQ(calls[1].name, std::string("run_command"));
  auto a1 = JsonValue::parse(calls[1].arguments_json);
  ASSERT_TRUE(a1.ok());
  ASSERT_EQ(a1.value().find("cmd")->as_string(), std::string("g++ hello.cpp && ./a.out"));
}

ARCJET_TEST(tool_parser_json_fallback_and_zero_arg_function) {
  ToolCallStreamParser parser(/*starts_in_think=*/false, /*split_thinking=*/true,
                              /*parse_tools=*/true, "call_");

  const std::string output =
      "<tool_call>\n"
      "{\"name\": \"search\", \"arguments\": {\"query\": \"xmx dpas\", \"top_k\": 5, \"opts\": {\"case\": false}}}\n"
      "</tool_call>\n"
      "<tool_call>\n"
      "<function=get_cwd>\n"
      "</function>\n"
      "</tool_call>";

  auto ev = parser.push(output);
  auto tail = parser.flush();
  std::vector<ParsedToolCall> calls = std::move(ev.tool_calls);
  for (auto& tc : tail.tool_calls) calls.push_back(std::move(tc));

  ASSERT_EQ(calls.size(), size_t(2));
  ASSERT_EQ(calls[0].name, std::string("search"));
  auto a0 = JsonValue::parse(calls[0].arguments_json);
  ASSERT_TRUE(a0.ok());
  ASSERT_EQ(a0.value().find("query")->as_string(), std::string("xmx dpas"));
  ASSERT_EQ(a0.value().find("top_k")->as_int(), int64_t(5));
  ASSERT_TRUE(a0.value().find("opts")->is_object());
  ASSERT_TRUE(!a0.value().find("opts")->find("case")->as_bool());

  ASSERT_EQ(calls[1].name, std::string("get_cwd"));
  ASSERT_EQ(calls[1].arguments_json, std::string("{}"));
}

ARCJET_TEST(tool_parser_malformed_and_truncated_graceful_handling) {
  ToolCallStreamParser parser(/*starts_in_think=*/false, /*split_thinking=*/true,
                              /*parse_tools=*/true, "call_");

  // Truncated tool call without </tool_call> must not crash or hang
  auto ev1 = parser.push("Before <tool_call>\n<function=broken>\n<parameter=x>\nval");
  ASSERT_EQ(ev1.content, std::string("Before "));
  ASSERT_EQ(ev1.tool_calls.size(), size_t(0));
  auto tail = parser.flush();
  // Must terminate cleanly (0 valid tool calls since never closed)
  ASSERT_EQ(tail.tool_calls.size(), size_t(0));

  // Partial angle bracket that is NOT a tag must pass through to content
  ToolCallStreamParser p2(false, true, true, "call_");
  auto e1 = p2.push("if (a < b && c <tool_not_tag> d)");
  auto e2 = p2.flush();
  ASSERT_EQ(e1.content + e2.content, std::string("if (a < b && c <tool_not_tag> d)"));
  ASSERT_EQ(e1.tool_calls.size() + e2.tool_calls.size(), size_t(0));
}


ARCJET_TEST(tool_parser_token_tag_mode_prose_quoting_tags_stays_text) {
  using arcjet::server::StreamTag;
  ToolDefinition w;
  w.name = "get_weather";
  w.parameters = JsonValue::parse(
      R"({"type":"object","properties":{"location":{"type":"string"},"days":{"type":"integer"}}})")
                     .value();
  ToolCallStreamParser parser(/*starts_in_think=*/true, /*split_thinking=*/true,
                              /*parse_tools=*/true, "call_", build_tool_param_types({w}),
                              /*token_tags=*/true);
  std::string reasoning, content;
  std::vector<ParsedToolCall> calls;
  auto take = [&](arcjet::server::ToolStreamEvent ev) {
    reasoning += ev.reasoning_content;
    content += ev.content;
    for (auto& c : ev.tool_calls) calls.push_back(std::move(c));
  };
  take(parser.push("I could write <tool_call> or </think> here."));
  take(parser.push_tag(StreamTag::ThinkClose));
  take(parser.push("Wrap calls in <tool_call>...</tool_call> like this. "));
  take(parser.push_tag(StreamTag::ToolOpen));
  take(parser.push("\n<function=get_weather>\n<parameter=location>\necho \"</tool_call>\"\n"
                   "</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n"));
  take(parser.push_tag(StreamTag::ToolClose));
  take(parser.push(" Done."));
  take(parser.flush());
  ASSERT_EQ(reasoning, std::string("I could write <tool_call> or </think> here."));
  ASSERT_EQ(content,
            std::string("Wrap calls in <tool_call>...</tool_call> like this.  Done."));
  ASSERT_EQ(calls.size(), size_t{1});
  ASSERT_EQ(calls[0].name, std::string("get_weather"));
  ASSERT_EQ(calls[0].arguments_json,
            std::string(R"({"location":"echo \"</tool_call>\"","days":3})"));
}

ARCJET_TEST(tool_parser_token_tag_mode_recovers_text_spelled_calls_to_declared_tools) {
  // Production regression (deploy #4, 2026-12-11, DSH): the visible content ended with
  //   "The subagent finished — collecting its findings.<tool_call> <function=list_agents>
  //    </function> </tool_call>"
  // — a zero-argument call spelled with ordinary text tokens, which token-tag mode passed through
  // as content. A complete text-spelled block whose function is a declared tool is a call.
  using arcjet::server::StreamTag;
  using arcjet::server::ToolStreamEvent;
  ToolDefinition la;
  la.name = "list_agents";
  la.parameters = JsonValue::parse(R"({"type":"object","properties":{}})").value();
  ToolDefinition np;
  np.name = "no_params";  // no `parameters` at all
  ToolDefinition rd;
  rd.name = "read_file";
  rd.parameters = JsonValue::parse(
      R"({"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}}})")
                      .value();
  const auto types = build_tool_param_types({la, np, rd});

  struct Run {
    std::string content;
    std::vector<ParsedToolCall> calls;
  };
  auto run_stream = [&](const std::vector<std::string>& chunks, size_t step) {
    ToolCallStreamParser parser(false, true, true, "call_", types, /*token_tags=*/true);
    Run r;
    auto take = [&](ToolStreamEvent ev) {
      r.content += ev.content;
      for (auto& c : ev.tool_calls) r.calls.push_back(std::move(c));
    };
    for (const auto& c : chunks) {
      if (c == "@O") { take(parser.push_tag(StreamTag::ToolOpen)); continue; }
      if (c == "@C") { take(parser.push_tag(StreamTag::ToolClose)); continue; }
      for (size_t i = 0; i < c.size(); i += step) take(parser.push(std::string_view(c).substr(i, step)));
    }
    take(parser.flush());
    return r;
  };
  const std::string prose = "The subagent finished \xE2\x80\x94 collecting its findings.";
  for (size_t step : {size_t{1}, size_t{3}, size_t{1000}}) {
    // 1. The exact production leak (spaces between tags), zero-arg call after prose.
    auto r = run_stream({prose + "<tool_call> <function=list_agents> </function> </tool_call>"}, step);
    ASSERT_EQ(r.content, prose);
    ASSERT_EQ(r.calls.size(), size_t{1});
    ASSERT_EQ(r.calls[0].name, std::string("list_agents"));
    ASSERT_EQ(r.calls[0].arguments_json, std::string("{}"));
    // 2. Template newlines, two calls in a row (second one with parameters), text between.
    r = run_stream({"ok\n<tool_call>\n<function=no_params>\n</function>\n</tool_call>\n"
                    "<tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n"
                    "<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call> bye"},
                   step);
    ASSERT_EQ(r.content, std::string("ok\n\n bye"));
    ASSERT_EQ(r.calls.size(), size_t{2});
    ASSERT_EQ(r.calls[0].name, std::string("no_params"));
    ASSERT_EQ(r.calls[0].index, size_t{0});
    ASSERT_EQ(r.calls[1].name, std::string("read_file"));
    ASSERT_EQ(r.calls[1].index, size_t{1});
    ASSERT_EQ(r.calls[1].arguments_json, std::string(R"({"path":"a.txt","limit":5})"));
    // 3. Spelled open tag, real close-tag token.
    r = run_stream({"x<tool_call>\n<function=list_agents>\n</function>\n", "@C"}, step);
    ASSERT_EQ(r.content, std::string("x"));
    ASSERT_EQ(r.calls.size(), size_t{1});
    // 4. Generation ends after `</function>` without the close tag.
    r = run_stream({"<tool_call>\n<function=list_agents>\n</function>\n"}, step);
    ASSERT_EQ(r.content, std::string(""));
    ASSERT_EQ(r.calls.size(), size_t{1});
    // 5. Undeclared function, unparseable body, or an unterminated block: stays text verbatim.
    for (const std::string& text :
         {std::string("Wrap calls in <tool_call>...</tool_call> like this."),
          std::string("a <tool_call><function=rm_rf></function></tool_call> b"),
          std::string("tail <tool_call> never closed"),
          std::string("half <tool_c")}) {
      r = run_stream({text}, step);
      ASSERT_EQ(r.content, text);
      ASSERT_EQ(r.calls.size(), size_t{0});
    }
    // 6. Real token tags still work next to spelled prose.
    r = run_stream({"see <tool_call>", "@O", "\n<function=list_agents>\n</function>\n", "@C"}, step);
    ASSERT_EQ(r.calls.size(), size_t{1});
    ASSERT_EQ(r.content, std::string("see <tool_call>"));
    // 7. JSON-form spelled bodies are not recovered (XML only) and stay text.
    r = run_stream({R"(q <tool_call>{"name":"list_agents","arguments":{}}</tool_call>)"}, step);
    ASSERT_EQ(r.calls.size(), size_t{0});
    // 7b. Prose after `</function>` (no close tag, or before it) is never dropped: the block is
    //     not a clean call, so the whole of it stays text verbatim.
    for (const std::string& text :
         {std::string("<tool_call>\n<function=list_agents>\n</function>\nThen I will summarise."),
          std::string("a <tool_call><function=list_agents></function> and more</tool_call> b")}) {
      r = run_stream({text}, step);
      ASSERT_EQ(r.content, text);
      ASSERT_EQ(r.calls.size(), size_t{0});
    }
  }
  // 8a. Prose after `</function>` is released while streaming, not held until flush().
  {
    ToolCallStreamParser parser(false, true, true, "call_", types, /*token_tags=*/true);
    std::string streamed;
    for (const char* chunk : {"x <tool_call>\n<function=list_agents>\n</function>\n", "Now ",
                              "a long explanation follows."}) {
      streamed += parser.push(chunk).content;
    }
    ASSERT_EQ(streamed, std::string("x <tool_call>\n<function=list_agents>\n</function>\n"
                                    "Now a long explanation follows."));
    ASSERT_EQ(parser.flush().content, std::string(""));
  }
  // 8. Hold-back is bounded: prose that quotes the tag reaches the client before flush() as soon
  //    as it can no longer become `<function=DECLARED>`.
  {
    ToolCallStreamParser parser(false, true, true, "call_", types, /*token_tags=*/true);
    std::string streamed;
    for (const char* chunk : {"Use <tool_call>", " then explain ", "it at length. ", "<tool_call>\n<function=",
                              "rm_rf>", " more prose"}) {
      streamed += parser.push(chunk).content;
    }
    ASSERT_EQ(streamed, std::string("Use <tool_call> then explain it at length. "
                                    "<tool_call>\n<function=rm_rf> more prose"));
    ASSERT_EQ(parser.flush().content, std::string(""));
  }
}

ARCJET_TEST(tool_parser_tags_quoted_inside_markdown_code_stay_text) {
  // Deploy #4.2 (2026-12-11): the model quoting the tag ("the literal text `<tool_call>`", a pasted
  // parser test inside a ``` block) must not open a call, in token-tag mode (tag token or spelled
  // text) and in string mode (grammar off). Real calls outside code are unaffected.
  using arcjet::server::StreamTag;
  using arcjet::server::ToolStreamEvent;
  ToolDefinition rd;
  rd.name = "read_file";
  rd.parameters =
      JsonValue::parse(R"({"type":"object","properties":{"path":{"type":"string"}}})").value();
  const auto types = build_tool_param_types({rd});
  const std::string body =
      "\n<function=read_file>\n<parameter=path>\nx.txt\n</parameter>\n</function>\n";

  struct Run {
    std::string content;
    std::vector<ParsedToolCall> calls;
  };
  // "@O" / "@C" entries are tag tokens (token-tag mode) or their text (string mode).
  auto run = [&](const std::vector<std::string>& chunks, bool token_tags, size_t step) {
    ToolCallStreamParser parser(false, true, true, "call_", types, token_tags);
    Run r;
    auto take = [&](ToolStreamEvent ev) {
      r.content += ev.content;
      for (auto& c : ev.tool_calls) r.calls.push_back(std::move(c));
    };
    for (const auto& ch : chunks) {
      if (ch == "@O" || ch == "@C") {
        if (token_tags) {
          take(parser.push_tag(ch == "@O" ? StreamTag::ToolOpen : StreamTag::ToolClose));
        } else {
          take(parser.push(ch == "@O" ? "<tool_call>" : "</tool_call>"));
        }
        continue;
      }
      for (size_t i = 0; i < ch.size(); i += step) take(parser.push(ch.substr(i, step)));
    }
    take(parser.flush());
    return r;
  };

  for (bool token_tags : {true, false}) {
    for (size_t step : {size_t{1}, size_t{4}, size_t{1000}}) {
      // 1. Inline-quoted tag, then a real call after the span closed.
      Run r = run({"In the Qwen format, the literal text `", "@O", "` opens a call. Now: ", "@O",
                   body, "@C"},
                  token_tags, step);
      ASSERT_EQ(r.content,
                std::string("In the Qwen format, the literal text `<tool_call>` opens a call. Now: "));
      ASSERT_EQ(r.calls.size(), size_t{1});
      ASSERT_EQ(r.calls[0].name, std::string("read_file"));

      // 2. A complete call to a declared tool inside a ``` fence is quoted code, not a call.
      const std::string fenced_head = "Example:\n```xml\n";
      const std::string fenced_tail = "\n```\nThat is the whole format.";
      r = run({fenced_head, "@O", body, "@C", fenced_tail}, token_tags, step);
      ASSERT_EQ(r.content, fenced_head + "<tool_call>" + body + "</tool_call>" + fenced_tail);
      ASSERT_EQ(r.calls.size(), size_t{0});

      // 3. After the fence closed, a real call works again.
      r = run({"```\ncode\n```\n", "@O", body, "@C"}, token_tags, step);
      ASSERT_EQ(r.content, std::string("```\ncode\n```\n"));
      ASSERT_EQ(r.calls.size(), size_t{1});

      // 4. A stray backtick on an earlier line does not swallow a later call.
      r = run({"It's a `x thing\nok ", "@O", body, "@C"}, token_tags, step);
      ASSERT_EQ(r.content, std::string("It's a `x thing\nok "));
      ASSERT_EQ(r.calls.size(), size_t{1});

      // 4b. A quoted `<think>` tag (token or text) is text, not the start of reasoning.
      if (token_tags) {
        ToolCallStreamParser p(false, true, true, "call_", types, true);
        std::string content, reasoning;
        auto t = [&](ToolStreamEvent ev) {
          content += ev.content;
          reasoning += ev.reasoning_content;
        };
        t(p.push("Reasoning goes in `"));
        t(p.push_tag(StreamTag::ThinkOpen));
        t(p.push("` blocks."));
        t(p.flush());
        ASSERT_EQ(content, std::string("Reasoning goes in `<think>` blocks."));
        ASSERT_EQ(reasoning, std::string(""));
      }
      r = run({"Reasoning goes in `<think>` blocks."}, token_tags, step);
      ASSERT_EQ(r.content, std::string("Reasoning goes in `<think>` blocks."));

      // 5. The same fenced call spelled with ordinary text (a pasted parser test) stays text.
      const std::string spelled = fenced_head + "<tool_call>" + body + "</tool_call>" + fenced_tail;
      r = run({spelled}, token_tags, step);
      ASSERT_EQ(r.content, spelled);
      ASSERT_EQ(r.calls.size(), size_t{0});
    }
  }
}

ARCJET_TEST(t50_incremental_tool_call_delta_streaming_and_13byte_sliding_tail) {
  using arcjet::server::StreamTag;
  using arcjet::server::ToolCallStreamParser;
  using arcjet::server::ToolStreamEvent;

  ToolCallStreamParser parser(/*starts_in_think=*/false, /*split_thinking=*/false,
                              /*parse_tools=*/true, "call_", {}, /*token_tags=*/false,
                              /*incremental_tool_deltas=*/true);

  std::vector<ToolStreamEvent> evs;
  auto take = [&](ToolStreamEvent ev) { evs.push_back(std::move(ev)); };

  // Feed `<tool_call>\n<function=Edit>\n` -> immediately starts tool call before any parameters!
  take(parser.push("<tool_call>\n<function=Edit>\n"));
  bool saw_start = false;
  std::string started_name;
  for (const auto& e : evs) {
    if (e.tool_call_started) {
      saw_start = true;
      started_name = e.started_call_name;
    }
  }
  ASSERT_TRUE(saw_start);
  ASSERT_EQ(started_name, std::string("Edit"));

  // Now feed two parameters (`file_path` and `new_string`) 1 byte at a time so `\n</parameter>` and
  // `</function>\n</tool_call>` straddle chunk boundaries! Must emit partial_json incrementally BEFORE close,
  // and NEVER leak XML tag characters from `\n</parameter>` or `</function>\n</tool_call>`.
  const std::string rest =
      "<parameter=file_path>\nsrc/foo.cpp\n</parameter>\n"
      "<parameter=new_string>\nline 1 \"quoted\"\n\\line2\n</parameter>\n"
      "</function>\n</tool_call>";

  std::string assembled_json;
  size_t incremental_delta_chunks = 0;
  bool completed_seen = false;
  arcjet::server::ParsedToolCall final_call;

  for (size_t i = 0; i < rest.size(); ++i) {
    auto ev = parser.push(std::string_view(&rest[i], 1));
    if (!ev.tool_args_delta.empty()) {
      ++incremental_delta_chunks;
      // Record deltas that arrived BEFORE </function> began!
      ASSERT_TRUE(ev.tool_args_delta.find("</parameter") == std::string::npos);
      ASSERT_TRUE(ev.tool_args_delta.find("</function") == std::string::npos);
      ASSERT_TRUE(ev.tool_args_delta.find("</tool_call") == std::string::npos);
      assembled_json += ev.tool_args_delta;
    }
    if (!ev.tool_calls.empty()) {
      completed_seen = true;
      final_call = ev.tool_calls[0];
    }
  }
  {
    auto ev = parser.flush();
    assembled_json += ev.tool_args_delta;
    if (!ev.tool_calls.empty()) {
      completed_seen = true;
      final_call = ev.tool_calls[0];
    }
  }

  ASSERT_TRUE(completed_seen);
  ASSERT_TRUE(incremental_delta_chunks >= size_t(10));  // streamed incrementally, not buffered at end!
  auto parsed_inc = arcjet::server::JsonValue::parse(assembled_json);
  ASSERT_TRUE(parsed_inc.ok());
  auto parsed_fin = arcjet::server::JsonValue::parse(final_call.arguments_json);
  ASSERT_TRUE(parsed_fin.ok());
  ASSERT_EQ(parsed_inc.value().find("file_path")->as_string(), std::string("src/foo.cpp"));
  ASSERT_EQ(parsed_inc.value().find("new_string")->as_string(),
            std::string("line 1 \"quoted\"\n\\line2"));
  ASSERT_EQ(parsed_fin.value().find("new_string")->as_string(),
            std::string("line 1 \"quoted\"\n\\line2"));
}

ARCJET_TEST(t50_multi_call_chunk_boundary_and_malformed_reset) {
  using arcjet::server::ToolCallStreamParser;
  using arcjet::server::ToolDeltaItem;

  // 1. One chunk spanning `</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=Write>...`
  //    must emit ordered `tool_events` for BOTH calls without clobbering index/args.
  ToolCallStreamParser parser(false, false, true, "call_", {}, /*token_tags=*/false, true);
  auto e1 = parser.push("<tool_call>\n<function=Read>\n<parameter=path>\na.txt\n");
  ASSERT_EQ(e1.tool_events.size() >= size_t{2}, true);
  ASSERT_EQ(e1.tool_events[0].kind, ToolDeltaItem::Kind::Start);
  ASSERT_EQ(e1.tool_events[0].call_name, std::string("Read"));

  auto e2 = parser.push(
      "</parameter>\n</function>\n</tool_call>\n"
      "<tool_call>\n<function=Write>\n<parameter=code>\nconst char* s = \"</function>\";\n");
  bool saw_fin0 = false;
  bool saw_start1 = false;
  std::string args0_tail;
  std::string args1_head;
  for (const auto& item : e2.tool_events) {
    if (item.kind == ToolDeltaItem::Kind::ArgsDelta && item.call_index == 0) {
      args0_tail += item.args_delta;
    } else if (item.kind == ToolDeltaItem::Kind::Finish && item.call_index == 0) {
      saw_fin0 = item.has_call;
    } else if (item.kind == ToolDeltaItem::Kind::Start && item.call_index == 1) {
      saw_start1 = (item.call_name == "Write");
    } else if (item.kind == ToolDeltaItem::Kind::ArgsDelta && item.call_index == 1) {
      args1_head += item.args_delta;
    }
  }
  ASSERT_TRUE(saw_fin0);
  ASSERT_TRUE(saw_start1);
  ASSERT_TRUE(args0_tail.find("}") != std::string::npos);

  // 2. Literal `</function>` inside code parameter value did NOT close ToolB prematurely!
  auto e3 = parser.push("</parameter>\n</function>\n</tool_call>");
  ASSERT_EQ(e3.tool_calls.size(), size_t{1});
  ASSERT_EQ(e3.tool_calls[0].name, std::string("Write"));
  auto p_b = arcjet::server::JsonValue::parse(e3.tool_calls[0].arguments_json);
  ASSERT_TRUE(p_b.ok());
  ASSERT_EQ(p_b.value().find("code")->as_string(),
            std::string("const char* s = \"</function>\";"));

  // 3. Truncated/malformed XML resets state cleanly (`Finish` with `has_call == false`)
  ToolCallStreamParser bad(false, false, true, "call_", {}, /*token_tags=*/false, true);
  auto b1 = bad.push("<tool_call>\n<function=Edit>\n<parameter=p>\npartial");
  ASSERT_TRUE(b1.tool_call_started);
  auto b2 = bad.flush();
  bool saw_abort_finish = false;
  for (const auto& item : b2.tool_events) {
    if (item.kind == ToolDeltaItem::Kind::Finish && !item.has_call) saw_abort_finish = true;
  }
  ASSERT_TRUE(saw_abort_finish);
  ASSERT_TRUE(b2.tool_calls.empty());
  auto after = bad.push("Normal text after malformed call.");
  ASSERT_EQ(after.content, std::string("Normal text after malformed call."));
}

ARCJET_TEST(v19_t01_280_parser_handles_hybrid_invoke_across_token_tag_and_string_modes) {
  using arcjet::server::StreamTag;
  using arcjet::server::ToolStreamEvent;

  ToolDefinition rd;
  rd.name = "Read";
  rd.parameters = JsonValue::parse(R"({
    "type": "object",
    "properties": {
      "file_path": {"type": "string"},
      "offset": {"type": "integer"},
      "limit": {"type": "integer"}
    },
    "required": ["file_path"]
  })").value();
  ToolDefinition gr;
  gr.name = "Grep";
  gr.parameters = JsonValue::parse(R"({
    "type": "object",
    "properties": {
      "include": {"type": "string"},
      "path": {"type": "string"},
      "pattern": {"type": "string"}
    }
  })").value();
  ToolDefinition wr;
  wr.name = "Write";
  wr.parameters = JsonValue::parse(R"({
    "type": "object",
    "properties": {"content": {"type": "string"}}
  })").value();
  const auto types = build_tool_param_types({rd, gr, wr});

  struct Run {
    std::string content;
    std::vector<ParsedToolCall> calls;
  };
  auto run_chunks = [&](const std::vector<std::string>& chunks, bool token_tags, size_t step) {
    ToolCallStreamParser parser(false, true, true, "toolu_", types, token_tags);
    Run r;
    auto take = [&](ToolStreamEvent ev) {
      r.content += ev.content;
      for (auto& c : ev.tool_calls) r.calls.push_back(std::move(c));
    };
    for (const auto& ch : chunks) {
      if (ch == "@O" || ch == "@C") {
        if (token_tags) {
          take(parser.push_tag(ch == "@O" ? StreamTag::ToolOpen : StreamTag::ToolClose));
        } else {
          take(parser.push(ch == "@O" ? "<tool_call>" : "</tool_call>"));
        }
        continue;
      }
      for (size_t i = 0; i < ch.size(); i += step) {
        take(parser.push(std::string_view(ch).substr(i, step)));
      }
    }
    take(parser.flush());
    return r;
  };

  for (bool token_tags : {true, false}) {
    for (size_t step : {size_t{1}, size_t{3}, size_t{1000}}) {
      // 1. Exact #280 transcript: 2 normal <tool_call>s + 3rd hybrid <invoke name="Read">...</function>\n</tool_call>
      auto r = run_chunks(
          {"@O",
           "\n<function=Read>\n<parameter=file_path>\nsrc/seg2.h\n</parameter>\n<parameter=offset>\n37\n</parameter>\n</function>\n",
           "@C",
           "@O",
           "\n<function=Read>\n<parameter=file_path>\nsrc/seg4.h\n</parameter>\n<parameter=offset>\n73\n</parameter>\n</function>\n",
           "@C",
           "\n<invoke name=\"Read\">\n<parameter=file_path>\nsrc/seg3.h\n</parameter>\n"
           "<parameter=offset>\n55\n</parameter>\n<parameter=limit>\n18\n</parameter>\n</function>\n",
           "@C"},
          token_tags, step);
      ASSERT_TRUE(r.content.find("<invoke") == std::string::npos);
      ASSERT_TRUE(r.content.find("</function>") == std::string::npos);
      ASSERT_TRUE(r.content.find("</tool_call>") == std::string::npos);
      ASSERT_EQ(r.calls.size(), size_t{3});
      ASSERT_EQ(r.calls[2].name, std::string("Read"));
      ASSERT_EQ(r.calls[2].arguments_json,
                std::string(R"({"file_path":"src/seg3.h","offset":55,"limit":18})"));

      // 2. Exact #297/#303/#316 transcript: bare <invoke name="Grep">...</function> at EOF without </tool_call>
      r = run_chunks(
          {"\n<invoke name=\"Grep\">\n<parameter=include>\nsegment_*.h\n</parameter>\n"
           "<parameter=path>\nsrc/deltanet_32k_mod_c\n</parameter>\n"
           "<parameter=pattern>\nkCapacityRows\\s*=\\s*\\d+u\n</parameter>\n</function>"},
          token_tags, step);
      ASSERT_TRUE(r.content.find("<invoke") == std::string::npos);
      ASSERT_TRUE(r.content.find("</function>") == std::string::npos);
      ASSERT_EQ(r.calls.size(), size_t{1});
      ASSERT_EQ(r.calls[0].name, std::string("Grep"));

      // 3. Claude-style <invoke name="Read"><parameter name="file_path">...</parameter></invoke>
      r = run_chunks(
          {"<invoke name=\"Read\">\n<parameter name=\"file_path\">\nCLAUDE.md\n</parameter>\n"
           "<parameter name=\"limit\">\n40\n</parameter>\n</invoke>\n",
           "@C"},
          token_tags, step);
      ASSERT_EQ(r.content, std::string(""));
      ASSERT_EQ(r.calls.size(), size_t{1});
      ASSERT_EQ(r.calls[0].name, std::string("Read"));
      ASSERT_EQ(r.calls[0].arguments_json,
                std::string(R"({"file_path":"CLAUDE.md","limit":40})"));

      // 4. Quoted <invoke> inside Markdown code fence stays verbatim text
      const std::string fenced =
          "Example:\n```xml\n<invoke name=\"Read\">\n<parameter=file_path>\na.h\n</parameter>\n</function>\n```\n";
      r = run_chunks({fenced}, token_tags, step);
      ASSERT_EQ(r.content, fenced);
      ASSERT_EQ(r.calls.size(), size_t{0});

      // 5. Bare <invoke> whose parameter value holds an unmatched ``` fence does NOT poison a following @O call
      r = run_chunks(
          {"<invoke name=\"Write\">\n<parameter=content>\n```cpp\nunclosed\n</parameter>\n</function>\n",
           "@C",
           "@O",
           "\n<function=Read>\n<parameter=file_path>\nafter.h\n</parameter>\n</function>\n",
           "@C"},
          token_tags, step);
      ASSERT_EQ(r.calls.size(), size_t{2});
      ASSERT_EQ(r.calls[0].name, std::string("Write"));
      ASSERT_EQ(r.calls[1].name, std::string("Read"));
    }
  }

  // 6. Prose `<invoke id="1">`, `<invoke is ...`, and undeclared `<invoke name="rm_rf">` across BOTH
  //    token_tags=true AND token_tags=false (and arbitrary chunk sizes) stay verbatim text without truncation!
  for (bool token_tags : {true, false}) {
    for (size_t step : {size_t{1}, size_t{3}, size_t{1000}}) {
      const std::string p1 = "Note: <invoke id=\"1\"> is plain XML prose.";
      auto r1 = run_chunks({p1}, token_tags, step);
      ASSERT_EQ(r1.content, p1);
      ASSERT_EQ(r1.calls.size(), size_t{0});

      const std::string p2 = "Note: <invoke name=\"rm_rf\"> is not a declared tool.";
      auto r2 = run_chunks({p2}, token_tags, step);
      ASSERT_EQ(r2.content, p2);
      ASSERT_EQ(r2.calls.size(), size_t{0});

      auto r3 = run_chunks(
          {"Note: <invoke is a word, then real call: ",
           "@O",
           "\n<function=Read>\n<parameter=file_path>\nok.h\n</parameter>\n</function>\n",
           "@C"},
          token_tags, step);
      ASSERT_EQ(r3.content, std::string("Note: <invoke is a word, then real call: "));
      ASSERT_EQ(r3.calls.size(), size_t{1});
      ASSERT_EQ(r3.calls[0].name, std::string("Read"));
    }
  }
}

namespace {
struct ThinkSplit {
  std::string reasoning;
  std::string content;
  uint32_t quoted_closes = 0u;
};
ThinkSplit split_think(std::string_view text, size_t chunk) {
  ToolCallStreamParser parser(/*starts_in_think=*/true, /*split_thinking=*/true,
                              /*parse_tools=*/false);
  ThinkSplit out;
  for (size_t i = 0; i < text.size(); i += chunk) {
    auto ev = parser.push(text.substr(i, chunk));
    out.reasoning += ev.reasoning_content;
    out.content += ev.content;
  }
  auto tail = parser.flush();
  out.reasoning += tail.reasoning_content;
  out.content += tail.content;
  out.quoted_closes = parser.quoted_think_closes();
  return out;
}
}  // namespace

// v2.0 T04 (#211): live raw output showed the reasoning cut at a `</think>` the model was quoting,
// with the rest of the reasoning delivered as the answer.
ARCJET_TEST(tool_parser_quoted_think_close_in_reasoning_does_not_end_thinking) {
  struct Case {
    std::string text, reasoning, content;
    uint32_t quoted;
  };
  const std::vector<Case> cases = {
      // Quoted in a one- or two-backtick span, alone or as the end of a longer span.
      {"a literal `</think>` inside reasoning.\nDone.</think>\n\nANSWER",
       "a literal `</think>` inside reasoning.\nDone.", "\n\nANSWER", 1u},
      {"use ``</think>`` or (`</think>`) here</think>ok", "use ``</think>`` or (`</think>`) here",
       "ok", 2u},
      // Earlier unmatched runs on the line do not switch the check off.
      {"a ``` fence and `</think>` then</think>ok", "a ``` fence and `</think>` then", "ok", 1u},
      {"an empty `` pair and `</think>` then</think>ok", "an empty `` pair and `</think>` then", "ok",
       1u},
      // Not directly after the opening run: never risk the answer, even if some reasoning leaks.
      {"say `foo</think>`bar` is the answer", "say `foo", "`bar` is the answer", 0u},
      // A quoted pair, empty or not, but only when the pair itself opens the span.
      {"see `<think></think>` and ``<think>x y</think>`` ok</think>A",
       "see `<think></think>` and ``<think>x y</think>`` ok", "A", 2u},
      {"see `<think>x</think> ok", "see `<think>x", " ok", 0u},
      {"see `<think>\nx</think>`y`", "see `<think>\nx", "`y`", 0u},
      {"see `<thinks>x</think>`y`", "see `<thinks>x", "`y`", 0u},
      // Spans of different lengths on one line pair up as Markdown does.
      {"write `` ` `` or `ls *`</think>`ls -a` then", "write `` ` `` or `ls *`", "`ls -a` then", 0u},
      {"so `foo`</think>`bar` is the answer", "so `foo`", "`bar` is the answer", 0u},
      {"so `foo `</think>`bar`", "so `foo `", "`bar`", 0u},
      {"``a`b`` `foo`</think>`bar`", "``a`b`` `foo`", "`bar`", 0u},
      // Real closes: never delayed past the next character, never swallowed.
      {"plain</think>`code` first", "plain", "`code` first", 0u},
      {"a `span` closed</think>`x`", "a `span` closed", "`x`", 0u},
      {"stray ` backtick</think>\n\nUse `x` now", "stray ` backtick", "\n\nUse `x` now", 0u},
      {"stray ` backtick</think>Use `x` now", "stray ` backtick", "Use `x` now", 0u},
      {"stray ` backtick</think>```cpp\nint x;\n```", "stray ` backtick", "```cpp\nint x;\n```", 0u},
      {"stray ` on an old line\nend</think>`x`", "stray ` on an old line\nend", "`x`", 0u},
      {"open fence\n```\ncode</think>\nANSWER", "open fence\n```\ncode", "\nANSWER", 0u},
      // End of stream right after the tag is a close; after the closing backtick it is a quotation.
      {"cut `</think>", "cut `", "", 0u},
      {"cut `</think>`", "cut `</think>`", "", 1u},
  };
  for (const auto& c : cases) {
    for (size_t chunk : {size_t{1}, size_t{3}, size_t{8}, c.text.size()}) {
      const auto got = split_think(c.text, chunk);
      ASSERT_EQ(got.reasoning, c.reasoning);
      ASSERT_EQ(got.content, c.content);
      ASSERT_EQ(got.quoted_closes, c.quoted);
    }
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
