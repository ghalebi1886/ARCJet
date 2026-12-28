add_executable(test_server_json test_json.cpp)
target_include_directories(test_server_json PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_json PRIVATE arcjet_server_lib)
add_test(NAME server.json COMMAND test_server_json)

add_executable(test_server_tokenizer test_tokenizer.cpp)
target_include_directories(test_server_tokenizer PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_tokenizer PRIVATE arcjet_server_lib)
add_test(NAME server.tokenizer COMMAND test_server_tokenizer)

add_executable(test_server_chat_template test_chat_template.cpp)
target_include_directories(test_server_chat_template PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_chat_template PRIVATE arcjet_server_lib)
add_test(NAME server.chat_template COMMAND test_server_chat_template)

# T08: prompts equal the model's own encoder (token ids: skipped without the real tokenizer file).
add_executable(test_server_official_prompt test_official_prompt.cpp)
target_include_directories(test_server_official_prompt PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_compile_definitions(test_server_official_prompt PRIVATE ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(test_server_official_prompt PRIVATE arcjet_server_lib)
add_test(NAME server.official_prompt COMMAND test_server_official_prompt)
set_tests_properties(server.official_prompt PROPERTIES SKIP_RETURN_CODE 77)

add_executable(test_server_tool_parser test_tool_parser.cpp)
target_include_directories(test_server_tool_parser PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_tool_parser PRIVATE arcjet_server_lib)
add_test(NAME server.tool_parser COMMAND test_server_tool_parser)

add_executable(test_server_sampler test_sampler.cpp)
target_include_directories(test_server_sampler PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_sampler PRIVATE arcjet_server_lib)
add_test(NAME server.sampler COMMAND test_server_sampler)

add_executable(test_server_http test_http_server.cpp)
target_include_directories(test_server_http PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_http PRIVATE arcjet_server_lib)
add_test(NAME server.http COMMAND test_server_http)

add_executable(test_server_empty_answer test_empty_answer.cpp)
target_include_directories(test_server_empty_answer PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_empty_answer PRIVATE arcjet_server_lib)
add_test(NAME server.empty_answer COMMAND test_server_empty_answer)

add_executable(test_server_tool_grammar test_tool_grammar.cpp)
target_include_directories(test_server_tool_grammar PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_tool_grammar PRIVATE arcjet_server_lib)
add_test(NAME server.tool_grammar COMMAND test_server_tool_grammar)
find_program(ARCJET_PYTHON3 python3)

# Ticket 31: switchable models.
add_executable(test_server_model_registry test_model_registry.cpp)
target_include_directories(test_server_model_registry PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_model_registry PRIVATE arcjet_server_lib)
add_test(NAME server.model_registry COMMAND test_server_model_registry)

# Ticket 32b: the engine scheduler (interleaving requests).
add_executable(test_server_engine_scheduler test_engine_scheduler.cpp)
target_include_directories(test_server_engine_scheduler PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_engine_scheduler PRIVATE arcjet_server_lib)
add_test(NAME server.engine_scheduler COMMAND test_server_engine_scheduler)
add_executable(test_server_twig_batch_policy test_twig_batch_policy.cpp)
target_include_directories(test_server_twig_batch_policy PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_twig_batch_policy PRIVATE arcjet_server_lib)
if(TARGET arcjet_qwen4)
  target_link_libraries(test_server_twig_batch_policy PRIVATE arcjet_qwen4)
  target_compile_definitions(test_server_twig_batch_policy PRIVATE ARCJET_HAS_QWEN4_ENGINE=1)
endif()
add_test(NAME server.twig_batch_policy COMMAND test_server_twig_batch_policy)

add_executable(test_v21_spec_policy test_v21_spec_policy.cpp)
target_include_directories(test_v21_spec_policy PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src"
)
target_link_libraries(test_v21_spec_policy PRIVATE arcjet_server_lib)
if(TARGET arcjet_qwen4)
  target_link_libraries(test_v21_spec_policy PRIVATE arcjet_qwen4)
  target_compile_definitions(test_v21_spec_policy PRIVATE ARCJET_HAS_QWEN4_ENGINE=1)
endif()
add_test(NAME server.v21_spec_policy COMMAND test_v21_spec_policy)
add_executable(test_server_interleave test_server_interleave.cpp)
target_include_directories(test_server_interleave PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_interleave PRIVATE arcjet_server_lib)
add_test(NAME server.interleave COMMAND test_server_interleave)

add_executable(test_server_fifo_mutex test_fifo_mutex.cpp)
target_include_directories(test_server_fifo_mutex PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_fifo_mutex PRIVATE arcjet_server_lib)
add_test(NAME server.fifo_mutex COMMAND test_server_fifo_mutex)

add_executable(test_server_model_manager test_model_manager.cpp)
target_include_directories(test_server_model_manager PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_model_manager PRIVATE arcjet_server_lib)
add_test(NAME server.model_manager COMMAND test_server_model_manager)

add_executable(test_server_model_switch test_model_switch.cpp)
target_include_directories(test_server_model_switch PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_model_switch PRIVATE arcjet_server_lib)
add_test(NAME server.model_switch COMMAND test_server_model_switch)

# The binary itself: --model-alias, ARCJET_MODEL_ALIASES, /v1/models, a swap, bad configuration.
add_test(NAME server.model_switch_cli
  COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_model_switch_cli.sh" $<TARGET_FILE:arcjet-server>)

add_executable(test_server_claude_code_compat test_claude_code_compat.cpp)
target_include_directories(test_server_claude_code_compat PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_claude_code_compat PRIVATE arcjet_server_lib)
add_test(NAME server.claude_code_compat COMMAND test_server_claude_code_compat)

add_executable(test_server_prefill_keepalive test_prefill_keepalive.cpp)
target_include_directories(test_server_prefill_keepalive PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_prefill_keepalive PRIVATE arcjet_server_lib)
add_test(NAME server.prefill_keepalive COMMAND test_server_prefill_keepalive)

add_executable(test_server_prefix_match test_prefix_match.cpp)
target_include_directories(test_server_prefix_match PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_prefix_match PRIVATE arcjet_server_lib)
add_test(NAME server.prefix_match COMMAND test_server_prefix_match)

# Ticket 24: the same Claude-Code-shaped replay the NAS run points at the real engine, here against
# the deterministic scripted mock (skips with 77 when python3 is missing), plus guard tests for the
# NAS runner script (it must refuse unsafe work dirs / ports / containers before any SSH).
add_test(NAME server.claude_code_replay_mock
  COMMAND bash "${CMAKE_SOURCE_DIR}/tests/compat/run_replay_against_mock.sh"
          "$<TARGET_FILE:arcjet-server>"
          "${CMAKE_SOURCE_DIR}/tests/compat/claude_code_replay.py"
          "${CMAKE_SOURCE_DIR}/tests/compat/mock_replay_script.txt")
set_tests_properties(server.claude_code_replay_mock PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

# Same checker in the mode the NAS run uses against the real engine (larger budgets, soft thinking run).
add_test(NAME server.claude_code_replay_mock_real_mode
  COMMAND bash "${CMAKE_SOURCE_DIR}/tests/compat/run_replay_against_mock.sh"
          "$<TARGET_FILE:arcjet-server>"
          "${CMAKE_SOURCE_DIR}/tests/compat/claude_code_replay.py"
          "${CMAKE_SOURCE_DIR}/tests/compat/mock_replay_script_realmode.txt" real)
set_tests_properties(server.claude_code_replay_mock_real_mode PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

# The same two replays with every prefill slowed down (1 s) and a 200 ms keepalive interval: every streaming request is
# committed early, so the shape checks run on the byte stream a cold prompt gets on the NAS (head, pings, then message_start;
# repeated role chunks on OpenAI). The replay also asserts that the keepalive really engaged.
add_test(NAME server.claude_code_replay_mock_slow_prefill
  COMMAND ${CMAKE_COMMAND} -E env "REPLAY_SERVER_ARGS=--mock-prefill-ms 1000 --keepalive-ms 200"
          bash "${CMAKE_SOURCE_DIR}/tests/compat/run_replay_against_mock.sh"
          "$<TARGET_FILE:arcjet-server>"
          "${CMAKE_SOURCE_DIR}/tests/compat/claude_code_replay.py"
          "${CMAKE_SOURCE_DIR}/tests/compat/mock_replay_script.txt")
set_tests_properties(server.claude_code_replay_mock_slow_prefill PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME server.claude_code_replay_mock_real_mode_slow_prefill
  COMMAND ${CMAKE_COMMAND} -E env "REPLAY_SERVER_ARGS=--mock-prefill-ms 1000 --keepalive-ms 200"
          bash "${CMAKE_SOURCE_DIR}/tests/compat/run_replay_against_mock.sh"
          "$<TARGET_FILE:arcjet-server>"
          "${CMAKE_SOURCE_DIR}/tests/compat/claude_code_replay.py"
          "${CMAKE_SOURCE_DIR}/tests/compat/mock_replay_script_realmode.txt" real)
set_tests_properties(server.claude_code_replay_mock_real_mode_slow_prefill PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

# Ticket 02 (v1.6): turn-boundary planning, burst EMA accuracy, non-blocking scheduler I/O,
# /health TTFT phase breakdown, and the io_uring seccomp profile.
add_executable(test_v16_turn_scheduler test_v16_turn_scheduler.cpp)
target_include_directories(test_v16_turn_scheduler PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_compile_definitions(test_v16_turn_scheduler PRIVATE ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(test_v16_turn_scheduler PRIVATE arcjet_server_lib)
if(TARGET arcjet_qwen4)
  target_link_libraries(test_v16_turn_scheduler PRIVATE arcjet_qwen4)
  target_compile_definitions(test_v16_turn_scheduler PRIVATE ARCJET_HAS_QWEN4_ENGINE=1)
endif()
add_test(NAME server.v16_turn_scheduler COMMAND test_v16_turn_scheduler)

# Ticket 04 (v1.7): multi-agent batch policy, rebuild-free TwigBatchPlanner, 3-way scheduler,
# fairness, and /health telemetry.
add_executable(test_v17_multiagent_batch_policy test_v17_multiagent_batch_policy.cpp)
target_include_directories(test_v17_multiagent_batch_policy PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v17_multiagent_batch_policy PRIVATE arcjet_server_lib)
add_test(NAME server.v17_multiagent_batch_policy COMMAND test_v17_multiagent_batch_policy)

# Ticket 07 (v1.8): KV-pool 809,088..819,200 boundary guard, speculative M=16 headroom,
# <think>/<tool_call> SSE burst & StopStringFilter stability, and deterministic anti-loop detector.
add_executable(test_tool_and_think_stability test_tool_and_think_stability.cpp)
target_include_directories(test_tool_and_think_stability PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/models/qwen4_35b_a3b"
)
target_link_libraries(test_tool_and_think_stability PRIVATE arcjet_server_lib)
add_test(NAME server.tool_and_think_stability COMMAND test_tool_and_think_stability)

if(ARCJET_PYTHON3)
  add_test(NAME server.v18_tool_and_loop_gate_selftest
    COMMAND "${ARCJET_PYTHON3}" -B -I "${CMAKE_SOURCE_DIR}/scripts/tool-and-loop-gate.py" --self-test)
  add_test(NAME server.v18_extreme_400_tool_loop_detector
    COMMAND "${ARCJET_PYTHON3}" -B -I "${CMAKE_SOURCE_DIR}/tests/test_extreme_400_tool_loop_detector.py")
  add_test(NAME server.v18_extreme_400_tool_loop_selftest
    COMMAND "${ARCJET_PYTHON3}" -B -I "${CMAKE_SOURCE_DIR}/scripts/extreme-400-tool-loop-test.py" --self-test)
endif()

# V07: pictures in chat requests. The golden file holds what text-only requests send to the engine.
add_executable(test_server_text_prompt_golden test_text_prompt_golden.cpp)
target_include_directories(test_server_text_prompt_golden PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_compile_definitions(test_server_text_prompt_golden PRIVATE ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(test_server_text_prompt_golden PRIVATE arcjet_server_lib)
add_test(NAME server.text_prompt_golden COMMAND test_server_text_prompt_golden)

add_executable(test_server_picture_requests test_picture_requests.cpp)
target_include_directories(test_server_picture_requests PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_picture_requests PRIVATE arcjet_server_lib)
add_test(NAME server.picture_requests COMMAND test_server_picture_requests)
add_test(NAME server.picture_requests_old_prompt COMMAND test_server_picture_requests)
set_tests_properties(server.picture_requests_old_prompt PROPERTIES ENVIRONMENT "ARCJET_OFFICIAL_PROMPT=0")

add_executable(test_server_video_parts test_video_parts.cpp)
target_include_directories(test_server_video_parts PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_compile_definitions(test_server_video_parts PRIVATE ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(test_server_video_parts PRIVATE arcjet_server_lib)
add_test(NAME server.video_parts COMMAND test_server_video_parts)

# 11e: End-to-end video request wiring (OpenAI & Anthropic, mock decoder + encoder + engine).
add_executable(test_server_video_requests test_video_requests.cpp)
target_include_directories(test_server_video_requests PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_server_video_requests PRIVATE arcjet_server_lib)
add_test(NAME server.video_requests COMMAND test_server_video_requests)
add_test(NAME server.video_requests_old_prompt COMMAND test_server_video_requests)
set_tests_properties(server.video_requests_old_prompt PROPERTIES ENVIRONMENT "ARCJET_OFFICIAL_PROMPT=0")

if(TARGET arcjet_qwen4)
  add_executable(test_prefill_bench_spec test_prefill_bench_spec.cpp
    "${CMAKE_SOURCE_DIR}/src/models/qwen4_35b_a3b/prefill_bench.cpp")
  target_link_libraries(test_prefill_bench_spec PRIVATE arcjet_qwen4)
  add_test(NAME server.prefill_bench_spec COMMAND test_prefill_bench_spec)
endif()
