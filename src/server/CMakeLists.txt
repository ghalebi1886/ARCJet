find_package(Threads REQUIRED)

add_library(arcjet_server_lib STATIC
  json.cpp
  tokenizer.cpp
  chat_template.cpp
  picture_parts.cpp
  video_parts.cpp
  tool_parser.cpp
  tool_grammar.cpp
  sampler.cpp
  prefix_match.cpp
  prefill_keepalive.cpp
  engine_scheduler.cpp
  mock_engine.cpp
  model_registry.cpp
  model_manager.cpp
  http_server.cpp
)
target_include_directories(arcjet_server_lib PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(arcjet_server_lib PUBLIC arcjet_headers Threads::Threads arcjet_vision)

add_executable(arcjet-server main_server.cpp)
target_link_libraries(arcjet-server PRIVATE arcjet_server_lib)

if(TARGET arcjet_qwen4)
  target_link_libraries(arcjet-server PRIVATE arcjet_qwen4)
  target_compile_definitions(arcjet-server PRIVATE ARCJET_HAS_QWEN4_ENGINE=1)
  # Ticket 32a: real-model fork + teacher-forced check for conversation slots.
  add_executable(arcjet-slot-check slot_check_main.cpp)
  target_link_libraries(arcjet-slot-check PRIVATE arcjet_server_lib arcjet_qwen4)
  # Ticket 32b review: teacher-forced near-tie check of two answers to the same prompt.
  add_executable(arcjet-teacher-check teacher_check_main.cpp)
  target_link_libraries(arcjet-teacher-check PRIVATE arcjet_server_lib arcjet_qwen4)
  # Ticket 32c: batched decode across conversations -- step cost and row-vs-alone check on the real model.
  add_executable(arcjet-batch-probe batch_probe_main.cpp)
  target_link_libraries(arcjet-batch-probe PRIVATE arcjet_server_lib arcjet_qwen4)
endif()
