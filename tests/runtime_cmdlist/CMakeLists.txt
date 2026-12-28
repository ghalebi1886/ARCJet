add_executable(test_runtime_cmdlist test_runtime_cmdlist.cpp)
target_include_directories(test_runtime_cmdlist PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_runtime_cmdlist PRIVATE
  arcjet_runtime
  arcjet_cmdlist
)
add_test(NAME runtime_cmdlist.core COMMAND test_runtime_cmdlist)

add_executable(test_ze_arena_pde_repair test_ze_arena_pde_repair.cpp)
target_include_directories(test_ze_arena_pde_repair PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_ze_arena_pde_repair PRIVATE arcjet_runtime)
add_test(NAME runtime_cmdlist.ze_arena_pde_repair COMMAND test_ze_arena_pde_repair)

add_executable(test_prefix_cache test_prefix_cache.cpp)
target_include_directories(test_prefix_cache PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_prefix_cache PRIVATE arcjet_qwen4)
add_test(NAME runtime_cmdlist.prefix_cache COMMAND test_prefix_cache)

if(ARCJET_ENABLE_GPU)
  add_executable(test_decode_graph test_decode_graph.cpp)
  target_include_directories(test_decode_graph PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(test_decode_graph PRIVATE
    arcjet_qwen4
    arcjet_pack_lib
    arcjet_cpu_ops
    arcjet_cmdlist
  )
  add_test(NAME runtime_cmdlist.decode_graph COMMAND test_decode_graph)
endif()

add_executable(test_prefix_disk_cache test_prefix_disk_cache.cpp)
target_include_directories(test_prefix_disk_cache PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_prefix_disk_cache PRIVATE arcjet_kvdisk)
add_test(NAME runtime_cmdlist.prefix_disk_cache COMMAND test_prefix_disk_cache)

add_test(NAME runtime_cmdlist.source_rev
  COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_source_rev.sh"
          "${CMAKE_SOURCE_DIR}/cmake/ArcjetSourceRev.cmake")

# V08 (ADR-0010 section 4): vision-aware cache keys across slots, RAM checkpoints, the paged
# radix, SSD entries and the server lineage tracker.
add_executable(test_vision_cache_keys test_vision_cache_keys.cpp)
target_include_directories(test_vision_cache_keys PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/models/qwen4_35b_a3b"
  "${CMAKE_SOURCE_DIR}/src/vision"
)
target_link_libraries(test_vision_cache_keys PRIVATE
  arcjet_qwen4 arcjet_kvdisk arcjet_server_lib arcjet_vision
)
add_test(NAME runtime_cmdlist.vision_cache_keys COMMAND test_vision_cache_keys)

# Pure host arithmetic behind the SSD verification phases (prefix_plan.h is header-only).
add_executable(test_prefix_plan test_prefix_plan.cpp)
target_include_directories(test_prefix_plan PRIVATE "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/models/qwen4_35b_a3b")
add_test(NAME runtime_cmdlist.prefix_plan COMMAND test_prefix_plan)

# Ticket 31: bounded wait for the driver to hand unloaded-model memory back (header-only policy).
add_executable(test_mem_settle test_mem_settle.cpp)
target_include_directories(test_mem_settle PRIVATE "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/runtime")
add_test(NAME runtime_cmdlist.mem_settle COMMAND test_mem_settle)

# Ticket 31: the real Qwen4 engine's validate_model / unload / failed-load behaviour (no GPU needed).
add_executable(test_engine_unload test_engine_unload.cpp)
target_include_directories(test_engine_unload PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_engine_unload PRIVATE arcjet_qwen4 arcjet_pack_lib)
add_test(NAME runtime_cmdlist.engine_unload COMMAND test_engine_unload)

# Ticket 32a: conversation-slot placement / reuse planning (slot_pool.h is header-only).
add_executable(test_slot_pool test_slot_pool.cpp)
target_include_directories(test_slot_pool PRIVATE "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/models/qwen4_35b_a3b")
target_link_libraries(test_slot_pool PRIVATE arcjet_headers)
add_test(NAME runtime_cmdlist.slot_pool COMMAND test_slot_pool)

# v17 Ticket 03 (C1/C2/C4/C5): prompt-lookup prefix-delta ingest, measured-row-cost adaptive-K
# policy and non-mutating grammar-forced burst extraction. The in-scope production sources are
# compiled straight into this target so it needs neither the GPU nor the engine linkage.
add_executable(test_v17_lookup_spec_policy
  test_v17_lookup_spec_policy.cpp
  "${CMAKE_SOURCE_DIR}/src/models/qwen4_35b_a3b/prompt_lookup.cpp"
  "${CMAKE_SOURCE_DIR}/src/models/qwen4_35b_a3b/constrained_select.cpp"
)
target_include_directories(test_v17_lookup_spec_policy PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/models/qwen4_35b_a3b"
  "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv"
  "${CMAKE_SOURCE_DIR}/src/vision"
)
add_test(NAME runtime_cmdlist.v17_lookup_spec_policy COMMAND test_v17_lookup_spec_policy)

# Track D (T36): Q8g32 KV quantization accuracy, memory math & SSD cache key isolation.
add_executable(test_kv_quant test_kv_quant.cpp)
target_include_directories(test_kv_quant PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_kv_quant PRIVATE arcjet_qwen4)
add_test(NAME runtime_cmdlist.kv_quant COMMAND test_kv_quant)
