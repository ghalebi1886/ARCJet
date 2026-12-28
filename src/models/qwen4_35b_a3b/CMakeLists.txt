add_library(arcjet_qwen4 STATIC
  weights.cpp
  qwen4_kv_quant.cpp
  state.cpp
  decode_graph.cpp
  prompt_lookup.cpp
  copy_block.cpp
  constrained_select.cpp
  dflash2_config.cpp
  dflash2_seam.cpp
  dflash2_weights.cpp
  dflash2_reference.cpp
  dflash2_gpu.cpp
  ngram_cascade.cpp
  eagle3_cpu_drafter.cpp
  mtp_runner.cpp
  mtp_copy_block.cpp
  roofline.cpp
  runner.cpp
  runner_slots.cpp
)

target_include_directories(arcjet_qwen4
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${CMAKE_BINARY_DIR}/generated"
)

# Ticket 16: content revision of the engine sources, part of the SSD prefix-cache numerics_rev.
add_custom_target(arcjet_source_rev ALL
  COMMAND "${CMAKE_COMMAND}" -DSRC_ROOT=${CMAKE_SOURCE_DIR}
          -DOUT=${CMAKE_BINARY_DIR}/generated/arcjet_source_rev.h
          -P "${CMAKE_SOURCE_DIR}/cmake/ArcjetSourceRev.cmake"
  BYPRODUCTS "${CMAKE_BINARY_DIR}/generated/arcjet_source_rev.h"
  COMMENT "Hashing engine sources for the SSD cache numerics_rev"
  VERBATIM)
add_dependencies(arcjet_qwen4 arcjet_source_rev)

target_link_libraries(arcjet_qwen4
  PUBLIC
    arcjet_headers
    arcjet_format_io
    arcjet_vision  # V08: slot / checkpoint / paged-radix keys know the images
    arcjet_runtime
    arcjet_cmdlist
    arcjet_engram_prefetch
    arcjet_kvdisk
    arcjet_xe_kernels
    arcjet_parity
    arcjet_cpu_ops  # Ticket 13: load-time W8_XE -> W4_XE draft-head requant
    arcjet_vision  # V05: row copies and 3-axis rope angles of picture requests
)

add_executable(arcjet-run
  main_run.cpp
  prefill_bench.cpp
  # V05: --prompt tokenizes with the project's own BPE tokenizer (compiled in, not modified).
  "${CMAKE_SOURCE_DIR}/src/server/tokenizer.cpp"
  "${CMAKE_SOURCE_DIR}/src/server/json.cpp"
)

target_include_directories(arcjet-run PRIVATE "${CMAKE_SOURCE_DIR}/src/server")

target_link_libraries(arcjet-run
  PRIVATE
    arcjet_qwen4
    arcjet_parity
)
