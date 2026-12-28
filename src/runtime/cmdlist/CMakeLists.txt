arcjet_compile_cl_aot(
  TARGET arcjet_cmdlist_cl_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/cmdlist_sync.cl"
)

add_library(arcjet_cmdlist STATIC
  hugepage.cpp
  prerecorded_cmdlist.cpp
)

add_dependencies(arcjet_cmdlist arcjet_cmdlist_cl_aot)

target_include_directories(arcjet_cmdlist
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(arcjet_cmdlist
  PUBLIC arcjet_runtime
)
