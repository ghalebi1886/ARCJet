add_library(arcjet_runtime STATIC
  ze_context.cpp
  ze_module.cpp
  ze_arena.cpp
  launch_profiler.cpp
  pde_census_planner.cpp
  arena_keeper_client.cpp
  cpu_moe_worker.cpp
)

target_include_directories(arcjet_runtime
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(arcjet_runtime
  PUBLIC arcjet_headers
)

if(ARCJET_ENABLE_GPU)
  target_compile_definitions(arcjet_runtime PUBLIC
    ARCJET_ENABLE_GPU=1
    ARCJET_DEFAULT_XE_BIN_DIR="${CMAKE_BINARY_DIR}/xe_bins"
  )
  target_link_libraries(arcjet_runtime PUBLIC "${ARCJET_ZE_LOADER_LIBRARY}")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engram/CMakeLists.txt")
  add_subdirectory(engram)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmdlist/CMakeLists.txt")
  add_subdirectory(cmdlist)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/kvdisk/CMakeLists.txt")
  add_subdirectory(kvdisk)
endif()
