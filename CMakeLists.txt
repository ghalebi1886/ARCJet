cmake_minimum_required(VERSION 3.22)
project(arcjet VERSION 4.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(_arcjet_default_gpu OFF)
if(NOT APPLE)
  find_program(ARCJET_OCLOC_EXECUTABLE ocloc)
  find_library(ARCJET_ZE_LOADER_LIBRARY ze_loader)
  if(ARCJET_OCLOC_EXECUTABLE AND ARCJET_ZE_LOADER_LIBRARY)
    set(_arcjet_default_gpu ON)
  endif()
endif()

option(ARCJET_ENABLE_GPU "Enable Intel Level Zero + ocloc AOT GPU backend" ${_arcjet_default_gpu})
set(ARCJET_OCLOC_DEVICE "arl-h" CACHE STRING "Target Intel GPU device for ocloc AOT compilation")
option(ARCJET_NATIVE_ARCH "Enable -march=native on non-Apple builds" OFF)
option(ARCJET_X86_V3 "Enable -march=x86-64-v3 on non-Apple x86_64 builds" OFF)

if(ARCJET_ENABLE_GPU)
  if(NOT ARCJET_OCLOC_EXECUTABLE)
    find_program(ARCJET_OCLOC_EXECUTABLE ocloc REQUIRED)
  endif()
  if(NOT ARCJET_ZE_LOADER_LIBRARY)
    find_library(ARCJET_ZE_LOADER_LIBRARY ze_loader REQUIRED)
  endif()
  message(STATUS "ARCJet GPU enabled: device=${ARCJET_OCLOC_DEVICE}, ocloc=${ARCJET_OCLOC_EXECUTABLE}, ze_loader=${ARCJET_ZE_LOADER_LIBRARY}")
else()
  message(STATUS "ARCJet GPU disabled (CPU-only host build)")
endif()

add_library(arcjet_headers INTERFACE)
target_include_directories(arcjet_headers INTERFACE "${CMAKE_SOURCE_DIR}/include")
target_compile_features(arcjet_headers INTERFACE cxx_std_20)
target_compile_definitions(arcjet_headers INTERFACE
  ARCJET_OCLOC_DEVICE_STR="${ARCJET_OCLOC_DEVICE}"
)
target_compile_options(arcjet_headers INTERFACE
  -Wall -Wextra -Wpedantic
  $<$<AND:$<BOOL:${ARCJET_NATIVE_ARCH}>,$<NOT:$<BOOL:${APPLE}>>,$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>>:-march=native>
  $<$<AND:$<BOOL:${ARCJET_X86_V3}>,$<NOT:$<BOOL:${ARCJET_NATIVE_ARCH}>>,$<NOT:$<BOOL:${APPLE}>>,$<OR:$<STREQUAL:${CMAKE_SYSTEM_PROCESSOR},x86_64>,$<STREQUAL:${CMAKE_SYSTEM_PROCESSOR},AMD64>>>:-march=x86-64-v3>
)

# Note: Linux io_uring async I/O uses raw <linux/io_uring.h> syscalls directly (no liburing dependency).

enable_testing()
include("${CMAKE_SOURCE_DIR}/cmake/ArcjetOcloc.cmake")

# Auto-discover optional subsystems so modules stay cleanly decoupled.
set(_arcjet_optional_subdirs
  src/pack
  src/parity
  src/runtime
  src/kernels/cpu
  src/kernels/xe
  src/models/qwen4_35b_a3b
  src/vision
  src/server
  tests/toolchain
  tests/pack
  tests/parity
  tests/cpu_ops
  tests/server
  tests/bench
  tests/gpu
  tests/gpu_naive
  tests/xe_gemv
  tests/xe_gemm
  tests/xe_seq
  tests/xe_xt
  tests/runtime_cmdlist
  tests/engram_prefetch
  tests/mtp
  tests/vision
  tests/deploy
)

foreach(_subdir IN LISTS _arcjet_optional_subdirs)
  if(EXISTS "${CMAKE_SOURCE_DIR}/${_subdir}/CMakeLists.txt")
    add_subdirectory("${_subdir}")
  endif()
endforeach()

if(TARGET arcjet_server_lib AND TARGET arcjet_runtime)
  target_link_libraries(arcjet_server_lib PUBLIC arcjet_runtime)
endif()

if(TARGET arcjet_runtime)
  add_executable(arcjet-arena-keeper src/tools/arena_keeper.cpp)
  target_link_libraries(arcjet-arena-keeper PRIVATE arcjet_runtime)
  install(TARGETS arcjet-arena-keeper RUNTIME DESTINATION bin)
endif()
