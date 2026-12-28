add_executable(test_engram_dequant test_engram_dequant.cpp)
target_include_directories(test_engram_dequant PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/runtime/engram"
)
target_link_libraries(test_engram_dequant PRIVATE
  arcjet_engram_prefetch
  arcjet_runtime
  arcjet_format_io
  arcjet_cpu_ops
)
add_test(NAME engram_prefetch.dequant COMMAND test_engram_dequant)

add_executable(test_engram_async_and_guards test_engram_async_and_guards.cpp)
target_include_directories(test_engram_async_and_guards PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/runtime/engram"
)
target_link_libraries(test_engram_async_and_guards PRIVATE
  arcjet_engram_prefetch
  arcjet_runtime
  arcjet_format_io
  arcjet_cpu_ops
)
add_test(NAME engram_prefetch.async_and_guards COMMAND test_engram_async_and_guards)

add_executable(bench_engram_nvme bench_engram_nvme.cpp)
target_include_directories(bench_engram_nvme PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/runtime/engram"
)
target_link_libraries(bench_engram_nvme PRIVATE
  arcjet_engram_prefetch
  arcjet_runtime
  arcjet_format_io
  arcjet_cpu_ops
)
