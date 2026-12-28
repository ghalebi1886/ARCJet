add_executable(test_types_and_format test_types_and_format.cpp)
target_include_directories(test_types_and_format PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_types_and_format PRIVATE arcjet_headers)

add_test(NAME toolchain.types_and_format COMMAND test_types_and_format)

arcjet_compile_cl_aot(
  TARGET toolchain_smoke_aot
  SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/smoke.cl"
)

if(ARCJET_ENABLE_GPU)
  add_executable(test_ze_smoke test_ze_smoke.cpp)
  target_include_directories(test_ze_smoke PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(test_ze_smoke PRIVATE arcjet_headers "${ARCJET_ZE_LOADER_LIBRARY}")
  add_dependencies(test_ze_smoke toolchain_smoke_aot)
  add_test(NAME toolchain.ze_smoke COMMAND test_ze_smoke)
  add_test(
    NAME toolchain.ocloc_aot_exists
    COMMAND test -f "${CMAKE_CURRENT_BINARY_DIR}/xe_bins/smoke_${ARCJET_OCLOC_DEVICE}.bin"
  )
endif()
