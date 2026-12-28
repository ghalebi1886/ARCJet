if(ARCJET_ENABLE_GPU)
  find_package(Threads REQUIRED)

  arcjet_compile_cl_aot(
    TARGET xt_selftest_aot
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/xt_codec.cl"
    OPTIONS "-cl-mad-enable -cl-no-signed-zeros"
    INTERNAL_OPTIONS "-cl-store-cache-default=2 -cl-load-cache-default=5"
  )

  add_executable(test_xt_selftest test_xt_selftest.cpp)
  target_include_directories(test_xt_selftest PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(test_xt_selftest PRIVATE
    arcjet_runtime
    "${ARCJET_ZE_LOADER_LIBRARY}"
    Threads::Threads
  )
  target_compile_definitions(test_xt_selftest PRIVATE
    ARCJET_XT_SELFTEST_BIN="${CMAKE_CURRENT_BINARY_DIR}/xe_bins/xt_codec_${ARCJET_OCLOC_DEVICE}.bin"
    ARCJET_XT_OCLOC_DEVICE="${ARCJET_OCLOC_DEVICE}"
  )
  add_dependencies(test_xt_selftest xt_selftest_aot)
  add_test(NAME gpu.xt_selftest COMMAND test_xt_selftest)
endif()
