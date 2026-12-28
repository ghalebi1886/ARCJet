add_executable(test_parity
  test_parity.cpp
)

target_include_directories(test_parity
  PRIVATE "${CMAKE_SOURCE_DIR}/tests"
)

target_link_libraries(test_parity
  PRIVATE arcjet_parity arcjet_headers
)

add_test(NAME parity.unit COMMAND test_parity)
if(TARGET arcjet-run)
  add_dependencies(test_parity arcjet-run)
  set_tests_properties(parity.unit PROPERTIES
    ENVIRONMENT "ARCJET_TEST_RUN_BIN=$<TARGET_FILE:arcjet-run>"
  )
endif()
add_test(
  NAME parity.cli
  COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test_parity_cli.sh" "$<TARGET_FILE:arcjet-parity>"
)

add_executable(test_roofline
  test_roofline.cpp
)

target_include_directories(test_roofline
  PRIVATE "${CMAKE_SOURCE_DIR}/tests"
)

target_link_libraries(test_roofline
  PRIVATE arcjet_qwen4 arcjet_pack_lib arcjet_headers
)

add_test(NAME parity.roofline COMMAND test_roofline)
