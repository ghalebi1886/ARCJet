add_test(
  NAME deploy_static_validation
  COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/validate_deploy_files.sh" "${CMAKE_SOURCE_DIR}"
)

add_test(
  NAME bench_v20
  COMMAND python3 -B "${CMAKE_CURRENT_SOURCE_DIR}/test_bench_v20.py"
)
