find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(Threads REQUIRED)

set(_xt_cl_emu_dir "${CMAKE_CURRENT_BINARY_DIR}/cl_emu")

add_custom_command(
  OUTPUT "${_xt_cl_emu_dir}/xe_xt_viterbi_enc.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_xt_cl_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
          --cpp-shim
          "${CMAKE_SOURCE_DIR}/src/kernels/xe/xt/xe_xt_viterbi_enc.cl"
          "*"
          "${_xt_cl_emu_dir}/xe_xt_viterbi_enc.inc"
  DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
          "${CMAKE_SOURCE_DIR}/src/kernels/xe/xt/xe_xt_viterbi_enc.cl"
          "${CMAKE_SOURCE_DIR}/include/arcjet/xt_tables.h"
  VERBATIM
)

add_executable(test_xt_encoder_and_swar
  test_xt_encoder_and_swar.cpp
  "${_xt_cl_emu_dir}/xe_xt_viterbi_enc.inc"
)
target_include_directories(test_xt_encoder_and_swar PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/tests/xe_seq"
  "${_xt_cl_emu_dir}"
)
target_compile_options(test_xt_encoder_and_swar PRIVATE -ffp-contract=off)
target_link_libraries(test_xt_encoder_and_swar PRIVATE
  arcjet_headers
  arcjet_pack_lib
  Threads::Threads
)
add_test(NAME xe_xt.encoder_and_swar COMMAND test_xt_encoder_and_swar)
set_tests_properties(xe_xt.encoder_and_swar PROPERTIES PROCESSORS 4)

add_custom_command(
  OUTPUT "${_xt_cl_emu_dir}/xe_xt_ops.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_xt_cl_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
          --cpp-shim
          "${CMAKE_SOURCE_DIR}/src/kernels/xe/xt/xe_xt_ops.cl"
          "*"
          "${_xt_cl_emu_dir}/xe_xt_ops.inc"
  DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
          "${CMAKE_SOURCE_DIR}/src/kernels/xe/xt/xe_xt_ops.cl"
          "${CMAKE_SOURCE_DIR}/include/arcjet/xt_tables.h"
  VERBATIM
)

add_executable(test_xt_kernels_cl_emu
  test_xt_kernels_cl_emu.cpp
  "${_xt_cl_emu_dir}/xe_xt_ops.inc"
)
target_include_directories(test_xt_kernels_cl_emu PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/tests/xe_seq"
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_xt_cl_emu_dir}"
)
target_compile_options(test_xt_kernels_cl_emu PRIVATE -ffp-contract=off)
target_link_libraries(test_xt_kernels_cl_emu PRIVATE
  arcjet_headers
  arcjet_pack_lib
  arcjet_xe_xt
  Threads::Threads
)
add_test(NAME xe_xt.kernels_cl_emu COMMAND test_xt_kernels_cl_emu)
set_tests_properties(xe_xt.kernels_cl_emu PROPERTIES PROCESSORS 4)
