add_executable(test_format_io test_format_io.cpp)
target_include_directories(test_format_io PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_format_io PRIVATE arcjet_format_io)
add_test(NAME pack.format_io COMMAND test_format_io)

add_executable(test_readers test_readers.cpp)
target_include_directories(test_readers PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_readers PRIVATE arcjet_pack_lib)
add_test(NAME pack.readers COMMAND test_readers)

add_executable(test_repack_xe test_repack_xe.cpp)
target_include_directories(test_repack_xe PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_repack_xe PRIVATE arcjet_pack_lib)
add_test(NAME pack.repack_xe COMMAND test_repack_xe)

add_executable(test_ldlq_quant test_ldlq_quant.cpp)
target_include_directories(test_ldlq_quant PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_ldlq_quant PRIVATE arcjet_pack_lib arcjet_cpu_ops)
target_compile_definitions(test_ldlq_quant PRIVATE
  ARCJET_PACK_BIN="$<TARGET_FILE:arcjet-pack>"
)
add_dependencies(test_ldlq_quant arcjet-pack)
add_test(NAME pack.ldlq_quant COMMAND test_ldlq_quant)

add_executable(test_rotation_fold test_rotation_fold.cpp)
target_include_directories(test_rotation_fold PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_rotation_fold PRIVATE arcjet_pack_lib arcjet_qwen4)
add_test(NAME pack.rotation_fold COMMAND test_rotation_fold)

add_executable(test_cli test_cli.cpp)
target_include_directories(test_cli PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_cli PRIVATE arcjet_format_io)
target_compile_definitions(test_cli PRIVATE
  ARCJET_PACK_BIN="$<TARGET_FILE:arcjet-pack>"
  ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
add_dependencies(test_cli arcjet-pack)
add_test(NAME pack.cli COMMAND test_cli)

add_executable(test_weights_fast_swap test_weights_fast_swap.cpp)
target_include_directories(test_weights_fast_swap PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_weights_fast_swap PRIVATE arcjet_pack_lib arcjet_qwen4)
add_test(NAME pack.weights_fast_swap COMMAND test_weights_fast_swap)

add_executable(test_checksum test_checksum.cpp)
target_include_directories(test_checksum PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_checksum PRIVATE arcjet_format_io)
add_test(NAME pack.checksum COMMAND test_checksum)

add_executable(test_v14_packer test_v14_packer.cpp)
target_include_directories(test_v14_packer PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v14_packer PRIVATE arcjet_pack_lib)
add_test(NAME pack.v14_packer COMMAND test_v14_packer)

add_executable(test_v16_autoround test_v16_autoround.cpp)
target_include_directories(test_v16_autoround PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v16_autoround PRIVATE arcjet_pack_lib)
add_test(NAME pack.v16_autoround COMMAND test_v16_autoround)

add_executable(test_v16_mtp test_v16_mtp.cpp)
target_include_directories(test_v16_mtp PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v16_mtp PRIVATE arcjet_pack_lib)
add_test(NAME pack.v16_mtp COMMAND test_v16_mtp)

add_executable(test_v16_dflash2 test_v16_dflash2.cpp)
target_include_directories(test_v16_dflash2 PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v16_dflash2 PRIVATE arcjet_pack_lib)
target_compile_definitions(test_v16_dflash2 PRIVATE
  ARCJET_PACK_BIN="$<TARGET_FILE:arcjet-pack>"
  ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
add_dependencies(test_v16_dflash2 arcjet-pack)
add_test(NAME pack.v16_dflash2 COMMAND test_v16_dflash2)

add_executable(test_v18_fp8_packer test_v18_fp8_packer.cpp)
target_include_directories(test_v18_fp8_packer PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v18_fp8_packer PRIVATE arcjet_pack_lib)
target_compile_definitions(test_v18_fp8_packer PRIVATE
  ARCJET_PACK_BIN="$<TARGET_FILE:arcjet-pack>"
  ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
add_dependencies(test_v18_fp8_packer arcjet-pack)
add_test(NAME pack.v18_fp8_packer COMMAND test_v18_fp8_packer)

add_executable(test_v20_kquant test_v20_kquant.cpp)
target_include_directories(test_v20_kquant PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v20_kquant PRIVATE arcjet_pack_lib arcjet_cpu_ops)
add_test(NAME pack.v20_kquant COMMAND test_v20_kquant)

add_executable(test_v20_dtype_override test_v20_dtype_override.cpp)
target_include_directories(test_v20_dtype_override PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v20_dtype_override PRIVATE arcjet_pack_lib)
target_compile_definitions(test_v20_dtype_override PRIVATE
  ARCJET_PACK_BIN="$<TARGET_FILE:arcjet-pack>"
)
add_dependencies(test_v20_dtype_override arcjet-pack)
add_test(NAME pack.v20_dtype_override COMMAND test_v20_dtype_override)

add_executable(test_v21_dense_probe test_v21_dense_probe.cpp)
target_include_directories(test_v21_dense_probe PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v21_dense_probe PRIVATE arcjet_pack_lib)
target_compile_definitions(test_v21_dense_probe PRIVATE
  ARCJET_PACK_BIN="$<TARGET_FILE:arcjet-pack>"
)
add_dependencies(test_v21_dense_probe arcjet-pack)
add_test(NAME pack.v21_dense_probe COMMAND test_v21_dense_probe)

find_package(Python3 QUIET COMPONENTS Interpreter)
find_package(Threads QUIET)
if(Python3_EXECUTABLE AND Threads_FOUND)
  set(_w5_w6_cl_emu_dir "${CMAKE_CURRENT_BINARY_DIR}/w5_w6_cl_emu")
  add_custom_command(
    OUTPUT "${_w5_w6_cl_emu_dir}/w5_w6_dequant_ref.inc"
           "${_w5_w6_cl_emu_dir}/w5_w6_naive_embed.inc"
           "${_w5_w6_cl_emu_dir}/w5_w6_gemv_opt.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_w5_w6_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            --inline-fns-any decode_w6_scale,decode_w6_zs,decode_w5_scale,decode_w5_zs,accum_i8x4_tail,dot_row_w6_xe,dot_row_w5_xe
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
            ""
            "${_w5_w6_cl_emu_dir}/w5_w6_dequant_ref.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            --inline-fns-any dequant_elem_any
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_naive.cl"
            ""
            "${_w5_w6_cl_emu_dir}/w5_w6_naive_embed.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            --inline-fns-any opt_accum_i8x4_tail,opt_dot_i8x32_sym,opt_eval_i8x32_zp,sg8_range_w6,sg8_range_w5,sg8_strided_w6,sg8_strided_w5
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
            ""
            "${_w5_w6_cl_emu_dir}/w5_w6_gemv_opt.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_naive.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
    VERBATIM
  )
  add_executable(test_w5_w6_xe_pack
    test_w5_w6_xe_pack.cpp
    "${_w5_w6_cl_emu_dir}/w5_w6_dequant_ref.inc"
    "${_w5_w6_cl_emu_dir}/w5_w6_naive_embed.inc"
    "${_w5_w6_cl_emu_dir}/w5_w6_gemv_opt.inc"
  )
  target_include_directories(test_w5_w6_xe_pack PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/common"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp"
    "${_w5_w6_cl_emu_dir}"
  )
  target_compile_options(test_w5_w6_xe_pack PRIVATE
    -ffp-contract=off -fsigned-char -Wno-unknown-pragmas -Wno-unused-parameter
  )
  target_link_libraries(test_w5_w6_xe_pack PRIVATE
    arcjet_pack_lib
    arcjet_cpu_ops
    arcjet_qwen4
    arcjet_xe_mtp
    Threads::Threads
  )
  add_test(NAME pack.w5_w6_xe_pack COMMAND test_w5_w6_xe_pack)
endif()
