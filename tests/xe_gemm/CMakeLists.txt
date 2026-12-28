add_executable(test_xe_gemm_host test_xe_gemm_host.cpp)
target_include_directories(test_xe_gemm_host PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_compile_definitions(test_xe_gemm_host PRIVATE ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(test_xe_gemm_host PRIVATE
  arcjet_headers
  arcjet_runtime
  arcjet_xe_kernels
  arcjet_cpu_ops
)
add_test(NAME xe_gemm.host_contract COMMAND test_xe_gemm_host)

find_package(Python3 COMPONENTS Interpreter QUIET)
find_package(Threads QUIET)
if(Python3_Interpreter_FOUND AND Threads_FOUND)
  set(_gemm_cl_emu_dir "${CMAKE_CURRENT_BINARY_DIR}/cl_emu")
  add_custom_command(
    OUTPUT "${_gemm_cl_emu_dir}/moe_base_kernels.inc" "${_gemm_cl_emu_dir}/moe_m16_t39_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_gemm_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "moe_sort_histogram_and_tiles,moe_sort_scatter,moe_prep_mid_f16_to_i8,moe_weighted_reduce_f32_vec4"
            "${_gemm_cl_emu_dir}/moe_base_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe_m16.cl"
            "moe_gu_w4_sym_g32_fused_i8,moe_dn_w4_sym_g32_m16,moe_gu_w4_sym_g32_persist_m16,moe_dn_w4_sym_g32_persist_m16"
            "${_gemm_cl_emu_dir}/moe_m16_t39_kernels.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe_m16.cl"
    VERBATIM
  )
  add_executable(test_moe_t39_cl_emu
    test_moe_t39_cl_emu.cpp
    "${_gemm_cl_emu_dir}/moe_base_kernels.inc"
    "${_gemm_cl_emu_dir}/moe_m16_t39_kernels.inc"
  )
  target_include_directories(test_moe_t39_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_gemm_cl_emu_dir}"
  )
  target_compile_options(test_moe_t39_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_moe_t39_cl_emu PRIVATE arcjet_cpu_ops Threads::Threads)
  add_test(NAME xe_gemm.moe_t39_cl_emu COMMAND test_moe_t39_cl_emu)
  set_tests_properties(xe_gemm.moe_t39_cl_emu PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_gemm_cl_emu_dir}/hc_up_t39_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_gemm_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
            "prep_a_f32_to_i8_row,gemm_w8_g32_xmx_bn64,gemm_w8_g128_xmx_bn64,gemm_hc_up_mix_collapse_w8_i8_xmx"
            "${_gemm_cl_emu_dir}/hc_up_t39_kernels.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
    VERBATIM
  )
  add_executable(test_hc_up_t39_cl_emu
    test_hc_up_t39_cl_emu.cpp
    "${_gemm_cl_emu_dir}/hc_up_t39_kernels.inc"
  )
  target_include_directories(test_hc_up_t39_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_gemm_cl_emu_dir}"
  )
  target_compile_options(test_hc_up_t39_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_hc_up_t39_cl_emu PRIVATE arcjet_cpu_ops Threads::Threads)
  add_test(NAME xe_gemm.hc_up_t39_cl_emu COMMAND test_hc_up_t39_cl_emu)
  set_tests_properties(xe_gemm.hc_up_t39_cl_emu PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_gemm_cl_emu_dir}/v14_xmx_kernels.inc"
           "${_gemm_cl_emu_dir}/v14_small_m_kernels.inc"
           "${_gemm_cl_emu_dir}/v14_moe_sort_kernels.inc"
           "${_gemm_cl_emu_dir}/v14_moe_w4a16_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_gemm_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
            "prep_a_f32_to_f16,gemm_splitk_reduce,gemm_w4a16_xmx_bm32_bn64,gemm_w4a16_xmx_bm64_bn128,gemm_w4a16_xmx_bm128_bn128,gemm_w8a16_xmx_bm32_bn64,gemm_w8a16_xmx_bm64_bn128,gemm_w8a16_xmx_bm128_bn128,gemm_hc_up_mix_collapse_w8a16_xmx,gemm_fp16_xe_splitk_bn64"
            "${_gemm_cl_emu_dir}/v14_xmx_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_small_m.cl"
            "gemm_small_m_w4a16_splitk_bn32,gemm_small_m_w8a16_splitk_bn32,gemm_small_m_fp16_splitk_bn32,gemm_small_m_splitk_reduce"
            "${_gemm_cl_emu_dir}/v14_small_m_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "moe_sort_histogram_and_tiles,moe_sort_scatter,moe_weighted_reduce_f16_vec4"
            "${_gemm_cl_emu_dir}/v14_moe_sort_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe_w4a16.cl"
            "moe_gu_w4a16_m32,moe_gu_w4a16_m64,moe_dn_w4a16_m32,moe_dn_w4a16_m64"
            "${_gemm_cl_emu_dir}/v14_moe_w4a16_kernels.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_small_m.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe_w4a16.cl"
    VERBATIM
  )
  add_executable(test_v14_gemm_moe_cl_emu
    test_v14_gemm_moe_cl_emu.cpp
    "${_gemm_cl_emu_dir}/v14_xmx_kernels.inc"
    "${_gemm_cl_emu_dir}/v14_small_m_kernels.inc"
    "${_gemm_cl_emu_dir}/v14_moe_sort_kernels.inc"
    "${_gemm_cl_emu_dir}/v14_moe_w4a16_kernels.inc"
  )
  target_include_directories(test_v14_gemm_moe_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_gemm_cl_emu_dir}"
  )
  target_compile_options(test_v14_gemm_moe_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_v14_gemm_moe_cl_emu PRIVATE arcjet_cpu_ops Threads::Threads)
  add_test(NAME xe_gemm.v14_gemm_moe_cl_emu COMMAND test_v14_gemm_moe_cl_emu)
  set_tests_properties(xe_gemm.v14_gemm_moe_cl_emu PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_gemm_cl_emu_dir}/v16_mtp_xmx_dense_kernels.inc"
           "${_gemm_cl_emu_dir}/v16_mtp_xmx_moe_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_gemm_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_xmx_verify_matmul_w4_xe_m8,mtp_xmx_verify_matmul_w4_xe_m16,mtp_xmx_verify_matmul_w8_xe_m8,mtp_xmx_verify_matmul_w8_xe_m16"
            "${_gemm_cl_emu_dir}/v16_mtp_xmx_dense_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_expert_union_build_kernel,mtp_eu_gate_up_swiglu_w4_xe_xmx,mtp_eu_down_w4_xe_xmx,mtp_eu_gate_up_swiglu_w8_xe_xmx,mtp_eu_down_w8_xe_xmx,mtp_expert_union_reduce_kernel"
            "${_gemm_cl_emu_dir}/v16_mtp_xmx_moe_kernels.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
    VERBATIM
  )
  add_executable(test_v16_xmx_verify_cl_emu
    test_v16_xmx_verify_cl_emu.cpp
    "${_gemm_cl_emu_dir}/v16_mtp_xmx_dense_kernels.inc"
    "${_gemm_cl_emu_dir}/v16_mtp_xmx_moe_kernels.inc"
  )
  target_include_directories(test_v16_xmx_verify_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_gemm_cl_emu_dir}"
  )
  target_compile_options(test_v16_xmx_verify_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_v16_xmx_verify_cl_emu PRIVATE arcjet_cpu_ops arcjet_xe_mtp Threads::Threads)
  add_test(NAME xe_gemm.v16_xmx_verify_cl_emu COMMAND test_v16_xmx_verify_cl_emu)
  set_tests_properties(xe_gemm.v16_xmx_verify_cl_emu PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_gemm_cl_emu_dir}/v16_i8_dense_kernels.inc"
           "${_gemm_cl_emu_dir}/v16_i8_moe_base_kernels.inc"
           "${_gemm_cl_emu_dir}/v16_i8_moe_m32_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_gemm_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
            "prep_a_f32_to_i8_row,prep_a_f32_fwht32_to_i8_row,prep_a_f32_to_i8_group,gemm_w4_sym_i8_xmx_bn64,gemm_w4_sym_i8_xmx_bn128,gemm_w4_grp_i8_xmx_bn64,gemm_w4_grp_i8_xmx_bn128,gemm_w8_grp_i8_xmx_bn64"
            "${_gemm_cl_emu_dir}/v16_i8_dense_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "moe_sort_histogram_and_tiles,moe_sort_scatter,moe_weighted_reduce_f32_vec4"
            "${_gemm_cl_emu_dir}/v16_i8_moe_base_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe_m16.cl"
            "moe_gu_w4_sym_g32_fused_i8_m32,moe_dn_w4_sym_g32_m32,moe_gu_w4_sym_g128_fused_i8_m32,moe_dn_w4_sym_g128_m32,moe_gu_w4_zp_i8_fused_m32,moe_dn_w4_zp_i8_m32"
            "${_gemm_cl_emu_dir}/v16_i8_moe_m32_kernels.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe_m16.cl"
    VERBATIM
  )
  add_executable(test_v16_i8_prefill_cl_emu
    test_v16_i8_prefill_cl_emu.cpp
    "${_gemm_cl_emu_dir}/v16_i8_dense_kernels.inc"
    "${_gemm_cl_emu_dir}/v16_i8_moe_base_kernels.inc"
    "${_gemm_cl_emu_dir}/v16_i8_moe_m32_kernels.inc"
  )
  target_include_directories(test_v16_i8_prefill_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_gemm_cl_emu_dir}"
  )
  target_compile_options(test_v16_i8_prefill_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_v16_i8_prefill_cl_emu PRIVATE arcjet_cpu_ops arcjet_xe_gemm Threads::Threads)
  add_test(NAME xe_gemm.v16_i8_prefill_cl_emu COMMAND test_v16_i8_prefill_cl_emu)
  set_tests_properties(xe_gemm.v16_i8_prefill_cl_emu PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_gemm_cl_emu_dir}/s1_xmx_kernels.inc"
           "${_gemm_cl_emu_dir}/s1_moe_base_kernels.inc"
           "${_gemm_cl_emu_dir}/s1_moe_s1_kernels.inc"
           "${_gemm_cl_emu_dir}/hc_prefill.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_gemm_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
            "prep_a_f32_to_i8_row,prep_a_f32_to_i8_group,gemm_hc_up_mix_collapse_w8_i8_xmx,gemm_hc_up_mix_collapse_w8_i8_xmx_bd64,gemm_w8_g32_splitk_bn64"
            "${_gemm_cl_emu_dir}/s1_xmx_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "moe_sort_histogram_and_tiles,moe_sort_scatter,moe_weighted_reduce_f32_vec4"
            "${_gemm_cl_emu_dir}/s1_moe_base_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe_m16.cl"
            "moe_gu_w4_sym_g32_fused_i8_grp_m16,moe_gu_w4_sym_g32_fused_i8_grp_m32,moe_gu_w4_sym_g128_fused_i8_grp_m16,moe_gu_w4_sym_g128_fused_i8_grp_m32,moe_gu_w4_zp_i8_fused_m16,moe_gu_w4_zp_i8_fused_m32,moe_dn_w4_zp_i8_m16,moe_dn_w4_zp_i8_m32"
            "${_gemm_cl_emu_dir}/s1_moe_s1_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_hc_prefill.cl"
            "*"
            "${_gemm_cl_emu_dir}/hc_prefill.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_hc_prefill.cl"
            "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe_m16.cl"
    VERBATIM
  )
  add_executable(test_s1_prefill_moe_cl_emu
    test_s1_prefill_moe_cl_emu.cpp
    "${_gemm_cl_emu_dir}/s1_xmx_kernels.inc"
    "${_gemm_cl_emu_dir}/s1_moe_base_kernels.inc"
    "${_gemm_cl_emu_dir}/s1_moe_s1_kernels.inc"
    "${_gemm_cl_emu_dir}/hc_prefill.inc"
  )
  target_include_directories(test_s1_prefill_moe_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_gemm_cl_emu_dir}"
  )
  target_compile_options(test_s1_prefill_moe_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_s1_prefill_moe_cl_emu PRIVATE arcjet_cpu_ops arcjet_xe_gemm Threads::Threads)
  add_test(NAME xe_gemm.s1_prefill_moe_cl_emu COMMAND test_s1_prefill_moe_cl_emu)
  set_tests_properties(xe_gemm.s1_prefill_moe_cl_emu PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_gemm_cl_emu_dir}/v18_mtp_verify_kernels.inc"
           "${_gemm_cl_emu_dir}/v18_prep_a_kernels.inc"
           "${_gemm_cl_emu_dir}/v18_moe_sort_kernels.inc"
           "${_gemm_cl_emu_dir}/v18_gemm_moe_partial_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_gemm_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_small_m_matmul_fp16_xe_v18,mtp_small_m_matmul_wide_fp16_xe_v18,mtp_small_m_matmul_w4_xe_v18,mtp_small_m_matmul_wide_w4_xe_v18,mtp_small_m_matmul_w8_xe_v18,mtp_small_m_matmul_wide_w8_xe_v18,mtp_small_m_matmul_iq4_xs_xe_v18,mtp_small_m_matmul_wide_iq4_xs_xe_v18,hc_down_silu_split_w4_asym_g32_fp16inj,hc_down_silu_split_w4_sym_g32_fp16inj,hc_down_silu_split_w8_g32_fp16inj,hc_up_mix_collapse_w4_asym_g32,hc_up_mix_collapse_w4_sym_g32,hc_up_mix_collapse_w8_g32,mtp_expert_union_build_kernel,mtp_moe_build_expert_union_v18_kernel,mtp_eu_gate_up_swiglu_w4_xe_v4_v18,mtp_eu_down_w4_xe_v4_v18,mtp_eu_gate_up_swiglu_iq4_xs_xe_v4_v18,mtp_eu_down_iq4_xs_xe_v4_v18,mtp_expert_union_reduce_kernel"
            "${_gemm_cl_emu_dir}/v18_mtp_verify_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
            "prep_a_f32_to_i8_row"
            "${_gemm_cl_emu_dir}/v18_prep_a_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "moe_sort_histogram_and_tiles,moe_sort_scatter,moe_weighted_reduce_f32_vec4"
            "${_gemm_cl_emu_dir}/v18_moe_sort_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe_m16.cl"
            "moe_gu_w4_sym_g32_fused_i8_partial,moe_dn_w4_sym_g32_m16_partial,moe_gu_iq4_xs_fused_i8_partial,moe_dn_iq4_xs_m16_partial"
            "${_gemm_cl_emu_dir}/v18_gemm_moe_partial_kernels.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe_m16.cl"
    VERBATIM
  )
  add_executable(test_v18_verify_kernels
    test_v18_verify_kernels.cpp
    "${_gemm_cl_emu_dir}/v18_mtp_verify_kernels.inc"
    "${_gemm_cl_emu_dir}/v18_prep_a_kernels.inc"
    "${_gemm_cl_emu_dir}/v18_moe_sort_kernels.inc"
    "${_gemm_cl_emu_dir}/v18_gemm_moe_partial_kernels.inc"
  )
  target_include_directories(test_v18_verify_kernels PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_gemm_cl_emu_dir}"
  )
  target_compile_options(test_v18_verify_kernels PRIVATE -ffp-contract=off)
  target_link_libraries(test_v18_verify_kernels PRIVATE
    arcjet_cpu_ops
    arcjet_pack_lib
    arcjet_xe_mtp
    arcjet_xe_gemm
    Threads::Threads
  )
  add_test(NAME xe_gemm.v18_verify_kernels COMMAND test_v18_verify_kernels)
  set_tests_properties(xe_gemm.v18_verify_kernels PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_gemm_cl_emu_dir}/w5_w6_naive_kernels.inc"
           "${_gemm_cl_emu_dir}/w5_w6_xmx_kernels.inc"
           "${_gemm_cl_emu_dir}/w2_prefill_slm_a.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_gemm_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_naive.cl"
            "gemm_w6_xe,gemm_w5_xe"
            "${_gemm_cl_emu_dir}/w5_w6_naive_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            --inline-fns-any "store_i8x4_and_sg_sum"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
            "prep_a_f32_to_i8_row,prep_a_f32_to_i8_row_sum,gemm_w6_xe_xmx_bn64,gemm_w6_xe_xmx_bn128,gemm_w5_xe_xmx_bn64,gemm_w5_xe_xmx_bn128"
            "${_gemm_cl_emu_dir}/w5_w6_xmx_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_slm_a.cl" "*"
            "${_gemm_cl_emu_dir}/w2_prefill_slm_a.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_slm_a.cl" "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_naive.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
    VERBATIM
  )
  add_executable(test_w5_w6_xmx_host
    test_w5_w6_xmx_host.cpp
    "${_gemm_cl_emu_dir}/w5_w6_naive_kernels.inc"
    "${_gemm_cl_emu_dir}/w5_w6_xmx_kernels.inc"
    "${_gemm_cl_emu_dir}/w2_prefill_slm_a.inc"
  )
  target_include_directories(test_w5_w6_xmx_host PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_gemm_cl_emu_dir}"
  )
  target_compile_options(test_w5_w6_xmx_host PRIVATE -ffp-contract=off)
  target_link_libraries(test_w5_w6_xmx_host PRIVATE arcjet_cpu_ops arcjet_xe_gemm Threads::Threads)
  add_test(NAME xe_gemm.w5_w6_xmx_host COMMAND test_w5_w6_xmx_host)
  set_tests_properties(xe_gemm.w5_w6_xmx_host PROPERTIES PROCESSORS 4)
endif()

if(ARCJET_ENABLE_GPU)
  add_executable(test_xe_gemm test_xe_gemm.cpp)
  target_include_directories(test_xe_gemm PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(test_xe_gemm PRIVATE
    arcjet_runtime
    arcjet_xe_kernels
    arcjet_cpu_ops
  )
  add_test(NAME xe_gemm.gpu_correctness COMMAND test_xe_gemm)

  add_executable(bench_xe_gemm bench_xe_gemm.cpp)
  target_include_directories(bench_xe_gemm PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(bench_xe_gemm PRIVATE
    arcjet_runtime
    arcjet_xe_kernels
    arcjet_cpu_ops
  )
  add_test(NAME xe_gemm.gpu_benchmark COMMAND bench_xe_gemm)
endif()

# T06 (v2.0): W4 `dpas` expert-union kernels.
if(Python3_Interpreter_FOUND AND Threads_FOUND AND TARGET arcjet_xe_mtp AND TARGET arcjet_pack_lib)
  set(_moe_dpas_dir "${CMAKE_CURRENT_BINARY_DIR}/moe_w4_dpas")
  add_custom_command(
    OUTPUT "${_moe_dpas_dir}/xe_moe_w4_dpas.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_moe_dpas_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_moe_w4_dpas.cl" "*" "${_moe_dpas_dir}/xe_moe_w4_dpas.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_moe_w4_dpas.cl"
    VERBATIM
  )
  add_executable(test_moe_w4_dpas_emu moe_w4_dpas/test_cl_emu.cpp "${_moe_dpas_dir}/xe_moe_w4_dpas.inc")
  target_include_directories(test_moe_w4_dpas_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/tests/xe_seq" "${_moe_dpas_dir}")
  target_compile_options(test_moe_w4_dpas_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_moe_w4_dpas_emu PRIVATE arcjet_xe_mtp arcjet_pack_lib Threads::Threads)
  foreach(_t multiplicity m_2_to_16 zero_nan every_m only_the)  # one process each, so they run as parallel shards
    add_test(NAME xe_gemm.moe_w4_dpas.${_t} COMMAND test_moe_w4_dpas_emu --filter ${_t})
    set_tests_properties(xe_gemm.moe_w4_dpas.${_t} PROPERTIES PROCESSORS 2)
  endforeach()

  add_executable(test_moe_w4_dpas_switch moe_w4_dpas/test_switch.cpp)
  target_link_libraries(test_moe_w4_dpas_switch PRIVATE arcjet_xe_mtp)
  add_test(NAME xe_gemm.moe_w4_dpas.switch_default COMMAND test_moe_w4_dpas_switch unset 1)
  add_test(NAME xe_gemm.moe_w4_dpas.switch_empty COMMAND test_moe_w4_dpas_switch empty 1)
  add_test(NAME xe_gemm.moe_w4_dpas.switch_on COMMAND test_moe_w4_dpas_switch 1 1)
  add_test(NAME xe_gemm.moe_w4_dpas.switch_true COMMAND test_moe_w4_dpas_switch true 1)
  add_test(NAME xe_gemm.moe_w4_dpas.switch_off COMMAND test_moe_w4_dpas_switch 0 0)
  add_test(NAME xe_gemm.moe_w4_dpas.switch_false COMMAND test_moe_w4_dpas_switch false 0)
  add_test(NAME xe_gemm.moe_w4_dpas.switch_junk COMMAND test_moe_w4_dpas_switch yes-please 0)

  # v3.0 W1-2: 1-launch fused quarter-expert `dp4a` SIMT MoE (M = 1..7) + M=8 DPAS crossover.
  set(_moe_fused_dir "${CMAKE_CURRENT_BINARY_DIR}/moe_w4_fused")
  add_custom_command(
    OUTPUT "${_moe_fused_dir}/xe_moe_w4_fused.inc"
           "${_moe_fused_dir}/eu_build_v18.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_moe_fused_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_moe_w4_fused.cl" "*"
            "${_moe_fused_dir}/xe_moe_w4_fused.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_moe_build_expert_union_v18_kernel,mtp_expert_union_build_budgeted_kernel"
            "${_moe_fused_dir}/eu_build_v18.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_moe_w4_fused.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
    VERBATIM
  )
  add_executable(test_moe_w4_quarter_simt
    test_moe_w4_quarter_simt.cpp
    "${_moe_fused_dir}/xe_moe_w4_fused.inc"
    "${_moe_fused_dir}/eu_build_v18.inc"
  )
  target_include_directories(test_moe_w4_quarter_simt PRIVATE
    "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/tests/xe_seq" "${_moe_fused_dir}")
  target_compile_options(test_moe_w4_quarter_simt PRIVATE -ffp-contract=off)
  target_link_libraries(test_moe_w4_quarter_simt PRIVATE arcjet_xe_mtp arcjet_pack_lib Threads::Threads)
  foreach(_t route_selection scratch_carving multiplicity_1_to_7 every_m_1_to_7 hetero_partial hetero_compact_320 launch_tasks_unbudgeted zero_nan_inf)
    add_test(NAME xe_gemm.moe_w4_quarter_simt.${_t} COMMAND test_moe_w4_quarter_simt --filter ${_t})
    set_tests_properties(xe_gemm.moe_w4_quarter_simt.${_t} PROPERTIES PROCESSORS 2)
  endforeach()
  foreach(_sw fused_off fused_junk dpas_min_m_4 dpas_min_m_bad dpas_min_m_ws dpas_min_m_plus dpas_min_m_minus)
    add_test(NAME xe_gemm.moe_w4_quarter_simt.switch_${_sw}
             COMMAND test_moe_w4_quarter_simt --switch-check ${_sw})
  endforeach()

  # v3.0 W2-1 (Slice 1): 0-extra-byte 4-bit scale-word ZP on row-major W4_XE(g32) routed MoE.
  set(_w2_swzp_dir "${CMAKE_CURRENT_BINARY_DIR}/moe_w4_scale_word_zp")
  add_custom_command(
    OUTPUT "${_w2_swzp_dir}/w2_moe_w4_fused.inc"
           "${_w2_swzp_dir}/w2_eu_build_v18.inc"
           "${_w2_swzp_dir}/xe_moe_w4_dpas.inc"
           "${_w2_swzp_dir}/w2_eu_reduce.inc"
           "${_w2_swzp_dir}/w2_eu_v4_v18.inc"
           "${_w2_swzp_dir}/w2_gemv_w4.inc"
           "${_w2_swzp_dir}/w2_prefill_prep.inc"
           "${_w2_swzp_dir}/w2_prefill_sort.inc"
           "${_w2_swzp_dir}/w2_prefill_m16_m32.inc"
           "${_w2_swzp_dir}/w2_prefill_slm_a.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_w2_swzp_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_moe_w4_fused.cl" "*"
            "${_w2_swzp_dir}/w2_moe_w4_fused.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_moe_build_expert_union_v18_kernel"
            "${_w2_swzp_dir}/w2_eu_build_v18.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_moe_w4_dpas.cl" "*"
            "${_w2_swzp_dir}/xe_moe_w4_dpas.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_expert_union_reduce_kernel"
            "${_w2_swzp_dir}/w2_eu_reduce.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_eu_gate_up_swiglu_w4_xe_v4_v18,mtp_eu_down_w4_xe_v4_v18"
            "${_w2_swzp_dir}/w2_eu_v4_v18.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            --inline-fns "dot_row_w4_xe"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h" ""
            "${_w2_swzp_dir}/w2_gemv_dot.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            --inline-fns "sg8_range_w4,sg8_moe_strided_w4"
            --inline-fns-any "draft_load_slm_f4"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
            "gemv_sg8_w4_xe_v2,gemv_sg8_w4_xe_rb4,gemv_sg8_w4_xe_draft_fast"
            "${_w2_swzp_dir}/w2_gemv_opt.inc"
    COMMAND /bin/sh -c "cat '${_w2_swzp_dir}/w2_gemv_dot.inc' '${_w2_swzp_dir}/w2_gemv_opt.inc' > '${_w2_swzp_dir}/w2_gemv_w4.inc'"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
            "prep_a_f32_to_i8_group"
            "${_w2_swzp_dir}/w2_prefill_prep.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            --inline-fns-any "moe_unpack_u32_nibbles_affine,moe_dequant_w4_zp_k32"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "moe_sort_histogram_and_tiles,moe_sort_scatter,moe_weighted_reduce_f32_vec4"
            "${_w2_swzp_dir}/w2_prefill_sort.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe_m16.cl"
            "moe_gu_w4_zp_i8_fused_m16,moe_dn_w4_zp_i8_m16,moe_gu_w4_zp_i8_fused_m32,moe_dn_w4_zp_i8_m32"
            "${_w2_swzp_dir}/w2_prefill_m16_m32.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_slm_a.cl" "*"
            "${_w2_swzp_dir}/w2_prefill_slm_a.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_slm_a.cl" "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_moe_w4_fused.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_moe_w4_dpas.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_v18_macros.h"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_xmx.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe_m16.cl"
    VERBATIM
  )
  add_executable(test_moe_w4_scale_word_zp
    test_moe_w4_scale_word_zp.cpp
    "${_w2_swzp_dir}/w2_moe_w4_fused.inc"
    "${_w2_swzp_dir}/w2_eu_build_v18.inc"
    "${_w2_swzp_dir}/xe_moe_w4_dpas.inc"
    "${_w2_swzp_dir}/w2_eu_reduce.inc"
    "${_w2_swzp_dir}/w2_eu_v4_v18.inc"
    "${_w2_swzp_dir}/w2_gemv_w4.inc"
    "${_w2_swzp_dir}/w2_prefill_prep.inc"
    "${_w2_swzp_dir}/w2_prefill_sort.inc"
    "${_w2_swzp_dir}/w2_prefill_m16_m32.inc"
    "${_w2_swzp_dir}/w2_prefill_slm_a.inc"
  )
  target_include_directories(test_moe_w4_scale_word_zp PRIVATE
    "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/tests/xe_seq" "${_w2_swzp_dir}")
  target_compile_options(test_moe_w4_scale_word_zp PRIVATE -ffp-contract=off)
  target_link_libraries(test_moe_w4_scale_word_zp PRIVATE
    arcjet_xe_mtp arcjet_xe_gemm arcjet_pack_lib arcjet_cpu_ops Threads::Threads)
  add_test(NAME xe_gemm.moe_w4_scale_word_zp COMMAND test_moe_w4_scale_word_zp)
  set_tests_properties(xe_gemm.moe_w4_scale_word_zp PROPERTIES PROCESSORS 4)

  # S3 (v2.0): Dense W8_XE(g32) & fused HC SG=8 INT8 `dpas` kernels.
  set(_dense_w8_dpas_dir "${CMAKE_CURRENT_BINARY_DIR}/dense_w8_dpas")
  add_custom_command(
    OUTPUT "${_dense_w8_dpas_dir}/xe_dense_w8_dpas.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_dense_w8_dpas_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_dense_w8_dpas.cl" "*"
            "${_dense_w8_dpas_dir}/xe_dense_w8_dpas.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_dense_w8_dpas.cl"
    VERBATIM
  )
  add_executable(test_dense_w8_dpas_emu
    dense_w8_dpas/test_cl_emu.cpp
    "${_dense_w8_dpas_dir}/xe_dense_w8_dpas.inc"
  )
  target_include_directories(test_dense_w8_dpas_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_SOURCE_DIR}/tests/xe_seq"
    "${_dense_w8_dpas_dir}"
  )
  target_compile_options(test_dense_w8_dpas_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_dense_w8_dpas_emu PRIVATE arcjet_xe_mtp arcjet_pack_lib Threads::Threads)
  foreach(_t plan_contract dense_coop_and_kpar8 dense_tails dense_outliers hc_down hc_up)
    add_test(NAME xe_gemm.dense_w8_dpas.${_t} COMMAND test_dense_w8_dpas_emu --filter ${_t})
    set_tests_properties(xe_gemm.dense_w8_dpas.${_t} PROPERTIES PROCESSORS 2)
  endforeach()

  add_executable(test_dense_w8_dpas_switch dense_w8_dpas/test_switch.cpp)
  target_link_libraries(test_dense_w8_dpas_switch PRIVATE arcjet_xe_mtp)
  add_test(NAME xe_gemm.dense_w8_dpas.switch_default COMMAND test_dense_w8_dpas_switch unset 1)
  add_test(NAME xe_gemm.dense_w8_dpas.switch_empty COMMAND test_dense_w8_dpas_switch empty 1)
  add_test(NAME xe_gemm.dense_w8_dpas.switch_on COMMAND test_dense_w8_dpas_switch 1 1)
  add_test(NAME xe_gemm.dense_w8_dpas.switch_true COMMAND test_dense_w8_dpas_switch true 1)
  add_test(NAME xe_gemm.dense_w8_dpas.switch_off COMMAND test_dense_w8_dpas_switch 0 0)
  add_test(NAME xe_gemm.dense_w8_dpas.switch_false COMMAND test_dense_w8_dpas_switch false 0)
  add_test(NAME xe_gemm.dense_w8_dpas.switch_junk COMMAND test_dense_w8_dpas_switch yes-please 0)
  add_test(NAME xe_gemm.dense_w8_dpas.min_m_2 COMMAND test_dense_w8_dpas_switch 1 1 2 2)
  add_test(NAME xe_gemm.dense_w8_dpas.min_m_3 COMMAND test_dense_w8_dpas_switch 1 1 3 3)
  add_test(NAME xe_gemm.dense_w8_dpas.min_m_8 COMMAND test_dense_w8_dpas_switch 1 1 8 8)
  add_test(NAME xe_gemm.dense_w8_dpas.min_m_1_invalid COMMAND test_dense_w8_dpas_switch 1 1 1 8)
  add_test(NAME xe_gemm.dense_w8_dpas.min_m_99_invalid COMMAND test_dense_w8_dpas_switch 1 1 99 8)
  add_test(NAME xe_gemm.dense_w8_dpas.min_m_junk_invalid COMMAND test_dense_w8_dpas_switch 1 1 abc 8)
endif()

# v4.0: decode kernels for the live W6_XE weights and hc_up W8 (`xe_w6_decode.cl`).
if(Python3_Interpreter_FOUND AND Threads_FOUND AND TARGET arcjet_xe_mtp AND TARGET arcjet_pack_lib)
  set(_w6_decode_dir "${CMAKE_CURRENT_BINARY_DIR}/w6_decode")
  add_custom_command(
    OUTPUT "${_w6_decode_dir}/xe_w6_decode.inc" "${_w6_decode_dir}/w6_old.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_w6_decode_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_w6_decode.cl" "*" "${_w6_decode_dir}/xe_w6_decode.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_small_m_matmul_w6_xe_m4_v18,mtp_small_m_matmul_w6_xe_v18"
            "${_w6_decode_dir}/w6_old.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_w6_decode.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_v18_macros.h"
    VERBATIM
  )
  add_executable(test_w6_decode_emu w6_decode/test_cl_emu.cpp
    "${_w6_decode_dir}/xe_w6_decode.inc" "${_w6_decode_dir}/w6_old.inc")
  target_include_directories(test_w6_decode_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/tests/xe_seq" "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp" "${_w6_decode_dir}")
  target_compile_options(test_w6_decode_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_w6_decode_emu PRIVATE arcjet_xe_mtp arcjet_pack_lib arcjet_cpu_ops Threads::Threads)
  foreach(_t selection_per_m w6_matches_cpu_and_old hc_up_matches_cpu non_finite_inputs)
    add_test(NAME xe_gemm.w6_decode.${_t} COMMAND test_w6_decode_emu --filter ${_t})
    set_tests_properties(xe_gemm.w6_decode.${_t} PROPERTIES PROCESSORS 4)
  endforeach()

  add_executable(test_w6_decode_switch w6_decode/test_switch.cpp)
  target_link_libraries(test_w6_decode_switch PRIVATE arcjet_xe_mtp)
  foreach(_c "unset;1" "empty;1" "1;1" "true;1" "0;0" "off;0" "yes-please;0")
    list(GET _c 0 _v)
    list(GET _c 1 _want)
    add_test(NAME xe_gemm.w6_decode.switch_${_v} COMMAND test_w6_decode_switch ${_v} ${_want})
  endforeach()

  if(ARCJET_ENABLE_GPU)
    add_executable(test_w6_decode_gpu w6_decode/test_gpu.cpp)
    target_include_directories(test_w6_decode_gpu PRIVATE "${CMAKE_SOURCE_DIR}/tests")
    target_link_libraries(test_w6_decode_gpu PRIVATE arcjet_runtime arcjet_xe_kernels arcjet_pack_lib)
    add_test(NAME xe_gemm.w6_decode.gpu COMMAND test_w6_decode_gpu)
  endif()
endif()

# T06 (v2.0): diagnostics for the W4 `dpas` expert-union kernels. Not part of `all` or ctest: they
# need the full model or an exclusive GPU window.
if(ARCJET_ENABLE_GPU AND TARGET arcjet_xe_mtp AND TARGET arcjet_pack_lib)
  add_executable(moe_w4_dpas_act_error EXCLUDE_FROM_ALL moe_w4_dpas/act_error_main.cpp)
  target_link_libraries(moe_w4_dpas_act_error PRIVATE arcjet_xe_mtp arcjet_pack_lib arcjet_runtime Threads::Threads)
  add_executable(moe_w4_dpas_dispatch_bench EXCLUDE_FROM_ALL moe_w4_dpas/dispatch_bench_main.cpp)
  target_include_directories(moe_w4_dpas_dispatch_bench PRIVATE ${CMAKE_SOURCE_DIR}/src/runtime/cmdlist)
  target_link_libraries(moe_w4_dpas_dispatch_bench PRIVATE arcjet_xe_mtp arcjet_cmdlist arcjet_pack_lib arcjet_runtime Threads::Threads)
endif()
if(ARCJET_ENABLE_GPU AND TARGET arcjet_qwen4)
  add_executable(moe_w4_dpas_probe EXCLUDE_FROM_ALL
    moe_w4_dpas/moe_probe_main.cpp
    moe_w4_dpas/capture_wrap.cpp
    moe_w4_dpas/launch_count.cpp
  )
  target_link_libraries(moe_w4_dpas_probe PRIVATE arcjet_server_lib arcjet_qwen4 arcjet_parity Threads::Threads)
  target_link_options(moe_w4_dpas_probe PRIVATE
    "LINKER:--wrap=_ZN6arcjet2xe4gemm18moe_swiglu_prefillERKNS0_13XeExecContextERKNS0_15QuantMatrixViewES7_S7_PKjPKfjjSB_PfSC_SC_SC_"
    "LINKER:--wrap=zeCommandListAppendLaunchKernel" "LINKER:--wrap=zeCommandListAppendBarrier"
  )
endif()
