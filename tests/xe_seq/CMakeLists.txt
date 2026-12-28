add_executable(test_xe_seq_host test_xe_seq_host.cpp)
target_include_directories(test_xe_seq_host PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_xe_seq_host PRIVATE
  arcjet_headers
  arcjet_xe_seq
  arcjet_cpu_ops
)
add_test(NAME xe_seq.host_guard COMMAND test_xe_seq_host)

# Ticket 14: CPU execution of the production delta-tape kernel text (deltanet_tape.cl) next to the
# production in-place reference kernels, through a tiny OpenCL-C-as-C++ shim. Needs python3 only to
# copy two kernels out of their .cl files; skipped (with a status line) when python3 is missing.
find_package(Python3 COMPONENTS Interpreter QUIET)
find_package(Threads QUIET)
if(Python3_Interpreter_FOUND AND Threads_FOUND)
  set(_cl_emu_dir "${CMAKE_CURRENT_BINARY_DIR}/cl_emu")
  add_custom_command(
    OUTPUT "${_cl_emu_dir}/inplace_kernel.inc"
           "${_cl_emu_dir}/inplace_v2_kernel.inc"
           "${_cl_emu_dir}/advance_kernel.inc"
           "${_cl_emu_dir}/dn_conv_kernels.inc"
           "${_cl_emu_dir}/engram_conv_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_fused.cl"
            deltanet_recurrent_f4_kernel "${_cl_emu_dir}/inplace_kernel.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_fused.cl"
            deltanet_recurrent_f4_v2_kernel "${_cl_emu_dir}/inplace_v2_kernel.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            mtp_conv1d_state_advance_kernel "${_cl_emu_dir}/advance_kernel.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_fused.cl"
            "causal_conv1d_silu_k4_kernel,causal_conv1d_silu_tree_k4_kernel"
            "${_cl_emu_dir}/dn_conv_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/engram_conv.cl"
            "engram_dilated_conv_add_k4d3_kernel,engram_dilated_conv_add_tree_k4d3_kernel"
            "${_cl_emu_dir}/engram_conv_kernels.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_fused.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/engram_conv.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
    VERBATIM
  )
  add_executable(test_deltanet_tape_cl_emu
    test_deltanet_tape_cl_emu.cpp
    "${_cl_emu_dir}/inplace_kernel.inc"
    "${_cl_emu_dir}/inplace_v2_kernel.inc"
    "${_cl_emu_dir}/advance_kernel.inc"
    "${_cl_emu_dir}/dn_conv_kernels.inc"
    "${_cl_emu_dir}/engram_conv_kernels.inc"
  )
  target_include_directories(test_deltanet_tape_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq"
    "${_cl_emu_dir}"
  )
  # IEEE semantics on purpose: the bitwise-equality argument assumes no fused multiply-add other
  # than the explicit fma() calls in the kernel source.
  target_compile_options(test_deltanet_tape_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_deltanet_tape_cl_emu PRIVATE Threads::Threads)
  add_test(NAME xe_seq.tape_cl_emu COMMAND test_deltanet_tape_cl_emu)

  add_custom_command(
    OUTPUT "${_cl_emu_dir}/qsa_t39_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
            "qsa_indexer_scores_prefill_kernel,qsa_indexer_scores_xmx_prefill_kernel,qsa_indexer_select_from_scores_kernel,qsa_indexer_select_compact_from_scores_kernel,qsa_flash_prefill_gqa_masked_kernel,qsa_flash_prefill_gqa_compact_kernel,qsa_flash_compact_sg16_kernel,qsa_flash_prefill_gqa_masked_q8g32_kernel,qsa_flash_prefill_gqa_compact_q8g32_kernel,qsa_flash_decode_sg16_q8g32_kernel,qsa_flash_compact_sg16_q8g32_kernel"
            "${_cl_emu_dir}/qsa_t39_kernels.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
    VERBATIM
  )
  add_executable(test_qsa_t39_cl_emu
    test_qsa_t39_cl_emu.cpp
    "${_cl_emu_dir}/qsa_t39_kernels.inc"
  )
  target_include_directories(test_qsa_t39_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_cl_emu_dir}"
  )
  target_compile_options(test_qsa_t39_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_qsa_t39_cl_emu PRIVATE arcjet_cpu_ops Threads::Threads)
  add_test(NAME xe_seq.qsa_t39_cl_emu COMMAND test_qsa_t39_cl_emu)

  add_custom_command(
    OUTPUT "${_cl_emu_dir}/qsa_prefill_xmx.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_prefill_xmx.cl" "*"
            "${_cl_emu_dir}/qsa_prefill_xmx.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_prefill_xmx.cl"
    VERBATIM
  )
  add_executable(test_qsa_prefill_xmx_cl_emu test_qsa_prefill_xmx_cl_emu.cpp
    "${_cl_emu_dir}/qsa_t39_kernels.inc" "${_cl_emu_dir}/qsa_prefill_xmx.inc")
  target_include_directories(test_qsa_prefill_xmx_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_CURRENT_SOURCE_DIR}" "${_cl_emu_dir}")
  target_compile_options(test_qsa_prefill_xmx_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_qsa_prefill_xmx_cl_emu PRIVATE arcjet_cpu_ops Threads::Threads)
  add_test(NAME xe_seq.qsa_prefill_xmx_cl_emu COMMAND test_qsa_prefill_xmx_cl_emu)
  set_tests_properties(xe_seq.qsa_prefill_xmx_cl_emu PROPERTIES PROCESSORS 4)
  set_tests_properties(xe_seq.qsa_t39_cl_emu PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_cl_emu_dir}/dn_prep_gates_kernel.inc" "${_cl_emu_dir}/dn_chunk_t39_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_fused.cl"
            "deltanet_prep_gates_kernel"
            "${_cl_emu_dir}/dn_prep_gates_kernel.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_chunk.cl"
            "*"
            "${_cl_emu_dir}/dn_chunk_t39_kernels.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_fused.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_chunk.cl"
    VERBATIM
  )
  add_executable(test_dn_t39_cl_emu
    test_dn_t39_cl_emu.cpp
    "${_cl_emu_dir}/dn_prep_gates_kernel.inc"
    "${_cl_emu_dir}/dn_chunk_t39_kernels.inc"
  )
  target_include_directories(test_dn_t39_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq"
    "${_cl_emu_dir}"
  )
  target_compile_options(test_dn_t39_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_dn_t39_cl_emu PRIVATE arcjet_cpu_ops Threads::Threads)
  add_test(NAME xe_seq.dn_t39_cl_emu COMMAND test_dn_t39_cl_emu)
  set_tests_properties(xe_seq.dn_t39_cl_emu PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_cl_emu_dir}/qsa_tree_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
            "qsa_prepare_qkv_fused_kernel,qsa_prepare_qkv_q8g32_kernel,qsa_indexer_q_kraw_fused_kernel,qsa_indexer_k_pool_kernel,qsa_indexer_scores_kernel,qsa_indexer_select_from_scores_kernel,qsa_flash_decode_gqa8_split_kernel,qsa_flash_decode_gqa8_split_q8g32_kernel,qsa_flash_decode_gqa8_reduce_kernel,qsa_flash_decode_sg16_kernel,qsa_flash_decode_sg16_q8g32_kernel,qsa_prepare_qkv_tree_fused_kernel,qsa_prepare_qkv_tree_q8g32_kernel,qsa_indexer_q_kraw_tree_fused_kernel,qsa_indexer_scores_tree_kernel,qsa_indexer_select_tree_from_scores_kernel,qsa_flash_decode_gqa8_split_tree_kernel,qsa_flash_decode_gqa8_split_tree_q8g32_kernel,qsa_flash_decode_sg16_tree_kernel,qsa_flash_decode_sg16_tree_q8g32_kernel,qsa_tree_kv_compact_kernel"
            "${_cl_emu_dir}/qsa_tree_kernels.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
    VERBATIM
  )
  add_executable(test_qsa_tree_cl_emu
    test_qsa_tree_cl_emu.cpp
    "${_cl_emu_dir}/qsa_tree_kernels.inc"
  )
  target_include_directories(test_qsa_tree_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_cl_emu_dir}"
  )
  target_compile_options(test_qsa_tree_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_qsa_tree_cl_emu PRIVATE arcjet_cpu_ops Threads::Threads)
  add_test(NAME xe_seq.qsa_tree_cl_emu COMMAND test_qsa_tree_cl_emu)
  set_tests_properties(xe_seq.qsa_tree_cl_emu PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_cl_emu_dir}/qsa_v14_p2_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
            "qsa_indexer_scores_prefill_kernel,qsa_indexer_scores_kernel,qsa_indexer_select_from_scores_kernel,qsa_flash_decode_gqa8_reduce_kernel,qsa_flash_decode_gqa8_split_q8g32_kernel,qsa_flash_decode_gqa8_split_q8g32_legacy_kernel,qsa_flash_prefill_gqa_compact_kernel,qsa_flash_prefill_gqa_compact_q8g32_kernel,qsa_fsa_build_union_kernel,qsa_fsa_prefill_gqa8_xmx_q8g32_kernel,qsa_fsa_prefill_gqa8_xmx_fp16_kernel,qsa_indexer_scores_xmx_lowslm_prefill_kernel,qsa_indexer_k_pool_i8_kernel,qsa_indexer_scores_i8_xmx_prefill_kernel,qsa_hisa_build_superpool_kernel,qsa_hisa_coarse_select_kernel,qsa_hisa_fine_select_compact_kernel,qsa_flash_verify_gqa8_split_q8g32_kernel"
            "${_cl_emu_dir}/qsa_v14_p2_kernels.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
    VERBATIM
  )
  add_executable(test_v14_qsa_fsa_hisa_cl_emu
    test_v14_qsa_fsa_hisa_cl_emu.cpp
    "${_cl_emu_dir}/qsa_v14_p2_kernels.inc"
  )
  target_include_directories(test_v14_qsa_fsa_hisa_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_cl_emu_dir}"
  )
  target_compile_options(test_v14_qsa_fsa_hisa_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_v14_qsa_fsa_hisa_cl_emu PRIVATE arcjet_cpu_ops Threads::Threads)
  add_test(NAME xe_seq.v14_qsa_fsa_hisa_cl_emu COMMAND test_v14_qsa_fsa_hisa_cl_emu)
  set_tests_properties(xe_seq.v14_qsa_fsa_hisa_cl_emu PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_cl_emu_dir}/qsa_v14_p3_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
            "qsa_flash_decode_gqa8_reduce_kernel,qsa_fsa_prefill_gqa8_xmx_q8g32_kernel,qsa_flash_verify_gqa8_split_q8g32_kernel,qsa_prepare_qkv_paged_kernel,qsa_prepare_qkv_q8g32_paged_kernel,qsa_indexer_q_kraw_paged_kernel,qsa_indexer_k_pool_paged_kernel,qsa_indexer_scores_paged_kernel,qsa_flash_decode_gqa8_split_paged_kernel,qsa_flash_decode_gqa8_split_q8g32_paged_kernel,qsa_flash_compact_sg16_paged_kernel,qsa_flash_compact_sg16_q8g32_paged_kernel,qsa_prepare_qkv_nvfp4_kernel,qsa_flash_decode_gqa8_split_nvfp4_kernel,qsa_flash_prefill_nvfp4_kernel"
            "${_cl_emu_dir}/qsa_v14_p3_kernels.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
    VERBATIM
  )
  add_executable(test_v14_paged_fwht_nvfp4_cl_emu
    test_v14_paged_fwht_nvfp4_cl_emu.cpp
    "${_cl_emu_dir}/qsa_v14_p3_kernels.inc"
  )
  target_include_directories(test_v14_paged_fwht_nvfp4_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_cl_emu_dir}"
  )
  target_compile_options(test_v14_paged_fwht_nvfp4_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_v14_paged_fwht_nvfp4_cl_emu PRIVATE arcjet_cpu_ops Threads::Threads)
  add_test(NAME xe_seq.v14_paged_fwht_nvfp4_cl_emu COMMAND test_v14_paged_fwht_nvfp4_cl_emu)
  set_tests_properties(xe_seq.v14_paged_fwht_nvfp4_cl_emu PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_cl_emu_dir}/hc_fused_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            --inline-fns "sigmoid_f,wg_reduce_sum_128_sg16"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/hc_and_norm.cl"
            "hc_combine_rms_norm_f4_kernel,shared_expert_gate_add_f4_kernel,shared_gate_hc_combine_rms_norm_f4_kernel"
            "${_cl_emu_dir}/hc_fused_kernels.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/hc_and_norm.cl"
    VERBATIM
  )
  add_executable(test_v14_hc_fused_cl_emu
    test_v14_hc_fused_cl_emu.cpp
    "${_cl_emu_dir}/hc_fused_kernels.inc"
  )
  target_include_directories(test_v14_hc_fused_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_cl_emu_dir}"
  )
  target_compile_options(test_v14_hc_fused_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_v14_hc_fused_cl_emu PRIVATE Threads::Threads)
  add_test(NAME xe_seq.v14_hc_fused_cl_emu COMMAND test_v14_hc_fused_cl_emu)
  set_tests_properties(xe_seq.v14_hc_fused_cl_emu PROPERTIES PROCESSORS 4)

  add_executable(test_v14_dn_c64_xmx_cl_emu
    test_v14_dn_c64_xmx_cl_emu.cpp
    "${_cl_emu_dir}/dn_prep_gates_kernel.inc"
    "${_cl_emu_dir}/dn_chunk_t39_kernels.inc"
  )
  target_include_directories(test_v14_dn_c64_xmx_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq"
    "${_cl_emu_dir}"
  )
  target_compile_options(test_v14_dn_c64_xmx_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_v14_dn_c64_xmx_cl_emu PRIVATE arcjet_cpu_ops Threads::Threads)
  add_test(NAME xe_seq.v14_dn_c64_xmx_cl_emu COMMAND test_v14_dn_c64_xmx_cl_emu)
  set_tests_properties(xe_seq.v14_dn_c64_xmx_cl_emu PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_cl_emu_dir}/qsa_v17_compact_split_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
            "qsa_flash_compact_gqa8_split_q8g32_kernel,qsa_flash_decode_gqa8_split_q8g32_kernel,qsa_flash_decode_gqa8_reduce_kernel"
            "${_cl_emu_dir}/qsa_v17_compact_split_kernels.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
    VERBATIM
  )
  add_executable(test_v17_qsa_compact_split_cl_emu
    test_v17_qsa_compact_split_cl_emu.cpp
    "${_cl_emu_dir}/qsa_v17_compact_split_kernels.inc"
  )
  target_include_directories(test_v17_qsa_compact_split_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_cl_emu_dir}"
  )
  target_compile_options(test_v17_qsa_compact_split_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_v17_qsa_compact_split_cl_emu PRIVATE
    arcjet_xe_seq
    arcjet_cpu_ops
    Threads::Threads
  )
  add_test(NAME xe_seq.v17_qsa_compact_split_cl_emu COMMAND test_v17_qsa_compact_split_cl_emu)
  set_tests_properties(xe_seq.v17_qsa_compact_split_cl_emu PROPERTIES PROCESSORS 4)

  add_custom_command(
    OUTPUT "${_cl_emu_dir}/v18_t03_dn_tape_kernels.inc"
           "${_cl_emu_dir}/v18_t03_dn_ref_kernels.inc"
           "${_cl_emu_dir}/v18_t03_qsa_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_tape.cl"
            "*"
            "${_cl_emu_dir}/v18_t03_dn_tape_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_fused.cl"
            "deltanet_recurrent_f4_kernel"
            "${_cl_emu_dir}/v18_t03_dn_ref_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
            "qsa_prepare_qkv_q8g32_kernel,qsa_prepare_qkv_tree_q8g32_kernel,qsa_indexer_q_kraw_fused_kernel,qsa_indexer_q_kraw_tree_fused_kernel,qsa_indexer_k_pool_i8_append_kernel,qsa_indexer_scores_i8_verify_kernel,qsa_indexer_scores_i8_tree_kernel,qsa_indexer_scores_tree_overlap_kernel,qsa_indexer_select_compact_from_scores_kernel,qsa_indexer_select_compact_tree_from_scores_kernel,qsa_flash_compact_gqa8_split_q8g32_kernel,qsa_flash_compact_gqa8_split_tree_q8g32_kernel,qsa_flash_decode_gqa8_split_tree_q8g32_kernel,qsa_flash_decode_gqa8_reduce_kernel,qsa_tree_kv_compact_kernel,qsa_tree_kv_compact_paged_kernel"
            "${_cl_emu_dir}/v18_t03_qsa_kernels.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_tape.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_fused.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
    VERBATIM
  )
  add_executable(test_v18_treewy_lazy_and_compact_tree_qsa
    test_v18_treewy_lazy_and_compact_tree_qsa.cpp
    "${_cl_emu_dir}/v18_t03_dn_tape_kernels.inc"
    "${_cl_emu_dir}/v18_t03_dn_ref_kernels.inc"
    "${_cl_emu_dir}/v18_t03_qsa_kernels.inc"
  )
  target_include_directories(test_v18_treewy_lazy_and_compact_tree_qsa PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_cl_emu_dir}"
  )
  target_compile_options(test_v18_treewy_lazy_and_compact_tree_qsa PRIVATE -ffp-contract=off)
  target_link_libraries(test_v18_treewy_lazy_and_compact_tree_qsa PRIVATE
    arcjet_xe_seq
    arcjet_cpu_ops
    Threads::Threads
  )
  add_test(NAME xe_seq.v18_treewy_lazy_and_compact_tree_qsa
           COMMAND test_v18_treewy_lazy_and_compact_tree_qsa)
  set_tests_properties(xe_seq.v18_treewy_lazy_and_compact_tree_qsa PROPERTIES PROCESSORS 4)

  # v1.9 T04: Exact dual-tier M = 1..16 MoE expert-union host contract & CL emulation tests.
  add_custom_command(
    OUTPUT "${_cl_emu_dir}/v19_dual_tier_moe_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_moe_build_expert_union_v18_kernel,mtp_moe_build_expert_union_dual_tier_kernel,mtp_eu_gate_up_swiglu_w4_xe_v4_v18,mtp_eu_down_w4_xe_v4_v18,mtp_eu_gate_up_swiglu_w4_xe_xmx,mtp_eu_down_w4_xe_xmx,mtp_eu_gate_up_swiglu_w8_xe_xmx,mtp_eu_down_w8_xe_xmx,mtp_expert_union_reduce_kernel"
            "${_cl_emu_dir}/v19_dual_tier_moe_kernels.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
    VERBATIM
  )
  add_executable(test_v19_dual_tier_moe_cl_emu
    test_v19_dual_tier_moe_cl_emu.cpp
    "${_cl_emu_dir}/v19_dual_tier_moe_kernels.inc"
  )
  target_include_directories(test_v19_dual_tier_moe_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp"
    "${_cl_emu_dir}"
  )
  target_compile_options(test_v19_dual_tier_moe_cl_emu PRIVATE -ffp-contract=off)
  target_compile_definitions(test_v19_dual_tier_moe_cl_emu PRIVATE
    ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
  target_link_libraries(test_v19_dual_tier_moe_cl_emu PRIVATE
    arcjet_xe_mtp
    arcjet_cpu_ops
    Threads::Threads
  )
  add_test(NAME xe_seq.v19_dual_tier_moe_cl_emu COMMAND test_v19_dual_tier_moe_cl_emu)
  set_tests_properties(xe_seq.v19_dual_tier_moe_cl_emu PROPERTIES PROCESSORS 4)
  # V06 (vision/v06-mrope): production 3-axis M-RoPE kernels next to their legacy twins.
  add_custom_command(
    OUTPUT "${_cl_emu_dir}/v06_mrope_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            --inline-fns-any "sigmoid_f,u16_to_f32,f32_to_u16,wg_reduce_sum_64_sg16,qsa_wg_reduce_max_64_sg16,rope_neox_pair,mrope_axis_pos,rope_neox_pair_mrope,q8g32_sanitize_f32,q8g32_store_group_sg16,paged_kv_row,paged_pool_row"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
            "qsa_prepare_qkv_q8g32_kernel,qsa_prepare_qkv_q8g32_mrope_kernel,qsa_indexer_q_kraw_fused_kernel,qsa_indexer_q_kraw_fused_mrope_kernel,qsa_indexer_k_pool_kernel,qsa_indexer_k_pool_mrope_kernel,qsa_indexer_q_kraw_kpool_decode_kernel,qsa_indexer_q_kraw_kpool_decode_mrope_kernel,qsa_indexer_q_kraw_kpool_i8_decode_kernel,qsa_indexer_q_kraw_kpool_i8_decode_mrope_kernel,qsa_indexer_k_pool_i8_append_kernel,qsa_indexer_k_pool_i8_append_mrope_kernel"
            "${_cl_emu_dir}/v06_mrope_kernels.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
    VERBATIM
  )
  add_executable(test_v06_mrope_cl_emu
    test_v06_mrope_cl_emu.cpp
    "${_cl_emu_dir}/v06_mrope_kernels.inc"
  )
  target_include_directories(test_v06_mrope_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq"
    "${_cl_emu_dir}"
  )
  target_compile_options(test_v06_mrope_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_v06_mrope_cl_emu PRIVATE
    arcjet_xe_seq
    arcjet_cpu_ops
    Threads::Threads
  )
  add_test(NAME xe_seq.v06_mrope_cl_emu COMMAND test_v06_mrope_cl_emu)
  set_tests_properties(xe_seq.v06_mrope_cl_emu PROPERTIES PROCESSORS 4)

  # Wave 2 Track W2-2: Untied [4096] ssm_norm across all 4 DeltaNet kernels + online FWHT (256/512/2048/4096).
  add_custom_command(
    OUTPUT "${_cl_emu_dir}/dn_norm_gated_kernels.inc"
           "${_cl_emu_dir}/xe_fwht_ops_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            --inline-fns "wg_reduce_sum_32_sg16,wg_reduce_sum_64_sg16"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_fused.cl"
            "deltanet_norm_gated_f4_kernel,deltanet_norm_gated_generic_kernel"
            "${_cl_emu_dir}/dn_norm_gated_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/xe_fwht_ops.cl"
            "*"
            "${_cl_emu_dir}/xe_fwht_ops_kernels.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_fused.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/xe_fwht_ops.cl"
    VERBATIM
  )
  add_executable(test_ssm_norm_untied_and_fwht
    test_ssm_norm_untied_and_fwht.cpp
    "${_cl_emu_dir}/dn_norm_gated_kernels.inc"
    "${_cl_emu_dir}/dn_prep_gates_kernel.inc"
    "${_cl_emu_dir}/dn_chunk_t39_kernels.inc"
    "${_cl_emu_dir}/xe_fwht_ops_kernels.inc"
  )
  target_include_directories(test_ssm_norm_untied_and_fwht PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq"
    "${_cl_emu_dir}"
  )
  target_compile_options(test_ssm_norm_untied_and_fwht PRIVATE -ffp-contract=off)
  target_link_libraries(test_ssm_norm_untied_and_fwht PRIVATE
    arcjet_headers
    arcjet_xe_seq
    arcjet_cpu_ops
    Threads::Threads
  )
  add_test(NAME xe_seq.ssm_norm_untied_and_fwht COMMAND test_ssm_norm_untied_and_fwht)
  set_tests_properties(xe_seq.ssm_norm_untied_and_fwht PROPERTIES PROCESSORS 4)

else()
  message(STATUS "xe_seq.tape_cl_emu skipped (needs python3 + threads)")
endif()

if(ARCJET_ENABLE_GPU)
  add_executable(test_xe_seq test_xe_seq.cpp)
  target_include_directories(test_xe_seq PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(test_xe_seq PRIVATE
    arcjet_runtime
    arcjet_xe_seq
    arcjet_xe_mtp
    arcjet_cpu_ops
  )
  add_test(NAME xe_seq.parity COMMAND test_xe_seq)

  add_executable(bench_xe_seq bench_xe_seq.cpp)
  target_include_directories(bench_xe_seq PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(bench_xe_seq PRIVATE
    arcjet_runtime
    arcjet_xe_seq
    arcjet_cpu_ops
  )
endif()
