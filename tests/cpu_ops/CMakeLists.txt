add_executable(test_dequant_and_matmul test_dequant_and_matmul.cpp)
target_include_directories(test_dequant_and_matmul PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_dequant_and_matmul PRIVATE arcjet_cpu_ops)
add_test(NAME cpu_ops.dequant_and_matmul COMMAND test_dequant_and_matmul)

add_executable(test_hyper_connection test_hyper_connection.cpp)
target_include_directories(test_hyper_connection PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_hyper_connection PRIVATE arcjet_cpu_ops)
add_test(NAME cpu_ops.hyper_connection COMMAND test_hyper_connection)

add_executable(test_hc_prefill_chain test_hc_prefill_chain.cpp)
target_include_directories(test_hc_prefill_chain PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_hc_prefill_chain PRIVATE arcjet_cpu_ops)
add_test(NAME cpu_ops.hc_prefill_chain COMMAND test_hc_prefill_chain)

add_executable(test_engram_ple test_engram_ple.cpp)
target_include_directories(test_engram_ple PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_engram_ple PRIVATE arcjet_cpu_ops)
add_test(NAME cpu_ops.engram_ple COMMAND test_engram_ple)

add_executable(test_deltanet test_deltanet.cpp)
target_include_directories(test_deltanet PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_deltanet PRIVATE arcjet_cpu_ops)
add_test(NAME cpu_ops.deltanet COMMAND test_deltanet)

add_executable(test_qsa_and_indexer test_qsa_and_indexer.cpp)
target_include_directories(test_qsa_and_indexer PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_qsa_and_indexer PRIVATE arcjet_cpu_ops)
add_test(NAME cpu_ops.qsa_and_indexer COMMAND test_qsa_and_indexer)

add_executable(test_moe_and_mtp test_moe_and_mtp.cpp)
target_include_directories(test_moe_and_mtp PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_moe_and_mtp PRIVATE arcjet_cpu_ops)
add_test(NAME cpu_ops.moe_and_mtp COMMAND test_moe_and_mtp)

find_package(Python3 COMPONENTS Interpreter QUIET)
find_package(Threads QUIET)
if(Python3_Interpreter_FOUND AND Threads_FOUND)
  set(_v16_emu_dir "${CMAKE_CURRENT_BINARY_DIR}/v16_cl_emu")
  add_custom_command(
    OUTPUT "${_v16_emu_dir}/deltanet_bf16_kernels.inc"
           "${_v16_emu_dir}/qsa_v16_kernels.inc"
           "${_v16_emu_dir}/hc_v16_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_v16_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_bf16.cl"
            "*"
            "${_v16_emu_dir}/deltanet_bf16_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            --inline-fns "u16_to_f32,wg_reduce_sum_64_sg16,qsa_wg_reduce_max_64_sg16"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
            "qsa_indexer_k_pool_kernel,qsa_indexer_k_pool_i8_kernel,qsa_indexer_scores_i8_xmx_prefill_kernel,qsa_indexer_select_from_scores_kernel,qsa_indexer_select_compact_from_scores_kernel,qsa_indexer_q_kraw_kpool_i8_decode_kernel,qsa_indexer_k_pool_i8_append_kernel,qsa_indexer_scores_i8_verify_kernel,qsa_radix_hist_part_kernel,qsa_radix_hist_reduce_kernel,qsa_radix_part_count_kernel,qsa_radix_part_emit_kernel"
            "${_v16_emu_dir}/qsa_v16_kernels.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            --inline-fns "sigmoid_f,wg_reduce_sum_128_sg16,wg_reduce_max_128_sg16,wg_reduce_max_64_sg16"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/hc_and_norm.cl"
            "hc_mix_collapse_rms_norm_f4_kernel,hc_mix_collapse_rms_norm_generic_kernel"
            "${_v16_emu_dir}/hc_v16_kernels.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_bf16.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/qsa_fused.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/hc_and_norm.cl"
    VERBATIM
  )
  add_executable(test_v16_seq_kernels_cl_emu
    test_v16_seq_kernels_cl_emu.cpp
    "${_v16_emu_dir}/deltanet_bf16_kernels.inc"
    "${_v16_emu_dir}/qsa_v16_kernels.inc"
    "${_v16_emu_dir}/hc_v16_kernels.inc"
  )
  target_include_directories(test_v16_seq_kernels_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_SOURCE_DIR}/tests/xe_seq"
    "${_v16_emu_dir}"
  )
  target_compile_options(test_v16_seq_kernels_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_v16_seq_kernels_cl_emu PRIVATE arcjet_cpu_ops Threads::Threads)
  add_test(NAME cpu_ops.v16_seq_kernels_cl_emu COMMAND test_v16_seq_kernels_cl_emu)
  set_tests_properties(cpu_ops.v16_seq_kernels_cl_emu PROPERTIES PROCESSORS 4)
endif()

add_executable(test_v16_seq_dispatch_host test_v16_seq_dispatch_host.cpp)
target_include_directories(test_v16_seq_dispatch_host PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v16_seq_dispatch_host PRIVATE arcjet_headers arcjet_xe_seq)
add_test(NAME cpu_ops.v16_seq_dispatch_host COMMAND test_v16_seq_dispatch_host)

find_package(Threads REQUIRED)
add_executable(test_hetero_moe_split test_hetero_moe_split.cpp)
target_include_directories(test_hetero_moe_split PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_hetero_moe_split PRIVATE arcjet_runtime arcjet_cpu_ops Threads::Threads)
add_test(NAME cpu_ops.hetero_moe_split COMMAND test_hetero_moe_split)
