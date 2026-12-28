add_executable(test_runtime_guards test_runtime_guards.cpp)
target_include_directories(test_runtime_guards PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_runtime_guards PRIVATE
  arcjet_runtime
  arcjet_engram_prefetch
  arcjet_format_io
  arcjet_cpu_ops
)
add_test(NAME gpu_naive.runtime_guards COMMAND test_runtime_guards)

if(ARCJET_ENABLE_GPU)
  add_executable(test_gpu_quant_gemv_gemm test_gpu_quant_gemv_gemm.cpp)
  target_include_directories(test_gpu_quant_gemv_gemm PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(test_gpu_quant_gemv_gemm PRIVATE
    arcjet_runtime
    arcjet_xe_kernels
    arcjet_cpu_ops
  )
  add_test(NAME gpu_naive.quant_gemv_gemm COMMAND test_gpu_quant_gemv_gemm)

  add_executable(test_gpu_seq_ops test_gpu_seq_ops.cpp)
  target_include_directories(test_gpu_seq_ops PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(test_gpu_seq_ops PRIVATE
    arcjet_runtime
    arcjet_xe_kernels
    arcjet_cpu_ops
  )
  add_test(NAME gpu_naive.seq_ops COMMAND test_gpu_seq_ops)

  add_executable(test_gpu_mini_qwen4 test_gpu_mini_qwen4.cpp)
  target_include_directories(test_gpu_mini_qwen4 PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(test_gpu_mini_qwen4 PRIVATE
    arcjet_qwen4
    arcjet_pack_lib
    arcjet_cpu_ops
    arcjet_parity
  )
  add_test(NAME gpu_naive.mini_qwen4 COMMAND test_gpu_mini_qwen4)
endif()
