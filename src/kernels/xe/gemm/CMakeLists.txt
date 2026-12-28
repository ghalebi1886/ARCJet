arcjet_compile_cl_aot(
  TARGET xe_gemm_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/src/kernels/xe/common -cl-fast-relaxed-math -ze-opt-large-register-file"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_gemm_naive.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_gemm_xmx.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_gemm_moe.cl"
  DEPENDS "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
)

arcjet_compile_cl_aot(
  TARGET xe_gemm_moe_m16_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/src/kernels/xe/common -cl-fast-relaxed-math"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_gemm_moe_m16.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_gemm_moe_w4a16.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_gemm_slm_a.cl"
  DEPENDS "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
)

arcjet_compile_cl_aot(
  TARGET xe_gemm_small_m_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/src/kernels/xe/common -cl-fast-relaxed-math"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_gemm_small_m.cl"
  DEPENDS "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
)

# No fast-math: the products must round like the kernels they replace, and x * (rms_inv * w) must not be regrouped.
arcjet_compile_cl_aot(
  TARGET xe_hc_prefill_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/src/kernels/xe/common"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_hc_prefill.cl"
  DEPENDS "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
)

add_library(arcjet_xe_gemm STATIC
  xe_gemm_dispatch.cpp
)

add_dependencies(arcjet_xe_gemm xe_gemm_aot xe_gemm_moe_m16_aot xe_gemm_small_m_aot xe_hc_prefill_aot)

target_include_directories(arcjet_xe_gemm
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${CMAKE_SOURCE_DIR}/src/kernels/xe/common"
)

target_link_libraries(arcjet_xe_gemm
  PUBLIC arcjet_headers arcjet_runtime arcjet_xe_gemv arcjet_xe_seq
)
