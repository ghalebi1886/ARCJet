arcjet_compile_cl_aot(
  TARGET xe_gemv_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/src/kernels/xe/common -cl-mad-enable -cl-no-signed-zeros"
  STREAM_BYPASS_L2 ON
  INTERNAL_OPTIONS "-cl-store-cache-default=2"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_gemv_opt.cl"
  DEPENDS "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
)

arcjet_compile_cl_aot(
  TARGET xe_gemv_naive_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/src/kernels/xe/common -cl-mad-enable -cl-no-signed-zeros"
  INTERNAL_OPTIONS "-cl-store-cache-default=2"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_gemv_naive.cl"
  DEPENDS "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
)

arcjet_compile_cl_aot(
  TARGET xe_token_select_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/src/kernels/xe/common"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_token_select.cl"
)

arcjet_compile_cl_aot(
  TARGET xe_screened_lm_head_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/src/kernels/xe/common -cl-mad-enable -cl-no-signed-zeros"
  STREAM_BYPASS_L2 ON
  INTERNAL_OPTIONS "-cl-store-cache-default=2"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_screened_lm_head.cl"
  DEPENDS "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
)

add_library(arcjet_xe_gemv STATIC
  xe_gemv_dispatch.cpp
  xe_screened_lm_head.cpp
  xe_two_level_head.cpp
  xe_token_select.cpp
)

add_dependencies(arcjet_xe_gemv xe_gemv_aot xe_gemv_naive_aot xe_token_select_aot xe_screened_lm_head_aot)

target_include_directories(arcjet_xe_gemv
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${CMAKE_SOURCE_DIR}/src/kernels/xe/common"
)

target_link_libraries(arcjet_xe_gemv
  PUBLIC arcjet_headers arcjet_runtime arcjet_xe_seq
)
