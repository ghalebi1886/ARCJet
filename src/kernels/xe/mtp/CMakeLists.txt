arcjet_compile_cl_aot(
  TARGET xe_mtp_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/src/kernels/xe/common -I${CMAKE_CURRENT_SOURCE_DIR} -cl-mad-enable -cl-no-signed-zeros"
  INTERNAL_OPTIONS "-cl-store-cache-default=2"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_mtp_ops.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_moe_w4_dpas.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_dense_w8_dpas.cl"
  DEPENDS
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_router_tail_policy.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_mtp_v18_macros.h"
)

arcjet_compile_cl_aot(
  TARGET xe_moe_w4_fused_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/src/kernels/xe/common -I${CMAKE_CURRENT_SOURCE_DIR} -cl-mad-enable -cl-no-signed-zeros"
  STREAM_BYPASS_L2 ON
  INTERNAL_OPTIONS "-cl-store-cache-default=2"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_moe_w4_fused.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_w6_decode.cl"
  DEPENDS
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
)

add_library(arcjet_xe_mtp STATIC
  xe_mtp_dispatch.cpp
  xe_moe_w4_dpas.cpp
  xe_moe_w4_fused.cpp
  xe_dense_w8_dpas.cpp
  xe_w6_decode.cpp
)

add_dependencies(arcjet_xe_mtp xe_mtp_aot xe_moe_w4_fused_aot)

target_include_directories(arcjet_xe_mtp
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${CMAKE_SOURCE_DIR}/src/kernels/xe/common"
)

target_link_libraries(arcjet_xe_mtp
  PUBLIC arcjet_headers arcjet_runtime
)
