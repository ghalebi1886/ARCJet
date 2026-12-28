arcjet_compile_cl_aot(
  TARGET xe_xt_ops_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/include -I${CMAKE_SOURCE_DIR}/src/kernels/xe/common -I${CMAKE_CURRENT_SOURCE_DIR} -cl-mad-enable -cl-no-signed-zeros"
  STREAM_BYPASS_L2 ON
  INTERNAL_OPTIONS "-cl-store-cache-default=2"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_xt_ops.cl"
  DEPENDS
    "${CMAKE_SOURCE_DIR}/include/arcjet/xt_tables.h"
)

arcjet_compile_cl_aot(
  TARGET xe_xt_viterbi_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/include -I${CMAKE_CURRENT_SOURCE_DIR} -cl-mad-enable -cl-no-signed-zeros"
  INTERNAL_OPTIONS "-cl-store-cache-default=2"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_xt_viterbi_enc.cl"
  DEPENDS
    "${CMAKE_SOURCE_DIR}/include/arcjet/xt_tables.h"
)

add_library(arcjet_xe_xt STATIC
  xe_xt_dispatch.cpp
)

add_dependencies(arcjet_xe_xt xe_xt_ops_aot xe_xt_viterbi_aot)

target_include_directories(arcjet_xe_xt
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${CMAKE_SOURCE_DIR}/src/kernels/xe/common"
)

target_link_libraries(arcjet_xe_xt
  PUBLIC arcjet_headers arcjet_runtime
)
