arcjet_compile_cl_aot(
  TARGET xe_dflash2_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/src/kernels/xe/common -cl-mad-enable -cl-no-signed-zeros"
  INTERNAL_OPTIONS "-cl-store-cache-default=2"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/dflash2_ops.cl"
  DEPENDS "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
)

add_library(arcjet_xe_dflash2 STATIC
  xe_dflash2_dispatch.cpp
)

add_dependencies(arcjet_xe_dflash2 xe_dflash2_aot)

target_include_directories(arcjet_xe_dflash2
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${CMAKE_SOURCE_DIR}/src/kernels/xe/common"
)

target_link_libraries(arcjet_xe_dflash2
  PUBLIC arcjet_headers arcjet_runtime
)
