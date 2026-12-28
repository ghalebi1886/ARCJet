arcjet_compile_cl_aot(
  TARGET xe_seq_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_SOURCE_DIR}/src/kernels/xe/common -cl-mad-enable -cl-no-signed-zeros"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/hc_and_norm.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/engram_conv.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/deltanet_fused.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/deltanet_tape.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/deltanet_bf16.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/qsa_fused.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/qsa_prefill_xmx.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_fwht_ops.cl"
  DEPENDS
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_router_tail_policy.h"
)

# DeltaNet chunkwise prefill & QSA FSA XMX prefill keep large DPAS accumulator tiles in registers,
# so they are built in dedicated 256-GRF modules (other seq/decode kernels keep default 128-GRF).
arcjet_compile_cl_aot(
  TARGET xe_seq_chunk_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-I${CMAKE_CURRENT_SOURCE_DIR} -I${CMAKE_SOURCE_DIR}/src/kernels/xe/common -ze-opt-large-register-file -cl-mad-enable -cl-no-signed-zeros"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/deltanet_chunk.cl"
    "${CMAKE_CURRENT_SOURCE_DIR}/qsa_fsa_xmx.cl"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/qsa_fused.cl"
)

add_library(arcjet_xe_seq STATIC
  xe_seq_dispatch.cpp
  xe_fwht_dispatch.cpp
)

add_dependencies(arcjet_xe_seq xe_seq_aot xe_seq_chunk_aot)

target_include_directories(arcjet_xe_seq
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${CMAKE_SOURCE_DIR}/src/kernels/xe/common"
)

target_link_libraries(arcjet_xe_seq
  PUBLIC arcjet_headers arcjet_runtime
)
