# V03: vision tower kernels for Arc 140T (arl-h). arcjet_compile_cl_aot is a no-op target when
# ARCJET_ENABLE_GPU is OFF (macOS host builds); with the GPU build the binaries land in
# ${CMAKE_BINARY_DIR}/xe_bins, where ZeModuleCache looks for them.
# -ze-opt-large-register-file: vision_attention_xmx keeps 72 output, 40 query and 16 score
# registers live next to the key and value tiles it loads (about 210 at SIMD8 if every key load of
# a step is in flight), more than the 128-register file holds.
arcjet_compile_cl_aot(
  TARGET xe_vision_aot
  OUTPUT_DIR "${CMAKE_BINARY_DIR}/xe_bins"
  OPTIONS "-ze-opt-large-register-file"
  SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/vision_encoder.cl"
)
