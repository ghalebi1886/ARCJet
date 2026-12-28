add_library(arcjet_cpu_ops STATIC
  dequant.cpp
  matmul_ref.cpp
  hyper_connection.cpp
  engram_ref.cpp
  deltanet_ref.cpp
  qsa_ref.cpp
  moe_ref.cpp
  mtp_ref.cpp
  qwen4_ref_forward.cpp
)

target_include_directories(arcjet_cpu_ops
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(arcjet_cpu_ops
  PUBLIC arcjet_headers
)
