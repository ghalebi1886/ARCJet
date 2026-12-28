add_library(arcjet_format_io STATIC
  checksum.cpp
  format_io.cpp
)
target_include_directories(arcjet_format_io PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_definitions(arcjet_format_io PUBLIC _FILE_OFFSET_BITS=64)
target_link_libraries(arcjet_format_io PUBLIC arcjet_headers)

find_package(Threads REQUIRED)

add_library(arcjet_pack_lib STATIC
  gguf_reader.cpp
  safetensors_reader.cpp
  ldlq.cpp
  rotation_fold.cpp
  xt_encoder.cpp
  xt_gpu_encoder.cpp
  repack_xe.cpp
  kquant_xe.cpp
  dense_groups.cpp
  expert_reuse.cpp
  autoround.cpp
  talus_mtp.cpp
  dflash2_pack.cpp
  packer.cpp
)
target_include_directories(arcjet_pack_lib PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(arcjet_pack_lib PUBLIC arcjet_format_io Threads::Threads)
if(ARCJET_ENABLE_GPU)
  target_compile_definitions(arcjet_pack_lib PUBLIC
    ARCJET_ENABLE_GPU=1
    ARCJET_DEFAULT_XE_BIN_DIR="${CMAKE_BINARY_DIR}/xe_bins"
  )
  target_link_libraries(arcjet_pack_lib PUBLIC "${ARCJET_ZE_LOADER_LIBRARY}")
endif()

add_executable(arcjet-pack main.cpp)
target_link_libraries(arcjet-pack PRIVATE arcjet_pack_lib)

function(_arcjet_wire_pack_xt_viterbi_aot)
  if(TARGET xe_xt_viterbi_aot)
    add_dependencies(arcjet_pack_lib xe_xt_viterbi_aot)
  endif()
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _arcjet_wire_pack_xt_viterbi_aot)
