# Umbrella CMakeLists for reusable Intel Xe (Arc 140T) kernels.
# Disjoint sub-libraries allow Wave 3 tickets (T07 gemv, T08 gemm, T09 seq, T12 mtp)
# to optimize their respective directories with zero merge collisions.

add_subdirectory(seq)
add_subdirectory(gemv)
add_subdirectory(gemm)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/mtp/CMakeLists.txt")
  add_subdirectory(mtp)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/vision/CMakeLists.txt")
  add_subdirectory(vision)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dflash2/CMakeLists.txt")
  add_subdirectory(dflash2)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/xt/CMakeLists.txt")
  add_subdirectory(xt)
endif()

add_library(arcjet_xe_kernels INTERFACE)
target_link_libraries(arcjet_xe_kernels INTERFACE
  arcjet_xe_gemv
  arcjet_xe_gemm
  arcjet_xe_seq
)
if(TARGET arcjet_xe_mtp)
  target_link_libraries(arcjet_xe_kernels INTERFACE arcjet_xe_mtp)
endif()
if(TARGET arcjet_xe_dflash2)
  target_link_libraries(arcjet_xe_kernels INTERFACE arcjet_xe_dflash2)
endif()
if(TARGET arcjet_xe_xt)
  target_link_libraries(arcjet_xe_kernels INTERFACE arcjet_xe_xt)
endif()
