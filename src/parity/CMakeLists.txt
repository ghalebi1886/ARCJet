add_library(arcjet_parity STATIC
  ajdump.cpp
  manifest_loader.cpp
  metrics.cpp
  report.cpp
)

target_include_directories(arcjet_parity
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(arcjet_parity
  PUBLIC arcjet_headers
)

add_executable(arcjet-parity
  main.cpp
)

target_link_libraries(arcjet-parity
  PRIVATE arcjet_parity
)
