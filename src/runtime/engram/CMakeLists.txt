add_library(arcjet_engram_prefetch STATIC
  engram_dequant.cpp
  engram_guard.cpp
  engram_prefetch.cpp
)

target_include_directories(arcjet_engram_prefetch
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

find_package(Threads REQUIRED)

target_link_libraries(arcjet_engram_prefetch
  PUBLIC arcjet_headers
  PRIVATE arcjet_runtime Threads::Threads
)
