add_library(arcjet_kvdisk STATIC
  kv_codec.cpp
  prefix_disk_cache.cpp
)

target_include_directories(arcjet_kvdisk
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

find_package(Threads REQUIRED)

target_link_libraries(arcjet_kvdisk
  PUBLIC arcjet_headers Threads::Threads
  # V08: the cache keys know the images inside an entry (vision_cache_key.h is a public header).
  PUBLIC arcjet_vision
)
