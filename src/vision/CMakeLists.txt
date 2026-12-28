find_package(Threads REQUIRED)

find_path(ARCJET_WEBP_INCLUDE_DIR
  NAMES webp/decode.h
  HINTS
    /opt/homebrew/opt/webp/include
    /opt/homebrew/include
    /usr/local/opt/webp/include
    /usr/local/include
)
find_library(ARCJET_WEBP_LIBRARY
  NAMES webp libwebp
  HINTS
    /opt/homebrew/opt/webp/lib
    /opt/homebrew/lib
    /usr/local/opt/webp/lib
    /usr/local/lib
)
if(NOT ARCJET_WEBP_INCLUDE_DIR OR NOT ARCJET_WEBP_LIBRARY)
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(PC_WEBP QUIET libwebp)
    if(NOT ARCJET_WEBP_INCLUDE_DIR AND PC_WEBP_INCLUDE_DIRS)
      find_path(ARCJET_WEBP_INCLUDE_DIR NAMES webp/decode.h HINTS ${PC_WEBP_INCLUDE_DIRS})
    endif()
    if(NOT ARCJET_WEBP_LIBRARY AND PC_WEBP_LIBRARY_DIRS)
      find_library(ARCJET_WEBP_LIBRARY NAMES webp libwebp HINTS ${PC_WEBP_LIBRARY_DIRS})
    endif()
  endif()
endif()
if(NOT ARCJET_WEBP_INCLUDE_DIR OR NOT ARCJET_WEBP_LIBRARY)
  message(FATAL_ERROR "libwebp not found (install libwebp-dev on Ubuntu or brew install webp on macOS)")
endif()
message(STATUS "ARCJet libwebp enabled: include=${ARCJET_WEBP_INCLUDE_DIR}, lib=${ARCJET_WEBP_LIBRARY}")

add_library(arcjet_vision STATIC
  image_decode.cpp
  image_preprocess.cpp
  video_decode.cpp
  vision_positions.cpp
  vision_prompt.cpp
  vision_rows.cpp
  vision_cache_key.cpp
  vision_service.cpp
  encoder.cpp
  encoder_weights.cpp
  encoder_cpu.cpp
  encoder_gpu.cpp
)

target_include_directories(arcjet_vision
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${CMAKE_SOURCE_DIR}/third_party/stb"
)
target_include_directories(arcjet_vision SYSTEM PRIVATE "${ARCJET_WEBP_INCLUDE_DIR}")
target_link_libraries(arcjet_vision
  PUBLIC arcjet_headers Threads::Threads
  # V08: the span digest is truncated SHA-256 from the in-repo hasher (no new dependency).
  PUBLIC arcjet_format_io
  PRIVATE "${ARCJET_WEBP_LIBRARY}"
)

# Whatever can open the encoder needs its kernel: building arcjet-server alone must build it too.
add_dependencies(arcjet_vision xe_vision_aot)

# GPU builds: the Level Zero VisionDevice behind Encoder::open and the NAS runner.
if(ARCJET_ENABLE_GPU)
  target_sources(arcjet_vision PRIVATE encoder_gpu_ze.cpp)
  target_link_libraries(arcjet_vision PUBLIC arcjet_runtime)
endif()

# 11a: Standalone isolated video decoder worker.
# Security invariant: ONLY arcjet-video-decode links libav*; arcjet_vision and arcjet-server never do.
option(ARCJET_REQUIRE_VIDEO_DECODE
  "Fail configure if libav* video decoder libs are missing" OFF)

find_package(PkgConfig QUIET)
set(ARCJET_HAS_VIDEO_DECODE OFF)
if(PkgConfig_FOUND)
  pkg_check_modules(ARCJET_LIBAV QUIET IMPORTED_TARGET
    libavformat libavcodec libswscale libavutil)
  if(ARCJET_LIBAV_FOUND)
    set(ARCJET_HAS_VIDEO_DECODE ON)
  endif()
endif()

if(ARCJET_HAS_VIDEO_DECODE)
  add_executable(arcjet-video-decode video_decode_worker.cpp)
  target_include_directories(arcjet-video-decode PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  if(ARCJET_LIBAV_INCLUDE_DIRS)
    target_include_directories(arcjet-video-decode SYSTEM PRIVATE ${ARCJET_LIBAV_INCLUDE_DIRS})
  endif()
  target_link_libraries(arcjet-video-decode PRIVATE
    arcjet_headers
    PkgConfig::ARCJET_LIBAV
  )
  install(TARGETS arcjet-video-decode RUNTIME DESTINATION bin)
  message(STATUS "ARCJet video decoder worker enabled: arcjet-video-decode")
elseif(ARCJET_REQUIRE_VIDEO_DECODE)
  message(FATAL_ERROR
    "ARCJET_REQUIRE_VIDEO_DECODE=ON but libavformat/libavcodec/libswscale/libavutil were not found via pkg-config")
else()
  message(STATUS "ARCJet video decoder worker skipped (libav* not found; set ARCJET_REQUIRE_VIDEO_DECODE=ON to require)")
endif()
