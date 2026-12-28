# Build-time content revision of the engine sources (git is unavailable in NAS Docker builds:
# .git is not synced). Usage: cmake -DSRC_ROOT=<repo> -DOUT=<header> -P ArcjetSourceRev.cmake
# Writes `#define ARCJET_SOURCE_REV "<16 hex>"` only when it changed (no rebuild churn).
if(NOT SRC_ROOT OR NOT OUT)
  message(FATAL_ERROR "ArcjetSourceRev.cmake needs -DSRC_ROOT and -DOUT")
endif()
file(GLOB_RECURSE _files LIST_DIRECTORIES false
  "${SRC_ROOT}/src/*.cpp" "${SRC_ROOT}/src/*.h" "${SRC_ROOT}/src/*.hpp" "${SRC_ROOT}/src/*.cl"
  "${SRC_ROOT}/include/*.h")
list(SORT _files)
set(_acc "")
foreach(_f IN LISTS _files)
  file(SHA256 "${_f}" _h)
  file(RELATIVE_PATH _rel "${SRC_ROOT}" "${_f}")
  string(APPEND _acc "${_rel}:${_h}\n")
endforeach()
string(SHA256 _rev "${_acc}")
string(SUBSTRING "${_rev}" 0 16 _rev16)
set(_content "#pragma once\n#define ARCJET_SOURCE_REV \"${_rev16}\"\n")
if(EXISTS "${OUT}")
  file(READ "${OUT}" _old)
  if(_old STREQUAL _content)
    return()
  endif()
endif()
get_filename_component(_dir "${OUT}" DIRECTORY)
file(MAKE_DIRECTORY "${_dir}")
file(WRITE "${OUT}" "${_content}")
