# cmake/ArcjetOcloc.cmake
# Helper for ahead-of-time (AOT) OpenCL C -> native Xe .bin compilation via ocloc.
# Emits a clean no-op target when ARCJET_ENABLE_GPU=OFF (e.g., macOS host builds).

function(arcjet_compile_cl_aot)
  cmake_parse_arguments(ARG "" "TARGET;OUTPUT_DIR;OPTIONS;INTERNAL_OPTIONS;STREAM_BYPASS_L2" "SOURCES;DEPENDS" ${ARGN})

  if(NOT ARG_TARGET)
    message(FATAL_ERROR "arcjet_compile_cl_aot: TARGET is required")
  endif()

  if(NOT ARCJET_ENABLE_GPU)
    add_custom_target(${ARG_TARGET})
    return()
  endif()

  if(NOT ARCJET_OCLOC_EXECUTABLE)
    message(FATAL_ERROR "ARCJET_ENABLE_GPU=ON but ocloc executable was not found")
  endif()

  if(NOT ARG_OUTPUT_DIR)
    set(ARG_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/xe_bins")
  endif()
  file(MAKE_DIRECTORY "${ARG_OUTPUT_DIR}")

  set(_ocloc_opts "-cl-std=CL3.0")
  if(ARG_OPTIONS)
    set(_ocloc_opts "${_ocloc_opts} ${ARG_OPTIONS}")
  endif()
  if(ARG_STREAM_BYPASS_L2)
    if(_ocloc_opts MATCHES "LscLoadCacheControlOverride=")
      # Already explicitly set in OPTIONS; avoid emitting duplicate -igc_opts.
    elseif(_ocloc_opts MATCHES "(^|[ \t])-igc_opts([ \t=]|$)")
      message(FATAL_ERROR
        "arcjet_compile_cl_aot(${ARG_TARGET}): STREAM_BYPASS_L2 ON conflicts with explicit -igc_opts in OPTIONS; combine IGC flags into a single -igc_opts string")
    else()
      set(_ocloc_opts "${_ocloc_opts} -igc_opts 'LscLoadCacheControlOverride=5'")
    endif()
  endif()

  set(_ocloc_internal_args "")
  if(NOT "${ARG_INTERNAL_OPTIONS}" STREQUAL "")
    set(_ocloc_internal_args -internal_options "${ARG_INTERNAL_OPTIONS}")
  endif()

  set(_generated_bins "")
  foreach(_src IN LISTS ARG_SOURCES)
    get_filename_component(_abs_src "${_src}" ABSOLUTE)
    get_filename_component(_name "${_src}" NAME_WE)
    set(_out_prefix "${ARG_OUTPUT_DIR}/${_name}")
    set(_out_bin "${_out_prefix}_${ARCJET_OCLOC_DEVICE}.bin")

    add_custom_command(
      OUTPUT "${_out_bin}"
      COMMAND /bin/sh -c "rc=0; for attempt in 1 2 3 4 5; do \"$@\"; rc=$?; [ \"$rc\" -lt 128 ] && break; [ \"$attempt\" -lt 5 ] && echo \"ocloc crashed (rc=$rc) on attempt $attempt, retrying...\" >&2; done; exit $rc"
              _
              "${ARCJET_OCLOC_EXECUTABLE}" compile
              -file "${_abs_src}"
              -device "${ARCJET_OCLOC_DEVICE}"
              -options "${_ocloc_opts}"
              ${_ocloc_internal_args}
              -output "${_out_prefix}"
              -output_no_suffix
      COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_out_prefix}.bin" "${_out_bin}"
      DEPENDS "${_abs_src}" ${ARG_DEPENDS}
      COMMENT "AOT compiling ${_name}.cl -> ${_name}_${ARCJET_OCLOC_DEVICE}.bin"
      VERBATIM
    )
    list(APPEND _generated_bins "${_out_bin}")
  endforeach()

  add_custom_target(${ARG_TARGET} ALL DEPENDS ${_generated_bins})
endfunction()
