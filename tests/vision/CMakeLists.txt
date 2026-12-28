add_executable(test_vision test_vision.cpp)
target_include_directories(test_vision PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_vision PRIVATE arcjet_vision)
target_compile_definitions(test_vision PRIVATE
  ARCJET_VISION_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
)
add_test(NAME vision.test_vision COMMAND test_vision)

add_executable(arcjet_vision_fuzz fuzz_decode.cpp)
target_link_libraries(arcjet_vision_fuzz PRIVATE arcjet_vision)
target_compile_definitions(arcjet_vision_fuzz PRIVATE
  ARCJET_VISION_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
)
add_test(NAME vision.fuzz_mutations
  COMMAND arcjet_vision_fuzz --iterations 500 --fixtures "${CMAKE_CURRENT_SOURCE_DIR}/fixtures")

add_executable(arcjet_vision_bench bench_vision.cpp)
target_link_libraries(arcjet_vision_bench PRIVATE arcjet_vision)

# V07: stopping between launches, cancelling.
add_executable(test_encoder_yield test_encoder_yield.cpp)
target_include_directories(test_encoder_yield PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_encoder_yield PRIVATE arcjet_vision)
add_test(NAME vision.encoder_yield COMMAND test_encoder_yield)
set_tests_properties(vision.encoder_yield PROPERTIES SKIP_RETURN_CODE 77)

# V07: the picture service with a mock encoder.
add_executable(test_vision_service test_vision_service.cpp)
target_include_directories(test_vision_service PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_vision_service PRIVATE arcjet_vision)
add_test(NAME vision.service COMMAND test_vision_service)

# 11e: VisionService video orchestration with mock decoder + mock encoder.
add_executable(test_vision_service_video test_vision_service_video.cpp)
target_include_directories(test_vision_service_video PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_vision_service_video PRIVATE arcjet_vision)
add_test(NAME vision.service_video COMMAND test_vision_service_video)

add_executable(test_encoder_open test_encoder_open.cpp)
target_include_directories(test_encoder_open PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_encoder_open PRIVATE arcjet_vision)
add_test(NAME vision.encoder_open COMMAND test_encoder_open)
set_tests_properties(vision.encoder_open PROPERTIES SKIP_RETURN_CODE 77)

add_executable(test_encoder_cpu test_encoder_cpu.cpp)
target_include_directories(test_encoder_cpu PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_encoder_cpu PRIVATE arcjet_vision)
add_test(NAME vision.encoder_cpu COMMAND test_encoder_cpu)
set_tests_properties(vision.encoder_cpu PROPERTIES SKIP_RETURN_CODE 77)

# Step 3: the production .cl kernels compiled as C++ and run on the host (needs python3 only to
# copy the kernel text into an .inc); skipped when python3 is missing.
find_package(Python3 COMPONENTS Interpreter QUIET)
find_package(Threads QUIET)
if(Python3_Interpreter_FOUND AND Threads_FOUND)
  set(_vis_emu_dir "${CMAKE_CURRENT_BINARY_DIR}/cl_emu")
  add_custom_command(
    OUTPUT "${_vis_emu_dir}/vision_kernels.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_vis_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/vision/vision_encoder.cl"
            "*"
            "${_vis_emu_dir}/vision_kernels.inc"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/vision/vision_encoder.cl"
    VERBATIM
  )
  add_executable(test_vision_cl_emu
    test_vision_cl_emu.cpp
    "${_vis_emu_dir}/vision_kernels.inc"
  )
  target_include_directories(test_vision_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${_vis_emu_dir}"
  )
  target_link_libraries(test_vision_cl_emu PRIVATE arcjet_vision Threads::Threads)
  add_test(NAME vision.cl_emu COMMAND test_vision_cl_emu)
  set_tests_properties(vision.cl_emu PROPERTIES SKIP_RETURN_CODE 77)

  # The dpas path at real shapes: same kernel text, faster host emulation (cl_vision_fast_shim.h).
  add_executable(test_vision_dpas_shapes
    test_vision_dpas_shapes.cpp
    "${_vis_emu_dir}/vision_kernels.inc"
  )
  target_include_directories(test_vision_dpas_shapes PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${_vis_emu_dir}"
  )
  target_link_libraries(test_vision_dpas_shapes PRIVATE arcjet_vision Threads::Threads)
  add_test(NAME vision.dpas_shapes COMMAND test_vision_dpas_shapes)
  set_tests_properties(vision.dpas_shapes PROPERTIES SKIP_RETURN_CODE 77)
endif()

# NAS runner for the GPU encoder: GPU build only, never installed, not a ctest (needs the sidecar
# and the Arc 140T).
if(ARCJET_ENABLE_GPU)
  add_executable(vision_nas_runner vision_nas_runner.cpp)
  target_include_directories(vision_nas_runner PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(vision_nas_runner PRIVATE arcjet_vision)
  add_dependencies(vision_nas_runner xe_vision_aot)
  # open(kGpu) in test_encoder_open loads the AOT module; without it the test would silently
  # compare the CPU tower with itself.
  add_dependencies(test_encoder_open xe_vision_aot)
endif()

add_executable(test_vision_positions test_vision_positions.cpp)
target_include_directories(test_vision_positions PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/vision"
)
target_compile_definitions(test_vision_positions PRIVATE
  ARCJET_VISION_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
)
target_link_libraries(test_vision_positions PRIVATE arcjet_vision)
add_test(NAME vision.positions COMMAND test_vision_positions)

add_executable(test_vision_rows test_vision_rows.cpp)
target_include_directories(test_vision_rows PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/vision"
)
target_compile_definitions(test_vision_rows PRIVATE
  ARCJET_VISION_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
)
target_link_libraries(test_vision_rows PRIVATE arcjet_vision)
add_test(NAME vision.rows COMMAND test_vision_rows)

# V05 item 5: the production prompt-lookup proposer never proposes a placeholder id.
add_executable(test_prompt_lookup_vision test_prompt_lookup_vision.cpp)
target_include_directories(test_prompt_lookup_vision PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/vision"
)
target_link_libraries(test_prompt_lookup_vision PRIVATE arcjet_qwen4 arcjet_cpu_ops)
add_test(NAME vision.prompt_lookup COMMAND test_prompt_lookup_vision)

# v2.0 vision drafting: prompt-KV pairing, M-RoPE position helpers, batched vision cap, graph cache
# isolation, v1.8 cascade linear-only guard, and global suffix corpus placeholder fencing.
add_executable(test_vision_drafting test_vision_drafting.cpp)
target_include_directories(test_vision_drafting PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/vision"
)
target_link_libraries(test_vision_drafting PRIVATE arcjet_qwen4 arcjet_cpu_ops)
add_test(NAME vision.drafting COMMAND test_vision_drafting)

add_executable(test_vision_prompt test_vision_prompt.cpp)
target_include_directories(test_vision_prompt PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/vision"
)
target_link_libraries(test_vision_prompt PRIVATE arcjet_vision arcjet_server_lib)
add_test(NAME vision.prompt COMMAND test_vision_prompt)

# 11a: Isolated untrusted video decoder worker & sandbox.
add_executable(test_video_decode test_video_decode.cpp)
target_include_directories(test_video_decode PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src/vision"
)
target_link_libraries(test_video_decode PRIVATE arcjet_vision)
if(TARGET arcjet-video-decode)
  add_dependencies(test_video_decode arcjet-video-decode)
  target_compile_definitions(test_video_decode PRIVATE
    ARCJET_HAS_VIDEO_DECODE=1
    ARCJET_VIDEO_DECODER_BIN_PATH="$<TARGET_FILE:arcjet-video-decode>"
  )
endif()
add_test(NAME vision.video_decode COMMAND test_video_decode)
