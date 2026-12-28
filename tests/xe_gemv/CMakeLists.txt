find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(Threads REQUIRED)

set(_t38_emu_dir "${CMAKE_CURRENT_BINARY_DIR}/t38_cl_emu")
add_custom_command(
  OUTPUT "${_t38_emu_dir}/dn_recurrent_tracked.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t38_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    dn_tracked
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_fused.cl"
    "${_t38_emu_dir}/dn_recurrent_tracked.inc"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_fused.cl"
  VERBATIM
)

add_custom_command(
  OUTPUT "${_t38_emu_dir}/mtp_v3_tracked.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t38_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    mtp_v3
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
    "${_t38_emu_dir}/mtp_v3_tracked.inc"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
  VERBATIM
)

add_executable(test_xe_gemv_host
  test_xe_gemv_host.cpp
  "${_t38_emu_dir}/dn_recurrent_tracked.inc"
  "${_t38_emu_dir}/mtp_v3_tracked.inc"
)
target_include_directories(test_xe_gemv_host PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/tests/xe_seq"
  "${CMAKE_SOURCE_DIR}/src/runtime"
  "${_t38_emu_dir}"
)
target_compile_options(test_xe_gemv_host PRIVATE -ffp-contract=off)
target_compile_definitions(test_xe_gemv_host PRIVATE
  ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  ARCJET_CMAKE_COMMAND="${CMAKE_COMMAND}"
)
target_link_libraries(test_xe_gemv_host PRIVATE
  arcjet_xe_gemv
  arcjet_xe_mtp
  arcjet_pack_lib
  arcjet_cpu_ops
  Threads::Threads
)
add_test(NAME xe_gemv.host_contract COMMAND test_xe_gemv_host)

set(_t48_emu_dir "${CMAKE_CURRENT_BINARY_DIR}/t48_cl_emu")
add_custom_command(
  OUTPUT "${_t48_emu_dir}/dn_tape_tracked.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t48_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    dn_tape_tracked
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_tape.cl"
    "${_t48_emu_dir}/dn_tape_tracked.inc"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/deltanet_tape.cl"
  VERBATIM
)

add_custom_command(
  OUTPUT "${_t48_emu_dir}/mtp_v4_tracked.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t48_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    mtp_v4
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
    "${_t48_emu_dir}/mtp_v4_tracked.inc"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
  VERBATIM
)

add_custom_command(
  OUTPUT "${_t48_emu_dir}/gemv_v14.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t48_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    gemv_v14
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
    "${_t48_emu_dir}/gemv_v14.inc"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
  VERBATIM
)

add_custom_command(
  OUTPUT "${_t48_emu_dir}/token_select_pivot.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t48_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    token_select_pivot
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_token_select.cl"
    "${_t48_emu_dir}/token_select_pivot.inc"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_token_select.cl"
  VERBATIM
)

add_custom_command(
  OUTPUT "${_t48_emu_dir}/gemv_t05.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t48_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    gemv_t05
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
    "${_t48_emu_dir}/gemv_t05.inc"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
  VERBATIM
)

add_custom_command(
  OUTPUT "${_t48_emu_dir}/mtp_v2_t05.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t48_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    mtp_v2_t05
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
    "${_t48_emu_dir}/mtp_v2_t05.inc"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
  VERBATIM
)

add_custom_command(
  OUTPUT "${_t48_emu_dir}/mtp_g128.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t48_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    mtp_g128
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
    "${_t48_emu_dir}/mtp_g128.inc"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
  VERBATIM
)

add_custom_command(
  OUTPUT "${_t48_emu_dir}/hc_w4.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t48_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    hc_w4
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
    "${_t48_emu_dir}/hc_w4.inc"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
  VERBATIM
)

add_executable(test_xe_gemv_v14_host
  test_xe_gemv_v14_host.cpp
  "${_t48_emu_dir}/dn_tape_tracked.inc"
  "${_t48_emu_dir}/mtp_v4_tracked.inc"
  "${_t48_emu_dir}/mtp_v2_t05.inc"
  "${_t48_emu_dir}/mtp_g128.inc"
  "${_t48_emu_dir}/hc_w4.inc"
  "${_t48_emu_dir}/gemv_v14.inc"
  "${_t48_emu_dir}/gemv_t05.inc"
  "${_t48_emu_dir}/token_select_pivot.inc"
)
target_include_directories(test_xe_gemv_v14_host PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/tests/xe_seq"
  "${CMAKE_SOURCE_DIR}/src/runtime"
  "${_t48_emu_dir}"
)
# The generated OpenCL emulation includes keep `#pragma unroll` and unused BM=1 slots;
# GCC (NAS build) treats those as errors under the project-wide -Werror.
target_compile_options(test_xe_gemv_v14_host PRIVATE -ffp-contract=off -Wno-error)
target_compile_definitions(test_xe_gemv_v14_host PRIVATE
  ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_link_libraries(test_xe_gemv_v14_host PRIVATE
  arcjet_xe_gemv
  arcjet_xe_mtp
  arcjet_pack_lib
  arcjet_cpu_ops
  Threads::Threads
)
add_test(NAME xe_gemv.v14_host_contract COMMAND test_xe_gemv_v14_host)

# Ticket 20 (v15): decode MoE shared/router fusion CL-emulation bit-identical parity tests.
add_custom_command(
  OUTPUT "${_t48_emu_dir}/gemv_t20.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t48_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    gemv_t20
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
    "${_t48_emu_dir}/gemv_t20.inc"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
  VERBATIM
)

add_executable(test_xe_gemv_t20_host
  test_xe_gemv_t20_host.cpp
  "${_t48_emu_dir}/gemv_t20.inc"
)
target_include_directories(test_xe_gemv_t20_host PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/tests/xe_seq"
  "${CMAKE_SOURCE_DIR}/src/runtime"
  "${_t48_emu_dir}"
)
target_compile_options(test_xe_gemv_t20_host PRIVATE -ffp-contract=off -Wno-error)
target_compile_definitions(test_xe_gemv_t20_host PRIVATE
  ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_link_libraries(test_xe_gemv_t20_host PRIVATE
  arcjet_xe_gemv
  arcjet_xe_mtp
  arcjet_pack_lib
  arcjet_cpu_ops
  Threads::Threads
)
add_test(NAME xe_gemv.t20_host_contract COMMAND test_xe_gemv_t20_host)

# Ticket 03 (v16): Screened LM Head (HI6 exact + 3-bit proxy top-64) & Fast W4 Draft + Bonus Head.
add_custom_command(
  OUTPUT "${_t48_emu_dir}/v16_screened_lm_head.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t48_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    v16_screened_lm_head
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_screened_lm_head.cl"
    "${_t48_emu_dir}/v16_screened_lm_head.inc"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_screened_lm_head.cl"
  VERBATIM
)

add_custom_command(
  OUTPUT "${_t48_emu_dir}/v16_draft_fast.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t48_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    v16_draft_fast
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
    "${_t48_emu_dir}/v16_draft_fast.inc"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/extract_t38_cl_kernels.py"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
  VERBATIM
)

add_executable(test_xe_screened_lm_head_host
  test_xe_screened_lm_head_host.cpp
  "${_t48_emu_dir}/v16_screened_lm_head.inc"
  "${_t48_emu_dir}/v16_draft_fast.inc"
)
target_include_directories(test_xe_screened_lm_head_host PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/tests/xe_seq"
  "${CMAKE_SOURCE_DIR}/src/runtime"
  "${_t48_emu_dir}"
)
target_compile_options(test_xe_screened_lm_head_host PRIVATE -ffp-contract=off)
target_compile_definitions(test_xe_screened_lm_head_host PRIVATE
  ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_link_libraries(test_xe_screened_lm_head_host PRIVATE
  arcjet_xe_gemv
  arcjet_pack_lib
  arcjet_cpu_ops
  Threads::Threads
)
add_test(NAME xe_gemv.v16_screened_lm_head_host COMMAND test_xe_screened_lm_head_host)

# Ticket 02 (v18): Two-Level Screened LM Head (CPU AVX2 T-MAC + GPU OpenCL host-emulation parity).
add_custom_command(
  OUTPUT "${_t48_emu_dir}/v18_two_level_head.inc"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t48_emu_dir}"
  COMMAND "${Python3_EXECUTABLE}" -I -c
    "import re,sys; s=open(sys.argv[1],encoding='utf-8').read(); s=re.sub(r'^\\s*#pragma\\s+unroll\\b.*$','',s,flags=re.M); s=re.sub(r'__attribute__\\s*\\(\\(\\s*opencl_unroll_hint\\s*(?:\\(\\s*\\w+\\s*\\))?\\s*\\)\\)','',s); m=re.search(r'// BEGIN_V18_T02_TWO_LEVEL_HEAD\\n(.*?)// END_V18_T02_TWO_LEVEL_HEAD',s,flags=re.S); assert m; sec=m.group(1); sec=re.sub(r'\\brestrict\\b','',sec); sec=re.sub(r'\\b__local\\s+((?:const\\s+)?(?:float4|float|uint|int|short|ushort)\\s*\\*)',r'\\1',sec); sec=re.sub(r'\\(float4\\)\\(([^,()]+),\\s*([^,()]+),\\s*([^,()]+),\\s*([^,()]+)\\)',r'float4{\\1, \\2, \\3, \\4}',sec); sec=re.sub(r'\\(float4\\)\\(([^,()]+)\\)',r'float4{\\1, \\1, \\1, \\1}',sec); sec=re.sub(r'__attribute__\\s*\\(\\(\\s*intel_reqd_sub_group_size\\s*\\(\\s*\\d+\\s*\\)\\s*\\)\\)','',sec); open(sys.argv[2],'w',encoding='utf-8').write(sec+'\\n')"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_screened_lm_head.cl"
    "${_t48_emu_dir}/v18_two_level_head.inc"
  DEPENDS
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_screened_lm_head.cl"
  VERBATIM
)

add_executable(test_two_level_head
  test_two_level_head.cpp
  "${_t48_emu_dir}/v16_screened_lm_head.inc"
  "${_t48_emu_dir}/v18_two_level_head.inc"
)
target_include_directories(test_two_level_head PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/tests/xe_seq"
  "${CMAKE_SOURCE_DIR}/src/runtime"
  "${_t48_emu_dir}"
)
target_compile_options(test_two_level_head PRIVATE -ffp-contract=off)
target_compile_definitions(test_two_level_head PRIVATE
  ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_link_libraries(test_two_level_head PRIVATE
  arcjet_xe_gemv
  arcjet_pack_lib
  arcjet_cpu_ops
  Threads::Threads
)
add_test(NAME xe_gemv.v18_two_level_head COMMAND test_two_level_head)

if(ARCJET_ENABLE_GPU)
  add_executable(test_xe_gemv test_xe_gemv.cpp)
  target_include_directories(test_xe_gemv PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(test_xe_gemv PRIVATE
    arcjet_runtime
    arcjet_xe_kernels
    arcjet_cpu_ops
  )
  add_test(NAME xe_gemv.gpu_suite COMMAND test_xe_gemv)

  add_executable(test_xe_token_select test_xe_token_select.cpp)
  target_include_directories(test_xe_token_select PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_SOURCE_DIR}/src/server"
  )
  target_link_libraries(test_xe_token_select PRIVATE
    arcjet_runtime
    arcjet_xe_kernels
    arcjet_server_lib
  )
  add_test(NAME xe_gemv.token_select_gpu COMMAND test_xe_token_select)
endif()
