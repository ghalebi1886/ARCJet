add_executable(test_mtp_logic test_mtp_logic.cpp)
target_include_directories(test_mtp_logic PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_mtp_logic PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.logic COMMAND test_mtp_logic)

# v3.0 Track W1-3: Exact TV == 0.0 DFlash2 pre-sample max_c fix + DraftStopPolicy + row-less leaf.
add_executable(test_draft_stop_tv0 test_draft_stop_tv0.cpp)
target_include_directories(test_draft_stop_tv0 PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_draft_stop_tv0 PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.draft_stop_tv0 COMMAND test_draft_stop_tv0)

# v3.5: Multi-stream heterogeneous draft depth allocator (B=2..9, TV == 0.000, Dinkelbach lambda).
add_executable(test_depth_allocator test_depth_allocator.cpp)
target_include_directories(test_depth_allocator PRIVATE
  "${CMAKE_SOURCE_DIR}/tests"
  "${CMAKE_SOURCE_DIR}/src"
)
target_link_libraries(test_depth_allocator PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
if(TARGET arcjet_server_lib)
  target_link_libraries(test_depth_allocator PRIVATE arcjet_server_lib)
  target_compile_definitions(test_depth_allocator PRIVATE ARCJET_HAS_SERVER_LIB=1)
endif()
add_test(NAME mtp.depth_allocator COMMAND test_depth_allocator)

# v3.5 Solo Lossless Speedup: Exact Adaptive-Depth Block Verification (TV == 0.000).
add_executable(test_block_verify test_block_verify.cpp)
target_include_directories(test_block_verify PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_block_verify PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.block_verify COMMAND test_block_verify)

# v3.5 opt-in shortlist for the MTP draft LM head (`ARCJET_MTP_SHORTLIST_K`).
add_executable(test_draft_shortlist test_draft_shortlist.cpp)
target_include_directories(test_draft_shortlist PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_draft_shortlist PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.draft_shortlist COMMAND test_draft_shortlist)

# v1.6 Ticket 07: host unit tests for Screened LM Head gating, DynamicDraftBonusTracker,
# BF16 DeltaNet recurrent arena sizing, v1.6 AdaptiveK calibration, and env aliases.
add_executable(test_v16_runner_fastpaths test_v16_runner_fastpaths.cpp)
target_include_directories(test_v16_runner_fastpaths PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v16_runner_fastpaths PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.v16_runner_fastpaths COMMAND test_v16_runner_fastpaths)

# v1.7 Ticket 05: runner wiring for Split-S Compact QSA (B3), C4 multi-token grammar bursts,
# C2/C5 v17_spec_policy bridge, and C1 multi-turn prefix-delta lookup preservation.
add_executable(test_v17_t05_runner_wiring test_v17_t05_runner_wiring.cpp)
target_include_directories(test_v17_t05_runner_wiring PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v17_t05_runner_wiring PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.v17_t05_runner_wiring COMMAND test_v17_t05_runner_wiring)

# v1.8 Ticket 08: runner wiring for VerifyDispatchPlan (M=8 fix), FP16_XE router & W4 HC+FP16inj
# loading, T07 SlotPool 809,088/819,200 clamp, TreeWY+HCW_LAZY & QSA_SKIP, TwoLevelScreenedHead,
# {1,19,37} EAGLE-3 tap + 3-stage NgramCascade + AJTRAC01 writer, and ARCJET_HETERO_MOE split.
add_executable(test_v18_wiring test_v18_wiring.cpp)
target_include_directories(test_v18_wiring PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v18_wiring PRIVATE
  arcjet_qwen4
  arcjet_pack_lib
  arcjet_cpu_ops
)
add_test(NAME mtp.v18_wiring COMMAND test_v18_wiring)

# v1.9 Ticket 03: Pure-host v1.9 policies (CanonicalBatchedKey + ABA rec_gen, 8-way
# BatchedGraphLruPolicy + dev invalidation, DualTierMoeSplitPlan, Dflash2PhasePolicy + confidence
# truncation), unified-diff ' ' context shadows + workspace shadows, and DFlash2 lazy tap ring.
add_executable(test_v19_policies test_v19_policies.cpp)
target_include_directories(test_v19_policies PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v19_policies PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.v19_policies COMMAND test_v19_policies)

# v1.9 Ticket 06a: Wave-2 engine/runner/MTP/slot-pool wiring (pre-zeMemFree batched LRU scrub,
# ABA generation separation, B=12 canonical permutation & dispatch plan, heterogeneous suffix
# BatchedSpec, DFlash2 phase-lock/lazy-taps/truncation, TreeWY dormant constraint, chunk cap).
add_executable(test_v19_runner_wiring test_v19_runner_wiring.cpp)
target_include_directories(test_v19_runner_wiring PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v19_runner_wiring PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.v19_runner_wiring COMMAND test_v19_runner_wiring)

if(TARGET arcjet_server_lib)
  add_executable(test_v20_dflash2_constraint_seam test_v20_dflash2_constraint_seam.cpp)
  target_include_directories(test_v20_dflash2_constraint_seam PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(test_v20_dflash2_constraint_seam PRIVATE
    arcjet_qwen4
    arcjet_server_lib
  )
  add_test(NAME mtp.v20_dflash2_constraint_seam COMMAND test_v20_dflash2_constraint_seam)
endif()

# Ticket 07 (v15): DFlash2 drafter spike -- config parse/validation, safetensors manifest check,
# host CPU reference oracle, seam v2 wrapper/step plan, memory and latency model (CPU only).
add_executable(test_dflash2_spike test_dflash2_spike.cpp)
target_include_directories(test_dflash2_spike PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_dflash2_spike PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.dflash2_spike COMMAND test_dflash2_spike)

# Ticket 05 (v16) + Wave 4 (v18): Standalone GPU Block Drafter (DFlash2) host-emulation tests.
# Links directly against the production `arcjet_qwen4` (including `dflash2_gpu.cpp`) and
# `arcjet_xe_dflash2` (via `arcjet_xe_kernels`) targets with zero duplicate symbols.
find_package(Threads QUIET)
if(Threads_FOUND)
  add_executable(test_dflash2_gpu_host test_dflash2_gpu_host.cpp)
  target_include_directories(test_dflash2_gpu_host PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/common"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/dflash2"
  )
  target_link_libraries(test_dflash2_gpu_host PRIVATE
    arcjet_qwen4
    arcjet_pack_lib
    arcjet_cpu_ops
    Threads::Threads
  )
  add_test(NAME mtp.dflash2_gpu_host COMMAND test_dflash2_gpu_host)
endif()

# v1.8 Wave 4: End-to-end DFlash2-Agent wiring, tap indices, T=0.7 lossless Leviathan-Chen
# verification (TV == 0.0 on kSparseTopK & kFullLogits), auto regime router, and graph-key isolation.
add_executable(test_v16_dflash2_wiring test_v16_dflash2_wiring.cpp)
target_include_directories(test_v16_dflash2_wiring PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_v16_dflash2_wiring PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.v16_dflash2_wiring COMMAND test_v16_dflash2_wiring)

# Ticket 14: host tests of production code (env parser, shape gate, byte budget). The kernels'
# arithmetic is covered by tests/xe_seq (CPU emulation + GPU) and the runtime plumbing by
# test_gpu_mtp_e2e (GPU).
add_executable(test_mtp_rollback_tape test_mtp_rollback_tape.cpp)
target_include_directories(test_mtp_rollback_tape PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_mtp_rollback_tape PRIVATE
  arcjet_qwen4
)
add_test(NAME mtp.rollback_tape COMMAND test_mtp_rollback_tape)
# Ticket 25: wide copy-block policy (ladder, probation, cost gate, long-match proposer). CPU only.
add_executable(test_copy_block test_copy_block.cpp)
target_include_directories(test_copy_block PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_copy_block PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.copy_block COMMAND test_copy_block)

# Ticket 45a: TreeWY hybrid MTP + SuffixDecoding candidate tree builder, EVICT gate, Engram chain
# decomposition, and exact greedy + multi-candidate stochastic (TV = 0.0) verification.
add_executable(test_tree_wy test_tree_wy.cpp)
target_include_directories(test_tree_wy PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_tree_wy PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.tree_wy COMMAND test_tree_wy)

# v1.8 Ticket 05: CPU AVX-VNNI EAGLE-3 E3L4 v2 drafter (200K windowed INT8 KV, DraftScreen,
# Q4_TREE hybrid builder, async fc.q8 overlap, 6P+8E ring pinning) and 3-stage N-gram cascade.
add_executable(test_eagle3_drafter test_eagle3_drafter.cpp)
target_include_directories(test_eagle3_drafter PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_eagle3_drafter PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.eagle3_drafter COMMAND test_eagle3_drafter)

add_executable(test_ngram_cascade test_ngram_cascade.cpp)
target_include_directories(test_ngram_cascade PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(test_ngram_cascade PRIVATE
  arcjet_qwen4
  arcjet_cpu_ops
)
add_test(NAME mtp.ngram_cascade COMMAND test_ngram_cascade)

# v15 Ticket 02: host execution of the PRODUCTION draft W4_XE GEMV kernels (`xe_mtp_ops.cl`)
# next to the PRODUCTION reference GEMV kernels (`xe_gemv_opt.cl`) through tests/xe_seq/cl_cpu_shim.h.
# Needs python3 + threads; skipped (with a status line) when either is missing.
find_package(Python3 COMPONENTS Interpreter QUIET)
find_package(Threads QUIET)
if(Python3_Interpreter_FOUND AND Threads_FOUND)
  set(_t02_cl_emu_dir "${CMAKE_CURRENT_BINARY_DIR}/t02_cl_emu")
  add_custom_command(
    OUTPUT "${_t02_cl_emu_dir}/draft_w4.inc" "${_t02_cl_emu_dir}/gemv_v14.inc"
           "${_t02_cl_emu_dir}/draft_embed_eh.inc" "${_t02_cl_emu_dir}/eh_fuse_ref.inc"
           "${_t02_cl_emu_dir}/w8_dequant_ref.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t02_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_t02_draft_w4.py"
            draft_w4 "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "${_t02_cl_emu_dir}/draft_w4.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_t02_draft_w4.py"
            gemv_v14 "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
            "${_t02_cl_emu_dir}/gemv_v14.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_t02_draft_w4.py"
            draft_embed_eh "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "${_t02_cl_emu_dir}/draft_embed_eh.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_t02_draft_w4.py"
            eh_fuse_ref "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "${_t02_cl_emu_dir}/eh_fuse_ref.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_t02_draft_w4.py"
            w8_dequant_ref "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_naive.cl"
            "${_t02_cl_emu_dir}/w8_dequant_ref.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_t02_draft_w4.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_naive.cl"
    VERBATIM
  )
  add_executable(test_draft_w4_gemv_cl_emu
    test_draft_w4_gemv_cl_emu.cpp
    "${_t02_cl_emu_dir}/draft_w4.inc"
    "${_t02_cl_emu_dir}/gemv_v14.inc"
    "${_t02_cl_emu_dir}/draft_embed_eh.inc"
    "${_t02_cl_emu_dir}/eh_fuse_ref.inc"
    "${_t02_cl_emu_dir}/w8_dequant_ref.inc"
  )
  target_include_directories(test_draft_w4_gemv_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_SOURCE_DIR}/tests/xe_seq"
    "${_t02_cl_emu_dir}"
  )
  # IEEE semantics on purpose: bitwise equality assumes no fused multiply-add other than the
  # explicit fma() calls in the kernel source.
  target_compile_options(test_draft_w4_gemv_cl_emu PRIVATE -ffp-contract=off)
  target_link_libraries(test_draft_w4_gemv_cl_emu PRIVATE
    arcjet_xe_mtp
    arcjet_pack_lib
    arcjet_cpu_ops
    Threads::Threads
  )
  add_test(NAME mtp.draft_w4_gemv_cl_emu COMMAND test_draft_w4_gemv_cl_emu)
else()
  message(STATUS "mtp.draft_w4_gemv_cl_emu skipped (needs python3 + threads)")
endif()

# v15 Ticket 18: host execution of PRODUCTION verify router FP32/top-k kernels
# (xe_mtp_ops.cl / hc_and_norm.cl), fused shared gate+up+SwiGLU W4 kernel and T14
# shared gate-add+HC-combine kernel (extract_t18.py) + host geometry/env contracts.
if(Python3_Interpreter_FOUND AND Threads_FOUND)
  set(_t18_cl_emu_dir "${CMAKE_CURRENT_BINARY_DIR}/t18_cl_emu")
  add_custom_command(
    OUTPUT "${_t18_cl_emu_dir}/router_mtp.inc"
           "${_t18_cl_emu_dir}/router_legacy_topk.inc"
           "${_t18_cl_emu_dir}/shared_mtp.inc"
           "${_t18_cl_emu_dir}/gate_combine.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_t18_cl_emu_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_t18.py"
            router_mtp "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "${_t18_cl_emu_dir}/router_mtp.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_t18.py"
            router_legacy_topk "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/hc_and_norm.cl"
            "${_t18_cl_emu_dir}/router_legacy_topk.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_t18.py"
            shared_mtp "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "${_t18_cl_emu_dir}/shared_mtp.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_t18.py"
            gate_combine "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/hc_and_norm.cl"
            "${_t18_cl_emu_dir}/gate_combine.inc"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extract_t18.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_router_tail_policy.h"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/hc_and_norm.cl"
    VERBATIM
  )
  add_executable(test_t18_router_cl_emu
    test_t18_router_cl_emu.cpp
    "${_t18_cl_emu_dir}/router_mtp.inc"
    "${_t18_cl_emu_dir}/router_legacy_topk.inc"
  )
  target_include_directories(test_t18_router_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_SOURCE_DIR}/tests/xe_seq"
    "${CMAKE_SOURCE_DIR}/src/runtime"
    "${_t18_cl_emu_dir}"
  )
  target_compile_options(test_t18_router_cl_emu PRIVATE -ffp-contract=off -Wno-unknown-pragmas -Wno-unused-parameter)
  target_compile_definitions(test_t18_router_cl_emu PRIVATE
    ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
  target_link_libraries(test_t18_router_cl_emu PRIVATE
    arcjet_xe_mtp
    arcjet_cpu_ops
    Threads::Threads
  )
  add_test(NAME mtp.t18_router_cl_emu COMMAND test_t18_router_cl_emu)

  add_executable(test_t18_shared_cl_emu
    test_t18_shared_cl_emu.cpp
    "${_t18_cl_emu_dir}/shared_mtp.inc"
    "${_t18_cl_emu_dir}/gate_combine.inc"
  )
  target_include_directories(test_t18_shared_cl_emu PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_SOURCE_DIR}/tests/xe_seq"
    "${CMAKE_SOURCE_DIR}/src/runtime"
    "${_t18_cl_emu_dir}"
  )
  target_compile_options(test_t18_shared_cl_emu PRIVATE -ffp-contract=off -Wno-unknown-pragmas -Wno-unused-parameter)
  target_compile_definitions(test_t18_shared_cl_emu PRIVATE
    ARCJET_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
  target_link_libraries(test_t18_shared_cl_emu PRIVATE
    arcjet_xe_mtp
    arcjet_pack_lib
    arcjet_cpu_ops
    Threads::Threads
  )
  add_test(NAME mtp.t18_shared_cl_emu COMMAND test_t18_shared_cl_emu)

  # v3.0 Wave 2 Track W2-1 (Slice 2): RouterTailPolicy + TV == 0.0 batch invariance + NaN poison safety
  set(_rt_tv0_dir "${CMAKE_CURRENT_BINARY_DIR}/rt_tv0_cl_emu")
  add_custom_command(
    OUTPUT "${_rt_tv0_dir}/rt_router_topk.inc"
           "${_rt_tv0_dir}/rt_router_mtp_topk.inc"
           "${_rt_tv0_dir}/rt_weighted_accum.inc"
           "${_rt_tv0_dir}/rt_eu_build_legacy.inc"
           "${_rt_tv0_dir}/rt_eu_build_v18.inc"
           "${_rt_tv0_dir}/rt_eu_v4_v18.inc"
           "${_rt_tv0_dir}/rt_eu_reduce.inc"
           "${_rt_tv0_dir}/rt_moe_w4_fused.inc"
           "${_rt_tv0_dir}/rt_gemv_moe_w4.inc"
           "${_rt_tv0_dir}/rt_prefill_sort_reduce.inc"
           "${_rt_tv0_dir}/rt_moe_slot_naive.inc"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_rt_tv0_dir}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            --inline-fns "wg_reduce_sum_64_sg16,wg_reduce_max_64_sg16"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/hc_and_norm.cl"
            "moe_router_topk_softmax_kernel"
            "${_rt_tv0_dir}/rt_router_topk.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            --inline-fns "mtp_t18_wg_reduce_sum_64_sg16,mtp_t18_wg_reduce_max_64_sg16"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_verify_router_topk_softmax_kernel"
            "${_rt_tv0_dir}/rt_router_mtp_topk.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/hc_and_norm.cl"
            "weighted_accum_f4_kernel,weighted_accum_scalar_kernel"
            "${_rt_tv0_dir}/rt_weighted_accum.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_expert_union_build_kernel"
            "${_rt_tv0_dir}/rt_eu_build_legacy.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_moe_build_expert_union_v18_kernel"
            "${_rt_tv0_dir}/rt_eu_build_v18.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_eu_gate_up_swiglu_w4_xe_v4_v18,mtp_eu_down_w4_xe_v4_v18"
            "${_rt_tv0_dir}/rt_eu_v4_v18.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "mtp_expert_union_reduce_kernel"
            "${_rt_tv0_dir}/rt_eu_reduce.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_moe_w4_fused.cl" "*"
            "${_rt_tv0_dir}/rt_moe_w4_fused.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/extract_t18.py"
            moe_gemv_w4 "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
            "${_rt_tv0_dir}/rt_gemv_moe_w4.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "moe_sort_histogram_and_tiles,moe_sort_scatter,moe_weighted_reduce_f32_vec4"
            "${_rt_tv0_dir}/rt_prefill_sort_reduce.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            --inline-fns "dot_row_w4_xe"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h" ""
            "${_rt_tv0_dir}/rt_dot_w4.inc"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py" --cpp-shim
            --inline-fns "dot_row_dispatch"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_naive.cl"
            "moe_batched_slot_gemm"
            "${_rt_tv0_dir}/rt_slot_gemm.inc"
    COMMAND /bin/sh -c "cat '${_rt_tv0_dir}/rt_dot_w4.inc' '${_rt_tv0_dir}/rt_slot_gemm.inc' > '${_rt_tv0_dir}/rt_moe_slot_naive.inc'"
    DEPENDS "${CMAKE_SOURCE_DIR}/tests/xe_seq/extract_cl_kernel.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/extract_t18.py"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_quant_dequant.h"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/common/xe_router_tail_policy.h"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/seq/hc_and_norm.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_ops.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_mtp_v18_macros.h"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp/xe_moe_w4_fused.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemv/xe_gemv_opt.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_moe.cl"
            "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm/xe_gemm_naive.cl"
    VERBATIM
  )
  add_executable(test_router_tail_tv0
    test_router_tail_tv0.cpp
    "${_rt_tv0_dir}/rt_router_topk.inc"
    "${_rt_tv0_dir}/rt_router_mtp_topk.inc"
    "${_rt_tv0_dir}/rt_weighted_accum.inc"
    "${_rt_tv0_dir}/rt_eu_build_legacy.inc"
    "${_rt_tv0_dir}/rt_eu_build_v18.inc"
    "${_rt_tv0_dir}/rt_eu_v4_v18.inc"
    "${_rt_tv0_dir}/rt_eu_reduce.inc"
    "${_rt_tv0_dir}/rt_moe_w4_fused.inc"
    "${_rt_tv0_dir}/rt_gemv_moe_w4.inc"
    "${_rt_tv0_dir}/rt_prefill_sort_reduce.inc"
    "${_rt_tv0_dir}/rt_moe_slot_naive.inc"
  )
  target_include_directories(test_router_tail_tv0 PRIVATE
    "${CMAKE_SOURCE_DIR}/tests"
    "${CMAKE_SOURCE_DIR}/tests/xe_seq"
    "${CMAKE_SOURCE_DIR}/src/runtime"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/mtp"
    "${CMAKE_SOURCE_DIR}/src/kernels/xe/gemm"
    "${_rt_tv0_dir}"
  )
  target_compile_options(test_router_tail_tv0 PRIVATE -ffp-contract=off)
  target_link_libraries(test_router_tail_tv0 PRIVATE
    arcjet_xe_mtp
    arcjet_xe_gemm
    arcjet_pack_lib
    arcjet_cpu_ops
    Threads::Threads
  )
  add_test(NAME mtp.router_tail_tv0 COMMAND test_router_tail_tv0)
else()
  message(STATUS "t18 CL-emulation tests skipped (needs python3 + threads)")
endif()

if(ARCJET_ENABLE_GPU)
  add_executable(test_gpu_mtp_expert_union test_gpu_mtp_expert_union.cpp)
  target_include_directories(test_gpu_mtp_expert_union PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(test_gpu_mtp_expert_union PRIVATE
    arcjet_runtime
    arcjet_xe_kernels
    arcjet_pack_lib
    arcjet_cpu_ops
  )
  add_test(NAME mtp.gpu_expert_union COMMAND test_gpu_mtp_expert_union)

  # Ticket 25: wide-M dense matmul bit-identity vs the chunked path (+ ARCJET_WIDE_BENCH=1 bench)
  add_executable(test_gpu_mtp_wide test_gpu_mtp_wide.cpp)
  target_include_directories(test_gpu_mtp_wide PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(test_gpu_mtp_wide PRIVATE
    arcjet_runtime
    arcjet_xe_kernels
    arcjet_pack_lib
    arcjet_cpu_ops
  )
  add_test(NAME mtp.gpu_wide COMMAND test_gpu_mtp_wide)

  add_executable(test_gpu_mtp_e2e test_gpu_mtp_e2e.cpp)
  target_include_directories(test_gpu_mtp_e2e PRIVATE "${CMAKE_SOURCE_DIR}/tests")
  target_link_libraries(test_gpu_mtp_e2e PRIVATE
    arcjet_qwen4
    arcjet_pack_lib
    arcjet_cpu_ops
    arcjet_parity
  )
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(test_gpu_mtp_e2e PRIVATE -rdynamic)  # names in ARCJET_TEST_ALLOC_BACKTRACE dumps
  endif()
  add_test(NAME mtp.gpu_e2e COMMAND test_gpu_mtp_e2e)
  # Ticket 32a: the conversation-slot test loads 5 runners; in the same process that alone (slots or
  # not) makes the later zero-alloc order guard see 1 allocation (verification/v11-perf/t32a/19g_*), so
  # it runs in its own process.
  add_test(NAME mtp.gpu_t32a_slots COMMAND test_gpu_mtp_e2e --filter gpu_t32a)
  set_tests_properties(mtp.gpu_t32a_slots PROPERTIES ENVIRONMENT "ARCJET_TEST_T32A_SLOTS=1")
  # Ticket 32b: interleaved requests == solo requests (own process, like the 32a slot tests).
  add_test(NAME mtp.gpu_t32b_interleave COMMAND test_gpu_mtp_e2e --filter gpu_t32b)
  set_tests_properties(mtp.gpu_t32b_interleave PROPERTIES ENVIRONMENT "ARCJET_TEST_T32A_SLOTS=1")
endif()
