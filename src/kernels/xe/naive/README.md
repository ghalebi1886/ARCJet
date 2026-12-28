# Naive Xe Kernel Baseline (T05)

Initial correctness-first AOT OpenCL C (`ocloc -device arl-h`) kernels live behind the frozen
`include/arcjet/xe_dispatch.h` seam in disjoint Wave 3 directories:

- `../common/xe_quant_dequant.h`: canonical SG=8 coalesced `u32` dequantization matching
  `src/kernels/cpu/dequant.cpp` bit-for-bit across all 9 matrix dtypes.
- `../gemv/xe_gemv_naive.cl`: initial naive GEMV & embedding lookup (replaced by T07).
- `../gemm/xe_gemm_naive.cl`: initial naive GEMM (replaced by T08).
- `../seq/xe_seq_naive.cl`: initial naive RMSNorm, HC, Engram, DeltaNet, QSA, MoE router (replaced by T09).
