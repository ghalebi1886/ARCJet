// ARCJet v1.4: Dedicated 256-GRF (-ze-opt-large-register-file) AOT module for
// FSA query-batched XMX (dpas.8x8x16) QSA prefill kernels (`qsa_fsa_prefill_gqa8_xmx_*`),
// keeping all 55 decode/indexer kernels in `qsa_fused.cl` at 128 GRF with 0 spills.
#define ARCJET_BUILD_QSA_FSA_XMX 1
#define ARCJET_QSA_FSA_ONLY 1
#include "qsa_fused.cl"
