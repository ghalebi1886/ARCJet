#ifndef ARCJET_XE_ROUTER_TAIL_POLICY_H
#define ARCJET_XE_ROUTER_TAIL_POLICY_H

#ifdef __OPENCL_C_VERSION__
#define RT_TAIL_DEF(V)
#define RT_TAIL_LOCAL __local
#else
#ifndef RT_TAIL_DEF
#define RT_TAIL_DEF(V) = (V)
#endif
#ifndef RT_TAIL_LOCAL
#define RT_TAIL_LOCAL
#endif
#endif

// Shared token-local norm-weighted adaptive top-K tail pruning + orthogonal shrinkage (`alpha*`)
// helper used by both `moe_router_topk_softmax_kernel` (`hc_and_norm.cl`) and
// `mtp_verify_router_topk_softmax_kernel` (`xe_mtp_ops.cl`), guaranteeing `TV == 0.0` bit-exact
// batch invariance across `M = 1` decode, `M = 4` MTP verify, and `T >= 2` prefill.
// Callers supply outermost-scope `__local float tail_a[32]` and `__local uint tail_ord[32]`
// (`CODING_STANDARDS.md §3.7`, zero private stack arrays).
inline void apply_router_tail_policy_inplace(__global uint* ids,
                                             __global float* wts,
                                             uint top_k,
                                             uint num_experts,
                                             __global const float* expert_nu,
                                             float rho_out,
                                             float eps2_tail,
                                             RT_TAIL_LOCAL float* tail_a,
                                             RT_TAIL_LOCAL uint* tail_ord) {
  if (!(eps2_tail > 0.0f) || top_k <= 1u || top_k > 32u) return;

  for (uint s = 0u; s < top_k; ++s) {
    const uint e = ids[s];
    const float nu = (expert_nu != 0 && e < num_experts) ? fmax(expert_nu[e], 0.0f) : 1.0f;
    tail_a[s] = wts[s] * nu;
    tail_ord[s] = s;
  }
  if (expert_nu != 0) {
    for (uint i = 1u; i < top_k; ++i) {
      const uint cur = tail_ord[i];
      const float ca = tail_a[cur];
      uint j = i;
      while (j > 0u && tail_a[tail_ord[j - 1u]] < ca) {
        tail_ord[j] = tail_ord[j - 1u];
        --j;
      }
      tail_ord[j] = cur;
    }
  }

  float e_tot = 0.0f;
  for (uint j = 0u; j < top_k; ++j) {
    const float aj = tail_a[tail_ord[j]];
    e_tot = fma(aj, aj, e_tot);
  }
  if (!(e_tot > 0.0f)) return;

  const float budget = eps2_tail * e_tot;
  float tail_e = 0.0f;
  uint k_keep = top_k;
  for (uint step = 0u; step + 1u < top_k; ++step) {
    const uint j = top_k - 1u - step;
    const float aj = tail_a[tail_ord[j]];
    const float next_tail = fma(aj, aj, tail_e);
    if (next_tail <= budget) {
      tail_e = next_tail;
      k_keep = j;
    } else {
      break;
    }
  }
  if (k_keep >= top_k) return;

  float alpha = 1.0f;
  if (rho_out > 0.0f) {
    const float rho = fmin(rho_out, 0.999999f);
    float s1k = 0.0f;
    float s2k = 0.0f;
    for (uint j = 0u; j < k_keep; ++j) {
      const float aj = tail_a[tail_ord[j]];
      s1k += aj;
      s2k = fma(aj, aj, s2k);
    }
    float s1t = 0.0f;
    for (uint j = k_keep; j < top_k; ++j) {
      s1t += tail_a[tail_ord[j]];
    }
    const float denom = (1.0f - rho) * s2k + rho * (s1k * s1k);
    if (denom > 1.0e-30f && s1t > 0.0f) {
      alpha = 1.0f + (rho * s1k * s1t) / denom;
    }
  }
  if (alpha != 1.0f) {
    for (uint j = 0u; j < k_keep; ++j) {
      wts[tail_ord[j]] *= alpha;
    }
  }
  for (uint j = k_keep; j < top_k; ++j) {
    const uint s = tail_ord[j];
    ids[s] = 0xFFFFFFFFu;
    wts[s] = 0.0f;
  }
}

#endif  // ARCJET_XE_ROUTER_TAIL_POLICY_H
