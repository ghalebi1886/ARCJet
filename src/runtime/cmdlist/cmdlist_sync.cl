// Model-agnostic utility kernels for pre-recorded Level Zero command list verification
// and GPU-side uniform / counter synchronization.

typedef struct __attribute__((aligned(64))) {
  uint token_id;
  uint seq_pos;
  uint kv_len;
  uint n_pool;
  uint engram_slot;
  uint step_seq;
  uint flags;
  uint reserved[9];
} DecodeStepUniformCl;

__kernel void cmdlist_uniform_step_kernel(__global const DecodeStepUniformCl* u,
                                          __global float* state,
                                          __global float* out,
                                          uint count) {
  const uint i = get_global_id(0);
  if (i >= count) return;
  const uint tok = u->token_id;
  const uint pos = u->seq_pos;
  const float x = (float)((tok * 31u + pos * 17u + i * 13u) & 1023u) * 0.001f;
  const float s = fma(state[i], 0.9375f, x);
  state[i] = s;
  out[i] = fma(s, 1.0625f, (float)u->engram_slot * 0.01f + (float)u->n_pool * 0.005f);
}

__kernel void cmdlist_scalar_step_kernel(uint token_id,
                                         uint seq_pos,
                                         __global float* state,
                                         __global float* out,
                                         uint count) {
  const uint i = get_global_id(0);
  if (i >= count) return;
  const float x = (float)((token_id * 31u + seq_pos * 17u + i * 13u) & 1023u) * 0.001f;
  const float s = fma(state[i], 0.9375f, x);
  state[i] = s;
  out[i] = fma(s, 1.0625f, (float)(seq_pos & 7u) * 0.01f);
}

__kernel void cmdlist_add_one_kernel(__global float* buf, uint count) {
  const uint i = get_global_id(0);
  if (i >= count) return;
  buf[i] = buf[i] + 1.0f;
}

__kernel void cmdlist_chain_inc_kernel(__global uint* counter) {
  if (get_global_id(0) == 0u) {
    counter[0] = counter[0] + 1u;
  }
}
