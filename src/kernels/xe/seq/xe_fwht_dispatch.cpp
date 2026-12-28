#include "xe_fwht_dispatch.h"

#include "xe_launch_util.h"

namespace arcjet::xe::seq {

namespace {

#ifdef ARCJET_ENABLE_GPU
constexpr const char* kModFwhtOps = "xe_fwht_ops";

Result<void> launch_fwht_kernel(const XeExecContext& exec,
                                const char* kernel_name,
                                const void* src_dev,
                                void* dst_dev,
                                uint32_t num_blocks,
                                uint32_t local_size,
                                uint32_t seed_id,
                                bool apply_signs) {
  if (num_blocks == 0u) return Result<void>::Ok();
  if (!exec.modules || !src_dev || !dst_dev) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             std::string(kernel_name) + ": null exec.modules or buffer pointer");
  }
  auto kres = exec.modules->get_kernel(kModFwhtOps, kernel_name);
  if (!kres.ok()) return Result<void>::Err(kres.error(), kres.message());
  ze_kernel_handle_t k = kres.value();

  const uint32_t signs_flag = apply_signs ? 1u : 0u;
  uint32_t a = 0u;
  auto r = detail::set_arg(k, a++, src_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, dst_dev);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, num_blocks);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, seed_id);
  if (!r.ok()) return r;
  r = detail::set_arg(k, a++, signs_flag);
  if (!r.ok()) return r;
  return detail::launch_1d(exec, k, num_blocks, local_size);
}
#endif

}  // namespace

Result<void> fwht_init(const XeExecContext& exec) {
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  if (!exec.modules) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "fwht_init: null ZeModuleCache");
  }
  auto r = exec.modules->load_module(kModFwhtOps);
  if (!r.ok()) return Result<void>::Err(r.error(), r.message());
  return Result<void>::Ok();
#endif
}

Result<void> fwht256_signs_f32(const XeExecContext& exec,
                               const float* src_dev,
                               float* dst_dev,
                               uint32_t num_rows,
                               uint32_t seed_id,
                               bool apply_signs) {
  if (num_rows == 0u) return Result<void>::Ok();
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  (void)src_dev;
  (void)dst_dev;
  (void)seed_id;
  (void)apply_signs;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  return launch_fwht_kernel(exec, "fwht256_signs_f32_kernel", src_dev, dst_dev, num_rows, 64u,
                            seed_id, apply_signs);
#endif
}

Result<void> fwht512_f32(const XeExecContext& exec,
                         const float* src_dev,
                         float* dst_dev,
                         uint32_t num_rows,
                         uint32_t seed_id,
                         bool apply_signs) {
  if (num_rows == 0u) return Result<void>::Ok();
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  (void)src_dev;
  (void)dst_dev;
  (void)seed_id;
  (void)apply_signs;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  return launch_fwht_kernel(exec, "fwht512_f32_kernel", src_dev, dst_dev, num_rows, 64u, seed_id,
                            apply_signs);
#endif
}

Result<void> fwht512_f16_in_f32(const XeExecContext& exec,
                                const uint16_t* src_f16_dev,
                                uint16_t* dst_f16_dev,
                                uint32_t num_rows,
                                uint32_t seed_id,
                                bool apply_signs) {
  if (num_rows == 0u) return Result<void>::Ok();
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  (void)src_f16_dev;
  (void)dst_f16_dev;
  (void)seed_id;
  (void)apply_signs;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  return launch_fwht_kernel(exec, "fwht512_f16_f32_kernel", src_f16_dev, dst_f16_dev, num_rows,
                            64u, seed_id, apply_signs);
#endif
}

Result<void> fwht2048_f32(const XeExecContext& exec,
                          const float* src_dev,
                          float* dst_dev,
                          uint32_t num_blocks,
                          uint32_t seed_id,
                          bool apply_signs) {
  if (num_blocks == 0u) return Result<void>::Ok();
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  (void)src_dev;
  (void)dst_dev;
  (void)seed_id;
  (void)apply_signs;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  return launch_fwht_kernel(exec, "fwht2048_f32_kernel", src_dev, dst_dev, num_blocks, 256u,
                            seed_id, apply_signs);
#endif
}

Result<void> fwht4096_signs_f32(const XeExecContext& exec,
                                const float* src_dev,
                                float* dst_dev,
                                uint32_t num_rows,
                                uint32_t seed_id,
                                bool apply_signs) {
  if (num_rows == 0u) return Result<void>::Ok();
#ifndef ARCJET_ENABLE_GPU
  (void)exec;
  (void)src_dev;
  (void)dst_dev;
  (void)seed_id;
  (void)apply_signs;
  return Result<void>::Err(ErrorCode::UNSUPPORTED, "GPU backend disabled");
#else
  return launch_fwht_kernel(exec, "fwht4096_signs_f32_kernel", src_dev, dst_dev, num_rows, 256u,
                            seed_id, apply_signs);
#endif
}

Result<void> fwht_transform_f32(const XeExecContext& exec,
                                const float* src_dev,
                                float* dst_dev,
                                uint32_t num_rows,
                                uint32_t row_dim,
                                const TensorRotationMeta& meta) {
  if (!meta.enabled() || num_rows == 0u) return Result<void>::Ok();
  const uint32_t B = meta.block_size();
  if (B == 0u || row_dim == 0u || (row_dim % B) != 0u) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "fwht_transform_f32: row_dim must be a positive multiple of block_size");
  }
  const uint64_t total_blocks = static_cast<uint64_t>(num_rows) * (row_dim / B);
  if (total_blocks > UINT32_MAX) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT,
                             "fwht_transform_f32: total block count overflow");
  }
  const uint32_t nb = static_cast<uint32_t>(total_blocks);
  switch (meta.kind) {
    case RotationKind::FWHT_256:
      return fwht256_signs_f32(exec, src_dev, dst_dev, nb, meta.seed_id, meta.signs_online);
    case RotationKind::FWHT_512:
      return fwht512_f32(exec, src_dev, dst_dev, nb, meta.seed_id, meta.signs_online);
    case RotationKind::FWHT_2048:
      return fwht2048_f32(exec, src_dev, dst_dev, nb, meta.seed_id, meta.signs_online);
    case RotationKind::FWHT_4096:
      return fwht4096_signs_f32(exec, src_dev, dst_dev, nb, meta.seed_id, meta.signs_online);
    case RotationKind::NONE:
    default:
      return Result<void>::Ok();
  }
}

}  // namespace arcjet::xe::seq
