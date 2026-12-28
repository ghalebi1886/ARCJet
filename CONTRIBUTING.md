# Contributing to ARCJet

Contributions, bug reports, hardware ports to additional Intel Arc architectures, and kernel benchmarks are welcome.

## Development Principles

Please review [CODING_STANDARDS.md](CODING_STANDARDS.md) and [GLOSSARY.md](GLOSSARY.md) before opening a pull request. The key rules are:

1. **Strict layer boundary:** Keep `src/runtime/` and `src/kernels/` model-agnostic (zero `Qwen4` symbols). All Qwen4 architecture, scheduling, and tensor naming live in `src/models/qwen4_35b_a3b/`.
2. **Zero warnings (`-Werror`):** All C++20 targets must compile cleanly with `-Wall -Wextra -Wpedantic -Werror`.
3. **Zero GPU register spills:** Every new or modified OpenCL C kernel compiled via `ocloc` must verify `0` GRF spills (`spill_mem_size == 0`) and `0` private-memory spills (`private_size == 0`).
4. **Honest hardware verification:** Performance claims must include reproducible measurements (GPU model, driver/IGC version, model quant, and baseline comparison). Do not extrapolate throughput numbers from CPU emulation.
5. **No model weights or personal data:** Never commit `.gguf`, `.arcjet`, `.safetensors`, `.env` files, API keys, or host-specific IP addresses/paths.

## Building & Running Tests Locally

### macOS (CPU + OpenCL Kernel Emulation Tests)

```bash
brew install webp ninja
./scripts/build-local.sh -DCMAKE_CXX_FLAGS="-Werror"
ctest --test-dir build-local --output-on-failure -j4
```

### Linux (CPU-only Build & Tests)

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DARCJET_ENABLE_GPU=OFF \
  -DCMAKE_CXX_FLAGS="-Werror"
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure -j4
```

### Linux with Intel Arc GPU (Level Zero + `ocloc` AOT)

```bash
cmake -S . -B build-gpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DARCJET_ENABLE_GPU=ON \
  -DARCJET_OCLOC_DEVICE=arl-h \
  -DARCJET_X86_V3=ON \
  -DCMAKE_CXX_FLAGS="-Werror"
cmake --build build-gpu -j"$(nproc)"
ctest --test-dir build-gpu --output-on-failure -j4
```

To audit a compiled AOT kernel module for zero GRF register spills:

```bash
python3 tests/mtp/t25_zeinfo_check.py build-gpu/xe_bins/xe_w6_decode_arl-h.bin
```

## Pull Request Checklist

- [ ] CPU build passes with `-Werror` and `ctest --output-on-failure` is 100% green.
- [ ] For GPU/kernel changes: `ocloc` AOT compile succeeds with `0` spills and GPU parity tests pass.
- [ ] For deployment/Docker changes: `./tests/deploy/validate_deploy_files.sh` passes.
- [ ] New environment variables or flags are documented in `deploy/.env.example` and `docs/`.
- [ ] Third-party code or data additions are recorded in `THIRD_PARTY_NOTICES.md`.
