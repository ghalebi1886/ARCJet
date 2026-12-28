# Third-Party Notices

ARCJet is licensed under the [MIT License](LICENSE). This repository incorporates or interoperates with the following third-party components, data, and libraries.

---

## 1. Vendored Source & Data

### `third_party/stb/stb_image.h` (v2.34)
- **Author:** Sean Barrett and contributors (`http://nothings.org/stb`)
- **License:** Dual-licensed under MIT License or Public Domain (Unlicense). Full license text is embedded at the end of `third_party/stb/stb_image.h`.
- **ARCJet modifications:** Local patches add `STBI_ARCJET_WORK` pixel/work-budget accounting hooks and a progressive JPEG EOI buffer-refill guard to harden decoding of untrusted images.

### `src/models/qwen4_35b_a3b/draft_vocab_qwen4.inc`
- **Source:** Basalt `data/draft-vocab/qwen4-mtp.txt` (40,282 frequency-ranked Qwen4 draft vocabulary token IDs)
- **Copyright:** Copyright (c) 2026 Jesús Gulfo
- **License:** MIT License (full notice reproduced at the top of `src/models/qwen4_35b_a3b/draft_vocab_qwen4.inc`).

---

## 2. Dynamic Build & Runtime Dependencies (Not Vendored)

These libraries are installed via the host OS or container package manager at build/runtime and are not vendored in this repository:

| Component | Usage in ARCJet | Upstream License |
| :--- | :--- | :--- |
| **oneAPI Level Zero (`libze_loader` / `libze1`)** | GPU device discovery, USM memory, command lists | MIT License |
| **Intel Compute Runtime (`libze-intel-gpu1`, `intel-ocloc`)** | Intel Arc Xe driver & offline AOT OpenCL C compiler | MIT License |
| **`libwebp` (`libwebp7` / `libwebp-dev`)** | Optional WebP image decoding in `arcjet-server` | BSD-3-Clause |
| **FFmpeg libraries (`libavformat`, `libavcodec`, `libswscale`, `libavutil`)** | Dynamically linked **only** by the standalone sandboxed `arcjet-video-decode` helper process (`arcjet-server` does not link FFmpeg) | LGPL-2.1+ (note: Ubuntu 24.04 `libavcodec60` builds include GPLv2+ codecs; anyone redistributing pre-built Docker images containing Ubuntu FFmpeg binaries must comply with the corresponding GPL/LGPL terms, including source-availability obligations) |

---

## 3. Format Interoperability & Algorithm References

ARCJet is a from-scratch C++20 / OpenCL C implementation that reads open model formats and implements published inference algorithms:

- **GGUF / `IQ4_NL` / `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` format interoperability:** Compatible with block layouts defined by [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License).
- **Qwen4 / Qwen2VL / Qwen3VL model architecture, chat template, and vision preprocessor parity:** Compatible with open model metadata, tokenizer files, and chat templates published by Qwen / Hugging Face `transformers` (Apache-2.0). No model weights are distributed in this repository.
- **Speculative decoding & optional drafter sidecar compatibility:**
  - Lossless block verification based on Sun et al., *"Block Verification Accelerates Speculative Decoding"* (ICLR 2025).
  - Compatible with optional external Apache-2.0 sidecar weights (such as `CodeMTP`, `DFlash2`, or `EAGLE-3` draft checkpoints) supplied by the user.
- **Counter-based PRNG (`Philox-4x32-10`):** Independent implementation of the Philox-4x32-10 algorithm described in Salmon et al., *"Parallel Random Numbers: As Easy as 1, 2, 3"* (SC11; Random123 reference under BSD-3-Clause).

---

## 4. Trademarks

ARCJet is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Intel Corporation, Alibaba Cloud / Qwen, Anthropic, OpenAI, or UGREEN. All product names, logos, and trademarks are the property of their respective owners.
