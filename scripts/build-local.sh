#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ARCJET_BUILD_DIR:-${ROOT_DIR}/build-local}"
BUILD_TYPE="${ARCJET_BUILD_TYPE:-RelWithDebInfo}"

GENERATOR_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  GENERATOR_ARGS=(-G Ninja)
fi

SDK_ARGS=()
if [[ "$(uname -s)" == "Darwin" ]]; then
  XCODE_SDK="/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
  if [[ -d "${XCODE_SDK}" ]]; then
    SDK_ARGS=(-DCMAKE_OSX_SYSROOT="${XCODE_SDK}")
  fi
fi

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
  "${GENERATOR_ARGS[@]}" \
  "${SDK_ARGS[@]}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  "$@"

cmake --build "${BUILD_DIR}" --parallel
ctest --test-dir "${BUILD_DIR}" --output-on-failure
