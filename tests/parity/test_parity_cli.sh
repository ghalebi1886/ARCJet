#!/usr/bin/env bash
set -euo pipefail

BIN="$1"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/arcjet_parity_cli.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

python3 - "${TMP_DIR}" <<'PY'
import json, os, struct, sys

root = sys.argv[1]
for name, vals, toks in [
    ("ref", [1.0, 2.0, 3.0, 4.0], [10, 20, 30, 40]),
    ("cand_pass", [1.0, 2.0, 3.0, 4.0], [10, 20, 30, 40]),
    ("cand_fail", [4.0, -3.0, 2.0, -1.0], [10, 99, 30, 40]),
]:
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "layer_0.bin"), "wb") as f:
        f.write(struct.pack("<4f", *vals))
    manifest = {
        "prompt_tokens": [1, 2],
        "generated_tokens": toks,
        "tensors": [
            {
                "step": 0,
                "name": "layer_0",
                "file": "layer_0.bin",
                "dtype": "f32",
                "ne": [4, 1, 1, 1],
                "n_elems": 4,
                "n_bytes": 16,
            }
        ],
    }
    with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f)
PY

# 1. Passing case must exit 0 and emit MD + JSON
"${BIN}" compare \
  --ref "${TMP_DIR}/ref" \
  --cand "${TMP_DIR}/cand_pass" \
  --out-md "${TMP_DIR}/pass.md" \
  --out-json "${TMP_DIR}/pass.json"

grep -q "PASS" "${TMP_DIR}/pass.md"
grep -q '"passed": true' "${TMP_DIR}/pass.json"

# 2. Failing case must exit non-zero (1) and emit MD + JSON
set +e
"${BIN}" compare \
  --ref "${TMP_DIR}/ref" \
  --cand "${TMP_DIR}/cand_fail" \
  --out-md "${TMP_DIR}/fail.md" \
  --out-json "${TMP_DIR}/fail.json"
rc=$?
set -e

if [[ "${rc}" -eq 0 ]]; then
  echo "Expected non-zero exit code on parity failure, got 0" >&2
  exit 1
fi
grep -q "FAIL" "${TMP_DIR}/fail.md"
grep -q '"passed": false' "${TMP_DIR}/fail.json"
