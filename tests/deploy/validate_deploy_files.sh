#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

fail() {
  echo "FAIL: $1" >&2
  exit 1
}

check_file() {
  local f="${ROOT_DIR}/$1"
  [[ -f "${f}" ]] || fail "Missing required file: $1"
}

check_grep() {
  local pattern="$1"
  local file="${ROOT_DIR}/$2"
  local desc="$3"
  grep -Eq -- "${pattern}" "${file}" || fail "${desc} (missing '${pattern}' in $2)"
}

check_fgrep() {
  local literal="$1"
  local file="${ROOT_DIR}/$2"
  local desc="$3"
  grep -Fq -- "${literal}" "${file}" || fail "${desc} (missing '${literal}' in $2)"
}

check_not_grep() {
  local pattern="$1"
  local file="${ROOT_DIR}/$2"
  local desc="$3"
  if grep -Eiq -- "${pattern}" "${file}"; then
    fail "${desc} (forbidden '${pattern}' found in $2)"
  fi
}

echo "[validate_deploy_files] Checking required deploy deliverables..."
check_file "docker/Dockerfile.prod"
check_file "docker/Dockerfile.dev"
check_file "deploy/entrypoint.sh"
check_file "deploy/docker-compose.yml"
check_file "deploy/seccomp-iouring.json"
check_file "deploy/.env.example"
check_file "deploy/open-webui-config.md"
check_file "deploy/ollama-shim-config.yaml"
check_file "docs/deployment.md"
check_file "docs/clients.md"

echo "[validate_deploy_files] Checking docker/Dockerfile.prod & docker/Dockerfile.dev..."
check_grep "^FROM ubuntu:24\.04 AS builder" "docker/Dockerfile.prod" "Multi-stage builder missing"
check_grep "^FROM ubuntu:24\.04 AS runtime" "docker/Dockerfile.prod" "Multi-stage runtime missing"
check_fgrep "ARG ARCJET_OCLOC_DEVICE=arl-h" "docker/Dockerfile.prod" "ARCJET_OCLOC_DEVICE build arg missing"
check_grep "libze1" "docker/Dockerfile.prod" "libze1 runtime package missing"
check_grep "libze-intel-gpu1" "docker/Dockerfile.prod" "libze-intel-gpu1 runtime package missing"
check_grep "libwebp-dev" "docker/Dockerfile.prod" "libwebp-dev builder package missing"
check_grep "libwebp7" "docker/Dockerfile.prod" "libwebp7 runtime package missing"
check_grep "libavformat-dev" "docker/Dockerfile.prod" "libavformat-dev builder package missing"
check_grep "libavcodec-dev" "docker/Dockerfile.prod" "libavcodec-dev builder package missing"
check_grep "libswscale-dev" "docker/Dockerfile.prod" "libswscale-dev builder package missing"
check_grep "libavutil-dev" "docker/Dockerfile.prod" "libavutil-dev builder package missing"
check_fgrep "-DARCJET_REQUIRE_VIDEO_DECODE=ON" "docker/Dockerfile.prod" "-DARCJET_REQUIRE_VIDEO_DECODE=ON missing in Dockerfile.prod"
check_grep "libavformat60" "docker/Dockerfile.prod" "libavformat60 runtime package missing"
check_grep "libavcodec60" "docker/Dockerfile.prod" "libavcodec60 runtime package missing"
check_grep "libswscale7" "docker/Dockerfile.prod" "libswscale7 runtime package missing"
check_grep "libavutil58" "docker/Dockerfile.prod" "libavutil58 runtime package missing"
check_grep "curl" "docker/Dockerfile.prod" "curl package missing for healthcheck"
check_grep "strip --strip-all" "docker/Dockerfile.prod" "strip --strip-all on prod binaries missing"
check_fgrep "/build/src/vision/arcjet-video-decode" "docker/Dockerfile.prod" "arcjet-video-decode build/strip path missing in Dockerfile.prod"
check_grep "arcjet-server" "docker/Dockerfile.prod" "arcjet-server binary copy missing"
check_grep "arcjet-pack" "docker/Dockerfile.prod" "arcjet-pack binary copy missing"
check_grep "arcjet-run" "docker/Dockerfile.prod" "arcjet-run binary copy missing"
check_fgrep "COPY --from=builder /build/src/vision/arcjet-video-decode /app/bin/arcjet-video-decode" "docker/Dockerfile.prod" "arcjet-video-decode binary copy missing"
check_fgrep 'xe_screened_lm_head_${ARCJET_OCLOC_DEVICE}.bin' "docker/Dockerfile.prod" "xe_screened_lm_head verification missing"
check_fgrep 'COPY --from=builder /build/xe_bins/*_${ARCJET_OCLOC_DEVICE}.bin /app/xe_bins/' "docker/Dockerfile.prod" "Dockerfile.prod must copy only *_\${ARCJET_OCLOC_DEVICE}.bin"
check_grep "EXPOSE 8089" "docker/Dockerfile.prod" "EXPOSE 8089 missing"
check_not_grep "oneapi|icpx|dpcpp|intel-oneapi|ipex|sycl|mkl" "docker/Dockerfile.prod" "oneAPI/SYCL/MKL bloat forbidden in Dockerfile.prod"
check_not_grep "(^|[[:space:]])(ffmpeg|libavdevice[0-9-]*|libavfilter[0-9-]*)([[:space:]]|\\\\|$)" "docker/Dockerfile.prod" "Full ffmpeg / libavdevice / libavfilter bloat forbidden in Dockerfile.prod"
check_grep "libwebp-dev" "docker/Dockerfile.dev" "libwebp-dev package missing in Dockerfile.dev"
check_grep "libavformat-dev" "docker/Dockerfile.dev" "libavformat-dev package missing in Dockerfile.dev"
check_grep "libavcodec-dev" "docker/Dockerfile.dev" "libavcodec-dev package missing in Dockerfile.dev"
check_grep "libswscale-dev" "docker/Dockerfile.dev" "libswscale-dev package missing in Dockerfile.dev"
check_grep "libavutil-dev" "docker/Dockerfile.dev" "libavutil-dev package missing in Dockerfile.dev"
check_not_grep "^[[:space:]]*[^#].*(oneapi|icpx|dpcpp|intel-oneapi|ipex|sycl|mkl)" "docker/Dockerfile.dev" "oneAPI/SYCL/MKL bloat forbidden in Dockerfile.dev"
check_not_grep "^[[:space:]]*[^#].*(^|[[:space:]])(ffmpeg|libavdevice[0-9-]*|libavfilter[0-9-]*)([[:space:]]|\\\\|$)" "docker/Dockerfile.dev" "Full ffmpeg / libavdevice / libavfilter bloat forbidden in Dockerfile.dev"

echo "[validate_deploy_files] Checking deploy/docker-compose.yml..."
check_fgrep '${ARCJET_BIND_HOST:-127.0.0.1}:8089:8089' "deploy/docker-compose.yml" "Safe loopback-default port 8089 binding missing"
check_grep "/dev/dri/renderD128:/dev/dri/renderD128" "deploy/docker-compose.yml" "/dev/dri/renderD128 device passthrough missing"
check_grep "/dev/dri/card0:/dev/dri/card0" "deploy/docker-compose.yml" "/dev/dri/card0 device passthrough missing"
check_fgrep '${RENDER_GID:-105}' "deploy/docker-compose.yml" "RENDER_GID group_add missing"
check_fgrep '${VIDEO_GID:-44}' "deploy/docker-compose.yml" "VIDEO_GID group_add missing"
check_fgrep '${ARCJET_MODELS_DIR:-./models}:/models:ro' "deploy/docker-compose.yml" "Parameterized models read-only mount missing"
check_fgrep '${ARCJET_KVCACHE_DIR:-./kvcache}:/kvcache' "deploy/docker-compose.yml" "Parameterized SSD prefix cache mount missing"
check_fgrep 'ARCJET_ADMIN_TOKEN: "${ARCJET_ADMIN_TOKEN:-}"' "deploy/docker-compose.yml" "ARCJET_ADMIN_TOKEN env var missing"
check_fgrep 'ARCJET_CORS_ORIGIN: "${ARCJET_CORS_ORIGIN:-*}"' "deploy/docker-compose.yml" "ARCJET_CORS_ORIGIN env var missing"
check_fgrep 'ARCJET_KV_CACHE_DIR: "${ARCJET_KV_CACHE_DIR:-/kvcache}"' "deploy/docker-compose.yml" "ARCJET_KV_CACHE_DIR default missing"
check_grep "kv-cache-dir" "deploy/entrypoint.sh" "entrypoint must pass --kv-cache-dir"
check_grep "/kvcache" "docs/deployment.md" "SSD prefix cache mount undocumented"
check_grep "mem_limit:" "deploy/docker-compose.yml" "mem_limit OOM guard missing"
check_grep "healthcheck:" "deploy/docker-compose.yml" "healthcheck missing"
check_grep "curl.*-fsS.*http://127\.0\.0\.1:8089/health" "deploy/docker-compose.yml" "healthcheck must use curl -fsS /health so 503 warming_up gates readiness"
check_grep "start_period:" "deploy/docker-compose.yml" "healthcheck start_period missing"
check_fgrep 'ARCJET_QUANT: "${ARCJET_QUANT:-ud-iq4-xs}"' "deploy/docker-compose.yml" "ARCJET_QUANT default missing"
check_fgrep 'ARCJET_MODEL: "${ARCJET_MODEL:-}"' "deploy/docker-compose.yml" "ARCJET_MODEL must default empty so ARCJET_QUANT works"
check_fgrep 'ARCJET_ENGRAM: "${ARCJET_ENGRAM:-}"' "deploy/docker-compose.yml" "ARCJET_ENGRAM must default empty so ARCJET_QUANT works"
check_grep "ARCJET_ENGRAM_MODE" "deploy/docker-compose.yml" "ARCJET_ENGRAM_MODE env var missing"
check_fgrep 'ARCJET_MTP_K: "${ARCJET_MTP_K:-3}"' "deploy/docker-compose.yml" "ARCJET_MTP_K fixed K=3 default missing"
check_grep "^ARCJET_MTP_K=3$" "deploy/.env.example" "ARCJET_MTP_K=3 default missing from .env.example"
check_grep "ARCJET_CTX_LEN" "deploy/docker-compose.yml" "ARCJET_CTX_LEN env var missing"
check_grep "ARCJET_WARMUP_TOKENS" "deploy/docker-compose.yml" "ARCJET_WARMUP_TOKENS env var missing"
check_grep "ARCJET_WARMUP_TOKENS" "deploy/.env.example" "ARCJET_WARMUP_TOKENS missing from .env.example"
check_fgrep 'ARCJET_MODEL_ALIASES: "${ARCJET_MODEL_ALIASES:-}"' "deploy/docker-compose.yml" "ARCJET_MODEL_ALIASES must default empty"
check_grep "^ARCJET_MODEL_ALIASES=$" "deploy/.env.example" "ARCJET_MODEL_ALIASES must be present and empty in .env.example"
check_fgrep 'ARCJET_KV_SLOTS: "${ARCJET_KV_SLOTS:-}"' "deploy/docker-compose.yml" "ARCJET_KV_SLOTS must default empty"
check_fgrep 'ARCJET_KV_QUANT: "${ARCJET_KV_QUANT:-q8g32}"' "deploy/docker-compose.yml" "ARCJET_KV_QUANT default q8g32 missing"
check_fgrep 'ARCJET_KV_SMOOTH_FOLD: "${ARCJET_KV_SMOOTH_FOLD:-1}"' "deploy/docker-compose.yml" "ARCJET_KV_SMOOTH_FOLD default 1 missing"
check_fgrep 'ARCJET_KV_POOL_ROWS: "${ARCJET_KV_POOL_ROWS:-819200}"' "deploy/docker-compose.yml" "ARCJET_KV_POOL_ROWS default 819200 missing"
check_fgrep 'ARCJET_MTP_XMX_VERIFY: "${ARCJET_MTP_XMX_VERIFY:-0}"' "deploy/docker-compose.yml" "ARCJET_MTP_XMX_VERIFY locked default OFF (0) missing"
check_fgrep 'ARCJET_LM_HEAD_2LVL: "${ARCJET_LM_HEAD_2LVL:-auto}"' "deploy/docker-compose.yml" "ARCJET_LM_HEAD_2LVL default auto missing"
check_fgrep 'ARCJET_TREEWY: "${ARCJET_TREEWY:-1}"' "deploy/docker-compose.yml" "ARCJET_TREEWY default 1 missing"
check_fgrep 'ARCJET_HCW_LAZY: "${ARCJET_HCW_LAZY:-1}"' "deploy/docker-compose.yml" "ARCJET_HCW_LAZY default 1 missing"
check_fgrep 'ARCJET_NGRAM_CASCADE: "${ARCJET_NGRAM_CASCADE:-1}"' "deploy/docker-compose.yml" "ARCJET_NGRAM_CASCADE default 1 missing"
check_fgrep 'ARCJET_HETERO_MOE: "${ARCJET_HETERO_MOE:-0}"' "deploy/docker-compose.yml" "ARCJET_HETERO_MOE safe default 0 missing"
check_fgrep 'ARCJET_GLOBAL_SUFFIX_RING: "${ARCJET_GLOBAL_SUFFIX_RING:-1}"' "deploy/docker-compose.yml" "ARCJET_GLOBAL_SUFFIX_RING default 1 missing"
check_fgrep 'ARCJET_SCHED_PREFILL_SHARE_PCT: "${ARCJET_SCHED_PREFILL_SHARE_PCT:-50}"' "deploy/docker-compose.yml" "ARCJET_SCHED_PREFILL_SHARE_PCT default 50 missing"
check_fgrep 'ARCJET_MOE_W4_DPAS: "${ARCJET_MOE_W4_DPAS:-}"' "deploy/docker-compose.yml" "ARCJET_MOE_W4_DPAS default empty (on) missing"
check_fgrep '"/tmp:rw,noexec,nosuid,size=512m"' "deploy/docker-compose.yml" "/tmp tmpfs mount must remain /tmp:rw,noexec,nosuid,size=512m"
for video_var in \
  ARCJET_VIDEO_ENABLED \
  ARCJET_VIDEO_FPS \
  ARCJET_VIDEO_MIN_FRAMES \
  ARCJET_VIDEO_MAX_FRAMES \
  ARCJET_VIDEO_MAX_PIXELS_PER_FRAME \
  ARCJET_VIDEO_TOTAL_MAX_PIXELS \
  ARCJET_VIDEO_MAX_BYTES \
  ARCJET_VIDEO_TIMEOUT_S \
  ARCJET_VIDEO_MAX_PER_REQUEST; do
  check_fgrep "${video_var}: \"\${${video_var}:-}\"" "deploy/docker-compose.yml" "${video_var} empty-default forwarding missing in deploy/docker-compose.yml"
done
for v20_var in \
  ARCJET_MTP_SHORTLIST_K ARCJET_BATCH_SPEC_ALLOCATOR ARCJET_BATCHED_SPEC_DECODE \
  ARCJET_PREFILL_MOE_SHARED_A ARCJET_PREFILL_DENSE_SHARED_A ARCJET_QSA_PREFILL_XMX \
  ARCJET_PREFILL_MOE_OPT \
  ARCJET_DENSE_W8_DPAS \
  ARCJET_DENSE_W8_DPAS_MIN_M \
  ARCJET_SCHED_CHUNK_STICKY \
  ARCJET_SCHED_AGING_SKIPS \
  ARCJET_SCHED_TTFT_BOOST \
  ARCJET_FAST_BATCH_SPEC \
  ARCJET_PREFILL_HC_XMX \
  ARCJET_PREFILL_PREP_A_128 \
  ARCJET_ENGRAM_WARM_NEXT \
  ARCJET_DECODE_W6_FAST; do
  check_fgrep "${v20_var}: \"\${${v20_var}:-}\"" "deploy/docker-compose.yml" "${v20_var} empty-default forwarding missing in deploy/docker-compose.yml"
done
check_fgrep 'ARCJET_EAGLE3_MODEL: "${ARCJET_EAGLE3_MODEL:-}"' "deploy/docker-compose.yml" "ARCJET_EAGLE3_MODEL optional default empty missing"
check_grep "^ARCJET_KV_QUANT=q8g32$" "deploy/.env.example" "ARCJET_KV_QUANT=q8g32 missing from .env.example"
check_grep "^ARCJET_KV_SMOOTH_FOLD=1$" "deploy/.env.example" "ARCJET_KV_SMOOTH_FOLD=1 missing from .env.example"
check_grep "^ARCJET_KV_POOL_ROWS=819200$" "deploy/.env.example" "ARCJET_KV_POOL_ROWS=819200 missing from .env.example"
check_grep "^ARCJET_MTP_XMX_VERIFY=0$" "deploy/.env.example" "ARCJET_MTP_XMX_VERIFY=0 missing from .env.example"
check_grep "^ARCJET_LM_HEAD_2LVL=auto$" "deploy/.env.example" "ARCJET_LM_HEAD_2LVL=auto missing from .env.example"
check_grep "^ARCJET_TREEWY=1$" "deploy/.env.example" "ARCJET_TREEWY=1 missing from .env.example"
check_grep "^ARCJET_HCW_LAZY=1$" "deploy/.env.example" "ARCJET_HCW_LAZY=1 missing from .env.example"
check_grep "^ARCJET_NGRAM_CASCADE=1$" "deploy/.env.example" "ARCJET_NGRAM_CASCADE=1 missing from .env.example"
check_grep "^ARCJET_HETERO_MOE=0$" "deploy/.env.example" "ARCJET_HETERO_MOE=0 missing from .env.example"
check_grep "^ARCJET_EAGLE3_MODEL=$" "deploy/.env.example" "ARCJET_EAGLE3_MODEL= missing from .env.example"
check_fgrep 'seccomp:./seccomp-iouring.json' "deploy/docker-compose.yml" "io_uring seccomp profile wiring missing"
check_not_grep "/rootfs|/ugreen|:/etc" "deploy/docker-compose.yml" "Host OS mounts forbidden"

echo "[validate_deploy_files] Testing ARCJET_QUANT preset resolution in deploy/entrypoint.sh..."
assert_quant_resolves() {
  local quant="$1"
  local expected_model="$2"
  local expected_engram="${3:-}"
  local out
  out="$(env -u ARCJET_MODEL -u ARCJET_ENGRAM ARCJET_DRY_RUN=1 ARCJET_QUANT="${quant}" bash "${ROOT_DIR}/deploy/entrypoint.sh")"
  grep -Fqx "${expected_model}" <<< "${out}" || fail "ARCJET_QUANT=${quant} did not resolve model ${expected_model}"
  if [[ -n "${expected_engram}" ]]; then
    grep -Fqx "${expected_engram}" <<< "${out}" || fail "ARCJET_QUANT=${quant} did not resolve engram ${expected_engram}"
  fi
}

assert_quant_resolves "q6-k" \
  "/models/arcjet-ud-q6-k/qwen4-35b-a3b-ud-q6-k.arcjet" \
  "/models/arcjet-ud-q6-k/qwen4-35b-a3b-ud-q6-k.arcjet-engram"
assert_quant_resolves "Q5_K_M" \
  "/models/arcjet-ud-q5-k-m/qwen4-35b-a3b-ud-q5-k-m.arcjet" \
  "/models/arcjet-ud-q5-k-m/qwen4-35b-a3b-ud-q5-k-m.arcjet-engram"
assert_quant_resolves "W4_XE" \
  "/models/arcjet-w4-xe/qwen4-35b-a3b-w4-xe.arcjet"
assert_quant_resolves "Q8_0" \
  "/models/arcjet-q8-0/qwen4-35b-a3b-q8-0.arcjet" \
  "/models/arcjet-q8-0/qwen4-35b-a3b-q8-0.arcjet-engram"
assert_quant_resolves "v18-fp8-mixed-w8-w4" \
  "/models/v18-qwen4-fp8-mixed-w8-w4/qwen4-35b-a3b-v18-fp8-mixed-w8-w4.arcjet" \
  "/models/arcjet-ud-iq4-xs/qwen4-35b-a3b-ud-iq4-xs.arcjet-engram"
assert_quant_resolves "v18-fp8-mixed-w8-w4-asym-down" \
  "/models/v18-qwen4-fp8-mixed-w8-w4-asym-down/qwen4-35b-a3b-v18-fp8-mixed-w8-w4-asym-down.arcjet" \
  "/models/arcjet-ud-iq4-xs/qwen4-35b-a3b-ud-iq4-xs.arcjet-engram"

echo "[validate_deploy_files] Testing quality-safe env defaults & overrides in deploy/entrypoint.sh..."
v18_def_env="$(env -u ARCJET_MTP_K -u ARCJET_KV_QUANT -u ARCJET_KV_SMOOTH_FOLD -u ARCJET_KV_SLOTS -u ARCJET_KV_POOL_ROWS \
  -u ARCJET_MTP_XMX_VERIFY -u ARCJET_LM_HEAD_2LVL -u ARCJET_TREEWY -u ARCJET_HCW_LAZY \
  -u ARCJET_NGRAM_CASCADE -u ARCJET_HETERO_MOE -u ARCJET_EAGLE3_MODEL \
  ARCJET_DRY_RUN=1 ARCJET_DRY_RUN_ENV=1 ARCJET_MOCK=1 bash "${ROOT_DIR}/deploy/entrypoint.sh")"
grep -Fqx "ENV ARCJET_KV_QUANT=q8g32" <<< "${v18_def_env}" || fail "entrypoint default ARCJET_KV_QUANT must be q8g32"
grep -Fqx "ENV ARCJET_KV_SMOOTH_FOLD=1" <<< "${v18_def_env}" || fail "entrypoint default ARCJET_KV_SMOOTH_FOLD must be 1"
grep -Fqx "ENV ARCJET_KV_SLOTS=" <<< "${v18_def_env}" || fail "entrypoint default ARCJET_KV_SLOTS must be empty"
grep -Fqx "ENV ARCJET_KV_POOL_ROWS=819200" <<< "${v18_def_env}" || fail "entrypoint default ARCJET_KV_POOL_ROWS must be 819200"
grep -Fqx "ENV ARCJET_MTP_XMX_VERIFY=0" <<< "${v18_def_env}" || fail "entrypoint default ARCJET_MTP_XMX_VERIFY must be 0"
grep -Fqx "ENV ARCJET_LM_HEAD_2LVL=auto" <<< "${v18_def_env}" || fail "entrypoint default ARCJET_LM_HEAD_2LVL must be auto"
grep -Fqx "ENV ARCJET_TREEWY=1" <<< "${v18_def_env}" || fail "entrypoint default ARCJET_TREEWY must be 1"
grep -Fqx "ENV ARCJET_HCW_LAZY=1" <<< "${v18_def_env}" || fail "entrypoint default ARCJET_HCW_LAZY must be 1"
grep -Fqx "ENV ARCJET_NGRAM_CASCADE=1" <<< "${v18_def_env}" || fail "entrypoint default ARCJET_NGRAM_CASCADE must be 1"
grep -Fqx "ENV ARCJET_HETERO_MOE=0" <<< "${v18_def_env}" || fail "entrypoint default ARCJET_HETERO_MOE must be 0"
grep -Fqx "ENV ARCJET_EAGLE3_MODEL=" <<< "${v18_def_env}" || fail "entrypoint default ARCJET_EAGLE3_MODEL must be empty"
grep -Fqx -- "--mtp-k" <<< "${v18_def_env}" || fail "entrypoint unset ARCJET_MTP_K must default to --mtp-k 3"
grep -Fqx -- "3" <<< "${v18_def_env}" || fail "entrypoint unset ARCJET_MTP_K must emit 3"

v18_ovr_env="$(ARCJET_DRY_RUN=1 ARCJET_DRY_RUN_ENV=1 ARCJET_MOCK=1 \
  ARCJET_KV_QUANT=fp16 ARCJET_KV_SMOOTH_FOLD=0 ARCJET_KV_SLOTS=4 ARCJET_KV_POOL_ROWS=65536 \
  ARCJET_LM_HEAD_2LVL=cpu ARCJET_TREEWY=0 ARCJET_HCW_LAZY=0 ARCJET_NGRAM_CASCADE=0 \
  ARCJET_HETERO_MOE=1 ARCJET_EAGLE3_MODEL=/models/test.e3 \
  bash "${ROOT_DIR}/deploy/entrypoint.sh")"
grep -Fqx "ENV ARCJET_KV_QUANT=fp16" <<< "${v18_ovr_env}" || fail "entrypoint did not preserve ARCJET_KV_QUANT=fp16"
grep -Fqx "ENV ARCJET_KV_SMOOTH_FOLD=0" <<< "${v18_ovr_env}" || fail "entrypoint did not preserve ARCJET_KV_SMOOTH_FOLD=0"
grep -Fqx "ENV ARCJET_KV_SLOTS=4" <<< "${v18_ovr_env}" || fail "entrypoint did not preserve ARCJET_KV_SLOTS=4"
grep -Fqx "ENV ARCJET_KV_POOL_ROWS=65536" <<< "${v18_ovr_env}" || fail "entrypoint did not preserve ARCJET_KV_POOL_ROWS=65536"
grep -Fqx "ENV ARCJET_LM_HEAD_2LVL=cpu" <<< "${v18_ovr_env}" || fail "entrypoint did not preserve ARCJET_LM_HEAD_2LVL=cpu"
grep -Fqx "ENV ARCJET_TREEWY=0" <<< "${v18_ovr_env}" || fail "entrypoint did not preserve ARCJET_TREEWY=0"
grep -Fqx "ENV ARCJET_HCW_LAZY=0" <<< "${v18_ovr_env}" || fail "entrypoint did not preserve ARCJET_HCW_LAZY=0"
grep -Fqx "ENV ARCJET_NGRAM_CASCADE=0" <<< "${v18_ovr_env}" || fail "entrypoint did not preserve ARCJET_NGRAM_CASCADE=0"
grep -Fqx "ENV ARCJET_HETERO_MOE=1" <<< "${v18_ovr_env}" || fail "entrypoint did not preserve ARCJET_HETERO_MOE=1"
grep -Fqx "ENV ARCJET_EAGLE3_MODEL=/models/test.e3" <<< "${v18_ovr_env}" || fail "entrypoint did not preserve ARCJET_EAGLE3_MODEL"

v18_huge_ctx_env="$(env -u ARCJET_KV_POOL_ROWS ARCJET_CTX_LEN=1000001 ARCJET_DRY_RUN=1 ARCJET_DRY_RUN_ENV=1 ARCJET_MOCK=1 \
  bash "${ROOT_DIR}/deploy/entrypoint.sh")"
grep -Fqx "ENV ARCJET_KV_POOL_ROWS=1000064" <<< "${v18_huge_ctx_env}" || fail "entrypoint did not 64-align ARCJET_KV_POOL_ROWS when ARCJET_CTX_LEN > 819200"

echo "[validate_deploy_files] Testing ARCJET_WARMUP_TOKENS wiring in deploy/entrypoint.sh..."
warmup_off_out="$(ARCJET_DRY_RUN=1 ARCJET_MOCK=1 ARCJET_WARMUP_TOKENS=0 bash "${ROOT_DIR}/deploy/entrypoint.sh")"
grep -Fqx -- "--no-warmup" <<< "${warmup_off_out}" || fail "ARCJET_WARMUP_TOKENS=0 did not emit --no-warmup"
warmup_custom_out="$(ARCJET_DRY_RUN=1 ARCJET_MOCK=1 ARCJET_WARMUP_TOKENS=256 bash "${ROOT_DIR}/deploy/entrypoint.sh")"
grep -Fqx -- "--warmup-tokens" <<< "${warmup_custom_out}" || fail "ARCJET_WARMUP_TOKENS=256 did not emit --warmup-tokens"
grep -Fqx -- "256" <<< "${warmup_custom_out}" || fail "ARCJET_WARMUP_TOKENS=256 did not emit 256"

echo "[validate_deploy_files] Testing ARCJET_MTP_K wiring in deploy/entrypoint.sh..."
mtp_num_out="$(ARCJET_DRY_RUN=1 ARCJET_MOCK=1 ARCJET_MTP_K=3 bash "${ROOT_DIR}/deploy/entrypoint.sh")"
grep -Fqx -- "--mtp-k" <<< "${mtp_num_out}" || fail "ARCJET_MTP_K=3 did not emit --mtp-k"
grep -Fqx -- "3" <<< "${mtp_num_out}" || fail "ARCJET_MTP_K=3 did not emit 3"
mtp_auto_out="$(ARCJET_DRY_RUN=1 ARCJET_MOCK=1 ARCJET_MTP_K=auto bash "${ROOT_DIR}/deploy/entrypoint.sh")"
grep -Fqx -- "--mtp-k" <<< "${mtp_auto_out}" || fail "ARCJET_MTP_K=auto did not emit --mtp-k"
grep -Fqx -- "auto" <<< "${mtp_auto_out}" || fail "ARCJET_MTP_K=auto did not emit auto"
mtp_off_out="$(ARCJET_DRY_RUN=1 ARCJET_MOCK=1 ARCJET_MTP_K=0 bash "${ROOT_DIR}/deploy/entrypoint.sh")"
grep -Fqx -- "--no-mtp" <<< "${mtp_off_out}" || fail "ARCJET_MTP_K=0 did not emit --no-mtp"
if grep -Fqx -- "--mtp-k" <<< "${mtp_off_out}"; then fail "ARCJET_MTP_K=0 must not emit --mtp-k"; fi

echo "[validate_deploy_files] Testing ARCJET_MODEL_ALIASES passes through deploy/entrypoint.sh untouched..."
alias_out="$(ARCJET_DRY_RUN=1 ARCJET_MOCK=1 ARCJET_MODEL_ALIASES='alt=/models/x.arcjet;other=/models/y.arcjet' bash "${ROOT_DIR}/deploy/entrypoint.sh")"
grep -Fqx -- "--model-name" <<< "${alias_out}" || fail "entrypoint broke with ARCJET_MODEL_ALIASES set"
if grep -Fq -- "alt=" <<< "${alias_out}"; then fail "entrypoint must not turn ARCJET_MODEL_ALIASES into arguments (server reads the env itself)"; fi

if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
  echo "[validate_deploy_files] Running docker compose config..."
  docker compose -f "${ROOT_DIR}/deploy/docker-compose.yml" --env-file "${ROOT_DIR}/deploy/.env.example" config -q
  rendered="$(env ARCJET_GLOBAL_SUFFIX_RING=0 ARCJET_SCHED_PREFILL_SHARE_PCT=30 ARCJET_MOE_W4_DPAS=1 \
    ARCJET_VIDEO_ENABLED=1 ARCJET_VIDEO_MAX_FRAMES=64 ARCJET_PREFILL_MOE_OPT=0 ARCJET_DENSE_W8_DPAS=1 ARCJET_FAST_BATCH_SPEC=1 ARCJET_PREFILL_HC_XMX=0 ARCJET_ENGRAM_WARM_NEXT=0 ARCJET_DECODE_W6_FAST=0 \
    docker compose -f "${ROOT_DIR}/deploy/docker-compose.yml" --env-file "${ROOT_DIR}/deploy/.env.example" config)"
  for want in \
    'ARCJET_GLOBAL_SUFFIX_RING: "0"' \
    'ARCJET_SCHED_PREFILL_SHARE_PCT: "30"' \
    'ARCJET_MOE_W4_DPAS: "1"' \
    'ARCJET_VIDEO_ENABLED: "1"' \
    'ARCJET_VIDEO_MAX_FRAMES: "64"' \
    'ARCJET_PREFILL_MOE_OPT: "0"' \
    'ARCJET_DENSE_W8_DPAS: "1"' \
    'ARCJET_FAST_BATCH_SPEC: "1"' \
    'ARCJET_PREFILL_HC_XMX: "0"' \
    'ARCJET_ENGRAM_WARM_NEXT: "0"' \
    'ARCJET_DECODE_W6_FAST: "0"'; do
    grep -Fq "${want}" <<< "${rendered}" || fail "compose does not pass ${want}"
  done
fi

echo "[validate_deploy_files] Checking bash syntax on deploy scripts..."
bash -n "${ROOT_DIR}/deploy/entrypoint.sh" || fail "bash -n failed on deploy/entrypoint.sh"

echo "[validate_deploy_files] Checking integration configs & docs..."
check_grep "8089/v1" "deploy/open-webui-config.md" "Open WebUI /v1 endpoint missing"
check_grep "Qwen4-35B-A3B" "deploy/open-webui-config.md" "Qwen4-35B-A3B model ID missing"
check_grep "8089" "deploy/ollama-shim-config.yaml" "ollama-shim port 8089 missing"
check_grep "/models" "docs/deployment.md" "Models mount path missing in deployment guide"

echo "PASS: All deploy static validations passed."
