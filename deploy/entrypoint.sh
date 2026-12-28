#!/usr/bin/env bash
set -euo pipefail

HOST="${ARCJET_HOST:-0.0.0.0}"
PORT="${ARCJET_PORT:-8089}"
MODEL_NAME="${ARCJET_MODEL_NAME:-Qwen4-35B-A3B}"
CTX_LEN="${ARCJET_CTX_LEN:-32768}"
ENGRAM_MODE="${ARCJET_ENGRAM_MODE:-direct}"
MTP_K="${ARCJET_MTP_K:-3}"
SPLIT_THINKING="${ARCJET_SPLIT_THINKING:-1}"
WARMUP_TOKENS="${ARCJET_WARMUP_TOKENS:-}"
MOCK_MODE="${ARCJET_MOCK:-0}"
QUANT="${ARCJET_QUANT:-}"
KV_CACHE_DIR="${ARCJET_KV_CACHE_DIR:-}"
KV_CACHE_CAP_GB="${ARCJET_KV_CACHE_CAP_GB:-50}"

MODEL_PATH="${ARCJET_MODEL:-}"
ENGRAM_PATH="${ARCJET_ENGRAM:-}"
TOKENIZER_PATH="${ARCJET_TOKENIZER:-}"

# Optional preset mapping for instant quant switching via ARCJET_QUANT
if [[ -z "${MODEL_PATH}" && -n "${QUANT}" ]]; then
  QUANT_NORM="$(printf '%s' "${QUANT}" | tr '[:upper:]_' '[:lower:]-')"
  case "${QUANT_NORM}" in
    ud-iq4-xs|iq4-xs|q4)
      MODEL_PATH="/models/arcjet-ud-iq4-xs/qwen4-35b-a3b-ud-iq4-xs.arcjet"
      ENGRAM_PATH="${ENGRAM_PATH:-/models/arcjet-ud-iq4-xs/qwen4-35b-a3b-ud-iq4-xs.arcjet-engram}"
      ;;
    w4-xe|w4)
      MODEL_PATH="/models/arcjet-w4-xe/qwen4-35b-a3b-w4-xe.arcjet"
      ;;
    w4-xe-dec7mtp)
      MODEL_PATH="/models/arcjet-w4-xe-dec7mtp/qwen4-35b-a3b-w4-xe-dec7mtp.arcjet"
      ;;
    w4-xe-g128)
      MODEL_PATH="/models/arcjet-w4-xe-g128/qwen4-35b-a3b-w4-xe-g128.arcjet"
      ;;
    q5-k-m|ud-q5-k-m|q5)
      MODEL_PATH="/models/arcjet-ud-q5-k-m/qwen4-35b-a3b-ud-q5-k-m.arcjet"
      ENGRAM_PATH="${ENGRAM_PATH:-/models/arcjet-ud-q5-k-m/qwen4-35b-a3b-ud-q5-k-m.arcjet-engram}"
      ;;
    ud-q6-k|q6-k|q6)
      MODEL_PATH="/models/arcjet-ud-q6-k/qwen4-35b-a3b-ud-q6-k.arcjet"
      ENGRAM_PATH="${ENGRAM_PATH:-/models/arcjet-ud-q6-k/qwen4-35b-a3b-ud-q6-k.arcjet-engram}"
      ;;
    q8-0|q8)
      MODEL_PATH="/models/arcjet-q8-0/qwen4-35b-a3b-q8-0.arcjet"
      ENGRAM_PATH="${ENGRAM_PATH:-/models/arcjet-q8-0/qwen4-35b-a3b-q8-0.arcjet-engram}"
      ;;
    v18-fp8-mixed-w8-w4|v18-mixed)
      MODEL_PATH="/models/v18-qwen4-fp8-mixed-w8-w4/qwen4-35b-a3b-v18-fp8-mixed-w8-w4.arcjet"
      ENGRAM_PATH="${ENGRAM_PATH:-/models/arcjet-ud-iq4-xs/qwen4-35b-a3b-ud-iq4-xs.arcjet-engram}"
      ;;
    v18-fp8-mixed-w8-w4-asym-down|v18-asym-down)
      MODEL_PATH="/models/v18-qwen4-fp8-mixed-w8-w4-asym-down/qwen4-35b-a3b-v18-fp8-mixed-w8-w4-asym-down.arcjet"
      ENGRAM_PATH="${ENGRAM_PATH:-/models/arcjet-ud-iq4-xs/qwen4-35b-a3b-ud-iq4-xs.arcjet-engram}"
      ;;
    v18-ud-iq4-xs)
      MODEL_PATH="/models/v18-qwen4-ud-iq4-xs/qwen4-35b-a3b-v18-ud-iq4-xs.arcjet"
      ENGRAM_PATH="${ENGRAM_PATH:-/models/arcjet-ud-iq4-xs/qwen4-35b-a3b-ud-iq4-xs.arcjet-engram}"
      ;;
    v18-fp8-w4-xe)
      MODEL_PATH="/models/v18-qwen4-fp8-w4-xe/qwen4-35b-a3b-v18-fp8-w4-xe.arcjet"
      ENGRAM_PATH="${ENGRAM_PATH:-/models/v18-qwen4-fp8-w4-xe/qwen4-35b-a3b-v18-fp8-w4-xe.arcjet-engram}"
      ;;
    *)
      echo "ERROR: Unknown ARCJET_QUANT preset '${QUANT}'. Expected one of: ud-iq4-xs, w4-xe, w4-xe-dec7mtp, w4-xe-g128, q5-k-m, ud-q6-k, q8-0, v18-fp8-mixed-w8-w4, v18-fp8-mixed-w8-w4-asym-down, v18-ud-iq4-xs, v18-fp8-w4-xe." >&2
      exit 2
      ;;
  esac
fi

ARGS=(
  --host "${HOST}"
  --port "${PORT}"
  --model-name "${MODEL_NAME}"
  --ctx "${CTX_LEN}"
)

if [[ "${MOCK_MODE}" == "1" ]]; then
  ARGS+=(--mock)
else
  if [[ -z "${MODEL_PATH}" ]]; then
    echo "ERROR: ARCJET_MODEL (or ARCJET_QUANT) must be set when ARCJET_MOCK != 1." >&2
    exit 2
  fi
  ARGS+=(--model "${MODEL_PATH}")
  if [[ -n "${ENGRAM_PATH}" ]]; then
    ARGS+=(--engram "${ENGRAM_PATH}")
  fi
  if [[ -n "${TOKENIZER_PATH}" ]]; then
    ARGS+=(--tokenizer "${TOKENIZER_PATH}")
  fi
fi

if [[ "${ENGRAM_MODE}" == "pin" ]]; then
  ARGS+=(--pin-engram)
fi

if [[ "${MTP_K}" == "0" || "${MTP_K}" == "off" || "${MTP_K}" == "false" ]]; then
  ARGS+=(--no-mtp)
elif [[ -n "${MTP_K}" ]]; then
  ARGS+=(--mtp-k "${MTP_K}")
fi

if [[ "${SPLIT_THINKING}" == "0" || "${SPLIT_THINKING}" == "false" ]]; then
  ARGS+=(--no-split-thinking)
else
  ARGS+=(--split-thinking)
fi

if [[ -n "${WARMUP_TOKENS}" ]]; then
  if [[ "${WARMUP_TOKENS}" == "0" || "${WARMUP_TOKENS}" == "off" || "${WARMUP_TOKENS}" == "false" ]]; then
    ARGS+=(--no-warmup)
  else
    ARGS+=(--warmup-tokens "${WARMUP_TOKENS}")
  fi
fi

# Ticket 16: persistent SSD prefix cache (empty/off disables it).
if [[ -n "${KV_CACHE_DIR}" && "${KV_CACHE_DIR}" != "off" && "${MOCK_MODE}" != "1" ]]; then
  ARGS+=(--kv-cache-dir "${KV_CACHE_DIR}" --kv-cache-cap-gb "${KV_CACHE_CAP_GB}")
fi

if [[ $# -gt 0 ]]; then
  ARGS+=("$@")
fi

# Production KV pool & v1.8 (ADR-0007) quality-safe runtime defaults (overridable via compose/.env or docker -e).
DEFAULT_KV_POOL_ROWS=819200
if [[ "${CTX_LEN}" =~ ^[0-9]+$ ]] && (( CTX_LEN > DEFAULT_KV_POOL_ROWS )); then
  DEFAULT_KV_POOL_ROWS=$(( ((CTX_LEN + 63) / 64) * 64 ))
fi
export ARCJET_KV_QUANT="${ARCJET_KV_QUANT:-q8g32}"
export ARCJET_KV_SMOOTH_FOLD="${ARCJET_KV_SMOOTH_FOLD:-1}"
export ARCJET_KV_POOL_ROWS="${ARCJET_KV_POOL_ROWS:-${DEFAULT_KV_POOL_ROWS}}"
if [[ -n "${ARCJET_KV_SLOTS:-}" ]]; then
  export ARCJET_KV_SLOTS
else
  unset ARCJET_KV_SLOTS 2>/dev/null || true
fi
export ARCJET_MTP_XMX_VERIFY="${ARCJET_MTP_XMX_VERIFY:-0}"
export ARCJET_LM_HEAD_2LVL="${ARCJET_LM_HEAD_2LVL:-auto}"
export ARCJET_TREEWY="${ARCJET_TREEWY:-1}"
export ARCJET_HCW_LAZY="${ARCJET_HCW_LAZY:-1}"
export ARCJET_NGRAM_CASCADE="${ARCJET_NGRAM_CASCADE:-1}"
export ARCJET_HETERO_MOE="${ARCJET_HETERO_MOE:-0}"
if [[ -n "${ARCJET_EAGLE3_MODEL:-}" ]]; then
  export ARCJET_EAGLE3_MODEL
else
  unset ARCJET_EAGLE3_MODEL 2>/dev/null || true
fi
export ARCJET_DRAFT_PROVIDER="${ARCJET_DRAFT_PROVIDER:-mtp}"
if [[ -n "${ARCJET_DFLASH2_WEIGHTS:-}" ]]; then
  export ARCJET_DFLASH2_WEIGHTS
else
  unset ARCJET_DFLASH2_WEIGHTS 2>/dev/null || true
fi
if [[ -n "${ARCJET_DFLASH2_K:-}" ]]; then
  export ARCJET_DFLASH2_K
else
  unset ARCJET_DFLASH2_K 2>/dev/null || true
fi

if [[ "${ARCJET_DRY_RUN:-0}" == "1" ]]; then
  if [[ "${ARCJET_DRY_RUN_ENV:-0}" == "1" ]]; then
    printf 'ENV ARCJET_KV_QUANT=%s\n' "${ARCJET_KV_QUANT}"
    printf 'ENV ARCJET_KV_SMOOTH_FOLD=%s\n' "${ARCJET_KV_SMOOTH_FOLD}"
    printf 'ENV ARCJET_KV_SLOTS=%s\n' "${ARCJET_KV_SLOTS:-}"
    printf 'ENV ARCJET_KV_POOL_ROWS=%s\n' "${ARCJET_KV_POOL_ROWS}"
    printf 'ENV ARCJET_MTP_XMX_VERIFY=%s\n' "${ARCJET_MTP_XMX_VERIFY}"
    printf 'ENV ARCJET_LM_HEAD_2LVL=%s\n' "${ARCJET_LM_HEAD_2LVL}"
    printf 'ENV ARCJET_TREEWY=%s\n' "${ARCJET_TREEWY}"
    printf 'ENV ARCJET_HCW_LAZY=%s\n' "${ARCJET_HCW_LAZY}"
    printf 'ENV ARCJET_NGRAM_CASCADE=%s\n' "${ARCJET_NGRAM_CASCADE}"
    printf 'ENV ARCJET_HETERO_MOE=%s\n' "${ARCJET_HETERO_MOE}"
    printf 'ENV ARCJET_EAGLE3_MODEL=%s\n' "${ARCJET_EAGLE3_MODEL:-}"
    printf 'ENV ARCJET_DRAFT_PROVIDER=%s\n' "${ARCJET_DRAFT_PROVIDER}"
    printf 'ENV ARCJET_DFLASH2_WEIGHTS=%s\n' "${ARCJET_DFLASH2_WEIGHTS:-}"
    printf 'ENV ARCJET_DFLASH2_K=%s\n' "${ARCJET_DFLASH2_K:-}"
  fi
  printf '%s\n' "${ARGS[@]}"
  exit 0
fi

exec /app/bin/arcjet-server "${ARGS[@]}"
