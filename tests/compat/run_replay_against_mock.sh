#!/usr/bin/env bash
# ctest wrapper: start `arcjet-server --mock --mock-script ...` on an OS-chosen loopback port and run
# the Claude-Code replay checker against it (the same checker the NAS run points at the real engine).
#   usage: run_replay_against_mock.sh <arcjet-server> <claude_code_replay.py> <script.txt> [scripted|real]
# `real` runs the checker in the mode used against the real engine (soft/budgeted branches), still on the mock.
# Exit 77 (ctest SKIP) when python3 is not installed.
set -uo pipefail

SERVER="$1"
REPLAY="$2"
SCRIPT="$3"
ENGINE="${4:-scripted}"

if ! command -v python3 >/dev/null 2>&1; then
  echo "SKIP: python3 not found"
  exit 77
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/arcjet-t24-replay.XXXXXX")"
LOG="${WORK}/server.log"
SRV_PID=""
cleanup() {
  if [[ -n "${SRV_PID}" ]]; then
    kill "${SRV_PID}" 2>/dev/null || true
    wait "${SRV_PID}" 2>/dev/null || true
  fi
  rm -rf "${WORK}"
}
trap cleanup EXIT INT TERM HUP

# REPLAY_SERVER_ARGS (optional, e.g. "--mock-prefill-ms 1000 --keepalive-ms 200") makes every prefill slow, so every
# streaming request goes through the prefill keepalive (head + pings before message_start) like a cold prompt on the NAS.
# shellcheck disable=SC2086
"${SERVER}" --mock --mock-script "${SCRIPT}" --host 127.0.0.1 --port 0 --ctx 4096 ${REPLAY_SERVER_ARGS:-} >"${LOG}" 2>&1 &
SRV_PID=$!

PORT=""
for _ in $(seq 1 200); do
  if ! kill -0 "${SRV_PID}" 2>/dev/null; then
    echo "FAIL: arcjet-server exited early"; cat "${LOG}"; exit 1
  fi
  if grep -q "arcjet-server ready" "${LOG}" 2>/dev/null; then
    PORT="$(sed -n 's|.*listening on http://[^:]*:\([0-9][0-9]*\).*|\1|p' "${LOG}" | head -n1)"
    [[ -n "${PORT}" ]] && break
  fi
  sleep 0.1
done
if [[ -z "${PORT}" ]]; then
  echo "FAIL: arcjet-server did not report a port within 20 s"; cat "${LOG}"; exit 1
fi

EXTRA_REPLAY_ARGS=()
[[ "${REPLAY_SERVER_ARGS:-}" == *--mock-prefill-ms* ]] && EXTRA_REPLAY_ARGS+=(--expect-prefill-keepalive)
python3 -I "${REPLAY}" --base "http://127.0.0.1:${PORT}" --engine "${ENGINE}" --turns 12 ${EXTRA_REPLAY_ARGS[@]+"${EXTRA_REPLAY_ARGS[@]}"}
RC=$?
if (( RC != 0 )); then
  echo "--- server log (tail) ---"
  tail -40 "${LOG}"
fi
exit "${RC}"
