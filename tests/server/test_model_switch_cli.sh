#!/usr/bin/env bash
# Ticket 31: the arcjet-server binary itself accepts --model-alias and ARCJET_MODEL_ALIASES, lists
# the aliases, swaps on request and rejects bad configuration. Mock engine, loopback only, no NAS.
# Usage: test_model_switch_cli.sh <path-to-arcjet-server>
set -u
BIN="${1:?usage: $0 <arcjet-server>}"
command -v curl >/dev/null 2>&1 || { echo "SKIP: curl not installed"; exit 0; }
TMP="$(mktemp -d)"
PID=""
cleanup() { [ -n "$PID" ] && kill "$PID" 2>/dev/null; wait 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT
fail() { echo "FAIL: $*"; [ -f "$TMP/out.log" ] && sed 's/^/  server| /' "$TMP/out.log" | tail -20; exit 1; }

start_server() {  # extra args...; env is inherited
  : >"$TMP/out.log"
  "$BIN" --mock --host 127.0.0.1 --port 0 --no-warmup "$@" >"$TMP/out.log" 2>&1 &
  PID=$!
  PORT=""
  for _ in $(seq 1 100); do
    PORT="$(sed -n 's#.*listening on http://127.0.0.1:\([0-9]*\).*#\1#p' "$TMP/out.log" | head -1)"
    [ -n "$PORT" ] && grep -q "arcjet-server ready" "$TMP/out.log" && return 0
    kill -0 "$PID" 2>/dev/null || fail "server exited early"
    sleep 0.1
  done
  fail "server did not become ready"
}
stop_server() { kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null; PID=""; }
get() { curl -fsS --max-time 10 "http://127.0.0.1:$PORT$1"; }
chat() { curl -fsS --max-time 20 -H 'Content-Type: application/json' \
  -d "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}" \
  "http://127.0.0.1:$PORT/v1/chat/completions"; }
expect() { case "$2" in *"$1"*) ;; *) fail "expected '$1' in: $2";; esac; }
reject() { case "$2" in *"$1"*) fail "did not expect '$1' in: $2";; esac; }

# 1. Aliases from the command line.
start_server --model /m/base.arcjet --model-name base --model-alias abl=/m/abl.arcjet
expect '"id":"base"' "$(get /v1/models)"
expect '"id":"abl"' "$(get /v1/models)"
H="$(get /health)"; expect '"switchable":true' "$H"; expect '"active":"base"' "$H"
R="$(chat abl)"; expect '"model":"abl"' "$R"
H="$(get /health)"; expect '"active":"abl"' "$H"; expect '"swap_count":1' "$H"
expect '[arcjet-swap] ok from=base to=abl' "$(cat "$TMP/out.log")"
stop_server

# 2. Aliases from the environment only (how the container is configured).
ARCJET_MODEL_ALIASES='abl=/m/abl.arcjet;other=/m/other.arcjet' \
  start_server --model /m/base.arcjet --model-name base
M="$(get /v1/models)"; expect '"id":"abl"' "$M"; expect '"id":"other"' "$M"
R="$(curl -fsS --max-time 10 -X POST -H 'Content-Type: application/json' -d '{"model":"other"}' \
  "http://127.0.0.1:$PORT/admin/model")"
expect '"ok":true' "$R"; expect '"model":"other"' "$R"
stop_server

# 3. Nothing configured: exactly one model, no switching.
start_server --model /m/base.arcjet --model-name base
H="$(get /health)"; expect '"switchable":false' "$H"
stop_server

# 4. Bad configuration is refused before anything is loaded.
OUT="$("$BIN" --mock --model /m/base.arcjet --model-alias 'noequalsign' 2>&1)"; RC=$?
[ "$RC" -eq 2 ] || fail "malformed alias: exit code $RC"; expect 'Invalid model alias' "$OUT"
OUT="$("$BIN" --mock --model /m/base.arcjet --model-name base --model-alias base=/m/x.arcjet 2>&1)"; RC=$?
[ "$RC" -eq 2 ] || fail "duplicate alias: exit code $RC"
OUT="$(ARCJET_MODEL_ALIASES='a=/m/a;a=/m/b' "$BIN" --mock --model /m/base.arcjet 2>&1)"; RC=$?
[ "$RC" -eq 2 ] || fail "duplicate env alias: exit code $RC"
OUT="$("$BIN" --model /m/base.arcjet --model-alias abl=relative/abl.arcjet 2>&1)"; RC=$?
[ "$RC" -eq 2 ] || fail "relative alias path: exit code $RC"; expect 'must be absolute' "$OUT"
OUT="$("$BIN" --model-alias abl=/m/abl.arcjet 2>&1)"; RC=$?
[ "$RC" -eq 2 ] || fail "aliases without --model: exit code $RC"; expect '--model is required' "$OUT"
echo "PASS"
