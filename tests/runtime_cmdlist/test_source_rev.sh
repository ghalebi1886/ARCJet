#!/usr/bin/env bash
# The SSD-cache numerics_rev includes ARCJET_SOURCE_REV: any engine source change (e.g. a host-side
# numeric change like ticket 08) must change it; an unchanged tree must keep it (and the file).
set -euo pipefail
SCRIPT="$1"
T="$(mktemp -d)"
trap 'rm -rf "${T:?}"' EXIT
mkdir -p "$T/src/a" "$T/include/arcjet"
echo "int f() { return 1; }" > "$T/src/a/x.cpp"
echo "#pragma once" > "$T/include/arcjet/y.h"
cmake -DSRC_ROOT="$T" -DOUT="$T/out/rev.h" -P "$SCRIPT"
r1="$(cat "$T/out/rev.h")"
grep -q 'ARCJET_SOURCE_REV "[0-9a-f]\{16\}"' "$T/out/rev.h" || { echo "FAIL: bad header"; exit 1; }
m1="$(stat -c %Y "$T/out/rev.h" 2>/dev/null || stat -f %m "$T/out/rev.h")"
sleep 1
cmake -DSRC_ROOT="$T" -DOUT="$T/out/rev.h" -P "$SCRIPT"
m2="$(stat -c %Y "$T/out/rev.h" 2>/dev/null || stat -f %m "$T/out/rev.h")"
[[ "$(cat "$T/out/rev.h")" == "$r1" && "$m1" == "$m2" ]] || { echo "FAIL: unchanged tree rewrote rev"; exit 1; }
echo "int f() { return 2; }" > "$T/src/a/x.cpp"
cmake -DSRC_ROOT="$T" -DOUT="$T/out/rev.h" -P "$SCRIPT"
[[ "$(cat "$T/out/rev.h")" != "$r1" ]] || { echo "FAIL: source change kept rev"; exit 1; }
echo "PASS: source rev tracks source content"
