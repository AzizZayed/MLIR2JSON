#!/bin/bash
# End-to-end test for mlir2json: for every example .mlir file, check that
#   1. mlir -> json -> mlir -> json is stable (round-trip idempotence), and
#   2. the json matches the committed golden next to the source (<name>.json).
#
# Locations (source paths / line numbers) are stripped before comparing, since
# they legitimately differ across round-trips.
#
# Usage:
#   tests/e2e.sh            run all checks
#   tests/e2e.sh --update   (re)generate the golden files instead of checking
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPT_DIR")"
BIN="$ROOT/build/mlir2json"
STRIP="$SCRIPT_DIR/strip_locations.py"

UPDATE=0
[ "${1:-}" = "--update" ] && UPDATE=1

if [ ! -x "$BIN" ]; then
    echo "error: $BIN not found; build first (cmake --build build)" >&2
    exit 1
fi
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

pass=0
fail=0
for mlir in "$ROOT"/examples/*/*.mlir; do
    base="$(basename "$mlir" .mlir)"
    cur="$TMP/$base.json"
    rt_mlir="$TMP/$base.rt.mlir"
    rt="$TMP/$base.rt.json"

    if ! "$BIN" to-json "$mlir" -o "$cur" 2>"$TMP/err"; then
        echo "FAIL $base: to-json"; sed 's/^/    /' "$TMP/err"; fail=$((fail + 1)); continue
    fi
    if ! "$BIN" from-json "$cur" -o "$rt_mlir" 2>"$TMP/err"; then
        echo "FAIL $base: from-json"; sed 's/^/    /' "$TMP/err"; fail=$((fail + 1)); continue
    fi
    if ! "$BIN" to-json "$rt_mlir" -o "$rt" 2>"$TMP/err"; then
        echo "FAIL $base: re-serialize"; sed 's/^/    /' "$TMP/err"; fail=$((fail + 1)); continue
    fi

    python3 "$STRIP" "$cur" >"$TMP/$base.cur.norm"
    python3 "$STRIP" "$rt" >"$TMP/$base.rt.norm"
    if ! diff -u "$TMP/$base.cur.norm" "$TMP/$base.rt.norm" >"$TMP/diff" 2>&1; then
        echo "FAIL $base: round-trip not idempotent"; sed 's/^/    /' "$TMP/diff" | head -20
        fail=$((fail + 1)); continue
    fi

    golden="${mlir%.mlir}.json"
    if [ "$UPDATE" -eq 1 ]; then
        cp "$TMP/$base.cur.norm" "$golden"
        echo "updated $base"
        pass=$((pass + 1))
        continue
    fi
    if [ ! -f "$golden" ]; then
        echo "FAIL $base: missing golden (run tests/e2e.sh --update)"; fail=$((fail + 1)); continue
    fi
    if ! diff -u "$golden" "$TMP/$base.cur.norm" >"$TMP/diff" 2>&1; then
        echo "FAIL $base: differs from golden"; sed 's/^/    /' "$TMP/diff" | head -20
        fail=$((fail + 1)); continue
    fi
    pass=$((pass + 1))
done

echo "----"
echo "passed: $pass  failed: $fail"
[ "$fail" -eq 0 ]
