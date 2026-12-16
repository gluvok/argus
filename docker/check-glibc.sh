#!/usr/bin/env bash
# Glibc floor check: the binary must run on Raspberry Pi OS Trixie (glibc 2.41).
# Prints the highest GLIBC_x.y symbol version BIN needs; exits 1 if > 2.41.
# Usage: docker/check-glibc.sh BIN   (inside the build image: docker/run.sh ...)
set -euo pipefail

readonly FLOOR="2.41"

if [[ $# -ne 1 ]]; then
  echo "usage: docker/check-glibc.sh BIN" >&2
  exit 2
fi
BIN="$1"
if [[ ! -f "$BIN" ]]; then
  echo "check-glibc: no such file: $BIN" >&2
  exit 2
fi

symbols="$(objdump -T "$BIN")"
max="$(grep -oE 'GLIBC_[0-9]+(\.[0-9]+)+' <<<"$symbols" | sed 's/^GLIBC_//' | sort -uV | tail -n 1 || true)"
if [[ -z "$max" ]]; then
  echo "check-glibc: no GLIBC symbol versions found in $BIN" >&2
  exit 1
fi

echo "max GLIBC required by $BIN: GLIBC_${max} (floor GLIBC_${FLOOR})"
if [[ "$(printf '%s\n%s\n' "$max" "$FLOOR" | sort -V | tail -n 1)" != "$FLOOR" ]]; then
  echo "check-glibc: FAIL, GLIBC_${max} > GLIBC_${FLOOR}" >&2
  exit 1
fi
echo "check-glibc: OK"
