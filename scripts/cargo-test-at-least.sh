#!/usr/bin/env bash
# cargo-test-at-least.sh <count> <cargo test arguments…>: `cargo test`, failing too when
# fewer tests passed than that. A filter that matches nothing passes by itself.
set -euo pipefail
least=$1
shift
out=$(mktemp)
cargo test "$@" | tee "$out"
passed=$(grep -oE '[0-9]+ passed' "$out" | awk '{ n += $1 } END { print n + 0 }' || true)
if [ "${passed:-0}" -lt "$least" ]; then
  echo "::error::only ${passed:-0} tests passed, expected at least $least: cargo test $*"
  exit 1
fi
