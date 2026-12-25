#!/usr/bin/env bash
# cargo-test-at-least.sh <count> <cargo test arguments…>: `cargo test`, failing too when
# fewer tests ran than that. A filter that matches nothing passes by itself. A test that
# skips itself passes too, so those are taken off: each prints SKIPPED and its name
# (`bfi_core::skip_test`), some more than once.
set -euo pipefail
least=$1
shift
out=$(mktemp)
# As `--nocapture`: the harness hides what a passing test prints.
export RUST_TEST_NOCAPTURE=1
cargo test "$@" | tee "$out"
passed=$(grep -oE '[0-9]+ passed' "$out" | awk '{ n += $1 } END { print n + 0 }' || true)
skipped=$({ grep -oE 'SKIPPED ([^ ]+|a test): ' "$out" || true; } | sort -u | wc -l | tr -d ' ')
ran=$((passed - skipped))
if [ "$skipped" -gt 0 ]; then
  echo "::warning::$skipped of the $passed passed tests skipped themselves: cargo test $*"
fi
if [ "$ran" -lt "$least" ]; then
  echo "::error::only $ran tests ran and passed, expected at least $least: cargo test $*"
  exit 1
fi
