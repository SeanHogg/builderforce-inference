#!/usr/bin/env bash
# retry-emulator-abort.sh <command…>: runs a test command under Intel's emulator, and again (at
# most twice) when the emulator itself stopped. Its Pin layer aborts in some runs because a
# mapping of the tests landed where it has its own. Only a run with that exact message and
# without a failed test is run again: a test failure is final.
set -uo pipefail
abort='Non-fixed application mmap request overlapping with existing Pin mapping'
retries=2
out=$(mktemp)
for ((run = 0; ; run++)); do
  "$@" 2>&1 | tee "$out"
  status=${PIPESTATUS[0]}
  [ "$status" -eq 0 ] && exit 0
  grep -qF "$abort" "$out" || exit "$status"
  if grep -q 'FAILED' "$out" || [ "$run" -eq "$retries" ]; then exit "$status"; fi
  echo "::warning::the emulator aborted on a mapping of its own, no test failed; retry $((run + 1)) of $retries: $*"
done
