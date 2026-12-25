# Branch-only. The shipped release profile, symbols kept (no codegen change).
set -euo pipefail
B=$PWD/bench/state; ROOT=$PWD
grep -m1 "model name" /proc/cpuinfo; lscpu | grep -iE "cache|^CPU\(s\)|Thread"; cat /sys/kernel/mm/transparent_hugepage/enabled
git worktree add -q --detach ../before $BASE; git worktree add -q --detach ../after $HEAD_SHA
for side in before after; do
  mkdir -p ../$side/crates/bfi-models/examples; cp $B/state_place.rs ../$side/crates/bfi-models/examples/
  (cd ../$side && cargo build --release -p bfi-models --example state_place --config profile.release.strip=false 2>&1 | tail -3)
  cp ../$side/target/release/examples/state_place bin-$side
done
cp bin-before bin-again   # the same binary: what two equal programs differ by
cat /proc/loadavg
for round in $(seq 0 ${ROUNDS:-13}); do
  case $((round % 6)) in
    0) order="before after again";; 1) order="again after before";; 2) order="after again before";;
    3) order="before again after";; 4) order="again before after";; 5) order="after before again";;
  esac
  for side in $order; do ./bin-$side $ROOT/models/Qwen3-0.6B-Q4_K_M.gguf 30 64,256,512 $round | sed "s/^SC /RESULT|$side|$round|/"; done
done
cat /proc/loadavg
