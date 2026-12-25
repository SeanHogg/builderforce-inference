# Branch-only: the state cost before (f2b5f16) and after (this tree), alternating five times.
set -e
B=bench/state
git worktree add -q ../before f2b5f16
for side in before after; do
  if [ $side = before ]; then root=../before; drop=AFTER; else root=.; drop=BEFORE; fi
  cp $B/count.rs $root/crates/bfi-models/src/count.rs
  cp $B/count.rs $root/crates/bfi-prefix/src/count.rs
  grep -v "// $drop" $B/models_cost.rs > $root/crates/bfi-models/src/state_cost.rs
  cp $B/prefix_cost.rs $root/crates/bfi-prefix/src/state_cost.rs
  printf '\n#[path = "state_cost.rs"]\nmod state_cost;\n' >> $root/crates/bfi-models/src/lib_tests.rs
  printf '\n#[cfg(test)]\nmod state_cost;\n' >> $root/crates/bfi-prefix/src/lib.rs
  # `#[path]` inside an inline file module resolves beside the file.
  (cd $root && cargo test --release --no-run -p bfi-models -p bfi-prefix --lib --config profile.release.lto=false --config profile.release.strip=false)
done
cat /proc/loadavg; grep -m1 "model name" /proc/cpuinfo
for round in 1 2 3 4 5; do
  for side in before after; do
    [ $side = before ] && root=../before || root=.
    (cd $root && cargo test --release -p bfi-models -p bfi-prefix --lib --config profile.release.lto=false --config profile.release.strip=false -- --nocapture --test-threads=1 state_cost 2>/dev/null | grep -o "STATECOST.*" | sed "s/^STATECOST /RESULT|$side|$round|/")
  done
done
