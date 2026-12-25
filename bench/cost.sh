set -e
# Branch-only: the same decode-shaped load on main's bfi-core and on this commit's, off and on.
t="cargo test --release -p bfi-core --features webgpu"
after() {
  COST_LABEL=after-off $t --test gate_cost -- --nocapture | grep COST
}
after
git rm -rq --cached crates/bfi-core/src && rm -rf crates/bfi-core/src && git checkout -q dbccb63 -- crates/bfi-core/src
COST_LABEL=before $t --test gate_cost -- --nocapture | grep COST
rm -rf crates/bfi-core/src && git checkout -q HEAD -- crates/bfi-core
after
