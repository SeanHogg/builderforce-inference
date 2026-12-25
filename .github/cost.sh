set -e
# Branch-only: the same decode-shaped load on main's bfi-core and on this commit's, off and on.
t="cargo test --release -p bfi-core --features webgpu"
after() {
  COST_LABEL=after-off $t --test gate_cost -- --nocapture | grep COST
  $t --test gate_cost_on -- --nocapture | grep COST
}
after
git rm -rq --cached crates/bfi-core/src && rm -rf crates/bfi-core/src && git checkout -q c350238bd690d99f3e76cc04e59226a37d6131cd -- crates/bfi-core/src
mv crates/bfi-core/tests/gate_cost_on.rs /tmp/
COST_LABEL=before $t --test gate_cost -- --nocapture | grep COST
rm -rf crates/bfi-core/src && git checkout -q HEAD -- crates/bfi-core
after
