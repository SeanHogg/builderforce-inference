# Throwaway: the vectors of the real file with its weights in GGUF rows and in groups of 16 rows
# must be the same numbers. usage: embed-grouped.sh <gguf>
set -euo pipefail
lscpu | grep -E 'Model name'; lscpu | grep -oE 'avx512_vnni|i8mm|asimddp|amx_int8' | sort -u | tr '\n' ' '; echo
# Say on stderr when a weight is really stored in groups.
sed -i 's|let l = kernel.layout;\r\?$|&|; s|fits.then(.. Self::new(kernel, bytes, n_out, n_in / l.block_elems)).transpose()|if fits { eprintln!("GROUPED type {type_id} {n_out}x{n_in}"); } &|' crates/bfi-core/src/interleaved.rs
git diff --quiet crates && { echo 'the marker was not added'; exit 1; }
cargo build --release -p bfi-runtime --example embed_texts
git checkout -q -- crates
node bench/embed-parity.mjs texts --out grouped-out
for way in gguf groups auto; do
  BFI_WEIGHT_LAYOUT=$way target/release/examples/embed_texts "$1" grouped-out/texts.json grouped-out/$way.jsonl 2> grouped-out/$way.err
  echo "$way: $(grep -c GROUPED grouped-out/$way.err || true) weights in groups"
done
node -e '
const { readFileSync } = require("node:fs");
const read = (w) => readFileSync(`grouped-out/${w}.jsonl`, "utf8").trim().split("\n").map((l) => JSON.parse(l));
const bits = (v) => Buffer.from(new Float64Array(v).buffer);
const rows = read("gguf");
let bad = 0;
for (const w of ["groups", "auto"]) {
  const got = read(w);
  let same = 0;
  rows.forEach((r, i) => { if (r.vector.length === 1024 && bits(r.vector).equals(bits(got[i].vector)) && JSON.stringify(r.ids) === JSON.stringify(got[i].ids)) same++; });
  const ms = (x) => x.reduce((a, r) => a + r.ms, 0).toFixed(0);
  console.log(`GROUPED-CHECK ${w}: ${same} of ${rows.length} texts give the same ids and bit-identical vectors as GGUF rows; ${ms(rows)} ms in rows, ${ms(got)} ms so`);
  if (same !== rows.length || got.length !== rows.length) bad = 1;
}
process.exit(bad);'
if [ "$(grep -c GROUPED grouped-out/groups.err || true)" = 0 ]; then echo 'NO GROUPS ON THIS CPU: the comparison above says nothing'; fi
