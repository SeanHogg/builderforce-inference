# Throwaway: the vectors of the real file with its weights in GGUF rows and in groups of 16 rows
# must be the same numbers, at 1, 2 and 4 threads (bench/embed-grouped.mjs compares them).
# usage: embed-grouped.sh <gguf>. CI only: it edits crates/ for the build and checks them out again.
set -euo pipefail
lscpu | grep -E 'Model name' || true
lscpu | grep -oE 'avx512_vnni|i8mm|asimddp|amx_int8' | sort -u | tr '\n' ' ' || true; echo
# Say on stderr when a weight is really stored in groups.
sed -i 's|fits.then(.. Self::new(kernel, bytes, n_out, n_in / l.block_elems)).transpose()|if fits { eprintln!("GROUPED {type_id} {n_out}x{n_in}"); } &|' crates/bfi-core/src/interleaved.rs
git diff --quiet crates && { echo 'the marker was not added'; exit 1; }
cargo build --release -p bfi-runtime --example embed_texts
git checkout -q -- crates
node bench/embed-parity.mjs texts --out grouped-out
for threads in 1 2 4; do
  for way in gguf groups auto; do
    echo "$way, $threads threads"
    BFI_THREADS=$threads BFI_WEIGHT_LAYOUT=$way target/release/examples/embed_texts "$1" grouped-out/texts.json "grouped-out/$way-$threads.jsonl" 2> "grouped-out/$way-$threads.err" \
      || { cat "grouped-out/$way-$threads.err"; exit 1; }
  done
done
node bench/embed-grouped.mjs grouped-out
