#!/usr/bin/env bash
# From how many prompt tokens repacking weight rows into groups beats the 1-row tiles, per
# weight type: the data behind the kernel tables' min_tokens. Tile-only (BFI_GROUP_MIN_TOKENS
# huge) against group + repack (BFI_GROUP_MIN_TOKENS=1) at 4 to 64 tokens, synthetic 3072x1024
# weights (no model download). Five interleaved rounds; the median of each is printed with
# group/tile (< 1: the groups win at that batch). Run from the repository root.
set -euo pipefail
cargo build --release -p bfi
rm -f group-bench.txt
for r in 1 2 3 4 5; do
  for d in q8_0 q1_0 pq2 ptq1 q4_k q5_k q6_k; do
    for t in 4 8 12 16 24 32 48 64; do
      for g in 1000000 1; do
        BFI_GROUP_MIN_TOKENS=$g ./target/release/bfi bench-kernel --dtype $d --n-out 3072 --n-in 1024 \
          --tokens $t --iters 20 \
          | awk -v d=$d -v t=$t -v g=$g -F= '/^backend_matmul_us=/{print d, t, (g == 1 ? "group" : "tile"), $2}' \
          >> group-bench.txt
      done
    done
  done
done
awk '
  function med(s,  a, n, i, j, x) { n = split(s, a, " "); for (i = 2; i <= n; i++) { x = a[i]; for (j = i - 1; j > 0 && a[j] + 0 > x + 0; j--) a[j + 1] = a[j]; a[j + 1] = x } return (n % 2) ? a[(n + 1) / 2] : (a[n / 2] + a[n / 2 + 1]) / 2 }
  { k = $1 " " $2; v[k " " $3] = v[k " " $3] " " $4; keys[k] = 1 }
  END { for (k in keys) { a = med(v[k " tile"]); b = med(v[k " group"]); printf "group_threshold %s tile_us=%.1f group_us=%.1f group/tile=%.3f\n", k, a, b, b / a } }' \
  group-bench.txt | sort -k2,2 -k3,3n
