#!/usr/bin/env bash
# Usage: dl-ranges.sh <url> <out> <size>  — parallel ranged download with per-part retries.
set -u
url=$1; out=$2; size=$3
part=$((64*1024*1024))
n=$(( (size + part - 1) / part ))
dir="$out.parts"; mkdir -p "$dir"
fetch() {
  i=$1; from=$((i*part)); to=$((from+part-1)); [ $to -ge $size ] && to=$((size-1)); want=$((to-from+1))
  f="$dir/$(printf %04d $i)"
  for a in $(seq 1 200); do
    have=$(stat -c %s "$f" 2>/dev/null || echo 0)
    [ "$have" -ge "$want" ] && return 0
    curl -s -L ${HF_RESOLVE:+--resolve "$HF_RESOLVE"} --speed-time 20 --speed-limit 20000 \
      -r $((from+have))-$to "$url" >> "$f"
  done
  echo "part $i failed"; return 1
}
export -f fetch; export url size part dir HF_RESOLVE
seq 0 $((n-1)) | xargs -P 6 -I{} bash -c 'fetch {}'
cat "$dir"/* > "$out"
echo "size $(stat -c %s "$out") want $size"
sha256sum "$out"
