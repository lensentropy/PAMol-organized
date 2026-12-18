#!/bin/bash
# fetch split_by_name.pt (15 MB) with parallel ranges - the full 1.6 GB tar is throttled to ~50 KB/s
set -u
URL="https://zenodo.org/api/records/10630921/files/split_by_name.pt/content"
OUT=/root/autodl-tmp/data/official/split_by_name.pt
TMP=/root/autodl-tmp/data/official/split_parts
SIZE=15284527
N=16
mkdir -p "$TMP"
CH=$(( (SIZE + N - 1) / N ))
fetch() {
  i=$1; start=$(( i * CH )); end=$(( start + CH - 1 ))
  [ $end -ge $SIZE ] && end=$(( SIZE - 1 ))
  f="$TMP/p$(printf %02d $i)"
  [ -s "$f" ] && [ $(stat -c %s "$f") -eq $(( end - start + 1 )) ] && return 0
  curl -s --retry 3 --max-time 120 -r "${start}-${end}" -o "$f" "$URL"
}
export -f fetch; export URL TMP CH SIZE
seq 0 $((N-1)) | xargs -P 16 -I{} bash -c 'fetch {}'
cat "$TMP"/p* > "$OUT"
echo "size: $(stat -c %s "$OUT") (expected $SIZE)"
md5sum "$OUT"
echo "expected md5: d782da9499096612ca7115cb94313aa2"
