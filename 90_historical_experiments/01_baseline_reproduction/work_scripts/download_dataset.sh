#!/bin/bash
# parallel range downloader for the official CrossDocked pocket10 archive
set -u
URL="https://zenodo.org/api/records/10630921/files/crossdocked_pocket10.tar.gz/content"
OUT=/root/autodl-tmp/data/official/crossdocked_pocket10.tar.gz
TMP=/root/autodl-tmp/data/official/parts
SIZE=1616333272
N=64
PAR=24
mkdir -p "$TMP"
CH=$(( (SIZE + N - 1) / N ))
echo "chunks=$N chunk_size=$CH parallel=$PAR size=$SIZE"

fetch() {
  i=$1
  start=$(( i * CH ))
  end=$(( start + CH - 1 ))
  [ $end -ge $SIZE ] && end=$(( SIZE - 1 ))
  f="$TMP/part_$(printf %03d $i)"
  if [ -s "$f" ] && [ $(stat -c %s "$f") -eq $(( end - start + 1 )) ]; then
    return 0
  fi
  curl -s --retry 8 --retry-delay 3 --retry-all-errors --max-time 900 -r "${start}-${end}" -o "$f" "$URL"
  sz=$(stat -c %s "$f" 2>/dev/null || echo 0)
  want=$(( end - start + 1 ))
  [ "$sz" -eq "$want" ] || echo "chunk $i short: $sz/$want"
}
export -f fetch
export URL TMP CH SIZE

seq 0 $((N-1)) | xargs -P "$PAR" -I{} bash -c 'fetch {}'

echo "downloaded: $(cat $TMP/part_* | wc -c) / $SIZE"
cat "$TMP"/part_* > "$OUT"
echo "assembled: $(stat -c %s "$OUT") bytes"
md5sum "$OUT"
echo "expected md5: 59416d06c2c366f6e05b91fdff8584f7"
