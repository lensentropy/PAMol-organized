#!/usr/bin/env bash
# Decode lane: 8 workers per arm, 8 lanes in parallel (one lane per lane index 0..7).
set -uo pipefail

P=/home/jiangtao/pamol-controlled-repro-v1
SRC="$P/source/r3"
OUTROOT=/dev/shm/jiangtao_pamol_official_rerun
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
TSV="$P/official_rerun/targets.tsv"
lane=${1:?lane index 0..7}
mkdir -p "$OUTROOT/logs"
log="$OUTROOT/logs/decode_lane_${lane}.log"
export PYTHONPATH="$SRC" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "$(date -Is) lane=$lane start" >> "$log"

i=0
while IFS=$'\t' read -r arm ckpt base cond ca; do
  if [ $((i % 8)) -ne "$lane" ]; then i=$((i+1)); continue; fi
  i=$((i+1))
  out="$OUTROOT/$arm"
  # wait until the official-protocol sample of this arm exists
  until [ -s "$out/meta.json" ] && [ -s "$out/latents.npy" ]; do
    if [ -f "$OUTROOT/$arm.failed" ]; then echo "$(date -Is) lane=$lane skip_failed $arm" >> "$log"; break; fi
    sleep 60
  done
  [ -f "$OUTROOT/$arm.failed" ] && continue
  if [ -s "$out/decode/decoded.csv" ] && [ -f "$out/decode/.done" ]; then
    echo "$(date -Is) lane=$lane already $arm" >> "$log"; continue
  fi
  echo "$(date -Is) lane=$lane decode_start $arm" >> "$log"
  nice -n 15 "$PY" -m pmlab.decode_pool --latents "$out/latents.npy" \
    --out "$out/decode" --workers 8 --temp 0.0 > "$out/decode.log" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$out/decode/decoded.csv" ]; then
    touch "$out/decode/.done"
    echo "$(date -Is) lane=$lane decode_done $arm rc=0" >> "$log"
  else
    echo "$(date -Is) lane=$lane decode_FAIL $arm rc=$rc" >> "$log"
    touch "$OUTROOT/$arm.decode_failed"
  fi
done < "$TSV"
echo "$(date -Is) lane=$lane done" >> "$log"
