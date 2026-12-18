#!/usr/bin/env bash
# Official candidate protocol sampler: 25,600 attempts per row, 47 rows.
# Multiple workers may run; per-arm atomic lock directory prevents duplicate sampling.
set -uo pipefail

P=/home/jiangtao/pamol-controlled-repro-v1
SRC="$P/source/r3"
OUTROOT=/dev/shm/jiangtao_pamol_official_rerun
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
TSV="$P/official_rerun/targets.tsv"
mkdir -p "$OUTROOT/logs"
export PYTHONPATH="$SRC" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

worker=${1:?worker id}
log="$OUTROOT/logs/sample_worker_${worker}.log"
echo "$(date -Is) worker=$worker start" >> "$log"

while true; do
  arm=""; ckpt=""; base=""; cond=""
  while IFS=$'\t' read -r a c b s ca; do
    # already sampled, failed permanently, or currently locked by another worker
    if [ -s "$OUTROOT/$a/meta.json" ] || [ -f "$OUTROOT/$a.failed" ]; then
      continue
    fi
    if mkdir "$OUTROOT/$a.lock" 2>/dev/null; then
      arm="$a"; ckpt="$c"; base="$b"; cond="$s"
      echo "$(date -Is) worker=$worker claim $arm" >> "$log"
      break
    fi
  done < "$TSV"
  [ -z "$arm" ] && break

  out="$OUTROOT/$arm"
  mkdir -p "$out"
  # Wait for a GPU with enough free memory; never touch a GPU below threshold.
  gpu_lock=""
  while true; do
    gpu=-1; maxfree=0
    for g in 0 1 2 3 4 5 6 7; do
      used=$(nvidia-smi --id="$g" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
      [ -z "$used" ] && continue
      free=$((24455-used))
      if [ "$free" -gt "$maxfree" ]; then maxfree=$free; gpu=$g; fi
    done
    if [ "$gpu" -ge 0 ] && [ "$maxfree" -ge 10000 ]; then
      gpu_lock="$OUTROOT/gpu_${gpu}.lock"
      if mkdir "$gpu_lock" 2>/dev/null; then
        # re-check after acquiring the exclusive reservation
        used=$(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
        free=$((24455-${used:-24455}))
        if [ "$free" -ge 8000 ]; then break; fi
        rmdir "$gpu_lock" 2>/dev/null || true
        gpu_lock=""
      fi
    fi
    echo "$(date -Is) worker=$worker wait_for_gpu arm=$arm maxfree=$maxfree" >> "$log"
    sleep 30
  done

  echo "$(date -Is) worker=$worker start arm=$arm gpu=$gpu free=${maxfree}MiB" >> "$log"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m pmlab.sample \
    --ckpt "$ckpt" --data "$base" --cond-source "$cond" --cond-mode correct \
    --split test --attempts 25600 --seed 0 --out "$out" > "$out/sample.log" 2>&1
  rc=$?
  [ -n "$gpu_lock" ] && rmdir "$gpu_lock" 2>/dev/null || true
  if [ "$rc" -eq 0 ] && [ -s "$out/meta.json" ] && [ -s "$out/latents.npy" ]; then
    echo "$(date -Is) worker=$worker done $arm rc=0 gpu=$gpu" >> "$log"
    rmdir "$OUTROOT/$arm.lock" 2>/dev/null || true
  else
    echo "$(date -Is) worker=$worker FAIL $arm rc=$rc" >> "$log"
    # Keep the lock dir and add a failure marker so a failed arm is not looped forever.
    touch "$OUTROOT/$arm.failed"
  fi
done
echo "$(date -Is) worker=$worker no_more_arms" >> "$log"
