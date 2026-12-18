#!/bin/bash
set -u
cd /root/autodl-tmp/work
OUT=/root/autodl-tmp/work/pamol_v8_artefacts_$(date +%Y%m%d_%H%M).tar.gz
FILES="
dev_split/dev_split.json
dev_split/train_pairs.npy
dev_split/dev_pairs.npy
dev_split/dev_real_latents.npy
dev_split/dev_quick_real_latents.npy
dev_split/dev_ref_size.json
dev_split/dev_quick_ref_size.json
dev_docking/index.json
dev_eval/best/metrics.json
dev_eval/best/dock.json
dev_eval/last/metrics.json
dev_eval/last/dock.json
dev_eval/retrieval/metrics.json
dev_eval/retrieval/dock.json
dev_eval/retr_rings2/metrics.json
dev_eval/retr_rings2/dock.json
dev_eval/retr_k20/metrics.json
dev_eval/retr_k20/dock.json
dev_eval/retr_k20/selected/dock.json
dev_eval/best_vs_last.json
train_runs/supcond_01.jsonl
train_runs/supcond_01_summary.json
train_runs/run_es_01.jsonl
train_runs/run_es_02.jsonl
train_runs/run_es_03.jsonl
train_runs/run_es_04.jsonl
train_runs/run_es_05.jsonl
cfg_supcond_01.json
cfg_run_es_01.json
"
tar -czf "$OUT" $FILES 2>/dev/null
ls -lh "$OUT"
tar -tzf "$OUT" | wc -l
