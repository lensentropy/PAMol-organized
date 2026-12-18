#!/bin/bash
set -euo pipefail
cd /home/jiangtao/pamol-modlab
export PYTHONPATH=code
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
for n in g1_mlp g4 g5_mlp g6_mlp; do
  $PY -m pmlab.diagnose_latent --gen "results/${n}_test100/latents.npy" --real results/real_test_latents.npy --out "results/${n}_latent.json"
done
