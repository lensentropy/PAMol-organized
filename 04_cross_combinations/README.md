# 04 Cross combinations

This stage uses **dev-only** results to select the strongest encoder and generator arms. It then fine-tunes the selected pair jointly on the official training rows plus the dev rows (after architecture selection), and evaluates the held-out test set once.

## 1. Select on dev only

Each evaluation run directory must contain:

- `meta.json`: `split=dev`, `cond_mode=correct`, `coordinate_subset=coord_ok_true`, identical `attempts_per_row`, `seed`, and `train_row_hash`;
- `metrics/per_pocket.csv`: one row per dev pocket, with `pdb_path`, `key`, `group`, `n_attempts`, and the selected metric.

`select_dev.py` 会逐一核对标准化后的 PDB 路径、key、group 三元组，不再只比较 key/group；不同口袋或不同坐标子集会直接报错。

Example:

```bash
python select_dev.py \
  --baseline ../01_paper_faithful_baseline/eval/E0B0_dev \
  --encoder E1=../02_encoder_replacements_e2e/eval/E1_dev \
  --encoder E2=../02_encoder_replacements_e2e/eval/E2_dev \
  --encoder E3=../02_encoder_replacements_e2e/eval/E3_dev \
  --generator G1=../03_generator_replacements_e2e/eval/G1_dev \
  --generator g2=../03_generator_replacements_e2e/eval/G2_dev \
  --generator G3=../03_generator_replacements_e2e/eval/G3_dev \
  --attempts 1000 --seed 0 --metric high_affinity_rate \
  --out selected_from_dev.json
```

## 2. Jointly fine-tune a selected combination

```bash
PYTHONPATH=../01_paper_faithful_baseline:../02_encoder_replacements_e2e:../03_generator_replacements_e2e \
python train_cross.py \
  --selection-manifest ./selected_from_dev.json \
  --encoder-checkpoint ../02_encoder_replacements_e2e/checkpoints/E1_e2e.pt \
  --generator g2 \
  --generator-checkpoint ../03_generator_replacements_e2e/checkpoints/G2_concat.pt \
  --data /path/to/data --graph-root /path/to/hgnn_graphs \
  --out ./checkpoints/E1-G2 --epochs 50 --batch 8
```

By default, after selection the final cross model is refit on train+dev. Use `--exclude-dev` to train only on the original train split. The test split is not loaded into the optimizer or used for checkpoint selection. Cross refit uses the shared `coord_ok=True` subset for both train and dev rows, exactly matching the baseline/encoder/generator main experiments.

## 3. Final test

Evaluate the final cross checkpoint once with the shared DDC decoding and unified evaluation protocol in `05_unified_evaluation`. The architecture, threshold, and selection are frozen before test evaluation.

## 4. Final test sampling and evaluation

After the selected cross checkpoint is frozen, generate test molecules with the original stopping rule (25,600 latent draws per round until at least 100 valid decoded SMILES; keep the full final round). `sample_test.py` dispatches each generator through its own sampling API: G4 uses a 64-d latent prior, G5 uses the DDPM reverse sampler, G6 uses the flow ODE sampler, while B0/G1-G3 use direct forward generation:

```bash
python sample_test.py \
  --cross-checkpoint ./checkpoints/E1-G2/cross_final.pt \
  --data /path/to/DATA_ROOT --graph-root /path/to/GRAPH_ROOT \
  --ddc-root ../00_original_official_code/source \
  --out ./final_test/E1-G2 --seed 0
```

Then run the shared evaluator once:

```bash
PYTHONPATH=../05_unified_evaluation:$PYTHONPATH \
python -m evaluation.official_evaluate \
  --test-csv /path/to/final_filtered_test.csv \
  --generated-dir ./final_test/E1-G2/proteins \
  --official-data-root /path/to/DATA_ROOT \
  --out ./final_test/E1-G2/metrics \
  --split test --sampling-manifest ./final_test/E1-G2/sampling_manifest.json \
  --qvina-bin /path/to/qvina2.1 --adt-python /path/to/adt/python \
  --prepare-ligand /path/to/prepare_ligand4.py --fpscores /path/to/fpscores.pkl.gz
```

The evaluator reads each pocket's actual attempt count from the sampling manifest. The selected encoder, generator, training epoch, threshold, and evaluation protocol are fixed before test evaluation.


## 分子表示对应关系

当前交叉组合训练、最终采样和统一 SMILES/QVina 评价使用 DDC 表示分支，选用的 B0/E0 checkpoint 或 E1–E8 checkpoint 来自 DDC latent 实验。Paper Morgan+physchem 分支由 01 的配套 GRU decoder 将 512 维 `F_m` 解码成 SMILES，对应其独立的 Paper 评价链。
