# 05 — 统一解码与评价

本目录供 B0/E0、E1–E8、G1–G6 和交叉组合共用。Paper Morgan+physchem 分支由 01 配套的补充 GRU decoder 产生 SMILES；DDC 分支由公开 DDC decoder 产生 SMILES。进入本目录后，两种分支使用相同 MolCleaner、SA/QED/LogP/Lipinski、QVina2.1 参数和聚合口径，结果中记录各自的 decoder 来源。

## 1. DDC 解码

对于 `latents.npy + attempts.csv`：

```bash
export PYTHONPATH="$PWD/05_unified_evaluation:$PYTHONPATH"
python -m evaluation.decode_samples \
  --latents /path/to/run/latents.npy \
  --attempts /path/to/run/attempts.csv \
  --ddc-root ./00_original_official_code/source \
  --out /path/to/run/decoded
```

每个 pocket 输出 `decoded/proteins/<pdb_path without .pdb>.latent`，内容为 JSON SMILES 列表。解码规则与公开采样路径一致：DDC `temp=0`、batch=256、RDKit 可解析、`20 < len(SMILES) < 120`。

## 1.1 Paper Morgan+physchem 解码

Paper 分支在 01 中先训练配套 decoder，再由 `pamol_baseline.sample` 或 `sample_fixed.py` 直接输出每个 pocket 的 `proteins/<pdb_path without .pdb>.smiles.json`。decoder 的结构、训练目标、权重与来源说明见 `01_paper_faithful_baseline/PAPER_DECODER_NOT_IN_ORIGINAL.md`。

`official_evaluate.py` 可读取以下任一逐 pocket 文件后缀：`.latent`（DDC历史命名）、`.smiles.json`（Paper补充decoder输出）或 `.smiles`。评价时统一执行 MolCleaner、长度筛选、RDKit检查和后续指标计算。

## 2. 评价

```bash
python -m evaluation.official_evaluate \
  --test-csv /path/to/final_filtered_test.csv \
  --generated-dir /path/to/run/decoded/proteins \
  --official-data-root /path/to/DATA_ROOT \
  --out /path/to/run/metrics \
  --split test --attempts-per-row 1000 --seed 0 --cond-mode correct \
  --qvina-bin /path/to/qvina2.1 \
  --adt-python /path/to/adt/python \
  --prepare-ligand /path/to/prepare_ligand4.py \
  --fpscores /path/to/fpscores.pkl.gz
```

dev 评价使用相同命令，但 `--split dev`、dev CSV 和固定 `--attempts-per-row`。dev 结果目录需要 `meta.json` 与 `metrics/per_pocket.csv`，供 `04_cross_combinations/select_dev.py` 读取。

## 3. 指标定义

- `SA`：公开 `sascorer.compute_sa_score` 的第二个返回值（`round((10-raw_SA)/9,2)`），由传入的 `fpscores.pkl.gz` 计算。
- `QED`：RDKit QED。
- `LogP`：RDKit MolLogP。
- `Lipinski` / `Lipinski_Official`：保留公开代码真实执行的 walrus 优先级行为，供源码结果对照。
- `Lipinski_Corrected`：正确执行五规则，其中 `-2 <= LogP <= 5`。
- `Diversity`：每个 pocket 的 Morgan radius=2、nBits=1024 平均 pairwise `1-Tanimoto`，再跨 pocket 平均。
- `Validity`：DDC解码得到且可被RDKit解析的SMILES数 / 实际latent尝试数；`cleaned_validity` 另报告经过MolCleaner和长度筛选后的比例。
- `Uniqueness`：清洗后唯一canonical SMILES数 / 清洗后有效分子数。
- `Vina`：成功评价分子中 Vina<0 的均值，与公开代码汇总方式保持一致。
- `HighAffinity`：生成分子 Vina 小于对应 pocket 参考配体 Vina 均值的比例。该指标按论文定义补充；公开 `evaluate.py` 中相应代码是注释状态。
- `Time`：从 `sampling_manifest.json` 读取每个 pocket 生成至少100个有效解码分子的平均时间；没有采样 manifest 时保持 null。

## 4. 对接修正

- 受体：每个分子明确使用当前 pocket 的 receptor PDBQT，不使用全局循环变量。
- 参数：box size 126Å，exhaustiveness=16。
- 缓存键：受体路径/文件版本 + canonical SMILES + 对接参数 + QVina 可执行文件，SHA256唯一标识。
- 失败：QVina 非零退出、PDBQT 生成失败或无法解析 affinity 均记录为失败，不返回0。
- `index` 参数仅为兼容旧接口保留，不参与缓存键。

## 5. MolCleaner 实现与来源

公开 PAMol 源码引用 `utils.crossdock.clean.MolCleaner`。本目录的 `clean.py` 提供对应清理步骤的实现（RDKit normalization + largest fragment），来源标注为整理包补充实现。各实验统一使用本目录版本，并在方法部分说明清理口径。

## 6. 结果文件

- `summary.json`：整体均值。
- `per_pocket.csv`：逐 pocket 统计；同时复制到 `metrics/per_pocket.csv` 以便 dev selection。
- `molecule_results.csv`：逐分子指标。
- `docking_failures.json`：对接失败原因。
- `meta.json`：split、attempts、seed、条件模式、checkpoint 元信息。


## 表示空间与来源对应

本评价包以 RDKit-valid SMILES 为输入，QVina、QED、SA、LogP、Lipinski 和 Diversity 均基于实际分子结构计算。DDC latent 使用公开 DDC decoder；Paper Morgan+physchem 的 512 维 `F_m` 使用 01 配套的补充 GRU decoder，两套表示与 decoder 一一对应。评价报告分别标注 decoder 来源；Paper 分支同时报告其 decoder 的 dev token CE、valid rate 和 canonical exact-match。
