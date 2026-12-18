# fm/ — 先验头 × 条件源 的消融框架

把 PAMol 主干恢复成论文框架后，**只替换"latent 先验"这一层**，其余（DDC 冻结解码器、
47 个测试口袋、qvina2.1 对接口径）保持一致。目的是回答一个问题：

> 在同一个 512 维分子 latent 空间、同一个解码器下，换掉 GAN 的生成先验，能不能让
> 生成分布更贴合口袋、且不塌缩？

## 两个消融轴

| 轴 | 取值 | 含义 |
|---|---|---|
| **先验头** `--head` | `flow` | rectified-flow / 条件 flow matching，Euler ODE 采样（**主方法**） |
| | `gauss` | 条件对角高斯（mu, logvar），传统 CVAE 式先验 |
| | `point` | 确定性均值 + 单一全局残差噪声（退化先验，下界） |
| **条件源** `--cond` | `hgnn` | `protein_hgnn_mcf_*`，论文里 `C_Generator` 吃的那个融合条件（我们自己重建） |
| | `tape` | `proteinbert_*`，只有序列分支 |
| | `none` | 空条件（无条件生成），用来证明"条件到底有没有用" |

3 × 3 = 9 个格子，全部共享同一个 `Backbone`（768 → 1024 上下文向量），只有头不同，
所以差异只能来自先验本身。

## 数据（已核对）

| 张量 | 形状 | 备注 |
|---|---|---|
| `features/ddc_chembl_train_512.npy` | 99,981 × 512 | 分子 latent；std 11.9、max 1622 → **必须 z-score + clip** |
| `features/protein_hgnn_mcf_train.npy` | 99,981 × 768 | 融合条件；原始计数，最大 1.5e5 → z-score |
| `features/proteinbert_train_768.npy` | 99,981 × 768 | TAPE 序列分支 |
| `*_test.npy` | 100 × 768 | 与 `pamol_run_now/audit/staging_test.csv` 行序一致 |
| 47 个测试口袋 → 行号 | `independent/manifest.json` 的 `tape_row` | 已逐条核对：与 staging_test 中的位置完全相同 |

最后 5,000 行做验证集，其余训练。标准化统计量只从训练段拟合，存进 `norm.json`。

## 跑法

```bash
PY=/root/autodl-tmp/envs/pamol-4090/bin/python
bash run_grid.sh                      # 9 个格子，STEPS=6000
$PY sample.py --ckpt runs/flow_hgnn/ckpt_best.pt --n 30 --out pools/flow_hgnn
$PY sample.py --ckpt runs/flow_hgnn/ckpt_best.pt --n 30 --cfg 1.5 --out pools/flow_hgnn_cfg15
```

`sample.py` 写出的是项目里通用的 pool 目录（`latents.npy` / `pocket_index.npy` / `keys.json`），
可以直接接：

```bash
$PY ../../../work/decode_only.py --dir pools/flow_hgnn        # 需要 TF 环境
```

## 后续接入步骤

1. `decode_only.py` 解码 → SMILES（用 `pamol-ddc` 环境）
2. `dock_qvina2_paper_protocol.py`（论文口径 126 Å / exh16）或本地盒协议做筛选
3. `table.py`：把 9 个格子 + V1 基线 + V2/V3/A2 汇总成一张同口径对照表

## 口径与条件来源

- `features/*hgnn_mcf*` 是本项目训练的融合条件，`hgnn_mcf_manifest.json` 记录
  `strict_paper_reproduction: false`、`original_weight_recovered: false`。
  因此 `cond=hgnn` 一列对应本项目重建条件的实验结果，结果表在该列下注明条件来源。
- 论文的 `HighAff` 是 `P(gen_vina < ref_vina)`，依赖参考配体的对接口径：
  论文参考值 −6.277，本项目重对接均值 −6.865。两条口径分别记录，比较时先统一对接标尺。
