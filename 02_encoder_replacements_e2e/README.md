# 02 — 编码器替换（E1–E8，端到端训练）

本目录实现 E1–E8 的端到端编码器替换。**B0 生成器固定**；替换编码器和 MCF 通过固定生成器接收下游对抗反馈，D/SD 继续训练。该设计保留“固定生成器”的控制变量，同时让替换模块接收端到端任务梯度，区别于旧版 Fp 蒸馏与冻结 MCF 的训练方式。

## 1. 编码器定义

| 编号 | 替换模块 | 替换位置 | 保持不变的另一模态 |
|---|---|---|---|
| E1 | GCN | HGNN结构分支 | TAPE ProteinBertModel序列特征 |
| E2 | GAT | HGNN结构分支 | TAPE ProteinBertModel序列特征 |
| E3 | GraphSAGE | HGNN结构分支 | TAPE ProteinBertModel序列特征 |
| E4 | EGNN | HGNN结构分支 | TAPE ProteinBertModel序列特征 |
| E5 | ESM-2 | 序列分支 | 从E0初始化并冻结的原始HGNN |
| E6 | ProtT5 | 序列分支 | 从E0初始化并冻结的原始HGNN |
| E7 | BiLSTM | 序列分支 | 从E0初始化并冻结的原始HGNN |
| E8 | Transformer Encoder | 序列分支 | 从E0初始化并冻结的原始HGNN |

## 2. 端到端训练架构

```text
E1-E4: replacement graph encoder (trainable) --+
                                               +-> trainable Paper MCF -> Fp(512)
         fixed TAPE ProteinBertModel feature ---+                         |
                                                                         v
                                                               frozen B0 Generator
                                                                         |
                                                               trainable D + SD

E5-E8: frozen original HGNN -------------------+
         replacement sequence encoder ----------+-> trainable Paper MCF -> Fp(512)
                                                                         |
                                                                         v
                                                               frozen B0 Generator
                                                                         |
                                                               trainable D + SD
```

- B0 Generator：从01的B0/E0 checkpoint加载，整个 E1–E8 训练期间冻结（包括BatchNorm统计）。
- MCF：从E0初始化，但参与训练；其输出仍为512维。
- D/SD：从E0初始化，继续训练。
- E1–E4：新结构编码器训练，ProteinBERT序列特征固定。
- E5–E8：新序列编码器训练，E0的HGNN结构分支加载后冻结。
- ESM-2/ProtT5 backbone 默认可全量微调；`--freeze-plm` 可冻结预训练 backbone，仅训练投影和 MCF。`--lora` 可使用 LoRA（ESM2 的 query/value、ProtT5 的 q/v），适合显存有限的 ProtT5-XL；LoRA 底座冻结，adapter 与投影/MCF 参与端到端训练。冻结与 LoRA 模式记录在实验结果中。
- 所有编码器由共享数据模块统一筛选共同 `coord_ok=True` train/dev 子集，该过滤在 `PocketData.train_idx/dev_idx` 内完成并保持固定，使 E0、E1–E8、G1–G6 使用同一 train/dev 口袋集合。
- MCF使用论文完整版本，不使用低秩近似或concat替代。

## 3. 训练

先完成01的B0/E0训练，使用其主结果checkpoint（固定2000 epoch时用 `last.pt`）：

```bash
export PYTHONPATH="$PWD/01_paper_faithful_baseline:$PWD/02_encoder_replacements_e2e:$PYTHONPATH"

python -m encoderlab.train_e2e \
  --name gcn \
  --baseline-checkpoint ./runs/B0_E0/last.pt \
  --data /path/to/DATA_ROOT --graph-root /path/to/GRAPH_ROOT \
  --out ./runs/encoder_e2e/E1 \
  --epochs 2000 --batch 16 --lr 1e-4 --n-critic 5 --seed 0

# ProtT5-XL建议用LoRA以降低训练显存：
python -m encoderlab.train_e2e --name prott5 --lora --baseline-checkpoint ./runs/B0_E0/last.pt \
  --data /path/to/DATA_ROOT --graph-root /path/to/GRAPH_ROOT --out ./runs/encoder_e2e/E6_lora \
  --epochs 2000 --batch 4 --lr 1e-4 --plm-lr 1e-4 --n-critic 5 --seed 0
```

`--name` 对应：`gcn/gat/sage/egnn/esm2/prott5/bilstm/transformer`，分别输出 E1–E8。每个实验使用独立输出目录和相同随机种子/训练预算。主实验固定使用 `coord_ok=True`；坐标回退敏感性分析另建独立实验组，与主实验的 `select_dev.py` 流程分开。

## 4. 验证集生成

每个E模型使用同一个冻结B0生成器，在相同dev pockets上固定尝试数：

```bash
python -m encoderlab.sample_encoder \
  --checkpoint ./runs/encoder_e2e/E1/E1_e2e.pt \
  --data /path/to/DATA_ROOT --graph-root /path/to/GRAPH_ROOT \
  --out ./runs/encoder_e2e/E1/dev_latents \
  --split dev --dev-groups 100 --attempts 1000 --seed 0

PYTHONPATH=05_unified_evaluation:$PYTHONPATH python -m evaluation.decode_samples \
  --latents ./runs/encoder_e2e/E1/dev_latents/latents.npy \
  --attempts ./runs/encoder_e2e/E1/dev_latents/attempts.csv \
  --ddc-root ./00_original_official_code/source \
  --out ./runs/encoder_e2e/E1/dev_decoded
```

随后对dev CSV运行统一评价器：

```bash
PYTHONPATH=05_unified_evaluation:$PYTHONPATH python -m evaluation.official_evaluate \
  --test-csv /path/to/final_filtered_dev.csv \
  --generated-dir ./runs/encoder_e2e/E1/dev_decoded/proteins \
  --official-data-root /path/to/DATA_ROOT --pocket-data-dir /path/to/dev_pocket_assets \
  --out ./runs/encoder_e2e/E1/eval/E1_dev --split dev --attempts-per-row 1000 --seed 0 \
  --sampling-manifest ./runs/encoder_e2e/E1/dev_decoded/sampling_manifest.json \
  --qvina-bin /path/to/qvina2.1 --adt-python /path/to/adt/python \
  --prepare-ligand /path/to/prepare_ligand4.py --fpscores /path/to/fpscores.pkl.gz
```

E1–E8必须使用完全相同的dev pockets、attempts、seed、DDC、cleaner、QVina参数和评价口径。

训练过程的latent MMD仅用于checkpoint监控；编码器最终排序应使用dev解码后的Validity、QED、SA、Diversity、Vina、HighAffinity等统一评价结果。

## 5. 与旧版encoder实验的区别

旧版 `04_controlled_repro_v1/.../train_encoder.py` 通过拟合E0的Fp进行特征蒸馏，并冻结MCF。本目录改为：B0生成器固定、D/SD训练、替换编码器和MCF通过生成器接收梯度端到端训练。旧版仍保留在 `../90_historical_experiments/`，只用于历史结果追溯。


## 与01双分子表示基线的关系

当前 E1–E8 的训练和 SMILES 评价使用 `ddc` 分支：真实分子目标是 ChEMBL DDC 512 维 latent，B0/E0 checkpoint 来自 `--molecule-representation ddc`。本目录的训练目标与后续统一评价对应 DDC decoder；Paper Morgan+physchem 分支由 01 的配套 GRU decoder 解码，并进入 05 的 Paper 评价链。

蛋白质特征接口已更新为残基级：结构编码器输出 `[B,N,768]`，序列编码器输出 `[B,N,768]`，共同送入逐残基 MCF。训练行的 ProteinBERT `ps` 必须是 object array，每个 pocket 对应 `[L_i,768]`，并与图节点数一致。
