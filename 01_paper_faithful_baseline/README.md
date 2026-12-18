# 01 — PAMol B0/E0 基线：论文方法版与公开仓库版

本目录提供两条分子表示分支。**主方法分支 `paper` 按 IJCAI 2025 论文正文实现 Morgan Fingerprint + 五项理化性质；`ddc` 分支对应公开 GitHub 仓库的实际实现。两条分支使用不同的分子表示与解码器，分别训练和报告。**

论文：Lin et al., *PAMol: Pocket-Aware Drug Design Method with Hypergraph Representation of Protein Pocket Structure and Feature Fusion*, IJCAI 2025, Sections 2.1–2.5, https://www.ijcai.org/proceedings/2025/0839.pdf

## 1. 两套分子表示代码

### A. `paper`：论文正文分子表示（默认、主基线）

论文 Section 2.4 明确描述：

- Morgan Fingerprint：分子拓扑结构特征，记为 `M_s`。
- RDKit 五项理化性质：LogP、TPSA、MW、HBA、HBD，记为 `M_p`。
- 将 `M_s` 与 `M_p` 拼接，再经 MLP 映射得到 512 维 `F_m`。

代码位置：

- `encode_molecules_paper.py`
- `pamol_baseline/molecule_representations/paper_morgan_physchem.py`
- `pamol_baseline/models.py::PaperMoleculeProjector`

运行：

```bash
export PYTHONPATH="$PWD/01_paper_faithful_baseline:$PYTHONPATH"
python 01_paper_faithful_baseline/encode_molecules_paper.py \
  --csv /path/to/final_filtered_train.csv \
  --out /path/to/train_morgan_physchem.npy \
  --smiles-column smiles --radius 2 --n-bits 2048
```

编码器先输出原始拼接向量 `[N, 2048+5]`。`PaperMoleculeProjector` 按论文所述使用 MLP 投影到 512 维 `F_m`，本实现采用 `input→1024→512 + ReLU`。该 projector 与补充 SMILES decoder 联合预训练，之后在 GAN 训练期间冻结；五项连续描述符使用 decoder 训练集统计量标准化，Morgan bits 保持0/1。

论文给出了 Morgan 指纹与五项理化性质经 MLP 投影的整体方法。具体规格由本实现显式选定：`radius=2`、`n_bits=2048` 和 `MLP(2053→1024→512)`；对应配置写入编码元数据和训练 `run_config.json`，便于复现和消融。

### B. `ddc`：公开 GitHub 仓库的分子表示对照

公开仓库使用 ChEMBL 预训练 DDC 的 512 维 latent，并通过 DDC decoder 将 latent 解码成 SMILES。本 `ddc` 分支复用公开仓库的 DDC 分子表示与解码器；蛋白质超图、残基级 MCF 等沿用论文正文主线。它作为独立的分子表示对照分支保留，完整原始仓库见 `00_original_official_code/source/`。

代码位置：

- `encode_molecules_ddc.py`
- `pamol_baseline/molecule_representations/ddc_latent.py`
- 原有 `encode_molecules.py` 继续作为历史 DDC 编码入口

运行：

```bash
export PYTHONPATH="$PWD/01_paper_faithful_baseline:$PYTHONPATH"
python 01_paper_faithful_baseline/encode_molecules_ddc.py \
  --csv /path/to/final_filtered_train.csv \
  --ddc-root ./00_original_official_code/source \
  --out /path/to/train_ddc_latents.npy --model-version chembl
```

DDC 分支使用 raw 512 维 latent，不做 z-score，并使用公开 DDC decoder。该分支与 `paper` 分支并列，作为**公开仓库分子表示实现对照**。

### C. 两个分支如何装配数据

两种分支都使用 residue-level ProteinBERT 特征和相同的蛋白口袋图缓存。

先编码蛋白序列（每个氨基酸保留一个 768 维 token 表征）：

```bash
python -m pamol_baseline.encode_proteins \
  --csv /path/to/final_filtered_train.csv \
  --out /path/to/proteinbert_train_residue.npz \
  --sequence-column pdb_sequence --device cuda
```

`paper` 分支装配：

```bash
python -m pamol_baseline.assemble_rows \
  --split train --csv /path/to/final_filtered_train.csv \
  --molecule-representation paper \
  --mol-features /path/to/train_morgan_physchem.npy \
  --ps /path/to/proteinbert_train_residue.npz \
  --graph-root /path/to/GRAPH_ROOT --out /path/to/DATA_ROOT \
  --dev-groups-json /path/to/dev_split.json
```

`ddc` 分支装配：

```bash
python -m pamol_baseline.assemble_rows \
  --split train --csv /path/to/final_filtered_train.csv \
  --molecule-representation ddc --latent /path/to/train_ddc_latents.npy \
  --ps /path/to/proteinbert_train_residue.npz \
  --graph-root /path/to/GRAPH_ROOT --out /path/to/DATA_ROOT \
  --dev-groups-json /path/to/dev_split.json
```

最终测试集必须使用相同的 molecule representation、同样的编码配置和 residue-level ProteinBERT 编码；测试数据只在模型选择结束后装配。

## 2. 蛋白质编码与融合：按论文正文组织

### 2.1 超图

论文 Section 2.1 定义空间超边：每个残基 i 对应一个超边，CA 距离 `D_ij < 5 Å` 的其他残基 j 加入该超边，且 `i != j`。本目录预处理默认 `--hypergraph-mode paper`，只建立这组空间超边；对角权重矩阵 `W` 的具体数值未在论文中给出，因此使用单位权重 `W=I`。

```bash
python -m pamol_baseline.preprocess_pdb \
  --csv /path/to/final_filtered_train.csv --pdb-root /path/to/crossdock_root \
  --out-dir /path/to/GRAPH_ROOT/train --pdb-column pdb_path \
  --index-column feat_row --dssp-executable mkdssp --hypergraph-mode paper
```

`--hypergraph-mode public_code` 使用公开仓库额外的序列窗口边和特征相似度边，供公开源码对照使用；论文正文基线采用默认的 `paper` 模式。

### 2.2 HGNN、ProteinBERT 与 MCF

- HGNN：两层超图卷积，保留每个残基的 768 维结构表示。论文同时提到 average pooling，但又把 `P_h`、`P_s` 定义为按残基排列的矩阵，并在 MCF 中使用第 i 行交互；本实现为遵循残基级 MCF，保留节点输出，在 MCF 后对 residue-level fused features 做 masked mean。该池化位置属于对论文表述的明确解释。
- ProteinBERT：使用 TAPE `ProteinBertModel.from_pretrained('bert-base')` 和 IUPAC tokenizer，去除首尾特殊 token，保留每个残基的 768 维序列表示。
- MCF：结构/序列模态共享 Eq.(4)-(5) 的线性投影；对齐每个残基 i 的结构/序列表示，按 Eq.(6) 构造 `C_i = h_i ⊗ s_i`；局部分支为 Conv + Pooling，global 分支为 `Linear(flatten(C_i))`，scalar 分支为 Hadamard product + MLP；按 Eq.(9) 得到残基级融合表示，再 masked-mean 得到 pocket 的 512 维 `F_p`。

实现文件：`models.py::PaperHGNN`、`models.py::PaperMCF`。MCF 对 residue cross matrices 分块计算以限制临时显存，但仍保留完整 768×768 外积和 full-rank global Linear，不使用低秩近似。

## 3. 训练

Paper 分支必须先按第4节训练补充 SMILES decoder，再启动 B0/E0：

```bash
python train_paper_decoder.py \
  --data-root /path/to/DATA_ROOT_PAPER \
  --out ./runs/PaperMorganSmilesDecoder \
  --epochs 100 --batch-size 128 --lr 1e-3

python -m pamol_baseline.train \
  --data-root /path/to/DATA_ROOT_PAPER --graph-root /path/to/GRAPH_ROOT \
  --molecule-representation paper \
  --paper-decoder-checkpoint ./runs/PaperMorganSmilesDecoder/best_decoder.pt \
  --out ./runs/B0_E0_Paper --epochs 2000 --batch-size 64 --lr 1e-4
```

公开仓库 DDC 对照：

```bash
python -m pamol_baseline.train \
  --data-root /path/to/DATA_ROOT_DDC --graph-root /path/to/GRAPH_ROOT \
  --molecule-representation ddc --out ./runs/B0_E0_DDC \
  --epochs 2000 --batch-size 64 --lr 1e-4
```

两种数据目录中的 `rows_v2.npz` 必须与对应分支一致：`paper` 有 `mol_features`，`ddc` 有 `latent`；两者都有 object array `ps`，其中每一行是 `[L_i,768]` 的 residue-level ProteinBERT 特征。训练/验证 pocket 使用统一 `coord_ok=True` 子集。

## 4. Paper 的 Morgan+physchem→SMILES 补充 Decoder

原始论文的流程包含 Decoder，公开 GitHub 仓库配有的是以 DDC latent 为输入的 DDC decoder。Paper 分支的 Morgan Fingerprint + 五项理化性质 512 维 `F_m` 使用本整理包配套的**补充性工程 decoder**；来源、训练与配置说明见 `PAPER_DECODER_NOT_IN_ORIGINAL.md`。

该 decoder 位于 `pamol_baseline/molecule_decoding/smiles_decoder.py::MorganPhyschemSmilesDecoder`，训练入口为 `train_paper_decoder.py`。它与 01 的 Paper 基线配套使用，来源标注为整理包工程补充实现。

### 4.1 补充 Decoder 的实现

1. 输入：与论文分子表示相同的 Morgan Fingerprint + LogP、TPSA、MW、HBA、HBD。
2. 表示投影：`PaperMoleculeProjector` 将原始特征投影到512维 `F_m`。Morgan bits 保持0/1；五项连续描述符使用 decoder 训练分子拟合的均值/标准差标准化。
3. 序列解码器：两层 GRU；token embedding 256维、hidden 512维。512维 `F_m` 同时用于初始化 GRU hidden state，并在每个解码步与 token embedding 拼接。
4. 训练目标：teacher-forcing 自回归 SMILES token cross-entropy。
5. 训练数据：只读取 `rows_v2.npz` 的既有 train/dev 划分；训练集按 canonical SMILES 去重，dev 中与 train 完全相同的 canonical SMILES 从 decoder train 中剔除；test 数据不参与 decoder 训练与验证。若 train/dev 没有非重叠有效分子，脚本报错退出。
6. 验证：dev token cross-entropy、greedy decode valid rate、canonical exact-match。best checkpoint 按 dev token CE 保存。
7. 基线 GAN 训练：先完成 decoder 预训练，再加载其 projector 并冻结；GAN 训练只使用 decoder 训练清单中的分子，保证生成器学习的 `F_m` 空间与 decoder 输入空间一致。

以上网络结构、超参数（GRU 层数、hidden/embedding 维度、dropout、优化器、epoch 等）、tokenizer、训练目标和训练流程由本整理包显式定义并记录在配置中，来源标注为工程补充实现，与公开 DDC decoder 分属不同实现。Morgan radius=2、2048 bits 等为论文未指定的实现选择。受 Morgan 指纹碰撞及默认不编码手性的影响，该 decoder 属于近似条件生成/重建模型；重建质量通过 dev token CE、valid rate 和 canonical exact-match 评价。

### 4.2 训练命令

先准备 `rows_v2.npz`（`molecule_representation=paper`，含 `mol_features`、`smiles`、`is_dev` 和特征 metadata），然后在本目录执行：

```bash
python train_paper_decoder.py \
  --data-root /path/to/DATA_ROOT_PAPER \
  --out ./runs/PaperMorganSmilesDecoder \
  --epochs 100 --batch-size 128 --lr 1e-3 \
  --embedding-dim 256 --hidden-dim 512 --num-layers 2 \
  --max-length 160 --patience 12
```

输出 `best_decoder.pt`、`last_decoder.pt`、`decoder_config.json` 和 `history.json`。该训练会同时优化 `PaperMoleculeProjector` 与 GRU decoder。

随后训练 Paper B0/E0。**必须使用同一份 `rows_v2.npz`**：

```bash
python -m pamol_baseline.train \
  --data-root /path/to/DATA_ROOT_PAPER \
  --graph-root /path/to/GRAPH_ROOT \
  --molecule-representation paper \
  --paper-decoder-checkpoint ./runs/PaperMorganSmilesDecoder/best_decoder.pt \
  --out ./runs/B0_E0_Paper \
  --epochs 2000 --batch-size 64 --lr 1e-4
```

GAN 阶段会加载 decoder 训练好的 projector 并冻结它；训练集仅保留 decoder 训练清单中的分子。这样 GAN 生成的512维向量与后续 decoder 使用同一个固定映射。

### 4.3 Paper 分支采样与解码

```bash
python -m pamol_baseline.sample \
  --checkpoint ./runs/B0_E0_Paper/best.pt \
  --data-root /path/to/DATA_ROOT_PAPER \
  --graph-root /path/to/GRAPH_ROOT \
  --paper-decoder-checkpoint ./runs/PaperMorganSmilesDecoder/best_decoder.pt \
  --out ./runs/B0_E0_Paper_test \
  --batch-attempts 25600 --target-valid 100 --max-rounds 20
```

也可以单独解码已有的 `[N,512]` 生成特征：

```bash
python decode_paper_features.py \
  --decoder-checkpoint ./runs/PaperMorganSmilesDecoder/best_decoder.pt \
  --input ./generated_Fm.npy --out ./generated_smiles.json
```

`sample_fixed.py` 的 Paper 模式同样需要 `--paper-decoder-checkpoint`，并输出 `molecule_features_512d.npy` 与对齐的 `smiles.json`。

### 4.4 与 DDC 对照版的定位

- `paper` 分支：Morgan+五项理化性质 → 512 维投影 → 条件 GAN → **本整理包配套的 GRU decoder** → SMILES。这是按论文正文分子表示与配套补充 decoder 构建的可运行工程版本。
- `ddc` 分支：ChEMBL DDC 512 维 latent → 条件 GAN → **公开仓库的 DDC decoder** → SMILES。这是公开 GitHub 实现对照。
- 两个分支的表示、decoder、训练来源不同，结果分别报告，各自形成独立结果表。
- E1–E8、G1–G6 和交叉组合目前提供的完整 SMILES 评价链基于 DDC 分支；该组结果归属 DDC 对照实验，与 Paper 分支结果并列报告。

## 5. 论文细节公开范围与本代码的实现选择

下表列出论文提供的信息与本代码采用的对应工程选择：

| 项目 | 论文提供的信息 | 本代码的明确处理 |
|---|---|---|
| HGNN 隐藏维/激活/dropout | 给出两层超图卷积思想，未完整列出隐藏维和 dropout | 34→256→768，ReLU，第一层后 dropout=0.5 |
| 34维残基输入特征 | 说明 HGNN 输入节点特征矩阵，未列出34维字段 | 采用公开 `ProteinDataset.py` 的 8 DSSP + 3 数值 + 20 AA + 3 化学属性 |
| 超边权重 W | 只定义对角权重矩阵 | 单位权重 W=I |
| Morgan radius / bits | 未给具体数值 | radius=2、2048 bits，可由命令行修改并写入 metadata |
| 理化性质归一化 | 未说明是否归一化 | 补充 decoder 训练时仅对五项连续描述符做 train-only 标准化；Morgan bits 保持二值 |
| F_m 的512维映射 | 说明使用 MLP，未给层数和隐藏维度 | 两层 MLP：input→1024→512 + ReLU；1024为工程选择 |
| ProteinBERT 权重版本 | 指明预训练 ProteinBERT，并报告12层、隐藏层512、8头，最终表示768维 | 使用公开 TAPE `bert-base` checkpoint 输出残基级768维；论文没有给出具体 checkpoint/hash，且正文所列512隐藏维与768输出维的映射细节不完整 |
| MCF CNN/Pooling细节 | 给出 Conv、Pooling、Linear、MLP 关系 | 采用两层 kernel=5 Conv、MaxPool=2、8通道；具体通道和 MLP 隐层宽度属于工程选择 |
| 残基级 MCF 输出如何汇聚为 pocket F_p | 公式给出每行交互和最终512维，但未明确最后汇聚细节 | 对有效残基的512维 MCF 输出做 masked mean |
| Generator/D/SD 的隐藏层宽度 | 说明 Generator 为三层网络并给出双判别器损失，未完整列出全部隐藏层宽度 | Generator 与 D/SD 采用当前代码中明确列出的 MLP 宽度，记录为实现选择 |
| λ_gp、n_critic、Adam betas | 给出梯度惩罚项、Adam、lr=1e-4、batch=64、2000 epochs；未完整给出这些超参 | 当前默认 λ_gp=10、n_critic=5、betas=(0.5,0.999)，均在 config 中显式记录 |
| Decoder | 只说明存在 decoder | 本包配套 latent-conditioned GRU 作为补充工程实现；结构与配置见 `PAPER_DECODER_NOT_IN_ORIGINAL.md` |
| Dev split / checkpoint 选择 | 论文报告 train/test，没有给 dev 选择协议 | 从训练集按 pocket group 另留 dev，用于模型选择，不使用 test 调参 |

## 6. 蛋白质序列编码器的版本说明

论文 Section 2.2 指定预训练 ProteinBERT，并写明 12 层、隐藏层 512、8 个注意力头，最终得到每残基 768 维特征。当前代码采用公开仓库使用的 TAPE `ProteinBertModel.from_pretrained("bert-base")`，保留每个残基的输出并去除首尾特殊 token，落实“预训练 ProteinBERT + residue-level 768 维特征”的方法要求；具体 checkpoint、tokenizer 与投影配置以本仓库代码和配置为准。

## 7. 评价

`05_unified_evaluation` 的 SMILES 清洗、RDKit 性质、QVina2.1 等评价以真实 SMILES 为输入。DDC 分支经公开 DDC decoder 解码，Paper 分支经本包配套的 GRU decoder 解码；`sample.py` 的 DDC 模式输出 `.latent`，Paper 模式输出 `.smiles.json`，05 统一评价均可读取。两个 decoder 的训练来源和表示空间不同，结果分别报告。**Paper 分支的 512 维 `F_m` 由 Paper GRU decoder 解码；DDC decoder 对应 DDC latent 输入。**

## 8. MCF 资源开销说明

论文公式中的 `F_global = Linear(flatten(C_i))`，在 `d=768` 时对应 `Linear(768×768,768)`，约 4.53 亿权重参数（FP32 权重约 1.8 GB；训练梯度和 Adam 状态还会额外占用显存/内存）。本实现保留 full-rank 映射，对应论文公式。论文报告 batch size 64，实际硬件承载情况在目标机器上评估；显存不足时可将 `--batch-size` 降至 2 或 4。若尝试低秩近似等结构变体，应作为独立实验记录并对照完整 MCF 基线。

## 9. 当前验证范围

本代码包当前完成 Python 语法检查、单元测试与 CLI 参数解析检查。完整训练、DDC/TAPE 真实权重推理、SMILES 生成与 QVina docking 需在配置相应数据、权重和外接工具后运行；实验结论以实际运行产物为准。
