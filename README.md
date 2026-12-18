# PAMol Reproduction & Module Ablation

本仓库将公开的 PAMol 代码、按论文方法重建的 B0/E0 基线、端到端编码器与生成器替换、交叉组合以及统一评价整理为独立模块。原始公开代码保存在 `00_original_official_code/` 作为只读参照，`01`–`05` 为重建与扩展实现，`90_historical_experiments/` 归档历史实验，`99_research_extension/` 收录独立研究扩展。

## 目录

| 目录 | 内容 | 主要产物 |
|---|---|---|
| `00_original_official_code/` | 原始公开代码副本、问题审计与 SHA256 清单 | 官方源码参照 |
| `01_paper_faithful_baseline/` | B0/E0 双分子表示分支：论文 Morgan+physchem 主方法版；公开 GitHub DDC latent 对照版 | B0/E0 checkpoint、E0 条件、生成特征向量与 SMILES |
| `02_encoder_replacements_e2e/` | E1–E8 端到端编码器替换 | E1–E8 checkpoint、dev 样本 |
| `03_generator_replacements_e2e/` | 固定 E0 条件下 G1–G6 端到端生成器训练 | G1–G6 checkpoint、dev 样本 |
| `04_cross_combinations/` | 基于 dev 选择 encoder/generator，再联合微调交叉组合 | selection manifest、cross checkpoint |
| `05_unified_evaluation/` | SMILES 清洗、QVina、指标与统一评价 | per-pocket、molecule、summary 结果 |
| `90_historical_experiments/` | 旧版 round8、round9–12、旧 baseline 与旧 controlled repro | 历史结果追溯 |
| `99_research_extension/` | BWM-PAMol / World Model 扩展实验 | 独立研究扩展 |

## 推荐执行顺序

### A. 原文代码与问题审计

建议优先阅读：

- `00_original_official_code/README.md`
- `00_original_official_code/ORIGINAL_CODE_ISSUES.md`
- `AUDIT_REPORT.md`（01–05 修订范围与验证记录）

`00_original_official_code/source/` 作为原始公开代码的只读参照保留，重建与修复实现位于 `01`–`05`。

### B. 训练论文设计基线 B0/E0

参照 `01_paper_faithful_baseline/README.md`：

1. 准备 train rows（`rows_v2.npz`）和 train hypergraph cache；test rows 在模型选定后生成。
2. 使用 `01_paper_faithful_baseline/pamol_baseline/preprocess_pdb.py`，从原始 PDB 与 DSSP 生成 34 维残基特征、真实 CA 坐标和论文正文空间超图缓存；准备 TAPE `ProteinBertModel` 权重。
3. 选择分子表示：`paper` 使用 Morgan Fingerprint + LogP/TPSA/MW/HBA/HBD，对应论文正文主分支；`ddc` 使用 raw ChEMBL DDC 512 维 latent，对应公开 GitHub 实现对照分支。两套表示分别编码、装配、训练和报告。
4. G1–G6 使用 `ddc` 分支训练完成后导出的 `conditions_e0_train.npy`。`paper` 分支的条件可用于该分支的研究与采样。

### C. E1–E8 编码器端到端替换

参照 `02_encoder_replacements_e2e/README.md`。E1–E8 的 SMILES 评价链基于 DDC 表示分支：B0 Generator 固定，替换编码器与 MCF 通过固定生成器接收端到端梯度，D/SD 继续训练；未替换的另一模态分支保持固定。该实现采用端到端训练，区别于旧版拟合 E0 Fp 的冻结特征蒸馏。

B0/E0、E1–E8、G1–G6 的主实验共用 `coord_ok=True` train/dev 子集，E4 的真实 CA 坐标条件与其余实验保持相同的数据覆盖范围。dev 采样记录 pocket fingerprint，选择脚本逐一核对 PDB 路径、key、group、train row hash 与坐标子集。最终 test 保留完整测试行，并单独报告 `coord_ok` 覆盖情况。

### D. G1–G6 生成器端到端替换

参照 `03_generator_replacements_e2e/README.md`。G1–G6 的 SMILES 评价链基于 DDC 表示分支：E0 条件固定，真实分子表示、数据划分、DDC 与评价协议固定；生成器及其对应训练目标端到端训练。

### E. dev 选择与交叉组合

参照 `04_cross_combinations/README.md`：

1. 所有 E 和 G 先在相同 dev pockets、相同尝试数和 seed 下评价。
2. `select_dev.py` 读取 `split=dev` 的 `meta.json` 与 `metrics/per_pocket.csv`。
3. 选出 encoder/generator 后，`train_cross.py` 默认在 train+dev 上联合微调。
4. 训练与 dev 选择代码读取 train/dev 数据；固定交叉组合 checkpoint 后，由 `sample_test.py` 加载 test split 做最终评价。

### F. 统一解码和评价

DDC 分支使用公开 DDC decoder，Paper Morgan+physchem 分支使用 `01` 新增的补充 GRU decoder。两种 SMILES 输出均进入 `05_unified_evaluation/`，报告中分别标注 decoder 来源。不同模块共用同一套 cleaner、QVina 参数、缓存逻辑与指标分母。

## 关键实验定义

### 原始基线

- B0：条件 MLP 生成器。
- E0：HGNN + TAPE ProteinBertModel + 论文公式版完整 MCF。
- B0/E0 支持两套独立的分子表示：论文正文 Morgan+physchem（默认主分支）与公开 GitHub DDC latent（对照分支）。
- DDC 分支使用公开 DDC decoder；Paper Morgan+physchem 分支使用本包提供的补充 GRU decoder，其结构与训练代码见 `01_paper_faithful_baseline/`，来源标注为工程补充实现。
- E1–E8、G1–G6 与交叉组合目前提供的完整 SMILES 评价链基于 DDC 分支。

### 编码器替换

- E1 GCN
- E2 GAT
- E3 GraphSAGE
- E4 EGNN
- E5 ESM-2
- E6 ProtT5
- E7 BiLSTM
- E8 Transformer Encoder

E1–E8 固定 B0 generator，替换 encoder + MCF 端到端训练，D/SD 继续训练；G1–G6 固定 E0 条件，生成器端到端训练。

### 生成器替换

- G1 Deep MLP
- G2 Residual MLP
- G3 Transformer Generator
- G4 Conditional VAE
- G5 Conditional DDPM
- G6 Conditional Flow Matching

固定 E0 的 512 维条件输入。G1–G3 使用 WGAN-GP + D/SD；G4–G6 使用各自的标准生成目标。不同生成范式使用不同的损失函数，结果表按训练目标分别解读。

### 交叉组合

- 根据 dev 评价选择表现较好的 encoder 和 generator。
- 交叉组合重新联合训练。
- test 不参与模块选择、超参选择或 early stopping，只用于最终评价。

## 方法与实现说明

1. **原文公开代码与论文方法描述存在差异。** 具体位置与影响见 `00_original_official_code/ORIGINAL_CODE_ISSUES.md`。
2. **分子表示提供两版代码。** `paper` 分支按论文 Section 2.4 使用 Morgan Fingerprint + LogP/TPSA/MW/HBA/HBD，并配套单独训练的 512 维投影与 GRU SMILES decoder；`ddc` 分支按公开 GitHub 仓库使用 ChEMBL DDC 512 维 latent 与官方 DDC decoder。Morgan+physchem 到 SMILES 的 decoder 由本包补充实现，其结构、训练配置和来源说明见 `01_paper_faithful_baseline/PAPER_DECODER_NOT_IN_ORIGINAL.md`。论文未指定的 Morgan 位数、半径与 512 维投影结构均作为显式工程选择记录在配置中。
3. **蛋白质端按论文正文组织。** 使用空间 CA 超边（严格小于 5 Å）、残基级 HGNN/ProteinBERT 表示、逐残基外积 MCF，再对 residue-level fused features 做 masked mean。公开代码额外的序列/特征超边保留为 `public_code` 模式，供源码对照使用。
4. **评价失败处理已修复。** 不同 SMILES 使用独立缓存；QVina 失败不记作 0 分；Lipinski 同时给出公开实现值与修正值。
5. **修订范围与验证。** `00` 保留原始公开源码用于审计与对照；`01` 提供论文 Morgan+physchem 与公开 DDC 两套分子表示，并新增 Paper Morgan+physchem→SMILES GRU decoder 的训练与解码代码；Paper 分支先训练 projector+decoder，再冻结 projector 训练 B0/E0；蛋白质端采用论文正文空间超图与残基级 MCF；E1–E8、G1–G6 与交叉组合以 DDC 分支作为完整 SMILES 对照链。当前验证覆盖 Python 语法检查、单元测试与 CLI 参数解析；完整训练、真实 SMILES 生成与 QVina 实验需准备下列外部资源后运行。

## 外部资源清单

完整实验需要另行准备：

- CrossDocked 原始 PDB/CSV
- DDC、TAPE、ESM2、ProtT5 预训练权重
- `fpscores.pkl.gz`
- 受体 PDBQT
- AutoDockTools、OpenBabel 运行环境
- QVina 2.1 二进制文件

各目录 README 给出了所需的文件结构、参数与运行命令。
