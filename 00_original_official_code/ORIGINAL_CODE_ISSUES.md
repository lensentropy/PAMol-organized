# PAMol 原文公开代码问题审计

**审计对象：** `00_original_official_code/source/`（来自用户上传包中的 `00_official_pamol/`，原样保留）  
**论文：** *PAMol: Pocket-Aware Drug Design Method with Hypergraph Representation of Protein Pocket Structure and Feature Fusion*, IJCAI 2025.  
**审计口径：** `source/` 是只读原文源码档案，不对其进行任何修复。此处列出的 P0/P1 仅用于如实记录原文公开实现的问题及其准确位置，不计入本整理包 01–05 的新代码缺陷。对00只核对源码是否原样隔离、问题是否记录准确；所有新实现的缺陷单独在根目录 `AUDIT_REPORT.md` 和对应目录测试中管理。

## P0 — 原文源码中的高影响问题（仅记录，不要求修改00；不计入01–05缺陷）

| 编号 | 文件/位置 | 公开代码实际行为 | 影响 | 修正位置/策略 |
|---|---|---|---|---|
| P0-01 | `models/Generator.py`，`C_Generator.save/load` | 只保存/恢复 `self.model`，没有保存/恢复 `condition_MLE` | 重新加载后，768→512 条件投影层随机初始化；训练时条件映射丢失 | `01_paper_faithful_baseline/pamol_baseline/models.py` 将论文条件维度固定为512并纳入完整 checkpoint；旧发布权重只能按原样解释，不能声称恢复了完整条件生成器 |
| P0-02 | `models/Discriminator.py`，`C_Discriminator.save/load` | 只保存/恢复 `self.model`，没有保存/恢复 `condition_MLE` | 条件判别器的条件映射重载后随机初始化 | 新基线完整保存 `supervised_discriminator.state_dict()` |
| P0-03 | `runners/TrainModelRunner.py`，训练循环约 101、127–163 行 | 创建了 `optimizer_c_D`，但训练循环只调用 `optimizer_D.step()`，没有 `optimizer_c_D.step()` | 条件判别器没有被正常优化；论文中的两个判别器联合训练没有被完整执行 | 新基线分别更新 D 和 SD 两个优化器，并在 G 更新时冻结判别器参数 |
| P0-04 | `HGNN/ProteinDataset.py`，约 173–176 行 | 每个口袋都新建随机初始化 HGNN，直接前向提取特征；没有加载训练权重，也没有训练步骤 | 所谓 HGNN 结构特征不是已训练 HGNN 的表示 | 新基线在 GAN 训练中联合训练 HGNN；使用相同超图传播矩阵和两层 HGNN |
| P0-05 | `utils/crossfusion.py`，约 155–163 行 | `structure = seq.reshape(...)` 把读入的结构特征覆盖成序列特征；随后新建随机融合网络并直接推理 | 结构模态被覆盖，融合输出不是有效训练得到的跨模态表征 | 新基线独立读取结构/序列分支，使用论文单向完整外积 MCF，并通过 GAN 目标端到端训练 |
| P0-06 | `evaluate.py`，约 24–52 行 | `evaluate()` 使用未作为参数传入的全局 `pdb_path` 构造受体路径 | 评价某个 pocket 的分子时可能误用最后一次循环的受体，造成跨口袋错配 | `05_unified_evaluation/official_evaluate.py` 将当前 `pdb_path` 显式传入评分函数，逐 pocket 构造 receptor path |
| P0-07 | `evaluate.py` 约 49 行；`evaluation/docking_2.py` | 使用 `index = n % 100` 命名缓存文件，超过100个候选后索引重复；缓存文件可能被其他分子复用 | Vina 分数可能属于另一个 SMILES，Vina/HighAffinity 失真 | 新 docking 缓存按 receptor + canonical SMILES + 参数生成 SHA256 唯一键；`index` 不参与缓存键 |
| P0-08 | `evaluation/docking_2.py`，约 175–212 行 | QVina 无法解析时 `lowest_affinity = 0`；没有严格检查 QVina 进程返回码和输出文件 | 对接失败可能被误当作有效分数0，或污染 HighAffinity/分母 | 新 docking 失败抛出异常，评价表单独记录失败；不把0作为占位分数 |
| P0-09 | `evaluation/score_func.py` / 当前 `evaluation/metrics.py` | `rule_4 = (logp := MolLogP(mol) >= -2) & (logp <= 5)` 中 `logp` 实际是布尔值，上界判断失效 | Lipinski 五规则计数与预期定义不一致 | 新评价同时报告 `Lipinski_Official`（复现原实现）和 `Lipinski_Corrected`（真实区间 -2≤LogP≤5） |

## P1 — 原文源码中的可复现性/数据对齐问题（仅记录，不要求修改00；不计入01–05缺陷）

| 编号 | 文件/位置 | 公开代码实际行为 | 影响 | 修正/处理 |
|---|---|---|---|---|
| P1-01 | `utils/crossfusion.py`，默认参数 | 默认 `feature_fusion='concat'`；不是论文公式中的完整 MCF；网络随机初始化后直接用于推理 | 默认路径与论文 MCF 不一致 | 新基线默认使用 `PaperMCF`；公开代码保持原样并记录其默认路径 |
| P1-02 | `HGNN/hgnn_model/HGNN.py` | HGNN 使用 `Set2Set` pooling，输出维度为 768 | 与论文描述的平均池化不一致 | 新基线保留 residue-level HGNN 表示以执行逐残基 MCF，再对融合结果 masked-mean 汇聚；论文提到 average pooling 但未完全明确其与逐残基 MCF 的先后关系，该解释在01 README记录 |
| P1-03 | `utils/crossfusion.py` | 公开融合路径输出768维；论文 MCF 公式最终输出512维 | 条件维度及生成器接口与论文公式存在差异 | 新基线 MCF 输出512维；公开实现的768→512 `condition_MLE` 不作为论文公式的等价实现 |
| P1-04 | `encode.py` vs 论文分子表示段落 | 公开实现用预训练 ChEMBL DDC 将 SMILES 编码为512维 latent；论文文字描述 Morgan 指纹与理化性质融合 | 论文文字与公开实现的分子表示路径不完全一致 | 01提供两套分支：`paper` 按论文正文使用 Morgan Fingerprint + 五项理化性质；`ddc` 使用公开仓库 ChEMBL DDC 512维 latent，以保留现有解码链。论文没有提供 paper F_m→SMILES 的 decoder 结构或权重，不能把 DDC decoder 用于 Paper 分支 |
| P1-05 | `utils/proteins_seq_encode.py` | TAPE `ProteinBertModel.from_pretrained('bert-base')` 在模块级加载；推理时没有显式 `eval()` 和 `no_grad()` | Dropout/梯度状态可能影响特征确定性，模块导入有模型加载副作用 | 新基线缓存 TAPE ProteinBertModel residue-level 768维特征（去除首尾特殊token），推理 `eval()` + `no_grad()`，保存模型/Tokenizer 元信息 |
| P1-06 | `utils/prepare_data_pair.py`，约 18 行 | `os.path.join(pocket_path, row.iloc[0])` 将 CSV 文件路径当成目录 | 可能生成错误的 PDB/NPZ 路径 | 新数据准备必须使用独立的 PDB 根目录参数，并检查文件存在性 |
| P1-07 | `decode.py`，约 13 行 | 导入 `utils.crossdock.clean`，但公开源码目录中不存在 `utils/crossdock/clean.py` | 直接运行可能因缺少模块而失败 | 新评价将替代 MolCleaner 单独放在 `05_unified_evaluation/clean.py`，并明确它不是官方原文件 |
| P1-08 | `decode.py`，约 34–35、65–66 行 | `range(n // 256)` 丢弃不足256的尾批 | 非256整数倍的 latent 数量会少解码一部分 | 新解码器使用 `range(0, n, batch_size)`；官方采样批量25,600可被256整除，因此原始主采样批次不受该点影响 |
| P1-09 | `runners/TrainModelRunner.py`，约 120、245 行；`src/Sampler.py` | 多处无条件 `.cuda()` / `torch.cuda.FloatTensor` | CPU运行或部分设备配置失败 | 新代码按指定 device 创建张量；公开代码原样保留 |
| P1-10 | `runners/TrainModelRunner.py`，`condition_sample()` | `str.rstrip('.pdb')` 按字符集合剥除，不是移除`.pdb`后缀 | pocket 文件名可能被错误截断 | 新代码使用 `Path.with_suffix('')` |
| P1-11 | `runners/SampleModelRunner.py:25`，`SampleModelRunner.run()` | 单独调用 `torch.no_grad()` 而没有 `with torch.no_grad():` 上下文 | 并未真正关闭 autograd | 新采样代码使用完整 `with torch.no_grad()` |
| P1-12 | `run.py` | CLI 默认学习率为2e-4，帮助文字写0.0001；论文/方法设定与公开默认参数不一致 | 直接按默认运行与按论文超参运行不是同一实验 | 新基线默认1e-4，并在run_config.json中记录所有参数 |
| P1-13 | `autoencoder/autoencoder.py` | 导入时执行全局 `model = load_model()`，依赖未包含的 DDC 权重目录 | 导入会触发模型加载；源码包本身无法独立运行 | 新代码延迟加载 DDC，并要求显式传入权重目录 |
| P1-14 | `evaluation/sascorer.py` | 依赖 `fpscores.pkl.gz`，该文件不在公开源码目录中 | 缺文件时 SA 评价无法运行 | 新评价显式要求 `--fpscores` 或 `PAMOL_FPSCORES`，不伪造 SA 值 |
| P1-15 | `HGNN/ProteinDataset.py`，约 123–138、168–176 行 | 公开代码把34维 residue feature 与 pocket-size-dependent `structure_matrix` 横向拼接作为 HGNN 输入，导致每个 pocket 的输入维度随残基数变化；且每个 pocket 单独新建 HGNN | 无法形成跨 pocket 共享、可训练的统一 HGNN 编码器；与新基线固定34维节点特征输入不同 | 新基线将34维残基属性作为节点特征 X，空间/序列/特征超边进入 H→G；这是为共享训练所做的明确规范化，不能宣称与发布版 `fts` 拼接完全相同 |

## 原文论文与公开代码的关键差异

1. **蛋白质结构编码：** 论文方法描述为 HGNN 编码与平均池化，同时 MCF 公式要求逐残基的 `h_i`/`s_i`；公开实现使用 Set2Set，且 `ProteinDataset.py` 每个 pocket 新建随机 HGNN，没有训练/加载权重。新基线保留 residue-level HGNN 表示以执行逐残基 MCF，再对融合结果 masked-mean 汇聚；论文未完全说明平均池化的精确位置，见01 README。公开实现还将34维 residue features 与随 pocket 残基数变化的 `structure_matrix` 拼接；新基线将34维残基属性固定为节点特征，超边结构由 G 单独表达，以形成跨 pocket 可训练编码器。
2. **跨模态融合：** 论文 MCF 包括结构/序列投影、外积交叉矩阵、局部卷积/全局映射、Hadamard 分支和512维输出；公开 `crossfusion.py` 的默认路径是随机初始化 concat MLP，代码还有结构特征覆盖错误。
3. **分子表示：** 论文文字部分描述 Morgan 指纹及理化性质融合；公开 `encode.py` 使用预训练 ChEMBL DDC latent，训练/采样/解码均依赖512维 DDC latent。01提供两版代码：Paper 分支按论文正文使用 Morgan Fingerprint + 五项理化性质；DDC 分支保留公开 DDC 表示/解码对照。Paper 分支缺少论文公开的逆解码器，因此当前不进行 SMILES 解码和分子级评价。
4. **条件维度：** 论文 MCF 输出512维；公开 `crossfusion.py` 输出768维，再由 `C_Generator.condition_MLE` 压缩到512维。
5. **判别器训练：** 论文设计两个判别器；公开训练循环没有执行条件判别器优化器的 `step()`。
6. **评价：** 公开 `evaluate.py` 的 HighAffinity 计算被注释；新评价按论文定义补充 `Vina_generated < mean(Vina_reference)`，并将其标记为论文定义补充指标，而非公开 evaluate.py 实际执行指标。

## 重要使用说明

- 不要直接用公开 `evaluate.py` 的结果作为无误差的金标准。
- `01_paper_faithful_baseline/` 是按论文方法意图修复后的可训练基线，不是对公开源码的逐字逐行复制。
- `02_encoder_replacements_e2e/` 与 `03_generator_replacements_e2e/` 是新的端到端替换训练链，不能与旧版冻结特征蒸馏结果混用。
- 数据、DDC 权重、ProteinBERT 权重、fpscores、受体 PDBQT、AutoDockTools 和 QVina 不包含在本代码包内，必须按 README 准备。
