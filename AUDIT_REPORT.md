# PAMol 整理包修订审计报告

## 1. 本次修订范围

本次在既有整理包上增加 Morgan+physchem→SMILES 的训练与解码链。00 原文源码保持只读；新增 decoder 仅放在01，不写入00。

## 2. 00 原文公开代码

- `00_original_official_code/source/` 不修改原文已有 bug。
- 原文 bug 只在 `README.md` 与 `ORIGINAL_CODE_ISSUES.md` 记录。
- `SOURCE_SHA256SUMS.txt` 用于复核原始文件完整性。
- 原文 bug 不计入01–05新代码缺陷。

## 3. 01 B0/E0 分子表示双分支

| 分支 | 分子表示 | 解码器 | 来源说明 |
|---|---|---|---|
| Paper | Morgan Fingerprint + LogP/TPSA/MW/HBA/HBD，经 MLP 投影到512维 `F_m` | 本包新增的 latent-conditioned GRU | 分子表示依据论文正文；decoder 是补充工程实现，原文未提供 |
| DDC | ChEMBL DDC raw 512维 latent | 公开 DDC decoder | 公开 GitHub 实现对照，不等于论文正文 Morgan 表示 |

论文没有指定 Morgan radius/bit length，也没有给出 MLP 的具体隐藏层结构。本代码采用 radius=2、2048 bits、`MLP(2053→1024→512)+ReLU`，并在 metadata/README 标记为工程选择。五项连续描述符按 decoder train molecules 的统计量标准化，Morgan bits保持二值。

## 4. 新增 Paper SMILES Decoder（原文没有）

**原始 PAMol 论文和公开 GitHub 仓库均未提供 Morgan+五项理化性质512维表示到SMILES的 decoder 网络结构、训练代码、训练目标细节或对应权重。** 公开仓库提供的 DDC decoder 只接受 DDC latent，不能直接解码 Paper `F_m`。

本包新增：

- `01_paper_faithful_baseline/pamol_baseline/molecule_decoding/smiles_decoder.py`：512维 latent 条件自回归 GRU decoder。
- `01_paper_faithful_baseline/train_paper_decoder.py`：projector + decoder 训练代码。
- `01_paper_faithful_baseline/decode_paper_features.py`：512维 Paper `F_m` 特征解码工具。
- `01_paper_faithful_baseline/pamol_baseline/molecule_decoding/checkpoint.py`：checkpoint加载及 projector 权重一致性校验。
- `01_paper_faithful_baseline/PAPER_DECODER_NOT_IN_ORIGINAL.md`：来源、训练和边界说明。

补充 decoder 采用两层 MLP projector（输入→1024→512、ReLU）与两层 GRU（token embedding 256、hidden 512）；`F_m` 同时初始化 GRU hidden 并在每个 token 步与 token embedding 拼接；训练目标为 teacher-forced token cross-entropy。五项连续描述符按 decoder train molecules 的统计量标准化，Morgan bits保持二值。这些结构和超参数均是工程选择，不是论文或官方仓库提供的配置。

训练只使用 `rows_v2.npz` 的既有 train/dev split：canonical SMILES 去重，train/dev exact-SMILES overlap 从 decoder train 剔除，dev 仅用于 decoder 验证，test 不读取。若无足够的非重叠 train/dev 分子，脚本报错，不从 test 借数据。

先运行 `train_paper_decoder.py` 联合训练 projector 和 decoder；随后 Paper B0/E0 加载 projector 并冻结它，只用 decoder train 清单中的分子训练 GAN。这样 GAN 的512维输出与 decoder 的输入空间保持一致。Paper 采样通过新增 GRU decoder 输出 SMILES。Morgan 指纹有限半径和默认不含手性，故该 decoder 是近似映射，不保证一一逆变换；必须报告 decoder 的 dev token CE、valid rate 和 canonical exact-match。

## 5. 蛋白质端按论文正文修订

- 默认超图为论文 Sec.2.1 的空间 CA 超边：`D_ij < 5 Å`，不包含 `i=j`；论文未指定权重数值，采用单位边权 `W=I`。
- 公开代码的序列窗口边和特征相似度边保留为 `--hypergraph-mode public_code`，不作为论文正文默认。
- ProteinBERT 输出 residue-level `[L_i,768]`，去除首尾特殊 token；HGNN保留 residue-level `[B,N,768]`。
- MCF 对齐每个残基的结构/序列特征，构造逐残基外积，计算 local/global/Hadamard 分支，再 masked-mean 得到 pocket 512维条件。论文同时提及 HGNN average pooling 与 residue-level MCF；当前实现选择在 MCF 后聚合，并在01 README披露这一解释。
- full-rank global Linear 对应 `768×768→768`，约4.53亿参数，FP32权重约1.8GB；未进行真实训练以验证显存可行性。

## 6. 02–04 替换实验兼容边界

- E1–E8、G1–G6 和交叉组合当前完整 SMILES 评价链仍以 DDC latent 为基线。
- Paper B0/E0 现在有补充 decoder，但尚未把 E1–E8、G1–G6 全部迁移到 Paper Morgan+physchem 表示空间。因此不能将 DDC 替换实验标注为 Paper 分子表示上的端到端消融。
- 两个分子表示分支的结果分开报告，不混合成一张主结果表。

## 7. 静态验证边界

本次只进行 Python 语法检查、单元测试和 CLI 参数解析检查；未运行真实 decoder 训练、B0/E0训练、真实 SMILES生成、QVina docking 或完整 CrossDocked 实验。代码测试通过不代表 decoder 已取得有效重建率，也不代表完整复现成功。

## 8. 运行依赖与缺失资源

压缩包不包含 CrossDocked 原始 PDB/CSV、DDC/TAPE/ESM2/ProtT5 预训练权重、`fpscores.pkl.gz`、受体 PDBQT、AutoDockTools、OpenBabel运行环境和 QVina2.1 二进制文件。用户需按01–05各 README 配置外部资源。
