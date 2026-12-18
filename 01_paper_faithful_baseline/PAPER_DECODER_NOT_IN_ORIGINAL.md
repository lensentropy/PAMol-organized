# Paper Morgan+Physchem → SMILES Decoder：原文未提供的模块

## 来源核对结论

PAMol 原文在整体框架图/方法描述中提到 Decoder，但没有给出 Morgan Fingerprint + 五项理化性质的 512 维分子表示到 SMILES 的 decoder 网络结构、训练代码、训练目标细节或对应权重。公开 GitHub 仓库提供的是 DDC latent decoder；其输入为 DDC latent，不能用于解码 Morgan+physchem 分支的 `F_m`。

因此，本目录中的 Paper SMILES decoder 是为使论文正文分子表示分支具备可执行 SMILES 输出而增加的**补充性工程实现**，不是原文代码，也不是作者提供的 decoder。

## 本包新增实现

- `pamol_baseline/molecule_decoding/smiles_decoder.py`：Morgan+physchem 512维 latent 条件 GRU decoder。
- `train_paper_decoder.py`：projector 与 decoder 的 teacher-forcing 训练代码。
- `decode_paper_features.py`：对生成的 `[N,512]` `F_m` 特征进行 SMILES 解码。
- `pamol_baseline/molecule_decoding/checkpoint.py`：checkpoint 加载和 projector 一致性检查。

架构和训练配置是明确的工程选择：Morgan bits保持二值，五项描述符按训练分子统计量标准化；两层MLP（输入→1024→512，ReLU）投影到512维；两层GRU、256维 token embedding、512维 hidden；latent 同时初始化 hidden 并在每个 token 步拼接；teacher-forced token cross-entropy；按现有 pocket train/dev 拆分去重，移除 train/dev canonical SMILES 重叠；test 完全不参与 decoder 训练或验证。

## 训练顺序

1. 使用 `encode_molecules_paper.py` 生成 Morgan+五项描述符。
2. 使用 `assemble_rows.py --molecule-representation paper` 构建 `rows_v2.npz`。
3. 运行 `python train_paper_decoder.py --data-root DATA_ROOT --out RUN_DIR`。
4. 使用 `RUN_DIR/best_decoder.pt` 运行 Paper B0/E0：`pamol_baseline.train --molecule-representation paper --paper-decoder-checkpoint RUN_DIR/best_decoder.pt`。
5. 使用同一 decoder checkpoint 运行 `pamol_baseline.sample` 或 `decode_paper_features.py`。

GAN 训练加载并冻结 decoder 训练得到的 projector，只使用 decoder train 清单中的训练分子，使 GAN 生成向量与 decoder 的输入空间一致。

## 解释边界

Morgan fingerprint 是有限半径的分子子结构表示，存在碰撞；当前默认 `include_chirality=False`，不完整编码手性。因此该 decoder 学习的是从 `F_m` 到 canonical SMILES 的近似映射，不是数学上的一一逆变换。应独立报告 dev token CE、valid rate、canonical exact-match，以及后续生成分子的有效率和药物评价指标。不得把该补充模块称为“原文 decoder”或“官方 DDC decoder”。
