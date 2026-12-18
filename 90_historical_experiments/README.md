# Historical experiments archive

本目录归档开发过程中的历史实验，供复查旧结果、配置与实现演进：

- `01_baseline_reproduction/`：旧版 Flow/Gaussian/Point 等实验。
- `02_round8_modulelab/`：旧 round8 模块实验。
- `03_round9_12/`：旧 round9–12 研究实验。
- `04_controlled_repro_v1/`：旧 controlled reproduction，包括冻结 MCF + 特征蒸馏的 encoder 训练版本。

新实验入口位于 `01`–`04`。历史目录保留各自的训练设置、latent 标准化、MCF 实现和评价协议；复现某条历史结果时，按对应目录的代码与配置运行，并在结果中标明实验版本。
