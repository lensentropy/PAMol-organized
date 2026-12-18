# FULL_PAMOL_SMOKE — 真实数据 T3

脚本：`smoke_full_pamol.py`；GPU5；4 个真实训练样本（rows 0–3）。

组件：

- HGNN768；
- **PaperMCF (F0, 676M)**；
- G1 condition generator；
- D 无监督判别器；
- SD 条件判别器；
- 一次 D/SD 更新 + 一次 G/HGNN/MCF 更新。

| 检查 | 结果 |
|---|---|
| MCF 输出 | [4,512] |
| D loss | −0.00432 |
| G loss | −0.01239 |
| MCF gradient non-zero | ✅ |
| MCF grad finite | ✅ |
| MCF output finite | ✅ |
| 峰值显存 | **7.81 GB** |
| OOM | 无 |
| NCCL hang | 无（单卡 smoke） |

说明：

- MCF 参数确实收到非零梯度（conv/linear norms >0）；
- G1、D、SD 均执行了 optimizer step；
- 这是**短程集成 smoke**，不是 1000 样本吞吐测试；
- 单卡 batch4，未使用 AdamW 状态（smoke 用 SGD 控显存）。
