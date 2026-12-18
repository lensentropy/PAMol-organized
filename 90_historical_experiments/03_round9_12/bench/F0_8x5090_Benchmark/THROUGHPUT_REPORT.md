# THROUGHPUT_REPORT

稳定阶段（warmup 后）实测，非理论 FLOPs。

## 单卡 PaperMCF

- FP32 最佳：batch32，**298.75 samples/s**，step **0.1071s**；
- BF16 最佳：batch64，**325.45 samples/s**，step **0.1965s**；
- optimizer 固定 **0.0469s/step**；
- forward/backward 随 batch 增长，batch64 时 forward .0697、backward .1082；
- 峰值 reserved 最高 18.92GB（b64）。

## DDP PaperMCF

- 2 GPU × batch32（global64）：**349.73 samples/s**，step .1833s；
- 4 GPU × batch32（global128）：**481.79 samples/s**，step .2653s；
- 4 GPU × batch16（global64）：244.74 samples/s，step .2615s；
- NCCL 256MB all_reduce：0.0188s，19.95GB/s。

## 瓶颈

1. **参数/优化器显存**：每卡约 13.5GB 固定（676M 参数 + AdamW），batch 增大只增加少量 activation；
2. **通信**：4 卡跨 NUMA、无 NVLink；DDP 每步 all_reduce 2.7GB 梯度；
3. **优化器**：0.0469s/step，batch32 时占 step 44%；
4. 数据加载未单独测（本 benchmark 用合成 h/s）；Full PAMol smoke 用真实数据但只 4 样本。

## 不能说的

- 不能把 481.79 samples/s 当论文 batch64 的吞吐；它对应 global128；
- 不能把 8 卡吞吐用 4 卡线性外推；
- 不能把单卡 forward .003s 当完整 step。
