# BATCH_SIZE_COMPARISON

## 单卡（PaperMCF only）

| batch | precision | samples/s | peak alloc |
|---:|---|---:|---:|
| 1 | FP32 | 18.03 | 13.55 |
| 2 | FP32 | 33.93 | 13.55 |
| 4 | FP32 | 63.84 | 13.55 |
| 8 | FP32 | 111.71 | 13.55 |
| 16 | FP32 | 184.18 | 13.55 |
| 32 | FP32 | **298.75** | 13.55 |
| 64 | FP32 | 284.65 | 15.47 |
| 32 | BF16 | 256.68 | 13.55 |
| 64 | BF16 | **325.45** | 13.81 |

## DDP（PaperMCF only）

| world | batch/GPU | global | precision | samples/s |
|---:|---:|---:|---|---:|
| 2 | 32 | 64 | FP32 | 349.73 |
| 4 | 8 | 32 | FP32 | 125.00 |
| 4 | 16 | 64 | FP32 | 244.74 |
| 4 | 32 | 128 | FP32 | **481.79** |

## 结论

- 单卡最佳 FP32：batch32；BF16：batch64。
- 论文全局 batch64 下，已测最佳是 **2 GPU × batch32**（349.73 samples/s）。
- 4 GPU 要跑到 481.79 需要 global128，不是论文 batch64；对论文 batch64，4 GPU 反而只有 244.74。
- 8 GPU 未测，不能给 8 卡 batch 结论。
