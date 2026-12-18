# TRAINING_TIME_ESTIMATE

数据集 N 以 `rows_v2.npz` 的 53,268 行为准；**尚未核实** DataLoader/sampler 每 epoch 的实际样本数，以下按 53,268 计算，必须在上训练前再核对。

公式：

```text
steps_per_epoch = ceil(53268 / global_batch)
epoch_time = steps_per_epoch * median_step_time
total = epoch_time * 2000
```

## 实测配置

| 配置 | global batch | step(s) | steps/epoch | epoch(s) | 2000 epoch |
|---|---:|---:|---:|---:|---:|
| 1 GPU b64 FP32 | 64 | .22483 | 833 | 187.3 | **104.1 h = 4.34 d** |
| 1 GPU b32 FP32 | 32 | .10711 | 1665 | 178.3 | **99.1 h = 4.13 d** |
| 2 GPU b32 FP32 | 64 | .18328 | 833 | 152.7 | **84.8 h = 3.53 d** |
| 4 GPU b16 FP32 | 64 | .26146 | 833 | 217.8 | **121.0 h = 5.04 d** |
| 4 GPU b32 FP32 | 128 | .26528 | 417 | 110.6 | **61.4 h = 2.56 d** |

## 10% / 20% overhead

| 配置 | 2000ep +10% | +20% |
|---|---:|---:|
| 1 GPU b64 | 114.5 h | 124.9 h |
| 1 GPU b32 | 109.0 h | 118.9 h |
| 2 GPU b32 | 93.3 h | 101.8 h |
| 4 GPU b16 | 133.1 h | 145.2 h |
| 4 GPU b32 | 67.5 h | 73.7 h |

## GPU hours

| 配置 | GPU hours |
|---|---:|
| 1 GPU b64 | 104.1 |
| 2 GPU b32 | 169.6 |
| 4 GPU b16 | 484.0 |
| 4 GPU b32 | 245.6 |

## 8 GPU

**未测**，不能给实际 8 卡时间。GPU1 被其他用户占用，只有 4 张隔离可用。  
任何“8 卡约 X 小时”都只能是估算，不符合本任务要求，故不写。

## 结论

- 若严格按论文 global batch64，已测最快是 **2 GPU × batch32：3.53 天**（不含开销）。
- 4 GPU × batch32 更快（2.56 天）但 effective batch128，不是论文 batch64。
- 1 GPU 约 4.1–4.3 天。
- 这些是 **MCF-only + AdamW** 的实测时间，不含 G1/D/SD、数据加载、docking、验证；Full PAMol 会更慢。
- 不能把这个数字当成完整 PAMol 2000 epoch 的总时间。
