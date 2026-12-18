# MCF_MULTI_GPU

DDP，4 GPU（0,5,6,7），FP32，AdamW，相同 PaperMCF；每进程全模型复制。

| world | batch/GPU | global batch | step | global samples/s | peak alloc/GPU |
|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 32 | .10711 | 298.75 | 13.55 GB |
| 2 | 32 | 64 | .18328 | 349.73 | 16.25 GB |
| 4 | 8 | 32 | .25585 | 125.00 | 16.25 GB |
| 4 | 16 | 64 | .26146 | 244.74 | 16.25 GB |
| 4 | 32 | 128 | .26528 | **481.79** | 16.25 GB |

说明：

- 8 GPU 未测：GPU1 被其他用户占用 21.8GB，只有 4 张隔离可用；未杀他人任务。
- DDP 显存足够（每卡 16.25GB），不需要 FSDP2 才能装下。
- 4 GPU batch32 global128 最快 481.79 samples/s，但对应有效 batch128，不是论文 batch64。
- 若要求全局 batch64：2 GPU batch32（349.73 samples/s）最快；4 GPU batch16 只有 244.74。
- 扩展效率：
  - 1→2（global64 vs 32）：1.17×，58.5%；
  - 1→4（global128 vs 32，batch不匹配）：1.61×；按 batch64 对 batch64：244.74/298.75=0.82×（反而下降）。
- 跨 NUMA/无 NVLink 是主要通信瓶颈。
