# SOFTWARE_AUDIT

日期：2026-12-14，n50901。

| 项 | 值 |
|---|---|
| Python | `/home/jiangtao/bwm-pamol/env5090/bin/python` |
| PyTorch | **2.11.0+cu128** |
| CUDA | 12.8 |
| cuDNN | 91900 |
| GPU capability | (12, 0) SM_120 |
| BF16 | supported=True |
| NCCL | 随 PyTorch 2.11 cu128 |
| GPU 数 | 8（torch.cuda.device_count()=8） |

实测通过：

- FP32 MCF forward/backward；
- BF16 autocast MCF forward/backward；
- 4 GPU NCCL init；
- 4 GPU DDP forward/backward/optimizer；
- 4 GPU all_reduce 256 MB。

未创建新环境；现有 `env5090` 与 SM_120/cu128 兼容。
