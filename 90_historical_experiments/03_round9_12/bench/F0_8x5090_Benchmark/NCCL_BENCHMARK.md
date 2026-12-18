# NCCL_BENCHMARK

脚本：`bench_nccl.py`；4 GPU（0,5,6,7）；tensor 256 MB FP32；20 次 all_reduce。

| 项 | 值 |
|---|---:|
| world_size | 4 |
| tensor | 256 MB |
| all_reduce/step | **0.01880 s** |
| algorithm bandwidth | **19.95 GB/s** |

说明：

- 这是 256 MB 大消息 all_reduce 的 NVLink/PCIe 混合结果；
- 跨 NUMA（GPU0 vs GPU5–7），没有 NVLink；
- 实际 DDP 梯度 2.7GB，通信更大，step 受通信影响明显；
- 8 GPU 未测（GPU1 被其他用户占用）。
