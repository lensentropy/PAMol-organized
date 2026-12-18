# HARDWARE_AUDIT — n50901

日期：2026-12-14  
来源：现场 `nvidia-smi`、`nvidia-smi topo -m`、`nproc`、`free -g`。

## GPU

| index | 型号 | 显存 | 现场状态 |
|---:|---|---:|---|
| 0 | RTX 5090 D v2 | 24,455 MiB | 空闲，用于 benchmark |
| 1 | RTX 5090 D v2 | 24,455 MiB | **其他用户进程占用 21,861 MiB**，未使用 |
| 2 | RTX 5090 D v2 | 24,455 MiB | 我方长训练 855 MiB |
| 3 | RTX 5090 D v2 | 24,455 MiB | 我方长训练 753 MiB |
| 4 | RTX 5090 D v2 | 24,455 MiB | 我方长训练 857 MiB |
| 5 | RTX 5090 D v2 | 24,455 MiB | 空闲，用于 benchmark |
| 6 | RTX 5090 D v2 | 24,455 MiB | 空闲，用于 benchmark |
| 7 | RTX 5090 D v2 | 24,455 MiB | 空闲，用于 benchmark |

- 总 GPU：8
- benchmark 实际使用：**4 张**（0,5,6,7）
- 8 卡测试不可做：GPU1 被其他用户占用；未杀死其他任务。
- CPU：128 cores；内存 503 GB。

## 结论

**本轮没有 8 张空闲卡，只有 4 张隔离可用。**  
所有 8 卡结论只能标为“未测”，不能估算冒充。
