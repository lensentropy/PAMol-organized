# F0_8x5090_Benchmark — 结论

日期：2026-12-14。所有数字来自 n50901 现场运行；未测项明确写“未测”。

## 十个问题

1. **8×5090 能否完成完整 PaperMCF 训练？**  
   本轮**实际隔离可用 4 张卡**：GPU1 被其他用户占用 21.8GB。  
   PaperMCF 单卡可训练（batch≤64），4 卡 DDP 可训练；8 卡扩展未测，以下结论基于单卡与 4 卡实测。  
   按实测 4 卡 MCF-only 约 2.6–5 天/2000ep；完整 PAMol（G1/D/SD）会更久。

2. **DDP 和 FSDP2 哪个更适合？**  
   在本机 24GB 卡上，**DDP 已经装得下**（每卡 16.25GB，batch32），无需 FSDP2。  
   FSDP2 尚未测试；8 卡/更大 batch 或显存受限时再评估 FSDP2。

3. **Batch size 1/2/4/8 哪个最合适？**  
   单卡：batch32 FP32 吞吐最高（298.75 samples/s）；batch64 BF16 325.45。  
   论文 global batch64：已测最佳是 **2 GPU × batch32（349.73 samples/s）**。  
   4 GPU 在 global128 下达到 481.79 samples/s；论文 global64 的实测最佳为 2 GPU × batch32。

4. **BF16 是否稳定？**  
   BF16 autocast 前向/反向通过，无 NaN/Inf；单卡 batch64 325.45 samples/s，peak 13.81GB。  
   未做 BF16 完整 GAN 稳定性测试。

5. **真实 samples/s？**  
   单卡 FP32 最高 298.75；BF16 325.45；  
   2 卡 global64 349.73；4 卡 global128 481.79。  
   都是 **PaperMCF-only**，不含 G1/D/SD/数据加载。

6. **8 卡相对 1 卡扩展效率？**  
   **未测**。4 卡 global128 vs 1 卡 global32 = 1.61×；  
   论文 global64 下 2 卡 349.73 vs 1 卡 b64 284.65 = 1.23×；4 卡 b16 244.74，反而下降。

7. **2000 epoch 实际需要多久？**  
   按 N=53,268、MCF-only：
   - 1 GPU b64：104.1 h（4.34 d）；
   - 2 GPU b32 global64：84.8 h（3.53 d）；
   - 4 GPU b16 global64：121.0 h（5.04 d）；
   - 4 GPU b32 global128：61.4 h（2.56 d）。
   该估算覆盖 PaperMCF-only；完整 PAMol 还包括 GAN、数据加载与验证。

8. **瓶颈在哪？**  
   ① 676M 参数 + AdamW 固定约 13.5GB/卡；② 无 NVLink、跨 NUMA，DDP 梯度 all_reduce 2.7GB；③ optimizer 固定 0.047s/step；④ 数据加载未测。  
   瓶颈同时涉及显存容量、梯度通信、优化器开销与数据加载。

9. **是否需要 H100/H200？**  
   若要 **8 卡且 global batch 更大/Full PAMol 2000ep**，建议 H100/H200（80/141GB HBM + NVLink）。  
   若只跑 MCF-only，本机 5090 已能跑；是否升级取决于是否接受 3–5 天 MCF-only 和更久的完整 GAN。

10. **建议多少张卡？**  
    在无 NVLink 的 5090 上，**2 卡 × batch32 是论文 batch64 的实测最佳**；4 卡适合更大 global batch，不适合严格 batch64。  
    要稳定 8 卡扩展，建议 **8×H100/H200 + NVLink**，；8×5090 PCIe 的扩展受互联与显存容量限制。

## 关键文件

- HARDWARE_AUDIT.md
- SOFTWARE_AUDIT.md
- GPU_TOPOLOGY.md
- NCCL_BENCHMARK.md
- MCF_SINGLE_GPU.md
- MCF_MULTI_GPU.md
- FULL_PAMOL_SMOKE.md
- BATCH_SIZE_COMPARISON.md
- THROUGHPUT_REPORT.md
- TRAINING_TIME_ESTIMATE.md
- benchmark_results.json

## 测试覆盖范围

- 8 GPU 未测（GPU1 被其他用户占用；未杀他人任务）。
- FSDP2、Tensor Parallel 未测；DDP 已能装下。
- Full PAMol 已完成 4 样本 smoke；1000 样本吞吐未测。
- 数据加载、checkpoint、evaluation 时间未单独测。
