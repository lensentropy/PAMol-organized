# GPU_TOPOLOGY

来源：`nvidia-smi topo -m`（2026-12-14）。

- GPU0/1/2 属同一 NUMA node（CPU 0–31,64–95）；
- GPU3/4/5/6/7 属另一 NUMA node（CPU 32–63,96–127）；
- GPU0↔2 = NODE；GPU3–7 同 node；
- 跨 node = SYS；
- **没有 NVLink**；GPU 间通过 PCIe + host bridge；
- GPU4/5 与 NIC0/1 为 PHB/PIX。

Benchmark 使用 GPU0,5,6,7：GPU0 在 NUMA0，GPU5–7 在 NUMA1，跨 NUMA 通信。  
这解释了 DDP 扩展效率有限。
