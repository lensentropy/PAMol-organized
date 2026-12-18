"""Throughput sweep for the training loop (requirement 7: batch size, mixed precision, caching).

Times 15 optimizer steps for each (batch, amp) combination on the real model, prints step time,
effective samples/s and peak VRAM, and samples GPU utilisation during the run.
"""
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch

import sys

sys.path.insert(0, "/root/autodl-tmp/work")
from models_paper_gan import PaperGanModel  # noqa: E402

W = Path("/root/autodl-tmp/work")
CFG = json.loads((W / "cfg_pilot.json").read_text())


def gpu_util(stop, out):
    import subprocess
    samples = []
    while not stop.is_set():
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True)
        try:
            samples.append(float(r.stdout.strip().split("\n")[0]))
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)
    out.append(np.mean(samples) if samples else -1)


def bench(batch, amp):
    cfg = dict(CFG)
    cfg.update(batch=batch, amp=amp, rows_per_epoch=batch * 15, n_critic=5)
    m = PaperGanModel(cfg)
    rng = np.random.default_rng(0)
    # warmup
    m.train_epoch(rng, 1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    stop, util = threading.Event(), []
    t = threading.Thread(target=gpu_util, args=(stop, util))
    t.start()
    t0 = time.time()
    stats = m.train_epoch(rng, 2)
    torch.cuda.synchronize()
    dt = time.time() - t0
    stop.set()
    t.join()

    steps = 15
    print(f"batch {batch:>3} amp={str(amp):<5} | {dt / steps * 1000:7.1f} ms/step | "
          f"{batch * steps / dt:7.1f} samples/s | peak {torch.cuda.max_memory_allocated()/1e9:5.2f} GB | "
          f"GPU {util[0]:5.1f}% | d {stats['d_loss']:.2f} g {stats['g_loss']:.2f}", flush=True)


for batch in (16, 32, 64):
    for amp in (False, True):
        try:
            bench(batch, amp)
        except Exception as exc:  # noqa: BLE001
            print(f"batch {batch} amp={amp} FAILED: {type(exc).__name__}: {str(exc)[:100]}", flush=True)
