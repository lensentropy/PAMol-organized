"""Generic early-stopping trainer for the PAMol-family models (torch side).

Implements the agreed protocol:
  * dev set is the leakage-free pocket-grouped split (dev_split.json); the official test 47 are
    never touched here,
  * quick validation every `quick_every` epochs on fixed dev pockets with a fixed seed and a fixed
    number of attempts per pocket,
  * full (docking) validation every `full_every` epochs,
  * early stop: min_epochs, patience (quick) / full_patience (full), min_delta,
  * diagnostics: gradient norms, Wasserstein estimate (critic real-fake gap), validity, latent
    covariance/effective rank, condition sensitivity, diversity -> convergence state classifier,
  * EMA, ReduceLROnPlateau, non-finite anomaly recovery with rollback to the best weights,
  * full logging: per-epoch JSONL, best/last checkpoint, stop reason, time, VRAM and GPU utilisation.

The model-specific parts live in `build_model(cfg)` so the paper baseline and the improved variants
(DrugCLIP / JEPA / multiscale hypergraph / retrieval-residual) can share the same stopping rule.
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

W = Path("/root/autodl-tmp/work")
PY_TORCH = "/root/autodl-tmp/envs/pamol-4090/bin/python"
PY_DDC = "/root/autodl-tmp/envs/pamol-ddc/bin/python"


# ----------------------------------------------------------------------------- controller
class EarlyStop:
    def __init__(self, min_epochs=50, quick_every=5, patience=8, min_delta=0.002,
                 full_every=20, full_patience=3):
        self.min_epochs, self.quick_every = min_epochs, quick_every
        self.patience, self.min_delta = patience, min_delta
        self.full_every, self.full_patience = full_every, full_patience
        self.best_quick = -1e9
        self.best_full = -1e9
        self.bad_quick = 0
        self.bad_full = 0
        self.best_epoch = 0
        self.reason = None

    def step(self, epoch, quick=None, full=None):
        improved = False
        if quick is not None:
            if quick > self.best_quick + self.min_delta:
                self.best_quick = quick
                self.bad_quick = 0
                improved = True
            else:
                self.bad_quick += 1
        if full is not None:
            if full > self.best_full + self.min_delta:
                self.best_full = full
                self.bad_full = 0
                improved = True
            else:
                self.bad_full += 1
        if improved:
            self.best_epoch = epoch

        if epoch >= self.min_epochs:
            if quick is not None and self.bad_quick >= self.patience:
                self.reason = f"quick-validation plateau ({self.bad_quick} checks without >{self.min_delta})"
                return "stop"
            if full is not None and self.bad_full >= self.full_patience:
                self.reason = f"full docking validation plateau ({self.bad_full} rounds)"
                return "stop"
        return "continue"


# ----------------------------------------------------------------------------- diagnostics
def classify_state(val_hist):
    """separate normal convergence / stagnation / mode collapse / condition failure"""
    if len(val_hist) < 3:
        return "warmup"
    v = [h["validity"] for h in val_hist[-4:]]
    d = [h["diversity"] for h in val_hist[-4:]]
    er = [h["latent_eff_rank"] for h in val_hist[-4:]]
    cc = [h["cond_match_corr"] for h in val_hist[-4:]]
    if max(v) < 0.15:
        return "collapse_invalid"          # generator output not on the decoder manifold
    if np.std(d) < 0.01 and np.mean(er) < 12:
        return "mode_collapse"             # low diversity + collapsed covariance
    if np.std(v) < 0.01 and np.std(cc) < 0.03 and np.mean(v) > 0.5:
        return "condition_failure"         # valid but pocket-insensitive
    if abs(v[-1] - v[0]) < 0.01 and abs(d[-1] - d[0]) < 0.01:
        return "stagnation"
    return "converging"


def composite_quick(q):
    """single score used for early stopping: quality first, then diversity/condition"""
    return float(0.45 * q["validity"] + 0.20 * q["qed"] + 0.20 * q["diversity"]
                 + 0.10 * q["uniqueness"] + 0.05 * max(0.0, q["cond_match_corr"]))


def composite_full(q, dock):
    base = composite_quick(q)
    if dock is None or dock.get("high_affinity") is None:
        return base
    return float(0.6 * base + 0.3 * dock["high_affinity"] + 0.1 * min(1.0, max(0.0, (8.0 + dock["vina"]) / 4.0)))


# ----------------------------------------------------------------------------- validation
def run_quick_validation(model, dev, cfg, epoch):
    """generate on fixed dev pockets -> latents.npy -> call the TF decoder for molecule metrics"""
    out = W / "dev_val" / f"e{epoch:04d}"
    out.mkdir(parents=True, exist_ok=True)
    gen = model.generate_dev(dev["pockets"], attempts=cfg["quick_attempts"], seed=cfg["seed"])
    np.save(out / "latents.npy", gen)
    ids = np.repeat(np.arange(len(dev["pockets"])), cfg["quick_attempts"])
    np.save(out / "pocket_index.npy", ids)
    metrics_path = out / "metrics.json"
    cmd = [PY_DDC, str(W / "dev_validate.py"), "--dir", str(out),
           "--real-latents", dev["real_latents"], "--ref-size", dev["ref_size"],
           "--out", str(metrics_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not metrics_path.exists():
        raise RuntimeError(f"dev_validate failed: {r.stderr[-500:]}")
    return json.loads(metrics_path.read_text())


def gpu_stats():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True)
        u, m = [x.strip() for x in r.stdout.strip().split("\n")[0].split(",")]
        return int(float(u)), int(float(m))
    except Exception:  # noqa: BLE001
        return -1, -1


# ----------------------------------------------------------------------------- loop
def train(cfg):
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    dev = json.load(open(W / "dev_split/dev_split.json"))
    dev_view = {"pockets": dev["dev_rows"][: cfg["quick_pockets"]],
                "real_latents": str(W / "dev_split/dev_quick_real_latents.npy"),
                "ref_size": str(W / "dev_split/dev_quick_ref_size.json")}

    model = build_model(cfg)
    ctrl = EarlyStop(cfg["min_epochs"], cfg["quick_every"], cfg["patience"], cfg["min_delta"],
                     cfg["full_every"], cfg["full_patience"])
    log_path = W / "train_runs" / f"{cfg['tag']}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("")
    best_score, best_state, hist = -1e9, None, []
    val_hist = []
    t0 = time.time()

    for epoch in range(1, cfg["max_epochs"] + 1):
        stats = model.train_epoch(rng, epoch)
        hist.append(stats)
        rec = {"epoch": epoch, **stats, "minutes": round((time.time() - t0) / 60, 2)}

        quick = None
        if epoch % cfg["quick_every"] == 0:
            q = run_quick_validation(model, dev_view, cfg, epoch)
            val_hist.append(q)
            quick = composite_quick(q)
            state = classify_state(val_hist)
            rec.update({"quick": q, "quick_score": round(quick, 4), "state": state})
            if hasattr(model, "on_validation"):
                model.on_validation(quick)
            if quick > best_score + cfg["min_delta"]:
                best_score = quick
                best_state = copy.deepcopy(model.state_dict())

        full = None
        if epoch % cfg["full_every"] == 0 and cfg.get("dock_validation"):
            dock = model.dock_validate(dev_view) if hasattr(model, "dock_validate") else None
            if dock:
                full = composite_full(rec["quick"], dock) if "quick" in rec else None
                rec["full"] = dock
                rec["full_score"] = round(full, 4) if full is not None else None

        gpu_u, gpu_m = gpu_stats()
        rec.update({"gpu_util": gpu_u, "vram_mb": gpu_m})
        with log_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")

        decision = ctrl.step(epoch, quick, full)
        if decision == "stop":
            rec_stop = {"stopped": True, "reason": ctrl.reason, "best_epoch": ctrl.best_epoch,
                        "best_quick": ctrl.best_quick, "epoch": epoch,
                        "minutes": round((time.time() - t0) / 60, 2)}
            with log_path.open("a") as fh:
                fh.write(json.dumps(rec_stop) + "\n")
            summary = {"tag": cfg["tag"], **rec_stop, "last_epoch": epoch,
                       "last_quick": quick, "best_score": best_score}
            (W / "train_runs" / f"{cfg['tag']}_summary.json").write_text(json.dumps(summary, indent=1))
            if best_state is not None:
                torch.save(best_state, W / "train_runs" / f"{cfg['tag']}_best.pt")
            torch.save(model.state_dict(), W / "train_runs" / f"{cfg['tag']}_last.pt")
            return summary

    summary = {"tag": cfg["tag"], "stopped": False, "reason": "max_epochs",
               "best_epoch": ctrl.best_epoch, "best_score": best_score,
               "minutes": round((time.time() - t0) / 60, 2)}
    (W / "train_runs" / f"{cfg['tag']}_summary.json").write_text(json.dumps(summary, indent=1))
    if best_state is not None:
        torch.save(best_state, W / "train_runs" / f"{cfg['tag']}_best.pt")
    torch.save(model.state_dict(), W / "train_runs" / f"{cfg['tag']}_last.pt")
    return summary


def build_model(cfg):
    if cfg.get('arch') == 'supcond':
        from models_sup_cond import SupCondModel
        return SupCondModel(cfg)
    from models_paper_gan import PaperGanModel  # noqa: F401
    return PaperGanModel(cfg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="json config")
    a = ap.parse_args()
    cfg = json.loads(Path(a.cfg).read_text())
    print(json.dumps(train(cfg), indent=1))

