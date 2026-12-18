"""Per-step training ledger: loss terms, per-module grad norms, optimizer groups."""
from __future__ import annotations

import csv
from pathlib import Path
import torch


class TrainingLedger:
    FIELDS = ["step", "epoch", "loss", "lr", "grad_norm", "grad_pocket", "grad_mol",
              "grad_head", "grad_other", "encoder_delta_rel", "encoder_updated"]

    def __init__(self, path, model=None, encoder_prefix="pocket"):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS); self.w.writeheader()
        self.encoder_prefix = encoder_prefix
        self.init = None
        if model is not None:
            self.init = {k: v.detach().clone() for k, v in model.named_parameters() if k.startswith(encoder_prefix)}

    def _delta(self, model):
        if not self.init:
            return 0.0
        num = den = 0.0
        for k, v in model.named_parameters():
            if k in self.init:
                num += float(((v.detach() - self.init[k]) ** 2).sum())
                den += float((self.init[k] ** 2).sum())
        return (num ** 0.5) / (den ** 0.5 + 1e-12)

    def step(self, step, epoch, loss, model, lr=0.0):
        groups = {"pocket": 0.0, "mol": 0.0, "head": 0.0, "other": 0.0}
        total = 0.0
        for n, p in model.named_parameters():
            if p.grad is None:
                continue
            g = float(p.grad.detach().norm(2) ** 2)
            total += g
            key = "pocket" if n.startswith("pocket") else "mol" if n.startswith("mol") else "head" if n.startswith("head") else "other"
            groups[key] += g
        self.w.writerow({"step": step, "epoch": epoch, "loss": float(loss), "lr": lr,
                         "grad_norm": total ** 0.5, "grad_pocket": groups["pocket"] ** 0.5,
                         "grad_mol": groups["mol"] ** 0.5, "grad_head": groups["head"] ** 0.5,
                         "grad_other": groups["other"] ** 0.5,
                         "encoder_delta_rel": self._delta(model),
                         "encoder_updated": int(groups["pocket"] > 0)})
        self.f.flush()

    def close(self):
        self.f.close()
