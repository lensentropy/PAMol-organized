"""Scrape the actual training parameters from checkpoints, configs, logs and script defaults."""
import ast
import json
from pathlib import Path

import torch

W = Path("/root/autodl-tmp/work")
out = {"checkpoints": {}, "configs": {}, "runs": {}, "script_defaults": {}, "model_sizes": {}}

# ---------------- 1. checkpoints store their own args ----------------
for d in ("gan_scratch", "gan_paper", "cond_paper", "train_runs"):
    p = W / d
    if not p.exists():
        continue
    for f in sorted(p.glob("*.pt")):
        try:
            ck = torch.load(f, map_location="cpu", weights_only=False)
        except Exception as exc:  # noqa: BLE001
            out["checkpoints"][f"{d}/{f.name}"] = f"load_failed: {type(exc).__name__}"
            continue
        if not isinstance(ck, dict):
            out["checkpoints"][f"{d}/{f.name}"] = "not_a_dict"
            continue
        rec = {"keys": list(ck)[:8]}
        if "args" in ck and isinstance(ck["args"], dict):
            rec["args"] = ck["args"]
        if "epoch" in ck:
            rec["epoch"] = ck["epoch"]
        for k in ("val_mse", "val_cos", "ema"):
            if k in ck:
                rec[k] = ck[k]
        if "enc" in ck:
            rec["n_tensors"] = {g: len(v) for g, v in ck.items() if isinstance(v, dict)}
        out["checkpoints"][f"{d}/{f.name}"] = rec
        del ck

# ---------------- 2. configs ----------------
for f in sorted(W.glob("cfg_*.json")):
    out["configs"][f.name] = json.loads(f.read_text())
for f in sorted((W / "pamol_results").rglob("configs/*.json")):
    out["configs"][str(f.relative_to(W))] = json.loads(f.read_text())

# ---------------- 3. run logs: first / best / last ----------------
for f in sorted((W / "train_runs").glob("*.jsonl")):
    rows = []
    for line in f.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    if not rows:
        continue
    ep = [r for r in rows if "epoch" in r]
    stop = [r for r in rows if r.get("stopped")]
    rec = {"records": len(rows), "last_epoch": ep[-1]["epoch"] if ep else None}
    if ep:
        rec["first"] = {k: ep[0][k] for k in ("d_loss", "g_loss", "grad_norm") if k in ep[0]}
        rec["last"] = {k: ep[-1][k] for k in ("d_loss", "g_loss", "grad_norm", "wasserstein") if k in ep[-1]}
        q = [r for r in ep if "quick_score" in r]
        if q:
            best = max(q, key=lambda r: r["quick_score"])
            rec["best_quick"] = {"epoch": best["epoch"], "score": best["quick_score"],
                                 "validity": best.get("quick", {}).get("validity")}
    if stop:
        rec["stop"] = stop[-1]
    out["runs"][f.name] = rec

# ---------------- 4. argparse defaults from the training scripts ----------------
for f in sorted(W.glob("train_*.py")) + sorted(W.glob("earlystop_trainer.py")):
    try:
        tree = ast.parse(f.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        continue
    defaults = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            if not node.args:
                continue
            name = node.args[0].value if isinstance(node.args[0], ast.Constant) else None
            if not isinstance(name, str):
                continue
            kw = {}
            for k in node.keywords:
                try:
                    kw[k.arg] = ast.literal_eval(k.value)
                except Exception:  # noqa: BLE001
                    kw[k.arg] = "<expr>"
            if "default" in kw:
                defaults[name] = kw["default"]
    if defaults:
        out["script_defaults"][f.name] = defaults

# ---------------- 5. model parameter counts ----------------
try:
    import sys
    sys.path.insert(0, str(W))
    from train_paper_gan import HGNN, MCF, Generator, Critic
    from models_sup_cond import SupCondModel
    def n(m):
        return sum(p.numel() for p in m.parameters())
    out["model_sizes"] = {
        "HGNN": n(HGNN()), "MCF": n(MCF()), "G_paper": n(Generator()),
        "D": n(Critic(512)), "SD": n(Critic(1024)),
        "total_paper_gan": n(HGNN()) + n(MCF()) + n(Generator()) + n(Critic(512)) + n(Critic(1024)),
    }
except Exception as exc:  # noqa: BLE001
    out["model_sizes"] = {"error": f"{type(exc).__name__}: {exc}"}

(W / "training_params_scraped.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str)[:6000])
