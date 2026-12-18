"""Supervised condition encoder (HGNN+MCF) + the released frozen generator.

This is the strategy adjustment from the WGAN-GP diagnosis: instead of learning the 512-d DDC
manifold adversarially from scratch (which collapsed in three different ways), the condition encoder
is supervised on the inversion target c* (relative error 6.59%), and the *released* generator — which
already knows the latent manifold — is frozen and used for generation.

Interface matches earlystop_trainer: train_epoch / generate_dev / generate_conditions / on_validation.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sys

sys.path.insert(0, "/root/autodl-tmp/work")
sys.path.insert(0, "/root/autodl-tmp/work/official/PAMol")
from train_paper_gan import HGNN, MCF, load_batch  # noqa: E402
from models.Generator import C_Generator  # noqa: E402

W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")
CKPT_G = "/root/autodl-tmp/work/official/PAMol/storage/cross_dock/mol_cross/2000_generator.pth"


class SupCondModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.hgnn = HGNN().to(self.device)
        self.mcf = MCF().to(self.device)
        self.G = C_Generator.load(CKPT_G).to(self.device).eval()
        for p in self.G.parameters():
            p.requires_grad_(False)

        self.opt = torch.optim.AdamW(list(self.hgnn.parameters()) + list(self.mcf.parameters()),
                                     lr=cfg["lr"], weight_decay=1e-4)
        self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(self.opt, mode="max", factor=0.5,
                                                               patience=2)

        import copy
        self.ema = {"hgnn": copy.deepcopy(self.hgnn).eval(), "mcf": copy.deepcopy(self.mcf).eval()}
        for m in self.ema.values():
            for p in m.parameters():
                p.requires_grad_(False)

        self.ad = np.load(W / "adapter_data/train.npz")
        self.feat_row = self.ad["feat_row"]
        self.tape = np.load(FEAT / "proteinbert_train_768.npy", mmap_mode="r")
        self.gdir = FEAT / "hgnn_graphs/train"
        self.dummy = np.zeros((53268, 512), dtype=np.float32)
        self.cstar = np.load(W / "inversion/c_star_train.npy", mmap_mode="r")
        self.err = np.load(W / "inversion/c_star_train_err.npy")
        split = json.load(open(W / "dev_split/dev_split.json"))
        self.dev_rows = split["dev_rows"]
        train_pairs = np.load(W / "dev_split/train_pairs.npy")
        keep = train_pairs[self.err[train_pairs] < np.quantile(self.err, 0.95)]
        self.rows = [(int(i), int(self.feat_row[i])) for i in keep]
        print(f"[supcond] train pairs {len(self.rows)} | dev pockets {len(split['dev_pockets'])}", flush=True)

    def train_epoch(self, rng, epoch):
        b = self.cfg["batch"]
        steps = max(1, min(len(self.rows) // b, self.cfg.get("rows_per_epoch", 9600) // b))
        order = rng.permutation(len(self.rows))
        tot = gn_acc = 0.0
        self.hgnn.train()
        self.mcf.train()
        for s in range(steps):
            sel = [self.rows[j] for j in order[s * b:(s + 1) * b]]
            X, Gg, M, Ps, _ = load_batch(sel, self.feat_row, self.tape, self.gdir, self.dummy, self.device)
            cond = self.mcf(self.hgnn(X.float(), Gg.float(), M), Ps)
            tgt = torch.from_numpy(np.asarray(self.cstar[[i for i, _ in sel]], dtype=np.float32)).to(self.device)
            loss = F.mse_loss(cond, tgt) + (1 - F.cosine_similarity(cond, tgt, dim=1)).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(
                list(self.hgnn.parameters()) + list(self.mcf.parameters()), 5.0))
            self.opt.step()
            tot += float(loss)
            gn_acc += gn
        d = self.cfg.get("ema", 0.999)
        with torch.no_grad():
            for name, mod in (("hgnn", self.hgnn), ("mcf", self.mcf)):
                for a, bb in zip(self.ema[name].parameters(), mod.parameters()):
                    a.mul_(d).add_(bb.detach(), alpha=1 - d)
        return {"d_loss": 0.0, "g_loss": round(tot / steps, 4),
                "wasserstein": 0.0, "grad_norm": round(gn_acc / steps, 3),
                "mm_loss": 0.0, "lr": self.opt.param_groups[0]["lr"], "finite_ok": True}

    def on_validation(self, quick_score):
        self.sched.step(quick_score)

    @torch.no_grad()
    def generate_dev(self, pockets, attempts, seed):
        torch.manual_seed(seed)
        rows = [(int(p), int(self.feat_row[p])) for p in pockets]
        X, Gg, M, Ps, _ = load_batch(rows, self.feat_row, self.tape, self.gdir, self.dummy, self.device)
        cond = self.ema["mcf"](self.ema["hgnn"](X.float(), Gg.float(), M), Ps)
        out = []
        sigma = self.cfg.get("z_sigma", 0.5)
        for j in range(len(rows)):
            z = torch.randn(attempts, 512, device=self.device) * sigma
            out.append(self.G.model(torch.cat([z, cond[j:j + 1].repeat(attempts, 1)], 1)).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def generate_conditions(self, pockets):
        rows = [(int(p), int(self.feat_row[p])) for p in pockets]
        X, Gg, M, Ps, _ = load_batch(rows, self.feat_row, self.tape, self.gdir, self.dummy, self.device)
        with torch.no_grad():
            return self.ema["mcf"](self.ema["hgnn"](X.float(), Gg.float(), M), Ps)

    def state_dict_for_save(self):
        return {"hgnn": self.ema["hgnn"].state_dict(), "mcf": self.ema["mcf"].state_dict()}

    # ------------------------------------------------------------------ docking validation
    def dock_validate(self, dev_view):
        """Dock a few generated molecules per dev pocket (same protocol as the test-side runs)."""
        idx_path = W / "dev_docking" / "index.json"
        if not idx_path.exists():
            return None
        idx = json.loads(idx_path.read_text())
        pockets = [p for p in dev_view["pockets"] if str(p) in idx]
        if not pockets:
            return None
        lat = self.generate_dev(pockets, self.cfg["quick_attempts"], self.cfg["seed"] + 1)
        out = W / "dev_docking" / "last"
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "latents.npy", lat)
        np.save(out / "pocket_index.npy",
                np.repeat(np.array(pockets, dtype=np.int32), self.cfg["quick_attempts"]))
        import subprocess
        r = subprocess.run(["/root/autodl-tmp/envs/pamol-4090/bin/python",
                            str(W / "dock_dev_validate.py"), "--dir", str(out),
                            "--index", str(idx_path), "--out", str(out / "dock.json"),
                            "--limit", str(self.cfg.get("dock_molecules", 3))],
                           capture_output=True, text=True)
        p = out / "dock.json"
        if not p.exists():
            print("[dock_validate] failed:", r.stderr[-300:], flush=True)
            return None
        return json.loads(p.read_text())


