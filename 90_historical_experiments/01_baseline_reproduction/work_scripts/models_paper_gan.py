"""Model wrapper used by earlystop_trainer.py.

Implements the interface the trainer expects:
    train_epoch(rng, epoch) -> dict(d_loss, g_loss, grad_norm, wasserstein, lr, ...)
    generate_dev(pockets, attempts, seed) -> np.ndarray latents
    dock_validate(dev_view) -> dict | None

Supports the flags the protocol asks for:
    freeze_encoder : freeze HGNN+MCF (retrieval/residual variants) vs end-to-end
    amp            : mixed precision
    cache_mode     : "none" (recompute features) or "preload" (graphs+tape in RAM, only safe when
                     the encoder is frozen OR the cache holds *inputs*, never encoder outputs)
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sys

sys.path.insert(0, "/root/autodl-tmp/work")
sys.path.insert(0, "/root/autodl-tmp/work/official/PAMol")
from train_paper_gan import HGNN, MCF, Generator, Critic, load_batch, gradient_penalty  # noqa: E402

W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")


class PaperGanModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.hgnn = HGNN().to(self.device)
        self.mcf = MCF().to(self.device)
        self.G = Generator().to(self.device)
        self.D = Critic(512).to(self.device)
        self.SD = Critic(1024).to(self.device)

        if cfg.get("init_cond"):                      # warm start the encoder if provided
            ck = torch.load(cfg["init_cond"], map_location="cpu")
            if "hgnn" in ck:
                self.hgnn.load_state_dict(ck["hgnn"])
            if "mcf" in ck:
                self.mcf.load_state_dict(ck["mcf"])

        gen_params = list(self.G.parameters())
        enc_params = list(self.hgnn.parameters()) + list(self.mcf.parameters())
        trainable_enc = [] if cfg.get("freeze_encoder") else enc_params
        if cfg.get("freeze_encoder"):
            for p in enc_params:
                p.requires_grad_(False)
        self.optG = torch.optim.Adam(gen_params + trainable_enc, lr=cfg["lr"], betas=(0.5, 0.9))
        self.optD = torch.optim.Adam(list(self.D.parameters()) + list(self.SD.parameters()),
                                     lr=cfg["d_lr"], betas=(0.5, 0.9))
        self.schedG = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optG, mode="max", factor=0.5,
                                                                 patience=2)
        self.scaler = torch.cuda.amp.GradScaler(enabled=cfg.get("amp", False))

        import copy
        self.ema = {"hgnn": copy.deepcopy(self.hgnn).eval(),
                    "mcf": copy.deepcopy(self.mcf).eval(),
                    "G": copy.deepcopy(self.G).eval()}
        for m in self.ema.values():
            for p in m.parameters():
                p.requires_grad_(False)

        self.ad = np.load(W / "adapter_data/train.npz")
        self.feat_row = self.ad["feat_row"]
        self.tape = np.load(FEAT / "proteinbert_train_768.npy", mmap_mode="r")
        self.gdir = FEAT / "hgnn_graphs/train"
        self.lig = np.load(W / "official_space/train_latents.npy", mmap_mode="r").reshape(-1, 512)
        split = json.load(open(W / "dev_split/dev_split.json"))
        self.train_pairs = np.load(W / "dev_split/train_pairs.npy")
        self.dev_pockets = split["dev_pockets"]
        self.rows = [(int(i), int(self.feat_row[i])) for i in self.train_pairs]
        print(f"[model] train pairs {len(self.rows)} | dev pockets {len(self.dev_pockets)} | "
              f"freeze_encoder={bool(cfg.get('freeze_encoder'))} amp={bool(cfg.get('amp'))}", flush=True)

    # ------------------------------------------------------------------ helpers
    def _cond(self, rows, feat_rows):
        dummy = np.zeros((len(self.lig), 512), dtype=np.float32)
        X, Gg, M, Ps, _ = load_batch(rows, feat_rows, self.tape, self.gdir, dummy, self.device)
        return self.mcf(self.hgnn(X, Gg, M), Ps)

    def _ema_update(self):
        d = self.cfg.get("ema", 0.999)
        if d <= 0:
            return
        with torch.no_grad():
            for name, mod in (("hgnn", self.hgnn), ("mcf", self.mcf), ("G", self.G)):
                for a, b in zip(self.ema[name].parameters(), mod.parameters()):
                    a.mul_(d).add_(b.detach(), alpha=1 - d)

    # ------------------------------------------------------------------ training
    def train_epoch(self, rng, epoch):
        b = self.cfg["batch"]
        n = len(self.rows)
        order = rng.permutation(n)
        steps = max(1, min(n // b, self.cfg.get("rows_per_epoch", 9600) // b))
        dl = gl = wdist = gnorm = 0.0
        mm_acc = 0.0
        opt_ok = True
        for s in range(steps):
            sel = [self.rows[j] for j in order[s * b:(s + 1) * b]]
            X, Gg, M, Ps, real = load_batch(sel, self.feat_row, self.tape, self.gdir, self.lig, self.device)
            # the encoder runs in fp32: the hypergraph einsum and the 512x512 cross matrix overflow
            # in half precision (that produced NaN on every step in the first AMP attempt)
            with torch.cuda.amp.autocast(enabled=False):
                ph = self.hgnn(X.float(), Gg.float(), M)
                cond = self.mcf(ph, Ps.float())
            cond_d = cond.detach()

            for _ in range(self.cfg.get("n_critic", 5)):
                z = torch.randn(len(sel), 512, device=self.device)
                with torch.cuda.amp.autocast(enabled=self.cfg.get("amp", False)):
                    fake = self.G(z, cond_d).detach()
                # critics run in fp32: spectral normalisation's power iteration needs a single dtype
                fake32, cond32 = fake.float(), cond_d.float()
                with torch.cuda.amp.autocast(enabled=False):
                    loss_d = (self.D(fake32).mean() - self.D(real).mean()) + \
                             (self.SD(torch.cat([fake32, cond32], 1)).mean() -
                              self.SD(torch.cat([real, cond32], 1)).mean()) + \
                             10.0 * (gradient_penalty(self.D, real, fake32, self.device) +
                                     gradient_penalty(self.SD, torch.cat([real, cond32], 1),
                                                      torch.cat([fake32, cond32], 1), self.device))
                self.optD.zero_grad(set_to_none=True)
                self.scaler.scale(loss_d).backward()
                self.scaler.unscale_(self.optD)
                torch.nn.utils.clip_grad_norm_(list(self.D.parameters()) + list(self.SD.parameters()), 5.0)
                self.scaler.step(self.optD)
                self.scaler.update()
                with torch.no_grad():
                    wdist += float(self.D(real).mean() - self.D(fake32).mean())

            z = torch.randn(len(sel), 512, device=self.device)
            with torch.cuda.amp.autocast(enabled=self.cfg.get("amp", False)):
                fake = self.G(z, cond)
                fake32, cond32 = fake.float(), cond.float()
            with torch.cuda.amp.autocast(enabled=False):
                loss_g = -self.D(fake32).mean() - self.SD(torch.cat([fake32, cond32], 1)).mean()
            # moment matching: the diagnostic showed the generator collapsing to tiny latents
            # (norm 2.0 vs 25.2 for real ligands), which decode to nothing. Matching per-dimension
            # mean/std keeps the output on the decoder manifold without freezing diversity.
            mu_f, sd_f = fake32.mean(0), fake32.std(0)
            mu_r, sd_r = real.mean(0), real.std(0)
            loss_mm = ((mu_f - mu_r) ** 2).mean() + ((sd_f - sd_r) ** 2).mean()
            loss_g = loss_g + self.cfg.get("mm_weight", 1.0) * loss_mm
            mm_val = float(loss_mm)

            # reconstruction anchor: with z = 0 the generator must reproduce the pocket's real
            # ligand. Diagnostics showed the generated manifold was nearly orthogonal to the real
            # one (cos 0.09), so scale matching alone cannot fix decoding.
            rec_w = self.cfg.get("rec_weight", 0.0)
            if rec_w > 0:
                with torch.cuda.amp.autocast(enabled=self.cfg.get("amp", False)):
                    fake0 = self.G(torch.zeros(len(sel), 512, device=self.device), cond)
                f0 = fake0.float()
                loss_rec = (1 - torch.nn.functional.cosine_similarity(f0, real, dim=1)).mean()
                loss_rec = loss_rec + ((f0 - real) ** 2).mean()
                loss_g = loss_g + rec_w * loss_rec
                mm_val = mm_val + rec_w * float(loss_rec)
            self.optG.zero_grad(set_to_none=True)
            self.scaler.scale(loss_g).backward()
            self.scaler.unscale_(self.optG)
            gn = float(torch.nn.utils.clip_grad_norm_(
                list(self.G.parameters()) + [p for p in list(self.hgnn.parameters()) + list(self.mcf.parameters())
                                             if p.requires_grad], 5.0))
            if not np.isfinite(gn):                       # anomaly: skip this step, keep weights
                opt_ok = False
                self.optG.zero_grad(set_to_none=True)
                self.scaler.update()
                continue
            self.scaler.step(self.optG)
            self.scaler.update()
            dl += float(loss_d)
            gl += float(loss_g)
            gnorm += gn
            mm_acc += mm_val

        self._ema_update()
        return {"d_loss": round(dl / steps, 3), "g_loss": round(gl / steps, 3),
                "wasserstein": round(wdist / (steps * self.cfg.get("n_critic", 5)), 3),
                "grad_norm": round(gnorm / steps, 3),
                "mm_loss": round(mm_acc / steps, 4),
                "lr": self.optG.param_groups[0]["lr"],
                "finite_ok": bool(opt_ok)}

    # ------------------------------------------------------------------ lr adaptation
    def on_validation(self, quick_score):
        """ReduceLROnPlateau on the composite validation score (never on G/D loss)."""
        self.schedG.step(quick_score)

    # ------------------------------------------------------------------ dev generation
    @torch.no_grad()
    def generate_dev(self, pockets, attempts, seed):
        torch.manual_seed(seed)
        nn_ = self.ema
        rows = [(int(p), int(self.feat_row[p])) for p in pockets]
        dummy = np.zeros((len(self.lig), 512), dtype=np.float32)
        out = []
        for start in range(0, len(rows), 8):
            chunk = rows[start:start + 8]
            X, Gg, M, Ps, _ = load_batch(chunk, self.feat_row, self.tape, self.gdir, dummy, self.device)
            ph = nn_["hgnn"](X, Gg, M)
            cond = nn_["mcf"](ph, Ps)
            for j in range(len(chunk)):
                z = torch.randn(attempts, 512, device=self.device)
                out.append(nn_["G"](z, cond[j:j + 1].repeat(attempts, 1)).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def generate_conditions(self, pockets):
        rows = [(int(p), int(self.feat_row[p])) for p in pockets]
        dummy = np.zeros((len(self.lig), 512), dtype=np.float32)
        X, Gg, M, Ps, _ = load_batch(rows, self.feat_row, self.tape, self.gdir, dummy, self.device)
        with torch.no_grad():
            return self.mcf(self.hgnn(X, Gg, M), Ps)

    # ------------------------------------------------------------------ docking validation
    def dock_validate(self, dev_view):
        """Docking validation on dev pockets.

        Requires `dev_docking/index.json` (built by prep_dev_assets.py --dock) mapping
        pocket -> {receptor_pdbqt, box, ref_vina}. Returns None when unavailable so the trainer can
        still run the quick-validation-only schedule.
        """
        idx_path = W / "dev_docking" / "index.json"
        if not idx_path.exists():
            return None
        idx = json.loads(idx_path.read_text())
        if not idx:
            return None
        pockets = [p for p in dev_view["pockets"] if str(p) in idx]
        if not pockets:
            return None
        lat = self.generate_dev(pockets, self.cfg["quick_attempts"], self.cfg["seed"] + 1)
        out = W / "dev_docking" / "last"
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "latents.npy", lat)
        np.save(out / "pocket_index.npy",
                np.repeat(np.array(pockets, dtype=np.int32), self.cfg["quick_attempts"]))
        r = __import__("subprocess").run(
            ["/root/autodl-tmp/envs/pamol-4090/bin/python", str(W / "dock_dev_validate.py"),
             "--dir", str(out), "--index", str(idx_path), "--out", str(out / "dock.json")],
            capture_output=True, text=True)
        p = out / "dock.json"
        if not p.exists():
            print("[dock_validate] failed:", r.stderr[-300:], flush=True)
            return None
        return json.loads(p.read_text())
