#!/usr/bin/env python3
"""Free-running reconstruction + latent diagnostics for SMILES/SELFIES AEs."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, QED, rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

from .repr_data import SmilesRows, Vocab
from .repr_models import make_ae


def decode_greedy(model, z, bos, eos, max_len=140, vocab=None, stop_valid=False):
    B = z.size(0); y = torch.full((B, 1), bos, dtype=torch.long, device=z.device)
    gen = torch.zeros(B, 0, dtype=torch.long, device=z.device)
    for _ in range(max_len):
        logits = model.decode(z, y)[:, -1]
        nx = logits.argmax(-1)
        gen = torch.cat([gen, nx[:, None]], 1)
        y = torch.cat([y, nx[:, None]], 1)
        if (nx == eos).all(): break
    return gen.cpu().numpy()


def props(s):
    m = Chem.MolFromSmiles(s) if s else None
    if m is None: return None
    return dict(can=Chem.MolToSmiles(m), qed=float(QED.qed(m)), logp=float(Crippen.MolLogP(m)),
                mw=float(Descriptors.MolWt(m)), ha=int(m.GetNumHeavyAtoms()), fp=MORGAN.GetFingerprint(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=str(Path.home()/"pamol-modlab/data"))
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stop-valid", action="store_true")
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    kind = ck["kind"]; char_kind = ck["char_kind"]; tokens = ck["tokens"]
    rows = SmilesRows(args.data, char_kind, ck["args"]["max_len"])
    v = Vocab.__new__(Vocab); v.kind = char_kind; v.itos = tokens; v.stoi = {t:i for i,t in enumerate(tokens)}
    v.pad, v.bos, v.eos, v.unk = 0, 1, 2, 3
    model = make_ae("lstm" if kind == "vae" else kind, v, ck["args"]["latent"], vae=(kind == "vae")).to(args.device)
    model.load_state_dict(ck["model"]); model.eval()
    idx = rows.dev_idx if args.split == "dev" else rows.test_idx
    idx = np.asarray(idx)[:args.n]
    xs = [rows.smiles_tr[int(i)] for i in idx] if args.split == "dev" else [rows.smiles_te[int(i)] for i in idx]
    orig = [rows.orig_tr[int(i)] for i in idx] if args.split == "dev" else [rows.orig_te[int(i)] for i in idx]
    ids = [v.encode(s, ck["args"]["max_len"]) for s in xs]
    L = max(len(a) for a in ids)
    x = torch.full((len(ids), L), 0, dtype=torch.long)
    for i,a in enumerate(ids): x[i,:len(a)] = torch.tensor(a)
    x = x.to(args.device)
    with torch.no_grad():
        if kind == "vae":
            mu, lv = model.encode(x); z = mu
        else:
            z, _ = model.encode(x)
        gen = decode_greedy(model, z, v.bos, v.eos, ck["args"]["max_len"], vocab=v, stop_valid=args.stop_valid)
    recs = []
    for i, g in enumerate(gen):
        if char_kind == "selfies":
            try:
                import selfies
                s = selfies.decoder("".join(tokens[j] for j in g if j not in (0,1,2)))
            except Exception:
                s = ""
        else:
            s = "".join(tokens[j] for j in g if j not in (0,1,2))
        p = props(s); o = props(orig[i])
        recs.append(dict(valid=p is not None, dec=s, inp=orig[i], can=p["can"] if p else None,
                         exact=bool(p and o and p["can"] == o["can"]),
                         tanimoto=float(DataStructs.TanimotoSimilarity(p["fp"], o["fp"])) if p and o else 0.0,
                         qed_abs=abs(p["qed"]-o["qed"]) if p and o else None,
                         logp_abs=abs(p["logp"]-o["logp"]) if p and o else None,
                         mw_abs=abs(p["mw"]-o["mw"]) if p and o else None))
    vals = [r for r in recs if r["valid"]]
    lat = z.cpu().numpy()
    ev = np.linalg.eigvalsh(np.cov(lat.T)); ev = np.clip(ev, 0, None); pp = ev/ev.sum()
    out = dict(checkpoint=args.ckpt, split=args.split, n=len(recs), validity=len(vals)/max(len(recs),1),
               exact=np.mean([r["exact"] for r in recs]), tanimoto=np.mean([r["tanimoto"] for r in vals]) if vals else 0.0,
               qed_abs=np.mean([r["qed_abs"] for r in vals]) if vals else None,
               logp_abs=np.mean([r["logp_abs"] for r in vals]) if vals else None,
               mw_abs=np.mean([r["mw_abs"] for r in vals]) if vals else None,
               latent_effective_rank=float(np.exp(-(pp*np.log(pp+1e-12)).sum())),
               latent_norm_mean=float(np.linalg.norm(lat,axis=1).mean()))
    outpath = Path(args.out) if args.out else Path(args.ckpt).with_suffix(".eval.json")
    outpath.parent.mkdir(parents=True, exist_ok=True); outpath.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()


