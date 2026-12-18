#!/usr/bin/env python3
"""Build the fixed, leakage-free PAMol-ModuleLab data manifest.

Inputs (read-only, on n50901):
  ~/bwm-pamol/data/official/PAMol/data/final_filtered_{train,test}.csv
  ~/bwm-pamol/data/adapter_data/{train,test}.npz      (row -> staging feat_row)
  ~/bwm-pamol/data/official_space/{train,test}_latents.npy
  ~/bwm-pamol/data/inversion/c_star_train.npy
  ~/bwm-pamol/r3/fields_pfull/hgnn_graphs/{train,test}/*.npz
  ~/bwm-pamol/data/pocketgraph/train.npz
  ~/bwm-pamol/data/dev_split/dev_split.json
  ~/bwm-pamol/r3/fields_pfull/hgnn_mcf_full_latest.pth

Outputs under DATA_ROOT:
  pockets.npz      per-pocket P_h, F_p, TAPE, c* mean, graph x/g/coords, mask, sequence
  rows.npz         per-official-row pocket index, latent, c*, split
  manifest.json    provenance, counts, QC
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pmlab.mcf import load_frozen_mcf

MAXN = 128


def pocket_key(p: str) -> str:
    return str(p).strip().replace("\\", "/").split("/")[0]


def spectral_coords(adj: np.ndarray, k: int = 3) -> np.ndarray:
    n = adj.shape[0]
    a = (adj > 0).astype(np.float64)
    d = a.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-9))
    lap = np.eye(n) - dinv[:, None] * a * dinv[None, :]
    vals, vecs = np.linalg.eigh(lap)
    out = np.zeros((n, 3), np.float64)
    m = min(k, max(0, n - 1))
    if m:
        out[:, :m] = vecs[:, 1:1 + m]
    return (out * 10.0).astype(np.float32)


def parse_ca_pdbqt(path: Path) -> np.ndarray:
    coords = []
    if not path.is_file():
        return np.zeros((0, 3), np.float32)
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith(("ATOM", "HETATM")) and line[12:16].strip() == "CA":
            try:
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                pass
    return np.asarray(coords, np.float32)


def pad_graph(x, g, coords):
    n = len(x)
    X = np.zeros((MAXN, 34), np.float32)
    G = np.zeros((MAXN, MAXN), np.float32)
    C = np.zeros((MAXN, 3), np.float32)
    m = min(n, MAXN)
    X[:m] = x[:m]
    G[:m, :m] = g[:m, :m]
    C[:m] = coords[:m]
    mask = np.zeros(MAXN, bool)
    mask[:m] = True
    return X, G, C, mask, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bwm", default=os.path.expanduser("~/bwm-pamol"))
    ap.add_argument("--out", default=os.path.expanduser("~/pamol-modlab/data"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    root = Path(args.bwm)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    off = root / "data/official/PAMol/data"
    tr = pd.read_csv(off / "final_filtered_train.csv", keep_default_na=False)
    te = pd.read_csv(off / "final_filtered_test.csv", keep_default_na=False)
    tr_ad = np.load(root / "data/adapter_data/train.npz")
    te_ad = np.load(root / "data/adapter_data/test.npz")
    tr_lat = np.load(root / "data/official_space/train_latents.npy").reshape(-1, 512)
    te_lat = np.load(root / "data/official_space/test_latents.npy").reshape(-1, 512)
    cstar = np.load(root / "data/inversion/c_star_train.npy")

    tr["key"] = tr["pdb_path"].map(pocket_key)
    te["key"] = te["pdb_path"].map(pocket_key)
    assert tr_ad["feat_row"].shape == (len(tr),)
    assert te_ad["feat_row"].shape == (len(te),)
    assert tr_lat.shape[0] == len(tr) and te_lat.shape[0] == len(te)
    assert cstar.shape == (len(tr), 512)

    dev_json = json.loads((root / "data/dev_split/dev_split.json").read_text())
    dev_keys = set(dev_json["dev_pockets"])
    train_keys = sorted(tr["key"].unique().tolist())
    test_keys = sorted(te["key"].unique().tolist())
    assert len(train_keys) == 1115, len(train_keys)
    assert len(test_keys) == 46, len(test_keys)
    assert not (set(train_keys) & set(test_keys))
    assert dev_keys <= set(train_keys), len(dev_keys - set(train_keys))

    def first_rows(df):
        return {k: int(df.index[df["key"] == k][0]) for k in df["key"].unique()}

    tr_first, te_first = first_rows(tr), first_rows(te)
    # per-pocket c* mean from official rows
    cmean = {}
    for k, idx in tr.groupby("key").groups.items():
        cmean[k] = cstar[np.asarray(idx)].mean(0).astype(np.float32)

    # -------- graphs and frozen features --------
    hg, mcf = load_frozen_mcf(root / "r3/fields_pfull/hgnn_mcf_full_latest.pth", device=args.device)
    tape_tr = np.load(root / "data/features/proteinbert_train_768.npy", mmap_mode="r")
    tape_te = np.load(root / "data/features/proteinbert_test_768.npy", mmap_mode="r")
    pgraph = np.load(root / "data/pocketgraph/train.npz", allow_pickle=False)
    pg_xyz = pgraph["xyz"]
    pg_mask = pgraph["mask"]
    pg_keys = pgraph["keys"] if "keys" in pgraph else None

    # docking receptor lookup by pocket key
    rec_by_key = {}
    dock = root / "data/docking"
    for p in sorted(dock.glob("*")):
        if not p.is_dir():
            continue
        name = p.name
        if "_" not in name:
            continue
        rec_by_key[name.split("_", 1)[1]] = p / "receptor.pdbqt"

    def build(split, keys, first, feat_row, tape, gdir):
        n = len(keys)
        X = np.zeros((n, MAXN, 34), np.float32)
        G = np.zeros((n, MAXN, MAXN), np.float32)
        C = np.zeros((n, MAXN, 3), np.float32)
        M = np.zeros((n, MAXN), bool)
        lens = np.zeros(n, np.int16)
        ph = np.zeros((n, 768), np.float32)
        fp = np.zeros((n, 768), np.float32)
        ps = np.zeros((n, 768), np.float32)
        seqs = []
        coord_valid = np.zeros(n, bool)
        graph_idx = np.zeros(n, np.int64)
        row_idx = np.zeros(n, np.int64)
        for i, k in enumerate(keys):
            r = first[k]
            fi = int(feat_row[r])
            graph_idx[i] = fi
            row_idx[i] = r
            z = np.load(gdir / f"{fi:06d}.npz")
            x = z["x"].astype(np.float32)
            g = z["g"].astype(np.float32)
            # coordinates: pocketgraph for train rows, receptor PDBQT for test
            coords = None
            if split == "train" and r < len(pg_xyz) and int(pg_mask[r].sum()) == len(x):
                coords = pg_xyz[r][pg_mask[r]].astype(np.float32)
            else:
                cand = parse_ca_pdbqt(rec_by_key.get(k, Path("/nonexistent")))
                if len(cand) == len(x):
                    coords = cand
            if coords is None or not np.isfinite(coords).all():
                coords = spectral_coords(g)
                coord_valid[i] = False
            else:
                coord_valid[i] = True
            X[i], G[i], C[i], M[i], lens[i] = pad_graph(x, g, coords)
            xx = torch.from_numpy(x).to(args.device)
            gg = torch.from_numpy(g).to(args.device)
            with torch.no_grad():
                p_h = hg(xx, gg)
            ph[i] = p_h.cpu().numpy()
            ps[i] = np.asarray(tape[fi], np.float32)
            seqs.append(str(first_seq[k]))
        # batch MCF; index 0 is dummy
        with torch.no_grad():
            for s in range(0, n, 16):
                e = min(n, s + 16)
                p = torch.from_numpy(ph[s:e]).to(args.device)
                q = torch.from_numpy(ps[s:e]).to(args.device)
                fp[s:e] = mcf(p, q).cpu().numpy()
        return dict(X=X, G=G, C=C, M=M, lens=lens, ph=ph, fp=fp, ps=ps,
                    seq=np.asarray(seqs, dtype=object), coord_valid=coord_valid,
                    graph_idx=graph_idx, row_idx=row_idx)

    global first_seq
    first_seq = {k: str(tr.loc[tr_first[k], "pdb_sequence"]) for k in train_keys}
    trf = build("train", train_keys, tr_first, tr_ad["feat_row"],
                tape_tr, root / "r3/fields_pfull/hgnn_graphs/train")
    trf["is_dev"] = np.asarray([k in dev_keys for k in train_keys], bool)
    first_seq = {k: str(te.loc[te_first[k], "pdb_sequence"]) for k in test_keys}
    tef = build("test", test_keys, te_first, te_ad["feat_row"],
                tape_te, root / "r3/fields_pfull/hgnn_graphs/test")

    # row -> pocket index
    tr_pocket = np.asarray([train_keys.index(k) for k in tr["key"]], np.int64)
    te_pocket = np.asarray([test_keys.index(k) for k in te["key"]], np.int64)
    is_dev = np.asarray([train_keys.index(k) in {train_keys.index(x) for x in dev_keys} for k in tr["key"]], bool)

    # QC: reproduced Fp vs old cache (only on matching rows)
    cache = np.load(root / "r3/fields_pfull/protein_hgnn_mcf_train.npy", mmap_mode="r")
    rel = []
    for i, k in enumerate(train_keys[:200]):
        fi = int(trf["graph_idx"][i])
        old = np.asarray(cache[fi], np.float32)
        rel.append(float(np.linalg.norm(trf["fp"][i] - old) / max(np.linalg.norm(old), 1e-9)))
    qc = dict(
        fp_vs_old_cache_rel_median=float(np.median(rel)),
        fp_vs_old_cache_rel_max=float(np.max(rel)),
        coord_valid_train=int(trf["coord_valid"].sum()),
        coord_valid_test=int(tef["coord_valid"].sum()),
        train_seq_missing=int(sum(not s for s in trf["seq"])),
        test_seq_missing=int(sum(not s for s in tef["seq"])),
        cmean_norm_mean=float(np.linalg.norm(np.stack([cmean[k] for k in train_keys]), axis=1).mean()),
    )

    # standardized condition (per-dimension, train pockets only)
    cm = np.stack([cmean[k] for k in train_keys], 0)
    cond_mean = cm.mean(0).astype(np.float32)
    cond_std = np.maximum(cm.std(0), 1e-4).astype(np.float32)
    trf["cmean"] = cm

    np.savez_compressed(
        out / "train_pockets.npz",
        keys=np.asarray(train_keys, dtype=object), **trf,
        cond_mean=cond_mean, cond_std=cond_std,
    )
    np.savez_compressed(
        out / "test_pockets.npz",
        keys=np.asarray(test_keys, dtype=object), **tef,
        cond_mean=cond_mean, cond_std=cond_std,
    )
    np.savez_compressed(
        out / "rows.npz",
        train_pocket=tr_pocket, test_pocket=te_pocket,
        train_latent=tr_lat.astype(np.float32), test_latent=te_lat.astype(np.float32),
        train_cstar=cstar.astype(np.float32), train_is_dev=is_dev,
        train_smiles=tr["smiles"].to_numpy(dtype=object),
        test_smiles=te["smiles"].to_numpy(dtype=object),
        train_pdb_path=tr["pdb_path"].to_numpy(dtype=object),
        test_pdb_path=te["pdb_path"].to_numpy(dtype=object),
    )
    manifest = dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        source_root=str(root),
        n_train_rows=int(len(tr)), n_train_pockets=len(train_keys),
        n_test_rows=int(len(te)), n_test_pockets=len(test_keys),
        dev_pockets=len(dev_keys),
        train_pockets_used=len(train_keys) - len(dev_keys),
        cstar_source="inversion/c_star_train.npy",
        latent_source="official_space/{train,test}_latents.npy (ChEMBL DDC, 512-d)",
        seq_source="official final_filtered CSV pdb_sequence",
        graph_source="r3/fields_pfull/hgnn_graphs/{train,test} (x Nx34, g NxN)",
        mcf_checkpoint="r3/fields_pfull/hgnn_mcf_full_latest.pth (mode=exact, 1.13B)",
        graph_limit=MAXN,
        coords="pocketgraph train xyz for train; receptor CA for test; spectral fallback",
        qc=qc,
        test_duplicate_pockets={k: int((te["key"] == k).sum()) for k in test_keys if (te["key"] == k).sum() > 1},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest, indent=1), flush=True)
    print(f"elapsed {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
