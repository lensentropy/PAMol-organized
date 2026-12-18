#!/usr/bin/env python3
"""Per-row PAMol feature manifest (no target_group collapse).

Each official row has its own ligand-bound pocket PDB and its own staging graph
(`adapter_data.feat_row`).  The previous manifest collapsed to one row per
target_group; this script restores the 53,268-row unit used by the paper.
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

AA = "ACDEFGHIKLMNPQRSTVWY"


def key_of(p):
    return str(p).strip().replace("\\", "/").split("/")[0]


def spectral_coords(g):
    n = g.shape[0]
    a = (g > 0).astype(np.float64)
    d = a.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-9))
    lap = np.eye(n) - dinv[:, None] * a * dinv[None, :]
    _, vecs = np.linalg.eigh(lap)
    out = np.zeros((n, 3), np.float32)
    m = min(3, max(0, n - 1))
    if m:
        out[:, :m] = vecs[:, 1:1 + m]
    return (out * 10.0).astype(np.float32)


def parse_ca_pdbqt(path: Path):
    if not path.is_file():
        return None
    coords = []
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith(("ATOM", "HETATM")) and line[12:16].strip() == "CA":
            try:
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                pass
    return np.asarray(coords, np.float32)


def pad_coords(c, n=128):
    out = np.zeros((n, 3), np.float32)
    m = min(len(c), n)
    out[:m] = c[:m]
    return out


def build_rows(root, split, rows, feat_row, graph_dir, tape, pg_xyz=None, pg_mask=None,
               rec_by_key=None, device="cuda"):
    n = len(rows)
    ph = np.zeros((n, 768), np.float32)
    fp = np.zeros((n, 768), np.float32)
    ps = np.zeros((n, 768), np.float32)
    coords = np.zeros((n, 128, 3), np.float16)
    lens = np.zeros(n, np.int16)
    coord_ok = np.zeros(n, bool)
    missing = []
    hg, mcf = load_frozen_mcf(root / "r3/fields_pfull/hgnn_mcf_full_latest.pth", device=device)
    t0 = time.time()
    for s in range(0, n, 64):
        e = min(n, s + 64)
        ph_chunk = []
        for r in range(s, e):
            fi = int(feat_row[r])
            path = graph_dir / f"{fi:06d}.npz"
            if not path.is_file():
                missing.append((r, fi))
                ph_chunk.append(torch.zeros(768))
                continue
            z = np.load(path)
            x = z["x"].astype(np.float32)
            g = z["g"].astype(np.float32)
            if len(x) > 128:
                raise ValueError(f"graph {path} has {len(x)} > 128 residues; truncation forbidden")
            with torch.no_grad():
                p = hg(torch.from_numpy(x).to(device), torch.from_numpy(g).to(device))
            ph_chunk.append(p.cpu())
            ps[r] = np.asarray(tape[fi], np.float32)
            lens[r] = len(x)
            # coordinates
            c = None
            if split == "train" and pg_xyz is not None and int(pg_mask[r].sum()) == len(x):
                c = pg_xyz[r][pg_mask[r]].astype(np.float32)
            elif rec_by_key is not None:
                c = parse_ca_pdbqt(rec_by_key.get(key_of(rows[r]["pdb_path"]), Path("/nonexistent")))
                if c is not None and len(c) != len(x):
                    c = None
            if c is None or not np.isfinite(c).all():
                c = spectral_coords(g)
                coord_ok[r] = False
            else:
                coord_ok[r] = True
            coords[r] = pad_coords(c).astype(np.float16)
        if ph_chunk:
            p = torch.stack(ph_chunk).to(device)
            q = torch.from_numpy(ps[s:e]).to(device)
            with torch.no_grad():
                outs = []
                for k in range(0, len(p), 16):
                    outs.append(mcf(p[k:k + 16], q[k:k + 16]))
                out = torch.cat(outs)
            ph[s:e] = p.cpu().numpy()
            fp[s:e] = out.cpu().numpy()
        if (s // 64) % 200 == 0:
            print(f"{split} {e}/{n} elapsed {time.time()-t0:.1f}s", flush=True)
    return ph, fp, ps, coords, lens, coord_ok, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bwm", default=os.path.expanduser("~/bwm-pamol"))
    ap.add_argument("--out", default=os.path.expanduser("~/pamol-modlab/data"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    root, out = Path(args.bwm), Path(args.out)
    off = root / "data/official/PAMol/data"
    tr = pd.read_csv(off / "final_filtered_train.csv", keep_default_na=False)
    te = pd.read_csv(off / "final_filtered_test.csv", keep_default_na=False)
    tr_ad = np.load(root / "data/adapter_data/train.npz")
    te_ad = np.load(root / "data/adapter_data/test.npz")
    tr_lat = np.load(root / "data/official_space/train_latents.npy").reshape(-1, 512)
    te_lat = np.load(root / "data/official_space/test_latents.npy").reshape(-1, 512)
    cstar = np.load(root / "data/inversion/c_star_train.npy")
    assert tr_lat.shape[0] == len(tr) and te_lat.shape[0] == len(te)
    assert tr_ad["feat_row"].shape == (len(tr),) and te_ad["feat_row"].shape == (len(te),)

    tape_tr = np.load(root / "data/features/proteinbert_train_768.npy", mmap_mode="r")
    tape_te = np.load(root / "data/features/proteinbert_test_768.npy", mmap_mode="r")
    pg = np.load(root / "data/pocketgraph/train.npz", allow_pickle=False)
    pg_xyz, pg_mask = pg["xyz"], pg["mask"]

    rec_by_key = {}
    for p in sorted((root / "data/docking").glob("*")):
        if p.is_dir() and "_" in p.name:
            rec_by_key[p.name.split("_", 1)[1]] = p / "receptor.pdbqt"

    trf = tr.to_dict("records")
    tef = te.to_dict("records")
    ph, fp, ps, coords, lens, coord_ok, miss = build_rows(
        root, "train", trf, tr_ad["feat_row"], root / "r3/fields_pfull/hgnn_graphs/train",
        tape_tr, pg_xyz, pg_mask, rec_by_key, args.device)
    tph, tfp, tps, tcoords, tlens, tcoord_ok, tmiss = build_rows(
        root, "test", tef, te_ad["feat_row"], root / "r3/fields_pfull/hgnn_graphs/test",
        tape_te, None, None, rec_by_key, args.device)

    keys = tr["pdb_path"].map(key_of).to_numpy()
    tkeys = te["pdb_path"].map(key_of).to_numpy()
    dev_json = json.loads((root / "data/dev_split/dev_split.json").read_text())
    dev_keys = set(dev_json["dev_pockets"])
    is_dev = np.asarray([k in dev_keys for k in keys], bool)
    assert set(dev_keys) <= set(keys)
    # group index for aggregation/split only
    train_groups = sorted(set(keys.tolist()))
    test_groups = sorted(set(tkeys.tolist()))
    gmap = {k: i for i, k in enumerate(train_groups)}
    tgmap = {k: i for i, k in enumerate(test_groups)}
    gidx = np.asarray([gmap[k] for k in keys], np.int32)
    tgidx = np.asarray([tgmap[k] for k in tkeys], np.int32)

    # train-only stats
    mu_fp = fp[~is_dev].mean(0).astype(np.float32)
    sd_fp = np.maximum(fp[~is_dev].std(0), 1e-3).astype(np.float32)
    mu_x = tr_lat[~is_dev].mean(0).astype(np.float32)
    sd_x = np.maximum(tr_lat[~is_dev].std(0), 1e-3).astype(np.float32)
    # c* per group (diagnostic / oracle only)
    cmeans = np.zeros((len(train_groups), 512), np.float32)
    for i, k in enumerate(train_groups):
        cmeans[i] = cstar[keys == k].mean(0)
    cmu = cmeans.mean(0).astype(np.float32)
    csd = np.maximum(cmeans.std(0), 1e-4).astype(np.float32)

    np.savez_compressed(
        out / "rows_v2.npz",
        ph=ph, fp=fp, ps=ps, coords=coords, lens=lens, coord_ok=coord_ok,
        graph_index=tr_ad["feat_row"].astype(np.int32),
        group=gidx, key=keys, pdb_path=tr["pdb_path"].to_numpy(dtype=object),
        smiles=tr["smiles"].to_numpy(dtype=object), seq=tr["pdb_sequence"].to_numpy(dtype=object),
        latent=tr_lat.astype(np.float32), cstar=cstar.astype(np.float32), is_dev=is_dev,
        fp_mean=mu_fp, fp_std=sd_fp, latent_mean=mu_x, latent_std=sd_x,
        cmean=cmeans, cmean_mean=cmu, cmean_std=csd,
    )
    np.savez_compressed(
        out / "test_rows_v2.npz",
        ph=tph, fp=tfp, ps=tps, coords=tcoords, lens=tlens, coord_ok=tcoord_ok,
        graph_index=te_ad["feat_row"].astype(np.int32),
        group=tgidx, key=tkeys, pdb_path=te["pdb_path"].to_numpy(dtype=object),
        smiles=te["smiles"].to_numpy(dtype=object), seq=te["pdb_sequence"].to_numpy(dtype=object),
        latent=te_lat.astype(np.float32), fp_mean=mu_fp, fp_std=sd_fp,
        latent_mean=mu_x, latent_std=sd_x,
    )
    manifest = dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        unit="official row / ligand-bound pocket PDB (NOT target_group representative)",
        n_train_rows=len(tr), n_train_groups=len(train_groups), n_dev_rows=int(is_dev.sum()),
        n_train_rows_used=int((~is_dev).sum()), n_test_rows=len(te), n_test_groups=len(test_groups),
        missing_train_graphs=miss, missing_test_graphs=tmiss,
        coord_ok_train=int(coord_ok.sum()), coord_ok_test=int(tcoord_ok.sum()),
        max_len_train=int(lens.max()), max_len_test=int(tlens.max()),
        fp_mean_norm=float(np.linalg.norm(mu_fp)), fp_std_mean=float(sd_fp.mean()),
        fp_source="frozen exact HGNN+MCF reproduced from r3/fields_pfull checkpoint",
        graph_source="r3/fields_pfull/hgnn_graphs/{train,test} indexed by feat_row",
        dev_split="target_group names in dev_split.json; no test group used",
        test_duplicate_groups={k: int((tkeys == k).sum()) for k in test_groups if (tkeys == k).sum() > 1},
    )
    (out / "manifest_v2.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1), flush=True)


if __name__ == "__main__":
    main()
