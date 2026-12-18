"""Generate candidates for the independent test pockets (V2 frozen pipeline, retrieval conditions).

The independent pockets have no `adapter_data` feature cache, so donor selection uses the TAPE
sequence embedding space: the K nearest *distinct* training pockets donate their ligands' inversion
targets c*, filtered by the same QED/LogP screen used for V2. Generation is the released frozen
generator at z=0.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

W = Path("/root/autodl-tmp/work")
REPO = W / "official/PAMol"
sys.path.insert(0, str(REPO))
from models.Generator import C_Generator  # noqa: E402

FEAT = Path("/root/autodl-tmp/pamol_run_now/features")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--per-pocket", type=int, default=256)
    ap.add_argument("--min-qed", type=float, default=0.75)
    ap.add_argument("--logp-range", default="-0.4,5.6")
    ap.add_argument("--out", default=str(W / "independent/generated/matched"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    man = json.loads((W / "independent/manifest.json").read_text())
    tape_test = np.load(FEAT / "proteinbert_test_768.npy", mmap_mode="r")
    tape_train = np.load(FEAT / "proteinbert_train_768.npy", mmap_mode="r")
    c_star = np.load(W / "inversion/c_star_train.npy", mmap_mode="r")
    rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
    keys = np.array([r["pdb_path"].split("/")[0] for r in rows])

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, QED
    RDLogger.DisableLog("rdApp.*")
    lo, hi = [float(x) for x in args.logp_range.split(",")]
    allowed = np.zeros(len(rows), dtype=bool)
    for i, r in enumerate(rows):
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        allowed[i] = QED.qed(m) >= args.min_qed and lo <= Descriptors.MolLogP(m) <= hi
    print(f"donor ligands passing screen: {allowed.sum()}", flush=True)

    # TAPE train has 99,981 rows (staging set); our official rows are a 53,268 subset
    feat_row = np.load(W / "adapter_data/train.npz")["feat_row"]
    inv = {int(fr): i for i, fr in enumerate(feat_row)}
    tn = np.asarray(tape_train, dtype=np.float32)
    tn = tn / (np.linalg.norm(tn, axis=1, keepdims=True) + 1e-9)

    g = C_Generator.load(f"{REPO}/storage/cross_dock/mol_cross/2000_generator.pth").to(device).eval()
    lat, ids = [], []
    for n, e in enumerate(man):
        q = np.asarray(tape_test[e["tape_row"]], dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        sim = tn @ q
        order = np.argsort(-sim)
        seen, chosen = set(), []
        for jt in order:
            j = inv.get(int(jt))
            if j is None or not allowed[j] or keys[j] in seen:
                continue
            seen.add(keys[j])
            chosen.append(int(j))
            if len(chosen) == args.k:
                break
        cond = np.asarray(c_star[chosen], dtype=np.float32)
        pick = np.resize(cond, (args.per_pocket, 512))
        with torch.no_grad():
            z = torch.zeros(args.per_pocket, 512, device=device)
            out = g.model(torch.cat([z, torch.from_numpy(pick).to(device)], 1))
        lat.append(out.cpu().numpy())
        ids.append(np.full(args.per_pocket, n, dtype=np.int32))
        if (n + 1) % 10 == 0:
            print(f"{n+1}/{len(man)} | top1 tape sim {sim.max():.3f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "latents.npy", np.concatenate(lat).astype(np.float32))
    np.save(out / "pocket_index.npy", np.concatenate(ids))
    (W / "independent/generated/keys.json").write_text(json.dumps(
        [e["key"] for e in man], indent=1))
    print("saved", np.concatenate(lat).shape, "->", out)


if __name__ == "__main__":
    main()
