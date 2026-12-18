"""Decode grouped latents and report the paper-style metric set per pocket group."""
import argparse
import glob
import json
import os
from pathlib import Path
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, AllChem, Descriptors

RDLogger.DisableLog("rdApp.*")
REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from ddc_pub import ddc_v3 as ddc  # noqa: E402

# SA score: the repo's copy needs fpscores.pkl.gz which was never shipped; use RDKit's contrib
# implementation (ships with the wheel) and fall back to the repo copy if present.
from rdkit.Chem import RDConfig  # noqa: E402

_contrib = os.path.join(RDConfig.RDContribDir, "SA_Score")
if os.path.isdir(_contrib) and _contrib not in sys.path:
    sys.path.insert(0, _contrib)
try:
    import sascorer  # noqa: E402
except Exception:  # noqa: BLE001
    import importlib.util  # noqa: E402

    _spec = importlib.util.spec_from_file_location("pamol_sascorer", f"{REPO}/evaluation/sascorer.py")
    sascorer = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sascorer)

MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"


def decode_all(model, latents, temp=0.0):
    out = []
    n = len(latents)
    for i in range(0, n, 256):
        chunk = latents[i:i + 256]
        if len(chunk) < 256:
            pad = np.repeat(chunk[-1:], 256 - len(chunk), axis=0)
            got, _ = model.predict_batch(np.concatenate([chunk, pad], axis=0), temp=temp)
            out.extend(got[:n - i])
        else:
            got, _ = model.predict_batch(chunk, temp=temp)
            out.extend(got)
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/root/autodl-tmp/work/testgen")
    ap.add_argument("--temp", type=float, default=0.0)
    args = ap.parse_args()

    model = ddc.DDC(model_name=MODEL)
    summary = {}
    for sub in sorted(glob.glob(os.path.join(args.dir, "*", "latents.npy"))):
        tag = Path(sub).parent.name
        lat = np.load(sub)
        ids = np.load(Path(sub).parent / "pocket_index.npy")
        if lat.ndim == 2:
            lat = lat[:, None, :]
        smiles = decode_all(model, lat.astype(np.float32), args.temp)

        per = {}
        for pid in np.unique(ids):
            sel = [smiles[i] for i in np.flatnonzero(ids == pid)]
            mols = [Chem.MolFromSmiles(s) for s in sel if s]
            mols = [m for m in mols if m is not None]
            if not mols:
                per[int(pid)] = {"n": len(sel), "valid": 0}
                continue
            fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in mols]
            sims = []
            for a in range(len(fps)):
                for b in range(a + 1, len(fps)):
                    sims.append(DataStructs.TanimotoSimilarity(fps[a], fps[b]))
            per[int(pid)] = {
                "n": len(sel), "valid": len(mols),
                "qed": round(float(np.mean([QED.qed(m) for m in mols])), 4),
                "sa": round(float(np.mean([sascorer.calculateScore(m) for m in mols])), 4),
                "logp": round(float(np.mean([Descriptors.MolLogP(m) for m in mols])), 3),
                "ha": float(np.median([m.GetNumHeavyAtoms() for m in mols])),
                "diversity": round(1 - float(np.mean(sims)), 4) if sims else None,
                "canon": [Chem.MolToSmiles(m) for m in mols],
            }

        vals = [v for v in per.values() if v.get("valid")]
        agg = {
            "pockets": len(per), "pockets_with_valid": len(vals),
            "valid_rate": round(sum(v["valid"] for v in per.values()) / len(ids), 4),
            "qed_mean": round(float(np.mean([v["qed"] for v in vals])), 4) if vals else None,
            "sa_mean": round(float(np.mean([v["sa"] for v in vals])), 4) if vals else None,
            "logp_mean": round(float(np.mean([v["logp"] for v in vals])), 3) if vals else None,
            "diversity_mean": round(float(np.mean([v["diversity"] for v in vals if v["diversity"]])), 4),
            "ha_median": float(np.median([v["ha"] for v in vals])) if vals else None,
            "qed_per_attempt": round(float(np.mean([v["qed"] * v["valid"] / v["n"] for v in vals])), 4) if vals else None,
        }
        summary[tag] = {"aggregate": agg, "per_pocket": per}
        print(tag, json.dumps(agg), flush=True)

    (Path(args.dir) / f"metrics_t{args.temp}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
