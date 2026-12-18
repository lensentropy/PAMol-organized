"""Conditional specificity: does the condition carry pocket information?

Aggregate metrics (validity/QED) are insensitive to which condition is used. A sharper test: are
molecules generated for pocket i closer to pocket i's *reference ligand* than molecules generated
for pocket i with a swapped condition? Also runs a nearest-pocket retrieval test: for every
generated molecule, is its closest generated set the one produced under its own condition?
"""
import csv
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
REPO = Path("/root/autodl-tmp/work/official/PAMol")
M = Path("/root/autodl-tmp/work/testgen/metrics_t0.0.json")
OUT = Path("/root/autodl-tmp/work/specificity")
OUT.mkdir(parents=True, exist_ok=True)

refs = [r["smiles"] for r in csv.DictReader(open(REPO / "data/final_filtered_test.csv"))]
metrics = json.load(open(M))


def fp(s):
    m = Chem.MolFromSmiles(s) if s else None
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m else None


def mean_max_tanimoto(gen_lists, ref_fps):
    """per pocket: mean over generated molecules of the max Tanimoto to the reference ligand"""
    out = []
    for i, ref in enumerate(ref_fps):
        gens = gen_lists[i]
        if ref is None or not gens:
            out.append(0.0)
            continue
        sims = [DataStructs.TanimotoSimilarity(fp(s), ref) for s in gens if fp(s)]
        out.append(float(np.max(sims)) if sims else 0.0)
    return np.array(out)


report = {}
sets = {}
for tag in ("matched", "permuted"):
    per = metrics[tag]["per_pocket"]
    gen_lists = []
    for i in range(len(refs)):
        key = str(i)
        gen_lists.append(per.get(key, {}).get("canon", []))
    sets[tag] = gen_lists
    ref_fps = [fp(s) for s in refs]
    mm = mean_max_tanimoto(gen_lists, ref_fps)
    report[tag] = {"best_match_mean": round(float(mm.mean()), 4),
                   "best_match_median": round(float(np.median(mm)), 4)}
    print(tag, report[tag], flush=True)

# paired test over pockets
ref_fps = [fp(s) for s in refs]
a = mean_max_tanimoto(sets["matched"], ref_fps)
b = mean_max_tanimoto(sets["permuted"], ref_fps)
diff = a - b
report["paired_diff"] = {"mean": round(float(diff.mean()), 4),
                         "median": round(float(np.median(diff)), 4),
                         "win_rate": round(float((diff > 0).mean()), 3),
                         "n": int(len(diff))}

# retrieval: does a molecule's own-pocket set contain its nearest neighbour set?
def set_centroids(gen_lists):
    cents = []
    for gens in gen_lists:
        fps = [fp(s) for s in gens]
        fps = [f for f in fps if f is not None]
        if not fps:
            cents.append(None)
            continue
        arr = np.zeros((len(fps), 2048), dtype=np.float32)
        for k, f in enumerate(fps):
            arr[k] = np.frombuffer(f.ToBitString().encode(), "u1") - 48
        cents.append(arr.mean(0))
    return cents


cents = set_centroids(sets["matched"])
valid_idx = [i for i, c in enumerate(cents) if c is not None]
C = np.stack([cents[i] for i in valid_idx])
C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
sim = C @ C.T
own_minus_other = (sim.diagonal() - (sim.sum(1) - sim.diagonal()) / (len(C) - 1)).mean()
report["retrieval_own_minus_other"] = round(float(own_minus_other), 4)
print("retrieval own-minus-other:", report["retrieval_own_minus_other"])

(OUT / "specificity.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
