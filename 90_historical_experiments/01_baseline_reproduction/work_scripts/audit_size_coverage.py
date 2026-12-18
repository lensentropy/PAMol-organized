"""Why do some pockets fail? Ligand-size coverage audit.

Compares the heavy-atom size of every pocket's reference ligand against the training-set
distribution shipped with the official PAMol repo (53,268 pairs), and ranks pockets by how
far out of distribution their reference ligand is.
"""
import csv
import json
import pathlib

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REPO = pathlib.Path("/root/autodl-tmp/work/official/PAMol")
TRAIN = REPO / "data/final_filtered_train.csv"
TEST = REPO / "data/final_filtered_test.csv"
DEV = pathlib.Path("/root/autodl-tmp/pamol_run_now/experiments/pamol_v14_v20_inputs/dev_receptors.csv")
ABL = pathlib.Path("/root/autodl-tmp/pamol_run_now/experiments/pamol_pocket_ablation_v1/results.json")


def ha(smiles):
    m = Chem.MolFromSmiles(smiles)
    return m.GetNumHeavyAtoms() if m else None


def ring_aromatic(smiles):
    m = Chem.MolFromSmiles(smiles)
    if not m:
        return None, None
    ring = sum(1 for a in m.GetAtoms() if a.IsInRing())
    arom = sum(1 for a in m.GetAtoms() if a.GetIsAromatic())
    return ring / m.GetNumHeavyAtoms(), arom / m.GetNumHeavyAtoms()


train_ha = []
for r in csv.DictReader(open(TRAIN)):
    v = ha(r["smiles"])
    if v:
        train_ha.append(v)
train_ha = np.array(train_ha, dtype=int)
print(f"train pairs: {len(train_ha)}")
qs = [0, 1, 5, 25, 50, 75, 90, 95, 99, 100]
print("heavy-atom distribution (train):")
for q in qs:
    print(f"  p{q:<3} = {np.percentile(train_ha, q):.0f}")
print(f"  mean = {train_ha.mean():.1f}  sd = {train_ha.std():.1f}  max = {train_ha.max()}")
print("count above 40 HA:", int((train_ha > 40).sum()), f"({(train_ha > 40).mean()*100:.2f}%)")
print("count above 44 HA:", int((train_ha > 44).sum()), f"({(train_ha > 44).mean()*100:.3f}%)")

pct = lambda v: float((train_ha < v).mean() * 100)

print()
print("== dev pockets (11): reference ligand vs train coverage ==")
dev = list(csv.DictReader(open(DEV)))
valid = {}
ab = json.load(open(ABL))
for p in ab["arms"]["e40_matched"]:
    valid[str(p["row"])] = (p["valid"], p["attempts"])
print(f"{'row':>6} {'HA':>3} {'train_pct':>9} {'valid_e40m':>10} {'ring_frac':>9} {'arom_frac':>9}  smiles")
for r in dev:
    row = r.get("v7_row") or r.get("row")
    smi = r.get("reference_smiles", "")
    v = ha(smi)
    rf, af = ring_aromatic(smi)
    vv = valid.get(str(row), ("?", "?"))
    print(f"{row:>6} {v!s:>3} {pct(v):>8.1f}% {str(vv[0])+'/'+str(vv[1]):>10} "
          f"{rf if rf is None else round(rf,2)!s:>9} {af if af is None else round(af,2)!s:>9}  {smi[:60]}")

print()
print("== official test pockets (47) ==")
test = list(csv.DictReader(open(TEST)))
t_ha = []
for r in test:
    v = ha(r["smiles"])
    t_ha.append(v)
    print(f"{r['pdb_path'].split('/')[0][:34]:<34} HA={v!s:>3} train_pct={pct(v):>5.1f}%")
t_ha = np.array([x for x in t_ha if x], dtype=int)
print(f"\ntest ref HA: mean {t_ha.mean():.1f} median {np.median(t_ha):.0f} max {t_ha.max()} "
      f"| >44HA: {(t_ha>44).sum()}/{len(t_ha)} | >40HA: {(t_ha>40).sum()}/{len(t_ha)}")
print(f"train   HA: mean {train_ha.mean():.1f} median {np.median(train_ha):.0f} max {train_ha.max()}")
