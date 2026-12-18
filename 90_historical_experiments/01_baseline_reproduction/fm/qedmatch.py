import csv, statistics, collections, json
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED
RDLogger.DisableLog("rdApp.*")
def load(p):
    with open(p, newline="") as f: rows=list(csv.DictReader(f, delimiter="\t"))
    ref={r["pocket"]:float(r["vina"]) for r in rows if r["pool"]=="ref"}
    pools=collections.defaultdict(list)
    for r in rows:
        if r["pool"]=="ref": continue
        m=Chem.MolFromSmiles(r["smiles"]) if r["smiles"] else None
        if not m: continue
        pools[r["pool"]].append({"vina":float(r["vina"]),"qed":QED.qed(m),
                                 "ha":m.GetNumHeavyAtoms(),"pocket":r["pocket"]})
    return ref,pools
ref,pools=load("/root/autodl-tmp/work/fm/scores.tsv")
print("refs mean vina %.2f" % statistics.mean(ref.values()))
for pool,items in pools.items():
    ha=sum(1 for x in items if x["vina"]<ref[x["pocket"]])/len(items)
    q=statistics.mean([x["qed"] for x in items])
    print(f"{pool:10s} n={len(items):4d} QED={q:.3f} HA={statistics.mean([x['ha'] for x in items]):.0f} vina={statistics.mean([x['vina'] for x in items]):+.2f} high_aff={ha:.3f}")
    for lo,hi in [(0.4,0.6),(0.6,0.7),(0.7,0.8),(0.8,1.0)]:
        sel=[x for x in items if lo<=x["qed"]<hi]
        if len(sel)<10: continue
        print(f"     QED {lo}-{hi}: n={len(sel):4d} vina={statistics.mean([x['vina'] for x in sel]):+.2f} "
              f"high_aff={sum(1 for x in sel if x['vina']<ref[x['pocket']])/len(sel):.3f}")
