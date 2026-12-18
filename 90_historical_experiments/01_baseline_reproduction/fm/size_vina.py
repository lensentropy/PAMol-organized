import json, glob, re, collections
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
W="/root/autodl-tmp/work/fm/pools/res_ot"
lat=json.load(open(W+"/smiles.json"))
ids=np.load(W+"/pocket_index.npy")
pat=re.compile(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)")
ha=[];vi=[]
for i,s in enumerate(lat):
    if not s: continue
    m=Chem.MolFromSmiles(s)
    if m is None: continue
    import hashlib
    h=hashlib.md5(s.encode()).hexdigest()[:12]
    row=int(ids[i]); f=f"{W}/p{row}/{h}_out.pdbqt"
    try: txt=open(f,errors="replace").read()
    except OSError: continue
    mm=pat.search(txt)
    if not mm: continue
    ha.append(m.GetNumHeavyAtoms()); vi.append(float(mm.group(1)))
ha=np.array(ha); vi=np.array(vi)
print("paired molecules:", len(ha))
print("HA quartiles:", np.percentile(ha,[25,50,75]).round(1))
for lo,hi in [(0,12),(12,15),(15,18),(18,22),(22,60)]:
    m=(ha>=lo)&(ha<hi)
    if m.sum(): print(f"  HA {lo:2d}-{hi:2d}: n={m.sum():3d}  vina={vi[m].mean():+.2f}")
print("pearson(HA, vina) = %.3f" % np.corrcoef(ha,vi)[0,1])
