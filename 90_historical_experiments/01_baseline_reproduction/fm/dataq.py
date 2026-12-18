import csv, json
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Descriptors
RDLogger.DisableLog("rdApp.*")
def stats(path, col="smiles", n=6000):
    rows=list(csv.DictReader(open(path)))[:n]
    q=[];ha=[]
    for r in rows:
        m=Chem.MolFromSmiles(r[col]) if r.get(col) else None
        if m: q.append(QED.qed(m)); ha.append(m.GetNumHeavyAtoms())
    return np.array(q), np.array(ha)
q1,ha1 = stats("/root/autodl-tmp/work/official/PAMol/data/final_filtered_train.csv")
print("paper filtered set : n=%d QED=%.3f HA=%.0f" % (len(q1), q1.mean(), np.median(ha1)))
q2,ha2 = stats("/root/autodl-tmp/pamol_run_now/audit/staging_train.csv")
print("our staging set    : n=%d QED=%.3f HA=%.0f" % (len(q2), q2.mean(), np.median(ha2)))
for name,path in (("reenc(ours)","/root/autodl-tmp/work/fm/pools/main_g27/smiles.json"),):
    s=json.load(open(path)); qs=[QED.qed(Chem.MolFromSmiles(x)) for x in s if x and Chem.MolFromSmiles(x)]
    hs=[Chem.MolFromSmiles(x).GetNumHeavyAtoms() for x in s if x and Chem.MolFromSmiles(x)]
    print("OUR generated      : n=%d QED=%.3f HA=%.0f" % (len(qs), np.mean(qs), np.median(hs)))
s=json.load(open("/root/autodl-tmp/work/fm/pools/v1_gan/smiles.json"))
qs=[QED.qed(Chem.MolFromSmiles(x)) for x in s if x and Chem.MolFromSmiles(x)]
hs=[Chem.MolFromSmiles(x).GetNumHeavyAtoms() for x in s if x and Chem.MolFromSmiles(x)]
print("V1 generated       : n=%d QED=%.3f HA=%.0f" % (len(qs), np.mean(qs), np.median(hs)))
