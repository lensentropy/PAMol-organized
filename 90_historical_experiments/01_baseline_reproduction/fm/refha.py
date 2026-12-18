import csv, json
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Descriptors
RDLogger.DisableLog("rdApp.*")
man=json.load(open("/root/autodl-tmp/work/independent/manifest.json"))
rows=list(csv.DictReader(open("/root/autodl-tmp/pamol_run_now/audit/staging_test.csv")))
ha=[];q=[]
for e in man:
    s=rows[int(e["tape_row"])]["smiles"]; m=Chem.MolFromSmiles(s)
    if m: ha.append(m.GetNumHeavyAtoms()); q.append(QED.qed(m))
print("47 test reference ligands: HA median %.0f mean %.1f | QED %.3f | MW median %.0f" % (
    np.median(ha), np.mean(ha), np.mean(q),
    np.median([Descriptors.MolWt(Chem.MolFromSmiles(rows[int(e["tape_row"])]["smiles"])) for e in man])))
tr=list(csv.DictReader(open("/root/autodl-tmp/pamol_run_now/audit/staging_train.csv")))[:5000]
h2=[Chem.MolFromSmiles(r["smiles"]).GetNumHeavyAtoms() for r in tr if Chem.MolFromSmiles(r["smiles"])]
print("training ligands (first 5k): HA median %.0f mean %.1f" % (np.median(h2), np.mean(h2)))
