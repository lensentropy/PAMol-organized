import json
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Descriptors
RDLogger.DisableLog("rdApp.*")
s=json.load(open("/root/autodl-tmp/work/fm/pools/v1_gan/smiles.json"))
mols=[Chem.MolFromSmiles(x) for x in s]
val=[m for m in mols if m]
print(json.dumps({
 "n": len(s), "validity": round(len(val)/len(s),4),
 "ha_median": float(np.median([m.GetNumHeavyAtoms() for m in val])),
 "ha_mean": round(float(np.mean([m.GetNumHeavyAtoms() for m in val])),2),
 "qed": round(float(np.mean([QED.qed(m) for m in val])),3),
 "mw_median": round(float(np.median([Descriptors.MolWt(m) for m in val])),0),
}, indent=1))
