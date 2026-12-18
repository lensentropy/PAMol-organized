import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

root = Path('/home/jiangtao/pamol-modlab/data')
out = Path('/home/jiangtao/pamol-round912/data'); out.mkdir(parents=True, exist_ok=True)
tr = np.load(root/'rows_v2.npz', allow_pickle=True)
te = np.load(root/'test_rows_v2.npz', allow_pickle=True)
F = tr['fp'].astype(np.float64)
G = tr['group'].astype(np.int64); dev = tr['is_dev'].astype(bool)
mu = F[~dev].mean(0)
energy = float((mu**2).sum() / (F**2).sum(1).mean())
cos_mu_dev = float(np.mean((F[dev] @ mu) / (np.linalg.norm(F[dev],axis=1)*np.linalg.norm(mu)+1e-12)))
rng = np.random.default_rng(0); perm = rng.permutation(dev.sum())
wrong = F[dev][perm]
cos_wrong = float(np.mean((F[dev]*wrong).sum(1)/(np.linalg.norm(F[dev],axis=1)*np.linalg.norm(wrong,axis=1)+1e-12)))
C = F[~dev] - mu
Cc = C - C.mean(0)
cov = (Cc.T @ Cc) / max(1, len(Cc)-1)
ev = np.linalg.eigvalsh(cov); ev = np.clip(ev, 0, None); p = ev/ev.sum()
eff_rank = float(np.exp(-(p*np.log(p+1e-12)).sum()))
# centered same-row vs wrong-row cosine (same row is 1 by definition; use wrong-row)
cos_center_wrong = float(np.mean(((F[dev]-mu)*(wrong-mu)).sum(1)/(np.linalg.norm(F[dev]-mu,axis=1)*np.linalg.norm(wrong-mu,axis=1)+1e-12)))
diag = {
 'n_train_rows': int((~dev).sum()), 'n_dev_rows': int(dev.sum()), 'n_test_rows': int(len(te['fp'])),
 'raw_fp_norm_median': float(np.median(np.linalg.norm(F,axis=1))),
 'raw_fp_std_all_elements': float(F.std()),
 'train_mean_norm': float(np.linalg.norm(mu)),
 'mean_energy_fraction': energy,
 'cos_mean_to_dev_rows': cos_mu_dev,
 'cos_dev_same_raw': 1.0,
 'cos_dev_wrong_raw': cos_wrong,
 'cos_dev_wrong_centered': cos_center_wrong,
 'centered_cov_effective_rank': eff_rank,
 'unit_scale': float(np.sqrt(768)),
 'e0_raw_over_unit_median': float(np.median(np.linalg.norm(F,axis=1))/np.sqrt(768)),
 'student_gcn_fp_norm_ratio_median': 1291.706298828125,
 'student_gcn_implied_raw_norm_median': float(1291.706298828125*np.sqrt(768)),
 'note': 'fp_norm_ratio is student raw/unit, not E0 raw/unit; public-mean cause not proven'
}
(out/'fp_diagnostics.json').write_text(json.dumps(diag, indent=1))

def info(smi):
    m = Chem.MolFromSmiles(str(smi))
    if m is None: return dict(canonical=None, mw=None, heavy=None, scaffold=None)
    can = Chem.MolToSmiles(m)
    try: scaf = rdMolDescriptors.CalcMurckoScaffold(can)
    except Exception: scaf = None
    return dict(canonical=can, mw=float(Descriptors.MolWt(m)), heavy=int(m.GetNumHeavyAtoms()), scaffold=scaf)

train_smiles = [str(s) for s in tr['smiles']]
test_smiles = [str(s) for s in te['smiles']]
train_info = [info(s) for s in train_smiles]
test_info = [info(s) for s in test_smiles]
# group map, known positives
gmap = {}
for i,g in enumerate(G):
    gmap.setdefault(int(g), []).append(int(i))
group_summary = {str(g): {'n_rows': len(v), 'rows': v} for g,v in sorted(gmap.items())}
test_group = {}
for i,g in enumerate(te['group'].astype(int)):
    test_group.setdefault(int(g), []).append(int(i))
manifest = {
 'n_train_rows': int(len(G)), 'n_dev_rows': int(dev.sum()), 'n_test_rows': int(len(te['fp'])),
 'n_train_groups': len(gmap), 'n_test_groups': len(test_group),
 'test_47_rows_46_groups': len(test_group)==46 and len(te['fp'])==47,
 'test_multi_row_groups': {str(g):v for g,v in test_group.items() if len(v)>1},
 'train_group_summary': group_summary,
 'test_rows': [{'row': int(i), 'group': int(te['group'][i]), 'key': str(te['key'][i]),
                'pdb_path': str(te['pdb_path'][i]), **test_info[i]} for i in range(len(te['fp']))],
 'rules': {
   'split': 'target_group; dev groups never in train; test never used for fit/selection',
   'positive': 'row-level real complex; all rows of a group are positives for that group pocket? NO: row-level pocket-ligand exact complex; same-group multi-ligand treated as ambiguous/unknown, not automatic negative',
   'negative_random': 'different target_group + different canonical SMILES',
   'negative_hard': 'same group different ligand or similar pocket cross-pair; unknown/ambiguous, masked from main metric and reported separately',
   'near_duplicate_exclusion': 'Tanimoto >= 0.9 or same canonical SMILES excluded from negatives',
   'pretraining_overlap': 'UNKNOWN; ESM-2/ProtT5/DrugCLIP/JEPA overlap strata not yet verified',
 },
}
(out/'manifest_round912.json').write_text(json.dumps(manifest, indent=1))
np.savez_compressed(out/'manifest_rows.npz',
    row=np.arange(len(G)), group=G, is_dev=dev,
    key=np.array([str(k) for k in tr['key']], dtype=object),
    smiles=np.array([x['canonical'] or '' for x in train_info], dtype=object),
    mw=np.array([x['mw'] if x['mw'] is not None else np.nan for x in train_info], dtype=np.float32),
    heavy=np.array([x['heavy'] if x['heavy'] is not None else -1 for x in train_info], dtype=np.int32),
    scaffold=np.array([x['scaffold'] or '' for x in train_info], dtype=object))
print(json.dumps(diag, indent=1))
print('test groups', len(test_group), 'rows', len(te['fp']), 'multi', manifest['test_multi_row_groups'])
