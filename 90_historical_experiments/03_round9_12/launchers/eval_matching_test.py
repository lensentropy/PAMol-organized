import json, sys, numpy as np, torch
from r912.matching_models import MatchingNet
from r912.train_matching import auroc, pr_auc
from pmlab.data import RowData

torch.manual_seed(0); np.random.seed(0)
rows = RowData('/home/jiangtao/pamol-modlab/data')
ckpath = sys.argv[1] if len(sys.argv) > 1 else '/home/jiangtao/pamol-round912/checkpoints/matching_s1.pt'
kind = sys.argv[2] if len(sys.argv) > 2 else 's1'
ck = torch.load(ckpath, map_location='cpu', weights_only=False)
m = MatchingNet(kind).cuda(); m.load_state_dict(ck['model']); m.eval()
seq_te = torch.from_numpy(rows.pockets.caches['esm2_640'][1]).cuda()
mol_te = torch.from_numpy((rows.test_x - rows.x_mean) / rows.x_std).cuda()
seq_tr = rows.pockets.caches['esm2_640'][0]
mol_tr = (rows.x - rows.x_mean) / rows.x_std
rng = np.random.default_rng(0)
group = rows.group
y, s, yh, sh = [], [], [], []
with torch.no_grad():
    for i in range(len(mol_te)):
        sp = float(m(seq_te[i:i+1], mol_te[i:i+1])[0])
        # 100 random train negatives; exclude exact canonical SMILES
        cand = rng.choice(len(mol_tr), size=200, replace=False)
        cand = [int(j) for j in cand if rows.train_smiles[j] != rows.test_smiles[i]][:100]
        sn = m(seq_te[i:i+1].repeat(len(cand),1), torch.from_numpy(mol_tr[cand]).cuda()).cpu().numpy()
        y += [1] + [0]*len(cand); s += [sp] + sn.tolist()
        # hard: same test group other row if exists, else train negatives
        same = [j for j in range(len(mol_te)) if j != i and rows.test_group[j] == rows.test_group[i]]
        hard_mol = mol_te[same] if same else torch.from_numpy(mol_tr[cand[:5]]).cuda()
        shs = m(seq_te[i:i+1].repeat(len(hard_mol),1), hard_mol).cpu().numpy()
        yh += [1] + [0]*len(hard_mol); sh += [sp] + shs.tolist()
out = dict(auroc=auroc(y,s), pr_auc=pr_auc(y,s), hard_auroc=auroc(yh,sh),
           hard_pr_auc=pr_auc(yh,sh), n_pos=len(mol_te), n_neg=len(s)-len(mol_te),
           note='test 47 positives; negatives from train rows; exact SMILES excluded; near-duplicate Tanimoto not excluded')
print(json.dumps(out, indent=1))
open('/home/jiangtao/pamol-round912/results/matching_test_s1.json','w').write(json.dumps(out,indent=1))


