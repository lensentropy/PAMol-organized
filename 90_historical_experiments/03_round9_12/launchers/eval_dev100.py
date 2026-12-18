import json, numpy as np, torch
from r912.matching_models import MatchingNet
from r912.train_matching import auroc, pr_auc
from pmlab.data import RowData
torch.manual_seed(0); np.random.seed(0)
rows=RowData('/home/jiangtao/pamol-modlab/data')
ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/matching_s1.pt',map_location='cpu',weights_only=False)
m=MatchingNet('s1').cuda(); m.load_state_dict(ck['model']); m.eval()
seq=torch.from_numpy(rows.pockets.caches['esm2_640'][0]).cuda()
mol=torch.from_numpy(rows.x_z).cuda()
dev=np.flatnonzero(rows.is_dev); tr=np.flatnonzero(~rows.is_dev)
rng=np.random.default_rng(0); y=[]; s=[]
with torch.no_grad():
  for i in dev:
    sp=float(m(seq[i:i+1],mol[i:i+1])[0])
    cand=[]
    while len(cand)<100:
      j=int(rng.choice(tr))
      if rows.group[j]!=rows.group[i] and rows.train_smiles[j]!=rows.train_smiles[i]: cand.append(j)
    sn=m(seq[i:i+1].repeat(len(cand),1),mol[torch.tensor(cand).cuda()]).cpu().numpy()
    y += [1]+[0]*len(cand); s += [sp]+sn.tolist()
print(json.dumps(dict(auroc=auroc(y,s),pr_auc=pr_auc(y,s),n_pos=len(dev),n_neg=len(s)-len(dev)),indent=1))
open(f'/home/jiangtao/pamol-round912/results/matching_{kind}_dev100.json','w').write(json.dumps(dict(auroc=auroc(y,s),pr_auc=pr_auc(y,s),n_pos=len(dev),n_neg=len(s)-len(dev)),indent=1))


