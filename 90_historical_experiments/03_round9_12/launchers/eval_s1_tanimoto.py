import json, numpy as np, torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
from r912.matching_models import MatchingNet
from r912.train_matching import auroc, pr_auc
from pmlab.data import RowData
M=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)
torch.manual_seed(0); np.random.seed(0)
rows=RowData('/home/jiangtao/pamol-modlab/data')
ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/matching_s1_multi.pt',map_location='cpu',weights_only=False)
m=MatchingNet('s1').cuda(); m.load_state_dict(ck['model']); m.eval()
seq=torch.from_numpy(rows.pockets.caches['esm2_640'][0]).cuda()
mol=torch.from_numpy(rows.x_z).cuda()
seqte=torch.from_numpy(rows.pockets.caches['esm2_640'][1]).cuda()
molte=torch.from_numpy((rows.test_x-rows.x_mean)/rows.x_std).cuda()
tr=np.flatnonzero(~rows.is_dev); rng=np.random.default_rng(0)
y=[]; s=[]; filt=[]
with torch.no_grad():
  for i in range(len(molte)):
    fp=M.GetFingerprint(Chem.MolFromSmiles(rows.test_smiles[i]))
    cand=[]
    while len(cand)<100:
      j=int(rng.choice(tr))
      if rows.group[j]==j: pass
      if rows.train_smiles[j]==rows.test_smiles[i]: continue
      fpj=M.GetFingerprint(Chem.MolFromSmiles(rows.train_smiles[j]))
      if DataStructs.TanimotoSimilarity(fp,fpj)>=0.9: continue
      cand.append(j)
      if len(cand)>5000: break
    sp=float(m(seqte[i:i+1],molte[i:i+1])[0])
    sn=m(seqte[i:i+1].repeat(len(cand),1),mol[torch.tensor(cand).cuda()]).cpu().numpy()
    y += [1]+[0]*len(cand); s += [sp]+sn.tolist(); filt.append(len(cand))
out=dict(auroc=auroc(y,s),pr_auc=pr_auc(y,s),n_pos=len(molte),n_neg=len(s)-len(molte),near_dup_filter='Tanimoto>=0.9 excluded',min_neg=min(filt))
print(json.dumps(out,indent=1)); open('/home/jiangtao/pamol-round912/results/matching_s1_multi_test_tanimoto.json','w').write(json.dumps(out,indent=1))

