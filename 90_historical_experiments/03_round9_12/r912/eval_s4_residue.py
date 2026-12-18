import torch, numpy as np, json
from r912.train_s4_residue import S4Res, tok
from r912.pairs import PairData
from r912.train_matching import auroc, pr_auc
p=PairData('/home/jiangtao/pamol-modlab/data')
m=S4Res().cuda(); ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/s4_res_full/matching_s4_residue.pt',map_location='cpu',weights_only=False)
m.load_state_dict(ck['model']); m.eval()
@torch.no_grad()
def score(idx,test=False):
    ids,xyz,mask=tok(p.rows,np.asarray(idx),test=test)
    mol=torch.from_numpy(p.rows.test_x[idx] if test else p.rows.x_z[idx]).cuda()
    return m(ids,xyz,mask,mol).cpu().numpy()
pos,neg,_=p.fixed_eval(n_neg=5,seed=0); sp=score(pos); y=[];s=[]
for i,sc in zip(pos,sp):
    cand=neg[pos.index(i)]; y.append(1); s.append(float(sc)); sn=score(cand); y += [0]*len(cand); s += sn.tolist()
dev=dict(auroc=auroc(y,s),pr_auc=pr_auc(y,s),n_pos=len(pos),n_neg=len(s)-len(pos))
rng=np.random.default_rng(0); tr=p.train_idx; yt=[]; st=[]
for i in range(len(p.rows.test_smiles)):
    sps=float(score([i],test=True)[0]); cand=[]
    while len(cand)<100:
        j=int(rng.choice(tr))
        if p.rows.train_smiles[j]!=p.rows.test_smiles[i]: cand.append(j)
    sn=score(cand); yt += [1]+[0]*len(cand); st += [sps]+sn.tolist()
test=dict(auroc=auroc(yt,st),pr_auc=pr_auc(yt,st),n_pos=47,n_neg=len(st)-47)
out=dict(dev=dev,test=test); print(json.dumps(out,indent=1)); open('/home/jiangtao/pamol-round912/results/matching_s4_residue.json','w').write(json.dumps(out,indent=1))
