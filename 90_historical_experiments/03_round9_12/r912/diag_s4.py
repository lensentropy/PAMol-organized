import json, numpy as np, torch
from r912.train_s4_residue import S4Res, tok
from r912.pairs import PairData
from r912.train_matching import auroc
p=PairData('/home/jiangtao/pamol-modlab/data'); ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/s4_res_full/matching_s4_residue.pt',map_location='cpu',weights_only=False)
m=S4Res(); m.load_state_dict(ck['model']); m.cuda().eval()
pos,neg,hard=p.fixed_eval(n_neg=1,n_hard=5,seed=0)
def score(idx,test=False):
    ids,xyz,mask=tok(p.rows,idx,test); mol=torch.from_numpy(p.rows.x_z[idx]).cuda();
    with torch.no_grad(): return m(ids,xyz,mask,mol).cpu().numpy()
sp=score(pos); sn=score([x[0] for x in neg]); sh=score([x for h in hard for x in h])
print(json.dumps({'pos_mean':float(sp.mean()),'pos_std':float(sp.std()),'neg_mean':float(sn.mean()),'neg_std':float(sn.std()),
 'hard_mean':float(sh.mean()),'hard_std':float(sh.std()),'auroc':float(auroc(np.r_[np.ones(len(sp)),np.zeros(len(sh))],np.r_[sp,sh])),
 'pair_delta':float((sp-sn).mean())},indent=1))
# gradient of score output wrt score layer
ids,xyz,mask=tok(p.rows,pos[:8]); mol=torch.from_numpy(p.rows.x_z[pos[:8]]).cuda(); m.train(); out=m(ids,xyz,mask,mol).sum(); out.backward()
g=m.score[0].weight.grad; print('score_grad_norm',float(g.norm()) if g is not None else None)


