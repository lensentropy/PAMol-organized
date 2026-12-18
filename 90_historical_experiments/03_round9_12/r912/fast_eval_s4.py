import torch, numpy as np, json
from r912.train_s4_residue import S4Res, A2I
from r912.pairs import PairData
from r912.train_matching import auroc, pr_auc
p=PairData('/home/jiangtao/pamol-modlab/data'); r=p.rows
def prep(split):
    seqs=r.pockets.tr['seq'] if split=='tr' else r.pockets.te['seq']
    coords=r.pockets.tr['coords'] if split=='tr' else r.pockets.te['coords']
    lens=r.pockets.tr['lens'] if split=='tr' else r.pockets.te['lens']
    N=len(seqs); L=128; ids=np.full((N,L),21,np.int64); xyz=np.zeros((N,L,3),np.float32); mask=np.zeros((N,L),bool)
    for i in range(N):
        s=str(seqs[i]); n=min(int(lens[i]),L,len(s)); ids[i,:n]=[A2I.get(c,20) for c in s[:n]]; xyz[i,:n]=coords[i,:n]; mask[i,:n]=True
    return torch.from_numpy(ids),torch.from_numpy(xyz),torch.from_numpy(mask)
tri,trx,trm=prep('tr'); tei,tex,tem=prep('te')
m=S4Res().cuda(); ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/s4_res_full/matching_s4_residue.pt',map_location='cpu',weights_only=False); m.load_state_dict(ck['model']); m.eval()
@torch.no_grad()
def score(idx,test=False,bs=128):
    ids,xyz,mask=(tei,tex,tem) if test else (tri,trx,trm); out=[]
    for k in range(0,len(idx),bs):
        ii=np.asarray(idx[k:k+bs]); mol=torch.from_numpy((r.test_x if test else r.x_z)[ii]).cuda()
        out.append(m(ids[ii].cuda(),xyz[ii].cuda(),mask[ii].cuda(),mol).cpu().numpy())
    return np.concatenate(out)
pos,neg,_=p.fixed_eval(n_neg=5,seed=0); sp=score(pos); y=[];s=[]
for i,sc in zip(pos,sp):
    cand=neg[pos.index(i)]; y.append(1); s.append(float(sc)); sn=score(cand); y += [0]*len(cand); s += sn.tolist()
dev=dict(auroc=auroc(y,s),pr_auc=pr_auc(y,s),n_pos=len(pos),n_neg=len(s)-len(pos))
rng=np.random.default_rng(0); trn=p.train_idx; yt=[]; st=[]
for i in range(len(r.test_smiles)):
    sps=float(score([i],test=True)[0]); cand=[]
    while len(cand)<100:
        j=int(rng.choice(trn))
        if r.train_smiles[j]!=r.test_smiles[i]: cand.append(j)
    sn=score(cand); yt += [1]+[0]*len(cand); st += [sps]+sn.tolist()
test=dict(auroc=auroc(yt,st),pr_auc=pr_auc(yt,st),n_pos=47,n_neg=len(st)-47)
out=dict(dev=dev,test=test); print(json.dumps(out,indent=1)); open('/home/jiangtao/pamol-round912/results/matching_s4_residue.json','w').write(json.dumps(out,indent=1))
