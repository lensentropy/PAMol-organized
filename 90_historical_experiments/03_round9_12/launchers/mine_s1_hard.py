import json, numpy as np, torch
from r912.matching_models import MatchingNet
from r912.pairs import PairData
rows=PairData('/home/jiangtao/pamol-modlab/data')
ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/matching_s1_multi.pt',map_location='cpu',weights_only=False)
m=MatchingNet('s1').cuda(); m.load_state_dict(ck['model']); m.eval()
seq=torch.from_numpy(rows.cache).cuda(); mol=torch.from_numpy(rows.rows.x_z).cuda()
def enc_all(net,x,bs=512):
    out=[]
    with torch.no_grad():
        for i in range(0,len(x),bs): out.append(torch.nn.functional.normalize(net(x[i:i+bs]),dim=-1).cpu())
    return torch.cat(out)
P=enc_all(m.pocket,seq); M=enc_all(m.mol,mol)
tr=rows.train_idx; rng=np.random.default_rng(0); K=8; C=200
hard=np.zeros((len(tr),K),dtype=np.int64)
for k,i in enumerate(tr):
    cand=[]
    while len(cand)<C:
        j=int(rng.choice(tr))
        if rows.group[j]!=rows.group[i] and rows.smiles[j]!=rows.smiles[i]: cand.append(j)
    s=(P[i][None]*M[torch.tensor(cand)]).sum(1)
    top=torch.topk(s,K).indices.numpy()
    hard[k]=np.asarray(cand)[top]
np.save('/home/jiangtao/pamol-round912/data/hard_neg_s1.npy',hard)
print(json.dumps({'n':int(len(tr)),'k':K,'mean_hard_score':float((P[tr][:,None]*M[torch.from_numpy(hard)]).sum(-1).mean())},indent=1))
