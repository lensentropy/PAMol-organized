import argparse, json, numpy as np, torch
from pmlab.data import RowData
from r912.hgnn_exact import HGNN768, MCFLowRank
from r912.official_pamol import G1

def mmd2(a,b):
    d=((a[:,None]-b[None])**2).sum(-1); bw=d.median().clamp(min=1e-6)
    k=lambda x,y: torch.exp(-((x[:,None]-y[None])**2).sum(-1)/bw)
    return k(a,a).mean()+k(b,b).mean()-2*k(a,b).mean()

ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',required=True); ap.add_argument('--n-groups',type=int,default=100); ap.add_argument('--per',type=int,default=10); a=ap.parse_args()
r=RowData('/home/jiangtao/pamol-modlab/data'); dev=np.flatnonzero(r.is_dev); chosen=[]; seen=set()
for i in dev:
    g=int(r.group[i])
    if g not in seen: seen.add(g); chosen.append(int(i))
    if len(chosen)>=a.n_groups: break
idx=np.array(chosen); b=r.pockets.graph_batch(idx,'cuda'); seq=np.asarray(np.load('/home/jiangtao/bwm-pamol/data/features/proteinbert_train_768.npy',mmap_mode='r')[r.pockets.graph_index[idx]],dtype=np.float32); seq=torch.from_numpy(seq).cuda()
ck=torch.load(a.ckpt,map_location='cpu',weights_only=False); h=HGNN768().cuda(); mcf=MCFLowRank().cuda(); g=G1(cond_dim=512).cuda(); h.load_state_dict(ck['h']); mcf.load_state_dict(ck['mcf']); g.load_state_dict(ck.get('g_ema',ck['g'])); h.eval(); mcf.eval(); g.eval()
with torch.no_grad():
    c=mcf(h(b['x'],b['g'],b['mask']),seq); c=c.repeat_interleave(a.per,0); z=torch.randn(len(c),512,device='cuda',generator=torch.Generator(device='cuda').manual_seed(0)); fake=g(z,c).cpu(); real=torch.from_numpy(r.x_z[idx]); out={'n_groups':len(idx),'mmd2':float(mmd2(fake,real)),'fake_norm':float(fake.norm(dim=1).mean()),'real_norm':float(real.norm(dim=1).mean())}
print(json.dumps(out,indent=1)); open('/home/jiangtao/pamol-round912/results/hgnn_dev_eval.json','w').write(json.dumps(out,indent=1))
