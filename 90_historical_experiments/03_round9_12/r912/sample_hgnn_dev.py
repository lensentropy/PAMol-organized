import argparse, json, numpy as np, pandas as pd, torch
from pmlab.data import RowData
from r912.hgnn_exact import HGNN768, MCFLowRank
from r912.official_pamol import G1
ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',required=True); ap.add_argument('--out',required=True); ap.add_argument('--per',type=int,default=10); a=ap.parse_args()
r=RowData('/home/jiangtao/pamol-modlab/data'); dev=np.flatnonzero(r.is_dev); chosen=[]; seen=set()
for i in dev:
    g=int(r.group[i])
    if g not in seen: seen.add(g); chosen.append(int(i))
    if len(chosen)>=100: break
idx=np.array(chosen); b=r.pockets.graph_batch(idx,'cuda'); seq=torch.from_numpy(np.asarray(np.load('/home/jiangtao/bwm-pamol/data/features/proteinbert_train_768.npy',mmap_mode='r')[r.pockets.graph_index[idx]],dtype=np.float32)).cuda()
ck=torch.load(a.ckpt,map_location='cpu',weights_only=False); h=HGNN768().cuda(); mcf=MCFLowRank().cuda(); g=G1(cond_dim=512).cuda(); h.load_state_dict(ck['h']); mcf.load_state_dict(ck['mcf']); g.load_state_dict(ck.get('g_ema',ck['g'])); h.eval(); mcf.eval(); g.eval()
with torch.no_grad():
    c=mcf(h(b['x'],b['g'],b['mask']),seq); c=c.repeat_interleave(a.per,0); z=torch.randn(len(c),512,device='cuda',generator=torch.Generator(device='cuda').manual_seed(0)); x=g(z,c).cpu().numpy()
x=x*r.x_std+r.x_mean; np.save(a.out+'/latents.npy',x)
att=[]
for k,i in enumerate(idx):
    for j in range(a.per): att.append(dict(row_index=int(i),attempt=j,key=str(r.pockets.train_keys[i]),group=int(r.group[i])))
pd.DataFrame(att).to_csv(a.out+'/attempts.csv',index=False); print(json.dumps({'n':len(x)},indent=1))
