import argparse, json, numpy as np, pandas as pd, torch
from pmlab.data import RowData
from r912.official_pamol import G1
from r912.train_condition_variants import Variant
import os
ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',required=True); ap.add_argument('--out',required=True); a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
r=RowData('/home/jiangtao/pamol-modlab/data'); ck=torch.load(a.ckpt,map_location='cpu',weights_only=False); enc=Variant(ck['mode']).cuda(); g=G1(cond_dim=512).cuda(); enc.load_state_dict(ck['enc']); g.load_state_dict(ck['g']); enc.eval(); g.eval()
b=r.pockets.test_graph_batch('cuda'); seq=torch.from_numpy(np.asarray(np.load('/home/jiangtao/bwm-pamol/data/features/proteinbert_test_768.npy')[r.pockets.test_graph_index.astype(np.int64)],dtype=np.float32)).cuda()
with torch.no_grad():
    c=enc(b,seq).repeat_interleave(100,0); z=torch.randn(len(c),512,device='cuda',generator=torch.Generator(device='cuda').manual_seed(0)); x=g(z,c).cpu().numpy()
x=x*r.x_std+r.x_mean; np.save(a.out+'/latents.npy',x)
att=[]
for i in range(47):
    for k in range(100): att.append(dict(row_index=i,attempt=k,key=str(r.pockets.te['key'][i]),group=int(r.test_group[i])))
pd.DataFrame(att).to_csv(a.out+'/attempts.csv',index=False); print(json.dumps({'n':len(x),'mean':float(x.mean()),'std':float(x.std())},indent=1))

