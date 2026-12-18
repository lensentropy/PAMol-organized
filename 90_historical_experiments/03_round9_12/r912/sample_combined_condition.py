import argparse, os, json, numpy as np, pandas as pd, torch
from pmlab.data import RowData
from r912.official_pamol import G1
from r912.graph_matching import GraphMatchNet
from r912.train_combined_condition import ConcatFusion
from r912.hgnn_exact import MCFLowRank
ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',required=True); ap.add_argument('--out',required=True); ap.add_argument('--attempts',type=int,default=100); a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
ck=torch.load(a.ckpt,map_location='cpu',weights_only=False); mode=ck['mode']; r=RowData('/home/jiangtao/pamol-modlab/data')
base=GraphMatchNet('sage','nce').cuda(); base.load_state_dict(torch.load('/home/jiangtao/pamol-round912/checkpoints/encoder_sage_nce.pt',map_location='cpu',weights_only=False)['model']); base.eval()
fuse=ConcatFusion().cuda() if mode=='concat' else MCFLowRank(seq_dim=768).cuda(); g=G1(cond_dim=512).cuda(); fuse.load_state_dict(ck['fuse']); g.load_state_dict(ck.get('g_ema',ck['g'])); fuse.eval(); g.eval()
b=r.pockets.test_graph_batch('cuda'); seq=torch.from_numpy(np.asarray(np.load('/home/jiangtao/bwm-pamol/data/features/proteinbert_test_768.npy')[r.pockets.test_graph_index.astype(np.int64)],dtype=np.float32)).cuda()
with torch.no_grad():
    s=base.pocket(b['x'],b['g'],b['mask'],b['coords']); c=fuse(s,seq).repeat_interleave(a.attempts,0)
    z=torch.randn(len(c),512,device='cuda',generator=torch.Generator(device='cuda').manual_seed(0)); x=g(z,c).cpu().numpy()
x=x*r.x_std+r.x_mean; np.save(a.out+'/latents.npy',x); att=[]
for i in range(47):
    for k in range(a.attempts): att.append(dict(row_index=i,attempt=k,key=str(r.pockets.te['key'][i]),group=int(r.test_group[i])))
pd.DataFrame(att).to_csv(a.out+'/attempts.csv',index=False); print(json.dumps({'n':len(x)},indent=1))


