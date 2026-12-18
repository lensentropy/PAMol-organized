import json, numpy as np, pandas as pd, torch
from pmlab.data import RowData
from r912.hgnn_exact import HGNN768, MCFLowRank
from r912.official_pamol import G1
ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/official_hgnn/model.pt',map_location='cpu',weights_only=False)
r=RowData('/home/jiangtao/pamol-modlab/data'); b=r.pockets.test_graph_batch('cuda')
pb=np.load('/home/jiangtao/bwm-pamol/data/features/proteinbert_test_768.npy'); seq=torch.from_numpy(np.asarray(pb[r.pockets.test_graph_index.astype(np.int64)],dtype=np.float32)).cuda()
h=HGNN768().cuda(); mcf=MCFLowRank().cuda(); g=G1(cond_dim=512).cuda(); h.load_state_dict(ck['h']); mcf.load_state_dict(ck['mcf']); g.load_state_dict(ck.get('g_ema',ck['g'])); h.eval(); mcf.eval(); g.eval()
with torch.no_grad():
    c=mcf(h(b['x'],b['g'],b['mask']),seq); c=c.repeat_interleave(100,0); z=torch.randn(len(c),512,device='cuda',generator=torch.Generator(device='cuda').manual_seed(0)); x=g(z,c).cpu().numpy()
x=x*r.x_std+r.x_mean; np.save('/home/jiangtao/pamol-round912/results/official_hgnn_latents.npy',x)
att=[]
for i in range(47):
    for k in range(100): att.append(dict(row_index=i,attempt=k,key=str(r.pockets.te['key'][i]),group=int(r.test_group[i])))
pd.DataFrame(att).to_csv('/home/jiangtao/pamol-round912/results/official_hgnn_attempts.csv',index=False)
print(json.dumps({'n':len(x),'mean':float(x.mean()),'std':float(x.std())},indent=1))

