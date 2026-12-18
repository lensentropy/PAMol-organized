import json, numpy as np, pandas as pd, torch
from r912.official_pamol import G1
from pmlab.data import RowData
ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/official_g1/gen_g1_mlp.pt',map_location='cpu',weights_only=False)
r=RowData('/home/jiangtao/pamol-modlab/data','e0'); g=G1().cuda(); g.load_state_dict(ck['model']); g.eval()
c=torch.from_numpy(r.test_cond).cuda().repeat_interleave(100,0)
with torch.no_grad():
    z=torch.randn(len(c),512,device='cuda',generator=torch.Generator(device='cuda').manual_seed(0)); x=g(z,c).cpu().numpy()
x=x*r.x_std+r.x_mean; np.save('/home/jiangtao/pamol-round912/results/official_g1_latents.npy',x)
att=[]
for i in range(47):
    for k in range(100): att.append(dict(row_index=i,attempt=k,key=str(r.pockets.te['key'][i]),group=int(r.test_group[i])))
pd.DataFrame(att).to_csv('/home/jiangtao/pamol-round912/results/official_g1_attempts.csv',index=False)
print(json.dumps({'n':len(x),'mean':float(x.mean()),'std':float(x.std())},indent=1))
