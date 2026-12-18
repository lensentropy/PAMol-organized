import json, numpy as np, torch
from pathlib import Path
from r912.train_g1_flow import Flow
from pmlab.data import RowData
import sys
ckp=sys.argv[1] if len(sys.argv)>1 else '/home/jiangtao/pamol-round912/checkpoints/gen_flow_cond.pt'
ck=torch.load(ckp,map_location='cpu',weights_only=False)
rows=RowData('/home/jiangtao/pamol-modlab/data',ck.get('cond_source','e0')); m=Flow(512,rows.cond.shape[1],8).cuda(); m.load_state_dict(ck['model']); m.eval()
c=torch.from_numpy(rows.test_cond).cuda(); n=len(c)*100; c=c.repeat_interleave(100,0)
z=torch.randn(n,512,device='cuda',generator=torch.Generator(device='cuda').manual_seed(0))
with torch.no_grad(): x=m.inverse(z,c).cpu().numpy()
x=x*rows.x_std+rows.x_mean
np.save('/home/jiangtao/pamol-round912/results/flow_latents.npy',x)
print(json.dumps({'n':int(n),'latent_mean':float(x.mean()),'latent_std':float(x.std())},indent=1))


