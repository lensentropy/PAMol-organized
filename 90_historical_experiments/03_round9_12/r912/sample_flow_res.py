import json, numpy as np, torch
from r912.train_flow_residue import RC, prep_all
from r912.train_g1_flow import FlowShift
from r912.train_s4_residue import A2I
from pmlab.data import RowData
import sys
ckp=sys.argv[1] if len(sys.argv)>1 else '/home/jiangtao/pamol-round912/checkpoints/flow_res/gen_flow_res.pt'
ck=torch.load(ckp,map_location='cpu',weights_only=False)
rows=RowData('/home/jiangtao/pamol-modlab/data')
rc=RC().cuda(); fl=FlowShift(512,128,4).cuda(); rc.load_state_dict(ck['rc']); fl.load_state_dict(ck['flow']); rc.eval(); fl.eval()
seqs=rows.pockets.te['seq']; coords=rows.pockets.te['coords']; lens=rows.pockets.te['lens']; N=len(seqs); L=128
ids=np.full((N,L),21,np.int64); xyz=np.zeros((N,L,3),np.float32); mask=np.zeros((N,L),bool)
for i in range(N):
    s=str(seqs[i]); n=min(int(lens[i]),L,len(s)); ids[i,:n]=[A2I.get(c,20) for c in s[:n]]; xyz[i,:n]=coords[i,:n]; mask[i,:n]=True
with torch.no_grad():
    c=rc(torch.from_numpy(ids).cuda(),torch.from_numpy(xyz).cuda(),torch.from_numpy(mask).cuda())
    c=c.repeat_interleave(100,0); z=torch.randn(len(c),512,device='cuda',generator=torch.Generator(device='cuda').manual_seed(0))
    x=fl.inverse(z,c).cpu().numpy()
x=x*rows.x_std+rows.x_mean; np.save('/home/jiangtao/pamol-round912/results/flow_res_latents.npy',x)
print(json.dumps({'n':int(len(x)),'mean':float(x.mean()),'std':float(x.std())},indent=1))


