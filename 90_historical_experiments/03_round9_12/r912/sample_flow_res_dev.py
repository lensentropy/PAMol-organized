import json, numpy as np, torch, pandas as pd
from r912.train_flow_residue import RC, A2I
from r912.train_g1_flow import FlowShift
from pmlab.data import RowData
ckp=json.load(open('/home/jiangtao/pamol-round912/docking/dev_panel/meta.json')) if False else None
ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/flow_res_shift_cond/gen_flow_res.pt',map_location='cpu',weights_only=False)
rows=RowData('/home/jiangtao/pamol-modlab/data'); rc=RC(); fl=FlowShift(512,128,4); rc.load_state_dict(ck['rc']); fl.load_state_dict(ck['flow']); rc.cuda().eval(); fl.cuda().eval()
dev_rows=[2,20,25,48]; L=128; N=len(dev_rows)
seqs=rows.pockets.tr['seq']; coords=rows.pockets.tr['coords']; lens=rows.pockets.tr['lens']
ids=np.full((N,L),21,np.int64); xyz=np.zeros((N,L,3),np.float32); mask=np.zeros((N,L),bool)
for k,i in enumerate(dev_rows):
    s=str(seqs[i]); n=min(int(lens[i]),L,len(s)); ids[k,:n]=[A2I.get(c,20) for c in s[:n]]; xyz[k,:n]=coords[i,:n]; mask[k,:n]=True
with torch.no_grad():
    c=rc(torch.from_numpy(ids).cuda(),torch.from_numpy(xyz).cuda(),torch.from_numpy(mask).cuda())
    c=c.repeat_interleave(20,0); z=torch.randn(len(c),512,device='cuda',generator=torch.Generator(device='cuda').manual_seed(0)); x=fl.inverse(z,c).cpu().numpy()
x=x*rows.x_std+rows.x_mean; np.save('/home/jiangtao/pamol-round912/results/flow_dev_latents.npy',x)
att=[]
for k,r in enumerate(dev_rows):
    for a in range(20): att.append(dict(row_index=r,attempt=a,key=str(rows.pockets.tr['key'][r])))
pd.DataFrame(att).to_csv('/home/jiangtao/pamol-round912/results/flow_dev_attempts.csv',index=False)
print(json.dumps({'n':len(x),'rows':dev_rows},indent=1))




