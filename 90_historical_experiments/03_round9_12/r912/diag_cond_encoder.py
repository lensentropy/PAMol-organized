import numpy as np, torch, json
from r912.train_flow_residue import RC, A2I
from pmlab.data import RowData
ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/flow_res_sup03/gen_flow_res.pt',map_location='cpu',weights_only=False)
r=RowData('/home/jiangtao/pamol-modlab/data'); rc=RC(); rc.load_state_dict(ck['rc']); rc.cuda().eval()
rows=[2,20,25,48]; L=128; N=len(rows); ids=np.full((N,L),21,np.int64); xyz=np.zeros((N,L,3),np.float32); mask=np.zeros((N,L),bool)
for k,i in enumerate(rows):
    s=str(r.pockets.tr['seq'][i]); n=min(int(r.pockets.tr['lens'][i]),L,len(s)); ids[k,:n]=[A2I.get(c,20) for c in s[:n]]; xyz[k,:n]=r.pockets.tr['coords'][i,:n]; mask[k,:n]=True
with torch.no_grad():
    c=rc(torch.from_numpy(ids).cuda(),torch.from_numpy(xyz).cuda(),torch.from_numpy(mask).cuda()).cpu().numpy()
cw=c[[1,2,3,0]]
out=dict(cond_norm=float(np.linalg.norm(c,axis=1).mean()),cond_std=float(c.std()),
         cond_pair_dist=float(np.linalg.norm(c-cw,axis=1).mean()),
         cond_pair_cos=float(np.mean([np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8) for a,b in zip(c,cw)])),
         cond_min_max=[float(c.min()),float(c.max())])
print(json.dumps(out,indent=1)); open('/home/jiangtao/pamol-round912/results/cond_encoder_diag.json','w').write(json.dumps(out,indent=1))
