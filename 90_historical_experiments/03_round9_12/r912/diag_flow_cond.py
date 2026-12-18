import numpy as np, json, torch
from pmlab.data import RowData
r=RowData('/home/jiangtao/pamol-modlab/data')
c=np.load('/home/jiangtao/pamol-round912/results/flow_dev_latents.npy'); w=np.load('/home/jiangtao/pamol-round912/results/flow_dev_wrong_latents.npy')
# standardize generated? latents are unstandardized
mu=r.x_mean; sd=r.x_std
cz=(c-mu)/sd; wz=(w-mu)/sd
real=r.x_z[[2,20,25,48]]
# nearest real per sample
def nn(a):
    d=((a[:,None]-real[None])**2).sum(-1); return np.sqrt(d.min(1))
out=dict(correct_norm=float(np.linalg.norm(cz,axis=1).mean()),wrong_norm=float(np.linalg.norm(wz,axis=1).mean()),
         correct_std=float(cz.std()),wrong_std=float(wz.std()),
         pair_dist=float(np.linalg.norm(cz-wz,axis=1).mean()),
         pair_cos=float(np.mean([np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8) for a,b in zip(cz,wz)])),
         correct_nn_real=float(nn(cz).mean()),wrong_nn_real=float(nn(wz).mean()),
         real_norm=float(np.linalg.norm(real,axis=1).mean()))
print(json.dumps(out,indent=1)); open('/home/jiangtao/pamol-round912/results/flow_cond_diag.json','w').write(json.dumps(out,indent=1))
