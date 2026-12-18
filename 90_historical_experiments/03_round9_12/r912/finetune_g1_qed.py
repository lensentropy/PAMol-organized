import argparse, json, time, numpy as np, torch
from torch import nn
from torch.nn import functional as F
from pmlab.data import RowData
from pmlab.models import make_generator
class M(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(512,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x): return self.net(x)[:,0]

ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=10); ap.add_argument('--batch',type=int,default=128); ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--out',default='/home/jiangtao/pamol-round912/checkpoints/g1_qed'); a=ap.parse_args()
ck0=torch.load('/home/jiangtao/pamol-round912/checkpoints/pocket/gen_g1_mlp.pt',map_location='cpu',weights_only=False); dim=int(ck0.get('cond_input_dim',768)); src='esm2_640' if dim==640 else 'e0'
r=RowData('/home/jiangtao/pamol-modlab/data',src); tr=np.flatnonzero(~r.is_dev)
ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/pocket/gen_g1_mlp.pt',map_location='cpu',weights_only=False)
g=make_generator('g1','mlp',cond_dim=dim).cuda(); g.load_state_dict(ck['model']); g.train()
q=M().cuda(); q.load_state_dict(torch.load('/home/jiangtao/pamol-round912/checkpoints/qed_predictor.pt',map_location='cpu')['model']); q.eval()
opt=torch.optim.AdamW(g.parameters(),lr=a.lr,weight_decay=1e-4); rng=np.random.default_rng(0); t0=time.time()
for ep in range(1,a.epochs+1):
    order=rng.permutation(tr); ls=[]
    for k in range(0,len(order)-a.batch+1,a.batch):
        idx=order[k:k+a.batch]; x=torch.from_numpy(r.x_z[idx]).cuda(); c=torch.from_numpy(r.cond[idx]).cuda(); z=torch.randn(len(idx),512,device='cuda')
        fake=g(z,c); qv=q(fake); d2=((fake[:,None]-x[None])**2).sum(-1); bw=d2.median().clamp(min=1e-6)
        kk=lambda aa,bb: torch.exp(-((aa[:,None]-bb[None])**2).sum(-1)/bw); mmd=kk(fake,fake).mean()+kk(x,x).mean()-2*kk(fake,x).mean()
        loss=-qv.mean()+0.5*mmd; opt.zero_grad(); loss.backward(); opt.step(); ls.append(float(loss))
    print(json.dumps({'epoch':ep,'loss':float(np.mean(ls)),'qed_mean':float(qv.mean()),'minutes':round((time.time()-t0)/60,2)}),flush=True)
torch.save({'model':g.state_dict(),'name':'g1','cond':'mlp','cond_source':src,'cond_input_dim':dim},'/home/jiangtao/pamol-round912/checkpoints/g1_qed/gen_g1_mlp.pt') if False else None
import os; os.makedirs('/home/jiangtao/pamol-round912/checkpoints/g1_qed',exist_ok=True)
torch.save({'model':g.state_dict(),'name':'g1','cond':'mlp','cond_source':src,'cond_input_dim':dim},'/home/jiangtao/pamol-round912/checkpoints/g1_qed/gen_g1_mlp.pt')
print('DONE',flush=True)


