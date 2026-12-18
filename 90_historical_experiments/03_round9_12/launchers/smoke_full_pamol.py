import json, numpy as np, torch
from pmlab.data import RowData
from r912.mcf_full import PaperMCF
from r912.hgnn_exact import HGNN768
from r912.official_pamol import G1, D, SD

r=RowData('/home/jiangtao/pamol-modlab/data'); idx=np.array([0,1,2,3]); b=r.pockets.graph_batch(idx,'cuda')
seq=torch.from_numpy(np.asarray(np.load('/home/jiangtao/bwm-pamol/data/features/proteinbert_train_768.npy',mmap_mode='r')[r.pockets.graph_index[idx]],dtype=np.float32)).cuda()
x=torch.from_numpy(r.x_z[idx]).cuda()
torch.cuda.reset_peak_memory_stats()
hgnn=HGNN768().cuda(); mcf=PaperMCF().cuda(); g=G1(cond_dim=512).cuda(); d=D().cuda(); sd=SD(cond_dim=512).cuda()
opt_s=torch.optim.SGD(list(hgnn.parameters())+list(mcf.parameters())+list(g.parameters()),lr=1e-4)
opt_d=torch.optim.SGD(list(d.parameters())+list(sd.parameters()),lr=1e-4)
h=hgnn(b['x'],b['g'],b['mask']); c=mcf(h,seq)
z=torch.randn(len(idx),512,device='cuda'); fake=g(z,c)
ld=-(d(x)+sd(x,c)).mean()/2+(d(fake.detach())+sd(fake.detach(),c)).mean()/2
ld.backward(retain_graph=True); opt_d.step(); opt_d.zero_grad(set_to_none=True)
# reset graph for G step
c2=mcf(hgnn(b['x'],b['g'],b['mask']),seq); fake2=g(torch.randn(len(idx),512,device='cuda'),c2)
lg=-(d(fake2)+sd(fake2,c2)).mean()/2; lg.backward(); opt_s.step()
grads={n:float(p.grad.norm()) for n,p in list(mcf.named_parameters())[:5] if p.grad is not None}
out=dict(mcf_out=list(c.shape),ld=float(ld),lg=float(lg),mcf_grads=grads,
         mcf_grad_nonzero=all(v>0 for v in grads.values()),finite=bool(torch.isfinite(c).all()),
         peak_alloc_gb=float(torch.cuda.max_memory_allocated()/1e9))
print(json.dumps(out,indent=1)); open('/home/jiangtao/pamol-round912/results/full_pamol_smoke.json','w').write(json.dumps(out,indent=1))
