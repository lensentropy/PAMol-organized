import json, numpy as np, torch
from pmlab.data import RowData
from r912.hgnn_exact import HGNN768, MCFLowRank
r=RowData('/home/jiangtao/pamol-modlab/data','e0'); idx=np.array([0,1,2,3]); b=r.pockets.graph_batch(idx,'cuda')
pb=np.load('/home/jiangtao/bwm-pamol/data/features/proteinbert_train_768.npy',mmap_mode='r'); seq=torch.from_numpy(np.asarray(pb[r.pockets.graph_index[idx]],dtype=np.float32)).cuda()
h=HGNN768().cuda(); m=MCFLowRank().cuda(); ht=h(b['x'],b['g'],b['mask']); c=m(ht,seq)
print(json.dumps({'h_shape':list(ht.shape),'c_shape':list(c.shape),'h_finite':bool(torch.isfinite(ht).all()),'c_finite':bool(torch.isfinite(c).all()),'g_rowsum_mean':float(b['g'].sum(-1).mean()),'h_norm':float(ht.norm(dim=1).mean()),'c_norm':float(c.norm(dim=1).mean()),'params_h':sum(p.numel() for p in h.parameters()),'params_mcf':sum(p.numel() for p in m.parameters())},indent=1))
loss=c.square().mean(); loss.backward(); print('grad_ok',all(p.grad is not None and torch.isfinite(p.grad).all() for p in list(h.parameters())+list(m.parameters())))
