import json, time, torch
from r912.mcf_full import PaperMCF, CodeSpecMCF

def count(m): return sum(p.numel() for p in m.parameters())

def test(cls, name, batch=1):
    torch.manual_seed(0); m=cls().cuda().train()
    h=torch.randn(batch,768,device='cuda',requires_grad=True); s=torch.randn(batch,768,device='cuda',requires_grad=True)
    torch.cuda.reset_peak_memory_stats(); t0=time.time(); y=m(h,s); t1=time.time()
    loss=y.square().mean(); loss.backward(); t2=time.time()
    gok=all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    with torch.no_grad():
        y2=m(h.detach()*0.5,s.detach()+0.1)
    out=dict(name=name,params=count(m),out_shape=list(y.shape),finite=bool(torch.isfinite(y).all()),
             out_norm=float(y.norm()),grad_ok=bool(gok),different=bool((y-y2).abs().max()>1e-4),
             forward_s=round(t1-t0,4),backward_s=round(t2-t1,4),
             peak_mem_gb=round(torch.cuda.max_memory_allocated()/1e9,3))
    del m,h,s,y,loss; torch.cuda.empty_cache(); return out

if __name__=='__main__':
    out=[test(PaperMCF,'PaperMCF',1),test(CodeSpecMCF,'CodeSpecMCF',1)]
    print(json.dumps(out,indent=1)); open('/home/jiangtao/pamol-round912/results/mcf_full_validation.json','w').write(json.dumps(out,indent=1))
