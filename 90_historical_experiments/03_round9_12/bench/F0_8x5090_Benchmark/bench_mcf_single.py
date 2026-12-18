import argparse, json, os, time, torch
from r912.mcf_full import PaperMCF

def one(batch, warmup, steps, lr=1e-4):
    torch.manual_seed(0); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m=PaperMCF().cuda().train(); opt=torch.optim.AdamW(m.parameters(),lr=lr)
    h=torch.randn(batch,768,device='cuda'); s=torch.randn(batch,768,device='cuda')
    def step():
        opt.zero_grad(set_to_none=True)
        t0=time.perf_counter(); y=m(h,s); torch.cuda.synchronize(); t1=time.perf_counter()
        loss=y.float().pow(2).mean(); loss.backward(); torch.cuda.synchronize(); t2=time.perf_counter()
        opt.step(); torch.cuda.synchronize(); t3=time.perf_counter()
        return t1-t0,t2-t1,t3-t2,float(loss.detach())
    try:
        for _ in range(warmup): step()
        rec=[]; t0=time.perf_counter()
        for _ in range(steps): rec.append(step())
        wall=time.perf_counter()-t0
        f=[x[0] for x in rec]; b=[x[1] for x in rec]; o=[x[2] for x in rec]
        out=dict(batch=batch,ok=True,steps=steps,warmup=warmup,median_forward_s=float(sorted(f)[len(f)//2]),
                 median_backward_s=float(sorted(b)[len(b)//2]),median_optimizer_s=float(sorted(o)[len(o)//2]),
                 median_step_s=float(wall/steps),samples_per_s=float(batch*steps/wall),
                 peak_alloc_gb=float(torch.cuda.max_memory_allocated()/1e9),
                 peak_reserved_gb=float(torch.cuda.max_memory_reserved()/1e9),
                 loss_last=rec[-1][3], gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    except torch.cuda.OutOfMemoryError as e:
        out=dict(batch=batch,ok=False,error='OOM',message=str(e)[:300],
                 peak_alloc_gb=float(torch.cuda.max_memory_allocated()/1e9))
    del m; torch.cuda.empty_cache(); return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--batch',type=int,required=True); ap.add_argument('--warmup',type=int,default=20); ap.add_argument('--steps',type=int,default=100); ap.add_argument('--out',required=True); a=ap.parse_args()
    out=one(a.batch,a.warmup,a.steps); open(a.out,'w').write(json.dumps(out,indent=1)); print(json.dumps(out,indent=1))
