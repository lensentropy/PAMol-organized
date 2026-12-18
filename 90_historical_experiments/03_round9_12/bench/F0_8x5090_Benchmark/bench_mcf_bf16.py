import argparse, json, torch, time
from r912.mcf_full import PaperMCF
ap=argparse.ArgumentParser(); ap.add_argument('--batch',type=int,default=32); ap.add_argument('--steps',type=int,default=50); ap.add_argument('--warmup',type=int,default=10); ap.add_argument('--out',required=True); a=ap.parse_args()
torch.manual_seed(0); m=PaperMCF().cuda().train(); opt=torch.optim.AdamW(m.parameters(),lr=1e-4); h=torch.randn(a.batch,768,device='cuda'); s=torch.randn(a.batch,768,device='cuda')
def step():
    opt.zero_grad(set_to_none=True); t0=time.perf_counter()
    with torch.autocast('cuda',dtype=torch.bfloat16): y=m(h,s); loss=y.float().pow(2).mean()
    loss.backward(); opt.step(); torch.cuda.synchronize(); return time.perf_counter()-t0
for _ in range(a.warmup): step()
torch.cuda.reset_peak_memory_stats(); t0=time.perf_counter(); rec=[step() for _ in range(a.steps)]; wall=time.perf_counter()-t0
out=dict(batch=a.batch,bf16=True,steps=a.steps,median_step_s=sorted(rec)[len(rec)//2],samples_per_s=a.batch*a.steps/wall,peak_alloc_gb=torch.cuda.max_memory_allocated()/1e9)
open(a.out,'w').write(json.dumps(out,indent=1)); print(json.dumps(out,indent=1))
