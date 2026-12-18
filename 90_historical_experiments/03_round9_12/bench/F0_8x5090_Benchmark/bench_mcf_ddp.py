import argparse, json, os, time, torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from r912.mcf_full import PaperMCF

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--batch',type=int,default=8); ap.add_argument('--warmup',type=int,default=10); ap.add_argument('--steps',type=int,default=50); ap.add_argument('--out',default=''); a=ap.parse_args()
    dist.init_process_group('nccl'); rank=dist.get_rank(); local=int(os.environ['LOCAL_RANK']); torch.cuda.set_device(local)
    torch.manual_seed(0); m=PaperMCF().cuda(); m=DDP(m,device_ids=[local]); opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
    h=torch.randn(a.batch,768,device='cuda'); s=torch.randn(a.batch,768,device='cuda')
    def step():
        opt.zero_grad(set_to_none=True); t0=time.perf_counter(); y=m(h,s); loss=y.float().pow(2).mean(); loss.backward(); opt.step(); torch.cuda.synchronize(); return time.perf_counter()-t0,float(loss)
    try:
        for _ in range(a.warmup): step()
        dist.barrier(); t0=time.perf_counter(); rec=[]
        for _ in range(a.steps): rec.append(step())
        dist.barrier(); wall=time.perf_counter()-t0
        out=dict(world_size=dist.get_world_size(),batch_per_gpu=a.batch,steps=a.steps,ok=True,
                 median_step_s=float(sorted([x[0] for x in rec])[len(rec)//2]),
                 samples_per_s=float(a.batch*dist.get_world_size()*a.steps/wall),
                 global_samples_per_s=float(a.batch*dist.get_world_size()*a.steps/wall),
                 peak_alloc_gb=float(torch.cuda.max_memory_allocated()/1e9),rank=rank)
        if rank==0:
            open(a.out,'w').write(json.dumps(out,indent=1)); print(json.dumps(out,indent=1))
    except torch.cuda.OutOfMemoryError as e:
        if rank==0:
            out=dict(world_size=dist.get_world_size(),batch_per_gpu=a.batch,ok=False,error='OOM',message=str(e)[:300]); open(a.out,'w').write(json.dumps(out,indent=1)); print(json.dumps(out,indent=1))
    dist.destroy_process_group()

if __name__=='__main__': main()
