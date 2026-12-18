import os, time, torch, torch.distributed as dist
dist.init_process_group('nccl'); rank=dist.get_rank(); local=int(os.environ['LOCAL_RANK']); torch.cuda.set_device(local)
x=torch.randn(256*1024*1024//4,device='cuda')  # 256 MB fp32
# warmup
for _ in range(5): dist.all_reduce(x)
dist.barrier(); t0=time.perf_counter(); n=20
for _ in range(n): dist.all_reduce(x)
dist.barrier(); dt=(time.perf_counter()-t0)/n
if rank==0:
    print({'world_size':dist.get_world_size(),'tensor_mb':256,'allreduce_s':dt,'alg_bandwidth_gb_s':2*(dist.get_world_size()-1)/dist.get_world_size()*256/1024/dt})
dist.destroy_process_group()
