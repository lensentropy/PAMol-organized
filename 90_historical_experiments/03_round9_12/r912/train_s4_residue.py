import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from r912.pairs import PairData
from r912.train_matching import auroc, pr_auc

AA='ACDEFGHIKLMNPQRSTVWY'
A2I={a:i for i,a in enumerate(AA)}

def tok(rows, idx, test=False):
    seqs = rows.pockets.te['seq'] if test else rows.pockets.tr['seq']
    coords = rows.pockets.te['coords'] if test else rows.pockets.tr['coords']
    lens = rows.pockets.te['lens'] if test else rows.pockets.tr['lens']
    B=len(idx); L=128; ids=np.full((B,L),21,dtype=np.int64); xyz=np.zeros((B,L,3),np.float32); mask=np.zeros((B,L),bool)
    for j,i in enumerate(idx):
        s=str(seqs[int(i)]); n=min(int(lens[int(i)]),L,len(s)); ids[j,:n]=[A2I.get(c,20) for c in s[:n]]
        xyz[j,:n]=coords[int(i),:n]; mask[j,:n]=True
    return torch.from_numpy(ids).cuda(),torch.from_numpy(xyz).cuda(),torch.from_numpy(mask).cuda()

class S4Res(nn.Module):
    def __init__(self,d=128,heads=4):
        super().__init__(); self.emb=nn.Embedding(22,d); self.coord=nn.Linear(3,d); self.mol=nn.Linear(512,d)
        self.attn=nn.MultiheadAttention(d,heads,batch_first=True); self.norm=nn.LayerNorm(d)
        self.score=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,1))
    def forward(self,ids,xyz,mask,mol):
        k=self.emb(ids)+self.coord(xyz); q=self.mol(mol)[:,None]
        a,_=self.attn(q,k,k,key_padding_mask=~mask,need_weights=False)
        h=self.norm(q+a)[:,0]
        return self.score(torch.cat([h,self.mol(mol)],-1))[:,0]

class DS(torch.utils.data.Dataset):
    def __init__(self,p,idx): self.p=p; self.idx=np.asarray(idx)
    def __len__(self): return len(self.idx)
    def __getitem__(self,k):
        i=int(self.idx[k]); rng=np.random.default_rng(1000003+i); return i,self.p.sample_negative(i,rng,False)

def coll(b): return [x[0] for x in b],[x[1] for x in b]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=2); ap.add_argument('--batch',type=int,default=16)
    ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--out',default='/home/jiangtao/pamol-round912/checkpoints')
    ap.add_argument('--max-steps',type=int,default=0); ap.add_argument('--device',default='cuda'); a=ap.parse_args()
    p=PairData('/home/jiangtao/pamol-modlab/data'); dl=DataLoader(DS(p,p.train_idx),batch_size=a.batch,shuffle=True,collate_fn=coll,drop_last=True)
    m=S4Res().cuda(); opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=1e-4)
    print(json.dumps({'n':len(p.train_idx),'params':sum(x.numel() for x in m.parameters())}),flush=True)
    t0=time.time()
    for ep in range(1,a.epochs+1):
        m.train(); ls=[]
        for pos,neg in dl:
            pi=tok(p.rows,pos); ni=tok(p.rows,neg)
            mp=torch.from_numpy(p.rows.x_z[pos]).cuda(); mn=torch.from_numpy(p.rows.x_z[neg]).cuda()
            sp=m(*pi,mp); sn=m(*ni,mn); loss=-torch.log_softmax(torch.stack([sp,sn],1),1)[:,0].mean()
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),5.0); opt.step(); ls.append(float(loss.detach()))
            if a.max_steps and len(ls)>=a.max_steps: break
        print(json.dumps({'epoch':ep,'loss':float(np.mean(ls)),'minutes':round((time.time()-t0)/60,2)}),flush=True)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    torch.save({'model':m.state_dict(),'args':vars(a)},out/'matching_s4_residue.pt'); print('DONE',flush=True)
if __name__=='__main__': main()
