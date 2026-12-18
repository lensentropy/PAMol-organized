"""Exact-ish official PAMol G1 GAN modules (paper/official code interface).

condition_MLE: Linear(768,512) -> BN -> LeakyReLU (official C_Generator)
G: 1024 -> 512(BN .8, Leaky) -> 256(BN, Leaky) -> 512 linear
D: 512 -> 512(Leaky) -> 256(Leaky) -> 1
SD: condition_MLE(768->512), concat [mol, cond] 1024 -> 512 -> 256 -> 1
loss: Eq.13 from paper, n_critic=5, lambda_gp=10, Adam lr=1e-4 betas(.5,.999)
"""
from __future__ import annotations
import torch
from torch import nn

class CondMLE(nn.Module):
    def __init__(self, in_dim=768, out_dim=512):
        super().__init__(); self.net=nn.Sequential(nn.Linear(in_dim,out_dim),nn.BatchNorm1d(out_dim,0.8),nn.LeakyReLU(0.2,True))
    def forward(self,c): return self.net(c)

class G1(nn.Module):
    def __init__(self, cond_dim=768, z_dim=512):
        super().__init__(); self.cond=CondMLE(cond_dim,512)
        self.model=nn.Sequential(
            nn.Linear(z_dim+512,512),nn.BatchNorm1d(512,0.8),nn.LeakyReLU(0.2,True),
            nn.Linear(512,256),nn.BatchNorm1d(256,0.8),nn.LeakyReLU(0.2,True),
            nn.Linear(256,512))
    def forward(self,z,c): return self.model(torch.cat([z,self.cond(c)],1))

class D(nn.Module):
    def __init__(self):
        super().__init__(); self.model=nn.Sequential(nn.Linear(512,512),nn.LeakyReLU(0.2,True),nn.Linear(512,256),nn.LeakyReLU(0.2,True),nn.Linear(256,1))
    def forward(self,x): return self.model(x)

class SD(nn.Module):
    def __init__(self, cond_dim=768):
        super().__init__(); self.cond=CondMLE(cond_dim,512)
        self.model=nn.Sequential(nn.Linear(1024,512),nn.LeakyReLU(0.2,True),nn.Linear(512,256),nn.LeakyReLU(0.2,True),nn.Linear(256,1))
    def forward(self,x,c): return self.model(torch.cat([x,self.cond(c)],1))
