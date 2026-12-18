import json, numpy as np, torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from rdkit import Chem
from rdkit.Chem import QED
from pmlab.data import RowData
r=RowData('/home/jiangtao/pamol-modlab/data','e0')
def qed(s):
    m=Chem.MolFromSmiles(str(s)); return QED.qed(m) if m else 0.0
y=np.array([qed(s) for s in r.train_smiles],dtype=np.float32)
x=r.x_z.astype(np.float32); tr=np.flatnonzero(~r.is_dev); dv=np.flatnonzero(r.is_dev)
class M(nn.Module):
    def __init__(self): super().__init__(); self.net=nn.Sequential(nn.Linear(512,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x): return self.net(x)[:,0]
m=M().cuda(); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
ds=TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(y[tr])); dl=DataLoader(ds,batch_size=256,shuffle=True,drop_last=True)
for ep in range(1,16):
    m.train(); ls=[]
    for a,b in dl:
        a=a.cuda(); b=b.cuda(); p=m(a); loss=torch.nn.functional.mse_loss(p,b); opt.zero_grad(); loss.backward(); opt.step(); ls.append(float(loss))
    m.eval()
    with torch.no_grad():
        pv=m(torch.from_numpy(x[dv]).cuda()).cpu().numpy()
    print(json.dumps({'epoch':ep,'loss':float(np.mean(ls)),'dev_mae':float(np.abs(pv-y[dv]).mean()),'dev_corr':float(np.corrcoef(pv,y[dv])[0,1])}),flush=True)
torch.save({'model':m.state_dict()},'/home/jiangtao/pamol-round912/checkpoints/qed_predictor.pt')
