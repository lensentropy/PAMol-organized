import numpy as np, torch, json
from r912.repr_data import SmilesRows, Vocab
from r912.repr_models import make_ae
ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/repr_selfies.pt',map_location='cpu',weights_only=False)
rows=SmilesRows('/home/jiangtao/pamol-modlab/data',ck['char_kind'],ck['args']['max_len'])
v=Vocab.__new__(Vocab); v.kind=ck['char_kind']; v.itos=ck['tokens']; v.stoi={t:i for i,t in enumerate(v.itos)}; v.pad,v.bos,v.eos,v.unk=0,1,2,3
m=make_ae('transformer',v,ck['args']['latent']).cuda(); m.load_state_dict(ck['model']); m.eval()
def enc(idx,kind='train',bs=256):
    out=[]
    with torch.no_grad():
        for k in range(0,len(idx),bs):
            ids=[v.encode((rows.smiles_tr if kind=='train' else rows.smiles_te)[int(i)],ck['args']['max_len']) for i in idx[k:k+bs]]
            L=max(len(a) for a in ids); x=torch.full((len(ids),L),0,dtype=torch.long)
            for j,a in enumerate(ids): x[j,:len(a)]=torch.tensor(a)
            z,_=m.encode(x.cuda()); out.append(z.cpu().numpy())
    return np.concatenate(out)
allidx=np.arange(len(rows.smiles_tr)); tr=enc(allidx,'train'); te=enc(rows.test_idx,'test')
np.save('/home/jiangtao/pamol-round912/data/selfies_train_latent.npy',tr)
np.save('/home/jiangtao/pamol-round912/data/selfies_test_latent.npy',te)
print(json.dumps({'train':tr.shape,'test':te.shape,'mean':tr.mean().item(),'std':tr.std().item(),'rank':int(np.linalg.matrix_rank(np.cov(tr.T)))},indent=1))

