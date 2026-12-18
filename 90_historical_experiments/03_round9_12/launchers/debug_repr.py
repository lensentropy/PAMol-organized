import torch, numpy as np
from r912.repr_data import SmilesRows, Vocab
from r912.repr_models import make_ae
from r912.eval_repr import decode_greedy
ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/repr_lstm.pt',map_location='cpu',weights_only=False)
rows=SmilesRows('/home/jiangtao/pamol-modlab/data',ck['char_kind'],ck['args']['max_len'])
v=Vocab.__new__(Vocab); v.kind=ck['char_kind']; v.itos=ck['tokens']; v.stoi={t:i for i,t in enumerate(v.itos)}; v.pad,v.bos,v.eos,v.unk=0,1,2,3
m=make_ae('lstm',v,ck['args']['latent'],vae=False).cuda(); m.load_state_dict(ck['model']); m.eval()
idx=rows.test_idx[:5]; xs=[rows.smiles_te[int(i)] for i in idx]
ids=[v.encode(s,ck['args']['max_len']) for s in xs]; L=max(len(a) for a in ids)
x=torch.full((len(ids),L),0,dtype=torch.long)
for i,a in enumerate(ids): x[i,:len(a)]=torch.tensor(a)
x=x.cuda()
with torch.no_grad():
 z,_=m.encode(x); gen=decode_greedy(m,z,v.bos,v.eos,ck['args']['max_len'])
for i,g in enumerate(gen):
 s=''.join(v.itos[j] for j in g if j not in (0,1,2))
 print('IN ',rows.orig_te[int(idx[i])])
 print('OUT',repr(s))
