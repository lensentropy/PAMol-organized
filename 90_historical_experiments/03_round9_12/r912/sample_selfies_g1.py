import json, numpy as np, torch
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
from pmlab.data import RowData
from pmlab.models import make_generator
from r912.repr_data import SmilesRows, Vocab
from r912.repr_models import make_ae
from r912.eval_repr import decode_greedy
M=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)
ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/gen_g1_selfies.pt',map_location='cpu',weights_only=False)
gen=make_generator('g1','mlp').cuda(); gen.load_state_dict(ck['ema']); gen.eval()
rows=RowData('/home/jiangtao/pamol-modlab/data')
rc=torch.load('/home/jiangtao/pamol-round912/checkpoints/repr_selfies.pt',map_location='cpu',weights_only=False)
sr=SmilesRows('/home/jiangtao/pamol-modlab/data',rc['char_kind'],rc['args']['max_len'])
v=Vocab.__new__(Vocab); v.kind=rc['char_kind']; v.itos=rc['tokens']; v.stoi={t:i for i,t in enumerate(v.itos)}; v.pad,v.bos,v.eos,v.unk=0,1,2,3
ae=make_ae('transformer',v,rc['args']['latent']).cuda(); ae.load_state_dict(rc['model']); ae.eval()
conds=torch.from_numpy(rows.test_cond).cuda(); z=torch.randn(len(conds)*100,512,device='cuda',generator=torch.Generator(device='cuda').manual_seed(0))
c=conds.repeat_interleave(100,0)
with torch.no_grad():
    lat=gen(z,c).cpu().numpy()
lat=lat*ck['latent_std']+ck['latent_mean']
# decode in chunks
recs=[]
for k in range(0,len(lat),256):
    zz=torch.from_numpy(lat[k:k+256]).cuda()
    with torch.no_grad(): ids=decode_greedy(ae,zz,v.bos,v.eos,rc['args']['max_len'],vocab=v)
    import selfies
    for g in ids:
        s=''.join(v.itos[j] for j in g if j not in (0,1,2))
        try: sm=selfies.decoder(s)
        except Exception: sm=''
        recs.append(sm)
valid=[]; exact=0; tans=[]; qeds=[]
for i,sm in enumerate(recs):
    ref=Chem.MolFromSmiles(str(rows.test_smiles[i//100]))
    m=Chem.MolFromSmiles(sm) if sm else None
    ok=m is not None; valid.append(ok)
    if ok and ref is not None:
        exact += int(Chem.MolToSmiles(m)==Chem.MolToSmiles(ref))
        tans.append(DataStructs.TanimotoSimilarity(M.GetFingerprint(m),M.GetFingerprint(ref))); qeds.append(QED.qed(m))
out=dict(n=len(recs),validity=float(np.mean(valid)),exact=exact/len(recs),tanimoto=float(np.mean(tans)) if tans else 0.0,qed=float(np.mean(qeds)) if qeds else None,n_valid=sum(valid))
print(json.dumps(out,indent=1)); Path('/home/jiangtao/pamol-round912/results/g1_selfies_100.json').write_text(json.dumps(out,indent=1))
