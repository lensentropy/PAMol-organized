import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ap=argparse.ArgumentParser(); ap.add_argument('--data',default=str(Path.home()/'pamol-modlab/data'))
ap.add_argument('--out',default=str(Path.home()/'pamol-modlab/results/d3_recon'))
ap.add_argument('--n',type=int,default=1000); ap.add_argument('--seed',type=int,default=0)
a=ap.parse_args()
tr=np.load(Path(a.data)/'rows_v2.npz',allow_pickle=True)
te=np.load(Path(a.data)/'test_rows_v2.npz',allow_pickle=True)
rng=np.random.default_rng(a.seed); ids=rng.choice(len(tr['latent']),size=a.n,replace=False)
lat=np.concatenate([te['latent'].astype(np.float32),tr['latent'][ids].astype(np.float32)],0)
rows=[dict(row_index=-1,attempt=i,group=int(g),key=str(k),pdb_path=str(p),ref_smiles=str(s),subset='test')
      for i,(g,k,p,s) in enumerate(zip(te['group'],te['key'],te['pdb_path'],te['smiles']))]
rows += [dict(row_index=int(i),attempt=0,group=int(g),key=str(k),pdb_path=str(p),ref_smiles=str(s),subset='train')
         for i,g,k,p,s in zip(ids,tr['group'][ids],tr['key'][ids],tr['pdb_path'][ids],tr['smiles'][ids])]
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
np.save(out/'latents.npy',lat);pd.DataFrame(rows).to_csv(out/'attempts.csv',index=False)
print('saved',lat.shape)
