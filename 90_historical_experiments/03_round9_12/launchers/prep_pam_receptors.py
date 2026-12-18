import numpy as np, subprocess, os, json
from pathlib import Path
from r912.repr_data import canon
d=np.load('/home/jiangtao/pamol-modlab/data/test_rows_v2.npz',allow_pickle=True)
out=Path('/home/jiangtao/pamol-round912/docking/pam_rebuild'); out.mkdir(parents=True,exist_ok=True)
ob='/home/jiangtao/bwm-pamol/env5090/bin/obabel'
cent=json.load(open('/home/jiangtao/pamol-round912/reciprocal_centers.json'))
for r in [0,10,20,30]:
    rel=str(d['pdb_path'][r]); cands=[Path('/home/jiangtao/bwm-pamol/data')/rel, Path('/home/jiangtao/datasets/crossdocked/pocket10/crossdocked_pocket10')/rel]
    p=next((x for x in cands if x.exists()),None)
    if p is None: print('missing',r,rel); continue
    tmp=out/f'r{r}.raw.pdbqt'; q=out/f'r{r}.pdbqt'
    subprocess.run([ob,'-ipdb',str(p),'-opdbqt','-O',str(tmp),'-h','-xr'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    lines=[l for l in open(tmp) if l.startswith(('ATOM','HETATM'))]
    open(q,'w').writelines(lines)
    print(r,p,len(lines))
