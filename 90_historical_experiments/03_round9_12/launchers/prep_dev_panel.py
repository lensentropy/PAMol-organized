import numpy as np, subprocess, json, os
from pathlib import Path
from rdkit import Chem
d=np.load('/home/jiangtao/pamol-modlab/data/rows_v2.npz',allow_pickle=True)
dev=np.flatnonzero(d['is_dev'].astype(bool))
seen=[]; rows=[]
for i in dev:
    g=int(d['group'][i])
    if g not in seen:
        seen.append(g); rows.append(int(i))
    if len(rows)>=4: break
out=Path('/home/jiangtao/pamol-round912/docking/dev_panel'); (out/'receptors').mkdir(parents=True,exist_ok=True); (out/'ligands').mkdir(parents=True,exist_ok=True)
ob='/home/jiangtao/bwm-pamol/env5090/bin/obabel'
meta={}
for k,r in enumerate(rows):
    rel=str(d['pdb_path'][r]); cands=[Path('/home/jiangtao/bwm-pamol/data')/rel,Path('/home/jiangtao/datasets/crossdocked/pocket10/crossdocked_pocket10')/rel]
    p=next((x for x in cands if x.exists()),None)
    sdf=Path(str(p).replace('_pocket10.pdb','.sdf'))
    if p is None or not sdf.exists(): print('missing',r,rel); continue
    raw=out/f'receptors/r{k}.raw.pdbqt'; rec=out/f'receptors/r{k}.pdbqt'
    subprocess.run([ob,'-ipdb',str(p),'-opdbqt','-O',str(raw),'-h','-xr'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    open(rec,'w').writelines([l for l in open(raw) if l.startswith(('ATOM','HETATM'))])
    m=Chem.MolFromMolFile(str(sdf),removeHs=False); c=np.array(m.GetConformer().GetPositions()).mean(0).tolist()
    lig=out/f'ligands/l{k}.sdf'; Chem.MolToMolFile(Chem.MolFromSmiles(str(d['smiles'][r])),str(lig))
    lp=out/f'ligands/l{k}.pdbqt'; subprocess.run([ob,'-isdf',str(lig),'-opdbqt','-O',str(lp),'-h'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    meta[str(k)]=dict(row=r,key=str(d['key'][r]),smiles=str(d['smiles'][r]),receptor=f'receptors/r{k}.pdbqt',ligand=f'ligands/l{k}.pdbqt',center=c)
json.dump(meta,open(out/'meta.json','w'),indent=1); print(json.dumps(meta,indent=1))
