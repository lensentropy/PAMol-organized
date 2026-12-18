import pandas as pd, numpy as np, subprocess, json
from pathlib import Path
from rdkit import Chem
root=Path('/home/jiangtao/pamol-round912'); out=root/'docking/sage_first100'
(out/'receptors').mkdir(parents=True,exist_ok=True); (out/'ref').mkdir(parents=True,exist_ok=True)
d=pd.read_csv(root/'results/protocol/cross_sage_g1/molecules.csv')
dec=[]; att=[]; meta={}; ob='/home/jiangtao/bwm-pamol/env5090/bin/obabel'
for r,g in d.groupby('row_index'):
    g=g[g.valid==1].sort_values('attempt').head(100)
    if len(g)<100: print('short',r,len(g))
    for x in g.itertuples():
        dec.append(dict(idx=int(x.idx),smiles=str(x.canonical),valid=1))
        att.append(dict(row_index=int(r),attempt=int(x.attempt),key=str(x.key),group=int(x.group)))
    row0=g.iloc[0]; rel=str(row0.pdb_path)
    cands=[Path('/home/jiangtao/bwm-pamol/data')/rel,Path('/home/jiangtao/datasets/crossdocked/pocket10/crossdocked_pocket10')/rel]
    p=next((x for x in cands if x.exists()),None)
    if p is None: print('missing pdb',r,rel); continue
    rec=(out/'receptors'/f'r{r}.pdbqt'); raw=out/'receptors'/f'r{r}.raw.pdbqt'
    subprocess.run([ob,'-ipdb',str(p),'-opdbqt','-O',str(raw),'-h','-xr'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    rec.write_text(''.join([l for l in open(raw) if l.startswith(('ATOM','HETATM'))]))
    sdf=Path(str(p).replace('_pocket10.pdb','.sdf')); m=Chem.MolFromMolFile(str(sdf),removeHs=False); c=np.array(m.GetConformer().GetPositions()).mean(0).tolist()
    meta[str(r)]=dict(receptor=f'receptors/r{r}.pdbqt',center=c,key=str(row0.key))
    # reference ligand
    s=Chem.MolFromSmiles(str(row0.ref_smiles)); ref=(out/'ref'/f'r{r}.sdf'); Chem.MolToMolFile(s,str(ref)); rp=out/'ref'/f'r{r}.pdbqt'
    subprocess.run([ob,'-isdf',str(ref),'-opdbqt','-O',str(rp),'-h'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
pd.DataFrame(dec).to_csv(out/'decoded.csv',index=False); pd.DataFrame(att).to_csv(out/'attempts.csv',index=False)
json.dump(meta,open(out/'meta.json','w'),indent=1); print(len(dec),len(meta))
