import pandas as pd, subprocess, json
from pathlib import Path
from rdkit import Chem
rows=[0,10,20,30]; d=pd.read_csv('/home/jiangtao/pamol-round912/results/combined_topqed100.csv')
out=Path('/home/jiangtao/pamol-round912/docking/topqed'); (out/'ligands').mkdir(parents=True,exist_ok=True)
ob='/home/jiangtao/bwm-pamol/env5090/bin/obabel'
sel=d[d.row_index.isin(rows)].groupby('row_index').head(5)
att=[]
for k,x in enumerate(sel.itertuples()):
    p=out/'ligands'/f'l{k}.sdf'; Chem.MolToMolFile(Chem.MolFromSmiles(str(x.canonical)),str(p))
    q=out/'ligands'/f'l{k}.pdbqt'; subprocess.run([ob,'-isdf',str(p),'-opdbqt','-O',str(q),'-h'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    att.append(dict(idx=k,row=int(x.row_index),ligand=f'modlab/topqed/ligands/l{k}.pdbqt',qed=float(x.qed),src=str(x.src)))
(out/'selected.csv').write_text(pd.DataFrame(att).to_csv(index=False)); print(len(att))
