import os, gzip, json, subprocess, numpy as np
from pathlib import Path
from rdkit import Chem
root=Path('/home/jiangtao/work/jepa5090/Drug-The-Whole-Genome/data/DUD-E')
out=Path('/home/jiangtao/pamol-round912/dude_panel'); (out/'ligands').mkdir(parents=True,exist_ok=True); (out/'receptors').mkdir(parents=True,exist_ok=True)
ob='/home/jiangtao/bwm-pamol/env5090/bin/obabel'
targets=['fa10','mk01']
meta={}
for t in targets:
    td=root/t
    # receptor
    rec=out/'receptors'/f'{t}.pdbqt'
    subprocess.run([ob,'-ipdb',str(td/'receptor.pdb'),'-opdbqt','-O',str(rec),'-h'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    # pocket center
    xyz=[]
    for l in open(td/'fpocket10A.pdb'):
        if l.startswith(('ATOM','HETATM')):
            try: xyz.append([float(l[30:38]),float(l[38:46]),float(l[46:54])])
            except: pass
    center=np.array(xyz).mean(0).tolist()
    # actives
    sdf=td/'actives_final.sdf.gz'
    supp=Chem.ForwardSDMolSupplier(gzip.open(sdf,'rb'))
    ligs=[]; k=0
    for m in supp:
        if m is None or k>=10: continue
        smi=Chem.MolToSmiles(m)
        fn=out/'ligands'/f'{t}_{k}.sdf'; Chem.MolToMolFile(m,str(fn))
        pdbqt=out/'ligands'/f'{t}_{k}.pdbqt'
        subprocess.run([ob,'-isdf',str(fn),'-opdbqt','-O',str(pdbqt),'-h'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        ligs.append(dict(t=t,k=k,smi=smi,ligand=str(pdbqt.relative_to(out))))
        k+=1
    meta[t]=dict(receptor=str(rec.relative_to(out)),center=center,actives=ligs)
json.dump(meta,open(out/'meta.json','w'),indent=1)
print(json.dumps({t:len(meta[t]['actives']) for t in meta},indent=1))
