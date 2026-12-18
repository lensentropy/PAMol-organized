import subprocess, numpy as np, json, os
from rdkit import Chem
from rdkit.Chem import rdMolAlign
import sys
sys.path.append('/home/jiangtao/pamol-round912/code')
refs={
 '00000':'/home/jiangtao/bwm-pamol/data/BSD_ASPTE_1_130_0/2z3h_A_rec_1wn6_bst_lig_tt_docked_3.sdf',
 '00005':'/home/jiangtao/bwm-pamol/data/NAGZ_VIBCH_1_330_0/3gs6_A_rec_2oxn_oan_lig_tt_docked_4.sdf',
 '00010':'/home/jiangtao/bwm-pamol/data/FKB1A_HUMAN_2_108_0/1d7j_A_rec_1tco_fk5_lig_tt_docked_0.sdf',
 '00015':'/home/jiangtao/datasets/crossdocked/pocket10/crossdocked_pocket10/SIR3_HUMAN_117_398_0/5d7n_D_rec_4jt9_1ns_lig_tt_min_0.sdf'}
out={}
for k,rp in refs.items():
    pp=f'/home/jiangtao/pamol-round912/recip_pose/pose_{k}.pdbqt'
    sp=f'/tmp/pose_{k}.sdf'
    subprocess.run(['/home/jiangtao/bwm-pamol/env5090/bin/obabel','-ipdbqt',pp,'-osdf','-O',sp],check=True,stdout=subprocess.DEVNULL)
    ref=Chem.MolFromMolFile(rp,removeHs=True); pose=Chem.MolFromMolFile(sp,removeHs=True)
    try:
        rms=rdMolAlign.GetBestRMS(pose,ref)
    except Exception as e:
        rms=None
    out[k]=dict(rms=float(rms) if rms is not None else None,n_ref=ref.GetNumAtoms(),n_pose=pose.GetNumAtoms())
print(json.dumps(out,indent=1)); open('/home/jiangtao/pamol-round912/results/reciprocal_rmsd.json','w').write(json.dumps(out,indent=1))
