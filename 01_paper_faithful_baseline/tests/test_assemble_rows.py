import json,subprocess,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from pamol_baseline.data import PocketData


def test_assemble_rows_builds_paper_morgan_rows_and_residue_level_sequence(tmp_path):
    csv=tmp_path/"train.csv";mol=tmp_path/"mol.npy";ps=tmp_path/"ps.npz";graph=tmp_path/"graphs"
    graph_train=graph/"train";graph_train.mkdir(parents=True)
    df=pd.DataFrame({"pdb_path":["g1/a.pdb","g1/b.pdb","g2/c.pdb","g2/d.pdb"],
                     "smiles":["CCO"]*4,"pdb_sequence":["ACD"]*4,"feat_row":[0,1,2,3]})
    df.to_csv(csv,index=False)
    np.save(mol,np.zeros((4,2053),np.float32))
    mol.with_suffix(".json").write_text(json.dumps({"representation":"Morgan fingerprint concatenated with LogP,TPSA,MW,HBA,HBD","config":{"radius":2,"n_bits":2048},"raw_feature_dim":2053,"512d_projection":"two-layer MLP input->1024->512 with ReLU"}))
    seq_features=np.empty((4,),dtype=object);seq_features[:]=[np.zeros((3,768),np.float32) for _ in range(4)]
    np.savez_compressed(ps,features=seq_features,lengths=np.asarray([3]*4))
    for i in range(4):
        np.savez(graph_train/f"{i:06d}.npz",x=np.zeros((3,34),np.float32),g=np.eye(3,dtype=np.float32),
                 coords=np.zeros((3,3),np.float32),coord_ok=np.asarray(True),sequence=np.asarray("ACD"))
    out=tmp_path/"data"
    subprocess.run([sys.executable,"-m","pamol_baseline.assemble_rows","--split","train","--csv",str(csv),
                    "--mol-features",str(mol),"--molecule-representation","paper","--ps",str(ps),
                    "--graph-root",str(graph),"--out",str(out),"--dev-fraction","0.5","--seed","0"],
                   check=True,cwd=Path(__file__).parents[1],env={**__import__("os").environ,"PYTHONPATH":"."},capture_output=True,text=True)
    data=PocketData(out,graph,load_test=False,molecule_representation="paper")
    assert data.tr["mol_features"].shape==(4,2053) and data.is_dev.sum()==2
    batch=data.graph_batch([0,1],device="cpu")
    assert batch["ps_residue"].shape==(2,3,768)
    assert batch["molecule_input"].shape==(2,2053)
    manifest=json.loads((out/"train_rows_manifest.json").read_text())
    assert manifest["n_coord_ok"]==4 and manifest["n_groups"]==2


def test_assemble_rows_builds_official_ddc_representation(tmp_path):
    csv=tmp_path/"train.csv";latent=tmp_path/"latent.npy";ps=tmp_path/"ps.npz";graph=tmp_path/"graphs"
    graph_train=graph/"train";graph_train.mkdir(parents=True)
    df=pd.DataFrame({"pdb_path":["g1/a.pdb","g1/b.pdb","g2/c.pdb","g2/d.pdb"],
                     "smiles":["CCO"]*4,"pdb_sequence":["ACD"]*4,"feat_row":[0,1,2,3]})
    df.to_csv(csv,index=False)
    np.save(latent,np.zeros((4,512),np.float32))
    latent.with_suffix(".json").write_text(json.dumps({"representation":"raw ChEMBL DDC latent; no normalization","ddc_model":"chembl"}))
    seq_features=np.empty((4,),dtype=object);seq_features[:]=[np.zeros((3,768),np.float32) for _ in range(4)]
    np.savez_compressed(ps,features=seq_features,lengths=np.asarray([3]*4))
    for i in range(4):
        np.savez(graph_train/f"{i:06d}.npz",x=np.zeros((3,34),np.float32),g=np.eye(3,dtype=np.float32),
                 coords=np.zeros((3,3),np.float32),coord_ok=np.asarray(True),sequence=np.asarray("ACD"))
    out=tmp_path/"data_ddc"
    subprocess.run([sys.executable,"-m","pamol_baseline.assemble_rows","--split","train","--csv",str(csv),
                    "--latent",str(latent),"--molecule-representation","ddc","--ps",str(ps),
                    "--graph-root",str(graph),"--out",str(out),"--dev-fraction","0.5","--seed","0"],
                   check=True,cwd=Path(__file__).parents[1],env={**__import__("os").environ,"PYTHONPATH":"."},capture_output=True,text=True)
    data=PocketData(out,graph,load_test=False,molecule_representation="ddc")
    assert data.tr["latent"].shape==(4,512)
    batch=data.graph_batch([0,1],device="cpu")
    assert batch["molecule_input"].shape==(2,512)
    assert torch.allclose(batch["latent"],batch["molecule_input"])
