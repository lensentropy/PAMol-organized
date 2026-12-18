from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd


def pocket_key(p):return str(p).strip().replace("\\","/").split("/")[0]


def load_dev_groups(path):
    obj=json.loads(Path(path).read_text())
    if isinstance(obj,list):return set(map(str,obj))
    for key in ("dev_pockets","dev_groups","groups"):
        if key in obj:return set(map(str,obj[key]))
    raise ValueError("dev groups JSON must be a list or contain dev_pockets/dev_groups/groups")


def load_residue_protein_features(path, n_rows):
    path=Path(path)
    if path.suffix.lower()==".npz":
        with np.load(path,allow_pickle=True) as z:
            if "features" not in z.files:raise ValueError(f"{path} must contain `features`")
            feats=np.asarray(z["features"],dtype=object)
    else:
        raise ValueError("ProteinBERT features must be residue-level NPZ from encode_proteins.py; pooled [N,768] arrays are not valid for paper MCF")
    if feats.shape!=(n_rows,):raise ValueError(f"Protein feature row count mismatch: {feats.shape} != ({n_rows},)")
    result=[]
    for i,item in enumerate(feats):
        x=np.asarray(item,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=768 or len(x)<1 or not np.isfinite(x).all():
            raise ValueError(f"Invalid residue-level ProteinBERT feature row {i}: {x.shape}")
        result.append(x)
    return result


def main():
    ap=argparse.ArgumentParser(description="Assemble row-aligned PAMol arrays from CSV, residue-level ProteinBERT features, molecule representation and graph cache.")
    ap.add_argument("--split",choices=["train","test"],required=True)
    ap.add_argument("--csv",type=Path,required=True);ap.add_argument("--ps",type=Path,required=True)
    ap.add_argument("--molecule-representation",choices=["paper","ddc"],default="paper")
    ap.add_argument("--latent",type=Path,default=None,help="[N,512] DDC latent; required for --molecule-representation ddc")
    ap.add_argument("--mol-features",type=Path,default=None,help="[N, Morgan bits + 5 descriptors] raw paper representation; required for --molecule-representation paper")
    ap.add_argument("--graph-root",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--pdb-column",default="pdb_path");ap.add_argument("--smiles-column",default="smiles")
    ap.add_argument("--sequence-column",default="pdb_sequence");ap.add_argument("--group-column",default=None)
    ap.add_argument("--graph-index-column",default="feat_row")
    ap.add_argument("--coords",type=Path,default=None,help="Optional [N,L,3] CA coordinates aligned to CSV rows.")
    ap.add_argument("--coord-ok",type=Path,default=None,help="Optional bool [N] indicating real CA coordinates.")
    ap.add_argument("--dev-groups-json",type=Path,default=None);ap.add_argument("--dev-fraction",type=float,default=0.1);ap.add_argument("--seed",type=int,default=0)
    args=ap.parse_args();df=pd.read_csv(args.csv,keep_default_na=False)
    for col in (args.pdb_column,args.smiles_column,args.sequence_column):
        if col not in df:raise ValueError(f"CSV missing column {col}")
    n=len(df);protein_features=load_residue_protein_features(args.ps,n)
    if args.molecule_representation=="paper" and args.mol_features is None:
        raise ValueError("--mol-features is required for --molecule-representation paper")
    if args.molecule_representation=="ddc" and args.latent is None:
        raise ValueError("--latent is required for --molecule-representation ddc")
    ps_object=np.empty((n,),dtype=object);ps_object[:]=protein_features
    payload={"ps":ps_object,"molecule_representation":np.asarray(args.molecule_representation)}
    molecule_meta_path = (args.mol_features if args.molecule_representation=="paper" else args.latent).with_suffix(".json")
    if not molecule_meta_path.is_file():
        raise FileNotFoundError(f"Missing molecule feature metadata sidecar: {molecule_meta_path}; use encode_molecules_paper.py or encode_molecules_ddc.py")
    molecule_meta = json.loads(molecule_meta_path.read_text())
    if not molecule_meta:
        raise ValueError(f"Molecule feature metadata is empty: {molecule_meta_path}")
    payload["molecule_feature_metadata"] = np.asarray(json.dumps(molecule_meta,sort_keys=True))
    if args.molecule_representation=="ddc":
        if args.latent is None:raise ValueError("--latent is required for --molecule-representation ddc")
        z=np.asarray(np.load(args.latent),dtype=np.float32).reshape(n,-1)
        if z.shape!=(n,512) or not np.isfinite(z).all():raise ValueError(f"DDC latent must be finite [N,512], got {z.shape}")
        payload["latent"]=z
        molecule_dim=512
    else:
        if args.mol_features is None:raise ValueError("--mol-features is required for --molecule-representation paper")
        mf=np.asarray(np.load(args.mol_features),dtype=np.float32)
        if mf.ndim!=2 or mf.shape[0]!=n or mf.shape[1]<6 or not np.isfinite(mf).all():
            raise ValueError(f"Paper Morgan+physchem features must be finite [N, n_bits+5], got {mf.shape}")
        payload["mol_features"]=mf
        molecule_dim=int(mf.shape[1])
    pdb=df[args.pdb_column].astype(str).to_numpy(dtype=object)
    smiles=df[args.smiles_column].astype(str).to_numpy(dtype=object)
    seq=df[args.sequence_column].astype(str).to_numpy(dtype=object)
    group=(df[args.group_column].astype(str).to_numpy(dtype=object) if args.group_column else np.asarray([pocket_key(x) for x in pdb],dtype=object))
    if args.graph_index_column in df:graph_index=df[args.graph_index_column].to_numpy(dtype=np.int64)
    else:graph_index=np.arange(n,dtype=np.int64)
    coord_input=np.load(args.coords,allow_pickle=True) if args.coords else None
    coord_ok_input=np.asarray(np.load(args.coord_ok),dtype=bool) if args.coord_ok else None
    if coord_input is not None and len(coord_input)!=n:raise ValueError("--coords row count mismatch")
    if coord_ok_input is not None and coord_ok_input.shape!=(n,):raise ValueError("--coord-ok must be [N]")
    graph_dir=args.graph_root/args.split;graph_data=[];max_nodes=0;coord_ok=np.zeros(n,dtype=bool)
    for i,gi in enumerate(graph_index):
        path=graph_dir/f"{int(gi):06d}.npz"
        if not path.is_file():raise FileNotFoundError(path)
        with np.load(path,allow_pickle=False) as z:
            x=np.asarray(z["x"],dtype=np.float32);g=np.asarray(z["g"],dtype=np.float32)
            gc=np.asarray(z["coords"],dtype=np.float32) if "coords" in z.files else None
            gok=bool(z["coord_ok"]) if "coord_ok" in z.files else False
            graph_sequence=str(z["sequence"]) if "sequence" in z.files else None
        if x.ndim!=2 or x.shape[1]!=34 or g.shape!=(len(x),len(x)):raise ValueError(f"Bad graph cache {path}: x={x.shape}, g={g.shape}")
        if len(protein_features[i])!=len(x):raise ValueError(f"ProteinBERT residue count {len(protein_features[i])} does not match PDB/DSSP graph residue count {len(x)} at row {i}; check sequence alignment")
        if graph_sequence is not None and graph_sequence!=seq[i]:
            raise ValueError(f"CSV sequence and PDB/DSSP sequence mismatch at row {i}: {len(seq[i])} vs {len(graph_sequence)} residues")
        c=np.asarray(coord_input[i],dtype=np.float32)[:len(x)] if coord_input is not None else gc
        if c is None:c=np.zeros((len(x),3),np.float32)
        if c.shape!=(len(x),3):raise ValueError(f"Coordinate alignment mismatch for {path}: {c.shape}")
        ok=bool(coord_ok_input[i]) if coord_ok_input is not None else gok
        if not np.isfinite(c).all():ok=False;c=np.zeros((len(x),3),np.float32)
        graph_data.append((x,g,c));max_nodes=max(max_nodes,len(x));coord_ok[i]=ok
    Xcoords=np.zeros((n,max_nodes,3),dtype=np.float32)
    for i,(_,_,c) in enumerate(graph_data):Xcoords[i,:len(c)]=c
    if args.split=="train":
        if args.dev_groups_json:dev_groups=load_dev_groups(args.dev_groups_json)
        else:
            groups=sorted(set(map(str,group)));rng=np.random.default_rng(args.seed);rng.shuffle(groups)
            ndev=max(1,int(round(len(groups)*args.dev_fraction)));dev_groups=set(groups[:ndev])
        is_dev=np.asarray([str(g) in dev_groups for g in group],dtype=bool)
        if not is_dev.any() or is_dev.all():raise ValueError("Group split produced empty train or dev partition")
        out_path=args.out/"rows_v2.npz"
    else:
        is_dev=None;out_path=args.out/"test_rows_v2.npz"
    payload.update({"graph_index":graph_index,"group":group,"key":np.asarray([pocket_key(x) for x in pdb],dtype=object),
        "pdb_path":pdb,"smiles":smiles,"seq":seq,"coords":Xcoords,"coord_ok":coord_ok})
    if is_dev is not None:payload["is_dev"]=is_dev
    args.out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out_path,**payload)
    manifest={"split":args.split,"n_rows":n,"n_groups":len(set(map(str,group))),
        "molecule_representation":args.molecule_representation,"molecule_input_dim":molecule_dim,
        "molecule_feature_metadata":molecule_meta,
        "n_coord_ok":int(coord_ok.sum()),"n_coord_fallback":int((~coord_ok).sum()),
        "protein_feature_shape":"per-row [L_i,768] residue-level TAPE output",
        "train_rows":int((~is_dev).sum()) if is_dev is not None else None,
        "dev_rows":int(is_dev.sum()) if is_dev is not None else None,
        "dev_groups":sorted(dev_groups) if args.split=="train" else None,
        "row_order":"exact CSV row order; all feature arrays and graph_index must align"}
    (args.out/f"{args.split}_rows_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"out":str(out_path),**manifest},indent=2))
if __name__=="__main__":main()
