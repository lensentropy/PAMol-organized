from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from .hypergraph import build_pamol_hypergraph, build_paper_spatial_hypergraph


def main():
    ap=argparse.ArgumentParser(description="Build one PAMol hypergraph cache from residue coordinates and 34-d features.")
    ap.add_argument("--input",type=Path,required=True,help="NPZ containing coords [N,3] and x [N,34].")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--cutoff",type=float,default=5.0);ap.add_argument("--sequence-k",type=int,default=5)
    ap.add_argument("--hypergraph-mode",choices=["paper","public_code"],default="paper")
    args=ap.parse_args()
    with np.load(args.input,allow_pickle=False) as z:
        coords=np.asarray(z["coords"],dtype=np.float32);x=np.asarray(z["x"],dtype=np.float32)
        coord_ok=bool(z["coord_ok"]) if "coord_ok" in z.files else False
    if args.hypergraph_mode == "paper":
        H,G=build_paper_spatial_hypergraph(coords,args.cutoff);structure_matrix=None
    else:
        H,G,structure_matrix=build_pamol_hypergraph(coords,x,args.cutoff,args.sequence_k)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    payload={"x":x,"g":G,"coords":coords,"coord_ok":np.asarray(coord_ok),"H":H,
             "hypergraph_mode":np.asarray(args.hypergraph_mode)}
    if structure_matrix is not None:payload["structure_matrix"]=structure_matrix
    np.savez_compressed(args.out,**payload)
    print({"out":str(args.out),"n_residues":len(x),"n_hyperedges":H.shape[1],"node_dim":x.shape[1],"g_shape":list(G.shape),"coord_ok":coord_ok,"hypergraph_mode":args.hypergraph_mode})

if __name__=="__main__":main()
