from __future__ import annotations
import numpy as np


def incidence_to_propagation(H, edge_weights=None, eps=1e-12):
    """Compute the PAMol HGNN propagation matrix from a hypergraph incidence matrix.

    Implements G = Dv^-1/2 H W De^-1 H^T Dv^-1/2.
    H is [num_residues, num_hyperedges]. If no edge weights are provided,
    W=I. The resulting G is symmetric and can be cached alongside the 34-d
    residue feature matrix X_h.
    """
    H=np.asarray(H,dtype=np.float64)
    if H.ndim!=2 or H.shape[0]<1 or H.shape[1]<1:
        raise ValueError(f"H must be a non-empty 2D incidence matrix, got {H.shape}")
    if not np.isfinite(H).all() or np.any(H<0):raise ValueError("H must be finite and non-negative")
    if edge_weights is None:w=np.ones(H.shape[1],dtype=np.float64)
    else:
        w=np.asarray(edge_weights,dtype=np.float64).reshape(-1)
        if len(w)!=H.shape[1] or not np.isfinite(w).all() or np.any(w<=0):
            raise ValueError("edge_weights must be positive finite values, one per hyperedge")
    de=H.sum(axis=0)
    dv=H@w
    inv_de=np.zeros_like(de);inv_de[de>eps]=1.0/de[de>eps]
    inv_sqrt_dv=np.zeros_like(dv);inv_sqrt_dv[dv>eps]=1.0/np.sqrt(dv[dv>eps])
    middle=(H*w[None,:])@np.diag(inv_de)@H.T
    G=inv_sqrt_dv[:,None]*middle*inv_sqrt_dv[None,:]
    return G.astype(np.float32)



def build_pamol_hypergraph(coords, residue_features, cutoff=5.0, sequence_k=5):
    """Recreate the public ProteinDataset hyperedge groups.

    Hyperedges are concatenated from: (1) CA spatial neighbourhoods with
    distance <= cutoff; (2) windows of `sequence_k` consecutive residues;
    (3) residue-feature neighbourhoods with pairwise distance <= mean distance.
    Returns H, normalized G, and the spatial/sequence correlation matrix used
    as an extra feature in the public release. The paper-spec baseline keeps
    the fixed 34-d residue feature matrix separate and uses G for propagation.
    """
    xyz=np.asarray(coords,dtype=np.float64)
    feat=np.asarray(residue_features,dtype=np.float64)
    if xyz.ndim!=2 or xyz.shape[1]!=3:raise ValueError(f"coords must be [N,3], got {xyz.shape}")
    if feat.ndim!=2 or feat.shape[0]!=len(xyz):raise ValueError("residue_features must align with coords")
    if len(xyz)<1 or not np.isfinite(xyz).all() or not np.isfinite(feat).all():
        raise ValueError("coords/features must be non-empty and finite")
    diff=xyz[:,None,:]-xyz[None,:,:]
    dist=np.sqrt(np.sum(diff*diff,axis=-1))
    spatial=(dist<=float(cutoff)).astype(np.float64).T
    row_mean=np.mean(dist*dist,axis=-1,keepdims=True)
    spatial_corr=np.exp(-(dist*dist)/np.maximum(row_mean,1e-12))
    spatial_corr[dist>float(cutoff)]=0.0
    n=len(xyz)
    sequence=np.zeros((n,n),dtype=np.float64)
    for i in range(n):
        sequence[i:min(i+int(sequence_k),n),i]=1.0
    sequence_corr=np.zeros((n,n),dtype=np.float64)
    for e in range(sequence.shape[1]):
        members=np.flatnonzero(sequence[:,e])
        sequence_corr[np.ix_(members,members)]=1.0
    f_diff=feat[:,None,:]-feat[None,:,:]
    f_dist=np.sqrt(np.sum(f_diff*f_diff,axis=-1))
    feature_edges=(f_dist<=float(np.mean(f_dist))).astype(np.float64).T
    H=np.hstack([spatial,sequence,feature_edges])
    structure_matrix=np.hstack([spatial_corr.T,sequence_corr]).astype(np.float32)
    return H.astype(np.float32),incidence_to_propagation(H),structure_matrix


def build_paper_spatial_hypergraph(coords, cutoff=5.0):
    """Build the paper-described spatial hypergraph only.

    Each residue i defines a hyperedge containing residues j != i whose CA
    distance D_ij is strictly smaller than the paper's 5 Å threshold. The
    paper defines a diagonal hyperedge-weight matrix W but does not specify
    learned/non-unit values; unit weights (W=I) are used as an explicit
    neutral implementation choice.
    """
    xyz = np.asarray(coords, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 1:
        raise ValueError(f"coords must be non-empty [N,3], got {xyz.shape}")
    if not np.isfinite(xyz).all():
        raise ValueError("coords must be finite")
    diff = xyz[:, None, :] - xyz[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    # H[v,e_i] = 1 iff v is within 5 Å of central residue i; i != j.
    H = (dist < float(cutoff)).astype(np.float32)
    np.fill_diagonal(H, 0.0)
    if not np.any(H):
        raise ValueError("Spatial hypergraph has no memberships; check pocket coordinates/cutoff")
    G = incidence_to_propagation(H, edge_weights=np.ones(H.shape[1], dtype=np.float32))
    return H, G

def save_graph_cache(path, X_h, H, edge_weights=None):
    X=np.asarray(X_h,dtype=np.float32)
    if X.ndim!=2 or X.shape[1]!=34:raise ValueError(f"Expected X_h [N,34], got {X.shape}")
    if np.asarray(H).shape[0]!=len(X):raise ValueError("H rows must align with residue feature rows")
    G=incidence_to_propagation(H,edge_weights)
    from pathlib import Path
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,x=X,g=G)
    return path
