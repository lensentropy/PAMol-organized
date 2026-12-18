from __future__ import annotations
from pathlib import Path
import hashlib
import sys
import numpy as np
import torch

BASELINE_ROOT = Path(__file__).resolve().parents[2] / "01_paper_faithful_baseline"
if str(BASELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(BASELINE_ROOT))
from pamol_baseline.data import (common_subset_indices, pocket_fingerprint as shared_pocket_fingerprint,
                                 compute_row_hash as shared_compute_row_hash)

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {a: i + 4 for i, a in enumerate(AA)}
PAD, CLS, EOS, UNK = 0, 1, 2, 3
VOCAB = 24


def seq_to_ids(seq: str, max_len: int = 1024):
    # Residue-only tokens so replacement sequence encoders align with graph nodes.
    ids = [AA_TO_ID.get(a, UNK) for a in seq.upper()][:max_len]
    return ids, [1] * len(ids)


def compute_row_hash(rows):
    """Use the canonical baseline row hash so E1-E8 and B0/E0 compare identically."""
    return shared_compute_row_hash(rows)



class PocketData:
    """Minimal row-aligned dataset for end-to-end E0/E1-E8 training.

    rows_v2.npz / test_rows_v2.npz contain raw DDC latent, TAPE 768-d sequence
    features, raw sequence strings, pocket group, graph index and pdb_path.
    Graph cache files contain x:[N,34], g:[N,N], optionally coords:[N,3].
    """
    def __init__(self, root, graph_root, load_test=False):
        self.root=Path(root);self.graph_root=Path(graph_root)
        self.tr=np.load(self.root/"rows_v2.npz",allow_pickle=True)
        self.te=np.load(self.root/"test_rows_v2.npz",allow_pickle=True) if load_test else None
        self._validate(self.tr,"train")
        if self.te is not None:self._validate(self.te,"test")
        if "is_dev" not in self.tr.files:raise ValueError("rows_v2.npz must contain is_dev")
        if "seq" not in self.tr.files:
            raise ValueError("E1-E8 requires raw amino-acid `seq` arrays in train rows")
        if self.te is not None and "seq" not in self.te.files:
            raise ValueError("Final test sampling requires raw amino-acid `seq` arrays in test rows")
        if "coord_ok" not in self.tr.files:
            raise ValueError("E1-E8 common-subset comparison requires explicit coord_ok flags in train rows")
        if self.te is not None and "coord_ok" not in self.te.files:
            raise ValueError("Final test sampling requires explicit coord_ok flags in test rows")
        self.is_dev=np.asarray(self.tr["is_dev"],dtype=bool)
        self.group=np.asarray(self.tr["group"])
        self.test_group=np.asarray(self.te["group"]) if self.te is not None else None
        self.raw_train_idx=np.flatnonzero(~self.is_dev);self.raw_dev_idx=np.flatnonzero(self.is_dev)
        if set(map(str,self.group[self.raw_train_idx])) & set(map(str,self.group[self.raw_dev_idx])):
            raise ValueError("Train/dev target group overlap")
        self.coord_ok=np.asarray(self.tr["coord_ok"],dtype=bool)
        self.train_idx,self.dev_idx=common_subset_indices(self.tr)
        self.coordinate_subset="coord_ok_true"
        self.test_coord_ok=np.asarray(self.te["coord_ok"],dtype=bool) if self.te is not None else None
        self.train_seq=[str(s) for s in self.tr["seq"]]
        self.test_seq=[str(s) for s in self.te["seq"]] if self.te is not None else None
        self.train_keys=[str(p) for p in self.tr["pdb_path"]]
        self.test_keys=[str(p) for p in self.te["pdb_path"]] if self.te is not None else None
        self.graph_root_train=self.graph_root/"train";self.graph_root_test=self.graph_root/"test"

    @property
    def train_row_hash(self):return compute_row_hash(self.tr)

    def pocket_fingerprint(self,indices):
        return shared_pocket_fingerprint(self.tr,indices)

    @staticmethod
    def _validate(rows,label):
        required={"latent","ps","graph_index","group","pdb_path","smiles","coord_ok"}
        missing=required-set(rows.files)
        if missing:raise ValueError(f"{label} rows missing {sorted(missing)}")
        n=len(rows["pdb_path"])
        if np.asarray(rows["coord_ok"]).shape!=(n,):raise ValueError(f"{label} coord_ok must be bool [N]")
        z=np.asarray(rows["latent"]);ps=np.asarray(rows["ps"],dtype=object)
        if z.reshape(n,-1).shape[1]!=512:raise ValueError(f"{label} DDC latent must be 512-d, got {z.shape}")
        if ps.shape!=(n,):raise ValueError(f"{label} ps must be object[N] residue-level features")
        for i,item in enumerate(ps):
            a=np.asarray(item,dtype=np.float32)
            if a.ndim!=2 or a.shape[1]!=768 or not np.isfinite(a).all():raise ValueError(f"{label} ps row {i} must be [L_i,768]")
        for k in required:
            if len(rows[k])!=n:raise ValueError(f"{label} alignment mismatch for {k}")
        if not np.isfinite(z).all():raise ValueError(f"{label} has NaN/Inf DDC features")

    def _batch(self,indices,device,split):
        if split=="test" and self.te is None:raise RuntimeError("Test split not loaded; use load_test=True only for final evaluation")
        if split not in ("train","test"):raise ValueError(split)
        rows=self.tr if split=="train" else self.te
        graph_root=self.graph_root_train if split=="train" else self.graph_root_test
        indices=np.asarray(list(indices),dtype=np.int64)
        if len(indices)==0:raise ValueError("Empty graph batch")
        xs=[];gs=[];coords=[];seq_features=[];coord_ok=self.coord_ok if split=="train" else self.test_coord_ok
        for i in indices:
            gi=int(rows["graph_index"][i]);path=graph_root/f"{gi:06d}.npz"
            if not path.is_file():raise FileNotFoundError(path)
            with np.load(path,allow_pickle=False) as g:
                x=np.asarray(g["x"],dtype=np.float32);a=np.asarray(g["g"],dtype=np.float32)
                graph_coords=np.asarray(g["coords"],dtype=np.float32) if "coords" in g.files else None
            if x.ndim!=2 or x.shape[1]!=34 or a.shape!=(len(x),len(x)):
                raise ValueError(f"Invalid graph cache {path}: x={x.shape}, g={a.shape}")
            if "coords" in rows.files:
                c=np.asarray(rows["coords"][i],dtype=np.float32)[:len(x)]
            elif graph_coords is not None:c=graph_coords
            else:c=np.zeros((len(x),3),dtype=np.float32)
            if c.shape!=(len(x),3):raise ValueError(f"Coordinates not aligned for {path}: {c.shape}")
            ps=np.asarray(rows["ps"][int(i)],dtype=np.float32)
            if ps.shape!=(len(x),768):raise ValueError(f"Residue alignment mismatch at row {i}: graph={len(x)}, ProteinBERT={ps.shape}")
            xs.append(x);gs.append(a);coords.append(c);seq_features.append(ps)
        maxn=max(len(x) for x in xs);b=len(indices)
        X=torch.zeros((b,maxn,34));G=torch.zeros((b,maxn,maxn));C=torch.zeros((b,maxn,3));M=torch.zeros((b,maxn),dtype=torch.bool);PSR=torch.zeros((b,maxn,768))
        for j,(x,g,c,ps) in enumerate(zip(xs,gs,coords,seq_features)):
            n=len(x);X[j,:n]=torch.from_numpy(x);G[j,:n,:n]=torch.from_numpy(g);C[j,:n]=torch.from_numpy(c);M[j,:n]=True;PSR[j,:n]=torch.from_numpy(ps)
        latent=np.asarray(rows["latent"][indices],dtype=np.float32).reshape(b,512)
        ps_denom=M.sum(1,keepdim=True).clamp_min(1).to(PSR.dtype)
        ps_pooled=(PSR.sum(1)/ps_denom).cpu().numpy()
        return {"x":X.to(device),"g":G.to(device),"coords":C.to(device),"mask":M.to(device),
                "ps_residue":PSR.to(device),"ps":torch.from_numpy(ps_pooled).to(device),
                "latent":torch.from_numpy(latent).to(device),
                "row_indices":indices,"coord_ok":coord_ok[indices]}

    def graph_batch(self,indices,device="cuda"):
        return self._batch(indices,device,"train")

    def test_graph_batch(self,device="cuda"):
        if self.te is None:raise RuntimeError("Test split not loaded; use load_test=True only for final evaluation")
        return self._batch(np.arange(len(self.te["pdb_path"])),device,"test")
