from __future__ import annotations
from pathlib import Path
from typing import Iterable
import hashlib
import json
import numpy as np
import torch


def _hash_value(h, value):
    if isinstance(value, np.ndarray):
        h.update(str(value.shape).encode()+b"\0")
        h.update(value.dtype.str.encode()+b"\0")
        if value.dtype.kind == "O":
            for item in value.reshape(-1): _hash_value(h, item)
        else:
            h.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, (str, bytes)):
        h.update(value.encode("utf-8") if isinstance(value, str) else value)
    else:
        h.update(repr(value).encode("utf-8"))


def compute_row_hash(rows):
    """Stable signature for the selected molecule and pocket feature arrays."""
    h=hashlib.sha256()
    keys=("graph_index","latent","mol_features","molecule_representation","molecule_feature_metadata","ps","group","pdb_path","smiles","is_dev","seq","coords","coord_ok")
    for key in keys:
        if key not in rows.files:continue
        h.update(key.encode("utf-8")+b"\0")
        arr=np.asarray(rows[key])
        if arr.dtype.kind == "O":
            h.update(str(arr.shape).encode()+b"\0")
            for item in arr.reshape(-1):_hash_value(h,np.asarray(item) if isinstance(item,(list,tuple,np.ndarray)) else item)
        else:_hash_value(h,arr)
    return h.hexdigest()


def common_subset_indices(rows):
    """Return shared coord_ok=True train/dev row indices for all comparisons."""
    required={"is_dev","coord_ok","group","pdb_path"}
    missing=required-set(rows.files)
    if missing:raise ValueError(f"rows_v2.npz is missing common-subset fields: {sorted(missing)}")
    is_dev=np.asarray(rows["is_dev"],dtype=bool);coord_ok=np.asarray(rows["coord_ok"],dtype=bool)
    n_rows=len(rows["pdb_path"])
    if is_dev.shape!=(n_rows,) or coord_ok.shape!=(n_rows,):raise ValueError("is_dev and coord_ok must align with all rows")
    train_idx=np.flatnonzero((~is_dev)&coord_ok);dev_idx=np.flatnonzero(is_dev&coord_ok)
    if not len(train_idx) or not len(dev_idx):raise ValueError("Common coord_ok=True subset has an empty train or dev split")
    return train_idx,dev_idx


def pocket_fingerprint(rows,indices):
    indices=np.asarray(indices,dtype=np.int64)
    if "pdb_path" not in rows.files or "group" not in rows.files:raise ValueError("pdb_path and group are required")
    keys=np.asarray(rows["key"]) if "key" in rows.files else None
    records=[]
    for i in indices:
        pdb=str(rows["pdb_path"][int(i)]).replace("\\","/");group=str(rows["group"][int(i)])
        key=str(keys[int(i)]) if keys is not None else pdb.split("/")[0]
        records.append((pdb,key,group))
    return hashlib.sha256("\n".join("\t".join(x) for x in sorted(records)).encode()).hexdigest()


class PocketData:
    """Row-aligned CrossDocked pocket and molecule features.

    `ps` is an object array with one residue-level [L_i,768] TAPE feature matrix
    per pocket. `molecule_representation` selects either:
      - `paper`: mol_features [N, Morgan_bits+5] (Morgan + LogP/TPSA/MW/HBA/HBD)
      - `ddc`: latent [N,512] raw public ChEMBL DDC representation.
    """
    def __init__(self,data_root:str|Path,graph_root:str|Path,load_test:bool=False,
                 molecule_representation:str|None=None):
        self.root=Path(data_root);self.graph_root=Path(graph_root)
        self.tr=np.load(self.root/"rows_v2.npz",allow_pickle=True);self.te=None
        if load_test:
            self.te=np.load(self.root/"test_rows_v2.npz",allow_pickle=True)
            self._validate_rows(self.te,"test",molecule_representation)
        self._validate_rows(self.tr,"train",molecule_representation)
        if "is_dev" not in self.tr.files:raise ValueError("rows_v2.npz must contain is_dev")
        if "coord_ok" not in self.tr.files:raise ValueError("rows_v2.npz must contain coord_ok")
        if self.te is not None and "coord_ok" not in self.te.files:raise ValueError("test_rows_v2.npz must contain coord_ok")
        stored_rep=self._read_representation(self.tr)
        self.molecule_representation=molecule_representation or stored_rep
        if self.molecule_representation!=stored_rep:raise ValueError(f"Requested {self.molecule_representation} but rows_v2.npz contains {stored_rep}")
        if self.te is not None and self._read_representation(self.te)!=self.molecule_representation:
            raise ValueError("Train and test rows use different molecule representations")
        if self.te is not None:
            train_meta=self._read_molecule_meta(self.tr);test_meta=self._read_molecule_meta(self.te)
            if self._molecule_meta_signature(train_meta,self.molecule_representation)!=self._molecule_meta_signature(test_meta,self.molecule_representation):
                raise ValueError("Train and test molecule feature configurations differ")
        self.is_dev=np.asarray(self.tr["is_dev"],dtype=bool);self.coord_ok=np.asarray(self.tr["coord_ok"],dtype=bool)
        self.test_coord_ok=np.asarray(self.te["coord_ok"],dtype=bool) if self.te is not None else None
        self.group=np.asarray(self.tr["group"]);self.test_group=np.asarray(self.te["group"]) if self.te is not None else None
        if set(self.group[~self.is_dev].tolist()) & set(self.group[self.is_dev].tolist()):raise ValueError("Train/dev target groups overlap")
        self.raw_train_idx=np.flatnonzero(~self.is_dev);self.raw_dev_idx=np.flatnonzero(self.is_dev)
        self.train_idx,self.dev_idx=common_subset_indices(self.tr);self.coordinate_subset="coord_ok_true"

    @staticmethod
    def _read_representation(rows):
        if "molecule_representation" in rows.files:
            return str(np.asarray(rows["molecule_representation"]).item())
        return "ddc" if "latent" in rows.files else "paper"

    @staticmethod
    def _read_molecule_meta(rows):
        if "molecule_feature_metadata" not in rows.files:return {}
        raw=np.asarray(rows["molecule_feature_metadata"]).item()
        return json.loads(str(raw)) if raw else {}

    @staticmethod
    def _molecule_meta_signature(meta, representation):
        if representation=="paper":
            return {k:meta.get(k) for k in ("representation","config","raw_feature_dim","512d_projection")}
        return {k:meta.get(k) for k in ("representation","ddc_model","normalization")}

    @staticmethod
    def _validate_rows(rows,label,requested_rep=None):
        required={"ps","graph_index","group","pdb_path","smiles","coord_ok","molecule_feature_metadata"}
        rep=PocketData._read_representation(rows)
        if rep=="ddc":required.add("latent")
        elif rep=="paper":required.add("mol_features")
        else:raise ValueError(f"Unknown molecule_representation={rep!r}")
        missing=required-set(rows.files)
        if missing:raise ValueError(f"{label} rows are missing arrays: {sorted(missing)}")
        if requested_rep and requested_rep!=rep:raise ValueError(f"{label} representation {rep} does not match requested {requested_rep}")
        n=len(rows["pdb_path"])
        if np.asarray(rows["coord_ok"]).shape!=(n,):raise ValueError(f"{label} coord_ok must be bool [N]")
        ps=np.asarray(rows["ps"],dtype=object)
        if ps.shape!=(n,):raise ValueError(f"{label} ps must be object[N] containing residue-level [L_i,768] arrays")
        for i,item in enumerate(ps):
            feat=np.asarray(item,dtype=np.float32)
            if feat.ndim!=2 or feat.shape[1]!=768 or len(feat)<1 or not np.isfinite(feat).all():
                raise ValueError(f"{label} ProteinBERT residue feature row {i} must be finite [L_i,768], got {feat.shape}")
        if rep=="ddc":
            z=np.asarray(rows["latent"],dtype=np.float32)
            if z.reshape(n,-1).shape!=(n,512) or not np.isfinite(z).all():raise ValueError(f"{label} DDC latent must be finite [N,512]")
        else:
            mf=np.asarray(rows["mol_features"],dtype=np.float32)
            if mf.ndim!=2 or mf.shape[0]!=n or mf.shape[1]<6 or not np.isfinite(mf).all():raise ValueError(f"{label} paper molecule features must be finite [N,n_bits+5]")
        for key in ("ps","graph_index","group","smiles","coord_ok"):
            if len(rows[key])!=n:raise ValueError(f"{label} row alignment error for {key}")

    @property
    def train_row_hash(self):return compute_row_hash(self.tr)
    def pocket_fingerprint(self,indices):return pocket_fingerprint(self.tr,indices)
    @property
    def n_train(self):return len(self.train_idx)+len(self.dev_idx)
    @property
    def n_test(self):
        if self.te is None:raise RuntimeError("Test split not loaded")
        return len(self.te["pdb_path"])
    @property
    def molecule_input_dim(self):
        return 512 if self.molecule_representation=="ddc" else int(self.tr["mol_features"].shape[1])

    @property
    def molecule_feature_metadata(self):
        return self._read_molecule_meta(self.tr)

    def _graph_file(self,row:int,split:str)->Path:
        if split=="test" and self.te is None:raise RuntimeError("Test split not loaded")
        if split not in ("train","test"):raise ValueError(split)
        rows=self.tr if split=="train" else self.te;fi=int(rows["graph_index"][row])
        path=self.graph_root/split/f"{fi:06d}.npz"
        if not path.is_file():raise FileNotFoundError(f"Missing graph cache: {path}")
        return path

    def graph_batch(self,indices:Iterable[int],device="cuda",split="train"):
        indices=np.asarray(list(indices),dtype=np.int64)
        if split=="test" and self.te is None:raise RuntimeError("Test split not loaded")
        if split not in ("train","test"):raise ValueError(split)
        rows=self.tr if split=="train" else self.te;coord_ok=np.asarray(rows["coord_ok"],dtype=bool)
        xs=[];gs=[];coords=[];seq_features=[]
        for i in indices:
            with np.load(self._graph_file(int(i),split),allow_pickle=False) as z:
                x=np.asarray(z["x"],dtype=np.float32);g=np.asarray(z["g"],dtype=np.float32)
                graph_coords=np.asarray(z["coords"],dtype=np.float32) if "coords" in z.files else None
            if x.ndim!=2 or x.shape[1]!=34 or g.shape!=(len(x),len(x)):raise ValueError(f"Bad graph dimensions at row {i}: x={x.shape}, g={g.shape}")
            ps=np.asarray(rows["ps"][int(i)],dtype=np.float32)
            if ps.shape!=(len(x),768):raise ValueError(f"Residue alignment mismatch at row {i}: graph has {len(x)} residues, ProteinBERT has {ps.shape}")
            xs.append(torch.from_numpy(x));gs.append(torch.from_numpy(g));seq_features.append(torch.from_numpy(ps))
            if "coords" in rows.files:c=np.asarray(rows["coords"][i],dtype=np.float32)[:len(x)]
            elif graph_coords is not None:c=graph_coords
            else:c=np.zeros((len(x),3),dtype=np.float32)
            if c.shape!=(len(x),3):raise ValueError(f"Coordinate alignment error at row {i}")
            coords.append(torch.from_numpy(c))
        if not len(indices):raise ValueError("Cannot construct an empty graph batch")
        max_n=max(x.shape[0] for x in xs);b=len(indices)
        X=torch.zeros((b,max_n,34));G=torch.zeros((b,max_n,max_n));C=torch.zeros((b,max_n,3));M=torch.zeros((b,max_n),dtype=torch.bool)
        PSR=torch.zeros((b,max_n,768))
        for j,(x,g,c,ps) in enumerate(zip(xs,gs,coords,seq_features)):
            n=len(x);X[j,:n]=x;G[j,:n,:n]=g;C[j,:n]=c;M[j,:n]=True;PSR[j,:n]=ps
        denom=M.sum(1,keepdim=True).clamp_min(1).to(PSR.dtype)
        PSP=PSR.sum(1)/denom
        if self.molecule_representation=="ddc":
            molecule_input=np.asarray(rows["latent"][indices],dtype=np.float32).reshape(b,512)
        else:
            molecule_input=np.asarray(rows["mol_features"][indices],dtype=np.float32)
        result={"x":X.to(device),"g":G.to(device),"mask":M.to(device),"coords":C.to(device),
            "ps_residue":PSR.to(device),"ps":PSP.to(device),"molecule_input":torch.from_numpy(molecule_input).to(device),
            "row_indices":indices,"coord_ok":coord_ok[indices],"molecule_representation":self.molecule_representation}
        if self.molecule_representation=="ddc":result["latent"]=result["molecule_input"]
        return result

    def sequence_strings(self,indices,split="train"):
        if split=="test" and self.te is None:raise RuntimeError("Test split not loaded")
        rows=self.tr if split=="train" else self.te
        if "seq" not in rows.files:raise ValueError("rows_v2.npz must contain raw sequence array `seq`")
        return [str(rows["seq"][int(i)]) for i in indices]

    def target_groups_representatives(self,split="dev",max_groups=100):
        if split=="dev":rows,indices,groups=self.tr,self.dev_idx,self.group
        elif split=="train":rows,indices,groups=self.tr,self.train_idx,self.group
        elif split=="test":
            if self.te is None:raise RuntimeError("Test split not loaded")
            rows,indices,groups=self.te,np.arange(self.n_test),self.test_group
        else:raise ValueError(split)
        seen=set();chosen=[]
        for idx in indices:
            group=str(groups[idx])
            if group not in seen:seen.add(group);chosen.append(int(idx))
            if len(chosen)>=max_groups:break
        return np.asarray(chosen,dtype=np.int64)
