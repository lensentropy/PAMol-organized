from __future__ import annotations
from pathlib import Path
import hashlib, json, sys
import numpy as np
import torch
from torch.utils.data import Dataset

BASELINE_ROOT = Path(__file__).resolve().parents[2] / "01_paper_faithful_baseline"
if str(BASELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(BASELINE_ROOT))
from pamol_baseline.data import (common_subset_indices, pocket_fingerprint as shared_pocket_fingerprint,
                                 compute_row_hash as shared_compute_row_hash)


class GeneratorData:
    """Raw DDC latents paired with frozen E0 512-d conditions."""
    def __init__(self, data_root, condition_root):
        self.root=Path(data_root); self.condition_root=Path(condition_root)
        self.tr=np.load(self.root/"rows_v2.npz",allow_pickle=True)
        self.x=np.asarray(self.tr["latent"],dtype=np.float32).reshape(-1,512)
        self.cond=np.asarray(np.load(self.condition_root/"conditions_e0_train.npy"),dtype=np.float32)
        meta_path=self.condition_root/"conditions_e0.json"
        if not meta_path.is_file():raise FileNotFoundError(meta_path)
        meta=json.loads(meta_path.read_text())
        row_hash=shared_compute_row_hash(self.tr)
        if meta.get("train_row_hash")!=row_hash:raise ValueError("E0 conditions were exported from a different train row order/data version")
        self.condition_meta=meta
        if self.cond.shape!=(len(self.x),512): raise ValueError(f"E0 train condition shape mismatch: {self.cond.shape}")
        if "coord_ok" not in self.tr.files:
            raise ValueError("rows_v2.npz must contain coord_ok; G1-G6 use the shared coord_ok=True subset")
        self.is_dev=np.asarray(self.tr["is_dev"],dtype=bool)
        self.coord_ok=np.asarray(self.tr["coord_ok"],dtype=bool)
        self.group=np.asarray(self.tr["group"])
        if set(self.group[~self.is_dev].tolist()) & set(self.group[self.is_dev].tolist()):
            raise ValueError("Train/dev target groups overlap")
        if not (np.isfinite(self.x).all() and np.isfinite(self.cond).all()):
            raise ValueError("Non-finite training latent/condition")
        self.raw_train_idx=np.flatnonzero(~self.is_dev); self.raw_dev_idx=np.flatnonzero(self.is_dev)
        self.train_idx,self.dev_idx=common_subset_indices(self.tr)
        self.coordinate_subset="coord_ok_true"

    def pocket_fingerprint(self,indices):
        return shared_pocket_fingerprint(self.tr,indices)

    def representatives(self, split="dev", max_groups=100):
        if split=="dev": idx, groups=self.dev_idx,self.group
        elif split=="train": idx,groups=self.train_idx,self.group
        else: raise ValueError("Generator replacement sampling is dev-only; final test sampling uses 04/sample_test.py")
        chosen=[]; seen=set()
        for i in idx:
            g=str(groups[i])
            if g not in seen:
                seen.add(g); chosen.append(int(i))
            if len(chosen)>=max_groups: break
        return np.asarray(chosen,dtype=np.int64)


class LatentConditionDataset(Dataset):
    def __init__(self, rows: GeneratorData, indices):
        self.rows=rows; self.indices=np.asarray(indices,dtype=np.int64)
    def __len__(self): return len(self.indices)
    def __getitem__(self,k):
        i=int(self.indices[k])
        return {"x":torch.from_numpy(self.rows.x[i]),"cond":torch.from_numpy(self.rows.cond[i]),"row":i}


def collate_rows(batch):
    return {"x":torch.stack([b["x"] for b in batch]),"cond":torch.stack([b["cond"] for b in batch]),
            "row":torch.as_tensor([b["row"] for b in batch],dtype=torch.long)}
