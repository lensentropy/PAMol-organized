from __future__ import annotations

from pathlib import Path
import sys
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "01_paper_faithful_baseline"))
from pamol_baseline.models import PaperHGNN, PaperMCF, PaperGenerator, UnsupervisedDiscriminator, SupervisedDiscriminator
from .encoders import build_encoder

GRAPH_ARMS = {"gcn", "gat", "sage", "egnn"}
SEQ_ARMS = {"esm2", "prott5", "bilstm", "transformer"}
ARM_TO_ID = {"gcn":"E1", "gat":"E2", "sage":"E3", "egnn":"E4",
             "esm2":"E5", "prott5":"E6", "bilstm":"E7", "transformer":"E8"}


class JointPocketConditioner(nn.Module):
    """Replaced encoder + trainable MCF, jointly optimized through GAN loss."""
    def __init__(self, name="e0", freeze_plm=False, use_lora=False):
        super().__init__()
        self.name = name.lower()
        self.hgnn = None
        self.replacement = None
        self.replacement_kind = "none"
        if self.name == "e0":
            self.hgnn = PaperHGNN()
        elif self.name in GRAPH_ARMS:
            self.replacement, self.replacement_kind = build_encoder(self.name, freeze_plm=freeze_plm, use_lora=use_lora)
        elif self.name in SEQ_ARMS:
            self.hgnn = PaperHGNN()
            self.replacement, self.replacement_kind = build_encoder(self.name, freeze_plm=freeze_plm, use_lora=use_lora)
        else:
            raise KeyError(f"Unknown encoder arm: {name}")
        self.mcf = PaperMCF()

    def forward(self, batch, seqs=None, ids=None, mask=None):
        if self.name in GRAPH_ARMS:
            ph = self.replacement(batch["x"], batch["g"], batch["mask"], batch.get("coords"))
            ps = batch["ps_residue"]
        else:
            ph = self.hgnn(batch["x"], batch["g"], batch["mask"])
            if self.name == "e0":
                ps = batch["ps_residue"]
            else:
                ps = self.replacement(seqs=seqs, ids=ids, mask=mask)
        if ph.shape[:2] != batch["mask"].shape or ps.shape[:2] != batch["mask"].shape:
            raise ValueError(f"Residue-level encoder outputs must align to graph mask {batch['mask'].shape}; got structure={ph.shape}, sequence={ps.shape}")
        return self.mcf(ph, ps, batch["mask"])

    def plm_parameters(self):
        if self.name in ("esm2", "prott5") and self.replacement is not None:
            backbone = getattr(self.replacement, "backbone", None)
            if backbone is not None:
                return list(backbone.parameters())
        return []


def pad_sequence_ids(seqs, max_len=1024):
    import numpy as np
    import torch
    from .data import seq_to_ids
    ids = np.zeros((len(seqs), max_len), dtype=np.int64)
    mask = np.zeros((len(seqs), max_len), dtype=bool)
    for i, seq in enumerate(seqs):
        tok, m = seq_to_ids(seq, max_len=max_len)
        ids[i, :len(tok)] = tok
        mask[i, :len(m)] = m
    length = int(mask.sum(1).max())
    return torch.from_numpy(ids[:, :length]), torch.from_numpy(mask[:, :length])
