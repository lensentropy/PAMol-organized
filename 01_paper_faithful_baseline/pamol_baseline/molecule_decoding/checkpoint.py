from __future__ import annotations

from pathlib import Path
import torch

from ..models import PaperMoleculeProjector
from .smiles_decoder import MorganPhyschemSmilesDecoder, SmilesVocabulary

DECODER_FORMAT = "pamol-paper-morgan-physchem-smiles-decoder-v1"


def load_paper_decoder_checkpoint(path: str | Path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != DECODER_FORMAT:
        raise ValueError(f"Unsupported paper decoder checkpoint format: {checkpoint.get('format')!r}")
    cfg = checkpoint["config"]
    projector = PaperMoleculeProjector(input_dim=int(cfg["feature_dim"]), output_dim=512)
    projector.load_state_dict(checkpoint["projector_state_dict"], strict=True)
    decoder = MorganPhyschemSmilesDecoder(
        vocab_size=len(checkpoint["vocabulary"]["token_to_id"]),
        latent_dim=512,
        embedding_dim=int(cfg["embedding_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        num_layers=int(cfg["num_layers"]),
        dropout=float(cfg["dropout"]),
    )
    decoder.load_state_dict(checkpoint["decoder_state_dict"], strict=True)
    vocab = SmilesVocabulary.from_dict(checkpoint["vocabulary"])
    projector.to(device).eval(); decoder.to(device).eval()
    for parameter in projector.parameters(): parameter.requires_grad_(False)
    for parameter in decoder.parameters(): parameter.requires_grad_(False)
    return projector, decoder, vocab, checkpoint


def assert_same_projector_state(baseline_state, decoder_state):
    if set(baseline_state) != set(decoder_state):
        raise ValueError("Baseline molecule projector and decoder checkpoint have different state keys")
    for key in baseline_state:
        if not torch.equal(baseline_state[key].detach().cpu(), decoder_state[key].detach().cpu()):
            raise ValueError(f"Baseline checkpoint projector differs from decoder checkpoint at {key}")
