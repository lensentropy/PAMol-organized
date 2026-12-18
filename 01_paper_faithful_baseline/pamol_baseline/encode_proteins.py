from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def encode_sequence_residuewise(model, tokenizer, sequence: str, device: str) -> np.ndarray:
    """Return one 768-d ProteinBERT embedding per amino-acid residue.

    TAPE's IUPAC tokenizer adds boundary tokens. They are removed so the
    resulting rows align to the amino-acid nodes in the pocket hypergraph.
    """
    encoded = tokenizer.encode(sequence)
    ids = torch.as_tensor([encoded], dtype=torch.long, device=device)
    with torch.no_grad():
        output = model(ids)[0][0]  # [tokens, 768]
    if output.shape[0] < 2:
        raise ValueError(f"TAPE output has no residue tokens for sequence length {len(sequence)}")
    residue = output[1:-1].detach().cpu().numpy().astype(np.float32)
    if residue.shape != (len(sequence), 768):
        raise ValueError(
            f"TAPE token/residue alignment mismatch: seq_len={len(sequence)}, embedding={residue.shape}. "
            "Check the IUPAC tokenizer and the source pocket sequence."
        )
    if not np.isfinite(residue).all():
        raise ValueError("ProteinBERT returned NaN/Inf residue embeddings")
    return residue


def main():
    ap = argparse.ArgumentParser(description="Encode pocket sequences into residue-level TAPE ProteinBERT features.")
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="NPZ file containing object array `features` (one [L,768] array per row).")
    ap.add_argument("--sequence-column", default="pdb_sequence")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    from tape import ProteinBertModel, TAPETokenizer
    df = pd.read_csv(args.csv, keep_default_na=False)
    if args.sequence_column not in df.columns:
        raise KeyError(f"Missing sequence column {args.sequence_column!r}")
    model = ProteinBertModel.from_pretrained("bert-base").to(args.device).eval()
    tokenizer = TAPETokenizer(vocab="iupac")
    sequences = df[args.sequence_column].astype(str).tolist()
    features = []
    for sequence in tqdm(sequences):
        features.append(encode_sequence_residuewise(model, tokenizer, sequence, args.device))
    obj = np.empty((len(features),), dtype=object)
    obj[:] = features
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, features=obj, lengths=np.asarray([len(x) for x in features], dtype=np.int32))
    meta = {"source_csv": str(args.csv.resolve()), "sequence_column": args.sequence_column,
            "rows": len(sequences), "feature_shape": "object[N] with each item [L_i,768]",
            "lengths": [int(len(x)) for x in features],
            "encoder": "TAPE ProteinBertModel.from_pretrained('bert-base')",
            "tokenizer": "TAPETokenizer(vocab='iupac')",
            "pooling": "none; retain residue-level outputs for row-wise MCF",
            "special_tokens": "leading/trailing boundary tokens removed"}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "lengths"}, indent=2))

if __name__ == "__main__":
    main()
