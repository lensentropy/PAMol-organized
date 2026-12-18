from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from rdkit import Chem

from pamol_baseline.data import compute_row_hash
from pamol_baseline.models import PaperMoleculeProjector
from pamol_baseline.molecule_decoding import (MorganPhyschemSmilesDecoder,
                                               SmilesVocabulary,
                                               canonicalize_smiles,
                                               decode_latent_batch)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



class MoleculeSequenceDataset(Dataset):
    def __init__(self, features, token_ids):
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.token_ids = [torch.as_tensor(x, dtype=torch.long) for x in token_ids]

    def __len__(self):
        return len(self.token_ids)

    def __getitem__(self, idx):
        return self.features[idx], self.token_ids[idx]


def collate_batch(rows, pad_id):
    features, sequences = zip(*rows)
    max_len = max(len(x) for x in sequences)
    tokens = torch.full((len(rows), max_len), int(pad_id), dtype=torch.long)
    for i, seq in enumerate(sequences):
        tokens[i, :len(seq)] = seq
    return torch.stack(features), tokens


def feature_normalization(train_features, n_bits):
    x = np.asarray(train_features, dtype=np.float32)
    mean = np.zeros(x.shape[1], dtype=np.float32)
    scale = np.ones(x.shape[1], dtype=np.float32)
    # Keep Morgan bits binary. Standardize only the five continuous descriptors.
    desc = x[:, n_bits:]
    if desc.shape[1] != 5:
        raise ValueError(f"Expected five physicochemical descriptors after Morgan bits, got {desc.shape[1]}")
    mean[n_bits:] = desc.mean(axis=0)
    scale[n_bits:] = desc.std(axis=0)
    scale[n_bits:] = np.where(scale[n_bits:] < 1e-6, 1.0, scale[n_bits:])
    return mean, scale


def run_epoch(projector, decoder, loader, optimizer, device, pad_id, train):
    projector.train(train)
    decoder.train(train)
    losses = []
    for features, tokens in loader:
        features = features.to(device)
        tokens = tokens.to(device)
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            latent = projector(features)
            logits = decoder(latent, inputs)
            loss_each = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                        targets.reshape(-1), reduction="none",
                                        ignore_index=pad_id)
            mask = targets.ne(pad_id).reshape(-1)
            loss = loss_each[mask].mean()
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(projector.parameters()) + list(decoder.parameters()), 1.0)
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def evaluate_generation(projector, decoder, features, smiles, vocab, device, batch_size, max_length):
    projector.eval(); decoder.eval()
    predictions = []
    for start in range(0, len(features), batch_size):
        x = torch.as_tensor(features[start:start + batch_size], dtype=torch.float32, device=device)
        z = projector(x)
        predictions.extend(decode_latent_batch(decoder, z, vocab, max_length=max_length))
    valid = [x for x in predictions if x is not None]
    exact = [p == t for p, t in zip(predictions, smiles)]
    return {"n": len(smiles), "valid_rate": len(valid) / max(1, len(smiles)),
            "canonical_exact_match": float(np.mean(exact)) if exact else 0.0,
            "n_valid": len(valid)}


def main():
    ap = argparse.ArgumentParser(description="Train the supplementary Morgan+physchem-to-SMILES decoder (not supplied by original PAMol).")
    ap.add_argument("--data-root", type=Path, required=True,
                    help="Directory containing rows_v2.npz built with molecule_representation=paper")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--embedding-dim", type=int, default=256)
    ap.add_argument("--hidden-dim", type=int, default=512)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--max-length", type=int, default=160)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        ap.error("epochs and batch-size must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        ap.error("CUDA requested but CUDA is unavailable")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {args.out}")
    set_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    rows_path = args.data_root / "rows_v2.npz"
    if not rows_path.is_file():
        raise FileNotFoundError(rows_path)
    rows = np.load(rows_path, allow_pickle=True)
    rep = str(np.asarray(rows["molecule_representation"]).item()) if "molecule_representation" in rows.files else "paper"
    if rep != "paper":
        raise ValueError(f"Paper decoder requires molecule_representation='paper', got {rep!r}")
    required = {"mol_features", "smiles", "is_dev", "molecule_feature_metadata"}
    missing = required - set(rows.files)
    if missing:
        raise ValueError(f"rows_v2.npz missing required arrays: {sorted(missing)}")
    raw_features = np.asarray(rows["mol_features"], dtype=np.float32)
    raw_smiles = np.asarray(rows["smiles"]).astype(str)
    is_dev = np.asarray(rows["is_dev"], dtype=bool)
    if raw_features.ndim != 2 or len(raw_features) != len(raw_smiles) or is_dev.shape != (len(raw_smiles),):
        raise ValueError("mol_features, smiles and is_dev must be row-aligned")
    meta_raw = str(np.asarray(rows["molecule_feature_metadata"]).item())
    molecule_meta = json.loads(meta_raw) if meta_raw else {}
    cfg = molecule_meta.get("config", {})
    n_bits = int(cfg.get("n_bits", raw_features.shape[1] - 5))
    if raw_features.shape[1] != n_bits + 5:
        raise ValueError("Feature dimension does not match Morgan bits + five descriptors")

    # Use the already-defined pocket train/dev split. Test rows are never read.
    # Exact canonical-SMILES overlap is removed from decoder train so its dev
    # reconstruction score is not inflated by duplicate ligands.
    train_rows = np.flatnonzero(~is_dev)
    dev_rows = np.flatnonzero(is_dev)

    def collect_unique(indices):
        found = {}
        bad = []
        for idx in indices:
            try:
                canonical = canonicalize_smiles(raw_smiles[idx])
            except Exception as exc:
                bad.append({"row": int(idx), "error": str(exc)})
                continue
            if canonical not in found:
                found[canonical] = raw_features[idx]
            elif not np.allclose(found[canonical], raw_features[idx], atol=1e-5, rtol=1e-5):
                raise ValueError(f"Duplicate canonical SMILES have inconsistent Morgan+descriptor features: {canonical}")
        return found, bad

    train_unique, invalid_train = collect_unique(train_rows)
    dev_unique, invalid_dev = collect_unique(dev_rows)
    overlap = set(train_unique).intersection(dev_unique)
    for smi in overlap:
        train_unique.pop(smi, None)
    split_method = "existing_pocket_train_dev_split; exact canonical SMILES overlap removed from decoder train"
    if not train_unique or not dev_unique:
        raise ValueError("Decoder needs non-overlapping unique molecules in both existing train and dev splits. Adjust the group split; do not borrow test molecules or silently create a leaky validation split.")

    train_smiles = list(train_unique.keys())
    val_smiles = list(dev_unique.keys())
    train_features_all = np.stack([train_unique[s] for s in train_smiles]).astype(np.float32)
    val_features_all = np.stack([dev_unique[s] for s in val_smiles]).astype(np.float32)
    if len(train_smiles) < 2 or len(val_smiles) < 1:
        raise ValueError("Decoder requires at least two unique train molecules and one unique validation molecule")

    vocab = SmilesVocabulary.build(train_smiles)
    train_keep, val_keep = [], []
    dropped_train = dropped_val = 0
    for i, smi in enumerate(train_smiles):
        try:
            vocab.encode(smi, max_length=args.max_length)
            train_keep.append(i)
        except ValueError:
            dropped_train += 1
    for i, smi in enumerate(val_smiles):
        try:
            vocab.encode(smi, max_length=args.max_length)
            val_keep.append(i)
        except ValueError:
            dropped_val += 1
    if not train_keep or not val_keep:
        raise ValueError("After max-length filtering, train and validation must both contain molecules")
    train_x = train_features_all[train_keep]; val_x = val_features_all[val_keep]
    train_smi = [train_smiles[i] for i in train_keep]
    val_smi = [val_smiles[i] for i in val_keep]
    mean, scale = feature_normalization(train_x, n_bits)

    projector = PaperMoleculeProjector(input_dim=raw_features.shape[1], output_dim=512)
    projector.set_feature_normalization(mean, scale)
    decoder = MorganPhyschemSmilesDecoder(vocab_size=len(vocab.token_to_id),
        embedding_dim=args.embedding_dim, hidden_dim=args.hidden_dim,
        num_layers=args.num_layers, dropout=args.dropout)
    device = torch.device(args.device)
    projector.to(device); decoder.to(device)

    train_ds = MoleculeSequenceDataset(train_x, [vocab.encode(s, args.max_length) for s in train_smi])
    val_ds = MoleculeSequenceDataset(val_x, [vocab.encode(s, args.max_length) for s in val_smi])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=lambda x: collate_batch(x, vocab.pad_id))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=lambda x: collate_batch(x, vocab.pad_id))
    optimizer = torch.optim.AdamW(list(projector.parameters()) + list(decoder.parameters()),
                                  lr=args.lr, weight_decay=args.weight_decay)
    row_hash = compute_row_hash(rows)
    feature_hash = hashlib.sha256(np.ascontiguousarray(np.concatenate([train_x, val_x], axis=0)).tobytes()).hexdigest()
    config = {**vars(args), "data_root": str(args.data_root.resolve()),
              "rows_v2_sha256": row_hash, "unique_train_molecules": len(train_smiles),
              "decoder_train_molecules": len(train_ds), "decoder_val_molecules": len(val_ds),
              "split_method": split_method, "n_bits": n_bits,
              "feature_dim": int(features.shape[1]), "latent_dim": 512,
              "feature_config": cfg, "feature_metadata": molecule_meta,
              "feature_normalization": "Morgan bits unchanged; five descriptors standardized using decoder-train molecules only",
              "decoder_architecture": "latent-conditioned 2-layer GRU; 512-d F_m is concatenated to token embeddings at every step and initializes hidden state",
              "training_objective": "teacher-forced autoregressive token cross-entropy",
              "provenance": "supplementary implementation; decoder architecture/training recipe/weights are not provided by original PAMol paper or public GitHub code",
              "test_split_used": False, "pocket_dev_rows_used_for_decoder_validation_only": True,
              "invalid_train_rows_skipped": len(invalid_train),
              "invalid_dev_rows_skipped": len(invalid_dev),
              "canonical_smiles_overlap_removed_from_train": len(overlap),
              "overlength_train_skipped": dropped_train, "overlength_val_skipped": dropped_val,
              "unique_feature_sha256": feature_hash}
    (args.out / "decoder_config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    best_loss = float("inf"); best_epoch = -1; stale = 0; history = []
    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(projector, decoder, train_loader, optimizer, device, vocab.pad_id, True)
        val_loss = run_epoch(projector, decoder, val_loader, optimizer, device, vocab.pad_id, False)
        generation_metrics = evaluate_generation(projector, decoder, val_x, val_smi, vocab,
                                                 device, args.batch_size, args.max_length)
        record = {"epoch": epoch, "train_token_ce": train_loss, "val_token_ce": val_loss,
                  **generation_metrics, "elapsed_seconds": time.time() - start_time}
        history.append(record)
        print(json.dumps(record), flush=True)
        if val_loss < best_loss:
            best_loss = val_loss; best_epoch = epoch; stale = 0
            torch.save({"format": "pamol-paper-morgan-physchem-smiles-decoder-v1",
                        "source": "supplementary decoder implementation; not present in original paper/public repository",
                        "projector_state_dict": projector.state_dict(),
                        "decoder_state_dict": decoder.state_dict(),
                        "vocabulary": vocab.to_dict(), "config": config,
                        "decoder_train_smiles": train_smi,
                        "decoder_val_smiles": val_smi,
                        "best_epoch": best_epoch, "best_val_token_ce": best_loss,
                        "validation_generation_metrics": generation_metrics}, args.out / "best_decoder.pt")
        else:
            stale += 1
        (args.out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if stale >= args.patience:
            break
    torch.save({"format": "pamol-paper-morgan-physchem-smiles-decoder-v1",
                "source": "supplementary decoder implementation; not present in original paper/public repository",
                "projector_state_dict": projector.state_dict(),
                "decoder_state_dict": decoder.state_dict(),
                "vocabulary": vocab.to_dict(), "config": config,
                "decoder_train_smiles": train_smi,
                "decoder_val_smiles": val_smi,
                "best_epoch": best_epoch, "best_val_token_ce": best_loss}, args.out / "last_decoder.pt")
    print(json.dumps({"best_epoch": best_epoch, "best_val_token_ce": best_loss,
                      "best_checkpoint": str(args.out / "best_decoder.pt"),
                      "elapsed_seconds": time.time() - start_time}, indent=2), flush=True)


if __name__ == "__main__":
    main()
