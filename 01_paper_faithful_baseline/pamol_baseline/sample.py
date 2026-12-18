from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem, RDLogger
from .data import PocketData, pocket_fingerprint
from .models import PocketConditioner, PaperGenerator
from .molecule_decoding import (load_paper_decoder_checkpoint, assert_same_projector_state,
                                decode_latent_batch)
RDLogger.DisableLog("rdApp.*")


def relative_pocket_stem(pdb_path):
    path = Path(str(pdb_path).replace("\\", "/"))
    if path.is_absolute():
        parts = list(path.parts)
        for anchor in ("test_data", "train_data", "dev_data"):
            if anchor in parts:
                path = Path(*parts[parts.index(anchor) + 1:])
                break
        else:
            path = Path(*parts[-2:])
    return path.with_suffix("")


def load_ddc(ddc_root: Path, version: str):
    sys.path.insert(0, str(ddc_root.resolve()))
    from ddc_pub import ddc_v3 as ddc
    model_path = ddc_root / "ddc_pub" / f"{version}_pretrained"
    return ddc.DDC(model_name=str(model_path))


def decode_crossdock(latents, ddc_model, batch_size=256):
    """Public PAMol decode_crossdock protocol: DDC temp=0, RDKit valid,
    and strict 20 < len(SMILES) < 120. No deduplication is applied.
    """
    valid = []
    for start in range(0, len(latents), batch_size):
        chunk = np.asarray(latents[start:start + batch_size], dtype=np.float32)
        result = ddc_model.predict_batch(chunk, temp=0)
        if result is None:
            continue
        smiles, _ = result
        for smi in smiles:
            if not isinstance(smi, str) or not (20 < len(smi) < 120):
                continue
            if Chem.MolFromSmiles(smi) is not None:
                valid.append(smi)
    return valid


def main():
    ap = argparse.ArgumentParser(description="Sample B0/E0 outputs per test pocket and decode both DDC and paper F_m vectors to SMILES.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--graph-root", type=Path, required=True)
    ap.add_argument("--ddc-root", type=Path, default=None,
                    help="Required only for the public DDC representation.")
    ap.add_argument("--paper-decoder-checkpoint", type=Path, default=None,
                    help="Required for paper Morgan+physchem mode; supplementary decoder trained with train_paper_decoder.py.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ddc-version", choices=["chembl", "moses"], default="chembl")
    ap.add_argument("--batch-attempts", type=int, default=25600)
    ap.add_argument("--target-valid", type=int, default=100)
    ap.add_argument("--decode-batch-size", type=int, default=256)
    ap.add_argument("--max-rounds", type=int, default=0, help="0 means keep sampling until target-valid without a cap (both decoder modes).")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.batch_attempts < 1 or args.target_valid < 1:
        ap.error("batch-attempts and target-valid must be positive")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ck.get("format") != "pamol-paper-method-baseline-v3":
        raise ValueError("Checkpoint is not a paper-method baseline checkpoint")
    rep=ck.get("config",{}).get("molecule_representation")
    if rep not in ("paper","ddc"):raise ValueError(f"Unknown checkpoint molecule representation: {rep}")
    conditioner = PocketConditioner().to(args.device)
    generator = PaperGenerator().to(args.device)
    conditioner.load_state_dict(ck["conditioner"], strict=True)
    generator.load_state_dict(ck["generator"], strict=True)
    conditioner.eval(); generator.eval()
    data = PocketData(args.data_root, args.graph_root, load_test=True, molecule_representation=rep)
    if ck.get("train_row_hash")!=data.train_row_hash:raise ValueError("Checkpoint and data rows_v2 differ")
    decoder = load_ddc(args.ddc_root, args.ddc_version) if rep == "ddc" and args.ddc_root else None
    if rep == "ddc" and decoder is None:raise ValueError("--ddc-root is required for DDC latent decoding")
    paper_decoder = paper_vocab = None
    if rep == "paper":
        if args.paper_decoder_checkpoint is None:
            raise ValueError("--paper-decoder-checkpoint is required for paper Morgan+physchem SMILES decoding")
        _paper_projector, paper_decoder, paper_vocab, paper_ck = load_paper_decoder_checkpoint(args.paper_decoder_checkpoint, args.device)
        assert_same_projector_state(ck["molecule_encoder"], paper_ck["projector_state_dict"])
        if paper_ck.get("config", {}).get("rows_v2_sha256") != data.train_row_hash:
            raise ValueError("Paper decoder and baseline were trained from different rows_v2.npz files")
    out_root = args.out / "proteins"
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = {"checkpoint": str(args.checkpoint.resolve()), "seed": args.seed,
                "batch_attempts": args.batch_attempts, "target_valid": args.target_valid,
                "decode_batch_size": args.decode_batch_size, "ddc_version": args.ddc_version if rep == "ddc" else None,
                "molecule_representation":rep,
                "sampling_rule": ("repeat 25,600 DDC latent draws per pocket until >=100 valid decoded SMILES; retain full final batch; no dedup" if rep == "ddc" else "repeat 25,600 paper F_m draws per pocket until >=100 valid SMILES using the separately trained supplementary GRU decoder; retain full final batch; no dedup"),
                "paper_decoder_checkpoint": str(args.paper_decoder_checkpoint.resolve()) if args.paper_decoder_checkpoint else None,
                "paper_decoder_provenance": "supplementary implementation; not supplied by original PAMol paper or public GitHub" if rep == "paper" else None,
                "targets": []}
    all_start = time.time()
    for row in range(data.n_test):
        pdb_path = str(data.te["pdb_path"][row]).replace("\\", "/")
        key = relative_pocket_stem(pdb_path)
        batch = data.graph_batch([row], device=args.device, split="test")
        with torch.no_grad():
            condition = conditioner(batch)
        valid_smiles = []
        generated_vectors = []
        attempts = 0; rounds = 0; t0 = time.time()
        while len(valid_smiles) < args.target_valid:
            if args.max_rounds and rounds >= args.max_rounds:
                raise RuntimeError(f"Reached max-rounds for {pdb_path}: valid={len(valid_smiles)}")
            rounds += 1
            z_gen = torch.Generator(device=args.device)
            z_gen.manual_seed(args.seed * 1000003 + row * 1009 + rounds)
            z = torch.randn(args.batch_attempts, 512, device=args.device, generator=z_gen)
            c = condition.repeat(args.batch_attempts, 1)
            with torch.no_grad():
                latent = generator(z, c).float().cpu().numpy()
            attempts += args.batch_attempts
            if rep == "ddc":
                decoded = decode_crossdock(latent, decoder, args.decode_batch_size)
                valid_smiles.extend(decoded)
            else:
                decoded = []
                for dstart in range(0, len(latent), args.decode_batch_size):
                    z_batch = torch.as_tensor(latent[dstart:dstart + args.decode_batch_size], dtype=torch.float32, device=args.device)
                    decoded.extend(decode_latent_batch(paper_decoder, z_batch, paper_vocab, max_length=160))
                valid_smiles.extend([s for s in decoded if s is not None])
            valid_count=len(valid_smiles)
            print(f"[{row+1}/{data.n_test}] {pdb_path}: round={rounds}, attempts={attempts}, output_count={valid_count}", flush=True)
        target_suffix = ".latent" if rep == "ddc" else ".smiles.json"
        target_path = out_root / Path(str(key) + target_suffix)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(json.dumps(valid_smiles, ensure_ascii=False), encoding="utf-8")
        record = {"row": row, "pdb_path": pdb_path, "output": str(target_path),
                  "rounds": rounds, "attempts": attempts,
                  "valid_decoded": len(valid_smiles),
                  "seconds": time.time() - t0}
        manifest["targets"].append(record)
    manifest["total_seconds"] = time.time() - all_start
    manifest["mean_seconds_per_target"] = float(np.mean([r["seconds"] for r in manifest["targets"]]))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sampling_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    meta={"split":"test","cond_mode":"correct","encoder":"E0","generator":"B0","molecule_representation":rep,
          "paper_decoder_checkpoint":str(args.paper_decoder_checkpoint.resolve()) if args.paper_decoder_checkpoint else None,
          "checkpoint":str(args.checkpoint.resolve()),"seed":args.seed,"attempts_per_row":None,
          "n_rows":len(manifest["targets"]),"coordinate_subset":"all_test_rows",
          "pocket_fingerprint":pocket_fingerprint(data.te,np.arange(data.n_test)),
          "n_coord_ok":int(data.test_coord_ok.sum()),"n_coord_fallback":int((~data.test_coord_ok).sum()),
          "train_row_hash":data.train_row_hash}
    (args.out / "meta.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "targets"}, indent=2))

if __name__ == "__main__": main()
