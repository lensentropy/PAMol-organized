from __future__ import annotations

"""Extract PAMol's 34-d DSSP/residue features and build a pocket hypergraph cache.

The 34 dimensions follow the feature construction in the archived public
ProteinDataset.py: 8 DSSP one-hot + (relative ASA, phi, psi) + 20 amino-acid
one-hot + 3 amino-acid chemical-property flags. Unlike the old code, this
script saves the true CA coordinates and an explicit coord_ok flag.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .hypergraph import build_pamol_hypergraph, build_paper_spatial_hypergraph

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
DSSP_ORDER = "HBEGITS-"
CHEMICAL_PROPERTIES = {
    "ALA": (0, 0, 0), "CYS": (0, 0, 1), "ASP": (0, 0, 0),
    "GLU": (0, 0, 0), "PHE": (1, 0, 0), "GLY": (0, 0, 0),
    "HIS": (1, 0, 0), "ILE": (0, 0, 0), "LYS": (0, 0, 0),
    "LEU": (0, 0, 0), "MET": (0, 0, 1), "ASN": (0, 0, 0),
    "PRO": (0, 0, 0), "GLN": (0, 0, 0), "ARG": (0, 0, 0),
    "SER": (0, 1, 0), "THR": (0, 1, 0), "VAL": (0, 0, 0),
    "TRP": (1, 0, 0), "TYR": (1, 1, 0),
}


def residue_feature_vector(resname: str, ss: str, rasa: float, phi: float, psi: float) -> np.ndarray:
    """Return one exact 34-d residue feature vector or raise on unknown AA."""
    from Bio.SeqUtils import seq1

    resname = str(resname).upper()
    aa = seq1(resname)
    if aa not in AA_ORDER or resname not in CHEMICAL_PROPERTIES:
        raise ValueError(f"Unsupported standard amino-acid residue: {resname}")
    ss_vec = np.zeros(8, dtype=np.float32)
    if ss in DSSP_ORDER:
        ss_vec[DSSP_ORDER.index(ss)] = 1.0
    aa_vec = np.zeros(20, dtype=np.float32)
    aa_vec[AA_ORDER.index(aa)] = 1.0
    numeric = np.asarray([rasa, phi, psi], dtype=np.float32)
    if not np.isfinite(numeric).all():
        raise ValueError(f"Non-finite DSSP values for residue {resname}: {numeric.tolist()}")
    chem = np.asarray(CHEMICAL_PROPERTIES[resname], dtype=np.float32)
    feat = np.concatenate([ss_vec, numeric, aa_vec, chem]).astype(np.float32)
    if feat.shape != (34,):
        raise AssertionError(f"Expected 34 features, got {feat.shape}")
    return feat


def extract_pdb_features(pdb_path: str | Path, dssp_executable: str = "mkdssp"):
    """Extract CA coordinates, sequence and 34-d DSSP/residue features."""
    from Bio.PDB import PDBParser, DSSP, Polypeptide
    from Bio.SeqUtils import seq1

    pdb_path = Path(pdb_path)
    if not pdb_path.is_file():
        raise FileNotFoundError(pdb_path)
    structure = PDBParser(QUIET=True).get_structure("pamol_pocket", str(pdb_path))
    if len(structure) == 0:
        raise ValueError(f"No model found in PDB: {pdb_path}")
    model = structure[0]
    dssp = DSSP(model, str(pdb_path), dssp=dssp_executable)

    coords, features, sequence = [], [], []
    for chain in model:
        for residue in chain:
            if not Polypeptide.is_aa(residue, standard=True) or not residue.has_id("CA"):
                continue
            dssp_key = (residue.parent.id, residue.id)
            if dssp_key not in dssp:
                continue
            dssp_row = dssp[dssp_key]
            ss = str(dssp_row[2])
            rasa, phi, psi = float(dssp_row[3]), float(dssp_row[4]), float(dssp_row[5])
            resname = residue.get_resname().upper()
            feat = residue_feature_vector(resname, ss, rasa, phi, psi)
            ca = np.asarray(residue["CA"].get_coord(), dtype=np.float32)
            if ca.shape != (3,) or not np.isfinite(ca).all():
                raise ValueError(f"Invalid CA coordinate in {pdb_path}: {chain.id} {residue.id}")
            coords.append(ca)
            features.append(feat)
            sequence.append(seq1(resname))

    if not features:
        raise ValueError(f"No standard amino-acid CA/DSSP residues found in {pdb_path}")
    xyz = np.asarray(coords, dtype=np.float32)
    x = np.asarray(features, dtype=np.float32)
    if x.shape != (len(xyz), 34):
        raise AssertionError(f"Feature/coordinate alignment error: x={x.shape}, coords={xyz.shape}")
    return xyz, x, "".join(sequence)


def build_cache(pdb_path: Path, out_path: Path, dssp_executable="mkdssp", cutoff=5.0, sequence_k=5,
                hypergraph_mode="paper"):
    coords, x, sequence = extract_pdb_features(pdb_path, dssp_executable=dssp_executable)
    if hypergraph_mode == "paper":
        H, G = build_paper_spatial_hypergraph(coords, cutoff=cutoff)
        structure_matrix = None
    elif hypergraph_mode == "public_code":
        H, G, structure_matrix = build_pamol_hypergraph(coords, x, cutoff=cutoff, sequence_k=sequence_k)
    else:
        raise ValueError(f"Unknown hypergraph_mode={hypergraph_mode!r}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        x=x,
        g=G,
        coords=coords,
        coord_ok=np.asarray(True, dtype=np.bool_),
        H=H,
        hypergraph_mode=np.asarray(hypergraph_mode),
        sequence=np.asarray(sequence),
        **({"structure_matrix": structure_matrix} if structure_matrix is not None else {}),
    )
    return {"pdb": str(pdb_path), "out": str(out_path), "n_residues": int(len(x)),
            "n_hyperedges": int(H.shape[1]), "coord_ok": True}


def main():
    ap = argparse.ArgumentParser(description="Build 34-d residue features and PAMol HGNN cache directly from PDB files.")
    ap.add_argument("--csv", type=Path, required=True, help="Split CSV containing pdb_path and feat_row columns.")
    ap.add_argument("--pdb-root", type=Path, required=True, help="Root under which CSV pdb_path values are resolved.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Writes {feat_row:06d}.npz graph caches here.")
    ap.add_argument("--pdb-column", default="pdb_path")
    ap.add_argument("--index-column", default="feat_row")
    ap.add_argument("--dssp-executable", default="mkdssp", help="DSSP/mkdssp executable visible on PATH or full path.")
    ap.add_argument("--cutoff", type=float, default=5.0)
    ap.add_argument("--sequence-k", type=int, default=5)
    ap.add_argument("--hypergraph-mode", choices=["paper", "public_code"], default="paper",
                    help="paper=spatial CA hyperedges only (paper Sec.2.1); public_code=three edge groups from archived repository.")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--max-pockets", type=int, default=0, help="Debug-only cap; 0 processes every unique pocket.")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, keep_default_na=False)
    if args.pdb_column not in df.columns:
        raise ValueError(f"CSV missing PDB column {args.pdb_column!r}")
    if args.index_column in df.columns:
        indices = pd.to_numeric(df[args.index_column], errors="raise").astype(int).to_numpy()
    else:
        indices = np.arange(len(df), dtype=np.int64)
    if np.any(indices < 0):
        raise ValueError("Graph indices must be non-negative")

    unique = {}
    for row, (raw_path, index) in enumerate(zip(df[args.pdb_column], indices)):
        rel = Path(str(raw_path).replace("\\", "/"))
        if rel.is_absolute():
            pdb_path = rel
        else:
            pdb_path = args.pdb_root / rel
        key = int(index)
        if key in unique and unique[key] != pdb_path:
            raise ValueError(f"Duplicate {args.index_column}={key} maps to multiple PDB paths: {unique[key]} vs {pdb_path}")
        unique[key] = pdb_path

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records, errors = [], []
    items = sorted(unique.items())
    if args.max_pockets > 0:
        items = items[:args.max_pockets]
    for n, (index, pdb_path) in enumerate(items, 1):
        out_path = args.out_dir / f"{index:06d}.npz"
        if args.skip_existing and out_path.is_file():
            records.append({"index": index, "pdb": str(pdb_path), "out": str(out_path), "status": "skipped_existing"})
            continue
        try:
            rec = build_cache(pdb_path, out_path, args.dssp_executable, args.cutoff, args.sequence_k,
                              hypergraph_mode=args.hypergraph_mode)
            rec.update({"index": index, "status": "ok"})
            records.append(rec)
            print(f"[{n}/{len(items)}] {pdb_path}: {rec['n_residues']} residues", flush=True)
        except Exception as exc:
            errors.append({"index": index, "pdb": str(pdb_path), "error": repr(exc)})
            print(f"[{n}/{len(items)}] ERROR {pdb_path}: {exc}", flush=True)

    manifest = {"csv": str(args.csv.resolve()), "pdb_root": str(args.pdb_root.resolve()),
                "out_dir": str(args.out_dir.resolve()), "n_unique_pockets": len(items),
                "n_ok": sum(r["status"] == "ok" for r in records),
                "n_skipped_existing": sum(r["status"] == "skipped_existing" for r in records),
                "n_errors": len(errors), "feature_dim": 34,
                "feature_layout": ["DSSP8", "RASA_PHI_PSI3", "AA_ONEHOT20", "CHEMICAL_PROPERTIES3"],
                "cutoff_angstrom": args.cutoff, "distance_rule": "strictly less than cutoff; excludes self membership" if args.hypergraph_mode == "paper" else "public repository rule",
                "hypergraph_mode": args.hypergraph_mode, "sequence_window": args.sequence_k if args.hypergraph_mode == "public_code" else None,
                "edge_weights": "identity/unit weights (paper does not specify individual values)",
                "dssp_executable": args.dssp_executable, "records": records, "errors": errors}
    (args.out_dir / "preprocess_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    if errors:
        raise RuntimeError(f"PDB preprocessing completed with {len(errors)} errors; see {args.out_dir/'preprocess_manifest.json'}")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("records", "errors")}, indent=2))


if __name__ == "__main__":
    main()
