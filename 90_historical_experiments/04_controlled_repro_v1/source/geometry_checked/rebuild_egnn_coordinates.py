#!/usr/bin/env python3
"""Join PAMol graph nodes to C-alpha atoms in the exact official PDB row."""

import argparse
import gzip
import hashlib
import importlib.util
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
THREE_LETTER = (
    "ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU",
    "MET", "ASN", "PRO", "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR",
)
RESIDUE_ONE_LETTER = dict(zip(THREE_LETTER, AMINO_ACIDS))


def ca_atoms(raw):
    chains = {}
    for line in raw.decode("ascii", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        letter = RESIDUE_ONE_LETTER.get(line[17:20])
        if letter is None:
            continue
        chain = line[21]
        identifier = (chain, line[22:26].strip(), line[26])
        residues = chains.setdefault(chain, {})
        previous = residues.setdefault(identifier, (letter, None, -1.0))
        if line[12:16].strip() != "CA":
            continue
        occupancy = float(line[54:60].strip() or "0")
        position = [float(line[i:i + 8]) for i in (30, 38, 46)]
        if occupancy > previous[2]:
            residues[identifier] = (letter, position, occupancy)
    return [
        (key, letter, xyz) for residues in chains.values()
        for key, (letter, xyz, _) in residues.items() if xyz is not None
    ]


def unique_subsequence(graph_sequence, pdb_sequence):
    left = []
    position = -1
    for letter in graph_sequence:
        position = pdb_sequence.find(letter, position + 1)
        if position == -1:
            return None, "sequence_mismatch"
        left.append(position)
    position = len(pdb_sequence)
    for index in range(len(graph_sequence) - 1, -1, -1):
        position = pdb_sequence.rfind(graph_sequence[index], 0, position)
        if position != left[index]:
            return None, "ambiguous_subsequence"
    return left, "exact_sequence" if len(graph_sequence) == len(pdb_sequence) else "unique_subsequence"


def possible_subsequences(graph_sequence, pdb_sequence):
    if not graph_sequence:
        yield []
        return
    size = len(graph_sequence)
    for index, letter in enumerate(pdb_sequence[:len(pdb_sequence) - size + 1]):
        if letter == graph_sequence[0]:
            for rest in possible_subsequences(graph_sequence[1:], pdb_sequence[index + 1:]):
                yield [index, *(index + 1 + offset for offset in rest)]


def rebuild_graph(raw, graph_code, dssp_command):
    from Bio.PDB import DSSP, PDBParser, Polypeptide

    with tempfile.TemporaryDirectory(prefix="pamol-pdb-") as folder:
        pdb = Path(folder) / "pocket.pdb"
        pdb.write_bytes(raw if raw.startswith(b"HEADER") else b"HEADER    CROSSDOCKED POCKET\n" + raw)
        model = PDBParser(QUIET=True).get_structure("pocket", str(pdb))[0]
        dssp = DSSP(model, str(pdb), dssp=str(dssp_command), acc_array="Sander")
    features = []
    positions = []
    residues = []
    for chain in model:
        for residue in chain:
            key = (chain.id, residue.id)
            if not Polypeptide.is_aa(residue, standard=True) or "CA" not in residue or key not in dssp:
                continue
            resname = residue.get_resname()
            letter = RESIDUE_ONE_LETTER[resname]
            _, _, secondary, rasa, phi, psi, *_ = dssp[key]
            positions.append(residue["CA"].coord)
            residues.append((chain.id, str(residue.id[1]), residue.id[2]))
            features.append([float(secondary == state) for state in graph_code.SS] + [rasa, phi, psi]
                            + [float(letter == aa) for aa in AMINO_ACIDS] + graph_code.PROPS[resname])
    positions = np.asarray(positions, dtype=np.float32)
    features, g, _ = graph_code.graph_from_features(positions, features)
    return features, g, positions, residues


def align_row(row, relpath, graph_id, length, graph_root, pdb_roots, graph_code, dssp_command):
    pdb = next((root / relpath for root in pdb_roots if (root / relpath).is_file()), None)
    if pdb is None:
        return {"row": row, "pdb_path": relpath, "coordinate_source": "missing_pdb"}, None, None
    graph_file = graph_root / f"{graph_id:06d}.npz"
    raw = pdb.read_bytes()
    atoms = ca_atoms(raw)
    with np.load(graph_file) as graph:
        x, g = graph["x"], graph["g"]
    onehot = x[:, 11:31]
    if len(onehot) != length or not np.all(np.count_nonzero(onehot == 1, axis=1) == 1):
        raise ValueError(f"Invalid residue identities in {graph_file}")
    graph_sequence = "".join(AMINO_ACIDS[i] for i in onehot.argmax(axis=1))
    pdb_sequence = "".join(letter for _, letter, _ in atoms)
    mapping, status = unique_subsequence(graph_sequence, pdb_sequence)
    record = {
        "row": row,
        "pdb_path": relpath,
        "graph_id": int(graph_id),
        "pdb_sha256": hashlib.sha256(raw).hexdigest(),
        "graph_sequence": graph_sequence,
        "pdb_sequence": pdb_sequence,
        "coordinate_source": status,
    }
    if status == "ambiguous_subsequence":
        matching = []
        for option in possible_subsequences(graph_sequence, pdb_sequence):
            _, generated, _ = graph_code.graph_from_features([atoms[i][2] for i in option], x)
            if np.allclose(generated, g, atol=2e-6, rtol=1e-6):
                matching.append(option)
        if len(matching) == 1:
            mapping = matching[0]
            record["coordinate_source"] = "propagation_matrix_match"
    if mapping is not None:
        record["residue_ids"] = [atoms[i][0] for i in mapping]
        return record, np.asarray([atoms[i][2] for i in mapping], dtype=np.float32), None

    features, propagation, positions, residues = rebuild_graph(raw, graph_code, dssp_command)
    record.update(coordinate_source="dssp_graph_rebuilt", prior_alignment=status, residue_ids=residues)
    return record, positions, (features, propagation)


def update_fused_targets(tables, repaired, checkpoint, device):
    import torch

    from pmlab.mcf import load_frozen_mcf

    hgnn, mcf = load_frozen_mcf(checkpoint, device=device)
    with torch.no_grad():
        for row, path in repaired:
            with np.load(path) as graph:
                nodes = torch.as_tensor(graph["x"], device=device)
                propagation = torch.as_tensor(graph["g"], device=device)
            structure = hgnn(nodes, propagation)
            sequence = torch.as_tensor(tables["ps"][row], device=device)
            fused = mcf(structure, sequence)[0]
            tables["ph"][row] = structure.cpu().numpy()
            tables["fp"][row] = fused.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--pdb-root", type=Path, action="append", required=True)
    parser.add_argument("--graph-code", type=Path, required=True)
    parser.add_argument("--dssp", type=Path, required=True)
    parser.add_argument("--b0", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("original_pamol_graph", args.graph_code)
    graph_code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(graph_code)
    args.out.mkdir(parents=True, exist_ok=False)
    total = {}
    fit_fp_mean = fit_fp_std = None
    for lane, filename in (("train", "rows_v2.npz"), ("test", "test_rows_v2.npz")):
        with np.load(args.base / filename, allow_pickle=True) as handle:
            tables = dict(handle)
        coordinates = np.zeros(tables["coords"].shape, dtype=np.float32)
        count = Counter()
        repaired = []
        rows = zip(tables["pdb_path"], tables["graph_index"].copy(), tables["lens"].copy())
        graph_overrides = args.out / "graph_overrides" / lane

        def resolve(item):
            row, (pdb_path, graph_id, length) = item
            return align_row(row, str(pdb_path), int(graph_id), int(length), args.graphs / lane,
                             args.pdb_root, graph_code, args.dssp)

        with gzip.open(args.out / f"{lane}_coordinate_alignment.jsonl.gz", "wt", encoding="utf-8") as log:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for record, positions, rebuilt in pool.map(resolve, enumerate(rows)):
                    row = record["row"]
                    status = record["coordinate_source"]
                    count[status] += 1
                    if rebuilt is not None:
                        graph_overrides.mkdir(parents=True, exist_ok=True)
                        new_id = row + 1_000_000
                        record["graph_override_id"] = new_id
                        x, g = rebuilt
                        graph_path = graph_overrides / f"{new_id:06d}.npz"
                        np.savez_compressed(graph_path, x=x, g=g)
                        repaired.append((row, graph_path))
                        tables["graph_index"][row] = new_id
                        tables["lens"][row] = len(x)
                    log.write(json.dumps(record, separators=(",", ":")) + "\n")
                    if positions is not None and np.isfinite(positions).all():
                        coordinates[row, :len(positions)] = positions
                    elif positions is not None:
                        raise ValueError(f"Nonfinite coordinates in {lane} row {row}")
                    if (row + 1) % 10000 == 0:
                        print(json.dumps({"lane": lane, "rows": row + 1, "alignment": count}), flush=True)
        total[lane] = dict(count)
        print(json.dumps({"lane": lane, "alignment": count}), flush=True)
        matched = sum(n for status, n in count.items() if status != "missing_pdb")
        if matched == len(coordinates):
            tables["coords"] = coordinates
            tables["coord_ok"] = np.ones(len(coordinates), dtype=np.bool_)
            if repaired:
                update_fused_targets(tables, repaired, args.b0, args.device)
            if lane == "train":
                fit = tables["fp"][~tables["is_dev"].astype(bool)]
                fit_fp_mean = fit.mean(axis=0).astype(np.float32)
                fit_fp_std = np.maximum(fit.std(axis=0), 1.0e-3).astype(np.float32)
            if fit_fp_mean is not None:
                tables.update(fp_mean=fit_fp_mean, fp_std=fit_fp_std)
            np.savez(args.out / filename, **tables)
    (args.out / "coordinate_alignment.json").write_text(json.dumps(total, indent=2) + "\n", encoding="utf-8")
    if any(not (args.out / name).is_file() for name in ("rows_v2.npz", "test_rows_v2.npz")):
        raise SystemExit("Some coordinates did not resolve unambiguously. See the per-row evidence.")


if __name__ == "__main__":
    main()
