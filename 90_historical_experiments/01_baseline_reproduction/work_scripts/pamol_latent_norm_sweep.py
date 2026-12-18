"""Latent-norm intervention sweep.

Question: when a pocket's proposals fail to decode, is it because the generated latent sits at
the wrong *scale* (norm mismatch vs the DDC training manifold), or because it points in the
wrong *direction*?

The earlier P99 cap only fired on 32/352 latents and capped them to radius 2.56 -- still ~3.6x
the typical generated norm -- so a null result there says nothing. This sweep tests the
hypothesis properly:

  * global factors      : rescale every proposal by f
  * per_pocket_median   : rescale each pocket's proposals so their mean standardized RMS equals
                          the median standardized RMS of *real training ligands* (shrink only)
  * per_pocket_median_up: same but also allow expansion

Usage:
  python pamol_latent_norm_sweep.py --code <repo> --root <pamol_run_now> \
      --ablation <experiments/pamol_pocket_ablation_v1> --arm e40_matched \
      --out <experiments/pamol_latent_norm_sweep_v1> [--factors 0.25,0.5,0.75,1.25]
"""
import argparse
from pathlib import Path
import sys

import numpy as np


def standardized(latents, center, scale):
    return (latents - center) / scale


def rms_of(z):
    return np.sqrt(np.mean(z ** 2, axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ablation", type=Path, required=True)
    parser.add_argument("--arm", default="e40_matched")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--factors", default="0.25,0.5,0.75,1.25")
    args = parser.parse_args()

    sys.path.insert(0, str(args.code.resolve()))
    sys.path.insert(0, str((args.code.resolve() / "diagnostics")))
    from core import labels, read_json, write_json
    from run import Experiment
    from pamol_pocket_ablation import summarize
    import torch

    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    experiment = Experiment(args.root, args.out)
    if read_json(args.out / "protocol.json") != read_json(args.ablation / "protocol.json"):
        raise ValueError("checkpoint or decoder differs from the ablation baseline")

    protocol = read_json(args.ablation / "ablation_protocol.json")
    step = int(args.arm.split("e")[1].split("_")[0])
    _, stats = experiment.models[protocol["branch"], step]
    center = stats["xm"].numpy()
    scale = stats["xs"].numpy()
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("invalid latent normalization stats")

    source = args.ablation / args.arm
    saved = read_json(source / "input.json")
    ids = np.load(source / "pocket_indices.npy", allow_pickle=False)
    latents = np.load(source / "latents.npy", allow_pickle=False)
    pockets = protocol["pockets"]
    temperature, seed = saved["temperature"], saved["seed"]

    # median standardized RMS of real training ligands = the target scale
    files = read_json(experiment.v7 / "data.json")["files"]
    train = np.load(experiment.src / "train_indices.npy", allow_pickle=False)
    bank = np.load(files["train_mol"]["path"], mmap_mode="r")
    chunks = []
    for part in np.array_split(train, 16):
        chunks.append(rms_of(standardized(np.asarray(bank[part], dtype=np.float32), center, scale)))
    train_rms = np.concatenate(chunks)
    target = float(np.median(train_rms))
    print(f"training ligand standardized RMS: median {target:.3f} "
          f"p95 {np.quantile(train_rms, 0.95):.3f} p99 {np.quantile(train_rms, 0.99):.3f}", flush=True)

    z = standardized(latents, center, scale)
    per_pocket = {}
    for pocket in pockets:
        mask = ids == pocket
        per_pocket[int(pocket)] = float(rms_of(z[mask]).mean())
    print("per-pocket mean proposal RMS:", {k: round(v, 3) for k, v in per_pocket.items()}, flush=True)

    def decode_arm(name, z_new):
        imm = args.out / name
        experiment.decode(imm, center + z_new * scale, ids, temperature, seed)
        decoded = labels(imm / "decoded.csv", len(ids))
        rows = summarize(decoded, ids, pockets, rms_of(z_new))
        for row in rows:
            row["arm"] = name
        return rows

    results = {"arm_source": args.arm, "training_rms_target": target,
               "proposal_rms_by_pocket": per_pocket, "arms": {}}

    for factor in [float(x) for x in args.factors.split(",") if x.strip()]:
        name = f"global_f{factor:g}"
        rows = decode_arm(name, z * factor)
        results["arms"][name] = rows
        print(name, "total valid", sum(r["valid"] for r in rows), "/", sum(r["attempts"] for r in rows), flush=True)

    shrink = np.ones(len(ids))
    for pocket, rms in per_pocket.items():
        if rms > 0:
            factor = target / rms
            shrink[ids == pocket] = factor
    for name, factors in (("per_pocket_median", np.minimum(shrink, 1.0)),
                          ("per_pocket_median_up", shrink)):
        rows = decode_arm(name, z * factors[:, None])
        results["arms"][name] = rows
        print(name, "total valid", sum(r["valid"] for r in rows), "/", sum(r["attempts"] for r in rows), flush=True)

    # baseline reference row for convenience
    base = {r["row"]: r["valid"] for r in read_json(args.ablation / "results.json")["arms"][args.arm]}
    results["baseline"] = base
    write_json(args.out / "results.json", results)

    print()
    header = f"{'row':>6} " + " ".join(f"{n.split('_')[0][:4]+('f'+n.split('f')[1] if 'f' in n else ''):>8}"
                                        for n in ["baseline"] + list(results["arms"]))
    print("valid counts per pocket (of 32)")
    names = ["baseline"] + list(results["arms"])
    print(f"{'row':>6} " + " ".join(f"{n[:14]:>14}" for n in names))
    for pocket in pockets:
        cells = [str(base.get(pocket, "?"))]
        for name in results["arms"]:
            row = next((r for r in results["arms"][name] if r["row"] == pocket), None)
            cells.append(str(row["valid"]) if row else "?")
        print(f"{pocket:>6} " + " ".join(f"{c:>14}" for c in cells))


if __name__ == "__main__":
    main()
