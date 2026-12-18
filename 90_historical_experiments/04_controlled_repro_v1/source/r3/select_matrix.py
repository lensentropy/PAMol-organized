#!/usr/bin/env python3
"""Lock the baseline plus two encoder and two generator replacements using dev only."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


ENCODERS = dict(zip(("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"),
                    ("gcn", "gat", "sage", "egnn", "esm2", "prott5", "bilstm", "transformer")))
GENERATORS = dict(zip(("G2", "G3", "G4", "G5", "G6"), ("g2", "g3", "g4", "g5v2", "g6")))


def parse_assignments(items, expected):
    results = {}
    for spec in items:
        arm, separator, path = spec.partition("=")
        if not separator or arm not in expected or arm in results:
            raise ValueError(f"Unknown, repeated, or malformed arm: {spec}")
        results[arm] = Path(path)
    if results.keys() != expected.keys():
        raise ValueError(f"Missing candidates: {sorted(expected.keys() - results.keys())}")
    return results


def score_arm(path, attempts, seed, generator, condition, criterion):
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    expected = {"split": "dev", "cond_mode": "correct", "attempts_per_row": attempts,
                "seed": seed, "name": generator, "cond_source": condition}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"{path}: expected {key}={value!r}, found {meta.get(key)!r}")
    results = {}
    with (path / "metrics" / "per_pocket.csv").open(newline="", encoding="utf-8") as file:
        for r in csv.DictReader(file):
            row = int(r["row"])
            if row in results or int(r["n_attempts"]) != attempts:
                raise ValueError(f"{path}: duplicate row or inconsistent attempt budget.")
            if criterion == "docking":
                if r.get("high_affinity_attempt") in (None, ""):
                    raise ValueError(f"{path}: missing high_affinity_attempt for dev row {row}")
                dock_score = float(r["high_affinity_attempt"])
            else:
                dock_score = None
            n_unique = int(r["n_unique"])
            n_valid = int(r["n_valid"])
            if not 0 <= n_unique <= n_valid <= attempts:
                raise ValueError(f"{path}: invalid yield counts for row {row}")
            qed = float(r["qed_all"]) if n_valid else 0.0
            if not 0 <= qed <= 1 or (dock_score is not None and not 0 <= dock_score <= 1):
                raise ValueError(f"{path}: non-finite or out-of-range validation metric for row {row}")
            results[row] = {"key": r["key"], "group": int(r["group"]),
                            "unique_qed_yield": n_unique / attempts * qed,
                            "unique_yield": n_unique / attempts,
                            "validity": n_valid / attempts,
                            "high_affinity_attempt": dock_score}
    fingerprint = sorted((k, row["key"], row["group"]) for k, row in results.items())
    if (len(results) != meta["n_rows"] or len({r[2] for r in fingerprint}) != len(fingerprint)):
        raise ValueError(f"{path}: expected one validated result row per development group.")
    scores = {
        key: statistics.mean(r[key] for r in results.values())
        for key in ("unique_qed_yield", "unique_yield", "validity")
    }
    if criterion == "docking":
        scores["high_affinity_attempt"] = statistics.mean(
            r["high_affinity_attempt"] for r in results.values())
    return scores, fingerprint, meta["checkpoint"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", action="append", required=True, metavar="EX=DEV_RUN")
    parser.add_argument("--generator", action="append", required=True, metavar="GX=DEV_RUN")
    parser.add_argument("--baseline-checkpoint", required=True,
                        help="Frozen baseline checkpoint path written to each encoder arm's meta.json")
    parser.add_argument("--original-generator", action="store_true", help="Use G0 as baseline and include G1 among replacements.")
    parser.add_argument("--attempts", type=int, required=True)
    parser.add_argument("--dev-groups", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--criterion", choices=["docking", "chemistry"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline_network, baseline_label = ('g0', 'G0') if args.original_generator else ('g1', 'G1')
    generator_names = {"G1": "g1deep", **GENERATORS} if args.original_generator else GENERATORS
    encoder_runs = parse_assignments(args.encoder, ENCODERS)
    generator_runs = parse_assignments(args.generator, generator_names)
    row_fingerprint = None
    results = {"encoders": {}, "generators": {}}
    for family, runs in (("encoders", encoder_runs), ("generators", generator_runs)):
        for arm, path in sorted(runs.items()):
            network = generator_names[arm] if family == "generators" else baseline_network
            condition = ENCODERS[arm] if family == "encoders" else "e0"
            scores, fingerprint, checkpoint = score_arm(path, args.attempts, args.seed, network,
                                                       condition, args.criterion)
            if family == "encoders" and checkpoint != args.baseline_checkpoint:
                raise ValueError(f"{path}: encoder arms must use the same fixed baseline checkpoint.")
            if len(fingerprint) != args.dev_groups or (
                    row_fingerprint is not None and fingerprint != row_fingerprint):
                raise ValueError(f"{path}: development row sets differ across candidates.")
            row_fingerprint = fingerprint
            results[family][arm] = {"path": str(path.resolve()), "checkpoint": checkpoint,
                                    **scores}

    ranking_metrics = ["unique_qed_yield", "unique_yield", "validity"]
    if args.criterion == "docking":
        ranking_metrics.insert(0, "high_affinity_attempt")

    def pick(family):
        table = results[family]
        return sorted(table, key=lambda arm: tuple(-table[arm][key] for key in ranking_metrics)
                      + (arm,))[:2]

    encoders = ["E0", *pick("encoders")]
    generators = [baseline_label, *pick("generators")]
    matrix = []
    for encoder in encoders:
        for generator in generators:
            # The independent encoder diagnostics keep the generator weights frozen.
            # Matrix cells with an altered encoder use its exported condition and
            # a newly trained generator, with a matching E0 train recipe.
            matrix.append({"cell": f"{encoder}-{generator}", "encoder": encoder,
                           "generator": generator, "condition_source": ENCODERS.get(encoder, "e0"),
                           "train_name": generator_names.get(generator, baseline_network),
                           "requires_cross_training": encoder != "E0"})
    report = {
        "selection_split": "dev", "seed": args.seed, "attempts": args.attempts,
        "validation_groups": args.dev_groups, "metric_ranking": ranking_metrics,
        "unique_qed_yield_definition": "mean across dev rows of n_unique/n_attempts × QED_all",
        "validation_rows": row_fingerprint, "scores": results, "matrix": matrix,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps({"encoders": encoders, "generators": generators, "matrix": matrix}, indent=2))


if __name__ == "__main__":
    main()
