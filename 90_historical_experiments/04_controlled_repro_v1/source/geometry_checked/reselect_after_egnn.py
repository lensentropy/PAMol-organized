#!/usr/bin/env python3
"""Reapply the original dev-only selection after the EGNN alignment repair."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "egnn-dev", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    previous = json.loads(args.previous.read_text(encoding="utf-8"))
    baseline = previous["scores"]["encoders"]["E4"]["checkpoint"]
    command = [sys.executable, str(Path(__file__).with_name("select_matrix.py")), "--original-generator",
               "--criterion", "chemistry", "--baseline-checkpoint", baseline, "--out", str(args.out),
               "--attempts", str(previous["attempts"]), "--dev-groups", str(previous["validation_groups"]),
               "--seed", str(previous["seed"])]
    for family in ("encoders", "generators"):
        for name, details in previous["scores"][family].items():
            path = args.egnn_dev if name == "E4" else details["path"]
            command.extend((f"--{family.removesuffix('s')}", f"{name}={path}"))
    subprocess.run(command, check=True)
    current = json.loads(args.out.read_text(encoding="utf-8"))
    if previous["validation_rows"] != current["validation_rows"]:
        raise ValueError("The corrected E4 changed the frozen development rows")
    old = {cell["cell"] for cell in previous["matrix"]}
    new = {cell["cell"] for cell in current["matrix"]}
    print(json.dumps({"egnn_dev_before": previous["scores"]["encoders"]["E4"]["unique_qed_yield"],
                      "egnn_dev_after": current["scores"]["encoders"]["E4"]["unique_qed_yield"],
                      "unmeasured_new_cells": sorted(new - old), "cells_replaced": sorted(old - new)}))


if __name__ == "__main__":
    main()
