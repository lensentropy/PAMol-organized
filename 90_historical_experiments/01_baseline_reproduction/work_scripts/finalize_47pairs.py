"""Part 1 final: 47-pair, row-keyed comparison under the paper's qvina2.1 protocol.

Also reports
  * macro (pocket-level) and micro (molecule-level) averages,
  * docking success rates and every failure,
  * whether each global-docking pose landed in the target pocket (distance from the pose centroid to
    the pocket's reference-ligand centroid, taken from our docking box definition).
"""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

W = Path("/root/autodl-tmp/work")


def md5(s):
    return hashlib.md5(s.encode()).hexdigest()


def pose_centroid(path):
    xs, ys, zs = [], [], []
    for line in open(path, errors="replace"):
        if line.startswith(("ATOM", "HETATM")):
            try:
                xs.append(float(line[30:38]))
                ys.append(float(line[38:46]))
                zs.append(float(line[46:54]))
            except ValueError:
                continue
    if not xs:
        return None
    return (sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs))


def main():
    rows = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))
    refbox = json.load(open(W / "docking/reference_docking_125.json"))

    # ---- reference scores: keyed by (pocket dir, md5(smiles))
    ref_score = {}
    refp = json.load(open(W / "docking/qvinaref_pairs.json"))
    refout = json.load(open(W / "docking/qvina_refs_paper.json"))["per_ligand"]
    for p, r in zip(refp, refout):
        if r.get("vina") is not None:
            ref_score[(p["key"], md5(p["smiles"]))] = r["vina"]
    miss_ref = json.load(open(W / "docking/qvina_missing_ref_out.json"))["per_ligand"]
    for p, r in zip(json.load(open(W / "docking/qvina_missing_ref.json")), miss_ref):
        if r.get("vina") is not None:
            ref_score[(p["key"], md5(p["smiles"]))] = r["vina"]

    # ---- generated scores
    gen_score = {}
    genp = json.load(open(W / "docking/qvinagen_pairs.json"))
    genout = json.load(open(W / "docking/qvina_gen_paper.json"))["per_ligand"]
    for p, r in zip(genp, genout):
        if r.get("vina") is not None:
            gen_score.setdefault((p["key"], md5(p["smiles"])), r["vina"])
    miss_gen = json.load(open(W / "docking/qvina_missing_gen_out.json"))["per_ligand"]
    for p, r in zip(json.load(open(W / "docking/qvina_missing_gen.json")), miss_gen):
        if r.get("vina") is not None:
            gen_score.setdefault((p["key"], md5(p["smiles"])), r["vina"])

    met = json.load(open(W / "testgen_qed75/metrics_t0.0.json"))["matched"]["per_pocket"]

    per_row = []
    for i, r in enumerate(rows):
        key = r["pdb_path"].split("/")[0]
        ref = ref_score.get((key, md5(r["smiles"])))
        gens = []
        for smi in met[str(i)]["canon"]:
            v = gen_score.get((key, md5(smi)))
            if v is not None and v not in gens:
                gens.append(v)
            if len(gens) >= 3:
                break
        per_row.append({"row": i, "key": key, "ref": ref, "gen": gens,
                        "n": len(gens),
                        "macro": float(np.mean(gens)) if gens else None,
                        "better": float(np.mean(np.array(gens) < ref)) if (gens and ref is not None) else None})

    ok = [p for p in per_row if p["ref"] is not None and p["gen"]]
    macro_gen = float(np.mean([p["macro"] for p in ok]))
    macro_ref = float(np.mean([p["ref"] for p in ok]))
    all_gen = [v for p in ok for v in p["gen"]]
    micro_gen = float(np.mean(all_gen))
    micro_ref = float(np.mean([p["ref"] for p in ok for _ in p["gen"]]))
    print(f"pairs evaluated: {len(ok)}/47 | generated molecules: {len(all_gen)}")
    print(f"MACRO  generated {macro_gen:7.3f} | reference {macro_ref:7.3f} | dVina {macro_gen - macro_ref:+.3f}")
    print(f"MICRO  generated {micro_gen:7.3f} | reference {micro_ref:7.3f} | dVina {micro_gen - micro_ref:+.3f}")
    print(f"HighAff macro (per-pocket mean) {np.mean([p['better'] for p in ok]):.3f} | "
          f"micro (all molecules) {np.mean([v < p['ref'] for p in ok for v in p['gen']]):.3f}")

    fails = [p for p in per_row if p["ref"] is None or not p["gen"]]
    print(f"failures: {len(fails)}")
    for f in fails:
        print("   ", f["row"], f["key"], "ref" if f["ref"] is None else "gen", f["n"])

    # ---- pose in pocket?
    dists = []
    for d in sorted(Path("/root/autodl-tmp").glob("qv_*")):
        for f in d.rglob("*_out.pdbqt"):
            c = pose_centroid(f)
            if c is None:
                continue
            dists.append(c)
    print(f"\noutput pose files found: {len(dists)}")
    centers = []
    for v in refbox.values():
        c = v.get("box_center")
        if c:
            centers.append((v["key"], c[:3]))
    if dists and centers:
        # nearest pocket center for each pose
        nears = []
        for c in dists[:400]:
            d = min((sum((c[k] - cc[k]) ** 2 for k in range(3)) ** 0.5) for _, cc in centers)
            nears.append(d)
        nears = np.array(nears)
        print(f"pose -> nearest pocket centre: median {np.median(nears):.1f} A | "
              f"<5A {np.mean(nears < 5):.2f} | <10A {np.mean(nears < 10):.2f} | <15A {np.mean(nears < 15):.2f}")

    json.dump({"per_row": per_row,
               "macro": {"gen": macro_gen, "ref": macro_ref, "delta": macro_gen - macro_ref},
               "micro": {"gen": micro_gen, "ref": micro_ref, "delta": micro_gen - micro_ref},
               "high_aff_macro": float(np.mean([p["better"] for p in ok])),
               "failures": fails},
              open(W / "docking/paper_protocol_47.json", "w"), indent=1)


if __name__ == "__main__":
    main()
