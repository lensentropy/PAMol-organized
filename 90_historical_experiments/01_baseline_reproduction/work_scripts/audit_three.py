import json
import pathlib

E = pathlib.Path("/root/autodl-tmp/pamol_run_now/experiments")

ab = json.load(open(E / "pamol_pocket_ablation_v1/results.json"))
arms = ab["arms"]
print("== pocket ablation: valid/BUDGET per arm ==")
print("row    e00_matched e00_permuted e40_matched e40_permuted | rms_e40m rms_e40p")


def pick(arm, row):
    for p in arms[arm]:
        if p["row"] == row:
            return p
    return None


rows = [p["row"] for p in arms["e00_matched"]]
tot = {a: 0 for a in arms}
tot_b = {a: 0 for a in arms}
for r in rows:
    vals = []
    rms = []
    for a in ("e00_matched", "e00_permuted", "e40_matched", "e40_permuted"):
        p = pick(a, r)
        vals.append(f"{p['valid']:>2}/{p['attempts']}" if p else "  - ")
        tot[a] += p["valid"] if p else 0
        tot_b[a] += p["attempts"] if p else 0
        if a in ("e40_matched", "e40_permuted"):
            rms.append(f"{p['latent_rms_invalid'] or -1:.3f}" if p else "-")
    print(f"{r:<6} {vals[0]:>11} {vals[1]:>11} {vals[2]:>11} {vals[3]:>11} | {rms[0]:>7} {rms[1]:>7}")
print("TOTAL  " + "  ".join(f"{a}:{tot[a]}/{tot_b[a]}" for a in tot))

print()
print("== latent calibration ==")
cal = json.load(open(E / "pamol_latent_calibration_v1/results.json"))
print("radius:", cal.get("radius"))
mod = 0
for p in cal["pockets"]:
    mod += p.get("modified", 0)
    print(f"row {p['row']:<6} attempts {p['attempts']:>2} valid {p['valid']:>2} "
          f"baseline_valid {p['baseline_valid']:>2} modified {p.get('modified')} "
          f"rms_invalid {p['latent_rms_invalid']:.3f}")
print("total modified latents:", mod)

print()
print("== DDC reconstruction of real ligands ==")
rec = json.load(open(E / "pamol_ddc_reconstruction_v1/results.json"))
for k, v in rec.items():
    print(f"row {k:<6} valid {v['valid']:>2}/{v['attempts']} exact {v['exact']:>2} "
          f"heavy_atoms_ref {v['reference_heavy_atoms']}")
