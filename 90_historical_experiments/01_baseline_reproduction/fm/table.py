"""Collect every ablation cell into one comparison table.

Reads, for each pool: meta.json (head, cond), diag.json (chemistry + conditioning),
score.json (docking, optional). Prints a markdown table sorted by the prior family.

    python table.py --tag pca128
"""
import argparse
import json
from pathlib import Path

FM = Path("/root/autodl-tmp/work/fm")
ORDER = ["flowres", "gauss", "point"]
CONDS = ["hgnn", "tape", "none"]


def load(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pca128")
    args = ap.parse_args()

    rows = []
    for head in ORDER:
        for cond in CONDS:
            pool = FM / "pools" / f"{args.tag}_{head}_{cond}"
            if not pool.exists():
                continue
            meta = load(pool / "meta.json") or {}
            diag = load(pool / "diag.json") or {}
            score = load(pool / "score.json") or {}
            man = load(pool / "manifold.json") or {}
            chem = diag.get("chem") or {}
            lat = diag.get("latent") or {}
            rows.append({
                "head": head, "cond": cond,
                "valid": chem.get("validity"), "uniq": chem.get("unique_ratio"),
                "qed": chem.get("qed"), "div": chem.get("diversity"),
                "ha_med": chem.get("ha_median"),
                "anova": lat.get("pocket_anova"), "norm": lat.get("norm_mean"),
                "nn": man.get("nn_median"), "frac5": man.get("frac_within_5"),
                "vina": score.get("vina_mean"), "highaf": score.get("high_aff"),
            })

    hdr = ("| head | cond | valid | uniq | QED | div | HA_med | pocket_anova | "
           "|x| | NN->train | frac<5 | Vina | HighAff |")
    sep = "|" + "---|" * 13
    print(hdr)
    print(sep)
    for r in rows:
        f = lambda v, n=3: "-" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))
        print(f"| {r['head']} | {r['cond']} | {f(r['valid'])} | {f(r['uniq'])} | {f(r['qed'])} | "
              f"{f(r['div'])} | {f(r['ha_med'],0)} | {f(r['anova'])} | {f(r['norm'],1)} | "
              f"{f(r['nn'],1)} | {f(r['frac5'])} | {f(r['vina'])} | {f(r['highaf'])} |")
    (FM / f"table_{args.tag}.md").write_text(
        "\n".join([hdr, sep] + [
            f"| {r['head']} | {r['cond']} | {r['valid']} | {r['uniq']} | {r['qed']} | {r['div']} | "
            f"{r['ha_med']} | {r['anova']} | {r['norm']} | {r['nn']} | {r['frac5']} | "
            f"{r['vina']} | {r['highaf']} |" for r in rows]) + "\n")
    print(f"\n-> {FM / f'table_{args.tag}.md'}")


if __name__ == "__main__":
    main()

