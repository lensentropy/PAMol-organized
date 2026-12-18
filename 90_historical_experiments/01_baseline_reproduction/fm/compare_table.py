"""One table across every pool we have scored, including the size-matched columns.

    python compare_table.py
"""
import json
from pathlib import Path

FM = Path("/root/autodl-tmp/work/fm")
POOLS = [
    ("v1_gan", "V1 paper GAN (same protocol)"),
    ("flow_hgnn", "flow 512d (underfit)"),
    ("res_ot", "flowres + OT"),
    ("res_ot_szb", "flowres + OT + size"),
]


def fmt(v, n=3, sign=False):
    if v is None:
        return "-"
    return f"{v:+.{n}f}" if sign else f"{v:.{n}f}"


def main():
    rows = []
    for name, label in POOLS:
        p = FM / "pools" / name
        s = json.loads((p / "score_stratified.json").read_text()) if (p / "score_stratified.json").exists() else {}
        m = json.loads((p / "metrics.json").read_text()) if (p / "metrics.json").exists() else {}
        ov = s.get("overall") or {}
        sm = s.get("size_matched") or {}
        rows.append({
            "name": name, "label": label,
            "ha": m.get("ha_median"), "valid": m.get("validity"), "qed": m.get("qed"),
            "vina": ov.get("vina"), "high": ov.get("high_aff"),
            "sm_n": sm.get("n"), "sm_vina": sm.get("vina"), "sm_high": sm.get("high_aff"),
        })

    hdr = ("| 模型 | HA中位 | validity | QED | 总体 Vina | 总体 HighAff | "
           "同尺寸 n | 同尺寸 Vina | 同尺寸 HighAff |")
    sep = "|" + "---|" * 9
    lines = [hdr, sep]
    for r in rows:
        lines.append(f"| {r['label']} | {fmt(r['ha'],0)} | {fmt(r['valid'])} | {fmt(r['qed'])} | "
                     f"{fmt(r['vina'],2,True)} | {fmt(r['high'])} | {r['sm_n'] or '-'} | "
                     f"{fmt(r['sm_vina'],2,True)} | {fmt(r['sm_high'])} |")
    text = "\n".join(lines)
    print(text)
    (FM / "compare_table.md").write_text(text + "\n")
    print(f"\n-> {FM/'compare_table.md'}")


if __name__ == "__main__":
    main()
