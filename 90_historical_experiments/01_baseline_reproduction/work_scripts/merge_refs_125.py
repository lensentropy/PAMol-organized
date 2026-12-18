"""Merge the Vina 1.2.5 reference scores into a reference_docking-shaped JSON, then report metrics."""
import json
from pathlib import Path

W = Path("/root/autodl-tmp/work")
DOCK = W / "docking"

refs = json.load(open(DOCK / "reference_docking.json"))
new = json.load(open(DOCK / "refs_125.json"))
out = {}
for r in new:
    i = str(r["row"])
    rec = dict(refs[i])
    rec["ref_vina_112"] = rec.get("ref_vina")
    rec["ref_vina"] = r["score"]
    rec["engine"] = "vina 1.2.5"
    out[i] = rec
for i, rec in refs.items():
    if i not in out:
        out[i] = rec
(DOCK / "reference_docking_125.json").write_text(json.dumps(out, indent=1))

old = [refs[i]["ref_vina"] for i in out if refs[i].get("ref_vina") is not None
       and out[i].get("ref_vina") is not None]
newv = [out[i]["ref_vina"] for i in out if refs[i].get("ref_vina") is not None
        and out[i].get("ref_vina") is not None]
import numpy as np
d = np.array(newv) - np.array(old)
print(f"references: {len(d)} | 1.1.2 mean {np.mean(old):.3f} | 1.2.5 mean {np.mean(newv):.3f} "
      f"| mean diff {d.mean():+.3f} | sd {d.std():.3f} | max |diff| {np.abs(d).max():.2f}")
print("wrote reference_docking_125.json")
