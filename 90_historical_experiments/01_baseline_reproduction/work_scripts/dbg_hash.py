import hashlib
import json
from pathlib import Path

W = Path("/root/autodl-tmp/work")
met = json.load(open(W / "testgen_qed75/metrics_t0.0.json"))["matched"]["per_pocket"]
refs = json.load(open(W / "docking/reference_docking_125.json"))
print("ref keys sample:", list(refs)[:3])
i = 0
rec = refs[str(i)]
key = rec["key"]
print("key:", key)
d = W / "docking" / f"{i:02d}_{key}" / "v125"
print("dir exists:", d.exists())
canon = met[str(i)]["canon"]
print("canon n:", len(canon), "| sample:", canon[0][:40])
h = hashlib.md5(canon[0].encode()).hexdigest()[:12]
print("hash", h, "exists", (d / f"{h}_out.pdbqt").exists())
print("files:", [p.name for p in list(d.glob("*_out.pdbqt"))[:3]])
