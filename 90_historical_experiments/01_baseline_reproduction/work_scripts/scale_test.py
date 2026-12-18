"""Is the collapse purely a scale problem? Rescale the generated latents and decode."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

W = Path("/root/autodl-tmp/work")
src = W / "dev_val/e0015"
gen = np.load(src / "latents.npy").reshape(len(np.load(src / "latents.npy")), -1)
ids = np.load(src / "pocket_index.npy")
real = np.load(W / "dev_split/dev_quick_real_latents.npy").reshape(-1, 512)
target = float(np.linalg.norm(real, axis=1).mean())
print(f"generated mean norm {np.linalg.norm(gen, axis=1).mean():.2f} -> target {target:.2f}")

for factor, name in ((target / np.linalg.norm(gen, axis=1).mean(), "scaled"),
                     (1.0, "as_is")):
    out = W / "dev_val" / f"e0015_{name}"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "latents.npy", (gen * factor).astype(np.float32))
    np.save(out / "pocket_index.npy", ids)
    r = subprocess.run(["/root/autodl-tmp/envs/pamol-ddc/bin/python", str(W / "dev_validate.py"),
                        "--dir", str(out), "--real-latents",
                        str(W / "dev_split/dev_quick_real_latents.npy"),
                        "--ref-size", str(W / "dev_split/dev_quick_ref_size.json"),
                        "--out", str(out / "metrics.json")], capture_output=True, text=True)
    if (out / "metrics.json").exists():
        m = json.loads((out / "metrics.json").read_text())
        print(f"{name:>7} (x{factor:.2f}): valid {m['validity']:.3f} uniq {m['uniqueness']:.3f} "
              f"div {m['diversity']:.3f} qed {m['qed']:.3f} mmd {m['latent_mmd']:.3f}")
    else:
        print(name, "decode failed:", r.stderr[-200:])
