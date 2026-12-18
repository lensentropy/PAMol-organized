"""Generate with the V3 mixture sampler + the frozen official generator."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")
REPO = W / "official/PAMol"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(W))
from models.Generator import C_Generator  # noqa: E402
from v3_cond_mog import MoGConditioner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(W / "v3/mog40_best.pt"))
    ap.add_argument("--set", choices=["dev", "independent"], required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    ck = torch.load(args.ckpt, map_location="cpu")
    model = MoGConditioner(k=ck["k"]).to(device).eval()
    model.load_state_dict(ck["model"])
    print(f"loaded V3 sampler (best epoch {ck.get('best_epoch')})", flush=True)

    tape = np.load(FEAT / "proteinbert_train_768.npy", mmap_mode="r")
    tape_test = np.load(FEAT / "proteinbert_test_768.npy", mmap_mode="r")

    if args.set == "dev":
        split = json.load(open(W / "dev_split/dev_split.json"))
        idx = json.loads((W / "dev_docking/index.json").read_text())
        rows = [int(r) for r in split["dev_rows"] if str(r) in idx][:20]
        feat_row = np.load(W / "adapter_data/train.npz")["feat_row"]
        X = np.asarray(tape[feat_row[rows]], dtype=np.float32)
        keys = [str(r) for r in rows]
    else:
        man = json.loads((W / "independent/manifest.json").read_text())
        X = np.asarray(tape_test[[e["tape_row"] for e in man]], dtype=np.float32)
        keys = [e["key"] for e in man]

    Xn = (X - ck["xm"]) / ck["xs"]
    g = C_Generator.load(f"{REPO}/storage/cross_dock/mol_cross/2000_generator.pth").to(device).eval()

    lat, ids = [], []
    with torch.no_grad():
        for i in range(len(Xn)):
            x = torch.from_numpy(Xn[i:i + 1]).to(device)
            cond, comp = model.sample(x, args.n)
            z = torch.zeros(args.n, 512, device=device)
            out = g.model(torch.cat([z, cond], 1))
            lat.append(out.cpu().numpy())
            ids.append(np.full(args.n, i, dtype=np.int32))
            if (i + 1) % 10 == 0:
                print(f"{i+1}/{len(Xn)} | components used {len(set(comp.cpu().tolist()))}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "latents.npy", np.concatenate(lat).astype(np.float32))
    np.save(out / "pocket_index.npy", np.concatenate(ids))
    (out / "keys.json").write_text(json.dumps(keys, indent=1))
    print("saved", np.concatenate(lat).shape, "->", out)


if __name__ == "__main__":
    main()
