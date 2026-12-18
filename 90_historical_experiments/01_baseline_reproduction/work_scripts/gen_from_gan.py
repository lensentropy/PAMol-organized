"""Generate for the 47 test pockets with the from-scratch GAN (condition encoder + generator)."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/autodl-tmp/work")
from train_full_gan import ConditionEncoder, Generator  # noqa: E402

W = Path("/root/autodl-tmp/work")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(W / "gan_scratch/full_final.pt"))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--out", default=str(W / "testgen_gan/matched"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    ck = torch.load(args.ckpt, map_location="cpu")
    enc = ConditionEncoder()
    gen = Generator()
    enc.load_state_dict(ck["enc"])
    gen.load_state_dict(ck["G"])
    enc.to(device).eval()
    gen.to(device).eval()
    print(f"loaded {args.ckpt} (epoch {ck.get('epoch')})", flush=True)

    test = np.load(W / "adapter_data/test.npz")
    mu, sd = np.asarray(ck["mu"]), np.asarray(ck["sd"])
    x = (test["pocket"].astype(np.float32) - mu) / sd
    p = torch.from_numpy(x).to(device)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lats, ids = [], []
    with torch.no_grad():
        cond = enc(p)
        for i in range(len(p)):
            z = torch.randn(args.n, 512, device=device)
            lat = gen(z, cond[i:i + 1].repeat(args.n, 1))
            lats.append(lat.cpu().numpy())
            ids.append(np.full(args.n, i, dtype=np.int32))
    np.save(out / "latents.npy", np.concatenate(lats).astype(np.float32))
    np.save(out / "pocket_index.npy", np.concatenate(ids))
    print("saved", np.concatenate(lats).shape, "->", out)


if __name__ == "__main__":
    main()
