"""Generate with the paper-style model (HGNN + MCF + G) on the 47 official test pockets."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/autodl-tmp/work")
from train_paper_gan import HGNN, MCF, Generator, load_batch  # noqa: E402

W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(W / "gan_paper/paper2_e120.pt"))
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--out", default=str(W / "testgen_paper/matched"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    ck = torch.load(args.ckpt, map_location="cpu")
    hgnn, mcf, G = HGNN().to(device), MCF().to(device), Generator().to(device)
    hgnn.load_state_dict(ck["hgnn"])
    mcf.load_state_dict(ck["mcf"])
    G.load_state_dict(ck["G"])
    hgnn.eval(), mcf.eval(), G.eval()
    print(f"loaded {args.ckpt} (epoch {ck.get('epoch')})", flush=True)

    test = np.load(W / "adapter_data/test.npz")
    feat_row = test["feat_row"]
    tape = np.load(FEAT / "proteinbert_test_768.npy", mmap_mode="r")
    gdir = FEAT / "hgnn_graphs/test"

    n = len(feat_row)
    rows = [(i, int(feat_row[i])) for i in range(n) if feat_row[i] >= 0]
    print(f"pockets with features: {len(rows)}/{n}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lats, ids = [], []
    with torch.no_grad():
        for start in range(0, len(rows), 8):
            chunk = rows[start:start + 8]
            X, Gg, M, Ps, _ = load_batch(chunk, feat_row, tape, gdir,
                                         np.zeros((n, 512), dtype=np.float32), device)
            ph = hgnn(X, Gg, M)
            cond = mcf(ph, Ps)
            for j, (i, _) in enumerate(chunk):
                z = torch.randn(args.n, 512, device=device)
                lat = G(z, cond[j:j + 1].repeat(args.n, 1))
                lats.append(lat.cpu().numpy())
                ids.append(np.full(args.n, i, dtype=np.int32))
            print(f"{start + len(chunk)}/{len(rows)}", flush=True)

    np.save(out / "latents.npy", np.concatenate(lats).astype(np.float32))
    np.save(out / "pocket_index.npy", np.concatenate(ids))
    print("saved", np.concatenate(lats).shape, "->", out)


if __name__ == "__main__":
    main()
