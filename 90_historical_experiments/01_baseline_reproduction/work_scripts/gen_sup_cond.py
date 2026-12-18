"""Generate with the released official generator using paper-feature conditions (HGNN+MCF supervised).

The condition encoder is the one just trained on TAPE + hypergraph features; the generator is the
official released one, so the DDC latent space is exactly the paper's.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/autodl-tmp/work")
sys.path.insert(0, "/root/autodl-tmp/work/official/PAMol")
from train_paper_gan import HGNN, MCF, load_batch  # noqa: E402
from models.Generator import C_Generator  # noqa: E402

W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")
CK = "/root/autodl-tmp/work/official/PAMol/storage/cross_dock/mol_cross/2000_generator.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(W / "cond_paper/sup_final.pt"))
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--z-sigma", type=float, default=1.0)
    ap.add_argument("--out", default=str(W / "testgen_sup/matched"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    ck = torch.load(args.ckpt, map_location="cpu")
    hgnn, mcf = HGNN().to(device), MCF().to(device)
    hgnn.load_state_dict(ck["hgnn"])
    mcf.load_state_dict(ck["mcf"])
    hgnn.eval(), mcf.eval()
    print(f"loaded {args.ckpt} (epoch {ck.get('epoch')}, val_mse {ck.get('val_mse')})", flush=True)

    g = C_Generator.load(CK).to(device).eval()
    for p in g.parameters():
        p.requires_grad_(False)

    test = np.load(W / "adapter_data/test.npz")
    feat_row = test["feat_row"]
    tape = np.load(FEAT / "proteinbert_test_768.npy", mmap_mode="r")
    gdir = FEAT / "hgnn_graphs/test"
    rows = [(i, int(feat_row[i])) for i in range(len(feat_row)) if feat_row[i] >= 0]
    print(f"pockets {len(rows)}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lats, ids = [], []
    dummy = np.zeros((len(feat_row), 512), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(rows), 8):
            chunk = rows[s:s + 8]
            X, Gg, M, Ps, _ = load_batch(chunk, feat_row, tape, gdir, dummy, device)
            cond = mcf(hgnn(X, Gg, M), Ps)
            for j, (i, _) in enumerate(chunk):
                z = torch.randn(args.n, 512, device=device) * args.z_sigma
                lat = g.model(torch.cat([z, cond[j:j + 1].repeat(args.n, 1)], 1))
                lats.append(lat.cpu().numpy())
                ids.append(np.full(args.n, i, dtype=np.int32))
            print(f"{s + len(chunk)}/{len(rows)}", flush=True)

    np.save(out / "latents.npy", np.concatenate(lats).astype(np.float32))
    np.save(out / "pocket_index.npy", np.concatenate(ids))
    print("saved", np.concatenate(lats).shape, "->", out)


if __name__ == "__main__":
    main()
