"""Sample one trained prior and write a pool dir the existing decode/dock scripts understand.

    python sample.py --ckpt runs/res_ot_sz/ckpt_best.pt --n 30 --size-mode ref --out pools/res_ot_sz

Output pool layout (same as every other pool in this project):
    latents.npy       (47*n, 512) float32, ready for the frozen DDC decoder
    pocket_index.npy  (47*n,)  int32, index into keys.json
    keys.json         the 47 test pocket keys, in manifest order
    meta.json         sampler settings + checkpoint identity
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fmcore import FEAT, Backbone, HEADS, SizeEmb, get_test_split, load_cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=30, help="molecules per pocket")
    ap.add_argument("--steps", type=int, default=50, help="ODE steps (flow only)")
    ap.add_argument("--cfg", type=float, default=1.0, help="classifier-free guidance scale (flow only)")
    ap.add_argument("--n-rows", type=int, default=0, help="smoke test on the first N pockets")
    ap.add_argument("--raw", action="store_true", help="use final weights instead of EMA")
    ap.add_argument("--size-mode", choices=["ref", "value", "mean", "ignore"], default="ref",
                    help="ref = the pocket's reference ligand heavy-atom count; "
                         "value = fixed --size-v; mean = training mean; ignore = skip size token")
    ap.add_argument("--size-v", type=float, default=24.0)
    ap.add_argument("--size-jitter", type=float, default=0.0)
    ap.add_argument("--size-bias", type=float, default=0.0,
                    help="added to the target size (the model undershoots by ~2 heavy atoms)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    ck = torch.load(args.ckpt, map_location="cpu")
    head_name, cond = ck["head"], ck["cond"]
    d_h = int(ck["args"].get("d_h", 1024))

    sd = ck["head_state"]
    kw = {}
    if head_name == "flow":
        d_lat = int(sd["inp.weight"].shape[1]) - d_h
    elif head_name == "flowres":
        d_lat = int(sd["inp.weight"].shape[1])
        kw["width"] = int(sd["inp.weight"].shape[0])
        kw["depth"] = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    else:
        last = max(int(k.split(".")[1]) for k in sd if k.startswith("net.") and k.endswith("weight"))
        out_dim = int(sd[f"net.{last}.weight"].shape[0])
        d_lat = out_dim // 2 if head_name == "gauss" else out_dim

    backbone = Backbone(d_h=d_h)
    head = HEADS[head_name](d_h=d_h, d_x=d_lat, **kw)
    size_emb = SizeEmb(d_h) if ck.get("size_state") else None
    if size_emb is not None:
        size_emb.load_state_dict(ck["size_state"])

    mods = {"backbone": backbone, "head": head}
    if size_emb is not None:
        mods["size"] = size_emb
    for pfx, m in mods.items():
        m.load_state_dict(ck[{"head": "head_state", "backbone": "backbone"}.get(pfx, "size_state")])
    if not args.raw and ck.get("ema"):
        shadow = ck["ema"]
        for pfx, m in mods.items():
            msd = m.state_dict()
            for k, v in msd.items():
                key = f"{pfx}.{k}"
                if key in shadow:
                    v.copy_(shadow[key].to(v.device, v.dtype))
            m.load_state_dict(msd)

    backbone.to(dev).eval()
    head.to(dev).eval()
    if size_emb is not None:
        size_emb.to(dev).eval()

    norm = ck["norm"]
    xm = torch.tensor(norm["x_mean"], device=dev)
    xs = torch.tensor(norm["x_std"], device=dev)

    keys, rows = get_test_split()
    if args.n_rows:
        keys, rows = keys[: args.n_rows], rows[: args.n_rows]
    c_np = np.asarray(load_cond(cond, "test"), dtype=np.float32)[rows]
    if cond == "none":
        C = torch.zeros(len(rows), c_np.shape[1], device=dev)
    else:
        C = torch.tensor((c_np - np.array(norm["c_mean"], np.float32)) /
                         np.array(norm["c_std"], np.float32), device=dev)

    with torch.no_grad():
        h = backbone(C)
        if size_emb is not None and args.size_mode != "ignore":
            if args.size_mode == "ref":
                ha = np.load(FEAT / "ha_test.npy").astype(np.float32)[rows]
            elif args.size_mode == "value":
                ha = np.full(len(rows), args.size_v, np.float32)
            else:
                ha = np.full(len(rows), 24.0, np.float32)
            ha = ha + args.size_bias
            if args.size_jitter:
                ha = ha + np.random.default_rng(args.seed).normal(0, args.size_jitter, len(ha))
            h = h + size_emb(torch.tensor(ha, device=dev))
        null_h = backbone(backbone.null_cond.unsqueeze(0))[0] if head_name in ("flow", "flowres") else None
        z = head.sample(h, args.n, steps=args.steps, cfg_scale=args.cfg,
                        null_h=null_h, seed=args.seed)
        x = z.reshape(-1, z.shape[-1]) * xs + xm          # back to projected coordinates
        if ck["args"].get("proj"):
            pj = np.load(ck["args"]["proj"])
            comps = torch.tensor(pj["comps"], device=dev)
            rest = torch.tensor(pj["rest"], device=dev)
            rest_std = torch.tensor(pj["rest_std"], device=dev)
            eps = torch.randn(len(x), rest.shape[0], device=dev,
                              generator=torch.Generator(device=dev).manual_seed(args.seed))
            x = x @ comps + torch.tensor(pj["mean"], device=dev) + (eps * rest_std) @ rest

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "latents.npy", x.cpu().numpy().astype(np.float32))
    np.save(out / "pocket_index.npy",
            np.repeat(np.arange(len(rows), dtype=np.int32), args.n))
    (out / "keys.json").write_text(json.dumps(keys, indent=1))
    (out / "meta.json").write_text(json.dumps({
        "ckpt": str(args.ckpt), "head": head_name, "cond": cond,
        "n_per_pocket": args.n, "steps": args.steps, "cfg": args.cfg,
        "size_mode": args.size_mode, "size_v": args.size_v, "size_jitter": args.size_jitter,
        "ema": not args.raw, "seed": args.seed,
        "pockets": len(rows), "molecules": int(x.shape[0]),
        "latent_mean": float(x.mean()), "latent_std": float(x.std()),
    }, indent=1))
    print(f"wrote {x.shape} -> {out}  (head={head_name} cond={cond} size={args.size_mode} n={args.n})")


if __name__ == "__main__":
    main()

