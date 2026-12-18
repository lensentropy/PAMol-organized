"""Standalone CPU DDC subprocess: decode a NumPy latent matrix to a SMILES CSV."""
import argparse
import csv
import os
from pathlib import Path
import sys
import time

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--latents', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--repo', required=True, help='Official PAMol checkout containing ddc_pub/')
    p.add_argument('--model', required=True, help='Trusted CPU-converted DDC .zip')
    p.add_argument('--limit', type=int)
    p.add_argument('--indices', help='Optional .npy of source row indices, in decode order')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--temp', type=float, default=0.0,
                   help='DDC decoding temperature; 0 = greedy, >0 samples for diversity')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto',
                   help='DDC device; auto keeps the inherited CUDA_VISIBLE_DEVICES')
    args = p.parse_args(argv)
    start = time.perf_counter()
    latents = np.load(args.latents, mmap_mode='r', allow_pickle=False)
    if latents.ndim == 3 and latents.shape[1] == 1:
        latents = latents[:, 0, :]
    if latents.ndim != 2 or latents.shape[1] != 512:
        p.error('latents must have shape (N,512) or (N,1,512)')
    if args.limit is not None and args.limit < 0:
        p.error('--limit must be nonnegative')
    ids = np.load(args.indices, allow_pickle=False) if args.indices else np.arange(len(latents))
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or (len(ids) and (ids.min() < 0 or ids.max() >= len(latents)))):
        p.error('--indices must be a 1D integer array of latent indices')
    ids = ids[:args.limit]
    if len(ids):
        repo, model_file = Path(args.repo).resolve(), Path(args.model).resolve()
        if not (repo / 'ddc_pub').is_dir():
            p.error(f'DDC module missing from {repo}')
        if model_file.suffix != '.zip' or not model_file.is_file():
            p.error(f'CPU DDC model zip missing: {model_file}')
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
        if args.device == 'cpu':
            os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        elif args.device == 'cuda':
            os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
        np.random.seed(args.seed)
        sys.path.insert(0, str(repo))
        import tensorflow as tf
        from rdkit import Chem, rdBase
        from ddc_pub import ddc_v3
        tf.random.set_seed(args.seed)
        model = ddc_v3.DDC(model_name=str(model_file.with_suffix('')))
        if model.batch_input_length != 256:
            raise ValueError(f'Expected DDC batch_input_length=256, got {model.batch_input_length}')
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['idx', 'smiles', 'valid'])
        failed_batches = 0
        for start_idx in range(0, len(ids), 256):
            ii = ids[start_idx:start_idx + 256]
            x = np.asarray(latents[ii], dtype=np.float32)
            if len(x) < 256:
                x = np.concatenate((x, np.repeat(x[-1:], 256 - len(x), axis=0)))
            try:
                pred = model.predict_batch(x, temp=args.temp)
            except Exception as exc:                  # noqa: BLE001  (TF can raise on odd rows)
                print(f'batch {start_idx}: predict_batch raised {exc!r}', flush=True)
                pred = None
            if pred is None:
                # Off-manifold latents make the decoder return None; record an empty
                # decode for this batch instead of losing the whole run.
                failed_batches += 1
                print(f'batch {start_idx}: decoder returned None -> empty SMILES', flush=True)
                smiles = [''] * len(x)
            else:
                smiles = pred[0]
            if len(smiles) != 256:
                raise RuntimeError(f'DDC returned {len(smiles)} outputs for a padded batch of 256')
            with rdBase.BlockLogs():
                for i, s in zip(ii, smiles):
                    if isinstance(s, bytes):
                        s = s.decode('utf-8')
                    s = s or ''
                    mol = Chem.MolFromSmiles(s) if s else None
                    writer.writerow([int(i), s, int(mol is not None and mol.GetNumAtoms() > 0)])
    tmp.replace(out)
    print(f'Decoded {len(ids)} attempts in {time.perf_counter() - start:.2f}s to {out}', flush=True)


if __name__ == '__main__':
    main()
