"""Collect frozen Phase 1 trajectories and aligned independent DDC supervision."""
import argparse
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .config import choose_device, load_config, seed_all, write_json
from .model import HOLD


class Phase1:
    """Use exactly Phase 1's donor rotation, z stream, PCA and EMA parameters."""
    def __init__(self, cfg, device):
        from .data import DonorBank, OfficialData, property_table
        from .model import EMA, PCAState, build_models, load_generator
        from .train_generator import fingerprint, make_rng

        self.make_rng = make_rng

        self.device = device
        p = cfg['paths']
        self.path = Path(p['checkpoints']) / cfg['phase1_checkpoint']
        ck = torch.load(self.path, map_location='cpu', weights_only=True)
        self.signature = fingerprint([self.path])
        train = ck['config']
        if fingerprint([Path(p['generator'])]) != ck['generator_fingerprint']:
            raise ValueError('Frozen generator must match Phase 1')
        if (not cfg.get('allow_nonquality', False)
                and (not train['pairs'].get('min_target_qed', 0) >= .7
                     or train['pairs'].get('max_qed_drop', 1) > .05)):
            raise ValueError('Expected the quality-preserving Phase 1 checkpoint')
        self.d_r = int(train['model'].get('d_r', 0))
        self.active = tuple(sorted(ck['options']['active']))
        if not self.active or not set(self.active) <= set(range(HOLD)):
            raise ValueError('Invalid Phase 1 options')
        self.pca = PCAState(ck['pca'], train['pca']['scale_floor']).to(device)
        self.models = build_models(len(self.pca.components), train['model']).to(device)
        self.models.load_state_dict(ck['model'])
        ema = EMA(self.models, train['train']['ema_decay'])
        ema.load(ck['ema'])
        ema.copy_to_model()
        self.models.eval().requires_grad_(False)
        self.g = load_generator(p['generator'], device)
        self.data = OfficialData(cfg, include_test=True)
        self.data_root = Path(p['data_root'])
        self._bayes = None
        self.r_map, self.r_global = {}, np.zeros(11, np.float32)
        if self.d_r:
            rp = self.data_root / 'phase2' / 'r_mean.npz'
            if not rp.is_file():
                raise FileNotFoundError(f'FiLM refiner needs {rp}')
            rd = np.load(rp, allow_pickle=False)
            self.r_map = {str(k): v.astype(np.float32) for k, v in zip(rd['keys'], rd['r'])}
            self.r_global = rd['global_mean'].astype(np.float32) if 'global_mean' in rd.files else np.zeros(11, np.float32)
        # Never silently regenerate the Phase 1 asset in its directory.
        cache = Path(p['prepared']) / 'props_train.csv'
        if not cache.is_file():
            raise FileNotFoundError(cache)
        import pandas as pd
        cached = pd.read_csv(cache, keep_default_na=False)
        rows = self.data.rows['train']
        from .data import PROP_NAMES
        if (not cached['row'].equals(rows['row']) or not cached['smiles'].equals(rows['smiles'])
                or not set(PROP_NAMES + ['canonical']).issubset(cached.columns)):
            raise ValueError(f'Phase 1 property cache does not match rows: {cache}')
        props = property_table(rows, cache)
        self.known = set(props['canonical'].iloc[self.data.train_pairs]) - {''}
        self.norm = tuple(ck['norm'][k].numpy() for k in ('pocket_mean', 'pocket_std'))
        self.bank = DonorBank(self.data, props, train['retrieval'], norm=self.norm)

    def _load_bayes(self):
        from .posterior import kernel_weights, standardize
        d = np.load(self.data_root / 'phase2' / 'profiles.npz', allow_pickle=False)
        keys = d['keys'].astype(str)
        prof, ev = d['profile'].astype(np.float64), d['evidence'].astype(np.float64)
        test_keys = set(self.data.test_groups)
        test_idx = np.asarray([i for i, k in enumerate(keys) if k in test_keys])
        seen = set()
        train_idx = []
        for i, k in enumerate(keys):
            if k in test_keys or k in seen:
                continue
            seen.add(k)
            train_idx.append(i)
        train_idx = np.asarray(train_idx)
        (tr_ev, te_ev), mu, sd = standardize(ev[train_idx], ev[test_idx])
        self._bayes = dict(kernel=kernel_weights, prof=prof, ev=ev,
                           train_idx=train_idx, train_prof=prof[train_idx], train_ev=tr_ev,
                           test_ev=te_ev, test_keys=test_keys, mu=mu, sd=sd,
                           key_to_row={k: i for i, k in enumerate(keys)},
                           bandwidth=4.589729611645642, alpha=.5)

    @torch.no_grad()
    def starts(self, keys, groups, attempts, seed, split='train', bayes=False, return_r=False):
        if attempts < 1:
            raise ValueError('Need a positive number of starts')
        reps = self.data.representatives(split, groups)
        if bayes and self._bayes is None:
            self._load_bayes()
        all_h, all_fp, all_rows, all_donors, all_r = [], [], [], [], []
        for pid, key in enumerate(keys):
            row = reps[key]
            raw = self.data.pocket[split][row]
            donors = self.bank.retrieve(key, raw, exclude_self=True)
            if not len(donors):
                raise ValueError(f'No eligible donor for {key}')
            ids = donors[np.arange(attempts) % len(donors)]
            if bayes and key in self._bayes['key_to_row']:
                b = self._bayes
                q = b['key_to_row'][key]
                qev = ((b['ev'][q] - b['mu']) / b['sd'])[None, :]
                w = b['kernel'](qev[0], b['train_ev'], b['bandwidth'])
                mix = b['alpha'] * np.full(len(w), 1 / len(w)) + (1 - b['alpha']) * w
                mix = mix / mix.sum()
                rng = np.random.default_rng(np.random.SeedSequence([seed, 21, pid]))
                rid = rng.choice(len(b['train_prof']), size=min(64, len(b['train_prof'])), p=mix)
                r = b['train_prof'][rid].mean(0)
                keys_donor = np.asarray([str(self.data.rows['train']['key'].iloc[d]) for d in donors])
                have = np.asarray([k in b['key_to_row'] for k in keys_donor])
                if have.any():
                    dp = b['prof'][[b['key_to_row'][k] for k in keys_donor[have]]]
                    sim = np.exp(-((dp - r) ** 2).sum(1) / (2 * b['bandwidth'] ** 2))
                    p = np.zeros(len(donors))
                    p[have] = sim
                    p = p / p.sum() if p.sum() > 0 else np.full(len(donors), 1 / len(donors))
                    ids = rng.choice(donors, size=attempts, replace=True, p=p)
            c = torch.as_tensor(np.asarray(self.data.cstar[ids], dtype=np.float32), device=self.device)
            z = torch.randn(c.shape, generator=self.make_rng(self.device, seed, 20, pid), device=self.device)
            all_h.append(self.g(torch.cat((z, c), 1)))
            all_fp.append(torch.as_tensor(self.bank.standardize(raw), device=self.device).expand(attempts, -1))
            all_rows.extend([row] * attempts)
            all_donors.extend(ids.tolist())
            rvec = self.r_map.get(str(key), self.r_global) if self.d_r else self.r_global
            all_r.append(np.tile(rvec, (attempts, 1)))
        h = torch.cat(all_h)
        out = (h, self.pca.project(h), torch.cat(all_fp), np.asarray(all_rows), np.asarray(all_donors))
        if return_r:
            return (*out, torch.as_tensor(np.concatenate(all_r), dtype=torch.float32, device=self.device))
        return out


@torch.no_grad()
def euler_step(refiner, xt, x0, fp, action, step, steps):
    """Skip HOLD rows entirely; no velocity model call if the entire batch holds."""
    out = xt.clone()
    move = action != HOLD
    if bool(move.any()):
        out[move] += refiner(xt[move], x0[move], fp[move], action[move],
                             xt.new_full((int(move.sum()),), step / steps)) / steps
    return out, move.long()


def decode_latents(path, latents, ids, cfg, seed, temp=0.0):
    """Reuse Phase 1 DDC CLI; only its own TF environment sees the decoder.

    temp=0 keeps the historical greedy decode; temp>0 samples, which is how a
    candidate pool gets more unique molecules per pocket.
    """
    import pandas as pd

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / 'latents.npy', latents)
    ids = np.asarray(ids, dtype=np.int64)
    np.save(path / 'decode_index.npy', ids)
    if not len(ids):
        return pd.DataFrame(columns=['idx', 'smiles', 'valid'])
    p = cfg['paths']
    python = p['ddc_python']
    if shutil.which(python) is None:
        raise FileNotFoundError(f'DDC python missing: {python}')
    script = Path(__file__).with_name('decode_ddc.py')
    out = path / 'smiles.csv'
    subprocess.run([python, str(script), '--latents', str(path / 'latents.npy'),
                    '--indices', str(path / 'decode_index.npy'), '--out', str(out),
                    '--repo', p['official_repo'], '--model', p['ddc_model'], '--seed', str(seed),
                    '--temp', str(float(temp)),
                    '--device', cfg.get('ddc_device', 'cuda')], check=True)
    table = pd.read_csv(out, keep_default_na=False)
    if not np.array_equal(table['idx'].to_numpy(), ids):
        raise ValueError('DDC rows do not match requested decode IDs')
    return table


def outcome_array(table, threshold):
    values = table[['valid', 'qed', 'sa', 'ha']].to_numpy(dtype=np.float32)
    hit = np.where(np.isfinite(values[:, 1]), values[:, 1] >= threshold, np.nan)
    return np.column_stack((values, hit)).astype(np.float32)


def pocket_subset(groups, cap, seed):
    keys = sorted(groups)
    if cap < 1 or not keys:
        raise ValueError('Empty pocket subset')
    if cap >= len(keys):
        return keys
    return sorted(np.random.default_rng(seed).choice(keys, size=cap, replace=False).tolist())


def collect(cfg):
    from .metrics import molecule_table

    started = time.perf_counter()
    seed = cfg['seed']
    seed_all(seed, cpu_threads=cfg.get('cpu_threads'))
    device = choose_device(cfg)
    phase = Phase1(cfg, device)
    data = phase.data
    rc = cfg['rollout']
    starts, steps = int(rc['starts']), int(rc['steps'])
    if steps < 2 or rc['random_branches'] < 1 or not 0 < rc['val_fraction'] < 1:
        raise ValueError('Need steps >= 2, one or more random branches and 0 < val_fraction < 1')
    keys = pocket_subset(data.train_groups, rc['pockets'], seed)
    if len(keys) < 2:
        raise ValueError('Need >=2 training pockets for WM train/validation')
    rng = np.random.default_rng(np.random.SeedSequence([seed, 30]))
    nv = min(len(keys) - 1, max(1, round(rc['val_fraction'] * len(keys))))
    val_pockets = rng.choice(len(keys), nv, replace=False)
    h, x, f, target, donor = phase.starts(keys, data.train_groups, starts, seed)
    n = len(h)
    actions = (*phase.active, HOLD)
    b = len(actions) + int(rc['random_branches'])
    seq = np.empty((n, b, steps), dtype=np.int64)
    seq[:, :len(actions)] = np.asarray(actions)[None, :, None]
    seq[:, len(actions):] = rng.choice(actions, (n, b - len(actions), steps))
    seq = seq.reshape(-1, steps)
    n_traj = len(seq)
    start_id = np.repeat(np.arange(n), b)
    pids = start_id // starts
    states, endpoints = [], []
    batch = int(rc['batch_size'])
    if batch < 1:
        raise ValueError('rollout.batch_size must be positive')
    for i in range(0, n_traj, batch):
        ids = start_id[i:i + batch]
        x0, fp, h0 = x[ids], f[ids], h[ids]
        xt, path = x0, [x0]
        branch = torch.as_tensor(seq[i:i + batch], device=device)
        for step in range(steps):
            xt, _ = euler_step(phase.models['refiner'], xt, x0, fp, branch[:, step], step, steps)
            path.append(xt)
        states.append(torch.stack(path, 1).cpu().numpy())
        endpoints.append(phase.pca.update(h0, x0, xt).cpu().numpy())
    states, end_h = np.concatenate(states), np.concatenate(endpoints)
    hold = (seq == HOLD).all(1)
    h0 = h.cpu().numpy()
    # Decode H0 once per start, reuse for HOLD-only paths and identical sampled states.
    candidates = np.flatnonzero(~hold)
    intermediate_step = rng.integers(1, steps, size=n_traj)
    q = np.arange(n_traj)
    ix = states[q, intermediate_step]
    mid_h = phase.pca.update(h[start_id], x[start_id], torch.as_tensor(ix, device=device)).cpu().numpy()
    mid_is_h0 = (seq == HOLD).cumprod(1)[q, intermediate_step - 1].astype(bool)
    mid = q[~mid_is_h0]
    payload = np.concatenate((h0, end_h[candidates], mid_h[mid]))
    end_decode = start_id.copy()
    end_decode[candidates] = n + np.arange(len(candidates))
    mid_decode = start_id.copy()
    mid_decode[mid] = n + len(candidates) + np.arange(len(mid))
    out = Path(cfg['paths']['results']) / 'wm_rollout'
    decoded = decode_latents(out, payload, np.arange(len(payload)), cfg, seed)
    molecules, _ = molecule_table(decoded, phase.known)
    label = outcome_array(molecules, cfg['world_model']['qed_threshold'])
    molecules.to_csv(out / 'molecules.csv', index=False)
    endpoint = label[end_decode]
    immediate = np.full((n_traj, steps, label.shape[-1]), np.nan, np.float32)
    immediate[:, -1] = endpoint
    immediate[q, intermediate_step - 1] = label[mid_decode]
    immediate[(seq == HOLD).cumprod(1).astype(bool)] = np.broadcast_to(label[start_id, None], immediate.shape)[
        (seq == HOLD).cumprod(1).astype(bool)]
    repeat = lambda v: np.repeat(v, steps, axis=0)
    flat = lambda v: v.reshape(-1, v.shape[-1])
    final = repeat(endpoint)
    immediate = flat(immediate)
    np.savez(out / 'dataset.npz', x_t=flat(states[:, :-1]), x_next=flat(states[:, 1:]),
             x0=repeat(x.cpu().numpy()[start_id]), fp=repeat(f.cpu().numpy()[start_id]),
             option=seq.ravel(), t=np.tile(np.arange(steps, dtype=np.float32) / steps, n_traj),
             step=np.tile(np.arange(steps), n_traj), traj_id=repeat(q), start_id=repeat(start_id),
             pocket_id=repeat(pids), val=repeat(np.isin(pids, val_pockets)),
             final_x=repeat(states[:, -1]), final_h=repeat(end_h), h0=h0,
             terminal=final, terminal_mask=np.isfinite(final), immediate=immediate,
             immediate_mask=np.isfinite(immediate), pocket_keys=np.array(keys), target_rows=target,
             donor_rows=donor, feature_mean=phase.norm[0], feature_std=phase.norm[1],
             refiner_signature=np.asarray(phase.signature), qed_threshold=cfg['world_model']['qed_threshold'],
             intermediate_step=intermediate_step, end_decode=end_decode, mid_decode=mid_decode)
    meta = dict(seed=seed, n_pockets=len(keys), train_pockets=[k for i, k in enumerate(keys) if i not in val_pockets],
                val_pockets=[keys[i] for i in sorted(val_pockets)], n_starts=n, n_trajectories=n_traj,
                n_transitions=n_traj * steps, n_decoded=len(molecules), n_hold_decoded=n,
                n_intermediate_sampled=n_traj, n_intermediate_decoded=len(mid),
                n_refined_endpoints_decoded=len(candidates), n_valid=int(molecules['valid'].sum()),
                seconds=time.perf_counter() - started, binding='BLOCKED')
    write_json(out / 'meta.json', meta)
    print(meta)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/wm.yaml')
    args = parser.parse_args(argv)
    collect(load_config(args.config))


if __name__ == '__main__':
    main()
