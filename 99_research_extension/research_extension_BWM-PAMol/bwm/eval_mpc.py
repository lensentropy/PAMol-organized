"""Paired dev-only evaluation with one preselected decode subset for every arm."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .config import choose_device, load_config, seed_all, write_json
from .model import HOLD
from .mpc import execute, load_for_phase
from .rollout import Phase1, decode_latents, pocket_subset


def run_dev(cfg, phase, wm, path, arms, decode=True, split='dev', max_moves=None,
            student_hold_bias=0.0, bayes=False, student_min_prob=0.0,
            student_refiner_scale=None):
    import pandas as pd
    from .metrics import MMDReference, latent_summary, molecular_summary, molecule_table

    started = time.perf_counter()
    ec = cfg['evaluation']
    steps, attempts, seed = cfg['rollout']['steps'], ec['attempts'], cfg['seed']
    cap = min(attempts, ec['decode_per_pocket']) if decode else 0
    if cap < 0 or attempts < 1:
        raise ValueError('Invalid evaluation budgets')
    groups = phase.data.test_groups if split == 'test' else phase.data.dev_groups
    keys = sorted(groups) if split == 'test' else pocket_subset(groups, ec['pockets'], seed)
    row_split = 'test' if split == 'test' else 'train'
    h0, x0, fp, target, donor = phase.starts(keys, groups, attempts, seed, split=row_split, bayes=bayes)
    n = len(h0)
    pid = np.repeat(np.arange(len(keys)), attempts)
    attempt = np.tile(np.arange(attempts), len(keys))
    decode_ids = np.flatnonzero(attempt < cap)
    random = np.random.default_rng(np.random.SeedSequence([seed, 45])).choice((*phase.active, HOLD), (n, steps))
    path.mkdir(parents=True, exist_ok=True)
    starts = h0.cpu().numpy()
    np.savez(path / 'paired_starts.npz', h0=starts, pocket_id=pid, pocket_keys=np.array(keys), attempt=attempt,
             target_row=target, donor_row=donor, random_options=random, decode_ids=decode_ids)
    real = phase.data.latent_reference(row_split)
    pooled = MMDReference(real[np.concatenate([groups[k] for k in keys])], seed)
    references = [MMDReference(real[groups[k]], seed + p + 1, pooled.bandwidth) for p, k in enumerate(keys)]
    threshold = cfg['world_model']['qed_threshold']
    summary, results = [], {}
    for name, mode, policy in arms:
        at = path / name
        z_parts, traces = [], {}
        for i in range(0, n, ec['batch_size']):
            sl = slice(i, i + ec['batch_size'])
            latent, trace = execute(phase, wm if mode in ('greedy', 'ensemble', 'cvar') else None,
                                    h0[sl], x0[sl], fp[sl], steps, cfg['mpc'], mode, seed + i,
                                    policy=policy, random_actions=random[sl], max_moves=max_moves,
                                    student_hold_bias=student_hold_bias,
                                    student_min_prob=student_min_prob,
                                    student_refiner_scale=student_refiner_scale)
            z_parts.append(latent)
            for k, v in trace.items():
                traces.setdefault(k, []).append(v)
        z = np.concatenate(z_parts)
        trace = {k: np.concatenate(v) for k, v in traces.items()}
        decoded = decode_latents(at, z, decode_ids, cfg, seed)
        decoded['pocket_id'] = pid[decode_ids]
        decoded['attempt'] = attempt[decode_ids]
        mols, fps = molecule_table(decoded, phase.known)
        mols.to_csv(at / 'molecules.csv', index=False)
        np.savez(at / 'trajectory.npz', **trace)
        decoded_mask = attempt < cap
        wm_count = trace['wm_forward'].sum(1)
        ref_count = trace['refiner_forward'].sum(1)
        moved = np.linalg.norm(z - starts, axis=1)
        pd.DataFrame(dict(idx=np.arange(n), pocket_id=pid, attempt=attempt, donor_row=donor,
                          displacement=moved, wm_forward=wm_count, refiner_forward=ref_count,
                          ddc_decodes=decoded_mask.astype(int), held_all=(trace['action'] == HOLD).all(1),
                          differs_random=trace['differs_random'].any(1))).to_csv(at / 'attempts.csv', index=False)
        latent_metrics = latent_summary(z, pooled)
        latent_metrics.update(mean_displacement=float(moved.mean()), n_moved=int((moved > 1e-8).sum()))
        per_pocket = {}
        for p, k in enumerate(keys):
            sl = slice(p * attempts, (p + 1) * attempts)
            per_pocket[k] = dict(latent=latent_summary(z[sl], references[p]),
                                 decoded=molecular_summary(mols[mols['pocket_id'] == p], fps))
        mol_metrics = molecular_summary(mols)
        div = [e['decoded']['diversity'] for e in per_pocket.values() if e['decoded']['diversity'] is not None]
        mol_metrics['diversity'] = float(np.mean(div)) if div else None
        hits = int((mols['valid'].astype(bool) & (mols['qed'] >= threshold)).sum())
        mol_metrics.update(joint_quality_n=hits, joint_quality_per_decode=hits / len(mols) if len(mols) else None)
        budget = dict(n_attempts=n, wm_forward=int(wm_count.sum()), refiner_forward=int(ref_count.sum()),
                      ddc_decodes=len(mols), wm_per_attempt=float(wm_count.mean()),
                      refiner_per_attempt=float(ref_count.mean()), ddc_per_attempt=len(mols) / n,
                      n_actions=int(trace['action'].size), n_non_hold=int(trace['differs_hold'].sum()),
                      n_actions_differ_random=int(trace['differs_random'].sum()),
                      n_sequences_differ_random=int(trace['differs_random'].any(1).sum()))
        result = dict(arm=name, mode=mode, all_attempt_latent=latent_metrics, fixed_decode_subset=mol_metrics,
                      budget=budget, per_pocket=per_pocket, binding='BLOCKED')
        write_json(at / 'metrics.json', result)
        results[name] = result
        summary.append(dict(arm=name, **budget, **mol_metrics, mmd2=latent_metrics['mmd2'],
                            mean_displacement=latent_metrics['mean_displacement'], binding='BLOCKED'))
    write_json(path / 'results.json', dict(split='dev', seed=seed, keys=keys, n_pockets=len(keys),
                                          steps=steps, attempts_per_pocket=attempts, decode_per_pocket=cap,
                                          q_threshold=threshold, hypothesis='r=0', phase1_signature=phase.signature,
                                          arms=results, seconds=time.perf_counter() - started, binding='BLOCKED'))
    table = pd.DataFrame(summary)
    table.to_csv(path / 'summary.csv', index=False)
    print(table[['arm', 'n_attempts', 'n_decoded', 'validity', 'qed', 'joint_quality_per_decode',
                 'wm_per_attempt', 'refiner_per_attempt', 'binding']].to_string(index=False), flush=True)
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/wm.yaml')
    p.add_argument('--wm', default='wm_ensemble.pt', help='WM checkpoint filename under checkpoints/')
    p.add_argument('--split', choices=['dev', 'test'], default='dev')
    p.add_argument('--student', default='', help='Optional StudentPolicy checkpoint for arm G')
    p.add_argument('--student-max-moves', type=int, default=0,
                   help='Limit non-HOLD student actions per attempt (0 = unlimited)')
    p.add_argument('--student-hold-bias', type=float, default=0.0,
                   help='Additive logit bias for HOLD in student mode')
    p.add_argument('--student-min-prob', type=float, default=0.0,
                   help='Move only when the best non-HOLD probability exceeds this value')
    p.add_argument('--student-refiner-scale', type=float, default=None,
                   help='Override the refiner residual scale for the student arm only')
    p.add_argument('--bayes', action='store_true', help='Reweight donors by the Phase 2 posterior')
    p.add_argument('--out', default='', help='Optional results subdirectory')
    p.add_argument('--no-decode', action='store_true', help='Latent diagnostics only; no molecular evidence')
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    seed_all(cfg['seed'], cpu_threads=cfg.get('cpu_threads'))
    device = choose_device(cfg)
    phase = Phase1(cfg, device)
    wm = load_for_phase(Path(cfg['paths']['checkpoints']) / args.wm, phase,
                        cfg['rollout']['steps'], cfg['world_model']['qed_threshold'])
    arms = [(name, mode, None) for name, mode in zip(('A_hold', 'B_random', 'C_greedy', 'D_ensemble', 'E_cvar'),
                                                    ('hold', 'random', 'greedy', 'ensemble', 'cvar'))]
    if args.student:
        from .distill import StudentPolicy
        pack = torch.load(args.student, map_location='cpu', weights_only=True)
        arch = pack['architecture']
        policy = StudentPolicy(arch['x_dim'], arch['fp_dim'], arch['width']).to(device)
        policy.load_state_dict(pack['policy'])
        policy.eval().requires_grad_(False)
        arms.append(('G_distilled', 'student', policy))
    name = args.out or ('wm_mpc_test' if args.split == 'test' else 'wm_mpc')
    if args.no_decode:
        name += '_latent'
    path = Path(cfg['paths']['results']) / name
    run_dev(cfg, phase, wm, path, arms, decode=not args.no_decode, split=args.split,
            max_moves=args.student_max_moves if args.student else None,
            student_hold_bias=args.student_hold_bias if args.student else 0.0,
            bayes=args.bayes,
            student_min_prob=args.student_min_prob if args.student else 0.0,
            student_refiner_scale=args.student_refiner_scale if args.student else None)


if __name__ == '__main__':
    main()
