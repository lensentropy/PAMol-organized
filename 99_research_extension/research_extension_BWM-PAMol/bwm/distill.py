"""Distill a HOLD-capable policy with paired decoded terminal advantage weights."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import choose_device, load_config, seed_all, write_json
from .model import HOLD, OptionPolicy
from .mpc import execute, load_for_phase
from .rollout import Phase1, decode_latents, outcome_array, pocket_subset


class StudentPolicy(nn.Module):
    def __init__(self, x_dim=128, fp_dim=768, width=256, prior=None):
        super().__init__()
        self.architecture = dict(x_dim=x_dim, fp_dim=fp_dim, width=width)
        self.prior = copy.deepcopy(prior) if prior is not None else (OptionPolicy(x_dim, width) if fp_dim == 768
                                                                    else nn.Linear(x_dim + fp_dim, HOLD))
        self.prior.requires_grad_(False)
        self.residual = nn.Sequential(nn.Linear(2 * x_dim + fp_dim + 1, width), nn.LayerNorm(width), nn.SiLU(),
                                      nn.Linear(width, HOLD + 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        with torch.no_grad():
            self.residual[-1].bias[HOLD] = -.5

    def forward(self, xt, x0, fp, t):
        if isinstance(self.prior, nn.Linear):
            orig = self.prior(torch.cat((x0, fp), -1))
        else:
            orig = self.prior(x0, fp)
        val = self.residual(torch.cat((xt - x0, x0, fp, t.reshape(-1, 1)), -1))
        return val + F.pad(orig - orig.mean(dim=-1, keepdim=True), (0, 1))


def advantage_weights(teacher, hold, sensitivity=2., minimum=.25, maximum=3.):
    """Use validity × QED (invalid=0); missing valid QED yields neutral weight."""
    if not 0 < minimum <= 1 <= maximum or sensitivity < 0:
        raise ValueError('Invalid distillation weight bounds')
    def reward(outcomes):
        return np.where(outcomes[:, 0] == 0., 0., outcomes[:, 1])
    advantage = reward(teacher) - reward(hold)
    weights = np.clip(1 + sensitivity * np.where(np.isfinite(advantage), advantage, 0), minimum, maximum)
    return advantage, weights.astype(np.float32)


def fit_policy(model, data, cfg, device, seed, weighted=True, allowed=tuple(range(HOLD + 1))):
    model = model.to(device).train()
    model.prior.eval()
    tensor = {k: torch.as_tensor(data[k], device=device, dtype=torch.long if k == 'action' else torch.float32)
              for k in ('x_t', 'x0', 'fp', 't', 'action', 'weight')}
    if not np.isin(data['action'], allowed).all() or not len(tensor['action']):
        raise ValueError('Teacher contains empty or inactive actions')
    active = torch.as_tensor(np.isin(np.arange(HOLD + 1), allowed), device=device)
    optimizer = torch.optim.AdamW(model.residual.parameters(), lr=cfg['lr'])
    rng = np.random.default_rng(seed)
    losses = []
    n = len(tensor['action'])
    if min(cfg['epochs'], cfg['batch_size']) < 1:
        raise ValueError('Distillation needs positive epochs and batch size')
    for _ in range(cfg['epochs']):
        order = rng.permutation(n)
        total, good = 0., 0
        for i in range(0, n, cfg['batch_size']):
            idx = torch.as_tensor(order[i:i + cfg['batch_size']], device=device)
            pred = model(*(tensor[k][idx] for k in ('x_t', 'x0', 'fp', 't'))).masked_fill(~active, -torch.inf)
            ce = F.cross_entropy(pred, tensor['action'][idx], reduction='none')
            w = tensor['weight'][idx] if weighted else torch.ones_like(ce)
            loss = (ce * w).sum() / w.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite distillation objective')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.residual.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
            good += int((pred.argmax(1) == tensor['action'][idx]).sum())
        losses.append(dict(loss=total / n, teacher_accuracy=good / n))
    return model.eval(), losses


def teacher_data(cfg, phase, wm, path):
    from .metrics import molecule_table

    dc, seed, steps = cfg['distill'], cfg['seed'], cfg['rollout']['steps']
    groups = phase.data.train_groups
    keys = pocket_subset(groups, dc['pockets'], seed + 80)
    if set(keys) & phase.data.dev_groups.keys():
        raise ValueError('Distillation pockets must exclude dev')
    h0, x0, fp, target, donor = phase.starts(keys, groups, dc['starts'], seed + 81)
    finals, actions, states = [], [], []
    n = len(h0)
    wm_forwards = refiner_forwards = 0
    for i in range(0, n, dc['batch_size']):
        sl = slice(i, i + dc['batch_size'])
        end, trace = execute(phase, wm, h0[sl], x0[sl], fp[sl], steps, cfg['mpc'], dc['teacher_mode'], seed + 82 + i)
        finals.append(end)
        actions.append(trace['action'])
        states.append(trace['x_t'])
        wm_forwards += int(trace['wm_forward'].sum())
        refiner_forwards += int(trace['refiner_forward'].sum())
    actions, states = np.concatenate(actions), np.concatenate(states)
    moved = (actions != HOLD).any(1)
    finals = np.concatenate(finals)
    teacher_idx = np.arange(n)
    teacher_idx[moved] = n + np.arange(int(moved.sum()))
    payload = np.concatenate((h0.cpu().numpy(), finals[moved]))
    decoded = decode_latents(path, payload, np.arange(len(payload)), cfg, seed)
    molecules, _ = molecule_table(decoded, phase.known)
    molecules.to_csv(path / 'molecules.csv', index=False)
    outcomes = outcome_array(molecules, cfg['world_model']['qed_threshold'])
    adv, weights = advantage_weights(outcomes[teacher_idx], outcomes[:n], dc['sensitivity'],
                                     dc['min_weight'], dc['max_weight'])
    data = dict(x_t=states.reshape(n * steps, -1), x0=np.repeat(x0.cpu().numpy(), steps, 0),
                fp=np.repeat(fp.cpu().numpy(), steps, 0), t=np.tile(np.arange(steps, dtype=np.float32) / steps, n),
                action=actions.flatten(), weight=np.repeat(weights, steps), advantage=adv,
                teacher_decode_id=teacher_idx, target_row=target, donor_row=donor, pocket_keys=np.array(keys),
                pocket_id=np.repeat(np.arange(len(keys)), dc['starts'] * steps))
    np.savez(path / 'teacher.npz', **data)
    finite = adv[np.isfinite(adv)]
    write_json(path / 'teacher_metrics.json', dict(n_pockets=len(keys), n_attempts=n, n_decisions=n * steps,
                                                   n_ddc_decodes=len(outcomes), n_moved=int(moved.sum()),
                                                   n_advantage=len(finite),
                                                   decoded_advantage=float(finite.mean()) if len(finite) else None,
                                                   n_positive_advantage=int((finite > 0).sum()),
                                                   n_negative_advantage=int((finite < 0).sum()),
                                                   wm_forwards=wm_forwards, refiner_forwards=refiner_forwards,
                                                   teacher_mode=dc['teacher_mode'], binding='BLOCKED'))
    return data


def main(argv=None):
    from .eval_mpc import run_dev
    from .train_generator import atomic_save

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/wm.yaml')
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    seed = cfg['seed']
    seed_all(seed, cpu_threads=cfg.get('cpu_threads'))
    device = choose_device(cfg)
    phase = Phase1(cfg, device)
    checkpoints, path = Path(cfg['paths']['checkpoints']), Path(cfg['paths']['results']) / 'wm_distill'
    wm = load_for_phase(checkpoints / 'wm_ensemble.pt', phase, cfg['rollout']['steps'], cfg['world_model']['qed_threshold'])
    data = teacher_data(cfg, phase, wm, path / 'teacher')
    del wm
    prior = phase.models['policy']
    base = StudentPolicy(data['x0'].shape[-1], data['fp'].shape[-1], prior.layers[0].out_features, prior=prior)
    arms = [('hold', 'hold', None), ('pre_distill', 'behavior', None)]
    for name, weighted in [('behavior_cloning', False), ('distilled', True)]:
        model, losses = fit_policy(copy.deepcopy(base), data, cfg['distill'], device, seed + 83,
                                   weighted=weighted, allowed=(*phase.active, HOLD))
        atomic_save(dict(policy=model.state_dict(), architecture=model.architecture, weighted=weighted,
                         refiner_signature=phase.signature, steps=cfg['rollout']['steps'],
                         active_options=phase.active, seed=seed), checkpoints / f'wm_{name}.pt')
        write_json(path / f'{name}_train.json', dict(train_history=losses, weighted=weighted, n_decisions=len(data['action'])))
        arms.append((name, 'student', model))
    run_dev(cfg, phase, None, path / 'dev', arms)


if __name__ == '__main__':
    main()
