"""Receding-horizon planning on discrete refiner options, including exact HOLD."""
from itertools import product
import math

import numpy as np
import torch

from .model import HOLD
from .rollout import euler_step


def candidates(logits, options, horizon, budget, rng):
    if horizon not in (1, 2) or budget < len(options) + 1:
        raise ValueError('MPC horizon must be 1–2 and budget must include HOLD and each option')
    alphabet = (HOLD, *options)
    fixed = [(a,) * horizon for a in alphabet]
    k = min(budget, len(alphabet) ** horizon)
    if horizon == 1:
        return np.tile(np.asarray(fixed)[None], (len(logits), 1, 1))
    possible = tuple(product(alphabet, repeat=horizon))
    ranked = logits[:, list(options)].argsort(dim=-1, descending=True, stable=True).cpu().numpy()
    sequences = []
    for row in ranked:
        branch = fixed.copy()
        if len(row) >= 2:
            a, b = options[row[0]], options[row[1]]
            for seq in ((a, b), (b, a)):
                if len(branch) < min(k, len(fixed) + 2):
                    branch.append(seq)
        rest = [item for item in possible if item not in branch]
        branch += [rest[j] for j in rng.choice(len(rest), size=k - len(branch), replace=False)]
        sequences.append(branch)
    return np.asarray(sequences)


@torch.no_grad()
def plan(wm, behavior, xt, x0, fp, step, steps, active, cfg, mode, rng):
    if mode not in ('greedy', 'ensemble', 'cvar'):
        raise ValueError(f'Unknown planning mode: {mode}')
    horizon = min(cfg.get('horizon', 2), steps - step)
    seq = torch.as_tensor(candidates(behavior(x0, fp), active, horizon, cfg.get('candidates', 8), rng),
                          device=xt.device)
    n, k, _ = seq.shape
    x = xt.repeat_interleave(k, 0)
    origin, features = x0.repeat_interleave(k, 0), fp.repeat_interleave(k, 0)
    count = 1 if mode == 'greedy' else len(wm.members)
    returns, outcomes, terminals = [], [], []
    for m in range(count):
        imagined = x
        for i in range(horizon):
            a = seq[:, :, i].reshape(-1)
            t = imagined.new_full((len(a),), (step + i) / steps)
            delta, _, immediate = wm.member(m, imagined, origin, features, a, t)
            imagined = imagined + delta
        props = wm.properties(immediate)
        displacement = (imagined - origin).norm(dim=-1)
        support = (((imagined - wm.x_mean) / wm.x_scale).square().mean(-1).sqrt()
                   - ((origin - wm.x_mean) / wm.x_scale).square().mean(-1).sqrt()).relu()
        gain = (props[:, 0] * props[:, 4]
                + cfg.get('w_ha', .05) * props[:, 0] * (props[:, 3] / 50).clamp(0, 1)
                + cfg.get('w_div', 0.) * displacement.tanh())
        value = gain - cfg.get('gamma', .01) * displacement - cfg.get('rho', 0.) * support
        prior = cfg.get('option_prior')
        if prior is not None and cfg.get('prior_weight', 0.):
            p = torch.as_tensor(prior, dtype=value.dtype, device=value.device)
            value = value + cfg['prior_weight'] * p[seq[:, :, 0].reshape(-1)]
        returns.append(value.view(n, k))
        outcomes.append(props.view(n, k, -1))
        terminals.append(imagined.view(n, k, -1))
    ret = torch.stack(returns)
    mean, std = ret.mean(0), ret.std(0, unbiased=False)
    endpoint_std = torch.stack(terminals).std(0, unbiased=False).square().mean(-1).sqrt()
    beta = cfg.get('beta', .5)
    alpha = cfg.get('cvar_alpha', .25)
    if not 0 < alpha <= 1:
        raise ValueError('cvar_alpha must be in (0,1]')
    if mode == 'greedy':
        score = mean
    elif mode == 'ensemble':
        score = mean - beta * (std + endpoint_std)
    else:
        tail = ret.sort(0).values[:max(1, math.ceil(alpha * count))].mean(0)
        score = tail - beta * endpoint_std
    score = score.nan_to_num(nan=-torch.inf, posinf=-torch.inf, neginf=-torch.inf)
    ids = torch.arange(n, device=xt.device)
    best = score.argmax(-1)
    # Candidate zero is all-HOLD, so it wins ties. If its evaluation failed, fail conservative.
    best = torch.where(torch.isfinite(score[:, 0]) & (score[ids, best] > score[:, 0]), best, 0)
    choice = seq[ids, best, 0]
    predicted = torch.stack(outcomes)
    return choice, dict(score=score[ids, best], hold_score=score[:, 0], predictions=predicted.mean(0)[ids, best],
                        prediction_std=predicted.std(0, unbiased=False)[ids, best],
                        transition_std=endpoint_std[ids, best], sequence=seq[ids, best],
                        wm_forward=torch.full_like(choice, count * k * horizon))


@torch.no_grad()
def execute(phase, wm, h0, x0, fp, steps, cfg, mode, seed, policy=None, random_actions=None,
            max_moves=None, student_hold_bias=0.0, student_min_prob=0.0,
            student_refiner_scale=None):
    if steps < 1:
        raise ValueError('Execution requires a positive Euler step budget')
    n = len(h0)
    old_scale = None
    if mode == 'student' and student_refiner_scale is not None:
        old_scale = phase.models['refiner'].scale.detach().clone()
        phase.models['refiner'].scale.data.fill_(float(student_refiner_scale))
    rng = np.random.default_rng(seed)
    xt, logs = x0, {}
    if random_actions is None:
        random_actions = rng.choice((*phase.active, HOLD), (n, steps))
    random_actions = torch.as_tensor(random_actions, device=x0.device)
    behavior = phase.models['policy']
    moves = torch.zeros(n, dtype=torch.long, device=x0.device)
    for step in range(steps):
        if mode == 'hold':
            act = torch.full((n,), HOLD, dtype=torch.long, device=x0.device)
        elif mode == 'random':
            act = random_actions[:, step]
        elif mode == 'behavior':
            ids = torch.as_tensor(phase.active, device=x0.device)
            act = ids[behavior(x0, fp)[:, ids].argmax(1)]
        elif mode == 'student':
            t = xt.new_full((n,), step / steps)
            allowed = (*phase.active, HOLD)
            logits = policy(xt, x0, fp, t)[:, list(allowed)]
            if student_hold_bias:
                logits = logits.clone()
                logits[:, -1] += float(student_hold_bias)
            if student_min_prob > 0:
                probs = torch.softmax(logits, -1)
                best_nonhold = probs[:, :-1].max(1).values
                act = torch.as_tensor(allowed, device=x0.device)[logits.argmax(1)]
                act = torch.where(best_nonhold >= float(student_min_prob),
                                  act, torch.full_like(act, HOLD))
            else:
                act = torch.as_tensor(allowed, device=x0.device)[logits.argmax(1)]
        else:
            act, info = plan(wm, behavior, xt, x0, fp, step, steps, phase.active, cfg, mode, rng)
        if max_moves is not None and mode == 'student':
            act = torch.where(moves >= int(max_moves), torch.full_like(act, HOLD), act)
        moves = moves + (act != HOLD).long()
        next_, moved = euler_step(phase.models['refiner'], xt, x0, fp, act, step, steps)
        if mode not in ('greedy', 'ensemble', 'cvar'):
            info = {'wm_forward': torch.zeros_like(act)}
        if 'sequence' in info and info['sequence'].shape[-1] < cfg.get('horizon', 2):
            missing = cfg.get('horizon', 2) - info['sequence'].shape[-1]
            info['sequence'] = torch.cat((info['sequence'], act.new_full((n, missing), -1)), -1)
        info.update(action=act, refiner_forward=moved, x_t=xt, x_next=next_,
                    differs_random=act != random_actions[:, step], differs_hold=act != HOLD)
        for k, v in info.items():
            logs.setdefault(k, []).append(v.cpu().numpy())
        xt = next_
    if old_scale is not None:
        phase.models['refiner'].scale.data.copy_(old_scale)
    return phase.pca.update(h0, x0, xt).cpu().numpy(), {key: np.stack(v, 1) for key, v in logs.items()}


def load_for_phase(path, phase, steps, threshold):
    from .world_model import WorldModel

    wm, meta = WorldModel.load(path, phase.device)
    if (meta['refiner_signature'] != phase.signature or meta['steps'] != steps
            or wm.config['qed_threshold'] != threshold):
        raise ValueError('WM must match the Phase 1 checkpoint, Euler time grid, and QED threshold')
    for actual, expected in zip((wm.feature_mean, wm.feature_std), phase.norm):
        if not np.array_equal(actual.cpu().numpy(), expected):
            raise ValueError('WM feature normalization differs from Phase 1')
    return wm
