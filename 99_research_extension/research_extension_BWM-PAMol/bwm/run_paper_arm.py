"""Input/strategy adapter for the unchanged official-47 evaluator."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import eval_paper_protocol as evaluator
from .config import load_config
from .train_generator import make_rng


class ConstantOptionRNG:
    """Use Phase-1's uniform active option once per attempt (no HOLD)."""
    def __init__(self, state, seed):
        self.state, self.seed = state, seed

    def choice(self, choices, *, size):
        phase = self.state['phase']
        rows = len(phase.data.rows['test'])
        attempts, rem = divmod(size[0], rows)
        if rem or tuple(choices[:-1]) != phase.active:
            raise ValueError('Unexpected evaluator random branch inputs')
        active = torch.tensor(phase.active, device=phase.device)
        draws = torch.cat([active[torch.randint(len(active), (attempts,),
                           device=phase.device, generator=make_rng(phase.device, self.seed, 21, row))]
                           for row in range(rows)]).cpu().numpy()
        self.state['option_counts'] = np.bincount(draws, minlength=4).tolist()
        return np.broadcast_to(draws[:, None], size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--models', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--es-assets')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--attempts', type=int, required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--policy', choices=['hold', 'first0', 'fix0', 'random', 'uniform-fixed'], required=True)
    a = p.parse_args()
    if a.attempts != (5 if a.smoke else 100):
        p.error('expected 5 attempts in smoke or 100 in full')
    if a.steps < 1:
        p.error('evaluator constructs first-move branches even for HOLD; --steps must be positive')
    if not Path(a.models).is_file() or Path(a.out).exists():
        p.error('models argument must exist and output must not already exist')
    cfg = load_config(a.config)
    if a.es_assets:
        es = load_config(a.es_assets)
        for key in ('prepared', 'split_dir'):
            cfg['paths'][key] = es['paths'][key]
        cfg['paper_protocol'] = bool(es.get('paper_protocol', False))
    cfg['phase1_checkpoint'] = a.checkpoint
    # The paper-trained pair thresholds are intentionally not quality filtered.
    cfg['allow_nonquality'] = True
    ckpt = Path(cfg['paths']['checkpoints']) / a.checkpoint
    ck = torch.load(ckpt, map_location='cpu', weights_only=True)
    metadata = {'checkpoint': str(ckpt), 'checkpoint_sha256': hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                'checkpoint_step': ck['step'], 'checkpoint_train_steps': ck['config']['train']['steps'],
                'checkpoint_train_seed': ck['config']['seed'], 'checkpoint_active': ck['options']['active'],
                'checkpoint_val': {k: v for k, v in ck.items() if isinstance(v, (int, float)) and ('val' in k or 'best' in k)},
                'checkpoint_ema_scale': {k: float(v) for k, v in ck['ema'].items() if k.endswith('.scale') and isinstance(v, torch.Tensor) and v.numel() == 1}}
    print(json.dumps(metadata), flush=True)
    del ck
    state = {}
    original_phase = evaluator.Phase1

    def phase_input(config, device):
        phase = original_phase(config, device)
        if len(phase.data.rows['test']) != 47 or len(phase.data.test_groups) != 46:
            raise ValueError('Official test row/group counts are not 47/46')
        if a.smoke:
            # After full official split checks and DonorBank initialization.
            phase.data.rows['test'] = phase.data.rows['test'].iloc[:1]
            phase.data.pocket['test'] = phase.data.pocket['test'][:1]
        state['phase'] = phase
        return phase

    evaluator.load_config = lambda _: cfg
    evaluator.Phase1 = phase_input
    internal_policy = a.policy
    if a.policy == 'uniform-fixed':
        if cfg['options']['sampling'] != 'uniform' or cfg['options']['allow_hold']:
            raise ValueError('Phase-1 options must be uniform without HOLD')
        evaluator.np = SimpleNamespace(**(vars(np) | {'random': SimpleNamespace(
            default_rng=lambda seed: ConstantOptionRNG(state, seed))}))
        internal_policy = 'random'
    evaluator.main(['--config', a.config, '--models', a.models, '--out', a.out,
                    '--attempts', str(a.attempts), '--steps', str(a.steps),
                    '--seed', str(a.seed), '--policy', internal_policy])
    path = Path(a.out) / 'summary.json'
    summary = json.loads(path.read_text(encoding='utf-8'))
    if summary['n_starts'] != (5 if a.smoke else 4700):
        raise ValueError('Unexpected attempt count')
    metadata.update(policy=a.policy, effective_prepared=cfg['paths']['prepared'],
                    effective_split=cfg['paths']['split_dir'], es_assets=a.es_assets,
                    allow_nonquality=True, smoke=a.smoke, option_counts=state.get('option_counts'))
    (Path(a.out) / 'arm_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
