"""Run from code/: python tests/smoke_wm.py (CPU; no real data, RDKit, or DDC)."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bwm.config import seed_all
from bwm.distill import StudentPolicy, advantage_weights, fit_policy
from bwm.model import HOLD
from bwm.mpc import execute
from bwm.train_world_model import evaluate, fit, synthetic_dataset
from bwm.world_model import WorldModel


class ToyRefiner(nn.Module):
    def forward(self, xt, x0, fp, option, t):
        return .08 * (xt + .1 * option[:, None] + t[:, None]).tanh()


class KnownWorld(nn.Module):
    """Independent deterministic check that scorer preference changes real transitions."""
    def __init__(self, base, preferred):
        super().__init__()
        self.members = base.members
        self.x_mean, self.x_scale = base.x_mean, base.x_scale
        self.preferred = preferred

    def member(self, m, x, x0, fp, action, t):
        props = x.new_zeros((len(x), 5))
        props[:, 0] = 1.
        props[:, 4] = (action == self.preferred).float()
        return torch.zeros_like(x), props, props

    def properties(self, raw):
        return raw


def main():
    seed_all(0, cpu_threads=1)
    device = torch.device('cpu')
    data = synthetic_dataset()
    model, track = fit(data, dict(members=2, width=32, fp_hidden=8),
                       dict(epochs=1, batch_size=32, lr=.002), device, 0)
    assert np.isfinite(track[-1])
    report = evaluate(model, data, device)
    assert report['n_val_pockets'] == 1 and set(report['open_loop']) == {'2', '4', '6'}
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'wm_smoke.pt'
        model.save(f, synthetic=True)
        wm, meta = WorldModel.load(f)
        assert meta['synthetic']
    start = torch.as_tensor(data['x0'][:8])
    features = torch.as_tensor(data['fp'][:8])
    phase = SimpleNamespace(active=(0, 1, 2, 3), models={'refiner': ToyRefiner(),
                            'policy': lambda x, _f: x.new_zeros((len(x), 4))},
                            pca=SimpleNamespace(update=lambda h0, x0, xt: h0 + xt - x0))
    # Use x0=0 for bit-exact identity in this lightweight PCA stub.
    h0 = torch.zeros_like(start)
    planned, trace = execute(phase, wm, h0, start, features, 1, {}, 'ensemble', 0)
    assert planned.shape == tuple(h0.shape) and np.all(trace['wm_forward'] == 10)
    assert np.isfinite(planned).all()
    held, hold = execute(phase, KnownWorld(wm, HOLD), h0, start, features, 1, {}, 'cvar', 0)
    moved, move = execute(phase, KnownWorld(wm, 2), h0, start, features, 1, {}, 'cvar', 0)
    assert (hold['action'] == HOLD).all() and (hold['refiner_forward'] == 0).all()
    assert (move['action'] == 2).all() and (move['refiner_forward'] == 1).all()
    assert np.array_equal(held, h0.numpy()) and not np.array_equal(held, moved)
    _, weights = advantage_weights(np.array([[0, np.nan], [1, .9]]), np.array([[1, .8], [1, .8]]))
    assert weights[0] < 1 < weights[1]
    batch = dict(x_t=start.numpy(), x0=start.numpy(), fp=features.numpy(), t=np.zeros(len(start)),
                 action=np.where(np.arange(len(start)) % 2, HOLD, 2), weight=np.resize(weights, len(start)))
    student = StudentPolicy(start.shape[-1], features.shape[-1], 16)
    retained = {k: v.clone() for k, v in student.prior.state_dict().items()}
    student, history = fit_policy(student, batch, dict(epochs=1, batch_size=4, lr=.004), device, 0)
    assert np.isfinite(history[-1]['loss'])
    assert all(torch.equal(v, student.prior.state_dict()[k]) for k, v in retained.items())
    print(f"WM train: loss={track[-1]:.5f}; held-out transitions={report['single_step']['n']}")
    print(f"MPC one step: {int(trace['wm_forward'].sum())} WM forwards; HOLD fallback and action-dependent motion verified")
    print(f"Distill one epoch: loss={history[-1]['loss']:.5f}; frozen prior verified")
    print('PASS: synthetic WM -> MPC -> distillation (no DDC)')


if __name__ == '__main__':
    main()
