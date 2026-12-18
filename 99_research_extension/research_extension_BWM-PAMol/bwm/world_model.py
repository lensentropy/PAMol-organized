"""Bootstrapped refiner dynamics, with separate terminal and next-state outcome heads."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .model import HOLD, N_OPTIONS


OUTCOMES = ('valid', 'qed', 'sa', 'ha', 'qed_hit')


class WorldModel(nn.Module):
    def __init__(self, x_dim=128, fp_dim=768, members=5, width=256, layers=3,
                 fp_hidden=256, option_dim=32, hold_flag=True, qed_threshold=.75):
        super().__init__()
        if min(x_dim, fp_dim, members, width, layers, option_dim) < 1:
            raise ValueError('World model dimensions must be positive')
        self.config = dict(x_dim=x_dim, fp_dim=fp_dim, members=members, width=width,
                           layers=layers, fp_hidden=fp_hidden, option_dim=option_dim,
                           hold_flag=hold_flag, qed_threshold=qed_threshold)
        self.register_buffer('x_mean', torch.zeros(x_dim))
        self.register_buffer('x_scale', torch.ones(x_dim))
        self.register_buffer('delta_scale', torch.ones(x_dim))
        # Inputs are Phase 1 standardized fp. Retain the raw-to-fp transform for deployment.
        self.register_buffer('feature_mean', torch.zeros(fp_dim))
        self.register_buffer('feature_std', torch.ones(fp_dim))
        self.register_buffer('prop_center', torch.tensor([0., .5, 3., 25., 0.]))
        self.register_buffer('prop_scale', torch.tensor([1., .25, 2., 15., 1.]))
        self.fp_projection = nn.Linear(fp_dim, fp_hidden) if fp_hidden else nn.Identity()
        self.option_embedding = nn.Embedding(N_OPTIONS, option_dim)
        n = 2 * x_dim + (fp_hidden or fp_dim) + option_dim + 1 + int(hold_flag)
        self.members = nn.ModuleList()
        for _ in range(members):
            blocks = []
            for _ in range(layers):
                blocks.extend((nn.Linear(n, width), nn.LayerNorm(width), nn.SiLU()))
                n = width
            blocks.append(nn.Linear(n, x_dim + 2 * len(OUTCOMES)))
            self.members.append(nn.Sequential(*blocks))
            n = 2 * x_dim + (fp_hidden or fp_dim) + option_dim + 1 + int(hold_flag)

    def member(self, index, xt, x0, fp, option, t):
        hold = option[:, None] == HOLD
        pieces = [(xt - self.x_mean) / self.x_scale, (x0 - self.x_mean) / self.x_scale,
                  self.fp_projection(fp), self.option_embedding(option), t.reshape(-1, 1)]
        if self.config['hold_flag']:
            pieces.append(hold.to(xt.dtype))
        output = self.members[index](torch.cat(pieces, -1))
        delta, terminal, immediate = output.split((self.config['x_dim'], len(OUTCOMES), len(OUTCOMES)), -1)
        return delta.masked_fill(hold, 0.) * self.delta_scale, terminal, immediate

    def forward(self, *inputs):
        return tuple(torch.stack(values) for values in zip(*(
            self.member(i, *inputs) for i in range(len(self.members)))))

    def properties(self, raw):
        middle = raw[..., 1:4] * self.prop_scale[1:4] + self.prop_center[1:4]
        return torch.cat((raw[..., :1].sigmoid(), middle, raw[..., 4:].sigmoid()), -1)

    def predict(self, *inputs):
        d, terminal, immediate = self(*inputs)
        values = {'delta': d, 'terminal': self.properties(terminal), 'immediate': self.properties(immediate)}
        return {key: {'mean': v.mean(0), 'std': v.std(0, unbiased=False),
                      'variance': v.var(0, unbiased=False)} for key, v in values.items()}

    def outcome_loss(self, raw, target, mask):
        mask = mask.bool() & torch.isfinite(target)
        y = torch.where(mask, target, torch.zeros_like(target))
        valid = F.binary_cross_entropy_with_logits(raw[:, 0], y[:, 0], reduction='none')
        hit = F.binary_cross_entropy_with_logits(raw[:, 4], y[:, 4], reduction='none')
        scaled = (y[:, 1:4] - self.prop_center[1:4]) / self.prop_scale[1:4]
        props = F.smooth_l1_loss(raw[:, 1:4], scaled, reduction='none')
        terms = torch.cat((valid[:, None], props, hit[:, None]), -1)
        return ((terms * mask).sum(0) / mask.sum(0).clamp_min(1)).sum()

    def loss(self, pred, target_delta, terminal, terminal_mask, immediate, immediate_mask,
             outcome_weight=1., immediate_weight=1.):
        delta, end, next_ = pred
        trans = F.smooth_l1_loss(delta / self.delta_scale, target_delta / self.delta_scale)
        return (trans + outcome_weight * self.outcome_loss(end, terminal, terminal_mask)
                + immediate_weight * self.outcome_loss(next_, immediate, immediate_mask))

    def save(self, path, **meta):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.pt.tmp')
        torch.save({'world_model': self.state_dict(), 'architecture': self.config, 'meta': meta}, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path, device='cpu'):
        pack = torch.load(path, map_location='cpu', weights_only=True)
        model = cls(**pack['architecture']).to(device)
        model.load_state_dict(pack['world_model'])
        return model.eval(), pack['meta']
