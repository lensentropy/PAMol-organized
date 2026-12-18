"""可选 v1 HGNN/MCF；保留 sup_* 键名，不导入带硬编码路径的训练脚本。"""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data_adapter import COUNTS, matrix, require


class HGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = nn.ModuleList([nn.Linear(34, 64), nn.Linear(64, 768)])

    def forward(self, x, g, mask):
        dv = g.sum(2).clamp(min=1e-6).rsqrt()
        de = g.sum(1).clamp(min=1e-6).reciprocal()
        norm = dv.unsqueeze(2) * g
        a = (norm * de.unsqueeze(1)) @ norm.transpose(1, 2)
        h = self.theta[1](a @ self.theta[0](a @ x).relu())
        return (h * mask.unsqueeze(2)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)


class MCF(nn.Module):
    def __init__(self):
        super().__init__()
        self.wh = nn.Linear(768, 512)
        self.ws = nn.Linear(768, 512)
        self.conv1 = nn.Sequential(nn.Conv2d(1, 8, 5), nn.BatchNorm2d(8), nn.MaxPool2d(2), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(8, 8, 5), nn.BatchNorm2d(8), nn.MaxPool2d(2), nn.ReLU())
        self.fc_local = nn.Linear(8 * 125 * 125, 512)
        self.fc_global = nn.Linear(512 * 512, 512)
        self.mlp_lg = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 512))
        self.mlp_sc = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512))
        self.out = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 512))

    def forward(self, ph, ps):
        h, s = self.wh(ph), self.ws(ps)
        c = h.unsqueeze(2) * s.unsqueeze(1)
        local = self.fc_local(self.conv2(self.conv1(c.unsqueeze(1))).flatten(1)).relu()
        glob = self.fc_global(c.flatten(1))
        lg = self.mlp_lg(torch.cat((local, glob), dim=1))
        return F.layer_norm(self.out(torch.cat((lg, self.mlp_sc(h * s)), dim=1)), (512,))


class Encoder(nn.Module):
    def __init__(self, state=None):
        super().__init__()
        self.hgnn, self.mcf = HGNN(), MCF()
        self.out_proj = nn.Linear(512, 768)
        if state is not None:
            self.hgnn.load_state_dict(state['hgnn'], strict=True)
            self.mcf.load_state_dict(state['mcf'], strict=True)
            if 'out_proj' in state:
                self.out_proj.load_state_dict(state['out_proj'], strict=True)

    def forward(self, x, g, mask, tape):
        # 论文 MCF 是 512 内部；官方 Fp 是 768。用可学习投影代替 v1 的补零。
        return self.out_proj(self.mcf(self.hgnn(x, g, mask), tape))

    def export(self):
        return {'hgnn': self.hgnn.state_dict(), 'mcf': self.mcf.state_dict(),
                'out_proj': self.out_proj.state_dict()}


class Graphs:
    def __init__(self, features, lane):
        features = Path(features)
        self.tape = matrix(features / f'proteinbert_{lane}_768.npy', COUNTS[lane][1], 768)
        self.graphs = features / 'hgnn_graphs' / lane
        require(self.graphs.is_dir(), f'缺超图目录 {self.graphs}')

    def path(self, row):
        return self.graphs / f'{int(row):06d}.npz'

    def check(self, feat_ids):
        for row in np.unique(feat_ids):
            require(self.path(row).is_file(), f'缺超图 {self.path(row)}')

    def batch(self, feat_ids, device):
        rows = np.asarray(feat_ids, dtype=np.int64)
        out = []
        for row in rows:
            with np.load(self.path(row), allow_pickle=False) as d:
                x, g = (d[k].astype(np.float32) for k in ('x', 'g'))
            k = len(x)
            require(k > 0 and x.shape == (k, 34) and g.shape == (k, k)
                    and np.isfinite(x).all() and np.isfinite(g).all() and (g >= 0).all(),
                    f'无效超图 {self.path(row)}')
            out.append((x, g))
        n = max(len(x) for x, _ in out)
        xx = np.zeros((len(rows), n, 34), np.float32)
        gg = np.zeros((len(rows), n, n), np.float32)
        mask = np.zeros((len(rows), n), bool)
        for i, (x, g) in enumerate(out):
            k = len(x)
            xx[i, :k], gg[i, :k, :k], mask[i, :k] = x, g, True
        tape = self.tape[rows].astype(np.float32)
        require(np.isfinite(tape).all(), 'TAPE 存在非法值')
        return tuple(torch.from_numpy(a).to(device) for a in (xx, gg, mask, tape))
