"""Trajectory-aware outcome head and selective-intervention evaluation.

The head reads the full candidate action sequence (not just the first action) and
predicts P(joint), P(valid), and QED.  Training adds a within-start ranking loss and
a soft-policy regret loss; evaluation reports HOLD-failure AUC, discordant-pair
accuracy (HOLD-fail/success 50/50), top-1 realized joint, and a gate sweep.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

ACTIONS = 5
STEPS = 6
BRANCHES = 10
HOLD = 0  # branch index 0 is all-HOLD; action id 4 is HOLD


class OutcomeHead(nn.Module):
    def __init__(self, x_dim=128, fp_dim=768, use_fp=True, use_actions=True,
                 hidden=256, action_dim=16, gru_dim=64, dropout=0.1):
        super().__init__()
        self.use_fp, self.use_actions = use_fp, use_actions
        self.state = nn.Sequential(nn.Linear(x_dim, hidden), nn.SiLU(),
                                   nn.Linear(hidden, hidden), nn.SiLU())
        self.fp = nn.Sequential(nn.Linear(fp_dim, hidden), nn.SiLU(),
                                nn.Linear(hidden, hidden), nn.SiLU()) if use_fp else None
        self.action = nn.Embedding(ACTIONS, action_dim)
        self.time = nn.Linear(1, action_dim)
        self.gru = nn.GRU(action_dim, gru_dim, batch_first=True)
        width = hidden + (hidden if use_fp else 0) + (gru_dim if use_actions else 0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, hidden), nn.SiLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 3))

    def forward(self, x0, fp, actions=None):
        z = self.state(x0)
        if self.use_fp:
            if fp is None:
                raise ValueError('use_fp=True requires fp')
            z = torch.cat((z, self.fp(fp)), -1)
        if self.use_actions:
            if actions is None:
                raise ValueError('use_actions=True requires actions')
            b, length = actions.shape
            t = (torch.arange(length, device=actions.device, dtype=torch.float32)
                 / max(length - 1, 1)).reshape(length, 1)
            emb = self.action(actions) + self.time(t)[None]
            _, h = self.gru(emb)
            z = torch.cat((z, h[-1]), -1)
        return self.head(z)


def load_npz(path):
    with np.load(path, allow_pickle=False) as src:
        return {k: src[k] for k in src.files}


def split_indices(data, keys):
    keys = set(str(k) for k in keys)
    start_keys = np.asarray(data['pocket_key']).astype(str)[data['pocket_id']]
    return np.flatnonzero(np.isin(start_keys, list(keys)))


def tensors(data, idx, x_mean=None, x_scale=None):
    x0 = np.asarray(data['x0'][idx], dtype=np.float32)
    if x_mean is not None:
        x0 = (x0 - x_mean) / x_scale
    fp = np.asarray(data['fp'][idx], dtype=np.float32)
    actions = torch.as_tensor(np.asarray(data['actions'][idx], dtype=np.int64))
    joint = torch.as_tensor(np.asarray(data['joint'][idx], dtype=np.float32))
    valid = torch.as_tensor(np.asarray(data['valid'][idx], dtype=np.float32))
    qed = torch.as_tensor(np.asarray(data['qed'][idx], dtype=np.float32))
    return (torch.as_tensor(x0), torch.as_tensor(fp), actions, joint, valid, qed)


def forward_starts(model, x0, fp, actions, mode):
    b = len(x0)
    x = x0[:, None, :].expand(b, BRANCHES, x0.shape[-1]).reshape(b * BRANCHES, -1)
    f = fp[:, None, :].expand(b, BRANCHES, fp.shape[-1]).reshape(b * BRANCHES, -1)
    if mode == 'pocket':
        out = model(x, f, None)
    elif mode == 'option':
        a = actions[:, :, :1].reshape(b * BRANCHES, 1)
        out = model(x, f, a)
    else:
        a = actions.reshape(b * BRANCHES, actions.shape[-1])
        out = model(x, f, a)
    return out.view(b, BRANCHES, 3)


def loss_fn(out, joint, valid, qed, tau=0.5):
    pj, pv, pq = out[..., 0], out[..., 1], out[..., 2]
    bce_j = F.binary_cross_entropy_with_logits(pj, joint)
    bce_v = F.binary_cross_entropy_with_logits(pv, valid)
    m = valid.bool() & torch.isfinite(qed)
    q = F.smooth_l1_loss(pq[m], qed[m]) if m.any() else pj.new_zeros(())
    diff = joint[:, :, None] - joint[:, None, :]
    mask = diff > 0
    hold = joint[:, HOLD]
    rank_terms = []
    if mask.any():
        dp = pj[:, :, None] - pj[:, None, :]
        for hv in (0.0, 1.0):
            sub = mask & (hold == hv)[:, None, None]
            if sub.any():
                rank_terms.append(F.softplus(-dp[sub]).mean())
    rank = torch.stack(rank_terms).mean() if rank_terms else pj.new_zeros(())
    prob = torch.softmax(pj / tau, dim=1)
    regret = (joint.max(1).values - (prob * joint).sum(1)).mean()
    total = bce_j + 0.5 * bce_v + 0.5 * q + 0.5 * rank + 0.5 * regret
    return total, dict(bce_j=float(bce_j.detach()), bce_v=float(bce_v.detach()),
                       qed=float(q.detach()), rank=float(rank.detach()),
                       regret=float(regret.detach()))


def pair_accuracy(pj, joint):
    """Discordant-pair accuracy, HOLD-fail and HOLD-success means averaged 50/50."""
    y = joint.numpy()
    p = pj.numpy()
    hold = y[:, HOLD]
    total_good = total_n = 0
    group = {}
    for hv in (0.0, 1.0):
        good = n = 0
        for i in np.flatnonzero(hold == hv):
            for a in range(BRANCHES):
                for b in range(a + 1, BRANCHES):
                    dy = y[i, a] - y[i, b]
                    if dy == 0:
                        continue
                    n += 1
                    dp = p[i, a] - p[i, b]
                    good += 1 if dp * dy > 0 else (0.5 if dp == 0 else 0)
        group[hv] = (good / n if n else None, n)
        total_good += good
        total_n += n
    terms = [v[0] for v in group.values() if v[0] is not None]
    return (float(np.mean(terms)) if terms else None, group, total_good / total_n if total_n else None)


def top1_metrics(pj, joint):
    top = pj.argmax(1).numpy()
    y = joint.numpy()
    got = y[np.arange(len(y)), top]
    hold = y[:, HOLD]
    moved = top != HOLD
    return dict(top1_joint=float(got.mean()), hold_joint=float(hold.mean()),
                delta=float((got - hold).mean()), moved=float(moved.mean()),
                rescue=float(got[(hold == 0) & moved].mean()) if ((hold == 0) & moved).any() else None,
                harm=float(1 - got[(hold == 1) & moved].mean()) if ((hold == 1) & moved).any() else None)


def gate_metrics(pj, joint, tau):
    p = pj.numpy()
    y = joint.numpy()
    hold = y[:, HOLD]
    move = p[:, HOLD] < tau
    best = 1 + p[:, 1:].argmax(1)
    act = np.where(move, best, HOLD)
    got = y[np.arange(len(y)), act]
    return dict(tau=float(tau), joint=float(got.mean()), delta=float((got - hold).mean()),
                coverage=float(move.mean()),
                rescue=float(got[(hold == 0) & move].mean()) if ((hold == 0) & move).any() else None,
                harm=float(1 - got[(hold == 1) & move].mean()) if ((hold == 1) & move).any() else None)


@torch.no_grad()
def evaluate(model, x0, fp, actions, joint, valid, qed, mode):
    model.eval()
    pj_parts, out_parts = [], []
    for i in range(0, len(x0), 512):
        sl = slice(i, i + 512)
        out = forward_starts(model, x0[sl], fp[sl], actions[sl], mode)
        out_parts.append(out)
        pj_parts.append(torch.sigmoid(out[..., 0]))
    out = torch.cat(out_parts).cpu()
    pj = torch.cat(pj_parts).cpu()
    y = joint.cpu()
    hold = y[:, HOLD]
    auc = None
    if hold.min() < hold.max():
        auc = float(roc_auc_score((hold == 0).numpy(), (1 - pj[:, HOLD]).numpy()))
    pair, pair_group, pair_all = pair_accuracy(pj, y)
    top = top1_metrics(pj, y)
    brier = float(((pj - y) ** 2).mean())
    gates = [gate_metrics(pj, y, t) for t in np.arange(0.1, 0.95, 0.05)]
    oracle = float(y.max(1).values.mean())
    return dict(auc_hold_fail=auc, pair_acc=pair, pair_group={str(k): v for k, v in pair_group.items()},
                pair_acc_all=pair_all, top1=top, brier=brier, gates=gates,
                hold_joint=float(hold.mean()), p_fail=float((hold == 0).float().mean()),
                oracle_joint=oracle, oracle_gain=float(oracle - hold.mean()),
                n_starts=int(len(y))), pj, out


def pick_tau(val_gates, max_coverage=0.35):
    ok = [g for g in val_gates if g['coverage'] <= max_coverage and g['rescue'] is not None]
    pool = ok if ok else val_gates
    return max(pool, key=lambda g: g['delta'])


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = load_npz(args.data)
    spec = json.loads(Path(args.split).read_text(encoding='utf-8'))
    tr_idx = split_indices(data, spec['train_keys'])
    va_idx = split_indices(data, spec['val_keys'])
    if not len(tr_idx) or not len(va_idx):
        raise ValueError('empty train/val split')
    x0_raw = np.asarray(data['x0'], dtype=np.float32)
    x_mean = x0_raw[tr_idx].mean(0)
    x_scale = np.maximum(x0_raw[tr_idx].std(0), 1e-6).astype(np.float32)
    tr = tensors(data, tr_idx, x_mean, x_scale)
    va = tensors(data, va_idx, x_mean, x_scale)
    x_dim, fp_dim = tr[0].shape[-1], tr[1].shape[-1]
    use_fp = args.mode != 'nofp'
    use_actions = args.mode != 'pocket'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = OutcomeHead(x_dim=x_dim, fp_dim=fp_dim, use_fp=use_fp, use_actions=use_actions).to(device)
    tr = tuple(t.to(device) for t in tr)
    va = tuple(t.to(device) for t in va)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n = len(tr[0])
    best = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.default_rng(args.seed * 1000 + epoch).permutation(n)
        total, terms = 0.0, {}
        for i in range(0, n, args.batch):
            idx = torch.as_tensor(order[i:i + args.batch])
            out = forward_starts(model, tr[0][idx], tr[1][idx], tr[2][idx], args.mode)
            loss, rec = loss_fn(out, tr[3][idx], tr[4][idx], tr[5][idx], args.tau)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss) * len(idx)
            terms = rec
        val, _, _ = evaluate(model, *va, args.mode)
        row = dict(epoch=epoch, train_loss=total / n, val_auc=val['auc_hold_fail'],
                   val_pair=val['pair_acc'], val_top1=val['top1']['delta'],
                   val_gate=max(g['delta'] for g in val['gates']))
        history.append(row)
        print(json.dumps(row), flush=True)
        score = (val['pair_acc'] or 0) + (val['auc_hold_fail'] or 0.5)
        if best is None or score > best[0]:
            best = (score, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
    model.load_state_dict(best[1])
    val, _, _ = evaluate(model, *va, args.mode)
    tau = pick_tau(val['gates'])
    test_data = load_npz(args.test)
    te = tensors(test_data, np.arange(len(test_data['x0'])), x_mean, x_scale)
    te = tuple(t.to(device) for t in te)
    test, te_pj, _ = evaluate(model, *te, args.mode)
    test_gate = gate_metrics(te_pj, te[3].cpu(), tau['tau']) if tau else None
    result = dict(args=vars(args), val=val, val_tau=tau, test=test, test_at_val_tau=test_gate,
                  history=history, best_epoch=best[2], x_mean=x_mean.tolist(), x_scale=x_scale.tolist())
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model.state_dict(), args=vars(args), x_mean=x_mean, x_scale=x_scale,
                    use_fp=use_fp, use_actions=use_actions), outdir / 'model.pt')
    (outdir / 'metrics.json').write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(dict(mode=args.mode, val_auc=val['auc_hold_fail'], val_pair=val['pair_acc'],
                          val_top1=val['top1']['delta'], tau=tau['tau'],
                          test_auc=test['auc_hold_fail'], test_pair=test['pair_acc'],
                          test_top1=test['top1']['delta'], test_gate=test_gate), ensure_ascii=False), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--test', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--mode', choices=('full', 'option', 'nofp', 'pocket'), default='full')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--tau', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    train(args)


if __name__ == '__main__':
    main()
