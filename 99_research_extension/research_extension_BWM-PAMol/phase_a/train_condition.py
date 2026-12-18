"""官方主体初始化 + WGAN-GP：训练遗漏的 condition_MLE，并修复 C_D 更新。"""
import argparse
import csv
import json
import os
import shutil
import subprocess
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_adapter import Pairs, add_data_args, cached_stats, dev_split, require
from encoder import Encoder, Graphs
from encoder_paper import PaperEncoder
from model_official import load_official, set_phase

CODE = Path(__file__).resolve().parents[1]


def add_model_args(p):
    p.add_argument('--repo', required=True, type=Path, help='官方 PAMol 源码目录')
    p.add_argument('--weights', type=Path, help='发布权重目录，缺省为 repo/storage/cross_dock/mol_cross')


def weights_dir(a):
    return a.weights or a.repo / 'storage' / 'cross_dock' / 'mol_cross'


def new_output(a):
    out = a.out.resolve()
    require(not any(out.is_relative_to(Path(p).resolve()) for p in (a.repo, weights_dir(a), a.work, a.features)),
            '输出目录不得位于官方源码、权重或输入数据目录内')
    out.mkdir(parents=True, exist_ok=False)
    return out


def load_trusted(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def condition(batch, stats, encoder, graphs, device):
    if encoder is not None:
        return encoder(*graphs.batch(batch['feat_row'], device))
    mu, sd = stats
    return (batch['fp'].to(device) - mu) / sd


def restore_bodies(models, state):
    for key, body in state['bodies'].items():
        if key in models:
            models[key].model.load_state_dict(body, strict=True)


def critic(d, cd, x, fp):
    return (d(x) + cd(x, fp)) * .5


def gradient_penalty(d, cd, real, fake, fp):
    w = torch.rand((len(real), 1), device=real.device)
    interp = (w * real + (1 - w) * fake).requires_grad_(True)
    grad, = torch.autograd.grad(critic(d, cd, interp, fp).sum(), interp, create_graph=True)
    return (grad.norm(dim=1) - 1).square().mean()


def make_batches(ids, batch):
    chunks = [ids[i:i + batch].tolist() for i in range(0, len(ids), batch)]
    if len(chunks[-1]) == 1:
        chunks[-2].extend(chunks.pop())
    return chunks


@torch.no_grad()
def dev_probe(g, pairs, ids, reps, stats, encoder, graphs, device, seed):
    g.eval()
    if encoder is not None:
        encoder.eval()
    batches = DataLoader(pairs, generator=torch.Generator().manual_seed(seed),
                         batch_sampler=[reps[i:i+8].tolist() for i in range(0, len(reps), 8)])
    fp = torch.cat([condition(b, stats, encoder, graphs, device) for b in batches])
    # 相同噪声横跨口袋；匹配 / 错配都与该口袋真实 latent 均值比较。
    rng = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn((8, 512), device=device, generator=rng).repeat(len(reps), 1)
    generated = g(z, fp.repeat_interleave(8, dim=0)).reshape(len(reps), 8, 512)
    group = pairs.groups(ids)
    centers = torch.from_numpy(np.stack([pairs.real[group[pairs.keys[i]]].mean(0, dtype=np.float32)
                                         for i in reps])).to(device)
    right = (generated - centers[:, None]).norm(dim=-1).mean()
    wrong = (generated.roll(1, dims=0) - centers[:, None]).norm(dim=-1).mean()
    return {'matched_l2': float(right), 'swapped_l2': float(wrong), 'matched_advantage': float(wrong - right),
            'fixed_z_condition_rms': float((generated - generated.roll(1, dims=0)).square().mean().sqrt()),
            'same_condition_noise_rms': float(generated.std(dim=1, unbiased=False).square().mean().sqrt()),
            'generated_norm': float(generated.norm(dim=2).mean()), 'real_norm': float(np.linalg.norm(pairs.real[ids], axis=1).mean()),
            'projection_norm': float(g.condition_MLE(fp).norm(dim=1).mean())}


def molecule_probe(g, pairs, reps, stats, encoder, graphs, device, out, epoch, a):
    """Decode a fixed dev subset with the real DDC and return valid/QED."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import QED
    RDLogger.DisableLog('rdApp.*')
    g.eval()
    if encoder is not None:
        encoder.eval()
    rows = reps[:a.eval_rows]
    batches = DataLoader(pairs, generator=torch.Generator().manual_seed(a.seed),
                         batch_sampler=[rows[i:i+8].tolist() for i in range(0, len(rows), 8)])
    rng = torch.Generator(device=device).manual_seed(a.seed)
    z = torch.randn((a.eval_attempts, 512), device=device, generator=rng)
    xs = []
    with torch.inference_mode():
        for b in batches:
            fp = condition(b, stats, encoder, graphs, device)
            for one in fp:
                c = g.condition_MLE(one[None])
                xs.append(g.model(torch.cat((z, c.expand(len(z), -1)), 1)))
    lat = torch.cat(xs).cpu().numpy()
    ed = out / 'eval'
    ed.mkdir(exist_ok=True)
    lp, cp = ed / f'latents_e{epoch:04d}.npy', ed / f'decoded_e{epoch:04d}.csv'
    np.save(lp, lat)
    cmd = [a.ddc_python, CODE / 'bwm' / 'decode_ddc.py', '--latents', lp, '--out', cp,
           '--repo', a.repo, '--model', a.ddc_model, '--device', 'cpu', '--temp', '0',
           '--seed', str(a.seed)]
    subprocess.run([str(x) for x in cmd], check=True,
                   env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    valid, qeds = [], []
    with cp.open(newline='', encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            mol = Chem.MolFromSmiles(row.get('smiles', ''))
            if mol is not None:
                valid.append(mol)
                qeds.append(float(QED.qed(mol)))
    n = len(lat)
    validity = len(valid) / n if n else 0.
    qed = float(np.mean(qeds)) if qeds else 0.
    return {'epoch': epoch, 'n': n, 'n_valid': len(valid), 'validity': validity,
            'qed': qed, 'valid_qed': validity * qed}


def checkpoint(out, epoch, a, models, encoder, stats, history, optimizers):
    body_keys = ('g', 'd', 'cd') if a.d_lr else ('g',) if a.g_lr else ()
    if history:
        body_keys = set(body_keys) | set(history)
    payload = dict(version=1, epoch=epoch, args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                   bodies={k: models[k].model.state_dict() for k in body_keys},
                   g_projection=models['g'].condition_MLE.state_dict(), cd_projection=models['cd'].condition_MLE.state_dict(),
                   encoder=encoder.export() if encoder is not None else None,
                   norm=tuple(t.cpu() for t in stats) if stats else None,
                   optimizers=[x.state_dict() for x in optimizers], rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state(a.device) if torch.device(a.device).type == 'cuda' else None)
    tmp = out / 'latest.tmp'
    torch.save(payload, tmp)
    tmp.replace(out / 'latest.pt')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_model_args(p)
    add_data_args(p)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=3, help='恢复训练时指总 epoch')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--limit', type=int, help='固定 seed 自训练集无放回抽样，仅 smoke')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n-critic', type=int, default=5)
    p.add_argument('--lambda-gp', type=float, default=10.)
    p.add_argument('--projection-lr', type=float, default=2e-4)
    p.add_argument('--g-lr', type=float, default=0.)
    p.add_argument('--d-lr', type=float, default=0., help='同时解冻 D 与 C_D 活跃主体')
    p.add_argument('--encoder', choices=['cached', 'sup', 'scratch', 'paper'], default='cached')
    p.add_argument('--encoder-init', type=Path, help='sup_best.pt 或 sup_final.pt')
    p.add_argument('--encoder-lr', type=float, default=0.)
    p.add_argument('--save-every', type=int, default=10)
    p.add_argument('--dev-every', type=int, default=10)
    p.add_argument('--early-stop-patience', type=int, default=0,
                   help='dev probe 连续多少次无改善后停；0=不早停')
    p.add_argument('--early-stop-eps', type=float, default=1e-4,
                   help='早停指标的改善阈值')
    p.add_argument('--early-stop-metric',
                   choices=['matched_advantage', 'matched_l2', 'valid', 'qed', 'valid_qed'],
                   default='matched_advantage')
    p.add_argument('--eval-every', type=int, default=20, help='分子级 QED/valid 探针周期')
    p.add_argument('--eval-rows', type=int, default=20, help='QED 探针的口袋数')
    p.add_argument('--eval-attempts', type=int, default=10, help='QED 探针每口袋采样数')
    p.add_argument('--min-epochs', type=int, default=40, help='分子级早停前最少 epoch')
    p.add_argument('--ddc-python', type=Path)
    p.add_argument('--ddc-model', type=Path)
    p.add_argument('--no-initial-probe', action='store_true')
    w = p.add_mutually_exclusive_group()
    w.add_argument('--init', type=Path, help='热启动参数，不继承 optimizer、epoch、旧归一化')
    w.add_argument('--resume', type=Path, help='恢复同配置训练，写入新输出目录')
    a = p.parse_args()
    require(min(a.epochs, a.n_critic, a.save_every, a.dev_every) >= 1 and a.batch >= 2 and a.seed >= 0,
            'epoch / batch / seed / 更新周期参数非法')
    rates = [a.projection_lr, a.g_lr, a.d_lr, a.encoder_lr, a.lambda_gp]
    require(np.isfinite(rates).all() and min(rates) >= 0 and a.projection_lr > 0, '学习率或 GP 参数非法')
    if a.early_stop_metric in ('valid', 'qed', 'valid_qed'):
        require(a.ddc_python is not None and a.ddc_model is not None,
                '分子级早停需要 --ddc-python 和 --ddc-model')
    require((a.encoder == 'sup' or a.encoder_init is None) and (a.encoder != 'cached' or not a.encoder_lr)
            and (a.encoder not in ('scratch', 'paper') or a.encoder_lr > 0), 'encoder 配置不匹配')
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    pairs = Pairs(a.work, a.features, real=True)
    train, dev, reps, _ = dev_split(a.work, pairs)
    if a.limit is not None:
        require(2 <= a.limit <= len(train), '--limit 应在 [2,训练行数]')
        train = np.sort(np.random.default_rng(a.seed).choice(train, a.limit, replace=False))
    n_batches = len(make_batches(train, a.batch))
    require(n_batches * a.epochs >= a.n_critic, '预算不足一次 G 更新')
    state = load_trusted(a.resume or a.init) if a.resume or a.init else None
    if a.resume:
        for k in ('work', 'features', 'repo', 'weights', 'device', 'batch', 'limit', 'seed', 'n_critic',
                  'lambda_gp', 'projection_lr', 'g_lr', 'd_lr', 'encoder', 'encoder_lr'):
            require(str(getattr(a, k)) == str(state['args'][k]), f'续训参数 {k} 与 checkpoint 不一致')
        require(a.epochs > state['epoch'], '续训总 epoch 必须大于 checkpoint epoch')
    models = {k: m.to(device) for k, m in load_official(a.repo, weights_dir(a)).items()}
    g, d, cd = (models[k] for k in ('g', 'd', 'cd'))
    if state is not None:
        restore_bodies(models, state)
        if a.encoder == state['args']['encoder']:
            g.condition_MLE.load_state_dict(state['g_projection'])
            cd.condition_MLE.load_state_dict(state['cd_projection'])
    if a.encoder == 'cached':
        encoder, graphs = None, None
        stats = tuple(t.to(device) for t in (state['norm'] if a.resume else cached_stats(pairs, train)))
        # smoke → 全量时统计量变化：精确重参数化首层，保留对同一个原始 Fp 的函数。
        if a.init and state['norm']:
            old_mu, old_sd = (x.to(device) for x in state['norm'])
            mu, sd = stats
            with torch.no_grad():
                for linear in (g.condition_MLE[0], cd.condition_MLE):
                    linear.bias.add_(linear.weight @ ((mu - old_mu) / old_sd))
                    linear.weight.mul_(sd / old_sd)
    else:
        stats, graphs = None, Graphs(a.features, 'train')
        graphs.check(pairs.feat_row[np.r_[train, reps]])
        enc_state = state['encoder'] if state and a.encoder == state['args']['encoder'] else None
        if a.encoder == 'sup' and enc_state is None:
            require(a.encoder_init is not None, '--encoder sup 需要 --encoder-init')
            enc_state = load_trusted(a.encoder_init)
        encoder_class = PaperEncoder if a.encoder == 'paper' else Encoder
        require(not a.resume or enc_state is not None, 'encoder checkpoint 缺权重')
        encoder = encoder_class(enc_state).to(device).requires_grad_(bool(a.encoder_lr))
    set_phase(g, body=bool(a.g_lr), projection=True)
    set_phase(d, body=bool(a.d_lr))
    set_phase(cd, body=bool(a.d_lr), projection=True)
    gp = [{'params': g.condition_MLE.parameters(), 'lr': a.projection_lr}]
    dp = [{'params': cd.condition_MLE.parameters(), 'lr': a.projection_lr}]
    if a.g_lr:
        gp += [{'params': g.model.parameters(), 'lr': a.g_lr}]
    if a.d_lr:
        dp += [{'params': list(d.model.parameters()) + list(cd.model.parameters()), 'lr': a.d_lr}]
    if a.encoder_lr:
        gp += [{'params': encoder.parameters(), 'lr': a.encoder_lr}]
    # Paper MCF has >1B weights; avoid Adam foreach's extra parameter-sized peak allocation.
    opt_g = torch.optim.Adam(gp, betas=(.5, .999), foreach=False if a.encoder == 'paper' else None)
    opt_d = torch.optim.Adam(dp, betas=(.5, .999))
    start = 0
    if a.resume:
        start = state['epoch']
        for opt, saved in zip((opt_g, opt_d), state['optimizers']):
            opt.load_state_dict(saved)
        torch.set_rng_state(state['rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'], device)
    history = tuple(state['bodies']) if state else ()
    del state
    out = new_output(a)
    log = (out / 'train.jsonl').open('x', encoding='utf-8')

    def emit(obj):
        text = json.dumps(obj, ensure_ascii=False, allow_nan=False)
        print(text, flush=True)
        print(text, file=log, flush=True)

    emit({'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
          'train_rows': len(train), 'dev_rows': len(dev), 'batches_per_epoch': n_batches})
    if not a.no_initial_probe:
        emit({'epoch': start, 'dev': dev_probe(g, pairs, dev, reps, stats, encoder, graphs, device, a.seed)})
    step = start * n_batches
    start_time = time.monotonic()
    best_es, bad_es, best_epoch = float('-inf'), 0, start
    for epoch in range(start + 1, a.epochs + 1):
        batches = make_batches(np.random.default_rng([a.seed, epoch]).permutation(train), a.batch)
        ds, gs, ps = [], [], []
        cd_before = cd.condition_MLE.weight.detach().clone()
        g_before = g.condition_MLE[0].weight.detach().clone()
        for b in DataLoader(pairs, batch_sampler=batches, generator=torch.Generator().manual_seed(a.seed + epoch)):
            real = b['real'].to(device)
            # critic 步不更新 G 或 encoder 的 BN，也不把梯度传进 G。
            g.eval()
            if encoder is not None:
                encoder.eval()
            with torch.no_grad():
                fp = condition(b, stats, encoder, graphs, device)
                fake = g(torch.randn_like(real), fp)
            set_phase(d, body=bool(a.d_lr))
            set_phase(cd, body=bool(a.d_lr), projection=True)
            opt_d.zero_grad(set_to_none=True)
            gp_loss = gradient_penalty(d, cd, real, fake, fp)
            dloss = critic(d, cd, fake, fp).mean() - critic(d, cd, real, fp).mean() + a.lambda_gp * gp_loss
            require(torch.isfinite(dloss).item(), f'epoch {epoch} step {step}: critic 损失非有限')
            dloss.backward()
            opt_d.step()  # 含 C_D.condition_MLE：官方 runner 漏掉的更新
            ds.append(dloss.item())
            ps.append(gp_loss.item())
            step += 1
            if step % a.n_critic == 0:
                set_phase(d)
                set_phase(cd)
                set_phase(g, body=bool(a.g_lr), projection=True)
                if encoder is not None:
                    encoder.train(bool(a.encoder_lr))
                opt_g.zero_grad(set_to_none=True)
                # 编码器冻结时复用当前批次 Fp；训练时重新开启图与梯度。
                if a.encoder_lr:
                    fp = condition(b, stats, encoder, graphs, device)
                gloss = -critic(d, cd, g(torch.randn_like(real), fp), fp.detach()).mean()
                require(torch.isfinite(gloss).item(), f'epoch {epoch} step {step}: G 损失非有限')
                gloss.backward()
                opt_g.step()
                gs.append(gloss.item())
        mark = dict(epoch=epoch, step=step, d=float(np.mean(ds)), g=float(np.mean(gs)) if gs else None,
                    gp=float(np.mean(ps)), g_updates=len(gs), cd_updates=len(ds),
                    cd_weight_delta=float((cd.condition_MLE.weight.detach() - cd_before).norm()),
                    g_weight_delta=float((g.condition_MLE[0].weight.detach() - g_before).norm()),
                    wall_seconds=time.monotonic()-start_time)
        if epoch == 1 or epoch == a.epochs or epoch % a.dev_every == 0:
            mark['dev'] = dev_probe(g, pairs, dev, reps, stats, encoder, graphs, device, a.seed)
        emit(mark)
        if epoch == 1 or epoch == a.epochs or epoch % a.save_every == 0:
            checkpoint(out, epoch, a, models, encoder, stats, history, (opt_g, opt_d))
        if a.early_stop_patience and a.early_stop_metric in ('valid', 'qed', 'valid_qed'):
            if epoch >= a.min_epochs and epoch % a.eval_every == 0:
                mm = molecule_probe(g, pairs, reps, stats, encoder, graphs, device, out, epoch, a)
                emit({'mol_eval': mm})
                metric = mm[a.early_stop_metric]
                if metric > best_es + a.early_stop_eps:
                    best_es, bad_es, best_epoch = metric, 0, epoch
                    checkpoint(out, epoch, a, models, encoder, stats, history, (opt_g, opt_d))
                    shutil.copy(out / 'latest.pt', out / 'best.pt')
                    emit({'best': {'epoch': epoch, 'metric': metric, 'name': a.early_stop_metric}})
                else:
                    bad_es += 1
                    if bad_es >= a.early_stop_patience:
                        emit({'early_stop': {'epoch': epoch, 'best_epoch': best_epoch,
                                             'best_metric': best_es, 'bad': bad_es,
                                             'name': a.early_stop_metric}})
                        break
        elif a.early_stop_patience and 'dev' in mark:
            devrec = mark['dev']
            metric = devrec['matched_advantage'] if a.early_stop_metric == 'matched_advantage' else -devrec['matched_l2']
            if metric > best_es + a.early_stop_eps:
                best_es, bad_es, best_epoch = metric, 0, epoch
                checkpoint(out, epoch, a, models, encoder, stats, history, (opt_g, opt_d))
                shutil.copy(out / 'latest.pt', out / 'best.pt')
                emit({'best': {'epoch': epoch, 'metric': metric, 'name': a.early_stop_metric}})
            else:
                bad_es += 1
                if bad_es >= a.early_stop_patience:
                    emit({'early_stop': {'epoch': epoch, 'best_epoch': best_epoch,
                                         'best_metric': best_es, 'bad': bad_es,
                                         'name': a.early_stop_metric}})
                    break
    log.close()


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError) as exc:
        raise SystemExit(f'BLOCKED: {exc}') from exc
