"""Train a retrieval-initialized CFM refiner and option behavior policy."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .config import choose_device, load_config, seed_all
from .data import OfficialData
from .model import EMA, HOLD, PCAState, build_models, load_generator


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def make_rng(device, seed, stream, index=0):
    # Separate train noise, calibration, validation, and each eval stream.
    derived = int(np.random.SeedSequence([seed, stream, index]).generate_state(1, dtype=np.uint64)[0])
    return torch.Generator(device=device).manual_seed(derived)


def masked_logits(logits, active):
    return logits.masked_fill(~active, -torch.inf)


def batch_tensors(data, reenc, pairs, indices, norm, device, r_all=None):
    t, d = pairs['target_row'][indices], pairs['donor_row'][indices]
    h1 = np.asarray(reenc[data.feat_row['train'][t]], dtype=np.float32)
    fp = (data.pocket['train'][t] - norm['pocket_mean']) / norm['pocket_std']
    c = np.asarray(data.cstar[d], dtype=np.float32)
    r = np.zeros((len(t), 11), dtype=np.float32) if r_all is None else np.asarray(r_all[t], np.float32)
    return tuple(torch.as_tensor(a, device=device) for a in (h1, fp, c, pairs['option'][indices], r))


@torch.no_grad()
def get_xy(g, pca, c, h1, rng):
    z = torch.randn(c.shape, generator=rng, device=c.device, dtype=c.dtype)
    h0 = g(torch.cat((z, c), dim=1))
    return pca.project(h0), pca.project(h1)


def endpoint_mmd(x, y):
    d2 = torch.cdist(torch.cat((x, y)).float(), torch.cat((x, y)).float()).square()
    tri = torch.triu_indices(len(d2), len(d2), 1, device=x.device)
    bandwidth = d2.detach()[tri[0], tri[1]].median().clamp_min(1e-6)
    k = (-d2 / bandwidth).exp()
    n = len(x)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


def losses(models, x0, x1, fp, option, u, pca, active, cfg, q99, r=None):
    v = x1 - x0
    xt = x0 + u[:, None] * v
    rr = r if getattr(models['refiner'], 'posterior', None) is not None else None
    pred = models['refiner'](xt, x0, fp, option, u, r=rr).float()
    cfm = ((pred - v) / pca.scale).square().mean()
    logits = masked_logits(models['policy'](x0, fp).float(), active)
    ce = F.cross_entropy(logits, option)
    loss = cfm + cfg['option_weight'] * ce
    rec = {'cfm': cfm, 'option_ce': ce, 'option_accuracy': (logits.argmax(dim=-1) == option).float().mean()}
    if q99 is not None:
        # One Euler substep from x0, at sampled displacement horizon u.
        from_start = models['refiner'](x0, x0, fp, option, torch.zeros_like(u), r=rr).float()
        # The PCA basis is orthonormal: ||P^T d||_2 == ||d||_2.
        displacement = (u[:, None] * from_start).norm(dim=1)
        hinge = (displacement - q99).relu().mean()
        loss = loss + cfg['hinge_weight'] * hinge
        rec.update(hinge=hinge, hinge_hit_rate=(displacement > q99).float().mean())
    if cfg['mmd_weight'] and len(x0) >= cfg['mmd_min_batch']:
        endpoint = xt + (1 - u[:, None]) * pred
        mmd = endpoint_mmd(endpoint, x1)
        loss = loss + cfg['mmd_weight'] * mmd
        rec['endpoint_mmd'] = mmd
    rec['loss'] = loss
    return loss, rec


@torch.no_grad()
def q99_displacement(data, reenc, pairs, norm, g, pca, batch, seed, device, quantile=0.99):
    rng = make_rng(device, seed, 7)
    values = []
    for i in range(0, len(pairs['option']), batch):
        h1, _, c, _, _ = batch_tensors(data, reenc, pairs, slice(i, i + batch), norm, device)
        x0, x1 = get_xy(g, pca, c, h1, rng)
        values.append((x1 - x0).norm(dim=1).cpu().numpy())
    return float(np.quantile(np.concatenate(values), quantile))


@torch.no_grad()
def validate(models, data, reenc, pairs, norm, g, pca, active, batch, seed, device, r_all=None):
    models.eval()
    rng = make_rng(device, seed, 8)
    totals = np.zeros(3)
    n = len(pairs['option'])
    for i in range(0, n, batch):
        h1, fp, c, option, r = batch_tensors(data, reenc, pairs, slice(i, i + batch), norm, device, r_all)
        x0, x1 = get_xy(g, pca, c, h1, rng)
        u = torch.rand(len(c), device=device, generator=rng)
        v = x1 - x0
        pred = models['refiner'](x0 + u[:, None] * v, x0, fp, option, u,
                                 r=(r if getattr(models['refiner'], 'posterior', None) is not None else None))
        logits = masked_logits(models['policy'](x0, fp), active)
        totals += len(c) * np.array([((pred - v) / pca.scale).square().mean().item(),
                                    F.cross_entropy(logits, option).item(),
                                    (logits.argmax(-1) == option).float().mean().item()])
    models.train()
    return dict(zip(('val_cfm', 'val_option_ce', 'val_option_accuracy'), (totals / n).tolist()))


def atomic_save(ckpt, path):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(ckpt, tmp)
    tmp.replace(path)


def fingerprint(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--resume', help='Resume a trusted .pt checkpoint, normally *_last.pt')
    parser.add_argument('--stop-after', type=int, help='Checkpoint and pause at this step without changing the LR schedule')
    parser.add_argument('--tag', default='', help='Checkpoint/log suffix, e.g. _film')
    args = parser.parse_args(argv)
    start = time.perf_counter()
    cfg = load_config(args.config)
    seed = cfg.get('seed', 0) if args.seed is None else args.seed
    seed_all(seed, cpu_threads=cfg.get('cpu_threads'))
    device = choose_device(cfg)
    tc = cfg['train']
    print(json.dumps({'config': cfg, 'device': str(device), 'seed': seed}, indent=2), flush=True)
    total, batch = int(tc['steps']), int(tc['batch_size'])
    patience = int(tc.get('early_stop_patience', 0))
    warmup = int(tc['warmup_steps'])
    stop = total if args.stop_after is None else args.stop_after
    if not 1 <= stop <= total:
        parser.error('--stop-after must be within the configured training schedule')
    if min(total, batch, tc['validate_every'], tc['log_every']) < 1 or warmup < 0:
        raise ValueError('Invalid train step/batch/interval/warmup configuration')
    use_amp = bool(tc['amp'] and device.type == 'cuda')
    if tc['amp'] and not use_amp:
        print('AMP requested but not enabled on a non-CUDA device', flush=True)
    paths = cfg['paths']
    prep = Path(paths['prepared'])
    meta = json.loads((prep / 'prepare_meta.json').read_text(encoding='utf-8'))
    for key in ('retrieval', 'pairs', 'pca'):
        if cfg[key] != meta['config'][key]:
            raise ValueError(f'Config {key} changed; rerun prepare_phase1')
    for key in ('k', 'min_count'):
        if cfg['options'][key] != meta['config']['options'][key]:
            raise ValueError('Options clustering changed; rerun prepare_phase1')
    norm, pca_values = load_npz(prep / 'norm.npz'), load_npz(prep / 'pca.npz')
    options = json.loads((prep / 'options.json').read_text(encoding='utf-8'))
    signatures = fingerprint([prep / name for name in ('norm.npz', 'pca.npz', 'options.json',
                                                       'pairs_train.npz', 'pairs_dev.npz')])
    generator_signature = fingerprint([Path(paths['generator'])])
    pairs, dev = [load_npz(prep / f'pairs_{s}.npz') for s in ('train', 'dev')]
    n = len(pairs['option'])
    data = OfficialData(cfg)
    reenc, clean = data.clean_latents()
    r_all = np.zeros((len(data.rows['train']), 11), dtype=np.float32)
    rpath = Path(paths['data_root']) / 'phase2' / 'r_mean.npz'
    if rpath.is_file():
        rd = np.load(rpath, allow_pickle=False)
        rmap = {str(k): v for k, v in zip(rd['keys'], rd['r'])}
        gm = rd['global_mean'] if 'global_mean' in rd.files else np.zeros(11, np.float32)
        r_all = np.stack([rmap.get(str(k), gm) for k in data.rows['train']['key']]).astype(np.float32)
    for table, rows in ((pairs, data.train_pairs), (dev, data.dev_pairs)):
        target, donor, label = (table[key] for key in ('target_row', 'donor_row', 'option'))
        if (not len(target) or not np.isin(target, rows).all() or not clean[target].all()
                or not np.isin(donor, data.train_pairs).all() or not np.isin(label, options['active']).all()
                or np.any(data.rows['train']['key'].to_numpy()[target] == data.rows['train']['key'].to_numpy()[donor])):
            raise ValueError('Invalid prepared pair rows, cross-pocket condition, or option labels')
    g = load_generator(paths['generator'], device)
    pca = PCAState(pca_values, cfg['pca']['scale_floor']).to(device)
    models = build_models(len(pca.components), cfg['model']).to(device)
    parameter_counts = {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}
    parameter_counts['total_trainable'] = sum(parameter_counts.values())
    print(json.dumps({'parameters': parameter_counts, 'train': meta['train'], 'dev': meta['dev'],
                      'option_counts': options['counts']}), flush=True)
    active = torch.as_tensor(np.isin(np.arange(HOLD), options['active']), device=device)
    ema = EMA(models, tc['ema_decay'])
    optimizer = torch.optim.AdamW(models.parameters(), lr=tc['lr'], weight_decay=tc['weight_decay'])
    def lr_factor(s):
        if s < warmup:
            return (s + 1) / warmup
        return .5 * (1 + math.cos(math.pi * min(1., (s - warmup) / max(total - warmup, 1))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    out, logs = (Path(paths[x]) for x in ('checkpoints', 'logs'))
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    label = f'refiner_s{seed}{args.tag}'
    step0, best, q99 = 0, float('inf'), None
    bad_val = 0
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu')
        if (ck['seed'] != seed or ck['prepared_fingerprint'] != signatures
                or ck['generator_fingerprint'] != generator_signature or ck['amp'] != use_amp
                or any(ck['config'][key] != cfg[key] for key in ('train', 'model', 'pca', 'retrieval'))):
            raise ValueError('Resume requires identical seed, AMP, train/model/PCA/retrieval config, and prepared/generator assets')
        if ck['device_type'] != device.type:
            raise ValueError('Resume requires the same device type for deterministic batch noise')
        models.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler'])
        ema.load(ck['ema'])
        step0, best, q99 = ck['step'], ck['best_val_cfm'], ck['displacement_q99']
        print(f'Resuming at step {step0} of {total}', flush=True)
    elif tc['hinge_weight']:
        q99 = q99_displacement(data, reenc, pairs, norm, g, pca, batch, seed, device,
                               float(tc.get('hinge_quantile', .99)))
        print(f'Train displacement P99: {q99:.6g}', flush=True)
    steps_in_epoch = math.ceil(n / batch)
    last_epoch = None
    with (logs / f'{label}.jsonl').open('a' if args.resume else 'w', encoding='utf-8') as log:
        for step in range(step0 + 1, stop + 1):
            epoch, offset = divmod(step - 1, steps_in_epoch)
            if epoch != last_epoch:
                order = np.random.default_rng(np.random.SeedSequence([seed, epoch, 11])).permutation(n)
                last_epoch = epoch
            ids = order[offset * batch:(offset + 1) * batch]
            h1, fp, c, option, r = batch_tensors(data, reenc, pairs, ids, norm, device, r_all)
            rng = make_rng(device, seed, 9, step)
            x0, x1 = get_xy(g, pca, c, h1, rng)
            u = torch.rand(len(c), device=device, generator=rng)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss, terms = losses(models, x0, x1, fp, option, u, pca, active, tc, q99, r=r)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite training loss at step {step}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad = torch.nn.utils.clip_grad_norm_(models.parameters(), tc['grad_clip'], error_if_nonfinite=not use_amp)
            pre_scale = scaler.get_scale()
            lr = optimizer.param_groups[0]['lr']
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= pre_scale:
                scheduler.step()
                ema.update()
            rec = dict(step=step, epoch=epoch + 1, lr=lr, grad_norm=float(grad) if grad.isfinite() else None,
                       seconds=time.perf_counter() - start)
            rec.update({k: float(v.detach()) for k, v in terms.items()})
            do_val = step % tc['validate_every'] == 0 or step == total
            if do_val:
                with ema.applied():
                    rec.update(validate(models, data, reenc, dev, norm, g, pca, active, batch, seed, device, r_all))
                improved = rec['val_cfm'] < best
                if improved:
                    best = rec['val_cfm']
                    bad_val = 0
                else:
                    bad_val += 1
            if do_val or step == stop:
                ck = dict(model=models.state_dict(), ema=ema.shadow, seed=seed, step=step, epoch=epoch + 1,
                          optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                          config=cfg, norm={k: torch.from_numpy(v) for k, v in norm.items()},
                          pca={k: torch.from_numpy(v) for k, v in pca_values.items()}, options=options,
                          args=vars(args), best_val_cfm=best, displacement_q99=q99, amp=use_amp,
                          device_type=device.type, prepared_fingerprint=signatures,
                          generator_fingerprint=generator_signature, parameter_counts=parameter_counts)
                if do_val and improved:
                    atomic_save(ck, out / f'{label}.pt')
                atomic_save(ck, out / f'{label}_last.pt')
            if do_val or step in (1, stop) or step % tc['log_every'] == 0:
                line = json.dumps(rec, allow_nan=False)
                print(line, flush=True)
                log.write(line + '\n')
                log.flush()
            if patience and bad_val >= patience:
                print(f'Early stop at step {step}: val_cfm no improvement for {bad_val} validations', flush=True)
                break
    print(f'Done; best EMA validation CFM={best:.6g}; elapsed={time.perf_counter() - start:.2f}s', flush=True)


if __name__ == '__main__':
    main()
