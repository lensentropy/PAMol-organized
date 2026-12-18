"""官方 G 条件采样、现有 DDC 解码、固定尝试次数的非对接评测。"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


CODE = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(f'BLOCKED: {message}')


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def generate(a):
    import torch
    from torch.utils.data import DataLoader
    from data_adapter import Pairs, dev_split
    from encoder import Encoder, Graphs
    from encoder_paper import PaperEncoder
    from model_official import load_official
    from train_condition import condition, load_trusted, new_output, restore_bodies, weights_dir

    require(all((a.repo, a.work, a.features, a.checkpoint)), '采样需要 --repo/--work/--features/--checkpoint')
    require(a.seed >= 0 and a.attempts > 0 and (a.rows is None or a.rows > 0), '采样预算/seed 非法')
    require(np.isfinite(a.z_std) and a.z_std >= 0, '--z-std 必须有限且非负')
    require(a.split == 'dev' or (a.probe is None and not a.random_projection and a.rows is None
                                and a.attempts == 100 and a.z_std == 1),
            'test 仅锁定配置的 47×100；改变采样参数或诊断只走 dev')
    lane = 'train' if a.split == 'dev' else 'test'
    pairs = Pairs(a.work, a.features, lane)
    if lane == 'train':
        _, _, rows, _ = dev_split(a.work, pairs)
    else:
        rows = np.arange(len(pairs))
        split = json.loads((a.work / 'dev_split' / 'dev_split.json').read_text(encoding='utf-8'))
        require(set(pairs.keys) == set(split['official_test_pockets']) and len(set(pairs.keys)) == 46,
                '47 行官方 test 与 v1 锁定口袋不一致')
    require(a.rows is None or a.rows <= len(rows), '--rows 超过可用行数')
    rows = rows[:a.rows]
    device = torch.device(a.device)
    state = load_trusted(a.checkpoint)
    encoder_name = state['args']['encoder']
    require(a.encoder is None or a.encoder == encoder_name, '--encoder 与 checkpoint 不一致')
    require((state['encoder'] is None) == (encoder_name == 'cached'), 'checkpoint 的 encoder 权重不匹配')
    a.encoder = encoder_name  # Record the effective architecture in sampling.json.
    torch.manual_seed(state['args']['seed'])  # 随机投影对照与训练初始 G 一致
    models = load_official(a.repo, weights_dir(a), ('g',))
    g = models['g']
    restore_bodies(models, state)
    if not a.random_projection:
        g.condition_MLE.load_state_dict(state['g_projection'], strict=True)
    g = g.to(device).eval()
    if state['encoder'] is None:
        stats, encoder, graphs = tuple(t.to(device) for t in state['norm']), None, None
    else:
        encoder_class = PaperEncoder if encoder_name == 'paper' else Encoder
        stats, encoder, graphs = None, encoder_class(state['encoder']).to(device).eval(), Graphs(a.features, lane)
        graphs.check(pairs.feat_row[rows])
    scales = [1.] + ([0., .5, 2.] if a.probe == 'scale' else [])
    rng = torch.Generator(device=device).manual_seed(a.seed)
    parts, meta, diagnostics = [], [], []
    with torch.inference_mode():
        batches = DataLoader(pairs, batch_sampler=[rows[i:i+8].tolist() for i in range(0, len(rows), 8)])
        fps = torch.cat([condition(b, stats, encoder, graphs, device) for b in batches])
        # probe 固定同一组 z 跨口袋、跨条件倍率；正式评测每行独立 z。
        shared = torch.randn((a.attempts, 512), device=device, generator=rng) * a.z_std if a.probe else None
        probe_outputs = {s: [] for s in scales}
        for row, fp in zip(rows, fps):
            z = shared if shared is not None else torch.randn((a.attempts, 512), device=device, generator=rng) * a.z_std
            c = g.condition_MLE(fp[None])
            for scale in scales:
                x = g.model(torch.cat((z, (c * scale).expand(len(z), -1)), dim=1))
                require(torch.isfinite(x).all().item(), f'输出 latent 非有限，row={row}, scale={scale}')
                if a.probe:
                    probe_outputs[scale].append(x)
                parts.append(x.cpu().numpy())
                start = len(meta)
                name = 'matched' if scale == 1 else f'projection_x{scale:g}'
                meta.extend((start+j, int(row), str(pairs.keys[row]), j, name) for j in range(len(x)))
        if a.probe:
            all_x = {scale: torch.stack(xs) for scale, xs in probe_outputs.items()}
            for scale, x in all_x.items():
                diagnostics.append({'projection_scale': scale, 'norm_p10_p50_p90': x.norm(dim=-1).flatten().quantile(
                    torch.tensor([.1, .5, .9], device=device)).tolist(),
                    'fixed_z_condition_rms': float(x.var(dim=0, unbiased=False).mean().sqrt()),
                    'same_condition_noise_rms': float(x.var(dim=1, unbiased=False).mean().sqrt()),
                    'delta_from_matched_rms': float((x - all_x[1.]).square().mean().sqrt())})
    out = new_output(a)
    np.save(out / 'latents.npy', np.concatenate(parts))
    with (out / 'attempts.csv').open('x', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(('idx', 'row', 'key', 'sample', 'arm'))
        w.writerows(meta)
    dump(out / 'sampling.json', {'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                                 'epoch': state['epoch'], 'rows': len(rows), 'total_attempts': len(meta),
                                 'probe': diagnostics})


def saved_sampling(a):
    saved = json.loads((a.out / 'sampling.json').read_text(encoding='utf-8'))
    inputs = [a.repo] + [saved['config'][key] for key in ('repo', 'work', 'features', 'weights')]
    require(not any(a.out.resolve().is_relative_to(Path(p).resolve()) for p in inputs if p),
            '解码/评测输出不能写入上游或输入目录')
    return saved


def decode(a):
    saved = saved_sampling(a)
    require(all((a.ddc_python, a.ddc_model, a.repo)), '解码需要 --ddc-python/--ddc-model/--repo')
    require(np.load(a.out / 'latents.npy', mmap_mode='r', allow_pickle=False).shape
            == (saved['total_attempts'], 512), '生成 latent 形状和 sampling.json 不一致')
    require(not (a.out / 'decoded.csv').exists(), '拒绝覆盖 decoded.csv')
    cmd = [a.ddc_python, CODE / 'bwm' / 'decode_ddc.py', '--latents', a.out / 'latents.npy',
           '--out', a.out / 'decoded.csv', '--repo', a.repo, '--model', a.ddc_model,
           '--device', 'cpu', '--temp', '0', '--seed', str(a.seed)]
    subprocess.run([str(x) for x in cmd], check=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})


def metrics(a):
    import pandas as pd
    sys.path.insert(0, str(CODE))
    from bwm.metrics import diversity, molecule_table

    out = a.out
    saved = saved_sampling(a)
    require(not any((out / f).exists() for f in ('summary.json', 'molecules.csv', 'per_row.csv')), '拒绝覆盖评测产物')
    attempts, decoded = (pd.read_csv(out / f, keep_default_na=False) for f in ('attempts.csv', 'decoded.csv'))
    require(len(attempts) == saved['total_attempts'] and np.array_equal(attempts.idx, np.arange(len(attempts)))
            and np.array_equal(decoded.idx, attempts.idx), '解码输出缺行、重复或行序不符')
    joined = attempts.merge(decoded, on='idx', sort=False, validate='one_to_one')
    table, fps = molecule_table(joined, set())
    require(np.array_equal(table.valid.to_numpy(dtype=int), decoded.valid.to_numpy(dtype=int)),
            'RDKit validity 与 DDC subprocess 不一致')
    require(table.loc[table.valid, 'sa'].notna().all(), '缺 RDKit SA_Score fragment 数据')
    table = table.drop(columns='novel')
    table['sa_norm'] = (10 - table.sa) / 9
    prop = ('qed', 'sa_norm', 'logp', 'lipinski')
    records = []
    for (arm, row, key), data in table.groupby(['arm', 'row', 'key'], sort=False):
        valid = data[data.valid]
        div = diversity([fps[int(i)] for i in valid.idx])
        records.append(dict(arm=arm, row=int(row), key=key, n=len(data), n_valid=len(valid),
                            validity=len(valid)/len(data), diversity=0. if div is None else div,
                            **{k: float(valid[k].mean()) if len(valid) else None for k in prop}))
    per_row = pd.DataFrame(records)
    summary = {}
    for arm, group in per_row.groupby('arm', sort=False):
        sub = table[table.arm == arm]
        summary[arm] = dict(rows=len(group), n_attempts=int(group.n.sum()), n_valid=int(group.n_valid.sum()),
                            rows_with_valid=int((group.n_valid > 0).sum()),
                            qed_per_attempt=float(sub.qed.sum() / len(sub)),
                            **{k: float(group[k].mean()) if group[k].notna().any() else None
                               for k in ('validity', 'diversity', *prop)})
    table.to_csv(out / 'molecules.csv', index=False)
    per_row.to_csv(out / 'per_row.csv', index=False)
    dump(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['all', 'generate', 'decode', 'metrics'], default='all')
    p.add_argument('--out', required=True, type=Path)
    for name in ('repo', 'weights', 'work', 'features', 'checkpoint', 'ddc-python', 'ddc-model'):
        p.add_argument('--' + name, type=Path)
    p.add_argument('--encoder', choices=['cached', 'sup', 'scratch', 'paper'], help='缺省使用 checkpoint 中的类型')
    p.add_argument('--split', choices=['dev', 'test'], default='dev')
    p.add_argument('--device', default='cuda')
    p.add_argument('--rows', type=int, help='只在 dev 上缩小预算')
    p.add_argument('--attempts', type=int, default=100)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--z-std', type=float, default=1.)
    p.add_argument('--probe', choices=['scale'], help='固定 z 扫口袋及投影倍率 0/0.5/1/2，只在 dev')
    p.add_argument('--random-projection', action='store_true', help='随机 condition_MLE 对照，只在 dev')
    args = p.parse_args()
    if args.stage in ('all', 'generate'):
        generate(args)
    if args.stage in ('all', 'decode'):
        decode(args)
    if args.stage in ('all', 'metrics'):
        metrics(args)


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'BLOCKED: {exc}') from exc
