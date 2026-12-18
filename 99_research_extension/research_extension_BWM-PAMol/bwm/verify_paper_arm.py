"""Read-only verification of the dated run's evaluator outputs."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog('rdApp.*')
METRICS = ('validity', 'qed', 'sa_norm', 'logp', 'lipinski', 'diversity')
VARIANTS = ('s0_best', 's0_last', 's1_final', 's2_best', 's0_es', 's1_best')
ARMS = ('uniform1', 'uniform4', 'uniform6', 'uniform8', 'first0_6', 'fix0_6', 'random6')


def verify_arm(directory):
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    meta = json.loads((directory / 'arm_metadata.json').read_text(encoding='utf-8'))
    n_rows, n_attempts = (1, 5) if meta['smoke'] else (47, 100)
    n_total = n_rows * n_attempts
    assert (summary['n_rows'], summary['n_starts']) == (n_rows, n_total)
    policy = meta['policy']
    branch = 'random' if policy == 'uniform-fixed' else policy
    assert summary['branch_counts'][branch] == sum(summary['branch_counts'].values()) == n_total
    if policy == 'uniform-fixed':
        assert sum(meta['option_counts']) == n_total
    results = {}
    for tag in ('hold', 'v2'):
        grouped = defaultdict(list)
        n_valid = 0
        with (directory / f'molecules_{tag}.csv').open(newline='', encoding='utf-8') as src:
            for i, record in enumerate(csv.DictReader(src)):
                assert int(record['idx']) == i and int(record['row']) == i // n_attempts
                grouped[int(record['row'])].append(record)
        assert Counter({row: len(records) for row, records in grouped.items()}) == {i: n_attempts for i in range(n_rows)}
        by_metric = {metric: [] for metric in METRICS}
        for row, records in grouped.items():
            reported_row = summary[f'{tag}_rows'][row]
            assert all(record['key'] == reported_row['key'] for record in records)
            valid = [record for record in records if record['valid'] == 'True']
            assert all(r['valid'] in ('True', 'False') for r in records)
            assert reported_row['row'] == row and reported_row['valid'] == len(valid)
            n_valid += len(valid)
            by_metric['validity'].append(len(valid) / n_attempts)
            for name in ('qed', 'sa_norm', 'logp', 'lipinski'):
                nums = [float(r['sa' if name == 'sa_norm' else name]) for r in valid
                        if r['sa' if name == 'sa_norm' else name]]
                nums = [(10 - val) / 9 for val in nums] if name == 'sa_norm' else nums
                if nums:
                    by_metric[name].append(mean(nums))
            fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(r['smiles']), 2, nBits=1024)
                   for r in valid]
            n = len(fps)
            mean_sim = (sum(sum(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])) for i in range(1, n))
                        / (n * (n - 1) / 2)) if n >= 2 else 1.0
            by_metric['diversity'].append(1 - mean_sim)
        agg = summary[tag]
        assert agg['n_rows'] == n_rows and agg['n_molecules'] == n_total and agg['n_valid'] == n_valid
        for name, nums in by_metric.items():
            assert nums and math.isclose(agg[name], mean(nums), rel_tol=0, abs_tol=1e-10), (tag, name, agg[name], nums)
        results[tag] = {**{k: agg[k] for k in METRICS}, 'n_valid': n_valid}
    files = ('summary.json', 'molecules_hold.csv', 'molecules_v2.csv', 'arm_metadata.json')
    hashes = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in files}
    return {'metrics': results, 'sha256': hashes, 'args': summary['args'], 'metadata': meta}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    root = args.root
    verified, missing, errors = {}, [], {}
    for relative in ['smoke_s0'] + [f'full/{v}/{a}' for v in VARIANTS for a in ARMS]:
        d = root / relative
        if relative != 'smoke_s0':
            status = d.with_suffix('.exit')
            if not status.is_file():
                missing.append(relative)
                continue
            code = status.read_text().split()[0]
            if code != '0':
                errors[relative] = f'evaluation exit code {code}'
                continue
        try:
            verified[relative] = verify_arm(d)
        except Exception as exc:
            errors[relative] = repr(exc)
    print(json.dumps({'verified': verified, 'pending': missing, 'errors': errors}, indent=1))


if __name__ == '__main__':
    main()
