"""Compare trajectory-outcome runs (full / option / nofp / pocket)."""
import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', required=True, help='name=metrics.json')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    runs = {}
    for spec in args.run:
        name, path = spec.split('=', 1)
        d = json.loads(Path(path).read_text(encoding='utf-8'))
        runs[name] = d
    print(f'{"run":10s} {"val_auc":>8s} {"val_pair":>8s} {"val_top1":>9s} {"tau":>6s} '
          f'{"test_auc":>9s} {"test_pair":>9s} {"test_top1":>10s} {"test_gate":>10s} '
          f'{"coverage":>8s} {"oracle":>7s}')
    for name, d in runs.items():
        v, t = d['val'], d['test']
        g = d.get('test_at_val_tau') or {}
        print(f'{name:10s} {v["auc_hold_fail"]:8.3f} {v["pair_acc"]:8.3f} '
              f'{v["top1"]["delta"]:+9.3f} {d["val_tau"]["tau"]:6.2f} '
              f'{t["auc_hold_fail"]:9.3f} {t["pair_acc"]:9.3f} '
              f'{t["top1"]["delta"]:+10.3f} {(g.get("delta") if g else float("nan")):+10.3f} '
              f'{(g.get("coverage") if g else float("nan")):8.3f} {t["oracle_joint"]:7.3f}')
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(runs, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', args.out)


if __name__ == '__main__':
    main()
