"""Score a selected-molecules CSV with the paper's docking-independent metrics.

Reads a molecules CSV with columns row, key, smiles (SMILES string) and writes
summary.json with validity / QED / SA(norm) / LogP / Lipinski / Diversity, plus
a `valid_smiles.csv` used to build the QVina docking manifest.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from .metrics import diversity, molecule_table

RDLogger.DisableLog('rdApp.*')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--molecules', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--known', default=None, help='optional CSV of known train SMILES')
    args = ap.parse_args(argv)
    df = pd.read_csv(args.molecules, keep_default_na=False)
    if 'smiles' not in df.columns:
        raise ValueError('molecules CSV needs a smiles column')
    known = set()
    if args.known:
        known = set(pd.read_csv(args.known, keep_default_na=False)['smiles'])
    decoded = pd.DataFrame({'idx': np.arange(len(df)), 'smiles': df['smiles'].astype(str)})
    table, fps = molecule_table(decoded, known)
    table['row'] = df['row'].to_numpy()
    table['key'] = df['key'].to_numpy()
    valid = table['valid'].astype(bool)

    rows = []
    for row, g in table.groupby('row', sort=True):
        gv = g[g['valid'].astype(bool)]
        mols = [Chem.MolFromSmiles(s) for s in gv['canonical'] if s]
        mols = [m for m in mols if m is not None]
        rows.append(dict(
            row=int(row), key=str(g['key'].iloc[0]), n=len(g), valid=int(g['valid'].sum()),
            validity=float(g['valid'].mean()),
            qed=float(np.nanmean(gv['qed'])) if len(gv) else None,
            sa_raw=float(np.nanmean(gv['sa'])) if len(gv) else None,
            sa_norm=float(np.nanmean((10 - gv['sa']) / 9)) if len(gv) else None,
            logp=float(np.nanmean(gv['logp'])) if len(gv) else None,
            lipinski=float(np.nanmean(gv['lipinski'])) if len(gv) else None,
            ha=float(np.nanmean(gv['ha'])) if len(gv) else None,
            diversity=diversity([fps[int(i)] for i in gv['idx']]) if len(gv) > 1 else None))
    per = pd.DataFrame(rows)
    agg = {}
    for c in ('validity', 'qed', 'sa_norm', 'sa_raw', 'logp', 'lipinski', 'ha', 'diversity'):
        agg[c] = float(np.nanmean(per[c].to_numpy(dtype=float)))
    agg.update(n_rows=len(per), n_molecules=int(len(table)), n_valid=int(valid.sum()),
               unique=int(table[valid]['canonical'].nunique()))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / 'per_row.csv', index=False)
    valid_tab = table[valid].copy()
    valid_tab['uid'] = valid_tab['smiles'].map(lambda s: hashlib.md5(str(s).encode()).hexdigest()[:12])
    valid_tab[['row', 'key', 'smiles', 'uid', 'qed', 'logp', 'ha']].to_csv(out / 'valid_smiles.csv', index=False)
    (out / 'summary.json').write_text(json.dumps(agg, indent=1))
    print(json.dumps(agg, indent=1))


if __name__ == '__main__':
    main()
