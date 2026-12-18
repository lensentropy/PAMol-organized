"""Official row indexing and train-only pocket retrieval."""
import json
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Crippen, QED, rdMolDescriptors

PROP_NAMES = ['ha', 'logp', 'qed', 'rings', 'tpsa']


def describe(mol):
    return [mol.GetNumHeavyAtoms(), Crippen.MolLogP(mol), QED.qed(mol),
            rdMolDescriptors.CalcNumRings(mol), rdMolDescriptors.CalcTPSA(mol)]


def pocket_key(value):
    # Official paths are relative to the CrossDocked root; key is the first directory.
    p = PurePosixPath(value.strip().replace('\\', '/'))
    if p.is_absolute() or len(p.parts) < 2 or p.parts[0] == '..':
        raise ValueError(f'Expected a relative CrossDocked pocket path: {value!r}')
    return p.parts[0]


def read_rows(root, split):
    rows = pd.read_csv(root / 'official_space' / f'{split}_rows.csv', keep_default_na=False)
    if not np.array_equal(rows['row'], np.arange(len(rows))):
        raise ValueError(f'{split} rows must be in official 0-based order')
    rows['key'] = rows['pdb_path'].map(pocket_key)
    return rows


def property_table(rows, path):
    if path.exists():
        cached = pd.read_csv(path, keep_default_na=False)
        if (cached['row'].equals(rows['row']) and cached['smiles'].equals(rows['smiles'])
                and set(PROP_NAMES + ['canonical']).issubset(cached.columns)):
            cached[PROP_NAMES] = cached[PROP_NAMES].apply(pd.to_numeric, errors='coerce')
            return cached
    records = {}
    with rdBase.BlockLogs():
        for s in rows['smiles'].unique():
            mol = Chem.MolFromSmiles(s) if s else None
            records[s] = ([Chem.MolToSmiles(mol)] + describe(mol) if mol is not None
                          else [''] + [np.nan] * len(PROP_NAMES))
    result = pd.concat([rows[['row', 'smiles']], pd.DataFrame(
        [records[s] for s in rows['smiles']], columns=['canonical'] + PROP_NAMES)], axis=1)
    result.to_csv(path, index=False)
    return result


def matrix(path, width):
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    if a.ndim == 3 and a.shape[1] == 1:
        a = a[:, 0, :]
    if a.ndim != 2 or a.shape[1] != width:
        raise ValueError(f'{path}: expected an (N,{width}) matrix, got {a.shape}')
    return a


def groups(keys, indices=None):
    result = {}
    for i in range(len(keys)) if indices is None else sorted(indices):
        result.setdefault(keys[i], []).append(int(i))
    return result


def stats(x):
    mean, std = x.mean(axis=0, dtype=np.float64), x.std(axis=0, dtype=np.float64)
    return mean.astype(np.float32), np.where(std < 1e-6, 1, std).astype(np.float32)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


class OfficialData:
    def __init__(self, cfg, include_test=False):
        self.root = root = Path(cfg['paths']['data_root'])
        self.rows, self.pocket, self.feat_row, self.usable = {}, {}, {}, {}
        for split in (('train', 'test') if include_test else ('train',)):
            rows = self.rows[split] = read_rows(root, split)
            with np.load(root / 'adapter_data' / f'{split}.npz', allow_pickle=False) as src:
                self.pocket[split] = pocket = src['pocket'].astype(np.float32, copy=False)
                self.feat_row[split] = feat = src['feat_row']
                valid, matched = src['valid'], src['matched']
            n = len(rows)
            if (pocket.shape != (n, 768) or feat.shape != (n,) or not np.issubdtype(feat.dtype, np.integer)
                    or valid.shape != (n,) or matched.shape != (n,)):
                raise ValueError(f'Bad adapter shapes for {split}')
            self.usable[split] = (valid.astype(bool) & matched.astype(bool) & (feat >= 0)
                                  & np.isfinite(pocket).all(axis=1))
        n = len(self.rows['train'])
        self.paper_protocol = bool(cfg.get('paper_protocol', False))
        self.split_dir = str(cfg['paths'].get('split_dir', 'dev_split'))
        split_root = root / self.split_dir
        self.split = json.loads((split_root / 'dev_split.json').read_text(encoding='utf-8'))
        for name in ('train_pairs', 'dev_pairs'):
            path = split_root / f'{name}.npy'
            ids = np.load(path, allow_pickle=False) if path.exists() else np.asarray(self.split[name])
            if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or not len(ids)
                    or ids.min() < 0 or ids.max() >= n or len(np.unique(ids)) != len(ids)):
                raise ValueError(f'Invalid indices for {name}')
            if name in self.split and not np.array_equal(np.sort(ids), np.sort(self.split[name])):
                raise ValueError(f'{name}.npy and dev_split.json disagree')
            setattr(self, name, np.sort(ids))
        self.locked_pairs = None
        locked_path = split_root / 'locked_pairs.npy'
        if locked_path.is_file():
            locked = np.load(locked_path, allow_pickle=False)
            if (locked.ndim != 1 or not np.issubdtype(locked.dtype, np.integer) or not len(locked)
                    or locked.min() < 0 or locked.max() >= n or len(np.unique(locked)) != len(locked)):
                raise ValueError('Invalid locked_pairs indices')
            if np.intersect1d(locked, self.train_pairs).size or np.intersect1d(locked, self.dev_pairs).size:
                raise ValueError('locked_pairs overlap train_pairs or dev_pairs')
            self.locked_pairs = np.sort(locked)
        key = self.rows['train']['key'].to_numpy()
        self.train_groups = groups(key, self.train_pairs)
        self.dev_groups = groups(key, self.dev_pairs)
        if self.train_groups.keys() & self.dev_groups.keys() and not self.paper_protocol:
            raise ValueError('Training and dev pockets overlap; check split and pocket-key extraction')
        if 'dev_pockets' in self.split and set(self.split['dev_pockets']) != set(self.dev_groups):
            raise ValueError('Computed dev pocket identifiers disagree with dev_split.json')
        if include_test:
            self.test_groups = groups(self.rows['test']['key'].to_numpy())
            if 'official_test_pockets' in self.split and set(self.split['official_test_pockets']) != set(self.test_groups):
                raise ValueError('Computed test pocket identifiers disagree with dev_split.json')
        self.cstar = matrix(root / 'inversion' / 'c_star_train.npy', 512)
        if len(self.cstar) != n:
            raise ValueError('c_star_train rows must align with official train rows')

    def groups_for_keys(self, keys, split='train'):
        """Group all rows of the requested pocket keys, including held-out rows."""
        key_array = self.rows[split]['key'].to_numpy()
        wanted = np.asarray([str(k) for k in keys], dtype=object)
        if not len(wanted):
            return {}
        sel = np.flatnonzero(np.isin(key_array, wanted))
        missing = set(wanted.tolist()) - set(key_array[sel].tolist())
        if missing:
            raise KeyError(f'pocket keys not found in {split}: {sorted(missing)[:5]}')
        return groups(key_array, sel)

    @property
    def locked_groups(self):
        """Rows of the v2 locked pockets, when a clean split provides them."""
        if self.locked_pairs is None:
            return {}
        return groups(self.rows['train']['key'].to_numpy(), self.locked_pairs)

    def clean_latents(self):
        reenc = matrix(self.root / 'features' / 'reenc_train_512.npy', 512)
        mask = np.load(self.root / 'features' / 'reenc_train_mask.npy', mmap_mode='r', allow_pickle=False)
        if mask.shape != (len(reenc),) or mask.dtype != np.bool_:
            raise ValueError('Expected boolean staging-row re-encoding mask')
        feat = self.feat_row['train']
        valid = self.usable['train'] & (feat < len(mask))
        if np.any(self.usable['train'] & ~valid):
            raise ValueError('A matched official train row maps outside re-encoding data')
        ids = np.flatnonzero(valid)
        valid[ids] = mask[feat[ids]]
        return reenc, valid

    def representatives(self, split, pocket_groups):
        rows = {}
        for key, ids in pocket_groups.items():
            usable = [i for i in ids if self.usable[split][i]]
            if usable:
                rows[key] = usable[0]
        return rows

    def latent_reference(self, split):
        a = matrix(self.root / 'official_space' / f'{split}_latents.npy', 512)
        if len(a) != len(self.rows[split]):
            raise ValueError(f'{split} real latent/official row count mismatch')
        return a


class DonorBank:
    def __init__(self, data, props, cfg, norm=None):
        reps = data.representatives('train', data.train_groups)
        if not reps:
            raise ValueError('No usable train pockets')
        self.keys = np.array(sorted(reps))
        values = data.pocket['train'][[reps[k] for k in self.keys]]
        self.mean, self.std = stats(values) if norm is None else norm
        self.vectors = unit(self.standardize(values))
        lo, hi = cfg['logp_range']
        allowed = (np.isfinite(props[PROP_NAMES].to_numpy()).all(1)
                   & (props['qed'].to_numpy() >= cfg['min_qed'])
                   & props['logp'].between(lo, hi).to_numpy()
                   & data.usable['train'] & np.isfinite(data.cstar).all(axis=1))
        self.donor_ids = np.array([next((i for i in data.train_groups[k] if allowed[i]), -1)
                                   for k in self.keys])
        self.k = int(cfg['k'])
        if self.k <= 0:
            raise ValueError('retrieval.k must be positive')
        self.backfill = bool(cfg.get('backfill_ineligible', False))

    def standardize(self, x):
        return (x - self.mean) / self.std

    def retrieve(self, key, raw_pocket, exclude_self=True):
        sim = self.vectors @ unit(self.standardize(raw_pocket))
        order = np.argsort(-sim, kind='stable')  # ties by lexicographic pocket key
        if exclude_self:
            order = order[self.keys[order] != key]
        if self.backfill:
            order = order[self.donor_ids[order] >= 0]
        donors = self.donor_ids[order[:self.k]]
        return donors[donors >= 0]
