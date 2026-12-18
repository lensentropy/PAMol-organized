"""Molecular properties and fixed-reference latent distribution diagnostics."""
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator

from .data import PROP_NAMES, describe


def parse_molecule(smiles):
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is not None and mol.GetNumAtoms() > 0:
        return mol
    return None


def molecule_table(decoded, known):
    try:
        from rdkit.Contrib.SA_Score import sascorer
    except ImportError:
        warnings.warn('RDKit SA_Score unavailable; SA will be null', RuntimeWarning)
        sascorer = None
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    derived, fingerprints, cache = [], {}, {}
    sa_available = sascorer is not None
    columns = ['valid', 'canonical', *PROP_NAMES, 'sa', 'lipinski', 'novel']
    for row in decoded.itertuples(index=False):
        if row.smiles not in cache:
            mol = parse_molecule(row.smiles)
            if mol is None:
                cache[row.smiles] = ([False, '', *([np.nan] * 7), False], None)
            else:
                canonical = Chem.MolToSmiles(mol)
                props = describe(mol)
                logp = props[1]
                lipinski = sum((Descriptors.MolWt(mol) <= 500, Lipinski.NumHDonors(mol) <= 5,
                                Lipinski.NumHAcceptors(mol) <= 10, -2 <= logp <= 5,
                                Lipinski.NumRotatableBonds(mol) <= 10))
                sa = np.nan
                if sa_available:
                    try:
                        sa = sascorer.calculateScore(mol)
                    except OSError:
                        warnings.warn('RDKit SA fragment scores unavailable; SA will be null', RuntimeWarning)
                        sa_available = False
                cache[row.smiles] = ([True, canonical, *props, sa, lipinski, canonical not in known],
                                     morgan.GetFingerprint(mol))
        record, fp = cache[row.smiles]
        if fp is not None:
            fingerprints[int(row.idx)] = fp
        derived.append(record)
    return pd.concat([decoded.drop(columns='valid', errors='ignore').reset_index(drop=True),
                      pd.DataFrame(derived, columns=columns)], axis=1), fingerprints


def diversity(fps):
    n = len(fps)
    if n < 2:
        return None
    sim = sum(sum(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])) for i in range(1, n))
    return float(1 - sim / (n * (n - 1) / 2))


def molecular_summary(table, fingerprints=None):
    n = len(table)
    valid = table[table['valid'].astype(bool)]
    v = len(valid)
    unique = valid.drop_duplicates('canonical')
    def mean(column):
        a = valid[column].dropna()
        return float(a.mean()) if len(a) else None
    return {
        'n_decoded': n, 'n_valid': v, 'n_unique': len(unique),
        'validity': v / n if n else None,
        'uniqueness': len(unique) / v if v else None,
        'unique_per_attempt': len(unique) / n if n else None,
        'novelty': float(unique['novel'].mean()) if len(unique) else None,
        'diversity': diversity([fingerprints[int(i)] for i in valid['idx']]) if fingerprints is not None else None,
        'qed': mean('qed'), 'sa': mean('sa'), 'logp': mean('logp'), 'lipinski': mean('lipinski'),
        'ha': mean('ha'), 'ha_median': float(valid['ha'].median()) if v else None,
        'qed_per_attempt': float(valid['qed'].sum()) / n if n else None,
    }


class MMDReference:
    """Linear-time RBF MMD²: disjoint pairs, all generated rows, seeded real resampling.

    Bandwidth uses only real-real squared distances (median of a fixed <=512-row
    sample). Use one pooled-split bandwidth for all pockets and arms. The unbiased
    kernel-pair statistic can be negative due to finite-sample error.
    """
    def __init__(self, real, seed, bandwidth=None):
        self.real = np.asarray(real, dtype=np.float32)
        self.seed = seed
        self.bandwidth = self.reference_bandwidth(self.real, seed) if bandwidth is None else bandwidth

    @staticmethod
    def reference_bandwidth(real, seed):
        if len(real) < 2:
            return 1.0
        rng = np.random.default_rng(seed)
        x = real[rng.choice(len(real), size=min(len(real), 512), replace=False)].astype(np.float64)
        sq = (x * x).sum(axis=1)
        d = (sq[:, None] + sq[None, :] - 2 * x @ x.T)[np.triu_indices(len(x), 1)]
        return max(float(np.median(d)), 1e-6)

    def score(self, x):
        if len(x) < 2 or not len(self.real):
            return None
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(x))
        if len(order) % 2:
            order = np.append(order, order[0])
        refs = rng.integers(len(self.real), size=len(order))
        total = 0.
        for start in range(0, len(order), 4096):
            ids, r = order[start:start + 4096], refs[start:start + 4096]
            a, b = x[ids[0::2]], x[ids[1::2]]
            c, d = self.real[r[0::2]], self.real[r[1::2]]
            def kernel(u, v):
                return np.exp(-np.sum((u - v) ** 2, axis=1) / self.bandwidth)
            total += (kernel(a, b) + kernel(c, d) - kernel(a, d) - kernel(b, c)).sum(dtype=np.float64)
        return float(total / (len(order) // 2))


def latent_summary(x, reference):
    n, width = x.shape
    if not n:
        raise ValueError('Latent metrics require at least one attempt')
    norms = np.empty(n, dtype=np.float32)
    unit_sum = np.zeros(width, dtype=np.float64)
    self_cos = 0.
    centered_gram = np.zeros((width, width), dtype=np.float64)
    mean = x.mean(axis=0, dtype=np.float64)
    for i in range(0, n, 4096):
        batch = x[i:i + 4096].astype(np.float64)
        if not np.isfinite(batch).all():
            raise FloatingPointError('Non-finite latent in evaluation')
        norm = np.linalg.norm(batch, axis=1)
        norms[i:i + len(batch)] = norm
        unit = batch / np.maximum(norm[:, None], 1e-12)
        unit_sum += unit.sum(axis=0)
        self_cos += (unit * unit).sum()
        centered = batch - mean
        centered_gram += centered.T @ centered
    eig = np.linalg.eigvalsh(centered_gram)
    mass = eig[eig > max(eig[-1] * 1e-12, 0)]
    prob = mass / mass.sum() if len(mass) else mass
    return {
        'n': n, 'n_real': len(reference.real), 'norm_mean': float(norms.mean()),
        'norm_std': float(norms.std()), 'norm_p95': float(np.quantile(norms, .95)),
        'mmd2': reference.score(x), 'mmd_bandwidth_squared': reference.bandwidth,
        'pairwise_cosine': float((unit_sum @ unit_sum - self_cos) / (n * (n - 1))) if n > 1 else None,
        'effective_rank': float(np.exp(-(prob * np.log(prob)).sum())) if len(prob) else 0.,
    }
