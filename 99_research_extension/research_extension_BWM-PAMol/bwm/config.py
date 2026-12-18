"""Configuration, paths, and deterministic runtime setup."""
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml


def load_config(filename):
    path = Path(filename).resolve()
    with path.open(encoding='utf-8-sig') as f:
        cfg = json.load(f) if path.suffix.lower() == '.json' else yaml.safe_load(f)
    if not isinstance(cfg, dict) or not isinstance(cfg.get('paths'), dict):
        raise ValueError(f'{path}: expected a mapping with a paths section')
    paths = cfg['paths']
    root = resolve(paths['data_root'], path.parent)
    paths['data_root'] = str(root)
    data_defaults = {
        'prepared': 'phase1', 'official_repo': 'official/PAMol',
        'generator': 'official/PAMol/storage/cross_dock/mol_cross/2000_generator.pth',
        'ddc_model': 'chembl_pretrained_cpu.zip',
    }
    for key, default in data_defaults.items():
        paths[key] = str(resolve(paths.get(key, default), root))
    for key in ('checkpoints', 'logs', 'results'):
        paths[key] = str(resolve(paths.get(key, '../' + key), path.parent))
    if paths.get('ddc_python') and ('/' in paths['ddc_python'] or '\\' in paths['ddc_python']):
        paths['ddc_python'] = str(resolve(paths['ddc_python'], path.parent))
    return cfg


def resolve(value, base):
    path = Path(os.path.expandvars(str(value))).expanduser()
    return (base / path).resolve()


def seed_all(seed, use_torch=True, cpu_threads=None):
    random.seed(seed)
    np.random.seed(seed)
    if use_torch:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        import torch
        if cpu_threads is not None:
            torch.set_num_threads(cpu_threads)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False


def choose_device(cfg):
    import torch
    device = cfg.get('device', 'auto')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    result = torch.device(device)
    if result.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    return result


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
