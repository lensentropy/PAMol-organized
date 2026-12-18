"""从只读官方源码实例化原版 G/D/SD，不复用 v1 残差生成器。"""
import importlib.util
from pathlib import Path

import torch


NAMES = {'g': ('Generator', 'C_Generator', '2000_generator.pth'),
         'd': ('Discriminator', 'Discriminator', '2000_discriminator.pth'),
         'cd': ('Discriminator', 'C_Discriminator', '2000c_discriminator.pth')}


def load_official(repo, weights, kinds=('g', 'd', 'cd')):
    modules, result = {}, {}
    for key in kinds:
        name, cls, filename = NAMES[key]
        if name not in modules:
            path = Path(repo) / 'models' / f'{name}.py'
            spec = importlib.util.spec_from_file_location(f'_phase_a_{name}', path)
            modules[name] = module = importlib.util.module_from_spec(spec)
            # 直接执行源码，避免 importlib 向上游目录写入 __pycache__。
            exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
        path = Path(weights) / filename
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if 'model' not in saved or 'condition_MLE' in saved:
            raise ValueError(f'BLOCKED: {path} 不是预期的发布主体 checkpoint')
        shape = tuple(saved.get('data_shape', (1, 512)))
        if shape not in {(1, 512), (512,)} or (key == 'g' and saved.get('latent_dim', 512) != 512):
            raise ValueError(f'BLOCKED: {path} 的 latent 元数据不匹配')
        constructor = getattr(modules[name], cls)
        if key == 'cd':
            # 官方构造器含约 3 亿未参与 forward 的参数；用 meta 构造，仅实体化活跃支路。
            with torch.device('meta'):
                model = constructor(shape)
            for child, _ in list(model.named_children()):
                if child not in {'model', 'condition_MLE'}:
                    delattr(model, child)
            model.to_empty(device='cpu')
            model.condition_MLE.reset_parameters()
        else:
            model = constructor(shape)
        model.model.load_state_dict(saved['model'], strict=True)
        result[key] = model
    return result


def set_phase(module, *, body=False, projection=False):
    """冻结参数与 BN 缓冲区；冻结的主体仍把输入梯度传回投影。"""
    module.eval().requires_grad_(False)
    module.model.train(body).requires_grad_(body)
    if hasattr(module, 'condition_MLE'):
        module.condition_MLE.train(projection).requires_grad_(projection)
