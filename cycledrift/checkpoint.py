"""Generator weights (params_ema: the EMA weights used for every result) and the resume checkpoint."""
import json
import os
from pathlib import Path

import torch

from .generator import build_generator

PARAMS_EMA_DIRNAME = 'params_ema'


def _atomic_save(obj, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f'.{dest.name}.tmp.{os.getpid()}'
    with open(tmp, 'wb') as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest)


def save_ema(G, out_dir, step, method, direction):
    """Writes <out_dir>/ema_params.pt (flat dict name -> fp32 CPU tensor of the EMA weights) and metadata.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_save({k: v.cpu() for k, v in G.ema_shadow.items()}, out_dir / 'ema_params.pt')
    metadata = {'format': 'pytorch', 'method': method, 'direction': direction, 'step': int(step),
                'ema_decay': float(G.ema_decay), 'path': 'ema_params.pt', 'model_config': G.model_config}
    tmp = out_dir / f'.metadata.json.tmp.{os.getpid()}'
    tmp.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, out_dir / 'metadata.json')
    return out_dir


def load_params_ema(path):
    """-> (state_dict, model_config) from a directory with metadata.json and ema_params.pt (training output) or
    model.safetensors (Hugging Face release). `path` may also be its parent (containing params_ema/)."""
    path = Path(path)
    if not (path / 'metadata.json').is_file() and (path / PARAMS_EMA_DIRNAME / 'metadata.json').is_file():
        path = path / PARAMS_EMA_DIRNAME
    meta = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
    if (path / 'ema_params.pt').is_file():
        sd = torch.load(path / 'ema_params.pt', map_location='cpu', weights_only=True)
    elif (path / 'model.safetensors').is_file():
        from safetensors.torch import load_file
        sd = load_file(str(path / 'model.safetensors'), device='cpu')
    else:
        raise FileNotFoundError(f'no ema_params.pt or model.safetensors in {path}')
    return sd, meta['model_config']


def load_generator(path, device):
    """Generator with the EMA weights of `path` (see load_params_ema), on `device`, in eval mode."""
    sd, cfg = load_params_ema(path)
    G = build_generator(cfg).to(device)
    G.load_ema_state_dict(sd)
    return G.eval()


def save_checkpoint(path, step, generators, optimizers, extra=None):
    """Resume checkpoint at `path`: for each name in `generators` (e.g. {'AB': G_AB, 'BA': G_BA}) its weights,
    EMA shadow, model_config and the optimizer `optimizers[name]`, plus `step`, the CPU and CUDA RNG states and an
    optional picklable `extra` (e.g. scheduler state). Call it between steps; load_checkpoint restores the RNG
    states, so a resumed run continues the random stream of the interrupted one."""
    payload = {
        'step': int(step),
        'models': {k: G.state_dict() for k, G in generators.items()},
        'ema': {k: {n: v.cpu() for n, v in G.ema_shadow.items()} for k, G in generators.items()},
        'model_config': {k: G.model_config for k, G in generators.items()},
        'optimizers': {k: opt.state_dict() for k, opt in optimizers.items()},
        'rng': {'cpu': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        'extra': extra,
    }
    _atomic_save(payload, path)


def load_checkpoint(path, generators, optimizers):
    """Restores what save_checkpoint wrote into the given (already built, on-device) generators and optimizers, and
    the RNG states. -> (step, extra)."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    for k, G in generators.items():
        if ckpt['model_config'][k] != G.model_config:
            raise RuntimeError(f'{path}: generator {k} was saved with model_config {ckpt["model_config"][k]}, '
                               f'not {G.model_config}')
        G.load_state_dict(ckpt['models'][k], strict=True)
        params = dict(G.named_parameters())
        G.ema_shadow = {n: v.to(device=params[n].device, dtype=params[n].dtype) for n, v in ckpt['ema'][k].items()}
        G.reset_ema_caches()
        optimizers[k].load_state_dict(ckpt['optimizers'][k])
    torch.set_rng_state(ckpt['rng']['cpu'])
    if ckpt['rng']['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt['rng']['cuda'])
    return ckpt['step'], ckpt['extra']
