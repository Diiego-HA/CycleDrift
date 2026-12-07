"""Downloads: the MAE feature extractors of Deng et al. and the released CycleDrift models.

The MAE weights are those of Deng et al., "Generative Modeling via Drifting" (NeurIPS 2026), released as JAX checkpoints
(github.com/lambertae/drifting); the encoder is converted to PyTorch on first use.
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch

DRIFTING_REPO_ID = 'Goodeat/drifting'     # Deng et al., "Generative Modeling via Drifting" (MIT)
HF_REPO_ID = 'Diiego-HA/CycleDrift'     # released CycleDrift / CycleDrift-Z models
MAE_IDS = {'mae640': 'mae_latent_640', 'mae256': 'mae_latent_256'}
TASKS = ('afhq_cat2dog', 'afhq_dog2wild', 'celebahq_male2female', 'edges2shoes', 'sar2rgb')
METHODS = ('cycledrift', 'cycledrift-z')
# Directions released on the Hub. Edges2Shoes and SAR2RGB are released only for A -> B (edges -> shoes, SAR -> RGB).
RELEASED_DIRECTIONS = {'edges2shoes': ('AB',), 'sar2rgb': ('AB',)}


def released_directions(task: str) -> tuple:
    return RELEASED_DIRECTIONS.get(task, ('AB', 'BA'))


def cache_dir() -> Path:
    return Path(os.environ.get('CYCLEDRIFT_CACHE', Path('.cache') / 'cycledrift'))


def resolve_mae(name: str) -> Path:
    """Directory <cache>/mae/<id>/ with the PyTorch weights of an MAE feature extractor (ema_params.pt +
    metadata.json), downloaded from Goodeat/drifting and converted from JAX on first use (MAE-256: 1.7 GB, MAE-640:
    10.75 GB download). The conversion holds the whole checkpoint in memory several times: MAE-640 needs roughly 30 GB
    of RAM."""
    mae_id = MAE_IDS[name]
    out = cache_dir() / 'mae' / mae_id
    if not (out / 'ema_params.pt').exists():
        _download_and_convert_mae(mae_id, out)
    return out


def download_model(task: str, method: str, direction: str = None) -> Path:
    """Local directory <task>/<method>/ of a released model, with <direction>/ (model.safetensors + metadata.json)
    for the requested direction, or for every released direction when `direction` is None."""
    if task not in TASKS or method not in METHODS:
        raise ValueError(f'unknown model {task}/{method}; tasks: {TASKS}, methods: {METHODS}')
    released = released_directions(task)
    if direction is not None and direction not in released:
        raise ValueError(f'{task}/{method} is released only for direction(s) {", ".join(released)}, not {direction}')
    from huggingface_hub import snapshot_download
    dirs = [direction] if direction else list(released)
    root = snapshot_download(HF_REPO_ID, allow_patterns=[f'{task}/{method}/{d}/*' for d in dirs])
    return Path(root) / task / method


# --- JAX (Flax msgpack) -> PyTorch conversion of the MAE ------------------------------------------------------------

def _msgpack_ext_unpack(code, data):
    """Flax serialization extensions: 1 = ndarray (shape, dtype, buffer), 3 = numpy scalar."""
    import msgpack
    if code == 1:
        shape, dtype, value = msgpack.unpackb(data, raw=True)
        if isinstance(dtype, bytes):
            dtype = dtype.decode('utf-8')
        return np.frombuffer(value, dtype=dtype).reshape(shape)
    if code == 3:
        dtype, value = msgpack.unpackb(data, raw=True)
        if isinstance(dtype, bytes):
            dtype = dtype.decode('utf-8')
        return np.frombuffer(value, dtype=dtype)[0]
    return msgpack.ExtType(code, data)


def _clean_keys(obj):
    if isinstance(obj, dict):
        return {(k.decode('utf-8') if isinstance(k, bytes) else k): _clean_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_keys(x) for x in obj]
    return obj


def load_flax_msgpack(path) -> dict:
    import msgpack
    with open(path, 'rb') as f:
        raw = msgpack.unpackb(f.read(), ext_hook=_msgpack_ext_unpack, raw=True)
    return _clean_keys(raw)


def map_mae_jax_to_pytorch(params: dict, num_stages: int = 4) -> dict:
    """Decoded Flax MAEResNet tree -> PyTorch state dict of its encoder (the drifting feature extractor)."""
    sd = {}

    def conv(kernel):   # Flax (KH, KW, Cin, Cout) -> PyTorch (Cout, Cin, KH, KW)
        return torch.from_numpy(kernel).permute(3, 2, 0, 1).contiguous()

    def vec(x):
        return torch.from_numpy(x)

    enc = params['encoder']
    sd['encoder_stem_conv.weight'] = conv(enc['conv1']['kernel'])
    sd['encoder_stem_gn.bias'] = vec(enc['gn1']['bias'])
    sd['encoder_stem_gn.weight'] = vec(enc['gn1']['scale'])
    for i in range(num_stages):
        sd[f'encoder.stage_norms.{i}.bias'] = vec(enc[f'layer{i + 1}_norm']['bias'])
        sd[f'encoder.stage_norms.{i}.weight'] = vec(enc[f'layer{i + 1}_norm']['scale'])
    for s in range(num_stages):
        stage = enc[f'stages_{s}']
        for j in range(sum(1 for k in stage if k.startswith('layers_'))):
            block, pt = stage[f'layers_{j}'], f'encoder.stages.{s}.{j}.'
            sd[pt + 'conv1.weight'] = conv(block['conv1']['kernel'])
            sd[pt + 'conv2.weight'] = conv(block['conv2']['kernel'])
            sd[pt + 'gn1.bias'] = vec(block['gn1']['bias'])
            sd[pt + 'gn1.weight'] = vec(block['gn1']['scale'])
            sd[pt + 'gn2.bias'] = vec(block['gn2']['bias'])
            sd[pt + 'gn2.weight'] = vec(block['gn2']['scale'])
            if 'proj_conv' in block:   # first (downsampling) block of stages 1..3
                sd[pt + 'proj_conv.weight'] = conv(block['proj_conv']['kernel'])
                sd[pt + 'proj_gn.bias'] = vec(block['proj_gn']['bias'])
                sd[pt + 'proj_gn.weight'] = vec(block['proj_gn']['scale'])
    return sd


def _download_and_convert_mae(mae_id: str, out: Path) -> None:
    import warnings
    from huggingface_hub import hf_hub_download
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / '_jax_download'
    print(f'Downloading {mae_id} from {DRIFTING_REPO_ID} (JAX) and converting it to PyTorch ...')
    files = {f: Path(hf_hub_download(DRIFTING_REPO_ID, f'models/mae/jax/{mae_id}/{f}', local_dir=tmp))
             for f in ('metadata.json', 'ema_params.msgpack')}
    metadata = json.loads(files['metadata.json'].read_text(encoding='utf-8'))
    with warnings.catch_warnings():  # msgpack buffers are read-only; the tensors are only saved
        warnings.filterwarnings('ignore', message='The given NumPy array is not writable')
        params = load_flax_msgpack(files['ema_params.msgpack'])
        sd = map_mae_jax_to_pytorch(params, num_stages=len(metadata['model_config']['layers']))
    del params
    # Saved under its final name (torch.save records it in the archive) and moved into place once complete.
    torch.save(sd, tmp / 'ema_params.pt')
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    os.replace(tmp / 'ema_params.pt', out / 'ema_params.pt')
    shutil.rmtree(tmp)
    print(f'Saved {out}')
