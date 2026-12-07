"""Latent ResNet-MAE encoder of Deng et al., "Generative Modeling via Drifting" (official JAX code:
github.com/lambertae/drifting), and its multi-scale activations, the paper's drifting feature space.

Only the encoder is built: the MAE decoder and classifier head are not used.
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# Activation settings of the paper (patch statistics over 2x2 and 4x4 windows, every 2nd residual block).
PATCH_MEAN_SIZE = (2, 4)
PATCH_STD_SIZE = (2, 4)
EVERY_K_BLOCK = 2


def _choose_gn_groups(num_channels, max_groups=32):
    g = min(max_groups, num_channels)
    while g > 1 and (num_channels % g != 0):
        g -= 1
    return max(g, 1)


class _BasicBlock(nn.Module):
    def __init__(self, filters, in_channels, stride=1, gn_max_groups=32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, filters, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(_choose_gn_groups(filters, gn_max_groups), filters)
        self.conv2 = nn.Conv2d(filters, filters, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(_choose_gn_groups(filters, gn_max_groups), filters)
        self.needs_proj = (in_channels != filters) or (stride != 1)
        if self.needs_proj:
            self.proj_conv = nn.Conv2d(in_channels, filters, kernel_size=1, stride=stride, bias=False)
            self.proj_gn = nn.GroupNorm(_choose_gn_groups(filters, gn_max_groups), filters)

    def forward(self, x):
        residual = x
        y = F.relu(self.gn1(self.conv1(x)))
        y = self.gn2(self.conv2(y))
        if self.needs_proj:
            residual = self.proj_gn(self.proj_conv(residual))
        return F.relu(residual + y)


class _ResNetStages(nn.Module):
    """The 4 stages of the original _ResNetEncoder (its own stem, conv1/gn1, is unused and absent from the
    checkpoints)."""

    def __init__(self, base_channels, layers):
        super().__init__()
        self.stages = nn.ModuleList()
        self.stage_norms = nn.ModuleList()
        ch = base_channels
        for stage_idx, num_blocks in enumerate(layers):
            stride = 2 if stage_idx > 0 else 1
            out_ch = ch * (2 ** stage_idx) if stage_idx > 0 else ch
            in_ch = ch if stage_idx == 0 else ch * (2 ** (stage_idx - 1))
            blocks = nn.ModuleList([_BasicBlock(out_ch, in_ch, stride=stride)])
            for _ in range(1, num_blocks):
                blocks.append(_BasicBlock(out_ch, out_ch))
            self.stages.append(blocks)
            self.stage_norms.append(nn.GroupNorm(_choose_gn_groups(out_ch, 32), out_ch))


def patch_input(x, input_patch_size):
    return rearrange(x, 'b c (h1 h2) (w1 w2) -> b (c h2 w2) h1 w1', h2=input_patch_size, w2=input_patch_size)


def safe_std(x, dim, eps=1e-6, keepdim=False):
    x32 = x.float()
    mean = torch.mean(x32, dim=dim, keepdim=True)
    var = torch.mean((x32 - mean) ** 2, dim=dim, keepdim=keepdim)
    return torch.sqrt(torch.clamp(var, min=0.0) + eps)


class MAEEncoder(nn.Module):
    """Encoder of MAEResNetJAX. `dtype` is the dtype inputs are cast to (set to the training dtype)."""

    def __init__(self, in_channels=4, base_channels=640, layers=(3, 4, 6, 3), input_patch_size=1, **_unused):
        super().__init__()
        self.input_patch_size = input_patch_size
        self.dtype = torch.float32
        self.encoder_stem_conv = nn.Conv2d(in_channels * input_patch_size ** 2, base_channels, kernel_size=3,
                                           stride=1, padding=1, bias=False)
        self.encoder_stem_gn = nn.GroupNorm(_choose_gn_groups(base_channels, 32), base_channels)
        self.encoder = _ResNetStages(base_channels, layers)

    def _encode(self, x):
        x = F.relu(self.encoder_stem_gn(self.encoder_stem_conv(x)))
        feats, block_outputs = {'conv1': x}, {}
        for i, (blocks, norm_layer) in enumerate(zip(self.encoder.stages, self.encoder.stage_norms)):
            name = f'layer{i + 1}'
            outs = []
            for block in blocks:
                x = block(x)
                outs.append(x)
            block_outputs[name] = outs
            x = norm_layer(x)
            feats[name] = x
        return feats, block_outputs

    def get_activations(self, x):
        """{name: (B, T, D)}: norm_x, then for every stage output (conv1, layer1-4) and every 2nd residual block the
        feature map, its global mean/std and its 2x2 / 4x4 patch means/stds (the paper's order)."""
        x = patch_input(x.to(self.dtype), self.input_patch_size)
        feats, block_outputs = self._encode(x)
        out = {'norm_x': torch.sqrt((x ** 2).mean(dim=(2, 3)) + 1e-6).unsqueeze(1)}

        def process_feat(name, feat):
            b, c, h, w = feat.shape
            out[name] = rearrange(feat, 'b c h w -> b (h w) c')
            out[f'{name}_mean'] = feat.mean(dim=(2, 3)).unsqueeze(1)
            out[f'{name}_std'] = safe_std(feat, dim=(2, 3)).unsqueeze(1)
            for size in PATCH_MEAN_SIZE:
                if h % size == 0 and w % size == 0:
                    reshaped = rearrange(feat, 'b c (h s1) (w s2) -> b (h w) (s1 s2) c', s1=size, s2=size)
                    out[f'{name}_mean_{size}'] = reshaped.mean(dim=2)
            for size in PATCH_STD_SIZE:
                if h % size == 0 and w % size == 0:
                    reshaped = rearrange(feat, 'b c (h s1) (w s2) -> b (h w) (s1 s2) c', s1=size, s2=size)
                    out[f'{name}_std_{size}'] = safe_std(reshaped, dim=2)

        for name, feat in feats.items():
            process_feat(name, feat)
        for i in range(1, 5):
            for blk_idx, feat_i in enumerate(block_outputs[f'layer{i}'], start=1):
                if blk_idx % EVERY_K_BLOCK == 0:
                    process_feat(f'layer{i}_blk{blk_idx}', feat_i)
        return out


def load_mae_encoder(mae_dir):
    """MAEEncoder (fp32, CPU, eval) from a directory with ema_params.pt + metadata.json (PyTorch MAE weights)."""
    mae_dir = Path(mae_dir)
    meta = json.loads((mae_dir / 'metadata.json').read_text())
    cfg = dict(meta['model_config'])
    with torch.device('meta'):  # no random init: every parameter comes from the checkpoint
        model = MAEEncoder(**cfg)
    state = torch.load(mae_dir / 'ema_params.pt', map_location='cpu', weights_only=True)
    expected = set(model.state_dict())
    missing = sorted(expected - set(state))
    if missing:
        raise RuntimeError(f'{mae_dir}/ema_params.pt lacks MAE encoder weights: {missing[:5]} ...')
    # Conversions that also hold the MAE decoder and classifier (decoder.*, fc.*) are accepted; those are not used.
    unexpected = sorted(k for k in set(state) - expected if not k.startswith(('decoder.', 'fc.')))
    if unexpected:
        raise RuntimeError(f'{mae_dir}/ema_params.pt has unexpected keys: {unexpected[:5]} ...')
    model.load_state_dict({k: state[k] for k in expected}, strict=True, assign=True)
    del state
    return model.eval()
