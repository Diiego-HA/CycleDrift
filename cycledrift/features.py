"""Drifting feature extractors: MAE-640 (paper default) and MAE-256 on SD-VAE latents, DINOv2-B on pixels.

Every extractor maps a batch to a dict {name: (B, T, D)}; drifting_loss sums over the dict in its insertion order, so
the keys and their order are those of the paper's code.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import v2

from . import hub
from .mae import load_mae_encoder, safe_std

FEATURES = ('mae640', 'mae256', 'dinov2')


def _chunked(fn, x, chunk_size):
    """fn over slices of a no-grad batch (positives), concatenated: lower peak memory, the same per-sample values."""
    parts = []
    for c in torch.split(x, chunk_size, dim=0):
        with torch.no_grad():
            parts.append(fn(c))
    return {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}


class MAEFeatures:
    """MAE features of SD-VAE latents (the drifting feature space of Deng et al.)."""
    input_space = 'latent'

    def __init__(self, name, device, dtype):
        self.device, self.dtype = device, dtype
        self.model = load_mae_encoder(hub.resolve_mae(name))
        self.model.to(device).to(dtype)
        self.model.dtype = dtype  # inputs are cast to the weights' dtype (.to() does not update this attribute)
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _features(self, x):
        # Key order: global, norm_x, then the MAE activations (drifting_loss sums the features in this order).
        out = {'global': x.reshape(x.shape[0], 1, -1), 'norm_x': None}
        if x.requires_grad:
            mae_feats = self.model.get_activations(x)
        else:
            with torch.no_grad():
                mae_feats = self.model.get_activations(x)
        out.update(mae_feats)
        return out

    def get_drifting_features(self, x, chunk_size=16):
        x = x.to(self.device).to(self.dtype)
        if not x.requires_grad and x.shape[0] > chunk_size:
            return _chunked(self._features, x, chunk_size)
        return self._features(x)


class DINOv2Features(nn.Module):
    """Frozen DINOv2 (HF transformers) on RGB images in [-1, 1]: per-block LayerNorm'ed patch tokens of the given
    1-indexed blocks, each with global and 2x2 / 4x4 patch statistics. Images are squashed (bicubic, antialiased)
    to 224 px."""
    input_space = 'pixel'

    def __init__(self, model_id='facebook/dinov2-base', blocks=(1, 3, 5, 7, 9, 11), resolution=224):
        super().__init__()
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(model_id)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.blocks = [int(b) for b in blocks]
        self.resolution = resolution
        self.normalize = v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    def _to_pixels(self, x):
        x = (x + 1) / 2
        res = self.resolution
        x = F.interpolate(x.float(), size=(res, res), mode='bicubic', align_corners=False, antialias=True)
        x = x.clamp(0.0, 1.0)
        x = self.normalize(x)
        return x.to(next(self.model.parameters()).dtype)

    def forward(self, x):
        hidden = self.model(pixel_values=self._to_pixels(x), output_hidden_states=True).hidden_states
        feats = {}
        for b in self.blocks:
            # DINOv2's get_intermediate_layers(norm=True): the final LayerNorm on every tapped block.
            f = self.model.layernorm(hidden[b])[:, 1:, :]  # drop the CLS token
            bsz, n, c = f.shape
            h = w = int(n ** 0.5)
            feats[f'dinov2_{b}'] = f.transpose(1, 2).reshape(bsz, c, h, w)
        return feats

    def _features(self, x, patch_sizes=(2, 4)):
        spatial = self.forward(x)
        b = x.shape[0]
        out = {'global': x.view(b, 1, -1), 'norm_x': torch.sqrt((x ** 2).mean(dim=(2, 3)) + 1e-6).unsqueeze(1)}
        for name, feat in spatial.items():
            b, c, h, w = feat.shape
            out[name] = feat.view(b, c, h * w).permute(0, 2, 1).contiguous()
            out[f'{name}_mean'] = feat.mean(dim=(2, 3)).unsqueeze(1)
            out[f'{name}_std'] = safe_std(feat, dim=(2, 3)).unsqueeze(1)
            for size in patch_sizes:
                if h % size == 0 and w % size == 0:
                    new_h, new_w = h // size, w // size
                    reshaped = feat.view(b, c, new_h, size, new_w, size).permute(0, 2, 4, 3, 5, 1).contiguous()
                    reshaped = reshaped.view(b, new_h * new_w, size * size, c)
                    out[f'{name}_mean_{size}'] = reshaped.mean(dim=2)
                    out[f'{name}_std_{size}'] = safe_std(reshaped, dim=2)
        return out

    def get_drifting_features(self, x, chunk_size=16):
        if chunk_size is not None and not x.requires_grad and x.shape[0] > chunk_size:
            return _chunked(self._features, x, chunk_size)
        return self._features(x)


def build_feature_extractor(name, device, dtype):
    """Frozen extractor `name` (mae640 | mae256 | dinov2) on `device` with weights in `dtype` (the training dtype:
    bf16 on GPUs with compute capability >= 8, else fp32)."""
    if name in ('mae640', 'mae256'):
        return MAEFeatures(name, device, dtype)
    if name == 'dinov2':
        return DINOv2Features().to(device).to(dtype).eval()
    raise ValueError(f'unknown feature extractor {name!r} (choose from {FEATURES})')
