"""One-step DiT-B/2 generator with register tokens, the discrete code of CycleDrift-Z and its recovery encoder, and EMA.

The transformer blocks (RMSNorm, QK-norm, RoPE, SwiGLU, sin-cos position embedding) follow the generator of Deng et al.,
"Generative Modeling via Drifting" (official JAX code: github.com/lambertae/drifting).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

DIT_CONFIGS = {'B': {'hidden_size': 768, 'depth': 12, 'num_heads': 12}}


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000 ** omega
    pos = pos.reshape(-1)
    out = np.einsum('m,d->md', pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_2d_sincos_pos_embed(embed_dim, grid_size):
    """(grid_size * grid_size, embed_dim) sin-cos position embedding."""
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # w goes first
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


class TorchLinear(nn.Linear):
    """nn.Linear with xavier-uniform (or zero) weights and zero bias."""

    def __init__(self, in_features, out_features, bias=True, weight_init='xavier_uniform'):
        super().__init__(in_features, out_features, bias=bias)
        if weight_init == 'xavier_uniform':
            nn.init.xavier_uniform_(self.weight)
        elif weight_init == 'zeros':
            nn.init.zeros_(self.weight)
        else:
            raise ValueError(weight_init)
        if bias:
            nn.init.zeros_(self.bias)

    def forward(self, x):
        return super().forward(x.to(self.weight.dtype))


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        input_dtype = x.dtype
        var = torch.mean(x.float() ** 2, dim=-1, keepdim=True)
        normed = x * torch.rsqrt(var + self.eps)
        normed = normed * self.weight
        return normed.to(input_dtype)


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def apply_rope(q, k, dtype=torch.float32):
    """Rotary position embedding over the token axis; q, k: [B, N, H, D]."""
    B, N, H, D = q.shape
    half_dim = D // 2
    freqs = 1.0 / (10000 ** (torch.arange(0, half_dim, device=q.device, dtype=dtype) / half_dim))
    t = torch.arange(N, device=q.device, dtype=dtype)
    freqs = torch.outer(t, freqs)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = torch.cos(emb)[None, :, None, :]
    sin = torch.sin(emb)[None, :, None, :]

    def rotate_half(x):
        return torch.cat([-x[..., half_dim:], x[..., :half_dim]], dim=-1)

    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class SwiGLUFFN(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.w1 = TorchLinear(hidden_size, intermediate_size)
        self.w3 = TorchLinear(hidden_size, intermediate_size)
        self.w2 = TorchLinear(intermediate_size, hidden_size)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Attention(nn.Module):
    """Multi-head self-attention with QK RMSNorm and RoPE; q, k, v in fp32, F.scaled_dot_product_attention."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = TorchLinear(dim, dim * 3)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = TorchLinear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = apply_rope(q, k, dtype=torch.float32)
        q = q.to(torch.float32).transpose(1, 2)
        k = k.to(torch.float32).transpose(1, 2)
        v = v.to(torch.float32).transpose(1, 2)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class DiTBlock(nn.Module):
    """LightningDiT block; adaLN modulation (zero-initialised, fp32) only when the generator takes a code."""

    def __init__(self, hidden_size, num_heads, use_adaln, mlp_ratio=4.0):
        super().__init__()
        self.use_adaln = use_adaln
        self.norm1 = RMSNorm(hidden_size)
        self.norm2 = RMSNorm(hidden_size)
        self.attn = Attention(hidden_size, num_heads)
        hid_size = int(2 / 3 * int(hidden_size * mlp_ratio))
        hid_size = (hid_size + 31) // 32 * 32
        self.mlp = SwiGLUFFN(hidden_size, hid_size)
        if use_adaln:
            self.adaLN_mod = nn.Sequential(nn.SiLU(), TorchLinear(hidden_size, 6 * hidden_size, weight_init='zeros'))

    def forward(self, x, c=None):
        if self.use_adaln and c is not None:
            dtype = self.norm1.weight.dtype
            chunks = self.adaLN_mod(c.float()).to(dtype)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = chunks.chunk(6, dim=1)
            x_norm = modulate(self.norm1(x), shift_msa, scale_msa).to(dtype)
            x = x + gate_msa.unsqueeze(1) * self.attn(x_norm)
            x_norm = modulate(self.norm2(x), shift_mlp, scale_mlp).to(dtype)
            x = x + gate_mlp.unsqueeze(1) * self.mlp(x_norm)
        else:
            x = x + self.attn(self.norm1(x))
            x = x + self.mlp(self.norm2(x))
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels, use_adaln):
        super().__init__()
        self.use_adaln = use_adaln
        self.norm_final = RMSNorm(hidden_size)
        if use_adaln:
            self.adaLN_mod = nn.Sequential(nn.SiLU(), TorchLinear(hidden_size, 2 * hidden_size, weight_init='zeros'))
        self.linear = TorchLinear(hidden_size, patch_size * patch_size * out_channels, weight_init='zeros')

    def forward(self, x, c=None):
        if self.use_adaln and c is not None:
            chunks = self.adaLN_mod(c.float()).to(self.linear.weight.dtype)
            shift, scale = chunks.chunk(2, dim=1)
            x = modulate(self.norm_final(x), shift, scale)
        else:
            x = self.norm_final(x)
        return self.linear(x)


class StyleEncoder(nn.Module):
    """Recovery encoder of CycleDrift-Z: (source, translation) -> logits (B, style_tokens, style_codebook) over the
    codebook (the deterministic encoder of Augmented CycleGAN, Almahairi et al. 2018, with a classification head)."""

    def __init__(self, in_channels, style_tokens, style_codebook, base_channels=32):
        super().__init__()
        c = base_channels
        self.style_tokens = style_tokens
        self.style_codebook = style_codebook
        self.net = nn.Sequential(
            nn.Conv2d(2 * in_channels, c, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), nn.GroupNorm(8, 2 * c), nn.ReLU(inplace=True),
            nn.Conv2d(2 * c, 4 * c, 3, stride=2, padding=1), nn.GroupNorm(8, 4 * c), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.to_logits = nn.Linear(4 * c, style_tokens * style_codebook)

    def forward(self, cond, other):
        x = torch.cat([cond, other], dim=1).float()
        h = self.net(x).flatten(1)
        return self.to_logits(h).view(-1, self.style_tokens, self.style_codebook)


class EMAMixin(nn.Module):
    """EMA shadow of the trainable parameters (a dict name -> tensor, on the parameters' device)."""

    def __init__(self, ema_decay=0.999):
        super().__init__()
        self.ema_decay = ema_decay
        self.ema_shadow = None
        self._ema_names = None
        self._ema_param_list = None

    def init_ema(self):
        self.ema_shadow = {name: p.data.clone().detach() for name, p in self.named_parameters() if p.requires_grad}
        self._ema_names = None
        self._ema_param_list = None

    def _sync_ema_cache(self):
        names, params, shadows = [], [], []
        for name, p in self.named_parameters():
            if p.requires_grad and name in self.ema_shadow:
                names.append(name)
                params.append(p.data)
                shadows.append(self.ema_shadow[name].to(device=p.device, dtype=p.dtype))
        self._ema_names = names
        self._ema_param_list = (params, shadows)

    @torch.no_grad()
    def update_ema(self):
        """shadow <- decay * shadow + (1 - decay) * param (initialises the shadow on the first call)."""
        if self.ema_shadow is None:
            self.init_ema()
            return
        if self._ema_param_list is None:
            self._sync_ema_cache()
        params, shadows = self._ema_param_list
        torch._foreach_mul_(shadows, self.ema_decay)
        torch._foreach_add_(shadows, params, alpha=1.0 - self.ema_decay)
        for name, shadow in zip(self._ema_names, shadows):
            self.ema_shadow[name] = shadow

    def reset_ema_caches(self):
        self._ema_names = None
        self._ema_param_list = None

    @torch.no_grad()
    def load_ema_state_dict(self, ema_dict):
        """Installs an EMA state dict (params_ema/ema_params.pt or model.safetensors) as the live weights; its keys
        must be exactly the trainable parameter names."""
        params = {name: p for name, p in self.named_parameters() if p.requires_grad}
        missing, unexpected = sorted(set(params) - set(ema_dict)), sorted(set(ema_dict) - set(params))
        if missing or unexpected:
            raise RuntimeError(f'EMA state dict does not match the generator: missing {missing}, '
                               f'unexpected {unexpected}')
        for name, p in params.items():
            p.copy_(ema_dict[name].to(device=p.device, dtype=p.dtype))


class Generator(EMAMixin):
    """G(x, z): source latent x (B, cond_channels, input_size, input_size) -> target latent, one forward pass.

    style_tokens > 0 (CycleDrift-Z): z is `style_tokens` indices into a learnable codebook of `style_codebook`
    entries (LongTensor (B, T)), or soft/one-hot weights (FloatTensor (B, T, K), the straight-through Gumbel return
    leg); the summed embeddings condition every block through adaLN. `style_encoder` is the recovery encoder.
    """

    def __init__(self, model_size='B', input_size=32, in_channels=4, out_channels=4, patch_size=2, cond_channels=4,
                 n_register_tokens=16, style_tokens=0, style_codebook=64, ema_decay=0.999, grad_checkpoint=False):
        super().__init__(ema_decay=ema_decay)
        self.input_size = input_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.cond_channels = cond_channels
        self.style_tokens = style_tokens
        self.style_codebook = style_codebook
        self.n_register_tokens = n_register_tokens
        self.grad_checkpoint = grad_checkpoint
        self.model_size = model_size
        cfg = DIT_CONFIGS[model_size]
        hidden_size = cfg['hidden_size']
        use_adaln = style_tokens > 0
        target_grid = input_size // patch_size

        # Creation order (patch_embed, style_embed, style_encoder, register_tokens, blocks, final_layer) fixes the
        # seeded initialisation.
        self.patch_embed = TorchLinear(patch_size * patch_size * cond_channels, hidden_size)
        if style_tokens > 0:
            # One [T, K, H] parameter = T codebooks of K embeddings (CycleDrift-Z uses T = 1).
            self.style_embed = nn.Parameter(torch.randn(style_tokens, style_codebook, hidden_size) * 0.02)
            self.style_encoder = StyleEncoder(in_channels, style_tokens, style_codebook)
        pe = get_2d_sincos_pos_embed(hidden_size, target_grid)
        self.register_buffer('pos_embed', torch.from_numpy(pe).float().unsqueeze(0))
        if n_register_tokens > 0:
            self.register_tokens = nn.Parameter(torch.randn(1, n_register_tokens, hidden_size) * 0.02)
        self.blocks = nn.ModuleList([DiTBlock(hidden_size, cfg['num_heads'], use_adaln) for _ in range(cfg['depth'])])
        self.final_layer = FinalLayer(hidden_size, patch_size, out_channels, use_adaln)

    @property
    def model_config(self):
        """The `model_config` written to metadata.json."""
        return model_config(style_tokens=self.style_tokens, style_codebook=self.style_codebook,
                            model_size=self.model_size, input_size=self.input_size, in_channels=self.in_channels,
                            out_channels=self.out_channels, patch_size=self.patch_size,
                            cond_channels=self.cond_channels, n_register_tokens=self.n_register_tokens)

    def sample_style(self, n, device):
        """Uniform codes, LongTensor (n, style_tokens); None for a generator without codes."""
        if self.style_tokens <= 0:
            return None
        return torch.randint(0, self.style_codebook, (n, self.style_tokens), device=device)

    def forward(self, x, style=None):
        B, C, H, W = x.shape
        p = self.patch_size
        grid = self.input_size // p
        num_patches = grid * grid
        x = x.reshape(B, C, grid, p, grid, p)
        x = x.permute(0, 2, 4, 3, 5, 1)
        x = x.reshape(B, num_patches, p * p * C)
        x = self.patch_embed(x)
        dtype = self.patch_embed.weight.dtype
        x = (x + self.pos_embed.to(x.dtype)).to(dtype)

        if self.n_register_tokens > 0:
            reg = self.register_tokens.to(dtype).expand(B, -1, -1)
            x = torch.cat([reg, x], dim=1)

        c = None
        if self.style_tokens > 0:
            T, K = self.style_tokens, self.style_codebook
            if style is not None and not torch.is_floating_point(style):
                assert tuple(style.shape) == (B, T), f'expected a LongTensor code of shape ({B}, {T})'
                tok = torch.arange(T, device=style.device).unsqueeze(0).expand(B, -1)
                c = self.style_embed[tok, style].sum(dim=1).to(dtype)
            else:
                assert style is not None and tuple(style.shape) == (B, T, K), \
                    f'expected a code: LongTensor ({B}, {T}) or weights ({B}, {T}, {K})'
                c = torch.einsum('btk,tkh->bh', style.float(), self.style_embed).to(dtype)

        for block in self.blocks:
            if self.grad_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, c, use_reentrant=False)
            else:
                x = block(x, c)

        x = self.final_layer(x, c=c)
        if self.n_register_tokens > 0:
            x = x[:, self.n_register_tokens:, :]
        x = x.reshape(B, grid, grid, p, p, self.out_channels)
        x = x.permute(0, 5, 1, 3, 2, 4)
        return x.reshape(B, self.out_channels, self.input_size, self.input_size)


def model_config(style_tokens=0, style_codebook=64, model_size='B', input_size=32, in_channels=4, out_channels=4,
                 patch_size=2, cond_channels=4, n_register_tokens=16):
    """model_config of the paper's latent generators (DiT-B/2 on 32x32x4 SD-VAE latents, 16 registers)."""
    return {'model_size': model_size, 'input_size': input_size, 'in_channels': in_channels,
            'out_channels': out_channels, 'patch_size': patch_size, 'cond_channels': cond_channels,
            'n_register_tokens': n_register_tokens, 'style_tokens': style_tokens, 'style_codebook': style_codebook}


# Keys of the released metadata.json files for options that are always off in CycleDrift.
_LEGACY_KEYS = {'code_dim': 0, 'use_noise': False}


def build_generator(model_config, **kw):
    """Generator from a `model_config` dict (as stored in metadata.json). kw: ema_decay, grad_checkpoint."""
    cfg = dict(model_config)
    for key, off in _LEGACY_KEYS.items():
        if cfg.pop(key, off) != off:
            raise ValueError(f'unsupported model_config: {key}={model_config[key]!r}')
    return Generator(**cfg, **kw)
