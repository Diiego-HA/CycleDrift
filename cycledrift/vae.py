"""SD-VAE (stabilityai/sd-vae-ft-mse) latent space: latents are VAE latents x 0.18215, images in [-1, 1]."""
import torch
from torch.utils.checkpoint import checkpoint

VAE_ID = 'stabilityai/sd-vae-ft-mse'
LATENT_SCALE = 0.18215


def load_vae(device):
    """The frozen SD-VAE (fp32, eval mode)."""
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(VAE_ID).to(device)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


@torch.no_grad()
def encode_mean(vae, images):
    """Images (B, 3, H, W) in [-1, 1] -> posterior mode (mean) x 0.18215."""
    dist = vae.encode(images.to(next(vae.parameters()).dtype)).latent_dist
    return dist.mode() * LATENT_SCALE


@torch.no_grad()
def decode(vae, latents, chunk_size=16):
    """Latents -> images in [-1, 1] (not clamped), in chunks of `chunk_size`."""
    p = next(vae.parameters())
    latents = latents.to(p.device, dtype=p.dtype)
    out = [vae.decode(latents[i:i + chunk_size] / LATENT_SCALE).sample for i in range(0, latents.shape[0], chunk_size)]
    return torch.cat(out, dim=0)


def make_pixel_decoder(vae, autocast_dtype, chunk=4):
    """-> f(latents) -> images in [-1, 1], float32, differentiable w.r.t. the latents (for a pixel-space feature
    extractor). Decodes under the training autocast dtype, `chunk` latents at a time, each chunk gradient-
    checkpointed so only one chunk of decoder activations is alive at a time."""
    device = next(vae.parameters()).device

    def _decode(z):
        with torch.amp.autocast('cuda', dtype=autocast_dtype):
            return vae.decode(z / LATENT_SCALE).sample

    def f(latents):
        outs = []
        for i in range(0, latents.shape[0], chunk):
            z = latents[i:i + chunk].to(device).float()
            if torch.is_grad_enabled() and z.requires_grad:
                outs.append(checkpoint(_decode, z, use_reentrant=False).float())
            else:
                outs.append(_decode(z).float())
        return torch.cat(outs, dim=0)

    return f
