"""Training data: SD-VAE posterior cache, LatentPool and, for pixel-space extractors, the packed training images."""
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .vae import LATENT_SCALE


def list_images(directory):
    """Sorted file names of a flat image directory."""
    return sorted(p for p in os.listdir(directory) if os.path.isfile(os.path.join(directory, p)))


def image_transform(image_size=256):
    """PIL image -> float tensor in [-1, 1] at image_size x image_size (torchvision bilinear resize)."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


class ImageFolderFlat(Dataset):
    def __init__(self, paths, image_size=256):
        self.paths = paths
        self.transform = image_transform(image_size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return self.transform(Image.open(self.paths[idx]).convert('RGB'))


class _Uint8Images(Dataset):
    def __init__(self, paths, image_size=256):
        self.paths = paths
        self.resize = transforms.Resize((image_size, image_size))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = self.resize(Image.open(self.paths[idx]).convert('RGB'))
        return torch.from_numpy(np.array(img)).permute(2, 0, 1)


def _atomic_save(obj, path):
    tmp = f'{path}.tmp.{os.getpid()}'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build_latent_cache(raw_img_dir, cache_dir, vae, image_size=256, device='cuda'):
    """Builds (or loads) <cache_dir>/sdvae_posterior_hflip_<image_size>.pt: the SD-VAE posterior of every image in
    `raw_img_dir` and of its horizontal mirror, {'mean': (N, 2, 4, s/8, s/8), 'std': same, 'files': sorted names},
    already multiplied by 0.18215 ([:, 0] = image, [:, 1] = mirror). An existing cache is reused only if it was built
    from the same file names."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_pt = os.path.join(cache_dir, f'sdvae_posterior_hflip_{image_size}.pt')
    files = list_images(raw_img_dir)
    lat = image_size // 8

    def _valid(c):
        return (isinstance(c, dict) and c.get('files') == files
                and all(isinstance(c.get(k), torch.Tensor) and tuple(c[k].shape) == (len(files), 2, 4, lat, lat)
                        for k in ('mean', 'std'))
                and bool(torch.isfinite(c['mean']).all()))

    if os.path.exists(cache_pt) and os.path.getsize(cache_pt) > 0:
        try:
            cache = torch.load(cache_pt, map_location='cpu', weights_only=True)
            if _valid(cache):
                return cache
            print(f'{cache_pt} was built from other images: rebuilding')
        except Exception as e:
            print(f'{cache_pt} is unreadable ({e}): rebuilding')

    print(f'Encoding {len(files)} images of {raw_img_dir} -> {cache_pt}')
    loader = DataLoader(ImageFolderFlat([os.path.join(raw_img_dir, f) for f in files], image_size=image_size),
                        batch_size=32, shuffle=False, num_workers=4)
    means, stds = [], []
    for imgs in loader:
        imgs = imgs.to(device)
        m, s = [], []
        with torch.no_grad():
            for x in (imgs, imgs.flip(-1)):
                d = vae.encode(x.to(next(vae.parameters()).dtype)).latent_dist
                m.append(d.mean * LATENT_SCALE)
                s.append(d.std * LATENT_SCALE)
        means.append(torch.stack(m, 1).float().cpu())
        stds.append(torch.stack(s, 1).float().cpu())
    cache = {'mean': torch.cat(means), 'std': torch.cat(stds), 'files': files}
    _atomic_save(cache, cache_pt)
    return torch.load(cache_pt, map_location='cpu', weights_only=True)


def build_packed_pixels(raw_img_dir, cache_dir, image_size=256):
    """Builds (or loads, memory-mapped) <cache_dir>/pixels_packed_<image_size>.pt: every image of `raw_img_dir`
    (sorted, the row order of the latent cache) resized to image_size, (N, 3, s, s) uint8. Needed by the pixel-space
    extractor (dinov2), whose positives are the training images themselves."""
    os.makedirs(cache_dir, exist_ok=True)
    packed_pt = os.path.join(cache_dir, f'pixels_packed_{image_size}.pt')
    if os.path.exists(packed_pt) and os.path.getsize(packed_pt) > 0:
        try:
            pixels = torch.load(packed_pt, map_location='cpu', weights_only=True, mmap=True)
            if (isinstance(pixels, torch.Tensor) and pixels.ndim == 4 and pixels.dtype == torch.uint8
                    and pixels.shape[1:] == (3, image_size, image_size)):
                return pixels
        except Exception as e:
            print(f'{packed_pt} is unreadable ({e}): rebuilding')
    print(f'Packing the images of {raw_img_dir} -> {packed_pt}')
    paths = [os.path.join(raw_img_dir, f) for f in list_images(raw_img_dir)]
    loader = DataLoader(_Uint8Images(paths, image_size=image_size), batch_size=64, shuffle=False, num_workers=4)
    _atomic_save(torch.cat(list(loader), dim=0), packed_pt)
    return torch.load(packed_pt, map_location='cpu', weights_only=True, mmap=True)


def _pm1(u8):
    return u8.float() / 127.5 - 1.0


class LatentPool:
    """One domain's training latents from build_latent_cache. A draw takes n distinct rows (uniform), mirrors each
    with probability 1/2 and samples `mean + std * eps`: distributed like "mirror the image, then sample the VAE
    posterior", with no VAE in the training step. RNG per draw: CPU randperm, CPU rand (mirroring), randn on `device`.

    pixels: optional uint8 pack (build_packed_pixels, same rows), for draw_pixels."""

    def __init__(self, cache, pixels=None, hflip=True):
        self.mean, self.std, self.hflip, self.pixels = cache['mean'], cache['std'], hflip, pixels
        if pixels is not None:
            assert pixels.dtype == torch.uint8 and pixels.shape[0] == len(cache['files']), \
                'pixel pack and latent cache must come from the same image list'

    def __len__(self):
        return self.mean.shape[0]

    def _orient(self, n):
        return (torch.rand(n) < 0.5).long() if self.hflip else torch.zeros(n, dtype=torch.long)

    def draw(self, n, device):
        """-> n latents (n, 4, s/8, s/8) on `device`."""
        idx = torch.randperm(len(self))[:n]
        orient = self._orient(len(idx))
        m = self.mean[idx, orient].to(device, non_blocking=True)
        s = self.std[idx, orient].to(device, non_blocking=True)
        return m + s * torch.randn_like(m)

    def draw_pixels(self, n, device):
        """-> n training images (n, 3, s, s), float in [-1, 1], with the same row/mirroring rule as draw()."""
        assert self.pixels is not None, 'LatentPool built without its pixel pack'
        idx = torch.randperm(len(self))[:n]
        orient = self._orient(len(idx))
        u8 = self.pixels[idx]
        u8 = torch.where((orient == 1).view(-1, 1, 1, 1), u8.flip(-1), u8)
        return _pm1(u8.to(device, non_blocking=True))

