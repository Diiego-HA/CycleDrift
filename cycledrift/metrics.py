"""The paper's evaluation protocol, on translated images stored on disk.

Every translation is a 256-px image; every real image is brought to 256 px with PIL bicubic first.

  FID / KID     torch-fidelity 0.4.0, inception-v3-compat 2048-d pool features, batch 16. Reference = target-domain test split. (CycleDiff's protocol.)
  SSIM          vs the SOURCE image, paired by file stem.
  FD-DINOv2     Frechet distance of facebook/dinov2-large CLS embeddings (images squashed to 224 bicubic).
  CMMD          MMD^2 x1000 of CLIP ViT-L/14@336 image embeddings, RBF sigma 10 (google-research/cmmd).
  DINO-Struct   x100 MSE of DINO ViT-B/8 key self-similarities, source vs translation (img2img-turbo).
  LPIPS         LPIPS-AlexNet averaged over all pairs of the K translations of one input, then over inputs.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

OUT_SIZE = 256
SAMPLE_SEP = '__z'                       # <stem>__zKK.png: the k-th of K translations of one source
IMG_EXT = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')


# ------------------------------------------------------------------------------------------------- files
def list_images(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(IMG_EXT))


def source_images(d):
    """{stem: path} of a source split."""
    return {os.path.splitext(os.path.basename(p))[0]: p for p in list_images(d)}


def translation_groups(d):
    """{source stem: [translated paths]}: one path per source (<stem>.png) or K (<stem>__zKK.png)."""
    out = {}
    for p in list_images(d):
        s = os.path.splitext(os.path.basename(p))[0]
        out.setdefault(s.split(SAMPLE_SEP)[0], []).append(p)
    return out


def _open256(path):
    im = Image.open(path).convert('RGB')
    return im if im.size == (OUT_SIZE, OUT_SIZE) else im.resize((OUT_SIZE, OUT_SIZE), Image.BICUBIC)


# ------------------------------------------------------------------------------------------------- FID / KID
FIDELITY_KW = dict(feature_extractor='inception-v3-compat', feature_layer_fid='2048', feature_layer_kid='2048',
                   batch_size=16, kid_subsets=100, kid_subset_size=50, rng_seed=2020, cuda=torch.cuda.is_available(),
                   save_cpu_ram=True, verbose=False)


class InceptionFIDKID:
    """torch-fidelity's FID / KID from feature pools, so that the reference pool is extracted once and reused (the
    numbers equal torch_fidelity.calculate_metrics(fid=True, kid=True, **FIDELITY_KW) on the same inputs)."""

    def __init__(self):
        from torch_fidelity.utils import create_feature_extractor
        self.extractor = create_feature_extractor(FIDELITY_KW['feature_extractor'], ['2048'], **FIDELITY_KW)

    def features(self, paths, resize=None):
        from torch_fidelity.datasets import ImagesPathDataset, TransformPILtoRGBTensor
        from torch_fidelity.utils import get_featuresdict_from_dataset
        to_uint8 = TransformPILtoRGBTensor()

        def transform(im):
            if resize and im.size != (resize, resize):
                im = im.resize((resize, resize), Image.BICUBIC)
            return to_uint8(im)

        # Files ordered by real path, as torch-fidelity orders a folder it globs itself: KID's subsets depend on it.
        ds = ImagesPathDataset(sorted(os.path.realpath(p) for p in paths), transforms=transform)
        return get_featuresdict_from_dataset(ds, self.extractor, FIDELITY_KW['batch_size'], FIDELITY_KW['cuda'],
                                             FIDELITY_KW['save_cpu_ram'], FIDELITY_KW['verbose'])

    def reference(self, paths):
        return self.features(paths, resize=OUT_SIZE)

    @staticmethod
    def score(gen, ref):
        from torch_fidelity.metric_fid import fid_featuresdict_to_statistics, fid_statistics_to_metric
        from torch_fidelity.metric_kid import kid_featuresdict_to_metric
        fid = fid_statistics_to_metric(fid_featuresdict_to_statistics(gen, '2048'),
                                       fid_featuresdict_to_statistics(ref, '2048'), False)
        kid = kid_featuresdict_to_metric(gen, ref, '2048', **FIDELITY_KW)
        return {'fid': fid['frechet_inception_distance'], 'kid': kid['kernel_inception_distance_mean'],
                'kid_std': kid['kernel_inception_distance_std']}


# ------------------------------------------------------------------------------------------------- SSIM
def _load_pm1(paths, device):
    """-> (B, 3, 256, 256) in [-1, 1] (bicubic to 256 when needed)."""
    arr = np.stack([np.asarray(_open256(p), dtype=np.float32) for p in paths])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).to(device) / 127.5 - 1.0


def load_ssim():
    """SSIM as CycleDiff reports it (its util/mse_psnr_ssim_mssim.py::ssim, from pytorch-msssim): RGB in [0, 1],
    data_range 1, 11x11 Gaussian window (sigma 1.5), K = (0.01, 0.03), 'valid' convolution, mean per image.
    fn(a, b) -> mean over the batch, for a, b (B, 3, H, W) in [-1, 1]."""
    win_size, sigma, (k1, k2) = 11, 1.5, (0.01, 0.03)

    def _ssim(a, b):
        x, y = (a + 1) / 2, (b + 1) / 2
        c1, c2 = (k1 * 1.0) ** 2, (k2 * 1.0) ** 2
        ch = x.shape[1]
        coords = torch.arange(win_size, dtype=x.dtype, device=x.device) - win_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        win = (g / g.sum()).view(1, 1, 1, -1).repeat(ch, 1, 1, 1)

        def blur(t):                                                   # H then W, valid, per channel
            return F.conv2d(F.conv2d(t, win.transpose(2, 3), groups=ch), win, groups=ch)

        mu1, mu2 = blur(x), blur(y)
        mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
        sigma1_sq = blur(x * x) - mu1_sq
        sigma2_sq = blur(y * y) - mu2_sq
        sigma12 = blur(x * y) - mu1_mu2
        cs_map = (2 * sigma12 + c2) / (sigma1_sq + sigma2_sq + c2)
        ssim_map = ((2 * mu1_mu2 + c1) / (mu1_sq + mu2_sq + c1)) * cs_map
        return ssim_map.flatten(2).mean(-1).mean(1).mean()

    def ssim(a, b):
        # The variances are E[x^2] - mu^2 of a convolution: TF32 (cuDNN's default on Ampere) would bias SSIM. Exact fp32.
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            return _ssim(a, b)

    return ssim


@torch.no_grad()
def ssim_vs_source(pairs, device, ssim_fn, batch_size=50):
    """Mean SSIM(translation, source) over (translation_path, source_path) pairs."""
    total = 0.0
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        total += ssim_fn(_load_pm1([t for t, _ in chunk], device),
                         _load_pm1([s for _, s in chunk], device)).item() * len(chunk)
    return total / len(pairs)


# ------------------------------------------------------------------------------------------------- Frechet distance
def frechet_distance(x, y):
    """||mu1 - mu2||^2 + Tr(S1) + Tr(S2) - 2 sum sqrt(eig(S1 S2)), in float64 (torchmetrics' eigenvalue form)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    mu1, mu2 = x.mean(0), y.mean(0)
    s1, s2 = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    a = float(((mu1 - mu2) ** 2).sum())
    b = float(np.trace(s1) + np.trace(s2))
    c = float(np.sqrt(np.linalg.eigvals(s1 @ s2).astype(np.complex128)).sum().real)
    return a + b - 2.0 * c


# ------------------------------------------------------------------------------------------------- FD-DINOv2
DINOV2_ID = 'facebook/dinov2-large'
_IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DINOv2Features:
    """CLS embedding (pooler_output) of DINOv2-L; every image squashed to 224 x 224 (bicubic, no crop)."""

    def __init__(self, device, model_id=DINOV2_ID):
        from transformers import AutoModel
        self.device = device
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()

    @staticmethod
    def _preprocess(im):
        x = np.asarray(im.resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255.0
        return ((x - _IMNET_MEAN) / _IMNET_STD).transpose(2, 0, 1)

    @torch.no_grad()
    def __call__(self, paths, pre_resize=False, batch_size=64):
        out = []
        for i in range(0, len(paths), batch_size):
            ims = [_open256(p) if pre_resize else Image.open(p).convert('RGB') for p in paths[i:i + batch_size]]
            px = torch.from_numpy(np.stack([self._preprocess(im) for im in ims])).to(self.device)
            out.append(self.model(pixel_values=px).pooler_output.float().cpu().numpy())
        return np.concatenate(out, 0)

    def reference(self, paths):
        return self(paths, pre_resize=True)


# ------------------------------------------------------------------------------------------------- CMMD
CLIP_ID = 'openai/clip-vit-large-patch14-336'
CMMD_SIGMA, CMMD_SCALE, CMMD_SIZE = 10.0, 1000.0, 336
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def load_clip_vision(device, model_id=CLIP_ID):
    """CLIP ViT-L/14@336 vision tower + projection. model.safetensors when the repo has it, else pytorch_model.bin
    through torch.load(weights_only=True) (transformers refuses to torch.load a .bin on torch < 2.6)."""
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
    from transformers.utils import logging as hf_logging
    verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()   # the checkpoint also holds the text tower: silence its "unexpected keys" report
    try:
        model = CLIPVisionModelWithProjection.from_pretrained(model_id, use_safetensors=True)
    except Exception:
        from huggingface_hub import hf_hub_download
        model = CLIPVisionModelWithProjection(CLIPVisionConfig.from_pretrained(model_id))
        state = torch.load(hf_hub_download(model_id, 'pytorch_model.bin'), map_location='cpu', weights_only=True)
        state = {k: v for k, v in state.items() if k.startswith(('vision_model.', 'visual_projection.'))}
        missing, _ = model.load_state_dict(state, strict=False)
        assert not [m for m in missing if 'position_ids' not in m], f'CLIP weights missing: {missing}'
    finally:
        hf_logging.set_verbosity(verbosity)
    model = model.to(device).eval()
    for q in model.parameters():
        q.requires_grad_(False)
    return model


class CLIPFeatures:
    """L2-normalised CLIP image embeddings of images resized bicubically (antialiased) to 336 (google-research/cmmd)."""

    def __init__(self, device):
        self.device = device
        self.model = load_clip_vision(device)

    @torch.no_grad()
    def _embed01(self, x01):
        x = F.interpolate(x01.float().to(self.device), size=(CMMD_SIZE, CMMD_SIZE), mode='bicubic', antialias=True,
                          align_corners=False).clamp(0, 1)
        mean = torch.tensor(_CLIP_MEAN, device=self.device)[:, None, None]
        std = torch.tensor(_CLIP_STD, device=self.device)[:, None, None]
        e = self.model(pixel_values=(x - mean) / std).image_embeds.float()
        return F.normalize(e, dim=-1).cpu().numpy()

    def __call__(self, paths, pre_resize=False, batch_size=32):
        out = []
        for i in range(0, len(paths), batch_size):
            ims = [_open256(p) if pre_resize else Image.open(p).convert('RGB') for p in paths[i:i + batch_size]]
            arrs = [torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.).permute(2, 0, 1) for im in ims]
            if len({im.size for im in ims}) == 1:
                x = torch.stack(arrs)
            else:                                          # mixed sizes: bring each to 336 first
                x = torch.cat([F.interpolate(a[None], size=(CMMD_SIZE, CMMD_SIZE), mode='bicubic', antialias=True,
                                             align_corners=False) for a in arrs])
            out.append(self._embed01(x))
        return np.concatenate(out, 0)

    def reference(self, paths):
        return self(paths, pre_resize=True)


def cmmd(x, y):
    """CMMD x1000 between two (N, D) embedding sets: the V-statistic of google-research/cmmd, in float64."""
    x, y = torch.from_numpy(np.asarray(x, np.float64)), torch.from_numpy(np.asarray(y, np.float64))
    gamma = 1.0 / (2 * CMMD_SIGMA ** 2)

    def k(a, b):
        d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        return torch.exp(-gamma * d2).mean()
    return float(CMMD_SCALE * (k(x, x) + k(y, y) - 2 * k(x, y)))


# -------------------------------------------------------------------------------------------------- DINO-Struct
# Adapted from img2img-turbo, src/my_utils/dino_struct.py (https://github.com/GaParmar/img2img-turbo),
# reduced to the key self-similarity of the last block that DinoStructureLoss uses.
class DinoStructure:
    """DINO-Struct-Dist (Parmar et al. 2024, after Tumanyan et al. 2022) with DINO ViT-B/8 (12 heads, dim 768)."""
    LAYER, PATCH, HEADS, DIM = 11, 8, 12, 768

    def __init__(self, device):
        import torchvision.transforms as T
        self.device = device
        self.model = torch.hub.load('facebookresearch/dino:main', 'dino_vitb8').to(device).eval()
        self.preprocess = T.Compose([T.Resize(224), T.ToTensor(),
                                     T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    def _keys_self_sim(self, img):                         # img (1, 3, H, W)
        qkv = []
        hook = self.model.blocks[self.LAYER].attn.qkv.register_forward_hook(lambda m, i, o: qkv.append(o))
        self.model(img)
        hook.remove()
        t = 1 + (img.shape[2] // self.PATCH) * (img.shape[3] // self.PATCH)
        keys = qkv[0].reshape(t, 3, self.HEADS, self.DIM // self.HEADS).permute(1, 2, 0, 3)[1]
        h, t, d = keys.shape
        x = keys.transpose(0, 1).reshape(t, h * d)[None]   # attn_cosine_sim
        norm = x.norm(dim=2, keepdim=True)
        return (x @ x.permute(0, 2, 1)) / torch.clamp(norm @ norm.permute(0, 2, 1), min=1e-08)

    @torch.no_grad()
    def __call__(self, translation_path, source_path):
        """x100 distance; the source is brought to 256 px (bicubic), the translation is used as is."""
        src = self.preprocess(_open256(source_path)).unsqueeze(0).to(self.device)
        out = self.preprocess(Image.open(translation_path).convert('RGB')).unsqueeze(0).to(self.device)
        return F.mse_loss(self._keys_self_sim(src), self._keys_self_sim(out)).item() * 100


# -------------------------------------------------------------------------------------------------- LPIPS diversity
def load_lpips(device):
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    return LearnedPerceptualImagePatchSimilarity(net_type='alex').to(device).eval()


@torch.no_grad()
def lpips_diversity(groups, device, lpips_fn, chunk=64):
    """Mean over inputs of the mean LPIPS over all C(K, 2) pairs of that input's K translations."""
    per_input = []
    for stem in sorted(groups):
        x = _load_pm1(groups[stem], device)
        ia, ib = torch.triu_indices(x.shape[0], x.shape[0], offset=1)
        a, b = x[ia], x[ib]
        total = 0.0
        for i in range(0, a.shape[0], chunk):
            j = min(i + chunk, a.shape[0])
            total += lpips_fn(a[i:j], b[i:j]).item() * (j - i)
        per_input.append(total / max(a.shape[0], 1))
    return float(np.mean(per_input))
