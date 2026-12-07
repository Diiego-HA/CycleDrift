"""Translate a folder of images with a trained CycleDrift / CycleDrift-Z model.

    python translate.py --model afhq_cat2dog/cycledrift-z --direction AB --input_dir data/afhq_cat2dog/testA \
        --output_dir out/afhq_cat2dog/cycledrift-z/AB
    python translate.py --weights runs/cat2dog_cycledrift --direction BA --input_dir data/afhq_cat2dog/testB \
        --output_dir runs/cat2dog_cycledrift/translations/BA

--model <task>/<cycledrift|cycledrift-z> downloads a released model from the Hugging Face Hub (edges2shoes and sar2rgb:
AB only); --weights is a folder with AB/ and BA/ (train.py output: params_ema/ema_params.pt, or the Hub layout:
model.safetensors) + metadata.json.

CycleDrift-Z codes: by default --num_codes random codes per image (<stem>__z00.png ... <stem>__z09.png); --codes 3 17
uses the same given codes for every image (<stem>__z03.png, <stem>__z17.png); --interpolate 3 17 blends the two code
embeddings in --interp_steps steps (<stem>__z03to17_00.png ...).
"""
import argparse
import os

import cycledrift  # noqa: F401  (its compat shims must run before diffusers / transformers are imported)

import numpy as np
import torch
from PIL import Image

from cycledrift import config as C
from cycledrift import hub
from cycledrift.checkpoint import load_generator
from cycledrift.data import image_transform
from cycledrift.vae import decode, encode_mean, load_vae

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.tif', '.tiff')


def resolve_weights(args):
    if args.weights:
        return args.weights
    task, _, method = args.model.partition('/')
    try:
        return str(hub.download_model(task, method, args.direction))
    except ValueError as e:
        raise SystemExit(f'ERROR: {e}')


@torch.no_grad()
def encode_folder(vae, input_dir, device, chunk_size=16):
    """-> (sorted file names, latents (N, 4, 32, 32) on the CPU): posterior mode x 0.18215."""
    files = sorted(f for f in os.listdir(input_dir)
                   if os.path.isfile(os.path.join(input_dir, f)) and f.lower().endswith(IMAGE_EXTS))
    if not files:
        raise SystemExit(f'no images in {input_dir}')
    transform = image_transform(C.IMAGE_SIZE)
    imgs = torch.stack([transform(Image.open(os.path.join(input_dir, f)).convert('RGB')) for f in files])
    latents = torch.cat([encode_mean(vae, imgs[i:i + chunk_size].to(device)).cpu()
                         for i in range(0, imgs.shape[0], chunk_size)], dim=0)
    return files, latents


def code_plan(G, n, num_codes, seed, codes, interpolate, interp_steps):
    """-> [(file-name tag, codes of the n images or None)], one entry per translation of every image. Random codes are
    drawn on the CPU from `seed`, so they do not depend on the GPU or on the batch size."""
    if G.style_tokens == 0:
        if codes or interpolate:
            raise SystemExit('ERROR: --codes / --interpolate need a CycleDrift-Z direction with codes')
        return [('', None)]
    T, K = G.style_tokens, G.style_codebook
    for k in (codes or []) + (interpolate or []):
        if not 0 <= k < K:
            raise SystemExit(f'ERROR: code {k} is outside the codebook (0 ... {K - 1})')
    if codes:
        return [(f'{C.CODE_SEP}{k:02d}', torch.full((n, T), k, dtype=torch.long)) for k in dict.fromkeys(codes)]
    if interpolate:
        a, b = interpolate
        plan = []
        for s, t in enumerate(torch.linspace(0, 1, interp_steps).tolist()):
            w = torch.zeros(n, T, K)   # code weights: (1 - t) * one_hot(a) + t * one_hot(b)
            w[..., a] += 1 - t
            w[..., b] += t
            plan.append((f'{C.CODE_SEP}{a:02d}to{b:02d}_{s:02d}', w))
        return plan
    drawn = torch.randint(0, K, (num_codes, n, T), generator=torch.Generator().manual_seed(seed))
    return [(f'{C.CODE_SEP}{k:02d}' if num_codes > 1 else '', drawn[k]) for k in range(num_codes)]


@torch.no_grad()
def translate(G, vae, files, latents, out_dir, plan, batch_size, device):
    """Writes one translation of every image per entry of `plan` (fp32 generator pass and decode, uint8 PNG)."""
    os.makedirs(out_dir, exist_ok=True)
    n = latents.shape[0]
    for tag, codes in plan:
        for i in range(0, n, batch_size):
            src = latents[i:i + batch_size].to(device)
            code = None if codes is None else codes[i:i + batch_size].to(device)
            images = decode(vae, G(src, code))
            arr = ((images.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            for j in range(arr.shape[0]):
                Image.fromarray(np.ascontiguousarray(arr[j])).save(
                    os.path.join(out_dir, f'{os.path.splitext(files[i + j])[0]}{tag}.png'))
    return n * len(plan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--model', help='released model <task>/<cycledrift|cycledrift-z>, e.g. edges2shoes/cycledrift-z')
    src.add_argument('--weights', help='folder with AB/ and BA/ (train.py output or the Hugging Face layout)')
    ap.add_argument('--direction', choices=('AB', 'BA'), required=True)
    ap.add_argument('--input_dir', required=True, help='images of the source domain (e.g. <data>/testA for AB)')
    ap.add_argument('--output_dir', required=True)
    code = ap.add_mutually_exclusive_group()
    code.add_argument('--num_codes', type=int, default=C.NUM_CODES_EVAL,
                      help='cycledrift-z: translations per image, each with a random code (default %(default)s)')
    code.add_argument('--codes', type=int, nargs='+', metavar='K', help='cycledrift-z: translate with these codes')
    code.add_argument('--interpolate', type=int, nargs=2, metavar=('K1', 'K2'),
                      help='cycledrift-z: blend the embeddings of codes K1 and K2')
    ap.add_argument('--interp_steps', type=int, default=8, help='translations per image with --interpolate')
    ap.add_argument('--seed', type=int, default=C.SEED, help='seed of the random codes (cycledrift-z)')
    ap.add_argument('--batch_size', type=int, default=64, help='images per generator call')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    G = load_generator(os.path.join(resolve_weights(args), args.direction), device)
    vae = load_vae(device)
    files, latents = encode_folder(vae, args.input_dir, device)
    plan = code_plan(G, len(files), args.num_codes, args.seed, args.codes, args.interpolate, args.interp_steps)
    print(f'{args.direction}: {len(files)} images of {args.input_dir}'
          + (f' x {len(plan)} codes' if len(plan) > 1 else '') + f' -> {args.output_dir}', flush=True)
    n = translate(G, vae, files, latents, args.output_dir, plan, args.batch_size, device)
    print(f'wrote {n} images')


if __name__ == '__main__':
    main()
