"""Inference cost of CycleDrift / CycleDrift-Z (the protocol of the paper's Tab. 2)."""
import argparse
import json
import os
import statistics
import time

import cycledrift  # noqa: F401  (its compat shims must run before diffusers / transformers are imported)

import torch

from cycledrift import hub
from cycledrift.checkpoint import load_generator
from cycledrift.vae import LATENT_SCALE, load_vae

IMAGE_SIZE = 256


def count(modules):
    return sum(p.numel() for m in modules for p in m.parameters())


def timed_calls(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return times


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--model', help='released model <task>/<cycledrift|cycledrift-z>')
    src.add_argument('--weights', help='folder with AB/ and BA/ (train.py output or the Hugging Face layout)')
    ap.add_argument('--direction', choices=('AB', 'BA'), default='AB')
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--iters', type=int, default=50)
    ap.add_argument('--out', default=None, help='optional JSON output')
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('benchmark.py needs a CUDA GPU')
    device = torch.device('cuda')
    torch.manual_seed(0)

    try:
        weights = args.weights or str(hub.download_model(*args.model.split('/', 1), args.direction))
    except ValueError as e:
        raise SystemExit(f'ERROR: {e}')
    G = load_generator(os.path.join(weights, args.direction), device)
    for p in G.parameters():
        p.requires_grad_(False)
    vae = load_vae(device)
    img = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)

    def run_once():
        with torch.no_grad():
            z = vae.encode(img).latent_dist.sample() * LATENT_SCALE
            out = G(z, G.sample_style(1, device))
            return vae.decode(out / LATENT_SCALE).sample

    run_once()   # first call, untimed
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    times = sorted(timed_calls(run_once, args.warmup, args.iters))
    result = {
        'weights': args.model or os.path.abspath(weights), 'direction': args.direction,
        'device': torch.cuda.get_device_name(device), 'torch': torch.__version__,
        'batch_size': 1, 'image_size': IMAGE_SIZE, 'precision': 'fp32', 'warmup': args.warmup, 'iters': args.iters,
        'ms_median': statistics.median(times) * 1000.0,
        'ms_mean': statistics.mean(times) * 1000.0,
        'peak_memory_allocated_gb': torch.cuda.max_memory_allocated(device) / 1024 ** 3,
        'params_generator': count([G]),
        'params_vae_encoder': count([vae.encoder, vae.quant_conv]),
        'params_vae_decoder': count([vae.decoder, vae.post_quant_conv]),
        'code_tokens': G.style_tokens,
    }
    result['params_inference_path'] = (result['params_generator'] + result['params_vae_encoder']
                                       + result['params_vae_decoder'])
    print(f"{result['device']} | {args.direction} | generator {result['params_generator']:,} params "
          f"(code tokens: {G.style_tokens}) | SD-VAE encoder {result['params_vae_encoder']:,} + decoder "
          f"{result['params_vae_decoder']:,} params")
    print(f"latency {result['ms_median']:.1f} ms median ({result['ms_mean']:.1f} ms mean) over {args.iters} calls | "
          f"peak memory {result['peak_memory_allocated_gb']:.2f} GB allocated")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=2)
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
