"""Score translated test images with the paper's protocol (FID, KID, CMMD, FD-DINOv2, SSIM, DINO-Struct, LPIPS).

    python evaluate.py --translations <dir> --data_dir <dataset dir> [--directions AB BA] [--out results.json]

<dir>/AB/ holds the translations of <data_dir>/testA (scored against the reference <data_dir>/testB), <dir>/BA/ the
reverse. Files are named after their source: <stem>.png, or <stem>__z00.png ... <stem>__z09.png for CycleDrift-Z (K
translations per input, one code each). With K > 1 the set metrics (FID, KID, CMMD, FD-DINOv2) are computed on each
single-code slice k (the k-th translation of every input: n images, like a single-sample method) and averaged over
the K slices. SSIM and DINO-Struct are likewise the mean over the K slices of the per-slice mean over the n
(translation, source) pairs, computed as the mean over all K*n pairs (the same number, since every slice holds all n
inputs). LPIPS diversity is the mean LPIPS over all pairs of the K translations of an input (it needs K > 1).
"""
import argparse
import json
import os

import cycledrift  # noqa: F401  (its compat shims must run before transformers is imported)

import numpy as np
import torch

from cycledrift import metrics as M

METRICS = ('fid', 'kid', 'cmmd', 'fd_dinov2', 'ssim', 'dino_struct', 'lpips')
SCALES = {'fid': 'raw', 'kid': 'raw (the table shows KID x 100)', 'cmmd': 'x 1000 (CMMD definition)',
          'fd_dinov2': 'raw', 'ssim': 'raw', 'dino_struct': 'x 100 (img2img-turbo convention)', 'lpips': 'raw'}


class Models:
    """Feature extractors, loaded on first use and shared by all directions."""

    def __init__(self, device):
        self.device, self._cache = device, {}

    def get(self, name):
        if name not in self._cache:
            print(f'loading {name} ...', flush=True)
            self._cache[name] = {
                'inception': lambda: M.InceptionFIDKID(),
                'dinov2': lambda: M.DINOv2Features(self.device),
                'clip': lambda: M.CLIPFeatures(self.device),
                'dino_struct': lambda: M.DinoStructure(self.device),
                'ssim': M.load_ssim,
                'lpips': lambda: M.load_lpips(self.device),
            }[name]()
        return self._cache[name]


def evaluate_direction(tdir, src_dir, ref_dir, metrics, models):
    groups = M.translation_groups(tdir)
    ks = sorted({len(v) for v in groups.values()})
    if not groups or len(ks) != 1:
        raise SystemExit(f'{tdir}: expected the same number of translations per input, found {ks or "none"}')
    k_per_input = ks[0]
    sources = M.source_images(src_dir)
    missing = sorted(set(groups) - set(sources))
    if missing:
        print(f'WARNING: {len(missing)} translations have no source in {src_dir} (e.g. {missing[0]}); '
              f'SSIM / DINO-Struct use the {len(groups) - len(missing)} matched inputs', flush=True)
    pairs = [(t, sources[s]) for s in sorted(set(groups) & set(sources)) for t in groups[s]]
    refs = M.list_images(ref_dir)
    # single-code slices: the k-th translation of every input (one slice holding everything when K = 1)
    slices = ([M.list_images(tdir)] if k_per_input == 1 else
              [[groups[s][k] for s in sorted(groups)] for k in range(k_per_input)])
    out = {'samples_per_input': k_per_input, 'n_inputs': len(groups), 'n_translated': sum(map(len, groups.values())),
           'n_reference': len(refs), 'n_slices': len(slices), 'n_pairs': len(pairs)}
    device = models.device

    def put(name, values):
        out[name] = float(np.mean(values))
        if len(values) > 1:
            out[f'{name}_sd'] = float(np.std(values, ddof=1))
            out[f'{name}_slices'] = [float(v) for v in values]

    if 'fid' in metrics or 'kid' in metrics:
        inc = models.get('inception')
        ref = inc.reference(refs)
        scores = [inc.score(inc.features(paths), ref) for paths in slices]
        for key in ('fid', 'kid'):
            if key in metrics:
                put(key, [s[key] for s in scores])
        if 'kid' in metrics:
            out['kid_std'] = float(np.mean([s['kid_std'] for s in scores]))
    if 'cmmd' in metrics:
        clip = models.get('clip')
        ref = clip.reference(refs)
        put('cmmd', [M.cmmd(ref, clip(paths)) for paths in slices])
    if 'fd_dinov2' in metrics:
        dino = models.get('dinov2')
        ref = dino.reference(refs)
        put('fd_dinov2', [M.frechet_distance(ref, dino(paths)) for paths in slices])
    if 'ssim' in metrics:
        out['ssim'] = M.ssim_vs_source(pairs, device, models.get('ssim'))
    if 'dino_struct' in metrics:
        net = models.get('dino_struct')
        out['dino_struct'] = float(np.mean([net(t, s) for t, s in pairs]))
    if 'lpips' in metrics:
        out['lpips'] = M.lpips_diversity(groups, device, models.get('lpips')) if k_per_input > 1 else None
    return out


def print_table(results):
    cols = [('FID', 'fid', 1, '.2f'), ('KIDx100', 'kid', 100, '.3f'), ('CMMD', 'cmmd', 1, '.3f'),
            ('FD-DINOv2', 'fd_dinov2', 1, '.1f'), ('SSIM', 'ssim', 1, '.3f'), ('DINO-S', 'dino_struct', 1, '.3f'),
            ('LPIPS', 'lpips', 1, '.3f')]
    print(f"{'dir':<4}{'K':>3}" + ''.join(f'{c[0]:>11}' for c in cols))
    for d, r in results.items():
        cells = [f'{r[k] * s:>11{fmt}}' if r.get(k) is not None else f"{'-':>11}" for _, k, s, fmt in cols]
        print(f"{d:<4}{r['samples_per_input']:>3}" + ''.join(cells))
    if any(r['samples_per_input'] > 1 for r in results.values()):
        print('K > 1: FID, KID, CMMD and FD-DINOv2 are means over the K single-code slices.')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--translations', required=True, help='folder with AB/ and/or BA/')
    ap.add_argument('--data_dir', required=True, help='dataset folder with testA/ and testB/')
    ap.add_argument('--directions', nargs='+', default=['AB', 'BA'], choices=['AB', 'BA'])
    ap.add_argument('--metrics', nargs='+', default=list(METRICS), choices=METRICS)
    ap.add_argument('--out', default=None, help='JSON output (default: <translations>/metrics.json)')
    args = ap.parse_args()

    models = Models(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    results = {}
    for d in args.directions:
        tdir = os.path.join(args.translations, d)
        if not os.path.isdir(tdir):
            print(f'{tdir} not found, skipping {d}', flush=True)
            continue
        src, ref = (os.path.join(args.data_dir, f'test{x}') for x in d)
        print(f'[{d}] {tdir}  (source {src}, reference {ref})', flush=True)
        results[d] = evaluate_direction(tdir, src, ref, args.metrics, models)
    if not results:
        raise SystemExit(f'no AB/ or BA/ folder in {args.translations}')

    print_table(results)
    out = args.out or os.path.join(args.translations, 'metrics.json')
    with open(out, 'w') as f:
        json.dump({'translations': os.path.abspath(args.translations), 'data_dir': os.path.abspath(args.data_dir),
                   'scales': SCALES, 'results': results}, f, indent=2)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
